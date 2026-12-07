"""G2 real-CUDA checks of the full LION + refinement detector on prepared KITTI train frames.

Bounded smoke only (no checkpoint, no AP, no val). Reports:
  * finite stage-1 + stage-2 losses, optimizer coverage (D16 fine-tune or R0 scratch policy),
  * T-grad1 (phi/psiB final layers receive gradient after one backward),
  * T-grad2 (earlier phi/psiB layers receive gradient and change after k steps),
  * T-cuecost (cue time as a share of step time),
  * T-effect (fixed 10-frame overfit, <= --effect-iters, early stop): scan output with learned
    conditioning differs measurably from the same model with phi/psiB outputs zeroed,
  * peak memory and step time.
"""
import argparse
import contextlib
from copy import deepcopy
import json
from pathlib import Path
import platform
import sys
import time

from lion_m1plus.data.kitti import ROOT

COND = ("phi", "phi_b", "psiB", "psiB_b")


def conditioning_modules(model):
    for b, block in enumerate(model.roi_head.mixer.blocks):
        for name in COND:
            yield f"block{b}.{name}", getattr(block.mixer, name)


def _batches(dataset, indices, batch_size):
    while True:
        for start in range(0, len(indices), batch_size):
            yield dataset.collate_batch([dataset[i] for i in indices[start:start + batch_size]])


def run(lion, prepared, arm="R3", batch_size=4, steps=20, effect_iters=300, effect_frames=10,
        regime="fine_tune"):
    import torch
    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise RuntimeError("Two-stage smoke requires Linux NVIDIA CUDA")
    if not 1 <= steps <= 200 or not 0 <= effect_iters <= 1000:
        raise ValueError("Smoke steps <= 200 and T-effect iterations <= 1000 (cap, not target)")
    from lion_m1plus.runs import baseline
    from lion_m1plus.envcheck.smoke import optimizer_coverage
    from lion_m1plus.models.integration import register_models
    baseline.verify_source(lion)
    baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
    sys.path[:0] = [str(lion / "tools"), str(lion)]
    from easydict import EasyDict
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import set_random_seed
    register_models()
    set_random_seed(666)
    config = resolve_smoke_config(lion, prepared, arm, regime)
    cfg = EasyDict(config)
    dataset, _, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, batch_size=batch_size, dist=False,
                                     workers=0, training=True, seed=666)
    model = build_network(cfg.MODEL, num_class=3, dataset=dataset).cuda().train()
    scheduler = None
    if regime == "from_scratch":
        from train_utils.optimization import build_optimizer, build_scheduler
        optimizer = build_optimizer(model, cfg.OPTIMIZATION)
        scheduler, _ = build_scheduler(optimizer, baseline.STEPS_PER_EPOCH, 80, -1, cfg.OPTIMIZATION)
    else:
        from lion_m1plus.runs.optim import build_optimizer
        optimizer = build_optimizer(model, cfg.OPTIMIZATION)
        for group in optimizer.param_groups:
            group["lr"] = cfg.FINE_TUNE.PEAK_LR  # bounded fine-tune diagnostic only
    coverage = optimizer_coverage(model, optimizer)
    conditioned = arm == "R3"
    report = dict(status="failed", arm=arm, batch_size=batch_size, backend="real-cuda", accuracy_measured=False,
                  training_regime=regime, optimizer=coverage, pretrained_checkpoint=None,
                  peak_lr=cfg.OPTIMIZATION.LR, epochs=cfg.OPTIMIZATION.NUM_EPOCHS)

    cue_time = [0.]
    original_cues = model.roi_head.cue_function

    def timed_cues(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = original_cues(*args, **kwargs)
        torch.cuda.synchronize()
        cue_time[0] += time.perf_counter() - start
        return out
    model.roi_head.cue_function = timed_cues

    before = {k: [p.detach().clone() for p in m.parameters()] for k, m in conditioning_modules(model)} if conditioned else {}
    batches = _batches(dataset, list(range(0, len(dataset), max(1, len(dataset) // 400)))[:400], batch_size)
    losses, step_ms, cue_share, grad1 = [], [], [], {}
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        if scheduler is not None:
            scheduler.step(step)
        batch = next(batches)
        load_data_to_gpu(batch)
        optimizer.zero_grad()
        cue_time[0] = 0.
        torch.cuda.synchronize()
        start = time.perf_counter()
        ret, tb, _ = model(batch)
        loss = ret["loss"].mean()
        if not torch.isfinite(loss) or "rcnn_loss_reg" not in tb or "rcnn_loss_cls" not in tb:
            raise ValueError("Missing/non-finite stage-1 + stage-2 loss")
        loss.backward()
        gradients = [(name, p.grad) for name, p in model.named_parameters() if p.grad is not None]
        if any(not torch.isfinite(grad).all() for _, grad in gradients):
            raise ValueError("Non-finite R3 parameter gradient")
        for prefix in ("backbone_3d.", "roi_head."):
            if not any(name.startswith(prefix) and bool(grad.abs().sum() > 0) for name, grad in gradients):
                raise ValueError(f"No learning gradient in {prefix}")
        if conditioned and step == 0:
            grad1 = {k: bool(m[-1].weight.grad is not None and m[-1].weight.grad.abs().sum() > 0)
                     for k, m in conditioning_modules(model)}
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        losses.append(dict(total=float(loss), rcnn_reg=float(tb["rcnn_loss_reg"]), rcnn_cls=float(tb["rcnn_loss_cls"])))
        step_ms.append(elapsed * 1000)
        cue_share.append(cue_time[0] / elapsed if elapsed else 0.)
    report.update(backbone_and_head_gradients_passed=True, losses=losses, step_ms=step_ms, cue_time_share_median=sorted(cue_share)[len(cue_share) // 2],
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(), device=torch.cuda.get_device_name())
    if conditioned:
        changed = {k: [not torch.equal(a, p.detach()) for a, p in zip(before[k], m.parameters())]
                   for k, m in conditioning_modules(model)}
        first_layer_grad = {k: bool(m[0].weight.grad is not None and m[0].weight.grad.abs().sum() > 0)
                            for k, m in conditioning_modules(model)}
        report.update(t_grad1_final_layer_grad=grad1, t_grad2_all_params_changed={k: all(v) for k, v in changed.items()},
                      t_grad2_first_layer_grad=first_layer_grad)
        # Decoupled weight decay alone changes weights, so T-grad2 requires a real first-layer gradient.
        if not all(grad1.values()) or not all(first_layer_grad.values()):
            raise ValueError("T-grad1/T-grad2 failed: conditioning networks not learning")
        if effect_iters:
            report["t_effect"] = t_effect(model, dataset, optimizer, cfg, effect_iters, effect_frames, load_data_to_gpu)
            require_effect(report["t_effect"])
    report["status"] = "passed"
    return report


def resolve_smoke_config(lion, prepared, arm, regime):
    if regime == "from_scratch" and arm == "R3":
        from lion_m1plus.runs.r3 import resolve_config
        return resolve_config(lion, prepared)[0]
    if regime == "fine_tune":
        from lion_m1plus.runs.finetune import resolve_config
        return resolve_config(arm, lion, prepared)[0]
    raise ValueError("From-scratch smoke is registered only for R3")


def require_effect(report):
    if not report.get("passed"):
        raise ValueError("T-effect failed: learned conditioning has no measurable scan effect")


def t_effect(model, dataset, optimizer, cfg, iterations, frames, load_data_to_gpu):
    import torch
    fixed = list(range(frames))
    probe_batch = dataset.collate_batch([dataset[i] for i in fixed[:2]])
    captured = {}
    handle = model.roi_head.mixer.register_forward_hook(lambda m, a, out: captured.__setitem__("tokens", out.detach().clone()))

    def scan_output(zero_conditioning):
        saved = []
        if zero_conditioning:
            for _, module in conditioning_modules(model):
                saved.append((module[-1].weight.detach().clone(), module[-1].bias.detach().clone()))
                module[-1].weight.data.zero_(); module[-1].bias.data.zero_()
        from lion_m1plus.runs.probes import preserve_training_state
        try:
            with preserve_training_state(model):
                batch = deepcopy(probe_batch)
                load_data_to_gpu(batch)
                model(batch)
            return captured["tokens"]
        finally:
            if zero_conditioning:
                for (_, module), (w, b) in zip(conditioning_modules(model), saved):
                    with torch.no_grad():
                        module[-1].weight.copy_(w)
                        module[-1].bias.copy_(b)

    batches = _batches(dataset, fixed, min(len(fixed), 2))
    relative, used = 0., 0
    try:
        for used in range(1, iterations + 1):
            batch = next(batches)
            load_data_to_gpu(batch)
            optimizer.zero_grad()
            ret, _, _ = model(batch)
            ret["loss"].mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
            optimizer.step()
            if used % 25 == 0 or used == iterations:
                learned, zeroed = scan_output(False), scan_output(True)
                if learned.shape == zeroed.shape and learned.numel():
                    relative = float((learned - zeroed).norm() / zeroed.norm().clamp_min(1e-12))
                if relative > 1e-3:
                    break
    finally:
        handle.remove()
    return dict(iterations_used=used, cap=iterations, frames=frames, relative_scan_difference=relative,
                passed=relative > 1e-6, rule="||scan(R3) - scan(R3, phi=psiB=0)|| / ||scan(R3, phi=psiB=0)|| > 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lion-root", type=Path, default=ROOT / "external/LION")
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--arm", default="R3", choices=("R2", "R3", "C-feat", "R1-tok"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--regime", choices=("fine_tune", "from_scratch"), default="fine_tune")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--effect-iters", type=int, default=300)
    args = parser.parse_args()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            report = run(args.lion_root.resolve(), args.prepared_root.resolve(), args.arm, args.batch_size,
                         args.steps, args.effect_iters if args.arm == "R3" else 0, regime=args.regime)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "passed" else 1
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
