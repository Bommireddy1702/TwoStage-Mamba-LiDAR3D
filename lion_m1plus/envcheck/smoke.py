"""Bounded real-CUDA baseline smoke checks; no checkpoint, AP evaluation or full training."""
import argparse
from collections import Counter
from copy import deepcopy
import contextlib
import json
import os
from pathlib import Path
import platform
import sys

from lion_m1plus.data.kitti import ROOT
from lion_m1plus.runs.baseline import resolve_config, verify_prepared, verify_source


SSM_NAMES = {"A_log", "A_b_log", "D", "D_b"}


def optimizer_coverage(model, optimizer):
    parameters = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    grouped = [p for group in optimizer.param_groups for p in group["params"]]
    counts = Counter(id(p) for p in grouped)
    missing = [name for identity, name in parameters.items() if identity not in counts]
    if missing or set(counts) - parameters.keys() or any(n != 1 for n in counts.values()):
        raise ValueError(f"Optimizer coverage must be exact and unique; missing={missing[:10]}")
    ssm = {name: p for name, p in model.named_parameters() if name.rsplit(".", 1)[-1] in SSM_NAMES}
    if {name.rsplit(".", 1)[-1] for name in ssm} != SSM_NAMES:
        raise ValueError("Missing forward/backward Mamba state parameters")
    return {"trainable_parameters": len(parameters), "registered_parameters": len(grouped),
            "optimizer_groups": len(optimizer.param_groups), "ssm_parameters": len(ssm)}


def finite_gradients(model):
    import torch
    seen = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            if name.rsplit(".", 1)[-1] in SSM_NAMES:
                raise ValueError(f"Missing Mamba gradient: {name}")
            continue
        seen += 1
        if not torch.isfinite(parameter.grad).all():
            raise ValueError(f"Non-finite gradient: {name}")
    if seen == 0:
        raise ValueError("No model gradients")
    return seen


def check_predictions(predictions, batch_size):
    import torch
    if len(predictions) != batch_size:
        raise ValueError("Prediction batch size mismatch")
    counts = []
    for pred in predictions:
        boxes, scores, labels = (pred[key] for key in ("pred_boxes", "pred_scores", "pred_labels"))
        k = len(boxes)
        if boxes.shape != (k, 7) or scores.shape != (k,) or labels.shape != (k,):
            raise ValueError("Unexpected prediction shapes")
        if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
            raise ValueError("Non-finite predictions")
        if ((boxes[:, 3:6] <= 0).any() or (scores < 0).any() or (scores > 1).any()
                or labels.dtype != torch.int64 or (labels < 1).any() or (labels > 3).any()):
            raise ValueError("Invalid box sizes, score probabilities or class labels")
        counts.append(k)  # Empty predictions are valid for an untrained model.
    return counts


def run_smoke(lion, prepared, batch_size=8, steps=2):
    if batch_size not in (1, 2, 4, 8, 16, 32) or not 1 <= steps <= 200:
        raise ValueError("Smoke requires batch1/2/4/8/16/32 and1..200 steps")
    import torch
    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise RuntimeError("Real baseline smoke requires Linux NVIDIA CUDA; no CPU/MPS fallback")
    verify_source(lion)
    data_hash = verify_prepared(prepared, lion / "data/kitti/ImageSets")
    sys.path[:0] = [str(lion / "tools"), str(lion)]
    from easydict import EasyDict
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import set_random_seed
    from train_utils.optimization import build_optimizer, build_scheduler

    set_random_seed(666)
    config, _ = resolve_config(lion, prepared)
    cfg = EasyDict(config)
    dataset, loader, _ = build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES,
        batch_size=batch_size, dist=False, workers=0, training=True, seed=666)
    if len(loader) == 0:
        raise ValueError("Prepared training dataset produced no batches")
    model = build_network(cfg.MODEL, num_class=3, dataset=dataset).cuda()
    if any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
        raise ValueError("Baseline parameters must be FP32")
    optimizer = build_optimizer(model, cfg.OPTIMIZATION)
    coverage = optimizer_coverage(model, optimizer)
    scheduler, _ = build_scheduler(optimizer, len(loader), 80, -1, cfg.OPTIMIZATION)
    state_params = {name: p for name, p in model.named_parameters() if name.rsplit(".", 1)[-1] in SSM_NAMES}
    before = {name: p.detach().clone() for name, p in state_params.items()}
    losses, device_ms = [], []
    batches = iter(loader)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(steps):
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        load_data_to_gpu(batch)
        scheduler.step(step)  # First steps of the R0 schedule, not a compressed2-step schedule.
        optimizer.zero_grad()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        ret, _, _ = model(batch)
        loss = ret["loss"].mean()
        if loss.dtype != torch.float32 or not torch.isfinite(loss):
            raise ValueError("Non-finite or non-FP32 baseline loss")
        loss.backward()
        finite_gradients(model)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.OPTIMIZATION.GRAD_NORM_CLIP)
        if not torch.isfinite(norm):
            raise ValueError("Non-finite total gradient norm")
        optimizer.step()
        end.record()
        torch.cuda.synchronize()
        losses.append(float(loss.detach()))
        device_ms.append(start.elapsed_time(end))
        for source, stride in (("x_conv2", [1, 1, 4]), ("x_conv3", [1, 1, 8]), ("x_conv4", [1, 1, 16])):
            if (batch["multi_scale_3d_features"][source].features.shape[1] != 64
                    or batch["multi_scale_3d_strides"][source].tolist() != stride):
                raise ValueError(f"Unexpected feature channels/strides: {source}")
    unchanged = [name for name, p in state_params.items() if torch.equal(before[name], p.detach())]
    if unchanged:
        raise ValueError(f"Mamba state parameters did not update: {unchanged[:10]}")
    # Predict on a training-split frame without augmentation; never compute/tune val AP.
    prediction_cfg = deepcopy(cfg.DATA_CONFIG)
    prediction_cfg.DATA_SPLIT["test"] = "train"
    prediction_cfg.INFO_PATH["test"] = ["kitti_infos_train.pkl"]
    _, prediction_loader, _ = build_dataloader(prediction_cfg, cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=0, training=False)
    batch = next(iter(prediction_loader))
    load_data_to_gpu(batch)
    model.eval()
    with torch.no_grad():
        predictions, _ = model(batch)
    counts = check_predictions(predictions, 1)
    return {"status": "passed", "backend": "real-cuda", "batch_size": batch_size,
            "steps": steps, "debug_batch_only": batch_size != 8, "seed": 666,
            "losses": losses, "optimizer": coverage, "ssm_parameters_updated": len(state_params),
            "predictions_per_frame": counts, "prediction_split": "train",
            "step_device_ms": device_ms, "timing_scope": "unwarmed smoke with validation overhead; not a throughput/latency benchmark",
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "device": torch.cuda.get_device_name(), "preparation_sha256": data_hash,
            "checkpoint_written": False, "accuracy_measured": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lion-root", type=Path, default=ROOT / "external/LION")
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8, 16, 32), default=8)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        if not 1 <= args.steps <= 200:
            raise ValueError("Smoke is limited to1..200 steps")
        import yaml
        data = yaml.safe_load((ROOT / "configs/kitti.yaml").read_text())
        prepared = (args.prepared_root or ROOT / data["PREPARED_ROOT"]).expanduser().resolve()
        if args.dry_run:
            print(json.dumps({"status": "planned_not_executed", "steps": args.steps,
                "batch_size": args.batch_size, "debug_batch_only": args.batch_size != 8,
                "prepared_data_present": (prepared / "preparation.json").is_file(),
                "gpu_validated": False, "accuracy_measured": False}, indent=2))
            return 0
        with contextlib.redirect_stdout(sys.stderr):
            report = run_smoke(args.lion_root.expanduser().resolve(), prepared, args.batch_size, args.steps)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
