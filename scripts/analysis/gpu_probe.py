"""Final R0 vs R3 package, GPU part (read-only on runs; epoch-80 checkpoints only).

  bypass  (items 10+11) one pass over the full val split with R3 epoch 80:
          refined = normal R3 output; bypass = R3 stage-1 proposals (rois) with stage-1 scores
          (roi_scores = max class logit) sent through the SAME final post-processing (sigmoid,
          SCORE_THRESH, NMS). Both scored by the official KITTI evaluator. Also per-GT best 3D IoU of
          proposals vs refined (pre-NMS) boxes.
  floor   (item 12) ~200 training batches, epoch-80 weights, train-mode targets, no gradients:
          mean binary entropy of the soft IoU labels (lowest possible rcnn_cls) and measured rcnn_cls.
  cuescan (item 13b) 50 frozen diagnostic frames: relative change of the SSM mixer output with
          cues zeroed, and with the cue networks' outputs (phi, psiB offsets) zeroed.
  timing  (item 14) batch-1 inference latency per val frame, after warm-up, plus peak memory.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

B = Path("/home/aditya/varun_btp_r3_builder")
LION = B / "external/LION"
RUNS = dict(R0=(Path("/home/aditya/varun_btp/runs/r0_seed666"), "R0"), R3=(B / "runs/r3_scratch_seed666", "R3"))
CKPT = lambda arm: RUNS[arm][0] / f"output/{arm}/default/ckpt/checkpoint_epoch_80.pth"
BINS = ((0., 20.), (20., 40.), (40., None))


def setup(arm, training=False, batch_size=1, workers=4):
    sys.path[:0] = [str(LION / "tools"), str(LION), str(B)]
    run, tag = RUNS[arm]
    os.chdir(run)
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils
    from lion_m1plus.models.integration import register_models
    register_models()
    cfg_from_yaml_file(f"cfgs/{tag}.yaml", cfg)
    common_utils.set_random_seed(666)
    logger = common_utils.create_logger()
    dataset, loader, _ = build_dataloader(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=batch_size,
                                          dist=False, workers=workers, logger=logger, training=training)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    state = torch.load(CKPT(arm), map_location="cpu")
    if state.get("epoch") != 80:
        raise ValueError("Only the registered epoch-80 checkpoint is used")
    model.load_state_dict(state["model_state"], strict=True)
    model.cuda()
    model.train(training)
    return cfg, dataset, loader, model


def to_gpu(batch):
    from pcdet.models import load_data_to_gpu
    load_data_to_gpu(batch)
    return batch


def ap_table(ap):
    out = {}
    for key, value in ap.items():
        out[key] = float(value)
    return out


def bypass(out):
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
    cfg, dataset, loader, model = setup("R3")
    names = cfg.CLASS_NAMES
    det = dict(refined=[], bypass=[])
    per_gt = []
    with torch.no_grad():
        for batch in loader:
            batch = to_gpu(batch)
            bd = batch
            for module in model.module_list:
                bd = module(bd)
            valid = bd["roi_valid_mask"]
            alt = dict(bd)
            alt["batch_cls_preds"] = bd["roi_scores"].unsqueeze(-1).masked_fill(~valid[..., None], -1e4)
            alt["batch_box_preds"] = bd["rois"].masked_fill(~valid[..., None], 0)
            alt["cls_preds_normalized"] = False
            refined_box_preds = bd["batch_box_preds"]
            pred_ref, _ = model.post_processing(bd)
            pred_byp, _ = model.post_processing(alt)
            det["refined"] += dataset.generate_prediction_dicts(batch, pred_ref, names, output_path=None)
            det["bypass"] += dataset.generate_prediction_dicts(batch, pred_byp, names, output_path=None)
            for i in range(bd["batch_size"]):
                gt = bd["gt_boxes"][i]
                gt = gt[(gt[:, 3:6] > 0).all(-1)]
                if not len(gt):
                    continue
                rois, refined = bd["rois"][i][valid[i]], refined_box_preds[i][valid[i]]
                best = lambda boxes: (boxes_iou3d_gpu(gt[:, :7].float(), boxes.float()).max(dim=1).values.cpu().numpy()
                                      if len(boxes) else np.zeros(len(gt)))
                b_roi, b_ref = best(rois), best(refined)
                for j in range(len(gt)):
                    per_gt.append(dict(frame=str(bd["frame_id"][i]), class_name=names[int(gt[j, 7]) - 1],
                                       range_m=float(torch.linalg.norm(gt[j, :2])), proposal_iou=float(b_roi[j]),
                                       refined_iou=float(b_ref[j])))
    results = {}
    for key in ("refined", "bypass"):
        text, ap = dataset.evaluation(det[key], names, eval_metric="kitti")
        results[key] = dict(ap=ap_table(ap), printout=text, frames=len(det[key]),
                            predictions=int(sum(len(d["name"]) for d in det[key])))
    (out / "stage2_bypass_raw.json").write_text(json.dumps(results, indent=2) + "\n")
    rows = []
    groups = [("all", None)] + [(f"{lo:g}-{hi:g}m" if hi else f"{lo:g}m+", (lo, hi)) for lo, hi in BINS]
    for cls in ["all"] + list(names):
        for label, rng in groups:
            sel = [g for g in per_gt if (cls == "all" or g["class_name"] == cls) and
                   (rng is None or (g["range_m"] >= rng[0] and (rng[1] is None or g["range_m"] < rng[1])))]
            if not sel:
                continue
            p = np.array([g["proposal_iou"] for g in sel]); r = np.array([g["refined_iou"] for g in sel])
            rows.append(dict(class_name=cls, distance_bin=label, gt_objects=len(sel),
                             proposal_recall_at_0_5=float((p >= .5).mean()), proposal_recall_at_0_7=float((p >= .7).mean()),
                             refined_recall_at_0_5=float((r >= .5).mean()), refined_recall_at_0_7=float((r >= .7).mean()),
                             mean_best_iou_proposals=float(p.mean()), mean_best_iou_refined=float(r.mean())))
    (out / "proposal_vs_refined_recall.json").write_text(json.dumps(dict(
        scope=("All GT boxes present in the network input for the 3,769 val frames (Car/Pedestrian/Cyclist, all difficulties); "
               "proposals = R3 stage-1 RoIs after stage-1 NMS (TEST: 0.7, top 100); refined = stage-2 boxes for the same RoIs "
               "before final NMS. Best 3D IoU per GT box (iou3d_nms boxes_iou3d_gpu)."), rows=rows), indent=2) + "\n")
    print(json.dumps({k: {m: v for m, v in r["ap"].items() if "3d" in m and "R40" in m} for k, r in results.items()}, indent=2))


def floor(out, batches=200):
    import torch.nn.functional as F
    cfg, dataset, loader, model = setup("R3", training=True, batch_size=8)
    head = model.roi_head
    weight = cfg.MODEL.ROI_HEAD.LOSS_CONFIG.LOSS_WEIGHTS["rcnn_cls_weight"]
    floors, losses, counts = [], [], []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index == batches:
                break
            bd = to_gpu(batch)
            for module in model.module_list:
                bd = module(bd)
            labels = head.forward_ret_dict["rcnn_cls_labels"].view(-1).float()
            mask = (labels >= 0).float()
            y = labels.clamp(1e-7, 1 - 1e-7)
            entropy = -(y * torch.log(y) + (1 - y) * torch.log(1 - y))
            entropy = torch.where(labels <= 0, torch.zeros_like(entropy), entropy)
            entropy = torch.where(labels >= 1, torch.zeros_like(entropy), entropy)
            floors.append(float((entropy * mask).sum() / mask.sum().clamp(min=1)) * weight)
            losses.append(float(head.get_box_cls_layer_loss(head.forward_ret_dict)[0]))
            counts.append(int(mask.sum()))
            soft = ((labels > 0) & (labels < 1)).float().sum()
    result = dict(batches=len(floors), batch_size=8, rois_per_batch_mean=float(np.mean(counts)),
                  rcnn_cls_floor_mean_binary_entropy=float(np.mean(floors)),
                  rcnn_cls_measured_same_batches=float(np.mean(losses)),
                  measured_minus_floor=float(np.mean(losses) - np.mean(floors)),
                  rcnn_cls_weight=weight,
                  scope=("Training loader with training augmentation, seed 666, model in train mode (targets as in training) "
                         "under no_grad with epoch-80 weights; labels = rcnn_cls_labels (CLS_SCORE_TYPE roi_iou, "
                         "FG 0.75 / BG 0.25); entropy averaged over valid labels per batch, as the loss is."))
    (out / "rcnn_cls_floor.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def cuescan(out):
    cfg, dataset, loader, model = setup("R3")
    frames = [l.split("#")[0].strip() for l in (B / "configs/diagnostic_frames.txt").read_text().splitlines()
              if l.strip() and not l.startswith("#")]
    index = {str(s): i for i, s in enumerate(dataset.sample_id_list)}
    mixer = model.roi_head.mixer
    original = mixer.forward
    stats = dict(cues_zeroed=[], offsets_zeroed=[])
    hook_targets = [getattr(block.mixer, n) for block in mixer.blocks for n in ("phi", "phi_b", "psiB", "psiB_b")]

    def forward(tokens, cues=None):
        on = original(tokens, cues)
        off = original(tokens, torch.zeros_like(cues))
        handles = [m.register_forward_hook(lambda module, args, output: torch.zeros_like(output)) for m in hook_targets]
        try:
            no_offset = original(tokens, cues)
        finally:
            for h in handles:
                h.remove()
        denom = on.flatten(1).norm(dim=1).clamp(min=1e-12)
        stats["cues_zeroed"] += ((on - off).flatten(1).norm(dim=1) / denom).tolist()
        stats["offsets_zeroed"] += ((on - no_offset).flatten(1).norm(dim=1) / denom).tolist()
        return on

    mixer.forward = forward
    with torch.no_grad():
        for frame in frames:
            batch = to_gpu(dataset.collate_batch([dataset[index[frame]]]))
            start = {k: len(v) for k, v in stats.items()}
            bd = batch
            for module in model.module_list:
                bd = module(bd)
            keep = bd["roi_valid_mask"].reshape(-1).tolist()  # drop zero-size padding RoIs
            for key in stats:
                new = stats[key][start[key]:]
                stats[key][start[key]:] = [v for v, k in zip(new, keep) if k]
    result = dict(frames=len(frames), rois=len(stats["cues_zeroed"]),
                  definition="per RoI: ||mixer_out(cues) - mixer_out(alt)||_2 / ||mixer_out(cues)||_2 over all 216x64 output values",
                  scope="50 frozen diagnostic val frames (configs/diagnostic_frames.txt), all real (non-padding) stage-2 RoIs")
    for key, values in stats.items():
        v = np.array(values)
        result[key] = dict(mean=float(v.mean()), median=float(np.median(v)), p10=float(np.percentile(v, 10)),
                           p90=float(np.percentile(v, 90)), max=float(v.max()))
    result["cues_zeroed"]["note"] = "cue vector set to 0 (zero is a valid cue value, not 'no conditioning')"
    result["offsets_zeroed"]["note"] = "outputs of every phi/phi_b/psiB/psiB_b network forced to 0 = no cue steering"
    (out / "cue_scan_change.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def timing(out, arm, frames=500, warmup=20):
    cfg, dataset, loader, model = setup(arm, workers=2)
    times = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index == warmup + frames:
                break
            batch = to_gpu(batch)
            torch.cuda.synchronize()
            if index == warmup:
                torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            model(batch)
            end.record()
            torch.cuda.synchronize()
            if index >= warmup:
                times.append(start.elapsed_time(end))
    gpu = os.popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader").read().strip().splitlines()
    result = dict(arm=arm, frames_timed=len(times), warmup=warmup, mean_ms=statistics.mean(times),
                  median_ms=statistics.median(times), p90_ms=float(np.percentile(times, 90)),
                  peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9, peak_reserved_gb=torch.cuda.max_memory_reserved() / 1e9,
                  device=torch.cuda.get_device_name(), other_gpu_processes_at_end=[g for g in gpu if str(os.getpid()) not in g],
                  scope="batch 1, first val frames in loader order, model forward incl. post-processing, data loading/to-GPU excluded")
    (out / f"timing_{arm}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("bypass", "floor", "cuescan", "timing"))
    parser.add_argument("--arm", choices=("R0", "R3"), default="R3")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.task == "bypass":
        bypass(out)
    elif args.task == "floor":
        floor(out)
    elif args.task == "cuescan":
        cuescan(out)
    else:
        timing(out, args.arm)


if __name__ == "__main__":
    main()
