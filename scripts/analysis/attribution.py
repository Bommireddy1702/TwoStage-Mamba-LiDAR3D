"""Per-object attribution on KITTI val (evaluation only; read-only on runs; epoch-80 only).

Definition (written here because the original attribution task text was not available in this session):
  Objects   : GT boxes counted by the official evaluator for that class at MODERATE difficulty
              (clean_data ignored_gt == 0 for difficulty 1; DontCare/other classes/harder objects excluded).
  Detected  : the official evaluator's own matching (compute_statistics_jit with compute_fp=False, re-implemented
              in the same order): each GT takes the highest-scored unassigned same-class final detection with
              3D IoU > 0.7 (Car) / 0.5 (Pedestrian, Cyclist), IoU from calculate_iou_partly(dt, gt, metric=2).
              Detections = all final boxes of the model (all already >= SCORE_THRESH 0.3).
  Bins      : distance = BEV range of the GT centre in LiDAR coordinates, 0-20 / 20-40 / 40+ m;
              points = D17 observation count of the GT on the network input (lion_m1plus.eval.counts.count_observations,
              same as evaluate_run), bins from the frozen train-split terciles runs/protocol/count_terciles.json.
  Pair (A,B): recall_A, recall_B, delta = recall_B - recall_A, gained = detected by B only, lost = by A only.
              95% CI of delta: paired bootstrap over FRAMES (2,000 resamples, seed 0, percentile), same resamples
              for every cell of a pair. Cells with < 20 objects are flagged small_cell=True.
  Models    : R0, R2, R3 = the registered epoch-80 result.pkl files; R3-bypass = R3 stage-1 RoIs with stage-1 scores
              through R3's own post-processing (same construction as item 10), regenerated here in one GPU pass.

  python attribution.py --out <dir>
"""
import argparse
import copy
import csv
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import torch

B = Path("/home/aditya/varun_btp_r3_builder")
D = B / "results/final_R0_vs_R3_20261118T0339"
PKL = dict(R0=Path("/home/aditya/varun_btp/runs/r0_seed666/output/R0/default/eval/eval_with_train/epoch_80/val/result.pkl"),
           R2=B / "runs/r2_scratch_seed666/output/R2/default/eval/eval_with_train/epoch_80/val/result.pkl",
           R3=B / "runs/r3_scratch_seed666/output/R3/default/eval/eval_with_train/epoch_80/val/result.pkl")
PAIRS = (("R0", "R2"), ("R2", "R3"), ("R0", "R3"), ("R3-bypass", "R3"))
CLASSES = ("Car", "Pedestrian", "Cyclist")
MIN_IOU = dict(Car=0.7, Pedestrian=0.5, Cyclist=0.5)
BINS = [("distance", "0-20m", (0, 20)), ("distance", "20-40m", (20, 40)), ("distance", "40m+", (40, None)),
        ("points", "low", 0), ("points", "mid", 1), ("points", "high", 2), ("all", "all", None)]


def load_probe():
    spec = importlib.util.spec_from_file_location("gpu_probe", D / "code/gpu_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def r3_bypass_and_counts(probe, out):
    """One R3 pass: bypass detections + D17 counts/ranges of every GT row (network input, eval pipeline)."""
    from lion_m1plus.eval import counts as count_module
    from lion_m1plus.eval.evaluate_run import gt_lidar_rows, counts_for_rows
    cfg, dataset, loader, model = probe.setup("R3")
    names = cfg.CLASS_NAMES
    det = []
    with torch.no_grad():
        for batch in loader:
            batch = probe.to_gpu(batch)
            bd = batch
            for module in model.module_list:
                bd = module(bd)
            valid = bd["roi_valid_mask"]
            alt = dict(bd)
            alt["batch_cls_preds"] = bd["roi_scores"].unsqueeze(-1).masked_fill(~valid[..., None], -1e4)
            alt["batch_box_preds"] = bd["rois"].masked_fill(~valid[..., None], 0)
            pred, _ = model.post_processing(alt)
            det += dataset.generate_prediction_dicts(batch, pred, names, output_path=None)
    with open(out / "R3_bypass_result.pkl", "wb") as f:
        pickle.dump(det, f)
    gt_annos = [copy.deepcopy(info["annos"]) for info in dataset.kitti_infos]
    counts, ranges = [], []
    for index in range(len(dataset)):
        frame = dataset[index]
        xyz = torch.from_numpy(np.asarray(frame["points"])[:, :3].astype(np.float32).copy()).cuda()
        rows = gt_lidar_rows(gt_annos[index])
        counts.append(counts_for_rows(lambda p, b: count_module.count_observations(p, torch.from_numpy(b).cuda()).cpu().numpy(), xyz, rows))
        ranges.append(np.linalg.norm(rows[:, :2], axis=1))
    return gt_annos, det, counts, ranges, [str(f) for f in dataset.sample_id_list]


def per_object_hits(kitti_eval, gt_annos, dt_annos):
    """{class: list per frame of (gt_row_indices, hit bool array)} for Moderate-valid GT objects."""
    overlaps = kitti_eval.calculate_iou_partly(dt_annos, gt_annos, 2, 100)[0]
    out = {}
    for class_id, cls in enumerate(CLASSES):
        frames = []
        for f in range(len(gt_annos)):
            n_gt, ig_gt, ig_dt, _ = kitti_eval.clean_data(gt_annos[f], dt_annos[f], class_id, 1)
            ig_gt, ig_dt = np.asarray(ig_gt), np.asarray(ig_dt)
            scores = np.asarray(dt_annos[f]["score"])
            assigned = np.zeros(len(scores), dtype=bool)
            hit = np.zeros(len(ig_gt), dtype=bool)
            ov = overlaps[f]
            for i in range(len(ig_gt)):
                if ig_gt[i] == -1:
                    continue
                chosen, best = -1, -1e7
                for j in range(len(scores)):
                    if ig_dt[j] == -1 or assigned[j]:
                        continue
                    if ov[j, i] > MIN_IOU[cls] and scores[j] > best:
                        chosen, best = j, scores[j]
                if chosen >= 0:
                    assigned[chosen] = True
                    hit[i] = True
            rows = np.nonzero(ig_gt == 0)[0]
            frames.append((rows, hit[rows]))
        out[cls] = frames
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    probe = load_probe()
    gt_annos, bypass, counts, ranges, frame_ids = r3_bypass_and_counts(probe, out)
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    from lion_m1plus.eval.stratified import count_bin
    frozen = json.loads((B / "runs/protocol/count_terciles.json").read_text())
    dets = {k: pickle.loads(v.read_bytes()) for k, v in PKL.items()}
    dets["R3-bypass"] = bypass
    for k, v in dets.items():
        assert [str(d["frame_id"]) for d in v] == frame_ids, k
    hits = {k: per_object_hits(kitti_eval, gt_annos, v) for k, v in dets.items()}
    F = len(gt_annos)
    rng = np.random.default_rng(0)
    weights = np.stack([np.bincount(rng.integers(0, F, F), minlength=F) for _ in range(2000)]).astype(np.float64)
    rows_out, objects = [], []
    for cls in CLASSES:
        cut = frozen["classes"][cls]
        for f in range(F):
            r = hits["R0"][cls][f][0]
            for idx, row in enumerate(r):
                objects.append(dict(frame=frame_ids[f], gt_row=int(row), class_name=cls, range_m=float(ranges[f][row]),
                                    points=int(counts[f][row]), points_bin=["low", "mid", "high"][int(count_bin(np.array([counts[f][row]]), cut)[0])],
                                    **{f"hit_{k}": bool(hits[k][cls][f][1][idx]) for k in dets}))
        for kind, label, spec in BINS:
            per_frame = {k: np.zeros(F) for k in dets}
            n_f = np.zeros(F)
            for f in range(F):
                r = hits["R0"][cls][f][0]
                if kind == "distance":
                    lo, hi = spec
                    m = (ranges[f][r] >= lo) & (True if hi is None else ranges[f][r] < hi)
                elif kind == "points":
                    m = count_bin(np.asarray(counts[f][r]), cut) == spec
                else:
                    m = np.ones(len(r), dtype=bool)
                n_f[f] = m.sum()
                for k in dets:
                    assert np.array_equal(hits[k][cls][f][0], r)
                    per_frame[k][f] = hits[k][cls][f][1][m].sum()
            n = int(n_f.sum())
            for a, b in PAIRS:
                both = only_a = only_b = 0
                for f in range(F):
                    r = hits["R0"][cls][f][0]
                    if not len(r):
                        continue
                    if kind == "distance":
                        lo, hi = spec
                        m = (ranges[f][r] >= lo) & (True if hi is None else ranges[f][r] < hi)
                    elif kind == "points":
                        m = count_bin(np.asarray(counts[f][r]), cut) == spec
                    else:
                        m = np.ones(len(r), dtype=bool)
                    ha, hb = hits[a][cls][f][1][m], hits[b][cls][f][1][m]
                    both += int((ha & hb).sum()); only_a += int((ha & ~hb).sum()); only_b += int((~ha & hb).sum())
                ra = per_frame[a].sum() / n if n else float("nan")
                rb = per_frame[b].sum() / n if n else float("nan")
                denom = weights @ n_f
                with np.errstate(invalid="ignore", divide="ignore"):
                    boot = (weights @ per_frame[b] - weights @ per_frame[a]) / denom
                boot = boot[np.isfinite(boot)]
                lo95, hi95 = (np.percentile(boot, [2.5, 97.5]) if len(boot) else (float("nan"), float("nan")))
                rows_out.append(dict(pair=f"{a}->{b}", model_a=a, model_b=b, class_name=cls, bin_kind=kind, bin=label,
                    bin_definition=(f"{spec[0]}-{spec[1]} m" if kind == "distance" and spec[1] else f"{spec[0]}+ m" if kind == "distance"
                                    else f"c1={cut['c1']}, c2={cut['c2']} (tercile {label})" if kind == "points" else "all Moderate objects"),
                    n_objects=n, recall_a=ra, recall_b=rb, delta_recall=rb - ra, ci95_low=float(lo95), ci95_high=float(hi95),
                    ci_excludes_zero=bool(lo95 > 0 or hi95 < 0), gained_by_b=only_b, lost_by_b=only_a, both=both,
                    small_cell=n < 20))
    with open(out / "attribution_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader(); w.writerows(rows_out)
    with open(out / "attribution_objects.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(objects[0]))
        w.writeheader(); w.writerows(objects)
    (out / "attribution_definition.txt").write_text(__doc__)
    for r in rows_out:
        if r["pair"] == "R2->R3" and r["bin"] in ("40m+", "low", "all"):
            print(json.dumps(r))


if __name__ == "__main__":
    main()
