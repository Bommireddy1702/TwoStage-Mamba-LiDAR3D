"""Tier-C analysis: proposal recall by distance, IoU before vs after refinement, cue/offset relations.

Inputs are the C/*.pt files written by an `evaluate` run with LION_M1PLUS_DIAG_DIR set.
Outputs are descriptive diagnostics only: they explain outcomes and are never used to tune.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

DISTANCE_BINS = ((0., 20.), (20., 40.), (40., None))
IOU_THRESHOLDS = (0.5, 0.7)
CLASS_NAMES = {1: "Car", 2: "Pedestrian", 3: "Cyclist"}


def load_tier_c(folder):
    folder = Path(folder) / "C"
    return {path.stem.replace("__", "/"): torch.load(path, map_location="cpu") for path in sorted(folder.glob("*.pt"))}


def default_iou3d(a, b):
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
    if len(a) == 0 or len(b) == 0:
        return torch.zeros(len(a), len(b))
    return boxes_iou3d_gpu(a.cuda().float(), b.cuda().float()).cpu()


def distance_bin(xy):
    r = float(torch.linalg.vector_norm(xy))
    for k, (lo, hi) in enumerate(DISTANCE_BINS):
        if r >= lo and (hi is None or r < hi):
            return k
    return len(DISTANCE_BINS) - 1


def _rank(values):
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = np.asarray(values)[order]
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.
        start = end
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def recall_and_iou(data, iou3d=default_iou3d):
    """Per class x distance bin: GT count, proposal/refined recall at IoU thresholds, mean best IoU."""
    gt_all, rois_all, refined_all = data.get("diag/gt_boxes", {}), data.get("diag/rois", {}), data.get("diag/refined_boxes", {})
    table = {}
    for frame, gt in gt_all.items():
        rois = rois_all.get(frame, torch.zeros(0, 7))
        refined = refined_all.get(frame, torch.zeros(0, 7))
        best_roi = iou3d(gt[:, :7], rois).max(dim=1).values if len(rois) else torch.zeros(len(gt))
        best_ref = iou3d(gt[:, :7], refined).max(dim=1).values if len(refined) else torch.zeros(len(gt))
        for i in range(len(gt)):
            label = CLASS_NAMES.get(int(gt[i, 7]) if gt.shape[1] > 7 else 1, "Unknown")
            key = (label, distance_bin(gt[i, :2]))
            row = table.setdefault(key, dict(gt=0, roi_iou=[], refined_iou=[]))
            row["gt"] += 1
            row["roi_iou"].append(float(best_roi[i]))
            row["refined_iou"].append(float(best_ref[i]))
    out = []
    for (label, k), row in sorted(table.items()):
        lo, hi = DISTANCE_BINS[k]
        roi, ref = np.asarray(row["roi_iou"]), np.asarray(row["refined_iou"])
        entry = dict(class_name=label, distance_bin=[lo, hi], gt=row["gt"],
                     mean_best_iou_proposals=float(roi.mean()), mean_best_iou_refined=float(ref.mean()))
        for t in IOU_THRESHOLDS:
            entry[f"proposal_recall@{t}"] = float((roi >= t).mean())
            entry[f"refined_recall@{t}"] = float((ref >= t).mean())
        out.append(entry)
    return out


def cue_offset_relations(data):
    """Offset magnitude distribution and Spearman correlation with range / observation cues."""
    cues = data.get("diag/cues", {})
    result = {}
    for key in ("diag/delta_offset_norm", "diag/b_offset_norm"):
        norms = data.get(key, {})
        frames = [f for f in norms if f in cues and len(norms[f]) == len(cues[f])]
        if not frames:
            continue
        n = torch.cat([norms[f] for f in frames]).mean(dim=1).numpy()
        c = torch.cat([cues[f] for f in frames]).numpy()
        result[key] = dict(rois=int(len(n)), percentiles_p10_p50_p90=np.percentile(n, [10, 50, 90]).tolist(),
                           max=float(n.max()), near_zero_fraction=float((n < 1e-4).mean()),
                           spearman_vs_range=spearman(n, c[:, 0]), spearman_vs_observation=spearman(n, c[:, 1]))
    return result


def empty_grid_by_distance(data):
    empty, rois = data.get("diag/empty_grid_frac", {}), data.get("diag/rois", {})
    rows = {}
    for frame, values in empty.items():
        boxes = rois.get(frame)
        if boxes is None or len(boxes) != len(values):
            continue
        for box, value in zip(boxes, values):
            rows.setdefault(distance_bin(box[:2]), []).append(value.numpy())
    return [dict(distance_bin=list(DISTANCE_BINS[k]), rois=len(v), mean_empty_fraction_per_source=np.mean(v, axis=0).tolist())
            for k, v in sorted(rows.items())]


def analyze(folder, iou3d=default_iou3d):
    data = load_tier_c(folder)
    return dict(label="diagnostic_only_not_for_tuning", frames=len(data.get("diag/gt_boxes", {})),
                recall_and_iou=recall_and_iou(data, iou3d), cue_offset=cue_offset_relations(data),
                empty_grid_by_distance=empty_grid_by_distance(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diag_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.diag_dir)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
