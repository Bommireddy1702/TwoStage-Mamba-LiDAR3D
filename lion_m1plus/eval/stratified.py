# Matching adapted from pinned OpenPCDet KITTI compute_statistics_jit.
# SPDX-License-Identifier: Apache-2.0; license: external/LION/LICENSE
"""Custom GT-defined subgroup AP; official metrics always use the untouched evaluator."""
import numpy as np

from lion_m1plus.data.kitti import CLASSES
from .counts import count_bin

DIFFICULTIES = ("Easy", "Moderate", "Hard")


def statistics(overlap, gt, dt, ignored_gt, ignored_dt, fp_eligible, min_iou, threshold, compute_fp):
    """Pinned two-pass greedy rules, with separate eligibility for unmatched FPs."""
    assigned = np.zeros(len(dt), dtype=np.bool_)
    thresholds = np.zeros(len(gt), dtype=np.float64)
    tp, fp, fn, count = 0, 0, 0, 0
    for i in range(len(gt)):
        if ignored_gt[i] == -1:
            continue
        chosen, best_score, best_iou, chose_ignored = -1, -10000000., 0., False
        for j in range(len(dt)):
            if ignored_dt[j] == -1 or assigned[j] or (compute_fp and dt[j, -1] < threshold):
                continue
            iou = overlap[j, i]
            if not compute_fp and iou > min_iou and dt[j, -1] > best_score:
                chosen, best_score = j, dt[j, -1]
            elif compute_fp and iou > min_iou and (iou > best_iou or chose_ignored) and ignored_dt[j] == 0:
                chosen, best_iou, chose_ignored = j, iou, False
            elif compute_fp and iou > min_iou and chosen == -1 and ignored_dt[j] == 1:
                chosen, chose_ignored = j, True
        if chosen == -1:
            if ignored_gt[i] == 0:
                fn += 1
        elif ignored_gt[i] == 1 or ignored_dt[chosen] == 1:
            assigned[chosen] = True
        else:
            assigned[chosen] = True
            tp += 1
            thresholds[count] = dt[chosen, -1]
            count += 1
    if compute_fp:
        for j in range(len(dt)):
            if not assigned[j] and ignored_dt[j] == 0 and dt[j, -1] >= threshold and fp_eligible[j]:
                fp += 1
    # KITTI's pinned DontCare FP suppression applies only to image AP, not BEV/3D.
    return tp, fp, fn, thresholds[:count]


def bin_masks(values, *, distance=None, count=None, cutoffs=None):
    if distance is not None:
        lower, upper = distance
        array = np.asarray(values, dtype=np.float64)
        return (array >= lower) & (True if upper is None else array < upper)
    if count is not None:
        return count_bin(values, cutoffs) == count
    return np.ones(len(values), dtype=bool)


def bin_ap(evaluator, gt_annos, dt_annos, overlaps, gt_masks, dt_masks, class_id, difficulty, metric,
           *, stats=statistics):
    """Return one bin using official cleaning, threshold sampling and R40 interpolation."""
    if metric not in (1, 2):
        raise ValueError("Custom subgroup metrics support BEV/3D only")
    prepared = evaluator._prepare_data(gt_annos, dt_annos, class_id, difficulty)
    gt_data, dt_data, ignored_gt, ignored_dt = prepared[:4]
    positives, predictions, frames, score_samples = 0, 0, [], []
    min_iou = .7 if class_id == 0 else .5
    for i in range(len(gt_annos)):
        flags = ignored_gt[i].copy()
        out = (flags == 0) & ~np.asarray(gt_masks[i], dtype=bool)
        # Only new out-of-bin exclusions move: preserve original difficulty/Van rules.
        order = np.concatenate((np.flatnonzero(~out), np.flatnonzero(out)))
        flags[out] = 1
        flags = flags[order]
        data, overlap = gt_data[i][order], overlaps[i][:, order]
        keep_fp = np.asarray(dt_masks[i], dtype=bool)
        frames.append((overlap, data, dt_data[i], flags, ignored_dt[i], keep_fp))
        positives += int((flags == 0).sum())
        predictions += int(((ignored_dt[i] == 0) & keep_fp).sum())
        score_samples.extend(stats(*frames[-1], min_iou, 0., False)[3].tolist())
    precision = np.zeros(41)
    if positives:
        thresholds = evaluator.get_thresholds(np.asarray(score_samples), positives)
        for i, threshold in enumerate(thresholds):
            tp, fp = 0, 0
            for frame in frames:
                a, b, _, _ = stats(*frame, min_iou, threshold, True)
                tp, fp = tp + a, fp + b
            precision[i] = tp / (tp + fp) if tp + fp else 0.
        for i in range(len(thresholds)):
            precision[i] = precision[i:].max()
    totals = np.zeros(3, dtype=np.int64)
    for frame in frames:
        totals += np.asarray(stats(*frame, min_iou, 0., True)[:3], dtype=np.int64)
    ap = float(evaluator.get_mAP_R40(precision)) if positives else None
    return dict(ap_r40=ap, gt_count=positives, prediction_count=predictions,
                tp=int(totals[0]), fp=int(totals[1]), fn=int(totals[2]))


def evaluate(evaluator, gt_annos, dt_annos, gt_ranges, dt_ranges, gt_counts, dt_counts, frozen):
    """Real evaluator CUDA overlaps; CPU tests inject matrices into the pinned source harness."""
    try:
        import numba
        compiled = numba.njit(statistics)
    except ImportError:  # CPU development environment: identical pure-Python rules
        compiled = statistics
    records = []
    definitions = [("distance", "near", (0, 20), None), ("distance", "mid", (20, 40), None),
                   ("distance", "far", (40, None), None), ("count", "low", None, 0),
                   ("count", "mid", None, 1), ("count", "high", None, 2)]
    for metric in (1, 2):
        overlaps = evaluator.calculate_iou_partly(dt_annos, gt_annos, metric)[0]
        for class_id, name in enumerate(CLASSES):
            cutoffs = frozen["classes"][name]
            for difficulty, label in enumerate(DIFFICULTIES):
                for kind, bin_id, distance, count in definitions:
                    gt_values = gt_ranges if kind == "distance" else gt_counts
                    dt_values = dt_ranges if kind == "distance" else dt_counts
                    gt_masks = [bin_masks(v, distance=distance, count=count, cutoffs=cutoffs) for v in gt_values]
                    dt_masks = [bin_masks(v, distance=distance, count=count, cutoffs=cutoffs) for v in dt_values]
                    result = bin_ap(evaluator, gt_annos, dt_annos, overlaps, gt_masks, dt_masks,
                                    class_id, difficulty, metric, stats=compiled)
                    records.append(dict(label="custom_stratified_validation", kind=kind, bin=bin_id,
                        range=list(distance) if distance is not None else None,
                        cutoffs=[cutoffs["c1"], cutoffs["c2"]] if kind == "count" else None,
                        class_name=name, difficulty=label, metric="bev" if metric == 1 else "3d", **result))
    return records
