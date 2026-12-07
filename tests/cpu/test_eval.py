"""CPU checks for the step-11 evaluator: stratified AP vs the pinned official matching, D17 bins,
and the result-driver helpers. Overlap matrices are injected (no CUDA IoU on CPU)."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import source_objects
from lion_m1plus.eval import stratified, counts, evaluate_run

EVAL = "external/LION/pcdet/datasets/kitti/kitti_object_eval_python/eval.py"


def _numba_stub():
    def jit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f
    return SimpleNamespace(jit=jit, njit=jit)


@pytest.fixture
def pinned_eval():
    return source_objects(EVAL, ["get_thresholds", "clean_data", "compute_statistics_jit", "_prepare_data", "get_mAP_R40"],
                          numba=_numba_stub())


def anno(n, names, heights=None, scores=None, gt=True):
    heights = heights if heights is not None else [60.] * n
    out = dict(name=np.array(names), bbox=np.array([[0., 0., 50., h] for h in heights]).reshape(n, 4),
               alpha=np.zeros(n), truncated=np.zeros(n), occluded=np.zeros(n, dtype=int))
    if not gt:
        out["score"] = np.array(scores)
    return out


def official_ap(ev, gts, dts, overlaps, class_id=0, difficulty=1, min_iou=.7):
    prepared = ev._prepare_data(gts, dts, class_id, difficulty)
    gt_data, dt_data, ig_gt, ig_dt, dc = prepared[:5]
    samples = []
    for i in range(len(gts)):
        samples += ev.compute_statistics_jit(overlaps[i], gt_data[i], dt_data[i], ig_gt[i], ig_dt[i], dc[i], 2,
                                             min_overlap=min_iou, thresh=0.0, compute_fp=False)[4].tolist()
    thresholds = ev.get_thresholds(np.array(samples), prepared[6])
    precision = np.zeros(41)
    for t, threshold in enumerate(thresholds):
        tp = fp = 0
        for i in range(len(gts)):
            r = ev.compute_statistics_jit(overlaps[i], gt_data[i], dt_data[i], ig_gt[i], ig_dt[i], dc[i], 2,
                                          min_overlap=min_iou, thresh=threshold, compute_fp=True)
            tp, fp = tp + r[0], fp + r[1]
        precision[t] = tp / (tp + fp) if tp + fp else 0
    for t in range(len(thresholds)):
        precision[t] = precision[t:].max()
    return float(ev.get_mAP_R40(precision))


def synthetic(rng, frames=6):
    gts, dts, overlaps = [], [], []
    for _ in range(frames):
        g, d = int(rng.integers(1, 4)), int(rng.integers(1, 5))
        gts.append(anno(g, ["Car"] * g))
        dts.append(anno(d, ["Car"] * d, scores=rng.uniform(.1, 1, d).round(3), gt=False))
        overlaps.append(rng.choice([0., .3, .75, .9], size=(d, g)))
    return gts, dts, overlaps


def test_single_all_inclusive_bin_reproduces_official_ap(pinned_eval):
    rng = np.random.default_rng(3)
    gts, dts, overlaps = synthetic(rng)
    everything = [np.ones(len(a["name"]), bool) for a in gts]
    every_dt = [np.ones(len(a["name"]), bool) for a in dts]
    result = stratified.bin_ap(pinned_eval, gts, dts, overlaps, everything, every_dt, 0, 1, 2)
    assert result["ap_r40"] == pytest.approx(official_ap(pinned_eval, gts, dts, overlaps), abs=1e-9)


def test_out_of_bin_prediction_never_suppresses_or_adds_fp(pinned_eval):
    gts = [anno(2, ["Car", "Car"])]
    dts = [anno(2, ["Car", "Car"], scores=[.9, .8], gt=False)]
    overlaps = [np.array([[.9, 0.], [0., .9]])]  # det0->gt0 (in bin), det1->gt1 (out of bin)
    gt_mask = [np.array([True, False])]
    dt_mask = [np.array([False, False])]  # both predictions' own centres outside the bin
    result = stratified.bin_ap(pinned_eval, gts, dts, overlaps, gt_mask, dt_mask, 0, 1, 2)
    assert result["gt_count"] == 1 and result["tp"] == 1 and result["fp"] == 0
    # Same AP as the official evaluator on the equivalent problem with the out-of-bin pair removed.
    reduced = official_ap(pinned_eval, [anno(1, ["Car"])], [anno(1, ["Car"], scores=[.9], gt=False)], [np.array([[.9]])])
    assert result["ap_r40"] == pytest.approx(reduced, abs=1e-9)
    # An unmatched prediction counts as FP only in its own bin.
    overlaps = [np.array([[.9, 0.], [0., 0.]])]
    in_bin = stratified.bin_ap(pinned_eval, gts, dts, overlaps, gt_mask, [np.array([True, True])], 0, 1, 2)
    out_bin = stratified.bin_ap(pinned_eval, gts, dts, overlaps, gt_mask, [np.array([True, False])], 0, 1, 2)
    assert in_bin["fp"] == 1 and out_bin["fp"] == 0


def test_d17_terciles_and_bins():
    samples = {"Car": list(range(30)), "Pedestrian": [0, 0, 0, 1, 2, 3], "Cyclist": [5, 5, 5]}
    cut = counts.fit_terciles(samples)
    assert cut["Car"]["c1"] == 9 and cut["Car"]["c2"] == 19 and cut["Car"]["bin_counts"] == [10, 10, 10]
    assert counts.count_bin([0, 9, 10, 19, 20], cut["Car"]).tolist() == [0, 0, 1, 1, 2]
    assert sum(cut["Cyclist"]["bin_counts"]) == 3  # ties may leave empty bins, never lose samples


def test_driver_helpers_align_rows():
    annos = dict(name=np.array(["Car", "Pedestrian", "DontCare"]), location=np.array([[3., 1, 4], [0, 0, 30], [-1000, -1000, -1000]]),
                 gt_boxes_lidar=np.array([[5., 0, 0, 4, 2, 2, 0], [30., 0, 0, .8, .6, 1.7, 0]]))
    rows = evaluate_run.gt_lidar_rows(annos)
    assert rows.shape == (3, 7) and (rows[2] == 0).all()
    calls = []
    counted = evaluate_run.counts_for_rows(lambda xyz, b: calls.append(len(b)) or np.full(len(b), 7), None, rows)
    assert counted.tolist() == [7, 7, 0] and calls == [2]
    import torch
    from lion_m1plus.eval.binding import parameter_counts
    model = torch.nn.Module()
    model.vfe = torch.nn.Linear(2, 2)
    model.roi_head = torch.nn.BatchNorm1d(2)
    assert parameter_counts(model) == dict(total=10, head=4)  # excludes BN running buffers
