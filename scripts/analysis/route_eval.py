"""Class-wise routing, Pedestrian from stage 1 (evaluation only; read-only on runs; epoch 80).

Rule (fixed; uses only the predicted class = stage-1 roi_labels, never GT):
  RoIs predicted Pedestrian -> stage-1 box (rois) + stage-1 score s1 = sigmoid(roi_scores)   [item-10 bypass construction]
  RoIs predicted Car/Cyclist -> stage-2 refined box + s2 = sigmoid(rcnn_cls)                 [unchanged]
then the model's own final post-processing (SCORE_THRESH 0.3, class-agnostic nms_gpu 0.1, pre 4096 / post 500).
Rule A (s2 + refined box for all classes) is produced in the SAME forward pass, so A vs routed differs only by the
rule; the stored registered result.pkl is also scored for reference (its AP differs slightly from a batch-1 pass).
Splits: full val (3,769), half_A = even frame IDs, half_B = odd frame IDs; official evaluator, R40, 3D + BEV.

  python route_eval.py --arm R2|R3 --out <dir>
"""
import argparse
import copy
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import torch

B = Path("/home/aditya/varun_btp_r3_builder")
D = B / "results/final_R0_vs_R3_20261118T0339"
RUNS = dict(R2=B / "runs/r2_scratch_seed666", R3=B / "runs/r3_scratch_seed666")
DIFF = ("Easy", "Moderate", "Hard")
PED = 2  # class id (1-based) of Pedestrian in CLASS_NAMES [Car, Pedestrian, Cyclist]


def route(bd):
    """batch_dict copy with Pedestrian RoIs taken from stage 1."""
    alt = dict(bd)
    ped = (bd["roi_labels"] == PED)[..., None]
    valid = bd["roi_valid_mask"][..., None]
    alt["batch_box_preds"] = torch.where(ped, bd["rois"], bd["batch_box_preds"]).masked_fill(~valid, 0)
    alt["batch_cls_preds"] = torch.where(ped, bd["roi_scores"].unsqueeze(-1), bd["batch_cls_preds"]).masked_fill(~valid, -1e4)
    return alt


def table(kitti_eval, gt, dt, names):
    _, ap = kitti_eval.get_official_eval_result(gt, dt, list(names))
    t = {}
    for m in ("3d", "bev"):
        for c in names:
            t[f"{m}_{c}"] = [float(ap[f"{c}_{m}/{d.lower()}_R40"]) for d in DIFF]
        t[f"{m}_mAP_moderate"] = float(np.mean([t[f"{m}_{c}"][1] for c in names]))
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("R2", "R3"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("gpu_probe", D / "code/gpu_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.RUNS["R2"] = (RUNS["R2"], "R2")
    cfg, dataset, loader, model = probe.setup(args.arm)
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    names = cfg.CLASS_NAMES
    det = dict(A=[], routed=[])
    with torch.no_grad():
        for batch in loader:
            batch = probe.to_gpu(batch)
            bd = batch
            for module in model.module_list:
                bd = module(bd)
            pa, _ = model.post_processing(bd)
            pr, _ = model.post_processing(route(bd))
            det["A"] += dataset.generate_prediction_dicts(batch, pa, names, output_path=None)
            det["routed"] += dataset.generate_prediction_dicts(batch, pr, names, output_path=None)
    for k in ("A", "routed"):
        with open(out / f"route_ped_stage1_{args.arm}_{k}_result.pkl", "wb") as f:
            pickle.dump(det[k], f)
    det["A_stored"] = pickle.loads((RUNS[args.arm] / f"output/{args.arm}/default/eval/eval_with_train/epoch_80/val/result.pkl").read_bytes())
    gt = [copy.deepcopy(i["annos"]) for i in dataset.kitti_infos]
    ids = [str(f) for f in dataset.sample_id_list]
    assert all([str(d["frame_id"]) for d in det[k]] == ids for k in det)
    halves = dict(full=list(range(len(ids))), half_A=[i for i, f in enumerate(ids) if int(f) % 2 == 0],
                  half_B=[i for i, f in enumerate(ids) if int(f) % 2 == 1])
    res = dict(definition=__doc__, frames={h: len(v) for h, v in halves.items()}, tables={})
    for h, idx in halves.items():
        for k in det:
            res["tables"][f"{k}|{h}"] = table(kitti_eval, [gt[i] for i in idx], [det[k][i] for i in idx], names)
    # Car/Cyclist change A -> routed (same forward pass, so only the rule differs).
    change = {}
    for c in ("Car", "Cyclist", "Pedestrian"):
        frames_changed = boxes_a = boxes_r = 0
        for a, r in zip(det["A"], det["routed"]):
            # np.asarray(...).astype(str): a frame with no detections has an empty float array, where "== c" is a scalar.
            ma, mr = np.asarray(a["name"]).astype(str) == c, np.asarray(r["name"]).astype(str) == c
            boxes_a += int(ma.sum()); boxes_r += int(mr.sum())
            if ma.sum() != mr.sum() or not np.allclose(np.sort(a["score"][ma]), np.sort(r["score"][mr])):
                frames_changed += 1
        change[c] = dict(boxes_rule_A=boxes_a, boxes_routed=boxes_r, frames_with_any_change=frames_changed)
    res["class_box_changes_A_vs_routed"] = change
    res["note_on_changes"] = ("Final NMS is class-agnostic (MULTI_CLASSES_NMS false, nms_gpu 0.1): a Pedestrian box moved/re-scored "
                              "by the routing can suppress, or stop suppressing, an overlapping Car/Cyclist box. That is the only "
                              "path by which Car/Cyclist output can change.")
    (out / f"route_ped_stage1_{args.arm}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(dict(change=change, mAP={k: v["3d_mAP_moderate"] for k, v in res["tables"].items()}), indent=1))


if __name__ == "__main__":
    main()
