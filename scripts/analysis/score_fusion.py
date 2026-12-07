"""Score-fusion evaluation (inference/eval only), R2 and R3 epoch 80, full KITTI val (3,769 frames).

Rules fixed in advance, identical for all classes (no weights, no per-class choices):
  A  s2               stage-2 rcnn_cls probability (current behaviour; must reproduce the stored result.pkl)
  B  s1               stage-1 (RPN) class probability of the box's RoI, with the refined box
  C  sqrt(s1 * s2)    geometric-mean fusion, refined box
s1 = sigmoid(roi_scores) (stage-1 max-class logit kept by the proposal layer), s2 = sigmoid(rcnn_cls logit).
Boxes, labels, valid mask, SCORE_THRESH 0.3 and NMS (nms_gpu, 0.1, pre 4096 / post 500) are untouched: only the
score fed to the model's own post_processing changes. That post_processing applies sigmoid, so B passes the
stage-1 logit and C passes logit(sqrt(s1*s2)) (clamped to [1e-7, 1-1e-7]); sigmoid recovers the fused score.

Pedestrian TP/FP at score >= 0.3 use the official evaluator's own code path (calculate_iou_partly(dt, gt, metric)
+ _prepare_data + compute_statistics_jit with thresh=0.3, compute_fp=True), 3D and BEV, IoU 0.5, per difficulty.

  python score_fusion.py --arm R2|R3 --out <dir>
"""
import argparse
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import torch

B = Path("/home/aditya/varun_btp_r3_builder")
D = B / "results/final_R0_vs_R3_20261118T0339"
RUNS = dict(R2=B / "runs/r2_scratch_seed666", R3=B / "runs/r3_scratch_seed666")
RULES = ("A", "B", "C")
DIFF = ("Easy", "Moderate", "Hard")


def load_probe():
    spec = importlib.util.spec_from_file_location("gpu_probe", D / "code/gpu_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUNS["R2"] = (RUNS["R2"], "R2")
    return mod


def ped_counts(kitti_eval, gt_annos, dt_annos):
    out = {}
    for metric, name in ((2, "3d"), (1, "bev")):
        overlaps = kitti_eval.calculate_iou_partly(dt_annos, gt_annos, metric, 100)[0]
        for d, label in enumerate(DIFF):
            gts, dts, ign_gt, ign_dt, dcs, _, n_valid = kitti_eval._prepare_data(gt_annos, dt_annos, 1, d)
            tp = fp = fn = 0
            for i in range(len(gt_annos)):
                a, b, c, _, _ = kitti_eval.compute_statistics_jit(overlaps[i], gts[i], dts[i], ign_gt[i], ign_dt[i], dcs[i],
                                                                  metric, 0.5, thresh=0.3, compute_fp=True)
                tp, fp, fn = tp + a, fp + b, fn + c
            out[f"{name}_{label}"] = dict(tp=int(tp), fp=int(fp), fn=int(fn), valid_gt=int(n_valid),
                                          precision=float(tp / (tp + fp)) if tp + fp else None)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("R2", "R3"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    probe = load_probe()
    cfg, dataset, loader, model = probe.setup(args.arm)
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    names = cfg.CLASS_NAMES
    det = {r: [] for r in RULES}
    with torch.no_grad():
        for batch in loader:
            batch = probe.to_gpu(batch)
            bd = batch
            for module in model.module_list:
                bd = module(bd)
            valid = bd["roi_valid_mask"][..., None]
            s1_logit = bd["roi_scores"].unsqueeze(-1)
            s2_logit = bd["batch_cls_preds"]
            fused = torch.sqrt(torch.sigmoid(s1_logit) * torch.sigmoid(s2_logit)).clamp(1e-7, 1 - 1e-7)
            for rule, logits in (("A", None), ("B", s1_logit), ("C", torch.logit(fused))):
                alt = dict(bd)
                if logits is not None:
                    alt["batch_cls_preds"] = logits.masked_fill(~valid, -1e4)
                preds, _ = model.post_processing(alt)
                det[rule] += dataset.generate_prediction_dicts(batch, preds, names, output_path=None)
    import copy
    gt_annos = [copy.deepcopy(info["annos"]) for info in dataset.kitti_infos]
    results = {}
    for rule in RULES:
        _, ap = kitti_eval.get_official_eval_result(gt_annos, det[rule], list(names))
        table = {}
        for metric in ("3d", "bev"):
            for cls in names:
                table[f"{metric}_{cls}"] = [float(ap[f"{cls}_{metric}/{d.lower()}_R40"]) for d in DIFF]
            table[f"{metric}_mAP_moderate"] = float(np.mean([table[f"{metric}_{c}"][1] for c in names]))
        results[rule] = dict(ap_r40=table, predictions=int(sum(len(d["name"]) for d in det[rule])),
                             pedestrian_at_0_3=ped_counts(kitti_eval, gt_annos, det[rule]))
    # Rule A must reproduce the stored registered evaluation.
    stored = pickle.loads((RUNS[args.arm] / f"output/{args.arm}/default/eval/eval_with_train/epoch_80/val/result.pkl").read_bytes())
    same = [len(a["name"]) == len(b["name"]) for a, b in zip(stored, det["A"])]
    diffs = [float(np.abs(a["boxes_lidar"] - b["boxes_lidar"]).max()) for a, b in zip(stored, det["A"]) if len(a["name"]) and len(a["name"]) == len(b["name"])]
    sdiffs = [float(np.abs(a["score"] - b["score"]).max()) for a, b in zip(stored, det["A"]) if len(a["name"]) and len(a["name"]) == len(b["name"])]
    _, ap_stored = kitti_eval.get_official_eval_result(gt_annos, stored, list(names))
    stored_tab = {f"3d_{c}": [float(ap_stored[f"{c}_3d/{d.lower()}_R40"]) for d in DIFF] for c in names}
    results["A_reproduces_stored"] = dict(frames=len(stored), frames_same_box_count=int(sum(same)),
        max_abs_box_diff=max(diffs) if diffs else 0.0, max_abs_score_diff=max(sdiffs) if sdiffs else 0.0,
        stored_ap_3d_r40=stored_tab,
        max_abs_ap_diff_3d=max(abs(stored_tab[k][i] - results["A"]["ap_r40"][k][i]) for k in stored_tab for i in range(3)))
    results["definition"] = __doc__
    (out / f"score_fusion_{args.arm}.json").write_text(json.dumps(results, indent=2) + "\n")
    for rule in RULES:
        with open(out / f"score_fusion_{args.arm}_rule{rule}_result.pkl", "wb") as f:
            pickle.dump(det[rule], f)
    print(json.dumps({r: results[r]["ap_r40"] for r in RULES} | {"check": results["A_reproduces_stored"]}, indent=1))


if __name__ == "__main__":
    main()
