"""Follow-up evaluation (evaluation only; read-only on runs; epoch 80; R2 and R3). Outputs: <D>/followup/.

  select   (1) held-out class-wise rule choice. On half_A (even frame IDs) ONLY, for each model and each class, pick
               the rule among A (s2), B (s1, refined box), C (sqrt(s1*s2), refined box) with the highest Moderate
               3D AP R40 of that class, scored from the saved score-fusion predictions (rule applied to all classes).
               Ties -> A, then C, then B. Writes chosen_rules.json BEFORE anything on half_B is computed.
  route    (1) one pass per model: per RoI, the score of the rule chosen for its predicted class (stage-1 roi_labels;
               boxes are the refined boxes for A, B and C), then the unchanged final filter + NMS. Rules A and C from the
               same pass. Tables on half_B and full val (3D + BEV R40).
  matched  (2) rules A and C with R0's post-processing: SCORE_THRESH 0.1, NMS_THRESH 0.01 (everything else unchanged).
  fp       (3) R3 rules A and C at SCORE_THRESH 0.3: classify every Pedestrian and Cyclist false positive (official
               Moderate matching), with s1, s2 of each final box recovered from its RoI.

  python followup.py select | route --arm R2|R3 | matched --arm R2|R3 | fp
"""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

B = Path("/home/aditya/varun_btp_r3_builder")
D = B / "results/final_R0_vs_R3_20261118T0339"
OUT = D / "followup"
FUSION = D / "score_fusion"
RUNS = dict(R2=B / "runs/r2_scratch_seed666", R3=B / "runs/r3_scratch_seed666")
CLASSES = ("Car", "Pedestrian", "Cyclist")
DIFF = ("Easy", "Moderate", "Hard")
LION = B / "external/LION"


def kitti():
    sys.path[:0] = [str(LION / "tools"), str(LION), str(B)]
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    return kitti_eval


def gt_and_ids():
    infos = pickle.loads((Path("/home/aditya/varun_btp/datasets/kitti_prepared") / "kitti_infos_val.pkl").read_bytes())
    return [copy.deepcopy(i["annos"]) for i in infos], [i["point_cloud"]["lidar_idx"] for i in infos]


def halves(ids):
    return dict(full=list(range(len(ids))), half_A=[i for i, f in enumerate(ids) if int(f) % 2 == 0],
                half_B=[i for i, f in enumerate(ids) if int(f) % 2 == 1])


def table(kitti_eval, gt, dt, idx):
    _, ap = kitti_eval.get_official_eval_result([gt[i] for i in idx], [dt[i] for i in idx], list(CLASSES))
    t = {}
    for m in ("3d", "bev"):
        for c in CLASSES:
            t[f"{m}_{c}"] = [float(ap[f"{c}_{m}/{d.lower()}_R40"]) for d in DIFF]
        t[f"{m}_mAP_moderate"] = float(np.mean([t[f"{m}_{c}"][1] for c in CLASSES]))
    return t


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- 1. selection on half_A only
def select():
    OUT.mkdir(exist_ok=True)
    if (OUT / "chosen_rules.json").exists():
        raise SystemExit("chosen_rules.json already exists; selection is done once")
    kitti_eval = kitti()
    gt, ids = gt_and_ids()
    idx = halves(ids)["half_A"]
    result = dict(created=datetime.datetime.now().astimezone().isoformat(), split="half_A (even frame IDs)",
                  frames=len(idx), criterion="Moderate 3D AP R40 of the class; ties -> A, then C, then B",
                  half_B_touched=False, models={})
    for arm in ("R2", "R3"):
        scores, sources = {}, {}
        for rule in ("A", "B", "C"):
            path = FUSION / f"score_fusion_{arm}_rule{rule}_result.pkl"
            dt = pickle.loads(path.read_bytes())
            assert [str(d["frame_id"]) for d in dt] == ids
            scores[rule] = table(kitti_eval, gt, dt, idx)
            sources[rule] = dict(path=str(path), sha256=sha(path))
        chosen = {}
        for c in CLASSES:
            ranked = sorted("ACB", key=lambda r: -scores[r][f"3d_{c}"][1])  # stable: ties keep A, C, B order
            chosen[c] = ranked[0]
        result["models"][arm] = dict(chosen=chosen, half_A_moderate_3d={r: {c: scores[r][f"3d_{c}"][1] for c in CLASSES} for r in "ABC"},
                                     half_A_tables=scores, sources=sources)
    (OUT / "chosen_rules.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [f"# Held-out class-wise routing: rule choice (written {result['created']}, before any half_B evaluation)", "",
             "Selection on half_A (even frame IDs, %d frames) only; criterion: per-class Moderate 3D AP R40." % len(idx), ""]
    for arm, m in result["models"].items():
        lines.append(f"## {arm}: chosen " + ", ".join(f"{c} -> {r}" for c, r in m["chosen"].items()))
        lines.append("| Class | A | B | C |")
        lines.append("|---|---|---|---|")
        for c in CLASSES:
            lines.append(f"| {c} | " + " | ".join("%.2f" % m["half_A_moderate_3d"][r][c] for r in "ABC") + " |")
        lines.append("")
    (OUT / "chosen_rules_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- shared GPU pass helpers
def load_probe():
    spec = importlib.util.spec_from_file_location("gpu_probe", D / "code/gpu_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.RUNS["R2"] = (RUNS["R2"], "R2")
    return probe


def rule_logits(bd, rule):
    s1, s2 = bd["roi_scores"].unsqueeze(-1), bd["batch_cls_preds"]
    if rule == "A":
        return s2
    if rule == "B":
        return s1
    p = torch.sqrt(torch.sigmoid(s1) * torch.sigmoid(s2)).clamp(1e-7, 1 - 1e-7)
    return torch.logit(p)


def with_rule(bd, rule_by_class):
    """rule_by_class: str (same rule for all) or {class_id: rule}."""
    alt = dict(bd)
    valid = bd["roi_valid_mask"][..., None]
    if isinstance(rule_by_class, str):
        logits = rule_logits(bd, rule_by_class)
    else:
        logits = bd["batch_cls_preds"].clone()
        for cid, rule in rule_by_class.items():
            m = (bd["roi_labels"] == cid)[..., None]
            logits = torch.where(m, rule_logits(bd, rule), logits)
    alt["batch_cls_preds"] = logits.masked_fill(~valid, -1e4)
    return alt


def run_pass(arm, variants, post=None, keep_scores=False):
    """variants: {name: rule spec}. Returns cfg, dataset, {name: det_annos}."""
    probe = load_probe()
    cfg, dataset, loader, model = probe.setup(arm)
    if post:
        model.model_cfg.POST_PROCESSING.SCORE_THRESH = post["SCORE_THRESH"]
        model.model_cfg.POST_PROCESSING.NMS_CONFIG.NMS_THRESH = post["NMS_THRESH"]
    names = cfg.CLASS_NAMES
    det = {k: [] for k in variants}
    with torch.no_grad():
        for batch in loader:
            batch = probe.to_gpu(batch)
            bd = batch
            for module in model.module_list:
                bd = module(bd)
            for name, spec in variants.items():
                preds, _ = model.post_processing(with_rule(bd, spec))
                annos = dataset.generate_prediction_dicts(batch, preds, names, output_path=None)
                if keep_scores:
                    for b, (pred, anno) in enumerate(zip(preds, annos)):
                        valid = bd["roi_valid_mask"][b]
                        boxes = bd["batch_box_preds"][b][valid]
                        s1 = torch.sigmoid(bd["roi_scores"][b][valid])
                        s2 = torch.sigmoid(bd["batch_cls_preds"][b][valid, 0])
                        if len(pred["pred_boxes"]):
                            eq = (pred["pred_boxes"][:, None, :] == boxes[None, :, :]).all(-1)
                            assert bool(eq.any(1).all()), "final box not traced to its RoI"
                            j = eq.float().argmax(1)
                            anno["s1"], anno["s2"] = s1[j].cpu().numpy(), s2[j].cpu().numpy()
                        else:
                            anno["s1"], anno["s2"] = np.zeros(0), np.zeros(0)
                det[name] += annos
    return cfg, dataset, det


# ---------------------------------------------------------------- 1. routing on half_B + full
def route(arm):
    chosen_file = OUT / "chosen_rules.json"
    chosen = json.loads(chosen_file.read_text())["models"][arm]["chosen"]
    spec = {CLASSES.index(c) + 1: r for c, r in chosen.items()}
    _, dataset, det = run_pass(arm, dict(A="A", C="C", routed=spec))
    kitti_eval = kitti()
    gt, ids = gt_and_ids()
    h = halves(ids)
    res = dict(arm=arm, chosen=chosen, chosen_rules_sha256=sha(chosen_file), tables={})
    for split in ("half_B", "full"):
        for k in det:
            res["tables"][f"{k}|{split}"] = table(kitti_eval, gt, det[k], h[split])
    (OUT / f"heldout_routing_{arm}.json").write_text(json.dumps(res, indent=2) + "\n")
    for k in det:
        with open(OUT / f"heldout_routing_{arm}_{k}_result.pkl", "wb") as f:
            pickle.dump(det[k], f)
    print(json.dumps({k: v["3d_mAP_moderate"] for k, v in res["tables"].items()}, indent=1))


# ---------------------------------------------------------------- 2. matched post-processing
def matched(arm):
    post = dict(SCORE_THRESH=0.1, NMS_THRESH=0.01)
    _, dataset, det = run_pass(arm, dict(A="A", C="C"), post=post)
    kitti_eval = kitti()
    gt, ids = gt_and_ids()
    res = dict(label="matched post-processing", arm=arm, post_processing=dict(post, source="R0.yaml MODEL.POST_PROCESSING",
               unchanged="NMS_TYPE nms_gpu, class-agnostic, PRE 4096, POST 500; stage-1 proposal NMS unchanged"),
               tables={k: table(kitti_eval, gt, det[k], halves(ids)["full"]) for k in det},
               predictions={k: int(sum(len(d["name"]) for d in det[k])) for k in det})
    (OUT / f"matched_postproc_{arm}.json").write_text(json.dumps(res, indent=2) + "\n")
    for k in det:
        with open(OUT / f"matched_postproc_{arm}_rule{k}_result.pkl", "wb") as f:
            pickle.dump(det[k], f)
    print(json.dumps({k: v["3d_mAP_moderate"] for k, v in res["tables"].items()}, indent=1))


# ---------------------------------------------------------------- 3. false-positive breakdown
def match_frame(kitti_eval, overlaps, gt_anno, dt_anno, class_id, scores):
    """Official Moderate matching with compute_fp=True semantics (eval.compute_statistics_jit), per detection.
    Returns (fp mask over detections, gt assigned-det index or -1, ignored_gt, ignored_dt)."""
    _, ig_gt, ig_dt, _ = kitti_eval.clean_data(gt_anno, dt_anno, class_id, 1)
    ig_gt, ig_dt = np.asarray(ig_gt), np.asarray(ig_dt)
    nd = len(scores)
    assigned = np.zeros(nd, dtype=bool)
    gt_match = -np.ones(len(ig_gt), dtype=int)
    min_iou = 0.7 if class_id == 0 else 0.5
    for i in range(len(ig_gt)):
        if ig_gt[i] == -1:
            continue
        chosen, best_iou, chose_ignored = -1, 0.0, False
        for j in range(nd):
            if ig_dt[j] == -1 or assigned[j] or scores[j] < 0.3:
                continue
            iou = overlaps[j, i]
            if iou > min_iou and (iou > best_iou or chose_ignored) and ig_dt[j] == 0:
                chosen, best_iou, chose_ignored = j, iou, False
            elif iou > min_iou and chosen == -1 and ig_dt[j] == 1:
                chosen, chose_ignored = j, True
        if chosen >= 0:
            assigned[chosen] = True
            if ig_gt[i] == 0:
                gt_match[i] = chosen
    fp = (~assigned) & (ig_dt == 0) & (np.asarray(scores) >= 0.3)
    return fp, gt_match, ig_gt, ig_dt


def area_overlap_2d(a, b):
    """intersection / area(a) for 2D image boxes a (N,4), b (M,4)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(area[:, None], 1e-6)


def cam_boxes(a, rows=None):
    loc, dim, rot = np.asarray(a["location"]), np.asarray(a["dimensions"]), np.asarray(a["rotation_y"])
    if rows is not None:
        loc, dim, rot = loc[rows], dim[rows], rot[rows]
    return np.concatenate([loc.reshape(-1, 3), dim.reshape(-1, 3), rot.reshape(-1, 1)], axis=1)


def bev_cam(b):
    return b[:, [0, 2, 3, 5, 6]]


def fp_breakdown():
    _, dataset, det = run_pass("R3", dict(A="A", C="C"), keep_scores=True)
    kitti_eval = kitti()
    gt, ids = gt_and_ids()
    report = dict(definition=FP_DEFINITION, results={})
    rows = []
    for rule, dts in det.items():
        for cls, cid, confuse in (("Pedestrian", 1, ("Cyclist", "Car")), ("Cyclist", 2, ("Pedestrian", "Car"))):
            overlaps3d = kitti_eval.calculate_iou_partly(dts, gt, 2, 100)[0]
            for f in range(len(gt)):
                g, d = gt[f], dts[f]
                if not len(d["name"]):
                    continue
                scores = np.asarray(d["score"])
                fp, gt_match, ig_gt, ig_dt = match_frame(kitti_eval, overlaps3d[f], g, d, cid, scores)
                if not fp.any():
                    continue
                gnames = np.asarray(g["name"])
                real = np.nonzero(gnames != "DontCare")[0]
                gcam = cam_boxes(g, real)
                dcam = cam_boxes(d)
                bev = kitti_eval.bev_box_overlap(bev_cam(dcam), bev_cam(gcam), -1) if len(real) else np.zeros((len(dcam), 0))
                dc = np.nonzero(gnames == "DontCare")[0]
                dc_cov = area_overlap_2d(np.asarray(d["bbox"]).reshape(-1, 4), np.asarray(g["bbox"])[dc].reshape(-1, 4))
                same = [i for i in range(len(ig_gt)) if ig_gt[i] == 0]
                ignored_same = [i for i in range(len(ig_gt)) if ig_gt[i] == 1]
                for j in np.nonzero(fp)[0]:
                    ov = overlaps3d[f][j]
                    cat, detail = None, ""
                    unmatched = [i for i in same if gt_match[i] == -1]
                    matched_ = [i for i in same if gt_match[i] >= 0]
                    if unmatched and max(ov[i] for i in unmatched) >= 0.25:
                        cat = "a_localisation"; detail = "%.3f" % max(ov[i] for i in unmatched)
                    elif matched_ and max(ov[i] for i in matched_) >= (0.5 if cid else 0.7):
                        i = max(matched_, key=lambda i: ov[i])
                        cat = "b_duplicate"; detail = "matched_box_score_higher=%s" % (scores[gt_match[i]] > scores[j])
                    else:
                        conf = [(k, bev[j, k]) for k, r in enumerate(real) if gnames[r] in confuse and bev[j, k] >= 0.3]
                        if conf:
                            cat = "c_class_confusion"; detail = gnames[real[max(conf, key=lambda x: x[1])[0]]]
                        elif (len(dc) and dc_cov[j].max() >= 0.5) or (ignored_same and max(ov[i] for i in ignored_same) >= 0.25):
                            cat = "d_dontcare_or_ignored"
                            detail = "dontcare_2d" if len(dc) and dc_cov[j].max() >= 0.5 else "ignored_gt_" + str(gnames[max(ignored_same, key=lambda i: ov[i])])
                        else:
                            cat = "e_background"
                    loc = np.asarray(d["location"])[j]
                    rng = float(np.hypot(loc[0], loc[2]))  # camera x/z = LiDAR BEV range up to the small sensor offset
                    rows.append(dict(rule=rule, class_name=cls, frame=ids[f], score=float(scores[j]), s1=float(d["s1"][j]),
                                     s2=float(d["s2"][j]), range_m=rng, category=cat, detail=detail))
    import csv
    with open(OUT / "fp_breakdown_R3_detections.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = []
    for rule in det:
        for cls in ("Pedestrian", "Cyclist"):
            for bin_label, lo, hi in (("all", 0, 1e9), ("0-20m", 0, 20), ("20-40m", 20, 40), ("40m+", 40, 1e9)):
                sel = [r for r in rows if r["rule"] == rule and r["class_name"] == cls and lo <= r["range_m"] < hi]
                for cat in ("a_localisation", "b_duplicate", "c_class_confusion", "d_dontcare_or_ignored", "e_background", "total"):
                    s = sel if cat == "total" else [r for r in sel if r["category"] == cat]
                    summary.append(dict(rule=rule, class_name=cls, distance=bin_label, category=cat, count=len(s),
                                        mean_s1=float(np.mean([r["s1"] for r in s])) if s else None,
                                        mean_s2=float(np.mean([r["s2"] for r in s])) if s else None,
                                        mean_final_score=float(np.mean([r["score"] for r in s])) if s else None))
    with open(OUT / "fp_breakdown_R3_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    report["results"] = summary
    (OUT / "fp_breakdown_R3.json").write_text(json.dumps(report, indent=2) + "\n")
    for r in summary:
        if r["distance"] == "all":
            print(r)


FP_DEFINITION = """False positives: final detections of the class with score >= 0.3 that the official evaluator's Moderate
matching (compute_statistics_jit, compute_fp=True, 3D IoU 0.5 for Pedestrian/Cyclist) leaves unassigned and not ignored.
Each FP gets the FIRST category that applies:
 (a) localisation: 3D IoU in [0.25, 0.5) with a same-class Moderate GT that no detection matched
 (b) duplicate: 3D IoU >= 0.5 with a same-class GT that is already matched by another detection (detail records whether
     the matched box has the higher score; the official evaluator assigns by IoU, not by score)
 (c) class confusion: BEV IoU >= 0.3 with a GT of the confusable classes (Pedestrian FP: Cyclist or Car; Cyclist FP:
     Pedestrian or Car); detail = that GT class
 (d) DontCare / ignored: >= 50% of the detection's 2D image box inside a DontCare box, or 3D IoU >= 0.25 with a
     same-class GT the evaluator ignores at Moderate (too hard, or Person_sitting/Van similar classes)
 (e) background: none of the above
s1 = sigmoid(stage-1 RoI score), s2 = sigmoid(stage-2 rcnn_cls) of the RoI that produced the final box (traced by exact
box equality). Distance = sqrt(x^2 + z^2) of the box centre in camera coordinates (0-20 / 20-40 / 40+ m)."""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("select", "route", "matched", "fp"))
    p.add_argument("--arm", choices=("R2", "R3"))
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.action == "select":
        select()
    elif a.action == "route":
        route(a.arm)
    elif a.action == "matched":
        matched(a.arm)
    else:
        fp_breakdown()
