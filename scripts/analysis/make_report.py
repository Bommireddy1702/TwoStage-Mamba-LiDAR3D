"""Assemble REPORT.md, breakdown tables/figures and MANIFEST from the measured outputs in this folder.

Any missing input is reported as NOT AVAILABLE with the reason recorded in pending.json (if present).
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1]
B = Path("/home/aditya/varun_btp_r3_builder")
R0RUN = Path("/home/aditya/varun_btp/runs/r0_seed666")
R3RUN = B / "runs/r3_scratch_seed666"
CLASSES = ("Car", "Pedestrian", "Cyclist")
DIFFS = ("Easy", "Moderate", "Hard")
COLORS = dict(R0="#1f77b4", R3="#d62728")
LOW_COUNT = 50
PENDING = json.loads((OUT / "pending.json").read_text()) if (OUT / "pending.json").exists() else {}


def load(name):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else None


def na(item, default="output file not produced"):
    return f"**NOT AVAILABLE** — {PENDING.get(item, default)}"


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def f2(x, signed=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def stratified_tables():
    data = {arm: load(f"stratified_{arm}.json") for arm in ("R0", "R3")}
    if not all(data.values()):
        return None, None
    recs = {arm: data[arm]["metrics"]["stratified"] for arm in data}
    official_check = {arm: data[arm]["metrics"]["official"] for arm in data}
    rows = []
    for r0 in recs["R0"]:
        match = [r for r in recs["R3"] if all(r[k] == r0[k] for k in ("kind", "bin", "class_name", "difficulty", "metric"))]
        r3 = match[0]
        rows.append(dict(kind=r0["kind"], bin=r0["bin"], range_m=r0["range"], count_cutoffs=r0["cutoffs"],
                         class_name=r0["class_name"], difficulty=r0["difficulty"], metric=r0["metric"],
                         gt_objects=r0["gt_count"], R0_ap_r40=r0["ap_r40"], R3_ap_r40=r3["ap_r40"],
                         diff=(r3["ap_r40"] - r0["ap_r40"]) if None not in (r0["ap_r40"], r3["ap_r40"]) else None,
                         R0_predictions=r0["prediction_count"], R3_predictions=r3["prediction_count"],
                         R0_tp=r0["tp"], R3_tp=r3["tp"], R0_fn=r0["fn"], R3_fn=r3["fn"]))
    with (OUT / "breakdown_stratified.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    for kind, title, name in (("distance", "distance from sensor", "fig_breakdown_distance"),
                              ("count", "points per object (frozen train-only terciles)", "fig_breakdown_points")):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        for ax, cls in zip(axes, CLASSES):
            sel = [r for r in rows if r["kind"] == kind and r["class_name"] == cls and r["metric"] == "3d" and r["difficulty"] == "Moderate"]
            x = np.arange(len(sel)); w = .38
            ax.bar(x - w / 2, [r["R0_ap_r40"] or 0 for r in sel], w, color=COLORS["R0"], label="R0")
            ax.bar(x + w / 2, [r["R3_ap_r40"] or 0 for r in sel], w, color=COLORS["R3"], label="R3")
            for xi, r in zip(x, sel):
                if r["diff"] is not None:
                    ax.annotate(f"{r['diff']:+.1f}", (xi, max(r["R0_ap_r40"], r["R3_ap_r40"]) + 1.5), ha="center", fontsize=9,
                                color="green" if r["diff"] > 0 else "red")
            labels = []
            for r in sel:
                tag = r["bin"] if kind == "count" else {"near": "0-20 m", "mid": "20-40 m", "far": "40+ m"}[r["bin"]]
                warn = " (low n)" if r["gt_objects"] < LOW_COUNT else ""
                labels.append(f"{tag}\nn={r['gt_objects']}{warn}")
            ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
            ax.set_ylim(0, 105); ax.set_ylabel("3D AP R40, Moderate (%)"); ax.set_title(cls); ax.grid(axis="y", alpha=.3); ax.legend()
        fig.suptitle(f"KITTI val, epoch 80: 3D AP R40 (Moderate) by {title}; n = GT objects in bin (Moderate)")
        save(fig, name)
    return rows, official_check


def md_strat(rows, kind):
    out = []
    for cls in CLASSES:
        for b in (("near", "mid", "far") if kind == "distance" else ("low", "mid", "high")):
            line = [cls, {"near": "0-20 m", "mid": "20-40 m", "far": "40+ m"}.get(b, b) if kind == "distance" else b]
            for d in DIFFS:
                r = [x for x in rows if x["kind"] == kind and x["bin"] == b and x["class_name"] == cls and x["difficulty"] == d and x["metric"] == "3d"][0]
                flag = "†" if r["gt_objects"] < LOW_COUNT else ""
                line += [f"{f2(r['R0_ap_r40'])} / {f2(r['R3_ap_r40'])} ({f2(r['diff'], True)}){flag}", str(r["gt_objects"]) + flag]
            out.append(line)
    header = ["Class", "Bin"] + [h for d in DIFFS for h in (f"{d}: R0 / R3 (R3−R0)", f"n GT {d[:3]}")]
    return table(header, out)


def main():
    (OUT / "figures").mkdir(exist_ok=True)
    notes = load("part1_notes.json")
    optim = load("optimizer_config.json")
    cost = load("cost_part1.json")
    crosscheck = load("losses_crosscheck.json")
    main_rows = list(csv.DictReader((OUT / "main_results.csv").open()))
    ref_rows = list(csv.DictReader((OUT / "reference_lion_paper.csv").open()))
    norms = list(csv.DictReader((OUT / "cue_norms.csv").open()))
    strat_rows, official_check = stratified_tables()
    bypass = load("stage2_bypass_raw.json")
    recall = load("proposal_vs_refined_recall.json")
    floor = load("rcnn_cls_floor.json")
    cuescan = load("cue_scan_change.json")
    timing = {arm: load(f"timing_{arm}.json") for arm in ("R0", "R3")}
    losses = list(csv.DictReader((OUT / "losses_per_epoch.csv").open()))
    r3_last = [r for r in losses if r["arm"] == "R3" and r["epoch"] == "80"][0]

    g = lambda metric, cls, d: [r for r in main_rows if r["metric"] == metric and r["class_name"] == cls and r["difficulty"] == d][0]
    car = g("3D", "Car", "Moderate")
    mp = g("3D", "mAP(3 classes)", "Moderate")
    ped, cyc = g("3D", "Pedestrian", "Moderate"), g("3D", "Cyclist", "Moderate")
    L = []
    L.append("# Final results: R0 (LION-Mamba64) vs R3 (LION + M1+), KITTI val, epoch 80\n")
    L.append("All numbers are MEASURED from the files named next to them. One seed (666) per arm: a difference smaller "
             "than about 0.5 AP may be noise. Only the pre-registered epoch-80 checkpoints are used; no epoch was selected by val AP.\n")
    L.append("## Summary\n")
    L.append(f"Both arms were trained from scratch for 80 epochs on the full KITTI train split (3,712 frames) with the same recipe "
             f"(total batch 8 on one RTX A6000, adam_onecycle, peak LR 0.0015, seed 666) and evaluated once on the full val split "
             f"(3,769 frames) with the official evaluator. On the primary metric, Car Moderate 3D AP R40, R3 scores "
             f"{float(car['R3_R40']):.2f} vs R0 {float(car['R0_R40']):.2f} ({float(car['diff_R40']):+.2f}). Cyclist Moderate changes by "
             f"{float(cyc['diff_R40']):+.2f} and Pedestrian Moderate by {float(ped['diff_R40']):+.2f}; the 3-class Moderate mean moves "
             f"from {float(mp['R0_R40']):.2f} to {float(mp['R3_R40']):.2f}. R3 = LION + our M1+ second stage; this comparison tests the "
             f"whole second stage against LION alone and does not isolate cue steering (see the last section).\n")

    # Part 1
    L.append("## Part 1 — Training curves\n")
    L.append("`losses_per_epoch.csv`: per-epoch mean of **every** logged training iteration (464 per epoch, from TensorBoard "
             "`train/*` scalars), `lr_at_epoch_start` from `meta_data/learning_rate`. Column names are the logged tag names. "
             f"Cross-check against the training monitor's own epoch means (`monitoring/events.jsonl`): max abs difference "
             f"R0 {crosscheck['R0']['max_abs_diff_vs_monitor_epoch_means']:.2g}, R3 {crosscheck['R3']['max_abs_diff_vs_monitor_epoch_means']:.2g} "
             f"(`losses_crosscheck.json`).\n")
    L.append(f"- R0 logs `train/loss`, `train/loss_rpn`, `train/rpn_loss`, `train/rpn_loss_cls`, `train/rpn_loss_loc`, `train/rpn_loss_dir`; "
             f"its total equals its first-stage loss (checked: {notes['notes']['r0_total_equals_rpn_loss']}).")
    L.append("- R3 additionally logs `train/rcnn_loss_cls`, `train/rcnn_loss_reg`, `train/rcnn_loss_corner` and `train/rcnn_loss`. "
             "`train/rcnn_loss_corner` is logged only on iterations that have regression targets; its count per epoch is in `n:train/rcnn_loss_corner`.")
    L.append(f"- Epoch 72 (R3): {notes['notes']['r3_epoch72']}\n")
    L.append(f"Final epoch-80 means (R3): total {float(r3_last['train/loss']):.4f}, first stage {float(r3_last['train/rpn_loss']):.4f}, "
             f"rcnn_cls {float(r3_last['train/rcnn_loss_cls']):.4f}, rcnn_reg {float(r3_last['train/rcnn_loss_reg']):.4f}, "
             f"rcnn_corner {float(r3_last['train/rcnn_loss_corner']):.4f}. R0 total {float([r for r in losses if r['arm']=='R0' and r['epoch']=='80'][0]['train/loss']):.4f}. "
             "Source: `losses_per_epoch.csv`.\n")
    for name, cap in (("fig_a_first_stage_loss", "R0 total loss vs R3 first-stage loss (`train/rpn_loss`), the same quantity. Training data only."),
                      ("fig_b_r3_loss_components", "R3 loss components per epoch."),
                      ("fig_c_learning_rate", "Learning rate per iteration for both runs (one-cycle). The two curves coincide."),
                      ("fig_d_zoom_60_80", "Epochs 60–80 of (a) and (b).")):
        L.append(f"![{name}](figures/{name}.png)\n\n*{cap}* Source: TensorBoard event files listed in `MANIFEST.json`.\n")
    o = optim["R0"]["OPTIMIZATION"]
    L.append("**Optimizer actually used** (`optimizer_config.json`, from each run's `cfgs/*.yaml` and the logged LR): "
             f"`{o['OPTIMIZER']}`, LR (peak) {o['LR']}, DIV_FACTOR {o['DIV_FACTOR']} (start LR {optim['R0']['logged_lr']['first']:.3g}), "
             f"PCT_START {o['PCT_START']}, MOMS {o['MOMS']}, WEIGHT_DECAY {o['WEIGHT_DECAY']}, GRAD_NORM_CLIP {o['GRAD_NORM_CLIP']}, "
             f"NUM_EPOCHS {o['NUM_EPOCHS']}, total batch 8, 1 GPU, 464 iterations/epoch. Logged peak LR "
             f"{optim['R0']['logged_lr']['max']:.6g} at {100*optim['R0']['logged_lr']['max_at_fraction_of_training']:.1f}% of training; "
             f"final LR {optim['R0']['logged_lr']['last']:.3g}. R3 identical: {optim['R0']['OPTIMIZATION'] == optim['R3']['OPTIMIZATION']}.\n")

    # Part 2
    L.append("## Part 2 — Main results (val, epoch 80)\n")
    rows = []
    for metric in ("3D", "BEV"):
        for cls in list(CLASSES) + ["mAP(3 classes)"]:
            for d in (DIFFS if cls in CLASSES else ("Moderate",)):
                r = g(metric, cls, d)
                rows.append([metric, cls, d, f2(float(r["R0_R40"])), f2(float(r["R3_R40"])), f"**{f2(float(r['diff_R40']), True)}**",
                             f2(float(r["R0_R11"])) if r["R0_R11"] else "n/a", f2(float(r["R3_R11"])) if r["R3_R11"] else "n/a",
                             f2(float(r["diff_R11"]), True) if r["diff_R11"] else "n/a"])
    L.append(table(["Metric", "Class", "Difficulty", "R0 R40", "R3 R40", "R3−R0 R40", "R0 R11", "R3 R11", "R3−R0 R11"], rows))
    L.append("\n*Primary: Car Moderate 3D AP R40. Car IoU 0.7, Pedestrian/Cyclist IoU 0.5. R40 from each run's `prediction_binding.json` "
             "(written by the evaluation, matches the evaluator printout exactly: mismatches = "
             f"{len(notes['notes']['r40_binding_vs_printed_log_mismatches'])}); R11 (secondary) parsed from the official evaluator printout "
             "in the job console logs. Files: `main_results.csv`, `MANIFEST.json`.*\n")
    if official_check:
        same = all(abs(official_check[a]["ap_3d_r40"][c][d] - float(g("3D", c, d)[f"{a}_R40"])) < 1e-6 for a in ("R0", "R3") for c in CLASSES for d in DIFFS)
        L.append(f"Independent re-scoring of the same `result.pkl` files (`stratified_R0.json`, `stratified_R3.json`) reproduces these 3D R40 values: {same}.\n")
    L.append("![bars](figures/fig_main_results_bars.png)\n\n*3D and BEV AP R40 per class and difficulty, R0 vs R3, difference annotated. Source: `main_results.csv`.*\n")
    L.append("**Reference: LION paper** (arXiv 2407.18232, Appendix A.1, Table 8, KITTI val). The paper reports **AP R11** only and "
             "its mAP is over all classes and all difficulties; the caption does not state 3D vs BEV. Our R40 numbers are therefore not "
             "comparable to it and no difference is computed. Our 3D AP R11 rows are shown alongside for orientation only.\n")
    L.append(table(["Source", "Row", "Metric"] + [f"{c[:3]} {d[0]}" for c in CLASSES for d in DIFFS] + ["mAP"],
                   [[r["source"].split("/")[-1] if "/" in r["source"] else r["source"], r["row"], r["metric"]] +
                    [f2(float(r[f"{c}_{d}"])) for c in CLASSES for d in DIFFS] + [f2(float(r["mAP_all_classes_all_difficulties"]))] for r in ref_rows]))
    L.append("\n*Deviations from the official LION KITTI recipe in our runs: total batch 8 instead of 16 (peak LR scaled linearly "
             "0.003 → 0.0015, D18), 1 GPU (RTX A6000), FP32, seed 666. The paper does not state KITTI batch size or GPU count "
             "(\"same training parameters as SECOND\"). Source: `reference_lion_paper.csv`.*\n")

    # Part 3
    L.append("## Part 3 — Breakdowns (D17 protocol)\n")
    if strat_rows:
        L.append("Custom subgroup AP (official matching and R40 interpolation restricted to GT objects in the bin; "
                 "predictions outside the bin can only be ignored, not counted as false positives). Distance = BEV range of the "
                 "box centre. Points-per-object terciles use the **frozen train-only cut-offs** in `runs/protocol/count_terciles.json` "
                 f"(sha256 in `MANIFEST.json`). † = fewer than {LOW_COUNT} GT objects in the bin: treat as unreliable. "
                 "Cells: R0 / R3 (R3−R0). Source: `breakdown_stratified.csv` (from `stratified_R0.json`, `stratified_R3.json`).\n")
        L.append("**Item 7 — by distance (3D AP R40)**\n")
        L.append(md_strat(strat_rows, "distance"))
        L.append("\n**Item 8 — by points per object (3D AP R40)**\n")
        L.append(md_strat(strat_rows, "count"))
        L.append("\n![dist](figures/fig_breakdown_distance.png)\n\n*Moderate 3D AP R40 by distance bin; n under each bar = GT objects (Moderate).*\n")
        L.append("![pts](figures/fig_breakdown_points.png)\n\n*Moderate 3D AP R40 by points-per-object tercile; n = GT objects (Moderate).*\n")
    else:
        L.append(na("part3") + "\n")

    # Part 4
    L.append("## Part 4 — Does the refinement stage work? (R3 only)\n")
    L.append("**Item 10 — stage 2 bypassed vs normal R3**\n")
    if bypass:
        rows = []
        for metric in ("3d", "bev"):
            for cls in CLASSES:
                for d in DIFFS:
                    k = f"{cls}_{metric}/{d.lower()}_R40"
                    a, b = bypass["bypass"]["ap"].get(k), bypass["refined"]["ap"].get(k)
                    rows.append([metric.upper(), cls, d, f2(a), f2(b), f"**{f2(b - a, True)}**"])
            ma = np.mean([bypass["bypass"]["ap"][f"{c}_{metric}/moderate_R40"] for c in CLASSES])
            mb = np.mean([bypass["refined"]["ap"][f"{c}_{metric}/moderate_R40"] for c in CLASSES])
            rows.append([metric.upper(), "mAP(3 classes)", "Moderate", f2(ma), f2(mb), f"**{f2(mb - ma, True)}**"])
        L.append(table(["Metric", "Class", "Difficulty", "R3 stage 1 only (bypass)", "R3 refined (normal)", "Gain from stage 2"], rows))
        reproduced = abs(bypass["refined"]["ap"]["Car_3d/moderate_R40"] - float(car["R3_R40"]))
        L.append(f"\n*AP R40, official evaluator, epoch-80 R3 weights, one inference pass over all 3,769 val frames. Bypass = the "
                 f"stage-1 proposals (after stage-1 NMS) with their stage-1 scores, passed through the same final score filter "
                 f"(0.3) and NMS (0.1) as the refined output. Re-run of the normal output vs the registered evaluation: Car Moderate "
                 f"3D differs by {reproduced:.3f} AP. Predictions: bypass {bypass['bypass']['predictions']}, refined "
                 f"{bypass['refined']['predictions']}. Source: `stage2_bypass_raw.json`.*\n")
    else:
        L.append(na("item10") + "\n")
    L.append("**Item 11 — proposal vs refined recall and IoU**\n")
    if recall:
        rows = [[r["class_name"], r["distance_bin"], r["gt_objects"], f2(100 * r["proposal_recall_at_0_5"]), f2(100 * r["proposal_recall_at_0_7"]),
                 f2(100 * r["refined_recall_at_0_7"]), f"{r['mean_best_iou_proposals']:.3f}", f"{r['mean_best_iou_refined']:.3f}"] for r in recall["rows"]]
        L.append(table(["Class", "Distance", "GT objects", "Proposal recall@0.5 (%)", "Proposal recall@0.7 (%)", "Refined recall@0.7 (%)",
                        "Mean best IoU proposals", "Mean best IoU refined"], rows))
        L.append(f"\n*{recall['scope']} Computed directly in the same pass as item 10 (same quantities as the tier-C analysis "
                 "`lion_m1plus/diagnostics/analyze.py`). Source: `proposal_vs_refined_recall.json`.*\n")
    else:
        L.append(na("item11") + "\n")
    L.append("**Item 12 — rcnn_cls floor**\n")
    if floor:
        L.append(f"Mean binary entropy of the soft IoU labels over {floor['batches']} training batches (batch 8): "
                 f"**{floor['rcnn_cls_floor_mean_binary_entropy']:.4f}** (lowest possible rcnn_cls). rcnn_cls measured on the same "
                 f"batches with epoch-80 weights: {floor['rcnn_cls_measured_same_batches']:.4f} (gap {floor['measured_minus_floor']:+.4f}). "
                 f"Logged epoch-80 mean `train/rcnn_loss_cls`: {float(r3_last['train/rcnn_loss_cls']):.4f}, i.e. "
                 f"**{float(r3_last['train/rcnn_loss_cls']) - floor['rcnn_cls_floor_mean_binary_entropy']:+.4f}** above the floor. "
                 f"*{floor['scope']} Source: `rcnn_cls_floor.json`, `losses_per_epoch.csv`.*\n")
    else:
        L.append(na("item12") + "\n")
    L.append("**Item 13 — cue usage**\n")
    rows = [[n["block"], n["network"], n["layer"], n["tensor"], n["shape"], f"{float(n['l2_init']):.4g}", f"{float(n['l2_epoch80']):.4f}"] for n in norms]
    L.append(table(["Block", "Network", "Layer", "Tensor", "Shape", "L2 at init", "L2 at epoch 80"], rows))
    L.append("\n*Last linear layer of every cue network (phi → Δ offset, psiB → B offset; `_b` = backward direction). Init = "
             "`checkpoint_initial.pth` (written before the first step), epoch 80 = `checkpoint_epoch_80.pth`. Source: `cue_norms.csv`.*\n")
    if cuescan:
        L.append(f"Relative change of the mixer (scan) output on {cuescan['frames']} frozen diagnostic val frames "
                 f"({cuescan['rois']} real RoIs), per RoI ||out(cues) − out(alt)|| / ||out(cues)||:\n")
        L.append(table(["Alternative", "Mean", "Median", "P10", "P90", "Max"],
                       [[k + " — " + cuescan[k]["note"], f"{cuescan[k]['mean']:.4f}", f"{cuescan[k]['median']:.4f}", f"{cuescan[k]['p10']:.4f}",
                         f"{cuescan[k]['p90']:.4f}", f"{cuescan[k]['max']:.4f}"] for k in ("cues_zeroed", "offsets_zeroed")]))
        L.append("\n*Source: `cue_scan_change.json`.*\n")
    else:
        L.append("Scan-output change, cues on vs zeroed: " + na("item13b") + "\n")

    # Part 5
    L.append("## Part 5 — Cost\n")
    rows = []
    for arm in ("R0", "R3"):
        c = cost[arm]
        t = timing[arm]
        rows.append([arm, f"{c['total_params']:,}", f"{c['stage1_params']:,}", f"{c['stage2_params']:,}", f"{c['cue_network_params']:,}",
                     f"{c['peak_train_memory']['allocated_gb']:.1f} / {c['peak_train_memory']['reserved_gb']:.1f}",
                     f"{c['training_wall_hours_sum_of_epochs']:.1f} h ({c['mean_epoch_minutes']:.1f} min/epoch)",
                     f"{t['mean_ms']:.1f} / {t['median_ms']:.1f}" if t else "NOT AVAILABLE",
                     f"{t['peak_allocated_gb']:.2f}" if t else "NOT AVAILABLE"])
    L.append(table(["Arm", "Params total", "Stage 1", "Stage 2", "Cue networks", "Peak train mem alloc/reserved (GB)",
                    "Training wall-clock (sum of epochs)", "Inference ms/frame mean / median", "Peak inference mem (GB)"], rows))
    L.append("\n*Parameters: `named_parameters` counted at evaluation (`prediction_binding.json`); cue networks = all phi/psiB tensors "
             "in the R3 checkpoint. Peak training memory: NOT measured during the 80-epoch runs (the monitor records only whole-GPU "
             "usage, which includes other users' jobs); the values shown are `torch.cuda.max_memory_*` from the batch-8 smoke tests "
             f"(R0: `{cost['R0']['peak_train_memory']['source']}`, 20 steps; R3: `{cost['R3']['peak_train_memory']['source']}`, 10 steps). "
             "Wall-clock = sum of per-epoch `wall_seconds` in `monitoring/events.jsonl` (excludes final evaluation; for R3 the "
             "~10 min of the crashed partial epoch 72 are excluded). Another user's job (≈9.4 GB) shared the GPU during much of R3's "
             "training (observed in nvidia-smi during status checks), which slows epochs; whether it also overlapped R0 is not "
             "recorded per process, so the two wall-clock figures are not a clean cost comparison.*\n")
    if any(timing.values()):
        for arm, t in timing.items():
            if t:
                L.append(f"- Inference timing {arm}: {t['frames_timed']} val frames after {t['warmup']} warm-up, {t['device']}; "
                         f"other GPU processes at the end: {t['other_gpu_processes_at_end'] or 'none'}. {t['scope']}. Source: `timing_{arm}.json`.")
        L.append("")
    else:
        L.append("Inference time: " + na("item14") + "\n")

    # Part 6
    L.append("## Part 6 — Qualitative\n")
    L.append("![bev](figures/fig_qualitative_bev.png)\n\n*Bird's-eye view of six frozen diagnostic frames (`configs/diagnostic_frames.txt`): "
             "first two 'near', 'far' and 'crowded' entries in file order. The frozen list has no 'mid' category, so 'crowded' "
             "frames are shown in its place. Green = GT, blue dashed = R0, red = R3; predictions with score ≥ 0.3 shown (display "
             "only); the number next to each predicted box is its best 3D IoU with any GT box. Per-box values: `qualitative_boxes.csv`.*\n")

    L.append("## What these results do and do not show\n")
    L.append("- **They show** how LION + our M1+ second stage (R3) compares with LION alone (R0) under one identical from-scratch "
             "recipe, on one seed, on KITTI val.")
    L.append("- **They do not isolate cue steering.** R3 differs from R0 by the entire second stage (RoI pooling, SSM mixer, "
             "refinement head, extra losses), not only by the geometry cues. Whether the cue conditioning itself helps requires R2 "
             "(same stage 2 with a plain SSM) and C-feat (cues as features); those runs have not been done.")
    L.append("- One seed per arm: differences below about 0.5 AP may be noise; no confidence intervals are available.")
    L.append("- Breakdown bins with few objects (†) are unreliable. Subgroup AP is a custom, non-official metric.")
    L.append("- Training loss is measured on augmented training data and is not a generalisation measure.")
    L.append("- The R3 +20-epoch extension (`runs/r3_extend20_seed666`) is a separate, supplementary run and is not used here.\n")
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")

    # Manifest
    inputs = [R0RUN / "output/R0/default/ckpt/checkpoint_epoch_80.pth", R3RUN / "output/R3/default/ckpt/checkpoint_epoch_80.pth",
              R3RUN / "output/R3/default/ckpt/checkpoint_initial.pth",
              R0RUN / "output/R0/default/eval/eval_with_train/epoch_80/val/result.pkl",
              R0RUN / "output/R0/default/eval/eval_with_train/epoch_80/val/prediction_binding.json",
              R3RUN / "output/R3/default/eval/eval_with_train/epoch_80/val/result.pkl",
              R3RUN / "output/R3/default/eval/eval_with_train/epoch_80/val/prediction_binding.json",
              R0RUN / "run.json", R3RUN / "run.json", R0RUN / "cfgs/R0.yaml", R3RUN / "cfgs/R3.yaml",
              R0RUN / "monitoring/events.jsonl", R3RUN / "monitoring/events.jsonl",
              Path("/home/aditya/varun_btp/runs/jobs/r0_seed666/console.log"), B / "runs/jobs/r3_scratch_seed666/console.log",
              B / "runs/jobs/r3_scratch_seed666_resume_ep71/console.log",
              B / "runs/protocol/count_terciles.json", B / "configs/diagnostic_frames.txt",
              Path("/home/aditya/varun_btp/runs/reviewer_check_20261116/smoke_b8.json"),
              B / "runs/readiness_r3_scratch_20261116T173326Z/console.log"]
    inputs += sorted((R0RUN / "output/R0/default/tensorboard").glob("events.*")) + sorted((R3RUN / "output/R3/default/tensorboard").glob("events.*"))
    manifest = dict(inputs=[dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size) for p in inputs],
                    outputs=[dict(path=str(p.relative_to(OUT)), sha256=sha(p)) for p in sorted(OUT.rglob("*"))
                             if p.is_file() and p.name != "MANIFEST.json"],
                    git_commit_of_code=__import__("subprocess").run(["git", "-C", str(B), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("REPORT.md written;", len(manifest["inputs"]), "inputs,", len(manifest["outputs"]), "outputs")


if __name__ == "__main__":
    main()
