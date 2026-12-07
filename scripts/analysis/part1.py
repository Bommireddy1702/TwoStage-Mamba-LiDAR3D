"""Final R0 vs R3 package, part 1 (CPU only, read-only on runs).

Training curves, optimizer config, main tables (from bound eval outputs + evaluator printout),
LION paper reference rows, cue-network weight norms, parameter counts, training time.
Every value is written together with its source file.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = Path("/home/aditya/varun_btp_r3_builder")
R0RUN = Path("/home/aditya/varun_btp/runs/r0_seed666")
R3RUN = B / "runs/r3_scratch_seed666"
LOGS = dict(R0=Path("/home/aditya/varun_btp/runs/jobs/r0_seed666/console.log"),
            R3=B / "runs/jobs/r3_scratch_seed666_resume_ep71/console.log")
BINDING = dict(R0=R0RUN / "output/R0/default/eval/eval_with_train/epoch_80/val/prediction_binding.json",
               R3=R3RUN / "output/R3/default/eval/eval_with_train/epoch_80/val/prediction_binding.json")
TB = dict(R0=R0RUN / "output/R0/default/tensorboard", R3=R3RUN / "output/R3/default/tensorboard")
STEPS = 464
RESUME_STEP = 32944  # R3 resumed from checkpoint_epoch_71 (it=32944) after the epoch-72 OOM crash
CLASSES = ("Car", "Pedestrian", "Cyclist")
DIFFS = ("Easy", "Moderate", "Hard")
COLORS = dict(R0="#1f77b4", R3="#d62728")


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def read_tb(arm):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    files = sorted(TB[arm].glob("events.out.tfevents.*"))
    series, discarded = {}, 0
    for index, path in enumerate(files):
        acc = EventAccumulator(str(path), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags()["scalars"]:
            for event in acc.Scalars(tag):
                if arm == "R3" and len(files) == 2:
                    # File 0 = original attempt, file 1 = resumed run. Steps after the resume point
                    # in file 0 belong to the crashed partial epoch 72 and are discarded.
                    if index == 0 and event.step > RESUME_STEP:
                        discarded += tag == "train/loss"
                        continue
                    if index == 1 and event.step < RESUME_STEP:
                        continue
                series.setdefault(tag, []).append((event.step, event.value))
    return series, [str(f) for f in files], discarded


def per_epoch(series):
    rows = {}
    for tag, values in series.items():
        if tag == "meta_data/learning_rate":
            first = {}
            for step, value in values:
                first.setdefault(step, value)
            for epoch in range(1, 81):
                rows.setdefault(epoch, {})["lr_at_epoch_start"] = first.get((epoch - 1) * STEPS)
            continue
        buckets = {}
        for step, value in values:
            buckets.setdefault((step - 1) // STEPS + 1, []).append(value)
        for epoch, vals in buckets.items():
            rows.setdefault(epoch, {})[tag] = float(np.mean(vals))
            rows[epoch]["n:" + tag] = len(vals)
    return rows


def parse_eval_log(path):
    text = path.read_text(errors="replace").replace("\r", "\n")
    out = {}
    for name, thr in (("Car", "0.70, 0.70, 0.70"), ("Pedestrian", "0.50, 0.50, 0.50"), ("Cyclist", "0.50, 0.50, 0.50")):
        for tag, key in (("AP", "r11"), ("AP_R40", "r40")):
            header = f"{name} {tag}@{thr}:"
            start = text.rfind(header)
            if start < 0:
                continue
            block = text[start:start + 600].split("\n")[1:5]
            for line in block:
                m = re.match(r"\s*(bbox|bev|3d|aos)\s+AP:\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)", line)
                if m:
                    out[(name, key, m.group(1))] = [float(x) for x in m.groups()[1:]]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    sources, notes = {}, {}

    # ---------------- Part 1: losses per epoch ----------------
    data, raw = {}, {}
    for arm in ("R0", "R3"):
        series, files, discarded = read_tb(arm)
        raw[arm] = series
        data[arm] = per_epoch(series)
        sources[f"tensorboard_{arm}"] = files
        if arm == "R3":
            notes["r3_epoch72"] = (f"R3 crashed (CUDA OOM) during epoch 72 and resumed from checkpoint_epoch_71 "
                f"(iteration {RESUME_STEP}). TensorBoard has two event files; {discarded} logged iterations of the "
                f"crashed partial epoch 72 (steps > {RESUME_STEP} in the first file) are excluded. Epoch 72 is the "
                f"mean of the resumed run's 464 iterations only, i.e. the weights that led to the final model.")
    tags = sorted({t for arm in data for e in data[arm].values() for t in e if not t.startswith("n:") and t != "lr_at_epoch_start"})
    header = ["epoch", "arm", "lr_at_epoch_start", "n_iterations"] + tags + ["n:train/rcnn_loss_corner"]
    with (out / "losses_per_epoch.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for arm in ("R0", "R3"):
            for epoch in range(1, 81):
                row = data[arm].get(epoch, {})
                writer.writerow([epoch, arm, row.get("lr_at_epoch_start"), row.get("n:train/loss")] +
                                [row.get(t, "") for t in tags] + [row.get("n:train/rcnn_loss_corner", "")])
    # Cross-check against the monitor's own per-epoch means (events.jsonl epoch_complete).
    check = {}
    for arm, run in (("R0", R0RUN), ("R3", R3RUN)):
        diffs, wall = [], {}
        for line in (run / "monitoring/events.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if rec["event"] == "epoch_complete":
                wall[rec["epoch"]] = rec["wall_seconds"]
                for key, value in rec["mean_losses"].items():
                    tag = "train/loss" if key == "total" else "train/" + key
                    mine = data[arm].get(rec["epoch"], {}).get(tag)
                    if mine is not None:
                        diffs.append(abs(mine - value))
        check[arm] = dict(max_abs_diff_vs_monitor_epoch_means=max(diffs), compared_values=len(diffs),
                          epochs_with_wall_time=len(wall), total_epoch_wall_hours=sum(wall.values()) / 3600,
                          mean_epoch_minutes=float(np.mean(list(wall.values()))) / 60,
                          source=str(run / "monitoring/events.jsonl"))
        sources[f"monitor_{arm}"] = str(run / "monitoring/events.jsonl")
    (out / "losses_crosscheck.json").write_text(json.dumps(check, indent=2) + "\n")

    epochs = np.arange(1, 81)
    get = lambda arm, tag: np.array([data[arm][e].get(tag, np.nan) for e in epochs])
    r0_total, r3_stage1 = get("R0", "train/loss"), get("R3", "train/rpn_loss")
    r0_rpn = get("R0", "train/rpn_loss")
    notes["r0_total_equals_rpn_loss"] = bool(np.allclose(r0_total, r0_rpn, rtol=1e-5))

    def plot_a(ax, lo=1):
        m = epochs >= lo
        ax.plot(epochs[m], r0_total[m], "-o", ms=2.5, color=COLORS["R0"], label="R0 total loss (= first stage, train/loss)")
        ax.plot(epochs[m], r3_stage1[m], "-o", ms=2.5, color=COLORS["R3"], label="R3 first-stage loss (train/rpn_loss)")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Mean training loss per epoch"); ax.grid(alpha=.3); ax.legend()

    def plot_b(ax, lo=1):
        m = epochs >= lo
        for tag, label, style in (("train/loss", "R3 total (train/loss)", "-"), ("train/rpn_loss", "first stage (train/rpn_loss)", "-"),
                                  ("train/rcnn_loss_cls", "train/rcnn_loss_cls", "--"), ("train/rcnn_loss_reg", "train/rcnn_loss_reg", "--"),
                                  ("train/rcnn_loss_corner", "train/rcnn_loss_corner", ":")):
            ax.plot(epochs[m], get("R3", tag)[m], style, marker="o", ms=2.5, label=label)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Mean training loss per epoch"); ax.grid(alpha=.3); ax.legend(fontsize=8)

    fig, ax = plt.subplots(figsize=(8, 5)); plot_a(ax)
    ax.set_title("First-stage training loss: R0 vs R3 (same quantity)"); save(fig, fig_dir, "fig_a_first_stage_loss")
    fig, ax = plt.subplots(figsize=(8, 5)); plot_b(ax)
    ax.set_title("R3 loss components per epoch"); save(fig, fig_dir, "fig_b_r3_loss_components")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for arm in ("R0", "R3"):
        first = {}
        for step, value in raw[arm]["meta_data/learning_rate"]:
            first.setdefault(step, value)
        steps = np.array(sorted(first)); ax.plot(steps / STEPS, [first[s] for s in steps], color=COLORS[arm], label=arm,
                                                 lw=1.5 if arm == "R0" else 1, ls="-" if arm == "R0" else "--")
    ax.set_xlabel("Epoch (iteration / 464)"); ax.set_ylabel("Learning rate (meta_data/learning_rate)")
    ax.set_title("One-cycle learning-rate schedule (per iteration)"); ax.grid(alpha=.3); ax.legend()
    save(fig, fig_dir, "fig_c_learning_rate")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5)); plot_a(axes[0], 60); plot_b(axes[1], 60)
    axes[0].set_title("(a) epochs 60-80"); axes[1].set_title("(b) R3 components, epochs 60-80")
    save(fig, fig_dir, "fig_d_zoom_60_80")

    # ---------------- optimizer config ----------------
    optim = {}
    for arm, path in (("R0", R0RUN / "cfgs/R0.yaml"), ("R3", R3RUN / "cfgs/R3.yaml")):
        cfg = yaml.safe_load(path.read_text())["OPTIMIZATION"]
        first = {}
        for step, value in raw[arm]["meta_data/learning_rate"]:
            first.setdefault(step, value)
        lrs = np.array([first[s] for s in sorted(first)])
        peak_step = sorted(first)[int(lrs.argmax())]
        optim[arm] = dict(config_source=str(path), OPTIMIZATION=cfg,
            logged_lr=dict(first=float(lrs[0]), max=float(lrs.max()), max_at_iteration=int(peak_step),
                           max_at_fraction_of_training=peak_step / (80 * STEPS), last=float(lrs[-1]),
                           source=f"TensorBoard meta_data/learning_rate ({TB[arm]})"),
            total_batch_size=8, gpus=1, iterations_per_epoch=STEPS)
    (out / "optimizer_config.json").write_text(json.dumps(optim, indent=2) + "\n")

    # ---------------- Part 2: main results ----------------
    bind = {arm: json.loads(BINDING[arm].read_text()) for arm in ("R0", "R3")}
    logs = {arm: parse_eval_log(LOGS[arm]) for arm in ("R0", "R3")}
    sources.update({f"binding_{a}": str(p) for a, p in BINDING.items()}, **{f"eval_log_{a}": str(p) for a, p in LOGS.items()})
    rows, mismatch = [], []
    for metric, key in (("3D", "ap_3d_r40"), ("BEV", "ap_bev_r40")):
        for cls in CLASSES:
            for i, d in enumerate(DIFFS):
                v = {a: bind[a]["official_metrics"][key][cls][d] for a in ("R0", "R3")}
                for a in ("R0", "R3"):
                    printed = logs[a].get((cls, "r40", metric.lower()))
                    if printed is None or abs(printed[i] - v[a]) > 0.005:
                        mismatch.append((a, metric, cls, d, v[a], printed))
                r11 = {a: logs[a].get((cls, "r11", metric.lower()), [None] * 3)[i] for a in ("R0", "R3")}
                rows.append(dict(metric=metric, class_name=cls, difficulty=d, R0_R40=v["R0"], R3_R40=v["R3"],
                                 diff_R40=v["R3"] - v["R0"], R0_R11=r11["R0"], R3_R11=r11["R3"],
                                 diff_R11=(r11["R3"] - r11["R0"]) if None not in r11.values() else None))
    for metric in ("3D", "BEV"):
        sel = [r for r in rows if r["metric"] == metric and r["difficulty"] == "Moderate"]
        m = {k: float(np.mean([r[k] for r in sel])) for k in ("R0_R40", "R3_R40", "R0_R11", "R3_R11")}
        rows.append(dict(metric=metric, class_name="mAP(3 classes)", difficulty="Moderate", **m,
                         diff_R40=m["R3_R40"] - m["R0_R40"], diff_R11=m["R3_R11"] - m["R0_R11"]))
    notes["r40_binding_vs_printed_log_mismatches"] = mismatch
    notes["map_binding"] = {a: bind[a]["official_metrics"].get("map_3d_r40_moderate") for a in ("R0", "R3")}
    with (out / "main_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, metric in zip(axes, ("3D", "BEV")):
        sel = [r for r in rows if r["metric"] == metric and r["class_name"] in CLASSES]
        x = np.arange(len(sel)); w = .38
        ax.bar(x - w / 2, [r["R0_R40"] for r in sel], w, color=COLORS["R0"], label="R0 (LION-Mamba64)")
        ax.bar(x + w / 2, [r["R3_R40"] for r in sel], w, color=COLORS["R3"], label="R3 (LION + M1+)")
        for xi, r in zip(x, sel):
            ax.annotate(f"{r['diff_R40']:+.2f}", (xi, max(r["R0_R40"], r["R3_R40"]) + 1), ha="center", fontsize=8,
                        color="green" if r["diff_R40"] > 0 else "red")
        ax.set_xticks(x); ax.set_xticklabels([f"{r['class_name'][:3]}\n{r['difficulty']}" for r in sel], fontsize=8)
        ax.set_ylabel(f"{metric} AP R40 (%)"); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=.3); ax.legend(loc="lower left")
        ax.set_title(f"KITTI val {metric} AP R40, epoch 80 (labels: R3 - R0)")
    save(fig, fig_dir, "fig_main_results_bars")

    # ---------------- LION paper reference (arXiv 2407.18232, Table 8, AP R11) ----------------
    paper = [("LION-TTT", 87.9, 78.0, 76.7, 63.4, 58.6, 53.7, 84.0, 69.6, 64.5, 70.7),
             ("LION-xLSTM", 87.7, 77.9, 76.8, 66.6, 59.3, 54.0, 82.4, 67.4, 63.4, 70.6),
             ("LION-RetNet", 88.0, 77.9, 76.7, 67.4, 60.2, 55.8, 83.6, 69.6, 64.6, 71.5),
             ("LION-Mamba", 88.6, 78.3, 77.2, 67.2, 60.2, 55.6, 83.0, 68.6, 63.9, 71.4),
             ("LION-RWKV", 88.5, 78.3, 77.1, 68.9, 62.2, 58.1, 89.6, 71.2, 66.9, 73.4)]
    with (out / "reference_lion_paper.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "row", "metric"] + [f"{c}_{d}" for c in CLASSES for d in DIFFS] + ["mAP_all_classes_all_difficulties"])
        for row in paper:
            writer.writerow(["arXiv 2407.18232 Table 8 (KITTI val)", row[0], "AP R11 (3D/BEV not stated in caption)"] + list(row[1:]))
        for arm in ("R0", "R3"):
            vals = [logs[arm][(c, "r11", "3d")][i] for c in CLASSES for i in range(3)]
            writer.writerow([str(LOGS[arm]), arm + " (this work, epoch 80)", "3D AP R11 (official evaluator printout)"] +
                            vals + [float(np.mean(vals))])

    # ---------------- Part 4 item 13a: cue-network weight norms ----------------
    init = torch.load(R3RUN / "output/R3/default/ckpt/checkpoint_initial.pth", map_location="cpu")["model_state"]
    final = torch.load(R3RUN / "output/R3/default/ckpt/checkpoint_epoch_80.pth", map_location="cpu")["model_state"]
    pattern = re.compile(r"roi_head\.mixer\.blocks\.(\d)\.mixer\.(phi|phi_b|psiB|psiB_b)\.(\d)\.(weight|bias)")
    layers = sorted({int(m.group(3)) for k in final if (m := pattern.fullmatch(k))})
    last = max(layers)
    norms = []
    for key in sorted(final):
        m = pattern.fullmatch(key)
        if m and int(m.group(3)) == last:
            norms.append(dict(block=int(m.group(1)), network=m.group(2), layer=f"{m.group(2)}.{last}", tensor=m.group(4),
                              shape=list(final[key].shape), l2_init=float(init[key].norm()), l2_epoch80=float(final[key].norm())))
    with (out / "cue_norms.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(norms[0]))
        writer.writeheader(); writer.writerows(norms)
    sources["checkpoint_initial_R3"] = str(R3RUN / "output/R3/default/ckpt/checkpoint_initial.pth")

    # ---------------- Part 5: parameters, memory, time ----------------
    cue_params = sum(v.numel() for k, v in final.items() if pattern.fullmatch(k))
    cost = {}
    for arm in ("R0", "R3"):
        p = bind[arm]["parameters"]
        cost[arm] = dict(total_params=p["total"], stage1_params=p["total"] - p["head"], stage2_params=p["head"],
                         cue_network_params=cue_params if arm == "R3" else 0,
                         params_source=str(BINDING[arm]) + " (named_parameters counted at evaluation)",
                         training_wall_hours_sum_of_epochs=check[arm]["total_epoch_wall_hours"],
                         mean_epoch_minutes=check[arm]["mean_epoch_minutes"], time_source=check[arm]["source"])
    cost["R0"]["peak_train_memory"] = dict(allocated_gb=29.006239232, reserved_gb=32.9777152,
        source="/home/aditya/varun_btp/runs/reviewer_check_20261116/smoke_b8.json",
        scope="20-step smoke test at batch 8 (torch.cuda.max_memory_*), not the full 80-epoch run")
    cost["R3"]["peak_train_memory"] = dict(allocated_gb=34.625047040, reserved_gb=34.972106752,
        source=str(B / "runs/readiness_r3_scratch_20261116T173326Z/console.log"),
        scope="10-step from-scratch readiness smoke at batch 8 with expandable_segments (torch.cuda.max_memory_*), not the full run")
    (out / "cost_part1.json").write_text(json.dumps(cost, indent=2) + "\n")
    (out / "part1_notes.json").write_text(json.dumps(dict(notes=notes, sources=sources), indent=2, default=str) + "\n")
    print(json.dumps(dict(check=check, notes=notes, cost=cost), indent=2, default=str))


if __name__ == "__main__":
    main()
