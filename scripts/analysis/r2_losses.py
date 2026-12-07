"""R2 per-epoch losses (same method/columns as part1.py: TensorBoard means per 464-iteration epoch), plus a
cross-check against the monitor per-epoch means. CPU only, read-only on the run. Output: R2_addition/losses_per_epoch_R2.csv"""
import csv, importlib.util, json, sys
from pathlib import Path
D = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("part1", D / "code/part1.py"); p1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p1)
RUN = p1.B / "runs/r2_scratch_seed666"
p1.TB["R2"] = RUN / "output/R2/default/tensorboard"
series, files, _ = p1.read_tb("R2")
data = p1.per_epoch(series)
header = next(csv.reader(open(D / "losses_per_epoch.csv")))
tags = header[4:-1]
out = D / "R2_addition/losses_per_epoch_R2.csv"
with out.open("w", newline="") as s:
    w = csv.writer(s); w.writerow(header)
    for e in range(1, 81):
        r = data.get(e, {})
        w.writerow([e, "R2", r.get("lr_at_epoch_start"), r.get("n:train/loss")] + [r.get(t, "") for t in tags] + [r.get("n:train/rcnn_loss_corner", "")])
diffs, wall = [], {}
for line in (RUN / "monitoring/events.jsonl").read_text().splitlines():
    rec = json.loads(line)
    if rec["event"] == "epoch_complete":
        wall[rec["epoch"]] = rec["wall_seconds"]
        for key, value in rec["mean_losses"].items():
            tag = "train/loss" if key == "total" else "train/" + key
            mine = data.get(rec["epoch"], {}).get(tag)
            if mine is not None:
                diffs.append(abs(mine - value))
check = dict(R2=dict(max_abs_diff_vs_monitor_epoch_means=max(diffs), compared_values=len(diffs), epochs_with_wall_time=len(wall),
                     total_epoch_wall_hours=sum(wall.values()) / 3600, mean_epoch_minutes=sum(wall.values()) / len(wall) / 60,
                     source=str(RUN / "monitoring/events.jsonl")))
(D / "R2_addition/losses_crosscheck_R2.json").write_text(json.dumps(check, indent=2) + "\n")
print(json.dumps(dict(tensorboard_files=files, epochs=len(data), iterations_per_epoch=sorted({data[e].get("n:train/loss") for e in data}),
                      crosscheck=check)))
