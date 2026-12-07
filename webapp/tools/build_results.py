"""Collects the measured results into data/results.json for the dashboard.

Every value is read from the result files the GPU agent exported (paths below); nothing is typed in.
Run again whenever new results arrive:  python tools/build_results.py
"""
import csv
import json
import sys
from pathlib import Path

HOME = Path.home() / "Documents/LION_M1plus_results"
MAIN = HOME / "final_R0_vs_R3_20261118T0339"
ADD = HOME / "export_addendum_20261119T114223"
OUT = Path(__file__).resolve().parents[1] / "data" / "results.json"
CLASSES = ["Car", "Pedestrian", "Cyclist"]
ARMS = ["R0", "R2", "R3", "R2s", "R3s"]          # R2s / R3s = R2*, R3* (Pedestrian from stage 1)


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return None


def main_tables():
    """3D / BEV AP R40 (Easy, Moderate, Hard) + Moderate mAP for every arm, full val and both halves."""
    rep = json.loads((ADD / "analysis/routed_star/routed_star_report.json").read_text())["tables"]
    key = {"R0": "R0", "R2": "R2", "R3": "R3", "R2s": "R2*", "R3s": "R3*"}
    out = {}
    for split, t in rep.items():
        out[split] = {a: {m: {**{c: [num(x) for x in t[key[a]][f"{m}_{c}"]] for c in CLASSES},
                              "mAP": num(t[key[a]][f"{m}_mAP_moderate"])} for m in ("3d", "bev")} for a in ARMS}
    return out


def breakdown():
    """Custom subgroup AP by distance / points per object: R0, R3 from the CSV, R2 from its JSON."""
    out = {}
    for r in rows(MAIN / "breakdown_stratified.csv"):
        k = (r["kind"], r["bin"], r["class_name"], r["difficulty"], r["metric"])
        out[k] = dict(kind=k[0], bin=k[1], cls=k[2], diff=k[3], metric=k[4], gt=int(float(r["gt_objects"])),
                      cutoffs=r.get("count_cutoffs") or "", ap={"R0": num(r["R0_ap_r40"]), "R3": num(r["R3_ap_r40"])})
    r2 = json.loads((ADD / "results_R2/stratified_R2.json").read_text())["metrics"]["stratified"]
    for s in r2:
        k = (s["kind"], s["bin"], s["class_name"], s["difficulty"], s["metric"])
        if k in out:
            out[k]["ap"]["R2"] = num(s["ap_r40"])
    for v in out.values():
        v["ap"] = {a: v["ap"].get(a) for a in ("R0", "R2", "R3")}
    return list(out.values())


def losses():
    out = {}
    for path in (MAIN / "losses_per_epoch.csv", ADD / "results_R2/losses_per_epoch_R2.csv"):
        for r in rows(path):
            s = out.setdefault(r["arm"], dict(epoch=[], lr=[], first_stage=[], rcnn_cls=[], rcnn_reg=[], rcnn_corner=[]))
            s["epoch"].append(int(r["epoch"]))
            s["lr"].append(num(r["lr_at_epoch_start"]))
            s["first_stage"].append(num(r.get("train/rpn_loss")))
            for k in ("rcnn_cls", "rcnn_reg", "rcnn_corner"):
                s[k].append(num(r.get(f"train/rcnn_loss_{k.split('_')[1]}")))
    return {a: out[a] for a in ("R0", "R2", "R3") if a in out}


def bypass():
    """Same forward pass: stage-1 outputs only vs after stage 2 (3D AP R40, Moderate)."""
    out = {}
    for arm, path in (("R3", MAIN / "stage2_bypass_raw.json"), ("R2", ADD / "results_R2/stage2_bypass_raw.json")):
        d = json.loads(path.read_text())
        out[arm] = {c: {"stage1": num(d["bypass"]["ap"][f"{c}_3d/moderate_R40"]),
                        "stage2": num(d["refined"]["ap"][f"{c}_3d/moderate_R40"])} for c in CLASSES}
    return out


def false_positives():
    """R3 Pedestrian false positives at score >= 0.3 by cause, normal output (rule A)."""
    out = {}
    for r in rows(ADD / "analysis/followup/fp_breakdown_R3_summary.csv"):
        if r["class_name"] == "Pedestrian" and r["distance"] == "all" and r["rule"] in ("A", "C"):
            out.setdefault(r["rule"], {})[r["category"]] = int(r["count"])
    return out


def matched():
    out = {}
    for arm in ("R2", "R3"):
        t = json.loads((ADD / f"analysis/followup/matched_postproc_{arm}.json").read_text())["tables"]["A"]
        out[arm] = {"car_mod": num(t["3d_Car"][1]), "map": num(t["3d_mAP_moderate"])}
    return out


def attribution():
    """R3 vs R2 per-object detection-rate change (Moderate) with 95% CI, for the bins the cues target."""
    want = {("Car", "all", "all"), ("Car", "distance", "40m+"), ("Car", "points", "low"),
            ("Cyclist", "distance", "40m+"), ("Cyclist", "points", "low"), ("Pedestrian", "all", "all")}
    out = []
    for r in rows(ADD / "analysis/attribution/attribution_pairs.csv"):
        if r["pair"] == "R2->R3" and (r["class_name"], r["bin_kind"], r["bin"]) in want:
            out.append(dict(cls=r["class_name"], bin=r["bin"] if r["bin"] != "all" else "all objects",
                            n=int(r["n_objects"]), delta=num(100 * float(r["delta_recall"])),
                            lo=num(100 * float(r["ci95_low"])), hi=num(100 * float(r["ci95_high"]))))
    return out


def cost():
    c = json.loads((MAIN / "cost_part1.json").read_text())
    r2_hours = sum(json.loads(l).get("wall_seconds", 0) for l in open(ADD / "logs/R2/monitoring_events.jsonl")) / 3600
    cue = c["R3"]["cue_network_params"]
    return {
        "R0": dict(params=c["R0"]["total_params"], hours=round(c["R0"]["training_wall_hours_sum_of_epochs"], 1)),
        "R2": dict(params=c["R3"]["total_params"] - cue, hours=round(r2_hours, 1), derived=True),
        "R3": dict(params=c["R3"]["total_params"], hours=round(c["R3"]["training_wall_hours_sum_of_epochs"], 1), cue=cue),
    }


def main():
    data = dict(
        meta=dict(split="KITTI val, 3,769 frames", checkpoint="epoch 80", seed=666, metric="AP R40",
                  sources=[str(MAIN.name), str(ADD.name)]),
        arms=ARMS, tables=main_tables(), breakdown=breakdown(), losses=losses(), bypass=bypass(),
        false_positives=false_positives(), matched=matched(), attribution=attribution(), cost=cost(),
        cue_norms=[dict(block=r["block"], network=r["network"], final=num(r["l2_epoch80"]))
                   for r in rows(MAIN / "cue_norms.csv") if r["tensor"] == "weight"],
    )
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1))
    t = data["tables"]["full"]
    print("written", OUT, "| 3D mAP Mod:", {a: t[a]["3d"]["mAP"] for a in ARMS})


if __name__ == "__main__":
    sys.exit(main())
