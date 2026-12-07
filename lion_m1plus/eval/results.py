"""Strict research-result JSON, prediction sanity checks and comparable result tables."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from lion_m1plus.data.kitti import CLASSES, sha256

DIFFICULTIES = ("Easy", "Moderate", "Hard")


def official_metrics(values):
    metrics = {}
    for metric in ("3d", "bev"):
        metrics[f"ap_{metric}_r40"] = {}
        for name in CLASSES:
            scores = {}
            for difficulty in DIFFICULTIES:
                key = f"{name}_{metric}/{difficulty.lower()}_R40"
                value = float(values[key])
                if not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError(f"Invalid official R40 metric: {key}")
                scores[difficulty] = value
            metrics[f"ap_{metric}_r40"][name] = scores
    metrics["map_3d_r40_moderate"] = sum(metrics["ap_3d_r40"][n]["Moderate"] for n in CLASSES) / 3
    return metrics


def prediction_check(annotations, frame_ids, cap):
    """Raise on malformed/impossible geometry; report capped identical-score anomalies."""
    if len(annotations) != len(frame_ids) or len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Prediction frame coverage differs from the evaluation split")
    anomalies, count = [], 0
    for fid, anno in zip(frame_ids, annotations):
        if str(anno.get("frame_id")) != str(fid):
            raise ValueError("Predictions must retain exact split order and frame identity")
        names, boxes, scores = np.asarray(anno["name"]), np.asarray(anno["boxes_lidar"]), np.asarray(anno["score"])
        n = len(names)
        if boxes.shape != (n, 7) or scores.shape != (n,) or not set(names) <= set(CLASSES):
            raise ValueError("Invalid prediction shapes/classes")
        if (not np.isfinite(boxes).all() or not np.isfinite(scores).all() or (boxes[:, 3:6] <= 0).any()
                or (boxes[:, 3:6] > 100).any() or ((scores < 0) | (scores > 1)).any()):
            raise ValueError("Non-finite/impossible prediction geometry or score")
        if n > cap:
            raise ValueError("Predictions exceed the configured post-NMS cap")
        if n == cap and n > 1 and np.ptp(scores) <= 1e-8:
            anomalies.append(dict(frame_id=str(fid), issue="at_cap_with_identical_scores", count=n))
        count += n
    return dict(status="flagged" if anomalies else "passed", frames=len(frame_ids), predictions=count, anomalies=anomalies)


def reference(path, destination):
    path, destination = Path(path).resolve(), Path(destination).resolve()
    return dict(path=os.path.relpath(path, destination.parent), sha256=sha256(path))


def read_json(path):
    def invalid(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def write_json(path, value):
    encoded = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x") as stream:
        stream.write(encoded)


def validate_result(result, location):
    required = {"schema_version", "run_id", "arm", "seed", "split", "frame_count", "evaluation_mode",
                "manifest", "checkpoint", "validation_backend", "metrics", "cost"}
    if not required <= result.keys() or result["schema_version"] != 1:
        raise ValueError("Incomplete result schema")
    if (result["validation_backend"] not in ("cuda", "cpu-reference")
            or result["evaluation_mode"] not in ("official_per_model", "two_stage_sensitivity")
            or result["arm"] not in ("R0", "R0-ft", "R1-tok", "R2", "R3", "C-feat")
            or type(result["seed"]) is not int or type(result["frame_count"]) is not int or result["frame_count"] < 1):
        raise ValueError("Invalid result identity/backend")
    if result["split"] == "val" and (result["frame_count"] != 3769 or result["validation_backend"] != "cuda"):
        raise ValueError("Full-val research metrics require3769 frames and real CUDA")
    if result["evaluation_mode"] == "two_stage_sensitivity" and result["arm"] not in ("R0", "R0-ft"):
        raise ValueError("Sensitivity rows are only registered for R0/R0-ft")
    for key in ("manifest", "checkpoint", "prediction_binding"):
        if key not in result:
            continue
        ref = result[key]
        path = Path(location).parent / ref["path"]
        if sha256(path) != ref["sha256"]:
            raise ValueError(f"Result {key} hash mismatch")
    if type(result["checkpoint"].get("epoch")) is not int or result["checkpoint"]["epoch"] < 1:
        raise ValueError("Missing checkpoint epoch")
    official = result["metrics"]["official"]
    for metric in ("ap_3d_r40", "ap_bev_r40"):
        if set(official[metric]) != set(CLASSES):
            raise ValueError("Missing result classes")
        for scores in official[metric].values():
            if set(scores) != set(DIFFICULTIES) or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 100 for v in scores.values()):
                raise ValueError("Invalid R40 result values")
    mean = sum(official["ap_3d_r40"][n]["Moderate"] for n in CLASSES) / 3
    if not math.isclose(official["map_3d_r40_moderate"], mean, abs_tol=1e-10):
        raise ValueError("Incorrect moderate three-class mean")
    for name in ("head_params", "total_params", "head_macs", "peak_allocated_bytes", "peak_reserved_bytes", "latency_ms"):
        value = result["cost"][name]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError("Unmeasured cost must be null; measured costs must be finite/nonnegative")
    if result["cost"]["latency_ms"] is not None:
        protocol = result["cost"]["latency_protocol"]
        if (protocol["batch_size"] != 1 or protocol["warmup"] != 20 or protocol["iterations"] != 200
                or protocol["synchronized"] is not True or not protocol["device"]):
            raise ValueError("Latency protocol differs from the registered benchmark")
    for row in result["metrics"]["stratified"] or []:
        value = row["ap_r40"]
        if row["label"] != "custom_stratified_validation" or (value is not None and (not math.isfinite(value) or not 0 <= value <= 100)):
            raise ValueError("Invalid custom metric label/value")
        if (row["gt_count"] == 0) != (value is None):
            raise ValueError("Empty-GT subgroup AP must be null")
    json.dumps(result, allow_nan=False)
    return result


def result_table(paths, output):
    rows = []
    seen = set()
    for path in paths:
        value = validate_result(read_json(path), path)
        key = (value["arm"], value["seed"], value["split"], value["evaluation_mode"], value["validation_backend"])
        if key in seen:
            raise ValueError("Duplicate arm/seed/split/mode/backend; do not silently choose a best run")
        seen.add(key)
        ap = value["metrics"]["official"]["ap_3d_r40"]
        rows.append(dict(arm=value["arm"], seed=value["seed"], split=value["split"], mode=value["evaluation_mode"],
            backend=value["validation_backend"], car_moderate_r40=ap["Car"]["Moderate"],
            pedestrian_moderate_r40=ap["Pedestrian"]["Moderate"], cyclist_moderate_r40=ap["Cyclist"]["Moderate"],
            mean_moderate_r40=value["metrics"]["official"]["map_3d_r40_moderate"],
            head_params=value["cost"]["head_params"], total_params=value["cost"]["total_params"],
            latency_ms=value["cost"]["latency_ms"]))
    if not rows:
        raise ValueError("No result inputs")
    with Path(output).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    result_table(args.results, args.csv)


if __name__ == "__main__":
    main()
