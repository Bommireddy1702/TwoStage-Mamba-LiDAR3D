"""Freeze the 50 tier-A diagnostic val frames from GROUND TRUTH ONLY, before any training.

Selection never looks at predictions or AP, so it cannot tune anything. Mix (deterministic):
  17 near  : every Car/Ped/Cyc object < 20 m (and at least one object),
  17 far   : at least one object >= 40 m, most far objects first,
  16 crowded: most Car/Ped/Cyc objects,
with frame-id tie-breaks; a frame is used at most once.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

CLASSES = ("Car", "Pedestrian", "Cyclist")


def frame_stats(infos):
    stats = []
    for info in infos:
        annos = info["annos"]
        names = np.asarray(annos["name"])[: len(annos["gt_boxes_lidar"])]
        boxes = np.asarray(annos["gt_boxes_lidar"]).reshape(-1, 7)
        keep = np.isin(names, CLASSES)
        ranges = np.hypot(boxes[keep, 0], boxes[keep, 1]) if keep.any() else np.zeros(0)
        stats.append(dict(frame_id=str(info["point_cloud"]["lidar_idx"]), objects=int(keep.sum()),
                          max_range=float(ranges.max()) if len(ranges) else 0.,
                          far_objects=int((ranges >= 40).sum())))
    return stats


def select(stats, near=17, far=17, crowded=16):
    used, chosen = set(), []

    def take(candidates, count, category):
        picked = 0
        for item in candidates:
            if picked == count:
                break
            if item["frame_id"] not in used:
                used.add(item["frame_id"])
                chosen.append(dict(item, category=category))
                picked += 1
        if picked < count:
            raise ValueError(f"Not enough {category} frames")

    near_pool = sorted((s for s in stats if s["objects"] and s["max_range"] < 20), key=lambda s: (-s["objects"], s["frame_id"]))
    far_pool = sorted((s for s in stats if s["far_objects"]), key=lambda s: (-s["far_objects"], -s["max_range"], s["frame_id"]))
    crowd_pool = sorted(stats, key=lambda s: (-s["objects"], s["frame_id"]))
    # Spread near picks over the pool rather than only the busiest near frames.
    step = max(1, len(near_pool) // near)
    take(near_pool[::step] + near_pool, near, "near")
    take(far_pool, far, "far")
    take(crowd_pool, crowded, "crowded")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-infos", type=Path, required=True, help="kitti_infos_val.pkl from the prepared dataset")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "configs/diagnostic_frames.txt")
    parser.add_argument("--force", action="store_true", help="Overwrite (only allowed before R0 starts)")
    args = parser.parse_args()
    infos = pickle.loads(args.val_infos.read_bytes())
    if len(infos) != 3769:
        raise SystemExit("Expected the 3,769-frame KITTI val infos")
    chosen = select(frame_stats(infos))
    header = ["# Tier-A diagnostic frames: frozen from val GT only (near/far/crowded), before any training.",
              f"# Source: {args.val_infos.name} sha256 {hashlib.sha256(args.val_infos.read_bytes()).hexdigest()}"]
    body = [f"{c['frame_id']}  # {c['category']}: objects={c['objects']} max_range={c['max_range']:.1f}m far={c['far_objects']}" for c in chosen]
    if args.output.exists() and not args.force and "frozen from val GT" in args.output.read_text():
        raise SystemExit("Frame list already frozen; refusing to overwrite")
    args.output.write_text("\n".join(header + body) + "\n")
    print(json.dumps(dict(output=str(args.output), counts={k: sum(c["category"] == k for c in chosen) for k in ("near", "far", "crowded")}), indent=2))


if __name__ == "__main__":
    main()
