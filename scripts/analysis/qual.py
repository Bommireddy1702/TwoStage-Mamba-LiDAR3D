"""Part 6: BEV images for 6 frozen diagnostic frames, GT / R0 / R3 boxes with best 3D IoU per predicted box.

Frames: first 2 'near', first 2 'far' and first 2 'crowded' entries (file order) of configs/diagnostic_frames.txt.
The frozen list has no 'mid' category; 'crowded' is used in its place and labelled as such.
Predictions shown: score >= SCORE_MIN (display only; the AP evaluation uses all predictions).
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

B = Path("/home/aditya/varun_btp_r3_builder")
sys.path[:0] = [str(B / "external/LION")]
from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu  # noqa: E402

PREPARED = Path("/home/aditya/varun_btp/datasets/kitti_prepared")
RESULTS = dict(R0=Path("/home/aditya/varun_btp/runs/r0_seed666/output/R0/default/eval/eval_with_train/epoch_80/val/result.pkl"),
               R3=B / "runs/r3_scratch_seed666/output/R3/default/eval/eval_with_train/epoch_80/val/result.pkl")
COLORS = dict(GT="#2ca02c", R0="#1f77b4", R3="#d62728")
SCORE_MIN = 0.3


def corners(box):
    x, y, _, dx, dy, _, yaw = box[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[dx / 2, dy / 2], [dx / 2, -dy / 2], [-dx / 2, -dy / 2], [-dx / 2, dy / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def best_iou(pred, gt):
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros(len(pred))
    iou = boxes_iou3d_gpu(torch.tensor(pred[:, :7], dtype=torch.float32).cuda(), torch.tensor(gt[:, :7], dtype=torch.float32).cuda())
    return iou.max(dim=1).values.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    fig_dir = out / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    groups = {"near": [], "far": [], "crowded": []}
    for line in (B / "configs/diagnostic_frames.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        frame, _, comment = line.partition("#")
        kind = comment.strip().split(":")[0]
        if kind in groups and len(groups[kind]) < 2:
            groups[kind].append(frame.strip())
    frames = [(k, f) for k in ("near", "far", "crowded") for f in groups[k]]
    infos = {i["point_cloud"]["lidar_idx"]: i for i in pickle.loads((PREPARED / "kitti_infos_val.pkl").read_bytes())}
    preds = {arm: {d["frame_id"]: d for d in pickle.loads(p.read_bytes())} for arm, p in RESULTS.items()}
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    for ax, (kind, frame) in zip(axes.T.flatten(), frames):
        points = np.fromfile(PREPARED / "training/velodyne" / f"{frame}.bin", dtype=np.float32).reshape(-1, 4)
        keep = (points[:, 0] > 0) & (points[:, 0] < 70.4) & (np.abs(points[:, 1]) < 40)
        ax.scatter(points[keep, 0], points[keep, 1], s=0.05, c="0.55", rasterized=True)
        annos = infos[frame]["annos"]
        care = annos["name"] != "DontCare"
        gt = annos["gt_boxes_lidar"][: care.sum()]
        gt_names = annos["name"][care]
        for box, name in zip(gt, gt_names):
            ax.add_patch(Polygon(corners(box), fill=False, ec=COLORS["GT"], lw=2.2))
            rows.append(dict(frame=frame, group=kind, source="GT", class_name=name, score="", best_iou3d_vs_gt="",
                             x=box[0], y=box[1], range_m=float(np.hypot(box[0], box[1]))))
        for arm in ("R0", "R3"):
            det = preds[arm][frame]
            sel = det["score"] >= SCORE_MIN
            boxes, scores, names = det["boxes_lidar"][sel], det["score"][sel], det["name"][sel]
            ious = best_iou(boxes, gt)
            for box, score, name, iou in zip(boxes, scores, names, ious):
                ax.add_patch(Polygon(corners(box), fill=False, ec=COLORS[arm], lw=1.3, ls="-" if arm == "R3" else "--"))
                offset = 1.2 if arm == "R0" else -1.2
                ax.text(box[0], box[1] + offset, f"{iou:.2f}", color=COLORS[arm], fontsize=7, ha="center")
                rows.append(dict(frame=frame, group=kind, source=arm, class_name=name, score=float(score),
                                 best_iou3d_vs_gt=float(iou), x=float(box[0]), y=float(box[1]), range_m=float(np.hypot(box[0], box[1]))))
        ax.set_title(f"frame {frame} ({kind})"); ax.set_aspect("equal"); ax.set_xlim(0, 70.4); ax.set_ylim(-40, 40)
        ax.set_xlabel("x forward (m)"); ax.set_ylabel("y left (m)")
    handles = [plt.Line2D([], [], color=COLORS["GT"], lw=2.2, label="Ground truth"),
               plt.Line2D([], [], color=COLORS["R0"], lw=1.3, ls="--", label=f"R0 (score >= {SCORE_MIN})"),
               plt.Line2D([], [], color=COLORS["R3"], lw=1.3, label=f"R3 (score >= {SCORE_MIN})")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=12)
    fig.suptitle("BEV, epoch-80 predictions; number next to each box = best 3D IoU with any GT box", y=0.95)
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig_qualitative_bev.{ext}", dpi=300, bbox_inches="tight")
    with (out / "qualitative_boxes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(dict(frames=frames, boxes=len(rows)), indent=2))


if __name__ == "__main__":
    main()
