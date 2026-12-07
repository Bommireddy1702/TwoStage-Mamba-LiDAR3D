"""Builds a SYNTHETIC KITTI-format test frame (not real data, not model output) used only to
check the interface end to end: fixtures/synthetic_000000.{bin,png,txt}, label, predictions."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from backend import geometry, kitti_io

OUT = Path(__file__).resolve().parents[1] / "fixtures"
CALIB = """P0: 721.5 0 609.6 0 0 721.5 172.9 0 0 0 1 0
P1: 721.5 0 609.6 -387.6 0 721.5 172.9 0 0 0 1 0
P2: 721.5 0 609.6 44.9 0 721.5 172.9 0.2 0 0 1 0.003
P3: 721.5 0 609.6 -339.5 0 721.5 172.9 2.2 0 0 1 0.003
R0_rect: 1 0 0 0 1 0 0 0 1
Tr_velo_to_cam: 0 -1 0 0 0 0 -1 -0.08 1 0 0 -0.27
Tr_imu_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0
"""
# synthetic objects in LiDAR frame: cls, x, y, z(centre), l, w, h, heading
OBJECTS = [("Car", 12.0, -3.2, -0.95, 3.9, 1.6, 1.5, 0.05), ("Car", 24.0, 4.5, -0.9, 4.2, 1.7, 1.55, -0.3),
           ("Car", 46.0, -6.0, -0.9, 3.8, 1.6, 1.5, 0.1), ("Pedestrian", 8.5, 3.0, -0.85, 0.7, 0.6, 1.75, 0.0),
           ("Cyclist", 17.0, 1.2, -0.85, 1.8, 0.6, 1.7, 1.4)]


def surface_points(box, n, rng):
    u = rng.uniform(-0.5, 0.5, (n, 3))
    face = rng.integers(0, 3, n)
    u[np.arange(n), face] = np.sign(u[np.arange(n), face]) * 0.5
    local = u * np.array(box[3:6])
    c, s = np.cos(box[6]), np.sin(box[6])
    xy = local[:, :2] @ np.array([[c, s], [-s, c]])
    return np.column_stack([xy + box[:2], local[:, 2] + box[2]])


def main():
    rng = np.random.default_rng(7)
    OUT.mkdir(exist_ok=True)
    gx, gy = np.meshgrid(np.arange(2, 70, 0.35), np.arange(-30, 30, 0.35))
    ground = np.column_stack([gx.ravel(), gy.ravel(), -1.73 + rng.normal(0, 0.02, gx.size)])
    keep = rng.random(len(ground)) < np.clip(6 / ground[:, 0], 0.05, 1)  # sparser with range
    pts = [ground[keep]]
    boxes = []
    for cls, *b in OBJECTS:
        boxes.append(b)
        n = int(np.clip(9000 / b[0] ** 1.6, 15, 900))      # fewer hits far away
        pts.append(surface_points(np.array(b), n, rng))
    xyz = np.vstack(pts)
    points = np.column_stack([xyz, rng.uniform(0, 0.6, len(xyz))]).astype(np.float32)
    (OUT / "synthetic_000000.bin").write_bytes(points.tobytes())
    (OUT / "synthetic_000000_calib.txt").write_text(CALIB)
    calib = kitti_io.parse_calib(CALIB)
    lines = []
    for (cls, *b) in OBJECTS:
        b = np.array(b)
        bottom = b[:3] - np.array([0, 0, b[5] / 2])
        loc = calib.lidar_to_rect(bottom[None])[0]
        ry = -b[6] - np.pi / 2
        lines.append(f"{cls} 0.00 0 0.00 0 0 0 0 {b[5]:.2f} {b[4]:.2f} {b[3]:.2f} "
                     f"{loc[0]:.2f} {loc[1]:.2f} {loc[2]:.2f} {ry:.2f}")
    (OUT / "synthetic_000000_label.txt").write_text("\n".join(lines) + "\n")
    img = Image.new("RGB", (1242, 375), (40, 46, 58))
    d = ImageDraw.Draw(img)
    for y in range(173, 375):
        shade = 60 + int((y - 173) / 202 * 70)
        d.line([(0, y), (1242, y)], fill=(shade, shade, shade - 5))
    d.text((12, 10), "SYNTHETIC TEST IMAGE - not KITTI data", fill=(240, 200, 120))
    img.save(OUT / "synthetic_000000.png")
    preds = {}
    for model in ("R0", "R3"):
        out = []
        for (cls, *b) in OBJECTS:
            jitter = rng.normal(0, [0.25, 0.15, 0.05, 0.15, 0.06, 0.05, 0.04])
            out.append(dict(cls=cls, score=round(float(rng.uniform(0.5, 0.97)), 3),
                            box=[float(v) for v in np.array(b) + jitter]))
        preds[model] = out
    (OUT / "fixture_predictions.json").write_text(json.dumps(dict(
        frame_id="synthetic_000000", note="SYNTHETIC TEST FIXTURE, randomly jittered copies of the "
        "synthetic objects. Not model output.", models=preds), indent=1))
    print("points", len(points))


if __name__ == "__main__":
    main()
