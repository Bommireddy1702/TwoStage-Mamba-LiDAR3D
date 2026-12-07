"""Parsing of KITTI-format inputs: velodyne .bin, calib .txt, label_2 .txt."""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


class InputError(ValueError):
    """A user-supplied file is malformed; the message is shown to the user."""


def read_points(data: bytes) -> np.ndarray:
    """KITTI velodyne scan: float32 (x, y, z, intensity) records, 16 bytes each."""
    if not data:
        raise InputError("The LiDAR file is empty.")
    if len(data) % 16:
        raise InputError("The LiDAR file is not a KITTI .bin scan (size is not a multiple of 16 bytes: "
                         "4 float32 values x, y, z, intensity per point).")
    points = np.frombuffer(data, dtype=np.float32).reshape(-1, 4).copy()
    if not np.isfinite(points).all():
        raise InputError("The LiDAR file contains non-finite values.")
    return points


@dataclass
class Calibration:
    P2: np.ndarray       # 3x4 camera projection (left colour camera)
    R0: np.ndarray       # 3x3 rectification
    V2C: np.ndarray      # 3x4 velodyne -> reference camera

    def lidar_to_rect(self, pts: np.ndarray) -> np.ndarray:
        hom = np.hstack([pts[:, :3], np.ones((len(pts), 1))])
        return (hom @ self.V2C.T) @ self.R0.T

    def rect_to_lidar(self, pts_rect: np.ndarray) -> np.ndarray:
        r0 = np.eye(4); r0[:3, :3] = self.R0
        v2c = np.eye(4); v2c[:3, :] = self.V2C
        hom = np.hstack([pts_rect, np.ones((len(pts_rect), 1))])
        return (hom @ np.linalg.inv(r0 @ v2c).T)[:, :3]

    def rect_to_img(self, pts_rect: np.ndarray):
        hom = np.hstack([pts_rect, np.ones((len(pts_rect), 1))])
        proj = hom @ self.P2.T
        depth = proj[:, 2]
        safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        return proj[:, :2] / safe[:, None], depth


def parse_calib(text: str) -> Calibration:
    values = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        try:
            values[key.strip()] = np.array([float(v) for v in rest.split()], dtype=np.float64)
        except ValueError:
            raise InputError(f"Calibration line '{key.strip()}' has non-numeric values.")
    r0_key = "R0_rect" if "R0_rect" in values else "R_rect"
    v2c_key = "Tr_velo_to_cam" if "Tr_velo_to_cam" in values else "Tr_velo_cam"
    missing = [k for k in ("P2", r0_key, v2c_key) if k not in values]
    if missing:
        raise InputError("Calibration file is missing: " + ", ".join(missing) +
                         " (expected KITTI object calib with P2, R0_rect, Tr_velo_to_cam).")
    try:
        return Calibration(values["P2"].reshape(3, 4), values[r0_key].reshape(3, 3),
                           values[v2c_key].reshape(3, 4))
    except ValueError:
        raise InputError("Calibration matrices have the wrong number of values.")


KITTI_CLASSES = ("Car", "Pedestrian", "Cyclist")


def parse_label(text: str) -> List[dict]:
    """KITTI label_2 lines; keeps the three evaluated classes (Van, DontCare etc. dropped)."""
    objects = []
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 15:
            raise InputError(f"Label line {number} has {len(parts)} fields; KITTI labels have 15.")
        if parts[0] not in KITTI_CLASSES:
            continue
        try:
            h, w, l, x, y, z, ry = (float(v) for v in parts[8:15])
        except ValueError:
            raise InputError(f"Label line {number} has non-numeric box values.")
        objects.append(dict(cls=parts[0], truncated=float(parts[1]), occluded=int(float(parts[2])),
                            h=h, w=w, l=l, loc=(x, y, z), ry=ry))
    return objects


def image_size(data: Optional[bytes]):
    """(width, height) of an uploaded image, or None."""
    if not data:
        return None
    from io import BytesIO
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(BytesIO(data)) as image:
            return image.size
    except (UnidentifiedImageError, OSError):
        raise InputError("The camera image could not be read (use the KITTI image_2 .png).")
