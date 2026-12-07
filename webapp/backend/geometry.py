"""Box geometry in OpenPCDet's LiDAR convention: (x, y, z, dx, dy, dz, heading), z = box centre."""
import numpy as np

from .kitti_io import Calibration

DEFAULT_IMAGE_SIZE = (1242, 375)  # typical KITTI image_2 size, used only when no image is given

_TEMPLATE = np.array([[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
                      [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1]], dtype=np.float64) / 2
# corner pairs forming the 12 edges (0-3 bottom, 4-7 top)
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def boxes_to_corners(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    corners = boxes[:, None, 3:6] * _TEMPLATE[None]
    c, s = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    rot = np.stack([np.stack([c, -s, np.zeros_like(c)], -1),
                    np.stack([s, c, np.zeros_like(c)], -1),
                    np.stack([np.zeros_like(c), np.zeros_like(c), np.ones_like(c)], -1)], 1)
    return np.einsum("nij,nkj->nki", rot, corners) + boxes[:, None, :3]


def fov_mask(points: np.ndarray, calib: Calibration, image_size=DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Points that project inside the camera image with positive depth (OpenPCDet get_fov_flag)."""
    uv, depth = calib.rect_to_img(calib.lidar_to_rect(points[:, :3]))
    w, h = image_size
    return (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) & (depth >= 0)


def project_corners(corners: np.ndarray, calib: Calibration):
    """8x3 LiDAR corners -> 8x2 pixels, or None if any corner is behind the camera."""
    uv, depth = calib.rect_to_img(calib.lidar_to_rect(corners))
    if (depth <= 0.1).any():
        return None
    return uv


def labels_to_lidar_boxes(objects, calib: Calibration) -> np.ndarray:
    """KITTI camera-frame labels (bottom centre, h/w/l, ry) -> LiDAR boxes (OpenPCDet convention)."""
    if not objects:
        return np.zeros((0, 7))
    loc = np.array([o["loc"] for o in objects], dtype=np.float64)
    h = np.array([o["h"] for o in objects]); w = np.array([o["w"] for o in objects])
    l = np.array([o["l"] for o in objects]); ry = np.array([o["ry"] for o in objects])
    xyz = calib.rect_to_lidar(loc)
    xyz[:, 2] += h / 2
    return np.column_stack([xyz, l, w, h, -(ry + np.pi / 2)])


# ---- rotated 3D IoU (BEV polygon clipping x height overlap) ----

def _clip(subject, a, b):
    out = []
    def inside(p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0
    def cross(p, q):
        x1, y1, x2, y2 = a[0], a[1], b[0], b[1]
        x3, y3, x4, y4 = p[0], p[1], q[0], q[1]
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-12:
            return q
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    for i in range(len(subject)):
        cur, prev = subject[i], subject[i - 1]
        if inside(cur):
            if not inside(prev):
                out.append(cross(prev, cur))
            out.append(cur)
        elif inside(prev):
            out.append(cross(prev, cur))
    return out


def _area(poly):
    if len(poly) < 3:
        return 0.0
    p = np.asarray(poly)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def _ccw(poly):
    p = np.asarray(poly)
    signed = 0.5 * (np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    return [tuple(v) for v in (p if signed > 0 else p[::-1])]


def iou3d(a: np.ndarray, b: np.ndarray) -> float:
    ca, cb = boxes_to_corners(a)[0], boxes_to_corners(b)[0]
    pa, pb = _ccw(ca[:4, :2]), _ccw(cb[:4, :2])
    inter = pa
    for i in range(len(pb)):
        if not inter:
            break
        inter = _clip(inter, pb[i - 1], pb[i])
    bev = _area(inter) if inter else 0.0
    za0, za1 = a[2] - a[5] / 2, a[2] + a[5] / 2
    zb0, zb1 = b[2] - b[5] / 2, b[2] + b[5] / 2
    inter3d = bev * max(0.0, min(za1, zb1) - max(za0, zb0))
    union = a[3] * a[4] * a[5] + b[3] * b[4] * b[5] - inter3d
    return float(inter3d / union) if union > 0 else 0.0
