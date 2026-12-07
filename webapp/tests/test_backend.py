import json
import os

import numpy as np
import pytest

from backend import geometry, kitti_io
from tests.make_fixture import CALIB, OBJECTS


def test_iou_identity_and_known_shift():
    car = np.array([10, 0, -1, 3.9, 1.6, 1.56, 0.3])
    assert geometry.iou3d(car, car) == pytest.approx(1.0, abs=1e-9)
    shifted = car.copy(); shifted[0] += 0.3 * np.sin(0.3); shifted[1] -= 0.3 * np.cos(0.3)  # 30 cm sideways
    assert geometry.iou3d(car, shifted) == pytest.approx(1.3 / 1.9, abs=1e-6)            # the deck's example
    far = car.copy(); far[0] += 10
    assert geometry.iou3d(car, far) == 0.0


def test_label_roundtrip_matches_lidar_boxes():
    calib = kitti_io.parse_calib(CALIB)
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "fixtures/synthetic_000000_label.txt").read_text()
    boxes = geometry.labels_to_lidar_boxes(kitti_io.parse_label(text), calib)
    ref = np.array([o[1:] for o in OBJECTS])
    assert np.allclose(boxes[:, :6], ref[:, :6], atol=0.02)
    assert np.allclose(np.cos(boxes[:, 6] - ref[:, 6]), 1, atol=1e-3)


def test_bad_inputs_rejected():
    with pytest.raises(kitti_io.InputError):
        kitti_io.read_points(b"\x00" * 10)
    with pytest.raises(kitti_io.InputError):
        kitti_io.parse_calib("P2: 1 2 3")


def test_api_with_fixture(monkeypatch):
    monkeypatch.setenv("LMP_ENABLE_FIXTURE", "1")
    monkeypatch.setenv("LMP_ENGINE", "none_but_fixture")
    import importlib
    from backend import config, engines, app as appmod
    importlib.reload(config); importlib.reload(engines); importlib.reload(appmod)
    from fastapi.testclient import TestClient
    client = TestClient(appmod.app)
    st = client.get("/api/status").json()
    assert st["engine"] == "fixture" and st["real_model_output"] is False
    res = client.get("/api/results").json()
    assert "available" in res
    from pathlib import Path
    fx = Path(__file__).resolve().parents[1] / "fixtures"
    files = {"lidar": ("synthetic_000000.bin", (fx / "synthetic_000000.bin").read_bytes()),
             "image": ("synthetic_000000.png", (fx / "synthetic_000000.png").read_bytes()),
             "calib": ("c.txt", (fx / "synthetic_000000_calib.txt").read_bytes()),
             "label": ("l.txt", (fx / "synthetic_000000_label.txt").read_bytes())}
    r = client.post("/api/detect", files=files, data={"models": "R0,R3", "score_threshold": "0"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d["detections"]) == {"R0", "R3"} and len(d["ground_truth"]) == len(OBJECTS)
    assert all(0 <= b["iou_gt"] <= 1 for b in d["detections"]["R3"])
    assert d["n_points_fov"] <= d["n_points"]
    bad = client.post("/api/detect", files={"lidar": ("x.bin", b"123")})
    assert bad.status_code == 400
