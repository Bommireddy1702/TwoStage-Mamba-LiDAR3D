"""LION + M1+ web app: research dashboard + 3D detection demo.

Run:  uvicorn backend.app:app --port 8000   (from the project folder)
"""
import base64
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, engines, geometry, kitti_io, results_data

app = FastAPI(title="LION + M1+ 3D detection")
ENGINE = engines.build_engine()


@app.middleware("http")
async def no_stale_frontend(request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"   # always revalidate HTML/JS/CSS
    return response


@app.get("/api/status")
def status():
    info = ENGINE.status()
    info["model_info"] = {k: v for k, v in config.MODEL_INFO.items()}
    return info


@app.get("/api/results")
def results():
    return results_data.load(config.RESULTS_JSON)


@app.get("/api/samples")
def samples():
    """Test cases in KITTI layout; each needs at least velodyne/<frame>.bin."""
    out = []
    root = config.SAMPLES_DIR
    for case in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        bins = sorted((case / "velodyne").glob("*.bin"))
        if not bins:
            continue
        frame = bins[0].stem
        files = {"lidar": f"velodyne/{frame}.bin"}
        for key, sub, ext in (("image", "image_2", ".png"), ("calib", "calib", ".txt"), ("label", "label_2", ".txt")):
            if (case / sub / (frame + ext)).is_file():
                files[key] = f"{sub}/{frame}{ext}"
        meta = case / "meta.json"
        out.append(dict(case=case.name, frame=frame, files=files,
                        meta=__import__("json").loads(meta.read_text()) if meta.is_file() else {}))
    return out


async def _read(upload: Optional[UploadFile], label: str) -> Optional[bytes]:
    if upload is None or not upload.filename:
        return None
    data = await upload.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise kitti_io.InputError(f"The {label} file is larger than {config.MAX_UPLOAD_BYTES // 2**20} MB.")
    return data


def _box_payload(box, calib, extra):
    corners = geometry.boxes_to_corners(np.asarray(box))[0]
    uv = geometry.project_corners(corners, calib) if calib is not None else None
    payload = dict(box=[round(float(v), 4) for v in box], corners=np.round(corners, 3).tolist(),
                   corners2d=None if uv is None else np.round(uv, 1).tolist(),
                   range=round(float(np.hypot(box[0], box[1])), 2))
    payload.update(extra)
    return payload


@app.post("/api/detect")
async def detect(lidar: UploadFile = File(...), image: Optional[UploadFile] = File(None),
                 calib: Optional[UploadFile] = File(None), label: Optional[UploadFile] = File(None),
                 models: str = Form("R0,R3"), score_threshold: float = Form(0.1)):
    warnings: List[str] = []
    try:
        lidar_bytes = await _read(lidar, "LiDAR")
        image_bytes = await _read(image, "image")
        calib_bytes = await _read(calib, "calibration")
        label_bytes = await _read(label, "label")
        points = kitti_io.read_points(lidar_bytes)
        cal = kitti_io.parse_calib(calib_bytes.decode("utf-8", "replace")) if calib_bytes else None
        size = kitti_io.image_size(image_bytes)
        objects = kitti_io.parse_label(label_bytes.decode("utf-8", "replace")) if label_bytes else []
    except kitti_io.InputError as error:
        return JSONResponse(dict(error=str(error)), status_code=400)

    frame_id = engines.safe_frame_id(lidar.filename)
    if cal is not None:
        if size is None:
            warnings.append("No camera image: the field-of-view crop uses the standard KITTI size 1242x375.")
        mask = geometry.fov_mask(points, cal, size or geometry.DEFAULT_IMAGE_SIZE)
        points_fov = points[mask]
    else:
        points_fov = points
        warnings.append("No calibration file: the models were trained on camera field-of-view points only, "
                        "so the full 360° scan is used as-is and the camera view is disabled.")

    detections, timings, errors = {}, {}, {}
    requested = [m.strip() for m in models.split(",") if m.strip()]
    for name in requested:
        try:
            preds, ms = engines.timed(ENGINE.predict, name, points_fov, frame_id)
        except engines.NotAvailable as error:
            errors[name] = str(error)
            continue
        except Exception as error:  # noqa: BLE001 - shown to the user, server keeps running
            errors[name] = f"Inference failed: {type(error).__name__}: {error}"
            continue
        timings[name] = round(ms, 1)
        detections[name] = [_box_payload(p["box"], cal, dict(cls=p["cls"], score=round(p["score"], 4)))
                            for p in preds if p["score"] >= score_threshold]

    gt = []
    if objects:
        if cal is None:
            warnings.append("A label file needs the calibration file to place boxes; ground truth skipped.")
        else:
            boxes = geometry.labels_to_lidar_boxes(objects, cal)
            gt = [_box_payload(b, cal, dict(cls=o["cls"], occluded=o["occluded"]))
                  for b, o in zip(boxes, objects)]
            for dets in detections.values():
                for d in dets:
                    same = [g for g in gt if g["cls"] == d["cls"]]
                    d["iou_gt"] = round(max((geometry.iou3d(np.array(d["box"]), np.array(g["box"]))
                                             for g in same), default=0.0), 3)

    shown = points_fov
    if len(shown) > config.MAX_POINTS_SENT:
        shown = shown[np.random.default_rng(0).choice(len(shown), config.MAX_POINTS_SENT, replace=False)]
        warnings.append(f"Display shows {config.MAX_POINTS_SENT:,} of {len(points_fov):,} points (random sample); "
                        "the models used all of them.")
    uv_b64 = None
    if cal is not None:  # LiDAR points projected into the camera image: (u, v, depth) per point
        w, h = size or geometry.DEFAULT_IMAGE_SIZE
        uv, depth = cal.rect_to_img(cal.lidar_to_rect(points_fov[:, :3]))
        keep = (depth > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        proj = np.column_stack([uv[keep], depth[keep]]).astype(np.float32)
        if len(proj) > 60000:
            proj = proj[np.random.default_rng(1).choice(len(proj), 60000, replace=False)]
        uv_b64 = base64.b64encode(proj.tobytes()).decode()
    return dict(frame_id=frame_id, engine=ENGINE.status(), warnings=warnings, errors=errors, points_uv_b64=uv_b64,
                n_points=int(len(points)), n_points_fov=int(len(points_fov)),
                points_b64=base64.b64encode(shown.astype(np.float32).tobytes()).decode(),
                calib=cal is not None, image_size=size, detections=detections, timings_ms=timings,
                ground_truth=gt, score_threshold=score_threshold, edges=geometry.EDGES)


if config.SAMPLES_DIR.is_dir():
    app.mount("/samples", StaticFiles(directory=str(config.SAMPLES_DIR)), name="samples")
if config.ENABLE_FIXTURE:
    app.mount("/fixtures", StaticFiles(directory=str(config.FIXTURE_DIR)), name="fixtures")
if config.FRONTEND_DIR.is_dir():  # absent in the serverless (Vercel) bundle, where the CDN serves it
    app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")
