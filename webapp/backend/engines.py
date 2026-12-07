"""Inference engines. Each returns detections in OpenPCDet LiDAR boxes:
[{"cls": "Car", "score": 0.93, "box": [x, y, z, dx, dy, dz, heading]}, ...]

- GpuEngine: runs the trained checkpoints (needs the GPU server's CUDA stack: pcdet, spconv,
  mamba_ssm, lion_m1plus). Configure with server_models.yaml.
- PrecomputedEngine: serves predictions already produced by the official evaluation
  (OpenPCDet result.pkl per model), matched by KITTI frame id. Works on any machine.
- FixtureEngine: synthetic UI test only; clearly flagged as not model output.
"""
import json
import pickle
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import config


class NotAvailable(RuntimeError):
    """The engine cannot produce this prediction; the message is shown to the user."""


class Engine:
    name = "none"
    description = "No inference backend configured."
    is_real_model = False

    def models(self) -> List[str]:
        return []

    def predict(self, model: str, points_fov: np.ndarray, frame_id: str) -> List[dict]:
        raise NotAvailable(self.description)

    def status(self) -> dict:
        return dict(engine=self.name, description=self.description, models=self.models(),
                    real_model_output=self.is_real_model)


# --------------------------------------------------------------------------- precomputed
class PrecomputedEngine(Engine):
    name = "precomputed"
    is_real_model = True

    def __init__(self, folder: Path):
        self.folder = folder
        self._cache: Dict[str, Dict[str, dict]] = {}
        self.description = ("Predictions from the official epoch-80 evaluation runs (result.pkl), "
                            "looked up by KITTI frame id. Only KITTI val frames are available.")

    def models(self):
        return sorted(p.name for p in self.folder.iterdir()
                      if p.is_dir() and (p / "result.pkl").is_file()) if self.folder.is_dir() else []

    def _load(self, model):
        if model not in self._cache:
            path = self.folder / model / "result.pkl"
            if not path.is_file():
                raise NotAvailable(f"No precomputed predictions for {model}.")
            # result.pkl is produced by our own evaluation on the GPU server (trusted file).
            with path.open("rb") as stream:
                annos = pickle.load(stream)
            self._cache[model] = {str(a["frame_id"]): a for a in annos}
        return self._cache[model]

    def predict(self, model, points_fov, frame_id):
        table = self._load(model)
        anno = table.get(frame_id)
        if anno is None:
            raise NotAvailable(f"Frame {frame_id} is not in {model}'s precomputed predictions "
                               "(KITTI val frames only; name the file by its frame id, e.g. 000008.bin).")
        boxes = np.asarray(anno["boxes_lidar"]).reshape(-1, 7)
        return [dict(cls=str(n), score=float(s), box=[float(v) for v in b])
                for n, s, b in zip(anno["name"], anno["score"], boxes)]


# --------------------------------------------------------------------------- GPU
class GpuEngine(Engine):
    """Loads each model once; one inference at a time. Written for the GPU server's pinned
    LION/OpenPCDet stack; run `python -m backend.selftest_gpu` there before relying on it."""
    name = "gpu"
    is_real_model = True

    def __init__(self, models_yaml: Path):
        import yaml
        spec = yaml.safe_load(models_yaml.read_text())
        self.specs = {m["name"]: m for m in spec["models"]}
        self.lion_root = Path(spec["lion_root"]).resolve()
        self.builder_root = Path(spec["builder_root"]).resolve()
        self._models: Dict[str, tuple] = {}
        self._lock = threading.Lock()
        self.description = "Live inference with the trained epoch-80 checkpoints on this machine's GPU."
        import torch  # noqa: F401  (fail early if the CUDA stack is missing)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this machine.")

    def models(self):
        return sorted(self.specs)

    def _build(self, name):
        import os
        import logging
        import torch
        from easydict import EasyDict
        spec = self.specs[name]
        for path in (str(self.lion_root / "tools"), str(self.lion_root), str(self.builder_root)):
            if path not in sys.path:
                sys.path.insert(0, path)
        from pcdet.config import cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network
        from lion_m1plus.models.integration import register_models
        register_models()
        run_dir = Path(spec["run_dir"]).resolve()
        cwd = os.getcwd()
        os.chdir(run_dir)  # configs use _BASE_CONFIG_ paths relative to the run directory
        try:
            cfg = EasyDict()
            cfg_from_yaml_file(spec["cfg"], cfg)
        finally:
            os.chdir(cwd)
        logger = logging.getLogger("lmp")

        class Single(DatasetTemplate):
            def __init__(self):
                super().__init__(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                                 training=False, root_path=run_dir, logger=logger)

            def __len__(self):
                return 0

        dataset = Single()
        model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
        model.load_params_from_file(filename=str(Path(spec["checkpoint"]).resolve()), logger=logger, to_cpu=True)
        model.cuda().eval()
        return model, dataset, list(cfg.CLASS_NAMES)

    def predict(self, model, points_fov, frame_id):
        if model not in self.specs:
            raise NotAvailable(f"{model} is not configured in server_models.yaml.")
        import torch
        from pcdet.models import load_data_to_gpu
        with self._lock:
            if model not in self._models:
                self._models[model] = self._build(model)
            net, dataset, names = self._models[model]
            data = dataset.prepare_data({"points": points_fov.astype(np.float32), "frame_id": frame_id})
            batch = dataset.collate_batch([data])
            load_data_to_gpu(batch)
            with torch.no_grad():
                preds, _ = net.forward(batch)
            torch.cuda.synchronize()
        p = preds[0]
        boxes = p["pred_boxes"].cpu().numpy()
        scores = p["pred_scores"].cpu().numpy()
        labels = p["pred_labels"].cpu().numpy()
        return [dict(cls=names[int(l) - 1], score=float(s), box=[float(v) for v in b])
                for b, s, l in zip(boxes, scores, labels)]


# --------------------------------------------------------------------------- fixture
class FixtureEngine(Engine):
    name = "fixture"
    is_real_model = False
    description = ("TEST FIXTURE: synthetic frame and hand-placed boxes for checking the interface. "
                   "Not output of any trained model.")

    def __init__(self, folder: Path):
        self.data = json.loads((folder / "fixture_predictions.json").read_text())

    def models(self):
        return sorted(self.data["models"])

    def predict(self, model, points_fov, frame_id):
        if frame_id != self.data["frame_id"]:
            raise NotAvailable("The test fixture only covers the synthetic frame " + self.data["frame_id"] + ".")
        return self.data["models"][model]


def build_engine() -> Engine:
    choice = config.ENGINE
    errors = []
    if choice in ("gpu", "auto") and config.MODELS_YAML.is_file():
        try:
            return GpuEngine(config.MODELS_YAML)
        except Exception as error:  # noqa: BLE001 - report and fall back
            errors.append(f"gpu: {error}")
            if choice == "gpu":
                raise
    if choice in ("precomputed", "auto"):
        engine = PrecomputedEngine(config.PRECOMPUTED_DIR)
        if engine.models() or choice == "precomputed":
            return engine
    if config.ENABLE_FIXTURE and (config.FIXTURE_DIR / "fixture_predictions.json").is_file():
        return FixtureEngine(config.FIXTURE_DIR)
    engine = Engine()
    if errors:
        engine.description += " (" + "; ".join(errors) + ")"
    return engine


def safe_frame_id(filename: Optional[str]) -> str:
    stem = Path(filename or "upload").stem
    return re.sub(r"[^A-Za-z0-9_.-]", "_", stem)[:64] or "upload"


def timed(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - start) * 1000
