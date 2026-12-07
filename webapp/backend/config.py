"""Settings, all overridable with environment variables (LMP_*)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"

# Consolidated measured results (built by tools/build_results.py from the GPU agent's exports).
RESULTS_JSON = Path(os.environ.get("LMP_RESULTS_JSON", str(ROOT / "data" / "results.json")))

# Inference engine: "gpu" (on the GPU server), "precomputed" (result.pkl files), "auto", or "none".
ENGINE = os.environ.get("LMP_ENGINE", "auto")
MODELS_YAML = Path(os.environ.get("LMP_MODELS_YAML", str(ROOT / "server_models.yaml")))
PRECOMPUTED_DIR = Path(os.environ.get("LMP_PRECOMPUTED_DIR", str(ROOT / "precomputed")))
# Synthetic test fixture for checking the UI without data/weights. Never on by default.
ENABLE_FIXTURE = os.environ.get("LMP_ENABLE_FIXTURE") == "1"
FIXTURE_DIR = ROOT / "fixtures"
# Ready-made test cases in KITTI layout: samples/<case>/{velodyne,image_2,calib,label_2}/<frame>.*
SAMPLES_DIR = Path(os.environ.get("LMP_SAMPLES_DIR", str(ROOT / "samples")))

MAX_POINTS_SENT = int(os.environ.get("LMP_MAX_POINTS_SENT", "90000"))
MAX_UPLOAD_BYTES = int(os.environ.get("LMP_MAX_UPLOAD_MB", "60")) * 1024 * 1024

MODEL_INFO = {
    "R0": dict(label="R0 · LION-Mamba64 (baseline)"),
    "R2": dict(label="R2 · + Mamba refinement"),
    "R3": dict(label="R3 · + cue steering"),
    "R2s": dict(label="R2★ · R2, pedestrians from stage 1"),
    "R3s": dict(label="R3★ · R3, pedestrians from stage 1"),
}
