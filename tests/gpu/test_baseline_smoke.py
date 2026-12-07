"""Opt-in real model test; unavailable hardware/data is an explicit skip."""
import os
from pathlib import Path

import pytest


def test_baseline_real_cuda_smoke():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA unavailable; real baseline was not tested")
    prepared = os.environ.get("KITTI_PREPARED_ROOT")
    if not prepared:
        pytest.skip("Set KITTI_PREPARED_ROOT to the real prepared dataset to run")
    from lion_m1plus.data.kitti import ROOT
    from lion_m1plus.envcheck.smoke import run_smoke
    lion = Path(os.environ.get("LION_GPU_ROOT", str(ROOT / "external/LION"))).resolve()
    report = run_smoke(lion, Path(prepared).resolve(), batch_size=8, steps=2)
    assert report["status"] == "passed" and report["backend"] == "real-cuda"
    assert report["ssm_parameters_updated"] > 0
