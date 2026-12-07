"""Dependency and hardware preflight; no model or CUDA-extension validation."""
import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys


def check(mode):
    report = {
        "mode": mode,
        "platform": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "status": "failed",
        "errors": [],
    }
    if mode == "cuda" and platform.system() != "Linux":
        report["errors"].append("LION CUDA setup requires a Linux NVIDIA GPU machine.")
        return report
    try:
        import numpy as np
        import torch

        report["packages"] = {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "einops", "PyYAML", "pytest", "pip")
        }
        if sys.version_info[:2] != (3, 10):
            report["errors"].append("The project development environment requires Python 3.10.")
        for name, expected in (("torch", "2.1.0"), ("numpy", "1.23.5"),
                               ("einops", "0.7.0"), ("PyYAML", "6.0.1")):
            if report["packages"][name].split("+")[0] != expected:
                report["errors"].append(f"{name}: expected {expected}, got {report['packages'][name]}.")
        # Force CPU: MPS availability does not certify the production CUDA path.
        x = torch.tensor([1.0, 2.0], device="cpu", requires_grad=True)
        (x * x).sum().backward()
        np.testing.assert_array_equal(x.grad.numpy(), np.array([2.0, 4.0]))
        report["cpu_tensor_numpy_backward"] = "passed"
        report["cuda_available"] = torch.cuda.is_available()
        if mode == "cuda":
            report["nvcc"] = shutil.which("nvcc")
            if not report["nvcc"]:
                report["errors"].append("nvcc is required to compile LION CUDA operators.")
            else:
                report["nvcc_version"] = subprocess.check_output(
                    [report["nvcc"], "--version"], text=True, timeout=30
                ).strip()
            if not report["cuda_available"]:
                report["errors"].append("PyTorch cannot access an NVIDIA CUDA GPU.")
            else:
                report["devices"] = [
                    {"name": torch.cuda.get_device_name(i),
                     "capability": list(torch.cuda.get_device_capability(i))}
                    for i in range(torch.cuda.device_count())
                ]
                report["torch_cuda_arch_list"] = ";".join(sorted({
                    ".".join(map(str, device["capability"])) for device in report["devices"]
                }))
            # This is preflight only, even on a machine with a working toolkit.
            report["cuda_extensions"] = "not checked; build and G1/G2 tests still required"
    except (ImportError, importlib.metadata.PackageNotFoundError, RuntimeError,
            AssertionError, OSError, subprocess.SubprocessError) as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    if not report["errors"]:
        report["status"] = "passed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "cuda"), default="cpu")
    report = check(parser.parse_args().mode)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
