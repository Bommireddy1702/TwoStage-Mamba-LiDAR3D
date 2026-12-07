"""Environment setup must not overwrite or install into an unrelated prefix."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from lion_m1plus.envcheck import check as envcheck

ROOT = Path(__file__).resolve().parents[2]


def test_setup_refuses_unrecognized_environment(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "setup_env.sh"
    shutil.copy2(ROOT / "scripts/setup_env.sh", script)
    prefix = tmp_path / ".venv-cpu"
    prefix.mkdir()
    sentinel = prefix / "existing-work"
    sentinel.write_text("preserve me")
    env = dict(os.environ, CONDA_EXE="/not-used-in-this-test")
    result = subprocess.run(["bash", str(script), "cpu"], env=env,
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "Refusing to modify" in result.stderr
    assert sentinel.read_text() == "preserve me"
    assert list(prefix.iterdir()) == [sentinel]


def test_cuda_preflight_rejects_mac_before_importing_torch(monkeypatch):
    monkeypatch.setattr(envcheck.platform, "system", lambda: "Darwin")
    report = envcheck.check("cuda")
    assert report["status"] == "failed"
    assert "Linux NVIDIA" in report["errors"][0]
    assert "packages" not in report


@pytest.mark.parametrize("args", [("invalid",), ("cpu", "extra"),
                                  ("--check-cuda", "extra")])
def test_setup_rejects_invalid_arguments(args):
    result = subprocess.run(["bash", str(ROOT / "scripts/setup_env.sh"), *args],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "Usage:" in result.stderr
