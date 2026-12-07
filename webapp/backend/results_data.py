"""Serves data/results.json, built from the measured result files by tools/build_results.py."""
import json
from pathlib import Path


def load(path: Path) -> dict:
    if not path.is_file():
        return dict(available=False, notes=[f"{path.name} not found: run python tools/build_results.py"])
    data = json.loads(path.read_text())
    data["available"] = True
    return data
