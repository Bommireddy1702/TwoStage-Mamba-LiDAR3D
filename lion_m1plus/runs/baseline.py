"""Resolve and launch the official R0 baseline; --dry-run never creates artifacts."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

import yaml

from lion_m1plus.data.kitti import ROOT, PIN, sha256

# D18 (16 Nov 2026): single A6000, batch 16 does not fit; total batch 8, linear LR scaling.
TOTAL_BATCH = 8
R0_PEAK_LR = 0.0015
TRAIN_FRAMES = 3712
STEPS_PER_EPOCH = math.ceil(TRAIN_FRAMES / TOTAL_BATCH)  # 464


def merge(base, overlay):
    result = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_config(lion, prepared, gpus=1, mode="official"):
    recipe = yaml.safe_load((ROOT / "configs/arms/r0.yaml").read_text())
    if gpus < 1 or recipe["TOTAL_BATCH_SIZE"] % gpus:
        raise ValueError(f"GPU count must divide total batch {TOTAL_BATCH}")
    if mode not in ("official", "sensitivity"):
        raise ValueError("Unknown evaluation mode")
    config = yaml.safe_load((lion / recipe["SOURCE_CONFIG"]).read_text())
    overlay = dict(config["DATA_CONFIG"])
    base = yaml.safe_load((lion / "tools" / overlay.pop("_BASE_CONFIG_")).read_text())
    config["DATA_CONFIG"] = merge(base, overlay)
    config["DATA_CONFIG"]["DATA_PATH"] = str(prepared)
    model, optim = config["MODEL"], config["OPTIMIZATION"]
    if (recipe["SOURCE_COMMIT"] != PIN or model["NAME"] != "SECONDNet"
            or model["BACKBONE_3D"]["OPERATOR"]["NAME"] != "Mamba" or "ROI_HEAD" in model):
        raise ValueError("R0 must use the pinned one-stage LION-Mamba model")
    if (optim["LR"] != 0.003 or recipe["OFFICIAL_LR"] != 0.003 or recipe["OFFICIAL_TOTAL_BATCH_SIZE"] != 16
            or optim["NUM_EPOCHS"] != recipe["EPOCHS"]
            or recipe["SEED"] != 666 or recipe["PRECISION"] != "fp32"
            or recipe["TOTAL_BATCH_SIZE"] != TOTAL_BATCH or recipe["WORKERS"] != 4
            or recipe["PEAK_LR"] != R0_PEAK_LR
            or not math.isclose(R0_PEAK_LR, 0.003 * TOTAL_BATCH / 16, rel_tol=1e-12)):
        raise ValueError("R0 recipe drift: expected D18 batch8/LR0.0015 (official 0.003 x 8/16)/80 epochs/seed666/FP32")
    optim["LR"] = recipe["PEAK_LR"]
    optim["BATCH_SIZE_PER_GPU"] = recipe["TOTAL_BATCH_SIZE"] // gpus
    if mode == "sensitivity":
        model["POST_PROCESSING"]["SCORE_THRESH"] = 0.3
        model["POST_PROCESSING"]["NMS_CONFIG"]["NMS_THRESH"] = 0.1
    return config, recipe


def verify_source(lion):
    commit = subprocess.check_output(["git", "-C", str(lion), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(lion), "diff", "HEAD", "--name-only"], text=True).strip()
    if commit != PIN or dirty:
        raise ValueError("LION must be at the pinned commit with no tracked source edits")


def verify_prepared(prepared, split_dir):
    manifest_path = prepared / "preparation.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("status") != "complete" or manifest.get("lion_commit") != PIN
            or manifest.get("frame_counts") != {"train": 3712, "val": 3769}
            or manifest.get("use_road_plane") is not True):
        raise ValueError("Expected a complete full-KITTI preparation with planes ON")
    required = {"kitti_infos_train.pkl", "kitti_infos_val.pkl", "kitti_dbinfos_train.pkl"}
    if not required <= manifest["artifact_sha256"].keys():
        raise ValueError("Preparation manifest is missing required artifacts")
    for name, digest in manifest["artifact_sha256"].items():
        if Path(name).name != name or sha256(prepared / name) != digest:
            raise ValueError(f"Prepared artifact hash mismatch: {name}")
    for name in ("train", "val"):
        split = prepared / "ImageSets" / (name + ".txt")
        if sha256(split) != manifest["split_sha256"][name] or sha256(split) != sha256(split_dir / (name + ".txt")):
            raise ValueError(f"Prepared split hash mismatch: {name}")
    if not (prepared / "training").is_dir() or not (prepared / "gt_database").is_dir():
        raise ValueError("Prepared dataset links/database are unavailable")
    return sha256(manifest_path)


def launch_command(action, lion, run_dir, gpus, mode, checkpoint):
    command = [sys.executable]
    if gpus > 1:
        command += ["-m", "torch.distributed.run", "--standalone", "--nnodes=1",
                    f"--nproc_per_node={gpus}", "--module", "lion_m1plus.runs.lion_entry"]
    else:
        command += ["-m", "lion_m1plus.runs.lion_entry"]
    command += [action, "--lion-root", str(lion), "--run-dir", str(run_dir),
                "--gpus", str(gpus), "--mode", mode]
    if checkpoint:
        command += ["--checkpoint", str(checkpoint)]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--lion-root", type=Path, default=ROOT / "external/LION")
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/r0_seed666")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path, help="Resume this run, or evaluate its final checkpoint")
    parser.add_argument("--mode", choices=("official", "sensitivity"), default="official")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        data = yaml.safe_load((ROOT / "configs/kitti.yaml").read_text())
        prepared = (args.prepared_root or ROOT / data["PREPARED_ROOT"]).expanduser().resolve()
        lion, run_dir = args.lion_root.expanduser().resolve(), args.run_dir.expanduser().resolve()
        checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
        if args.action == "train" and args.mode != "official":
            raise ValueError("Sensitivity is an evaluation mode, not a separate training arm")
        if args.action == "evaluate" and (args.gpus != 1 or checkpoint is None):
            raise ValueError("Evaluation requires one GPU and an explicit final checkpoint")
        if args.action == "evaluate" and checkpoint.name != "checkpoint_epoch_80.pth":
            raise ValueError("Research evaluation requires the final epoch80 checkpoint")
        verify_source(lion)
        config, recipe = resolve_config(lion, prepared, args.gpus, args.mode)
        encoded = yaml.safe_dump(config, sort_keys=False)
        tag = "R0" if args.mode == "official" else "R0_sensitivity"
        command = launch_command(args.action, lion, run_dir, args.gpus, args.mode, checkpoint)
        if args.dry_run:
            print(json.dumps({"status": "planned_not_executed", "arm": "R0", "command": command,
                              "total_batch_size": TOTAL_BATCH, "epochs": 80, "peak_lr": config["OPTIMIZATION"]["LR"],
                              "prepared_data_present": (prepared / "preparation.json").is_file(),
                              "gpu_validated": False, "resolved_config": config}, indent=2))
            return 0
        data_hash = verify_prepared(prepared, lion / "data/kitti/ImageSets")
        if platform.system() != "Linux":
            raise RuntimeError("Actual LION execution requires the Linux NVIDIA environment")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = visible.split(",") if visible else [str(i) for i in range(args.gpus)]
        if len(devices) < args.gpus:
            raise ValueError("Requested GPUs exceed CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:args.gpus])
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != args.gpus:
            raise RuntimeError("Requested NVIDIA CUDA devices are not available")
        config_path = run_dir / "cfgs" / (tag + ".yaml")
        if checkpoint:
            if not checkpoint.is_file() or not checkpoint.is_relative_to(run_dir):
                raise ValueError("Checkpoint must exist inside its original run directory")
            saved = json.loads((run_dir / "run.json").read_text())
            baseline_config, _ = resolve_config(lion, prepared, saved["gpus"], "official")
            if (saved["lion_commit"] != PIN or saved["preparation_sha256"] != data_hash
                    or yaml.safe_load((run_dir / "cfgs/R0.yaml").read_text()) != baseline_config):
                raise ValueError("Run source/data/config no longer match; do not resume or evaluate")
            if args.action == "evaluate":
                # Evaluation CLI uses batch1; preserve the immutable training snapshot.
                config, recipe = resolve_config(lion, prepared, saved["gpus"], args.mode)
                encoded = yaml.safe_dump(config, sort_keys=False)
            if args.action == "train" and saved["gpus"] != args.gpus:
                raise ValueError("Resume must preserve the original GPU count")
        else:
            run_dir.mkdir(parents=True, exist_ok=False)
            (run_dir / "cfgs").mkdir()
            (run_dir / "run.json").write_text(json.dumps({"arm": "R0", "lion_commit": PIN,
                "gpus": args.gpus, "seed": recipe["SEED"], "preparation_sha256": data_hash}, indent=2) + "\n")
        if config_path.exists() and config_path.read_text() != encoded:
            raise ValueError("Refusing to overwrite a different resolved configuration")
        config_path.write_text(encoded)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError,
            yaml.YAMLError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
