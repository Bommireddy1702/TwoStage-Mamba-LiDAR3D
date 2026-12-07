"""Independent R3 from-scratch run; shares the D18 baseline training recipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import yaml

from lion_m1plus.data.kitti import ROOT, PIN, sha256
from lion_m1plus.models.integration import refinement_model_config
from . import baseline


def implementation_digest():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "lion_m1plus").rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def resolve_config(lion, prepared):
    config, baseline_recipe = baseline.resolve_config(lion, prepared, gpus=1)
    recipe = yaml.safe_load((ROOT / "configs/arms/r3.yaml").read_text())
    expected = dict(ARM="R3", INITIALIZATION="random", EPOCHS=80,
        TOTAL_BATCH_SIZE=baseline_recipe["TOTAL_BATCH_SIZE"], PEAK_LR=baseline_recipe["PEAK_LR"],
        SEED=baseline_recipe["SEED"], PRECISION=baseline_recipe["PRECISION"])
    if recipe != expected:
        raise ValueError("R3 must start randomly and match R0's batch/LR/80-epoch/seed/precision recipe")
    config["MODEL"] = refinement_model_config(config, lion, mixer="m1plus")
    return config, recipe


def verify_run(run, lion, prepared, data_hash):
    manifest = json.loads((run / "run.json").read_text())
    config, recipe = resolve_config(lion, prepared)
    path = run / "cfgs/R3.yaml"
    expected = dict(arm="R3", phase="from_scratch", initialization="random", epochs=80,
        lion_commit=PIN, gpus=1, seed=recipe["SEED"], preparation_sha256=data_hash,
        implementation_sha256=implementation_digest(), config_sha256=sha256(path))
    if manifest != expected or yaml.safe_load(path.read_text()) != config:
        raise ValueError("R3 run initialization/source/data/config identity differs")
    return manifest, config


def validate_checkpoint(payload, run, *, final=False):
    epoch = payload.get("epoch")
    if (payload.get("run_manifest_sha256") != sha256(run / "run.json")
            or type(epoch) is not int or not 1 <= epoch <= (80 if final else 79)
            or type(payload.get("it")) is not int
            or payload["it"] != epoch * baseline.STEPS_PER_EPOCH
            or not isinstance(payload.get("model_state"), dict)):
        raise ValueError("R3 checkpoint must belong to this run at a completed epoch")
    if final and epoch != 80:
        raise ValueError("R3 evaluation requires final epoch80")
    if not final and not isinstance(payload.get("optimizer_state"), dict):
        raise ValueError("R3 resume requires optimizer state")
    if "fine_tune_run_sha256" in payload:
        raise ValueError("A fine-tune checkpoint cannot initialize or resume from-scratch R3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--lion-root", type=Path, default=ROOT / "external/LION")
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/r3_scratch_seed666")
    parser.add_argument("--checkpoint", type=Path, help="Explicit same-run epoch resume, or final evaluation")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        data = yaml.safe_load((ROOT / "configs/kitti.yaml").read_text())
        prepared = (args.prepared_root or ROOT / data["PREPARED_ROOT"]).expanduser().resolve()
        lion, run = args.lion_root.expanduser().resolve(), args.run_dir.expanduser().resolve()
        checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
        if args.action == "evaluate" and checkpoint is None:
            raise ValueError("Evaluation requires an explicit final R3 checkpoint")
        if checkpoint and (not checkpoint.is_relative_to(run)
                or not checkpoint.name.startswith("checkpoint_epoch_")):
            raise ValueError("Only this R3 run's explicit completed-epoch checkpoint is accepted")
        baseline.verify_source(lion)
        config, recipe = resolve_config(lion, prepared)
        command = [sys.executable, "-m", "lion_m1plus.runs.r3_entry", args.action,
            "--lion-root", str(lion), "--run-dir", str(run)]
        if checkpoint:
            command += ["--checkpoint", str(checkpoint)]
        if args.dry_run:
            print(json.dumps(dict(status="planned_not_executed", arm="R3", initialization="random",
                total_batch_size=recipe["TOTAL_BATCH_SIZE"], epochs=80, peak_lr=recipe["PEAK_LR"],
                optimizer="same pinned optimizer as R0", command=command, gpu_validated=False,
                resolved_config=config), indent=2))
            return 0
        data_hash = baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
        if platform.system() != "Linux":
            raise RuntimeError("R3 execution requires Linux NVIDIA CUDA")
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("R3 requires exactly one visible NVIDIA GPU")
        if checkpoint:
            verify_run(run, lion, prepared, data_hash)
            payload = torch.load(checkpoint, map_location="cpu")
            validate_checkpoint(payload, run, final=args.action == "evaluate")
            if checkpoint.name != f"checkpoint_epoch_{payload['epoch']}.pth":
                raise ValueError("Checkpoint filename and completed epoch disagree")
            del payload
        else:
            run.mkdir(parents=True, exist_ok=False)
            (run / "cfgs").mkdir()
            path = run / "cfgs/R3.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            manifest = dict(arm="R3", phase="from_scratch", initialization="random", epochs=80,
                lion_commit=PIN, gpus=1, seed=recipe["SEED"], preparation_sha256=data_hash,
                implementation_sha256=implementation_digest(), config_sha256=sha256(path))
            (run / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError,
            yaml.YAMLError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(status="failed", error=str(exc)), indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
