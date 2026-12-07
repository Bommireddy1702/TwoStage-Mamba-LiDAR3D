"""Resolve/launch all fine-tuned arms under one D16 policy; dry-run is read-only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

import yaml

from lion_m1plus.data.kitti import ROOT, PIN, sha256
from lion_m1plus.models.integration import refinement_model_config
from . import baseline

ARMS_FILE = ROOT / "configs/arms/fine_tune.yaml"
POLICY_FILE = ROOT / "configs/defaults_pending.yaml"
FT_PEAK_LR = 0.00045  # D18: 0.3 x R0 0.0015


def arms():
    selectors = yaml.safe_load(ARMS_FILE.read_text())
    if selectors != {"R0-ft": None, "R2": "plain_ssm", "R3": "m1plus", "C-feat": "cue_features", "R1-tok": "token_mlp"}:
        raise ValueError("Fine-tune arm selectors differ from the registered experiment")
    return selectors


def resolve_config(arm, lion, prepared, gpus=1, mode="official", *, require_epochs=False):
    selectors = arms()
    if arm not in selectors or (mode != "official" and arm != "R0-ft"):
        raise ValueError("Unknown arm or sensitivity requested for a two-stage arm")
    config, recipe = baseline.resolve_config(lion, prepared, gpus, mode)
    policy = yaml.safe_load(POLICY_FILE.read_text())["FINE_TUNE"]
    expected = dict(OPTIMIZER="adam_onecycle", DIV_FACTOR=10, PCT_START=.4, MOMS=[.95, .85],
        WEIGHT_DECAY=.01, GRAD_NORM_CLIP=10, TOTAL_BATCH_SIZE=baseline.TOTAL_BATCH, PRECISION="fp32",
        PARAMETER_GROUPS=1, TRAIN_ALL_WEIGHTS=True, LR_WARMUP=False, LR_FACTOR=.3)
    if (any(policy.get(k) != v for k, v in expected.items()) or policy.get("PEAK_LR") != FT_PEAK_LR
            or not math.isclose(policy["PEAK_LR"], config["OPTIMIZATION"]["LR"] * policy["LR_FACTOR"], rel_tol=1e-12)):
        raise ValueError("Fine-tune policy differs from student D16/D18 or the D18 R0 peak")
    epochs = policy["NUM_EPOCHS"]
    if epochs is not None and (type(epochs) is not int or epochs < 1):
        raise ValueError("FINE_TUNE.NUM_EPOCHS must be a positive integer")
    if require_epochs and epochs is None:
        raise ValueError("FINE_TUNE.NUM_EPOCHS is unset: set it once from G1 before any arm trains")
    if selectors[arm] is not None:
        config["MODEL"] = refinement_model_config(config, lion, selectors[arm])
    config["FINE_TUNE"] = policy
    optim = config["OPTIMIZATION"]
    for key in ("OPTIMIZER", "DIV_FACTOR", "PCT_START", "MOMS", "WEIGHT_DECAY", "GRAD_NORM_CLIP", "LR_WARMUP"):
        optim[key] = policy[key]
    optim.update(LR=policy["PEAK_LR"], NUM_EPOCHS=epochs)
    return config, recipe


def implementation_digest():
    digest = hashlib.sha256()
    for folder in ("models", "runs"):
        for path in sorted((ROOT / "lion_m1plus" / folder).rglob("*.py")):
            digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def verify_r0(run, checkpoint, lion, prepared, data_hash):
    saved = json.loads((run / "run.json").read_text())
    config, recipe = baseline.resolve_config(lion, prepared, saved["gpus"])
    if (saved.get("arm") != "R0" or saved.get("lion_commit") != PIN or saved.get("seed") != recipe["SEED"]
            or saved.get("preparation_sha256") != data_hash
            or yaml.safe_load((run / "cfgs/R0.yaml").read_text()) != config):
        raise ValueError("R0 provenance/config/data differs from the verified official baseline")
    if not checkpoint.is_file() or not checkpoint.is_relative_to(run) or checkpoint.name != "checkpoint_epoch_80.pth":
        raise ValueError("Initialization requires final checkpoint_epoch_80.pth inside its R0 run")
    import torch
    state = torch.load(checkpoint, map_location="cpu")
    if type(state.get("epoch")) is not int or state["epoch"] != 80 or not isinstance(state.get("model_state"), dict):
        raise ValueError("R0 checkpoint contents do not confirm final epoch80/model weights")
    return {"run_dir": str(run), "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "config_sha256": sha256(run / "cfgs/R0.yaml"), "peak_lr": config["OPTIMIZATION"]["LR"]}


def verify_run(run, arm, lion, prepared, data_hash):
    manifest = json.loads((run / "run.json").read_text())
    config, recipe = resolve_config(arm, lion, prepared, manifest["gpus"], require_epochs=True)
    path = run / "cfgs" / (arm + ".yaml")
    if (manifest.get("phase") != "fine_tune" or manifest.get("arm") != arm or manifest.get("lion_commit") != PIN
            or manifest.get("seed") != recipe["SEED"] or manifest.get("epochs") != config["OPTIMIZATION"]["NUM_EPOCHS"]
            or manifest.get("preparation_sha256") != data_hash
            or manifest.get("implementation_sha256") != implementation_digest()
            or manifest.get("config_sha256") != sha256(path) or yaml.safe_load(path.read_text()) != config
            or manifest["r0"]["peak_lr"] != baseline.R0_PEAK_LR):
        raise ValueError("Fine-tune run source/data/config/policy provenance differs")
    return manifest, config


def launch_command(action, arm, lion, run, gpus, mode, checkpoint):
    command = [sys.executable]
    if gpus > 1:
        command += ["-m", "torch.distributed.run", "--standalone", "--nnodes=1", f"--nproc_per_node={gpus}",
                    "--module", "lion_m1plus.runs.finetune_entry"]
    else:
        command += ["-m", "lion_m1plus.runs.finetune_entry"]
    command += [action, "--arm", arm, "--lion-root", str(lion), "--run-dir", str(run),
                "--gpus", str(gpus), "--mode", mode]
    if checkpoint:
        command += ["--checkpoint", str(checkpoint)]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--arm", choices=list(arms()), required=True)
    parser.add_argument("--lion-root", type=Path, default=ROOT / "external/LION")
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--r0-run-dir", type=Path, default=ROOT / "runs/r0_seed666")
    parser.add_argument("--r0-checkpoint", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Resume this fine-tune run or evaluate its final checkpoint")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--mode", choices=("official", "sensitivity"), default="official")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        data = yaml.safe_load((ROOT / "configs/kitti.yaml").read_text())
        prepared = (args.prepared_root or ROOT / data["PREPARED_ROOT"]).expanduser().resolve()
        lion = args.lion_root.expanduser().resolve()
        run = (args.run_dir or ROOT / f"runs/{args.arm}_seed666").expanduser().resolve()
        checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
        if args.action == "train" and args.mode != "official":
            raise ValueError("Sensitivity is an evaluation mode only")
        if args.action == "evaluate" and (args.gpus != 1 or checkpoint is None):
            raise ValueError("Evaluation requires one GPU and an explicit final checkpoint")
        baseline.verify_source(lion)
        config, recipe = resolve_config(args.arm, lion, prepared, args.gpus, args.mode,
                                         require_epochs=not args.dry_run)
        epochs = config["OPTIMIZATION"]["NUM_EPOCHS"]
        command = launch_command(args.action, args.arm, lion, run, args.gpus, args.mode, checkpoint)
        if args.dry_run:
            print(json.dumps({"status": "planned_not_executed", "arm": args.arm, "command": command,
                "epochs": epochs, "policy_blockers": ["Set FINE_TUNE.NUM_EPOCHS once from G1"] if epochs is None else [],
                "total_batch_size": baseline.TOTAL_BATCH, "peak_lr": config["FINE_TUNE"]["PEAK_LR"],
                "start_lr": config["FINE_TUNE"]["PEAK_LR"] / config["FINE_TUNE"]["DIV_FACTOR"],
                "gpu_validated": False, "resolved_config": config}, indent=2))
            return 0
        data_hash = baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
        manifest = None
        if checkpoint:
            if not checkpoint.is_file() or not checkpoint.is_relative_to(run):
                raise ValueError("Checkpoint must exist inside its original fine-tune run")
            manifest, training_config = verify_run(run, args.arm, lion, prepared, data_hash)
            if args.action == "train" and args.gpus != manifest["gpus"]:
                raise ValueError("Resume must preserve the training GPU count")
            if args.action == "evaluate":
                config, _ = resolve_config(args.arm, lion, prepared, manifest["gpus"], args.mode, require_epochs=True)
            import torch
            from .checkpoints import validate_checkpoint
            payload = torch.load(checkpoint, map_location="cpu")
            validate_checkpoint(payload, sha256(run / "run.json"), epochs, final=args.action == "evaluate")
            if checkpoint.name != f"checkpoint_epoch_{payload['epoch']}.pth":
                raise ValueError("Use completed-epoch checkpoints with matching filename/epoch")
            if args.action == "train" and payload["epoch"] == epochs:
                raise ValueError("Fine-tuning is already complete; evaluate the final checkpoint")
            del payload
        else:
            if run.exists():
                raise ValueError("Fresh fine-tuning requires a new run directory; resume explicitly")
            r0_run = args.r0_run_dir.expanduser().resolve()
            r0_checkpoint = (args.r0_checkpoint or r0_run / "output/R0/default/ckpt/checkpoint_epoch_80.pth").expanduser().resolve()
            source = verify_r0(r0_run, r0_checkpoint, lion, prepared, data_hash)
        if platform.system() != "Linux":
            raise RuntimeError("Actual fine-tuning requires Linux NVIDIA CUDA; no CPU/MPS fallback")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = visible.split(",") if visible else [str(i) for i in range(args.gpus)]
        if len(devices) < args.gpus:
            raise ValueError("Requested GPUs exceed CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:args.gpus])
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != args.gpus:
            raise RuntimeError("Requested CUDA devices are unavailable")
        encoded = yaml.safe_dump(config, sort_keys=False)
        tag = args.arm if args.mode == "official" else args.arm + "_sensitivity"
        if manifest is None:
            run.mkdir(parents=True, exist_ok=False)
            (run / "cfgs").mkdir()
            manifest = dict(phase="fine_tune", arm=args.arm, lion_commit=PIN, seed=recipe["SEED"], gpus=args.gpus, epochs=epochs,
                preparation_sha256=data_hash, implementation_sha256=implementation_digest(),
                config_sha256=hashlib.sha256(encoded.encode()).hexdigest(), r0=source)
            (run / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
        config_path = run / "cfgs" / (tag + ".yaml")
        if config_path.exists() and config_path.read_text() != encoded:
            raise ValueError("Refusing to overwrite a different resolved fine-tune config")
        config_path.write_text(encoded)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, yaml.YAMLError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
