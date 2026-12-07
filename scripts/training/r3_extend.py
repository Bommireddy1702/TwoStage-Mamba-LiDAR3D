"""R3 extended training (student decision 18 Nov 2026): +20 epochs from R3 checkpoint_epoch_80.

Supplementary run only. The 80-epoch R3 result stays the registered comparison number.
Initialization: full R3 epoch-80 model weights (backbone + M1+ head), fresh optimizer.
Schedule: registered fine-tune policy (D16/D18): adam_onecycle, peak LR 0.00045, DIV 10,
PCT_START 0.4, batch 8, FP32, seed 666; NUM_EPOCHS 20 for this run only.

Kept outside lion_m1plus/ on purpose: the R3 run manifest hashes every lion_m1plus/*.py file,
so adding code there would break provenance checks of the 80-epoch run.

  python scripts/r3_extend.py train [--dry-run]
  python scripts/r3_extend.py train --checkpoint <run>/output/R3/default/ckpt/checkpoint_epoch_N.pth   # resume
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from lion_m1plus.data.kitti import PIN, sha256
from lion_m1plus.runs import baseline, r3

EPOCHS = 20
PEAK_LR = 0.00045
SOURCE_RUN = ROOT / "runs/r3_scratch_seed666"
SOURCE_CKPT = SOURCE_RUN / "output/R3/default/ckpt/checkpoint_epoch_80.pth"
RUN = ROOT / "runs/r3_extend20_seed666"
LION = ROOT / "external/LION"
FT_KEYS = ("OPTIMIZER", "DIV_FACTOR", "PCT_START", "MOMS", "WEIGHT_DECAY", "GRAD_NORM_CLIP", "LR_WARMUP")


def resolve_config():
    config = yaml.safe_load((SOURCE_RUN / "cfgs/R3.yaml").read_text())
    policy = yaml.safe_load((ROOT / "configs/defaults_pending.yaml").read_text())["FINE_TUNE"]
    if policy["PEAK_LR"] != PEAK_LR or policy["TOTAL_BATCH_SIZE"] != baseline.TOTAL_BATCH or policy["PRECISION"] != "fp32":
        raise ValueError("Fine-tune policy differs from D16/D18")
    optim = config["OPTIMIZATION"]
    for key in FT_KEYS:
        optim[key] = policy[key]
    optim.update(LR=PEAK_LR, NUM_EPOCHS=EPOCHS)
    return config


def tool_arguments(checkpoint=None):
    args = ["--cfg_file", "cfgs/R3.yaml", "--workers", "4", "--extra_tag", "default",
            "--batch_size", str(baseline.TOTAL_BATCH), "--epochs", str(EPOCHS), "--fix_random_seed",
            "--num_epochs_to_eval", "0", "--max_ckpt_save_num", str(EPOCHS), "--wo_gpu_stat"]
    if checkpoint:
        args += ["--ckpt", str(checkpoint)]
    return args


def driver(args):
    import torch
    config = resolve_config()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    command = [sys.executable, str(Path(__file__).resolve()), "_entry"]
    if checkpoint:
        command += ["--checkpoint", str(checkpoint)]
    if args.dry_run:
        print(json.dumps(dict(status="planned_not_executed", run_dir=str(RUN), source=str(SOURCE_CKPT),
            epochs=EPOCHS, peak_lr=PEAK_LR, start_lr=PEAK_LR / config["OPTIMIZATION"]["DIV_FACTOR"],
            total_batch_size=baseline.TOTAL_BATCH, optimization=config["OPTIMIZATION"], command=command), indent=2))
        return 0
    baseline.verify_source(LION)
    prepared = Path(config["DATA_CONFIG"]["DATA_PATH"])
    data_hash = baseline.verify_prepared(prepared, LION / "data/kitti/ImageSets")
    payload = torch.load(SOURCE_CKPT, map_location="cpu")
    r3.validate_checkpoint(payload, SOURCE_RUN, final=True)  # R3 run identity + completed epoch 80
    del payload
    if checkpoint is None:
        if RUN.exists():
            raise ValueError("Run directory exists; resume explicitly with --checkpoint")
        RUN.mkdir(parents=True)
        (RUN / "cfgs").mkdir()
        encoded = yaml.safe_dump(config, sort_keys=False)
        (RUN / "cfgs/R3.yaml").write_text(encoded)
        manifest = dict(arm="R3", phase="extended_fine_tune", initialization="r3_epoch80", epochs=EPOCHS,
            lion_commit=PIN, gpus=1, seed=666, preparation_sha256=data_hash,
            config_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
            source=dict(run_dir=str(SOURCE_RUN), checkpoint=str(SOURCE_CKPT), checkpoint_sha256=sha256(SOURCE_CKPT),
                        run_manifest_sha256=sha256(SOURCE_RUN / "run.json")),
            decision="Student 18 Nov 2026: +20 epochs for R3 as a supplementary result; 80-epoch R3 stays primary")
        (RUN / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    elif not checkpoint.is_relative_to(RUN):
        raise ValueError("Resume checkpoint must belong to this extended run")
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    return 0


def entry(args):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Extended R3 requires one visible NVIDIA GPU")
    baseline.verify_source(LION)
    manifest = json.loads((RUN / "run.json").read_text())
    config = yaml.safe_load((RUN / "cfgs/R3.yaml").read_text())
    if (config != resolve_config() or manifest["epochs"] != EPOCHS or manifest["phase"] != "extended_fine_tune"
            or sha256(RUN / "cfgs/R3.yaml") != manifest["config_sha256"]):
        raise ValueError("Extended run config/manifest differs from this script")
    prepared = Path(config["DATA_CONFIG"]["DATA_PATH"])
    if baseline.verify_prepared(prepared, LION / "data/kitti/ImageSets") != manifest["preparation_sha256"]:
        raise ValueError("Prepared data changed")
    from lion_m1plus.runs.checkpoints import matching_state, tensor_digest, validate_checkpoint, validate_optimizer_state
    run_hash = sha256(RUN / "run.json")
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if checkpoint:
        payload = torch.load(checkpoint, map_location="cpu")
        validate_checkpoint(payload, run_hash, EPOCHS)
        if checkpoint.name != f"checkpoint_epoch_{payload['epoch']}.pth" or payload["epoch"] >= EPOCHS:
            raise ValueError("Resume needs a completed, non-final epoch checkpoint")
        del payload
    elif any((RUN / "output/R3/default/ckpt").glob("*.pth")):
        raise ValueError("Existing checkpoints require explicit resume")
    sys.path[:0] = [str(LION / "tools"), str(LION)]
    os.chdir(RUN)
    from pcdet import models
    from pcdet.config import cfg
    from pcdet.models.detectors.detector3d_template import Detector3DTemplate
    from pcdet.utils import common_utils
    from train_utils import optimization, train_utils
    from lion_m1plus.models.integration import register_models
    from lion_m1plus.runs.lion_entry import strict_model_state
    from lion_m1plus.runs.finetune_entry import validate_progress
    from lion_m1plus.runs.optim import build_optimizer
    register_models()
    cfg.ROOT_DIR = RUN
    Detector3DTemplate._load_state_dict = strict_model_state
    original_build, original_state, original_train = (models.build_network, train_utils.checkpoint_state,
                                                      train_utils.train_model)
    seed = manifest["seed"]

    def build_network(*positional, **keywords):
        model = original_build(*positional, **keywords)
        if checkpoint is None:
            if sha256(SOURCE_CKPT) != manifest["source"]["checkpoint_sha256"]:
                raise ValueError("R3 epoch-80 checkpoint changed after registration")
            state = torch.load(SOURCE_CKPT, map_location="cpu")["model_state"]
            matching_state(model.state_dict(), state)
            model.load_state_dict(state, strict=True)
            record = dict(initialization="r3_epoch80", source_checkpoint=str(SOURCE_CKPT),
                model_sha256=tensor_digest(state), fresh_optimizer=True, start_epoch=0, start_iter=0)
            with (RUN / "initialization.json").open("x") as stream:
                json.dump(record, stream, indent=2)
                stream.write("\n")
            common_utils.set_random_seed(seed)
        return model

    def load_with_optimizer(model, filename, to_cpu=False, optimizer=None, logger=None):
        payload = torch.load(filename, map_location="cpu")
        validate_checkpoint(payload, run_hash, EPOCHS)
        validate_optimizer_state(optimizer, payload["optimizer_state"])
        model._load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        common_utils.set_random_seed(seed)
        return payload["it"], payload["epoch"]

    def checkpoint_state(*positional, **keywords):
        state = original_state(*positional, **keywords)
        state["fine_tune_run_sha256"] = run_hash
        return state

    import functools

    @functools.wraps(original_train)  # monitoring binds arguments via the wrapped signature
    def train_model(*positional, **keywords):
        import inspect
        call = inspect.signature(original_train).bind(*positional, **keywords)
        call.apply_defaults()
        values = call.arguments
        validate_progress(values["start_epoch"], values["start_iter"], len(values["train_loader"]), EPOCHS)
        return original_train(*positional, **keywords)

    models.build_network = build_network
    Detector3DTemplate.load_params_with_optimizer = load_with_optimizer
    optimization.build_optimizer = build_optimizer
    train_utils.checkpoint_state = checkpoint_state
    train_utils.train_model = train_model
    from lion_m1plus.runs.monitoring import install
    monitor = install(RUN, "R3", config, keep_open=True)
    tool = LION / "tools/train.py"
    sys.argv = [str(tool)] + tool_arguments(checkpoint)
    from lion_m1plus.runs.runtime import execute
    execute("train", RUN, "R3", "official", checkpoint, config, str(tool), monitor=monitor)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("train", "_entry"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "_entry":
        entry(args)
        return 0
    try:
        return driver(args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(status="failed", error=str(exc)), indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
