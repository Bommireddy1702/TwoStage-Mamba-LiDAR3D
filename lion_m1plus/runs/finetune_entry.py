"""Phase-2 runtime hooks around pinned train/test tools; no upstream file edits."""
import argparse
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import platform
import sys

import yaml

from lion_m1plus.data.kitti import sha256
from . import baseline, finetune


def tool_arguments(action, arm, epochs, gpus, mode, checkpoint=None):
    tag = arm if mode == "official" else arm + "_sensitivity"
    args = ["--cfg_file", f"cfgs/{tag}.yaml", "--workers", "4", "--extra_tag", "default"]
    if action == "train":
        args += ["--batch_size", str(baseline.TOTAL_BATCH), "--epochs", str(epochs), "--fix_random_seed",
                 "--num_epochs_to_eval", "0", "--max_ckpt_save_num", str(epochs), "--wo_gpu_stat"]
        if gpus > 1:
            args += ["--launcher", "pytorch", "--sync_bn", "--local_rank", os.environ.get("LOCAL_RANK", "0")]
    else:
        args += ["--batch_size", "1", "--eval_tag", mode, "--save_to_file"]
    if checkpoint:
        args += ["--ckpt", str(checkpoint)]
    return args


def validate_progress(epoch, iteration, steps, epochs):
    if type(steps) is not int or steps < 1 or not 0 <= epoch < epochs or iteration != epoch * steps:
        raise ValueError("Resume requires a completed epoch with consistent iteration count and remaining work")


def install_training_hooks(models, template, cfg, manifest, run, resume):
    import torch
    from train_utils import optimization, train_utils
    from pcdet.utils import common_utils
    from .checkpoints import transfer_r0, initialize_head, validate_checkpoint, validate_optimizer_state
    from .optim import build_optimizer
    original_build = models.build_network
    original_checkpoint = train_utils.checkpoint_state
    original_train = train_utils.train_model
    run_hash = sha256(run / "run.json")
    epochs = manifest["epochs"]

    def build_network(*args, **kwargs):
        model = original_build(*args, **kwargs)
        if not resume:
            source = Path(manifest["r0"]["checkpoint"])
            if sha256(source) != manifest["r0"]["checkpoint_sha256"]:
                raise ValueError("R0 checkpoint changed after this run's initialization was registered")
            payload = torch.load(source, map_location="cpu")
            report = transfer_r0(model, payload)
            del payload
            if getattr(model, "roi_head", None) is not None:
                report["head"] = initialize_head(model.roi_head, manifest["seed"])
            if int(os.environ.get("RANK", "0")) == 0:
                path = run / "initialization.json"
                encoded = json.dumps(report, indent=2) + "\n"
                if path.exists() and path.read_text() != encoded:
                    raise ValueError("Fresh initialization differs from the existing initialization record")
                path.write_text(encoded)
            # Different constructors consume different amounts of RNG. Pair training streams explicitly.
            common_utils.set_random_seed(manifest["seed"] + cfg.LOCAL_RANK)
        return model

    def load_with_optimizer(model, filename, to_cpu=False, optimizer=None, logger=None):
        payload = torch.load(filename, map_location="cpu")
        validate_checkpoint(payload, run_hash, epochs)
        if optimizer is None:
            raise ValueError("Training resume requires the single-group optimizer")
        validate_optimizer_state(optimizer, payload["optimizer_state"])
        model._load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        common_utils.set_random_seed(manifest["seed"] + cfg.LOCAL_RANK)
        return payload["it"], payload["epoch"]

    def checkpoint_state(*args, **kwargs):
        state = original_checkpoint(*args, **kwargs)
        state["fine_tune_run_sha256"] = run_hash
        return state

    @wraps(original_train)
    def train_model(*args, **kwargs):
        call = inspect.signature(original_train).bind(*args, **kwargs)
        call.apply_defaults()
        values = call.arguments
        validate_progress(values["start_epoch"], values["start_iter"], len(values["train_loader"]), epochs)
        return original_train(*args, **kwargs)

    models.build_network = build_network
    template.load_params_with_optimizer = load_with_optimizer
    optimization.build_optimizer = build_optimizer
    train_utils.checkpoint_state = checkpoint_state
    train_utils.train_model = train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--arm", choices=list(finetune.arms()), required=True)
    parser.add_argument("--lion-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--mode", choices=("official", "sensitivity"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    import torch
    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise RuntimeError("Fine-tune entry requires Linux NVIDIA CUDA; no CPU/MPS fallback")
    if torch.cuda.device_count() != args.gpus:
        raise ValueError("Runtime CUDA visibility differs from the requested GPU count")
    run, lion = args.run_dir.resolve(), args.lion_root.resolve()
    baseline.verify_source(lion)
    config = yaml.safe_load((run / "cfgs" / (args.arm + ".yaml")).read_text())
    prepared = Path(config["DATA_CONFIG"]["DATA_PATH"])
    data_hash = baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
    manifest, training_config = finetune.verify_run(run, args.arm, lion, prepared, data_hash)
    epochs = training_config["OPTIMIZATION"]["NUM_EPOCHS"]
    if args.gpus != (manifest["gpus"] if args.action == "train" else 1):
        raise ValueError("Runtime GPU count differs from this run's train/evaluation contract")
    if args.action == "train" and args.mode != "official":
        raise ValueError("Sensitivity is evaluation-only")
    tag = args.arm if args.mode == "official" else args.arm + "_sensitivity"
    expected, _ = finetune.resolve_config(args.arm, lion, prepared, manifest["gpus"], args.mode, require_epochs=True)
    if yaml.safe_load((run / "cfgs" / (tag + ".yaml")).read_text()) != expected:
        raise ValueError("Runtime config differs from the registered arm policy")
    from .checkpoints import matching_state, validate_checkpoint
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        if not checkpoint.is_relative_to(run):
            raise ValueError("Resume/evaluation checkpoint is outside this run")
        payload = torch.load(checkpoint, map_location="cpu")
        validate_checkpoint(payload, sha256(run / "run.json"), epochs, final=args.action == "evaluate")
        if checkpoint.name != f"checkpoint_epoch_{payload['epoch']}.pth":
            raise ValueError("Only completed-epoch checkpoints may be used")
        del payload
    elif args.action == "evaluate":
        raise ValueError("Evaluation requires an explicit final checkpoint")
    elif any((run / "output" / args.arm / "default/ckpt").glob("*.pth")):
        raise ValueError("Existing checkpoints require explicit resume; automatic selection is disabled")
    sys.path[:0] = [str(lion / "tools"), str(lion)]
    os.chdir(run)
    from pcdet.config import cfg
    from pcdet import models
    from pcdet.models.detectors.detector3d_template import Detector3DTemplate
    from lion_m1plus.models.integration import register_models
    register_models()
    cfg.ROOT_DIR = run

    def strict_state(model, state, *, strict=True):
        expected = model.state_dict()
        matching_state(expected, state)
        model.load_state_dict(state, strict=True)
        return expected, state
    Detector3DTemplate._load_state_dict = strict_state
    # cfg is populated by upstream parse_config before any hooked construction runs.
    monitor = None
    if args.action == "train":
        install_training_hooks(models, Detector3DTemplate, cfg, manifest, run, args.checkpoint is not None)
        from .monitoring import install
        monitor = install(run, args.arm, training_config, keep_open=True)
    else:
        from lion_m1plus.diagnostics.hooks import install_from_environment
        install_from_environment(models)  # no-op unless LION_M1PLUS_DIAG_DIR is set
    tool = "train.py" if args.action == "train" else "test.py"
    sys.argv = [str(lion / "tools" / tool)] + tool_arguments(
        args.action, args.arm, epochs, args.gpus, args.mode, args.checkpoint)
    from .runtime import execute
    execute(args.action, run, args.arm, args.mode, args.checkpoint, training_config, sys.argv[0], monitor=monitor)


if __name__ == "__main__":
    main()
