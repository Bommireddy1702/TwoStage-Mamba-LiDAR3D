"""Runtime adapter for upstream tools; leaves the pinned source files untouched."""
import argparse
import os
from pathlib import Path
import sys


def strict_model_state(model, state, *, strict=True):
    expected = model.state_dict()
    from .checkpoints import matching_state
    matching_state(expected, state)
    model.load_state_dict(state, strict=True)
    return expected, state


def tool_arguments(action, gpus, mode, checkpoint=None):
    tag = "R0" if mode == "official" else "R0_sensitivity"
    args = ["--cfg_file", f"cfgs/{tag}.yaml", "--workers", "4", "--extra_tag", "default"]
    if action == "train":
        from .baseline import TOTAL_BATCH
        args += ["--batch_size", str(TOTAL_BATCH), "--epochs", "80", "--fix_random_seed",
                 "--num_epochs_to_eval", "0", "--max_ckpt_save_num", "80", "--wo_gpu_stat"]
        if gpus > 1:
            args += ["--launcher", "pytorch", "--sync_bn", "--local_rank", os.environ.get("LOCAL_RANK", "0")]
    else:
        args += ["--batch_size", "1", "--eval_tag", mode, "--save_to_file"]
    if checkpoint:
        args += ["--ckpt", str(checkpoint)]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--lion-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.lion_root / "tools"), str(args.lion_root)]
    os.chdir(args.run_dir)
    from pcdet.config import cfg
    from pcdet.models.detectors.detector3d_template import Detector3DTemplate
    cfg.ROOT_DIR = args.run_dir
    # Upstream evaluation otherwise accepts partial checkpoint loads silently.
    Detector3DTemplate._load_state_dict = strict_model_state
    if args.action == "train" and args.checkpoint:
        import torch
        from lion_m1plus.data.kitti import sha256
        from .baseline import STEPS_PER_EPOCH
        payload = torch.load(args.checkpoint, map_location="cpu")
        epoch = payload.get("epoch")
        if (type(epoch) is not int or not 1 <= epoch < 80
                or args.checkpoint.name != f"checkpoint_epoch_{epoch}.pth"
                or payload.get("it") != epoch * STEPS_PER_EPOCH
                or payload.get("run_manifest_sha256") != sha256(args.run_dir / "run.json")):
            raise ValueError("R0 resume requires this run's completed epoch with consistent iteration count")
        del payload
    if args.action == "evaluate":
        import torch
        from pcdet import models
        from lion_m1plus.diagnostics.hooks import install_from_environment
        install_from_environment(models)  # no-op unless LION_M1PLUS_DIAG_DIR is set
        metadata = torch.load(args.checkpoint, map_location="cpu")
        if metadata.get("epoch") != 80:
            raise ValueError("Checkpoint contents must confirm final epoch80")
        del metadata
    import yaml
    run = args.run_dir.resolve()
    config = yaml.safe_load((run / "cfgs/R0.yaml").read_text())
    monitor = None
    if args.action == "train":
        from .monitoring import install
        monitor = install(run, "R0", config, keep_open=True)
    tool = "train.py" if args.action == "train" else "test.py"
    sys.argv = [str(args.lion_root / "tools" / tool)] + tool_arguments(
        args.action, args.gpus, args.mode, args.checkpoint)
    from .runtime import execute
    execute(args.action, run, "R0", args.mode, args.checkpoint, config, sys.argv[0], monitor=monitor)


if __name__ == "__main__":
    main()
