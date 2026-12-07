"""R3 runtime: random initialization, original R0 optimizer, independent artifacts."""
import argparse
import json
import os
from pathlib import Path
import sys

from . import baseline, r3
from .lion_entry import strict_model_state, tool_arguments


def install_model_hooks(models, run, manifest, *, fresh):
    """Record constructor initialization without loading any external model weights."""
    original_build = models.build_network

    def build_network(*positional, **keywords):
        model = original_build(*positional, **keywords)
        if not all(p.requires_grad for p in model.parameters()):
            raise ValueError("R3 from-scratch training must not freeze parameters")
        if fresh:
            from .checkpoints import tensor_digest
            state = model.state_dict()
            record = dict(initialization="random", pretrained_checkpoint=None,
                seed=manifest["seed"], start_epoch=0, start_iter=0, fresh_optimizer=True,
                model_sha256=tensor_digest(state),
                backbone_sha256=tensor_digest({k: v for k, v in state.items() if not k.startswith("roi_head.")}),
                head_sha256=tensor_digest({k: v for k, v in state.items() if k.startswith("roi_head.")}))
            path = run / "initialization.json"
            with path.open("x") as stream:
                json.dump(record, stream, indent=2)
                stream.write("\n")
        return model

    models.build_network = build_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--lion-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("R3 runtime requires one visible NVIDIA GPU")
    run, lion = args.run_dir.resolve(), args.lion_root.resolve()
    baseline.verify_source(lion)
    import yaml
    config = yaml.safe_load((run / "cfgs/R3.yaml").read_text())
    prepared = Path(config["DATA_CONFIG"]["DATA_PATH"])
    data_hash = baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
    manifest, config = r3.verify_run(run, lion, prepared, data_hash)
    if args.checkpoint:
        args.checkpoint = args.checkpoint.resolve()
        if not args.checkpoint.is_relative_to(run):
            raise ValueError("Checkpoint is outside this independent R3 run")
        payload = torch.load(args.checkpoint, map_location="cpu")
        r3.validate_checkpoint(payload, run, final=args.action == "evaluate")
        if args.checkpoint.name != f"checkpoint_epoch_{payload['epoch']}.pth":
            raise ValueError("Checkpoint name and epoch disagree")
        del payload
    elif args.action == "evaluate":
        raise ValueError("Evaluation requires the explicit final checkpoint")
    elif any((run / "output/R3/default/ckpt").glob("*.pth")):
        raise ValueError("Existing checkpoints require explicit same-run resume")
    sys.path[:0] = [str(lion / "tools"), str(lion)]
    os.chdir(run)
    from pcdet import models
    from pcdet.config import cfg
    from pcdet.models.detectors.detector3d_template import Detector3DTemplate
    from lion_m1plus.models.integration import register_models
    register_models()
    cfg.ROOT_DIR = run
    Detector3DTemplate._load_state_dict = strict_model_state
    install_model_hooks(models, run, manifest, fresh=args.action == "train" and args.checkpoint is None)
    monitor = None
    if args.action == "train":
        from train_utils import optimization
        from lion_m1plus.envcheck.smoke import optimizer_coverage
        original_optimizer = optimization.build_optimizer

        def build_optimizer(model, optimization_config):
            optimizer = original_optimizer(model, optimization_config)
            optimizer_coverage(model, optimizer)
            return optimizer

        optimization.build_optimizer = build_optimizer
        from .monitoring import install
        monitor = install(run, "R3", config, keep_open=True)
    else:
        from lion_m1plus.diagnostics.hooks import install_from_environment
        install_from_environment(models)
    tool = lion / "tools" / ("train.py" if args.action == "train" else "test.py")
    # Identical R0 flags, with only the independent model/config tag changed.
    arguments = tool_arguments(args.action, 1, "official", args.checkpoint)
    arguments[arguments.index("--cfg_file") + 1] = "cfgs/R3.yaml"
    sys.argv = [str(tool)] + arguments
    from .runtime import execute
    execute(args.action, run, "R3", "official", args.checkpoint, config, str(tool), monitor=monitor)


if __name__ == "__main__":
    main()
