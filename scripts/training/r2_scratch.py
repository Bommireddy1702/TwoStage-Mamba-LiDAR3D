"""R2 control arm from scratch: EXACTLY the R3 from-scratch recipe, mixer = plain_ssm (no cue steering).

The only difference from R3 is MODEL.ROI_HEAD.MIXER.NAME: "plain_ssm" instead of "m1plus", which
builds the existing R2 mixer (RoISSMBlock conditioned=False: no phi/psiB networks) and makes the
head skip the cue computation. Everything else is taken from R3's own resolver and runtime:
lion_m1plus.runs.r3.resolve_config (recipe checks), r3_entry.install_model_hooks (random-init
record), the same optimizer-coverage check, monitoring/inspections, completed-epoch resume
validation and the automatic final epoch-80 evaluation.

Kept outside lion_m1plus/ on purpose: the R3 run manifest hashes every lion_m1plus/*.py file,
so adding code there would break the provenance check of the finished R3 run.

  python scripts/r2_scratch.py train [--dry-run]
  python scripts/r2_scratch.py train --checkpoint runs/r2_scratch_seed666/output/R2/default/ckpt/checkpoint_epoch_N.pth
  python scripts/r2_scratch.py diff        # full config diff vs the R3 run's resolved config
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from lion_m1plus.data.kitti import PIN, sha256
from lion_m1plus.models.integration import refinement_model_config
from lion_m1plus.runs import baseline, r3

ARM = "R2"
MIXER = "plain_ssm"
RUN = ROOT / "runs/r2_scratch_seed666"
R3_RUN = ROOT / "runs/r3_scratch_seed666"
LION = ROOT / "external/LION"


def prepared_root():
    data = yaml.safe_load((ROOT / "configs/kitti.yaml").read_text())
    return (ROOT / data["PREPARED_ROOT"]).expanduser().resolve()


def resolve_config(lion, prepared):
    config, recipe = r3.resolve_config(lion, prepared)  # validates configs/arms/r3.yaml recipe unchanged
    base, _ = baseline.resolve_config(lion, prepared, gpus=1)
    config["MODEL"] = refinement_model_config(base, lion, mixer=MIXER)
    return config, recipe


def flatten(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def config_diff(config):
    r3_config = yaml.safe_load((R3_RUN / "cfgs/R3.yaml").read_text())
    a, b = flatten(r3_config), flatten(config)
    return [dict(key=k, R3=a.get(k, "<absent>"), R2=b.get(k, "<absent>")) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def manifest_for(config_path, recipe, data_hash):
    return dict(arm=ARM, phase="from_scratch", initialization="random", epochs=80, lion_commit=PIN, gpus=1,
                seed=recipe["SEED"], preparation_sha256=data_hash, implementation_sha256=r3.implementation_digest(),
                config_sha256=sha256(config_path), mixer=MIXER, recipe_source="configs/arms/r3.yaml (R3 from-scratch recipe)")


def driver(args):
    lion, prepared = LION.resolve(), prepared_root()
    baseline.verify_source(lion)
    config, recipe = resolve_config(lion, prepared)
    diff = config_diff(config)
    allowed = {"MODEL.ROI_HEAD.MIXER.NAME"}
    if {d["key"] for d in diff} != allowed:
        raise ValueError(f"R2 config differs from the R3 run beyond the mixer: {diff}")
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    command = [sys.executable, str(Path(__file__).resolve()), "_entry", "--lion-root", str(lion)]
    if checkpoint:
        command += ["--checkpoint", str(checkpoint)]
    if args.dry_run:
        print(json.dumps(dict(status="planned_not_executed", arm=ARM, run_dir=str(RUN), diff_vs_r3=diff,
                              recipe=recipe, command=command), indent=2, default=str))
        return 0
    data_hash = baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
    if platform.system() != "Linux":
        raise RuntimeError("R2 execution requires Linux NVIDIA CUDA")
    if checkpoint:
        if not checkpoint.is_relative_to(RUN) or not checkpoint.name.startswith("checkpoint_epoch_"):
            raise ValueError("Only this R2 run's explicit completed-epoch checkpoint is accepted")
        verify_run(lion, prepared, data_hash)
        import torch
        payload = torch.load(checkpoint, map_location="cpu")
        r3.validate_checkpoint(payload, RUN)
        if checkpoint.name != f"checkpoint_epoch_{payload['epoch']}.pth":
            raise ValueError("Checkpoint filename and completed epoch disagree")
        del payload
    else:
        RUN.mkdir(parents=True, exist_ok=False)
        (RUN / "cfgs").mkdir()
        path = RUN / "cfgs/R2.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        (RUN / "run.json").write_text(json.dumps(manifest_for(path, recipe, data_hash), indent=2) + "\n")
        (RUN / "config_diff_vs_R3.json").write_text(json.dumps(diff, indent=2) + "\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    return 0


def verify_run(lion, prepared, data_hash):
    manifest = json.loads((RUN / "run.json").read_text())
    config, recipe = resolve_config(lion, prepared)
    path = RUN / "cfgs/R2.yaml"
    if manifest != manifest_for(path, recipe, data_hash) or yaml.safe_load(path.read_text()) != config:
        raise ValueError("R2 run initialization/source/data/config identity differs")
    return manifest, config


def patch_evaluation_identity():
    """The registered binding accepts only R3 as a from-scratch arm. Same checks, R2 also allowed."""
    from lion_m1plus.eval import binding
    import torch

    def identity(run, arm, mode, checkpoint, thresholds):
        run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
        manifest = json.loads((run / "run.json").read_text())
        epoch = manifest["epochs"]
        if manifest["arm"] != arm or arm != ARM or not checkpoint.is_relative_to(run):
            raise ValueError("Evaluation checkpoint/arm must belong to the recorded R2 run")
        payload = torch.load(checkpoint, map_location="cpu")
        if payload.get("epoch") != epoch or checkpoint.name != f"checkpoint_epoch_{epoch}.pth":
            raise ValueError("Research evaluation requires the registered final epoch")
        run_hash = sha256(run / "run.json")
        if payload.get("run_manifest_sha256") != run_hash:
            raise ValueError("Checkpoint is not bound to this run manifest")
        if manifest.get("phase") != "from_scratch" or manifest.get("initialization") != "random" or "fine_tune_run_sha256" in payload:
            raise ValueError("Invalid independent from-scratch evaluation identity")
        tag = arm if mode == "official" else arm + "_sensitivity"
        return dict(arm=arm, mode=mode, epoch=epoch, run_manifest_sha256=run_hash,
            checkpoint_sha256=sha256(checkpoint), config_sha256=sha256(run / "cfgs" / (tag + ".yaml")),
            preparation_sha256=manifest["preparation_sha256"], count_thresholds_sha256=sha256(thresholds),
            val_split_sha256=sha256(ROOT / "external/LION/data/kitti/ImageSets/val.txt"))
    binding.identity = identity


def entry(args):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("R2 runtime requires one visible NVIDIA GPU")
    lion = args.lion_root.resolve()
    baseline.verify_source(lion)
    config = yaml.safe_load((RUN / "cfgs/R2.yaml").read_text())
    prepared = Path(config["DATA_CONFIG"]["DATA_PATH"])
    data_hash = baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
    manifest, config = verify_run(lion, prepared, data_hash)
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if checkpoint:
        payload = torch.load(checkpoint, map_location="cpu")
        r3.validate_checkpoint(payload, RUN)
        del payload
    elif any((RUN / "output/R2/default/ckpt").glob("*.pth")):
        raise ValueError("Existing checkpoints require explicit same-run resume")
    sys.path[:0] = [str(lion / "tools"), str(lion)]
    os.chdir(RUN)
    from pcdet import models
    from pcdet.config import cfg
    from pcdet.models.detectors.detector3d_template import Detector3DTemplate
    from lion_m1plus.models.integration import register_models
    from lion_m1plus.runs.lion_entry import strict_model_state, tool_arguments
    from lion_m1plus.runs.r3_entry import install_model_hooks
    register_models()
    cfg.ROOT_DIR = RUN
    Detector3DTemplate._load_state_dict = strict_model_state
    install_model_hooks(models, RUN, manifest, fresh=checkpoint is None)
    original_build = models.build_network

    def build_network(*positional, **keywords):
        model = original_build(*positional, **keywords)
        names = [n for n, _ in model.named_modules()]
        if any(part in ("phi", "phi_b", "psiB", "psiB_b", "cue_proj") for n in names for part in n.split(".")):
            raise ValueError("R2 must not contain cue networks")
        if model.roi_head.needs_cues or model.roi_head.mixer.name != MIXER:
            raise ValueError("R2 head must not compute cues")
        return model
    models.build_network = build_network
    from train_utils import optimization
    from lion_m1plus.envcheck.smoke import optimizer_coverage
    original_optimizer = optimization.build_optimizer

    def build_optimizer(model, optimization_config):
        optimizer = original_optimizer(model, optimization_config)
        optimizer_coverage(model, optimizer)
        return optimizer
    optimization.build_optimizer = build_optimizer
    from lion_m1plus.runs.monitoring import install
    monitor = install(RUN, ARM, config, keep_open=True)
    patch_evaluation_identity()
    tool = lion / "tools/train.py"
    arguments = tool_arguments("train", 1, "official", checkpoint)
    arguments[arguments.index("--cfg_file") + 1] = "cfgs/R2.yaml"
    sys.argv = [str(tool)] + arguments
    from lion_m1plus.runs.runtime import execute
    execute("train", RUN, ARM, "official", checkpoint, config, str(tool), monitor=monitor)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("train", "diff", "_entry"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lion-root", type=Path, default=LION)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "_entry":
        entry(args)
        return 0
    if args.action == "diff":
        config, _ = resolve_config(LION.resolve(), prepared_root())
        print(json.dumps(config_diff(config), indent=2, default=str))
        return 0
    try:
        return driver(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, yaml.YAMLError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(status="failed", error=str(exc)), indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
