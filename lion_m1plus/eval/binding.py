"""Bind final-epoch predictions to their checkpoint and immutable experiment inputs."""
import json
from pathlib import Path

from lion_m1plus.data.kitti import ROOT, sha256
from lion_m1plus.runs.monitoring import atomic_json


def parameter_counts(model):
    model = model.module if hasattr(model, "module") else model
    parameters = dict(model.named_parameters())
    return dict(total=int(sum(p.numel() for p in parameters.values())),
                head=int(sum(p.numel() for name, p in parameters.items() if name.startswith("roi_head."))))


def identity(run, arm, mode, checkpoint, thresholds):
    import torch
    run, checkpoint = Path(run).resolve(), Path(checkpoint).resolve()
    manifest = json.loads((run / "run.json").read_text())
    epoch = 80 if arm == "R0" else manifest["epochs"]
    if manifest["arm"] != arm or not checkpoint.is_relative_to(run):
        raise ValueError("Evaluation checkpoint/arm must belong to the recorded run")
    payload = torch.load(checkpoint, map_location="cpu")
    if payload.get("epoch") != epoch or checkpoint.name != f"checkpoint_epoch_{epoch}.pth":
        raise ValueError("Research evaluation requires the registered final epoch")
    run_hash = sha256(run / "run.json")
    if payload.get("run_manifest_sha256") != run_hash:
        raise ValueError("Checkpoint is not bound to this run manifest")
    if arm != "R0" and manifest.get("phase") != "from_scratch" and payload.get("fine_tune_run_sha256") != run_hash:
        raise ValueError("Fine-tune checkpoint run identity differs")
    if manifest.get("phase") == "from_scratch":
        if arm != "R3" or manifest.get("initialization") != "random" or "fine_tune_run_sha256" in payload:
            raise ValueError("Invalid independent from-scratch evaluation identity")
    tag = arm if mode == "official" else arm + "_sensitivity"
    return dict(arm=arm, mode=mode, epoch=epoch, run_manifest_sha256=run_hash,
        checkpoint_sha256=sha256(checkpoint), config_sha256=sha256(run / "cfgs" / (tag + ".yaml")),
        preparation_sha256=manifest["preparation_sha256"], count_thresholds_sha256=sha256(thresholds),
        val_split_sha256=sha256(ROOT / "external/LION/data/kitti/ImageSets/val.txt"))


def validate(result_pkl, expected):
    result_pkl = Path(result_pkl)
    record = json.loads(result_pkl.with_name("prediction_binding.json").read_text())
    if any(record.get(k) != v for k, v in expected.items()) or record.get("result_sha256") != sha256(result_pkl):
        raise ValueError("Prediction/checkpoint/config/data provenance mismatch")
    counts = record.get("parameters", {})
    if not all(type(counts.get(k)) is int and counts[k] >= 0 for k in ("total", "head")):
        raise ValueError("Missing actual model parameter counts in prediction binding")
    if counts["head"] > counts["total"] or record.get("frame_count") != 3769:
        raise ValueError("Invalid parameter counts or incomplete val predictions")
    return record


def install(run, arm, mode, checkpoint, action, thresholds):
    from eval_utils import eval_utils
    from functools import wraps
    import inspect
    import os
    original = eval_utils.eval_one_epoch
    signature = inspect.signature(original)

    @wraps(original)
    def evaluate(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        values = call.arguments
        cfg, epoch = values["cfg"], int(values["epoch_id"])
        path = Path(values["result_dir"]) / "result.pkl"
        source = Path(checkpoint) if action == "evaluate" else Path(run) / "output" / arm / "default/ckpt" / f"checkpoint_epoch_{epoch}.pth"
        expected = identity(run, arm, mode, source, thresholds)
        if epoch != expected["epoch"]:
            raise ValueError("Intermediate validation evaluation is disabled")
        if path.exists() or path.with_name("prediction_binding.json").exists():
            raise FileExistsError("Evaluation output already exists; preserve it and choose a fresh output directory")
        parameter_total = parameter_counts(values["model"])
        result = original(*args, **kwargs)
        if int(os.environ.get("RANK", "0")) == 0:
            import pickle
            from .results import prediction_check, official_metrics
            from lion_m1plus.data.kitti import load_splits
            predictions = pickle.loads(path.read_bytes())
            cap = cfg.MODEL.POST_PROCESSING.NMS_CONFIG.NMS_POST_MAXSIZE
            check = prediction_check(predictions, load_splits()["val"], cap)
            atomic_json(path.with_name("prediction_binding.json"), dict(expected,
                checkpoint=str(source.resolve()), result_sha256=sha256(path), frame_count=len(predictions),
                parameters=parameter_total, prediction_check=check, official_metrics=official_metrics(result)))
        return result
    eval_utils.eval_one_epoch = evaluate
