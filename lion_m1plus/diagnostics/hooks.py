"""Attach the diagnostics recorder to an upstream-built detector during evaluation only.

Enabled by setting LION_M1PLUS_DIAG_DIR before an `evaluate` launch. The recorder is injected
into every batch_dict (key "diagnostics"), block-level tier-B summaries are taken with forward
hooks on the detector's top-level modules, and everything is flushed at process exit.
"""
from contextlib import contextmanager
import atexit
import os
import time
from pathlib import Path

from lion_m1plus.data.kitti import ROOT

import torch

from .recorder import DiagnosticsRecorder

ENV_DIR = "LION_M1PLUS_DIAG_DIR"
ENV_FRAMES = "LION_M1PLUS_DIAG_FRAMES"


def _frames(batch_dict):
    ids = batch_dict.get("frame_id")
    return [str(f) for f in ids] if ids is not None else [str(i) for i in range(batch_dict["batch_size"])]


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def block_summaries(name, batch_dict):
    """Summaries of the outputs a block writes into batch_dict (one dict per frame)."""
    frames, out = _frames(batch_dict), {}
    for i, fid in enumerate(frames):
        entry = {}
        if name == "vfe" and "voxel_coords" in batch_dict:
            entry["voxels"] = int((batch_dict["voxel_coords"][:, 0] == i).sum())
        if name == "backbone_3d":
            for key, sparse in batch_dict.get("multi_scale_3d_features", {}).items():
                rows = sparse.indices[:, 0] == i
                entry[f"{key}_voxels"] = int(rows.sum())
                if rows.any():
                    feats = sparse.features[rows].float()
                    entry[f"{key}_mean"], entry[f"{key}_std"] = float(feats.mean()), float(feats.std(unbiased=False))
        if name == "map_to_bev_module" and "spatial_features" in batch_dict:
            f = batch_dict["spatial_features"][i].float()
            entry.update(bev_mean=float(f.mean()), bev_nonzero=float((f != 0).float().mean()))
        if name == "backbone_2d" and "spatial_features_2d" in batch_dict:
            f = batch_dict["spatial_features_2d"][i].float()
            entry.update(bev2d_mean=float(f.mean()), bev2d_std=float(f.std(unbiased=False)))
        if name == "dense_head" and "batch_cls_preds" in batch_dict and not isinstance(batch_dict["batch_cls_preds"], list):
            scores = torch.sigmoid(batch_dict["batch_cls_preds"][i].float()).max(dim=-1).values
            entry.update(stage1_max_score=float(scores.max()), stage1_over_0p1=int((scores > .1).sum()))
        if name == "roi_head" and "rois" in batch_dict:
            entry["rois"] = int((batch_dict["rois"][i, :, 3:6] > 0).all(-1).sum())
        out[fid] = entry
    return out


def attach(model, recorder):
    """Register the injection pre-hook and per-block timing/summary hooks; returns handles."""
    handles, starts = [], {}

    def inject(module, args):
        if args and isinstance(args[0], dict):
            args[0]["diagnostics"] = recorder

    handles.append(model.register_forward_pre_hook(inject))
    names = getattr(model, "module_topology", None) or []
    for name in names:
        module = getattr(model, name, None)
        if module is None:
            continue

        def pre(module, args, name=name):
            _sync()
            starts[name] = time.perf_counter()

        def post(module, args, output, name=name):
            _sync()
            elapsed = (time.perf_counter() - starts.pop(name, time.perf_counter())) * 1000
            batch_dict = output if isinstance(output, dict) else (args[0] if args else None)
            if not isinstance(batch_dict, dict):
                return
            full_block_capture(name, batch_dict, recorder)
            for fid, entry in block_summaries(name, batch_dict).items():
                entry["block_ms_batch"] = elapsed
                recorder.record_summary(f"block/{name}", fid, entry)

        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))
    def complete(module, args, output):
        if not isinstance(recorder, DiagnosticsRecorder) or not args or not isinstance(args[0], dict):
            return
        batch = args[0]
        ids = _frames(batch)
        predictions = output[0] if isinstance(output, tuple) else None
        if isinstance(predictions, list):
            for fid, prediction in zip(ids, predictions):
                for key in ("pred_boxes", "pred_scores", "pred_labels"):
                    tensor = prediction[key]
                    for tier in ("A", "C"):
                        recorder.record("final/" + key, tensor, [fid] * len(tensor), tier=tier)
        for fid in ids:
            recorder.flush_frame(fid)
    handles.append(model.register_forward_hook(complete))
    return handles


def install_from_environment(models_module):
    """Wrap pcdet.models.build_network when LION_M1PLUS_DIAG_DIR is set; no-op otherwise."""
    out_dir = os.environ.get(ENV_DIR)
    if not out_dir:
        return None
    frames = os.environ.get(ENV_FRAMES)
    out_dir = Path(out_dir)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    if frames:
        frames = Path(frames)
        frames = frames if frames.is_absolute() else ROOT / frames
    recorder = DiagnosticsRecorder(out_dir, frames)
    original = models_module.build_network

    def build_network(*args, **kwargs):
        model = original(*args, **kwargs)
        attach(model, recorder)
        return model

    models_module.build_network = build_network
    atexit.register(recorder.flush)
    return recorder


def full_block_capture(name, batch, recorder):
    """Copy only selected frame rows for full feature inspection (Tier A)."""
    if not isinstance(recorder, DiagnosticsRecorder) or "A" not in recorder.tiers:
        return
    ids = _frames(batch)
    def sparse_rows(key, features, indices):
        for index, fid in enumerate(ids):
            if fid in recorder.frames_a:
                rows = indices[:, 0] == index
                labels = [fid] * int(rows.sum())
                recorder.record(key + "/features", features[rows], labels, tier="A")
                recorder.record(key + "/indices", indices[rows], labels, tier="A")
    if name == "vfe" and "voxel_features" in batch:
        sparse_rows("block/vfe", batch["voxel_features"], batch["voxel_coords"])
    if name == "backbone_3d":
        for key, sparse in batch.get("multi_scale_3d_features", {}).items():
            sparse_rows("block/" + key, sparse.features, sparse.indices)
    key = {"map_to_bev_module": "spatial_features", "backbone_2d": "spatial_features_2d"}.get(name)
    if key and key in batch:
        recorder.record("block/" + key, batch[key], ids, tier="A")


@contextmanager
def capture(model, directory, frames, tiers=("A", "B", "C")):
    recorder = DiagnosticsRecorder(directory, frames, tiers=tiers)
    handles = attach(model, recorder)
    try:
        yield recorder
    finally:
        for handle in handles:
            handle.remove()
        recorder.flush()
