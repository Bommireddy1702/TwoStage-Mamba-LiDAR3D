"""Block-level diagnostics recorder (tiers A/B/C); evaluation-only, never used for tuning.

Tier A: full tensors, only for the frozen diagnostic frame list (configs/diagnostic_frames.txt).
Tier B: per-frame summary statistics (count/mean/std/min/max) for every frame.
Tier C: compact per-RoI / per-frame tensors for every frame (proposal recall, IoU before/after
        refinement, cue-offset relations, empty-grid fractions).
All tensors are detached and copied to CPU at the recorder boundary.
"""
import json
from pathlib import Path

import torch

TIERS = ("A", "B", "C")


def read_frame_list(path):
    if path is None:
        return set()
    lines = [line.split("#", 1)[0].strip() for line in Path(path).read_text().splitlines()]
    frames = [line for line in lines if line]
    if len(set(frames)) != len(frames):
        raise ValueError("Diagnostic frame list contains duplicates")
    return set(frames)


def _summary(tensor):
    values = tensor.detach().float().reshape(-1)
    nonfinite = int((~torch.isfinite(values)).sum())
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return dict(count=0, nonfinite=nonfinite, mean=None, std=None, min=None, max=None)
    return dict(count=int(values.numel()), nonfinite=nonfinite, mean=float(values.mean()),
                std=float(values.std(unbiased=False)), min=float(values.min()), max=float(values.max()))


class DiagnosticsRecorder:
    """record(name, tensor, frame_ids, tier): one frame id per row along the frame axis."""

    def __init__(self, out_dir, frame_list=None, tiers=TIERS, enabled=True):
        if not set(tiers) <= set(TIERS):
            raise ValueError("Unknown diagnostics tier")
        self.out_dir = Path(out_dir)
        if self.out_dir.exists() and any(self.out_dir.iterdir()):
            raise FileExistsError(f"Diagnostic outputs already exist: {self.out_dir}")
        self.frames_a = read_frame_list(frame_list) if isinstance(frame_list, (str, Path)) else set(frame_list or ())
        self.tiers, self.enabled = tuple(tiers), enabled
        self._a, self._b, self._c = {}, [], {}
        self.flushed = False
        self._axes = {}
        self._written_a = set()

    @staticmethod
    def _frame_axis(tensor, frame_ids):
        n = len(frame_ids)
        if tensor.ndim == 0:
            raise ValueError("Diagnostics require tensors with a frame/RoI axis")
        if tensor.shape[0] == n:
            return 0
        axes = [i for i, size in enumerate(tensor.shape) if size == n]
        if len(axes) != 1:
            raise ValueError(f"Cannot align tensor {tuple(tensor.shape)} with {n} frame ids")
        return axes[0]

    def record(self, name, tensor, frame_ids, tier="A"):
        if not self.enabled or tensor is None or tier not in self.tiers:
            return
        if tier not in TIERS:
            raise ValueError("Unknown diagnostics tier")
        frame_ids = [str(f) for f in frame_ids]
        tensor = tensor.detach()
        axis = 2 if name in ("diag/delta_offset", "diag/b_offset") else self._frame_axis(tensor, frame_ids)
        if tensor.shape[axis] != len(frame_ids):
            raise ValueError("Offset RoI axis does not align with frame IDs")
        self._axes[name] = axis
        for frame in dict.fromkeys(frame_ids):
            if tier == "A" and frame not in self.frames_a:
                continue
            index = torch.tensor([i for i, f in enumerate(frame_ids) if f == frame], device=tensor.device)
            rows = tensor.index_select(axis, index).cpu()
            if tier == "A":
                if frame in self.frames_a:
                    self._a.setdefault(frame, {}).setdefault(name, []).append(rows.clone())
            elif tier == "B":
                self._b.append(dict(frame_id=frame, name=name, **_summary(rows)))
            else:
                self._c.setdefault(name, {}).setdefault(frame, []).append(rows.clone())

    def record_summary(self, name, frame_id, values):
        """Tier-B scalar summaries (e.g. voxel counts, timings) for one frame."""
        if self.enabled and "B" in self.tiers:
            entry = dict(frame_id=str(frame_id), name=name)
            entry.update({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in values.items()})
            self._b.append(entry)

    def flush_frame(self, frame):
        """Publish a completed frame immediately; avoid retaining full tensors until process exit."""
        items = self._a.pop(frame, {})
        if not items:
            return
        folder = self.out_dir / "A" / frame
        folder.mkdir(parents=True, exist_ok=True)
        for name, chunks in items.items():
            path = folder / (name.replace("/", "__") + ".pt")
            if path.exists():
                raise FileExistsError(f"Diagnostic frame output already exists: {path}")
            torch.save(torch.cat(chunks, dim=self._axes[name]) if len(chunks) > 1 else chunks[0], path)
        self._written_a.add(frame)

    def flush(self):
        if not self.enabled or self.flushed:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for frame in list(self._a):
            self.flush_frame(frame)
        if self._b:
            (self.out_dir / "B").mkdir(parents=True, exist_ok=True)
            with (self.out_dir / "B" / "summaries.jsonl").open("w") as stream:
                for entry in self._b:
                    stream.write(json.dumps(entry, allow_nan=False) + "\n")
        if self._c:
            (self.out_dir / "C").mkdir(parents=True, exist_ok=True)
            for name, frames in self._c.items():
                torch.save({f: (torch.cat(c, dim=self._axes[name]) if len(c) > 1 else c[0]) for f, c in frames.items()},
                           self.out_dir / "C" / (name.replace("/", "__") + ".pt"))
        (self.out_dir / "index.json").write_text(json.dumps(dict(
            tiers=list(self.tiers), tier_a_frames=sorted(self._written_a), tier_a_requested=sorted(self.frames_a),
            tier_b_entries=len(self._b), tier_c_names=sorted(self._c),
            tier_c_frames=len(next(iter(self._c.values()))) if self._c else 0), indent=2) + "\n")
        self.flushed = True
