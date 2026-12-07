"""CPU checks for the step-11 diagnostics (recorder, hooks, neighbour-cap counts, analysis, frames)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lion_m1plus.diagnostics.recorder import DiagnosticsRecorder, read_frame_list
from lion_m1plus.diagnostics.neighbour_cap import candidate_counts, CapProbe
from lion_m1plus.diagnostics import analyze, select_frames, hooks


def test_recorder_tiers_alignment_and_flush(tmp_path):
    frames = tmp_path / "frames.txt"
    frames.write_text("# header\n000002  # far\n")
    assert read_frame_list(frames) == {"000002"}
    rec = DiagnosticsRecorder(tmp_path / "out", frames)
    ids = ["000001"] * 2 + ["000002"] * 3
    rec.record("diag/cues", torch.arange(25.).reshape(5, 5), ids, tier="A")
    rec.record("diag/offset", torch.randn(2, 2, 5, 4), ids, tier="A")  # frame axis is dim 2
    rec.record("diag/cues", torch.ones(5, 5), ids, tier="C")
    rec.record("diag/cues", torch.ones(5, 5), ids, tier="B")
    rec.record_summary("block/vfe", "000001", dict(voxels=10))
    rec.flush()
    a = torch.load(tmp_path / "out/A/000002/diag__cues.pt")
    assert a.shape == (3, 5) and not (tmp_path / "out/A/000001").exists()
    assert torch.load(tmp_path / "out/A/000002/diag__offset.pt").shape == (2, 2, 3, 4)
    c = torch.load(tmp_path / "out/C/diag__cues.pt")
    assert c["000001"].shape == (2, 5) and c["000002"].shape == (3, 5)
    lines = (tmp_path / "out/B/summaries.jsonl").read_text().splitlines()
    assert len(lines) == 3
    with pytest.raises(ValueError):
        rec2 = DiagnosticsRecorder(tmp_path / "o2")
        rec2.record("x", torch.zeros(3, 4), ["a", "b"], tier="C")


def test_disabled_recorder_is_noop(tmp_path):
    rec = DiagnosticsRecorder(tmp_path / "out", enabled=False)
    rec.record("x", torch.zeros(2, 2), ["a", "b"], tier="C")
    rec.flush()
    assert not (tmp_path / "out").exists()


def brute_force(mapping, centers, coords, xyz, rng, radius):
    out = []
    B, Z, Y, X = mapping.shape
    for (b, x, y, z), p in zip(coords.tolist(), xyz):
        n = 0
        for dz in range(-rng[0], rng[0] + 1):
            for dy in range(-rng[1], rng[1] + 1):
                for dx in range(-rng[2], rng[2] + 1):
                    zz, yy, xx = z + dz, y + dy, x + dx
                    if 0 <= zz < Z and 0 <= yy < Y and 0 <= xx < X:
                        row = int(mapping[b, zz, yy, xx])
                        if row >= 0 and float((centers[row] - p).square().sum()) <= radius ** 2:
                            n += 1
        out.append(n)
    return out


def test_candidate_counts_match_brute_force_including_outside_queries():
    torch.manual_seed(0)
    mapping = torch.full((2, 3, 6, 6), -1, dtype=torch.int32)
    occupied = torch.rand(2, 3, 6, 6) < .4
    mapping[occupied] = torch.arange(int(occupied.sum()), dtype=torch.int32)
    coords_all = occupied.nonzero()
    centers = torch.stack([coords_all[:, 3], coords_all[:, 2], coords_all[:, 1]], -1).float() + .5
    coords = torch.tensor([[0, 2, 2, 1], [1, 0, 5, 0], [0, -1, 3, 1], [1, 8, 8, 2]], dtype=torch.int32)  # incl. outside
    xyz = coords[:, 1:].float() + .5
    for rng, radius in (([1, 2, 2], 1.6), ([0, 1, 1], 1.0), ([1, 3, 3], 2.5)):
        got = candidate_counts(mapping, centers, coords, xyz, rng, radius)
        assert got.tolist() == brute_force(mapping, centers, coords, xyz, rng, radius)
    probe = CapProbe()
    probe("x_conv2", mapping, centers, coords, xyz, dict(QUERY_RANGES=[[1, 3, 3]], POOL_RADIUS=[2.5], NSAMPLE=[2]))
    report = probe.report()["x_conv2"]
    assert report["queries"] == 4 and 0 <= report["capped_fraction_of_nonempty"] <= 1


def axis_aligned_iou(a, b):
    """Test-only 3D IoU for boxes with zero heading (x,y,z,dx,dy,dz,h)."""
    out = torch.zeros(len(a), len(b))
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            lo = torch.maximum(p[:3] - p[3:6] / 2, q[:3] - q[3:6] / 2)
            hi = torch.minimum(p[:3] + p[3:6] / 2, q[:3] + q[3:6] / 2)
            inter = (hi - lo).clamp(min=0).prod()
            out[i, j] = inter / (p[3:6].prod() + q[3:6].prod() - inter)
    return out


def test_recall_iou_by_distance_and_offset_relations():
    gt = torch.tensor([[10., 0, 0, 4, 2, 2, 0, 1], [50., 0, 0, 4, 2, 2, 0, 1]])
    rois = torch.tensor([[10.5, 0, 0, 4, 2, 2, 0], [53., 0, 0, 4, 2, 2, 0]])
    refined = torch.tensor([[10., 0, 0, 4, 2, 2, 0], [50.2, 0, 0, 4, 2, 2, 0]])
    data = {"diag/gt_boxes": {"f": gt}, "diag/rois": {"f": rois}, "diag/refined_boxes": {"f": refined},
            "diag/cues": {"f": torch.tensor([[.14, .5, 1, 1, 1], [.7, .1, 1, 1, 1]])},
            "diag/delta_offset_norm": {"f": torch.tensor([[.1, .1, .1, .1], [.3, .3, .3, .3]])},
            "diag/empty_grid_frac": {"f": torch.tensor([[.1, .0, .0], [.6, .3, .1]])}}
    rows = analyze.recall_and_iou(data, axis_aligned_iou)
    near = next(r for r in rows if r["distance_bin"][0] == 0.)
    far = next(r for r in rows if r["distance_bin"][0] == 40.)
    assert near["refined_recall@0.7"] == 1. and far["proposal_recall@0.5"] == 0. and far["refined_recall@0.7"] == 1.
    assert far["mean_best_iou_refined"] > far["mean_best_iou_proposals"]
    rel = analyze.cue_offset_relations(data)["diag/delta_offset_norm"]
    assert rel["rois"] == 2 and rel["near_zero_fraction"] == 0.
    empty = analyze.empty_grid_by_distance(data)
    assert len(empty) == 2
    assert analyze.spearman([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.)


def test_frame_selection_mix_is_deterministic_and_unique():
    rng = np.random.default_rng(0)
    stats = [dict(frame_id=f"{i:06d}", objects=int(rng.integers(1, 20)), max_range=float(rng.uniform(5, 70)),
                  far_objects=int(rng.integers(0, 4))) for i in range(400)]
    for s in stats:
        if s["max_range"] < 40:
            s["far_objects"] = 0
    first, second = select_frames.select(stats), select_frames.select(stats)
    assert first == second and len(first) == 50
    assert len({c["frame_id"] for c in first}) == 50
    assert sum(c["category"] == "near" for c in first) == 17
    assert all(c["max_range"] < 20 for c in first if c["category"] == "near")
    assert all(c["far_objects"] > 0 for c in first if c["category"] == "far")


def test_block_summaries_and_injection_hook():
    sparse = SimpleNamespace(indices=torch.tensor([[0, 0, 0, 0], [1, 0, 0, 1], [1, 0, 1, 1]]), features=torch.randn(3, 4))
    batch = dict(batch_size=2, frame_id=np.array(["a", "b"]), multi_scale_3d_features={"x_conv2": sparse})
    out = hooks.block_summaries("backbone_3d", batch)
    assert out["a"]["x_conv2_voxels"] == 1 and out["b"]["x_conv2_voxels"] == 2

    class Tiny(torch.nn.Module):
        module_topology = ["vfe"]

        def __init__(self):
            super().__init__()
            self.vfe = torch.nn.Identity()

        def forward(self, batch_dict):
            assert "diagnostics" in batch_dict
            return self.vfe(batch_dict)

    rec = SimpleNamespace(entries=[])
    rec.record_summary = lambda name, fid, values: rec.entries.append((name, fid))
    model = Tiny()
    hooks.attach(model, rec)
    model(dict(batch_size=1, frame_id=["x"], voxel_coords=torch.zeros(3, 4)))
    assert rec.entries == [("block/vfe", "x")]


def test_environment_paths_survive_upstream_working_directory_change(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    (root / 'configs').mkdir(parents=True)
    (root / 'configs/frames.txt').write_text('000001\n')
    run = tmp_path / 'run'; run.mkdir()
    monkeypatch.chdir(run)
    monkeypatch.setattr(hooks, 'ROOT', root)
    monkeypatch.setenv(hooks.ENV_DIR, 'runs/diag/R3')
    monkeypatch.setenv(hooks.ENV_FRAMES, 'configs/frames.txt')
    monkeypatch.setattr(hooks.atexit, 'register', lambda callback: None)
    recorder = hooks.install_from_environment(SimpleNamespace(build_network=lambda: torch.nn.Identity()))
    assert recorder.out_dir == root / 'runs/diag/R3' and recorder.frames_a == {'000001'}
    recorder.flush()
    original = (recorder.out_dir / 'index.json').read_bytes()
    with pytest.raises(FileExistsError):
        DiagnosticsRecorder(recorder.out_dir)
    assert (recorder.out_dir / 'index.json').read_bytes() == original
