"""Tiny generated fixtures; no real KITTI download, OpenPCDet import or CUDA."""
import importlib.util
import json
import pickle
import struct
import zlib

import numpy as np
import pytest

from lion_m1plus.data import kitti


def png():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\x00" + b"\x00" * 6) * 2)) + chunk(b"IEND", b""))


@pytest.fixture
def mini(tmp_path):
    raw, refs = tmp_path / "raw", tmp_path / "splits"
    refs.mkdir()
    (refs / "train.txt").write_text("000000\n")
    (refs / "val.txt").write_text("000001\n")
    for folder in ("velodyne", "image_2", "calib", "label_2", "planes"):
        (raw / "training" / folder).mkdir(parents=True)
    calib = "\n".join(name + ": " + " ".join(map(str, values)) for name, values in (
        ("P0", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        ("P1", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        ("P2", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        ("P3", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
        ("R0_rect", [1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ("Tr_velo_to_cam", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])))
    for frame in ("000000", "000001"):
        np.array([[1, 2, 3, 0.5]], dtype="<f4").tofile(raw / "training/velodyne" / (frame + ".bin"))
        (raw / "training/image_2" / (frame + ".png")).write_bytes(png())
        (raw / "training/calib" / (frame + ".txt")).write_text(calib)
        (raw / "training/label_2" / (frame + ".txt")).write_text("Car 0 0 0 0 0 40 40 1.5 1.6 3.9 1 2 10 0\n")
        (raw / "training/planes" / (frame + ".txt")).write_text("# Plane\nWidth 4\nHeight 1\n0 -1 0 1.6\n")
    return raw, refs, kitti.load_splits(refs, counts=(1, 1))


def test_mini_verification_preserves_raw_files(mini):
    raw, _, splits = mini
    before = {p.relative_to(raw): kitti.sha256(p) for p in raw.rglob("*") if p.is_file()}
    report = kitti.verify(raw, splits)
    assert report["status"] == "passed" and report["full_kitti"] is False
    assert report["files"] == dict.fromkeys(("velodyne", "image_2", "calib", "label_2", "planes"), 2)
    assert before == {p.relative_to(raw): kitti.sha256(p) for p in raw.rglob("*") if p.is_file()}


@pytest.mark.parametrize("folder,extension,contents", [
    ("velodyne", "bin", b"bad"), ("image_2", "png", b"not png"),
    ("image_2", "png", png()[:24]),
    ("calib", "txt", b"P0: 1"), ("label_2", "txt", b"Car 1 2"),
    ("planes", "txt", b"a\nb\nc\n0 0 0 1"),
])
def test_invalid_file_is_rejected(mini, folder, extension, contents):
    raw, _, splits = mini
    (raw / "training" / folder / ("000000." + extension)).write_bytes(contents)
    report = kitti.verify(raw, splits)
    assert report["status"] == "failed" and report["error_count"] == 1
    assert folder in report["errors"][0]


def test_missing_data_and_mismatched_user_split_fail(mini):
    raw, _, splits = mini
    (raw / "training/planes/000001.txt").unlink()
    (raw / "ImageSets").mkdir()
    (raw / "ImageSets/train.txt").write_text("000001\n")
    report = kitti.verify(raw, splits)
    assert report["status"] == "failed" and report["error_count"] == 3


def test_nonfinite_lidar_is_rejected(mini):
    raw, _, splits = mini
    np.array([[float("nan"), 0, 0, 1]], dtype="<f4").tofile(raw / "training/velodyne/000000.bin")
    assert kitti.verify(raw, splits)["status"] == "failed"


@pytest.mark.parametrize("train,val", [("000000\n", "000000\n"),
                                      ("000002\n", "000001\n"),
                                      ("../../x\n", "000001\n")])
def test_invalid_split_is_rejected(mini, train, val):
    _, refs, _ = mini
    (refs / "train.txt").write_text(train)
    (refs / "val.txt").write_text(val)
    with pytest.raises(ValueError):
        kitti.load_splits(refs, counts=(1, 1))


def test_preparation_writes_only_to_fresh_output(mini, tmp_path, monkeypatch):
    raw, refs, splits = mini
    original = kitti.load_splits
    monkeypatch.setattr(kitti, "load_splits", lambda directory: original(directory, counts=(1, 1)))
    original_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pcdet" else original_spec(name))

    # Tests exercise orchestration only; production always imports real KittiDataset.
    class FakeDataset:
        def __init__(self, root):
            self.root = root
        def set_split(self, split):
            self.split = split
        def get_infos(self, **kwargs):
            assert kwargs == dict(num_workers=1, has_label=True, count_inside_pts=True)
            return [{"point_cloud": {"lidar_idx": frame}} for frame in splits[self.split]]
        def create_groundtruth_database(self, info_path, split):
            assert split == "train" and self.split == "train"
            (self.root / "gt_database").mkdir()
            with (self.root / "kitti_dbinfos_train.pkl").open("wb") as stream:
                pickle.dump({}, stream)

    monkeypatch.setattr(kitti, "_dataset", FakeDataset)
    output = tmp_path / "prepared"
    manifest = kitti.prepare(raw, output, split_dir=refs, workers=1)
    assert manifest["frame_counts"] == {"train": 1, "val": 1}
    assert (output / "training").resolve() == raw / "training"
    assert json.loads((output / "preparation.json").read_text()) == manifest
    assert manifest["split_sha256"]["train"] == kitti.sha256(refs / "train.txt")
    for name, digest in manifest["artifact_sha256"].items():
        assert digest == kitti.sha256(output / name)
    assert not (raw / "kitti_infos_train.pkl").exists()
    assert not (output / "testing").exists()
    with pytest.raises(FileExistsError):
        kitti.prepare(raw, output, split_dir=refs, workers=1)


def test_prepare_rejects_output_inside_raw(mini):
    raw, refs, _ = mini
    with pytest.raises(ValueError, match="separate"):
        kitti.prepare(raw, raw / "generated", split_dir=refs)


def test_missing_root_never_passes_or_creates_files(mini, tmp_path):
    _, _, splits = mini
    root = tmp_path / "not-downloaded"
    assert kitti.verify(root, splits)["status"] == "failed"
    assert not root.exists()


def test_preparation_rejects_broken_output_symlink(mini, tmp_path):
    raw, refs, _ = mini
    output = tmp_path / "already-linked"
    missing_target = tmp_path / "missing-target"
    output.symlink_to(missing_target, target_is_directory=True)
    with pytest.raises(FileExistsError):
        kitti.prepare(raw, output, split_dir=refs)
    assert output.is_symlink() and not missing_target.exists()


def test_singular_calibration_is_rejected(mini):
    raw, _, splits = mini
    path = raw / "training/calib/000000.txt"
    path.write_text(path.read_text().replace("R0_rect: 1 0 0 0 1 0 0 0 1", "R0_rect: 0 0 0 0 0 0 0 0 0"))
    report = kitti.verify(raw, splits)
    assert report["status"] == "failed"
    assert "singular" in report["errors"][0]



def test_pinned_gt_database_missing_path_import_is_repaired(tmp_path):
    import ast
    from types import ModuleType, SimpleNamespace
    source = ast.parse((kitti.LION / "pcdet/datasets/kitti/kitti_dataset.py").read_text())
    cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "KittiDataset")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "create_groundtruth_database")
    module = ModuleType("pinned_gt_database_fixture")
    module.pickle = pickle
    exec(compile(ast.Module(body=[method], type_ignores=[]), "pinned_gt_database_fixture", "exec"), module.__dict__)
    info = tmp_path / "infos.pkl"
    info.write_bytes(pickle.dumps([]))  # empty fixture tests method plumbing only
    dataset = SimpleNamespace(root_path=tmp_path)
    with pytest.raises(NameError, match="Path"):
        module.create_groundtruth_database(dataset, info)
    kitti.install_dataset_compat(module)
    module.create_groundtruth_database(dataset, info)
    assert pickle.loads((tmp_path / "kitti_dbinfos_train.pkl").read_bytes()) == {}
