"""Verify KITTI downloads and prepare train/val artifacts without altering raw data."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import re
import shutil

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[2]
LION = ROOT / "external/LION"
SPLITS = LION / "data/kitti/ImageSets"
PIN = "f7cbdf97e805de3d6beff5f1995e45926680ad4f"
CLASSES = ["Car", "Pedestrian", "Cyclist"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_splits(directory=SPLITS, counts=(3712, 3769)):
    """Use pinned split order, not a new random split. Smaller counts are test-only."""
    splits = {}
    for name, count in zip(("train", "val"), counts):
        ids = (Path(directory) / (name + ".txt")).read_text().splitlines()
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(f"{name}: expected {count} unique frame IDs")
        if any(re.fullmatch(r"[0-9]{6}", frame) is None for frame in ids):
            raise ValueError(f"{name}: invalid frame ID")
        splits[name] = ids
    train, val = map(set, splits.values())
    if train & val or train | val != {f"{i:06d}" for i in range(sum(counts))}:
        raise ValueError("Train/val must be disjoint and cover all labelled frame IDs")
    return splits


def _check_file(path, kind):
    if kind == "velodyne":
        if path.stat().st_size == 0 or path.stat().st_size % 16:
            raise ValueError("expected non-empty float32 [x,y,z,intensity] records")
        if not np.isfinite(np.fromfile(path, dtype="<f4")).all():
            raise ValueError("non-finite LiDAR values")
    elif kind == "image_2":
        with Image.open(path) as image:
            if image.format != "PNG" or min(image.size) <= 0:
                raise ValueError("expected a PNG with valid dimensions")
            image.verify()
    elif kind == "calib":
        lines = path.read_text().splitlines()
        expected = [("P0", 12), ("P1", 12), ("P2", 12), ("P3", 12),
                    ("R0_rect", 9), ("Tr_velo_to_cam", 12)]
        matrices = {}
        for line, (name, count) in zip(lines, expected):
            key, values = line.split(":", 1)
            numbers = np.array(values.strip().split(" "), dtype=float)
            if key != name or len(numbers) != count or not np.isfinite(numbers).all():
                raise ValueError("calibration layout does not match the pinned loader")
            matrices[name] = numbers
        if len(lines) < len(expected):
            raise ValueError("incomplete calibration")
        if min(matrices["P2"][[0, 5]]) <= 0:
            raise ValueError("invalid P2 focal lengths")
        rotations = (matrices["R0_rect"].reshape(3, 3),
                     matrices["Tr_velo_to_cam"].reshape(3, 4)[:, :3])
        if any(abs(np.linalg.det(rotation)) < 1e-8 for rotation in rotations):
            raise ValueError("singular calibration transform")
    elif kind == "label_2":
        lines = path.read_text().splitlines()
        if not lines:
            raise ValueError("empty label file is unsupported by the pinned info generator")
        for line in lines:
            fields = line.strip().split(" ")
            if len(fields) not in (15, 16) or not np.isfinite(np.array(fields[1:], dtype=float)).all():
                raise ValueError("invalid KITTI object label")
            if fields[0] != "DontCare" and min(map(float, fields[8:11])) <= 0:
                raise ValueError("non-positive object dimensions")
    elif kind == "planes":
        lines = path.read_text().splitlines()
        plane = np.array(lines[3].split(), dtype=float) if len(lines) >= 4 else np.array([])
        if len(plane) != 4 or not np.isfinite(plane).all() or np.linalg.norm(plane[:3]) == 0:
            raise ValueError("invalid road-plane coefficients")


def verify(root, splits, use_road_plane=True):
    """Read files one frame at a time. Return bounded errors, never claim missing data passed."""
    root = Path(root).resolve()
    expected = set(splits["train"]) | set(splits["val"])
    report = {"status": "failed", "data_root": str(root),
              "frame_counts": {name: len(ids) for name, ids in splits.items()},
              "full_kitti": (len(splits["train"]), len(splits["val"])) == (3712, 3769),
              "use_road_plane": use_road_plane, "files": {}, "error_count": 0, "errors": []}

    def error(message):
        report["error_count"] += 1
        if len(report["errors"]) < 20:
            report["errors"].append(message)

    extensions = {"velodyne": ".bin", "image_2": ".png", "calib": ".txt", "label_2": ".txt"}
    if use_road_plane:
        extensions["planes"] = ".txt"
    for kind, extension in extensions.items():
        directory = root / "training" / kind
        paths = {path.stem: path for path in directory.glob("*" + extension) if path.is_file()}
        report["files"][kind] = len(paths)
        missing, extra = expected - paths.keys(), paths.keys() - expected
        if missing:
            error(f"{kind}: missing {len(missing)} files; examples {sorted(missing)[:5]}")
        if extra:
            error(f"{kind}: unexpected frame IDs {sorted(extra)[:5]}")
        for frame in sorted(expected & paths.keys()):
            try:
                _check_file(paths[frame], kind)
            except (ValueError, OSError, IndexError, SyntaxError, EOFError) as exc:
                error(f"{kind}/{frame}{extension}: {exc}")
    # User-supplied splits, if present, must match the pinned ordering exactly.
    if (root / "ImageSets").exists():
        for name, ids in splits.items():
            path = root / "ImageSets" / (name + ".txt")
            if not path.is_file() or path.read_text().splitlines() != ids:
                error(f"ImageSets/{name}.txt differs from the pinned split")
    if report["error_count"] == 0:
        report["status"] = "passed"
    return report


def install_dataset_compat(module):
    """Supply the missing pathlib import in the pinned GT-database method's namespace."""
    if not hasattr(module, "Path"):
        module.Path = Path


def _dataset(output):
    """Load only real installed OpenPCDet ops; no CPU substitutes in this path."""
    import pcdet
    from easydict import EasyDict
    from pcdet.datasets.kitti import kitti_dataset
    install_dataset_compat(kitti_dataset)
    KittiDataset = kitti_dataset.KittiDataset

    if pcdet.__version__.split("+py", 1)[0] != "0.6.0+" + PIN[:7]:
        raise ValueError("Installed pcdet does not match the pinned LION revision")
    config = yaml.safe_load((LION / "tools/cfgs/dataset_configs/kitti_dataset.yaml").read_text())
    config["INFO_PATH"] = {"train": [], "test": []}
    return KittiDataset(EasyDict(config), CLASSES, root_path=output, training=False)


def prepare(root, output, split_dir=SPLITS, workers=4):
    """A fresh dataset view holds links to raw training files and all generated outputs."""
    if workers < 1:
        raise ValueError("workers must be positive")
    output = Path(output).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing preparation: {output}")
    root, output = Path(root).expanduser().resolve(), output.resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError("Prepared output must be separate from the raw dataset")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing preparation: {output}")
    splits = load_splits(split_dir)
    report = verify(root, splits)
    if report["status"] != "passed":
        raise ValueError(json.dumps(report))
    # Check dependency availability before creating any output directory.
    import importlib.util
    if importlib.util.find_spec("pcdet") is None:
        raise RuntimeError("Install the pinned LION/OpenPCDet environment before preparing real infos")
    output.mkdir(parents=True, exist_ok=False)
    (output / "training").symlink_to(root / "training", target_is_directory=True)
    (output / "ImageSets").mkdir()
    for name in splits:
        shutil.copyfile(Path(split_dir) / (name + ".txt"), output / "ImageSets" / (name + ".txt"))
    dataset = _dataset(output)
    infos = {}
    for name in ("train", "val"):
        dataset.set_split(name)
        infos[name] = dataset.get_infos(num_workers=workers, has_label=True, count_inside_pts=True)
        actual = [info["point_cloud"]["lidar_idx"] for info in infos[name]]
        if actual != splits[name]:
            raise ValueError(f"Generated {name} infos do not match the requested split order")
        with (output / f"kitti_infos_{name}.pkl").open("xb") as stream:
            pickle.dump(infos[name], stream, protocol=pickle.HIGHEST_PROTOCOL)
    dataset.set_split("train")
    dataset.create_groundtruth_database(output / "kitti_infos_train.pkl", split="train")
    paths = [output / f"kitti_infos_{name}.pkl" for name in splits]
    paths += [output / "kitti_dbinfos_train.pkl"]
    manifest = {"schema_version": 1, "status": "complete", "lion_commit": PIN,
                "raw_root": str(root), "data_path": str(output), "classes": CLASSES,
                "frame_counts": report["frame_counts"], "full_kitti": report["full_kitti"],
                "use_road_plane": True,
                "split_sha256": {name: sha256(output / "ImageSets" / (name + ".txt")) for name in splits},
                "artifact_sha256": {path.name: sha256(path) for path in paths}}
    (output / "preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "prepare"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/kitti.yaml")
    parser.add_argument("--root", type=Path, help="Override GPU-side raw dataset location")
    parser.add_argument("--output", type=Path, help="Fresh preparation directory; never overwritten")
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text())
        if config["USE_ROAD_PLANE"] is not True:
            raise ValueError("Planes ON is the student decision; no silent fallback to OFF")
        root = args.root or Path(config["DATA_ROOT"])
        output = args.output or Path(config["PREPARED_ROOT"])
        root = root if root.is_absolute() else ROOT / root
        output = output if output.is_absolute() else ROOT / output
        if args.command == "verify":
            result = verify(root, load_splits())
            result["split_sha256"] = {name: sha256(SPLITS / (name + ".txt")) for name in ("train", "val")}
        else:
            result = prepare(root, output, workers=config["WORKERS"])
        print(json.dumps(result, indent=2))
        return 0 if result["status"] in ("passed", "complete") else 1
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
