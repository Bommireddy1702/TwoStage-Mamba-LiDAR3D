"""D17 train-only observation terciles; count exact unaugmented network inputs."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from lion_m1plus.data.kitti import ROOT, CLASSES, PIN, load_splits, sha256
from lion_m1plus.models.cues import _count_points_cuda
from lion_m1plus.runs.baseline import resolve_config, verify_prepared, verify_source

POLICY = "D17:FOV+point-cloud-range:test-input:no-augmentation:per-class"


def data_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@torch.no_grad()
def count_observations(xyz, boxes):
    if (not xyz.is_cuda or boxes.device != xyz.device or xyz.dtype != torch.float32 or boxes.dtype != torch.float32
            or xyz.ndim != 2 or xyz.shape[1] != 3 or boxes.ndim != 2 or boxes.shape[1] != 7
            or not torch.isfinite(xyz).all() or not torch.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any()):
        raise ValueError("D17 counts require finite FP32 CUDA points/positive exact boxes")
    if len(xyz) == 0 or len(boxes) == 0:
        return torch.zeros(len(boxes), dtype=torch.int64, device=boxes.device)
    return _count_points_cuda(xyz, boxes, 8, 65536)


def fit_terciles(samples):
    """Integer empirical inverse-CDF cutoffs; ties can leave an empty middle bin."""
    result = {}
    if set(samples) != set(CLASSES):
        raise ValueError("Train counts must cover all three classes")
    for name in CLASSES:
        values = np.asarray(samples[name])
        if values.ndim != 1 or len(values) < 3 or not np.issubdtype(values.dtype, np.integer) or (values < 0).any():
            raise ValueError("Need at least three nonnegative integer train counts per class")
        ordered = np.sort(values)
        c1, c2 = [int(ordered[int(np.ceil(len(ordered) * fraction)) - 1]) for fraction in (1 / 3, 2 / 3)]
        result[name] = dict(c1=c1, c2=c2, samples=len(values),
            bin_counts=[int((values <= c1).sum()), int(((values > c1) & (values <= c2)).sum()), int((values > c2).sum())])
    return result


def count_bin(counts, cutoffs):
    values = np.asarray(counts)
    if not np.issubdtype(values.dtype, np.integer) or (values < 0).any():
        raise ValueError("Observation counts must be nonnegative integers")
    return (values > cutoffs["c1"]).astype(np.int64) + (values > cutoffs["c2"]).astype(np.int64)


def load_thresholds(path, config, preparation_hash):
    frozen = json.loads(Path(path).read_text())
    if (frozen.get("schema_version") != 1 or frozen.get("policy") != POLICY or frozen.get("split") != "train"
            or frozen.get("frame_count") != 3712 or frozen.get("lion_commit") != PIN
            or frozen.get("train_split_sha256") != sha256(ROOT / "external/LION/data/kitti/ImageSets/train.txt")
            or frozen.get("data_config_sha256") != data_digest(config)
            or frozen.get("preparation_sha256") != preparation_hash or set(frozen["classes"]) != set(CLASSES)):
        raise ValueError("Frozen count thresholds do not match D17/train/prepared input policy")
    for entry in frozen["classes"].values():
        if (type(entry["c1"]) is not int or type(entry["c2"]) is not int or not 0 <= entry["c1"] <= entry["c2"]
                or entry["samples"] < 3 or sum(entry["bin_counts"]) != entry["samples"]):
            raise ValueError("Invalid frozen count cutoffs/sample counts")
    return frozen


def freeze_train(prepared, output, lion=ROOT / "external/LION"):
    if output.exists():
        raise ValueError("Count cutoffs are immutable; refusing to replace an existing artifact")
    if not torch.cuda.is_available():
        raise RuntimeError("Freezing D17 counts requires real CUDA; no CPU/MPS fallback")
    verify_source(lion)
    preparation = verify_prepared(prepared, lion / "data/kitti/ImageSets")
    config, _ = resolve_config(lion, prepared)
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    cfg = EasyDict(deepcopy(config["DATA_CONFIG"]))
    cfg.DATA_SPLIT["test"] = "train"
    cfg.INFO_PATH["test"] = ["kitti_infos_train.pkl"]
    dataset = KittiDataset(cfg, CLASSES, training=False, root_path=prepared)
    expected = load_splits()["train"]
    if dataset.sample_id_list != expected or len(dataset) != 3712:
        raise ValueError("Threshold fitting must use the complete canonical train split only")
    samples, digest = {name: [] for name in CLASSES}, hashlib.sha256()
    for index, fid in enumerate(expected):
        frame = dataset[index]  # real FOV/range processors, training=False: no augmentation
        if str(frame["frame_id"]) != fid:
            raise ValueError("Train dataset order changed during count fitting")
        points = np.asarray(frame["points"], dtype=np.float32)
        boxes = np.asarray(frame["gt_boxes"], dtype=np.float32)
        values = count_observations(torch.from_numpy(points[:, :3].copy()).cuda(),
                                    torch.from_numpy(boxes[:, :7].copy()).cuda()).cpu().numpy()
        digest.update(fid.encode() + points.tobytes() + boxes.tobytes() + values.tobytes())
        for name, label in zip(CLASSES, (1, 2, 3)):
            samples[name].extend(values[boxes[:, 7] == label].tolist())
    artifact = dict(schema_version=1, policy=POLICY, split="train", frame_count=3712, lion_commit=PIN,
        train_split_sha256=sha256(lion / "data/kitti/ImageSets/train.txt"), preparation_sha256=preparation,
        data_config_sha256=data_digest(config["DATA_CONFIG"]), processed_train_sha256=digest.hexdigest(),
        quantile_method="empirical_inverse_cdf_ceil", classes=fit_terciles(samples))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(artifact, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, default=ROOT / "datasets/kitti_prepared")
    parser.add_argument("--lion-root", type=Path, default=ROOT / "external/LION")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text())
    output = (args.output or ROOT / settings["COUNT_THRESHOLDS"]).expanduser().resolve()
    artifact = freeze_train(args.prepared_root.expanduser().resolve(), output, args.lion_root.expanduser().resolve())
    print(json.dumps(dict(path=str(output), sha256=sha256(output), classes=artifact["classes"]), indent=2))


if __name__ == "__main__":
    main()
