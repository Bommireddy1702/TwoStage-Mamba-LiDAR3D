"""Fixed train-only checkpoint inspections; no AP, validation tuning or optimizer updates."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from lion_m1plus.data.kitti import ROOT, load_splits, sha256
from lion_m1plus.runs.checkpoints import matching_state


def milestones(total_epochs, fractions):
    import math
    return {0, 1, total_epochs, *(max(1, math.ceil(total_epochs * fraction)) for fraction in fractions)}


def select_frames(train_ids, count, seed):
    if not 1 <= count <= len(train_ids):
        raise ValueError("Inspection sample count exceeds the training split")
    return sorted(train_ids, key=lambda fid: hashlib.sha256(f"inspection:{seed}:{fid}".encode()).hexdigest())[:count]


@contextmanager
def preserve_training_state(model):
    flags = {module: module.training for module in model.modules()}
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            with torch.no_grad():
                yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for module, training in flags.items():
            module.training = training


def plot_bev(points, gt, predictions, path, max_points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(8, 7))
    stride = max(1, int(np.ceil(len(points) / max_points)))
    axis.scatter(points[::stride, 0], points[::stride, 1], s=.3, c="0.65", rasterized=True)
    for boxes, colour, label in ((gt, "tab:green", "GT"), (predictions, "tab:orange", "prediction")):
        for index, box in enumerate(boxes):
            local = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5], [-.5, -.5]]) * box[3:5]
            c, s = np.cos(box[6]), np.sin(box[6])
            corners = local @ np.array([[c, s], [-s, c]]) + box[:2]
            axis.plot(corners[:, 0], corners[:, 1], color=colour, linewidth=1., label=label if index == 0 else None)
    axis.set(xlabel="LiDAR x (m)", ylabel="LiDAR y (m)", title="Fixed training-frame inspection — not validation AP")
    axis.set_aspect("equal", adjustable="box")
    if len(gt) or len(predictions):
        axis.legend()
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=140)
    finally:
        plt.close(fig)


class TrainInspection:
    def __init__(self, run, config, settings):
        self.run, self.config, self.settings = Path(run), config, settings
        self.frame_ids = select_frames(load_splits()["train"], settings["FRAMES"], settings["SEED"])
        self.dataset = None
        self.manifest = dict(split="train", purpose="seen-training-sample inspection; no generalization/AP claim",
            frame_ids=self.frame_ids, seed=settings["SEED"],
            split_sha256=sha256(ROOT / "external/LION/data/kitti/ImageSets/train.txt"), augmentation=False)
        path = self.run / "inspection_frames.json"
        encoded = json.dumps(self.manifest, indent=2) + "\n"
        if path.exists():
            if path.read_text() != encoded:
                raise ValueError("Inspection frame selection changed within this run")
        else:
            path.write_text(encoded)

    def _dataset(self):
        if self.dataset is None:
            from easydict import EasyDict
            from pcdet.datasets.kitti.kitti_dataset import KittiDataset
            cfg = EasyDict(deepcopy(self.config["DATA_CONFIG"]))
            cfg.DATA_SPLIT["test"] = "train"
            cfg.INFO_PATH["test"] = ["kitti_infos_train.pkl"]
            self.dataset = KittiDataset(cfg, self.config["CLASS_NAMES"], training=False,
                                        root_path=Path(cfg.DATA_PATH))
            if list(self.dataset.sample_id_list) != load_splits()["train"]:
                raise ValueError("Inspection dataset must be the canonical training split")
        return self.dataset

    def capture(self, model, checkpoint, epoch, iteration):
        from pcdet.models import load_data_to_gpu
        from lion_m1plus.envcheck.smoke import check_predictions
        root = self.run / "inspections" / f"epoch_{epoch:03d}_step_{iteration:09d}"
        if root.exists():
            root = root.with_name(root.name + f"_replay_{time.time_ns()}")
        root.mkdir(parents=True, exist_ok=False)
        records = []
        from lion_m1plus.diagnostics.hooks import capture
        with preserve_training_state(model), capture(model, root / "diagnostics", self.frame_ids, tiers=("B", "C")):
            dataset = self._dataset()
            for fid in self.frame_ids:
                sample = dataset[dataset.sample_id_list.index(fid)]
                batch = dataset.collate_batch([sample])
                load_data_to_gpu(batch)
                predictions, _ = model(batch)
                check_predictions(predictions, 1)
                prediction = predictions[0]
                boxes, scores, labels = (prediction[key].detach().cpu().numpy() for key in ("pred_boxes", "pred_scores", "pred_labels"))
                points = batch["points"][:, 1:].detach().cpu().numpy()
                gt = batch["gt_boxes"][0].detach().cpu().numpy()
                gt = gt[(gt[:, 3:6] > 0).all(-1)]
                artifact = root / (fid + ".npz")
                np.savez_compressed(artifact, points=points, gt_boxes=gt, pred_boxes=boxes, scores=scores, labels=labels)
                plot_bev(points, gt[:, :7], boxes, root / (fid + ".png"), self.settings["PLOT_MAX_POINTS"])
                records.append(dict(frame_id=fid, predictions=len(boxes), gt_boxes=len(gt),
                    scores=scores.tolist(), labels=labels.tolist(), boxes_lidar=boxes.tolist(),
                    point_count=len(points), artifact=artifact.name, artifact_sha256=sha256(artifact)))
        report = dict(epoch=epoch, iteration=iteration, checkpoint=str(Path(checkpoint).relative_to(self.run)),
            checkpoint_sha256=sha256(checkpoint), inspection_manifest_sha256=sha256(self.run / "inspection_frames.json"),
            split="train", label="inspection_only_no_AP_no_model_selection", frames=records)
        (root / "predictions.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return str(root.relative_to(self.run))


def main():
    import argparse
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Inspection replay requires the production CUDA environment")
    run, checkpoint = args.run_dir.resolve(), args.checkpoint.resolve()
    manifest = json.loads((run / "run.json").read_text())
    if not checkpoint.is_relative_to(run):
        raise ValueError("Inspection checkpoint must belong to this run")
    arm = manifest["arm"]
    config = yaml.safe_load((run / "cfgs" / (arm + ".yaml")).read_text())
    payload = torch.load(checkpoint, map_location="cpu")
    if payload.get("run_manifest_sha256") != sha256(run / "run.json"):
        raise ValueError("Checkpoint provenance does not match the inspected run")
    from lion_m1plus.models.integration import register_models
    from pcdet.models import build_network
    register_models()
    settings = json.loads((run / "monitoring/config.json").read_text())["INSPECTION"]
    inspection = TrainInspection(run, config, settings)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        dataset = inspection._dataset()
        from easydict import EasyDict
        model = build_network(EasyDict(config["MODEL"]), num_class=3, dataset=dataset).cuda()
    matching_state(model.state_dict(), payload["model_state"])
    model.load_state_dict(payload["model_state"], strict=True)
    meta = payload["monitoring"]
    print(inspection.capture(model, checkpoint, meta["epoch"], payload["it"]))


if __name__ == "__main__":
    main()
