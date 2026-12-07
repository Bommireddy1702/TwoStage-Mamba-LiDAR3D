"""R3 epoch-80 inference on the official KITTI *test* split (7,518 frames, no public labels).

Read-only on runs and datasets: everything is written under a NEW folder, runs/r3_test_split_<stamp>/.
  prep  (CPU) : data root = symlink testing -> datasets/kitti/testing, ImageSets/test.txt (LION copy),
                kitti_infos_test.pkl built with LION's own KittiDataset.get_infos(has_label=False,
                count_inside_pts=False), exactly as create_kitti_infos does for the test split.
  infer (GPU) : R3.yaml unchanged except DATA_PATH -> that root and DATA_SPLIT/INFO_PATH test -> test;
                checkpoint_epoch_80.pth loaded strictly; eval mode, batch 8, same post-processing.
                Writes KITTI-format txt (one per frame, LION generate_prediction_dicts) + result.pkl.
No AP can be computed locally: the test labels are not public (scores come only from the KITTI server).

  python scripts/r3_test_split.py prep  --out runs/r3_test_split_<stamp>
  python scripts/r3_test_split.py infer --out runs/r3_test_split_<stamp>
"""
import argparse
import copy
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LION = ROOT / "external/LION"
RUN = ROOT / "runs/r3_scratch_seed666"
CKPT = RUN / "output/R3/default/ckpt/checkpoint_epoch_80.pth"
RAW_TEST = Path("/home/aditya/varun_btp/datasets/kitti/testing")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def setup():
    sys.path[:0] = [str(LION / "tools"), str(LION), str(ROOT)]
    from pcdet.config import cfg, cfg_from_yaml_file
    cfg_from_yaml_file(str(RUN / "cfgs/R3.yaml"), cfg)
    return cfg


def test_cfg(cfg, data_root):
    d = copy.deepcopy(cfg.DATA_CONFIG)
    d.DATA_PATH = str(data_root)
    d.DATA_SPLIT["test"] = "test"
    d.INFO_PATH["test"] = ["kitti_infos_test.pkl"]
    return d


def prep(out):
    out.mkdir(parents=True, exist_ok=False)
    data = out / "data"
    (data / "ImageSets").mkdir(parents=True)
    (data / "testing").symlink_to(RAW_TEST)
    (data / "ImageSets/test.txt").write_bytes((LION / "data/kitti/ImageSets/test.txt").read_bytes())
    cfg = setup()
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.utils import common_utils
    ds = KittiDataset(dataset_cfg=test_cfg(cfg, data), class_names=cfg.CLASS_NAMES, root_path=data,
                      training=False, logger=common_utils.create_logger())
    ds.set_split("test")
    infos = ds.get_infos(num_workers=4, has_label=False, count_inside_pts=False)
    with open(data / "kitti_infos_test.pkl", "wb") as f:
        pickle.dump(infos, f)
    ids = [i["point_cloud"]["lidar_idx"] for i in infos]
    record = dict(frames=len(ids), first=ids[0], last=ids[-1], raw_testing=str(RAW_TEST),
                  counts={s: len(list((RAW_TEST / s).iterdir())) for s in ("velodyne", "image_2", "calib")},
                  test_txt_sha256=sha(data / "ImageSets/test.txt"), infos_sha256=sha(data / "kitti_infos_test.pkl"))
    (out / "prep.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def infer(out, rule="A", dest=None):
    import torch
    data = out / "data"
    cfg = setup()
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from lion_m1plus.models.integration import register_models
    register_models()
    os.chdir(RUN)
    logger = common_utils.create_logger()
    dataset, loader, _ = build_dataloader(dataset_cfg=test_cfg(cfg, data), class_names=cfg.CLASS_NAMES, batch_size=8,
                                          dist=False, workers=4, logger=logger, training=False)
    state = torch.load(CKPT, map_location="cpu")
    assert state["epoch"] == 80
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_state_dict(state["model_state"], strict=True)
    model.cuda().eval()
    if rule == "C":
        # Score-fusion rule C fixed in advance: sqrt(s1 * s2); boxes, labels, threshold and NMS unchanged.
        original = model.post_processing

        def fused(bd):
            alt = dict(bd)
            valid = bd["roi_valid_mask"][..., None]
            p = torch.sqrt(torch.sigmoid(bd["roi_scores"].unsqueeze(-1)) * torch.sigmoid(bd["batch_cls_preds"]))
            alt["batch_cls_preds"] = torch.logit(p.clamp(1e-7, 1 - 1e-7)).masked_fill(~valid, -1e4)
            return original(alt)
        model.post_processing = fused
    if rule == "PED1":
        # Class-wise routing fixed in advance: RoIs predicted Pedestrian -> stage-1 box + stage-1 score;
        # Car/Cyclist -> stage-2 box + s2. Labels, threshold and NMS unchanged.
        original = model.post_processing

        def routed(bd):
            alt = dict(bd)
            ped = (bd["roi_labels"] == 2)[..., None]
            valid = bd["roi_valid_mask"][..., None]
            alt["batch_box_preds"] = torch.where(ped, bd["rois"], bd["batch_box_preds"]).masked_fill(~valid, 0)
            alt["batch_cls_preds"] = torch.where(ped, bd["roi_scores"].unsqueeze(-1), bd["batch_cls_preds"]).masked_fill(~valid, -1e4)
            return original(alt)
        model.post_processing = routed
    if rule == "HELDOUT":
        # Held-out class-wise routing: per-class rule chosen on val half_A only (followup/chosen_rules.json, R3).
        chosen = json.loads((ROOT / "results/final_R0_vs_R3_20261118T0339/followup/chosen_rules.json").read_text())["models"]["R3"]["chosen"]
        spec = {cfg.CLASS_NAMES.index(c) + 1: r for c, r in chosen.items()}
        original = model.post_processing

        def heldout(bd):
            s1, s2 = bd["roi_scores"].unsqueeze(-1), bd["batch_cls_preds"]
            by_rule = dict(A=s2, B=s1, C=torch.logit(torch.sqrt(torch.sigmoid(s1) * torch.sigmoid(s2)).clamp(1e-7, 1 - 1e-7)))
            logits = s2.clone()
            for cid, r in spec.items():
                logits = torch.where((bd["roi_labels"] == cid)[..., None], by_rule[r], logits)
            alt = dict(bd)
            alt["batch_cls_preds"] = logits.masked_fill(~bd["roi_valid_mask"][..., None], -1e4)
            return original(alt)
        model.post_processing = heldout
    out = dest or out
    txt = out / "kitti_submission/data"
    txt.mkdir(parents=True, exist_ok=False)
    annos, t0 = [], time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            load_data_to_gpu(batch)
            preds, _ = model(batch)
            annos += dataset.generate_prediction_dicts(batch, preds, cfg.CLASS_NAMES, output_path=txt)
            if i % 100 == 0:
                print(f"batch {i}/{len(loader)}  {time.time() - t0:.0f}s", flush=True)
    with open(out / "result.pkl", "wb") as f:
        pickle.dump(annos, f)
    files = sorted(txt.glob("*.txt"))
    names = [n for a in annos for n in a["name"]]
    record = dict(arm="R3", split="test", score_rule=rule, frames=len(annos), txt_files=len(files), checkpoint=str(CKPT),
                  checkpoint_sha256=sha(CKPT), config=str(RUN / "cfgs/R3.yaml"), batch_size=8,
                  seconds=round(time.time() - t0, 1), detections={c: names.count(c) for c in cfg.CLASS_NAMES},
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  note="No labels for the KITTI test split; AP only via the official KITTI server.")
    (out / "inference.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prep", "infer"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rule", choices=("A", "C", "PED1", "HELDOUT"), default="A")
    p.add_argument("--dest", type=Path, help="separate output folder (rule C)")
    a = p.parse_args()
    if a.action == "prep":
        prep(a.out.resolve())
    else:
        infer(a.out.resolve(), a.rule, a.dest.resolve() if a.dest else None)
