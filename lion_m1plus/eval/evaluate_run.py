"""Turn one evaluated run (upstream result.pkl) into the registered result JSON.

Official KITTI R40 comes from the untouched pinned evaluator. Custom stratified AP (distance
bins + D17 per-class observation-count terciles) is added when frozen train-only cutoffs exist.
GPU machine only (CUDA IoU + CUDA point counting); nothing here tunes or selects checkpoints.

  python -m lion_m1plus.eval.evaluate_run --run-dir runs/R3_seed666 --arm R3 \
      --checkpoint runs/R3_seed666/output/R3/default/ckpt/checkpoint_epoch_<E>.pth --output results/R3_seed666.json
"""
import argparse
from copy import deepcopy
import json
import pickle
from pathlib import Path
import sys

import numpy as np
import yaml

from lion_m1plus.data.kitti import ROOT, CLASSES, PIN, sha256
from . import results

ARMS = ("R0", "R0-ft", "R1-tok", "R2", "R3", "C-feat")


def gt_lidar_rows(annos):
    """LiDAR boxes aligned to annotation rows; DontCare rows (always last) are zero boxes."""
    rows = len(annos["name"])
    boxes = np.zeros((rows, 7), dtype=np.float32)
    lidar = np.asarray(annos.get("gt_boxes_lidar", np.zeros((0, 7))), dtype=np.float32).reshape(-1, 7)
    boxes[: len(lidar)] = lidar
    return boxes


def counts_for_rows(count_fn, points_xyz, boxes):
    """D17 counts for annotation rows; zero-size (DontCare/padding) rows get 0 without a kernel launch."""
    out = np.zeros(len(boxes), dtype=np.int64)
    valid = (boxes[:, 3:6] > 0).all(axis=1)
    if valid.any():
        out[valid] = count_fn(points_xyz, boxes[valid])
    return out


def resolve(arm, lion, prepared, mode, gpus=1, phase=None):
    from lion_m1plus.runs import baseline, finetune
    if phase == "from_scratch":
        if arm != "R3" or mode != "official" or gpus != 1:
            raise ValueError("Independent from-scratch evaluation requires R3/official/one GPU")
        from lion_m1plus.runs.r3 import resolve_config
        return resolve_config(lion, prepared)[0]
    if arm == "R0":
        return baseline.resolve_config(lion, prepared, gpus, mode)[0]
    return finetune.resolve_config(arm, lion, prepared, gpus, mode)[0]


def build_result(*, arm, mode, run_dir, checkpoint, output, official, stratified_rows, check, total_params,
                 head_params, seed=666, frame_count=3769):
    import torch
    payload = torch.load(checkpoint, map_location="cpu")
    epoch = payload.get("epoch")
    return dict(schema_version=1, run_id=Path(run_dir).name, arm=arm, seed=seed, split="val", frame_count=frame_count,
        evaluation_mode="official_per_model" if mode == "official" else "two_stage_sensitivity",
        manifest=results.reference(Path(run_dir) / "run.json", output),
        checkpoint=dict(results.reference(checkpoint, output), epoch=int(epoch) if isinstance(epoch, int) else None),
        validation_backend="cuda", lion_commit=PIN, prediction_check=check,
        metrics=dict(official=official, stratified=stratified_rows),
        cost=dict(head_params=head_params, total_params=total_params, head_macs=None, peak_allocated_bytes=None,
                  peak_reserved_bytes=None, latency_ms=None, latency_protocol=None))


def evaluate_run(run_dir, arm, checkpoint, output, *, mode="official", result_pkl=None, prepared=None,
                 lion=ROOT / "external/LION", thresholds=None):
    import torch
    from lion_m1plus.runs import baseline
    from lion_m1plus.eval import counts as count_module, stratified
    run_dir, checkpoint, output = Path(run_dir).resolve(), Path(checkpoint).resolve(), Path(output).resolve()
    data = yaml.safe_load((ROOT / "configs/kitti.yaml").read_text())
    prepared = Path(prepared or ROOT / data["PREPARED_ROOT"]).resolve()
    baseline.verify_source(lion)
    preparation_hash = baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
    from . import binding
    manifest = json.loads((run_dir / "run.json").read_text())
    config = resolve(arm, lion, prepared, mode, manifest["gpus"], manifest.get("phase"))
    tag = arm if mode == "official" else arm + "_sensitivity"
    if yaml.safe_load((run_dir / "cfgs" / (tag + ".yaml")).read_text()) != config:
        raise ValueError("Evaluation config differs from the registered recipe")
    if manifest["preparation_sha256"] != preparation_hash:
        raise ValueError("Evaluation preparation differs from the run")
    if manifest.get("phase") == "from_scratch":
        from lion_m1plus.runs.r3 import verify_run
        verify_run(run_dir, lion, prepared, preparation_hash)
    elif arm != "R0":
        from lion_m1plus.runs.finetune import verify_run
        verify_run(run_dir, arm, lion, prepared, preparation_hash)
    thresholds = Path(thresholds or ROOT / yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text())["COUNT_THRESHOLDS"])
    frozen = count_module.load_thresholds(thresholds, config["DATA_CONFIG"], preparation_hash)
    expected = binding.identity(run_dir, arm, mode, checkpoint, thresholds)
    if result_pkl is None:
        candidates = []
        for path in (run_dir / "output" / tag).rglob("prediction_binding.json"):
            record = json.loads(path.read_text())
            if all(record.get(k) == v for k, v in expected.items()):
                candidates.append(path.with_name("result.pkl"))
        if len(candidates) != 1:
            raise ValueError("Supply --result-pkl: require exactly one bound final evaluation")
        result_pkl = candidates[0]
    record = binding.validate(result_pkl, expected)
    det_annos = pickle.loads(Path(result_pkl).read_bytes())
    sys.path[:0] = [str(lion / "tools"), str(lion)]
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    dataset = KittiDataset(EasyDict(deepcopy(config["DATA_CONFIG"])), list(CLASSES), training=False, root_path=prepared)
    frame_ids = [str(f) for f in dataset.sample_id_list]
    if len(frame_ids) != 3769:
        raise ValueError("Evaluation requires the full 3,769-frame val split")
    gt_annos = [deepcopy(info["annos"]) for info in dataset.kitti_infos]
    cap = config["MODEL"]["POST_PROCESSING"]["NMS_CONFIG"]["NMS_POST_MAXSIZE"]
    check = results.prediction_check(det_annos, frame_ids, cap)
    _, ret = kitti_eval.get_official_eval_result(gt_annos, det_annos, list(CLASSES))
    official = results.official_metrics(ret)
    def count_fn(xyz, boxes):
        return count_module.count_observations(xyz, torch.from_numpy(boxes).cuda()).cpu().numpy()

    gt_counts, dt_counts = [], []
    for index in range(len(dataset)):
        frame = dataset[index]  # same FOV + range-masked test input the network receives (D17)
        xyz = torch.from_numpy(np.asarray(frame["points"])[:, :3].astype(np.float32).copy()).cuda()
        gt_counts.append(counts_for_rows(count_fn, xyz, gt_lidar_rows(gt_annos[index])))
        dt_counts.append(counts_for_rows(count_fn, xyz, np.asarray(det_annos[index]["boxes_lidar"], dtype=np.float32).reshape(-1, 7)))
    stratified_rows = stratified.evaluate(kitti_eval, gt_annos, det_annos,
                                          [np.linalg.norm(gt_lidar_rows(a)[:, :2], axis=1) for a in gt_annos],
                                          [np.linalg.norm(np.asarray(a["boxes_lidar"])[:, :2], axis=1) for a in det_annos],
                                          gt_counts, dt_counts, frozen)
    total, head = record["parameters"]["total"], record["parameters"]["head"]
    result = build_result(arm=arm, mode=mode, run_dir=run_dir, checkpoint=checkpoint, output=output, official=official,
                          stratified_rows=stratified_rows, check=check, total_params=total, head_params=head)
    result["training_regime"] = manifest.get("phase", "baseline_from_scratch" if arm == "R0" else "fine_tune")
    result["prediction_binding"] = results.reference(Path(result_pkl).with_name("prediction_binding.json"), output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.write_json(output, result)
    results.validate_result(results.read_json(output), output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("official", "sensitivity"), default="official")
    parser.add_argument("--result-pkl", type=Path)
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--thresholds", type=Path, help="Frozen D17 cutoffs (default from configs/evaluation.yaml)")
    args = parser.parse_args()
    result = evaluate_run(args.run_dir, args.arm, args.checkpoint, args.output, mode=args.mode,
                          result_pkl=args.result_pkl, prepared=args.prepared_root, thresholds=args.thresholds)
    print(json.dumps(dict(output=str(args.output), official=result["metrics"]["official"],
                          stratified_rows=len(result["metrics"]["stratified"] or []), prediction_check=result["prediction_check"]["status"]), indent=2))


if __name__ == "__main__":
    main()
