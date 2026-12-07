"""Routed models R2* / R3*: ONLY Pedestrian changes (evaluation only; read-only on runs; epoch 80).

Setting = the stored epoch-80 val evaluation: batch size 8, same config and dataloader order, SCORE_THRESH 0.3, NMS 0.1.
Per model, per frame:
  ORIGINAL = the stored result.pkl of the registered evaluation (used as-is; a batch-8 re-run in the same pass is
             compared against it bit-for-bit and reported).
  STAGE-1  = item-10 bypass at batch 8: stage-1 RoI boxes + stage-1 scores (sigmoid of the stage-1 max-class logit)
             through the model's own final filter (0.3) and class-agnostic NMS (0.1), over the stage-1 boxes alone.
  R*       = ORIGINAL's Car + Cyclist detections (copied unchanged, no re-NMS) + STAGE-1's Pedestrian detections.
No fusion, no ground truth.

  python routed_star.py val --arm R2|R3
  python routed_star.py report
  python routed_star.py test            (R3* on the KITTI test split; ORIGINAL = runs/r3_test_split_20261119/result.pkl)
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

B = Path("/home/aditya/varun_btp_r3_builder")
D = B / "results/final_R0_vs_R3_20261118T0339"
OUT = D / "routed_star"
STORED = dict(R0=Path("/home/aditya/varun_btp/runs/r0_seed666/output/R0/default/eval/eval_with_train/epoch_80/val/result.pkl"),
              R2=B / "runs/r2_scratch_seed666/output/R2/default/eval/eval_with_train/epoch_80/val/result.pkl",
              R3=B / "runs/r3_scratch_seed666/output/R3/default/eval/eval_with_train/epoch_80/val/result.pkl")
CLASSES = ("Car", "Pedestrian", "Cyclist")
DIFF = ("Easy", "Moderate", "Hard")
KEYS = ("name", "truncated", "occluded", "alpha", "bbox", "dimensions", "location", "rotation_y", "score", "boxes_lidar")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bypass_batch(model, bd):
    valid = bd["roi_valid_mask"]
    alt = dict(bd)
    alt["batch_cls_preds"] = bd["roi_scores"].unsqueeze(-1).masked_fill(~valid[..., None], -1e4)
    alt["batch_box_preds"] = bd["rois"].masked_fill(~valid[..., None], 0)
    return model.post_processing(alt)[0]


def compose(original, stage1):
    """ORIGINAL non-Pedestrian rows (unchanged, in order) + STAGE-1 Pedestrian rows."""
    out = []
    for o, s in zip(original, stage1):
        assert str(o["frame_id"]) == str(s["frame_id"])
        keep_o = np.asarray(o["name"]).astype(str) != "Pedestrian"
        keep_s = np.asarray(s["name"]).astype(str) == "Pedestrian"
        frame = {"frame_id": o["frame_id"]}
        for k in KEYS:
            a, b = np.asarray(o[k])[keep_o], np.asarray(s[k])[keep_s]
            # Empty frames carry float placeholder arrays (e.g. name); never mix them into a concatenation.
            frame[k] = b if not len(a) else a if not len(b) else np.concatenate([a, b], axis=0)
        out.append(frame)
    return out


def identical(a, b):
    """bit-for-bit equality of all prediction arrays of two det lists."""
    bad = 0
    for x, y in zip(a, b):
        if str(x["frame_id"]) != str(y["frame_id"]) or any(
                np.asarray(x[k]).shape != np.asarray(y[k]).shape or np.asarray(x[k]).tobytes() != np.asarray(y[k]).tobytes() for k in KEYS):
            bad += 1
    return bad


def val(arm):
    OUT.mkdir(exist_ok=True)
    probe = load("gpu_probe", D / "code/gpu_probe.py")
    probe.RUNS["R2"] = (B / "runs/r2_scratch_seed666", "R2")
    cfg, dataset, loader, model = probe.setup(arm, batch_size=8)
    names = cfg.CLASS_NAMES
    rerun, stage1 = [], []
    with torch.no_grad():
        for batch in loader:
            batch = probe.to_gpu(batch)
            bd = batch
            for module in model.module_list:
                bd = module(bd)
            stage1 += dataset.generate_prediction_dicts(batch, bypass_batch(model, bd), names, output_path=None)
            rerun += dataset.generate_prediction_dicts(batch, model.post_processing(bd)[0], names, output_path=None)
    original = pickle.loads(STORED[arm].read_bytes())
    star = compose(original, stage1)
    for tag, det in (("stage1_bypass_batch8", stage1), ("original_rerun_batch8", rerun), ("star", star)):
        with open(OUT / f"{arm}_{tag}_result.pkl", "wb") as f:
            pickle.dump(det, f)
    # check (a): Car/Cyclist rows of R* byte-identical to ORIGINAL
    a_bad = 0
    for o, s in zip(original, star):
        mo = np.asarray(o["name"]).astype(str) != "Pedestrian"
        ms = np.asarray(s["name"]).astype(str) != "Pedestrian"
        if any(np.asarray(o[k])[mo].tobytes() != np.asarray(s[k])[ms].tobytes() or np.asarray(o[k])[mo].shape != np.asarray(s[k])[ms].shape for k in KEYS):
            a_bad += 1
    info = dict(arm=arm, stored_result_pkl=str(STORED[arm]), stored_sha256=sha(STORED[arm]), batch_size=8,
                frames=len(original), check_a_frames_with_car_cyclist_difference=a_bad,
                rerun_vs_stored_frames_not_bit_identical=identical(rerun, original),
                counts={t: {c: int(sum((np.asarray(d["name"]).astype(str) == c).sum() for d in det)) for c in CLASSES}
                        for t, det in (("original", original), ("stage1", stage1), ("star", star))})
    (OUT / f"{arm}_build.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def table(kitti_eval, gt, dt, idx):
    _, ap = kitti_eval.get_official_eval_result([gt[i] for i in idx], [dt[i] for i in idx], list(CLASSES))
    t = {}
    for m in ("3d", "bev"):
        for c in CLASSES:
            t[f"{m}_{c}"] = [float(ap[f"{c}_{m}/{d.lower()}_R40"]) for d in DIFF]
        t[f"{m}_mAP_moderate"] = float(np.mean([t[f"{m}_{c}"][1] for c in CLASSES]))
    return t


def report():
    sys.path[:0] = [str(B / "external/LION/tools"), str(B / "external/LION"), str(B)]
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    infos = pickle.loads(Path("/home/aditya/varun_btp/datasets/kitti_prepared/kitti_infos_val.pkl").read_bytes())
    gt = [copy.deepcopy(i["annos"]) for i in infos]
    ids = [i["point_cloud"]["lidar_idx"] for i in infos]
    split = dict(full=list(range(len(ids))), half_A=[i for i, f in enumerate(ids) if int(f) % 2 == 0],
                 half_B=[i for i, f in enumerate(ids) if int(f) % 2 == 1])
    models = {k: pickle.loads(v.read_bytes()) for k, v in STORED.items()}
    models["R2*"] = pickle.loads((OUT / "R2_star_result.pkl").read_bytes())
    models["R3*"] = pickle.loads((OUT / "R3_star_result.pkl").read_bytes())
    for k, v in models.items():
        assert [str(d["frame_id"]) for d in v] == ids, k
    tables = {s: {k: table(kitti_eval, gt, v, idx) for k, v in models.items()} for s, idx in split.items()}
    stored_reference = {"R2_Car_Mod_3d": 82.83, "R3_Car_Mod_3d": 83.03}
    checks = {}
    for arm in ("R2", "R3"):
        build = json.loads((OUT / f"{arm}_build.json").read_text())
        checks[f"a_{arm}*_car_cyclist_detections_byte_identical"] = "PASS" if build["check_a_frames_with_car_cyclist_difference"] == 0 else "FAIL"
        same = all(tables[s][arm + "*"][f"{m}_{c}"] == tables[s][arm][f"{m}_{c}"] for s in split for m in ("3d", "bev") for c in ("Car", "Cyclist"))
        checks[f"b_{arm}*_car_cyclist_AP_identical_to_{arm}"] = "PASS" if same else "FAIL"
        car = round(tables["full"][arm]["3d_Car"][1], 2)
        checks[f"c_{arm}_original_reproduces_stored"] = ("PASS" if car == stored_reference[f"{arm}_Car_Mod_3d"] else "FAIL") + \
            f" (ORIGINAL = stored result.pkl itself; Car Mod 3D R40 = {car:.2f}; batch-8 re-run frames not bit-identical: {build['rerun_vs_stored_frames_not_bit_identical']})"
    res = dict(definition=__doc__, checks=checks, tables=tables,
               sources={k: str(v) for k, v in STORED.items()} | {"R2*": str(OUT / "R2_star_result.pkl"), "R3*": str(OUT / "R3_star_result.pkl")})
    (OUT / "routed_star_report.json").write_text(json.dumps(res, indent=2) + "\n")
    lines = ["# R0 / R2 / R3 / R2* / R3* (AP R40)", "", "Checks: " + "; ".join(f"{k}: {v}" for k, v in checks.items()), ""]
    for s in split:
        for m, label in (("3d", "3D"), ("bev", "BEV")):
            lines += [f"## {label}, {s} ({len(split[s])} frames)", "",
                      "| Class | Level | R0 | R2 | R3 | R2* | R3* | R3−R2 | R3*−R2* | R3*−R0 |", "|---|---|---|---|---|---|---|---|---|---|"]
            t = tables[s]
            for c in CLASSES:
                for i, d in enumerate(DIFF):
                    v = {k: t[k][f"{m}_{c}"][i] for k in t}
                    lines.append(f"| {c} | {d} | " + " | ".join("%.2f" % v[k] for k in ("R0", "R2", "R3", "R2*", "R3*")) +
                                 " | %+.2f | %+.2f | %+.2f |" % (v["R3"] - v["R2"], v["R3*"] - v["R2*"], v["R3*"] - v["R0"]))
            v = {k: t[k][f"{m}_mAP_moderate"] for k in t}
            lines.append("| **mAP** | **Moderate** | " + " | ".join("%.2f" % v[k] for k in ("R0", "R2", "R3", "R2*", "R3*")) +
                         " | %+.2f | %+.2f | %+.2f |" % (v["R3"] - v["R2"], v["R3*"] - v["R2*"], v["R3*"] - v["R0"]))
            lines.append("")
    (OUT / "routed_star_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(checks, indent=1))


def kitti_line(d, i):
    b, dims, loc = d["bbox"][i], d["dimensions"][i], d["location"][i]
    return ("%s -1 -1 %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f" %
            (d["name"][i], d["alpha"][i], b[0], b[1], b[2], b[3], dims[1], dims[2], dims[0], loc[0], loc[1], loc[2],
             d["rotation_y"][i], d["score"][i]))


def test():
    ts = load("r3_test_split", B / "scripts/r3_test_split.py")
    base = B / "runs/r3_test_split_20261119"
    dest = B / "runs/r3_test_split_20261119_R3star"
    (dest / "kitti_submission/data").mkdir(parents=True, exist_ok=False)
    cfg = ts.setup()
    import os
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    from lion_m1plus.models.integration import register_models
    register_models()
    os.chdir(ts.RUN)
    dataset, loader, _ = build_dataloader(dataset_cfg=ts.test_cfg(cfg, base / "data"), class_names=cfg.CLASS_NAMES, batch_size=8,
                                          dist=False, workers=4, logger=common_utils.create_logger(), training=False)
    state = torch.load(ts.CKPT, map_location="cpu")
    assert state["epoch"] == 80
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_state_dict(state["model_state"], strict=True)
    model.cuda().eval()
    stage1 = []
    with torch.no_grad():
        for batch in loader:
            load_data_to_gpu(batch)
            bd = batch
            for module in model.module_list:
                bd = module(bd)
            stage1 += dataset.generate_prediction_dicts(batch, bypass_batch(model, bd), cfg.CLASS_NAMES, output_path=None)
    original = pickle.loads((base / "result.pkl").read_bytes())
    # Writer check: our KITTI-line writer must reproduce the rule-A submission files exactly.
    mismatched = 0
    for d in original:
        text = "".join(kitti_line(d, i) + "\n" for i in range(len(d["name"])))
        if text != (base / "kitti_submission/data" / f"{d['frame_id']}.txt").read_text():
            mismatched += 1
    star = compose(original, stage1)
    for d in star:
        (dest / "kitti_submission/data" / f"{d['frame_id']}.txt").write_text("".join(kitti_line(d, i) + "\n" for i in range(len(d["name"]))))
    for tag, det in (("result", star), ("stage1_bypass_result", stage1)):
        with open(dest / f"{tag}.pkl", "wb") as f:
            pickle.dump(det, f)
    zpath = dest / "kitti_submission_R3star.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((dest / "kitti_submission/data").glob("*.txt")):
            z.write(p, f"data/{p.name}")
    a_bad = 0
    for o, s in zip(original, star):
        mo = np.asarray(o["name"]).astype(str) != "Pedestrian"; ms = np.asarray(s["name"]).astype(str) != "Pedestrian"
        a_bad += any(np.asarray(o[k])[mo].tobytes() != np.asarray(s[k])[ms].tobytes() for k in KEYS)
    info = dict(model="R3*", split="test", frames=len(star), original=str(base / "result.pkl"), original_sha256=sha(base / "result.pkl"),
                writer_check_rule_A_files_not_reproduced=mismatched, car_cyclist_frames_differing_from_original=int(a_bad),
                detections={c: int(sum((np.asarray(d["name"]).astype(str) == c).sum() for d in star)) for c in CLASSES},
                zip=str(zpath), zip_sha256=sha(zpath), batch_size=8)
    (dest / "inference.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("val", "report", "test"))
    p.add_argument("--arm", choices=("R2", "R3"))
    a = p.parse_args()
    {"val": lambda: val(a.arm), "report": report, "test": test}[a.action]()
