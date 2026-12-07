"""Baseline integration contracts, without a real detector, dataset or CUDA."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
import torch

from lion_m1plus.runs import baseline
from lion_m1plus.runs.lion_entry import strict_model_state, tool_arguments


@pytest.fixture
def source(tmp_path):
    lion = tmp_path / "lion"
    dataset_file = lion / "tools/cfgs/dataset_configs/kitti_dataset.yaml"
    model_file = lion / "tools/cfgs/kitti_models/second_with_lion_mamba_64dim.yaml"
    dataset_file.parent.mkdir(parents=True)
    model_file.parent.mkdir(parents=True)
    dataset = {"DATA_PATH": "../data/kitti", "DATA_SPLIT": {"train": "train", "test": "val"},
               "DATA_PROCESSOR": [{"NAME": "old_voxels"}], "FOV_POINTS_ONLY": True}
    config = {"CLASS_NAMES": ["Car", "Pedestrian", "Cyclist"],
              "DATA_CONFIG": {"_BASE_CONFIG_": "cfgs/dataset_configs/kitti_dataset.yaml",
                              "DATA_PROCESSOR": [{"NAME": "official_voxels"}]},
              "MODEL": {"NAME": "SECONDNet", "BACKBONE_3D": {"OPERATOR": {"NAME": "Mamba"}},
                        "POST_PROCESSING": {"SCORE_THRESH": 0.1, "NMS_CONFIG": {"NMS_THRESH": 0.01}}},
              "OPTIMIZATION": {"LR": 0.003, "NUM_EPOCHS": 80, "BATCH_SIZE_PER_GPU": 4}}
    dataset_file.write_text(yaml.safe_dump(dataset))
    model_file.write_text(yaml.safe_dump(config))
    return lion, model_file


def test_resolver_merges_dataset_without_changing_model(source, tmp_path):
    lion, model_file = source
    before = model_file.read_bytes()
    resolved, _ = baseline.resolve_config(lion, tmp_path / "prepared", gpus=2)
    assert resolved["DATA_CONFIG"]["DATA_PROCESSOR"] == [{"NAME": "official_voxels"}]
    assert resolved["DATA_CONFIG"]["FOV_POINTS_ONLY"] is True
    assert resolved["DATA_CONFIG"]["DATA_PATH"] == str(tmp_path / "prepared")
    assert "_BASE_CONFIG_" not in resolved["DATA_CONFIG"]
    assert resolved["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] == 4  # D18: total 8 over 2 GPUs
    assert resolved["OPTIMIZATION"]["LR"] == 0.0015
    assert resolved["MODEL"] == yaml.safe_load(before)["MODEL"]
    assert model_file.read_bytes() == before


def test_sensitivity_changes_only_the_two_postprocessing_thresholds(source, tmp_path):
    official, _ = baseline.resolve_config(source[0], tmp_path)
    sensitivity, _ = baseline.resolve_config(source[0], tmp_path, mode="sensitivity")
    post = sensitivity["MODEL"]["POST_PROCESSING"]
    assert post["SCORE_THRESH"] == 0.3 and post["NMS_CONFIG"]["NMS_THRESH"] == 0.1
    post["SCORE_THRESH"], post["NMS_CONFIG"]["NMS_THRESH"] = 0.1, 0.01
    assert sensitivity == official


@pytest.mark.parametrize("gpus", [0, 3, 32])
def test_invalid_gpu_batch_partition_fails(source, tmp_path, gpus):
    with pytest.raises(ValueError, match="GPU count"):
        baseline.resolve_config(source[0], tmp_path, gpus=gpus)


def test_dry_run_creates_no_run_folder(source, tmp_path, monkeypatch, capsys):
    output = tmp_path / "future-run"
    monkeypatch.setattr(baseline, "verify_source", lambda _: None)
    monkeypatch.setattr(baseline.sys, "argv", ["baseline", "train", "--dry-run", "--lion-root", str(source[0]),
                                             "--run-dir", str(output)])
    assert baseline.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "planned_not_executed" and report["gpu_validated"] is False
    assert report["total_batch_size"] == 8 and report["peak_lr"] == 0.0015
    assert not output.exists()


def test_upstream_arguments_preserve_fp32_batch_and_final_epoch(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "2")
    args = tool_arguments("train", 4, "official")
    assert args[args.index("--batch_size") + 1] == "8"
    assert args[args.index("--epochs") + 1] == "80"
    assert args[args.index("--num_epochs_to_eval") + 1] == "0"
    assert args[args.index("--local_rank") + 1] == "2"
    assert "--sync_bn" in args and "--fp16" not in args
    command = baseline.launch_command("train", Path("/lion"), Path("/run"), 4, "official", None)
    assert "--nproc_per_node=4" in command and "lion_m1plus.runs.lion_entry" in command


@pytest.mark.parametrize("state", [{}, {"extra": torch.zeros(2)}, {"weight": torch.zeros(3)},
    {"weight": torch.zeros(2, dtype=torch.float64)}, {"weight": torch.full((2,), float("nan"))}])
def test_checkpoint_load_rejects_missing_extra_or_wrong_shapes(state):
    model = SimpleNamespace(state_dict=lambda: {"weight": torch.zeros(2)})
    with pytest.raises(ValueError, match="keys|shape/dtype/finite"):
        strict_model_state(model, state)


def test_matching_checkpoint_load_is_strict():
    calls = []
    state = {"weight": torch.zeros(2)}
    model = SimpleNamespace(state_dict=lambda: state, load_state_dict=lambda value, **kwargs: calls.append(kwargs))
    strict_model_state(model, state, strict=False)
    assert calls == [{"strict": True}]


def test_evaluation_rejects_nonfinal_checkpoint_before_loading(source, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(baseline.sys, "argv", ["baseline", "evaluate", "--dry-run", "--checkpoint",
                                             str(tmp_path / "checkpoint_epoch_79.pth")])
    assert baseline.main() == 1
    assert "final epoch80" in json.loads(capsys.readouterr().out)["error"]


def test_manifest_rejects_tampered_artifacts(tmp_path):
    manifest = {"status": "complete", "lion_commit": baseline.PIN,
                "frame_counts": {"train": 3712, "val": 3769}, "use_road_plane": True,
                "artifact_sha256": {name: "incorrect" for name in (
                    "kitti_infos_train.pkl", "kitti_infos_val.pkl", "kitti_dbinfos_train.pkl")}}
    (tmp_path / "preparation.json").write_text(json.dumps(manifest))
    for name in manifest["artifact_sha256"]:
        (tmp_path / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        baseline.verify_prepared(tmp_path, tmp_path)


@pytest.mark.parametrize("mode", ["official", "sensitivity"])
def test_single_gpu_evaluation_preserves_multi_gpu_training_config(source, tmp_path, monkeypatch, mode):
    # Hardware and subprocess are stand-ins; this checks launch/file orchestration only.
    lion, _ = source
    prepared, run = tmp_path / "prepared", tmp_path / "run"
    (run / "cfgs").mkdir(parents=True)
    original, _ = baseline.resolve_config(lion, prepared, gpus=8)
    config_path = run / "cfgs/R0.yaml"
    original_text = yaml.safe_dump(original, sort_keys=False)
    config_path.write_text(original_text)
    (run / "run.json").write_text(json.dumps({"lion_commit": baseline.PIN, "gpus": 8,
                                             "preparation_sha256": "datahash"}))
    checkpoint = run / "checkpoint_epoch_80.pth"
    checkpoint.touch()
    monkeypatch.setattr(baseline, "verify_source", lambda _: None)
    monkeypatch.setattr(baseline, "verify_prepared", lambda *_: "datahash")
    monkeypatch.setattr(baseline.platform, "system", lambda: "Linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setitem(baseline.sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1)))
    calls = []
    monkeypatch.setattr(baseline.subprocess, "run", lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr(baseline.sys, "argv", ["baseline", "evaluate", "--lion-root", str(lion),
        "--prepared-root", str(prepared), "--run-dir", str(run), "--checkpoint", str(checkpoint), "--mode", mode])
    assert baseline.main() == 0
    assert config_path.read_text() == original_text
    assert calls[0][calls[0].index("--gpus") + 1] == "1"
    if mode == "sensitivity":
        assert yaml.safe_load((run / "cfgs/R0_sensitivity.yaml").read_text())["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] == 1
