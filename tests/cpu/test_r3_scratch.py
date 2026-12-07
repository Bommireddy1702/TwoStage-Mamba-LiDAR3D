"""From-scratch experiment contracts; CUDA/model quality are not tested here."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from lion_m1plus.data.kitti import ROOT, sha256
from lion_m1plus.eval import binding
from lion_m1plus.runs import baseline, r3
from lion_m1plus.runs.r3_entry import install_model_hooks

LION = ROOT / "external/LION"


def test_r3_preserves_baseline_training_budget_and_common_architecture(tmp_path):
    base, _ = baseline.resolve_config(LION, tmp_path)
    cfg, recipe = r3.resolve_config(LION, tmp_path)
    assert cfg["OPTIMIZATION"] == base["OPTIMIZATION"]
    assert cfg["OPTIMIZATION"]["NUM_EPOCHS"] == 80
    assert cfg["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] == 8
    assert cfg["OPTIMIZATION"]["LR"] == .0015
    assert cfg["DATA_CONFIG"] == base["DATA_CONFIG"]
    assert recipe["INITIALIZATION"] == "random" and "FINE_TUNE" not in cfg
    for key in ("VFE", "BACKBONE_3D", "MAP_TO_BEV", "BACKBONE_2D", "DENSE_HEAD"):
        assert cfg["MODEL"][key] == base["MODEL"][key]
    assert "ROI_HEAD" not in base["MODEL"] and cfg["MODEL"]["ROI_HEAD"]["MIXER"]["NAME"] == "m1plus"


def test_dry_run_does_not_create_or_load_a_run(tmp_path, monkeypatch, capsys):
    run = tmp_path / "r3"
    monkeypatch.setattr(r3.sys, "argv", ["r3", "train", "--dry-run", "--run-dir", str(run)])
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Fresh dry run must not load weights"))
    assert r3.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["initialization"] == "random" and result["epochs"] == 80
    assert not result["gpu_validated"] and not run.exists()
    assert "lion_m1plus.runs.r3_entry" in result["command"]
    assert "--checkpoint" not in result["command"]


def test_constructor_weights_are_preserved_without_any_checkpoint_load(tmp_path, monkeypatch):
    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(2, 3)
    model.roi_head = torch.nn.Linear(3, 1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    models = SimpleNamespace(build_network=lambda: model)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Fresh R3 must not load pretrained weights"))
    install_model_hooks(models, tmp_path, dict(seed=666), fresh=True)
    assert models.build_network() is model
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    record = json.loads((tmp_path / "initialization.json").read_text())
    assert record["pretrained_checkpoint"] is None and record["fresh_optimizer"]
    assert record["start_epoch"] == record["start_iter"] == 0
    assert record["head_sha256"] and record["backbone_sha256"]
    with pytest.raises(FileExistsError):
        models.build_network()


def test_r3_manifest_and_checkpoint_identity_reject_foreign_or_partial_state(tmp_path):
    run = tmp_path / "run"
    (run / "cfgs").mkdir(parents=True)
    config, _ = r3.resolve_config(LION, tmp_path)
    config_path = run / "cfgs/R3.yaml"
    config_path.write_text(yaml.safe_dump(config))
    manifest = dict(arm="R3", phase="from_scratch", initialization="random", epochs=80,
        lion_commit=baseline.PIN, gpus=1, seed=666, preparation_sha256="data",
        implementation_sha256=r3.implementation_digest(), config_sha256=sha256(config_path))
    (run / "run.json").write_text(json.dumps(manifest))
    assert r3.verify_run(run, LION, tmp_path, "data")[0] == manifest
    payload = dict(epoch=1, it=464, model_state={}, optimizer_state={},
        run_manifest_sha256=sha256(run / "run.json"))
    r3.validate_checkpoint(payload, run)
    for change in (dict(run_manifest_sha256="foreign"), dict(it=463), dict(epoch=0),
                   dict(optimizer_state=None), dict(fine_tune_run_sha256="foreign")):
        with pytest.raises(ValueError):
            r3.validate_checkpoint(dict(payload, **change), run)
    with pytest.raises(ValueError, match="final epoch80"):
        r3.validate_checkpoint(payload, run, final=True)
    manifest["initialization"] = "pretrained"
    (run / "run.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        r3.verify_run(run, LION, tmp_path, "data")


def test_scratch_evaluation_binding_requires_random_run_and_final_checkpoint(tmp_path):
    run = tmp_path / "run"
    (run / "cfgs").mkdir(parents=True)
    manifest = dict(arm="R3", phase="from_scratch", initialization="random", epochs=80,
                    preparation_sha256="data")
    (run / "run.json").write_text(json.dumps(manifest))
    (run / "cfgs/R3.yaml").write_text("a: 1")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text("{}")
    checkpoint = run / "checkpoint_epoch_80.pth"
    payload = dict(epoch=80, run_manifest_sha256=sha256(run / "run.json"))
    torch.save(payload, checkpoint)
    assert binding.identity(run, "R3", "official", checkpoint, thresholds)["epoch"] == 80
    torch.save(dict(payload, fine_tune_run_sha256=payload["run_manifest_sha256"]), checkpoint)
    with pytest.raises(ValueError, match="from-scratch"):
        binding.identity(run, "R3", "official", checkpoint, thresholds)


def test_smoke_uses_scratch_recipe_and_rejects_wrong_arm(tmp_path):
    from lion_m1plus.envcheck.two_stage_smoke import resolve_smoke_config
    cfg = resolve_smoke_config(LION, tmp_path, "R3", "from_scratch")
    assert cfg == r3.resolve_config(LION, tmp_path)[0]
    assert "FINE_TUNE" not in cfg
    with pytest.raises(ValueError, match="only for R3"):
        resolve_smoke_config(LION, tmp_path, "R2", "from_scratch")


def test_final_result_resolver_distinguishes_scratch_from_fine_tune(tmp_path):
    from lion_m1plus.eval.evaluate_run import resolve
    cfg = resolve("R3", LION, tmp_path, "official", phase="from_scratch")
    assert cfg == r3.resolve_config(LION, tmp_path)[0]
    for arm, mode in (("R0", "official"), ("R3", "sensitivity")):
        with pytest.raises(ValueError, match="from-scratch evaluation"):
            resolve(arm, LION, tmp_path, mode, phase="from_scratch")


def test_original_optimizer_covers_new_ssm_parameters(upstream_optimizer):
    from lion_m1plus.models.mixers import build_mixer
    from lion_m1plus.envcheck.smoke import optimizer_coverage
    from conftest import attributes
    cfg, _ = r3.resolve_config(LION, ROOT / "datasets/kitti_prepared")
    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(64, 64)
    model.roi_head = build_mixer(cfg["MODEL"]["ROI_HEAD"]["MIXER"])
    optimizer = upstream_optimizer.build_optimizer(model, attributes(cfg["OPTIMIZATION"]))
    coverage = optimizer_coverage(model, optimizer)
    assert coverage["optimizer_groups"] == 2 and coverage["ssm_parameters"] > 0
    schedule = upstream_optimizer.OneCycle(optimizer, 80 * 464, .0015, [.95, .85], 10, .4)
    schedule.step(0)
    assert optimizer.lr == pytest.approx(.00015)
