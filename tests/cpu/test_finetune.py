"""Fine-tune contracts and real CPU optimizer updates; no detector/CUDA execution."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from torch import nn
import yaml

from lion_m1plus.data.kitti import ROOT, PIN, sha256
from lion_m1plus.runs import baseline, finetune
from lion_m1plus.runs.checkpoints import (
    initialize_head, matching_state, transfer_r0, validate_checkpoint, validate_optimizer_state,
)
from lion_m1plus.runs.finetune_entry import install_training_hooks, tool_arguments, validate_progress
from lion_m1plus.runs.optim import build_optimizer

LION = ROOT / "external/LION"


class ToyModel(nn.Module):
    def __init__(self, with_head=False):
        super().__init__()
        self.vfe = nn.Linear(2, 2)
        self.backbone_3d = nn.Module()
        self.backbone_3d.norm = nn.BatchNorm1d(2)
        for name in ("A_log", "A_b_log", "D", "D_b"):
            parameter = nn.Parameter(torch.ones(2))
            parameter._no_weight_decay = True
            self.backbone_3d.register_parameter(name, parameter)
        self.dense_head = nn.Linear(2, 2)
        self.roi_head = nn.Linear(2, 1) if with_head else None

    def _load_state_dict(self, state, strict=True):
        matching_state(self.state_dict(), state)
        self.load_state_dict(state, strict=True)


def optim_config():
    return SimpleNamespace(OPTIMIZER="adam_onecycle", LR=.00045, DIV_FACTOR=10, WEIGHT_DECAY=.01)


@pytest.fixture
def budget(tmp_path, monkeypatch):
    policy = yaml.safe_load(finetune.POLICY_FILE.read_text())
    policy["FINE_TUNE"]["NUM_EPOCHS"] = 3  # fixture only; the actual G1 budget remains unset
    path = tmp_path / "shared.yaml"
    path.write_text(yaml.safe_dump(policy))
    monkeypatch.setattr(finetune, "POLICY_FILE", path)
    return path


def test_all_arms_share_one_policy_and_stage1_recipe(budget, tmp_path):
    configs = {arm: finetune.resolve_config(arm, LION, tmp_path, gpus=8, require_epochs=True)[0]
               for arm in finetune.arms()}
    base, _ = baseline.resolve_config(LION, tmp_path, gpus=8)
    assert all(c["OPTIMIZATION"] == configs["R3"]["OPTIMIZATION"] for c in configs.values())
    for arm, cfg in configs.items():
        assert cfg["OPTIMIZATION"]["LR"] == .00045 and cfg["OPTIMIZATION"]["NUM_EPOCHS"] == 3
        assert cfg["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] == 1  # D18: total 8 over 8 GPUs
        assert cfg["DATA_CONFIG"] == base["DATA_CONFIG"]
        for key in ("VFE", "BACKBONE_3D", "MAP_TO_BEV", "BACKBONE_2D", "DENSE_HEAD"):
            assert cfg["MODEL"][key] == base["MODEL"][key]
        assert ("ROI_HEAD" in cfg["MODEL"]) == (arm != "R0-ft")
    sensitivity = finetune.resolve_config("R0-ft", LION, tmp_path, mode="sensitivity")[0]
    assert sensitivity["MODEL"]["POST_PROCESSING"]["NMS_CONFIG"]["NMS_THRESH"] == .1
    with pytest.raises(ValueError, match="sensitivity"):
        finetune.resolve_config("R3", LION, tmp_path, mode="sensitivity")


def test_unset_budget_blocks_execution_but_not_read_only_plan(tmp_path, monkeypatch, capsys):
    run = tmp_path / "absent"
    monkeypatch.setattr(sys, "argv", ["finetune", "train", "--arm", "R3", "--run-dir", str(run), "--dry-run"])
    assert finetune.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["epochs"] is None and plan["policy_blockers"] and not plan["gpu_validated"]
    assert not run.exists()
    monkeypatch.setattr(sys, "argv", sys.argv[:-1])
    assert finetune.main() == 1
    assert "unset" in json.loads(capsys.readouterr().out)["error"]
    assert not run.exists()


@pytest.mark.parametrize("key,value", [("PEAK_LR", .0009), ("PEAK_LR", .003), ("LR_FACTOR", 1.), ("TOTAL_BATCH_SIZE", 16), ("PARAMETER_GROUPS", 2), ("NUM_EPOCHS", 0)])
def test_policy_drift_fails_for_every_arm(budget, tmp_path, key, value):
    config = yaml.safe_load(budget.read_text())
    config["FINE_TUNE"][key] = value
    budget.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        finetune.resolve_config("R2", LION, tmp_path)


def test_single_group_updates_match_pinned_optimizer_and_schedule(upstream_optimizer):
    torch.manual_seed(7)
    official, ours = ToyModel(), ToyModel()
    ours.load_state_dict(official.state_dict())
    cfg = optim_config()
    # Original uses two groups, with the same LR, true WD and no-decay SSM flags.
    original = upstream_optimizer.build_optimizer(official, cfg)
    adapted = build_optimizer(ours, cfg)
    original_schedule = upstream_optimizer.OneCycle(original, 40, .00045, [.95, .85], 10, .4)
    adapted_schedule = upstream_optimizer.OneCycle(adapted, 40, .00045, [.95, .85], 10, .4)
    assert len(adapted.param_groups) == 1 and not adapted.state
    for step in range(20):
        original_schedule.step(step)
        adapted_schedule.step(step)
        assert adapted.lr == original.lr and adapted.mom == original.mom
        for model, optimizer in ((official, original), (ours, adapted)):
            optimizer.zero_grad()
            sum(p.square().sum() for p in model.parameters()).backward()
            optimizer.step()
        for left, right in zip(official.parameters(), ours.parameters()):
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
    # Resume optimizer/schedule at a known step; deterministic numerical continuity.
    saved_model, saved_optim = deepcopy(ours.state_dict()), deepcopy(adapted.state_dict())
    resumed = ToyModel()
    resumed.load_state_dict(saved_model)
    resume_opt = build_optimizer(resumed, cfg)
    validate_optimizer_state(resume_opt, saved_optim)
    resume_opt.load_state_dict(saved_optim)
    schedule = upstream_optimizer.OneCycle(resume_opt, 40, .00045, [.95, .85], 10, .4)
    control = upstream_optimizer.OneCycle(adapted, 40, .00045, [.95, .85], 10, .4)
    for step in range(20, 23):
        for model, optimizer, sched in ((ours, adapted, control), (resumed, resume_opt, schedule)):
            sched.step(step)
            optimizer.zero_grad()
            sum(p.square().sum() for p in model.parameters()).backward()
            optimizer.step()
    for left, right in zip(ours.parameters(), resumed.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("problem", ["missing", "extra", "shape", "dtype", "nan", "epoch"])
def test_r0_transfer_rejects_corrupt_state_without_partial_load(problem):
    source, target = ToyModel(), ToyModel(with_head=True)
    payload = {"epoch": 80, "model_state": deepcopy(source.state_dict())}
    state = payload["model_state"]
    if problem == "missing":
        state.pop("vfe.weight")
    elif problem == "extra":
        state["roi_head.bias"] = torch.zeros(1)
    elif problem == "shape":
        state["vfe.weight"] = torch.zeros(3, 3)
    elif problem == "dtype":
        state["vfe.weight"] = state["vfe.weight"].double()
    elif problem == "nan":
        state["vfe.weight"].fill_(float("nan"))
    else:
        payload["epoch"] = 79
    before = deepcopy(target.state_dict())
    with pytest.raises(ValueError):
        transfer_r0(target, payload)
    for name, value in before.items():
        assert torch.equal(target.state_dict()[name], value)


def test_transfer_loads_every_stage1_tensor_and_retains_new_head():
    source, target = ToyModel(), ToyModel(with_head=True)
    head = deepcopy(target.roi_head.state_dict())
    report = transfer_r0(target, {"epoch": 80, "model_state": source.state_dict(), "optimizer_state": {"discard": True}})
    for key, value in source.state_dict().items():
        assert torch.equal(target.state_dict()[key], value)
    for key, value in head.items():
        assert torch.equal(target.roi_head.state_dict()[key], value)
    assert report["fresh_optimizer"] and report["start_epoch"] == report["start_iter"] == 0


def test_full_heads_have_fixed_aligned_initialization_and_preserve_rng(cpu_head_classes, refinement_config):
    from test_roi_head import make_head, small_config
    heads, reports = {}, {}
    for name in ("plain_ssm", "m1plus", "cue_features", "token_mlp"):
        heads[name] = make_head(cpu_head_classes, small_config(refinement_config, name)).eval()
        before = torch.random.get_rng_state().clone()
        reports[name] = initialize_head(heads[name], 666)
        assert torch.equal(torch.random.get_rng_state(), before)
    assert len({r["skeleton_sha256"] for r in reports.values()}) == 1
    assert len({reports[name]["ssm_sha256"] for name in ("plain_ssm", "m1plus", "cue_features")}) == 1
    assert reports["token_mlp"]["ssm_sha256"] is None
    for block in heads["m1plus"].mixer.blocks:
        for name in ("phi", "psiB", "phi_b", "psiB_b"):
            assert getattr(block.mixer, name)[-1].weight.count_nonzero() == 0
    old = reports["m1plus"]["head_sha256"]
    assert initialize_head(heads["m1plus"], 666)["head_sha256"] == old


def test_runtime_arguments_and_resume_epoch_contract(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "3")
    args = tool_arguments("train", "R3", 3, 8, "official", Path("/run/checkpoint_epoch_1.pth"))
    assert args[args.index("--batch_size") + 1] == "8" and "--sync_bn" in args
    assert args[args.index("--epochs") + 1] == "3" and "--fp16" not in args and "--pretrained_model" not in args
    assert args[args.index("--local_rank") + 1] == "3"
    assert "--nproc_per_node=8" in finetune.launch_command("train", "R3", LION, Path("/run"), 8, "official", None)
    validate_progress(1, 464, 464, 3)
    for epoch, iteration in ((1, 465), (3, 1392), (-1, 0)):
        with pytest.raises(ValueError, match="completed epoch"):
            validate_progress(epoch, iteration, 464, 3)


@pytest.mark.parametrize("has_head", [False, True])
def test_runtime_hooks_start_fresh_and_restore_same_run_only(tmp_path, monkeypatch, cpu_head_classes,
                                                           refinement_config, has_head):
    from test_roi_head import make_head, small_config
    class Template(ToyModel):
        def __init__(self):
            super().__init__()
            if has_head:
                self.roi_head = make_head(cpu_head_classes, small_config(refinement_config))
    source = tmp_path / "checkpoint_epoch_80.pth"
    torch.save({"epoch": 80, "model_state": ToyModel().state_dict(), "optimizer_state": {"discard": True}}, source)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text("{}")
    resets = []
    models = SimpleNamespace(build_network=lambda: Template())
    optimization = SimpleNamespace()
    training = SimpleNamespace(checkpoint_state=lambda model, optimizer, epoch, it: dict(
        epoch=epoch, it=it, model_state=model.state_dict(), optimizer_state=optimizer.state_dict()),
        train_model=lambda model, optimizer, train_loader, start_epoch, start_iter: "delegated")
    monkeypatch.setitem(sys.modules, "train_utils", SimpleNamespace(optimization=optimization, train_utils=training))
    monkeypatch.setitem(sys.modules, "pcdet.utils", SimpleNamespace(common_utils=SimpleNamespace(set_random_seed=resets.append)))
    manifest = dict(arm="R3" if has_head else "R0-ft", seed=666, epochs=3,
                    r0=dict(checkpoint=str(source), checkpoint_sha256=sha256(source)))
    install_training_hooks(models, Template, SimpleNamespace(LOCAL_RANK=0), manifest, run, resume=False)
    model = models.build_network()
    optimizer = optimization.build_optimizer(model, optim_config())
    assert len(optimizer.param_groups) == 1 and not optimizer.state
    assert ("head" in json.loads((run / "initialization.json").read_text())) == has_head
    for _ in range(2):
        optimizer.zero_grad()
        sum(p.square().sum() for p in model.parameters()).backward()
        optimizer.step()
    payload = training.checkpoint_state(model, optimizer, 1, 2)
    checkpoint = run / "checkpoint_epoch_1.pth"
    torch.save(payload, checkpoint)
    restored = Template()
    restore_opt = optimization.build_optimizer(restored, optim_config())
    assert restored.load_params_with_optimizer(checkpoint, optimizer=restore_opt) == (2, 1)
    assert resets == [666, 666]
    assert training.train_model(restored, restore_opt, [0, 1], start_epoch=1, start_iter=2) == "delegated"
    payload["fine_tune_run_sha256"] = "other-run"
    with pytest.raises(ValueError, match="identity"):
        validate_checkpoint(payload, sha256(run / "run.json"), 3)


def setup_r0(run, prepared, gpus=8):
    (run / "cfgs").mkdir(parents=True)
    cfg, recipe = baseline.resolve_config(LION, prepared, gpus)
    (run / "cfgs/R0.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run / "run.json").write_text(json.dumps(dict(arm="R0", lion_commit=PIN, seed=recipe["SEED"],
                                                gpus=gpus, preparation_sha256="datahash")))
    path = run / "output/R0/default/ckpt/checkpoint_epoch_80.pth"
    path.parent.mkdir(parents=True)
    torch.save(dict(epoch=80, model_state=ToyModel().state_dict()), path)
    return path


def fake_hardware(monkeypatch):
    monkeypatch.setattr(finetune.baseline, "verify_prepared", lambda *_: "datahash")
    monkeypatch.setattr(finetune.platform, "system", lambda: "Linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(finetune.os.environ["CUDA_VISIBLE_DEVICES"].split(",")))
    calls = []
    original_run = finetune.subprocess.run
    def recorded_run(command, **kwargs):
        if command[0] == "git":
            return original_run(command, **kwargs)
        calls.append(command)
    monkeypatch.setattr(finetune.subprocess, "run", recorded_run)
    return calls


def test_fresh_launch_provenance_resume_and_sensitivity_preserve_training_config(budget, tmp_path, monkeypatch):
    prepared, run, r0 = tmp_path / "prepared", tmp_path / "fine", tmp_path / "r0"
    setup_r0(r0, prepared)
    calls = fake_hardware(monkeypatch)
    common = ["--arm", "R0-ft", "--run-dir", str(run), "--prepared-root", str(prepared)]
    monkeypatch.setattr(sys, "argv", ["finetune", "train", *common, "--gpus", "8", "--r0-run-dir", str(r0)])
    assert finetune.main() == 0
    training_text = (run / "cfgs/R0-ft.yaml").read_text()
    manifest, config = finetune.verify_run(run, "R0-ft", LION, prepared, "datahash")
    assert manifest["r0"]["peak_lr"] == .0015 and manifest["epochs"] == 3
    assert config["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] == 1
    checkpoint = run / "checkpoint_epoch_1.pth"
    payload = dict(epoch=1, it=464, model_state={}, optimizer_state={}, fine_tune_run_sha256=sha256(run / "run.json"))
    torch.save(payload, checkpoint)
    monkeypatch.setattr(sys, "argv", ["finetune", "train", *common, "--gpus", "8", "--checkpoint", str(checkpoint)])
    assert finetune.main() == 0
    assert calls[-1][calls[-1].index("--checkpoint") + 1] == str(checkpoint)
    final = run / "checkpoint_epoch_3.pth"
    payload["epoch"], payload["it"] = 3, 1392
    torch.save(payload, final)
    monkeypatch.setattr(sys, "argv", ["finetune", "evaluate", *common, "--checkpoint", str(final), "--mode", "sensitivity"])
    assert finetune.main() == 0
    assert (run / "cfgs/R0-ft.yaml").read_text() == training_text
    assert yaml.safe_load((run / "cfgs/R0-ft_sensitivity.yaml").read_text())["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] == 1
    assert calls[-1][calls[-1].index("--gpus") + 1] == "1"
    # Altered implementation or data cannot silently continue the original experiment.
    with pytest.raises(ValueError, match="provenance"):
        finetune.verify_run(run, "R0-ft", LION, prepared, "other-data")
    monkeypatch.setattr(finetune, "implementation_digest", lambda: "changed")
    with pytest.raises(ValueError, match="provenance"):
        finetune.verify_run(run, "R0-ft", LION, prepared, "datahash")


def test_r0_proof_rejects_nonfinal_epoch_and_changed_recipe(tmp_path):
    run, prepared = tmp_path / "r0", tmp_path / "prepared"
    checkpoint = setup_r0(run, prepared)
    assert finetune.verify_r0(run, checkpoint, LION, prepared, "datahash")["peak_lr"] == .0015
    torch.save(dict(epoch=79, model_state={}), checkpoint)
    with pytest.raises(ValueError, match="epoch80"):
        finetune.verify_r0(run, checkpoint, LION, prepared, "datahash")
    cfg = yaml.safe_load((run / "cfgs/R0.yaml").read_text())
    cfg["OPTIMIZATION"]["LR"] = .0009
    (run / "cfgs/R0.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="provenance"):
        finetune.verify_r0(run, checkpoint, LION, prepared, "datahash")


def test_resume_rejects_nonfinal_eval_missing_optimizer_and_broken_moments():
    model = ToyModel()
    optimizer = build_optimizer(model, optim_config())
    sum(p.sum() for p in model.parameters()).backward()
    optimizer.step()
    good = deepcopy(optimizer.state_dict())
    for issue in ("groups", "moments", "flags"):
        state = deepcopy(good)
        if issue == "groups":
            state["param_groups"].append(deepcopy(state["param_groups"][0]))
        elif issue == "moments":
            next(iter(state["state"].values()))["exp_avg"].fill_(float("nan"))
        else:
            state["param_groups"][0]["maximize"] = True
        with pytest.raises(ValueError):
            validate_optimizer_state(optimizer, state)
    payload = dict(fine_tune_run_sha256="run", epoch=1, it=464, model_state={})
    with pytest.raises(ValueError, match="optimizer"):
        validate_checkpoint(payload, "run", 3)
    with pytest.raises(ValueError, match="final"):
        validate_checkpoint(payload, "run", 3, final=True)


def test_epoch_planner_prefers_longest_fitting_schedule():
    from lion_m1plus.runs.plan_epochs import plan
    roomy = plan(hours_left=200, r0_hours_remaining=20, one_stage_epoch_h=.1, two_stage_epoch_h=.13, gpus=4)
    assert roomy["e_ft"] == 80
    tight = plan(hours_left=60, r0_hours_remaining=20, one_stage_epoch_h=.1, two_stage_epoch_h=.13, gpus=1)
    assert 10 <= tight["e_ft"] < 80 and tight["with_contingency"] <= 60
    assert plan(hours_left=10, r0_hours_remaining=20, one_stage_epoch_h=.1, two_stage_epoch_h=.13) is None


def test_d18_batch8_lr_constants_agree_everywhere():
    """D18 (16 Nov 2026): every guard uses total batch 8, R0 0.0015, fine-tune 0.00045 together."""
    import math
    from lion_m1plus.runs import checkpoints, plan_epochs  # noqa: F401
    recipe = yaml.safe_load((baseline.ROOT / "configs/arms/r0.yaml").read_text())
    policy = yaml.safe_load((baseline.ROOT / "configs/defaults_pending.yaml").read_text())["FINE_TUNE"]
    assert recipe["TOTAL_BATCH_SIZE"] == policy["TOTAL_BATCH_SIZE"] == baseline.TOTAL_BATCH == 8
    assert recipe["PEAK_LR"] == baseline.R0_PEAK_LR == 0.0015
    assert math.isclose(baseline.R0_PEAK_LR, recipe["OFFICIAL_LR"] * 8 / recipe["OFFICIAL_TOTAL_BATCH_SIZE"])
    assert policy["PEAK_LR"] == finetune.FT_PEAK_LR == checkpoints.FT_PEAK_LR == 0.00045
    assert math.isclose(policy["PEAK_LR"], baseline.R0_PEAK_LR * policy["LR_FACTOR"])
    assert baseline.STEPS_PER_EPOCH == 464
    assert "math.ceil(3712 / 8)" in (baseline.ROOT / "lion_m1plus/runs/plan_epochs.py").read_text()
