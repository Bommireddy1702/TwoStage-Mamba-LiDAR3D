"""Real CPU optimizer checks and failure detection; not CUDA/model validation."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import yaml

from lion_m1plus.envcheck.smoke import (
    check_predictions, finite_gradients, optimizer_coverage, run_smoke,
)

ROOT = Path(__file__).resolve().parents[2]


class StateParameters(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.norm = nn.BatchNorm1d(2)
        for name in ("A_log", "A_b_log", "D", "D_b"):
            parameter = nn.Parameter(torch.ones(2))
            parameter._no_weight_decay = True
            setattr(self, name, parameter)




def test_real_upstream_optimizer_registers_and_updates_bare_parameters(upstream_optimizer):
    model = StateParameters()
    values = yaml.safe_load((ROOT / "external/LION/tools/cfgs/kitti_models/second_with_lion_mamba_64dim.yaml").read_text())
    config = SimpleNamespace(**values["OPTIMIZATION"])
    optimizer = upstream_optimizer.build_optimizer(model, config)
    coverage = optimizer_coverage(model, optimizer)
    assert coverage["registered_parameters"] == len(list(model.parameters()))
    assert coverage["optimizer_groups"] == 2 and coverage["ssm_parameters"] == 4
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer.zero_grad()
    # Every tensor receives a known nonzero gradient, including initially-zero BN bias.
    sum(p.sum() for p in model.parameters()).backward()
    finite_gradients(model)
    optimizer.step()
    assert all(not torch.equal(before[name], p.detach()) for name, p in model.named_parameters())
    assert all(group["lr"] == 0.003 for group in optimizer.param_groups)


@pytest.mark.parametrize("issue", ["missing", "duplicate", "foreign"])
def test_optimizer_coverage_rejects_bad_registration(issue):
    model = StateParameters()
    params = list(model.parameters())
    if issue == "missing":
        params.pop()
    elif issue == "duplicate":
        params.append(params[0])
    else:
        params.append(nn.Parameter(torch.ones(1)))
    optimizer = SimpleNamespace(param_groups=[{"params": params}])
    with pytest.raises(ValueError, match="coverage"):
        optimizer_coverage(model, optimizer)


def test_nonfinite_and_missing_state_gradients_fail():
    model = StateParameters()
    with pytest.raises(ValueError, match="Missing Mamba"):
        finite_gradients(model)
    sum(p.sum() for p in model.parameters()).backward()
    model.D.grad.fill_(float("nan"))
    with pytest.raises(ValueError, match="Non-finite"):
        finite_gradients(model)


def test_empty_predictions_are_valid_but_invalid_scores_fail():
    empty = {"pred_boxes": torch.empty(0, 7), "pred_scores": torch.empty(0),
             "pred_labels": torch.empty(0, dtype=torch.int64)}
    assert check_predictions([empty], 1) == [0]
    pred = {"pred_boxes": torch.ones(1, 7), "pred_scores": torch.tensor([1.1]),
            "pred_labels": torch.ones(1, dtype=torch.int64)}
    with pytest.raises(ValueError, match="score"):
        check_predictions([pred], 1)


def test_real_smoke_refuses_cpu_instead_of_falling_back(tmp_path, monkeypatch):
    monkeypatch.setattr("lion_m1plus.envcheck.smoke.platform.system", lambda: "Darwin")
    with pytest.raises(RuntimeError, match="no CPU/MPS fallback"):
        run_smoke(tmp_path, tmp_path)


def test_smoke_iteration_cap_is_enforced_before_execution(tmp_path):
    with pytest.raises(ValueError, match="200"):
        run_smoke(tmp_path, tmp_path, steps=201)
