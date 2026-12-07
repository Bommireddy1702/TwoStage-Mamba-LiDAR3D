"""CPU-reference scan/conditioning checks; no production CUDA pass is implied."""
import ast
from copy import deepcopy
import math
from pathlib import Path

from einops import repeat
import pytest
import torch
from torch import nn
import yaml

from lion_m1plus._cpu_ref.ssm import build_reference_mixer, selective_scan_ref
from lion_m1plus.models.mixers import build_mixer, copy_common_weights
from lion_m1plus.models.ssm import _RoISSM
from lion_m1plus.envcheck.smoke import optimizer_coverage, SSM_NAMES

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config(name="m1plus", tiny=True):
    cfg = yaml.safe_load((ROOT / "configs/defaults_pending.yaml").read_text())["MODEL"]["ROI_HEAD"]["MIXER"]
    cfg["NAME"] = name
    if tiny:
        cfg.update(D_MODEL=8, D_STATE=3, DT_RANK=1, CUE_HIDDEN_DIM=4)
    return cfg


@pytest.mark.parametrize("name,count", [("plain_ssm", 81664), ("m1plus", 102208),
                                       ("cue_features", 82048), ("token_mlp", 83520)])
def test_default_parameter_counts(name, count):
    model = build_mixer(config(name, tiny=False))
    assert sum(p.numel() for p in model.parameters()) == count


def test_initializer_exactly_matches_pinned_source():
    # Extract only the initializer; this is not a substitute for fused CUDA parity.
    path = ROOT / "external/LION/pcdet/ops/mamba/mamba_ssm/modules/mamba_simple.py"
    source = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef) and node.name == "Mamba")
    initializer = deepcopy(next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"))
    cls = ast.ClassDef(name="PinnedInit", bases=[ast.Attribute(value=ast.Name(id="nn", ctx=ast.Load()),
        attr="Module", ctx=ast.Load())], keywords=[], body=[initializer], decorator_list=[])
    tree = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace = {"torch": torch, "nn": nn, "math": math, "repeat": repeat, "__name__": "pinned_initializer_test"}
    exec(compile(tree, str(path), "exec"), namespace)
    torch.manual_seed(19)
    expected = namespace["PinnedInit"](d_model=64)
    torch.manual_seed(19)
    actual = _RoISSM(64, 16, 4, 2, 4, 32)
    assert actual.state_dict().keys() == expected.state_dict().keys()
    for key, value in expected.state_dict().items():
        assert torch.equal(actual.state_dict()[key], value), key
    assert getattr(actual.dt_proj.bias, "_no_reinit", False)
    assert not getattr(actual.dt_proj_b.bias, "_no_reinit", False)


def test_reference_closed_form_covers_bias_softplus_skip_and_gate():
    u = torch.ones(1, 1, 3)
    bias = torch.tensor([math.log(3)])
    actual = selective_scan_ref(u, torch.zeros_like(u), -torch.ones(1, 1),
        torch.ones(1, 1, 3), torch.ones(1, 1, 3), torch.tensor([0.25]),
        torch.ones_like(u), bias, True)
    expected = (torch.tensor([1., 1.25, 1.3125]) * math.log(4) + 0.25) * torch.nn.functional.silu(torch.tensor(1.))
    torch.testing.assert_close(actual.flatten(), expected)


@pytest.mark.parametrize("tiny,tokens", [(True, 9), (False, 216)])
def test_zero_offsets_equal_plain_ssm_with_common_weights(tiny, tokens):
    plain = build_reference_mixer(config("plain_ssm", tiny))
    conditioned = build_reference_mixer(config("m1plus", tiny))
    feat = build_reference_mixer(config("cue_features", tiny))
    copy_common_weights(plain, conditioned)
    copy_common_weights(plain, feat)
    x = torch.randn(1, tokens, config(tiny=tiny)["D_MODEL"])
    cues = torch.randn(1, 5)
    with torch.no_grad():
        expected = plain(x)
        torch.testing.assert_close(conditioned(x, cues), expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(feat(x, cues), expected, rtol=1e-5, atol=1e-5)


def test_both_directions_conditioning_gradients_and_updates():
    torch.manual_seed(23)
    model = build_reference_mixer(config())
    x, cues, target = torch.randn(2, 9, 8), torch.randn(2, 5, requires_grad=True), torch.randn(2, 9, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0009)
    coverage = optimizer_coverage(model, optimizer)
    assert coverage["optimizer_groups"] == 1 and coverage["ssm_parameters"] == 8
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    for step in range(10):
        optimizer.zero_grad()
        loss = (model(x, cues) - target).square().mean()
        loss.backward()
        assert cues.grad is None
        for block in model.blocks:
            for name in ("phi", "psiB", "phi_b", "psiB_b"):
                network = getattr(block.mixer, name)
                assert network[-1].weight.grad.abs().sum() > 0
                if step == 0:
                    assert network[0].weight.grad.count_nonzero() == 0
        optimizer.step()
    for name, parameter in model.named_parameters():
        if name.rsplit(".", 1)[-1] in SSM_NAMES:
            assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
            assert not torch.equal(before[name], parameter.detach()), name
        if any(part in name.split(".") for part in ("phi", "psiB", "phi_b", "psiB_b")):
            assert torch.isfinite(parameter.grad).all()
            if name.endswith("0.weight"):
                assert parameter.grad.abs().sum() > 0
                assert not torch.equal(before[name], parameter.detach()), name
    plain = build_reference_mixer(config("plain_ssm"))
    copy_common_weights(model, plain)
    assert not torch.allclose(model(x, cues), plain(x), atol=1e-7, rtol=1e-7)


def test_cfeat_injection_is_once_and_token_mlp_does_not_mix_tokens():
    model = build_reference_mixer(config("cue_features"))
    with torch.no_grad():
        model.cue_proj.weight.fill_(0.1)
    seen = []
    handle = model.blocks[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    x, cues = torch.randn(2, 5, 8), torch.ones(2, 5)
    model(x, cues)
    handle.remove()
    torch.testing.assert_close(seen[0], x + 0.5)
    mlp = build_mixer(config("token_mlp"))
    y = mlp(x)
    changed = x.clone()
    changed[:, 2] += torch.randn_like(changed[:, 2])
    torch.testing.assert_close(mlp(changed)[:, [0, 1, 3, 4]], y[:, [0, 1, 3, 4]])


def test_production_rejects_cpu_and_bad_configuration():
    with pytest.raises(RuntimeError, match="real CUDA"):
        build_mixer(config())(torch.randn(1, 4, 8), torch.randn(1, 5))
    invalid = config()
    invalid["NUM_BLOCKS"] = 0
    with pytest.raises(ValueError):
        build_mixer(invalid)
    with pytest.raises(ValueError, match="keys/shapes"):
        copy_common_weights(build_mixer(config("plain_ssm")), build_mixer(config("token_mlp")))
