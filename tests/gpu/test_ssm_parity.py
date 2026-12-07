"""G2 checks against actual selective scan and the pinned fused Mamba."""
import inspect
from pathlib import Path

import pytest
import torch
import yaml


@pytest.fixture
def cuda_scan():
    if not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA unavailable; SSM parity not tested")
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    from lion_m1plus.data.kitti import ROOT
    installed = Path(inspect.getfile(selective_scan_fn))
    pinned = ROOT / "external/LION/pcdet/ops/mamba/mamba_ssm/ops/selective_scan_interface.py"
    assert installed.read_text() == pinned.read_text(), "Install the pinned LION-vendored Mamba"
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield selective_scan_fn
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def test_selective_scan_reference_forward_and_backward(cuda_scan):
    from lion_m1plus._cpu_ref.ssm import selective_scan_ref
    torch.manual_seed(2)
    shapes = [(2, 4, 7), (2, 4, 7), (4, 3), (2, 3, 7), (2, 3, 7), (4,), (2, 4, 7), (4,)]
    values = [torch.randn(shape) * 0.2 for shape in shapes]
    values[2] = -values[2].abs() - 0.1
    cpu = [t.clone().requires_grad_() for t in values]
    gpu = [t.cuda().requires_grad_() for t in values]
    expected = selective_scan_ref(*cpu, delta_softplus=True)
    actual = cuda_scan(*gpu[:6], z=gpu[6], delta_bias=gpu[7], delta_softplus=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)
    expected.square().sum().backward()
    actual.square().sum().backward()
    for ref, production in zip(cpu, gpu):
        torch.testing.assert_close(production.grad.cpu(), ref.grad, rtol=3e-4, atol=3e-4)


def test_unfused_core_matches_pinned_fused_mamba(cuda_scan):
    from mamba_ssm.modules.mamba_simple import Mamba
    from lion_m1plus.models.ssm import _RoISSM
    from lion_m1plus.data.kitti import ROOT
    source = Path(inspect.getfile(Mamba))
    pinned = ROOT / "external/LION/pcdet/ops/mamba/mamba_ssm/modules/mamba_simple.py"
    assert source.read_text() == pinned.read_text(), "Install the pinned LION-vendored Mamba"
    core = _RoISSM(64, 16, 4, 2, 4, 32).cuda()
    fused = Mamba(d_model=64).cuda()
    fused.load_state_dict(core.state_dict(), strict=True)
    x = torch.randn(2, 216, 64, device="cuda", requires_grad=True)
    fused_x = x.detach().clone().requires_grad_()
    actual, expected = core(x), fused(fused_x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    actual.square().mean().backward()
    expected.square().mean().backward()
    torch.testing.assert_close(x.grad, fused_x.grad, rtol=3e-4, atol=3e-4)
    for (_, ours), (_, pinned_parameter) in zip(core.named_parameters(), fused.named_parameters()):
        assert ours.grad is not None and pinned_parameter.grad is not None
        torch.testing.assert_close(ours.grad, pinned_parameter.grad, rtol=3e-4, atol=3e-4)


def test_conditioned_cuda_zero_offsets_and_gradients(cuda_scan):
    from lion_m1plus.models.mixers import build_mixer, copy_common_weights
    from lion_m1plus.data.kitti import ROOT
    config = yaml.safe_load((ROOT / "configs/defaults_pending.yaml").read_text())["MODEL"]["ROI_HEAD"]["MIXER"]
    plain_config = dict(config, NAME="plain_ssm")
    plain, conditioned = build_mixer(plain_config).cuda(), build_mixer(config).cuda()
    copy_common_weights(plain, conditioned)
    x, cues = torch.randn(2, 216, 64, device="cuda"), torch.randn(2, 5, device="cuda")
    torch.testing.assert_close(conditioned(x, cues), plain(x), rtol=1e-5, atol=1e-5)
    conditioned(x, cues).square().mean().backward()
    for block in conditioned.blocks:
        for name in ("phi", "psiB", "phi_b", "psiB_b"):
            gradient = getattr(block.mixer, name)[-1].weight.grad
            assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


@pytest.mark.parametrize("name", ["plain_ssm", "m1plus", "cue_features"])
def test_full_mixer_reference_forward_and_backward(cuda_scan, name):
    from lion_m1plus._cpu_ref.ssm import build_reference_mixer
    from lion_m1plus.models.mixers import build_mixer
    from lion_m1plus.data.kitti import ROOT
    config = yaml.safe_load((ROOT / "configs/defaults_pending.yaml").read_text())["MODEL"]["ROI_HEAD"]["MIXER"]
    config.update(NAME=name, D_MODEL=8, D_STATE=3, DT_RANK=1, CUE_HIDDEN_DIM=4)
    torch.manual_seed(17)
    reference = build_reference_mixer(config)
    # Nonzero offsets exercise conditioning inside the scan, beyond initialization.
    with torch.no_grad():
        for key, parameter in reference.named_parameters():
            if any(part in key.split(".") for part in ("phi", "phi_b", "psiB", "psiB_b", "cue_proj")):
                parameter.uniform_(-0.1, 0.1)
    production = build_mixer(config).cuda()
    production.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 9, 8, requires_grad=True)
    cues = torch.randn(2, 5, requires_grad=True)
    gpu_x, gpu_cues = x.detach().cuda().requires_grad_(), cues.detach().cuda().requires_grad_()
    expected, actual = reference(x, cues), production(gpu_x, gpu_cues)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)
    expected.square().mean().backward()
    actual.square().mean().backward()
    assert cues.grad is None and gpu_cues.grad is None
    torch.testing.assert_close(gpu_x.grad.cpu(), x.grad, rtol=3e-4, atol=3e-4)
    for (_, ref), (_, real) in zip(reference.named_parameters(), production.named_parameters()):
        assert ref.grad is not None and real.grad is not None
        torch.testing.assert_close(real.grad.cpu(), ref.grad, rtol=3e-4, atol=3e-4)
