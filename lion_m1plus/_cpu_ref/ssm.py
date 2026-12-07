"""Test-only real-valued selective-scan recurrence and CPU mixer stand-ins."""
import torch
from torch.nn import functional as F

from lion_m1plus.models.ssm import _RoISSM, RoISSMBlock
from lion_m1plus.models.mixers import SSMMixer, build_mixer


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    """FP32 CPU reference for the variable B/C layout used by our RoI head only."""
    tensors = [t for t in (u, delta, A, B, C, D, z, delta_bias) if t is not None]
    if any(t.device.type != "cpu" or t.dtype != torch.float32 for t in tensors):
        raise ValueError("CPU-reference scan requires real FP32 CPU tensors")
    if (u.ndim != 3 or delta.shape != u.shape or A.ndim != 2 or A.shape[0] != u.shape[1]
            or B.shape != (u.shape[0], A.shape[1], u.shape[2]) or C.shape != B.shape or u.shape[2] < 1):
        raise ValueError("Unsupported CPU-reference scan layout")
    dt = delta + delta_bias[None, :, None] if delta_bias is not None else delta
    dt = F.softplus(dt) if delta_softplus else dt
    state = u.new_zeros(u.shape[0], u.shape[1], A.shape[1])
    outputs = []
    for t in range(u.shape[2]):
        step = dt[:, :, t, None]
        state = torch.exp(step * A[None]) * state + step * B[:, None, :, t] * u[:, :, t, None]
        outputs.append((state * C[:, None, :, t]).sum(dim=-1))
    output = torch.stack(outputs, dim=-1)
    if D is not None:
        output = output + D[None, :, None] * u
    return output * F.silu(z) if z is not None else output


class CPUReferenceSSM(_RoISSM):
    def _validate_backend(self, x):
        if x.device.type != "cpu":
            raise ValueError("CPU-reference module accepts CPU only")

    def _scan(self, u, delta, A, B, C, D, z, bias):
        return selective_scan_ref(u, delta, A, B, C, D, z, bias, True)


class CPUReferenceBlock(RoISSMBlock):
    core_type = CPUReferenceSSM


class CPUReferenceMixer(SSMMixer):
    block_type = CPUReferenceBlock


def build_reference_mixer(config):
    return build_mixer(config) if config["NAME"] == "token_mlp" else CPUReferenceMixer(config)
