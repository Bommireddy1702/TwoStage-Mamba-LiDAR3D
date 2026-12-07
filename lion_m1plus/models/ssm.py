# Parameter layout/initialization adapted from LION's vendored Mamba.
# Copyright (c) 2023, Tri Dao, Albert Gu. SPDX-License-Identifier: Apache-2.0
# License: external/LION/pcdet/ops/mamba/LICENSE
"""Unfused bidirectional RoI SSM with additive, zero-initialized delta/B context."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def validate_tokens(x, width):
    if x.ndim != 3 or x.shape[-1] != width or x.shape[1] < 1 or x.dtype != torch.float32:
        raise ValueError("Expected FP32 tokens (N,T,d_model), with T positive")
    if torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
        raise ValueError("Refiner execution requires FP32 without autocast")


def detached_cues(cues, x):
    if (cues is None or cues.shape != (x.shape[0], 5) or cues.dtype != torch.float32
            or cues.device != x.device or not torch.isfinite(cues).all()):
        raise ValueError("Conditioned mixers require finite FP32 cues (N,5) on the token device")
    return cues.detach()


class _RoISSM(nn.Module):
    """Mamba-shaped scan core; residual/pre-norm wiring belongs to RoISSMBlock."""
    def __init__(self, d_model, d_state, d_conv, expand, dt_rank, cue_hidden_dim, conditioned=False):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (d_model, d_state, d_conv, expand, dt_rank, cue_hidden_dim)):
            raise ValueError("SSM dimensions must be positive integers")
        self.d_model, self.d_state = d_model, d_state
        self.d_inner, self.dt_rank = expand * d_model, dt_rank
        self.conditioned = conditioned
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, self.d_inner)
        nn.init.uniform_(self.dt_proj.weight, -dt_rank ** -0.5, dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True
        states = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(states))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.A_b_log = nn.Parameter(torch.log(states.clone()))
        self.conv1d_b = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj_b = nn.Linear(self.d_inner, dt_rank + 2 * d_state, bias=False)
        # Deliberately match the pin: no special dt initialization on the backward projection.
        self.dt_proj_b = nn.Linear(dt_rank, self.d_inner)
        self.D_b = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        for parameter in (self.A_log, self.A_b_log, self.D, self.D_b):
            parameter._no_weight_decay = True
        if conditioned:
            for suffix in ("", "_b"):
                for name, width in (("phi", self.d_inner), ("psiB", d_state)):
                    network = nn.Sequential(nn.Linear(5, cue_hidden_dim), nn.SiLU(), nn.Linear(cue_hidden_dim, width))
                    nn.init.zeros_(network[-1].weight)
                    nn.init.zeros_(network[-1].bias)
                    setattr(self, name + suffix, network)

    def _validate_backend(self, x):
        if not x.is_cuda:
            raise RuntimeError("Production RoI SSM requires real CUDA scan ops; no CPU/MPS fallback")

    def _scan(self, u, delta, A, B, C, D, z, bias):
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        return selective_scan_fn(u, delta, A, B, C, D, z=z,
                                 delta_bias=bias, delta_softplus=True)

    def _direction(self, xz, suffix, cues):
        x, z = xz.chunk(2, dim=1)
        conv, x_proj, dt_proj = (getattr(self, name + suffix) for name in ("conv1d", "x_proj", "dt_proj"))
        x = F.silu(conv(x)[..., :xz.shape[-1]])
        raw = x_proj(x.transpose(1, 2))
        dt_raw, B, C = torch.split(raw, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.linear(dt_raw, dt_proj.weight).transpose(1, 2)  # Bias is applied by scan, once.
        B, C = B.transpose(1, 2), C.transpose(1, 2)
        if self.conditioned:
            delta = delta + getattr(self, "phi" + suffix)(cues).unsqueeze(-1)
            B = B + getattr(self, "psiB" + suffix)(cues).unsqueeze(-1)
        A = -torch.exp(self.A_log if not suffix else self.A_b_log)
        D = self.D if not suffix else self.D_b
        return self._scan(x, delta, A, B, C, D, z, dt_proj.bias)

    def forward(self, x, cues=None):
        validate_tokens(x, self.d_model)
        self._validate_backend(x)
        if self.in_proj.weight.device != x.device or self.in_proj.weight.dtype != x.dtype:
            raise ValueError("SSM parameters must match the FP32 input device")
        cues = detached_cues(cues, x) if self.conditioned else None
        if x.shape[0] == 0:
            return x
        xz = self.in_proj(x).transpose(1, 2)
        forward = self._direction(xz, "", cues)
        backward = self._direction(xz.flip(-1), "_b", cues).flip(-1)
        return self.out_proj((forward + backward).transpose(1, 2))


class RoISSMBlock(nn.Module):
    core_type = _RoISSM

    def __init__(self, **settings):
        super().__init__()
        self.norm = nn.LayerNorm(settings["d_model"])
        self.mixer = self.core_type(**settings)

    def forward(self, x, cues=None):
        return x + self.mixer(self.norm(x), cues)
