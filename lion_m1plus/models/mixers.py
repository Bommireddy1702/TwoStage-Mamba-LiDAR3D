"""Shared-shape mixer variants; all architecture defaults come from configuration."""
from torch import nn

from .ssm import RoISSMBlock, detached_cues, validate_tokens


def core_settings(config):
    keys = ("D_MODEL", "D_STATE", "D_CONV", "EXPAND", "DT_RANK", "CUE_HIDDEN_DIM")
    return {key.lower(): config[key] for key in keys}


class SSMMixer(nn.Module):
    block_type = RoISSMBlock

    def __init__(self, config):
        super().__init__()
        self.name = config["NAME"]
        if self.name not in ("plain_ssm", "m1plus", "cue_features"):
            raise ValueError("Unknown SSM mixer variant")
        if type(config["NUM_BLOCKS"]) is not int or config["NUM_BLOCKS"] < 1:
            raise ValueError("NUM_BLOCKS must be a positive integer")
        settings = core_settings(config)
        self.d_model = config["D_MODEL"]
        self.blocks = nn.ModuleList(self.block_type(**settings, conditioned=self.name == "m1plus")
                                    for _ in range(config["NUM_BLOCKS"]))
        if self.name == "cue_features":
            self.cue_proj = nn.Linear(5, self.d_model)
            nn.init.zeros_(self.cue_proj.weight)
            nn.init.zeros_(self.cue_proj.bias)

    def forward(self, tokens, cues=None):
        validate_tokens(tokens, self.d_model)
        if self.name != "plain_ssm":
            cues = detached_cues(cues, tokens)
        if self.name == "cue_features":
            tokens = tokens + self.cue_proj(cues).unsqueeze(1)  # Once before block1.
        for block in self.blocks:
            tokens = block(tokens, cues if self.name == "m1plus" else None)
        return tokens


class TokenMLPMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, count = config["D_MODEL"], config["TOK_BLOCKS"]
        if type(width) is not int or width < 1 or type(count) is not int or count < 1:
            raise ValueError("Token width/depth must be positive integers")
        self.d_model = width
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
            nn.GELU(), nn.Linear(2 * width, width)) for _ in range(count))

    def forward(self, tokens, cues=None):
        validate_tokens(tokens, self.d_model)
        for block in self.blocks:
            tokens = tokens + block(tokens)
        return tokens


def build_mixer(config):
    return TokenMLPMixer(config) if config["NAME"] == "token_mlp" else SSMMixer(config)


def copy_common_weights(source, target):
    """Align all shared tensors, retaining each arm's own conditioning parameters."""
    extras = {"phi", "phi_b", "psiB", "psiB_b", "cue_proj"}
    def shared(module):
        return {key: value for key, value in module.state_dict().items() if not extras.intersection(key.split("."))}
    src, dst = shared(source), shared(target)
    if src.keys() != dst.keys() or any(src[key].shape != dst[key].shape for key in src):
        raise ValueError("Shared mixer keys/shapes differ; cannot align initialization")
    target.load_state_dict({**target.state_dict(), **src}, strict=True)
