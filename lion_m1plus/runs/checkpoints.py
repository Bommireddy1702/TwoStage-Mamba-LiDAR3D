"""Strict R0 transfer, deterministic common-head initialization and checkpoint checks."""
from copy import deepcopy
import hashlib
import json

import torch

FT_PEAK_LR = 0.00045  # D18 fine-tune peak LR; kept equal to finetune.FT_PEAK_LR

from lion_m1plus.models.mixers import copy_common_weights


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode()
        digest.update(header + b"\0" + tensor.numpy().tobytes())
    return digest.hexdigest()


def matching_state(expected, state):
    if not isinstance(state, dict) or expected.keys() != state.keys():
        raise ValueError("Checkpoint keys differ: missing or extra model tensors")
    for name, value in state.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype or (value.is_floating_point() and not torch.isfinite(value).all())):
            raise ValueError(f"Checkpoint shape/dtype/finite check failed: {name}")


def transfer_r0(model, checkpoint):
    if type(checkpoint.get("epoch")) is not int or checkpoint["epoch"] != 80:
        raise ValueError("Initialization requires R0 final epoch80")
    expected = model.state_dict()
    stage1 = {k: v for k, v in expected.items() if not k.startswith("roi_head.")}
    state = checkpoint["model_state"]
    matching_state(stage1, state)
    model.load_state_dict({**expected, **state}, strict=True)
    return {"stage1_tensors": len(state), "stage1_sha256": tensor_digest(state),
            "fresh_optimizer": True, "start_epoch": 0, "start_iter": 0}


def initialize_head(head, seed):
    """Build seed-fixed heads on CPU; restore RNG and align skeleton plus SSM tensors."""
    def construct(config):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return type(head)(backbone_channels=head.pool.input_channels, model_cfg=config,
                point_cloud_range=head.pool.point_cloud_range, voxel_size=head.pool.voxel_size, num_class=1)
    selected = construct(deepcopy(head.model_cfg))
    head.load_state_dict(selected.state_dict(), strict=True)
    plain_config = deepcopy(head.model_cfg)
    plain_config.MIXER.NAME = "plain_ssm"
    reference = selected if head.model_cfg.MIXER.NAME == "plain_ssm" else construct(plain_config)
    skeleton = lambda module: {k: v for k, v in module.state_dict().items() if not k.startswith("mixer.")}
    common, target = skeleton(reference), skeleton(head)
    matching_state(target, common)
    head.load_state_dict({**head.state_dict(), **common}, strict=True)
    if head.model_cfg.MIXER.NAME != "token_mlp":
        copy_common_weights(reference.mixer, head.mixer)
    return {"seed": seed, "skeleton_sha256": tensor_digest(common),
            "ssm_sha256": None if head.model_cfg.MIXER.NAME == "token_mlp" else tensor_digest(reference.mixer.state_dict()),
            "head_sha256": tensor_digest(head.state_dict())}


def validate_checkpoint(checkpoint, manifest_hash, epochs, *, final=False):
    epoch, iteration = checkpoint.get("epoch"), checkpoint.get("it")
    if (checkpoint.get("fine_tune_run_sha256") != manifest_hash or type(epoch) is not int
            or not 1 <= epoch <= epochs or type(iteration) is not int or iteration < 1):
        raise ValueError("Checkpoint run identity/epoch/iteration does not match this fine-tune run")
    if final and epoch != epochs:
        raise ValueError("Evaluation requires the fixed final fine-tune epoch")
    if not isinstance(checkpoint.get("model_state"), dict):
        raise ValueError("Checkpoint has no model state")
    if not final and not isinstance(checkpoint.get("optimizer_state"), dict):
        raise ValueError("Resume requires saved optimizer state")


def validate_optimizer_state(optimizer, state):
    groups = state.get("param_groups", [])
    if len(groups) != 1 or len(groups[0]["params"]) != len(optimizer.param_groups[0]["params"]):
        raise ValueError("Resume optimizer must cover the same single parameter group")
    group = groups[0]
    expected = optimizer.param_groups[0]
    invariant = expected.keys() - {"params", "lr", "betas"}
    if any(group.get(key) != expected[key] for key in invariant):
        raise ValueError("Resume optimizer flags/decay differ from this run")
    if (len(set(group["params"])) != len(group["params"]) or group["weight_decay"] != 0
            or group.get("decoupled_weight_decay") != .01 or group["betas"][1] != .99
            or group["eps"] != 1e-8 or not 0 <= group["lr"] <= FT_PEAK_LR + 1e-12 or not .85 - 1e-12 <= group["betas"][0] <= .95 + 1e-12):
        raise ValueError("Resume optimizer policy differs from D16/D18")
    if not state["state"].keys() <= set(group["params"]):
        raise ValueError("Resume optimizer contains foreign parameter state")
    for identity, parameter in zip(group["params"], optimizer.param_groups[0]["params"]):
        entry = state["state"].get(identity)
        if entry is not None:
            step = entry.get("step")
            if not isinstance(step, torch.Tensor) or step.ndim != 0 or not torch.isfinite(step) or step < 0:
                raise ValueError("Resume Adam step counter is invalid")
            for name in ("exp_avg", "exp_avg_sq"):
                value = entry.get(name)
                if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape
                        or value.dtype != parameter.dtype or not torch.isfinite(value).all()):
                    raise ValueError("Resume Adam moment tensors are invalid")
            if (entry["exp_avg_sq"] < 0).any():
                raise ValueError("Resume Adam second moment must be nonnegative")
