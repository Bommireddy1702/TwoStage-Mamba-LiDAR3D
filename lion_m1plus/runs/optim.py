"""Single-group phase-2 Adam, compatible with the pinned fastai OneCycle API."""
import torch


class OneGroupAdam(torch.optim.Adam):
    """Retain upstream true decay/BN decay and _no_weight_decay semantics."""
    def __init__(self, parameters, lr, decay):
        parameters = list(parameters)
        if not parameters or any(not p.requires_grad or p.dtype != torch.float32 for p in parameters):
            raise ValueError("Fine-tuning requires all parameters trainable in FP32")
        super().__init__(parameters, lr=lr, betas=(0.9, 0.99), weight_decay=0)
        self.param_groups[0]["decoupled_weight_decay"] = decay

    @property
    def lr(self):
        return self.param_groups[0]["lr"]

    @lr.setter
    def lr(self, value):
        self.param_groups[0]["lr"] = float(value)

    @property
    def mom(self):
        return self.param_groups[0]["betas"][0]

    @mom.setter
    def mom(self, value):
        self.param_groups[0]["betas"] = (float(value), self.param_groups[0]["betas"][1])

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("The upstream training loop does not use optimizer closures")
        group = self.param_groups[0]
        for parameter in group["params"]:
            if not getattr(parameter, "_no_weight_decay", False):
                parameter.mul_(1 - group["lr"] * group["decoupled_weight_decay"])
        return super().step()


def build_optimizer(model, config):
    if config.OPTIMIZER != "adam_onecycle":
        raise ValueError("Fine-tuning requires adam_onecycle")
    from lion_m1plus.envcheck.smoke import optimizer_coverage
    optimizer = OneGroupAdam(model.parameters(), config.LR / config.DIV_FACTOR, config.WEIGHT_DECAY)
    coverage = optimizer_coverage(model, optimizer)
    if coverage["optimizer_groups"] != 1:
        raise ValueError("Fine-tuning requires exactly one optimizer group")
    return optimizer
