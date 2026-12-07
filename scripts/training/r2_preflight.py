"""R2 preflight b+c: the registered two-stage smoke (lion_m1plus.envcheck.two_stage_smoke.run), from scratch,
batch 8, 20 steps, with the R2 config from scripts/r2_scratch.py; plus parameter counts and a cue-module check
on the very model the smoke builds. The registered smoke only knows R3 for from_scratch, so its config resolver
is pointed at the R2 resolver; nothing else in the smoke changes.
"""
import contextlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CUE = ("phi", "phi_b", "psiB", "psiB_b", "cue_proj")


def main():
    spec = importlib.util.spec_from_file_location("r2_scratch", ROOT / "scripts/r2_scratch.py")
    r2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r2)
    from lion_m1plus.envcheck import two_stage_smoke as smoke
    lion, prepared = (ROOT / "external/LION").resolve(), r2.prepared_root()
    smoke.resolve_smoke_config = lambda lion_, prepared_, arm, regime: r2.resolve_config(lion_, prepared_)[0]
    captured = {}
    sys.path[:0] = [str(lion / "tools"), str(lion)]
    import pcdet.models as models
    original = models.build_network

    def build_network(*a, **k):
        model = original(*a, **k)
        captured["model"] = model
        return model
    models.build_network = build_network
    with contextlib.redirect_stdout(sys.stderr):
        report = smoke.run(lion, prepared, "R2", 8, 20, 0, regime="from_scratch")
    model = captured["model"]
    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    report["parameters"] = dict(total=total, stage1=sum(p.numel() for n, p in params.items() if not n.startswith("roi_head.")),
        stage2=sum(p.numel() for n, p in params.items() if n.startswith("roi_head.")),
        cue_networks=sum(p.numel() for n, p in params.items() if set(n.split(".")) & set(CUE)),
        expected_total=7710896 - 20544, matches_expected=total == 7710896 - 20544)
    report["cue_modules_present"] = [n for n, _ in model.named_modules() if n.split(".")[-1] in CUE]
    report["head_computes_cues"] = bool(model.roi_head.needs_cues)
    report["mixer_name"] = model.roi_head.mixer.name
    report["blocks_conditioned"] = [bool(getattr(b.mixer, "conditioned", False)) for b in model.roi_head.mixer.blocks]
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["status"] == "passed" and report["parameters"]["matches_expected"] and not report["cue_modules_present"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
