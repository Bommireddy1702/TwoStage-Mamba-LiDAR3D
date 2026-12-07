"""R2 addition to the final package (read-only on runs; epoch-80 only). Outputs go to <D>/R2_addition/.

  stratified : official + D17 stratified AP for R2 via the registered lion_m1plus.eval.evaluate_run. The registered
               resolver/verifier/binding accept only R3 as a from-scratch arm, so for arm R2 they are pointed at the
               R2 equivalents in scripts/r2_scratch.py (same checks; R3 config + mixer=plain_ssm). Nothing else changes.
  bypass     : item 10/11 for R2 with the SAME gpu_probe.bypass code used for R3 (setup arm R3 -> R2).
"""
import importlib.util
import sys
from pathlib import Path

B = Path("/home/aditya/varun_btp_r3_builder")
D = B / "results/final_R0_vs_R3_20261118T0339"
OUT = D / "R2_addition"
R2RUN = B / "runs/r2_scratch_seed666"
sys.path.insert(0, str(B))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stratified():
    r2 = load("r2_scratch", B / "scripts/r2_scratch.py")
    from lion_m1plus.eval import evaluate_run as ev
    from lion_m1plus.runs import r3
    original_resolve = ev.resolve

    def resolve(arm, lion, prepared, mode, gpus=1, phase=None):
        if arm == "R2" and phase == "from_scratch" and mode == "official" and gpus == 1:
            return r2.resolve_config(lion, prepared)[0]
        return original_resolve(arm, lion, prepared, mode, gpus, phase)
    ev.resolve = resolve
    r3.verify_run = lambda run_dir, lion, prepared, data_hash: r2.verify_run(lion, prepared, data_hash)
    r2.patch_evaluation_identity()
    result = ev.evaluate_run(R2RUN, "R2", R2RUN / "output/R2/default/ckpt/checkpoint_epoch_80.pth", OUT / "stratified_R2.json")
    print("official", result["metrics"]["official"])


def bypass():
    probe = load("gpu_probe", D / "code/gpu_probe.py")
    probe.RUNS["R2"] = (R2RUN, "R2")
    original_setup = probe.setup
    probe.setup = lambda arm, **k: original_setup("R2" if arm == "R3" else arm, **k)
    probe.bypass(OUT)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    {"stratified": stratified, "bypass": bypass}[sys.argv[1]]()
