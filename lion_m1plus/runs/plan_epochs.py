"""Recommend E_ft (FINE_TUNE.NUM_EPOCHS) once, from MEASURED G1/G2 timing and the deadline.

Rule (pre-registered, accuracy-first within the budget): the new refinement head needs as many
epochs as the budget allows (Voxel R-CNN trains its head for 80), so choose the LARGEST E_ft in
[10, 80] such that R0 (remaining) + all mandatory fine-tune arms + evaluation + 20% contingency
fit before the deadline. The same E_ft is used by every arm; never tuned on validation.
"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import statistics


def plan(hours_left, r0_hours_remaining, one_stage_epoch_h, two_stage_epoch_h, gpus=1,
         arms_two_stage=3, arms_one_stage=1, eval_hours_per_arm=0.5, contingency=0.2):
    """Return the largest E_ft in [10, 80] that fits, or None if even 10 does not fit."""
    slots = max(1, gpus)
    for e in range(80, 9, -1):
        jobs = [e * two_stage_epoch_h + eval_hours_per_arm] * arms_two_stage + \
               [e * one_stage_epoch_h + eval_hours_per_arm] * arms_one_stage
        # Greedy longest-first assignment of independent arms to GPU slots.
        loads = [0.] * slots
        for job in sorted(jobs, reverse=True):
            loads[loads.index(min(loads))] += job
        total = r0_hours_remaining + max(loads) + eval_hours_per_arm  # + R0 evaluation
        if total * (1 + contingency) <= hours_left:
            return dict(e_ft=e, critical_path_hours=total, with_contingency=total * (1 + contingency))
    return None


def _median_step_s(path):
    data = json.loads(Path(path).read_text()[Path(path).read_text().find("{"):])
    steps = data.get("step_ms") or data.get("step_device_ms")
    return statistics.median(steps[len(steps) // 2:]) / 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--g1", type=Path, required=True, help="runs/g1_<stamp>")
    parser.add_argument("--g2", type=Path, help="runs/g2_<stamp> (uses two_stage_R3_b8.json if present)")
    parser.add_argument("--deadline", required=True, help='e.g. "2026-11-21 18:00" (local time)')
    parser.add_argument("--r0-hours-remaining", type=float, help="Default: full R0 estimate from G1")
    parser.add_argument("--gpus", type=int, default=1, help="GPUs available for parallel fine-tune arms")
    args = parser.parse_args()
    est = json.loads((args.g1 / "r0_estimate.log").read_text())
    steps = math.ceil(3712 / 8)  # D18: total batch 8 -> 464 steps/epoch
    one = est["epoch_hours"]
    two = one * 1.3  # PLAUSIBLE default if G2 batch-8 timing is missing
    source = "assumed 1.3 x one-stage (no G2 batch-8 timing)"
    if args.g2 and (args.g2 / "two_stage_R3_b8.json").exists():
        two = _median_step_s(args.g2 / "two_stage_R3_b8.json") * steps / 3600
        source = "MEASURED two-stage batch-8 smoke"
    left = (datetime.strptime(args.deadline, "%Y-%m-%d %H:%M") - datetime.now()).total_seconds() / 3600
    r0 = args.r0_hours_remaining if args.r0_hours_remaining is not None else est["r0_80_epochs_hours"]
    result = plan(left, r0, one, two, args.gpus)
    print(json.dumps(dict(hours_until_deadline=round(left, 1), r0_hours_remaining=round(r0, 1),
        one_stage_epoch_hours=round(one, 3), two_stage_epoch_hours=round(two, 3), two_stage_timing=source,
        gpus=args.gpus, recommendation=result or "Even E_ft=10 does not fit: students must decide D12 (shorter equal schedule)",
        note="Set FINE_TUNE.NUM_EPOCHS to e_ft ONCE in configs/defaults_pending.yaml; identical for all arms."), indent=2))


if __name__ == "__main__":
    main()
