#!/usr/bin/env bash
# G1 on the GPU machine: hardware facts, environment, full-KITTI verification + preparation,
# frozen tier-A frame list, frozen D17 count cutoffs (train only), baseline smoke at batch 8 (D18)
# with an R0 time estimate, and the R0 dry run. No training, no checkpoints, no val AP.
#   usage: scripts/g1.sh            (uses configs/kitti.yaml paths; activate .venv-gpu first)
set -euo pipefail
export PYTHONNOUSERSITE=1
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
repo_root="$(cd "$(dirname "$0")/.." && pwd)"; cd "$repo_root"
out="runs/g1_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$out"
PY="${PYTHON:-python}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
prepared="$("$PY" -c 'import yaml;print(yaml.safe_load(open("configs/kitti.yaml"))["PREPARED_ROOT"])')"
status=0
step() {  # step <name> <command...>: log output, record status, stop on failure
    local name="$1"; shift
    echo "== $name"; if "$@" >"$out/$name.log" 2>&1; then echo "   ok"; echo "$name ok" >>"$out/status.txt";
    else echo "   FAILED (see $out/$name.log)"; echo "$name FAILED" >>"$out/status.txt"; status=1; return 1; fi
}
step hardware bash -c 'nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv; nvidia-smi; (nvcc --version || true); free -g; nproc; df -h .'
step env_check "$PY" -m lion_m1plus.envcheck.check --mode cuda
step kitti_verify "$PY" -m lion_m1plus.data.kitti verify
if [[ ! -f "$prepared/preparation.json" ]]; then
    step kitti_prepare "$PY" -m lion_m1plus.data.kitti prepare
fi
if ! grep -q "frozen from val GT" configs/diagnostic_frames.txt 2>/dev/null; then
    step frame_list "$PY" -m lion_m1plus.diagnostics.select_frames --val-infos "$prepared/kitti_infos_val.pkl" --force
fi
thresholds="$("$PY" -c 'import yaml;print(yaml.safe_load(open("configs/evaluation.yaml"))["COUNT_THRESHOLDS"])')"
if [[ ! -f "$thresholds" ]]; then
    step count_cutoffs "$PY" -m lion_m1plus.eval.counts --prepared-root "$prepared"
fi
step baseline_smoke_b8 bash -c "$PY -m lion_m1plus.envcheck.smoke --batch-size 8 --steps 20 > $out/baseline_smoke_b8.json"
step r0_estimate "$PY" - "$out/baseline_smoke_b8.json" <<'EOF'
import json, math, statistics, sys
r = json.load(open(sys.argv[1]))
ms = r["step_device_ms"][len(r["step_device_ms"]) // 2:]
per_step = statistics.median(ms) / 1000
steps = math.ceil(3712 / 8)
print(json.dumps(dict(label="PLAUSIBLE (extrapolated from 20 unwarmed smoke steps; data loading excluded)",
    median_step_s=per_step, steps_per_epoch=steps, epoch_hours=per_step * steps / 3600,
    r0_80_epochs_hours=per_step * steps * 80 / 3600, peak_reserved_gb=r["peak_reserved_bytes"] / 1e9), indent=2))
EOF
step r0_dry_run "$PY" -m lion_m1plus.runs.baseline train --dry-run
echo; cat "$out/status.txt"; echo "G1 logs: $out"
exit $status
