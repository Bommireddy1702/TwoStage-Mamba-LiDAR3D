#!/usr/bin/env bash
# G2 on the GPU machine: CUDA parity tests (SSM, cues, pooling/head, baseline smoke), full
# two-stage smoke (R3 with T-grad1/T-grad2/T-cuecost/T-effect; R2, C-feat quick), and the A4
# neighbour-cap probe. Bounded runs only; temporary test snapshots, no experiment training or val AP.
#   usage: scripts/g2.sh [R0_FINAL_CHECKPOINT]   (activate .venv-gpu first)
set -euo pipefail
export PYTHONNOUSERSITE=1
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
repo_root="$(cd "$(dirname "$0")/.." && pwd)"; cd "$repo_root"
out="runs/g2_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$out"
PY="${PYTHON:-python}"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
prepared="$("$PY" -c 'import yaml;print(yaml.safe_load(open("configs/kitti.yaml"))["PREPARED_ROOT"])')"
export KITTI_PREPARED_ROOT="$(cd "$prepared" && pwd)"
status=0
step() {
    local name="$1"; shift
    echo "== $name"; if "$@" >"$out/$name.log" 2>&1; then echo "   ok"; echo "$name ok" >>"$out/status.txt";
    else echo "   FAILED (see $out/$name.log)"; echo "$name FAILED" >>"$out/status.txt"; status=1; return 1; fi
}
step gpu_tests "$PY" -m pytest tests/gpu -rA -q -p no:cacheprovider
step two_stage_R3 bash -c "$PY -m lion_m1plus.envcheck.two_stage_smoke --prepared-root '$KITTI_PREPARED_ROOT' --arm R3 --batch-size 4 --steps 20 --effect-iters 300 > $out/two_stage_R3.json"
step two_stage_R3_b8 bash -c "$PY -m lion_m1plus.envcheck.two_stage_smoke --prepared-root '$KITTI_PREPARED_ROOT' --arm R3 --batch-size 8 --steps 10 --effect-iters 0 > $out/two_stage_R3_b8.json"
step two_stage_R2 bash -c "$PY -m lion_m1plus.envcheck.two_stage_smoke --prepared-root '$KITTI_PREPARED_ROOT' --arm R2 --batch-size 4 --steps 5 > $out/two_stage_R2.json"
step two_stage_Cfeat bash -c "$PY -m lion_m1plus.envcheck.two_stage_smoke --prepared-root '$KITTI_PREPARED_ROOT' --arm C-feat --batch-size 4 --steps 5 > $out/two_stage_Cfeat.json"
ckpt_args=(); [[ $# -ge 1 ]] && ckpt_args=(--checkpoint "$1")
step neighbour_cap "$PY" -m lion_m1plus.diagnostics.neighbour_cap --prepared-root "$KITTI_PREPARED_ROOT" "${ckpt_args[@]}" --output "$out/neighbour_cap.json"
echo; cat "$out/status.txt"; echo "G2 logs: $out"
exit $status
