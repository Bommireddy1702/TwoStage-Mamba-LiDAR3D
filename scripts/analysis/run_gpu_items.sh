#!/bin/bash
# GPU items 10, 11, 12, 13b, 14 (timing), run one after another; read-only on runs.
cd /home/aditya/varun_btp_r3_builder
D=$PWD/results/final_R0_vs_R3_20261118T0339
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
for task in "bypass" "cuescan" "floor" "timing --arm R0" "timing --arm R3"; do
  echo "=== $task START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  python $D/code/gpu_probe.py $task --out $D || echo "=== $task FAILED"
  echo "=== $task END $(date -Iseconds)"
done
echo GPU_ITEMS_DONE
