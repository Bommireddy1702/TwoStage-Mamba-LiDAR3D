#!/bin/bash
# Retry of the routing val eval (first attempt failed in the post-scoring change count: empty-frame name compare).
cd /home/aditya/varun_btp_r3_builder
D=$PWD/results/final_R0_vs_R3_20261118T0339
until grep -q ROUTE_DONE $D/code/run_route_console.txt; do sleep 30; done
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
export PYTHONPATH="$PWD/external/LION:$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in R2 R3; do
  echo "=== route $arm START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  python $D/code/route_eval.py --arm $arm --out $D/route_ped_stage1 || echo "=== route $arm FAILED"
  echo "=== route $arm END $(date -Iseconds)"
done
echo ROUTE_RETRY_DONE
