#!/bin/bash
# Score fusion R2 + R3 (val), after the current queue finishes. One GPU job at a time.
cd /home/aditya/varun_btp_r3_builder
D=$PWD/results/final_R0_vs_R3_20261118T0339
until grep -q QUEUE_DONE $D/code/run_r2_and_test_console.txt; do sleep 30; done
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
export PYTHONPATH="$PWD/external/LION:$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in R2 R3; do
  echo "=== fusion $arm START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  python $D/code/score_fusion.py --arm $arm --out $D/score_fusion || echo "=== fusion $arm FAILED"
  echo "=== fusion $arm END $(date -Iseconds)"
done
echo FUSION_DONE
