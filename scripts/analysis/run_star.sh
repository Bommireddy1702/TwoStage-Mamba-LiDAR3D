#!/bin/bash
# R2*/R3* (Pedestrian-only routing at batch 8) after the follow-up queue. One GPU job at a time.
cd /home/aditya/varun_btp_r3_builder
D=$PWD/results/final_R0_vs_R3_20261118T0339
until grep -q FOLLOWUP_DONE $D/code/run_followup_console.txt; do sleep 30; done
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
export PYTHONPATH="$PWD/external/LION:$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for step in "val --arm R2" "val --arm R3" "report" "test"; do
  echo "=== star $step START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  python $D/code/routed_star.py $step || echo "=== star $step FAILED"
  echo "=== star $step END $(date -Iseconds)"
done
echo STAR_DONE
