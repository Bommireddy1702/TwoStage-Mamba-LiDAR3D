#!/bin/bash
# Attribution (step 2) after score fusion finishes. One GPU job at a time.
cd /home/aditya/varun_btp_r3_builder
D=$PWD/results/final_R0_vs_R3_20261118T0339
until grep -q FUSION_DONE $D/code/run_fusion_console.txt; do sleep 30; done
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
export PYTHONPATH="$PWD/external/LION:$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== attribution START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
python $D/code/attribution.py --out $D/attribution || echo "=== attribution FAILED"
echo "=== attribution END $(date -Iseconds)"
echo ATTRIBUTION_DONE
