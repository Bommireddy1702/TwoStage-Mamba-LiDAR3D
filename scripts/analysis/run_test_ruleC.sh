#!/bin/bash
# R3 test-split predictions with score rule C (R3 3D R40 mAP Moderate: C 71.96 > A 70.65), after attribution.
cd /home/aditya/varun_btp_r3_builder
until grep -q ATTRIBUTION_DONE results/final_R0_vs_R3_20261118T0339/code/run_attribution_console.txt; do sleep 30; done
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
export PYTHONPATH="$PWD/external/LION:$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== testC START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
python scripts/r3_test_split.py infer --out runs/r3_test_split_20261119 --rule C --dest runs/r3_test_split_20261119_ruleC || echo "=== testC FAILED"
echo "=== testC END $(date -Iseconds)"
echo TESTC_DONE
