#!/bin/bash
# Pedestrian-from-stage-1 routing: val eval R2, R3, then R3 test split. After the rule-C test run. One GPU job at a time.
cd /home/aditya/varun_btp_r3_builder
D=$PWD/results/final_R0_vs_R3_20261118T0339
until grep -q TESTC_DONE $D/code/run_test_ruleC_console.txt; do sleep 30; done
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
export PYTHONPATH="$PWD/external/LION:$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for arm in R2 R3; do
  echo "=== route $arm START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  python $D/code/route_eval.py --arm $arm --out $D/route_ped_stage1 || echo "=== route $arm FAILED"
  echo "=== route $arm END $(date -Iseconds)"
done
echo "=== testPED1 START $(date -Iseconds)"
python scripts/r3_test_split.py infer --out runs/r3_test_split_20261119 --rule PED1 --dest runs/r3_test_split_20261119_pedStage1 || echo "=== testPED1 FAILED"
echo "=== testPED1 END $(date -Iseconds)"
echo ROUTE_DONE
