#!/bin/bash
# GPU queue after R2 training: R2 stratified -> R2 bypass -> R3 KITTI test-split inference. One job at a time.
cd /home/aditya/varun_btp_r3_builder
D=$PWD/results/final_R0_vs_R3_20261118T0339
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
export PYTHONPATH="$PWD/external/LION:$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KITTI_PREPARED_ROOT=/home/aditya/varun_btp/datasets/kitti_prepared
for step in "r2 stratified" "r2 bypass" "test"; do
  echo "=== $step START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  if [ "$step" = "test" ]; then python scripts/r3_test_split.py infer --out runs/r3_test_split_20261119 || echo "=== $step FAILED"
  else python $D/code/r2_items.py ${step#r2 } || echo "=== $step FAILED"; fi
  echo "=== $step END $(date -Iseconds)"
done
echo QUEUE_DONE
