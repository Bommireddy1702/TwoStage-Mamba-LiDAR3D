#!/bin/bash
# Part 3: official + D17 stratified AP from the existing bound epoch-80 result.pkl files (read-only on runs).
set -e
cd /home/aditya/varun_btp_r3_builder
D=results/final_R0_vs_R3_20261118T0339
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
python -m lion_m1plus.eval.evaluate_run --run-dir /home/aditya/varun_btp/runs/r0_seed666 --arm R0 \
  --checkpoint /home/aditya/varun_btp/runs/r0_seed666/output/R0/default/ckpt/checkpoint_epoch_80.pth --output $D/stratified_R0.json
python -m lion_m1plus.eval.evaluate_run --run-dir runs/r3_scratch_seed666 --arm R3 \
  --checkpoint runs/r3_scratch_seed666/output/R3/default/ckpt/checkpoint_epoch_80.pth --output $D/stratified_R3.json
echo STRATIFIED_DONE
