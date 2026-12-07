#!/bin/bash
# Follow-up GPU queue (one job at a time): held-out routing R2,R3 -> matched post-proc R2,R3 -> FP breakdown R3
# -> R3 test split with the held-out routing ONLY if it beats rule A on half_B (3D R40 mAP Moderate).
cd /home/aditya/varun_btp_r3_builder
D=$PWD/results/final_R0_vs_R3_20261118T0339
export PYTHONNOUSERSITE=1 NUMBA_CUDA_USE_NVIDIA_BINDING=1 CUDA_HOME=$PWD/.venv-gpu PATH=$PWD/.venv-gpu/bin:$PATH
export PYTHONPATH="$PWD/external/LION:$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for step in "route --arm R2" "route --arm R3" "matched --arm R2" "matched --arm R3" "fp"; do
  echo "=== $step START $(date -Iseconds)"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  python $D/code/followup.py $step || echo "=== $step FAILED"
  echo "=== $step END $(date -Iseconds)"
done
if python -c "
import json,sys; t=json.load(open('$D/followup/heldout_routing_R3.json'))['tables']
a,r=t['A|half_B']['3d_mAP_moderate'],t['routed|half_B']['3d_mAP_moderate']; print('half_B 3D mAP A=%.4f routed=%.4f'%(a,r)); sys.exit(0 if r>a else 1)"; then
  echo "=== testHELDOUT START $(date -Iseconds)"
  python scripts/r3_test_split.py infer --out runs/r3_test_split_20261119 --rule HELDOUT --dest runs/r3_test_split_20261119_heldoutRouting || echo "=== testHELDOUT FAILED"
  echo "=== testHELDOUT END $(date -Iseconds)"
else echo "=== testHELDOUT SKIPPED (routing does not beat rule A on half_B)"; fi
echo FOLLOWUP_DONE
