#!/bin/bash
# Export addendum staging (CPU, copy-only; read-only on runs/datasets). Builds results/export_addendum_<stamp>_staging/
# with the same layout as export_20261118T0426 plus test_split/, analysis/ and logs/. Nothing is moved or deleted.
set -e
cd /home/aditya/varun_btp_r3_builder
R=results/final_R0_vs_R3_20261118T0339
STAMP=$1
S=results/export_addendum_${STAMP}_staging
mkdir "$S"
R2=runs/r2_scratch_seed666
mkdir -p $S/checkpoints/R2 $S/configs/R2/cfgs $S/predictions/R2 $S/logs/R2 $S/results_R2 \
         $S/test_split $S/analysis/score_fusion $S/analysis/attribution $S/analysis/route_ped_stage1 \
         $S/code/uncommitted_scripts/scripts $S/code/uncommitted_scripts/results_code $S/code/uncommitted_scripts/export_staging_code
cp -p $R2/output/R2/default/ckpt/checkpoint_epoch_80.pth $S/checkpoints/R2/
cp -p $R2/cfgs/R2.yaml $S/configs/R2/cfgs/
cp -p $R2/output/R2/default/R2.yaml $S/configs/R2/R2_as_saved_by_train.yaml
cp -p $R2/run.json $R2/config_diff_vs_R3.json $S/configs/R2/
[ -f $R2/initialization.json ] && cp -p $R2/initialization.json $S/configs/R2/
cp -p $R2/output/R2/default/eval/eval_with_train/epoch_80/val/result.pkl $R2/output/R2/default/eval/eval_with_train/epoch_80/val/prediction_binding.json $S/predictions/R2/
cp -p $R2/output/R2/default/log_train_*.txt $S/logs/R2/
cp -p $R2/monitoring/events.jsonl $S/logs/R2/monitoring_events.jsonl
cp -p runs/jobs/r2_scratch_seed666/status.json $S/logs/R2/job_status.json
cp -p $R/R2_addition/* $S/results_R2/
for v in "ruleA:runs/r3_test_split_20261119" "ruleC:runs/r3_test_split_20261119_ruleC" "pedStage1:runs/r3_test_split_20261119_pedStage1"; do
  name=${v%%:*}; src=${v#*:}
  mkdir -p $S/test_split/R3_$name
  (cd $src/kitti_submission && zip -qr -X "$OLDPWD/$S/test_split/R3_$name/kitti_submission_R3_${name}.zip" data)
  cp -p $src/result.pkl $src/inference.json $S/test_split/R3_$name/
done
cp -p runs/r3_test_split_20261119/prep.json $S/test_split/prep.json
cp -p $R/score_fusion/* $S/analysis/score_fusion/
cp -p $R/attribution/* $S/analysis/attribution/
cp -p $R/route_ped_stage1/* $S/analysis/route_ped_stage1/
cp -p scripts/r2_scratch.py scripts/r2_preflight.py scripts/r3_extend.py scripts/r3_test_split.py $S/code/uncommitted_scripts/scripts/
cp -p $R/code/*.py $R/code/*.sh $S/code/uncommitted_scripts/results_code/
cp -p results/export_staging_code/*.py $S/code/uncommitted_scripts/export_staging_code/
git status --short > $S/code/git_status_at_export.txt
git rev-parse HEAD > $S/code/git_HEAD.txt
cp -p runs/r2_preflight_20261118/preflight_bc.json $S/logs/R2/preflight_bc.json 2>/dev/null || true
(cd $S && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
du -sh $S; wc -l < $S/SHA256SUMS
