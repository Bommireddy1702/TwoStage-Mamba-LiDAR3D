# Running on the GPU machine

## Primary run order — student revision, 16 Nov 2026

Finish the existing R0 batch-8/LR0.0015/80-epoch run and its automatic final-epoch
validation first. R3 is now an independent from-scratch 80-epoch experiment, not the
older fine-tuning experiment below. Other arms are deferred. Match R0's data, seed666,
FP32, total batch8, peak LR0.0015 and original optimizer/one-cycle recipe.

R3 has a separate config (`configs/arms/r3.yaml`), entry point and output directory.
Shared backbone source does not share trained tensors. There is no pretrained-model
argument; `--checkpoint` accepts only an explicit completed-epoch checkpoint from the
same R3 run. Random initialization and model/head hashes are recorded before training.

After R0 final evaluation completes, in the isolated R3 checkout/environment:

```bash
# Read-only configuration check; does not start training.
python -m lion_m1plus.runs.r3 train --dry-run

# Bounded training-frame CUDA check: no val AP and no research training job.
# Use actual shared-GPU conditions. Never silently reduce R3's batch size.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m lion_m1plus.envcheck.two_stage_smoke \
  --prepared-root /home/aditya/varun_btp/datasets/kitti_prepared --arm R3 \
  --regime from_scratch --batch-size 8 --steps 10 --effect-iters 0

# Only after memory/gradients, initialization, checkpoint recovery and inspection gates pass.
python -m lion_m1plus.runs.job start --job-dir runs/jobs/r3_scratch_seed666 \
  --run-dir runs/r3_scratch_seed666 -- \
  python -m lion_m1plus.runs.r3 train --run-dir runs/r3_scratch_seed666
```

R3 keeps initialization/epoch checkpoints, fixed train-frame inspections, telemetry,
loss logs and automatic final evaluation through the same monitoring infrastructure as R0.
The result builder (`lion_m1plus.eval.evaluate_run`) recognizes the separate from-scratch
manifest; do not label this run as fine-tuned or initialize it with R0 weights.
Official test scores require a KITTI submission; local labelled evaluation uses val.
Result-only archival can free disk, not GPU memory. Keep weights on the server.
Copy and checksum-verify results before removing any server results; no cleanup is
needed at the measured131GiB free-space snapshot.

The older fine-tuning instructions and batch16 historical gate text below are retained
as historical protocol context; they do not override this primary run order or D18.


**Scope:** Linux + NVIDIA only. Every command runs from the repository root.

**Stop at any step that fails, and keep its log.** Nothing below tunes on val. G1/G2 are bounded checks, with temporary test snapshots only; they do not create experiment training runs.

## 0. Get the code and data

```bash
git clone <REPO_URL> lion-m1plus && cd lion-m1plus      # or: git pull
git submodule update --init                               # pinned LION f7cbdf97
```

**Raw KITTI object data** goes in `datasets/kitti/training/{velodyne,image_2,calib,label_2,planes}`, with 7,481 files each. If it's mounted elsewhere, change `DATA_ROOT` in `configs/kitti.yaml`.

`planes/` is required (D7, road plane ON). A student downloads it via the link in the OpenPCDet GETTING_STARTED guide.

## 1. GPU environment (once, about 20–40 min)

```bash
scripts/setup_gpu_env.sh
conda activate "$PWD/.venv-gpu"
```

**What it does:**
- creates `.venv-gpu`: Python 3.10, PyTorch 2.1.0 + torchvision 0.16.0 + CUDA 11.8, spconv-cu118, torch-scatter, causal-conv1d;
- installs the pinned AV2/dataframe/Arrow/OpenCV dependencies required by LION's eager dataset registry, even for KITTI, and checks that KittiDataset imports;
- runs `setup.py develop` on the pinned LION;
- builds the vendored Mamba;
- uses an environment-local CUDA 11.8 compiler rather than system nvcc 11.5;
- constrains torch/torchvision/NumPy and legacy setuptools68.2.2/wheel0.41.3 for the pinned PyTorch extension builder;
- disables user-site packages during setup and G1/G2, and persists PYTHONNOUSERSITE=1 for activation;
- uses cuda-python11.8.3 with NUMBA_CUDA_USE_NVIDIA_BINDING=1 to avoid the old Numba ctypes/driver580 context crash; the pinned KITTI evaluator is unchanged;
- sets `TORCH_CUDA_ARCH_LIST` from the detected GPU;
- refuses GPUs the pinned stack can't support (compute capability above 9.0).

## 2. G1: environment, data, frozen protocol files, baseline smoke (about 30–60 min)

```bash
scripts/g1.sh
```

**What it does:**
- records hardware facts;
- runs the environment check;
- runs `kitti verify` + `prepare` (infos and gt-database into `datasets/kitti_prepared`);
- **freezes the 50 tier-A frames** (`configs/diagnostic_frames.txt`, from val GT only);
- **freezes the D17 count cutoffs** (`runs/protocol/count_terciles.json`, train only);
- runs a 20-step baseline smoke at **batch 16**;
- estimates R0 time;
- does an R0 dry run.

**Commit the two frozen files before R0 starts:**

```bash
git add configs/diagnostic_frames.txt runs/protocol/count_terciles.json
git commit -m "[G1] Freeze tier-A frames and D17 count cutoffs before R0"
```

`runs/` is git-ignored; force-add that one JSON with `git add -f`.

**DECISION POINT:** look at `r0_80_epochs_hours` in `runs/g1_*/r0_estimate.log`. If R0 cannot finish in time, the students decide D12 (for example a shorter equal schedule) **before** starting.

## 3. G2: CUDA parity and two-stage checks, before training

```bash
scripts/g2.sh
python -m lion_m1plus.envcheck.report --g1 runs/g1_<stamp> --g2 runs/g2_<stamp> --output G1G2_REPORT.md
```

This checks real CUDA SSM/cue/pooling parity, full R0/R3 sample inspections, baseline and
R3 batch-16 memory fit, T-grad1/T-grad2/T-cuecost/T-effect, and the neighbour-cap probe.
A failed check stops the script. Inspect the failed log before continuing.
The report supplies **one** A6000: run checks and training sequentially on that GPU.
Re-run only the neighbour-cap probe with the trained R0 checkpoint when it becomes available.

## 4. R0, after passing gates and student authorization

```bash
# Persistent job on the GPU server; survives disconnecting this terminal.
python -m lion_m1plus.runs.job start --job-dir runs/jobs/r0_seed666 \
  --run-dir runs/r0_seed666 -- python -m lion_m1plus.runs.baseline train \
  --gpus 1 --run-dir runs/r0_seed666

# Query whenever needed; no extra observer agent or cloud service is required.
python -m lion_m1plus.runs.job status runs/jobs/r0_seed666
```

The worker records the complete console stream, command PID and exit code. A process
that disappears without an exit record is reported as interrupted. Status is a snapshot;
the worker does not send chat notifications. The assistant can query it when asked.

**Batch:** total 8, R0 peak LR 0.0015 (D18; batch 16 does not fit the single A6000).
Do not use accumulation. Fallback if a run does not fit: batch 4, LR 0.00075 / 0.000225.
Resume from the latest **completed epoch**, with a new job directory:

```bash
python -m lion_m1plus.runs.baseline train --run-dir runs/r0_seed666 \
  --checkpoint runs/r0_seed666/output/R0/default/ckpt/checkpoint_epoch_<N>.pth
```

Each run has the following artifacts (the same policy applies to every fine-tune arm):

| Artifact | Purpose / cadence |
|---|---|
| `monitoring/status.json` | Current phase, epoch/step, losses, LR, gradient norm, allocator memory, latest checkpoint/inspection; refreshed every 10 steps |
| `monitoring/events.jsonl` | Append-only step metrics, epoch mean losses/timing, checkpoint hashes, inspections and exceptions |
| `monitoring/telemetry.jsonl` | GPU memory, utilization, temperature, power and disk space every 15 seconds |
| `monitoring/config.json` | Immutable observation-policy copy; changing it inside an existing run is rejected |
| `output/<arm>/default/ckpt/checkpoint_initial.pth` | Initialized model and empty optimizer, before the first update |
| `checkpoint_epoch_<N>.pth` in that same folder | Every completed epoch, all preserved; training resumes only from completed epochs |
| `checkpoint_step_<iteration>_<stamp>.pth` | Five-minute recovery/inspection snapshots, latest **three** retained; no automatic mid-epoch resume |
| `inspection_frames.json` | Three deterministically chosen, fixed **train-only** frames and split hash |
| `inspections/epoch_*/` | Predictions JSON, scores/classes/boxes, GT/points NPZ, BEV PNG and compact block/RoI/cue/offset diagnostics |
| `prediction_binding.json` beside final `result.pkl` | Actual model parameter counts, official metrics and hashes binding predictions to the final checkpoint/config/data/cutoffs |

R0 sample inspections occur at initialization and epochs **1, 8, 20, 40, 60, 80**.
Fine-tune arms use initialization, epoch 1, and the same fixed 10/25/50/75/100 percent
milestones rounded upward. Inspection runs with augmentation off and temporarily uses eval
mode; it restores all module flags and Python/NumPy/Torch RNG states. It writes no AP.
These seen-training samples explain model behavior; architectural choices still require
the registered train hold-out. No intermediate val AP, best-checkpoint selection or val tuning.

Checkpoint publication is atomic and refuses overwrites. Save failure or nonfinite
loss/gradient stops the run. At least **10 GiB** disk reserve must remain beyond the
estimated checkpoint write. This is a write guard, not a complete disk budget: before
starting, allow for the raw dataset, GT database, environment, all epoch checkpoints
and diagnostics across every arm. The supplied report's approximately **197 GB free
in /home** must be rechecked; free root space is a different filesystem/allocation.
Do not assume the entire experiment fits there.

To regenerate a sample inspection later, with the correct run environment on the GPU:

```bash
python -m lion_m1plus.runs.probes --run-dir runs/r0_seed666 \
  --checkpoint runs/r0_seed666/output/R0/default/ckpt/checkpoint_epoch_20.pth
```

An existing inspection is preserved; replay creates another uniquely named directory.
Epoch resume restores model/optimizer and the pinned schedule, but bitwise data-loader/
distributed replay is not claimed. Checkpoints include rank-0 RNG evidence for diagnosis.

## 5. After R0: set E_ft once, then the fine-tune arms

Set `FINE_TUNE.NUM_EPOCHS` in `configs/defaults_pending.yaml` **once**, from the measured timing. It is identical for all arms.

Compute the value with the planner:

```bash
python -m lion_m1plus.runs.plan_epochs --g1 runs/g1_<stamp> --g2 runs/g2_<stamp> --deadline "2026-11-21 18:00" --gpus <N>
```

**Accuracy-first rule:** take the **largest** E_ft in [10, 80] that fits the deadline with 20% contingency. The new head benefits from more epochs; Voxel R-CNN trains its head for 80. If even 10 doesn't fit, the students decide D12.

Then launch the arms:

```bash
for arm in R0-ft R2 R3 C-feat; do
  python -m lion_m1plus.runs.finetune train --arm $arm --r0-run-dir runs/r0_seed666
done
```

Run the four arms sequentially on the supplied single GPU. E_ft stays unset until the measured budget is accepted.

## 6. Evaluate (final epoch only), build result JSON, diagnostics

```bash
# R0 (official + D5 sensitivity row)
python -m lion_m1plus.runs.baseline evaluate --run-dir runs/r0_seed666 --checkpoint runs/r0_seed666/output/R0/default/ckpt/checkpoint_epoch_80.pth
python -m lion_m1plus.runs.baseline evaluate --run-dir runs/r0_seed666 --checkpoint runs/r0_seed666/output/R0/default/ckpt/checkpoint_epoch_80.pth --mode sensitivity

# a fine-tune arm, with tier A/B/C diagnostics recorded during evaluation
E=<FINE_TUNE.NUM_EPOCHS>
LION_M1PLUS_DIAG_DIR=runs/diag/R3 LION_M1PLUS_DIAG_FRAMES=configs/diagnostic_frames.txt \
python -m lion_m1plus.runs.finetune evaluate --arm R3 --run-dir runs/R3_seed666 \
  --checkpoint runs/R3_seed666/output/R3/default/ckpt/checkpoint_epoch_$E.pth

# result JSON: official R40 + custom stratified AP (distance bins, D17 count bins)
# If automatic final evaluation and standalone evaluation both exist, add --result-pkl <chosen final result.pkl>.
# The checkpoint/config/data binding must match; unbound or intermediate predictions are rejected.
python -m lion_m1plus.eval.evaluate_run --run-dir runs/R3_seed666 --arm R3 \
  --checkpoint runs/R3_seed666/output/R3/default/ckpt/checkpoint_epoch_$E.pth --output results/R3_seed666.json

# diagnostics analysis and training-loss curves
python -m lion_m1plus.diagnostics.analyze runs/diag/R3 --output results/R3_diagnostics.json
python -m lion_m1plus.diagnostics.loss_curves runs/R3_seed666/output/R3/default/tensorboard --output results/R3_losses.csv

# comparison table
python -m lion_m1plus.eval.results results/*_seed666.json --csv results/table.csv
```

**Primary result:** full-val Car-moderate 3D AP R40.

**Claim rule:** apply the pre-registered rule (EXPERIMENT_MATRIX v2.1 Q6). R3 must beat both R2 and C-feat. Stratified rows are labelled custom and are never used for selection.

The hardware/software report is preliminary. Confirm live GPU ownership, CUDA builds,
KITTI completeness, batch-16 memory and timing through G1/G2 before long training.
The official package pairing is documented by [PyTorch](https://pytorch.org/get-started/previous-versions/).
