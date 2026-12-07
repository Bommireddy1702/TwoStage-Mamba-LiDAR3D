# LION-Mamba64 + M1+

LiDAR-only 3D object detection on KITTI. The baseline uses the official
LION-Mamba64 implementation; the proposed model adds a geometry-conditioned
RoI refinement head. Baseline checks, geometry cues, sequence mixers, the
refinement head and fine-tuning launcher are implemented locally.
Persistent training metrics, atomic epoch checkpoints and fixed train-frame inspections
are implemented. CUDA validation and training remain pending.

**GPU machine: follow [`RUN_ON_GPU.md`](RUN_ON_GPU.md)** (GPU environment, G1, G2, R0, fine-tune
arms, evaluation, diagnostics).

## Local setup

```bash
scripts/setup_env.sh cpu
.venv-cpu/bin/python -m pytest tests/cpu -q
```

This creates a separate Conda prefix `.venv-cpu` with Python 3.10, PyTorch 2.1.0,
NumPy 1.23.5, pip 24.0 and CPU development dependencies. It refuses to overwrite an
unrecognized environment and can be rerun on its own prefix. Existing `.venv`
and Conda environments are preserved. If Conda is not on PATH, set `CONDA_EXE`
to its executable when running the script. No shell initialization is modified. The pinned pip supports this historical
PyTorch stack; the torch 2.1 ARM wheel has a known internal platform-tag mismatch
observed during setup. Native ARM execution is checked independently.

CPU tests require no CUDA or KITTI data. They support development and later
CPU-reference tests, not execution of the production LION detector. On the later
Linux NVIDIA machine, activate its intended environment and run
`scripts/setup_env.sh --check-cuda` for hardware/toolkit preflight. This does not
install or certify spconv, Mamba or the LION CUDA operators; GPU setup and G1/G2
validation follow when access is available. CUDA architecture targets come from
that machine's detected GPU capabilities, never a hard-coded assumed GPU.

## KITTI storage (on the GPU machine later)

Use the **KITTI object detection** dataset, not KITTI raw/odometry. Default raw
folder: `<project>/datasets/kitti/`. Change `configs/kitti.yaml` if GPU storage
is mounted elsewhere. Download from [KITTI](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)
and extract the labelled training portions:

```text
datasets/kitti/
└── training/
    ├── velodyne/    # 7,481 .bin point clouds
    ├── image_2/     # 7,481 left-camera .png files
    ├── calib/       # 7,481 calibration .txt files
    ├── label_2/     # 7,481 annotation .txt files
    └── planes/      # 7,481 road-plane .txt files (D7)
```

Road-plane download is linked in the [OpenPCDet instructions](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/GETTING_STARTED.md#kitti-dataset).
Images/calibration supply image dimensions, FOV filtering and KITTI evaluation;
images are not model features. The unlabelled `testing/` set, right images and
depth maps are not required for our train/validation experiments. The pinned
LION train/val lists are supplied by the submodule; no new random split is made.
No KITTI data is downloaded by our scripts.

From the project root, with the intended environment activated and folders populated:

```bash
python -m lion_m1plus.data.kitti verify
# After installing the pinned LION/OpenPCDet environment on the GPU machine:
python -m lion_m1plus.data.kitti prepare
```

Both commands accept `--root /path/to/kitti`; preparation also accepts
`--output /path/to/new_prepared_folder`. Defaults are raw `datasets/kitti` and
prepared `datasets/kitti_prepared`. Missing files produce a failed report, not
a successful placeholder. Verification checks the frame sets, numeric LiDAR,
PNG integrity, loader-compatible calibration/labels and road planes. A failed
or partial road-plane download cannot silently switch augmentation off.

Preparation uses a fresh output folder containing a link to raw `training/`,
copies of the pinned `ImageSets/train.txt` and `val.txt`, train/val info pickles,
`gt_database/`, `kitti_dbinfos_train.pkl` and `preparation.json` with split/artifact
hashes. It skips unlabelled test generation and refuses existing outputs.
Point the later training configuration's DATA_PATH at this prepared folder.
If preparation fails, inspect the partial output and choose a fresh output
folder for a retry; the script does not delete artifacts automatically.

## R0 baseline integration

`configs/arms/r0.yaml` selects the official pinned LION-Mamba64 source config.
The resolver merges its inherited dataset settings, points DATA_PATH at our
prepared dataset and sets effective batch16. It preserves the official model,
augmentation, LR0.003 and80-epoch recipe. No refinement head is attached to R0.
The project fixes seed666, uses FP32 and enables SyncBN for multi-GPU training.

A plan can be inspected now on the Mac without data, CUDA or file creation:

```bash
.venv-cpu/bin/python -m lion_m1plus.runs.baseline train --dry-run
```

After GPU setup, data preparation and explicit authorization for full training,
use the production environment's Python. The following commands are for later:

```bash
python -m lion_m1plus.runs.baseline train --gpus 1 --run-dir runs/r0_seed666
# Resume the same run, including its saved optimizer state:
python -m lion_m1plus.runs.baseline train --run-dir runs/r0_seed666 \
  --checkpoint runs/r0_seed666/output/R0/default/ckpt/checkpoint_epoch_40.pth
# Evaluate only the fixed final epoch, with official thresholds:
python -m lion_m1plus.runs.baseline evaluate --run-dir runs/r0_seed666 \
  --checkpoint runs/r0_seed666/output/R0/default/ckpt/checkpoint_epoch_80.pth
# Repeat evaluation with the pre-registered two-stage sensitivity thresholds:
python -m lion_m1plus.runs.baseline evaluate --run-dir runs/r0_seed666 \
  --checkpoint runs/r0_seed666/output/R0/default/ckpt/checkpoint_epoch_80.pth \
  --mode sensitivity
```

Training supports1/2/4/8/16 GPUs, subject to measured G1 feasibility; keep the same
GPU count on resume. Evaluation uses one GPU/batch1. `--prepared-root` overrides
data storage; `--lion-root` selects the pinned, built GPU-side LION checkout.
The launcher uses the first requested visible GPUs and passes total batch16
explicitly. No AMP flag is passed. Upstream training performs final-epoch-only
evaluation; independent evaluation also checks the checkpoint epoch and rejects
missing/extra/mismatched model weights.

Runs contain a resolved config and data/source manifest plus upstream logs,
checkpoints and predictions. Outputs live under the run folder, not in the
pinned source. Fresh training refuses an existing run folder; resume requires
its original config/data provenance. All80 epoch checkpoints are retained rather
than silently pruning older artifacts; include that storage cost in G1 planning.
Official and sensitivity evaluation configs/results are separated. GPU execution,
optimizer-registration and model numerics remain unvalidated until G1/G2; dry-run
and orchestration tests do not certify detector accuracy or successful training.

## Baseline smoke checks

The smoke checker is bounded to1–200 optimizer steps (default2), writes no
checkpoint and computes no AP. Its default batch16 checks the intended recipe;
other batches are explicitly labelled debug/feasibility-only. Start with16 when
the GPU is available; an OOM is a failed measurement, not a reason to silently
change the training recipe. This check currently targets one visible GPU.

```bash
# Safe to inspect on this Mac now:
.venv-cpu/bin/python -m lion_m1plus.envcheck.smoke --dry-run
# Later, in the completed GPU environment with prepared KITTI:
python -m lion_m1plus.envcheck.smoke --batch-size 16 --steps 2
# Opt-in pytest check, with real data:
KITTI_PREPARED_ROOT=/path/to/kitti_prepared python -m pytest tests/gpu -q
```

Use `--prepared-root`/`--lion-root` to override storage/build paths. The GPU test
also accepts `LION_GPU_ROOT`. Without CUDA, the CLI fails explicitly and pytest
skips; there is no CPU/MPS replacement for the production model.

Checks include finite FP32 loss/gradients, exact-once optimizer coverage,
forward/backward Mamba A/D updates, actual64-channel feature outputs and vector
strides, and correctly shaped finite prediction boxes/scores/labels. Prediction
checks use an unaugmented **training-split** frame, with no validation AP or model
selection. Empty predictions are legal for an untrained model. Reported CUDA
timings are unwarmed smoke timings, not the formal latency/throughput benchmark.

CPU tests run the real pinned optimizer on a tiny parameter-registration harness.
That validates optimizer bookkeeping, not Mamba scans or detector numerics. R0
keeps the official optimizer's two internal groups with the same LR; D16's
one-group fine-tuning requirement remains a separate implementation concern.

## Geometry cues

`lion_m1plus.models.cues.compute_cues` computes detached `(B*M,5)` values:
horizontal range/70.4, log-normalized original-point count, and predicted-class
anchor-relative dx/dy/dz. It preserves independent counts for overlapping boxes,
returns zero rows for padding, and does not clamp the count cue at1.

The production function is CUDA-only and uses the pinned real point-in-box op
with bounded one-box batches. Chunk sizes control memory, not semantics.
Pure-PyTorch CPU-reference code is isolated in `_cpu_ref/cues.py` for tests;
it is never an automatic model fallback. GPU parity cases cover both primitive
membership and full cue/chunk behavior. Actual CUDA parity, real-RoI checks and
cue runtime/memory measurements remain pending G2.

## Refinement sequence modules

`lion_m1plus.models.mixers.build_mixer(config)` accepts the MIXER mapping from
`configs/defaults_pending.yaml` and preserves `(N,T,64)` tokens. Variants are
plain bidirectional SSM, M1+ delta/B conditioning, cue-feature injection, and an
optional token-wise MLP. M1+ uses detached cues and zero-initialized offsets;
`copy_common_weights` aligns common tensors across the SSM controls.

Production SSMs require CUDA. Test-only scan/mixer stand-ins are isolated under
`_cpu_ref/ssm.py`; CPU-reference checks cover equivalence, gradients and parameter
counts. `tests/gpu/test_ssm_parity.py` compares the reference recurrence and full
mixers against real CUDA forward/backward, plus the core against pinned fused
Mamba. These tests require the LION-vendored Mamba installation. Actual CUDA
parity remains pending G2.

## RoI pooling and complete refinement head

`models.pooling.RoIGridPool` uses x-fastest canonical grids, xyz vector strides
and the pinned CUDA voxel-query/pooling modules. It checks actual source widths,
sorts sparse rows by frame and keeps padded/out-of-range queries safe. Source
widths are64 despite LION's declared128; three32-channel pools produce96 feature
channels per token, followed by Linear(96,64)+LayerNorm, the selected mixer, mean/max
aggregation and separate confidence/box branches.

`models.integration.refinement_model_config(baseline_config, lion_root, mixer)`
composes a MODEL mapping for R2/R3/C-feat/optional R1-tok. Call `register_models()`
before OpenPCDet's build_network. The registered `LIONVoxelRCNN` inherits the
sum of dense/refinement losses and uses `LIONVoxelRCNNHead` with the original
Voxel R-CNN sampler, canonical box decoder and IoU-guided BCE/regression/corner
losses. Predicted class labels remain aligned; stage-1 confidence is not
multiplied into the final score. Padded proposals are removed before final NMS.

No upstream source is edited. CPU-reference tests use the pinned pure-PyTorch
pool/loss/decoder methods with explicit CUDA stand-ins; they do not certify CUDA
IoU/NMS or a full detector pass. `tests/gpu/test_pooling_head.py` covers real
query/pooling forward/backward parity and bounded synthetic head training,
decoding and post-processing. These tests need the completed CUDA environment,
not a KITTI download. Actual execution and accuracy remain unmeasured. The MODEL
composer alone does not establish a training schedule; use the shared launcher
below for resolved arm configs and checkpoint provenance.

## Fine-tuning arms and checkpoint transfer

`configs/arms/fine_tune.yaml` selects R0-ft, R2, R3, C-feat and optional R1-tok.
Every arm reads the same `FINE_TUNE` policy in `configs/defaults_pending.yaml`:
peak LR0.0009, factor0.3, batch16, FP32, all weights trainable, one parameter
group, fresh pinned one-cycle and no separate warm-up. `NUM_EPOCHS` remains null;
set it **once from G1** for all arms. There is no per-arm LR/epoch override.

Inspect any arm now without creating a run or requiring R0/data/CUDA:

```bash
.venv-cpu/bin/python -m lion_m1plus.runs.finetune train --arm R3 --dry-run
```

A dry run reports unresolved policy fields and does not certify GPU/data/R0
readiness. After GPU/data/G1/G2 checks and training authorization, for example:

```bash
python -m lion_m1plus.runs.finetune train --arm R0-ft --r0-run-dir runs/r0_seed666
python -m lion_m1plus.runs.finetune train --arm R3 --r0-run-dir runs/r0_seed666
```

Each command launches only the selected arm. Fresh runs use a new
`runs/<arm>_seed666` folder (override with `--run-dir`); initialization requires
R0's final epoch80 inside its original run, with the official config and matching
prepared-artifact/split identity. `--r0-checkpoint` overrides its default location.
Every stage-1 key, shape and dtype must match; no R0 optimizer state is reused.
New heads use fixed-seed initialization. A canonical R2 head explicitly aligns
all arms' shared skeleton tensors and R2/R3/C-feat's common SSM tensors; M1+
and C-feat retain zero adapters. Training RNG streams reset after construction.

Phase2 uses a single-group Adam adapter with upstream beta2=0.99 and decoupled
weight decay0.01, retaining upstream `_no_weight_decay` flags for SSM state
parameters and decay on BN. The pinned scheduler sets LR/momentum directly.
R0's original optimizer is unchanged. One-cycle starts at0.00009 and follows
the original cosine endpoint rule; its initial upslope is not a separate warm-up.

Resume with `train --arm ... --checkpoint ...` using a completed
`checkpoint_epoch_N.pth` inside the same run. Evaluation uses `evaluate` and an
explicit checkpoint from exactly the fixed final fine-tune epoch, on one GPU.
R0-ft additionally supports `--mode sensitivity`; two-stage arms use their
registered post-processing. Resume preserves the training GPU count. Config,
code fingerprint, prepared-artifact hashes, run identity and Adam state are
checked; training configs are preserved during evaluation. Automatic checkpoint
selection is disabled. Mid-epoch `latest_model.pth` is not a supported resume.

Runs contain the resolved config, `run.json`, `initialization.json` and upstream
outputs. Checkpoints are bound to the manifest digest. These numerical-state
resume checks do **not** guarantee bitwise replay of stochastic augmentation or
dropout: upstream checkpoints omit RNG/worker state. That limitation also applies
to the baseline workflow. Actual CUDA training, memory/throughput and accuracy
remain pending; CPU optimizer/update tests are not a full detector execution.

## Layout

- `external/LION/`: upstream source pinned to `f7cbdf97e805de3d6beff5f1995e45926680ad4f`.
- `lion_m1plus/`: model extensions, data checks, evaluation and diagnostics.
- `configs/`: baseline recipe and shared refinement defaults.
- `scripts/` and `patches/`: development tools and future upstream integration.
- `tests/cpu/` and `tests/gpu/`: foundation/reference tests and future CUDA checks.
- `AGENT_SHARED_MEMORY.md`: the single ongoing progress record.

Keep datasets, generated infos, checkpoints and run outputs outside version
control. Preserve the pinned upstream source; integrate extensions separately.
Current development is local only. Historical planning and review records are
retained in `docs/`, `debate/` and `coordination/`. The optional GitHub watcher
scripts are inactive; see `AGENTS.md` for coordination rules.
