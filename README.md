# MambaRefine3D

**Two-stage Mamba refinement for LiDAR-based 3D object detection on KITTI.**

MambaRefine3D extends [LION](https://github.com/happinesslz/LION), a state-of-the-art one-stage LiDAR detector built on linear-time Mamba (state-space) operators, with a **second-stage RoI refinement head**. Every first-stage box is taken a second look at: 3D voxel features are pooled over the whole box and passed through a **bidirectional Mamba** sequence model that predicts precise box corrections and an IoU-aware confidence score. A set of **geometric cues** (object range, point density and box size) steers the Mamba scan, so the refiner adapts to how far away and how densely observed each object is.

**[Live demo](https://3d-object-detection-iiti.vercel.app)**

---

## Highlights

- **Two-stage refinement on a Mamba backbone.** A Voxel R-CNN-style second stage, rebuilt around a bidirectional selective-scan (Mamba) mixer instead of attention or MLPs.
- **Geometry-conditioned scanning.** Range, point-density and size cues modulate the Mamba step size (Δ) and input matrix (B) directly inside the scan, with zero-initialised adapters for a stable start.
- **Consistent gains on every class.** +4.16 3D mAP (Moderate, R40) over the LION-Mamba-64 baseline on KITTI val, with improvements on Car, Pedestrian and Cyclist.
- **Class-wise scoring.** A zero-cost scoring scheme that keeps the best-suited confidence for each class, found through a detailed per-detection score analysis.
- **Lightweight.** The full second stage adds only ~0.48 M parameters (about 6.7%) to the 7.2 M-parameter baseline.
- **Clean, reproducible engineering.** LION is used as a pinned, unmodified submodule; all extensions are registered from outside its source tree. Runs record config, code and dataset hashes, and CPU reference tests cover the core modules.

---

## Architecture

```
LiDAR point cloud
      │
      ▼
┌──────────────────────────────────────────────┐
│ Stage 1: LION-Mamba-64 (one-stage detector)  │
│ dynamic voxel VFE → LION 3D Mamba backbone   │
│ → BEV backbone → anchor head → proposals     │
└──────────────────────────────────────────────┘
      │  top-100 proposals per frame
      ▼
┌──────────────────────────────────────────────┐
│ Stage 2: MambaRefine head                    │
│ 1. RoI grid pooling: 6×6×6 = 216 points/box  │
│    from multi-scale voxel features           │
│    (x_conv2/3/4 → 96 ch) → Linear + LN → 64  │
│ 2. 2× bidirectional Mamba blocks over the    │
│    216 tokens, with geometric cues           │
│    (range, density, size) steering Δ and B   │
│ 3. mean + max aggregation → FC heads         │
│    → box residuals + IoU-aware confidence    │
└──────────────────────────────────────────────┘
      │
      ▼
Refined 3D boxes (Car, Pedestrian, Cyclist)
```

### Geometric cues

| Cue | Definition |
|---|---|
| Range | ground distance of the box centre / 70.4 m |
| Point density | log(1 + points inside the rotated box), normalised |
| Size | box length, width and height relative to the class anchor |

The cues pass through small networks (φ, ψ) that shift Δ and B for each box, separately for the forward and backward scan directions, adding only 20.5 K parameters.

---

## Results

KITTI val (3,769 frames), 3D AP R40, Moderate difficulty. All models are trained from scratch with an identical recipe, seed and data pipeline.

| Model | Car | Pedestrian | Cyclist | mAP |
|---|---|---|---|---|
| LION-Mamba-64 (baseline) | 80.40 | 60.72 | 65.60 | 68.91 |
| + Mamba refinement head | 82.83 | 55.15 | 73.44 | 70.47 |
| + geometric cues | 83.03 | 54.72 | 74.23 | 70.66 |
| **+ class-wise scoring (MambaRefine3D)** | **83.03** | **61.94** | **74.23** | **73.07** |

The gain is consistent across both halves of the validation split (+4.19 and +4.10 mAP).

---

## Repository layout

```
MambaRefine3D/
├── external/LION/          # pinned LION source (submodule, commit f7cbdf97)
├── lion_m1plus/
│   ├── models/             # detector, RoI head, pooling, Mamba mixers, cues
│   ├── runs/               # training / evaluation launchers (R0 baseline, R3)
│   ├── data/               # KITTI verification and preparation
│   ├── eval/               # evaluation and result tables
│   ├── diagnostics/        # inspection and loss-curve tools
│   └── envcheck/           # GPU environment and smoke checks
├── configs/                # baseline recipe and refinement-head settings
├── scripts/                # environment setup and analysis scripts
└── tests/                  # CPU reference tests and GPU parity tests
```

Key files:

| File | Purpose |
|---|---|
| `lion_m1plus/models/detector.py` | `LIONVoxelRCNN`: LION stage 1 + refinement stage 2 |
| `lion_m1plus/models/roi_head.py` | `LIONVoxelRCNNHead`: pooling → Mamba → prediction heads |
| `lion_m1plus/models/pooling.py` | 6×6×6 RoI grid pooling over multi-scale voxel features |
| `lion_m1plus/models/ssm.py` | bidirectional RoI Mamba block with cue conditioning |
| `lion_m1plus/models/mixers.py` | mixer variants (plain SSM, cue-conditioned SSM, and more) |
| `lion_m1plus/models/cues.py` | range, point-density and size cue computation |

---

## Getting started

### Requirements

- Linux with an NVIDIA GPU (trained on a single RTX A6000, 48 GB)
- Python 3.10, PyTorch with CUDA, spconv, and the Mamba CUDA operators shipped with LION

```bash
git clone --recursive https://github.com/Bommireddy1702/MambaRefine3D.git
cd MambaRefine3D
git submodule update --init          # pinned LION source
scripts/setup_gpu_env.sh             # GPU environment
scripts/setup_env.sh --check-cuda    # hardware / toolkit check
```

CPU-only development environment and tests:

```bash
scripts/setup_env.sh cpu
.venv-cpu/bin/python -m pytest tests/cpu -q
```

### Data

Download the [KITTI 3D object detection dataset](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) and the road planes (see the [OpenPCDet guide](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/GETTING_STARTED.md#kitti-dataset)):

```text
datasets/kitti/training/
├── velodyne/   ├── image_2/   ├── calib/   ├── label_2/   └── planes/
```

```bash
python -m lion_m1plus.data.kitti verify
python -m lion_m1plus.data.kitti prepare
```

The standard LION train/val split (3,712 / 3,769 frames) is used.

### Training

```bash
# Baseline: LION-Mamba-64
python -m lion_m1plus.runs.baseline train --gpus 1 --run-dir runs/r0_seed666

# MambaRefine3D (refinement head + geometric cues)
python -m lion_m1plus.runs.r3 train --run-dir runs/r3_scratch_seed666
```

Recipe: 80 epochs, batch size 8, Adam one-cycle with peak LR 0.0015, weight decay 0.01, FP32, seed 666. Any run can be inspected first with `--dry-run`.

### Evaluation

```bash
python -m lion_m1plus.runs.r3 evaluate --run-dir runs/r3_scratch_seed666 \
  --checkpoint runs/r3_scratch_seed666/output/R3/default/ckpt/checkpoint_epoch_80.pth
```

---

## Acknowledgements

This work builds on these excellent open-source projects:

- [LION](https://github.com/happinesslz/LION): linear group RNN backbone for 3D object detection (NeurIPS 2024)
- [OpenPCDet](https://github.com/open-mmlab/OpenPCDet): 3D detection framework
- [Voxel R-CNN](https://github.com/djiajunustc/Voxel-R-CNN): two-stage voxel refinement design
- [Mamba](https://github.com/state-spaces/mamba): selective state-space models

## Authors

B.Tech Project, IIT Indore

- Bommireddy Varun Kumar Reddy
- Dusa Chetan
- Konduru Aditya

## License

This project is released under the Apache 2.0 License, consistent with LION and OpenPCDet.
