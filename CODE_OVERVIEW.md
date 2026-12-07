# Two-Stage Mamba Refinement for LiDAR 3D Detection - code

B.Tech project, IIT Indore. Bommireddy Varun Kumar Reddy, Dusa Chetan, Konduru Aditya.

Built on the official LION code (https://github.com/happinesslz/LION), pinned to commit
f7cbdf97 (see LION_COMMIT.txt). LION itself is not included; clone it into external/LION.

| Folder | What it contains |
|---|---|
| `lion_m1plus/models/` | Our refinement stage: `pooling.py` (6x6x6 RoI grid + voxel-query pooling with per-axis strides), `ssm.py` (bidirectional Mamba block, cue-shifted delta and B), `mixers.py` (plain / cue-conditioned mixers), `cues.py` (5 geometry cues), `roi_head.py` (full head: embedding, mixer, mean-max, FC, score + residuals), `integration.py`, `detector.py` |
| `lion_m1plus/` (other) | training launcher, monitoring, diagnostics, evaluation helpers |
| `tests/` | CPU and GPU tests (pooling vs brute force, SSM parity with LION's Mamba, zero-init R3 == R2, cues) |
| `configs/runs/` | exact configs used for R0, R2, R3 |
| `configs/` | dataset, evaluation and monitoring settings |
| `scripts/setup/` | environment setup and GPU checks |
| `scripts/training/` | from-scratch training of R2/R3, preflight, test-split inference |
| `scripts/analysis/` | bypass, score fusion, pedestrian routing (R2*/R3*), attribution, stratified AP, report tables |
| `webapp/` | web demo (FastAPI backend + JS frontend, Vercel config); model outputs and KITTI samples not included |

Model names: R0 = LION-Mamba-64 baseline, R2 = + Mamba RoI refiner, R3 = + geometry cues,
R2*/R3* = pedestrian outputs taken from stage 1 (evaluation only, `scripts/analysis/routed_star.py`).

Not included (too large or not code): KITTI data, checkpoints, prediction files, result exports.
