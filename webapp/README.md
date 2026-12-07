# LION + M1+ web app

A research dashboard plus a 3D detection demo for one KITTI frame.

- **Research** (`#overview`): the previous and new architecture, the two drawbacks, how M1+ works, the experiment design and the references.
- **Results** (`#results`): R0, R2, R3, R2★, R3★ from `data/results.json`. Rebuild it from the exported result files with `.venv/bin/python tools/build_results.py` (every value is read from those files).
- **Try detection** (`#detect`): upload a LiDAR `.bin` (required), plus a camera image, calibration file and optional ground-truth label. Boxes are shown three ways:
  - in a 3D point-cloud viewer;
  - projected onto the camera image;
  - in bird's-eye view.

  A table lists each box with its 3D IoU against ground truth.

## Run on localhost

```bash
cd ~/Documents/LION_M1plus_webapp
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn backend.app:app --port 8000
# open http://127.0.0.1:8000
```

To check the interface with the synthetic test frame, which is not model output:

```bash
LMP_ENABLE_FIXTURE=1 .venv/bin/uvicorn backend.app:app --port 8000
```

Run the tests with `.venv/bin/python -m pytest -q tests`.

## Inference engines (`LMP_ENGINE`)

| Engine | Needs | Status |
|---|---|---|
| `precomputed` | `precomputed/<R0,R2,R3>/result.pkl` from the official epoch-80 evaluation | Works on any machine. Serves the **real** model predictions for KITTI val frames, looked up by frame id. |
| `gpu` | NVIDIA GPU with the pinned LION/OpenPCDet CUDA stack, and `server_models.yaml` | Written, not yet run on the server. Verify it there against `result.pkl` first. |
| `cpu` | Weights plus code only, no GPU | **Next step.** Replace the CUDA-only parts (spconv, the Mamba scan kernel, the RoI voxel query, rotated NMS) with plain PyTorch, then check it against `result.pkl`. |
| `fixture` | nothing | A synthetic interface test. It is labelled everywhere as not model output. |

For inference you need only **weights + code + the input frame**. The KITTI dataset is not needed.

## Before deleting anything on the GPU server, copy these to the Mac

1. The `checkpoint_epoch_80.pth` files for R0, R3, and later R2. Also copy any +20-run final checkpoints.
2. Each run's `cfgs/*.yaml`, `initialization.json` and run manifest.
3. Each run's evaluation output: `result.pkl` and `prediction_binding.json` for epoch 80. These feed the `precomputed` engine and are the reference for checking the CPU engine.
4. `~/varun_btp_r3_builder/results/` (already copied), and the R2 results when they exist.
5. The builder repo, so all local commits (`build/T16-*`, `3f96386`, …) are pushed or bundled with `git bundle create lion.bundle --all`.
6. 20 to 50 KITTI val frames (`velodyne`, `image_2`, `calib`, `label_2`) for demos and CPU-engine tests. Keep them private: the KITTI licence does not allow redistributing the data.
7. A `sha256sum` list of everything above. Check it after copying, before deleting.
