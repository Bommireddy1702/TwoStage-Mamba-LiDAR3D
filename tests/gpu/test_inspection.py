"""G2: production detector inspection and checkpoint serialization; no training or val AP."""
import json
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize('arm', ['R0', 'R3'])
def test_fixed_train_inspection_real_cuda(tmp_path, monkeypatch, arm):
    if not torch.cuda.is_available():
        pytest.skip('NVIDIA CUDA unavailable; full detector inspection was not tested')
    prepared = os.environ.get('KITTI_PREPARED_ROOT')
    if not prepared:
        pytest.skip('Prepared full KITTI is required for real detector inspection')
    from lion_m1plus.data.kitti import ROOT
    from lion_m1plus.runs import baseline, finetune
    lion = ROOT / 'external/LION'
    baseline.verify_source(lion)
    baseline.verify_prepared(Path(prepared), lion / 'data/kitti/ImageSets')
    monkeypatch.syspath_prepend(str(lion))
    monkeypatch.syspath_prepend(str(lion / 'tools'))
    from easydict import EasyDict
    from pcdet.models import build_network
    from lion_m1plus.models.integration import register_models
    from lion_m1plus.runs.probes import TrainInspection
    from lion_m1plus.runs.monitoring import atomic_checkpoint
    register_models()
    config = (baseline.resolve_config(lion, Path(prepared))[0] if arm == 'R0'
              else finetune.resolve_config(arm, lion, Path(prepared))[0])
    inspection = TrainInspection(tmp_path, config, dict(FRAMES=3, SEED=666, PLOT_MAX_POINTS=5000))
    model = build_network(EasyDict(config['MODEL']), num_class=3, dataset=inspection._dataset()).cuda().train()
    before = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
    checkpoint = tmp_path / 'untrained_test_snapshot.pth'
    atomic_checkpoint(checkpoint, dict(epoch=0, model_state=before))
    rng = torch.cuda.get_rng_state().clone()
    directory = tmp_path / inspection.capture(model, checkpoint, 0, 0)
    assert torch.equal(rng, torch.cuda.get_rng_state()) and model.training
    assert not model._forward_hooks and not model._forward_pre_hooks
    for name, value in model.state_dict().items():
        assert torch.equal(before[name], value.cpu()), name
    report = json.loads((directory / 'predictions.json').read_text())
    assert report['split'] == 'train' and len(report['frames']) == 3
    assert len(list(directory.glob('*.png'))) == 3
    assert (directory / 'diagnostics/index.json').is_file()


@pytest.mark.xfail(strict=True, reason=(
    "D19 (16 Nov 2026): exactly identical boxes are a degenerate case of the official rotate_iou "
    "polygon clipping; it reproduces in Numba's CPU simulator, so it is an algorithm edge case, not the "
    "compiler. Realistic boxes match the exact reference (max diff 6.9e-7, no threshold flips). "
    "Official evaluator kept unchanged; see test_official_numba_rotate_iou_near_identical_real_cuda."))
def test_official_numba_rotate_iou_real_cuda(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip('NVIDIA CUDA unavailable; official evaluator CUDA compilation was not tested')
    import numpy as np
    from lion_m1plus.data.kitti import ROOT
    monkeypatch.syspath_prepend(str(ROOT / 'external/LION'))
    from pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou import rotate_iou_gpu_eval
    boxes = np.array([[0.,0.,4.,2.,.3],[100.,100.,4.,2.,.3]],dtype=np.float32)
    overlap = rotate_iou_gpu_eval(boxes, boxes)
    np.testing.assert_allclose(overlap, np.eye(2), atol=1e-5)


def test_official_numba_rotate_iou_near_identical_real_cuda(monkeypatch):
    """D19 gate: 0.01 mm offsets (realistic near-matches) and a known 0.6 overlap must be exact."""
    if not torch.cuda.is_available():
        pytest.skip('NVIDIA CUDA unavailable; official evaluator CUDA compilation was not tested')
    import math
    import numpy as np
    from lion_m1plus.data.kitti import ROOT
    monkeypatch.syspath_prepend(str(ROOT / 'external/LION'))
    from pcdet.datasets.kitti.kitti_object_eval_python.rotate_iou import rotate_iou_gpu_eval
    angles = np.array([0, .1, .3, 1, math.pi / 2, -math.pi / 2], dtype=np.float32)
    boxes = np.column_stack([np.zeros((6, 2)), np.full(6, 4), np.full(6, 2), angles]).astype(np.float32)
    near = boxes.copy()
    near[:, :2] += 1e-5  # 0.01 mm
    overlap = rotate_iou_gpu_eval(boxes, near)
    np.testing.assert_allclose(np.diag(overlap), 1, atol=1e-4)
    shifted = boxes.copy()
    shifted[:, 0] += np.cos(angles)
    shifted[:, 1] -= np.sin(angles)
    np.testing.assert_allclose(np.diag(rotate_iou_gpu_eval(boxes, shifted)), .6, atol=1e-5)
