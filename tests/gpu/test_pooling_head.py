"""G2: real voxel-query/pooling parity and bounded synthetic refinement-head checks."""
from copy import deepcopy
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lion_m1plus.models.pooling import RoIGridPool
from lion_m1plus._cpu_ref.pooling import voxel_query_ref


@pytest.fixture
def cuda_pool():
    if not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA unavailable; pooling/head production paths not tested")
    from pcdet.ops.pointnet2.pointnet2_stack import voxel_query_utils, voxel_pool_modules
    from pcdet.models.roi_heads import roi_head_template
    from lion_m1plus.data.kitti import ROOT
    for module, relative in (
        (voxel_query_utils, "ops/pointnet2/pointnet2_stack/voxel_query_utils.py"),
        (voxel_pool_modules, "ops/pointnet2/pointnet2_stack/voxel_pool_modules.py"),
        (roi_head_template, "models/roi_heads/roi_head_template.py"),
    ):
        installed = Path(inspect.getfile(module))
        pinned = ROOT / "external/LION/pcdet" / relative
        assert installed.read_text() == pinned.read_text(), "G2 requires the pinned LION/OpenPCDet source"
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield voxel_query_utils.voxel_query
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


@pytest.mark.parametrize("nsample", [2, 4])
def test_voxel_query_reference_exact_cuda_indices(cuda_pool, nsample):
    xyz = torch.tensor([[2., 0., 0.], [1., 0., 0.], [0., 0., 0.], [9., 0., 0.]])
    mapping = torch.full((2, 2, 2, 3), -1, dtype=torch.int32)
    mapping[0, 0, 0] = torch.tensor([0, 1, 2], dtype=torch.int32)
    mapping[1, 0, 0, 0] = 3
    coords = torch.tensor([[0, 0, 0, 1], [0, 0, 0, -1], [1, 0, 0, 0]], dtype=torch.int32)
    centers = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
    expected = voxel_query_ref([1, 1, 1], 2., nsample, xyz, centers, coords, mapping)
    actual = cuda_pool([1, 1, 1], 2., nsample, xyz.cuda(), centers.cuda(), coords.cuda(), mapping.cuda())
    for ref, real in zip(expected, actual):
        assert torch.equal(ref, real.cpu())


@pytest.mark.parametrize("stride", [[1, 1, 4], [1, 1, 8], [1, 1, 16]])
@pytest.mark.parametrize("missing_frame", [False, True])
def test_pool_reference_output_and_feature_gradient(cuda_pool, ref_pool_type, refinement_config, stride, missing_frame):
    cfg = deepcopy(refinement_config.ROI_HEAD.ROI_GRID_POOL)
    cfg.FEATURES_SOURCE = ["x_conv2"]
    reference = ref_pool_type(cfg, {"x_conv2": 64}, [.2, .2, .1], [0., 0., 0., 1.2, 1., 4.]).eval()
    production = RoIGridPool(cfg, {"x_conv2": 64}, [.2, .2, .1], [0., 0., 0., 1.2, 1., 4.]).cuda().eval()
    production.load_state_dict(reference.state_dict(), strict=True)
    indices = torch.tensor([[1, 0, 1, 1], [0, 0, 1, 1], [1, 0, 1, 2], [0, 0, 1, 2]], dtype=torch.int32)
    if missing_frame:
        indices = indices[indices[:, 0] == 0]
    features = torch.randn(len(indices), 64, requires_grad=True)
    gpu_features = features.detach().cuda().requires_grad_()
    rois = torch.tensor([[[.3, .3, .2, .4, .4, .4, .2], [-.1, .3, .2, .01, .01, .01, 0.]]] * 2)
    cpu = dict(batch_size=2, rois=rois, multi_scale_3d_strides={"x_conv2": stride},
        multi_scale_3d_features={"x_conv2": SimpleNamespace(indices=indices, features=features,
            spatial_shape=(3, 5, 6), batch_size=2)})
    gpu = dict(cpu, rois=rois.cuda(), multi_scale_3d_features={"x_conv2": SimpleNamespace(
        indices=indices.cuda(), features=gpu_features, spatial_shape=(3, 5, 6), batch_size=2)})
    expected, ref_empty = reference(cpu, return_empty=True)
    actual, real_empty = production(gpu, return_empty=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(real_empty.cpu(), ref_empty, rtol=0, atol=0)
    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(gpu_features.grad.cpu(), features.grad, rtol=3e-4, atol=3e-4)
    for (_, ref), (_, real) in zip(reference.named_parameters(), production.named_parameters()):
        torch.testing.assert_close(real.grad.cpu(), ref.grad, rtol=3e-4, atol=3e-4)


def test_head_real_cuda_train_decode_and_padding(cuda_pool, refinement_config):
    from lion_m1plus.models.integration import register_models
    from lion_m1plus.models.roi_head import LIONVoxelRCNNHead
    from lion_m1plus.models.detector import LIONVoxelRCNN
    register_models()
    cfg = deepcopy(refinement_config)
    cfg.ROI_HEAD.TARGET_CONFIG.ROI_PER_IMAGE = 4  # bounded synthetic plumbing, not a training recipe
    head = LIONVoxelRCNNHead({s: 128 for s in cfg.ROI_HEAD.INPUT_CHANNELS}, cfg.ROI_HEAD,
        [0., 0., 0., 1.2, 1., 4.], [.2, .2, .1]).cuda().train()
    from lion_m1plus.runs.checkpoints import initialize_head
    from lion_m1plus.runs.optim import build_optimizer
    initialize_head(head, 666)
    optimizer = build_optimizer(head, SimpleNamespace(OPTIMIZER="adam_onecycle", LR=.0009,
                                                     DIV_FACTOR=10, WEIGHT_DECAY=.01))
    assert len(optimizer.param_groups) == 1 and not optimizer.state
    rois = torch.tensor([[[.3, .3, .2, .4, .4, .4, .2], [.5, .3, .2, .4, .4, .4, 0.],
                          [.3, .5, .2, .4, .4, .4, 0.], [0., 0., 0., 0., 0., 0., 0.]]] * 2, device="cuda")
    features = {}
    for source in cfg.ROI_HEAD.INPUT_CHANNELS:
        features[source] = SimpleNamespace(features=torch.randn(4, 64, device="cuda", requires_grad=True),
            indices=torch.tensor([[1, 0, 1, 1], [0, 0, 1, 1], [1, 0, 1, 2], [0, 0, 1, 2]], dtype=torch.int32, device="cuda"),
            spatial_shape=(3, 5, 6), batch_size=2)
    original = dict(batch_size=2, rois=rois, roi_labels=torch.tensor([[1, 2, 3, 1]] * 2, device="cuda"),
        roi_scores=torch.tensor([[.01, .02, .03, 0.]] * 2, device="cuda"),
        points=torch.tensor([[0., .3, .3, .2, 1.], [1., .3, .3, .2, 1.]], device="cuda"),
        gt_boxes=torch.cat((rois[:, :1], torch.ones(2, 1, 1, device="cuda")), dim=-1),
        multi_scale_3d_features=features,
        multi_scale_3d_strides={"x_conv2": [1, 1, 4], "x_conv3": [1, 1, 8], "x_conv4": [1, 1, 16]})
    head(dict(original))
    loss, _ = head.get_loss()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    before = head.cls_pred.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, head.cls_pred.weight.detach())
    head.eval()
    with torch.no_grad():
        head.reg_pred.weight.zero_()
        head.reg_pred.bias.zero_()
        head.cls_pred.weight.zero_()
        head.cls_pred.bias.zero_()
        output = head(dict(original))
    torch.testing.assert_close(output["batch_box_preds"], rois, rtol=1e-5, atol=1e-5)
    output["batch_cls_preds"][:, -1] = 100.
    detector = LIONVoxelRCNN.__new__(LIONVoxelRCNN)
    torch.nn.Module.__init__(detector)
    detector.model_cfg, detector.num_class = cfg, 3
    predictions, recall = detector.post_processing(output)
    assert recall["gt"] == 2
    for prediction in predictions:
        assert (prediction["pred_boxes"][:, 3:6] > 0).all()
        torch.testing.assert_close(prediction["pred_scores"], torch.full_like(prediction["pred_scores"], .5))
        assert ((prediction["pred_labels"] >= 1) & (prediction["pred_labels"] <= 3)).all()
    output["roi_valid_mask"].fill_(False)
    assert all(len(p["pred_boxes"]) == 0 for p in detector.post_processing(output)[0])
