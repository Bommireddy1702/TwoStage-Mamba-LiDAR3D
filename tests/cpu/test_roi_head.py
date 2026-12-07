"""Head plumbing with real pinned math and explicit test-only CUDA stand-ins."""
from copy import deepcopy
from types import SimpleNamespace
import sys

import pytest
import torch
from torch import nn

from lion_m1plus.models.integration import refinement_model_config, register_models
from lion_m1plus.models.mixers import copy_common_weights
from lion_m1plus.runs.baseline import resolve_config
from lion_m1plus.data.kitti import ROOT


def small_config(config, name="m1plus"):
    cfg = deepcopy(config)
    roi = cfg.ROI_HEAD
    roi.MIXER.update(NAME=name, D_MODEL=8, D_STATE=3, DT_RANK=1, CUE_HIDDEN_DIM=4)
    roi.ROI_GRID_POOL.GRID_SIZE = 2
    for layer in roi.ROI_GRID_POOL.POOL_LAYERS.values():
        layer.QUERY_RANGES = [[1, 1, 1]]
        layer.POOL_RADIUS = [2.]
    roi.TARGET_CONFIG.ROI_PER_IMAGE = 4
    roi.HEAD.FC_LAYOUT.update(SHARED=[16, 12], CLS=[8], REG=[10])
    roi.HEAD.DP_RATIO = 0.
    return cfg


def make_head(classes, config):
    # Wrong inherited metadata deliberately supplied: explicit verified64 must win.
    return classes.head({s: 128 for s in config.ROI_HEAD.INPUT_CHANNELS}, config.ROI_HEAD,
        [0., 0., 0., 2., 2., 2.], [1., 1., .25])


def data_batch():
    rois = torch.tensor([[[.5, .5, .5, .5, .5, .5, .2], [.6, .5, .5, .5, .5, .5, 0.],
                          [.5, .6, .5, .5, .5, .5, 0.], [0., 0., 0., 0., 0., 0., 0.]]] * 2)
    features = {}
    for source in ("x_conv2", "x_conv3", "x_conv4"):
        features[source] = SimpleNamespace(features=torch.randn(4, 64, requires_grad=True),
            indices=torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1], [0, 0, 0, 1]], dtype=torch.int32),
            spatial_shape=(2, 2, 2), batch_size=2)
    gt = torch.cat((rois[:, :1].clone(), torch.ones(2, 1, 1)), dim=-1)
    return dict(batch_size=2, frame_id=["000001", "000002"], rois=rois,
        roi_labels=torch.tensor([[1, 2, 3, 1]] * 2), roi_scores=torch.tensor([[.01, .02, .03, 0.]] * 2),
        points=torch.tensor([[0., .5, .5, .5, 1.], [1., .5, .5, .5, 1.]]), gt_boxes=gt,
        multi_scale_3d_features=features,
        multi_scale_3d_strides={"x_conv2": [1, 1, 4], "x_conv3": [1, 1, 8], "x_conv4": [1, 1, 16]})


def test_model_config_preserves_baseline_and_inherits_targets_losses():
    baseline, _ = resolve_config(ROOT / "external/LION", ROOT / "datasets/kitti_prepared")
    original = deepcopy(baseline)
    model = refinement_model_config(baseline)
    assert baseline == original
    for key in ("VFE", "BACKBONE_3D", "MAP_TO_BEV", "BACKBONE_2D", "DENSE_HEAD"):
        assert model[key] == baseline["MODEL"][key]
    assert model["ROI_HEAD"]["INPUT_CHANNELS"] == {s: 64 for s in ("x_conv2", "x_conv3", "x_conv4")}
    assert model["ROI_HEAD"]["TARGET_CONFIG"]["CLS_SCORE_TYPE"] == "roi_iou"
    assert model["ROI_HEAD"]["TARGET_CONFIG"]["CLS_FG_THRESH"] == .75
    assert model["POST_PROCESSING"]["NMS_CONFIG"]["NMS_THRESH"] == .1
    assert "OPTIMIZATION" not in model  # model construction is not a fine-tuning launcher
    with pytest.raises(ValueError, match="Unknown"):
        refinement_model_config(baseline, mixer="other")


def test_training_samples_all_three_fields_and_includes_real_roi_losses(cpu_head_classes, refinement_config):
    torch.manual_seed(12)
    config = small_config(refinement_config)
    head = make_head(cpu_head_classes, config).train()
    data = data_batch()
    # Fixture overlaps replace CUDA IoU only; the real target sampler, labels and losses run.
    head.proposal_target_layer.get_max_iou_with_same_class = lambda rois, **kw: (
        torch.tensor([.9, .5, .1, 0.]), torch.zeros(4, dtype=torch.int64))
    head(data)
    targets = head.forward_ret_dict
    for key in ("rois", "roi_labels", "roi_scores"):
        torch.testing.assert_close(data[key], targets[key])
    assert data["rcnn_cls"].shape == (8, 1) and data["rcnn_reg"].shape == (8, 7)
    # Scores still encode class identity after the actual random resampling.
    valid = data["roi_valid_mask"]
    torch.testing.assert_close(data["roi_scores"][valid], data["roi_labels"][valid].float() * .01)
    expected_targets = ((targets["gt_iou_of_rois"] - .25) / .5).clamp(0, 1)
    torch.testing.assert_close(targets["rcnn_cls_labels"], expected_targets)
    detector = cpu_head_classes.detector.__new__(cpu_head_classes.detector)
    nn.Module.__init__(detector)
    dense_parameter = nn.Parameter(torch.tensor(2.))
    detector.dense_head = SimpleNamespace(get_loss=lambda: (dense_parameter.square(), {}))
    detector.roi_head, detector.backbone_3d = head, nn.Identity()
    loss, metrics, _ = detector.get_training_loss()
    torch.testing.assert_close(loss.detach(), torch.tensor(4. + metrics["rcnn_loss"]))
    assert {"rcnn_loss_cls", "rcnn_loss_reg", "rcnn_loss_corner"} <= metrics.keys()
    loss.backward()
    assert dense_parameter.grad == 4
    for name, parameter in head.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    for key in ("embedding.0.weight", "pool.layers.0.mlps_in.0.0.weight", "cls_pred.weight", "reg_pred.weight"):
        assert dict(head.named_parameters())[key].grad.abs().sum() > 0, key


@pytest.mark.parametrize("name", ["m1plus", "cue_features"])
def test_complete_head_zero_offset_equivalence(cpu_head_classes, refinement_config, name):
    plain = make_head(cpu_head_classes, small_config(refinement_config, "plain_ssm")).eval()
    other = make_head(cpu_head_classes, small_config(refinement_config, name)).eval()
    copy_common_weights(plain, other)
    data = data_batch()
    # Same sparse tensors; each forward receives its own dictionary because predictions are replaced.
    with torch.no_grad():
        expected = plain(dict(data))
        actual = other(dict(data))
    torch.testing.assert_close(actual["rcnn_cls"], expected["rcnn_cls"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual["rcnn_reg"], expected["rcnn_reg"], rtol=1e-5, atol=1e-5)
    if name == "m1plus":
        assert all(b.mixer.phi[-1].weight.count_nonzero() == 0 for b in other.mixer.blocks)
    else:
        assert other.mixer.cue_proj.weight.count_nonzero() == 0


def test_decoder_class_ids_single_sigmoid_and_padding_filter(cpu_head_classes, refinement_config):
    cfg = small_config(refinement_config)
    head = make_head(cpu_head_classes, cfg).eval()
    with torch.no_grad():
        head.cls_pred.weight.zero_()
        head.cls_pred.bias.zero_()
        head.reg_pred.weight.zero_()
        head.reg_pred.bias.zero_()
    data = data_batch()
    # Remove GT to avoid claiming that our CPU harness emulates CUDA recall IoU.
    data.pop("gt_boxes")
    with torch.no_grad():
        result = head(data)
    torch.testing.assert_close(result["batch_box_preds"], result["rois"])
    assert result["cls_preds_normalized"] is False and result["has_class_labels"] is True
    detector = cpu_head_classes.detector.__new__(cpu_head_classes.detector)
    nn.Module.__init__(detector)
    detector.model_cfg, detector.num_class = cfg, 3
    # Even a zero threshold and high padded logits must not admit padded RoIs.
    cfg.POST_PROCESSING.SCORE_THRESH = 0.
    result["batch_cls_preds"][:, -1] = 100.
    predictions, _ = detector.post_processing(result)
    for prediction in predictions:
        assert prediction["pred_labels"].tolist() == [1, 2, 3]
        torch.testing.assert_close(prediction["pred_scores"], torch.full((3,), .5))
    result["roi_valid_mask"].fill_(False)
    result["gt_boxes"] = torch.tensor([[[1., 1., 1., 1., 1., 1., 0., 1.]]] * 2)
    empty, recall = detector.post_processing(result)
    assert all(len(p["pred_boxes"]) == 0 for p in empty)
    assert recall == {"gt": 2, "roi_0.3": 0, "rcnn_0.3": 0, "roi_0.5": 0, "rcnn_0.5": 0, "roi_0.7": 0, "rcnn_0.7": 0}
    data = data_batch()
    for key in ("rois", "roi_labels", "roi_scores"):
        data[key] = data[key][:, :0]
    result = head(data)
    assert result["batch_box_preds"].shape == (2, 0, 7) and head.forward_ret_dict is None


def test_diagnostics_are_guarded_and_aligned(cpu_head_classes, refinement_config):
    head = make_head(cpu_head_classes, small_config(refinement_config)).eval()
    events = {}
    tiered = {}

    def record(name, tensor, ids, tier):
        tiered.setdefault((name, tier), []).append((tensor.detach(), list(ids)))
        if tier == "A":
            events[name] = (tensor.detach(), ids)
    recorder = SimpleNamespace(enabled=True, record=record)
    data = data_batch()
    data["diagnostics"] = recorder
    with torch.no_grad():
        head(data)
    # Tier C keeps only real RoIs, aligned across cues/rois/refined boxes/offset norms.
    real = int(data["roi_valid_mask"].sum())
    assert tiered[("diag/cues", "C")][0][0].shape == (real, 5)
    assert tiered[("diag/delta_offset_norm", "C")][0][0].shape == (real, 4)
    rois = torch.cat([t for t, _ in tiered[("diag/rois", "C")]])
    refined = torch.cat([t for t, _ in tiered[("diag/refined_boxes", "C")]])
    assert rois.shape == refined.shape == (real, 7)
    assert [f for _, ids in tiered[("diag/rois", "C")] for f in ids] == tiered[("diag/cues", "C")][0][1]
    assert ("diag/gt_boxes", "C") in tiered
    assert events["diag/cues"][0].shape == (8, 5)
    assert events["diag/delta_offset"][0].shape == (2, 2, 8, 16)
    assert events["diag/b_offset"][0].shape == (2, 2, 8, 3)
    assert events["diag/empty_grid_frac"][0].shape == (8, 3)
    assert events["diag/cues"][1] == ["000001"] * 4 + ["000002"] * 4
    assert all(not module._forward_hooks for module in head.modules())
    recorder.enabled = False
    events.clear()
    with torch.no_grad():
        head(data)
    assert events == {}


def test_registration_is_idempotent_and_conflicts_do_not_partially_register(monkeypatch, cpu_head_classes):
    detectors, roi_heads = SimpleNamespace(__all__={}), SimpleNamespace(__all__={})
    monkeypatch.setitem(sys.modules, "pcdet.models", SimpleNamespace(detectors=detectors, roi_heads=roi_heads))
    monkeypatch.setitem(sys.modules, "lion_m1plus.models.detector", SimpleNamespace(LIONVoxelRCNN=cpu_head_classes.detector))
    monkeypatch.setitem(sys.modules, "lion_m1plus.models.roi_head", SimpleNamespace(LIONVoxelRCNNHead=cpu_head_classes.head))
    register_models()
    register_models()
    assert detectors.__all__["LIONVoxelRCNN"] is cpu_head_classes.detector
    detectors.__all__.clear()
    roi_heads.__all__["LIONVoxelRCNNHead"] = object()
    with pytest.raises(ValueError, match="already belongs"):
        register_models()
    assert not detectors.__all__


def test_zero_candidates_train_as_background_without_nan_loss(cpu_head_classes, refinement_config):
    head = make_head(cpu_head_classes, small_config(refinement_config)).train()
    data = data_batch()
    for key in ("rois", "roi_labels", "roi_scores"):
        data[key] = data[key][:, :0]
    head.proposal_target_layer.get_max_iou_with_same_class = lambda rois, **kw: (
        torch.zeros(len(rois)), torch.zeros(len(rois), dtype=torch.int64))
    head(data)
    assert data["rois"].shape == (2, 4, 7) and not data["roi_valid_mask"].any()
    assert head.forward_ret_dict["rcnn_cls_labels"].count_nonzero() == 0
    loss, metrics = head.get_loss()
    assert torch.isfinite(loss) and metrics["rcnn_loss_reg"] == 0
