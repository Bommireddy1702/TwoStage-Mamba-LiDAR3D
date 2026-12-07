"""Pinned pure-PyTorch source harnesses; CUDA stand-ins are explicit and test-only."""
import ast
import importlib.util
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def source_objects(relative, names, **dependencies):
    path = ROOT / relative
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid escape sequence", category=DeprecationWarning)
        tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert len(nodes) == len(names)
    namespace = dict(torch=torch, nn=nn, np=np, F=F, __name__="pinned_test_source", **dependencies)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


class AttrDict(dict):
    __setattr__ = dict.__setitem__

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def attributes(value):
    if isinstance(value, dict):
        return AttrDict({key: attributes(item) for key, item in value.items()})
    return [attributes(item) for item in value] if isinstance(value, list) else value


@pytest.fixture
def ref_pool_type():
    from typing import List
    from lion_m1plus._cpu_ref.pooling import ReferenceGrouping
    from lion_m1plus.models.pooling import RoIGridPool
    pinned = source_objects("external/LION/pcdet/ops/pointnet2/pointnet2_stack/voxel_pool_modules.py",
        ["NeighborVoxelSAModuleMSG"], List=List,
        voxel_query_utils=SimpleNamespace(VoxelQueryAndGrouping=ReferenceGrouping)).NeighborVoxelSAModuleMSG

    class CPUReferencePool(RoIGridPool):
        @staticmethod
        def _validate_backend(rois):
            if rois.device.type != "cpu":
                raise ValueError("CPU-reference pooling requires CPU")

        @staticmethod
        def _make_layer(config, mlps):
            return pinned(query_ranges=config["QUERY_RANGES"], radii=config["POOL_RADIUS"],
                nsamples=config["NSAMPLE"], mlps=mlps, pool_method=config["POOL_METHOD"])

    return CPUReferencePool


@pytest.fixture
def cpu_head_classes(ref_pool_type):
    """Real pinned template/loss/decoder methods, with CUDA IoU/NMS deliberately stubbed."""
    utils = "external/LION/pcdet/utils/"
    common = source_objects(utils + "common_utils.py", ["check_numpy_to_torch", "rotate_points_along_z"])
    boxes = source_objects(utils + "box_utils.py", ["boxes_to_corners_3d"], common_utils=common)
    losses = source_objects(utils + "loss_utils.py", ["WeightedSmoothL1Loss", "get_corner_loss_lidar"], box_utils=boxes)
    coder = source_objects(utils + "box_coder_utils.py", ["ResidualCoder"])

    def unavailable_iou(*args, **kwargs):
        raise AssertionError("CPU plumbing tests must supply fixture overlaps, not emulate CUDA IoU")

    targets = source_objects("external/LION/pcdet/models/roi_heads/target_assigner/proposal_target_layer.py",
        ["ProposalTargetLayer"], iou3d_nms_utils=SimpleNamespace(boxes_iou3d_gpu=unavailable_iou))
    base = source_objects("external/LION/pcdet/models/roi_heads/roi_head_template.py", ["RoIHeadTemplate"],
        box_coder_utils=coder, common_utils=common, loss_utils=losses,
        ProposalTargetLayer=targets.ProposalTargetLayer).RoIHeadTemplate

    def build_losses_on_cpu(self, config):
        # Only change tensor placement in the test harness; retain the real loss math.
        loss = losses.WeightedSmoothL1Loss(code_weights=None)
        loss.code_weights = torch.tensor(config.LOSS_WEIGHTS["code_weights"], dtype=torch.float32)
        self.add_module("reg_loss_func", loss)
    base.build_losses = build_losses_on_cpu
    fc_stack = source_objects("lion_m1plus/models/roi_head.py", ["fc_stack"]).fc_stack
    from lion_m1plus._cpu_ref.ssm import build_reference_mixer
    from lion_m1plus._cpu_ref.cues import compute_cues_ref
    # Extract our class to bind the real pinned base without importing CUDA-only pcdet packages.
    head = source_objects("lion_m1plus/models/roi_head.py", ["LIONVoxelRCNNHead"],
        RoIHeadTemplate=base, RoIGridPool=ref_pool_type, build_mixer=build_reference_mixer,
        compute_cues=compute_cues_ref, fc_stack=fc_stack).LIONVoxelRCNNHead

    def fixture_nms(box_scores, box_preds, nms_config, score_thresh):
        selected = (box_scores >= score_thresh).nonzero().flatten()
        return selected, box_scores[selected]
    detector_base = source_objects("external/LION/pcdet/models/detectors/detector3d_template.py",
        ["Detector3DTemplate"], model_nms_utils=SimpleNamespace(class_agnostic_nms=fixture_nms)).Detector3DTemplate
    voxel = source_objects("external/LION/pcdet/models/detectors/voxel_rcnn.py", ["VoxelRCNN"],
        Detector3DTemplate=detector_base).VoxelRCNN
    detector = source_objects("lion_m1plus/models/detector.py", ["LIONVoxelRCNN"], VoxelRCNN=voxel).LIONVoxelRCNN
    return SimpleNamespace(head=head, detector=detector, base=base)


@pytest.fixture
def refinement_config():
    from lion_m1plus.runs.baseline import resolve_config
    from lion_m1plus.models.integration import refinement_model_config
    baseline, _ = resolve_config(ROOT / "external/LION", ROOT / "datasets/kitti_prepared")
    return attributes(refinement_model_config(baseline))


@pytest.fixture(autouse=True, scope="session")
def cpu_test_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def upstream_optimizer(monkeypatch):
    folder = ROOT / "external/LION/tools/train_utils/optimization"
    spec = importlib.util.spec_from_file_location("_lion_optimizer_cpu_test", folder / "__init__.py",
                                                submodule_search_locations=[str(folder)])
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    yield module
    for name in list(sys.modules):
        if name.startswith(spec.name + "."):
            sys.modules.pop(name)
