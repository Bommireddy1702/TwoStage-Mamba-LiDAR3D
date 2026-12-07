"""Compose the refinement MODEL only, and register extensions without source edits."""
from copy import deepcopy

import yaml

from lion_m1plus.data.kitti import ROOT
from lion_m1plus.runs.baseline import merge


def refinement_model_config(baseline_config, lion_root=ROOT / "external/LION", mixer="m1plus"):
    if mixer not in ("plain_ssm", "m1plus", "cue_features", "token_mlp"):
        raise ValueError("Unknown refinement mixer")
    model = deepcopy(baseline_config["MODEL"])
    if (baseline_config["CLASS_NAMES"] != ["Car", "Pedestrian", "Cyclist"]
            or model["NAME"] != "SECONDNet" or "ROI_HEAD" in model
            or model["BACKBONE_3D"]["NAME"] != "LION3DBackboneOneStride"
            or model["BACKBONE_3D"]["LAYER_DIM"] != [64] * 4
            or model["BACKBONE_3D"]["OPERATOR"]["NAME"] != "Mamba"):
        raise ValueError("Expected the selected three-class LION-Mamba64 baseline")
    inherited = yaml.safe_load((lion_root / "tools/cfgs/kitti_models/voxel_rcnn_3_cats.yaml").read_text())["MODEL"]
    defaults = yaml.safe_load((ROOT / "configs/defaults_pending.yaml").read_text())["MODEL"]["ROI_HEAD"]
    roi = {key: deepcopy(inherited["ROI_HEAD"][key]) for key in ("CLASS_AGNOSTIC", "TARGET_CONFIG", "LOSS_CONFIG", "NMS_CONFIG")}
    roi = merge(roi, defaults)
    roi["NAME"], roi["MIXER"]["NAME"] = "LIONVoxelRCNNHead", mixer
    roi["INPUT_CHANNELS"] = {name: 64 for name in roi["ROI_GRID_POOL"]["FEATURES_SOURCE"]}
    anchors = model["DENSE_HEAD"]["ANCHOR_GENERATOR_CONFIG"]
    if [a["class_name"] for a in anchors] != baseline_config["CLASS_NAMES"] or any(len(a["anchor_sizes"]) != 1 for a in anchors):
        raise ValueError("Expected one anchor size per predicted class, in class order")
    roi["ANCHOR_SIZES"] = [deepcopy(a["anchor_sizes"][0]) for a in anchors]
    model.update(NAME="LIONVoxelRCNN", ROI_HEAD=roi, POST_PROCESSING=deepcopy(inherited["POST_PROCESSING"]))
    return model


def register_models():
    """Call before pcdet.models.build_network; reruns are safe, conflicts fail."""
    from pcdet.models import detectors, roi_heads
    from .detector import LIONVoxelRCNN
    from .roi_head import LIONVoxelRCNNHead
    for registry, name, cls in ((detectors.__all__, "LIONVoxelRCNN", LIONVoxelRCNN),
                               (roi_heads.__all__, "LIONVoxelRCNNHead", LIONVoxelRCNNHead)):
        if name in registry and registry[name] is not cls:
            raise ValueError(f"Registry name {name} already belongs to a different class")
    detectors.__all__["LIONVoxelRCNN"] = LIONVoxelRCNN
    roi_heads.__all__["LIONVoxelRCNNHead"] = LIONVoxelRCNNHead
