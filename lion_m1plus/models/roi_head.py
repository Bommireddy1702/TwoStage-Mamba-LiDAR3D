"""Common refinement skeleton; targets, box coding and losses stay upstream."""
import torch
from torch import nn
from pcdet.models.roi_heads.roi_head_template import RoIHeadTemplate

from .cues import compute_cues
from .mixers import build_mixer
from .pooling import RoIGridPool


def fc_stack(width, sizes, dropout):
    if not sizes or any(type(s) is not int or s < 1 for s in sizes) or not 0 <= dropout < 1:
        raise ValueError("FC widths must be positive and dropout in [0,1)")
    layers = []
    for i, size in enumerate(sizes):
        layers.extend((nn.Linear(width, size, bias=False), nn.BatchNorm1d(size), nn.ReLU()))
        if i < len(sizes) - 1 and dropout:
            layers.append(nn.Dropout(dropout))
        width = size
    module = nn.Sequential(*layers)
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
    return module, width


class LIONVoxelRCNNHead(RoIHeadTemplate):
    pool_type = RoIGridPool
    mixer_factory = staticmethod(build_mixer)
    cue_function = staticmethod(compute_cues)

    def __init__(self, backbone_channels, model_cfg, point_cloud_range, voxel_size, num_class=1, **kwargs):
        if num_class != 1 or not model_cfg.CLASS_AGNOSTIC:
            raise ValueError("The refinement head uses class-agnostic seven-box/one-IoU outputs")
        super().__init__(num_class=num_class, model_cfg=model_cfg)
        if self.box_coder.code_size != 7:
            raise ValueError("The refinement head requires the seven-value ResidualCoder")
        channels = model_cfg.get("INPUT_CHANNELS", backbone_channels)
        self.pool = self.pool_type(model_cfg.ROI_GRID_POOL, channels, voxel_size, point_cloud_range)
        width = model_cfg.MIXER.D_MODEL
        self.embedding = nn.Sequential(nn.Linear(self.pool.output_channels, width), nn.LayerNorm(width))
        self.mixer = self.mixer_factory(model_cfg.MIXER)
        self.needs_cues = model_cfg.MIXER.NAME in ("m1plus", "cue_features")
        layout, dropout = model_cfg.HEAD.FC_LAYOUT, model_cfg.HEAD.DP_RATIO
        self.shared_fc, shared_width = fc_stack(2 * width, layout.SHARED, dropout)
        self.cls_fc, cls_width = fc_stack(shared_width, layout.CLS, dropout)
        self.reg_fc, reg_width = fc_stack(shared_width, layout.REG, dropout)
        self.cls_pred = nn.Linear(cls_width, 1)
        self.reg_pred = nn.Linear(reg_width, 7)
        nn.init.normal_(self.cls_pred.weight, std=0.01)
        nn.init.zeros_(self.cls_pred.bias)
        nn.init.normal_(self.reg_pred.weight, std=0.001)
        nn.init.zeros_(self.reg_pred.bias)
        anchors = torch.as_tensor(model_cfg.ANCHOR_SIZES, dtype=torch.float32)
        if anchors.shape != (3, 3) or not torch.isfinite(anchors).all() or (anchors <= 0).any():
            raise ValueError("ANCHOR_SIZES must match Car/Pedestrian/Cyclist dx/dy/dz")
        self.register_buffer("anchor_sizes", anchors, persistent=False)

    def _predict(self, batch_dict, recorder):
        if recorder is None:
            pooled = self.pool(batch_dict)
        else:
            pooled, empty = self.pool(batch_dict, return_empty=True)
        rois = batch_dict["rois"]
        n = rois.shape[0] * rois.shape[1]
        if n == 0:
            return rois.new_empty((0, 1)), rois.new_empty((0, 7))
        cues = None
        if self.needs_cues or recorder is not None:
            cues = self.cue_function(batch_dict["points"], rois, batch_dict["roi_labels"], self.anchor_sizes)
        handles, offsets = [], {"phi": [], "psiB": []}
        if recorder is not None and self.model_cfg.MIXER.NAME == "m1plus":
            for block in self.mixer.blocks:
                for name in offsets:
                    for suffix in ("", "_b"):
                        handles.append(getattr(block.mixer, name + suffix).register_forward_hook(
                            lambda module, args, out, key=name: offsets[key].append(out.detach())))
        try:
            tokens = self.mixer(self.embedding(pooled), cues)
        finally:
            for handle in handles:
                handle.remove()
        shared = self.shared_fc(torch.cat((tokens.mean(dim=1), tokens.max(dim=1).values), dim=-1))
        cls, reg = self.cls_pred(self.cls_fc(shared)), self.reg_pred(self.reg_fc(shared))
        if recorder is not None:
            frame_ids = batch_dict["frame_id"]
            if len(frame_ids) != rois.shape[0]:
                raise ValueError("Diagnostic frame IDs must align with RoI frames")
            repeated = [str(frame) for frame in frame_ids for _ in range(rois.shape[1])]
            recorder.record("diag/pooled_grid", pooled, repeated, tier="A")
            recorder.record("diag/scan_tokens", tokens, repeated, tier="A")
            recorder.record("diag/cls_logits", cls, repeated, tier="A")
            recorder.record("diag/box_residuals", reg, repeated, tier="A")
            recorder.record("diag/cues", cues, repeated, tier="A")
            recorder.record("diag/empty_grid_frac", empty, repeated, tier="A")
            # Tier C keeps only real (non-padding) RoIs, in the same order as diag/rois.
            real = batch_dict["roi_valid_mask"].reshape(-1)
            real_ids = [frame for frame, keep in zip(repeated, real.tolist()) if keep]
            if real_ids:
                recorder.record("diag/cues", cues[real], real_ids, tier="C")
                recorder.record("diag/empty_grid_frac", empty[real], real_ids, tier="C")
            for name, values in offsets.items():
                if values:
                    tensor = torch.stack(values).reshape(len(self.mixer.blocks), 2, n, -1)
                    key = "diag/delta_offset" if name == "phi" else "diag/b_offset"
                    recorder.record(key, tensor, repeated, tier="A")
                    # Tier C: per-RoI L2 norm per (block, direction) -> (N, 2L); detects near-zero conditioning.
                    norms = tensor.norm(dim=-1).permute(2, 0, 1).reshape(n, -1)
                    if real_ids:
                        recorder.record(key + "_norm", norms[real], real_ids, tier="C")
        return cls, reg

    def forward(self, batch_dict):
        self.forward_ret_dict = None
        self.proposal_layer(batch_dict, nms_config=self.model_cfg.NMS_CONFIG["TRAIN" if self.training else "TEST"])
        if self.training and batch_dict["rois"].shape[1] == 0:
            # Give the unchanged sampler one padded background candidate per frame.
            rois = batch_dict["rois"]
            batch_dict.update(rois=rois.new_zeros((rois.shape[0], 1, 7)),
                roi_scores=rois.new_zeros((rois.shape[0], 1)),
                roi_labels=torch.ones((rois.shape[0], 1), dtype=torch.int64, device=rois.device))
        if self.training:
            targets = self.assign_targets(batch_dict)
            for key in ("rois", "roi_labels", "roi_scores"):
                batch_dict[key] = targets[key]
        rois = batch_dict["rois"].detach()
        labels, scores = batch_dict["roi_labels"], batch_dict["roi_scores"]
        if (rois.ndim != 3 or rois.shape[-1] != 7 or not torch.isfinite(rois).all()
                or labels.shape != rois.shape[:2] or scores.shape != rois.shape[:2]
                or labels.dtype != torch.int64 or scores.dtype != torch.float32
                or labels.device != rois.device or scores.device != rois.device or not torch.isfinite(scores).all()):
            raise ValueError("Sampled RoIs, labels and scores must stay aligned and finite")
        valid = (rois[..., 3:6] > 0).all(-1)
        if not (valid | (rois[..., 3:6] == 0).all(-1)).all() or ((labels[valid] < 1) | (labels[valid] > 3)).any():
            raise ValueError("Invalid RoI dimensions or predicted class IDs")
        batch_dict["rois"], batch_dict["roi_valid_mask"] = rois, valid
        recorder = batch_dict.get("diagnostics")
        if recorder is not None and not getattr(recorder, "enabled", True):
            recorder = None
        cls, reg = self._predict(batch_dict, recorder)
        batch_dict["rcnn_cls"], batch_dict["rcnn_reg"] = cls, reg
        if self.training:
            targets.update(rcnn_cls=cls, rcnn_reg=reg)
            self.forward_ret_dict = targets
        else:
            if rois.shape[1] == 0:
                logits, boxes = cls.reshape(rois.shape[0], 0, 1), rois.clone()
            else:
                logits, boxes = self.generate_predicted_boxes(batch_dict["batch_size"], rois, cls, reg)
            batch_dict.update(batch_cls_preds=logits.masked_fill(~valid[..., None], -1e4),
                batch_box_preds=boxes.masked_fill(~valid[..., None], 0),
                cls_preds_normalized=False, has_class_labels=True)
            if recorder is not None:
                self._record_tier_c(batch_dict, recorder, rois, labels, scores, valid, logits, boxes)
        return batch_dict

    @staticmethod
    def _record_tier_c(batch_dict, recorder, rois, labels, scores, valid, logits, boxes):
        """Per-frame proposals, refined (pre-NMS) boxes and GT for recall/IoU-before-after analysis."""
        frames = [str(f) for f in batch_dict["frame_id"]]
        for index, frame in enumerate(frames):
            keep = valid[index]
            count = int(keep.sum())
            ids = [frame] * count
            if count:
                recorder.record("diag/rois", rois[index, keep], ids, tier="C")
                recorder.record("diag/roi_labels", labels[index, keep].float().unsqueeze(-1), ids, tier="C")
                recorder.record("diag/roi_scores", scores[index, keep].unsqueeze(-1), ids, tier="C")
                recorder.record("diag/refined_boxes", boxes[index, keep], ids, tier="C")
                recorder.record("diag/rcnn_logit", logits[index, keep], ids, tier="C")
            gt = batch_dict.get("gt_boxes")
            if gt is not None:
                rows = gt[index][(gt[index][:, 3:6] > 0).all(-1)]
                if len(rows):
                    recorder.record("diag/gt_boxes", rows, [frame] * len(rows), tier="C")

