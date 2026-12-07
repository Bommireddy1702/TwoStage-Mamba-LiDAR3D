"""Detached RoI geometry cues. Production counting uses real CUDA operations only."""
import math

import torch


def _validate_inputs(points, rois, labels, anchors, device_type):
    if rois.ndim != 3 or rois.shape[-1] != 7 or rois.shape[0] < 1:
        raise ValueError("rois must have shape (B,M,7), with B positive")
    if points.ndim != 2 or points.shape[1] != 5:
        raise ValueError("points must be (P,5): batch index,x,y,z,intensity")
    if labels.shape != rois.shape[:2] or labels.dtype != torch.int64:
        raise ValueError("roi_labels must be int64 with shape (B,M)")
    if anchors.shape != (3, 3):
        raise ValueError("anchor_sizes must be (3,3), in Car/Pedestrian/Cyclist dx/dy/dz order")
    tensors = (points, rois, labels, anchors)
    if rois.device.type != device_type or any(t.device != rois.device for t in tensors):
        raise ValueError(f"Expected all inputs on the same {device_type} device; no automatic fallback")
    if any(t.dtype != torch.float32 for t in (points, rois, anchors)):
        raise ValueError("points, rois and anchor_sizes must be FP32")
    if any(not torch.isfinite(t).all() for t in (points, rois, anchors)):
        raise ValueError("Cue inputs must be finite")
    if (anchors <= 0).any():
        raise ValueError("Anchor dimensions must be positive")
    batch_ids = points[:, 0]
    if ((batch_ids < 0) | (batch_ids >= rois.shape[0]) | (batch_ids != batch_ids.floor())).any():
        raise ValueError("Point batch indices must be integral and in [0,B)")
    sizes = rois[..., 3:6]
    valid = (sizes > 0).all(dim=-1)
    padding = (sizes == 0).all(dim=-1)
    if not (valid | padding).all():
        raise ValueError("RoI sizes must be all positive or all zero for padding")
    if ((labels[valid] < 1) | (labels[valid] > 3)).any():
        raise ValueError("Valid RoIs require predicted class IDs1..3")
    return valid


def _assemble_cues(rois, labels, anchors, counts, valid):
    flat = rois.reshape(-1, 7)
    mask = valid.reshape(-1)
    cues = rois.new_zeros((flat.shape[0], 5))
    boxes = flat[mask]
    cues[mask, 0] = torch.linalg.vector_norm(boxes[:, :2], dim=-1) / 70.4
    cues[mask, 1] = torch.log1p(counts.reshape(-1)[mask].float()) / math.log1p(1024)
    cues[mask, 2:] = boxes[:, 3:6] / anchors[labels.reshape(-1)[mask] - 1]
    return cues


def _count_points_cuda(xyz, boxes, roi_chunk_size, point_chunk_size):
    """Each artificial batch has one box, preserving independent overlap counts."""
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_gpu

    counts = torch.zeros(len(boxes), dtype=torch.int64, device=boxes.device)
    for start in range(0, len(boxes), roi_chunk_size):
        chunk = boxes[start:start + roi_chunk_size].unsqueeze(1).contiguous()
        for point_start in range(0, len(xyz), point_chunk_size):
            points = xyz[point_start:point_start + point_chunk_size]
            points = points.unsqueeze(0).expand(len(chunk), -1, -1).contiguous()
            assignments = points_in_boxes_gpu(points, chunk)
            counts[start:start + len(chunk)] += (assignments == 0).sum(dim=1, dtype=torch.int64)
    return counts


@torch.no_grad()
def compute_cues(points, rois, roi_labels, anchor_sizes, *, roi_chunk_size=8, point_chunk_size=65536):
    """Return detached FP32 (B*M,5) cues, frame-major; padding rows are zero.

    Inputs follow coordination/INTERFACES.md and share one CUDA device. Counts
    use original post-augmentation points, not synthetic diffusion voxels.
    Chunk sizes bound temporary memory and do not change the cue definition.
    CPU reference code lives exclusively in _cpu_ref for tests.
    """
    if (type(roi_chunk_size) is not int or type(point_chunk_size) is not int
            or roi_chunk_size < 1 or point_chunk_size < 1):
        raise ValueError("Chunk sizes must be positive integers")
    valid = _validate_inputs(points, rois, roi_labels, anchor_sizes, "cuda")
    counts = torch.zeros(rois.shape[:2], dtype=torch.int64, device=rois.device)
    for batch in range(rois.shape[0]):
        boxes = rois[batch, valid[batch]]
        xyz = points[points[:, 0] == batch, 1:4]
        if len(boxes) and len(xyz):
            counts[batch, valid[batch]] = _count_points_cuda(
                xyz, boxes, roi_chunk_size, point_chunk_size)
    return _assemble_cues(rois, roi_labels, anchor_sizes, counts, valid)
