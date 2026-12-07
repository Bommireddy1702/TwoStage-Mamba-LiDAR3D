"""Test-only CPU-reference containment; matches pinned CUDA boundary semantics."""
import torch

from lion_m1plus.models.cues import _assemble_cues, _validate_inputs


@torch.no_grad()
def points_in_boxes_ref(points, boxes):
    """Boolean (N,P) independent membership mask; original float32 CPU inputs."""
    if points.ndim != 2 or points.shape[1] != 3 or boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError("Expected points(P,3) and boxes(N,7)")
    if any(t.device.type != "cpu" or t.dtype != torch.float32 for t in (points, boxes)):
        raise ValueError("CPU-reference inputs must be FP32 CPU tensors")
    mask = torch.zeros((len(boxes), len(points)), dtype=torch.bool)
    for i, box in enumerate(boxes):
        delta = points - box[:3]
        cosine, sine = torch.cos(box[6]), torch.sin(box[6])
        local_x = delta[:, 0] * cosine + delta[:, 1] * sine
        local_y = -delta[:, 0] * sine + delta[:, 1] * cosine
        mask[i] = ((local_x.abs() < box[3] / 2 + 1e-5)
                   & (local_y.abs() < box[4] / 2 + 1e-5)
                   & (delta[:, 2].abs() <= box[5] / 2))
    return mask


@torch.no_grad()
def compute_cues_ref(points, rois, roi_labels, anchor_sizes):
    """CPU-reference cues for unit tests, not a production execution mode."""
    valid = _validate_inputs(points, rois, roi_labels, anchor_sizes, "cpu")
    counts = torch.zeros(rois.shape[:2], dtype=torch.int64)
    for batch in range(rois.shape[0]):
        xyz = points[points[:, 0] == batch, 1:4]
        counts[batch, valid[batch]] = points_in_boxes_ref(xyz, rois[batch, valid[batch]]).sum(dim=1)
    return _assemble_cues(rois, roi_labels, anchor_sizes, counts, valid)
