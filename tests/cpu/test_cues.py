"""CPU-reference cue tests with independently specified expected values."""
import math

import pytest
import torch

from lion_m1plus._cpu_ref.cues import compute_cues_ref, points_in_boxes_ref
from lion_m1plus.models.cues import compute_cues


@pytest.fixture
def inputs():
    anchors = torch.tensor([[3.9, 1.6, 1.56], [0.8, 0.6, 1.73], [1.76, 0.6, 1.73]])
    boxes = torch.tensor([[[3., 4., 0., 3.9, 1.6, 1.56, 0.],
                           [3., 4., 0., 3.9, 1.6, 1.56, 0.],
                           [0., 0., 0., 0., 0., 0., 0.]],
                          [[0., 0., 0., 0.8, 0.6, 1.73, 0.],
                           [0., 0., 0., 1.76, 0.6, 1.73, 0.],
                           [0., 0., 0., 0., 0., 0., 0.]]])
    labels = torch.tensor([[1, 1, 0], [2, 3, 0]])
    points = torch.tensor([[0., 3., 4., 0., 0.5], [0., 3.1, 4., 0., 0.2],
                           [1., 0., 0., 0., 0.3], [1., 3., 4., 0., 0.4]])
    return points, boxes, labels, anchors


def test_overlap_batch_separation_and_class_anchor_ratios(inputs):
    cues = compute_cues_ref(*inputs)
    two = math.log1p(2) / math.log1p(1024)
    one = math.log1p(1) / math.log1p(1024)
    expected = torch.tensor([[5 / 70.4, two, 1., 1., 1.], [5 / 70.4, two, 1., 1., 1.],
                             [0., 0., 0., 0., 0.], [0., one, 1., 1., 1.],
                             [0., one, 1., 1., 1.], [0., 0., 0., 0., 0.]])
    torch.testing.assert_close(cues, expected)


def test_cuda_boundary_margin_z_faces_and_rotation():
    boxes = torch.tensor([[0., 0., 0., 2., 2., 2., 0.]])
    points = torch.tensor([[1., 0., 1.], [1.000005, 0., -1.],
                           [1.00002, 0., 0.], [0., 0., 1.00001], [1.00001, 0., 0.]])
    assert points_in_boxes_ref(points, boxes).tolist() == [[True, True, False, False, False]]
    rotated = torch.tensor([[0., 0., 0., 4., 2., 2., math.pi / 2]])
    assert points_in_boxes_ref(torch.tensor([[0., 1.5, 0.], [1.5, 0., 0.]]), rotated).tolist() == [[True, False]]


def test_count_cue_not_clamped_and_intensity_not_used(inputs):
    _, boxes, labels, anchors = inputs
    points = torch.tensor([[0., 3., 4., 0., 99.]]).repeat(1025, 1)
    cues = compute_cues_ref(points, boxes, labels, anchors)
    assert cues[0, 1] > 1 and cues[1, 1] > 1
    assert cues[3, 1] == 0


def test_empty_points_keep_range_size_and_empty_rois_work(inputs):
    _, boxes, labels, anchors = inputs
    cues = compute_cues_ref(torch.empty(0, 5), boxes, labels, anchors)
    assert cues[:, 1].count_nonzero() == 0
    assert cues[0, 0] > 0 and torch.equal(cues[0, 2:], torch.ones(3))
    assert compute_cues_ref(torch.empty(0, 5), boxes[:, :0], labels[:, :0], anchors).shape == (0, 5)


def test_detached_and_inputs_unchanged(inputs):
    points, boxes, labels, anchors = inputs
    before = [t.clone() for t in inputs]
    for t in (points, boxes, anchors):
        t.requires_grad_(True)
    cues = compute_cues_ref(*inputs)
    assert cues.requires_grad is False and cues.grad_fn is None
    assert all(torch.equal(a, b) for a, b in zip(inputs, before))


@pytest.mark.parametrize("problem", ["partial_size", "negative_size", "nan", "class", "batch", "fractional_batch", "anchor", "dtype"])
def test_invalid_geometry_or_metadata_fails(inputs, problem):
    points, boxes, labels, anchors = inputs
    if problem == "partial_size": boxes[0, 0, 3] = 0
    elif problem == "negative_size": boxes[0, 0, 3] = -1
    elif problem == "nan": boxes[0, 0, 0] = float("nan")
    elif problem == "class": labels[0, 0] = 4
    elif problem == "batch": points[0, 0] = 2
    elif problem == "fractional_batch": points[0, 0] = 0.5
    elif problem == "anchor": anchors[0, 0] = 0
    else: points = points.double()
    with pytest.raises(ValueError):
        compute_cues_ref(points, boxes, labels, anchors)


def test_production_refuses_cpu_fallback_and_invalid_chunk_sizes(inputs):
    with pytest.raises(ValueError, match="cuda"):
        compute_cues(*inputs)
    with pytest.raises(ValueError, match="Chunk"):
        compute_cues(*inputs, roi_chunk_size=0)
