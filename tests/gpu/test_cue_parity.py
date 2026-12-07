"""G2 parity tests: every CPU cue reference is compared to real CUDA operations."""
import math

import pytest
import torch


@pytest.fixture
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA unavailable; cue reference parity not tested")
    from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_gpu
    return points_in_boxes_gpu


def test_membership_reference_matches_real_cuda(cuda):
    from lion_m1plus._cpu_ref.cues import points_in_boxes_ref
    generator = torch.Generator().manual_seed(7)
    points = torch.rand(512, 3, generator=generator) * 8 - 4
    points = torch.cat([points, torch.tensor([[1., 0., 1.], [1.000005, 0., -1.],
                                             [1.00002, 0., 0.], [0., 0., 1.00001]])])
    boxes = torch.tensor([[0., 0., 0., 2., 2., 2., 0.], [0., 0., 0., 4., 2., 2., math.pi / 2],
                          [0.2, -0.4, 0.3, 3., 2., 2., 0.7]])
    actual = cuda(points.cuda().unsqueeze(0).expand(len(boxes), -1, -1).contiguous(),
                  boxes.cuda().unsqueeze(1).contiguous()) == 0
    assert torch.equal(actual.cpu(), points_in_boxes_ref(points, boxes))


def test_cues_match_reference_with_overlap_padding_and_chunking(cuda):
    from lion_m1plus._cpu_ref.cues import compute_cues_ref, points_in_boxes_ref
    from lion_m1plus.models.cues import compute_cues, _count_points_cuda
    points = torch.tensor([[0., 0., 0., 0., 0.5], [0., 0.2, 0., 0., 0.1], [1., 0., 0., 0., 0.2]])
    boxes = torch.tensor([[[0., 0., 0., 2., 2., 2., 0.], [0., 0., 0., 2., 2., 2., 0.], [0., 0., 0., 0., 0., 0., 0.]],
                          [[0., 0., 0., 2., 2., 2., 0.], [0., 0., 0., 2., 2., 2., 0.], [0., 0., 0., 0., 0., 0., 0.]]])
    labels = torch.tensor([[1, 2, 0], [3, 1, 0]])
    anchors = torch.tensor([[3.9, 1.6, 1.56], [0.8, 0.6, 1.73], [1.76, 0.6, 1.73]])
    actual = compute_cues(points.cuda(), boxes.cuda(), labels.cuda(), anchors.cuda(), roi_chunk_size=1, point_chunk_size=1)
    torch.testing.assert_close(actual.cpu(), compute_cues_ref(points, boxes, labels, anchors), rtol=1e-6, atol=1e-6)
    default = compute_cues(points.cuda(), boxes.cuda(), labels.cuda(), anchors.cuda())
    assert torch.equal(actual, default)
    counts = _count_points_cuda(points[:2, 1:4].cuda(), boxes[0, :2].cuda(), 1, 1)
    assert torch.equal(counts.cpu(), points_in_boxes_ref(points[:2, 1:4], boxes[0, :2]).sum(dim=1))


def test_zero_count_and_unclamped_high_count_on_cuda(cuda):
    from lion_m1plus.models.cues import compute_cues
    boxes = torch.tensor([[[0., 0., 0., 2., 2., 2., 0.]]], device="cuda")
    labels = torch.ones(1, 1, dtype=torch.int64, device="cuda")
    anchors = torch.ones(3, 3, device="cuda")
    assert compute_cues(torch.empty(0, 5, device="cuda"), boxes, labels, anchors)[0, 1] == 0
    points = torch.zeros(1025, 5, device="cuda")
    result = compute_cues(points, boxes, labels, anchors, point_chunk_size=128)
    assert result[0, 1] > 1 and result.requires_grad is False
