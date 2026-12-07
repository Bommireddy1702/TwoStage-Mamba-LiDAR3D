"""CPU-reference geometry/query checks; no real CUDA pooling execution."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from lion_m1plus._cpu_ref.pooling import voxel_query_ref
from lion_m1plus.models.pooling import roi_grid, scale_geometry, RoIGridPool


def test_x_fastest_grid_rotation_and_frame_order():
    boxes = torch.tensor([[[10., 20., 30., 4., 8., 12., 0.]],
                          [[0., 0., 0., 4., 8., 12., torch.pi / 2]]])
    grid = roi_grid(boxes, 2)
    expected = torch.tensor([[-1., -2., -3.], [1., -2., -3.], [-1., 2., -3.], [1., 2., -3.],
                             [-1., -2., 3.], [1., -2., 3.], [-1., 2., 3.], [1., 2., 3.]])
    torch.testing.assert_close(grid[0], expected + torch.tensor([10., 20., 30.]))
    torch.testing.assert_close(grid[1], torch.stack((-expected[:, 1], expected[:, 0], expected[:, 2]), dim=-1))


@pytest.mark.parametrize("stride", [[1, 1, 4], [1, 1, 8], [1, 1, 16]])
def test_anisotropic_centers_and_floor_indices(stride):
    indices = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    queries = torch.tensor([[[-0.01, -40.01, -3.01], [0.6, -39., -2.9]]])
    centers, cells = scale_geometry(indices, queries, stride, [.2, .2, .1], [0., -40., -3., 70.4, 40., 1.])
    expected = torch.tensor([[.7, -39.5, -3. + 1.5 * .1 * stride[2]]])
    torch.testing.assert_close(centers, expected)
    assert cells[0, 0].tolist() == [-1, -1, -1]
    assert cells[0, 1, :2].tolist() == [3, 5]
    with pytest.raises(ValueError, match="stride"):
        scale_geometry(indices, queries, [1., 1., 1.5], [.2, .2, .1], [0., -40., -3.])


def test_query_traversal_cap_repeat_radius_boundary_and_batch_isolation():
    xyz = torch.tensor([[2., 0., 0.], [1., 0., 0.], [0., 0., 0.], [9., 0., 0.]])
    mapping = torch.full((2, 1, 1, 3), -1, dtype=torch.int32)
    mapping[0, 0, 0] = torch.tensor([0, 1, 2], dtype=torch.int32)
    mapping[1, 0, 0, 0] = 3
    coords = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.int32)
    centers = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
    found, empty = voxel_query_ref([0, 0, 1], 2., 2, xyz, centers, coords, mapping)
    assert found[0].tolist() == [0, 1]  # traversal order, not nearest-K (row2 is closer)
    assert found[1].tolist() == [0, 1]
    assert empty.tolist() == [False, False, True]
    found, _ = voxel_query_ref([0, 0, 0], 0., 4, xyz, xyz[:1], coords[1:2], mapping)
    assert found[0].tolist() == [0, 0, 0, 0]  # exact radius boundary; repeat first neighbour


def tiny_pool_config(config):
    cfg = deepcopy(config.ROI_HEAD.ROI_GRID_POOL)
    cfg.GRID_SIZE = 2
    cfg.FEATURES_SOURCE = ["x_conv2"]
    cfg.POOL_LAYERS.x_conv2.QUERY_RANGES = [[1, 1, 1]]
    cfg.POOL_LAYERS.x_conv2.POOL_RADIUS = [2.]
    return cfg


def sparse_batch(channels=64):
    indices = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=torch.int32)
    features = torch.randn(3, channels, requires_grad=True)
    sparse = SimpleNamespace(indices=indices, features=features, spatial_shape=(2, 2, 2), batch_size=2)
    rois = torch.tensor([[[.5, .5, .5, .5, .5, .5, 0.]], [[.5, .5, .5, .5, .5, .5, 0.]]])
    return dict(batch_size=2, rois=rois, multi_scale_3d_features={"x_conv2": sparse},
                multi_scale_3d_strides={"x_conv2": torch.tensor([1., 1., 4.])})


def test_pool_unsorted_frames_actual_width_backward_and_no_config_mutation(ref_pool_type, refinement_config):
    cfg = tiny_pool_config(refinement_config)
    before = deepcopy(cfg)
    pool = ref_pool_type(cfg, {"x_conv2": 64}, [1., 1., .25], [0., 0., 0., 2., 2., 2.]).eval()
    data = sparse_batch()
    pooled, empty = pool(data, return_empty=True)
    assert pooled.shape == (2, 8, 32) and empty.shape == (2, 1)
    pooled.square().mean().backward()
    assert data["multi_scale_3d_features"]["x_conv2"].features.grad.abs().sum() > 0
    assert cfg == before
    data["multi_scale_3d_features"]["x_conv2"].features = torch.zeros(3, 128)
    with pytest.raises(ValueError, match="width"):
        pool(data)


def test_empty_frame_empty_source_padding_and_outside_queries(ref_pool_type, refinement_config):
    pool = ref_pool_type(tiny_pool_config(refinement_config), {"x_conv2": 64}, [1., 1., .25], [0., 0., 0., 2., 2., 2.]).eval()
    data = sparse_batch()
    sparse = data["multi_scale_3d_features"]["x_conv2"]
    sparse.indices, sparse.features = sparse.indices[1:], sparse.features[1:]
    _, empty = pool(data, return_empty=True)
    assert empty[:, 0].tolist() == [0., 1.]  # frame1's dummy row must never be selected
    data["rois"][:] = torch.tensor([-.1, .5, .5, .01, .01, .01, 0.])
    _, empty = pool(data, return_empty=True)
    # Stock semantics (P3): a center just outside the volume still finds in-range neighbours
    # within its radius; it is never clamped onto voxel0 nor masked.
    assert empty[0, 0] == 0
    data["rois"][:] = torch.tensor([-50., .5, .5, .01, .01, .01, 0.])
    _, empty = pool(data, return_empty=True)
    assert empty.eq(1).all()  # far outside: nothing within radius
    sparse.indices, sparse.features = sparse.indices[:0], sparse.features[:0]
    pooled, empty = pool(data, return_empty=True)
    assert pooled.count_nonzero() == 0 and empty.eq(1).all()
    data["rois"] = data["rois"][:, :0]
    assert pool(data).shape == (0, 8, 32)
    data["rois"] = torch.zeros(2, 1, 7)
    assert torch.isfinite(pool(data)).all()


def test_pooling_production_refuses_cpu(refinement_config):
    # Bypass CUDA-dependent layer construction; this tests the forward guard itself.
    pool = RoIGridPool.__new__(RoIGridPool)
    torch.nn.Module.__init__(pool)
    with pytest.raises(RuntimeError, match="real CUDA"):
        pool({"rois": torch.zeros(1, 1, 7)})


@pytest.mark.parametrize("z_stride", [4, 8, 16])
def test_one_hundred_voxel_centers_and_source_cell_roundtrip(z_stride):
    ordinal = torch.arange(100)
    x, y, z = ordinal % 10, ordinal // 10, ordinal % 2
    indices = torch.stack((torch.zeros_like(x), z, y, x), dim=-1).to(torch.int32)
    # Independent per-axis analytic expectations, including nonzero origin.
    expected = torch.stack((x * .2 + .1, y * .2 - 39.9, z * (.1 * z_stride) - 3. + .05 * z_stride), dim=-1)
    centers, cells = scale_geometry(indices, expected[None], [1, 1, z_stride], [.2, .2, .1], [0., -40., -3.])
    torch.testing.assert_close(centers, expected, rtol=0, atol=1e-4)
    assert torch.equal(cells[0].long(), indices[:, [3, 2, 1]].long())
