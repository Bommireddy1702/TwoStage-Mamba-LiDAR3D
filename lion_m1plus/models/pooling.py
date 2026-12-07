"""X-fastest RoI grids and vector-stride pooling through pinned CUDA modules."""
from copy import deepcopy

import torch
from torch import nn


def roi_grid(rois, grid_size):
    """Return global (B*M,G^3,3) centers, ordered x then y then z."""
    if type(grid_size) is not int or grid_size < 1:
        raise ValueError("GRID_SIZE must be a positive integer")
    boxes = rois.reshape(-1, 7)
    axis = torch.arange(grid_size, device=rois.device, dtype=rois.dtype)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    unit = (torch.stack((x, y, z), dim=-1).reshape(-1, 3) + 0.5) / grid_size - 0.5
    local = unit[None] * boxes[:, None, 3:6]
    cosine, sine = boxes[:, 6:7].cos(), boxes[:, 6:7].sin()
    return torch.stack((local[..., 0] * cosine - local[..., 1] * sine,
                        local[..., 0] * sine + local[..., 1] * cosine,
                        local[..., 2]), dim=-1) + boxes[:, None, :3]


def scale_geometry(indices, query_xyz, stride, voxel_size, point_cloud_range):
    """Indices are b/z/y/x; stride, sizes, centers and query indices are x/y/z."""
    stride = torch.as_tensor(stride, device=query_xyz.device, dtype=query_xyz.dtype)
    if stride.ndim == 0:
        stride = stride.repeat(3)
    if stride.shape != (3,) or not torch.isfinite(stride).all() or (stride < 1).any() or (stride != stride.floor()).any():
        raise ValueError("Expected a positive integral scalar or xyz stride vector")
    size = query_xyz.new_tensor(voxel_size) * stride
    origin = query_xyz.new_tensor(point_cloud_range[:3])
    if size.shape != (3,) or not torch.isfinite(size).all() or (size <= 0).any():
        raise ValueError("Voxel sizes must be positive and finite")
    centers = (indices[:, [3, 2, 1]].to(query_xyz.dtype) + 0.5) * size + origin
    query = torch.floor((query_xyz - origin) / size)
    if not torch.isfinite(query).all() or (query.abs() > 2**30).any():
        raise ValueError("Query coordinates exceed safe int32 bounds")
    return centers, query.to(torch.int32)


class RoIGridPool(nn.Module):
    def __init__(self, config, input_channels, voxel_size, point_cloud_range):
        super().__init__()
        self.config = deepcopy(config)
        self.grid_size = config["GRID_SIZE"]
        if type(self.grid_size) is not int or self.grid_size < 1:
            raise ValueError("GRID_SIZE must be a positive integer")
        self.sources = tuple(config["FEATURES_SOURCE"])
        if not self.sources or len(set(self.sources)) != len(self.sources):
            raise ValueError("Pooling sources must be nonempty and unique")
        self.input_channels = dict(input_channels)
        self.voxel_size, self.point_cloud_range = tuple(voxel_size), tuple(point_cloud_range)
        self.layers = nn.ModuleList()
        self.output_channels = 0
        for source in self.sources:
            cfg = config["POOL_LAYERS"][source]
            count = len(cfg["MLPS"])
            if not count or any(len(cfg[key]) != count for key in ("QUERY_RANGES", "POOL_RADIUS", "NSAMPLE")):
                raise ValueError("Pooling branches must have matching lengths")
            if (any(len(mlp) != 2 or any(type(c) is not int or c < 1 for c in mlp) for mlp in cfg["MLPS"])
                    or any(len(r) != 3 or any(type(v) is not int or v < 0 for v in r) for r in cfg["QUERY_RANGES"])
                    or any(type(n) is not int or n < 1 for n in cfg["NSAMPLE"])
                    or any(not 0 < float(r) < float("inf") for r in cfg["POOL_RADIUS"])
                    or cfg["POOL_METHOD"] not in ("max_pool", "avg_pool")):
                raise ValueError("Invalid pooling MLP/range/radius/sample/method settings")
            width = input_channels[source]
            if type(width) is not int or width < 1:
                raise ValueError("Verified source widths must be positive integers")
            self.layers.append(self._make_layer(cfg, [[width, *mlp] for mlp in cfg["MLPS"]]))
            self.output_channels += sum(mlp[-1] for mlp in cfg["MLPS"])

    @staticmethod
    def _make_layer(config, mlps):
        from pcdet.ops.pointnet2.pointnet2_stack.voxel_pool_modules import NeighborVoxelSAModuleMSG
        return NeighborVoxelSAModuleMSG(query_ranges=config["QUERY_RANGES"], radii=config["POOL_RADIUS"],
            nsamples=config["NSAMPLE"], mlps=mlps, pool_method=config["POOL_METHOD"])

    @staticmethod
    def _validate_backend(rois):
        if not rois.is_cuda:
            raise RuntimeError("Production RoI pooling requires real CUDA ops; no CPU/MPS fallback")

    def _source(self, sparse, batch_size, rois):
        features, indices = sparse.features, sparse.indices
        shape = tuple(int(v) for v in sparse.spatial_shape)
        if (features.ndim != 2 or indices.shape != (len(features), 4) or len(shape) != 3
                or min(shape) < 1 or sparse.batch_size != batch_size
                or indices.dtype not in (torch.int32, torch.int64)
                or features.dtype != torch.float32 or features.device != rois.device or indices.device != rois.device):
            raise ValueError("Invalid sparse feature geometry/device/dtype")
        limit = indices.new_tensor((batch_size, *shape))
        if ((indices < 0) | (indices >= limit)).any():
            raise ValueError("Sparse indices are outside the declared b/z/y/x shape")
        # Grouping kernels require contiguous frame segments. Sparse tensors need not be sorted.
        real = torch.ones(len(indices), dtype=torch.bool, device=indices.device)
        present = torch.bincount(indices[:, 0].long(), minlength=batch_size)
        missing = (present == 0).nonzero().flatten()
        if len(missing):
            padding = indices.new_zeros((len(missing), 4))
            padding[:, 0] = missing.to(indices.dtype)
            indices = torch.cat((indices, padding))
            features = torch.cat((features, features.new_zeros((len(missing), features.shape[1]))))
            real = torch.cat((real, torch.zeros(len(missing), dtype=torch.bool, device=real.device)))
        order = torch.argsort(indices[:, 0], stable=True)
        indices, features, real = indices[order], features[order], real[order]
        counts = torch.bincount(indices[:, 0].long(), minlength=batch_size).to(torch.int32)
        # Dummy rows make empty-frame gathers safe; they are never query neighbours.
        mapping = torch.full((batch_size, *shape), -1, device=indices.device, dtype=torch.int32)
        coords = indices[real].long()
        mapping[tuple(coords.T)] = torch.arange(len(indices), device=indices.device, dtype=torch.int32)[real]
        return features, indices, counts, mapping

    def forward(self, batch_dict, *, return_empty=False):
        rois = batch_dict["rois"]
        self._validate_backend(rois)
        if (rois.ndim != 3 or rois.shape[-1] != 7 or rois.dtype != torch.float32
                or rois.shape[0] != batch_dict["batch_size"] or rois.shape[0] < 1 or not torch.isfinite(rois).all()
                or torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()):
            raise ValueError("Pooling requires finite FP32 RoIs (B,M,7), without autocast")
        sizes = rois[..., 3:6]
        if not (((sizes > 0).all(-1)) | ((sizes == 0).all(-1))).all():
            raise ValueError("RoI dimensions must be positive or all-zero padding")
        batch_size, proposals = rois.shape[:2]
        tokens = self.grid_size ** 3
        if proposals == 0:
            result = rois.new_empty((0, tokens, self.output_channels))
            return (result, rois.new_empty((0, len(self.sources)))) if return_empty else result
        xyz = roi_grid(rois, self.grid_size).reshape(batch_size, proposals * tokens, 3)
        batch_ids = torch.arange(batch_size, device=rois.device, dtype=torch.int32)[:, None, None].expand(-1, proposals * tokens, 1)
        query_counts = torch.full((batch_size,), proposals * tokens, device=rois.device, dtype=torch.int32)
        outputs, fractions = [], []
        feature_key = "multi_scale_3d_features_post" if batch_dict.get("with_voxel_feature_transform", False) else "multi_scale_3d_features"
        for source, layer in zip(self.sources, self.layers):
            sparse = batch_dict[feature_key][source]
            if sparse.features.ndim != 2 or sparse.features.shape[1] != self.input_channels[source]:
                raise ValueError(f"Actual {source} width differs from the verified configured width")
            if len(sparse.features) == 0:
                # No observations: avoid zero-sized CUDA launches and undefined BatchNorm statistics.
                outputs.append(rois.new_zeros((batch_size * proposals, tokens,
                    sum(mlp[-1] for mlp in self.config["POOL_LAYERS"][source]["MLPS"]))))
                if return_empty:
                    fractions.append(rois.new_ones(batch_size * proposals))
                continue
            features, indices, counts, mapping = self._source(sparse, batch_size, rois)
            if self.training and len(features) < 2:
                raise ValueError("Training pooling needs at least two source rows for BatchNorm")
            centers, query = scale_geometry(indices, xyz, batch_dict["multi_scale_3d_strides"][source],
                                             self.voxel_size, self.point_cloud_range)
            # Stock Voxel R-CNN semantics (planner audit P3, 15 Nov): a grid point whose own cell lies
            # outside the source volume is NOT masked. The pinned CUDA voxel query bounds-checks every
            # neighbour, so such points still gather in-range voxels within their radius (matters for
            # RoIs at the range edges, e.g. far objects near x = 70.4 m). Only int32 safety is guarded.
            coords = torch.cat((batch_ids, query), dim=-1).reshape(-1, 4).contiguous()
            probe = getattr(self, "neighbour_probe", None)
            if probe is not None:  # diagnostics only (A4 neighbour-cap statistics); never alters pooling
                probe(source, mapping, centers, coords, xyz.reshape(-1, 3), self.config["POOL_LAYERS"][source])
            masks, handles = [], []
            if return_empty:
                handles = [g.register_forward_hook(lambda module, args, out: masks.append(out[2].detach())) for g in layer.groupers]
            try:
                pooled = layer(xyz=centers.contiguous(), xyz_batch_cnt=counts,
                    new_xyz=xyz.reshape(-1, 3).contiguous(), new_xyz_batch_cnt=query_counts,
                    new_coords=coords, features=features.contiguous(), voxel2point_indices=mapping)
            finally:
                for handle in handles:
                    handle.remove()
            outputs.append(pooled.reshape(batch_size * proposals, tokens, -1))
            if return_empty:
                fractions.append(torch.stack(masks).float().reshape(len(masks), batch_size * proposals, tokens).mean((0, 2)))
        result = torch.cat(outputs, dim=-1)
        return (result, torch.stack(fractions, dim=-1)) if return_empty else result
