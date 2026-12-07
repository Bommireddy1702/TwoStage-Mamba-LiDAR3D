"""Test-only brute-force voxel query, preserving pinned first-NSAMPLE semantics."""
import torch
from torch import nn


@torch.no_grad()
def voxel_query_ref(max_range, radius, nsample, xyz, new_xyz, new_coords, point_indices):
    """Return global row indices and empty mask, matching the CUDA query wrapper."""
    if any(t.device.type != "cpu" for t in (xyz, new_xyz, new_coords, point_indices)):
        raise ValueError("CPU-reference voxel query accepts CPU tensors only")
    radius_squared = torch.tensor(radius, dtype=torch.float32).square()
    result = torch.zeros((len(new_coords), nsample), dtype=torch.int32)
    empty = torch.ones(len(new_coords), dtype=torch.bool)
    for row, (batch, z, y, x) in enumerate(new_coords.tolist()):
        found = []
        for dz in range(-max_range[0], max_range[0] + 1):
            for dy in range(-max_range[1], max_range[1] + 1):
                for dx in range(-max_range[2], max_range[2] + 1):
                    zz, yy, xx = z + dz, y + dy, x + dx
                    if not (0 <= zz < point_indices.shape[1] and 0 <= yy < point_indices.shape[2] and 0 <= xx < point_indices.shape[3]):
                        continue
                    index = int(point_indices[batch, zz, yy, xx])
                    if index >= 0 and ((xyz[index] - new_xyz[row]).square().sum() <= radius_squared):
                        found.append(index)
        if found:
            empty[row] = False
            result[row].fill_(found[0])
            result[row, :min(nsample, len(found))] = torch.tensor(found[:nsample], dtype=torch.int32)
    return result, empty


class ReferenceGrouping(nn.Module):
    def __init__(self, max_range, radius, nsample):
        super().__init__()
        self.max_range, self.radius, self.nsample = max_range, radius, nsample

    def forward(self, new_coords, xyz, xyz_batch_cnt, new_xyz, new_xyz_batch_cnt, features, voxel2point_indices):
        indices, empty = voxel_query_ref(self.max_range, self.radius, self.nsample, xyz, new_xyz,
                                         new_coords, voxel2point_indices)
        return features[indices.long()].transpose(1, 2), xyz[indices.long()].transpose(1, 2), empty
