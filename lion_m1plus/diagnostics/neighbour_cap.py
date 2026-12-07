"""A4 pre-registered pooling diagnostic: how often the voxel query hits its NSAMPLE cap.

For each grid query (one RoI grid point at one source scale) count the occupied voxels that
satisfy BOTH the configured search window (QUERY_RANGES, z/y/x) and the radius. The pinned
CUDA query keeps only the first NSAMPLE of them in z/y/x loop order, so
  capped fraction  = share of non-empty queries with candidates > NSAMPLE,
  retained share   = mean(min(candidates, NSAMPLE) / candidates) over non-empty queries.
Run on a FIXED train-only sample with GT boxes as RoIs. This is a diagnostic, never a tuning
signal and never an automatic architecture change (debate A4).
"""
import argparse
import json
from pathlib import Path

import torch


@torch.no_grad()
def candidate_counts(mapping, centers, coords, xyz, query_range_zyx, radius):
    """mapping (B,Z,Y,X) rows or -1; centers (R,3) xyz; coords (Q,4) b,x,y,z; xyz (Q,3) -> (Q,) int64."""
    batch, shape = coords[:, 0].long(), mapping.shape[1:]
    x, y, z = (coords[:, k].long() for k in (1, 2, 3))
    counts = torch.zeros(len(coords), dtype=torch.int64, device=coords.device)
    rz, ry, rx = (int(v) for v in query_range_zyx)
    r2 = float(radius) ** 2
    for dz in range(-rz, rz + 1):
        zz = z + dz
        for dy in range(-ry, ry + 1):
            yy = y + dy
            for dx in range(-rx, rx + 1):
                xx = x + dx
                inside = (zz >= 0) & (zz < shape[0]) & (yy >= 0) & (yy < shape[1]) & (xx >= 0) & (xx < shape[2])
                if not inside.any():
                    continue
                rows = torch.full_like(counts, -1)
                sel = inside.nonzero().flatten()
                rows[sel] = mapping[batch[sel], zz[sel], yy[sel], xx[sel]].long()
                occupied = rows >= 0
                if not occupied.any():
                    continue
                hit = occupied.clone()
                hit[occupied] = (centers[rows[occupied]] - xyz[occupied]).square().sum(-1) <= r2
                counts += hit.long()
    return counts


class CapProbe:
    """Callable attached as RoIGridPool.neighbour_probe; accumulates per-source statistics."""

    def __init__(self):
        self.counts = {}

    def __call__(self, source, mapping, centers, coords, xyz, layer_cfg):
        if len(layer_cfg["QUERY_RANGES"]) != 1:
            raise ValueError("Probe expects one pooling branch per source")
        values = candidate_counts(mapping, centers, coords, xyz, layer_cfg["QUERY_RANGES"][0], layer_cfg["POOL_RADIUS"][0])
        entry = self.counts.setdefault(source, dict(values=[], nsample=int(layer_cfg["NSAMPLE"][0])))
        entry["values"].append(values.cpu())

    def report(self):
        out = {}
        for source, entry in self.counts.items():
            values = torch.cat(entry["values"]).float()
            ns = entry["nsample"]
            nonempty = values[values > 0]
            quantiles = torch.tensor([.5, .9, .99])
            out[source] = dict(
                # empty_fraction includes grid points of padded (all-zero) GT slots; use the
                # non-empty statistics below for the A4 cap decision.
                queries=int(values.numel()), empty_fraction=float((values == 0).float().mean()),
                nsample=ns, capped_fraction_of_nonempty=float((nonempty > ns).float().mean()) if len(nonempty) else None,
                retained_share_of_nonempty=float((nonempty.clamp(max=ns) / nonempty).mean()) if len(nonempty) else None,
                candidates_p50_p90_p99=torch.quantile(nonempty, quantiles).tolist() if len(nonempty) else None,
                candidates_max=float(nonempty.max()) if len(nonempty) else None)
        return out


def run(arm, lion, prepared, frames=186, checkpoint=None, batch_size=2):
    """GT boxes as RoIs on every 20th train frame (fixed). Needs CUDA + prepared full KITTI."""
    import sys
    if not torch.cuda.is_available():
        raise RuntimeError("Neighbour-cap probe needs real CUDA pooling")
    from lion_m1plus.runs import baseline, finetune
    from lion_m1plus.models.integration import register_models
    baseline.verify_source(lion)
    baseline.verify_prepared(prepared, lion / "data/kitti/ImageSets")
    sys.path[:0] = [str(lion / "tools"), str(lion)]
    from copy import deepcopy
    from easydict import EasyDict
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network, load_data_to_gpu
    register_models()
    config, _ = finetune.resolve_config(arm, lion, prepared)
    cfg = EasyDict(config)
    data_cfg = deepcopy(cfg.DATA_CONFIG)
    data_cfg.DATA_SPLIT["test"], data_cfg.INFO_PATH["test"] = "train", ["kitti_infos_train.pkl"]
    dataset, _, _ = build_dataloader(data_cfg, cfg.CLASS_NAMES, batch_size=1, dist=False, workers=0, training=False)
    model = build_network(cfg.MODEL, num_class=3, dataset=dataset).cuda().eval()
    label = "untrained_backbone_occupancy"
    if checkpoint:
        from lion_m1plus.runs.checkpoints import transfer_r0
        transfer_r0(model, torch.load(checkpoint, map_location="cpu"))
        label = "r0_checkpoint_occupancy"
    probe = CapProbe()
    model.roi_head.pool.neighbour_probe = probe
    indices = list(range(0, len(dataset), 20))[:frames]
    for start in range(0, len(indices), batch_size):
        batch = dataset.collate_batch([dataset[i] for i in indices[start:start + batch_size]])
        load_data_to_gpu(batch)
        with torch.no_grad():
            for name in ("vfe", "backbone_3d"):
                batch = getattr(model, name)(batch)
            gt = batch["gt_boxes"]
            batch["rois"] = gt[..., :7].contiguous()
            model.roi_head.pool(batch)
    return dict(label=label, arm=arm, split="train", frames=len(indices), sample_rule="every 20th train frame",
                rois="ground-truth boxes", per_source=probe.report())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", default="R3", choices=("R2", "R3", "C-feat"))
    parser.add_argument("--lion-root", type=Path, default=Path(__file__).resolve().parents[2] / "external/LION")
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional final R0 checkpoint (preferred after R0)")
    parser.add_argument("--frames", type=int, default=186)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.arm, args.lion_root.resolve(), args.prepared_root.resolve(), args.frames,
                 args.checkpoint.resolve() if args.checkpoint else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
