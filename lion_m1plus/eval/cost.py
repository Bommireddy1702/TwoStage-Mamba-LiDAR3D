"""Explicit inference-only CUDA cost measurement; never infer costs from CPU smoke timing."""
from copy import deepcopy
import statistics

import torch


def parameter_cost(model):
    head = getattr(model, "roi_head", None)
    return dict(head_params=sum(p.numel() for p in head.parameters()) if head is not None else 0,
        total_params=sum(p.numel() for p in model.parameters()), head_macs=None, peak_allocated_bytes=None,
        peak_reserved_bytes=None, latency_ms=None, latency_protocol=None)


@torch.no_grad()
def benchmark(model, batch):
    if not torch.cuda.is_available() or batch["batch_size"] != 1 or model.training:
        raise ValueError("Registered latency benchmark requires CUDA, eval mode and batch1")
    result = parameter_cost(model)
    def fresh():
        # A detector mutates batch_dict (including cached rois); never benchmark a reused output.
        return {key: value.detach().clone() if isinstance(value, torch.Tensor) else deepcopy(value)
                for key, value in batch.items()}
    for _ in range(20):
        model(fresh())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(200):
        current = fresh()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        model(current)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    result.update(latency_ms=statistics.median(times), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(), latency_protocol=dict(batch_size=1, warmup=20,
        iterations=200, synchronized=True, device=torch.cuda.get_device_name(), statistic="median",
        scope="model forward including post-processing; input preparation excluded; diagnostics off"))
    return result
