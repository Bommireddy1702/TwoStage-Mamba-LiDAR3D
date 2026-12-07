"""Durable run progress, telemetry and atomic inspection checkpoints around the pinned loop."""
from datetime import datetime, timezone
import inspect
import csv
import json
import math
import random

import numpy as np
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import traceback

import torch
import yaml

from lion_m1plus.data.kitti import ROOT, sha256
from .probes import TrainInspection, milestones


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    encoded = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".status_", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(v) for v in value)
    return 0


def atomic_checkpoint(path, state, min_free_bytes=0):
    """Publish a fully-written checkpoint without replacing any existing artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Checkpoint already exists: {path}")
    estimate = int(tensor_bytes(state) * 1.1) + 1024 * 1024
    if shutil.disk_usage(path.parent).free < estimate + min_free_bytes:
        raise OSError("Insufficient checkpoint disk space plus the configured free-space reserve")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint_", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # exclusive, atomic publication on the same filesystem
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path))


class RunMonitor:
    def __init__(self, run, arm, settings):
        self.run, self.arm, self.settings = Path(run), arm, settings
        self.directory = self.run / "monitoring"
        self.directory.mkdir(exist_ok=True)
        policy = self.directory / "config.json"
        if policy.exists() and json.loads(policy.read_text()) != settings:
            raise ValueError("Monitoring policy changed within this run")
        if not policy.exists():
            atomic_json(policy, settings)
        self.stream = (self.directory / "events.jsonl").open("a", buffering=1)
        self.epoch, self.iteration, self.total_epochs = 0, 0, 0
        self.last_loss, self.grad_norm, self.batch_ids = {}, None, []
        self.phase, self.started = "starting", time.perf_counter()
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.thread = None
        self.count, self.sums, self.status_fields = 0, {}, {}
        self.last_step = time.perf_counter()
        self.forward_started = self.last_step

    def event(self, kind, **fields):
        with self.lock:
            record = dict(time_utc=timestamp(), event=kind, arm=self.arm, pid=os.getpid(),
                epoch=self.epoch, total_epochs=self.total_epochs, iteration=self.iteration, **fields)
            self.stream.write(json.dumps(record, allow_nan=False) + "\n")
            self.stream.flush()
            return record

    def status(self, phase, **fields):
        self.phase = phase
        with self.lock:
            self.status_fields.update(fields)
            atomic_json(self.directory / "status.json", dict(time_utc=timestamp(), phase=phase, arm=self.arm,
                pid=os.getpid(), epoch=self.epoch, total_epochs=self.total_epochs, iteration=self.iteration,
                latest_losses=self.last_loss, elapsed_seconds=time.perf_counter() - self.started, **self.status_fields))

    def telemetry(self):
        path = self.directory / "telemetry.jsonl"
        with path.open("a", buffering=1) as stream:
            while not self.stop.is_set():
                row = dict(time_utc=timestamp(), epoch=self.epoch, iteration=self.iteration, phase=self.phase,
                           disk_free_bytes=shutil.disk_usage(self.run).free)
                try:
                    command = ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"]
                    lines = subprocess.check_output(command, text=True, timeout=5).strip().splitlines()
                    names = ("index", "uuid", "name", "memory_total_mib", "memory_used_mib", "utilization_percent", "temperature_c", "power_w")
                    row["gpus"] = [dict(zip(names, [value.strip() for value in values])) for values in csv.reader(lines)]
                except (OSError, subprocess.SubprocessError) as exc:
                    row["telemetry_error"] = str(exc)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                self.stop.wait(self.settings["GPU_SAMPLE_SECONDS"])

    def start(self):
        self.thread = threading.Thread(target=self.telemetry, name="gpu-telemetry", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=6)
        self.stream.close()

    def completed_step(self, optimizer):
        now = time.perf_counter()
        wall, waiting = now - self.last_step, self.forward_started - self.last_step
        self.last_step = now
        self.iteration += 1
        self.count += 1
        for key, value in self.last_loss.items():
            self.sums[key] = self.sums.get(key, 0.) + value
        if self.iteration % self.settings["LOG_EVERY_STEPS"] == 0 or self.count == 1:
            row = self.event("step", losses=self.last_loss, gradient_norm_before_clip=self.grad_norm,
                lr=float(optimizer.param_groups[0]["lr"]), betas=list(optimizer.param_groups[0].get("betas", ())),
                batch_frame_ids=self.batch_ids, loss_scope="rank0 local batch",
                observed_step_wall_seconds=wall, input_preparation_seconds=max(0., waiting))
            cuda_memory = dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else None
            self.status("training", cuda_memory=cuda_memory, latest_step_time_utc=row["time_utc"], lr=row["lr"],
                        gradient_norm_before_clip=self.grad_norm, observed_step_wall_seconds=wall)


def install(run, arm, config, *, keep_open=False):
    """Install before the upstream train.py imports its training helpers."""
    from train_utils import train_utils as training
    run = Path(run)
    settings = yaml.safe_load((ROOT / "configs/monitoring.yaml").read_text())
    rank = int(os.environ.get("RANK", "0"))
    monitor = RunMonitor(run, arm, settings) if rank == 0 else None
    original_train, original_epoch = training.train_model, training.train_one_epoch
    original_state, original_clip = training.checkpoint_state, training.clip_grad_norm_
    train_signature, epoch_signature = inspect.signature(original_train), inspect.signature(original_epoch)
    active = dict(model=None, optimizer=None, saved={}, inspection=None)
    total_epochs = config["OPTIMIZATION"]["NUM_EPOCHS"]
    checkpoints = milestones(total_epochs, settings["INSPECTION"]["EPOCH_FRACTIONS"])
    manifest_hash = sha256(run / "run.json")

    def checkpoint_state(*args, **kwargs):
        state = original_state(*args, **kwargs)
        state["run_manifest_sha256"] = manifest_hash
        state["monitoring_rng"] = dict(python=random.getstate(), numpy=np.random.get_state(),
            torch_cpu=torch.random.get_rng_state(),
            torch_cuda_current=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            scope="rank0 snapshot; worker/distributed RNG replay is not guaranteed")
        state["monitoring"] = dict(epoch=monitor.epoch if monitor else state["epoch"],
            phase_epoch_completed=state["epoch"] > 0 and state["epoch"] == (monitor.epoch if monitor else state["epoch"]),
            scope="epoch-boundary resume; step snapshots are inspection/recovery evidence only")
        return state

    def save_checkpoint(state, filename="checkpoint"):
        if rank != 0:
            return
        path = Path(str(filename) + ".pth")
        if path.stem == "latest_model":
            path = path.with_name(f"checkpoint_step_{state['it']:09d}_{time.time_ns()}.pth")
        key = (str(path), state["it"])
        if key in active["saved"]:
            return  # already saved durably before the epoch inspection/barrier
        monitor.status("saving_checkpoint")
        record = atomic_checkpoint(path, state, int(settings["MIN_FREE_GIB"] * 1024**3))
        active["saved"][key] = record
        monitor.event("checkpoint", checkpoint=record, completed_epoch=state["monitoring"]["phase_epoch_completed"])
        monitor.status("training", latest_checkpoint=record)
        if path.stem.startswith("checkpoint_step_"):
            snapshots = sorted(path.parent.glob("checkpoint_step_*.pth"), key=lambda p: p.stat().st_mtime_ns)
            for obsolete in snapshots[:-settings["STEP_CHECKPOINT_KEEP"]]:
                obsolete.unlink()
                monitor.event("step_checkpoint_retired", path=str(obsolete), reason="bounded recovery retention")

    def inspect_epoch(path):
        if active["inspection"] is None or monitor.epoch not in checkpoints:
            return
        monitor.status("inspection", checkpoint=str(path), split="train")
        model = active["model"].module if hasattr(active["model"], "module") else active["model"]
        location = active["inspection"].capture(model, path, monitor.epoch, monitor.iteration)
        monitor.event("inspection", directory=location, split="train", checkpoint_sha256=sha256(path))
        monitor.status("training", latest_inspection=location)

    def clip_grad_norm(parameters, *args, **kwargs):
        norm = original_clip(parameters, *args, **kwargs)
        if not torch.isfinite(norm):
            raise ValueError("Non-finite gradient norm; optimizer update stopped")
        if monitor:
            monitor.grad_norm = float(norm)
        return norm

    def train_one_epoch(*args, **kwargs):
        call = epoch_signature.bind(*args, **kwargs)
        call.apply_defaults()
        model, optimizer, model_func = (call.arguments[key] for key in ("model", "optimizer", "model_func"))
        active.update(model=model, optimizer=optimizer)
        if monitor:
            monitor.epoch = call.arguments["cur_epoch"] + 1
            monitor.iteration = call.arguments["accumulated_iter"]
            monitor.count, monitor.sums = 0, {}
            monitor.last_step = time.perf_counter()
            monitor.status("training")
        start = time.perf_counter()
        def observed_model(current_model, batch):
            if monitor:
                monitor.forward_started = time.perf_counter()
            result = model_func(current_model, batch)
            if not torch.isfinite(result[0]).all():
                raise ValueError("Non-finite training loss; optimizer update stopped")
            if monitor:
                values = {"total": float(result[0].detach())}
                for key, value in result[1].items():
                    if isinstance(value, (int, float)) or isinstance(value, torch.Tensor) and value.numel() == 1:
                        number = float(value)
                        if not math.isfinite(number):
                            raise ValueError(f"Non-finite logged training metric: {key}")
                        values[key] = number
                monitor.last_loss = values
                monitor.batch_ids = [str(fid) for fid in batch.get("frame_id", [])]
            return result
        old_step = optimizer.step
        def step(*a, **kw):
            result = old_step(*a, **kw)
            if monitor:
                monitor.completed_step(optimizer)
            return result
        optimizer.step = step
        call.arguments["model_func"] = observed_model
        call.arguments["ckpt_save_time_interval"] = settings["STEP_CHECKPOINT_SECONDS"]
        try:
            iteration = original_epoch(*call.args, **call.kwargs)
        finally:
            optimizer.step = old_step
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if monitor:
            elapsed = time.perf_counter() - start
            monitor.event("epoch_complete", steps=monitor.count, wall_seconds=elapsed,
                mean_losses={k: v / monitor.count for k, v in monitor.sums.items()} if monitor.count else {})
            directory = Path(call.arguments["ckpt_save_dir"])
            path = directory / f"checkpoint_epoch_{monitor.epoch}.pth"
            save_checkpoint(checkpoint_state(model, optimizer, monitor.epoch, iteration), filename=path.with_suffix(""))
            inspect_epoch(path)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        return iteration

    def train_model(*args, **kwargs):
        call = train_signature.bind(*args, **kwargs)
        call.apply_defaults()
        if call.arguments.get("fp16"):
            raise ValueError("The registered training recipe requires FP32")
        call.arguments["max_ckpt_save_num"] = 2**31 - 1  # preserve every epoch; no upstream pruning
        active.update(model=call.arguments["model"], optimizer=call.arguments["optimizer"])
        try:
            start_epoch = call.arguments["start_epoch"]
            directory = Path(call.arguments["ckpt_save_dir"])
            if any(int(path.stem.split("_")[-1]) > start_epoch for path in directory.glob("checkpoint_epoch_*.pth")):
                raise ValueError("Resume from the latest completed epoch; later epoch artifacts already exist")
            if monitor:
                monitor.total_epochs = total_epochs
                monitor.iteration = call.arguments["start_iter"]
                monitor.epoch = call.arguments["start_epoch"]
                monitor.start()
                monitor.event("run_start", resumed=monitor.iteration > 0, seed=666,
                    monitoring_config_sha256=sha256(ROOT / "configs/monitoring.yaml"))
                if settings["INSPECTION"]["ENABLED"]:
                    active["inspection"] = TrainInspection(run, config, settings["INSPECTION"])
                if monitor.iteration == 0:
                    path = Path(call.arguments["ckpt_save_dir"]) / "checkpoint_initial.pth"
                    save_checkpoint(checkpoint_state(active["model"], active["optimizer"], 0, 0), filename=path.with_suffix(""))
                    inspect_epoch(path)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            result = original_train(*call.args, **call.kwargs)
            if monitor:
                monitor.status("training_complete_pending_final_evaluation")
                monitor.event("training_complete")
            return result
        except BaseException as exc:
            if monitor:
                monitor.event("failure", error=str(exc), traceback=traceback.format_exc())
                monitor.status("failed", error=str(exc))
            raise
        finally:
            if monitor and not keep_open:
                monitor.close()
    training.train_model, training.train_one_epoch = train_model, train_one_epoch
    training.checkpoint_state, training.save_checkpoint = checkpoint_state, save_checkpoint
    training.clip_grad_norm_ = clip_grad_norm
    return monitor
