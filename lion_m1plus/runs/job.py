"""Detached server jobs with persistent console/exit status; query again whenever needed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .monitoring import atomic_json, timestamp


def start(directory, command, run=None):
    directory = Path(directory).resolve()
    if not command or not all(isinstance(part, str) for part in command):
        raise ValueError("Supply a command as separate arguments after --")
    directory.mkdir(parents=True, exist_ok=False)
    spec = dict(command=command, cwd=str(Path.cwd()), run_dir=str(Path(run).resolve()) if run else None,
                submitted_utc=timestamp())
    (directory / "launch.json").write_text(json.dumps(spec, indent=2) + "\n")
    with (directory / "console.log").open("xb") as stream:
        worker = subprocess.Popen([sys.executable, "-u", "-m", "lion_m1plus.runs.job", "_worker", str(directory)],
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    (directory / "worker.pid").write_text(str(worker.pid) + "\n")
    return dict(job_dir=str(directory), worker_pid=worker.pid, console=str(directory / "console.log"))


def work(directory):
    directory = Path(directory)
    spec = json.loads((directory / "launch.json").read_text())
    state = dict(phase="running", worker_pid=os.getpid(), started_utc=timestamp())
    atomic_json(directory / "status.json", state)
    try:
        child = subprocess.Popen(spec["command"], cwd=spec["cwd"], stdin=subprocess.DEVNULL)
        state["command_pid"] = child.pid
        atomic_json(directory / "status.json", state)
        code = child.wait()
        state.update(phase="completed" if code == 0 else "failed", exit_code=code, finished_utc=timestamp())
    except BaseException as exc:
        state.update(phase="failed", error=str(exc), finished_utc=timestamp())
        atomic_json(directory / "status.json", state)
        raise
    atomic_json(directory / "status.json", state)
    return code


def status(directory):
    directory = Path(directory)
    spec = json.loads((directory / "launch.json").read_text())
    state_path = directory / "status.json"
    value = json.loads(state_path.read_text()) if state_path.exists() else dict(phase="launching")
    pid_path = directory / "worker.pid"
    if pid_path.exists():
        pid = int(pid_path.read_text())
        try:
            os.killpg(pid, 0)
            value["process_group_alive"] = True
        except ProcessLookupError:
            value["process_group_alive"] = False
        except PermissionError:
            value["process_group_alive"] = None
    if value["phase"] in ("running", "launching") and value.get("process_group_alive") is False:
        value["phase"] = "interrupted_without_exit_record"
    if spec.get("run_dir"):
        progress = Path(spec["run_dir"]) / "monitoring/status.json"
        if progress.exists():
            value["training"] = json.loads(progress.read_text())
        telemetry = Path(spec["run_dir"]) / "monitoring/telemetry.jsonl"
        if telemetry.exists():
            # Read only a bounded tail even after a multi-day run.
            with telemetry.open("rb") as stream:
                stream.seek(max(0, telemetry.stat().st_size - 16384))
                lines = stream.read().splitlines()
            if lines:
                try:
                    value["latest_gpu_sample"] = json.loads(lines[-1])
                except ValueError:
                    value["latest_gpu_sample"] = None  # sample may currently be flushing
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("start")
    launch.add_argument("--job-dir", type=Path, required=True)
    launch.add_argument("--run-dir", type=Path)
    launch.add_argument("command", nargs=argparse.REMAINDER)
    poll = commands.add_parser("status")
    poll.add_argument("job_dir", type=Path)
    worker = commands.add_parser("_worker")
    worker.add_argument("job_dir", type=Path)
    args = parser.parse_args()
    if args.action == "start":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        print(json.dumps(start(args.job_dir, command, args.run_dir), indent=2))
    elif args.action == "status":
        print(json.dumps(status(args.job_dir), indent=2))
    else:
        raise SystemExit(work(args.job_dir))


if __name__ == "__main__":
    main()
