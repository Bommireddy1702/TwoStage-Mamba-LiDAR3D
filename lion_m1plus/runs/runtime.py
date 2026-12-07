"""Finalize persisted execution status and evaluate exactly the registered final checkpoint."""
import json
import os
from pathlib import Path
import runpy

import yaml

from lion_m1plus.data.kitti import ROOT
from .monitoring import atomic_json, timestamp


def finish(run, phase, **fields):
    if int(os.environ.get("RANK", "0")) != 0:
        return
    directory = Path(run) / "monitoring"
    directory.mkdir(exist_ok=True)
    path = directory / "status.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous.update(phase=phase, time_utc=timestamp(), **fields)
    atomic_json(path, previous)


def _execute(action, run, arm, mode, checkpoint, config, script, monitor=None):
    # Check train-only protocol artifacts before spending the training budget.
    from lion_m1plus.eval.counts import load_thresholds
    from lion_m1plus.eval.binding import install
    settings = yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text())
    thresholds = ROOT / settings["COUNT_THRESHOLDS"]
    manifest = json.loads((run / "run.json").read_text())
    load_thresholds(thresholds, config["DATA_CONFIG"], manifest["preparation_sha256"])
    install(run, arm, mode, checkpoint, action, thresholds)
    if action == "train":
        # Upstream's repeat evaluator polls for additional checkpoints after the final epoch.
        # All arms have one fixed final evaluation, so execute it once without the polling delay.
        import test as upstream_test
        from pcdet.config import cfg
        from eval_utils import eval_utils
        def final_only(model, test_loader, args, eval_output_dir, logger, ckpt_dir, dist_test=False):
            epoch = config["OPTIMIZATION"]["NUM_EPOCHS"]
            source = ckpt_dir / f"checkpoint_epoch_{epoch}.pth"
            model.load_params_from_file(filename=source, logger=logger, to_cpu=dist_test)
            model.cuda()
            if monitor:
                monitor.status("final_evaluation")
                monitor.event("final_evaluation_start", checkpoint=str(source))
            else:
                finish(run, "final_evaluation")
            return eval_utils.eval_one_epoch(cfg, args, model, test_loader, epoch, logger,
                dist_test=dist_test, result_dir=eval_output_dir / f"epoch_{epoch}" / "val")
        upstream_test.repeat_eval_ckpt = final_only
    runpy.run_path(script, run_name="__main__")


def execute(action, run, arm, mode, checkpoint, config, script, monitor=None):
    try:
        _execute(action, run, arm, mode, checkpoint, config, script, monitor)
    except BaseException as exc:
        if monitor:
            monitor.event("execution_failed", error=str(exc))
            monitor.status("failed", error=str(exc))
        else:
            finish(run, "failed", error=str(exc))
        raise
    else:
        if monitor:
            monitor.event("run_complete")
            monitor.status("completed", error=None, final_evaluation_complete=True)
        else:
            finish(run, "completed", error=None, final_evaluation_complete=True)
    finally:
        if monitor:
            monitor.close()
