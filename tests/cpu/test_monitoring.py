"""CPU-reference checks for persistent observations around the actual pinned training loop."""
import ast
import contextlib
from copy import deepcopy
import glob
import json
import logging
import os
from pathlib import Path
import random
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from lion_m1plus.data.kitti import ROOT, sha256
from lion_m1plus.runs import monitoring, probes, job
from lion_m1plus.eval import binding
from lion_m1plus.diagnostics.recorder import DiagnosticsRecorder
from lion_m1plus.diagnostics.analyze import spearman


def test_atomic_checkpoint_preserves_existing_and_no_partial_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "epoch.pth"
    record = monitoring.atomic_checkpoint(path, dict(weight=torch.arange(5)))
    assert record["sha256"] == sha256(path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        monitoring.atomic_checkpoint(path, {})
    assert path.read_bytes() == original
    monkeypatch.setattr(monitoring.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="space"):
        monitoring.atomic_checkpoint(tmp_path / "no_space.pth", {})
    monkeypatch.setattr(monitoring.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))
    def broken_save(state, stream):
        stream.write(b"partial")
        raise RuntimeError("interrupted save")
    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(RuntimeError):
        monitoring.atomic_checkpoint(tmp_path / "interrupted.pth", {})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["epoch.pth"]


class Bar:
    def __init__(self, iterable=(), **kwargs):
        self.iterable = iterable
        self.format_dict = dict(elapsed=1000.)  # force periodic step snapshots in a tiny run
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def __iter__(self): return iter(self.iterable)
    def update(self, *args): pass
    def set_postfix(self, *args, **kwargs): pass
    def close(self): pass


class Meter:
    def __init__(self): self.reset()
    def reset(self): self.val = self.avg = 0.
    def update(self, value): self.val = self.avg = value


def pinned_training(monkeypatch):
    path = ROOT / "external/LION/tools/train_utils/train_utils.py"
    nodes = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)]
    module = ModuleType("train_utils.train_utils")
    module.__dict__.update(torch=torch, glob=glob, os=os, time=time, contextlib=contextlib,
        clip_grad_norm_=torch.nn.utils.clip_grad_norm_, tqdm=SimpleNamespace(tqdm=Bar, trange=lambda a,b,**kw: Bar(range(a,b))),
        common_utils=SimpleNamespace(AverageMeter=Meter), commu_utils=SimpleNamespace(average_reduce_value=lambda v: v))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), module.__dict__)
    monkeypatch.setitem(sys.modules, "train_utils", SimpleNamespace(train_utils=module))
    return module


def settings(tmp_path, monkeypatch, inspection=False):
    config = yaml.safe_load((ROOT / "configs/monitoring.yaml").read_text())
    config.update(MIN_FREE_GIB=0, LOG_EVERY_STEPS=1)
    config["INSPECTION"]["ENABLED"] = inspection
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/monitoring.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr(monitoring, "ROOT", tmp_path)
    return config


def train_args(model, optimizer, directory, loss_nonfinite=False):
    loader = [dict(x=torch.tensor([[1., 2.]]), frame_id=["000001"])] * 2
    def model_func(model, batch):
        loss = model(batch["x"]).square().mean()
        if loss_nonfinite:
            loss = loss * float("nan")
        return loss, dict(loss_reg=loss.detach()), {}
    return dict(model=model, optimizer=optimizer, train_loader=loader, model_func=model_func,
        lr_scheduler=SimpleNamespace(step=lambda _: None), optim_cfg=SimpleNamespace(GRAD_NORM_CLIP=10),
        start_epoch=0, total_epochs=2, start_iter=0, rank=0, tb_log=None, ckpt_save_dir=directory,
        logger=logging.getLogger("test"), logger_iter_interval=1, ckpt_save_time_interval=300,
        cfg={})


@pytest.mark.parametrize("arm", ["R0", "R0-ft"])
def test_pinned_training_monitor_is_observational_and_saves_valid_epochs(tmp_path, monkeypatch, arm):
    training = pinned_training(monkeypatch)
    settings(tmp_path, monkeypatch)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text('{}')
    directory = run / "ckpt"
    directory.mkdir()
    torch.manual_seed(19)
    class ToyLinear(torch.nn.Linear):
        pass
    model = ToyLinear(2, 1)
    expected = deepcopy(model)
    expected_opt = torch.optim.Adam(expected.parameters(), lr=.001)
    for _ in range(4):
        expected_opt.zero_grad()
        loss = expected(torch.tensor([[1., 2.]])).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(expected.parameters(), 10)
        expected_opt.step()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    if arm == "R0-ft":
        from lion_m1plus.runs.finetune_entry import install_training_hooks
        package = sys.modules["train_utils"]
        package.optimization = SimpleNamespace()
        monkeypatch.setitem(sys.modules, "pcdet.utils", SimpleNamespace(common_utils=SimpleNamespace()))
        install_training_hooks(SimpleNamespace(build_network=lambda: model), type(model), SimpleNamespace(LOCAL_RANK=0),
            dict(epochs=2, seed=666), run, resume=True)
    monitoring.install(run, arm, dict(OPTIMIZATION=dict(NUM_EPOCHS=2)))
    training.train_model(**train_args(model, optimizer, directory))
    for a, b in zip(model.parameters(), expected.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert len(optimizer.param_groups) == 1
    assert {p.name for p in directory.glob('checkpoint_epoch_*.pth')} == {'checkpoint_epoch_1.pth', 'checkpoint_epoch_2.pth'}
    assert len(list(directory.glob('checkpoint_step_*.pth'))) == 3
    initial = torch.load(directory / 'checkpoint_initial.pth')
    final = torch.load(directory / 'checkpoint_epoch_2.pth')
    assert initial['epoch'] == 0 and not initial['monitoring']['phase_epoch_completed']
    assert final['epoch'] == 2 and final['it'] == 4 and final['monitoring']['phase_epoch_completed']
    assert final['run_manifest_sha256'] == sha256(run / 'run.json')
    if arm == "R0-ft":
        assert final["fine_tune_run_sha256"] == final["run_manifest_sha256"]
    assert final['monitoring_rng']['torch_cpu'].dtype == torch.uint8
    status = json.loads((run / 'monitoring/status.json').read_text())
    assert status['phase'] == 'training_complete_pending_final_evaluation'
    assert status['latest_checkpoint']['sha256'] == sha256(directory / 'checkpoint_epoch_2.pth')
    events = [json.loads(line) for line in (run / 'monitoring/events.jsonl').read_text().splitlines()]
    assert len([e for e in events if e['event'] == 'epoch_complete']) == 2
    assert len([e for e in events if e['event'] == 'step']) == 4
    assert all(e['gradient_norm_before_clip'] is not None for e in events if e['event'] == 'step')
    assert (run / 'monitoring/telemetry.jsonl').is_file()


def test_nonfinite_loss_stops_before_update_and_records_failure(tmp_path, monkeypatch):
    training = pinned_training(monkeypatch)
    settings(tmp_path, monkeypatch)
    run = tmp_path / 'run'; run.mkdir()
    (run / 'run.json').write_text('{}')
    directory = run / 'ckpt'; directory.mkdir()
    model = torch.nn.Linear(2,1)
    before = deepcopy(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters())
    monitoring.install(run, 'R0', dict(OPTIMIZATION=dict(NUM_EPOCHS=2)))
    with pytest.raises(ValueError, match='Non-finite'):
        training.train_model(**train_args(model, optimizer, directory, True))
    assert not optimizer.state
    for key, tensor in before.items():
        assert torch.equal(tensor, model.state_dict()[key])
    assert json.loads((run / 'monitoring/status.json').read_text())['phase'] == 'failed'


def test_probe_restores_rng_mixed_training_flags_and_bn_buffers_on_exception():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout())
    model.train(); model[1].eval()
    flags = [m.training for m in model.modules()]
    before = deepcopy(model.state_dict())
    random.seed(4); np.random.seed(4); torch.manual_seed(4)
    states = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    with pytest.raises(RuntimeError):
        with probes.preserve_training_state(model):
            assert not model.training and not torch.is_grad_enabled()
            random.random(); np.random.rand(); torch.rand(3)
            model(torch.ones(2,2))
            raise RuntimeError('probe failed')
    assert [m.training for m in model.modules()] == flags
    assert random.getstate() == states[0]
    assert np.array_equal(np.random.get_state()[1], states[1][1])
    assert torch.equal(torch.random.get_rng_state(), states[2])
    for key, value in before.items(): assert torch.equal(value, model.state_dict()[key])
    assert probes.milestones(80,[.1,.25,.5,.75,1.]) == {0,1,8,20,40,60,80}
    ids = [f'{i:06d}' for i in range(40)]
    assert probes.select_frames(ids,3,666) == probes.select_frames(ids[::-1],3,666)


def test_real_bev_plot_and_frame_artifacts(tmp_path, monkeypatch):
    from PIL import Image
    class Detector(torch.nn.Module):
        def forward(self, batch):
            return [dict(pred_boxes=torch.tensor([[10.,0,0,4,2,2,0]]), pred_scores=torch.tensor([.6]),
                         pred_labels=torch.tensor([1]))], {}
    class Dataset:
        sample_id_list = ['a']
        def __getitem__(self, index): return {}
        def collate_batch(self, samples):
            return dict(frame_id=['a'], batch_size=1, points=torch.tensor([[0.,10,0,0,.5]]),
                        gt_boxes=torch.tensor([[[10.,0,0,4,2,2,0,1]]]))
    fake = SimpleNamespace(load_data_to_gpu=lambda batch: None)
    monkeypatch.setitem(sys.modules, 'pcdet.models', fake)
    inspection = object.__new__(probes.TrainInspection)
    inspection.run, inspection.frame_ids, inspection.settings = tmp_path, ['a'], dict(PLOT_MAX_POINTS=5000)
    inspection.dataset = Dataset()
    (tmp_path / 'inspection_frames.json').write_text('{}')
    checkpoint = tmp_path / 'checkpoint_initial.pth'; checkpoint.write_bytes(b'checkpoint')
    model = Detector().train()
    result = tmp_path / inspection.capture(model, checkpoint, 0, 0)
    assert model.training and not model._forward_hooks and not model._forward_pre_hooks
    report = json.loads((result / 'predictions.json').read_text())
    assert report['split'] == 'train' and report['checkpoint_sha256'] == sha256(checkpoint)
    assert np.load(result / 'a.npz')['gt_boxes'].shape == (1,8)
    with Image.open(result / 'a.png') as picture: assert picture.size == (1120,980)
    assert (result / 'diagnostics/C/final__pred_boxes.pt').is_file()


@pytest.mark.parametrize('exit_code', [0,7])
def test_detached_job_records_exit_and_console(tmp_path, exit_code):
    directory = tmp_path / 'job'
    record = job.start(directory, [sys.executable, '-c', f'print("observed output", flush=True); raise SystemExit({exit_code})'])
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        state = job.status(directory)
        if state['phase'] in ('completed','failed'): break
        time.sleep(.1)
    assert state['phase'] == ('completed' if exit_code == 0 else 'failed')
    assert state['exit_code'] == exit_code
    assert 'observed output' in Path(record['console']).read_text()


def test_offset_axis_and_chunk_concatenation_with_two_rois(tmp_path):
    recorder = DiagnosticsRecorder(tmp_path, ['a','b'])
    values = torch.arange(2*2*2*3).reshape(2,2,2,3)
    for _ in range(2):
        recorder.record('diag/delta_offset', values, ['a','b'], tier='A')
    recorder.flush_frame('a')
    assert 'a' not in recorder._a
    recorder.flush()
    actual = torch.load(tmp_path / 'A/a/diag__delta_offset.pt')
    assert actual.shape == (2,2,2,3)
    assert torch.equal(actual, torch.cat([values[:,:,0:1],values[:,:,0:1]],2))
    assert spearman([1,1,2,2],[1,2,1,2]) == pytest.approx(0.)


def test_t_effect_failure_cannot_pass_smoke():
    from lion_m1plus.envcheck.two_stage_smoke import require_effect
    with pytest.raises(ValueError,match='T-effect failed'):
        require_effect(dict(passed=False))
    require_effect(dict(passed=True))


def test_evaluation_binding_rejects_mismatched_checkpoint_and_predictions(tmp_path):
    run = tmp_path / 'run'; (run / 'cfgs').mkdir(parents=True)
    (run / 'run.json').write_text(json.dumps(dict(arm='R0',preparation_sha256='prepared')))
    (run / 'cfgs/R0.yaml').write_text('a: 1')
    thresholds = tmp_path / 'thresholds.json'; thresholds.write_text('{}')
    checkpoint = run / 'checkpoint_epoch_80.pth'
    torch.save(dict(epoch=80, run_manifest_sha256=sha256(run / 'run.json')), checkpoint)
    expected = binding.identity(run,'R0','official',checkpoint,thresholds)
    result = tmp_path / 'result.pkl'; result.write_bytes(b'predictions')
    record = dict(expected,result_sha256=sha256(result),parameters=dict(total=18,head=8),frame_count=3769)
    record_path = tmp_path / 'prediction_binding.json'
    record_path.write_text(json.dumps(record))
    assert binding.validate(result,expected)['parameters'] == dict(total=18,head=8)
    for key in ('checkpoint_sha256','config_sha256','preparation_sha256','count_thresholds_sha256'):
        bad = dict(record); bad[key] = 'changed'; record_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError,match='provenance'): binding.validate(result,expected)
    record_path.write_text(json.dumps(record)); result.write_bytes(b'changed predictions')
    with pytest.raises(ValueError,match='provenance'): binding.validate(result,expected)
    torch.save(dict(epoch=79,run_manifest_sha256=sha256(run / 'run.json')),checkpoint)
    with pytest.raises(ValueError,match='final epoch'): binding.identity(run,'R0','official',checkpoint,thresholds)


def test_evaluation_hook_binds_only_final_outputs(tmp_path, monkeypatch):
    import pickle
    from lion_m1plus.data.kitti import load_splits, CLASSES
    run = tmp_path / 'run'; (run / 'cfgs').mkdir(parents=True)
    (run / 'run.json').write_text(json.dumps(dict(arm='R0',preparation_sha256='prepared')))
    (run / 'cfgs/R0.yaml').write_text('a: 1')
    threshold = tmp_path / 'thresholds.json'; threshold.write_text('{}')
    checkpoint = run / 'checkpoint_epoch_80.pth'
    torch.save(dict(epoch=80,run_manifest_sha256=sha256(run / 'run.json')), checkpoint)
    destination = tmp_path / 'evaluation'
    calls = []
    def original(cfg, args, model, dataloader, epoch_id, logger, dist_test=False, result_dir=None):
        calls.append(epoch_id)
        result_dir.mkdir()
        rows = [dict(frame_id=fid,name=np.array([],dtype=str),boxes_lidar=np.zeros((0,7)),score=np.zeros(0))
                for fid in load_splits()['val']]
        (result_dir / 'result.pkl').write_bytes(pickle.dumps(rows))
        return {f'{name}_{metric}/{difficulty}_R40': 0. for name in CLASSES for metric in ('3d','bev')
                for difficulty in ('easy','moderate','hard')}
    module = SimpleNamespace(eval_one_epoch=original)
    monkeypatch.setitem(sys.modules,'eval_utils',SimpleNamespace(eval_utils=module))
    binding.install(run,'R0','official',checkpoint,'evaluate',threshold)
    cfg = SimpleNamespace(MODEL=SimpleNamespace(POST_PROCESSING=SimpleNamespace(NMS_CONFIG=SimpleNamespace(NMS_POST_MAXSIZE=100))))
    model = torch.nn.Module(); model.vfe = torch.nn.Linear(2,2); model.roi_head = torch.nn.BatchNorm1d(2)
    with pytest.raises(ValueError, match='Intermediate'):
        module.eval_one_epoch(cfg,None,model,None,79,None,result_dir=destination)
    assert not calls and not destination.exists()
    module.eval_one_epoch(cfg,None,model,None,80,None,result_dir=destination)
    expected = binding.identity(run,'R0','official',checkpoint,threshold)
    record = binding.validate(destination / 'result.pkl',expected)
    assert record['parameters'] == dict(total=10,head=4)
    assert record['prediction_check']['frames'] == 3769
    assert record['official_metrics']['ap_3d_r40']['Car']['Moderate'] == 0.
    with pytest.raises(FileExistsError):
        module.eval_one_epoch(cfg,None,model,None,80,None,result_dir=destination)


def test_monitor_lives_through_final_evaluation_and_closes_on_completion(tmp_path, monkeypatch):
    from lion_m1plus.runs import runtime
    monitor = monitoring.RunMonitor(tmp_path, 'R0', dict(GPU_SAMPLE_SECONDS=15))
    monitor.start()
    def evaluate(*args):
        assert monitor.thread.is_alive() and not monitor.stream.closed
        monitor.status('final_evaluation')
    monkeypatch.setattr(runtime, '_execute', evaluate)
    runtime.execute('train',tmp_path,'R0','official',None,{},'test-only',monitor=monitor)
    status = json.loads((tmp_path / 'monitoring/status.json').read_text())
    assert status['phase'] == 'completed' and status['final_evaluation_complete']
    assert monitor.stream.closed and not monitor.thread.is_alive()
