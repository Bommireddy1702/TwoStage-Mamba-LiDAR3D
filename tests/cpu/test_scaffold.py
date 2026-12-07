"""Scaffold integrity and polling behaviour without CUDA or external network."""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIN = 'f7cbdf97e805de3d6beff5f1995e45926680ad4f'


def run(cwd, *args, env=None):
    return subprocess.check_output(args, cwd=cwd, text=True, env=env).strip()


def test_submodule_pin():
    assert run(ROOT, 'git', 'ls-files', '--stage', 'external/LION').split()[:2] == ['160000', PIN]
    assert 'https://github.com/happinesslz/LION.git' in (ROOT / '.gitmodules').read_text()


@pytest.mark.parametrize('path', ['data/frame.txt', 'datasets/kitti/frame.txt',
    'checkpoints/model.pth', 'sample.pkl', 'checkpoint.pt', 'sample.bin',
    'outputs/predictions.txt', 'logs/train.txt', '.env', 'weights.ckpt'])
def test_artifacts_ignored(path):
    assert run(ROOT, 'git', 'check-ignore', path) == path


def test_no_tracked_artifacts():
    paths = run(ROOT, 'git', 'ls-files').splitlines()
    banned = {'.pkl', '.pickle', '.pth', '.pt', '.ckpt', '.bin', '.npy', '.npz'}
    assert not [p for p in paths if Path(p).suffix in banned or p.startswith(('data/', 'datasets/', 'checkpoints/'))]


@pytest.fixture
def repo(tmp_path):
    remote = tmp_path / 'remote.git'
    local = tmp_path / 'checkout'
    run(tmp_path, 'git', 'init', '--bare', str(remote))
    run(tmp_path, 'git', 'init', '-b', 'main', str(local))
    run(local, 'git', 'config', 'user.name', 'Test')
    run(local, 'git', 'config', 'user.email', 'test@example.invalid')
    run(local, 'git', 'commit', '--allow-empty', '-m', 'initial')
    run(local, 'git', 'remote', 'add', 'origin', str(remote))
    run(local, 'git', 'push', '-u', 'origin', 'main')
    return local


def watch(repo, role, *args):
    import sys
    return run(repo, sys.executable, str(ROOT / 'scripts/watch_commits.py'), role, *args)


def commit(repo, subject, branch='main'):
    run(repo, 'git', 'commit', '--allow-empty', '-m', subject)
    sha = run(repo, 'git', 'rev-parse', 'HEAD')
    run(repo, 'git', 'push', 'origin', branch)
    return sha


def test_builder_discovers_existing_review_and_requires_ack(repo):
    assert watch(repo, 'builder', '--once') == 'NO_NEW_REVIEWS'
    sha = commit(repo, '[T00][r1][REVIEW:APPROVED] scaffold')
    assert sha in watch(repo, 'builder', '--once')
    assert sha in watch(repo, 'builder', '--once')  # Discovery never loses an unhandled review.
    watch(repo, 'builder', '--ack', sha)
    assert watch(repo, 'builder', '--once') == 'NO_NEW_REVIEWS'
    newer = commit(repo, '[T01][r1][REVIEW:CHANGES_REQUESTED] interface')
    assert newer in watch(repo, 'builder', '--once')


def test_reviewer_sees_ready_on_task_branch(repo):
    run(repo, 'git', 'switch', '-c', 'build/T00-scaffold')
    sha = commit(repo, '[T00][r1][READY_FOR_REVIEW] scaffold', 'build/T00-scaffold')
    assert sha in watch(repo, 'reviewer', '--once')
    watch(repo, 'reviewer', '--ack', sha)
    assert watch(repo, 'reviewer', '--once') == 'NO_NEW_COMMITS'


def test_zero_timeout_still_polls_once(repo):
    import sys
    env = dict(os.environ, MAX_MIN='0')
    assert run(repo, sys.executable, str(ROOT / 'scripts/watch_commits.py'),
               'builder', env=env) == 'NO_NEW_REVIEWS'


def test_watcher_in_linked_worktree(repo, tmp_path):
    worktree = tmp_path / 'linked'
    run(repo, 'git', 'worktree', 'add', '-b', 'test-linked', str(worktree))
    sha = commit(repo, '[T00][r1][REVIEW:APPROVED] worktree')
    assert sha in watch(worktree, 'builder', '--once')
    watch(worktree, 'builder', '--ack', sha)
    assert watch(worktree, 'builder', '--once') == 'NO_NEW_REVIEWS'


def test_fetch_error_is_not_reported_as_no_reviews(repo):
    import sys
    run(repo, 'git', 'remote', 'set-url', 'origin', '/nonexistent/missing-remote.git')
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/watch_commits.py'),
        'builder', '--once'], cwd=repo, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'NO_NEW_REVIEWS' not in result.stdout


def test_builder_reports_audit_until_explicit_ack(repo):
    sha = commit(repo, '[AUDIT] Verify merged scaffold')
    assert sha in watch(repo, 'builder', '--once')
    assert sha in watch(repo, 'builder', '--once')
    watch(repo, 'builder', '--ack', sha)
    assert watch(repo, 'builder', '--once') == 'NO_NEW_REVIEWS'
    newer = commit(repo, '[AUDIT] Follow-up on merged scaffold')
    hits = watch(repo, 'builder', '--once')
    assert newer in hits
    assert sha not in hits
