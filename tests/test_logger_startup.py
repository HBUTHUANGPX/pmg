from types import SimpleNamespace
import sys

import pytest

from md_pmg.training import _start_logger


def test_cloud_refreshes_login_before_each_stage(monkeypatch, tmp_path):
    calls = []
    sdk = SimpleNamespace(login=lambda **kw: calls.append(("login", kw)),
                          init=lambda **kw: calls.append(("init", kw)) or SimpleNamespace(id="new"))
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    opts = dict(swanlab=True, swanlab_project="test", swanlab_mode="cloud")
    for stage in ("tokenizer", "generator"):
        logger, run_id = _start_logger(opts, {}, tmp_path/stage, None, None, 0, 1)
        assert logger is sdk and run_id == "new"
    assert [x[0] for x in calls] == ["login", "init", "login", "init"]
    assert calls[0][1] == {"relogin": True}


def test_logger_failure_is_broadcast_before_rank_zero_raises(monkeypatch, tmp_path):
    events = []
    def fail(**kwargs):
        raise RuntimeError("401 Unauthorized")
    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=fail))
    monkeypatch.setattr("md_pmg.training.dist.broadcast_object_list",
                        lambda values, src: events.append(values[0]))
    with pytest.raises(RuntimeError, match="SwanLab startup failed.*401"):
        _start_logger(dict(swanlab=True, swanlab_project="test", swanlab_mode="offline"),
                      {}, tmp_path, None, None, 0, 8)
    assert len(events) == 1 and "401" in events[0]


def test_peer_receives_startup_failure_without_entering_training(monkeypatch, tmp_path):
    def broadcast(values, src):
        values[0] = "RuntimeError: 401 Unauthorized"
    monkeypatch.setattr("md_pmg.training.dist.broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match="SwanLab startup failed.*401"):
        _start_logger(dict(swanlab=True), {}, tmp_path, None, None, 3, 8)
