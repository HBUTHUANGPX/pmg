import importlib.util
import os
from pathlib import Path


def test_worker_compilation_cache_isolated_by_rank_and_run(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1]/"scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("train_root_devpod", scripts/"train_root_devpod.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path/"old-shared-cache"))
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.setenv(key, "previous")
    module.configure_worker_environment(0, 8, str(tmp_path/"run-a/store"))
    first = os.environ["WARP_CACHE_PATH"]
    assert first == str(tmp_path/"run-a/warp-rank-0")
    module.configure_worker_environment(1, 8, str(tmp_path/"run-a/store"))
    assert os.environ["WARP_CACHE_PATH"] == str(tmp_path/"run-a/warp-rank-1")
    assert os.environ["WARP_CACHE_PATH"] != first
    module.configure_worker_environment(0, 8, str(tmp_path/"run-b/store"))
    assert os.environ["WARP_CACHE_PATH"] == str(tmp_path/"run-b/warp-rank-0")
    assert (os.environ["RANK"], os.environ["LOCAL_RANK"], os.environ["WORLD_SIZE"]) == ("0", "0", "8")
