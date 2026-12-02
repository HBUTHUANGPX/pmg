import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_sequence.py"
SPEC = importlib.util.spec_from_file_location("train_sequence", SCRIPT)
sequence = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(sequence)


def _distributed(monkeypatch, state):
    monkeypatch.setattr(sequence.dist, "is_initialized", lambda: state["initialized"])
    monkeypatch.setattr(
        sequence.dist,
        "destroy_process_group",
        lambda: state["events"].append("destroy"),
    )


def _empty_cache(monkeypatch, state):
    real_empty_cache = sequence.torch.cuda.empty_cache

    def record_and_call():
        state["events"].append("empty_cache")
        real_empty_cache()

    monkeypatch.setattr(sequence.torch.cuda, "empty_cache", record_and_call)


def test_runs_stages_in_order_with_first_stage_resume_and_shared_overrides(
        monkeypatch, capsys):
    state = {"initialized": True, "events": [], "loaded": [], "trained": []}
    overrides = ["train.steps=1", "train.swanlab=false"]

    def load_settings(path, applied):
        state["loaded"].append((path, applied))
        return {"stage": Path(path).stem, "source": path}

    def train(settings, resume=None):
        assert state["events"].count("destroy") == 0
        state["trained"].append((settings, resume))
        return f"{settings['stage']}-final.pt"

    _distributed(monkeypatch, state)
    _empty_cache(monkeypatch, state)
    monkeypatch.setattr(sequence, "load_settings", load_settings)
    monkeypatch.setattr(sequence, "train", train)
    monkeypatch.setattr(sequence.gc, "collect",
                        lambda: state["events"].append("gc"))
    monkeypatch.setenv("RANK", "0")

    sequence.main([
        "--config", "tokenizer.yaml",
        "--config", "generator.yaml",
        "--set", overrides[0],
        "--set", overrides[1],
        "--resume", "tokenizer-step.pt",
    ])

    assert state["loaded"] == [
        ("tokenizer.yaml", overrides),
        ("generator.yaml", overrides),
    ]
    assert state["trained"] == [
        ({"stage": "tokenizer", "source": "tokenizer.yaml"},
         "tokenizer-step.pt"),
        ({"stage": "generator", "source": "generator.yaml"}, None),
    ]
    assert state["events"].count("destroy") == 1
    assert state["events"].count("empty_cache") == 2
    assert "Completed tokenizer: tokenizer-final.pt" in capsys.readouterr().out


def test_training_failure_propagates_and_destroys_process_group(monkeypatch):
    state = {"initialized": True, "events": [], "trained": []}

    def load_settings(path, applied):
        return {"stage": Path(path).stem}

    def train(settings, resume=None):
        state["trained"].append(settings["stage"])
        if settings["stage"] == "generator":
            raise RuntimeError("generator failed")
        return "tokenizer-final.pt"

    _distributed(monkeypatch, state)
    monkeypatch.setattr(sequence, "load_settings", load_settings)
    monkeypatch.setattr(sequence, "train", train)

    with pytest.raises(RuntimeError, match="generator failed"):
        sequence.main([
            "--config", "tokenizer.yaml",
            "--config", "generator.yaml",
        ])

    assert state["trained"] == ["tokenizer", "generator"]
    assert state["events"] == ["destroy"]


def test_uninitialized_process_group_is_not_destroyed(monkeypatch):
    state = {"initialized": False, "events": []}
    _distributed(monkeypatch, state)
    monkeypatch.setattr(sequence, "load_settings",
                        lambda path, applied: {"stage": Path(path).stem})
    monkeypatch.setattr(sequence, "train", lambda settings, resume=None: "final.pt")

    sequence.main(["--config", "tokenizer.yaml"])

    assert state["events"] == []


def test_help_documents_shared_override_semantics(capsys):
    with pytest.raises(SystemExit) as stopped:
        sequence.main(["--help"])

    assert stopped.value.code == 0
    output = capsys.readouterr().out
    assert "applied independently to every listed stage config" in output
    assert "first listed stage only" in output
