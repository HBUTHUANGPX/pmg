import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from md_pmg import training
from md_pmg.config import LossConfig
from md_pmg.metrics import GENERATOR_NAMES, MOTION_NAMES


ROOT = Path(__file__).resolve().parents[1]
GENERATOR_TERMS = training._GENERATOR_TERM_NAMES


def _expected_generator_total(weights, step):
    values = {
        "root": 1., "latent": 2., "body": 3., "goal": 4., "joint": .5,
        "root_rotation": .6, "fk_position": .7, "fk_rotation": .8,
        "velocity": .9, "acceleration": 1.1, "velocity_consistency": 10.,
        "sliding": 20., "penetration": 30., "heading": 40., "joint_seam": 50.,
    }
    ramp = min(1., step/max(weights.auxiliary_warmup, 1))
    total = (20/84*values["root"] + 64/84*values["latent"]
             + values["body"] + values["goal"])
    for name in ("joint", "root_rotation", "fk_position", "fk_rotation",
                 "velocity", "acceleration", "heading", "joint_seam"):
        total += getattr(weights, name)*values[name]
    for name in ("velocity_consistency", "sliding", "penetration"):
        total += getattr(weights, name)*values[name]*ramp
    return total, values


def test_generator_weighted_terms_include_every_loss_and_ramp_by_row_step():
    weights = LossConfig(joint=.11, root_rotation=.12, fk_position=.13,
                         fk_rotation=.14, velocity=.15, acceleration=.16,
                         velocity_consistency=.17, sliding=.18, penetration=.19,
                         heading=.21, joint_seam=.22, auxiliary_warmup=10)
    step = 5
    _, values = _expected_generator_total(weights, step)
    weighted = training._generator_weighted_losses(values, weights, step)

    assert tuple(weighted) == GENERATOR_TERMS
    assert set(weighted) == {
        "root", "latent", "body", "goal", "joint", "root_rotation",
        "fk_position", "fk_rotation", "velocity", "acceleration",
        "velocity_consistency", "sliding", "penetration", "heading", "joint_seam",
    }
    expected = {
        "root": values["root"]*20/84,
        "latent": values["latent"]*64/84,
        "body": values["body"],
        "goal": values["goal"],
        "joint": values["joint"]*.11,
        "root_rotation": values["root_rotation"]*.12,
        "fk_position": values["fk_position"]*.13,
        "fk_rotation": values["fk_rotation"]*.14,
        "velocity": values["velocity"]*.15,
        "acceleration": values["acceleration"]*.16,
        "velocity_consistency": values["velocity_consistency"]*.17*.5,
        "sliding": values["sliding"]*.18*.5,
        "penetration": values["penetration"]*.19*.5,
        "heading": values["heading"]*.21,
        "joint_seam": values["joint_seam"]*.22,
    }
    assert weighted == pytest.approx(expected)

    total, values = _expected_generator_total(weights, step)
    assert sum(weighted.values()) == pytest.approx(total)
    later = training._generator_weighted_losses(values, weights, 20)
    for name in ("velocity_consistency", "sliding", "penetration"):
        assert later[name] == pytest.approx(weighted[name]*2)
    for name in set(GENERATOR_TERMS)-{"velocity_consistency", "sliding", "penetration"}:
        assert later[name] == pytest.approx(weighted[name])


def test_tokenizer_diagnostic_names_and_term_order_are_unchanged():
    assert training._TOKENIZER_TERM_NAMES == (
        "reconstruction", "joint", "root_rotation", "fk_position", "fk_rotation",
        "velocity_consistency", "sliding",
    )
    assert GENERATOR_NAMES[:len(MOTION_NAMES)] == MOTION_NAMES


def test_small3812_generator_logging_and_candidate_settings():
    settings = yaml.safe_load((ROOT/"configs/small3812_generator.yaml").read_text())
    tokenizer = yaml.safe_load((ROOT/"configs/small3812_tokenizer.yaml").read_text())

    assert settings["output"].endswith(
        "/md_pmg/small3812-heading-seam-v1-20261021/generator")
    assert settings["tokenizer_checkpoint"] == tokenizer["output"]+"/step-0100000.pt"
    assert settings["loss"]["heading"] == 0.
    assert settings["loss"]["joint_seam"] == .1
    assert settings["train"]["log_every"] == 1
    assert settings["train"]["log_flush_every"] == 10
    assert settings["train"]["motion_metrics"] is True
    assert settings["train"]["swanlab_run_id"] is None


def test_generator_diagnostics_and_weighted_rows_survive_deferred_flush(
        tmp_path, config, monkeypatch):
    settings = yaml.safe_load((ROOT/"configs/small3812_generator.yaml").read_text())
    settings.update(cache="unused", urdf="unused.urdf", output=str(tmp_path/"generator"),
                    model=asdict(config))
    settings["loss"].update(penetration=0.)
    weights = LossConfig(**settings["loss"])
    settings["train"].update(device="cpu", steps=4, batch_size=3, microbatch=2,
                             history_lengths=[4], generation_lengths=[8],
                             max_frames=12, log_every=2, log_flush_every=10,
                             checkpoint_every=4, swanlab=True)

    class DummyCorpus:
        device = torch.device("cpu")
        manifest = {"urdf_sha256": "unused"}
        scene = object()
        allocation = [12]

        def __init__(self, *args, **kwargs):
            pass

        def validate_length(self, length):
            pass

        def allocate(self, batch, length, seed, step):
            return [3]

        def sample(self, size, length, history):
            return {}

    class DummySkeleton(torch.nn.Module):
        urdf = "unused"

        def __init__(self, path):
            super().__init__()

    class DummyStats(torch.nn.Module):
        def __init__(self, config=None):
            super().__init__()

    class DummyGenerator(torch.nn.Module):
        def __init__(self, model_config, tokenizer, stats):
            super().__init__()
            self.tokenizer = tokenizer
            self.weight = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, request, latent):
            base = self.weight.expand(2)
            return base, base.clone(), base.clone()

    diagnostic_calls = []

    def fake_generator_loss(pred_root, pred_latent, decoded, batch, request, stats,
                            skeleton, scene_geometry, surface, loss_weights, fps, step,
                            *, diagnostics=None):
        diagnostic_calls.append(diagnostics is not None and diagnostics == [])
        total_value, values = _expected_generator_total(loss_weights, step)
        base = pred_root.sum()*0
        terms = {name: base+value for name, value in values.items()}
        if diagnostics is not None:
            diagnostics.append(torch.full((len(GENERATOR_NAMES),), float(step)))
        return base+total_value, terms

    swan_calls, swan_logs = [], []

    def swan_init(**kwargs):
        swan_calls.append(kwargs)
        return SimpleNamespace(id="new-generator-run")

    monkeypatch.setattr(training, "_distributed", lambda: (0, 1, 0))
    monkeypatch.setattr(training, "Corpus", DummyCorpus)
    monkeypatch.setattr(training, "Skeleton", DummySkeleton)
    monkeypatch.setattr(training, "MotionStatistics", DummyStats)
    monkeypatch.setattr(training, "Generator", DummyGenerator)
    monkeypatch.setattr(training, "load_tokenizer", lambda *args: (
        object(), DummyStats(), config))
    monkeypatch.setattr(training, "sha256", lambda path: "unused")
    monkeypatch.setattr(training, "training_request", lambda *args: (
        SimpleNamespace(), {"latent": torch.zeros(2)}))
    monkeypatch.setattr(training, "generator_loss", fake_generator_loss)
    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(
        login=lambda **kwargs: True,
        init=swan_init, log=lambda data, step: swan_logs.append((step, data)),
        finish=lambda: None))

    training.train(settings)
    rows = [json.loads(line) for line in
            (tmp_path/"generator/metrics.jsonl").read_text().splitlines()]

    assert [row["step"] for row in rows] == [1, 2, 4]
    assert diagnostic_calls == [True, True, True, True, False, False, True, True]
    assert [step for step, _ in swan_logs] == [1, 2, 4]
    assert "id" not in swan_calls[0] and "resume" not in swan_calls[0]
    for row, (_, swan_row) in zip(rows, swan_logs):
        assert swan_row == {key: value for key, value in row.items() if key != "step"}
        weighted = {key.removeprefix("train/loss_weighted/"): value
                    for key, value in row.items()
                    if key.startswith("train/loss_weighted/")}
        assert set(weighted) == set(GENERATOR_TERMS)
        assert sum(weighted.values()) == pytest.approx(row["train/loss/total"])
        ramp = min(1., row["step"]/weights.auxiliary_warmup)
        for name in ("velocity_consistency", "sliding", "penetration"):
            assert weighted[name] == pytest.approx(
                row[f"train/loss/{name}"]*getattr(weights, name)*ramp)
        assert "train/optimization/gradient_norm" in row
        for name in GENERATOR_NAMES:
            assert row[name] == row["step"]
