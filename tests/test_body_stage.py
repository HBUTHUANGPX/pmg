from dataclasses import asdict

import pytest
import torch
import yaml

from md_pmg.config import ModelConfig, Network
from md_pmg.data import sha256
from md_pmg.features import MotionStatistics
from md_pmg.skeleton import JOINT_NAMES
from md_pmg.tokenizer import Tokenizer
from md_pmg.root_stage import RootPredictor


def checkpoints(tmp_path, skeleton):
    cfg = ModelConfig(decoder_representation="joint_local_v2",
                      tokenizer=Network(32, 2, 4, 64), root=Network(32, 2, 4, 64),
                      body=Network(32, 2, 4, 64))
    token, stats = Tokenizer(cfg), MotionStatistics(cfg)
    token.latent_stats_ready.fill_(True)
    token_path, root_path = tmp_path/"token.pt", tmp_path/"root.pt"
    common = dict(model_config=asdict(cfg), urdf_sha256=sha256(skeleton.urdf),
                  joint_names=JOINT_NAMES, statistics=stats.state_dict())
    torch.save(dict(common, stage="tokenizer", model=token.state_dict()), token_path)
    root = RootPredictor(cfg, token, stats)
    torch.save(dict(common, stage="root", model=root.state_dict(), step=100000,
                    tokenizer_sha256=sha256(token_path)), root_path)
    return cfg, token_path, root_path


def test_body_stage_uses_exact_frozen_tokenizer_and_root(tmp_path, skeleton):
    from md_pmg.body_stage import load_body_base
    cfg, token_path, root_path = checkpoints(tmp_path, skeleton)
    model, provenance = load_body_base(cfg, token_path, root_path, "cpu", sha256(skeleton.urdf))
    model.train()
    assert provenance["root_step"] == 100000
    assert provenance["root_sha256"] == sha256(root_path)
    assert model.tokenizer is model.root_model.tokenizer
    assert model.body.training and model.body.terrain.training
    assert not model.root_model.training and not model.tokenizer.training
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in model.body.parameters()}


def test_body_stage_rejects_root_from_another_tokenizer(tmp_path, skeleton):
    from md_pmg.body_stage import load_body_base
    cfg, token_path, root_path = checkpoints(tmp_path, skeleton)
    saved = torch.load(root_path, weights_only=False)
    saved["tokenizer_sha256"] = "different-weight"
    torch.save(saved, root_path)
    with pytest.raises(ValueError, match="Tokenizer"):
        load_body_base(cfg, token_path, root_path, "cpu", sha256(skeleton.urdf))


def test_body_dispatch_is_separate_from_joint_generator(monkeypatch):
    from md_pmg import training, body_stage
    monkeypatch.setattr(body_stage, "train_body", lambda settings, resume=None: "body-only")
    assert training.train({"stage": "body"}) == "body-only"


def test_body_checkpoint_loads_for_existing_evaluator(tmp_path, skeleton):
    from md_pmg.body_stage import load_body_base
    from md_pmg.evaluation import load_model
    cfg, token_path, root_path = checkpoints(tmp_path, skeleton)
    model, provenance = load_body_base(cfg, token_path, root_path, "cpu", sha256(skeleton.urdf))
    path = tmp_path/"body.pt"
    torch.save(dict(stage="body", model_config=asdict(cfg), model=model.state_dict(),
                    statistics=model.stats.state_dict(), joint_names=JOINT_NAMES,
                    **provenance), path)
    loaded, stats, _, _ = load_model(path, "cpu")
    assert type(loaded) is type(model)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)


def test_prepared_body_config_does_not_launch_or_change_root():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/"configs/body_head29_w256.yaml"
    settings = yaml.safe_load(path.read_text())
    assert settings["stage"] == "body"
    assert settings["root_checkpoint"].endswith("root/step-0100000.pt")
    assert settings["train"]["predicted_root_probability"] == .5
    assert settings["train"]["generated_history_probability"] == .5
    assert settings["train"]["sample_steps"] == 4
    cfg = ModelConfig.from_dict(settings["model"])
    assert cfg.tokenizer == Network(256, 4, 4, 512)


def test_real_body_training_entrypoint_without_generated_histories(tmp_path, skeleton, monkeypatch):
    import json
    from md_pmg.training import train
    from md_pmg.data import observation_indices
    from md_pmg import training
    cloud_rows = []

    class NumericLogger:
        def log(self, row, step):
            assert all(isinstance(value, (int, float)) for value in row.values()), row
            cloud_rows.append((step, row))

        def finish(self):
            pass

    monkeypatch.setattr(training, '_start_logger', lambda *args: (NumericLogger(), 'test-run'))
    cfg, token_path, root_path = checkpoints(tmp_path, skeleton)
    frames = 64
    q = torch.zeros(1, frames, 27)
    p = torch.zeros(1, frames, 3)
    p[..., 0] = torch.arange(frames)*.01
    p[..., 2] = .7
    position, rotation = skeleton.from_raw(q, p, torch.tensor([1., 0., 0., 0.]).expand(1, frames, 4))
    ticks = torch.arange(0, 2*frames, 5)
    erp = tmp_path/"erp.pt"
    torch.save(dict(depth=torch.ones(len(ticks), 40, 40).half(),
                    valid=torch.ones(len(ticks), 40, 40, dtype=torch.bool), frame=ticks), erp)
    scene = dict(planes=[], floor=0., excluded=0, triangles=torch.empty(0, 3, 3),
                 triangle_owners=torch.empty(0, dtype=torch.long))
    torch.save(dict(q=q[0], position=position[0], rotation=rotation[0],
                    support_height=torch.zeros(frames, 4),
                    support_id=torch.zeros(frames, 4, dtype=torch.long),
                    scene=scene, erp_cache=str(erp),
                    observation_index=observation_indices(ticks, frames)), tmp_path/"motion.pt")
    manifest = dict(schema="md_pmg.positions.v3", coordinate_frame="z_up",
                    urdf_sha256=sha256(skeleton.urdf), records=[dict(
                        id="a", path="motion.pt", split="train", frames=frames)])
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    settings = dict(stage="body", cache=str(tmp_path), urdf=skeleton.urdf,
        tokenizer_checkpoint=str(token_path), root_checkpoint=str(root_path),
        output=str(tmp_path/"body"), model=asdict(cfg), loss=dict(penetration=0.),
        train=dict(device="cpu", cpu_threads=2, seed=7, batch_size=2, microbatch=1,
            steps=2, learning_rate=2e-5, warmup_steps=1, gradient_clip=1.,
            history_lengths=[8], generation_lengths=[12], history_advances=[4], max_frames=32,
            predicted_root_probability=.5, generated_history_probability=0., sample_steps=4,
            swanlab=False, log_every=1, checkpoint_every=1))
    result = torch.load(train(settings), weights_only=False)
    assert result["stage"] == "body" and result["step"] == 2
    root = torch.load(root_path, weights_only=False)["model"]
    for name, value in root.items():
        torch.testing.assert_close(result["model"]["root_model."+name], value, atol=0, rtol=0)
    rows = [json.loads(line) for line in (tmp_path/"body/metrics.jsonl").read_text().splitlines()]
    assert all(row["history_advance"] == 0 for row in rows)
    assert all(row["train/mix/generated_history_fraction"] == 0 for row in rows)
    assert len(cloud_rows) == 2
    assert all(row['future_metric_scope'] == 'generation_including_endpoint_holds' for row in rows)
