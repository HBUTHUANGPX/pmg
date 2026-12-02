import torch
from md_pmg.metrics import fsq_histogram, fsq_summary, motion_metrics, MOTION_NAMES
from md_pmg.joint_motion import joint_target, decode_joints
from md_pmg.features import MotionStatistics, build_features


def test_fsq_histogram_combines_microbatches_before_usage():
    z = torch.tensor([[[-1., 0.], [31/32, 0.]], [[-1., 0.], [0., 1/32]]])
    valid = torch.ones(2, 2, dtype=torch.bool)
    whole = fsq_histogram(z, valid, 64)
    split = fsq_histogram(z[:1], valid[:1], 64) + fsq_histogram(z[1:], valid[1:], 64)
    torch.testing.assert_close(whole, split)
    metrics = fsq_summary(whole)
    assert abs(float(metrics["train/fsq/level_usage_fraction"])-5/128) < 1e-7
    assert abs(float(metrics["train/fsq/saturated_scalar_fraction"])-3/8) < 1e-7
    assert all(torch.isfinite(v) for v in metrics.values())


def test_exact_motion_metrics_and_no_second_fk(skeleton, monkeypatch):
    q = torch.zeros(2, 12, 27)
    p, r = skeleton.from_raw(q, torch.zeros(2, 12, 3),
                             torch.tensor([1., 0., 0., 0.]).expand(2, 12, 4))
    support = torch.zeros(2, 12, 4, dtype=torch.long)
    root, body = build_features(p, r, p[..., 28:, 2], support)
    stats = MotionStatistics()
    decoded = joint_target(torch.zeros(2, 12, 4), body, q, stats)
    motion = decode_joints(decoded, root, stats, skeleton)
    monkeypatch.setattr(skeleton, "forward", lambda *args: (_ for _ in ()).throw(
        AssertionError("metrics must reuse prediction FK")))
    values = motion_metrics(motion, body, q, root, support,
                            torch.ones(2, 12, dtype=torch.bool), skeleton, 25)
    result = dict(zip(MOTION_NAMES, values))
    assert result["train/joint/mae_deg"] < 1e-5
    assert result["train/geometry/fk_mpjpe_mm"] < 1e-3
    assert result["train/contact/accuracy"] == 1
    assert not values.requires_grad
    assert torch.isfinite(values).all()


def test_fsq_mask_excludes_padding():
    z = torch.tensor([[[-1.], [31/32]]])
    hist = fsq_histogram(z, torch.tensor([[True, False]]), 64)
    assert hist.sum() == 1
    assert hist[0, 0] == 1


def test_diagnostics_preserve_loss_gradient_and_rng(skeleton):
    from test_joint_decoder import sample_motion
    from md_pmg.losses import tokenizer_loss
    from md_pmg.config import LossConfig
    q, root, body, _, _ = sample_motion(skeleton, batch=3)
    stats = MotionStatistics()
    condition = torch.zeros(3, 12, 4)
    prediction = (joint_target(condition, body, q, stats)+.01).requires_grad_()
    args = (prediction, condition, body, root, torch.zeros(3, 12, 4, dtype=torch.long),
            torch.ones(3, 12, dtype=torch.bool), stats, skeleton, LossConfig(), 25)
    baseline, _ = tokenizer_loss(*args, target_q=q)
    rng = torch.random.get_rng_state().clone()
    diagnostics = []
    updated, _ = tokenizer_loss(*args, target_q=q, diagnostics=diagnostics)
    torch.testing.assert_close(updated, baseline, atol=0, rtol=0)
    first = torch.autograd.grad(baseline, prediction)[0]
    second = torch.autograd.grad(updated, prediction)[0]
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert diagnostics[0].shape == (len(MOTION_NAMES),)
    assert not diagnostics[0].requires_grad


def test_motion_metrics_unequal_microbatches(skeleton):
    from test_joint_decoder import sample_motion
    from md_pmg.joint_motion import JointMotion
    q, root, body, _, _ = sample_motion(skeleton, batch=3)
    stats = MotionStatistics()
    motion = decode_joints(joint_target(torch.zeros(3, 12, 4), body, q, stats)+.01,
                           root, stats, skeleton)
    valid = torch.ones(3, 12, dtype=torch.bool)
    valid[:, -4:] = False
    support = torch.zeros(3, 12, 4, dtype=torch.long)
    def part(i):
        local = JointMotion(*(x[i] for x in
                              (motion.joint_pos, motion.position, motion.rotation, motion.body)))
        return motion_metrics(local, body[i], q[i], root[i], support[i], valid[i], skeleton, 25)
    torch.testing.assert_close(part(slice(None)), part(slice(0, 1))/3+part(slice(1, 3))*2/3,
                               atol=1e-4, rtol=1e-5)


def test_train_flush_and_legacy_swanlab_resume(tmp_path, config, skeleton, monkeypatch):
    import json
    import sys
    from dataclasses import asdict
    from pathlib import Path
    from types import SimpleNamespace
    import yaml
    from test_runtime_fixes import _write_cache
    from md_pmg.data import sha256
    from md_pmg.training import train
    cache = tmp_path/"cache"
    cache.mkdir()
    _write_cache(cache)
    manifest = json.loads((cache/"manifest.json").read_text())
    manifest["urdf_sha256"] = sha256(skeleton.urdf)
    (cache/"manifest.json").write_text(json.dumps(manifest))
    settings = yaml.safe_load((Path(__file__).resolve().parents[1]/
                               "configs/small3812_tokenizer.yaml").read_text())
    settings.update(cache=str(cache), urdf=skeleton.urdf, output=str(tmp_path/"first"),
                    model=asdict(config))
    settings["train"].update(device="cpu", steps=3, batch_size=3, microbatch=2,
                              statistics_windows=4, tokenizer_lengths=[12],
                              log_every=1, log_flush_every=10, fsq_log_every=2,
                              checkpoint_every=3, swanlab=True)
    calls, logs = [], []
    def init(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(id="existing-run")
    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(
        login=lambda **kwargs: True,
        init=init, log=lambda data, step: logs.append((step, data)), finish=lambda: None))
    checkpoint = train(settings)
    assert [step for step, _ in logs] == [1, 2, 3]
    assert [step for step, row in logs if "train/fsq/effective_levels" in row] == [2]
    saved = torch.load(checkpoint, weights_only=False)
    assert saved.pop("swanlab_run_id") == "existing-run"
    torch.save(saved, checkpoint)  # emulate the already-running pre-change model
    settings["output"] = str(tmp_path/"resumed")
    settings["train"].update(steps=6, swanlab_run_id="existing-run")
    logs.clear()
    train(settings, resume=checkpoint)
    assert calls[-1]["id"] == "existing-run" and calls[-1]["resume"] == "must"
    assert [step for step, _ in logs] == [4, 5, 6]
    for _, row in logs:
        weighted = sum(v for k, v in row.items() if k.startswith("train/loss_weighted/"))
        assert abs(weighted-row["train/loss/total"]) < 1e-4


def test_rank0_logs_local_mean_and_skips_empty_batch(tmp_path, config, skeleton, monkeypatch):
    import json
    from dataclasses import asdict
    from pathlib import Path
    import yaml
    from test_runtime_fixes import _write_cache
    from md_pmg.data import sha256
    from md_pmg import training

    cache = tmp_path/"cache"
    cache.mkdir()
    _write_cache(cache)
    manifest = json.loads((cache/"manifest.json").read_text())
    manifest["urdf_sha256"] = sha256(skeleton.urdf)
    (cache/"manifest.json").write_text(json.dumps(manifest))
    settings = yaml.safe_load((Path(__file__).resolve().parents[1]/
                               "configs/small3812_tokenizer.yaml").read_text())
    settings.update(cache=str(cache), urdf=skeleton.urdf, output=str(tmp_path/"train"),
                    model=asdict(config))
    settings["train"].update(device="cpu", steps=3, batch_size=5, microbatch=2,
                              statistics_windows=4, tokenizer_lengths=[12],
                              log_every=1, log_flush_every=10, fsq_log_every=1,
                              checkpoint_every=3, swanlab=False)
    # Isolate logging from initialization statistics. Emulate rank 0 receiving
    # only three of five global samples, then no samples at the second update.
    monkeypatch.setattr(training, "fit_statistics", lambda *args, **kwargs: None)
    monkeypatch.setattr(training.Corpus, "allocate",
                        lambda self, batch, length, seed, step: [0 if step == 2 else 3])
    expected = []
    original = training.tokenizer_loss

    def observe(*args, **kwargs):
        loss, terms = original(*args, **kwargs)
        expected.append((args[0].shape[0], float(loss.detach())))
        return loss, terms

    monkeypatch.setattr(training, "tokenizer_loss", observe)
    training.train(settings)
    rows = [json.loads(line) for line in
            (tmp_path/"train/metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 3]
    for i, row in enumerate(rows):
        local_mean = sum(size*value for size, value in expected[2*i:2*i+2])/3
        assert abs(row["train/loss/total"]-local_mean) < 1e-5
        assert row["train/sampling/rank0_batch"] == 3
        assert "train/fsq/level_usage_fraction" in row
