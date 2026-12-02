import json
from pathlib import Path

import numpy as np
import pytest
import torch

from md_pmg.data import Corpus, observation_indices
from md_pmg.sampling import MOTION_CLASSES, classify_motion


def _write_clip(root, name, frames, motion_class, base_height=0.):
    root_frame = torch.arange(frames, dtype=torch.float32)
    position = torch.zeros(frames, 32, 3)
    position[:, :, 0] = root_frame[:, None]*.02
    position[:, :, 2] = base_height+root_frame[:, None]*.1
    q = root_frame[:, None].expand(frames, 27).clone()
    rotation = torch.eye(3).expand(frames, 32, 3, 3).clone()
    support = torch.full((frames, 4), base_height)
    support_id = torch.zeros(frames, 4, dtype=torch.long)
    capture_frame = torch.arange(0, frames*2, 5)
    captures = len(capture_frame)
    scene = dict(planes=[], floor=base_height, excluded=0,
                 triangles=torch.empty(0, 3, 3),
                 triangle_owners=torch.empty(0, dtype=torch.long))
    payload = dict(
        position=position,
        rotation=rotation,
        q=q,
        support_height=support,
        support_id=support_id,
        scene=scene,
        depth=torch.ones(captures, 40, 40),
        valid=torch.ones(captures, 40, 40, dtype=torch.bool),
        observation_index=observation_indices(capture_frame, frames),
        frame=capture_frame,
    )
    path = f"{name}.pt"
    torch.save(payload, root/path)
    return dict(id=name, path=path, split="train", frames=frames,
                source=f"/stairs/robot/{name}.npz", motion_class=motion_class,
                variants=[dict(id=name, path=path)])


def _write_cache(root, records):
    records = [dict(record, split=record.get("split", "train")) for record in records]
    for record in records:
        record.update(_write_clip(
            root, record["id"], record["frames"], record["motion_class"],
            base_height=10.+len(root.parts)))
    (root/"manifest.json").write_text(json.dumps(dict(
        schema="md_pmg.positions.v3", coordinate_frame="z_up", fps=25, records=records
    )))
    return records


def _balanced_cache(root, short_stair_only=False):
    records = [
        dict(id="flat-long", frames=100, motion_class="flat"),
        dict(id="stair-up-short", frames=5, motion_class="stair_up"),
        dict(id="stair-down", frames=7, motion_class="stair_down"),
        dict(id="flat-short", frames=40, motion_class="flat"),
    ]
    if short_stair_only:
        records = [
            dict(id="flat", frames=124, motion_class="flat"),
            dict(id="up", frames=5, motion_class="stair_up"),
            dict(id="down", frames=124, motion_class="stair_down"),
        ]
    _write_cache(root, records)
    return records


@pytest.mark.parametrize("world", [1, 2, 4])
def test_exact_global_quotas_across_ranks_and_microbatches(tmp_path, world):
    _balanced_cache(tmp_path)
    ranks = [Corpus(tmp_path, "cpu", rank=rank, world=world, purpose="generator",
                    progress=False, raycast=True) for rank in range(world)]
    for corpus in ranks:
        corpus.configure_sampling(
            weights={"flat": .5, "stair_up": .25, "stair_down": .25},
            repeat_stair_endpoints=True,
        )
    totals = torch.zeros(3, dtype=torch.long)
    batch, steps, length, history, core = 12, 3, 88, 4, 56
    for step in range(1, steps+1):
        allocations = [corpus.allocate(batch, length, seed=91, step=step,
                                       core_length=core) for corpus in ranks]
        for allocation in allocations:
            assert sum(allocation) == batch
        for corpus, allocation in zip(ranks, allocations):
            remaining = allocation[corpus.rank]
            while remaining:
                size = min(2, remaining)
                sample = corpus.sample(size, length, history, augment=False,
                                       next_history=8)
                assert sample["q"].shape == (size, length, 27)
                assert sample["real_frame_mask"].shape == (size, length)
                assert torch.equal(sample["padded"], ~sample["real_frame_mask"])
                assert sample["erp"].shape == (size, 2, 40, 40)
                assert sample["capture_time"].shape == (size,)
                assert sample["next_capture_time"].shape == (size,)
                totals += torch.bincount(sample["motion_class"], minlength=3)
                remaining -= size
    assert totals.tolist() == [steps*batch//2, steps*batch//4, steps*batch//4]


def test_short_stair_reaches_every_source_frame_with_endpoint_holds(tmp_path):
    _balanced_cache(tmp_path, short_stair_only=True)
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    corpus.configure_sampling(
        weights={"flat": .5, "stair_up": .25, "stair_down": .25},
        repeat_stair_endpoints=True,
    )
    length, history = 124, 4
    corpus.allocate(4000, length, seed=3, step=1, core_length=56)
    sample = corpus.sample(4000, length, history, augment=False)
    stairs = sample["motion_class"] == MOTION_CLASSES.index("stair_up")
    assert stairs.any()
    # The first future frame is the sampled source anchor. Its z coordinate
    # therefore verifies that all five original stair frames are reachable.
    heights = sample["position"][stairs, history, 0, 2]
    anchors = torch.round((heights-10-len(tmp_path.parts))/.1).long()
    assert set(anchors.tolist()) == set(range(5))
    stair_rows = sample["q"][stairs]
    values = stair_rows.unique()
    assert set(values.tolist()) == set(range(5))
    assert sample["real_frame_mask"][stairs][:, -1].eq(False).all()
    assert sample["padded"][stairs][:, -1].all()


def test_balanced_standalone_sample_without_allocate(tmp_path):
    _balanced_cache(tmp_path)
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    corpus.configure_sampling(
        weights={"flat": .5, "stair_up": .25, "stair_down": .25},
        repeat_stair_endpoints=True,
    )
    sample = corpus.sample(10, 88, 4, augment=False)
    assert torch.bincount(sample["motion_class"], minlength=3).tolist() == [5, 3, 2]


def test_disabling_stair_endpoint_repeat_reports_missing_class(tmp_path):
    _balanced_cache(tmp_path, short_stair_only=True)
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    corpus.configure_sampling(
        weights={"flat": .5, "stair_up": .25, "stair_down": .25},
        repeat_stair_endpoints=False,
    )
    with pytest.raises(ValueError, match="No eligible stair_up clips"):
        corpus.allocate(4, 124, seed=3, step=1, core_length=56)


def test_manifest_class_is_exposed_and_inferred_mixed_stairs_are_not_flat(tmp_path):
    records = _balanced_cache(tmp_path)
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    assert corpus.global_motion_class == tuple(r["motion_class"] for r in records)
    assert all(row["motion_class"] in MOTION_CLASSES for row in corpus.records)
    t = np.arange(100)/25
    root = np.zeros((100, 3))
    root[:, 0] = .2*t
    root[:, 2] = np.where(t < 2, .15*t, .3-.15*(t-2))
    support = np.broadcast_to(root[:, 2, None], (100, 4)).copy()
    assert classify_motion(root, support, 25) != "flat"


def test_vertical_jump_without_support_change_is_flat():
    t = np.linspace(0, 2*np.pi, 100)
    position = np.zeros((100, 3))
    position[:, 2] = .5+.2*np.sin(t)
    support = np.zeros((100, 4))
    assert classify_motion(position, support, 25) == "flat"


def test_missing_configured_class_is_an_error(tmp_path):
    record = dict(id="flat", frames=100, motion_class="flat")
    _write_cache(tmp_path, [record])
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    with pytest.raises(ValueError, match="no clips.*stair_down"):
        corpus.configure_sampling(
            weights={"flat": .5, "stair_up": .25, "stair_down": .25},
            repeat_stair_endpoints=True,
        )


def test_unconfigured_corpus_only_loads_its_local_shard(tmp_path, monkeypatch):
    records = _balanced_cache(tmp_path)
    manifest_path = tmp_path/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for row in manifest["records"]:
        row.pop("motion_class")
    manifest_path.write_text(json.dumps(manifest))
    loaded = []
    original_load = torch.load

    def tracked_load(path, *args, **kwargs):
        loaded.append(Path(path))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr("md_pmg.data.torch.load", tracked_load)
    corpus = Corpus(tmp_path, "cpu", rank=0, world=2, purpose="tokenizer",
                    progress=False)
    assert loaded == [tmp_path/row["path"] for row in corpus.records]
    with pytest.raises(ValueError, match="manifest motion_class"):
        corpus.configure_sampling(
            weights={"flat": 1., "stair_up": 0., "stair_down": 0.},
        )
    loaded.clear()
    corpus.configure_sampling(
        weights={"flat": 1., "stair_up": 0., "stair_down": 0.},
        infer_missing_motion_classes=True,
    )
    expected = sorted(tmp_path/row["path"] for row in manifest["records"])
    assert sorted(loaded) == expected
    corpus.configure_sampling(
        weights={"flat": 1., "stair_up": 0., "stair_down": 0.},
        infer_missing_motion_classes=True,
    )
    assert sorted(loaded) == expected


def test_repeated_stair_future_frames_include_both_endpoints(tmp_path, monkeypatch):
    _write_cache(tmp_path, [dict(id="stair", frames=5, motion_class="stair_up")])
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    corpus.configure_sampling(
        weights={"flat": 0., "stair_up": 1., "stair_down": 0.},
        repeat_stair_endpoints=True,
    )
    original_rand = torch.rand

    def endpoint_sample(value):
        def controlled_rand(*size, **kwargs):
            if tuple(size) == (1,):
                return torch.full(size, value, dtype=torch.float32)
            return original_rand(*size, **kwargs)
        monkeypatch.setattr("md_pmg.data.torch.rand", controlled_rand)
        sample = corpus.sample(1, 8, 4, augment=False)
        frames = sample["q"][:, 4:].reshape(-1)
        assert frames.min() >= 0 and frames.max() < 5
        return int(sample["q"][0, 4, 0])

    assert endpoint_sample(0.) == 0
    assert endpoint_sample(.999999) == 4


def test_core_length_keeps_flat_clip_and_marks_suffix_padded(tmp_path):
    _write_cache(tmp_path, [dict(id="flat-70", frames=70, motion_class="flat")])
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    corpus.configure_sampling(
        weights={"flat": 1., "stair_up": 0., "stair_down": 0.},
    )
    length, history, core = 88, 4, 56
    assert corpus.allocate(2, length, seed=3, step=1, core_length=core) == [2]
    sample = corpus.sample(2, length, history, augment=False)
    assert sample["q"].shape == (2, length, 27)
    history_frames = sample["q"][:, :history, 0]
    assert (history_frames[:, 1:]-history_frames[:, :-1] == 1).all()
    assert sample["real_frame_mask"][:, :core].all()
    assert sample["real_frame_mask"][:, core:].logical_not().all()
    assert sample["padded"][:, core:].all()
    endpoint = sample["q"][:, core-1:core]
    assert (sample["q"][:, core:] == endpoint).all()
