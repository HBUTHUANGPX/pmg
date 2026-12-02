import json
from pathlib import Path

import pytest
import torch

from md_pmg.data import Corpus
from md_pmg.training import _atomic_torch_save


def _write_cache(root, frames=(840, 119)):
    records = []
    for index, count in enumerate(frames):
        identifier = f"clip-{index}"
        filename = identifier+".pt"
        payload = dict(
            q=torch.zeros(count, 27),
            position=torch.zeros(count, 32, 3),
            rotation=torch.eye(3).expand(count, 32, 3, 3),
            support_height=torch.zeros(count, 4),
            support_id=torch.zeros(count, 4, dtype=torch.long),
        )
        torch.save(payload, root/filename)
        records.append(dict(id=identifier, path=filename, split="train", frames=count))
    (root/"manifest.json").write_text(json.dumps(dict(schema="md_pmg.positions.v3", coordinate_frame="z_up", records=records)))


@pytest.fixture
def tokenizer_cache(tmp_path):
    _write_cache(tmp_path)
    return tmp_path


def test_tokenizer_corpus_reads_q_without_erp_or_scene(tokenizer_cache):
    # The synthetic .pt files intentionally contain no ERP, scene, or
    # observation-index fields.
    corpus = Corpus(tokenizer_cache, "cpu", purpose="tokenizer", progress=False)
    sample = corpus.sample(2, 4, 4)
    assert set(sample) == {"position", "rotation", "support_height", "support_id",
                           "origin", "yaw", "scene_id", "q"}
    assert sample["support_height"].shape == (2, 4, 4)
    assert sample["q"].shape == (2, 4, 27)
    assert torch.isfinite(sample["position"]).all()


def test_tokenizer_keeps_motion_augmentation_without_erp(tokenizer_cache):
    clip_path = tokenizer_cache/"clip-0.pt"
    clip = torch.load(clip_path, weights_only=False)
    clip["position"][..., 0] = torch.arange(840)[:, None]*.01
    torch.save(clip, clip_path)
    corpus = Corpus(tokenizer_cache, "cpu", purpose="tokenizer", progress=False)
    torch.manual_seed(1)
    augmented = corpus.sample(8, 124, 4, augment=True)
    torch.manual_seed(1)
    original = corpus.sample(8, 124, 4, augment=False)
    torch.testing.assert_close(augmented["position"][:, 3, 0, (0, 1)], torch.zeros(8, 2))
    torch.testing.assert_close(
        augmented["position"],
        torch.einsum("bij,btnj->btni", augmented["yaw"], original["position"]))
    assert not torch.equal(augmented["rotation"], original["rotation"])
    assert not hasattr(corpus, "depth") and not hasattr(corpus, "scene")


def test_t124_places_zero_samples_on_short_clip_rank(tokenizer_cache):
    ranks = [Corpus(tokenizer_cache, "cpu", rank=rank, world=2, purpose="tokenizer",
                    progress=False) for rank in range(2)]
    assert ranks[0].rank_legal_starts(124).tolist() == [717, 0]
    assert ranks[0].allocate(9, 124, seed=17, step=3) == [9, 0]
    assert ranks[1].allocate(9, 124, seed=17, step=3) == [9, 0]
    placeholder = ranks[1].placeholder(1, 124, 4)
    assert placeholder["position"].shape == (1, 124, 32, 3)
    assert all(torch.isfinite(value).all() for value in placeholder.values()
               if value.is_floating_point())


def test_allocation_tracks_global_legal_start_proportions(tokenizer_cache):
    corpus = Corpus(tokenizer_cache, "cpu", rank=0, world=2, purpose="tokenizer",
                    progress=False)
    assert corpus.rank_legal_starts(60).tolist() == [781, 60]
    totals = torch.zeros(2, dtype=torch.long)
    for step in range(1, 2001):
        totals += torch.tensor(corpus.allocate(9, 60, seed=20261020, step=step))
    fraction = (totals/totals.sum()).tolist()
    expected = [781/841, 60/841]
    assert all(abs(actual-want) < .015 for actual, want in zip(fraction, expected))


def test_allocation_is_deterministic_across_resume(tokenizer_cache):
    before = Corpus(tokenizer_cache, "cpu", rank=0, world=2, purpose="tokenizer",
                    progress=False)
    after = Corpus(tokenizer_cache, "cpu", rank=1, world=2, purpose="tokenizer",
                   progress=False)
    schedule = [before.allocate(9, 60, seed=11, step=step) for step in range(1, 9)]
    resumed = [after.allocate(9, 60, seed=11, step=step) for step in range(5, 9)]
    assert schedule[4:] == resumed
    assert all(sum(counts) == 9 for counts in schedule)


def test_global_unsupported_length_is_an_error(tmp_path):
    _write_cache(tmp_path, frames=(240, 119))
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    with pytest.raises(ValueError, match="length 248 has no legal start"):
        corpus.allocate(9, 248, seed=3, step=1)


def test_atomic_checkpoint_preserves_final_on_failure(tmp_path, monkeypatch):
    checkpoint = tmp_path/"step-0000001.pt"
    _atomic_torch_save({"value": 1}, checkpoint)
    original_save = torch.save

    def interrupted_save(payload, stream):
        stream.write(b"partial checkpoint")
        raise OSError("simulated write failure")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="simulated"):
        _atomic_torch_save({"value": 2}, checkpoint)
    assert torch.load(checkpoint, weights_only=False)["value"] == 1
    assert not list(tmp_path.glob(f".{checkpoint.name}.*.tmp"))

    monkeypatch.setattr(torch, "save", original_save)
    _atomic_torch_save({"value": 3}, checkpoint)
    assert torch.load(checkpoint, weights_only=False)["value"] == 3
    assert not list(tmp_path.glob(f".{checkpoint.name}.*.tmp"))
