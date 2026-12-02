import torch
import pytest
from md_pmg.data import sparse_conditions
from md_pmg.inference import set_link_condition, make_request
from md_pmg.features import MotionStatistics
from md_pmg.tokenizer import Tokenizer


def test_sparse_conditions_no_velocity_or_contact_fabrication():
    x = torch.randn(128, 32, 390)
    c, mask = sparse_conditions(x, probability=0.)
    assert not mask[..., 5+285:].any()
    assert (c[~mask] == 0).all()
    # Every known world-relative link position also has Root X and Y.
    pos = mask[..., 5:5+93].any(-1)
    assert mask[..., 0][pos].all() and mask[..., 1][pos].all()


def test_world_link_condition():
    values = torch.zeros(2, 80, 390)
    known = torch.zeros_like(values, dtype=torch.bool)
    position = torch.tensor((3., .5, 4.)).expand(2, 3)
    root_xy = torch.tensor((1., 2.)).expand(2, 2)
    with pytest.raises(ValueError, match="root_xy"):
        set_link_condition(values, known, 72, 9, position=position)
    set_link_condition(values, known, 72, 9, position, torch.eye(3).expand(2, 3, 3), root_xy)
    torch.testing.assert_close(values[:, 72, 29:32], torch.tensor((2., -1.5, 4.)).expand(2, 3))
    assert not known[:, :72].any()
    assert not known[..., 5+285:].any()


def test_window_outside_goal_time_preserved(config):
    tokenizer = Tokenizer(config)
    stats = MotionStatistics()
    root = torch.zeros(2, 8, 5)
    root[..., 3] = 1
    body = torch.randn(2, 8, 385)
    c = torch.zeros(2, 80, 390)
    mask = torch.zeros_like(c, dtype=torch.bool)
    c[:, 72, 0] = 2
    mask[:, 72, 0] = True
    request = make_request(tokenizer, stats, root, body, c, mask, 52, torch.zeros(2, 2, 40, 40))
    assert request.generation_valid.shape[1] == 52
    assert not request.known[:, :52].any()
    assert request.known[:, 72, 0].all()


def test_erp_timing_local_cache():
    from pathlib import Path
    from md_pmg.data import Corpus
    cache = Path("/dev/shm/pmg-zup64-cache")
    if not cache.exists():
        pytest.skip("Real local validation cache unavailable")
    corpus = Corpus(cache, "cpu", progress=False)
    x = corpus.sample(4, 60, 8, augment=False)
    assert x["erp"].shape == (4, 2, 40, 40)
    assert torch.isfinite(x["erp"]).all()
    assert x["position"][:, 7, 0, 0].abs().max() < 1e-6
    assert x["position"][:, 7, 0, 1].abs().max() < 1e-6
