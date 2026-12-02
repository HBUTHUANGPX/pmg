import importlib.util
from pathlib import Path

import pytest
import torch


spec = importlib.util.spec_from_file_location('evaluate_zup64', Path(__file__).parents[1] / 'scripts/evaluate_zup64.py')
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)


def test_window_bounds():
    assert diagnostics.window_starts(128, 124) == [0, 4]
    assert diagnostics.window_starts(124, 124) == [0]
    with pytest.raises(ValueError, match='requested'):
        diagnostics.window_starts(120, 124)


def test_unknown_source_not_assumed_flat():
    assert diagnostics.source_group({'source': '/other/slope.npz'}) == 'unknown'
    assert diagnostics.source_group({'source': '/mdrt/stairs/robot/a.npz'}) == 'stairs'


def test_contact_confusion_and_mask():
    p = torch.tensor([1., 1., 0., 0.])
    t = torch.tensor([1., 0., 1., 0.])
    scores = diagnostics.contact_metrics(p, t)
    for key in ('precision', 'recall', 'f1'):
        assert scores[key] == .5
    scores = diagnostics.contact_metrics(p, t, torch.tensor([True, False, False, True]))
    assert scores['f1'] == 1 and scores['count'] == 2
