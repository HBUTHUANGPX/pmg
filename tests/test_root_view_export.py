import numpy as np
import torch


def test_three_root_paths_receive_only_the_same_display_translation():
    from md_pmg.root_view_export import display_paths
    history = torch.tensor([[0., 0., 0., 1., 0.], [.1, 0., 0., 1., 0.]])
    target = torch.tensor([[.2, 0., .1, 1., 0.], [.3, 0., .2, 1., 0.]])
    raw = target.clone()
    raw[:, 0] += .03
    actual = target.clone()
    actual[1, 1] += .02
    result = display_paths(history, target, raw, actual, .7)
    np.testing.assert_allclose(result['target'][:, :3], [[.2, 0., .8], [.3, 0., .9]], atol=1e-7)
    np.testing.assert_allclose(result['raw']-result['target'], (raw-target).numpy(), atol=1e-7)
    np.testing.assert_allclose(result['actual']-result['target'], (actual-target).numpy(), atol=1e-7)
    np.testing.assert_array_equal(result['raw'][:, 3:], raw.numpy()[:, 3:])
