import numpy as np
from md_pmg.stair_audit import classify


def trajectory(sign=1, rising=True):
    t = np.arange(100)/25
    p = np.stack((sign*.2*t, t*0, .15*t if rising else t*0), -1)
    r = np.broadcast_to(np.eye(3), (100, 3, 3))
    support = np.broadcast_to((p[:, 2]-.5)[:, None], (100, 4)).copy()
    return p, r, support


def descending_trajectory(sign=1):
    t = np.arange(100)/25
    p = np.stack((sign*.2*t, t*0, -.15*t), -1)
    r = np.broadcast_to(np.eye(3), (100, 3, 3))
    support = np.broadcast_to((p[:, 2]-.5)[:, None], (100, 4)).copy()
    return p, r, support


def test_forward_upstairs_is_kept():
    result = classify(*trajectory(), 25)
    assert result['status'] == 'keep'
    assert result['motion_class'] == 'stair_up'


def test_backward_upstairs_is_excluded():
    result = classify(*trajectory(-1), 25)
    assert result['status'] == 'exclude_backward_ascent'
    assert result['exclude_backward_ascent']
    assert not result['exclude_backward_descent']


def test_backward_downstairs_is_excluded_and_forward_downstairs_is_kept():
    backward = classify(*descending_trajectory(-1), 25)
    assert backward['status'] == 'exclude_backward_descent'
    assert backward['exclude_backward_descent']
    assert not backward['exclude_backward_ascent']
    forward = classify(*descending_trajectory(), 25)
    assert forward['status'] == 'keep'
    assert forward['motion_class'] == 'stair_down'


def test_flat_backward_and_backward_jump_are_kept():
    assert classify(*trajectory(-1, False), 25)['status'] == 'keep'
    p, r, support = trajectory(-1)
    support[:] = 0
    assert classify(p, r, support, 25)['status'] == 'keep'


def test_direction_test_is_yaw_and_translation_invariant():
    p, r, support = trajectory(-1)
    turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    assert classify(p@turn.T+np.array([5., 9., 100.]), turn@r, support+100, 25)['status'] == 'exclude_backward_ascent'


def test_nonfinite_is_flagged_for_review():
    p, r, support = trajectory(-1)
    p[10, 0] = np.nan
    assert classify(p, r, support, 25)['status'] == 'review_nonfinite'


def test_filter_removes_scene_family_and_preserves_source():
    from md_pmg.stair_audit import filtered_manifest
    original = {'records': [{'id': key, 'path': key+'.pt',
                             'variants': [{'path': key+'.pt'}, {'path': key+'-aug.pt'}]}
                            for key in ['keep', 'exclude']]}
    report = {'records': [{'id': 'exclude', 'status': 'exclude_backward_ascent'},
                          {'id': 'remove', 'status': 'exclude_backward_descent'}],
              'manifest_sha256': 'abc', 'policy': 'test'}
    original['records'].append({'id': 'remove', 'path': 'remove.pt',
                                'variants': [{'path': 'remove.pt'}]})
    result = filtered_manifest(original, '/cache', report)
    assert len(original['records']) == 3
    assert len(result['records']) == 1
    assert result['records'][0]['path'] == '/cache/keep.pt'
    assert result['records'][0]['variants'][1]['path'] == '/cache/keep-aug.pt'


def test_later_variant_can_confirm_stairs_when_primary_support_is_flat(tmp_path):
    import torch
    from md_pmg.stair_audit import audit_record
    p, r, support = trajectory(-1)
    torch.save({'position': torch.from_numpy(p[:, None]), 'rotation': torch.from_numpy(r[:, None].copy()),
                'support_height': torch.zeros(100, 4)}, tmp_path/'base.pt')
    torch.save({'support_height': torch.from_numpy(support)}, tmp_path/'stairs.pt')
    row = dict(id='base', path='base.pt', source='/stairs/robot/test.npz', frames=100, split='train',
               variants=[dict(id='base', path='base.pt'), dict(id='stairs', path='stairs.pt')])
    result = audit_record((str(tmp_path), row, 25))
    assert result['status'] == 'exclude_backward_ascent'
    assert result['variant_audits'][0]['status'] == 'keep'
    assert result['variant_audits'][1]['status'] == 'exclude_backward_ascent'
