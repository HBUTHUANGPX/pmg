import io
import struct
import torch


def test_capture_packet_preserves_50hz_ticks_and_omits_unused_tensors(tmp_path):
    from md_pmg.erp_feed import pack_record, read_packet
    raw = dict(root_position=torch.arange(33).reshape(11, 3).float(),
               root_quaternion=torch.zeros(11, 4), link_position=torch.zeros(11, 2, 3),
               link_rotation=torch.zeros(11, 2, 6), q=torch.zeros(11, 27))
    torch.save(raw, tmp_path/'raw.pt')
    torch.save(dict(scene=dict(triangles=torch.zeros(2, 3, 3), floor=.2),
                    depth=torch.ones(200, 40, 40)), tmp_path/'scene.pt')
    row = dict(id='a', path='scene.pt', variants=[dict(id='a', path='scene.pt')])
    packet = pack_record(tmp_path, tmp_path, dict(cache='raw.pt', frames=11), row)
    assert packet['frame'].tolist() == [0, 5, 10]
    assert set(packet['raw']) == {'root_position','root_quaternion','link_position','link_rotation'}
    assert packet['raw']['root_position'][:, 0].tolist() == [0., 15., 30.]
    assert set(packet['scenes'][0]) == {'id', 'triangles', 'floor'}
    buffer = io.BytesIO();torch.save(packet, buffer)
    value = read_packet(io.BytesIO(struct.pack('<Q', buffer.tell())+buffer.getvalue()))
    assert value['id'] == 'a'
    assert torch.equal(value['frame'], packet['frame'])


def test_truncated_packet_does_not_silently_finish():
    import pytest
    from md_pmg.erp_feed import read_packet
    with pytest.raises(EOFError):
        read_packet(io.BytesIO(struct.pack('<Q', 20)+b'partial'))


def test_pbfm_reference_packet_keeps_native_50hz_and_defers_fk_to_gpu(tmp_path):
    import numpy as np
    from md_pmg.erp_feed import pack_record
    from md_pmg.skeleton import JOINT_NAMES
    np.savez(tmp_path/'reference.npz', joint_names=np.asarray(JOINT_NAMES[::-1]),
             joint_pos=np.broadcast_to(np.arange(27), (11, 27)),
             root_pos_w=np.zeros((11, 3)),
             root_quat_xyzw=np.broadcast_to([0., 0., 0., 1.], (11, 4)))
    torch.save(dict(scene=dict(triangles=torch.zeros(2, 3, 3), floor=0.)), tmp_path/'scene.pt')
    row = dict(id='new', path='scene.pt', variants=[dict(id='new', path='scene.pt')])
    source = dict(cache='reference.npz', frames=11, source_format='pbfm_reference_npz')
    packet = pack_record(tmp_path, tmp_path, source, row)
    assert packet['frame'].tolist() == [0, 5, 10]
    assert set(packet['raw']) == {'q', 'root_position', 'root_quaternion'}
    torch.testing.assert_close(packet['raw']['q'][:, 0], torch.full((3,), 26.))
    torch.testing.assert_close(packet['raw']['root_quaternion'],
                               torch.tensor([1., 0., 0., 0.]).expand(3, 4))
