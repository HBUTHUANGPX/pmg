import json

import pytest
import torch

from md_pmg.cache_migration import migrate_cache
from md_pmg.data import sha256


def test_migration_preserves_motion_contacts_erp_variants_and_source(tmp_path):
    source = tmp_path/'old'
    source.mkdir()
    q = torch.randn(4, 27)
    p = torch.randn(4, 32, 3)
    r = torch.eye(3).expand(4, 32, 3, 3)
    plane = torch.tensor([[.1, .2, .3, -.4]])
    scene = dict(planes=[plane], triangles=torch.randn(2, 3, 3), floor=.2,
                 triangle_owners=torch.tensor([1, 2]), excluded=0)
    base = dict(position=p, rotation=r, q=q, scene=scene,
                support_height=torch.randn(4, 4), support_id=torch.zeros(4, 4, dtype=torch.long),
                observation_index=torch.zeros(4, 3, dtype=torch.long),
                depth=torch.randn(2, 40, 40), valid=torch.ones(2, 40, 40, dtype=torch.bool))
    variant = {k: v for k, v in base.items() if k not in ('q', 'position', 'rotation', 'depth', 'valid')}
    variant['erp_cache'] = '../erp/other.pt'
    torch.save(base, source/'base.pt')
    torch.save(variant, source/'variant.pt')
    entries = [dict(path=f'{name}.pt', cache_sha256=sha256(source/f'{name}.pt')) for name in ('base', 'variant')]
    manifest = dict(schema='md_pmg.positions.v2', records=[dict(entries[0], variants=entries)])
    (source/'manifest.json').write_text(json.dumps(manifest))
    before = {name: sha256(source/name) for name in ('base.pt', 'variant.pt', 'manifest.json')}
    output = tmp_path/'new'
    migrate_cache(source, output)
    actual = torch.load(output/'base.pt', weights_only=False)
    c = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    torch.testing.assert_close(actual['position'], p@c)
    torch.testing.assert_close(actual['rotation'], c.T@r)
    torch.testing.assert_close(actual['scene']['planes'][0][..., :3], plane[..., :3]@c)
    for key in ('q', 'support_height', 'support_id', 'observation_index', 'depth', 'valid'):
        assert torch.equal(base[key], actual[key])
    assert actual['scene']['floor'] == .2
    assert torch.equal(actual['scene']['planes'][0][..., 3], plane[..., 3])
    augmented = torch.load(output/'variant.pt', weights_only=False)
    assert 'q' not in augmented and 'position' not in augmented
    assert augmented['erp_cache'] == str((source/'../erp/other.pt').resolve())
    new_manifest = json.loads((output/'manifest.json').read_text())
    assert new_manifest['schema'] == 'md_pmg.positions.v3'
    for entry in new_manifest['records'][0]['variants']:
        assert entry['cache_sha256'] == sha256(output/entry['path'])
    assert before == {name: sha256(source/name) for name in before}
    with pytest.raises(ValueError):
        migrate_cache(output, tmp_path/'again')
    with pytest.raises(ValueError):
        migrate_cache(source, source)
    with pytest.raises(FileExistsError):
        migrate_cache(source, output)
