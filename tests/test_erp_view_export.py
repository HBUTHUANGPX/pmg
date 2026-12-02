import copy


def test_overlay_changes_only_erp_references_and_preserves_scene_selection():
    from md_pmg.erp_view_export import overlay_manifest
    original = dict(records=[dict(id='a', path='/old/a.pt', split='train', frames=100,
        variants=[dict(id='a', path='/old/a.pt', cache_sha256='motionhash'),
                  dict(id='a__aug01', path='/old/aug.pt', cache_sha256='scenehash')])],
        erp_manifest='/old/erp/manifest.json', erp_manifest_sha256='oldhash',
        selection=dict(excluded_ids=['backward']))
    snapshot = copy.deepcopy(original)
    erp = {'a': dict(cache='clips/a.pt', cache_sha256='newa'),
           'a__aug01': dict(cache='clips/aug.pt', cache_sha256='newaug')}
    new = overlay_manifest(original, erp, '/new', 'newmanifesthash', {'head_pitch_down_deg': 29})
    assert original == snapshot
    assert new['records'][0]['path'] == '/old/a.pt'
    a, b = new['records'][0]['variants']
    assert a['cache_sha256'] == 'motionhash' and b['cache_sha256'] == 'scenehash'
    assert a['erp_cache'] == '/new/erp/clips/a.pt'
    assert b['erp_cache_sha256'] == 'newaug'
    assert new['selection']['excluded_ids'] == ['backward']
    assert new['erp_manifest'] == '/new/erp/manifest.json'
    assert new['erp_manifest_sha256'] == 'newmanifesthash'
