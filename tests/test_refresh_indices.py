import json

import pytest
import torch

from md_pmg.data import observation_indices, refresh_erp_indices, sha256


def test_refresh_changes_only_indices_and_keeps_source(tmp_path):
    cache, erp, output = (tmp_path/name for name in ("old", "erp", "new"))
    cache.mkdir()
    erp.mkdir()
    capture = torch.tensor([0, 5, 10, 15, 20])
    torch.save({"frame": capture}, erp/"motion.pt")
    (erp/"manifest.json").write_text(json.dumps({
        "contract": {"depth_metric": "optical_z_m"},
        "records": [{"id": "motion", "cache": "motion.pt"}],
    }))
    tensors = dict(position=torch.randn(12, 32, 3), depth=torch.randn(5, 40, 40),
                   q=torch.randn(12, 27), support_id=torch.ones(12, 4, dtype=torch.long))
    original = dict(tensors, scene={"floor_y": 0.0},
                    observation_index=torch.full((12, 3), -1))
    torch.save(original, cache/"motion.pt")
    original_hash = sha256(cache/"motion.pt")
    (cache/"manifest.json").write_text(json.dumps({
        "schema": "md_pmg.positions.v1", "fps": 25,
        "erp_manifest_sha256": sha256(erp/"manifest.json"),
        "records": [{"id": "motion", "path": "motion.pt", "frames": 12,
                     "split": "train", "cache_sha256": original_hash}],
    }))
    report = refresh_erp_indices(cache, erp, output)
    updated = torch.load(output/"motion.pt", weights_only=False)
    assert report["clips"] == 1 and report["changed_entries"] > 0
    assert sha256(cache/"motion.pt") == original_hash
    for key, value in tensors.items():
        assert torch.equal(value, updated[key])
    assert updated["scene"] == original["scene"]
    assert torch.equal(updated["observation_index"], observation_indices(capture, 12))
    manifest = json.loads((output/"manifest.json").read_text())
    assert manifest["records"][0]["cache_sha256"] == sha256(output/"motion.pt")
    with pytest.raises(FileExistsError):
        refresh_erp_indices(cache, erp, cache)
    with pytest.raises(FileExistsError):
        refresh_erp_indices(cache, erp, output)


def test_refresh_rejects_different_observation_source(tmp_path):
    cache, erp = tmp_path/"old", tmp_path/"erp"
    cache.mkdir()
    erp.mkdir()
    (cache/"manifest.json").write_text(json.dumps({
        "schema": "md_pmg.positions.v1", "fps": 25, "erp_manifest_sha256": "different",
    }))
    (erp/"manifest.json").write_text(json.dumps({
        "contract": {"depth_metric": "optical_z_m"},
    }))
    with pytest.raises(ValueError, match="original matching"):
        refresh_erp_indices(cache, erp, tmp_path/"new")
    assert not (tmp_path/"new").exists()


def test_refresh_zup_updates_each_variant_hash_and_indices(tmp_path):
    cache, erp, output = tmp_path/'cache', tmp_path/'erp', tmp_path/'new'
    cache.mkdir()
    erp.mkdir()
    entries = []
    for i in range(2):
        name = f'clip-{i}'
        torch.save(dict(frame=torch.arange(i, 30, 5)), erp/f'{name}.pt')
        torch.save(dict(observation_index=torch.full((12, 3), -1), q=torch.zeros(12, 27),
                        coordinate_frame='z_up'), cache/f'{name}.pt')
        entries.append(dict(id=name, path=f'{name}.pt', cache=f'{name}.pt',
                            cache_sha256=sha256(cache/f'{name}.pt')))
    (erp/'manifest.json').write_text(json.dumps(dict(contract=dict(depth_metric='optical_z_m'),
                                                    records=[dict(entries[0], variants=entries)])))
    (cache/'manifest.json').write_text(json.dumps(dict(schema='md_pmg.positions.v3', coordinate_frame='z_up',
        fps=25, erp_manifest_sha256=sha256(erp/'manifest.json'),
        records=[dict(entries[0], frames=12, variants=entries)])))
    refresh_erp_indices(cache, erp, output)
    manifest = json.loads((output/'manifest.json').read_text())
    for i, entry in enumerate(manifest['records'][0]['variants']):
        item = torch.load(output/entry['path'], weights_only=False)
        torch.testing.assert_close(item['observation_index'], observation_indices(torch.arange(i, 30, 5), 12))
        assert entry['cache_sha256'] == sha256(output/entry['path'])
        assert item['coordinate_frame'] == 'z_up'
