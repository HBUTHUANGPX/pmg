import json

import numpy as np
import torch
import trimesh

from md_pmg.data import Corpus, prepare, sha256
from md_pmg.geometry import load_scene, support_query
from md_pmg.skeleton import JOINT_NAMES


def _object(root, height=.2, x=0.):
    (root/"object").mkdir(parents=True)
    (root/"meshes").mkdir()
    mesh = trimesh.creation.box(extents=(2., 2., height))
    asset = root/"meshes/box.obj"
    mesh.export(asset)
    path = root/"object/scene.npz"
    np.savez(path, mesh_paths=np.array(["meshes/box.obj"]),
             positions=np.array([[[x, 0., height/2]]], np.float32),
             quats_wxyz=np.array([[[1., 0., 0., 0.]]], np.float32),
             world_scales=np.array([1.], np.float32))
    return path, asset


def test_explicit_variant_scene_uses_its_mesh_directory(tmp_path):
    path, _ = _object(tmp_path/"variant", height=.2)
    scene = load_scene(tmp_path/"original/robot/motion.npz", object_path=path)
    support, owner = support_query(torch.tensor([[0., 0., .7], [4., 0., .7]]), scene)
    torch.testing.assert_close(support, torch.tensor([.2, 0.]))
    assert owner.tolist() == [1, 0]


def test_prepare_preserves_all_scenes_without_copying_motion(tmp_path, skeleton):
    raw = tmp_path/"robot/motion.npz"
    raw.parent.mkdir()
    np.savez(raw, fps=50, joint_names=np.array(JOINT_NAMES),
             joint_pos=np.zeros((64, 27), np.float32), body_names=np.array(["base_link"]),
             body_pos_w=np.tile([[[0., 0., .7]]], (64, 1, 1)).astype(np.float32),
             body_quat_w=np.tile([[[1., 0., 0., 0.]]], (64, 1, 1)).astype(np.float32),
             contact_intent_pairs=np.array(["environment:floor"]))
    erp = tmp_path/"erp"
    erp.mkdir()
    source_hash = sha256(raw)
    obj, mesh = _object(tmp_path/"variant", x=4.)
    variants = []
    for i in range(2):
        identity = dict(source_sha256=source_hash, scene=(
            dict(flat=True, object=None) if i == 0 else
            dict(object=str(obj), object_sha256=sha256(obj),
                 meshes=[dict(mesh="meshes/box.obj", mesh_sha256=sha256(mesh))])))
        name = f"motion-{i}"
        torch.save(dict(depth=torch.full((13, 40, 40), i+1., dtype=torch.float16),
                        valid=torch.ones(13, 40, 40, dtype=torch.bool),
                        frame=torch.arange(0, 64, 5)), erp/f"{name}.pt")
        variants.append(dict(id=name, cache=f"{name}.pt", source_identity=identity))
    (erp/"manifest.json").write_text(json.dumps(dict(
        contract=dict(depth_metric="optical_z_m", floor_z=0.,
                      urdf_sha256=sha256(skeleton.urdf)),
        records=[dict(variants[0], id="motion", variants=variants)])))
    motion = tmp_path/"motion.json"
    motion.write_text(json.dumps(dict(train=[dict(id="motion", path=str(raw))], validation=[])))
    output = tmp_path/"cache"
    result = prepare(dict(motion_manifest=str(motion), erp_cache=str(erp),
                          urdf=skeleton.urdf, output=str(output), device="cpu",
                          include_variants=True, workers=1))
    assert len(result["records"]) == 1
    row = result["records"][0]
    assert len(row["variants"]) == 2 and row["frames"] == 32
    base = torch.load(output/row["path"], weights_only=False)
    augmented = torch.load(output/row["variants"][1]["path"], weights_only=False)
    assert base["position"].shape == (32, 32, 3)
    assert "position" not in augmented and "rotation" not in augmented and "q" not in augmented
    assert "depth" not in augmented and "valid" not in augmented
    observation = torch.load(augmented["erp_cache"], weights_only=False)
    assert torch.equal(observation["depth"], torch.full((13, 40, 40), 2., dtype=torch.float16))
    assert len(augmented["scene"]["planes"]) == 1
    assert sha256(raw) == source_hash
    corpus = Corpus(output, "cpu", progress=False)
    assert corpus.storage["position"].shape[0] == 32
    assert len(corpus.depth) == 27  # 2*13 captures plus the invalid-observation slot.
    assert corpus.scene.floor.shape[0] == 2


def _variant_cache(root):
    frames = 64
    scene = dict(planes=[], floor=0., excluded=0)
    payload = dict(position=torch.zeros(frames, 32, 3),
                   rotation=torch.eye(3).expand(frames, 32, 3, 3),
                   q=torch.zeros(frames, 27),
                   support_height=torch.zeros(frames, 4),
                   support_id=torch.zeros(frames, 4, dtype=torch.long),
                   scene=scene, depth=torch.ones(1, 40, 40),
                   valid=torch.ones(1, 40, 40, dtype=torch.bool),
                   observation_index=torch.zeros(frames, 3, dtype=torch.long))
    torch.save(payload, root/"base.pt")
    augmented = {key: value for key, value in payload.items() if key not in ("position", "rotation", "q")}
    augmented.update(support_height=torch.full((frames, 4), .25),
                     scene=dict(scene, floor=.25))
    torch.save(augmented, root/"aug.pt")
    variants = [dict(id="base", path="base.pt"), dict(id="aug", path="aug.pt")]
    (root/"manifest.json").write_text(json.dumps(dict(schema="md_pmg.positions.v3", coordinate_frame="z_up", records=[
        dict(id="base", path="base.pt", split="train", frames=frames, variants=variants)])))


def test_sample_variant_support_matches_selected_scene(tmp_path):
    _variant_cache(tmp_path)
    corpus = Corpus(tmp_path, "cpu", progress=False)
    batch = corpus.sample(256, 12, 4)
    assert set(batch["scene_id"].tolist()) == {0, 1}
    expected = corpus.scene.floor.index_select(0, batch["scene_id"])
    torch.testing.assert_close(batch["support_height"], expected[:, None, None].expand(256, 12, 4))
    assert corpus.global_lengths.tolist() == [64]
    assert corpus.storage["position"].shape[0] == 64
    assert (corpus.sample(32, 12, 4, augment=False)["scene_id"] == 0).all()


def test_tokenizer_ignores_variant_payloads(tmp_path):
    _variant_cache(tmp_path)
    (tmp_path/"aug.pt").unlink()
    corpus = Corpus(tmp_path, "cpu", purpose="tokenizer", progress=False)
    assert corpus.sample(4, 12, 4)["support_height"].eq(0).all()
    assert not hasattr(corpus, "depth")


def test_manifest_erp_override_does_not_change_motion_or_old_payload(tmp_path):
    _variant_cache(tmp_path)
    before = (tmp_path/"base.pt").read_bytes()
    torch.save(dict(depth=torch.full((1, 40, 40), 3.),
                    valid=torch.ones(1, 40, 40, dtype=torch.bool)), tmp_path/"view29.pt")
    path = tmp_path/"manifest.json"
    manifest = json.loads(path.read_text())
    for variant in manifest['records'][0]['variants']:
        variant['erp_cache'] = str(tmp_path/"view29.pt")
    path.write_text(json.dumps(manifest))
    corpus = Corpus(tmp_path, 'cpu', progress=False)
    assert corpus.depth[1:].eq(3.).all()
    assert corpus.storage['q'].eq(0).all()
    assert (tmp_path/"base.pt").read_bytes() == before
    motion_only = Corpus(tmp_path, 'cpu', purpose='tokenizer', progress=False)
    assert not hasattr(motion_only, 'depth')


def test_evaluation_selects_base_scene_of_each_motion(tmp_path):
    from md_pmg.evaluation import _selected_sample
    _variant_cache(tmp_path)
    manifest = json.loads((tmp_path/"manifest.json").read_text())
    manifest["records"].append(dict(manifest["records"][0], id="second"))
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    corpus = Corpus(tmp_path, "cpu", progress=False)
    batch = _selected_sample(corpus, [dict(clip_index=0, start=0),
                                      dict(clip_index=1, start=4)], 12, 4)
    assert batch["scene_id"].tolist() == [0, 2]
    assert batch["support_height"].eq(0).all()
