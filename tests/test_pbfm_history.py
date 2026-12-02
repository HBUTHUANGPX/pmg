from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from md_pmg.config import ModelConfig, Network
from md_pmg.data import Corpus
from md_pmg.features import MotionStatistics
from md_pmg.pbfm_history import (
    NOISE_SCHEMA,
    PBFMHistoryBank,
    align_noise,
    prepare_noise_cache,
)
from md_pmg.root_stage import RootPredictor, mix_generated_root_history
from md_pmg.skeleton import JOINT_NAMES
from md_pmg.tokenizer import Tokenizer


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _descriptor(path, workspace):
    return dict(path=path.relative_to(workspace).as_posix(), sha256=_sha(path),
                bytes=path.stat().st_size)


def _save(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **values)


def _reference(workspace, parent, frames=6):
    time = np.arange(frames, dtype=np.float64)/50.
    names = np.asarray(JOINT_NAMES)
    joint = np.arange(frames*27, dtype=np.float64).reshape(frames, 27)
    root = np.stack((time, np.zeros(frames), np.full(frames, .7)), -1)
    body_pos = np.zeros((frames, 31, 3), dtype=np.float64)
    body_quat = np.zeros((frames, 31, 4), dtype=np.float64)
    body_quat[..., 3] = 1.
    path = workspace/"references"/f"{parent}.npz"
    _save(
        path,
        time_sec=time,
        fps=np.asarray(50.),
        joint_names=names,
        joint_pos=joint,
        root_pos_w=root,
        root_quat_xyzw=np.tile((0., 0., 0., 1.), (frames, 1)),
        joint_vel=np.zeros((frames, 27)),
        root_lin_vel_w=np.zeros((frames, 3)),
        root_ang_vel_w=np.zeros((frames, 3)),
        body_pos_w=body_pos,
        body_quat_xyzw=body_quat,
        body_names=np.asarray(["base_link"]+[f"body_{i}" for i in range(30)]),
        planned_contacts=np.zeros((frames, 2)),
    )
    return _descriptor(path, workspace)


def _noise(workspace, parent, variant):
    path = workspace/"noise"/parent/f"{variant}.npz"
    names = np.asarray(list(reversed(JOINT_NAMES)))
    if variant == "P01":
        time = np.asarray([0., .04])
        canonical = np.stack((np.zeros(27), np.full(27, 8.)))
        quat = np.stack((np.asarray([0., 0., 0., 1.]),
                         np.asarray([0., 0., math.sin(math.pi/4), math.cos(math.pi/4)])))
        _save(
            path, time_sec=time, joint_names=names,
            joint_pos=canonical[:, ::-1],
            root_pos_w=np.stack((np.zeros(3), np.asarray([.2, 0., .7]))),
            root_quat_xyzw=quat,
            clean_time_at_noisy_s=np.asarray([0., .08]),
            noisy_to_clean_valid=np.asarray([True, True]),
        )
        mode = "joint_root_pose"
    elif variant == "R17":
        time = np.asarray([0., .02, .04])
        canonical = np.stack((np.zeros(27), np.full(27, 4.), np.full(27, 9.)))
        quat_xyzw = np.stack((np.asarray([0., 0., 0., 1.]),
                              np.asarray([math.sin(.2), 0., 0., math.cos(.2)]),
                              np.asarray([0., math.sin(.3), 0., math.cos(.3)])))
        _save(
            path, time_sec=time, joint_names=names,
            joint_pos_rad=canonical[:, ::-1],
            root_pos_w_m=np.zeros((3, 3)),
            root_quat_xyzw=quat_xyzw,
            time_clean_at_noisy_sec=np.asarray([0., .04, .08]),
            noisy_pair_valid_mask=np.asarray([True, False, True]),
        )
        mode = "joint_root_pose"
    else:
        time = np.asarray([0., .04, .08])
        _save(
            path, time_sec=time,
            target_body_names=np.asarray(("left_ankle_roll_link",)),
            target_body_pos_w=np.ones((3, 1, 3)),
            time_clean_at_noisy_sec=time,
            noisy_pair_valid_mask=np.ones(3, dtype=bool),
        )
        mode = "body_targets_only"
    return _descriptor(path, workspace), mode


def _index(tmp_path):
    workspace = tmp_path/"workspace"
    index = tmp_path/"index"
    index.mkdir()
    poison = workspace/"rollout"/"POISON_NEVER_READ.npz"
    poison.parent.mkdir(parents=True)
    poison.write_bytes(b"rollout")
    references, noise = [], []
    for parent in ("parent_a", "parent_b"):
        source = _reference(workspace, parent)
        references.append(dict(
            id=parent, parent_id=parent, split="train", source=source,
            source_field="reference",
        ))
        variants = ("P01", "R17", "R08") if parent == "parent_a" else ("P01",)
        for variant in variants:
            descriptor, mode = _noise(workspace, parent, variant)
            noise.append(dict(
                id=f"{parent}/{variant}", parent_id=parent, variant_id=variant,
                split="train", representation_mode=mode,
                condition_only=mode == "body_targets_only",
                source=descriptor, source_field="trajectory",
                lineage_fingerprints=dict(data_fingerprint_sha256="d"*64),
                time_mapping=dict(
                    source_field=("clean_time_at_noisy_s"
                                  if variant.startswith("P")
                                  else "time_clean_at_noisy_sec"),
                    valid_mask_field=("noisy_to_clean_valid"
                                      if variant.startswith("P")
                                      else "noisy_pair_valid_mask"),
                ),
            ))
    (index/"references.jsonl").write_text(
        "".join(json.dumps(row)+"\n" for row in references)
    )
    (index/"noise.jsonl").write_text(
        "".join(json.dumps(row)+"\n" for row in noise)
    )
    payload = dict(
        schema="md_pmg.pbfm_reference_index.v1",
        dataset=dict(workspace=str(workspace)),
        integrity=dict(noise_digest_sha256="n"*64),
    )
    (index/"index.json").write_text(json.dumps(payload))
    return index


def _full_noise(mapping, valid, joint, quat_xyzw):
    frames = len(mapping)
    return dict(
        time_sec=np.arange(frames, dtype=np.float64)*.01,
        noise_to_parent_actual_time=np.asarray(mapping, dtype=np.float64),
        noise_valid_mask=np.asarray(valid, dtype=bool),
        joint_pos_rad=np.asarray(joint, dtype=np.float64),
        root_pos_w=np.arange(frames*3, dtype=np.float64).reshape(frames, 3),
        root_quat_xyzw=np.asarray(quat_xyzw, dtype=np.float64),
    )


def _reference_time():
    return dict(time_sec=np.arange(6, dtype=np.float64)/50.)


def test_alignment_interpolates_q_root_and_shortest_nonidentity_slerp():
    identity = np.asarray([0., 0., 0., 1.])
    z90 = np.asarray([0., 0., 1., 0.])
    noise = _full_noise(
        [0., .08], [True, True],
        np.stack((np.zeros(27), np.arange(27)+1.)),
        np.stack((identity, z90)),
    )
    aligned = align_noise(_reference_time(), noise)
    assert aligned["q"].shape == (3, 27)
    np.testing.assert_allclose(aligned["q"][1], (np.arange(27)+1.)/2.)
    np.testing.assert_allclose(aligned["root_position"][1], (1.5, 2.5, 3.5))
    np.testing.assert_allclose(
        aligned["root_quaternion"][1],
        (math.cos(math.pi/4), 0., 0., math.sin(math.pi/4)),
        atol=1e-6,
    )
    assert aligned["valid"].all()


def test_invalid_mapping_gap_is_not_bridged():
    identity = np.tile((0., 0., 0., 1.), (3, 1))
    noise = _full_noise(
        [0., .04, .08], [True, False, True],
        np.stack((np.zeros(27), np.ones(27), np.full(27, 2.))),
        identity,
    )
    aligned = align_noise(_reference_time(), noise)
    assert aligned["valid"].tolist() == [True, False, True]
    assert (aligned["q"][1] == 0).all()
    np.testing.assert_allclose(aligned["q"][0], 0.)
    np.testing.assert_allclose(aligned["q"][2], 2.)


def test_prepare_cache_excludes_target_only_and_never_reads_rollout(
        tmp_path, monkeypatch):
    index = _index(tmp_path)
    opened = []
    original = np.load

    def tracked(path, *args, **kwargs):
        opened.append(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracked)
    output = tmp_path/"cache"
    manifest = prepare_noise_cache(index, output, workers=2)

    assert not any("POISON" in path or "rollout" in path for path in opened)
    assert manifest["schema"] == "md_pmg.noise_history_cache.v1"
    assert manifest["counts"]["parents"] == 2
    assert manifest["counts"]["variants"] == 3
    assert manifest["counts"]["excluded_target_only"] == 1
    assert {row["variant_id"] for row in manifest["excluded"]} == {"R08"}
    record = next(row for row in manifest["records"] if row["id"] == "parent_a")
    payload = torch.load(output/record["path"], weights_only=False)
    assert payload["schema"] == NOISE_SCHEMA
    assert payload["q"].shape == (2, 3, 27)
    assert payload["q"].dtype == torch.float32
    assert payload["root_quaternion"].dtype == torch.float32
    assert payload["valid"].shape == (2, 3)
    assert payload["reference"]["frame_stride"] == 2
    assert len(payload["sources"]) == 2


def test_bank_packs_per_parent_variants_and_clamped_frame_offsets(tmp_path, skeleton):
    from md_pmg.pbfm_history import _atomic_torch_save

    paths = []
    for parent, variants in (("a", 2), ("b", 0)):
        if not variants:
            paths.append(None)
            continue
        path = tmp_path/f"{parent}.pt"
        _atomic_torch_save(dict(
            schema=NOISE_SCHEMA,
            parent_id=parent,
            variant_ids=["P01", "R17"],
            q=torch.arange(variants*4*27, dtype=torch.float32).reshape(variants, 4, 27),
            root_position=torch.zeros(variants, 4, 3),
            root_quaternion=torch.tensor((1., 0., 0., 0.)).expand(variants, 4, 4),
            valid=torch.ones(variants, 4, dtype=torch.bool),
            sources=[dict(variant_id=name, sha256="a"*64)
                     for name in ("P01", "R17")],
        ), path)
        paths.append(str(path))
    records = [
        dict(id="a", frames=4, noise_cache=paths[0]),
        dict(id="b", frames=4),
    ]
    shared_manifest = {"noise_manifest": {"manifest_sha256": "same-global-cache"}}
    bank = PBFMHistoryBank(SimpleNamespace(
        device="cpu", records=records, root=tmp_path, manifest=shared_manifest
    ), skeleton=skeleton)
    empty_rank = PBFMHistoryBank(SimpleNamespace(
        device="cpu", records=records[1:], root=tmp_path, manifest=shared_manifest))
    assert bank.cache_digest == empty_rank.cache_digest == "same-global-cache"
    assert bank.parent_count == 1 and bank.variant_count == 2
    assert bank.variant_counts.tolist() == [2, 0]
    assert bank.variant_offsets.tolist() == [0, 2]
    assert bank.frame_offsets.tolist() == [0, 4]
    assert bank.has_noise(torch.tensor([0, 1])).tolist() == [True, False]
    gathered = bank.gather(
        torch.tensor([0, 0]),
        torch.tensor([[0, 1, 3], [3, 3, 3]]),
    )
    assert gathered["q"].shape == (2, 3, 27)
    assert gathered["valid"].all()
    assert 0 <= gathered["variant"][0] < 2
    from md_pmg.features import quaternion_to_matrix
    expected_position, expected_rotation = skeleton(
        gathered["q"], gathered["root_position"], quaternion_to_matrix(gathered["root_quaternion"]))
    torch.testing.assert_close(gathered["position"], expected_position)
    torch.testing.assert_close(gathered["rotation"], expected_rotation)


def test_both_sampler_routes_expose_reference_index_and_source_frame(tmp_path):
    from md_pmg.data import observation_indices
    frames = 8
    path = tmp_path/"clip.pt"
    position = torch.zeros(frames, 32, 3)
    position[..., 2] = .5+torch.arange(frames).float()[:, None]*.01
    torch.save(dict(
        position=position,
        rotation=torch.eye(3).expand(frames, 32, 3, 3),
        q=torch.arange(frames).float()[:, None].expand(frames, 27),
        support_height=torch.zeros(frames, 4),
        support_id=torch.zeros(frames, 4, dtype=torch.long),
        depth=torch.full((4, 40, 40), .5, dtype=torch.float16),
        valid=torch.ones(4, 40, 40, dtype=torch.bool),
        observation_index=observation_indices(torch.arange(0, 16, 5), frames),
        scene=dict(triangles=torch.empty(0, 3, 3), triangle_owners=torch.empty(0, dtype=torch.long),
                   planes=[], floor=0., excluded=0),
    ), path)
    (tmp_path/"manifest.json").write_text(json.dumps(dict(
        schema="md_pmg.positions.v3", coordinate_frame="z_up", fps=25,
        records=[dict(id="clip", path=path.name, split="train", frames=frames,
                      motion_class="stair_up")],
    )))
    corpus = Corpus(tmp_path, "cpu", purpose="generator", progress=False)
    direct = corpus.sample(3, 8, 4, augment=False)
    assert direct["clip_index"].tolist() == [0, 0, 0]
    assert direct["source_frame"].shape == (3, 8)
    corpus.configure_sampling(
        weights={"flat": 0., "stair_up": 1., "stair_down": 0.},
        repeat_stair_endpoints=True,
    )
    corpus.allocate(8, 8, seed=3, step=1, core_length=4)
    balanced = corpus.sample(8, 8, 4, augment=False)
    assert balanced["clip_index"].eq(0).all()
    assert balanced["source_frame"].min() == 0
    assert balanced["source_frame"].max() < frames
    assert (balanced["source_frame"][:, 1:]
            >= balanced["source_frame"][:, :-1]).all()


def _root_sample(skeleton, frames=28, batch=2):
    q = torch.zeros(batch, frames, 27)
    root = torch.zeros(batch, frames, 3)
    root[..., 0] = torch.arange(frames)[None]*.01
    root[..., 2] = .7
    position, rotation = skeleton.from_raw(
        q, root, torch.tensor((1., 0., 0., 0.)).expand(batch, frames, 4)
    )
    depth = torch.full((batch, 40, 40), .5)
    return dict(
        q=q, position=position, rotation=rotation,
        support_height=torch.zeros(batch, frames, 4),
        support_id=torch.zeros(batch, frames, 4, dtype=torch.long),
        erp=torch.stack((depth, torch.ones_like(depth)), 1),
        next_erp=torch.stack((depth+.1, torch.ones_like(depth)), 1),
        next_capture_time=torch.arange(batch, dtype=torch.float32)+8,
        origin=torch.zeros(batch, 3),
        yaw=torch.eye(3).expand(batch, 3, 3),
        scene_id=torch.arange(batch),
        clip_index=torch.zeros(batch, dtype=torch.long),
        source_frame=torch.arange(frames)[None].expand(batch, -1).clone(),
    )


class _Observer:
    def __init__(self, skeleton):
        self.skeleton = skeleton
        self.prefix = None
        self.rescans = 0

    def support(self, prefix, state):
        self.prefix = {key: value.clone() for key, value in prefix.items()}
        count, frames = prefix["q"].shape[:2]
        return (prefix["position"][..., 28:, 2].amin(-1, keepdim=True)
                .expand(-1, -1, 4),
                torch.zeros(count, frames, 4, dtype=torch.long))

    def rescan(self, prefix, state, capture_time, cached_next, history, augment):
        self.rescans += 1
        return cached_next+1.


class _NoiseBank:
    def __init__(self, root_position):
        self.root_position = root_position
        self.gathers = 0

    def has_noise(self, clip_index):
        return torch.ones_like(clip_index, dtype=torch.bool)

    def gather(self, clip_index, source_frame):
        self.gathers += 1
        shape = source_frame.shape
        q = torch.zeros(*shape, 27)
        q[..., 0] = source_frame.float()
        return dict(
            q=q,
            root_position=self.root_position.index_select(0, clip_index)[:, :shape[1]],
            root_quaternion=torch.tensor((1., 0., 0., 0.)).expand(
                *shape, 4
            ),
            valid=torch.ones(shape, dtype=torch.bool),
            variant_id=["P01"]*shape[0],
        )


def test_noise_selected_history_skips_generation_and_preserves_reference_future(skeleton):
    config = ModelConfig(
        coordinate_frame="z_up", decoder_representation="joint_local_v2",
        contact_head="raw_mse", tokenizer=Network(16, 1, 4, 32),
        root=Network(16, 1, 4, 32), body=Network(16, 1, 4, 32),
        latent_dim=64,
    )
    model = RootPredictor(config, Tokenizer(config), MotionStatistics(config))
    data = _root_sample(skeleton)
    root_position = torch.zeros(2, 12, 3)
    root_position[..., 2] = .71
    bank = _NoiseBank(root_position)
    observer = _Observer(skeleton)
    calls = []
    handle = model.root.register_forward_hook(lambda *_: calls.append(True))
    reference_future_q = data["q"][:, 12:].clone()
    reference_history_q = data["q"][:, 4:12].clone()
    current, recovered = mix_generated_root_history(
        model, data, history=8, generation=12, advance=4,
        observer=observer, probability=1., step=0,
        noise_bank=bank, noise_probability=1.,
    )
    handle.remove()

    assert recovered.all()
    assert calls == []
    assert current["history_kind"].tolist() == [2, 2]
    assert bank.gathers == 1 and observer.rescans == 1
    torch.testing.assert_close(
        current["q"][:, :8, 0],
        torch.arange(4, 12).float().expand(2, -1),
    )
    torch.testing.assert_close(current["q"][:, 8:], reference_future_q)
    torch.testing.assert_close(
        current["reference_history_q"], reference_history_q, atol=0, rtol=0
    )
    torch.testing.assert_close(
        observer.prefix["q"][:, 4:12, 0],
        torch.arange(4, 12).float().expand(2, -1),
    )


def test_noisy_world_root_uses_rotated_basis_origin(skeleton):
    config = ModelConfig(
        coordinate_frame="z_up", decoder_representation="joint_local_v2",
        contact_head="raw_mse", tokenizer=Network(16, 1, 4, 32),
        root=Network(16, 1, 4, 32), body=Network(16, 1, 4, 32), latent_dim=64,
    )
    model = RootPredictor(config, Tokenizer(config), MotionStatistics(config))
    data = _root_sample(skeleton)
    data["origin"][:] = torch.tensor((2., 3., .1))
    data["yaw"] = torch.tensor(((0., -1., 0.), (1., 0., 0.), (0., 0., 1.))).expand(2, 3, 3)
    root = torch.tensor((5., 7., .7)).expand(2, 12, 3).clone()
    observer = _Observer(skeleton)
    mix_generated_root_history(
        model, data, 8, 12, 4, observer, probability=1., step=0,
        noise_bank=_NoiseBank(root), noise_probability=1.,
    )
    expected = torch.einsum("bij,btj->bti", data["yaw"], root)-data["origin"][:, None]
    torch.testing.assert_close(observer.prefix["position"][:, :, 0], expected)


def test_recovered_half_batch_partitions_generated_and_noise_rows(skeleton):
    config = ModelConfig(
        coordinate_frame="z_up", decoder_representation="joint_local_v2",
        contact_head="raw_mse", tokenizer=Network(16, 1, 4, 32),
        root=Network(16, 1, 4, 32), body=Network(16, 1, 4, 32),
        latent_dim=64,
    )
    model = RootPredictor(config, Tokenizer(config), MotionStatistics(config))
    data = _root_sample(skeleton, batch=4)
    root_position = torch.zeros(4, 12, 3)
    root_position[..., 2] = .71
    bank = _NoiseBank(root_position)
    calls = []
    handle = model.root.register_forward_hook(lambda *_: calls.append(True))
    current, recovered = mix_generated_root_history(
        model, data, history=8, generation=12, advance=4,
        observer=_Observer(skeleton), probability=.5, step=1,
        noise_bank=bank, noise_probability=.5,
    )
    handle.remove()

    assert recovered.sum() == 2
    kind = current["history_kind"]
    assert (kind == 1).sum() == 1
    assert (kind == 2).sum() == 1
    assert kind.eq(0).sum() == 2
    assert len(calls) == 1 and bank.gathers == 1
