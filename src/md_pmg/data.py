"""Prepare once; sample windows, conditions and observations entirely on GPU."""

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch
from tqdm import tqdm

from .erp import prepare_erp
from .features import build_features, root_conditions, horizontal_position
from .generator import Request
from .geometry import load_scene, support_query, SceneGeometry
from .sampling import (MOTION_CLASSES, MOTION_CLASS_INDEX, balanced_quotas,
                       classify_motion, normalize_motion_class, rank_class_counts,
                       validate_weights)
from .skeleton import Skeleton, JOINT_NAMES


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def observation_indices(capture_frames, motion_frames):
    """25Hz motion to 50Hz capture ticks at 60/80/100ms latency, <=300ms age."""
    source_frame = capture_frames.long()
    frame = 2*torch.arange(motion_frames, device=source_frame.device)
    arrival = frame[:, None]-source_frame.new_tensor([3, 4, 5])
    index = torch.searchsorted(source_frame, arrival.contiguous(), right=True)-1
    age = frame[:, None]-source_frame[index.clamp_min(0)]
    return torch.where((index >= 0) & (age <= 15), index, -1)


@torch.no_grad()
def refresh_erp_indices(cache, erp_cache, output):
    """Copy a prepared cache, changing only its ERP indices and provenance."""
    source, erp_root, output = Path(cache), Path(erp_cache), Path(output)
    manifest = json.loads((source/"manifest.json").read_text())
    erp_manifest = json.loads((erp_root/"manifest.json").read_text())
    if (manifest["schema"] not in ("md_pmg.positions.v1", "md_pmg.positions.v2", "md_pmg.positions.v3")
            or (manifest["schema"] == "md_pmg.positions.v3" and manifest.get("coordinate_frame") != "z_up")
            or manifest["fps"] != 25
            or erp_manifest["contract"]["depth_metric"] != "optical_z_m"
            or manifest["erp_manifest_sha256"] != sha256(erp_root/"manifest.json")):
        raise ValueError("Index refresh requires the original matching ERP manifest and 25Hz cache")
    # A separate new directory also protects source caches that use hard links.
    output.mkdir(parents=True, exist_ok=False)
    erp_records = {entry["id"]: entry for row in erp_manifest["records"]
                   for entry in (row, *row.get("variants", []))}
    changed, frames = 0, 0
    records = []
    for row in tqdm(manifest["records"], desc="Refresh ERP indices", unit="clip"):
        variants = []
        for entry in row.get("variants", [row]):
            payload = torch.load(source/entry["path"], map_location="cpu", weights_only=False, mmap=True)
            erp = torch.load(erp_root/erp_records[entry["id"]]["cache"], map_location="cpu",
                             weights_only=False, mmap=True)
            index = observation_indices(erp["frame"], row["frames"])
            changed += int((index != payload["observation_index"]).sum())
            frames += row["frames"]
            payload["observation_index"] = index
            if "erp_cache" in payload:
                payload["erp_cache"] = str((source/payload["erp_cache"]).resolve())
            path = output/entry["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
            variants.append(dict(entry, cache_sha256=sha256(path), bytes=path.stat().st_size))
        updated = dict(row, cache_sha256=variants[0]["cache_sha256"])
        if "variants" in row:
            updated["variants"] = variants
        records.append(updated)
    report = dict(source=str(source.resolve()), clips=len(records), motion_frames=frames,
                  index_entries=3*frames, changed_entries=changed,
                  convention="50Hz_integer_ticks_delay_3_4_5_age_le_15",
                  source_manifest_sha256=sha256(source/"manifest.json"),
                  implementation_sha256=sha256(Path(__file__)))
    manifest.update(records=records, erp_index_refresh=report)
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2))
    (output/"index-refresh.json").write_text(json.dumps(report, indent=2))
    return report


def _prepare_init(config, floor):
    global _prepare_config, _prepare_floor, _prepare_skeleton
    torch.set_num_threads(config.get("cpu_threads", 1))
    _prepare_config, _prepare_floor = config, floor
    _prepare_skeleton = Skeleton(config["urdf"]).to(config.get("device", "cpu"))


@torch.no_grad()
def _prepare_clip(task):
    record, erp_record, split = task
    config, skeleton = _prepare_config, _prepare_skeleton
    output, erp_root = Path(config["output"]), Path(config["erp_cache"])
    started = time.perf_counter()
    raw_path = Path(record["path"])
    if config.get("raw_root"):
        raw_path = Path(config["raw_root"]) / record["relative_path"]
    source_hash = sha256(raw_path)
    with np.load(raw_path, allow_pickle=False) as source:
        fps = float(np.asarray(source["fps"]).reshape(-1)[0])
        if fps != 50:
            raise ValueError(f"Expected source 50Hz, got {fps}: {raw_path}")
        names = source["joint_names"].astype(str).tolist()
        indices = [names.index(n) for n in JOINT_NAMES]
        root = source["body_names"].astype(str).tolist().index("base_link")
        q = torch.from_numpy(source["joint_pos"][::2, indices].copy()).float().to(skeleton.offsets.device)
        p = torch.from_numpy(source["body_pos_w"][::2, root].copy()).float().to(q.device)
        r = torch.from_numpy(source["body_quat_w"][::2, root].copy()).float().to(q.device)
    position, rotation = skeleton.from_raw(q, p, r)
    timings = dict(motion_fk=time.perf_counter()-started, geometry=0., support=0., erp_io=0., write=0.)
    entries = (erp_record.get("variants", [erp_record]) if config.get("include_variants", False)
               else [erp_record])
    variants = []
    for i, entry in enumerate(entries):
        if entry["source_identity"].get("source_sha256") != source_hash:
            raise ValueError(f"ERP/raw mismatch: {entry['id']}")
        tick = time.perf_counter()
        identity = entry["source_identity"]["scene"]
        object_path = (Path(identity["object"]) if identity.get("object") is not None
                       else raw_path.parent.parent/"object"/raw_path.name)
        if identity.get("object_sha256"):
            if sha256(object_path) != identity["object_sha256"]:
                raise ValueError(f"ERP/object mismatch: {entry['id']}")
            for mesh in identity["meshes"]:
                if sha256(object_path.parent.parent/mesh["mesh"]) != mesh["mesh_sha256"]:
                    raise ValueError(f"ERP/mesh mismatch: {mesh['mesh']}")
        elif identity.get("flat") and object_path.exists():
            raise ValueError(f"Floor-only ERP has a different object scene: {entry['id']}")
        scene = load_scene(raw_path, _prepare_floor, object_path=object_path)
        timings["geometry"] += time.perf_counter()-tick
        tick = time.perf_counter()
        support, support_id = support_query(position[..., 28:, :], scene)
        timings["support"] += time.perf_counter()-tick
        tick = time.perf_counter()
        erp_path = erp_root/entry["cache"]
        if entry.get("cache_sha256") and sha256(erp_path) != entry["cache_sha256"]:
            raise ValueError(f"ERP payload changed: {entry['id']}")
        erp = torch.load(erp_path, map_location="cpu", weights_only=False, mmap=True)
        index = observation_indices(erp["frame"], len(q))
        timings["erp_io"] += time.perf_counter()-tick
        payload = dict(support_height=support.cpu(), support_id=support_id.cpu(), scene=scene,
                       observation_index=index,
                       source_sha256=source_hash, source=str(raw_path), id=entry["id"])
        if config.get("include_variants", False):
            payload["erp_cache"] = str(erp_path.resolve())
        else:
            payload.update(depth=erp["depth"], valid=erp["valid"])
        if i == 0:
            payload.update(position=position.cpu(), rotation=rotation.cpu(), q=q.cpu())
        name = record["id"] if i == 0 else entry["id"]
        filename = (f"clips/{record['id'][:2]}/{name}.pt"
                    if config.get("include_variants", False) else name+".pt")
        path = output/filename
        path.parent.mkdir(parents=True, exist_ok=True)
        tick = time.perf_counter()
        torch.save(payload, path)
        variants.append(dict(id=entry["id"], path=filename, cache_sha256=sha256(path),
                             excluded_components=scene["excluded"], bytes=path.stat().st_size,
                             captures=len(erp["depth"]), erp_cache_sha256=entry.get("cache_sha256"),
                             scene_object=identity.get("object"),
                             scene_object_sha256=identity.get("object_sha256")))
        timings["write"] += time.perf_counter()-tick
    return dict(id=record["id"], path=variants[0]["path"], split=split, frames=len(q),
                source=str(raw_path), source_sha256=source_hash,
                cache_sha256=variants[0]["cache_sha256"],
                excluded_components=variants[0]["excluded_components"],
                variants=variants, prepare_seconds=timings)


@torch.no_grad()
def prepare(config):
    """Parallel offline FK/support conversion; preserve all selected ERP variants."""
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(config["motion_manifest"]).read_text())
    erp_root = Path(config["erp_cache"])
    erp_manifest = json.loads((erp_root/"manifest.json").read_text())
    erp_records = {r["id"]: r for r in erp_manifest["records"]}
    if erp_manifest["contract"]["depth_metric"] != "optical_z_m":
        raise ValueError("ERP must contain optical depth in metres")
    asset_hash = sha256(config["urdf"])
    if erp_manifest["contract"]["urdf_sha256"] != asset_hash:
        raise ValueError("ERP and selected URDF differ; regenerate matching ERP first")
    tasks = [(record, erp_records[record["id"]], split) for split in ("train", "validation")
             for record in manifest[split]]
    workers = config.get("workers", 1)
    floor = erp_manifest["contract"]["floor_z"]
    rows = []
    with (output/"progress.jsonl").open("w") as progress:
        if workers == 1:
            _prepare_init(config, floor)
            results = map(_prepare_clip, tasks)
            for row in tqdm(results, total=len(tasks), desc="Prepare motion/scenes", unit="clip"):
                rows.append(row)
                progress.write(json.dumps(row)+"\n")
                progress.flush()
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_prepare_init, initargs=(config, floor)) as pool:
                for row in tqdm(pool.map(_prepare_clip, tasks, chunksize=1), total=len(tasks),
                                desc="Prepare motion/scenes", unit="clip"):
                    rows.append(row)
                    progress.write(json.dumps(row)+"\n")
                    progress.flush()
    skeleton = Skeleton(config["urdf"])
    result = dict(schema="md_pmg.positions.v3", coordinate_frame="z_up", fps=25, urdf=skeleton.urdf,
                  urdf_sha256=asset_hash, joint_names=JOINT_NAMES, nodes=skeleton.link_names,
                  erp_manifest_sha256=sha256(erp_root/"manifest.json"),
                  erp_manifest=str((erp_root/"manifest.json").resolve()),
                  motion_manifest=str(Path(config["motion_manifest"]).resolve()),
                  motion_manifest_sha256=sha256(config["motion_manifest"]),
                  converter_sha256={name: sha256(Path(__file__).with_name(name))
                                    for name in ("data.py", "skeleton.py", "features.py", "geometry.py")},
                  records=rows)
    (output/"manifest.json").write_text(json.dumps(result, indent=2))
    return result


class Corpus:
    """Flat device-resident storage with weighted legal-start sampling."""
    def __init__(self, path, device, split="train", rank=0, world=1, progress=True,
                 purpose="generator", raycast=False):
        if purpose not in ("tokenizer", "generator"):
            raise ValueError("Corpus purpose must be 'tokenizer' or 'generator'")
        if raycast and purpose != "generator":
            raise ValueError("Raycast storage is only needed for generator histories")
        if rank < 0 or rank >= world:
            raise ValueError(f"Invalid rank {rank} for world size {world}")
        path = Path(path)
        self.root = path
        self.manifest = json.loads((path / "manifest.json").read_text())
        if (self.manifest.get("schema") != "md_pmg.positions.v3"
                or self.manifest.get("coordinate_frame") != "z_up"):
            raise ValueError("Corpus requires positions.v3 z_up cache; migrate old caches offline")
        records = [r for r in self.manifest["records"] if r["split"] == split]
        if not records:
            raise ValueError(f"No {split} clips in {path}")
        # Motion classes are offline annotations. Do not inspect other ranks'
        # payloads during startup; unconfigured sampling never needs them.
        for row in records:
            row["motion_class"] = normalize_motion_class(row.get("motion_class"))
        self.global_records = records
        self.global_motion_class = tuple(row["motion_class"] for row in records)
        self.global_lengths = torch.tensor([r["frames"] for r in records], dtype=torch.long)
        # Startup-only deterministic greedy frame balancing.
        shards, loads = [[] for _ in range(world)], [0]*world
        for row in sorted(records, key=lambda r: -r["frames"]):
            least = min(range(world), key=loads.__getitem__)
            shards[least].append(row)
            loads[least] += row["frames"]
        self.shard_lengths = [torch.tensor([r["frames"] for r in shard], dtype=torch.long)
                              for shard in shards]
        self._legal_by_length = {}
        record_rank = {id(row): rank for rank, shard in enumerate(shards) for row in shard}
        self.record_rank = torch.tensor([record_rank[id(row)] for row in records])
        records = shards[rank]
        if not records:
            raise ValueError(f"No {split} clips on rank {rank}; use fewer ranks")
        self.allocation = loads
        self.records, self.device = records, torch.device(device)
        self.motion_class = tuple(row["motion_class"] for row in records)
        self._balanced_config = None
        self._pending_sampling = None
        self.last_sampling_plan = None
        self.purpose, self.rank, self.world, self.split = purpose, rank, world, split
        if raycast:
            self.ray_scenes = []
            self.observation_contract = None
            capture_ticks = [torch.full((1,), -1, dtype=torch.long)]
        keys = ("position", "rotation", "support_height", "support_id", "q")
        storage = {k: [] for k in keys}
        if purpose == "generator":
            depths = [torch.zeros(1, 40, 40, dtype=torch.float16)]
            valids = [torch.zeros(1, 40, 40, dtype=torch.bool)]
        else:
            depths, valids = [], []
        mappings, scenes, lengths = [], [], []
        support_heights, support_ids, variant_lengths, variant_counts = [], [], [], []
        offset = 1
        for row in tqdm(records, desc=f"Load/transfer rank {rank}", disable=not progress):
            # Map combined storage lazily: unused ERP tensor pages are not read
            # into resident CPU memory during motion-only Tokenizer training.
            clip = torch.load(path/row["path"], map_location="cpu", weights_only=False, mmap=True)
            for key in keys:
                storage[key].append(clip[key])
            if purpose == "generator":
                variants = row.get("variants", [row])
                variant_counts.append(len(variants))
                for variant in variants:
                    item = (clip if variant["path"] == row["path"] else torch.load(
                        path/variant["path"], map_location="cpu", weights_only=False, mmap=True))
                    mapping = item["observation_index"]
                    mappings.append(torch.where(mapping >= 0, mapping+offset,
                                                torch.zeros_like(mapping)))
                    erp_path = variant.get("erp_cache", item.get("erp_cache"))
                    observation = (torch.load(erp_path, map_location="cpu",
                                              weights_only=False, mmap=True)
                                   if erp_path is not None else item)
                    depths.append(observation["depth"])
                    valids.append(observation["valid"])
                    if raycast:
                        contract = {key: observation.get(key) for key in ("calibration_identity", "view")}
                        if self.observation_contract is None:
                            self.observation_contract = contract
                        elif contract != self.observation_contract:
                            raise ValueError("Mixed camera/calibration contracts in ERP sidecars")
                        capture_ticks.append(observation["frame"])
                        self.ray_scenes.append({key: item["scene"][key] for key in
                                                ("triangles", "triangle_owners", "floor")})
                    offset += len(observation["depth"])
                    scenes.append({key: item["scene"][key] for key in ("planes", "floor", "excluded")})
                    support_heights.append(item["support_height"])
                    support_ids.append(item["support_id"])
                    variant_lengths.append(row["frames"])
            lengths.append(row["frames"])
        self.storage = {k: torch.cat(v).to(device) for k, v in storage.items()}
        if purpose == "generator":
            self.depth = torch.cat(depths).to(device)
            self.observed = torch.cat(valids).to(device)
            self.observation_index = torch.cat(mappings).to(device)
            self.scene = SceneGeometry(scenes).to(device)
            self.support_height = torch.cat(support_heights).to(device)
            self.support_id = torch.cat(support_ids).to(device)
            self.variant_counts = torch.tensor(variant_counts, device=device)
            self.variant_offsets = self.variant_counts.cumsum(0)-self.variant_counts
            variant_lengths = torch.tensor(variant_lengths, device=device)
            self.variant_frame_offsets = variant_lengths.cumsum(0)-variant_lengths
            if raycast:
                self.capture_ticks = torch.cat(capture_ticks).to(device)
        self.lengths = torch.tensor(lengths, device=device)
        self.offsets = self.lengths.cumsum(0)-self.lengths
        self.time = torch.arange(248, device=device)

    @staticmethod
    def _validate_window(length, history):
        if length > 248 or length % 4 or history < 4:
            raise ValueError("Windows require 4-frame blocks, <=248 frames and >=4 history")
        if history > length:
            raise ValueError(f"History {history} exceeds requested window length {length}")

    def rank_legal_starts(self, length):
        """Legal starts per rank, computed from the unsharded corpus."""
        self._validate_window(length, 4)
        if length not in self._legal_by_length:
            self._legal_by_length[length] = torch.stack([
                (sizes-length+1).clamp_min(0).sum() for sizes in self.shard_lengths])
        return self._legal_by_length[length]

    def configure_sampling(self, weights, repeat_stair_endpoints=True,
                           infer_missing_motion_classes=False):
        """Enable exact terrain quotas; the unconfigured sampler stays unchanged."""
        normalized = validate_weights(weights)
        missing_classes = [row for row in self.global_records
                           if row.get("motion_class") is None]
        if missing_classes and not infer_missing_motion_classes:
            raise ValueError(
                "Balanced sampling requires manifest motion_class annotations; "
                "rerun the offline stair audit or explicitly allow class inference"
            )
        for row in missing_classes:
            clip_path = self.root/row["path"]
            clip = torch.load(clip_path, map_location="cpu",
                              weights_only=False, mmap=True)
            row["motion_class"] = classify_motion(
                clip["position"][:, 0].numpy(),
                clip["support_height"].numpy(),
                self.manifest.get("fps", 25),
                source=row.get("source", row["id"]),
            )
        if missing_classes:
            self.global_motion_class = tuple(
                row["motion_class"] for row in self.global_records)
            self.motion_class = tuple(row["motion_class"] for row in self.records)
        global_class = torch.tensor([MOTION_CLASS_INDEX[name]
                                     for name in self.global_motion_class])
        missing = [name for index, name in enumerate(MOTION_CLASSES)
                   if normalized[index] > 0 and not (global_class == index).any()]
        if missing:
            raise ValueError(f"Nonzero terrain weights have no clips: {missing}")
        self._balanced_config = dict(
            weights=tuple(float(value) for value in normalized),
            repeat_stair_endpoints=bool(repeat_stair_endpoints),
            global_class=global_class,
        )
        self._pending_sampling = None
        self.last_sampling_plan = None
        self._local_class_mask = torch.stack([
            torch.tensor([name == motion for name in self.motion_class])
            for motion in MOTION_CLASSES
        ]).to(self.device)

    def _class_mass(self, core_length):
        config = self._balanced_config
        if config is None:
            raise RuntimeError("Configure balanced sampling before requesting class quotas")
        global_class = config["global_class"]
        mass = torch.zeros((self.world, len(MOTION_CLASSES)), dtype=torch.float64)
        for class_index, name in enumerate(MOTION_CLASSES):
            selected = global_class == class_index
            if name != "flat" and config["repeat_stair_endpoints"]:
                eligible = self.global_lengths.double()
            else:
                eligible = (self.global_lengths-core_length+1).clamp_min(0).double()
            mass[:, class_index] = torch.stack([
                eligible[selected & (self.record_rank == rank)].sum()
                for rank in range(self.world)
            ])
        return mass

    def sampling_plan(self, batch_size, length, seed, step, core_length=None):
        """Return deterministic exact quotas without changing sampler state."""
        self._validate_window(length, 4)
        if self._balanced_config is None:
            raise RuntimeError("Configure balanced sampling before requesting a sampling plan")
        core_length = length if core_length is None else int(core_length)
        self._validate_window(core_length, 4)
        if core_length > length:
            raise ValueError("Balanced core length cannot exceed the sampled tensor length")
        weights = dict(zip(MOTION_CLASSES, self._balanced_config["weights"]))
        quotas = balanced_quotas(batch_size, weights)
        mass = self._class_mass(core_length)
        generator = torch.Generator(device="cpu")
        generator.manual_seed((int(seed)+int(step)) % (2**63-1))
        rank_counts = rank_class_counts(quotas, mass, generator)
        pairs = []
        for class_index in range(len(MOTION_CLASSES)):
            for rank in range(self.world):
                pairs.extend([(class_index, rank)]*int(rank_counts[rank, class_index]))
        pairs = torch.tensor(pairs, dtype=torch.long)
        order = torch.randperm(len(pairs), generator=generator)
        pairs = pairs.index_select(0, order)
        local_classes = pairs[pairs[:, 1] == self.rank, 0]
        plan = dict(
            batch_size=int(batch_size),
            length=int(length),
            core_length=core_length,
            seed=int(seed),
            step=int(step),
            weights=weights,
            class_quotas=tuple(int(value) for value in quotas),
            rank_class_counts=rank_counts.tolist(),
            rank_counts=rank_counts.sum(1).tolist(),
            local_classes=local_classes,
        )
        self.last_sampling_plan = plan
        return plan

    def validate_length(self, length):
        self._validate_window(length, 4)
        legal = int(self.rank_legal_starts(length).sum())
        if legal == 0:
            raise ValueError(
                f"Requested window length {length} has no legal start in the global "
                f"{self.split} corpus"
            )

    def allocate(self, batch_size, length, seed, step, core_length=None):
        """Deterministically assign global samples to ranks by legal-start mass."""
        if batch_size < 1:
            raise ValueError("Global sampling batch must be positive")
        if self._balanced_config is not None:
            if (self._pending_sampling is not None
                    and self._pending_sampling["consumed"] < len(
                        self._pending_sampling["classes"])):
                remaining = (len(self._pending_sampling["classes"])
                             - self._pending_sampling["consumed"])
                raise ValueError(f"{remaining} allocated balanced samples were not consumed")
            plan = self.sampling_plan(batch_size, length, seed, step,
                                      core_length=core_length)
            self._pending_sampling = dict(
                classes=plan["local_classes"].to(self.device),
                consumed=0,
                length=length,
                core_length=plan["core_length"],
                plan=plan,
            )
            return plan["rank_counts"]
        self.validate_length(length)
        if self.world == 1:
            return [batch_size]
        weights = self.rank_legal_starts(length)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed)+int(step))
        assigned = torch.multinomial(weights.double(), batch_size, replacement=True,
                                     generator=generator)
        return torch.bincount(assigned, minlength=self.world).tolist()

    def placeholder(self, batch_size, length, history):
        """Finite correctly-shaped tensors for a zero-weight distributed pass."""
        self._validate_window(length, history)
        n, t, device = batch_size, length, self.device
        position = torch.zeros(n, t, 32, 3, device=device)
        rotation = torch.eye(3, device=device).expand(n, t, 32, 3, 3)
        result = dict(
            q=torch.zeros(n, t, 27, device=device),
            position=position,
            rotation=rotation,
            support_height=torch.zeros(n, t, 4, device=device),
            support_id=torch.full((n, t, 4), -1, dtype=torch.long, device=device),
        )
        if self.purpose == "generator":
            erp = prepare_erp(torch.zeros(n, 40, 40, device=device),
                              torch.zeros(n, 40, 40, dtype=torch.bool, device=device), False)
            result.update(
                erp=erp,
                origin=torch.zeros(n, 3, device=device),
                yaw=torch.eye(3, device=device).expand(n, 3, 3),
                scene_id=torch.zeros(n, dtype=torch.long, device=device),
                clip_index=torch.zeros(n, dtype=torch.long, device=device),
                source_frame=torch.zeros(n, t, dtype=torch.long, device=device),
            )
        return result

    def _standalone_classes(self, batch_size, core_length):
        local_mass = self._class_mass(core_length)[self.rank]
        configured = torch.tensor(self._balanced_config["weights"], dtype=torch.float64)
        available = configured*(local_mass > 0)
        if not available.sum():
            raise ValueError(
                f"Configured sampler has no eligible clip class on rank {self.rank} "
                f"for core length {core_length}"
            )
        weights = dict(zip(MOTION_CLASSES, available.tolist()))
        quotas = balanced_quotas(batch_size, weights)
        classes = torch.repeat_interleave(
            torch.arange(len(MOTION_CLASSES)), torch.tensor(quotas)
        ).to(self.device)
        return classes[torch.randperm(len(classes), device=self.device)]

    def _balanced_sample(self, batch_size, length, history, augment, next_history):
        pending = self._pending_sampling
        if pending is not None and pending["consumed"] == len(pending["classes"]):
            pending = None
        if pending is not None:
            if pending["length"] != length:
                raise ValueError(
                    f"Balanced allocation length {pending['length']} != sample length {length}"
                )
            begin = pending["consumed"]
            classes = pending["classes"][begin:begin+batch_size]
            if len(classes) != batch_size:
                raise ValueError(
                    f"Sampled {batch_size} rows but only {len(classes)} allocated rows remain"
                )
            pending["consumed"] += batch_size
            core_length = pending["core_length"]
        else:
            classes = self._standalone_classes(batch_size, length)
            core_length = length
        repeat = self._balanced_config["repeat_stair_endpoints"]
        repeated_rows = classes != MOTION_CLASS_INDEX["flat"] if repeat else (
            torch.zeros(batch_size, dtype=torch.bool, device=self.device))
        fit_length = torch.where(
            repeated_rows,
            torch.ones(batch_size, dtype=torch.long, device=self.device),
            torch.full((batch_size,), core_length, dtype=torch.long, device=self.device),
        )
        starts = (
            self.lengths.unsqueeze(0)-fit_length.unsqueeze(1)+1
        ).clamp_min(0)
        class_prob = self._local_class_mask.index_select(0, classes) & (starts > 0)
        probabilities = torch.where(class_prob, starts, torch.zeros_like(starts))
        clip = torch.multinomial(probabilities.float(), 1).squeeze(1)

        chosen_lengths = self.lengths.index_select(0, clip)
        anchor_span = torch.where(
            repeated_rows,
            chosen_lengths,
            (chosen_lengths-core_length+1).clamp_min(0),
        )
        draw = (
            torch.rand(batch_size, device=self.device)*anchor_span.float()
        ).long()
        anchor = torch.where(repeated_rows, draw-1, draw+history-1)

        raw_frame = anchor[:, None]+self.time[:length]-history+1
        clip_length = self.lengths.index_select(0, clip)
        window_start = anchor-(history-1)
        core_last = (window_start+core_length-1).clamp_min(0).clamp_max(clip_length-1)
        local_frame = raw_frame.clamp_min(0).clamp_max(core_last[:, None])
        real_frame_mask = ((raw_frame >= 0) & (raw_frame < clip_length[:, None])
                           & (self.time[:length] < core_length))
        frame = self.offsets.index_select(0, clip)[:, None]+local_frame
        sample = {
            key: value.index_select(0, frame.flatten()).reshape(
                batch_size, length, *value.shape[1:])
            for key, value in self.storage.items()
        }
        angle = ((torch.rand(batch_size, device=self.device)*2-1)*torch.pi
                 if augment else torch.zeros(batch_size, device=self.device))
        c, s, zero, one = angle.cos(), angle.sin(), torch.zeros_like(angle), torch.ones_like(angle)
        yaw = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(-1, 3, 3)
        p = torch.einsum("bij,btnj->btni", yaw, sample["position"])
        origin = horizontal_position(p[:, history-1, 0])
        sample["position"] = p-origin[:, None, None]
        sample["rotation"] = yaw[:, None, None] @ sample["rotation"]
        sample.update(origin=origin, yaw=yaw, scene_id=clip,
                      real_frame_mask=real_frame_mask, padded=~real_frame_mask,
                      motion_class=classes)
        if self.purpose == "generator":
            sample.update(clip_index=clip, source_frame=local_frame)
            variants = self.variant_offsets.index_select(0, clip)
            if augment:
                variants = variants + (
                    torch.rand(batch_size, device=self.device)
                    *self.variant_counts.index_select(0, clip)
                ).long()
            variant_frame = (
                self.variant_frame_offsets.index_select(0, variants)[:, None]
                + local_frame
            )
            for key in ("support_height", "support_id"):
                sample[key] = getattr(self, key).index_select(
                    0, variant_frame.flatten()
                ).reshape(batch_size, length, 4)
            sample["scene_id"] = variants
            delay = (torch.randint(3, (batch_size,), device=self.device)
                     if augment else torch.ones(
                         batch_size, device=self.device, dtype=torch.long))
            capture = self.observation_index.index_select(
                0, variant_frame[:, history-1]
            ).gather(1, delay[:, None]).squeeze(1)
            sample["erp"] = prepare_erp(
                self.depth.index_select(0, capture).float(),
                self.observed.index_select(0, capture), augment
            )
            if next_history is not None:
                next_capture = self.observation_index.index_select(
                    0, variant_frame[:, next_history-1]
                ).gather(1, delay[:, None]).squeeze(1)
                sample["next_erp"] = prepare_erp(
                    self.depth.index_select(0, next_capture).float(),
                    self.observed.index_select(0, next_capture), augment
                )
                sample["capture_time"] = (
                    self.capture_ticks.index_select(0, capture).float()*.5
                    -window_start
                )
                sample["next_capture_time"] = (
                    self.capture_ticks.index_select(0, next_capture).float()*.5
                    -window_start
                )
        return sample

    def sample(self, batch_size, length, history, augment=True, next_history=None):
        self._validate_window(length, history)
        if next_history is not None and (not hasattr(self, "capture_ticks")
                                          or not history <= next_history <= length):
            raise ValueError("Paired ERP sampling requires raycast storage and an in-window next history")
        if batch_size < 1:
            raise ValueError("Local sampling batch must be positive")
        if self._balanced_config is not None:
            return self._balanced_sample(batch_size, length, history, augment, next_history)
        counts = (self.lengths-length+1).clamp_min(0)
        if int(self.rank_legal_starts(length)[self.rank]) == 0:
            raise ValueError(f"Requested window length {length} has no legal start on local rank "
                             f"{self.rank}")
        clip = torch.multinomial(counts.float(), batch_size, replacement=True)
        start = (torch.rand(batch_size, device=self.device)*counts.index_select(0, clip)).long()
        frame = (self.offsets.index_select(0, clip)+start)[:, None] + self.time[:length]
        sample = {key: value.index_select(0, frame.flatten()).reshape(batch_size, length, *value.shape[1:])
                  for key, value in self.storage.items()}
        angle = ((torch.rand(batch_size, device=self.device)*2-1)*torch.pi
                 if augment else torch.zeros(batch_size, device=self.device))
        c, s, zero, one = angle.cos(), angle.sin(), torch.zeros_like(angle), torch.ones_like(angle)
        yaw = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(-1, 3, 3)
        p = torch.einsum("bij,btnj->btni", yaw, sample["position"])
        origin = horizontal_position(p[:, history-1, 0])
        sample["position"] = p-origin[:, None, None]
        sample["rotation"] = yaw[:, None, None] @ sample["rotation"]
        sample.update(origin=origin, yaw=yaw, scene_id=clip)
        if self.purpose == "generator":
            sample.update(clip_index=clip, source_frame=start[:, None]+self.time[:length])
            variants = self.variant_offsets.index_select(0, clip)
            if augment:
                variants = variants + (torch.rand(batch_size, device=self.device)
                                        *self.variant_counts.index_select(0, clip)).long()
            variant_frame = (self.variant_frame_offsets.index_select(0, variants)+start)[:, None]+self.time[:length]
            for key in ("support_height", "support_id"):
                sample[key] = getattr(self, key).index_select(0, variant_frame.flatten()).reshape(batch_size, length, 4)
            sample["scene_id"] = variants
            delay = (torch.randint(3, (batch_size,), device=self.device)
                     if augment else torch.ones(batch_size, device=self.device, dtype=torch.long))
            capture = self.observation_index.index_select(0, variant_frame[:, history-1]).gather(
                1, delay[:, None]).squeeze(1)
            sample["erp"] = prepare_erp(self.depth.index_select(0, capture).float(),
                                        self.observed.index_select(0, capture), augment)
            if next_history is not None:
                next_capture = self.observation_index.index_select(
                    0, variant_frame[:, next_history-1]).gather(1, delay[:, None]).squeeze(1)
                sample["next_erp"] = prepare_erp(self.depth.index_select(0, next_capture).float(),
                                                self.observed.index_select(0, next_capture), augment)
                # Captures use 50Hz source ticks; model motion uses 25Hz frames.
                sample["capture_time"] = self.capture_ticks.index_select(0, capture).float()*.5-start
                sample["next_capture_time"] = self.capture_ticks.index_select(0, next_capture).float()*.5-start
        return sample


def features(sample, config, start=0, end=None):
    root, body = build_features(sample["position"][:, start:end], sample["rotation"][:, start:end],
                          sample["support_height"][:, start:end], sample["support_id"][:, start:end],
                          config.fps, config.contact_distance, config.contact_speed,
                          link_velocity=not config.local)
    if config.local:
        from .local_motion import heading
        angle = heading(sample["rotation"][:, start:end, 0])
        root = torch.cat((root[..., :3], angle.cos()[..., None], angle.sin()[..., None]), -1)
    return root, body


def sparse_conditions(explicit, probability=.1):
    """Five equally likely spatial modes; no host-side sample loops."""
    b, t, _ = explicit.shape
    device = explicit.device
    mode = torch.randint(5, (b,), device=device)
    frame_scores = torch.rand(b, t, device=device)
    rank = frame_scores.argsort(1).argsort(1)
    count = torch.randint(1, min(t, 4)+1, (b, 1), device=device)
    selected = rank < count
    mask = torch.zeros_like(explicit, dtype=torch.bool)
    root_mode = ((mode == 1)[:, None] & selected) | (mode == 2)[:, None]
    mask[..., :5] = root_mode[..., None]
    keyframe = selected & (mode == 3)[:, None]
    compact = explicit.shape[-1] == 74
    mask[..., 5:38 if compact else 5+285] |= keyframe[..., None]
    if compact:
        # Endpoint constraints live in full Root coordinates; no Root translation needed.
        end_score = torch.rand(b, 4, device=device).argsort(1).argsort(1)
        end_count = torch.randint(1, 5, (b, 1), device=device)
        end_known = selected[..., None] & (end_score < end_count)[:, None] & (mode == 4)[:, None, None]
        mask[..., 38:] = end_known[..., None].expand(-1, -1, -1, 9).reshape(b, t, 36)
        mask &= (torch.rand(b, 1, 1, device=device) >= probability)
        return torch.where(mask, explicit, torch.zeros_like(explicit)), mask
    mask[..., 0] |= keyframe
    mask[..., 1] |= keyframe
    # End effector sets drawn per sample; fixed channel maps created on device.
    end_score = torch.rand(b, 4, device=device).argsort(1).argsort(1)
    end_count = torch.randint(1, 5, (b, 1), device=device)
    end_known = selected[..., None] & (end_score < end_count)[:, None] & (mode == 4)[:, None, None]
    # Four fixed link groups; this loop never scales with batch or frames.
    for i, node in enumerate((9, 15, 21, 27)):
        mask[..., 5+(node-1)*3:5+node*3] |= end_known[..., i, None]
        mask[..., 5+93+node*6:5+93+(node+1)*6] |= end_known[..., i, None]
    mask[..., 0] |= end_known.any(-1)
    mask[..., 1] |= end_known.any(-1)
    mask &= (torch.rand(b, 1, 1, device=device) >= probability)
    return torch.where(mask, explicit, torch.zeros_like(explicit)), mask


@torch.no_grad()
def training_request(sample, history, generation, tokenizer, stats, config, spatial_drop=.1):
    from .local_motion import encoder_body, explicit as make_explicit
    gh, bh = features(sample, config, 0, history)
    gf, bf = features(sample, config, history, history+generation)
    # Encoder sees exactly the same historical features available online.
    body = torch.cat((bh, bf), 1)
    valid = torch.ones(body.shape[:2], device=body.device, dtype=torch.bool)
    latent = tokenizer.encode(encoder_body(body, sample["q"][:, :history+generation], stats),
                              valid, standardized=True)
    # Outside-window conditions use only their requested feature values.
    go, bo = features(sample, config, history)
    explicit = make_explicit(go, bo, sample["q"][:, history:], stats)
    condition, known = sparse_conditions(explicit, spatial_drop)
    request = Request(stats.root.normalize(gh), latent[:, :history//4], valid[:, :history],
                      condition, known, valid[:, history:], sample["erp"],
                      body.new_zeros(body.shape[0], 1, config.text_dim),
                      valid[:, :1], gh[:, 0, 3:5])
    batch = dict(root=gf, body=bf, q=sample["q"][:, history:history+generation],
                 history_q=sample["q"][:, :history],
                 latent=latent[:, history//4:],
                 support_id=sample["support_id"][:, history:history+generation],
                 previous=(sample["position"][:, history-1, 28:], bh[:, -1, -4:] > .5,
                           sample["support_id"][:, history-1]),
                 origin=sample["origin"], yaw=sample["yaw"], scene_id=sample["scene_id"])
    return request, batch
