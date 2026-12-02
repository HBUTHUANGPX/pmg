"""Benchmark the fused CUDA convex query against the legacy dense CUDA path.

Data loading, FK/surface construction, and optimizer work are outside the
timed query. Both implementations receive identical CUDA scene buffers and
query points. The legacy path is kept independent so it cannot dispatch
through the optimized SceneGeometry method.
"""

import argparse
import json
import math
from pathlib import Path
import statistics

import torch

from md_pmg.geometry import RobotSurface, SceneGeometry
from md_pmg.skeleton import Skeleton


MIB = 1024*1024


def _legacy_distance(store, points, scene_ids):
    """Pre-optimization dense CUDA reduction, retained for measurement."""
    plane = store.planes.index_select(0, scene_ids)
    valid = store.plane_valid.index_select(0, scene_ids)
    pieces = store.piece_valid.index_select(0, scene_ids)
    floor = store.floor.index_select(0, scene_ids)
    flat = points.flatten(1, -2)
    distances = []
    chunk = max(1, min(32768, 16777216 //
                       (plane.shape[0]*plane.shape[1]*plane.shape[2])))
    for query in flat.split(chunk, 1):
        d = torch.einsum("bpc,bkfc->bpkf", query, plane[..., :3]) + plane[:, None, ..., 3]
        d = d.masked_fill(~valid[:, None], -torch.inf).max(-1).values
        d = d.masked_fill(~pieces[:, None], torch.inf).min(-1).values
        distances.append(torch.minimum(d, query[..., 2]-floor[:, None]))
    return torch.cat(distances, 1).reshape(points.shape[:-1])


def _load_real_query(record, cache):
    """Read base FK and the selected v2 scene sidecar; retain v1 support."""
    clip = torch.load(cache/record["path"], map_location="cpu", weights_only=False)
    variants = record.get("variants", [record])
    variant = min(1, len(variants)-1)
    selected = variants[variant]
    scene = (clip["scene"] if selected["path"] == record["path"] else
             torch.load(cache/selected["path"], map_location="cpu",
                        weights_only=False)["scene"])
    metadata = dict(clip_id=record["id"], scene_id=selected["id"],
                    variant=variant, variant_count=len(variants), augmented=variant > 0)
    return clip, scene, metadata


def _real_case(cache, urdf, device, batch, frames, surface_points, seed):
    cache = Path(cache)
    manifest = json.loads((cache/"manifest.json").read_text())
    records = [record for record in manifest["records"]
               if record["split"] == "train" and record["frames"] >= frames]
    if len(records) < batch:
        raise ValueError(f"Need {batch} train clips with >= {frames} frames; found {len(records)}")

    skeleton = Skeleton(urdf).to(device)
    surface = RobotSurface(skeleton, count=surface_points).to(device)
    generator = torch.Generator().manual_seed(seed)
    clips, scenes, points = [], [], []
    for record in records[:batch]:
        clip, scene, metadata = _load_real_query(record, cache)
        available = len(clip["position"])-frames+1
        start = int(torch.randint(available, (1,), generator=generator))
        position = clip["position"][start:start+frames].to(device)
        rotation = clip["rotation"][start:start+frames].to(device)
        with torch.no_grad():
            points.append(surface(position, rotation))
        scenes.append(scene)
        clips.append(dict(metadata, start=start, frames=frames))

    points = torch.stack(points)
    scene_ids = torch.arange(batch, device=device)
    geometry = SceneGeometry(scenes).to(device)
    return dict(
        name="real_prepared_train",
        source="cached actual FK and matching prepared convex scene",
        scenes=scenes,
        clips=clips,
        points=points.detach(),
        scene_ids=scene_ids,
        device_geometry=geometry,
        shape=dict(batch=batch, frames=frames, surface_points=points.shape[2],
                   total_queries=points.shape[0]*points.shape[1]*points.shape[2],
                   max_pieces=max(len(scene["planes"]) for scene in scenes),
                   max_faces_per_piece=max(
                       (len(piece) for scene in scenes for piece in scene["planes"]),
                       default=0),
                   padded_max_pieces=geometry.piece_valid.shape[1],
                   padded_max_faces_per_piece=geometry.planes.shape[2],
                   plane_slots=geometry.planes.shape[0]*geometry.planes.shape[1]*geometry.planes.shape[2]),
    )


def _controlled_case(device, batch, frames, surface_points, pieces, planes_per_piece):
    if pieces % 2:
        raise ValueError("controlled pieces must be even to pair boxes and sphere proxies")
    if planes_per_piece < 12:
        raise ValueError("Sphere proxies require at least 12 tangent planes")
    box_normals = torch.cat((torch.eye(3), -torch.eye(3)))
    index = torch.arange(planes_per_piece, dtype=torch.float32)
    height = 1-2*(index+.5)/planes_per_piece
    angle = index*(math.pi*(3-math.sqrt(5)))
    radius = (1-height.square()).sqrt()
    sphere_normals = torch.stack((radius*angle.cos(), height, radius*angle.sin()), -1)

    scenes = []
    for scene_index in range(batch):
        plane_pieces = []
        for piece_index in range(pieces):
            angle = (piece_index % 8)*math.pi/8
            rotation = torch.tensor([
                [math.cos(angle), 0., -math.sin(angle)],
                [0., 1., 0.],
                [math.sin(angle), 0., math.cos(angle)],
            ])
            base_normals = box_normals if piece_index < pieces//2 else sphere_normals
            normals = base_normals @ rotation.T
            column, row = piece_index % 8, piece_index//8
            center = torch.tensor([
                (column-3.5)*.42,
                (row-1.5)*.35,
                (scene_index-0.5)*.3,
            ])
            radius = .22 if piece_index < pieces//2 else .12
            # Interior: n.(x-center) <= radius. Every center must be inside.
            offset = -radius - (normals*center).sum(-1, keepdim=True)
            plane_pieces.append(torch.cat((normals, offset), -1))
        scenes.append(dict(planes=plane_pieces, floor=-.6, excluded=0))

    geometry = SceneGeometry(scenes).to(device)
    generator = torch.Generator(device=device).manual_seed(20261020)
    points = torch.rand(
        batch, frames, surface_points, 3, generator=generator, device=device)*2.4-1.2
    scene_ids = torch.arange(batch, device=device)
    return dict(
        name="controlled_convex",
        source=(f"{batch} synthetic scenes, each with {pieces//2} six-plane boxes "
                f"and {pieces//2} {planes_per_piece}-plane circumscribed sphere proxies"),
        scenes=scenes,
        points=points,
        scene_ids=scene_ids,
        device_geometry=geometry,
        shape=dict(batch=batch, frames=frames, surface_points=surface_points,
                   total_queries=batch*frames*surface_points,
                   pieces_per_scene=pieces, planes_per_piece=planes_per_piece,
                   planes_per_scene=pieces//2*(6+planes_per_piece),
                   plane_slots=batch*pieces*planes_per_piece,
                   box_sized_proxy_count=batch*pieces//2,
                   sphere_sized_proxy_count=batch*pieces//2),
    )


def _gradient_and_error(case, atol, rtol):
    legacy_points = case["points"].detach().clone().requires_grad_(True)
    fused_points = case["points"].detach().clone().requires_grad_(True)
    inputs_identical = torch.equal(legacy_points, fused_points)
    legacy_value = _legacy_distance(
        case["device_geometry"], legacy_points, case["scene_ids"])
    legacy_gradient = torch.autograd.grad(legacy_value.sum(), legacy_points)[0]
    fused_value = case["device_geometry"].distance(fused_points, case["scene_ids"])
    fused_gradient = torch.autograd.grad(fused_value.sum(), fused_points)[0]
    value_difference = (fused_value.detach()-legacy_value.detach()).abs()
    gradient_difference = (fused_gradient-legacy_gradient).abs()
    return dict(
        inputs_identical=inputs_identical,
        forward_exact=torch.equal(fused_value.detach(), legacy_value.detach()),
        forward_allclose=bool(torch.allclose(
            fused_value.detach(), legacy_value.detach(), atol=atol, rtol=rtol)),
        max_forward_abs_error=float(value_difference.max()),
        gradient_exact=torch.equal(fused_gradient, legacy_gradient),
        gradient_max_abs_error=float(gradient_difference.max()),
        gradient_allclose=bool(torch.allclose(
            fused_gradient, legacy_gradient, atol=atol, rtol=rtol)),
        atol=atol,
        rtol=rtol,
    )


def _warm(function, points, scene_ids, warmup):
    for _ in range(warmup):
        inputs = points.clone().requires_grad_(True)
        function(inputs, scene_ids).sum().backward()
        del inputs


def _saved_tensor_mib(function, points, scene_ids):
    saved = {}
    def pack(tensor):
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), tensor.storage_offset(), tensor.numel(), tensor.element_size())
        saved.setdefault(key, tensor.numel()*tensor.element_size())
        return tensor
    inputs = points.clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        function(inputs, scene_ids).sum().backward()
    return sum(saved.values())/MIB, len(saved)


def _measure_cuda(function, points, scene_ids, iterations):
    saved_mib, saved_items = _saved_tensor_mib(function, points, scene_ids)
    forward_times, backward_times = [], []
    peak_forward_allocated, peak_total_allocated, peak_total_reserved = [], [], []
    peak_incremental = []
    for _ in range(iterations):
        inputs = points.clone().requires_grad_(True)
        torch.cuda.synchronize()
        initial_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record()
        distance = function(inputs, scene_ids)
        finished.record()
        finished.synchronize()
        forward_times.append(started.elapsed_time(finished))
        peak_forward_allocated.append(torch.cuda.max_memory_allocated())

        upstream = torch.ones_like(distance)
        started.record()
        distance.backward(upstream)
        finished.record()
        finished.synchronize()
        backward_times.append(started.elapsed_time(finished))
        peak_total_allocated.append(torch.cuda.max_memory_allocated())
        peak_incremental.append(torch.cuda.max_memory_allocated()-initial_allocated)
        peak_total_reserved.append(torch.cuda.max_memory_reserved())
        del distance, inputs, upstream

    return dict(
        forward_ms=statistics.mean(forward_times),
        forward_ms_median=statistics.median(forward_times),
        backward_ms=statistics.mean(backward_times),
        backward_ms_median=statistics.median(backward_times),
        peak_forward_allocated_mib=max(peak_forward_allocated)/MIB,
        peak_total_allocated_mib=max(peak_total_allocated)/MIB,
        peak_total_reserved_mib=max(peak_total_reserved)/MIB,
        peak_incremental_allocated_mib=max(peak_incremental)/MIB,
        saved_tensor_mib=saved_mib,
        saved_tensor_items=saved_items,
    )


def _benchmark_case(case, warmup, iterations, atol, rtol):
    fused = lambda points, ids: case["device_geometry"].distance(points, ids)
    legacy = lambda points, ids: _legacy_distance(case["device_geometry"], points, ids)
    errors = _gradient_and_error(case, atol, rtol)

    _warm(legacy, case["points"], case["scene_ids"], warmup)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    legacy_measure = _measure_cuda(
        legacy, case["points"], case["scene_ids"], iterations)
    del legacy
    torch.cuda.empty_cache()

    _warm(fused, case["points"], case["scene_ids"], warmup)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fused_measure = _measure_cuda(
        fused, case["points"], case["scene_ids"], iterations)
    reduction = 1-fused_measure["saved_tensor_mib"]/legacy_measure["saved_tensor_mib"]
    return dict(
        name=case["name"],
        source=case["source"],
        shape=case["shape"],
        clips=case.get("clips"),
        errors=errors,
        legacy=legacy_measure,
        fused=fused_measure,
        speedup=dict(
            forward=legacy_measure["forward_ms"]/fused_measure["forward_ms"],
            backward=legacy_measure["backward_ms"]/fused_measure["backward_ms"],
        ),
        saved_tensor_reduction_fraction=reduction,
        oom_observed=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", help="optional actual prepared-cache directory")
    parser.add_argument("--urdf", help="URDF for --cache; defaults to manifest URDF")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--frames", type=int, default=52)
    parser.add_argument("--surface-points", type=int, default=32)
    parser.add_argument("--controlled-pieces", type=int, default=76)
    parser.add_argument("--controlled-planes-per-piece", type=int, default=321)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20261020)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("benchmark_geometry requires an available CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    if args.warmup < 0 or args.iterations < 1:
        raise ValueError("warmup must be nonnegative and iterations must be positive")
    if args.urdf is not None and args.cache is None:
        raise ValueError("--urdf requires --cache")

    torch.manual_seed(args.seed)
    real_result = None
    if args.cache is not None:
        urdf = args.urdf
        if urdf is None:
            manifest = json.loads((Path(args.cache)/"manifest.json").read_text())
            urdf = manifest.get("urdf")
            if not urdf:
                raise ValueError("cache manifest has no urdf; pass --urdf")
        real = _real_case(args.cache, urdf, device, args.batch, args.frames,
                          args.surface_points, args.seed)
        real_result = _benchmark_case(
            real, args.warmup, args.iterations, args.atol, args.rtol)
        del real
        torch.cuda.empty_cache()

    controlled = _controlled_case(device, args.batch, args.frames, 28*args.surface_points,
                                  args.controlled_pieces, args.controlled_planes_per_piece)
    controlled_result = _benchmark_case(
        controlled, args.warmup, args.iterations, args.atol, args.rtol)
    report = dict(
        schema="md_pmg.geometry_probe.v3",
        device=torch.cuda.get_device_name(device),
        device_index=device.index if device.index is not None else torch.cuda.current_device(),
        torch_version=torch.__version__,
        real=real_result,
        controlled=controlled_result,
        timing=dict(
            scope="distance.forward and distance.backward only; excludes data load, FK, "
                  "surface sampling, optimizer, and loss",
            cuda_warmup=args.warmup,
            iterations=args.iterations,
            implementations="dense Torch CUDA legacy versus fused Warp CUDA",
            forward_backward_timing="CUDA events for both implementations",
            error_tolerance=dict(atol=args.atol, rtol=args.rtol),
        ),
        semantics=dict(forward="legacy CUDA reference within configured tolerance",
                       away_from_ties="equivalent gradient",
                       face_ties="one selected max subgradient",
                       piece_ties="one selected tied-piece gradient",
                       floor_ties="minimum retains averaged gradient"),
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
