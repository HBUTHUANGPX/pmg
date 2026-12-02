"""Fused CUDA evaluation of the existing convex-plane distance objective.

Scene geometry is constant. The backward pass only needs the winning plane's
normal, so no point×piece×face tensors are retained. CPU uses the Torch reference.
"""
import torch
from torch.autograd.function import once_differentiable
import warp as wp

wp.init()


@wp.kernel(enable_backward=False)
def _distance(
    points: wp.array(dtype=wp.vec3),
    scene_ids: wp.array(dtype=wp.int64),
    planes: wp.array(dtype=wp.vec4),
    piece_offsets: wp.array(dtype=wp.int64),
    scene_offsets: wp.array(dtype=wp.int64),
    floors: wp.array(dtype=float),
    per_sample: int,
    output: wp.array(dtype=float),
    gradient: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    point = points[i]
    scene = int(scene_ids[i // per_sample])
    floor_distance = point[2]-floors[scene]
    best = float(wp.inf)
    normal = wp.vec3(0.)
    for piece in range(int(scene_offsets[scene]), int(scene_offsets[scene+1])):
        candidate = float(-wp.inf)
        candidate_normal = wp.vec3(0.)
        rejected = bool(False)
        for face in range(int(piece_offsets[piece]), int(piece_offsets[piece+1])):
            plane = planes[face]
            n = wp.vec3(plane[0], plane[1], plane[2])
            value = wp.dot(point, n)+plane[3]
            if value > candidate:
                candidate = value
                candidate_normal = n
            # Remaining faces can only increase this piece's maximum. Once
            # above the current minimum, this piece cannot win (strict > keeps ties).
            if candidate > wp.min(best, floor_distance):
                rejected = True
                break
        if not rejected and candidate < best:
            best = candidate
            normal = candidate_normal
    if best < floor_distance:
        output[i] = best
        gradient[i] = normal
    elif best == floor_distance:
        output[i] = best
        gradient[i] = .5*(normal+wp.vec3(0., 0., 1.))
    else:
        output[i] = floor_distance
        gradient[i] = wp.vec3(0., 0., 1.)


class _DistanceGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, value, normal):
        ctx.save_for_backward(normal)
        return value

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        normal, = ctx.saved_tensors
        return upstream[..., None]*normal, None, None


def distance_cuda(points, scene_ids, geometry):
    """FP32 first-order point gradients; no gradients for immutable scene planes."""
    local = points.float().contiguous()
    value = torch.empty(local.shape[:-1], device=local.device)
    normal = torch.empty_like(local)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(local.device))):
        wp.launch(_distance, dim=value.numel(), inputs=[
            wp.from_torch(local.detach().view(-1, 3), dtype=wp.vec3),
            wp.from_torch(scene_ids.contiguous()),
            wp.from_torch(geometry.packed_planes, dtype=wp.vec4),
            wp.from_torch(geometry.piece_offsets), wp.from_torch(geometry.scene_offsets),
            wp.from_torch(geometry.floor), value[0].numel(),
            wp.from_torch(value.view(-1)), wp.from_torch(normal.view(-1, 3), dtype=wp.vec3),
        ], device=str(local.device))
    return _DistanceGradient.apply(local, value, normal)
