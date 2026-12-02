"""Reusable batched ERP scans for cached world geometry and link poses.

Terrain triangles are resident world-frame geometry, while each robot visual
keeps its own local BVH and is transformed by the supplied cached link pose.
The returned depth is deterministic optical Z in metres; no augmentation,
exporter, FK, mesh loading, or per-frame BVH construction occurs here.
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

from md_mogen.erp_cache import (RF_BASELINE, _matrix_quaternion,
                                camera_pattern, sensor_module)


@wp.kernel(enable_backward=False)
def _ranges(
    origins: wp.array(dtype=wp.vec3),
    directions: wp.array2d(dtype=wp.vec3),
    terrain: wp.uint64,
    robot_meshes: wp.array(dtype=wp.uint64),
    poses: wp.array2d(dtype=wp.transform),
    floor_z: wp.array(dtype=float),
    output: wp.array2d(dtype=float),
):
    batch, ray = wp.tid()
    origin = origins[batch]
    direction = directions[batch, ray]
    best = wp.inf
    if direction[2] < -1e-10:
        distance = (floor_z[batch] - origin[2]) / direction[2]
        if distance > .03 and distance < 16.:
            best = distance
    if terrain != wp.uint64(0):
        hit = wp.mesh_query_ray(terrain, origin, direction, 16.)
        # A surface inside the near plane blocks this pixel; it must not turn
        # into a false floor observation behind the surface.
        if hit.result:
            if hit.t <= .03:
                best = 0.
            elif hit.t < 16.:
                best = wp.min(best, hit.t)
    for slot in range(robot_meshes.shape[0]):
        inverse = wp.transform_inverse(poses[batch, slot])
        hit = wp.mesh_query_ray(
            robot_meshes[slot],
            wp.transform_point(inverse, origin),
            wp.transform_vector(inverse, direction),
            16.,
        )
        if hit.result and hit.t > .03 and hit.t < 16.:
            best = wp.min(best, hit.t)
    output[batch, ray] = best


class ERPScanner:
    """Static-world and cached-link-pose ERP renderer.

    ``visuals`` contains ``(link_index, trimesh)`` pairs. ``set_scene`` accepts
    world-frame ``[N,3,3]`` triangles; an empty array selects floor-only mode.
    """
    def __init__(self, visuals, device="cpu", sensor_dir=None):
        self.device = torch.device(device)
        self.wp_device = str(self.device)
        wp.init()
        self.directions, self._fixed = camera_pattern(sensor_dir, device=self.device)
        self._factors = sensor_module("erp_geometry", sensor_dir).optical_z_factors(
            self.directions)
        self.noise = sensor_module("erp_noise", sensor_dir)
        self.rf = self.directions.new_tensor(RF_BASELINE)
        self.link_indices = torch.tensor(
            [int(link) for link, _ in visuals], dtype=torch.long, device=self.device)
        self.max_link_index = max((int(link) for link, _ in visuals), default=-1)
        self._meshes, self._mesh_buffers = [], []
        for (_, mesh), link in zip(visuals, self.link_indices.tolist()):
            vertices = np.asarray(mesh.vertices, dtype=np.float32)
            faces = np.asarray(mesh.faces, dtype=np.int32)
            if (link < 0 or vertices.ndim != 2 or vertices.shape[1:] != (3,)
                    or faces.ndim != 2 or faces.shape[1:] != (3,)
                    or not len(faces)):
                raise ValueError("Robot visuals require a nonnegative link and triangle mesh")
            points = wp.array(vertices, dtype=wp.vec3, device=self.wp_device)
            indices = wp.array(faces.ravel(), dtype=wp.int32, device=self.wp_device)
            self._meshes.append(wp.Mesh(points=points, indices=indices))
            self._mesh_buffers.append((points, indices))
        ids = torch.tensor([mesh.id for mesh in self._meshes],
                           dtype=torch.int64, device=self.device)
        self._mesh_ids = ids
        self._terrain, self._terrain_id, self._terrain_buffers = None, 0, ()

    def set_scene(self, triangles):
        """Replace the single static world BVH, rebuilding it only here."""
        if hasattr(triangles, "triangles"):
            triangles = triangles.triangles
        value = torch.as_tensor(triangles, dtype=torch.float32, device=self.device)
        if value.numel() == 0:
            self._terrain, self._terrain_id, self._terrain_buffers = None, 0, ()
            return
        if value.ndim != 3 or value.shape[1:] != (3, 3):
            raise ValueError("Scene triangles must have shape [N,3,3]")
        stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                  if self.device.type == "cuda" else None)
        context = wp.ScopedStream(stream) if stream is not None else nullcontext()
        with context:
            points = wp.from_torch(value.reshape(-1, 3).contiguous(), dtype=wp.vec3)
            indices_tensor = torch.arange(3 * len(value), dtype=torch.int32, device=self.device)
            indices = wp.from_torch(indices_tensor, dtype=wp.int32)
            self._terrain = wp.Mesh(points=points, indices=indices)
        self._terrain_id = self._terrain.id
        self._terrain_buffers = value, indices_tensor, points, indices

    def _inputs(self, camera_position, camera_rotation, link_position, link_rotation):
        position = torch.as_tensor(camera_position, dtype=torch.float32,
                                   device=self.device)
        rotation = torch.as_tensor(camera_rotation, dtype=torch.float32,
                                   device=self.device)
        positions = torch.as_tensor(link_position, dtype=torch.float32,
                                    device=self.device)
        rotations = torch.as_tensor(link_rotation, dtype=torch.float32,
                                    device=self.device)
        if position.ndim != 2 or position.shape[1:] != (3,) or not len(position):
            raise ValueError("camera_position must have shape [B,3], B > 0")
        batch = len(position)
        if rotation.shape != (batch, 3, 3):
            raise ValueError("camera_rotation must have shape [B,3,3]")
        if positions.ndim != 3 or rotations.ndim != 4 or positions.shape[0] != batch:
            raise ValueError("link poses must have leading batch dimension B")
        if positions.shape[1:] != (rotations.shape[1], 3) or rotations.shape[2:] != (3, 3):
            raise ValueError("link poses require [B,J,3] and [B,J,3,3]")
        if self.max_link_index >= rotations.shape[1]:
            raise ValueError("Visual link index is outside cached link poses")
        return (position.contiguous(), rotation.contiguous(), positions.contiguous(),
                rotations.contiguous())

    def _cast(self, origins, directions, poses, floor_z):
        output = torch.empty(directions.shape[:2], dtype=torch.float32,
                             device=self.device)
        stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                  if self.device.type == "cuda" else None)
        context = wp.ScopedStream(stream) if stream is not None else nullcontext()
        with context:
            wp.launch(
                _ranges,
                dim=output.shape,
                inputs=[
                    wp.from_torch(origins, dtype=wp.vec3),
                    wp.from_torch(directions.contiguous(), dtype=wp.vec3),
                    wp.uint64(self._terrain_id),
                    wp.from_torch(self._mesh_ids, dtype=wp.uint64),
                    wp.from_torch(poses.contiguous(), dtype=wp.transform),
                    wp.from_torch(floor_z, dtype=wp.float32),
                    wp.from_torch(output),
                ],
                device=self.wp_device,
            )
        return output

    @torch.no_grad()
    def scan(self, camera_position, camera_rotation, link_position,
             link_rotation, floor_z):
        with torch.autocast(self.device.type, enabled=False):
            position, rotation, positions, rotations = self._inputs(
                camera_position, camera_rotation, link_position, link_rotation)
            batch = len(position)
            floor = torch.as_tensor(floor_z, dtype=torch.float32, device=self.device)
            if floor.numel() == 1:
                floor = floor.reshape(1).expand(batch)
            elif floor.shape != (batch,):
                raise ValueError("floor_z must be scalar or have shape [B]")
            floor = floor.contiguous()
            selected_position = positions.index_select(1, self.link_indices)
            selected_rotation = rotations.index_select(1, self.link_indices)
            quaternion = _matrix_quaternion(selected_rotation)
            poses = torch.cat(
                (selected_position, quaternion[..., 1:], quaternion[..., :1]), -1)

            local = self.directions.reshape(-1, 3)
            directions = torch.einsum("bij,rj->bri", rotation, local)
            ranges = self._cast(position, directions, poses, floor)
            raw_z = ranges.reshape(batch, 40, 40) * self._factors
            projection = self.noise.project_right_erp(
                raw_z, self.directions, torch.isfinite(raw_z))

            right_origin = position + torch.einsum("bij,j->bi", rotation, self.rf)
            right_local = F.normalize(
                projection["right_vectors"].flatten(1, 2), dim=-1)
            right_directions = torch.einsum("bij,brj->bri", rotation, right_local)
            right_ranges = self._cast(right_origin, right_directions, poses, floor)
            projection = self.noise.complete_right_visibility(
                projection, right_ranges.reshape_as(raw_z))
            valid = projection["left_valid"] & self._fixed
            return dict(
                depth=torch.where(valid, raw_z.clamp(0, 8), 8.),
                valid=valid,
                occluded=self.noise.dynamic_occlusion_noise_mask(
                    projection, self._fixed),
                camera_position=position,
                camera_rotation=rotation,
            )
