"""Resident multi-scene body observation and generated-history ERP rescans.

Terrain BVHs are immutable after startup. A scan selects each sample's terrain
BVH and floor from resident tensor tables inside Warp, so mixed-scene batches do
not regroup samples or build geometry on the host. Support queries and rendering
are supervision-only and intentionally non-differentiable.
"""
from __future__ import annotations

from contextlib import nullcontext
import math

import torch
import torch.nn.functional as F
import warp as wp

from md_mogen.erp_cache import (_matrix_quaternion, robot_visuals, digest,
                                sensor_directory, SENSOR_FILES)

from .erp import prepare_erp
from .erp_camera import CameraMount
from .erp_scan import ERPScanner
from .features import quaternion_to_matrix


@wp.kernel(enable_backward=False)
def _multi_scene_ranges(
    origins: wp.array(dtype=wp.vec3),
    directions: wp.array2d(dtype=wp.vec3),
    scene_ids: wp.array(dtype=wp.int64),
    scene_meshes: wp.array(dtype=wp.uint64),
    scene_floors: wp.array(dtype=float),
    robot_meshes: wp.array(dtype=wp.uint64),
    poses: wp.array2d(dtype=wp.transform),
    output: wp.array2d(dtype=float),
):
    batch, ray = wp.tid()
    origin = origins[batch]
    direction = directions[batch, ray]
    scene = scene_ids[batch]
    margin = .03
    reach = 16.
    best = wp.inf
    if direction[2] < -1e-10:
        distance = (scene_floors[scene] - origin[2]) / direction[2]
        if distance > margin and distance < reach:
            best = distance
    terrain = scene_meshes[scene]
    if terrain != wp.uint64(0):
        hit = wp.mesh_query_ray(terrain, origin, direction, reach)
        if hit.result:
            # A surface inside the near plane blocks this pixel instead of
            # revealing the floor behind it.
            if hit.t <= margin:
                best = 0.
            elif hit.t < reach:
                best = wp.min(best, hit.t)
    for slot in range(robot_meshes.shape[0]):
        inverse = wp.transform_inverse(poses[batch, slot])
        hit = wp.mesh_query_ray(
            robot_meshes[slot],
            wp.transform_point(inverse, origin),
            wp.transform_vector(inverse, direction),
            reach,
        )
        if hit.result and hit.t > margin and hit.t < reach:
            best = wp.min(best, hit.t)
    output[batch, ray] = best


@wp.kernel(enable_backward=False)
def _vertical_support(
    points: wp.array2d(dtype=wp.vec3),
    scene_ids: wp.array(dtype=wp.int64),
    scene_meshes: wp.array(dtype=wp.uint64),
    scene_high: wp.array(dtype=float),
    scene_floors: wp.array(dtype=float),
    scene_offsets: wp.array(dtype=wp.int32),
    triangle_owners: wp.array(dtype=wp.int64),
    heights: wp.array2d(dtype=float),
    owners: wp.array2d(dtype=wp.int64),
):
    batch, point = wp.tid()
    scene = scene_ids[batch]
    floor = scene_floors[scene]
    top = scene_high[scene]
    origin = wp.vec3(points[batch, point][0], points[batch, point][1], top+1.)
    direction = wp.vec3(0., 0., -1.)
    height = floor
    owner = wp.int64(0)
    terrain = scene_meshes[scene]
    if terrain != wp.uint64(0):
        hit = wp.mesh_query_ray(terrain, origin, direction, top+2.-floor)
        if hit.result:
            surface = origin[2]-hit.t
            if surface > floor+1e-5:
                height = surface
                owner = triangle_owners[scene_offsets[scene]+wp.int32(hit.face)]
    heights[batch, point] = height
    owners[batch, point] = owner


def _slerp_shortest(left, right, fraction):
    """Batched shortest-arc SLERP with normalized-lerp near parallel fallback."""
    dot = (left*right).sum(-1, keepdim=True)
    while fraction.ndim < dot.ndim:
        fraction = fraction.unsqueeze(-1)
    right = torch.where(dot < 0, -right, right)
    dot = (left*right).sum(-1, keepdim=True).clamp(-1., 1.)
    angle = torch.acos(dot)
    sine = torch.sin(angle)
    first = torch.sin((1.-fraction)*angle)/sine.clamp_min(1e-6)
    second = torch.sin(fraction*angle)/sine.clamp_min(1e-6)
    spherical = F.normalize(first*left+second*right, dim=-1)
    linear = F.normalize(left+(right-left)*fraction, dim=-1)
    return torch.where((sine > 1e-6).expand_as(left), spherical, linear)


def _gather_time(value, first, second, fraction):
    index_shape = (value.shape[0], 1) + (1,)*(value.ndim-2)
    target_shape = (value.shape[0], 1) + value.shape[2:]
    first_index = first.reshape(index_shape).expand(target_shape)
    second_index = second.reshape(index_shape).expand(target_shape)
    left = torch.gather(value, 1, first_index)
    right = torch.gather(value, 1, second_index)
    weight = fraction.reshape(index_shape)
    return (left+(right-left)*weight).squeeze(1)


class BatchedERPScanner(ERPScanner):
    """ERP renderer selecting one resident terrain BVH per batch sample."""

    def __init__(self, visuals, scenes, device="cpu", sensor_dir=None):
        super().__init__(visuals, device=device, sensor_dir=sensor_dir)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
            self.wp_device = str(self.device)
        if not scenes:
            raise ValueError("BatchedERPScanner requires at least one scene")

        self._scene_buffers = []
        mesh_ids = []
        floors = []
        highest = []
        owner_parts = []
        offsets = [0]
        stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                  if self.device.type == "cuda" else None)
        context = wp.ScopedStream(stream) if stream is not None else nullcontext()
        with context:
            for index, scene in enumerate(scenes):
                try:
                    triangles = scene["triangles"]
                    triangle_owners = scene["triangle_owners"]
                    floor = float(scene["floor"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Scene {index} requires triangles, triangle_owners, and floor"
                    ) from error
                if hasattr(triangles, "triangles"):
                    triangles = triangles.triangles
                triangles = torch.as_tensor(
                    triangles, dtype=torch.float32, device=self.device)
                triangle_owners = torch.as_tensor(
                    triangle_owners, dtype=torch.long, device=self.device)
                if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
                    raise ValueError(
                        f"Scene {index} triangles must have shape [N,3,3]")
                if (triangle_owners.ndim != 1
                        or len(triangle_owners) != len(triangles)):
                    raise ValueError(
                        f"Scene {index} triangle_owners must have shape [N]")
                if not math.isfinite(floor):
                    raise ValueError(f"Scene {index} floor must be finite")

                owner_parts.append(triangle_owners.contiguous())
                offsets.append(offsets[-1]+len(triangles))
                floors.append(floor)
                if len(triangles):
                    point_values = triangles.reshape(-1, 3).contiguous()
                    points = wp.from_torch(point_values, dtype=wp.vec3)
                    indices = wp.from_torch(
                        torch.arange(
                            3*len(triangles), dtype=torch.int32,
                            device=self.device),
                        dtype=wp.int32,
                    )
                    mesh = wp.Mesh(points=points, indices=indices)
                    mesh_ids.append(mesh.id)
                    self._scene_buffers.append(
                        (triangles, point_values, points, indices, mesh))
                    scene_top = triangles[..., 2].amax()
                else:
                    mesh_ids.append(0)
                    self._scene_buffers.append((triangles,))
                    scene_top = triangles.new_tensor(floor)
                highest.append(torch.maximum(scene_top, triangles.new_tensor(floor)))

        self._scene_mesh_handles = wp.array(
            mesh_ids, dtype=wp.uint64, device=self.wp_device)
        self._scene_floors = torch.tensor(
            floors, dtype=torch.float32, device=self.device)
        self._scene_high = torch.stack(highest).contiguous()
        self._scene_offsets = torch.tensor(
            offsets, dtype=torch.int32, device=self.device)
        self._triangle_owners = (
            torch.cat(owner_parts).contiguous()
            if owner_parts else torch.empty(0, dtype=torch.long, device=self.device)
        )

    def _scene_input(self, scene_ids, batch):
        if (not isinstance(scene_ids, torch.Tensor)
                or scene_ids.device != self.device
                or scene_ids.dtype != torch.long
                or scene_ids.shape != (batch,)):
            raise ValueError(
                "scene_ids must be a resident int64 tensor with shape [B]")
        return scene_ids.contiguous()

    def _cast(self, origins, directions, poses, scene_ids):
        output = torch.empty(
            directions.shape[:2], dtype=torch.float32, device=self.device)
        stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                  if self.device.type == "cuda" else None)
        context = wp.ScopedStream(stream) if stream is not None else nullcontext()
        with context:
            wp.launch(
                _multi_scene_ranges,
                dim=output.shape,
                inputs=[
                    wp.from_torch(origins.contiguous(), dtype=wp.vec3),
                    wp.from_torch(directions.contiguous(), dtype=wp.vec3),
                    wp.from_torch(scene_ids, dtype=wp.int64),
                    self._scene_mesh_handles,
                    wp.from_torch(self._scene_floors, dtype=wp.float32),
                    wp.from_torch(self._mesh_ids, dtype=wp.uint64),
                    wp.from_torch(poses.contiguous(), dtype=wp.transform),
                    wp.from_torch(output),
                ],
                device=self.wp_device,
            )
        return output

    @torch.no_grad()
    def scan(self, camera_position, camera_rotation, link_position,
             link_rotation, scene_ids):
        with torch.autocast(self.device.type, enabled=False):
            position, rotation, positions, rotations = self._inputs(
                camera_position, camera_rotation, link_position, link_rotation)
            batch = len(position)
            scene_ids = self._scene_input(scene_ids, batch)
            selected_position = positions.index_select(1, self.link_indices)
            selected_rotation = rotations.index_select(1, self.link_indices)
            quaternion = _matrix_quaternion(selected_rotation)
            poses = torch.cat(
                (selected_position, quaternion[..., 1:], quaternion[..., :1]),
                -1)

            local = self.directions.reshape(-1, 3)
            directions = torch.einsum("bij,rj->bri", rotation, local)
            ranges = self._cast(position, directions, poses, scene_ids)
            raw_z = ranges.reshape(batch, 40, 40)*self._factors
            projection = self.noise.project_right_erp(
                raw_z, self.directions, torch.isfinite(raw_z))

            right_origin = position + torch.einsum(
                "bij,j->bi", rotation, self.rf)
            right_local = F.normalize(
                projection["right_vectors"].flatten(1, 2), dim=-1)
            right_directions = torch.einsum(
                "bij,brj->bri", rotation, right_local)
            right_ranges = self._cast(
                right_origin, right_directions, poses, scene_ids)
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

    @torch.no_grad()
    def support_query(self, points, scene_ids):
        """Highest triangle or floor at each world XY in one Warp launch."""
        if not isinstance(points, torch.Tensor) or points.device != self.device:
            raise ValueError("Support points must reside on the scanner device")
        if points.ndim < 2 or points.shape[-1] != 3:
            raise ValueError("Support points must have shape [B,...,3]")
        batch = points.shape[0]
        scene_ids = self._scene_input(scene_ids, batch)
        flat = points.float().reshape(batch, -1, 3).contiguous()
        heights = torch.empty(
            flat.shape[:2], dtype=torch.float32, device=self.device)
        owners = torch.empty(
            flat.shape[:2], dtype=torch.long, device=self.device)
        stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                  if self.device.type == "cuda" else None)
        context = wp.ScopedStream(stream) if stream is not None else nullcontext()
        with context:
            wp.launch(
                _vertical_support,
                dim=heights.shape,
                inputs=[
                    wp.from_torch(flat, dtype=wp.vec3),
                    wp.from_torch(scene_ids, dtype=wp.int64),
                    self._scene_mesh_handles,
                    wp.from_torch(self._scene_high, dtype=wp.float32),
                    wp.from_torch(self._scene_floors, dtype=wp.float32),
                    wp.from_torch(self._scene_offsets, dtype=wp.int32),
                    wp.from_torch(self._triangle_owners, dtype=wp.int64),
                    wp.from_torch(heights),
                    wp.from_torch(owners),
                ],
                device=self.wp_device,
            )
        return heights.reshape(points.shape[:-1]), owners.reshape(points.shape[:-1])


class BodyObservation:
    """World support and fresh ERP captures for a local generated history."""

    def __init__(self, scenes, skeleton, urdf, device="cuda", sensor_dir=None,
                 head_pitch_down_deg=29.):
        self.device = torch.device(device)
        self.skeleton = skeleton
        self.waist = skeleton.link_names.index("waist_pitch_link")
        visuals, _ = robot_visuals(urdf, skeleton.link_names)
        self.scanner = BatchedERPScanner(
            visuals, scenes, device=device, sensor_dir=sensor_dir)
        self.device = self.scanner.device
        self.skeleton = skeleton.to(device=self.device)
        self.mount = CameraMount(head_pitch_down_deg).to(
            device=self.device, dtype=torch.float32)
        self.sensor_identity = {name: digest(sensor_directory(sensor_dir)/(name+".py"))
                                for name in SENSOR_FILES}

    def validate_cache(self, contract, manifest_view):
        """Startup-only check using metadata already read with each sidecar."""
        if contract["view"] != self.mount.metadata() or manifest_view != self.mount.metadata():
            raise ValueError("Cached ERP camera mount differs from generated-history rescans")
        if contract["calibration_identity"] != self.sensor_identity:
            raise ValueError("Cached ERP calibration differs from active sensor code")

    @staticmethod
    def _state_inputs(state, batch):
        try:
            origin = state["origin"]
            yaw = state["yaw"]
            scene_ids = state["scene_id"]
        except (KeyError, TypeError) as error:
            raise ValueError("state requires origin, yaw, and scene_id") from error
        if (not isinstance(origin, torch.Tensor)
                or origin.shape != (batch, 3)
                or not isinstance(yaw, torch.Tensor)
                or yaw.shape != (batch, 3, 3)
                or not isinstance(scene_ids, torch.Tensor)
                or scene_ids.shape != (batch,)
                or scene_ids.dtype != torch.long):
            raise ValueError(
                "state requires origin[B,3], yaw[B,3,3], and int64 scene_id[B]")
        return origin.float(), yaw.float(), scene_ids

    @torch.no_grad()
    def support(self, prefix, state):
        """Query four heel/toe sites, returning local-window height and owner."""
        position = prefix["position"]
        if position.ndim != 4 or position.shape[-1] != 3 or position.shape[-2] < 4:
            raise ValueError("prefix position must have shape [B,T,>=4,3]")
        origin, yaw, scene_ids = self._state_inputs(state, position.shape[0])
        if position.device != self.device:
            raise ValueError("prefix position must reside on the observation device")
        local = position.float()[..., -4:, :]
        world = torch.matmul(local+origin[:, None, None, :], yaw[:, None])
        height, owner = self.scanner.support_query(world, scene_ids)
        return height-origin[:, None, None, 2], owner

    @torch.no_grad()
    def rescan(self, prefix, state, capture_time, cached_next, history,
               augment=True):
        """Fresh LF/RF scans at 50 Hz ticks from a 25 Hz local history.

        ``history`` counts unchanged seed frames, as an int or resident [B]
        tensor. Noisy prefixes pass zero so delayed captures are also rescanned.
        """
        try:
            q = prefix["q"]
            position = prefix["position"]
            rotation = prefix["rotation"]
        except (KeyError, TypeError) as error:
            raise ValueError("prefix requires q, position, and rotation") from error
        if (q.ndim != 3 or q.shape[0] != position.shape[0]
                or q.shape[1] != position.shape[1]
                or q.shape[2] != 27
                or position.ndim != 4 or position.shape[1] != q.shape[1]
                or position.shape[-1] != 3
                or rotation.shape[:2] != q.shape[:2]
                or rotation.shape[-2:] != (3, 3)):
            raise ValueError(
                "prefix requires q[B,T,27], position[B,T,N,3], "
                "and rotation[B,T,N,3,3]")
        batch, frames = q.shape[:2]
        if frames < 2:
            raise ValueError("rescan interpolation requires at least two frames")
        if (not isinstance(capture_time, torch.Tensor)
                or capture_time.device != self.device
                or capture_time.shape != (batch,)
                or not capture_time.is_floating_point()):
            raise ValueError("capture_time must be a resident float tensor [B]")
        if cached_next.shape != (batch, 2, 40, 40):
            raise ValueError("cached_next must have shape [B,2,40,40]")
        if (cached_next.device != self.device
                or cached_next.dtype != torch.float32):
            raise ValueError("cached_next must be resident float32")
        if isinstance(history, torch.Tensor):
            if history.device != self.device or history.shape != (batch,):
                raise ValueError("per-row unchanged history must have shape [B] on the observation device")
        elif history < 0 or history > frames:
            raise ValueError("history must lie inside the prefix")
        if q.device != self.device or position.device != self.device or rotation.device != self.device:
            raise ValueError("prefix tensors must reside on the observation device")

        origin, yaw, scene_ids = self._state_inputs(state, batch)
        if origin.device != self.device or yaw.device != self.device:
            raise ValueError("state tensors must reside on the observation device")
        time = capture_time.float()
        coordinate = time
        base = coordinate.floor().long()
        first = base.clamp(0, frames-2)
        second = first+1
        fraction = (coordinate-first.float()).clamp(0., 1.)

        joint = _gather_time(q.float(), first, second, fraction)
        root = _gather_time(position[..., 0, :].float(), first, second, fraction)
        # Convert only the two selected Root rotations, not the full history.
        root_rotation = rotation[..., 0, :, :].float()
        quaternion_first = _matrix_quaternion(torch.gather(
            root_rotation, 1, first[:, None, None, None].expand(-1, 1, 3, 3)))
        quaternion_second = _matrix_quaternion(torch.gather(
            root_rotation, 1, second[:, None, None, None].expand(-1, 1, 3, 3)))
        quaternion = _slerp_shortest(
            quaternion_first, quaternion_second, fraction[:, None])
        quaternion = quaternion[:, 0]

        # One FK call for the B capture poses, never one call per history frame.
        local_position, local_rotation = self.skeleton(
            joint,
            root,
            quaternion_to_matrix(quaternion),
        )
        world_position = torch.matmul(
            local_position+origin[:, None, :], yaw)
        world_rotation = yaw[:, None].transpose(-1, -2) @ local_rotation
        camera_position, camera_rotation = self.mount(
            world_position[:, self.waist],
            world_rotation[:, self.waist],
        )
        scan = self.scanner.scan(
            camera_position,
            camera_rotation,
            world_position,
            world_rotation,
            scene_ids,
        )
        fresh = prepare_erp(scan["depth"], scan["valid"], augment=augment)

        # Contract violations in generated captures must not expose a clamped
        # final-frame scan as real data. Seed captures use their cached source.
        last = float(frames-1)
        generated_in_range = (time >= 0.) & (time <= last)
        fresh = torch.where(
            generated_in_range[:, None, None, None],
            fresh,
            torch.zeros_like(fresh),
        )
        # A half-frame after the last real sample already interpolates towards
        # a generated state, so its observation must also be regenerated.
        seed = (time <= history-1) & (history > 0)
        return torch.where(seed[:, None, None, None], cached_next, fresh)
