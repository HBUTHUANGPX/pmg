"""Offline triangle support queries and differentiable GPU convex penetration.

Non-convex connected components are kept for support, excluded from signed
penetration and counted. Their convex hull must never fill genuine free space.
"""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
from torch import nn

from .features import quaternion_to_matrix


def load_scene(raw_path, floor_height=0., *, object_path=None):
    import trimesh
    raw_path = Path(raw_path)
    object_path = (Path(object_path) if object_path is not None
                   else raw_path.parent.parent / "object" / raw_path.name)
    triangles, triangle_owners, planes, excluded = [], [], [], 0
    if object_path.exists():
        with np.load(object_path, allow_pickle=False) as source:
            positions, quaternions = source["positions"], source["quats_wxyz"]
            if not (np.allclose(positions, positions[:1]) and np.allclose(quaternions, quaternions[:1])):
                raise ValueError("Dynamic support is outside this static-scene training contract")
            for i, relative in enumerate(source["mesh_paths"].astype(str)):
                mesh = trimesh.load(object_path.parent.parent / relative, force="mesh")
                r = quaternion_to_matrix(torch.from_numpy(quaternions[0, i]).float()).numpy()
                mesh.vertices = mesh.vertices * source["world_scales"][i]
                mesh.vertices = mesh.vertices @ r.T + positions[0, i]
                triangles.append(torch.tensor(np.asarray(mesh.triangles), dtype=torch.float32))
                triangle_owners.append(torch.full((len(mesh.faces),), i+1, dtype=torch.long))
                for component in mesh.split(only_watertight=False):
                    if not component.is_watertight or not component.is_convex:
                        excluded += 1
                        continue
                    normal = np.asarray(component.face_normals)
                    offset = -(normal * np.asarray(component.triangles)[:, 0]).sum(-1)
                    plane = np.unique(np.round(np.c_[normal, offset], decimals=6), axis=0)
                    planes.append(torch.tensor(plane, dtype=torch.float32))
    else:
        with np.load(raw_path, allow_pickle=False) as source:
            pairs = set(source["contact_intent_pairs"].astype(str).ravel()) if "contact_intent_pairs" in source else set()
            if any(s.startswith("object:") for s in pairs) or (
                    "object_ids" in source and source["object_ids"].size):
                raise FileNotFoundError(f"Missing referenced terrain: {object_path}")
            if "environment:floor" not in pairs:
                raise ValueError(f"No geometry/floor evidence: {raw_path}")
    return dict(triangles=torch.cat(triangles) if triangles else torch.empty(0, 3, 3),
                triangle_owners=torch.cat(triangle_owners) if triangle_owners else torch.empty(0, dtype=torch.long),
                planes=planes, floor=float(floor_height), excluded=excluded)


@torch.no_grad()
def support_query(points, scene, chunk=512):
    """Highest triangle/floor at X/Y; vertical sides have zero projected area."""
    flat = points.reshape(-1, 3)
    triangle = scene["triangles"].to(points)
    owners = scene["triangle_owners"].to(points.device)
    low, high = triangle.amin(1), triangle.amax(1)
    heights, identities = [], []
    for query in flat.split(chunk):
        best = query.new_full((query.shape[0],), scene["floor"])
        owner = torch.zeros(query.shape[0], device=query.device, dtype=torch.long)
        # Reject triangles outside this chunk's horizontal footprint before
        # allocating point-by-triangle tensors. Preserve original tie order.
        lower, upper = query.amin(0), query.amax(0)
        candidates = ((high[:, 0] >= lower[0]-1e-5) & (low[:, 0] <= upper[0]+1e-5)
                      & (high[:, 1] >= lower[1]-1e-5) & (low[:, 1] <= upper[1]+1e-5))
        selected = triangle[candidates]
        if selected.shape[0]:
            a, b, c = selected.unbind(1)
            e, f = b-a, c-a
            determinant = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]
            good = determinant.abs() > 1e-10
            denominator = torch.where(good, determinant, torch.ones_like(determinant))
            dx = query[:, None, 0]-a[None, :, 0]
            dy = query[:, None, 1]-a[None, :, 1]
            u = (dx*f[:, 1]-dy*f[:, 0])/denominator
            v = (e[:, 0]*dy-e[:, 1]*dx)/denominator
            inside = good & (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6)
            z = a[:, 2]+u*e[:, 2]+v*f[:, 2]
            z = z.masked_fill(~inside, -torch.inf)
            top, index = z.max(-1)
            owner = torch.where(top > best + 1e-5,
                                owners[candidates].index_select(0, index), owner)
            best = torch.maximum(best, top)
        heights.append(best)
        identities.append(owner)
    return torch.cat(heights).reshape(points.shape[:-1]), torch.cat(identities).reshape(points.shape[:-1])


class SceneGeometry(nn.Module):
    def __init__(self, scenes):
        super().__init__()
        count = max(1, max(len(s["planes"]) for s in scenes))
        faces = max(1, max((len(p) for s in scenes for p in s["planes"]), default=0))
        planes = torch.zeros(len(scenes), count, faces, 4)
        plane_valid = torch.zeros(len(scenes), count, faces, dtype=torch.bool)
        for i, scene in enumerate(scenes):
            for j, plane in enumerate(scene["planes"]):
                planes[i, j, :len(plane)] = plane
                plane_valid[i, j, :len(plane)] = True
        self.register_buffer("planes", planes)
        self.register_buffer("plane_valid", plane_valid)
        self.register_buffer("piece_valid", plane_valid.any(-1))
        self.register_buffer("floor", torch.tensor([s["floor"] for s in scenes]))
        self.excluded_components = sum(s["excluded"] for s in scenes)
        packed = [p for s in scenes for p in s["planes"]]
        self.register_buffer("packed_planes", torch.cat(packed) if packed else torch.empty(0, 4))
        self.register_buffer("piece_offsets", torch.tensor([0]+[len(p) for p in packed]).cumsum(0))
        self.register_buffer("scene_offsets", torch.tensor([0]+[len(s["planes"]) for s in scenes]).cumsum(0))

    def distance(self, points, scene_ids):
        """B,T,P,3 -> B,T,P; max planes is an interior-distance proxy.

        Dimension-reducing max/min keeps only selected indices rather than
        every face candidate through backward. At an exact face tie, max
        selects one valid subgradient instead of averaging as amax would. A
        piece-minimum tie selects one tied piece's gradient; because a minimum
        of convex functions is not generally convex, this is boundary behavior
        rather than a universal subgradient. The minimum against the floor
        remains an averaging operation at ties.
        """
        if points.is_cuda:
            from .geometry_kernels import distance_cuda
            return distance_cuda(points, scene_ids, self)
        plane = self.planes.index_select(0, scene_ids)
        valid = self.plane_valid.index_select(0, scene_ids)
        pieces = self.piece_valid.index_select(0, scene_ids)
        floor = self.floor.index_select(0, scene_ids)
        flat = points.flatten(1, -2)
        distances = []
        # Bound the largest intermediate to ~64 MiB, while avoiding hundreds
        # of tiny GPU launches for a normal 52-frame/896-surface-point window.
        chunk = max(1, min(32768, 16777216 //
                           (plane.shape[0]*plane.shape[1]*plane.shape[2])))
        for query in flat.split(chunk, 1):
            d = torch.einsum("bpc,bkfc->bpkf", query, plane[..., :3]) + plane[:, None, ..., 3]
            d = d.masked_fill(~valid[:, None], -torch.inf).max(-1).values
            d = d.masked_fill(~pieces[:, None], torch.inf).min(-1).values
            distances.append(torch.minimum(d, query[..., 2]-floor[:, None]))
        return torch.cat(distances, 1).reshape(points.shape[:-1])


class RobotSurface(nn.Module):
    def __init__(self, skeleton, count=32, seed=20261020):
        super().__init__()
        import trimesh
        rng = np.random.default_rng(seed)
        points, owners = [], []
        root = ET.parse(skeleton.urdf).getroot()
        for link in root.findall("link"):
            name = link.attrib["name"]
            if name not in skeleton.link_names[:28]:
                continue
            meshes = []
            for visual in link.findall("visual"):
                entry = visual.find("geometry/mesh")
                if entry is None:
                    raise ValueError(f"Unsupported RXP2 visual primitive: {name}")
                mesh = trimesh.load(Path(skeleton.urdf).parent / entry.attrib["filename"], force="mesh")
                if not len(mesh.faces):
                    raise ValueError(f"Empty visual mesh for {name}: resolve Git LFS asset "
                                     f"{Path(skeleton.urdf).parent / entry.attrib['filename']}")
                scale = np.array([float(s) for s in entry.get("scale", "1 1 1").split()])
                mesh.vertices *= scale
                origin = visual.find("origin")
                if origin is not None:
                    rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
                    transform = trimesh.transformations.euler_matrix(*rpy)
                    transform[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
                    mesh.apply_transform(transform)
                meshes.append(mesh)
            if not meshes:
                continue
            mesh = trimesh.util.concatenate(meshes)
            ids = rng.choice(len(mesh.faces), count, p=mesh.area_faces/mesh.area)
            triangles = np.asarray(mesh.triangles)[ids]
            uv = rng.random((count, 2))
            uv[uv.sum(1) > 1] = 1-uv[uv.sum(1) > 1]
            point = triangles[:, 0]+uv[:, :1]*(triangles[:, 1]-triangles[:, 0])+uv[:, 1:]*(triangles[:, 2]-triangles[:, 0])
            points.append(point)
            owners += [skeleton.link_names.index(name)] * count
        self.register_buffer("local", torch.tensor(np.concatenate(points), dtype=torch.float32))
        self.register_buffer("owner", torch.tensor(owners, dtype=torch.long))

    def forward(self, position, rotation):
        return position.index_select(-2, self.owner) + (
            rotation.index_select(-3, self.owner) @ self.local[..., None]).squeeze(-1)
