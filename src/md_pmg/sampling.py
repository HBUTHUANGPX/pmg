"""Motion classes and deterministic quotas for configured balanced sampling."""

import numpy as np
import torch


MOTION_CLASSES = ("flat", "stair_up", "stair_down")
MOTION_CLASS_INDEX = {name: index for index, name in enumerate(MOTION_CLASSES)}


def normalize_motion_class(value):
    """Map manifest spellings to the three sampler classes."""
    if value in (None, ""):
        return None
    name = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "up": "stair_up",
        "stairs_up": "stair_up",
        "stair_ascending": "stair_up",
        "upstairs": "stair_up",
        "down": "stair_down",
        "stairs_down": "stair_down",
        "stair_descending": "stair_down",
        "downstairs": "stair_down",
    }
    name = aliases.get(name, name)
    if name not in MOTION_CLASS_INDEX:
        raise ValueError(
            f"Unknown motion_class {value!r}; expected one of {', '.join(MOTION_CLASSES)}"
        )
    return name


def classify_motion(position, support, fps=25, motion_class=None, source=""):
    """Classify one clip from support change and directional root kinematics."""
    declared = normalize_motion_class(motion_class)
    if declared is not None:
        return declared
    position = np.asarray(position, dtype=np.float64)
    support = np.asarray(support, dtype=np.float64)
    if (position.ndim < 2 or support.ndim < 2 or len(position) == 0
            or not np.isfinite(position).all() or not np.isfinite(support).all()):
        raise ValueError(f"Cannot classify nonfinite or empty motion: {source or '<unknown>'}")
    root = position if position.ndim == 2 else position[:, 0]
    level = np.median(support, axis=-1)
    root_change = np.diff(root[:, 2])
    support_change = np.diff(level)
    # Mixed up/down clips can return to their starting level, so use both net
    # displacement and accumulated signed surface travel.
    root_span = float(root[:, 2].max()-root[:, 2].min())
    support_span = float(level.max()-level.min())
    root_up = float(root_change.clip(min=0).sum())
    root_down = float(-root_change.clip(max=0).sum())
    support_up = float(support_change.clip(min=0).sum())
    support_down = float(-support_change.clip(max=0).sum())
    support_changed = max(support_span, support_up, support_down) >= .06
    root_changed = max(root_span, root_up, root_down) >= .06
    # Vertical root motion alone includes crouches and jumps. Stairs require
    # both a changing support surface and coherent root elevation change.
    if not (support_changed and root_changed):
        return "flat"
    up, down = max(root_up, support_up), max(root_down, support_down)
    return "stair_up" if up >= down else "stair_down"


def validate_weights(weights):
    """Return normalized class weights, rejecting implicit class removal."""
    if not isinstance(weights, dict):
        raise ValueError("terrain_weights must be a mapping with flat/stair_up/stair_down")
    unknown = set(weights)-set(MOTION_CLASSES)
    missing = set(MOTION_CLASSES)-set(weights)
    if unknown:
        raise ValueError(f"Unknown terrain weight classes: {sorted(unknown)}")
    if missing:
        raise ValueError(f"Missing terrain weight classes: {sorted(missing)}")
    values = np.asarray([weights[name] for name in MOTION_CLASSES], dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("terrain_weights must be finite, nonnegative and have positive mass")
    return values/values.sum()


def balanced_quotas(batch_size, weights):
    """Largest-remainder integer quotas whose sum is exactly batch_size."""
    if batch_size < 1:
        raise ValueError("Balanced batch size must be positive")
    raw = validate_weights(weights)*batch_size
    counts = np.floor(raw).astype(np.int64)
    remainder = raw-counts
    order = sorted(range(len(MOTION_CLASS_INDEX)),
                   key=lambda index: (-remainder[index], index))
    for index in order[:batch_size-int(counts.sum())]:
        counts[index] += 1
    return counts


def rank_class_counts(quotas, mass, generator):
    """Assign each class quota exactly across ranks with eligible clips."""
    quotas = torch.as_tensor(quotas, dtype=torch.long)
    mass = torch.as_tensor(mass, dtype=torch.float64)
    counts = torch.zeros((mass.shape[0], len(MOTION_CLASSES)), dtype=torch.long)
    for class_index, quota in enumerate(quotas.tolist()):
        if quota == 0:
            continue
        eligible = torch.nonzero(mass[:, class_index] > 0, as_tuple=False).flatten()
        if eligible.numel() == 0:
            raise ValueError(
                f"No eligible {MOTION_CLASSES[class_index]} clips for the requested "
                f"core length; refusing to change its quota"
            )
        selected = torch.multinomial(
            mass[eligible, class_index], quota, replacement=True, generator=generator
        )
        chosen = eligible.index_select(0, selected)
        counts[:, class_index] = torch.bincount(chosen, minlength=mass.shape[0])
    return counts
