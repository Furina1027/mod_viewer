"""Shared prop helpers: frame-major pose matrices and the content-addressed prop writer.

These are the game-neutral pieces the Genshin prop pipeline uses; each game's
prop discovery and capture live in its own modules.
"""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from app.assets.animations import MAX_PROP_TRACK_BYTES, MAX_PROPS, PROP_LAYOUT

# The prop library's own payload budget, separate from the per-track budget.
MAX_TOTAL_BYTES = 64 * 1024 * 1024


def poses(locals_, bones):
    """(frame, bone) component-space matrices of frame-major local transforms
    (xyz translation, xyzw quaternion, optionally xyz scale; otherwise each bone's rest
    scale) on ``bones``, whose parents precede them."""
    q = locals_[..., 3:7] / np.linalg.norm(locals_[..., 3:7], axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    local = np.zeros(q.shape[:-1] + (4, 4))
    local[..., 0, :3] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1)
    local[..., 1, :3] = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1)
    local[..., 2, :3] = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    local[..., :3, :3] *= (locals_[..., None, 7:10] if locals_.shape[-1] == 10
                           else np.asarray([bone["scale"] for bone in bones], dtype=float)[:, None, :])
    local[..., :3, 3] = locals_[..., :3]
    local[..., 3, 3] = 1
    world = np.zeros_like(local)
    for index, bone in enumerate(bones):
        if not bone["parent"] < index:
            raise ValueError("The prop skeleton lists a bone before its parent.")
        world[:, index] = local[:, index] if bone["parent"] < 0 else world[:, bone["parent"]] @ local[:, index]
    return world


class Writer:
    """Content-addressed prop files under ``library/Props`` within the prop budgets.

    ``entries`` are the manifest props (plus report-only ``source``/``texture_error``),
    ``materials`` pairs each entry with its section's material for texturing. A writer
    given ``existing`` props keeps them and their folder, counting them in its budgets.
    """

    def __init__(self, library, existing=()):
        self.library, self.folder = library, library / "Props"
        if not existing and self.folder.exists():
            shutil.rmtree(self.folder)
        self.entries, self.materials, self.skipped, self.tracks = list(existing), [], [], 0
        self.total = sum((library / entry["file"]).stat().st_size for entry in existing)

    def write(self, data, *, track=False):
        """Write one content-addressed file; returns its manifest path and digest."""
        if track:
            if self.tracks + len(data) > MAX_PROP_TRACK_BYTES:
                raise ValueError("The prop animation budget is exhausted.")
            self.tracks += len(data)
        digest = hashlib.sha256(data).hexdigest()
        self.folder.mkdir(exist_ok=True)
        file = f"Props/{digest[:32]}.bin"
        (self.library / file).write_bytes(data)
        return file, digest

    def add(self, package, parts, **extra):
        """Add each (material, (payload, vertices, indices)) section of one mesh as a prop."""
        name = package.rsplit("/", 1)[-1]
        for number, (material, (payload, vertices, indices)) in enumerate(parts):
            # A prop is its geometry plus how it moves; equal props are kept once.
            identity = hashlib.sha256(payload + json.dumps(extra, sort_keys=True).encode("utf-8")).hexdigest()
            if any(entry["id"] == f"prop-{identity[:12]}" for entry in self.entries):
                continue
            if len(self.entries) == MAX_PROPS or self.total + len(payload) > MAX_TOTAL_BYTES:
                self.skipped.append(dict(source=package, reason="The prop budget is exhausted."))
                return
            file, digest = self.write(payload)
            self.total += len(payload)
            label = name if len(parts) == 1 else f"{name} {number + 1}"
            entry = dict(id=f"prop-{identity[:12]}", name=label[:128], file=file, layout=PROP_LAYOUT,
                         sha256=digest, vertex_count=vertices, index_count=indices, **extra, source=package)
            self.entries.append(entry)
            self.materials.append((entry, material))
