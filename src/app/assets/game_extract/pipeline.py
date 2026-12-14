"""Shared package helpers for rig/animation extraction.

Game-specific build pipelines live in their game's modules (``gi_pipeline``,
``zzz_pipeline``); this module keeps only the pieces they share.
"""

import hashlib
import json
from pathlib import Path
import re
import shutil

from app.assets.animations import read_clip
from .native import float_noise_bound


# Libraries written before keyed-only clip storage reach ~2.2 GiB and must stay re-extractable.
MAX_LIBRARY_BYTES = 4 * 1024 ** 3


def document(file, limit=64 * 1024 * 1024):
    file = Path(file)
    if file.stat().st_size > limit:
        raise ValueError("Game metadata exceeds its size limit.")
    return json.loads(file.read_text(encoding="utf-8-sig"))


def write_document(file, value, limit):
    data = (json.dumps(value, indent=2) + "\n").encode("utf-8")
    if len(data) > limit:
        raise ValueError("Generated rig/animation metadata exceeds the viewer's size limit.")
    Path(file).write_bytes(data)


def package_name(value):
    if not isinstance(value, str):
        return ""
    value = value.split("'", 1)[-1].rstrip("'").split(".", 1)[0]
    if value.startswith("/Game/"):
        value = "Client/Content/" + value[6:]
    return value if value.startswith("Client/Content/") and re.fullmatch(r"[A-Za-z0-9_/-]{1,1024}", value) else ""


def clip_id(name, package, used):
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:48].strip("_") or "clip"
    result = stem
    occupied = {key.casefold() for key in used}
    if result.casefold() in occupied:
        result = stem + "_" + hashlib.sha256(package.encode()).hexdigest()[:12]
    if result.casefold() in occupied:
        raise ValueError("Game clip identities are ambiguous.")
    used.add(result)
    return result


def preserve_library(asset, output, rig, previous=None, *, validated_morphs=None):
    original = asset / "Animation"
    if original.exists():
        if original.is_symlink() or not original.is_dir():
            raise ValueError("The existing Animation path must be an ordinary directory.")
        files = list(original.rglob("*"))
        if (len(files) > 4096 or any(file.is_symlink() for file in files)
                or sum(file.stat().st_size for file in files if file.is_file()) > MAX_LIBRARY_BYTES):
            raise ValueError("The existing Animation directory contains linked or oversized resources.")
        # Preserve original exports and other user files as well as catalog clips.
        shutil.copytree(original, output, dirs_exist_ok=True)
    catalog = original / "manifest.json"
    if not catalog.is_file():
        return {}
    manifest = document(catalog)
    # The same skeleton can gain semantics (and so a new fingerprint); its clips stay valid.
    old_id = manifest.get("skeleton_id")
    same_skeleton = (previous is not None and old_id == previous["id"]
                     and previous["bones"] == rig["bones"])
    if (manifest.get("format") != "mod-viewer-animations" or manifest.get("version") != 1
            or (old_id != rig["id"] and not same_skeleton)):
        return {}
    check = rig if old_id == rig["id"] else {**rig, "id": old_id}
    entries = manifest.get("clips", [])
    if not isinstance(entries, list) or len(entries) > 1024:
        raise ValueError("Existing animation catalog is invalid.")
    result = {}
    total = 0
    for entry in entries:
        key = entry.get("id")
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key) or key in result:
            raise ValueError("Existing animation IDs are invalid.")
        metadata, _data = read_clip(str(catalog.parent), entry, check, validated_morphs=validated_morphs)
        total += (catalog.parent / metadata["data_file"]).stat().st_size
        if total > MAX_LIBRARY_BYTES:
            raise ValueError("Animation library exceeds its size limit.")
        if check is not rig:
            write_document(output / entry["file"], {**metadata, "skeleton_id": rig["id"]}, 1024 * 1024)
        result[key] = entry
    return result


def reusable_clip_key(entries, existing, package, name, hashes):
    preferred = clip_id(name, package, set())
    references = {}
    for key, entry in entries.items():
        for file in (entry["file"], existing[key]["data_file"]):
            references.setdefault(file.replace("\\", "/").casefold(), []).append(key)
    for key, metadata in existing.items():
        owned = metadata.get("source") == package
        legacy_match = (key == preferred and not metadata.get("source")
                        and entries[key]["name"] == name and metadata["sha256"] in hashes)
        if not owned and not legacy_match:
            continue
        if (entries[key]["file"] == key + ".json" and metadata["data_file"] == key + ".bin"
                and references.get((key + ".json").casefold()) == [key]
                and references.get((key + ".bin").casefold()) == [key]):
            return key
    return None


def manifest_props(props):
    """Manifest prop entries: everything but the report-only ``source``, ``section``, ``placed``,
    ``texture_error`` and ``unverified_settings``."""
    return [{key: value for key, value in prop.items()
             if key not in ("source", "section", "placed", "texture_error", "unverified_settings")} for prop in props]


def report_props(props):
    """Extraction report summaries of the written props."""
    return [dict(id=prop["id"], name=prop["name"], source=prop["source"], textures=sorted(prop.get("textures", {})),
                 **({"texture_error": prop["texture_error"]} if "texture_error" in prop else {}),
                 **({"unverified_settings": prop["unverified_settings"]} if "unverified_settings" in prop else {}))
            for prop in props]


def rest_worlds(bones, *, affine=False):
    """Compose validated reference transforms, rejecting malformed or cyclic hierarchies."""
    import numpy as np

    local, parents = [], []
    for bone in bones:
        parent = bone["parent"]
        if type(parent) is not int or not -1 <= parent < len(bones):
            raise ValueError("Invalid companion skeleton parent.")
        translation, rotation, scale = [np.asarray(bone[key], dtype=float) for key in ("translation", "rotation", "scale")]
        if (translation.shape != (3,) or rotation.shape != (4,) or scale.shape != (3,)
                or any(not np.isfinite(value).all() or (np.abs(value) > 1e6).any() for value in (translation, rotation, scale))):
            raise ValueError("Invalid companion reference transform.")
        length = np.linalg.norm(rotation)
        if (abs(length - 1) > .001 or np.min(np.abs(scale)) < 1e-6
                or (not affine and np.any(np.abs(scale - scale[0]) > .002 * abs(scale[0])))):
            raise ValueError("Invalid companion reference rotation or scale.")
        x, y, z, w = rotation / length
        matrix = np.eye(4)
        matrix[:3, :3] = np.array([
            [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
            [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
            [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
        ]) * scale
        matrix[:3, 3] = translation
        local.append(matrix)
        parents.append(parent)
    worlds = [None] * len(bones)
    for index in range(len(bones)):
        chain, visiting = [], set()
        current = index
        while current >= 0 and worlds[current] is None:
            if current in visiting:
                raise ValueError("Cyclic companion skeleton.")
            visiting.add(current)
            chain.append(current)
            current = parents[current]
        for current in reversed(chain):
            parent = parents[current]
            worlds[current] = local[current] if parent < 0 else worlds[parent] @ local[current]
            if not np.isfinite(worlds[current]).all():
                raise ValueError("Invalid companion world reference transform.")
    return worlds


def sub_skeleton_map(primary, mesh, *, affine=False, worlds_for=None):
    """Prove named bones, the induced parent hierarchy and identical world reference transforms.

    ``worlds_for`` limits the reference-world comparison to those ``mesh`` bone ordinals;
    names and hierarchy are always proven for every bone.
    """
    import numpy as np

    index = {bone["name"]: number for number, bone in enumerate(primary["bones"])}
    names = {bone["name"] for bone in mesh["bones"]}
    if not names or len(index) != len(primary["bones"]) or len(names) != len(mesh["bones"]):
        return None
    try:
        primary_worlds, mesh_worlds = rest_worlds(primary["bones"], affine=affine), rest_worlds(mesh["bones"], affine=affine)
    except (ValueError, TypeError, KeyError):
        return None
    # Two meshes of one skeleton may store reference poses that differ by float rounding noise,
    # which grows with the skeleton's extent: translations tolerate that noise, the rotation/scale
    # block (unit-sized entries) a small fixed bound.
    translation_bound = float_noise_bound(max((float(np.abs(world[:3, 3]).max()) for world in mesh_worlds), default=0), floor=1e-4)
    result = []
    for ordinal, bone in enumerate(mesh["bones"]):
        target = index.get(bone["name"])
        if target is None:
            return None
        parent = mesh["bones"][bone["parent"]]["name"] if bone["parent"] >= 0 else None
        ancestor = primary["bones"][target]["parent"]
        while ancestor >= 0 and primary["bones"][ancestor]["name"] not in names:
            ancestor = primary["bones"][ancestor]["parent"]
        expected = primary["bones"][ancestor]["name"] if ancestor >= 0 else None
        if parent != expected:
            return None
        if worlds_for is None or ordinal in worlds_for:
            ours, theirs = primary_worlds[target], mesh_worlds[ordinal]
            if (np.abs(ours[:3, 3] - theirs[:3, 3]).max() > translation_bound
                    or not np.allclose(ours[:3, :3], theirs[:3, :3], rtol=1e-5, atol=5e-4)):
                return None
        result.append(target)
    return result
