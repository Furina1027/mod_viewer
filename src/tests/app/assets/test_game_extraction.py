from copy import deepcopy
import json
from pathlib import Path
import struct

import pytest

from app.assets import index
from app.assets.game_extract import native, pipeline, runtime
from app.assets.game_extract.native import read_mesh, humanoid_controls
from app.bridge.rig_extraction import install_package, sidecar_revision
from .test_loader import _fmt


CHARACTER = "Client/Content/Aki/Character/Role/BodyType01/Character01"
MESH = CHARACTER + "/Skin01/Model/Model01"
SKELETON = CHARACTER + "/Skin01/Model/Skeleton01"
BASE = CHARACTER + "/CommonAnim/Clip01"
MONTAGE = CHARACTER + "/CommonAnim/Montage01"
LAYER = CHARACTER + "/Skin01/RibbonAnim/Rib_Clip01"


def string(value):
    data = value.encode()
    return struct.pack("<i", len(data)) + data


def attributes(values):
    return struct.pack("<i", len(values)) + b"".join(string(key) + struct.pack("<i", len(data)) + data for key, data in values.items())


def psa(bones, rows, duration=1, *, scales=None):
    records = bytearray()
    for bone in bones:
        row = bytearray(120)
        row[:len(bone["name"])] = bone["name"].encode()
        struct.pack_into("<i4f3f", row, 72, bone["parent"], *bone["rotation"], *bone["translation"])
        records.extend(row)
    info = bytearray(168)
    frames = len(rows) // len(bones)
    struct.pack_into("<f", info, 152, frames / duration)
    struct.pack_into("<i", info, 164, frames)
    keys = bytearray()
    for ordinal, row in enumerate(rows):
        x, y, z, qx, qy, qz, qw = row
        keys.extend(struct.pack("<8f", x, -y, z, qx, -qy, qz, -qw if bones[ordinal % len(bones)]["parent"] < 0 else qw, 1))
    def chunk(name, size, count, data):
        return struct.pack("<20siii", name, 0, size, count) + data
    data = chunk(b"BONENAMES", 120, len(bones), records) + chunk(b"ANIMINFO", 168, 1, info) + chunk(b"ANIMKEYS", 32, len(rows), keys)
    if scales is not None:
        data += chunk(b"SCALEKEYS", 16, len(rows), b"".join(struct.pack("<4f", *scale, 0) for scale in scales))
    return data


def fixture(tmp_path, scale=(1, 1, 1)):
    root = tmp_path / "assets"
    asset = root / "Character01"
    geometry = asset / "11111111"
    geometry.mkdir(parents=True)
    bones = [dict(name="Root", parent=-1, translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=list(scale)),
             dict(name="Secondary01", parent=0, translation=[1, 2, 3], rotation=[0, 0, 0, 1], scale=[1, 1, 1])]
    positions = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    _fmt(geometry / "Component 0.fmt", 28, "R16_UINT", [
        ("POSITION", 0, "R32G32B32_FLOAT", 0), ("TEXCOORD", 0, "R32G32_FLOAT", 12),
        ("BLENDINDICES", 0, "R8G8B8A8_UINT", 20), ("BLENDWEIGHTS", 0, "R8G8B8A8_UNORM", 24)])
    (geometry / "Component 0.vb").write_bytes(b"".join(struct.pack("<3f2f8B", *p, 0, 0, 0, 1, 0, 0, 128, 127, 0, 0) for p in positions))
    (geometry / "Component 0.ib").write_bytes(struct.pack("<3H", 0, 1, 2))
    (geometry / "Metadata.json").write_text(json.dumps(dict(vb0_hash="11111111", components=[dict(index_offset=0, index_count=3, vertex_count=3)])))
    record = index.build_index("WWMI", str(root))["assets"][0]
    bone_bytes = struct.pack("<i", 2) + b"".join(string(b["name"]) + struct.pack("<i3f4f3f", b["parent"], *b["translation"], *b["rotation"], *b["scale"]) for b in bones)
    level = attributes(dict(
        VERTICES=struct.pack("<i9f", 3, *(v for p in positions for v in p)),
        INDICES=struct.pack("<i3i", 3, 0, 1, 2),
        TEXCOORDS=struct.pack("<i", 1) + string("UV0") + struct.pack("<i6f", 3, *([0] * 6)),
        MATERIALS=struct.pack("<i", 1) + string("Material01") + string("Material01") + struct.pack("<ii", 0, 1),
        WEIGHTS=struct.pack("<i", 6) + b"".join(struct.pack("<Hif", bone, vertex, weight / 255) for vertex in range(3) for bone, weight in [(0, 128), (1, 127)])))
    native = b"UEFORMAT" + string("UEMODEL") + b"\x0a" + string("Model01") + string(MESH) + b"\x00" + attributes(dict(
        LODS=struct.pack("<i", 1) + string("LOD0") + level, SKELETON=attributes(dict(BONES=bone_bytes))))
    base_rows = [(0, 0, 0, 0, 0, 0, 1), (1, 2, 3, 0, 0, 0, 1), (2, 0, 0, 0, 0, 0, 1), (1, 2, 3, 0, 0, 0, 1)]
    extra_rows = [base_rows[0], base_rows[1], base_rows[2], (1, 2, 3, 0, 0, 1, 0)]
    properties = dict(Skeleton=dict(ObjectPath=SKELETON + ".0"), NumFrames=2, SequenceLength=1)
    sections = [dict(NumVertices=3, NumTriangles=1)]
    metadata = {MESH: [dict(Type="SkeletalMesh", LODModels=[dict(Sections=sections)])],
                BASE: [dict(Type="AnimSequence", Name="Clip01", Properties={**properties, "TrackToSkeletonMapTable": [dict(BoneTreeIndex=0)]})],
                LAYER: [dict(Type="AnimSequence", Name="Rib_Clip01", Properties={**properties,
                    "TrackToSkeletonMapTable": [dict(BoneTreeIndex=1)], "AdditiveAnimType": "AAT_LocalSpaceBase", "RefPoseType": "ABPT_RefPose"})]}

    class Client:
        def __init__(self):
            self.work = tmp_path / "work"
            self.work.mkdir()

        def search(self, query, kind, under):
            return [MESH] if kind == "SkeletalMesh" else ([BASE, LAYER] if kind == "AnimSequence" else [])

        def export(self, kind, package, destination, format=None):
            destination.mkdir(parents=True, exist_ok=True)
            file = destination / ("Model01.uemodel" if kind == "mesh" else "Model01.json")
            file.write_bytes(native if kind == "mesh" else json.dumps([dict(Type="SkeletalMesh", Properties=dict(Skeleton=dict(ObjectPath=SKELETON + ".0")))]).encode())
            return [file]

        def batch(self, kind, packages, destination, format=None):
            destination.mkdir(parents=True, exist_ok=True)
            result = {}
            for package in packages:
                file = destination / (package.rsplit("/", 1)[-1] + (".json" if kind == "json" else ".psa"))
                file.write_bytes(json.dumps(metadata.get(package, metadata[MESH])).encode() if kind == "json" else psa(bones, base_rows if package == BASE else extra_rows))
                result[package] = dict(state="completed", rootFiles=[str(file)], failures=[])
            return result
    client = Client()
    client.rows = {BASE: base_rows, LAYER: extra_rows}
    return root, asset, record, client, base_rows






def test_native_mesh_decompression_is_bounded(tmp_path):
    file = tmp_path / "mesh.uemodel"
    file.write_bytes(b"UEFORMAT" + string("UEMODEL") + b"\x0a" + string("Model01") + string(MESH)
                     + b"\x01" + string("GZIP") + struct.pack("<i", native.MAX_MESH_BYTES + 1))
    with pytest.raises(ValueError, match="count exceeds its limit"):
        read_mesh(file)






def _bone(name, parent, translation=(0, 0, 0)):
    return dict(name=name, parent=parent, translation=list(translation), rotation=[0, 0, 0, 1], scale=[1, 1, 1])










def test_clip_on_a_named_subset_of_the_rig_skeleton_keeps_rest_for_the_other_bones():
    from app.assets.animation_conversion import convert_partial_clip, partial_skeleton

    rig = dict(bones=[_bone("Root", -1), _bone("A", 0, (1, 0, 0)), _bone("B", 0, (2, 0, 0))])
    listed = [_bone("B", 1, (2.5, 0, 0)), _bone("Root", -1)]  # the file's older skeleton: no A, another rest for B
    declared = ["B", "Root", "A"]  # the clip's Skeleton: the file lists its first two bones

    def clip(listed=listed, rows=((5, 6, 7), (0, 0, 0), (8, 9, 10), (0, 0, 0))):
        return psa(listed, [(*row, 0, 0, 0, 1) for row in rows])

    data = clip()
    assert partial_skeleton(data, rig) and not partial_skeleton(clip(rig["bones"], [(0, 0, 0)] * 3 * 2), rig)
    frames, binary, keyed = convert_partial_clip(data, rig, 1, [0, 7], declared)  # track 7 addresses a bone the file lacks
    values = [row[:3] for row in struct.iter_unpack("<7f", binary)]
    assert frames == 2 and keyed == {2}
    assert values == [(0, 0, 0), (1, 0, 0), (5, 6, 7), (0, 0, 0), (1, 0, 0), (8, 9, 10)]
    for error, mutated, authored, names in [
        ("undeclared animation track", clip(rows=((5, 6, 7), (0, 0, 0), (8, 9, 10), (1, 0, 0))), [0], declared),
        ("undeclared animation track", data, [], declared),  # B moves but no track declares it
        ("lists bones the Asset does not have", clip([listed[0], _bone("Other", -1)]), [0], ["B", "Other", "A"]),
        ("lists bones the Asset does not have", clip([listed[0], _bone("B", -1)]), [0], ["B", "B", "A"]),
        ("hierarchy differs", clip([dict(listed[0], parent=0), listed[1]]), [0], declared),
        ("hierarchy differs", clip([listed[0], _bone("A", 0)]), [0], ["B", "A", "Root"]),  # A under B, not under Root
        ("authored track map is invalid", data, [-1], declared),
        ("size differs", clip(rig["bones"], [(0, 0, 0)] * 3 * 2), [0], ["Root", "A", "B"]),
    ]:
        with pytest.raises(ValueError, match=error):
            convert_partial_clip(mutated, rig, 1, authored, names)
    for other in (["Root", "B", "A"], ["B", "A", "Root"]):  # rows must be the Skeleton's first bones, in its order
        with pytest.raises(ValueError, match="declared Skeleton"):
            convert_partial_clip(data, rig, 1, [0], other)


def _partial_skeleton_client(client, bones):
    """Serve the mesh's Skeleton and clips whose file skeleton lists only the root bone."""
    source = dict(Type="Skeleton",
                  Properties=dict(BoneTree=[dict(TranslationRetargetingMode="EBoneTranslationRetargetingMode::Animation")] * 2),
                  ReferenceSkeleton=dict(
                      FinalRefBoneInfo=[dict(Name=bone["name"], ParentIndex=bone["parent"]) for bone in bones],
                      FinalRefBonePose=[dict(Translation=dict(zip(("X", "Y", "Z"), bone["translation"])),
                                             Rotation=dict(zip(("X", "Y", "Z", "W"), bone["rotation"])),
                                             Scale3D=dict(zip(("X", "Y", "Z"), bone["scale"]))) for bone in bones]))
    original_export, original_batch = client.export, client.batch

    def export(kind, package, destination, format=None):
        if package != SKELETON:
            return original_export(kind, package, destination, format)
        destination.mkdir(parents=True, exist_ok=True)
        file = destination / "Skeleton01.json"
        file.write_text(json.dumps([source]))
        return [file]

    def batch(kind, packages, destination, format=None):
        result = original_batch(kind, packages, destination, format)
        if kind == "anim":
            for package in packages:
                Path(result[package]["rootFiles"][0]).write_bytes(psa(bones[:1], client.rows[package][::2]))
        return result

    client.export, client.batch = export, batch




def _reordered_skeleton_client(client, bones, *, rename=None, virtual=False, extra=False):
    """Serve the mesh's Skeleton with its bones listed in reverse and clips stored in that order.

    With ``virtual`` the Skeleton declares one virtual bone and every clip also keys it (after the bones).
    With ``extra`` it also lists a leaf bone the mesh lacks, last, which every clip stores and keys."""
    listed = [dict(bones[1], parent=1), dict(bones[0])]
    if rename:
        listed[0]["name"] = rename
    if extra:
        listed.append(dict(name="Nub", parent=1, translation=[4, 5, 6], rotation=[0, 0, 0, 1], scale=[1, 1, 1]))
    source = dict(Type="Skeleton",
                  Properties=dict(BoneTree=[dict(TranslationRetargetingMode="EBoneTranslationRetargetingMode::Animation")] * len(listed),
                                  VirtualBones=[dict(VirtualBoneName="VB synthetic")] if virtual else []),
                  ReferenceSkeleton=dict(
                      FinalRefBoneInfo=[dict(Name=bone["name"], ParentIndex=bone["parent"]) for bone in listed],
                      FinalRefBonePose=[dict(Translation=dict(zip(("X", "Y", "Z"), bone["translation"])),
                                             Rotation=dict(zip(("X", "Y", "Z", "W"), bone["rotation"])),
                                             Scale3D=dict(zip(("X", "Y", "Z"), bone["scale"]))) for bone in listed]))
    original_export, original_batch = client.export, client.batch
    tables = {BASE: [1], LAYER: [0]}  # the same two bones, indexed in Skeleton order
    if extra:
        tables = {package: [*table, 2] for package, table in tables.items()}
    if virtual:
        tables = {package: [*table, len(listed)] for package, table in tables.items()}

    def export(kind, package, destination, format=None):
        if package == SKELETON:
            destination.mkdir(parents=True, exist_ok=True)
            file = destination / "Skeleton01.json"
            file.write_text(json.dumps([source]))
            return [file]
        return original_export(kind, package, destination, format)

    def batch(kind, packages, destination, format=None):
        result = original_batch(kind, packages, destination, format)
        for package in packages:
            file = Path(result[package]["rootFiles"][0])
            if kind == "json":
                rows = json.loads(file.read_text())
                rows[0]["Properties"]["TrackToSkeletonMapTable"] = [dict(BoneTreeIndex=index) for index in tables[package]]
                file.write_text(json.dumps(rows))
            else:
                rows = client.rows[package]
                swapped = [rows[number ^ 1] for number in range(len(rows))]
                if extra:
                    swapped = [row for number in range(0, len(swapped), 2) for row in (*swapped[number:number + 2], (7, 7, 7, 0, 0, 0, 1))]
                file.write_bytes(psa(listed, swapped))
        return result

    client.export, client.batch = export, batch








@pytest.mark.parametrize("change, expected", [
    ("unchanged", [0, 2, 3]), ("quaternion_sign", [0, 2, 3]),
    ("translation_noise", [0, 2, 3]), ("rotation_noise", [0, 2, 3]), ("rotation_edit", None),
    ("translation", None), ("rotation", None), ("scale", None),
    ("wrong_parent", None), ("missing_name", None), ("duplicate_name", None),
    ("cycle", None), ("invalid_parent", None), ("nonfinite", None),
    ("invalid_rotation", None), ("nonuniform_scale", None),
])
def test_companion_sub_skeleton_proves_collapsed_ancestors_in_world_space(change, expected):
    def bone(name, parent, translation, rotation=None, scale=None):
        return dict(name=name, parent=parent, translation=translation,
                    rotation=rotation or [0, 0, 0, 1], scale=scale or [1, 1, 1])

    rotation = [0, 0, 2 ** -.5, 2 ** -.5]
    primary = dict(bones=[bone("Root", -1, [0, 0, 0]),
                          bone("Anchor01", 0, [1, 0, 0], rotation, [-2, -2, -2]),
                          bone("Joint01", 1, [2, 0, 0]), bone("Joint02", 2, [1, 0, 0])])
    mesh = dict(bones=[bone("Root", -1, [0, 0, 0]),
                       bone("Joint01", 0, [1, -4, 0], rotation, [-2, -2, -2]),
                       bone("Joint02", 1, [1, 0, 0])])
    joint = mesh["bones"][1]
    if change == "quaternion_sign":
        joint["rotation"] = [-value for value in rotation]
    elif change == "translation_noise":
        joint["translation"][0] += 5e-5  # float rounding noise stays proven
    elif change == "rotation_noise":
        joint["rotation"] = [1e-5, 0, rotation[2], rotation[3]]
    elif change == "rotation_edit":
        joint["rotation"] = [.01, 0, rotation[2], rotation[3]]  # about one degree
    elif change == "translation":
        joint["translation"][0] += .01
    elif change == "rotation":
        joint["rotation"] = [0, 0, 0, 1]
    elif change == "scale":
        joint["scale"] = [2, 2, 2]
    elif change == "wrong_parent":
        # World transforms alone cannot prove a hierarchy that skips a represented parent.
        mesh["bones"][2] = bone("Joint02", 0, [1, -6, 0], rotation, [-2, -2, -2])
    elif change == "missing_name":
        joint["name"] = "Unknown01"
    elif change == "duplicate_name":
        joint["name"] = "Root"
    elif change == "cycle":
        joint["parent"] = 2
    elif change == "invalid_parent":
        joint["parent"] = -2
    elif change == "nonfinite":
        joint["translation"][0] = float("nan")
    elif change == "invalid_rotation":
        joint["rotation"] = [0, 0, 0, 0]
    elif change == "nonuniform_scale":
        joint["scale"] = [1, 2, 1]
    assert pipeline.sub_skeleton_map(primary, mesh) == expected




























@pytest.mark.parametrize("candidates,expected", [
    ({0: {2}, 1: {2, 4}, 2: {4, 6}}, [2, 4, 6]),
    ({0: {2, 4}, 1: {2}}, [4, 2]),
    ({0: {2, 4}, 1: {2, 4}}, None),
    ({0: {2}, 1: {2}}, None),
    ({0: {2}, 1: {2, 4}, 2: {4}}, None),
    ({0: {2}, 1: set()}, None),
])
def test_bone_palette_requires_a_forced_one_to_one_mapping(candidates, expected):
    before = deepcopy(candidates)
    if expected is None:
        with pytest.raises(ValueError, match="cannot be mapped unambiguously"):
            native._unique_bone_map(candidates)
    else:
        assert native._unique_bone_map(candidates) == expected
    assert candidates == before




def test_biped_humanoid_controls_require_exact_names_and_hierarchy():
    tree = [("Root", -1), ("Bip001", 0), ("Bip001Pelvis", 1), ("Bip001Spine2", 2), ("Bip001Neck", 3), ("Bip001Head", 4)]
    for side in "LR":
        base = len(tree)
        tree += [(f"Bip001{side}UpperArm", 3), (f"Bip001{side}Forearm", base), (f"Bip001{side}Hand", base + 1),
                 (f"Bip001{side}Thigh", 2), (f"Bip001{side}Calf", base + 3), (f"Bip001{side}Foot", base + 4)]
    bones = [dict(name=name, parent=parent, translation=[0, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1])
             for name, parent in tree]
    controls = humanoid_controls(dict(bones=bones))
    assert len(controls) == 16 and controls["pelvis"] == 2 and controls["rightFoot"] == len(tree) - 1
    assert humanoid_controls(dict(bones=bones[:-1])) is None
    # NTE writes the same joints with hyphens; a mixed or unhyphenated side name is not a biped.
    hyphenated = [dict(bone, name=bone["name"].replace("Bip001", "Bip001-").replace("-L", "-L-").replace("-R", "-R-"))
                  for bone in bones]
    assert hyphenated[7]["name"] == "Bip001-L-Forearm" and humanoid_controls(dict(bones=hyphenated)) == controls
    hyphenated[7]["name"] = "Bip001-LForearm"
    assert humanoid_controls(dict(bones=hyphenated)) is None
    bones[6]["parent"] = 2
    assert humanoid_controls(dict(bones=bones)) is None




def _switches(**values):
    return dict(StaticParameters=dict(StaticSwitchParameters=[
        dict(ParameterInfo=dict(Name=name), Value=value, bOverride=True) for name, value in values.items()]))


def _material_rows(blend, opacity=None, texture=None, switches=None, parent=None, mask=None):
    scalars = [] if opacity is None else [dict(ParameterInfo=dict(Name="OpacityIntensity"), ParameterValue=opacity)]
    textures = [] if texture is None else [dict(ParameterInfo=dict(Name="MainTex"), ParameterValue=dict(ObjectPath=texture + "." + texture.rsplit("/", 1)[-1]))]
    if mask is not None:
        textures.append(dict(ParameterInfo=dict(Name="TypeMask"), ParameterValue=dict(ObjectPath=mask + "." + mask.rsplit("/", 1)[-1])))
    overrides = dict(BlendMode="EBlendMode::" + blend) if blend else {}
    link = dict(Parent=dict(ObjectPath=parent + "." + parent.rsplit("/", 1)[-1])) if parent else {}
    return [dict(Type="MaterialInstanceConstant", Properties=dict(
        BasePropertyOverrides=overrides, ScalarParameterValues=scalars, TextureParameterValues=textures, **(switches or {}), **link))]


def _mesh_rows(materials, sections):
    return [dict(Type="SkeletalMesh", Properties=dict(Skeleton=dict(ObjectPath=SKELETON + ".0")),
                 SkeletalMaterials=[dict(Material=dict(ObjectPath=path + "." + path.rsplit("/", 1)[-1])) if path else dict(Material=None)
                                    for path in materials],
                 LODModels=[dict(Sections=sections)])]












def test_install_transaction_rolls_back_every_sidecar(tmp_path, monkeypatch):
    asset = tmp_path / "Asset01"
    asset.mkdir()
    (asset / "Rig.json").write_bytes(b"old rig")
    (asset / "Animation").mkdir()
    (asset / "Animation/manifest.json").write_bytes(b"old animation")
    (asset / "RigExtraction.json").write_bytes(b"old report")
    before = sidecar_revision(asset)
    def stage(name):
        directory = tmp_path / name
        output = directory / "output"
        output.mkdir(parents=True)
        (output / "Rig.json").write_bytes(b"new rig")
        (output / "Animation").mkdir()
        (output / "Animation/manifest.json").write_bytes(b"new animation")
        (output / "RigExtraction.json").write_bytes(b"new report")
        return directory, output
    directory, output = stage("stage01")
    def permissions(path, **_):
        if path.name == "Animation":
            raise OSError("synthetic permission failure")
    monkeypatch.setattr("app.bridge.rig_extraction.inherit_directory_permissions", permissions)
    with pytest.raises(OSError):
        install_package(asset, output, directory)
    assert sidecar_revision(asset) == before
    directory, output = stage("stage02")
    monkeypatch.setattr("app.bridge.rig_extraction.inherit_directory_permissions", lambda *_, **__: None)
    install_package(asset, output, directory)
    assert (asset / "Rig.json").read_bytes() == b"new rig"
    assert (directory / "previous/Animation/manifest.json").read_bytes() == b"old animation"


def test_install_continues_when_the_asset_folder_permissions_cannot_be_reset(tmp_path, monkeypatch):
    asset = tmp_path / "Asset01"
    asset.mkdir()
    (asset / "Rig.json").write_bytes(b"old rig")
    reset = []

    def inherit(path, recursive=True):
        reset.append((Path(path).name, recursive))
        if Path(path) == asset.resolve():
            raise OSError("Could not apply destination permissions to the extracted Asset.")

    monkeypatch.setattr("app.bridge.rig_extraction.inherit_directory_permissions", inherit)
    directory = tmp_path / "stage"
    output = directory / "output"
    (output / "Animation").mkdir(parents=True)
    for file in ("Rig.json", "RigExtraction.json", "Animation/manifest.json"):
        (output / file).write_bytes(b"new")
    install_package(asset, output, directory)
    # The Asset folder's own reset is skipped, but every installed sidecar is still reset.
    assert (asset / "Rig.json").read_bytes() == b"new" and (directory / "previous/Rig.json").read_bytes() == b"old rig"
    assert reset[0] == ("Asset01", False) and [name for name, _ in reset[1:]] == ["Rig.json", "Animation", "RigExtraction.json"]

    # A sidecar that cannot be reset still rolls the whole install back.
    def fail_sidecar(path, recursive=True):
        if Path(path).name == "RigExtraction.json":
            raise OSError("Could not apply destination permissions to the extracted Asset.")

    monkeypatch.setattr("app.bridge.rig_extraction.inherit_directory_permissions", fail_sidecar)
    directory = tmp_path / "stage2"
    output = directory / "output"
    (output / "Animation").mkdir(parents=True)
    for file in ("Rig.json", "RigExtraction.json", "Animation/manifest.json"):
        (output / file).write_bytes(b"newer")
    with pytest.raises(OSError):
        install_package(asset, output, directory)
    assert (asset / "Rig.json").read_bytes() == b"new"


def test_install_replaces_optional_opacity_and_object_folder_files_together(tmp_path, monkeypatch):
    monkeypatch.setattr("app.bridge.rig_extraction.inherit_directory_permissions", lambda *_, **__: None)
    asset = tmp_path / "Asset01"
    (asset / "ObjectA").mkdir(parents=True)
    (asset / "ObjectA/Metadata.json").write_bytes(b"old metadata")
    (asset / "Opacity.json").write_bytes(b"old opacity")
    assert "Opacity.json" in sidecar_revision(asset)

    def stage(name, opacity, files=()):
        directory = tmp_path / name
        output = directory / "output"
        (output / "Animation").mkdir(parents=True)
        for file in ("Rig.json", "RigExtraction.json", "Animation/manifest.json"):
            (output / file).write_bytes(b"new")
        if opacity:
            (output / "Opacity.json").write_bytes(opacity)
        for file in files:
            (output / "AssetFiles" / file).parent.mkdir(parents=True, exist_ok=True)
            (output / "AssetFiles" / file).write_bytes(b"new " + file.encode())
        return directory, output

    (asset / "GameTextures").mkdir()
    (asset / "GameTextures/old.dds").write_bytes(b"old texture")
    install_package(asset, *reversed(stage("without", None)))
    assert (asset / "Opacity.json").read_bytes() == b"old opacity" and (asset / "GameTextures/old.dds").is_file()
    # A new Opacity.json sets an older extraction's texture folder aside; staged files land in their object folder.
    directory, output = stage("with", b"new opacity", ("ObjectA/Metadata.json", "ObjectA/T_Glass_D-1.dds"))
    install_package(asset, output, directory)
    assert (asset / "Opacity.json").read_bytes() == b"new opacity" and not (asset / "GameTextures").exists()
    assert (asset / "ObjectA/Metadata.json").read_bytes() == b"new ObjectA/Metadata.json"
    assert (asset / "ObjectA/T_Glass_D-1.dds").read_bytes() == b"new ObjectA/T_Glass_D-1.dds"
    assert (directory / "previous/GameTextures/old.dds").read_bytes() == b"old texture"
    assert (directory / "previous/AssetFiles/ObjectA/Metadata.json").read_bytes() == b"old metadata"

    # A file that cannot be installed rolls back every sidecar and object folder file.
    before = {file: file.read_bytes() for file in asset.rglob("*") if file.is_file()}
    directory, output = stage("failing", b"newer opacity", ("ObjectA/Metadata.json", "ObjectA/T_Mask-2.dds"))

    def fail(path, **_):
        if Path(path).name == "T_Mask-2.dds":
            raise OSError("synthetic permission failure")

    monkeypatch.setattr("app.bridge.rig_extraction.inherit_directory_permissions", fail)
    with pytest.raises(OSError):
        install_package(asset, output, directory)
    assert {file: file.read_bytes() for file in asset.rglob("*") if file.is_file()} == before
    # A staged file never creates an object folder the Asset does not have.
    directory, output = stage("unknown", b"newest opacity", ("ObjectB/T_Glass_D-1.dds",))
    with pytest.raises(ValueError, match="changed before installation"):
        install_package(asset, output, directory)
    assert {file: file.read_bytes() for file in asset.rglob("*") if file.is_file()} == before
















@pytest.mark.parametrize("response", [
    {"items": []},
    {"items": [{"path": MESH + "Other", "state": "failed"}]},
    {"items": [{"path": MESH, "state": "completed", "rootFiles": ["../escape.json"]}]},
])
def test_native_batch_rejects_incomplete_or_uncontained_results(tmp_path, response):
    client = object.__new__(runtime.Client)
    client.call = lambda *_args, **_kwargs: response
    with pytest.raises(ValueError):
        client.batch("json", [MESH], tmp_path)




















MODEL01 = "Client/Content/Aki/Effect/DataAsset/DA_Mesh01"
ABSOLUTE = "EAnimLinkMethod::Absolute"
MESH_KEY = f"EffectModelSkeletalMesh_C'{MODEL01}.DA_Mesh01'"
REFS = dict(SkeletalMeshRef=dict(ObjectPath=MESH + ".0"), AnimationRef=dict(ObjectPath=BASE + ".1"))
def _scale(*keys, axes=("Curve", "Curve[1]", "Curve[2]"), mode="RCIM_Linear"):
    """An effect model's per-axis Scale curves with (time, value) keys of one interpolation."""
    return {axis: dict(EditorCurveData=dict(Keys=[dict(InterpMode=mode, Time=time, Value=value)
                                                   for time, value in keys])) for axis in axes}




def _curve_keys(*keys, mode="RCIM_Linear"):
    """One transform axis curve with (time, value) keys of one interpolation."""
    return dict(EditorCurveData=dict(Keys=[dict(InterpMode=mode, Time=time, Value=value) for time, value in keys]))






















