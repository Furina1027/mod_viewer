import os
import struct
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.mods import metadata as metadata
from app.mods.analysis import analyze_mod_inis, build_mod_ini_snapshot
from app.mods.enrichment import _apply_texture_enrichment
from app.mods.loader import ModLoadContext, load_mod, load_semantic_state
from app.assets import index as asset_index
from app.assets.enrichment import _clear_null_texture_assignments, _apply_hash_replacements, TextureSemanticEvidence
from app.assets.textures import collect_texture_inventory
from app.assets.resolver import AssetComponentBinding
from app.assets.textures import asset_texture_key
from core.geometry.mesh_builder import GeometryBlob, build_mesh_result
from core.geometry.draw_call import DrawCall
from core.ini.texture_roles import TextureOverrideIndex, TextureReplacement
from core.mod_discovery import discover_ini_paths
from core.mod_source import DirectoryModSource
from tests.support.model_data import standard_component_resources
from core.materials.game_profile import GameDetection
from tests.support.provenance import visible


@pytest.mark.parametrize("role", ["diffuse", "normal_map", "light_map", "material_map", "emission_map"])
def test_hash_replacement_and_conditional_null_preserve_independently_stored_default(role):
    draw = DrawCall()
    replacement = TextureReplacement("11111111", "ResourceBase", file="base.dds")
    _apply_hash_replacements(draw, [TextureSemanticEvidence(role, "11111111")],
                             TextureOverrideIndex(replacements_by_hash={"11111111": (replacement,)}))
    assert draw.texture_default(role) == "base.dds"
    assert draw.texture_rules(role)[0]["file"] == "base.dds"
    draw.set_texture_variants(role, [{
        "conditions": [[{"var": "mode", "value": "1", "negate": False}]],
        "file": None}])

    _clear_null_texture_assignments(draw)

    assert draw.texture_default(role) is None
    for mode in ("0", "1", "2"):
        selected = next((rule["file"] for rule in reversed(draw.texture_rules(role))
                         if visible(rule["conditions"], {"mode": mode})), None)
        assert selected == (None if mode == "1" else "base.dds")


def _write_geometry(root):
    (root / "p.buf").write_bytes(struct.pack(
        "<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0))
    (root / "t.buf").write_bytes(struct.pack(
        "<6f", 0, 0, 1, 0, 0, 1))
    (root / "i.buf").write_bytes(struct.pack("<3I", 0, 1, 2))



@pytest.mark.parametrize(("labels", "expected"), [
    (["TextureSlot00", "TextureSlot01", "TextureSlot02", "Diffuse", "TextureSlot04"], {3: 3}),
    (["TextureSlot00", "Diffuse", "TextureSlot02"], {1: 1}),
    (["TextureSlot00", "Diffuse", "TextureSlot03"], {}),
    (["TextureSlot00", "TextureSlot01", "Diffuse"], {}),
    (["Diffuse", "TextureSlot01"], {}),
    (["TextureSlot00", "Diffuse", "TextureSlot02", "TextureSlot00Variant001",
      "TextureSlot01Variant001"], {1: 1}),
])
def test_labelled_slots_are_proven_only_between_gapless_named_neighbours(labels, expected):
    from app.assets.texture_rows import labelled_slots as _labelled_slots

    row = [[label, ".dds", f"{index:08x}", "x.dds"] for index, label in enumerate(labels)]
    assert _labelled_slots(row) == expected


def test_only_metadata_proves_the_diffuse_slot():
    from core.geometry.draw_call import SlotTextureBinding
    from app.assets.enrichment import _apply_slot_hashes

    # Another component's file name must not matter: the binding is authored.
    bindings = [SlotTextureBinding(0, "ResourceNormal", "Components-3 t=normal.dds"),
                SlotTextureBinding(3, "ResourceColor", "Components-3 t=color.dds")]

    def resolve(slot):
        draw = DrawCall(slot_textures=list(bindings))
        draw.asset_binding = SimpleNamespace(component_ordinal=4)
        evidence = [TextureSemanticEvidence("diffuse", "aaaaaaaa", slot=slot)]
        _apply_slot_hashes(draw, evidence)
        return draw.texture_default("diffuse")

    assert resolve(3) == "Components-3 t=color.dds"
    # Without Metadata proof no slot is assigned.
    assert resolve(None) is None


def test_filter_slots_resolve_onto_metadata_slots_by_runtime_dhash_replay(tmp_path):
    import numpy as np
    from core.geometry.draw_call import SlotTextureBinding
    from core.textures.dhash import dhash_pixels
    from app.assets.enrichment import _apply_slot_hashes, _filter_slot_bindings
    from tests.support.dds_data import uncompressed_dds

    def texture(name, columns):
        pixels = np.ones((8, 9, 4))
        pixels[..., :3] = np.asarray(columns, dtype=float)[None, :, None]
        data = (pixels * 255).round().astype(np.uint8)
        (tmp_path / name).write_bytes(uncompressed_dds(data.tobytes(), width=9, height=8, dxgi_format=28))
        return str(tmp_path / name), dhash_pixels(data / 255.0, srgb=False)

    color, color_hash = texture("color.dds", np.linspace(1, 0, 9))
    mask, mask_hash = texture("mask.dds", [1, 0, 1, 0, 1, 0, 1, 0, 1])
    evidence = [TextureSemanticEvidence("diffuse", "aaaaaaaa", file_reference=color, slot=0),
                TextureSemanticEvidence(None, "bbbbbbbb", file_reference=mask, slot=1),
                TextureSemanticEvidence(None, "bbbbbbbb", file_reference=mask, slot=4),
                # Variant/extra rows prove no slot and never take part.
                TextureSemanticEvidence(None, "cccccccc", file_reference=color)]

    def bound(name, dhash_value, resource, file, format_name="rgba8_unorm", confidence=0.75):
        return SlotTextureBinding(-1, resource, file, filter=name,
                                  filter_match=(format_name, dhash_value, confidence))

    draw = DrawCall(slot_textures=[
        # Within the default 16-bit limit of the colour texture only.
        bound("FilterColor", color_hash ^ 0b111, "ResourceColor", "c=0 f=R8G8B8A8_UNORM t=x d=y.dds"),
        bound("FilterMask", mask_hash, "ResourceMask", "mask-new.dds"),
        bound("FilterFormat", color_hash, "ResourceWrong", "wrong.dds", format_name="bc7_unorm"),
        bound("FilterFar", ~color_hash & ((1 << 64) - 1), "ResourceFar", "far.dds"),
    ])
    slots, diagnostics = _filter_slot_bindings(draw, evidence)

    # A tie (one hash at two proven slots) binds both slots, as the runtime does.
    assert [(item.slot, item.resource, item.texture_hashes) for item in slots] == [
        (0, "ResourceColor", ("aaaaaaaa",)), (1, "ResourceMask", ("bbbbbbbb",)),
        (4, "ResourceMask", ("bbbbbbbb",))]
    assert [(item["filter"], item.get("dhash_distance"), item.get("unresolved"))
            for item in diagnostics] == [
        ("FilterColor", 3, None), ("FilterMask", 0, None), ("FilterMask", 0, None),
        ("FilterFormat", None, True), ("FilterFar", None, True)]
    _apply_slot_hashes(draw, evidence, slot_textures=[*draw.slot_textures, *slots])
    assert draw.texture_default("diffuse") == "c=0 f=R8G8B8A8_UNORM t=x d=y.dds"
    # Unresolved Filter bindings never reach role selection on their own.
    plain = DrawCall(slot_textures=list(draw.slot_textures))
    _apply_slot_hashes(plain, evidence)
    assert plain.texture_default("diffuse") is None


@pytest.mark.parametrize(("name", "ordinals"), [
    ("Components-0-4 t=aaaaaaaa.dds", {0, 4}),
    ("c=2-6 f=BC3_UNORM_SRGB t=a0a0a0a0 d=0123456789abcdef.dds", {2, 6}),
    ("Body c=1 f=BC7_UNORM t=a0a0a0a0 d=0123456789abcdef Alt.png", {1}),
    ("abc=1 f=BC7_UNORM t=a0a0a0a0 d=0123456789abcdef.dds", None),
    ("c=1 f=BC7_UNORM t=a0a0a0a0.dds", None),
    ("c=1 f=BC7_UNORM t=a0a0a0a0 d=0123456789abcdef.txt", None),
])
def test_component_texture_names_read_both_wwmi_exporter_shapes(name, ordinals):
    from app.assets.component_texture_names import texture_component_ordinals

    assert texture_component_ordinals(name) == (frozenset(ordinals) if ordinals else None)


@pytest.mark.parametrize(("files", "expected"), [
    (["first.dds", "aaaaaaaa.dds"], "aaaaaaaa.dds"),
    (["first.dds", "second.dds"], "first.dds"),
])
def test_conflicting_unconditional_diffuse_routes_keep_the_likely_or_first(files, expected):
    from core.geometry.draw_call import SlotTextureBinding
    from app.assets.enrichment import _apply_slot_hashes

    draw = DrawCall(slot_textures=[
        SlotTextureBinding(3, f"Resource{index}", name) for index, name in enumerate(files)])
    _apply_slot_hashes(draw, [TextureSemanticEvidence("diffuse", "aaaaaaaa", slot=3)])
    assert draw.texture_default("diffuse") == expected
    assert draw.texture_variants == []


@pytest.mark.parametrize(("name", "authored", "directory", "ordinal", "expected"), [
    ("Components-4 t=aaaaaaaa.dds", False, "Asset01/11111111", 4, True),
    ("Components-0-4 t=aaaaaaaa.dds", False, "Asset01/11111111", 4, True),
    ("Components-3 t=aaaaaaaa.dds", False, "Asset01/11111111", 4, False),
    ("Components-4 t=aaaaaaaa.dds", False, "Asset01/22222222", 4, False),
    ("Components-3 t=aaaaaaaa.dds", True, "Asset01/11111111", 4, True),
    ("Components-4 t=aaaaaaaa.txt", True, "Asset01/11111111", 4, False),
    ("../../Components-4 t=aaaaaaaa.dds", True, "Asset01/11111111", 4, False),
])
def test_metadata_texture_file_is_one_rule_for_asset_and_mod_loading(
        tmp_path, name, authored, directory, ordinal, expected):
    from app.assets.textures import metadata_texture_file

    root = tmp_path / "assets"
    reference = os.path.normpath(str(root / "Asset01" / "11111111" / name))
    result = metadata_texture_file(
        reference, authored=authored, ordinal=ordinal,
        directory=str(root / directory), asset_dir=str(root / "Asset01"))
    assert bool(result) is expected




def test_asset_defaults_share_picker_candidates_with_blank_component_metadata(
        tmp_path, monkeypatch):
    mod = tmp_path / "mod"
    mod.mkdir()
    _write_geometry(mod)
    (mod / "owned.dds").write_bytes(b"mod texture")
    root = tmp_path / "assets"
    asset = root / "Asset07"
    asset.mkdir(parents=True)
    roles = ("Diffuse", "NormalMap", "LightMap")
    record = {
        "component_name": "", "ib": "10101010", "object_indexes": [0, 3],
        "object_classifications": ["Head", "Body"],
        "texture_hashes": [
            [[role, ".dds", f"{number * 0x11111111:08x}"]
             for number, role in enumerate(roles, 1)],
            [["Diffuse", ".dds", "44444444"]]],
    }
    metadata_path = asset / "hash.json"
    metadata_path.write_text(json.dumps([record]), encoding="utf-8")
    for filename in [*(f"Asset07Head{role}.dds" for role in roles),
                     "Asset07BodyDiffuse.dds", "Asset07FaceHeadDiffuse.dds",
                     "Asset07EffectHeadDiffuse.dds", "Asset07HeadChoice.dds",
                     "Asset07DetailHeadDiffuse.dds"]:
        (asset / filename).write_bytes(b"asset texture")
    unrelated = root / "Unrelated"
    unrelated.mkdir()
    (unrelated / "Asset07HeadDiffuse.dds").write_bytes(b"unrelated texture")
    index = asset_index.build_index("GIMI", str(root))
    monkeypatch.setattr(asset_index, "load_index", lambda *_args: index)
    monkeypatch.setattr("app.mods.analysis.resolve_game_detection", lambda *_args: GameDetection(
        game="genshin", runtime="gimi", texture_api="gimi", confidence="high", scores={}))

    def no_decode(*_args, **_kwargs):
        raise AssertionError("Candidate association must not decode textures")

    monkeypatch.setattr("core.textures.classifier.classify_dds", no_decode)
    monkeypatch.setattr("core.textures.pipeline._open_texture_image", no_decode)
    text = ""
    for component, first, diffuse in (("Head", 0, "__HEAD_BINDING__"),
                                       ("Body", 3, r"Resource\GIMI\Diffuse = ResourceOwned"),
                                       ("DetailHead", 0, "")):
        text += f"""[TextureOverrideAsset07{component}]
hash = 10101010
match_first_index = {first}
ib = ResourceComponent01IB
vb0 = ResourceComponent01Position
vb1 = ResourceComponent01Texcoord
{diffuse}
drawindexed = 3,0,0
"""
    text += "[ResourceOwned]\nfilename = owned.dds\n"
    text += standard_component_resources(position_file="p.buf", texcoord_file="t.buf", ib_file="i.buf")
    ini = mod / "mod.ini"

    def load(head_binding=""):
        ini.write_text(text.replace("__HEAD_BINDING__", head_binding), encoding="utf-8")
        context = ModLoadContext(str(mod), build_mod_ini_snapshot([str(ini)], str(mod)),
                                 asset_folders=[{"type": "GIMI", "path": str(root), "enabled": True}])
        payload = load_mod(context=context, geometry=GeometryBlob(),
                           texture_source=lambda _path, role: f"/texture/test/{role}")
        assert not payload.get("error")
        assert payload["asset_resolution"]["exact_draws"] == 3
        semantic = load_semantic_state(context)["meshes"]["Asset07Head-1"]
        head = payload["meshes"]["Asset07Head-1"]
        assert semantic["tex_key"] == head["tex_key"]
        metadata.hydrate_textures(str(mod), payload, data={}, source=context.source)
        assert payload["meshes"]["Asset07Body-1"]["tex_key"] == "diffuse::owned.dds"
        detail = payload["meshes"]["Asset07DetailHead-1"]
        assert detail["tex_key"] == asset_texture_key(
            str(root), str(asset / "Asset07DetailHeadDiffuse.dds"))
        choices = payload["texture_pools"][head["texture_pool_id"]]
        assert all("FaceHead" not in item["file"] and "EffectHead" not in item["file"]
                   and "DetailHead" not in item["file"] and "Unrelated" not in item["file"]
                   for item in choices)
        return head, choices

    diffuse_key = asset_texture_key(str(root), str(asset / "Asset07HeadDiffuse.dds"))
    head, choices = load()
    assert head["tex_key"] == diffuse_key
    assert diffuse_key in {item["tex_key"] for item in choices}
    assert any(item["file"].endswith("Asset07HeadChoice.dds") for item in choices)
    for role, suffix in (("normal_map", "NormalMap"), ("light_map", "LightMap")):
        assert head[role + "_key"] == asset_texture_key(
            str(root), str(asset / f"Asset07Head{suffix}.dds"), role)

    duplicate = asset / "variants" / "Asset07HeadDiffuse.dds"
    duplicate.parent.mkdir()
    duplicate.write_bytes(b"alternate asset texture")
    head, choices = load()
    assert head["tex_key"] is None
    assert {diffuse_key, asset_texture_key(str(root), str(duplicate))} <= {
        item["tex_key"] for item in choices}
    duplicate.unlink()
    head, _choices = load(r"Resource\GIMI\Diffuse = ResourceOwned")
    assert head["tex_key"] == "diffuse::owned.dds"
    assert not head.get("normal_map_key") and not head.get("light_map_key")

    record["component_name"] = "   "
    record["texture_hashes"][0] = [item for item in record["texture_hashes"][0]
                                   if item[0] != "NormalMap"]
    metadata_path.write_text(json.dumps([record]), encoding="utf-8")
    head, choices = load()
    assert head["tex_key"] == diffuse_key
    assert not head.get("normal_map_key")
    assert any(item["file"].endswith("Asset07HeadNormalMap.dds") for item in choices)


def test_shared_asset_diffuse_keeps_check_scope_implicit_compatibility_and_range_fallback(
        tmp_path, monkeypatch):
    mod = tmp_path / "mod"
    mod.mkdir()
    _write_geometry(mod)
    names = ("PartA", "PartB", "PartC")
    colors = [f"color-{value:02}.dds" for value in range(21)]
    for filename in [*colors, "normal.dds", "normal-base.dds", "normal-alt.dds"]:
        (mod / filename).write_bytes(b"synthetic texture")
    text = "[Constants]\nglobal persist $style = 0\n"
    text += "[KeyStyle]\nkey = x\ntype = cycle\n$style = " + ",".join(map(str, range(21))) + "\n"
    for name, geometry_hash, first in zip(names, ("10101010", "10101010", "20202020"), (0, 3, 0)):
        normal_history = "ps-t7 = ResourceMapBase\n" if name == "PartC" else ""
        if normal_history:
            for value in range(14, 21):
                normal_history += f"if $style == {value}\nps-t7 = ResourceMapAlternate\nendif\n"
        text += f"""[TextureOverride{name}]
hash = {geometry_hash}
match_first_index = {first}
ib = ResourceComponent01IB
vb0 = ResourceComponent01Position
vb1 = ResourceComponent01Texcoord
{"__NORMAL_BINDING__" if name == "PartC" else ""}
{normal_history}
run = CommandListDraw {name}
[CommandListDraw {name}]
drawindexed = 3,0,0
"""
    text += standard_component_resources(position_file="p.buf", texcoord_file="t.buf", ib_file="i.buf")
    text += "[ResourceNormal]\nfilename = normal.dds\n"
    text += """[ResourceMapBase]
filename = normal-base.dds
[ResourceMapAlternate]
filename = normal-alt.dds
[Resource_20202020_1_22222222_Slot_NormalMap]
filename = normal-base.dds
"""
    override = "[TextureOverrideColor]\nhash = 11111111\nthis = ResourceColor0\n"
    for value in range(1, 21):
        override += f"if $style == {value}\nthis = ResourceColor{value}\nendif\n"
    for value, filename in enumerate(colors):
        text += f"[ResourceColor{value}]\nfilename = {filename}\n"
    root = tmp_path / "assets"
    asset = root / "Asset01"
    asset.mkdir(parents=True)
    (asset / "hash.json").write_text(json.dumps([
        {"component_name": "Component01", "ib": "10101010", "object_indexes": [0, 3],
         "object_classifications": ["A", "B"], "texture_hashes": [
             [["Diffuse", ".dds", "11111111"], ["NormalMap", ".dds", "22222222"]],
             [["Diffuse", ".dds", "11111111"], ["NormalMap", ".dds", "22222222"]]]},
        {"component_name": "Component02", "ib": "20202020", "object_indexes": [0],
         "object_classifications": ["A"],
         "texture_hashes": [[["Diffuse", ".dds", "11111111"], ["NormalMap", ".dds", "22222222"]]]},
    ]), encoding="utf-8")
    originals = [asset / f"Asset01{component}Diffuse.dds"
                 for component in ("Component01A", "Component01B", "Component02A")]
    for path in originals:
        path.write_bytes(b"shared original")
        path.with_name(path.name.replace("Diffuse", "NormalMap")).write_bytes(b"original normal")
    index = asset_index.build_index("ZZMI", str(root))
    monkeypatch.setattr(asset_index, "load_index", lambda *_args: index)
    monkeypatch.setattr("app.mods.analysis.resolve_game_detection", lambda *_args: GameDetection(
        game="zzz", runtime="unknown", texture_api="zzmi", confidence="high", scores={}))
    path = mod / "mod.ini"
    # Adding an unrelated slot reference cannot claim another draw's diffuse.
    for normal_binding, replacements in (("", override), ("ps-t4 = ResourceNormal", override),
                                         ("ps-t3 = ResourceNormal\nchecktextureoverride = ps-t3", override),
                                         ("run = CommandListSkinTexture\nps-t4 = ResourceNormal", override),
                                         ("ps-t4 = ResourceNormal", "")):
        path.write_text(text.replace("__NORMAL_BINDING__", normal_binding) + replacements, encoding="utf-8")
        context = ModLoadContext(str(mod), build_mod_ini_snapshot([str(path)], str(mod)),
                                 asset_folders=[{"type": "ZZMI", "path": str(root), "enabled": True}])
        payload = load_mod(context=context, geometry=GeometryBlob(),
                           texture_source=lambda _path, role: f"/texture/test/{role}")
        assert not payload.get("error")
        metadata.hydrate_textures(str(mod), payload, data={}, source=context.source)
        assert payload["asset_resolution"]["exact_draws"] == 3
        assert set(payload["controls"]["toggles"]) == {"KeyStyle"}
        for name, original in zip(names, originals):
            mesh = payload["meshes"][name + "-1"]
            explicit_check = "SkinTexture" in normal_binding or "checktextureoverride" in normal_binding
            replaced = bool(replacements) and (not explicit_check or
                                               ("SkinTexture" in normal_binding and name == "PartC"))
            assert mesh["tex_key"] == ("diffuse::" + colors[0] if replaced
                                       else asset_texture_key(str(root), str(original)))
            pool = payload["texture_pools"][mesh["texture_pool_id"]]
            assert asset_texture_key(str(root), str(original)) in {item["tex_key"] for item in pool}
            if replacements:
                assert {"diffuse::" + color for color in colors} <= {item["tex_key"] for item in pool}
            if replaced:
                for value, color in enumerate(colors):
                    assert next(rule["tex_key"] for rule in reversed(mesh["texture_variants"])
                                if visible(rule["conditions"], {"style": str(value)})) == "diffuse::" + color
            else:
                assert not mesh.get("texture_variants")
            if name == "PartC":
                assert mesh["normal_map_key"] == "normal_map::normal-base.dds"
                for value in range(21):
                    expected = "normal_map::normal-" + ("base" if value < 14 else "alt") + ".dds"
                    assert next(rule["tex_key"] for rule in reversed(mesh["normal_map_variants"])
                                if visible(rule["conditions"], {"style": str(value)})) == expected
                if "ResourceNormal" in normal_binding:
                    assert "diffuse::normal.dds" in {item["tex_key"] for item in pool}
            elif explicit_check:
                original_normal = original.with_name(original.name.replace("Diffuse", "NormalMap"))
                assert mesh["normal_map_key"] == asset_texture_key(
                    str(root), str(original_normal), "normal_map")
                assert not mesh.get("normal_map_variants")
    # A matching filename and descriptive name alone cannot prove the role.
    path.write_text((text + override).replace("20202020_1_22222222_Slot", "10101010_1_22222222_Slot")
                    .replace("__NORMAL_BINDING__", "run = CommandListSkinTexture"), encoding="utf-8")
    context = ModLoadContext(str(mod), build_mod_ini_snapshot([str(path)], str(mod)),
                             asset_folders=[{"type": "ZZMI", "path": str(root), "enabled": True}])
    unproven = load_mod(context=context, geometry=GeometryBlob(),
                        texture_source=lambda _path, role: f"/texture/test/{role}")
    assert not unproven.get("error")
    assert not unproven["meshes"]["PartC-1"].get("normal_map_key")
    assert not unproven["meshes"]["PartC-1"].get("normal_map_variants")




def test_slot_material_lifecycle_keeps_native_defaults_replacements_and_null(tmp_path, monkeypatch):
    mod = tmp_path / "mod"
    mod.mkdir()
    _write_geometry(mod)
    for name in ("color-base", "color-alt", "data-base", "data-alt"):
        (mod / (name + ".dds")).write_bytes(b"synthetic texture")
    root = tmp_path / "assets"
    asset = root / "Asset01"
    asset.mkdir(parents=True)
    roles = ("Diffuse", "NormalMap", "LightMap")
    (asset / "hash.json").write_text(json.dumps([{
        "component_name": "Component01", "ib": "10101010", "object_indexes": [0],
        "object_classifications": ["A"], "texture_hashes": [[
            [role, ".dds", f"{value * 0x11111111:08x}"] for value, role in enumerate(roles, 1)]]
    }]), encoding="utf-8")
    for role in roles:
        (asset / f"Asset01Component01A{role}.dds").write_bytes(b"original")
    index = asset_index.build_index("ZZMI", str(root))
    monkeypatch.setattr(asset_index, "load_index", lambda *_args: index)
    monkeypatch.setattr("app.mods.analysis.resolve_game_detection", lambda *_args: GameDetection(
        game="zzz", runtime="unknown", texture_api="zzmi", confidence="high", scores={}))
    text = """[Constants]
global persist $mode = 0
[KeyMode]
key = x
type = cycle
$mode = 0,1,2,3
[TextureOverrideComponent01]
hash = 10101010
match_first_index = 0
ib = ResourceComponent01IB
vb0 = ResourceComponent01Position
vb1 = ResourceComponent01Texcoord
__BASE__
if $mode == 1
ps-t5 = ResourceColorBase
ps-t8 = ResourceDataBase
elif $mode == 2
ps-t5 = ResourceColorAlternate
ps-t8 = ResourceDataAlternate
elif $mode == 3
ps-t5 = null
ps-t8 = null
endif
drawindexed = 3,0,0
[ResourceColorBase]
filename = color-base.dds
[ResourceColorAlternate]
filename = color-alt.dds
[ResourceDataBase]
filename = data-base.dds
[ResourceDataAlternate]
filename = data-alt.dds
[Resource_10101010_1_11111111_Slot_Diffuse]
filename = color-base.dds
[Resource_10101010_1_22222222_Slot_NormalMap]
filename = data-base.dds
""" + standard_component_resources(position_file="p.buf", texcoord_file="t.buf", ib_file="i.buf")
    path = mod / "mod.ini"
    for base, branches in (("ps-t5 = ResourceColorBase\nps-t8 = ResourceDataBase", True),
                           ("", True), ("", False)):
        current = text.replace("__BASE__", base)
        if not branches:
            current = current.replace("elif $mode == 2\nps-t5 = ResourceColorAlternate\nps-t8 = ResourceDataAlternate\n"
                                      "elif $mode == 3\nps-t5 = null\nps-t8 = null\n", "")
        path.write_text(current, encoding="utf-8")
        context = ModLoadContext(str(mod), build_mod_ini_snapshot([str(path)], str(mod)),
                                 asset_folders=[{"type": "ZZMI", "path": str(root), "enabled": True}])
        payload = load_mod(context=context, geometry=GeometryBlob(),
                           texture_source=lambda _path, role: f"/texture/test/{role}")
        assert not payload.get("error")
        mesh = payload["meshes"]["Component01-1"]
        refreshed = load_semantic_state(context)
        assert set(payload["controls"]["toggles"]) == {"KeyMode"}
        assert refreshed["controls"] == payload["controls"]
        semantic = refreshed["meshes"]["Component01-1"]
        for field, role, filename in (("tex_key", "diffuse", "color"),
                                       ("normal_map_key", "normal_map", "data"),
                                       ("light_map_key", "light_map", None)):
            variants = "texture_variants" if role == "diffuse" else role + "_variants"
            assert semantic.get(field) == mesh.get(field)
            assert semantic.get(variants) == mesh.get(variants)
            for value in range(4):
                effective = next((rule["tex_key"] for rule in reversed(mesh.get(variants, []))
                                  if visible(rule["conditions"], {"mode": str(value)})), mesh.get(field))
                if ((not base and (value == 0 or (not branches and value != 1)))
                        or (branches and value == 3)):
                    suffix = {"diffuse": "Diffuse", "normal_map": "NormalMap", "light_map": "LightMap"}[role]
                    expected = asset_texture_key(str(root), str(asset / f"Asset01Component01A{suffix}.dds"), role)
                else:
                    expected = (role + "::" + filename + ("-alt.dds" if value == 2 else "-base.dds")
                                if filename and value != 3 else None)
                assert effective == expected, (base, role, value)




def test_hash_wide_references_reach_only_same_ini_family_candidates(tmp_path):
    mod = tmp_path / "mod"
    mod.mkdir()
    _write_geometry(mod)
    root_ini = """[TextureOverrideFamilyIB]
hash = 0x1234ABCD
run = CommandListShared
[CommandListShared]
run = CommandListAssignShared
[CommandListAssignShared]
ps-t3 = ref ResourceShared
[TextureOverrideFamilyA]
hash = 1234abcd
match_first_index = 0
ib = ResourceComponent01IB
vb0 = ResourceComponent01Position
vb1 = ResourceComponent01Texcoord
ps-t4 = ref ResourcePrivate
drawindexed = 3, 0, 0
[TextureOverrideFamilyB]
hash = 1234abcd
match_first_index = 3
ib = ResourceComponent01IB
vb0 = ResourceComponent01Position
vb1 = ResourceComponent01Texcoord
drawindexed = 3, 0, 0
[TextureOverrideCountScoped]
hash = 1234abcd
match_index_count = 6
ps-t6 = ResourceCountScoped
[TextureOverrideOtherFamily]
hash = 99999999
ps-t7 = ResourceOtherFamily
[ResourceShared]
filename = shared.dds
[ResourcePrivate]
filename = private.dds
[ResourceCountScoped]
filename = count-scoped.dds
[ResourceOtherFamily]
filename = other-family.dds
""" + standard_component_resources(
        position_file="p.buf", texcoord_file="t.buf", ib_file="i.buf")
    (mod / "Body.ini").write_text(root_ini, encoding="utf-8")
    nested = mod / "nested"
    nested.mkdir()
    (nested / "Textures.ini").write_text("""[TextureOverrideForeignFamily]
hash = 1234abcd
run = CommandListShared
[CommandListShared]
ps-t3 = ResourceShared
[ResourceShared]
filename = foreign.dds
""", encoding="utf-8")
    for filename in ("shared.dds", "private.dds", "count-scoped.dds",
                     "other-family.dds", "nested/foreign.dds"):
        (mod / filename).write_bytes(b"synthetic texture")
    source = DirectoryModSource(mod)
    parsed = analyze_mod_inis(
        discover_ini_paths(str(mod), source=source), str(mod), source=source)
    assert [group["name"] for group in parsed.groups] == ["FamilyA", "FamilyB"]
    expected = [["shared.dds", "private.dds"], ["shared.dds"]]
    assert [group["referenced_texture_files"] for group in parsed.groups] == expected
    parsed.game = SimpleNamespace(game="wuwa")
    context = SimpleNamespace(
        mod_dir=str(mod), source=source)
    _apply_texture_enrichment(parsed, context, [], complete_index=False)
    built = build_mesh_result(
        parsed.groups, str(mod), geometry=GeometryBlob(),
        texture_source=lambda path, role: "/texture/" + os.path.basename(path),
        game_profile="wuwa", source=source)
    for group, filenames in zip(parsed.groups, expected):
        entry = built.meshes[group["name"] + "-1"]
        choices = entry["texture_options"]
        assert [choice["tex_key"] for choice in choices] == [
            "diffuse::" + filename for filename in filenames]
        assert all(choice["candidate_source"] == "mod"
                   for choice in choices)
        assert entry["tex_key"] is None
        assert all(entry.get(role + "_key") is None for role in (
            "normal_map", "normal_data", "light_map", "material_map", "emission_map"))






def test_inventory_boundaries_and_matched_asset_scan_lifecycle(tmp_path):
    mod = tmp_path / "mod"
    root = tmp_path / "assets"
    matched = root / "Matched"
    mod.mkdir()
    (matched / "textures").mkdir(parents=True)
    for filename in ("Body.dds", "buffer.buf"):
        (mod / filename).write_bytes(b"synthetic")
    for filename in ("Body.dds", "textures/Body.png"):
        (matched / filename).write_bytes(b"synthetic")
    (root / "Sibling").mkdir()
    (root / "Sibling" / "Body.dds").write_bytes(b"unrelated")
    binding = AssetComponentBinding(
        status="exact", component_status="exact", range_status="exact",
        asset_type="GIMI", root=str(root), asset="Matched",
        metadata="Matched/textures/hash.json")
    with patch.object(DirectoryModSource, "list_files", autospec=True,
                      side_effect=DirectoryModSource.list_files) as scans:
        inventory = collect_texture_inventory(str(mod), [[binding, binding]], resource_files=[
            "./Body.dds", "Body.dds", "../../outside.dds", str(mod / "Body.dds"),
            "buffer.buf", "missing.dds"])
    assert [os.path.normcase(call.args[0].root) for call in scans.call_args_list] == [
        os.path.normcase(str(mod)), os.path.normcase(str(matched.resolve()))]
    assert len(inventory) == 3
    assert {item["source"] for item in inventory.values()} == {"mod", "asset"}
    invalid = AssetComponentBinding(
        status="exact", component_status="exact", range_status="exact",
        root=str(root), asset="../", metadata="../hash.json")
    assert len(collect_texture_inventory(str(mod), [[invalid]])) == 1
    ambiguous = AssetComponentBinding(status="ambiguous", root=str(root), asset="Matched")
    assert len(collect_texture_inventory(str(mod), [[ambiguous]])) == 1


def _rows(*labels):
    return [[label, ".dds", f"{index:08x}", f"f{index}.dds"] for index, label in enumerate(labels)]


@pytest.mark.parametrize(("name", "rows", "expected"), [
    ("in-place role", _rows("TextureSlot00", "Diffuse", "TextureSlot02"),
     [["TextureSlot00", ".dds", "00000000", "f0.dds"],
      ["TextureSlot01", ".dds", "00000001", "f1.dds", "Diffuse"],
      ["TextureSlot02", ".dds", "00000002", "f2.dds"]]),
    ("renamed row and its later choice meet on one slot",
     [*_rows("Diffuse")[:1], *[["NormalMap", "", "", None]] * 2,
      ["TextureSlot00", ".dds", "00000010", "a.dds"], ["TextureSlot01", ".dds", "00000011", "b.dds"],
      ["TextureCandidate", ".dds", "00000000", "f0.dds", "diffuse"], ["TextureSlot03", ".dds", "00000013", "c.dds"]],
     [["TextureSlot00", ".dds", "00000010", "a.dds"], ["TextureSlot01", ".dds", "00000011", "b.dds"],
          ["TextureSlot02", ".dds", "00000000", "f0.dds", "Diffuse"], ["TextureSlot03", ".dds", "00000013", "c.dds"]]),
    ("later choice with the hash of one slot",
     [*_rows("Diffuse"), ["TextureSlot00", ".dds", "00000001", "a.dds"], ["TextureSlot01", ".dds", "00000000", "f0.dds"]],
     [["TextureSlot00", ".dds", "00000001", "a.dds"], ["TextureSlot01", ".dds", "00000000", "f0.dds", "Diffuse"]]),
    ("later choice naming no captured slot is kept as an extra row",
     [*_rows("Diffuse"), ["TextureSlot00", ".dds", "00000001", "a.dds"]],
     [["TextureSlot00", ".dds", "00000001", "a.dds"], ["TextureExtra01", ".dds", "00000000", "f0.dds", "Diffuse"]]),
    ("two slots with the same hash prove neither",
     [*_rows("Diffuse"), ["TextureSlot00", ".dds", "00000000", "f0.dds"], ["TextureSlot01", ".dds", "00000000", "f0.dds"]],
     [["TextureSlot00", ".dds", "00000000", "f0.dds"], ["TextureSlot01", ".dds", "00000000", "f0.dds"],
      ["TextureExtra01", ".dds", "00000000", "f0.dds", "Diffuse"]]),
])
def test_canonical_rows_read_old_and_new_shapes_as_slot_first_rows(name, rows, expected):
    from app.assets.texture_rows import canonical_rows

    assert canonical_rows(rows) == expected
    assert canonical_rows(expected) == expected  # the new shape is its own canonical form


def test_extracted_wwmi_rows_start_with_the_captured_slot():
    from app.assets.texture_rows import captured_row

    base = {"slot": 2, "hash": "aaaaaaaa"}
    assert captured_row({**base, "role": "Diffuse"}, ".dds", "x.dds") == [
        "TextureSlot02", ".dds", "aaaaaaaa", "x.dds", "Diffuse"]
    assert captured_row({**base, "role": "TextureSlot02"}, ".dds", "x.dds") == [
        "TextureSlot02", ".dds", "aaaaaaaa", "x.dds"]
    assert captured_row({**base, "role": "TextureSlot02Variant001"}, ".dds", "x.dds") == [
        "TextureSlot02Variant001", ".dds", "aaaaaaaa", "x.dds"]
