import copy
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from app.assets.resolver import AssetComponentBinding
from app.assets.rig import resolve_game_rig, validate_rig
from core.geometry.skinning import SkinningSource


def rig_fixture(tmp_path):
    root = tmp_path / "assets"
    asset = root / "Model01"
    geometry = asset / "10101010"
    geometry.mkdir(parents=True)
    vertex, index, blend = b"reference vertices", b"reference indices", b"skin stream"
    (geometry / "Component 0.vb").write_bytes(vertex)
    (geometry / "Component 0.ib").write_bytes(index)
    (geometry / "Metadata.json").write_text(json.dumps({
        "vb0_hash": "10101010", "components": [{"index_offset": 12, "index_count": 6}],
    }))
    def digest(value):
        return hashlib.sha256(value).hexdigest()
    raw = {
        "format": "mod-viewer-rig", "version": 1, "coordinate_space": "asset",
        "bones": [
            {"name": "Root", "parent": -1, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1]},
            {"name": "Joint01", "parent": 0, "translation": [1, 2, 3], "rotation": [0, 0, 0, 1]},
        ],
        "components": [{"geometry_hash": "10101010", "component_ordinal": 0,
                        "first_index": 12, "index_count": 6, "bone_map": [1],
                        "vertex_sha256": digest(vertex), "index_sha256": digest(index)}],
        "skin_bindings": [{"sha256": digest(blend), "encoding": "wwmi_u8_4", "bone_map": [1, 0]}],
    }
    (asset / "Rig.json").write_text(json.dumps(raw))
    binding = AssetComponentBinding(
        status="exact", range_status="exact", asset_type="WWMI", root=str(root), asset="Model01",
        geometry_hash="10101010", component_ordinal=0, first_index=12, index_count=6,
        metadata="Model01/10101010/Metadata.json")
    source = SkinningSource("Meshes/Blend.buf", 8, 4, "wwmi_u8_4", bone_id_offset=7)
    return asset, raw, binding, source, digest(blend)




@pytest.mark.parametrize("field,value", [
    ("version", True), ("coordinate_space", "unknown"),
    ("parent", 1), ("rotation", [0, 0, 0, 0]),
    ("translation", [float("nan"), 0, 0]), ("scale", [2, 1, 1]),
    ("scale", [0, 0, 0]), ("scale", [-1, 1, 1]),
    ("scale", [1e-7, 1e-7, 1e-7]), ("scale", [float("inf")] * 3),
    ("translation", [10 ** 400, 0, 0]),
    ("bone_map", [99]), ("vertex_sha256", "bad"),
])
def test_rig_rejects_invalid_schema(tmp_path, field, value):
    _asset, original, _binding, _source, _fingerprint = rig_fixture(tmp_path)
    raw = copy.deepcopy(original)
    target = raw if field in ("version", "coordinate_space") else (
        raw["components"][0] if field in ("bone_map", "vertex_sha256") else raw["bones"][1])
    target[field] = value
    with pytest.raises(ValueError):
        validate_rig(raw)
















def test_zzz_merged_ids_map_through_each_captured_native_blend_stream(monkeypatch):
    from app.assets import rig

    streams = {("hash.json", 0): {"blend_vb": "33333333"}, ("hash.json", 1): {"blend_vb": "44444444"}}
    monkeypatch.setattr(rig, "_hash_metadata", lambda _directory, palette, _cache: streams.get(
        (palette["metadata_file"], palette["metadata_entry"])))

    def component(entry, bone_map):
        return dict(metadata_file="hash.json", metadata_entry=entry, bone_map=bone_map)

    # Components of one stream share its palette; local IDs past a segment's
    # copied rows and segments of uncaptured streams stay unmapped.
    model = {"components": [component(0, {"0": 5, "1": 6}), component(0, {"1": 6}),
                            component(1, {"0": 7, "2": 8, "3": 9})]}
    layout = (("33333333", 0, 2), ("44444444", 2, 3), ("55555555", 5, 1))
    own = streams["hash.json", 0]
    assert rig._zzz_merged_bone_map(model, "", own, layout, {}) == {"0": 5, "1": 6, "2": 7, "4": 8}
    # The drawn component's own stream must be part of the merged palette.
    assert rig._zzz_merged_bone_map(model, "", {"blend_vb": "66666666"}, layout, {}) is None
    model["components"].append(component(0, {"1": 9}))
    assert rig._zzz_merged_bone_map(model, "", own, layout, {}) is None


@pytest.mark.parametrize("asset_type, native", [("ZZMI", "11111111"), ("GIMI", "33333333")])
def test_zzz_native_stream_palette_is_shared_by_every_component_and_drawing_override(tmp_path, monkeypatch, asset_type, native):
    # ZZZ proves the stream by its position input; GIMI by its skinning pass's Blend input.
    from app.assets import rig

    streams = {0: {"blend_vb": "33333333", "position_vb": "11111111"},
               1: {"blend_vb": "44444444", "position_vb": "22222222"}}
    (tmp_path / "hash.json").write_text("{}")

    def component(geometry_hash, ordinal, entry, bone_map):
        return dict(geometry_hash=geometry_hash, component_ordinal=ordinal, first_index=ordinal * 3, index_count=3,
                    metadata_file="hash.json", metadata_entry=entry, bone_map=bone_map,
                    vertex_sha256="a" * 64, index_sha256="b" * 64)

    model = {"id": "rig", "version": 2, "bones": [], "skin_bindings": [], "components": [
        component("aaaaaaaa", 0, 0, {"0": 5, "1": 6}), component("aaaaaaaa", 1, 0, {"2": 7}),
        component("bbbbbbbb", 0, 1, {"0": 8})]}
    monkeypatch.setattr(rig, "_admitted_rig", lambda *_: (str(tmp_path), model))
    monkeypatch.setattr(rig, "_hash_metadata", lambda _directory, palette, _cache: streams[palette["metadata_entry"]])
    monkeypatch.setattr(rig, "_zzz_morph_reference", lambda *_: object())
    monkeypatch.setattr(rig, "_mod_morph_vertices", lambda *_args, **_kwargs: [0])

    def resolve(geometry_hash, ordinal, ids, hashes=(native,), merged_layout=(), count=3, positions=(),
                layout=("gimi_f32_u32_4", 32)):
        binding = AssetComponentBinding(status="exact", asset_type=asset_type, root=str(tmp_path), metadata="hash.json",
                                        geometry_hash=geometry_hash,
                                        first_index=None if ordinal is None else ordinal * 3, index_count=count,
                                        component_ordinal=ordinal, metadata_entry=None)
        source = SkinningSource("blend.buf", layout[1], 4, layout[0], native_palette_hashes=hashes,
                                native_position_hashes=positions)
        return resolve_game_rig(binding, source, ids, set(), {}, merged_layout=merged_layout)

    # Each captured component holds only the slice of the stream palette it
    # used; a component of that stream skins with the whole captured palette.
    own = resolve("aaaaaaaa", 1, (0, 1, 2))
    assert own["bone_map"] == {"0": 5, "1": 6, "2": 7} and own["morph_binding"]["vertices"] == [0]
    # An exact range known only by its first index (no metadata count) finds the same
    # unique component; a contradicting count does not.
    assert resolve("aaaaaaaa", 1, (0, 1, 2), count=None)["bone_map"] == own["bone_map"]
    assert resolve("aaaaaaaa", 1, (0, 1, 2), count=4) is None
    # Another component's override drawing that stream uses the stream palette,
    # but its own morph reference describes different geometry.
    drawn_elsewhere = resolve("bbbbbbbb", 0, (0, 2))
    assert drawn_elsewhere["bone_map"] == {"0": 5, "1": 6, "2": 7} and drawn_elsewhere["morph_binding"] is None
    beyond = resolve("aaaaaaaa", 1, (0, 3))
    assert beyond["bone_map"] == own["bone_map"] and beyond["unmapped_bone_ids"] == [3]
    # Hashes naming two captured streams, or none the Asset captured (a patch-changed Blend
    # hash), prove nothing; the bound component's own palette binds with its own morph reference.
    for hashes in ((native, "22222222"), ("99999999",)):
        unproven = resolve("aaaaaaaa", 1, (0, 1, 2), hashes)
        assert unproven["bone_map"] == {"2": 7} and unproven["unmapped_bone_ids"] == [0, 1]
        assert unproven["morph_binding"]["vertices"] == [0]
    # A captured position hash may name the stream.
    # That position hash names stream 1, whose palette then binds; IDs it lacks stay at rest.
    other_stream = resolve("aaaaaaaa", 1, (0, 1, 2), ("99999999",), positions=("22222222",))
    assert other_stream["bone_map"] == {"0": 8} and other_stream["unmapped_bone_ids"] == [1, 2]
    assert other_stream["morph_binding"] is None
    assert resolve("aaaaaaaa", 1, (0, 1, 2), ("99999999",), positions=("11111111",))["bone_map"] == own["bone_map"]
    # A Blend hash the Asset knows for another stream is a conflict, not a patch change.
    assert resolve("aaaaaaaa", 1, (0, 1, 2), ("44444444", "99999999"), positions=("11111111",))["bone_map"] == {"2": 7}
    # A Blend also fed to streams the Asset never captured (level-of-detail copies) keeps the captured stream's
    # palette; every captured hash, position hashes included, must still name that stream.
    assert resolve("aaaaaaaa", 1, (0, 1, 2), (native, "99999999"))["bone_map"] == own["bone_map"]
    assert resolve("aaaaaaaa", 1, (0, 1, 2), (native, "99999999"), positions=("22222222",))["bone_map"] == {"2": 7}
    # Packed and rigid Blend layouts carry raw palette IDs of the same stream.
    for layout in (("wwmi_u8_4", 8), ("rigid_u32_1", 4)):
        assert resolve("aaaaaaaa", 1, (0, 1, 2), layout=layout)["bone_map"] == own["bone_map"]
    if asset_type == "GIMI":
        # Merged skeleton layouts are a ZZZ program; GIMI keeps the native stream palette.
        assert resolve("aaaaaaaa", 1, (0, 1, 2), merged_layout=(("44444444", 0, 4),))["bone_map"] == own["bone_map"]
    model["components"].append(component("aaaaaaaa", 2, 0, {"0": 9}))
    # A stream whose captured components disagree on a joint proves nothing; the component's own palette binds.
    assert resolve("aaaaaaaa", 1, (0,))["bone_map"] == {"2": 7}
    # A section without match_first_index names every component of its hash. Their one shared stream
    # binds the palette, but no single component's morph reference describes its geometry.
    model["components"].pop()
    wildcard = resolve("aaaaaaaa", None, (0, 1, 2), count=None)
    assert wildcard["bone_map"] == own["bone_map"] and wildcard["morph_binding"] is None
    # Components spread over several streams are not proven; the captured stream evidence still decides.
    model["components"].append(component("aaaaaaaa", 3, 1, {"0": 8}))
    assert resolve("aaaaaaaa", None, (0, 1, 2), count=None)["bone_map"] == own["bone_map"]


@pytest.mark.parametrize("status, range_status, first_index, asset_type, admitted", [
    ("exact", "exact", 3, "ZZMI", True),
    # A hash-Asset section without match_first_index has no range to prove.
    ("exact", "unknown", None, "ZZMI", True),
    ("exact", "unknown", None, "GIMI", True),
    ("exact", "unknown", 3, "ZZMI", False),
    ("exact", "unknown", None, "WWMI", False),
    ("exact", "ambiguous", None, "ZZMI", False),
    ("ambiguous", "unknown", None, "ZZMI", False),
])
def test_rig_admission_accepts_an_unknown_range_only_for_a_hash_asset_without_first_index(
        tmp_path, monkeypatch, status, range_status, first_index, asset_type, admitted):
    from app.assets import rig

    (tmp_path / "Asset").mkdir()
    (tmp_path / "Asset" / rig.RIG_FILENAME).write_text("{}")
    monkeypatch.setattr(rig, "validate_rig", lambda _raw: "rig")
    binding = SimpleNamespace(status=status, range_status=range_status, first_index=first_index,
                              asset_type=asset_type, root=str(tmp_path), asset="Asset")
    found = rig._admitted_rig(binding, {os.path.normcase(str(tmp_path))}, {})
    assert (found is not None) is admitted


ATTACHMENT = dict(weights=[.75, .25, 0, 0, 1, 0, 0, 0], slots=[1, 0, 0, 0, 0, 0, 0, 0], expression={"7": 1.0})


def test_attachment_palette_admits_only_the_assets_own_attachment_stream(tmp_path, monkeypatch):
    from app.assets import rig

    (tmp_path / "hash.json").write_text("{}")
    attached = dict(geometry_hash="cccccccc", component_ordinal=0, first_index=0, index_count=6, metadata_file="hash.json",
                    metadata_entry=0, bone_map={"0": 1, "1": 0}, attachment=ATTACHMENT,
                    vertex_sha256="a" * 64, index_sha256="b" * 64)
    skinned = {**attached, "geometry_hash": "dddddddd", "metadata_entry": 1}
    del skinned["attachment"]
    model = {"id": "rig", "version": 2, "bones": [], "skin_bindings": [], "components": [attached, skinned]}
    monkeypatch.setattr(rig, "_admitted_rig", lambda *_: (str(tmp_path), model))
    monkeypatch.setattr(rig, "_hash_metadata", lambda *_: {})

    def binding(geometry_hash, asset_type="GIMI"):
        return AssetComponentBinding(status="exact", asset_type=asset_type, root=str(tmp_path), metadata="hash.json",
                                     geometry_hash=geometry_hash, first_index=0, index_count=6, component_ordinal=0,
                                     metadata_entry=None)

    def resolve(geometry_hash, attachment, asset_type="GIMI", captured=True):
        source = SkinningSource("part.txt", 32, 4, "gimi_f32_u32_4",
                                bone_id_namespace=rig.ATTACHMENT_NAMESPACE if attachment else "model")
        return resolve_game_rig(binding(geometry_hash, asset_type), source, (0, 1), set(), {}, captured_palette=captured)

    assert rig.game_attachment(binding("cccccccc"), set(), {}) == ATTACHMENT
    assert rig.game_attachment(binding("dddddddd"), set(), {}) is None
    assert rig.game_attachment(binding("cccccccc", "ZZMI"), set(), {}) is None
    resolved = resolve("cccccccc", True)
    assert resolved["bone_map"] == {"0": 1, "1": 0}
    assert resolved["morph_binding"] == dict(vertex_sha256="a" * 64, index_sha256="b" * 64)
    # Attachment weights never bind a skinned palette, a mod draw or another game;
    # captured Blend weights never bind an attachment palette.
    assert resolve("dddddddd", True) is None
    assert resolve("cccccccc", True, captured=False) is None
    assert resolve("cccccccc", True, asset_type="ZZMI") is None
    assert resolve("cccccccc", False) is None
    assert resolve("dddddddd", False)["bone_map"] == {"0": 1, "1": 0}


def test_alternate_passes_sharing_an_index_range_are_told_apart_by_metadata_entry(tmp_path, monkeypatch):
    from app.assets import rig

    (tmp_path / "hash.json").write_text("{}")
    bones = [{"name": "Root", "parent": -1, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
             {"name": "Joint01", "parent": 0, "translation": [0, 1, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]}]
    alternate = {**ATTACHMENT, "expression": {"8": 1.0}}
    first = dict(geometry_hash="cccccccc", component_ordinal=0, first_index=0, index_count=6, metadata_file="hash.json",
                 metadata_entry=0, bone_map={"0": 1, "1": 0}, attachment=ATTACHMENT,
                 vertex_sha256="a" * 64, index_sha256="b" * 64)
    second = {**first, "metadata_entry": 1, "attachment": alternate, "vertex_sha256": "c" * 64}
    raw = dict(format="mod-viewer-rig", version=2, coordinate_space="asset", bones=bones, skin_bindings=[],
               components=[first, second])
    model = validate_rig(raw)
    with pytest.raises(ValueError, match="Duplicate rig palette"):
        validate_rig({**raw, "components": [first, {**second, "metadata_entry": 0}]})
    # The same range captured in a separate hash.json file is a distinct palette.
    twin = {**second, "metadata_entry": 0, "metadata_file": "other/hash.json"}
    assert len(validate_rig({**raw, "components": [first, twin]})["components"]) == 2
    monkeypatch.setattr(rig, "_admitted_rig", lambda *_: (str(tmp_path), model))
    monkeypatch.setattr(rig, "_hash_metadata", lambda *_: {})

    def binding(entry):
        return AssetComponentBinding(status="exact", asset_type="GIMI", root=str(tmp_path), metadata="hash.json",
                                     geometry_hash="cccccccc", first_index=0, index_count=6, component_ordinal=0,
                                     metadata_entry=entry)

    assert rig.game_attachment(binding(0), set(), {}) == ATTACHMENT
    assert rig.game_attachment(binding(1), set(), {}) == alternate
    # A mod draw cannot name the pass, so the shared range stays unbound.
    assert rig.game_attachment(binding(None), set(), {}) is None
    # Captures of one shared range in separate files are chosen by the binding's own file.
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "hash.json").write_text("{}")
    twin = {**twin, "attachment": alternate}
    twins = validate_rig({**raw, "components": [first, twin]})
    monkeypatch.setattr(rig, "_admitted_rig", lambda *_: (str(tmp_path), twins))
    other = AssetComponentBinding(status="exact", asset_type="GIMI", root=str(tmp_path), metadata="other/hash.json",
                                  geometry_hash="cccccccc", first_index=0, index_count=6, component_ordinal=0,
                                  metadata_entry=0)
    assert rig.game_attachment(binding(0), set(), {}) == ATTACHMENT
    assert rig.game_attachment(other, set(), {}) == alternate


@pytest.mark.parametrize("change", [
    dict(weights=[.75, .25, 0, 0, .5, 0, 0, 0]), dict(weights=[.75, .25, 0, 0, 1, 0, 0]),
    dict(slots=[2, 0, 0, 0, 0, 0, 0, 0]), dict(weights=[1.5, -.5, 0, 0, 1, 0, 0, 0]),
    dict(expression={"name": 1.0}), dict(expression={"7": float("nan")}), dict(extra=1)])
def test_rig_rejects_invalid_attachment_palettes(change):
    bones = [{"name": "Root", "parent": -1, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
             {"name": "Joint01", "parent": 0, "translation": [0, 1, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]}]
    component = dict(geometry_hash="cccccccc", component_ordinal=0, first_index=0, index_count=6,
                     bone_map={"0": 1, "1": 0}, vertex_sha256="a" * 64, index_sha256="b" * 64)
    raw = dict(format="mod-viewer-rig", version=2, coordinate_space="asset", bones=bones, skin_bindings=[],
               components=[{**component, "attachment": ATTACHMENT}])
    assert validate_rig(raw)["components"][0]["attachment"] == ATTACHMENT
    raw["components"] = [{**component, "attachment": {**ATTACHMENT, **change}}]
    with pytest.raises(ValueError):
        validate_rig(raw)
