"""Packed material interpretation regressions."""

import pytest

from core.materials.game_profile import GameDetection
from core.materials.profiles import (ChannelRef, MaterialInterpretation,
                                    material_profile_for)


def test_zzz_uses_light_map_g_for_metalness_and_material_map_b_for_specular():
    profile = material_profile_for("zzz", "zzmi")

    assert profile.id == "zzz:zzmi"
    assert profile.metalness == ChannelRef("light_map", "g")
    assert profile.specular == ChannelRef("material_map", "b")
    assert profile.material_id == ChannelRef("material_map", "r")
    assert profile.shadow_mask is None
    assert profile.emission_source is None
    assert profile.direct_shadow_model == "toon_ndotl"
    metadata = profile.to_metadata()
    assert metadata["direct_shadow_model"] == "toon_ndotl"
    assert metadata["normal_source"] == "normal_map"
    assert metadata["normal_xy"] == ["r", "g"]


def test_genshin_uses_light_map_r_response_and_g_toon_shadow():
    profile = material_profile_for("genshin", "gimi")

    assert profile.id == "genshin:gimi"
    assert profile.emission_source is None
    assert profile.shadow_mask == ChannelRef("light_map", "g")
    assert profile.material_id == ChannelRef("light_map", "a")
    assert profile.material_id_decoder == "five_region_scalar"
    assert profile.metalness == ChannelRef("light_map", "r")
    assert profile.specular == ChannelRef("light_map", "r")
    assert profile.specular_area == ChannelRef("light_map", "b")
    assert profile.direct_shadow_model == "toon_shadow_mask"
    metadata = profile.to_metadata()
    assert metadata["direct_shadow_model"] == "toon_shadow_mask"
    assert metadata["normal_source"] == "normal_map"
    assert metadata["normal_xy"] == ["r", "g"]


def test_material_profile_accepts_known_toon_models_and_rejects_unknown():
    for model in ("toon_ndotl", "toon_shadow_mask", "classified_shadow"):
        profile = MaterialInterpretation(
            id="test", game="test", texture_api="test",
            direct_shadow_model=model)
        assert profile.direct_shadow_model == model

    with pytest.raises(ValueError, match="Unknown direct shadow model"):
        MaterialInterpretation(
            id="test", game="test", texture_api="test",
            direct_shadow_model="random_unknown_model")


def test_material_profile_kind_falls_back_to_stable_base_profile():
    assert material_profile_for("genshin", "gimi", "unknown").id == "genshin:gimi"
    assert material_profile_for("genshin", "gimi", "body").id == "genshin:gimi"
    assert material_profile_for("genshin", "gimi", "face").id == "genshin:gimi"
    assert material_profile_for("zzz", "zzmi", "hair").id == "zzz:zzmi"
    assert material_profile_for("not-a-game", "unknown", "body").id == "none"


def test_material_profile_accepts_complete_detection_without_guessing_unknown_api():
    detection = GameDetection(
        game="zzz", runtime="zzmi", texture_api="unknown",
        confidence="high", scores={})

    profile = material_profile_for(detection)

    assert profile.id == "none"
    assert profile.game == "zzz"
    assert profile.texture_api == "unknown"










