import json

import pytest

from app.assets import index as asset_index
from app.settings import paths

CHARACTERS = [{"id": "synthetic_a", "meshes": ["Client/Content/Characters/Player/synthetic_a/skin"]}]


def _isolate_config(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"version": 1, "modFolders": []}), encoding="utf-8")
    monkeypatch.setattr(paths, "config_path", lambda: str(config))
    root = tmp_path / "assets"
    root.mkdir()
    return str(root)






@pytest.mark.parametrize("characters", [
    "synthetic",
    ["synthetic"],
    [{"id": "", "meshes": ["m"]}],
    [{"id": "x" * 201, "meshes": ["m"]}],
    [{"meshes": ["m"]}],
    [{"id": "a", "meshes": []}],
    [{"id": "a", "meshes": [1]}],
    [{"id": "a", "meshes": ["m"] * 65}],
    [{"id": "a", "meshes": ["m"]}] * 2001,
])
def test_invalid_character_lists_are_rejected_before_saving(tmp_path, monkeypatch, characters):
    root = _isolate_config(tmp_path, monkeypatch)

    with pytest.raises(asset_index.AssetIndexError):
        asset_index.build_index("NTE", root, allow_empty=True, characters=characters)
    assert asset_index.index_status("NTE", root) == {"status": "missing"}


