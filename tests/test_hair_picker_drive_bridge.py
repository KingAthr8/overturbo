"""Tests for the Hair Picker -> Google Drive Core-15 export bridge."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.hair_picker.server import export_core15_to_drive


def test_export_core15_to_drive_copies_only_core15_and_cleans_stale(tmp_path):
    # Fake SSOT club players dir
    club_players = tmp_path / "leagues" / "bundesliga" / "test_fc" / "configs" / "players"
    club_players.mkdir(parents=True)
    (club_players / "keeper.json").write_text(
        json.dumps({"player_id": "keeper", "role": "gk", "render_tier": "core_15"}),
        encoding="utf-8",
    )
    (club_players / "striker.json").write_text(
        json.dumps({"player_id": "striker", "role": "outfield", "render_tier": "core_15"}),
        encoding="utf-8",
    )
    (club_players / "bench.json").write_text(
        json.dumps({"player_id": "bench", "role": "outfield", "render_tier": ""}),
        encoding="utf-8",
    )

    # Fake Drive Overturbo_Input with a stale json in test_fc/
    drive_in = tmp_path / "Overturbo_Input"
    stale_dir = drive_in / "test_fc"
    stale_dir.mkdir(parents=True)
    (stale_dir / "old_player.json").write_text("{}", encoding="utf-8")

    res = export_core15_to_drive(
        club_id="test_fc",
        drive_input_dir=drive_in,
        project_root=tmp_path,
        clean_existing=True,
    )

    assert res["status"] == "ok"
    assert res["count"] == 2
    assert res["gk_count"] == 1
    assert res["outfield_count"] == 1
    assert res["removed_stale"] == 1
    assert sorted(p.name for p in stale_dir.glob("*.json")) == ["keeper.json", "striker.json"]


def test_export_core15_rejects_invalid_club_and_missing_drive(tmp_path):
    with pytest.raises(ValueError):
        export_core15_to_drive("../evil", drive_input_dir=tmp_path, project_root=tmp_path)

    with pytest.raises(FileNotFoundError):
        export_core15_to_drive("test_fc", drive_input_dir=tmp_path / "nonexistent", project_root=tmp_path)


def test_hair_picker_ui_wires_drive_export_button():
    html = (PROJECT_ROOT / "tools" / "hair_picker" / "index.html").read_text(encoding="utf-8")
    srv = (PROJECT_ROOT / "tools" / "hair_picker" / "server.py").read_text(encoding="utf-8")
    assert 'id="exportCore15Btn"' in html
    assert "exportCore15ToDrive()" in html
    assert '"/api/club/export_core15"' in html
    assert 'if path == "/api/club/export_core15":' in srv
