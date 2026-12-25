"""Focused headless regression tests for Phase 4 fixes:
- StatsBomb connector: from_counter, head body_part, match_id path-traversal guard
- Sportmonks connector: safe None filtering/fallback in _build_team_lineup
- Event ingest: slide_tackle action override & path-segment sanitization
- Audio SFX: gk_glove_catch custom audio slot mapping
- Goal review assets: leagues/<league>/<club>/configs/club.json SSOT resolution
- API main: SQLiteJobStore WAL/closing, GET /api/v1/actions excludes _archived,
  C-14 sub-render error propagation, /api/v1/colab/export path-traversal guard
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.core.audio_sfx import CUE_TO_CUSTOM_SLOT, resolve_audio_asset_path
from pipeline.core.event_ingest import (
    _discover_ready_team_players,
    _load_club_roster_dict,
    _sanitize_path_segment,
    convert_match_event_to_playbook,
    MatchEventPayload,
)
from pipeline.core.goal_review_assets import _find_club_json
from pipeline.core.sportmonks_connector import _build_team_lineup
from pipeline.core.statsbomb_connector import StatsBombConnector


def test_statsbomb_counter_head_and_match_id_sanitization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    conn = StatsBombConnector(project_root=tmp_path)
    events = [
        {
            "id": "shot-1",
            "minute": 42,
            "second": 10,
            "period": 1,
            "type": {"name": "Shot"},
            "play_pattern": {"name": "From Counter"},
            "team": {"name": "FC Bayern Munich"},
            "player": {"name": "Harry Kane"},
            "location": [108.0, 40.0],
            "shot": {
                "outcome": {"name": "Goal"},
                "type": {"name": "Open Play"},
                "body_part": {"name": "Head"},
                "end_location": [120.0, 38.5, 1.8],
            },
        }
    ]
    # load_match_with_360 must reject path-traversal match_ids upfront
    with pytest.raises(ValueError):
        conn.load_match_with_360("../../evil/123")

    monkeypatch.setattr(conn, "load_match_with_360", lambda mid, force_refresh=False: (events, {}))
    seqs = conn.extract_goal_sequences(match_id="../../evil/123")
    assert len(seqs) == 1
    seq = seqs[0]
    assert seq["play_pattern"] == "from_counter"
    assert seq["body_part"] == "head"

    # Must validate cleanly against MatchEventPayload (no Pydantic ValidationError)
    payload = conn.build_match_event_payload(seq)
    assert payload.play_pattern == "from_counter"
    assert payload.body_part == "head"

    exported = conn.export_scenario_json(seq)
    scenarios_dir = (tmp_path / "config" / "scenarios").resolve()
    assert scenarios_dir in exported.resolve().parents
    assert ".." not in exported.name


def test_sportmonks_build_team_lineup_handles_none_mapper_results():
    class _BrokenMapper:
        def resolve(self, **kwargs):
            return None, None

        def pick_starting_gk(self):
            return None, None

        def pick_default_outfielder(self, exclude_sprites=None):
            return None, None

    lineups = [
        {"team_id": 1, "type_id": 11, "position_id": 24, "formation_position": 1, "player_id": 101, "player_name": "GK"},
        {"team_id": 1, "type_id": 11, "position_id": 25, "formation_position": 2, "player_id": 102, "player_name": "DF"},
    ]
    tl, overrides = _build_team_lineup(1, "4-2-3-1", lineups, _BrokenMapper())
    assert tl.gk == "default_gk"
    assert len(tl.players) == 10
    assert all(isinstance(p, str) and p for p in tl.players)
    assert overrides == {}


def test_event_ingest_slide_tackle_and_path_sanitization():
    assert _sanitize_path_segment("../etc/passwd") == ""
    assert _sanitize_path_segment("bayern/home") == ""
    assert _sanitize_path_segment("bayern_muenchen") == "bayern_muenchen"
    assert _load_club_roster_dict("../evil", ROOT) == {}
    ready_bad = _discover_ready_team_players("../evil", ROOT)
    assert ready_bad["has_rendered_pool"] is False
    assert ready_bad["outfield"] == []
    assert ready_bad["gk"] == []

    # Verify tackle step uses canonical 'slide_tackle' instead of stale 'slide_tackle_r'
    payload = MatchEventPayload(
        event_id="tackle_test_1",
        event_type="tackle",
        coord_system="logical_meters",
        start_x=15.0,
        start_y=5.0,
        end_x=35.0,
        end_y=2.0,
        outcome="won",
        home_team="bayern_muenchen",
        away_team="borussia_dortmund",
        attacking_team="bayern_muenchen",
        defending_team="borussia_dortmund",
        shooter_id="kane",
        passer_id="kimmich",
        goalkeeper_id="kobel",
        defender_id="schlotterbeck",
        view="side_view",
    )
    pb = convert_match_event_to_playbook(payload)
    pb_dict = pb.model_dump() if hasattr(pb, "model_dump") else pb
    steps = pb_dict.get("steps") or pb_dict.get("sequence") or []
    tackle_steps = [s for s in steps if isinstance(s, dict) and s.get("step_type") == "tackle"]
    assert tackle_steps, f"Expected at least one tackle step in {steps!r}"
    assert all(s.get("action_override") == "slide_tackle" for s in tackle_steps)


def test_audio_sfx_gk_glove_catch_custom_slot(tmp_path: Path):
    assert "gk_glove_catch" in CUE_TO_CUSTOM_SLOT
    assert CUE_TO_CUSTOM_SLOT["gk_glove_catch"][0] == "gk_catch"

    custom_dir = tmp_path / "assets" / "audio" / "custom"
    custom_dir.mkdir(parents=True)
    custom_wav = custom_dir / "gk_catch.wav"
    custom_wav.write_bytes(b"RIFF" + b"\x00" * 40)

    resolved, is_custom = resolve_audio_asset_path(
        "gk_glove_catch", "assets/sfx/gk_glove_catch.wav", project_root=tmp_path
    )
    assert is_custom is True
    assert resolved == custom_wav.resolve()


def test_goal_review_assets_prefers_leagues_configs_club_json(tmp_path: Path):
    ssot = tmp_path / "leagues" / "bundesliga" / "vfb_stuttgart" / "configs" / "club.json"
    ssot.parent.mkdir(parents=True)
    ssot.write_text(json.dumps({"stadium_colors": {"primary": "#E32219", "secondary": "#FFFFFF"}}), encoding="utf-8")

    legacy = tmp_path / "config" / "clubs" / "vfb_stuttgart.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"stadium_colors": {"primary": "#000000", "secondary": "#111111"}}), encoding="utf-8")

    found = _find_club_json("vfb_stuttgart", tmp_path)
    assert found == ssot
    assert _find_club_json("../vfb_stuttgart", tmp_path) is None


def test_api_sqlite_wal_actions_filter_colab_traversal_and_c14(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import api.main as api_main

    # 1. SQLiteJobStore WAL + closing smoke
    store = api_main.SQLiteJobStore(tmp_path / "jobs.db")
    store["j1"] = {"status": "ok"}
    assert store["j1"] == {"status": "ok"}
    assert "j1" in store
    with sqlite3.connect(tmp_path / "jobs.db") as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

    # 2. C-14: run_batch_build_pipeline must NOT report success if sub-render sets status='error'
    test_store = api_main.SQLiteJobStore(tmp_path / "batch_jobs.db")
    monkeypatch.setattr(api_main, "JOB_STORE", test_store)

    async def _fake_failing_build(timeline, sub_job_id, parent_job_id=None, pb_type="unknown", face_mode=None, timing_out=None):
        target_id = parent_job_id or sub_job_id
        test_store[target_id] = {"status": "error", "detail": "synthetic render crash"}

    monkeypatch.setattr(api_main, "run_build_pipeline", _fake_failing_build)
    asyncio.run(api_main.run_batch_build_pipeline([{"world": {"view_id": "front_view"}}], "batch_1"))
    assert test_store["batch_1"]["status"] == "error"
    assert "synthetic render crash" in test_store["batch_1"]["detail"]

    # 3. GET /api/v1/actions excludes _archived/ and /api/v1/colab/export rejects traversal
    resp_actions = asyncio.run(api_main.get_actions())
    action_ids = set(resp_actions.get("actions", []))
    assert action_ids
    # Archived action JSONs must not leak into the API listing
    archived_dir = ROOT / "config" / "actions" / "_archived"
    if archived_dir.is_dir():
        archived_stems = {p.stem for p in archived_dir.rglob("*.json")}
        assert action_ids.isdisjoint(archived_stems)
        assert "_archived" not in resp_actions.get("categorized", {})

    with pytest.raises(HTTPException) as exc_dir:
        asyncio.run(
            api_main.export_playbook_to_colab(
                {"playbook_type": "open_play", "target_dir": "../escape"}
            )
        )
    assert exc_dir.value.status_code == 400

    with pytest.raises(HTTPException) as exc_pid:
        asyncio.run(
            api_main.export_playbook_to_colab(
                {
                    "playbook_type": "prerender",
                    "club_id": "bayern_muenchen",
                    "player_ids": ["../../evil"],
                    "target_dir": str(tmp_path),
                }
            )
        )
    assert exc_pid.value.status_code == 400
