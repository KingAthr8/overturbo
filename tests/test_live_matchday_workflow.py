import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from api.routes_live_watcher import (
    InboxImportJsonRequest,
    InboxRenderRequest,
    get_live_watcher_status,
    get_live_watcher_inbox_item,
    get_matchday_ssot,
    import_live_watcher_inbox_json,
    override_inbox_item,
    render_inbox_item,
    save_matchday_ssot_endpoint,
    set_live_watcher,
)
from pipeline.core.commentary_director import build_commentary_script
from pipeline.core.director_overrides import (
    DirectorOverrideRequest,
    apply_director_overrides,
    build_director_override_playbook,
    parse_action_formula,
)
from pipeline.core.live_watcher import LiveMatchdayWatcher
from pipeline.core.matchday_ssot import (
    auto_resolve_kits_for_fixture,
    clamp_player_to_cached_roster,
    get_cached_club_players,
    get_locally_cached_clubs,
    load_matchday_ssot,
    record_fixture_goal,
    resolve_fixture_context,
    sanitize_lineup_to_cached,
    save_matchday_ssot,
)
from pipeline.core.sportmonks_connector import sportmonks_fixture_to_goal_records


def test_matchday_ssot_save_load_kits_and_chronological_score(tmp_path):
    # Kit clash check against real repo club configs (e.g. Bayern red vs Leverkusen red/black or Mainz red vs Freiburg red)
    kit_res = auto_resolve_kits_for_fixture("mainz_05", "sc_freiburg", project_root=ROOT)
    assert kit_res["home_kit"] == "home"
    assert kit_res["clash"] is True
    assert kit_res["away_kit"] in ("home", "away")

    ssot = {
        "matchday": 14,
        "season_id": 28321,
        "round_id": 409199,
        "fixtures": [
            {
                "fixture_id": 555001,
                "kickoff": "2026-12-19T14:30:00Z",
                "stadium": "BayArena",
                "home": {
                    "club": "bayer_leverkusen",
                    "name": "Bayer 04 Leverkusen",
                    "kit": "home",
                    "gk_kit": "gk_home",
                    "lineup": ["flekken", "tapsoba", "garcia", "schick"],
                },
                "away": {
                    "club": "werder_bremen",
                    "name": "SV Werder Bremen",
                    "kit": "away",
                    "gk_kit": "gk_home",
                    "lineup": ["hein", "friedl", "fullkrug"],
                },
                "goals": [],
            }
        ],
    }
    saved = save_matchday_ssot(ssot, project_root=tmp_path)
    assert saved.name == "md_14.json"
    loaded = load_matchday_ssot(project_root=tmp_path)
    assert loaded["matchday"] == 14

    # Record Goal 1 (Home) and Goal 2 (Away) chronologically
    r1 = record_fixture_goal(555001, "home", "12'", "schick", project_root=tmp_path)
    assert (r1["before_home"], r1["before_away"]) == (0, 0)
    assert (r1["after_home"], r1["after_away"]) == (1, 0)

    r2 = record_fixture_goal(555001, "away", "44'", "fullkrug", project_root=tmp_path)
    assert (r2["before_home"], r2["before_away"]) == (1, 0)
    assert (r2["after_home"], r2["after_away"]) == (1, 1)

    # Resolve context before Goal 2 -> must return 1:0, BayArena, away kit = "away"
    ctx_g2 = resolve_fixture_context(555001, project_root=tmp_path, goal_index=2)
    assert ctx_g2["stadium"] == "BayArena"
    assert ctx_g2["home_kit"] == "home"
    assert ctx_g2["away_kit"] == "away"
    assert (ctx_g2["score_home"], ctx_g2["score_away"]) == (1, 0)
    assert "garcia" in ctx_g2["home_lineup"]


def test_sportmonks_context_boost_extracts_pre_events_and_hint():
    fake_fx = {
        "id": 777001,
        "name": "Bayer 04 Leverkusen vs SV Werder Bremen",
        "participants": [
            {"id": 100, "name": "Bayer 04 Leverkusen", "meta": {"location": "home"}},
            {"id": 200, "name": "SV Werder Bremen", "meta": {"location": "away"}},
        ],
        "events": [
            {
                "id": 1,
                "participant_id": 100,
                "minute": 64,
                "sort_order": 1,
                "type_id": 100,
                "type": {"code": "freekick", "name": "Free Kick"},
                "player_name": "Aleix Garcia",
            },
            {
                "id": 2,
                "participant_id": 100,
                "minute": 65,
                "sort_order": 2,
                "type_id": 14,
                "type": {"code": "goal", "name": "Goal"},
                "player_name": "Patrik Schick",
                "related_player_name": "Aleix Garcia",
                "result": "1-0",
            },
        ],
        "comments": [
            {"minute": 65, "comment": "Goal! Patrik Schick volley from the centre of the box to the top right corner."}
        ],
        "lineups": [],
    }
    recs = sportmonks_fixture_to_goal_records(fake_fx, project_root=ROOT)
    assert len(recs) == 1
    rec = recs[0]
    assert len(rec["pre_events"]) == 1
    assert rec["pre_events"][0]["code"] == "freekick"
    assert "Free Kick" in rec["context_hint"]
    assert "Ticker:" in rec["context_hint"]


def test_sportmonks_roster_name_wins_over_conflicting_id_without_assist_or_rebound():
    fake_fx = {
        "id": 777002,
        "name": "1. FSV Mainz 05 vs SC Freiburg",
        "participants": [
            {"id": 10, "name": "1. FSV Mainz 05", "meta": {"location": "home"}},
            {"id": 20, "name": "SC Freiburg", "meta": {"location": "away"}},
        ],
        "lineups": [
            {
                "team_id": 10,
                "player_id": 100,
                "type_id": 11,
                "position_id": 25,
                "formation_field": "2:1",
                "player_name": "Hollerbach",
            },
            {
                "team_id": 10,
                "player_id": 101,
                "type_id": 11,
                "position_id": 25,
                "formation_field": "3:1",
                "player_name": "Ransford Königsdörffer",
            },
        ],
        "events": [
            {
                "id": 28,
                "participant_id": 10,
                "type_id": 14,
                "type": {"code": "goal", "name": "Goal"},
                "player_id": 100,
                "player_name": "Ransford Königsdörffer",
                "related_player_id": None,
                "related_player_name": None,
                "result": "1-0",
                "info": "Right foot shot",
                "minute": 28,
                "sort_order": 1,
            }
        ],
        "comments": [
            {
                "id": 1,
                "minute": 27,
                "order": 1,
                "is_goal": False,
                "comment": "Attempt saved. Igor Matanovic from Mainz has a shot on goal.",
            },
            {
                "id": 2,
                "minute": 27,
                "order": 2,
                "is_goal": False,
                "comment": "Mainz continue forward with a pass.",
            },
            {
                "id": 3,
                "minute": 28,
                "order": 3,
                "is_goal": True,
                "comment": "Goal! Ransford Königsdörffer scores for Mainz.",
            }
        ],
    }

    record = sportmonks_fixture_to_goal_records(fake_fx, project_root=ROOT)[0]
    event = record["event_payload"]

    assert event.shooter_id == "koenigsdoerffer"
    assert event.passer_id is None
    assert event.is_rebound is False
    assert event.initial_shooter_id is None
    assert event.player_display_overrides["koenigsdoerffer"]["name"] == "Ransford Königsdörffer"
    assert event.player_display_overrides.get("hollerbach", {}).get("name") != "Ransford Königsdörffer"
    assert "igor matanovic" not in str(event.player_display_overrides).lower()
    assert any("conflicts with event name" in warning for warning in record["ingest_warnings"])

    fake_fx["comments"] = [
        {
            "id": 4,
            "minute": 27,
            "order": 4,
            "is_goal": False,
            "comment": "Attempt saved. Igor Matanovic from Mainz has a left-footed shot.",
        },
        {
            "id": 5,
            "minute": 28,
            "order": 5,
            "is_goal": True,
            "comment": "Goal! Ransford Königsdörffer scores for Mainz.",
        },
    ]
    record_with_unknown_rebound_shooter = sportmonks_fixture_to_goal_records(fake_fx, project_root=ROOT)[0]
    rebound_event = record_with_unknown_rebound_shooter["event_payload"]

    assert rebound_event.is_rebound is True
    assert rebound_event.initial_shooter_id is None
    assert "igor matanovic" not in str(rebound_event.player_display_overrides).lower()
    assert any("Igor Matanovic" in warning for warning in record_with_unknown_rebound_shooter["ingest_warnings"])


def test_default_director_overrides_preserve_source_assist_and_rebound():
    base_event = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "shooter_id": "koenigsdoerffer",
        "passer_id": "posch",
        "is_rebound": True,
        "initial_shooter_id": "burkardt",
        "initial_shot_outcome": "gk_block",
        "finish_type": "header",
        "body_part": "head",
        "target": "goal_left_corner",
    }

    unchanged = apply_director_overrides(base_event, DirectorOverrideRequest())

    assert unchanged["passer_id"] == "posch"
    assert unchanged["is_rebound"] is True
    assert unchanged["initial_shooter_id"] == "burkardt"
    assert unchanged["initial_shot_outcome"] == "gk_block"
    assert unchanged["finish_type"] == "header"
    assert unchanged["body_part"] == "head"
    assert unchanged["target"] == "goal_left_corner"


def test_director_overrides_header_layoff_volley_traumtor_and_commentary_zero_credits(monkeypatch):
    monkeypatch.delenv("OVERTURBO_COMMENTARY_PERSONA", raising=False)
    base_ev = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "home_team": "bayer_leverkusen",
        "away_team": "werder_bremen",
        "attacking_team": "bayer_leverkusen",
        "defending_team": "werder_bremen",
        "shooter_id": "schick",
        "goalkeeper_id": "hein",
        "minute": "71",
        "score_home": 1,
        "score_away": 1,
        "run_mode": "competitive_mode",
    }
    ov = DirectorOverrideRequest(
        scene_origin="long_freekick_layoff",
        assist_type="header_layoff",
        assist_side="left",
        passer_id="garcia",
        finish_type="volley",
        target_grid="top_right",
        commentary_note="Langer Freistoß, Kopfball-Ablage auf den Volley",
        commentary_energy="traumtor",
    )
    ev_out, pb = build_director_override_playbook(
        base_ev,
        ov,
        fixture_ctx={"home_kit": "home", "away_kit": "away", "stadium": "BayArena"},
        project_root=ROOT,
    )
    assert pb["playbook_type"] == "open_play"
    assert pb["away_kit"] == "away"
    assert pb["target"] == "goal_right_corner"
    steps = pb["steps"]
    assert len(steps) == 3
    assert steps[1]["step_type"] == "pass"
    assert steps[1]["actor"] == "garcia"
    assert steps[1]["pass_style"] == "cross"
    assert steps[2]["step_type"] == "finish"
    assert steps[2]["finish_type"] == "volley"

    # Commentary director must incorporate director note & Traumtor energy with 0 ElevenLabs calls
    fake_tl = {
        "render": {"match_context": pb["match_context"], "playbook_type": "open_play"},
        "goal_event": {
            "is_goal": True,
            "t_goal": 3.4,
            "scoring_player": "schick",
            "scoring_team": "bayer_leverkusen",
            "distance_m": 11.0,
            "target": "goal_right_corner",
        },
        "entities": [{"entity_id": "player_gk", "player_id": "hein"}],
    }
    script = build_commentary_script(fake_tl, playbook=pb, project_root=ROOT)
    assert "Kopfball-Ablage auf den Volley" in (script["setup_beat"] or "")
    assert "TRAUMTOR" in script["goal_beat"].upper()
    assert script["director_energy"] == "traumtor"

    # Own-goal + last_minute check
    ov_og = DirectorOverrideRequest(
        scene_origin="own_goal",
        assist_type="high_cross",
        assist_side="right",
        finish_type="tap_in",
        target_grid="bottom_left",
        commentary_energy="last_minute",
    )
    _, pb_og = build_director_override_playbook(base_ev, ov_og, project_root=ROOT)
    assert pb_og["is_own_goal"] is True
    fake_tl_og = {
        "render": {"match_context": pb_og["match_context"], "playbook_type": "open_play"},
        "goal_event": {"is_goal": True, "t_goal": 2.4, "scoring_player": "schick", "scoring_team": "bayer_leverkusen", "distance_m": 6.0},
        "entities": [{"entity_id": "player_gk", "player_id": "hein"}],
    }
    sc_og = build_commentary_script(fake_tl_og, playbook=pb_og, project_root=ROOT)
    assert "EIGENTOR" in sc_og["goal_beat"].upper()


def test_commentary_overrides_survive_open_play_model_dump():
    from pipeline.playbook_models import OpenPlayPlaybook

    note = "Kopfball-Ablage auf den Volley"
    payload = {
        "playbook_type": "open_play",
        "commentary_note": note,
        "commentary_energy": "traumtor",
        "match_context": {
            "home_team": "bayer_leverkusen",
            "away_team": "werder_bremen",
            "home_score": 1,
            "away_score": 1,
            "time_str": "71:00",
            "commentary_note": note,
            "commentary_energy": "traumtor",
        },
    }

    dumped = OpenPlayPlaybook.model_validate(payload).model_dump()

    assert dumped["commentary_note"] == note
    assert dumped["commentary_energy"] == "traumtor"
    assert dumped["match_context"]["commentary_note"] == note
    assert dumped["match_context"]["commentary_energy"] == "traumtor"


def test_live_watcher_routes_matchday_override_and_silent_preview_zero_credits(tmp_path):
    captured_pb = {}

    def fake_render(pb, out_mp4):
        captured_pb["pb"] = pb
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"FAKE_MP4")
        return out_mp4

    watcher = LiveMatchdayWatcher(project_root=ROOT, state_file=tmp_path / "watcher_state.json", render_fn=fake_render)
    # Redirect matchdays dir by setting project_root? Keep ROOT for configs, test matchday route directly on isolated tmp watcher
    # Create one hydrated inbox item directly
    watcher.inbox["goal_01"] = {
        "item_id": "goal_01",
        "goal_key": "555001:1",
        "fixture_id": 555001,
        "match_name": "Bayer 04 Leverkusen vs SV Werder Bremen",
        "home_name": "Bayer 04 Leverkusen",
        "away_name": "SV Werder Bremen",
        "minute": "71'",
        "scorer_name": "Patrik Schick",
        "scoring_team_name": "Bayer 04 Leverkusen",
        "scoring_side": "home",
        "score_before": "1:1",
        "score_after": "2:1",
        "status": "READY",
        "first_seen_ts": 1000.0,
        "updated_ts": 1000.0,
        "playbook_type": "open_play",
        "hydration": {
            "fixture_id": 555001,
            "index": 1,
            "event_payload": {
                "event_type": "open_play",
                "play_pattern": "regular_play",
                "home_team": "bayer_leverkusen",
                "away_team": "werder_bremen",
                "attacking_team": "bayer_leverkusen",
                "defending_team": "werder_bremen",
                "shooter_id": "schick",
                "goalkeeper_id": "hein",
                "minute": "71",
                "score_home": 1,
                "score_away": 1,
                "run_mode": "competitive_mode",
            },
            "playbook": {"playbook_type": "open_play"},
        },
    }

    set_live_watcher(watcher)
    try:
        # 1. Apply 5-control override via router handler
        ov_req = DirectorOverrideRequest(
            scene_origin="counter",
            assist_type="through_ball",
            assist_side="right",
            passer_id="garcia",
            finish_type="power",
            target_grid="bottom_right",
            commentary_note="Konter ueber rechts",
            commentary_energy="last_minute",
        )
        ov_data = asyncio.run(override_inbox_item("goal_01", ov_req))
        assert ov_data["ok"] is True
        assert ov_data["playbook"]["target"] == "goal_right_down"
        assert len(ov_data["steps_summary"]) == 3

        # 2. Render silent preview (0 credits!) via router handler
        ren_data = asyncio.run(render_inbox_item("goal_01", InboxRenderRequest(silent_preview=True)))
        assert ren_data["ok"] is True
        assert ren_data["silent_preview"] is True
        assert ren_data["tts_provider"] == "none"
        assert ren_data["tts_credits"] == 0
        assert captured_pb["pb"]["commentary_enabled"] is False
        assert captured_pb["pb"]["tts_provider"] == "none"
    finally:
        set_live_watcher(None)


def test_override_route_returns_persisted_tracks_and_formula_warnings(tmp_path):
    watcher = LiveMatchdayWatcher(project_root=ROOT, state_file=tmp_path / "override_state.json")
    watcher.inbox["goal_cross"] = {
        "item_id": "goal_cross",
        "goal_key": "555002:1",
        "fixture_id": 555002,
        "match_name": "Bayer 04 Leverkusen vs SV Werder Bremen",
        "home_name": "Bayer 04 Leverkusen",
        "away_name": "SV Werder Bremen",
        "minute": "38'",
        "scorer_name": "Patrik Schick",
        "scoring_team_name": "Bayer 04 Leverkusen",
        "scoring_side": "home",
        "score_before": "0:0",
        "score_after": "1:0",
        "status": "READY",
        "first_seen_ts": 1000.0,
        "updated_ts": 1000.0,
        "playbook_type": "open_play",
        "hydration": {
            "fixture_id": 555002,
            "index": 1,
            "event_payload": {
                "event_type": "open_play",
                "play_pattern": "regular_play",
                "start_x": 80.0,
                "start_y": 42.0,
                "end_x": 91.0,
                "end_y": 50.0,
                "home_team": "bayer_leverkusen",
                "away_team": "werder_bremen",
                "attacking_team": "bayer_leverkusen",
                "defending_team": "werder_bremen",
                "shooter_id": "schick",
                "goalkeeper_id": "hein",
                "minute": "38",
                "score_home": 0,
                "score_away": 0,
                "run_mode": "competitive_mode",
            },
            "playbook": {"playbook_type": "open_play"},
            "ingest_warnings": [],
        },
    }

    set_live_watcher(watcher)
    try:
        override_data = asyncio.run(
            override_inbox_item(
                "goal_cross",
                DirectorOverrideRequest(
                    scene_origin="open_play",
                    assist_type="high_cross",
                    assist_side="left",
                    passer_id="garcia",
                    shooter_id="schick",
                    finish_type="header",
                    commentary_note="Hohe Flanke von links",
                    commentary_energy="traumtor",
                ),
            )
        )
        assert override_data["ok"] is True
        assert override_data["commentary_note"] == "Hohe Flanke von links"
        assert override_data["commentary_energy"] == "traumtor"
        assert override_data["player_display_overrides"] is not None
        assert override_data["ingest_warnings"] == []

        tracks = override_data["sequencer_tracks"]
        tracks_by_player = {track["player_id"]: track for track in tracks.values()}
        assert set(tracks_by_player) == {"garcia", "schick"}
        assert any(
            action.get("action_type") == "flank" and action.get("pass_style") == "cross"
            for action in tracks_by_player["garcia"]["actions"]
        )
        assert any(
            action.get("action_type") == "finish"
            for action in tracks_by_player["schick"]["actions"]
        )

        persisted = watcher.get_inbox_item_hydration("goal_cross")
        assert persisted is not None
        assert persisted["hydration"]["director_overrides"]["assist_type"] == "high_cross"
        assert persisted["hydration"]["sequencer_tracks"] == tracks

        invalid_formula = asyncio.run(
            override_inbox_item(
                "goal_cross",
                DirectorOverrideRequest(action_formula="flanke(4) >> teleport(11)"),
            )
        )
        assert any(
            "Kurzformel wurde nicht angewendet" in warning
            for warning in invalid_formula["ingest_warnings"]
        )
        assert any("ungültig" in warning or "Unbekannte Aktion" in warning for warning in invalid_formula["ingest_warnings"])
    finally:
        set_live_watcher(None)


def test_director_console_removes_formula_controls():
    source = (ROOT / "api" / "static" / "live_watcher_ui.js").read_text(encoding="utf-8")
    assert "action_formula" not in source
    assert 'data-field="action_formula"' not in source
    assert "data-ov-formula" not in source
    assert "Solo-Lauf / Dribbling" in source
    assert "Steilpass-Durchbruch" in source
    assert "Flanke &amp; Direktabnahme" in source
    assert "Doppelpass" in source


def test_override_templates_use_roster_fallback_and_create_two_tracks(tmp_path):
    watcher = LiveMatchdayWatcher(project_root=ROOT, state_file=tmp_path / "template_state.json")

    def make_item(item_id, fixture_id):
        return {
            "item_id": item_id,
            "goal_key": f"{fixture_id}:1",
            "fixture_id": fixture_id,
            "match_name": "Mainz 05 vs SC Freiburg",
            "home_name": "Mainz 05",
            "away_name": "SC Freiburg",
            "minute": "28'",
            "scorer_name": "Ransford Königsdörffer",
            "scoring_team_name": "Mainz 05",
            "scoring_side": "home",
            "score_before": "0:0",
            "score_after": "1:0",
            "status": "READY",
            "first_seen_ts": 1000.0,
            "updated_ts": 1000.0,
            "hydration": {
                "fixture_id": fixture_id,
                "index": 1,
                "fixture_ssot": {
                    "home_club": "mainz_05",
                    "away_club": "sc_freiburg",
                    "home_lineup": [],
                    "away_lineup": [],
                },
                "event_payload": {
                    "event_type": "open_play",
                    "play_pattern": "regular_play",
                    "home_team": "mainz_05",
                    "away_team": "sc_freiburg",
                    "attacking_team": "mainz_05",
                    "defending_team": "sc_freiburg",
                    "shooter_id": "koenigsdoerffer",
                    "goalkeeper_id": "atubolu",
                    "minute": "28",
                    "score_home": 0,
                    "score_away": 0,
                    "run_mode": "competitive_mode",
                },
                "playbook": {"playbook_type": "open_play"},
                "ingest_warnings": [],
            },
        }

    watcher.inbox["goal_double"] = make_item("goal_double", 98765001)
    status_item = watcher.get_status_payload()["inbox"][0]
    lineup = status_item["attacking_lineup"]
    posch = next(player for player in lineup if player["player_id"] == "posch")
    assert posch["number"] == 4
    assert posch["label"] == "#4 Posch"
    assert any(player["player_id"] == "koenigsdoerffer" for player in lineup)
    assert all(player["player_id"] != "ghost_player" for player in lineup)

    set_live_watcher(watcher)
    try:
        for item_id, fixture_id, scene_origin, finish_type in (
            ("goal_double", 98765001, "double_pass", "finesse"),
            ("goal_cross", 98765002, "cross_direct_finish", "volley"),
        ):
            if item_id != "goal_double":
                watcher.inbox[item_id] = make_item(item_id, fixture_id)
            result = asyncio.run(
                override_inbox_item(
                    item_id,
                    DirectorOverrideRequest(
                        scene_origin=scene_origin,
                        passer_id="posch",
                        shooter_id="koenigsdoerffer",
                        finish_type=finish_type,
                    ),
                )
            )
            tracks = result["sequencer_tracks"]
            tracks_by_player = {track["player_id"]: track for track in tracks.values()}
            assert set(tracks_by_player) == {"posch", "koenigsdoerffer"}
            passer_actions = tracks_by_player["posch"]["actions"]
            if scene_origin == "double_pass":
                assert sum(action["action_type"] == "pass" for action in passer_actions) == 2
            else:
                assert any(
                    action.get("action_type") == "flank" and action.get("pass_style") == "cross"
                    for action in passer_actions
                )
            assert any(
                action.get("action_type") == "finish"
                for action in tracks_by_player["koenigsdoerffer"]["actions"]
            )
    finally:
        set_live_watcher(None)


def test_core15_cache_guard_clamps_uncached_players_and_lists_cached_clubs():
    cached_clubs = get_locally_cached_clubs(ROOT)
    assert len(cached_clubs) >= 16
    assert "hamburger_sv" in cached_clubs
    assert "schalke_04" in cached_clubs
    assert "nonexistent_club_xyz" not in cached_clubs

    s04_pool = get_cached_club_players("schalke_04", project_root=ROOT)
    assert "karaman" in s04_pool["field"]
    assert "katic" in s04_pool["field"]
    assert "karius" in s04_pool["gk"]

    assert clamp_player_to_cached_roster("karaman", "schalke_04", is_gk=False, project_root=ROOT) == "karaman"
    fb1 = clamp_player_to_cached_roster("unknown_youth_player", "schalke_04", is_gk=False, project_root=ROOT)
    fb2 = clamp_player_to_cached_roster("unknown_youth_player", "schalke_04", is_gk=False, project_root=ROOT)
    assert fb1 == fb2
    assert fb1 in s04_pool["field"]
    assert clamp_player_to_cached_roster("unknown_gk", "hamburger_sv", is_gk=True, project_root=ROOT) == "fernandes"

    sanitized = sanitize_lineup_to_cached(["unknown_1", "karaman", "katic"], "schalke_04", project_root=ROOT)
    assert "karius" in sanitized
    assert "karaman" in sanitized
    assert "katic" in sanitized
    assert "unknown_1" not in sanitized
    assert all((p in s04_pool["field"] or p in s04_pool["gk"]) for p in sanitized)


def test_live_inbox_persistence_reload_and_st13_import(tmp_path):
    inbox_file = tmp_path / "live_watcher_inbox.json"
    sample_json = tmp_path / "matchday_goals.json"
    sample_json.write_text(
        json.dumps(
            {
                "goals": [
                    {
                        "goal_nr": 1,
                        "fixture_id": 19735084,
                        "home_team": "Hamburger SV",
                        "away_team": "FC Schalke 04",
                        "minute": "10",
                        "scorer_name": "Kenan Karaman",
                        "assister_name": "Nikola Katic",
                        "scoring_team_name": "FC Schalke 04",
                        "score_before": "0:0",
                        "score_after": "0:1",
                        "commentary": "Goal! Hamburger SV 0, FC Schalke 04 1. Kenan Karaman (FC Schalke 04) shot to the high centre of the goal. Assisted by Nikola Katic.",
                        "inbox_draft": {
                            "event_payload": {
                                "event_type": "open_play",
                                "play_pattern": "regular_play",
                                "home_team": "hamburger_sv",
                                "away_team": "schalke_04",
                                "attacking_team": "schalke_04",
                                "defending_team": "hamburger_sv",
                                "shooter_id": "karaman",
                                "passer_id": "katic",
                                "goalkeeper_id": "fernandes",
                                "minute": "10",
                                "score_home": 0,
                                "score_away": 0,
                                "target": "goal_middle_high",
                                "goal_mouth_z": 1.88,
                                "run_mode": "competitive_mode",
                            }
                        },
                    },
                    {
                        "goal_nr": 2,
                        "fixture_id": 19735099,
                        "home_team": "VfB Stuttgart",
                        "away_team": "1. FC Union Berlin",
                        "minute": "42",
                        "scorer_name": "Deniz Undav",
                        "scoring_team_name": "VfB Stuttgart",
                        "score_before": "0:0",
                        "score_after": "1:0",
                        "inbox_draft": {
                            "event_payload": {
                                "event_type": "open_play",
                                "play_pattern": "regular_play",
                                "home_team": "vfb_stuttgart",
                                "away_team": "union_berlin",
                                "attacking_team": "vfb_stuttgart",
                                "defending_team": "union_berlin",
                                "shooter_id": "undav",
                                "goalkeeper_id": "roennow",
                                "minute": "42",
                                "score_home": 0,
                                "score_away": 0,
                                "run_mode": "competitive_mode",
                            }
                        },
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Writer instance (simulating external CLI script or POST /inbox/import-json)
    writer = LiveMatchdayWatcher(project_root=ROOT, state_file=inbox_file)
    # Reader instance (simulating already-running FastAPI server)
    reader = LiveMatchdayWatcher(project_root=ROOT, state_file=inbox_file)
    assert reader.get_status_payload()["inbox"] == []

    set_live_watcher(writer)
    try:
        res = asyncio.run(
            import_live_watcher_inbox_json(InboxImportJsonRequest(path=str(sample_json)))
        )
        assert res["ok"] is True
        assert res["imported"] == 2
        assert inbox_file.exists()
    finally:
        set_live_watcher(None)

    # Reader auto-reloads from disk when mtime changes (browser Strg+F5 -> GET /state)
    set_live_watcher(reader)
    try:
        status_payload = asyncio.run(get_live_watcher_status())
        items = status_payload["inbox"]
        assert len(items) == 2
        ids = {it["item_id"]: it for it in items}
        assert "goal_01_hsv_s04" in ids
        g1 = reader.get_inbox_item_hydration("goal_01_hsv_s04")
        assert g1 is not None
        ep1 = g1["hydration"]["event_payload"]
        assert ep1["home_team"] == "hamburger_sv"
        assert ep1["away_team"] == "schalke_04"
        assert ep1["shooter_id"] == "karaman"
        assert ep1["passer_id"] == "katic"
        assert ep1["goalkeeper_id"] == "fernandes"
        assert g1["hydration"]["director_overrides"]["scene_origin"] == "long_freekick_layoff"
        assert g1["hydration"]["director_overrides"]["finish_type"] == "volley"
        assert g1["hydration"]["director_overrides"]["target_grid"] == "top_center"

        # Uncached clubs (vfb_stuttgart, union_berlin) must be clamped to cached Core-15 clubs
        g2_id = [k for k in ids if k != "goal_01_hsv_s04"][0]
        g2 = reader.get_inbox_item_hydration(g2_id)
        ep2 = g2["hydration"]["event_payload"]
        cached = set(get_locally_cached_clubs(ROOT))
        assert ep2["home_team"] in cached
        assert ep2["away_team"] in cached
    finally:
        set_live_watcher(None)


def test_st13_goal_28_import_rebuilds_roster_identity_and_ui_hydration(tmp_path):
    wrong_draft = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "shooter_id": "hollerbach",
        "passer_id": "posch",
        "goalkeeper_id": "atubolu",
        "minute": "1'",
        "score_home": 0,
        "score_away": 0,
        "body_part": "left_foot",
        "shot_modifier": "through_ball",
        "is_rebound": True,
        "initial_shot_outcome": "gk_block",
        "initial_shooter_id": "koenigsdoerffer",
        "initial_body_part": "left_foot",
        "initial_start_x": -43.0,
        "initial_start_y": 7.0,
        "player_display_overrides": {
            "koenigsdoerffer": {"name": "Igor Matanovic"},
            "hollerbach": {"name": "Ransford Königsdörffer", "number": 11},
            "posch": {"name": "Stefan Posch", "number": 3},
        },
    }
    goals = [
        {
            "fixture_id": 99000 + index,
            "match": "Bayer 04 Leverkusen vs. SV Werder Bremen",
            "minute": "10'",
            "scorer_real": "Patrik Schick",
            "assister_real": None,
            "score_after": "1-0",
            "raw_event_type": "open_play",
            "comment": "",
            "pre_context": "",
            "inbox_draft": {
                "event_payload": {
                    "event_type": "open_play",
                    "play_pattern": "regular_play",
                    "home_team": "bayer_leverkusen",
                    "away_team": "werder_bremen",
                    "attacking_team": "bayer_leverkusen",
                    "defending_team": "werder_bremen",
                    "shooter_id": "schick",
                    "minute": "10'",
                    "score_home": 0,
                    "score_away": 0,
                }
            },
        }
        for index in range(1, 28)
    ]
    goals.append(
        {
            "fixture_id": 19735086,
            "match": "1. FSV Mainz 05 vs. SC Freiburg",
            "minute": "1'",
            "scorer_real": "Ransford Königsdörffer",
            "assister_real": None,
            "score_after": "1-0",
            "raw_event_type": "open_play",
            "comment": "",
            "pre_context": "",
            "inbox_draft": {"event_payload": wrong_draft},
        }
    )
    source = tmp_path / "matchday_goals.json"
    source.write_text(json.dumps({"goals": goals}, ensure_ascii=False), encoding="utf-8")

    watcher = LiveMatchdayWatcher(project_root=ROOT, state_file=tmp_path / "inbox.json")
    imported = watcher.import_matchday_goals_json(source, apply_goal01_volley_preset=False)
    assert imported["imported"] == 28
    assert imported["item_ids"][-1] == "st13_goal_28"

    set_live_watcher(watcher)
    try:
        ui_payload = asyncio.run(get_live_watcher_inbox_item("st13_goal_28"))
    finally:
        set_live_watcher(None)

    event = ui_payload["event_payload"]
    assert event["shooter_id"] == "koenigsdoerffer"
    assert event.get("passer_id") is None
    assert event["is_rebound"] is False
    assert event.get("initial_shooter_id") is None
    assert event["player_display_overrides"]["koenigsdoerffer"] == {
        "name": "Ransford Königsdörffer",
        "number": 11,
    }
    assert "hollerbach" not in event["player_display_overrides"]

    scorer_tracks = [
        track for track in ui_payload["sequencer_tracks"].values()
        if track.get("player_id") == "koenigsdoerffer"
    ]
    assert scorer_tracks
    assert any("Ransford Königsdörffer (#11)" == track.get("label") for track in scorer_tracks)
    assert {
        track.get("player_id") for track in ui_payload["sequencer_tracks"].values()
    } == {"koenigsdoerffer"}
    assert any("keine Passgeber-Spur erfunden" in warning for warning in ui_payload["ingest_warnings"])
    payload_text = json.dumps(ui_payload, ensure_ascii=False, default=str)
    assert "Igor Matanovic" not in payload_text
    assert "Keeper pariert" not in payload_text


def test_matchday_import_does_not_reuse_stale_id_for_unmatched_scorer(tmp_path):
    source = tmp_path / "unmatched_goal.json"
    source.write_text(
        json.dumps(
            {
                "goals": [
                    {
                        "fixture_id": 19735086,
                        "match": "1. FSV Mainz 05 vs. SC Freiburg",
                        "minute": "1'",
                        "scorer_real": "Unknown Player",
                        "assister_real": None,
                        "score_after": "1-0",
                        "raw_event_type": "open_play",
                        "comment": "",
                        "pre_context": "",
                        "inbox_draft": {
                            "event_payload": {
                                "event_type": "open_play",
                                "play_pattern": "regular_play",
                                "home_team": "mainz_05",
                                "away_team": "sc_freiburg",
                                "attacking_team": "mainz_05",
                                "defending_team": "sc_freiburg",
                                "shooter_id": "hollerbach",
                                "player_display_overrides": {
                                    "hollerbach": {"name": "Ransford Königsdörffer"}
                                },
                            }
                        },
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    watcher = LiveMatchdayWatcher(project_root=ROOT, state_file=tmp_path / "inbox.json")
    watcher.import_matchday_goals_json(source, apply_goal01_volley_preset=False)

    item = watcher.get_inbox_item_hydration("st13_goal_01")
    assert item is not None
    hydration = item["hydration"]
    assert hydration["event_payload"].get("shooter_id") is None
    assert "hollerbach" not in hydration["event_payload"].get("player_display_overrides", {})
    assert hydration["sequencer_tracks"] == {}
    assert any("vorgebackene Spieler-ID wurde verworfen" in warning for warning in hydration["ingest_warnings"])


def test_multistep_recipe_cross_header_post_rebound_and_shot_gk_rebound():
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    base_ev = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "home_team": "koeln",
        "away_team": "rb_leipzig",
        "attacking_team": "rb_leipzig",
        "defending_team": "koeln",
        "shooter_id": "nusa",
        "goalkeeper_id": "schwaebe",
        "minute": "45+1",
        "score_home": 0,
        "score_away": 0,
        "run_mode": "competitive_mode",
    }

    # 1. cross_header_post_rebound: Flanke -> Kopfball (Pfosten) -> Nachschuss (Tor), niemals Doppelpass
    ov_post = DirectorOverrideRequest(
        scene_origin="cross_header_post_rebound",
        assist_side="left",
        passer_id="raum",
        first_shooter_id="orban",
        shooter_id="nusa",
        finish_type="tap_in",
        target_grid="bottom_right",
    )
    _, pb_post = build_director_override_playbook(
        base_ev,
        ov_post,
        fixture_ctx={"home_kit": "home", "away_kit": "home", "home_gk_kit": "gk_home", "away_gk_kit": "gk_home"},
        project_root=ROOT,
    )
    steps_post = pb_post["steps"]
    assert [s["step_type"] for s in steps_post] == ["flank", "finish", "run", "finish"]
    assert steps_post[0]["actor"] == "raum"
    assert steps_post[1]["actor"] == "orban"
    assert steps_post[1]["finish_type"] == "header"
    assert steps_post[1]["outcome"] == "miss_post"
    assert steps_post[3]["actor"] == "nusa"
    assert steps_post[3]["outcome"] == "goal"

    tl12, tl3, _ = build_deadball_3act_timelines(pb_post, base_out_name="test_post_rebound", eff_face_mode="stylized")
    assert any(e.get("entity_id") == "player_gk" for e in tl12.get("entities", []))
    assert any(e.get("entity_id") == "player_gk" for e in tl3.get("entities", []))
    assert tl12.get("goal_event", {}).get("is_goal") is True

    # 2. shot_gk_rebound: Schuss (TW-Abpraller) -> Nachschuss (Tor)
    ov_gk = DirectorOverrideRequest(
        scene_origin="shot_gk_rebound",
        first_shooter_id="gruda",
        shooter_id="nusa",
        finish_type="finesse",
        target_grid="top_left",
    )
    _, pb_gk = build_director_override_playbook(
        base_ev,
        ov_gk,
        fixture_ctx={"home_kit": "home", "away_kit": "home", "home_gk_kit": "gk_home", "away_gk_kit": "gk_home"},
        project_root=ROOT,
    )
    steps_gk = pb_gk["steps"]
    assert [s["step_type"] for s in steps_gk] == ["carry", "finish", "run", "finish"]
    assert steps_gk[1]["actor"] == "gruda"
    assert steps_gk[1]["outcome"] == "gk_block"
    assert steps_gk[3]["actor"] == "nusa"
    assert steps_gk[3]["outcome"] == "goal"


def test_parse_action_formula_numbers_and_names():
    rbl_field = get_cached_club_players("rb_leipzig", project_root=ROOT)["field"]
    s04_field = get_cached_club_players("schalke_04", project_root=ROOT)["field"]

    # 1. Nummern-Auflösung für cross_header_post_rebound (RBL: 21=aynaoui, 4=orban, 27=gomis)
    res1 = parse_action_formula(
        "flanke(21) -> kopfball(4, pfosten) -> nachschuss(27)",
        roster=rbl_field,
        club_id="rb_leipzig",
        project_root=ROOT,
    )
    assert res1["parsed"] is True
    assert res1["scene_origin"] == "cross_header_post_rebound"
    assert res1["passer_id"] == "aynaoui"
    assert res1["first_shooter_id"] == "orban"
    assert res1["shooter_id"] == "gomis"

    # 2. Nummern-Auflösung für shot_gk_rebound (RBL: 7=nusa, 27=gomis)
    res2 = parse_action_formula(
        "schuss(7, tw_abpraller) -> abstauber(27)",
        roster=rbl_field,
        club_id="rb_leipzig",
        project_root=ROOT,
    )
    assert res2["parsed"] is True
    assert res2["scene_origin"] == "shot_gk_rebound"
    assert res2["first_shooter_id"] == "nusa"
    assert res2["shooter_id"] == "gomis"
    assert res2["finish_type"] == "tap_in"

    # 3. Namen + Nummern für long_freekick_layoff (S04: 33=vitalie_becker, katic, 19=karaman)
    res3 = parse_action_formula(
        "flanke(33) -> ablage(katic) -> volley(19)",
        roster=s04_field,
        club_id="schalke_04",
        project_root=ROOT,
    )
    assert res3["parsed"] is True
    assert res3["scene_origin"] == "long_freekick_layoff"
    assert res3["passer_id"] == "vitalie_becker"
    assert res3["layoff_player_id"] == "katic"
    assert res3["shooter_id"] == "karaman"
    assert res3["finish_type"] == "volley"

    # 4. Kurzformel-Beispiel unter dem Inbox-Feld: Flanke -> Abschluss
    res_example = parse_action_formula(
        "flanke(21) -> abschluss(27)",
        roster=rbl_field,
        club_id="rb_leipzig",
        project_root=ROOT,
    )
    assert res_example["parsed"] is True
    assert res_example["passer_id"] == "aynaoui"
    assert res_example["shooter_id"] == "gomis"

    # 5. End-to-End Integration über DirectorOverrideRequest(action_formula=...)
    base_ev = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "home_team": "koeln",
        "away_team": "rb_leipzig",
        "attacking_team": "rb_leipzig",
        "defending_team": "koeln",
        "shooter_id": "nusa",
        "goalkeeper_id": "schwaebe",
        "minute": "45+1",
        "score_home": 0,
        "score_away": 0,
        "run_mode": "competitive_mode",
    }
    ov_formula = DirectorOverrideRequest(
        action_formula="flanke(21) -> kopfball(4, pfosten) -> nachschuss(27)",
        target_grid="bottom_right",
    )
    _, pb_f = build_director_override_playbook(base_ev, ov_formula, project_root=ROOT)
    assert [s["step_type"] for s in pb_f["steps"]] == ["flank", "finish", "run", "finish"]
    assert pb_f["steps"][0]["actor"] == "aynaoui"
    assert pb_f["steps"][1]["actor"] == "orban"
    assert pb_f["steps"][3]["actor"] == "gomis"


def test_seven_new_celebration_actions_jsons_hubs_overrides_and_closeup_fallback(tmp_path):
    from pipeline.core.action_hubs import CLOSEUP_ONLY_CELEBRATION_ACTIONS, get_action_hubs
    from pipeline.core.celebration_closeup import (
        CELEBRATION_CLOSEUP_POOL,
        CLOSEUP_ACTION_OVERRIDES,
        NEW_CELEBRATION_ACTIONS,
        compute_closeup_crop_and_placement,
        resolve_scorer_closeup_sprite,
    )

    closeup_only_six = (
        "celebrate_salute",
        "celebrate_sweet",
        "celebrate_muskle",
        "celebrate_breakdance",
        "celebrate_boxing",
        "celebrate_bow",
    )
    expected = (*closeup_only_six, "silly_jump_celebrate", "celebrate_signature_siuu")
    expected_active = tuple(a for a in expected if a != "celebrate_sweet")
    assert NEW_CELEBRATION_ACTIONS == expected_active
    assert CLOSEUP_ONLY_CELEBRATION_ACTIONS == expected
    assert "celebrate_thankful" not in CELEBRATION_CLOSEUP_POOL
    assert "celebrate_thankful" not in NEW_CELEBRATION_ACTIONS

    # Per-Action Framing-Offsets & Dauer/Loop-Konfiguration prüfen
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_bow"]["closeup_duration_sec"] == 2.15
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_bow"]["skip_sec"] == 0.90
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_boxing"]["closeup_duration_sec"] == 3.40
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_salute"]["closeup_duration_sec"] == 3.10
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_muskle"]["closeup_duration_sec"] == 2.60
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_breakdance"]["y_offset_px"] <= -230
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_breakdance"]["closeup_duration_sec"] == 3.0
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_breakdance"]["loop_mode"] == "loop"
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_sweet"]["closeup_duration_sec"] == 3.0
    assert CLOSEUP_ACTION_OVERRIDES["celebrate_sweet"]["loop_mode"] == "loop"
    for act in closeup_only_six:
        if act != "celebrate_bow":
            assert CLOSEUP_ACTION_OVERRIDES[act]["skip_sec"] == 0.0

    f_base = compute_closeup_crop_and_placement(1024, 1080, (350, 260, 680, 780), 1440, 2560, False, action_id="celebrate_bow", stand_bbox=(350, 260, 680, 780))
    f_brk = compute_closeup_crop_and_placement(1024, 1080, (350, 260, 680, 780), 1440, 2560, False, action_id="celebrate_breakdance", stand_bbox=(350, 260, 680, 780))
    assert f_brk["overlay_y"] <= f_base["overlay_y"] - 140, (
        f"Breakdance overlay_y ({f_brk['overlay_y']}) must sit >=140px higher than default ({f_base['overlay_y']}) while staying below scorebug"
    )
    assert f_brk["scaled_h"] <= int(2560 * 0.55), (
        f"Breakdance scaled_h ({f_brk['scaled_h']}) must be height-capped so sprite clears Scorer Card"
    )
    for act in expected:
        if act != "celebrate_sweet":
            assert act in CELEBRATION_CLOSEUP_POOL
        jf = ROOT / "config" / "actions" / "celebration" / f"{act}.json"
        assert jf.is_file(), f"Missing action JSON: {jf}"
        data = json.loads(jf.read_text(encoding="utf-8-sig"))
        assert data["action_id"] == act
        expected_fs = 2 if act == "celebrate_signature_siuu" else 1
        assert data["timing"]["frame_start"] == expected_fs
        assert int(data["timing"]["frame_end"]) >= 2
        if act in closeup_only_six:
            assert data["loop"] is False
            assert data["views"] == ["CAM_front"]
            assert float(data["timing"]["duration_sec"]) > 0.0
        else:
            # silly_jump_celebrate ist ältere 8-Cam-Celebration (ohne loop/views/duration_sec)
            assert data["motion_class"] == "celebration"
            assert "CAM_front" in (data.get("anchors_by_view") or {})
        assert get_action_hubs(act) == ("HUB_IDLE", "HUB_IDLE")

    # Fallback-Check: Wenn ein Spieler nur raise_arms gerendert hat, greift der Fallback sauber
    fake_actions = tmp_path / "actions_stylized"
    ra_dir = fake_actions / "werder_bremen" / "home" / "fullkrug" / "raise_arms" / "CAM_front"
    ra_dir.mkdir(parents=True)
    (ra_dir / "0001.webp").write_bytes(b"RIFF")

    res_fb = resolve_scorer_closeup_sprite(
        assets_root=tmp_path,
        club_id="werder_bremen",
        kit_id="home",
        player_id="fullkrug",
        actions_root=fake_actions,
        celebration_style="celebrate_muskle",
    )
    assert res_fb is not None
    assert res_fb["action_id"] == "raise_arms"
    assert res_fb["camera"] == "CAM_front"

    # Wenn celebrate_muskle gecacht ist, wird exakt celebrate_muskle bevorzugt
    mu_dir = fake_actions / "werder_bremen" / "home" / "fullkrug" / "celebrate_muskle" / "CAM_front"
    mu_dir.mkdir(parents=True)
    (mu_dir / "0001.webp").write_bytes(b"RIFF")
    res_hit = resolve_scorer_closeup_sprite(
        assets_root=tmp_path,
        club_id="werder_bremen",
        kit_id="home",
        player_id="fullkrug",
        actions_root=fake_actions,
        celebration_style="celebrate_muskle",
    )
    assert res_hit is not None
    assert res_hit["action_id"] == "celebrate_muskle"

    # Regiepult celebration_style Propagation
    base_ev = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "shooter_id": "karaman",
        "goalkeeper_id": "fernandes",
        "minute": "10",
        "score_home": 0,
        "score_away": 0,
        "run_mode": "competitive_mode",
    }
    ov = DirectorOverrideRequest(celebration_style="celebrate_muskle")
    _, pb = build_director_override_playbook(base_ev, ov, project_root=ROOT)
    assert pb["celebration_style"] == "celebrate_muskle"


def test_goal_02_sylla_gosens_pass_assist_and_live_inbox_sequencer_tracks(tmp_path):
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook

    # Exakter Datensatz aus sm_19735084_goal_2_158944883 (assister_real=None, aber passer_id=gosens + shot_modifier=pass + Pass-Vektor)
    ev_g2 = {
        "event_id": "sm_19735084_goal_2_158944883",
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "coord_system": "normalized_100",
        "start_x": 85.0,
        "start_y": 38.0,
        "end_x": 95.0,
        "end_y": 50.0,
        "goal_mouth_y": 53.2,
        "goal_mouth_z": 0.45,
        "target": "goal_right_down",
        "outcome": "goal",
        "shooter_id": "sylla",
        "passer_id": "gosens",
        "goalkeeper_id": "fernandes",
        "defender_id": "adeline",
        "body_part": "right_foot",
        "shot_modifier": "pass",
        "finish_type": "tap_in",
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "run_mode": "competitive_mode",
        "home_kit": "home",
        "away_kit": "home",
        "score_home": 0,
        "score_away": 1,
        "minute": "11'",
        "target_goal_side": "home",
    }

    # 1. Mit shot_modifier="pass" -> pass(gosens -> sylla) -> finish(sylla, tap_in)
    pb = convert_match_event_to_playbook(MatchEventPayload(**ev_g2), project_root=ROOT)
    step_types = [s["step_type"] for s in pb["steps"]]
    assert "pass" in step_types and step_types[-1] == "finish"
    pass_step = next(s for s in pb["steps"] if s["step_type"] == "pass")
    fin_step = pb["steps"][-1]
    assert pass_step["actor"] == "gosens"
    assert pass_step["secondary_actor"] == "sylla"
    assert fin_step["actor"] == "sylla"
    assert fin_step["finish_type"] == "tap_in"

    # 2. Auch wenn shot_modifier fehlt (None), aber passer_id != shooter_id UND deutlicher Pass-Vektor (85,38)->(95,50) vorhanden ist
    ev_g2_nomod = dict(ev_g2, shot_modifier=None)
    pb_nomod = convert_match_event_to_playbook(MatchEventPayload(**ev_g2_nomod), project_root=ROOT)
    assert any(s["step_type"] == "pass" and s["actor"] == "gosens" and s["secondary_actor"] == "sylla" for s in pb_nomod["steps"])

    # 3. Live-Inbox-Import -> get_inbox_item_hydration liefert echte sequencer_tracks (sylla + gosens, niemals Aouchiche/Adamu)
    sample_json = tmp_path / "md_g2.json"
    sample_json.write_text(
        json.dumps(
            {
                "goals": [
                    {
                        "index": 2,
                        "fixture_id": 19735084,
                        "match": "Hamburger SV vs. Schalke 04",
                        "minute": "11'",
                        "scorer_real": "Moussa Sylla",
                        "assister_real": None,
                        "score_after": "0:2",
                        "inbox_draft": ev_g2,
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    watcher = LiveMatchdayWatcher(project_root=ROOT, state_file=tmp_path / "inbox.json")
    res = watcher.import_matchday_goals_json(sample_json, apply_goal01_volley_preset=False)
    assert res["imported"] == 1
    item_id = res["item_ids"][0]
    hyd_item = watcher.get_inbox_item_hydration(item_id)
    assert hyd_item is not None
    hyd = hyd_item["hydration"]
    assert hyd["home_team"] == "hamburger_sv"
    assert hyd["away_team"] == "schalke_04"
    assert hyd["attacking_team"] == "schalke_04"
    tracks = hyd.get("sequencer_tracks") or {}
    assert len(tracks) >= 2, f"Expected sequencer_tracks for gosens & sylla, got {tracks}"
    track_pids = {str(t.get("player_id") or "") for t in tracks.values()}
    assert "sylla" in track_pids
    assert "gosens" in track_pids
    assert "aouchiche" not in track_pids
    assert "adamu" not in track_pids


def test_signature_celebration_three_tier_priority_and_batch_tasks(tmp_path):
    from pipeline.core.celebration_closeup import (
        DEFAULT_STANDARD_CELEBRATION,
        load_player_celebration_prefs,
        resolve_scorer_closeup_sprite,
    )
    from scripts.render_celebrations_batch import CELEBRATION_ACTIONS, build_player_celebration_tasks

    assert DEFAULT_STANDARD_CELEBRATION == "raise_arms"

    # Temporäre SSOT-Struktur mit 3 Spielern anlegen
    p_dir = tmp_path / "leagues" / "bundesliga" / "schalke_04" / "configs" / "players"
    p_dir.mkdir(parents=True)
    # 1) Spieler mit exklusivem signature_celebration
    (p_dir / "karaman.json").write_text(
        json.dumps({"player_id": "karaman", "signature_celebration": "celebrate_signature_siuu", "celebration_fallback": "standard"}),
        encoding="utf-8",
    )
    # 2) Spieler mit celebration_fallback="standard" ohne signature_celebration
    (p_dir / "sylla.json").write_text(
        json.dumps({"player_id": "sylla", "signature_celebration": None, "celebration_fallback": "standard"}),
        encoding="utf-8",
    )
    # 3) Legacy-Spieler komplett ohne die beiden neuen Keys (Abwärtskompatibilität -> Default "random")
    (p_dir / "katic.json").write_text(
        json.dumps({"player_id": "katic"}),
        encoding="utf-8",
    )

    assert load_player_celebration_prefs("schalke_04", "katic", project_root=tmp_path) == {
        "signature_celebration": None,
        "celebration_fallback": "random",
    }

    actions_root = tmp_path / "assets" / "actions_stylized"
    for pid, acts in (
        ("karaman", ("celebrate_salute", "celebrate_signature_siuu", "raise_arms")),
        ("sylla", ("celebrate_boxing", "celebrate_salute", "raise_arms")),
        ("katic", ("celebrate_boxing", "celebrate_salute", "celebrate_bow", "raise_arms")),
    ):
        for act in acts:
            d = actions_root / "schalke_04" / "home" / pid / act / "CAM_front"
            d.mkdir(parents=True, exist_ok=True)
            for fn in range(1, 13):
                (d / f"{fn:04d}.webp").write_bytes(b"RIFF")

    # Prio 1: Regiepult-Override schlägt signature_celebration
    r1 = resolve_scorer_closeup_sprite(
        assets_root=tmp_path / "assets",
        club_id="schalke_04",
        kit_id="home",
        player_id="karaman",
        actions_root=actions_root,
        celebration_style="celebrate_salute",
        project_root=tmp_path,
    )
    assert r1 is not None and r1["action_id"] == "celebrate_salute"

    # Prio 2: signature_celebration aus player.json greift bei celebration_style="auto"
    r2 = resolve_scorer_closeup_sprite(
        assets_root=tmp_path / "assets",
        club_id="schalke_04",
        kit_id="home",
        player_id="karaman",
        actions_root=actions_root,
        celebration_style="auto",
        project_root=tmp_path,
    )
    assert r2 is not None and r2["action_id"] == "celebrate_signature_siuu"

    # Prio 2 -> Fallback: Fehlt der Cache für signature_celebration, greift celebration_fallback ("standard" -> raise_arms)
    for fp in (actions_root / "schalke_04" / "home" / "karaman" / "celebrate_signature_siuu" / "CAM_front").glob("*.webp"):
        fp.unlink()
    r2_fb = resolve_scorer_closeup_sprite(
        assets_root=tmp_path / "assets",
        club_id="schalke_04",
        kit_id="home",
        player_id="karaman",
        actions_root=actions_root,
        celebration_style="auto",
        project_root=tmp_path,
    )
    assert r2_fb is not None and r2_fb["action_id"] == DEFAULT_STANDARD_CELEBRATION

    # Prio 3a: celebration_fallback == "standard" -> immer DEFAULT_STANDARD_CELEBRATION (trotz anderer gecachter Actions)
    r3_std = resolve_scorer_closeup_sprite(
        assets_root=tmp_path / "assets",
        club_id="schalke_04",
        kit_id="home",
        player_id="sylla",
        actions_root=actions_root,
        celebration_style="auto",
        seed="seed_any",
        project_root=tmp_path,
    )
    assert r3_std is not None and r3_std["action_id"] == DEFAULT_STANDARD_CELEBRATION

    # Prio 3b: celebration_fallback == "random" (oder None) -> deterministische Auswahl aus gecachtem Pool
    picks = {
        resolve_scorer_closeup_sprite(
            assets_root=tmp_path / "assets",
            club_id="schalke_04",
            kit_id="home",
            player_id="katic",
            actions_root=actions_root,
            celebration_style="auto",
            seed=f"goal_seed_{i}",
            project_root=tmp_path,
        )["action_id"]
        for i in range(12)
    }
    assert picks.issubset({"celebrate_boxing", "celebrate_salute", "celebrate_bow", "raise_arms"})
    assert len(picks) >= 2, f"Expected deterministic variety across cached pool, got {picks}"

    # Batch-Skript: celebrate_signature_siuu ist jetzt im Standard-Pool (für alle Feldspieler)
    t_karaman = build_player_celebration_tasks("schalke_04", "karaman", CELEBRATION_ACTIONS, project_root=tmp_path)
    t_sylla = build_player_celebration_tasks("schalke_04", "sylla", CELEBRATION_ACTIONS, project_root=tmp_path)
    assert "celebrate_signature_siuu" in t_karaman
    assert "celebrate_signature_siuu" in t_sylla


def test_colab_archive_filename_protects_full_home_tar_on_celebrate_only():
    from engine.scripts.batch_prerender_squad import (
        get_core_players_for_kit,
        resolve_archive_filename,
    )

    # 1. Voll-Batch (Standard-Actions) -> <club>__home.tar & <club>__gk_home.tar
    assert resolve_archive_filename("schalke_04", "home", actions=["idle", "fast_run", "powershot_r"]) == "schalke_04__home.tar"
    assert resolve_archive_filename("schalke_04", "gk_home", actions=["gk_idle", "gk_jump_l"]) == "schalke_04__gk_home.tar"

    # 2. Reiner celebrate_*-Lauf (automatische Erkennung) -> <club>__home_celebrate.tar
    assert (
        resolve_archive_filename(
            "schalke_04",
            "home",
            actions=["celebrate_salute", "celebrate_sweet", "celebrate_muskle", "celebrate_breakdance", "celebrate_boxing", "celebrate_bow"],
        )
        == "schalke_04__home_celebrate.tar"
    )

    # 3. Explizites --archive-tag celebrate -> <club>__home_celebrate.tar
    assert resolve_archive_filename("werder_bremen", "home", actions=["raise_arms"], archive_tag="celebrate") == "werder_bremen__home_celebrate.tar"

    # 4. Gemischter Lauf (celebrate_* + reguläre Action ohne explizites Tag) -> bleibt <club>__home.tar
    assert resolve_archive_filename("bayern_muenchen", "home", actions=["idle", "celebrate_bow"]) == "bayern_muenchen__home.tar"

    # 5. Gezielte Spieler-Läufe: ghost_player -> __home_ghost.tar, Teilmenge -> __home_delta.tar, alle Stammspieler -> __home.tar
    assert resolve_archive_filename("werder_bremen", "home", players=["ghost_player"]) == "werder_bremen__home_ghost.tar"
    assert resolve_archive_filename("werder_bremen", "home", players=["deman"]) == "werder_bremen__home_delta.tar"
    assert resolve_archive_filename("werder_bremen", "home", players=["ghost_player", "deman"]) == "werder_bremen__home_delta.tar"
    all_werder_core = sorted(get_core_players_for_kit("werder_bremen", "home"))
    assert len(all_werder_core) == 14
    assert resolve_archive_filename("werder_bremen", "home", players=all_werder_core) == "werder_bremen__home.tar"
    assert resolve_archive_filename("werder_bremen", "gk_home", players=["hein"]) == "werder_bremen__gk_home.tar"


def test_colab_delta_archive_plan_packs_only_requested_players(tmp_path):
    from engine.scripts.batch_prerender_squad import resolve_kit_archive_plan

    # Simuliere hydratisierte Basis-Spieler + neu gerenderte Delta-/Ghost-Spieler auf Colab-SSD
    for pid in ("arthur", "friedl", "deman", "stage", "ghost_player"):
        d = tmp_path / "werder_bremen" / "home" / pid / "idle" / "CAM_front"
        d.mkdir(parents=True, exist_ok=True)
        (d / "0001.webp").write_bytes(b"RIFF")
    gk_d = tmp_path / "werder_bremen" / "gk_home" / "hein" / "gk_idle" / "CAM_front"
    gk_d.mkdir(parents=True, exist_ok=True)
    (gk_d / "0001.webp").write_bytes(b"RIFF")

    # 1. Gezielter Delta-Lauf (deman + stage): nur diese 2 Ordner landen in werder_bremen__home_delta.tar
    plan_delta = resolve_kit_archive_plan(
        tmp_path,
        "werder_bremen",
        "home",
        players_rendered=["deman", "stage"],
    )
    assert plan_delta is not None
    assert plan_delta["archive_name"] == "werder_bremen__home_delta.tar"
    assert plan_delta["packed_players"] == ["deman", "stage"]
    assert plan_delta["tar_targets"] == ["werder_bremen/home/deman", "werder_bremen/home/stage"]
    assert plan_delta["is_partial"] is True

    # 2. Unberuehrtes gk_home-Kit wird bei reinem Outfield-Delta komplett uebersprungen
    plan_gk_skip = resolve_kit_archive_plan(
        tmp_path,
        "werder_bremen",
        "gk_home",
        players_rendered=["deman", "stage"],
    )
    assert plan_gk_skip is None

    # 3. Reiner ghost_player-Lauf: nur ghost_player landet in werder_bremen__home_ghost.tar
    plan_ghost = resolve_kit_archive_plan(
        tmp_path,
        "werder_bremen",
        "home",
        players_rendered=["ghost_player"],
    )
    assert plan_ghost is not None
    assert plan_ghost["archive_name"] == "werder_bremen__home_ghost.tar"
    assert plan_ghost["packed_players"] == ["ghost_player"]
    assert plan_ghost["tar_targets"] == ["werder_bremen/home/ghost_player"]
    assert plan_ghost["is_partial"] is True


def test_archive_plan_skips_legacy_dirs_without_blocking_preflight(tmp_path):
    from engine.scripts.batch_prerender_squad import resolve_kit_archive_plan, run_batch_preflight

    # Simuliere union_berlin/away mit gueltigen Outfield-Actions + Legacy-Ordnern (Disk & explizite Liste)
    for act in ("idle", "preview_pose", "turn_to_l", "turn_to_r"):
        d = tmp_path / "union_berlin" / "away" / "khedira" / act / "CAM_front"
        d.mkdir(parents=True, exist_ok=True)
        (d / "0001.webp").write_bytes(b"RIFF")

    plan_disk = resolve_kit_archive_plan(tmp_path, "union_berlin", "away", archive_tag="delta")
    assert plan_disk is not None
    assert plan_disk["actions"] == ["idle"]
    res_disk = run_batch_preflight(archive_plan=plan_disk, archive_kit="away")
    assert res_disk["ok"] is True

    plan_explicit = resolve_kit_archive_plan(
        tmp_path,
        "union_berlin",
        "away",
        actions=["idle", "preview_pose", "turn_to_l", "turn_to_r"],
        archive_tag="delta",
    )
    assert plan_explicit is not None
    assert plan_explicit["actions"] == ["idle"]
    res_explicit = run_batch_preflight(archive_plan=plan_explicit, archive_kit="away")
    assert res_explicit["ok"] is True


def test_archive_plan_preflight_still_rejects_gk_action_in_away_kit(tmp_path):
    from engine.scripts.batch_prerender_squad import resolve_kit_archive_plan, run_batch_preflight

    for act in ("idle", "gk_idle"):
        d = tmp_path / "union_berlin" / "away" / "khedira" / act / "CAM_front"
        d.mkdir(parents=True, exist_ok=True)
        (d / "0001.webp").write_bytes(b"RIFF")

    plan = resolve_kit_archive_plan(tmp_path, "union_berlin", "away", archive_tag="delta")
    assert plan is not None
    assert "gk_idle" in plan["actions"]
    with pytest.raises(ValueError, match="Rollen-Verstoß im Archiv-Plan"):
        run_batch_preflight(archive_plan=plan, archive_kit="away")


def test_rightward_cross_uses_left_foot_chip_l():
    """Aussenbahn-Flanke aus dem Lauf (lateral_m: 24 -> -2) nutzt chip_l ohne vorherige Drehung."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb_dict = {
        "playbook_type": "open_play",
        "home_team": "koeln",
        "away_team": "rb_leipzig",
        "attacking_team": "rb_leipzig",
        "defending_team": "koeln",
        "view": "side_view",
        "target_goal_side": "away",
        "cast": {"striker": "nusa", "goalkeeper": "schwaebe", "passer": "raum"},
        "steps": [
            {"step_type": "carry", "actor": "raum", "start_pos": {"goal_dist_m": 30.0, "lateral_m": 24.0}, "target_pos": {"goal_dist_m": 22.0, "lateral_m": 24.0}},
            {"step_type": "flank", "actor": "raum", "secondary_actor": "orban", "start_pos": {"goal_dist_m": 22.0, "lateral_m": 24.0}, "target_pos": {"goal_dist_m": 10.5, "lateral_m": -2.0}},
            {"step_type": "finish", "actor": "orban", "start_pos": {"goal_dist_m": 10.5, "lateral_m": -2.0}, "finish_type": "header", "action_override": "header", "finish_target": "goal_left_corner", "outcome": "miss_post", "rebound_pos": {"goal_dist_m": 9.0, "lateral_m": 2.5}},
            {"step_type": "run", "actor": "nusa", "start_pos": {"goal_dist_m": 15.0, "lateral_m": 4.5}, "target_pos": {"goal_dist_m": 9.0, "lateral_m": 2.5}},
            {"step_type": "finish", "actor": "nusa", "start_pos": {"goal_dist_m": 9.0, "lateral_m": 2.5}, "finish_type": "tap_in", "finish_target": "goal_right_down", "outcome": "goal"},
        ],
    }
    tl = generate_timeline_from_playbook(pb_dict)
    raum_ent = next(e for e in tl["entities"] if e.get("player_id") == "raum")
    raum_acts = [a["action_id"] for a in raum_ent.get("actions", [])]
    assert "chip_l" in raum_acts, f"Expected left-foot cross chip_l for rightward cross, got {raum_acts}"
    assert "chip_r" not in raum_acts, f"Rightward cross must not use chip_r, got {raum_acts}"


def test_halfspace_standing_flank_uses_left_foot_pass_l():
    """Halbfeld-/Stand-Flanke ohne Anlauf (lateral_m: 20 -> -2) nutzt pass_l statt chip_l."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb_dict = {
        "playbook_type": "open_play",
        "home_team": "koeln",
        "away_team": "rb_leipzig",
        "attacking_team": "rb_leipzig",
        "defending_team": "koeln",
        "view": "side_view",
        "target_goal_side": "away",
        "cast": {"striker": "orban", "goalkeeper": "schwaebe", "passer": "raum"},
        "steps": [
            {"step_type": "flank", "actor": "raum", "secondary_actor": "orban", "start_pos": {"goal_dist_m": 22.0, "lateral_m": 20.0}, "target_pos": {"goal_dist_m": 10.5, "lateral_m": -2.0}},
            {"step_type": "finish", "actor": "orban", "start_pos": {"goal_dist_m": 10.5, "lateral_m": -2.0}, "finish_type": "header", "action_override": "header", "finish_target": "goal_left_corner", "outcome": "goal"},
        ],
    }
    tl = generate_timeline_from_playbook(pb_dict)
    raum_ent = next(e for e in tl["entities"] if e.get("player_id") == "raum")
    raum_acts = [a["action_id"] for a in raum_ent.get("actions", [])]
    assert "pass_l" in raum_acts, f"Expected pass_l for half-space standing flank, got {raum_acts}"
    assert "chip_l" not in raum_acts and "chip_r" not in raum_acts, f"Unexpected chip action: {raum_acts}"


def test_open_play_ball_spawn_and_tackle_counter_spacing():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.core.director_prefill import _build_canvas_anchors
    from pipeline.core.pitch import get_pitch_for_view
    from pipeline.playbook_models import BallSpawn, OpenPlayPlaybook, PlayStep
    from pipeline.resolvers.open_play_steps import prepare_tackle_handoffs

    playbook = OpenPlayPlaybook.model_validate({
        "playbook_type": "open_play",
        "view": "side_view",
        "home_team": "werder_bremen",
        "away_team": "mainz_05",
        "attacking_team": "werder_bremen",
        "cast": {"striker": "fullkrug", "defender": "stark", "gk": "bredlow"},
        "ball_spawn": {"x": 1200, "y": 900},
        "steps": [
            {"step_type": "tackle", "actor": "stark", "secondary_actor": "kohr", "tackle_style": "slide", "target_pos": [0.0, 0.0]},
            {"step_type": "carry", "actor": "fullkrug", "start_pos": [0.1, 0.1], "target_pos": [4.0, 0.0]},
            {"step_type": "finish", "actor": "fullkrug", "start_pos": [4.0, 0.0], "finish_type": "power"},
        ],
    })
    assert BallSpawn.model_validate({"actor_id": "fullkrug"}).actor_id == "fullkrug"

    timeline_payload = playbook.model_dump()
    pitch = get_pitch_for_view("side_view", "home")
    warnings = prepare_tackle_handoffs(playbook.steps, pitch, playbook)
    assert warnings and "1.2 m" in warnings[0]
    tackle_world = pitch.screen_to_logical(*pitch.logical_to_screen(0.0, 0.0))
    handoff_screen = playbook.steps[1].start_pos
    handoff_world = tuple(handoff_screen) if isinstance(handoff_screen, list) else pitch.screen_to_logical(handoff_screen["x"], handoff_screen["y"])
    assert ((handoff_world[0] - tackle_world[0]) ** 2 + (handoff_world[1] - tackle_world[1]) ** 2) ** 0.5 >= 1.19

    anchors = _build_canvas_anchors(playbook.model_dump())
    assert anchors["ball_spawn"] == {"x": 1200, "y": 900}

    timeline = generate_timeline_from_playbook(timeline_payload)
    assert timeline["metadata"]["step_start_times"][1] >= 1.3
    assert timeline["metadata"]["preflight_warnings"]
    ball_segment = timeline["props"][0]["mode_timeline"][0]
    assert ball_segment["anim"]["pos"][0]["x"] == 1200
    assert ball_segment["anim"]["pos"][0]["ground_y"] == 900
    assert 0.0 < (ball_segment["anim"]["pos"][0]["ground_y"] - ball_segment["anim"]["pos"][0]["y"]) <= 15.0
    slide_contact = ball_segment["anim"]["pos"][1]
    slide_end = ball_segment["anim"]["pos"][-1]
    contact_world = pitch.screen_to_logical(slide_contact["x"], slide_contact["ground_y"])
    end_world = pitch.screen_to_logical(slide_end["x"], slide_end["ground_y"])
    assert abs(abs(end_world[0] - contact_world[0]) - 1.5) < 0.05
    assert abs(end_world[1] - contact_world[1]) < 0.05

    bound_payload = dict(timeline_payload)
    bound_payload["ball_spawn"] = {"actor_id": "fullkrug"}
    bound_payload["steps"] = [
        {"step_type": "tackle", "actor": "stark", "secondary_actor": "kohr", "target_pos": {"x": 1300, "y": 900}},
        {"step_type": "carry", "actor": "fullkrug", "start_pos": {"x": 1200, "y": 900}, "target_pos": {"x": 1100, "y": 900}},
        {"step_type": "finish", "actor": "fullkrug", "start_pos": {"x": 1100, "y": 900}, "finish_type": "power"},
    ]
    bound_timeline = generate_timeline_from_playbook(bound_payload)
    bound_ball_segment = bound_timeline["props"][0]["mode_timeline"][0]
    assert bound_ball_segment["anim"]["pos"][0]["x"] == 1200
    assert bound_ball_segment["anim"]["pos"][0]["ground_y"] == 900
    assert 0.0 < (bound_ball_segment["anim"]["pos"][0]["ground_y"] - bound_ball_segment["anim"]["pos"][0]["y"]) <= 25.0


def _run_director_javascript(script):
    node = shutil.which("node") or shutil.which("nodejs")
    env = os.environ.copy()
    if not node and sys.platform == "win32" and env.get("LOCALAPPDATA"):
        electron = Path(env["LOCALAPPDATA"]) / "Programs" / "Microsoft VS Code" / "Code.exe"
        if electron.is_file():
            node = str(electron)
            env["ELECTRON_RUN_AS_NODE"] = "1"
    if not node:
        pytest.skip("Node.js is required to exercise the Director JavaScript")

    result = subprocess.run(
        [node, "-", str(ROOT / "api" / "index.html"), str(ROOT / "api" / "static" / "sportmonks_prefill.js")],
        input=script, capture_output=True, text=True, encoding="utf-8", env=env, timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_director_default_render_payload_and_inbox_commentary():
    html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")
    checkbox = re.search(r'<input\b[^>]*\bid="f_commentary_enabled"[^>]*>', html)
    assert checkbox is not None
    assert re.search(r"\bchecked\b", checkbox.group()) is not None

    script = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
const prefill = fs.readFileSync(process.argv[3], 'utf8');
function section(start, end) {
    const from = html.indexOf(start), to = html.indexOf(end, from);
    assert(from >= 0 && to > from);
    return html.slice(from, to);
}
const checked = /\bchecked\b/.test(html.match(/<input\b[^>]*\bid="f_commentary_enabled"[^>]*>/)[0]);
const elements = {
    playbookType: {value: 'open_play'},
    f_commentary_enabled: {checked},
    f_silent_preview: {checked: false},
    f_commentary_note: {value: ''},
    f_commentary_energy: {value: 'auto', options: ['auto', 'hype', 'calm'].map(value => ({value}))},
    renderBtn: {},
    videoPlayer: {style: {}, pause() {}},
    loadingOverlay: {style: {}},
    setupOverlay: {style: {}},
};
const document = {
    readyState: 'loading',
    getElementById: id => elements[id] || null,
    querySelectorAll: () => [],
    addEventListener() {},
};
let sent;
const context = {
    document, console, window: {},
    getSelectedViewAndSide: () => ({view_id: 'front_view', goal_side: 'away'}),
    getActiveFaceMode: () => 'auto',
    getAttackingAndDefendingClubIds: () => ({atkId: 'home', defId: 'away'}),
    getPlayerValue: () => '',
    CLUBS: {}, openPlayMode: 'sequencer', playerTracks: {},
    activePlayerTrackId: null, sequencerSteps: [], activeSequencerAnchor: null,
    sequencerPreflightWarnings: [], ballSpawn: null,
    renderForm: () => { elements.f_commentary_enabled.checked = checked; },
    updateStatus() {},
    fetch: async (url, options) => {
        assert.strictEqual(url, '/api/v1/playbook');
        sent = JSON.parse(options.body);
        return {ok: false, json: async () => ({detail: 'test'})};
    },
};
vm.createContext(context);
vm.runInContext(prefill, context);
vm.runInContext(section('        function buildPayload(', '        function openFinesseAnchorTool()'), context);
vm.runInContext(section('        async function startRender(', '        async function sendToColab()'), context);
vm.runInContext(section('        function syncPlayerTracksToSteps()', '        function onSequencerPlayerNameSelect('), context);
vm.runInContext(section('        function updateTrackActionField(', '        function startSettingTrackAnchor('), context);
vm.runInContext(section('        function onSequencerPlayerNameSelect(', '        function buildSequencerPlayerSelectorHTML('), context);
context.showSequencerToast = () => {};
context.renderPlayerTracksUI = () => {};
(async () => {
    await context.startRender();
    assert.strictEqual(sent.commentary_enabled, true);
    assert.strictEqual(sent.audio.commentary_enabled, true);
    assert.strictEqual(sent.commentary_energy, 'auto');
    context.window.SportmonksPrefill.hydrateExternalGoal({
        playbook: {playbook_type: 'open_play', commentary_enabled: false,
                   commentary_note: 'Inbox', commentary_energy: 'hype'},
    });
    elements.f_commentary_note.value = 'Director';
    elements.f_commentary_energy.value = 'calm';
    await context.startRender();
    assert.strictEqual(sent.commentary_enabled, true);
    assert.strictEqual(sent.audio.commentary_enabled, true);
    assert.strictEqual(sent.commentary_note, 'Director');
    assert.strictEqual(sent.commentary_energy, 'calm');
    assert.strictEqual(sent.match_context.commentary_note, 'Director');
    assert.strictEqual(sent.match_context.commentary_energy, 'calm');
    assert.strictEqual(context.buildPayload({silentPreview: true}).commentary_enabled, false);
    assert.strictEqual(context.buildPayload({silentPreview: true}).silent_preview, true);
    assert.strictEqual(context.buildPayload().commentary_enabled, true);
    elements.f_commentary_enabled.checked = false;
    assert.strictEqual(context.buildPayload().commentary_enabled, false);
    context.window.SportmonksPrefill.hydrateExternalGoal({
        playbook: {
            playbook_type: 'open_play', ball_spawn: {actor_id: 'eggestein'},
            steps: [
                {step_type: 'tackle', actor: 'posch', secondary_actor: 'eggestein', tackle_style: 'slide',
                 start_pos: {x: 1200, y: 920}, target_pos: {x: 1400, y: 900},
                 camera_focus: 'actor:posch', camera_zoom: 1.2},
                {step_type: 'carry', actor: 'koenigsdoerffer'},
            ],
        },
    });
    const tackle = context.buildPayload().player_tracks.p1.actions[0];
    assert.strictEqual(tackle.secondary_actor, 'eggestein');
    assert.strictEqual(tackle.tackle_style, 'slide');
    assert.strictEqual(tackle.target_pos.x, 1400);
    assert.strictEqual(tackle.camera_focus, 'actor:posch');
    assert.strictEqual(tackle.camera_zoom, 1.2);
    assert.strictEqual(context.playerTracks.p1.spawn_pos.x, 1200);
    assert.strictEqual(context.sequencerSteps[0].secondary_actor, 'eggestein');
    assert.strictEqual(context.sequencerSteps[0].camera_focus, 'actor:posch');
    assert.strictEqual(context.sequencerSteps[0].camera_zoom, 1.2);
    context.updateTrackActionField('p1', 0, 'camera_focus', 'self');
    assert.strictEqual(context.sequencerSteps[0].camera_focus, 'actor:posch');
    context.onSequencerPlayerNameSelect('p1', 'stark', 'Stark');
    assert.strictEqual(context.sequencerSteps[0].camera_focus, 'actor:stark');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    _run_director_javascript(script)


def test_director_stage_edge_warnings_and_canvas_boundaries():
    script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
function section(start, end) {
    const from = html.indexOf(start), to = html.indexOf(end, from);
    assert(from >= 0 && to > from);
    return html.slice(from, to);
}
const warnings = {
    items: [],
    set innerHTML(value) { this.items = []; },
    appendChild(item) { this.items.push(item.textContent); },
};
const canvas = {dataset: {}, addEventListener() {}};
const document = {
    getElementById: id => ({setupCanvas: canvas, op_preflight_warnings: warnings}[id] || null),
    createElement: () => ({style: {}}),
};
let view = 'front_view';
const context = {
    document, window: {},
    getSelectedViewAndSide: () => ({view_id: view}),
    resolveBallSpawnActorPoint: id => context.playerTracks[id]?.spawn_pos,
    formatPlayerLabel: id => id,
    drawArrowHead() {},
    activePlayerTrackId: 'a', activeSequencerAnchor: null,
    ballSpawn: {actor_id: 'b'},
    sequencerPreflightWarnings: ['Bestehend'],
    playerTracks: {
        a: {spawn_pos: {x: 120, y: 900}, actions: [{action_type: 'tackle', target_pos: {x: 2441, y: 900}}]},
        b: {spawn_pos: {x: 119, y: 900}, actions: []},
        c: {spawn_pos: {x: 2440, y: 900}, actions: []},
        d: {spawn_pos: {x: 450, y: 900}, actions: []},
    },
};
vm.createContext(context);
vm.runInContext(section('        function imgToCanvas(', '        function drawAnchorDots()'), context);
vm.runInContext(section('        function getStageEdgeMarkers()', '        function renderPlayerTracksUI()'), context);
vm.runInContext(section('        function bindBallSpawnDrag(', '        function getOpenPlaySteps()'), context);
const calls = [];
const ctx = new Proxy({}, {
    get: (obj, key) => obj[key] || ((...args) => { if (['strokeRect', 'arc', 'fillText'].includes(key)) calls.push([key, ...args]); }),
    set: (obj, key, value) => (obj[key] = value, true),
});
const mapping = {drawWidth: 2560, drawHeight: 1440, offsetX: 0, offsetY: 0};
context.drawSequencerRoute(ctx, mapping);
assert(!calls.some(c => c[0] === 'strokeRect'));
assert.strictEqual(calls.filter(c => c[0] === 'arc' && c[3] === 19).length, 3);
assert.strictEqual(calls.filter(c => c[0] === 'fillText' && c[1] === 'Am Bühnenrand').length, 3);
assert.strictEqual(warnings.items.length, 4);
assert(warnings.items.some(text => text.includes('Bestehend')));
assert(warnings.items.some(text => text.includes('Tackle-Kontakt') && text.includes('Am Bühnenrand')));
view = 'side_view';
calls.length = 0;
context.drawSequencerRoute(ctx, mapping);
assert.strictEqual(context.getStageEdgeMarkers().length, 3);
assert(!calls.some(c => c[0] === 'strokeRect'));
assert.strictEqual(warnings.items.length, 4);
"""
    _run_director_javascript(script)


def test_tackle_long_approach_is_not_capped():
    from math import hypot

    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    for style in ("stand", "slide"):
        timeline = generate_timeline_from_playbook({
            "playbook_type": "open_play",
            "view": "side_view",
            "home_team": "werder_bremen",
            "away_team": "mainz_05",
            "attacking_team": "werder_bremen",
            "cast": {"striker": "fullkrug", "defender": "stark", "gk": "bredlow"},
            "ball_spawn": {"x": 1300, "y": 900},
            "steps": [{
                "step_type": "tackle",
                "actor": "stark",
                "secondary_actor": "kohr",
                "tackle_style": style,
                "start_pos": {"x": 900, "y": 900},
                "target_pos": {"x": 1300, "y": 900},
            }],
        })
        tackler = next(entity for entity in timeline["entities"] if entity.get("player_id") == "stark")
        approach = next(action for action in tackler["actions"] if action["action_id"] == "fast_run")
        endpoint = approach["routes"][-1]
        tackle_action = next(action for action in tackler["actions"] if action["action_id"] != "fast_run")
        contact_route = tackle_action["routes"][1] if style == "slide" else {"x": 0, "y": 0}
        distance = hypot(endpoint["x"] + contact_route["x"], endpoint["y"] + contact_route["y"])
        assert distance > 200
        assert approach["duration_sec"] > 0.45
        contact = timeline["props"][0]["mode_timeline"][0]["anim"]["pos"][1]["t"]
        offset = (7 if style == "stand" else 18) / 30
        assert abs(contact - (approach["duration_sec"] + offset)) < 0.002
        assert contact == pytest.approx(distance / 250, abs=0.002)


@pytest.mark.parametrize("source", ["steps", "tracks", "tracks_ball_carrier", "steps_no_ball", "tracks_no_ball"])
@pytest.mark.parametrize("style", ["stand", "slide"])
def test_tackle_uses_ball_carrier_as_opponent_and_ground_pass(source, style):
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.timeline_to_composite import _sample_pos_at_t

    playbook = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "cast": {"striker": "koenigsdoerffer", "defender": "posch", "gk": "atubolu"},
        "ball_spawn": {"actor_id": "eggestein"},
    }
    tackle = {
        "actor": "posch",
        "secondary_actor": "eggestein",
        "tackle_style": style,
        "start_pos": {"x": 2100, "y": 950},
        "target_pos": {"x": 1300, "y": 900},
    }
    carry = {
        "actor": "koenigsdoerffer",
        "start_pos": {"x": 1400, "y": 900},
        "target_pos": {"x": 1450, "y": 850},
    }
    if source.endswith("_no_ball"):
        del playbook["ball_spawn"]
    if source.startswith("steps"):
        playbook["steps"] = [
            {"step_type": "tackle", **tackle},
            {"step_type": "carry", **carry},
        ]
    else:
        action = {"action_type": "tackle", **tackle}
        if source == "tracks_ball_carrier":
            del action["secondary_actor"]
        playbook["player_tracks"] = {
            "p1": {"player_id": "posch", "team_role": "attack", "spawn_pos": tackle["start_pos"], "actions": [action]},
            "p2": {"player_id": "koenigsdoerffer", "team_role": "attack", "spawn_pos": carry["start_pos"],
                   "actions": [{"action_type": "carry", **carry}]},
        }

    timeline = generate_timeline_from_playbook(playbook)
    players = {entity["player_id"]: entity for entity in timeline["entities"] if entity.get("player_id")}
    assert "eggestein" in players
    assert players["eggestein"]["club_id"] == "sc_freiburg"
    assert players["eggestein"]["kit_id"] == "away"
    assert any(action["action_id"] == "get_tackled" for action in players["eggestein"]["actions"])
    assert all(action["action_id"] != "get_tackled" for action in players["koenigsdoerffer"]["actions"])
    assert players["posch"]["spawn_offset"]["x"] > 1685
    passes = [segment for segment in timeline["props"][0]["mode_timeline"] if segment.get("pass_type") == "ground"]
    assert len(passes) == 1
    assert all(0.0 < (float(key["ground_y"]) - float(key["y"])) <= 15.0 for key in passes[0]["anim"]["pos"])
    duration = passes[0]["t_end"] - passes[0]["t_start"]
    for i in range(11):
        _, y, ground_y = _sample_pos_at_t(passes[0], duration * i / 10)
        assert 0.0 < (ground_y - y) <= 15.0


def test_untracked_ball_spawn_actor_is_visible_without_tackle():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play",
        "view": "front_view",
        "ball_spawn": {"actor_id": "eggestein"},
        "steps": [{"step_type": "carry", "actor": "posch", "target_pos": {"x": 1350, "y": 900}}],
    })
    victim = next(entity for entity in timeline["entities"] if entity.get("player_id") == "eggestein")
    assert victim["actions"][0]["action_id"] == "idle"
    assert victim["spawn_offset"]["x"] == 1280


@pytest.mark.parametrize("x", [450, 2100])
def test_tackle_track_spawns_remain_at_requested_position(x):
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "ball_spawn": {"actor_id": "eggestein"},
        "player_tracks": {
            "p1": {"player_id": "posch", "spawn_pos": {"x": x, "y": 900},
                   "actions": [{"action_type": "tackle", "secondary_actor": "eggestein",
                                "target_pos": {"x": x, "y": 900}}]},
            "p2": {"player_id": "koenigsdoerffer", "spawn_pos": {"x": x, "y": 900},
                   "actions": [{"action_type": "carry", "target_pos": {"x": 1300, "y": 900}}]},
        },
    })
    tackler = next(entity for entity in timeline["entities"] if entity.get("player_id") == "posch")
    assert tackler["spawn_offset"]["x"] == pytest.approx(x, abs=50)


def test_tackler_with_prior_action_preserves_spawn():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "steps": [
            {"step_type": "run", "actor": "posch", "start_pos": {"x": 2100, "y": 900},
             "target_pos": {"x": 1400, "y": 900}},
            {"step_type": "tackle", "actor": "posch", "secondary_actor": "eggestein",
             "target_pos": {"x": 1300, "y": 900}},
        ],
    })
    tackler = next(entity for entity in timeline["entities"] if entity.get("player_id") == "posch")
    assert tackler["spawn_offset"]["x"] == pytest.approx(2100)


def test_portrait_camera_follows_left_tackle_and_stays_inside_stage():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.timeline_to_composite import _build_camera_track, _sample_anim_at_time
    from engine.worker_composite_layers import _camera_viewport_at

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play", "view": "front_view", "aspect_ratio": "9:16",
        "ball_spawn": {"x": 450, "y": 900},
        "steps": [
            {"step_type": "tackle", "actor": "posch", "secondary_actor": "eggestein",
             "start_pos": {"x": 450, "y": 900}, "target_pos": {"x": 490, "y": 900}},
            {"step_type": "carry", "actor": "koenigsdoerffer",
             "start_pos": {"x": 900, "y": 900}, "target_pos": {"x": 1200, "y": 850}},
            {"step_type": "finish", "actor": "koenigsdoerffer", "outcome": "goal"},
        ],
    })
    track = timeline["camera_track"]
    assert timeline["camera_track_source"] == "virtual_broadcast"
    assert track[0]["x"] == pytest.approx(450, abs=5)
    assert max(key["x"] for key in track) > 1050
    xs = [_sample_anim_at_time(track, i / 10, "x") for i in range(int(timeline["duration_sec"] * 10) + 1)]
    assert max(abs(b - a) for a, b in zip(xs, xs[1:])) < 100
    camera = _build_camera_track(track, {}, [], timeline["duration_sec"], out_w=1440, out_h=2560)
    for i in range(int(timeline["duration_sec"] * 30) + 1):
        cx = _sample_anim_at_time(track, i / 30, "x")
        cy = _sample_anim_at_time(track, i / 30, "y")
        zoom = _sample_anim_at_time(track, i / 30, "zoom")
        assert 405 / zoom - 1e-8 <= cx <= 2560 - 405 / zoom + 1e-8
        assert 720 / zoom - 1e-8 <= cy <= 1440 - 720 / zoom + 1e-8
        x, y, w, h, _ = _camera_viewport_at(camera, 2560, 1440, i / 30)
        assert x >= 0 and y >= 0 and x + w <= 2560.0001 and y + h <= 1440.0001


@pytest.mark.parametrize("source", ["steps", "tracks"])
def test_portrait_camera_explicit_actor_focus_switch(source):
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.timeline_to_composite import _sample_anim_at_time

    playbook = {
        "playbook_type": "open_play", "view": "front_view", "aspect_ratio": "9:16",
        "ball_spawn": {"x": 450, "y": 900},
    }
    if source == "steps":
        playbook["steps"] = [
            {"step_type": "carry", "actor": "posch", "start_pos": {"x": 450, "y": 900},
             "target_pos": {"x": 600, "y": 900}},
            {"step_type": "idle", "actor": "koenigsdoerffer", "start_pos": {"x": 1800, "y": 900},
             "duration": 2, "camera_focus": "actor:koenigsdoerffer", "camera_zoom": 1.2},
        ]
    else:
        playbook["player_tracks"] = {
            "p1": {"player_id": "posch", "spawn_pos": {"x": 450, "y": 900},
                   "actions": [{"action_type": "carry", "target_pos": {"x": 600, "y": 900}}]},
            "p2": {"player_id": "koenigsdoerffer", "spawn_pos": {"x": 1800, "y": 900},
                   "actions": [{"action_type": "idle", "duration": 2,
                                "camera_focus": "actor:koenigsdoerffer", "camera_zoom": 1.2}]},
        }
    timeline = generate_timeline_from_playbook(playbook)
    switch = timeline["metadata"]["camera_steps"][1]["t"]
    track = timeline["camera_track"]
    before = max((key for key in track if key["t"] < switch), key=lambda key: key["t"])
    after = next(key for key in track if key["t"] >= switch + 1.0)
    assert before["x"] < 800
    assert after["x"] > 1700
    assert after["zoom"] == pytest.approx(1.2, abs=0.01)
    xs = [_sample_anim_at_time(track, i / 10, "x") for i in range(int(timeline["duration_sec"] * 10) + 1)]
    assert max(abs(b - a) for a, b in zip(xs, xs[1:])) < 400


def test_portrait_camera_keeps_hud_after_viewport(tmp_path):
    from engine.worker_composite_layers import build

    job = {
        "fps": 30, "duration_sec": 1.0, "out_mp4": str(tmp_path / "output.mp4"),
        "canvas": {"w": 2560, "h": 1440}, "layers": [], "video_encoder": "libx264",
        "camera": {"w": 1440, "h": 2560, "anim": {
            "pos": [{"t": 0, "x": 450, "y": 720}, {"t": 1, "x": 800, "y": 720}],
            "zoom": [{"t": 0, "zoom": 1.0}, {"t": 1, "zoom": 1.15}],
        }},
        "ui_elements": [
            {"type": "drawbox", "sub_type": subtype, "x": "0", "y": "0",
             "w": "10", "h": "10", "color": "white", "t": "fill"}
            for subtype in ("creator_scorebug_base", "creator_goal_flash", "goal_lower_third")
        ],
    }
    _, graph, _ = build(job, "ffmpeg", {})
    assert "[cam_final]drawbox" in graph
    assert "[with_ui_0]drawbox" in graph
    assert "[with_ui_1]drawbox" in graph


def test_composite_preserves_timeline_camera_and_broadcast_overlays(tmp_path, monkeypatch):
    from config.path_resolver import load_paths_config
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline import timeline_to_composite

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play", "view": "side_view", "aspect_ratio": "9:16",
        "home_team": "werder_bremen", "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen", "ball_spawn": {"x": 900, "y": 900},
        "steps": [{"step_type": "finish", "actor": "fullkrug", "outcome": "goal",
                   "start_pos": {"x": 900, "y": 900}}],
    })
    paths = load_paths_config(ROOT / "config" / "paths_config.json")
    paths["videos_output_dir"] = str(tmp_path)

    def unexpected_override(**kwargs):
        pytest.fail("Composite must not replace the timeline-owned camera")

    monkeypatch.setattr(timeline_to_composite, "_apply_side_view_celebration_zoom", unexpected_override)
    job = timeline_to_composite.generate_composite_job(timeline, paths)
    assert len(job["camera"]["anim"]["pos"]) >= len(timeline["camera_track"])
    assert abs(float(job["camera"]["anim"]["pos"][0]["x"]) - float(timeline["camera_track"][0]["x"])) < 1.0
    subtypes = {element.get("sub_type") for element in job["ui_elements"]}
    assert {"creator_scorebug_base", "creator_goal_flash", "goal_lower_third"} <= subtypes


def test_portrait_camera_clamps_zoomed_viewport_at_stage_edges():
    from types import SimpleNamespace

    from pipeline.broadcast_camera import build_broadcast_camera
    from pipeline.timeline_to_composite import _sample_anim_at_time

    timeline = {
        "duration_sec": 3.0,
        "metadata": {"camera_steps": [
            {"t": 0, "focus": "ball", "zoom": 1.0},
            {"t": 1, "focus": "ball", "zoom": 1.2},
        ]},
        "props": [{"prop_entity_id": "ball", "anim": {"pos": [
            {"t": 0, "x": 0, "y": 0}, {"t": 3, "x": 2560, "y": 1440}
        ]}}],
    }
    track = build_broadcast_camera(timeline, SimpleNamespace(goal_targets={}))
    for i in range(91):
        x, y, z = (_sample_anim_at_time(track, i / 30, key) for key in ("x", "y", "zoom"))
        assert 405 / z - 1e-8 <= x <= 2560 - 405 / z + 1e-8
        assert 720 / z - 1e-8 <= y <= 1440 - 720 / z + 1e-8


def test_portrait_camera_goal_focus_and_eased_actor_routes():
    from types import SimpleNamespace

    from pipeline.broadcast_camera import _sample_actor, build_broadcast_camera

    actor = {
        "player_id": "posch", "spawn_offset": {"x": 450, "y": 900},
        "actions": [{"duration_sec": 2, "routes": [
            {"t": 0, "x": 0, "y": 0, "ease": "ease_in"},
            {"t": 2, "x": 1000, "y": 0}
        ]}],
    }
    assert _sample_actor(actor, 1)[0] == pytest.approx(450 + 1000 * (1 - 2 ** -0.5))
    timeline = {
        "duration_sec": 3,
        "entities": [actor],
        "props": [{"prop_entity_id": "ball", "anim": {"pos": [
            {"t": 0, "x": 450, "y": 900}, {"t": 3, "x": 450, "y": 900}
        ]}}],
        "metadata": {"camera_steps": [
            {"t": 0, "focus": "ball"}, {"t": 1, "focus": "goal"}
        ]},
    }
    track = build_broadcast_camera(timeline, SimpleNamespace(goal_targets={"goal_middle": {"x": 1700, "y": 720}}))
    assert track[0]["x"] == 450
    assert track[-1]["x"] == pytest.approx(1700, abs=5)


def test_explicit_static_portrait_camera_remains_static():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play", "view": "front_view", "aspect_ratio": "9:16",
        "camera_mode": "static", "ball_spawn": {"x": 450, "y": 900},
        "steps": [{"step_type": "carry", "actor": "posch",
                   "start_pos": {"x": 450, "y": 900}, "target_pos": {"x": 1100, "y": 900}}],
    })
    assert timeline.get("camera_track_source") != "virtual_broadcast"
    assert all(key["x"] == 1280 for key in timeline["camera_track"])


@pytest.mark.parametrize("action_type", ["pass", "clearance_fail"])
def test_synchronized_receiver_camera_focus_survives_conversion(action_type):
    from pipeline.core.pitch import get_pitch_for_view
    from pipeline.resolvers.open_play_steps import convert_player_tracks_to_steps

    tracks = {
        "p1": {"player_id": "posch", "spawn_pos": {"x": 450, "y": 900}, "actions": [
            {"action_type": action_type, "target_actor": "koenigsdoerffer", "target_sync": "receiver_run"}
        ]},
        "p2": {"player_id": "koenigsdoerffer", "spawn_pos": {"x": 1200, "y": 900}, "actions": [
            {"action_type": "run", "target_pos": {"x": 1400, "y": 900},
             "camera_focus": "actor:koenigsdoerffer", "camera_zoom": 1.2}
        ]},
    }
    step = next(s for s in convert_player_tracks_to_steps(tracks, get_pitch_for_view("front_view", "home"))
                if s.step_type == action_type)
    assert step.camera_focus == "actor:koenigsdoerffer"
    assert step.camera_zoom == 1.2


@pytest.mark.parametrize("with_defense_track", [False, True])
def test_untracked_tackle_opponent_uses_opposite_team_kit(with_defense_track):
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    playbook = {
        "playbook_type": "open_play",
        "view": "front_view",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "cast": {"defender": "posch"},
    }
    if with_defense_track:
        playbook["player_tracks"] = {
            "p1": {"player_id": "posch", "team_role": "defense", "spawn_pos": {"x": 1300, "y": 900},
                   "actions": [{"action_type": "tackle", "secondary_actor": "opponent_unregistered",
                                "target_pos": {"x": 1320, "y": 900}}]},
        }
    else:
        playbook["steps"] = [
            {"step_type": "tackle", "actor": "posch", "secondary_actor": "opponent_unregistered",
             "target_pos": {"x": 1320, "y": 900}},
        ]
    timeline = generate_timeline_from_playbook(playbook)
    opponent = next(entity for entity in timeline["entities"] if entity.get("player_id") == "opponent_unregistered")
    assert opponent["club_id"] == ("mainz_05" if with_defense_track else "sc_freiburg")
    assert opponent["kit_id"] == ("home" if with_defense_track else "away")


def test_front_view_tackle_ball_spawn_stays_midfield_and_ground_pass():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.core.pitch import get_pitch_for_view

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play",
        "view": "front_view",
        "goal_side": "home",
        "home_team": "1. fsv mainz 05",
        "away_team": "sc_freiburg",
        "attacking_team": "1. fsv mainz 05",
        "cast": {
            "striker": "koenigsdoerffer",
            "defender": "kohr",
            "gk": "atubolu",
        },
        "ball_spawn": {"actor_id": "eggestein"},
        "steps": [
            {
                "step_type": "tackle",
                "actor": "kohr",
                "secondary_actor": "eggestein",
                "tackle_style": "stand",
                "target_pos": [0.0, 0.0],
            },
            {
                "step_type": "carry",
                "actor": "koenigsdoerffer",
                "start_pos": [4.0, 0.0],
                "target_pos": [8.0, 0.0],
            },
        ],
    })

    pitch = get_pitch_for_view("front_view", "home")
    kohr = next(entity for entity in timeline["entities"] if entity.get("player_id") == "kohr")
    eggestein = next(entity for entity in timeline["entities"] if entity.get("player_id") == "eggestein")

    for entity in (kohr, eggestein):
        spawn = entity["spawn_offset"]
        lx, ly = pitch.screen_to_logical(float(spawn["x"]), float(spawn["y"]))
        assert abs(lx) < 20.0
        assert abs(ly) < 20.0

    ground_pass_segments = [
        segment for segment in timeline["props"][0]["mode_timeline"]
        if segment.get("pass_type") == "ground"
    ]
    assert ground_pass_segments
    for segment in ground_pass_segments:
        assert segment.get("z") == 0.0
        assert all(
            0.0 < (float(pos["ground_y"]) - float(pos["y"])) <= 25.0
            for pos in segment["anim"]["pos"]
        )


def test_ball_spawn_actor_tackle_shares_exact_contact_anchor():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play",
        "view": "side_view",
        "home_team": "1. fsv mainz 05",
        "away_team": "sc_freiburg",
        "attacking_team": "1. fsv mainz 05",
        "cast": {
            "striker": "koenigsdoerffer",
            "defender": "kohr",
            "gk": "atubolu",
        },
        "ball_spawn": {"actor_id": "eggestein"},
        "steps": [
            {
                "step_type": "tackle",
                "actor": "kohr",
                "secondary_actor": "eggestein",
                "tackle_style": "stand",
                "target_pos": [0.0, 0.0],
            },
            {
                "step_type": "carry",
                "actor": "koenigsdoerffer",
                "start_pos": [4.0, 0.0],
                "target_pos": [8.0, 0.0],
            },
        ],
    })

    tackler = next(entity for entity in timeline["entities"] if entity.get("player_id") == "kohr")
    victim = next(entity for entity in timeline["entities"] if entity.get("player_id") == "eggestein")
    assert tackler["actions"]
    assert victim["actions"]

    tackle_action = next(action for action in tackler["actions"] if action.get("frame_sequence"))
    preceding_tackler_dur = sum(
        float(action["duration_sec"])
        for action in tackler["actions"][:tackler["actions"].index(tackle_action)]
    )
    t_contact = round(preceding_tackler_dur + 7.0 / 30.0, 3)
    assert tackle_action["frame_sequence"][7] == 15

    victim_get_tackled = next(
        i for i, action in enumerate(victim["actions"])
        if action["action_id"] == "get_tackled"
    )
    victim_contact = sum(
        float(action["duration_sec"])
        for action in victim["actions"][:victim_get_tackled]
    )
    assert abs(victim_contact - t_contact) <= 0.01

    ball_segments = timeline["props"][0]["mode_timeline"]
    contact_segments = [
        segment for segment in ball_segments
        if any(abs(float(pos.get("t", -1.0)) - t_contact) <= 0.01 for pos in segment.get("anim", {}).get("pos", []))
    ]
    assert contact_segments
    contact_key = next(
        pos for segment in contact_segments
        for pos in segment.get("anim", {}).get("pos", [])
        if abs(float(pos.get("t", -1.0)) - t_contact) <= 0.01
    )
    assert 0.0 < (float(contact_key["ground_y"]) - float(contact_key["y"])) <= 15.0

    t_recover = round(t_contact + 0.35, 3)
    ground_pass_segment = next(
        segment for segment in ball_segments
        if abs(float(segment.get("t_start", -1.0)) - t_recover) <= 0.02
    )
    assert all(
        0.0 < (float(pos["ground_y"]) - float(pos["y"])) <= 15.0
        for pos in ground_pass_segment["anim"]["pos"]
    )


def test_tackle_contact_drives_victim_and_auto_ground_pass_to_counter_actor():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play",
        "view": "side_view",
        "home_team": "1. fsv mainz 05",
        "away_team": "werder_bremen",
        "attacking_team": "1. fsv mainz 05",
        "cast": {
            "striker": "koenigsdoerffer",
            "defender": "prass",
            "gk": "zetterer",
        },
        "steps": [
            {
                "step_type": "tackle",
                "actor": "prass",
                "secondary_actor": "eggestein",
                "tackle_style": "stand",
                "target_pos": [0.0, 0.0],
            },
            {
                "step_type": "carry",
                "actor": "koenigsdoerffer",
                "start_pos": [4.0, 0.0],
                "target_pos": [8.0, 0.0],
            },
        ],
    })

    tackler = next(entity for entity in timeline["entities"] if entity.get("player_id") == "prass")
    tackle_action = next(action for action in tackler["actions"] if action.get("frame_sequence"))
    preceding_tackler_dur = sum(
        float(action["duration_sec"])
        for action in tackler["actions"][:tackler["actions"].index(tackle_action)]
    )
    t_contact = round(preceding_tackler_dur + 7.0 / 30.0, 3)

    victim = next(entity for entity in timeline["entities"] if entity.get("player_id") == "eggestein")
    get_tackled_index = next(
        i for i, action in enumerate(victim["actions"])
        if action["action_id"] == "get_tackled"
    )
    victim_contact = sum(
        float(action["duration_sec"])
        for action in victim["actions"][:get_tackled_index]
    )
    assert abs(victim_contact - t_contact) <= 0.01

    t_recover = round(t_contact + 0.35, 3)
    ball_segments = timeline["props"][0]["mode_timeline"]
    ground_pass_segment = next(
        segment for segment in ball_segments
        if len(segment.get("anim", {}).get("pos", [])) >= 2
        and abs(float(segment.get("t_start", -1.0)) - t_recover) <= 0.02
    )
    pass_pos_keys = ground_pass_segment["anim"]["pos"]
    assert all(
        0.0 < (float(key["ground_y"]) - float(key["y"])) <= 15.0
        for key in pass_pos_keys
    )
    assert 0.0 < (float(pass_pos_keys[-1]["ground_y"]) - float(pass_pos_keys[-1]["y"])) <= 15.0


def test_standing_tackle_ping_pong_and_recovery_handoff():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.core.pitch import get_pitch_for_view
    from pipeline.timeline_to_composite import _build_inline_sequence
    from pipeline.resolvers.open_play_steps import convert_player_tracks_to_steps

    pitch = get_pitch_for_view("side_view", "home")
    converted_steps = convert_player_tracks_to_steps(
        {
            "stark": {
                "player_id": "stark",
                "role": "defender",
                "actions": [{
                    "action_type": "tackle",
                    "secondary_actor": "kohr",
                    "tackle_style": "stand",
                    "target_pos": [0.0, 0.0],
                }],
            },
            "kohr": {"player_id": "kohr", "role": "striker", "actions": []},
        },
        pitch,
    )
    assert converted_steps[0].tackle_style == "stand"

    timeline = generate_timeline_from_playbook({
        "playbook_type": "open_play",
        "view": "side_view",
        "home_team": "werder_bremen",
        "away_team": "mainz_05",
        "attacking_team": "werder_bremen",
        "cast": {"striker": "fullkrug", "defender": "stark", "gk": "bredlow"},
        "steps": [
            {
                "step_type": "tackle",
                "actor": "stark",
                "secondary_actor": "kohr",
                "tackle_style": "stand",
                "target_pos": [0.0, 0.0],
            },
            {
                "step_type": "carry",
                "actor": "stark",
                "target_pos": [4.0, 0.0],
            },
        ],
    })

    tackler = next(entity for entity in timeline["entities"] if entity.get("player_id") == "stark")
    tackle_actions = [action for action in tackler["actions"] if action.get("frame_sequence")]
    assert len(tackle_actions) == 1
    tackle_action = tackle_actions[0]
    assert tackle_action["action_id"] in ("pass_l", "pass_r")
    assert tackle_action["frame_sequence"] == list(range(8, 16)) + list(range(14, 8, -1))
    rendered_sequence = _build_inline_sequence(tackler, ROOT / "config" / "actions")
    rendered_tackle_frames = [
        step["start_frame"]
        for step in rendered_sequence
        if step["action_id"] == tackle_action["action_id"]
    ]
    assert rendered_tackle_frames == tackle_action["frame_sequence"]
    winner_spawn = tackler["spawn_offset"]
    winner_contact_x = float(winner_spawn["x"])
    winner_contact_y = float(winner_spawn["y"])
    for prior_action in tackler["actions"][:tackler["actions"].index(tackle_action)]:
        routes = prior_action.get("routes") or []
        if routes:
            winner_contact_x += float(routes[-1].get("x", 0.0) or 0.0)
            winner_contact_y += float(routes[-1].get("y", 0.0) or 0.0)
    winner_contact = (winner_contact_x, winner_contact_y)
    victim = next(entity for entity in timeline["entities"] if entity.get("player_id") == "kohr")
    victim_spawn = victim["spawn_offset"]
    victim_contact_x = float(victim_spawn["x"])
    victim_contact_y = float(victim_spawn["y"])
    victim_gt_idx = next(i for i, a in enumerate(victim["actions"]) if a.get("action_id") == "get_tackled")
    for prior_action in victim["actions"][:victim_gt_idx]:
        routes = prior_action.get("routes") or []
        if routes:
            victim_contact_x += float(routes[-1].get("x", 0.0) or 0.0)
            victim_contact_y += float(routes[-1].get("y", 0.0) or 0.0)
    winner_contact_world = pitch.screen_to_logical(*winner_contact)
    victim_world = pitch.screen_to_logical(victim_contact_x, victim_contact_y)
    contact_spacing = ((winner_contact_world[0] - victim_world[0]) ** 2 + (winner_contact_world[1] - victim_world[1]) ** 2) ** 0.5
    assert abs(contact_spacing - 0.45) < 0.02

    preceding_dur = sum(
        float(action["duration_sec"])
        for action in tackler["actions"][:tackler["actions"].index(tackle_action)]
    )
    t_contact = preceding_dur + 7.0 / 30.0
    counter_start = timeline["metadata"]["step_start_times"][1]
    assert counter_start == round(t_contact + 0.35, 3)

    victim_actions = victim["actions"]
    get_tackled_index = next(i for i, action in enumerate(victim_actions) if action["action_id"] == "get_tackled")
    victim_contact = sum(float(action["duration_sec"]) for action in victim_actions[:get_tackled_index])
    assert abs(victim_contact - t_contact) <= 0.01

    ball_segment = timeline["props"][0]["mode_timeline"][0]
    assert abs(ball_segment["anim"]["pos"][1]["t"] - t_contact) <= 0.01
    assert 0.0 < (float(ball_segment["anim"]["pos"][1]["ground_y"]) - float(ball_segment["anim"]["pos"][1]["y"])) <= 15.0
    assert 0.0 < (float(ball_segment["anim"]["pos"][-1]["ground_y"]) - float(ball_segment["anim"]["pos"][-1]["y"])) <= 15.0


def test_open_play_tackle_preflight_warning_surfaces_in_canvas_anchors():
    from pipeline.core.director_prefill import _build_canvas_anchors

    anchors = _build_canvas_anchors({
        "playbook_type": "open_play",
        "view": "side_view",
        "steps": [
            {"step_type": "tackle", "actor": "stark", "target_pos": [0.0, 0.0]},
            {"step_type": "carry", "actor": "fullkrug", "start_pos": [0.1, 0.1], "target_pos": [4.0, 0.0]},
        ],
    })
    assert "ball_spawn" in anchors
    assert anchors["preflight_warnings"]
    assert "Pre-Flight" not in anchors["preflight_warnings"][0]


def test_paket_a_stateless_silent_preview_and_auto_watcher_guard():
    index_html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")
    prefill_js = (ROOT / "api" / "static" / "sportmonks_prefill.js").read_text(encoding="utf-8")
    watcher_py = (ROOT / "api" / "routes_live_watcher.py").read_text(encoding="utf-8")

    # 1. Stateless 1-click button in Director-UI, no persistent f_silent_preview checkbox or _audioIsMuted
    assert 'id="silentPreviewBtn"' in index_html
    assert "startRender({ silentPreview: true })" in index_html
    assert 'id="f_silent_preview"' not in index_html
    assert "const isMuted = window._audioIsMuted" not in index_html
    assert "f_silent_preview" not in prefill_js

    # 2. Auto-watcher cost guard remains silent_preview: bool = True
    assert "silent_preview: bool = True" in watcher_py


def test_paket_a_central_payload_normalizer_audio_and_tackle_actors():
    from pipeline.playbook_to_timeline import normalize_playbook_payload

    # 1. Silent preview overrides commentary_enabled consistently across top-level and audio dict
    norm_silent = normalize_playbook_payload({
        "playbook_type": "open_play",
        "silent_preview": True,
        "commentary_enabled": True,
        "audio": {"enabled": True, "commentary_enabled": True},
    })
    assert norm_silent["silent_preview"] is True
    assert norm_silent["commentary_enabled"] is False
    assert norm_silent["audio"]["commentary_enabled"] is False

    # 2. Regular render defaults to commentary_enabled=True and resolves ball_spawn + tackle secondary_actor
    norm_live = normalize_playbook_payload({
        "playbook_type": "open_play",
        "player_tracks": {
            "p1": {"player_id": "friedl"},
            "p2": {"player_id": "demirovic"},
        },
        "ball_spawn": {"actor_id": "p2"},
        "steps": [
            {"step_type": "tackle", "actor": "p1", "target_pos": [0.0, 0.0]},
        ],
    })
    assert norm_live["silent_preview"] is False
    assert norm_live["commentary_enabled"] is True
    assert norm_live["ball_spawn"]["actor_id"] == "demirovic"
    assert norm_live["steps"][0]["secondary_actor"] == "demirovic"


def test_paket_a_explicit_player_tracks_protected_from_ambient_separation():
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "home_gk_kit": "gk_away",
        "away_gk_kit": "gk_away",
        "ambient_crowd": "full",
        "player_tracks": {
            "p1": {
                "player_id": "lynen",
                "spawn_pos": {"x": 850.0, "y": 820.0},
                "actions": [{"action_type": "pass", "target_pos": {"x": 1150.0, "y": 820.0}}],
            },
            "p2": {
                "player_id": "fullkrug",
                "spawn_pos": {"x": 1150.0, "y": 820.0},
                "actions": [{"action_type": "finish", "target_pos": {"x": 413.0, "y": 860.0}}],
            },
        },
        "steps": [
            {"step_type": "pass", "actor": "lynen", "secondary_actor": "fullkrug", "start_pos": [850.0, 820.0], "target_pos": [1150.0, 820.0]},
            {"step_type": "finish", "actor": "fullkrug", "start_pos": [1150.0, 820.0], "target_pos": [413.0, 860.0], "outcome": "goal"},
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    lynen = next(e for e in tl["entities"] if e.get("player_id") == "lynen")
    assert abs(float(lynen["spawn_offset"]["x"]) - 850.0) < 2.0
    assert abs(float(lynen["spawn_offset"]["y"]) - 820.0) < 2.0
