# tests/test_live_event_ingest.py
import json
from pathlib import Path
import pytest

from engine.pipeline.core.event_ingest import (
    load_event_mapping_config,
    map_coordinates_to_logical,
    resolve_goal_target_from_event,
    convert_match_event_to_playbook,
    MatchEventPayload,
)
from engine.pipeline.core.audio_sfx import synthesize_commentary_voiceover
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from api.main import ingest_match_event


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_event_mapping_ssot_config_validity():
    """Verifies that config/engine/event_mapping.json is well-formed and contains all SSOT dimensions."""
    cfg = load_event_mapping_config(project_root=PROJECT_ROOT)
    assert "pitch_dimensions" in cfg
    assert cfg["pitch_dimensions"]["length_meters"] == 105.0
    assert cfg["pitch_dimensions"]["width_meters"] == 68.0

    assert "coordinate_systems" in cfg
    assert "normalized_100" in cfg["coordinate_systems"]
    assert "statsbomb_120_80" in cfg["coordinate_systems"]
    assert "logical_meters" in cfg["coordinate_systems"]

    assert "goal_target_thresholds" in cfg
    assert "event_type_rules" in cfg
    assert "shot_modifier_mappings" in cfg
    assert "panenka" in cfg["shot_modifier_mappings"]
    assert "short_corner" in cfg["shot_modifier_mappings"]


def test_ingest_freekick_layoff_event_to_playbook():
    """
    Verifies that a freekick event with layoff modifier translates cleanly
    into a validated FreekickPlaybook with delivery_type="layoff".
    """
    payload = MatchEventPayload(
        event_type="freekick",
        shot_modifier="layoff",
        coord_system="normalized_100",
        start_x=76.0,
        start_y=54.0,
        outcome="goal",
        shooter_id="kane",
        passer_id="kimmich",
        goalkeeper_id="bredlow",
        home_team="bayern_muenchen",
        away_team="werder_bremen",
        goal_mouth_y=47.5,
        goal_mouth_z=2.10,
        commentary_enabled=True,
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)

    assert pb["playbook_type"] == "freekick"
    assert pb["delivery_type"] == "layoff"
    assert pb["is_goal"] is True
    assert pb["cast"]["shooter"] == "kane"
    assert pb["cast"]["passer"] == "kimmich"
    assert pb["audio"]["commentary_enabled"] is True

    # Validate timeline generation from converted playbook
    tl = generate_timeline_from_playbook(pb)
    assert tl["render"]["playbook_type"] == "freekick"
    assert tl["goal_event"]["is_goal"] is True


def test_ingest_panenka_penalty_event_to_playbook():
    """
    Verifies that a penalty event with panenka modifier converts into a PenaltyPlaybook
    with shot_style="panenka" and maintains the Keeper Freeze Rule in timeline.
    """
    payload = MatchEventPayload(
        event_type="penalty",
        shot_modifier="panenka",
        coord_system="normalized_100",
        start_x=88.5,
        start_y=50.0,
        outcome="goal",
        shooter_id="kane",
        goalkeeper_id="bredlow",
        home_team="bayern_muenchen",
        away_team="werder_bremen",
        goal_mouth_y=50.0,
        goal_mouth_z=1.20,
        commentary_enabled=True,
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)

    assert pb["playbook_type"] == "penalty"
    assert pb["shot_style"] == "panenka"
    assert pb["ball_trajectory"] == "panenka"
    assert pb["target"] == "goal_middle"
    assert pb["is_goal"] is True

    tl = generate_timeline_from_playbook(pb)
    gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower()), None)
    assert gk_ent is not None
    freeze_action = gk_ent["actions"][-1]
    assert freeze_action.get("freeze") is True
    assert freeze_action.get("start_frame") is not None


def test_ingest_short_corner_event_to_playbook():
    """
    Verifies that a corner event with short_corner modifier converts into a CornerPlaybook
    with delivery_type="short", spawning the short receiver entity in timeline.
    """
    payload = MatchEventPayload(
        event_type="corner",
        shot_modifier="short_corner",
        coord_system="normalized_100",
        start_x=100.0,
        start_y=98.0,
        outcome="goal",
        shooter_id="kane",
        passer_id="kimmich",
        goalkeeper_id="bredlow",
        body_part="head",
        home_team="bayern_muenchen",
        away_team="werder_bremen",
        goal_mouth_y=48.0,
        goal_mouth_z=2.10,
        commentary_enabled=True,
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)

    assert pb["playbook_type"] == "corner"
    assert pb["delivery_type"] == "short"
    assert pb["finish_type"] == "header"
    assert pb["short_receiver"] is not None
    assert pb["short_receiver"] != pb["cast"]["kicker"]

    tl = generate_timeline_from_playbook(pb)
    srec_ent = next((e for e in tl.get("entities", []) if e.get("entity_id") == "player_short_receiver"), None)
    assert srec_ent is not None, "Short receiver entity must be present in corner timeline"


def test_ingest_open_play_through_ball_and_tackle():
    """
    Verifies that open play events translate to OpenPlayPlaybook with appropriate
    sequential steps (through ball sprint vs slide tackle clash).
    """
    # 1. Through ball event (StatsBomb 0..120x80 format)
    pb_through = convert_match_event_to_playbook(
        MatchEventPayload(
            event_type="open_play",
            shot_modifier="through_ball",
            coord_system="statsbomb_120_80",
            start_x=85.0,
            start_y=38.0,
            outcome="goal",
            shooter_id="kane",
            passer_id="musiala",
            goalkeeper_id="bredlow",
            home_team="bayern_muenchen",
            away_team="werder_bremen",
        ),
        project_root=PROJECT_ROOT,
    )
    assert pb_through["playbook_type"] == "open_play"
    step_types = [s["step_type"] for s in pb_through["steps"]]
    assert "pass" in step_types
    assert "finish" in step_types
    pass_step = next(s for s in pb_through["steps"] if s["step_type"] == "pass")
    assert pass_step["pass_style"] == "through_ball"

    # 2. Slide tackle event
    pb_tackle = convert_match_event_to_playbook(
        MatchEventPayload(
            event_type="tackle",
            shot_modifier="tackle",
            coord_system="normalized_100",
            start_x=65.0,
            start_y=50.0,
            passer_id="musiala",
            defender_id="stark",
            home_team="bayern_muenchen",
            away_team="werder_bremen",
        ),
        project_root=PROJECT_ROOT,
    )
    assert pb_tackle["playbook_type"] == "open_play"
    tackle_types = [s["step_type"] for s in pb_tackle["steps"]]
    assert "tackle" in tackle_types
    tackle_step = next(s for s in pb_tackle["steps"] if s["step_type"] == "tackle")
    assert tackle_step["actor"] == "stark"
    assert tackle_step["secondary_actor"] == "musiala"


@pytest.mark.anyio
async def test_api_match_event_ingest_endpoint():
    """
    Tests the FastAPI endpoint POST /api/v1/ingest/match_event directly,
    verifying playbook conversion and optional timeline generation.
    """
    payload = MatchEventPayload(
        event_type="penalty",
        shot_modifier="panenka",
        coord_system="normalized_100",
        start_x=88.5,
        start_y=50.0,
        outcome="goal",
        shooter_id="kane",
        goalkeeper_id="bredlow",
        home_team="bayern_muenchen",
        away_team="werder_bremen",
    )

    # 1. Without timeline generation
    res = await ingest_match_event(payload, generate_timeline=False)
    assert res["status"] == "ok"
    assert res["playbook_type"] == "penalty"
    assert "playbook" in res
    assert res["playbook"]["shot_style"] == "panenka"
    assert "timeline" not in res

    # 2. With timeline generation
    res_tl = await ingest_match_event(payload, generate_timeline=True)
    assert res_tl["status"] == "ok"
    assert "timeline" in res_tl
    assert res_tl["timeline"]["goal_event"]["is_goal"] is True


def test_commentary_tts_caching_and_offline_fallback():
    """
    Verifies that synthesize_commentary_voiceover:
    - Generates a valid audio file in assets/sfx/commentary_cache/
    - Caches based on text hash so subsequent identical requests are instant
    - Functions reliably in offline test mode without network/API keys
    """
    test_sentence = "Kane läuft an und verwandelt eiskalt!"
    voice = "commentator_de_male"

    # Call 1: Synthesizes and writes to cache
    path1, dur1 = synthesize_commentary_voiceover(
        text=test_sentence,
        voice_id=voice,
        project_root=PROJECT_ROOT,
        force_fallback=True,
    )
    assert path1.is_file(), f"Cached voiceover must exist at {path1}"
    assert dur1 > 0.5, "Duration must be positive"
    mtime1 = path1.stat().st_mtime

    # Call 2: Uses existing cache file without re-synthesizing
    path2, dur2 = synthesize_commentary_voiceover(
        text=test_sentence,
        voice_id=voice,
        project_root=PROJECT_ROOT,
        force_fallback=False,
    )
    assert path1 == path2, "Must return identical cache path"
    assert abs(dur1 - dur2) < 0.001, "Duration must match"
    assert path2.stat().st_mtime == mtime1, "File mtime must not change on cache hit"
