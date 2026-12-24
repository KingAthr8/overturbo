# tests/test_live_event_ingest.py
import json
import copy
from pathlib import Path
import pytest

from engine.pipeline.core.event_ingest import (
    load_event_mapping_config,
    map_coordinates_to_logical,
    resolve_goal_target_from_event,
    convert_match_event_to_playbook,
    MatchEventPayload,
    LOCAL_CORE15,
)
from engine.pipeline.core.audio_sfx import synthesize_commentary_voiceover
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines
from engine.pipeline.core.pitch import resolve_physical_source_view, transform_playbook_between_views
from engine.pipeline.timeline_to_composite import generate_composite_job
from config.path_resolver import load_paths_config
from engine.pipeline.core.celebration_closeup import build_celebration_closeup_job_config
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


def test_explicit_receiver_and_rebound_shooter_ids_are_preserved():
    pb_through = convert_match_event_to_playbook(
        MatchEventPayload(
            event_type="open_play",
            shot_modifier="through_ball",
            coord_system="statsbomb_120_80",
            start_x=85.0,
            start_y=38.0,
            outcome="goal",
            shooter_id="fullkrug",
            passer_id="njinmah",
            receiver_id="dinkci",
            target_player_id="dinkci",
            goalkeeper_id="fernandes",
            defender_id="bornauw",
            home_team="werder_bremen",
            away_team="hamburger_sv",
        ),
        project_root=PROJECT_ROOT,
    )
    pass_step = next(s for s in pb_through["steps"] if s["step_type"] == "pass")
    finish_step = next(s for s in pb_through["steps"] if s["step_type"] == "finish")
    assert pass_step["secondary_actor"] == "dinkci"
    assert finish_step["actor"] == "dinkci"

    pb_rebound = convert_match_event_to_playbook(
        MatchEventPayload(
            event_type="open_play",
            shot_modifier="rebound_gk",
            coord_system="statsbomb_120_80",
            start_x=108.0,
            start_y=40.0,
            end_x=113.0,
            end_y=37.5,
            outcome="goal",
            initial_shooter_id="fullkrug",
            second_shooter_id="dinkci",
            shooter_id="fullkrug",
            goalkeeper_id="fernandes",
            defender_id="bornauw",
            home_team="werder_bremen",
            away_team="hamburger_sv",
        ),
        project_root=PROJECT_ROOT,
    )
    rebound_steps = pb_rebound["steps"]
    assert rebound_steps[0]["actor"] == "fullkrug"
    assert rebound_steps[1]["actor"] == "dinkci"
    assert rebound_steps[2]["actor"] == "dinkci"

    tl = generate_timeline_from_playbook(pb_rebound)
    assert tl["render"]["initial_shooter_id"] == "fullkrug"
    assert tl["render"]["rebound_shooter_id"] == "dinkci"


def test_gk_fake_side_step_is_configurable_and_reaches_timeline():
    def _build(fake_step: bool):
        payload = MatchEventPayload(
            event_type="penalty",
            coord_system="statsbomb_120_80",
            start_x=108.0,
            start_y=40.0,
            end_x=120.0,
            end_y=36.6,
            goal_mouth_y=36.6,
            goal_mouth_z=2.25,
            target="goal_left_corner",
            outcome="goal",
            shooter_id="fullkrug",
            goalkeeper_id="fernandes",
            home_team="werder_bremen",
            away_team="hamburger_sv",
            gk_fake_side_step=fake_step,
            gk_speculate_side="left",
        )
        pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
        return pb, generate_timeline_from_playbook(pb)

    pb_true, tl_true = _build(True)
    assert pb_true["gk_fake_side_step"] is True
    assert tl_true["render"]["gk_fake_side_step"] is True

    pb_false, tl_false = _build(False)
    assert pb_false["gk_fake_side_step"] is False
    assert tl_false["render"]["gk_fake_side_step"] is False


def test_attacking_players_are_preserved_through_timeline_and_goal_review():
    attacking_players = [
        "njinmah",
        {
            "player_id": "dinkci",
            "role": "runner",
            "start_x": 101.5,
            "start_y": 44.0,
            "target_x": 113.0,
            "target_y": 38.5,
        },
    ]
    payload = MatchEventPayload(
        event_type="penalty",
        coord_system="statsbomb_120_80",
        start_x=108.0,
        start_y=40.0,
        outcome="goal",
        shooter_id="fullkrug",
        goalkeeper_id="fernandes",
        attacking_players=attacking_players,
        home_team="werder_bremen",
        away_team="hamburger_sv",
    )

    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["attacking_players"] == attacking_players

    tl = generate_timeline_from_playbook(pb)
    assert tl["playbook"]["attacking_players"] == attacking_players
    assert tl["render"]["attacking_players"] == attacking_players

    tl12, tl3, _ = build_deadball_3act_timelines(
        pb,
        base_out_name="attacking_players_test",
        eff_face_mode="stylized",
    )
    assert tl12["playbook"]["attacking_players"] == attacking_players
    assert tl12["render"]["attacking_players"] == attacking_players
    assert tl3["playbook"]["attacking_players"] == attacking_players
    assert tl3["render"]["attacking_players"] == attacking_players


def test_unknown_teams_and_players_use_deterministic_local_fallback():
    payload = MatchEventPayload(
        event_type="open_play",
        shot_modifier="through_ball",
        coord_system="statsbomb_120_80",
        start_x=85.0,
        start_y=38.0,
        outcome="goal",
        home_team="unknown_home",
        away_team="unknown_away",
        attacking_team="unknown_attack",
        defending_team="unknown_defense",
        shooter_id="fullkrug",
        passer_id="unknown_passer",
        receiver_id="unknown_receiver",
        target_player_id="dinkci",
        goalkeeper_id="unknown_keeper",
        defender_id="bornauw",
        initial_shooter_id="unknown_initial",
        second_shooter_id="unknown_second",
        rebound_shooter_id="unknown_rebound",
        attacking_players=[
            "unknown_attacker",
            {
                "player_id": "unknown_goalkeeper",
                "role": "goalkeeper",
                "start_x": 10.0,
                "start_y": 20.0,
            },
        ],
    )

    pb1 = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    pb2 = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)

    fixed_teams = {"werder_bremen", "hamburger_sv"}
    for field in ("home_team", "away_team", "attacking_team", "defending_team"):
        assert pb1[field] in fixed_teams
        assert pb1[field] == pb2[field]

    assert pb1["shooter_id"] == "fullkrug"
    assert pb1["target_player_id"] == "dinkci"
    assert pb1["defender_id"] == "bornauw"

    for field in (
        "passer_id", "receiver_id", "initial_shooter_id",
        "second_shooter_id", "rebound_shooter_id",
    ):
        assert pb1[field] == pb2[field]

    fixed_field_ids = {
        player_id
        for side in LOCAL_CORE15.values()
        for player_id in side["field"]
    }
    for field in (
        "passer_id", "receiver_id", "initial_shooter_id",
        "second_shooter_id", "rebound_shooter_id",
    ):
        assert pb1[field] in fixed_field_ids

    assert pb1["goalkeeper_id"] == pb2["goalkeeper_id"]
    assert pb1["goalkeeper_id"] in {"hein", "fernandes"}
    assert pb1["attacking_players"][0] in fixed_field_ids
    assert pb1["attacking_players"][1]["player_id"] in {"hein", "fernandes"}
    assert pb1["attacking_players"] == pb2["attacking_players"]
    assert pb1["attacking_players"][1]["role"] == "goalkeeper"
    assert pb1["attacking_players"][1]["start_x"] == 10.0
    assert pb1["attacking_players"][1]["start_y"] == 20.0

    known_team_payload = payload.model_copy(update={
        "home_team": "bayern_muenchen",
        "attacking_team": "bayern_muenchen",
    })
    known_pb = convert_match_event_to_playbook(
        known_team_payload,
        project_root=PROJECT_ROOT,
    )
    assert known_pb["home_team"] == "bayern_muenchen"
    assert known_pb["attacking_team"] == "bayern_muenchen"


def test_test_mode_forces_fixed_pools_but_preserves_scoreboard_data():
    payload = MatchEventPayload(
        event_type="penalty",
        coord_system="statsbomb_120_80",
        start_x=108.0,
        start_y=40.0,
        outcome="goal",
        home_team="bayern_muenchen",
        away_team="bayer_leverkusen",
        attacking_team="bayern_muenchen",
        defending_team="bayer_leverkusen",
        shooter_id="kane",
        goalkeeper_id="neuer",
        defender_id="tah",
        score_home=1,
        score_away=0,
        minute="45",
        team_display_overrides={
            "bayern_muenchen": "FC Bayern",
            "bayer_leverkusen": "Bayer 04",
        },
        run_mode="test_mode",
    )

    pb1 = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    pb2 = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)

    assert pb1["run_mode"] == "test_mode"
    assert pb1["home_team"] in {"werder_bremen", "hamburger_sv"}
    assert pb1["away_team"] in {"werder_bremen", "hamburger_sv"}
    assert pb1["home_team"] == pb2["home_team"]
    assert pb1["away_team"] == pb2["away_team"]
    assert pb1["attacking_team"] == pb1["home_team"]
    assert pb1["defending_team"] == pb1["away_team"]

    fixed_field_ids = {
        player_id
        for side in LOCAL_CORE15.values()
        for player_id in side["field"]
    }
    assert pb1["shooter_id"] in fixed_field_ids
    assert pb1["shooter_id"] == pb2["shooter_id"]
    assert pb1["defender_id"] in fixed_field_ids
    assert pb1["defender_id"] == pb2["defender_id"]
    assert pb1["goalkeeper_id"] in {"hein", "fernandes"}
    assert pb1["goalkeeper_id"] == pb2["goalkeeper_id"]

    assert pb1["match_context"]["home_team"] == "bayern_muenchen"
    assert pb1["match_context"]["away_team"] == "bayer_leverkusen"
    assert pb1["match_context"]["home_score"] == 1
    assert pb1["match_context"]["away_score"] == 0
    assert pb1["team_display_overrides"] == payload.team_display_overrides

    tl = generate_timeline_from_playbook(pb1)
    assert tl["render"]["run_mode"] == "test_mode"
    assert tl["playbook"]["run_mode"] == "test_mode"
    assert tl["render"]["shooter_id"] == pb1["shooter_id"]
    assert tl["playbook"]["shooter_id"] == pb1["shooter_id"]

    tl12, tl3, _ = build_deadball_3act_timelines(
        pb1,
        base_out_name="run_mode_test",
        eff_face_mode="stylized",
    )
    assert tl12["render"]["run_mode"] == "test_mode"
    assert tl3["render"]["run_mode"] == "test_mode"
    assert tl12["render"]["shooter_id"] == pb1["shooter_id"]
    assert tl3["render"]["shooter_id"] == pb1["shooter_id"]


def test_example1_test_mode_keeps_roles_kit_route_and_closeup_consistent():
    payload = MatchEventPayload(
        event_type="open_play",
        shot_modifier="through_ball",
        coord_system="statsbomb_120_80",
        start_x=85.0,
        start_y=38.0,
        outcome="goal",
        home_team="bayern_muenchen",
        away_team="paderborn",
        attacking_team="bayern_muenchen",
        defending_team="paderborn",
        shooter_id="olise",
        passer_id="karl",
        goalkeeper_id="neuer",
        defender_id="tah",
        player_display_overrides={
            "olise": {"name": "ORIGINAL OLISE", "number": 17},
            "karl": {"name": "ORIGINAL KARL", "number": 10},
        },
        goal_mouth_y=40.0,
        goal_mouth_z=1.2,
        score_home=1,
        score_away=0,
        minute="45",
        celebration_closeup=True,
        run_mode="test_mode",
    )

    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["cast"]["passer"] == "grull"
    assert pb["cast"]["striker"] == "arthur"
    assert pb["cast"]["attacker"] == "arthur"
    assert pb["cast"]["gk"] == "fernandes"
    assert pb["cast"]["defender"] == "capaldo"
    assert pb["player_display_overrides"] is None

    tl = generate_timeline_from_playbook(pb)
    entities = {e["entity_id"]: e for e in tl["entities"]}
    assert entities["player_grull"]["club_id"] == "werder_bremen"
    assert entities["player_arthur"]["club_id"] == "werder_bremen"
    assert entities["player_gk"]["club_id"] == "hamburger_sv"
    assert entities["player_gk"]["kit_id"] == "gk_home"

    assert tl["goal_event"]["scoring_player"] == "arthur"
    assert tl["render"]["shooter_id"] == "arthur"
    assert tl["render"]["passer_id"] == "grull"
    assert all("gk_jump" not in a["action_id"] for a in entities["player_gk"]["actions"])

    camera = tl["camera_track"]
    assert camera[0]["ease"] == "linear"
    assert camera[-1]["target_id"] == "player_arthur"
    assert camera[-1]["continuous_follow"] is True

    cc = build_celebration_closeup_job_config(
        tl,
        tl["render"],
        {},
        PROJECT_ROOT / "assets",
        1080,
        1920,
    )
    assert cc is not None
    assert cc["scorer_id"] == "arthur"
    assert cc["number"] == 13
    assert cc["score_display"] == "2 : 0"
    assert cc["minute_str"] == "45:00"


def test_side_view_pass_camera_zoom_and_3act_distance_are_consistent():
    payload = MatchEventPayload(
        event_type="open_play",
        shot_modifier="through_ball",
        coord_system="statsbomb_120_80",
        start_x=85.0,
        start_y=38.0,
        outcome="goal",
        home_team="bayern_muenchen",
        away_team="paderborn",
        attacking_team="bayern_muenchen",
        defending_team="paderborn",
        shooter_id="olise",
        passer_id="karl",
        goalkeeper_id="neuer",
        defender_id="tah",
        goal_mouth_y=40.0,
        goal_mouth_z=1.2,
        score_home=1,
        score_away=0,
        minute="45",
        view="side_view",
        aspect_ratio="9:16",
        run_mode="test_mode",
    )

    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    tl = generate_timeline_from_playbook(pb)

    grull = next(e for e in tl["entities"] if e["entity_id"] == "player_grull")
    pass_action = next(a for a in grull["actions"] if a["action_id"].startswith("pass_"))
    assert pass_action["view"] == "CAM_side_right"
    assert pass_action["duration_sec"] > 0.0

    zooms = [float(kf["zoom"]) for kf in tl["camera_track"] if "zoom" in kf]
    assert zooms == sorted(zooms)
    assert tl["camera_track"][0]["ease"] == "linear"
    assert tl["camera_track"][0]["x"] < 1200.0
    assert float(tl["camera_track"][-1]["zoom"]) >= float(tl["camera_track"][0]["zoom"])

    tl12, _, _ = build_deadball_3act_timelines(
        pb,
        base_out_name="side_view_pass_test",
        eff_face_mode="stylized",
    )
    assert tl12["world"]["view_id"] == "side_view"
    assert tl12["goal_event"]["distance_m"] < 30.0
    assert tl12["goal_event"]["finish_label"] == "TOR"
    assert tl12["playbook"]["steps"][1]["actor"] == "grull"
    assert tl12["playbook"]["steps"][1]["secondary_actor"] == "arthur"


def test_test_mode_side_view_uses_canonical_right_attack_and_no_flip():
    payload = MatchEventPayload(
        event_type="open_play",
        shot_modifier="through_ball",
        coord_system="statsbomb_120_80",
        start_x=85.0,
        start_y=38.0,
        outcome="goal",
        home_team="bayern_muenchen",
        away_team="paderborn",
        attacking_team="bayern_muenchen",
        defending_team="paderborn",
        shooter_id="olise",
        passer_id="karl",
        goalkeeper_id="neuer",
        defender_id="tah",
        goal_mouth_y=40.0,
        goal_mouth_z=1.2,
        score_home=1,
        score_away=0,
        minute="45",
        view="side_view_home",
        target_goal_side="home",
        aspect_ratio="9:16",
        run_mode="test_mode",
    )

    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["view"] == "side_view_away"
    assert pb["goal_side"] == "away"
    assert pb["is_away_goal"] is True

    front_pb = convert_match_event_to_playbook(
        payload.model_copy(update={
            "view": "front_view:home",
            "target_goal_side": "home",
        }),
        project_root=PROJECT_ROOT,
    )
    assert front_pb["view"] == "front_view"
    assert front_pb["goal_side"] == "away"
    assert front_pb["is_away_goal"] is True

    tl = generate_timeline_from_playbook(pb)
    arthur = next(e for e in tl["entities"] if e["entity_id"] == "player_arthur")
    assert arthur.get("flip_x") is not True
    assert arthur["actions"][0]["view"] == "CAM_side_right"
    assert arthur["actions"][1]["view"] == "CAM_side_right"

    job = generate_composite_job(
        tl,
        load_paths_config(PROJECT_ROOT / "config" / "paths_config.json"),
    )
    arthur_layers = [
        layer for layer in job.get("layers", [])
        if layer.get("entity_id") == "player_arthur"
    ]
    assert arthur_layers
    assert all(layer.get("flip_x") is not True for layer in arthur_layers)
    assert all(
        str(layer.get("view", "")).lower() in ("cam_side_right", "cam_front")
        for layer in arthur_layers
    )


def test_exact_olise_broadcast_highlight_side_away_is_canonical():
    payload = MatchEventPayload(
        event_type="open_play",
        play_pattern="from_counter",
        coord_system="statsbomb_120_80",
        start_x=107.0,
        start_y=35.0,
        end_x=120.0,
        end_y=43.3,
        goal_mouth_y=43.3,
        goal_mouth_z=0.30,
        target="goal_right_down",
        passer_id="karl",
        shooter_id="olise",
        body_part="left_foot",
        finish_type="finesse",
        run_mode="test_mode",
        view="front_to_closeup_to_goal_replay",
    )

    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["view"] == "front_view"
    assert pb["goal_side"] == "away"
    assert pb["steps"][1]["step_type"] == "pass"
    assert pb["steps"][1]["actor"] == "grull"
    assert pb["steps"][1]["secondary_actor"] == "arthur"
    assert pb["steps"][2]["action_override"] == "powershot_l"
    assert pb["steps"][2]["finish_foot"] == "left"

    highlight_pb = copy.deepcopy(pb)
    highlight_pb["view"] = "side_to_front_replay"
    highlight_pb["view_id"] = "side_to_front_replay"
    highlight_pb["source_view"] = "front_view"
    highlight_pb["camera"] = {"view": "side_to_front_replay"}

    src_view = resolve_physical_source_view(highlight_pb)
    assert src_view == "front_view"

    seg1 = copy.deepcopy(highlight_pb)
    seg1["view"] = src_view
    seg1["view_id"] = src_view
    seg1["source_view"] = src_view
    seg1["camera"] = {"view": src_view}
    seg1 = transform_playbook_between_views(seg1, "side_view", "away")
    seg1["view"] = "side_view:away"
    seg1["view_id"] = "side_view"
    seg1["goal_side"] = "away"
    seg1["is_away_goal"] = True

    assert seg1["steps"][0]["start_pos"][0] > 30.0
    assert seg1["steps"][0]["target_pos"][0] > seg1["steps"][0]["start_pos"][0]
    assert seg1["steps"][1]["start_pos"][0] > 30.0
    assert seg1["steps"][1]["target_pos"][0] > seg1["steps"][1]["start_pos"][0]
    assert seg1["steps"][2]["start_pos"][0] > 30.0

    tl = generate_timeline_from_playbook(seg1)
    arthur = next(e for e in tl["entities"] if e["entity_id"] == "player_arthur")
    assert arthur["spawn_offset"]["x"] > 1700.0
    assert arthur.get("flip_x") is not True
    assert arthur["actions"][0]["view"] == "CAM_side_right"
    assert arthur["actions"][0]["routes"][-1]["x"] > 0.0
    assert arthur["actions"][1]["view"] == "CAM_side_right"
    assert tl["goal_event"]["distance_m"] < 30.0

    sprite_right = (
        PROJECT_ROOT
        / "assets"
        / "actions_stylized"
        / "werder_bremen"
        / "home"
        / "arthur"
        / "powershot_r"
        / "CAM_side_right"
        / "0013.webp"
    )
    assert sprite_right.is_file()

    ui_html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert "Side Home (Links)" not in ui_html
    assert "Side Away (Rechts)" not in ui_html
    assert "Front Home" not in ui_html
    assert "Front Away" not in ui_html
    assert "Side View (Angriff nach rechts)" in ui_html
    assert "Front View (Angriff aufs Tor)" in ui_html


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


@pytest.mark.anyio
async def test_live_ingest_3act_view_uses_physical_timeline_view():
    payload = MatchEventPayload(
        event_type="penalty",
        coord_system="statsbomb_120_80",
        start_x=108.0,
        start_y=40.0,
        outcome="goal",
        shooter_id="fullkrug",
        goalkeeper_id="fernandes",
        home_team="werder_bremen",
        away_team="hamburger_sv",
        view="front_to_closeup_to_goal_replay",
    )

    res = await ingest_match_event(payload, generate_timeline=True)

    assert res["status"] == "ok"
    assert res["director_view"] == "front_view"
    assert res["replay_suggestion"] == "front_to_closeup_to_goal_replay"
    assert res["playbook"]["view"] == "front_view"
    assert res["playbook"]["replay_mode"] == "front_to_closeup_to_goal_replay"
    assert res["timeline"]["world"]["view_id"] == "front_view"


def test_commentary_tts_caching_and_offline_fallback(tmp_path, monkeypatch):
    """
    Verifies that synthesize_commentary_voiceover:
    - Returns (None, 0.0) when force_fallback=True or no ElevenLabs key is set
    - Serves valid cached wav entries from assets/sfx/commentary_cache/ without re-synthesizing
    """
    import hashlib
    import wave

    test_sentence = "Kane läuft an und verwandelt eiskalt!"
    voice = "commentator_de_male"
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)

    # Call 1: Explicit offline/fallback mode skips placeholder synthesis
    path_fb, dur_fb = synthesize_commentary_voiceover(
        text=test_sentence,
        voice_id=voice,
        project_root=tmp_path,
        force_fallback=True,
    )
    assert path_fb is None
    assert dur_fb == 0.0

    # Prepare a valid cached WAV entry matching the content-hash path
    cache_dir = tmp_path / "assets" / "sfx" / "commentary_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(f"{voice}_de_{test_sentence.strip()}".encode("utf-8")).hexdigest()[:16]
    wav_path = cache_dir / f"com_{h}.wav"
    sample_rate = 44100
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(sample_rate * 0.6))
    mtime1 = wav_path.stat().st_mtime

    # Call 2 & 3: Cache hit returns identical path, duration and untouched mtime
    path1, dur1 = synthesize_commentary_voiceover(
        text=test_sentence,
        voice_id=voice,
        project_root=tmp_path,
        force_fallback=False,
    )
    path2, dur2 = synthesize_commentary_voiceover(
        text=test_sentence,
        voice_id=voice,
        project_root=tmp_path,
        force_fallback=False,
    )
    assert path1.resolve() == wav_path.resolve()
    assert path1 == path2, "Must return identical cache path"
    assert abs(dur1 - 0.6) < 0.01, "Duration must match"
    assert abs(dur1 - dur2) < 0.001, "Duration must match"
    assert path2.stat().st_mtime == mtime1, "File mtime must not change on cache hit"


def test_counter_shot_side_to_front_replay_keeps_forward_direction_and_shot_distance():
    from engine.pipeline.core.director_prefill import build_sequencer_tracks_from_playbook
    from engine.pipeline.core.pitch import transform_playbook_between_views

    payload = MatchEventPayload(
        event_type="shot",
        play_pattern="from_counter",
        coord_system="statsbomb_120_80",
        start_x=107.0,
        start_y=35.0,
        goal_mouth_y=37.5,
        goal_mouth_z=1.5,
        outcome="goal",
        shooter_id="olise",
        passer_id="kane",
        goalkeeper_id="flekken",
        home_team="bayern_muenchen",
        away_team="bayer_leverkusen",
        run_mode="test_mode",
        view="side_to_front_replay",
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["goal_side"] == "away"

    steps = pb["steps"]
    carry_s = next(s for s in steps if s["step_type"] == "carry")
    pass_s = next(s for s in steps if s["step_type"] == "pass")
    finish_s = next(s for s in steps if s["step_type"] == "finish")

    # Finish stays at start_x=107.0 (~41.12m, 11-13m before right goal +52.5);
    # carry & pass start behind finish_x and progress strictly forward (+x).
    assert carry_s["start_pos"][0] < pass_s["start_pos"][0] < finish_s["start_pos"][0]
    assert abs(finish_s["start_pos"][0] - 41.12) < 0.5
    assert pass_s["receiver_start_pos"][0] < finish_s["start_pos"][0]

    # Director prefill must resolve physical side_view without crashing on virtual mode
    tracks = build_sequencer_tracks_from_playbook(pb, project_root=PROJECT_ROOT)
    assert len(tracks) == 2

    pb_side = transform_playbook_between_views(pb, "side_view", "away")
    tl_side = generate_timeline_from_playbook(pb_side)
    assert 9.0 <= tl_side["goal_event"]["distance_m"] <= 16.0
    # Ball starts at x=1225.77 in own half before progressing forward into the away half
    assert all(k["x"] >= 1220.0 for k in tl_side["camera_track"]), (
        f"Side camera drifted into own half: {tl_side['camera_track']}"
    )

    pb_front = transform_playbook_between_views(pb, "front_view", "away")
    tl_front = generate_timeline_from_playbook(pb_front)
    assert 8.0 <= tl_front["goal_event"]["distance_m"] <= 16.0


def test_front_view_replay_finish_faces_goal_back_hemisphere():
    """
    Exact seg2_front_away repro: even when the shooter approaches laterally in front_view
    (spawn=(1037,818) -> shot=(1329,795), prev view CAM_side_right), the finish action MUST face
    goalward (CAM_back / CAM_back_left / CAM_back_right) and never stay locked on CAM_side_right.
    """
    pb_front_seg2 = {
        "playbook_type": "open_play",
        "view": "front_view:away",
        "view_id": "front_view",
        "goal_side": "away",
        "is_away_goal": True,
        "use_eight_way": True,
        "is_goal": True,
        "cast": {"striker": "arthur", "gk": "fernandes"},
        "player_tracks": {
            "p2": {
                "player_id": "arthur",
                "spawn_pos": {"x": 1037.0, "y": 818.0},
                "actions": [
                    {
                        "action_type": "run",
                        "speed": 6.5,
                        "target_pos": {"x": 1329.19, "y": 795.56},
                        "action_override": "fast_run",
                    },
                    {
                        "action_type": "finish",
                        "finish_type": "finesse",
                        "finish_foot": "left",
                        "finish_target": "goal_left_down",
                        "outcome": "goal",
                        "secondary_actor": "gk",
                        "gk_behavior": "stay_on_line",
                        "action_override": "powershot_l",
                    },
                ],
            }
        },
    }
    tl_front = generate_timeline_from_playbook(pb_front_seg2)
    arthur = next(e for e in tl_front["entities"] if e["entity_id"] == "player_arthur")
    shot_act = next(a for a in arthur["actions"] if a["action_id"] == "powershot_l")
    assert shot_act["view"] in ("CAM_back", "CAM_back_left", "CAM_back_right"), (
        f"seg2_front shooter finish stayed sideways: {shot_act['view']}"
    )
    assert shot_act["view"] == "CAM_back_left"


def test_text_only_goal_target_and_body_part_fallback():
    """Text-only fallback: no goal_mouth_*, no explicit target, no explicit body_part."""
    payload = MatchEventPayload(
        event_type="open_play",
        coord_system="statsbomb_120_80",
        start_x=108.0,
        start_y=40.0,
        end_x=120.0,
        end_y=37.0,
        outcome="goal",
        shooter_id="arthur",
        goalkeeper_id="fernandes",
        home_team="werder_bremen",
        away_team="hamburger_sv",
        run_mode="test_mode",
        ticker_text="Goal! Left footed shot from the centre of the box to the bottom-left corner.",
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["target"] == "goal_left_down"
    assert pb["body_part"] == "left_foot"
    assert pb["ingest_warnings"] == []
    finish_s = next(s for s in pb["steps"] if s["step_type"] == "finish")
    assert finish_s["finish_foot"] == "left"


def test_koemuer_fast_break_clinical_xgot_and_right_down_target():
    """Kömür 2:0 case: fast break + bottom right corner + xG=0.15 -> xGOT=0.73 (clinical)."""
    payload = MatchEventPayload(
        event_type="shot",
        coord_system="statsbomb_120_80",
        start_x=105.0,
        start_y=46.0,
        outcome="goal",
        shooter_id="kane",
        passer_id="kimmich",
        goalkeeper_id="fernandes",
        home_team="werder_bremen",
        away_team="hamburger_sv",
        run_mode="test_mode",
        xg=0.15,
        xGOT=0.73,
        description="Mert Kömür scores following a fast break, shot to the bottom right corner.",
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["play_pattern"] == "from_counter"
    assert pb["target"] == "goal_right_down"
    assert pb["shot_metrics"]["xg"] == pytest.approx(0.15)
    assert pb["shot_metrics"]["xgot"] == pytest.approx(0.73)
    assert pb["shot_metrics"]["xgot_delta"] == pytest.approx(0.58)
    assert pb["shot_metrics"]["shot_quality_tier"] == "clinical"
    assert pb["shot_speed_factor"] > 1.0


def test_target_conflict_generates_ingest_warning():
    """Olise-trap: text says bottom-left corner, but goal_mouth_y=43.3 / target=goal_right_down."""
    payload = MatchEventPayload(
        event_type="open_play",
        play_pattern="from_counter",
        coord_system="statsbomb_120_80",
        start_x=107.0,
        start_y=35.0,
        goal_mouth_y=43.3,
        goal_mouth_z=0.30,
        target="goal_right_down",
        outcome="goal",
        shooter_id="olise",
        passer_id="karl",
        run_mode="test_mode",
        ticker_text="Left footed shot to the bottom-left corner.",
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["target"] == "goal_right_down"
    assert pb["ingest_warnings"], "Expected conflict warning when text contradicts goal_mouth/target"
    joined = " ".join(pb["ingest_warnings"])
    assert "goal_right_down" in joined and "goal_left_down" in joined


def test_low_xgot_sets_soft_or_deflected_tier():
    payload = MatchEventPayload(
        event_type="open_play",
        coord_system="statsbomb_120_80",
        start_x=112.0,
        start_y=40.0,
        goal_mouth_y=39.5,
        goal_mouth_z=0.4,
        outcome="goal",
        xg=0.22,
        xgot=0.18,
        run_mode="test_mode",
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["shot_metrics"]["shot_quality_tier"] == "soft_or_deflected"
    assert pb["shot_metrics"]["xgot_delta"] == pytest.approx(-0.04)
    assert pb["shot_speed_factor"] < 1.0


def test_koemuer_sequencer_tracks_keep_attack_team_role_and_canonical_view():
    """Kömür minimal test_mode payload must keep both passer & shooter tracks in attack role and preserve side_to_front_replay."""
    from engine.pipeline.core.director_prefill import build_sequencer_tracks_from_playbook

    payload = MatchEventPayload(
        event_type="open_play",
        home_team="augsburg",
        away_team="fc_cologne",
        attacking_team="augsburg",
        run_mode="test_mode",
        view="side_to_front_replay",
        coord_system="statsbomb_120_80",
        start_x=108.0,
        start_y=42.0,
        xg=0.15,
        xgot=0.73,
        minute="90+1:00",
        outcome="goal",
        description=(
            "Goal! FC Augsburg 2, 1. FC Köln 0. Mert Kömür (FC Augsburg) "
            "left footed shot from the centre of the box to the bottom right corner following a fast break."
        ),
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["view"] == "side_to_front_replay"
    assert pb["replay_view"] == "side_to_front_replay"

    tracks = build_sequencer_tracks_from_playbook(pb, project_root=PROJECT_ROOT)
    assert "p1" in tracks and "p2" in tracks
    for tid in ("p1", "p2"):
        assert tracks[tid]["team_role"] == "attack"
        assert tracks[tid]["team_role"] != "defense"
        assert tracks[tid]["role"] != "defender"


def test_ui_prefill_view_mapping_and_js_syntax():
    """Verify UI prefill view mapping for side_to_front_replay and role-change guards."""
    prefill_js = (PROJECT_ROOT / "api" / "static" / "sportmonks_prefill.js").read_text(encoding="utf-8")
    primitives_js = (PROJECT_ROOT / "api" / "static" / "open_play_primitives_ui.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")

    # Virtual & canonical view mapping in sportmonks_prefill.js
    assert "side_to_front_replay" in prefill_js
    assert "front_to_closeup_to_goal_replay" in prefill_js
    assert "side_view:${side}" not in prefill_js
    assert "front_view:${side}" not in prefill_js
    assert "mapViewOption(pb.view, pb.goal_side, pb.replay_mode)" in prefill_js

    # Guard against spurious role-change / player swap in open_play_primitives_ui.js
    assert "if (curRole === role)" in primitives_js
    assert "getActiveMeta" in primitives_js
    assert "getActiveMeta" in prefill_js

    # Explicit attack team_role normalization in index.html
    assert "tr.team_role = (tr.role === 'defender' || tr.role === 'defense') ? 'defense' : 'attack';" in index_html


def test_front_view_gk_dive_chirality_right_and_left_down():
    """front_view with outcome='goal' must dive screen-right (gk_jump_l) for goal_right_down and screen-left (gk_jump_r) for goal_left_down without catch/block_short."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.core.pitch import transform_playbook_between_views

    expected = {
        "goal_right_down": ("gk_jump_l", +1),
        "goal_left_down": ("gk_jump_r", -1),
    }
    for target, (exp_action, exp_sign) in expected.items():
        payload = MatchEventPayload(
            event_type="open_play",
            home_team="augsburg",
            away_team="fc_cologne",
            attacking_team="augsburg",
            run_mode="test_mode",
            view="side_to_front_replay",
            coord_system="statsbomb_120_80",
            start_x=108.0,
            start_y=42.0,
            target=target,
            outcome="goal",
        )
        pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
        pb_side = dict(pb)
        pb_side["view"] = "side_view"
        pb_front = transform_playbook_between_views(pb_side, "front_view", pb_side.get("goal_side", "away"))
        tl = generate_timeline_from_playbook(pb_front)

        gk = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
        gk_spawn_x = float(gk["spawn_offset"]["x"])
        dive_acts = [
            a for a in gk["actions"]
            if a.get("action_id", "").startswith("gk_jump") or a.get("action_id", "").startswith("gk_block") or a.get("action_id", "").startswith("gk_grab")
        ]
        assert dive_acts, f"No dive action for {target}"
        dive = dive_acts[0]
        assert dive["action_id"] == exp_action
        assert "catch" not in dive["action_id"] and "grab" not in dive["action_id"]
        route_dx = float(dive["routes"][-1]["x"])
        assert route_dx * exp_sign > 0

        ball_end_x = float(tl["props"][0]["mode_timeline"][-1]["anim"]["pos"][-1]["x"])
        assert (ball_end_x - gk_spawn_x) * exp_sign > 0


def test_club_alias_normalization_and_test_mode_scoreboard():
    """Canonical feed alias normalization must map fc_cologne->koeln, bayern_munich->bayern_muenchen, augsburg->fc_augsburg, and preserve scoreboard clubs in test_mode."""
    from engine.pipeline.core.event_ingest import normalize_club_id

    assert normalize_club_id("fc_cologne", PROJECT_ROOT) == "koeln"
    assert normalize_club_id("bayern_munich", PROJECT_ROOT) == "bayern_muenchen"
    assert normalize_club_id("augsburg", PROJECT_ROOT) == "fc_augsburg"
    assert normalize_club_id("1. FC Köln", PROJECT_ROOT) == "koeln"

    payload = MatchEventPayload(
        event_type="open_play",
        home_team="augsburg",
        away_team="fc_cologne",
        attacking_team="augsburg",
        score_home=2,
        score_away=0,
        minute="90+1:00",
        run_mode="test_mode",
        coord_system="statsbomb_120_80",
        start_x=108.0,
        start_y=42.0,
        outcome="goal",
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["match_context"]["home_team"] == "fc_augsburg"
    assert pb["match_context"]["away_team"] == "koeln"
    # Local test_mode sprite pools stay fixed
    assert pb["home_team"] == "werder_bremen"
    assert pb["away_team"] == "hamburger_sv"


def test_shot_speed_factor_scales_open_play_flight_duration():
    """shot_speed_factor must shorten flight_duration for 1.12, lengthen for 0.88, and keep 1.0 identical to baseline."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    def _finish_ball_dur(speed_factor: float) -> float:
        payload = MatchEventPayload(
            event_type="open_play",
            home_team="werder_bremen",
            away_team="hamburger_sv",
            attacking_team="werder_bremen",
            run_mode="test_mode",
            view="side_view",
            coord_system="statsbomb_120_80",
            start_x=108.0,
            start_y=42.0,
            target="goal_right_down",
            outcome="goal",
        )
        pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
        pb["shot_speed_factor"] = speed_factor
        tl = generate_timeline_from_playbook(pb)
        ball_tl = tl["props"][0]["mode_timeline"]
        # Second-to-last flight segment is the shot into the goal (last is post-goal net settle)
        flight_segs = [m for m in ball_tl if m.get("prop_mode_id") == "ball_flight"]
        shot_seg = flight_segs[-2]
        return round(float(shot_seg["t_end"]) - float(shot_seg["t_start"]), 3)

    d_fast = _finish_ball_dur(1.12)
    d_std = _finish_ball_dur(1.0)
    d_slow = _finish_ball_dur(0.88)
    assert d_fast < d_std < d_slow


def test_ui_ingest_warnings_banner_wiring():
    """Verify UI wires non-blocking ingest_warnings banner in both Live Ingest modal and Sportmonks prefill panel."""
    prefill_js = (PROJECT_ROOT / "api" / "static" / "sportmonks_prefill.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")

    assert 'id="live_ingest_warnings_banner"' in index_html
    assert "ingestWarnings" in index_html
    assert 'id="sm_ingest_warnings_box"' in prefill_js
    assert "renderIngestWarnings" in prefill_js


def test_augsburg_cologne_corner_test_mode_ingest_and_no_kicker_striker_clone():
    """Augsburg vs. Cologne corner in test_mode must set corner_side=right, target=goal_left_down, scoreboard clubs, 75:00, and distinct kicker != striker."""
    import asyncio
    from engine.pipeline.core.director_prefill import _build_canvas_anchors, ensure_distinct_corner_cast

    payload = MatchEventPayload(
        event_type="corner",
        run_mode="test_mode",
        home_team="augsburg",
        away_team="fc_cologne",
        attacking_team="augsburg",
        minute="75",
        coord_system="statsbomb_120_80",
        start_x=120.0,
        start_y=80.0,
        view="front_to_closeup_to_goal_replay",
        outcome="goal",
        ticker_text="Corner from the right, header into the bottom-left corner.",
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    assert pb["playbook_type"] == "corner"
    assert pb["home_team"] == "werder_bremen"
    assert pb["away_team"] == "hamburger_sv"
    assert pb["corner_side"] == "right"
    assert pb["target"] == "goal_left_down"
    assert pb["match_context"]["home_team"] == "fc_augsburg"
    assert pb["match_context"]["away_team"] == "koeln"
    assert pb["match_context"]["time_str"] == "75:00"
    assert pb["match_minute"] == "75"
    assert pb["replay_mode"] == "front_to_closeup_to_goal_replay"
    assert pb["cast"]["kicker"] != pb["cast"]["striker"]

    # End-to-end /api/v1/ingest/match_event response structure
    res = asyncio.run(ingest_match_event(payload))
    assert res["status"] == "ok"
    assert res["playbook_type"] == "corner"
    assert res["replay_suggestion"] == "front_to_closeup_to_goal_replay"
    assert res["playbook"]["corner_side"] == "right"
    assert res["playbook"]["target"] == "goal_left_down"
    assert res["playbook"]["match_context"]["home_team"] == "fc_augsburg"
    assert res["playbook"]["match_context"]["away_team"] == "koeln"
    assert res["playbook"]["match_context"]["time_str"] == "75:00"
    assert res["playbook"]["cast"]["kicker"] != res["playbook"]["cast"]["striker"]

    # Explicit collision guard even when passer_id == shooter_id + defensive prefill guard
    colliding = payload.model_copy(update={"passer_id": "same_player", "shooter_id": "same_player"})
    pb_col = convert_match_event_to_playbook(colliding, project_root=PROJECT_ROOT)
    assert pb_col["cast"]["kicker"] != pb_col["cast"]["striker"]

    forced_clone_pb = {
        "playbook_type": "corner",
        "attacking_team": "werder_bremen",
        "cast": {"kicker": "dinkci", "striker": "dinkci", "gk": "fernandes"},
    }
    ensure_distinct_corner_cast(forced_clone_pb, project_root=PROJECT_ROOT)
    assert forced_clone_pb["cast"]["kicker"] != forced_clone_pb["cast"]["striker"]

    # Freekick cross & canvas_anchors projection check
    fk_cross = MatchEventPayload(
        event_type="freekick",
        run_mode="test_mode",
        home_team="augsburg",
        away_team="fc_cologne",
        attacking_team="augsburg",
        minute="64",
        coord_system="statsbomb_120_80",
        start_x=88.0,
        start_y=15.0,
        end_x=112.0,
        end_y=40.0,
        passer_id="same_player",
        shooter_id="same_player",
        view="front_view",
        body_part="head",
        outcome="goal",
    )
    pb_fk = convert_match_event_to_playbook(fk_cross, project_root=PROJECT_ROOT)
    assert pb_fk["playbook_type"] == "freekick"
    assert pb_fk["delivery_type"] == "cross"
    assert pb_fk["cast"]["shooter"] != pb_fk["cast"]["striker"]
    fk_anchors = _build_canvas_anchors(pb_fk)
    assert "spot_pos" in fk_anchors and 60 <= fk_anchors["spot_pos"]["x"] <= 2500 and 220 <= fk_anchors["spot_pos"]["y"] <= 1400
    assert "cross_target" in fk_anchors and 60 <= fk_anchors["cross_target"]["x"] <= 2500 and 220 <= fk_anchors["cross_target"]["y"] <= 1400


def test_corner_and_freekick_ui_hydration_guards():
    """Ensure corner/freekick/penalty UI hydration fixes and NoCache static headers remain intact."""
    import asyncio
    from api.main import app

    prefill_js = (PROJECT_ROOT / "api" / "static" / "sportmonks_prefill.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")

    fn_start = index_html.index("function refreshAllPlayerDropdowns()")
    fn_end = index_html.index("function sharedControls(type)", fn_start)
    assert "atkClub" not in index_html[fn_start:fn_end]
    assert "onDeliveryTypeChange" not in prefill_js
    assert "onFreekickDeliveryChange" in prefill_js
    assert "mcHome.dataset.manual = '1'" in prefill_js
    assert "mcAway.dataset.manual = '1'" in prefill_js
    assert "f_corner_gk_behavior" in prefill_js
    assert "onCornerSideChange" in prefill_js
    assert "f_cross_target" in prefill_js
    assert "f_has_followup" in prefill_js
    assert "f_fk_has_followup" in prefill_js
    assert "skipViewChange" in prefill_js and "skipViewChange" in index_html
    assert "document.getElementById('playbookType')?.value" in index_html
    assert "document.getElementById('c_type')" not in index_html

    # Verify /static/sportmonks_prefill.js is served with no-cache headers
    headers_seen = {}

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message):
        if message["type"] == "http.response.start":
            headers_seen["status"] = int(message["status"])
            headers_seen["headers"] = {k.decode("latin1").lower(): v.decode("latin1") for k, v in message["headers"]}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/static/sportmonks_prefill.js",
        "raw_path": b"/static/sportmonks_prefill.js",
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    asyncio.run(app(scope, _receive, _send))
    assert headers_seen["status"] == 200
    assert "no-store" in headers_seen["headers"].get("cache-control", "")






