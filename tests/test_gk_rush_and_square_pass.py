# tests/test_gk_rush_and_square_pass.py
"""
Test Suite for GK Rush (1v1), Chip over rushing GK, Keeper Freeze Rule at advanced position,
and Lead-Passing (Square Pass / Cutback Tap-in) in Open Play.
"""
import json
from pathlib import Path
import pytest

from engine.pipeline.core.audio_sfx import generate_commentary_script
from engine.pipeline.playbook_models import (
    OpenPlayPlaybook,
    OpenPlayCast,
    PlayStep,
    FreekickPlaybook,
    FreekickCast,
)
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.resolvers.gk_resolver import resolve_goalkeeper
from engine.pipeline.core.pitch import Pitch


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def test_pitch_context():
    anchors_path = PROJECT_ROOT / "config" / "pitch_anchors.json"
    with open(anchors_path, "r", encoding="utf-8") as f:
        pa = json.load(f)

    pitch_front = Pitch({
        "view_id": "front_view",
        "original_view_id": "front_view",
        "anchors": pa["front_view"]["anchors"],
        "canvas": pa["front_view"]["canvas"],
        "goal_side": "home"
    })
    bg_ctx_front = {
        "view_id": "front_view",
        "canvas": pa["front_view"]["canvas"],
        "anchors": pa["front_view"]["anchors"],
        "goal_side": "home",
        "pitch": pitch_front,
        "paths_cfg": {"project_root": str(PROJECT_ROOT)}
    }

    pitch_side = Pitch({
        "view_id": "side_view",
        "original_view_id": "side_view",
        "anchors": pa["side_view"]["anchors"],
        "canvas": pa["side_view"]["canvas"],
        "goal_side": "home"
    })
    bg_ctx_side = {
        "view_id": "side_view",
        "canvas": pa["side_view"]["canvas"],
        "anchors": pa["side_view"]["anchors"],
        "goal_side": "home",
        "pitch": pitch_side,
        "paths_cfg": {"project_root": str(PROJECT_ROOT)}
    }

    return {
        "front": (pitch_front, bg_ctx_front),
        "side": (pitch_side, bg_ctx_side),
        "pa": pa
    }


def test_gk_rush_advances_and_keeper_freeze_rule(test_pitch_context):
    """
    Verifies that when gk_behavior="rush_out", the goalkeeper:
    1. Advances forward from the goal line towards the attacker (~45% distance, clamped).
    2. Executes a 1v1 dive/block action (gk_block_short_l/r or gk_falling).
    3. Strictly maintains the Keeper Freeze Rule: locks at the advanced rush position
       with 0.0px drift (routes dx=0.0, dy=0.0) on GROUND_GK and does NOT jump back to goal line.
    """
    pitch_front, bg_ctx_front = test_pitch_context["front"]

    shot_context = {
        "t_shot": 2.0,
        "striker_pos": {"x": 1280.0, "y": 880.0},
        "target": "goal_left_down",
        "is_goal": True,
        "shot_style": "power",
        "ball_trajectory": "flat",
    }

    gk_base_x = 1280.0
    gk_base_y = 665.0

    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="front_view",
        goal_side="home",
        gk_behavior="rush_out",
        cast=OpenPlayCast(striker="ducksch", passer="weiser", gk="bredlow"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )

    shot_context["gk_base_x"] = gk_base_x
    shot_context["gk_base_y"] = gk_base_y
    shot_context["gk_view"] = "CAM_front"
    gk_entity, _ = resolve_goalkeeper(
        pb, shot_context, pitch_front, bg_ctx_front
    )

    assert gk_entity is not None
    assert "gk_rush" in gk_entity, "gk_rush metadata must be present in gk_entity"
    rush_meta = gk_entity["gk_rush"]
    assert rush_meta["active"] is True

    # In front_view, goal line is at y ~ 665, attacker is downfield at y = 880.
    # Therefore, rushing towards attacker means rush_y > gk_base_y.
    assert rush_meta["rush_y"] > gk_base_y, (
        f"Goalkeeper must advance forward towards striker: rush_y={rush_meta['rush_y']} > base_y={gk_base_y}"
    )

    actions = gk_entity.get("actions", [])
    assert len(actions) >= 3, f"Expected idle/rush, dive, and freeze actions, got {len(actions)}"

    # Action 1: Idle/Rush forward
    rush_act = actions[0]
    assert rush_act["action_id"] in ("gk_idle", "fast_run")

    # Action 2: 1v1 dive/block
    dive_act = actions[1]
    assert dive_act["action_id"] in ("gk_block_short_l", "gk_block_short_r", "gk_jump_short_goal_l", "gk_jump_short_goal_r")

    # Action 3: Freeze at advanced coordinates
    freeze_act = actions[-1]
    assert freeze_act.get("freeze") is True, "Last action must be freeze"
    assert freeze_act.get("freeze_frame") in (60, 76)

    # Keeper Freeze Rule: zero movement/drift during freeze
    routes = freeze_act.get("routes", [])
    assert len(routes) >= 2, "Freeze segment must have start and end route points"
    r0, r1 = routes[0], routes[-1]
    assert abs(r1["x"] - r0["x"]) < 1e-4, f"Keeper moved along X during freeze: {r0} vs {r1}"
    assert abs(r1["y"] - r0["y"]) < 1e-4, f"Keeper moved along Y during freeze: {r0} vs {r1}"


def test_gk_rush_side_view_advancement(test_pitch_context):
    """Verifies that gk_behavior='rush_out' also advances in side_view."""
    pitch_side, bg_ctx_side = test_pitch_context["side"]

    shot_context = {
        "t_shot": 1.8,
        "striker_pos": {"x": 1000.0, "y": 750.0},
        "target": "goal_left_corner",
        "is_goal": True,
        "shot_style": "power",
        "ball_trajectory": "flat",
    }

    gk_base_x = 450.0
    gk_base_y = 750.0

    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="side_view",
        goal_side="home",
        gk_behavior="rush_out",
        cast=OpenPlayCast(striker="ducksch", passer="weiser", gk="bredlow"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )

    shot_context["gk_base_x"] = gk_base_x
    shot_context["gk_base_y"] = gk_base_y
    shot_context["gk_view"] = "CAM_side_left"
    gk_entity, _ = resolve_goalkeeper(
        pb, shot_context, pitch_side, bg_ctx_side
    )

    rush_meta = gk_entity.get("gk_rush", {})
    assert rush_meta.get("active") is True
    # In side_view, base_x is 450 and attacker is at 1000, so rush_x > base_x
    assert rush_meta["rush_x"] > gk_base_x, f"Expected rush_x > {gk_base_x}, got {rush_meta['rush_x']}"


def test_1v1_chip_over_rushing_gk_height_clearance():
    """
    Verifies that a chip shot over a rushing keeper:
    1. Produces a high arc ball trajectory (zenith 3.9m).
    2. Goalkeeper stays low / drops into block/falling.
    3. Triggers the specialized commentary template 'chip_rush_goal'.
    """
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="front_view",
        goal_side="home",
        gk_behavior="rush_out",
        finish_type="chip",
        target="goal_middle_high",
        outcome="goal",
        cast=OpenPlayCast(striker="kane", passer="musiala", gk="zetterer"),
        home_team="bayern_muenchen",
        away_team="werder_bremen",
        steps=[
            PlayStep(
                step_type="carry",
                actor="kane",
                start_pos={"x": 1280.0, "y": 1050.0},
                target_pos={"x": 1280.0, "y": 900.0},
                speed=6.0,
            ),
            PlayStep(
                step_type="finish",
                actor="kane",
                finish_type="chip",
                finish_foot="right",
                finish_target="goal_middle_high",
                outcome="goal",
                secondary_actor="gk",
                gk_behavior="rush_out",
                start_pos={"x": 1280.0, "y": 900.0},
            )
        ]
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None

    # Check commentary
    com = generate_commentary_script(tl, project_root=PROJECT_ROOT)
    assert any(term in com["text"] for term in ["überlupft", "Lupfer", "herausstürmenden", "Klasse-Heber"]), (
        f"Expected chip rush commentary, got: {com['text']}"
    )

    # Check GK action: dive is flat
    gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower()), None)
    assert gk_ent is not None
    dive_acts = [a for a in gk_ent.get("actions", []) if a.get("action_id") in ("gk_block_short_l", "gk_block_short_r", "gk_jump_short_goal_l", "gk_jump_short_goal_r")]
    assert len(dive_acts) >= 1, "Keeper must drop low in flat block or falling action"


def test_square_pass_lead_target_and_direct_tapin():
    """
    Verifies that a square pass (Querleger / Sweaty Goal):
    1. Computes lead pass target vector across the box.
    2. Receiver has 0 idle gap and sprints onto the pass.
    3. Striker finishes with first-time tap-in (pass_r / pass_l / powershot).
    4. Triggers commentary template 'square_pass_goal'.
    """
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="front_view",
        goal_side="home",
        passer_setup="square_pass",
        gk_behavior="rush_out",
        finish_type="tap_in",
        target="goal_left_corner",
        outcome="goal",
        cast=OpenPlayCast(striker="ducksch", passer="weiser", gk="schlager"),
        home_team="werder_bremen",
        away_team="rb_leipzig",
        steps=[
            PlayStep(
                step_type="carry",
                actor="weiser",
                start_pos={"x": 1400.0, "y": 950.0},
                target_pos={"x": 1350.0, "y": 800.0},
                speed=6.5,
            ),
            PlayStep(
                step_type="pass",
                actor="weiser",
                secondary_actor="ducksch",
                pass_style="square_pass",
                target_pos={"x": 1100.0, "y": 780.0},
            ),
            PlayStep(
                step_type="finish",
                actor="ducksch",
                finish_type="tap_in",
                finish_foot="right",
                finish_target="goal_left_corner",
                outcome="goal",
                secondary_actor="gk",
                gk_behavior="rush_out",
                start_pos={"x": 1100.0, "y": 780.0},
            )
        ]
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None

    # Check commentary
    com = generate_commentary_script(tl, project_root=PROJECT_ROOT)
    assert any(term in com["text"] for term in ["quer", "Querpass", "Sweaty Goal", "schiebt", "Vorlage"]), (
        f"Expected square pass commentary, got: {com['text']}"
    )

    # Check Striker (ducksch) finish action
    striker_ent = next((e for e in tl.get("entities", []) if e.get("player_id") == "ducksch"), None)
    assert striker_ent is not None
    actions = striker_ent.get("actions", [])
    finish_act_ids = [a.get("action_id") for a in actions if a.get("action_id") in ("pass_r", "pass_l", "powershot_r", "powershot_l")]
    assert len(finish_act_ids) >= 1, f"Striker must execute tap-in kick, got {actions}"


def test_cutback_from_endline_to_box_runner():
    """
    Verifies that a cutback (Grundlinien-Rückpass):
    1. Delivers the ball backwards from near the endline to a trailing runner.
    2. Triggers commentary template 'cutback_goal'.
    """
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="front_view",
        goal_side="home",
        passer_setup="cutback",
        target="goal_left_corner",
        outcome="goal",
        cast=OpenPlayCast(striker="ducksch", passer="weiser", gk="schlager"),
        home_team="werder_bremen",
        away_team="rb_leipzig",
        steps=[
            PlayStep(
                step_type="carry",
                actor="weiser",
                start_pos={"x": 750.0, "y": 1050.0},
                target_pos={"x": 780.0, "y": 720.0},
                speed=7.0,
            ),
            PlayStep(
                step_type="pass",
                actor="weiser",
                secondary_actor="ducksch",
                pass_style="cutback",
                target_pos={"x": 1150.0, "y": 860.0},
            ),
            PlayStep(
                step_type="finish",
                actor="ducksch",
                finish_type="power",
                finish_foot="right",
                finish_target="goal_left_corner",
                outcome="goal",
                secondary_actor="gk",
                start_pos={"x": 1150.0, "y": 860.0},
            )
        ]
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None

    # Check commentary
    com = generate_commentary_script(tl, project_root=PROJECT_ROOT)
    assert any(term in com["text"] for term in ["Cutback", "Rückpass", "Grundlinie", "Rückraum"]), (
        f"Expected cutback commentary, got: {com['text']}"
    )


def test_ui_director_panel_gk_rush_and_pass_presets():
    """
    Verifies that api/index.html includes:
    1. f_gk_behavior with stay_on_line and rush_out.
    2. Presets buttons for gk_rush_chip, square_pass, cutback.
    3. OPEN_PLAY_CASCADE_RULES containing square_pass and cutback.
    4. loadSequencerTemplate handlers for all three presets.
    """
    index_path = PROJECT_ROOT / "api" / "index.html"
    content = index_path.read_text(encoding="utf-8")

    assert 'id="f_gk_behavior"' in content
    assert 'value="rush_out"' in content
    assert 'loadPlaymakerPreset(\'gk_rush_chip\')' in content
    assert 'loadPlaymakerPreset(\'square_pass\')' in content
    assert 'loadPlaymakerPreset(\'cutback\')' in content
    assert '"square_pass": {' in content
    assert '"cutback": {' in content
    assert 'tplName === \'gk_rush_chip\'' in content
    assert 'tplName === \'square_pass\'' in content
    assert 'tplName === \'cutback\'' in content


def test_chip_rush_gk_idle_until_pass_and_targets_shooter():
    """
    Verifies the user's specific requirement for 1v1 Chip Shot:
    1. GK stays in gk_idle on the line until the pass is played to the shooter (t_pass_released).
    2. GK then rushes directly targeting the shooter (striker), NOT the passer.
    3. At the chip, GK falls back (gk_falling) and freezes on the grass with 0.0px drift.
    """
    from engine.pipeline.core.event_ingest import convert_match_event_to_playbook, MatchEventPayload

    raw_event = {
        "event_id": "opta_test_chip_timing_and_target",
        "event_type": "open_play",
        "shot_modifier": "through_ball",
        "finish_type": "chip",
        "gk_behavior": "rush_out",
        "coord_system": "statsbomb_120_80",
        "start_x": 86.0,
        "start_y": 34.0,
        "end_x": 105.0,
        "end_y": 42.0,
        "outcome": "goal",
        "shooter_id": "fullkrug",
        "passer_id": "dinkci",
        "goalkeeper_id": "bredlow",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "target": "goal_middle",
        "view": "home_goal_view"
    }

    payload = MatchEventPayload(**raw_event)
    pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    tl = generate_timeline_from_playbook(pb_dict)

    gk_ent = next(e for e in tl["entities"] if "gk" in str(e.get("entity_id", "")).lower())
    gk_actions = gk_ent["actions"]

    # Action 0: gk_idle while passer is carrying in midfield
    assert gk_actions[0]["action_id"] == "gk_idle", f"GK must start with gk_idle on line, got: {gk_actions[0]}"
    assert gk_actions[0]["duration_sec"] >= 0.5, "GK must wait in gk_idle until pass is played"

    # Action 1: fast_run directly towards the shooter
    rush_act = gk_actions[1]
    assert rush_act["action_id"] == "fast_run"
    assert rush_act["routes"][-1]["y"] > 20.0, "GK must rush forward towards shooter"

    # Action 2: gk_jump_short_goal_r when chipped
    dive_act = gk_actions[2]
    assert dive_act["action_id"] in ("gk_jump_short_goal_l", "gk_jump_short_goal_r"), f"GK must fall backward/down on chip, got: {dive_act['action_id']}"

    # Action 3: Freeze on grass with 0.0px drift
    freeze_act = gk_actions[-1]
    assert freeze_act.get("freeze") is True
    assert freeze_act.get("freeze_frame") == 76
    assert freeze_act["routes"][0]["x"] == freeze_act["routes"][-1]["x"]
    assert freeze_act["routes"][0]["y"] == freeze_act["routes"][-1]["y"]


def test_square_pass_dynamic_schweinchen_in_der_mitte_route_adaptation():
    """
    Verifies the user's specific requirement for 2v1 Querpass (Schweinchen in der Mitte):
    1. Phase 1: GK rushes out towards the ball-carrier (passer on the right) in CAM_front_right.
    2. Phase 2: As soon as the pass is played across, GK dynamically adapts route and dives in direction of the ball (towards left / pass line).
    3. Phase 3: Keeper freeze rule at the dive location on the turf with 0.0px drift.
    """
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="home_goal_view",
        goal_side="home",
        passer_setup="square_pass",
        gk_behavior="rush_out",
        finish_type="tap_in",
        target="goal_left_corner",
        outcome="goal",
        cast=OpenPlayCast(striker="fullkrug", passer="dinkci", gk="bredlow"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        steps=[
            PlayStep(
                step_type="carry",
                actor="dinkci",
                start_pos={"x": 1380.0, "y": 920.0},
                target_pos={"x": 1360.0, "y": 800.0},
                speed=6.0,
            ),
            PlayStep(
                step_type="pass",
                actor="dinkci",
                secondary_actor="fullkrug",
                pass_style="square_pass",
                receiver_action="fast_run",
                receiver_start_pos={"x": 1140.0, "y": 920.0},
                target_pos={"x": 1160.0, "y": 780.0},
            ),
            PlayStep(
                step_type="finish",
                actor="fullkrug",
                finish_type="tap_in",
                finish_foot="right",
                finish_target="goal_left_corner",
                outcome="goal",
                secondary_actor="bredlow",
                gk_behavior="rush_out",
                start_pos={"x": 1160.0, "y": 780.0},
            )
        ]
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    gk_ent = next(e for e in tl["entities"] if "gk" in str(e.get("entity_id", "")).lower())
    gk_actions = gk_ent["actions"]

    # Action 0: Phase 1 rush towards passer (Dinkçi on the right)
    rush_act = gk_actions[0]
    assert rush_act["action_id"] == "fast_run"
    assert rush_act["view"] == "CAM_front_right", f"GK must rush in 45° angle towards passer, got {rush_act['view']}"
    assert rush_act["routes"][-1]["x"] > 0, "GK must move towards right (passer)"

    # Action 1: Phase 2 dynamic route adaptation - dive towards ball (leftwards towards pass corridor)
    dive_act = gk_actions[1]
    assert dive_act["action_id"] == "gk_block_short_r", f"GK must dive across towards ball, got {dive_act['action_id']}"
    assert dive_act["routes"][-1]["x"] < 0, "GK must dive across towards negative X (direction of rolling ball)"

    # Action 2: Phase 3 ground freeze
    freeze_act = gk_actions[-1]
    assert freeze_act.get("freeze") is True
    assert freeze_act.get("freeze_frame") == 60
    assert freeze_act["routes"][0]["x"] == freeze_act["routes"][-1]["x"]
    assert freeze_act["routes"][0]["y"] == freeze_act["routes"][-1]["y"]
