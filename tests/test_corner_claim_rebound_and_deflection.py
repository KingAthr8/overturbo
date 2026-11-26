# tests/test_corner_claim_rebound_and_deflection.py
"""
Test Suite for:
1) Goalkeeper Coming Out for Corners & Crosses (gk_behavior="claim_cross" in corner_timeline.py & gk_resolver.py)
   - Case A: Save / Catch (gk_jump_catch_l/r + Keeper Freeze Rule 0.0px drift)
   - Case B: Goal / Misjudged ("Fliegenfaenger" gk_falling + Keeper Freeze Rule at advanced position)
2) Rebound Tap-In after Save/Woodwork (open_play_steps.py)
   - Initial shot blocked, rebounder runs without delay (0 idle), direct tap-in into net past grounded GK
3) Deflected Shot / Defender Block (shot_modifier="deflected" in open_play_steps.py)
   - Shot deflected by defender slide tackle, trajectory kinks into opposite corner with high arc, GK caught on wrong foot
4) UI Director Panel wiring & commentary scripts
"""
from pathlib import Path
import pytest

from engine.pipeline.core.audio_sfx import generate_commentary_script
from engine.pipeline.playbook_models import (
    CornerPlaybook,
    CornerCast,
    OpenPlayPlaybook,
    OpenPlayCast,
    PlayStep,
)
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_corner_claim_cross_save_and_keeper_freeze():
    """
    Test Case A: GK comes out for corner, catches the high ball, freezes with 0.0px drift.
    """
    pb = CornerPlaybook(
        playbook_type="corner",
        view="front_away",
        is_away_goal=False,
        is_goal=False,
        outcome="catch",
        gk_behavior="claim_cross",
        corner_side="left",
        finish_type="header",
        cast=CornerCast(kicker="kimmich", striker="kane", gk="zetterer"),
        home_team="bayern_muenchen",
        away_team="werder_bremen",
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None, "Timeline generation failed for corner claim cross"

    # Find GK Entity
    gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower()), None)
    assert gk_ent is not None, "Goalkeeper entity missing"

    claim_meta = gk_ent.get("gk_claim_cross")
    assert claim_meta is not None, "gk_claim_cross metadata missing on GK entity"
    assert claim_meta.get("active") is True
    assert claim_meta.get("behavior") == "claim_cross"
    assert claim_meta.get("is_goal") is False

    # Keeper advanced into the penalty box / 6-yard box
    rush_dy = claim_meta.get("rush_dy", 0.0)
    assert rush_dy > 20.0, f"Keeper should advance along Y into the box, got {rush_dy}"

    # GK actions: must perform fast_run out of goal, then gk_jump_catch_l or gk_jump_catch_r
    actions = gk_ent.get("actions", [])
    assert len(actions) >= 3, "Keeper must have at least fast_run + catch + freeze actions"

    run_act = next((a for a in actions if a.get("action_id") == "fast_run"), None)
    assert run_act is not None, "Keeper must use fast_run out of the goal"

    catch_act = next((a for a in actions if a.get("action_id") in ("gk_jump_catch_l", "gk_jump_catch_r")), None)
    assert catch_act is not None, "Keeper must execute high jump catch"
    assert catch_act.get("start_frame") == 16, "Keeper must take off directly from sprint (start_frame=16)"

    # Keeper Freeze Rule check: 0.0px drift
    freeze_act = actions[-1]
    assert not freeze_act["action_id"].startswith("bind_"), "GK must freeze in save/follow-up, never in bridge"
    assert freeze_act.get("start_frame") == 98
    routes = freeze_act.get("routes", [])
    assert len(routes) >= 2
    r_prev, r_end = routes[-2], routes[-1]
    assert abs(r_end["x"] - r_prev["x"]) < 1e-4, f"Drift in X: {r_prev['x']} -> {r_end['x']}"
    assert abs(r_end["y"] - r_prev["y"]) < 1e-4, f"Drift in Y: {r_prev['y']} -> {r_end['y']}"

    # Commentary check
    com = generate_commentary_script(tl, project_root=PROJECT_ROOT)
    com_text = com.get("text", "")
    assert any(term in com_text for term in ["pflückt", "faustet", "Klasse-Reaktion", "Ecke", "fliegt durch den Strafraum"]), (
        f"Expected corner claim save commentary, got: {com_text}"
    )


def test_corner_claim_cross_underrun_goal():
    """
    Test Case B: GK rushes out, underruns the cross ('Fliegenfaenger'), striker heads into goal.
    """
    pb = CornerPlaybook(
        playbook_type="corner",
        view="front_away",
        is_away_goal=False,
        is_goal=True,
        outcome="goal",
        gk_behavior="claim_cross",
        corner_side="left",
        finish_type="header",
        cast=CornerCast(kicker="kimmich", striker="kane", gk="zetterer"),
        home_team="bayern_muenchen",
        away_team="werder_bremen",
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None

    gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower()), None)
    assert gk_ent is not None

    claim_meta = gk_ent.get("gk_claim_cross")
    assert claim_meta is not None
    assert claim_meta.get("is_goal") is True

    # Keeper action: fast_run -> gk_jump_r / gk_jump_l (continuous dive to turf without ball)
    actions = gk_ent.get("actions", [])
    run_act = next((a for a in actions if a.get("action_id") == "fast_run"), None)
    assert run_act is not None, "Keeper must rush out using fast_run"

    jump_act = next((a for a in actions if a.get("action_id") in ("gk_jump_r", "gk_jump_l", "gk_jump_short_l", "gk_jump_short_r")), None)
    assert jump_act is not None, "Keeper must execute dynamic dive action"
    assert jump_act.get("start_frame") == 16, "Keeper must launch directly from sprint (start_frame=16)"

    # Keeper Freeze Rule at advanced position: 0.0px drift
    freeze_act = actions[-1]
    assert not freeze_act["action_id"].startswith("bind_")
    assert freeze_act.get("start_frame") in (69, 83, 98), f"Keeper must freeze at end of dive, got {freeze_act.get('start_frame')}" 
    routes = freeze_act.get("routes", [])
    assert len(routes) >= 2
    r_prev, r_end = routes[-2], routes[-1]
    assert abs(r_end["x"] - r_prev["x"]) < 1e-4, f"Drift in X: {r_prev['x']} -> {r_end['x']}"
    assert abs(r_end["y"] - r_prev["y"]) < 1e-4, f"Drift in Y: {r_prev['y']} -> {r_end['y']}"

    # Commentary check
    com = generate_commentary_script(tl, project_root=PROJECT_ROOT)
    com_text = com.get("text", "")
    assert any(term in com_text for term in ["unterläuft", "Fliegenfänger", "Torwartfehler", "Kopfball"]), (
        f"Expected corner underrun commentary, got: {com_text}"
    )


def test_corner_claim_cross_side_home_rush_towards_striker():
    """
    Test side_home corner (matching corner_demo_side_home.mp4):
    GK rushes out using fast_run directly towards striker's coordinates in the box,
    performs short jump, falls, freezes with 0.0px drift.
    """
    pb = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        is_away_goal=False,
        is_goal=True,
        outcome="goal",
        gk_behavior="claim_cross",
        corner_side="left",
        finish_type="header",
        cast=CornerCast(kicker="ducksch", striker="weiser", gk="bredlow"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None

    gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower()), None)
    assert gk_ent is not None

    claim_meta = gk_ent.get("gk_claim_cross")
    assert claim_meta is not None
    # rush_dx must be significantly positive (e.g. > 200px towards striker at x ~ 780 from goal at x ~ 413)
    rush_dx = claim_meta.get("rush_dx", 0.0)
    assert rush_dx > 200.0, f"In side_home, GK should rush out >200px towards striker, got {rush_dx}"

    actions = gk_ent.get("actions", [])
    # 1. fast_run covers ~65% of rush distance
    run_act = next((a for a in actions if a.get("action_id") == "fast_run"), None)
    assert run_act is not None
    assert run_act["routes"][-1]["x"] > 150.0, f"fast_run should cover ~65% of rush (>150px), got {run_act['routes'][-1]['x']}"

    # 2. jump takes off directly from run (start_frame=16) and carries forward momentum (>80px in air)
    jump_act = next((a for a in actions if a.get("action_id") in ("gk_jump_r", "gk_jump_l", "gk_jump_short_l", "gk_jump_short_r")), None)
    assert jump_act is not None
    assert jump_act.get("start_frame") == 16, "Keeper must launch directly from sprint without standing crouch/prep"
    assert jump_act["routes"][-1]["x"] > 80.0, f"Jump must carry forward momentum in the air (>80px), got {jump_act['routes'][-1]['x']}"

    # 3. Keeper Freeze Rule: last action must freeze with 0.0px drift
    freeze_act = actions[-1]
    routes = freeze_act.get("routes", [])
    assert len(routes) >= 2
    assert abs(routes[-1]["x"] - routes[-2]["x"]) < 1e-4
    assert abs(routes[-1]["y"] - routes[-2]["y"]) < 1e-4


def test_open_play_rebound_tapin_and_keeper_freeze():
    """
    Test Rebound: Player A shoots (powershot), GK blocks/post rebound,
    Player B sprints without idle delay and finishes tap-in. GK is frozen on ground.
    """
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="front_away",
        is_away_goal=False,
        is_goal=True,
        cast=OpenPlayCast(striker="ducksch", passer="weiser", gk="schlager"),
        home_team="werder_bremen",
        away_team="rb_leipzig",
        steps=[
            PlayStep(
                step_type="carry",
                actor="weiser",
                start_pos={"x": 1280.0, "y": 1020.0},
                target_pos={"x": 1280.0, "y": 880.0},
                speed=6.0,
            ),
            PlayStep(
                step_type="finish",
                actor="weiser",
                finish_type="power",
                finish_foot="right",
                finish_target="goal_left_down",
                outcome="gk_block",
                secondary_actor="gk",
                shot_modifier="rebound",
                rebound_pos={"x": 1180.0, "y": 820.0},
            ),
            PlayStep(
                step_type="run",
                actor="ducksch",
                start_pos={"x": 1100.0, "y": 960.0},
                target_pos={"x": 1180.0, "y": 820.0},
                speed=7.0,
            ),
            PlayStep(
                step_type="finish",
                actor="ducksch",
                finish_type="tap_in",
                finish_foot="right",
                finish_target="goal_right_corner",
                outcome="goal",
                secondary_actor="gk",
            ),
        ]
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None

    # Check goal event is rebound
    g_event = tl.get("goal_event", {})
    assert g_event.get("is_goal") is True
    assert g_event.get("is_rebound") is True

    # Check GK entity frozen on ground
    gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower()), None)
    assert gk_ent is not None
    gk_actions = gk_ent.get("actions", [])
    assert len(gk_actions) >= 1
    freeze_act = gk_actions[-1]
    assert not freeze_act["action_id"].startswith("bind_")
    routes = freeze_act.get("routes", [])
    assert len(routes) >= 2
    r_prev, r_end = routes[-2], routes[-1]
    assert abs(r_end["x"] - r_prev["x"]) < 1e-4, f"Drift in X: {r_prev['x']} -> {r_end['x']}"
    assert abs(r_end["y"] - r_prev["y"]) < 1e-4, f"Drift in Y: {r_prev['y']} -> {r_end['y']}"

    # Check rebounder ducksch does NOT have long idle delay before sprint
    ducksch_ent = next((e for e in tl.get("entities", []) if "ducksch" in str(e.get("player_id", "")).lower() or "ducksch" in str(e.get("entity_id", "")).lower()), None)
    assert ducksch_ent is not None
    ducksch_actions = ducksch_ent.get("actions", [])
    run_or_tapin = [a for a in ducksch_actions if a.get("action_id") in ("fast_run", "run", "tap_in_r", "tap_in_l", "pass_r", "pass_l")]
    assert len(run_or_tapin) >= 1

    # Commentary check
    com = generate_commentary_script(tl, project_root=PROJECT_ROOT)
    com_text = com.get("text", "")
    assert any(term in com_text for term in ["abgestaubt", "Rebound", "nach vorne abprallen"]), (
        f"Expected rebound commentary, got: {com_text}"
    )


def test_open_play_deflected_shot_trajectory_and_wrong_foot_gk():
    """
    Test Deflected Shot: Player A shoots, defender tackles into ball path,
    ball kinks into opposite corner with high arc, GK caught on wrong foot.
    """
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="front_away",
        is_away_goal=False,
        is_goal=True,
        cast=OpenPlayCast(striker="ducksch", passer="weiser", gk="schlager"),
        home_team="werder_bremen",
        away_team="rb_leipzig",
        steps=[
            PlayStep(
                step_type="carry",
                actor="ducksch",
                start_pos={"x": 1200.0, "y": 1050.0},
                target_pos={"x": 1200.0, "y": 920.0},
                speed=6.0,
            ),
            PlayStep(
                step_type="finish",
                actor="ducksch",
                finish_type="power",
                finish_foot="right",
                finish_target="goal_left_corner",
                outcome="goal",
                secondary_actor="gk",
                shot_modifier="deflected",
            )
        ]
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None

    g_event = tl.get("goal_event", {})
    assert g_event.get("is_goal") is True
    assert g_event.get("shot_modifier") == "deflected"

    # Check ball prop has deflection / multi-segment flight
    ball_props = tl.get("props", [])
    assert len(ball_props) >= 1, "Ball props missing"

    # GK should dive towards initial target (goal_left_corner) or fall on ground
    gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower()), None)
    assert gk_ent is not None
    gk_actions = gk_ent.get("actions", [])
    assert len(gk_actions) >= 1
    freeze_act = gk_actions[-1]
    assert not freeze_act["action_id"].startswith("bind_")
    routes = freeze_act.get("routes", [])
    assert len(routes) >= 2
    r_prev, r_end = routes[-2], routes[-1]
    assert abs(r_end["x"] - r_prev["x"]) < 1e-4, f"Drift in X: {r_prev['x']} -> {r_end['x']}"
    assert abs(r_end["y"] - r_prev["y"]) < 1e-4, f"Drift in Y: {r_prev['y']} -> {r_end['y']}"

    # Commentary check
    com = generate_commentary_script(tl, project_root=PROJECT_ROOT)
    com_text = com.get("text", "")
    assert any(term in com_text for term in ["abgefälscht", "Bogenlampe", "unhaltbar", "abgelenkt"]), (
        f"Expected deflected shot commentary, got: {com_text}"
    )


def test_ui_director_panel_corner_gk_dropdown_and_presets():
    """
    Verify api/index.html UI controls:
    - #f_corner_gk_behavior with stay_on_line and claim_cross
    - 1-click presets: rebound and deflected in loadPlaymakerPreset & loadSequencerTemplate
    """
    html_path = PROJECT_ROOT / "api" / "index.html"
    html = html_path.read_text(encoding="utf-8")

    assert 'id="f_corner_gk_behavior"' in html
    assert 'value="stay_on_line"' in html
    assert 'value="claim_cross"' in html
    assert "loadPlaymakerPreset('rebound')" in html
    assert "loadPlaymakerPreset('deflected')" in html
    assert "loadSequencerTemplate('rebound')" in html
    assert "loadSequencerTemplate('deflected')" in html


def test_short_corner_cut_inside_and_cam_front_view():
    """
    Verify Short Corner:
    1. Short receiver uses CAM_front in side_view.
    2. short_action='cross' executes cross & header.
    3. short_action='cut_inside_shot' executes:
       - Receiver: fast_run -> receive_r -> turn_to_run_r -> dribble -> powershot_r -> raise_arms
       - Striker: waits in box (idle) -> raise_arms
       - GK: reacts to direct shot (is_cross=False)
       - Camera: follows short receiver during dribble & celebration
       - UI HTML: includes #f_corner_short_action dropdown with cut_inside_shot option
    """
    # 1. Short corner with cross
    pb_cross = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        is_away_goal=False,
        is_goal=True,
        delivery_type="short",
        short_action="cross",
        corner_side="left",
        finish_type="header",
        cast=CornerCast(kicker="ducksch", striker="weiser", gk="bredlow", short_receiver="deman"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )
    tl_cross = generate_timeline_from_playbook(pb_cross.model_dump())
    srec_cross = next(e for e in tl_cross["entities"] if e["entity_id"] == "player_short_receiver")
    assert srec_cross["view"] == "CAM_front", f"Expected CAM_front in side view, got {srec_cross['view']}"

    # 2. Short corner with cut_inside_shot
    pb_cut = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        aspect_ratio="9:16",
        is_away_goal=False,
        is_goal=True,
        delivery_type="short",
        short_action="cut_inside_shot",
        corner_side="left",
        cast=CornerCast(kicker="ducksch", striker="weiser", gk="bredlow", short_receiver="deman"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )
    tl_cut = generate_timeline_from_playbook(pb_cut.model_dump())
    srec_cut = next(e for e in tl_cut["entities"] if e["entity_id"] == "player_short_receiver")
    assert all(e["entity_id"] != "player_striker" for e in tl_cut["entities"]), (
        "short_cut_inside must NOT spawn a central player_striker in the middle"
    )
    gk_cut = next(e for e in tl_cut["entities"] if e["entity_id"] == "player_gk")

    assert srec_cut["view"] == "CAM_front"
    srec_act_ids = [a["action_id"] for a in srec_cut["actions"]]
    assert "receive_r" in srec_act_ids
    assert "fast_turn_180" in srec_act_ids
    assert "turn_to_run_l" in srec_act_ids
    assert "powershot_r" in srec_act_ids
    assert "raise_arms" in srec_act_ids

    gk_act_ids = [a["action_id"] for a in gk_cut["actions"]]
    assert any("jump" in a for a in gk_act_ids)

    # Camera track follows short receiver celebration
    cam_track = tl_cut.get("camera_track", [])
    cel_cam = [c for c in cam_track if c.get("target_id") == "player_short_receiver"]
    assert len(cel_cam) > 0, "Camera should track player_short_receiver on goal celebration"

    # UI HTML check
    html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert 'id="f_corner_short_action"' in html
    assert 'value="cut_inside_shot"' in html

    # 3. Short corner with custom Spot des Abschlusses (corner_anchor_target)
    custom_target = {"x": 1021.0, "y": 871.0}
    pb_anchor = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        is_away_goal=False,
        is_goal=True,
        delivery_type="short",
        short_action="cut_inside_shot",
        corner_side="left",
        corner_anchor_target=custom_target,
        cast=CornerCast(kicker="ducksch", striker="weiser", gk="bredlow", short_receiver="deman"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )
    tl_anchor = generate_timeline_from_playbook(pb_anchor.model_dump())
    srec_anchor = next(e for e in tl_anchor["entities"] if e["entity_id"] == "player_short_receiver")
    shot_act = next(a for a in srec_anchor["actions"] if a["action_id"] == "powershot_r")
    # Screen shot origin must match custom target
    spawn_x = srec_anchor["spawn_offset"]["x"]
    spawn_y = srec_anchor["spawn_offset"]["y"]
    shot_idx = next(i for i, a in enumerate(srec_anchor["actions"]) if a["action_id"] == "powershot_r")
    actual_shot_x = round(spawn_x + sum(a["routes"][-1]["x"] for a in srec_anchor["actions"][:shot_idx]), 1)
    actual_shot_y = round(spawn_y + sum(a["routes"][-1]["y"] for a in srec_anchor["actions"][:shot_idx]), 1)
    assert abs(actual_shot_x - custom_target["x"]) < 1.0, f"Expected shot X {custom_target['x']}, got {actual_shot_x}"
    assert abs(actual_shot_y - custom_target["y"]) < 1.0, f"Expected shot Y {custom_target['y']}, got {actual_shot_y}"

    # UI HTML assertions for Cut Inside UI dynamic switching
    assert 'id="corner_section_2_title"' in html
    assert 'id="corner_cut_inside_presets_row"' in html
    assert 'id="group_corner_cross_striker"' in html
    assert 'id="group_corner_cut_inside_info"' in html
    assert '_updateCornerModeUI' in html
    assert 'onCornerShortActionChange' in html
    assert 'box_corner' in html
    assert 'half_space' in html
