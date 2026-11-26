import pytest
from types import SimpleNamespace
from pathlib import Path
import math

from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.playbook_models import (
    PenaltyPlaybook,
    PenaltyCast,
    FreekickPlaybook,
    FreekickCast,
    OpenPlayPlaybook,
    PlayStep,
)
from engine.pipeline.resolvers.penalty_timeline import build_penalty_timeline
from engine.pipeline.resolvers.freekick_timeline import build_freekick_timeline
from engine.pipeline.resolvers.open_play_steps import execute_play_sequence
from engine.pipeline.core.pitch import Pitch, transform_point_between_views, transform_cam_between_views
from engine.pipeline.core.background import resolve_background
from config.path_resolver import load_paths_config


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def paths_cfg(project_root):
    return load_paths_config(project_root / "config" / "paths_config.json")


@pytest.fixture
def bg_ctx_front_home(paths_cfg):
    return resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg)


@pytest.fixture
def bg_ctx_front_away(paths_cfg):
    return resolve_background({"view_id": "front_view", "goal_side": "away"}, paths_cfg)


@pytest.fixture
def pitch_front_home(bg_ctx_front_home):
    return Pitch(bg_ctx=bg_ctx_front_home)


@pytest.fixture
def pitch_front_away(bg_ctx_front_away):
    return Pitch(bg_ctx=bg_ctx_front_away)


# =============================================================================
# 1. Penalty Celebration Run: front_view:home vs front_view:away
# =============================================================================

def test_penalty_celebration_opposite_direction_front_view(pitch_front_home, bg_ctx_front_home, pitch_front_away, bg_ctx_front_away):
    """
    Verifies that for a penalty goal in front_view:
    - home goal: shooter turns left (turn_to_run_l) and sprints left (CAM_side_left, total_dx < -250px).
    - away goal: shooter turns right (turn_to_run_r) and sprints right (CAM_side_right, total_dx > +250px).
    - both maintain straight paths (total_dy == 0.0).
    - keeper obeys the Keeper Freeze Rule (motionless freeze frame).
    """
    # 1. Home Goal
    pb_home = PenaltyPlaybook(
        playbook_type="penalty",
        is_goal=True,
        outcome="goal",
        target="goal_left_corner",
        cast=PenaltyCast(shooter="fullkrug", gk="bredlow"),
        attacking_team="werder_bremen",
        defending_team="portugal",
        home_team="werder_bremen",
        away_team="portugal",
        goal_side="home",
        is_away_goal=False,
    )
    tl_home = build_penalty_timeline(pb_home, pitch_front_home, "front_view", bg_ctx_front_home)
    shooter_home = next(e for e in tl_home["entities"] if e["entity_id"] == "player_shooter")
    gk_home = next(e for e in tl_home["entities"] if e["entity_id"] == "player_gk")

    turn_home = next(a for a in shooter_home["actions"] if a["action_id"].startswith("turn_to_run"))
    run_home = next(a for a in shooter_home["actions"] if a["action_id"] == "fast_run")
    arms_home = next(a for a in shooter_home["actions"] if a["action_id"] == "raise_arms")

    assert turn_home["action_id"] == "turn_to_run_l", "Home goal shooter must turn left"
    assert run_home["view"] == "CAM_side_left", "Home goal shooter must run in CAM_side_left"
    assert arms_home["view"] == "CAM_side_left", "Home goal arms raise in CAM_side_left"

    total_dx_home = turn_home["routes"][-1]["x"] + run_home["routes"][-1]["x"]
    total_dy_home = turn_home["routes"][-1]["y"] + run_home["routes"][-1]["y"]
    assert total_dx_home <= -260.0, f"Expected home celebration dx <= -260px, got {total_dx_home:.1f}"
    assert total_dy_home == 0.0, "Expected straight horizontal celebration run"

    # Keeper freeze rule
    assert gk_home["actions"][-1]["routes"][-1]["x"] == 0.0
    assert gk_home["actions"][-1]["routes"][-1]["y"] == 0.0

    # 2. Away Goal
    pb_away = PenaltyPlaybook(
        playbook_type="penalty",
        is_goal=True,
        outcome="goal",
        target="goal_left_corner",
        cast=PenaltyCast(shooter="fullkrug", gk="bredlow"),
        attacking_team="portugal",
        defending_team="werder_bremen",
        home_team="werder_bremen",
        away_team="portugal",
        goal_side="away",
        is_away_goal=True,
    )
    tl_away = build_penalty_timeline(pb_away, pitch_front_away, "front_view", bg_ctx_front_away)
    shooter_away = next(e for e in tl_away["entities"] if e["entity_id"] == "player_shooter")
    gk_away = next(e for e in tl_away["entities"] if e["entity_id"] == "player_gk")

    turn_away = next(a for a in shooter_away["actions"] if a["action_id"].startswith("turn_to_run"))
    run_away = next(a for a in shooter_away["actions"] if a["action_id"] == "fast_run")
    arms_away = next(a for a in shooter_away["actions"] if a["action_id"] == "raise_arms")

    assert turn_away["action_id"] == "turn_to_run_r", "Away goal shooter must turn right"
    assert run_away["view"] == "CAM_side_right", "Away goal shooter must run in CAM_side_right"
    assert arms_away["view"] == "CAM_side_right", "Away goal arms raise in CAM_side_right"

    total_dx_away = turn_away["routes"][-1]["x"] + run_away["routes"][-1]["x"]
    total_dy_away = turn_away["routes"][-1]["y"] + run_away["routes"][-1]["y"]
    assert total_dx_away >= 260.0, f"Expected away celebration dx >= +260px, got {total_dx_away:.1f}"
    assert total_dy_away == 0.0, "Expected straight horizontal celebration run"
    assert abs(total_dx_away + total_dx_home) < 1.0, "Celebration travel distance must be symmetric"

    # Keeper freeze rule
    assert gk_away["actions"][-1]["routes"][-1]["x"] == 0.0
    assert gk_away["actions"][-1]["routes"][-1]["y"] == 0.0


# =============================================================================
# 2. Direct Freekick Celebration Run: front_view:home vs front_view:away
# =============================================================================

def test_freekick_direct_celebration_opposite_direction(pitch_front_home, bg_ctx_front_home, pitch_front_away, bg_ctx_front_away):
    """
    Verifies that for a direct freekick goal in front_view:
    - home goal: shooter runs left with turn_to_run_l and CAM_side_left.
    - away goal: shooter runs right with turn_to_run_r and CAM_side_right.
    """
    # 1. Home Direct Freekick Goal
    pb_home = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        is_goal=True,
        target="goal_right_corner",
        cast=FreekickCast(shooter="weiser", gk="bredlow", wall=["default_germany"]),
        goal_side="home",
        is_away_goal=False,
    )
    tl_home = build_freekick_timeline(pb_home, pitch_front_home, "front_view", bg_ctx_front_home)
    shooter_home = next(e for e in tl_home["entities"] if e["entity_id"] == "player_shooter")

    turn_home = next(a for a in shooter_home["actions"] if a["action_id"].startswith("turn_to_run"))
    run_home = next(a for a in shooter_home["actions"] if a["action_id"] == "fast_run")
    assert turn_home["action_id"] == "turn_to_run_l"
    assert run_home["view"] == "CAM_side_left"
    total_dx_home = turn_home["routes"][-1]["x"] + run_home["routes"][-1]["x"]
    assert total_dx_home <= -260.0

    # 2. Away Direct Freekick Goal
    pb_away = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        is_goal=True,
        target="goal_right_corner",
        cast=FreekickCast(shooter="weiser", gk="bredlow", wall=["default_germany"]),
        goal_side="away",
        is_away_goal=True,
    )
    tl_away = build_freekick_timeline(pb_away, pitch_front_away, "front_view", bg_ctx_front_away)
    shooter_away = next(e for e in tl_away["entities"] if e["entity_id"] == "player_shooter")

    turn_away = next(a for a in shooter_away["actions"] if a["action_id"].startswith("turn_to_run"))
    run_away = next(a for a in shooter_away["actions"] if a["action_id"] == "fast_run")
    assert turn_away["action_id"] == "turn_to_run_r"
    assert run_away["view"] == "CAM_side_right"
    total_dx_away = turn_away["routes"][-1]["x"] + run_away["routes"][-1]["x"]
    assert total_dx_away >= 260.0
    assert abs(total_dx_away + total_dx_home) < 1.0


# =============================================================================
# 3. Open Play Celebration Run: front_view:home vs front_view:away
# =============================================================================

def test_open_play_celebration_opposite_direction(pitch_front_home, bg_ctx_front_home, pitch_front_away, bg_ctx_front_away):
    """
    Verifies that for an open play finish in front_view:
    - home goal: shooter turns left (turn_to_run_l) and runs left (CAM_side_left, dx = -245px).
    - away goal: shooter turns right (turn_to_run_r) and runs right (CAM_side_right, dx = +245px).
    """
    steps = [
        PlayStep(
            step_type="carry",
            actor="fullkrug",
            start_pos=(1280.0, 950.0),
            target_pos=(1280.0, 880.0),
            speed=6.5,
        ),
        PlayStep(
            step_type="finish",
            actor="fullkrug",
            secondary_actor="bredlow",
            finish_type="power",
            finish_foot="right",
            outcome="goal",
            start_pos=(1280.0, 880.0),
        ),
    ]

    # 1. Home Goal
    pb_home = OpenPlayPlaybook(
        playbook_type="open_play",
        is_goal=True,
        steps=steps,
        cast={"striker": "fullkrug", "gk": "bredlow"},
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        goal_side="home",
        is_away_goal=False,
    )
    tl_home = execute_play_sequence(pb_home, steps, pitch_front_home, "front_view", bg_ctx_front_home)
    shooter_home = next(e for e in tl_home["entities"] if e["player_id"] == "fullkrug")
    turn_home = next(a for a in shooter_home["actions"] if a["action_id"].startswith("turn_to_run"))
    run_home = [a for a in shooter_home["actions"] if a["action_id"] == "fast_run"][-1]

    assert turn_home["action_id"] == "turn_to_run_l"
    assert run_home["view"] == "CAM_side_left"
    assert run_home["routes"][-1]["x"] == -245.0

    # 2. Away Goal
    pb_away = OpenPlayPlaybook(
        playbook_type="open_play",
        is_goal=True,
        steps=steps,
        cast={"striker": "fullkrug", "gk": "bredlow"},
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        goal_side="away",
        is_away_goal=True,
    )
    tl_away = execute_play_sequence(pb_away, steps, pitch_front_away, "front_view", bg_ctx_front_away)
    shooter_away = next(e for e in tl_away["entities"] if e["player_id"] == "fullkrug")
    turn_away = next(a for a in shooter_away["actions"] if a["action_id"].startswith("turn_to_run"))
    run_away = [a for a in shooter_away["actions"] if a["action_id"] == "fast_run"][-1]

    assert turn_away["action_id"] == "turn_to_run_r"
    assert run_away["view"] == "CAM_side_right"
    assert run_away["routes"][-1]["x"] == 245.0


# =============================================================================
# 4. Pipeline Timeline Generation & File Suffix Parity
# =============================================================================

def test_generate_timeline_front_view_away_options():
    """
    Verifies that generate_timeline_from_playbook correctly recognizes:
    - view="front_view:away" -> world.goal_side="away", render.out_name ends with _front_away
    - view="front_view:home" -> world.goal_side="home", render.out_name ends with _front_home
    - view="front_view" with goal_side="away" -> render.out_name ends with _front_away
    """
    # 1. front_view:away
    pb1 = {
        "playbook_type": "penalty",
        "out_name": "test_pen_away_opt",
        "view": "front_view:away",
        "is_goal": True,
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl1 = generate_timeline_from_playbook(pb1)
    assert tl1["world"]["goal_side"] == "away"
    assert tl1["world"]["is_away_goal"] is True
    assert tl1["render"]["goal_side"] == "away"
    assert tl1["render"]["is_away_goal"] is True
    assert tl1["render"]["out_name"].endswith("_front_away")

    # 2. front_view:home
    pb2 = {
        "playbook_type": "penalty",
        "out_name": "test_pen_home_opt",
        "view": "front_view:home",
        "is_goal": True,
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl2 = generate_timeline_from_playbook(pb2)
    assert tl2["world"]["goal_side"] == "home"
    assert tl2["world"]["is_away_goal"] is False
    assert tl2["render"]["goal_side"] == "home"
    assert tl2["render"]["is_away_goal"] is False
    assert tl2["render"]["out_name"].endswith("_front_home")

    # 3. front_view with explicit goal_side="away"
    pb3 = {
        "playbook_type": "penalty",
        "out_name": "test_pen_away_explicit",
        "view": "front_view",
        "goal_side": "away",
        "is_goal": True,
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl3 = generate_timeline_from_playbook(pb3)
    assert tl3["world"]["goal_side"] == "away"
    assert tl3["render"]["goal_side"] == "away"
    assert tl3["render"]["out_name"].endswith("_front_away")


# =============================================================================
# 5. Freekick Cross Striker Celebration Inversion
# =============================================================================

def test_freekick_cross_striker_celebration_inversion(pitch_front_home, bg_ctx_front_home, pitch_front_away, bg_ctx_front_away):
    """
    Verifies that for a freekick cross header goal in front_view,
    the striker's celebration run direction is reversed when attacking the away goal.
    """
    pb_home = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="cross",
        is_goal=True,
        target="goal_left_corner",
        cast=FreekickCast(shooter="weiser", gk="bredlow", striker="fullkrug", wall=["default_germany"]),
        goal_side="home",
        is_away_goal=False,
    )
    tl_home = build_freekick_timeline(pb_home, pitch_front_home, "front_view", bg_ctx_front_home)
    striker_home = next(e for e in tl_home["entities"] if e["entity_id"] == "player_striker")
    turn_home = next(a for a in striker_home["actions"] if a["action_id"].startswith("turn_to_run"))
    run_home = [a for a in striker_home["actions"] if a["action_id"] == "fast_run"][-1]
    dx_home = turn_home["routes"][-1]["x"] + run_home["routes"][-1]["x"]

    pb_away = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="cross",
        is_goal=True,
        target="goal_left_corner",
        cast=FreekickCast(shooter="weiser", gk="bredlow", striker="fullkrug", wall=["default_germany"]),
        goal_side="away",
        is_away_goal=True,
    )
    tl_away = build_freekick_timeline(pb_away, pitch_front_away, "front_view", bg_ctx_front_away)
    striker_away = next(e for e in tl_away["entities"] if e["entity_id"] == "player_striker")
    turn_away = next(a for a in striker_away["actions"] if a["action_id"].startswith("turn_to_run"))
    run_away = [a for a in striker_away["actions"] if a["action_id"] == "fast_run"][-1]
    dx_away = turn_away["routes"][-1]["x"] + run_away["routes"][-1]["x"]

    # When home runs in one direction, away must run in the opposite direction
    assert (dx_home > 0 and dx_away < 0) or (dx_home < 0 and dx_away > 0), (
        f"Striker celebration should run in opposite directions: home={dx_home:.1f}px, away={dx_away:.1f}px"
    )
    assert turn_home["action_id"] != turn_away["action_id"], "Turn actions must be inverted"
    assert run_home["view"] != run_away["view"], "Run views must be inverted"


# =============================================================================
# 6. Front View Away Side: Identical Goal Anchors & Inverted Wappen (Crest)
# =============================================================================

def test_front_view_away_wappen_and_goalanchors_invariance(pitch_front_home, bg_ctx_front_home, pitch_front_away, bg_ctx_front_away, paths_cfg):
    """
    Verifies that for front_view:away:
    1. Goal anchors (left_corner, right_corner, left_down, right_down, middle, middle_high)
       are 100% IDENTICAL to front_view:home.
    2. Coordinate transformations between front_view:home and front_view:away are identity transforms.
    3. Camera angles between front_view:home and front_view:away are identity transforms.
    4. The club crest (wappen) in the crowd flag layer switches to the away team when goal_side == 'away'.
    """
    from engine.pipeline.timeline_to_composite import _build_crowd_flag_layers

    # 1. Goal anchors are identical
    for k in ["left_corner", "right_corner", "left_down", "right_down", "goal_middle", "goal_middle_high", "11m", "goal_line"]:
        if k in pitch_front_home.goal_targets:
            assert k in pitch_front_away.goal_targets, f"Missing {k} in front_away targets"
            assert pitch_front_home.goal_targets[k] == pitch_front_away.goal_targets[k], (
                f"Anchor {k} differs between home and away in front_view!"
            )

    # 2. Coordinate transformations between front_view:home and front_view:away are identical
    test_points = [(1282.5, 780.7), (1120.0, 572.0), (1438.0, 572.0), (1050.0, 895.0), (1510.0, 895.0)]
    for sx, sy in test_points:
        tx, ty = transform_point_between_views(sx, sy, "front_view", "home", "front_view", "away", paths_cfg)
        assert (tx, ty) == (sx, sy), f"Point ({sx}, {sy}) shifted during front_view:home -> front_view:away: ({tx}, {ty})"

        rx, ry = transform_point_between_views(tx, ty, "front_view", "away", "front_view", "home", paths_cfg)
        assert (rx, ry) == (sx, sy), f"Point shifted during roundtrip: ({rx}, {ry})"

    # 3. Camera angles are identical
    for cam in ["CAM_back", "CAM_front", "CAM_side_left", "CAM_side_right"]:
        trans_cam = transform_cam_between_views(cam, "front_view", "home", "front_view", "away")
        assert trans_cam == cam, f"Camera {cam} changed between front_view:home and front_view:away: {trans_cam}"

    # 4. Club crest (Wappen) in crowd flag layer switches to away team
    render_home = {
        "match_context": {"home_team": "germany", "away_team": "portugal"},
        "is_away_goal": False,
        "goal_side": "home",
        "focus_team": "home",
    }
    render_away = {
        "match_context": {"home_team": "germany", "away_team": "portugal"},
        "is_away_goal": True,
        "goal_side": "away",
        "focus_team": "away",
    }
    assets_root = Path(paths_cfg["assets_root"])

    flags_home = _build_crowd_flag_layers(render_home, bg_ctx_front_home, assets_root, duration_sec=5.0)
    flags_away = _build_crowd_flag_layers(render_away, bg_ctx_front_away, assets_root, duration_sec=5.0)

    assert len(flags_home) >= 1, "Should have crowd flag for home"
    assert len(flags_away) >= 1, "Should have crowd flag for away"

    # Home flag should use home_team (germany) and away flag should use away_team (portugal)
    assert "germany" in flags_home[0]["png"].lower(), f"Home flag should be germany: {flags_home[0]['png']}"
    assert "portugal" in flags_away[0]["png"].lower(), f"Away flag should be portugal: {flags_away[0]['png']}"

    # Both flags must be positioned at the identical crowd spot (1280, 344)
    pos_home = flags_home[0]["anim"]["pos"][0]
    pos_away = flags_away[0]["anim"]["pos"][0]
    assert (pos_home["x"], pos_home["y"]) == (pos_away["x"], pos_away["y"]), (
        f"Flag position should be identical: home={pos_home}, away={pos_away}"
    )


# =============================================================================
# 7. Front View Away Side: Freekick Wall Positioning, Ball Arc, & Target Corner
# =============================================================================

def test_front_view_away_freekick_wall_and_ball_physics(pitch_front_away, bg_ctx_front_away):
    """
    Verifies that for front_view:away freekick:
    1. Wall is placed strictly between the ball and the goal (Y_goal < Y_wall < Y_ball < Y_shooter).
       The wall does NOT spawn in front of the shooter or towards the camera.
    2. Ball trajectory height (Z) and zenith scale do not explode into outer space (Y > 0 across entire flight).
    3. Ball target corner is strictly preserved (goal_left_corner -> X ~ 1120, NOT inverted to right corner 1438).
    4. Goalkeeper dives to the correct corner matching the ball destination.
    """
    # ── Test Left Corner Shot ──
    pb_left = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        is_goal=True,
        target="goal_left_corner",
        cast=FreekickCast(shooter="weiser", gk="bredlow", wall=["default_germany", "default_germany"]),
        goal_side="away",
        is_away_goal=True,
        click_x=1280.0,
        click_y=880.0,
    )
    tl_left = build_freekick_timeline(pb_left, pitch_front_away, "front_view", bg_ctx_front_away)

    # 1. Wall Placement
    shooter_ent = next(e for e in tl_left["entities"] if e["entity_id"] == "player_shooter")
    wall_ents = [e for e in tl_left["entities"] if "wall" in e["entity_id"]]
    assert len(wall_ents) >= 1, "Expected wall entities to be created"

    shooter_y = shooter_ent["spawn_offset"]["y"]
    wall_y = wall_ents[0]["spawn_offset"]["y"]
    ball_start_y = 880.0
    goal_line_y = 706.5

    assert wall_y < ball_start_y, f"Wall y ({wall_y:.1f}) must be closer to the goal than ball y ({ball_start_y:.1f})"
    assert wall_y > goal_line_y, f"Wall y ({wall_y:.1f}) must be on the pitch in front of the goal ({goal_line_y:.1f})"
    assert wall_y < shooter_y, f"Wall y ({wall_y:.1f}) must be closer to goal than shooter y ({shooter_y:.1f})"
    assert 780.0 < wall_y < 830.0, f"Wall y ({wall_y:.1f}) expected ~800px for 9.15m distance"

    # 2. Ball Flight & Arc
    ball_prop = next(p for p in tl_left["props"] if p.get("id") == "ball" or p.get("prop_id") == "ball_still" or "ball" in str(p.get("prop_entity_id", "")))
    flight_mode = ball_prop["mode_timeline"][1]
    flight_pos = flight_mode["anim"]["pos"]

    min_y_left = min(pt["y"] for pt in flight_pos)
    assert min_y_left > 400.0, (
        f"Ball height arc exploded into outer space: min_y={min_y_left:.1f}px (expected ~570px)"
    )

    # 3. Target Corner Preservation (Left Corner -> X ~ 1120)
    end_point_left = flight_pos[-1]
    assert end_point_left["x"] < 1200.0, (
        f"Expected ball to hit left corner (X < 1200), got X={end_point_left['x']:.1f} (inversion bug)"
    )
    assert abs(end_point_left["x"] - 1120.0) < 5.0, (
        f"Expected exact left corner X=1120.0, got X={end_point_left['x']:.1f}"
    )

    # 4. GK Dive Direction Alignment
    gk_ent = next(e for e in tl_left["entities"] if e["entity_id"] == "player_gk")
    gk_jump = next(a for a in gk_ent["actions"] if a["action_id"].startswith("gk_jump"))
    gk_route_x = sum(r["x"] for r in gk_jump.get("routes", []))
    assert gk_route_x < 0, f"Expected GK to dive towards screen-left for left corner, got route_x={gk_route_x}"

    # ── Test Right Corner Shot ──
    pb_right = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        is_goal=True,
        target="goal_right_corner",
        cast=FreekickCast(shooter="weiser", gk="bredlow", wall=["default_germany", "default_germany"]),
        goal_side="away",
        is_away_goal=True,
        click_x=1280.0,
        click_y=880.0,
    )
    tl_right = build_freekick_timeline(pb_right, pitch_front_away, "front_view", bg_ctx_front_away)
    ball_prop_r = next(p for p in tl_right["props"] if p.get("id") == "ball" or p.get("prop_id") == "ball_still" or "ball" in str(p.get("prop_entity_id", "")))
    flight_pos_r = ball_prop_r["mode_timeline"][1]["anim"]["pos"]
    end_point_right = flight_pos_r[-1]

    assert end_point_right["x"] > 1350.0, (
        f"Expected ball to hit right corner (X > 1350), got X={end_point_right['x']:.1f}"
    )
    assert abs(end_point_right["x"] - 1438.0) < 5.0, (
        f"Expected exact right corner X=1438.0, got X={end_point_right['x']:.1f}"
    )


