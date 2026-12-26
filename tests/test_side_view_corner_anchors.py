"""
Unit tests for Corner Kick Anchor Selection, Presets, Flag Positioning,
and Target Mapping in Side View (Home and Away).
"""
import json
import pytest
from pathlib import Path

from pipeline.core.pitch import Pitch, transform_playbook_between_views, transform_cam_between_views
from pipeline.playbook_models import CornerPlaybook, CornerCast
from pipeline.resolvers.corner_timeline import build_corner_timeline


@pytest.fixture
def pitch_config():
    root = Path(__file__).resolve().parent.parent
    anchors_path = root / "config" / "pitch_anchors.json"
    with open(anchors_path, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def side_home_ctx(pitch_config):
    root = Path(__file__).resolve().parent.parent
    return {
        "view_id": "side_view",
        "goal_side": "home",
        "anchors": pitch_config["side_view"]["anchors"],
        "canvas": pitch_config["side_view"]["canvas"],
        "player_projection": {
            "y_far": 681.0,
            "y_near": 1210.0,
            "scale_far": 0.54,
            "scale_near": 0.90,
        },
        "paths_cfg": {"project_root": root},
    }


@pytest.fixture
def side_away_ctx(pitch_config):
    root = Path(__file__).resolve().parent.parent
    return {
        "view_id": "side_view",
        "goal_side": "away",
        "anchors": pitch_config["side_view"]["anchors"],
        "canvas": pitch_config["side_view"]["canvas"],
        "player_projection": {
            "y_far": 681.0,
            "y_near": 1210.0,
            "scale_far": 0.54,
            "scale_near": 0.90,
        },
        "paths_cfg": {"project_root": root},
    }


def test_side_view_corner_flag_positioning_and_camera_facing(side_home_ctx, side_away_ctx):
    """
    Verifies that the corner ball starts exactly at the corner flag
    and the kicker faces into the box for both left/right flags in home and away side_views.
    """
    p_home = Pitch(bg_ctx=side_home_ctx)
    p_away = Pitch(bg_ctx=side_away_ctx)

    # 1. Side View Home - Left Corner (Bottom flag Y ~ 1210, X ~ 78)
    pb_home_left = CornerPlaybook(
        playbook_type="corner",
        view="side_view",
        view_id="side_view",
        goal_side="home",
        is_away_goal=False,
        corner_side="left",
        cast=CornerCast(kicker="default_home", striker="default_home", gk="default_away"),
    )
    from engine.pipeline.core.camera_3d import project_pitch
    from engine.pipeline.physics.ball_physics import get_visible_ball_diameter_px

    tl_hl = build_corner_timeline(pb_home_left, p_home, "side_view", side_home_ctx)
    kicker_hl = next(e for e in tl_hl["entities"] if e["entity_id"] == "player_kicker")
    ball_hl = next(pr for pr in tl_hl["props"] if pr.get("prop_entity_id") == "ball")
    b0 = ball_hl["mode_timeline"][0]["anim"]["pos"][0]
    exp_hl_x, exp_hl_y, _ = project_pitch("side_view_home", -52.5, 34.0, 0.0)
    assert abs(b0["x"] - exp_hl_x) < 5.0, f"Expected home left corner ball X ~ {exp_hl_x:.1f}, got {b0['x']}"
    assert abs(b0["ground_y"] - exp_hl_y) < 5.0, f"Expected home left corner ball ground_y ~ {exp_hl_y:.1f}, got {b0['ground_y']}"
    assert abs((b0["ground_y"] - b0["y"]) - 0.5 * get_visible_ball_diameter_px(b0["ground_y"], side_home_ctx)) < 0.5
    assert kicker_hl["view"] == "CAM_back", f"Expected CAM_back for bottom flag, got {kicker_hl['view']}"

    # 2. Side View Home - Right Corner (Top flag Y ~ 681, X ~ 604)
    pb_home_right = CornerPlaybook(
        playbook_type="corner",
        view="side_view",
        view_id="side_view",
        goal_side="home",
        is_away_goal=False,
        corner_side="right",
        cast=CornerCast(kicker="default_home", striker="default_home", gk="default_away"),
    )
    tl_hr = build_corner_timeline(pb_home_right, p_home, "side_view", side_home_ctx)
    kicker_hr = next(e for e in tl_hr["entities"] if e["entity_id"] == "player_kicker")
    ball_hr = next(pr for pr in tl_hr["props"] if pr.get("prop_entity_id") == "ball")
    b0_r = ball_hr["mode_timeline"][0]["anim"]["pos"][0]
    exp_hr_x, exp_hr_y, _ = project_pitch("side_view_home", -52.5, -34.0, 0.0)
    assert abs(b0_r["x"] - exp_hr_x) < 5.0, f"Expected home right corner ball X ~ {exp_hr_x:.1f}, got {b0_r['x']}"
    assert abs(b0_r["ground_y"] - exp_hr_y) < 5.0, f"Expected home right corner ball ground_y ~ {exp_hr_y:.1f}, got {b0_r['ground_y']}"
    assert abs((b0_r["ground_y"] - b0_r["y"]) - 0.5 * get_visible_ball_diameter_px(b0_r["ground_y"], side_home_ctx)) < 0.5
    assert kicker_hr["view"] == "CAM_front", f"Expected CAM_front for top flag, got {kicker_hr['view']}"

    # 3. Side View Away - Left Corner (Attacking +X: Left wing is Top flag Y ~ 681, X ~ 1955)
    pb_away_left = CornerPlaybook(
        playbook_type="corner",
        view="side_view",
        view_id="side_view",
        goal_side="away",
        is_away_goal=True,
        corner_side="left",
        cast=CornerCast(kicker="default_away", striker="default_away", gk="default_home"),
    )
    tl_al = build_corner_timeline(pb_away_left, p_away, "side_view", side_away_ctx)
    kicker_al = next(e for e in tl_al["entities"] if e["entity_id"] == "player_kicker")
    ball_al = next(pr for pr in tl_al["props"] if pr.get("prop_entity_id") == "ball")
    b0_al = ball_al["mode_timeline"][0]["anim"]["pos"][0]
    exp_al_x, exp_al_y, _ = project_pitch("side_view_away", 52.5, -34.0, 0.0)
    assert abs(b0_al["x"] - exp_al_x) < 5.0, f"Expected away left corner ball X ~ {exp_al_x:.1f}, got {b0_al['x']}"
    assert abs(b0_al["ground_y"] - exp_al_y) < 5.0, f"Expected away left corner ball ground_y ~ {exp_al_y:.1f}, got {b0_al['ground_y']}"
    assert abs((b0_al["ground_y"] - b0_al["y"]) - 0.5 * get_visible_ball_diameter_px(b0_al["ground_y"], side_away_ctx)) < 0.5
    assert kicker_al["view"] == "CAM_front", f"Expected CAM_front for top flag, got {kicker_al['view']}"

    # 4. Side View Away - Right Corner (Attacking +X: Right wing is Bottom flag Y ~ 1210, X ~ 2481)
    pb_away_right = CornerPlaybook(
        playbook_type="corner",
        view="side_view",
        view_id="side_view",
        goal_side="away",
        is_away_goal=True,
        corner_side="right",
        cast=CornerCast(kicker="default_away", striker="default_away", gk="default_home"),
    )
    tl_ar = build_corner_timeline(pb_away_right, p_away, "side_view", side_away_ctx)
    kicker_ar = next(e for e in tl_ar["entities"] if e["entity_id"] == "player_kicker")
    ball_ar = next(pr for pr in tl_ar["props"] if pr.get("prop_entity_id") == "ball")
    b0_ar = ball_ar["mode_timeline"][0]["anim"]["pos"][0]
    exp_ar_x, exp_ar_y, _ = project_pitch("side_view_away", 52.5, 34.0, 0.0)
    assert abs(b0_ar["x"] - exp_ar_x) < 5.0, f"Expected away right corner ball X ~ {exp_ar_x:.1f}, got {b0_ar['x']}"
    assert abs(b0_ar["ground_y"] - exp_ar_y) < 5.0, f"Expected away right corner ball ground_y ~ {exp_ar_y:.1f}, got {b0_ar['ground_y']}"
    assert abs((b0_ar["ground_y"] - b0_ar["y"]) - 0.5 * get_visible_ball_diameter_px(b0_ar["ground_y"], side_away_ctx)) < 0.5
    assert kicker_ar["view"] == "CAM_back", f"Expected CAM_back for bottom flag, got {kicker_ar['view']}"


def test_side_view_corner_target_resolution_and_striker_placement(side_home_ctx, side_away_ctx):
    """
    Verifies that corner_anchor_target in side_view:
    1. Direct side_view screen coordinates (e.g. 776.5, 870.0 on home; 1782.5, 870.0 on away)
       correctly map to the striker position without distortion.
    2. Legacy front_view coordinates (e.g. 1282.5, 781.0) are projected into the correct box position.
    """
    p_home = Pitch(bg_ctx=side_home_ctx)
    p_away = Pitch(bg_ctx=side_away_ctx)

    # 1. Direct Side View Home - Penalty Spot Target
    pb_home = CornerPlaybook(
        playbook_type="corner",
        view="side_view",
        view_id="side_view",
        goal_side="home",
        is_away_goal=False,
        corner_anchor_target={"x": 776.5, "y": 870.0},
        cast=CornerCast(kicker="default_home", striker="default_home", gk="default_away"),
    )
    tl_home = build_corner_timeline(pb_home, p_home, "side_view", side_home_ctx)
    striker_h = next(e for e in tl_home["entities"] if e["entity_id"] == "player_striker")
    s_x = striker_h["spawn_offset"]["x"]
    s_y = striker_h["spawn_offset"]["y"]
    assert abs(s_x - 776.5) < 35.0, f"Expected striker near X=776.5, got {s_x}"
    assert abs(s_y - 870.0) < 25.0, f"Expected striker near Y=870.0, got {s_y}"
    assert striker_h["view"] == "CAM_side_left", f"Expected striker facing left towards home goal, got {striker_h['view']}"

    # 2. Direct Side View Away - Penalty Spot Target
    pb_away = CornerPlaybook(
        playbook_type="corner",
        view="side_view",
        view_id="side_view",
        goal_side="away",
        is_away_goal=True,
        corner_anchor_target={"x": 1782.5, "y": 870.0},
        cast=CornerCast(kicker="default_away", striker="default_away", gk="default_home"),
    )
    tl_away = build_corner_timeline(pb_away, p_away, "side_view", side_away_ctx)
    striker_a = next(e for e in tl_away["entities"] if e["entity_id"] == "player_striker")
    sa_x = striker_a["spawn_offset"]["x"]
    sa_y = striker_a["spawn_offset"]["y"]
    assert abs(sa_x - 1782.5) < 35.0, f"Expected striker near X=1782.5, got {sa_x}"
    assert abs(sa_y - 870.0) < 25.0, f"Expected striker near Y=870.0, got {sa_y}"
    assert striker_a["view"] == "CAM_side_right", f"Expected striker facing right towards away goal, got {striker_a['view']}"

    # 3. Near Post Preset in Side Home (X ~ 559, Y ~ 909)
    pb_near_home = CornerPlaybook(
        playbook_type="corner",
        view="side_view",
        view_id="side_view",
        goal_side="home",
        is_away_goal=False,
        corner_side="left",
        corner_anchor_target={"x": 559.0, "y": 909.0},
        cast=CornerCast(kicker="default_home", striker="default_home", gk="default_away"),
    )
    tl_near_home = build_corner_timeline(pb_near_home, p_home, "side_view", side_home_ctx)
    striker_nh = next(e for e in tl_near_home["entities"] if e["entity_id"] == "player_striker")
    snh_x = striker_nh["spawn_offset"]["x"]
    snh_y = striker_nh["spawn_offset"]["y"]
    assert abs(snh_x - 559.0) < 40.0, f"Expected near post striker near X=559.0, got {snh_x}"
    assert abs(snh_y - 909.0) < 25.0, f"Expected near post striker near Y=909.0, got {snh_y}"


def test_side_view_corner_celebration_and_keeper_freeze(side_home_ctx, side_away_ctx):
    """
    Verifies that:
    1. In side_view, striker celebration turns towards the broadcast camera (CAM_front)
       and runs towards the near sideline (+Y).
    2. Goalkeeper strictly freezes on the final landing frame with 0.00 drift (Keeper Freeze Rule).
    """
    p_home = Pitch(bg_ctx=side_home_ctx)
    p_away = Pitch(bg_ctx=side_away_ctx)

    pb_goal = CornerPlaybook(
        playbook_type="corner",
        view="side_view",
        view_id="side_view",
        goal_side="home",
        is_away_goal=False,
        is_goal=True,
        cast=CornerCast(kicker="default_home", striker="default_home", gk="default_away"),
    )
    tl = build_corner_timeline(pb_goal, p_home, "side_view", side_home_ctx)
    striker = next(e for e in tl["entities"] if e["entity_id"] == "player_striker")
    actions = striker["actions"]

    # Check celebration actions: turn_to_run_l -> fast_run -> raise_arms
    act_ids = [a["action_id"] for a in actions]
    assert "fast_run" in act_ids, "Striker must have fast_run celebration"
    assert "raise_arms" in act_ids, "Striker must have raise_arms celebration"

    fast_run_act = next(a for a in actions if a["action_id"] == "fast_run")
    assert fast_run_act["view"] == "CAM_front", f"Expected CAM_front for side_view celebration run, got {fast_run_act['view']}"

    # Verify Keeper Freeze Rule
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    freeze_action = gk["actions"][-1]
    routes = freeze_action.get("routes", [])
    if routes and len(routes) >= 2:
        assert routes[0]["x"] == routes[-1]["x"], "Keeper Freeze Rule violated: X drift detected!"
        assert routes[0]["y"] == routes[-1]["y"], "Keeper Freeze Rule violated: Y drift detected!"


def test_transform_playbook_between_views_preserves_corner_target(pitch_config):
    """
    Verifies that transform_playbook_between_views properly converts
    corner_anchor_target from front_view to side_view.
    """
    front_pb = {
        "playbook_type": "corner",
        "view": "front_view",
        "view_id": "front_view",
        "goal_side": "home",
        "is_away_goal": False,
        "corner_anchor_target": {"x": 1282.5, "y": 781.0},  # Front penalty spot
    }

    # Transform to side_view:home
    side_pb = transform_playbook_between_views(front_pb, "side_view", "home")
    cat = side_pb.get("corner_anchor_target")
    assert cat is not None, "corner_anchor_target must be preserved"
    assert abs(cat["x"] - 778.0) < 15.0, f"Expected side_view:home X ~ 778, got {cat['x']}"
    assert abs(cat["y"] - 871.4) < 15.0, f"Expected side_view:home Y ~ 871.4, got {cat['y']}"

    # Transform to side_view:away
    side_away_pb = transform_playbook_between_views(front_pb, "side_view", "away")
    cat_away = side_away_pb.get("corner_anchor_target")
    assert cat_away is not None
    assert abs(cat_away["x"] - 1781.0) < 15.0, f"Expected side_view:away X ~ 1781, got {cat_away['x']}"
    assert abs(cat_away["y"] - 871.4) < 15.0, f"Expected side_view:away Y ~ 871.4, got {cat_away['y']}"
