import pytest
from pathlib import Path
from config.path_resolver import load_paths_config
from engine.pipeline.core.pitch import (
    get_pitch_for_view,
    transform_point_between_views,
    transform_cam_between_views,
    transform_playbook_between_views,
)
from engine.pipeline.playbook_helpers import (
    transform_point_between_views as helper_transform_point,
    transform_cam_between_views as helper_transform_cam,
    transform_playbook_between_views as helper_transform_playbook,
)


@pytest.fixture
def paths_cfg(project_root):
    return load_paths_config(project_root / "config" / "paths_config.json")


def test_chirality_invariance_left_wing_and_penalty_spot(paths_cfg):
    """
    Chirality Invariance Test:
    - Left Wing point from attacker's viewpoint looking at the goal:
      - In side_view:away (attacking +X, goal at x=52.5): left wing is smaller Y (y < 871.0).
      - In front_view:home (attacking -X, goal at top/back): left wing is X < 1280.0.
      - In side_view:home (attacking -X, goal at x=-52.5): left wing is larger Y (y > 871.0).
    - Penalty Spot (11m spot):
      - Stays ~11m from the respective active goal line and centered (lateral offset ~0m).
    """
    # 1. Left Wing point in side_view:away
    # In away side_view, center line Y is 871.0. A point at y=720.0 is on the attacker's left wing.
    pt_away_left_wing = (1600.0, 720.0)

    # Transform to front_view:home
    pt_front = transform_point_between_views(
        pt_away_left_wing[0], pt_away_left_wing[1],
        from_view="side_view", from_goal_side="away",
        to_view="front_view", to_goal_side="home",
        paths_cfg=paths_cfg,
    )
    # In front_view, attacker looks towards goal at top. Left wing must have X < 1280.0
    assert pt_front[0] < 1280.0, f"Expected X < 1280.0 for left wing in front_view, got {pt_front[0]}"

    # Transform from front_view to side_view:home
    pt_home = transform_point_between_views(
        pt_front[0], pt_front[1],
        from_view="front_view", from_goal_side="home",
        to_view="side_view", to_goal_side="home",
        paths_cfg=paths_cfg,
    )
    # In side_view:home, attacker looks towards left (-X). Left wing is near side / larger Y (y > 871.0)
    assert pt_home[1] > 871.0, f"Expected Y > 871.0 for left wing in side_view:home, got {pt_home[1]}"

    # 2. Penalty spot transformation
    # Away penalty spot in screen pixels
    away_pen_spot = (1782.5, 870.0)
    front_pen_spot = transform_point_between_views(
        away_pen_spot[0], away_pen_spot[1],
        from_view="side_view", from_goal_side="away",
        to_view="front_view", to_goal_side="home",
        paths_cfg=paths_cfg,
    )
    # Front penalty spot is around (1274.9 - 1280.0, 780.7)
    assert abs(front_pen_spot[0] - 1280.0) < 10.0, f"Expected penalty spot centered around X=1280, got {front_pen_spot[0]}"
    assert 760.0 < front_pen_spot[1] < 800.0, f"Expected penalty spot Y around 780, got {front_pen_spot[1]}"

    # Check logical distance to goal line for both
    pitch_away = get_pitch_for_view("side_view", "away", paths_cfg)
    lx_away, ly_away = pitch_away.screen_to_logical(away_pen_spot[0], away_pen_spot[1])
    # Away goal line is at lx = +52.5
    dist_away = abs(52.5 - lx_away)
    assert abs(dist_away - 11.0) < 0.2
    assert abs(ly_away) < 0.2

    pitch_front = get_pitch_for_view("front_view", "home", paths_cfg)
    lx_front, ly_front = pitch_front.screen_to_logical(front_pen_spot[0], front_pen_spot[1])
    # Home goal line is at lx = -52.5
    dist_front = abs(-52.5 - lx_front)
    assert abs(dist_front - 11.0) < 0.2
    assert abs(ly_front) < 0.2


def test_roundtrip_precision_side_front_side(paths_cfg):
    """
    Verifies that converting coordinates Side -> Front -> Side (and vice versa)
    deviates by less than 0.5px.
    """
    test_points_away = [
        (1782.5, 870.0),  # Penalty spot
        (1600.0, 720.0),  # Left wing
        (1600.0, 1020.0), # Right wing
        (1460.0, 870.0),  # Center edge of box
        (1900.0, 800.0),  # Six yard box
    ]

    for orig_x, orig_y in test_points_away:
        # Side Away -> Front Home -> Side Away
        fx, fy = transform_point_between_views(
            orig_x, orig_y,
            from_view="side_view", from_goal_side="away",
            to_view="front_view", to_goal_side="home",
            paths_cfg=paths_cfg,
        )
        rt_x, rt_y = transform_point_between_views(
            fx, fy,
            from_view="front_view", from_goal_side="home",
            to_view="side_view", to_goal_side="away",
            paths_cfg=paths_cfg,
        )
        assert abs(orig_x - rt_x) < 0.5, f"X roundtrip mismatch: orig={orig_x}, roundtrip={rt_x}"
        assert abs(orig_y - rt_y) < 0.5, f"Y roundtrip mismatch: orig={orig_y}, roundtrip={rt_y}"

    test_points_home = [
        (776.5, 870.0),   # Home penalty spot
        (950.0, 1020.0),  # Home left wing (near side, y > 871)
        (950.0, 720.0),   # Home right wing (far side, y < 871)
        (1100.0, 870.0),  # Center edge of box
    ]

    for orig_x, orig_y in test_points_home:
        # Side Home -> Front Home -> Side Home
        fx, fy = transform_point_between_views(
            orig_x, orig_y,
            from_view="side_view", from_goal_side="home",
            to_view="front_view", to_goal_side="home",
            paths_cfg=paths_cfg,
        )
        rt_x, rt_y = transform_point_between_views(
            fx, fy,
            from_view="front_view", from_goal_side="home",
            to_view="side_view", to_goal_side="home",
            paths_cfg=paths_cfg,
        )
        assert abs(orig_x - rt_x) < 0.5, f"Home X roundtrip mismatch: orig={orig_x}, roundtrip={rt_x}"
        assert abs(orig_y - rt_y) < 0.5, f"Home Y roundtrip mismatch: orig={orig_y}, roundtrip={rt_y}"


def test_camera_view_transformation_parity():
    """
    Verifies that camera views transform properly preserving attacker-relative direction:
    - TOWARDS_GOAL: side_view:away (CAM_side_right) -> front_view:home (CAM_back) -> side_view:home (CAM_side_left)
    - AWAY_FROM_GOAL: side_view:away (CAM_side_left) -> front_view:home (CAM_front) -> side_view:home (CAM_side_right)
    - TO_RIGHT_WING: side_view:away (CAM_front) -> front_view:home (CAM_side_right) -> side_view:home (CAM_back)
    - TO_LEFT_WING: side_view:away (CAM_back) -> front_view:home (CAM_side_left) -> side_view:home (CAM_front)
    """
    # Towards Goal
    assert transform_cam_between_views("CAM_side_right", "side_view", "away", "front_view", "home") == "CAM_back"
    assert transform_cam_between_views("CAM_back", "front_view", "home", "side_view", "home") == "CAM_side_left"
    assert transform_cam_between_views("CAM_side_left", "side_view", "home", "side_view", "away") == "CAM_side_right"

    # Away From Goal
    assert transform_cam_between_views("CAM_side_left", "side_view", "away", "front_view", "home") == "CAM_front"
    assert transform_cam_between_views("CAM_front", "front_view", "home", "side_view", "home") == "CAM_side_right"

    # Right Wing
    assert transform_cam_between_views("CAM_front", "side_view", "away", "front_view", "home") == "CAM_side_right"
    assert transform_cam_between_views("CAM_side_right", "front_view", "home", "side_view", "home") == "CAM_back"

    # Left Wing
    assert transform_cam_between_views("CAM_back", "side_view", "away", "front_view", "home") == "CAM_side_left"
    assert transform_cam_between_views("CAM_side_left", "front_view", "home", "side_view", "home") == "CAM_front"


def test_full_playbook_transformation(paths_cfg):
    """
    Tests transforming a complete open play playbook from side_view:away to front_view:home:
    - Verifies chirality (left wing stays left wing).
    - Verifies spawn positions and targets are accurately reprojected.
    - Verifies attacker's initial_view and action views are rotated by 90°.
    - Verifies turn_to_run_r continues to turn the player inward towards center.
    """
    away_pb = {
        "playbook_type": "open_play",
        "out_name": "test_playbook_conversion",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "player_tracks": {
            "winger": {
                "player_id": "fullkrug",
                "team": "home",
                "spawn_pos": {"x": 1500.0, "y": 720.0},  # Left wing
                "initial_view": "CAM_side_right",         # Facing towards away goal
                "actions": [
                    {
                        "action_id": "fast_run",
                        "view": "CAM_side_right",
                        "target_pos": {"x": 1700.0, "y": 720.0},
                    },
                    {
                        "action_id": "turn_to_run_r",     # Inward turn towards center
                        "view": "CAM_front",              # Facing center / right wing
                        "target_pos": {"x": 1750.0, "y": 780.0},
                    },
                    {
                        "action_id": "pass",
                        "view": "CAM_front",
                        "pass_target": {"x": 1782.5, "y": 870.0},  # Penalty spot
                    }
                ]
            }
        }
    }

    converted = transform_playbook_between_views(
        away_pb,
        to_view="front_view",
        to_goal_side="home",
        paths_cfg=paths_cfg,
    )

    assert converted["view"] == "front_view"
    assert converted["view_id"] == "front_view"
    assert converted["goal_side"] == "home"
    assert converted["is_away_goal"] is False

    winger = converted["player_tracks"]["winger"]
    # Left wing in front_view must have X < 1280.0
    assert winger["spawn_pos"]["x"] < 1280.0
    # Initial view facing towards goal in front_view is CAM_back
    assert winger["initial_view"] == "CAM_back"

    act1 = winger["actions"][0]
    assert act1["view"] == "CAM_back"
    assert act1["target_pos"]["x"] < 1280.0
    # In front_view, moving towards goal means smaller Y (moving towards top of screen)
    assert act1["target_pos"]["y"] < winger["spawn_pos"]["y"]

    act2 = winger["actions"][1]
    # Facing center / right wing in front_view is CAM_side_right
    assert act2["view"] == "CAM_side_right"
    # Action ID remains turn_to_run_r (chirality invariant inward turn)
    assert act2["action_id"] == "turn_to_run_r"

    act3 = winger["actions"][2]
    # Pass target should be at the penalty spot (~1274.9 - 1280.0, 780.7)
    assert abs(act3["pass_target"]["x"] - 1280.0) < 10.0
    assert 760.0 < act3["pass_target"]["y"] < 800.0


@pytest.mark.anyio
async def test_api_view_transform_endpoints():
    """
    Verifies the FastAPI route functions:
    - api_transform_point
    - api_transform_playbook
    """
    from api.main import api_transform_point, api_transform_playbook

    # 1. Transform point
    res_pt = await api_transform_point(
        x=1782.5,
        y=870.0,
        from_view="side_view",
        from_goal_side="away",
        to_view="front_view",
        to_goal_side="home",
    )
    assert abs(res_pt["x"] - 1280.0) < 10.0
    assert 760.0 < res_pt["y"] < 800.0

    # 2. Transform playbook
    test_pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "player_tracks": {
            "p1": {
                "player_id": "fullkrug",
                "spawn_pos": {"x": 1782.5, "y": 870.0},
                "initial_view": "CAM_side_right",
                "actions": []
            }
        }
    }
    converted_pb = await api_transform_playbook(
        payload={
            "playbook": test_pb,
            "to_view": "front_view",
            "to_goal_side": "home",
        }
    )
    assert converted_pb["view"] == "front_view"
    p1 = converted_pb["player_tracks"]["p1"]
    assert p1["initial_view"] == "CAM_back"
    assert abs(p1["spawn_pos"]["x"] - 1280.0) < 10.0


def test_cross_conversion_side_away_to_front_away(paths_cfg):
    """
    Verifies cross-conversion between side_view:away and front_view:away:
    1. Penalty spot (1782.5, 870.0 in side_view:away) must convert to front_view:away at ~(1274.9, 780.2).
    2. Roundtrip from front_view:away back to side_view:away must be accurate (< 0.5px).
    3. Left wing point (1600.0, 720.0 in side_view:away) must convert to X < 1280.0 in front_view:away.
    4. Camera angle CAM_side_right (facing goal in side_view:away) must convert to CAM_back in front_view:away.
    5. Also verifies strings with colon format e.g. 'side_view:away' and 'front_view:away'.
    """
    # 1. Penalty spot in side_view:away
    pt_side_away = (1782.5, 870.0)
    pt_front_away = transform_point_between_views(
        pt_side_away[0], pt_side_away[1],
        from_view="side_view", from_goal_side="away",
        to_view="front_view", to_goal_side="away",
        paths_cfg=paths_cfg,
    )
    assert abs(pt_front_away[0] - 1274.9) < 2.0, f"Expected penalty spot X ~1274.9 in front_view:away, got {pt_front_away[0]}"
    assert abs(pt_front_away[1] - 780.2) < 2.0, f"Expected penalty spot Y ~780.2 in front_view:away, got {pt_front_away[1]}"

    # Roundtrip check
    pt_roundtrip = transform_point_between_views(
        pt_front_away[0], pt_front_away[1],
        from_view="front_view", from_goal_side="away",
        to_view="side_view", to_goal_side="away",
        paths_cfg=paths_cfg,
    )
    assert abs(pt_roundtrip[0] - pt_side_away[0]) < 0.5, f"X roundtrip mismatch: {pt_roundtrip[0]} vs {pt_side_away[0]}"
    assert abs(pt_roundtrip[1] - pt_side_away[1]) < 0.5, f"Y roundtrip mismatch: {pt_roundtrip[1]} vs {pt_side_away[1]}"

    # 2. Left wing chirality in front_view:away
    pt_away_left_wing = (1600.0, 720.0)
    pt_front_lw = transform_point_between_views(
        pt_away_left_wing[0], pt_away_left_wing[1],
        from_view="side_view", from_goal_side="away",
        to_view="front_view", to_goal_side="away",
        paths_cfg=paths_cfg,
    )
    assert pt_front_lw[0] < 1280.0, f"Expected X < 1280 for left wing in front_view:away, got {pt_front_lw[0]}"

    # 3. Camera angle mapping: CAM_side_right (towards goal in side_view:away) -> CAM_back in front_view:away
    cam_front = transform_cam_between_views("CAM_side_right", "side_view", "away", "front_view", "away")
    assert cam_front == "CAM_back", f"Expected CAM_back, got {cam_front}"

    # 4. View string with colon format ('side_view:away' -> 'front_view:away')
    pt_colon = transform_point_between_views(
        pt_side_away[0], pt_side_away[1],
        from_view="side_view:away", from_goal_side="",
        to_view="front_view:away", to_goal_side="",
        paths_cfg=paths_cfg,
    )
    assert abs(pt_colon[0] - pt_front_away[0]) < 0.1
    assert abs(pt_colon[1] - pt_front_away[1]) < 0.1

    cam_colon = transform_cam_between_views("CAM_side_right", "side_view:away", "", "front_view:away", "")
    assert cam_colon == "CAM_back", f"Expected CAM_back with colon format, got {cam_colon}"

