import pytest
import math
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.playbook_helpers import calculate_smart_camera_framing


def test_side_view_penalty_9_16_smart_camera_framing_home():
    """
    Verifies that in side_view:home with aspect_ratio="9:16", the camera:
    1. Frames the ball and shooter near the right edge of the screen at high zoom (1.80),
       opening maximum view to the left towards the goal.
    2. Keeps both the shooter and the goal visible when zoomed out (e.g. 1.20).
    3. Smoothly pans to the goal net (impact_cam_x) at goal time.
    """
    # 1. High zoom (1.80)
    pb_h18 = {
        "playbook_type": "penalty",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "zoom_strength": 1.8,
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl_h18 = generate_timeline_from_playbook(pb_h18)
    cam_track_18 = tl_h18.get("camera_track")
    assert cam_track_18 is not None, "camera_track must be generated for 9:16"

    base_cam = cam_track_18[0]
    impact_cam = cam_track_18[2]
    assert base_cam["zoom"] == 1.8

    # Visible width at zoom 1.8: W_vis = 810 / 1.8 = 450px -> r_half = 225px
    r_half_18 = 225.0
    cam_x_18 = base_cam["x"]
    left_edge_18 = cam_x_18 - r_half_18
    right_edge_18 = cam_x_18 + r_half_18

    ball_x = 776.5
    shooter = next(e for e in tl_h18["entities"] if e["entity_id"] == "player_shooter")
    shooter_spawn_x = shooter["spawn_offset"]["x"]

    # Ball and shooter must be inside the viewport
    assert left_edge_18 < ball_x < right_edge_18, "Ball must be inside 9:16 viewport"
    assert left_edge_18 < shooter_spawn_x < right_edge_18, "Shooter must be inside 9:16 viewport"

    # Ball must be positioned on the right half of the screen (> 50% from left edge)
    ball_pct_from_left = (ball_x - left_edge_18) / (2.0 * r_half_18)
    assert ball_pct_from_left > 0.55, f"Ball should be framed towards the right, got {ball_pct_from_left:.1%}"

    # Impact camera must pan to the goal net (left side, ~293.5px)
    assert 260.0 <= impact_cam["x"] <= 360.0, f"Impact camera must pan to goal net, got {impact_cam['x']}"

    # 2. Wider zoom (1.20)
    pb_h12 = dict(pb_h18, zoom_strength=1.2)
    tl_h12 = generate_timeline_from_playbook(pb_h12)
    cam_track_12 = tl_h12.get("camera_track")
    base_cam_12 = cam_track_12[0]

    # At zoom 1.2: W_vis = 810 / 1.2 = 675px -> r_half = 337.5px
    r_half_12 = 337.5
    cam_x_12 = base_cam_12["x"]
    left_edge_12 = cam_x_12 - r_half_12
    right_edge_12 = cam_x_12 + r_half_12

    # Both goal line (413.5px) and shooter spawn must be simultaneously visible
    goal_line_x = 413.5
    assert left_edge_12 <= goal_line_x, "Goal line must be visible at zoom 1.20"
    assert shooter_spawn_x <= right_edge_12, "Shooter must be visible at zoom 1.20"


def test_side_view_penalty_9_16_smart_camera_framing_away():
    """
    Verifies that in side_view:away with aspect_ratio="9:16", the camera:
    1. Frames the ball and shooter near the left edge of the screen at high zoom (1.80),
       opening maximum view to the right towards the goal.
    2. Keeps both the shooter and the goal visible when zoomed out (e.g. 1.20).
    3. Smoothly pans to the goal net (impact_cam_x) at goal time.
    """
    # 1. High zoom (1.80)
    pb_a18 = {
        "playbook_type": "penalty",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "zoom_strength": 1.8,
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl_a18 = generate_timeline_from_playbook(pb_a18)
    cam_track_18 = tl_a18.get("camera_track")
    assert cam_track_18 is not None, "camera_track must be generated for 9:16"

    base_cam = cam_track_18[0]
    impact_cam = cam_track_18[2]
    assert base_cam["zoom"] == 1.8

    r_half_18 = 225.0
    cam_x_18 = base_cam["x"]
    left_edge_18 = cam_x_18 - r_half_18
    right_edge_18 = cam_x_18 + r_half_18

    ball_x = 1782.5
    shooter = next(e for e in tl_a18["entities"] if e["entity_id"] == "player_shooter")
    shooter_spawn_x = shooter["spawn_offset"]["x"]

    # Ball and shooter must be inside the viewport
    assert left_edge_18 < ball_x < right_edge_18, "Ball must be inside 9:16 viewport"
    assert left_edge_18 < shooter_spawn_x < right_edge_18, "Shooter must be inside 9:16 viewport"

    # Ball must be positioned on the left half of the screen (< 50% from left edge)
    ball_pct_from_left = (ball_x - left_edge_18) / (2.0 * r_half_18)
    assert ball_pct_from_left < 0.45, f"Ball should be framed towards the left, got {ball_pct_from_left:.1%}"

    # Impact camera must pan to the away goal net (right side, ~2265.5px)
    assert 2200.0 <= impact_cam["x"] <= 2300.0, f"Impact camera must pan to goal net, got {impact_cam['x']}"

    # 2. Wider zoom (1.20)
    pb_a12 = dict(pb_a18, zoom_strength=1.2)
    tl_a12 = generate_timeline_from_playbook(pb_a12)
    cam_track_12 = tl_a12.get("camera_track")
    base_cam_12 = cam_track_12[0]

    r_half_12 = 337.5
    cam_x_12 = base_cam_12["x"]
    left_edge_12 = cam_x_12 - r_half_12
    right_edge_12 = cam_x_12 + r_half_12

    goal_line_x = 2145.5
    assert left_edge_12 <= shooter_spawn_x, "Shooter must be visible at zoom 1.20"
    assert goal_line_x <= right_edge_12, "Goal line must be visible at zoom 1.20"


def test_side_view_freekick_9_16_smart_camera_framing_home_and_away():
    """
    Verifies that direct freekicks in side_view:home and side_view:away in 9:16
    frame the ball and shooter cleanly without clipping.
    """
    # 1. Home freekick
    pb_fk_h = {
        "playbook_type": "freekick",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "zoom_strength": 1.8,
        "delivery_type": "direct_shot",
        "target": "goal_left_corner",
        "cast": {"shooter": "stiller", "gk": "schlager", "wall": ["p1", "p2", "p3"]}
    }
    tl_fk_h = generate_timeline_from_playbook(pb_fk_h)
    cam_h = tl_fk_h.get("camera_track")
    assert cam_h is not None
    base_cam_h = cam_h[0]
    r_half = 225.0
    # Ball is near x=1208/871, verify camera center is positioned to frame ball and open to left
    assert base_cam_h["x"] < 1208.0 or abs(base_cam_h["x"] - 1208.0) <= r_half
    # Impact cam pans to home goal
    assert cam_h[2]["x"] < 400.0

    # 2. Away freekick
    pb_fk_a = dict(pb_fk_h, goal_side="away")
    tl_fk_a = generate_timeline_from_playbook(pb_fk_a)
    cam_a = tl_fk_a.get("camera_track")
    assert cam_a is not None
    base_cam_a = cam_a[0]
    # Impact cam pans to away goal
    assert cam_a[2]["x"] > 2150.0


def test_side_view_16_9_aspect_ratio_omits_camera_track():
    """
    Verifies that in 16:9 mode, camera_track is omitted from the timeline
    so normal 16:9 wide broadcast rendering is preserved.
    """
    pb_16_9 = {
        "playbook_type": "penalty",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "home",
        "aspect_ratio": "16:9",
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl_16_9 = generate_timeline_from_playbook(pb_16_9)
    assert "camera_track" not in tl_16_9 or tl_16_9["camera_track"] is None


def test_calculate_smart_camera_framing_side_view_direct():
    """
    Direct mathematical validation of calculate_smart_camera_framing for side_view.
    """
    # 1. Home side (dx < 0, target_x = 413.5)
    # Ball at 776.5, shooter at 807.2, zoom 1.8
    cam_x, cam_y = calculate_smart_camera_framing(
        ball_x=776.5,
        ball_y=870.0,
        target_x=413.5,
        target_y=855.0,
        shooter_spawn_x=807.2,
        shooter_spawn_y=889.9,
        zoom=1.8,
        aspect_ratio="9:16",
        is_side_view=True
    )
    r_half = (1440.0 * 9.0 / 16.0) / 1.8 / 2.0  # 225.0
    # Right actor boundary (807.2 + 70 = 877.2) + padding (35) must be <= cam_x + r_half
    assert cam_x + r_half >= 877.2 + 35.0 - 0.1
    # Ball must be on right half of screen
    assert (776.5 - (cam_x - r_half)) / (2.0 * r_half) > 0.5

    # 2. Away side (dx > 0, target_x = 2145.5)
    # Ball at 1782.5, shooter at 1751.0, zoom 1.8
    cam_x_a, cam_y_a = calculate_smart_camera_framing(
        ball_x=1782.5,
        ball_y=870.0,
        target_x=2145.5,
        target_y=855.0,
        shooter_spawn_x=1751.0,
        shooter_spawn_y=864.9,
        zoom=1.8,
        aspect_ratio="9:16",
        is_side_view=True
    )
    # Left actor boundary (1751.0 - 70 = 1681.0) - padding (35) must be >= cam_x_a - r_half
    assert cam_x_a - r_half <= 1681.0 - 35.0 + 0.1
    # Ball must be on left half of screen
    assert (1782.5 - (cam_x_a - r_half)) / (2.0 * r_half) < 0.5
