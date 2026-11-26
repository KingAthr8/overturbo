# tests/test_dfl_vector_director_and_framing.py
"""
Test Suite for DFL 'Next Level' Technology Transfer:
1. Universal Azimuth Resolver (4 quadrants, angle wrap-around, stillstand guard)
2. AI Camera Director (spatial camera selection, goal replays, API ingest)
3. Lead-Passing mathematics & 3D-Z screen/shadow decoupling
4. Smart Barycenter Bounding-Box Framing for 9:16 and 16:9 with Canvas Clamping
"""

import math
from pathlib import Path
import pytest

from engine.pipeline.core.vector_math import (
    resolve_actor_view_from_vectors,
    compute_lead_pass_target,
    project_3d_ball_to_canvas,
    compute_smart_camera_framing,
    smooth_camera_trajectory,
)
from engine.pipeline.core.event_ingest import (
    select_optimal_camera_view,
    convert_match_event_to_playbook,
    MatchEventPayload,
)
from api.main import ingest_match_event


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── 1. AZIMUTH RESOLVER TESTS ─────────────────────────────────────────────────

def test_azimuth_quadrant_mapping_side_view():
    """Checks 4-quadrant mapping in side_view screen coordinates."""
    origin = (1000.0, 700.0)

    # Move right -> CAM_side_right
    assert resolve_actor_view_from_vectors(origin, (1200.0, 700.0), camera_view="side_view") == "CAM_side_right"
    # Move left -> CAM_side_left
    assert resolve_actor_view_from_vectors(origin, (800.0, 700.0), camera_view="side_view") == "CAM_side_left"
    # Move away (screen UP, -Y) -> CAM_back
    assert resolve_actor_view_from_vectors(origin, (1000.0, 500.0), camera_view="side_view") == "CAM_back"
    # Move towards (screen DOWN, +Y) -> CAM_front
    assert resolve_actor_view_from_vectors(origin, (1000.0, 900.0), camera_view="side_view") == "CAM_front"


def test_azimuth_quadrant_mapping_front_view():
    """Checks 4-quadrant mapping in front_view screen coordinates."""
    origin = (960.0, 700.0)

    # Towards goal / away from camera (-Y) -> CAM_back
    assert resolve_actor_view_from_vectors(origin, (960.0, 500.0), camera_view="front_view") == "CAM_back"
    # Away from goal / towards camera (+Y) -> CAM_front
    assert resolve_actor_view_from_vectors(origin, (960.0, 900.0), camera_view="front_view") == "CAM_front"
    # Right lateral cross -> CAM_side_right
    assert resolve_actor_view_from_vectors(origin, (1160.0, 700.0), camera_view="front_view") == "CAM_side_right"
    # Left lateral cross -> CAM_side_left
    assert resolve_actor_view_from_vectors(origin, (760.0, 700.0), camera_view="front_view") == "CAM_side_left"


def test_azimuth_wrap_around_and_stillstand_guard():
    """Verifies stillstand guard (v=0), look_at_pos fallback, and angle wrap-around."""
    pos = (500.0, 500.0)

    # 1. Stillstand without look_at_pos -> returns fallback_view
    assert resolve_actor_view_from_vectors(pos, pos, fallback_view="CAM_front") == "CAM_front"
    assert resolve_actor_view_from_vectors(pos, (500.0001, 500.0001), fallback_view="CAM_back") == "CAM_back"

    # 2. Stillstand with look_at_pos: faces the target!
    # Looking down (+Y, towards camera) -> CAM_front
    assert resolve_actor_view_from_vectors(pos, pos, look_at_pos=(500.0, 700.0)) == "CAM_front"
    # Looking up (-Y, away from camera) -> CAM_back
    assert resolve_actor_view_from_vectors(pos, pos, look_at_pos=(500.0, 300.0)) == "CAM_back"
    # Looking right -> CAM_side_right
    assert resolve_actor_view_from_vectors(pos, pos, look_at_pos=(700.0, 500.0)) == "CAM_side_right"
    # Looking left -> CAM_side_left
    assert resolve_actor_view_from_vectors(pos, pos, look_at_pos=(300.0, 500.0)) == "CAM_side_left"


# ── 2. AI CAMERA DIRECTOR TESTS ───────────────────────────────────────────────

def test_ai_camera_director_spatial_selection():
    """
    Verifies that select_optimal_camera_view selects front_view for close central attacks
    (< 20m, < 35°) and side_view for wings (> 15m) or distance shots (> 25m).
    """
    # 1. Close central finish: ~12m out, Y=0 (central) -> front_view
    # In normalized_100: x=88.5 is ~12m from goal at 100.0, y=50 is center
    view_close = select_optimal_camera_view(start_x=88.5, start_y=50.0, coord_system="normalized_100", event_type="open_play")
    assert view_close == "front_view"

    # 2. Distance shot: ~35m out -> side_view
    # In normalized_100: x=65.0 is ~36m from goal
    view_dist = select_optimal_camera_view(start_x=65.0, start_y=50.0, coord_system="normalized_100", event_type="open_play")
    assert view_dist == "side_view"

    # 3. Wing attack: Y=10.0 (near left touchline) -> side_view
    view_wing = select_optimal_camera_view(start_x=88.0, start_y=10.0, coord_system="normalized_100", event_type="open_play")
    assert view_wing == "side_view"

    # 4. Penalty always front_view
    assert select_optimal_camera_view(start_x=88.5, start_y=50.0, coord_system="normalized_100", event_type="penalty") == "front_view"

    # 5. Corner always side_view
    assert select_optimal_camera_view(start_x=100.0, start_y=0.0, coord_system="normalized_100", event_type="corner") == "side_view"


@pytest.mark.anyio
async def test_api_match_event_ingest_with_ai_director():
    """Verifies that POST /api/v1/ingest/match_event incorporates AI Director view and goal replay."""
    # Close central goal event with view="auto"
    payload = MatchEventPayload(
        event_type="open_play",
        shot_modifier="chip",
        coord_system="normalized_100",
        start_x=89.0,
        start_y=50.0,
        outcome="goal",
        shooter_id="kane",
        goalkeeper_id="bredlow",
        commentary_enabled=True,
    )
    res = await ingest_match_event(payload, generate_timeline=False)
    assert res["status"] == "ok"
    assert res["director_view"] == "front_view"
    assert res["playbook"]["view"] == "front_view"
    assert "commentary_script" in res["playbook"]

    # Wing goal event: side_view chosen, replay_suggestion set to side_to_front_replay
    wing_payload = MatchEventPayload(
        event_type="open_play",
        coord_system="normalized_100",
        start_x=85.0,
        start_y=12.0,
        outcome="goal",
        shooter_id="musiala",
        goalkeeper_id="bredlow",
        commentary_enabled=False,
    )
    res_wing = await ingest_match_event(wing_payload, generate_timeline=False)
    assert res_wing["status"] == "ok"
    assert res_wing["director_view"] == "side_view"
    assert res_wing["replay_suggestion"] == "side_to_front_replay"


# ── 3. LEAD PASSING & 3D-Z TESTS ─────────────────────────────────────────────

def test_lead_passing_analytical_solution():
    """Verifies exact interception calculation for moving receiver."""
    rec_start = (1000.0, 600.0)
    rec_vel = (200.0, 0.0)  # receiver running right at 200 px/s
    ball_start = (800.0, 700.0)
    ball_speed = 400.0  # px/s

    tx, ty, t_flight = compute_lead_pass_target(
        receiver_start=rec_start,
        receiver_vel_vec=rec_vel,
        ball_start=ball_start,
        pass_speed_px_s=ball_speed,
    )

    # Receiver position at t_flight
    expected_rx = rec_start[0] + rec_vel[0] * t_flight
    expected_ry = rec_start[1] + rec_vel[1] * t_flight

    assert abs(tx - expected_rx) < 0.05
    assert abs(ty - expected_ry) < 0.05

    # Distance ball travels matches ball_speed * t_flight
    ball_dist = math.hypot(tx - ball_start[0], ty - ball_start[1])
    assert abs(ball_dist - ball_speed * t_flight) < 0.15


def test_3d_z_projection_and_shadow_decoupling():
    """Verifies that visual ball height Y_screen is offset by Z, while ground shadow Y_shadow stays on pitch."""
    proj = project_3d_ball_to_canvas(x_pitch=1250.0, y_pitch=750.0, z_height=2.5, scale_z=1.0)
    assert proj["x_screen"] == 1250.0
    assert proj["y_screen"] == 747.5  # 750 - 2.5
    assert proj["x_shadow"] == 1250.0
    assert proj["y_shadow"] == 750.0  # exactly on the pitch plane!
    assert proj["z_height"] == 2.5


# ── 4. SMART CAMERA FRAMING & CANVAS CLAMPING TESTS ──────────────────────────

def test_smart_camera_framing_barycenter_and_aspect_ratios():
    """Verifies multi-point barycenter calculation for 9:16 and 16:9."""
    ball = (1000.0, 600.0)
    shooter = (900.0, 650.0)
    gk = (1200.0, 550.0)
    weights = {"ball": 0.50, "shooter": 0.35, "gk": 0.15}

    framing_9_16 = compute_smart_camera_framing(
        ball_pos=ball,
        shooter_pos=shooter,
        gk_pos=gk,
        weights=weights,
        aspect_ratio="9:16",
        canvas_size=(1920.0, 1080.0),
    )

    assert framing_9_16["frame_height"] > framing_9_16["frame_width"]
    assert abs((framing_9_16["frame_width"] / framing_9_16["frame_height"]) - (9.0 / 16.0)) < 0.02
    assert framing_9_16["zoom_factor"] > 1.0

    framing_16_9 = compute_smart_camera_framing(
        ball_pos=ball,
        shooter_pos=shooter,
        gk_pos=gk,
        weights=weights,
        aspect_ratio="16:9",
        canvas_size=(1920.0, 1080.0),
    )
    assert framing_16_9["frame_width"] > framing_16_9["frame_height"]
    assert abs((framing_16_9["frame_width"] / framing_16_9["frame_height"]) - (16.0 / 9.0)) < 0.02


def test_smart_camera_framing_canvas_edge_clamping():
    """
    Verifies that the camera frame window is strictly clamped within
    [0, canvas_width] x [0, canvas_height], avoiding any black border artifacts.
    """
    canvas_w = 1920.0
    canvas_h = 1080.0

    # Scene right near the right touchline / goal (X=1900)
    near_right = compute_smart_camera_framing(
        ball_pos=(1900.0, 500.0),
        shooter_pos=(1880.0, 520.0),
        gk_pos=(1910.0, 490.0),
        aspect_ratio="9:16",
        canvas_size=(canvas_w, canvas_h),
    )
    assert near_right["clamped"] is True
    assert near_right["window"]["right"] <= canvas_w
    assert near_right["window"]["left"] >= 0.0

    # Scene near the bottom sideline (Y=1060)
    near_bottom = compute_smart_camera_framing(
        ball_pos=(960.0, 1060.0),
        shooter_pos=(950.0, 1050.0),
        gk_pos=(970.0, 1070.0),
        aspect_ratio="16:9",
        canvas_size=(canvas_w, canvas_h),
    )
    assert near_bottom["clamped"] is True
    assert near_bottom["window"]["bottom"] <= canvas_h
    assert near_bottom["window"]["top"] >= 0.0

    # Scene near top-left corner (0, 0)
    near_top_left = compute_smart_camera_framing(
        ball_pos=(20.0, 20.0),
        shooter_pos=(30.0, 25.0),
        gk_pos=(15.0, 15.0),
        aspect_ratio="9:16",
        canvas_size=(canvas_w, canvas_h),
    )
    assert near_top_left["clamped"] is True
    assert near_top_left["window"]["left"] >= 0.0
    assert near_top_left["window"]["top"] >= 0.0


def test_smooth_camera_trajectory_continuous_smoothing():
    """
    Verifies that smooth_camera_trajectory eliminates sharp velocity kinks
    while preserving start and end keyframe locks.
    """
    raw_kfs = [
        {"t": 0.0, "x": 1000.0, "y": 800.0},
        {"t": 0.4, "x": 1000.0, "y": 800.0},
        {"t": 0.8, "x": 1200.0, "y": 600.0},
        {"t": 1.2, "x": 1200.0, "y": 600.0},
        {"t": 2.0, "x": 1300.0, "y": 500.0},
    ]

    smoothed = smooth_camera_trajectory(raw_kfs, sigma=1.0, radius=2)
    assert len(smoothed) == len(raw_kfs)
    # Start and end anchors preserved exactly
    assert smoothed[0]["x"] == 1000.0 and smoothed[0]["y"] == 800.0
    assert smoothed[-1]["x"] == 1300.0 and smoothed[-1]["y"] == 500.0

    # Intermediate keyframes must be softly blended
    assert smoothed[1]["x"] > 1000.0 or smoothed[1]["y"] < 800.0
    assert smoothed[2]["x"] <= 1200.0

