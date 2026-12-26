"""
Offline unit tests for the read-only 3D Camera SSOT module (`engine/pipeline/core/camera_3d.py`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from engine.pipeline.core.camera_3d import (
    goal_norm_to_y_m,
    goal_y_m_to_norm,
    pixel_height_at,
    project_goal,
    project_pitch,
    unproject_to_plane,
)
from engine.pipeline.core.pitch import get_camera_px_per_meter_at_screen_y

ROOT = Path(__file__).resolve().parents[1]

ALL_VIEWS = (
    "front_view",
    "goal_review",
    "side_view_full",
    "side_view_home",
    "side_view_away",
)

TEST_PTS_HOME = (
    (-52.5, 0.0),
    (-52.5, 3.66),
    (-52.5, -3.66),
    (-47.0, 0.0),
    (-47.0, 9.16),
    (-47.0, -9.16),
    (-41.5, 0.0),
    (-36.0, 0.0),
    (-36.0, 10.0),
    (-36.0, -10.0),
)


@pytest.mark.parametrize("view_id", ALL_VIEWS)
@pytest.mark.parametrize("res", [None, (1920, 1080)])
def test_project_unproject_round_trip_subpixel(view_id: str, res):
    pts = [(-x, y) for x, y in TEST_PTS_HOME] if view_id == "side_view_away" else TEST_PTS_HOME
    for x_m, y_m in pts:
        u, v, depth = project_pitch(view_id, x_m, y_m, 0.0, res=res)
        assert depth > 0.0
        rx, ry = unproject_to_plane(view_id, u, v, 0.0, res=res)
        u2, v2, _ = project_pitch(view_id, rx, ry, 0.0, res=res)
        assert math.hypot(u2 - u, v2 - v) < 0.01
        assert math.hypot(rx - x_m, ry - y_m) < 1e-6


def test_res_scaling_1920x1080_exact_ratio():
    for view_id in ALL_VIEWS:
        x_m = 41.5 if view_id == "side_view_away" else -41.5
        u_full, v_full, d_full = project_pitch(view_id, x_m, 2.0, 1.0)
        u_hd, v_hd, d_hd = project_pitch(view_id, x_m, 2.0, 1.0, res=(1920, 1080))
        assert abs(u_hd - u_full * (1920.0 / 2560.0)) < 1e-9
        assert abs(v_hd - v_full * (1080.0 / 1440.0)) < 1e-9
        assert abs(d_hd - d_full) < 1e-9


def test_axis_signs_all_views():
    for view_id in ("front_view", "goal_review"):
        u0, v0, _ = project_pitch(view_id, -41.5, 0.0, 0.0)
        _, v_fwd, _ = project_pitch(view_id, -36.5, 0.0, 0.0)
        u_left, _, _ = project_pitch(view_id, -41.5, 5.0, 0.0)
        _, v_up, _ = project_pitch(view_id, -41.5, 0.0, 2.0)
        assert v_fwd > v0, f"{view_id}: +x_m must move down on screen"
        assert u_left < u0, f"{view_id}: +y_m must move left on screen"
        assert v_up < v0, f"{view_id}: +z_m must move up on screen"

    for view_id in ("side_view_full", "side_view_home", "side_view_away"):
        bx = 41.5 if view_id == "side_view_away" else -41.5
        u0, v0, _ = project_pitch(view_id, bx, 0.0, 0.0)
        u_right, _, _ = project_pitch(view_id, bx + 5.0, 0.0, 0.0)
        _, v_near, _ = project_pitch(view_id, bx, 5.0, 0.0)
        _, v_up, _ = project_pitch(view_id, bx, 0.0, 2.0)
        assert u_right > u0, f"{view_id}: +x_m must move right on screen"
        assert v_near > v0, f"{view_id}: +y_m must move down (near touchline)"
        assert v_up < v0, f"{view_id}: +z_m must move up on screen"


@pytest.mark.parametrize("res", [(2560, 1440), (1920, 1080)])
def test_side_view_home_away_exact_horizontal_symmetry(res):
    W, _ = res
    for x_m, y_m, z_m in [(-52.5, 0.0, 0.0), (-41.5, 3.66, 0.0), (-36.0, -9.16, 1.85)]:
        uh, vh, dh = project_pitch("side_view_home", x_m, y_m, z_m, res=res)
        ua, va, da = project_pitch("side_view_away", -x_m, y_m, z_m, res=res)
        assert abs((uh + ua) - W) < 1e-9
        assert abs(vh - va) < 1e-9
        assert abs(dh - da) < 1e-9

    for gy in (-1.0, 0.0, 1.0):
        for gz in (0.0, 1.0):
            uh, vh, _ = project_goal("side_view_home", "home", gy, gz, fwd_m=1.2, res=res)
            ua, va, _ = project_goal("side_view_away", "away", gy, gz, fwd_m=1.2, res=res)
            assert abs((uh + ua) - W) < 1e-9
            assert abs(vh - va) < 1e-9


def test_goal_norm_helpers_round_trip():
    assert abs(goal_y_m_to_norm(3.66) - 1.0) < 1e-12
    assert abs(goal_y_m_to_norm(-3.66) + 1.0) < 1e-12
    assert abs(goal_norm_to_y_m(goal_y_m_to_norm(1.65)) - 1.65) < 1e-12


def test_project_goal_matches_anchors_within_measured_pipe_and_click_tolerance():
    # Outer mesh pipe radius causes ~3-8 px offset vs hand-clicked post centerlines in front/goal_review;
    # side_view/anchors.json has a known ~10-15 px vertical click offset & 17 px near/far height difference.
    cases = [
        (
            "front_view",
            "assets/backgrounds/front_view/anchors.json",
            "home",
            [("left_post_goalline", 1, 0), ("right_post_goalline", -1, 0), ("left_crossbar", 1, 1), ("right_crossbar", -1, 1)],
            4.5,
        ),
        (
            "goal_review",
            "assets/backgrounds/goal_review/anchors.json",
            "home",
            [("left_post_goalline", 1, 0), ("right_post_goalline", -1, 0), ("left_crossbar", 1, 1), ("right_crossbar", -1, 1)],
            8.5,
        ),
        (
            "side_view_home",
            "assets/backgrounds/side_view/anchors.json",
            "home",
            [("home_left_post_goalline", 1, 0), ("home_right_post_goalline", -1, 0), ("home_left_crossbar", 1, 1), ("home_right_crossbar", -1, 1)],
            15.5,
        ),
        (
            "side_view_away",
            "assets/backgrounds/side_view/anchors.json",
            "away",
            [("away_right_post_goalline", 1, 0), ("away_left_post_goalline", -1, 0), ("away_right_crossbar", 1, 1), ("away_left_crossbar", -1, 1)],
            15.5,
        ),
    ]
    for view_id, rel_anc, end, pairs, tol_px in cases:
        anchors = json.loads((ROOT / rel_anc).read_text(encoding="utf-8"))["anchors"]
        for key, gy, gz in pairs:
            u, v, _ = project_goal(view_id, end, float(gy), float(gz))
            ax, ay = float(anchors[key]["x"]), float(anchors[key]["y"])
            assert abs(u - ax) <= tol_px, f"{view_id}.{key} u delta {u - ax:+.2f} > {tol_px}"
            assert abs(v - ay) <= tol_px, f"{view_id}.{key} v delta {v - ay:+.2f} > {tol_px}"

    # Verify side_view_home perspective height difference (near post taller than far post)
    _, v_near_foot, _ = project_goal("side_view_home", "home", +1.0, 0.0)
    _, v_near_bar, _ = project_goal("side_view_home", "home", +1.0, 1.0)
    _, v_far_foot, _ = project_goal("side_view_home", "home", -1.0, 0.0)
    _, v_far_bar, _ = project_goal("side_view_home", "home", -1.0, 1.0)
    h_near = v_near_foot - v_near_bar
    h_far = v_far_foot - v_far_bar
    assert 12.0 <= (h_near - h_far) <= 16.0


def test_pixel_height_monotonicity_and_slope_vs_cameras_json():
    for view_id in ("front_view", "goal_review"):
        heights = []
        ratios = []
        for dist_m in (5.5, 11.0, 16.5):
            _, v, _ = project_pitch(view_id, -52.5 + dist_m, 0.0, 0.0)
            h_3d = pixel_height_at(view_id, -52.5 + dist_m, 0.0, height_m=1.85)
            ppm = get_camera_px_per_meter_at_screen_y(view_id, v)
            assert ppm is not None and ppm > 1.0
            heights.append(h_3d)
            ratios.append(h_3d / (ppm * 1.85))
        assert heights[0] < heights[1] < heights[2]
        for r in ratios:
            assert 0.95 <= r <= 1.05, f"{view_id}: ratio {r:.4f} outside ±5%"
