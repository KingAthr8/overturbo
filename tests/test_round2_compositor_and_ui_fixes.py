"""Unit tests for Runde 2 (compositor in-net shadow/visibility, premultiplied net_wobble, early goal_review z-drop, finish_label & rebound assist)."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.scripts.generate_goal_review_net_wobble import _bilinear_remap_rgba
from pipeline.compositor_cv2 import (
    _blend_net_preserving_in_net_balls,
    _blend_premul_bgra,
    _should_suppress_ball_shadow,
)
from pipeline.timeline_to_composite import _resolve_dynamic_ball_z_sorting


def test_net_wobble_premultiplied_remap_does_not_darken_mesh_rgb():
    """Premultiplied bilinear remap must not bleed black (0,0,0) from transparent pixels into net wires."""
    img = np.zeros((64, 64, 4), dtype=np.uint8)
    # White/light-gray thin net mesh (RGB=200, A=255) surrounded by (0,0,0,0)
    img[:, ::4, :3] = 200
    img[:, ::4, 3] = 255
    img[::4, :, :3] = 200
    img[::4, :, 3] = 255

    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    # Fractional shift (0.5 px) forces maximum bilinear interpolation across wire/transparent edges
    warped = _bilinear_remap_rgba(img, xx - 0.5, yy - 0.5)

    nz = warped[warped[..., 3] > 20]
    assert len(nz) > 0
    mean_rgb = float(nz[:, :3].mean())
    assert mean_rgb >= 198.0, f"Premultiplied remap darkened net mesh RGB to {mean_rgb:.1f} (expected >= 198.0)"


def test_in_net_ball_shadow_suppressed_in_goal_review_and_side_view():
    """Ball shadow must be suppressed whenever ball is behind goal_post_z (in_net) and allowed outside."""
    # goal_review: goal_post at 1950, ball in net at 1900, ball in flight at 2330
    assert _should_suppress_ball_shadow(1900.0, {}, goal_post_z=1950.0) is True
    assert _should_suppress_ball_shadow(2330.8, {}, goal_post_z=1950.0) is False
    # side_view: goal_post at 2950, ball in net at 2900, ball in flight at 3099
    assert _should_suppress_ball_shadow(2900.0, {}, goal_post_z=2950.0) is True
    assert _should_suppress_ball_shadow(3099.0, {}, goal_post_z=2950.0) is False
    # Explicit placement flag
    assert _should_suppress_ball_shadow(2500.0, {"in_net": True}, goal_post_z=None) is True


def test_side_view_in_net_ball_visibility_preserves_contrast_post_and_outer_net():
    """Dark bg_net over an in-net ball keeps the white ball legible while keeping outer net and goal_post untouched."""
    # Green pitch canvas
    canvas = np.full((80, 80, 3), (40, 120, 40), dtype=np.uint8)

    # White ball drawn at [25:45, 25:45] (z=2900)
    canvas[25:45, 25:45] = (240, 240, 240)

    # Dark baked net (straight RGB=33, alpha=140 -> premul RGB=18, A=140) across whole frame (z=2940)
    net_pm = np.zeros((80, 80, 4), dtype=np.uint8)
    net_pm[:, :, :3] = 18
    net_pm[:, :, 3] = 140

    # Opaque white goal post at x=33..37 (z=2950)
    post_pm = np.zeros((80, 80, 4), dtype=np.uint8)
    post_pm[:, 33:37, :3] = 250
    post_pm[:, 33:37, 3] = 255

    # Reference canvas with unmitigated dark net (what the old bug did)
    canvas_old = canvas.copy()
    _blend_premul_bgra(canvas_old, net_pm, 0, 0)

    # New compositor path: net preserves in-net ball ROI, then goal_post draws untouched on top
    _blend_net_preserving_in_net_balls(canvas, net_pm, 0, 0, ball_rois=[(21, 21, 49, 49)])
    _blend_premul_bgra(canvas, post_pm, 0, 0)

    # 1. Ball pixels beside the post are clearly brighter than the old dark-swallowed ball
    ball_luma_new = float(canvas[30:40, 26:32].mean())
    ball_luma_old = float(canvas_old[30:40, 26:32].mean())
    assert ball_luma_new > 195.0, f"In-net ball too dark ({ball_luma_new:.1f})"
    assert ball_luma_new - ball_luma_old > 65.0, f"Expected strong contrast lift, got {ball_luma_new:.1f} vs {ball_luma_old:.1f}"

    # 2. Goal post (z=2950) stays 100% opaque in front of the ball
    assert float(canvas[30:40, 33:37].mean()) >= 248.0

    # 3. Net outside the ball ROI is bit-identical to normal blending
    assert np.array_equal(canvas[0:15, 0:15], canvas_old[0:15, 0:15])


def test_goal_review_ball_does_not_drop_to_in_net_before_t_goal():
    """In goal_review with t_goal=3.08, ball flight must stay ahead of GK (z>2000) until t >= t_goal - 0.035."""
    ball_layer = {
        "name": "ball_2580",
        "prop_entity_id": "ball",
        "t_start": 2.58,
        "t_end": 3.08,
        "placement": {"z_index": 2900.0},
        "anim": {
            "pos": [
                {"t": 2.58, "x": 1340.0, "y": 620.0, "ground_y": 720.0},
                {"t": 2.85, "x": 1480.0, "y": 475.0, "ground_y": 655.0},
                {"t": 2.95, "x": 1530.0, "y": 505.0, "ground_y": 628.0},
                {"t": 3.08, "x": 1587.0, "y": 603.5, "ground_y": 603.5},
            ]
        },
    }
    gk_layer = {
        "name": "player_gk_gk_jump_l",
        "entity_id": "player_gk",
        "t_start": 2.50,
        "t_end": 3.10,
        "placement": {"z_index": 2000.0},
        "anim": {"pos": [{"t": 2.50, "x": 1200.0, "y": 658.0, "ground_y": 658.0}, {"t": 3.10, "x": 1447.0, "y": 657.0, "ground_y": 657.0}]},
    }
    bg_ctx = {
        "view_id": "goal_review",
        "view": "goal_review",
        "goal_side": "away",
        "is_away_goal": True,
        "goal_post_left": {"x": 916.0, "y": 636.0},
        "goal_post_right": {"x": 1638.0, "y": 636.0},
    }
    goal_event = {"is_goal": True, "t_shot": 2.58, "t_goal": 3.08}

    out_layers = _resolve_dynamic_ball_z_sorting(
        prop_layers=[ball_layer],
        player_layers=[gk_layer],
        bg_ctx=bg_ctx,
        duration_sec=3.98,
        goal_event=goal_event,
    )

    # Check z_index at t=2.95s (130ms before t_goal): must NOT be 1900.0 behind GK (2000.0)!
    active_at_295 = [L for L in out_layers if float(L["t_start"]) <= 2.95 <= float(L["t_end"])]
    assert active_at_295
    z_295 = float(active_at_295[-1]["placement"]["z_index"])
    assert z_295 > 2000.0, f"Ball dropped prematurely behind GK at t=2.95s (z={z_295}, t_goal=3.08)"


def test_stale_body_part_head_does_not_override_volley_or_rebound_finish_label():
    """Stale body_part='head' must never override explicit volley/powershot or rebound finish_label with KOPFBALL."""
    from pipeline.resolvers.ui_resolver import _derive_finish_label, calculate_goal_distance_and_finish_label

    assert _derive_finish_label({"body_part": "head", "finish_type": "volley"}) == "VOLLEY"
    assert _derive_finish_label({"body_part": "head", "finish_type": "powershot"}) == "POWERSHOT"
    assert _derive_finish_label({"body_part": "head", "finish_type": "header"}) == "KOPFBALL"
    assert _derive_finish_label({"body_part": "head"}) == "KOPFBALL"

    dist_m, lbl = calculate_goal_distance_and_finish_label(
        {
            "body_part": "head",
            "finish_type": "volley",
            "goal_event": {
                "is_goal": True,
                "is_rebound": True,
                "distance_m": 7.0,
                "finish_label": "DIREKTABNAHME",
            },
        }
    )
    assert dist_m == 7.0
    assert lbl == "DIREKTABNAHME"


def test_rebound_pass_populates_assist_id_and_assist_name_and_strips_stale_body_part():
    """Post-rebound pass from p1 (chukwuemeka -> Daniel Svensson) to p2 populates assist_id/assist_name and ignores stale body_part='head'."""
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb_data = {
        "playbook_type": "open_play",
        "view": "side_view:away",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "home_team": "borussia_dortmund",
        "away_team": "bayern_muenchen",
        "attacking_team": "borussia_dortmund",
        "defending_team": "bayern_muenchen",
        "home_kit": "home",
        "away_kit": "away",
        "use_eight_way": True,
        "ambient_crowd": "off",
        "defense_mode": "auto",
        "body_part": "head",
        "player_display_overrides": {
            "chukwuemeka": {"name": "Daniel Svensson", "number": 24},
            "schlotterbeck": {"name": "Nico Schlotterbeck", "number": 4},
        },
        "player_tracks": {
            "p1": {
                "player_id": "chukwuemeka",
                "role": "passer",
                "team_role": "attack",
                "spawn_pos": {"x": 1820.3, "y": 739.1},
                "actions": [
                    {
                        "action_type": "flank",
                        "target_pos": {"x": 1760.1, "y": 868.7},
                        "target_actor": "p2",
                        "pass_style": "cross",
                    },
                    {
                        "action_type": "run",
                        "target_pos": {"x": 1934.6, "y": 781.6},
                        "speed": 5.5,
                    },
                    {
                        "action_type": "pass",
                        "target_pos": {"x": 1926.4, "y": 884.1},
                        "target_actor": "p2",
                        "pass_style": "through_ball",
                    },
                ],
            },
            "p2": {
                "player_id": "schlotterbeck",
                "role": "striker",
                "team_role": "attack",
                "spawn_pos": {"x": 1482.8, "y": 849.0},
                "actions": [
                    {"action_type": "run", "target_pos": {"x": 1760.1, "y": 868.7}, "speed": 6.5},
                    {
                        "action_type": "finish",
                        "target_pos": {"x": 1934.6, "y": 781.6},
                        "finish_type": "header",
                        "outcome": "gk_block",
                    },
                    {"action_type": "run", "target_pos": {"x": 1926.4, "y": 884.1}, "speed": 5.5},
                    {"action_type": "finish", "finish_type": "volley", "outcome": "goal"},
                ],
            },
        },
    }

    tl = generate_timeline_from_playbook(pb_data)
    ge = tl["goal_event"]
    assert ge["is_rebound"] is True
    assert ge["finish_label"] == "DIREKTABNAHME"
    assert ge.get("assist_id") == "chukwuemeka"
    assert ge.get("assist_name") == "Daniel Svensson"
    assert "body_part" not in tl["render"]

    ev = tl["events"][0]
    assert ev["type"] == "goal"
    assert ev["assist_id"] == "chukwuemeka"
    assert ev["assist_name"] == "Daniel Svensson"
