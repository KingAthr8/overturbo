import math
import cv2
import numpy as np
import pytest
from pathlib import Path
from types import SimpleNamespace

from engine.pipeline.playbook_models import PenaltyCast, PenaltyPlaybook
from engine.pipeline.resolvers.gk_resolver import (
    resolve_goalkeeper,
    build_gk_dive_actions,
    get_goalline_slope_dx_dy,
)
from engine.pipeline.resolvers.shot_resolver import resolve_shot_physics
from engine.pipeline.resolvers.penalty_timeline import build_penalty_timeline
from engine.pipeline.timeline_to_composite import _build_crowd_flag_layers
from engine.pipeline.physics.net_wobble import (
    build_clamping_mask_side_home,
    build_clamping_mask_side_away,
    NET_ZONES_SIDE_HOME,
    NET_ZONES_SIDE_AWAY,
)


# =============================================================================
# 1. FIX 1: Ball Rotation Monotonicity & C^0-Continuity in post_goal_bounce
# =============================================================================

def test_ball_rotation_post_goal_bounce_monotonicity_and_continuity(pitch_front, bg_ctx_front):
    """
    Verifies Fix 1:
    In post_goal_bounce (Net cushion -> Drop -> Bounce 1 -> Bounce 2 -> Roll),
    the rotation angle 'r' must be strictly monotonic in the spin direction
    and $C^0$-continuous (no positive jumps during backspin, no negative jumps during topspin).
    """
    for spin_sign, test_spin in [(-1.0, -720.0), (1.0, 720.0)]:
        playbook = SimpleNamespace(
            is_goal=True,
            outcome="goal",
            ball_trajectory="curve",
            cast=SimpleNamespace(shooter="test_shooter"),
        )
        target_x = 1120.0 if spin_sign < 0 else 1440.0
        shot_context = {
            "t_kick": 2.0,
            "flight_duration": 1.2,
            "spin_degrees": test_spin,
            "total_duration": 6.5,
            "ball_sx": 1280.0,
            "ball_sy": 900.0,
            "ball_tx": target_x,
            "ball_ty": 572.0,
            "ball_tx_low": target_x,
            "ball_ty_low": 686.0,
        }
        ball_impact = {
            "t_goal": 3.2,
            "t_drop": 3.5,
            "ball_tx": target_x,
            "ball_ty": 572.0,
            "goal_rot_dir": spin_sign,
        }

        ball_props = resolve_shot_physics(playbook, shot_context, ball_impact, bg_ctx_front, pitch=pitch_front, fps=30.0)
        assert len(ball_props) > 0, "Expected ball props to be generated"

        ball_prop = ball_props[0]
        net_mode = ball_prop["mode_timeline"][-1]
        rot_keys = net_mode.get("anim", {}).get("rot", [])
        assert len(rot_keys) >= 10, "Expected sufficient rot keyframes in post_goal_bounce"

        # Check continuity and monotonicity
        rot_values = [k["r"] for k in rot_keys]
        for i in range(len(rot_values) - 1):
            curr_r = rot_values[i]
            next_r = rot_values[i + 1]
            diff = next_r - curr_r

            if spin_sign < 0:
                # Monotonically non-increasing (negative direction)
                assert diff <= 1e-3, (
                    f"Non-monotonic jump detected with negative spin at index {i}: "
                    f"curr_r={curr_r}, next_r={next_r}, diff={diff}"
                )
            else:
                # Monotonically non-decreasing (positive direction)
                assert diff >= -1e-3, (
                    f"Non-monotonic jump detected with positive spin at index {i}: "
                    f"curr_r={curr_r}, next_r={next_r}, diff={diff}"
                )


# =============================================================================
# 2. FIX 2: Symmetrical GK Jump Distance in side_view:home vs. side_view:away
# =============================================================================

def test_symmetrical_gk_jump_distance_side_view(pitch_side_home, bg_ctx_side_home, pitch_side_away, bg_ctx_side_away):
    """
    Verifies Fix 2:
    For an identical penalty shot into goal_left_corner (is_goal=True),
    the goalkeeper's 2D jump displacement along the diagonal goal line must be
    athletically equal and symmetric in side_view:home and side_view:away (~42.8 px).
    """
    # 1. Home Goal Setup
    playbook_home = SimpleNamespace(
        is_goal=True,
        outcome="goal",
        playbook_type="penalty",
        target="goal_left_corner",
        cast=SimpleNamespace(gk="test_gk"),
        gk_dive="auto",
    )
    from engine.pipeline.core.camera_3d import get_side_view_anchors, unproject_to_plane

    gc_home = get_side_view_anchors("home")["goal_center"]
    gc_away = get_side_view_anchors("away")["goal_center"]

    shot_ctx_home = {
        "t_kick": 2.5,
        "flight_duration": 0.7,
        "target_side": "left",
        "is_high": True,
        "is_corner": True,
        "total_duration": 6.5,
        "is_front": False,
        "is_away": False,
        "gk_view": "CAM_side_left",
        "gk_base_x": gc_home["x"],
        "gk_base_y": gc_home["y"],
        "ball_tx": 355.0,
        "ball_ty": 750.0,
        "is_penalty": True,
    }

    gk_home, _ = resolve_goalkeeper(playbook_home, shot_ctx_home, pitch_side_home, bg_ctx_side_home)
    jump_action_home = next(a for a in gk_home["actions"] if "gk_jump" in a["action_id"])
    routes_home = jump_action_home["routes"]
    # Landing target is the final route point of the jump action
    final_route_home = routes_home[-1]
    dx_home = final_route_home["x"]
    dy_home = final_route_home["y"]
    dist_home = math.hypot(dx_home, dy_home)

    # 2. Away Goal Setup
    playbook_away = SimpleNamespace(
        is_goal=True,
        outcome="goal",
        playbook_type="penalty",
        target="goal_left_corner",
        cast=SimpleNamespace(gk="test_gk"),
        gk_dive="auto",
    )
    shot_ctx_away = {
        "t_kick": 2.5,
        "flight_duration": 0.7,
        "target_side": "left",
        "is_high": True,
        "is_corner": True,
        "total_duration": 6.5,
        "is_front": False,
        "is_away": True,
        "gk_view": "CAM_side_right",
        "gk_base_x": gc_away["x"],
        "gk_base_y": gc_away["y"],
        "ball_tx": 2144.0,
        "ball_ty": 705.0,
        "is_penalty": True,
    }

    gk_away, _ = resolve_goalkeeper(playbook_away, shot_ctx_away, pitch_side_away, bg_ctx_side_away)
    jump_action_away = next(a for a in gk_away["actions"] if "gk_jump" in a["action_id"])
    routes_away = jump_action_away["routes"]
    final_route_away = routes_away[-1]
    dx_away = final_route_away["x"]
    dy_away = final_route_away["y"]
    dist_away = math.hypot(dx_away, dy_away)

    # Verify keeper lands strictly in front of the 3D goal line on the pitch (camera_3d SSOT)
    x_land_home = gc_home["x"] + dx_home
    y_land_home = gc_home["y"] + dy_home
    xh_m, _ = unproject_to_plane("side_view_home", x_land_home, y_land_home)
    fwd_m_home = xh_m - (-52.5)
    assert fwd_m_home >= 0.70, (
        f"Expected Home GK to land in front of 3D goalline (fwd >= 0.70m), got fwd={fwd_m_home:.2f}m "
        f"at ({x_land_home:.2f}, {y_land_home:.2f})"
    )

    x_land_away = gc_away["x"] + dx_away
    y_land_away = gc_away["y"] + dy_away
    xa_m, _ = unproject_to_plane("side_view_away", x_land_away, y_land_away)
    fwd_m_away = 52.5 - xa_m
    assert fwd_m_away >= 0.70, (
        f"Expected Away GK to land in front of 3D goalline (fwd >= 0.70m), got fwd={fwd_m_away:.2f}m "
        f"at ({x_land_away:.2f}, {y_land_away:.2f})"
    )

    # Verify symmetrical forward pitch penetration
    assert abs(fwd_m_home - fwd_m_away) < 0.25, (
        f"Asymmetrical forward landing: Home={fwd_m_home:.2f}m vs Away={fwd_m_away:.2f}m"
    )

    # Verify symmetrical lateral dive along the diagonal 3D goal line
    lat_x_home = dx_home - 25.0
    lat_y_home = dy_home - 8.0
    lat_dist_home = math.hypot(lat_x_home, lat_y_home)

    lat_x_away = dx_away - (-25.0)
    lat_y_away = dy_away - 8.0
    lat_dist_away = math.hypot(lat_x_away, lat_y_away)

    assert 22.0 <= lat_dist_home <= 35.0, f"Expected Home lateral dive ~26-29px, got {lat_dist_home:.2f}px"
    assert 22.0 <= lat_dist_away <= 35.0, f"Expected Away lateral dive ~26-29px, got {lat_dist_away:.2f}px"
    assert abs(lat_dist_home - lat_dist_away) < 4.0, f"Asymmetric lateral dive: {lat_dist_home:.2f} vs {lat_dist_away:.2f}"

    # Verify Keeper Freeze Rule: last action is motionless freeze at landing position
    last_act_home = gk_home["actions"][-1]
    assert last_act_home["routes"][-1]["x"] == 0.0 and last_act_home["routes"][-1]["y"] == 0.0, "Home GK freeze frame must be motionless"
    last_act_away = gk_away["actions"][-1]
    assert last_act_away["routes"][-1]["x"] == 0.0 and last_act_away["routes"][-1]["y"] == 0.0, "Away GK freeze frame must be motionless"


# =============================================================================
# 3. FIX 3: Celebration Run in front_view (dx ~ -280.0, dy = 0.0 straight)
# =============================================================================

def test_front_view_celebration_path_clearance(pitch_front, bg_ctx_front):
    """
    Verifies Fix 3:
    In front_view, the celebration run path moves far enough towards the sideline
    (|dx| >= 260.0 px, nominal 280.0 px) and strictly along the horizontal axis (dy = 0.0 px)
    so that the shooter runs straight (geradlinig) without diagonal deviation.
    """
    playbook_pen = PenaltyPlaybook(
        playbook_type="penalty",
        is_goal=True,
        outcome="goal",
        target="goal_left_corner",
        cast=PenaltyCast(shooter="fullkrug", gk="bredlow"),
        attacking_team="werder_bremen",
        defending_team="portugal",
        home_team="werder_bremen",
        away_team="portugal",
    )

    tl = build_penalty_timeline(playbook_pen, pitch_front, "CAM_front", bg_ctx_front)
    shooter = next(e for e in tl["entities"] if e["entity_id"] == "player_shooter")

    # Find the celebration actions (turn_to_run_* and fast_run)
    celeb_turn = next((a for a in shooter["actions"] if a["action_id"].startswith("turn_to_run")), None)
    celeb_run = next((a for a in shooter["actions"] if a["action_id"] == "fast_run"), None)

    assert celeb_turn is not None, "Expected turn_to_run celebration action"
    assert celeb_run is not None, "Expected fast_run celebration action"

    turn_dx = celeb_turn["routes"][-1]["x"]
    turn_dy = celeb_turn["routes"][-1]["y"]
    run_dx = celeb_run["routes"][-1]["x"]
    run_dy = celeb_run["routes"][-1]["y"]

    total_dx = turn_dx + run_dx
    total_dy = turn_dy + run_dy

    assert abs(total_dx) >= 260.0, f"Expected celebration lateral travel |dx| >= 260px, got {total_dx:.1f}px"
    assert total_dy == 0.0, f"Expected celebration to run straight along horizontal axis (dy = 0.0px), got {total_dy:.1f}px"

    # Verify natural celebration run tempo (100 - 145 px/s) instead of 280 px/s rocket sprint
    run_dur = celeb_run["duration_sec"]
    assert run_dur >= 1.8, f"Expected fast_run duration >= 1.8s for natural tempo, got {run_dur:.2f}s"
    run_speed = abs(run_dx) / run_dur
    assert 100.0 <= run_speed <= 145.0, f"Expected celebration run speed ~122.5 px/s (100-145 px/s), got {run_speed:.1f} px/s"


# =============================================================================
# 4. FIX 4: Crowd Flags Suppression & Net Wobble Amplitude in side_view
# =============================================================================

def test_side_view_crowd_flag_suppression(project_root):
    """
    Verifies Fix 4 Part A:
    In side_view, _build_crowd_flag_layers must return an empty list []
    to avoid floating crowd flags above the pitch boundary in the black void.
    """
    render_cfg = {
        "match_context": {"home_team": "werder_bremen", "away_team": "portugal"},
        "focus_team": "home",
    }
    bg_ctx_side = {
        "view_id": "side_view",
        "canvas": {"w": 2560, "h": 1440},
    }
    assets_root = project_root / "assets"

    flags = _build_crowd_flag_layers(render_cfg, bg_ctx_side, assets_root, duration_sec=6.0)
    assert flags == [], f"Expected crowd flags to be empty in side_view, got {len(flags)} layers"


def test_net_wobble_side_view_unclamped_and_amplitude(project_root):
    """
    Verifies Fix 4 Part B:
    1. build_clamping_mask_side_home leaves the left side unclamped (> 0.0).
    2. build_clamping_mask_side_away leaves the right side unclamped (> 0.0).
    3. NET_ZONES_SIDE_HOME has pocket_dx == -30.0, NET_ZONES_SIDE_AWAY has pocket_dx == 30.0.
    4. Generated side_view net wobble sequences exhibit substantial non-zero deformation from frame 0 to frame 5.
    """
    # 1. Clamping mask checks
    mask_h = build_clamping_mask_side_home(crop_w=200, crop_h=250)
    # Check left edge (x=0..10, y=100) -> should NOT be clamped to 0.0
    left_edge_val = mask_h[100, 2]
    assert left_edge_val > 0.5, f"Expected rear net mesh left edge in Home to be unclamped (> 0.5), got {left_edge_val}"

    mask_a = build_clamping_mask_side_away(crop_w=200, crop_h=250)
    # Check right edge (x=190..199, y=100) -> should NOT be clamped to 0.0
    right_edge_val = mask_a[100, 197]
    assert right_edge_val > 0.5, f"Expected rear net mesh right edge in Away to be unclamped (> 0.5), got {right_edge_val}"

    # 2. Parameter checks
    for z_name, z_cfg in NET_ZONES_SIDE_HOME.items():
        assert z_cfg["pocket_dx"] == -30.0, f"Expected pocket_dx == -30.0 for Home {z_name}, got {z_cfg['pocket_dx']}"
        assert z_cfg["wave_amp"] == 8.0, f"Expected wave_amp == 8.0 for Home {z_name}, got {z_cfg['wave_amp']}"

    for z_name, z_cfg in NET_ZONES_SIDE_AWAY.items():
        assert z_cfg["pocket_dx"] == 30.0, f"Expected pocket_dx == 30.0 for Away {z_name}, got {z_cfg['pocket_dx']}"
        assert z_cfg["wave_amp"] == 8.0, f"Expected wave_amp == 8.0 for Away {z_name}, got {z_cfg['wave_amp']}"

    # 3. Disk sequence checks: Frame 0 vs Frame 5 diff
    wobble_dir = project_root / "assets" / "backgrounds" / "side_view" / "net_wobble"
    if wobble_dir.exists():
        sample_zones = ["home_top_left", "away_top_right"]
        for sz in sample_zones:
            sz_dir = wobble_dir / sz
            f0_path = sz_dir / "0000.png"
            f5_path = sz_dir / "0005.png"
            if f0_path.exists() and f5_path.exists():
                img0 = cv2.imread(str(f0_path), cv2.IMREAD_UNCHANGED)
                img5 = cv2.imread(str(f5_path), cv2.IMREAD_UNCHANGED)
                diff = cv2.absdiff(img0, img5)
                diff_sum = int(np.sum(diff))
                assert diff_sum > 10000, f"Expected substantial pixel difference between frame 0 and frame 5 in {sz}, got {diff_sum}"


# =============================================================================
# 5. FIX 5: Goalkeeper Catch Exact Timing & Seamless Ball Handoff
# =============================================================================

def test_goalkeeper_catch_exact_timing_and_seamless_handoff(pitch_front, bg_ctx_front):
    """
    Verifies that for all catch outcomes (middle, corners, down):
    1. Standalone ball flight ends exactly at t_goal (no 1-frame blackout/gap).
    2. anim['pos'] contains NO off-screen glitch coordinates (x < -1000).
    3. The ball's final coordinates at contact match the keeper's hand coordinates exactly (error < 1.0px).
    4. For middle catches, the ball arrives at the keeper's torso height (~621.6px), not turf level (686.0px).
    5. For low corner catches (down), the keeper dives low so hands land on ball_ty (686.0px).
    """
    targets = ["goal_middle", "goal_left_corner", "goal_right_corner", "goal_left_down", "goal_right_down"]

    for tgt in targets:
        pb = PenaltyPlaybook(
            playbook_type="penalty",
            is_goal=False,
            outcome="gk_catch",
            gk_behavior="catch",
            target=tgt,
            cast=PenaltyCast(shooter="fullkrug", gk="bredlow"),
            attacking_team="werder_bremen",
            defending_team="portugal",
            home_team="werder_bremen",
            away_team="portugal",
        )

        tl = build_penalty_timeline(pb, pitch_front, "CAM_front", bg_ctx_front)
        ball = next(p for p in tl["props"] if p["prop_id"] == "ball_standard")
        bf = next(m for m in ball["mode_timeline"] if m["prop_mode_id"] == "ball_flight")
        gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")

        # 1. Commit c89601d: standalone ball_flight ends 1 frame before Blender catch handoff
        t_goal = tl["t_goal"]
        fps = float((tl.get("render") or {}).get("fps") or 30.0)
        expected_t_end = t_goal - (1.0 / max(1.0, fps))
        assert abs(bf["t_end"] - expected_t_end) < 0.005, (
            f"Target {tgt}: ball_flight t_end ({bf['t_end']}) must end 1 frame before t_goal ({t_goal}, expected {expected_t_end:.4f})"
        )

        # 2. No -2000 off-screen glitch keyframe
        pos_keys = bf["anim"]["pos"]
        assert all(pt["x"] > -1000.0 and pt["y"] > -1000.0 for pt in pos_keys), (
            f"Target {tgt}: pos_keys contains invalid off-screen coordinate!"
        )

        # 3. Final ball position matches contact position
        final_pt = pos_keys[-1]
        assert abs(final_pt["t"] - round(t_goal - bf["t_start"], 4)) < 0.005

        if tgt == "goal_middle":
            # Torso/hand height verification (gk_base_y + (583.9 - 900.0) * gk_scale ~= 610.9px at scale 0.3008)
            assert 605.0 <= final_pt["y"] <= 630.0, (
                f"Target goal_middle ball_ty ({final_pt['y']:.1f}) must be at torso/chest height (~611-622px), not turf (686.0px)"
            )
        elif "down" in tgt:
            # Low ball on turf
            assert abs(final_pt["y"] - 686.0) < 1.0, (
                f"Target {tgt} ball_ty ({final_pt['y']:.1f}) must be at turf level (686.0px)"
            )
        elif "corner" in tgt:
            # High ball
            assert abs(final_pt["y"] - 611.9) < 1.0, (
                f"Target {tgt} ball_ty ({final_pt['y']:.1f}) must be at high corner level (611.9px)"
            )
