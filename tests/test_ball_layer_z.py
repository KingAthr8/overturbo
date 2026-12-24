# tests/test_ball_layer_z.py
"""
Test suite validating dynamic ball layer Z-sorting in front/goal views:
1. When ball carrier view contains 'back' (e.g. CAM_back, CAM_back_right),
   carrier occludes the ball: z_ball < z_carrier.
2. When carrier view contains 'front', ball is in front of carrier:
   z_ball > z_carrier.
3. Free-flight ball follows Painter's ground_y sorting.
"""
from pathlib import Path
import pytest
from engine.pipeline.timeline_to_composite import _resolve_dynamic_ball_z_sorting

def test_ball_occluded_when_carrier_faces_away():
    """Validates that a carrier facing away (CAM_back) occludes the ball (z_ball < z_carrier)."""
    # Carrier at (1280, 800) in CAM_back_right, z=2490.0
    carrier_layer = {
        "name": "player_dinkci_fast_run_00",
        "entity_id": "dinkci",
        "action_id": "fast_run",
        "view": "CAM_back_right",
        "z": 2490.0,
        "t_start": 0.0,
        "t_end": 0.4,
        "anim": {
            "pos": [{"t": 0.0, "x": 1280.0, "y": 800.0}]
        }
    }
    # Ball at (1285, 790) at t=0.2s (distance ~11px < 90px), initial default z=2900.0
    ball_layer = {
        "name": "ball_0",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 0.0,
        "t_end": 0.4,
        "anim": {
            "pos": [{"t": 0.0, "x": 1285.0, "y": 790.0, "ground_y": 790.0}]
        }
    }

    bg_ctx = {"view": "front_view"}
    res = _resolve_dynamic_ball_z_sorting([ball_layer], [carrier_layer], bg_ctx, duration_sec=6.0)

    assert len(res) == 1
    # Ball z must be strictly less than carrier z (2490.0 - 2.0 = 2488.0)
    assert res[0]["z"] < carrier_layer["z"]
    assert res[0]["z"] == 2488.0


def test_ball_in_front_when_carrier_faces_camera():
    """Validates that a carrier facing camera (CAM_front) has ball rendered in front (z_ball > z_carrier)."""
    carrier_layer = {
        "name": "player_fullkrug_fast_run_00",
        "entity_id": "fullkrug",
        "action_id": "fast_run",
        "view": "CAM_front",
        "z": 2450.0,
        "t_start": 0.0,
        "t_end": 0.4,
        "anim": {
            "pos": [{"t": 0.0, "x": 1280.0, "y": 800.0}]
        }
    }
    ball_layer = {
        "name": "ball_0",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 0.0,
        "t_end": 0.4,
        "anim": {
            "pos": [{"t": 0.0, "x": 1285.0, "y": 805.0, "ground_y": 805.0}]
        }
    }

    bg_ctx = {"view": "front_view"}
    res = _resolve_dynamic_ball_z_sorting([ball_layer], [carrier_layer], bg_ctx, duration_sec=6.0)

    assert len(res) == 1
    # Ball z must be strictly greater than carrier z (2450.0 + 2.0 = 2452.0)
    assert res[0]["z"] > carrier_layer["z"]
    assert res[0]["z"] == 2452.0


def test_free_flight_ball_sorting():
    """Validates that a free-flight ball uses Painter's ground_y sorting."""
    # No carrier within 90px
    carrier_layer = {
        "name": "player_fullkrug_fast_run_00",
        "entity_id": "fullkrug",
        "action_id": "fast_run",
        "view": "CAM_front",
        "z": 2450.0,
        "t_start": 0.0,
        "t_end": 0.4,
        "anim": {
            "pos": [{"t": 0.0, "x": 500.0, "y": 500.0}]
        }
    }
    ball_layer = {
        "name": "ball_flight",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 1.0,
        "t_end": 1.5,
        "anim": {
            "pos": [{"t": 1.0, "x": 1280.0, "y": 600.0, "ground_y": 740.0}]
        }
    }

    bg_ctx = {"view": "front_view"}
    res = _resolve_dynamic_ball_z_sorting([ball_layer], [carrier_layer], bg_ctx, duration_sec=6.0)

    # 2000.0 + 740.0 * 0.5 = 2370.0
    assert res[0]["z"] == 2370.0


def test_ball_in_front_during_kick_even_if_back_view():
    """Validates that during a kick action (e.g. powershot_r) the ball is in front of kicker even if camera is CAM_back."""
    carrier_layer = {
        "name": "player_fuehrich_powershot_r_01",
        "entity_id": "fuehrich",
        "action_id": "powershot_r",
        "view": "CAM_back_right",
        "z": 2364.92,
        "t_start": 1.4,
        "t_end": 2.0,
        "anim": {
            "pos": [{"t": 1.4, "x": 1280.0, "y": 720.0, "ground_y": 720.0}]
        }
    }
    ball_layer = {
        "name": "ball_kick",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 1.4,
        "t_end": 1.8,
        "anim": {
            "pos": [{"t": 1.4, "x": 1285.0, "y": 715.0, "ground_y": 715.0}]
        }
    }

    bg_ctx = {"view": "front_view"}
    res = _resolve_dynamic_ball_z_sorting([ball_layer], [carrier_layer], bg_ctx, duration_sec=6.0)

    assert len(res) == 1
    # Ball must be strictly in front of the kicker
    assert res[0]["z"] > carrier_layer["z"]
    assert res[0]["z"] == 2366.92


def test_ball_flight_stays_in_front_of_launching_kicker():
    """Validates that a ball flight launched by a kicker is rendered in front of the kicker."""
    carrier_layer = {
        "name": "player_fuehrich_powershot_r_01",
        "entity_id": "fuehrich",
        "action_id": "powershot_r",
        "view": "CAM_back_right",
        "z": 2364.92,
        "t_start": 1.4,
        "t_end": 2.7,
        "anim": {
            "pos": [
                {"t": 1.4, "x": 1280.0, "y": 720.0, "ground_y": 720.0},
                {"t": 1.81, "x": 1280.0, "y": 720.0, "ground_y": 720.0},
            ]
        }
    }
    # Ball flying towards goal (t=1.81..2.31), t_mid=2.06 where ball is 200px away from kicker
    ball_flight_layer = {
        "name": "ball_flight",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 1.81,
        "t_end": 2.31,
        "anim": {
            "pos": [
                {"t": 1.81, "x": 1282.0, "y": 718.0, "ground_y": 718.0},
                {"t": 2.31, "x": 1120.0, "y": 686.0, "ground_y": 686.0},
            ]
        }
    }

    bg_ctx = {"view": "front_view"}
    res = _resolve_dynamic_ball_z_sorting([ball_flight_layer], [carrier_layer], bg_ctx, duration_sec=6.0)

    assert len(res) >= 1
    # Launch segment must not be occluded by the kicker behind it
    assert res[0]["z"] >= carrier_layer["z"] + 2.0


def test_flying_ball_clears_overhead_obstacle_due_to_gedachte_z_axis():
    """
    Validates the 2.5D 'gedachte Z-Achse' (vertical altitude):
    When a ball flies high in the air (by <= p_gy - 135.0), it clears an obstacle
    player standing closer to camera along the ground plane (p_gy > b_gy).
    The ball must be rendered IN FRONT of the player (z_ball > z_player).
    """
    # Obstacle player standing at ground_y = 760, z = 2380.0
    obstacle_player = {
        "name": "player_defender_idle_00",
        "entity_id": "defender",
        "action_id": "idle",
        "view": "CAM_front",
        "z": 2380.0,
        "t_start": 0.5,
        "t_end": 1.5,
        "anim": {
            "pos": [{"t": 0.5, "x": 1280.0, "y": 760.0, "ground_y": 760.0}]
        }
    }
    # Airborne ball flying past at t_mid = 1.0s: ground_y = 720.0 (further in background),
    # but altitude = 170px -> screen y = 550.0 (much higher than player's head at 760 - 135 = 625.0).
    ball_layer = {
        "name": "ball_flight",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 0.8,
        "t_end": 1.2,
        "anim": {
            "pos": [{"t": 0.8, "x": 1280.0, "y": 550.0, "ground_y": 720.0}]
        }
    }

    bg_ctx = {"view": "front_view"}
    res = _resolve_dynamic_ball_z_sorting([ball_layer], [obstacle_player], bg_ctx, duration_sec=6.0)

    assert len(res) == 1
    # Ball clears foreground obstacle player's head in front_view (by=550 < p_gy - 480*0.28 = 625.6) -> in front!
    assert res[0]["z"] > obstacle_player["z"]
    assert res[0]["z"] >= obstacle_player["z"] + 1.0

    # Counter-check: same ground_y=720, but waist-height ball (by=690 >= 625.6) stays occluded behind player!
    low_ball = {
        **ball_layer,
        "anim": {"pos": [{"t": 0.8, "x": 1280.0, "y": 690.0, "ground_y": 720.0}]},
    }
    res_low = _resolve_dynamic_ball_z_sorting([low_ball], [obstacle_player], bg_ctx, duration_sec=6.0)
    assert len(res_low) == 1
    assert res_low[0]["z"] < obstacle_player["z"]


def test_low_ball_occluded_by_foreground_obstacle():
    """
    Validates that a low ball / ground pass (by > p_gy - 135.0) is physically occluded
    by a foreground player who stands closer to the camera (p_gy > b_gy).
    The ball must be rendered BEHIND the obstacle player (z_ball < z_player).
    """
    obstacle_player = {
        "name": "player_defender_idle_00",
        "entity_id": "defender",
        "action_id": "idle",
        "view": "CAM_front",
        "z": 2380.0,
        "t_start": 0.5,
        "t_end": 1.5,
        "anim": {
            "pos": [{"t": 0.5, "x": 1280.0, "y": 760.0, "ground_y": 760.0}]
        }
    }
    # Low pass at t_mid = 1.0s: ground_y = 720.0, screen y = 710.0 (below player's head, at legs level)
    ball_layer = {
        "name": "ball_pass",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 0.8,
        "t_end": 1.2,
        "anim": {
            "pos": [{"t": 0.8, "x": 1280.0, "y": 710.0, "ground_y": 720.0}]
        }
    }

    bg_ctx = {"view": "front_view"}
    res = _resolve_dynamic_ball_z_sorting([ball_layer], [obstacle_player], bg_ctx, duration_sec=6.0)

    assert len(res) == 1
    # Ball must be strictly behind the foreground obstacle player
    assert res[0]["z"] < obstacle_player["z"]


def test_ambient_player_not_matched_as_carrier():
    """
    Validates that ambient background players from StatsBomb 360 are strictly
    excluded from being matched as the active ball carrier, even if nearby.
    """
    ambient_player = {
        "name": "player_ambient_sb360_attacker_2_idle_01",
        "entity_id": "player_ambient_sb360_attacker_2_idle_01",
        "action_id": "idle",
        "view": "CAM_front",
        "z": 2389.49,
        "t_start": 0.0,
        "t_end": 2.0,
        "anim": {
            "pos": [{"t": 0.0, "x": 1280.0, "y": 740.0, "ground_y": 740.0}]
        }
    }
    # Free-flying cross at t_mid = 1.0s: ball at (1300, 735), within 20px of ambient player
    ball_layer = {
        "name": "ball_cross",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 0.8,
        "t_end": 1.2,
        "anim": {
            "pos": [{"t": 0.8, "x": 1300.0, "y": 700.0, "ground_y": 730.0}]
        }
    }

    bg_ctx = {"view": "front_view"}
    res = _resolve_dynamic_ball_z_sorting([ball_layer], [ambient_player], bg_ctx, duration_sec=6.0)

    assert len(res) == 1
    # Ball should NOT adopt the ambient player's z (2389.49 + 2.0 = 2391.49)!
    # Instead it must use calculate_scene_depth(730.0) = 2000 + 730 * 0.5 = 2365.0
    assert res[0]["z"] == 2365.0
    assert res[0]["z"] != 2391.49


def test_side_view_ball_ground_depth_scaling():
    """
    Validates that in side_view, the ball uses the dynamic ground depth formula
    (3200 + ground_y * 0.1) and is properly rendered in front of a running carrier.
    """
    carrier = {
        "name": "player_vagnoman_fast_run_00",
        "entity_id": "vagnoman",
        "action_id": "fast_run",
        "view": "CAM_side",
        "z": 3279.17,
        "t_start": 0.0,
        "t_end": 0.97,
        "anim": {
            "pos": [{"t": 0.0, "x": 745.0, "y": 791.7, "ground_y": 791.7}]
        }
    }
    ball = {
        "name": "ball_0",
        "prop_id": "ball",
        "z": 3150.0,
        "t_start": 0.0,
        "t_end": 0.97,
        "anim": {
            "pos": [{"t": 0.0, "x": 748.0, "y": 790.0, "ground_y": 791.7}]
        }
    }

    bg_ctx = {"view": "side_view", "view_id": "side_view_home"}
    res = _resolve_dynamic_ball_z_sorting([ball], [carrier], bg_ctx, duration_sec=6.0)

    assert len(res) == 1
    # Ball must NOT be relegated to static 3150.0 behind the player!
    assert res[0]["z"] >= 3279.0
    # At carrier's feet in side_view, ball must be in front
    assert res[0]["z"] > carrier["z"]
    assert res[0]["z"] == round(carrier["z"] + 1.0, 2)


def test_ball_in_net_preserved_in_both_views():
    """Validates that a ball already inside the goal net retains its behind-net Z position."""
    ball_front = {
        "name": "ball_net_front",
        "prop_id": "ball",
        "z": 1900.0,
        "t_start": 2.3,
        "t_end": 6.0,
        "anim": {"pos": [{"t": 2.3, "x": 1250.0, "y": 680.0, "ground_y": 740.0}]}
    }
    ball_side = {
        "name": "ball_net_side",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 2.3,
        "t_end": 6.0,
        "anim": {"pos": [{"t": 2.3, "x": 380.0, "y": 880.0, "ground_y": 880.0}]}
    }

    res_f = _resolve_dynamic_ball_z_sorting([ball_front], [], {"view": "front_view"}, duration_sec=6.0)
    res_s = _resolve_dynamic_ball_z_sorting([ball_side], [], {"view": "side_view"}, duration_sec=6.0)

    assert res_f[0]["z"] == 1900.0
    assert res_s[0]["z"] == 2900.0


def test_close_range_cam_back_shot_ball_behind_shooter_in_front_view():
    """
    Paket A.2: In front_view, once a close-range shot has left the foot (t > t_shot)
    and moves away toward the goal behind a CAM_back shooter (b_gy < p_gy - 3.0),
    neither carrier-selection nor kicker-departure may force z_ball > z_shooter.
    Nor may a closer foreground defender pull a low driven shot in front via overhead check.
    """
    shooter_layer = {
        "name": "player_fuehrich_powershot_r_01",
        "entity_id": "player_fuehrich",
        "action_id": "powershot_r",
        "view": "CAM_back",
        "z": 2364.92,
        "t_start": 0.883,
        "t_end": 2.216,
        "anim": {
            "pos": [{"t": 0.883, "x": 1144.44, "y": 729.84, "ground_y": 729.84}]
        },
    }
    fg_defender = {
        "name": "player_ambient_sb360_defender_4_idle_00",
        "entity_id": "player_ambient_sb360_defender_4",
        "action_id": "idle",
        "view": "CAM_back",
        "z": 2401.8,
        "t_start": 0.0,
        "t_end": 6.0,
        "anim": {
            "pos": [{"t": 0.0, "x": 1135.67, "y": 803.61, "ground_y": 803.61}]
        },
    }
    ball_shot_layer = {
        "name": "ball_1283",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 1.283,
        "t_end": 1.783,
        "anim": {
            "pos": [
                {"t": 1.283, "x": 1161.72, "y": 711.18, "ground_y": 729.85},
                {"t": 1.533, "x": 1140.86, "y": 656.94, "ground_y": 707.92},
                {"t": 1.783, "x": 1120.0, "y": 686.0, "ground_y": 686.0},
            ]
        },
    }

    bg_ctx = {"view": "front_view", "view_id": "home_goal_view"}
    goal_event = {"is_goal": True, "t_shot": 1.283, "t_goal": 1.783}
    res = _resolve_dynamic_ball_z_sorting(
        [ball_shot_layer], [shooter_layer, fg_defender], bg_ctx, duration_sec=6.0, goal_event=goal_event
    )

    assert len(res) >= 1
    assert res[-1]["z"] < shooter_layer["z"], (
        f"Close-range shot moving behind CAM_back shooter must have z_ball < z_shooter, got {res[-1]['z']} vs {shooter_layer['z']}"
    )


def test_c13_goal_and_net_layers_sort_by_z_index_not_bg_bucket_0():
    """C-13: bg_goal_frame_*, bg_goal_mask_*, bg_net_* must sort strictly by z_index in bucket 2."""
    from engine.pipeline.timeline_to_composite import _layer_sort_key

    layers = [
        {"name": "player_front", "placement": {"z_index": 3290.0}},
        {"name": "bg_goal_frame_side_view", "placement": {"z_index": 2950.0}},
        {"name": "ball_in_net", "placement": {"z_index": 2900.0}},
        {"name": "bg_pitch_overlay_side_view", "placement": {"z_index": 5000.0}},
        {"name": "bg_net_static_side_view", "placement": {"z_index": 2940.0}},
        {"name": "contact_shadow_0", "placement": {"z_index": 3290.0}},
        {"name": "player_behind_post", "placement": {"z_index": 1580.0}},
        {"name": "gk_0", "placement": {"z_index": 3100.0}},
    ]
    ordered = [L["name"] for L in sorted(layers, key=_layer_sort_key)]
    assert ordered == [
        "bg_pitch_overlay_side_view",
        "contact_shadow_0",
        "player_behind_post",
        "ball_in_net",
        "bg_net_static_side_view",
        "bg_goal_frame_side_view",
        "gk_0",
        "player_front",
    ]


def test_split_player_layer_subrange_frame_start_gt_1(tmp_path: Path):
    """_split_player_layer must respect actual disk frame_start > 1 (pass_l 8..39, disappointed 48..70)."""
    from engine.pipeline.timeline_to_composite import _split_player_layer

    pass_dir = tmp_path / "pass_l" / "CAM_side_left"
    pass_dir.mkdir(parents=True)
    for i in range(8, 40):
        (pass_dir / f"{i:04d}.webp").write_bytes(b"RIFF")

    pass_layer = {
        "name": "p_pass_l",
        "action_id": "pass_l",
        "t_start": 1.0,
        "t_end": 2.1,
        "start_number": 8,
        "loop": False,
        "png": str(pass_dir / "%04d.webp").replace("\\", "/"),
        "placement": {"kind": "player_bg"},
        "anim": {"pos": [{"t": 1.0, "x": 800.0, "y": 850.0, "ground_y": 850.0}, {"t": 2.1, "x": 900.0, "y": 900.0, "ground_y": 900.0}]},
    }
    # dt1 = 0.9333s @ 30fps -> 28 frames -> 8 + 28 = 36 (must NOT be clamped to len=32!)
    _, sub2_pass = _split_player_layer(pass_layer, t_cross=1.9333, fps=30.0)
    assert sub2_pass["start_number"] == 36
    assert (pass_dir / f"{sub2_pass['start_number']:04d}.webp").exists()

    dis_dir = tmp_path / "disappointed" / "CAM_front"
    dis_dir.mkdir(parents=True)
    for i in range(48, 71):
        (dis_dir / f"{i:04d}.webp").write_bytes(b"RIFF")

    dis_layer = dict(
        pass_layer,
        name="p_disappointed",
        action_id="disappointed",
        start_number=48,
        png=str(dis_dir / "%04d.webp").replace("\\", "/"),
    )
    # dt1 = 0.3333s @ 30fps -> 10 frames -> 48 + 10 = 58 (must NOT be clamped to len=23!)
    _, sub2_dis = _split_player_layer(dis_layer, t_cross=1.3333, fps=30.0)
    assert sub2_dis["start_number"] == 58
    assert (dis_dir / f"{sub2_dis['start_number']:04d}.webp").exists()
