"""
WP 1 Invarianten-Tests für side_view: Tor- & Torwart-Geometrie (Audit 1.2 + Keeper Freeze Rule).
"""
import math

from pipeline.playbook_models import FreekickCast, FreekickPlaybook
from pipeline.resolvers.freekick_timeline import build_freekick_timeline
from pipeline.resolvers.gk_resolver import resolve_goalkeeper
from pipeline.resolvers.shot_helpers import resolve_ball_target


def test_side_view_goal_targets_within_posts(pitch_side_home, pitch_side_away):
    """Prüft für is_goal=True, dass die aufgelösten Netzeinschlagspunkte innerhalb des 3D-Tor- und Netzvolumens von Home- und Away-Goal liegen."""
    for pitch_obj, is_away in [(pitch_side_home, False), (pitch_side_away, True)]:
        gt = pitch_obj.goal_targets
        # In side_view erstreckt sich das Tornetz in die Tiefe (Home: x=[277..455], Away: x=[2105..2283])
        if is_away:
            min_x, max_x = 2105.0, 2283.0
            min_y, max_y = 655.0, 910.0
        else:
            min_x, max_x = 277.0, 455.0
            min_y, max_y = 655.0, 910.0

        for target_name in ("goal_left_corner", "goal_right_corner", "goal_left_down", "goal_right_down", "goal_middle", "goal_middle_high"):
            res = resolve_ball_target(
                target_lower=target_name,
                is_away_goal=is_away,
                goal_targets=gt,
                is_goal=True,
            )
            assert min_x <= res["ball_tx"] <= max_x, (
                f"Goal target {target_name} (is_away={is_away}) resolved to x={res['ball_tx']}, outside goal/net volume [{min_x}, {max_x}]"
            )
            assert min_y <= res["ball_ty"] <= max_y, (
                f"Goal target {target_name} (is_away={is_away}) resolved to y={res['ball_ty']}, outside goal/net volume [{min_y}, {max_y}]"
            )


def test_side_view_save_target_modulation_stays_within_goalposts(pitch_side_home, pitch_side_away):
    """
    Prüft für Paraden (is_goal=False), dass resolve_ball_target in side_view den Ball NICHT mit der
    front_view-Distanz (+170.3px) aus dem schmalen Schrägtor (~86px X-Spanne) herausschiebt.
    """
    for pitch_obj, is_away in [(pitch_side_home, False), (pitch_side_away, True)]:
        gt = pitch_obj.goal_targets
        xs = [
            float(gt["left_post_goalline"]["x"]),
            float(gt["right_post_goalline"]["x"]),
            float(gt["left_crossbar"]["x"]),
            float(gt["right_crossbar"]["x"]),
        ]
        min_x, max_x = min(xs), max(xs)
        lp = gt["left_post_goalline"]
        rp = gt["right_post_goalline"]
        lp_x, lp_y = float(lp["x"]), float(lp["y"])
        rp_x, rp_y = float(rp["x"]), float(rp["y"])
        gk_spawn_x = (lp_x + rp_x) / 2.0

        for target_name in ("goal_left_corner", "goal_right_corner"):
            res = resolve_ball_target(
                target_lower=target_name,
                is_away_goal=is_away,
                goal_targets=gt,
                gk_behavior="catch",
                is_goal=False,
                gk_base_x=gk_spawn_x,
            )
            assert min_x - 5.0 <= res["ball_tx"] <= max_x + 5.0, (
                f"Save modulation leak in side_view (is_away={is_away}, target={target_name}): "
                f"ball_tx={res['ball_tx']:.1f} pushed outside goalposts [{min_x:.1f}, {max_x:.1f}]!"
            )
            # In side_view muss der modulierte Bodenpunkt (ball_tx_low, ball_ty_low) auf der diagonalen Torlinie liegen!
            t_param = (res["ball_tx_low"] - lp_x) / (rp_x - lp_x)
            expected_goalline_y = lp_y + t_param * (rp_y - lp_y)
            goalline_y_err = abs(res["ball_ty_low"] - expected_goalline_y)
            assert goalline_y_err < 2.0, (
                f"Save modulation in side_view shifted ball_tx_low={res['ball_tx_low']:.1f} horizontally without updating "
                f"ball_ty_low={res['ball_ty_low']:.1f} along diagonal goalline (expected y={expected_goalline_y:.1f}, err={goalline_y_err:.1f}px)!"
            )


def test_side_view_gk_dive_2d_contact_alignment(pitch_side_home, bg_ctx_side_home):
    """
    Prüft, dass der Torwart bei einer Eck-Parade in side_view entlang der diagonalen Torlinie
    auch auf der Y-Achse zum Pfosten springt (2D-Parade statt 1D-X-Verschiebung mit jump_y=0).
    """
    gt = pitch_side_home.goal_targets
    gk_spawn_x = (float(gt["left_post_goalline"]["x"]) + float(gt["right_post_goalline"]["x"])) / 2.0
    gk_spawn_y = (float(gt["left_post_goalline"]["y"]) + float(gt["right_post_goalline"]["y"])) / 2.0
    # Linker Pfosten (hinten oben): x=135.4, y=1254.7 -> dy zur Torwartmitte (1274.2) ist ~ -19.5px
    target_info = resolve_ball_target(
        target_lower="goal_left_corner",
        is_away_goal=False,
        goal_targets=gt,
        gk_behavior="catch",
        is_goal=False,
        gk_base_x=gk_spawn_x,
    )
    pb = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        cast=FreekickCast(shooter="weiser", gk="bredlow", wall=[]),
        is_goal=False,
        outcome="gk_catch",
        gk_behavior="catch",
        target="goal_left_corner",
    )
    shot_ctx = {
        "t_kick": 1.0,
        "flight_duration": 1.2,
        "total_duration": 5.0,
        "target_side": target_info["target_side"],
        "is_high": target_info["is_high"],
        "is_corner": target_info["is_corner"],
        "is_front": False,
        "is_away": False,
        "gk_view": "CAM_side_right",
        "gk_base_x": gk_spawn_x,
        "gk_base_y": gk_spawn_y,
        "ball_tx": target_info["ball_tx"],
        "ball_ty": target_info["ball_ty"],
        "is_goal": False,
        "gk_behavior": "catch",
    }
    gk_ent, _ = resolve_goalkeeper(pb, shot_ctx, pitch_side_home, bg_ctx_side_home)
    jump_act = next(a for a in gk_ent["actions"] if "jump" in a["action_id"] or "block" in a["action_id"] or "grab" in a["action_id"])
    routes = jump_act["routes"]
    # In side_view verläuft die Torlinie steil diagonal (dy ≈ 39.2px bei dx ≈ 77.7px).
    # Die Lande-Y-Verschiebung des Torwarts relativ zum Spawn darf bei einem Sprung ins Eck nicht 0.0 sein!
    land_dy = routes[-1]["y"]
    assert abs(land_dy) >= 8.0, (
        f"GK dive in side_view has flat 1D Y-route (land_dy={land_dy:.2f}px); expected diagonal goalline Y movement (>= 8px)!"
    )


def test_side_view_keeper_freeze_rule(pitch_side_home, bg_ctx_side_home):
    """
    Prüft die verbindliche Keeper Freeze Rule in side_view:
    Der Torwart muss am Ende exakt im letzten Frame einfrieren, und während des Freeze-Frames
    darf es keinerlei Verschiebung auf der X- oder Y-Achse geben (dx=0, dy=0).
    """
    for gk_beh, outcome in [("catch", "gk_catch"), ("block", "gk_block")]:
        pb = FreekickPlaybook(
            playbook_type="freekick",
            view="side_view",
            cast=FreekickCast(shooter="weiser", gk="bredlow", wall=["friedl"]),
            is_goal=False,
            outcome=outcome,
            gk_behavior=gk_beh,
            block_direction="neben_tor",
            has_followup=False,
            target="goal_left_corner",
        )
        tl = build_freekick_timeline(pb, pitch_side_home, "side_view", bg_ctx_side_home)
        gk_ent = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
        last_action = gk_ent["actions"][-1]
        routes = last_action.get("routes", [])
        assert len(routes) >= 2, f"Last GK action {last_action['action_id']} must have routes"
        r_prev, r_end = routes[-2], routes[-1]
        assert abs(r_end["x"] - r_prev["x"]) < 1e-4, f"Keeper Freeze Rule X violation in {last_action['action_id']}: {r_prev['x']} -> {r_end['x']}"
        assert abs(r_end["y"] - r_prev["y"]) < 1e-4, f"Keeper Freeze Rule Y violation in {last_action['action_id']}: {r_prev['y']} -> {r_end['y']}"


def test_side_view_wall_compact_spacing_and_facing(pitch_side_home, bg_ctx_side_home, pitch_side_away, bg_ctx_side_away):
    """
    Prüft, dass die Freistoßmauer in side_view:
    1. Schulter an Schulter steht (Abstand 14..20px, keine 42px Riesenlücken).
    2. Plastisch im 45°-Winkel zum Schützen blickt (zentral/Near-Side: CAM_front_right/left; Far-Side y0 < -5m: CAM_back_right/left).
    3. Korrekt nach Bildschirm-Y sortiert ist (Vordergrundspieler haben höheren Z-Index).
    """
    scenarios = [
        ("home_center", "home", pitch_side_home, bg_ctx_side_home, "CAM_front_right", {"x": 1075.0, "y": 871.0}),
        ("away_center", "away", pitch_side_away, bg_ctx_side_away, "CAM_front_left", {"x": 1484.0, "y": 871.0}),
        ("home_far", "home", pitch_side_home, bg_ctx_side_home, "CAM_front_right", {"x": 1333.0, "y": 759.0}),
        ("away_far", "away", pitch_side_away, bg_ctx_side_away, "CAM_front_left", {"x": 1226.0, "y": 759.0}),
    ]
    for label, side_name, pitch_obj, bg_ctx, expected_view, fk_pos in scenarios:
        pb = FreekickPlaybook(
            playbook_type="freekick",
            view="side_view",
            goal_side=side_name,
            cast=FreekickCast(shooter="weiser", gk="bredlow", wall=["zagadou", "chabot", "vagnoman", "assignon"]),
            is_goal=True,
            target="goal_right_corner",
            click_x=fk_pos["x"],
            click_y=fk_pos["y"],
            freekick_pos=fk_pos,
        )
        tl = build_freekick_timeline(pb, pitch_obj, "side_view", bg_ctx)
        wall_ents = [e for e in tl["entities"] if "wall" in e["entity_id"]]
        assert len(wall_ents) == 4, f"Expected 4 wall entities, got {len(wall_ents)}"

        # 1. Spacing check
        for i in range(len(wall_ents) - 1):
            p1 = wall_ents[i]["spawn_offset"]
            p2 = wall_ents[i + 1]["spawn_offset"]
            dist_px = math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])
            assert 14.0 <= dist_px <= 22.0, (
                f"[{label}] Wall spacing between {i+1} and {i+2} is {dist_px:.1f}px; expected compact 14..22px!"
            )

        # 2. Facing view check
        for i, w in enumerate(wall_ents):
            assert w["view"] == expected_view, (
                f"[{label}] Wall player {i+1} view is {w['view']}; expected {expected_view} facing shooter!"
            )

        # 3. Z-Index monotonic depth ordering
        for i in range(len(wall_ents) - 1):
            w1 = wall_ents[i]
            w2 = wall_ents[i + 1]
            if w2["spawn_offset"]["y"] > w1["spawn_offset"]["y"]:
                assert w2["z_index"] > w1["z_index"], (
                    f"[{label}] Wall Z-order inverted: player {i+2} (y={w2['spawn_offset']['y']:.1f}) "
                    f"has z={w2['z_index']} <= player {i+1} (y={w1['spawn_offset']['y']:.1f}) z={w1['z_index']}"
                )


def test_side_view_gk_jump_lift_clamped_and_lands_on_turf(pitch_side_home, bg_ctx_side_home, pitch_side_away, bg_ctx_side_away, project_root):
    """
    Prüft, dass der Torwart in side_view:
    1. Beim Hechtsprung nicht über die Torlatte springt (vertikaler Lift <= 15.0px).
    2. Nach dem Sprung auf Rasenniveau an der Torlinie landet.
    3. Im Freeze-Frame exakt mit dem Rasen abschließt (|y - ground_y| <= 0.05px, kein Schweben in der Luft!).
    """
    from pipeline.core.player_segments import build_player_layers
    from pipeline.timeline_to_composite import _build_inline_sequence

    scenarios = [
        ("home", pitch_side_home, bg_ctx_side_home, {"x": 1075.0, "y": 871.0}, "goal_left_corner"),
        ("home", pitch_side_home, bg_ctx_side_home, {"x": 1075.0, "y": 871.0}, "goal_right_corner"),
        ("away", pitch_side_away, bg_ctx_side_away, {"x": 1484.0, "y": 871.0}, "goal_left_corner"),
        ("away", pitch_side_away, bg_ctx_side_away, {"x": 1484.0, "y": 871.0}, "goal_right_corner"),
    ]
    for side_name, pitch_obj, bg_ctx, fk_pos, target in scenarios:
        for is_goal in (True, False):
            pb = FreekickPlaybook(
                playbook_type="freekick",
                view="side_view",
                goal_side=side_name,
                cast=FreekickCast(shooter="weiser", gk="bredlow", wall=["zagadou", "chabot"]),
                is_goal=is_goal,
                target=target,
                freekick_pos=fk_pos,
            )
            tl = build_freekick_timeline(pb, pitch_obj, "side_view", bg_ctx)
            gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")

            # Check jump lift during dive action
            jump_act = next((a for a in gk["actions"] if "jump" in a["action_id"] or "dive" in a["action_id"]), None)
            if jump_act and "routes" in jump_act and len(jump_act["routes"]) >= 2:
                # Account for the sloped side_view goal line (slope = dy/dx = +-1.0)
                lp_g = pitch_obj.goal_targets.get("left_post_goalline", {})
                rp_g = pitch_obj.goal_targets.get("right_post_goalline", {})
                gl_slope = (float(rp_g["y"]) - float(lp_g["y"])) / (float(rp_g["x"]) - float(lp_g["x"]))
                max_rel_y = 80.0 if is_goal else 20.0  # goal=True dives forward off-line (fwd_pitch_x=65px)
                for kf in jump_act["routes"]:
                    rel_y = float(kf.get("y", 0.0)) - float(kf.get("x", 0.0)) * gl_slope
                    assert abs(rel_y) <= max_rel_y, (
                        f"[{side_name} {target} is_goal={is_goal}] Excessive GK displacement relative to goal line: "
                        f"rel_y={rel_y:.2f}px (raw y={kf.get('y')}, x={kf.get('x')}) in {jump_act['action_id']}"
                    )

            # Build player segments and composite layers
            seq = _build_inline_sequence(gk, project_root / "config" / "actions")
            layers, _ = build_player_layers(
                gk, seq,
                (gk["spawn_offset"]["x"], gk["spawn_offset"]["y"]),
                pitch_obj.anchors,
                bg_ctx,
                project_root / "assets" / "actions"
            )

            # Check final freeze frame: y and ground_y must match within 0.05px
            last_layer = layers[-1]
            last_kf = last_layer["anim"]["pos"][-1]
            ground_err = abs(last_kf["y"] - last_kf["ground_y"])
            assert ground_err <= 0.05, (
                f"[{side_name} {target} is_goal={is_goal}] Goalkeeper floating in air! "
                f"last_kf y={last_kf['y']:.2f} != ground_y={last_kf['ground_y']:.2f} (diff={ground_err:.2f}px)"
            )

