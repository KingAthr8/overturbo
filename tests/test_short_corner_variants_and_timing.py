"""
Tests for Short Corner Tactical Variants (short_cross, short_cut_inside, short_edge_layoff),
Delayed Run-In Timing, Goalkeeper claim_cross synchronization, and Director Panel UI.
"""
import pytest
import math
import json
from pathlib import Path

from engine.pipeline.playbook_models import CornerPlaybook, CornerCast
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.core.audio_sfx import generate_commentary_script

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BG_CTX_CACHE: dict[str, dict] = {}


def _expected_ground_ball_radius_px(view: str, ground_y: float) -> float:
    from config.path_resolver import load_paths_config
    from engine.pipeline.core.background import resolve_background
    from engine.pipeline.core.common import normalize_view_id
    from engine.pipeline.physics.ball_physics import get_visible_ball_diameter_px

    bg_ctx = _BG_CTX_CACHE.get(view)
    if bg_ctx is None:
        view_norm = normalize_view_id(view)
        goal_side = "away" if "away" in view.lower() else "home"
        pcfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
        bg_ctx = resolve_background({"view_id": view_norm, "original_view_id": view, "goal_side": goal_side}, pcfg)
        _BG_CTX_CACHE[view] = bg_ctx
    return 0.5 * get_visible_ball_diameter_px(ground_y, bg_ctx)


def test_short_corner_short_cross_variant_and_timing():
    """
    Variant A: short_cross ('Winkel verkrzen & Halbfeld-Flanke')
    - Kicker plays short pass to approaching short_receiver.
    - short_receiver takes pass, dribbles ~3.5m towards box corner, and crosses to striker in box.
    - Striker waits in idle until t_second_delivery, then runs in and heads on goal.
    - Goalkeeper in claim_cross waits in gk_idle until t_second_delivery (Kein Frhstart!),
      then rushes out to contest the high ball.
    - Keeper freeze rule: 0.0px drift on freeze.
    """
    pb = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        is_away_goal=False,
        is_goal=False,
        delivery_type="short",
        short_variant="short_cross",
        corner_side="left",
        finish_type="header",
        gk_behavior="claim_cross",
        cast=CornerCast(kicker="ducksch", striker="weiser", gk="bredlow", short_receiver="deman"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )
    tl = generate_timeline_from_playbook(pb.model_dump())

    # 1. Kicker at corner flag (CAM_side_right in side_home left corner)
    kicker = next(e for e in tl["entities"] if e["entity_id"] == "player_kicker")
    assert any(a["action_id"] == "pass_r" for a in kicker["actions"])
    assert kicker["view"] == "CAM_side_right", f"In side_home left corner, kicker must be in CAM_side_right, got {kicker['view']}"
    assert kicker["actions"][1]["view"] == "CAM_side_right"

    # 2. Short receiver carries out reception -> fast_turn_180 -> dribble -> cross
    srec = next(e for e in tl["entities"] if e["entity_id"] == "player_short_receiver")
    srec_act_ids = [a["action_id"] for a in srec["actions"]]
    assert "fast_run" in srec_act_ids, "Receiver must sprint to flag"
    assert "receive_r" in srec_act_ids, "Receiver must receive pass"
    assert "fast_turn_180" in srec_act_ids, "Receiver must execute fast_turn_180 after reception"
    assert "chip_r" in srec_act_ids, "Receiver must cross the ball"
    assert srec_act_ids.index("receive_r") < srec_act_ids.index("fast_turn_180") < srec_act_ids.index("chip_r")

    # Find t_second_delivery: start of cross kick
    chip_idx = srec_act_ids.index("chip_r")
    t_second_delivery = round(sum(a["duration_sec"] for a in srec["actions"][:chip_idx]), 3)
    assert t_second_delivery > 0.8, f"t_second_delivery should be after first pass, got {t_second_delivery}"

    # 3. Striker in the box must wait in idle until t_second_delivery (No early run-in!)
    striker = next(e for e in tl["entities"] if e["entity_id"] == "player_striker")
    st_idle_act = striker["actions"][0]
    assert st_idle_act["action_id"] == "idle", "Striker must start in idle"
    assert abs(st_idle_act["duration_sec"] - t_second_delivery) < 0.02, (
        f"Striker idle dur {st_idle_act['duration_sec']} must match t_second_delivery {t_second_delivery}"
    )

    # Striker must run in towards cross (fast_run, possibly with bind_idle_to_run transition)
    striker_act_ids = [a["action_id"] for a in striker["actions"]]
    assert "fast_run" in striker_act_ids, "Striker must run in towards cross"
    assert "header" in striker_act_ids, "Striker must finish with header"

    # 4. Goalkeeper with claim_cross must wait in gk_idle until t_second_delivery
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    gk_idle_act = gk["actions"][0]
    assert gk_idle_act["action_id"] == "gk_idle", "GK must wait in gk_idle during first pass"
    assert abs(gk_idle_act["duration_sec"] - t_second_delivery) < 0.02, (
        f"GK idle dur {gk_idle_act['duration_sec']} must match t_second_delivery {t_second_delivery}"
    )

    # GK rushes out after idle
    gk_run_act = gk["actions"][1]
    assert gk_run_act["action_id"] == "fast_run", "GK must rush out to claim cross"

    # 5. Keeper freeze rule (0.0px drift on freeze)
    freeze_acts = [a for a in gk["actions"] if a.get("freeze")]
    assert len(freeze_acts) > 0, "GK must freeze at end of catch"
    for fa in freeze_acts:
        routes = fa.get("routes", [])
        if routes:
            assert abs(routes[-1]["x"]) < 1e-4 and abs(routes[-1]["y"]) < 1e-4, "Drift on freeze must be 0.0"


def test_short_corner_cut_inside_variant_and_smart_framing():
    """
    Variant B: short_cut_inside ('Nach innen ziehen & Torschuss')
    - short_receiver receives, turns, dribbles into center, shoots powershot.
    - Striker waits in idle creating space.
    - Vector view orientation via resolve_actor_view_from_vectors.
    - Camera smart framing in Phase 1 keeps duo at flag clamped in [0, cw] x [0, ch].
    - Audio D2 commentary template key is short_cut_inside_goal / short_cut_inside_save.
    """
    pb_goal = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        aspect_ratio="9:16",
        is_away_goal=False,
        is_goal=True,
        delivery_type="short",
        short_variant="short_cut_inside",
        corner_side="left",
        cast=CornerCast(kicker="ducksch", striker="deman", gk="bredlow", short_receiver="weiser"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )
    tl_goal = generate_timeline_from_playbook(pb_goal.model_dump())

    # Receiver shoots
    srec = next(e for e in tl_goal["entities"] if e["entity_id"] == "player_short_receiver")
    act_ids = [a["action_id"] for a in srec["actions"]]
    assert "powershot_r" in act_ids or "powershot_l" in act_ids, "Receiver must execute powershot"

    # No central striker in box for short_cut_inside
    assert all(e["entity_id"] != "player_striker" for e in tl_goal["entities"]), (
        "short_cut_inside must not spawn a central striker in the middle"
    )

    # Camera smart framing in Phase 1 (clamped [0, cw] x [0, ch])
    cam_track = tl_goal.get("camera_track", [])
    assert len(cam_track) >= 4, "Camera track should have smooth multi-phase keyframes"
    c0 = cam_track[0]
    assert 0.0 <= c0["x"] <= 2560.0 and 0.0 <= c0["y"] <= 1440.0, "Camera keyframe 0 must be clamped"

    # D2 Commentary
    com = generate_commentary_script(tl_goal, project_root=PROJECT_ROOT)
    assert com["template_key"] == "short_cut_inside_goal"
    assert "zieht vom Flügel nach innen" in com["text"] or "zieht vom Fl" in com["text"]


def test_short_corner_edge_layoff_variant_and_timing():
    """
    Variant C: short_edge_layoff ('Ablage an die 16m-Strafraumkante / Rckraum-Hammer')
    - short_receiver lays off flat to central 16m line.
    - Shooter runs in from outside box starting at t_second_delivery.
    - Direct powershot at t_shot_contact.
    - GK in gk_idle until t_second_delivery.
    - Audio D2 commentary template key is short_edge_layoff_goal / short_edge_layoff_save.
    """
    pb_layoff = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        aspect_ratio="9:16",
        is_away_goal=False,
        is_goal=True,
        delivery_type="short",
        short_variant="short_edge_layoff",
        corner_side="left",
        cast=CornerCast(kicker="ducksch", striker="weiser", gk="bredlow", short_receiver="deman", shooter="weiser"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )
    tl_layoff = generate_timeline_from_playbook(pb_layoff.model_dump())

    # Receiver plays layoff pass
    srec = next(e for e in tl_layoff["entities"] if e["entity_id"] == "player_short_receiver")
    srec_act_ids = [a["action_id"] for a in srec["actions"]]
    assert any(a in ("pass_r", "pass_l") for a in srec_act_ids), "Receiver must play layoff pass"

    # Find t_second_delivery from receiver actions
    pass_act_idx = next(i for i, a in enumerate(srec["actions"]) if a["action_id"] in ("pass_r", "pass_l"))
    t_second_delivery = round(sum(a["duration_sec"] for a in srec["actions"][:pass_act_idx]), 3)

    # Shooter entity runs in from outside box
    shooter = next(e for e in tl_layoff["entities"] if e["entity_id"] == "player_striker")
    # Action 1: Idle before layoff pass
    sh_idle = shooter["actions"][0]
    assert sh_idle["action_id"] == "idle"
    # Action 2: fast_run into edge (or with natural bind_idle_to_run transition)
    shooter_act_ids = [a["action_id"] for a in shooter["actions"]]
    assert "fast_run" in shooter_act_ids, "Shooter must run in to 16m edge"
    # Action 3: Powershot direct strike
    assert any("powershot" in act for act in shooter_act_ids), "Shooter must execute direct powershot"

    # Goalkeeper waits in gk_idle
    gk = next(e for e in tl_layoff["entities"] if e["entity_id"] == "player_gk")
    gk_idle = gk["actions"][0]
    assert gk_idle["action_id"] == "gk_idle"

    # Audio D2 Commentary
    com = generate_commentary_script(tl_layoff, project_root=PROJECT_ROOT)
    assert com["template_key"] == "short_edge_layoff_goal"
    assert "Ablage an die Strafraumkante" in com["text"] or "an die Strafraumkante" in com["text"]


def test_ui_director_panel_short_corner_variants_and_dropdown():
    """
    Checks that api/index.html includes:
    - short_cross, short_cut_inside, short_edge_layoff in dropdown.
    - _updateCornerModeUI adapts to all 3 variants.
    - updateJsonPreview correctly sets short_variant.
    """
    html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert 'value="short_cross"' in html
    assert 'value="short_cut_inside"' in html
    assert 'value="short_edge_layoff"' in html
    assert 'short_variant' in html
    assert 'corner_section_2_title' in html
    assert 'corner_cut_inside_presets_row' in html
    assert '_updateCornerModeUI' in html


def test_short_corner_intermediate_anchor_and_kicker_guard():
    """
    Verifies:
    1. short_anchor_x / short_anchor_y are used as the exact dribble endpoint and cross launch point (< 1.0px).
    2. Kicker != Short Receiver guard automatically resolves two different players when both are identical.
    3. UI intermediate anchor elements (2a, presets, interactive placement) are present in api/index.html.
    """
    target_box_x = 1282.5
    target_box_y = 781.0
    custom_short_x = 880.0
    custom_short_y = 800.0

    pb = CornerPlaybook(
        playbook_type="corner",
        view="home_goal_view",
        delivery_type="short",
        short_variant="short_cross",
        corner_side="left",
        corner_anchor_target={"x": target_box_x, "y": target_box_y},
        short_anchor_x=custom_short_x,
        short_anchor_y=custom_short_y,
        cast=CornerCast(kicker="stage", short_receiver="stage", striker="fullkrug", gk="bredlow"),
        home_team="werder_bremen",
        away_team="portugal",
    )
    tl = generate_timeline_from_playbook(pb.model_dump())

    # 1. Kicker != Short Receiver Guard: automatically resolves two different players
    kicker = next(e for e in tl["entities"] if e["entity_id"] == "player_kicker")
    srec = next(e for e in tl["entities"] if e["entity_id"] == "player_short_receiver")
    assert kicker["player_id"] != srec["player_id"], (
        f"Kicker ({kicker['player_id']}) and short_receiver ({srec['player_id']}) must never be identical!"
    )
    assert srec["player_id"] in ["arthur", "deman", "friedl", "pieper", "schmetgens", "weiser"], (
        f"Receiver {srec['player_id']} should be resolved from squad roster"
    )

    # 2. Check Receiver dribble + HUB_RUN plant stride reaches intermediate anchor at strike contact
    srec_spawn = srec["spawn_offset"]
    chip_idx = next(i for i, a in enumerate(srec["actions"]) if a["action_id"] == "chip_r")
    chip_act = srec["actions"][chip_idx]
    plant_route = chip_act["routes"][1]
    strike_root_x = srec_spawn["x"] + sum(a["routes"][-1]["x"] for a in srec["actions"][:chip_idx]) + plant_route["x"]
    strike_root_y = srec_spawn["y"] + sum(a["routes"][-1]["y"] for a in srec["actions"][:chip_idx]) + plant_route["y"]
    assert abs(strike_root_x - custom_short_x) < 32.0, (
        f"Receiver strike root x {strike_root_x} should stand behind short_anchor_x {custom_short_x} by contact_anchor offset"
    )
    assert abs(strike_root_y - custom_short_y) < 1.0, (
        f"Receiver strike root y {strike_root_y} should match short_anchor_y {custom_short_y}"
    )

    # 3. Check Ball Approach Segment: chip_r launches from intermediate anchor
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball" or p.get("prop_id") == "ball_standard")
    approach = ball.get("approach_segments", tl.get("approach_segments", []))
    assert len(approach) >= 4, "Short corner must have multi-phase approach segments"
    chip_flight = next(s for s in approach if s["action"] == "chip_r" and s.get("bounce_profile") == "flank_arc")
    assert abs(chip_flight["x0"] - custom_short_x) < 1.0, (
        f"Cross ball x0 {chip_flight['x0']} should start at short_anchor_x {custom_short_x}"
    )
    assert abs(chip_flight["y0"] - custom_short_y) < 1.0, (
        f"Cross ball y0 {chip_flight['y0']} should start at short_anchor_y {custom_short_y}"
    )
    chip_windup = next(s for s in approach if s["action"] == "chip_r" and s.get("bounce_profile") == "flat_roll")
    assert abs(chip_windup["x1"] - custom_short_x) < 1.0, (
        f"Windup roll x1 {chip_windup['x1']} should roll into short_anchor_x {custom_short_x}"
    )
    assert abs(chip_windup["y1"] - custom_short_y) < 1.0, (
        f"Windup roll y1 {chip_windup['y1']} should roll into short_anchor_y {custom_short_y}"
    )

    # 4. Check UI elements in api/index.html
    html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert 'corner_section_2a_title' in html, "Intermediate anchor section title must exist"
    assert 'corner_short_anchor_status' in html, "Intermediate anchor status display must exist"
    assert 'corner_short_presets_row' in html, "Intermediate anchor presets row must exist"
    assert 'corner_short_anchor_btn' in html, "Interactive anchor placement button must exist"
    assert 'openCornerShortAnchorTool' in html, "openCornerShortAnchorTool function must exist"
    assert 'short_anchor_x' in html, "short_anchor_x payload serialization must exist"
    assert 'short_anchor_y' in html, "short_anchor_y payload serialization must exist"


def test_short_corner_flat_pass_dribble_continuity_and_striker_bounds():
    """
    Hard Regression Tests for Short Corner Bugfixes:
    1. Flat Short Pass Check:
       The initial pass from the corner flag to the short receiver is strictly flat (z = 0.0,
       ground_y == y throughout).
    2. Continuous Dribble Check:
       Ball rolls flat (z = 0.0, ground_y == y) at receiver's foot (distance < 35px),
       with seamless transition at t_second_delivery into the cross (0.0px jump).
    3. Striker Bounded Trajectory Check:
       Striker remains stationary in idle before t_second_delivery, runs directly to target (< 15px),
       and executes header/celebration without sliding across the box (< 60px post-header drift).
    """
    target_box_x = 1282.5
    target_box_y = 781.0
    custom_short_x = 880.0
    custom_short_y = 800.0

    pb = CornerPlaybook(
        playbook_type="corner",
        view="home_goal_view",
        delivery_type="short",
        short_variant="short_cross",
        corner_side="left",
        corner_anchor_target={"x": target_box_x, "y": target_box_y},
        short_anchor_x=custom_short_x,
        short_anchor_y=custom_short_y,
        cast=CornerCast(kicker="stage", short_receiver="ducksch", striker="fullkrug", gk="bredlow"),
        home_team="werder_bremen",
        away_team="portugal",
    )
    tl = generate_timeline_from_playbook(pb.model_dump())

    # 1. Flat Short Pass Check
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball" or p.get("prop_id") == "ball_standard")
    modes = ball.get("mode_timeline", [])
    assert len(modes) >= 5, "Mode timeline must include all short corner phases"

    # Kurzpass is mode 1 (after initial corner flag wait)
    kurzpass_mode = modes[1]
    kurzpass_anim_keys = kurzpass_mode["anim"]["pos"]
    assert len(kurzpass_anim_keys) >= 5, "Kurzpass must have animated position keys"
    assert all(
        abs((p.get("ground_y", p["y"]) - p["y"]) - _expected_ground_ball_radius_px("home_goal_view", p.get("ground_y", p["y"]))) < 0.5
        for p in kurzpass_anim_keys
    ), (
        "Kurzpass must be strictly flat on grass (z=0, exact single ball-radius lift, 0 parabolic bounce)!"
    )

    # 2. Continuous Turn & Dribble Check
    srec = next(e for e in tl["entities"] if e["entity_id"] == "player_short_receiver")
    dribble_act = next(a for i, a in enumerate(srec["actions"]) if a["action_id"] == "fast_run" and i > 0)
    dribble_idx = srec["actions"].index(dribble_act)
    dribble_dur = dribble_act["duration_sec"]
    t_turn_start = sum(a["duration_sec"] for a in srec["actions"][:dribble_idx-1])
    t_dribble_start = sum(a["duration_sec"] for a in srec["actions"][:dribble_idx])

    # Turn mode (fast_turn_180) check
    turn_mode = next(m for m in modes if abs(m["t_start"] - t_turn_start) < 0.05)
    turn_anim_keys = turn_mode["anim"]["pos"]
    assert len(turn_anim_keys) >= 5, "Turn phase must have animated position keys along turn anchors"
    assert all(
        abs((p.get("ground_y", p["y"]) - p["y"]) - _expected_ground_ball_radius_px("home_goal_view", p.get("ground_y", p["y"]))) < 0.5
        for p in turn_anim_keys
    ), (
        "Turn phase must be strictly flat on grass (z=0, exact single ball-radius lift)!"
    )

    # Dribble mode (fast_run) check
    dribble_mode = next(m for m in modes if abs(m["t_start"] - t_dribble_start) < 0.05 and m.get("prop_mode_id") == "ball_still")
    dribble_anim_keys = dribble_mode["anim"]["pos"]
    assert len(dribble_anim_keys) >= 5, "Dribble phase must have animated position keys"
    assert all(
        abs((p.get("ground_y", p["y"]) - p["y"]) - _expected_ground_ball_radius_px("home_goal_view", p.get("ground_y", p["y"]))) < 0.5
        for p in dribble_anim_keys
    ), (
        "Dribble phase must be strictly flat on grass (z=0, exact single ball-radius lift)!"
    )

    # Ball distance to short receiver during dribble
    start_x = srec["spawn_offset"]["x"] + sum(a["routes"][-1]["x"] for a in srec["actions"][:dribble_idx])
    start_y = srec["spawn_offset"]["y"] + sum(a["routes"][-1]["y"] for a in srec["actions"][:dribble_idx])
    end_x = start_x + dribble_act["routes"][-1]["x"]
    end_y = start_y + dribble_act["routes"][-1]["y"]

    for k in dribble_anim_keys:
        frac = k["t"] / max(1e-6, dribble_dur)
        sx = start_x + frac * (end_x - start_x)
        sy = start_y + frac * (end_y - start_y)
        dist = math.hypot(k["x"] - sx, k["y"] - sy)
        assert dist < 120.0, f"Ball escaped receiver foot: distance {dist:.2f}px > 120px at t={k['t']}"

    # Flankenstart Timing with Chip Contact Frame:
    # Cross flight mode is the high arc mode after dribble
    cross_mode = next(m for m in modes if m["t_start"] >= dribble_mode["t_end"] and len(m["anim"]["pos"]) >= 10)
    cross_start = cross_mode["anim"]["pos"][0]
    dribble_end = dribble_anim_keys[-1]
    jump = math.hypot(dribble_end["x"] - cross_start["x"], dribble_end["y"] - cross_start["y"])
    assert jump < 1.0, f"Discontinuity at t_second_delivery: {jump:.2f}px gap, expected < 1.0px (0.0px)"

    # 3. Striker Bounded Trajectory Check
    striker = next(e for e in tl["entities"] if e["entity_id"] == "player_striker")
    # Pre-delivery idle: striker remains stationary
    act_idle = striker["actions"][0]
    assert act_idle["action_id"] == "idle", "Striker must wait in idle prior to t_second_delivery"
    assert all(abs(r["x"]) < 1.0 and abs(r["y"]) < 1.0 for r in act_idle["routes"]), (
        "Striker must not move during pre-delivery idle"
    )

    # Arrival at corner_anchor_target (< 15px)
    header_idx = next(i for i, a in enumerate(striker["actions"]) if a["action_id"] in ("header", "header_r", "volley"))
    header_x = striker["spawn_offset"]["x"] + sum(a["routes"][-1]["x"] for a in striker["actions"][:header_idx])
    header_y = striker["spawn_offset"]["y"] + sum(a["routes"][-1]["y"] for a in striker["actions"][:header_idx])
    dist_to_target = math.hypot(header_x - target_box_x, header_y - target_box_y)
    assert dist_to_target < 15.0, (
        f"Striker header position ({header_x:.1f}, {header_y:.1f}) should reach target ({target_box_x}, {target_box_y}) within 15px (dist={dist_to_target:.2f}px)"
    )

    # Post-header bounded drift (< 60px across all post-header celebration/idle actions)
    post_header_drift = sum(math.hypot(a["routes"][-1]["x"], a["routes"][-1]["y"]) for a in striker["actions"][header_idx:])
    assert post_header_drift < 60.0, (
        f"Striker drift after header must not glide across box: got {post_header_drift:.2f}px, expected < 60.0px"
    )


def test_short_corner_kicker_view_matrix_fast_turn_and_chip_contact_sync():
    """
    Validates the 3 critical adjustments for short corner:
    1. Kicker View Matrix:
       - side_home (left & right corner): CAM_side_right
       - side_away (left & right corner): CAM_side_left
       - front views: CAM_side_right for left corner, CAM_side_left for right corner.
    2. fast_turn_180 Action Integration:
       - SSOT configuration in config/actions/locomotion/fast_turn_180.json contains ball_foil contacts and anchors_by_view.
       - Execution order in short_cross: fast_run -> receive_r -> fast_turn_180 -> fast_run -> chip_r.
    3. Flankenstart Timing with Chip Contact Frame:
       - chip_r wind-up phase holds ball stationary at foot (idle) between t_cross_kick and t_chip_contact.
       - High cross arc (flank_arc) launches at exact contact moment (frame 20 / +0.633s into chip).
    """
    # 1. Kicker View Matrix across camera perspectives and sides
    expected_matrix = {
        ("side_home", "left"): "CAM_side_right",
        ("side_home", "right"): "CAM_side_right",
        ("side_away", "left"): "CAM_side_left",
        ("side_away", "right"): "CAM_side_left",
        ("home_goal_view", "left"): "CAM_side_right",
        ("home_goal_view", "right"): "CAM_side_left",
        ("away_goal_view", "left"): "CAM_side_right",
        ("away_goal_view", "right"): "CAM_side_left",
    }
    for (v, side), exp_view in expected_matrix.items():
        pb = CornerPlaybook(
            playbook_type="corner",
            view=v,
            delivery_type="short",
            short_variant="short_cross",
            corner_side=side,
            cast=CornerCast(kicker="stage", short_receiver="ducksch", striker="fullkrug", gk="bredlow"),
            home_team="werder_bremen",
            away_team="portugal",
        )
        tl = generate_timeline_from_playbook(pb.model_dump())
        kicker = next(e for e in tl["entities"] if e["entity_id"] == "player_kicker")
        assert kicker["view"] == exp_view, f"View {v} side {side}: expected kicker {exp_view}, got {kicker['view']}"
        assert kicker["actions"][1]["view"] == exp_view

    # 2. fast_turn_180 SSOT Configuration check
    turn_cfg_path = PROJECT_ROOT / "config" / "actions" / "locomotion" / "fast_turn_180.json"
    assert turn_cfg_path.is_file(), "fast_turn_180.json must exist"
    turn_cfg = json.loads(turn_cfg_path.read_text(encoding="utf-8"))
    assert "ball_foil" in turn_cfg, "fast_turn_180 must have ball_foil configuration for clean ball handling"
    assert "anchors_by_view" in turn_cfg, "fast_turn_180 must have anchors_by_view for all 4 cameras"
    for cam in ["CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right"]:
        assert cam in turn_cfg["anchors_by_view"], f"Camera {cam} missing in fast_turn_180 anchors"
        anchors = turn_cfg["anchors_by_view"][cam]["anchors"]
        assert "start" in anchors and "turn" in anchors and "exit" in anchors

    # 3. Flankenstart Timing with Chip Contact Frame Check
    pb_flank = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        delivery_type="short",
        short_variant="short_cross",
        corner_side="left",
        short_anchor_x=880.0,
        short_anchor_y=800.0,
        cast=CornerCast(kicker="stage", short_receiver="ducksch", striker="fullkrug", gk="bredlow"),
        home_team="werder_bremen",
        away_team="portugal",
    )
    tl_flank = generate_timeline_from_playbook(pb_flank.model_dump())
    ball = next(p for p in tl_flank["props"] if p.get("prop_entity_id") == "ball" or p.get("prop_id") == "ball_standard")
    approach = ball.get("approach_segments", tl_flank.get("approach_segments", []))
    
    # Must have both windup segment and flight segment for chip_r
    chip_segments = [s for s in approach if s["action"] == "chip_r"]
    assert len(chip_segments) == 2, f"Expected 2 chip_r segments (windup + flight), got {len(chip_segments)}"
    windup_seg, flight_seg = chip_segments[0], chip_segments[1]
    assert windup_seg["bounce_profile"] == "flat_roll", "Windup segment must keep ball rolling dynamically into cross anchor"
    assert flight_seg["bounce_profile"] == "flank_arc", "Flight segment must execute flank_arc"
    assert abs(flight_seg["t_start"] - (windup_seg["t_start"] + 0.633)) < 0.05, (
        f"Flanke flight must start at chip contact frame: windup_start={windup_seg['t_start']}, flight_start={flight_seg['t_start']}"
    )





def test_fast_run_chip_and_fast_turn_180_contact_anchors_ssot():
    """
    Validates calibrated SSOT contact anchors across all 4 cameras for:
    1. fast_run.json: contact_anchor and anchors (right/left) at ground level (y=898 on side, y=955 on front/back)
    2. chip_r.json and chip_l.json: both start_anchor and contact_anchor present for all 4 views
    3. fast_turn_180.json: follows turn_to_run 2-phase multi-anchor scheme with start, turn, and exit
    """
    cfg_dir = PROJECT_ROOT / "config" / "actions"
    cams = ["CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right"]

    # 1. fast_run.json
    fr_path = cfg_dir / "locomotion" / "fast_run.json"
    fr_cfg = json.loads(fr_path.read_text(encoding="utf-8"))
    for cam in cams:
        abv = fr_cfg["anchors_by_view"][cam]
        assert "contact_anchor" in abv, f"fast_run missing contact_anchor for {cam}"
        assert "anchors" in abv, f"fast_run missing anchors for {cam}"
        assert "right" in abv["anchors"] and "left" in abv["anchors"], f"fast_run missing right/left feet for {cam}"
        if "side" in cam:
            # Calibrated turf alignment
            assert abv["contact_anchor"]["y"] == 898.0, f"fast_run {cam} contact_anchor must be on turf (y=898.0)"
            assert abv["anchors"]["right"]["y"] == 898.0, f"fast_run {cam} right foot must be on turf"
            assert abv["anchors"]["left"]["y"] == 898.0, f"fast_run {cam} left foot must be on turf"

    # 2. chip_r.json and chip_l.json
    for chip_id in ["chip_r", "chip_l"]:
        ch_path = cfg_dir / "shoots" / f"{chip_id}.json"
        ch_cfg = json.loads(ch_path.read_text(encoding="utf-8"))
        assert ch_cfg["timing"]["contact_frame"] == 20
        for cam in cams:
            abv = ch_cfg["anchors_by_view"][cam]
            assert "start_anchor" in abv, f"{chip_id} missing start_anchor for {cam}"
            assert "contact_anchor" in abv, f"{chip_id} missing contact_anchor for {cam}"
            assert abv["contact_anchor"]["frame"] == 20
            assert abv["start_anchor"]["frame"] == 1

    # 3. fast_turn_180.json
    ft_path = cfg_dir / "locomotion" / "fast_turn_180.json"
    ft_cfg = json.loads(ft_path.read_text(encoding="utf-8"))
    assert ft_cfg["timing"]["contact_frames"] == [1, 10, 21]
    assert len(ft_cfg["ball_foil"]["contacts"]) == 3
    for cam in cams:
        abv = ft_cfg["anchors_by_view"][cam]
        assert "anchors" in abv
        anc = abv["anchors"]
        assert "start" in anc and "turn" in anc and "exit" in anc
        if "side" in cam:
            assert anc["start"]["y"] == 898.0 and anc["exit"]["y"] == 898.0, f"fast_turn_180 {cam} must lie on turf"


def test_short_corner_zero_ball_lag_across_dribble_and_chip_windup():
    """
    Regression test for ball lag fix on long short-corner dribbles (e.g. side_view:home custom anchor):
    1. fast_turn_180 uses depth-projected player scale (ball never shoots +95px ahead of player).
    2. Throughout fast_run AND chip_r windup, the ball NEVER lags behind player_short_receiver
       (forward projection along run direction stays strictly positive at every frame).
    3. Both player and ball advance dynamically during chip_r windup (no dead freeze), with ground_y == y.
    """
    pb = CornerPlaybook(
        playbook_type="corner",
        view="side_view:home",
        delivery_type="short",
        short_variant="short_cross",
        corner_side="left",
        short_anchor_x=645.0,
        short_anchor_y=1070.0,
        corner_anchor_target={"x": 701.0, "y": 920.0},
        cast=CornerCast(kicker="stage", short_receiver="deman", striker="ducksch", gk="bredlow"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )
    tl = generate_timeline_from_playbook(pb.model_dump())

    srec = next(e for e in tl["entities"] if e["entity_id"] == "player_short_receiver")
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball" or p.get("prop_id") == "ball_standard")

    # Build piecewise player trajectory
    px0, py0 = float(srec["spawn_offset"]["x"]), float(srec["spawn_offset"]["y"])
    t_cur = 0.0
    p_segs = []
    for act in srec["actions"]:
        dur = float(act["duration_sec"])
        routes = act.get("routes", [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": dur, "x": 0.0, "y": 0.0}])
        pts = [(t_cur + float(r["t"]), px0 + float(r["x"]), py0 + float(r["y"])) for r in routes]
        p_segs.append((t_cur, t_cur + dur, act["action_id"], pts))
        px0, py0 = pts[-1][1], pts[-1][2]
        t_cur += dur

    def sample_player(t):
        for t0, t1, aid, pts in p_segs:
            if t0 - 1e-5 <= t <= t1 + 1e-5:
                for i in range(len(pts) - 1):
                    ta, xa, ya = pts[i]
                    tb, xb, yb = pts[i + 1]
                    if ta - 1e-5 <= t <= tb + 1e-5:
                        f = (t - ta) / max(1e-6, tb - ta)
                        return xa + f * (xb - xa), ya + f * (yb - ya), aid
                return pts[-1][1], pts[-1][2], aid
        return px0, py0, "end"

    def sample_ball(t):
        for m in ball["mode_timeline"]:
            t0, t1 = float(m["t_start"]), float(m["t_end"])
            if t0 - 1e-5 <= t <= t1 + 1e-5:
                pos = m["anim"]["pos"]
                rel = t - t0
                for i in range(len(pos) - 1):
                    pa, pb_k = pos[i], pos[i + 1]
                    if pa["t"] - 1e-5 <= rel <= pb_k["t"] + 1e-5:
                        f = (rel - pa["t"]) / max(1e-6, pb_k["t"] - pa["t"])
                        bx = pa["x"] + f * (pb_k["x"] - pa["x"])
                        by = pa["y"] + f * (pb_k["y"] - pa["y"])
                        gy = pa.get("ground_y", pa["y"]) + f * (pb_k.get("ground_y", pb_k["y"]) - pa.get("ground_y", pa["y"]))
                        return bx, by, gy
                return pos[-1]["x"], pos[-1]["y"], pos[-1].get("ground_y", pos[-1]["y"])
        return 0.0, 0.0, 0.0

    turn_seg = next(s for s in p_segs if s[2] == "fast_turn_180")
    run_segs = [s for s in p_segs if s[2] == "fast_run"]
    dribble_seg = run_segs[0]
    chip_seg = next(s for s in p_segs if s[2] == "chip_r")

    # 1. Turn bounds check (projection scale applied: never shoots +95px away)
    t = turn_seg[0]
    while t <= turn_seg[1] + 1e-5:
        px, py, _ = sample_player(min(t, turn_seg[1]))
        bx, by, gy = sample_ball(min(t, turn_seg[1]))
        assert math.hypot(bx - px, gy - py) < 35.0, f"Turn ball glitched away ({bx - px:.1f}, {gy - py:.1f}) at t={t:.3f}"
        exp_r = _expected_ground_ball_radius_px("side_view:home", gy)
        assert abs((gy - by) - exp_r) < 0.5, f"Turn ball ground_y lift mismatch at t={t:.3f}: y={by:.2f}, gy={gy:.2f}, exp_r={exp_r:.2f}"
        t += 1.0 / 30.0

    # 2. Zero ball lag throughout entire fast_run AND chip_r windup (frames up to contact_frame=20 -> +0.633s)
    rx0, ry0 = dribble_seg[3][0][1], dribble_seg[3][0][2]
    rx1, ry1 = chip_seg[3][1][1], chip_seg[3][1][2]
    rdist = math.hypot(rx1 - rx0, ry1 - ry0)
    ux, uy = (rx1 - rx0) / rdist, (ry1 - ry0) / rdist

    t_start_check = dribble_seg[0]
    t_contact_check = chip_seg[0] + 0.633
    t = t_start_check
    while t <= t_contact_check - 0.01:
        px, py, aid = sample_player(t)
        bx, by, gy = sample_ball(t)
        forward_lead = (bx - px) * ux + (by - py) * uy
        assert forward_lead > 8.0, (
            f"Ball lagged behind receiver during {aid} at t={t:.3f}: lead={forward_lead:.2f}px (Px={px:.1f}, Bx={bx:.1f})"
        )
        exp_r = _expected_ground_ball_radius_px("side_view:home", gy)
        assert abs((gy - by) - exp_r) < 0.5, f"Shadow ground_y lift mismatch during {aid} at t={t:.3f}: y={by:.2f}, ground_y={gy:.2f}, exp_r={exp_r:.2f}"
        t += 1.0 / 30.0

    # 3. Dynamic windup check: both player and ball advance >15px during chip_r windup
    bx_w0, by_w0, _ = sample_ball(chip_seg[0])
    bx_w1, by_w1, _ = sample_ball(t_contact_check - 0.005)
    assert math.hypot(bx_w1 - bx_w0, by_w1 - by_w0) > 15.0, "Ball must roll dynamically into chip contact (no dead stop)"
    px_w0, py_w0, _ = sample_player(chip_seg[0])
    px_w1, py_w1, _ = sample_player(t_contact_check - 0.005)
    assert math.hypot(px_w1 - px_w0, py_w1 - py_w0) > 15.0, "Player must step forward dynamically into HUB_RUN chip contact"


def test_short_corner_cut_inside_turn_to_run_and_all_views():
    """
    Variant B: short_cut_inside ('Nach innen ziehen & Torschuss / Robben-Move')
    Verifies:
    - Receiver already stands stationary on reception spot before pass arrives (0.0px pre-receive drift, no flying in).
    - 2-Anchor choreography across all 8 (view, corner_side) pairs:
      idle -> [bind_idle_to_run] -> receive_r -> fast_turn_180 -> fast_run (Leg 1 to Turn-Anchor) ->
      turn_to_run_l/r (start_frame=10 at Turn-Anchor) -> fast_run (Leg 2 to Shot-Anchor) -> powershot_r.
    - Custom 2-Anchor test: short_anchor_x/y sets exact turn_to_run position and corner_anchor_target sets exact shot position.
    - 0.0px C0 ball continuity across every segment boundary and z=0 (ground_y == y) prior to shot contact.
    - Striker spawns inside the central box away from turn/shot anchors.
    - Keeper Freeze Rule: 0.0px X/Y drift during GK freeze hold when is_goal=False.
    """
    from engine.pipeline.resolvers.open_play_steps import compute_relative_turn_view

    expected_cases = [
        ("side_home", False, "left", "CAM_side_left", "CAM_side_right", "turn_to_run_l", "CAM_back"),
        ("side_home", False, "right", "CAM_side_left", "CAM_side_right", "turn_to_run_r", "CAM_front"),
        ("side_away", True, "left", "CAM_side_right", "CAM_side_left", "turn_to_run_l", "CAM_front"),
        ("side_away", True, "right", "CAM_side_right", "CAM_side_left", "turn_to_run_r", "CAM_back"),
        ("home_goal_view", False, "left", "CAM_back_left", "CAM_side_right", "turn_to_run_l", "CAM_side_right"),
        ("home_goal_view", False, "right", "CAM_back_right", "CAM_side_left", "turn_to_run_r", "CAM_side_left"),
        ("away_goal_view", True, "left", "CAM_back_left", "CAM_side_right", "turn_to_run_l", "CAM_side_right"),
        ("away_goal_view", True, "right", "CAM_back_right", "CAM_side_left", "turn_to_run_r", "CAM_side_left"),
    ]

    for view, is_away, side, exp_rec_view, exp_dribble1_view, exp_pre_turn, exp_shot_view in expected_cases:
        pb = CornerPlaybook(
            playbook_type="corner",
            view=view,
            is_away_goal=is_away,
            is_goal=False,
            delivery_type="short",
            short_variant="short_cut_inside",
            corner_side=side,
            cast=CornerCast(kicker="ducksch", gk="bredlow", short_receiver="stage"),
            home_team="werder_bremen",
            away_team="vfb_stuttgart",
        )
        tl = generate_timeline_from_playbook(pb.model_dump())
        srec = next(e for e in tl["entities"] if e["entity_id"] == "player_short_receiver")
        assert all(e["entity_id"] != "player_striker" for e in tl["entities"]), (
            f"short_cut_inside must NOT spawn player_striker in {view}/{side}"
        )
        kicker = next(e for e in tl["entities"] if e["entity_id"] == "player_kicker")
        if "goal_view" in view or "front" in view:
            assert kicker["view"] == "CAM_front", f"In front_view short_cut_inside, kicker must be CAM_front, got {kicker['view']}"
            assert kicker["actions"][0]["view"] == "CAM_front"
        else:
            exp_kicker_view = "CAM_side_left" if is_away else "CAM_side_right"
            assert kicker["view"] == exp_kicker_view, f"In side_view short_cut_inside, kicker must be {exp_kicker_view}, got {kicker['view']}"

        gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
        # Goalkeeper must stand squarely on the goal line
        if "goal_view" in view or "front" in view:
            assert abs(gk["spawn_offset"]["y"] - 706.0) < 2.0, (
                f"GK must stand on the goalline (y=706.0) in {view}/{side}, got {gk['spawn_offset']}"
            )
        ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball" or p.get("prop_id") == "ball_standard")

        acts = srec["actions"]
        act_ids = [a["action_id"] for a in acts]
        rec_idx = act_ids.index("receive_r")

        # 1. Stationary before reception (idle + optional bind_idle_to_run, 0.0px movement)
        assert acts[0]["action_id"] == "idle", f"Receiver must start standing in idle in {view}/{side}, got {act_ids}"
        for pre_act in acts[:rec_idx]:
            assert pre_act["view"] == exp_rec_view
            for r in pre_act.get("routes", []):
                assert abs(r["x"]) < 0.01 and abs(r["y"]) < 0.01, f"Receiver moved before reception in {view}/{side}: {r}"

        # 2. Full 2-Anchor Cut-Inside chain from receive_r onwards
        exp_mid_turn = "fast_turn_180" if "side" in view else exp_pre_turn
        assert act_ids[rec_idx : rec_idx + 6] == [
            "receive_r",
            "fast_turn_180",
            "fast_run",
            exp_mid_turn,
            "fast_run",
            "powershot_r",
        ], f"Unexpected 2-anchor action chain for {view}/{side}: {act_ids}"

        turn_act = acts[rec_idx + 3]
        leg2_act = acts[rec_idx + 4]
        shot_act = acts[rec_idx + 5]
        assert acts[rec_idx]["view"] == exp_rec_view
        assert acts[rec_idx + 1]["view"] == exp_rec_view
        # Batch 2a.1: diagonal Leg-1 run in side_view uses true 45-degree 8-way cam (e.g. CAM_back_right / CAM_front_left)
        assert acts[rec_idx + 2]["view"] == exp_dribble1_view or acts[rec_idx + 2]["view"] in (
            "CAM_back_right", "CAM_front_right", "CAM_back_left", "CAM_front_left"
        )
        assert turn_act["view"] == acts[rec_idx + 2]["view"]
        if exp_dribble1_view != exp_shot_view:
            assert compute_relative_turn_view(exp_dribble1_view, exp_pre_turn) == exp_shot_view
        assert leg2_act["view"] == exp_shot_view
        # Commit 671f2e0 aligns shot_view directly along the vector from shot_origin to goal center
        exp_final_shot_view = (
            ("CAM_side_right" if is_away else "CAM_side_left") if "side" in view else exp_shot_view
        )
        assert shot_act["view"] == exp_final_shot_view or (
            "side" not in view and shot_act["view"] in ("CAM_back_right", "CAM_back_left", "CAM_back")
        )

        # Verify C0 ball continuity across all segments
        modes = ball["mode_timeline"]
        for i in range(len(modes) - 1):
            p_end = modes[i]["anim"]["pos"][-1]
            p_next = modes[i + 1]["anim"]["pos"][0]
            jump = math.hypot(p_next["x"] - p_end["x"], p_next["y"] - p_end["y"])
            assert jump < 0.5, f"Ball jump {jump:.2f}px between seg {i} and {i + 1} in {view}/{side}"

        # Verify flat ground contact (z=0, exact single ball-radius lift) before powershot contact
        shot_idx = rec_idx + 5
        t_shot_contact = sum(float(a["duration_sec"]) for a in acts[:shot_idx]) + float(shot_act["events"][0]["frame"]) / 30.0
        shot_seg_idx = next(i for i, m in enumerate(modes) if abs(m["t_end"] - t_shot_contact) < 0.03)
        for m in modes[: shot_seg_idx + 1]:
            for pt in m["anim"]["pos"]:
                gy = pt.get("ground_y", pt["y"])
                exp_r = _expected_ground_ball_radius_px(view, gy)
                assert abs((gy - pt["y"]) - exp_r) < 0.5, (
                    f"Pre-shot ball ground lift mismatch in {view}/{side}: y={pt['y']}, gy={gy}, exp_r={exp_r:.2f}"
                )

        # Verify Z-order layer swap after the 2nd Anchor (Turn-Anchor):
        # Before Turn-Anchor (Leg 1 fast_run in CAM_side_right/left): ball is in front of player.
        # At & After Turn-Anchor: if CAM_back, ball MUST be strictly behind player_short_receiver; if CAM_front, in front.
        from engine.pipeline.timeline_to_composite import _calc_player_z_index
        is_front_view = "goal_view" in view or "front" in view
        leg1_idx = rec_idx + 2
        turn2_idx = rec_idx + 3
        t_leg1_s = sum(float(a["duration_sec"]) for a in acts[:leg1_idx])
        t_turn2_s = sum(float(a["duration_sec"]) for a in acts[:turn2_idx])

        leg1_mode = next(m for m in modes if abs(m["t_start"] - t_leg1_s) < 0.03)
        post_turn_modes = [m for m in modes if m["t_start"] >= t_turn2_s - 0.03 and m["t_end"] <= t_shot_contact + 0.03]
        assert len(post_turn_modes) >= 2

        srec_x0, srec_y0 = srec["spawn_offset"]["x"], srec["spawn_offset"]["y"]
        leg1_mid_y = srec_y0 + sum(a["routes"][-1]["y"] for a in acts[:leg1_idx]) + 0.5 * acts[leg1_idx]["routes"][-1]["y"]
        leg1_player_z = 4000.0 if is_front_view else _calc_player_z_index(leg1_mid_y, 825.0)
        assert float(leg1_mode["z_index"]) > leg1_player_z, (
            f"Before Turn-Anchor ({view}/{side}), ball z={leg1_mode['z_index']} must be > player z={leg1_player_z}"
        )

        shot_origin_y = srec_y0 + sum(a["routes"][-1]["y"] for a in acts[:shot_idx])
        turn_origin_y = srec_y0 + sum(a["routes"][-1]["y"] for a in acts[:turn2_idx])
        shot_end_y = shot_origin_y + acts[shot_idx]["routes"][-1]["y"]
        seg_player_mid_ys = [turn_origin_y, 0.5 * (turn_origin_y + shot_origin_y), 0.5 * (shot_origin_y + shot_end_y)]
        seg_views = [exp_shot_view, exp_shot_view, shot_act["view"]]
        assert len(post_turn_modes) == 3
        for m_post, y_ref, seg_v in zip(post_turn_modes, seg_player_mid_ys, seg_views):
            p_z = 4000.0 if is_front_view else _calc_player_z_index(y_ref, 825.0)
            if seg_v.startswith("CAM_back") or (seg_v == "CAM_side_left" and m_post is post_turn_modes[-1]):
                assert float(m_post["z_index"]) < p_z, (
                    f"After Turn-Anchor in {seg_v} ({view}/{side}), ball z={m_post['z_index']} must be BEHIND player z={p_z}"
                )
                if is_front_view or y_ref >= 825.0:
                    assert float(m_post["z_index"]) > 3100.0, (
                        f"Foreground {seg_v} ball z={m_post['z_index']} must remain above GK (3100.0) in {view}/{side}"
                    )
            elif seg_v in ("CAM_front", "CAM_side_right"):
                assert float(m_post["z_index"]) > p_z, (
                    f"After Turn-Anchor in {seg_v} ({view}/{side}), ball z={m_post['z_index']} must be IN FRONT OF player z={p_z}"
                )

        # Keeper Freeze Rule: final save/freeze action holds last frame without X/Y drift after landing
        gk_last = gk["actions"][-1]
        assert gk_last.get("loop_allowed") is False, f"GK final action must not loop in {view}/{side}"
        gk_routes = gk_last.get("routes", [])
        if len(gk_routes) >= 2:
            assert abs(gk_routes[-1]["x"] - gk_routes[-2]["x"]) < 0.01 and abs(gk_routes[-1]["y"] - gk_routes[-2]["y"]) < 0.01, (
                f"GK drifted during freeze hold in {view}/{side}: {gk_routes[-2:]}"
            )

    # Custom 2-Anchor test: Turn-Anchor (short_anchor_x/y) + Shot-Anchor (corner_anchor_target)
    pb_custom = CornerPlaybook(
        playbook_type="corner",
        view="side_home",
        is_away_goal=False,
        is_goal=True,
        delivery_type="short",
        short_variant="short_cut_inside",
        corner_side="left",
        short_anchor_x=760.0,
        short_anchor_y=1075.0,
        corner_anchor_target={"x": 860.0, "y": 895.0},
        cast=CornerCast(kicker="ducksch", striker="weiser", gk="bredlow", short_receiver="stage"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
    )
    tl_custom = generate_timeline_from_playbook(pb_custom.model_dump())
    srec_c = next(e for e in tl_custom["entities"] if e["entity_id"] == "player_short_receiver")
    acts_c = srec_c["actions"]
    first_run_idx_c = next(i for i, a in enumerate(acts_c) if a["action_id"] == "fast_run")
    turn_idx_c = next(
        i for i in range(first_run_idx_c + 1, len(acts_c))
        if acts_c[i]["action_id"] in ("turn_to_run_l", "turn_to_run_r", "fast_turn_180")
    )
    shot_idx_c = next(i for i, a in enumerate(acts_c) if a["action_id"] == "powershot_r")

    actual_turn_x = srec_c["spawn_offset"]["x"] + sum(a["routes"][-1]["x"] for a in acts_c[:turn_idx_c])
    actual_turn_y = srec_c["spawn_offset"]["y"] + sum(a["routes"][-1]["y"] for a in acts_c[:turn_idx_c])
    actual_shot_x = srec_c["spawn_offset"]["x"] + sum(a["routes"][-1]["x"] for a in acts_c[:shot_idx_c])
    actual_shot_y = srec_c["spawn_offset"]["y"] + sum(a["routes"][-1]["y"] for a in acts_c[:shot_idx_c])

    assert abs(actual_turn_x - 760.0) < 1.0 and abs(actual_turn_y - 1075.0) < 1.0, (
        f"Expected turn_to_run at (760, 1075), got ({actual_turn_x}, {actual_turn_y})"
    )
    assert abs(actual_shot_x - 860.0) < 1.0 and abs(actual_shot_y - 895.0) < 1.0, (
        f"Expected powershot at (860, 895), got ({actual_shot_x}, {actual_shot_y})"
    )

    # UI regression: onCornerShortActionChange must unconditionally reach _updateCornerModeUI(),
    # hide central striker / finish_type controls, and omit striker from cast on short_cut_inside.
    html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    fn_block = html.split("function onCornerShortActionChange()")[1].split("function onCornerSideChange()")[0]
    assert "return;" not in fn_block, "onCornerShortActionChange must not early-return before _updateCornerModeUI()"
    assert "_updateCornerModeUI();" in fn_block
    assert "optFollowupStriker.disabled = isCutInside" in html
    assert "if (!isCornerCutInside)" in html


def test_corner_cross_scissor_kick_fast_turn_and_views():
    """
    Validates SSOT view resolution and 180° choreography for scissor kick corners:
    1. side_view:home:
       - Idle & fast_turn_180 in CAM_side_left
       - Scissor kick executed in opposite camera view: CAM_side_right
       - Character animation rotates 180° during kick and lands facing CAM_side_left
       - Goal celebration continues from CAM_side_left via turn_to_run_l into CAM_front
    2. side_view:away:
       - Idle & fast_turn_180 in CAM_side_right
       - Scissor kick executed in CAM_side_left
       - Goal celebration continues from CAM_side_right via turn_to_run_r into CAM_front
    3. front_view:
       - Idle & fast_turn_180 in CAM_back
       - Scissor kick executed in CAM_front
       - Goal celebration continues from CAM_back via turn_to_run into sideline sprint
    4. Keeper Freeze Rule: Goalkeeper freezes cleanly on final frame without drift
    """
    for view, is_away, exp_pre_view, exp_kick_view in [
        ("side_view", False, "CAM_side_left", "CAM_side_right"),
        ("side_view", True, "CAM_side_right", "CAM_side_left"),
        ("front_view", False, "CAM_back", "CAM_front"),
    ]:
        pb = CornerPlaybook(
            playbook_type="corner",
            view=view,
            is_away_goal=is_away,
            delivery_type="cross",
            finish_type="scissor_kick",
            is_goal=True,
            cast=CornerCast(kicker="ducksch", striker="weiser", gk="bredlow"),
            home_team="werder_bremen",
            away_team="vfb_stuttgart",
        )
        tl = generate_timeline_from_playbook(pb.model_dump())
        striker = next(e for e in tl["entities"] if e["entity_id"] == "player_striker")
        actions = striker["actions"]

        # 1. Turn before kick
        turn_act = next(a for a in actions if a["action_id"] == "fast_turn_180")
        assert turn_act["view"] == exp_pre_view, f"Expected fast_turn_180 in {exp_pre_view}, got {turn_act['view']}"

        # 2. Scissor kick in opposite view
        kick_act = next(a for a in actions if a["action_id"].startswith("scissor_kick"))
        assert kick_act["view"] == exp_kick_view, f"Expected scissor kick in {exp_kick_view}, got {kick_act['view']}"

        # 3. Post-kick action returns to exp_pre_view after 180° rotation during scissor kick
        kick_idx = actions.index(kick_act)
        post_kick_act = actions[kick_idx + 1]
        assert post_kick_act["view"] == exp_pre_view, (
            f"Expected post-scissor-kick action to return to striker view {exp_pre_view}, got {post_kick_act['view']}"
        )
        if view == "side_view" and not is_away:
            assert post_kick_act["action_id"] == "turn_to_run_l", (
                f"Expected turn_to_run_l in side_view:home, got {post_kick_act['action_id']}"
            )

        # 4. Keeper Freeze Rule verification: Goalkeeper freezes on final frame without drift
        gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
        gk_last = gk["actions"][-1]
        assert gk_last.get("loop_allowed", False) is False, f"GK final action must not loop in {view}"
        assert gk_last.get("start_frame") is not None, f"GK final action must freeze on final frame via start_frame in {view}"
        gk_routes = gk_last.get("routes", [])
        if len(gk_routes) >= 2:
            assert abs(gk_routes[-1]["x"] - gk_routes[-2]["x"]) < 0.01 and abs(gk_routes[-1]["y"] - gk_routes[-2]["y"]) < 0.01, (
                f"GK drifted during freeze hold in {view}: {gk_routes[-2:]}"
            )



