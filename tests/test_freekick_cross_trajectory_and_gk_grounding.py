# tests/test_freekick_cross_trajectory_and_gk_grounding.py
"""
Test Suite verifying:
1) Freekick Cross (Flanke) Trajectory:
   - High parabolic flight arc (bounce_profile="flank_arc") with SSOT zenith_px >= 300px
   - Ball height clearly clears 300px above ground during cross delivery
2) Goalkeeper Grounding, Shadow Integrity & Seamless Jump->Roll Switch in front_view:
   - Lateral dive along the goal line turf (Y=0.0 at apex / contact)
   - Eliminates unnatural vertical screen lift (no double-jump / floaty GK)
   - Keeps shadow firmly planted on pitch grass beneath the diving keeper
   - Seamless switch at contact (Frame 34 -> Frame 35) to roll_to_sit without delay or skipped frames
   - Gentle forward touchdown (Y=20.0) in roll_to_sit and strict adherence to Keeper Freeze Rule (0.0px drift)
"""
import pytest
from engine.pipeline.playbook_models import FreekickPlaybook, FreekickCast
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook


def test_freekick_cross_high_zenith_arc():
    """
    Verifies that a freekick cross executes a high curved arc rather than a flat straight trajectory.
    """
    pb = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="cross",
        finish_type="header",
        view="front_view",
        click_x=454.0,
        click_y=889.0,
        target="goal_left_corner",
        distance=24.0,
        is_goal=True,
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast=FreekickCast(
            shooter="ducksch",
            striker="weiser",
            gk="bredlow",
            wall=["zagadou", "chabot", "vagnoman", "assignon"]
        ),
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None, "Failed to generate freekick cross timeline"

    # Find ball prop
    ball_prop = next((p for p in tl.get("props", []) if p.get("prop_entity_id") == "ball"), None)
    assert ball_prop is not None, "Ball prop missing in timeline"

    # Mode 1 is the cross delivery flight
    modes = ball_prop.get("mode_timeline", [])
    assert len(modes) >= 2, "Expected at least idle + cross flight modes"
    cross_mode = modes[1]

    pos_keys = cross_mode.get("anim", {}).get("pos", [])
    assert len(pos_keys) > 10, "Cross flight must contain detailed trajectory keyframes"

    # Check maximum height above ground during cross
    heights = [p["ground_y"] - p["y"] for p in pos_keys]
    max_height = max(heights)
    min_y = min(p["y"] for p in pos_keys)

    # Must have high zenith arc (at least 250px above ground, apex higher than 500px screen Y)
    assert max_height >= 300.0, f"Cross arc height must reach at least 300px above ground, got {max_height:.1f}px"
    assert min_y < 500.0, f"Cross apex screen Y must rise above 500px, got min Y={min_y:.1f}px"


def test_freekick_gk_grounding_and_shadow_front_view():
    """
    Verifies that the goalkeeper in front_view stays grounded on the goal line turf (Y=0.0)
    during the dive apex, switches seamlessly at contact (Frame 34 -> Frame 35) into roll_to_sit,
    lands forward on pitch turf (Y=20.0), and maintains the Keeper Freeze Rule.
    """
    pb = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="cross",
        finish_type="header",
        view="front_view",
        click_x=454.0,
        click_y=889.0,
        target="goal_left_corner",
        distance=24.0,
        is_goal=True,
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast=FreekickCast(
            shooter="ducksch",
            striker="weiser",
            gk="bredlow",
            wall=["zagadou", "chabot", "vagnoman", "assignon"]
        ),
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    gk_ent = next((e for e in tl.get("entities", []) if e.get("entity_id") == "player_gk"), None)
    assert gk_ent is not None, "Goalkeeper entity missing"

    actions = gk_ent.get("actions", [])
    jump_act = next((a for a in actions if "jump" in a.get("action_id", "")), None)
    assert jump_act is not None, "GK jump action missing"

    routes = jump_act.get("routes", [])
    assert len(routes) >= 4, "GK jump routes missing keyframes"

    # Apex is at contact (around t=0.6s) and stays at Y=0.0 on goal line turf
    contact_pt = routes[-1]
    assert abs(contact_pt.get("t", 0.0) - 0.6) < 0.05, f"Expected jump duration 0.600s, got {contact_pt.get('t')}"
    assert contact_pt.get("y") == 0.0, f"GK apex Y must be 0.0 on the goal line turf, got {contact_pt.get('y')}"

    # Follow-up roll_to_sit must start seamlessly at Frame 35
    roll_act = next((a for a in actions if "roll_to_sit" in a.get("action_id", "")), None)
    assert roll_act is not None, "GK roll_to_sit action missing"
    assert roll_act.get("start_frame") == 35, f"roll_to_sit must start seamlessly at Frame 35, got {roll_act.get('start_frame')}"

    # roll_to_sit landing point must touch down forward on turf (Y=20.0)
    roll_routes = roll_act.get("routes", [])
    assert len(roll_routes) >= 3, "roll_to_sit routes missing keyframes"
    land_pt = roll_routes[1]
    assert land_pt.get("y") == 20.0, f"GK landing Y must be 20.0 on pitch turf, got {land_pt.get('y')}"

    # Freeze action must maintain Keeper Freeze Rule (0.0px drift)
    freeze_act = actions[-1]
    freeze_routes = freeze_act.get("routes", [])
    assert len(freeze_routes) >= 2, "Freeze action routes missing"
    for r in freeze_routes:
        assert r.get("x") == 0.0 and r.get("y") == 0.0, "Keeper Freeze Rule violated: non-zero drift"


def test_freekick_cross_side_view_generation_and_gk_routes():
    """
    Verifies that a freekick cross generates successfully in side_view with goal_mid_x,
    smooth jump-to-roll transition (Frame 34 -> Frame 35), and strict Keeper Freeze Rule.
    """
    pb = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="cross",
        finish_type="header",
        view="side_view",
        click_x=454.0,
        click_y=889.0,
        target="goal_left_corner",
        distance=24.0,
        is_goal=True,
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast=FreekickCast(
            shooter="ducksch",
            striker="weiser",
            gk="bredlow",
            wall=["zagadou", "chabot", "vagnoman", "assignon"]
        ),
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None, "Failed to generate side_view freekick cross timeline"

    gk_ent = next((e for e in tl.get("entities", []) if e.get("entity_id") == "player_gk"), None)
    assert gk_ent is not None, "Goalkeeper entity missing in side_view"

    actions = gk_ent.get("actions", [])
    jump_act = next((a for a in actions if "jump" in a.get("action_id", "")), None)
    assert jump_act is not None, "GK jump action missing in side_view"
    assert abs(jump_act.get("duration_sec", 0.0) - 0.600) < 0.05, "Jump must cut at apex (0.600s)"

    roll_act = next((a for a in actions if "roll_to_sit" in a.get("action_id", "")), None)
    assert roll_act is not None, "GK roll_to_sit missing in side_view"
    assert roll_act.get("start_frame") == 35, "roll_to_sit must start at frame 35"

    freeze_act = actions[-1]
    assert freeze_act.get("start_frame") == 84, "Freeze action must start at frame 84"
    for r in freeze_act.get("routes", []):
        assert r.get("x") == 0.0 and r.get("y") == 0.0, "Keeper Freeze Rule violated in side_view"



def test_freekick_shooter_approach_and_contact_precision():
    """
    Verifies that in side_view:
    1) Shooter starts behind the ball (not overlapping at spawn during idle).
    2) Shooter performs a forward run-up route towards the ball (displacement > 15px).
    3) Kicking foot at contact frame arrives precisely at ball coordinates (error < 0.5px).
    """
    pb = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="cross",
        finish_type="header",
        view="side_view",
        click_x=1182.2,
        click_y=1031.6,
        target="goal_left_corner",
        distance=24.0,
        is_goal=True,
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast=FreekickCast(
            shooter="ducksch",
            striker="weiser",
            gk="bredlow",
            wall=["zagadou", "chabot", "vagnoman", "assignon"]
        ),
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    assert tl is not None, "Timeline generation failed"

    shooter = next((e for e in tl.get("entities", []) if e.get("entity_id") == "player_shooter"), None)
    assert shooter is not None, "Shooter entity missing"

    spawn = shooter.get("spawn_offset", {})
    ball_x = 1182.2
    ball_y = 1031.6

    # In home attack (leftwards), shooter must start behind the ball (spawn X > ball_x)
    assert spawn["x"] > ball_x + 20.0, f"Shooter must spawn behind the ball, got X={spawn['x']:.1f} vs ball={ball_x:.1f}"

    fk_act = next((a for a in shooter.get("actions", []) if a.get("action_id") == "free_kick_r"), None)
    assert fk_act is not None, "free_kick_r action missing"

    routes = fk_act.get("routes", [])
    assert len(routes) >= 2, "free_kick_r routes missing"
    contact_route = routes[1]

    # Run-up displacement must be significant and move forward (negative X towards left goal)
    dx = contact_route.get("x", 0.0)
    dy = contact_route.get("y", 0.0)
    assert dx <= -15.0, f"Shooter must run forward towards ball (dx <= -15.0px), got {dx}px"

    # Precise contact check (loaded dynamically from SSOT action + defaults configs):
    import json
    from pathlib import Path

    _root = Path(__file__).resolve().parent.parent
    _fk_cfg = json.loads((_root / "config" / "actions" / "shoots" / "free_kick_r.json").read_text(encoding="utf-8-sig"))
    _pd_cfg = json.loads((_root / "config" / "engine" / "player_defaults.json").read_text(encoding="utf-8-sig"))
    _c_anchor = _fk_cfg["anchors_by_view"]["CAM_side_left"]["contact_anchor"]
    _ax = float(_pd_cfg["anchor"]["x"])
    _ay = float(_pd_cfg["anchor"]["y"])
    _cx = float(_c_anchor["x"])
    _cy = float(_c_anchor["y"])

    p_scale = shooter.get("scale_mul", 0.14)
    contact_x = spawn["x"] + dx + (_cx - _ax) * p_scale
    contact_y = spawn["y"] + dy + (_cy - _ay) * p_scale

    dist_to_ball = ((contact_x - ball_x) ** 2 + (contact_y - ball_y) ** 2) ** 0.5
    assert dist_to_ball < 0.5, f"Kicking foot must hit ball within 0.5px, got dist={dist_to_ball:.3f}px"


def test_freekick_cross_goal_camera_focus_on_striker():
    """
    Verifies that on a freekick cross goal:
    1) goal_event contains scorer_id='player_striker'.
    2) timeline_to_composite centers celebration zoom on player_striker, not player_shooter.
    """
    import subprocess
    import sys
    import json
    from pathlib import Path

    pb = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="cross",
        finish_type="header",
        view="side_view",
        click_x=1182.2,
        click_y=1031.6,
        target="goal_left_corner",
        distance=24.0,
        is_goal=True,
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast=FreekickCast(
            shooter="ducksch",
            striker="weiser",
            gk="bredlow",
            wall=["zagadou", "chabot", "vagnoman", "assignon"]
        ),
    )

    tl = generate_timeline_from_playbook(pb.model_dump())
    ge = tl.get("goal_event", {})
    assert ge.get("is_goal") is True, "goal_event must be True"
    assert ge.get("scorer_id") == "player_striker", f"scorer_id must be player_striker, got {ge.get('scorer_id')}"

    # Verify composite job generation via timeline_to_composite
    tl_path = Path("scratch/test_cross_tl.json")
    comp_path = Path("scratch/test_cross_comp.json")
    tl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tl_path, "w", encoding="utf-8") as f:
        json.dump(tl, f, indent=2)

    cmd = [
        sys.executable,
        "engine/pipeline/timeline_to_composite.py",
        "--timeline", str(tl_path),
        "--paths", "config/paths_config.json",
        "--comp_out", str(comp_path)
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"timeline_to_composite failed:\n{res.stderr}"

    with open(comp_path, "r", encoding="utf-8") as f:
        comp_job = json.load(f)

    cam = comp_job.get("camera", {})
    pos_keys = cam.get("anim", {}).get("pos", [])
    assert len(pos_keys) >= 4, "Camera animation missing keyframes"

    # Celebration keyframe at t_arrival should target player_striker (~779.3px), NOT player_shooter (~1187px)
    celeb_kf = pos_keys[2]
    assert celeb_kf["t"] > 3.9, "Celebration zoom keyframe expected after goal"
    assert abs(celeb_kf["x"] - 779.3) < 10.0, f"Camera must focus on striker at X~779.3, got {celeb_kf['x']}"
    assert celeb_kf["x"] < 1000.0, f"Camera must not focus on shooter (~1187px), got X={celeb_kf['x']}"

    zoom_keys = cam.get("anim", {}).get("zoom", [])
    assert len(zoom_keys) >= 4, "Camera zoom animation missing keyframes"
    celeb_zoom = zoom_keys[2]
    assert celeb_zoom["zoom"] >= 1.80, f"Celebration zoom must reach at least 1.80x, got {celeb_zoom['zoom']}"


def _make_st02_freekick_3act_playbook() -> dict:
    return {
        "playbook_type": "freekick",
        "out_name": "test_fk_3act_parity",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "face_mode": "stylized",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "cast": {
            "shooter": "kane",
            "gk": "hein",
            "wall": ["friedl", "lynen", "deman", "grull"],
        },
        "delivery_type": "direct_shot",
        "spot_pos": [-33.0, -5.0],
        "target": "goal_left_corner",
        "ball_trajectory": "curveshoot",
        "is_goal": True,
        "gk_behavior": "block",
        "wall_count": 4,
        "wall_jump": True,
        "defense_behavior_model": "corner_box_defense",
        "ambient_crowd": "light",
        "commentary_enabled": False,
        "audio_enabled": False,
    }


def test_freekick_3act_gk_action_parity_keeps_short_jump_goal_without_roll_to_sit():
    """Act 3 goal_review must preserve Act 1's gk_jump_short_goal action and never switch to gk_jump + roll_to_sit."""
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines

    tl_act12, tl_act3, _meta = build_deadball_3act_timelines(
        playbook_data=_make_st02_freekick_3act_playbook(),
        base_out_name="test_fk_3act_gk_parity",
        eff_face_mode="stylized",
    )

    gk1 = next(e for e in tl_act12["entities"] if e.get("entity_id") == "player_gk")
    gk3 = next(e for e in tl_act3["entities"] if e.get("entity_id") == "player_gk")
    acts1 = [a.get("action_id") for a in gk1.get("actions", [])]
    acts3 = [a.get("action_id") for a in gk3.get("actions", [])]

    assert any(str(a).startswith("gk_jump_short") for a in acts1), f"Expected short jump in Act 1, got {acts1}"
    assert any(str(a).startswith("gk_jump_short") for a in acts3), f"Expected short jump in Act 3, got {acts3}"
    assert any(str(a).startswith("gk_jump_short_goal") for a in acts3), f"Expected gk_jump_short_goal in Act 3, got {acts3}"
    assert not any(str(a).startswith("roll_to_sit") for a in acts3), f"Unexpected roll_to_sit in Act 3: {acts3}"
    assert not any(a in ("gk_jump_l", "gk_jump_r") for a in acts3), f"Unexpected long gk_jump in Act 3: {acts3}"

    # Verify gk_jump_short_goal_* has zero negative upward Y-route (no hover / shadow detachment)
    for tag, gk_ent in (("act12", gk1), ("act3", gk3)):
        for act in gk_ent.get("actions", []):
            if str(act.get("action_id") or "").startswith("gk_jump_short_goal"):
                for rt in act.get("routes") or []:
                    assert float(rt.get("y", 0.0)) >= -0.01, (
                        f"{tag} {act['action_id']} has upward hover route y={rt.get('y')}!"
                    )


def test_freekick_3act_act1_camera_holds_on_goal_without_shooter_pan_back():
    """Act 1 freekick camera in 3-act mode must stay on goal/GK after t_goal instead of panning back to shooter."""
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines

    tl_act12, _tl_act3, _meta = build_deadball_3act_timelines(
        playbook_data=_make_st02_freekick_3act_playbook(),
        base_out_name="test_fk_3act_cam_hold",
        eff_face_mode="stylized",
    )

    assert tl_act12.get("render", {}).get("hold_impact_camera_until_cut") is True
    t_goal = float((tl_act12.get("goal_event") or {}).get("t_goal") or 2.4)
    cam_kfs = tl_act12.get("camera_track") or []
    assert cam_kfs, "Expected non-empty camera_track"

    post_goal_kfs = [kf for kf in cam_kfs if float(kf.get("t", 0.0)) > t_goal]
    assert post_goal_kfs, "Expected post-goal hold keyframes"
    for kf in post_goal_kfs:
        assert not kf.get("continuous_follow"), f"Unexpected continuous_follow after t_goal: {kf}"
        assert kf.get("target_id") != "player_shooter", f"Unexpected shooter pan-back after t_goal: {kf}"
    # Final hold keyframe stays on the goal impact X (~1144), not back on shooter (~1388)
    assert float(post_goal_kfs[-1]["x"]) < 1220.0, f"Expected camera to hold on goal, got x={post_goal_kfs[-1]['x']}"
