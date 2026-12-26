import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from pipeline.core.goal_review_replay import build_deadball_3act_timelines


def _make_freiburg_header_event() -> dict:
    return {
        "fixture_id": 9807,
        "home_team": "sc_freiburg",
        "away_team": "paderborn",
        "attacking_team": "sc_freiburg",
        "score_home": 1,
        "score_away": 1,
        "minute": "68",
        "event_type": "open_play",
        "finish_type": "header",
        "outcome": "goal",
        "ticker_text": "Flanke in den Strafraum, Hoeler koepft ein!",
        "shooter_id": "hoeler",
        "goalkeeper_id": "noll",
        "start_x": 90.0,
        "start_y": 51.0,
        "target": "top_left",
    }


def _make_stress_counter_event() -> dict:
    return {
        "fixture_id": 9901,
        "home_team": "bayer_leverkusen",
        "away_team": "werder_bremen",
        "attacking_team": "bayer_leverkusen",
        "score_home": 1,
        "score_away": 1,
        "minute": "78",
        "event_type": "open_play",
        "play_pattern": "from_counter",
        "shot_modifier": "through_ball",
        "finish_type": "powershot",
        "outcome": "goal",
        "ticker_text": "Konter ueber Garcia, Steilpass auf Schick, Sprint in den Strafraum und Abschluss!",
        "passer_id": "garcia",
        "shooter_id": "schick",
        "goalkeeper_id": "hein",
        "start_x": 62.0,
        "start_y": 38.0,
        "end_x": 84.0,
        "end_y": 48.0,
        "target": "top_right",
    }


def test_header_cross_parabola_from_ground_and_no_empty_segments():
    pb = convert_match_event_to_playbook(MatchEventPayload(**_make_freiburg_header_event()))
    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_p2_header", eff_face_mode="stylized")

    # Act 1+2 (side_view): Cross flight (non-resting segment) <= 0.90s (~0.78s), arcs high, lands at head
    ball12 = next(p for p in tl12["props"] if p.get("prop_id") == "ball_standard")
    # Any resting segment before cross_t_start must sit on the turf (z <= 0.20m)
    pre_rest_segs = [
        s for s in ball12["mode_timeline"]
        if abs(s["anim"]["pos"][-1]["x"] - s["anim"]["pos"][0]["x"]) < 5.0
    ]
    for rseg in pre_rest_segs:
        for k in rseg["anim"]["pos"]:
            assert abs(float(k["ground_y"]) - float(k["y"])) <= 8.0, (
                f"Resting ball before cross must lie on turf, got lift={k['ground_y'] - k['y']}"
            )
    cross_seg12 = next(
        s for s in ball12["mode_timeline"]
        if abs(s["anim"]["pos"][-1]["x"] - s["anim"]["pos"][0]["x"]) > 20.0
        and (
            s["anim"]["pos"][len(s["anim"]["pos"]) // 2]["ground_y"]
            - s["anim"]["pos"][len(s["anim"]["pos"]) // 2]["y"]
        ) > 20.0
    )
    cross_dur12 = float(cross_seg12["t_end"]) - float(cross_seg12["t_start"])
    assert 0.50 <= cross_dur12 <= 0.90, f"Cross flight must be crisp (<= 0.90s), got {cross_dur12:.3f}s"
    cross_pos = cross_seg12["anim"]["pos"]
    assert len(cross_pos) >= 10
    start_lift = cross_pos[0]["ground_y"] - cross_pos[0]["y"]
    mid_lift = cross_pos[len(cross_pos) // 2]["ground_y"] - cross_pos[len(cross_pos) // 2]["y"]
    assert 0.0 <= start_lift <= 20.0, f"Cross should start near ground, got lift={start_lift}"
    assert mid_lift > 100.0, f"Cross should reach high parabolic apex, got mid_lift={mid_lift}"

    # Act 3 (front_view replay): Cross whips in from outer edge (< 220px or > frame_w - 220px)
    ball3 = next(p for p in tl3["props"] if p.get("prop_id") == "ball_standard")
    cross_seg3 = next(
        s for s in ball3["mode_timeline"]
        if abs(s["anim"]["pos"][-1]["x"] - s["anim"]["pos"][0]["x"]) > 50.0
    )
    frame_w = float((tl3.get("render") or {}).get("width", 2560) or 2560)
    x_start3 = float(cross_seg3["anim"]["pos"][0]["x"])
    assert x_start3 < 220.0 or x_start3 > (frame_w - 220.0), (
        f"Expected Act-3 cross origin near frame edge, got x_start={x_start3:.1f} (w={frame_w})"
    )

    # All ball segments in Act 1+2 and Act 3 must be non-empty and carry ground_y
    for act_name, tl in [("act12", tl12), ("act3", tl3)]:
        ball = next(p for p in tl["props"] if p.get("prop_id") == "ball_standard")
        for idx, seg in enumerate(ball["mode_timeline"]):
            pos = seg["anim"]["pos"]
            assert len(pos) > 0, f"{act_name} segment {idx} is empty"
            assert "ground_y" in pos[0], f"{act_name} segment {idx} missing ground_y"


def test_ground_pass_ease_out_deceleration_and_continuity():
    pb = convert_match_event_to_playbook(MatchEventPayload(**_make_stress_counter_event()))
    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_p2_counter", eff_face_mode="stylized")

    ball12 = next(p for p in tl12["props"] if p.get("prop_id") == "ball_standard")
    segs = ball12["mode_timeline"]
    assert len(segs) >= 4
    carry_seg, windup_seg, pass_seg, shot_seg = segs[0], segs[1], segs[2], segs[3]

    # Continuity: 0 teleport jump between carry -> windup -> pass
    c_end = carry_seg["anim"]["pos"][-1]
    w_start = windup_seg["anim"]["pos"][0]
    p_start = pass_seg["anim"]["pos"][0]
    assert abs(c_end["x"] - w_start["x"]) < 2.0
    assert abs(w_start["x"] - p_start["x"]) < 2.0

    # Ease-Out deceleration on ground pass: v_start > 1.35 * v_end
    p_pos = pass_seg["anim"]["pos"]
    assert len(p_pos) >= 6
    v_start = (p_pos[1]["x"] - p_pos[0]["x"]) / max(1e-4, p_pos[1]["t"] - p_pos[0]["t"])
    v_end = (p_pos[-1]["x"] - p_pos[-2]["x"]) / max(1e-4, p_pos[-1]["t"] - p_pos[-2]["t"])
    assert v_start > 1.35 * v_end, f"Expected Ease-Out v_start ({v_start:.1f}) > 1.35 * v_end ({v_end:.1f})"

    # Pass flight tightened (<= 1.10s) and ball clearly ahead of passer 0.25s after kick
    pass_dur = float(pass_seg["t_end"]) - float(pass_seg["t_start"])
    assert pass_dur <= 1.10, f"Expected crisp counter pass <= 1.10s, got {pass_dur:.3f}s"
    t_rel_check = min(0.25, pass_dur * 0.5)
    ball_x_025 = next(
        k["x"] for k in p_pos if float(k["t"]) >= t_rel_check - 1e-4
    )
    passer_x_end = float(pass_seg["anim"]["pos"][0]["x"])
    assert ball_x_025 > passer_x_end + 80.0, (
        f"Ball must surge ahead of passer after 0.25s: ball_x={ball_x_025:.1f}, passer_x={passer_x_end:.1f}"
    )

    # Every segment carries ground_y
    for tl in (tl12, tl3):
        b = next(p for p in tl["props"] if p.get("prop_id") == "ball_standard")
        for seg in b["mode_timeline"]:
            assert len(seg["anim"]["pos"]) > 0
            assert "ground_y" in seg["anim"]["pos"][0]


def test_passer_kick_and_receiver_windup_sync():
    pb = convert_match_event_to_playbook(MatchEventPayload(**_make_stress_counter_event()))
    tl12, _, _ = build_deadball_3act_timelines(pb, base_out_name="test_p2_sync", eff_face_mode="stylized")

    garcia = next(e for e in tl12["entities"] if e["entity_id"] == "player_garcia")
    schick = next(e for e in tl12["entities"] if e["entity_id"] == "player_schick")
    assert any("pass" in str(a.get("action_id", "")) for a in garcia["actions"])

    ball12 = next(p for p in tl12["props"] if p.get("prop_id") == "ball_standard")
    pass_seg = ball12["mode_timeline"][2]
    t_pass_arrive = float(pass_seg["t_end"])

    # Schick's fast_run must end right when powershot_r windup begins (t_arrive - 0.40s)
    # and sprint speed must stay realistic (<= 10.0 m/s)
    fast_run = schick["actions"][0]
    powershot = schick["actions"][1]
    assert fast_run["action_id"] == "fast_run"
    assert powershot["action_id"] == "powershot_r"
    assert abs((t_pass_arrive - float(fast_run["duration_sec"])) - 0.40) <= 0.03

    from pipeline.core.pitch import Pitch
    from pipeline.core.background import resolve_background
    from config.path_resolver import load_paths_config
    import math
    bg_ctx = resolve_background({"view_id": "side_view", "original_view_id": "side_view", "goal_side": "away"}, load_paths_config(ROOT / "config" / "paths_config.json"))
    pitch = Pitch(bg_ctx=bg_ctx)
    sx0, sy0 = schick["spawn_offset"]["x"], schick["spawn_offset"]["y"]
    r_end = fast_run["routes"][-1]
    lx0, ly0 = pitch.screen_to_logical(sx0, sy0)
    lx1, ly1 = pitch.screen_to_logical(sx0 + r_end["x"], sy0 + r_end["y"])
    sprint_mps = math.hypot(lx1 - lx0, ly1 - ly0) / max(0.1, float(fast_run["duration_sec"]))
    assert sprint_mps <= 10.0, f"Counter sprint too fast (ice skating): {sprint_mps:.2f} m/s"


def test_worker_composite_places_ball_shadow_before_players(tmp_path):
    import worker_composite_layers as wcl

    # Minimal synthetic composite job with 1 player + 1 ball_standard with ground_y
    bg_png = tmp_path / "bg.png"
    spr_png = tmp_path / "spr.png"
    ball_png = tmp_path / "ball.png"
    from PIL import Image
    Image.new("RGBA", (64, 64), (30, 120, 40, 255)).save(bg_png)
    Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(spr_png)
    Image.new("RGBA", (32, 32), (255, 255, 255, 255)).save(ball_png)

    job = {
        "fps": 30,
        "duration_sec": 1.0,
        "canvas": {"w": 64, "h": 64, "fps": 30, "duration": 1.0},
        "bg": [str(bg_png)],
        "out_mp4": str(tmp_path / "out.mp4"),
        "use_stadium_plate_cache": False,
        "layers": [
            {
                "name": "player_schick",
                "entity_id": "player_schick",
                "kind": "player",
                "png": str(spr_png),
                "t_start": 0.0,
                "t_end": 1.0,
                "placement": {"scale": 1.0},
                "anim": {"pos": [{"t": 0.0, "x": 32.0, "y": 40.0}, {"t": 1.0, "x": 32.0, "y": 40.0}]},
            },
            {
                "name": "ball_standard",
                "entity_id": "ball_standard",
                "kind": "prop_bg",
                "png": str(ball_png),
                "t_start": 0.0,
                "t_end": 1.0,
                "placement": {"scale": 0.5, "anchor": "center"},
                "anim": {
                    "pos": [
                        {"t": 0.0, "x": 32.0, "y": 20.0, "ground_y": 40.0},
                        {"t": 1.0, "x": 32.0, "y": 20.0, "ground_y": 40.0},
                    ]
                },
            },
        ],
    }

    _, fc, _ = wcl.build(job, "ffmpeg", {"root": str(tmp_path)})
    bsh_pos = fc.find("[tmp_bsh_")
    player_pos = fc.find("[tmp_0_0]")
    assert bsh_pos != -1, f"Expected pre-player ball shadow [tmp_bsh_*] in filter_complex: {fc}"
    assert bsh_pos < player_pos, "Ball shadow must be overlaid strictly before player sprites!"


def test_penalty_act3_ambient_players_end_in_looped_pose_after_goal():
    ev = {
        "fixture_id": 9806,
        "home_team": "borussia_dortmund",
        "away_team": "werder_bremen",
        "attacking_team": "werder_bremen",
        "score_home": 1,
        "score_away": 1,
        "minute": "72",
        "event_type": "penalty",
        "outcome": "goal",
        "ticker_text": "Elfmeter fuer Werder, Fuellkrug verwandelt eiskalt!",
        "shooter_id": "fullkrug",
        "goalkeeper_id": "kobel",
        "target": "goal_left_down",
    }
    pb = convert_match_event_to_playbook(MatchEventPayload(**ev))
    tl12, tl3, meta = build_deadball_3act_timelines(pb, base_out_name="test_p2d_pen", eff_face_mode="stylized")

    t_goal_rel = float((tl3.get("goal_event") or {}).get("t_goal") or meta.get("t_goal_act3") or 0.85)
    t_check = min(float(tl3.get("duration_sec", 2.2)) - 0.05, t_goal_rel + 0.8)
    ambients = [e for e in tl3["entities"] if str(e.get("entity_id", "")).startswith("player_ambient_")]
    assert len(ambients) >= 2
    for ent in ambients:
        active_act = None
        for act in ent.get("actions", []):
            ts = float(act.get("t_start", 0.0))
            te = ts + float(act.get("duration_sec", 0.0))
            if ts - 1e-3 <= t_check <= te + 1e-3:
                active_act = act
                break
        if active_act is None and ent.get("actions"):
            active_act = ent["actions"][-1]
        assert active_act is not None
        assert active_act["action_id"] in ("raise_arms", "celebrate", "idle"), (
            f"{ent['entity_id']} stuck in {active_act['action_id']} at t={t_check:.2f}s"
        )
        assert active_act.get("loop_allowed") is True, (
            f"{ent['entity_id']} end action {active_act['action_id']} must be looped"
        )
        # No moonwalking: running right must never pick *left* cam, running left must never pick *right* cam
        for act in ent.get("actions", []):
            if act.get("action_id") in ("fast_run", "jog") and act.get("routes"):
                r_dx = float(act["routes"][-1].get("x", 0.0))
                v = str(act.get("view", ""))
                if r_dx > 40.0:
                    assert "left" not in v.lower(), f"{ent['entity_id']} moves right ({r_dx:.1f}px) with {v}"
                elif r_dx < -40.0:
                    assert "right" not in v.lower(), f"{ent['entity_id']} moves left ({r_dx:.1f}px) with {v}"


def test_cam_view_selection_all_4_directions_front_goal_review_and_side():
    from pipeline.core.vector_math import resolve_actor_view_from_vectors

    # front_view and goal_review must have identical 4-direction logical -> CAM_* mapping
    for cam in ("front_view", "goal_review"):
        assert resolve_actor_view_from_vectors((0.0, 0.0), (-5.0, 0.0), camera_view=cam, coord_system="logical") == "CAM_back"
        assert resolve_actor_view_from_vectors((0.0, 0.0), (5.0, 0.0), camera_view=cam, coord_system="logical") == "CAM_front"
        assert resolve_actor_view_from_vectors((0.0, 0.0), (0.0, 5.0), camera_view=cam, coord_system="logical") == "CAM_side_left"
        assert resolve_actor_view_from_vectors((0.0, 0.0), (0.0, -5.0), camera_view=cam, coord_system="logical") == "CAM_side_right"
        # Diagonals towards goal
        assert resolve_actor_view_from_vectors((0.0, 0.0), (-5.0, 5.0), camera_view=cam, coord_system="logical") == "CAM_back_left"
        assert resolve_actor_view_from_vectors((0.0, 0.0), (-5.0, -5.0), camera_view=cam, coord_system="logical") == "CAM_back_right"

    # side_view: +lx right, -lx left, -ly away (back), +ly towards camera (front)
    assert resolve_actor_view_from_vectors((0.0, 0.0), (5.0, 0.0), camera_view="side_view", coord_system="logical") == "CAM_side_right"
    assert resolve_actor_view_from_vectors((0.0, 0.0), (-5.0, 0.0), camera_view="side_view", coord_system="logical") == "CAM_side_left"
    assert resolve_actor_view_from_vectors((0.0, 0.0), (0.0, -5.0), camera_view="side_view", coord_system="logical") == "CAM_back"
    assert resolve_actor_view_from_vectors((0.0, 0.0), (0.0, 5.0), camera_view="side_view", coord_system="logical") == "CAM_front"


def test_event_ingest_regular_play_pass_header_keeps_passer_and_header():
    ev_base = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "coord_system": "normalized_100",
        "start_x": 79.0,
        "start_y": 38.0,
        "end_x": 89.0,
        "end_y": 50.0,
        "target": "goal_middle_high",
        "outcome": "goal",
        "body_part": "head",
        "shot_modifier": "pass",
        "finish_type": "header",
        "passer_id": "garcia",
        "shooter_id": "schick",
        "goalkeeper_id": "hein",
        "home_team": "bayer_leverkusen",
        "away_team": "werder_bremen",
        "attacking_team": "bayer_leverkusen",
        "run_mode": "competitive_mode",
    }
    for explicit_ft in ("header", None):
        ev = dict(ev_base)
        ev["finish_type"] = explicit_ft
        pb = convert_match_event_to_playbook(MatchEventPayload(**ev))
        assert pb["playbook_type"] == "open_play"
        assert pb["finish_type"] == "header"
        steps = pb["steps"]
        assert len(steps) == 3
        assert steps[0]["step_type"] == "carry" and steps[0]["actor"] == "garcia"
        assert steps[1]["step_type"] == "pass"
        assert steps[1]["actor"] == "garcia"
        assert steps[1]["secondary_actor"] == "schick"
        assert steps[1]["pass_style"] == "cross"
        assert steps[2]["step_type"] == "finish"
        assert steps[2]["actor"] == "schick"
        assert steps[2]["finish_type"] == "header"
        assert steps[2]["action_override"] == "header"


def test_event_ingest_regular_play_cross_keeps_passer():
    for bp, expected_ft in (("right_foot", "power"), ("head", "header")):
        ev = {
            "event_type": "open_play",
            "play_pattern": "regular_play",
            "coord_system": "normalized_100",
            "start_x": 82.0,
            "start_y": 15.0,
            "end_x": 91.0,
            "end_y": 48.0,
            "target": "goal_left_corner",
            "outcome": "goal",
            "body_part": bp,
            "shot_modifier": "cross",
            "passer_id": "garcia",
            "shooter_id": "schick",
            "goalkeeper_id": "hein",
            "home_team": "bayer_leverkusen",
            "away_team": "werder_bremen",
            "attacking_team": "bayer_leverkusen",
            "run_mode": "competitive_mode",
        }
        pb = convert_match_event_to_playbook(MatchEventPayload(**ev))
        assert pb["playbook_type"] == "open_play"
        steps = pb["steps"]
        assert len(steps) == 3
        assert steps[1]["step_type"] == "pass"
        assert steps[1]["actor"] == "garcia"
        assert steps[1]["secondary_actor"] == "schick"
        assert steps[1]["pass_style"] == "cross"
        assert steps[2]["step_type"] == "finish"
        assert steps[2]["finish_type"] == expected_ft
        assert pb["finish_type"] == expected_ft


def test_top_center_goal_uses_jump_short_goal_and_save_keeps_jump_short():
    from config.path_resolver import load_paths_config
    from pipeline.core.director_overrides import (
        DirectorOverrideRequest,
        TARGET_GRID_MAP,
        build_director_override_playbook,
    )
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.pitch import Pitch
    from pipeline.core.sportmonks_connector import _parse_goal_mouth_from_comment
    from pipeline.core.background import resolve_background
    from pipeline.resolvers.gk_resolver import resolve_goalkeeper
    from pipeline.timeline_to_composite import _build_goal_and_net_layers

    # 1. SSOT height for top_center / high centre is 1.88m (cleanly under 2.63m crossbar)
    assert TARGET_GRID_MAP["top_center"] == ("goal_middle_high", 50.0, 1.88)
    _, gm_z, gm_slot = _parse_goal_mouth_from_comment("shot to the high centre of the goal")
    assert gm_slot == "goal_middle_high"
    assert abs(gm_z - 1.88) < 1e-6

    # 2. Full 3-Act HSV vs Schalke top_center volley: gk_jump_short_r in Act 1 AND Act 3,
    #    and Act-3 ball_ty cleanly below the 337px crossbar (> 380px).
    base_payload = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "shooter_id": "karaman",
        "passer_id": "katic",
        "goalkeeper_id": "fernandes",
        "minute": "10",
        "score_home": 0,
        "score_away": 0,
        "run_mode": "competitive_mode",
    }
    ov = DirectorOverrideRequest(
        scene_origin="long_freekick_layoff",
        assist_type="header_layoff",
        assist_side="center",
        passer_id="katic",
        finish_type="volley",
        target_grid="top_center",
    )
    _, pb = build_director_override_playbook(base_payload, ov, project_root=ROOT)

    tl_act12, tl_act3, _ = build_deadball_3act_timelines(pb, "test_top_center")

    for label, tl in (("Act1 side_view", tl_act12), ("Act3 goal_review", tl_act3)):
        gk_ent = next(e for e in tl.get("entities", []) if e.get("entity_id") == "player_gk")
        acts = gk_ent.get("actions", [])
        act_ids = [a.get("action_id") for a in acts]
        assert "gk_jump_short_r" not in act_ids, f"{label} must NOT emit gk_jump_short_r on top_center goal: {act_ids}"
        assert "gk_jump_short_l" not in act_ids, f"{label} must NOT emit gk_jump_short_l on top_center goal: {act_ids}"
        assert "gk_falling" not in act_ids, f"{label} must NOT emit direct gk_falling on top_center goal: {act_ids}"
        assert act_ids[0] == "gk_idle" and act_ids[1] in ("gk_jump_short_goal_l", "gk_jump_short_goal_r"), (
            f"{label} expected gk_idle -> gk_jump_short_goal_<side>, got {act_ids}"
        )
        goal_act = act_ids[1]
        if len(act_ids) >= 3:
            assert act_ids[2] == goal_act
            assert acts[2].get("freeze") is True
            assert acts[2].get("start_frame") == 76
            assert acts[2].get("freeze_frame") == 76
        # Synchronized to t_goal: gk_jump_short_goal starts ~27f (0.90s) before goal line crossing
        t_dive_start = float(acts[0]["duration_sec"])
        t_goal_val = float((tl.get("goal_event") or {}).get("t_goal", 0.0))
        if t_goal_val > 0.0:
            assert t_dive_start <= t_goal_val + 0.05, f"{label} {goal_act} starts after t_goal ({t_dive_start} > {t_goal_val})"
            assert (t_goal_val - t_dive_start) <= 1.00, f"{label} {goal_act} starts too early ({t_dive_start} vs {t_goal_val})"
        if label == "Act1 side_view":
            freeze_acts = [a for a in acts if a.get("freeze") is True]
            assert freeze_acts, f"{label} expected Keeper Freeze action after {goal_act}"
            assert freeze_acts[-1].get("start_frame") == 76
            assert freeze_acts[-1].get("freeze_frame") == 76

    # Verify saved/blocked high central shots (is_goal=False) keep standing gk_jump_short_<side> without gk_falling
    # Here ball_tx=1280.0 == gk_base_x=1280.0 and no ball_sx -> deterministic fallback side is "l".
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_ctx_gv = resolve_background({"view_id": "goal_review", "goal_side": "home"}, paths_cfg)
    pitch_gv = Pitch(bg_ctx=bg_ctx_gv)
    gk_save_ent, _ = resolve_goalkeeper(
        playbook={
            "playbook_type": "open_play",
            "target": "goal_middle_high",
            "is_goal": False,
            "outcome": "save",
            "gk_behavior": "block",
            "cast": {"gk": "fernandes"},
            "home_team": "hamburger_sv",
            "away_team": "schalke_04",
            "attacking_team": "schalke_04",
            "defending_team": "hamburger_sv",
        },
        shot_context={
            "t_kick": 1.0,
            "flight_duration": 0.65,
            "target_side": "center",
            "target": "goal_middle_high",
            "is_high": True,
            "is_goal": False,
            "gk_behavior": "block",
            "total_duration": 5.0,
            "is_front": True,
            "is_away": False,
            "ball_tx": 1280.0,
            "ball_ty": 411.0,
        },
        pitch=pitch_gv,
        bg_ctx=bg_ctx_gv,
    )
    save_act_ids = [a.get("action_id") for a in gk_save_ent.get("actions", [])]
    assert save_act_ids == ["gk_idle", "gk_jump_short_l"], f"Saved top_center shot must keep standing gk_jump_short_l without gk_falling, got {save_act_ids}"

    # Verify Act-3 shot impact Y sits cleanly below crossbar (337px) at ~411px (~1.88m)
    # and the subsequent in-net drop segment sits at z_index=1900.0 (behind bg_goal_frame z=1950.0).
    ball_ent_3 = next(p for p in tl_act3.get("props", []) if p.get("prop_entity_id") == "ball")
    shot_segs = [
        s for s in ball_ent_3.get("mode_timeline", [])
        if s.get("prop_mode_id") == "ball_flight" and float(s.get("z_index", 0.0)) > 2000.0
    ]
    in_net_segs = [
        s for s in ball_ent_3.get("mode_timeline", [])
        if float(s.get("z_index", 9999.0)) <= 1900.0
    ]
    assert shot_segs, "Expected shot ball_flight segment (z > 2000) in Act 3"
    assert in_net_segs, "Expected in-net ball segment (z <= 1900) in Act 3"
    impact_y = float(shot_segs[-1]["anim"]["pos"][-1]["y"])
    assert 390.0 <= impact_y <= 520.0, f"Act-3 top_center impact_y={impact_y} must sit cleanly below crossbar (337px)"

    # 3. Crossbar/goal frame Z-order strictly above ball_in_net (1900.0) in both front_view and goal_review
    assets_root = ROOT / "assets"
    for view_name in ("front_view", "goal_review"):
        layers = _build_goal_and_net_layers(
            bg_view=view_name,
            assets_root=assets_root,
            duration_sec=5.0,
            prop_layers=[],
            render_cfg={"view": view_name},
            timeline={"goal_event": {"t_goal": 2.0, "target": "goal_middle_high"}},
        )
        frame_layers = [ly for ly in layers if str(ly.get("name", "")).startswith("bg_goal_frame_")]
        assert frame_layers, f"Missing bg_goal_frame layer for {view_name}"
        frame_z = float(frame_layers[0]["placement"]["z_index"])
        assert frame_z == 1950.0
        assert frame_z > 1900.0


def test_multistep_flank_aerial_duel_run_finish_sync_and_front_camera():
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.resolvers.open_play_steps import load_action_contact_timing

    pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "zoom_strength": 1.8,
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "cast": {
            "striker": "karaman",
            "passer": "vitalie_becker",
            "gk": "fernandes",
            "defender": "bornauw",
        },
        "steps": [
            {
                "step_type": "flank",
                "actor": "vitalie_becker",
                "secondary_actor": "katic",
                "start_pos": [-15.0, 22.0],
                "target_pos": [-40.0, -8.0],
            },
            {
                "step_type": "aerial_duel",
                "actor": "katic",
                "challenger_id": "bornauw",
                "secondary_actor": "karaman",
                "start_pos": [-40.0, -8.0],
                "target_pos": [-42.0, 2.0],
                "winner": "actor",
            },
            {
                "step_type": "run",
                "actor": "karaman",
                "start_pos": [-35.0, 4.0],
                "target_pos": [-42.0, 2.0],
            },
            {
                "step_type": "finish",
                "actor": "karaman",
                "start_pos": [-42.0, 2.0],
                "finish_type": "volley",
                "finish_target": "goal_middle_high",
                "outcome": "goal",
            },
        ],
    }

    tl = generate_timeline_from_playbook(pb)
    entities = {e["entity_id"]: e for e in tl.get("entities", [])}
    ball = next(p for p in tl.get("props", []) if p.get("prop_entity_id") == "ball")
    flight_segs = [s for s in ball["mode_timeline"] if s.get("prop_mode_id") == "ball_flight"]
    assert len(flight_segs) >= 4

    t_flank_arrive = float(flight_segs[0]["t_end"])
    t_layoff_arrive = float(flight_segs[1]["t_end"])
    # Shot flight segment is the first post-windup flight heading to the goal (z > 2000)
    shot_seg = next(
        s for s in reversed(flight_segs)
        if float(s.get("z_index", 0.0)) > 2000.0
    )
    t_shot = float(shot_seg["t_start"])

    def _find_action_start(ent: dict, action_name: str) -> float:
        t_acc = 0.0
        for act in ent.get("actions", []):
            if act.get("action_id") == action_name:
                return round(t_acc, 3)
            t_acc += float(act.get("duration_sec", 0.0))
        raise AssertionError(f"Action {action_name} not found on {ent.get('entity_id')}")

    # 1. Both katic and bornauw header impacts sit within <= 1 frame (0.034s) of t_flank_arrive
    header_contact_sec, _ = load_action_contact_timing(ROOT, "katic", "header", "CAM_back")
    for eid in ("player_katic", "player_bornauw"):
        t_hdr_start = _find_action_start(entities[eid], "header")
        t_hdr_impact = t_hdr_start + header_contact_sec
        assert abs(t_hdr_impact - t_flank_arrive) <= 0.034, (
            f"{eid} header impact {t_hdr_impact:.3f}s drifted from t_flank_arrive {t_flank_arrive:.3f}s"
        )

    # 2. karaman starts running BEFORE the layoff arrives (active run-in, not frozen idle)
    t_run_start = _find_action_start(entities["player_karaman"], "fast_run")
    assert t_run_start < t_layoff_arrive, (
        f"Expected karaman fast_run ({t_run_start:.3f}s) to start before t_layoff_arrive ({t_layoff_arrive:.3f}s)"
    )

    # 3. Shot ball strictly leaves at foot contact (volley_* or legacy powershot_*)
    finish_act = next(
        a["action_id"] for a in entities["player_karaman"]["actions"]
        if a["action_id"] in ("volley_r", "volley_l", "powershot_r", "powershot_l")
    )
    t_finish_start = _find_action_start(entities["player_karaman"], finish_act)
    shot_contact_sec, _ = load_action_contact_timing(ROOT, "karaman", finish_act, "CAM_back")
    assert t_shot >= t_finish_start + 0.15, (
        f"Shot ball t_shot={t_shot:.3f}s left before {finish_act} contact (t_finish_start={t_finish_start:.3f}s)"
    )
    assert abs(t_shot - (t_finish_start + shot_contact_sec)) <= 0.02, (
        f"t_shot={t_shot:.3f}s must match t_finish_start+contact_sec={t_finish_start + shot_contact_sec:.3f}s"
    )

    # 4. Dynamic front_view camera: vertical y tracking + wide-pass auto-zoom opening <= 1.08 for wide_pass_dx > 1000px
    cam = tl.get("camera_track") or []
    assert len(cam) >= 4
    pre_shot_cam = [c for c in cam if float(c["t"]) < t_shot]
    cam_xs = [float(c["x"]) for c in pre_shot_cam]
    cam_ys = [float(c["y"]) for c in pre_shot_cam]
    # At zoom=1.000 (wide flank auto-zoom), half_h=720.0 clamps y to 720.0 on a 1440px canvas;
    # once zoomed in (> 1.000), y tracks vertically away from the center line (never stuck at 685.0/720.0).
    assert (max(cam_xs) - min(cam_xs)) > 300.0, f"front_view camera x did not track flank: {cam_xs}"
    assert min(cam_ys) < 720.0, f"front_view camera y never moved off center line: {cam_ys}"
    assert (max(cam_ys) - min(cam_ys)) > 20.0, f"front_view camera y did not track vertically: {cam_ys}"
    init_zoom = float(cam[0]["zoom"])
    assert 1.00 <= init_zoom <= 1.08, f"Very wide flank (>1000px) must open front_view zoom <= 1.08, got {init_zoom}"
    shot_cam_zoom = max(float(c["zoom"]) for c in cam if float(c["t"]) >= t_shot - 0.05)
    assert shot_cam_zoom >= 1.75, f"Camera should zoom back in for shot/goal, got max zoom {shot_cam_zoom}"


def test_dynamic_celebration_cut_after_follow_through_and_natural_celeb_speed():
    import math
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.celebration_closeup import (
        build_celebration_closeup_job_config,
        compute_dynamic_celebration_cut,
    )
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.pitch import Pitch
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "zoom_strength": 1.8,
        "celebration_closeup": True,
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "cast": {
            "striker": "karaman",
            "passer": "katic",
            "gk": "fernandes",
            "defender": "bornauw",
        },
        "steps": [
            {
                "step_type": "pass",
                "actor": "katic",
                "secondary_actor": "karaman",
                "start_pos": [-30.0, -10.0],
                "target_pos": [-42.0, 2.0],
            },
            {
                "step_type": "finish",
                "actor": "karaman",
                "start_pos": [-42.0, 2.0],
                "finish_type": "volley",
                "finish_target": "goal_middle_high",
                "outcome": "goal",
            },
        ],
    }

    tl = generate_timeline_from_playbook(pb)
    tl["render"]["celebration_closeup"] = True
    ge = tl["goal_event"]
    t_goal = float(ge["t_goal"])
    t_finish_end = float(ge["t_finish_end"])
    assert t_finish_end > t_goal, f"Expected powershot_r follow-through past t_goal ({t_finish_end} vs {t_goal})"

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    cc_cfg = build_celebration_closeup_job_config(
        timeline=tl,
        render=tl["render"],
        paths_cfg=paths_cfg,
        assets_root=ROOT / "assets",
        out_w=1440,
        out_h=2560,
    )
    assert cc_cfg is not None
    t_cut = float(cc_cfg["t_cut"])
    assert t_cut >= t_finish_end + 1.0, (
        f"t_cut={t_cut:.3f}s must give >=1.0s after follow-through t_finish_end={t_finish_end:.3f}s"
    )
    assert t_cut <= t_goal + 2.85 + 1e-3, f"t_cut={t_cut:.3f}s exceeded cap t_goal+2.85={t_goal + 2.85:.3f}s"

    # Verify karaman finishes powershot_r, completes turn_to_run_*, and runs visibly BEFORE t_cut
    karaman = next(e for e in tl["entities"] if e["entity_id"] == "player_karaman")
    t_acc = 0.0
    t_celeb_run_start = None
    celeb_run_act = None
    t_raise_end = 0.0
    for act in karaman["actions"]:
        aid = act["action_id"]
        dur = float(act["duration_sec"])
        if aid == "fast_run" and t_acc >= t_finish_end - 0.05:
            t_celeb_run_start = t_acc
            celeb_run_act = act
        if aid == "raise_arms":
            t_raise_end = t_acc + dur
        t_acc += dur

    assert t_celeb_run_start is not None and celeb_run_act is not None
    assert t_cut - t_celeb_run_start >= 0.35, (
        f"Visible celebration run before wipe too short: t_cut={t_cut:.3f}s vs run_start={t_celeb_run_start:.3f}s"
    )
    assert float(tl["duration_sec"]) >= t_raise_end - 0.05, (
        f"Timeline duration_sec={tl['duration_sec']} truncated raise_arms ending at {t_raise_end:.3f}s"
    )

    # Verify celebration run speed <= 6.5 m/s in logical world meters
    bg_ctx = resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg)
    pitch = Pitch(bg_ctx=bg_ctx)
    cur_x = float(karaman["spawn_offset"]["x"])
    cur_y = float(karaman["spawn_offset"]["y"])
    for act in karaman["actions"]:
        if act is celeb_run_act:
            dx = float(act["routes"][-1]["x"])
            dy = float(act["routes"][-1]["y"])
            lx0, ly0 = pitch.screen_to_logical(cur_x, cur_y)
            lx1, ly1 = pitch.screen_to_logical(cur_x + dx, cur_y + dy)
            speed_mps = math.hypot(lx1 - lx0, ly1 - ly0) / max(0.1, float(act["duration_sec"]))
            assert speed_mps <= 6.55, f"Celebration run speed {speed_mps:.2f} m/s exceeded 6.5 m/s cap"
            break
        if act.get("routes"):
            cur_x += float(act["routes"][-1]["x"])
            cur_y += float(act["routes"][-1]["y"])

    # Verify 3-Act meta["act1_t_cut_sec"] matches compute_dynamic_celebration_cut 1:1
    tl12, _, meta = build_deadball_3act_timelines(pb, "test_dyn_cut")
    act1_t_goal = float(tl12["goal_event"]["t_goal"])
    assert abs(float(meta["act1_t_cut_sec"]) - compute_dynamic_celebration_cut(tl12, act1_t_goal)) <= 1e-3


def test_post_goal_turn_in_place_ease_in_and_obstacle_avoidance():
    import math
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.resolvers.open_play_steps import (
        _seg_point_dist_2d,
        deflect_celebration_run_around_obstacles,
    )

    pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "zoom_strength": 1.8,
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "cast": {
            "striker": "karaman",
            "passer": "katic",
            "gk": "fernandes",
            "defender": "bornauw",
        },
        "steps": [
            {
                "step_type": "pass",
                "actor": "katic",
                "secondary_actor": "karaman",
                "start_pos": [-30.0, -10.0],
                "target_pos": [-42.0, 2.0],
            },
            {
                "step_type": "finish",
                "actor": "karaman",
                "start_pos": [-42.0, 2.0],
                "finish_type": "volley",
                "finish_target": "goal_middle_high",
                "outcome": "goal",
            },
        ],
    }

    tl = generate_timeline_from_playbook(pb)
    t_finish_end = float(tl["goal_event"]["t_finish_end"])
    karaman = next(e for e in tl["entities"] if e["entity_id"] == "player_karaman")

    turn_act = None
    celeb_run_act = None
    t_acc = 0.0
    for act in karaman["actions"]:
        aid = act["action_id"]
        if aid.startswith("turn_to_run_") and t_acc >= t_finish_end - 0.05:
            turn_act = act
        if aid == "fast_run" and t_acc >= t_finish_end - 0.05:
            celeb_run_act = act
        t_acc += float(act["duration_sec"])

    # 1. Turn in place: <= 20px total displacement, with >= 70% occurring in the final third
    assert turn_act is not None, "Expected post-goal turn_to_run_* action"
    t_routes = turn_act["routes"]
    assert len(t_routes) >= 3
    turn_total = math.hypot(float(t_routes[-1]["x"]), float(t_routes[-1]["y"]))
    turn_mid = math.hypot(float(t_routes[1]["x"]), float(t_routes[1]["y"]))
    assert turn_total <= 20.0, f"turn_to_run displacement {turn_total:.1f}px exceeded 20px cap"
    if turn_total > 1.0:
        assert (turn_mid / turn_total) <= 0.30, (
            f"Expected >= 70% of pivot step in final third, got mid ratio {turn_mid / turn_total:.2f}"
        )

    # 2. Ease-in on post-goal fast_run: >= 8 keyframes and slower start than linear
    assert celeb_run_act is not None, "Expected post-goal fast_run action"
    r_routes = celeb_run_act["routes"]
    assert len(r_routes) >= 8, f"Expected multi-keyframe ease-in fast_run, got {len(r_routes)} points"
    end_mag = math.hypot(float(r_routes[-1]["x"]), float(r_routes[-1]["y"]))
    dur_run = float(celeb_run_act["duration_sec"])
    assert end_mag > 10.0
    # Find keyframe closest to 25% of run duration
    q_kf = min(r_routes[1:-1], key=lambda r: abs(float(r["t"]) - dur_run * 0.25))
    u_actual = float(q_kf["t"]) / dur_run
    prog_actual = math.hypot(float(q_kf["x"]), float(q_kf["y"])) / end_mag
    assert prog_actual < u_actual * 0.78, (
        f"Expected ease-in acceleration at u={u_actual:.2f}, got linear/fast progress={prog_actual:.3f}"
    )

    # 3. Obstacle avoidance around a standing defender (< 1.2 m on celebration path)
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg)
    pitch = Pitch(bg_ctx=bg_ctx)
    origin = pitch.logical_to_screen(-42.0, 2.0)
    raw_target = pitch.logical_to_screen(-42.0, 12.0)
    obstacle_mid = pitch.logical_to_screen(-42.0, 7.0)  # Standing right in the middle of the path!
    raw_vec = (raw_target[0] - origin[0], raw_target[1] - origin[1])

    new_dx, new_dy = deflect_celebration_run_around_obstacles(
        run_origin=origin,
        run_vec=raw_vec,
        obstacles=[obstacle_mid],
        pitch=pitch,
        min_clear_m=1.35,
    )
    lx0, ly0 = pitch.screen_to_logical(origin[0], origin[1])
    lx1, ly1 = pitch.screen_to_logical(origin[0] + new_dx, origin[1] + new_dy)
    olx, oly = pitch.screen_to_logical(obstacle_mid[0], obstacle_mid[1])
    clearance_m = _seg_point_dist_2d(olx, oly, lx0, ly0, lx1, ly1)
    assert clearance_m >= 1.20, f"Celebration run failed to clear obstacle: clearance={clearance_m:.2f}m"


def test_multistep_3act_side_view_focus_and_goal_review_continuity():
    import math
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.pitch import Pitch

    pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "goal_side": "away",
        "is_away_goal": True,
        "aspect_ratio": "9:16",
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "cast": {
            "striker": "karaman",
            "passer": "vitalie_becker",
            "gk": "fernandes",
            "defender": "bornauw",
        },
        "steps": [
            {
                "step_type": "flank",
                "actor": "vitalie_becker",
                "secondary_actor": "katic",
                "start_pos": [-15.0, 22.0],
                "target_pos": [-40.0, -8.0],
            },
            {
                "step_type": "aerial_duel",
                "actor": "katic",
                "challenger_id": "bornauw",
                "secondary_actor": "karaman",
                "start_pos": [-40.0, -8.0],
                "target_pos": [-42.0, 2.0],
                "winner": "actor",
            },
            {
                "step_type": "run",
                "actor": "karaman",
                "start_pos": [-35.0, 4.0],
                "target_pos": [-42.0, 2.0],
            },
            {
                "step_type": "finish",
                "actor": "karaman",
                "start_pos": [-42.0, 2.0],
                "finish_type": "volley",
                "finish_target": "goal_middle_high",
                "outcome": "goal",
            },
        ],
    }

    tl12, tl3, _ = build_deadball_3act_timelines(pb, "test_multistep_3act")

    # 1. Act 1 (side_view, away): role hygiene, compact flank spawn (<= 30 m), realistic shot distance,
    #    and post-goal camera tracks player_karaman (never vitalie_becker).
    ents12 = {e["entity_id"]: e for e in tl12.get("entities", [])}
    strikers = [e["entity_id"] for e in tl12.get("entities", []) if e.get("role") == "striker"]
    assert strikers == ["player_karaman"], f"Only true finisher may carry role=='striker', got {strikers}"
    assert ents12["player_vitalie_becker"].get("role") == "passer"

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_sv = resolve_background({"view_id": "side_view", "goal_side": "away"}, paths_cfg)
    pitch_sv = Pitch(bg_ctx=bg_sv)
    vb_sp = ents12["player_vitalie_becker"]["spawn_offset"]
    vb_lx, _ = pitch_sv.screen_to_logical(float(vb_sp["x"]), float(vb_sp["y"]))
    assert abs(52.5 - vb_lx) <= 30.0, f"Flank passer spawned too far from goal line: {abs(52.5 - vb_lx):.1f}m"

    assert float(tl12["goal_event"]["distance_m"]) < 25.0, (
        f"Expected realistic away shot distance (<25m), got {tl12['goal_event']['distance_m']}m"
    )
    t_goal_1 = float(tl12["goal_event"]["t_goal"])
    post_goal_targets = [
        c.get("target_id") for c in (tl12.get("camera_track") or [])
        if float(c.get("t", 0.0)) > t_goal_1 and c.get("target_id")
    ]
    assert post_goal_targets and all(t == "player_karaman" for t in post_goal_targets), (
        f"Post-goal camera must track player_karaman, got {post_goal_targets}"
    )

    # 2. Act 3 (goal_review): both katic and karaman present, continuous pre-shot layoff ball_flight
    #    leading into karaman's shot, and de-clumped ambient players (>= 2.2 m).
    ents3 = {e["entity_id"]: e for e in tl3.get("entities", [])}
    assert "player_katic" in ents3, "player_katic missing from Act-3 goal_review"
    assert "player_karaman" in ents3, "player_karaman missing from Act-3 goal_review"

    t_shot_3 = float(tl3["goal_event"]["t_shot"])
    ball3 = next(p for p in tl3.get("props", []) if p.get("prop_entity_id") == "ball")
    pre_shot_flights = [
        s for s in ball3["mode_timeline"]
        if "flight" in str(s.get("prop_mode_id", ""))
        and float(s["t_end"]) <= t_shot_3 + 0.02
        and (float(s["t_end"]) - float(s["t_start"])) >= 0.35
    ]
    assert pre_shot_flights, f"Expected continuous pre-shot layoff ball_flight before t_shot={t_shot_3}s"
    # Verify pre-shot ball connects continuously into shot start position
    shot_seg_3 = next(
        s for s in ball3["mode_timeline"]
        if abs(float(s["t_start"]) - t_shot_3) <= 0.05 and float(s.get("z_index", 0.0)) > 2000.0
    )
    prev_seg_3 = next(
        s for s in ball3["mode_timeline"]
        if abs(float(s["t_end"]) - float(shot_seg_3["t_start"])) <= 0.05
    )
    gap_px = math.hypot(
        float(prev_seg_3["anim"]["pos"][-1]["x"]) - float(shot_seg_3["anim"]["pos"][0]["x"]),
        float(prev_seg_3["anim"]["pos"][-1]["y"]) - float(shot_seg_3["anim"]["pos"][0]["y"]),
    )
    assert gap_px <= 5.0, f"Ball teleported before Act-3 shot: gap={gap_px:.1f}px"

    amb_plan_3 = tl3.get("ambient_world_plan") or []
    for i in range(len(amb_plan_3)):
        for j in range(i + 1, len(amb_plan_3)):
            if "lx" in amb_plan_3[i] and "lx" in amb_plan_3[j]:
                d_m = math.hypot(
                    float(amb_plan_3[i]["lx"]) - float(amb_plan_3[j]["lx"]),
                    float(amb_plan_3[i]["ly"]) - float(amb_plan_3[j]["ly"]),
                )
                assert d_m >= 2.2, f"Act-3 ambient players clumped ({d_m:.2f}m < 2.2m)"


def test_goal_relative_ssot_front_and_side_broadcast_highlight_and_closeup_no_freeze():
    from pipeline.core.celebration_closeup import compute_effective_closeup_duration
    from pipeline.core.pitch import (
        goal_relative_to_logical,
        logical_to_goal_relative,
    )
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    # 1. Exact round-trip of canonical (goal_dist_m, lateral_m) across all 4 view/side combinations
    for view_id, gs in (
        ("front_view", "home"),
        ("front_view", "away"),
        ("goal_review", "away"),
        ("side_view", "away"),
        ("side_view", "home"),
    ):
        lx, ly = goal_relative_to_logical(10.5, 2.0, view_id, gs)
        gd_back, lat_back = logical_to_goal_relative(lx, ly, view_id, gs)
        assert abs(gd_back - 10.5) < 1e-6 and abs(lat_back - 2.0) < 1e-6
        if view_id == "side_view" and gs == "away":
            assert lx > 0.0, f"side_view(away) must map to +lx half, got {lx}"
        else:
            assert lx < 0.0, f"{view_id}({gs}) must map to -lx half, got {lx}"

    # 2. Multi-step chain resolved in BOTH front_view AND side_view (Broadcast Highlight, goal_side=away)
    #    using canonical {goal_dist_m, lateral_m} as well as raw front_view coordinates:
    #    EVERY active actor must lie cleanly inside [0 .. 2560] (never x < 0!) in front of the attacked goal.
    base_cast = {
        "striker": "karaman",
        "passer": "vitalie_becker",
        "gk": "fernandes",
        "defender": "bornauw",
    }
    goal_rel_steps = [
        {
            "step_type": "flank",
            "actor": "vitalie_becker",
            "secondary_actor": "katic",
            "start_pos": {"goal_dist_m": 26.0, "lateral_m": 20.0},
            "target_pos": {"goal_dist_m": 12.5, "lateral_m": -8.0},
        },
        {
            "step_type": "aerial_duel",
            "actor": "katic",
            "challenger_id": "bornauw",
            "secondary_actor": "karaman",
            "start_pos": {"goal_dist_m": 12.5, "lateral_m": -8.0},
            "target_pos": {"goal_dist_m": 10.5, "lateral_m": 2.0},
            "winner": "actor",
        },
        {
            "step_type": "run",
            "actor": "karaman",
            "start_pos": {"goal_dist_m": 17.5, "lateral_m": 4.0},
            "target_pos": {"goal_dist_m": 10.5, "lateral_m": 2.0},
        },
        {
            "step_type": "finish",
            "actor": "karaman",
            "start_pos": {"goal_dist_m": 10.5, "lateral_m": 2.0},
            "finish_type": "volley",
            "finish_target": "goal_middle_high",
            "outcome": "goal",
        },
    ]
    raw_front_steps = [
        {
            "step_type": "flank",
            "actor": "vitalie_becker",
            "secondary_actor": "katic",
            "start_pos": [-26.5, 20.0],
            "target_pos": [-40.0, -8.0],
        },
        {
            "step_type": "aerial_duel",
            "actor": "katic",
            "challenger_id": "bornauw",
            "secondary_actor": "karaman",
            "start_pos": [-40.0, -8.0],
            "target_pos": [-42.0, 2.0],
            "winner": "actor",
        },
        {
            "step_type": "run",
            "actor": "karaman",
            "start_pos": [-35.0, 4.0],
            "target_pos": [-42.0, 2.0],
        },
        {
            "step_type": "finish",
            "actor": "karaman",
            "start_pos": [-42.0, 2.0],
            "finish_type": "volley",
            "finish_target": "goal_middle_high",
            "outcome": "goal",
        },
    ]

    for label, view_name, gs, steps_in in (
        ("front_view goal_rel", "front_view", "away", goal_rel_steps),
        ("side_view broadcast goal_rel", "side_view", "away", goal_rel_steps),
        ("side_view broadcast raw_front_auto_norm", "side_view", "away", raw_front_steps),
    ):
        pb = {
            "playbook_type": "open_play",
            "view": view_name,
            "goal_side": gs,
            "is_away_goal": (gs == "away"),
            "aspect_ratio": "9:16",
            "home_team": "hamburger_sv",
            "away_team": "schalke_04",
            "attacking_team": "schalke_04",
            "defending_team": "hamburger_sv",
            "cast": base_cast,
            "steps": steps_in,
        }
        tl = generate_timeline_from_playbook(pb)
        assert float(tl["goal_event"]["distance_m"]) < 20.0, (
            f"{label}: shot distance_m={tl['goal_event']['distance_m']}m must be in front of attacked goal"
        )
        active_ids = {"player_vitalie_becker", "player_katic", "player_bornauw", "player_karaman", "player_gk"}
        found = {}
        for ent in tl.get("entities", []):
            eid = ent.get("entity_id")
            if eid in active_ids:
                sx = float((ent.get("spawn_offset") or {}).get("x", -999.0))
                sy = float((ent.get("spawn_offset") or {}).get("y", -999.0))
                found[eid] = (sx, sy)
                assert 0.0 <= sx <= 2560.0, f"{label}: {eid} out-of-bounds x={sx:.1f}"
                assert 0.0 <= sy <= 1440.0, f"{label}: {eid} out-of-bounds y={sy:.1f}"
        assert found.keys() == active_ids, f"{label}: missing actors {active_ids - set(found.keys())}"

    # 3. Act-2 closeup dynamic duration eliminates 1.5s end freeze
    eff_dur, pad_dur = compute_effective_closeup_duration(requested_dur=3.50, frame_count=48, fps=30)
    assert 1.80 <= eff_dur <= 2.10, f"Expected dynamic closeup duration in [1.80, 2.10], got {eff_dur}"
    assert pad_dur <= 0.65, f"Expected minimal freeze pad <= 0.65s, got {pad_dur}"

    # 4. Schema compatibility: player_tracks carrying flat {x, y, goal_dist_m, lateral_m} OR legacy nested world_pos
    pb_tracks = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "cast": base_cast,
        "player_tracks": {
            "p1": {
                "player_id": "karaman",
                "role": "striker",
                "spawn_pos": {"x": 1836.0, "y": 843.0, "goal_dist_m": 10.5, "lateral_m": 2.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "volley",
                        "finish_target": "goal_middle_high",
                        "outcome": "goal",
                        "target_pos": {"x": 1836.0, "y": 843.0, "world_pos": {"goal_dist_m": 10.5, "lateral_m": 2.0}},
                    }
                ],
            }
        },
    }
    tl_tracks = generate_timeline_from_playbook(pb_tracks)
    assert tl_tracks["goal_event"]["is_goal"] is True
    assert float(tl_tracks["goal_event"]["distance_m"]) < 20.0

    # 5. Goalkeeper guard: insert_hub_bridges_into_timeline must NEVER add bind_run_to_idle to a GK
    from pipeline.core.action_hubs import insert_hub_bridges_into_timeline
    gk_tl = {
        "entities": [
            {
                "entity_id": "player_fernandes",
                "entity_type": "player",
                "player_id": "fernandes",
                "role": "support",
                "kit_id": "gk_home",
                "view": "CAM_side_right",
                "actions": [
                    {"action_id": "fast_run", "duration_sec": 1.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.0, "x": 50.0, "y": 0.0}]},
                    {"action_id": "idle", "duration_sec": 1.5, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.5, "x": 0.0, "y": 0.0}]},
                ],
            }
        ]
    }
    insert_hub_bridges_into_timeline(gk_tl)
    gk_act_ids = [a["action_id"] for a in gk_tl["entities"][0]["actions"]]
    assert "bind_run_to_idle" not in gk_act_ids and "bind_idle_to_run" not in gk_act_ids, (
        f"Goalkeeper must never receive field-player hub bridges: {gk_act_ids}"
    )


def test_auto_offside_defensive_line_and_min_separation_1_4m():
    import math
    from pipeline.core.tactical_ambient import (
        build_unified_ambient_world_plan,
        enforce_all_players_min_separation,
    )
    from pipeline.core.pitch import Pitch

    # 1. Automatische Abseitslinie: Tiefster Verteidiger immer <= deepest_att_dist - 1.2 m
    class _DummyStep:
        def __init__(self, stype, sp, tp=None):
            self.step_type = stype
            self.start_pos = sp
            self.target_pos = tp
            self.rebound_pos = None
            self.receiver_start_pos = None

    class _DummyPB:
        playbook_type = "open_play"
        play_pattern = "regular_play"
        steps = [_DummyStep("finish", [-43.0, 1.5])]  # Stürmer 9.5 m vor Home-Tor (-52.5)

    plan = build_unified_ambient_world_plan(
        playbook=_DummyPB(),
        playbook_type="open_play",
        density="full",
        goal_x=-52.5,
        direction=-1.0,
        ball_l_fallback=(-43.0, 1.5),
    )
    def_slots = [s for s in plan["slots"] if s["role"] == "defender"]
    assert def_slots, "Expected defender slots in unified ambient plan"
    deepest_def_dist = min(abs(-52.5 - float(s["lx"])) for s in def_slots)
    assert deepest_def_dist <= 9.5 - 1.2 + 0.05, (
        f"Deepest defender ({deepest_def_dist:.2f} m) must be >= 1.2 m closer to own goal than striker (9.5 m)"
    )

    # 2. Harter Mindestabstand >= 1.4 m zwischen zwei Spielern (inkl. Lauf-Endposition wie #15/#35 in #37)
    class _LinearPitch:
        def screen_to_logical(self, sx, sy):
            return ((sx - 1280.0) / 50.0, (sy - 720.0) / 50.0)

        def logical_to_screen(self, lx, ly):
            return (1280.0 + lx * 50.0, 720.0 + ly * 50.0)

    pitch = _LinearPitch()
    ents = [
        {
            "entity_id": "player_kofane",
            "entity_type": "player",
            "spawn_offset": {"x": 1200.0, "y": 900.0},
            "actions": [
                {"action_id": "fast_run", "duration_sec": 0.5, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.5, "x": 80.0, "y": 0.0}]},
                {"action_id": "powershot_r", "duration_sec": 1.2, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.2, "x": 0.0, "y": 0.0}]},
            ],
        },
        {
            "entity_id": "player_oermann",
            "entity_type": "player",
            "spawn_offset": {"x": 1280.0, "y": 900.0},  # Exakt auf Kofanes Schusspunkt!
            "actions": [
                {"action_id": "header", "duration_sec": 1.5, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.5, "x": 0.0, "y": 0.0}]},
            ],
        },
    ]
    moved = enforce_all_players_min_separation(ents, pitch, min_dist_m=1.45, protected_eids={"player_kofane"})
    assert moved > 0
    k_end = pitch.screen_to_logical(ents[0]["spawn_offset"]["x"] + 80.0, ents[0]["spawn_offset"]["y"])
    o_end = pitch.screen_to_logical(ents[1]["spawn_offset"]["x"], ents[1]["spawn_offset"]["y"])
    sep_m = math.hypot(k_end[0] - o_end[0], k_end[1] - o_end[1])
    assert sep_m >= 1.4, f"Expected >= 1.4 m separation at shot contact, got {sep_m:.2f} m"


def test_pro_defense_keypoint_directives_mark_tight_and_tackle():
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "home",
        "home_team": "hamburger_sv",
        "away_team": "schalke_04",
        "attacking_team": "schalke_04",
        "defending_team": "hamburger_sv",
        "home_kit": "home",
        "away_kit": "home",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_mode": "pro",
        "defense_directives": [
            {
                "id": "def_1",
                "preset": "offside_line",
                "start_pos": {"goal_dist_m": 8.5, "lateral_m": -3.0},
                "behavior": "mark_tight",
                "target_attacker": "karaman",
                "trigger_step": 0,
            },
            {
                "id": "def_2",
                "preset": "man_mark",
                "start_pos": {"goal_dist_m": 12.0, "lateral_m": 2.5},
                "behavior": "tackle",
                "target_attacker": "karaman",
                "trigger_step": 1,
            },
        ],
        "cast": {"striker": "karaman", "passer": "katic", "gk": "fernandes"},
        "steps": [
            {
                "step_type": "carry",
                "actor": "karaman",
                "start_pos": {"goal_dist_m": 18.0, "lateral_m": -1.5},
                "target_pos": {"goal_dist_m": 11.5, "lateral_m": 0.5},
            },
            {
                "step_type": "finish",
                "actor": "karaman",
                "start_pos": {"goal_dist_m": 11.5, "lateral_m": 0.5},
                "finish_type": "power",
                "finish_target": "goal_right_down",
                "outcome": "goal",
            },
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    assert tl.get("metadata", {}).get("defense_mode") == "pro"
    pro_defs = {e["entity_id"]: e for e in tl["entities"] if str(e.get("entity_id", "")).startswith("player_pro_def_")}
    assert "player_pro_def_1" in pro_defs
    assert "player_pro_def_2" in pro_defs

    acts_1 = [a["action_id"] for a in pro_defs["player_pro_def_1"]["actions"]]
    acts_2 = [a["action_id"] for a in pro_defs["player_pro_def_2"]["actions"]]
    assert "jockey_defend" in acts_1, f"mark_tight defender should perform jockey_defend: {acts_1}"
    assert "jockey_defend" in acts_2, f"Weg B: legacy tackle directive falls back to jockey_defend: {acts_2}"

    step_times = tl["metadata"]["step_start_times"]
    assert pro_defs["player_pro_def_2"]["defense_directive"]["trigger_t"] == step_times[1]


def test_post_rebound_second_finish_timing_no_early_raise_arms():
    from pipeline.core.director_overrides import DirectorOverrideRequest, build_director_override_playbook
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    base_ev = {
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "home_team": "koeln",
        "away_team": "rb_leipzig",
        "attacking_team": "rb_leipzig",
        "defending_team": "koeln",
        "shooter_id": "nusa",
        "goalkeeper_id": "schwaebe",
        "minute": "45+1",
        "score_home": 0,
        "score_away": 0,
        "run_mode": "competitive_mode",
    }
    ov = DirectorOverrideRequest(
        scene_origin="cross_header_post_rebound",
        assist_side="left",
        passer_id="raum",
        first_shooter_id="orban",
        shooter_id="nusa",
        finish_type="tap_in",
        target_grid="bottom_right",
    )
    _, pb = build_director_override_playbook(
        base_ev,
        ov,
        fixture_ctx={"home_kit": "home", "away_kit": "home", "home_gk_kit": "gk_home", "away_gk_kit": "gk_home"},
        project_root=ROOT,
    )
    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_rebound_22", eff_face_mode="stylized")
    ge = tl12["goal_event"]
    nusa = next(e for e in tl12["entities"] if e["entity_id"] == "player_nusa")
    t_acc = 0.0
    t_kick_act = None
    t_raise = None
    act_names = []
    for a in nusa["actions"]:
        aid = a["action_id"]
        act_names.append(aid)
        if aid in ("pass_r", "pass_l", "powershot_r", "powershot_l") and t_kick_act is None:
            t_kick_act = t_acc
        if aid == "raise_arms" and t_raise is None:
            t_raise = t_acc
        t_acc += float(a["duration_sec"])

    assert "header" not in act_names, f"Rebound tap_in shooter must not inherit Step-0 flank header: {act_names}"
    assert t_kick_act is not None
    assert float(ge["t_shot"]) >= t_kick_act, f"t_shot ({ge['t_shot']}) must be >= kick action start ({t_kick_act})"
    assert t_raise is not None and t_raise > float(ge["t_goal"]), (
        f"raise_arms ({t_raise}) must never start before t_goal ({ge['t_goal']})"
    )


def test_r3_side_view_away_camera_no_pre_shot_jump_and_flash_lt_separated():
    """R3 Fix 3: side_view away camera must not jump > 150 px/0.1s before t_shot, and lower_third starts after goal_flash."""
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.timeline_to_composite import generate_composite_job
    from config.path_resolver import load_paths_config

    ev = MatchEventPayload(
        event_type="open_play",
        shot_modifier="through_ball",
        coord_system="statsbomb_120_80",
        start_x=86.0,
        start_y=34.0,
        end_x=101.0,
        end_y=42.0,
        target="goal_right_corner",
        finish_type="finesse",
        outcome="goal",
        passer_id="baku",
        shooter_id="gomis",
        goalkeeper_id="atubolu",
        defender_id="collins",
        home_team="eintracht_frankfurt",
        away_team="rb_leipzig",
        attacking_team="rb_leipzig",
        defending_team="eintracht_frankfurt",
        home_kit="home",
        away_kit="away",
        view="side_view",
        aspect_ratio="9:16",
        ambient_crowd="light",
        broadcast_overlay_style="bundesliga_creator",
        commentary_enabled=False,
    )
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    pb["face_mode"] = "stylized"
    pb["goal_side"] = "away"
    pb["is_away_goal"] = True
    tl = generate_timeline_from_playbook(pb)
    t_shot = float((tl.get("goal_event") or {}).get("t_shot") or 1.9)
    cam = tl.get("camera_track") or []
    for a, b in zip(cam, cam[1:]):
        dt = float(b["t"]) - float(a["t"])
        if float(b["t"]) < t_shot - 0.05 and 0.0 < dt <= 0.15:
            dx = abs(float(b["x"]) - float(a["x"]))
            assert dx <= 150.0, f"Pre-shot camera jump {dx:.1f} px in {dt:.2f}s at t={a['t']}->{b['t']} (t_shot={t_shot})"

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json", face_mode="stylized")
    comp = generate_composite_job(tl, paths_cfg)
    ui = comp.get("ui_elements") or []
    gf = next((u for u in ui if u.get("sub_type") == "creator_goal_flash"), None)
    lt = next((u for u in ui if u.get("sub_type") == "goal_lower_third"), None)
    assert gf is not None and lt is not None
    t_goal = float((tl.get("goal_event") or {}).get("t_goal") or 2.5)
    gf_end = float(gf.get("t_end") or (float(gf.get("t_start", t_goal)) + 1.5))
    assert float(lt["t_start"]) >= gf_end, f"goal_lower_third ({lt['t_start']}) overlaps creator_goal_flash end ({gf_end})"


def test_r3_open_play_gk_save_never_jumps_before_t_shot():
    """R3 Fix 4: Open Play GK save dive must never start before t_shot."""
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    ev = MatchEventPayload(
        event_type="open_play",
        shot_modifier="long_shot",
        coord_system="statsbomb_120_80",
        start_x=88.0,
        start_y=36.0,
        end_x=97.0,
        end_y=40.0,
        target="goal_left_corner",
        finish_type="power",
        outcome="save",
        passer_id="chaibi",
        shooter_id="burkardt",
        goalkeeper_id="vandevoordt",
        defender_id="esteve",
        home_team="eintracht_frankfurt",
        away_team="rb_leipzig",
        attacking_team="eintracht_frankfurt",
        defending_team="rb_leipzig",
        home_kit="home",
        away_kit="away",
        aspect_ratio="9:16",
        ambient_crowd="light",
        commentary_enabled=False,
    )
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    pb["face_mode"] = "stylized"
    tl = generate_timeline_from_playbook(pb)
    # Find shot start from shooter action or ball flight
    shooter = next(e for e in tl["entities"] if e.get("player_id") == "burkardt")
    t_acc = 0.0
    t_shot = None
    for a in shooter["actions"]:
        if "powershot" in str(a.get("action_id", "")):
            ev_c = next((ev_i for ev_i in (a.get("events") or []) if "contact" in str(ev_i.get("event_id", ""))), None)
            t_shot = t_acc + (float(ev_c["frame"]) / 30.0 if ev_c else 0.433)
            break
        t_acc += float(a.get("duration_sec", 0.0))
    assert t_shot is not None
    gk = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
    t_gk = 0.0
    t_jump = None
    for a in gk["actions"]:
        if str(a.get("action_id", "")).startswith(("gk_jump_", "gk_block_")):
            t_jump = t_gk
            break
        t_gk += float(a.get("duration_sec", 0.0))
    assert t_jump is not None
    assert t_jump >= t_shot - 0.01, f"GK jumped before t_shot: t_jump={t_jump:.3f} < t_shot={t_shot:.3f}"


def test_r3_kit_clash_auto_resolves_sge_vs_rbl_and_keeps_fcb_vs_svw():
    """R3 Fix 5: SGE:home (#E1000F) vs RBL:away (#DD0741) switches away_kit to white 'home'; FCB:home vs SVW:away stays unchanged."""
    from pipeline.playbook_helpers import resolve_kit_clash

    clash_pb = {
        "home_team": "eintracht_frankfurt",
        "away_team": "rb_leipzig",
        "home_kit": "home",
        "away_kit": "away",
        "face_mode": "stylized",
    }
    res_clash = resolve_kit_clash(clash_pb, ROOT)
    assert res_clash["home_kit"] == "home"
    assert res_clash["away_kit"] == "home", f"Expected RBL to switch to white 'home' kit, got {res_clash}"

    ok_pb = {
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "home_kit": "home",
        "away_kit": "away",
        "face_mode": "stylized",
    }
    res_ok = resolve_kit_clash(ok_pb, ROOT)
    assert res_ok["home_kit"] == "home" and res_ok["away_kit"] == "away"


def test_gk_guard_remaps_attacking_gk_to_defending_club():
    """[GK_GUARD] Remaps attacking team's GK ('kobel') to defending_team's GK ('bayern_muenchen')."""
    from pipeline.resolvers.gk_resolver import _resolve_gk_club_and_kit

    pb = {
        "home_team": "borussia_dortmund",
        "away_team": "bayern_muenchen",
        "attacking_team": "borussia_dortmund",
        "defending_team": "bayern_muenchen",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "face_mode": "stylized",
        "cast": {"gk": "kobel"},
    }
    gk_id, gk_club, _, _ = _resolve_gk_club_and_kit(pb, bg_ctx={"paths_cfg": {"project_root": str(ROOT)}})
    assert gk_club == "bayern_muenchen"
    assert gk_id != "kobel"


def test_defender_block_rebound_finish_and_single_block_regression():
    """Pfad C: defender_block followed by 2nd finish produces rebound goal with 0 preflight errors;
    single defender_block without follow-up remains a non-goal end-step; no duplicate ball key_times.
    """
    from config.path_resolver import load_paths_config
    from engine.pipeline.core.preflight_audit import audit_scene_artifacts
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.timeline_to_composite import generate_composite_job

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json", face_mode="stylized")

    # 1. defender_block -> run -> finish(goal) with deliberately wrong cast.gk='kobel'
    pb_reb = {
        "playbook_type": "open_play",
        "out_name": "test_defblock_rebound",
        "view": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "aspect_ratio": "9:16",
        "face_mode": "stylized",
        "home_team": "borussia_dortmund",
        "away_team": "bayern_muenchen",
        "attacking_team": "borussia_dortmund",
        "defending_team": "bayern_muenchen",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "commentary_enabled": False,
        "audio_enabled": False,
        "ambient_crowd": "off",
        "defense_behavior_model": "compact_back4",
        "cast": {"passer": "chukwuemeka", "striker": "guirassy", "gk": "kobel", "defender": "tah"},
        "steps": [
            {"step_type": "carry", "actor": "chukwuemeka", "start_pos": {"x": 1460.0, "y": 870.0}, "target_pos": {"x": 1620.0, "y": 865.0}, "speed": 6.0},
            {"step_type": "finish", "actor": "chukwuemeka", "finish_type": "power", "finish_target": "goal_right_down", "outcome": "defender_block", "block_direction": "ins_feld", "target_pos": {"x": 1740.0, "y": 900.0}},
            {"step_type": "run", "actor": "guirassy", "start_pos": {"x": 1440.0, "y": 920.0}, "target_pos": {"x": 1740.0, "y": 900.0}, "speed": 6.5},
            {"step_type": "finish", "actor": "guirassy", "finish_type": "power", "finish_target": "goal_left_corner", "outcome": "goal"},
        ],
    }
    tl_reb = generate_timeline_from_playbook(pb_reb)
    ge = tl_reb.get("goal_event") or {}
    assert ge.get("is_goal") is True
    assert ge.get("is_rebound") is True
    gk_ent = next(e for e in tl_reb["entities"] if e.get("entity_id") == "player_gk")
    assert gk_ent["club_id"] == "bayern_muenchen" and gk_ent["player_id"] != "kobel"

    job_reb = generate_composite_job(tl_reb, paths_cfg)
    rep = audit_scene_artifacts(job_reb, timeline=tl_reb, playbook=pb_reb, project_root=ROOT, check_assets=True)
    assert rep.error_count == 0, f"Expected 0 preflight errors on defender_block->rebound, got:\n{rep.format_brief()}"

    # Deduplicated post-goal ball key_times (no duplicate <= 1e-3s timestamps)
    for L in job_reb.get("layers") or []:
        if L.get("entity_id") == "ball":
            pts = (L.get("anim") or {}).get("pos") or []
            for a, b in zip(pts, pts[1:]):
                assert abs(float(b["t"]) - float(a["t"])) > 1e-4, f"Duplicate ball keyframe in {L.get('name')}: {a['t']} vs {b['t']}"

    # 2. Regression: single defender_block without 2nd finish remains non-goal end-step
    pb_single = {
        **pb_reb,
        "out_name": "test_defblock_single",
        "steps": [
            {"step_type": "carry", "actor": "chukwuemeka", "start_pos": {"x": 1460.0, "y": 870.0}, "target_pos": {"x": 1620.0, "y": 865.0}, "speed": 6.0},
            {"step_type": "finish", "actor": "chukwuemeka", "finish_type": "power", "finish_target": "goal_right_down", "outcome": "defender_block", "block_direction": "ins_feld"},
        ],
    }
    tl_single = generate_timeline_from_playbook(pb_single)
    assert bool((tl_single.get("goal_event") or {}).get("is_goal", False)) is False


def test_finish_gk_block_run_finish_volley_rebound_chain_and_single_save_regression():
    """Verifies carry -> flank -> finish(gk_block, rebound_pos) -> run(0px) -> finish(volley, goal):
    - all 5 steps preserved in metadata.camera_steps (both finishes resolved)
    - goal_event.is_goal == True and render.outcome == 'goal'
    - rebound arrives at configured rebound_pos (1253.3, 726.7)
    - preflight errors == 0
    - regression: single finish(gk_block) without 2nd finish remains save with render.outcome=='gk_block'.
    """
    from config.path_resolver import load_paths_config
    from engine.pipeline.core.preflight_audit import audit_scene_artifacts
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.timeline_to_composite import generate_composite_job

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json", face_mode="stylized")

    pb_chain = {
        "playbook_type": "open_play",
        "out_name": "test_rebound_run_bridge",
        "view": "front_view",
        "goal_side": "away",
        "is_away_goal": True,
        "aspect_ratio": "9:16",
        "face_mode": "stylized",
        "home_team": "borussia_dortmund",
        "away_team": "bayern_muenchen",
        "attacking_team": "borussia_dortmund",
        "defending_team": "bayern_muenchen",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "commentary_enabled": False,
        "audio_enabled": False,
        "ambient_crowd": "off",
        "cast": {"passer": "chukwuemeka", "striker": "schlotterbeck", "gk": "urbig", "defender": "tah"},
        "player_tracks": {
            "p1": {
                "player_id": "chukwuemeka",
                "role": "passer",
                "spawn_pos": {"x": 908, "y": 929},
                "actions": [
                    {"action_type": "carry", "target_pos": {"x": 928, "y": 879}},
                    {"action_type": "flank", "target_actor": "p2", "target_pos": {"x": 1283, "y": 790}},
                ],
            },
            "p2": {
                "player_id": "schlotterbeck",
                "role": "striker",
                "spawn_pos": {"x": 1146, "y": 852},
                "actions": [
                    {"action_type": "run", "target_pos": {"x": 1283, "y": 790}},
                    {"action_type": "finish", "finish_type": "header", "finish_target": "goal_right_down", "outcome": "gk_block", "block_direction": "ins_feld", "target_pos": {"x": 1253.3, "y": 726.7}},
                    {"action_type": "run", "target_pos": {"x": 1253.3, "y": 726.7}},
                    {"action_type": "finish", "finish_type": "volley", "finish_target": "goal_left_corner", "outcome": "goal"},
                ],
            },
        },
    }
    tl = generate_timeline_from_playbook(pb_chain)
    cam_steps = (tl.get("metadata") or {}).get("camera_steps") or []
    assert len(cam_steps) == 5, f"Expected 5 camera_steps, got {cam_steps}"
    assert [s["step_type"] for s in cam_steps] == ["carry", "flank", "finish", "run", "finish"]

    ge = tl.get("goal_event") or {}
    assert ge.get("is_goal") is True
    assert ge.get("is_rebound") is True
    assert (tl.get("render") or {}).get("outcome") == "goal"

    job = generate_composite_job(tl, paths_cfg)
    assert not any(u.get("sub_type") == "nongoal_lower_third" for u in (job.get("ui_elements") or []))
    # Verify rebound ball segment arrives at configured rebound_pos ground_y=726.7 (x offset to kicking foot for volley)
    ball_pts = [
        pt for L in (job.get("layers") or []) if L.get("entity_id") == "ball"
        for pt in ((L.get("anim") or {}).get("pos") or [])
    ]
    assert any(
        abs(float(p["x"]) - 1253.3) <= 110.0
        and abs(float(p.get("ground_y", p["y"])) - 726.7) <= 2.0
        and float(p["y"]) < float(p.get("ground_y", p["y"])) - 20.0
        for p in ball_pts
    ), (
        "Expected rebound volley ball to arrive at configured rebound_pos (ground_y=726.7) at kicking-foot height"
    )

    rep = audit_scene_artifacts(job, timeline=tl, playbook=pb_chain, project_root=ROOT, check_assets=True)
    assert rep.error_count == 0, f"Expected 0 preflight errors, got:\n{rep.format_brief()}"

    # Regression: single finish(gk_block) without 2nd finish remains save + consistent render.outcome
    pb_save = {
        **pb_chain,
        "out_name": "test_single_gk_block_save",
        "outcome": "goal",  # Deliberately stale header outcome to verify render.outcome sync!
        "player_tracks": {
            "p1": pb_chain["player_tracks"]["p1"],
            "p2": {
                **pb_chain["player_tracks"]["p2"],
                "actions": pb_chain["player_tracks"]["p2"]["actions"][:2],
            },
        },
    }
    tl_save = generate_timeline_from_playbook(pb_save)
    assert (tl_save.get("goal_event") or {}).get("is_goal") is False
    assert (tl_save.get("goal_event") or {}).get("outcome") == "gk_block"
    assert (tl_save.get("render") or {}).get("outcome") == "gk_block"


def test_rebound_3act_physics_gk_bounds_ball_bridge_and_finish_label():
    """Regression for api_job_1798234482079948300: side_view:away + goal_review rebound volley."""
    import math
    from config.path_resolver import load_paths_config
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.preflight_audit import audit_scene_artifacts
    from pipeline.resolvers.ui_resolver import calculate_goal_distance_and_finish_label
    from pipeline.timeline_to_composite import generate_composite_job

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json", face_mode="stylized")
    pb_3act = {
        "playbook_type": "open_play",
        "out_name": "test_rebound_3act_physics",
        "view_id": "side_view",
        "goal_side": "away",
        "home_team": "borussia_dortmund",
        "away_team": "bayern_muenchen",
        "attacking_team": "borussia_dortmund",
        "defending_team": "bayern_muenchen",
        "home_kit": "home",
        "away_kit": "home",
        "face_mode": "stylized",
        "outcome": "goal",
        "body_part": "head",  # Deliberately stale body_part from 1st finish!
        "cast": {
            "passer": "chukwuemeka",
            "striker": "schlotterbeck",
            "gk": "urbig",
            "defender": "tah",
        },
        "player_tracks": {
            "p1": {
                "player_id": "chukwuemeka",
                "role": "passer",
                "spawn_pos": {"x": 1233.3, "y": 816.3},
                "actions": [
                    {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 1387.9, "y": 816.4}},
                    {"action_type": "flank", "flight_dur": 0.78, "target_actor": "p2", "target_pos": {"x": 1740.3, "y": 871.5}},
                ],
            },
            "p2": {
                "player_id": "schlotterbeck",
                "role": "striker",
                "spawn_pos": {"x": 1486.8, "y": 848.7},
                "actions": [
                    {"action_type": "run", "speed": 6.5, "action_override": "fast_run", "target_pos": {"x": 1740.3, "y": 871.5}},
                    {"action_type": "finish", "finish_type": "header", "action_override": "header", "finish_target": "goal_right_down", "outcome": "gk_block", "block_direction": "ins_feld", "target_pos": {"x": 2031.7, "y": 865.7}},
                    {"action_type": "run", "action_override": "fast_run", "target_pos": {"x": 2031.7, "y": 865.7}},
                    {"action_type": "finish", "finish_type": "volley", "finish_foot": "right", "finish_target": "goal_left_corner", "outcome": "goal"},
                ],
            },
        },
    }

    tl12, tl3, _meta = build_deadball_3act_timelines(pb_3act, "test_rebound_3act_physics")

    # 1. Finish label reflects actual 2nd finish (volley -> DIREKTABNAHME, never KOPFBALL!)
    ge12 = tl12["goal_event"]
    assert ge12["finish_label"] == "DIREKTABNAHME", f"Expected DIREKTABNAHME, got {ge12['finish_label']}"
    assert float(ge12["distance_m"]) < 6.0, f"Expected realistic rebound distance (<6m), got {ge12['distance_m']}"
    _d_ui, _lbl_ui = calculate_goal_distance_and_finish_label({"goal_event": ge12, "body_part": "head"})
    assert _lbl_ui == "DIREKTABNAHME", f"Stale body_part='head' must not override rebound finish_label, got {_lbl_ui}"

    # 2. Rebound fast_run duration & speed cap + zero volley slideback in act12 and act3
    for tag, tl in (("act12", tl12), ("act3", tl3)):
        sch = next(e for e in tl["entities"] if e["entity_id"] == "player_schlotterbeck")
        volley_act = next(a for a in sch["actions"] if "volley" in str(a["action_id"]).lower())
        vr0, vr1 = volley_act["routes"][0], volley_act["routes"][-1]
        v_slide = math.hypot(vr1["x"] - vr0["x"], vr1["y"] - vr0["y"])
        assert v_slide <= 30.0, f"[{tag}] volley slideback too large: {v_slide:.1f}px"

        for a in sch["actions"]:
            if a["action_id"] == "fast_run":
                r0, r1 = a["routes"][0], a["routes"][-1]
                spd = math.hypot(r1["x"] - r0["x"], r1["y"] - r0["y"]) / max(0.001, float(a["duration_sec"]))
                assert spd <= 550.0, f"[{tag}] fast_run teleport speed: {spd:.0f}px/s (dur={a['duration_sec']})"

        # 3. Zero ball time gap before volley contact_frame
        ball = next(p for p in tl["props"] if "ball" in str(p.get("prop_id", "")).lower())
        segs = ball["mode_timeline"]
        for i in range(1, len(segs)):
            gap = float(segs[i]["t_start"]) - float(segs[i - 1]["t_end"])
            assert gap <= 0.02, f"[{tag}] ball gap {gap:.3f}s between seg {i-1} and {i}"

    # 4. side_view GK dive stays within goal bounds (not +70px behind goal line / +80px past near post)
    gk12 = next(e for e in tl12["entities"] if e["entity_id"] == "player_gk")
    gk_jump12 = next(
        a for a in gk12["actions"]
        if any(p in str(a["action_id"]).lower() for p in ("gk_save_rebound", "gk_jump", "gk_block"))
    )
    jr0, jr1 = gk_jump12["routes"][0], gk_jump12["routes"][-1]
    assert abs(jr1["x"] - jr0["x"]) <= 45.0, f"side_view GK dive dx too large: {jr1['x'] - jr0['x']:.1f}px"
    assert abs(jr1["y"] - jr0["y"]) <= 45.0, f"side_view GK dive dy too large: {jr1['y'] - jr0['y']:.1f}px"
    gk_freeze12 = gk12["actions"][-1]
    if "roll_to_sit" in str(gk_freeze12.get("action_id", "")).lower():
        assert int(gk_freeze12.get("start_frame", 0)) == 84
    else:
        assert gk_freeze12["action_id"] == "gk_idle"
    assert gk_freeze12["routes"][0]["x"] == gk_freeze12["routes"][-1]["x"]
    assert gk_freeze12["routes"][0]["y"] == gk_freeze12["routes"][-1]["y"]

    # 5. act3 includes full header (sf=1) and full flat block dive (gk_block_short_l for goal_right_down, dur >= 0.9s)
    sch3 = next(e for e in tl3["entities"] if e["entity_id"] == "player_schlotterbeck")
    hdr3 = next(a for a in sch3["actions"] if a["action_id"] == "header")
    assert int(hdr3.get("start_frame") or 1) == 1, f"act3 header cut mid-action: sf={hdr3.get('start_frame')}"
    gk3 = next(e for e in tl3["entities"] if e["entity_id"] == "player_gk")
    gkj3 = next(
        a for a in gk3["actions"]
        if any(p in str(a["action_id"]).lower() for p in ("gk_save_rebound", "gk_block", "gk_jump"))
    )
    assert gkj3["action_id"] in ("gk_save_rebound_l", "gk_block_short_l"), (
        f"Expected gk_save_rebound_l (urbig pilot) or gk_block_short_l in goal_review, got {gkj3['action_id']}"
    )
    assert float(gkj3["duration_sec"]) >= 0.9, f"act3 gk dive cut too short: dur={gkj3['duration_sec']}"

    # 6. Preflight clean on both act12 and act3
    for tag, tl in (("act12", tl12), ("act3", tl3)):
        job = generate_composite_job(tl, paths_cfg)
        rep = audit_scene_artifacts(job, timeline=tl, playbook=pb_3act, project_root=ROOT, check_assets=True)
        assert rep.error_count == 0, f"[{tag}] preflight errors:\n{rep.format_brief()}"

    # 7. Ease-In -> Cruise -> Ease-Out run curves & sprint start >= t_gk_block + parabolic rebound ball (0s X-stall)
    sch12 = next(e for e in tl12["entities"] if e["entity_id"] == "player_schlotterbeck")
    # Find rebound run chain (bind_idle_to_run -> fast_run -> bind_run_to_idle after header)
    hdr_idx = next(idx for idx, a in enumerate(sch12["actions"]) if a["action_id"] == "header")
    t_cur = 0.0
    reb_run_start_t = None
    reb_chain = []
    for idx, a in enumerate(sch12["actions"]):
        if idx > hdr_idx and a["action_id"] in ("bind_idle_to_run", "fast_run", "bind_run_to_idle"):
            if reb_run_start_t is None:
                reb_run_start_t = t_cur
            reb_chain.append(a)
            if a["action_id"] == "bind_run_to_idle":
                break
        t_cur += float(a["duration_sec"])
    assert [a["action_id"] for a in reb_chain] == ["bind_idle_to_run", "fast_run", "bind_run_to_idle"]
    assert all(len(a.get("routes") or []) >= 6 for a in reb_chain), "Expected >= 6 route keyframes per run segment"

    def _seg_v(rs, i0, i1):
        return math.hypot(rs[i1]["x"] - rs[i0]["x"], rs[i1]["y"] - rs[i0]["y"]) / max(1e-4, rs[i1]["t"] - rs[i0]["t"])

    v_start = _seg_v(reb_chain[0]["routes"], 0, 1)
    v_cruise = _seg_v(reb_chain[1]["routes"], 1, 2)
    v_end = _seg_v(reb_chain[2]["routes"], -2, -1)
    assert v_start < v_cruise * 0.75, f"bind_idle_to_run must ease in: v_start={v_start:.1f} vs cruise={v_cruise:.1f}"
    assert v_end < v_cruise * 0.75, f"bind_run_to_idle must ease out: v_end={v_end:.1f} vs cruise={v_cruise:.1f}"

    # Verify volley_r stays on CAM_side_right in side_view
    volley12 = next(a for a in sch12["actions"] if "volley" in str(a["action_id"]).lower())
    assert volley12.get("view") == "CAM_side_right", f"Expected volley_r@CAM_side_right, got {volley12.get('view')}"

    # Check ball segments: curved initial shot (>= 10 KF) & monotonic parabolic rebound (>= 15 KF, max X-stall <= 0.05s)
    ball12 = next(p for p in tl12["props"] if "ball" in str(p.get("prop_id", "")).lower())
    t_shot12 = float(tl12["goal_event"]["t_shot"])
    reb_seg = next(s for s in ball12["mode_timeline"] if abs(float(s["t_end"]) - t_shot12) <= 0.02)
    t_gk_block = float(reb_seg["t_start"])
    assert reb_run_start_t is not None and reb_run_start_t >= t_gk_block, (
        f"Rebound sprint started before GK block: {reb_run_start_t:.3f} < {t_gk_block:.3f}"
    )
    init_shot_seg = next(s for s in ball12["mode_timeline"] if abs(float(s["t_end"]) - t_gk_block) <= 0.02)
    assert len((init_shot_seg.get("anim") or {}).get("pos") or []) >= 10, "Initial shot must be curved (>= 10 KF)"

    reb_pos = (reb_seg.get("anim") or {}).get("pos") or []
    assert len(reb_pos) >= 15, f"Rebound flight must have >= 15 KF, got {len(reb_pos)}"
    max_stall = 0.0
    cur_stall = 0.0
    for k in range(1, len(reb_pos)):
        dt_k = float(reb_pos[k]["t"]) - float(reb_pos[k - 1]["t"])
        dx_k = abs(float(reb_pos[k]["x"]) - float(reb_pos[k - 1]["x"]))
        if dx_k < 0.05:
            cur_stall += dt_k
            max_stall = max(max_stall, cur_stall)
        else:
            cur_stall = 0.0
    assert max_stall <= 0.05, f"Ball X-stalled/levitated for {max_stall:.3f}s (> 0.05s) during rebound"

    # 8. Shared 3D Camera SSOT GK parity across act12 (side_view:away) and act3 (goal_review):
    #    - Unproject both GK landing points via `camera_3d.unproject_to_plane` into FIFA pitch meters
    #    - Verify both forward depth (`fwd_m` in front of goal line) and lateral goal fraction (`|gy_norm|`, FIFA y_m)
    from engine.pipeline.core.camera_3d import goal_norm_to_y_m, unproject_to_plane

    gk12_end_x = float(gk12["spawn_offset"]["x"]) + sum(
        (a["routes"][-1]["x"] - a["routes"][0]["x"]) for a in gk12["actions"] if len(a.get("routes") or []) >= 2
    )
    gk12_end_y = float(gk12["spawn_offset"]["y"]) + sum(
        (a["routes"][-1]["y"] - a["routes"][0]["y"]) for a in gk12["actions"] if len(a.get("routes") or []) >= 2
    )
    gk3_end_x = float(gk3["spawn_offset"]["x"]) + sum(
        (a["routes"][-1]["x"] - a["routes"][0]["x"]) for a in gk3["actions"] if len(a.get("routes") or []) >= 2
    )
    gk3_end_y = float(gk3["spawn_offset"]["y"]) + sum(
        (a["routes"][-1]["y"] - a["routes"][0]["y"]) for a in gk3["actions"] if len(a.get("routes") or []) >= 2
    )

    x12_m, y12_m = unproject_to_plane("side_view_away", gk12_end_x, gk12_end_y)
    x3_m, y3_m = unproject_to_plane("goal_review", gk3_end_x, gk3_end_y)
    gk12_fwd_m = 52.5 - x12_m
    gk3_fwd_m = x3_m - (-52.5)
    assert 0.85 <= gk12_fwd_m <= 1.35, f"act12 GK depth out of safe pre-line bounds: fwd_m={gk12_fwd_m:.2f}m"
    assert 0.85 <= gk3_fwd_m <= 1.35, f"act3 GK depth out of safe pre-line bounds: fwd_m={gk3_fwd_m:.2f}m"
    assert abs(gk12_fwd_m - gk3_fwd_m) <= 0.15, f"3D GK depth parity mismatch: act12={gk12_fwd_m:.2f}m vs act3={gk3_fwd_m:.2f}m"

    vis_half_w_m = 0.5774 / 0.104765
    gk12_gy_norm = abs(y12_m) / vis_half_w_m
    gk3_gy_norm = abs(y3_m) / vis_half_w_m
    gk12_ly_fifa = goal_norm_to_y_m(gk12_gy_norm)
    gk3_ly_fifa = goal_norm_to_y_m(gk3_gy_norm)
    assert 1.1 <= gk12_ly_fifa <= 2.6, f"act12 GK end out of safe FIFA goal bounds: {gk12_ly_fifa:.2f}m"
    assert 1.1 <= gk3_ly_fifa <= 2.6, f"act3 GK end out of safe FIFA goal bounds: {gk3_ly_fifa:.2f}m"
    assert abs(gk12_gy_norm - gk3_gy_norm) <= 0.05, (
        f"3D GK lateral parity mismatch: act12={gk12_gy_norm:.3f} ({gk12_ly_fifa:.2f}m) vs act3={gk3_gy_norm:.3f} ({gk3_ly_fifa:.2f}m)"
    )

    # Check act3 ball parry height matches flat gk_block_short_l glove window (610..645px near turf, not 575px high)
    # and camera stays centered on full goal (1276.8) across parry so both goalposts + ball are visible!
    ball3 = next(p for p in tl3["props"] if "ball" in str(p.get("prop_id", "")).lower())
    t_shot3 = float(tl3["goal_event"]["t_shot"])
    reb_seg3 = next(s for s in ball3["mode_timeline"] if abs(float(s["t_end"]) - t_shot3) <= 0.02)
    parry_pt3 = (reb_seg3.get("anim") or {}).get("pos", [{}])[0]
    if gkj3["action_id"] == "gk_save_rebound_l":
        assert 545.0 <= float(parry_pt3["y"]) <= 595.0, (
            f"act3 gk_save_rebound_l parry ball outside F20 glove window: y={parry_pt3['y']}"
        )
    else:
        assert 610.0 <= float(parry_pt3["y"]) <= 645.0, (
            f"act3 flat block parry ball outside low glove window: y={parry_pt3['y']}"
        )
    cam3_kfs = tl3.get("camera_track") or []
    assert cam3_kfs and abs(float(cam3_kfs[0]["x"]) - 1276.8) <= 30.0, f"act3 rebound camera not centered on full goal: {cam3_kfs[:2]}"

    # Check side_view:home (+x into pitch) + gk_jump_r parity (<= 0.25m)
    pb_hm = json.loads(json.dumps(pb_3act))
    pb_hm["out_name"] = "test_rebound_home_gk_r"
    pb_hm["goal_side"] = "home"
    pb_hm["is_away_goal"] = False
    pb_hm["attacking_team"] = "bayern_muenchen"
    pb_hm["defending_team"] = "borussia_dortmund"
    pb_hm["cast"] = {"passer": "kimmich", "striker": "kane", "gk": "kobel", "defender": "schlotterbeck"}
    pb_hm["player_tracks"] = {
        "p1": {
            "player_id": "kimmich", "role": "passer", "spawn_pos": {"goal_dist_m": 25.0, "lateral_m": -10.0},
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"goal_dist_m": 20.0, "lateral_m": -8.0}},
                {"action_type": "flank", "flight_dur": 0.78, "target_actor": "p2", "target_pos": {"goal_dist_m": 11.0, "lateral_m": 0.5}},
            ],
        },
        "p2": {
            "player_id": "kane", "role": "striker", "spawn_pos": {"goal_dist_m": 16.0, "lateral_m": -2.0},
            "actions": [
                {"action_type": "run", "speed": 6.5, "action_override": "fast_run", "target_pos": {"goal_dist_m": 11.0, "lateral_m": 0.5}},
                {"action_type": "finish", "finish_type": "header", "action_override": "header", "finish_target": "goal_left_down", "outcome": "gk_block", "block_direction": "ins_feld", "target_pos": {"goal_dist_m": 3.4, "lateral_m": 0.5}},
                {"action_type": "run", "action_override": "fast_run", "target_pos": {"goal_dist_m": 3.4, "lateral_m": 0.5}},
                {"action_type": "finish", "finish_type": "header", "finish_target": "goal_right_corner", "outcome": "goal"},
            ],
        },
    }
    tl12_hm, tl3_hm, _ = build_deadball_3act_timelines(pb_hm, "test_rebound_home_gk_r")
    gk12_hm = next(e for e in tl12_hm["entities"] if e["entity_id"] == "player_gk")
    gk3_hm = next(e for e in tl3_hm["entities"] if e["entity_id"] == "player_gk")
    assert any(a["action_id"] in ("gk_jump_r", "gk_save_rebound_r") for a in gk12_hm["actions"])
    assert any(a["action_id"] in ("gk_block_short_r", "gk_save_rebound_r") for a in gk3_hm["actions"])
    hm12_x = float(gk12_hm["spawn_offset"]["x"]) + sum((a["routes"][-1]["x"] - a["routes"][0]["x"]) for a in gk12_hm["actions"] if len(a.get("routes") or []) >= 2)
    hm12_y = float(gk12_hm["spawn_offset"]["y"]) + sum((a["routes"][-1]["y"] - a["routes"][0]["y"]) for a in gk12_hm["actions"] if len(a.get("routes") or []) >= 2)
    hm12_xm, hm12_ym = unproject_to_plane("side_view_home", hm12_x, hm12_y)
    hm12_fwd_m = hm12_xm - (-52.5)
    assert 0.85 <= hm12_fwd_m <= 1.35, f"side_view:home GK must move +x into pitch: fwd_m={hm12_fwd_m:.2f}m"
    hm12_ly_m = goal_norm_to_y_m(abs(hm12_ym) / vis_half_w_m)
    hm3_x = float(gk3_hm["spawn_offset"]["x"]) + sum((a["routes"][-1]["x"] - a["routes"][0]["x"]) for a in gk3_hm["actions"] if len(a.get("routes") or []) >= 2)
    hm3_y = float(gk3_hm["spawn_offset"]["y"]) + sum((a["routes"][-1]["y"] - a["routes"][0]["y"]) for a in gk3_hm["actions"] if len(a.get("routes") or []) >= 2)
    _, hm3_ym = unproject_to_plane("goal_review", hm3_x, hm3_y)
    hm3_ly_m = goal_norm_to_y_m(abs(hm3_ym) / vis_half_w_m)
    assert abs(hm12_ly_m - hm3_ly_m) <= 0.25, f"side_view:home vs goal_review GK parity mismatch: {hm12_ly_m:.2f}m vs {hm3_ly_m:.2f}m"

    # Check act3 volley contact aligns with kicking-foot contact_anchor offset (x shifted right of standing pivot, y lifted)
    volley_pt3 = (reb_seg3.get("anim") or {}).get("pos", [{}])[-1]
    assert float(volley_pt3["x"]) > 1260.0, f"act3 volley ball still at standing foot: x={volley_pt3['x']}"
    assert float(volley_pt3["y"]) < float(volley_pt3.get("ground_y", 700.0)) - 80.0, (
        f"act3 volley ball too low for kicking foot: y={volley_pt3['y']} gy={volley_pt3.get('ground_y')}"
    )

    # 9. Header rebound regression (finish_type="header" as 2nd finish):
    #    plays action_id=="header", ball arrives at head contact_anchor (not turf), 0.000s X-stall!
    pb_hdr = json.loads(json.dumps(pb_3act))
    pb_hdr["out_name"] = "test_rebound_header_contact"
    pb_hdr["player_tracks"]["p2"]["actions"][-1] = {
        "action_type": "finish",
        "finish_type": "header",
        "finish_target": "goal_left_corner",
        "outcome": "goal",
    }
    tl12_h, tl3_h, _ = build_deadball_3act_timelines(pb_hdr, "test_rebound_header_contact")
    assert tl12_h["goal_event"]["finish_label"] == "KOPFBALL"
    for tag_h, tl_h, min_head_lift in (("act12", tl12_h, 90.0), ("act3", tl3_h, 200.0)):
        sch_h = next(e for e in tl_h["entities"] if e["entity_id"] == "player_schlotterbeck")
        hdr_acts = [a for a in sch_h["actions"] if a["action_id"] == "header"]
        assert len(hdr_acts) >= 2, f"[{tag_h}] Expected 2nd finish to play header, got {[a['action_id'] for a in sch_h['actions']]}"
        ball_h = next(p for p in tl_h["props"] if "ball" in str(p.get("prop_id", "")).lower())
        t_sh_h = float(tl_h["goal_event"]["t_shot"])
        reb_h = next(s for s in ball_h["mode_timeline"] if abs(float(s["t_end"]) - t_sh_h) <= 0.03)
        pos_h = (reb_h.get("anim") or {}).get("pos") or []
        p_end_h = pos_h[-1]
        lift_h = float(p_end_h.get("ground_y", p_end_h["y"])) - float(p_end_h["y"])
        assert lift_h >= min_head_lift, f"[{tag_h}] Header rebound ball not lifted to head anchor: lift={lift_h:.1f}px < {min_head_lift}"
        # Zero X-stall in header rebound arc
        for k in range(1, len(pos_h)):
            assert abs(float(pos_h[k]["x"]) - float(pos_h[k - 1]["x"])) >= 0.05, f"[{tag_h}] X-stall at header rebound kf {k}"
