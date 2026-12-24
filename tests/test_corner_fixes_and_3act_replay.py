"""Regression tests for Corner QA fixes (cross camera, short cut-inside, min_spacing, scorebug & 3-act goal_review)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "engine"
for p in (ROOT, ENGINE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config.path_resolver import load_paths_config
from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from pipeline.core.goal_review_replay import build_deadball_3act_timelines
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.timeline_to_composite import generate_composite_job


def _load_scenario_pipeline(filename: str):
    paths_cfg = load_paths_config(str(ROOT / "config" / "paths_config.json"), face_mode="stylized")
    raw = json.loads((ROOT / "config" / "scenarios" / filename).read_text(encoding="utf-8"))
    ev = MatchEventPayload(**{k: v for k, v in raw.items() if k in MatchEventPayload.model_fields})
    pb = convert_match_event_to_playbook(ev)
    pb["face_mode"] = "stylized"
    tl = generate_timeline_from_playbook(pb)
    comp = generate_composite_job(tl, paths_cfg)
    return pb, tl, comp, paths_cfg


def _sample_pos(keyframes: list[dict], t: float) -> tuple[float, float]:
    ordered = sorted(keyframes, key=lambda k: float(k["t"]))
    if t <= float(ordered[0]["t"]):
        return float(ordered[0]["x"]), float(ordered[0]["y"])
    for i in range(len(ordered) - 1):
        t0, t1 = float(ordered[i]["t"]), float(ordered[i + 1]["t"])
        if t0 <= t <= t1:
            u = (t - t0) / max(1e-6, t1 - t0)
            x = float(ordered[i]["x"]) + (float(ordered[i + 1]["x"]) - float(ordered[i]["x"])) * u
            y = float(ordered[i]["y"]) + (float(ordered[i + 1]["y"]) - float(ordered[i]["y"])) * u
            return x, y
    return float(ordered[-1]["x"]), float(ordered[-1]["y"])


def _entity_pos_at(ent: dict, t_target: float) -> tuple[float, float]:
    sp = ent.get("spawn_offset", {})
    cx, cy = float(sp.get("x", 0.0)), float(sp.get("y", 0.0))
    cur_t = float(ent.get("t_offset", 0.0))
    for act in ent.get("actions", []):
        dur = float(act.get("duration_sec", 0.0))
        routes = act.get("routes") or []
        if t_target <= cur_t + dur + 1e-6 and dur > 0.0 and routes:
            rel_t = max(0.0, t_target - cur_t)
            rx, ry = _sample_pos(routes, rel_t)
            return cx + rx, cy + ry
        if routes:
            cx += float(routes[-1].get("x", 0.0))
            cy += float(routes[-1].get("y", 0.0))
        cur_t += dur
    return cx, cy


def test_corner_cross_camera_choreography():
    _, tl, comp, _ = _load_scenario_pipeline("deadball_06_corner_cross_header.json")

    cam_track = tl["camera_track"]
    for kf in cam_track:
        if not kf.get("continuous_follow"):
            assert kf.get("pin_camera") is True, f"Unpinned corner camera keyframe: {kf}"

    cam_pos = comp["camera"]["anim"]["pos"]
    cam_zoom = comp["camera"]["anim"]["zoom"]

    kicker = next(e for e in tl["entities"] if e["entity_id"] == "player_kicker")
    striker = next(e for e in tl["entities"] if e["entity_id"] == "player_striker")

    # Phase 1 (t=0.0): corner kicker inside 9:16 crop (W_vis/2 ≈ 238 px, H_vis/2 ≈ 423 px at zoom=1.7)
    cx0, cy0 = _sample_pos(cam_pos, 0.0)
    kx0, ky0 = _entity_pos_at(kicker, 0.0)
    z0 = float(cam_zoom[0]["zoom"])
    half_w0 = (1440.0 / z0) * (9.0 / 16.0) * 0.5
    half_h0 = (1440.0 / z0) * 0.5
    assert abs(cx0 - kx0) <= half_w0 - 20.0, f"Kicker x={kx0} outside cam crop cx={cx0} (±{half_w0})"
    assert abs(cy0 - ky0) <= half_h0 - 20.0, f"Kicker y={ky0} outside cam crop cy={cy0} (±{half_h0})"

    # Phase 2 (header contact): camera centers directly on striker (NOT empty goal)
    t_contact_kf = cam_track[2]["t"]
    cx_h, cy_h = _sample_pos(cam_pos, t_contact_kf)
    sx_h, sy_h = _entity_pos_at(striker, t_contact_kf)
    assert abs(cx_h - sx_h) <= 60.0, f"Striker x={sx_h} off-center at header contact (cam_x={cx_h})"
    assert abs(cy_h - sy_h) <= 100.0, f"Striker y={sy_h} off-center at header contact (cam_y={cy_h})"


def test_corner_short_cut_inside_direction_facing_ball_and_cache():
    pb, tl, comp, _ = _load_scenario_pipeline("deadball_07_corner_short_finesse.json")
    assert pb["delivery_type"] == "short"
    assert pb["short_variant"] == "short_cut_inside"
    assert pb["short_receiver"] == "musiala"
    assert pb["corner_anchor_target"]["y"] < 0.0, (
        f"deadball_07 end_y=26.0 in side_view:away must stay in upper/left half (y<0), got {pb['corner_anchor_target']}"
    )
    assert tl["goal_event"]["scoring_player"] == "musiala"

    kicker = next(e for e in tl["entities"] if e["entity_id"] == "player_kicker")
    srec = next(e for e in tl["entities"] if e["entity_id"] == "player_short_receiver")
    assert srec["player_id"] == "musiala"

    actions = srec["actions"]
    runs = [a for a in actions if a["action_id"] == "fast_run"]
    assert len(runs) == 2
    # Second dribble leg cuts inside toward goal (+x toward away goal, +y inward in side_away)
    leg2_route = runs[1]["routes"][-1]
    assert leg2_route["x"] > 0.0, f"Cut-inside leg2 moved away from away goal: dx={leg2_route['x']}"
    assert leg2_route["y"] > 0.0, f"Cut-inside leg2 did not move inward: dy={leg2_route['y']}"

    # Eckpunkt (kicker) und Abschluss-Spot (musiala) liegen in side_view:away beide oberhalb der Feldmitte (y < 863.5)
    t_shot_contact_chk = sum(float(a["duration_sec"]) for a in actions[: actions.index(next(a for a in actions if a["action_id"].startswith("powershot")))])
    _, ky0 = _entity_pos_at(kicker, 0.0)
    sx_shot_pos, sy_shot_pos = _entity_pos_at(srec, t_shot_contact_chk)
    assert ky0 < 863.5 and sy_shot_pos < 863.5, (
        f"Y-flip detected: kicker y={ky0:.1f}, shot y={sy_shot_pos:.1f} must both be < 863.5"
    )

    # Finishing action faces right goal (never left/back away from goal)
    shot_act = next(a for a in actions if a["action_id"].startswith(("powershot", "curveshoot")))
    assert shot_act["view"] in ("CAM_side_right", "CAM_back_right", "CAM_front_right"), (
        f"Unexpected shot facing for side_away right goal: {shot_act['view']}"
    )

    # Ball trajectory continues smoothly from shot foot into right goal (no teleport/backward shot)
    t_shot_contact = sum(float(a["duration_sec"]) for a in actions[: actions.index(shot_act)]) + 0.4
    sx_shot, _ = _entity_pos_at(srec, t_shot_contact)
    ball_prop = next(p for p in tl["props"] if p.get("prop_id", "").startswith("ball"))
    flight_modes = [m for m in ball_prop["mode_timeline"] if m["anim"]["pos"][-1]["x"] > 2100.0]
    assert flight_modes, "No ball flight segment reaching the away goal (>2100px)"
    shot_seg = flight_modes[0]["anim"]["pos"]
    assert abs(float(shot_seg[0]["x"]) - sx_shot) <= 80.0
    assert float(shot_seg[-1]["x"]) > sx_shot

    # 100% Stylized cache hit on both deadball_06 and deadball_07
    for fname in ("deadball_06_corner_cross_header.json", "deadball_07_corner_short_finesse.json"):
        _, _, c, _ = _load_scenario_pipeline(fname)
        player_layers = [
            L for L in c.get("layers", [])
            if str(L.get("entity_id", "")).startswith("player_") and L.get("png")
        ]
        assert player_layers
        for L in player_layers:
            pat = str(L.get("png", "")).replace("\\", "/")
            assert "/actions_stylized/" in pat, f"{fname}: non-stylized path {pat}"
            frame_dir = Path(pat).parent
            assert frame_dir.is_dir() and any(frame_dir.glob("*.webp")), f"{fname}: missing cached stylized sprites in {frame_dir}"
            if L.get("start_number") is not None:
                sf = int(L["start_number"])
                assert (frame_dir / f"{sf:04d}.webp").is_file(), f"{fname}: missing start_number frame {sf:04d}.webp in {frame_dir}"


@pytest.mark.parametrize(
    "scenario",
    ["deadball_06_corner_cross_header.json", "deadball_07_corner_short_finesse.json"],
)
def test_corner_min_spacing_no_box_or_celebration_overlaps(scenario: str):
    _, tl, _, _ = _load_scenario_pipeline(scenario)
    entities = [e for e in tl["entities"] if e.get("entity_type") in ("player", "goalkeeper")]
    ambient = [e for e in entities if e.get("is_ambient")]
    assert len(ambient) >= 6

    t_goal = float((tl.get("goal_event") or {}).get("t_goal") or 3.0)
    t_end = max(t_goal + 1.0, max(sum(float(a.get("duration_sec", 0.0)) for a in e.get("actions", [])) for e in entities))

    for check_name, t_eval in (("spawn", 0.0), ("end", t_end)):
        pts = [(e["entity_id"], *_entity_pos_at(e, t_eval)) for e in entities]
        for i in range(len(pts)):
            id1, x1, y1 = pts[i]
            for j in range(i + 1, len(pts)):
                id2, x2, y2 = pts[j]
                dist = math.hypot(x1 - x2, y1 - y2)
                assert dist >= 38.0, (
                    f"{scenario} ({check_name}): overlap {id1} ({x1:.1f},{y1:.1f}) vs {id2} ({x2:.1f},{y2:.1f}) = {dist:.1f}px"
                )


@pytest.mark.parametrize(
    "scenario",
    ["deadball_06_corner_cross_header.json", "deadball_07_corner_short_finesse.json"],
)
def test_corner_scorebug_present_and_3act_goal_review_supported(scenario: str):
    pb, _, comp, paths_cfg = _load_scenario_pipeline(scenario)
    ui_subtypes = [u.get("sub_type") for u in comp.get("ui_elements", [])]
    assert "creator_scorebug_base" in ui_subtypes

    tl12, tl3, meta = build_deadball_3act_timelines(
        playbook_data=pb,
        base_out_name=scenario.replace(".json", ""),
        eff_face_mode="stylized",
    )
    assert tl12["world"]["view_id"] == "side_view"
    assert tl12["render"]["celebration_closeup"] is True
    assert tl3["world"]["view_id"] == "goal_review"
    assert tl3["render"]["hide_scorebug"] is True
    assert tl3["render"]["replay_badge"] is True
    assert meta["act3_slowmo_speed"] == pytest.approx(0.55)

    c12 = generate_composite_job(tl12, paths_cfg)
    c3 = generate_composite_job(tl3, paths_cfg)
    assert "creator_scorebug_base" in [u.get("sub_type") for u in c12.get("ui_elements", [])]
    assert [u.get("sub_type") for u in c3.get("ui_elements", [])] == ["replay_badge"]
    world_flags_act3 = [
        L.get("name")
        for L in c3.get("layers", [])
        if any(k in str(L.get("name", "")).lower() for k in ("crowd_flag", "flag_home", "flag_away", "world_badge"))
    ]
    assert world_flags_act3 == []


@pytest.mark.parametrize(
    "scenario,expected_act1_view",
    [
        ("deadball_06_corner_cross_header.json", "side_view"),
        ("deadball_07_corner_short_finesse.json", "side_view"),
        ("deadball_03_freekick_direct_left_wall.json", "front_view"),
        ("deadball_01_penalty_rebound_self.json", "front_view"),
    ],
)
def test_3act_replay_handles_virtual_ui_view_payload_for_all_deadballs(
    scenario: str,
    expected_act1_view: str,
):
    raw = json.loads((ROOT / "config" / "scenarios" / scenario).read_text(encoding="utf-8"))
    ev = MatchEventPayload(**{k: v for k, v in raw.items() if k in MatchEventPayload.model_fields})
    pb = convert_match_event_to_playbook(ev)
    pb["view"] = "front_to_closeup_to_goal_replay"
    pb["view_id"] = "front_to_closeup_to_goal_replay"
    pb["camera"] = {"view": "front_to_closeup_to_goal_replay"}

    tl12, tl3, meta = build_deadball_3act_timelines(
        playbook_data=pb,
        base_out_name=f"ui_{scenario.replace('.json', '')}",
        eff_face_mode="stylized",
    )
    assert tl12["world"]["view_id"] == expected_act1_view
    assert tl3["world"]["view_id"] == "goal_review"
    assert len(tl12["entities"]) > 0
    assert len(tl3["entities"]) > 0
    assert (tl12.get("goal_event") or {}).get("is_goal") is True
    assert (tl3.get("goal_event") or {}).get("is_goal") is True
    assert meta["act3_slowmo_speed"] == pytest.approx(0.55)


def test_corner_9_16_visual_qa_fixes_act1_cam_act3_replay_overlap_header_and_kicker():
    """Regression test for the 5 visual QA fixes on a 9:16 3-Act corner preview:
    1. Act 1 holds goal/keeper framing after t_goal (no snap-back to player_striker)
    2. Act 3 front_view replay starts at t=0.0 with >=0.65s lead-in and wider <=1.35 zoom
    3. Act 3 front_view corner defenders maintain >=1.4m separation at end positions
    4. Act 1 header jump apex aligns with ball arrival (t_header_contact - apex_offset)
    5. Act 1 corner kicker post-kick idle faces the box/ball instead of rigid CAM_front
    """
    import math
    from pipeline.core.pitch import get_pitch_for_view
    from pipeline.playbook_helpers import (
        trim_timeline_for_deadball_front_shot,
        trim_timeline_for_replay,
    )

    base_pb = {
        "playbook_type": "corner",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "corner_side": "right",
        "finish_type": "header",
        "is_goal": True,
        "ambient_crowd": "full",
        "defender_matchups": [{"defender_id": "pieper", "target_role": "shooter", "mode": "tight_press"}],
        "cast": {"kicker": "kimmich", "striker": "upamecano", "gk": "zetterer"},
    }
    tl_side = generate_timeline_from_playbook(base_pb)
    t_goal = float(tl_side["goal_event"]["t_goal"])

    # 1. Act 1 camera must NOT snap back to player_striker after t_goal
    act1 = trim_timeline_for_deadball_front_shot(tl_side)
    act1_cam = act1.get("camera_track") or []
    assert act1_cam
    post_goal_follows = [
        kf for kf in act1_cam
        if float(kf.get("t", 0.0)) > t_goal and (kf.get("continuous_follow") or kf.get("target_id"))
    ]
    assert not post_goal_follows, f"Act 1 camera snapped back after t_goal: {post_goal_follows}"
    assert float(act1_cam[-1]["t"]) >= float(act1["render"]["duration_sec"]) - 0.05

    # 4. Header apex timing (frame 18 = 17/30 = 0.567s before ball arrival)
    striker = next(e for e in tl_side["entities"] if e["entity_id"] == "player_striker")
    t_acc = float(striker.get("t_offset", 0.0))
    header_t0 = None
    for act in striker["actions"]:
        if act["action_id"] == "header":
            header_t0 = t_acc
            break
        t_acc += float(act["duration_sec"])
    ball_arrival_t = float(tl_side["props"][0]["mode_timeline"][1]["t_end"])
    assert header_t0 is not None
    assert abs((header_t0 + 17.0 / 30.0) - ball_arrival_t) <= 0.02, (
        f"Header apex {header_t0 + 17/30:.3f}s misaligned with ball arrival {ball_arrival_t:.3f}s"
    )

    # 5. Kicker post-kick idle must face box/ball (not rigid CAM_front)
    kicker = next(e for e in tl_side["entities"] if e["entity_id"] == "player_kicker")
    post_idle = kicker["actions"][-1]
    assert post_idle["action_id"] == "idle"
    assert post_idle["view"] != "CAM_front", f"Kicker post-kick idle stuck in CAM_front: {post_idle}"

    # 2 & 3. Act 3 front_view replay framing + defender end-position separation
    tl_front = generate_timeline_from_playbook(dict(base_pb, view="front_view"))
    rep = trim_timeline_for_replay(tl_front)
    rep_win = rep["render"]["replay_window"]
    assert ball_arrival_t - float(rep_win["t_start"]) >= 0.60
    rep_cam = rep.get("camera_track") or []
    assert rep_cam and float(rep_cam[0]["t"]) == 0.0
    assert float(rep_cam[0]["zoom"]) <= 1.36

    pitch_f = get_pitch_for_view("front_view", "home")
    def_ents = [
        e for e in tl_front["entities"]
        if e.get("club_id") == "werder_bremen" and "gk" not in str(e.get("entity_id", ""))
    ]
    end_world = []
    for e in def_ents:
        ex = float(e["spawn_offset"]["x"])
        ey = float(e["spawn_offset"]["y"])
        for a in e["actions"]:
            rt = a.get("routes") or []
            if rt:
                ex += float(rt[-1]["x"])
                ey += float(rt[-1]["y"])
        end_world.append((e["entity_id"], pitch_f.screen_to_logical(ex, ey)))
    for i in range(len(end_world)):
        for j in range(i + 1, len(end_world)):
            d_m = math.hypot(
                end_world[i][1][0] - end_world[j][1][0],
                end_world[i][1][1] - end_world[j][1][1],
            )
            assert d_m >= 1.40, (
                f"Front-view corner defenders overlapped at end: {end_world[i][0]} <-> {end_world[j][0]} ({d_m:.2f}m)"
            )


def test_goal_review_receding_header_ball_z_behind_striker_before_t_goal():
    """In goal_review/front_view after header contact toward the goal, ball z_index must be < striker z_index before t_goal."""
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.timeline_to_composite import generate_composite_job
    from config.path_resolver import load_paths_config

    pb_dict = {
        "playbook_type": "corner",
        "delivery_type": "cross",
        "finish_type": "header",
        "corner_side": "left",
        "goal_side": "away",
        "is_away_goal": True,
        "target": "goal_left_down",
        "view": "front_to_closeup_to_goal_replay",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "cast": {"kicker": "olise", "striker": "upamecano", "gk": "hein"},
        "defender_matchups": [{"defender_id": "friedl", "target_role": "shooter", "mode": "aerial_challenge"}],
        "ambient_crowd": "full",
        "defense_behavior_model": "corner_box_defense",
    }
    _tl12, tl3, _meta = build_deadball_3act_timelines(pb_dict, base_out_name="test_z_order_header")
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json", face_mode="stylized")
    comp3 = generate_composite_job(tl3, paths_cfg)

    t_shot = float((tl3.get("goal_event") or {}).get("t_shot") or 0.35)
    t_goal = float((tl3.get("goal_event") or {}).get("t_goal") or 0.85)

    striker_layer = next(
        L for L in comp3["layers"]
        if L.get("entity_id") == "player_striker" and float(L.get("t_start", 0.0)) <= t_shot <= float(L.get("t_end", 0.0))
    )
    gk_layer = next(
        L for L in comp3["layers"]
        if L.get("entity_id") == "player_gk" and float(L.get("t_start", 0.0)) <= t_shot <= float(L.get("t_end", 0.0))
    )
    ball_shot_layer = next(
        L for L in comp3["layers"]
        if L.get("entity_id") == "ball"
        and abs(float(L.get("t_start", 0.0)) - t_shot) <= 0.05
        and float(L.get("t_end", 0.0)) <= t_goal + 0.05
    )
    ball_net_layer = next(
        L for L in comp3["layers"]
        if L.get("entity_id") == "ball" and float(L.get("t_start", 0.0)) >= t_goal - 0.02
    )

    z_striker = float(striker_layer["placement"]["z_index"])
    z_gk = float(gk_layer["placement"]["z_index"])
    z_ball_shot = float(ball_shot_layer["placement"]["z_index"])
    z_ball_net = float(ball_net_layer["placement"]["z_index"])

    assert z_ball_net < z_gk < z_ball_shot < z_striker, (
        f"Expected net_ball({z_ball_net}) < gk({z_gk}) < shot_ball({z_ball_shot}) < striker({z_striker})"
    )


def test_away_attacking_corner_uses_uniform_away_kit_for_all_attackers():
    """Bug 2 regression: when away_team attacks (BVB vs VfB), kicker, striker, ambients and closeup all use away_kit."""
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.timeline_to_composite import generate_composite_job
    from config.path_resolver import load_paths_config

    pb = {
        "playbook_type": "corner",
        "delivery_type": "cross",
        "finish_type": "header",
        "corner_side": "right",
        "goal_side": "away",
        "is_away_goal": True,
        "target": "goal_right_corner",
        "view": "front_to_closeup_to_goal_replay",
        "face_mode": "stylized",
        "home_team": "vfb_stuttgart",
        "away_team": "borussia_dortmund",
        "attacking_team": "borussia_dortmund",
        "defending_team": "vfb_stuttgart",
        "home_kit": "home",
        "away_kit": "away",
        "cast": {"kicker": "bellingham", "striker": "beier", "gk": "nuebel"},
        "ambient_crowd": "light",
        "defense_behavior_model": "corner_box_defense",
        "is_goal": True,
    }
    tl12, tl3, _meta = build_deadball_3act_timelines(pb, base_out_name="test_bvb_away_kit", eff_face_mode="stylized")

    for tag, tl in (("act12", tl12), ("act3", tl3)):
        bvb_kits = {
            e.get("entity_id"): e.get("kit_id")
            for e in tl.get("entities", [])
            if e.get("club_id") == "borussia_dortmund"
        }
        assert bvb_kits, f"No BVB entities in {tag}"
        assert set(bvb_kits.values()) == {"away"}, f"Mixed BVB kits in {tag}: {bvb_kits}"

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json", face_mode="stylized")
    comp12 = generate_composite_job(tl12, paths_cfg)
    assert comp12["celebration_closeup"]["kit_id"] == "away"


def test_ball_depth_rank_splitter_across_two_players_and_goal_line():
    """Unit test: ball flight across 2 outfield players + goal line splits cleanly with monotonic z_index (front & side away)."""
    from pipeline.timeline_to_composite import _resolve_dynamic_ball_z_sorting

    # 1. Front-view flight from y=900 -> y=680 crossing player_a (gy=820), player_b (gy=740), and goal_line (706.5)
    ball_layer = {
        "name": "ball_0",
        "entity_id": "ball",
        "prop_entity_id": "ball",
        "t_start": 0.0,
        "t_end": 0.90,
        "placement": {"z_index": 2450.0},
        "anim": {
            "pos": [
                {"t": 0.00, "x": 1280.0, "y": 780.0, "ground_y": 900.0},
                {"t": 0.30, "x": 1280.0, "y": 650.0, "ground_y": 810.0},
                {"t": 0.60, "x": 1280.0, "y": 600.0, "ground_y": 730.0},
                {"t": 0.90, "x": 1280.0, "y": 670.0, "ground_y": 680.0},
            ]
        },
    }
    players = [
        {
            "entity_id": "player_front_def",
            "t_start": 0.0,
            "t_end": 1.0,
            "placement": {"z_index": 2410.0},
            "anim": {"pos": [{"t": 0.0, "x": 1280.0, "y": 820.0, "ground_y": 820.0}, {"t": 1.0, "x": 1280.0, "y": 820.0, "ground_y": 820.0}]},
        },
        {
            "entity_id": "player_mid_def",
            "t_start": 0.0,
            "t_end": 1.0,
            "placement": {"z_index": 2370.0},
            "anim": {"pos": [{"t": 0.0, "x": 1280.0, "y": 740.0, "ground_y": 740.0}, {"t": 1.0, "x": 1280.0, "y": 740.0, "ground_y": 740.0}]},
        },
        {
            "entity_id": "player_gk",
            "t_start": 0.0,
            "t_end": 1.0,
            "placement": {"z_index": 2000.0},
            "anim": {"pos": [{"t": 0.0, "x": 1280.0, "y": 706.5, "ground_y": 706.5}, {"t": 1.0, "x": 1280.0, "y": 706.5, "ground_y": 706.5}]},
        },
    ]
    bg_front = {
        "view_id": "front_view",
        "anchors": {
            "left_post_goalline": {"x": 1045.0, "y": 706.5},
            "right_post_goalline": {"x": 1515.0, "y": 706.5},
        },
    }
    res = _resolve_dynamic_ball_z_sorting([ball_layer], players, bg_front, duration_sec=1.0)
    assert 2 <= len(res) <= 4, f"Expected 2..4 sub-segments (no input inflation), got {len(res)}"
    zs = [float(r["placement"]["z_index"]) for r in res]
    assert zs == sorted(zs, reverse=True), f"Expected monotonically decreasing z_index along receding flight, got {zs}"
    assert zs[0] > 2410.0, f"Initial segment before front_def should be in front (>2410), got {zs[0]}"
    assert zs[-1] == 1900.0, f"Final segment past goal_line should drop to net z=1900.0, got {zs[-1]}"

    # 2. Side-view (goal_side='away'): high ball behind a foreground player must stay behind player (no altitude override)
    side_ball = {
        "name": "ball_side",
        "entity_id": "ball",
        "prop_entity_id": "ball",
        "t_start": 0.0,
        "t_end": 0.50,
        "placement": {"z_index": 3285.0},
        "anim": {
            "pos": [
                {"t": 0.0, "x": 1900.0, "y": 650.0, "ground_y": 820.0},
                {"t": 0.5, "x": 2020.0, "y": 660.0, "ground_y": 820.0},
            ]
        },
    }
    fg_player = {
        "entity_id": "defense_chain_0",
        "t_start": 0.0,
        "t_end": 0.60,
        "placement": {"z_index": 3290.0},
        "anim": {"pos": [{"t": 0.0, "x": 1960.0, "y": 900.0, "ground_y": 900.0}, {"t": 0.6, "x": 1960.0, "y": 900.0, "ground_y": 900.0}]},
    }
    res_side = _resolve_dynamic_ball_z_sorting(
        [side_ball], [fg_player], {"view_id": "side_view", "goal_side": "away", "is_away_goal": True}, duration_sec=0.6
    )
    assert len(res_side) == 1
    assert float(res_side[0]["placement"]["z_index"]) < 3290.0


def test_short_cut_inside_corner_pacing_and_smooth_camera_lead():
    """R3 Fix 2: short_cut_inside must not crawl at 35 px/s or snap > 480 px in 0.55 s to goal."""
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook

    raw = json.loads((ROOT / "config" / "scenarios" / "deadball_07_corner_short_finesse.json").read_text(encoding="utf-8-sig"))
    raw["away_kit"] = "away"
    raw["commentary_enabled"] = False
    pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=ROOT)
    pb["face_mode"] = "stylized"
    tl = generate_timeline_from_playbook(pb)

    srec = next(e for e in tl["entities"] if e.get("entity_id") == "player_short_receiver")
    run_acts = [a for a in srec["actions"] if a.get("action_id") == "fast_run"]
    assert run_acts, "Expected fast_run legs in short_cut_inside"
    for a in run_acts:
        dur = float(a["duration_sec"])
        rt = a.get("routes") or [{}]
        dist_px = math.hypot(float(rt[-1].get("x", 0.0)), float(rt[-1].get("y", 0.0)))
        speed_px_s = dist_px / max(1e-3, dur)
        assert speed_px_s >= 100.0, f"short_cut_inside crawling at {speed_px_s:.1f} px/s ({dist_px:.1f}px / {dur:.2f}s)"

    cam = tl.get("camera_track") or []
    t_goal = float((tl.get("goal_event") or {}).get("t_goal") or 5.0)
    shot_pan_jumps = [
        abs(float(b["x"]) - float(a["x"]))
        for a, b in zip(cam, cam[1:])
        if float(b["t"]) <= t_goal + 0.05 and (float(b["t"]) - float(a["t"])) <= 0.60
    ]
    assert max(shot_pan_jumps, default=0.0) <= 460.0, f"Abrupt shot camera jump: {max(shot_pan_jumps):.1f} px"



