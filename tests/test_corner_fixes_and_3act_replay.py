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

