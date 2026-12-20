# -*- coding: utf-8 -*-
"""
Regression tests for Paket A:
1. Deflection realism: GK reaction/push-off strictly AFTER t_kick, smooth 30fps parabola (>= 10 keys),
   natural body_block default (no jump_block/wall_jump), synced slide_tackle option, and no ambient clipping.
2. Rebound dynamics: active run-in (not static spawn), direct tap-in (pass_r/l, not powershot_r),
   and 0ms ball stick time at t_rebound.
3. Celebration clearance: >= 95px clearance between celebrating scorer and resting GK in real_bundesliga_stuttgart_goal.
4. Live-data & CLI fixes: freeze_frame_resolver target_goal_side='away' alignment, full-segment corridor exclusion,
   event_ingest near-goalline cutback guard, and scene_lab.py negative override parsing & target_goal_side preservation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

from config.path_resolver import load_paths_config
from engine.pipeline.core.background import resolve_background
from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.core.pitch import Pitch
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.resolvers.freeze_frame_resolver import (
    enforce_freeze_frame_corridor_exclusion,
    resolve_freeze_frame_ambient_actors,
)
from tools.scene_lab import parse_cli_override_value

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_DIR = PROJECT_ROOT / "config" / "scenarios"


def _entity_pos_at(ent: Dict[str, Any], t_query: float) -> Tuple[float, float]:
    sp = ent.get("spawn_offset", {})
    cx = float(sp.get("x", 0.0))
    cy = float(sp.get("y", 0.0))
    t_cur = 0.0
    for act in ent.get("actions", []):
        dur = float(act.get("duration_sec", 0.0))
        routes = act.get("routes") or []
        if t_query <= t_cur + dur + 1e-6 or dur <= 1e-6:
            dt_local = max(0.0, min(dur, t_query - t_cur))
            if not routes:
                return (cx, cy)
            if dt_local <= float(routes[0].get("t", 0.0)):
                return (cx + float(routes[0].get("x", 0.0)), cy + float(routes[0].get("y", 0.0)))
            for i in range(len(routes) - 1):
                r0, r1 = routes[i], routes[i + 1]
                t0, t1 = float(r0.get("t", 0.0)), float(r1.get("t", 0.0))
                if dt_local <= t1 + 1e-6:
                    u = (dt_local - t0) / max(1e-6, t1 - t0)
                    return (
                        cx + float(r0.get("x", 0.0)) + u * (float(r1.get("x", 0.0)) - float(r0.get("x", 0.0))),
                        cy + float(r0.get("y", 0.0)) + u * (float(r1.get("y", 0.0)) - float(r0.get("y", 0.0))),
                    )
            return (cx + float(routes[-1].get("x", 0.0)), cy + float(routes[-1].get("y", 0.0)))
        if routes:
            cx += float(routes[-1].get("x", 0.0))
            cy += float(routes[-1].get("y", 0.0))
        t_cur += dur
    return (cx, cy)


def _load_scenario_tl(name: str, view: str = "front_view", extra: Dict[str, Any] = None) -> Dict[str, Any]:
    raw = json.loads((SCENARIOS_DIR / f"{name}.json").read_text(encoding="utf-8-sig"))
    raw["view"] = view
    if view == "front_view":
        raw["target_goal_side"] = "home"
    if extra:
        raw.update(extra)
    pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    return generate_timeline_from_playbook(pb)


# ==============================================================================
# 1. DEFLECTION REALISM: GK TIMING, SMOOTH PARABOLA, BODY BLOCK & ANTI-CLIPPING
# ==============================================================================

def test_deflection_gk_jumps_after_kick_smooth_parabola_and_no_ambient_overlap():
    tl = _load_scenario_tl("shot_deflected_goal", view="front_view")
    ge = tl["goal_event"]
    t_deflect = float(ge["t_deflect"])
    t_goal = float(ge["t_goal"])

    # 1. Determine t_kick from ball deflection segment 1 start
    ball = next(p for p in tl["props"] if "ball" in str(p.get("prop_id", "")).lower())
    modes = ball["mode_timeline"]
    seg1_idx = next(i for i, m in enumerate(modes) if abs(m["t_end"] - t_deflect) < 0.02)
    seg1 = modes[seg1_idx]
    seg2 = modes[seg1_idx + 1]
    t_kick = float(seg1["t_start"])

    # 2. GK must STILL be standing (gk_idle) at t_kick, and push-off occurs strictly AFTER t_kick!
    gk = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
    t_cursor = 0.0
    gk_dive_start = None
    gk_dive_start_frame = 1
    for act in gk["actions"]:
        aid = act.get("action_id", "")
        if aid.startswith("gk_jump") or aid.startswith("gk_block"):
            gk_dive_start = t_cursor
            gk_dive_start_frame = int(act.get("start_frame", 1))
            break
        t_cursor += float(act.get("duration_sec", 0.0))

    assert gk_dive_start is not None, "GK must perform a dive reaction"
    assert gk_dive_start >= t_kick, f"GK started diving BEFORE kick: gk_dive_start={gk_dive_start:.3f} < t_kick={t_kick:.3f}"
    # Push-off frame 17 relative to start_frame
    pushoff_t = gk_dive_start + max(0, 17 - gk_dive_start_frame) / 30.0
    assert t_kick + 0.06 <= pushoff_t <= t_kick + 0.25, (
        f"GK push-off must occur cleanly after t_kick: pushoff={pushoff_t:.3f}s, t_kick={t_kick:.3f}s"
    )

    # 3. Smooth 30fps parabola on segment 2 (>= 10 keys, C0 continuous at t_deflect & t_goal)
    pos2 = seg2["anim"]["pos"]
    assert len(pos2) >= 12, f"Deflection parabola must have >= 12 keyframes, got {len(pos2)}"
    assert abs(seg1["anim"]["pos"][-1]["x"] - pos2[0]["x"]) < 0.01
    assert abs(seg1["anim"]["pos"][-1]["y"] - pos2[0]["y"]) < 0.01
    assert abs(seg2["t_end"] - t_goal) < 0.02

    # 4. Default body_block uses receive_l/receive_r (NEVER jump_block / wall_jump)
    def_ent = next(e for e in tl["entities"] if e.get("entity_id") == "player_pieper")
    def_acts = [a["action_id"] for a in def_ent["actions"]]
    assert any(a in ("receive_l", "receive_r") for a in def_acts), f"Expected body_block receive_l/r, got {def_acts}"
    assert not any(a in ("jump_block", "wall_jump", "slide_tackle") for a in def_acts)

    # 5. Ambient anti-clipping around deflection defender at t_deflect
    def_x, def_y = _entity_pos_at(def_ent, t_deflect)
    for ent in tl["entities"]:
        if not ent.get("is_ambient"):
            continue
        ax, ay = _entity_pos_at(ent, t_deflect)
        dist = math.hypot(ax - def_x, ay - def_y)
        assert dist >= 85.0, (
            f"Ambient player {ent['entity_id']} clips deflecting defender at t_deflect: dist={dist:.1f}px"
        )


def test_deflection_explicit_slide_tackle_syncs_contact_frame_to_t_deflect():
    tl = _load_scenario_tl("shot_deflected_goal", view="front_view", extra={"deflect_style": "slide_tackle"})
    t_deflect = float(tl["goal_event"]["t_deflect"])
    def_ent = next(e for e in tl["entities"] if e.get("entity_id") == "player_pieper")

    t_cur = 0.0
    slide_start = None
    for act in def_ent["actions"]:
        if act["action_id"] == "slide_tackle":
            slide_start = t_cur
            break
        t_cur += float(act["duration_sec"])

    assert slide_start is not None, "Explicit deflect_style='slide_tackle' must schedule slide_tackle"
    # slide_tackle contact_frame=18 (0.60s) must hit right at t_deflect
    expected_contact = slide_start + (18.0 / 30.0)
    assert abs(expected_contact - t_deflect) <= 0.03, (
        f"slide_tackle contact ({expected_contact:.3f}s) must match t_deflect ({t_deflect:.3f}s)"
    )


# ==============================================================================
# 2. REBOUND DYNAMICS: ACTIVE RUN-IN & ZERO-STICK DIRECT TAP-IN
# ==============================================================================

def test_rebound_post_tapin_active_run_in_and_zero_ball_stick():
    tl = _load_scenario_tl("rebound_post_tapin", view="front_view")
    t_post = float(tl["goal_event"]["t_post"])

    # 1. Striker undav must actively run in (not stand still from t=0) and use pass_r/pass_l (not powershot_r)
    undav = next(e for e in tl["entities"] if e.get("entity_id") == "player_undav")
    run_acts = [a for a in undav["actions"] if a["action_id"] == "fast_run"]
    assert len(run_acts) >= 1, "Rebound striker must have an active fast_run run-in"
    first_run = run_acts[0]
    run_dx = float(first_run["routes"][-1]["x"])
    run_dy = float(first_run["routes"][-1]["y"])
    assert math.hypot(run_dx, run_dy) >= 25.0, (
        f"Rebound striker run-in must cover visible ground, got dx={run_dx:.1f}, dy={run_dy:.1f}"
    )

    finish_acts = [a["action_id"] for a in undav["actions"]]
    assert any(a in ("pass_r", "pass_l") for a in finish_acts), f"Tap-in must use pass_r/pass_l, got {finish_acts}"
    assert "powershot_r" not in finish_acts, "Tap-in must NOT be overridden with powershot_r"

    # 2. Zero ball-stick time: rebound ball segment end == tap-in shot segment start (0ms pause!)
    ball = next(p for p in tl["props"] if "ball" in str(p.get("prop_id", "")).lower())
    modes = ball["mode_timeline"]
    reb_idx = next(i for i, m in enumerate(modes) if abs(m["t_start"] - t_post) < 0.02)
    reb_seg = modes[reb_idx]
    tapin_seg = modes[reb_idx + 1]
    t_rebound = float(reb_seg["t_end"])
    assert abs(float(tapin_seg["t_start"]) - t_rebound) < 0.005, (
        f"Tap-in ball flight must start immediately at t_rebound ({t_rebound:.3f}s), "
        f"got {tapin_seg['t_start']:.3f}s"
    )
    # No motionless ball_still / hold segment between rebound arrival and tap-in shot!
    assert tapin_seg["prop_mode_id"] == "ball_flight"
    dx_shot = abs(tapin_seg["anim"]["pos"][-1]["x"] - tapin_seg["anim"]["pos"][0]["x"])
    dy_shot = abs(tapin_seg["anim"]["pos"][-1]["y"] - tapin_seg["anim"]["pos"][0]["y"])
    assert math.hypot(dx_shot, dy_shot) > 50.0, "Segment immediately after rebound must be the tap-in shot into goal"


# ==============================================================================
# 3. CELEBRATION CLEARANCE PAST RESTING GOALKEEPER (>= 95px)
# ==============================================================================

def test_real_bundesliga_celebration_clearance_past_gk():
    tl = _load_scenario_tl("real_bundesliga_stuttgart_goal", view="front_view")
    fuehrich = next(e for e in tl["entities"] if e.get("entity_id") == "player_fuehrich")
    gk = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")

    # Find when celebration fast_run starts & runs
    t_cur = 0.0
    t_run_start, t_run_end = None, None
    for act in fuehrich["actions"]:
        dur = float(act["duration_sec"])
        if act["action_id"] == "fast_run" and t_cur >= 2.0:
            t_run_start = t_cur
            t_run_end = t_cur + dur
            break
        t_cur += dur

    assert t_run_start is not None, "Scorer must execute celebration fast_run"
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    pitch_f = Pitch(bg_ctx=resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg))

    start_dist = None
    end_dist = 0.0
    min_dist = 9999.0
    min_world_m = 9999.0
    worst_t = 0.0
    steps = 40
    for k in range(steps + 1):
        t = t_run_start + (t_run_end - t_run_start) * (k / float(steps))
        fx, fy = _entity_pos_at(fuehrich, t)
        gx, gy = _entity_pos_at(gk, t)
        d = math.hypot(fx - gx, fy - gy)
        flx, fly = pitch_f.screen_to_logical(fx, fy)
        glx, gly = pitch_f.screen_to_logical(gx, gy)
        d_m = math.hypot(flx - glx, fly - gly)
        if start_dist is None:
            start_dist = d
        end_dist = d
        if d < min_dist:
            min_dist = d
            worst_t = t
        if d_m < min_world_m:
            min_world_m = d_m

    # Mit In-Place-Pivot (<= 12px, Commit 50422b8) darf der Scorer während des Jubellaufs
    # (1) nicht näher an den Keeper kreuzen, (2) muss klar >= 95px Endabstand aufbauen
    # und (3) in Welt-Metern jederzeit >= 2.0m Tiefenabstand zum Keeper halten.
    assert min_dist >= start_dist - 1.0, (
        f"Scorer celebration moves toward GK: min_dist={min_dist:.1f}px < start={start_dist:.1f}px at t={worst_t:.2f}s"
    )
    assert end_dist >= 95.0, (
        f"Scorer celebration failed to open >= 95px clearance past GK: end_dist={end_dist:.1f}px"
    )
    assert min_world_m >= 2.0, (
        f"Scorer celebration too close to GK in world meters: min_world_m={min_world_m:.2f}m"
    )


# ==============================================================================
# 4. LIVE-DATA ROBUSTNESS & SCENE_LAB CLI FIXES
# ==============================================================================

def test_freeze_frame_resolver_respects_away_goal_side_and_full_segment_corridor():
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background({"view_id": "side_view_away", "goal_side": "away"}, paths_cfg)
    bg_ctx["paths_cfg"] = paths_cfg
    pitch = Pitch(bg_ctx=bg_ctx)

    # StatsBomb shot near opponent goal (x=108 -> in away goal mode maps to +40.5m, NOT -40.5m!)
    ff_t1 = [
        {"teammate": True, "actor": False, "keeper": False, "location": [106.0, 34.0]},
        {"teammate": False, "actor": False, "keeper": False, "location": [110.0, 44.0]},
    ]
    raw = {
        "event_id": "test_away_ff",
        "event_type": "open_play",
        "coord_system": "statsbomb_120_80",
        "start_x": 108.0,
        "start_y": 40.0,
        "target": "goal_left_corner",
        "outcome": "goal",
        "shooter_id": "undav",
        "goalkeeper_id": "hein",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "vfb_stuttgart",
        "defending_team": "werder_bremen",
        "view": "side_view_away",
        "target_goal_side": "away",
        "period": 2,
        "freeze_frame_t1": ff_t1,
    }
    pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    assert pb["goal_side"] == "away"

    tl = {
        "view_id": "side_view_away",
        "world": {"goal_side": "away", "is_away_goal": True},
        "render": {"goal_side": "away", "is_away_goal": True},
        "duration_sec": 6.0,
        "goal_event": {"is_goal": True, "t_shot": 1.0, "t_goal": 1.7},
        "entities": [],
        "props": [],
    }
    res = resolve_freeze_frame_ambient_actors(tl, pb, pitch, bg_ctx=bg_ctx)
    assert res is not None and len(res["entities"]) >= 2
    # Every ambient entity must map to the RIGHT (+X) attacking half in side_view_away (screen x > 1280px)!
    for ent in res["entities"]:
        sx = float(ent["spawn_offset"]["x"])
        assert sx > 1280.0, f"Away-goal freeze-frame player mapped to wrong (home) half: sx={sx:.1f}"

    # Full-segment corridor exclusion: trajectory starting/ending outside corridor but CROSSING hero line
    cross_trajs = [
        {"p0_l": (35.0, -4.0), "p1_l": (35.0, 4.0)},  # Crosses horizontal hero shot y=0 from x=30..45!
    ]
    hero_seg = [pitch.logical_to_screen(30.0, 0.0) + pitch.logical_to_screen(45.0, 0.0)]
    enforce_freeze_frame_corridor_exclusion(cross_trajs, pitch, hero_seg, min_dist_m=1.6)
    # After push, trajectory must no longer straddle y=0 at x=35 (both endpoints shifted cleanly to one side)
    y0_new = cross_trajs[0]["p0_l"][1]
    y1_new = cross_trajs[0]["p1_l"][1]
    assert not (y0_new < 0.0 < y1_new), f"Crossing segment was not pushed out of corridor: y=[{y0_new}, {y1_new}]"


def test_event_ingest_goalline_cutback_guard_and_scene_lab_cli_parsing():
    # 1. Near-goalline cutback (Vagnoman x=116.1 -> lx=-49.1m -> end_x=114.7 -> end_lx=-47.9m)
    payload = MatchEventPayload(
        event_id="test_cutback_guard",
        event_type="pass",
        shot_modifier="through_ball",
        coord_system="statsbomb_120_80",
        start_x=116.1,
        start_y=64.0,
        end_x=114.7,
        end_y=42.0,
        target="goal_left_corner",
        outcome="goal",
        shooter_id="fuehrich",
        passer_id="vagnoman",
        goalkeeper_id="hein",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        target_goal_side="home",
    )
    pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    pass_step = next(s for s in pb["steps"] if s["step_type"] == "pass")
    rec_start_lx = float(pass_step["receiver_start_pos"][0])
    target_lx = float(pass_step["target_pos"][0])
    # Must NOT spawn on goalline (-52.1m) and must run TOWARD goal (rec_start_lx > target_lx for home goal at -52.5m)!
    assert rec_start_lx >= -48.5, f"Cutback receiver spawned too close to goalline: lx={rec_start_lx}"
    assert rec_start_lx > target_lx, (
        f"Cutback receiver should run forward toward goal: start_lx={rec_start_lx} vs target_lx={target_lx}"
    )

    # 2. scene_lab.py negative number & type override parsing
    assert parse_cli_override_value("-10.5") == -10.5
    assert isinstance(parse_cli_override_value("-10.5"), float)
    assert parse_cli_override_value("-4") == -4
    assert isinstance(parse_cli_override_value("-4"), int)
    assert parse_cli_override_value("true") is True
    assert parse_cli_override_value("false") is False
    assert parse_cli_override_value("slide_tackle") == "slide_tackle"

    # 3. Verify scene_lab.py has NO duplicate load_scenario call after target_goal_side override
    sl_src = (PROJECT_ROOT / "tools" / "scene_lab.py").read_text(encoding="utf-8")
    main_tail = sl_src[sl_src.index("def main():"):]
    assert main_tail.count("load_scenario(args.scenario)") == 1, (
        "Duplicate load_scenario(args.scenario) in scene_lab.py main() would overwrite --target-goal-side!"
    )


# ==============================================================================
# 5. PAKET A.2: 8-WEGE DIAGONAL-JUBEL, NAHDISTANZ BALL-Z & TORRAUM-/ABSEITS-GUARD
# ==============================================================================

def test_paket_a2_diagonal_celebration_eight_way_camera():
    # 1. real_bundesliga_stuttgart_goal: Führich runs diagonally right-down -> CAM_front_right
    tl_buli = _load_scenario_tl("real_bundesliga_stuttgart_goal", view="front_view")
    fue = next(e for e in tl_buli["entities"] if e["entity_id"] == "player_fuehrich")
    celeb_runs_f = [a for a in fue["actions"] if a["action_id"] == "fast_run" and a["routes"][-1]["y"] > 15.0]
    assert len(celeb_runs_f) >= 1
    assert celeb_runs_f[0]["view"] == "CAM_front_right", f"Expected CAM_front_right, got {celeb_runs_f[0]['view']}"
    arms_f = [a for a in fue["actions"] if a["action_id"] == "raise_arms"]
    assert arms_f and arms_f[-1]["view"] == "CAM_front_right"

    # 2. rebound_post_tapin: Undav runs diagonally left-down -> CAM_front_left
    tl_reb = _load_scenario_tl("rebound_post_tapin", view="front_view")
    und = next(e for e in tl_reb["entities"] if e["entity_id"] == "player_undav")
    celeb_runs_u = [a for a in und["actions"] if a["action_id"] == "fast_run" and a["routes"][-1]["y"] > 15.0]
    assert len(celeb_runs_u) >= 1
    assert celeb_runs_u[0]["view"] == "CAM_front_left", f"Expected CAM_front_left, got {celeb_runs_u[0]['view']}"
    arms_u = [a for a in und["actions"] if a["action_id"] == "raise_arms"]
    assert arms_u and arms_u[-1]["view"] == "CAM_front_left"


def test_paket_a2_real_bundesliga_ball_z_behind_fuehrich_at_1_65s():
    from engine.pipeline.timeline_to_composite import generate_composite_job

    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    tl = _load_scenario_tl("real_bundesliga_stuttgart_goal", view="front_view")
    comp = generate_composite_job(tl, paths_cfg)

    t_check = 1.65
    fue_layer = next(
        L for L in comp["layers"]
        if L.get("entity_id") == "player_fuehrich" and L["t_start"] <= t_check <= L["t_end"]
    )
    ball_layer = next(
        L for L in comp["layers"]
        if str(L.get("name", "")).startswith("ball") and L["t_start"] <= t_check <= L["t_end"]
    )
    z_fue = float(fue_layer["placement"]["z_index"])
    z_ball = float(ball_layer["placement"]["z_index"])
    assert z_ball < z_fue, f"At t=1.65s ball must be behind Führich: z_ball={z_ball} vs z_fue={z_fue}"


def test_paket_a2_synthetic_ambient_goal_area_and_offside_guard():
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg)
    pitch = Pitch(bg_ctx=bg_ctx)

    tl = _load_scenario_tl("shot_deflected_goal", view="front_view")
    atk_club = "vfb_stuttgart"
    def_club = "werder_bremen"

    ambients = [e for e in tl["entities"] if e.get("is_ambient")]
    assert len(ambients) >= 5

    # 1. Hard 6-yard-box & GK dive-zone exclusion for ALL synthetic ambients
    def_min_goal_dist = 999.0
    def_min_sy = 9999.0
    for ent in ambients:
        sp = ent["spawn_offset"]
        sx, sy = float(sp["x"]), float(sp["y"])
        lx, ly = pitch.screen_to_logical(sx, sy)
        dist_goalline = abs(-52.5 - lx)

        # No ambient inside GK dive zone (x in [1020..1540], y < 755)
        if 1020.0 <= sx <= 1540.0:
            assert sy >= 755.0, f"{ent['entity_id']} entered GK dive zone: ({sx:.1f}, {sy:.1f})"
        # No ambient inside 5.5m central goal area (abs(ly) <= 10.0)
        if abs(ly) <= 10.0:
            assert abs(lx) <= 47.05, f"{ent['entity_id']} inside 5m box: lx={lx:.2f}m, ly={ly:.2f}m"

        if ent.get("club_id") == def_club:
            def_min_goal_dist = min(def_min_goal_dist, dist_goalline)
            def_min_sy = min(def_min_sy, sy)

    # Also include non-GK hero defender (pieper) in deepest defender reference
    for ent in tl["entities"]:
        if not ent.get("is_ambient") and ent.get("club_id") == def_club and ent.get("entity_id") != "player_gk":
            sp = ent["spawn_offset"]
            lx, _ = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
            def_min_goal_dist = min(def_min_goal_dist, abs(-52.5 - lx))
            def_min_sy = min(def_min_sy, float(sp["y"]))

    # 2. Tactical offside rule: attacking ambients must NEVER be closer to goal than deepest defender
    for ent in ambients:
        if ent.get("club_id") == atk_club:
            sp = ent["spawn_offset"]
            sx, sy = float(sp["x"]), float(sp["y"])
            lx, _ = pitch.screen_to_logical(sx, sy)
            atk_dist = abs(-52.5 - lx)
            assert atk_dist >= def_min_goal_dist - 0.1, (
                f"Attacking ambient {ent['entity_id']} is offside: dist={atk_dist:.2f}m < deepest_def={def_min_goal_dist:.2f}m"
            )
            assert sy >= def_min_sy - 1.0, (
                f"Attacking ambient {ent['entity_id']} screen y={sy:.1f} closer to goal than defender y={def_min_sy:.1f}"
            )
