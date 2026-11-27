"""
Paket H2: Unit- & Integrations-Tests für einheitliche taktische Abwehr-Choreografie,
Anti-Klumpen-Schutz, Konter-Modus und Side-View 9:16 Tor-Framing.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from config.path_resolver import load_paths_config
from pipeline.core.background import resolve_background
from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from pipeline.core.pitch import Pitch
from pipeline.core.tactical_ambient import (
    build_unified_ambient_world_plan,
    compute_side_view_9_16_goal_framing,
    is_counter_play_pattern,
)
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.timeline_to_composite import generate_composite_job


def _make_pitch(view_id: str) -> Pitch:
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background({"view_id": view_id, "original_view_id": view_id, "goal_side": "home"}, paths_cfg)
    bg_ctx["paths_cfg"] = paths_cfg
    return Pitch(bg_ctx=bg_ctx)


def _ambient_world_map(tl: dict, pitch: Pitch) -> dict[str, tuple[float, float]]:
    out = {}
    for ent in tl.get("entities", []):
        if not ent.get("is_ambient"):
            continue
        sp = ent.get("spawn_offset", {})
        lx, ly = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
        out[str(ent["player_id"])] = (round(float(lx), 2), round(float(ly), 2))
    return out


# ==============================================================================
# 1. Identische Weltkoordinaten in front_view vs. side_view (Event-only)
# ==============================================================================

def test_unified_open_play_ambient_world_positions_match_front_and_side():
    base = dict(
        event_type="open_play",
        play_pattern="regular_play",
        coord_system="normalized_100",
        start_x=68.0,
        start_y=36.0,
        end_x=81.0,
        end_y=44.0,
        goal_mouth_y=52.2,
        goal_mouth_z=2.15,
        outcome="goal",
        shooter_id="fullkrug",
        passer_id="lynen",
        goalkeeper_id="bredlow",
        defender_id="chabot",
        body_part="right_foot",
        shot_modifier="through_ball",
        finish_type="power",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        attacking_team="werder_bremen",
        defending_team="vfb_stuttgart",
        home_kit="away",
        away_kit="away",
        ambient_crowd="full",
        target_goal_side="home",
        aspect_ratio="9:16",
    )

    pb_f = convert_match_event_to_playbook(MatchEventPayload(**base, view="front_view"), project_root=ROOT)
    pb_s = convert_match_event_to_playbook(MatchEventPayload(**base, view="side_view"), project_root=ROOT)
    for pb in (pb_f, pb_s):
        pb["home_gk_kit"] = pb["away_gk_kit"] = pb["gk_kit"] = "gk_away"

    tl_f = generate_timeline_from_playbook(pb_f)
    tl_s = generate_timeline_from_playbook(pb_s)

    pf = _make_pitch("front_view")
    ps = _make_pitch("side_view")

    pos_f = _ambient_world_map(tl_f, pf)
    pos_s = _ambient_world_map(tl_s, ps)
    assert len(pos_f) >= 5
    assert set(pos_f.keys()) == set(pos_s.keys()), "Front and Side must spawn the exact same ambient squad"

    for pid in pos_f:
        dx = abs(pos_f[pid][0] - pos_s[pid][0])
        dy = abs(pos_f[pid][1] - pos_s[pid][1])
        assert dx <= 0.25 and dy <= 0.25, (
            f"Ambient player {pid} differs between front {pos_f[pid]} and side {pos_s[pid]}"
        )

    # Kein Verteidiger parkt passiv auf der 5m-Linie (alle >= 9.0 m vom Tor entfernt bei 20m-Schuss!)
    for ent in tl_f["entities"]:
        if ent.get("is_ambient") and "defender" in str(ent.get("entity_id", "")):
            lx, _ = pos_f[ent["player_id"]]
            dist_g = abs(-52.5 - lx)
            assert dist_g >= 9.0, f"Open-play defender {ent['player_id']} parked too deep at {dist_g:.1f}m"


# ==============================================================================
# 2. Harte Anti-Klumpen-Garantie (>= 2.0 m zwischen allen Ambient-Spielern)
# ==============================================================================

def test_anti_clumping_min_2m_open_play_and_corner_both_views():
    scenarios = [
        # Open Play regular
        MatchEventPayload(
            event_type="open_play", play_pattern="regular_play", coord_system="normalized_100",
            start_x=68.0, start_y=36.0, end_x=81.0, end_y=44.0, goal_mouth_y=52.2, goal_mouth_z=2.15,
            outcome="goal", shooter_id="fullkrug", passer_id="lynen", goalkeeper_id="bredlow", defender_id="chabot",
            body_part="right_foot", shot_modifier="through_ball", finish_type="power",
            home_team="werder_bremen", away_team="vfb_stuttgart", home_kit="away", away_kit="away",
            ambient_crowd="full", target_goal_side="home", aspect_ratio="9:16",
        ),
        # Corner + Rebound (H1-Härtetest!)
        MatchEventPayload(
            event_type="shot", play_pattern="from_corner", coord_system="normalized_100",
            corner_side="left", start_x=92.5, start_y=42.0, end_x=92.5, end_y=42.0,
            initial_start_x=91.5, initial_start_y=51.0, goal_mouth_y=49.6, goal_mouth_z=2.24,
            outcome="goal", shooter_id="friedl", initial_shooter_id="friedl", initial_body_part="head",
            passer_id="lynen", goalkeeper_id="bredlow", defender_id="chabot",
            body_part="right_foot", is_rebound=True, initial_shot_outcome="gk_block",
            home_team="werder_bremen", away_team="vfb_stuttgart", home_kit="away", away_kit="away",
            ambient_crowd="full", target_goal_side="home", aspect_ratio="9:16",
        ),
    ]

    for ev_base in scenarios:
        for view in ("front_view", "side_view"):
            ev = ev_base.model_copy(update={"view": view})
            pb = convert_match_event_to_playbook(ev, project_root=ROOT)
            pb["home_gk_kit"] = pb["away_gk_kit"] = pb["gk_kit"] = "gk_away"
            tl = generate_timeline_from_playbook(pb)
            ptch = _make_pitch("front_view" if view == "front_view" else "side_view")
            amb_pts = list(_ambient_world_map(tl, ptch).items())
            assert len(amb_pts) >= 5
            for i in range(len(amb_pts)):
                for j in range(i + 1, len(amb_pts)):
                    p1, (x1, y1) = amb_pts[i]
                    p2, (x2, y2) = amb_pts[j]
                    d_m = math.hypot(x1 - x2, y1 - y2)
                    assert d_m >= 2.0, (
                        f"Clumping detected in {pb['playbook_type']} ({view}): "
                        f"{p1} {(x1, y1)} & {p2} {(x2, y2)} only {d_m:.2f}m apart (< 2.0m)"
                    )


# ==============================================================================
# 3. Lebendige Bewegung: Open Play, Konter (`from_counter`) & Ecke
# ==============================================================================

def test_counter_attack_spawns_2_to_3_high_sprinting_defenders():
    ev = MatchEventPayload(
        event_type="open_play",
        play_pattern="from_counter",
        coord_system="normalized_100",
        start_x=68.0,
        start_y=36.0,
        end_x=81.0,
        end_y=44.0,
        goal_mouth_y=52.2,
        goal_mouth_z=2.15,
        outcome="goal",
        shooter_id="fullkrug",
        passer_id="lynen",
        goalkeeper_id="bredlow",
        defender_id="chabot",
        body_part="right_foot",
        shot_modifier="through_ball",
        finish_type="power",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        home_kit="away",
        away_kit="away",
        view="front_view",
        target_goal_side="home",
        ambient_crowd="full",
        aspect_ratio="9:16",
    )
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    assert pb["play_pattern"] == "from_counter"
    assert is_counter_play_pattern(pb) is True
    pb["home_gk_kit"] = pb["away_gk_kit"] = pb["gk_kit"] = "gk_away"
    tl = generate_timeline_from_playbook(pb)

    pf = _make_pitch("front_view")
    amb_defs = [e for e in tl["entities"] if e.get("is_ambient") and "defender" in str(e.get("entity_id", ""))]
    assert 2 <= len(amb_defs) <= 3, f"Counter mode must spawn 2-3 chasing defenders, got {len(amb_defs)}"

    sprinting_defs = 0
    for d_ent in amb_defs:
        sp = d_ent["spawn_offset"]
        lx, _ = pf.screen_to_logical(float(sp["x"]), float(sp["y"]))
        dist_g = abs(-52.5 - lx)
        assert dist_g >= 17.0, f"Counter defender {d_ent['player_id']} should start high up pitch (>= 17m), got {dist_g:.1f}m"
        acts = [a["action_id"] for a in d_ent.get("actions", [])]
        if any(a in ("fast_run", "jog") for a in acts):
            sprinting_defs += 1
            # Muss sich Richtung eigenes Tor (-52.5) bewegen, NICHT vom Tor weg!
            end_x = float(sp["x"]) + sum(float((a.get("routes") or [{}])[-1].get("x", 0.0)) for a in d_ent.get("actions", []))
            end_y = float(sp["y"]) + sum(float((a.get("routes") or [{}])[-1].get("y", 0.0)) for a in d_ent.get("actions", []))
            end_lx, _ = pf.screen_to_logical(end_x, end_y)
            assert abs(-52.5 - end_lx) < dist_g - 1.5, (
                f"Counter defender {d_ent['player_id']} must sprint TOWARD own goal: start={dist_g:.1f}m -> end={abs(-52.5 - end_lx):.1f}m"
            )
    assert sprinting_defs >= 2, "Counter defenders must actively chase back (fast_run/jog)"


def test_open_play_and_corner_ambient_players_have_active_movement():
    # 1. Regular Open Play: aktive Bewegung (jog / jockey_defend)
    ev_op = MatchEventPayload(
        event_type="open_play", play_pattern="regular_play", coord_system="normalized_100",
        start_x=68.0, start_y=36.0, end_x=81.0, end_y=44.0, goal_mouth_y=52.2, goal_mouth_z=2.15,
        outcome="goal", shooter_id="fullkrug", passer_id="lynen", goalkeeper_id="bredlow", defender_id="chabot",
        body_part="right_foot", shot_modifier="through_ball", finish_type="power",
        home_team="werder_bremen", away_team="vfb_stuttgart", home_kit="away", away_kit="away",
        view="front_view", target_goal_side="home", ambient_crowd="full", aspect_ratio="9:16",
    )
    pb_op = convert_match_event_to_playbook(ev_op, project_root=ROOT)
    pb_op["home_gk_kit"] = pb_op["away_gk_kit"] = pb_op["gk_kit"] = "gk_away"
    tl_op = generate_timeline_from_playbook(pb_op)
    amb_op = [e for e in tl_op["entities"] if e.get("is_ambient")]
    moving_op = [
        e for e in amb_op
        if any(a["action_id"] in ("jog", "jockey_defend", "fast_run") for a in e.get("actions", []))
    ]
    assert len(moving_op) >= 4, f"Expected living Open-Play movement, only {len(moving_op)}/{len(amb_op)} moved"

    # 2. Corner + Rebound: aktive Bewegung ab t_kick (jog / jockey_defend, KEIN fast_run, <= 3 Segmente!)
    ev_cor = MatchEventPayload(
        event_type="shot", play_pattern="from_corner", coord_system="normalized_100",
        corner_side="left", start_x=92.5, start_y=42.0, end_x=92.5, end_y=42.0,
        initial_start_x=91.5, initial_start_y=51.0, goal_mouth_y=49.6, goal_mouth_z=2.24,
        outcome="goal", shooter_id="friedl", initial_shooter_id="friedl", initial_body_part="head",
        passer_id="lynen", goalkeeper_id="bredlow", defender_id="chabot",
        body_part="right_foot", is_rebound=True, initial_shot_outcome="gk_block",
        home_team="werder_bremen", away_team="vfb_stuttgart", home_kit="away", away_kit="away",
        view="front_view", target_goal_side="home", ambient_crowd="full", aspect_ratio="9:16",
    )
    pb_cor = convert_match_event_to_playbook(ev_cor, project_root=ROOT)
    pb_cor["home_gk_kit"] = pb_cor["away_gk_kit"] = pb_cor["gk_kit"] = "gk_away"
    tl_cor = generate_timeline_from_playbook(pb_cor)
    amb_cor = [e for e in tl_cor["entities"] if e.get("is_ambient")]
    moving_cor = [
        e for e in amb_cor
        if any(a["action_id"] in ("jog", "jockey_defend") for a in e.get("actions", []))
    ]
    assert len(moving_cor) >= 4, f"Corner box players must not stand frozen: {len(moving_cor)}/{len(amb_cor)} moved"
    for e in amb_cor:
        aids = [a["action_id"] for a in e.get("actions", [])]
        assert "fast_run" not in aids
        assert len(aids) <= 3


# ==============================================================================
# 4. Side-View 9:16 Tor-Framing bei 19 m Distanzschuss
# ==============================================================================

def test_side_view_9_16_distance_shot_frames_goal_and_gk_with_padding():
    # Direkter Unit-Check des Framing-Helpers
    f_home = compute_side_view_9_16_goal_framing(
        goal_x_side=413.5, goal_y_side=863.5, kick_bx=1053.7,
        t_kick=2.057, t_goal=3.078, user_zoom=1.15, is_away_cam=False, is_high=True,
    )
    w_vis = (1440.0 * 9.0 / 16.0) / f_home["impact_zoom"]
    left_edge = f_home["impact_cam_x"] - w_vis / 2.0
    right_edge = f_home["impact_cam_x"] + w_vis / 2.0
    assert left_edge <= 413.5 - 0.15 * w_vis, f"Goal line too close to left edge: left={left_edge:.1f}, goal=413.5"
    assert left_edge <= 298.5 - 0.10 * w_vis, f"Goal net clipped on left edge: left={left_edge:.1f}"
    assert right_edge >= 475.0, "GK & 6-yard area must be comfortably inside right edge"
    assert f_home["t_early_arrive"] is not None and f_home["t_early_arrive"] < 3.078
    assert f_home["impact_hold_sec"] >= 0.50

    # End-to-End Check durch generate_composite_job (inkl. _build_camera_track ohne Sparse-Blur-Verzug!)
    ev = MatchEventPayload(
        event_type="open_play", play_pattern="from_counter", coord_system="normalized_100",
        start_x=68.0, start_y=36.0, end_x=81.0, end_y=44.0, goal_mouth_y=52.2, goal_mouth_z=2.15,
        outcome="goal", shooter_id="fullkrug", passer_id="lynen", goalkeeper_id="bredlow", defender_id="chabot",
        body_part="right_foot", shot_modifier="through_ball", finish_type="power",
        home_team="werder_bremen", away_team="vfb_stuttgart", home_kit="away", away_kit="away",
        view="side_view", target_goal_side="home", ambient_crowd="full", aspect_ratio="9:16",
        score_home=3, score_away=0, minute="90+2'", celebration_closeup=True,
    )
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    pb["home_gk_kit"] = pb["away_gk_kit"] = pb["gk_kit"] = "gk_away"
    tl = generate_timeline_from_playbook(pb)
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    job = generate_composite_job(tl, paths_cfg)

    t_goal = float(tl["goal_event"]["t_goal"])
    cam_pos = job["camera"]["anim"]["pos"]
    cam_zoom = job["camera"]["anim"]["zoom"]

    def _sample(kfs, t_q, key):
        if t_q <= kfs[0]["t"]:
            return float(kfs[0][key])
        for i in range(len(kfs) - 1):
            a, b = kfs[i], kfs[i + 1]
            if a["t"] <= t_q <= b["t"]:
                u = (t_q - a["t"]) / max(1e-6, b["t"] - a["t"])
                return float(a[key]) + u * (float(b[key]) - float(a[key]))
        return float(kfs[-1][key])

    # Prüfe am Einschlag (t_goal) und t_goal + 0.45s: Torlinie (413.5) + Netz (298.5) + TW komplett im Bild!
    for t_chk in (t_goal - 0.15, t_goal, t_goal + 0.45):
        cx = _sample(cam_pos, t_chk, "x")
        cz = _sample(cam_zoom, t_chk, "zoom")
        w_v = (1440.0 * 9.0 / 16.0) / cz
        le = cx - w_v / 2.0
        re = cx + w_v / 2.0
        assert le <= 298.5 - 0.10 * w_v, (
            f"At t={t_chk:.2f}s (t_goal={t_goal:.2f}s), goal net clipped on left edge! cx={cx:.1f}, le={le:.1f}"
        )
        assert le + 0.15 * w_v <= 413.5 <= re - 0.15 * w_v, (
            f"At t={t_chk:.2f}s, goal line 413.5 lacks 15% safety margin: [{le:.1f}, {re:.1f}]"
        )
