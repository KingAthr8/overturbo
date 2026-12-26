"""
SSOT 3-Akt-Deadball-Broadcast-Cut (`front_to_closeup_to_goal_replay`):
- Akt 1 (`front_view`): Live-Schuss, Einschlag, Score-Flip, kurzes Loslaufen (`0.0s -> t_goal + 1.4s`)
- Akt 2 (`celebration_closeup`): Club-Wipe + Halbnahe Jubel + Lower Third (`~2.5s`)
- Akt 3 (`goal_review` Slow-Mo-Replay): White-Flash + `REPLAY`-Badge, startet `~0.6s` vor `t_goal`
  in 0.7x Slow-Mo (`~3.0s` Ausgabedauer), zentriert aufs volle Tor (`zoom 1.0 -> 1.12` Push-in
  Richtung Einschlag-Ecke), alle Akteure von Frame 1 an aktiv, Scorebug flippt beim Einschlag erneut hoch.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple


DEFAULT_ACT1_CUT_OFFSET_SEC = 1.40
DEFAULT_ACT2_CLOSEUP_DURATION_SEC = 2.00
DEFAULT_ACT3_PRE_GOAL_SEC = 0.85
DEFAULT_ACT3_POST_GOAL_SEC = 1.35
DEFAULT_ACT3_SLOWMO_SPEED = 0.55
DEFAULT_ACT3_PUSHIN_ZOOM = 1.15


def _resolve_impact_corner_xy(tl_gr: Dict[str, Any]) -> Tuple[float, float]:
    """Leitet die Ziel-Ecke für den sanften Push-in-Zoom in `goal_review` ab."""
    goal_evt = tl_gr.get("goal_event") or {}
    target = str(goal_evt.get("target") or "").lower()
    # Kalibrierte goal_review-Torpunkte (2560x1440):
    # Tor-Mitte (1276.8, 500), Pfosten 911.5..1642.0, Latte 337.0, Linie 639.5
    if "left" in target:
        tx = 1140.0
    elif "right" in target:
        tx = 1415.0
    else:
        tx = 1276.8

    if any(k in target for k in ("corner", "high", "top", "crossbar", "oben")):
        ty = 505.0
    else:
        ty = 565.0
    return tx, ty


def build_goal_review_replay_camera_track(
    t_goal_rel: float,
    replay_src_duration: float,
    tl_gr: Dict[str, Any],
    start_zoom: float = 1.0,
    end_zoom: float = DEFAULT_ACT3_PUSHIN_ZOOM,
) -> List[Dict[str, Any]]:
    """
    Erzeugt den `goal_review` Replay-Kamerapfad:
    - Start zentriert auf das volle Tor (`zoom = 1.0` in 9:16 = beide Pfosten + Netzstangen voll im Bild)
    - Push-in-Zoom (`1.0 -> 1.15`) zeitlich exakt auf den Einschlag synchronisiert:
      Start bei `t_goal_rel - 0.45s`, Ziel-Zoom bei `t_goal_rel + 0.25s`, danach ruhiges Halten (kein Drift).
    """
    center_x = 1276.8
    center_y = 560.0
    start_cx = center_x

    # Bei seitlichen Freistoessen und Open-Play-Abschluessen das Start-Framing leicht Richtung
    # Schuetze (und ggf. Mauer) verschieben, sodass Tor + Schuetze im 9:16-Bild bleiben.
    entities = tl_gr.get("entities") or []
    pb_type_cam = str((tl_gr.get("playbook") or {}).get("playbook_type") or "").lower()
    use_dynamic_start_cx = (
        pb_type_cam in ("freekick", "open_play")
        or any(str(e.get("entity_id", "")).startswith("player_wall_") for e in entities)
    )
    if use_dynamic_start_cx:
        ref_x = None
        scorer_eid = str((tl_gr.get("goal_event") or {}).get("scorer_id") or "").strip()
        target_eids = tuple(
            e_id for e_id in (scorer_eid, "player_shooter", "player_striker") if e_id
        )
        for target_eid in target_eids:
            for ent in entities:
                if str(ent.get("entity_id", "")) == target_eid:
                    sp = ent.get("spawn_offset") or {}
                    if "x" in sp:
                        ref_x = float(sp["x"])
                    break
            if ref_x is not None:
                break
        if ref_x is None:
            for prop in tl_gr.get("props") or []:
                if prop.get("prop_entity_id") == "ball" or "ball" in str(prop.get("prop_id", "")).lower():
                    for m in prop.get("mode_timeline") or []:
                        pos = (m.get("anim") or {}).get("pos") or []
                        if pos and "x" in pos[0]:
                            ref_x = float(pos[0]["x"])
                            break
                    if ref_x is not None:
                        break
        if ref_x is not None:
            if pb_type_cam == "open_play":
                shift = max(-240.0, min(240.0, (ref_x - center_x) * 0.48))
            else:
                shift = max(-145.0, min(145.0, (ref_x - center_x) * 0.35))
            start_cx = round(center_x + shift, 1)

    tx, ty = _resolve_impact_corner_xy(tl_gr)
    t_push_start = round(max(0.05, t_goal_rel - 0.45), 3)
    t_push_end = round(min(max(t_push_start + 0.35, t_goal_rel + 0.25), max(t_push_start + 0.4, replay_src_duration - 0.05)), 3)
    t_end = round(max(t_push_end + 0.05, replay_src_duration), 3)

    # Bei 2-Kontakt-Eckbällen (player_relay am 1. Pfosten -> player_striker am 2. Pfosten):
    # Kamera weich von 1. Pfosten (mind. 150px Randpuffer im 9:16-Frame) über 2. Pfosten zum Tor führen!
    relay_ent = next((e for e in entities if str(e.get("entity_id") or "") == "player_relay"), None)
    if pb_type_cam == "corner" and relay_ent is not None:
        r_x = float((relay_ent.get("spawn_offset") or {}).get("x", center_x))
        st_ent = next((e for e in entities if str(e.get("entity_id") or "") == "player_striker"), None)
        s_x = float((st_ent.get("spawn_offset") or {}).get("x", center_x)) if st_ent else center_x
        half_w_916 = 405.0 / max(0.5, float(start_zoom))
        margin_916 = 165.0

        def _fit_x_in_916(target_px: float, base_cx: float) -> float:
            cx_v = base_cx + max(-220.0, min(220.0, (target_px - base_cx) * 0.55))
            if target_px > cx_v + half_w_916 - margin_916:
                cx_v = target_px + margin_916 - half_w_916
            elif target_px < cx_v - half_w_916 + margin_916:
                cx_v = target_px - margin_916 + half_w_916
            return round(max(half_w_916, min(2560.0 - half_w_916, cx_v)), 1)

        relay_cx = _fit_x_in_916(r_x, center_x)
        striker_cx = _fit_x_in_916(s_x, center_x)
        t_shot_rel_c = float((tl_gr.get("goal_event") or {}).get("t_shot") or max(0.55, t_goal_rel - 0.50))
        t_rel_hold = round(max(0.15, min(t_shot_rel_c - 0.25, 0.44)), 3)
        t_pan_st = round(max(t_rel_hold + 0.15, min(t_push_start, t_shot_rel_c)), 3)
        return [
            {"t": 0.0, "x": relay_cx, "y": center_y, "zoom": float(start_zoom), "ease": "linear", "pin_camera": True},
            {"t": t_rel_hold, "x": relay_cx, "y": center_y, "zoom": float(start_zoom), "ease": "ease_in_out", "pin_camera": True},
            {"t": t_pan_st, "x": striker_cx, "y": center_y, "zoom": float(start_zoom), "ease": "ease_in_out", "pin_camera": True},
            {"t": t_push_end, "x": tx, "y": ty, "zoom": float(end_zoom), "ease": "ease_in_out", "pin_camera": True},
            {"t": t_end, "x": tx, "y": ty, "zoom": float(end_zoom), "ease": "linear", "pin_camera": True},
        ]

    # Bei Rebound-Replays (1. Abschluss -> GK-Parade -> Nachschuss):
    # Kamera zentriert auf das volle Tor (center_x=1276.8, beide Pfosten 911..1642 voll im 9:16-Bild!)
    # halten, damit Parade + Ball am Handschuh + Abpraller nicht am rechten Bildrand abgeschnitten werden.
    t_shot_rel = float((tl_gr.get("goal_event") or {}).get("t_shot") or 0.0)
    if bool((tl_gr.get("goal_event") or {}).get("is_rebound")) and t_push_start > 0.35:
        return [
            {
                "t": 0.0,
                "x": round(center_x, 1),
                "y": center_y,
                "zoom": float(start_zoom),
                "ease": "linear",
                "pin_camera": True,
            },
            {
                "t": t_push_start,
                "x": round(center_x, 1),
                "y": center_y,
                "zoom": float(start_zoom),
                "ease": "ease_in_out",
                "pin_camera": True,
            },
            {
                "t": t_push_end,
                "x": round(tx, 1),
                "y": round(ty, 1),
                "zoom": float(end_zoom),
                "ease": "ease_out",
                "pin_camera": True,
            },
            {
                "t": t_end,
                "x": round(tx, 1),
                "y": round(ty, 1),
                "zoom": float(end_zoom),
                "ease": "linear",
                "pin_camera": True,
            },
        ]

    # Bei mehrstufigen Replays mit sichtbarer Vorlage vor t_shot: sanfter Schwenk von
    # der Vorlagen-Position (z. B. Katic-Kopfball) zur Schussposition (Karaman) und ins Tor!
    assist_cx = start_cx
    if use_dynamic_start_cx and t_shot_rel >= 0.70:
        ball_assist_x = None
        for prop in tl_gr.get("props") or []:
            if prop.get("prop_entity_id") == "ball" or "ball" in str(prop.get("prop_id", "")).lower():
                for m in prop.get("mode_timeline") or []:
                    ms = float(m.get("t_start", 0.0))
                    me = float(m.get("t_end", 0.0))
                    pos = (m.get("anim") or {}).get("pos") or []
                    if pos and ms <= 0.30 and me >= 0.10 and (me - ms) >= 0.35:
                        ball_assist_x = float(pos[0]["x"])
                        break
                if ball_assist_x is not None:
                    break
        if ball_assist_x is not None and abs(ball_assist_x - start_cx) > 300.0:
            # 9:16-Viewport bei zoom=1.0 ist 810 px breit (half=405 px) -> sanft Richtung Vorlage
            # schwenken, aber IMMER so klemmen, dass der Torschütze (`ref_x`) ab t=0.0 im Bild bleibt
            # (kein Pop-in erst bei t=2.0s in #01!).
            assist_shift = max(-420.0, min(420.0, (ball_assist_x - center_x) * 0.65))
            cand_assist_cx = round(center_x + assist_shift, 1)
            if ref_x is not None:
                cand_assist_cx = round(max(ref_x - 310.0, min(ref_x + 310.0, cand_assist_cx)), 1)
            assist_cx = cand_assist_cx

    if abs(assist_cx - start_cx) > 40.0 and t_shot_rel >= 0.70 and t_push_start > 0.45:
        t_hold_assist = round(min(0.25, t_shot_rel * 0.20), 3)
        t_arrive_shooter = round(max(t_hold_assist + 0.25, min(t_push_start - 0.08, t_shot_rel - 0.15)), 3)
        return [
            {
                "t": 0.0,
                "x": assist_cx,
                "y": center_y,
                "zoom": float(start_zoom),
                "ease": "linear",
                "pin_camera": True,
            },
            {
                "t": t_hold_assist,
                "x": assist_cx,
                "y": center_y,
                "zoom": float(start_zoom),
                "ease": "ease_in_out",
                "pin_camera": True,
            },
            {
                "t": t_arrive_shooter,
                "x": start_cx,
                "y": center_y,
                "zoom": float(start_zoom),
                "ease": "ease_in_out",
                "pin_camera": True,
            },
            {
                "t": t_push_start,
                "x": start_cx,
                "y": center_y,
                "zoom": float(start_zoom),
                "ease": "ease_in_out",
                "pin_camera": True,
            },
            {
                "t": t_push_end,
                "x": round(tx, 1),
                "y": round(ty, 1),
                "zoom": float(end_zoom),
                "ease": "ease_out",
                "pin_camera": True,
            },
            {
                "t": t_end,
                "x": round(tx, 1),
                "y": round(ty, 1),
                "zoom": float(end_zoom),
                "ease": "linear",
                "pin_camera": True,
            },
        ]

    return [
        {
            "t": 0.0,
            "x": start_cx,
            "y": center_y,
            "zoom": float(start_zoom),
            "ease": "linear",
            "pin_camera": True,
        },
        {
            "t": t_push_start,
            "x": start_cx,
            "y": center_y,
            "zoom": float(start_zoom),
            "ease": "ease_in_out",
            "pin_camera": True,
        },
        {
            "t": t_push_end,
            "x": round(tx, 1),
            "y": round(ty, 1),
            "zoom": float(end_zoom),
            "ease": "ease_out",
            "pin_camera": True,
        },
        {
            "t": t_end,
            "x": round(tx, 1),
            "y": round(ty, 1),
            "zoom": float(end_zoom),
            "ease": "linear",
            "pin_camera": True,
        },
    ]


def _is_passive_cross_view_entity(ent: Dict[str, Any]) -> bool:
    """Identifies passive outfield entities (defense bots, attacking support bots, ambient actors)
    that must share canonical world coordinates & player_ids between Act 1 and Act 3."""
    if not isinstance(ent, dict):
        return False
    if ent.get("is_wall"):
        return False
    eid = str(ent.get("entity_id") or "").lower()
    if eid == "player_gk" or "wall" in eid or str(ent.get("role") or "").lower() == "gk":
        return False
    if ent.get("is_attack_support") or ent.get("is_ambient") or ent.get("is_defender_matchup"):
        return True
    return eid.startswith(("defense_", "defender_matchup_", "player_fk_support_", "attack_support_", "ambient_"))


def _sync_passive_entities_cross_view(
    tl_src: Dict[str, Any],
    tl_dst: Dict[str, Any],
    src_view_id: str,
    dst_view_id: str,
    goal_side: str,
) -> int:
    """
    Canonical Cross-View SSOT sync:
    Replaces independently-rolled passive outfield entities in `tl_dst` (`goal_review`)
    with exact world-projected copies of the passive entities from `tl_src` (`side_view`/`front_view`),
    preserving identical `player_id`s, clubs, kits, actions, and goal-relative world trajectories `(gd, lat)`.
    """
    src_ents = tl_src.get("entities") or []
    dst_ents = tl_dst.get("entities") or []
    passive_src = [e for e in src_ents if _is_passive_cross_view_entity(e)]
    if not passive_src:
        return 0

    from pathlib import Path
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import (
        Pitch,
        goal_relative_to_logical,
        logical_to_goal_relative,
        transform_cam_between_views,
    )
    from pipeline.core.vector_math import resolve_actor_view_from_vectors
    from pipeline.physics.player_physics import get_player_scale
    from pipeline.playbook_helpers import get_octant_distance

    project_root = Path(__file__).resolve().parents[3]
    paths_cfg = load_paths_config(project_root / "config" / "paths_config.json")
    bg_src = resolve_background({"view_id": src_view_id, "original_view_id": src_view_id, "goal_side": goal_side}, paths_cfg)
    bg_dst = resolve_background({"view_id": dst_view_id, "original_view_id": dst_view_id, "goal_side": goal_side}, paths_cfg)
    pitch_src = Pitch(bg_src)
    pitch_dst = Pitch(bg_dst)

    def _project_pt(sx: float, sy: float) -> Tuple[float, float]:
        lx, ly = pitch_src.screen_to_logical(float(sx), float(sy))
        gd, lat = logical_to_goal_relative(float(lx), float(ly), src_view_id, goal_side)
        dlx, dly = goal_relative_to_logical(gd, lat, dst_view_id, goal_side)
        dsx, dsy = pitch_dst.logical_to_screen(float(dlx), float(dly))
        return round(float(dsx), 2), round(float(dsy), 2)

    def _passive_ref_time(tl: Dict[str, Any]) -> Optional[float]:
        wp_tk = (tl.get("world_positions") or {}).get("t_kick")
        ge = tl.get("goal_event") or {}
        for cand in (wp_tk, ge.get("t_shot"), ge.get("t_goal")):
            if cand is not None:
                try:
                    fv = float(cand)
                    if fv > 0.0:
                        return fv
                except (TypeError, ValueError):
                    pass
        return None

    def _interp_route_xy(rts: list, t_q: float) -> Tuple[float, float]:
        if not rts:
            return 0.0, 0.0
        if t_q <= float(rts[0].get("t", 0.0) or 0.0):
            return float(rts[0].get("x", 0.0) or 0.0), float(rts[0].get("y", 0.0) or 0.0)
        for i in range(len(rts) - 1):
            t0 = float(rts[i].get("t", 0.0) or 0.0)
            t1 = float(rts[i + 1].get("t", 0.0) or 0.0)
            if t_q <= t1:
                a = (t_q - t0) / max(1e-6, t1 - t0)
                x0, y0 = float(rts[i].get("x", 0.0) or 0.0), float(rts[i].get("y", 0.0) or 0.0)
                x1, y1 = float(rts[i + 1].get("x", 0.0) or 0.0), float(rts[i + 1].get("y", 0.0) or 0.0)
                return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
        return float(rts[-1].get("x", 0.0) or 0.0), float(rts[-1].get("y", 0.0) or 0.0)

    def _align_passive_timing(ent: Dict[str, Any], dt_shift: float) -> None:
        if abs(dt_shift) <= 0.001:
            return
        acts = ent.get("actions") or []
        if not acts:
            return
        if dt_shift > 0.0:
            first_act = acts[0]
            if str(first_act.get("action_id") or "") == "idle":
                old_dur = float(first_act.get("duration_sec", 0.0) or 0.0)
                new_dur = round(old_dur + dt_shift, 3)
                first_act["duration_sec"] = new_dur
                if "duration" in first_act:
                    first_act["duration"] = new_dur
                rts = first_act.get("routes")
                if isinstance(rts, list) and rts:
                    last_r = dict(rts[-1])
                    last_r["t"] = round(float(last_r.get("t", old_dur) or 0.0) + dt_shift, 3)
                    rts[-1] = last_r
                if "t_end" in first_act and first_act["t_end"] is not None:
                    first_act["t_end"] = round(float(first_act["t_end"]) + dt_shift, 3)
                shift_rest = acts[1:]
            else:
                pad_view = str(first_act.get("view") or ent.get("view") or "CAM_back")
                acts.insert(0, {
                    "action_id": "idle",
                    "view": pad_view,
                    "duration_sec": round(dt_shift, 3),
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": round(dt_shift, 3), "x": 0.0, "y": 0.0},
                    ],
                })
                ent["actions"] = acts
                shift_rest = acts[1:]
            for act_tail in shift_rest:
                for tk in ("t_start", "t_end"):
                    if tk in act_tail and act_tail[tk] is not None:
                        act_tail[tk] = round(float(act_tail[tk]) + dt_shift, 3)
        else:
            rem = -dt_shift
            sp_cur = ent.get("spawn_offset") or {}
            sx, sy = float(sp_cur.get("x", 0.0)), float(sp_cur.get("y", 0.0))
            new_acts = []
            for idx_a, act in enumerate(acts):
                dur = float(act.get("duration_sec", 0.0) or 0.0)
                rts = act.get("routes") if isinstance(act.get("routes"), list) else []
                if rem <= 1e-6:
                    new_acts.append(act)
                elif rem >= dur - 1e-6:
                    if rts:
                        sx += float(rts[-1].get("x", 0.0) or 0.0)
                        sy += float(rts[-1].get("y", 0.0) or 0.0)
                    rem -= dur
                else:
                    dx_c, dy_c = _interp_route_xy(rts, rem)
                    sx += dx_c
                    sy += dy_c
                    new_dur = round(dur - rem, 3)
                    act["duration_sec"] = new_dur
                    if "duration" in act:
                        act["duration"] = new_dur
                    if rts:
                        kept_r = [{"t": 0.0, "x": 0.0, "y": 0.0}]
                        for r in rts:
                            rt = float(r.get("t", 0.0) or 0.0)
                            if rt > rem + 1e-6:
                                kept_r.append({
                                    **r,
                                    "t": round(rt - rem, 3),
                                    "x": round(float(r.get("x", 0.0) or 0.0) - dx_c, 2),
                                    "y": round(float(r.get("y", 0.0) or 0.0) - dy_c, 2),
                                })
                        if len(kept_r) == 1:
                            ex, ey = float(rts[-1].get("x", 0.0) or 0.0), float(rts[-1].get("y", 0.0) or 0.0)
                            kept_r.append({"t": new_dur, "x": round(ex - dx_c, 2), "y": round(ey - dy_c, 2)})
                        act["routes"] = kept_r
                    new_acts.append(act)
                    rem = 0.0
            if new_acts:
                ent["actions"] = new_acts
                ent["spawn_offset"] = {"x": round(sx, 2), "y": round(sy, 2)}
                ent["scale_mul"] = round(float(get_player_scale(sy, bg_dst)), 4)
                ent["z_index"] = round(3000.0 + sy * 0.1, 2)

    _t_src_ref = _passive_ref_time(tl_src)
    _t_dst_ref = _passive_ref_time(tl_dst)
    _dt_shift = round(_t_dst_ref - _t_src_ref, 3) if (_t_src_ref is not None and _t_dst_ref is not None) else 0.0

    kept_dst = [e for e in dst_ents if not _is_passive_cross_view_entity(e)]
    synced_count = 0
    for src_ent in passive_src:
        sp = src_ent.get("spawn_offset")
        if not isinstance(sp, dict) or "x" not in sp or "y" not in sp:
            continue
        dst_ent = copy.deepcopy(src_ent)
        try:
            src_cur_x = float(sp["x"])
            src_cur_y = float(sp["y"])
            dst_spawn_x, dst_spawn_y = _project_pt(src_cur_x, src_cur_y)
        except Exception:
            continue

        dst_ent["spawn_offset"] = {"x": dst_spawn_x, "y": dst_spawn_y}
        dst_ent["scale_mul"] = round(float(get_player_scale(dst_spawn_y, bg_dst)), 4)
        dst_ent["z_index"] = round(3000.0 + dst_spawn_y * 0.1, 2)
        if dst_ent.get("view"):
            try:
                dst_ent["view"] = transform_cam_between_views(
                    str(dst_ent["view"]), src_view_id, goal_side, dst_view_id, goal_side
                )
            except Exception:
                pass

        dst_cur_x, dst_cur_y = dst_spawn_x, dst_spawn_y
        for act in dst_ent.get("actions") or []:
            if act.get("view"):
                try:
                    act["view"] = transform_cam_between_views(
                        str(act["view"]), src_view_id, goal_side, dst_view_id, goal_side
                    )
                except Exception:
                    pass
            routes = act.get("routes")
            if isinstance(routes, list) and routes:
                new_routes = []
                act_src_origin_x, act_src_origin_y = src_cur_x, src_cur_y
                act_dst_origin_x, act_dst_origin_y = dst_cur_x, dst_cur_y
                for r in routes:
                    rx_src = act_src_origin_x + float(r.get("x", 0.0) or 0.0)
                    ry_src = act_src_origin_y + float(r.get("y", 0.0) or 0.0)
                    try:
                        rx_dst, ry_dst = _project_pt(rx_src, ry_src)
                    except Exception:
                        rx_dst, ry_dst = act_dst_origin_x, act_dst_origin_y
                    nr = dict(r)
                    nr["x"] = round(rx_dst - act_dst_origin_x, 2)
                    nr["y"] = round(ry_dst - act_dst_origin_y, 2)
                    new_routes.append(nr)
                act["routes"] = new_routes
                last_orig = routes[-1]
                src_cur_x = act_src_origin_x + float(last_orig.get("x", 0.0) or 0.0)
                src_cur_y = act_src_origin_y + float(last_orig.get("y", 0.0) or 0.0)
                dst_cur_x = act_dst_origin_x + float(new_routes[-1]["x"])
                dst_cur_y = act_dst_origin_y + float(new_routes[-1]["y"])

        _align_passive_timing(dst_ent, _dt_shift)
        # Collect destination ball ground_y keyframes so jockey_defend & disappointed face the ball in dst_view
        _dst_ball_kfs: list[dict[str, float]] = []
        for _pr_d in (tl_dst.get("props") or []):
            if _pr_d.get("prop_entity_id") == "ball" or "ball" in str(_pr_d.get("prop_id", "")).lower():
                for _seg_d in (_pr_d.get("mode_timeline") or []):
                    _s0_d = float(_seg_d.get("t_start", 0.0) or 0.0)
                    for _kp_d in ((_seg_d.get("anim") or {}).get("pos") or []):
                        _gy_d = _kp_d.get("ground_y")
                        _dst_ball_kfs.append({
                            "t": round(_s0_d + float(_kp_d.get("t", 0.0) or 0.0), 4),
                            "x": float(_kp_d["x"]),
                            "y": float(_gy_d if _gy_d is not None else _kp_d["y"]),
                        })
                break
        _dst_ball_kfs.sort(key=lambda k: k["t"])

        def _sample_dst_ball(t_q: float) -> Optional[Tuple[float, float]]:
            if not _dst_ball_kfs:
                return None
            if t_q <= _dst_ball_kfs[0]["t"]:
                return _dst_ball_kfs[0]["x"], _dst_ball_kfs[0]["y"]
            if t_q >= _dst_ball_kfs[-1]["t"]:
                return _dst_ball_kfs[-1]["x"], _dst_ball_kfs[-1]["y"]
            for a_k, b_k in zip(_dst_ball_kfs, _dst_ball_kfs[1:]):
                if a_k["t"] <= t_q <= b_k["t"]:
                    u_k = (t_q - a_k["t"]) / max(1e-6, b_k["t"] - a_k["t"])
                    return (
                        a_k["x"] + u_k * (b_k["x"] - a_k["x"]),
                        a_k["y"] + u_k * (b_k["y"] - a_k["y"]),
                    )
            return _dst_ball_kfs[0]["x"], _dst_ball_kfs[0]["y"]

        from pipeline.resolvers.open_play_primitives import resolve_face_the_ball_view

        # Re-align pure locomotion sprite views (`jog`, `fast_run`, `run`) to the projected screen route vector,
        # keep `bind_run_to_idle` aligned to its preceding locomotion view, and keep `jockey_defend` /
        # `disappointed` facing the ball/attacker in `dst_view_id`!
        _vx = float(dst_ent["spawn_offset"]["x"])
        _vy = float(dst_ent["spawn_offset"]["y"])
        _t_vcur = float(dst_ent.get("t_offset", 0.0) or 0.0)
        _dst_acts = dst_ent.get("actions") or []
        _prev_resolved_view = ""
        for _act in _dst_acts:
            _rts = _act.get("routes") or []
            _dx = float(_rts[-1].get("x", 0.0) or 0.0) if _rts else 0.0
            _dy = float(_rts[-1].get("y", 0.0) or 0.0) if _rts else 0.0
            _dur_a = float(_act.get("duration_sec", 0.0) or 0.0)
            _aid_a = str(_act.get("action_id") or "")
            if (
                _aid_a in ("jog", "fast_run", "run")
                and (_dx * _dx + _dy * _dy) ** 0.5 > 20.0
            ):
                _act["view"] = resolve_actor_view_from_vectors(
                    pos_start=(_vx, _vy),
                    pos_end=(_vx + _dx, _vy + _dy),
                    camera_view=dst_view_id,
                    coord_system="screen",
                    use_eight_way=True,
                )
            elif _aid_a == "bind_run_to_idle" and _prev_resolved_view:
                _act["view"] = _prev_resolved_view
            elif _aid_a in ("jockey_defend", "disappointed") and _dst_ball_kfs:
                _b_mid = _sample_dst_ball(_t_vcur + 0.5 * _dur_a)
                if _b_mid is not None:
                    _act["view"] = resolve_face_the_ball_view(
                        (_vx + 0.5 * _dx, _vy + 0.5 * _dy),
                        _b_mid,
                        camera_view=dst_view_id,
                        fallback_view=str(_act.get("view") or "CAM_front"),
                        use_eight_way=True,
                    )
            _prev_resolved_view = str(_act.get("view") or _prev_resolved_view)
            _vx += _dx
            _vy += _dy
            _t_vcur += _dur_a
        # Smooth any >= 90 deg view turns across projected defense_chain actions (and bridge idle views)
        if dst_ent.get("is_defense_chain") and len(_dst_acts) >= 2:
            from pipeline.resolvers.ambient_actors import _smooth_ambient_action_views
            dst_ent["actions"] = _smooth_ambient_action_views(_dst_acts, allow_split=True)
            _dst_acts = dst_ent["actions"]
            if _dst_acts and _dst_acts[0].get("view"):
                dst_ent["view"] = _dst_acts[0]["view"]
        else:
            # Bridge idle actions adjacent to re-aligned locomotion so perspective projection
            # does not introduce a >= 90 deg VIEW_SNAP on entry or exit idle.
            for _idx, _act in enumerate(_dst_acts):
                if str(_act.get("action_id") or "").strip().lower() != "idle":
                    continue
                _cur_v = str(_act.get("view") or "").strip()
                if not _cur_v:
                    continue
                _prev_v = str(_dst_acts[_idx - 1].get("view") or "").strip() if _idx > 0 else ""
                _next_v = str(_dst_acts[_idx + 1].get("view") or "").strip() if _idx + 1 < len(_dst_acts) else ""
                if _prev_v and get_octant_distance(_prev_v, _cur_v) >= 2:
                    if not _next_v or get_octant_distance(_prev_v, _next_v) <= 1:
                        _act["view"] = _prev_v
                elif _next_v and get_octant_distance(_cur_v, _next_v) >= 2:
                    if not _prev_v or get_octant_distance(_prev_v, _next_v) <= 1:
                        _act["view"] = _next_v
        kept_dst.append(dst_ent)
        synced_count += 1

    tl_dst["entities"] = kept_dst
    return synced_count


def build_deadball_3act_timelines(
    playbook_data: Dict[str, Any],
    base_out_name: str,
    eff_face_mode: str = "stylized",
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Baut die beiden Timelines für den 3-Akt-Deadball-Broadcast-Cut:
    1. `tl_act12`: Akt 1 (`front_view`, `0.0s -> t_goal + 1.4s`) + Akt 2 (`celebration_closeup`, `2.5s`)
    2. `tl_act3`:  Akt 3 (`goal_review` Replay, getrimmt auf `[t_goal - 0.6s, t_goal + 1.5s]`,
                   mit `REPLAY`-Badge, Scorebug Vor-Tor-Stand -> Flip bei Einschlag,
                   Push-in-Zoom `1.0 -> 1.12` und 0.7x Slow-Mo-Metadata).
    """
    from pipeline.core.pitch import (
        normalize_playbook_positions_for_view,
        resolve_physical_source_view,
        transform_playbook_between_views,
    )
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.playbook_helpers import trim_timeline_for_replay

    preserved_fields = (
        "shooter_id", "passer_id", "receiver_id", "target_player_id",
        "attacking_players",
        "run_mode",
        "goalkeeper_id", "defender_id", "initial_shooter_id",
        "second_shooter_id", "rebound_shooter_id", "body_part",
        "finish_type", "gk_fake_side_step", "gk_speculate_side",
    )

    goal_side = playbook_data.get("goal_side")
    if not goal_side:
        raw_v = str(playbook_data.get("view") or playbook_data.get("view_id") or "").lower()
        goal_side = "away" if (playbook_data.get("is_away_goal") or "away" in raw_v) else "home"

    pb_type = str(playbook_data.get("playbook_type") or playbook_data.get("type") or "").lower()
    cut_offset = float(playbook_data.get("celebration_cut_offset_sec") or DEFAULT_ACT1_CUT_OFFSET_SEC)
    closeup_dur = float(playbook_data.get("celebration_closeup_duration_sec") or DEFAULT_ACT2_CLOSEUP_DURATION_SEC)
    slowmo_speed = float(playbook_data.get("goal_replay_slowmo_speed") or DEFAULT_ACT3_SLOWMO_SPEED)
    pre_goal_sec = float(playbook_data.get("goal_replay_pre_goal_sec") or DEFAULT_ACT3_PRE_GOAL_SEC)
    _default_post_goal = 0.55 if pb_type == "open_play" else DEFAULT_ACT3_POST_GOAL_SEC
    post_goal_sec = float(playbook_data.get("goal_replay_post_goal_sec") or _default_post_goal)

    # ── Akt 1 + Akt 2: Live (Corner/OpenPlay=side_view, Penalty/Freekick=front_view) -> Club-Wipe -> celebration_closeup ──
    src_view = resolve_physical_source_view(playbook_data)
    act1_view_id = "side_view" if pb_type in ("corner", "open_play") else "front_view"

    pb_act12 = copy.deepcopy(playbook_data)
    for field in preserved_fields:
        if field in playbook_data:
            pb_act12[field] = playbook_data[field]
    pb_act12["view"] = src_view
    pb_act12["view_id"] = src_view
    pb_act12["source_view"] = src_view
    if isinstance(pb_act12.get("camera"), dict):
        pb_act12["camera"]["view"] = src_view

    if src_view != act1_view_id:
        pb_act12 = transform_playbook_between_views(pb_act12, act1_view_id, goal_side)

    pb_act12["view"] = f"{act1_view_id}:{goal_side}"
    pb_act12["view_id"] = act1_view_id
    if isinstance(pb_act12.get("camera"), dict):
        pb_act12["camera"]["view"] = act1_view_id
    pb_act12["goal_side"] = goal_side
    pb_act12["is_away_goal"] = (goal_side == "away")
    pb_act12["face_mode"] = eff_face_mode
    pb_act12["out_name"] = f"{base_out_name}_act12_director"
    pb_act12["celebration_closeup"] = True
    pb_act12["celebration_transition"] = str(playbook_data.get("celebration_transition") or "wipe")
    pb_act12["celebration_cut_offset_sec"] = cut_offset
    pb_act12["celebration_closeup_duration_sec"] = closeup_dur
    pb_act12["use_animated_lower_third"] = True
    pb_act12["keep_scorebug_in_closeup"] = True
    pb_act12 = normalize_playbook_positions_for_view(pb_act12, act1_view_id, goal_side)

    tl_act12 = generate_timeline_from_playbook(pb_act12)
    tl_act12.setdefault("render", {})
    _is_act12_goal = bool((tl_act12.get("goal_event") or {}).get("is_goal", False))
    tl_act12["render"]["celebration_closeup"] = _is_act12_goal
    tl_act12["render"]["celebration_transition"] = pb_act12["celebration_transition"]
    tl_act12["render"]["celebration_cut_offset_sec"] = cut_offset
    tl_act12["render"]["celebration_closeup_duration_sec"] = closeup_dur
    tl_act12["render"]["use_animated_lower_third"] = _is_act12_goal
    tl_act12["render"]["keep_scorebug_in_closeup"] = _is_act12_goal
    tl_act12["face_mode"] = eff_face_mode

    # Nicht-Tor: kein erfundener 2.4s-Tor-Trim als "Goal Review" — sauber auf 1-Akt zurückfallen!
    if not _is_act12_goal:
        return tl_act12, None, {
            "goal_side": goal_side,
            "is_goal": False,
            "act1_only": True,
            "skipped_act3_reason": "non_goal",
        }

    # ── Akt 3: goal_review Slow-Mo Replay ────────────────────────────────────
    pb_gr = copy.deepcopy(playbook_data)
    _act12_is_rebound = bool((tl_act12.get("goal_event") or {}).get("is_rebound", False))
    for field in preserved_fields:
        if field == "body_part" and _act12_is_rebound:
            pb_gr.pop("body_part", None)
            continue
        if field in playbook_data:
            pb_gr[field] = playbook_data[field]
    pb_gr["view"] = src_view
    pb_gr["view_id"] = src_view
    pb_gr["source_view"] = src_view
    pb_gr["goal_side"] = goal_side
    pb_gr["is_away_goal"] = (goal_side == "away")
    if isinstance(pb_gr.get("camera"), dict):
        pb_gr["camera"]["view"] = src_view
    if src_view != "goal_review":
        pb_gr = transform_playbook_between_views(pb_gr, "goal_review", goal_side)
    pb_gr["view"] = "goal_review"
    pb_gr["view_id"] = "goal_review"
    pb_gr["source_view"] = "goal_review"
    if isinstance(pb_gr.get("camera"), dict):
        pb_gr["camera"]["view"] = "goal_review"
    pb_gr["goal_side"] = goal_side
    pb_gr["is_away_goal"] = (goal_side == "away")
    pb_gr["face_mode"] = eff_face_mode
    pb_gr["out_name"] = f"{base_out_name}_act3_goal_review"
    pb_gr["celebration_closeup"] = False
    pb_gr["use_animated_lower_third"] = False
    pb_gr["is_replay"] = True
    pb_gr["replay_badge"] = True
    pb_gr["hide_scorebug"] = True
    pb_gr["suppress_scorebug_in_replay"] = True
    if tl_act12.get("shared_shot_target_world"):
        pb_gr["shared_shot_target_world"] = list(tl_act12["shared_shot_target_world"])
    # Cross-View GK-Action-Parität: Übernehme die in Akt 1 gewählte Haupt-GK-Action
    # (z. B. `gk_jump_short_r` statt perspektivbedingtem Wechsel auf `gk_jump_r` + `roll_to_sit`),
    # damit Akt 3 (goal_review) dieselbe Torwart-Choreographie zeigt wie Akt 1.
    _act1_gk_jump_action = None
    for _ent in tl_act12.get("entities", []):
        if str(_ent.get("entity_id", "")).lower() == "player_gk":
            for _act in _ent.get("actions", []):
                _aid = str(_act.get("action_id") or "")
                if _aid.startswith(("gk_jump_short_goal_",)):
                    _act1_gk_jump_action = _aid.replace("gk_jump_short_goal_", "gk_jump_short_")
                    break
                if _aid.startswith(("gk_jump_short", "gk_jump", "gk_block_short", "gk_grab_down", "gk_catch_middle", "gk_save_rebound")):
                    _act1_gk_jump_action = _aid
                    break
            break
    if _act1_gk_jump_action:
        pb_gr["shared_gk_jump_action"] = _act1_gk_jump_action
    if tl_act12.get("ambient_world_plan"):
        transformed_amb = copy.deepcopy(tl_act12["ambient_world_plan"])
        # Entzerrung passiver/ambient Spieler in goal_review NUR wenn wirklich geklumpt (d_m < 2.2 m),
        # damit bereits sauber separierte Act-1-Ambients 1:1 welt-paritätisch bleiben.
        min_pair_m = 2.2
        def _clamp_lx_keep_sign(val: float) -> float:
            sgn = -1.0 if val < 0.0 else 1.0
            return round(sgn * max(12.0, min(50.5, abs(val))), 2)
        for _ in range(4):
            for i in range(len(transformed_amb)):
                for j in range(i + 1, len(transformed_amb)):
                    ai, aj = transformed_amb[i], transformed_amb[j]
                    if "lx" not in ai or "lx" not in aj:
                        continue
                    dx_m = float(aj["lx"]) - float(ai["lx"])
                    dy_m = float(aj["ly"]) - float(ai["ly"])
                    d_m = (dx_m * dx_m + dy_m * dy_m) ** 0.5
                    if d_m < min_pair_m:
                        if d_m < 1e-4:
                            ux, uy = 0.0, 1.0
                        else:
                            ux, uy = dx_m / d_m, dy_m / d_m
                        push = (min_pair_m - d_m) * 0.52
                        ai["lx"] = _clamp_lx_keep_sign(float(ai["lx"]) - ux * push)
                        ai["ly"] = round(max(-22.0, min(22.0, float(ai["ly"]) - uy * push)), 2)
                        aj["lx"] = _clamp_lx_keep_sign(float(aj["lx"]) + ux * push)
                        aj["ly"] = round(max(-22.0, min(22.0, float(aj["ly"]) + uy * push)), 2)
                        if "end_lx" in ai and "end_ly" in ai:
                            ai["end_lx"] = _clamp_lx_keep_sign(float(ai["end_lx"]) - ux * push)
                            ai["end_ly"] = round(max(-22.0, min(22.0, float(ai["end_ly"]) - uy * push)), 2)
                        if "end_lx" in aj and "end_ly" in aj:
                            aj["end_lx"] = _clamp_lx_keep_sign(float(aj["end_lx"]) + ux * push)
                            aj["end_ly"] = round(max(-22.0, min(22.0, float(aj["end_ly"]) + uy * push)), 2)
        pb_gr["shared_ambient_world_plan"] = transformed_amb

    pb_gr = normalize_playbook_positions_for_view(pb_gr, "goal_review", goal_side)
    tl_gr_full = generate_timeline_from_playbook(pb_gr)
    # Cross-View-SSOT: Übertrage alle passiven Feldspieler (defense_*, attack_support_*,
    # player_fk_support_*, ambient_*) 1:1 über kanonische torrelative Weltkoordinaten
    # aus Act 1 (tl_act12) in Act 3 (tl_gr_full), sodass Spieler-IDs, Rollen und Weltpositionen
    # zwischen side_view und goal_review exakt übereinstimmen!
    _sync_passive_entities_cross_view(
        tl_src=tl_act12,
        tl_dst=tl_gr_full,
        src_view_id=act1_view_id,
        dst_view_id="goal_review",
        goal_side=goal_side,
    )
    goal_evt_full = tl_gr_full.get("goal_event") or {}
    t_goal_full = float(goal_evt_full.get("t_goal") or 2.4)
    full_dur = float(tl_gr_full.get("duration_sec") or tl_gr_full.get("render", {}).get("duration_sec") or (t_goal_full + 2.0))

    _is_fk_cross = (pb_type == "freekick" and str(pb_gr.get("delivery_type") or "").lower() == "cross")
    t_kick_full = None if _is_fk_cross else (tl_gr_full.get("world_positions") or {}).get("t_kick")
    if t_kick_full is None and pb_type == "open_play" and goal_evt_full.get("t_shot") is not None:
        t_kick_full = float(goal_evt_full["t_shot"])
    if t_kick_full is None:
        _flight_starts = []
        for _bp in tl_gr_full.get("props", []):
            if _bp.get("prop_entity_id") == "ball" or "ball" in str(_bp.get("prop_id", "")).lower():
                for _m in _bp.get("mode_timeline", []):
                    _pm = str(_m.get("prop_mode_id", ""))
                    if _pm in ("ball_flight", "ball_curl", "ball_shot") or "flight" in _pm:
                        if "t_start" in _m:
                            _flight_starts.append(float(_m["t_start"]))
        if _flight_starts:
            _shots = [t for t in sorted(_flight_starts) if t < t_goal_full - 0.05]
            if not _shots:
                _shots = [t for t in sorted(_flight_starts) if t <= t_goal_full + 0.1]
            if _shots:
                t_kick_full = _shots[-1]

    t_trim_start = round(max(0.0, t_goal_full - pre_goal_sec), 3)
    if t_kick_full is not None and float(t_kick_full) > 0.0:
        _is_header_pb = "kopfball" in str((tl_gr_full.get("goal_event") or {}).get("finish_label", "")).lower() or any(
            "header" in str(_s.get("finish_type", "")).lower() for _s in (pb_gr.get("steps") or []) if isinstance(_s, dict)
        )
        _lead_in = (
            (0.85 if _is_header_pb else 0.45)
            if pb_type == "open_play"
            else (0.34 if pb_type == "corner" else (0.38 if _is_fk_cross else 0.35))
        )
        t_trim_start = round(max(0.0, min(t_trim_start, float(t_kick_full) - _lead_in)), 3)
        # Bei 2-Kontakt-Eckbällen (1. Pfosten Weiterleitung -> 2. Pfosten Abschluss):
        # beide Kontakte ins Act-3-Replay aufnehmen, wenn t_header - t_relay <= 1.65s!
        if pb_type == "corner" and pb_gr.get("relay"):
            _relay_t_cand = (tl_gr_full.get("world_positions") or {}).get("t_relay_contact")
            if _relay_t_cand is None:
                _c_flights = []
                for _bp in tl_gr_full.get("props", []):
                    if _bp.get("prop_entity_id") == "ball" or "ball" in str(_bp.get("prop_id", "")).lower():
                        for _m in _bp.get("mode_timeline", []):
                            if "flight" in str(_m.get("prop_mode_id", "")) and "t_start" in _m:
                                _c_flights.append(float(_m["t_start"]))
                _c_pre = [t for t in sorted(_c_flights) if t < float(t_kick_full) - 0.15]
                if _c_pre:
                    _relay_t_cand = _c_pre[-1]
            if _relay_t_cand is not None and 0.15 <= (float(t_kick_full) - float(_relay_t_cand)) <= 1.65:
                t_trim_start = round(max(0.0, min(t_trim_start, float(_relay_t_cand) - 0.44)), 3)
        # Bei mehrstufigen Open-Play-Szenen (z. B. Kopfball-Ablage -> Volley) die eingehende
        # Vorlagen-/Ablage-Ballflugbahn direkt vor t_shot lückenlos mit in Act 3 aufnehmen!
        if pb_type == "open_play":
            assist_start_cand = None
            for _bp in tl_gr_full.get("props", []):
                if _bp.get("prop_entity_id") == "ball" or "ball" in str(_bp.get("prop_id", "")).lower():
                    for _m in _bp.get("mode_timeline", []):
                        _pm = str(_m.get("prop_mode_id", ""))
                        _ms = float(_m.get("t_start", 0.0))
                        _me = float(_m.get("t_end", 0.0))
                        _pos = (_m.get("anim") or {}).get("pos") or []
                        if (
                            "flight" in _pm
                            and _me <= float(t_kick_full) + 0.05
                            and _me >= float(t_kick_full) - 0.65
                            and _ms < float(t_kick_full) - 0.30
                            and len(_pos) >= 2
                        ):
                            _dpx = ((float(_pos[-1]["x"]) - float(_pos[0]["x"])) ** 2 + (float(_pos[-1]["y"]) - float(_pos[0]["y"])) ** 2) ** 0.5
                            if _dpx > 40.0:
                                assist_start_cand = _ms if assist_start_cand is None else min(assist_start_cand, _ms)
            if assist_start_cand is not None:
                t_trim_start = round(max(0.0, min(t_trim_start, max(float(t_kick_full) - 1.65, assist_start_cand - 0.15))), 3)
            # Bei Rebound-Szenen (1. Abschluss -> Parade/Abpraller -> Nachschuss):
            # Replay-Fenster kurz vor dem 1. Abschluss / Beginn des GK-Sprungs ankern,
            # damit Kopfball/Erstschuss + voller GK-Sprung (ab Frame 1) + Abpraller + Nachschuss sichtbar sind.
            if bool((tl_gr_full.get("goal_event") or {}).get("is_rebound")):
                _reb_anchors = []
                # 1) Beginn des ersten GK-Sprungs (gk_jump_* / gk_block_*) in tl_gr_full
                for _ent in tl_gr_full.get("entities") or []:
                    if str(_ent.get("entity_id", "")) == "player_gk":
                        _t_cur = 0.0
                        for _act in _ent.get("actions") or []:
                            _aid = str(_act.get("action_id", "")).lower()
                            _dur = float(_act.get("duration_sec", 0.0) or 0.0)
                            if ("gk_jump" in _aid or "gk_block" in _aid or "gk_save_rebound" in _aid) and _t_cur < float(t_kick_full):
                                _reb_anchors.append(_t_cur)
                                break
                            _t_cur += _dur
                # 2) Beginn der 1. Schuss-Flugbahn vor dem Nachschuss
                _pre_flights = []
                for _bp in tl_gr_full.get("props") or []:
                    if _bp.get("prop_entity_id") == "ball" or "ball" in str(_bp.get("prop_id", "")).lower():
                        for _m in _bp.get("mode_timeline") or []:
                            _pm = str(_m.get("prop_mode_id", ""))
                            if "flight" in _pm and "t_start" in _m:
                                _ms = float(_m["t_start"])
                                if float(t_kick_full) - 3.2 <= _ms < float(t_kick_full) - 0.35:
                                    _pre_flights.append(_ms)
                if len(_pre_flights) >= 2:
                    # Zweitletzter Pre-Flight ist der Erstschuss (letzter ist der Abpraller)
                    _reb_anchors.append(sorted(_pre_flights)[-2])
                elif _pre_flights:
                    _reb_anchors.append(min(_pre_flights))
                # 3) Beginn der 1. Abschluss-Action (header/shoot/volley/scissor) vor dem Nachschuss
                for _ent in tl_gr_full.get("entities") or []:
                    if str(_ent.get("entity_id", "")) == "player_gk":
                        continue
                    _t_cur = 0.0
                    for _act in _ent.get("actions") or []:
                        _aid = str(_act.get("action_id", "")).lower()
                        _dur = float(_act.get("duration_sec", 0.0) or 0.0)
                        if any(k in _aid for k in ("header", "shoot", "volley", "scissor")) and float(t_kick_full) - 3.5 <= _t_cur < float(t_kick_full) - 0.4:
                            _reb_anchors.append(_t_cur)
                            break
                        _t_cur += _dur
                if _reb_anchors:
                    _earliest_reb = max(0.0, min(_reb_anchors) - 0.25)
                    # Sinnvolle Maximaldauer vor t_goal (3.8s), damit Slow-Mo flüssig bleibt
                    _earliest_reb = max(_earliest_reb, float(t_goal_full) - 3.8)
                    t_trim_start = round(min(t_trim_start, _earliest_reb), 3)
    _eff_post = max(float(post_goal_sec), 0.90) if pb_type == "open_play" else float(post_goal_sec)
    t_trim_end = round(min(full_dur, t_goal_full + _eff_post), 3)
    if t_trim_end - t_trim_start < 1.6:
        t_trim_end = round(t_trim_start + 2.1, 3)

    tl_act3 = trim_timeline_for_replay(tl_gr_full, t_trim_start, t_trim_end)
    # Entferne winzige (<0.05s) abgeschnittene Jubel-/Lauf-Reste am Replay-Ende (verhindert 1-Frame-VIEW_SNAP)
    for _ent3 in tl_act3.get("entities") or []:
        if str(_ent3.get("entity_id") or "") == "player_gk":
            continue
        _acts3 = _ent3.get("actions") or []
        if len(_acts3) >= 2 and float(_acts3[-1].get("duration_sec", 0.0) or 0.0) < 0.05:
            _sliver = float(_acts3[-1].get("duration_sec", 0.0) or 0.0)
            _acts3.pop()
            _acts3[-1]["duration_sec"] = round(float(_acts3[-1].get("duration_sec", 0.0) or 0.0) + _sliver, 3)
            _r3 = _acts3[-1].get("routes") or []
            if _r3:
                _r3[-1]["t"] = _acts3[-1]["duration_sec"]
    replay_src_dur = round(float(t_trim_end - t_trim_start), 3)
    t_goal_rel = round(max(0.1, t_goal_full - t_trim_start), 3)

    tl_act3.setdefault("render", {})
    tl_act3["render"]["is_replay"] = True
    tl_act3["render"]["replay_badge"] = True
    tl_act3["render"]["hide_scorebug"] = True
    tl_act3["render"]["suppress_scorebug_in_replay"] = True
    tl_act3["render"]["celebration_closeup"] = False
    # Vorab generierte Scorebug-/Uhr-UI-Elemente im Replay sauber entfernen (nur REPLAY-Badge bleibt)
    if isinstance(tl_act3.get("ui_elements"), list):
        _sb_types = {"creator_scorebug_base", "creator_clock", "creator_score_sep", "home_score", "away_score", "creator_goal_flash"}
        tl_act3["ui_elements"] = [
            u for u in tl_act3["ui_elements"]
            if str(u.get("sub_type", "")) not in _sb_types
        ]
    tl_act3["render"]["out_name"] = pb_gr["out_name"]
    tl_act3["render"]["duration_sec"] = replay_src_dur
    tl_act3["duration_sec"] = replay_src_dur
    tl_act3["duration"] = replay_src_dur
    tl_act3["face_mode"] = eff_face_mode

    # Scorebug im Replay: Vor-Tor-Stand bis t_goal_rel, dann erneuter Flip beim Einschlag
    if tl_act3.get("goal_event"):
        tl_act3["goal_event"]["t_goal"] = t_goal_rel
        if t_kick_full is not None:
            tl_act3["goal_event"]["t_shot"] = round(max(0.0, float(t_kick_full) - t_trim_start), 3)

    # Zentrierte Tor-Kamera (zoom 1.0 = beide Pfosten + Netzstangen) mit sanftem Push-in (1.0 -> 1.12)
    tl_act3["camera_track"] = build_goal_review_replay_camera_track(
        t_goal_rel=t_goal_rel,
        replay_src_duration=replay_src_dur,
        tl_gr=tl_act3,
        start_zoom=1.0,
        end_zoom=DEFAULT_ACT3_PUSHIN_ZOOM,
    )

    from pipeline.core.celebration_closeup import compute_dynamic_celebration_cut
    act1_t_goal = float((tl_act12.get("goal_event") or {}).get("t_goal") or t_goal_full)
    act1_t_cut = compute_dynamic_celebration_cut(
        tl_act12,
        act1_t_goal,
        explicit_cut_offset=float(playbook_data["celebration_cut_offset_sec"])
        if playbook_data.get("celebration_cut_offset_sec") is not None
        else None,
    )
    tl_act12["render"]["celebration_cut_offset_sec"] = round(max(0.65, act1_t_cut - act1_t_goal), 3)
    # Akt-1-Kamera-Ruhe bei 3-Akt-Ecken & -Freistößen mit Close-Up: nach t_goal NICHT mehr
    # zurück auf den Schützen reißen, sondern Tor + Keeper/Ball bis zum Act-2-Cut ruhig im Frame halten!
    if pb_type in ("corner", "freekick") and tl_act12["render"].get("celebration_closeup") and tl_act12.get("camera_track"):
        tl_act12["render"]["hold_impact_camera_until_cut"] = True
        _cleaned_cam = [
            dict(kf) for kf in tl_act12["camera_track"]
            if not (float(kf.get("t", 0.0)) > act1_t_goal and (kf.get("continuous_follow") or kf.get("target_id")))
        ]
        _act1_hold_end = round(max(
            act1_t_cut + 0.5,
            float(tl_act12.get("duration_sec") or (tl_act12.get("render") or {}).get("duration_sec") or (act1_t_cut + 1.0)),
        ), 3)
        if _cleaned_cam and float(_cleaned_cam[-1].get("t", 0.0)) < _act1_hold_end - 0.02 and "x" in _cleaned_cam[-1] and "y" in _cleaned_cam[-1]:
            _hold_kf = dict(_cleaned_cam[-1])
            _hold_kf["t"] = _act1_hold_end
            _hold_kf["ease"] = "linear"
            _cleaned_cam.append(_hold_kf)
        tl_act12["camera_track"] = _cleaned_cam
    meta = {
        "goal_side": goal_side,
        "act1_t_cut_sec": act1_t_cut,
        "act2_closeup_dur_sec": closeup_dur,
        "act12_est_dur_sec": round(act1_t_cut + closeup_dur, 3),
        "act3_trim_start_sec": t_trim_start,
        "act3_trim_end_sec": t_trim_end,
        "act3_src_dur_sec": replay_src_dur,
        "act3_t_goal_rel_sec": t_goal_rel,
        "act3_slowmo_speed": slowmo_speed,
        "act3_out_dur_sec": round(replay_src_dur / max(0.25, slowmo_speed), 3),
    }
    return tl_act12, tl_act3, meta


def build_3act_stitch_ffmpeg_cmd(
    ffmpeg_exe: str,
    act12_mp4: str,
    act3_mp4: str,
    final_mp4: str,
    dur_act12: float,
    slowmo_speed: float = DEFAULT_ACT3_SLOWMO_SPEED,
    trans_dur: float = 0.20,
    with_audio: bool = True,
    dur_act3_out: float | None = None,
) -> List[str]:
    """
    Erzeugt den FFmpeg-Befehl zum Zusammenführen von Akt 1+2 und Akt 3 (`goal_review` in 0.55x Slow-Mo)
    per 0.20s White-Flash (`xfade=transition=fadewhite`) und garantiert endlichem Audio-Crossfade (`acrossfade`).
    """
    spd = max(0.5, min(1.0, float(slowmo_speed)))
    pts_mul = round(1.0 / spd, 4)
    offset = round(max(0.1, float(dur_act12) - float(trans_dur)), 3)
    eff_dur_act12 = round(max(0.2, float(dur_act12)), 3)
    eff_dur_act3_out = round(
        max(trans_dur + 0.2, float(dur_act3_out) if dur_act3_out is not None else (2.2 / spd)),
        3,
    )

    cmd = [
        str(ffmpeg_exe), "-y",
        "-i", str(act12_mp4),
        "-i", str(act3_mp4),
    ]
    if with_audio:
        # Strikt endliche Audiokette: act3-Audio auf Zieldauer auffüllen & hart begrenzen
        # (kein unbegrenztes aloop -> verhindert Deadlock/Hang nach COMPOSITE OK).
        fc = (
            f"[0:v]fps=30,format=yuv420p[v0];"
            f"[1:v]setpts={pts_mul}*PTS,fps=30,format=yuv420p[v1];"
            f"[v0][v1]xfade=transition=fadewhite:duration={trans_dur:.3f}:offset={offset:.3f},format=yuv420p[v];"
            f"[0:a]atrim=0:{eff_dur_act12:.3f},asetpts=PTS-STARTPTS[a0];"
            f"[1:a]apad=whole_dur={eff_dur_act3_out:.3f},atrim=0:{eff_dur_act3_out:.3f},asetpts=PTS-STARTPTS[a1];"
            f"[a0][a1]acrossfade=d={trans_dur:.3f}[a]"
        )
        cmd.extend(["-filter_complex", fc, "-map", "[v]", "-map", "[a]"])
    else:
        fc = (
            f"[0:v]fps=30,format=yuv420p[v0];"
            f"[1:v]setpts={pts_mul}*PTS,fps=30,format=yuv420p[v1];"
            f"[v0][v1]xfade=transition=fadewhite:duration={trans_dur:.3f}:offset={offset:.3f},format=yuv420p[v]"
        )
        cmd.extend(["-filter_complex", fc, "-map", "[v]"])

    enc_args: List[str] = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "0"]
    try:
        from worker_composite_layers import detect_best_video_encoder
        _enc_name, _det_args = detect_best_video_encoder(str(ffmpeg_exe), {}, {})
        if _enc_name in ("h264_nvenc", "h264_qsv", "libx264") and _det_args:
            enc_args = list(_det_args)
    except Exception:
        pass

    cmd.extend([
        *enc_args, "-movflags", "+faststart",
        str(final_mp4),
    ])
    return cmd
