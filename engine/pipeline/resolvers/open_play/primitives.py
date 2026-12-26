"""
Paket J1 / J1.5: Atomare Open-Play-Bausteine (Primitives) für Angreifer & aktive Verteidiger.

Kapselt die gesamte Resolver- und Physik-Logik außerhalb von `open_play_steps.py`
(Anti-Gott-Datei-Architektur):
  1. Aktive Verteidiger (`team_role="defense"`) inkl. Club-/Kit-Auflösung
  2. Kopfball-Anchor-Lookahead (`predict_aerial_contact_target`): eingehende Pässe/Flanken/Klärungen
     landen direkt auf Kopfhöhe (`z ≈ 2.0-2.15 m`) bei `t_contact` — kein Boden-Drop & Hochschweben!
  3. `clearance_fail` — Fehlgeschlagener Klärungsversuch / zweiter Ball (Kopf oder Fuß, 0.70-1.05s)
  4. `aerial_duel` — Synchronisierter Luftzweikampf (`1.25 m` Versatz) + `self_follow` mit Header-Cut
  5. `self_layoff` — Kopfball-/Fuß-Mitnahme in den eigenen Lauf (0.80-1.15s, Speed-Cap `<= 6.8 m/s`)
  6. `lob_finish` — Kompakte Abschluss-Action (`pass_r/l`) + steiler Lupfer-Bogen über den Torwart

Funktioniert konsistent für `side_view` UND `front_view` und hält `state.mode_timeline`
lückenlos C0-stetig für die 9:16 Ball-First-Kamera (I2.5).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pipeline.core.common import Z_BALL
from pipeline.core.vector_math import resolve_actor_view_from_vectors
from pipeline.physics.player_physics import get_player_scale, load_player_config
from pipeline.playbook_helpers import (
    get_action_contact_screen_offset,
    get_action_duration,
)
from pipeline.playbook_models import PlayStep
from pipeline.resolvers.open_play.timing import load_action_contact_timing

MAX_FOLLOW_SPEED_MPS = 6.6  # Streng unter 6.8 m/s Limit (H2.6 / J1 Physik-Garantie)
HEADER_POST_CONTACT_CUT_SEC = 0.30  # Sauberer Header-Cut nach Landung direkt in fast_run (J1.5)
GRAVITY_MPS2 = 9.81  # Reale Erdbeschleunigung für gekoppelte Parabel-Physik (J2.5)
GRAVITY_MIN_EFF = 8.5
GRAVITY_MAX_EFF = 11.5
PRIMITIVE_ACTION_TYPES = {"clearance_fail", "aerial_duel", "self_layoff", "lob_finish", "gk_parry", "gk_parry_step"}


def _get_val(obj: Any, key: str, default: Any = None) -> Any:
    if hasattr(obj, key):
        val = getattr(obj, key)
        return val if val is not None else default
    if isinstance(obj, dict):
        val = obj.get(key)
        return val if val is not None else default
    return default


def _to_screen(pos_val: Any, pitch: Any, fallback: Tuple[float, float]) -> Tuple[float, float]:
    """Delegates to SSOT `resolve_pos_to_screen` (incl. front_view:away chirality reflection)."""
    fb = (float(fallback[0]), float(fallback[1]))
    if pitch is None:
        if isinstance(pos_val, dict) and "x" in pos_val and "y" in pos_val:
            return (float(pos_val["x"]), float(pos_val["y"]))
        if isinstance(pos_val, (list, tuple)) and len(pos_val) >= 2:
            return (float(pos_val[0]), float(pos_val[1]))
        return fb
    from pipeline.resolvers.open_play.state import resolve_pos_to_screen
    sx, sy = resolve_pos_to_screen(pos_val, pitch, default_pos=fb)
    return (float(sx), float(sy))


def _dist_meters(p1: Tuple[float, float], p2: Tuple[float, float], ctx: Any) -> float:
    try:
        lx1, ly1 = ctx.pitch.screen_to_logical(p1[0], p1[1])
        lx2, ly2 = ctx.pitch.screen_to_logical(p2[0], p2[1])
        return float(math.hypot(lx2 - lx1, ly2 - ly1))
    except Exception:
        return float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / 30.0)


def get_vertical_px_per_meter(ground_y: float, ctx: Any) -> float:
    """
    Paket J2.5 SSOT: Berechnet die exakte vertikale Skalierung (Pixel pro Höhenmeter)
    am Bodenpunkt `ground_y` direkt aus Torhöhe (`2.44 m`) und `get_player_scale`,
    konsistent für `front_view` und `side_view`.
    """
    goal_height_m = 2.44
    gt = getattr(getattr(ctx, "pitch", None), "goal_targets", {}) or {}
    lp_bot = gt.get("left_post_goalline") or gt.get("right_post_goalline")
    lp_top = gt.get("left_crossbar") or gt.get("right_crossbar")

    if isinstance(lp_bot, dict) and isinstance(lp_top, dict) and "y" in lp_bot and "y" in lp_top:
        ref_y = float(lp_bot["y"])
        goal_h_px = max(80.0, float(lp_bot["y"]) - float(lp_top["y"]))
    else:
        ref_y = 706.0 if (ctx is None or ctx.is_front) else 871.5
        goal_h_px = 158.5 if (ctx is None or ctx.is_front) else 162.0

    base_px_per_m = goal_h_px / goal_height_m
    if ctx is not None and getattr(ctx, "bg_ctx", None) is not None:
        sc_ref = max(0.05, float(get_player_scale(ref_y, ctx.bg_ctx)))
        sc_cur = max(0.05, float(get_player_scale(ground_y, ctx.bg_ctx)))
        return round(base_px_per_m * (sc_cur / sc_ref), 2)
    return round(base_px_per_m, 2)


def compute_ballistic_arc_params(
    dist_m: float,
    px_per_m: float,
    mode: str = "clearance_fail",
    explicit_flight_dur: Optional[float] = None,
    explicit_arc_px: Optional[float] = None,
    parry_height: str = "auto",
) -> Tuple[float, float, float]:
    """
    Paket J2.5 Ballistische Gravitations-Kopplung (SSOT):
    Koppelt Flugdauer `T` und Scheitel-Erhebung `arc_height_px` über die reale
    Erdbeschleunigung `g = 9.81 m/s²` (`Δh = 0.125 * g * T²` bzw. `T = sqrt(8 * Δh / g)`),
    sodass NIEMALS ein flacher, gestreckter „Helium-/Mondgravitations-Flug“ entsteht!

    Returns: `(flight_dur_sec, arc_height_px, g_eff_mps2)`
    """
    ppm = max(25.0, float(px_per_m))
    d_m = max(0.5, float(dist_m))
    ph = str(parry_height or "auto").lower()

    if explicit_flight_dur is not None and explicit_arc_px is None:
        t_dur = max(0.35, min(1.45, float(explicit_flight_dur)))
        dh_m = 0.125 * GRAVITY_MPS2 * (t_dur ** 2)
        arc_px = dh_m * ppm
    elif explicit_arc_px is not None and explicit_flight_dur is None:
        dh_m = max(0.22, float(explicit_arc_px) / ppm)
        t_dur = math.sqrt((8.0 * dh_m) / GRAVITY_MPS2)
        t_dur = max(0.42, min(1.35, t_dur))
        # Nach etwaigem Clamp wieder exakt an g=9.81 koppeln
        dh_m = 0.125 * GRAVITY_MPS2 * (t_dur ** 2)
        arc_px = dh_m * ppm
    elif explicit_flight_dur is not None and explicit_arc_px is not None:
        t_dur = max(0.35, min(1.45, float(explicit_flight_dur)))
        dh_m = max(0.15, float(explicit_arc_px) / ppm)
        g_raw = (8.0 * dh_m) / max(1e-4, t_dur ** 2)
        if g_raw < GRAVITY_MIN_EFF or g_raw > GRAVITY_MAX_EFF:
            g_clamped = max(GRAVITY_MIN_EFF, min(GRAVITY_MAX_EFF, g_raw))
            dh_m = 0.125 * g_clamped * (t_dur ** 2)
        arc_px = dh_m * ppm
    else:
        # Knackige, distanzabhängige Flugzeit ohne Schwebe-Streckung:
        if mode == "gk_parry":
            if d_m <= 4.5:
                t_base = max(0.45, min(0.72, 0.32 + d_m / 11.5))
            else:
                # Typischer TW-Abpraller: ~12-15 m/s -> 0.55 - 0.78 s für 5-9 m!
                t_base = max(0.54, min(0.78, 0.28 + d_m / 18.5))
            if ph == "high":
                t_dur = min(0.88, t_base + 0.10)
            elif ph == "low":
                t_dur = max(0.44, t_base - 0.08)
            else:
                t_dur = t_base
        else:
            # `clearance_fail` (Kopf/Fuß): 0.48-0.75 s (<=4.5 m), 0.65-0.88 s (4.5-8 m)
            if d_m <= 4.5:
                t_dur = max(0.48, min(0.75, 0.34 + d_m / 11.5))
            else:
                t_dur = max(0.65, min(0.88, 0.42 + d_m / 16.5))

        dh_m = 0.125 * GRAVITY_MPS2 * (t_dur ** 2)
        arc_px = dh_m * ppm

    t_dur = round(t_dur, 3)
    arc_px = round(arc_px, 2)
    g_eff = round((8.0 * (arc_px / ppm)) / max(1e-4, t_dur ** 2), 2)
    return t_dur, arc_px, g_eff


def _ball_z(ctx: Any) -> float:
    return Z_BALL if (ctx is None or ctx.is_front) else 3150.0


def _pick_foot_pass_action(start_pos: Tuple[float, float], target_pos: Tuple[float, float], ctx: Any) -> str:
    dx = target_pos[0] - start_pos[0]
    if ctx is not None and not ctx.is_front:
        return "pass_r" if dx >= 0.0 else "pass_l"
    return "pass_r" if start_pos[0] >= 1280.0 else "pass_l"


def _resolve_view_toward(
    origin: Tuple[float, float],
    target: Tuple[float, float],
    ctx: Any,
    fallback: str = "CAM_back",
) -> str:
    use_8 = True
    if ctx is not None and getattr(ctx, "playbook", None) is not None:
        pb = ctx.playbook
        if hasattr(pb, "use_eight_way"):
            use_8 = bool(pb.use_eight_way)
        elif isinstance(pb, dict) and "use_eight_way" in pb:
            use_8 = bool(pb["use_eight_way"])
    return resolve_actor_view_from_vectors(
        origin,
        target,
        camera_view=ctx.view_id_str if ctx else "front_view",
        fallback_view=fallback,
        use_eight_way=use_8,
    )


FACE_BALL_HYSTERESIS_DEG: float = 12.0
FACE_BALL_MIN_HOLD_SEC: float = 0.35

OCTANT_CENTER_ANGLES_DEG: Dict[str, float] = {
    "CAM_back": 0.0,
    "CAM_back_right": 45.0,
    "CAM_side_right": 90.0,
    "CAM_front_right": 135.0,
    "CAM_front": 180.0,
    "CAM_front_left": -135.0,
    "CAM_side_left": -90.0,
    "CAM_back_left": -45.0,
}


def resolve_face_the_ball_view(
    player_pos: Tuple[float, float],
    ball_pos: Optional[Tuple[float, float]],
    *,
    camera_view: str = "front_view",
    prev_view: Optional[str] = None,
    last_switch_t: Optional[float] = None,
    current_t: Optional[float] = None,
    facing_override: Optional[str] = None,
    active_move_vec: Optional[Tuple[float, float]] = None,
    hysteresis_deg: float = FACE_BALL_HYSTERESIS_DEG,
    min_hold_sec: float = FACE_BALL_MIN_HOLD_SEC,
    fallback_view: str = "CAM_front",
    use_eight_way: bool = True,
) -> str:
    """Global SSOT "Face-the-Ball" 8-way camera resolver with anti-flip hysteresis.

    Priority:
      1. Explicit `facing_override` (not auto/empty) wins immediately.
      2. Active movement vector (`||active_move_vec|| >= 8 px`) uses run direction.
      3. Otherwise faces `ball_pos - player_pos`, stabilized by:
         - Angular deadzone (`±hysteresis_deg` around the 45° sector boundaries),
         - Minimum hold duration (`min_hold_sec`) between consecutive idle view switches.
    """
    if facing_override and str(facing_override).strip().lower() not in ("auto", ""):
        return str(facing_override).strip()

    if active_move_vec is not None:
        mv_x, mv_y = float(active_move_vec[0]), float(active_move_vec[1])
        if math.hypot(mv_x, mv_y) >= 8.0:
            return resolve_actor_view_from_vectors(
                (0.0, 0.0),
                (mv_x, mv_y),
                camera_view=camera_view,
                fallback_view=prev_view or fallback_view,
                use_eight_way=use_eight_way,
            )

    if ball_pos is None:
        return prev_view or fallback_view

    dx = float(ball_pos[0]) - float(player_pos[0])
    dy = float(ball_pos[1]) - float(player_pos[1])
    if math.hypot(dx, dy) < 8.0:
        return prev_view or fallback_view

    cam_str = str(camera_view or "front_view").lower()
    is_front = any(k in cam_str for k in ("front", "home_goal_view", "away_goal_view", "goal_view", "goal_review"))
    vx = dx
    vy = dy * 1.35 if is_front else dy
    theta_abs = math.degrees(math.atan2(vy, vx))
    theta_rel = theta_abs - (-90.0)
    theta_norm = ((theta_rel + 180.0) % 360.0) - 180.0
    if theta_norm == -180.0:
        theta_norm = 180.0

    if prev_view and prev_view in OCTANT_CENTER_ANGLES_DEG:
        # 0. Horizontal X-deadzone in side_view: prevent rapid CAM_side_left <-> CAM_side_right
        #    flipping when the ball (e.g. held by GK) is nearly aligned on the player's X-axis.
        if not is_front and abs(dx) < 35.0:
            return prev_view

        # 1. Min-hold time guard between consecutive idle view switches
        if (
            last_switch_t is not None
            and current_t is not None
            and (float(current_t) - float(last_switch_t)) < float(min_hold_sec) - 1e-6
        ):
            return prev_view

        # 2. Angular deadzone around sector boundary (±22.5° half-sector + hysteresis_deg)
        half_sector = 22.5 if use_eight_way else 45.0
        center_deg = OCTANT_CENTER_ANGLES_DEG[prev_view]
        delta_deg = abs(((theta_norm - center_deg + 180.0) % 360.0) - 180.0)
        if delta_deg <= (half_sector + float(hysteresis_deg)):
            return prev_view

    return resolve_actor_view_from_vectors(
        player_pos,
        ball_pos,
        camera_view=camera_view,
        fallback_view=prev_view or fallback_view,
        use_eight_way=use_eight_way,
    )


def _sample_ball_pos_at_time(
    ball_keyframes: List[Dict[str, Any]],
    t_query: float,
) -> Optional[Tuple[float, float]]:
    if not ball_keyframes:
        return None
    if t_query <= float(ball_keyframes[0].get("t", 0.0)):
        return (float(ball_keyframes[0]["x"]), float(ball_keyframes[0]["y"]))
    if t_query >= float(ball_keyframes[-1].get("t", 0.0)):
        return (float(ball_keyframes[-1]["x"]), float(ball_keyframes[-1]["y"]))
    for a, b in zip(ball_keyframes, ball_keyframes[1:]):
        t0 = float(a.get("t", 0.0))
        t1 = float(b.get("t", 0.0))
        if t0 <= t_query <= t1:
            u = (t_query - t0) / max(1e-6, t1 - t0)
            return (
                float(a["x"]) + u * (float(b["x"]) - float(a["x"])),
                float(a["y"]) + u * (float(b["y"]) - float(a["y"])),
            )
    return (float(ball_keyframes[0]["x"]), float(ball_keyframes[0]["y"]))


def apply_face_the_ball_to_idle_actions(
    entities: List[Dict[str, Any]],
    ball_keyframes: List[Dict[str, Any]],
    *,
    camera_view: str = "front_view",
    hysteresis_deg: float = FACE_BALL_HYSTERESIS_DEG,
    min_hold_sec: float = FACE_BALL_MIN_HOLD_SEC,
    use_eight_way: bool = True,
) -> None:
    """Applies the global Face-the-Ball SSOT with hysteresis to all stationary waiting `idle`
    actions of non-GK outfield entities, while respecting explicit overrides and active actions."""
    if not entities or not ball_keyframes:
        return

    for ent in entities:
        if not isinstance(ent, dict) or ent.get("entity_type") != "player":
            continue
        eid = str(ent.get("entity_id") or "").lower()
        if "gk" in eid or str(ent.get("role") or "").lower() == "gk":
            continue
        actions = ent.get("actions")
        if not isinstance(actions, list) or not actions:
            continue

        sp = ent.get("spawn_offset") or {}
        cur_x = float(sp.get("x", 0.0))
        cur_y = float(sp.get("y", 0.0))
        t_cursor = float(ent.get("t_offset", 0.0))
        prev_view: Optional[str] = None
        last_switch_t: Optional[float] = None

        for idx, act in enumerate(actions):
            if not isinstance(act, dict):
                continue
            aid = str(act.get("action_id") or "")
            dur = float(act.get("duration_sec", 0.0))
            rts = act.get("routes") or []
            dx_r = float(rts[-1].get("x", 0.0)) if rts else 0.0
            dy_r = float(rts[-1].get("y", 0.0)) if rts else 0.0

            explicit_override = act.get("facing_override") or act.get("view_override")
            has_explicit = bool(explicit_override and str(explicit_override).strip().lower() not in ("auto", ""))
            is_short_bridge_idle = (
                bool(act.get("is_view_bridge"))
                or (dur <= 0.25 and idx > 0 and idx + 1 < len(actions))
            )
            is_stationary_idle = (
                aid == "idle"
                and math.hypot(dx_r, dy_r) < 8.0
                and not act.get("freeze")
                and not has_explicit
                and not is_short_bridge_idle
            )

            if is_stationary_idle:
                t_sample = t_cursor + min(0.25, max(0.0, dur * 0.5))
                b_pt = _sample_ball_pos_at_time(ball_keyframes, t_sample)
                if b_pt is not None:
                    new_view = resolve_face_the_ball_view(
                        (cur_x, cur_y),
                        b_pt,
                        camera_view=camera_view,
                        prev_view=prev_view,
                        last_switch_t=last_switch_t,
                        current_t=t_cursor,
                        hysteresis_deg=hysteresis_deg,
                        min_hold_sec=min_hold_sec,
                        fallback_view=str(act.get("view") or ent.get("view") or "CAM_front"),
                        use_eight_way=use_eight_way,
                    )
                    # Prevent >= 90 deg view snap on short reaction/lead-in idle immediately before locomotion
                    if dur <= 0.45 and idx + 1 < len(actions) and isinstance(actions[idx + 1], dict):
                        next_act = actions[idx + 1]
                        next_v = str(next_act.get("view") or "").strip()
                        next_aid = str(next_act.get("action_id") or "").strip().lower()
                        if next_v and next_aid in ("jog", "fast_run", "run", "bind_idle_to_run", "jockey_defend"):
                            from pipeline.playbook_helpers import get_octant_distance
                            if get_octant_distance(new_view, next_v) >= 2:
                                if prev_view is None or get_octant_distance(prev_view, next_v) <= 1:
                                    new_view = next_v
                    if prev_view is None or new_view != prev_view:
                        last_switch_t = t_cursor
                    prev_view = new_view
                    act["view"] = new_view
                    if idx == 0:
                        ent["view"] = new_view
            else:
                cur_act_view = act.get("view")
                if cur_act_view:
                    if prev_view is None or cur_act_view != prev_view:
                        last_switch_t = t_cursor
                    prev_view = str(cur_act_view)

            cur_x += dx_r
            cur_y += dy_r
            t_cursor += dur


def resolve_volley_action_id(
    step: Any,
    start_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
) -> str:
    """
    SSOT für die Wahl zwischen `volley_l` und `volley_r` — identisch genutzt von
    `predict_aerial_contact_target` (Lookahead) und `open_play_steps.py` (Ausführung),
    damit ankommender Ball und ausgeführter Schussfuß niemals spiegelverkehrt liegen.
    """
    act_ov = str(getattr(step, "action_override", None) or "").strip().lower()
    if act_ov in ("volley_l", "volley_r"):
        return act_ov

    st_type = str(getattr(step, "step_type", "") or "").strip().lower()
    if st_type == "clearance":
        p_foot = str(getattr(step, "pass_foot", "auto") or "auto").strip().lower()
        dx_c = float(target_pos[0]) - float(start_pos[0])
        use_left = (p_foot in ("left", "l")) or (p_foot not in ("right", "r", "left", "l") and dx_c < 0.0)
        return "volley_l" if use_left else "volley_r"

    f_foot = str(
        getattr(step, "finish_foot", None)
        or getattr(step, "pass_foot", None)
        or "right"
    ).strip().lower()
    return "volley_l" if f_foot in ("left", "l") else "volley_r"


def compute_aerial_contact_offset(
    action_id: str,
    view: str,
    p_scale: float,
    ctx: Any,
) -> Tuple[float, float, float]:
    """
    SSOT für erhöhte Luft-Kontaktpunkte (Header, Volley, Scissor Kick).
    Liest den kalibrierten `contact_anchor` aus `config/actions/...` und sichert eine
    aktionsspezifische Mindest-Kontakthöhe ab, sodass ankommende Bälle niemals auf
    `sole_center` (`z = 0`) abfallen.

    Rückgabe: `(anc_x, eff_anc_y, landing_z)` in Bildschirm-Pixeln.
    """
    act_l = str(action_id or "").strip().lower()
    anc_x, anc_y = get_action_contact_screen_offset(
        action_id, view, p_scale, ctx.project_root / "config" / "actions"
    )
    sc_eff = max(0.45, float(p_scale))
    is_front = bool(getattr(ctx, "is_front", True))

    if "header" in act_l:
        min_z = (95.0 if is_front else 42.0) * sc_eff
    elif "volley" in act_l:
        min_z = (48.0 if is_front else 22.0) * sc_eff
    elif "scissor" in act_l:
        min_z = (75.0 if is_front else 34.0) * sc_eff
    else:
        min_z = 0.0

    raw_z = max(0.0, -float(anc_y))
    landing_z = max(min_z, raw_z) if (min_z > 0.0 or raw_z > 0.0) else 0.0
    eff_anc_y = -landing_z if landing_z > 0.0 else float(anc_y)
    return round(float(anc_x), 2), round(float(eff_anc_y), 2), round(float(landing_z), 2)


def predict_aerial_contact_target(
    next_step: Optional[PlayStep],
    default_ground_pos: Tuple[float, float],
    ctx: Any,
    fallback_actor: str = "striker",
) -> Optional[Dict[str, Any]]:
    """
    Paket J1.5 Anchor-Lookahead (SSOT):
    Prüft, ob `next_step` einen Luft-Kontakt erwartet (`aerial_duel`,
    `clearance(header|volley)`, `clearance_fail(head)`, `self_layoff(head)`,
    `finish(header|volley|scissor_kick)`), und liefert exakte Kontaktkoordinaten
    `(contact_x, contact_y)`, `landing_z > 0` und `contact_sec`, sodass eingehende
    Pässe/Flanken/Ablagen/Klärungen NIEMALS auf `sole_center` (`z = 0`) droppen!
    """
    if next_step is None or ctx is None:
        return None
    st_type = str(getattr(next_step, "step_type", "") or "").lower()
    bp = str(getattr(next_step, "body_part", None) or "head").lower()
    f_type = str(getattr(next_step, "finish_type", None) or "").lower()
    c_style = str(getattr(next_step, "clearance_style", None) or "header").lower()
    act_ov = str(getattr(next_step, "action_override", None) or "").lower()

    is_header_next = (
        st_type == "aerial_duel"
        or (st_type == "clearance" and (c_style == "header" or act_ov == "header"))
        or (st_type == "clearance_fail" and bp == "head")
        or (st_type == "self_layoff" and bp == "head")
        or (st_type == "finish" and f_type in ("header", "flying_header"))
    )
    is_volley_next = (
        (st_type == "finish" and (f_type == "volley" or act_ov in ("volley_l", "volley_r")))
        or (st_type == "clearance" and (c_style == "volley" or act_ov in ("volley_l", "volley_r")))
    )
    is_scissor_next = (
        st_type == "finish"
        and (
            f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick")
            or act_ov in ("scissor_kick_l", "scissor_kick_r")
        )
    )
    if not (is_header_next or is_volley_next or is_scissor_next):
        return None

    ground_pos = _to_screen(getattr(next_step, "start_pos", None), ctx.pitch, default_ground_pos)
    target_pos = _to_screen(getattr(next_step, "target_pos", None), ctx.pitch, ground_pos)
    actor_name = str(getattr(next_step, "actor", "") or fallback_actor)

    if is_header_next:
        target_action = "header"
    elif is_volley_next:
        target_action = resolve_volley_action_id(next_step, ground_pos, target_pos)
    else:
        if act_ov in ("scissor_kick_l", "scissor_kick_r"):
            target_action = act_ov
        else:
            foot = str(getattr(next_step, "finish_foot", None) or "right").lower()
            target_action = "scissor_kick_l" if foot in ("left", "l") else "scissor_kick_r"

    v_ov = getattr(next_step, "view_override", None)
    if v_ov and v_ov not in ("auto", None, ""):
        view = str(v_ov)
    elif is_scissor_next:
        view = "CAM_front" if ctx.is_front else ("CAM_side_left" if ctx.is_away_goal else "CAM_side_right")
    elif math.hypot(target_pos[0] - ground_pos[0], target_pos[1] - ground_pos[1]) > 5.0:
        view = _resolve_view_toward(ground_pos, target_pos, ctx, fallback="CAM_back" if ctx.is_front else "CAM_side_left")
    else:
        view = "CAM_back" if ctx.is_front else ("CAM_side_right" if ctx.is_away_goal else "CAM_side_left")

    contact_sec, _ = load_action_contact_timing(ctx.project_root, actor_name, target_action, view)
    p_sc = get_player_scale(ground_pos[1], ctx.bg_ctx)
    anc_x, eff_anc_y, landing_z = compute_aerial_contact_offset(target_action, view, p_sc, ctx)

    return {
        "ground_pos": ground_pos,
        "anc_x": round(float(anc_x), 2),
        "anc_y": round(float(eff_anc_y), 2),
        "contact_xy": (round(ground_pos[0] + float(anc_x), 2), round(ground_pos[1] + float(eff_anc_y), 2)),
        "landing_z": round(float(landing_z), 2),
        "contact_sec": round(float(contact_sec), 3),
        "view": view,
        "action_id": target_action,
    }


def _trim_actor_tail_for_midair_contact(
    state: Any,
    actor: str,
    target_t_contact: float,
    contact_sec: float,
) -> float:
    """
    Zieht den Absprung eines Spielers rückwärts auf `target_t_contact - contact_sec`,
    sodass der Ball exakt am Scheitelpunkt des Sprungs auf den Kopf trifft (0ms Lücke).
    """
    cur_end = float(state.entity_end_times.get(actor, 0.0))
    desired_start = round(max(0.0, target_t_contact - contact_sec), 3)
    if cur_end <= desired_start + 0.01:
        return desired_start

    acts = state.entity_actions.get(actor) or []
    if acts and acts[-1].get("action_id") in ("idle", "fast_run", "jog"):
        last = acts[-1]
        last_dur = float(last.get("duration_sec", 0.0))
        overlap = cur_end - desired_start
        max_trim = max(0.0, last_dur - 0.12)
        trim = min(overlap, max_trim)
        if trim > 0.01:
            new_dur = round(last_dur - trim, 3)
            last["duration_sec"] = new_dur
            routes = last.get("routes") or []
            if len(routes) >= 2:
                routes[-1]["t"] = new_dur
            state.entity_end_times[actor] = round(cur_end - trim, 3)
            return state.entity_end_times[actor]

    return round(cur_end, 3)


def _consume_incoming_aerial_contact(
    state: Any,
    t_arrival: float,
    fallback_xy: Tuple[float, float],
) -> Optional[Dict[str, Any]]:
    """Liest & konsumiert einen per Lookahead vorbereiteten Luftkontakt bei `t_arrival`."""
    inc = getattr(state, "incoming_aerial_contact", None)
    if inc and abs(float(inc.get("t_contact", -99.0)) - t_arrival) <= 0.03:
        state.incoming_aerial_contact = None
        return inc
    state.incoming_aerial_contact = None
    return None


def _bridge_ball_to_contact(
    state: Any,
    ctx: Any,
    t_from: float,
    t_to: float,
    start_xy: Tuple[float, float],
    contact_xy: Tuple[float, float],
    ground_y_end: float,
) -> None:
    """Schließt eine etwaige Vorlauf-Lücke (t_from -> t_to) lückenlos in `state.mode_timeline`."""
    if t_to <= t_from + 0.005:
        return
    n_steps = max(4, int(round((t_to - t_from) * 30.0)))
    pos_keys, scale_keys, rot_keys = [], [], []
    sx, sy = float(start_xy[0]), float(start_xy[1])
    ex, ey = float(contact_xy[0]), float(contact_xy[1])
    for i in range(n_steps + 1):
        u = i / float(n_steps)
        tk = round(t_from + (t_to - t_from) * u, 4)
        xk = round(sx + (ex - sx) * u, 2)
        yk = round(sy + (ey - sy) * u, 2)
        gy = round(sy + (ground_y_end - sy) * u, 2)
        pos_keys.append({"t": tk, "x": xk, "y": yk, "ground_y": gy})
        scale_keys.append({"t": tk, "s": 1.0})
        rot_keys.append({"t": tk, "r": round(u * 140.0, 1)})
    state.add_ball_segment(
        t_from,
        t_to,
        pos_keys,
        scale_keys,
        rot_keys,
        z_index=_ball_z(ctx),
        prop_mode_id="ball_flight",
    )


def _emit_parabolic_ball_arc(
    state: Any,
    ctx: Any,
    t_start: float,
    flight_dur: float,
    start_xy: Tuple[float, float],
    start_ground_y: float,
    target_xy: Tuple[float, float],
    arc_height_px: float,
    with_bounce: bool = True,
    end_landing_z: float = 0.0,
    target_ground_y: Optional[float] = None,
) -> float:
    """
    Erzeugt eine realistische Parabel-Flugkurve (optional mit kurzem Aufsetzer am Ende ODER
    direkt zu einem Kopfball-Zielanker `end_landing_z > 0` ohne Boden-Drop!).
    Hängt sie lückenlos an `state.mode_timeline` an und gibt `t_end` zurück.
    """
    dur = max(0.32, float(flight_dur))
    t_end = round(t_start + dur, 3)
    sx, sy = float(start_xy[0]), float(start_xy[1])
    tx, ty = float(target_xy[0]), float(target_xy[1])
    end_gy = float(target_ground_y) if target_ground_y is not None else ty
    dx = tx - sx
    rot_dir = -1.0 if dx < -5.0 else 1.0

    # Wenn Ziel selbst in der Luft liegt (end_landing_z > 5px): direkter Kopf-zu-Kopf-Bogen ohne Boden-Drop!
    is_aerial_target = (float(end_landing_z) > 5.0)
    do_bounce = bool(with_bounce and not is_aerial_target and arc_height_px >= 32.0 and dur >= 0.55)
    bounce_split = 0.78 if do_bounce else 1.0
    # Bei Aufsetzer: 1. Flugphase dauert `dur * bounce_split`, Bogenhöhe skaliert quadratisch mit t^2 (echte Gravitation!)
    eff_leg1_arc = arc_height_px * (bounce_split ** 2) if do_bounce else arc_height_px
    bounce_h = min(30.0, eff_leg1_arc * 0.22) if do_bounce else 0.0

    n_steps = max(12, int(round(dur * 30.0)))
    pos_keys, scale_keys, rot_keys = [], [], []
    for i in range(n_steps + 1):
        u = i / float(n_steps)
        tk = round(t_start + dur * u, 4)
        gx = sx + (tx - sx) * u
        gy = start_ground_y + (end_gy - start_ground_y) * u

        if is_aerial_target:
            # Direkte quadratische Parabel: z(u) = (1-u)*z0 + u*z1 + 4*Δh*u*(1-u)
            base_y = sy + (ty - sy) * u
            lift = 4.0 * arc_height_px * u * (1.0 - u)
            yk = base_y - lift
        elif u <= bounce_split:
            v = u / bounce_split
            base_y = sy + (end_gy - sy) * v
            lift = 4.0 * eff_leg1_arc * v * (1.0 - v)
            yk = base_y - lift
        else:
            w = (u - bounce_split) / max(1e-6, 1.0 - bounce_split)
            lift = 4.0 * bounce_h * w * (1.0 - w)
            yk = gy - lift

        pos_keys.append({
            "t": tk,
            "x": round(gx, 2),
            "y": round(yk, 2),
            "ground_y": round(gy, 2),
        })
        scale_keys.append({"t": tk, "s": 1.0})
        rot_keys.append({"t": tk, "r": round(rot_dir * u * 540.0, 1)})

    state.add_ball_segment(
        t_start,
        t_end,
        pos_keys,
        scale_keys,
        rot_keys,
        z_index=_ball_z(ctx),
        prop_mode_id="ball_flight",
    )
    return t_end


# ==============================================================================
# 1. Active-Defender Team-Role & Kit Resolution
# ==============================================================================

def collect_actor_team_roles(playbook: Any, steps: List[PlayStep]) -> Dict[str, str]:
    """Sammelt für jeden aktiven Akteur im Open-Play-Playbook seine Team-Rolle (`"attack"` | `"defense"`)."""
    roles: Dict[str, str] = {}

    tracks = getattr(playbook, "player_tracks", None) or {}
    if isinstance(tracks, dict):
        for tr in tracks.values():
            pid = str(_get_val(tr, "player_id", "")).strip()
            t_role = str(_get_val(tr, "team_role", "attack")).lower().strip()
            if pid:
                roles[pid] = "defense" if t_role == "defense" else "attack"

    cast = getattr(playbook, "cast", None)
    def_cast_id = str(getattr(cast, "defender", "") or "").strip() if cast else ""
    def_cast_list = list(getattr(cast, "defenders", []) or []) if cast else []
    for d_id in ([def_cast_id] if def_cast_id else []) + [str(x) for x in def_cast_list if x]:
        if d_id and d_id not in roles:
            roles[d_id] = "defense"

    for st in steps or []:
        actor_id = str(getattr(st, "actor", "") or "").strip()
        st_role = getattr(st, "team_role", None)
        if actor_id and st_role in ("attack", "defense"):
            roles[actor_id] = st_role

        chal_id = str(getattr(st, "challenger_id", "") or "").strip()
        if chal_id:
            actor_role = roles.get(actor_id, "attack")
            roles[chal_id] = "defense" if actor_role == "attack" else "attack"

    return roles


def resolve_primitive_actor_club_and_kit(
    actor_id: str,
    team_roles: Dict[str, str],
    playbook: Any,
    project_root: Path,
    default_kit_resolver: Callable[[Path, str, str, Dict[str, Any], Any], str],
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Löst `(eff_club, eff_kit, p_cfg)` unter Berücksichtigung von `team_role="defense"` auf,
    sodass aktive Verteidiger zuverlässig im Trikot der verteidigenden Mannschaft erscheinen.
    """
    p_cfg = load_player_config(actor_id, project_root)
    role = team_roles.get(actor_id)
    atk_team = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "werder_bremen")
    def_team = getattr(playbook, "defending_team", "") or getattr(playbook, "away_team", "vfb_stuttgart")

    if role == "defense":
        from config.path_resolver import resolve_actions_output_dir

        eff_club = def_team or p_cfg.get("club_id") or "vfb_stuttgart"
        act_root = resolve_actions_output_dir(
            project_root,
            face_mode=getattr(playbook, "face_mode", None),
        )
        has_in_def = (act_root / eff_club).is_dir() and any(
            (act_root / eff_club / k / actor_id).is_dir()
            for k in (getattr(playbook, "away_kit", "away"), getattr(playbook, "home_kit", "home"), "away", "home")
        )
        if not has_in_def and p_cfg.get("club_id"):
            eff_club = p_cfg["club_id"]
    elif role == "attack":
        eff_club = p_cfg.get("club_id") or atk_team
    else:
        eff_club = p_cfg.get("club_id") or atk_team

    eff_kit = default_kit_resolver(project_root, eff_club, actor_id, p_cfg, playbook)
    return eff_club, eff_kit, p_cfg


# ==============================================================================
# 2. Track -> PlayStep Konvertierung für die 4 neuen Primitives
# ==============================================================================

def convert_primitive_track_action(
    a_type: str,
    act: Any,
    cur_k: str,
    p_actor: str,
    cur_pos: Dict[str, Tuple[float, float]],
    tracks: Dict[str, Any],
    track_keys: List[str],
    actor_id_map: Dict[str, str],
    actor_lookup: Dict[str, str],
    pitch: Any,
    actions_map: Optional[Dict[str, List[Any]]] = None,
    cursors: Optional[Dict[str, int]] = None,
    prep_steps_out: Optional[List[PlayStep]] = None,
) -> Tuple[PlayStep, Optional[str], Tuple[float, float]]:
    """
    Wandelt eine J1/J2-Primitive-Action aus `PlayerTrack.actions` in einen `PlayStep` um.
    Paket J2.6: Unterstützt vollständige `receiver_run`-Synchronisierung für `clearance_fail`,
    `aerial_duel` (ohne `self_follow`) und `gk_parry`, sodass ein off-ball `run` des Empfängers
    als synchronisierter Anlauf konsumiert wird (niemals stillschweigend als `carry`!).
    """
    t_role = str(_get_val(tracks.get(cur_k), "team_role", "attack")).lower().strip()
    team_role_val = "defense" if t_role == "defense" else "attack"

    raw_target_actor = _get_val(act, "target_actor")
    next_k: Optional[str] = None
    if raw_target_actor:
        next_k = actor_lookup.get(str(raw_target_actor).lower()) or actor_lookup.get(raw_target_actor)

    def _consume_receiver_run_if_synced(
        rec_k: Optional[str],
        default_tgt: Tuple[float, float],
    ) -> Tuple[Tuple[float, float], Optional[Tuple[float, float]], str, str]:
        """
        Prüft für eine Ball-Übergabe auf `rec_k`, ob `target_sync` auf `receiver_run` steht
        und `rec_k` als nächste Aktion einen ballfreien `run` hat. Falls ja:
          - konsumiert etwaige führende `turn`/`idle`-Vorbereitung + den `run`-Step
          - setzt den Ball-Zielpunkt auf das Laufziel (`run.target_pos`)
          - liefert `(final_t_pos, receiver_start_pos, receiver_action, receiver_view)` zurück.
        """
        raw_t_pos = _get_val(act, "target_pos")
        target_sync = str(_get_val(act, "target_sync", "receiver_run") or "receiver_run").lower().strip()
        rec_start_pos: Optional[Tuple[float, float]] = None
        rec_action = str(_get_val(act, "receiver_action", "fast_run") or "fast_run")
        rec_view = str(_get_val(act, "receiver_view", "auto") or "auto")

        if (
            not rec_k
            or rec_k == cur_k
            or actions_map is None
            or cursors is None
            or rec_k not in actions_map
        ):
            return _to_screen(raw_t_pos, pitch, default_tgt), None, rec_action, rec_view

        rec_acts = actions_map.get(rec_k) or []
        rec_idx = int(cursors.get(rec_k, 0))
        rec_actor = actor_id_map.get(rec_k, str(rec_k))
        last_turn_view: Optional[str] = None

        # 1. Führende In-Place-Vorbereitung (`turn`/`idle`) des Empfängers vor dem Anlauf
        if target_sync in ("receiver_run", "auto"):
            while rec_idx < len(rec_acts):
                nxt_act = rec_acts[rec_idx]
                nt = _get_val(nxt_act, "action_type")
                if nt == "turn":
                    tv = _get_val(nxt_act, "view_override", "auto")
                    if tv and tv != "auto":
                        last_turn_view = str(tv)
                    if prep_steps_out is not None:
                        prep_steps_out.append(PlayStep(
                            step_type="turn",
                            camera_focus=_get_val(nxt_act, "camera_focus", "auto"),
                            camera_zoom=_get_val(nxt_act, "camera_zoom"),
                            actor=rec_actor,
                            action_override=_get_val(nxt_act, "action_override", "turn_to_run_r"),
                            view_override=tv,
                            duration=_get_val(nxt_act, "duration", 0.7),
                            start_pos=cur_pos[rec_k],
                        ))
                    cursors[rec_k] += 1
                    rec_idx += 1
                elif nt == "idle":
                    if prep_steps_out is not None:
                        prep_steps_out.append(PlayStep(
                            step_type="idle",
                            camera_focus=_get_val(nxt_act, "camera_focus", "auto"),
                            camera_zoom=_get_val(nxt_act, "camera_zoom"),
                            actor=rec_actor,
                            duration=_get_val(nxt_act, "duration", 1.0),
                            start_pos=cur_pos[rec_k],
                        ))
                    cursors[rec_k] += 1
                    rec_idx += 1
                else:
                    break

        # 2. Ballfreier Empfänger-Lauf (`action_type == "run"`) synchron zur Ballflugphase
        if target_sync in ("receiver_run", "auto") and rec_idx < len(rec_acts):
            nxt_act = rec_acts[rec_idx]
            if _get_val(nxt_act, "action_type") == "run":
                rec_start_pos = cur_pos.get(rec_k, default_tgt)
                rec_action = str(_get_val(nxt_act, "action_override", "fast_run") or "fast_run")
                rv = _get_val(nxt_act, "view_override", "auto")
                if rv and rv != "auto":
                    rec_view = str(rv)
                elif last_turn_view:
                    rec_view = last_turn_view
                run_tgt = _get_val(nxt_act, "target_pos")
                run_end = _to_screen(run_tgt, pitch, rec_start_pos)
                cursors[rec_k] += 1
                return run_end, rec_start_pos, rec_action, rec_view

        if target_sync == "receiver_stand" and rec_k in cur_pos:
            return cur_pos[rec_k], None, rec_action, rec_view

        return _to_screen(raw_t_pos, pitch, default_tgt), None, rec_action, rec_view

    if a_type == "clearance_fail":
        default_tgt = (cur_pos[cur_k][0] + 120.0, cur_pos[cur_k][1] - 40.0)
        if next_k and next_k in cur_pos:
            default_tgt = cur_pos[next_k]
        t_pos, rec_start_pos, rec_action, rec_view = _consume_receiver_run_if_synced(next_k, default_tgt)
        step = PlayStep(
            step_type="clearance_fail",
            actor=p_actor,
            team_role=team_role_val,
            secondary_actor=actor_id_map.get(next_k) if next_k else None,
            body_part=_get_val(act, "body_part", "head"),
            arc_height=_get_val(act, "arc_height", None),
            view_override=_get_val(act, "view_override", "auto"),
            receiver_start_pos=rec_start_pos,
            receiver_action=rec_action,
            receiver_view=rec_view,
            start_pos=cur_pos[cur_k],
            target_pos=t_pos,
        )
        return step, next_k, t_pos

    if a_type == "aerial_duel":
        raw_chal = _get_val(act, "challenger_id") or _get_val(act, "secondary_actor")
        chal_k = (actor_lookup.get(str(raw_chal).lower()) or actor_lookup.get(raw_chal)) if raw_chal else None
        chal_actor = actor_id_map.get(chal_k, raw_chal) if raw_chal else None
        default_tgt = (cur_pos[cur_k][0] - 110.0, cur_pos[cur_k][1])
        self_follow = bool(_get_val(act, "self_follow", False))
        if self_follow:
            t_pos = _to_screen(_get_val(act, "target_pos"), pitch, default_tgt)
            rec_start_pos, rec_action, rec_view = None, "fast_run", "auto"
        else:
            if next_k and next_k in cur_pos:
                default_tgt = cur_pos[next_k]
            t_pos, rec_start_pos, rec_action, rec_view = _consume_receiver_run_if_synced(next_k, default_tgt)
        winner = str(_get_val(act, "winner", "actor"))
        step = PlayStep(
            step_type="aerial_duel",
            actor=p_actor,
            team_role=team_role_val,
            challenger_id=chal_actor,
            secondary_actor=actor_id_map.get(next_k) if next_k else chal_actor,
            winner="challenger" if winner == "challenger" else "actor",
            self_follow=self_follow,
            arc_height=_get_val(act, "arc_height", None),
            view_override=_get_val(act, "view_override", "auto"),
            receiver_start_pos=rec_start_pos,
            receiver_action=rec_action,
            receiver_view=rec_view,
            start_pos=cur_pos[cur_k],
            target_pos=t_pos,
        )
        if self_follow:
            cur_pos[cur_k] = t_pos
            return step, cur_k, t_pos
        return step, next_k, t_pos

    if a_type == "self_layoff":
        default_tgt = (cur_pos[cur_k][0] - 90.0, cur_pos[cur_k][1])
        t_pos = _to_screen(_get_val(act, "target_pos"), pitch, default_tgt)
        step = PlayStep(
            step_type="self_layoff",
            actor=p_actor,
            team_role=team_role_val,
            body_part=_get_val(act, "body_part", "head"),
            arc_height=_get_val(act, "arc_height", None),
            view_override=_get_val(act, "view_override", "auto"),
            start_pos=cur_pos[cur_k],
            target_pos=t_pos,
        )
        cur_pos[cur_k] = t_pos
        return step, cur_k, t_pos

    if a_type in ("gk_parry", "gk_parry_step"):
        default_tgt = cur_pos[next_k] if (next_k and next_k in cur_pos) else (1200.0, 810.0)
        t_pos, rec_start_pos, rec_action, rec_view = _consume_receiver_run_if_synced(next_k, default_tgt)
        step = PlayStep(
            step_type="gk_parry",
            actor=_get_val(act, "actor", "gk") or "gk",
            team_role="defense",
            secondary_actor=actor_id_map.get(next_k) if next_k else None,
            parry_height=_get_val(act, "parry_height", "auto"),
            dive_side=_get_val(act, "dive_side", "auto"),
            arc_height=_get_val(act, "arc_height", None),
            recovery_mode=_get_val(act, "recovery_mode", "stay_down"),
            receiver_start_pos=rec_start_pos,
            receiver_action=rec_action,
            receiver_view=rec_view,
            target_pos=t_pos,
        )
        return step, next_k, t_pos

    step = PlayStep(
        step_type="lob_finish",
        actor=p_actor,
        team_role=team_role_val,
        secondary_actor=_get_val(act, "secondary_actor", "gk"),
        finish_type="lob",
        finish_trajectory="lob",
        finish_foot=_get_val(act, "finish_foot", "auto"),
        action_override=_get_val(act, "action_override", None),
        finish_target=_get_val(act, "finish_target", "goal_right_down"),
        outcome=_get_val(act, "outcome", "goal"),
        gk_behavior=_get_val(act, "gk_behavior", "rush_out"),
        view_override=_get_val(act, "view_override", "auto"),
        start_pos=cur_pos[cur_k],
    )
    return step, None, cur_pos[cur_k]


def _schedule_synchronized_receiver_run(
    step: PlayStep,
    state: Any,
    ctx: Any,
    resolve_actor_fn: Callable[[Optional[str], Any, str], str],
    sender_actor: str,
    t_ball_start: float,
    t_ball_arrive: float,
    target_pos: Tuple[float, float],
    next_aerial: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Paket J2.6: Synchronisiert einen ballfreien Empfänger-Anlauf (`receiver_start_pos` -> `target_pos`)
    exakt auf die Ballankunft (`t_ball_arrive`) bei `clearance_fail`, `aerial_duel` oder `gk_parry`.
    """
    rec_start_raw = getattr(step, "receiver_start_pos", None)
    sec_raw = getattr(step, "secondary_actor", None)
    if rec_start_raw is None or not sec_raw:
        return

    rec_actor = resolve_actor_fn(sec_raw, ctx.playbook, "striker")
    if not rec_actor or rec_actor == sender_actor:
        return

    rec_start = _to_screen(rec_start_raw, ctx.pitch, target_pos)
    if math.hypot(target_pos[0] - rec_start[0], target_pos[1] - rec_start[1]) <= 6.0:
        return

    rec_cur_end = float(state.entity_end_times.get(rec_actor, 0.0))
    t_rec_arrive = float(t_ball_arrive)
    if next_aerial is not None and next_aerial.get("contact_sec"):
        t_rec_arrive = max(rec_cur_end + 0.25, t_ball_arrive - float(next_aerial["contact_sec"]))

    avail = max(0.0, t_rec_arrive - rec_cur_end)
    if avail < 0.20:
        return

    dist_m = _dist_meters(rec_start, target_pos, ctx)
    desired_dur = max(0.45, dist_m / 5.8)
    run_dur = round(min(avail, max(0.32, desired_dur)), 3)
    t_run_start = round(max(rec_cur_end, t_rec_arrive - run_dur), 3)

    rec_act = str(getattr(step, "receiver_action", None) or "fast_run")
    raw_rv = getattr(step, "receiver_view", None)
    if raw_rv and raw_rv not in ("auto", None, ""):
        rec_view = str(raw_rv)
    else:
        rec_view = _resolve_view_toward(rec_start, target_pos, ctx, fallback="CAM_back" if ctx.is_front else "CAM_side_left")

    state.schedule_actor_action(
        actor=rec_actor,
        action_id=rec_act,
        t_start=t_run_start,
        dur=run_dur,
        start_pos=rec_start,
        target_pos=target_pos,
        view=rec_view,
        loop=True,
    )


# ==============================================================================
# 3. Primitive Resolver A: `clearance_fail` (Fehlgeschlagener Klärungsversuch)
# ==============================================================================

def resolve_clearance_fail_step(
    step: PlayStep,
    state: Any,
    ctx: Any,
    resolve_actor_fn: Callable[[Optional[str], Any, str], str],
    next_step: Optional[PlayStep] = None,
) -> Dict[str, Any]:
    """
    Akteur (typischerweise aktiver Verteidiger) läuft zum ankommenden Ball,
    klärt per `header` (synchron auf Kopfhöhe ohne Boden-Drop!) oder `pass_r/l`
    unkontrolliert Richtung `target_pos` (0.70-1.05s) und übergibt nahtlos.
    """
    actor = resolve_actor_fn(step.actor, ctx.playbook, "defender")
    t_arrival = float(state.current_time)

    incoming_ball = state.ball_pos if state.mode_timeline else None
    contact_pos = _to_screen(step.start_pos, ctx.pitch, incoming_ball or (1280.0, 820.0))
    if incoming_ball is not None and not step.start_pos:
        contact_pos = (float(incoming_ball[0]), float(incoming_ball[1]))

    default_target = (contact_pos[0] + (110.0 if ctx.is_front else 140.0), contact_pos[1] + 25.0)
    target_pos = _to_screen(step.target_pos, ctx.pitch, default_target)

    body_part = str(getattr(step, "body_part", None) or "head").lower()
    if body_part == "foot":
        act_id = step.action_override or _pick_foot_pass_action(contact_pos, target_pos, ctx)
    else:
        act_id = step.action_override or "header"

    view = (
        step.view_override
        if (step.view_override and step.view_override not in ("auto", None, ""))
        else _resolve_view_toward(contact_pos, target_pos, ctx, fallback=state.entity_views.get(actor, "CAM_front"))
    )

    contact_sec, _ = load_action_contact_timing(ctx.project_root, actor, act_id, view)
    act_dur = get_action_duration(act_id, round(contact_sec + 0.65, 3))

    # Vor dem Klärungsversuch rechtzeitig einrücken, sodass Absprung exakt bei t_arrival - contact_sec liegt!
    if actor not in state.entity_actions and t_arrival > contact_sec + 0.15:
        dx_t = target_pos[0] - contact_pos[0]
        dy_t = target_pos[1] - contact_pos[1]
        d_t = max(1.0, math.hypot(dx_t, dy_t))
        pre_pos = (
            round(contact_pos[0] - (dx_t / d_t) * 52.0, 1),
            round(contact_pos[1] - (dy_t / d_t) * 30.0, 1),
        )
        run_dur = min(0.50, max(0.22, t_arrival - contact_sec))
        t_run_start = round(max(0.0, t_arrival - contact_sec - run_dur), 3)
        run_view = _resolve_view_toward(pre_pos, contact_pos, ctx, fallback=view)
        state.schedule_actor_action(
            actor=actor,
            action_id="fast_run",
            t_start=t_run_start,
            dur=run_dur,
            start_pos=pre_pos,
            target_pos=contact_pos,
            view=run_view,
            loop=True,
        )

    inc_aerial = _consume_incoming_aerial_contact(state, t_arrival, incoming_ball or contact_pos)
    t_act_start = _trim_actor_tail_for_midair_contact(state, actor, t_arrival, contact_sec)
    t_contact = round(t_arrival if inc_aerial is not None else max(t_arrival, t_act_start + contact_sec), 3)
    if inc_aerial is not None:
        t_act_start = round(max(0.0, t_contact - contact_sec), 3)

    state.schedule_actor_action(
        actor=actor,
        action_id=act_id,
        t_start=t_act_start,
        dur=act_dur,
        start_pos=contact_pos,
        target_pos=contact_pos,
        view=view,
        loop=False,
    )

    p_sc = get_player_scale(contact_pos[1], ctx.bg_ctx)
    if inc_aerial is not None:
        ball_cx, ball_cy = inc_aerial["ball_xy"]
    else:
        anc_x, anc_y = get_action_contact_screen_offset(act_id, view, p_sc, ctx.project_root / "config" / "actions")
        ball_cx = round(contact_pos[0] + anc_x, 2)
        ball_cy = round(contact_pos[1] + anc_y, 2)
        if t_contact > t_arrival + 0.005:
            _bridge_ball_to_contact(
                state,
                ctx,
                t_arrival,
                t_contact,
                incoming_ball or contact_pos,
                (ball_cx, ball_cy),
                contact_pos[1],
            )

    # Paket J1.5 Lookahead: Fliegt die Klärung direkt in den nächsten Kopfball (z.B. 2. Verteidiger)?
    next_aerial = predict_aerial_contact_target(next_step, target_pos, ctx, fallback_actor="defender")
    if next_aerial is not None:
        ball_end_xy = next_aerial["contact_xy"]
        end_landing_z = next_aerial["landing_z"]
        end_ground_y = next_aerial["ground_pos"][1]
    else:
        ball_end_xy = target_pos
        end_landing_z = 0.0
        end_ground_y = target_pos[1]

    # Paket J2.5: Ballistische Gravitations-Kopplung (g = 9.81 m/s² -> knackige 0.48-0.88 s, kein Schweben!)
    dist_m = _dist_meters(contact_pos, target_pos, ctx)
    mid_gy = 0.5 * (float(contact_pos[1]) + float(end_ground_y))
    px_per_m = get_vertical_px_per_meter(mid_gy, ctx)
    flight_dur, arc_h, _g_eff = compute_ballistic_arc_params(
        dist_m=dist_m,
        px_per_m=px_per_m,
        mode="clearance_fail",
        explicit_flight_dur=step.flight_dur,
        explicit_arc_px=step.arc_height,
    )

    t_land = _emit_parabolic_ball_arc(
        state=state,
        ctx=ctx,
        t_start=t_contact,
        flight_dur=flight_dur,
        start_xy=(ball_cx, ball_cy),
        start_ground_y=contact_pos[1],
        target_xy=ball_end_xy,
        arc_height_px=arc_h,
        with_bounce=(next_aerial is None),
        end_landing_z=end_landing_z,
        target_ground_y=end_ground_y,
    )
    _schedule_synchronized_receiver_run(
        step=step,
        state=state,
        ctx=ctx,
        resolve_actor_fn=resolve_actor_fn,
        sender_actor=actor,
        t_ball_start=t_contact,
        t_ball_arrive=t_land,
        target_pos=target_pos,
        next_aerial=next_aerial,
    )

    if next_aerial is not None:
        state.incoming_aerial_contact = {
            "t_contact": t_land,
            "ball_xy": ball_end_xy,
            "ground_y": end_ground_y,
            "landing_z": end_landing_z,
        }
    else:
        state.incoming_aerial_contact = None

    state.ball_pos = target_pos
    state.current_time = t_land
    state.ball_carrier = None
    state.last_passer_pos = contact_pos
    state.last_passer_actor = actor
    state.direct_flank_finish = None

    return {
        "actor": actor,
        "action_id": act_id,
        "t_contact": t_contact,
        "t_land": t_land,
        "contact_pos": contact_pos,
        "target_pos": target_pos,
    }


# ==============================================================================
# 4. Primitive Resolver B: `aerial_duel` (Synchronisierter Luftzweikampf)
# ==============================================================================

def _compute_duel_offset_positions(
    duel_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    ctx: Any,
    separation_m: float = 1.25,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Berechnet versetzte Positionen für Gewinner & Herausforderer (~1.25 m logisch),
    damit beide Spieler eng im Luftzweikampf stehen, aber garantiert NICHT überlappen (< 0.9 m)!
    """
    pitch = ctx.pitch
    try:
        lx, ly = pitch.screen_to_logical(duel_pos[0], duel_pos[1])
        tlx, tly = pitch.screen_to_logical(target_pos[0], target_pos[1])
        vx, vy = tlx - lx, tly - ly
        vlen = math.hypot(vx, vy)
        if vlen > 0.2:
            px_u, py_u = -vy / vlen, vx / vlen
        else:
            px_u, py_u = 0.0, 1.0
        actor_l = (lx, ly)
        chal_l = (lx + px_u * separation_m, ly + py_u * separation_m)
        a_sx, a_sy = pitch.logical_to_screen(actor_l[0], actor_l[1])
        c_sx, c_sy = pitch.logical_to_screen(chal_l[0], chal_l[1])
        return (round(float(a_sx), 2), round(float(a_sy), 2)), (round(float(c_sx), 2), round(float(c_sy), 2))
    except Exception:
        off = 48.0 if ctx.is_front else 32.0
        return (round(float(duel_pos[0]), 2), round(float(duel_pos[1]), 2)), (round(float(duel_pos[0]) + off, 2), round(float(duel_pos[1]) - 4.0, 2))


def resolve_aerial_duel_step(
    step: PlayStep,
    state: Any,
    ctx: Any,
    resolve_actor_fn: Callable[[Optional[str], Any, str], str],
    next_step: Optional[PlayStep] = None,
) -> Dict[str, Any]:
    """
    Synchronisierter Luftzweikampf um einen hohen Ball (Paket J1.5):
    - Rückwärts-Timing: Beide `header`-Sprünge starten bei `t_contact - contact_sec`,
      sodass der eingehende Ball direkt auf Kopfhöhe trifft (0 ms Lücke, kein Boden-Drop!).
    - Bei `self_follow=True`: sauberer Header-Cut (`contact_sec + 0.30 s`) direkt in `fast_run`
      mit knackiger Flugdauer (`0.80 - 1.15 s` für 3-6 m, Speed `<= 6.6 m/s`)!
    """
    actor = resolve_actor_fn(step.actor, ctx.playbook, "striker")
    challenger = resolve_actor_fn(step.challenger_id or step.secondary_actor, ctx.playbook, "defender")
    if challenger == actor:
        challenger = resolve_actor_fn(None, ctx.playbook, "defender")

    t_arrival = float(state.mode_timeline[-1]["t_end"]) if state.mode_timeline else float(state.current_time)
    incoming_ball = state.ball_pos if state.mode_timeline else None
    duel_pos = _to_screen(step.start_pos, ctx.pitch, incoming_ball or (1280.0, 820.0))
    if incoming_ball is not None and not step.start_pos:
        duel_pos = (float(incoming_ball[0]), float(incoming_ball[1]))

    default_tgt = (duel_pos[0] - (110.0 if not ctx.is_front and not ctx.is_away_goal else 0.0), duel_pos[1] - (70.0 if ctx.is_front else 0.0))
    target_pos = _to_screen(step.target_pos, ctx.pitch, default_tgt)

    actor_duel_pos, chal_duel_pos = _compute_duel_offset_positions(duel_pos, target_pos, ctx, separation_m=1.25)

    winner_key = str(getattr(step, "winner", "actor") or "actor").lower()
    winner_id = challenger if winner_key == "challenger" else actor
    winner_pos = chal_duel_pos if winner_key == "challenger" else actor_duel_pos

    actor_view = (
        step.view_override
        if (step.view_override and step.view_override not in ("auto", None, ""))
        else _resolve_view_toward(actor_duel_pos, target_pos, ctx, fallback=state.entity_views.get(actor, "CAM_back"))
    )
    chal_view = _resolve_view_toward(chal_duel_pos, duel_pos, ctx, fallback=actor_view)

    act_contact_sec, _ = load_action_contact_timing(ctx.project_root, actor, "header", actor_view)
    chal_contact_sec, _ = load_action_contact_timing(ctx.project_root, challenger, "header", chal_view)
    self_follow = bool(getattr(step, "self_follow", False))

    # Paket J1.5: Sauberer Header-Cut für den Gewinner bei self_follow (kein 1.4s Auslauf-Warten!)
    full_hdr_a = get_action_duration("header", round(act_contact_sec + 0.72, 3))
    full_hdr_c = get_action_duration("header", round(chal_contact_sec + 0.72, 3))
    header_dur_a = round(act_contact_sec + HEADER_POST_CONTACT_CUT_SEC, 3) if (self_follow and winner_id == actor) else full_hdr_a
    header_dur_c = round(chal_contact_sec + HEADER_POST_CONTACT_CUT_SEC, 3) if (self_follow and winner_id == challenger) else full_hdr_c

    # Herausforderer läuft vor dem Kopfball aktiv aus leicht torseitiger Deckung ein
    if challenger not in state.entity_actions and t_arrival > chal_contact_sec + 0.15:
        pre_c = (
            round(chal_duel_pos[0] + (38.0 if ctx.is_front else -36.0), 1),
            round(chal_duel_pos[1] + (24.0 if ctx.is_front else -10.0), 1),
        )
        run_c_dur = min(0.50, max(0.22, t_arrival - chal_contact_sec))
        t_c_run_start = round(max(0.0, t_arrival - chal_contact_sec - run_c_dur), 3)
        c_run_view = _resolve_view_toward(pre_c, chal_duel_pos, ctx, fallback=chal_view)
        state.schedule_actor_action(
            actor=challenger,
            action_id="fast_run",
            t_start=t_c_run_start,
            dur=run_c_dur,
            start_pos=pre_c,
            target_pos=chal_duel_pos,
            view=c_run_view,
            loop=True,
        )

    inc_aerial = _consume_incoming_aerial_contact(state, t_arrival, incoming_ball or duel_pos)
    t_a_earliest = _trim_actor_tail_for_midair_contact(state, actor, t_arrival, act_contact_sec)
    t_c_earliest = _trim_actor_tail_for_midair_contact(state, challenger, t_arrival, chal_contact_sec)

    # Impact-Frame deterministisch auf t_ball_arrive ausrichten, ohne dass schedule_actor_action
    # den Header wegen eines noch laufenden Vor-Segments nach hinten verschiebt.
    min_a_contact = t_a_earliest + act_contact_sec
    min_c_contact = t_c_earliest + chal_contact_sec
    if inc_aerial is not None and min_a_contact <= t_arrival + 0.015 and min_c_contact <= t_arrival + 0.015:
        # Ball kommt bereits exakt auf Kopfhöhe bei t_arrival an -> 0 ms Lücke!
        t_contact = round(t_arrival, 3)
    else:
        t_contact = round(max(t_arrival, min_a_contact, min_c_contact), 3)

    t_a_start = round(max(float(state.entity_end_times.get(actor, 0.0)), max(0.0, t_contact - act_contact_sec)), 3)
    t_c_start = round(max(float(state.entity_end_times.get(challenger, 0.0)), max(0.0, t_contact - chal_contact_sec)), 3)

    state.schedule_actor_action(
        actor=actor,
        action_id="header",
        t_start=t_a_start,
        dur=header_dur_a,
        start_pos=actor_duel_pos,
        target_pos=actor_duel_pos,
        view=actor_view,
        loop=False,
    )
    state.schedule_actor_action(
        actor=challenger,
        action_id="header",
        t_start=t_c_start,
        dur=header_dur_c,
        start_pos=chal_duel_pos,
        target_pos=chal_duel_pos,
        view=chal_view,
        loop=False,
    )

    p_sc = get_player_scale(winner_pos[1], ctx.bg_ctx)
    win_view = actor_view if winner_id == actor else chal_view
    if inc_aerial is not None:
        ball_cx, ball_cy = inc_aerial["ball_xy"]
    else:
        anc_x, anc_y = get_action_contact_screen_offset("header", win_view, p_sc, ctx.project_root / "config" / "actions")
        ball_cx = round(winner_pos[0] + anc_x, 2)
        ball_cy = round(winner_pos[1] + anc_y, 2)
        if t_contact > t_arrival + 0.005:
            _bridge_ball_to_contact(
                state,
                ctx,
                t_arrival,
                t_contact,
                incoming_ball or duel_pos,
                (ball_cx, ball_cy),
                winner_pos[1],
            )

    dist_m = _dist_meters(winner_pos, target_pos, ctx)
    t_winner_land = round(t_a_start + header_dur_a if winner_id == actor else t_c_start + header_dur_c, 3)

    if self_follow:
        # Paket J1.5: Knackige Kopfball-Vorlage (0.80 - 1.15 s für 3-6 m, 5.0 - 6.5 m/s Lauf!)
        # Header-Cut endet ~0.30s nach t_contact -> nahtloser fast_run zum vorgelegten Ball!
        min_run_dur = round(max(0.45, dist_m / MAX_FOLLOW_SPEED_MPS), 3)
        target_flight = round(max(0.75, min(1.18, 0.30 + dist_m / 6.0)), 3)
        flight_dur = round(max(target_flight, (t_winner_land + min_run_dur) - t_contact), 3)
        layoff_arc = float(step.arc_height) if step.arc_height is not None else round(62.0 * max(0.6, min(1.15, p_sc)), 1)

        t_ball_end = _emit_parabolic_ball_arc(
            state=state,
            ctx=ctx,
            t_start=t_contact,
            flight_dur=flight_dur,
            start_xy=(ball_cx, ball_cy),
            start_ground_y=winner_pos[1],
            target_xy=target_pos,
            arc_height_px=layoff_arc,
            with_bounce=True,
        )
        run_dur_eff = round(max(min_run_dur, t_ball_end - t_winner_land), 3)
        follow_view = _resolve_view_toward(winner_pos, target_pos, ctx, fallback=win_view)
        state.schedule_actor_action(
            actor=winner_id,
            action_id="fast_run",
            t_start=t_winner_land,
            dur=run_dur_eff,
            start_pos=winner_pos,
            target_pos=target_pos,
            view=follow_view,
            loop=True,
        )
        state.ball_pos = target_pos
        state.current_time = round(t_winner_land + run_dur_eff, 3)
        state.ball_carrier = winner_id
        state.incoming_aerial_contact = None
    else:
        next_aerial = predict_aerial_contact_target(next_step, target_pos, ctx)
        ball_end_xy = next_aerial["contact_xy"] if next_aerial else target_pos
        end_lz = next_aerial["landing_z"] if next_aerial else 0.0
        end_gy = next_aerial["ground_pos"][1] if next_aerial else target_pos[1]
        base_flight = float(step.flight_dur) if step.flight_dur is not None else round(max(0.68, min(1.08, 0.40 + dist_m / 11.0)), 3)

        t_ball_end = _emit_parabolic_ball_arc(
            state=state,
            ctx=ctx,
            t_start=t_contact,
            flight_dur=base_flight,
            start_xy=(ball_cx, ball_cy),
            start_ground_y=winner_pos[1],
            target_xy=ball_end_xy,
            arc_height_px=float(step.arc_height) if step.arc_height is not None else round(82.0 * max(0.65, p_sc), 1),
            with_bounce=(next_aerial is None),
            end_landing_z=end_lz,
            target_ground_y=end_gy,
        )
        _schedule_synchronized_receiver_run(
            step=step,
            state=state,
            ctx=ctx,
            resolve_actor_fn=resolve_actor_fn,
            sender_actor=winner_id,
            t_ball_start=t_contact,
            t_ball_arrive=t_ball_end,
            target_pos=target_pos,
            next_aerial=next_aerial,
        )
        if next_aerial is not None:
            state.incoming_aerial_contact = {
                "t_contact": t_ball_end,
                "ball_xy": ball_end_xy,
                "ground_y": end_gy,
                "landing_z": end_lz,
            }
        else:
            state.incoming_aerial_contact = None
        state.ball_pos = target_pos
        state.current_time = t_ball_end
        state.ball_carrier = None

    state.last_passer_pos = winner_pos
    state.last_passer_actor = winner_id
    state.direct_flank_finish = None

    return {
        "actor": actor,
        "challenger": challenger,
        "winner": winner_id,
        "t_contact": t_contact,
        "actor_pos": actor_duel_pos,
        "challenger_pos": chal_duel_pos,
        "target_pos": target_pos,
        "self_follow": self_follow,
        "dist_m": round(dist_m, 2),
    }


# ==============================================================================
# 5. Primitive Resolver C: `self_layoff` (Mitnahme / Vorlegen in eigenen Lauf)
# ==============================================================================

def resolve_self_layoff_step(
    step: PlayStep,
    state: Any,
    ctx: Any,
    resolve_actor_fn: Callable[[Optional[str], Any, str], str],
    next_step: Optional[PlayStep] = None,
) -> Dict[str, Any]:
    """
    Akteur legt den ankommenden Ball per Kopf (`header` mit Header-Cut) oder Fuß (`pass_r/l`)
    2–7 m in den eigenen Laufweg vor (knackige 0.80-1.15s, Speed-Cap `<= 6.6 m/s`).
    """
    actor = resolve_actor_fn(step.actor, ctx.playbook, "striker")
    t_arrival = float(state.current_time)

    incoming_ball = state.ball_pos if state.mode_timeline else None
    actor_cur = state.entity_positions.get(actor)
    start_pos = _to_screen(step.start_pos, ctx.pitch, actor_cur or incoming_ball or (1280.0, 820.0))

    default_tgt = (start_pos[0] - (85.0 if not ctx.is_front and not ctx.is_away_goal else 0.0), start_pos[1] - (55.0 if ctx.is_front else 0.0))
    target_pos = _to_screen(step.target_pos, ctx.pitch, default_tgt)

    body_part = str(getattr(step, "body_part", None) or "head").lower()
    act_id = step.action_override or ("header" if body_part == "head" else _pick_foot_pass_action(start_pos, target_pos, ctx))

    view = (
        step.view_override
        if (step.view_override and step.view_override not in ("auto", None, ""))
        else _resolve_view_toward(start_pos, target_pos, ctx, fallback=state.entity_views.get(actor, "CAM_back"))
    )

    contact_sec, _ = load_action_contact_timing(ctx.project_root, actor, act_id, view)
    # Paket J1.5: Header-Cut direkt nach Landung (~0.30s nach Kontakt) statt 1.4s Auslauf!
    act_dur = (
        round(contact_sec + HEADER_POST_CONTACT_CUT_SEC, 3)
        if body_part == "head"
        else round(contact_sec + 0.28, 3)
    )

    inc_aerial = _consume_incoming_aerial_contact(state, t_arrival, incoming_ball or start_pos)
    t_act_start = _trim_actor_tail_for_midair_contact(state, actor, t_arrival, contact_sec)
    t_contact = round(t_arrival if inc_aerial is not None else max(t_arrival, t_act_start + contact_sec), 3)
    if inc_aerial is not None:
        t_act_start = round(max(0.0, t_contact - contact_sec), 3)

    state.schedule_actor_action(
        actor=actor,
        action_id=act_id,
        t_start=t_act_start,
        dur=act_dur,
        start_pos=start_pos,
        target_pos=start_pos,
        view=view,
        loop=False,
    )

    p_sc = get_player_scale(start_pos[1], ctx.bg_ctx)
    if inc_aerial is not None:
        ball_cx, ball_cy = inc_aerial["ball_xy"]
    else:
        anc_x, anc_y = get_action_contact_screen_offset(act_id, view, p_sc, ctx.project_root / "config" / "actions")
        ball_cx = round(start_pos[0] + anc_x, 2)
        ball_cy = round(start_pos[1] + anc_y, 2)
        if t_contact > t_arrival + 0.005:
            _bridge_ball_to_contact(
                state,
                ctx,
                t_arrival,
                t_contact,
                incoming_ball or start_pos,
                (ball_cx, ball_cy),
                start_pos[1],
            )

    next_aerial = predict_aerial_contact_target(next_step, target_pos, ctx, fallback_actor=actor)
    if next_aerial is not None:
        ball_end_xy = next_aerial["contact_xy"]
        end_landing_z = next_aerial["landing_z"]
        end_ground_y = next_aerial["ground_pos"][1]
        next_contact_lead = float(next_aerial["contact_sec"])
    else:
        ball_end_xy = target_pos
        end_landing_z = 0.0
        end_ground_y = target_pos[1]
        next_contact_lead = 0.0

    dist_m = _dist_meters(start_pos, target_pos, ctx)
    t_after_act = round(t_act_start + act_dur, 3)
    min_run_dur = round(max(0.42, dist_m / MAX_FOLLOW_SPEED_MPS), 3)
    target_flight = round(max(0.72, min(1.15, 0.28 + dist_m / 6.0)), 3)
    flight_dur = round(max(target_flight, (t_after_act + min_run_dur + next_contact_lead) - t_contact), 3)

    default_arc = (60.0 if body_part == "head" else 28.0) * max(0.6, min(1.15, p_sc))
    arc_h = float(step.arc_height) if step.arc_height is not None else round(default_arc, 1)

    t_ball_end = _emit_parabolic_ball_arc(
        state=state,
        ctx=ctx,
        t_start=t_contact,
        flight_dur=flight_dur,
        start_xy=(ball_cx, ball_cy),
        start_ground_y=start_pos[1],
        target_xy=ball_end_xy,
        arc_height_px=arc_h,
        with_bounce=(next_aerial is None and (body_part == "head" or arc_h >= 40.0)),
        end_landing_z=end_landing_z,
        target_ground_y=end_ground_y,
    )

    run_target_end = (t_ball_end - next_contact_lead) if next_aerial is not None else t_ball_end
    run_dur_eff = round(max(min_run_dur, run_target_end - t_after_act), 3)
    run_view = _resolve_view_toward(start_pos, target_pos, ctx, fallback=view)
    state.schedule_actor_action(
        actor=actor,
        action_id="fast_run",
        t_start=t_after_act,
        dur=run_dur_eff,
        start_pos=start_pos,
        target_pos=target_pos,
        view=run_view,
        loop=True,
    )

    state.ball_pos = target_pos
    state.current_time = round(t_ball_end if next_aerial is not None else (t_after_act + run_dur_eff), 3)
    state.ball_carrier = actor
    state.last_passer_pos = start_pos
    state.last_passer_actor = actor
    state.direct_flank_finish = None
    if next_aerial is not None:
        state.incoming_aerial_contact = {
            "t_contact": t_ball_end,
            "ball_xy": ball_end_xy,
            "ground_y": end_ground_y,
            "landing_z": end_landing_z,
        }
    else:
        state.incoming_aerial_contact = None

    return {
        "actor": actor,
        "action_id": act_id,
        "t_contact": t_contact,
        "t_arrive": state.current_time,
        "flight_dur": flight_dur,
        "dist_m": round(dist_m, 2),
        "run_speed_mps": round(dist_m / max(0.01, run_dur_eff), 2),
    }


# ==============================================================================
# 6. Primitive Helper D: `lob_finish` (Lupfer / Spitzeln über den Keeper)
# ==============================================================================

def is_lob_finish_step(step: Any, playbook: Any = None) -> bool:
    st_type = str(getattr(step, "step_type", "") or "").lower()
    f_type = str(getattr(step, "finish_type", "") or "").lower()
    f_traj = str(getattr(step, "finish_trajectory", "") or "").lower()
    s_mod = str(getattr(step, "shot_modifier", "") or "").lower()
    return (
        st_type == "lob_finish"
        or f_type in ("lob", "lob_finish")
        or f_traj in ("lob", "lob_finish")
        or s_mod == "lob"
    )


def resolve_lob_finish_action(f_foot: str) -> str:
    """Kompakte, schnelle Abschluss-Action (kurze Ausholphase statt Powershot!)."""
    return "pass_l" if str(f_foot or "").lower() in ("left", "l") else "pass_r"


def apply_lob_shot_context_overrides(
    shot_context: Dict[str, Any],
    dist_px: float,
    t_kick: float,
) -> float:
    """
    Konfiguriert eine steile, hohe Lupfer-Parabel über den Keeper hinweg ins Tor
    und liefert die angepasste `flight_dur` zurück.
    """
    lob_flight = round(max(0.68, min(1.08, dist_px / 440.0 + 0.14)), 3)
    shot_context["flight_duration"] = lob_flight
    shot_context["zenith_meters"] = 3.85
    shot_context["apex_p"] = 0.44
    shot_context["spin_degrees"] = 420.0
    shot_context["finish_type"] = "lob"
    shot_context["shot_modifier"] = "lob"
    if not shot_context.get("gk_behavior") or shot_context.get("gk_behavior") == "stay_on_line":
        shot_context["gk_behavior"] = "rush_out"
    return lob_flight


# ==============================================================================
# 7. Paket J2 Primitive E: `gk_parry` / `gk_parry_step` (Torwart-Parade als freier Step)
# ==============================================================================

def _pick_parry_shot_action(step: PlayStep, shot_pos: Tuple[float, float], ctx: Any) -> str:
    if step.action_override:
        return str(step.action_override)
    f_type = str(getattr(step, "finish_type", None) or "power").lower()
    f_foot = str(getattr(step, "finish_foot", None) or "auto").lower()
    is_left = f_foot in ("left", "l") or (f_foot == "auto" and ctx.is_front and shot_pos[0] > 1300.0)
    if f_type in ("header", "flying_header"):
        return "header"
    if f_type in ("volley",):
        return "volley_l" if is_left else "volley_r"
    if f_type in ("finesse",):
        # Übergangs-Alias auf powershot_l/r bis Korb B eine echte Schlenzer-Action liefert
        return "powershot_l" if is_left else "powershot_r"
    if f_type in ("lob", "lob_finish", "chip", "tap_in", "tapin"):
        return "pass_l" if is_left else "pass_r"
    return "powershot_l" if is_left else "powershot_r"


def _compute_gk_parry_impact_point(
    target_str: str,
    dive_side: str,
    parry_height: str,
    ctx: Any,
) -> Dict[str, Any]:
    """
    Ermittelt den präzisen Torwart-Parade-Einschlagpunkt (`ball_tx`, `ball_ty`, `target_side`, `is_high`)
    konsistent für `front_view` UND `side_view` (mit sicherem Pfosten-Abstand, damit der Ball
    sichtbar auf den Handschuhen statt am Pfosten einschlägt).
    """
    from pipeline.resolvers.shot_helpers import resolve_ball_target

    gt = getattr(ctx.pitch, "goal_targets", {}) or {}
    lp = gt.get("left_post_goalline", {}) if isinstance(gt, dict) else {}
    rp = gt.get("right_post_goalline", {}) if isinstance(gt, dict) else {}
    lp_x = float(lp.get("x", 1090.5)) if isinstance(lp, dict) else 1090.5
    rp_x = float(rp.get("x", 1468.0)) if isinstance(rp, dict) else 1468.0
    goal_mid_x = (lp_x + rp_x) / 2.0

    eff_target = str(target_str or "goal_right_down").lower()
    ds = str(dive_side or "auto").lower()
    ph = str(parry_height or "auto").lower()

    if ds in ("left", "right"):
        if ph == "high":
            eff_target = f"goal_{ds}_corner"
        elif ph == "low":
            eff_target = f"goal_{ds}_down"
        else:
            eff_target = f"goal_{ds}_down"

    bt = resolve_ball_target(
        target_lower=eff_target,
        is_away_goal=ctx.is_away_goal,
        goal_targets=gt,
        gk_behavior="block",
        is_goal=False,
        fallback_tx=1280.0 if ctx.is_front else (2145.0 if ctx.is_away_goal else 414.0),
        fallback_ty=650.0 if ctx.is_front else 830.0,
        gk_base_x=goal_mid_x,
    )

    ball_tx = float(bt.get("ball_tx", goal_mid_x))
    ball_ty = float(bt.get("ball_ty", 650.0 if ctx.is_front else 830.0))
    target_side = str(bt.get("target_side", "right"))
    is_high = bool(bt.get("is_high", False))

    if ctx.is_front:
        post_margin = 62.0
        if ds == "left":
            ball_tx = min(goal_mid_x - 55.0, max(lp_x + post_margin, ball_tx))
            target_side = "left"
        elif ds == "right":
            ball_tx = max(goal_mid_x + 55.0, min(rp_x - post_margin, ball_tx))
            target_side = "right"
        else:
            ball_tx = max(lp_x + post_margin, min(rp_x - post_margin, ball_tx))

        if ph == "high":
            ball_ty = 592.0
            is_high = True
        elif ph == "mid":
            ball_ty = 638.0
            is_high = False
        elif ph == "low":
            ball_ty = 680.0
            is_high = False
        else:
            ball_ty = max(588.0, min(690.0, ball_ty))
    else:
        # side_view: X liegt an der Torlinie (~413.5 home / ~2145.5 away), Y bestimmt Höhe im Tor
        if ph == "high":
            ball_ty = min(ball_ty, 745.0)
            is_high = True
        elif ph == "mid":
            ball_ty = 795.0
            is_high = False
        elif ph == "low":
            ball_ty = max(ball_ty, 845.0)
            is_high = False
        if ds in ("left", "right"):
            target_side = ds

    return {
        "ball_tx": round(ball_tx, 1),
        "ball_ty": round(ball_ty, 1),
        "target_side": target_side,
        "is_high": is_high,
        "target_str": eff_target,
    }


def resolve_parry_coupled_shot(
    step: PlayStep,
    state: Any,
    ctx: Any,
    resolve_actor_fn: Callable[[Optional[str], Any, str], str],
    parry_step: Optional[PlayStep] = None,
) -> Dict[str, Any]:
    """
    Parade-gekoppelter Vor-Abschluss (Kopfball / Schuss) unmittelbar vor einem `gk_parry`:
    - Löst KEIN `t_goal`, KEIN `goal_flash`, KEIN Scoreboard-Flip und KEIN `net_wobble` aus!
    - Übergibt bei eingehender Flanke/Pass sauber den Kopf-Kontaktanker ohne Lücke (J1.5 Lookahead).
    - Fliegt mit realistischer Schussgeschwindigkeit direkt auf den GK-Parade-Punkt und
      hinterlegt `state.pending_gk_parry` für den unmittelbar folgenden `gk_parry`-Step.
    """
    shooter = resolve_actor_fn(step.actor or state.ball_carrier, ctx.playbook, "striker")
    t_arrival = float(state.current_time)

    incoming_ball = state.ball_pos if state.mode_timeline else None
    shooter_cur = state.entity_positions.get(shooter)
    shot_pos = _to_screen(step.start_pos, ctx.pitch, shooter_cur or incoming_ball or (1280.0, 820.0))

    f_action = _pick_parry_shot_action(step, shot_pos, ctx)
    is_header_shot = ("header" in f_action)

    dive_side = str(getattr(parry_step, "dive_side", None) or "auto").lower() if parry_step else "auto"
    parry_height = str(getattr(parry_step, "parry_height", None) or "auto").lower() if parry_step else "auto"
    target_str = str(getattr(step, "finish_target", None) or "goal_right_down")
    impact = _compute_gk_parry_impact_point(target_str, dive_side, parry_height, ctx)

    # Blickrichtung zum Tor
    goal_ref = (impact["ball_tx"], impact["ball_ty"])
    v_ov = getattr(step, "view_override", None)
    if v_ov and v_ov not in ("auto", None, ""):
        shooter_view = str(v_ov)
    else:
        shooter_view = _resolve_view_toward(
            shot_pos,
            goal_ref,
            ctx,
            fallback="CAM_back" if ctx.is_front else ("CAM_side_right" if ctx.is_away_goal else "CAM_side_left"),
        )

    contact_sec, _ = load_action_contact_timing(ctx.project_root, shooter, f_action, shooter_view)
    shot_act_dur = get_action_duration(f_action, round(contact_sec + 0.65, 3))

    # Falls resolve_pass_step bereits `state.current_time` auf `t_arrive - contact_sec`
    # vorgezogen hat (Direct-Flank-Header-Lookahead), liegt die echte Ballankunft bei
    # `incoming_aerial_contact["t_contact"]` bzw. `mode_timeline[-1]["t_end"]`!
    raw_inc = getattr(state, "incoming_aerial_contact", None)
    last_ball_end = float(state.mode_timeline[-1].get("t_end", t_arrival)) if state.mode_timeline else t_arrival
    if is_header_shot and raw_inc is not None:
        t_ball_arrive = float(raw_inc.get("t_contact", last_ball_end))
        inc_aerial = _consume_incoming_aerial_contact(state, t_ball_arrive, incoming_ball or shot_pos)
    else:
        t_ball_arrive = max(t_arrival, last_ball_end)
        inc_aerial = None
        state.incoming_aerial_contact = None

    if is_header_shot:
        t_act_start = _trim_actor_tail_for_midair_contact(state, shooter, t_ball_arrive, contact_sec)
        t_kick = round(t_ball_arrive if inc_aerial is not None else max(t_ball_arrive, t_act_start + contact_sec), 3)
        if inc_aerial is not None:
            t_act_start = round(max(0.0, t_kick - contact_sec), 3)
    else:
        t_act_start = round(t_ball_arrive, 3)
        t_kick = round(t_act_start + contact_sec, 3)

    state.schedule_actor_action(
        actor=shooter,
        action_id=f_action,
        t_start=t_act_start,
        dur=shot_act_dur,
        start_pos=shot_pos,
        target_pos=shot_pos,
        view=shooter_view,
        loop=False,
    )

    p_sc = get_player_scale(shot_pos[1], ctx.bg_ctx)
    if inc_aerial is not None:
        ball_sx, ball_sy = inc_aerial["ball_xy"]
    else:
        anc_x, anc_y = get_action_contact_screen_offset(f_action, shooter_view, p_sc, ctx.project_root / "config" / "actions")
        ball_sx = round(shot_pos[0] + anc_x, 2)
        ball_sy = round(shot_pos[1] + anc_y, 2)
        if t_kick > t_ball_arrive + 0.005:
            _bridge_ball_to_contact(
                state,
                ctx,
                t_ball_arrive,
                t_kick,
                incoming_ball or shot_pos,
                (ball_sx, ball_sy),
                shot_pos[1],
            )

    # Realistische Schussgeschwindigkeit bis zum Torwart-Kontaktpunkt (Bodenprojektion für exakte Meter-Distanz!)
    tx, ty = impact["ball_tx"], impact["ball_ty"]
    end_gy = 706.5 if ctx.is_front else max(ty, 845.0)
    dist_m = _dist_meters(shot_pos, (tx, end_gy), ctx)
    dist_px = math.hypot(tx - ball_sx, ty - ball_sy)
    if step.flight_dur is not None:
        flight_dur = max(0.24, float(step.flight_dur))
    else:
        # ~18-24 m/s Schuss / ~14-18 m/s Kopfball -> knackig und realistisch!
        speed_mps = 16.5 if is_header_shot else 21.5
        flight_dur = round(max(0.30, min(0.70, max(dist_m / speed_mps, dist_px / 820.0))), 3)
    t_parry = round(t_kick + flight_dur, 3)

    # Leicht gewölbter Schussflug bis exakt zum GK-Handschuh-Punkt
    n_steps = max(10, int(round(flight_dur * 30.0)))
    shot_arc = 14.0 if is_header_shot else 10.0
    pos_keys, scale_keys, rot_keys = [], [], []
    for i in range(n_steps + 1):
        u = i / float(n_steps)
        tk = round(t_kick + flight_dur * u, 4)
        xk = round(ball_sx + (tx - ball_sx) * u, 2)
        yk = round(ball_sy + (ty - ball_sy) * u - 4.0 * shot_arc * u * (1.0 - u), 2)
        gy = round(shot_pos[1] + (end_gy - shot_pos[1]) * u, 2)
        pos_keys.append({"t": tk, "x": xk, "y": yk, "ground_y": gy})
        scale_keys.append({"t": tk, "s": 1.0})
        rot_keys.append({"t": tk, "r": round(u * 680.0, 1)})

    state.add_ball_segment(
        t_kick,
        t_parry,
        pos_keys,
        scale_keys,
        rot_keys,
        z_index=_ball_z(ctx),
        prop_mode_id="ball_flight",
    )

    state.pending_gk_parry = {
        "shooter": shooter,
        "t_kick": t_kick,
        "t_parry": t_parry,
        "flight_dur": flight_dur,
        "ball_sx": ball_sx,
        "ball_sy": ball_sy,
        "parry_x": tx,
        "parry_y": ty,
        "target_side": impact["target_side"],
        "is_high": impact["is_high"],
        "target_str": impact["target_str"],
    }
    state.ball_pos = (tx, ty)
    state.current_time = t_parry
    state.ball_carrier = None
    state.last_passer_pos = shot_pos
    state.last_passer_actor = shooter
    state.direct_flank_finish = None

    return dict(state.pending_gk_parry)


def resolve_gk_parry_step(
    step: PlayStep,
    state: Any,
    ctx: Any,
    resolve_actor_fn: Callable[[Optional[str], Any, str], str],
    next_step: Optional[PlayStep] = None,
) -> Dict[str, Any]:
    """
    Paket J2: 5. atomares Open-Play-Primitive (`gk_parry` / `gk_parry_step`).
    Steuert den echten `player_gk` (`gk_idle` -> synchroner `gk_jump_l`/`gk_jump_r` ->
    Abprall-Parabel vom Handschuh direkt zu `target_pos` inkl. Kopfball-Lookahead ->
    `roll_to_sit_left/right`), ohne Doppel-GK-Layer und ohne Rück-Teleport!
    """
    from pipeline.playbook_helpers import rotate_cam_view
    from pipeline.playbook_models import OpenPlayPlaybook
    from pipeline.resolvers.gk_resolver import resolve_goalkeeper

    gk_actor = resolve_actor_fn(
        step.actor if (step.actor and step.actor not in ("gk", "goalkeeper")) else None,
        ctx.playbook,
        "gk",
    )
    pending = getattr(state, "pending_gk_parry", None)
    state.pending_gk_parry = None

    dive_side = str(getattr(step, "dive_side", None) or "auto").lower()
    parry_height = str(getattr(step, "parry_height", None) or "auto").lower()
    recovery_mode = str(getattr(step, "recovery_mode", None) or "stay_down").lower()

    if pending is not None:
        t_kick = float(pending["t_kick"])
        t_parry = float(pending["t_parry"])
        flight_dur = float(pending["flight_dur"])
        ball_sx = float(pending["ball_sx"])
        ball_sy = float(pending["ball_sy"])
        parry_x = float(pending["parry_x"])
        parry_y = float(pending["parry_y"])
        target_side = str(pending["target_side"])
        target_str = str(pending["target_str"])
        shooter_ref = str(pending.get("shooter") or "striker")
    else:
        # Direkter `gk_parry` ohne vorangehenden Finish-Step (z. B. nach Flanke/Pass)
        t_parry = float(state.current_time)
        flight_dur = 0.45
        t_kick = round(max(0.0, t_parry - flight_dur), 3)
        impact = _compute_gk_parry_impact_point(
            str(getattr(step, "finish_target", None) or "goal_right_down"),
            dive_side,
            parry_height,
            ctx,
        )
        parry_x, parry_y = impact["ball_tx"], impact["ball_ty"]
        prev_ball = state.ball_pos or (parry_x, parry_y + 120.0)
        ball_sx, ball_sy = float(prev_ball[0]), float(prev_ball[1])
        target_side = impact["target_side"]
        target_str = impact["target_str"]
        shooter_ref = str(state.last_passer_actor or "striker")
        if math.hypot(parry_x - ball_sx, parry_y - ball_sy) > 8.0 and t_parry > 0.05:
            _bridge_ball_to_contact(state, ctx, max(0.0, t_parry - 0.12), t_parry, (ball_sx, ball_sy), (parry_x, parry_y), parry_y)

    # Echten `player_gk` über SSOT `resolve_goalkeeper` steuern (front_view & side_view identisch!)
    is_away_for_gk = bool(ctx.is_away_goal or getattr(ctx.pitch, "is_away", False))
    gk_view = (
        ("CAM_side_left" if is_away_for_gk else "CAM_side_right")
        if not ctx.is_front
        else rotate_cam_view("CAM_front", ctx.view_id_str)
    )
    gk_dive_val = dive_side if dive_side in ("left", "right") else "correct"

    shot_context = {
        "t_kick": t_kick,
        "flight_duration": flight_dur,
        "ball_tx": parry_x,
        "ball_ty": parry_y,
        "ball_sx": ball_sx,
        "ball_sy": ball_sy,
        "target_side": target_side,
        "is_goal": False,
        "is_away": is_away_for_gk,
        "gk_view": gk_view,
        "total_duration": round(t_parry + 6.5, 3),
        "gk_behavior": "block",
        "gk_dive": gk_dive_val,
        "block_direction": "ins_feld",
        "target": target_str,
    }

    gk_pb = ctx.playbook or OpenPlayPlaybook(playbook_type="open_play", cast={"striker": shooter_ref, "gk": gk_actor})
    if hasattr(gk_pb, "cast") and gk_pb.cast:
        if hasattr(gk_pb.cast, "gk"):
            gk_pb.cast.gk = gk_actor
        elif isinstance(gk_pb.cast, dict):
            gk_pb.cast["gk"] = gk_actor

    gk_entity, ball_impact = resolve_goalkeeper(gk_pb, shot_context, ctx.pitch, ctx.bg_ctx)
    if gk_entity:
        gk_cfg = load_player_config(gk_actor, ctx.project_root)
        if not gk_entity.get("club_id"):
            gk_entity["club_id"] = gk_cfg.get("club_id") or getattr(ctx.playbook, "defending_team", "") or getattr(ctx.playbook, "away_team", "vfb_stuttgart")
        if not gk_entity.get("kit_id"):
            gk_entity["kit_id"] = gk_cfg.get("kit_id") or getattr(ctx.playbook, "gk_kit", "gk_away")

    glove_x = float((ball_impact or {}).get("ball_tx", parry_x))
    glove_y = float((ball_impact or {}).get("ball_ty", parry_y))
    glove_ground_y = 706.5 if ctx.is_front else max(glove_y, 845.0)

    # Abprall-Zielpunkt im Strafraum (Default ~8 m vor dem Tor)
    default_reb_l = (44.0 if is_away_for_gk else -44.0, 2.5)
    try:
        def_reb_screen = tuple(float(v) for v in ctx.pitch.logical_to_screen(default_reb_l[0], default_reb_l[1]))
    except Exception:
        def_reb_screen = (1180.0, 795.0) if ctx.is_front else (620.0, 860.0)
    rebound_target = _to_screen(getattr(step, "target_pos", None) or getattr(step, "rebound_pos", None), ctx.pitch, def_reb_screen)

    # Paket J1.5/J2 Lookahead: Fliegt der Abpraller direkt auf Kopfhöhe für clearance_fail(head)/aerial_duel?
    next_aerial = predict_aerial_contact_target(next_step, rebound_target, ctx, fallback_actor="defender")
    if next_aerial is not None:
        ball_end_xy = next_aerial["contact_xy"]
        end_landing_z = next_aerial["landing_z"]
        end_ground_y = next_aerial["ground_pos"][1]
    else:
        ball_end_xy = rebound_target
        end_landing_z = 0.0
        end_ground_y = rebound_target[1]

    # Paket J2.5: Ballistische Gravitations-Kopplung für den TW-Abpraller (g = 9.81 m/s², kein Schwebe-Stillstand!)
    dist_m = _dist_meters((glove_x, glove_ground_y), rebound_target, ctx)
    mid_gy_reb = 0.5 * (float(glove_ground_y) + float(end_ground_y))
    px_per_m_reb = get_vertical_px_per_meter(mid_gy_reb, ctx)
    reb_dur, arc_h, _g_eff_reb = compute_ballistic_arc_params(
        dist_m=dist_m,
        px_per_m=px_per_m_reb,
        mode="gk_parry",
        explicit_flight_dur=step.flight_dur,
        explicit_arc_px=step.arc_height,
        parry_height=parry_height,
    )

    t_rebound = _emit_parabolic_ball_arc(
        state=state,
        ctx=ctx,
        t_start=t_parry,
        flight_dur=reb_dur,
        start_xy=(glove_x, glove_y),
        start_ground_y=glove_ground_y,
        target_xy=ball_end_xy,
        arc_height_px=arc_h,
        with_bounce=(next_aerial is None),
        end_landing_z=end_landing_z,
        target_ground_y=end_ground_y,
    )
    _schedule_synchronized_receiver_run(
        step=step,
        state=state,
        ctx=ctx,
        resolve_actor_fn=resolve_actor_fn,
        sender_actor=gk_actor,
        t_ball_start=t_parry,
        t_ball_arrive=t_rebound,
        target_pos=rebound_target,
        next_aerial=next_aerial,
    )

    if next_aerial is not None:
        state.incoming_aerial_contact = {
            "t_contact": t_rebound,
            "ball_xy": ball_end_xy,
            "ground_y": end_ground_y,
            "landing_z": end_landing_z,
        }
    else:
        state.incoming_aerial_contact = None

    state.first_gk_entity = gk_entity
    state.is_rebound_sequence = True
    state.gk_parry_meta = {
        "t_parry": round(t_parry, 3),
        "t_rebound": round(t_rebound, 3),
        "recovery_mode": recovery_mode,
        "dive_side": target_side,
        "glove_xy": (round(glove_x, 2), round(glove_y, 2)),
        "rebound_target": rebound_target,
    }
    state.ball_pos = rebound_target
    state.current_time = t_rebound
    state.ball_carrier = None
    state.direct_flank_finish = None

    return {
        "gk_entity": gk_entity,
        "t_parry": round(t_parry, 3),
        "t_rebound": round(t_rebound, 3),
        "rebound_target": rebound_target,
        "recovery_mode": recovery_mode,
    }

# Public alias for Layer 2+ consumers (keeping underscored name for backwards compatibility)
trim_actor_tail_for_midair_contact = _trim_actor_tail_for_midair_contact
