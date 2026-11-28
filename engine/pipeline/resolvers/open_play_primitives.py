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
from pipeline.resolvers.open_play_resolver import load_action_contact_timing

MAX_FOLLOW_SPEED_MPS = 6.6  # Streng unter 6.8 m/s Limit (H2.6 / J1 Physik-Garantie)
HEADER_POST_CONTACT_CUT_SEC = 0.30  # Sauberer Header-Cut nach Landung direkt in fast_run (J1.5)
PRIMITIVE_ACTION_TYPES = {"clearance_fail", "aerial_duel", "self_layoff", "lob_finish"}


def _get_val(obj: Any, key: str, default: Any = None) -> Any:
    if hasattr(obj, key):
        val = getattr(obj, key)
        return val if val is not None else default
    if isinstance(obj, dict):
        val = obj.get(key)
        return val if val is not None else default
    return default


def _to_screen(pos_val: Any, pitch: Any, fallback: Tuple[float, float]) -> Tuple[float, float]:
    if pos_val is None:
        return (float(fallback[0]), float(fallback[1]))
    if isinstance(pos_val, dict) and "x" in pos_val and "y" in pos_val:
        return (float(pos_val["x"]), float(pos_val["y"]))
    if isinstance(pos_val, (list, tuple)) and len(pos_val) >= 2:
        lx, ly = float(pos_val[0]), float(pos_val[1])
        if abs(lx) <= 60.0 and abs(ly) <= 40.0 and pitch is not None:
            sx, sy = pitch.logical_to_screen(lx, ly)
            return (float(sx), float(sy))
        return (lx, ly)
    return (float(fallback[0]), float(fallback[1]))


def _dist_meters(p1: Tuple[float, float], p2: Tuple[float, float], ctx: Any) -> float:
    try:
        lx1, ly1 = ctx.pitch.screen_to_logical(p1[0], p1[1])
        lx2, ly2 = ctx.pitch.screen_to_logical(p2[0], p2[1])
        return float(math.hypot(lx2 - lx1, ly2 - ly1))
    except Exception:
        return float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / 30.0)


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


def predict_aerial_contact_target(
    next_step: Optional[PlayStep],
    default_ground_pos: Tuple[float, float],
    ctx: Any,
    fallback_actor: str = "striker",
) -> Optional[Dict[str, Any]]:
    """
    Paket J1.5 Anchor-Lookahead (SSOT):
    Prüft, ob `next_step` einen Luft-/Kopfball-Kontakt erwartet (`aerial_duel`,
    `clearance_fail(head)`, `self_layoff(head)` oder `finish(header)`), und liefert
    exakte Kopf-Kontaktkoordinaten `(head_x, head_y)`, `landing_z > 0` und `contact_sec`,
    sodass eingehende Pässe/Flanken/Klärungen NIEMALS auf `z = 0` droppen und danach hochschweben!
    """
    if next_step is None or ctx is None:
        return None
    st_type = str(getattr(next_step, "step_type", "") or "").lower()
    bp = str(getattr(next_step, "body_part", None) or "head").lower()
    f_type = str(getattr(next_step, "finish_type", None) or "").lower()

    is_aerial_next = (
        st_type == "aerial_duel"
        or (st_type == "clearance_fail" and bp == "head")
        or (st_type == "self_layoff" and bp == "head")
        or (st_type == "finish" and f_type in ("header", "flying_header"))
    )
    if not is_aerial_next:
        return None

    ground_pos = _to_screen(getattr(next_step, "start_pos", None), ctx.pitch, default_ground_pos)
    target_pos = _to_screen(getattr(next_step, "target_pos", None), ctx.pitch, ground_pos)
    actor_name = str(getattr(next_step, "actor", "") or fallback_actor)

    v_ov = getattr(next_step, "view_override", None)
    if v_ov and v_ov not in ("auto", None, ""):
        view = str(v_ov)
    elif math.hypot(target_pos[0] - ground_pos[0], target_pos[1] - ground_pos[1]) > 5.0:
        view = _resolve_view_toward(ground_pos, target_pos, ctx, fallback="CAM_back" if ctx.is_front else "CAM_side_left")
    else:
        view = "CAM_back" if ctx.is_front else ("CAM_side_right" if ctx.is_away_goal else "CAM_side_left")

    contact_sec, _ = load_action_contact_timing(ctx.project_root, actor_name, "header", view)
    p_sc = get_player_scale(ground_pos[1], ctx.bg_ctx)
    anc_x, anc_y = get_action_contact_screen_offset("header", view, p_sc, ctx.project_root / "config" / "actions")

    # Sicherheits-Untergrenze für echte Kopfhöhe (~2.0-2.15m über Rasen, niemals nahe z=0)
    min_head_z = (95.0 if ctx.is_front else 42.0) * max(0.45, p_sc)
    landing_z = max(min_head_z, max(0.0, -float(anc_y)))
    eff_anc_y = -landing_z

    return {
        "ground_pos": ground_pos,
        "anc_x": round(float(anc_x), 2),
        "anc_y": round(float(eff_anc_y), 2),
        "contact_xy": (round(ground_pos[0] + float(anc_x), 2), round(ground_pos[1] + float(eff_anc_y), 2)),
        "landing_z": round(float(landing_z), 2),
        "contact_sec": round(float(contact_sec), 3),
        "view": view,
        "action_id": "header",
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
    do_bounce = bool(with_bounce and not is_aerial_target and arc_height_px >= 35.0 and dur >= 0.55)
    bounce_split = 0.78 if do_bounce else 1.0
    bounce_h = min(34.0, arc_height_px * 0.24) if do_bounce else 0.0

    n_steps = max(12, int(round(dur * 30.0)))
    pos_keys, scale_keys, rot_keys = [], [], []
    for i in range(n_steps + 1):
        u = i / float(n_steps)
        tk = round(t_start + dur * u, 4)
        gx = sx + (tx - sx) * u
        gy = start_ground_y + (end_gy - start_ground_y) * u

        if is_aerial_target:
            # Direkte Parabel von Start-Kopfhöhe (sy) zur Ziel-Kopfhöhe (ty = end_gy - end_landing_z)
            base_y = sy + (ty - sy) * u
            lift = 4.0 * arc_height_px * u * (1.0 - u)
            yk = base_y - lift
        elif u <= bounce_split:
            v = u / bounce_split
            base_y = sy + (end_gy - sy) * v
            lift = 4.0 * arc_height_px * v * (1.0 - v)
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
        eff_club = def_team or p_cfg.get("club_id") or "vfb_stuttgart"
        act_root = project_root / "assets" / "actions"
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
) -> Tuple[PlayStep, Optional[str], Tuple[float, float]]:
    """Wandelt eine J1-Primitive-Action aus `PlayerTrack.actions` in einen `PlayStep` um."""
    t_role = str(_get_val(tracks.get(cur_k), "team_role", "attack")).lower().strip()
    team_role_val = "defense" if t_role == "defense" else "attack"

    raw_target_actor = _get_val(act, "target_actor")
    next_k: Optional[str] = None
    if raw_target_actor:
        next_k = actor_lookup.get(str(raw_target_actor).lower()) or actor_lookup.get(raw_target_actor)

    if a_type == "clearance_fail":
        default_tgt = (cur_pos[cur_k][0] + 120.0, cur_pos[cur_k][1] - 40.0)
        if next_k and next_k in cur_pos:
            default_tgt = cur_pos[next_k]
        t_pos = _to_screen(_get_val(act, "target_pos"), pitch, default_tgt)
        step = PlayStep(
            step_type="clearance_fail",
            actor=p_actor,
            team_role=team_role_val,
            secondary_actor=actor_id_map.get(next_k) if next_k else None,
            body_part=_get_val(act, "body_part", "head"),
            arc_height=_get_val(act, "arc_height", None),
            view_override=_get_val(act, "view_override", "auto"),
            start_pos=cur_pos[cur_k],
            target_pos=t_pos,
        )
        return step, next_k, t_pos

    if a_type == "aerial_duel":
        raw_chal = _get_val(act, "challenger_id") or _get_val(act, "secondary_actor")
        chal_k = (actor_lookup.get(str(raw_chal).lower()) or actor_lookup.get(raw_chal)) if raw_chal else None
        chal_actor = actor_id_map.get(chal_k, raw_chal) if raw_chal else None
        default_tgt = (cur_pos[cur_k][0] - 110.0, cur_pos[cur_k][1])
        t_pos = _to_screen(_get_val(act, "target_pos"), pitch, default_tgt)
        self_follow = bool(_get_val(act, "self_follow", False))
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

    # Knackige gravitative Flugzeit (0.70 - 1.05 s für 4-8 m Kopfball-Klärung)
    dist_m = _dist_meters(contact_pos, target_pos, ctx)
    default_arc = (105.0 if body_part == "head" else 72.0) * max(0.6, min(1.2, p_sc))
    arc_h = float(step.arc_height) if step.arc_height is not None else round(default_arc, 1)
    if step.flight_dur is not None:
        flight_dur = float(step.flight_dur)
    else:
        flight_dur = round(max(0.70, min(1.05, 0.42 + dist_m / 11.5)), 3)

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

    t_arrival = float(state.current_time)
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

    if inc_aerial is not None:
        # Ball kommt bereits exakt auf Kopfhöhe bei t_arrival an -> 0 ms Lücke!
        t_contact = round(t_arrival, 3)
    else:
        t_contact = round(max(t_arrival, t_a_earliest + act_contact_sec, t_c_earliest + chal_contact_sec), 3)

    t_a_start = round(max(0.0, t_contact - act_contact_sec), 3)
    t_c_start = round(max(0.0, t_contact - chal_contact_sec), 3)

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

    dist_m = _dist_meters(start_pos, target_pos, ctx)
    t_after_act = round(t_act_start + act_dur, 3)
    min_run_dur = round(max(0.42, dist_m / MAX_FOLLOW_SPEED_MPS), 3)
    target_flight = round(max(0.72, min(1.15, 0.28 + dist_m / 6.0)), 3)
    flight_dur = round(max(target_flight, (t_after_act + min_run_dur) - t_contact), 3)

    default_arc = (60.0 if body_part == "head" else 28.0) * max(0.6, min(1.15, p_sc))
    arc_h = float(step.arc_height) if step.arc_height is not None else round(default_arc, 1)

    t_ball_end = _emit_parabolic_ball_arc(
        state=state,
        ctx=ctx,
        t_start=t_contact,
        flight_dur=flight_dur,
        start_xy=(ball_cx, ball_cy),
        start_ground_y=start_pos[1],
        target_xy=target_pos,
        arc_height_px=arc_h,
        with_bounce=(body_part == "head" or arc_h >= 40.0),
    )

    run_dur_eff = round(max(min_run_dur, t_ball_end - t_after_act), 3)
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
    state.current_time = round(t_after_act + run_dur_eff, 3)
    state.ball_carrier = actor
    state.last_passer_pos = start_pos
    state.last_passer_actor = actor
    state.direct_flank_finish = None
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
