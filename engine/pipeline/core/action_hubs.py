from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BRIDGE_MAP: Dict[Tuple[str, str], Tuple[str, float, int]] = {
    ("HUB_IDLE", "HUB_RUN"):      ("bind_idle_to_run",     round(8.0 / 30.0, 3),  8),
    ("HUB_RUN",  "HUB_IDLE"):     ("bind_run_to_idle",     round(8.0 / 30.0, 3),  8),
    ("HUB_GK_BALL", "HUB_GK"):    ("bind_gk_ball_to_idle", round(8.0 / 30.0, 3),  8),
}

# Actions that already perform an explicit hub transition and must not be wrapped by another HUB_IDLE<->HUB_RUN bridge
NATIVE_TRANSITION_ACTIONS = {
    "jog",
    "turn_to_run_l",
    "turn_to_run_r",
    "bind_idle_to_run",
    "bind_run_to_idle",
    "bind_gk_ball_to_idle",
}

FLEXIBLE_CARVE_ACTIONS = {
    "idle",
    "disappointed",
    "fast_run",
    "gk_idle",
    "gk_idle_ball",
}

# Act-2 Closeup-only Jubel-Animationen (strikt CAM_front, HUB_IDLE -> HUB_IDLE)
CLOSEUP_ONLY_CELEBRATION_ACTIONS = (
    "celebrate_salute",
    "celebrate_sweet",
    "celebrate_muskle",
    "celebrate_breakdance",
    "celebrate_boxing",
    "celebrate_bow",
    "silly_jump_celebrate",
    "celebrate_signature_siuu",
)

_HUB_CACHE: Dict[str, Tuple[Optional[str], Optional[str]]] = {}


def _load_hubs_from_disk() -> None:
    if _HUB_CACHE:
        return
    base_dir = Path(__file__).resolve().parents[3] / "config" / "actions"
    if not base_dir.exists():
        return
    for p in base_dir.rglob("*.json"):
        if "_archived" in p.parts:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            aid = str(data.get("action_id") or data.get("id") or data.get("action") or p.stem)
            hubs = data.get("hubs") or {}
            sh = hubs.get("start_hub")
            eh = hubs.get("end_hub")
            _HUB_CACHE[aid] = (sh, eh)
            _HUB_CACHE[p.stem] = (sh, eh)
        except Exception:
            pass

    # Register logical reverse/playback aliases (e.g. bind_run_to_idle -> reversed bind_idle_to_run)
    try:
        from .action_playback import load_playback_cfg
        pb_actions = (load_playback_cfg().get("actions") or {})
        for alias_id, cfg in pb_actions.items():
            if not isinstance(cfg, dict):
                continue
            src = str(cfg.get("source_action") or "").strip()
            if src and src in _HUB_CACHE and alias_id not in _HUB_CACHE:
                src_sh, src_eh = _HUB_CACHE[src]
                if cfg.get("reverse") or cfg.get("swap_anchors"):
                    _HUB_CACHE[alias_id] = (src_eh, src_sh)
                else:
                    _HUB_CACHE[alias_id] = (src_sh, src_eh)
    except Exception:
        pass


def get_action_hubs(action_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Returns (start_hub, end_hub) for the given action_id."""
    if not action_id:
        return None, None
    _load_hubs_from_disk()
    return _HUB_CACHE.get(action_id, (None, None))


def resolve_bridge_action(from_action_id: str, to_action_id: str) -> Optional[Tuple[str, float, int]]:
    """
    Checks if a bridge action (bind_*) is needed between `from_action_id` and `to_action_id`.
    Returns (bridge_action_id, duration_sec, frame_count) or None.
    """
    if not from_action_id or not to_action_id:
        return None
    if from_action_id in NATIVE_TRANSITION_ACTIONS or to_action_id in NATIVE_TRANSITION_ACTIONS:
        return None

    _, end_hub = get_action_hubs(from_action_id)
    start_hub, _ = get_action_hubs(to_action_id)
    if not end_hub or not start_hub or end_hub == start_hub:
        return None

    return BRIDGE_MAP.get((end_hub, start_hub))


def _split_routes_at_end(routes: List[Dict[str, Any]], orig_dur: float, keep_dur: float, bridge_dur: float) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits a simple 2-point relative route [0..orig_dur] into [0..keep_dur] and [0..bridge_dur]."""
    if not routes or orig_dur <= 1e-4:
        return [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": keep_dur, "x": 0.0, "y": 0.0}], [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": bridge_dur, "x": 0.0, "y": 0.0}]
    total_dx = float(routes[-1].get("x", 0.0))
    total_dy = float(routes[-1].get("y", 0.0))
    ratio = max(0.0, min(1.0, keep_dur / orig_dur))
    dx1 = round(total_dx * ratio, 2)
    dy1 = round(total_dy * ratio, 2)
    dx2 = round(total_dx - dx1, 2)
    dy2 = round(total_dy - dy1, 2)
    r1 = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(keep_dur, 3), "x": dx1, "y": dy1}]
    r2 = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(bridge_dur, 3), "x": dx2, "y": dy2}]
    return r1, r2


def _split_routes_at_start(routes: List[Dict[str, Any]], orig_dur: float, bridge_dur: float, rem_dur: float) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits a simple 2-point relative route [0..orig_dur] into [0..bridge_dur] and [0..rem_dur]."""
    if not routes or orig_dur <= 1e-4:
        return [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": bridge_dur, "x": 0.0, "y": 0.0}], [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem_dur, "x": 0.0, "y": 0.0}]
    total_dx = float(routes[-1].get("x", 0.0))
    total_dy = float(routes[-1].get("y", 0.0))
    ratio = max(0.0, min(1.0, bridge_dur / orig_dur))
    dx1 = round(total_dx * ratio, 2)
    dy1 = round(total_dy * ratio, 2)
    dx2 = round(total_dx - dx1, 2)
    dy2 = round(total_dy - dy1, 2)
    r_bridge = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(bridge_dur, 3), "x": dx1, "y": dy1}]
    r_rem = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(rem_dur, 3), "x": dx2, "y": dy2}]
    return r_bridge, r_rem


def insert_hub_bridges_into_actions(
    actions: List[Dict[str, Any]],
    is_goalkeeper: bool = False,
    default_view: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Scans sequential actions of a player entity and automatically inserts `bind_*` bridge actions
    when `act_prev.end_hub != act_next.start_hub`, carving the bridge duration from the adjacent
    flexible segment so all ball-contact timestamps (t_kick, t_pass, t_goal) remain 100% invariant.
    Strictly preserves the Keeper Freeze Rule at the end of GK saves.
    """
    if not actions or len(actions) < 2:
        return actions

    out: List[Dict[str, Any]] = [dict(actions[0])]

    for idx in range(1, len(actions)):
        act_prev = out[-1]
        act_next = dict(actions[idx])

        prev_id = str(act_prev.get("action_id") or "")
        next_id = str(act_next.get("action_id") or "")

        # Freeze Rule Guard: never alter or bridge into/out of a freeze segment (freeze: True or start_frame > 1)
        if (act_prev.get("freeze") or act_next.get("freeze") or
            (act_prev.get("start_frame") is not None and int(act_prev.get("start_frame")) > 1) or
            (act_next.get("start_frame") is not None and int(act_next.get("start_frame")) > 1)):
            out.append(act_next)
            continue

        # Dead-Ball Kick Guard: never inject bind_run_to_idle before free_kick_r / free_kick_l
        # so the run-up flows directly into the strike without braking to idle before t_kick.
        if next_id in ("free_kick_r", "free_kick_l"):
            out.append(act_next)
            continue

        # For Goalkeepers, only bridge between standing GK hubs (HUB_GK <-> HUB_GK_BALL), never after a dive
        if is_goalkeeper:
            _, prev_eh = get_action_hubs(prev_id)
            next_sh, _ = get_action_hubs(next_id)
            if prev_eh not in ("HUB_GK", "HUB_GK_BALL") or next_sh not in ("HUB_GK", "HUB_GK_BALL"):
                out.append(act_next)
                continue

        bridge_info = resolve_bridge_action(prev_id, next_id)
        if not bridge_info:
            out.append(act_next)
            continue

        bridge_id, b_dur, _ = bridge_info
        prev_dur = float(act_prev.get("duration_sec") or 0.0)
        next_dur = float(act_next.get("duration_sec") or 0.0)
        min_rem = 0.15

        can_carve_prev = (prev_id in FLEXIBLE_CARVE_ACTIONS and prev_dur >= (b_dur + min_rem) and len(act_prev.get("routes") or []) <= 2)

        # Strategy 1: Carve from the start of `act_next` if `act_next` is a flexible trailing state (e.g. idle, disappointed, gk_idle_ball)
        # Ausnahme: Für bind_run_to_idle gehört das Auslaufen zwingend zum vorherigen Lauf (act_prev),
        # damit der Spieler physikalisch abbremst und nicht auf der Stelle trittschnellt oder rutscht!
        if (
            not (bridge_id == "bind_run_to_idle" and can_carve_prev)
            and next_id in FLEXIBLE_CARVE_ACTIONS
            and next_dur >= (b_dur + min_rem)
            and len(act_next.get("routes") or []) <= 2
        ):
            rem_dur = round(next_dur - b_dur, 3)
            r_bridge, r_rem = _split_routes_at_start(act_next.get("routes") or [], next_dur, b_dur, rem_dur)
            bridge_view = act_next.get("view") or act_prev.get("view") or default_view
            bridge_act: Dict[str, Any] = {
                "action_id": bridge_id,
                "duration_sec": b_dur,
                "loop": False,
                "loop_allowed": False,
                "routes": r_bridge,
            }
            if bridge_view:
                bridge_act["view"] = bridge_view
            if act_next.get("view_override"):
                bridge_act["view_override"] = act_next["view_override"]
            if act_next.get("t_start") is not None:
                bridge_act["t_start"] = round(float(act_next["t_start"]), 3)
                act_next["t_start"] = round(float(act_next["t_start"]) + b_dur, 3)

            act_next["duration_sec"] = rem_dur
            act_next["routes"] = r_rem
            out.append(bridge_act)
            out.append(act_next)
            continue

        # Strategy 2: Carve from the end of `act_prev` if `act_prev` is a flexible leading state (e.g. idle -> fast_run / pass / shot)
        if prev_id in FLEXIBLE_CARVE_ACTIONS and prev_dur >= (b_dur + min_rem) and len(act_prev.get("routes") or []) <= 2:
            keep_dur = round(prev_dur - b_dur, 3)
            r_keep, r_bridge = _split_routes_at_end(act_prev.get("routes") or [], prev_dur, keep_dur, b_dur)
            bridge_view = act_prev.get("view") or act_next.get("view") or default_view
            act_prev["duration_sec"] = keep_dur
            act_prev["routes"] = r_keep

            bridge_act = {
                "action_id": bridge_id,
                "duration_sec": b_dur,
                "loop": False,
                "loop_allowed": False,
                "routes": r_bridge,
            }
            if bridge_view:
                bridge_act["view"] = bridge_view
            if act_prev.get("view_override"):
                bridge_act["view_override"] = act_prev["view_override"]
            if act_prev.get("t_start") is not None:
                bridge_act["t_start"] = round(float(act_prev["t_start"]) + keep_dur, 3)

            out.append(bridge_act)
            out.append(act_next)
            continue

        out.append(act_next)

    _apply_smooth_run_kinematics(out)
    return out


_RUN_CRUISE_ACTIONS = {"fast_run", "jog", "run", "dribble_run", "dribble_jog", "carry"}


def _apply_smooth_run_kinematics(actions: List[Dict[str, Any]]) -> None:
    """Replaces constant-velocity 2-keyframe routes across `bind_idle_to_run -> run -> bind_run_to_idle`
    chains with a C1-smooth Ease-In -> Cruise -> Ease-Out profile (>= 8 keyframes per segment)
    while preserving exact total (dx, dy) displacement (0.00 px drift).
    """
    n = len(actions)
    i = 0
    while i < n:
        aid = str(actions[i].get("action_id") or "")
        is_start_bridge = (aid == "bind_idle_to_run")
        is_run_core = (aid in _RUN_CRUISE_ACTIONS)
        if not (is_start_bridge or is_run_core):
            i += 1
            continue

        # Collect contiguous chain: optional bind_idle_to_run + 1 run_core + optional bind_run_to_idle
        chain_idxs: List[int] = []
        j = i
        if j < n and str(actions[j].get("action_id") or "") == "bind_idle_to_run":
            chain_idxs.append(j)
            j += 1
        if j < n and str(actions[j].get("action_id") or "") in _RUN_CRUISE_ACTIONS:
            chain_idxs.append(j)
            j += 1
        if j < n and str(actions[j].get("action_id") or "") == "bind_run_to_idle":
            chain_idxs.append(j)
            j += 1

        # Only smooth chains that actually have at least one bind bridge + a run core
        has_bridge = any(str(actions[k].get("action_id") or "") in ("bind_idle_to_run", "bind_run_to_idle") for k in chain_idxs)
        has_core = any(str(actions[k].get("action_id") or "") in _RUN_CRUISE_ACTIONS for k in chain_idxs)
        if not (has_bridge and has_core) or len(chain_idxs) < 2:
            i = max(i + 1, j)
            continue

        # Preserve any custom multi-keyframe routes (>2 keyframes) untouched
        if any(len(actions[k].get("routes") or []) > 2 for k in chain_idxs):
            i = j
            continue

        tot_dx = 0.0
        tot_dy = 0.0
        seg_durs: List[float] = []
        for k in chain_idxs:
            rs = actions[k].get("routes") or []
            if len(rs) >= 2:
                tot_dx += float(rs[-1].get("x", 0.0)) - float(rs[0].get("x", 0.0))
                tot_dy += float(rs[-1].get("y", 0.0)) - float(rs[0].get("y", 0.0))
            seg_durs.append(max(0.01, float(actions[k].get("duration_sec") or 0.0)))

        tot_dist = (tot_dx * tot_dx + tot_dy * tot_dy) ** 0.5
        if tot_dist < 20.0:
            i = j
            continue

        # Velocity profile (normalized to cruise = 1.0):
        # - bind_idle_to_run: v(u) = 0.20 + 0.80 * sin(u * pi / 2)   (avg = 0.20 + 0.80 * 2/pi ≈ 0.709)
        # - run_core:         v(u) = 1.00                            (avg = 1.000)
        # - bind_run_to_idle: v(u) = 0.15 + 0.85 * cos(u * pi / 2)   (avg = 0.15 + 0.85 * 2/pi ≈ 0.691)
        import math as _m

        def _seg_integral_base(seg_aid: str, u: float) -> float:
            if seg_aid == "bind_idle_to_run":
                return 0.20 * u + (0.80 * 2.0 / _m.pi) * (1.0 - _m.cos(u * _m.pi * 0.5))
            if seg_aid == "bind_run_to_idle":
                return 0.15 * u + (0.85 * 2.0 / _m.pi) * _m.sin(u * _m.pi * 0.5)
            return u

        tot_dur = sum(seg_durs)
        base_weights = [
            _seg_integral_base(str(actions[k].get("action_id") or ""), 1.0) * d
            for k, d in zip(chain_idxs, seg_durs)
        ]
        tot_weight_base = sum(base_weights)
        if tot_weight_base <= 1e-6 or tot_dur <= 1e-6:
            i = j
            continue

        # Bound cruise-peak inflation for short run cores (e.g. run_core < 0.25s between two 0.267s
        # bind bridges) by lifting the ramp velocity floor linearly toward 1.0 rather than clipping
        # speed, so total displacement and total duration remain 100% exact while peak <= 1.15x avg.
        max_peak_ratio = 1.15
        min_weight_needed = tot_dur / max_peak_ratio
        if tot_weight_base < min_weight_needed and (tot_dur - tot_weight_base) > 1e-6:
            ramp_floor_alpha = min(
                1.0,
                max(0.0, (min_weight_needed - tot_weight_base) / (tot_dur - tot_weight_base)),
            )
        else:
            ramp_floor_alpha = 0.0

        def _seg_integral(seg_aid: str, u: float) -> float:
            if ramp_floor_alpha <= 0.0:
                return _seg_integral_base(seg_aid, u)
            return (1.0 - ramp_floor_alpha) * _seg_integral_base(seg_aid, u) + ramp_floor_alpha * u

        seg_weights = [
            _seg_integral(str(actions[k].get("action_id") or ""), 1.0) * d
            for k, d in zip(chain_idxs, seg_durs)
        ]
        tot_weight = sum(seg_weights)
        if tot_weight <= 1e-6:
            i = j
            continue

        acc_dx = 0.0
        acc_dy = 0.0
        for idx_pos, (k, d, w) in enumerate(zip(chain_idxs, seg_durs, seg_weights)):
            seg_aid = str(actions[k].get("action_id") or "")
            if idx_pos == len(chain_idxs) - 1:
                seg_dx = round(tot_dx - acc_dx, 2)
                seg_dy = round(tot_dy - acc_dy, 2)
            else:
                frac = w / tot_weight
                seg_dx = round(tot_dx * frac, 2)
                seg_dy = round(tot_dy * frac, 2)
                acc_dx += seg_dx
                acc_dy += seg_dy

            n_kf = max(7, min(14, int(round(d * 24.0))))
            w_end = _seg_integral(seg_aid, 1.0)
            new_routes = []
            for s_i in range(n_kf + 1):
                u = s_i / float(n_kf)
                p = (_seg_integral(seg_aid, u) / w_end) if w_end > 1e-9 else u
                new_routes.append({
                    "t": round(d * u, 3),
                    "x": round(seg_dx * p, 2),
                    "y": round(seg_dy * p, 2),
                })
            new_routes[0] = {"t": 0.0, "x": 0.0, "y": 0.0}
            new_routes[-1] = {"t": round(d, 3), "x": seg_dx, "y": seg_dy}
            actions[k]["routes"] = new_routes

        i = j


def insert_hub_bridges_into_timeline(tl: Dict[str, Any]) -> Dict[str, Any]:
    """Applies automatic Hub bridge insertion across all player entities in a timeline."""
    for ent in tl.get("entities", []):
        if ent.get("entity_type") != "player":
            continue
        eid = str(ent.get("entity_id") or "")
        actions = ent.get("actions")
        kit_l = str(ent.get("kit_id") or "").lower()
        role_l = str(ent.get("role") or "").lower()
        has_gk_act = isinstance(actions, list) and any(
            str(a.get("action_id") or "").lower().startswith("gk_")
            for a in actions
            if isinstance(a, dict)
        )
        is_gk = (
            eid == "player_gk"
            or role_l in ("gk", "keeper", "goalkeeper")
            or kit_l.startswith("gk")
            or has_gk_act
        )
        if isinstance(actions, list) and len(actions) >= 2:
            ent["actions"] = insert_hub_bridges_into_actions(
                actions,
                is_goalkeeper=is_gk,
                default_view=ent.get("view"),
            )
    return tl
