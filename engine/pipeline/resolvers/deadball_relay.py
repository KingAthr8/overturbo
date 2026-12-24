"""Shared deadball helpers for 2-contact relay touches, corner cross curve, and miss outcomes.

Used by both `corner_timeline.py` and `freekick_timeline.py` to avoid copy-paste drift.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from pipeline.core.common import Z_SHOOTER
from pipeline.core.vector_math import resolve_actor_view_from_vectors
from pipeline.playbook_helpers import get_action_contact_screen_offset
from pipeline.physics.player_physics import get_player_scale, load_player_config


def resolve_corner_cross_curve(
    cross_curve: str,
    corner_side: str,
    kicker_foot: str,
    is_front: bool,
    is_away_goal: bool,
    base_zenith_px: float,
) -> Dict[str, Any]:
    """Resolve `auto`/`inswinger`/`outswinger`/`flat` into `(eff_curve, curve_px, zenith_px, auto_curve)`.

    Parity:
    - `auto`: left corner + right foot (or right corner + left foot) => `inswinger`, else `outswinger`.
    - `front_view`: left corner bows `+X` for inswinger, `-X` for outswinger; right corner mirrored.
    - `side_view`: home goal is at `-X` (left), away goal is at `+X` (right);
      inswinger bends toward the goal (`-X` home / `+X` away), outswinger bends away from goal.
    - `flat`: 55% zenith and 0 lateral curve (`auto_curve=False`).
    """
    raw = str(cross_curve or "auto").strip().lower()
    side = str(corner_side or "left").strip().lower()
    foot = str(kicker_foot or "r").strip().lower()
    is_right_foot = foot in ("r", "right")

    if raw == "auto":
        eff = "inswinger" if ((side == "left" and is_right_foot) or (side == "right" and not is_right_foot)) else "outswinger"
    elif raw in ("inswinger", "outswinger", "flat"):
        eff = raw
    else:
        eff = "inswinger"

    if eff == "flat":
        return {
            "eff_curve": "flat",
            "curve_px": 0.0,
            "zenith_px": round(float(base_zenith_px) * 0.55, 1),
            "auto_curve": False,
        }

    mag = 55.0
    if is_front:
        in_sign = 1.0 if side == "left" else -1.0
    else:
        # side_view: home goal is on the left (-X), away goal is on the right (+X)
        in_sign = 1.0 if is_away_goal else -1.0

    curve_px = round(mag * in_sign if eff == "inswinger" else -mag * in_sign, 1)
    return {
        "eff_curve": eff,
        "curve_px": curve_px,
        "zenith_px": round(float(base_zenith_px), 1),
        "auto_curve": False,
    }


def resolve_deadball_relay_touch(
    raw_relay: Any,
    *,
    playbook: Any,
    pitch: Any,
    bg_ctx: Dict[str, Any],
    view_id: str,
    is_front: bool,
    is_away_goal: bool,
    kicker_lx: float,
    kicker_ly: float,
    header_lx: float,
    header_ly: float,
    px_target_x: float,
    px_target_y: float,
    striker_view: str,
    t_kick: float,
    fps: float,
    get_action_timing: Any,
    actions_dir: Path,
    project_root: Path,
    default_near_post_ly: float,
) -> Dict[str, Any]:
    """Compute geometry, actor, action, and timing for a 1st-post -> 2nd-post relay touch."""
    relay_cfg = raw_relay.model_dump() if hasattr(raw_relay, "model_dump") else dict(raw_relay)
    is_pos_x_goal = (not is_front) and is_away_goal

    _r_pos = relay_cfg.get("pos")
    if isinstance(_r_pos, dict) and "x" in _r_pos and "y" in _r_pos:
        _rx, _ry = float(_r_pos["x"]), float(_r_pos["y"])
        if abs(_rx) <= 60.0 and abs(_ry) <= 40.0:
            if is_front and is_away_goal and _rx > 0.0:
                relay_lx, relay_ly = -_rx, -_ry
            else:
                relay_lx, relay_ly = _rx, _ry
        else:
            relay_lx, relay_ly = pitch.screen_to_logical(_rx, _ry)
    else:
        # Auto-Default: klares 1.->2.-Pfosten-Spacing (~3.5m in X, >= 5.0m seitlich in Y),
        # home/away-symmetrisch und nie näher am Tor als der Vollstrecker -> gut lesbare Ablage!
        if is_pos_x_goal:
            relay_lx = round(min(45.5, max(35.0, header_lx - 3.5)), 2)
        else:
            relay_lx = round(max(-45.5, min(-35.0, header_lx + 3.5)), 2)
        _lat_sign = 1.0 if default_near_post_ly >= 0.0 else -1.0
        _cand_ly = default_near_post_ly
        if abs(_cand_ly - header_ly) < 5.0:
            _cand_ly = header_ly + _lat_sign * 5.5
        relay_ly = round(max(-16.0, min(16.0, _cand_ly)), 2)

    relay_px_x, relay_px_y = pitch.logical_to_screen(relay_lx, relay_ly)
    _r_act_kind = str(relay_cfg.get("action") or "header").strip().lower()
    _r_foot = str(relay_cfg.get("foot") or "auto").strip().lower()
    _r_left = _r_foot in ("left", "l")
    if _r_act_kind == "volley":
        relay_action = "volley_l" if _r_left else "volley_r"
    elif _r_act_kind == "pass":
        relay_action = "pass_l" if _r_left else "pass_r"
    else:
        relay_action = "header"

    relay_contact_offset, relay_act_dur = get_action_timing(relay_action, 0.633, 1.167)
    if relay_action == "header":
        relay_contact_offset = round(max(0.10, relay_contact_offset - (2.0 / fps)), 3)

    _excl_relay = {
        str(getattr(playbook.cast, "kicker", "") or "").strip().lower(),
        str(getattr(playbook.cast, "shooter", "") or "").strip().lower(),
        str(getattr(playbook.cast, "striker", "") or "").strip().lower(),
    }
    relay_actor_id = str(relay_cfg.get("actor") or "").strip()
    if not relay_actor_id or relay_actor_id.lower() in _excl_relay:
        _atk_c = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "")
        _c_json = project_root / "config" / "clubs" / f"{_atk_c}.json"
        if _c_json.is_file():
            try:
                _cd = json.loads(_c_json.read_text(encoding="utf-8-sig"))
                _pool = (_cd.get("roster", {}).get("attackers", []) or []) + (_cd.get("roster", {}).get("field_players", []) or [])
                for _cand in _pool:
                    if str(_cand).strip().lower() not in _excl_relay:
                        relay_actor_id = str(_cand)
                        break
            except Exception:
                pass
    if not relay_actor_id:
        relay_actor_id = str(getattr(playbook.cast, "striker", None) or "default_germany")

    _r_cfg_p = load_player_config(relay_actor_id, project_root)
    relay_scale = get_player_scale(relay_px_y, bg_ctx, player_cfg=_r_cfg_p)
    relay_view = resolve_actor_view_from_vectors(
        pos_start=(relay_px_x, relay_px_y),
        pos_end=(px_target_x, px_target_y),
        camera_view=view_id,
        coord_system="screen",
        fallback_view=striker_view,
        use_eight_way=True,
    )
    _r_dx_c, _r_dy_c = get_action_contact_screen_offset(
        action_id=relay_action,
        view_id=relay_view,
        p_scale=relay_scale,
        actions_dir=actions_dir,
    )
    if relay_action == "header":
        _min_rz = (95.0 if is_front else 46.0) * max(0.5, float(relay_scale))
        _r_dy_c = min(float(_r_dy_c), -_min_rz)
    elif relay_action in ("volley_l", "volley_r"):
        _min_rz = (48.0 if is_front else 22.0) * max(0.5, float(relay_scale))
        _r_dy_c = min(float(_r_dy_c), -_min_rz)
    else:
        _r_dy_c = 0.0

    relay_contact_x = round(relay_px_x, 2)
    relay_contact_y = round(relay_px_y + _r_dy_c, 2)
    relay_arr_x = round(relay_px_x - _r_dx_c, 1)
    relay_arr_y = round(relay_px_y, 1)
    relay_start_z_px = round(abs(_r_dy_c), 2)

    _r_dist_k = math.hypot(relay_lx - kicker_lx, relay_ly - kicker_ly)
    relay_flight_dur = round(max(0.70, min(1.35, _r_dist_k / 24.0)), 3)
    _r_dist_s = math.hypot(header_lx - relay_lx, header_ly - relay_ly)
    _r_custom_f = relay_cfg.get("flight_to_striker_sec")
    relay_to_striker_dur = (
        round(max(0.28, min(1.20, float(_r_custom_f))), 3)
        if _r_custom_f is not None
        else round(max(0.38, min(0.85, _r_dist_s / 13.5)), 3)
    )
    t_relay_contact = round(t_kick + relay_flight_dur, 3)
    t_header_contact = round(t_relay_contact + relay_to_striker_dur, 3)

    _r_zen_m = 0.0 if _r_act_kind == "pass" else max(0.0, float(relay_cfg.get("zenith_m", 0.85)))
    relay_zenith_px = round(_r_zen_m * (52.0 if is_front else 26.0) * max(0.5, float(relay_scale)), 1)

    return {
        "relay_lx": relay_lx,
        "relay_ly": relay_ly,
        "relay_px_x": relay_px_x,
        "relay_px_y": relay_px_y,
        "relay_contact_x": relay_contact_x,
        "relay_contact_y": relay_contact_y,
        "relay_arr_x": relay_arr_x,
        "relay_arr_y": relay_arr_y,
        "relay_start_z_px": relay_start_z_px,
        "relay_zenith_px": relay_zenith_px,
        "relay_action": relay_action,
        "relay_view": relay_view,
        "relay_contact_offset": relay_contact_offset,
        "relay_act_dur": relay_act_dur,
        "relay_scale": relay_scale,
        "relay_actor_id": relay_actor_id,
        "relay_flight_dur": relay_flight_dur,
        "relay_to_striker_dur": relay_to_striker_dur,
        "t_relay_contact": t_relay_contact,
        "t_header_contact": t_header_contact,
    }


def build_deadball_relay_entity(
    relay_info: Dict[str, Any],
    *,
    playbook: Any,
    pitch: Any,
    bg_ctx: Dict[str, Any],
    view_id: str,
    is_front: bool,
    is_away_goal: bool,
    atk_kit_id: str,
    total_duration: float,
    fps: float,
    project_root: Path,
) -> Dict[str, Any]:
    """Build the `player_relay` entity dict (`idle -> run-in -> relay_action -> idle`)."""
    is_pos_x_goal = (not is_front) and is_away_goal
    relay_lx = relay_info["relay_lx"]
    relay_ly = relay_info["relay_ly"]
    relay_arr_x = relay_info["relay_arr_x"]
    relay_arr_y = relay_info["relay_arr_y"]
    relay_action = relay_info["relay_action"]
    relay_view = relay_info["relay_view"]
    relay_contact_offset = relay_info["relay_contact_offset"]
    relay_act_dur = relay_info["relay_act_dur"]
    relay_actor_id = relay_info["relay_actor_id"]
    t_relay_contact = relay_info["t_relay_contact"]

    _r_act_start = round(max(0.0, t_relay_contact - relay_contact_offset), 3)
    _r_spawn_lx = relay_lx + (-3.2 if is_pos_x_goal else 3.2)
    _r_spawn_x, _r_spawn_y = pitch.logical_to_screen(_r_spawn_lx, relay_ly)
    _r_spawn_x, _r_spawn_y = round(float(_r_spawn_x), 1), round(float(_r_spawn_y), 1)
    _r_dx = round(relay_arr_x - _r_spawn_x, 1)
    _r_dy = round(relay_arr_y - _r_spawn_y, 1)
    _r_actions = []

    if _r_act_start > 0.35 and math.hypot(_r_dx, _r_dy) >= 12.0:
        _r_eff_run = round(min(0.65, max(0.30, _r_act_start * 0.5)), 3)
        _r_pre_idle = round(max(0.0, _r_act_start - _r_eff_run), 3)
        _r_run_view = resolve_actor_view_from_vectors(
            (0.0, 0.0), (_r_dx, _r_dy), camera_view=view_id,
            fallback_view=relay_view, coord_system="screen", use_eight_way=True,
        )
        if _r_pre_idle > 0.01:
            _r_actions.append({
                "action_id": "idle",
                "view": relay_view,
                "duration_sec": _r_pre_idle,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _r_pre_idle, "x": 0.0, "y": 0.0}],
            })
        _r_actions.append({
            "action_id": "jog" if math.hypot(_r_dx, _r_dy) < 120.0 else "fast_run",
            "view": _r_run_view,
            "duration_sec": _r_eff_run,
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _r_eff_run, "x": _r_dx, "y": _r_dy}],
        })
    else:
        _r_spawn_x, _r_spawn_y = relay_arr_x, relay_arr_y
        if _r_act_start > 0.01:
            _r_actions.append({
                "action_id": "idle",
                "view": relay_view,
                "duration_sec": _r_act_start,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _r_act_start, "x": 0.0, "y": 0.0}],
            })

    _r_actions.append({
        "action_id": relay_action,
        "view": relay_view,
        "duration_sec": round(relay_act_dur, 3),
        "loop_allowed": False,
        "events": [{"event_id": "kick_contact", "frame": int(round(relay_contact_offset * fps))}],
        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(relay_act_dur, 3), "x": 0.0, "y": 0.0}],
    })
    _r_post_idle = round(max(0.5, total_duration - (_r_act_start + relay_act_dur)), 3)
    _r_actions.append({
        "action_id": "idle",
        "view": relay_view,
        "duration_sec": _r_post_idle,
        "loop_allowed": True,
        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _r_post_idle, "x": 0.0, "y": 0.0}],
    })

    _post_ys = [float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0]
    return {
        "entity_id": "player_relay",
        "entity_type": "player",
        "player_id": relay_actor_id,
        "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
        "kit_id": atk_kit_id,
        "view": relay_view,
        "spawn_offset": {"x": _r_spawn_x, "y": _r_spawn_y},
        "scale_mul": get_player_scale(_r_spawn_y, bg_ctx, player_cfg=load_player_config(relay_actor_id, project_root)),
        "t_offset": 0.0,
        "use_projection_scale": True,
        "z_index": Z_SHOOTER if is_front else round((1500.0 if float(_r_spawn_y) < min(_post_ys) else 3200.0) + float(_r_spawn_y) * 0.1, 2),
        "actions": _r_actions,
    }


def apply_deadball_miss_outcome(
    outcome: Optional[str],
    bt: Dict[str, Any],
    goal_targets: Dict[str, Any],
    *,
    is_front: bool,
    is_away_goal: bool,
) -> Tuple[float, float, bool]:
    """Adjust `(ball_tx, ball_ty)` outside the goal frame for `miss_wide` / `miss_over`.

    Returns `(ball_tx, ball_ty, is_miss)`.
    """
    out_norm = str(outcome or "").strip().lower()
    ball_tx = float(bt["ball_tx"])
    ball_ty = float(bt["ball_ty"])
    if out_norm not in ("miss_wide", "miss_over"):
        return ball_tx, ball_ty, False

    lp = goal_targets.get("left_post_goalline", {})
    rp = goal_targets.get("right_post_goalline", {})
    lc = goal_targets.get("left_crossbar", {})
    rc = goal_targets.get("right_crossbar", {})

    if out_norm == "miss_over":
        cb_ys = [float(d["y"]) for d in (lc, rc) if "y" in d]
        cb_y = min(cb_ys) if cb_ys else (565.0 if is_front else 670.0)
        ball_ty = round(cb_y - (48.0 if is_front else 28.0), 1)
    else:  # miss_wide
        post_xs = [float(d["x"]) for d in (lp, rp) if "x" in d]
        if len(post_xs) == 2:
            min_x, max_x = min(post_xs), max(post_xs)
            mid_x = 0.5 * (min_x + max_x)
            margin = 65.0 if is_front else 32.0
            if ball_tx <= mid_x:
                ball_tx = round(min_x - margin, 1)
            else:
                ball_tx = round(max_x + margin, 1)
        else:
            margin = 65.0 if is_front else 32.0
            ball_tx = round(ball_tx + (margin if is_away_goal else -margin), 1)

    bt["ball_tx"] = ball_tx
    bt["ball_ty"] = ball_ty
    return ball_tx, ball_ty, True
