"""Deterministic defensive chain behavior models (Layer 3 — Restverteidigung).

Layer 1/2 active duels and explicit 1v1 matchups are owned by `player_tracks`
and `defender_matchup.py`. This module generates the remaining defensive block
("Restverteidigung") using one of five deterministic, ball-oriented models:
  - "none": no automatic defensive chain
  - "compact_back4": ball-oriented 4-man backline with defensive sickle (Abwehrsichel)
  - "low_block": compact 4+1 penalty-box block around 16-18 m (front_view: 7.2 m)
  - "high_press_recovery": high line (35-40 m; front_view: 14.5 m) with recovery sprints
  - "corner_box_defense": 6-7 staggered zonal/box defenders (2.6 m..15.2 m, box edges 13.8/15.2 m)
"""
from __future__ import annotations

import math
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from pipeline.resolvers.defender_matchup import (
    MAX_FAST_RUN_SPEED_MPS,
    MAX_JOCKEY_SPEED_MPS,
    load_club_defense_roster_and_heights,
)

VALID_DEFENSE_BEHAVIOR_MODELS = (
    "none",
    "compact_back4",
    "low_block",
    "high_press_recovery",
    "corner_box_defense",
)

_FORBIDDEN_AUTONOMOUS_ACTIONS = frozenset({
    "tackle", "slide_tackle", "clean_tackle", "get_tackled",
})

DEFENSE_MICRO_MOVE_DEADZONE_M: float = 0.90
DEFENSE_REACTION_MIN_SEC: float = 0.08
DEFENSE_REACTION_MAX_SEC: float = 0.38
DEFENSE_SAMPLE_DT_SEC: float = 0.30


def _player_unit_seed(key: str) -> float:
    """Deterministic [0.0, 1.0] pseudo-random float derived from `key` (player_id / entity_id)."""
    return (zlib.crc32(str(key or "").encode("utf-8")) & 0xFFFF) / 65535.0

_CORNER_AERIAL_PRIORITY_ROLES = frozenset({
    "six_yard_center",
    "pen_spot_near",
    "pen_spot_far",
    "far_post",
})


def normalize_defense_behavior_model(value: Any, default: str = "compact_back4") -> str:
    if value is None:
        return default
    raw = str(value).strip().lower()
    if raw in VALID_DEFENSE_BEHAVIOR_MODELS:
        return raw
    return default


def clamp_defense_line_offset(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(max(-4.0, min(4.0, v)), 2)


def _kf_ground_y(kf: dict[str, Any]) -> float:
    gy = kf.get("ground_y")
    return float(gy if gy is not None else kf["y"])


def _sample_ball_logical(
    ball_keyframes: list[dict[str, Any]],
    pitch: Any,
    t_query: float,
) -> tuple[float, float]:
    if not ball_keyframes:
        return 0.0, 0.0
    if t_query <= float(ball_keyframes[0].get("t", 0.0)):
        sx, sy = float(ball_keyframes[0]["x"]), _kf_ground_y(ball_keyframes[0])
    elif t_query >= float(ball_keyframes[-1].get("t", 0.0)):
        sx, sy = float(ball_keyframes[-1]["x"]), _kf_ground_y(ball_keyframes[-1])
    else:
        sx, sy = float(ball_keyframes[0]["x"]), _kf_ground_y(ball_keyframes[0])
        for a, b in zip(ball_keyframes, ball_keyframes[1:]):
            t0, t1 = float(a.get("t", 0.0)), float(b.get("t", 0.0))
            if t0 <= t_query <= t1:
                u = (t_query - t0) / max(1e-6, t1 - t0)
                sx = float(a["x"]) + u * (float(b["x"]) - float(a["x"]))
                ay, by = _kf_ground_y(a), _kf_ground_y(b)
                sy = ay + u * (by - ay)
                break
    lx, ly = pitch.screen_to_logical(sx, sy)
    return float(lx), float(ly)


_OCTANTS_CW = (
    "CAM_back",
    "CAM_back_right",
    "CAM_side_right",
    "CAM_front_right",
    "CAM_front",
    "CAM_front_left",
    "CAM_side_left",
    "CAM_back_left",
)


def _sample_ball_screen(
    ball_keyframes: list[dict[str, Any]],
    t_query: float,
) -> tuple[float, float] | None:
    if not ball_keyframes:
        return None
    if t_query <= float(ball_keyframes[0].get("t", 0.0)):
        return float(ball_keyframes[0]["x"]), _kf_ground_y(ball_keyframes[0])
    if t_query >= float(ball_keyframes[-1].get("t", 0.0)):
        return float(ball_keyframes[-1]["x"]), _kf_ground_y(ball_keyframes[-1])
    for a, b in zip(ball_keyframes, ball_keyframes[1:]):
        t0, t1 = float(a.get("t", 0.0)), float(b.get("t", 0.0))
        if t0 <= t_query <= t1:
            u = (t_query - t0) / max(1e-6, t1 - t0)
            ay, by = _kf_ground_y(a), _kf_ground_y(b)
            return (
                float(a["x"]) + u * (float(b["x"]) - float(a["x"])),
                ay + u * (by - ay),
            )
    return float(ball_keyframes[0]["x"]), _kf_ground_y(ball_keyframes[0])


def _pick_8way_cam_view(dx_scr: float, dy_scr: float, fallback: str) -> str:
    if math.hypot(dx_scr, dy_scr) < 8.0:
        return fallback
    angle_deg = math.degrees(math.atan2(dx_scr, -dy_scr))
    oct_idx = int(round(angle_deg / 45.0)) % 8
    return _OCTANTS_CW[oct_idx]


def _pick_cam_view(dx_scr: float, dy_scr: float, is_front: bool, fallback: str) -> str:
    if math.hypot(dx_scr, dy_scr) < 8.0:
        return fallback
    if is_front:
        if abs(dx_scr) > abs(dy_scr) * 1.4:
            return "CAM_side_right" if dx_scr > 0 else "CAM_side_left"
        return "CAM_front" if dy_scr >= 0 else "CAM_back"
    if abs(dx_scr) >= abs(dy_scr):
        return "CAM_side_right" if dx_scr > 0 else "CAM_side_left"
    return "CAM_front" if dy_scr >= 0 else "CAM_back"


def _sort_candidates_by_roster(
    candidate_pool: list[str],
    blocked: set[str],
    defending_club: str,
    project_root: Optional[Path] = None,
) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """Sorts available candidates deterministically: `squad.defense` > `midfield` > `attack` > rest."""
    _, line_prio, height_map = load_club_defense_roster_and_heights(
        defending_club, project_root=project_root
    )
    raw_avail: list[str] = []
    for p in candidate_pool:
        pid = str(p).strip().lower()
        if pid and pid not in blocked and pid not in raw_avail:
            raw_avail.append(pid)
    indexed = list(enumerate(raw_avail))
    indexed.sort(key=lambda item: (line_prio.get(item[1], 3), item[0]))
    return [pid for _, pid in indexed], height_map, line_prio


def _assign_corner_players_by_height(
    chosen_players: list[str],
    role_names: list[str],
    height_map: dict[str, int],
    line_prio: Optional[dict[str, int]] = None,
) -> list[str]:
    """Assigns tallest `squad.defense` players first to aerial priority slots (`six_yard_center`, `pen_spot_*`, `far_post`)."""
    if len(chosen_players) <= 1:
        return list(chosen_players)
    lp = line_prio or {}
    ranked = sorted(
        enumerate(chosen_players),
        key=lambda item: (lp.get(item[1], 3), -height_map.get(item[1], 180), item[0]),
    )
    tall_queue = [pid for _, pid in ranked]
    aerial_order = ("six_yard_center", "pen_spot_near", "pen_spot_far", "far_post")
    aerial_indices = [
        i for role in aerial_order
        for i, r in enumerate(role_names[:len(chosen_players)])
        if r == role
    ]
    other_indices = [i for i in range(len(chosen_players)) if i not in aerial_indices]
    assigned = [""] * len(chosen_players)
    cursor = 0
    for slot_i in aerial_indices:
        assigned[slot_i] = tall_queue[cursor]
        cursor += 1
    for slot_i in other_indices:
        assigned[slot_i] = tall_queue[cursor]
        cursor += 1
    return assigned


def _nudge_away_from_attackers(
    lx: float,
    ly: float,
    attacker_positions: Optional[list[tuple[float, float]]],
    effective_goal_x: float,
    outward_sign: float,
    min_clear_m: float = 1.40,
) -> tuple[float, float]:
    """Keeps a defender slot from spawning or sliding directly through known attacker positions."""
    if not attacker_positions:
        return lx, ly
    cx, cy = lx, ly
    for _ in range(3):
        moved = False
        for ax, ay in attacker_positions:
            d = math.hypot(cx - ax, cy - ay)
            if d < min_clear_m:
                if d > 1e-4:
                    ux, uy = (cx - ax) / d, (cy - ay) / d
                else:
                    # Prefer goal-side separation
                    ux, uy = -outward_sign * 0.8, 0.6
                push = min_clear_m + 0.15
                cx = ax + ux * push
                cy = max(-31.0, min(31.0, ay + uy * push))
                if abs(cx - effective_goal_x) < 3.0:
                    cx = effective_goal_x + outward_sign * 3.0
                moved = True
                break
        if not moved:
            break
    return round(cx, 2), round(cy, 2)


def _build_multipoint_world_path(
    *,
    t_start: float,
    t_end: float,
    start_lx: float,
    start_ly: float,
    target_fn: Callable[[float], tuple[float, float]],
    max_speed_mps: float,
    dt: float = DEFENSE_SAMPLE_DT_SEC,
    attacker_positions: Optional[list[tuple[float, float]]] = None,
    effective_goal_x: float = -52.5,
    outward_sign: float = 1.0,
    min_clear_m: float = 1.35,
) -> tuple[list[tuple[float, float, float]], float]:
    """Samples target positions along `[t_start, t_end]` with speed capping & collinear simplification.

    Returns `(simplified_world_pts, total_world_path_length_m)` where each point is `(t, lx, ly)`.
    """
    span = max(0.05, float(t_end - t_start))
    n_steps = max(2, int(math.ceil(span / max(0.15, float(dt)))))
    raw_pts: list[tuple[float, float, float]] = [(round(t_start, 3), round(start_lx, 2), round(start_ly, 2))]
    cur_lx, cur_ly = start_lx, start_ly
    total_len = 0.0

    for step_i in range(1, n_steps + 1):
        tq = round(min(t_end, t_start + (span * step_i) / n_steps), 3)
        dt_seg = max(1e-3, tq - raw_pts[-1][0])
        des_lx, des_ly = target_fn(tq)
        if attacker_positions:
            des_lx, des_ly = _nudge_away_from_attackers(
                des_lx, des_ly, attacker_positions, effective_goal_x, outward_sign, min_clear_m=min_clear_m
            )
        step_d = math.hypot(des_lx - cur_lx, des_ly - cur_ly)
        max_step = max_speed_mps * dt_seg
        if step_d > max_step and step_d > 1e-4:
            u = max_step / step_d
            nxt_lx = round(cur_lx + (des_lx - cur_lx) * u, 2)
            nxt_ly = round(cur_ly + (des_ly - cur_ly) * u, 2)
            total_len += max_step
        else:
            nxt_lx, nxt_ly = round(des_lx, 2), round(des_ly, 2)
            total_len += step_d
        cur_lx, cur_ly = nxt_lx, nxt_ly
        raw_pts.append((tq, cur_lx, cur_ly))

    # Simplify nearly-collinear waypoints while preserving real direction changes (> 0.18 m)
    if len(raw_pts) <= 2:
        return raw_pts, round(total_len, 3)

    keep = {0, len(raw_pts) - 1}
    stack = [(0, len(raw_pts) - 1)]
    while stack:
        a_i, b_i = stack.pop()
        ta, xa, ya = raw_pts[a_i]
        tb, xb, yb = raw_pts[b_i]
        t_span = max(1e-6, tb - ta)
        worst_err, worst_i = 0.18, None
        for k in range(a_i + 1, b_i):
            tk, xk, yk = raw_pts[k]
            f = (tk - ta) / t_span
            ex = xa + f * (xb - xa)
            ey = ya + f * (yb - ya)
            err = math.hypot(xk - ex, yk - ey)
            if err > worst_err:
                worst_err, worst_i = err, k
        if worst_i is not None:
            keep.add(worst_i)
            stack.append((a_i, worst_i))
            stack.append((worst_i, b_i))

    simplified = [raw_pts[i] for i in sorted(keep)]
    return simplified, round(total_len, 3)


def _world_path_to_screen_routes(
    world_pts: list[tuple[float, float, float]],
    t_origin: float,
    sx0: float,
    sy0: float,
    pitch: Any,
    clamp_fn: Callable[[float, float], tuple[float, float]],
) -> tuple[list[dict[str, float]], float, float]:
    """Converts world `(t, lx, ly)` waypoints to relative screen `routes` anchored at `(sx0, sy0)`."""
    routes: list[dict[str, float]] = [{"t": 0.0, "x": 0.0, "y": 0.0}]
    end_sx, end_sy = sx0, sy0
    for (tq, plx, ply) in world_pts[1:]:
        psx, psy = clamp_fn(*pitch.logical_to_screen(plx, ply))
        routes.append({
            "t": round(max(0.0, tq - t_origin), 3),
            "x": round(psx - sx0, 2),
            "y": round(psy - sy0, 2),
        })
        end_sx, end_sy = psx, psy
    return routes, round(end_sx, 2), round(end_sy, 2)


def build_corner_defense_entities(
    *,
    line_offset_m: float,
    pitch: Any,
    ball_keyframes: list[dict[str, Any]],
    duration_sec: float,
    defending_club: str,
    defending_kit: str,
    used_player_ids: Iterable[str],
    candidate_pool: list[str],
    goal_x: float = -52.5,
    is_front: bool = True,
    view_id: str = "front_view",
    shot_corridor_world: tuple[tuple[float, float], tuple[float, float]] | None = None,
    t_kick: float = 0.0,
    t_goal: float | None = None,
    corner_side: str | None = None,
    attacker_positions: list[tuple[float, float]] | None = None,
    matchup_positions: list[tuple[float, float]] | None = None,
    project_root: Optional[Path] = None,
    set_piece_type: str = "corner",
    max_defenders: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Decoupled Set-Piece Zonal Defense Builder (staggered box defenders, NO back4 line!).

    Supports `set_piece_type`:
      - "corner" (default): 7 staggered slots (`near_post` .. `box_edge_center`)
      - "freekick_cross": 6 staggered box/offside-line slots (no `near_post` at 2.6 m, 9.15 m ball clearance)
      - "freekick_direct": 4 lean rebound/edge slots (wall stays exclusively with `deadball_wall.py`)
    """
    offset_m = clamp_defense_line_offset(line_offset_m)
    dur = max(1.0, float(duration_sec or 4.0))
    if is_front:
        try:
            g_lx, _ = pitch.screen_to_logical(1280.0, 706.0)
            effective_goal_x = float(g_lx)
        except Exception:
            effective_goal_x = -52.5
    else:
        effective_goal_x = float(goal_x)
    outward_sign = 1.0 if effective_goal_x < 0 else -1.0

    blocked = {str(p).strip().lower() for p in used_player_ids if p}
    available, height_map, line_prio = _sort_candidates_by_roster(
        candidate_pool, blocked, defending_club, project_root=project_root
    )
    if not available:
        return []

    # Chirality SSOT (pitch.py): attacking goal at +52.5 (side_view:away) has attacker's right at +ly,
    # while attacking goal at -52.5 (front_view & side_view:home) has attacker's right at -ly.
    right_ly_sign = 1.0 if effective_goal_x > 0.0 else -1.0

    b0_scr = _sample_ball_screen(ball_keyframes, 0.0)
    if corner_side in ("left", "right"):
        eff_corner_side = corner_side
    elif b0_scr is not None:
        if is_front:
            eff_corner_side = "right" if b0_scr[0] >= 1280.0 else "left"
        else:
            _, b0_ly_tmp = _sample_ball_logical(ball_keyframes, pitch, 0.0)
            eff_corner_side = "right" if (b0_ly_tmp * right_ly_sign) >= 0.0 else "left"
    else:
        eff_corner_side = "left"
    side_sign = right_ly_sign if eff_corner_side == "right" else -right_ly_sign

    t_kick_clamped = max(0.0, min(dur - 0.25, float(t_kick or 0.0)))
    t_goal_clamped = (
        max(0.25, min(dur, float(t_goal)))
        if (t_goal is not None and float(t_goal) > 0.0)
        else None
    )
    t_active_end = (
        t_goal_clamped
        if (t_goal_clamped is not None and t_goal_clamped > t_kick_clamped + 0.15)
        else dur
    )

    # (role, depth_m, lateral_m, reaction_delay_s, depth_shift_gain, lat_shift_gain, max_shift_m)
    sp_type = str(set_piece_type or "corner").strip().lower()
    if sp_type == "freekick_cross":
        # Hold the offside line relative to deepest striker, strictly goal-side of the ball
        _fk_offside_d = 14.5
        if attacker_positions:
            _att_depths = [abs(ax - effective_goal_x) for ax, _ in attacker_positions if abs(ax - effective_goal_x) <= 42.0]
            if _att_depths:
                _fk_offside_d = max(8.5, min(28.0, min(_att_depths) - 0.35))
        if ball_keyframes:
            _b0_lx_c, _ = _sample_ball_logical(ball_keyframes, pitch, 0.0)
            _fk_ball_d = abs(_b0_lx_c - effective_goal_x)
            _fk_offside_d = min(_fk_offside_d, max(8.5, _fk_ball_d - 0.8))
        corner_roles: list[tuple[str, float, float, float, float, float, float]] = [
            ("six_yard_center", _fk_offside_d,       -side_sign * 2.2,  0.08, 0.35, 0.22, 4.5),
            ("far_post",        _fk_offside_d + 0.1, -side_sign * 5.2,  0.12, 0.35, 0.20, 4.5),
            ("pen_spot_near",   _fk_offside_d + 0.2, -side_sign * 8.2,  0.08, 0.35, 0.22, 4.5),
            ("pen_spot_far",    _fk_offside_d + 0.3, -side_sign * 11.4, 0.16, 0.30, 0.20, 4.0),
            ("box_edge_near",   _fk_offside_d + 0.4, -side_sign * 14.6, 0.10, 0.28, 0.24, 3.5),
            ("box_edge_center", _fk_offside_d + 0.5,  side_sign * 17.6, 0.20, 0.25, 0.20, 3.0),
        ]
    elif sp_type == "freekick_direct":
        # Saubere Abseitslinie auf Höhe der Mauer bzw. der vorderen Angreifer (klar vor dem 5m-Raum, >= 8.5 m),
        # niemals ein einsamer Pfosten-Kleber nahe der Torlinie!
        _fk_dir_offside_d = 10.5
        if ball_keyframes:
            _b0_lx_d, _ = _sample_ball_logical(ball_keyframes, pitch, 0.0)
            _fk_ball_d = abs(_b0_lx_d - effective_goal_x)
            _fk_dir_offside_d = max(8.5, min(20.0, _fk_ball_d - 9.15))
        if attacker_positions:
            _att_depths_d = [abs(ax - effective_goal_x) for ax, _ in attacker_positions if 6.0 <= abs(ax - effective_goal_x) <= 35.0]
            if _att_depths_d:
                _fk_dir_offside_d = max(8.5, min(_fk_dir_offside_d, min(_att_depths_d) - 0.35))
        corner_roles = [
            ("pen_spot_near",  _fk_dir_offside_d,       side_sign * 5.8,  0.10, 0.12, 0.14, 1.8),
            ("pen_spot_far",   _fk_dir_offside_d + 0.3,-side_sign * 5.6,  0.16, 0.12, 0.14, 1.8),
            ("box_edge_near",  _fk_dir_offside_d + 1.8, side_sign * 8.4,  0.12, 0.16, 0.18, 1.8),
            ("box_edge_center",_fk_dir_offside_d + 2.4,-side_sign * 7.8,  0.20, 0.16, 0.18, 1.4),
        ]
    else:
        corner_roles = [
            ("near_post",       2.8,  side_sign * 5.0,  0.12, 0.04, 0.05, 0.6),
            ("six_yard_center", 5.4, -side_sign * 1.4,  0.08, 0.14, 0.18, 2.2),
            ("far_post",        5.8, -side_sign * 5.8,  0.14, 0.12, 0.16, 2.0),
            ("pen_spot_near",   9.6,  side_sign * 3.8,  0.08, 0.18, 0.22, 2.6),
            ("box_edge_near",  13.8,  side_sign * 5.6,  0.10, 0.22, 0.28, 2.2),
            ("pen_spot_far",   10.8, -side_sign * 5.2,  0.18, 0.16, 0.20, 2.4),
            ("box_edge_center",15.2, -side_sign * 2.2,  0.22, 0.20, 0.24, 1.4),
        ]

    if max_defenders is not None and int(max_defenders) > 0:
        corner_roles = corner_roles[:int(max_defenders)]

    raw_chosen = available[:len(corner_roles)]
    chosen_players = _assign_corner_players_by_height(
        raw_chosen, [r[0] for r in corner_roles], height_map, line_prio=line_prio
    )

    def _point_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))

    def _clamp_corner_grass(sx_val: float, sy_val: float) -> tuple[float, float]:
        if is_front:
            max_y_front = 1360.0 if sp_type.startswith("freekick") else 1140.0
            return (
                round(max(140.0, min(2420.0, float(sx_val))), 2),
                round(max(715.0, min(max_y_front, float(sy_val))), 2),
            )
        return (
            round(max(80.0, min(2480.0, float(sx_val))), 2),
            round(max(420.0, min(1280.0, float(sy_val))), 2),
        )

    # 1. Compute initial world slots + shot corridor clearance
    init_world: list[list[float]] = []
    for idx in range(len(chosen_players)):
        role_name, base_d, base_ly, _, _, _, _ = corner_roles[idx]
        depth0 = max(2.2, base_d + offset_m * (0.25 if base_d < 6.0 else 0.45))
        lx0 = round(effective_goal_x + outward_sign * depth0, 2)
        ly0 = round(max(-30.0, min(30.0, base_ly)), 2)
        if shot_corridor_world is not None and role_name != "near_post":
            (cx1, cy1), (cx2, cy2) = shot_corridor_world
            corr_clear = 2.8 if sp_type == "freekick_cross" else 1.8
            if _point_seg_dist(lx0, ly0, cx1, cy1, cx2, cy2) < corr_clear:
                nudge_dir = 1.0 if (ly0 - cy1) >= 0.0 else -1.0
                ly0 = round(max(-30.0, min(30.0, ly0 + nudge_dir * (corr_clear + 0.6))), 2)
        if attacker_positions and role_name != "near_post":
            lx0, ly0 = _nudge_away_from_attackers(
                lx0, ly0, attacker_positions, effective_goal_x, outward_sign, min_clear_m=1.40
            )
            if sp_type == "freekick_cross" and abs(lx0 - effective_goal_x) < _fk_offside_d - 0.5:
                lx0 = round(effective_goal_x + outward_sign * _fk_offside_d, 2)
        if sp_type.startswith("freekick") and ball_keyframes:
            b0_lx_fk, b0_ly_fk = _sample_ball_logical(ball_keyframes, pitch, 0.0)
            d_fk = math.hypot(lx0 - b0_lx_fk, ly0 - b0_ly_fk)
            if d_fk < 9.8:
                # Preserve offside line (lx0 >= 8.5 m): shift laterally away from ball to clear 9.15 m
                # without ever pushing a defender back into the 5m box / goal post!
                dx_fk = lx0 - b0_lx_fk
                need_dy = math.sqrt(max(1.0, 10.2 * 10.2 - dx_fk * dx_fk))
                lat_dir = -1.0 if b0_ly_fk >= 0.0 else 1.0
                ly_cand = b0_ly_fk + lat_dir * need_dy
                if abs(ly_cand) > 29.0:
                    ly_cand = b0_ly_fk - lat_dir * need_dy
                ly0 = round(max(-29.0, min(29.0, ly_cand)), 2)
                if abs(lx0 - effective_goal_x) < 8.5:
                    lx0 = round(effective_goal_x + outward_sign * 8.5, 2)
        init_world.append([lx0, ly0])

    # 2. Iterative pairwise separation (up to 6 passes, >= 2.05 m for corners so box stays uncluttered in 9:16)
    min_pair_m = 2.05 if sp_type in ("corner", "corner_short", "freekick_direct") else 1.55
    for _ in range(6):
        any_moved = False
        for i in range(len(init_world)):
            for j in range(i + 1, len(init_world)):
                dx = init_world[j][0] - init_world[i][0]
                dy = init_world[j][1] - init_world[i][1]
                dist = math.hypot(dx, dy)
                if dist < min_pair_m:
                    if dist > 1e-4:
                        ux, uy = dx / dist, dy / dist
                    else:
                        ux, uy = 0.0, 1.0
                    push = (min_pair_m - dist) * 0.55 + 0.05
                    # Keep near_post (idx 0) anchored if possible
                    if corner_roles[i][0] == "near_post":
                        init_world[j][0] = round(init_world[j][0] + ux * push * 2.0, 2)
                        init_world[j][1] = round(max(-30.0, min(30.0, init_world[j][1] + uy * push * 2.0)), 2)
                    else:
                        init_world[i][0] = round(init_world[i][0] - ux * push, 2)
                        init_world[i][1] = round(max(-30.0, min(30.0, init_world[i][1] - uy * push)), 2)
                        init_world[j][0] = round(init_world[j][0] + ux * push, 2)
                        init_world[j][1] = round(max(-30.0, min(30.0, init_world[j][1] + uy * push)), 2)
                    any_moved = True
        if not any_moved:
            break

    default_view = "CAM_front" if is_front else ("CAM_side_right" if outward_sign > 0 else "CAM_side_left")
    entities: list[dict[str, Any]] = []

    from pipeline.resolvers.open_play_primitives import (
        FACE_BALL_HYSTERESIS_DEG,
        FACE_BALL_MIN_HOLD_SEC,
        resolve_face_the_ball_view,
    )

    def _ball_facing_view(
        def_x: float,
        def_y: float,
        t_q: float,
        prev_v: str | None = None,
        last_sw_t: float | None = None,
    ) -> str:
        b_pt = _sample_ball_screen(ball_keyframes, t_q)
        return resolve_face_the_ball_view(
            (def_x, def_y),
            b_pt,
            camera_view=view_id,
            prev_view=prev_v,
            last_switch_t=last_sw_t,
            current_t=t_q,
            hysteresis_deg=FACE_BALL_HYSTERESIS_DEG,
            min_hold_sec=FACE_BALL_MIN_HOLD_SEC,
            fallback_view=default_view,
            use_eight_way=True,
        )

    # Bei kurzer Ecke (corner_short): räumlich nächsten Nicht-near_post-Verteidiger als aktiven
    # Rausrücker auf den Ballführenden bestimmen (mit 2.1m Sicherheitsabstand, kein Block-Bug).
    short_presser_idx: Optional[int] = None
    if sp_type == "corner_short" and ball_keyframes:
        _b_probe_t = min(t_active_end - 0.2, t_kick_clamped + 0.6)
        _bp_lx, _bp_ly = _sample_ball_logical(ball_keyframes, pitch, _b_probe_t)
        best_d = 1e9
        for _ci in range(len(chosen_players)):
            if corner_roles[_ci][0] == "near_post":
                continue
            _cd = math.hypot(init_world[_ci][0] - _bp_lx, init_world[_ci][1] - _bp_ly)
            if _cd < best_d:
                best_d = _cd
                short_presser_idx = _ci

    for idx, pid in enumerate(chosen_players):
        role_name, _, _, raw_delay_s, d_gain, y_gain, max_shift_m = corner_roles[idx]
        is_short_presser = (sp_type == "corner_short" and idx == short_presser_idx)
        delay_s = round(max(DEFENSE_REACTION_MIN_SEC, min(DEFENSE_REACTION_MAX_SEC, raw_delay_s)), 3)
        lx0, ly0 = init_world[idx][0], init_world[idx][1]
        depth0 = abs(lx0 - effective_goal_x)
        sx0, sy0 = _clamp_corner_grass(*pitch.logical_to_screen(lx0, ly0))

        pre_dur = round(min(t_active_end - 0.15, t_kick_clamped + delay_s), 3) if t_kick_clamped > 0.05 else 0.0
        pre_view = _ball_facing_view(sx0, sy0, 0.0)
        mid_t = round((max(pre_dur, t_kick_clamped) + t_active_end) * 0.5, 3)

        def _corner_target_at(tq: float, _rn=role_name, _d0=depth0, _lx0=lx0, _ly0=ly0, _dg=d_gain, _yg=y_gain, _ms=max_shift_m, _is_pr=is_short_presser) -> tuple[float, float]:
            if _rn == "near_post":
                return _lx0, _ly0
            bx, by = _sample_ball_logical(ball_keyframes, pitch, tq)
            if _is_pr:
                # Aktiv auf den Ballführenden rausrücken, aber ~2.2 m torseitig Sicherheitsabstand halten
                vec_x = bx - _lx0
                vec_y = by - _ly0
                dist_b = math.hypot(vec_x, vec_y)
                if dist_b <= 2.3:
                    return _lx0, _ly0
                step_m = min(9.5, max(0.0, dist_b - 2.2))
                tx_p = _lx0 + (vec_x / dist_b) * step_m
                ty_p = _ly0 + (vec_y / dist_b) * step_m
                nd_p = max(4.5, min(22.0, abs(tx_p - effective_goal_x)))
                return round(effective_goal_x + outward_sign * nd_p, 2), round(max(-28.0, min(28.0, ty_p)), 2)
            if sp_type == "freekick_cross":
                # Track back toward own goal as the cross flies in
                prog = max(0.0, min(1.0, (tq - pre_dur) / max(0.2, t_active_end - pre_dur)))
                drop_m = min(_ms, max(1.8, (_d0 - 6.0) * _dg) * prog)
                nd = max(5.5, _d0 - drop_m)
                ny = max(-26.0, min(26.0, _ly0 + max(-_ms, min(_ms, (by - _ly0) * _yg * prog))))
                return round(effective_goal_x + outward_sign * nd, 2), round(ny, 2)
            eff_dg = _dg * (1.45 if sp_type == "corner_short" else 1.0)
            eff_yg = _yg * (1.45 if sp_type == "corner_short" else 1.0)
            eff_ms = _ms * (1.35 if sp_type == "corner_short" else 1.0)
            dd = max(-eff_ms, min(eff_ms, (abs(bx - effective_goal_x) - _d0) * eff_dg))
            dy_m = max(-eff_ms, min(eff_ms, (by - _ly0) * eff_yg))
            if _rn.startswith("box_edge"):
                nd = max(11.0, min(16.2, _d0 + dd))
                ny = max(-28.0, min(28.0, _ly0 + dy_m))
            else:
                nd = max(3.5, _d0 + dd)
                ny = max(-26.0, min(26.0, _ly0 + dy_m))
            return round(effective_goal_x + outward_sign * nd, 2), round(ny, 2)

        world_pts, move_m = _build_multipoint_world_path(
            t_start=pre_dur,
            t_end=t_active_end,
            start_lx=lx0,
            start_ly=ly0,
            target_fn=_corner_target_at,
            max_speed_mps=MAX_FAST_RUN_SPEED_MPS if (sp_type == "freekick_cross" or is_short_presser) else MAX_JOCKEY_SPEED_MPS,
            attacker_positions=attacker_positions if role_name != "near_post" else None,
            effective_goal_x=effective_goal_x,
            outward_sign=outward_sign,
        )

        # Stagger post-goal reaction per slot (+0.08..0.43 s) so defenders never snap
        # simultaneously on the exact t_goal frame into idle/CAM_back.
        slot_post_stagger = round(0.08 + 0.07 * idx, 3) if t_goal_clamped is not None else 0.0
        t_slot_active_end = (
            round(min(dur - 0.15, t_active_end + slot_post_stagger), 3)
            if (t_goal_clamped is not None and (dur - t_active_end) > 0.20)
            else t_active_end
        )

        act_id = (
            ("fast_run" if (sp_type == "freekick_cross" or (is_short_presser and move_m >= 3.2)) else "jockey_defend")
            if (role_name != "near_post" and move_m >= DEFENSE_MICRO_MOVE_DEADZONE_M)
            else "idle"
        )
        active_dur = round(max(0.15, t_slot_active_end - pre_dur), 3)
        if act_id == "idle":
            active_routes = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": active_dur, "x": 0.0, "y": 0.0}]
            sx1, sy1 = sx0, sy0
            move_view = _ball_facing_view(sx0, sy0, mid_t, prev_v=pre_view, last_sw_t=0.0)
        else:
            active_routes, sx1, sy1 = _world_path_to_screen_routes(
                world_pts, pre_dur, sx0, sy0, pitch, _clamp_corner_grass
            )
            if active_routes[-1]["t"] < active_dur - 1e-3:
                active_routes.append({
                    "t": active_dur,
                    "x": active_routes[-1]["x"],
                    "y": active_routes[-1]["y"],
                })
            # jockey_defend ALWAYS faces the ball via resolve_face_the_ball_view (hysteresis)
            move_view = _ball_facing_view(0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1), mid_t, prev_v=pre_view, last_sw_t=0.0)
        post_view = _ball_facing_view(sx1, sy1, t_slot_active_end, prev_v=move_view, last_sw_t=mid_t)

        actions: list[dict[str, Any]] = []
        if pre_dur > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": pre_dur,
                "view": pre_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": pre_dur, "x": 0.0, "y": 0.0}],
            })

        if sp_type == "corner_short" and act_id != "idle" and len(active_routes) >= 3 and active_dur >= 1.2:
            # 2-Phasen-Short-Corner-Abwehr (kein Rückwärts-Gleiten / Schlittschuhlauf!):
            # Phase 1: Anlaufen/Nachschieben (fast_run > 4.5m, jog 2.0..4.5m, sonst jockey_defend)
            #          entlang des echten Bewegungsvektors bis zum ersten Stellen.
            # Phase 2: Stellen / Verschieben konsequent in jockey_defend mit Blick zum Ballführenden
            #          und begrenzter, körpergerechter Drift (<= 28 px, kein weites Rückwärts-Sliding!).
            split_idx = max(1, min(len(active_routes) - 1, len(active_routes) // 2))
            if is_short_presser:
                # Split am maximalen Herauslaufen innerhalb des ersten Press-Fensters
                # (verhindert, dass ein späterer Rückwärts-U-Turn das Split-Fenster bis ans Ende zieht)
                _t_cap = min(2.8, active_dur * 0.62)
                _best_k = split_idx
                _best_exc = -1.0
                for _ki in range(1, len(active_routes) - 1):
                    _tk = float(active_routes[_ki]["t"])
                    if _tk > _t_cap:
                        continue
                    _exc = math.hypot(float(active_routes[_ki]["x"]), float(active_routes[_ki]["y"]))
                    if _exc > _best_exc:
                        _best_exc = _exc
                        _best_k = _ki
                split_idx = _best_k

            t_split_rel = round(float(active_routes[split_idx]["t"]), 3)
            if 0.35 <= t_split_rel <= active_dur - 0.35:
                p1_end_x = float(active_routes[split_idx]["x"])
                p1_end_y = float(active_routes[split_idx]["y"])
                p1_routes = [dict(r) for r in active_routes[:split_idx + 1]]
                p2_routes = [
                    {
                        "t": round(float(r["t"]) - t_split_rel, 3),
                        "x": round(float(r["x"]) - p1_end_x, 2),
                        "y": round(float(r["y"]) - p1_end_y, 2),
                    }
                    for r in active_routes[split_idx:]
                ]
                # Phase-2-Drift auf realistisches Jockey-Stellen begrenzen
                # (Rausrücker stellt ruhig mit max. 8 px Micro-Shift; übrige Box-Verteidiger max. 20 px)
                _p2_drift_cap = 8.0 if is_short_presser else 20.0
                _max_p2_disp = max((math.hypot(float(r["x"]), float(r["y"])) for r in p2_routes), default=0.0)
                if _max_p2_disp > _p2_drift_cap:
                    _p2_scale = _p2_drift_cap / _max_p2_disp
                    p2_routes = [
                        {
                            "t": r["t"],
                            "x": round(float(r["x"]) * _p2_scale, 2),
                            "y": round(float(r["y"]) * _p2_scale, 2),
                        }
                        for r in p2_routes
                    ]
                p1_dur = t_split_rel
                p2_dur = round(active_dur - t_split_rel, 3)
                p1_dist_px = math.hypot(p1_end_x, p1_end_y)
                if is_short_presser and p1_dist_px >= 95.0:
                    p1_act = "fast_run"
                elif p1_dist_px >= 42.0:
                    p1_act = "jog"
                else:
                    p1_act = "jockey_defend"

                if p1_act in ("fast_run", "jog"):
                    from pipeline.core.vector_math import resolve_actor_view_from_vectors
                    p1_view = resolve_actor_view_from_vectors(
                        (0.0, 0.0),
                        (p1_end_x, p1_end_y * (2.5 if not is_front else 1.0)),
                        camera_view=view_id,
                        fallback_view=move_view,
                        coord_system="screen",
                        use_eight_way=True,
                    )
                else:
                    p1_view = _ball_facing_view(sx0 + 0.5 * p1_end_x, sy0 + 0.5 * p1_end_y, round(pre_dur + 0.5 * p1_dur, 3), prev_v=pre_view, last_sw_t=0.0)
                actions.append({
                    "action_id": p1_act,
                    "duration_sec": p1_dur,
                    "view": p1_view,
                    "loop_allowed": True,
                    "routes": p1_routes,
                })

                t_p2_abs_start = pre_dur + p1_dur
                t_p2_abs_end = pre_dur + active_dur
                def_p2_x = sx0 + p1_end_x
                def_p2_y = sy0 + p1_end_y

                if is_short_presser and ball_keyframes and p2_dur >= 0.8:
                    # Blickrichtung am echten Vektor zum Ballführenden ausrichten und bei Seitenwechsel
                    # (Cut-Inside über die X-Achse des Verteidigers) sauber in 2a/2b splitten!
                    t_probe_a = min(t_p2_abs_end - 0.1, t_p2_abs_start + 0.15)
                    b_a = _sample_ball_screen(ball_keyframes, t_probe_a)
                    dx_a = float(b_a[0]) - def_p2_x
                    p2_view_a = _ball_facing_view(def_p2_x, def_p2_y, t_probe_a, prev_v=None, last_sw_t=None)

                    t_cross_rel: Optional[float] = None
                    if abs(dx_a) >= 4.0:
                        t_scan = t_p2_abs_start + 0.30
                        while t_scan <= t_p2_abs_end - 0.30:
                            b_q = _sample_ball_screen(ball_keyframes, t_scan)
                            dx_q = float(b_q[0]) - def_p2_x
                            if dx_q * dx_a < 0.0 and abs(dx_q) >= 6.0:
                                t_cross_rel = round(t_scan - t_p2_abs_start, 3)
                                break
                            t_scan += 0.10

                    if t_cross_rel is not None and 0.30 <= t_cross_rel <= p2_dur - 0.30:
                        # Interpolate route position at t_cross_rel
                        def _interp_route(rts, t_rel):
                            if not rts:
                                return 0.0, 0.0
                            if t_rel <= float(rts[0]["t"]):
                                return float(rts[0]["x"]), float(rts[0]["y"])
                            for ra, rb in zip(rts, rts[1:]):
                                ta, tb = float(ra["t"]), float(rb["t"])
                                if ta <= t_rel <= tb:
                                    u = (t_rel - ta) / (tb - ta) if tb > ta else 0.0
                                    return round(float(ra["x"]) + u * (float(rb["x"]) - float(ra["x"])), 2), round(float(ra["y"]) + u * (float(rb["y"]) - float(ra["y"])), 2)
                            return float(rts[-1]["x"]), float(rts[-1]["y"])

                        cx, cy = _interp_route(p2_routes, t_cross_rel)
                        p2a_routes = [dict(r) for r in p2_routes if float(r["t"]) < t_cross_rel - 1e-3]
                        p2a_routes.append({"t": t_cross_rel, "x": cx, "y": cy})
                        p2b_routes = [{"t": 0.0, "x": 0.0, "y": 0.0}]
                        for r in p2_routes:
                            if float(r["t"]) > t_cross_rel + 1e-3:
                                p2b_routes.append({
                                    "t": round(float(r["t"]) - t_cross_rel, 3),
                                    "x": round(float(r["x"]) - cx, 2),
                                    "y": round(float(r["y"]) - cy, 2),
                                })
                        t_probe_b = min(t_p2_abs_end - 0.08, t_p2_abs_start + t_cross_rel + 0.35)
                        p2_view_b = _ball_facing_view(def_p2_x + cx, def_p2_y + cy, t_probe_b, prev_v=None, last_sw_t=None)
                        actions.append({
                            "action_id": "jockey_defend",
                            "duration_sec": t_cross_rel,
                            "view": p2_view_a,
                            "loop_allowed": True,
                            "routes": p2a_routes,
                        })
                        actions.append({
                            "action_id": "jockey_defend",
                            "duration_sec": round(p2_dur - t_cross_rel, 3),
                            "view": p2_view_b,
                            "loop_allowed": True,
                            "routes": p2b_routes,
                        })
                    else:
                        actions.append({
                            "action_id": "jockey_defend",
                            "duration_sec": p2_dur,
                            "view": p2_view_a,
                            "loop_allowed": True,
                            "routes": p2_routes,
                        })
                else:
                    p2_view = _ball_facing_view(def_p2_x, def_p2_y, round(t_p2_abs_start + 0.5 * p2_dur, 3), prev_v=p1_view, last_sw_t=t_p2_abs_start)
                    actions.append({
                        "action_id": "jockey_defend",
                        "duration_sec": p2_dur,
                        "view": p2_view,
                        "loop_allowed": True,
                        "routes": p2_routes,
                    })
            else:
                actions.append({
                    "action_id": "jockey_defend" if act_id == "fast_run" else act_id,
                    "duration_sec": active_dur,
                    "view": move_view,
                    "loop_allowed": True,
                    "routes": active_routes,
                })
        else:
            actions.append({
                "action_id": act_id,
                "duration_sec": active_dur,
                "view": move_view,
                "loop_allowed": True,
                "routes": active_routes,
            })
        post_dur = round(dur - t_slot_active_end, 3)
        if t_goal_clamped is not None and post_dur > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": post_dur,
                "view": post_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": post_dur, "x": 0.0, "y": 0.0}],
            })

        if len(actions) >= 2:
            from pipeline.resolvers.ambient_actors import _smooth_ambient_action_views
            actions = _smooth_ambient_action_views(actions, allow_split=True)

        assert all(a["action_id"] not in _FORBIDDEN_AUTONOMOUS_ACTIONS for a in actions)

        ent_prefix = "defense_fk_defender" if sp_type.startswith("freekick") else "defense_corner"
        entities.append({
            "entity_id": f"{ent_prefix}_{idx}",
            "entity_type": "player",
            "player_id": pid,
            "club_id": defending_club,
            "kit_id": defending_kit,
            "view": actions[0]["view"] if actions else pre_view,
            "is_ambient": True,
            "is_defense_chain": True,
            "defense_behavior_model": "corner_box_defense",
            "corner_role": role_name,
            "spawn_offset": {"x": round(sx0, 2), "y": round(sy0, 2)},
            "actions": actions,
        })

    return entities


def build_defense_behavior_entities(
    *,
    model: str,
    line_offset_m: float,
    pitch: Any,
    ball_keyframes: list[dict[str, Any]],
    duration_sec: float,
    defending_club: str,
    defending_kit: str,
    used_player_ids: Iterable[str],
    candidate_pool: list[str],
    goal_x: float = -52.5,
    is_front: bool = True,
    view_id: str = "front_view",
    shot_corridor_world: tuple[tuple[float, float], tuple[float, float]] | None = None,
    t_kick: float = 0.0,
    t_goal: float | None = None,
    corner_side: str | None = None,
    attacker_positions: list[tuple[float, float]] | None = None,
    matchup_positions: list[tuple[float, float]] | None = None,
    project_root: Optional[Path] = None,
    set_piece_type: str = "corner",
    max_defenders: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Generate deterministic, non-overlapping Layer-3 defensive chain entities."""
    norm_model = normalize_defense_behavior_model(model, default="compact_back4")
    if norm_model == "none":
        return []
    if norm_model == "corner_box_defense":
        return build_corner_defense_entities(
            line_offset_m=line_offset_m,
            pitch=pitch,
            ball_keyframes=ball_keyframes,
            duration_sec=duration_sec,
            defending_club=defending_club,
            defending_kit=defending_kit,
            used_player_ids=used_player_ids,
            candidate_pool=candidate_pool,
            goal_x=goal_x,
            is_front=is_front,
            view_id=view_id,
            shot_corridor_world=shot_corridor_world,
            t_kick=t_kick,
            t_goal=t_goal,
            corner_side=corner_side,
            attacker_positions=attacker_positions,
            project_root=project_root,
            set_piece_type=set_piece_type,
            max_defenders=max_defenders,
        )

    offset_m = clamp_defense_line_offset(line_offset_m)
    dur = max(1.0, float(duration_sec or 4.0))
    if is_front:
        try:
            g_lx, _ = pitch.screen_to_logical(1280.0, 706.0)
            effective_goal_x = float(g_lx)
        except Exception:
            effective_goal_x = -52.5
    else:
        effective_goal_x = float(goal_x)
    outward_sign = 1.0 if effective_goal_x < 0 else -1.0

    blocked = {str(p).strip().lower() for p in used_player_ids if p}
    available, _, _ = _sort_candidates_by_roster(
        candidate_pool, blocked, defending_club, project_root=project_root
    )
    if not available:
        return []

    b0_lx, b0_ly = _sample_ball_logical(ball_keyframes, pitch, 0.0)

    _deepest_att_d: Optional[float] = None
    if attacker_positions:
        _att_ds = [abs(ax - effective_goal_x) for ax, _ in attacker_positions if 4.0 <= abs(ax - effective_goal_x) <= 45.0]
        if _att_ds:
            _deepest_att_d = min(_att_ds)

    if is_front:
        # Front-view 9:16 perspective frustum intentionally clamps line depths to 7.2..14.5 m
        # so >=2 defenders stay cleanly visible inside the portrait camera window.
        try:
            vis_bot_lx, _ = pitch.screen_to_logical(1280.0, 1100.0)
            max_vis_depth = max(12.0, min(17.5, abs(float(vis_bot_lx) - effective_goal_x)))
        except Exception:
            max_vis_depth = 15.5
        if norm_model == "compact_back4":
            base_depth = max(8.5, min(max_vis_depth - 2.0, 11.5 + offset_m * 0.5))
            lateral_slots = [-6.8, -2.3, 2.3, 6.8]
            shift_factor = 0.25
            shift_clamp = 4.2
            step_out_m = 1.6
            neighbor_tuck_m = -0.5
            far_av_inward = 0.85
            move_action = "jockey_defend"
        elif norm_model == "low_block":
            base_depth = max(5.5, min(max_vis_depth - 4.0, 7.2 + offset_m * 0.4))
            lateral_slots = [-5.5, -1.8, 1.8, 5.5, 0.0]
            shift_factor = 0.16
            shift_clamp = 2.8
            step_out_m = 0.7
            neighbor_tuck_m = -0.25
            far_av_inward = 0.92
            move_action = "jockey_defend"
        else:  # high_press_recovery
            base_depth = max(11.5, min(max_vis_depth - 0.5, 14.5 + offset_m * 0.5))
            lateral_slots = [-7.0, -2.4, 2.4, 7.0]
            shift_factor = 0.22
            shift_clamp = 4.0
            step_out_m = 0.8
            neighbor_tuck_m = -0.35
            far_av_inward = 0.90
            move_action = "fast_run"
    elif norm_model == "compact_back4":
        base_depth = max(14.0, min(36.0, 24.0 + offset_m))
        # When a target striker / cross receiver is already deep near/inside the box,
        # anchor the compact_back4 starting depth closer to the box edge so the line
        # does not stay stranded 12+ m outside the penalty area.
        if _deepest_att_d is not None and _deepest_att_d < base_depth - 6.0:
            base_depth = max(12.5, min(base_depth, _deepest_att_d + 8.5 + offset_m * 0.4))
        lateral_slots = [-12.2, -4.0, 4.4, 12.2]
        shift_factor = 0.35
        shift_clamp = 12.0
        step_out_m = 2.2
        neighbor_tuck_m = -0.8
        far_av_inward = 0.85
        move_action = "jockey_defend"
    elif norm_model == "low_block":
        base_depth = max(11.0, min(22.0, 16.5 + offset_m))
        lateral_slots = [-9.5, -3.2, 3.2, 9.5, 0.0]
        shift_factor = 0.20
        shift_clamp = 6.5
        step_out_m = 0.9
        neighbor_tuck_m = -0.3
        far_av_inward = 0.92
        move_action = "jockey_defend"
    else:  # high_press_recovery
        base_depth = max(28.0, min(44.0, 37.0 + offset_m))
        lateral_slots = [-14.5, -5.0, 5.0, 14.5]
        shift_factor = 0.30
        shift_clamp = 10.0
        step_out_m = 1.0
        neighbor_tuck_m = -0.4
        far_av_inward = 0.90
        move_action = "fast_run"

    n_slots = min(len(lateral_slots), len(available))
    chosen_players = available[:n_slots]

    t_breach: float | None = None
    if norm_model == "high_press_recovery":
        steps = max(4, int(math.ceil(dur * 5)))
        for si in range(steps + 1):
            tq = min(dur, si / 5.0)
            blx, _ = _sample_ball_logical(ball_keyframes, pitch, tq)
            if abs(blx - effective_goal_x) < base_depth - 1.0:
                t_breach = round(tq, 3)
                break

    def _slot_world(
        slot_idx: int,
        ball_lx: float,
        ball_ly: float,
        recovery: bool = False,
        progress: float = 0.0,
    ) -> tuple[float, float]:
        is_dm = (norm_model == "low_block" and slot_idx == 4)
        base_y = lateral_slots[slot_idx]
        shift_y = max(-shift_clamp, min(shift_clamp, ball_ly * shift_factor))
        ly = base_y + shift_y

        line_count = 4 if norm_model == "low_block" else n_slots
        ball_dist_to_goal = abs(ball_lx - effective_goal_x)
        depth = base_depth + (3.2 if (is_dm and is_front) else (4.5 if is_dm else 0.0))

        if not is_dm and line_count > 0:
            line_ys = [lateral_slots[i] + shift_y for i in range(min(line_count, n_slots))]
            nearest_idx = min(range(len(line_ys)), key=lambda i: abs(line_ys[i] - ball_ly))
            if slot_idx == nearest_idx:
                depth += step_out_m
            elif abs(slot_idx - nearest_idx) == 1:
                depth += neighbor_tuck_m
            else:
                # Far-side slots stay calmer (0.60x damped lateral shift instead of synchronized swaying)
                ly = base_y * far_av_inward + shift_y * 0.60

        p_clamped = max(0.0, min(1.0, float(progress)))
        if norm_model == "compact_back4":
            _box_anchor_d = (
                min(ball_dist_to_goal, _deepest_att_d + 2.0)
                if (_deepest_att_d is not None and not is_front)
                else ball_dist_to_goal
            )
            _init_drop = (
                min(3.5, (base_depth + 4.0 - _box_anchor_d) * 0.30)
                if _box_anchor_d < base_depth + 4.0
                else 0.0
            )
            if p_clamped > 0.0:
                min_drop = (2.6 if is_front else 3.0)
                _max_drop = 12.0 if (not is_front and _box_anchor_d < base_depth - 2.0) else 4.5
                _drop_gain = 0.72 if (not is_front and _deepest_att_d is not None) else 0.45
                _target_drop = max(min_drop, min(_max_drop, (base_depth + 4.0 - _box_anchor_d) * _drop_gain))
                # Continuous interpolation from _init_drop (at p=0) to _target_drop (at p=1):
                # eliminates the +72..90px rightward jump away from goal at t=0 -> t=0.6s.
                ball_drop = _init_drop + max(0.0, _target_drop - _init_drop) * p_clamped
                depth = max(5.2 if is_front else 8.5, depth - ball_drop)
            elif _init_drop > 0.0:
                depth = max(6.5 if is_front else 10.5, depth - _init_drop)
            # Preserve subtle side_view depth stagger between outer/central defenders even when
            # dropping deep to the 8.5 m box floor so adjacent slots (chain_0 & chain_1) never stack.
            if not is_front and slot_idx < 4:
                depth = max(6.5, depth + (1.05, -0.95, 0.85, -0.95)[slot_idx])
        elif norm_model == "low_block" and p_clamped > 0.0:
            depth = max(4.5 if is_front else 9.0, depth - (1.8 if is_front else 2.0) * p_clamped)
        elif norm_model == "high_press_recovery" and recovery:
            target_depth = max(6.0 if is_front else 10.0, min(depth - 4.0, ball_dist_to_goal + 3.5))
            depth = depth + (target_depth - depth) * max(0.25, p_clamped)

        # Deterministic per-player_id subtle depth variation (±0.6m side_view / ±0.35m front_view)
        if slot_idx < len(chosen_players):
            _pid_j = (_player_unit_seed(chosen_players[slot_idx] + "_depth") * 2.0 - 1.0) * (0.35 if is_front else 0.60)
            depth = max(4.5 if is_front else 6.0, depth + _pid_j)

        lx = effective_goal_x + outward_sign * depth
        ly = max(-31.0, min(31.0, ly))
        return round(lx, 2), round(ly, 2)

    default_view = "CAM_front" if is_front else ("CAM_side_right" if outward_sign > 0 else "CAM_side_left")
    entities: list[dict[str, Any]] = []

    def _point_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))

    def _clamp_front_grass(sx_val: float, sy_val: float) -> tuple[float, float]:
        if not is_front:
            return round(float(sx_val), 2), round(float(sy_val), 2)
        return (
            round(max(140.0, min(2420.0, float(sx_val))), 2),
            round(max(730.0, min(1140.0, float(sy_val))), 2),
        )

    t_goal_clamped = (
        max(0.2, min(dur, float(t_goal)))
        if (t_goal is not None and float(t_goal) > 0.0)
        else None
    )

    from pipeline.resolvers.open_play_primitives import (
        FACE_BALL_HYSTERESIS_DEG,
        FACE_BALL_MIN_HOLD_SEC,
        resolve_face_the_ball_view,
    )

    slot_init_coords: list[tuple[float, float, float, float, float]] = []
    for idx, pid in enumerate(chosen_players):
        lx0, ly0 = _slot_world(idx, b0_lx, b0_ly, recovery=False, progress=0.0)
        if shot_corridor_world is not None:
            (cx1, cy1), (cx2, cy2) = shot_corridor_world
            if _point_seg_dist(lx0, ly0, cx1, cy1, cx2, cy2) < 2.1:
                nudge_dir = 1.0 if (ly0 - cy1) >= 0.0 else -1.0
                ly0 = round(max(-31.0, min(31.0, ly0 + nudge_dir * 2.4)), 2)
        if attacker_positions:
            lx0, ly0 = _nudge_away_from_attackers(
                lx0, ly0, attacker_positions, effective_goal_x, outward_sign, min_clear_m=1.40
            )
        sx0, sy0 = _clamp_front_grass(*pitch.logical_to_screen(lx0, ly0))
        d_ball_m = math.hypot(lx0 - b0_lx, ly0 - b0_ly)
        slot_init_coords.append((lx0, ly0, sx0, sy0, d_ball_m))

    d_balls = [item[4] for item in slot_init_coords]
    min_d_ball = min(d_balls) if d_balls else 0.0
    max_d_ball = max(d_balls) if d_balls else 0.0
    span_d_ball = max_d_ball - min_d_ball

    # Rank slots by distance to goal/ball at t_goal_clamped for staggered post-goal deceleration
    # (closest stops sooner ~0.18s + disappointed reaction; farthest decelerates longer up to 0.65s).
    post_goal_rank_by_slot: dict[int, int] = {i: i for i in range(n_slots)}
    disappointed_slots: set[int] = set()
    if t_goal_clamped is not None and norm_model in ("compact_back4", "low_block", "high_press_recovery"):
        _tg_blx, _tg_bly = _sample_ball_logical(ball_keyframes, pitch, t_goal_clamped)
        _tg_dists: list[tuple[float, int]] = []
        for _ri in range(n_slots):
            _rlx, _rly = _slot_world(_ri, _tg_blx, _tg_bly, recovery=(norm_model == "high_press_recovery"), progress=1.0)
            _d_tg = min(
                math.hypot(_rlx - effective_goal_x, _rly - 0.0),
                math.hypot(_rlx - _tg_blx, _rly - _tg_bly),
            )
            _tg_dists.append((_d_tg, _ri))
        _tg_dists.sort(key=lambda item: (item[0], item[1]))
        for _rank, (_, _ri) in enumerate(_tg_dists):
            post_goal_rank_by_slot[_ri] = _rank
        _n_dis = min(2, max(1, n_slots // 2))
        disappointed_slots = {_ri for _, _ri in _tg_dists[:_n_dis]}

    # ── Automatic single-defender `contain` ("Gefahrenweg stellen") ──
    # Pick at most 1 free defender (< 8.5 m to ball/carrier) in compact_back4 / low_block,
    # ONLY when no explicit defender_matchup already presses closer (< 4.5 m).
    contain_slot_idx: Optional[int] = None
    if norm_model in ("compact_back4", "low_block") and ball_keyframes:
        _t_probe_c = min(dur * 0.45, max(0.35, (t_goal_clamped or dur) * 0.45))
        _bp_lx, _bp_ly = _sample_ball_logical(ball_keyframes, pitch, _t_probe_c)
        _matchup_blocks_contain = False
        if matchup_positions:
            for _mx, _my in matchup_positions:
                if min(math.hypot(_mx - _bp_lx, _my - _bp_ly), math.hypot(_mx - b0_lx, _my - b0_ly)) < 4.5:
                    _matchup_blocks_contain = True
                    break
        if not _matchup_blocks_contain:
            _best_c_dist = 8.5
            for _ci, (_clx0, _cly0, _, _, _cd0) in enumerate(slot_init_coords):
                _d_probe = min(_cd0, math.hypot(_clx0 - _bp_lx, _cly0 - _bp_ly))
                if _d_probe < _best_c_dist:
                    _best_c_dist = _d_probe
                    contain_slot_idx = _ci

    for idx, pid in enumerate(chosen_players):
        lx0, ly0, sx0, sy0, d_ball_m = slot_init_coords[idx]
        is_contain = (contain_slot_idx is not None and idx == contain_slot_idx)
        if span_d_ball > 1e-4:
            dist_frac = (d_ball_m - min_d_ball) / span_d_ball
        elif len(chosen_players) > 1:
            dist_frac = float(idx) / float(len(chosen_players) - 1)
        else:
            dist_frac = 0.0
        reaction_delay = round(
            DEFENSE_REACTION_MIN_SEC + (DEFENSE_REACTION_MAX_SEC - DEFENSE_REACTION_MIN_SEC) * dist_frac,
            3,
        )

        def _ball_facing_view(
            def_x: float,
            def_y: float,
            t_q: float,
            prev_v: str | None = None,
            last_sw_t: float | None = None,
        ) -> str:
            b_pt = _sample_ball_screen(ball_keyframes, t_q)
            return resolve_face_the_ball_view(
                (def_x, def_y),
                b_pt,
                camera_view=view_id,
                prev_view=prev_v,
                last_switch_t=last_sw_t,
                current_t=t_q,
                hysteresis_deg=FACE_BALL_HYSTERESIS_DEG,
                min_hold_sec=FACE_BALL_MIN_HOLD_SEC,
                fallback_view=default_view,
                use_eight_way=True,
            )

        pre_view = _ball_facing_view(sx0, sy0, 0.0)
        is_recovery = (norm_model == "high_press_recovery" and t_breach is not None)
        if is_recovery:
            t_active_end = (
                t_goal_clamped
                if (t_goal_clamped is not None and t_goal_clamped > t_breach + 0.1)
                else dur
            )
            t_move_start = round(min(max(0.0, t_active_end - 0.4), t_breach + reaction_delay), 3)
            eff_move_act = "fast_run"
            cap_speed = MAX_FAST_RUN_SPEED_MPS
        else:
            t_active_end = (
                t_goal_clamped
                if (t_goal_clamped is not None and t_goal_clamped > 0.25)
                else dur
            )
            t_move_start = reaction_delay if (reaction_delay >= 0.05 and t_active_end > reaction_delay + 0.20) else 0.0
            eff_move_act = move_action
            _allow_box_sprint = (norm_model == "compact_back4" and not is_front and _deepest_att_d is not None)
            cap_speed = (
                4.5
                if _allow_box_sprint
                else (MAX_FAST_RUN_SPEED_MPS if eff_move_act == "fast_run" else MAX_JOCKEY_SPEED_MPS)
            )

        active_span = max(0.15, t_active_end - t_move_start)

        def _chain_target_at(tq: float, _idx=idx, _rec=is_recovery, _ts=t_move_start, _sp=active_span, _is_c=is_contain) -> tuple[float, float]:
            blx, bly = _sample_ball_logical(ball_keyframes, pitch, tq)
            if _is_c:
                # Gefahrenweg: 2.15 m torseitig auf der Verbindungslinie Ball -> Tor-Mitte
                gv_x = effective_goal_x - blx
                gv_y = 0.0 - bly
                gn = max(1e-4, math.hypot(gv_x, gv_y))
                tx_c = blx + (gv_x / gn) * 2.15
                ty_c = bly + (gv_y / gn) * 2.15
                # Keep goal-side depth >= 4.8 m and never sprint outward past starting line when compact_back4 drops
                _c_depth = abs(tx_c - effective_goal_x)
                if _c_depth < 4.8:
                    tx_c = effective_goal_x + outward_sign * 4.8
                elif norm_model == "compact_back4" and _deepest_att_d is not None and _c_depth > abs(lx0 - effective_goal_x):
                    tx_c = effective_goal_x + outward_sign * abs(lx0 - effective_goal_x)
                ty_c = max(-29.0, min(29.0, ty_c))
                return round(tx_c, 2), round(ty_c, 2)
            prog = max(0.0, min(1.0, (tq - _ts) / _sp))
            return _slot_world(_idx, blx, bly, recovery=_rec, progress=prog)

        _pid_spd_mul = 0.92 + 0.16 * _player_unit_seed(pid + "_spd")
        slot_spd_mul = _pid_spd_mul if is_contain else (
            min(1.08, max(0.92, _pid_spd_mul))
        )
        _chain_min_clear = 1.85 if is_contain else (2.55 if (norm_model == "compact_back4" and not is_front) else 1.35)
        # Stagger post-goal stop per slot (+0.18..0.65 s, ball-near sooner, ball-far longer) across
        # ALL 3 open-play models on real goals (never on non-goal / foul where t_goal_clamped is None).
        _rem_after_goal = dur - t_active_end
        if (
            norm_model in ("compact_back4", "low_block", "high_press_recovery")
            and t_goal_clamped is not None
            and _rem_after_goal > 0.20
        ):
            _max_stag = min(0.65, max(0.22, _rem_after_goal - 0.14))
            _min_stag = min(0.18, _max_stag * 0.35)
            _rank_frac = float(post_goal_rank_by_slot.get(idx, idx)) / float(max(1, n_slots - 1))
            _slot_post_stagger = round(_min_stag + (_max_stag - _min_stag) * _rank_frac, 3)
        else:
            _slot_post_stagger = 0.0
        t_slot_active_end = round(min(dur - 0.12, t_active_end + _slot_post_stagger), 3) if _slot_post_stagger > 0.0 else t_active_end

        _raw_max_v = round(cap_speed * slot_spd_mul, 2)
        _hard_cap_v = MAX_FAST_RUN_SPEED_MPS if (eff_move_act == "fast_run" or is_contain) else MAX_JOCKEY_SPEED_MPS
        _eff_max_v = min(_hard_cap_v, _raw_max_v)

        if is_contain:
            # 2-Phase contain: Phase 1 fast_run (only if closing > 2.6 m and view != CAM_back),
            # Phase 2 jockey_defend facing ball ground_y (capped <= MAX_JOCKEY_SPEED_MPS).
            _c_span = max(0.20, t_slot_active_end - t_move_start)
            _t_c_split = round(t_move_start + min(1.25, _c_span * 0.45), 3)
            _p1_pts, _p1_m = _build_multipoint_world_path(
                t_start=t_move_start,
                t_end=_t_c_split,
                start_lx=lx0,
                start_ly=ly0,
                target_fn=_chain_target_at,
                max_speed_mps=min(6.5, MAX_FAST_RUN_SPEED_MPS),
                attacker_positions=attacker_positions,
                effective_goal_x=effective_goal_x,
                outward_sign=outward_sign,
                min_clear_m=_chain_min_clear,
            )
            _p1_end_lx, _p1_end_ly = _p1_pts[-1][1], _p1_pts[-1][2]
            _p1_routes, _p1_sx, _p1_sy = _world_path_to_screen_routes(
                _p1_pts, t_move_start, sx0, sy0, pitch, _clamp_front_grass
            )
            _p1_cand_v = (
                _pick_8way_cam_view(_p1_sx - sx0, _p1_sy - sy0, default_view)
                if not is_front
                else _pick_cam_view(_p1_sx - sx0, _p1_sy - sy0, is_front, default_view)
            )
            _use_2phase_fast = (
                _p1_m > 2.6
                and (_t_c_split - t_move_start) >= 0.35
                and (t_slot_active_end - _t_c_split) >= 0.35
                and (is_front or _p1_cand_v != "CAM_back")
            )
            if _use_2phase_fast:
                _p2_pts, _p2_m = _build_multipoint_world_path(
                    t_start=_t_c_split,
                    t_end=t_slot_active_end,
                    start_lx=_p1_end_lx,
                    start_ly=_p1_end_ly,
                    target_fn=_chain_target_at,
                    max_speed_mps=min(MAX_JOCKEY_SPEED_MPS, round(MAX_JOCKEY_SPEED_MPS * min(1.0, slot_spd_mul), 2)),
                    attacker_positions=attacker_positions,
                    effective_goal_x=effective_goal_x,
                    outward_sign=outward_sign,
                    min_clear_m=_chain_min_clear,
                )
                world_pts = _p1_pts + _p2_pts[1:]
                move_m = round(_p1_m + _p2_m, 3)
            else:
                world_pts, move_m = _build_multipoint_world_path(
                    t_start=t_move_start,
                    t_end=t_slot_active_end,
                    start_lx=lx0,
                    start_ly=ly0,
                    target_fn=_chain_target_at,
                    max_speed_mps=min(MAX_JOCKEY_SPEED_MPS, round(MAX_JOCKEY_SPEED_MPS * min(1.0, slot_spd_mul), 2)),
                    attacker_positions=attacker_positions,
                    effective_goal_x=effective_goal_x,
                    outward_sign=outward_sign,
                    min_clear_m=_chain_min_clear,
                )
        else:
            _use_2phase_fast = False
            world_pts, move_m = _build_multipoint_world_path(
                t_start=t_move_start,
                t_end=t_slot_active_end,
                start_lx=lx0,
                start_ly=ly0,
                target_fn=_chain_target_at,
                max_speed_mps=_eff_max_v,
                attacker_positions=attacker_positions,
                effective_goal_x=effective_goal_x,
                outward_sign=outward_sign,
                min_clear_m=_chain_min_clear,
            )
        if not is_contain and norm_model == "compact_back4" and not is_front and move_m > 3.5:
            from pipeline.core.action_library import select_locomotion_action
            _avg_chain_spd = move_m / max(0.20, active_span)
            eff_move_act = select_locomotion_action(
                _avg_chain_spd,
                project_root=project_root,
                club=defending_club,
                kit=defending_kit,
                player_id=pid,
                low_speed_action="jockey_defend",
            )

        actions: list[dict[str, Any]] = []
        if move_m < DEFENSE_MICRO_MOVE_DEADZONE_M:
            # Suppress perspective-independent micro-twitch (< 0.90 m)
            sx1, sy1 = sx0, sy0
            _pre_stop_dur = round(t_slot_active_end, 3)
            actions.append({
                "action_id": "idle",
                "duration_sec": _pre_stop_dur,
                "view": pre_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _pre_stop_dur, "x": 0.0, "y": 0.0}],
            })
            last_view_for_post = pre_view
            last_sw_for_post = 0.0
        elif is_contain and _use_2phase_fast:
            if t_move_start > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": t_move_start,
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_move_start, "x": 0.0, "y": 0.0}],
                })
            p1_dur = round(max(0.20, _t_c_split - t_move_start), 3)
            if _p1_routes[-1]["t"] < p1_dur - 1e-3:
                _p1_routes.append({"t": p1_dur, "x": _p1_routes[-1]["x"], "y": _p1_routes[-1]["y"]})
            actions.append({
                "action_id": "fast_run",
                "duration_sec": p1_dur,
                "view": _p1_cand_v,
                "start_frame": (1, 5, 9, 13)[idx % 4],
                "phase_offset": (idx * 4) % 16,
                "loop_allowed": True,
                "routes": _p1_routes,
            })
            p2_dur = round(max(0.20, t_slot_active_end - _t_c_split), 3)
            p2_routes, sx1, sy1 = _world_path_to_screen_routes(
                _p2_pts, _t_c_split, _p1_sx, _p1_sy, pitch, _clamp_front_grass
            )
            if p2_routes[-1]["t"] < p2_dur - 1e-3:
                p2_routes.append({"t": p2_dur, "x": p2_routes[-1]["x"], "y": p2_routes[-1]["y"]})
            p2_view = _ball_facing_view(
                0.5 * (_p1_sx + sx1),
                0.5 * (_p1_sy + sy1),
                round(_t_c_split + 0.5 * p2_dur, 3),
                prev_v=_p1_cand_v,
                last_sw_t=_t_c_split,
            )
            actions.append({
                "action_id": "jockey_defend" if _p2_m >= DEFENSE_MICRO_MOVE_DEADZONE_M else "idle",
                "duration_sec": p2_dur,
                "view": p2_view,
                "start_frame": (4, 8, 12, 5)[idx % 4],
                "phase_offset": (idx * 5) % 13,
                "loop_allowed": True,
                "routes": p2_routes if _p2_m >= DEFENSE_MICRO_MOVE_DEADZONE_M else [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": p2_dur, "x": 0.0, "y": 0.0}],
            })
            last_view_for_post = p2_view
            last_sw_for_post = _t_c_split
        else:
            if t_move_start > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": t_move_start,
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_move_start, "x": 0.0, "y": 0.0}],
                })
            shift_dur = round(max(0.20, t_slot_active_end - t_move_start), 3)
            active_routes, sx1, sy1 = _world_path_to_screen_routes(
                world_pts, t_move_start, sx0, sy0, pitch, _clamp_front_grass
            )
            if active_routes[-1]["t"] < shift_dur - 1e-3:
                active_routes.append({"t": shift_dur, "x": active_routes[-1]["x"], "y": active_routes[-1]["y"]})

            eff_single_act = "jockey_defend" if is_contain else eff_move_act
            if eff_single_act == "jockey_defend":
                # jockey_defend ALWAYS faces the ball via resolve_face_the_ball_view (hysteresis)
                move_view = _ball_facing_view(
                    0.5 * (sx0 + sx1),
                    0.5 * (sy0 + sy1),
                    round(t_move_start + 0.5 * shift_dur, 3),
                    prev_v=pre_view,
                    last_sw_t=0.0,
                )
            else:
                if not is_front and eff_single_act in ("jog", "fast_run"):
                    move_view = _pick_8way_cam_view(sx1 - sx0, sy1 - sy0, default_view)
                    if move_view == "CAM_back":
                        eff_single_act = "jockey_defend"
                        move_view = _ball_facing_view(
                            0.5 * (sx0 + sx1),
                            0.5 * (sy0 + sy1),
                            round(t_move_start + 0.5 * shift_dur, 3),
                            prev_v=pre_view,
                            last_sw_t=0.0,
                        )
                else:
                    move_view = _pick_cam_view(sx1 - sx0, sy1 - sy0, is_front, default_view)

            # Deterministic per-slot start_frame & phase_offset so compact_back4 never marches in lockstep
            if eff_single_act == "jockey_defend":
                _slot_sf = (4, 8, 12, 5)[idx % 4]
                _slot_po = (idx * 5) % 13
            elif eff_single_act == "jog":
                _slot_sf = (1, 7, 13, 19)[idx % 4]
                _slot_po = (idx * 6) % 24
            else:
                _slot_sf = (1, 5, 9, 13)[idx % 4]
                _slot_po = (idx * 4) % 16

            actions.append({
                "action_id": eff_single_act,
                "duration_sec": shift_dur,
                "view": move_view,
                "start_frame": _slot_sf,
                "phase_offset": _slot_po,
                "loop_allowed": True,
                "routes": active_routes,
            })
            last_view_for_post = move_view
            last_sw_for_post = t_move_start

        post_dur = round(dur - t_slot_active_end, 3)
        if t_goal_clamped is not None and post_dur > 0.05:
            # 1. Position-continuous bind_run_to_idle (0.267s) when decelerating from fast_run / jog
            _last_act_id = str(actions[-1].get("action_id") or "") if actions else ""
            if _last_act_id in ("fast_run", "jog") and post_dur >= 0.30:
                _last_rts = actions[-1].get("routes") or []
                _decel_dx, _decel_dy = 0.0, 0.0
                if len(_last_rts) >= 2:
                    _dt_tail = max(0.05, float(_last_rts[-1]["t"]) - float(_last_rts[-2]["t"]))
                    _vx_tail = (float(_last_rts[-1]["x"]) - float(_last_rts[-2]["x"])) / _dt_tail
                    _vy_tail = (float(_last_rts[-1]["y"]) - float(_last_rts[-2]["y"])) / _dt_tail
                    # Ease-out braking distance over 0.267s (average ~35% of tail speed, capped <= 26px)
                    _raw_dx = _vx_tail * 0.267 * 0.35
                    _raw_dy = _vy_tail * 0.267 * 0.35
                    _mag = math.hypot(_raw_dx, _raw_dy)
                    if _mag > 26.0:
                        _raw_dx *= 26.0 / _mag
                        _raw_dy *= 26.0 / _mag
                    _nx1, _ny1 = _clamp_front_grass(sx1 + _raw_dx, sy1 + _raw_dy)
                    _decel_dx = round(_nx1 - sx1, 2)
                    _decel_dy = round(_ny1 - sy1, 2)
                    sx1, sy1 = _nx1, _ny1
                _bind_dur = 0.267
                actions.append({
                    "action_id": "bind_run_to_idle",
                    "duration_sec": _bind_dur,
                    "view": last_view_for_post,
                    "start_frame": 1,
                    "end_frame": 8,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": 0.133, "x": round(_decel_dx * 0.72, 2), "y": round(_decel_dy * 0.72, 2)},
                        {"t": _bind_dur, "x": _decel_dx, "y": _decel_dy},
                    ],
                })
                post_dur = round(post_dur - _bind_dur, 3)

            # 2. Face the goal/ball (instead of locking sideways to CAM_side_right)
            _goal_sx, _goal_sy = pitch.logical_to_screen(effective_goal_x, 0.0)
            _post_goal_view = resolve_face_the_ball_view(
                (sx1, sy1),
                (_goal_sx, _goal_sy),
                camera_view=view_id,
                fallback_view=default_view,
                use_eight_way=True,
            )

            # 3. 1-2 closest defenders take a brief `disappointed` reaction (start_frame=48)
            if idx in disappointed_slots and post_dur >= 0.35:
                _dis_dur = round(min(0.767, post_dur), 3)
                actions.append({
                    "action_id": "disappointed",
                    "duration_sec": _dis_dur,
                    "view": _post_goal_view,
                    "start_frame": 48,
                    "end_frame": 70,
                    "loop_allowed": False,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _dis_dur, "x": 0.0, "y": 0.0}],
                })
                post_dur = round(post_dur - _dis_dur, 3)

            # 4. Remaining tail as goal-facing idle (preserve smoothed post-goal view against face-the-ball snap)
            if post_dur > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": post_dur,
                    "view": _post_goal_view,
                    "loop_allowed": True,
                    "is_view_bridge": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": post_dur, "x": 0.0, "y": 0.0}],
                })

        # Smooth any >= 90 deg view turns across action boundaries for preflight cleanliness
        if len(actions) >= 2:
            from pipeline.resolvers.ambient_actors import _smooth_ambient_action_views
            actions = _smooth_ambient_action_views(actions, allow_split=True)

        assert all(a["action_id"] not in _FORBIDDEN_AUTONOMOUS_ACTIONS for a in actions)

        entities.append({
            "entity_id": f"defense_chain_{idx}",
            "entity_type": "player",
            "player_id": pid,
            "club_id": defending_club,
            "kit_id": defending_kit,
            "view": actions[0]["view"] if actions else default_view,
            "is_ambient": True,
            "is_defense_chain": True,
            "is_contain_defender": is_contain,
            "defense_behavior_model": norm_model,
            "reaction_delay_sec": reaction_delay,
            "spawn_offset": {"x": round(sx0, 2), "y": round(sy0, 2)},
            "actions": actions,
        })

    return entities


def _pt_seg_dist_and_normal(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> tuple[float, float, float]:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        d = math.hypot(px - x1, py - y1)
        return d, ((px - x1) / d if d > 1e-6 else 0.0), ((py - y1) / d if d > 1e-6 else 1.0)
    u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    cx, cy = x1 + u * dx, y1 + u * dy
    vx, vy = px - cx, py - cy
    d = math.hypot(vx, vy)
    if d > 1e-6:
        return d, vx / d, vy / d
    seg_len = math.sqrt(l2)
    return 0.0, -dy / seg_len, dx / seg_len


def attach_defense_behavior_to_timeline(
    timeline: dict[str, Any],
    playbook: Any,
    pitch: Any,
    *,
    view_id: str,
    is_front: bool,
    is_away_goal: bool = False,
    total_duration: float = 4.0,
    set_piece_type: str = "corner",
    t_kick: float = 0.0,
    t_goal: float | None = None,
    corner_side: str | None = None,
    project_root: Optional[Path] = None,
) -> list[str]:
    """Attaches Layer-3 `defense_behavior` entities to a Corner/Freekick timeline.

    Honors `playbook.defense_behavior_model` strictly:
      - Explicit `"none"` -> spawns 0 `is_defense_chain` entities.
      - Explicit `"corner_box_defense"` / `"compact_back4"` / `"low_block"` / `"high_press_recovery"` -> builds that exact model.
      - `None` (unset) -> defaults to `"corner_box_defense"` when `ambient_crowd != "off"`, or skips when `ambient_crowd == "off"`.
    """
    raw_model = getattr(playbook, "defense_behavior_model", None)
    if raw_model is None:
        amb = str(getattr(playbook, "ambient_crowd", "off") or "off").strip().lower()
        if amb in ("off", "none", "false", ""):
            return []
        eff_model = "corner_box_defense"
    else:
        eff_model = normalize_defense_behavior_model(raw_model, default="corner_box_defense")
        if eff_model == "none":
            return []

    home_c = str(getattr(playbook, "home_team", "") or "").strip().lower()
    away_c = str(getattr(playbook, "away_team", "") or "").strip().lower()
    atk_c = str(getattr(playbook, "attacking_team", "") or home_c or "").strip().lower()
    def_club = str(getattr(playbook, "defending_team", "") or "").strip().lower()
    if def_club == "portugal" and away_c and away_c != "portugal":
        def_club = away_c
    if not def_club or (atk_c and def_club == atk_c):
        def_club = (away_c if (atk_c == home_c and away_c) else (home_c or away_c)) or "vfb_stuttgart"

    def_kit = (
        str(getattr(playbook, "home_kit", "home") or "home")
        if (home_c and def_club == home_c)
        else str(getattr(playbook, "away_kit", "away") or "away")
    )

    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
    try:
        from config.path_resolver import normalize_face_mode, resolve_actions_output_dir
        eff_face_mode = normalize_face_mode(
            (timeline.get("render") or {}).get("face_mode")
            or getattr(playbook, "face_mode", None)
            or "stylized"
        )
        act_root = resolve_actions_output_dir(root, face_mode=eff_face_mode)
        if def_club and not (act_root / def_club / def_kit).exists():
            if (act_root / def_club / "home").exists():
                def_kit = "home"
    except Exception:
        eff_face_mode = "stylized"

    # Candidate pool: prefer ready sprite roster from ambient_actors, fallback to club.json
    cand_pool: list[str] = []
    try:
        from pipeline.resolvers.ambient_actors import _get_ready_outfield_players
        ready = _get_ready_outfield_players(def_club, def_kit, root, role="defender", face_mode=eff_face_mode)
        for pid, _, _ in ready:
            if pid and pid not in cand_pool:
                cand_pool.append(str(pid))
    except Exception:
        pass
    if not cand_pool:
        roster, _, _ = load_club_defense_roster_and_heights(def_club, project_root=root)
        cand_pool = list(roster)
    if not cand_pool:
        return []

    used_pids: set[str] = set()
    attacker_positions: list[tuple[float, float]] = []
    for ent in (timeline.get("entities") or []):
        pid = str(ent.get("player_id") or "").strip().lower()
        if pid:
            used_pids.add(pid)
        ent_club = str(ent.get("club_id") or "").strip().lower()
        eid_l = str(ent.get("entity_id") or "").strip().lower()
        is_atk_ent = (
            (ent_club and ent_club != def_club)
            or any(k in eid_l for k in ("striker", "shooter", "kicker", "passer", "attacker"))
        )
        if ent.get("entity_type") == "player" and is_atk_ent and "gk" not in eid_l and "wall" not in eid_l:
            sp = ent.get("spawn_offset") or {}
            if "x" in sp and "y" in sp:
                try:
                    alx, aly = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
                    attacker_positions.append((round(float(alx), 2), round(float(aly), 2)))
                except Exception:
                    pass
    cast = getattr(playbook, "cast", None)
    if cast:
        for attr in ("shooter", "gk", "passer", "striker", "kicker", "defender", "attacker"):
            pv = getattr(cast, attr, None)
            if pv:
                used_pids.add(str(pv).strip().lower())
        for attr in ("wall", "defenders"):
            arr = getattr(cast, attr, None)
            if isinstance(arr, list):
                for pv in arr:
                    if pv:
                        used_pids.add(str(pv).strip().lower())

    ball_kfs: list[dict[str, Any]] = []
    flight_segments: list[tuple[float, float, float, float]] = []
    for pr in (timeline.get("props") or []):
        if pr.get("prop_entity_id") == "ball" or str(pr.get("prop_id", "")).startswith("ball"):
            for seg in (pr.get("mode_timeline") or []):
                seg_t0 = float(seg.get("t_start", 0.0))
                pts = (seg.get("anim") or {}).get("pos") or []
                for bk in pts:
                    gy = bk.get("ground_y")
                    eff_y = float(gy if gy is not None else bk["y"])
                    ball_kfs.append({
                        "t": round(seg_t0 + float(bk.get("t", 0.0)), 3),
                        "x": float(bk["x"]),
                        "y": eff_y,
                        "ground_y": eff_y,
                    })
                if seg.get("prop_mode_id") in ("ball_flight", "ball_cross_arc"):
                    for i in range(len(pts) - 1):
                        x1, y1 = float(pts[i]["x"]), float(pts[i]["y"])
                        x2, y2 = float(pts[i + 1]["x"]), float(pts[i + 1]["y"])
                        if math.hypot(x2 - x1, y2 - y1) > 1.0:
                            flight_segments.append((x1, y1, x2, y2))
            break

    goal_x = -52.5 if is_front else (52.5 if is_away_goal else -52.5)
    ge = timeline.get("goal_event") or {}
    eff_t_goal = t_goal if t_goal is not None else (float(ge["t_goal"]) if ge.get("t_goal") else None)
    line_offset = clamp_defense_line_offset(getattr(playbook, "defense_line_offset_m", 0.0) or 0.0)

    shot_corridor_world: tuple[tuple[float, float], tuple[float, float]] | None = None
    if ball_kfs:
        b0_lx, b0_ly = _sample_ball_logical(ball_kfs, pitch, 0.0)
        shot_corridor_world = ((b0_lx, b0_ly), (goal_x, 0.0))

    has_matchup_ent = any(e.get("is_defender_matchup") for e in (timeline.get("entities") or []))
    eff_max_defenders: Optional[int] = None
    if eff_model == "corner_box_defense" and str(set_piece_type or "").lower() in ("corner", "corner_short"):
        # 5 core zonal slots when a 1v1 defender_matchup is already in the box (6 defenders total,
        # preventing 9:16 right-side crowding & keeping composite layer count lean), else 6.
        eff_max_defenders = 5 if has_matchup_ent else 6

    new_ents = build_defense_behavior_entities(
        model=eff_model,
        line_offset_m=line_offset,
        pitch=pitch,
        ball_keyframes=ball_kfs,
        duration_sec=total_duration,
        defending_club=def_club,
        defending_kit=def_kit,
        used_player_ids=used_pids,
        candidate_pool=cand_pool,
        goal_x=goal_x,
        is_front=is_front,
        view_id=view_id,
        shot_corridor_world=shot_corridor_world,
        t_kick=t_kick,
        t_goal=eff_t_goal,
        corner_side=corner_side,
        attacker_positions=attacker_positions or None,
        project_root=root,
        set_piece_type=set_piece_type,
        max_defenders=eff_max_defenders,
    )

    # Ensure no defense chain defender spawns directly on a ball flight segment (< 95 px)
    # OR overlaps any existing hero/matchup entity or sibling defender (< 44 px screen distance).
    if new_ents:
        fixed_pts: list[tuple[float, float, bool]] = []
        for ex in (timeline.get("entities") or []):
            if ex.get("entity_type") == "player":
                ex_sp = ex.get("spawn_offset") or {}
                if "x" in ex_sp and "y" in ex_sp:
                    _is_wall_ex = bool(ex.get("is_wall")) or "wall" in str(ex.get("entity_id") or "").lower()
                    fixed_pts.append((float(ex_sp["x"]), float(ex_sp["y"]), _is_wall_ex))

        min_y_scr = 720.0 if is_front else 440.0
        if is_front and str(set_piece_type or "").lower() == "freekick_cross":
            # Never push a freekick-cross defender upward (closer to goal) past the offside line
            for ex in (timeline.get("entities") or []):
                if str(ex.get("entity_id") or "").lower() == "player_striker":
                    _st_sp = ex.get("spawn_offset") or {}
                    if "y" in _st_sp:
                        min_y_scr = max(min_y_scr, float(_st_sp["y"]) - 12.0)
                    break
        max_y_scr = (1360.0 if str(set_piece_type or "").lower().startswith("freekick") else 1140.0) if is_front else 1260.0
        for _ in range(6):
            moved_any = False
            # 1. Ball flight corridor clearance (>= 95 px)
            if flight_segments:
                for ent in new_ents:
                    sp = ent.get("spawn_offset")
                    if not isinstance(sp, dict):
                        continue
                    sx, sy = float(sp.get("x", 0.0)), float(sp.get("y", 0.0))
                    worst_d = 1e9
                    worst_nx, worst_ny = 0.0, 1.0
                    for x1, y1, x2, y2 in flight_segments:
                        d_seg, nx, ny = _pt_seg_dist_and_normal(sx, sy, x1, y1, x2, y2)
                        if d_seg < worst_d:
                            worst_d, worst_nx, worst_ny = d_seg, nx, ny
                    if worst_d < 95.0:
                        push = 98.0 - worst_d
                        sp["x"] = round(max(100.0, min(2460.0, sx + worst_nx * push)), 2)
                        sp["y"] = round(max(min_y_scr, min(max_y_scr, sy + worst_ny * push)), 2)
                        moved_any = True
            # 2. Clearance from fixed hero/GK/wall/matchup entities (>= 46 px; >= 96 px from wall on freekick_direct)
            _wall_clear_px = 96.0 if str(set_piece_type or "").lower() == "freekick_direct" else 46.0
            for ent in new_ents:
                sp = ent.get("spawn_offset")
                if not isinstance(sp, dict):
                    continue
                sx, sy = float(sp.get("x", 0.0)), float(sp.get("y", 0.0))
                for fx, fy, is_wall_fx in fixed_pts:
                    min_clr = _wall_clear_px if is_wall_fx else 46.0
                    d = math.hypot(sx - fx, sy - fy)
                    if d < min_clr:
                        ux = (sx - fx) / d if d > 1e-4 else 0.0
                        uy = (sy - fy) / d if d > 1e-4 else 1.0
                        push = (min_clr + 2.0) - d
                        sx = max(100.0, min(2460.0, sx + ux * push))
                        sy = max(min_y_scr, min(max_y_scr, sy + uy * push))
                        sp["x"] = round(sx, 2)
                        sp["y"] = round(sy, 2)
                        moved_any = True
            # 3. Pairwise clearance between defense chain entities (>= 46 px)
            for i in range(len(new_ents)):
                spi = new_ents[i].get("spawn_offset")
                if not isinstance(spi, dict):
                    continue
                for j in range(i + 1, len(new_ents)):
                    spj = new_ents[j].get("spawn_offset")
                    if not isinstance(spj, dict):
                        continue
                    dx = float(spj["x"]) - float(spi["x"])
                    dy = float(spj["y"]) - float(spi["y"])
                    d = math.hypot(dx, dy)
                    if d < 54.0:
                        ux = dx / d if d > 1e-4 else 0.0
                        uy = dy / d if d > 1e-4 else 1.0
                        half_push = (56.0 - d) * 0.52
                        spi["x"] = round(max(100.0, min(2460.0, float(spi["x"]) - ux * half_push)), 2)
                        spi["y"] = round(max(min_y_scr, min(max_y_scr, float(spi["y"]) - uy * half_push)), 2)
                        spj["x"] = round(max(100.0, min(2460.0, float(spj["x"]) + ux * half_push)), 2)
                        spj["y"] = round(max(min_y_scr, min(max_y_scr, float(spj["y"]) + uy * half_push)), 2)
                        moved_any = True
            if not moved_any:
                break

    timeline.setdefault("entities", []).extend(new_ents)
    return [str(e.get("player_id") or "").strip().lower() for e in new_ents if e.get("player_id")]
