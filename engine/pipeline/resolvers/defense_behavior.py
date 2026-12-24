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
DEFENSE_REACTION_MAX_SEC: float = 0.25
DEFENSE_SAMPLE_DT_SEC: float = 0.30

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


def _sample_ball_logical(
    ball_keyframes: list[dict[str, Any]],
    pitch: Any,
    t_query: float,
) -> tuple[float, float]:
    if not ball_keyframes:
        return 0.0, 0.0
    if t_query <= float(ball_keyframes[0].get("t", 0.0)):
        sx, sy = float(ball_keyframes[0]["x"]), float(ball_keyframes[0]["y"])
    elif t_query >= float(ball_keyframes[-1].get("t", 0.0)):
        sx, sy = float(ball_keyframes[-1]["x"]), float(ball_keyframes[-1]["y"])
    else:
        sx, sy = float(ball_keyframes[0]["x"]), float(ball_keyframes[0]["y"])
        for a, b in zip(ball_keyframes, ball_keyframes[1:]):
            t0, t1 = float(a.get("t", 0.0)), float(b.get("t", 0.0))
            if t0 <= t_query <= t1:
                u = (t_query - t0) / max(1e-6, t1 - t0)
                sx = float(a["x"]) + u * (float(b["x"]) - float(a["x"]))
                sy = float(a["y"]) + u * (float(b["y"]) - float(a["y"]))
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
        return float(ball_keyframes[0]["x"]), float(ball_keyframes[0]["y"])
    if t_query >= float(ball_keyframes[-1].get("t", 0.0)):
        return float(ball_keyframes[-1]["x"]), float(ball_keyframes[-1]["y"])
    for a, b in zip(ball_keyframes, ball_keyframes[1:]):
        t0, t1 = float(a.get("t", 0.0)), float(b.get("t", 0.0))
        if t0 <= t_query <= t1:
            u = (t_query - t0) / max(1e-6, t1 - t0)
            return (
                float(a["x"]) + u * (float(b["x"]) - float(a["x"])),
                float(a["y"]) + u * (float(b["y"]) - float(a["y"])),
            )
    return float(ball_keyframes[0]["x"]), float(ball_keyframes[0]["y"])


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
                des_lx, des_ly, attacker_positions, effective_goal_x, outward_sign, min_clear_m=1.35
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
    project_root: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Decoupled Set-Piece Corner Defense Builder (6-7 staggered defenders, NO back4 line!).

    Roles (staggered across 5m-box, 11m-zone, and 16m-edge in canonical FIFA meters):
      1. near_post        (~2.6 m depth, near 5m post): anchors near post, minimal shift
      2. six_yard_center  (~5.2 m depth, 5m center): shifts compactly toward ball zone (tallest)
      3. far_post         (~5.6 m depth, far 5m post): guards back post (aerial priority)
      4. pen_spot_near    (~9.4 m depth, near 11m): marks near penalty-spot corridor (aerial)
      5. pen_spot_far     (~10.6 m depth, far 11m): marks far penalty-spot corridor (aerial)
      6. box_edge_near    (~13.8 m depth, near 16m edge): steps out on 2nd-ball clearance
      7. box_edge_center  (~15.2 m depth, central 16m edge): secures central Rückraum / rebound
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
    corner_roles: list[tuple[str, float, float, float, float, float, float]] = [
        ("near_post",       2.6,  side_sign * 4.4,  0.12, 0.04, 0.05, 0.6),
        ("six_yard_center", 5.2, -side_sign * 0.6,  0.08, 0.14, 0.18, 2.2),
        ("far_post",        5.6, -side_sign * 4.6,  0.14, 0.12, 0.16, 2.0),
        ("pen_spot_near",   9.4,  side_sign * 2.8,  0.08, 0.18, 0.22, 2.8),
        ("pen_spot_far",   10.6, -side_sign * 3.2,  0.18, 0.16, 0.20, 2.5),
        ("box_edge_near",  13.8,  side_sign * 5.2,  0.10, 0.22, 0.28, 2.2),
        ("box_edge_center",15.2, -side_sign * 1.4,  0.22, 0.20, 0.24, 1.4),
    ]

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
            return (
                round(max(140.0, min(2420.0, float(sx_val))), 2),
                round(max(715.0, min(1140.0, float(sy_val))), 2),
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
            if _point_seg_dist(lx0, ly0, cx1, cy1, cx2, cy2) < 1.8:
                nudge_dir = 1.0 if (ly0 - cy1) >= 0.0 else -1.0
                ly0 = round(max(-30.0, min(30.0, ly0 + nudge_dir * 2.0)), 2)
        if attacker_positions and role_name != "near_post":
            lx0, ly0 = _nudge_away_from_attackers(
                lx0, ly0, attacker_positions, effective_goal_x, outward_sign, min_clear_m=1.40
            )
        init_world.append([lx0, ly0])

    # 2. Iterative pairwise separation (up to 6 passes, >= 1.55 m so dodging A never pushes into B)
    min_pair_m = 1.55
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

    for idx, pid in enumerate(chosen_players):
        role_name, _, _, raw_delay_s, d_gain, y_gain, max_shift_m = corner_roles[idx]
        delay_s = round(max(DEFENSE_REACTION_MIN_SEC, min(DEFENSE_REACTION_MAX_SEC, raw_delay_s)), 3)
        lx0, ly0 = init_world[idx][0], init_world[idx][1]
        depth0 = abs(lx0 - effective_goal_x)
        sx0, sy0 = _clamp_corner_grass(*pitch.logical_to_screen(lx0, ly0))

        pre_dur = round(min(t_active_end - 0.15, t_kick_clamped + delay_s), 3) if t_kick_clamped > 0.05 else 0.0
        pre_view = _ball_facing_view(sx0, sy0, 0.0)
        mid_t = round((max(pre_dur, t_kick_clamped) + t_active_end) * 0.5, 3)

        def _corner_target_at(tq: float, _rn=role_name, _d0=depth0, _lx0=lx0, _ly0=ly0, _dg=d_gain, _yg=y_gain, _ms=max_shift_m) -> tuple[float, float]:
            if _rn == "near_post":
                return _lx0, _ly0
            bx, by = _sample_ball_logical(ball_keyframes, pitch, tq)
            dd = max(-_ms, min(_ms, (abs(bx - effective_goal_x) - _d0) * _dg))
            dy_m = max(-_ms, min(_ms, (by - _ly0) * _yg))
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
            max_speed_mps=MAX_JOCKEY_SPEED_MPS,
            attacker_positions=attacker_positions if role_name != "near_post" else None,
            effective_goal_x=effective_goal_x,
            outward_sign=outward_sign,
        )

        act_id = (
            "jockey_defend"
            if (role_name != "near_post" and move_m >= DEFENSE_MICRO_MOVE_DEADZONE_M)
            else "idle"
        )
        active_dur = round(max(0.15, t_active_end - pre_dur), 3)
        if act_id == "idle":
            active_routes = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": active_dur, "x": 0.0, "y": 0.0}]
            sx1, sy1 = sx0, sy0
            move_view = _ball_facing_view(sx0, sy0, mid_t, prev_v=pre_view, last_sw_t=0.0)
        else:
            active_routes, sx1, sy1 = _world_path_to_screen_routes(
                world_pts, pre_dur, sx0, sy0, pitch, _clamp_corner_grass
            )
            # jockey_defend ALWAYS faces the ball via resolve_face_the_ball_view (hysteresis)
            move_view = _ball_facing_view(0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1), mid_t, prev_v=pre_view, last_sw_t=0.0)
        post_view = _ball_facing_view(sx1, sy1, t_active_end, prev_v=move_view, last_sw_t=mid_t)

        actions: list[dict[str, Any]] = []
        if pre_dur > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": pre_dur,
                "view": pre_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": pre_dur, "x": 0.0, "y": 0.0}],
            })
        actions.append({
            "action_id": act_id,
            "duration_sec": active_dur,
            "view": move_view,
            "loop_allowed": True,
            "routes": active_routes,
        })
        post_dur = round(dur - t_active_end, 3)
        if t_goal_clamped is not None and post_dur > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": post_dur,
                "view": post_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": post_dur, "x": 0.0, "y": 0.0}],
            })

        assert all(a["action_id"] not in _FORBIDDEN_AUTONOMOUS_ACTIONS for a in actions)

        entities.append({
            "entity_id": f"defense_corner_{idx}",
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
    project_root: Optional[Path] = None,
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
        lateral_slots = [-13.5, -4.5, 4.5, 13.5]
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
                ly = base_y * far_av_inward + shift_y

        p_clamped = max(0.0, min(1.0, float(progress)))
        if norm_model == "compact_back4":
            if p_clamped > 0.0:
                min_drop = (2.6 if is_front else 3.0) * p_clamped
                ball_drop = max(min_drop, min(4.5, (base_depth + 4.0 - ball_dist_to_goal) * 0.45 * p_clamped))
                depth = max(5.2 if is_front else 11.0, depth - ball_drop)
            elif ball_dist_to_goal < base_depth + 4.0:
                drop = min(3.5, (base_depth + 4.0 - ball_dist_to_goal) * 0.30)
                depth = max(6.5 if is_front else 11.0, depth - drop)
        elif norm_model == "low_block" and p_clamped > 0.0:
            depth = max(4.5 if is_front else 9.0, depth - (1.8 if is_front else 2.0) * p_clamped)
        elif norm_model == "high_press_recovery" and recovery:
            target_depth = max(6.0 if is_front else 10.0, min(depth - 4.0, ball_dist_to_goal + 3.5))
            depth = depth + (target_depth - depth) * max(0.25, p_clamped)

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

    for idx, pid in enumerate(chosen_players):
        lx0, ly0, sx0, sy0, d_ball_m = slot_init_coords[idx]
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
            cap_speed = MAX_FAST_RUN_SPEED_MPS if eff_move_act == "fast_run" else MAX_JOCKEY_SPEED_MPS

        active_span = max(0.15, t_active_end - t_move_start)

        def _chain_target_at(tq: float, _idx=idx, _rec=is_recovery, _ts=t_move_start, _sp=active_span) -> tuple[float, float]:
            blx, bly = _sample_ball_logical(ball_keyframes, pitch, tq)
            prog = max(0.0, min(1.0, (tq - _ts) / _sp))
            return _slot_world(_idx, blx, bly, recovery=_rec, progress=prog)

        world_pts, move_m = _build_multipoint_world_path(
            t_start=t_move_start,
            t_end=t_active_end,
            start_lx=lx0,
            start_ly=ly0,
            target_fn=_chain_target_at,
            max_speed_mps=cap_speed,
            attacker_positions=attacker_positions,
            effective_goal_x=effective_goal_x,
            outward_sign=outward_sign,
        )

        actions: list[dict[str, Any]] = []
        if move_m < DEFENSE_MICRO_MOVE_DEADZONE_M:
            # Suppress perspective-independent micro-twitch (< 0.90 m)
            sx1, sy1 = sx0, sy0
            actions.append({
                "action_id": "idle",
                "duration_sec": round(t_active_end, 3),
                "view": pre_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_active_end, 3), "x": 0.0, "y": 0.0}],
            })
            last_view_for_post = pre_view
            last_sw_for_post = 0.0
        else:
            if t_move_start > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": t_move_start,
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_move_start, "x": 0.0, "y": 0.0}],
                })
            shift_dur = round(max(0.20, t_active_end - t_move_start), 3)
            active_routes, sx1, sy1 = _world_path_to_screen_routes(
                world_pts, t_move_start, sx0, sy0, pitch, _clamp_front_grass
            )
            if active_routes[-1]["t"] < shift_dur - 1e-3:
                active_routes.append({"t": shift_dur, "x": active_routes[-1]["x"], "y": active_routes[-1]["y"]})

            if eff_move_act == "jockey_defend":
                # jockey_defend ALWAYS faces the ball via resolve_face_the_ball_view (hysteresis)
                move_view = _ball_facing_view(
                    0.5 * (sx0 + sx1),
                    0.5 * (sy0 + sy1),
                    round(t_move_start + 0.5 * shift_dur, 3),
                    prev_v=pre_view,
                    last_sw_t=0.0,
                )
            else:
                move_view = _pick_cam_view(sx1 - sx0, sy1 - sy0, is_front, default_view)

            actions.append({
                "action_id": eff_move_act,
                "duration_sec": shift_dur,
                "view": move_view,
                "loop_allowed": True,
                "routes": active_routes,
            })
            last_view_for_post = move_view
            last_sw_for_post = t_move_start

        post_dur = round(dur - t_active_end, 3)
        if t_goal_clamped is not None and post_dur > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": post_dur,
                "view": _ball_facing_view(sx1, sy1, t_active_end, prev_v=last_view_for_post, last_sw_t=last_sw_for_post),
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": post_dur, "x": 0.0, "y": 0.0}],
            })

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
            "defense_behavior_model": norm_model,
            "reaction_delay_sec": reaction_delay,
            "spawn_offset": {"x": round(sx0, 2), "y": round(sy0, 2)},
            "actions": actions,
        })

    return entities
