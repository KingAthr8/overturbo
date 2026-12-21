"""Autonomous Set-Piece Attacking Support Bots (Off-Ball Attackers for Corners / Free Kicks).

Spawns 3-4 unique outfield teammates of the attacking team in staggered penalty-box
zones so the primary scorer never stands alone against 6-7 set-piece defenders.

Design invariants:
  - Strict ownership: excludes GK, corner taker, striker, all explicit `player_tracks`,
    and all defensive entities (0 duplicates).
  - Canonical FIFA world coordinates `(lx, ly)` with >= 1.8 m spacing from existing
    players and clear of the striker's finish corridor.
  - Multi-View safe: 3-phase behavior (pre-kick `idle` facing corner flag -> staggered
    decoy run -> post-goal `idle` facing ball/goal) with 8-way `CAM_*` and relative routes.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

from pipeline.resolvers.defense_behavior import (
    _pick_8way_cam_view,
    _sample_ball_logical,
    _sample_ball_screen,
)


def _point_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))


def build_corner_attack_support_entities(
    *,
    pitch: Any,
    ball_keyframes: list[dict[str, Any]],
    duration_sec: float,
    attacking_club: str,
    attacking_kit: str,
    used_player_ids: Iterable[str],
    candidate_pool: list[str],
    existing_world_positions: Iterable[tuple[float, float]] = (),
    goal_x: float = -52.5,
    is_front: bool = True,
    shot_corridor_world: tuple[tuple[float, float], tuple[float, float]] | None = None,
    t_kick: float = 0.0,
    t_goal: float | None = None,
    corner_side: str | None = None,
) -> list[dict[str, Any]]:
    """Build 3-4 unique staggered off-ball attacking support bots for corner kicks."""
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
    available = [
        str(p).strip().lower()
        for p in candidate_pool
        if str(p).strip() and str(p).strip().lower() not in blocked
    ]
    if not available:
        return []

    chosen_players = available[:4]

    # Chirality SSOT (pitch.py): goal at +52.5 (side_view:away) -> right=+ly; goal at -52.5 (front_view & side_view:home) -> right=-ly.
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

    t_kick_clamped = max(0.0, min(dur - 0.30, float(t_kick or 0.0)))
    t_goal_clamped = (
        max(0.30, min(dur, float(t_goal)))
        if (t_goal is not None and float(t_goal) > 0.0)
        else None
    )
    t_active_end = (
        t_goal_clamped
        if (t_goal_clamped is not None and t_goal_clamped > t_kick_clamped + 0.20)
        else dur
    )

    # (role, start_depth_m, start_ly_m, end_depth_m, end_ly_m, delay_s, run_dur_s)
    attack_roles: list[tuple[str, float, float, float, float, float, float]] = [
        ("atk_near_post_run", 11.8,  side_sign * 5.8,  6.8,  side_sign * 4.6, 0.08, 1.15),
        ("atk_far_post_run",  13.2, -side_sign * 6.2,  7.8, -side_sign * 5.0, 0.14, 1.25),
        ("atk_pen_zone",      12.4,  side_sign * 1.6, 10.6,  side_sign * 0.8, 0.10, 0.90),
        ("atk_box_edge",      16.2, -side_sign * 2.4, 15.6, -side_sign * 1.4, 0.18, 0.80),
    ]

    def _clamp_grass(sx_val: float, sy_val: float) -> tuple[float, float]:
        if is_front:
            return (
                round(max(140.0, min(2420.0, float(sx_val))), 2),
                round(max(712.0, min(1140.0, float(sy_val))), 2),
            )
        return (
            round(max(80.0, min(2480.0, float(sx_val))), 2),
            round(max(420.0, min(1280.0, float(sy_val))), 2),
        )

    default_view = "CAM_back" if is_front else ("CAM_side_left" if outward_sign > 0 else "CAM_side_right")
    occupied_world: list[tuple[float, float]] = [(float(px), float(py)) for px, py in existing_world_positions]

    def _nudge_clear(lx: float, ly: float) -> tuple[float, float]:
        cur_lx, cur_ly = lx, ly
        if shot_corridor_world is not None:
            (cx1, cy1), (cx2, cy2) = shot_corridor_world
            if _point_seg_dist(cur_lx, cur_ly, cx1, cy1, cx2, cy2) < 1.9:
                nudge_dir = 1.0 if (cur_ly - cy1) >= 0.0 else -1.0
                cur_ly = max(-30.0, min(30.0, cur_ly + nudge_dir * 2.2))
        for _ in range(3):
            moved = False
            for ox, oy in occupied_world:
                if math.hypot(cur_lx - ox, cur_ly - oy) < 1.8:
                    cur_ly = max(-30.0, min(30.0, cur_ly + (1.9 if cur_ly >= oy else -1.9)))
                    moved = True
            if not moved:
                break
        return round(cur_lx, 2), round(cur_ly, 2)

    def _ball_facing_view(px: float, py: float, t_q: float) -> str:
        b_pt = _sample_ball_screen(ball_keyframes, t_q)
        if b_pt is None:
            return default_view
        return _pick_8way_cam_view(b_pt[0] - px, b_pt[1] - py, default_view)

    entities: list[dict[str, Any]] = []

    for idx, pid in enumerate(chosen_players):
        role_name, d0, ly0_raw, d1, ly1_raw, delay_s, max_run_s = attack_roles[idx]
        lx0, ly0 = _nudge_clear(effective_goal_x + outward_sign * d0, ly0_raw)
        lx1, ly1 = _nudge_clear(effective_goal_x + outward_sign * d1, ly1_raw)
        occupied_world.append((lx0, ly0))
        occupied_world.append((lx1, ly1))

        sx0, sy0 = _clamp_grass(*pitch.logical_to_screen(lx0, ly0))
        sx1, sy1 = _clamp_grass(*pitch.logical_to_screen(lx1, ly1))
        dx_scr, dy_scr = round(sx1 - sx0, 2), round(sy1 - sy0, 2)

        pre_dur = round(min(t_active_end - 0.15, t_kick_clamped + delay_s), 3) if t_kick_clamped > 0.05 else 0.0
        pre_view = _ball_facing_view(sx0, sy0, 0.0)
        avail_active = round(max(0.15, t_active_end - pre_dur), 3)
        run_dur = round(min(avail_active, max_run_s), 3)
        hold_mid_dur = round(max(0.0, avail_active - run_dur), 3)

        actions: list[dict[str, Any]] = []
        if pre_dur > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": pre_dur,
                "view": pre_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": pre_dur, "x": 0.0, "y": 0.0}],
            })

        if math.hypot(dx_scr, dy_scr) >= 8.0 and run_dur >= 0.15:
            run_view = _pick_8way_cam_view(dx_scr, dy_scr, pre_view)
            actions.append({
                "action_id": "fast_run",
                "duration_sec": run_dur,
                "view": run_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": run_dur, "x": dx_scr, "y": dy_scr}],
            })
            if hold_mid_dur > 0.05:
                mid_view = _ball_facing_view(sx1, sy1, min(dur, pre_dur + run_dur + hold_mid_dur * 0.5))
                actions.append({
                    "action_id": "idle",
                    "duration_sec": hold_mid_dur,
                    "view": mid_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": hold_mid_dur, "x": 0.0, "y": 0.0}],
                })
        else:
            actions.append({
                "action_id": "idle",
                "duration_sec": avail_active,
                "view": _ball_facing_view(sx0, sy0, (pre_dur + t_active_end) * 0.5),
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": avail_active, "x": 0.0, "y": 0.0}],
            })

        post_dur = round(dur - t_active_end, 3)
        if t_goal_clamped is not None and post_dur > 0.05:
            post_view = _ball_facing_view(sx1, sy1, t_active_end)
            actions.append({
                "action_id": "idle",
                "duration_sec": post_dur,
                "view": post_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": post_dur, "x": 0.0, "y": 0.0}],
            })

        entities.append({
            "entity_id": f"attack_support_{idx}",
            "entity_type": "player",
            "player_id": pid,
            "club_id": attacking_club,
            "kit_id": attacking_kit,
            "view": actions[0]["view"] if actions else pre_view,
            "is_ambient": True,
            "is_attack_support": True,
            "attack_role": role_name,
            "spawn_offset": {"x": round(sx0, 2), "y": round(sy0, 2)},
            "actions": actions,
        })

    return entities
