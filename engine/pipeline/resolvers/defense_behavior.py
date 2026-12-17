"""Deterministic defensive chain behavior models (Weg B).

Active duels and key defenders are owned exclusively by explicit `player_tracks`.
This module generates the remaining defensive block ("Restverteidigung") using
one of four deterministic, ball-oriented behavior models:
  - "none": no automatic defensive chain
  - "compact_back4": ball-oriented 4-man backline with defensive sickle (Abwehrsichel)
  - "low_block": compact 4+1 penalty-box block around 16-18 m
  - "high_press_recovery": high line (35-40 m) with coordinated recovery sprints
"""
from __future__ import annotations

import math
from typing import Any, Iterable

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
) -> list[dict[str, Any]]:
    """Generate deterministic, non-overlapping defensive chain entities."""
    norm_model = normalize_defense_behavior_model(model, default="compact_back4")
    if norm_model == "none":
        return []

    offset_m = clamp_defense_line_offset(line_offset_m)
    dur = max(1.0, float(duration_sec or 4.0))
    # In front_view, the defended goal is ALWAYS at the top of the frame (y ~ 706px -> lx ~ -52.5m),
    # regardless of whether goal_side is "home" or "away".
    if is_front:
        try:
            g_lx, _ = pitch.screen_to_logical(1280.0, 706.0)
            effective_goal_x = float(g_lx)
        except Exception:
            effective_goal_x = -52.5
    else:
        effective_goal_x = float(goal_x)
    # Direction pointing AWAY from own goal into the pitch (+1 when goal_x < 0, -1 when > 0)
    outward_sign = 1.0 if effective_goal_x < 0 else -1.0

    # Strict ownership: never clone or overwrite any player already used in tracks/cast/tackles
    blocked = {str(p).strip().lower() for p in used_player_ids if p}
    available = [
        str(p).strip().lower()
        for p in candidate_pool
        if str(p).strip() and str(p).strip().lower() not in blocked
    ]
    if not available:
        return []

    # Sample ball trajectory in logical FIFA meters
    b0_lx, b0_ly = _sample_ball_logical(ball_keyframes, pitch, 0.0)
    bm_lx, bm_ly = _sample_ball_logical(ball_keyframes, pitch, dur * 0.5)
    be_lx, be_ly = _sample_ball_logical(ball_keyframes, pitch, dur)

    if is_front:
        # Front-view perspective homography maps y=706px..1140px to ~0m..16.5m from goal.
        # Keep all 3 models cleanly between the attackers and the top goal (y=706px) with compact
        # box-centered spacing so 2-3 defenders stay visible inside the dynamic 9:16 camera window.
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
        elif norm_model == "corner_box_defense":
            base_depth = max(5.2, min(max_vis_depth - 4.0, 7.0 + offset_m * 0.4))
            lateral_slots = [-5.8, -1.9, 1.9, 5.8]
            shift_factor = 0.22
            shift_clamp = 3.2
            step_out_m = 0.6
            neighbor_tuck_m = -0.2
            far_av_inward = 0.90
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
        lateral_slots = [-9.5, -3.2, 3.2, 9.5, 0.0]  # 4er-Kette + zentraler Sechser
        shift_factor = 0.20
        shift_clamp = 6.5
        step_out_m = 0.9
        neighbor_tuck_m = -0.3
        far_av_inward = 0.92
        move_action = "jockey_defend"
    elif norm_model == "corner_box_defense":
        base_depth = max(7.0, min(14.0, 9.5 + offset_m))
        lateral_slots = [-8.0, -2.6, 2.6, 8.0]
        shift_factor = 0.22
        shift_clamp = 5.0
        step_out_m = 0.6
        neighbor_tuck_m = -0.2
        far_av_inward = 0.90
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

    # Detect line breach time for high_press_recovery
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
        is_end_phase: bool = False,
    ) -> tuple[float, float]:
        is_dm = (norm_model == "low_block" and slot_idx == 4)
        base_y = lateral_slots[slot_idx]
        shift_y = max(-shift_clamp, min(shift_clamp, ball_ly * shift_factor))
        ly = base_y + shift_y

        # Determine ball-nearest defender in the 4-man line for Abwehrsichel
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
                # Far-side fullback tucks inward
                ly = base_y * far_av_inward + shift_y

        # Real depth drop-off toward goal during the attack phase (prevents flat dy=0 lateral slide)
        if norm_model == "compact_back4":
            if is_end_phase:
                min_drop = 2.6 if is_front else 3.0
                ball_drop = max(min_drop, min(4.5, (base_depth + 4.0 - ball_dist_to_goal) * 0.45))
                depth = max(5.2 if is_front else 11.0, depth - ball_drop)
            elif ball_dist_to_goal < base_depth + 4.0:
                drop = min(3.5, (base_depth + 4.0 - ball_dist_to_goal) * 0.30)
                depth = max(6.5 if is_front else 11.0, depth - drop)
        elif norm_model in ("low_block", "corner_box_defense") and is_end_phase:
            depth = max(4.5 if is_front else 9.0, depth - (1.8 if is_front else 2.0))
        elif norm_model == "high_press_recovery" and recovery:
            # Sprint back toward goal, staying behind ball/shooter without overtaking/tackling
            target_depth = max(6.0 if is_front else 10.0, min(depth - 4.0, ball_dist_to_goal + 3.5))
            depth = target_depth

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

    t_kick_clamped = max(0.0, min(dur - 0.2, float(t_kick or 0.0)))
    t_goal_clamped = (
        max(0.2, min(dur, float(t_goal)))
        if (t_goal is not None and float(t_goal) > 0.0)
        else None
    )

    for idx, pid in enumerate(chosen_players):
        lx0, ly0 = _slot_world(idx, b0_lx, b0_ly, recovery=False)
        if shot_corridor_world is not None:
            (cx1, cy1), (cx2, cy2) = shot_corridor_world
            if _point_seg_dist(lx0, ly0, cx1, cy1, cx2, cy2) < 2.1:
                nudge_dir = 1.0 if (ly0 - cy1) >= 0.0 else -1.0
                ly0 = round(max(-31.0, min(31.0, ly0 + nudge_dir * 2.4)), 2)
        sx0, sy0 = _clamp_front_grass(*pitch.logical_to_screen(lx0, ly0))

        def _ball_facing_view(def_x: float, def_y: float, t_q: float) -> str:
            b_pt = _sample_ball_screen(ball_keyframes, t_q)
            if b_pt is None:
                return default_view
            return _pick_8way_cam_view(b_pt[0] - def_x, b_pt[1] - def_y, default_view)

        if norm_model == "corner_box_defense":
            # 3-Phase corner box defense:
            # 1) Pre-kick (0 .. t_kick): stationary zonal/man-marking in idle facing the ball (corner flag)
            # 2) Active flight & 2nd ball (t_kick .. t_active_end): controlled shift toward ball/2nd-ball
            # 3) Post-goal (t_active_end .. dur): stop moving and hold idle facing ball/goal
            t_active_end = (
                t_goal_clamped
                if (t_goal_clamped is not None and t_goal_clamped > t_kick_clamped + 0.1)
                else dur
            )
            ball_end_lx, ball_end_ly = _sample_ball_logical(ball_keyframes, pitch, t_active_end)
            lx_end, ly_end = _slot_world(idx, ball_end_lx, ball_end_ly, recovery=False, is_end_phase=True)
            sx1, sy1 = _clamp_front_grass(*pitch.logical_to_screen(lx_end, ly_end))
            dx_scr, dy_scr = round(sx1 - sx0, 2), round(sy1 - sy0, 2)
            pre_view = _ball_facing_view(sx0, sy0, 0.0)
            mid_t = round((t_kick_clamped + t_active_end) * 0.5, 3)
            act_id = move_action if math.hypot(dx_scr, dy_scr) >= 6.0 else "idle"
            move_view = (
                _pick_8way_cam_view(dx_scr, dy_scr, pre_view)
                if act_id != "idle"
                else _ball_facing_view(sx0, sy0, mid_t)
            )
            post_view = _ball_facing_view(sx1, sy1, t_active_end)
            actions = []
            if t_kick_clamped > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": round(t_kick_clamped, 3),
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": round(t_kick_clamped, 3), "x": 0.0, "y": 0.0},
                    ],
                })
            active_dur = round(max(0.2, t_active_end - t_kick_clamped), 3)
            actions.append({
                "action_id": act_id,
                "duration_sec": active_dur,
                "view": move_view,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": active_dur, "x": dx_scr, "y": dy_scr},
                ],
            })
            post_dur = round(dur - t_active_end, 3)
            if t_goal_clamped is not None and post_dur > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": post_dur,
                    "view": post_view,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": post_dur, "x": 0.0, "y": 0.0},
                    ],
                })
        elif norm_model == "high_press_recovery" and t_breach is not None:
            t_active_end = (
                t_goal_clamped
                if (t_goal_clamped is not None and t_goal_clamped > t_breach + 0.1)
                else dur
            )
            lx1, ly1 = _slot_world(idx, be_lx, be_ly, recovery=True)
            sx1, sy1 = _clamp_front_grass(*pitch.logical_to_screen(lx1, ly1))
            dx_scr, dy_scr = round(sx1 - sx0, 2), round(sy1 - sy0, 2)
            actions = []
            if t_breach > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": round(t_breach, 3),
                    "view": _ball_facing_view(sx0, sy0, 0.0),
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_breach, 3), "x": 0.0, "y": 0.0}],
                })
            sprint_dur = round(max(0.4, t_active_end - t_breach), 3)
            sprint_view = _pick_cam_view(dx_scr, dy_scr, is_front, default_view)
            actions.append({
                "action_id": "fast_run",
                "duration_sec": sprint_dur,
                "view": sprint_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": sprint_dur, "x": dx_scr, "y": dy_scr}],
            })
            post_dur = round(dur - t_active_end, 3)
            if t_goal_clamped is not None and post_dur > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": post_dur,
                    "view": _ball_facing_view(sx1, sy1, t_active_end),
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": post_dur, "x": 0.0, "y": 0.0}],
                })
        else:
            t_active_end = (
                t_goal_clamped
                if (t_goal_clamped is not None and t_goal_clamped > 0.25)
                else dur
            )
            lx_end, ly_end = _slot_world(idx, be_lx, be_ly, recovery=False, is_end_phase=True)
            sx1, sy1 = _clamp_front_grass(*pitch.logical_to_screen(lx_end, ly_end))
            dx_scr, dy_scr = round(sx1 - sx0, 2), round(sy1 - sy0, 2)
            move_view = _pick_cam_view(dx_scr, dy_scr, is_front, default_view)
            act_id = move_action if math.hypot(dx_scr, dy_scr) >= 6.0 else "idle"
            actions = [{
                "action_id": act_id,
                "duration_sec": round(t_active_end, 3),
                "view": move_view if act_id != "idle" else _ball_facing_view(sx0, sy0, 0.0),
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_active_end, 3), "x": dx_scr, "y": dy_scr}],
            }]
            post_dur = round(dur - t_active_end, 3)
            if t_goal_clamped is not None and post_dur > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": post_dur,
                    "view": _ball_facing_view(sx1, sy1, t_active_end),
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": post_dur, "x": 0.0, "y": 0.0}],
                })

        # Safety invariant: never emit autonomous tackle actions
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
            "spawn_offset": {"x": round(sx0, 2), "y": round(sy0, 2)},
            "actions": actions,
        })

    return entities
