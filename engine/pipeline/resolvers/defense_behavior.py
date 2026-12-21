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

DEFENSE_MICRO_MOVE_DEADZONE_PX: float = 28.0
DEFENSE_REACTION_MIN_SEC: float = 0.08
DEFENSE_REACTION_MAX_SEC: float = 0.25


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
) -> list[dict[str, Any]]:
    """Decoupled Set-Piece Corner Defense Builder (6-7 staggered defenders, NO back4 line!).

    Roles (staggered across 5m-box, 11m-zone, and 16m-edge in canonical FIFA meters):
      1. near_post        (~2.6 m depth, near 5m post): anchors near post, minimal shift
      2. six_yard_center  (~5.2 m depth, 5m center): shifts compactly toward ball zone
      3. far_post         (~5.6 m depth, far 5m post): guards back post
      4. pen_spot_near    (~9.4 m depth, near 11m): marks near penalty-spot corridor
      5. pen_spot_far     (~10.6 m depth, far 11m): marks far penalty-spot corridor
      6. box_edge_near    (~14.8 m depth, near 16m edge): steps out on 2nd-ball clearance
      7. box_edge_center  (~16.2 m depth, central 16m edge): secures central Rückraum / rebound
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
    available = [
        str(p).strip().lower()
        for p in candidate_pool
        if str(p).strip() and str(p).strip().lower() not in blocked
    ]
    if not available:
        return []

    chosen_players = available[:7]

    # Chirality SSOT (pitch.py): attacking goal at +52.5 (side_view:away) has attacker's right at +ly,
    # while attacking goal at -52.5 (front_view & side_view:home) has attacker's right at -ly.
    right_ly_sign = 1.0 if effective_goal_x > 0.0 else -1.0

    # Infer corner side ("left" vs "right") from explicit arg or initial ball position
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
    ball_mid_lx, ball_mid_ly = _sample_ball_logical(ball_keyframes, pitch, (t_kick_clamped + t_active_end) * 0.5)
    ball_end_lx, ball_end_ly = _sample_ball_logical(ball_keyframes, pitch, t_active_end)

    # (role, depth_m, lateral_m, reaction_delay_s, depth_shift_gain, lat_shift_gain, max_shift_m)
    corner_roles: list[tuple[str, float, float, float, float, float, float]] = [
        ("near_post",       2.6,  side_sign * 4.4,  0.12, 0.04, 0.05, 0.6),
        ("six_yard_center", 5.2, -side_sign * 0.6,  0.08, 0.14, 0.18, 2.2),
        ("far_post",        5.6, -side_sign * 4.6,  0.14, 0.12, 0.16, 2.0),
        ("pen_spot_near",   9.4,  side_sign * 2.8,  0.05, 0.18, 0.22, 2.8),
        ("pen_spot_far",   10.6, -side_sign * 3.2,  0.18, 0.16, 0.20, 2.5),
        ("box_edge_near",  13.8,  side_sign * 5.2,  0.10, 0.22, 0.28, 2.2),
        ("box_edge_center",15.2, -side_sign * 1.4,  0.22, 0.20, 0.24, 1.4),
    ]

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

    default_view = "CAM_front" if is_front else ("CAM_side_right" if outward_sign > 0 else "CAM_side_left")
    entities: list[dict[str, Any]] = []
    placed_world: list[tuple[float, float]] = []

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
        role_name, base_d, base_ly, delay_s, d_gain, y_gain, max_shift_m = corner_roles[idx]
        depth0 = max(2.2, base_d + offset_m * (0.25 if base_d < 6.0 else 0.45))
        lx0 = round(effective_goal_x + outward_sign * depth0, 2)
        ly0 = round(max(-30.0, min(30.0, base_ly)), 2)

        # Keep clear of direct shot corridor & maintain >= 1.5 m separation from previously placed defenders
        if shot_corridor_world is not None and role_name not in ("near_post",):
            (cx1, cy1), (cx2, cy2) = shot_corridor_world
            if _point_seg_dist(lx0, ly0, cx1, cy1, cx2, cy2) < 1.8:
                nudge_dir = 1.0 if (ly0 - cy1) >= 0.0 else -1.0
                ly0 = round(max(-30.0, min(30.0, ly0 + nudge_dir * 2.0)), 2)
        for px, py in placed_world:
            if math.hypot(lx0 - px, ly0 - py) < 1.6:
                ly0 = round(max(-30.0, min(30.0, ly0 + (1.8 if ly0 >= py else -1.8))), 2)
        placed_world.append((lx0, ly0))

        sx0, sy0 = _clamp_corner_grass(*pitch.logical_to_screen(lx0, ly0))

        # Role-specific active reaction target during ball flight & 2nd ball (NOT uniform back4 slide!)
        if role_name == "near_post":
            lx1, ly1 = lx0, ly0
        elif role_name.startswith("box_edge"):
            # Rückraum defenders step toward the cleared 2nd-ball wing / edge of box (capped at 16.2 m box line)
            target_bx, target_by = ball_mid_lx, ball_mid_ly
            dd = max(-max_shift_m, min(max_shift_m, (abs(target_bx - effective_goal_x) - depth0) * d_gain))
            dy_m = max(-max_shift_m, min(max_shift_m, (target_by - ly0) * y_gain))
            lx1 = round(effective_goal_x + outward_sign * max(11.0, min(16.2, depth0 + dd)), 2)
            ly1 = round(max(-28.0, min(28.0, ly0 + dy_m)), 2)
        else:
            # 5m & 11m defenders shift compactly toward ball trajectory / box zone
            dd = max(-max_shift_m, min(max_shift_m, (abs(ball_end_lx - effective_goal_x) - depth0) * d_gain))
            dy_m = max(-max_shift_m, min(max_shift_m, (ball_end_ly - ly0) * y_gain))
            lx1 = round(effective_goal_x + outward_sign * max(3.5, depth0 + dd), 2)
            ly1 = round(max(-26.0, min(26.0, ly0 + dy_m)), 2)

        sx1, sy1 = _clamp_corner_grass(*pitch.logical_to_screen(lx1, ly1))
        dx_scr, dy_scr = round(sx1 - sx0, 2), round(sy1 - sy0, 2)

        pre_dur = round(min(t_active_end - 0.15, t_kick_clamped + delay_s), 3) if t_kick_clamped > 0.05 else 0.0
        pre_view = _ball_facing_view(sx0, sy0, 0.0)
        mid_t = round((max(pre_dur, t_kick_clamped) + t_active_end) * 0.5, 3)
        act_id = (
            "jockey_defend"
            if (role_name != "near_post" and math.hypot(dx_scr, dy_scr) >= DEFENSE_MICRO_MOVE_DEADZONE_PX)
            else "idle"
        )
        if act_id == "idle":
            dx_scr, dy_scr = 0.0, 0.0
            sx1, sy1 = sx0, sy0
        move_view = (
            _pick_8way_cam_view(dx_scr, dy_scr, pre_view)
            if act_id != "idle"
            else _ball_facing_view(sx0, sy0, mid_t, prev_v=pre_view, last_sw_t=0.0)
        )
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
        active_dur = round(max(0.15, t_active_end - pre_dur), 3)
        actions.append({
            "action_id": act_id,
            "duration_sec": active_dur,
            "view": move_view,
            "loop_allowed": True,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": active_dur, "x": dx_scr if act_id != "idle" else 0.0, "y": dy_scr if act_id != "idle" else 0.0},
            ],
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
) -> list[dict[str, Any]]:
    """Generate deterministic, non-overlapping defensive chain entities."""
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
        )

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

    from pipeline.resolvers.open_play_primitives import (
        FACE_BALL_HYSTERESIS_DEG,
        FACE_BALL_MIN_HOLD_SEC,
        resolve_face_the_ball_view,
    )

    # Precompute initial slots and ball-distance staggered reaction delays (0.08s..0.25s)
    # so the ball-nearest defender reacts first and far-side defenders follow slightly staggered.
    slot_init_coords: list[tuple[float, float, float, float, float]] = []
    for idx, pid in enumerate(chosen_players):
        lx0, ly0 = _slot_world(idx, b0_lx, b0_ly, recovery=False)
        if shot_corridor_world is not None:
            (cx1, cy1), (cx2, cy2) = shot_corridor_world
            if _point_seg_dist(lx0, ly0, cx1, cy1, cx2, cy2) < 2.1:
                nudge_dir = 1.0 if (ly0 - cy1) >= 0.0 else -1.0
                ly0 = round(max(-31.0, min(31.0, ly0 + nudge_dir * 2.4)), 2)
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

        if norm_model == "corner_box_defense":
            # 3-Phase corner box defense:
            # 1) Pre-kick (0 .. t_kick + reaction_delay): stationary zonal/man-marking in idle facing the ball
            # 2) Active flight & 2nd ball: controlled shift toward ball/2nd-ball (if >= deadzone)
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
            pre_dur = round(min(max(0.0, t_active_end - 0.2), t_kick_clamped + reaction_delay), 3)
            mid_t = round((pre_dur + t_active_end) * 0.5, 3)
            act_id = move_action if math.hypot(dx_scr, dy_scr) >= DEFENSE_MICRO_MOVE_DEADZONE_PX else "idle"
            if act_id == "idle":
                dx_scr, dy_scr = 0.0, 0.0
                sx1, sy1 = sx0, sy0
            move_view = (
                _pick_8way_cam_view(dx_scr, dy_scr, pre_view)
                if act_id != "idle"
                else _ball_facing_view(sx0, sy0, mid_t, prev_v=pre_view, last_sw_t=0.0)
            )
            post_view = _ball_facing_view(sx1, sy1, t_active_end, prev_v=move_view, last_sw_t=mid_t)
            actions = []
            if pre_dur > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": pre_dur,
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": pre_dur, "x": 0.0, "y": 0.0},
                    ],
                })
            active_dur = round(max(0.2, t_active_end - pre_dur), 3)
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
            pre_wait = round(min(max(0.0, t_active_end - 0.4), t_breach + reaction_delay), 3)
            pre_view = _ball_facing_view(sx0, sy0, 0.0)
            if pre_wait > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": pre_wait,
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": pre_wait, "x": 0.0, "y": 0.0}],
                })
            sprint_dur = round(max(0.4, t_active_end - pre_wait), 3)
            if math.hypot(dx_scr, dy_scr) < DEFENSE_MICRO_MOVE_DEADZONE_PX:
                dx_scr, dy_scr = 0.0, 0.0
                sx1, sy1 = sx0, sy0
                sprint_act = "idle"
                sprint_view = _ball_facing_view(sx0, sy0, pre_wait, prev_v=pre_view, last_sw_t=0.0)
            else:
                sprint_act = "fast_run"
                sprint_view = _pick_cam_view(dx_scr, dy_scr, is_front, default_view)
            actions.append({
                "action_id": sprint_act,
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
                    "view": _ball_facing_view(sx1, sy1, t_active_end, prev_v=sprint_view, last_sw_t=pre_wait),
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
            pre_view = _ball_facing_view(sx0, sy0, 0.0)
            act_id = move_action if math.hypot(dx_scr, dy_scr) >= DEFENSE_MICRO_MOVE_DEADZONE_PX else "idle"
            actions = []
            if act_id == "idle":
                # Suppress micro-twitch (< 28 px): stay calmly in idle facing the ball
                dx_scr, dy_scr = 0.0, 0.0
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
                move_view = _pick_cam_view(dx_scr, dy_scr, is_front, default_view)
                if reaction_delay >= 0.05 and t_active_end > reaction_delay + 0.20:
                    actions.append({
                        "action_id": "idle",
                        "duration_sec": reaction_delay,
                        "view": pre_view,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": reaction_delay, "x": 0.0, "y": 0.0}],
                    })
                    shift_dur = round(t_active_end - reaction_delay, 3)
                else:
                    shift_dur = round(t_active_end, 3)
                actions.append({
                    "action_id": act_id,
                    "duration_sec": shift_dur,
                    "view": move_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": shift_dur, "x": dx_scr, "y": dy_scr}],
                })
                last_view_for_post = move_view
                last_sw_for_post = reaction_delay
            post_dur = round(dur - t_active_end, 3)
            if t_goal_clamped is not None and post_dur > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": post_dur,
                    "view": _ball_facing_view(sx1, sy1, t_active_end, prev_v=last_view_for_post, last_sw_t=last_sw_for_post),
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
            "reaction_delay_sec": reaction_delay,
            "spawn_offset": {"x": round(sx0, 2), "y": round(sy0, 2)},
            "actions": actions,
        })

    return entities
