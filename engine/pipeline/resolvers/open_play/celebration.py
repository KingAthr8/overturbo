"""Layer 2: Celebration routing and obstacle deflection helpers."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import math

from pipeline.core.common import require, Z_SHOOTER, Z_GK, Z_BALL
from pipeline.core.pitch import Pitch
from pipeline.core.vector_math import (
    resolve_actor_view_from_vectors,
    compute_lead_pass_target,
    project_3d_ball_to_canvas,
    compute_smart_camera_framing,
)
from pipeline.physics.ball_physics import get_ball_scale, get_action_view_offset
from pipeline.physics.player_physics import get_player_scale, load_player_config
from pipeline.playbook_helpers import (
    rotate_cam_view,
    get_action_duration,
    get_action_contact_screen_offset,
    init_base_timeline,
    calculate_smart_camera_framing,
    get_celebration_camera_offset_y,
    CAMERA_OCTANTS,
    get_octant_distance,
    get_octant_signed_distance,
    compute_relative_turn_view,
    should_execute_turn_transition,
)
from pipeline.playbook_models import OpenPlayPlaybook, PlayStep, StepType
from pipeline.resolvers.gk_resolver import resolve_goalkeeper
from pipeline.resolvers.referee_resolver import resolve_referees
from pipeline.resolvers.shot_helpers import resolve_ball_target
from pipeline.resolvers.shot_resolver import resolve_shot_physics
from pipeline.resolvers.open_play.timing import (
    load_action_contact_timing,
    load_turn_anchors,
    load_open_play_timing,
    load_timing_config,
    load_transition_config,
)
from pipeline.resolvers.open_play.state import (
    PlayState,
    StepContext,
    resolve_pos_to_screen,
    resolve_actor_id,
    get_step_ball_scale,
    is_eight_way_active,
    determine_step_view,
    _predict_next_step_ball_target,
    _enforce_route_speed_budget,
    _normalize_shot_outcome,
    _resolve_actor_kit,
)
from pipeline.resolvers.open_play.primitives import (
    _trim_actor_tail_for_midair_contact,
    trim_actor_tail_for_midair_contact,
    apply_face_the_ball_to_idle_actions,
    apply_lob_shot_context_overrides,
    collect_actor_team_roles,
    compute_aerial_contact_offset,
    convert_primitive_track_action,
    is_lob_finish_step,
    predict_aerial_contact_target,
    resolve_aerial_duel_step,
    resolve_clearance_fail_step,
    resolve_face_the_ball_view,
    resolve_gk_parry_step,
    resolve_lob_finish_action,
    resolve_parry_coupled_shot,
    resolve_primitive_actor_club_and_kit,
    resolve_self_layoff_step,
    resolve_volley_action_id,
)

def _seg_point_dist_2d(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    sdx, sdy = x2 - x1, y2 - y1
    sl2 = sdx * sdx + sdy * sdy
    if sl2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    u = max(0.0, min(1.0, ((px - x1) * sdx + (py - y1) * sdy) / sl2))
    return math.hypot(px - (x1 + u * sdx), py - (y1 + u * sdy))


def build_ease_in_routes(dx: float, dy: float, duration_sec: float, power: float = 1.55) -> List[Dict[str, Any]]:
    """Erzeugt Multi-Keyframe-Routes mit sanfter Beschleunigung (Antritt: progress = u ** power)."""
    dur = max(0.05, float(duration_sec))
    n_keys = max(8, int(round(dur * 6.0)))
    routes: List[Dict[str, Any]] = []
    for ci in range(n_keys + 1):
        u = ci / float(n_keys)
        prog = u ** power
        routes.append({
            "t": round(dur * u, 3),
            "x": round(float(dx) * prog, 1),
            "y": round(float(dy) * prog, 1),
        })
    routes[0] = {"t": 0.0, "x": 0.0, "y": 0.0}
    routes[-1] = {"t": round(dur, 3), "x": round(float(dx), 1), "y": round(float(dy), 1)}
    return routes


def deflect_celebration_run_around_obstacles(
    run_origin: Tuple[float, float],
    run_vec: Tuple[float, float],
    obstacles: List[Tuple[float, float]],
    pitch: Any,
    min_clear_m: float = 1.35,
    canvas_bounds: Tuple[float, float, float, float] = (220.0, 2340.0, 650.0, 1240.0),
) -> Tuple[float, float]:
    """
    Prüft, ob ein passiver/ambient Spieler (z. B. stehender Verteidiger) nahe der
    Jubellauf-Strecke steht (< min_clear_m) und lenkt den Zielvektor leicht daran vorbei.
    """
    if not obstacles:
        return (round(float(run_vec[0]), 1), round(float(run_vec[1]), 1))

    ox0, oy0 = float(run_origin[0]), float(run_origin[1])
    vx0, vy0 = float(run_vec[0]), float(run_vec[1])
    if math.hypot(vx0, vy0) < 5.0:
        return (round(vx0, 1), round(vy0, 1))

    has_logical = hasattr(pitch, "screen_to_logical") and hasattr(pitch, "logical_to_screen")
    min_x, max_x, min_y, max_y = canvas_bounds

    def _min_clearance_m(cand_dx: float, cand_dy: float) -> float:
        tx, ty = ox0 + cand_dx, oy0 + cand_dy
        best_d = 999.0
        if has_logical:
            try:
                lx1, ly1 = pitch.screen_to_logical(ox0, oy0)
                lx2, ly2 = pitch.screen_to_logical(tx, ty)
                for obx, oby in obstacles:
                    olx, oly = pitch.screen_to_logical(float(obx), float(oby))
                    d_m = _seg_point_dist_2d(olx, oly, lx1, ly1, lx2, ly2)
                    if d_m < best_d:
                        best_d = d_m
                return best_d
            except Exception:
                pass
        for obx, oby in obstacles:
            d_px = _seg_point_dist_2d(float(obx), float(oby), ox0, oy0, tx, ty)
            d_m = d_px / 52.0
            if d_m < best_d:
                best_d = d_m
        return best_d

    base_clear = _min_clearance_m(vx0, vy0)
    if base_clear >= min_clear_m:
        return (round(vx0, 1), round(vy0, 1))

    candidates: List[Tuple[float, float, float]] = [(base_clear, vx0, vy0)]
    if has_logical:
        try:
            lx_s, ly_s = pitch.screen_to_logical(ox0, oy0)
            lx_e, ly_e = pitch.screen_to_logical(ox0 + vx0, oy0 + vy0)
            dlx, dly = lx_e - lx_s, ly_e - ly_s
            llen = math.hypot(dlx, dly)
            if llen > 0.1:
                px_u, py_u = -dly / llen, dlx / llen
                for off_m in (2.0, -2.0, 3.0, -3.0, 4.0, -4.0):
                    for mode in ("perp", "lx_bias", "ly_bias"):
                        if mode == "perp":
                            clx, cly = lx_e + px_u * off_m, ly_e + py_u * off_m
                        elif mode == "lx_bias":
                            clx, cly = lx_e + off_m, ly_e
                        else:
                            clx, cly = lx_e, ly_e + off_m
                        sx, sy = pitch.logical_to_screen(clx, cly)
                        sx = max(min_x, min(max_x, float(sx)))
                        sy = max(min_y, min(max_y, float(sy)))
                        cdx, cdy = sx - ox0, sy - oy0
                        cl = _min_clearance_m(cdx, cdy)
                        if cl >= min_clear_m:
                            return (round(cdx, 1), round(cdy, 1))
                        candidates.append((cl, cdx, cdy))
        except Exception:
            pass

    for off_y in (75.0, -75.0, 125.0, -125.0, 180.0, -180.0):
        sy = max(min_y, min(max_y, oy0 + vy0 + off_y))
        sx = max(min_x, min(max_x, ox0 + vx0))
        cdx, cdy = sx - ox0, sy - oy0
        cl = _min_clearance_m(cdx, cdy)
        if cl >= min_clear_m:
            return (round(cdx, 1), round(cdy, 1))
        candidates.append((cl, cdx, cdy))

    best = max(candidates, key=lambda item: item[0])
    return (round(best[1], 1), round(best[2], 1))


def avoid_ambient_obstacles_in_celebration(timeline: Dict[str, Any], pitch: Any) -> None:
    """
    Post-Pass nach `inject_ambient_actors` & `insert_hub_bridges_into_timeline`:
    1. Lenkt den Post-Goal-`fast_run` des Torschützen ggf. um nachträglich injizierte
       Ambient-Verteidiger (< 1.25 m) herum.
    2. Stellt sicher, dass der Post-Goal-`fast_run` seine Multi-Keyframe-Ease-In-Kurve
       (`progress = u ** 1.55`) auch nach `bind_run_to_idle`-Carving behält.
    """
    goal_event = timeline.get("goal_event") or {}
    if not goal_event.get("is_goal"):
        return
    scorer_eid = str(goal_event.get("scorer_id") or "")
    t_goal = float(goal_event.get("t_goal", 0.0) or 0.0)
    entities = timeline.get("entities") or []
    shooter_ent = next((e for e in entities if e.get("entity_id") == scorer_eid), None)
    if not shooter_ent:
        return

    acts = shooter_ent.get("actions") or []
    t_acc = 0.0
    cur_x = float((shooter_ent.get("spawn_offset") or {}).get("x", 1280.0))
    cur_y = float((shooter_ent.get("spawn_offset") or {}).get("y", 720.0))
    target_act = None
    run_origin = (cur_x, cur_y)
    t_run_start = 0.0
    for act in acts:
        aid = str(act.get("action_id") or "")
        dur = float(act.get("duration_sec", 0.0) or 0.0)
        if aid == "fast_run" and t_acc >= t_goal - 0.15 and dur >= 0.4:
            target_act = act
            run_origin = (cur_x, cur_y)
            t_run_start = t_acc
            break
        routes = act.get("routes") or []
        if routes:
            cur_x += float(routes[-1].get("x", 0.0))
            cur_y += float(routes[-1].get("y", 0.0))
        t_acc += dur

    if target_act is None:
        return

    routes = target_act.get("routes") or []
    if not routes:
        return
    dx = float(routes[-1].get("x", 0.0))
    dy = float(routes[-1].get("y", 0.0))
    run_dur = float(target_act.get("duration_sec", 1.0) or 1.0)

    # Hindernis-Positionen aller anderen Entities zum Zeitpunkt t_run_start sammeln
    obstacles: List[Tuple[float, float]] = []
    for ent in entities:
        if ent.get("entity_id") == scorer_eid:
            continue
        if ent.get("entity_type") not in ("player", "ambient", "referee"):
            continue
        sp = ent.get("spawn_offset") or {}
        if "x" not in sp or "y" not in sp:
            continue
        ex, ey = float(sp["x"]), float(sp["y"])
        et = 0.0
        for ea in ent.get("actions") or []:
            ed = float(ea.get("duration_sec", 0.0) or 0.0)
            er = ea.get("routes") or []
            if et + ed <= t_run_start + 0.25:
                if er:
                    ex += float(er[-1].get("x", 0.0))
                    ey += float(er[-1].get("y", 0.0))
            elif et < t_run_start + 0.25 and ed > 1e-4 and er:
                frac = max(0.0, min(1.0, (t_run_start + 0.25 - et) / ed))
                ex += float(er[-1].get("x", 0.0)) * frac
                ey += float(er[-1].get("y", 0.0)) * frac
                break
            else:
                break
            et += ed
        obstacles.append((ex, ey))

    new_dx, new_dy = deflect_celebration_run_around_obstacles(
        run_origin=run_origin,
        run_vec=(dx, dy),
        obstacles=obstacles,
        pitch=pitch,
        min_clear_m=1.25,
    )
    target_act["routes"] = build_ease_in_routes(new_dx, new_dy, run_dur, power=1.55)

