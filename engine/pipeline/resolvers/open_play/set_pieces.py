"""Layer 2: Free kick and corner kick step resolvers."""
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
from pipeline.resolvers.open_play.passing import resolve_pass_step
from pipeline.resolvers.open_play.shooting import resolve_finish_step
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

def _compute_dead_ball_runup_dur(
    runup_start: Tuple[float, float],
    ball_pos: Tuple[float, float],
    pitch: Any,
    target_mps: float = 4.5,
) -> float:
    """Compute realistic dead-ball run-up duration from true FIFA world-meter distance."""
    try:
        lx0, ly0 = pitch.screen_to_logical(float(runup_start[0]), float(runup_start[1]))
        lx1, ly1 = pitch.screen_to_logical(float(ball_pos[0]), float(ball_pos[1]))
        dist_m = math.hypot(float(lx1) - float(lx0), float(ly1) - float(ly0))
        if dist_m > 0.1:
            return round(max(0.45, min(0.95, dist_m / max(1.0, float(target_mps)))), 3)
    except Exception:
        pass
    return 0.55


def _compute_dead_ball_runup_start(
    ball_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    runup_dist_m: float,
    ctx: StepContext,
) -> Tuple[float, float]:
    """Compute a realistic run-up start position `runup_dist_m` meters behind `ball_pos`
    along the reverse kick line `(ball_pos -> target_pos)` in canonical FIFA meters."""
    try:
        b_lx, b_ly = ctx.pitch.screen_to_logical(float(ball_pos[0]), float(ball_pos[1]))
        t_lx, t_ly = ctx.pitch.screen_to_logical(float(target_pos[0]), float(target_pos[1]))
        dx_m = float(b_lx) - float(t_lx)
        dy_m = float(b_ly) - float(t_ly)
        norm_m = math.hypot(dx_m, dy_m)
        if norm_m < 1e-3:
            dx_m, dy_m, norm_m = (1.0 if b_lx < 0 else -1.0), 0.0, 1.0
        ux, uy = dx_m / norm_m, dy_m / norm_m
        r_lx = max(-54.5, min(54.5, float(b_lx) + ux * float(runup_dist_m)))
        r_ly = max(-36.5, min(36.5, float(b_ly) + uy * float(runup_dist_m)))
        rx, ry = ctx.pitch.logical_to_screen(r_lx, r_ly)
        rx = round(max(20.0, min(2540.0, float(rx))), 2)
        ry = round(max(300.0, min(1380.0, float(ry))), 2)
        if math.hypot(rx - float(ball_pos[0]), ry - float(ball_pos[1])) >= 18.0:
            return (rx, ry)
    except Exception:
        pass
    # Screen-space fallback if homography clamps near corner edge
    sdx = float(ball_pos[0]) - float(target_pos[0])
    sdy = float(ball_pos[1]) - float(target_pos[1])
    sn = math.hypot(sdx, sdy) or 1.0
    return (
        round(max(20.0, min(2540.0, float(ball_pos[0]) + (sdx / sn) * 55.0)), 2),
        round(max(300.0, min(1380.0, float(ball_pos[1]) + (sdy / sn) * 35.0)), 2),
    )


def _resolve_true_corner_flag_pos(step: PlayStep, raw_start: Tuple[float, float], ctx: StepContext) -> Tuple[float, float]:
    """Hard-snap corner ball position to the canonical corner flag anchor / FIFA world coordinate."""
    goal_x = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
    right_ly_sign = 1.0 if goal_x > 0.0 else -1.0
    if step.corner_side in ("left", "right"):
        is_right = (step.corner_side == "right")
    elif ctx.is_front:
        is_right = float(raw_start[0]) >= 1280.0
    else:
        try:
            _, raw_ly = ctx.pitch.screen_to_logical(float(raw_start[0]), float(raw_start[1]))
            is_right = (float(raw_ly) * right_ly_sign) >= 0.0
        except Exception:
            is_right = float(raw_start[1]) >= 900.0 if goal_x > 0.0 else float(raw_start[1]) < 900.0
    anchors = getattr(ctx.pitch, "anchors", None) or {}
    if ctx.is_front:
        anc = anchors.get("corner_right" if is_right else "corner_left")
        if isinstance(anc, dict) and "x" in anc and "y" in anc:
            return (
                round(max(40.0, min(2520.0, float(anc["x"]))), 2),
                round(max(300.0, min(1360.0, float(anc["y"]))), 2),
            )
        return (2452.6, 706.4) if is_right else (111.4, 706.5)
    try:
        # Chirality SSOT (pitch.py): side_view:away (goal_x=+52.5) -> right=+34.0, left=-34.0;
        # side_view:home (goal_x=-52.5) -> right=-34.0 (home_right_corner), left=+34.0 (home_left_corner).
        corner_ly = (34.0 if is_right else -34.0) * right_ly_sign
        cx, cy = ctx.pitch.logical_to_screen(goal_x, corner_ly)
        return (
            round(max(40.0, min(2520.0, float(cx))), 2),
            round(max(300.0, min(1360.0, float(cy))), 2),
        )
    except Exception:
        return (round(float(raw_start[0]), 2), round(float(raw_start[1]), 2))


def _build_deadball_free_kick_runup_plan(
    fk_action: str,
    ball_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    end_pos: Tuple[float, float],
    ctx: StepContext,
    clamp_to_pitch: bool = True,
) -> Dict[str, Any]:
    """
    SSOT Run-Up Route within `free_kick_l` / `free_kick_r` (shared by both `free_kick` and `corner_kick`):
    - Reads `runup_start_frame` (default 5), `runup_end_frame` (default `contact_frame`),
      `runup_distance_m` (default 1.8 m), `fps`, `frame_start` from `config/actions/shoots/{fk_action}.json`.
    - Computes `start_pos` backward from `end_pos` opposite to the kick vector `(target_pos - ball_pos)`
      in world meters via `ctx.pitch.screen_to_logical` / `logical_to_screen`
      (without pitch clamping for `corner_kick` so run-ups from outside the line work naturally).
    - Produces exact 3-phase relative route keyframes:
        1. Frame 1..`runup_start_frame`: stationary at `start_pos` `(0, 0)`
        2. `runup_start_frame`..`runup_end_frame` (`contact_frame`): linear translation to `end_pos` `(dx, dy)`
        3. `contact_frame`..action end: locked at `end_pos` `(dx, dy)` (zero follow-through slide)
    """
    fps = 30.0
    frame_start = 1
    contact_frame = 23
    runup_start_frame = 5
    runup_end_frame = 23
    runup_dist_m = 1.8
    try:
        cfg_path = ctx.project_root / "config" / "actions" / "shoots" / f"{fk_action}.json"
        if cfg_path.exists():
            data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            timing = data.get("timing") or {}
            fps = float(timing.get("fps", 30.0) or 30.0)
            frame_start = int(timing.get("frame_start", 1) or 1)
            contact_frame = int(timing.get("contact_frame", 23) or 23)
            runup_start_frame = int(timing.get("runup_start_frame", 5) or 5)
            runup_end_frame = int(timing.get("runup_end_frame", contact_frame) or contact_frame)
            runup_dist_m = float(timing.get("runup_distance_m", 1.8) or 1.8)
    except Exception:
        pass

    start_pos = end_pos
    if runup_dist_m > 0.05 and hasattr(ctx.pitch, "screen_to_logical") and hasattr(ctx.pitch, "logical_to_screen"):
        try:
            blx, bly = ctx.pitch.screen_to_logical(float(ball_pos[0]), float(ball_pos[1]))
            tlx, tly = ctx.pitch.screen_to_logical(float(target_pos[0]), float(target_pos[1]))
            elx, ely = ctx.pitch.screen_to_logical(float(end_pos[0]), float(end_pos[1]))
            dlx = float(tlx) - float(blx)
            dly = float(tly) - float(bly)
            norm = math.hypot(dlx, dly)
            if norm < 0.25:
                gx_ref = -52.5 if ctx.is_front else (52.5 if ctx.is_away_goal else -52.5)
                dlx = gx_ref - float(blx)
                dly = 0.0 - float(bly)
                norm = max(0.25, math.hypot(dlx, dly))
            ux, uy = dlx / norm, dly / norm
            slx = float(elx) - ux * runup_dist_m
            sly = float(ely) - uy * runup_dist_m
            if clamp_to_pitch:
                slx = max(-53.5, min(53.5, slx))
                sly = max(-35.0, min(35.0, sly))
            sx, sy = ctx.pitch.logical_to_screen(slx, sly)
            if math.isfinite(sx) and math.isfinite(sy):
                start_pos = (round(float(sx), 2), round(float(sy), 2))
        except Exception:
            start_pos = end_pos

    t_runup_start_rel = round(max(0.0, (runup_start_frame - frame_start) / max(1.0, fps)), 3)
    t_runup_end_rel = round(max(t_runup_start_rel + 0.033, (runup_end_frame - frame_start) / max(1.0, fps)), 3)
    dx = round(float(end_pos[0]) - float(start_pos[0]), 2)
    dy = round(float(end_pos[1]) - float(start_pos[1]), 2)

    def _build_routes(dur: float) -> List[Dict[str, Any]]:
        d_clamped = round(max(float(dur), t_runup_end_rel), 3)
        t_rs = min(t_runup_start_rel, d_clamped)
        t_re = min(t_runup_end_rel, d_clamped)
        pts = [{"t": 0.0, "x": 0.0, "y": 0.0}]
        if t_rs > 0.001:
            pts.append({"t": t_rs, "x": 0.0, "y": 0.0})
        pts.append({"t": t_re, "x": dx, "y": dy})
        if d_clamped > t_re + 0.001:
            pts.append({"t": d_clamped, "x": dx, "y": dy})
        return pts

    return {
        "action_id": fk_action,
        "start_pos": start_pos,
        "end_pos": (round(float(end_pos[0]), 2), round(float(end_pos[1]), 2)),
        "dx": dx,
        "dy": dy,
        "runup_start_frame": runup_start_frame,
        "runup_end_frame": runup_end_frame,
        "runup_distance_m": runup_dist_m,
        "t_runup_start_rel": t_runup_start_rel,
        "t_runup_end_rel": t_runup_end_rel,
        "build_routes": _build_routes,
    }


def enforce_free_kick_915m_clearance(
    entities: List[Dict[str, Any]],
    fk_pos: Tuple[float, float],
    t_kick: float,
    defending_club: str,
    pitch: Pitch,
    min_dist_m: float = 9.15,
    goal_x: Optional[float] = None,
) -> int:
    """
    SSOT 9.15m Dead-Ball Exclusion & Box-Defense Rule for Free Kicks:
    Ensures NO non-wall defending outfield player spawns or moves within `min_dist_m` (9.15 m)
    of `fk_pos` before `t_kick`, AND relocates any offending/behind-kicker defenders onto the
    goal side (penalty-box edge / flanking the wall) rather than pushing them behind the kicker.
    Wall entities (`is_wall=True`) remain on their regular 9.15m line.
    Returns number of entities adjusted.
    """
    if not entities or not hasattr(pitch, "screen_to_logical") or not hasattr(pitch, "logical_to_screen"):
        return 0
    try:
        fk_lx, fk_ly = pitch.screen_to_logical(float(fk_pos[0]), float(fk_pos[1]))
    except Exception:
        return 0
    def_c = str(defending_club or "").strip().lower()
    target_r_m = max(min_dist_m + 0.35, 9.50)
    if goal_x is not None:
        eff_gx = float(goal_x)
    else:
        _p_is_front = bool(getattr(pitch, "is_front", False))
        _p_is_away = bool(getattr(pitch, "is_away", False))
        eff_gx = 52.5 if ((not _p_is_front) and _p_is_away) else -52.5
    goal_dir = 1.0 if eff_gx > 0.0 else -1.0
    fk_gd = abs(eff_gx - float(fk_lx))
    adjusted = 0

    def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        sdx, sdy = x2 - x1, y2 - y1
        l2 = sdx * sdx + sdy * sdy
        if l2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        u = max(0.0, min(1.0, ((px - x1) * sdx + (py - y1) * sdy) / l2))
        return math.hypot(px - (x1 + u * sdx), py - (y1 + u * sdy))

    # Collect occupied wall world positions so relocated defenders stay cleanly separated (>= 2.2m)
    occ_pts: List[Tuple[float, float]] = []
    for e_occ in entities:
        if not isinstance(e_occ, dict):
            continue
        if e_occ.get("is_wall") or str(e_occ.get("entity_id") or "") == "player_gk":
            sp_o = e_occ.get("spawn_offset")
            if isinstance(sp_o, dict) and "x" in sp_o and "y" in sp_o:
                try:
                    olx, oly = pitch.screen_to_logical(float(sp_o["x"]), float(sp_o["y"]))
                    occ_pts.append((float(olx), float(oly)))
                except Exception:
                    pass

    # Tactical goal-side defensive slots along penalty box (never behind the kicker)
    box_gd_base = max(7.5, min(15.0, fk_gd - 4.0))
    lat_slot_candidates = [
        (box_gd_base, -10.5),
        (box_gd_base - 1.2, 10.5),
        (max(6.5, box_gd_base - 2.5), -5.5),
        (max(6.5, box_gd_base - 2.0), 6.0),
        (max(7.0, box_gd_base - 0.5), -15.0),
        (max(7.0, box_gd_base - 0.5), 15.0),
    ]
    slot_idx = 0

    for ent in entities:
        if not isinstance(ent, dict):
            continue
        if ent.get("is_wall"):
            continue
        eid = str(ent.get("entity_id") or "").lower()
        if eid == "player_gk" or "wall" in eid or str(ent.get("role") or "").lower() == "gk":
            continue
        ent_club = str(ent.get("club_id") or ent.get("club") or ent.get("team") or "").strip().lower()
        if def_c and ent_club != def_c:
            continue

        sp = ent.get("spawn_offset")
        if not isinstance(sp, dict) or "x" not in sp or "y" not in sp:
            continue
        try:
            elx, ely = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
        except Exception:
            continue

        dx_m = float(elx) - float(fk_lx)
        dy_m = float(ely) - float(fk_ly)
        dist_m = math.hypot(dx_m, dy_m)
        ent_gd = abs(eff_gx - float(elx))
        behind_kicker = (ent_gd > fk_gd + 1.0)
        in_shot_corridor = (
            (ent_gd < fk_gd - 0.5)
            and (ent_gd > 2.5)
            and (_pt_seg_dist(float(elx), float(ely), float(fk_lx), float(fk_ly), eff_gx, 0.0) < 1.8)
        )
        spawn_moved = False

        if dist_m < min_dist_m or behind_kicker or in_shot_corridor:
            # Place defender goal-side in the penalty-box defense zone, >= 9.35m from fk_pos and outside shot corridor
            chosen = None
            for attempt in range(len(lat_slot_candidates) + 6):
                cand_gd, cand_lat = lat_slot_candidates[(slot_idx + attempt) % len(lat_slot_candidates)]
                if attempt >= len(lat_slot_candidates):
                    cand_lat = cand_lat + (3.0 if cand_lat >= 0.0 else -3.0) * (attempt - len(lat_slot_candidates) + 1)
                nlx = max(-50.5, min(50.5, eff_gx - goal_dir * cand_gd))
                nly = max(-30.0, min(30.0, cand_lat))
                # Ensure >= target_r_m from fk_pos by expanding laterally along box if needed
                d_cand = math.hypot(nlx - fk_lx, nly - fk_ly)
                if d_cand < target_r_m:
                    need_dy = math.sqrt(max(0.0, target_r_m * target_r_m - (nlx - fk_lx) ** 2)) + 0.4
                    sgn = 1.0 if (cand_lat >= fk_ly) else -1.0
                    nly = max(-31.0, min(31.0, float(fk_ly) + sgn * need_dy))
                    if math.hypot(nlx - fk_lx, nly - fk_ly) < target_r_m:
                        nly = max(-31.0, min(31.0, float(fk_ly) - sgn * need_dy))
                corridor_clear = _pt_seg_dist(nlx, nly, float(fk_lx), float(fk_ly), eff_gx, 0.0) >= 2.0
                if math.hypot(nlx - fk_lx, nly - fk_ly) >= min_dist_m + 0.15 and corridor_clear:
                    if all(math.hypot(nlx - ox, nly - oy) >= 2.2 for ox, oy in occ_pts):
                        chosen = (nlx, nly)
                        break
            slot_idx += 1
            if chosen is None:
                nlx = max(-50.5, min(50.5, eff_gx - goal_dir * max(6.5, box_gd_base)))
                sgn = -1.0 if fk_ly >= 0.0 else 1.0
                nly = max(-31.0, min(31.0, float(fk_ly) + sgn * (target_r_m + 1.0)))
                chosen = (nlx, nly)

            nlx, nly = chosen
            occ_pts.append((nlx, nly))
            nsx, nsy = pitch.logical_to_screen(nlx, nly)
            ent["spawn_offset"] = {"x": round(float(nsx), 2), "y": round(float(nsy), 2)}
            elx, ely = nlx, nly
            sp = ent["spawn_offset"]
            spawn_moved = True
            adjusted += 1
        else:
            occ_pts.append((float(elx), float(ely)))

        # Also prevent ANY pre-kick movement before t_kick (and prevent moonwalking by switching
        # frozen pre-kick segments cleanly to `idle` instead of zero-velocity locomotion!).
        t_acc = 0.0
        cur_sx = float(sp["x"])
        cur_sy = float(sp["y"])
        new_actions: List[Dict[str, Any]] = []
        locomotion_ids = {"fast_run", "jog", "sprint", "jockey_defend"}
        for act in ent.get("actions") or []:
            dur = float(act.get("duration_sec", 0.0) or 0.0)
            routes = act.get("routes")
            aid_l = str(act.get("action_id") or "").strip().lower()
            if isinstance(routes, list) and routes and t_acc < t_kick - 0.01:
                end_dx = float(routes[-1].get("x", 0.0) or 0.0)
                end_dy = float(routes[-1].get("y", 0.0) or 0.0)
                if t_acc + dur <= t_kick + 0.02:
                    if math.hypot(end_dx, end_dy) > 0.5 or aid_l in locomotion_ids:
                        act["action_id"] = "idle"
                        act["loop_allowed"] = True
                        act["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(dur, 3), "x": 0.0, "y": 0.0}]
                        if not spawn_moved:
                            adjusted += 1
                    new_actions.append(act)
                else:
                    # Action spans across t_kick: split into pre-kick `idle` hold [0..t_rel_kick]
                    # and post-kick movement [0..post_dur] so frozen defenders NEVER moonwalk!
                    t_rel_kick = round(max(0.0, t_kick - t_acc), 3)
                    post_dur = round(max(0.0, dur - t_rel_kick), 3)
                    if t_rel_kick > 0.01:
                        pre_act = dict(act)
                        pre_act["action_id"] = "idle"
                        pre_act["loop_allowed"] = True
                        pre_act["duration_sec"] = t_rel_kick
                        pre_act["routes"] = [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": t_rel_kick, "x": 0.0, "y": 0.0},
                        ]
                        new_actions.append(pre_act)
                    if post_dur > 0.01:
                        post_act = dict(act)
                        post_act["duration_sec"] = post_dur
                        post_pts = [
                            {**dict(r), "t": round(float(r.get("t", 0.0) or 0.0) - t_rel_kick, 3)}
                            for r in routes
                            if float(r.get("t", 0.0) or 0.0) > t_rel_kick + 0.01
                        ]
                        post_routes = [{"t": 0.0, "x": 0.0, "y": 0.0}]
                        if post_pts:
                            post_routes.extend(post_pts)
                        else:
                            post_routes.append({"t": post_dur, "x": round(end_dx, 2), "y": round(end_dy, 2)})
                        if math.hypot(float(post_routes[-1].get("x", 0.0) or 0.0), float(post_routes[-1].get("y", 0.0) or 0.0)) <= 0.5 and aid_l in locomotion_ids:
                            post_act["action_id"] = "idle"
                            post_act["loop_allowed"] = True
                        post_act["routes"] = post_routes
                        new_actions.append(post_act)
                        cur_sx += float(post_routes[-1].get("x", 0.0) or 0.0)
                        cur_sy += float(post_routes[-1].get("y", 0.0) or 0.0)
                    if not spawn_moved:
                        adjusted += 1
            else:
                new_actions.append(act)
                if isinstance(routes, list) and routes:
                    last_r = routes[-1]
                    cur_sx += float(last_r.get("x", 0.0) or 0.0)
                    cur_sy += float(last_r.get("y", 0.0) or 0.0)
            t_acc += dur
        if new_actions:
            ent["actions"] = new_actions

    return adjusted


def _build_free_kick_attack_support_entities(
    pitch: Pitch,
    fk_pos: Tuple[float, float],
    t_kick: float,
    t_goal: Optional[float],
    is_goal: bool,
    total_duration: float,
    attacking_club: str,
    attacking_kit: str,
    used_player_ids: set,
    candidate_pool: List[str],
    existing_entities: List[Dict[str, Any]],
    goal_x: float,
    view_id: str,
    use_eight_way: bool = True,
    count: int = 3,
) -> List[Dict[str, Any]]:
    """
    Auto-spawns 3-4 attacking support bots for `free_kick` plays (especially 1-track `direct_shot`)
    without player-ID collisions or overlap with wall/defenders:
      - 2-3 players on penalty box edge / flanks of the wall (rebound lurkers)
      - 1 deeper safety/cover player behind the free-kick line
    Before `t_kick`: calm `idle` facing the ball. From `t_kick`: gentle step-in toward box;
    celebration (`raise_arms`) on goal.
    """
    if count <= 0 or not candidate_pool or not hasattr(pitch, "screen_to_logical"):
        return []
    try:
        fk_lx, fk_ly = pitch.screen_to_logical(float(fk_pos[0]), float(fk_pos[1]))
    except Exception:
        return []

    goal_dir = 1.0 if float(goal_x) > 0.0 else -1.0  # direction from pitch center toward target goal
    fk_gd = abs(float(goal_x) - float(fk_lx))

    # Existing world positions to avoid overlap (minimum 2.8m spacing)
    occ_pts: List[Tuple[float, float]] = []
    for e in existing_entities or []:
        sp = e.get("spawn_offset")
        if isinstance(sp, dict) and "x" in sp and "y" in sp:
            try:
                elx, ely = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
                occ_pts.append((float(elx), float(ely)))
            except Exception:
                pass

    # Candidate tactical slots in (goal_dist_m, lateral_m, role_tag)
    box_gd = max(14.5, min(18.5, fk_gd - 3.5))
    flank_gd = max(15.5, min(20.0, fk_gd - 2.0))
    cover_gd = min(42.0, max(30.0, fk_gd + 10.0))
    lat_sign = -1.0 if fk_ly >= 0.0 else 1.0
    slot_specs = [
        (box_gd, lat_sign * 7.5, "lurker_near"),
        (flank_gd, -lat_sign * 9.5, "lurker_far"),
        (max(13.5, box_gd - 1.5), lat_sign * 13.5, "lurker_wing"),
        (cover_gd, -lat_sign * 5.5, "cover_deep"),
    ]
    # Keep 3-4 bots: always include at least 2 box lurkers + 1 deeper cover player
    n_target = max(3, min(4, int(count)))
    chosen_slots = slot_specs[: max(2, n_target - 1)] + [slot_specs[-1]]

    available = [
        p for p in candidate_pool
        if isinstance(p, str) and p.strip() and p.strip().lower() not in used_player_ids
    ]
    if not available:
        return []

    # Shot corridor helper (ball -> goal): ONLY applies to auto-spawned support bots,
    # NEVER to explicit user tracks (p2, p3, ...) so short layoffs next to the ball stay untouched.
    _shot_dx = float(goal_x) - float(fk_lx)
    _shot_dy = 0.0 - float(fk_ly)
    _shot_len_sq = max(1e-4, _shot_dx * _shot_dx + _shot_dy * _shot_dy)

    def _in_shot_corridor(px_l: float, py_l: float) -> bool:
        if math.hypot(px_l - float(fk_lx), py_l - float(fk_ly)) < 4.0:
            return True
        u = ((px_l - float(fk_lx)) * _shot_dx + (py_l - float(fk_ly)) * _shot_dy) / _shot_len_sq
        if -0.05 <= u <= 1.05:
            proj_x = float(fk_lx) + u * _shot_dx
            proj_y = float(fk_ly) + u * _shot_dy
            if math.hypot(px_l - proj_x, py_l - proj_y) < 2.2:
                return True
        return False

    bots: List[Dict[str, Any]] = []
    dur_total = max(3.5, float(total_duration))
    for i, (slot_gd, slot_lat, role_tag) in enumerate(chosen_slots):
        if i >= len(available):
            break
        pid = available[i]
        used_player_ids.add(pid.strip().lower())

        lx = float(goal_x) - goal_dir * float(slot_gd)
        ly = max(-26.0, min(26.0, float(slot_lat)))
        # Ensure clean separation from wall, defenders, taker, and shot corridor (ball -> goal)
        for _ in range(12):
            too_close = any(math.hypot(lx - ox, ly - oy) < 2.8 for ox, oy in occ_pts)
            in_corr = _in_shot_corridor(lx, ly)
            if not too_close and not in_corr:
                break
            ly = max(-28.0, min(28.0, ly + (2.6 if ly >= float(fk_ly) else -2.6)))
            if too_close:
                lx = max(-48.0, min(48.0, lx - goal_dir * 1.2))
        occ_pts.append((lx, ly))

        sx, sy = pitch.logical_to_screen(lx, ly)
        # Target after t_kick: subtle step toward penalty box (deeper cover stays calmer)
        step_m = 1.2 if role_tag == "cover_deep" else 2.8
        tx_l = max(-49.0, min(49.0, lx + goal_dir * step_m))
        ty_l = ly * 0.85
        tsx, tsy = pitch.logical_to_screen(tx_l, ty_l)
        dx_s = round(float(tsx) - float(sx), 2)
        dy_s = round(float(tsy) - float(sy), 2)

        idle_view = resolve_actor_view_from_vectors(
            (sx, sy), fk_pos, camera_view=view_id, fallback_view="CAM_back", use_eight_way=use_eight_way
        )
        run_view = resolve_actor_view_from_vectors(
            (sx, sy), (tsx, tsy), camera_view=view_id, fallback_view=idle_view, use_eight_way=use_eight_way
        )

        # Deterministic slight reaction stagger after t_kick (0.06s - 0.18s)
        t_react = round(min(dur_total - 0.5, float(t_kick) + 0.06 + 0.04 * i), 3)
        actions: List[Dict[str, Any]] = []
        if t_react > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": t_react,
                "view": idle_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_react, "x": 0.0, "y": 0.0}],
            })

        move_dur = round(min(0.85, max(0.35, (float(t_goal) - t_react) if (t_goal and t_goal > t_react + 0.35) else 0.75)), 3)
        actions.append({
            "action_id": "jog",
            "duration_sec": move_dur,
            "view": run_view,
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": move_dur, "x": dx_s, "y": dy_s}],
        })
        t_after = round(t_react + move_dur, 3)
        rem_dur = round(max(0.25, dur_total - t_after), 3)
        post_act = "raise_arms" if is_goal else "idle"
        actions.append({
            "action_id": post_act,
            "duration_sec": rem_dur,
            "view": run_view if is_goal else idle_view,
            "loop_allowed": not is_goal,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem_dur, "x": 0.0, "y": 0.0}],
        })

        bots.append({
            "entity_id": f"player_fk_support_{i + 1}",
            "entity_type": "player",
            "role": "attack_support",
            "is_attack_support": True,
            "player_id": pid,
            "club_id": attacking_club,
            "kit_id": attacking_kit,
            "club": attacking_club,
            "kit": attacking_kit,
            "view": idle_view,
            "spawn_offset": {"x": round(float(sx), 2), "y": round(float(sy), 2)},
            "actions": actions,
        })

    return bots


def resolve_corner_kick_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Dead-Ball -> Open-Play Handoff: hard-snaps stationary ball to the true corner flag,
    spawns taker directly at contact_anchor-aligned `kicker_root_pos` into `free_kick_r`/`free_kick_l`
    (which already contains its own run-up before `contact_frame`), and hands off to open_play."""
    taker = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="passer")
    raw_start = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos)
    corner_pos = _resolve_true_corner_flag_pos(step, raw_start, ctx)
    target_pos = resolve_pos_to_screen(step.target_pos, ctx.pitch, (1280.0, 800.0))
    t0 = round(float(state.current_time), 3)

    # True dead-ball corner kick action: free_kick_r (left corner) / free_kick_l (right corner)
    is_right = (step.corner_side == "right") or (step.corner_side is None and float(corner_pos[0]) >= 1280.0)
    if step.action_override:
        fk_action = step.action_override
    elif getattr(step, "pass_foot", "auto") == "left":
        fk_action = "free_kick_l"
    elif getattr(step, "pass_foot", "auto") == "right":
        fk_action = "free_kick_r"
    else:
        fk_action = "free_kick_l" if is_right else "free_kick_r"

    # SSOT Anchor Alignment: position taker root so contact_anchor touches stationary corner ball at contact_frame
    kick_view = resolve_actor_view_from_vectors(
        corner_pos,
        target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=state.entity_views.get(taker, "CAM_back"),
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        kick_view = step.view_override
    p_sc_kick = get_player_scale(corner_pos[1], ctx.bg_ctx)
    anc_x, anc_y = get_action_contact_screen_offset(
        fk_action, kick_view, p_sc_kick, ctx.project_root / "config" / "actions"
    )
    kicker_root_pos = (
        round(float(corner_pos[0]) - float(anc_x), 2),
        round(float(corner_pos[1]) - float(anc_y), 2),
    )

    # SSOT Run-Up Route (Frame 1..5 at start_pos -> Frame 5..contact_frame to kicker_root_pos -> stationary)
    runup_plan = _build_deadball_free_kick_runup_plan(
        fk_action=fk_action,
        ball_pos=corner_pos,
        target_pos=target_pos,
        end_pos=kicker_root_pos,
        ctx=ctx,
        clamp_to_pitch=False,
    )
    if not state.entity_actions.get(taker):
        state.entity_spawns[taker] = runup_plan["start_pos"]
        state.entity_positions[taker] = runup_plan["start_pos"]
    else:
        state.entity_positions[taker] = runup_plan["start_pos"]
    state.pending_deadball_runup = runup_plan

    state.current_time = t0
    state.ball_pos = corner_pos
    state.ball_carrier = taker

    # Hand off kick & aerial flight to standard resolve_pass_step
    delivery_step = step.model_copy(update={
        "step_type": "flank",
        "start_pos": {"x": float(kicker_root_pos[0]), "y": float(kicker_root_pos[1])},
        "action_override": fk_action,
        "view_override": kick_view,
        "turn_transition": False,
        "pass_style": step.pass_style if step.pass_style not in (None, "", "flat") else "cross",
        "flank_type": step.flank_type or "high_cross",
        "flight_dur": float(step.flight_dur or 1.05),
        "apex_height": float(step.apex_height or 190.0),
    })
    resolve_pass_step(delivery_step, state, ctx, next_step=next_step)


def resolve_free_kick_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None) -> Optional[Dict[str, Any]]:
    """Dead-Ball -> Open-Play Handoff for Free Kicks (`direct_shot` & `cross`):
    - Spawns taker directly at contact_anchor-aligned `kicker_root_pos` (no redundant pre-run).
    - Keeps ball stationary (`ball_still`, 0.0 px drift) at `fk_pos` until `t_kick = t0 + contact_sec`
      (SSOT from `free_kick_{r,l}.json`).
    - `direct_shot`: executes curved free kick directly at `finish_target` via `resolve_finish_step`
      (full GK/outcome/3-act compatibility) + distance-aware SSOT wall (`deadball_wall.py`).
    - `cross`: delegates to `resolve_pass_step` + optional SSOT wall when `wall_count > 0`."""
    from pipeline.resolvers.deadball_wall import (
        build_deadball_wall_entities,
        resolve_default_wall_count,
    )

    taker = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="passer")
    fk_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos)
    t0 = round(float(state.current_time), 3)
    eff_delivery = str(getattr(step, "delivery_type", None) or "cross").strip().lower()
    raw_foot = str(getattr(step, "foot", None) or getattr(step, "pass_foot", "auto") or "auto").strip().lower()

    def _collect_wall_exclude_ids() -> set[str]:
        ex: set[str] = {str(taker).strip().lower()}
        cast = getattr(ctx.playbook, "cast", None)
        if cast is not None:
            for attr in ("striker", "passer", "defender", "gk", "goalkeeper", "shooter", "kicker"):
                val = getattr(cast, attr, None) if not isinstance(cast, dict) else cast.get(attr)
                if val:
                    ex.add(str(val).strip().lower())
        tracks = getattr(ctx.playbook, "player_tracks", None) or {}
        if isinstance(tracks, dict):
            for tk, tr in tracks.items():
                pid = getattr(tr, "player_id", None) if not isinstance(tr, dict) else tr.get("player_id")
                if pid:
                    ex.add(str(pid).strip().lower())
                elif tk:
                    ex.add(str(tk).strip().lower())
        for pid in state.entity_actions.keys():
            ex.add(str(pid).strip().lower())
        return ex

    def _resolve_def_club_and_kit() -> Tuple[str, str]:
        pb = ctx.playbook
        home_c = str(getattr(pb, "home_team", "") or "").strip().lower()
        away_c = str(getattr(pb, "away_team", "") or "").strip().lower()
        atk_c = str(getattr(pb, "attacking_team", "") or home_c or "").strip().lower()
        def_c = str(getattr(pb, "defending_team", "") or "").strip().lower()
        if not def_c or (atk_c and def_c == atk_c):
            def_c = away_c if (atk_c == home_c and away_c) else (home_c or away_c)
        def_k = (
            str(getattr(pb, "home_kit", "home") or "home")
            if (def_c and home_c and def_c == home_c)
            else str(getattr(pb, "away_kit", "away") or "away")
        )
        return def_c, def_k

    def _maybe_attach_wall(
        ball_xy: Tuple[float, float],
        tgt_xy: Tuple[float, float],
        t_kick_w: float,
        flight_w: float,
        delivery_lbl: str,
        total_dur_est: float,
    ) -> None:
        try:
            blx, bly = ctx.pitch.screen_to_logical(float(ball_xy[0]), float(ball_xy[1]))
            tlx, tly = ctx.pitch.screen_to_logical(float(tgt_xy[0]), float(tgt_xy[1]))
            dist_m = max(1.0, math.hypot(float(tlx) - float(blx), float(tly) - float(bly)))
        except Exception:
            dist_m = 22.0
        eff_wc = resolve_default_wall_count(delivery_lbl, dist_m, getattr(step, "wall_count", None))
        if eff_wc <= 0:
            return
        def_c, def_k = _resolve_def_club_and_kit()
        if not def_c:
            return
        wall_ents = build_deadball_wall_entities(
            pitch=ctx.pitch,
            bg_ctx=ctx.bg_ctx,
            ball_screen_xy=ball_xy,
            target_screen_xy=tgt_xy,
            t_kick=t_kick_w,
            flight_dur=flight_w,
            total_duration_sec=max(6.0, total_dur_est),
            def_club=def_c,
            def_kit=def_k,
            num_wall=eff_wc,
            wall_jump=bool(getattr(step, "wall_jump", True)),
            exclude_ids=_collect_wall_exclude_ids(),
            base_dir=ctx.project_root,
            paths_cfg=ctx.bg_ctx.get("paths_cfg", {}),
            is_front=ctx.is_front,
            is_away_goal=ctx.is_away_goal,
        )
        if wall_ents:
            state.wall_entities.extend(wall_ents)

    if eff_delivery == "direct_shot":
        gt = getattr(ctx.pitch, "goal_targets", None) or {}
        g_mid = gt.get("goal_middle") or gt.get("mid_low") or {"x": 1280.0, "y": 710.0}
        goal_mid_x = float(g_mid.get("x", 1280.0))
        goal_mid_y = float(g_mid.get("y", 710.0))
        target_pos = (goal_mid_x, goal_mid_y)

        if step.action_override:
            fk_action = step.action_override
        elif raw_foot == "left":
            fk_action = "free_kick_l"
        elif raw_foot == "right":
            fk_action = "free_kick_r"
        else:
            # Auto foot selection: right foot from left side curling in, left foot from right side
            fk_action = "free_kick_r" if float(fk_pos[0]) < goal_mid_x else "free_kick_l"

        kick_view = resolve_actor_view_from_vectors(
            fk_pos,
            target_pos,
            camera_view=ctx.view_id_str,
            fallback_view=state.entity_views.get(taker, "CAM_back"),
            use_eight_way=is_eight_way_active(ctx),
        )
        if step.view_override and step.view_override not in ("auto", None, ""):
            kick_view = step.view_override
        p_sc_kick = get_player_scale(fk_pos[1], ctx.bg_ctx)
        anc_x, anc_y = get_action_contact_screen_offset(
            fk_action, kick_view, p_sc_kick, ctx.project_root / "config" / "actions"
        )
        kicker_root_pos = (
            round(float(fk_pos[0]) - float(anc_x), 2),
            round(float(fk_pos[1]) - float(anc_y), 2),
        )

        # SSOT Run-Up Route (Frame 1..5 at start_pos -> Frame 5..contact_frame to kicker_root_pos -> stationary)
        runup_plan = _build_deadball_free_kick_runup_plan(
            fk_action=fk_action,
            ball_pos=fk_pos,
            target_pos=target_pos,
            end_pos=kicker_root_pos,
            ctx=ctx,
            clamp_to_pitch=True,
        )
        if not state.entity_actions.get(taker):
            state.entity_spawns[taker] = runup_plan["start_pos"]
            state.entity_positions[taker] = runup_plan["start_pos"]
        else:
            state.entity_positions[taker] = runup_plan["start_pos"]
        state.pending_deadball_runup = runup_plan

        state.current_time = t0
        state.ball_pos = fk_pos
        state.ball_carrier = taker

        norm_fk_outcome = _normalize_shot_outcome(step.outcome)
        # Resolve inline rebound target (free point or outfield teammate) without any GK timeline step
        fk_reb_pos = getattr(step, "rebound_target_pos", None) or getattr(step, "rebound_pos", None)
        fk_reb_actor = getattr(step, "rebound_target_actor", None)
        if norm_fk_outcome == "gk_block" and fk_reb_pos is None:
            if next_step is not None:
                _ns_t = str(getattr(next_step, "step_type", "") or "").lower()
                if _ns_t == "run" and getattr(next_step, "target_pos", None) is not None:
                    _ns_xy = resolve_pos_to_screen(next_step.target_pos, ctx.pitch, (1280.0, 820.0))
                    fk_reb_pos = {"x": float(_ns_xy[0]), "y": float(_ns_xy[1])}
                elif _ns_t in ("finish", "lob_finish") and getattr(next_step, "start_pos", None) is not None:
                    _ns_xy = resolve_pos_to_screen(next_step.start_pos, ctx.pitch, (1280.0, 820.0))
                    fk_reb_pos = {"x": float(_ns_xy[0]), "y": float(_ns_xy[1])}
            if fk_reb_pos is None and fk_reb_actor:
                _ra_id = resolve_actor_id(fk_reb_actor, ctx.playbook, default_role="striker")
                _ra_pos = state.entity_positions.get(_ra_id) or state.entity_spawns.get(_ra_id)
                if _ra_pos is not None:
                    fk_reb_pos = {"x": float(_ra_pos[0]), "y": float(_ra_pos[1])}
        shot_step = step.model_copy(update={
            "step_type": "finish",
            "actor": taker,
            "start_pos": {"x": float(kicker_root_pos[0]), "y": float(kicker_root_pos[1])},
            "action_override": fk_action,
            "view_override": kick_view,
            "turn_transition": False,
            "finish_target": step.finish_target or "goal_left_corner",
            "outcome": norm_fk_outcome,
            "gk_behavior": "catch" if norm_fk_outcome == "gk_catch" else ("block" if norm_fk_outcome == "gk_block" else "stay_on_line"),
            "block_direction": step.block_direction or "ins_feld",
            "rebound_pos": fk_reb_pos,
            "rebound_target_pos": fk_reb_pos,
            "rebound_target_actor": fk_reb_actor,
            "rebound_apex_px": getattr(step, "rebound_apex_px", None),
        })
        res = resolve_finish_step(shot_step, state, ctx)
        t_kick_res = float(res.get("t_kick", t0 + 0.733))
        t_goal_res = float(res.get("t_goal", t_kick_res + 0.75))
        flight_res = max(0.25, round(t_goal_res - t_kick_res, 3))
        # Use GROUND-LEVEL goal-line point (z=0) for wall geometry, NEVER elevated crossbar ball_ty!
        lp_g = gt.get("left_post_goalline") or {}
        rp_g = gt.get("right_post_goalline") or {}
        if "x" in lp_g and "y" in lp_g and "x" in rp_g and "y" in rp_g:
            wall_tgt_x = (float(lp_g["x"]) + float(rp_g["x"])) / 2.0
            wall_tgt_y = (float(lp_g["y"]) + float(rp_g["y"])) / 2.0
        else:
            wall_tgt_x = float(res.get("ball_tx_low", goal_mid_x))
            wall_tgt_y = float(res.get("ball_ty_low", goal_mid_y))
        wall_tgt_xy = (round(wall_tgt_x, 2), round(wall_tgt_y, 2))
        _maybe_attach_wall(fk_pos, wall_tgt_xy, t_kick_res, flight_res, "direct_shot", t_goal_res + 4.5)
        state.free_kick_deadball_info = {
            "fk_pos": fk_pos,
            "t_kick": round(t_kick_res, 3),
            "t_goal": round(t_goal_res, 3) if res.get("is_goal") else None,
            "delivery_type": "direct_shot",
            "taker": taker,
            "target_pos": wall_tgt_xy,
            "outcome": step.outcome or "goal",
            "is_goal": bool(res.get("is_goal", False)),
        }
        if norm_fk_outcome == "gk_block" and res.get("gk_entity") is not None:
            t_reb_land = round(t_goal_res + 0.55, 3)
            reb_tgt_xy = (
                (float(fk_reb_pos["x"]), float(fk_reb_pos["y"]))
                if isinstance(fk_reb_pos, dict) and "x" in fk_reb_pos and "y" in fk_reb_pos
                else (float(goal_mid_x), float(goal_mid_y) + 95.0)
            )
            tx_1 = float(res.get("ball_tx", goal_mid_x))
            ty_1 = float(res.get("ball_ty", goal_mid_y))
            b_sx, b_sy = float(fk_pos[0]), float(fk_pos[1])
            reb_apex = float(getattr(step, "rebound_apex_px", None) or 95.0)
            _fps_fk = max(1.0, float(getattr(ctx, "fps", 30.0) or 30.0))
            _dt_f = 1.0 / _fps_fk
            # Segment 1: free-kick flight from fk_pos to GK block contact (tx_1, ty_1)
            f1_pos, f1_scale, f1_rot = [], [], []
            n1 = max(2, int(round((t_goal_res - t_kick_res) * _fps_fk)))
            for _k in range(n1 + 1):
                _u = _k / n1
                _t = round(t_kick_res + _u * (t_goal_res - t_kick_res), 4)
                _x = round(b_sx + _u * (tx_1 - b_sx), 2)
                _gy = round(b_sy + _u * (ty_1 - b_sy), 2)
                _y = round(_gy - 4.0 * 110.0 * _u * (1.0 - _u), 2)
                f1_pos.append({"t": _t, "x": _x, "y": _y, "ground_y": _gy})
                f1_scale.append({"t": _t, "s": 1.0})
                f1_rot.append({"t": _t, "r": round(720.0 * _u, 1)})
            state.add_ball_segment(t_kick_res, t_goal_res, f1_pos, f1_scale, f1_rot)
            # Segment 2: controlled rebound from GK contact (tx_1, ty_1) to reb_tgt_xy
            r_pos, r_scale, r_rot = [], [], []
            n2 = max(2, int(round((t_reb_land - t_goal_res) * _fps_fk)))
            for _k in range(n2 + 1):
                _u = _k / n2
                _t = round(t_goal_res + _u * (t_reb_land - t_goal_res), 4)
                _x = round(tx_1 + _u * (reb_tgt_xy[0] - tx_1), 2)
                _gy = round(ty_1 + _u * (reb_tgt_xy[1] - ty_1), 2)
                _y = round(_gy - 4.0 * reb_apex * _u * (1.0 - _u), 2)
                r_pos.append({"t": _t, "x": _x, "y": _y, "ground_y": _gy})
                r_scale.append({"t": _t, "s": 1.0})
                r_rot.append({"t": _t, "r": round(720.0 + 360.0 * _u, 1)})
            state.add_ball_segment(t_goal_res, t_reb_land, r_pos, r_scale, r_rot)
            state.first_gk_entity = res.get("gk_entity")
            state.is_rebound_sequence = True
            state.rebound_info = {
                "t_kick_1": round(t_kick_res, 3),
                "t_contact": round(t_goal_res, 3),
                "t_rebound": t_reb_land,
                "reb_target": reb_tgt_xy,
            }
            state.current_time = t_reb_land
            state.ball_pos = reb_tgt_xy
            state.ball_carrier = None
        return res

    # Cross / Pass free-kick path
    target_pos = resolve_pos_to_screen(step.target_pos, ctx.pitch, (1280.0, 800.0))
    dx_fk = float(target_pos[0]) - float(fk_pos[0])
    if step.action_override:
        fk_action = step.action_override
    elif raw_foot == "left":
        fk_action = "free_kick_l"
    elif raw_foot == "right":
        fk_action = "free_kick_r"
    else:
        fk_action = "free_kick_l" if dx_fk < 0.0 else "free_kick_r"

    # SSOT Anchor Alignment: position taker root so contact_anchor touches stationary free-kick ball at contact_frame
    kick_view = resolve_actor_view_from_vectors(
        fk_pos,
        target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=state.entity_views.get(taker, "CAM_back"),
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        kick_view = step.view_override
    p_sc_kick = get_player_scale(fk_pos[1], ctx.bg_ctx)
    anc_x, anc_y = get_action_contact_screen_offset(
        fk_action, kick_view, p_sc_kick, ctx.project_root / "config" / "actions"
    )
    kicker_root_pos = (
        round(float(fk_pos[0]) - float(anc_x), 2),
        round(float(fk_pos[1]) - float(anc_y), 2),
    )

    # SSOT Run-Up Route (Frame 1..5 at start_pos -> Frame 5..contact_frame to kicker_root_pos -> stationary)
    runup_plan = _build_deadball_free_kick_runup_plan(
        fk_action=fk_action,
        ball_pos=fk_pos,
        target_pos=target_pos,
        end_pos=kicker_root_pos,
        ctx=ctx,
        clamp_to_pitch=True,
    )
    if not state.entity_actions.get(taker):
        state.entity_spawns[taker] = runup_plan["start_pos"]
        state.entity_positions[taker] = runup_plan["start_pos"]
    else:
        state.entity_positions[taker] = runup_plan["start_pos"]
    state.pending_deadball_runup = runup_plan

    state.current_time = t0
    state.ball_pos = fk_pos
    state.ball_carrier = taker

    eff_flight_dur = float(step.flight_dur or 1.05)
    delivery_step = step.model_copy(update={
        "step_type": "flank",
        "start_pos": {"x": float(kicker_root_pos[0]), "y": float(kicker_root_pos[1])},
        "action_override": fk_action,
        "view_override": kick_view,
        "turn_transition": False,
        "pass_style": step.pass_style if step.pass_style not in (None, "", "flat") else "cross",
        "flank_type": step.flank_type or "high_cross",
        "flight_dur": eff_flight_dur,
        "apex_height": float(step.apex_height or 175.0),
    })
    resolve_pass_step(delivery_step, state, ctx, next_step=next_step)
    from pipeline.playbook_helpers import get_action_timing
    c_sec_fk, _ = get_action_timing(fk_action, 0.733, 1.533)
    t_kick_cross = round(t0 + c_sec_fk, 3)
    _maybe_attach_wall(fk_pos, target_pos, t_kick_cross, eff_flight_dur, "cross", state.current_time + 4.0)
    state.free_kick_deadball_info = {
        "fk_pos": fk_pos,
        "t_kick": t_kick_cross,
        "t_goal": None,
        "delivery_type": "cross",
        "taker": taker,
        "target_pos": target_pos,
        "outcome": step.outcome or "goal",
        "is_goal": False,
    }
    return None

