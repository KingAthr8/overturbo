"""Layer 3: High-level play sequence orchestration (execute_play_sequence)."""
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
from pipeline.resolvers.open_play.dribble_and_turn import (
    resolve_turn_transition,
    generate_turn_ball_keys,
    load_dribble_anchors,
    compute_dribble_ball_keys,
    resolve_carry_step,
    resolve_skill_step,
    resolve_turn_step,
    resolve_run_step,
    resolve_idle_step,
)
from pipeline.resolvers.open_play.duel_and_tackle import (
    prepare_tackle_handoffs,
    resolve_tackle_step,
)
from pipeline.resolvers.open_play.passing import (
    resolve_pass_step,
    calculate_receiver_reception_point,
)
from pipeline.resolvers.open_play.shooting import (
    resolve_initial_rebound_shot,
    resolve_finish_step,
)
from pipeline.resolvers.open_play.set_pieces import (
    _build_free_kick_attack_support_entities,
    enforce_free_kick_915m_clearance,
    resolve_corner_kick_step,
    resolve_free_kick_step,
)
from pipeline.resolvers.open_play.celebration import (
    _seg_point_dist_2d,
    build_ease_in_routes,
    deflect_celebration_run_around_obstacles,
    avoid_ambient_obstacles_in_celebration,
)
from pipeline.resolvers.open_play.track_converter import (
    convert_player_tracks_to_steps,
)

def _init_ball_spawn_from_track(
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    tracks_data: Any,
    state: PlayState,
    ctx: StepContext,
) -> Tuple[Optional[str], Tuple[float, float]]:
    """Initializes ball spawn, bound carrier, and track-defined views/positions."""
    pitch = ctx.pitch
    direction = ctx.direction
    ball_spawn = getattr(playbook, "ball_spawn", None)
    _first_step_is_dead_ball = bool(steps) and (
        steps[0].step_type in ("corner_kick", "free_kick")
        or getattr(steps[0], "set_piece_type", None) in ("corner", "free_kick")
    )
    bound_ball_actor = None
    if ball_spawn and not _first_step_is_dead_ball:
        spawn_actor_id = getattr(ball_spawn, "actor_id", None)
        spawn_x = getattr(ball_spawn, "x", None)
        spawn_y = getattr(ball_spawn, "y", None)
        if isinstance(ball_spawn, dict):
            spawn_actor_id = ball_spawn.get("actor_id")
            spawn_x = ball_spawn.get("x")
            spawn_y = ball_spawn.get("y")

        if spawn_actor_id:
            spawn_actor = resolve_actor_id(str(spawn_actor_id), playbook)
            actor_pos = None
            first_tackle = next((step for step in steps if step.step_type == "tackle"), None)
            track_items = tracks_data.items() if isinstance(tracks_data, dict) else []
            for track_key, track in track_items:
                track_player_id = (
                    getattr(track, "player_id", None)
                    or (track.get("player_id") if isinstance(track, dict) else None)
                    or track_key
                )
                if str(spawn_actor_id) not in (str(track_key), str(track_player_id)):
                    continue
                actor_pos = (
                    getattr(track, "spawn_pos", None)
                    or (track.get("spawn_pos") if isinstance(track, dict) else None)
                )
                spawn_actor = str(track_player_id)
                break
            track_actor_pos = actor_pos
            if actor_pos is None:
                actor_step = next(
                    (
                        step for step in steps
                        if resolve_actor_id(step.actor, playbook) == spawn_actor
                    ),
                    None,
                )
                actor_pos = actor_step.start_pos if actor_step else None
            first_tackle_loser = (
                resolve_actor_id(first_tackle.secondary_actor or spawn_actor, playbook)
                if first_tackle is not None
                else None
            )
            if first_tackle is not None and first_tackle_loser == spawn_actor and track_actor_pos is None:
                tackle_pos = resolve_pos_to_screen(
                    first_tackle.target_pos or first_tackle.start_pos,
                    pitch,
                    state.ball_pos,
                )
                tackle_lx, tackle_ly = pitch.screen_to_logical(*tackle_pos)
                dribble_start_lx = tackle_lx - direction * 2.0
                actor_pos = pitch.logical_to_screen(dribble_start_lx, tackle_ly)
            state.ball_pos = resolve_pos_to_screen(actor_pos, pitch, state.ball_pos)
            state.ball_carrier = spawn_actor
            bound_ball_actor = spawn_actor
            state.bound_ball_actor = bound_ball_actor
        elif spawn_x is not None and spawn_y is not None:
            state.ball_pos = resolve_pos_to_screen(
                {"x": float(spawn_x), "y": float(spawn_y)},
                pitch,
                state.ball_pos,
            )
    elif steps:
        first_step = steps[0]
        if first_step.step_type == "tackle":
            state.ball_pos = resolve_pos_to_screen(first_step.target_pos, pitch, state.ball_pos)
        elif first_step.step_type in ("corner_kick", "free_kick"):
            state.ball_pos = resolve_pos_to_screen(first_step.start_pos, pitch, state.ball_pos)
            state.ball_carrier = resolve_actor_id(first_step.actor, playbook, default_role="passer")
        elif first_step.step_type in ("carry", "skill", "pass", "flank", "clearance", "finish"):
            state.ball_pos = resolve_pos_to_screen(first_step.start_pos, pitch, state.ball_pos)

    # Initial-Views und explizite Spawn-Positionen der Akteure aus den PlayerTracks vorbelegen
    if tracks_data:
        track_items = tracks_data.items() if isinstance(tracks_data, dict) else []
        for k, t in track_items:
            p_id = str(getattr(t, "player_id", None) or (t.get("player_id") if isinstance(t, dict) else k))
            init_v = getattr(t, "initial_view", None) or (t.get("initial_view") if isinstance(t, dict) else None)
            if init_v and init_v not in ("auto", None, ""):
                state.entity_views[p_id] = init_v
                state.entity_views[k] = init_v
            t_spawn = getattr(t, "spawn_pos", None) or (t.get("spawn_pos") if isinstance(t, dict) else None)
            if t_spawn is not None:
                scr_sp = resolve_pos_to_screen(t_spawn, pitch, None)
                if scr_sp is not None:
                    state.entity_spawns.setdefault(p_id, scr_sp)
                    state.entity_positions.setdefault(p_id, scr_sp)

    initial_ball_spawn_pos = state.ball_pos
    return bound_ball_actor, initial_ball_spawn_pos


def _dispatch_sequence_steps(
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    state: PlayState,
    ctx: StepContext,
) -> Tuple[Optional[Dict[str, Any]], List[float]]:
    """Executes the chronological step chain and returns (finish_result, step_start_times)."""
    finish_result = None
    step_start_times: List[float] = []

    for i, step in enumerate(steps):
        step_start_times.append(round(float(state.current_time), 3))
        _step_res: Optional[Dict[str, Any]] = None
        imm_next = steps[i + 1] if i + 1 < len(steps) else None
        cur_act = resolve_actor_id(step.actor or state.ball_carrier, playbook, default_role="striker")
        next_actor_step = next(
            (s for s in steps[i + 1:] if resolve_actor_id(s.actor or cur_act, playbook, default_role="striker") == cur_act),
            imm_next,
        )
        if step.step_type == "tackle":
            resolve_tackle_step(step, state, ctx, next_step=imm_next)
        elif step.step_type == "carry":
            resolve_carry_step(step, state, ctx, next_step=next_actor_step)
        elif step.step_type == "skill":
            resolve_skill_step(step, state, ctx)
        elif step.step_type == "corner_kick":
            rec_id = resolve_actor_id(step.secondary_actor, playbook, default_role="defender")
            next_rec_step = next(
                (s for s in steps[i + 1:] if resolve_actor_id(s.actor or rec_id, playbook, default_role="defender") == rec_id),
                imm_next,
            )
            resolve_corner_kick_step(step, state, ctx, next_step=next_rec_step)
        elif step.step_type == "free_kick":
            rec_id = resolve_actor_id(step.secondary_actor, playbook, default_role="striker")
            next_rec_step = next(
                (s for s in steps[i + 1:] if resolve_actor_id(s.actor or rec_id, playbook, default_role="striker") == rec_id),
                imm_next,
            )
            _fk_res = resolve_free_kick_step(step, state, ctx, next_step=next_rec_step)
            if isinstance(_fk_res, dict):
                finish_result = _fk_res
        elif step.step_type in ("pass", "flank", "clearance"):
            rec_id = resolve_actor_id(step.secondary_actor, playbook, default_role="striker")
            next_rec_step = next(
                (s for s in steps[i + 1:] if resolve_actor_id(s.actor or rec_id, playbook, default_role="striker") == rec_id),
                imm_next,
            )
            eff_step = step
            if step.step_type == "clearance" and not step.action_override:
                c_style = str(getattr(step, "clearance_style", None) or "header").lower()
                c_start = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos)
                c_target = resolve_pos_to_screen(step.target_pos, ctx.pitch, (1280.0, 900.0))
                dx_c = float(c_target[0]) - float(c_start[0])
                p_foot = str(getattr(step, "pass_foot", "auto") or "auto").lower()
                use_left = (p_foot == "left") or (p_foot not in ("right", "left") and dx_c < 0.0)
                if c_style == "volley":
                    mapped_act = resolve_volley_action_id(step, c_start, c_target)
                elif c_style == "block":
                    mapped_act = "jump_block"
                elif c_style == "foot":
                    mapped_act = "pass_l" if use_left else "pass_r"
                else:
                    mapped_act = "header"
                c_updates: Dict[str, Any] = {"action_override": mapped_act}
                if c_style in ("header", "block", "volley") and step.turn_transition in ("auto", None):
                    c_updates["turn_transition"] = False
                eff_step = step.model_copy(update=c_updates)
            resolve_pass_step(eff_step, state, ctx, next_step=next_rec_step)
        elif step.step_type == "turn":
            resolve_turn_step(step, state, ctx, next_step=next_actor_step)
        elif step.step_type == "run":
            state.last_run_actual_start = None
            resolve_run_step(step, state, ctx, next_step=next_actor_step)
            if getattr(state, "last_run_actual_start", None) is not None and step_start_times:
                step_start_times[-1] = round(float(state.last_run_actual_start), 3)
        elif step.step_type == "idle":
            resolve_idle_step(step, state, ctx)
        elif step.step_type == "clearance_fail":
            resolve_clearance_fail_step(step, state, ctx, resolve_actor_id, next_step=imm_next)
        elif step.step_type == "aerial_duel":
            resolve_aerial_duel_step(step, state, ctx, resolve_actor_id, next_step=imm_next)
        elif step.step_type == "self_layoff":
            resolve_self_layoff_step(step, state, ctx, resolve_actor_id, next_step=imm_next)
        elif step.step_type in ("gk_parry", "gk_parry_step"):
            resolve_gk_parry_step(step, state, ctx, resolve_actor_id, next_step=imm_next)
        elif step.step_type in ("finish", "lob_finish"):
            next_is_gk_parry = (
                imm_next is not None
                and str(getattr(imm_next, "step_type", "") or "").lower() in ("gk_parry", "gk_parry_step")
            )
            has_subsequent_finish = any(s.step_type in ("finish", "lob_finish") for s in steps[i + 1:])
            step_is_rebound_initial = (has_subsequent_finish and step.outcome in ("gk_block", "defender_block", "miss_post", "rebound"))
            if next_is_gk_parry:
                resolve_parry_coupled_shot(step, state, ctx, resolve_actor_id, parry_step=imm_next)
            elif step_is_rebound_initial:
                res = resolve_initial_rebound_shot(step, state, ctx)
                _step_res = res if isinstance(res, dict) else None
                state.direct_flank_finish = None
                state.first_gk_entity = res.get("gk_entity")
                state.is_rebound_sequence = True
                if res.get("is_post_hit") and res.get("t_post") is not None:
                    state.t_post = res.get("t_post")
            else:
                finish_result = resolve_finish_step(step, state, ctx)
                _step_res = finish_result if isinstance(finish_result, dict) else None
                if getattr(state, "first_gk_entity", None):
                    finish_result["gk_entity"] = state.first_gk_entity
                    finish_result["is_rebound"] = True

        # Record exact resolved time window for (source_track_id, source_action_index)
        _src_tid = getattr(step, "source_track_id", None)
        _src_aidx = getattr(step, "source_action_index", None)
        _t_w0 = float(step_start_times[-1]) if step_start_times else 0.0
        _t_w1 = round(max(_t_w0, float(state.current_time), float(state.entity_end_times.get(cur_act, _t_w0))), 3)
        _is_rel = step.step_type in ("pass", "flank", "finish", "lob_finish", "clearance", "free_kick", "corner_kick")
        if step.step_type in ("finish", "lob_finish"):
            _f_tshot = None
            if isinstance(_step_res, dict):
                _raw_ts = _step_res.get("t_shot") if _step_res.get("t_shot") is not None else _step_res.get("t_kick")
                if _raw_ts is not None:
                    _f_tshot = float(_raw_ts)
            if _f_tshot is None and state.mode_timeline:
                _last_mt = float(state.mode_timeline[-1].get("t_start", 0.0))
                if _last_mt >= _t_w0 - 0.15:
                    _f_tshot = _last_mt
            _t_imp = round(_f_tshot, 3) if _f_tshot is not None else round(_t_w0 + 0.35 * max(0.0, _t_w1 - _t_w0), 3)
        elif step.step_type in ("pass", "flank", "clearance", "free_kick", "corner_kick"):
            _lp = getattr(state, "last_pass_info", None) or {}
            if _lp.get("t_kick") is not None and float(_lp["t_kick"]) >= _t_w0 - 0.05:
                _t_imp = round(float(_lp["t_kick"]), 3)
            elif state.mode_timeline and float(state.mode_timeline[-1].get("t_start", 0.0)) >= _t_w0 - 0.05:
                _t_imp = round(float(state.mode_timeline[-1]["t_start"]), 3)
            else:
                _t_imp = round(_t_w0 + min(0.35, 0.45 * max(0.0, _t_w1 - _t_w0)), 3)
        else:
            _t_imp = round(0.5 * (_t_w0 + _t_w1), 3)

        _win_entry = {
            "t_start": round(_t_w0, 3),
            "t_end": round(_t_w1, 3),
            "t_impact": round(_t_imp, 3),
            "actor_id": cur_act,
            "step_type": step.step_type,
            "is_ball_release": _is_rel,
            "t_release": round(_t_imp, 3) if _is_rel else None,
        }
        if _src_tid is not None and _src_aidx is not None:
            state.track_action_windows[(str(_src_tid), int(_src_aidx))] = dict(_win_entry)
            if cur_act and str(cur_act).lower() != str(_src_tid).lower():
                state.track_action_windows[(str(cur_act).lower(), int(_src_aidx))] = dict(_win_entry)
        _rec_src_tid = getattr(step, "receiver_source_track_id", None)
        _rec_src_aidx = getattr(step, "receiver_source_action_index", None)
        if _rec_src_tid is not None and _rec_src_aidx is not None:
            _rec_act_id = resolve_actor_id(step.secondary_actor, playbook, default_role="striker")
            _rec_w1 = round(max(_t_w0, float(state.current_time), float(state.entity_end_times.get(_rec_act_id, _t_w1))), 3)
            _rec_entry = {
                "t_start": round(_t_w0, 3),
                "t_end": _rec_w1,
                "t_impact": round(0.5 * (_t_w0 + _rec_w1), 3),
                "actor_id": _rec_act_id,
                "step_type": "run",
                "is_ball_release": False,
                "t_release": None,
            }
            state.track_action_windows[(str(_rec_src_tid), int(_rec_src_aidx))] = dict(_rec_entry)
            if _rec_act_id and str(_rec_act_id).lower() != str(_rec_src_tid).lower():
                state.track_action_windows[(str(_rec_act_id).lower(), int(_rec_src_aidx))] = dict(_rec_entry)

    return finish_result, step_start_times


def _resolve_actor_team_roles(
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    tracks_data: Any,
    state: PlayState,
    project_root: Path,
) -> Dict[str, str]:
    """Resolves attack/defense team roles for all sequence and tackle actors."""
    celeb_run_vec: Tuple[float, float] = (0.0, 0.0)
    actor_team_roles = collect_actor_team_roles(playbook, steps)
    explicit_role_actors = {
        str(getattr(track, "player_id", "") or key)
        for key, track in (tracks_data or {}).items()
    }
    explicit_role_actors.update(
        resolve_actor_id(step.actor, playbook)
        for step in steps if step.actor and step.team_role in ("attack", "defense")
    )
    attacking_team = getattr(playbook, "attacking_team", None) or playbook.home_team
    defending_team = getattr(playbook, "defending_team", None) or playbook.away_team
    for winner, loser in state.tackle_opponents:
        if winner not in explicit_role_actors:
            winner_club = load_player_config(winner, project_root).get("club_id")
            if winner_club == attacking_team:
                actor_team_roles[winner] = "attack"
            elif winner_club == defending_team:
                actor_team_roles[winner] = "defense"
        if loser not in actor_team_roles:
            loser_club = load_player_config(loser, project_root).get("club_id")
            if loser_club == attacking_team:
                actor_team_roles[loser] = "attack"
            elif loser_club == defending_team:
                actor_team_roles[loser] = "defense"
            else:
                actor_team_roles[loser] = "attack" if actor_team_roles.get(winner) == "defense" else "defense"
    return actor_team_roles


def _resolve_actor_entity_role(
    actor_id: str,
    shooter: Optional[str],
    steps: List[PlayStep],
    playbook: OpenPlayPlaybook,
    actor_team_roles: Dict[str, str],
) -> str:
    """Assigns the entity role label (striker/passer/creator/defender/support)."""
    # Rollen-Hygiene auf Entity-Ebene: ausschließlich der echte Torschütze trägt role == 'striker',
    # vorgeschaltete Pass-/Flankengeber erhalten 'passer', Herausforderer 'defender'.
    if shooter and actor_id == shooter:
        eff_role = "striker"
    elif any(
        getattr(st, "step_type", "") in ("pass", "flank") and resolve_actor_id(st.actor, playbook, "passer") == actor_id
        for st in steps
    ):
        eff_role = "passer"
    elif any(
        getattr(st, "step_type", "") == "aerial_duel" and resolve_actor_id(st.actor, playbook, "passer") == actor_id
        for st in steps
    ):
        eff_role = "creator"
    elif actor_team_roles.get(actor_id) == "defense":
        eff_role = "defender"
    else:
        eff_role = "support"
    return eff_role


def _pad_actor_tail_actions(
    actor_id: str,
    actions: List[Dict[str, Any]],
    spawn_pos: Tuple[float, float],
    cur_end: float,
    last_view: str,
    total_duration: float,
    celeb_run_vec: Tuple[float, float],
    *,
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    state: PlayState,
    ctx: StepContext,
    finish_result: Optional[Dict[str, Any]],
    is_goal: bool,
    shooter: Optional[str],
    gk_final_pos: Optional[Tuple[float, float]],
    actor_team_roles: Dict[str, str],
) -> Tuple[float, Tuple[float, float]]:
    """Pads an actor timeline up to total_duration (celebration, disappointed, or idle)."""
    pitch = ctx.pitch
    project_root = ctx.project_root
    view_id_str = ctx.view_id_str
    bg_ctx = ctx.bg_ctx
    is_away_goal = ctx.is_away_goal
    def _seg_point_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        sdx, sdy = x2 - x1, y2 - y1
        sl2 = sdx * sdx + sdy * sdy
        if sl2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        u = max(0.0, min(1.0, ((px - x1) * sdx + (py - y1) * sdy) / sl2))
        return math.hypot(px - (x1 + u * sdx), py - (y1 + u * sdy))


    # Restzeit bis total_duration polstern
    if cur_end < total_duration - 0.05:
        pad_dur = round(total_duration - cur_end, 3)
        cur_p = state.entity_positions.get(actor_id, spawn_pos)
        if is_goal and actor_id == shooter:
            # Schütze jubelt nach dem Tor
            # Home side: Schütze läuft standardmäßig nach links (CAM_side_left, -X)
            # Away side: Schütze läuft standardmäßig nach rechts (CAM_side_right, +X)
            is_away = bool(
                ctx.is_away_goal
                or getattr(pitch, "is_away", False)
                or (not ctx.is_front and finish_result and finish_result.get("ball_tx", 0.0) > 1280.0)
            )
            dy_turn = 0.0
            dx_turn_mag = 35.0
            if not ctx.is_front:
                # In side_view: Lauf nach unten zur Kamera (+Y, CAM_front)
                celeb_run_view = "CAM_front"
                celeb_dir = 1.0 if is_away else -1.0
                run_dx = 0.0
                run_dy = 75.0  # Realistischer Jubellauf (3.5 m/s); 220.0 war viel zu schnell!
                if is_away:
                    turn_action_id = "turn_to_run_r"
                    turn_view = "CAM_side_right"
                else:
                    turn_action_id = "turn_to_run_l"
                    turn_view = "CAM_side_left"
                celeb_run_view = compute_relative_turn_view(turn_view, turn_action_id)
            else:
                celeb_dir = 1.0 if is_away else -1.0
                # Paket D.2: Kräftigerer horizontaler Jubellauf (360-440px) für spürbaren TV-Kameraschwenk
                # Richtung freie Seitenlinie/Eckfahne (mit sauberem 2560px-Canvas-Clamp).
                # Im goal_review-Replay kompakter auslaufen (+Y weg vom Tor/Keeper), damit kein
                # Zusammenstoß zwischen Torschütze und Torwart entsteht.
                is_goal_review_view = "goal_review" in str(ctx.view_id_str).lower()
                base_run_mag = 160.0 if is_goal_review_view else 260.0
                run_dx = base_run_mag * celeb_dir
                run_dy = 95.0 if (is_goal_review_view and cur_p[1] < 860.0) else 0.0
                if is_goal_review_view and cur_p[1] < 860.0:
                    dy_turn = 22.0

                # Celebration-Clearance am Torwart vorbei (verhindert Kreuzen des sitzenden Keepers):
                # Prüft bei Nahdistanz-Toren (cur_y < 860px), ob der Jubellauf
                # zu nahe am Keeper vorbeiführt -> Diagonal-Ausweichen Richtung Kamera (+Y)
                # und/oder Umschwenken auf die freie Torseite.
                # Planungs-Cap entspricht exakt max_turn_step_px = 12.0 beim Ausführen (kein virtueller 79px-Rutschschritt!)
                _pivot_cap_px = 12.0

                def _cap_turn_preview(dx_v: float, dy_v: float) -> Tuple[float, float]:
                    t_len = math.hypot(dx_v, dy_v)
                    if t_len > _pivot_cap_px and t_len > 1e-6:
                        sc = _pivot_cap_px / t_len
                        return (round(dx_v * sc, 1), round(dy_v * sc, 1))
                    return (round(dx_v, 1), round(dy_v, 1))

                _clear_y_thresh = 860.0 if is_goal_review_view else 800.0
                _clear_min_dist = 140.0 if is_goal_review_view else 105.0
                if gk_final_pos is not None and cur_p[1] < _clear_y_thresh:
                    gkx, gky = gk_final_pos
                    gk_on_planned_side = ((gkx - cur_p[0]) * celeb_dir > -45.0)
                    _tdx_def, _tdy_def = _cap_turn_preview(celeb_dir * 35.0, dy_turn)
                    p_turn_def = (cur_p[0] + _tdx_def, cur_p[1] + _tdy_def)
                    p_run_def = (p_turn_def[0] + run_dx, p_turn_def[1] + run_dy)
                    min_d_def = min(
                        _seg_point_dist(gkx, gky, cur_p[0], cur_p[1], p_turn_def[0], p_turn_def[1]),
                        _seg_point_dist(gkx, gky, p_turn_def[0], p_turn_def[1], p_run_def[0], p_run_def[1]),
                    )
                    if (abs(cur_p[1] - gky) < 95.0 and gk_on_planned_side) or (min_d_def < _clear_min_dist):
                        # Option A: Geplante Seite mit diagonaler Ausweich-Komponente nach vorne (+Y)
                        cand_a_dy = 115.0 if cur_p[1] < 765.0 else 95.0
                        cand_a_turn_dy = 25.0
                        _tdx_a, _tdy_a = _cap_turn_preview(celeb_dir * 35.0, cand_a_turn_dy)
                        p_t_a = (cur_p[0] + _tdx_a, cur_p[1] + _tdy_a)
                        p_r_a = (p_t_a[0] + celeb_dir * base_run_mag, p_t_a[1] + cand_a_dy)
                        dist_a_run = _seg_point_dist(gkx, gky, p_t_a[0], p_t_a[1], p_r_a[0], p_r_a[1])
                        dist_a_turn_end = math.hypot(p_t_a[0] - gkx, p_t_a[1] - gky)

                        # Option B: Freie Gegenseite (-celeb_dir) weg vom Keeper + kräftiger Auslauf-Schritt nach vorne
                        alt_dir = -celeb_dir
                        cand_b_dy = 120.0
                        cand_b_turn_dy = 52.0
                        cand_b_turn_dx = 60.0
                        _tdx_b, _tdy_b = _cap_turn_preview(alt_dir * cand_b_turn_dx, cand_b_turn_dy)
                        p_t_b = (cur_p[0] + _tdx_b, cur_p[1] + _tdy_b)
                        p_r_b = (p_t_b[0] + alt_dir * base_run_mag, p_t_b[1] + cand_b_dy)
                        dist_b_run = _seg_point_dist(gkx, gky, p_t_b[0], p_t_b[1], p_r_b[0], p_r_b[1])
                        dist_b_turn_end = math.hypot(p_t_b[0] - gkx, p_t_b[1] - gky)

                        if min(dist_a_run, dist_a_turn_end) < _clear_min_dist and min(dist_b_run, dist_b_turn_end) > min(dist_a_run, dist_a_turn_end):
                            celeb_dir = alt_dir
                            run_dx = base_run_mag * celeb_dir
                            run_dy = cand_b_dy
                            dy_turn = cand_b_turn_dy
                            dx_turn_mag = cand_b_turn_dx
                        else:
                            run_dy = cand_a_dy
                            dy_turn = cand_a_turn_dy
                            dx_turn_mag = 45.0 if min(dist_a_run, dist_a_turn_end) < _clear_min_dist else 35.0

                # Sauberer Canvas-Clamp für den Jubellauf (innerhalb [220 .. 2340] x [650 .. 1240])
                _est_tdx, _est_tdy = _cap_turn_preview(celeb_dir * dx_turn_mag, dy_turn)
                est_turn_x = cur_p[0] + _est_tdx
                est_turn_y = cur_p[1] + _est_tdy
                clamped_end_x = max(220.0, min(2340.0, est_turn_x + run_dx))
                clamped_end_y = max(650.0, min(1240.0, est_turn_y + run_dy))
                run_dx = round(clamped_end_x - est_turn_x, 1)
                run_dy = round(clamped_end_y - est_turn_y, 1)

                run_right = (celeb_dir > 0.0)
                fallback_celeb_view = rotate_cam_view("CAM_side_right" if run_right else "CAM_side_left", ctx.view_id_str)
                if run_dy > 15.0:
                    # 8-Wege-Kamera für diagonalen Jubellauf Richtung Kamera (CAM_front_right / CAM_front_left)
                    run_start_est = (est_turn_x, est_turn_y)
                    run_end_est = (run_start_est[0] + run_dx, run_start_est[1] + run_dy)
                    # Verfügbare Kamerawinkel des Akteurs für fast_run prüfen (Graceful Fallback auf 4-Wege)
                    avail_celeb_views: Optional[List[str]] = None
                    try:
                        from config.path_resolver import normalize_face_mode, resolve_actions_output_dir
                        _celeb_fm = normalize_face_mode(
                            getattr(ctx.playbook, "face_mode", None)
                            or (getattr(ctx, "bg_ctx", None) or {}).get("face_mode")
                        )
                        act_root = resolve_actions_output_dir(Path(ctx.project_root), face_mode=_celeb_fm)
                        if act_root.is_dir():
                            found_cams: List[str] = []
                            for cand_d in act_root.glob(f"*/*/{actor_id}/fast_run"):
                                if cand_d.is_dir():
                                    cams_here = [sub.name for sub in cand_d.iterdir() if sub.is_dir() and sub.name.startswith("CAM_")]
                                    if cams_here:
                                        found_cams = cams_here
                                        break
                            if found_cams:
                                avail_celeb_views = found_cams
                    except Exception:
                        avail_celeb_views = None

                    resolved_diag_view = resolve_actor_view_from_vectors(
                        run_start_est,
                        run_end_est,
                        camera_view=ctx.view_id_str,
                        fallback_view=fallback_celeb_view,
                        use_eight_way=is_eight_way_active(ctx),
                        available_views=avail_celeb_views,
                    )
                    # Bei deutlicher Diagonal-Komponente nach vorne (+Y > 15px) sicherstellen,
                    # dass 45°-Perspektive (CAM_front_right/left) greift, sofern Assets vorhanden sind
                    if resolved_diag_view in ("CAM_side_right", "CAM_side_left") and is_eight_way_active(ctx):
                        pref_diag = "CAM_front_right" if run_right else "CAM_front_left"
                        if avail_celeb_views is None or pref_diag in avail_celeb_views:
                            resolved_diag_view = pref_diag
                    celeb_run_view = resolved_diag_view
                else:
                    celeb_run_view = fallback_celeb_view

            celeb_run_vec = (float(run_dx), float(run_dy))

            if ctx.is_front:
                # Ausgangsansicht des Schützen VOR dem Jubel / nach dem Scissor Kick
                if finish_result and finish_result.get("is_scissor"):
                    shooter_base_view = finish_result.get("pre_scissor_view") or rotate_cam_view("CAM_back", ctx.view_id_str)
                else:
                    shooter_base_view = state.entity_views.get(actor_id) or rotate_cam_view("CAM_back", ctx.view_id_str)

                # Übergangsdrehung in die Jubellauf-Richtung ermitteln
                turn_action_id = None
                turn_view = shooter_base_view

                sb_lower = str(shooter_base_view).lower()
                rot = (lambda v: rotate_cam_view(v, ctx.view_id_str))
                if not run_right:
                    # Ziel ist CAM_side_left (nach links laufen)
                    if "back" in sb_lower:
                        turn_action_id = "turn_to_run_l"
                        turn_view = shooter_base_view
                    elif "side_right" in sb_lower:
                        turn_action_id = "fast_turn_180"
                        turn_view = rot("CAM_side_right")
                    elif "side_left" in sb_lower:
                        turn_action_id = None
                        turn_view = celeb_run_view
                    elif "front" in sb_lower:
                        turn_action_id = "turn_to_run_r"
                        turn_view = rot("CAM_front")
                else:
                    # Ziel ist CAM_side_right (nach rechts laufen)
                    if "back" in sb_lower:
                        turn_action_id = "turn_to_run_r"
                        turn_view = shooter_base_view
                    elif "side_left" in sb_lower:
                        turn_action_id = "fast_turn_180"
                        turn_view = rot("CAM_side_left")
                    elif "side_right" in sb_lower:
                        turn_action_id = None
                        turn_view = celeb_run_view
                    elif "front" in sb_lower:
                        turn_action_id = "turn_to_run_l"
                        turn_view = rot("CAM_front")

            # 135°-Sprung vermeiden: turn_to_run_l/r aus CAM_back dreht um 90° auf CAM_side_left/right.
            # Falls celeb_run_view 3+ Oktanten (135°+) von turn_view entfernt wäre, glatt auf CAM_side_* ausrichten.
            if ctx.is_front and turn_action_id in ("turn_to_run_l", "turn_to_run_r"):
                if get_octant_distance(turn_view, celeb_run_view) >= 3:
                    celeb_run_view = rotate_cam_view(
                        "CAM_side_right" if run_right else "CAM_side_left",
                        ctx.view_id_str,
                    )

            dur_turn = 0.0
            dx_turn = 0.0
            eff_dy_turn = 0.0
            if turn_action_id and pad_dur > 0.4:
                raw_turn_dur = get_action_duration(turn_action_id, 0.7 if "180" in turn_action_id else 0.85)
                dur_turn = round(min(0.85, raw_turn_dur), 3)
                dx_turn = round(celeb_dir * dx_turn_mag, 1) if ("turn_to_run" in turn_action_id and ctx.is_front) else 0.0
                eff_dy_turn = round(dy_turn, 1) if ("turn_to_run" in turn_action_id and ctx.is_front) else 0.0
                # Drehung auf der Stelle: maximal 12 px Pivot-Schritt, davon 80 % erst im letzten Drittel
                turn_step_len = math.hypot(dx_turn, eff_dy_turn)
                max_turn_step_px = 12.0
                if turn_step_len > max_turn_step_px:
                    t_sc = max_turn_step_px / turn_step_len
                    dx_turn = round(dx_turn * t_sc, 1)
                    eff_dy_turn = round(eff_dy_turn * t_sc, 1)
                actions.append({
                    "action_id": turn_action_id,
                    "duration_sec": dur_turn,
                    "view": turn_view,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": round(dur_turn * 0.67, 3), "x": round(dx_turn * 0.20, 1), "y": round(eff_dy_turn * 0.20, 1)},
                        {"t": dur_turn, "x": dx_turn, "y": eff_dy_turn}
                    ]
                })

            # Natürliches Jubellauf-Tempo (<= 6.5 m/s) + Hindernis-Abstoßung um stehende Spieler:
            run_origin_x = float(cur_p[0]) + dx_turn
            run_origin_y = float(cur_p[1]) + eff_dy_turn
            eff_run_dx = float(run_dx)
            eff_run_dy = float(run_dy)

            celeb_obstacles: List[Tuple[float, float]] = []
            for other_aid, other_pos in state.entity_positions.items():
                if other_aid != actor_id and other_pos is not None:
                    celeb_obstacles.append((float(other_pos[0]), float(other_pos[1])))
            if gk_final_pos is not None:
                celeb_obstacles.append((float(gk_final_pos[0]), float(gk_final_pos[1])))
            shared_amb = getattr(playbook, "shared_ambient_world_plan", None) or []
            if shared_amb and hasattr(ctx.pitch, "logical_to_screen"):
                for amb_entry in shared_amb:
                    try:
                        alx = float(amb_entry.get("end_lx", amb_entry.get("lx", 0.0)))
                        aly = float(amb_entry.get("end_ly", amb_entry.get("ly", 0.0)))
                        asx, asy = ctx.pitch.logical_to_screen(alx, aly)
                        celeb_obstacles.append((float(asx), float(asy)))
                    except Exception:
                        pass
            if celeb_obstacles:
                eff_run_dx, eff_run_dy = deflect_celebration_run_around_obstacles(
                    run_origin=(run_origin_x, run_origin_y),
                    run_vec=(eff_run_dx, eff_run_dy),
                    obstacles=celeb_obstacles,
                    pitch=ctx.pitch,
                    min_clear_m=1.35,
                )

            try:
                lx0_c, ly0_c = ctx.pitch.screen_to_logical(run_origin_x, run_origin_y)
                lx1_c, ly1_c = ctx.pitch.screen_to_logical(run_origin_x + eff_run_dx, run_origin_y + eff_run_dy)
                celeb_dist_m = math.hypot(lx1_c - lx0_c, ly1_c - ly0_c)
            except Exception:
                p_sc_c = max(0.5, get_player_scale(run_origin_y, ctx.bg_ctx))
                celeb_dist_m = math.hypot(eff_run_dx, eff_run_dy) / (52.0 * p_sc_c)

            max_celeb_speed_mps = 6.5
            run_dur = round(max(1.80, min(2.60, celeb_dist_m / 5.2 if celeb_dist_m > 0.5 else 2.0)), 3)
            if celeb_dist_m > 0.01 and (celeb_dist_m / run_dur) > max_celeb_speed_mps:
                speed_scale = (max_celeb_speed_mps * run_dur) / celeb_dist_m
                eff_run_dx = round(eff_run_dx * speed_scale, 1)
                eff_run_dy = round(eff_run_dy * speed_scale, 1)
            else:
                eff_run_dx = round(eff_run_dx, 1)
                eff_run_dy = round(eff_run_dy, 1)

            celeb_run_vec = (eff_run_dx, eff_run_dy)
            if ctx.is_front and eff_run_dy > 15.0:
                _cand_celeb_view = "CAM_front_right" if eff_run_dx >= 0.0 else "CAM_front_left"
                # Nach turn_to_run_l/r (90°-Drehung) nicht auf >=135° von turn_view springen (vermeidet 90°-Snap am Exit!)
                if not (
                    turn_action_id in ("turn_to_run_l", "turn_to_run_r")
                    and get_octant_distance(turn_view, _cand_celeb_view) >= 3
                ):
                    celeb_run_view = _cand_celeb_view
            from pipeline.core.action_library import select_locomotion_action
            _celeb_spd = celeb_dist_m / max(0.20, run_dur)
            _celeb_run_act = select_locomotion_action(
                _celeb_spd,
                project_root=project_root,
                club=celeb_club if "celeb_club" in locals() else None,
                kit=celeb_kit if "celeb_kit" in locals() else None,
                player_id=shooter,
                low_speed_action="jog",
            )
            actions.append({
                "action_id": _celeb_run_act,
                "duration_sec": run_dur,
                "view": celeb_run_view,
                "loop_allowed": True,
                "routes": build_ease_in_routes(eff_run_dx, eff_run_dy, run_dur, power=1.55),
            })

            min_raise_reserve = 1.65
            rem_pad = max(min_raise_reserve, round(total_duration - (cur_end + dur_turn + run_dur), 3))
            if ctx.is_front:
                raise_view = "CAM_front_right" if eff_run_dx > 10.0 else ("CAM_front_left" if eff_run_dx < -10.0 else "CAM_front")
            else:
                raise_view = celeb_run_view
            actions.append({
                "action_id": "raise_arms",
                "duration_sec": rem_pad,
                "view": raise_view,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": rem_pad, "x": 0.0, "y": 0.0}
                ]
            })

            shooter_post_end = round(cur_end + dur_turn + run_dur + rem_pad, 2)
            if shooter_post_end > total_duration + 0.01:
                total_duration = shooter_post_end
                tl["duration_sec"] = total_duration
                tl["render"]["duration_sec"] = total_duration
                # Bereits angelegte Schiedsrichter-Entities auf die echte Enddauer verlängern
                for ref_ent in tl.get("entities", []):
                    if ref_ent.get("entity_type") == "referee" and ref_ent.get("actions"):
                        ref_end = sum(float(a.get("duration_sec", 0.0)) for a in ref_ent["actions"])
                        ref_extra = round(total_duration - ref_end, 3)
                        if ref_extra > 0.01:
                            last_ra = ref_ent["actions"][-1]
                            new_rd = round(float(last_ra.get("duration_sec", 0.0)) + ref_extra, 3)
                            last_ra["duration_sec"] = new_rd
                            if last_ra.get("routes"):
                                last_ra["routes"][-1]["t"] = new_rd
        elif actions and actions[-1].get("action_id") == "get_tackled":
            # Tackle-Opfer bleiben im Highlight-Tool immer am Boden liegen (Ground-Freeze auf Frame 49).
            actions.append({
                "action_id": "get_tackled",
                "duration_sec": pad_dur,
                "view": last_view,
                "freeze": True,
                "freeze_frame": 49,
                "start_frame": 49,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": pad_dur, "x": 0.0, "y": 0.0}
                    ]
                })
        else:
            view_to_idle = last_view
            if finish_result and finish_result.get("is_scissor") and actor_id == shooter:
                view_to_idle = finish_result.get("pre_scissor_view") or rotate_cam_view("CAM_back", ctx.view_id_str)
            actions.append({
                "action_id": "idle",
                "duration_sec": pad_dur,
                "view": view_to_idle,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": pad_dur, "x": 0.0, "y": 0.0}
                ]
            })
    return total_duration, celeb_run_vec


def _assemble_actor_timelines(
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    tracks_data: Any,
    state: PlayState,
    ctx: StepContext,
    finish_result: Optional[Dict[str, Any]],
    total_duration: float,
    is_goal: bool,
    shooter: Optional[str],
) -> Tuple[float, Tuple[float, float]]:
    """Assembles actor entity timelines with padding/celebration and returns (total_duration, celeb_run_vec)."""
    pitch = ctx.pitch
    project_root = ctx.project_root
    view_id_str = ctx.view_id_str
    bg_ctx = ctx.bg_ctx
    is_away_goal = ctx.is_away_goal
    # Finale Ruheposition des Torwarts ermitteln (für Celebration-Clearance bei Nahdistanz-Toren)
    gk_final_pos: Optional[Tuple[float, float]] = None
    gk_ent_for_celeb = finish_result.get("gk_entity") if finish_result else None
    if gk_ent_for_celeb:
        g_sp = gk_ent_for_celeb.get("spawn_offset", {})
        gx_f = float(g_sp.get("x", 1279.25))
        gy_f = float(g_sp.get("y", 706.0))
        for ga in gk_ent_for_celeb.get("actions", []):
            gr = ga.get("routes") or []
            if gr:
                gx_f += float(gr[-1].get("x", 0.0))
                gy_f += float(gr[-1].get("y", 0.0))
        gk_final_pos = (gx_f, gy_f)


    # Spieler-Entities erzeugen und verbleibende Restzeit auffüllen (Jubel bei Tor / Idle).
    # Torschütze zuerst verarbeiten, damit total_duration aus dem realen Ende der Post-Goal-Aktionen
    # (turn + natürlicher Jubellauf <= 6.5 m/s + raise_arms) statt aus einem starren 5s-Korsett folgt.
    celeb_run_vec: Tuple[float, float] = (0.0, 0.0)
    actor_team_roles = _resolve_actor_team_roles(playbook, steps, tracks_data, state, project_root)
    ordered_actor_items = list(state.entity_actions.items())
    if is_goal and shooter and shooter in state.entity_actions:
        ordered_actor_items.sort(key=lambda kv: 0 if kv[0] == shooter else 1)

    for actor_id, actions in ordered_actor_items:
        spawn_pos = state.entity_spawns.get(actor_id, (1280.0, 720.0))
        cur_end = state.entity_end_times.get(actor_id, total_duration)
        last_view = actions[-1]["view"] if actions else state.entity_views.get(actor_id, "CAM_back" if ctx.is_front else "CAM_front")

        total_duration, celeb_run_vec = _pad_actor_tail_actions(
            actor_id, actions, spawn_pos, cur_end, last_view, total_duration, celeb_run_vec,
            tl=tl, playbook=playbook, state=state, ctx=ctx, finish_result=finish_result,
            is_goal=is_goal, shooter=shooter, gk_final_pos=gk_final_pos, actor_team_roles=actor_team_roles,
        )

        eff_club, eff_kit, p_cfg = resolve_primitive_actor_club_and_kit(
            actor_id=actor_id,
            team_roles=actor_team_roles,
            playbook=playbook,
            project_root=project_root,
            default_kit_resolver=_resolve_actor_kit,
        )
        scale_mul = get_player_scale(spawn_pos[1], bg_ctx, player_cfg=p_cfg)

        initial_view = actions[0]["view"] if actions else "CAM_back"
        y_ref = float(spawn_pos[1])
        if ctx.is_front:
            player_z_index = round(2000.0 + y_ref * 0.5, 2)
        else:
            gt = getattr(ctx.pitch, "goal_targets", {})
            far_post_y = min([float(v["y"]) for k, v in gt.items() if "post_goalline" in k] or [825.0])
            player_z_index = round((1500.0 if y_ref < far_post_y else 3200.0) + y_ref * 0.1, 2)
        eff_role = _resolve_actor_entity_role(actor_id, shooter, steps, playbook, actor_team_roles)

        tl["entities"].append({
            "entity_id": f"player_{actor_id}",
            "entity_type": "player",
            "player_id": actor_id,
            "role": eff_role,
            "club_id": eff_club,
            "kit_id": eff_kit,
            "view": initial_view,
            "spawn_anchor": None,
            "spawn_offset": {"x": spawn_pos[0], "y": spawn_pos[1]},
            "scale_mul": scale_mul,
            "z_index": player_z_index,
            "use_projection_scale": True,
            "actions": actions
        })

    return total_duration, celeb_run_vec


def _attach_finish_ball_props(
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    state: PlayState,
    ctx: StepContext,
    finish_result: Optional[Dict[str, Any]],
    total_duration: float,
    is_goal: bool,
    step_start_times: List[float],
    preflight_warnings: List[Any],
) -> None:
    """Attaches GK timeline, stitches ball props, and populates goal_event & metadata."""
    # Torwart hinzufügen (Paket J2: garantierte Monotonie, kein Rück-Teleport & exakt 1 player_gk!)
    gk_ent_final = finish_result.get("gk_entity") if (finish_result and finish_result.get("gk_entity")) else getattr(state, "first_gk_entity", None)
    if gk_ent_final:
        gk_parry_meta = getattr(state, "gk_parry_meta", None)
        if gk_parry_meta is not None:
            from pipeline.resolvers.gk_resolver import sanitize_gk_entity_timeline
            gk_ent_final = sanitize_gk_entity_timeline(
                gk_ent_final,
                total_duration=total_duration,
                recovery_mode=str(gk_parry_meta.get("recovery_mode", "stay_down")),
                t_parry=gk_parry_meta.get("t_parry"),
                t_next_shot=finish_result.get("t_kick") if finish_result else None,
            )
            if "metadata" not in tl:
                tl["metadata"] = {}

            tl["metadata"]["t_parry"] = gk_parry_meta.get("t_parry")
        if not any(e.get("entity_id") == "player_gk" for e in tl["entities"]):
            tl["entities"].append(gk_ent_final)

    # Ball-Prop hinzufügen (kombiniert die Dribble/Pass-Keys der Kette mit dem Torschuss)
    if finish_result and "ball_props" in finish_result and finish_result["ball_props"]:
        ball_props = finish_result["ball_props"]
        t_kick = finish_result.get("t_kick", 0.0)
        if not finish_result.get("is_deflected"):
            # Vor-Schuss-Segmente filtern
            pre_shot_modes = [m for m in state.mode_timeline if m.get("t_end", 0.0) <= t_kick + 1e-4]

            for prop in ball_props:
                if prop.get("prop_entity_id") == "ball":
                    existing_modes = prop.get("mode_timeline", [])
                    flight_modes = [m for m in existing_modes if m.get("t_start", 0.0) >= t_kick - 1e-4]
                    prop["mode_timeline"] = pre_shot_modes + flight_modes

        tl["props"].extend(ball_props)
        if is_goal:
            step = steps[-1] if steps else None
            scoring_team = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "home")
            scoring_pid = finish_result.get("shooter") or getattr(playbook, "cast", {}).get("striker", "shooter")
            scorer_entity_id = f"player_{scoring_pid}"
            kick_bx = float(finish_result.get("shot_ground_x", finish_result.get("ball_sx", 1280.0)))
            kick_by = float(finish_result.get("shot_ground_y", finish_result.get("ball_sy", 770.0)))
            target_gx = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            try:
                shot_lx, shot_ly = ctx.pitch.screen_to_logical(kick_bx, kick_by)
                dist_m = round(math.hypot(target_gx - shot_lx, 0.0 - shot_ly), 1)
            except Exception:
                dist_m = 16.0

            is_deflected_shot = bool(finish_result.get("is_deflected") or getattr(playbook, "is_deflected", False) or getattr(playbook, "shot_modifier", "") == "deflected" or finish_result.get("shot_modifier") == "deflected")
            is_rebound_seq = bool(finish_result.get("is_rebound", False) or getattr(state, "is_rebound_sequence", False))

            f_action = str(finish_result.get("action_id") or getattr(step, "action_override", "") or getattr(step, "finish_type", "")).lower()
            if is_deflected_shot:
                finish_lbl = "ABGEFÄLSCHT"
            elif (
                "free_kick" in f_action
                or str(getattr(step, "step_type", "")).lower() == "free_kick"
                or str(getattr(playbook, "finish_type", "")).lower() == "free_kick"
            ):
                finish_lbl = "FREISTOSS"
            elif "header" in f_action:
                finish_lbl = "KOPFBALL"
            elif "scissor" in f_action:
                finish_lbl = "SEITFALLZIEHER"
            elif "chip" in f_action or "lob" in f_action or str(finish_result.get("shot_modifier", "")).lower() == "lob" or str(getattr(step, "finish_type", "")).lower() in ("lob", "lob_finish") or str(getattr(step, "finish_trajectory", "")).lower() == "lob":
                finish_lbl = "LUPFER"
            elif "volley" in f_action:
                finish_lbl = "DIREKTABNAHME"
            elif is_rebound_seq:
                finish_lbl = "ABSTAUBER"
            elif (
                ("tap" in f_action or "square" in str(getattr(playbook, "passer_setup", "")).lower() or getattr(step, "finish_type", "") in ("tap_in", "tapin"))
                and dist_m <= 7.5
            ):
                finish_lbl = "ABSTAUBER"
            elif dist_m >= 22.0:
                finish_lbl = "DISTANZSCHUSS"
            else:
                finish_lbl = "TOR"

            t_post_val = getattr(state, "t_post", None) or finish_result.get("t_post")
            t_deflect_val = finish_result.get("t_deflect")

            rebound_assist_id = ""
            rebound_assist_name = ""
            if is_rebound_seq and not bool(getattr(playbook, "is_own_goal", False)) and steps:
                # Walk backward from the scoring finish up to the preceding blocked/rebounded finish:
                # if a teammate played a pass/flank to the scorer after the GK parry, credit the assist.
                last_fin_idx = next(
                    (idx for idx in range(len(steps) - 1, -1, -1) if getattr(steps[idx], "step_type", "") in ("finish", "lob_finish")),
                    -1,
                )
                if last_fin_idx > 0:
                    for idx in range(last_fin_idx - 1, -1, -1):
                        st_prev = steps[idx]
                        st_t = str(getattr(st_prev, "step_type", "") or "").lower()
                        if st_t in ("finish", "lob_finish"):
                            break
                        if st_t in ("pass", "flank", "aerial_duel"):
                            cand_ast = str(getattr(st_prev, "actor", "") or "").strip()
                            cand_norm = cand_ast.replace("player_", "")
                            sc_norm = str(scoring_pid or "").replace("player_", "")
                            if cand_norm and cand_norm.lower() not in ("gk", sc_norm.lower()):
                                rebound_assist_id = cand_norm
                                try:
                                    from pipeline.core.live_ingest_helpers import resolve_player_display
                                    from pipeline.resolvers.ui_resolver import resolve_player_full_name
                                    _disp_ov = getattr(playbook, "player_display_overrides", None)
                                    _ov_entry = (
                                        (_disp_ov.get(cand_norm) or _disp_ov.get(cand_norm.lower()))
                                        if isinstance(_disp_ov, dict)
                                        else None
                                    )
                                    if isinstance(_ov_entry, dict) and str(_ov_entry.get("name") or "").strip():
                                        rebound_assist_name = str(_ov_entry["name"]).strip()
                                    else:
                                        rebound_assist_name, _ = resolve_player_display(
                                            player_id=cand_norm,
                                            club_id=scoring_team,
                                            base_dir=ctx.project_root,
                                            display_overrides=_disp_ov,
                                            fallback_name_fn=resolve_player_full_name,
                                        )
                                except Exception:
                                    rebound_assist_name = cand_norm.replace("_", " ").title()
                                break

            tl["goal_event"] = {
                "is_goal": True,
                "t_shot": round(float(t_kick), 3),
                "t_goal": finish_result.get("t_goal", 0.0),
                "t_finish_end": finish_result.get("t_finish_end"),
                "target": finish_result.get("target", "goal_left_corner"),
                "is_rebound": is_rebound_seq,
                "is_deflected": is_deflected_shot,
                "t_post": t_post_val,
                "t_deflect": t_deflect_val,
                "shot_modifier": "deflected" if is_deflected_shot else (finish_result.get("shot_modifier") or getattr(playbook, "shot_modifier", "none")),
                "scoring_team": scoring_team,
                "scorer_id": scorer_entity_id,
                "scoring_player": scoring_pid,
                "distance_m": dist_m,
                "finish_label": finish_lbl,
            }
            if rebound_assist_id:
                tl["goal_event"]["assist_id"] = rebound_assist_id
                tl["goal_event"]["assist_name"] = rebound_assist_name
            if "metadata" not in tl:
                tl["metadata"] = {}

            if t_post_val is not None:
                tl["metadata"]["t_post"] = t_post_val
            if t_deflect_val is not None:
                tl["metadata"]["t_deflect"] = t_deflect_val
                tl["metadata"]["t_wall"] = t_deflect_val
            if "render" in tl:
                tl["render"]["goal_event"] = tl["goal_event"]
                tl["render"]["outcome"] = "goal"
        elif finish_result:
            step = steps[-1] if steps else None
            _ng_out = str(
                getattr(step, "outcome", None)
                or getattr(playbook, "outcome", None)
                or getattr(step, "gk_behavior", None)
                or getattr(playbook, "gk_behavior", None)
                or "gk_catch"
            ).strip().lower()
            tl["goal_event"] = {
                "is_goal": False,
                "t_shot": round(float(t_kick), 3),
                "t_goal": round(float(finish_result.get("t_goal", t_kick + 0.5)), 3),
                "target": finish_result.get("target", "goal_left_corner"),
                "outcome": _ng_out,
                "scoring_player": finish_result.get("shooter"),
            }
            if "render" in tl:
                tl["render"]["goal_event"] = tl["goal_event"]
                tl["render"]["outcome"] = _ng_out
    elif state.mode_timeline:
        if any(s.step_type in ("finish", "lob_finish") for s in steps):
            print("[OPEN_PLAY_WARN] finish step present in playbook.steps but finish_result was None!", flush=True)
        # Reines Spielzug-Video ohne Abschluss (Passfolge / Dribbling)
        ball_prop = {
            "prop_entity_id": "ball",
            "prop_id": "ball_standard",
            "prop_mode_id": "ball_still",
            "src": "assets/props/ball/ball_standard.png",
            "z_index": Z_BALL if ctx.is_front else 3150.0,
            "use_projection_scale": True,
            "scale_factor": 1.0,
            "mode_timeline": state.mode_timeline
        }
        tl["props"].append(ball_prop)

    tl.setdefault("metadata", {})["step_start_times"] = list(step_start_times)
    tl["metadata"]["camera_steps"] = [
        {
            "t": start,
            "step_type": step.step_type,
            "actor": resolve_actor_id(step.actor, playbook),
            "focus": step.camera_focus or "auto",
            "zoom": step.camera_zoom,
        }
        for start, step in zip(step_start_times, steps)
    ]
    if preflight_warnings:
        tl.setdefault("metadata", {})["preflight_warnings"] = list(preflight_warnings)



def _apply_pro_defense_directives(
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    state: PlayState,
    ctx: StepContext,
    total_duration: float,
    is_goal: bool,
    finish_result: Optional[Dict[str, Any]],
    shooter: Any = None,
    step_start_times: Optional[List[float]] = None,
) -> None:
    """Applies pro defense keypoint directives (defense_mode == 'pro')."""
    pitch = ctx.pitch
    project_root = ctx.project_root
    view_id_str = ctx.view_id_str
    is_away_goal = ctx.is_away_goal
    if step_start_times is None:
        step_start_times = (tl.get("metadata") or {}).get("step_start_times") or []
    # ── Pro-Abwehr-Regie (`defense_mode == "pro"` mit Keypoint-Triggern) ──────
    _def_mode = str(getattr(playbook, "defense_mode", "auto") or "auto").strip().lower()
    _def_dirs = getattr(playbook, "defense_directives", None) or []
    if _def_mode == "pro" and isinstance(_def_dirs, list) and len(_def_dirs) > 0:
        from pipeline.core.matchday_ssot import get_cached_club_players

        _def_club = str(getattr(playbook, "defending_team", "") or getattr(playbook, "away_team", "") or "").strip().lower()
        _home_c = str(getattr(playbook, "home_team", "") or "").strip().lower()
        _def_kit = (
            str(getattr(playbook, "home_kit", "home") or "home")
            if (_def_club and _home_c and _def_club == _home_c)
            else str(getattr(playbook, "away_kit", "home") or "home")
        )
        _proj_root = Path(__file__).resolve().parents[3]
        _cached_def_pool = get_cached_club_players(_def_club, project_root=_proj_root).get("field") or []
        _used_def_pids = {str(e.get("player_id") or "").lower() for e in tl.get("entities", [])}

        _gx_d = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
        _dir_d = 1.0 if _gx_d > 0 else -1.0
        _t_goal_d = float((tl.get("goal_event") or {}).get("t_goal") or (total_duration * 0.5))

        # Tiefste Angreifer-Distanz für `offside_line`-Preset ermitteln
        _att_dists_d: List[float] = []
        for _aid_d, _apos_d in state.entity_spawns.items():
            if _aid_d == "gk":
                continue
            try:
                _alx_d, _ = ctx.pitch.screen_to_logical(float(_apos_d[0]), float(_apos_d[1]))
                _gd_d = abs(_gx_d - float(_alx_d))
                if _gd_d >= 3.5:
                    _att_dists_d.append(_gd_d)
            except Exception:
                pass
        _deepest_att_d = min(_att_dists_d) if _att_dists_d else 12.0
        _offside_d = max(4.5, round(_deepest_att_d - 1.2, 2))

        for _d_idx, _d_cfg in enumerate(_def_dirs):
            if not isinstance(_d_cfg, dict):
                continue
            # Cached Verteidiger-ID wählen
            _req_pid = str(_d_cfg.get("player_id") or "").strip().lower()
            if _req_pid and _req_pid in _cached_def_pool and _req_pid not in _used_def_pids:
                _def_pid = _req_pid
            else:
                _avail = [p for p in _cached_def_pool if p not in _used_def_pids] or _cached_def_pool
                _def_pid = _avail[_d_idx % len(_avail)] if _avail else f"pro_def_{_d_idx + 1}"
            _used_def_pids.add(_def_pid)

            _preset = str(_d_cfg.get("preset") or "offside_line").strip().lower()
            _beh = str(_d_cfg.get("behavior") or "passive").strip().lower()
            _tgt_att_key = str(_d_cfg.get("target_attacker") or shooter or "striker").strip().lower()
            _trig_idx = int(_d_cfg.get("trigger_step") or 0)
            if step_start_times:
                _t_trig = float(step_start_times[max(0, min(_trig_idx, len(step_start_times) - 1))])
            else:
                _t_trig = 0.8

            # Ziel-Angreifer-Position in Weltmetern ermitteln
            _tgt_pos_scr = state.entity_positions.get(_tgt_att_key) or state.entity_spawns.get(_tgt_att_key)
            if _tgt_pos_scr is None and shooter:
                _tgt_pos_scr = state.entity_positions.get(shooter) or state.entity_spawns.get(shooter)
            try:
                if _tgt_pos_scr is not None:
                    _tgt_lx, _tgt_ly = ctx.pitch.screen_to_logical(float(_tgt_pos_scr[0]), float(_tgt_pos_scr[1]))
                else:
                    _tgt_lx, _tgt_ly = (_gx_d - _deepest_att_d * _dir_d, 0.0)
            except Exception:
                _tgt_lx, _tgt_ly = (_gx_d - _deepest_att_d * _dir_d, 0.0)

            # Startposition auflösen (explizite start_pos > Preset)
            _sp_raw = _d_cfg.get("start_pos")
            if isinstance(_sp_raw, dict) and "goal_dist_m" in _sp_raw:
                _gd_s = max(4.2, min(48.0, float(_sp_raw.get("goal_dist_m", _offside_d))))
                _lat_s = max(-28.0, min(28.0, float(_sp_raw.get("lateral_m", 0.0))))
                _dlx = round(_gx_d - _gd_s * _dir_d, 2)
                _dly = round(_lat_s * (1.0 if _gx_d < 0 else -1.0), 2)
            elif isinstance(_sp_raw, (list, tuple)) and len(_sp_raw) >= 2:
                _dlx, _dly = float(_sp_raw[0]), float(_sp_raw[1])
            elif _preset == "man_mark":
                _dlx = round(_tgt_lx + 1.45 * _dir_d, 2)
                _dly = round(_tgt_ly + (1.45 if (_d_idx % 2 == 0) else -1.45), 2)
            elif _preset == "dm_zone":
                _dm_d = max(18.0, _deepest_att_d + 5.0)
                _dlx = round(_gx_d - _dm_d * _dir_d, 2)
                _dly = round((-2.5 + 2.5 * _d_idx), 2)
            else:
                # offside_line
                _dlx = round(_gx_d - _offside_d * _dir_d, 2)
                _dly = round((-4.0 + 3.2 * _d_idx), 2)

            _dsx, _dsy = ctx.pitch.logical_to_screen(_dlx, _dly)
            _d_scale = get_player_scale(_dsy, ctx.bg_ctx)
            _d_view_idle = "CAM_front" if ctx.is_front else ("CAM_side_left" if _gx_d > 0 else "CAM_side_right")

            # Zielpunkt & Aktion nach Verhalten + Keypoint-Trigger bauen
            _d_acts: List[Dict[str, Any]] = []
            _cur_t_d = 0.0

            if _beh in ("mark_tight", "eng_am_gegner", "tackle", "graetsche", "block", "schussblock"):
                # Zielpunkt 1.55 m vom Ziel-Angreifer (Anti-Overlap >= 1.4 m!)
                _vx_m = float(_tgt_lx) - _dlx
                _vy_m = float(_tgt_ly) - _dly
                _vlen_m = math.hypot(_vx_m, _vy_m)
                _stop_gap = 1.55
                if _vlen_m > _stop_gap + 0.15:
                    _end_lx = round(_dlx + (_vx_m / _vlen_m) * (_vlen_m - _stop_gap), 2)
                    _end_ly = round(_dly + (_vy_m / _vlen_m) * (_vlen_m - _stop_gap), 2)
                else:
                    _end_lx, _end_ly = _dlx, _dly
                _esx, _esy = ctx.pitch.logical_to_screen(_end_lx, _end_ly)
                _dx_scr = round(float(_esx) - float(_dsx), 2)
                _dy_scr = round(float(_esy) - float(_dsy), 2)
                _run_view = resolve_actor_view_from_vectors((float(_dsx), float(_dsy)), (float(_esx), float(_esy)), camera_view=view_id_str, fallback_view=_d_view_idle) or _d_view_idle

                _act_trigger_t = round(max(0.15, _t_trig), 3)
                _run_dur_d = round(min(1.2, max(0.35, _act_trigger_t)), 3)
                _pre_idle = round(max(0.0, _act_trigger_t - _run_dur_d), 3)
                if _pre_idle >= 0.08:
                    _d_acts.append({
                        "action_id": "idle",
                        "duration_sec": _pre_idle,
                        "view": _d_view_idle,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _pre_idle, "x": 0.0, "y": 0.0}],
                    })
                    _cur_t_d += _pre_idle

                if math.hypot(_dx_scr, _dy_scr) > 6.0:
                    _d_acts.append({
                        "action_id": "fast_run",
                        "duration_sec": _run_dur_d,
                        "view": _run_view,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _run_dur_d, "x": _dx_scr, "y": _dy_scr}],
                    })
                    _cur_t_d += _run_dur_d

                if _beh in ("tackle", "graetsche"):
                    # Weg B: Aktive Tackles laufen exklusiv über `tackle`-Steps; legacy directive fällt auf Jockeying zurück.
                    _jock_dur = get_action_duration("jockey_defend", 0.9)
                    _d_acts.append({
                        "action_id": "jockey_defend",
                        "duration_sec": _jock_dur,
                        "view": _run_view,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _jock_dur, "x": 0.0, "y": 0.0}],
                    })
                    _cur_t_d += _jock_dur
                elif _beh in ("block", "schussblock"):
                    _blk_dur = get_action_duration("jump_block", 1.0)
                    _d_acts.append({
                        "action_id": "jump_block",
                        "duration_sec": _blk_dur,
                        "view": _d_view_idle,
                        "loop_allowed": False,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _blk_dur, "x": 0.0, "y": 0.0}],
                    })
                    _cur_t_d += _blk_dur
                else:
                    # mark_tight -> jockey_defend
                    _jock_dur = round(max(0.6, min(1.8, _t_goal_d - _cur_t_d)), 3)
                    _d_acts.append({
                        "action_id": "jockey_defend",
                        "duration_sec": _jock_dur,
                        "view": _d_view_idle,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _jock_dur, "x": 0.0, "y": 0.0}],
                    })
                    _cur_t_d += _jock_dur
            else:
                # passive / Raumdeckung
                _hold_d = round(max(0.4, min(total_duration * 0.5, _t_trig + 0.5)), 3)
                _d_acts.append({
                    "action_id": "idle",
                    "duration_sec": _hold_d,
                    "view": _d_view_idle,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _hold_d, "x": 0.0, "y": 0.0}],
                })
                _cur_t_d += _hold_d

            _rem_d = round(total_duration - _cur_t_d, 3)
            if _rem_d > 0.05:
                _end_act = "disappointed" if is_goal else "idle"
                _d_acts.append({
                    "action_id": _end_act,
                    "duration_sec": _rem_d,
                    "view": _d_view_idle,
                    "loop_allowed": (_end_act == "idle"),
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _rem_d, "x": 0.0, "y": 0.0}],
                })

            tl["entities"].append({
                "entity_id": f"player_pro_def_{_d_idx + 1}",
                "entity_type": "player",
                "role": "pro_defender",
                "player_id": _def_pid,
                "club_id": _def_club,
                "kit_id": _def_kit,
                "view": _d_view_idle,
                "spawn_offset": {"x": round(float(_dsx), 2), "y": round(float(_dsy), 2)},
                "scale_mul": round(float(_d_scale), 4),
                "z_index": round(2000.0 + float(_dsy) * 0.5, 2),
                "use_projection_scale": True,
                "defense_directive": {
                    "preset": _preset,
                    "behavior": _beh,
                    "trigger_step": _trig_idx,
                    "trigger_t": round(float(_t_trig), 3),
                    "target_attacker": _tgt_att_key,
                },
                "actions": _d_acts,
            })
        tl.setdefault("metadata", {})["defense_mode"] = "pro"



def _truncate_entity_actions_to_idle(
    ent: Dict[str, Any],
    t_cut: float,
    new_dur: float,
    idle_action_id: str = "idle",
) -> None:
    """Truncates an entity's actions cleanly at `t_cut` and fills with `idle_action_id` until `new_dur`."""
    orig = list(ent.get("actions") or [])
    t_acc = float(ent.get("t_offset", 0.0) or 0.0)
    cut_t = max(t_acc, float(t_cut))
    out: List[Dict[str, Any]] = []
    last_view = ent.get("view", "CAM_front")

    for act in orig:
        dur = max(0.0, float(act.get("duration_sec", 0.0) or 0.0))
        last_view = act.get("view", last_view)
        if t_acc + dur <= cut_t + 1e-4:
            out.append(act)
            t_acc += dur
            continue
        rem = round(max(0.0, cut_t - t_acc), 3)
        if rem > 0.01:
            clamped = dict(act)
            clamped["duration_sec"] = rem
            rts = list(act.get("routes") or [])
            if rts:
                crts: List[Dict[str, float]] = []
                ex, ey = float(rts[0].get("x", 0.0)), float(rts[0].get("y", 0.0))
                for r0, r1 in zip(rts, rts[1:]):
                    rt0, rt1 = float(r0.get("t", 0.0)), float(r1.get("t", 0.0))
                    if rt0 <= rem:
                        crts.append({"t": round(rt0, 3), "x": float(r0.get("x", 0.0)), "y": float(r0.get("y", 0.0))})
                    if rt0 <= rem <= rt1:
                        u = (rem - rt0) / max(1e-6, rt1 - rt0)
                        ex = round(float(r0.get("x", 0.0)) + u * (float(r1.get("x", 0.0)) - float(r0.get("x", 0.0))), 2)
                        ey = round(float(r0.get("y", 0.0)) + u * (float(r1.get("y", 0.0)) - float(r0.get("y", 0.0))), 2)
                        break
                else:
                    if rem >= float(rts[-1].get("t", 0.0)):
                        crts = [{"t": float(r.get("t", 0.0)), "x": float(r.get("x", 0.0)), "y": float(r.get("y", 0.0))} for r in rts]
                        ex, ey = float(rts[-1].get("x", 0.0)), float(rts[-1].get("y", 0.0))
                if not crts:
                    crts.append({"t": 0.0, "x": float(rts[0].get("x", 0.0)), "y": float(rts[0].get("y", 0.0))})
                if crts[-1]["t"] < rem - 1e-4:
                    crts.append({"t": rem, "x": ex, "y": ey})
                else:
                    crts[-1] = {"t": rem, "x": ex, "y": ey}
                clamped["routes"] = crts
            out.append(clamped)
            t_acc = round(t_acc + rem, 3)
        break

    pad = round(max(0.0, float(new_dur) - t_acc), 3)
    if pad > 0.02:
        out.append({
            "action_id": idle_action_id,
            "duration_sec": pad,
            "view": last_view,
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": pad, "x": 0.0, "y": 0.0}],
        })
    ent["actions"] = out


def _apply_mid_buildup_foul_abort(
    tl: Dict[str, Any],
    t_foul: float,
    victim_eid: Optional[str],
    tackler_eid: Optional[str],
) -> float:
    """Aborts play cleanly at `t_foul` on a mid-buildup `slide_tackle_foul`.

    Truncates all other entities and the ball timeline at `t_foul`, lets the ball roll
    loosely a short distance and stop, clears any goal state/celebration UI, and shortens
    clip duration to `t_foul + 2.20s`.
    """
    new_dur = round(min(float(tl.get("duration_sec") or (t_foul + 2.20)), float(t_foul) + 2.20), 3)
    tl["duration_sec"] = new_dur
    tl.setdefault("render", {})
    tl["render"]["duration_sec"] = new_dur
    tl["render"]["is_goal"] = False
    tl["render"]["outcome"] = "foul"
    tl["render"]["celebration_closeup"] = False
    tl["render"]["use_animated_lower_third"] = False

    # 1. Truncate all non-duel entities cleanly at t_foul -> idle until new_dur
    skip_eids = {str(x) for x in (victim_eid, tackler_eid) if x}
    for ent in tl.get("entities", []):
        eid = str(ent.get("entity_id") or "")
        if eid in skip_eids:
            continue
        is_gk = "gk" in eid.lower()
        _truncate_entity_actions_to_idle(ent, t_foul, new_dur, idle_action_id="gk_idle" if is_gk else "idle")

    # 2. Truncate ball mode_timeline at t_foul + append loose roll-out + ball_still (local t >= 0.0!)
    for prop in tl.get("props", []):
        if prop.get("prop_entity_id") != "ball":
            continue
        mt = list(prop.get("mode_timeline") or [])
        new_mt: List[Dict[str, Any]] = []
        bx, by, bgy, bsc = 1280.0, 720.0, 720.0, 0.35
        vx, vy = 45.0, 6.0

        def _interp_list(pts: List[Dict[str, Any]], t_rel: float, keys: Tuple[str, ...]) -> Dict[str, Any]:
            if not pts:
                return {"t": round(t_rel, 3)}
            if t_rel <= float(pts[0].get("t", 0.0)):
                out_p = dict(pts[0])
                out_p["t"] = round(max(0.0, t_rel), 3)
                return out_p
            for p0, p1 in zip(pts, pts[1:]):
                t0, t1 = float(p0.get("t", 0.0)), float(p1.get("t", 0.0))
                if t0 <= t_rel <= t1:
                    u = (t_rel - t0) / max(1e-6, t1 - t0)
                    res_p = dict(p0)
                    res_p["t"] = round(max(0.0, t_rel), 3)
                    for k in keys:
                        if k in p0 and k in p1:
                            res_p[k] = round(float(p0[k]) + u * (float(p1[k]) - float(p0[k])), 4)
                    return res_p
            out_p = dict(pts[-1])
            out_p["t"] = round(max(0.0, t_rel), 3)
            return out_p

        for seg in mt:
            s0 = float(seg.get("t_start", 0.0))
            s1 = float(seg.get("t_end", s0))
            if s0 >= t_foul - 1e-4:
                continue
            anim = seg.get("anim") or {}
            p_pts = list(anim.get("pos") or [])
            s_pts = list(anim.get("scale") or [])
            r_pts = list(anim.get("rot") or [])
            if s1 <= t_foul + 1e-4:
                new_mt.append(seg)
                if p_pts:
                    bx = float(p_pts[-1]["x"])
                    by = float(p_pts[-1]["y"])
                    bgy = float(p_pts[-1].get("ground_y", by))
                    if len(p_pts) >= 2:
                        vx = float(p_pts[-1]["x"]) - float(p_pts[-2]["x"])
                        vy = float(p_pts[-1]["y"]) - float(p_pts[-2]["y"])
                if s_pts:
                    bsc = float(s_pts[-1].get("s", bsc))
                continue
            # Segment spans t_foul -> clamp cleanly to t_end = t_foul
            rel_cut = round(max(0.0, t_foul - s0), 3)
            c_seg = dict(seg)
            c_seg["t_end"] = round(t_foul, 3)
            c_pos = [dict(p) for p in p_pts if float(p.get("t", 0.0)) < rel_cut - 1e-4]
            end_p = _interp_list(p_pts, rel_cut, ("x", "y", "ground_y"))
            c_pos.append(end_p)
            c_sc = [dict(s) for s in s_pts if float(s.get("t", 0.0)) < rel_cut - 1e-4]
            end_s = _interp_list(s_pts, rel_cut, ("s",))
            c_sc.append(end_s)
            c_rot = [dict(r) for r in r_pts if float(r.get("t", 0.0)) < rel_cut - 1e-4]
            end_r = _interp_list(r_pts, rel_cut, ("r",))
            c_rot.append(end_r)
            c_seg["anim"] = {"pos": c_pos, "scale": c_sc, "rot": c_rot}
            new_mt.append(c_seg)
            bx = float(end_p.get("x", bx))
            by = float(end_p.get("y", by))
            bgy = float(end_p.get("ground_y", by))
            bsc = float(end_s.get("s", bsc))
            if len(c_pos) >= 2:
                vx = float(c_pos[-1]["x"]) - float(c_pos[-2]["x"])
                vy = float(c_pos[-1]["y"]) - float(c_pos[-2]["y"])
            break

        vn = math.hypot(vx, vy)
        if vn > 1e-3:
            ux, uy = vx / vn, vy / vn
        else:
            ux, uy = 1.0, 0.1
        roll_dur = round(min(0.65, max(0.20, new_dur - t_foul)), 3)
        t_roll_end = round(t_foul + roll_dur, 3)
        rx_end = round(max(60.0, min(2500.0, bx + ux * 58.0)), 2)
        ry_end = round(max(420.0, min(1290.0, by + uy * 26.0)), 2)
        rgy_end = round(max(420.0, min(1290.0, bgy + uy * 26.0)), 2)
        new_mt.append({
            "t_start": round(t_foul, 3),
            "t_end": t_roll_end,
            "prop_mode_id": "ball_flight",
            "anim": {
                "pos": [
                    {"t": 0.0, "x": round(bx, 2), "y": round(by, 2), "ground_y": round(bgy, 2)},
                    {"t": roll_dur, "x": rx_end, "y": ry_end, "ground_y": rgy_end},
                ],
                "scale": [{"t": 0.0, "s": bsc}, {"t": roll_dur, "s": bsc}],
                "rot": [{"t": 0.0, "r": 0.0}, {"t": roll_dur, "r": round(320.0 if ux >= 0 else -320.0, 1)}],
            },
        })
        still_dur = round(max(0.0, new_dur - t_roll_end), 3)
        if still_dur > 0.02:
            new_mt.append({
                "t_start": t_roll_end,
                "t_end": new_dur,
                "prop_mode_id": "ball_still",
                "anim": {
                    "pos": [
                        {"t": 0.0, "x": rx_end, "y": ry_end, "ground_y": rgy_end},
                        {"t": still_dur, "x": rx_end, "y": ry_end, "ground_y": rgy_end},
                    ],
                    "scale": [{"t": 0.0, "s": bsc}, {"t": still_dur, "s": bsc}],
                    "rot": [{"t": 0.0, "r": 0.0}, {"t": still_dur, "r": 0.0}],
                },
            })
        prop["mode_timeline"] = new_mt
        break

    # 3. Clear goal state & events
    ge = dict(tl.get("goal_event") or {})
    ge["is_goal"] = False
    ge["outcome"] = "foul"
    ge["t_foul"] = round(t_foul, 3)
    ge.pop("t_goal", None)
    tl["goal_event"] = ge

    evts = [
        ev for ev in (tl.get("events") or [])
        if str(ev.get("event_id") or ev.get("type") or "").lower() != "goal"
    ]
    evts.append({
        "event_id": "foul",
        "t": round(t_foul, 3),
        "victim_id": victim_eid,
        "tackler_id": tackler_eid,
    })
    tl["events"] = evts

    cam = tl.get("camera")
    if isinstance(cam, dict) and isinstance(cam.get("keyframes"), list):
        cam["keyframes"] = [k for k in cam["keyframes"] if float(k.get("t", 0.0)) <= new_dur + 0.05]

    return new_dur


def _apply_defense_model(
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    state: PlayState,
    ctx: StepContext,
    total_duration: float,
    is_goal: bool,
    finish_result: Optional[Dict[str, Any]],
) -> None:
    """Attaches dead-ball wall entities and runs deterministic defense_behavior_model."""
    pitch = ctx.pitch
    project_root = ctx.project_root
    view_id_str = ctx.view_id_str
    is_away_goal = ctx.is_away_goal
    shooter = finish_result.get("shooter") if finish_result else None
    # ── Weg B: Deterministische Abwehr-Verhaltensmodelle (Restverteidigung) ──
    _explicit_fields = getattr(playbook, "model_fields_set", set()) or set()
    # Attach SSOT dead-ball wall entities (if any) before defense chain generation so _used_pids excludes them
    if state.wall_entities:
        tl["entities"].extend(state.wall_entities)

    _def_model = getattr(playbook, "defense_behavior_model", None)
    _def_offset_m = float(getattr(playbook, "defense_line_offset_m", 0.0) or 0.0)
    _defender_matchups = list(getattr(playbook, "defender_matchups", None) or [])
    _dir_ov = getattr(playbook, "director_overrides", None)
    _ov_def_mode = (
        str(_dir_ov.get("defender_mode") or "").strip().lower()
        if isinstance(_dir_ov, dict)
        else ""
    )
    _matchup_explicitly_disabled = (
        _ov_def_mode in ("none", "off")
        or ("defense_behavior_model" in _explicit_fields and str(_def_model or "").strip().lower() == "none")
    )
    if not _defender_matchups and not _matchup_explicitly_disabled and shooter:
        _is_header_finish = (
            str(getattr(playbook, "finish_type", "") or "").strip().lower() == "header"
            or any(
                getattr(st, "step_type", None) == "finish"
                and str(getattr(st, "finish", "") or getattr(st, "finish_type", "") or "").strip().lower() == "header"
                for st in (steps or [])
            )
            or (
                isinstance(finish_result, dict)
                and (
                    str(finish_result.get("finish_type") or finish_result.get("raw_finish_type") or "").strip().lower() == "header"
                    or str(finish_result.get("finish_action") or "").strip().lower() == "header"
                )
            )
            or any(
                (str(e.get("player_id") or "").strip().lower() == str(shooter).strip().lower()
                 or str(e.get("entity_id") or "").strip().lower() == f"player_{str(shooter).strip().lower()}")
                and any(str(a.get("action_id") or "").strip().lower() == "header" for a in (e.get("actions") or []))
                for e in tl.get("entities", [])
            )
        )
        if _is_header_finish:
            _defender_matchups = [{
                "defender_id": None,
                "target_role": "shooter",
                "mode": "aerial_challenge",
            }]
    _should_run_defense_model = (
        _def_model is not None
        and str(_def_model).strip().lower() != "none"
        and "defense_behavior_model" in _explicit_fields
    )
    if _should_run_defense_model or _defender_matchups:
        # Intentional lazy import: defense_behavior.py imports from open_play_primitives (L241/L617)
        from pipeline.resolvers.defense_behavior import build_defense_behavior_entities
        from pipeline.core.common import load_json
        _used_pids = {
            str(e.get("player_id") or "").strip().lower()
            for e in tl.get("entities", [])
            if e.get("player_id")
        }
        for _w_id, _l_id in (state.tackle_opponents or []):
            if _w_id:
                _used_pids.add(str(_w_id).strip().lower())
            if _l_id:
                _used_pids.add(str(_l_id).strip().lower())
        _db_home_c = str(getattr(playbook, "home_team", "") or "").strip().lower()
        _db_away_c = str(getattr(playbook, "away_team", "") or "").strip().lower()
        _db_atk_c = str(getattr(playbook, "attacking_team", "") or _db_home_c or "").strip().lower()
        _db_club = str(getattr(playbook, "defending_team", "") or "").strip().lower()
        if not _db_club or (_db_atk_c and _db_club == _db_atk_c):
            _db_club = _db_away_c if (_db_atk_c == _db_home_c and _db_away_c) else (_db_home_c or _db_away_c)
        _db_kit = (
            str(getattr(playbook, "home_kit", "home") or "home")
            if (_db_club and _db_home_c and _db_club == _db_home_c)
            else str(getattr(playbook, "away_kit", "away") or "away")
        )
        from config.path_resolver import resolve_actions_output_dir

        _seq_actions_root = resolve_actions_output_dir(
            project_root,
            face_mode=getattr(playbook, "face_mode", None) or (getattr(ctx, "bg_ctx", None) or {}).get("face_mode") or "stylized",
        )
        if _db_club and not (_seq_actions_root / _db_club / _db_kit).exists():
            if (_seq_actions_root / _db_club / "home").exists():
                _db_kit = "home"
        _def_club_cfg_path = project_root / "config" / "clubs" / f"{_db_club}.json"
        _def_pool: List[str] = []
        if _def_club_cfg_path.exists():
            try:
                _def_cfg = load_json(_def_club_cfg_path)
                _sq = _def_cfg.get("squad") or {}
                for _grp in ("defense", "midfield", "attack"):
                    for _p in (_sq.get(_grp) or []):
                        if isinstance(_p, str) and _p not in _def_pool:
                            _def_pool.append(_p)
                for _p in (_def_cfg.get("core_15") or []):
                    if isinstance(_p, str) and _p not in _def_pool:
                        _def_pool.append(_p)
            except Exception:
                pass
        _ball_kfs: List[Dict[str, Any]] = []
        for _pr in tl.get("props", []):
            if _pr.get("prop_entity_id") == "ball":
                for _seg in (_pr.get("mode_timeline") or []):
                    _seg_t0 = float(_seg.get("t_start", 0.0))
                    for _bk in ((_seg.get("anim") or {}).get("pos") or []):
                        _bk_gy = _bk.get("ground_y")
                        _eff_y = float(_bk_gy if _bk_gy is not None else _bk["y"])
                        _ball_kfs.append({
                            "t": round(_seg_t0 + float(_bk.get("t", 0.0)), 3),
                            "x": float(_bk["x"]),
                            "y": _eff_y,
                            "ground_y": _eff_y,
                        })
        _eff_db_goal_x = -52.5 if ctx.is_front else (52.5 if is_away_goal else -52.5)
        _shot_corridor_w = None
        if shooter and shooter in state.entity_spawns:
            _sh_sx, _sh_sy = state.entity_spawns[shooter]
            _sh_lx, _sh_ly = pitch.screen_to_logical(float(_sh_sx), float(_sh_sy))
            _shot_corridor_w = ((float(_sh_lx), float(_sh_ly)), (_eff_db_goal_x, 0.0))
        _starts_with_corner = bool(steps) and (
            steps[0].step_type == "corner_kick"
            or getattr(steps[0], "set_piece_type", None) == "corner"
        )
        _eff_def_model = "corner_box_defense" if (_starts_with_corner and str(_def_model).strip().lower() != "none") else str(_def_model)
        _t_kick_def = 0.0
        if state.free_kick_deadball_info is not None:
            _t_kick_def = float(state.free_kick_deadball_info.get("t_kick", 0.733))
        elif _starts_with_corner:
            _t_kick_def = 0.95
            for _pr in tl.get("props", []):
                if _pr.get("prop_entity_id") == "ball":
                    _segs = _pr.get("mode_timeline") or []
                    for _seg in _segs:
                        _pts = (_seg.get("anim") or {}).get("pos") or []
                        if len(_pts) >= 2:
                            _dx0 = abs(float(_pts[-1]["x"]) - float(_pts[0]["x"]))
                            _dy0 = abs(float(_pts[-1]["y"]) - float(_pts[0]["y"]))
                            if math.hypot(_dx0, _dy0) > 40.0:
                                _t_kick_def = round(float(_seg.get("t_start", 0.95)), 3)
                                break
        _t_goal_def = (
            float(finish_result["t_goal"])
            if (
                isinstance(finish_result, dict)
                and finish_result.get("t_goal")
                and (finish_result.get("is_goal") or finish_result.get("outcome") == "gk_catch")
            )
            else None
        )

        # ── Schicht 1/2: Explizite Defender-Matchups VOR Schicht 3 (Restverteidigung) ──
        if _defender_matchups and _db_club:
            from pipeline.resolvers.defender_matchup import (
                DefenderMatchup,
                build_defender_matchup_entity,
            )

            _track_actor_map: Dict[str, str] = {}
            _raw_tracks = getattr(playbook, "player_tracks", None) or {}
            if isinstance(_raw_tracks, dict):
                for _tk, _tv in _raw_tracks.items():
                    _tpid = (
                        _tv.get("player_id")
                        if isinstance(_tv, dict)
                        else getattr(_tv, "player_id", None)
                    )
                    if _tpid:
                        _track_actor_map[str(_tk)] = str(_tpid).strip().lower()
                        _track_actor_map[str(_tk).lower()] = str(_tpid).strip().lower()

            for _m_idx, _m_raw in enumerate(_defender_matchups):
                try:
                    _m_obj = _m_raw if isinstance(_m_raw, DefenderMatchup) else DefenderMatchup.model_validate(_m_raw)
                except Exception:
                    continue
                _m_ent, _m_pid = build_defender_matchup_entity(
                    matchup=_m_obj,
                    entities=tl.get("entities", []),
                    pitch=pitch,
                    duration_sec=total_duration,
                    defending_club=_db_club,
                    defending_kit=_db_kit,
                    used_player_ids=_used_pids,
                    candidate_pool=_def_pool,
                    goal_x=_eff_db_goal_x,
                    is_front=ctx.is_front,
                    view_id=view_id_str,
                    t_goal=_t_goal_def,
                    scorer_id=shooter,
                    project_root=project_root,
                    matchup_index=_m_idx,
                    default_defender_id=(
                        (getattr(playbook, "defender_id", None) or getattr(getattr(playbook, "cast", None), "defender", None))
                        if _m_idx == 0
                        else None
                    ),
                    track_action_windows=getattr(state, "track_action_windows", None),
                    track_actor_map=_track_actor_map,
                )
                if _m_ent is not None:
                    tl["entities"].append(_m_ent)
                if _m_pid:
                    _used_pids.add(str(_m_pid).strip().lower())

            # Mid-buildup slide_tackle_foul -> clean play abort at exact anchor time
            _foul_abort_ents = [
                _fe for _fe in tl.get("entities", [])
                if _fe.get("is_defender_matchup")
                and isinstance(_fe.get("matchup_anchor"), dict)
                and _fe["matchup_anchor"].get("foul_abort") is True
            ]
            if _foul_abort_ents:
                _first_foul = min(_foul_abort_ents, key=lambda e: float(e["matchup_anchor"]["t_trigger"]))
                _t_foul_cut = float(_first_foul["matchup_anchor"]["t_trigger"])
                total_duration = _apply_mid_buildup_foul_abort(
                    tl,
                    t_foul=_t_foul_cut,
                    victim_eid=_first_foul["matchup_anchor"].get("victim_entity_id"),
                    tackler_eid=_first_foul.get("entity_id"),
                )
                _t_goal_def = None
                _ball_kfs = [bk for bk in _ball_kfs if float(bk.get("t", 0.0)) <= total_duration + 0.05]

        # ── Angreifer- & Matchup-Positionen fuer Schicht 3 (Restverteidigung) sammeln ──
        _attacker_world_pts: List[Tuple[float, float]] = []
        _matchup_world_pts: List[Tuple[float, float]] = []
        _att_t_cutoff = float(_t_goal_def) if (_t_goal_def is not None and _t_goal_def > 0.2) else float(total_duration)
        for _e in tl.get("entities", []):
            _eid = str(_e.get("entity_id") or "")
            if _eid.startswith(("gk", "ref", "def_wall", "def_chain", "player_gk")):
                continue
            _is_matchup_ent = _eid.startswith(("def_matchup", "defender_matchup")) or bool(_e.get("is_defender_matchup"))
            if not _is_matchup_ent and _db_club and str(_e.get("club_id") or "").strip().lower() == _db_club:
                continue
            _sp = _e.get("spawn_offset") or {}
            if "x" not in _sp or "y" not in _sp:
                continue
            _cx, _cy = float(_sp["x"]), float(_sp["y"])
            try:
                _alx0, _aly0 = pitch.screen_to_logical(_cx, _cy)
                _attacker_world_pts.append((float(_alx0), float(_aly0)))
                if _is_matchup_ent:
                    _matchup_world_pts.append((float(_alx0), float(_aly0)))
            except Exception:
                pass
            _t_acc = float(_e.get("t_offset", 0.0) or 0.0)
            for _act in (_e.get("actions") or []):
                _ad = float(_act.get("duration_sec", 0.0) or 0.0)
                if _t_acc >= _att_t_cutoff + 1e-3:
                    break
                _rts = _act.get("routes") or []
                if _rts:
                    _last_rt = _rts[-1]
                    _dx_r = float(_last_rt.get("x", 0.0) or 0.0)
                    _dy_r = float(_last_rt.get("y", 0.0) or 0.0)
                    # Also sample midpoint of long carries/runs so defenders do not cut across carrier path
                    if math.hypot(_dx_r, _dy_r) > 60.0:
                        try:
                            _amx, _amy = pitch.screen_to_logical(_cx + 0.5 * _dx_r, _cy + 0.5 * _dy_r)
                            _attacker_world_pts.append((float(_amx), float(_amy)))
                            if _is_matchup_ent:
                                _matchup_world_pts.append((float(_amx), float(_amy)))
                        except Exception:
                            pass
                    _cx += _dx_r
                    _cy += _dy_r
                    try:
                        _alx1, _aly1 = pitch.screen_to_logical(_cx, _cy)
                        _attacker_world_pts.append((float(_alx1), float(_aly1)))
                        if _is_matchup_ent:
                            _matchup_world_pts.append((float(_alx1), float(_aly1)))
                    except Exception:
                        pass
                _t_acc += _ad

        if _should_run_defense_model:
            _def_chain_entities = build_defense_behavior_entities(
                model=_eff_def_model,
                line_offset_m=_def_offset_m,
                pitch=pitch,
                ball_keyframes=_ball_kfs,
                duration_sec=total_duration,
                defending_club=_db_club,
                defending_kit=_db_kit,
                used_player_ids=_used_pids,
                candidate_pool=_def_pool,
                goal_x=_eff_db_goal_x,
                is_front=ctx.is_front,
                view_id=view_id_str,
                shot_corridor_world=_shot_corridor_w,
                t_kick=_t_kick_def,
                t_goal=_t_goal_def,
                corner_side=getattr(steps[0], "corner_side", None) if _starts_with_corner else None,
                attacker_positions=_attacker_world_pts or None,
                matchup_positions=_matchup_world_pts or None,
                project_root=project_root,
            )
            tl["entities"].extend(_def_chain_entities)

        # Eigenständige Attacking-Support-Bots bei Ecken (3-4 gestaffelte Off-Ball-Angreifer)
        if _should_run_defense_model and _starts_with_corner and _db_atk_c:
            from pipeline.resolvers.attack_support import build_corner_attack_support_entities
            _atk_kit = (
                str(getattr(playbook, "home_kit", "home") or "home")
                if (_db_home_c and _db_atk_c == _db_home_c)
                else str(getattr(playbook, "away_kit", "away") or "away")
            )
            if not (_seq_actions_root / _db_atk_c / _atk_kit).exists():
                if (_seq_actions_root / _db_atk_c / "home").exists():
                    _atk_kit = "home"
            _atk_club_cfg_path = project_root / "config" / "clubs" / f"{_db_atk_c}.json"
            _atk_pool: List[str] = []
            _atk_gk_ids: set[str] = set()
            if _atk_club_cfg_path.exists():
                try:
                    _atk_cfg = load_json(_atk_club_cfg_path)
                    _asq = _atk_cfg.get("squad") or {}
                    for _g in (_asq.get("gk") or _asq.get("goalkeeper") or []):
                        if isinstance(_g, str):
                            _atk_gk_ids.add(_g.strip().lower())
                    for _grp in ("attack", "midfield", "defense"):
                        for _p in (_asq.get(_grp) or []):
                            if isinstance(_p, str) and _p.strip().lower() not in _atk_gk_ids and _p not in _atk_pool:
                                _atk_pool.append(_p)
                    for _p in (_atk_cfg.get("core_15") or []):
                        if isinstance(_p, str) and _p.strip().lower() not in _atk_gk_ids and _p not in _atk_pool:
                            _atk_pool.append(_p)
                except Exception:
                    pass
            _used_all_pids = {
                str(e.get("player_id") or "").strip().lower()
                for e in tl.get("entities", [])
                if e.get("player_id")
            } | _atk_gk_ids
            _existing_w_pts: List[Tuple[float, float]] = []
            for _ex_e in tl.get("entities", []):
                _sp = _ex_e.get("spawn_offset")
                if isinstance(_sp, dict) and "x" in _sp and "y" in _sp:
                    try:
                        _ex_lx, _ex_ly = pitch.screen_to_logical(float(_sp["x"]), float(_sp["y"]))
                        _existing_w_pts.append((float(_ex_lx), float(_ex_ly)))
                    except Exception:
                        pass
            _atk_support_entities = build_corner_attack_support_entities(
                pitch=pitch,
                ball_keyframes=_ball_kfs,
                duration_sec=total_duration,
                attacking_club=_db_atk_c,
                attacking_kit=_atk_kit,
                used_player_ids=_used_all_pids,
                candidate_pool=_atk_pool,
                existing_world_positions=_existing_w_pts,
                goal_x=_eff_db_goal_x,
                is_front=ctx.is_front,
                shot_corridor_world=_shot_corridor_w,
                t_kick=_t_kick_def,
                t_goal=_t_goal_def,
                corner_side=getattr(steps[0], "corner_side", None),
            )
            tl["entities"].extend(_atk_support_entities)



def _apply_free_kick_deadball_handling(
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    state: PlayState,
    ctx: StepContext,
    total_duration: float,
    finish_result: Optional[Dict[str, Any]],
) -> None:
    """Applies SSOT free-kick 9.15m clearance and attacking support bots."""
    pitch = ctx.pitch
    project_root = ctx.project_root
    view_id_str = ctx.view_id_str
    is_away_goal = ctx.is_away_goal
    is_front = ctx.is_front
    # ── SSOT Free-Kick 9.15m Gegner-Schutz & Attacking-Support-Bots ──────────
    if state.free_kick_deadball_info is not None:
        from pipeline.core.common import load_json
        _fk_info = state.free_kick_deadball_info
        _fk_pos = _fk_info["fk_pos"]
        _fk_t_kick = float(_fk_info.get("t_kick", 0.733))
        _fk_t_goal = _fk_info.get("t_goal")
        if _fk_t_goal is None and isinstance(finish_result, dict) and finish_result.get("is_goal"):
            _fk_t_goal = float(finish_result.get("t_goal", 0.0) or 0.0)
        _fk_is_goal = bool(_fk_info.get("is_goal") or (isinstance(finish_result, dict) and finish_result.get("is_goal")))

        _fk_home_c = str(getattr(playbook, "home_team", "") or "").strip().lower()
        _fk_away_c = str(getattr(playbook, "away_team", "") or "").strip().lower()
        _fk_atk_c = str(getattr(playbook, "attacking_team", "") or _fk_home_c or "").strip().lower()
        _fk_def_c = str(getattr(playbook, "defending_team", "") or "").strip().lower()
        if not _fk_def_c or (_fk_atk_c and _fk_def_c == _fk_atk_c):
            _fk_def_c = _fk_away_c if (_fk_atk_c == _fk_home_c and _fk_away_c) else (_fk_home_c or _fk_away_c)

        _fk_goal_x = 52.5 if (not is_front and is_away_goal) else -52.5

        # Store metadata so post-ambient passes (open_play_resolver) enforce the same 9.15m rule
        tl.setdefault("metadata", {})["free_kick_deadball"] = {
            "fk_pos": [float(_fk_pos[0]), float(_fk_pos[1])],
            "t_kick": round(_fk_t_kick, 3),
            "defending_club": _fk_def_c,
            "attacking_club": _fk_atk_c,
            "goal_x": _fk_goal_x,
        }

        # 1. Hard 9.15m clearance for all non-wall defending outfield players before t_kick
        enforce_free_kick_915m_clearance(
            tl.get("entities", []),
            fk_pos=_fk_pos,
            t_kick=_fk_t_kick,
            defending_club=_fk_def_c,
            pitch=pitch,
            goal_x=_fk_goal_x,
        )

        # 2. Auto-spawn 3-4 attacking support bots if fewer than 4 attacking outfield entities exist
        _existing_atk_outfield = [
            e for e in tl.get("entities", [])
            if str(e.get("club_id") or e.get("club") or "").strip().lower() == _fk_atk_c
            and str(e.get("entity_id") or "") != "player_gk"
            and str(e.get("role") or "").lower() != "gk"
            and not e.get("is_wall")
        ]
        if _fk_atk_c and len(_existing_atk_outfield) < 4:
            _need_bots = max(3, 4 - len(_existing_atk_outfield))
            _fk_atk_kit = (
                str(getattr(playbook, "home_kit", "home") or "home")
                if (_fk_home_c and _fk_atk_c == _fk_home_c)
                else str(getattr(playbook, "away_kit", "away") or "away")
            )
            from config.path_resolver import resolve_actions_output_dir

            _fk_actions_root = resolve_actions_output_dir(
                project_root,
                face_mode=getattr(playbook, "face_mode", None) or (getattr(ctx, "bg_ctx", None) or {}).get("face_mode") or "stylized",
            )
            if not (_fk_actions_root / _fk_atk_c / _fk_atk_kit).exists():
                if (_fk_actions_root / _fk_atk_c / "home").exists():
                    _fk_atk_kit = "home"
            _fk_atk_pool: List[str] = []
            _fk_atk_gks: set[str] = set()
            _fk_cfg_path = project_root / "config" / "clubs" / f"{_fk_atk_c}.json"
            if _fk_cfg_path.exists():
                try:
                    _fc = load_json(_fk_cfg_path)
                    _sq = _fc.get("squad") or {}
                    for _g in (_sq.get("gk") or _sq.get("goalkeeper") or []):
                        if isinstance(_g, str):
                            _fk_atk_gks.add(_g.strip().lower())
                    for _grp in ("attack", "midfield", "defense"):
                        for _p in (_sq.get(_grp) or []):
                            if isinstance(_p, str) and _p.strip().lower() not in _fk_atk_gks and _p not in _fk_atk_pool:
                                _fk_atk_pool.append(_p)
                    for _p in (_fc.get("core_15") or []):
                        if isinstance(_p, str) and _p.strip().lower() not in _fk_atk_gks and _p not in _fk_atk_pool:
                            _fk_atk_pool.append(_p)
                except Exception:
                    pass
            _fk_used_pids = {
                str(e.get("player_id") or "").strip().lower()
                for e in tl.get("entities", [])
                if e.get("player_id")
            } | _fk_atk_gks
            _fk_atk_bots = _build_free_kick_attack_support_entities(
                pitch=pitch,
                fk_pos=_fk_pos,
                t_kick=_fk_t_kick,
                t_goal=_fk_t_goal,
                is_goal=_fk_is_goal,
                total_duration=total_duration,
                attacking_club=_fk_atk_c,
                attacking_kit=_fk_atk_kit,
                used_player_ids=_fk_used_pids,
                candidate_pool=_fk_atk_pool,
                existing_entities=tl.get("entities", []),
                goal_x=(-52.5 if ctx.is_front else (52.5 if is_away_goal else -52.5)),
                view_id=view_id_str,
                use_eight_way=is_eight_way_active(ctx),
                count=_need_bots,
            )
            tl["entities"].extend(_fk_atk_bots)



def _build_camera_track_16_9(
    tl: Dict[str, Any],
    finish_result: Optional[Dict[str, Any]],
    total_duration: float,
    is_goal: bool,
    shooter: Optional[str],
    cam_mode: str,
    is_side_view: bool,
    celeb_run_vec: Tuple[float, float],
    canvas_w: float,
    canvas_h: float,
) -> None:
    """Builds the 16:9 camera track (goal celebration pan/zoom or static full frame)."""
    from pipeline.playbook_helpers import build_celebration_camera_keyframes
    if is_goal and finish_result and cam_mode != "static":
        t_g_16 = float(finish_result.get("t_goal", 1.5))
        target_ent_16 = f"player_{shooter}" if shooter else "player_gk"
        celeb_kfs_16 = build_celebration_camera_keyframes(
            t_goal=t_g_16,
            total_duration=total_duration,
            impact_cam_x=canvas_w / 2.0,
            impact_cam_y=canvas_h / 2.0,
            impact_zoom=1.0,
            target_entity=target_ent_16,
            timeline=tl,
            aspect_ratio="16:9",
            is_side_view=is_side_view,
            user_zoom=1.0,
            celeb_run_dx=celeb_run_vec[0],
            celeb_run_dy=celeb_run_vec[1],
            canvas_w=canvas_w,
            canvas_h=canvas_h,
        )
        cam_16 = [{"t": 0.0, "x": canvas_w / 2.0, "y": canvas_h / 2.0, "zoom": 1.0, "ease": "linear"}] + celeb_kfs_16
        seen_t16 = set()
        uniq_16 = []
        for kf in cam_16:
            if kf["t"] not in seen_t16:
                seen_t16.add(kf["t"])
                uniq_16.append(kf)
        uniq_16.sort(key=lambda k: k["t"])
        tl["camera_track"] = uniq_16
        tl["compensate_target_depth"] = True
    else:
        tl.pop("camera_track", None)
        tl["compensate_target_depth"] = False


def _resolve_ball_first_buildup_origin(
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    state: PlayState,
    ctx: StepContext,
    t_k_val: Optional[float],
    user_zoom: float,
    is_side_view: bool,
    is_portrait_cam: bool,
    kick_bx_ref: float,
    kick_by_ref: float,
) -> Dict[str, Any]:
    """Determines the earliest ball/pass origin and auto buildup zoom for 9:16 tracking."""
    pitch = ctx.pitch
    # Paket I2.5: Ersten echten Ballbesitzer / Pass- bzw. Flankenursprung aus dem frühesten
    # Ball-Event (mode_timeline) bzw. frühesten Pass/Flank-Step ermitteln — NICHT blind tracks[0]!
    pass_origin_x: Optional[float] = None
    pass_origin_y: Optional[float] = None
    first_flight_t: Optional[float] = None
    max_pre_shot_seg_dist = 0.0

    pre_shot_segs = []
    for seg in state.mode_timeline:
        t_s = float(seg.get("t_start", 0.0))
        if t_k_val is not None and t_s >= t_k_val - 0.02:
            continue
        anim_pos = seg.get("anim", {}).get("pos", [])
        if not anim_pos:
            continue
        pre_shot_segs.append(seg)
        if pass_origin_x is None:
            pass_origin_x = float(anim_pos[0]["x"])
            pass_origin_y = float(anim_pos[0]["y"])
        if len(anim_pos) >= 2:
            seg_d = math.hypot(
                float(anim_pos[-1]["x"]) - float(anim_pos[0]["x"]),
                float(anim_pos[-1]["y"]) - float(anim_pos[0]["y"]),
            )
            if seg_d > max_pre_shot_seg_dist:
                max_pre_shot_seg_dist = seg_d
            if first_flight_t is None and str(seg.get("prop_mode_id", "")) == "ball_flight" and seg_d > 60.0:
                first_flight_t = t_s

    # Fallback, falls erster Passgeber direkt aus dem frühesten Pass/Flank-Step stammt
    first_pass_step = next((s for s in steps if s.step_type in ("pass", "flank")), None)
    passer_spawn_x: Optional[float] = None
    passer_spawn_y: Optional[float] = None
    if first_pass_step is not None and first_pass_step.start_pos is not None:
        p_sx, p_sy = resolve_pos_to_screen(first_pass_step.start_pos, pitch, (pass_origin_x or 1280.0, 900.0))
        passer_spawn_x = float(p_sx)
        passer_spawn_y = float(p_sy)
    else:
        passer_actor = getattr(playbook.cast, "passer", None) if hasattr(playbook, "cast") else None
        for e in tl.get("entities", []):
            if passer_actor and passer_actor in e.get("entity_id", ""):
                sp = e.get("spawn_offset")
                if sp and "x" in sp:
                    passer_spawn_x = float(sp["x"])
                    break

    pre_shot_span_px = (
        math.hypot(kick_bx_ref - pass_origin_x, kick_by_ref - (pass_origin_y or kick_by_ref))
        if pass_origin_x is not None
        else 0.0
    )
    max_pre_shot_dx = max(
        (
            abs(float(s["anim"]["pos"][-1]["x"]) - float(s["anim"]["pos"][0]["x"]))
            for s in pre_shot_segs
            if len(s.get("anim", {}).get("pos", [])) >= 2
        ),
        default=0.0,
    )
    pre_shot_dx_span = abs(kick_bx_ref - pass_origin_x) if pass_origin_x is not None else 0.0
    wide_pass_dx = max(max_pre_shot_dx, pre_shot_dx_span)
    is_long_buildup = (max_pre_shot_seg_dist > 320.0) or (pre_shot_span_px > 320.0)

    # Paket I2.5 + Front-View Auto-Zoom:
    # - side_view 9:16: offener Start-Zoom (1.00-1.12) bei langen Pässen/Flanken.
    # - front_view: bei weiten Quer-/Flankenpässen (> 600 px) dynamisch auf 1.16-1.35 öffnen
    #   und bei sehr weiten Flanken (> 900 px) weich bis 1.00 öffnen (<= 1.08 ab 1000 px),
    #   damit Passgeber auf dem Flügel & Zielspieler im Strafraum ohne Zwischenschwenk im Frame bleiben.
    if is_side_view and is_portrait_cam and is_long_buildup:
        buildup_zoom = round(max(1.0, min(user_zoom, 1.04)), 2)
    elif is_side_view and is_portrait_cam and first_pass_step is not None and user_zoom > 1.20:
        buildup_zoom = round(min(user_zoom, 1.12), 2)
    elif (not is_side_view) and wide_pass_dx > 600.0 and user_zoom > 1.00:
        if wide_pass_dx <= 900.0:
            target_wide_zoom = 1.35 - 0.19 * ((wide_pass_dx - 600.0) / 300.0)
        else:
            target_wide_zoom = max(1.00, 1.16 - 0.16 * ((wide_pass_dx - 900.0) / 200.0))
        buildup_zoom = round(min(user_zoom, target_wide_zoom), 2)
    else:
        buildup_zoom = round(user_zoom, 2)

    return {
        "pre_shot_segs": pre_shot_segs,
        "pass_origin_x": pass_origin_x,
        "pass_origin_y": pass_origin_y,
        "first_flight_t": first_flight_t,
        "max_pre_shot_seg_dist": max_pre_shot_seg_dist,
        "first_pass_step": first_pass_step,
        "is_long_buildup": is_long_buildup,
        "wide_pass_dx": wide_pass_dx,
        "buildup_zoom": buildup_zoom,
        "passer_spawn_x": passer_spawn_x,
        "passer_spawn_y": passer_spawn_y,
    }


def _build_buildup_camera_keyframes(
    cam_track: List[Dict[str, Any]],
    buildup_info: Dict[str, Any],
    *,
    is_side_view: bool,
    is_portrait_cam: bool,
    is_away_cam: bool,
    aspect_ratio_val: str,
    goal_x_side: float,
    goal_y_side: float,
    goal_center_x: float,
    kick_bx_ref: float,
    kick_by_ref: float,
    user_zoom: float,
    canvas_w: float,
    canvas_h: float,
    t_k_val: Optional[float],
    compute_side_ball_first_cam: Any,
    compute_front_ball_first_cam: Any,
    clamp_camera_center_to_canvas: Any,
) -> None:
    """Appends ball-first start and pre-shot buildup keyframes to cam_track."""
    _compute_side_ball_first_cam = compute_side_ball_first_cam
    _compute_front_ball_first_cam = compute_front_ball_first_cam
    pre_shot_segs = buildup_info["pre_shot_segs"]
    pass_origin_x = buildup_info["pass_origin_x"]
    pass_origin_y = buildup_info["pass_origin_y"]
    first_flight_t = buildup_info["first_flight_t"]
    buildup_zoom = buildup_info["buildup_zoom"]
    is_long_buildup = buildup_info["is_long_buildup"]
    passer_spawn_x = buildup_info["passer_spawn_x"]
    passer_spawn_y = buildup_info["passer_spawn_y"]
    # 1. Ball-First-Start bei t=0.0 (und bis zum ersten Abspiel) fixieren
    if pass_origin_x is not None and pass_origin_y is not None:
        if is_side_view:
            sx0, sy0 = _compute_side_ball_first_cam(
                pass_origin_x,
                pass_origin_y,
                buildup_zoom,
                look_x=(
                    passer_spawn_x
                    if passer_spawn_x is not None and not is_long_buildup
                    else (kick_bx_ref if is_long_buildup else goal_x_side)
                ),
                look_y=(
                    passer_spawn_y
                    if passer_spawn_y is not None and not is_long_buildup
                    else (kick_by_ref if is_long_buildup else goal_y_side)
                ),
                margin_px=130.0,
            )
            if passer_spawn_x is not None and passer_spawn_y is not None:
                sx0, sy0 = clamp_camera_center_to_canvas(
                    passer_spawn_x,
                    passer_spawn_y,
                    buildup_zoom,
                    aspect_ratio=aspect_ratio_val,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                )
            cam_track.append({
                "t": 0.0,
                "x": sx0,
                "y": sy0,
                "zoom": buildup_zoom,
                "ease": "ease_in_out",
                "pin_camera": True,
            })
            if first_flight_t is not None and 0.05 < first_flight_t < ((t_k_val - 0.05) if t_k_val is not None else 999.0):
                cam_track.append({
                    "t": round(first_flight_t, 3),
                    "x": sx0,
                    "y": sy0,
                    "zoom": buildup_zoom,
                    "ease": "ease_in_out",
                    "pin_camera": True,
                })
        else:
            front_start_y = passer_spawn_y if passer_spawn_y is not None else pass_origin_y
            fx0, fy0 = _compute_front_ball_first_cam(
                pass_origin_x, buildup_zoom, by_v=front_start_y, margin_px=130.0
            )
            cam_track.append({
                "t": 0.0,
                "x": fx0,
                "y": fy0,
                "zoom": buildup_zoom,
                "ease": "ease_in_out",
                "pin_camera": True,
            })

    # 2. Sanfter Schwenk entlang der Aufbau-/Flugparabel-Segmente bis zum Schusskontakt
    for seg in pre_shot_segs:
        t_s = float(seg.get("t_start", 0.0))
        t_e = float(seg.get("t_end", t_s))
        anim_pos = seg.get("anim", {}).get("pos", [])
        if not anim_pos:
            continue
        seg_dist = (
            math.hypot(float(anim_pos[-1]["x"]) - float(anim_pos[0]["x"]), float(anim_pos[-1]["y"]) - float(anim_pos[0]["y"]))
            if len(anim_pos) >= 2
            else 0.0
        )

        # Bei langen Pässen/Flanken mehrere Punkte auf der Flugkurve sampeln für weiches Mitführen
        if str(seg.get("prop_mode_id", "")) == "ball_flight" and len(anim_pos) >= 3 and seg_dist > 100.0:
            sample_fracs = (0.33, 0.67, 1.0) if seg_dist > 260.0 else (0.5, 1.0)
            for frac in sample_fracs:
                k_idx = min(len(anim_pos) - 1, max(1, int(round(frac * (len(anim_pos) - 1)))))
                kf_p = anim_pos[k_idx]
                t_kf = round(t_s + float(kf_p.get("t", frac * max(0.0, t_e - t_s))), 3)
                if t_k_val is not None and t_kf >= t_k_val - 0.04:
                    continue
                bx, by = float(kf_p["x"]), float(kf_p["y"])
                zoom_progress = (
                    max(0.0, min(1.0, t_kf / t_k_val))
                    if t_k_val is not None and t_k_val > 0.0
                    else frac
                )
                z_interp = round(buildup_zoom + (user_zoom - buildup_zoom) * zoom_progress, 2)
                if is_side_view:
                    cx_f, cy_f = _compute_side_ball_first_cam(bx, by, z_interp, goal_x_side, goal_y_side, margin_px=115.0)
                    cam_track.append({
                        "t": t_kf,
                        "x": cx_f,
                        "y": cy_f,
                        "zoom": z_interp,
                        "ease": "ease_in_out",
                        "continuous_follow": True,
                    })
                else:
                    gy_f = float(kf_p.get("ground_y", by))
                    cx_f, cy_f = _compute_front_ball_first_cam(bx, z_interp, by_v=gy_f, margin_px=125.0)
                    cam_track.append({
                        "t": t_kf,
                        "x": cx_f,
                        "y": cy_f,
                        "zoom": z_interp,
                        "ease": "ease_in_out",
                        "continuous_follow": True,
                    })
            continue

        if t_s <= 0.02 and cam_track:
            continue
        first_k = anim_pos[0]
        bx, by = float(first_k["x"]), float(first_k["y"])
        if is_side_view:
            cx_s, cy_s = _compute_side_ball_first_cam(bx, by, buildup_zoom, goal_x_side, goal_y_side, margin_px=120.0)
            cam_track.append({
                "t": round(t_s, 3),
                "x": cx_s,
                "y": cy_s,
                "zoom": buildup_zoom,
                "ease": "ease_in_out",
                "continuous_follow": True,
            })
        else:
            gy_s = float(first_k.get("ground_y", by))
            cx_s, cy_s = _compute_front_ball_first_cam(bx, buildup_zoom, by_v=gy_s, margin_px=125.0)
            cam_track.append({
                "t": round(t_s, 3),
                "x": cx_s,
                "y": cy_s,
                "zoom": buildup_zoom,
                "ease": "ease_in_out",
                "continuous_follow": True,
            })



def _build_finish_camera_keyframes(
    cam_track: List[Dict[str, Any]],
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    ctx: StepContext,
    finish_result: Dict[str, Any],
    total_duration: float,
    is_goal: bool,
    shooter: Optional[str],
    celeb_run_vec: Tuple[float, float],
    buildup_info: Dict[str, Any],
    *,
    user_zoom: float,
    is_side_view: bool,
    is_portrait_cam: bool,
    is_away_cam: bool,
    aspect_ratio_val: str,
    goal_x_side: float,
    goal_y_side: float,
    goal_center_x: float,
    kick_bx_ref: float,
    kick_by_ref: float,
    canvas_w: float,
    canvas_h: float,
    open_play_cam: Dict[str, Any],
    clamp_camera_center_to_canvas: Any,
    build_celebration_camera_keyframes: Any,
) -> None:
    """Appends shot-contact, side-view lead-in, and celebration keyframes to cam_track."""
    _open_play_cam = open_play_cam
    bg_ctx = ctx.bg_ctx
    pitch = ctx.pitch
    is_long_buildup = buildup_info["is_long_buildup"]
    pass_origin_x = buildup_info["pass_origin_x"]
    pass_origin_y = buildup_info["pass_origin_y"]
    t_k = float(finish_result.get("t_kick", 0.0))
    t_g = float(finish_result.get("t_goal", t_k + 0.70))
    kick_bx = float(finish_result.get("shot_ground_x", finish_result.get("ball_sx", 1280.0)))
    kick_by = float(finish_result.get("shot_ground_y", finish_result.get("ball_sy", 770.0)))

    target_str_lower = str(finish_result.get("target") or getattr(playbook, "target", "goal_left_corner")).lower()
    target_side = finish_result.get(
        "target_side",
        "left" if "left" in target_str_lower else ("right" if "right" in target_str_lower else "middle"),
    )
    is_high = finish_result.get(
        "is_high",
        ("corner" in target_str_lower or "high" in target_str_lower or "crossbar" in target_str_lower),
    )
    t_early_side_arrive = None
    side_impact_hold = 0.35
    if is_side_view:
        from pipeline.core.tactical_ambient import compute_side_view_9_16_goal_framing
        side_framing = compute_side_view_9_16_goal_framing(
            goal_x_side=goal_x_side,
            goal_y_side=goal_y_side,
            kick_bx=kick_bx,
            t_kick=t_k,
            t_goal=t_g,
            user_zoom=user_zoom,
            is_away_cam=is_away_cam,
            is_high=is_high,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
        )
        impact_cam_x = side_framing["impact_cam_x"]
        impact_cam_y = side_framing["impact_cam_y"]
        impact_zoom_side = side_framing["impact_zoom"]
        t_early_side_arrive = side_framing["t_early_arrive"]
        side_impact_hold = side_framing["impact_hold_sec"]
        smart_kx, smart_ky = calculate_smart_camera_framing(
            ball_x=kick_bx,
            ball_y=kick_by,
            target_x=goal_x_side,
            target_y=goal_y_side,
            shooter_spawn_x=kick_bx,
            shooter_spawn_y=kick_by,
            zoom=user_zoom,
            bg_ctx=bg_ctx,
            cam_cfg=_open_play_cam,
            aspect_ratio=getattr(playbook, "aspect_ratio", "9:16"),
            is_side_view=True
        )
        # Bei t_kick Schütze + Tor im 9:16-Frame halten (Schütze darf nicht links/rechts abgeschnitten werden)
        r_half_shot_sv = (
            ((canvas_h * (9.0 / 16.0)) if is_portrait_cam else canvas_w) / max(0.5, user_zoom)
        ) / 2.0
        shot_margin_sv = min(110.0, max(55.0, r_half_shot_sv * 0.25))
        if kick_bx < smart_kx - r_half_shot_sv + shot_margin_sv:
            smart_kx = round(kick_bx - shot_margin_sv + r_half_shot_sv, 1)
        elif kick_bx > smart_kx + r_half_shot_sv - shot_margin_sv:
            smart_kx = round(kick_bx + shot_margin_sv - r_half_shot_sv, 1)
    else:
        impact_zoom_side = None
        goal_center_x = (
            float(pitch.goal_targets.get("goal_middle", {}).get("x", 1258.4))
            if hasattr(pitch, "goal_targets")
            else 1258.4
        )
        goal_center_y = float(_open_play_cam.get("front_view_center_y", 745.0))
        corner_pan_x = float(_open_play_cam.get("corner_pan_x_px", 100.0))
        target_pan_y = float(_open_play_cam.get("target_pan_y_px", -45.0))
        if "left" in target_str_lower or target_side == "left":
            pan_x = -corner_pan_x
        elif "right" in target_str_lower or target_side == "right":
            pan_x = corner_pan_x
        else:
            pan_x = 0.0
        pan_y = target_pan_y if is_high else (target_pan_y * 0.5)
        impact_cam_x = round(goal_center_x + pan_x, 2)
        impact_cam_y = round(goal_center_y + pan_y, 2)
        # Paket I2: Akteurs- & Tor-bewusstes 9:16-Framing statt hartem [1240..1360]-Clamp
        is_portrait_front = "9:16" in str(aspect_ratio_val)
        r_half_front = (
            ((canvas_h * (9.0 / 16.0)) if is_portrait_front else canvas_w) / max(0.5, user_zoom)
        ) / 2.0
        mid_x = (kick_bx + impact_cam_x) / 2.0
        actor_margin_px = 135.0
        if kick_bx > impact_cam_x:
            smart_kx = max(mid_x, kick_bx + actor_margin_px - r_half_front)
        elif kick_bx < impact_cam_x:
            smart_kx = min(mid_x, kick_bx - actor_margin_px + r_half_front)
        else:
            smart_kx = mid_x
        smart_kx = round(max(r_half_front, min(canvas_w - r_half_front, smart_kx)), 1)
        smart_ky = round(goal_center_y, 1)

    # 1. Schuss-Kontaktpunkt am Fuß des Schützen
    kx_clamped, ky_clamped = clamp_camera_center_to_canvas(
        smart_kx, smart_ky, user_zoom, aspect_ratio=aspect_ratio_val, canvas_w=canvas_w, canvas_h=canvas_h
    )
    is_wide_front_shot = (not is_side_view) and (abs(kick_bx - goal_center_x) > 180.0)
    cam_track.append({
        "t": round(t_k, 3),
        "x": kx_clamped,
        "y": ky_clamped,
        "zoom": round(user_zoom, 2),
        "ease": "ease_in_out",
        **({"pin_camera": True} if (is_side_view or is_wide_front_shot) else {}),
    })

    impact_zoom = (
        impact_zoom_side
        if (is_side_view and impact_zoom_side is not None)
        else round(user_zoom + float(_open_play_cam.get("impact_zoom_boost", 0.05)), 2)
    )

    # 1b. Side-View Distanzschuss: Früher Lead-In-Schwenk zum Tor VOR dem Einschlag!
    if is_side_view and t_early_side_arrive is not None and t_early_side_arrive < t_g - 0.05:
        ea_cx, ea_cy = clamp_camera_center_to_canvas(
            impact_cam_x, impact_cam_y, impact_zoom, aspect_ratio=aspect_ratio_val, canvas_w=canvas_w, canvas_h=canvas_h
        )
        cam_track.append({
            "t": round(t_early_side_arrive, 3),
            "x": ea_cx,
            "y": ea_cy,
            "zoom": round(impact_zoom, 2),
            "ease": "ease_in_out",
            "pin_camera": True,
        })

    # 2. Paket D: Dynamischer 3-Phasen-TV-Torjubel-Kameraschwenk
    #    (Impact Hold t_goal..t_goal+0.50s in side_view -> Smooth Pan/Zoom -> Aktives Mitziehen)
    #    Nach t_goal strikt dem echten Torschützen (goal_event["scoring_player"]) folgen!
    scoring_player_id = str((tl.get("goal_event") or {}).get("scoring_player") or shooter or "").strip()
    target_entity = f"player_{scoring_player_id}" if (is_goal and scoring_player_id) else "player_gk"
    _is_single_act_side_open_play = bool(
        is_side_view and is_goal and not getattr(playbook, "celebration_closeup", False)
    )
    celeb_kfs = build_celebration_camera_keyframes(
        t_goal=t_g,
        total_duration=total_duration,
        impact_cam_x=impact_cam_x,
        impact_cam_y=impact_cam_y,
        impact_zoom=impact_zoom,
        target_entity=target_entity,
        timeline=tl,
        aspect_ratio=aspect_ratio_val,
        is_side_view=is_side_view,
        user_zoom=user_zoom,
        celeb_run_dx=celeb_run_vec[0],
        celeb_run_dy=celeb_run_vec[1],
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        impact_hold_sec=1.25 if _is_single_act_side_open_play else side_impact_hold,
        pin_impact=is_side_view,
        keep_goal_framed=_is_single_act_side_open_play,
        max_celeb_zoom=1.32 if _is_single_act_side_open_play else None,
    )
    cam_track.extend(celeb_kfs)



def _build_camera_track_9_16(
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    state: PlayState,
    ctx: StepContext,
    finish_result: Optional[Dict[str, Any]],
    total_duration: float,
    is_goal: bool,
    shooter: Optional[str],
    celeb_run_vec: Tuple[float, float],
    *, user_zoom: float, is_side_view: bool, aspect_ratio_val: str, canvas_w: float, canvas_h: float, open_play_cam: Dict[str, Any],
) -> None:
    """Builds the dynamic 9:16 portrait camera track along play steps and goal review."""
    _open_play_cam = open_play_cam
    pitch = ctx.pitch
    project_root = ctx.project_root
    bg_ctx = ctx.bg_ctx
    from pipeline.playbook_helpers import (
        build_celebration_camera_keyframes,
        clamp_camera_center_to_canvas,
    )
    # Dynamisches Kamera-Tracking entlang der Spielzug-Stationen + Dead-Ball 3-Phasen-Abschlussregie
    cam_track = []
    t_k_val = float(finish_result.get("t_kick", 0.0)) if finish_result else None

    is_away_cam = bool(
        getattr(ctx, "is_away_goal", False)
        or getattr(pitch, "is_away", False)
        or (finish_result and finish_result.get("ball_tx", 0.0) > 1280.0)
    )
    gt = getattr(pitch, "goal_targets", {})
    lp = gt.get("left_post_goalline", {})
    rp = gt.get("right_post_goalline", {})
    if lp and rp and "x" in lp and "x" in rp:
        goal_x_side = (float(lp["x"]) + float(rp["x"])) / 2.0
        goal_y_side = (float(lp["y"]) + float(rp["y"])) / 2.0
    else:
        from pipeline.core.camera_3d import get_side_view_anchors

        _gc_side = get_side_view_anchors("away" if is_away_cam else "home")["goal_center"]
        goal_x_side = float(_gc_side["x"])
        goal_y_side = float(_gc_side["y"])

    goal_center_x = (
        float(pitch.goal_targets.get("goal_middle", {}).get("x", 1258.4))
        if hasattr(pitch, "goal_targets")
        else 1258.4
    )

    kick_bx_ref = float(finish_result.get("ball_sx", 1280.0)) if finish_result else 1280.0
    kick_by_ref = float(finish_result.get("ball_sy", 770.0)) if finish_result else 770.0
    is_portrait_cam = "9:16" in str(aspect_ratio_val)


    buildup_info = _resolve_ball_first_buildup_origin(
        tl, playbook, steps, state, ctx, t_k_val, user_zoom, is_side_view, is_portrait_cam, kick_bx_ref, kick_by_ref
    )
    pass_origin_x = buildup_info["pass_origin_x"]
    pass_origin_y = buildup_info["pass_origin_y"]
    buildup_zoom = buildup_info["buildup_zoom"]
    passer_spawn_x = buildup_info["passer_spawn_x"]

    def _compute_side_ball_first_cam(
        bx_v: float,
        by_v: float,
        z_v: float,
        look_x: float,
        look_y: float,
        margin_px: float = 125.0,
    ) -> Tuple[float, float]:
        r_half_s = (((canvas_h * (9.0 / 16.0)) if is_portrait_cam else canvas_w) / max(0.5, z_v)) / 2.0
        smart_cx, smart_cy = calculate_smart_camera_framing(
            ball_x=bx_v,
            ball_y=by_v,
            target_x=look_x,
            target_y=look_y,
            shooter_spawn_x=bx_v,
            shooter_spawn_y=by_v,
            zoom=z_v,
            bg_ctx=bg_ctx,
            cam_cfg=_open_play_cam,
            aspect_ratio=aspect_ratio_val,
            is_side_view=True,
        )
        # Ball/Passgeber MUSS mit Randpuffer im 9:16-Viewport bleiben — niemals Richtung Tor abschneiden!
        eff_margin = min(margin_px, max(45.0, r_half_s * 0.35))
        cam_x_v = float(smart_cx)
        if bx_v > cam_x_v + r_half_s - eff_margin:
            cam_x_v = bx_v + eff_margin - r_half_s
        elif bx_v < cam_x_v - r_half_s + eff_margin:
            cam_x_v = bx_v - eff_margin + r_half_s
        return clamp_camera_center_to_canvas(
            cam_x_v, smart_cy, z_v, aspect_ratio=aspect_ratio_val, canvas_w=canvas_w, canvas_h=canvas_h
        )

    def _compute_front_ball_first_cam(
        bx_v: float,
        z_v: float,
        by_v: Optional[float] = None,
        margin_px: float = 125.0,
    ) -> Tuple[float, float]:
        half_vis_w = (((canvas_h * (9.0 / 16.0)) if is_portrait_cam else canvas_w) / max(0.5, z_v)) / 2.0
        offset_ratio = float(_open_play_cam.get("front_ball_goal_offset_ratio", 0.50))
        front_mid_x = bx_v * (1.0 - offset_ratio) + goal_center_x * offset_ratio
        front_cam_x = front_mid_x
        if bx_v > front_cam_x + half_vis_w - margin_px:
            front_cam_x = bx_v + margin_px - half_vis_w
        elif bx_v < front_cam_x - half_vis_w + margin_px:
            front_cam_x = bx_v - margin_px + half_vis_w
        ref_passer_x = pass_origin_x if pass_origin_x is not None else passer_spawn_x
        if ref_passer_x is not None and abs(bx_v - ref_passer_x) <= max(0.0, 2.0 * half_vis_w - 2.0 * margin_px):
            if ref_passer_x > goal_center_x:
                front_cam_x = max(ref_passer_x + 100.0 - half_vis_w, front_cam_x)
            else:
                front_cam_x = min(ref_passer_x - 100.0 + half_vis_w, front_cam_x)
        front_cam_x = max(half_vis_w, min(canvas_w - half_vis_w, front_cam_x))
        base_y = float(_open_play_cam.get("front_view_center_y", 685.0))
        if by_v is not None:
            # Vertikales Tracking in front_view weich mit der aktuellen Ball-/Akteurs-ground_y
            # mitführen (clamped auf den sichtbaren Rasenbereich 685..1120 + Canvas-Grenzen).
            raw_y = base_y + (float(by_v) - base_y) * 0.72
            raw_y = max(base_y, min(1120.0, raw_y))
            front_cam_x, front_cam_y = clamp_camera_center_to_canvas(
                front_cam_x,
                raw_y,
                z_v,
                aspect_ratio=aspect_ratio_val,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
            )
        else:
            front_cam_y = base_y
        return round(front_cam_x, 1), round(front_cam_y, 1)


    _build_buildup_camera_keyframes(
        cam_track, buildup_info,
        is_side_view=is_side_view, is_portrait_cam=is_portrait_cam, is_away_cam=is_away_cam,
        aspect_ratio_val=aspect_ratio_val,
        goal_x_side=goal_x_side, goal_y_side=goal_y_side, goal_center_x=goal_center_x,
        kick_bx_ref=kick_bx_ref, kick_by_ref=kick_by_ref, user_zoom=user_zoom,
        canvas_w=canvas_w, canvas_h=canvas_h, t_k_val=t_k_val,
        compute_side_ball_first_cam=_compute_side_ball_first_cam,
        compute_front_ball_first_cam=_compute_front_ball_first_cam,
        clamp_camera_center_to_canvas=clamp_camera_center_to_canvas,
    )

    if finish_result:
        _build_finish_camera_keyframes(
            cam_track, tl, playbook, ctx, finish_result, total_duration, is_goal, shooter, celeb_run_vec, buildup_info,
            user_zoom=user_zoom, is_side_view=is_side_view, is_portrait_cam=is_portrait_cam, is_away_cam=is_away_cam,
            aspect_ratio_val=aspect_ratio_val, goal_x_side=goal_x_side, goal_y_side=goal_y_side,
            goal_center_x=goal_center_x, kick_bx_ref=kick_bx_ref, kick_by_ref=kick_by_ref,
            canvas_w=canvas_w, canvas_h=canvas_h, open_play_cam=_open_play_cam,
            clamp_camera_center_to_canvas=clamp_camera_center_to_canvas,
            build_celebration_camera_keyframes=build_celebration_camera_keyframes,
        )

    if cam_track:
        # Duplikate bei gleichem t entfernen
        unique_cam = []
        seen_t = set()
        for kf in cam_track:
            t_val = kf["t"]
            if t_val not in seen_t:
                seen_t.add(t_val)
                unique_cam.append(kf)
        unique_cam.sort(key=lambda k: k["t"])
        tl["camera_track"] = unique_cam
        tl["compensate_target_depth"] = True


def _build_sequence_camera_track(
    tl: Dict[str, Any],
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    state: PlayState,
    ctx: StepContext,
    finish_result: Optional[Dict[str, Any]],
    total_duration: float,
    is_goal: bool,
    shooter: Optional[str],
    celeb_run_vec: Tuple[float, float],
) -> None:
    """Configures camera mode/zoom and dispatches to 16:9, static, or dynamic 9:16 track builders."""
    project_root = ctx.project_root
    view_id_str = ctx.view_id_str
    bg_ctx = ctx.bg_ctx
    # Kamera-Regie (Dynamisches 9:16 Framing)
    is_side_view = ("side" in str(view_id_str).lower())
    timing_cfg = load_open_play_timing(project_root)
    _open_play_cam = timing_cfg.get("camera", {})

    if is_side_view:
        def_zoom = float(_open_play_cam.get("default_zoom_side_view_9_16", 1.15))
    else:
        def_zoom = float(_open_play_cam.get("default_zoom_9_16", 1.15))

    raw_zoom = getattr(playbook, "zoom_strength", None)
    if raw_zoom is not None and float(raw_zoom) > 0.0:
        user_zoom = float(raw_zoom)
        if abs(user_zoom - 1.25) < 0.01 or abs(user_zoom - 1.70) < 0.01 or abs(user_zoom - 1.75) < 0.01:
            user_zoom = def_zoom
    else:
        user_zoom = def_zoom

    cam_mode = getattr(playbook, "camera_mode", "dynamic").lower()
    tl["camera_mode"] = cam_mode

    aspect_ratio_val = getattr(playbook, "aspect_ratio", "9:16")
    canvas_w = float((bg_ctx.get("canvas") or {}).get("w", 2560.0))
    canvas_h = float((bg_ctx.get("canvas") or {}).get("h", 1440.0))


    if aspect_ratio_val == "16:9":
        _build_camera_track_16_9(
            tl, finish_result, total_duration, is_goal, shooter,
            cam_mode, is_side_view, celeb_run_vec, canvas_w, canvas_h,
        )
    elif cam_mode == "static":
        tl["compensate_target_depth"] = False
        tl["camera_track"] = [
            {"t": 0.0, "x": 1280.0, "y": 720.0, "zoom": round(user_zoom, 2), "ease": "linear"},
            {"t": round(total_duration, 2), "x": 1280.0, "y": 720.0, "zoom": round(user_zoom, 2), "ease": "linear"},
        ]
    else:
        _build_camera_track_9_16(
            tl, playbook, steps, state, ctx, finish_result,
            total_duration, is_goal, shooter, celeb_run_vec,
            user_zoom=user_zoom, is_side_view=is_side_view,
            aspect_ratio_val=aspect_ratio_val, canvas_w=canvas_w, canvas_h=canvas_h,
            open_play_cam=_open_play_cam,
        )


def execute_play_sequence(
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    pitch: Pitch,
    view_id_str: str,
    bg_ctx: Dict[str, Any]
) -> Dict[str, Any]:
    """Führt eine Kette beliebiger PlaySteps chronologisch aus und baut die vollständige Timeline."""
    # Option A: Falls player_tracks übergeben wurden, in lückenlose Step-Kette konvertieren
    tracks_data = getattr(playbook, "player_tracks", None)
    if tracks_data and len(tracks_data) > 0:
        steps = convert_player_tracks_to_steps(tracks_data, pitch)

    paths_cfg = bg_ctx.get("paths_cfg", {})
    project_root = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent.parent.parent))

    is_front = ("front" in view_id_str or "goal_view" in view_id_str or "goal_review" in view_id_str)
    is_away_goal = bool(
        "away_goal" in str(playbook.view)
        or getattr(playbook, "is_away", False)
        or getattr(playbook, "is_away_goal", False)
        or getattr(playbook, "goal_side", "") == "away"
        or getattr(pitch, "is_away", False)
        or getattr(pitch, "goal_side", "") == "away"
        or (bg_ctx and bg_ctx.get("goal_side") == "away")
    )
    direction = 1.0 if (not is_front and is_away_goal) else -1.0

    ctx = StepContext(
        project_root=project_root,
        pitch=pitch,
        bg_ctx=bg_ctx,
        view_id_str=view_id_str,
        is_front=is_front,
        is_away_goal=is_away_goal,
        direction=direction,
        fps=30.0,
        playbook=playbook
    )

    preflight_warnings = prepare_tackle_handoffs(steps, pitch, playbook)
    state = PlayState(ctx=ctx)


    bound_ball_actor, initial_ball_spawn_pos = _init_ball_spawn_from_track(
        playbook, steps, tracks_data, state, ctx
    )
    finish_result, step_start_times = _dispatch_sequence_steps(
        playbook, steps, state, ctx
    )

    total_duration = max(6.0, state.current_time + 1.0)
    if bound_ball_actor and bound_ball_actor not in state.entity_actions:
        state.schedule_actor_action(
            actor=bound_ball_actor,
            action_id="idle",
            t_start=0.0,
            dur=total_duration,
            start_pos=initial_ball_spawn_pos,
            target_pos=initial_ball_spawn_pos,
            loop=True,
        )
    if finish_result and finish_result.get("is_goal"):
        t_g_clip = float(finish_result.get("t_goal", 1.8))
        # Genügend Luft für kompletten Torjubel-Sprint + mindestens 1.2s sichtbares raise_arms (~6.5-7.0s)
        total_duration = round(max(6.8, total_duration, t_g_clip + 5.0), 2)
    elif finish_result and not finish_result.get("is_goal"):
        t_ng_evt = float(finish_result.get("t_goal", finish_result.get("t_kick", 1.0) + 0.5))
        # Knackiger Auslauf nach Nicht-Tor (~2.2s für PARADE!/GEBLOCKT!-Banner, kein 3s-Freeze-Tail!)
        total_duration = round(max(2.6, min(total_duration, t_ng_evt + 2.2)), 2)
    tl = init_base_timeline(playbook, total_duration, view_id_str)
    audio_obj = getattr(playbook, "audio", None)
    if audio_obj:
        tl["audio_settings"] = audio_obj.model_dump() if hasattr(audio_obj, "model_dump") else (audio_obj.dict() if hasattr(audio_obj, "dict") else dict(audio_obj))
    else:
        tl["audio_settings"] = {
            "enabled": getattr(playbook, "audio_enabled", True),
            "ambient_volume": getattr(playbook, "ambient_volume", 0.22),
            "sfx_volume": getattr(playbook, "sfx_volume", 0.8),
            "is_muted": False
        }
    tl["duration_sec"] = total_duration
    tl["render"]["duration_sec"] = total_duration

    # Schiedsrichter hinzufügen
    resolve_referees(timeline=tl, pitch=pitch, view_id=view_id_str, bg_ctx=bg_ctx, total_duration=total_duration)

    is_goal = finish_result.get("is_goal", False) if finish_result else False
    shooter = finish_result.get("shooter") if finish_result else None


    total_duration, celeb_run_vec = _assemble_actor_timelines(
        tl, playbook, steps, tracks_data, state, ctx,
        finish_result, total_duration, is_goal, shooter,
    )
    _attach_finish_ball_props(
        tl, playbook, steps, state, ctx,
        finish_result, total_duration, is_goal, step_start_times, preflight_warnings,
    )
    _apply_pro_defense_directives(
        tl, playbook, state, ctx, total_duration, is_goal, finish_result,
        shooter=shooter,
        step_start_times=step_start_times,
    )
    _apply_defense_model(
        tl, playbook, steps, state, ctx, total_duration, is_goal, finish_result,
    )
    if (tl.get("goal_event") or {}).get("outcome") == "foul":
        total_duration = float(tl.get("duration_sec") or total_duration)
        is_goal = False
    _apply_free_kick_deadball_handling(
        tl, playbook, steps, state, ctx, total_duration, finish_result,
    )
    _build_sequence_camera_track(
        tl, playbook, steps, state, ctx,
        finish_result, total_duration, is_goal, shooter, celeb_run_vec,
    )

    # Keeper & Ball End-of-Clip Guard: celebration extensions can push `total_duration` past
    # the initial GK freeze / net-rest end (e.g. 9.035s vs 10.04s). Extend the final freeze
    # segment with constant (x, y) so neither GK nor ball pops out before clip end.
    for _ent_gk in tl.get("entities", []):
        if str(_ent_gk.get("entity_id") or "").lower() == "player_gk":
            _gk_acts = _ent_gk.get("actions") or []
            if _gk_acts:
                _gk_end = float(_ent_gk.get("t_offset", 0.0) or 0.0) + sum(
                    float(a.get("duration_sec", 0.0) or 0.0) for a in _gk_acts
                )
                if _gk_end < total_duration - 0.02:
                    _pad = round(total_duration - _gk_end, 3)
                    _last_a = _gk_acts[-1]
                    _new_dur = round(float(_last_a.get("duration_sec", 0.0) or 0.0) + _pad, 3)
                    _last_a["duration_sec"] = _new_dur
                    _lrts = _last_a.get("routes") or []
                    if _lrts:
                        _lrts.append({"t": _new_dur, "x": _lrts[-1].get("x", 0.0), "y": _lrts[-1].get("y", 0.0)})
            break
    _is_gk_catch_clip = bool(
        (not is_goal)
        and (
            str(getattr(playbook, "outcome", "") or "").lower() in ("gk_catch", "saved")
            or str(getattr(playbook, "gk_behavior", "") or "").lower() in ("catch", "claim_cross")
            or any(
                str(getattr(s, "outcome", "") or "").lower() in ("gk_catch", "saved")
                or str(getattr(s, "gk_behavior", "") or "").lower() in ("catch", "claim_cross")
                for s in steps
            )
        )
    )
    if not _is_gk_catch_clip:
        for _pr_b in tl.get("props", []):
            if _pr_b.get("prop_entity_id") == "ball":
                _mt_b = _pr_b.get("mode_timeline") or []
                if _mt_b and float(_mt_b[-1].get("t_end", 0.0) or 0.0) < total_duration - 0.02:
                    _last_b = _mt_b[-1]
                    _last_b["t_end"] = round(total_duration, 3)
                    _bpos = (_last_b.get("anim") or {}).get("pos") or []
                    if _bpos:
                        _rel_end = round(total_duration - float(_last_b.get("t_start", 0.0) or 0.0), 3)
                        _tail_pt = dict(_bpos[-1])
                        _tail_pt["t"] = _rel_end
                        _bpos.append(_tail_pt)
                break

    # Post-Catch Idle Cleanup: sobald der Ball sicher beim Keeper liegt (outcome == "gk_catch" / "saved"),
    # wechseln stationäre Verteidiger sauber in `idle` statt am Platz im `jog`-Loop zu hängen.
    if isinstance(finish_result, dict) and finish_result.get("outcome") == "gk_catch" and finish_result.get("t_goal"):
        _t_save_idle = float(finish_result["t_goal"])
        for _ent_i in tl.get("entities", []):
            if not isinstance(_ent_i, dict) or _ent_i.get("is_wall"):
                continue
            _eid_i = str(_ent_i.get("entity_id") or "").lower()
            if _eid_i == "player_gk" or "wall" in _eid_i or str(_ent_i.get("role") or "").lower() == "gk":
                continue
            _t_c = float(_ent_i.get("t_offset", 0.0) or 0.0)
            for _a_i in _ent_i.get("actions") or []:
                _d_i = float(_a_i.get("duration_sec", 0.0) or 0.0)
                _aid_i = str(_a_i.get("action_id") or "").lower()
                if _aid_i in ("jog", "fast_run", "run") and (_t_c >= _t_save_idle + 0.05 or _t_c + _d_i > _t_save_idle + 0.25):
                    _rts_i = _a_i.get("routes") or []
                    _dx_i = float(_rts_i[-1].get("x", 0.0)) if _rts_i else 0.0
                    _dy_i = float(_rts_i[-1].get("y", 0.0)) if _rts_i else 0.0
                    if math.hypot(_dx_i, _dy_i) < 18.0:
                        _a_i["action_id"] = "idle"
                        _a_i["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(_d_i, 3), "x": 0.0, "y": 0.0}]
                _t_c += _d_i

    # Global Face-the-Ball SSOT pass with hysteresis for all stationary waiting idle segments
    _global_ball_kfs: List[Dict[str, float]] = []
    for _pr in tl.get("props", []):
        if _pr.get("prop_entity_id") == "ball":
            for _seg in (_pr.get("mode_timeline") or []):
                _t0 = float(_seg.get("t_start", 0.0))
                for _kp in ((_seg.get("anim") or {}).get("pos") or []):
                    _ball_gy = _kp.get("ground_y")
                    _global_ball_kfs.append({
                        "t": round(_t0 + float(_kp.get("t", 0.0)), 4),
                        "x": float(_kp["x"]),
                        "y": float(_ball_gy if _ball_gy is not None else _kp["y"]),
                    })
            break
    if _global_ball_kfs:
        _global_ball_kfs.sort(key=lambda k: k["t"])
        apply_face_the_ball_to_idle_actions(
            tl.get("entities", []),
            _global_ball_kfs,
            camera_view=view_id_str,
            use_eight_way=is_eight_way_active(ctx),
        )
        # Re-smooth defender_matchup entities in case Face-the-Ball rotated a post-goal idle >= 90 deg
        from pipeline.resolvers.ambient_actors import _smooth_ambient_action_views
        for _m_ent in tl.get("entities", []):
            if isinstance(_m_ent, dict) and _m_ent.get("is_defender_matchup") and len(_m_ent.get("actions") or []) >= 2:
                _m_ent["actions"] = _smooth_ambient_action_views(_m_ent["actions"], allow_split=True)

    tl["playbook"] = playbook.model_dump() if hasattr(playbook, "model_dump") else (playbook if isinstance(playbook, dict) else getattr(playbook, "__dict__", {}))
    from pipeline.core.action_hubs import insert_hub_bridges_into_timeline
    return insert_hub_bridges_into_timeline(tl)

