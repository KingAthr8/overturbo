"""Layer 2: Tackle and duel handoff step resolvers."""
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
from pipeline.physics.ball_physics import (
    get_ball_scale,
    get_action_view_offset,
    get_visible_ball_diameter_px,
)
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

def prepare_tackle_handoffs(
    steps: List[PlayStep],
    pitch: Pitch,
    playbook: OpenPlayPlaybook,
    min_distance_m: float = 1.2,
) -> List[str]:
    """Keep a distinct counter recipient clear of the tackle contact point."""
    warnings: List[str] = []
    possession_types = {"carry", "skill", "pass", "flank", "finish", "clearance_fail"}

    def to_logical(pos: Any, fallback: Tuple[float, float]) -> Tuple[float, float]:
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            return pitch.screen_to_logical(float(pos["x"]), float(pos["y"]))
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            x, y = float(pos[0]), float(pos[1])
            if abs(x) <= 60.0 and abs(y) <= 40.0:
                return x, y
            return pitch.screen_to_logical(x, y)
        return fallback

    for index, tackle in enumerate(steps):
        if tackle.step_type != "tackle":
            continue

        tackler = resolve_actor_id(tackle.actor, playbook, default_role="defender")
        contact_pos = tackle.target_pos or tackle.start_pos
        contact_screen = resolve_pos_to_screen(contact_pos, pitch)
        contact_world = to_logical(contact_pos, pitch.screen_to_logical(*contact_screen))

        for candidate in steps[index + 1:]:
            if candidate.step_type not in possession_types:
                continue

            recipient = resolve_actor_id(candidate.actor, playbook, default_role="striker")
            position_field = "start_pos"
            raw_position = candidate.start_pos

            if candidate.step_type in ("pass", "flank") and recipient == tackler:
                receiver = candidate.secondary_actor
                if not receiver or resolve_actor_id(receiver, playbook) == tackler:
                    continue
                recipient = resolve_actor_id(receiver, playbook)
                position_field = "receiver_start_pos"
                raw_position = candidate.receiver_start_pos

            if recipient == tackler:
                continue

            if raw_position is None:
                raw_position = {"x": contact_screen[0], "y": contact_screen[1]}
            receiver_screen = resolve_pos_to_screen(raw_position, pitch, contact_screen)
            receiver_world = to_logical(raw_position, pitch.screen_to_logical(*receiver_screen))
            dx = float(receiver_world[0] - contact_world[0])
            dy = float(receiver_world[1] - contact_world[1])
            distance = math.hypot(dx, dy)

            if distance < min_distance_m:
                target_screen = resolve_pos_to_screen(candidate.target_pos, pitch, receiver_screen)
                target_world = to_logical(candidate.target_pos, pitch.screen_to_logical(*target_screen))
                move_x = float(target_world[0] - receiver_world[0])
                move_y = float(target_world[1] - receiver_world[1])
                move_len = math.hypot(move_x, move_y)
                if move_len < 1e-6:
                    move_x, move_y, move_len = dx, dy, distance
                if move_len < 1e-6:
                    move_x, move_y, move_len = 1.0, 0.0, 1.0
                corrected_world = (
                    float(contact_world[0]) + move_x / move_len * min_distance_m,
                    float(contact_world[1]) + move_y / move_len * min_distance_m,
                )
                if (
                    isinstance(raw_position, (list, tuple))
                    and len(raw_position) >= 2
                    and abs(float(raw_position[0])) <= 60.0
                    and abs(float(raw_position[1])) <= 40.0
                ):
                    corrected_position: Any = [round(corrected_world[0], 2), round(corrected_world[1], 2)]
                else:
                    corrected_screen = pitch.logical_to_screen(*corrected_world)
                    corrected_position = {"x": round(corrected_screen[0], 2), "y": round(corrected_screen[1], 2)}
                setattr(candidate, position_field, corrected_position)
                warnings.append(
                    f"Ballübergabe nach Tackle zu {recipient} wurde auf mindestens "
                    f"{min_distance_m:.1f} m Abstand gesetzt."
                )
            break

    return warnings


def resolve_tackle_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Resolve a tackle contact, then hold the possession handoff until recovery."""
    winner = resolve_actor_id(step.actor, ctx.playbook, default_role="striker")
    raw_loser = step.secondary_actor or state.bound_ball_actor or state.ball_carrier
    loser = resolve_actor_id(raw_loser, ctx.playbook, default_role="defender")
    if loser == winner and state.bound_ball_actor and state.bound_ball_actor != winner:
        loser = state.bound_ball_actor
    t_start = state.current_time
    v_beh = getattr(step, "victim_behavior", "ground_freeze") or "ground_freeze"
    state.victim_behaviors[loser] = v_beh
    state.tackle_opponents.append((winner, loser))

    # Den Kontaktpunkt beim Ballführer lassen und den Tackler seitlich versetzen.
    tackle_pos = resolve_pos_to_screen(step.target_pos or step.start_pos, ctx.pitch, state.ball_pos)
    loser_start = state.entity_positions.get(loser)
    if loser_start is None:
        tackle_lx, tackle_ly = ctx.pitch.screen_to_logical(*tackle_pos)
        loser_start = ctx.pitch.logical_to_screen(
            tackle_lx - ctx.direction * 2.0,
            tackle_ly,
        )
        if state.ball_carrier == loser and state.ball_pos is not None:
            loser_start = state.ball_pos
    loser_lx, loser_ly = ctx.pitch.screen_to_logical(*loser_start)
    existing_winner_pos = state.entity_positions.get(winner)
    requested_winner_pos = (
        resolve_pos_to_screen(step.start_pos, ctx.pitch, tackle_pos)
        if step.start_pos is not None
        else existing_winner_pos
    )
    if requested_winner_pos is None:
        tackle_lx, tackle_ly = ctx.pitch.screen_to_logical(*tackle_pos)
        requested_winner_pos = ctx.pitch.logical_to_screen(
            tackle_lx - ctx.direction * 2.0,
            tackle_ly,
        )
    tackle_lx, tackle_ly = ctx.pitch.screen_to_logical(*tackle_pos)
    winner_lx, winner_ly = ctx.pitch.screen_to_logical(*requested_winner_pos)
    side_sign = 1.0 if winner_ly <= tackle_ly else -1.0
    if abs(winner_ly - tackle_ly) < 0.2:
        side_sign = 1.0 if ctx.direction >= 0 else -1.0
    contact_root = ctx.pitch.logical_to_screen(tackle_lx, tackle_ly + side_sign * 0.45)
    if existing_winner_pos is None and step.start_pos is None:
        contact_lx, contact_ly = ctx.pitch.screen_to_logical(*contact_root)
        requested_winner_pos = ctx.pitch.logical_to_screen(
            contact_lx - ctx.direction * 2.0,
            contact_ly,
        )
    from pipeline.playbook_helpers import get_action_duration
    from pipeline.core.action_library import get_action_metadata, get_action_render_trim

    tackle_style = getattr(step, "tackle_style", "stand") or "stand"
    if tackle_style == "stand":
        ball_side_sign = -side_sign
        tackle_action = (
            step.action_override
            if step.action_override in ("pass_l", "pass_r")
            else ("pass_l" if ball_side_sign > 0 else "pass_r")
        )
        _trim_start, _trim_end = get_action_render_trim(tackle_action)
        _pass_meta = get_action_metadata(tackle_action) or {}
        _sf = int(_trim_start) if _trim_start is not None else 8
        _raw_cf = _pass_meta.get("contact_frame")
        _cf = int(_raw_cf) if isinstance(_raw_cf, (int, float)) else (_sf + 7)
        if _cf <= _sf:
            _cf = _sf + 7
        frame_sequence = list(range(_sf, _cf + 1)) + list(range(_cf - 1, _sf, -1))
        tackle_action_dur = len(frame_sequence) / ctx.fps
        contact_offset = max(1, _cf - _sf) / ctx.fps
        recovery_sec = 0.35
    else:
        tackle_action = step.action_override or "slide_tackle"
        if tackle_action in ("slide_tackle_l", "slide_tackle_r"):
            tackle_action = "slide_tackle"
        _slide_meta = get_action_metadata(tackle_action) or {}
        _slide_trim_start, _ = get_action_render_trim(tackle_action)
        _slide_sf = int(_slide_trim_start) if _slide_trim_start is not None else 1
        _slide_cf = _slide_meta.get("contact_frame")
        frame_sequence = None
        contact_offset = (
            max(1, int(_slide_cf) - _slide_sf) / ctx.fps
            if isinstance(_slide_cf, (int, float)) and int(_slide_cf) > _slide_sf
            else 18.0 / ctx.fps
        )
        recovery_sec = 0.70
        tackle_action_dur = contact_offset + recovery_sec

    get_tackled_dur = get_action_duration("get_tackled", 49.0 / 30.0)
    winner_view = determine_step_view(
        step,
        contact_root[0] - requested_winner_pos[0],
        contact_root[1] - requested_winner_pos[1],
        ctx,
        current_view=state.entity_views.get(winner),
        default_front="CAM_back",
    )
    loser_view = "CAM_front" if ctx.is_front else rotate_cam_view("CAM_front", ctx.view_id_str)

    if tackle_style == "stand":
        winner_approach_dist = math.hypot(
            contact_root[0] - requested_winner_pos[0],
            contact_root[1] - requested_winner_pos[1],
        )
        loser_approach_dist = math.hypot(
            tackle_pos[0] - loser_start[0],
            tackle_pos[1] - loser_start[1],
        )
        approach_dur = round(
            max(
                7.0 / ctx.fps,
                winner_approach_dist / 250.0,
                loser_approach_dist / 250.0,
            ),
            3,
        )
        t_contact = round(t_start + approach_dur, 3)
        tackle_anim_start = round(t_contact - 7.0 / ctx.fps, 3)
        tackler_approach_dur = round(max(0.0, tackle_anim_start - t_start), 3)
        if tackler_approach_dur > 0.01:
            state.schedule_actor_action(
                actor=winner,
                action_id="fast_run",
                t_start=t_start,
                dur=tackler_approach_dur,
                start_pos=requested_winner_pos,
                target_pos=contact_root,
                view=winner_view,
                loop=True,
            )
        state.schedule_actor_action(
            actor=winner,
            action_id=tackle_action,
            t_start=tackle_anim_start,
            dur=tackle_action_dur,
            start_pos=contact_root,
            target_pos=contact_root,
            view=winner_view,
            loop=False,
            start_frame=8,
            frame_sequence=frame_sequence,
        )
    else:
        slide_start = (contact_root[0] - 40.0 * ctx.direction, contact_root[1])
        ball_lx, ball_ly = ctx.pitch.screen_to_logical(*tackle_pos)
        slide_ball_end = ctx.pitch.logical_to_screen(ball_lx + ctx.direction * 1.5, ball_ly)
        winner_approach_dist = math.hypot(
            contact_root[0] - requested_winner_pos[0],
            contact_root[1] - requested_winner_pos[1],
        )
        loser_approach_dist = math.hypot(
            tackle_pos[0] - loser_start[0],
            tackle_pos[1] - loser_start[1],
        )
        approach_dur = round(
            max(
                18.0 / ctx.fps,
                winner_approach_dist / 250.0,
                loser_approach_dist / 250.0,
            ),
            3,
        )
        t_contact = round(t_start + approach_dur, 3)
        slide_anim_start = round(t_contact - 18.0 / ctx.fps, 3)
        slide_approach_dur = round(max(0.0, slide_anim_start - t_start), 3)
        contact_offset = round(18.0 / ctx.fps, 3)
        tackle_action_dur = round(contact_offset + recovery_sec, 3)
        slide_routes = [
            {"t": 0.0, "x": 0.0, "y": 0.0},
            {
                "t": contact_offset,
                "x": round(contact_root[0] - slide_start[0], 2),
                "y": round(contact_root[1] - slide_start[1], 2),
            },
            {
                "t": tackle_action_dur,
                "x": round(slide_ball_end[0] - slide_start[0], 2),
                "y": round(slide_ball_end[1] - slide_start[1], 2),
            },
        ]
        if slide_approach_dur > 0.01:
            state.schedule_actor_action(
                actor=winner,
                action_id="fast_run",
                t_start=t_start,
                dur=slide_approach_dur,
                start_pos=requested_winner_pos,
                target_pos=slide_start,
                view=winner_view,
                loop=True,
            )
        state.schedule_actor_action(
            actor=winner,
            action_id=tackle_action,
            t_start=slide_anim_start,
            dur=tackle_action_dur,
            start_pos=slide_start,
            target_pos=slide_ball_end,
            view=winner_view,
            loop=False,
            routes=slide_routes,
        )

    t_recover = round(t_contact + recovery_sec, 3)
    ball_pre_contact_pos = loser_start
    initial_ball_pos = state.ball_pos
    if (
        loser not in state.entity_positions
        and initial_ball_pos is not None
        and math.hypot(initial_ball_pos[0] - loser_start[0], initial_ball_pos[1] - loser_start[1]) > 6.0
    ):
        ball_pre_contact_pos = initial_ball_pos
    loser_to_tackle = math.hypot(tackle_pos[0] - loser_start[0], tackle_pos[1] - loser_start[1])
    if loser_to_tackle > 6.0 and t_contact > t_start:
        state.schedule_actor_action(
            actor=loser,
            action_id="fast_run",
            t_start=t_start,
            dur=round(t_contact - t_start, 3),
            start_pos=loser_start,
            target_pos=tackle_pos,
            view=loser_view,
            loop=True,
        )
    elif t_contact > t_start:
        state.schedule_actor_action(
            actor=loser,
            action_id="idle",
            t_start=t_start,
            dur=round(t_contact - t_start, 3),
            start_pos=loser_start,
            target_pos=loser_start,
            view=loser_view,
            loop=True,
        )
    state.schedule_actor_action(
        actor=loser,
        action_id="get_tackled",
        t_start=t_contact,
        dur=get_tackled_dur,
        start_pos=tackle_pos,
        target_pos=tackle_pos,
        view=loser_view,
        loop=False
    )

    ball_end_pos = contact_root
    if tackle_style == "slide":
        ball_lx, ball_ly = ctx.pitch.screen_to_logical(*tackle_pos)
        ball_end_pos = ctx.pitch.logical_to_screen(ball_lx + ctx.direction * 1.5, ball_ly)

    def _lifted_y(gy: float) -> float:
        return round(float(gy) - 0.5 * get_visible_ball_diameter_px(float(gy), ctx.bg_ctx), 2)

    b_sc = get_step_ball_scale(tackle_pos[1], ctx)
    ball_pos_keys = [
        {"t": t_start, "x": ball_pre_contact_pos[0], "y": _lifted_y(ball_pre_contact_pos[1]), "ground_y": ball_pre_contact_pos[1]},
        {"t": t_contact, "x": tackle_pos[0], "y": _lifted_y(tackle_pos[1]), "ground_y": tackle_pos[1]},
        {"t": t_recover, "x": ball_end_pos[0], "y": _lifted_y(ball_end_pos[1]), "ground_y": ball_end_pos[1]},
    ]
    ball_scale_keys = [
        {"t": t_start, "s": b_sc},
        {"t": t_contact, "s": b_sc},
        {"t": t_recover, "s": get_step_ball_scale(ball_end_pos[1], ctx)},
    ]
    ref_bx = float(state.ball_pos[0]) if state.ball_pos is not None else float(ball_pre_contact_pos[0])
    dx_tackle = tackle_pos[0] - ref_bx
    tackle_rot_dir = -1.0 if dx_tackle < -5.0 else 1.0
    ball_rot_keys = [
        {"t": t_start, "r": 0.0},
        {"t": t_contact, "r": round(tackle_rot_dir * 90.0, 1)},
        {"t": t_recover, "r": round(tackle_rot_dir * 450.0, 1) if tackle_style == "slide" else round(tackle_rot_dir * 90.0, 1)},
    ]
    state.add_ball_segment(t_start, t_recover, ball_pos_keys, ball_scale_keys, ball_rot_keys)

    next_actor = None
    if next_step is not None:
        next_actor = resolve_actor_id(
            getattr(next_step, "actor", None) or state.ball_carrier,
            ctx.playbook,
            default_role="striker",
        )

    explicit_pass = (
        next_step is not None
        and str(getattr(next_step, "step_type", "") or "").lower() in ("pass", "flank")
    )
    can_auto_ground_pass = (
        next_step is not None
        and next_actor != winner
        and not explicit_pass
        and str(getattr(next_step, "step_type", "") or "").lower() in ("carry", "receive", "finish", "lob_finish")
    )

    if can_auto_ground_pass:
        next_start = state.entity_positions.get(next_actor)
        if getattr(next_step, "start_pos", None) is not None:
            next_start = resolve_pos_to_screen(next_step.start_pos, ctx.pitch, next_start or ball_end_pos)
        if next_start is None:
            next_start = ball_end_pos

        pass_distance = math.hypot(next_start[0] - ball_end_pos[0], next_start[1] - ball_end_pos[1])
        pass_dur = round(max(0.30, min(0.90, pass_distance / 420.0)), 3)
        t_arrive = round(t_recover + pass_dur, 3)

        pass_action = "pass_r" if next_start[0] >= ball_end_pos[0] else "pass_l"
        state.schedule_actor_action(
            actor=winner,
            action_id=pass_action,
            t_start=t_recover,
            dur=pass_dur,
            start_pos=ball_end_pos,
            target_pos=ball_end_pos,
            view=winner_view,
            loop=False,
        )

        pass_pos_keys = [
            {"t": t_recover, "x": ball_end_pos[0], "y": _lifted_y(ball_end_pos[1]), "ground_y": ball_end_pos[1]},
            {"t": t_arrive, "x": next_start[0], "y": _lifted_y(next_start[1]), "ground_y": next_start[1]},
        ]
        pass_scale_keys = [
            {"t": t_recover, "s": get_step_ball_scale(ball_end_pos[1], ctx)},
            {"t": t_arrive, "s": get_step_ball_scale(next_start[1], ctx)},
        ]
        pass_rot_keys = [
            {"t": t_recover, "r": 0.0},
            {"t": t_arrive, "r": 540.0 if next_start[0] >= ball_end_pos[0] else -540.0},
        ]
        state.add_ball_segment(t_recover, t_arrive, pass_pos_keys, pass_scale_keys, pass_rot_keys)
        if state.mode_timeline:
            ground_pass_segment = state.mode_timeline[-1]
            ground_pass_segment["pass_type"] = "ground"
            ground_pass_segment["z"] = 0.0
        state.current_time = t_arrive
        state.ball_pos = next_start
        state.ball_carrier = next_actor
    else:
        state.current_time = t_recover
        state.ball_pos = ball_end_pos
        state.ball_carrier = None if step.outcome == "loose" else winner

