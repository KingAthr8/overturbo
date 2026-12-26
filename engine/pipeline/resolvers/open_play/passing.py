"""Layer 2: Passing and reception step resolvers."""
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
from pipeline.resolvers.open_play.dribble_and_turn import resolve_turn_transition, generate_turn_ball_keys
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


def _rebound_ball_position_at_time(state: PlayState, t: float) -> Optional[Tuple[float, float]]:
    if not getattr(state, "is_rebound_sequence", False):
        return None
    if not state.mode_timeline:
        return None
    segment = state.mode_timeline[-1]
    if (
        segment.get("prop_mode_id") != "ball_still"
        or abs(float(segment.get("t_end", 0.0)) - float(t)) > 0.01
    ):
        return None
    pos_keys = (segment.get("anim") or {}).get("pos") or []
    if not pos_keys:
        return None
    last = pos_keys[-1]
    return float(last["x"]), float(last["y"])


def resolve_pass_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Pass / Flanke / Steilpass von Passer zu Receiver mit optionalem Körperdrehungs-Übergang
    (turn_to_run_l/r von Frame 10 bis 35) und SSOT Contact-Anchor Timing.
    """
    passer = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="passer")
    receiver = resolve_actor_id(step.secondary_actor, ctx.playbook, default_role="striker")
    t_start = state.current_time

    passer_cur_pos = state.entity_positions.get(passer)
    default_pass_start = passer_cur_pos if passer_cur_pos is not None else state.ball_pos
    user_start = resolve_pos_to_screen(step.start_pos, ctx.pitch, default_pass_start)
    if not step.start_pos or (passer_cur_pos is not None and (step.actor == state.ball_carrier or math.hypot(user_start[0] - passer_cur_pos[0], user_start[1] - passer_cur_pos[1]) < 60.0)):
        pass_start_pos = default_pass_start
    elif state.mode_timeline and state.ball_pos and passer_cur_pos is None and (step.actor == state.ball_carrier or math.hypot(user_start[0] - state.ball_pos[0], user_start[1] - state.ball_pos[1]) < 60.0):
        pass_start_pos = state.ball_pos
    else:
        pass_start_pos = user_start

    rebound_ball_start = _rebound_ball_position_at_time(state, t_start)
    if rebound_ball_start is not None:
        state.ball_pos = rebound_ball_start

    # Wenn der Passgeber bereits einen eröffnenden Lauf absolviert hat bevor der erste
    # Ball-Segment-Eintrag entstand (z.B. `run` -> `pass` im Doppelpass), startet der Pass
    # erst bei Ankunft des Passgebers (`entity_end_times[passer]`) statt bei t=0.0!
    passer_ready_t = round(float(state.entity_end_times.get(passer, 0.0)), 3)
    if (not state.mode_timeline) and passer_ready_t > float(t_start) + 1e-3:
        lead_start_pos = state.entity_spawns.get(passer, pass_start_pos)
        lead_end_pos = pass_start_pos
        lead_dist = math.hypot(lead_end_pos[0] - lead_start_pos[0], lead_end_pos[1] - lead_start_pos[1])
        lead_steps = max(2, min(20, int(round(passer_ready_t * 10.0))))
        lead_pos = []
        lead_scale = []
        lead_rot = []
        lead_dir = -1.0 if (lead_end_pos[0] - lead_start_pos[0]) < -5.0 else 1.0
        for _li in range(lead_steps + 1):
            _lp = float(_li) / float(lead_steps)
            _lt = round(_lp * passer_ready_t, 4)
            _lx = lead_start_pos[0] + _lp * (lead_end_pos[0] - lead_start_pos[0])
            _ly = lead_start_pos[1] + _lp * (lead_end_pos[1] - lead_start_pos[1])
            lead_pos.append({"t": _lt, "x": round(_lx, 2), "y": round(_ly, 2), "ground_y": round(_ly, 2)})
            lead_scale.append({"t": _lt, "s": round(get_step_ball_scale(_ly, ctx), 3)})
            lead_rot.append({"t": _lt, "r": round(lead_dir * _lp * (lead_dist / 0.7), 1) if lead_dist > 2.0 else 0.0})
        state.add_ball_segment(0.0, passer_ready_t, lead_pos, lead_scale, lead_rot, prop_mode_id="ball_still")
        state.ball_pos = lead_end_pos
        state.ball_carrier = passer
        t_start = passer_ready_t
        state.current_time = passer_ready_t

    # Kompakterer Flanken-/Passgeber-Spawn in side_view (nur beim initialen stehenden Start-Pass,
    # niemals mitten in einer Kette nach einem Carry!):
    # Flanken bleiben auf <= 28 m geclampt; Konter-/Steckpässe dürfen bis 48 m vor dem Tor starten!
    if (
        not ctx.is_front
        and not state.mode_timeline
        and passer_cur_pos is None
        and hasattr(ctx.pitch, "screen_to_logical")
        and hasattr(ctx.pitch, "logical_to_screen")
    ):
        try:
            _ps_lx, _ps_ly = ctx.pitch.screen_to_logical(float(pass_start_pos[0]), float(pass_start_pos[1]))
            _goal_lx = 52.5 if ctx.is_away_goal else -52.5
            _dir_to_goal = 1.0 if _goal_lx > 0 else -1.0
            _dist_to_goal = abs(_goal_lx - _ps_lx)
            _is_initial_flank = (step.step_type == "flank" or (step.pass_style or "") == "cross")
            _max_start_dist_m = 28.0 if _is_initial_flank else 48.0
            if _dist_to_goal > _max_start_dist_m:
                _clamped_lx = _goal_lx - _dir_to_goal * _max_start_dist_m
                pass_start_pos = ctx.pitch.logical_to_screen(_clamped_lx, _ps_ly)
        except Exception:
            pass

    pass_target_pos = resolve_pos_to_screen(step.target_pos, ctx.pitch, (pass_start_pos[0] + 180.0, pass_start_pos[1]))
    style = step.pass_style or "flat"
    if style in ("through_ball", "square_pass", "cutback") and hasattr(ctx.pitch, "screen_to_logical"):
        try:
            _plx, _ply = ctx.pitch.screen_to_logical(float(pass_target_pos[0]), float(pass_target_pos[1]))
            _gx = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            _dir = 1.0 if _gx > 0 else -1.0
            if abs(_gx - _plx) < 8.0 and abs(_ply) <= 14.0:
                _plx = _gx - _dir * 8.0
                pass_target_pos = ctx.pitch.logical_to_screen(_plx, _ply)
        except Exception:
            pass

    # 🚀 Lead Target (Vorhaltepunkt) Berechnung für Schnittstellenpass (through_ball) / Querpass (square_pass) / Cutback
    # Nur berechnen, wenn explizit gewünscht (use_lead_target) oder kein festes Ziel (target_pos) vorgegeben ist.
    # Bei expliziten Koordinaten (z.B. aus Opta/StatsBomb-Daten) bleibt target_pos als SSOT erhalten,
    # damit der Schusspunkt über alle 8-Kamera-Perspektiven (Front-View, Side-View, etc.) absolut identisch ist!
    if style in ("through_ball", "square_pass", "cutback") and (getattr(step, "use_lead_target", False) or not step.target_pos):
        rec_known_pos = (
            resolve_pos_to_screen(step.receiver_start_pos, ctx.pitch, pass_target_pos)
            if step.receiver_start_pos
            else state.entity_positions.get(receiver)
        )
        if rec_known_pos is not None:
            rdx = pass_target_pos[0] - rec_known_pos[0]
            rdy = pass_target_pos[1] - rec_known_pos[1]
            rdist = math.hypot(rdx, rdy)
            if rdist > 15.0:
                dir_x = rdx / rdist
                dir_y = rdy / rdist
            else:
                is_away = bool(getattr(ctx, "is_away_goal", False) or getattr(ctx.pitch, "is_away", False))
                dir_x = (1.0 if is_away else -1.0) if not ctx.is_front else 0.0
                dir_y = 0.0 if not ctx.is_front else -1.0

            fast_sprint_speed = 195.0
            rec_vel = (dir_x * fast_sprint_speed, dir_y * fast_sprint_speed)
            pass_speed_approx = 420.0
            min_dur = float(step.flight_dur or 0.65)
            ltx, lty, _ = compute_lead_pass_target(
                receiver_start=rec_known_pos,
                receiver_vel_vec=rec_vel,
                ball_start=pass_start_pos,
                pass_speed_px_s=pass_speed_approx,
                min_flight_dur=min_dur,
                max_flight_dur=1.8,
            )
            pass_target_pos = (ltx, lty)
    pass_dist = math.hypot(pass_target_pos[0] - pass_start_pos[0], pass_target_pos[1] - pass_start_pos[1])
    dx_p = pass_target_pos[0] - pass_start_pos[0]
    dy_p = pass_target_pos[1] - pass_start_pos[1]
    is_flank_step = (step.step_type == "flank" or style == "cross")
    p_sc_passer = get_player_scale(pass_start_pos[1], ctx.bg_ctx)

    if is_flank_step:
        flight_dur = float(step.flight_dur or 1.20)
        # Bogenhöhe / Scheitelpunkt (Zenith)
        if getattr(step, "apex_height", None) is not None:
            apex_height = float(step.apex_height)
        else:
            # Default Flanken-Zenith: 200px skaliert mit Passer-Tiefe
            apex_height = round(200.0 * p_sc_passer, 1)

        # Flankenfuß & Action-Auswahl:
        # `chip_l`/`chip_r` nur bei explizitem `chip_cross` oder direkter Flanke aus dem Seitenlauf
        # nahe der Außenbahn (|lateral_m| >= 22 m, nicht nach abgewehrter Ecke / Klärung).
        # Im Halbfeld / bei 2.-Ball-Flanken wird stattdessen sauberes `pass_l`/`pass_r` verwendet.
        from .state import resolve_flank_pass_action
        pass_action = resolve_flank_pass_action(
            step, passer, pass_start_pos, pass_target_pos, dx_p, state, ctx
        )

    elif style == "chip":
        flight_dur = float(step.flight_dur or 0.85)
        apex_height = float(getattr(step, "apex_height", None) or 120.0)
        if getattr(step, "pass_foot", "auto") == "left":
            pass_action = "chip_l"
        elif getattr(step, "pass_foot", "auto") == "right":
            pass_action = "chip_r"
        else:
            _sp_raw = getattr(step, "start_pos", None)
            _tp_raw = getattr(step, "target_pos", None)
            _s_lat = _sp_raw.get("lateral_m") if isinstance(_sp_raw, dict) else getattr(_sp_raw, "lateral_m", None)
            _t_lat = _tp_raw.get("lateral_m") if isinstance(_tp_raw, dict) else getattr(_tp_raw, "lateral_m", None)
            if _s_lat is not None and _t_lat is not None:
                _s_lat, _t_lat = float(_s_lat), float(_t_lat)
            else:
                try:
                    _, _s_lat = ctx.pitch.screen_to_logical(pass_start_pos[0], pass_start_pos[1])
                    _, _t_lat = ctx.pitch.screen_to_logical(pass_target_pos[0], pass_target_pos[1])
                except Exception:
                    _s_lat, _t_lat = (1.0, 0.0) if dx_p >= 0 else (0.0, 1.0)
            pass_action = "chip_l" if _s_lat > _t_lat else "chip_r"

    elif style == "through_ball":
        if step.flight_dur:
            flight_dur = float(step.flight_dur)
        else:
            _tb_dist_m = None
            if hasattr(ctx.pitch, "screen_to_logical"):
                try:
                    _plx0, _ply0 = ctx.pitch.screen_to_logical(float(pass_start_pos[0]), float(pass_start_pos[1]))
                    _plx1, _ply1 = ctx.pitch.screen_to_logical(float(pass_target_pos[0]), float(pass_target_pos[1]))
                    _tb_dist_m = math.hypot(float(_plx1) - float(_plx0), float(_ply1) - float(_ply0))
                except Exception:
                    _tb_dist_m = None
            if _tb_dist_m is not None and _tb_dist_m > 0.5:
                flight_dur = min(1.10, max(0.65, round(_tb_dist_m / 22.0, 2)))
            else:
                flight_dur = min(1.35, max(0.65, round(pass_dist / 520.0, 2))) if pass_dist > 350.0 else 0.65
        pass_action = "pass_r" if dx_p >= 0 else "pass_l"
        apex_height = 0.0
    elif style == "square_pass":
        flight_dur = float(step.flight_dur or 0.45)
        pass_action = "pass_r" if dx_p >= 0 else "pass_l"
        apex_height = 0.0
    elif style == "cutback":
        flight_dur = float(step.flight_dur or 0.55)
        pass_action = "pass_r" if dx_p >= 0 else "pass_l"
        apex_height = 0.0
    else:  # flat
        flight_dur = float(step.flight_dur or (min(1.35, max(0.55, round(pass_dist / 520.0, 2))) if pass_dist > 350.0 else 0.55))
        pass_action = "pass_r"
        apex_height = 0.0

    prev_passer_view = state.entity_views.get(passer, "CAM_back")
    target_passer_view = resolve_actor_view_from_vectors(
        pass_start_pos,
        pass_target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=prev_passer_view,
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        target_passer_view = step.view_override

    # Drehungs-Logik: 1 Oktant (±45°) nahtloser Wechsel in HUB_RUN, >= 2 Oktanten (>= 90°) regulärer Turn
    turn_setting = getattr(step, "turn_transition", "none")
    needs_turn, forced_turn = should_execute_turn_transition(
        from_view=prev_passer_view,
        to_view=target_passer_view,
        turn_setting=turn_setting,
    )

    turn_dur = 0.0
    if needs_turn:
        turn_act, turn_view, s_frame, e_frame, turn_dur = resolve_turn_transition(
            project_root=ctx.project_root,
            actor=passer,
            from_view=prev_passer_view,
            to_view=target_passer_view,
            dx=dx_p,
            dy=dy_p,
            fps=ctx.fps,
            forced_action=forced_turn,
            face_mode=getattr(ctx.playbook, "face_mode", None) or (getattr(ctx, "bg_ctx", None) or {}).get("face_mode"),
        )
        # Passer führt Drehungs-Übergang aus (Frame 10-35)
        state.schedule_actor_action(
            actor=passer,
            action_id=turn_act,
            t_start=t_start,
            dur=turn_dur,
            start_pos=pass_start_pos,
            target_pos=pass_start_pos,
            view=turn_view,
            loop=False,
            start_frame=s_frame,
        )

        # Nach der Drehung hat der Spieler die Zielperspektive relativ eingenommen
        passer_view = compute_relative_turn_view(prev_passer_view, turn_act)
        state.entity_views[passer] = passer_view

        p_sc_start = get_player_scale(pass_start_pos[1], ctx.bg_ctx)
        actual_pass_action = step.action_override or pass_action
        from pipeline.playbook_helpers import get_action_contact_screen_offset
        anc_x, anc_y = get_action_contact_screen_offset(
            actual_pass_action, passer_view, p_sc_start, ctx.project_root / "config" / "actions"
        )
        pass_kick_pos = (round(pass_start_pos[0] + anc_x, 2), round(pass_start_pos[1] + anc_y, 2))

        # Ball während der Drehung dynamisch entlang der 3 Anchors (start -> turn -> exit) führen
        turn_pos_keys, turn_scale_keys, turn_rot_keys, end_turn_pos = generate_turn_ball_keys(
            project_root=ctx.project_root,
            action_id=turn_act,
            view_id=turn_view,
            pivot_pos=pass_start_pos,
            p_sc=p_sc_start,
            ctx=ctx,
            t_start=t_start,
            turn_dur=turn_dur,
            s_frame=s_frame,
            e_frame=e_frame,
            start_ball_pos=(
                rebound_ball_start
                if rebound_ball_start is not None
                else (state.ball_pos if (state.mode_timeline and state.ball_carrier == passer) else pass_start_pos)
            ),
            exit_ball_pos=pass_kick_pos,
        )
        state.add_ball_segment(t_start, round(t_start + turn_dur, 3), turn_pos_keys, turn_scale_keys, turn_rot_keys)
        state.ball_pos = end_turn_pos
    else:
        _force_target_view = (
            step.step_type == "clearance"
            or str(step.action_override or "").lower() in ("header", "free_kick_r", "free_kick_l")
        )
        if (
            not _force_target_view
            and turn_setting in (False, None, "none", "auto", "False", "false")
            and (not step.view_override or step.view_override in ("auto", ""))
        ):
            oct_d = get_octant_distance(prev_passer_view, target_passer_view)
            if oct_d <= 1:
                passer_view = target_passer_view
            elif (
                turn_setting in ("auto", None)
                and prev_passer_view in CAMERA_OCTANTS
                and target_passer_view in CAMERA_OCTANTS
            ):
                p_acts = state.entity_actions.get(passer) or []
                aligned = False
                if oct_d == 2 and p_acts:
                    last_a = p_acts[-1]
                    if str(last_a.get("action_id") or "") in ("fast_run", "jog", "idle"):
                        i_a = CAMERA_OCTANTS.index(prev_passer_view)
                        i_b = CAMERA_OCTANTS.index(target_passer_view)
                        cw = (i_b - i_a) % 8
                        mid_v = CAMERA_OCTANTS[(i_a + 1) % 8] if cw == 2 else CAMERA_OCTANTS[(i_a - 1) % 8]
                        prev_prev_v = str(p_acts[-2].get("view") or "") if len(p_acts) >= 2 else None
                        if (
                            prev_prev_v is None
                            or prev_prev_v not in CAMERA_OCTANTS
                            or get_octant_distance(prev_prev_v, mid_v) <= 1
                        ):
                            last_a["view"] = mid_v
                            passer_view = target_passer_view
                            aligned = True
                if not aligned:
                    i_a = CAMERA_OCTANTS.index(prev_passer_view)
                    i_b = CAMERA_OCTANTS.index(target_passer_view)
                    cw = (i_b - i_a) % 8
                    ccw = (i_a - i_b) % 8
                    passer_view = CAMERA_OCTANTS[(i_a + 1) % 8] if cw <= ccw else CAMERA_OCTANTS[(i_a - 1) % 8]
            else:
                passer_view = prev_passer_view
        else:
            passer_view = target_passer_view
        state.entity_views[passer] = passer_view

    t_pass_start = round(t_start + turn_dur, 3)

    # SSOT Contact-Timing und Contact-Anchor für den Pass aus Action-Config laden
    actual_pass_action = step.action_override or pass_action
    contact_sec, contact_anc = load_action_contact_timing(
        ctx.project_root, passer, actual_pass_action, passer_view
    )
    if str(actual_pass_action or "").lower() in ("free_kick_r", "free_kick_l"):
        from pipeline.playbook_helpers import get_action_timing
        contact_sec, _ = get_action_timing(str(actual_pass_action), contact_sec, 1.533)
    t_kick = round(t_pass_start + contact_sec, 3)

    # ── Erkennung von Direktabnahmen / Kopfbällen / Fallrückziehern (Flanke -> Abschluss) ──────────
    direct_finish_step = None
    finish_action = None
    rec_finish_view = "CAM_back"
    finish_contact_sec = 0.0
    rec_contact_anc_x = 0.0
    rec_contact_anc_y = 0.0
    landing_z = 0.0
    is_scissor = False
    dur_turn_180 = 0.0
    t_turn_start = 0.0

    if next_step and next_step.step_type == "finish":
        next_shooter = resolve_actor_id(next_step.actor, ctx.playbook, default_role="striker")
        if next_shooter == receiver:
            direct_finish_step = next_step
            f_type = (next_step.finish_type or ("header" if is_flank_step else "powershot")).lower()
            f_foot = getattr(next_step, "finish_foot", None) or "right"

            if next_step.action_override:
                finish_action = next_step.action_override
            elif f_type in ("header", "flying_header"):
                finish_action = "header"
            elif f_type == "volley":
                finish_action = "volley_l" if f_foot in ("left", "l") else "volley_r"
            elif f_type in ("power", "powershot"):
                finish_action = "powershot_l" if f_foot in ("left", "l") else "powershot_r"
            elif f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick"):
                finish_action = "scissor_kick_l" if f_foot in ("left", "l") else "scissor_kick_r"
            elif f_type in ("tap_in", "tapin", "square_finish", "lob", "lob_finish"):
                finish_action = "pass_l" if f_foot in ("left", "l") else "pass_r"
            elif f_type == "chip":
                finish_action = "chip_l" if f_foot in ("left", "l") else "chip_r"
            else:
                finish_action = "header" if is_flank_step else ("powershot_l" if f_foot in ("left", "l") else "powershot_r")

            is_scissor = (
                f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick")
                or "scissor_kick" in str(finish_action)
            )

            if is_scissor:
                # Scissor Kick wird mit dem Rücken zum Tor ausgeführt -> Gesicht zur Kamera (CAM_front)
                rec_finish_view = rotate_cam_view("CAM_front", ctx.view_id_str)
                dur_turn_180 = get_action_duration("fast_turn_180", 0.7)
            else:
                goal_dx, goal_dy = (0.0, -1.0) if ctx.is_front else ((1.0, 0.0) if ctx.is_away_goal else (-1.0, 0.0))
                def_v = "CAM_back" if ctx.is_front else ("CAM_side_right" if ctx.is_away_goal else "CAM_side_left")
                rec_finish_view = determine_step_view(
                    next_step, goal_dx, goal_dy, ctx,
                    current_view=state.entity_views.get(receiver),
                    default_front=def_v
                )

            finish_contact_sec, _ = load_action_contact_timing(
                ctx.project_root, receiver, finish_action, rec_finish_view
            )
            p_sc_rec = get_player_scale(pass_target_pos[1], ctx.bg_ctx)
            rec_contact_anc_x, rec_contact_anc_y, landing_z = compute_aerial_contact_offset(
                finish_action, rec_finish_view, p_sc_rec, ctx
            )

    elif next_step is not None:
        aerial_pred = predict_aerial_contact_target(next_step, pass_target_pos, ctx, fallback_actor=receiver)
        if aerial_pred is not None:
            rec_contact_anc_x = aerial_pred["anc_x"]
            rec_contact_anc_y = aerial_pred["anc_y"]
            landing_z = aerial_pred["landing_z"]
            finish_contact_sec = aerial_pred["contact_sec"]
        else:
            chosen_rv = getattr(step, "receiver_view", None)
            if chosen_rv and chosen_rv not in ("auto", None, ""):
                rec_arr_view = chosen_rv
            elif receiver in state.entity_positions or getattr(step, "receiver_start_pos", None):
                r_s = (
                    resolve_pos_to_screen(step.receiver_start_pos, ctx.pitch, pass_target_pos)
                    if getattr(step, "receiver_start_pos", None)
                    else state.entity_positions[receiver]
                )
                rec_arr_view = determine_step_view(
                    None,
                    pass_target_pos[0] - r_s[0],
                    pass_target_pos[1] - r_s[1],
                    ctx,
                    current_view=state.entity_views.get(receiver),
                    default_front="CAM_back",
                )
            else:
                rec_arr_view = state.entity_views.get(receiver, "CAM_back")
            rec_next_ball = _predict_next_step_ball_target(receiver, pass_target_pos, rec_arr_view, next_step, state, ctx)
            if rec_next_ball is not None:
                rec_contact_anc_x = round(rec_next_ball[0] - pass_target_pos[0], 2)
                rec_contact_anc_y = round(rec_next_ball[1] - pass_target_pos[1], 2)
                if rec_contact_anc_y < -5.0:
                    landing_z = max(landing_z, round(-rec_contact_anc_y, 2))

    is_aerial_handoff = (not direct_finish_step) and (landing_z > 5.0) and (finish_contact_sec > 0.0)
    if direct_finish_step or is_aerial_handoff:
        # Mindestflugdauer, damit der Empfänger anlaufen und rechtzeitig vor t_arrive abspringen kann
        min_flight = round(finish_contact_sec + dur_turn_180 + 0.15, 3)
        flight_dur = max(flight_dur, min_flight)

    # Athletische Synchronisation: Ballflugdauer an den Laufweg des Abnehmers anpassen,
    # damit dieser niemals übermenschliche Sprintgeschwindigkeiten (> 220 px/s) ausführen muss.
    rec_pos_for_flight = (
        resolve_pos_to_screen(step.receiver_start_pos, ctx.pitch, pass_target_pos)
        if getattr(step, "receiver_start_pos", None)
        else state.entity_positions.get(receiver)
    )
    if rec_pos_for_flight is not None:
        rec_free_t = state.entity_end_times.get(receiver, 0.0) if receiver in state.entity_positions else 0.0
        dist_rec_flight = math.hypot(pass_target_pos[0] - rec_pos_for_flight[0], pass_target_pos[1] - rec_pos_for_flight[1])
        if dist_rec_flight > 30.0:
            max_rec_sprint = 220.0
            needed_rec_time = dist_rec_flight / max_rec_sprint
            pre_kick_rec_avail = max(0.0, t_kick - rec_free_t)
            post_flight_contact = finish_contact_sec if direct_finish_step else 0.0
            min_flight_runner = round(needed_rec_time - pre_kick_rec_avail + post_flight_contact, 3)
            if min_flight_runner > flight_dur:
                max_cap = 1.05 if style in ("through_ball", "flat", "square_pass", "cutback") else 2.5
                flight_dur = max(flight_dur, min(max_cap, min_flight_runner))

    t_arrive = round(t_kick + flight_dur, 3)
    t_finish_start = round(t_arrive - finish_contact_sec, 3) if (direct_finish_step or is_aerial_handoff) else t_arrive
    t_turn_start = round(t_finish_start - dur_turn_180, 3) if is_scissor else t_finish_start

    from pipeline.playbook_helpers import get_action_contact_screen_offset
    p_sc_passer = get_player_scale(pass_start_pos[1], ctx.bg_ctx)
    anc_x, anc_y = get_action_contact_screen_offset(
        actual_pass_action, passer_view, p_sc_passer, ctx.project_root / "config" / "actions"
    )
    incoming_aerial = getattr(state, "incoming_aerial_contact", None)
    _pass_act_l = str(actual_pass_action or "").lower()
    is_aerial_header_kick = (
        _pass_act_l == "header"
        or _pass_act_l in ("volley_l", "volley_r")
        or bool(getattr(step, "is_aerial_kick", False))
    )
    if is_aerial_header_kick:
        anc_x, _, min_aerial_z = compute_aerial_contact_offset(actual_pass_action, passer_view, p_sc_passer, ctx)
        inc_z = float(incoming_aerial.get("landing_z", 0.0)) if isinstance(incoming_aerial, dict) else 0.0
        start_z = round(max(min_aerial_z, inc_z), 2)
        kick_ground_y = round(float(pass_start_pos[1]), 2)
        kick_ball_pos = (round(float(pass_start_pos[0]) + float(anc_x), 2), round(kick_ground_y - start_z, 2))
        if isinstance(incoming_aerial, dict):
            # Sync defender jump so head meets incoming ball at t_contact with zero ground drop/hover
            t_inc = float(incoming_aerial.get("t_contact", t_pass_start))
            t_pass_start = max(0.0, round(t_inc - contact_sec, 3))
            t_kick = round(t_inc, 3)
            t_arrive = round(t_kick + flight_dur, 3)
            t_finish_start = round(t_arrive - finish_contact_sec, 3) if (direct_finish_step or is_aerial_handoff) else t_arrive
            t_turn_start = round(t_finish_start - dur_turn_180, 3) if is_scissor else t_finish_start
            inc_xy = incoming_aerial.get("ball_xy")
            if inc_xy and len(inc_xy) >= 2:
                kick_ball_pos = (round(float(inc_xy[0]), 2), round(min(float(inc_xy[1]), kick_ground_y - start_z), 2))
    else:
        kick_ball_pos = (pass_start_pos[0] + anc_x, pass_start_pos[1] + anc_y)
        start_z = 0.0
        kick_ground_y = kick_ball_pos[1]

    # SSOT Landing-Target: Ball landet exakt am contact_anchor (z.B. Stirn/Kopf bei Kopfball, Volleyfuß oder Annahmefuß)
    ball_target_x = round(pass_target_pos[0] + rec_contact_anc_x, 2)
    ball_target_y = round(pass_target_pos[1] + rec_contact_anc_y, 2)

    # Passer: Pass- / Flanken- / Dead-Ball-Animation inkl. vollem Follow-Through nach t_kick
    if str(actual_pass_action or "").lower() in ("free_kick_r", "free_kick_l"):
        full_clip_dur = get_action_duration(str(actual_pass_action), 1.533)
        follow_through = max(0.55, min(0.85, float(full_clip_dur) - float(contact_sec)))
        pass_dur = round(contact_sec + follow_through, 3)
    else:
        pass_dur = round(contact_sec + (0.50 if is_flank_step else 0.35), 3)
    _db_runup = None
    if str(actual_pass_action or "").lower() in ("free_kick_r", "free_kick_l") and state.pending_deadball_runup:
        _db_runup = state.pending_deadball_runup
        state.pending_deadball_runup = None
    state.schedule_actor_action(
        actor=passer,
        action_id=actual_pass_action,
        t_start=t_pass_start,
        dur=pass_dur,
        start_pos=_db_runup["start_pos"] if _db_runup else pass_start_pos,
        target_pos=_db_runup["end_pos"] if _db_runup else pass_start_pos,
        view=passer_view,
        loop=False,
        routes=_db_runup["build_routes"](pass_dur) if _db_runup else None,
    )

    # Ball Phase 1: Bis zum Treffpunkt ruhig halten.
    # Bei Dead-Ball-Kicks (free_kick_r / free_kick_l) bleibt der Ball zu 100 % unbeweglich (`ball_still`, 0.0 px Drift)
    # exakt auf Eckfahne/Freistoßpunkt bis `t_kick`!
    b_sc_start = get_step_ball_scale(pass_start_pos[1], ctx)
    is_dead_ball_kick = str(actual_pass_action or "").lower() in ("free_kick_r", "free_kick_l")
    if is_dead_ball_kick:
        locked_spot = state.ball_pos if state.ball_pos is not None else pass_start_pos
        lx_lock = round(float(locked_spot[0]), 2)
        ly_lock = round(float(locked_spot[1]), 2)
        kick_ball_pos = (lx_lock, ly_lock)
        kick_ground_y = ly_lock
        lock_dur = round(max(0.0, t_kick - t_pass_start), 3)
        b_sc_lock = get_step_ball_scale(ly_lock, ctx)
        if lock_dur > 0.0:
            state.mode_timeline.append({
                "prop_mode_id": "ball_still",
                "t_start": round(t_pass_start, 3),
                "t_end": round(t_kick, 3),
                "anim": {
                    "pos": [
                        {"t": 0.0, "x": lx_lock, "y": ly_lock, "ground_y": ly_lock},
                        {"t": lock_dur, "x": lx_lock, "y": ly_lock, "ground_y": ly_lock},
                    ],
                    "scale": [
                        {"t": 0.0, "s": b_sc_lock},
                        {"t": lock_dur, "s": b_sc_lock},
                    ],
                },
            })
    elif not (is_aerial_header_kick and isinstance(incoming_aerial, dict)):
        windup_start_pos = (
            rebound_ball_start
            if rebound_ball_start is not None
            else (state.ball_pos if (state.mode_timeline and state.ball_carrier == passer and state.ball_pos is not None) else kick_ball_pos)
        )
        if is_aerial_header_kick:
            windup_y = round(min(float(windup_start_pos[1]), float(kick_ball_pos[1])), 2)
            p1_pos = [
                {"t": t_pass_start, "x": round(float(windup_start_pos[0]), 2), "y": windup_y, "ground_y": kick_ground_y},
                {"t": t_kick, "x": round(float(kick_ball_pos[0]), 2), "y": round(float(kick_ball_pos[1]), 2), "ground_y": kick_ground_y},
            ]
        else:
            if math.hypot(windup_start_pos[0] - kick_ball_pos[0], windup_start_pos[1] - kick_ball_pos[1]) <= 60.0 * max(0.25, p_sc_passer):
                kick_ball_pos = windup_start_pos
                kick_ground_y = kick_ball_pos[1]
            p1_pos = [
                {"t": t_pass_start, "x": windup_start_pos[0], "y": windup_start_pos[1], "ground_y": windup_start_pos[1]},
                {"t": t_kick, "x": kick_ball_pos[0], "y": kick_ball_pos[1], "ground_y": kick_ball_pos[1]},
            ]
        p1_scale = [{"t": t_pass_start, "s": b_sc_start}, {"t": t_kick, "s": b_sc_start}]
        p1_rot = [{"t": t_pass_start, "r": 0.0}, {"t": t_kick, "r": 0.0}]
        state.add_ball_segment(t_pass_start, t_kick, p1_pos, p1_scale, p1_rot)

    # Ball Phase 2: Flugbahn (Parabel oder flacher Rollball) vom Treffpunkt zum Ziel-Anchor
    flight_keys = 16 if (is_flank_step or style == "chip") else 10
    p2_pos = []
    p2_scale = []
    p2_rot = []
    dx_flight = ball_target_x - kick_ball_pos[0]
    rot_sign = -1.0 if dx_flight < -10.0 else 1.0
    spin_deg = 720.0 if is_flank_step else 540.0
    is_ground_pass = (apex_height <= 0.0) and not is_flank_step and (style != "chip")

    for i in range(flight_keys + 1):
        p = float(i) / flight_keys
        p_pos = (1.0 - math.pow(1.0 - p, 1.75)) if is_ground_pass else p
        t_curr = round(t_kick + (p * flight_dur), 4)
        cur_x = kick_ball_pos[0] + p_pos * (ball_target_x - kick_ball_pos[0])
        ground_y = kick_ground_y + p_pos * (pass_target_pos[1] - kick_ground_y)
        z_arc = (1.0 - p) * start_z + p * landing_z + math.sin(p * math.pi) * apex_height

        # Authentischer Rasen-Bounce / Skip-Effekt für flache Pässe
        if is_ground_pass and landing_z <= 5.0:
            skip_bounce = abs(math.sin(p * 2.0 * math.pi)) * ((1.0 - p) ** 1.5) * (18.0 * p_sc_passer)
            z_arc += skip_bounce

        cur_y = ground_y - z_arc
        b_sc = get_step_ball_scale(ground_y, ctx)
        p2_pos.append({"t": t_curr, "x": round(cur_x, 2), "y": round(cur_y, 2), "ground_y": round(ground_y, 2)})
        p2_scale.append({"t": t_curr, "s": round(b_sc, 3)})
        p2_rot.append({"t": t_curr, "r": round(rot_sign * p_pos * spin_deg, 1)})

    state.add_ball_segment(t_kick, t_arrive, p2_pos, p2_scale, p2_rot)
    if is_aerial_handoff:
        state.incoming_aerial_contact = {
            "t_contact": t_arrive,
            "ball_xy": (ball_target_x, ball_target_y),
            "ground_y": pass_target_pos[1],
            "landing_z": landing_z,
        }
    else:
        state.incoming_aerial_contact = None

    # ── Receiver: Intelligenter Laufweg und Timing-Synchronisation ────────────
    r_cfg = load_timing_config(ctx.project_root).get("receiver", {})
    nat_speed = float(r_cfg.get("default_run_speed", 125.0))
    min_speed = float(r_cfg.get("min_run_speed", 85.0))

    chosen_rec_view = getattr(step, "receiver_view", None)
    _explicit_rec_act = getattr(step, "receiver_action", None)
    chosen_rec_act = _explicit_rec_act or "fast_run"

    def _pick_rec_locomotion(p0_xy: tuple[float, float], p1_xy: tuple[float, float], seg_dur: float) -> str:
        if _explicit_rec_act or seg_dur <= 0.1 or not hasattr(ctx.pitch, "screen_to_logical"):
            return chosen_rec_act
        try:
            _rm0 = ctx.pitch.screen_to_logical(float(p0_xy[0]), float(p0_xy[1]))
            _rm1 = ctx.pitch.screen_to_logical(float(p1_xy[0]), float(p1_xy[1]))
            _r_spd = math.hypot(_rm1[0] - _rm0[0], _rm1[1] - _rm0[1]) / max(0.1, float(seg_dur))
            if _r_spd >= 2.4:
                from pipeline.core.action_library import select_locomotion_action
                _r_club = getattr(ctx.playbook, "attacking_team", None) or getattr(ctx.playbook, "home_team", None)
                _r_home = getattr(ctx.playbook, "home_team", None)
                _r_kit = getattr(ctx.playbook, "home_kit", "home") if (_r_club == _r_home) else getattr(ctx.playbook, "away_kit", "away")
                _r_fm = getattr(ctx.playbook, "face_mode", None)
                return select_locomotion_action(
                    _r_spd,
                    project_root=ctx.project_root,
                    club=_r_club,
                    kit=_r_kit,
                    player_id=receiver,
                    face_mode=_r_fm,
                    low_speed_action="fast_run",
                )
        except Exception:
            pass
        return chosen_rec_act
    target_rec_time = t_turn_start if is_scissor else (t_finish_start if (direct_finish_step or is_aerial_handoff) else t_arrive)

    if receiver in state.entity_positions:
        # Case A: Receiver existiert bereits auf dem Platz (z.B. vorge-spawnter Stürmer oder Rückkehrer).
        # Starte IMMER exakt von seiner aktuellen Position (kein Teleport/Rückwärts-Jump zu stale receiver_start_pos!).
        rec_start = state.entity_positions[receiver]

        dx_rec = round(pass_target_pos[0] - rec_start[0], 2)
        dy_rec = round(pass_target_pos[1] - rec_start[1], 2)
        dist_rec = math.hypot(dx_rec, dy_rec)

        if chosen_rec_view and chosen_rec_view not in ("auto", None, ""):
            rec_view = chosen_rec_view
        else:
            rec_view = determine_step_view(None, dx_rec, dy_rec, ctx, current_view=state.entity_views.get(receiver), default_front="CAM_back")

        rec_free_time = state.entity_end_times.get(receiver, 0.0)
        total_avail_window = max(0.2, round(target_rec_time - rec_free_time, 3))
        # Wenn vor diesem Pass bereits andere Spielzüge liefen (z. B. corner_kick + clearance),
        # darf der Stürmer erst ab seinem eigentlichen Anlauf-Fenster (nahe t_start) loslaufen —
        # davor hält er sauber Position (idle) statt frühzeitig zu tief in den 5er zu driften.
        # Ausnahme: Doppelpass (Give-and-Go), wenn der Empfänger soeben selbst den Pass gespielt hat!
        _prev_rec_acts = state.entity_actions.get(receiver) or []
        _is_give_and_go = bool(_prev_rec_acts) and str(_prev_rec_acts[-1].get("action_id", "")).startswith("pass_")
        waiting_from_earlier_steps = (rec_free_time + 0.25 < t_start) and (not _is_give_and_go)

        _has_explicit_track_spawn = False
        _pb_tracks = getattr(ctx.playbook, "player_tracks", None) or {}
        for _tk, _tv in (_pb_tracks.items() if isinstance(_pb_tracks, dict) else []):
            _tpid = str(getattr(_tv, "player_id", None) or (_tv.get("player_id") if isinstance(_tv, dict) else _tk)).lower()
            _tsp = getattr(_tv, "spawn_pos", None) or (_tv.get("spawn_pos") if isinstance(_tv, dict) else None)
            if _tpid == str(receiver).lower() and _tsp is not None:
                _has_explicit_track_spawn = True
                break

        if dist_rec < 8.0 or chosen_rec_act == "idle":
            if chosen_rec_view and chosen_rec_view not in ("auto", None, ""):
                wait_view = chosen_rec_view
            else:
                wait_view = resolve_face_the_ball_view(
                    rec_start,
                    pass_start_pos,
                    camera_view=ctx.view_id_str,
                    fallback_view=state.entity_views.get(receiver, rec_view),
                    use_eight_way=is_eight_way_active(ctx),
                )
            state.schedule_actor_action(
                actor=receiver,
                action_id="idle",
                t_start=rec_free_time,
                dur=total_avail_window,
                start_pos=rec_start,
                target_pos=rec_start,
                view=wait_view,
                loop=True
            )
        elif waiting_from_earlier_steps:
            # Halte Position (idle) während vorheriger Schritte, dann direkter monotoner Anlauf <= v_max zum Kontaktpunkt
            approach_cap = max(0.35, round(target_rec_time - max(rec_free_time, t_start - 0.15), 3))
            run_dur = round(max(0.35, min(approach_cap, dist_rec / nat_speed)), 3)
            idle_dur = round(max(0.0, total_avail_window - run_dur), 3)
            eff_start, run_dur, idle_dur = _enforce_route_speed_budget(
                rec_start, pass_target_pos, run_dur, chosen_rec_act, ctx.pitch, idle_buffer=idle_dur
            )
            if (not _has_explicit_track_spawn) and eff_start != rec_start and not state.entity_actions.get(receiver):
                state.entity_spawns[receiver] = eff_start
                state.entity_positions[receiver] = eff_start
                rec_start = eff_start
            if idle_dur > 0.05:
                idle_view = resolve_face_the_ball_view(
                    rec_start,
                    pass_start_pos,
                    camera_view=ctx.view_id_str,
                    fallback_view=state.entity_views.get(receiver, rec_view),
                    use_eight_way=is_eight_way_active(ctx),
                )
                state.schedule_actor_action(
                    actor=receiver,
                    action_id="idle",
                    t_start=rec_free_time,
                    dur=idle_dur,
                    start_pos=rec_start,
                    target_pos=rec_start,
                    view=idle_view,
                    loop=True
                )
            state.schedule_actor_action(
                actor=receiver,
                action_id=_pick_rec_locomotion(rec_start, pass_target_pos, run_dur),
                t_start=round(rec_free_time + idle_dur, 3),
                dur=run_dur,
                start_pos=rec_start,
                target_pos=pass_target_pos,
                view=rec_view,
                loop=True
            )
        else:
            speed_from_free = dist_rec / total_avail_window
            if speed_from_free >= min_speed:
                eff_dur = total_avail_window
                if not _has_explicit_track_spawn:
                    eff_start, eff_dur, _ = _enforce_route_speed_budget(
                        rec_start, pass_target_pos, total_avail_window, chosen_rec_act, ctx.pitch, idle_buffer=0.0
                    )
                    if eff_start != rec_start and not state.entity_actions.get(receiver):
                        state.entity_spawns[receiver] = eff_start
                        state.entity_positions[receiver] = eff_start
                        rec_start = eff_start
                state.schedule_actor_action(
                    actor=receiver,
                    action_id=_pick_rec_locomotion(rec_start, pass_target_pos, eff_dur),
                    t_start=rec_free_time,
                    dur=eff_dur,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )
            elif style in ("through_ball", "square_pass", "cutback") and speed_from_free >= 145.0:
                # Schnittstellenpass / Querpass / Cutback: Receiver sprintet im vollen Lauf (fast_run) ohne Standpause
                state.schedule_actor_action(
                    actor=receiver,
                    action_id="fast_run",
                    t_start=rec_free_time,
                    dur=total_avail_window,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )
            else:
                # Distanz ist kurz, sodass ein Dauerlauf zu langsam wäre (< min_speed).
                # Aufteilung in natürliches Warten (idle) und getimten Antritt zum Ball:
                run_dur = round(max(0.35, min(total_avail_window, dist_rec / nat_speed)), 3)
                idle_dur = round(total_avail_window - run_dur, 3)

                if idle_dur > 0.05:
                    idle_view = state.entity_views.get(receiver, rec_view)
                    state.schedule_actor_action(
                        actor=receiver,
                        action_id="idle",
                        t_start=rec_free_time,
                        dur=idle_dur,
                        start_pos=rec_start,
                        target_pos=rec_start,
                        view=idle_view,
                        loop=True
                    )
                state.schedule_actor_action(
                    actor=receiver,
                    action_id=_pick_rec_locomotion(rec_start, pass_target_pos, run_dur),
                    t_start=round(rec_free_time + idle_dur, 3),
                    dur=run_dur,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )
    else:
        # Case B: Receiver wird neu gespawnt (z.B. Füllkrug beim ersten Pass)
        if step.receiver_start_pos:
            rec_start = resolve_pos_to_screen(step.receiver_start_pos, ctx.pitch, pass_target_pos)
            run_dx = pass_target_pos[0] - rec_start[0]
            run_dy = pass_target_pos[1] - rec_start[1]
            dist_rec = math.hypot(run_dx, run_dy)
            eff_rec_start = 0.0
            avail_dur = max(0.2, round(target_rec_time - eff_rec_start, 3))
            # Realistisches Sprinttempo-Clamp (<= 9.0 m/s): verhindert Überschall-Eislaufen bei langen Kontern
            if hasattr(ctx.pitch, "screen_to_logical") and dist_rec > 20.0:
                try:
                    _rlx0, _rly0 = ctx.pitch.screen_to_logical(float(rec_start[0]), float(rec_start[1]))
                    _rlx1, _rly1 = ctx.pitch.screen_to_logical(float(pass_target_pos[0]), float(pass_target_pos[1]))
                    _dist_m = math.hypot(_rlx1 - _rlx0, _rly1 - _rly0)
                    _max_dist_m = 9.0 * avail_dur
                    if _dist_m > _max_dist_m and _dist_m > 1e-3:
                        _ratio = _max_dist_m / _dist_m
                        _clx = _rlx1 - (_rlx1 - _rlx0) * _ratio
                        _cly = _rly1 - (_rly1 - _rly0) * _ratio
                        rec_start = ctx.pitch.logical_to_screen(_clx, _cly)
                        run_dx = pass_target_pos[0] - rec_start[0]
                        run_dy = pass_target_pos[1] - rec_start[1]
                        dist_rec = math.hypot(run_dx, run_dy)
                except Exception:
                    pass
        else:
            # Automatischer realistischer Anlaufweg basierend auf Passflugzeit
            eff_rec_start = t_start
            avail_dur = max(0.2, round(target_rec_time - t_start, 3))
            min_dist = float(r_cfg.get("min_approach_dist_px", 60.0))
            max_dist = float(r_cfg.get("max_approach_dist_px", 160.0))
            approach_dist = min(max_dist, max(min_dist, round(nat_speed * avail_dur, 1)))

            if not ctx.is_front:
                # In Side-View: Tor liegt horizontal auf der X-Achse (Home: -X links, Away: +X rechts)
                is_away = bool(getattr(ctx, "is_away_goal", False) or getattr(ctx.pitch, "is_away", False))
                goal_dir_x = 1.0 if is_away else -1.0
                if abs(dx_p) > 20.0:
                    dir_x = goal_dir_x
                    dir_y = 0.3 * (1.0 if dy_p >= 0 else -1.0)
                else:
                    dir_x = goal_dir_x
                    dir_y = 0.0
            else:
                # Vektorielle Anlaufrichtung: Dem Pass entgegen und aufs Tor zu (Front-View: Tor bei -Y)
                if dy_p < -10.0:
                    dir_x = 0.5 * (1.0 if dx_p >= 0 else -1.0) if abs(dx_p) > 20.0 else 0.0
                    dir_y = -1.0
                elif dy_p > 10.0:
                    dir_x = -0.5 * (1.0 if dx_p >= 0 else -1.0)
                    dir_y = 1.0
                else:
                    dir_x = -1.0 if dx_p >= 0 else 1.0
                    dir_y = -0.3

            norm_dir = math.hypot(dir_x, dir_y)
            ux = dir_x / norm_dir if norm_dir > 0 else (goal_dir_x if not ctx.is_front else 0.0)
            uy = dir_y / norm_dir if norm_dir > 0 else (0.0 if not ctx.is_front else -1.0)

            rec_start_x = round(pass_target_pos[0] - ux * approach_dist, 1)
            rec_start_y = round(pass_target_pos[1] - uy * approach_dist, 1)
            rec_start = (rec_start_x, rec_start_y)
            run_dx = pass_target_pos[0] - rec_start_x
            run_dy = pass_target_pos[1] - rec_start_y
            dist_rec = math.hypot(run_dx, run_dy)

        if chosen_rec_view and chosen_rec_view not in ("auto", None, ""):
            rec_view = chosen_rec_view
        else:
            rec_view = determine_step_view(None, run_dx, run_dy, ctx, current_view=None, default_front="CAM_back")

        if dist_rec < 8.0 or chosen_rec_act == "idle":
            state.schedule_actor_action(
                actor=receiver,
                action_id="idle",
                t_start=eff_rec_start,
                dur=avail_dur,
                start_pos=rec_start,
                target_pos=rec_start,
                view=rec_view,
                loop=True
            )
        else:
            speed_avail = dist_rec / avail_dur
            if speed_avail < min_speed and style not in ("through_ball", "square_pass", "cutback"):
                run_dur = round(max(0.35, min(avail_dur, dist_rec / nat_speed)), 3)
                idle_dur = round(avail_dur - run_dur, 3)
                if idle_dur > 0.05:
                    idle_view = state.entity_views.get(receiver, rec_view)
                    state.schedule_actor_action(
                        actor=receiver,
                        action_id="idle",
                        t_start=eff_rec_start,
                        dur=idle_dur,
                        start_pos=rec_start,
                        target_pos=rec_start,
                        view=idle_view,
                        loop=True
                    )
                state.schedule_actor_action(
                    actor=receiver,
                    action_id=chosen_rec_act,
                    t_start=round(eff_rec_start + idle_dur, 3),
                    dur=run_dur,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )
            else:
                state.schedule_actor_action(
                    actor=receiver,
                    action_id=chosen_rec_act,
                    t_start=eff_rec_start,
                    dur=avail_dur,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )

    if is_scissor:
        turn_view = state.entity_views.get(receiver, "CAM_back")
        state.schedule_actor_action(
            actor=receiver,
            action_id="fast_turn_180",
            t_start=t_turn_start,
            dur=dur_turn_180,
            start_pos=pass_target_pos,
            target_pos=pass_target_pos,
            view=turn_view,
            loop=False,
        )
        state.entity_views[receiver] = rec_finish_view

    pass_info = {
        "passer": passer,
        "receiver": receiver,
        "pass_start_pos": pass_start_pos,
        "pass_target_pos": pass_target_pos,
        "t_pass_start": round(t_pass_start, 3),
        "t_pass_kick": round(t_kick, 3),
        "t_pass_arrive": round(t_arrive, 3),
        "pass_style": style,
        "is_flank_step": is_flank_step,
        "is_clearance": (step.step_type == "clearance"),
    }
    state.last_pass_info = pass_info

    if direct_finish_step:
        state.last_passer_pos = pass_start_pos
        state.last_passer_actor = passer
        state.current_time = round(t_finish_start, 3)
        state.ball_pos = (ball_target_x, ball_target_y)
        state.ball_carrier = receiver
        state.direct_flank_finish = {
            "shooter": receiver,
            "t_arrive": t_arrive,
            "t_finish_start": t_finish_start,
            "ball_contact_pos": (ball_target_x, ball_target_y),
            "contact_sec": finish_contact_sec,
            "contact_anc": {"x": rec_contact_anc_x, "y": rec_contact_anc_y},
            "finish_action": finish_action,
            "shooter_view": rec_finish_view,
            "is_scissor": is_scissor,
            "pre_scissor_view": turn_view if is_scissor else None,
        }
    else:
        state.last_passer_pos = pass_start_pos
        state.last_passer_actor = passer
        state.current_time = round(t_arrive, 3)
        state.ball_pos = (ball_target_x, ball_target_y)
        state.ball_carrier = receiver
        state.direct_flank_finish = None


def calculate_receiver_reception_point(rec_track: Any, pitch: Pitch, preferred_idx: Optional[int] = None) -> Tuple[float, float]:
    """Universelle Ballbesitz-Lebenszyklus-Regel:
    Ermittelt den deterministischen Ballannahme-Wegpunkt eines Empfängers vor der ersten Aktion mit Ball.
    """
    def get_v(o, k, d=None):
        if hasattr(o, k):
            v = getattr(o, k)
            return v if v is not None else d
        elif isinstance(o, dict):
            return o.get(k, d)
        return d

    spawn = resolve_pos_to_screen(get_v(rec_track, "spawn_pos"), pitch, (1200.0, 950.0))
    actions = get_v(rec_track, "actions", [])
    if preferred_idx is not None and 0 <= preferred_idx < len(actions):
        t_pos = get_v(actions[preferred_idx], "target_pos")
        if t_pos:
            return resolve_pos_to_screen(t_pos, pitch, spawn)

    with_ball_types = {"carry", "skill", "finish", "pass"}
    cur_start_pos = spawn
    cur_start_idx = 0
    in_off_ball = (not actions or get_v(actions[0], "action_type") not in with_ball_types)

    windows = []
    for i, a in enumerate(actions):
        a_type = get_v(a, "action_type")
        if in_off_ball:
            if a_type in with_ball_types:
                last_run_pos = None
                for j in range(cur_start_idx, i):
                    if get_v(actions[j], "action_type") == "run" and get_v(actions[j], "target_pos"):
                        last_run_pos = resolve_pos_to_screen(get_v(actions[j], "target_pos"), pitch, cur_start_pos)
                windows.append(last_run_pos if last_run_pos else cur_start_pos)
                in_off_ball = False
        else:
            if a_type == "pass":
                in_off_ball = True
                cur_start_idx = i + 1
                pos_before = cur_start_pos
                for k in range(i):
                    if get_v(actions[k], "action_type") != "pass" and get_v(actions[k], "target_pos"):
                        pos_before = resolve_pos_to_screen(get_v(actions[k], "target_pos"), pitch, cur_start_pos)
                cur_start_pos = pos_before

    if in_off_ball:
        last_run_pos = None
        for j in range(cur_start_idx, len(actions)):
            if get_v(actions[j], "action_type") == "run" and get_v(actions[j], "target_pos"):
                last_run_pos = resolve_pos_to_screen(get_v(actions[j], "target_pos"), pitch, cur_start_pos)
        windows.append(last_run_pos if last_run_pos else cur_start_pos)

    return windows[0] if windows else spawn

