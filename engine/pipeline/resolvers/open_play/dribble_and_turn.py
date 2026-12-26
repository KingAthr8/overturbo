"""Layer 2: Dribble, carry, skill, turn, run, and idle step resolvers."""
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
    load_dribble_anchors,
    PlayState,
    StepContext,
    default_attack_step_target,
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

def resolve_turn_transition(
    project_root: Path,
    actor: str,
    from_view: str,
    to_view: str,
    dx: float,
    dy: float,
    fps: float = 30.0,
    forced_action: Optional[str] = None,
    face_mode: Optional[str] = None,
) -> Tuple[str, str, int, int, float]:
    """Ermittelt die korrekte turn_to_run Action (turn_to_run_l oder turn_to_run_r), View,
    Startframe (Frame 10) und Endframe (bis Frame 35, geclampt auf max_frame)
    für einen weichen Körperdrehungs-Übergang über alle 8 Kameras.
    """
    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir

    if forced_action in ("turn_to_run_l", "turn_to_run_r", "fast_turn_180"):
        primary_action = forced_action
    elif forced_action and "180" in str(forced_action):
        primary_action = "fast_turn_180"
    elif from_view in CAMERA_OCTANTS and to_view in CAMERA_OCTANTS and from_view != to_view:
        oct_dist = get_octant_distance(from_view, to_view)
        if oct_dist == 4:
            primary_action = "fast_turn_180"
        else:
            signed_dist = get_octant_signed_distance(from_view, to_view)
            primary_action = "turn_to_run_r" if signed_dist > 0 else "turn_to_run_l"
    else:
        # Drehung nach links vs rechts
        if dx < -15.0 or "left" in to_view.lower():
            primary_action = "turn_to_run_l"
        else:
            primary_action = "turn_to_run_r"

    turn_view = from_view or "CAM_back"
    actual_action = primary_action

    # Prüfe ob primary_action für actor in turn_view existiert (im aktiven Dual-Cache)
    eff_face_mode = normalize_face_mode(face_mode)
    act_root = resolve_actions_output_dir(project_root, face_mode=eff_face_mode)
    cands = list(act_root.rglob(f"{actor}/{primary_action}/{turn_view}")) if act_root.is_dir() else []
    if not cands and not forced_action and act_root.is_dir():
        # Fallback auf gespiegelte Drehung NUR wenn keine explizite Action forciert wurde!
        mirror_action = "turn_to_run_r" if primary_action == "turn_to_run_l" else "turn_to_run_l"
        cands_mirror = list(act_root.rglob(f"{actor}/{mirror_action}/{turn_view}"))
        if cands_mirror:
            actual_action = mirror_action
            cands = cands_mirror

    max_frame = 30
    min_frame = 1
    if cands:
        frame_stems = sorted(
            int(f.stem)
            for ext in ("*.webp", "*.png")
            for f in cands[0].glob(ext)
            if f.stem.isdigit()
        )
        if frame_stems:
            min_frame = min(frame_stems)
            max_frame = max(frame_stems)

    t_cfg = load_transition_config(project_root)
    cfg_start = int(t_cfg.get("turn_start_frame", 10))
    cfg_end = int(t_cfg.get("turn_max_target_frame", 35))

    start_frame = max(cfg_start, min_frame)
    end_frame = min(cfg_end, max_frame)
    if end_frame < start_frame:
        end_frame = max_frame

    frame_count = max(1, end_frame - start_frame + 1)
    dur = round(frame_count / fps, 3)

    return actual_action, turn_view, start_frame, end_frame, dur


def generate_turn_ball_keys(
    project_root: Path,
    action_id: str,
    view_id: str,
    pivot_pos: Tuple[float, float],
    p_sc: float,
    ctx: Any,
    t_start: float,
    turn_dur: float,
    s_frame: int,
    e_frame: int,
    start_ball_pos: Optional[Tuple[float, float]] = None,
    exit_ball_pos: Optional[Tuple[float, float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Erzeugt synchrone Ball-Keyframes für eine Körperdrehung (turn_to_run_l/r)
    exakt 1:1 entlang der 3 SSOT-Anchors aus turn_to_run_l/r.json:
    - Frame 10 (frac=0.0): 'start' Anchor
    - Frame 20 (frac=0.5): 'turn' Anchor
    - Frame 30 (frac=1.0): 'exit' Anchor (oder explizit übergebener exit_ball_pos)
    """
    anchors = load_turn_anchors(project_root, action_id, view_id)
    is_left = "turn_to_run_l" in action_id
    anc_start = anchors.get("start", (-65.0 if is_left else 65.0, -45.0))
    anc_turn = anchors.get("turn", (-140.0 if is_left else 140.0, -50.0))
    anc_exit = anchors.get("exit", (-190.0 if is_left else 190.0, -50.0))

    # Screen-Koordinaten der 3 Anker relativ zum Standfuß/Pivot (SSOT aus JSON, kein Überschreiben!)
    p_start = (pivot_pos[0] + anc_start[0] * p_sc, pivot_pos[1] + anc_start[1] * p_sc)
    p_turn = (pivot_pos[0] + anc_turn[0] * p_sc, pivot_pos[1] + anc_turn[1] * p_sc)
    if exit_ball_pos is not None:
        p_exit = (float(exit_ball_pos[0]), float(exit_ball_pos[1]))
    else:
        p_exit = (pivot_pos[0] + anc_exit[0] * p_sc, pivot_pos[1] + anc_exit[1] * p_sc)

    # Falls start_ball_pos nahezu identisch ist (C0-Übergang aus Carry), von dort starten,
    # ansonsten direkt am konfigurierten 'start'-Anchor aus der JSON beginnen
    if start_ball_pos is not None and math.hypot(start_ball_pos[0] - p_start[0], start_ball_pos[1] - p_start[1]) <= 35.0 * max(0.25, p_sc):
        p_init = start_ball_pos
    else:
        p_init = p_start

    # Falls 'turn' und 'exit' in der JSON exakt gleich gesetzt wurden, minimalen Vorwärts-Roll garantieren
    if exit_ball_pos is None and math.hypot(p_exit[0] - p_turn[0], p_exit[1] - p_turn[1]) < 0.5:
        dir_sign = -1.0 if is_left else 1.0
        p_exit = (p_exit[0] + dir_sign * 15.0 * p_sc, p_exit[1])

    num_keys = max(10, int(turn_dur * ctx.fps))
    ball_pos_keys = []
    ball_scale_keys = []
    ball_rot_keys = []

    rot_direction = -1.0 if is_left else 1.0

    for i in range(num_keys + 1):
        frac = float(i) / num_keys
        t_curr = round(t_start + frac * turn_dur, 3)

        # Exakte 2-Phasen-Interpolation durch die 3 JSON-Anker:
        # Phase 1 (frac 0.0 -> 0.5, Frame 10 -> 20): p_init -> p_turn
        # Phase 2 (frac 0.5 -> 1.0, Frame 20 -> 30): p_turn -> p_exit
        if frac <= 0.5:
            sub_p = frac / 0.5
            bx = p_init[0] + sub_p * (p_turn[0] - p_init[0])
            ground_y = p_init[1] + sub_p * (p_turn[1] - p_init[1])
        else:
            sub_p = (frac - 0.5) / 0.5
            bx = p_turn[0] + sub_p * (p_exit[0] - p_turn[0])
            ground_y = p_turn[1] + sub_p * (p_exit[1] - p_turn[1])

        # Dezenter Turf-Hop nur während des Herausspielens in Phase 2 (exakt 0 bei frac=0.5 und frac=1.0)
        if 0.5 < frac < 1.0:
            push_phase = (frac - 0.5) / 0.5
            z_bounce = math.sin(push_phase * math.pi) * (6.0 * p_sc)
        else:
            z_bounce = 0.0

        by = ground_y - z_bounce
        rot = frac * 360.0 * rot_direction

        b_sc = get_step_ball_scale(ground_y, ctx)
        ball_pos_keys.append({"t": t_curr, "x": round(bx, 2), "y": round(by, 2), "ground_y": round(ground_y, 2)})
        ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
        ball_rot_keys.append({"t": t_curr, "r": round(rot, 2)})

    end_ball_pos = (round(p_exit[0], 2), round(p_exit[1], 2))
    return ball_pos_keys, ball_scale_keys, ball_rot_keys, end_ball_pos


def compute_dribble_ball_keys(
    start_pos: Tuple[float, float],
    dx_move: float,
    dy_move: float,
    t_start: float,
    dur: float,
    run_view: str,
    ctx: Any,
    start_ball_pos: Optional[Tuple[float, float]] = None,
    target_end_ball_pos: Optional[Tuple[float, float]] = None,
    action_id: str = "fast_run",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Berechnet perspektivisch kalibrierte Kick-and-Chase Dribbling-Keyframes (synchron zu fast_run Frame 5 & 13)
    und liest die Fuß-Anker ('right' bei Frame 5, 'left' bei Frame 13) direkt aus fast_run.json (SSOT).
    """
    dist_move = max(1e-4, math.hypot(dx_move, dy_move))
    ux = dx_move / dist_move
    uy = dy_move / dist_move

    steps_count = max(8, int(dur * ctx.fps))
    ball_pos_keys = []
    ball_scale_keys = []
    ball_rot_keys = []

    drib_anchors = load_dribble_anchors(ctx.project_root, action_id, run_view)
    anc_r = drib_anchors["right"]
    anc_l = drib_anchors["left"]

    # Exakter ungeblendeter Startwert bei i=0 (elapsed_frames=0.0) für nahtlose C0-Kontinuität
    p_sc_0 = get_player_scale(start_pos[1], ctx.bg_ctx)
    t_phase_0 = (-4.0 / 8.5) % 1.0
    f_blend_0 = 0.5 * (1.0 - math.cos(2.0 * math.pi * (-4.0 / 17.0)))
    anc_dx_0 = (1.0 - f_blend_0) * anc_r[0] + f_blend_0 * anc_l[0]
    anc_dy_0 = (1.0 - f_blend_0) * anc_r[1] + f_blend_0 * anc_l[1]
    surge_0 = (42.0 * (math.sin(t_phase_0 * math.pi) ** 1.2)) * p_sc_0
    raw_x0 = start_pos[0] + anc_dx_0 * p_sc_0 + ux * surge_0
    raw_y0 = start_pos[1] + anc_dy_0 * p_sc_0 + uy * surge_0

    use_start_blend = False
    dx_in = 0.0
    dy_in = 0.0
    if start_ball_pos is not None:
        dist_in = math.hypot(start_ball_pos[0] - raw_x0, start_ball_pos[1] - raw_y0)
        if dist_in < 160.0 * max(0.25, p_sc_0):
            use_start_blend = True
            dx_in = start_ball_pos[0] - raw_x0
            dy_in = start_ball_pos[1] - raw_y0

    last_bx = start_pos[0]
    last_by = start_pos[1]
    prev_fwd_proj: Optional[float] = None
    target_is_ahead = (
        target_end_ball_pos is not None
        and ((target_end_ball_pos[0] - start_pos[0]) * ux + (target_end_ball_pos[1] - start_pos[1]) * uy) > 10.0
    )

    for i in range(steps_count + 1):
        p = float(i) / steps_count
        t_curr = round(t_start + (p * dur), 3)

        player_x = start_pos[0] + p * dx_move
        player_y = start_pos[1] + p * dy_move
        p_sc = get_player_scale(player_y, ctx.bg_ctx)

        # fast_run hat 17 Frames (Kontakte bei Frame 5 [right] und Frame 13 [left] -> alle 8.5 Frames ein Touch)
        elapsed_frames = (t_curr - t_start) * 30.0
        touch_phase = ((elapsed_frames - 4.0) / 8.5) % 1.0
        foot_blend = 0.5 * (1.0 - math.cos(2.0 * math.pi * ((elapsed_frames - 4.0) / 17.0)))

        # Interpolierter Anker zwischen rechtem Fuß (Frame 5) und linkem Fuß (Frame 13) aus fast_run.json
        anc_dx = (1.0 - foot_blend) * anc_r[0] + foot_blend * anc_l[0]
        anc_dy = (1.0 - foot_blend) * anc_r[1] + foot_blend * anc_l[1]

        # Kick-and-Chase Impuls: 0 beim Schuhkontakt, Vorlage-Maximum in der Schrittmitte entlang der Laufrichtung
        kick_surge = math.sin(touch_phase * math.pi) ** 1.2
        surge_px = (42.0 * kick_surge) * p_sc
        z_bounce = math.sin(touch_phase * math.pi) * (16.0 * p_sc)

        if target_end_ball_pos is not None and p > 0.65:
            w_out = ((p - 0.65) / 0.35) ** 2
            surge_px *= (1.0 - w_out)
        else:
            w_out = 0.0

        base_gx = player_x + anc_dx * p_sc + ux * surge_px
        base_gy = player_y + anc_dy * p_sc + uy * surge_px

        if use_start_blend and p < 0.25:
            w_in = (1.0 - (p / 0.25)) ** 2
            base_gx += dx_in * w_in
            base_gy += dy_in * w_in
            z_bounce *= (1.0 - w_in)

        if target_end_ball_pos is not None and w_out > 0.0:
            base_gx = (1.0 - w_out) * base_gx + w_out * target_end_ball_pos[0]
            base_gy = (1.0 - w_out) * base_gy + w_out * target_end_ball_pos[1]
            z_bounce *= (1.0 - w_out)

        # Monotonie-Guard im Handoff-Auslauf: Ball darf beim Übergang in den Schuss nie rückwärts springen
        fwd_proj = (base_gx - start_pos[0]) * ux + (base_gy - start_pos[1]) * uy
        if target_is_ahead and w_out > 0.0 and prev_fwd_proj is not None and fwd_proj < prev_fwd_proj:
            corr = prev_fwd_proj - fwd_proj
            base_gx += ux * corr
            base_gy += uy * corr
            fwd_proj = prev_fwd_proj
        if target_is_ahead and w_out > 0.0 and i > 0 and abs(ux) >= 0.7:
            if (base_gx - last_bx) * ux < 0.0:
                base_gx = last_bx
                fwd_proj = max(fwd_proj, (base_gx - start_pos[0]) * ux + (base_gy - start_pos[1]) * uy)
        prev_fwd_proj = fwd_proj

        cur_x = round(base_gx, 2)
        ground_y = round(base_gy, 2)
        cur_y = round(ground_y - z_bounce, 2)
        b_sc = get_step_ball_scale(ground_y, ctx)
        if abs(dx_move) >= 5.0:
            rot_dir = -1.0 if dx_move < 0.0 else 1.0
        else:
            rot_dir = 1.0 if dy_move >= 0.0 else -1.0
        rot = rot_dir * p * 360.0 * (dist_move / 50.0)

        ball_pos_keys.append({"t": t_curr, "x": cur_x, "y": cur_y, "ground_y": ground_y})
        ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
        ball_rot_keys.append({"t": t_curr, "r": round(rot, 2)})
        last_bx = cur_x
        last_by = cur_y

    return ball_pos_keys, ball_scale_keys, ball_rot_keys, (last_bx, last_by)


def resolve_carry_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Raumgewinn mit Ball (Sprint / Dribbling von start_pos nach target_pos)."""
    actor = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    t_start = state.current_time

    actor_cur_pos = state.entity_positions.get(actor)
    default_start = actor_cur_pos if actor_cur_pos is not None else state.ball_pos
    user_start = resolve_pos_to_screen(step.start_pos, ctx.pitch, default_start)
    if not step.start_pos or (
        actor_cur_pos is not None
        and (
            actor == state.ball_carrier
            or math.hypot(user_start[0] - actor_cur_pos[0], user_start[1] - actor_cur_pos[1]) < 60.0
        )
    ):
        start_pos = default_start
    elif state.mode_timeline and state.ball_pos and actor_cur_pos is None and (step.actor == state.ball_carrier or math.hypot(user_start[0] - state.ball_pos[0], user_start[1] - state.ball_pos[1]) < 60.0):
        start_pos = state.ball_pos
    else:
        start_pos = user_start
    target_pos = resolve_pos_to_screen(
        step.target_pos, ctx.pitch, default_attack_step_target(start_pos, ctx, 120.0)
    )

    dist_px = math.hypot(target_pos[0] - start_pos[0], target_pos[1] - start_pos[1])
    raw_speed = float(step.speed or 5.5)
    speed_px = (raw_speed * 28.0) if raw_speed <= 20.0 else raw_speed
    dur = round(max(0.40, dist_px / max(10.0, speed_px)), 3)

    action_id = step.action_override or "fast_run"
    if not step.action_override and hasattr(ctx.pitch, "screen_to_logical") and dur > 0.1:
        try:
            _cm0 = ctx.pitch.screen_to_logical(float(start_pos[0]), float(start_pos[1]))
            _cm1 = ctx.pitch.screen_to_logical(float(target_pos[0]), float(target_pos[1]))
            _carry_spd_mps = math.hypot(_cm1[0] - _cm0[0], _cm1[1] - _cm0[1]) / max(0.1, dur)
            if _carry_spd_mps >= 2.4:
                from pipeline.core.action_library import select_locomotion_action
                _c_club = getattr(ctx.playbook, "attacking_team", None) or getattr(ctx.playbook, "home_team", None)
                _c_home = getattr(ctx.playbook, "home_team", None)
                _c_kit = getattr(ctx.playbook, "home_kit", "home") if (_c_club == _c_home) else getattr(ctx.playbook, "away_kit", "away")
                _c_fm = getattr(ctx.playbook, "face_mode", None)
                action_id = select_locomotion_action(
                    _carry_spd_mps,
                    project_root=ctx.project_root,
                    club=_c_club,
                    kit=_c_kit,
                    player_id=actor,
                    face_mode=_c_fm,
                    low_speed_action="fast_run",
                )
        except Exception:
            pass
    p_sc = get_player_scale(start_pos[1], ctx.bg_ctx)

    # Blickrichtung basierend auf Bewegungsvektor
    dx_move = target_pos[0] - start_pos[0]
    dy_move = target_pos[1] - start_pos[1]
    prev_carrier_view = state.entity_views.get(actor, "CAM_back")
    target_move_view = resolve_actor_view_from_vectors(
        start_pos,
        target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=prev_carrier_view,
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        target_move_view = step.view_override

    # Drehungs-Logik: 1 Oktant (±45°) nahtloser Wechsel in HUB_RUN, >= 2 Oktanten (>= 90°) regulärer Turn
    turn_setting = getattr(step, "turn_transition", "none")
    needs_carry_turn, forced_carry_turn = should_execute_turn_transition(
        from_view=prev_carrier_view,
        to_view=target_move_view,
        turn_setting=turn_setting,
    )

    carry_t_start = t_start
    if needs_carry_turn:
        t_act, t_view, s_f, e_f, t_dur = resolve_turn_transition(
            project_root=ctx.project_root,
            actor=actor,
            from_view=prev_carrier_view,
            to_view=target_move_view,
            dx=dx_move,
            dy=dy_move,
            fps=ctx.fps,
            forced_action=forced_carry_turn,
            face_mode=getattr(ctx.playbook, "face_mode", None) or (getattr(ctx, "bg_ctx", None) or {}).get("face_mode"),
        )
        state.schedule_actor_action(
            actor=actor,
            action_id=t_act,
            t_start=t_start,
            dur=t_dur,
            start_pos=start_pos,
            target_pos=start_pos,
            view=t_view,
            loop=False,
            start_frame=s_f,
        )
        turn_pos_keys, turn_scale_keys, turn_rot_keys, end_turn_pos = generate_turn_ball_keys(
            project_root=ctx.project_root,
            action_id=t_act,
            view_id=t_view,
            pivot_pos=start_pos,
            p_sc=p_sc,
            ctx=ctx,
            t_start=t_start,
            turn_dur=t_dur,
            s_frame=s_f,
            e_frame=e_f,
            start_ball_pos=state.ball_pos,
        )
        state.add_ball_segment(t_start, round(t_start + t_dur, 3), turn_pos_keys, turn_scale_keys, turn_rot_keys)
        carry_t_start = round(t_start + t_dur, 3)
        state.ball_pos = end_turn_pos
        run_view = compute_relative_turn_view(prev_carrier_view, t_act)
    else:
        if turn_setting in (False, "none", "False", "false") and (not step.view_override or step.view_override in ("auto", "")):
            oct_d = get_octant_distance(prev_carrier_view, target_move_view)
            # For substantial directional carries (>= 60 px, e.g. after an in-place skill whose
            # exit_view differs by 90 deg), always align run_view with the true travel vector
            # rather than crab-running sideways in prev_carrier_view.
            run_view = target_move_view if (oct_d <= 1 or dist_px >= 60.0) else prev_carrier_view
        else:
            run_view = target_move_view

    carry_t_end = round(carry_t_start + dur, 3)
    state.schedule_actor_action(
        actor=actor,
        action_id=action_id,
        t_start=carry_t_start,
        dur=dur,
        start_pos=start_pos,
        target_pos=target_pos,
        view=run_view,
        loop=True
    )

    is_next_header = (
        next_step is not None
        and getattr(next_step, "step_type", "") == "finish"
        and (
            str(getattr(next_step, "finish_type", "") or "").lower() in ("header", "flying_header")
            or "header" in str(getattr(next_step, "action_override", "") or "").lower()
        )
    )
    if is_next_header and not state.mode_timeline:
        # Kein Geisterball am Stürmer-Fuß vor einer Flanke/Kopfball!
        state.aerial_cross_start_t = carry_t_start
        state.current_time = carry_t_end
        state.ball_pos = None
        state.ball_carrier = None
        state.entity_views[actor] = run_view
        return

    next_ball_target = _predict_next_step_ball_target(actor, target_pos, run_view, next_step, state, ctx)
    # Paket F1.6 Rolling Shot Lead-In: Wenn ein Open-Play-Carry direkt in einen Schuss ('finish')
    # mündet, übergibt der Carry den Ball ca. 38-46px VOR dem Kick-Treffpunkt in Laufrichtung,
    # damit der Ball während der Ausholphase kontinuierlich in den Schuss rollt (kein statisches Parken!).
    if (
        next_step is not None
        and getattr(next_step, "step_type", "") == "finish"
        and next_ball_target is not None
    ):
        vx_c = next_ball_target[0] - start_pos[0]
        vy_c = next_ball_target[1] - start_pos[1]
        v_len_c = math.hypot(vx_c, vy_c)
        if v_len_c >= 30.0:
            lead_back = min(46.0, max(35.0, v_len_c * 0.45)) if v_len_c >= 65.0 else (v_len_c * 0.45)
            # Bei kurzem/seitlichem Carry darf lead_back den Ball nie hinter target_pos zurückziehen!
            if dist_px > 1.0:
                ux_m = dx_move / dist_px
                uy_m = dy_move / dist_px
                headroom_ahead = (next_ball_target[0] - target_pos[0]) * ux_m + (next_ball_target[1] - target_pos[1]) * uy_m
                if headroom_ahead > 12.0:
                    lead_back = min(lead_back, max(22.0, headroom_ahead - 10.0))
            next_ball_target = (
                round(next_ball_target[0] - (vx_c / v_len_c) * lead_back, 2),
                round(next_ball_target[1] - (vy_c / v_len_c) * lead_back, 2),
            )
    init_ball_for_carry = state.ball_pos if (state.mode_timeline and state.ball_carrier == actor) else None
    ball_pos_keys, ball_scale_keys, ball_rot_keys, end_dribble_pos = compute_dribble_ball_keys(
        start_pos=start_pos,
        dx_move=dx_move,
        dy_move=dy_move,
        t_start=carry_t_start,
        dur=dur,
        run_view=run_view,
        ctx=ctx,
        start_ball_pos=init_ball_for_carry,
        target_end_ball_pos=next_ball_target,
    )

    # Continuous ball rotation across chained carry segments (no rot reset!)
    if state.mode_timeline and ball_rot_keys:
        _prev_r = (state.mode_timeline[-1].get("anim") or {}).get("rot") or []
        if _prev_r:
            _base_rot = float(_prev_r[-1].get("r", 0.0))
            _first_r = float(ball_rot_keys[0].get("r", 0.0))
            _rot_off = _base_rot - _first_r
            if abs(_rot_off) > 1e-3:
                for _rk in ball_rot_keys:
                    _rk["r"] = round(float(_rk["r"]) + _rot_off, 2)
    state.add_ball_segment(carry_t_start, carry_t_end, ball_pos_keys, ball_scale_keys, ball_rot_keys)

    state.current_time = carry_t_end
    state.ball_pos = end_dribble_pos
    state.ball_carrier = actor
    state.entity_views[actor] = run_view


# ── 3. SKILL STEP ─────────────────────────────────────────────────────────────

def resolve_skill_step(step: PlayStep, state: PlayState, ctx: StepContext):
    """Körpertäuschung / Spin / Chop / Haken."""
    actor = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    t_start = state.current_time
    skill_pos = resolve_pos_to_screen(step.start_pos or step.target_pos, ctx.pitch, state.ball_pos)

    skill_id = step.skill_type or step.action_override or "turn_to_run_r"
    is_fakeshoot = str(skill_id).strip().lower() in ("fakeshoot_l", "fakeshoot_r")
    skill_cfg: Dict[str, Any] = {}
    cfg_path = ctx.project_root / "config" / "actions" / "locomotion" / f"{skill_id}.json"
    if cfg_path.exists():
        try:
            skill_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except Exception:
            skill_cfg = {}

    if is_fakeshoot:
        skill_dur = round(float(get_action_duration(skill_id, 40.0 / 30.0)), 3)
    else:
        skill_dur = 1.0  # SSOT Spin-Dauer (unverändert für bestehende Skills)
    skill_view = determine_step_view(step, 0.0, -1.0, ctx, current_view=state.entity_views.get(actor), default_front="CAM_back")
    p_sc = get_player_scale(skill_pos[1], ctx.bg_ctx)

    if is_fakeshoot:
        exit_view = compute_relative_turn_view(skill_view, skill_id)

        _oct_vecs = {
            "CAM_back": (0.0, -1.0),
            "CAM_back_right": (0.707, -0.707),
            "CAM_side_right": (1.0, 0.0),
            "CAM_front_right": (0.707, 0.707),
            "CAM_front": (0.0, 1.0),
            "CAM_front_left": (-0.707, 0.707),
            "CAM_side_left": (-1.0, 0.0),
            "CAM_back_left": (-0.707, -0.707),
        }
        ux, uy = _oct_vecs.get(exit_view, (1.0 if skill_id == "fakeshoot_l" else -1.0, 0.0))
        fwd_x, fwd_y = _oct_vecs.get(skill_view, (0.0, -1.0))

        timing_cfg = skill_cfg.get("timing") or {}
        f_start = int(timing_cfg.get("frame_start", 1))
        f_end = int(timing_cfg.get("frame_end", 40))
        peak_frame = int(timing_cfg.get("peak_fake_frame", 15))
        total_f = max(1, f_end - f_start + 1)
        p_peak = max(0.1, min(0.9, float(peak_frame - f_start + 1) / float(total_f)))
        t_peak_rel = round(skill_dur * p_peak, 3)

        # Grounded cut-exit displacement from peak_fake_frame..F40 (0px during windup F1..F15)
        cut_step_dist = 28.0 * p_sc
        dx_cut = round(ux * cut_step_dist, 2)
        dy_cut = round(uy * cut_step_dist, 2)
        end_player_pos = (round(skill_pos[0] + dx_cut, 2), round(skill_pos[1] + dy_cut, 2))
        player_routes = [
            {"t": 0.0, "x": 0.0, "y": 0.0},
            {"t": t_peak_rel, "x": 0.0, "y": 0.0},
            {"t": round(t_peak_rel + (skill_dur - t_peak_rel) * 0.55, 3), "x": round(dx_cut * 0.45, 2), "y": round(dy_cut * 0.45, 2)},
            {"t": skill_dur, "x": dx_cut, "y": dy_cut},
        ]

        state.schedule_actor_action(
            actor=actor,
            action_id=skill_id,
            t_start=t_start,
            dur=skill_dur,
            start_pos=skill_pos,
            target_pos=end_player_pos,
            view=skill_view,
            loop=False,
            routes=player_routes,
        )
        state.entity_views[actor] = exit_view

        # Continuous ball rotation from previous segment (no rot reset!)
        prev_rot = 0.0
        if state.mode_timeline:
            _prev_r = (state.mode_timeline[-1].get("anim") or {}).get("rot") or []
            if _prev_r:
                prev_rot = float(_prev_r[-1].get("r", 0.0))

        # Ball sits clearly IN FRONT of the plant foot (fwd_lead, measured in sprite space
        # against F15 sole at y=-36px from start_anchor) and on the faking-foot side (-exit)
        # during F1..peak_fake_frame so the player NEVER stands on top of the ball;
        # then hooks cleanly across in front of the forefoot (F40 toe at +71px) into the cut-exit.
        fwd_lead = 76.0 * p_sc
        fake_side_off = 32.0 * p_sc
        peak_ball_x = skill_pos[0] + fwd_x * fwd_lead - ux * fake_side_off
        peak_ball_y = skill_pos[1] + fwd_y * fwd_lead - uy * fake_side_off

        exit_fwd_lead = 36.0 * p_sc
        exit_side_lead = cut_step_dist + 115.0 * p_sc
        exit_ball_x = skill_pos[0] + fwd_x * exit_fwd_lead + ux * exit_side_lead
        exit_ball_y = skill_pos[1] + fwd_y * exit_fwd_lead + uy * exit_side_lead

        p0 = state.ball_pos if (state.mode_timeline and state.ball_pos is not None) else (
            skill_pos[0] + fwd_x * fwd_lead - ux * (fake_side_off * 0.25),
            skill_pos[1] + fwd_y * fwd_lead - uy * (fake_side_off * 0.25),
        )
        spin_sign = 1.0 if ux >= 0.0 else -1.0

        ball_pos_keys = []
        ball_scale_keys = []
        ball_rot_keys = []
        n_keys = 12
        for i in range(n_keys + 1):
            p = float(i) / n_keys
            t_curr = round(t_start + (p * skill_dur), 3)
            if p <= p_peak:
                u = p / p_peak
                cur_x = p0[0] + (peak_ball_x - p0[0]) * u
                cur_y = p0[1] + (peak_ball_y - p0[1]) * u
                rot = prev_rot + spin_sign * (u * 90.0)
            else:
                u = (p - p_peak) / max(1e-6, 1.0 - p_peak)
                # Smooth acceleration into cut-exit (no artificial braking to ~0 at F40!)
                u_accel = math.pow(u, 1.1)
                cur_x = peak_ball_x + (exit_ball_x - peak_ball_x) * u_accel
                cur_y = peak_ball_y + (exit_ball_y - peak_ball_y) * u_accel
                rot = prev_rot + spin_sign * (90.0 + u_accel * 450.0)
            b_sc = get_step_ball_scale(cur_y, ctx)
            ball_pos_keys.append({"t": t_curr, "x": round(cur_x, 2), "y": round(cur_y, 2), "ground_y": round(cur_y, 2)})
            ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
            ball_rot_keys.append({"t": t_curr, "r": round(rot, 2)})

        state.add_ball_segment(t_start, t_start + skill_dur, ball_pos_keys, ball_scale_keys, ball_rot_keys)
        state.current_time = round(t_start + skill_dur, 3)
        state.ball_pos = (ball_pos_keys[-1]["x"], ball_pos_keys[-1]["y"])
        state.ball_carrier = actor
        return

    state.schedule_actor_action(
        actor=actor,
        action_id=skill_id,
        t_start=t_start,
        dur=skill_dur,
        start_pos=skill_pos,
        target_pos=skill_pos,
        view=skill_view,
        loop=False
    )

    anc_1 = None
    anc_2 = None
    if skill_cfg:
        try:
            anc_dict = skill_cfg.get("anchors_by_view", {}).get(skill_view, {}).get("anchors", {})
            if "right" in anc_dict and "left" in anc_dict:
                c1 = anc_dict["right"] if "r" in skill_id else anc_dict["left"]
                c2 = anc_dict["left"] if "r" in skill_id else anc_dict["right"]
                anc_1 = ((float(c1["x"]) - 512.0) * p_sc, (float(c1["y"]) - 900.0) * p_sc)
                anc_2 = ((float(c2["x"]) - 512.0) * p_sc, (float(c2["y"]) - 900.0) * p_sc)
        except Exception:
            pass

    if anc_1 and anc_2:
        p1 = (skill_pos[0] + anc_1[0], skill_pos[1] + anc_1[1])
        p2 = (skill_pos[0] + anc_2[0], skill_pos[1] + anc_2[1])
        lead_dir = 1.0 if "r" in skill_id else -1.0
        p3 = (p2[0] + lead_dir * 35.0 * p_sc, p2[1] + 15.0 * p_sc)

        p_start_ball = state.ball_pos if state.ball_pos is not None else p1
        spin_keys = 10
        ball_pos_keys = []
        ball_scale_keys = []
        ball_rot_keys = []

        for i in range(spin_keys + 1):
            p = float(i) / spin_keys
            t_curr = round(t_start + (p * skill_dur), 3)
            if p <= 0.35:
                sub_p = p / 0.35
                cur_x = p_start_ball[0] + (p1[0] - p_start_ball[0]) * sub_p
                cur_y = p_start_ball[1] + (p1[1] - p_start_ball[1]) * sub_p
                rot = sub_p * 120.0 * lead_dir
            elif p <= 0.65:
                sub_p = (p - 0.35) / 0.30
                cur_x = p1[0] + (p2[0] - p1[0]) * sub_p
                cur_y = p1[1] + (p2[1] - p1[1]) * sub_p
                rot = (120.0 + sub_p * 240.0) * lead_dir
            else:
                sub_p = (p - 0.65) / 0.35
                cur_x = p2[0] + (p3[0] - p2[0]) * sub_p
                cur_y = p2[1] + (p3[1] - p2[1]) * sub_p
                rot = (360.0 + sub_p * 360.0) * lead_dir

            b_sc = get_step_ball_scale(cur_y, ctx)
            ball_pos_keys.append({"t": t_curr, "x": round(cur_x, 2), "y": round(cur_y, 2), "ground_y": round(cur_y, 2)})
            ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
            ball_rot_keys.append({"t": t_curr, "r": round(rot, 2)})

        state.add_ball_segment(t_start, t_start + skill_dur, ball_pos_keys, ball_scale_keys, ball_rot_keys)
        state.current_time = round(t_start + skill_dur, 3)
        state.ball_pos = (round(p3[0], 2), round(p3[1], 2))
        state.ball_carrier = actor
    else:
        # Ball bewegt sich im Halbkreis um den Standfuß
        r_chop = 22.0 * p_sc
        b_sc = get_step_ball_scale(skill_pos[1], ctx)

        spin_keys = 6
        ball_pos_keys = []
        ball_scale_keys = []
        ball_rot_keys = []

        chop_dir = -1.0 if ("_l" in skill_id or "left" in getattr(step, "view", "")) else 1.0
        for i in range(spin_keys + 1):
            p = float(i) / spin_keys
            t_curr = round(t_start + (p * skill_dur), 3)
            angle = math.pi * p
            bx = skill_pos[0] + math.sin(angle) * (r_chop * chop_dir)
            by = skill_pos[1] + (p * 5.0)
            ball_pos_keys.append({"t": t_curr, "x": round(bx, 2), "y": round(by, 2), "ground_y": round(by, 2)})
            ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
            ball_rot_keys.append({"t": t_curr, "r": round(chop_dir * p * 720.0, 2)})

        state.add_ball_segment(t_start, t_start + skill_dur, ball_pos_keys, ball_scale_keys, ball_rot_keys)
        state.current_time = round(t_start + skill_dur, 3)
        state.ball_pos = (round(skill_pos[0], 2), round(skill_pos[1] + 5.0, 2))
        state.ball_carrier = actor


def resolve_turn_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Explizite Körperdrehung (turn_to_run_l, turn_to_run_r, fast_turn_180).
    Ermöglicht dem Regisseur die exakte Choreographie für jeden Akteur.
    Führt bei Ballbesitz den Ball dynamisch entlang der SSOT-Anchors (start -> turn -> exit).
    """
    actor = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    default_start = state.entity_positions.get(actor, state.ball_pos)
    turn_pos = resolve_pos_to_screen(step.start_pos or step.target_pos, ctx.pitch, default_start)

    # Prüfen, ob Akteur den Ball führt
    b_dist = math.hypot(turn_pos[0] - state.ball_pos[0], turn_pos[1] - state.ball_pos[1]) if state.ball_pos else 999.0
    has_ball = (state.ball_carrier == actor) or (b_dist < 60.0)

    if has_ball:
        t_start = state.current_time
    else:
        # Off-ball Player: startet sofort, sobald die eigene Voraktion abgeschlossen ist!
        t_start = state.entity_end_times.get(actor, state.current_time)

    # Die Drehung (Spin) wird STRIKT in der vorherigen Perspektive (from_view) ausgeführt!
    from_view = state.entity_views.get(actor, "CAM_back")

    # Ermitteln welche Turn-Action gewünscht ist
    turn_action_req = step.action_override or "turn_to_run_r"

    # Ziel-Perspektive NACH der Drehung (exklusiv für Folge-Aktionen):
    target_view_req = getattr(step, "target_view", None) or getattr(step, "view_override", None)
    if target_view_req and target_view_req not in ("auto", None, ""):
        to_view = target_view_req
    else:
        # Berechne die Zielperspektive basierend auf 8-Kamera-Oktanten und Drehrichtung:
        to_view = compute_relative_turn_view(from_view, turn_action_req)

    target_dx = 50.0 if "right" in to_view.lower() else (-50.0 if "left" in to_view.lower() else 0.0)

    actual_action, turn_view, s_frame, e_frame, turn_dur = resolve_turn_transition(
        project_root=ctx.project_root,
        actor=actor,
        from_view=from_view,
        to_view=to_view,
        dx=target_dx,
        dy=0.0,
        fps=ctx.fps,
        forced_action=turn_action_req,
        face_mode=getattr(ctx.playbook, "face_mode", None) or (getattr(ctx, "bg_ctx", None) or {}).get("face_mode"),
    )

    if step.duration:
        turn_dur = float(step.duration)

    # Actor plant die Drehung ein
    state.schedule_actor_action(
        actor=actor,
        action_id=actual_action,
        t_start=t_start,
        dur=turn_dur,
        start_pos=turn_pos,
        target_pos=turn_pos,
        view=turn_view,
        loop=False,
        start_frame=s_frame,
    )

    # Neue Blickrichtung nach der Drehung setzen: Exklusiv aus to_view
    post_view = to_view

    if has_ball:
        p_sc = get_player_scale(turn_pos[1], ctx.bg_ctx)
        next_kick_pos = _predict_next_step_ball_target(actor, turn_pos, post_view, next_step, state, ctx)
        turn_pos_keys, turn_scale_keys, turn_rot_keys, end_turn_pos = generate_turn_ball_keys(
            project_root=ctx.project_root,
            action_id=actual_action,
            view_id=turn_view,
            pivot_pos=turn_pos,
            p_sc=p_sc,
            ctx=ctx,
            t_start=t_start,
            turn_dur=turn_dur,
            s_frame=s_frame,
            e_frame=e_frame,
            start_ball_pos=state.ball_pos,
            exit_ball_pos=next_kick_pos,
        )
        state.add_ball_segment(t_start, round(t_start + turn_dur, 3), turn_pos_keys, turn_scale_keys, turn_rot_keys)
        state.ball_pos = end_turn_pos
        state.ball_carrier = actor

    state.entity_views[actor] = post_view
    state.entity_positions[actor] = turn_pos
    if has_ball:
        state.current_time = round(t_start + turn_dur, 3)


# ── 7. RUN STEP ───────────────────────────────────────────────────────────────

def resolve_run_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Expliziter Laufweg / Freilauf eines beliebigen Akteurs (mit oder ohne Ball).
    Ermöglicht dem Regisseur volle Kontrolle über Passempfänger, Stürmer, Flügelspieler und Abwehrspieler.
    """
    actor = resolve_actor_id(step.actor, ctx.playbook, default_role="striker")

    if actor in state.entity_positions:
        default_start = state.entity_positions[actor]
    else:
        default_start = (1280.0, 720.0)

    start_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, default_start)
    target_pos = resolve_pos_to_screen(
        step.target_pos, ctx.pitch, default_attack_step_target(start_pos, ctx, 120.0)
    )

    dx = round(target_pos[0] - start_pos[0], 2)
    dy = round(target_pos[1] - start_pos[1], 2)
    dist_px = math.hypot(dx, dy)
    # Recover real start_pos if a serialized run has degenerate start_pos == target_pos
    if dist_px < 2.0 and actor in state.entity_positions:
        _prev_pos = state.entity_positions[actor]
        _prev_d = math.hypot(target_pos[0] - _prev_pos[0], target_pos[1] - _prev_pos[1])
        if _prev_d >= 2.0:
            start_pos = _prev_pos
            dx = round(target_pos[0] - start_pos[0], 2)
            dy = round(target_pos[1] - start_pos[1], 2)
            dist_px = _prev_d

    # Ballführung prüfen
    b_dist = math.hypot(start_pos[0] - state.ball_pos[0], start_pos[1] - state.ball_pos[1]) if state.ball_pos else 999.0
    has_ball = (state.ball_carrier == actor) and (b_dist < 180.0)

    # Rebound-Einlauf-Synchronisation:
    # Wenn dieser `run`-Step direkt vor einem Rebound-Tap-In steht, startet der Abstauber
    # unmittelbar nach dem Urschuss (t_kick_1) und erreicht target_pos exakt bei (t_rebound - contact_sec),
    # sodass der Fußkontakt des Tap-Ins ohne 400ms Pause exakt bei t_rebound eintrifft!
    rebound_info = getattr(state, "rebound_info", None)
    is_rebound_run_in = (
        bool(getattr(state, "is_rebound_sequence", False))
        and rebound_info is not None
        and (not has_ball)
        and next_step is not None
        and getattr(next_step, "step_type", None) == "finish"
    )
    if dist_px < 2.0:
        # Degenerate 0-px run: actor is already at target_pos -> skip empty run without losing next finish
        if is_rebound_run_in:
            state.rebound_direct_finish = {
                "shooter": actor,
                "t_rebound": float(rebound_info["t_rebound"]),
                "t_finish_start": float(state.entity_end_times.get(actor, float(rebound_info["t_rebound"]))),
                "ball_contact_pos": rebound_info["reb_target"],
            }
        return
    if is_rebound_run_in:
        t_kick_1 = float(rebound_info["t_kick_1"])
        t_rebound = float(rebound_info["t_rebound"])
        reb_target = rebound_info["reb_target"]
        nf_type = str(getattr(next_step, "finish_type", None) or "tap_in").lower()
        nf_foot = getattr(next_step, "finish_foot", None) or "right"
        if getattr(next_step, "action_override", None):
            nf_action = next_step.action_override
        elif nf_type in ("tap_in", "tapin", "square_finish"):
            nf_action = "pass_l" if nf_foot in ("left", "l") else "pass_r"
        else:
            nf_action = "powershot_l" if nf_foot in ("left", "l") else "powershot_r"
        run_view_est = resolve_actor_view_from_vectors(
            start_pos, target_pos, camera_view=ctx.view_id_str,
            fallback_view="CAM_back", use_eight_way=is_eight_way_active(ctx),
        )
        tapin_contact_sec, _ = load_action_contact_timing(ctx.project_root, actor, nf_action, run_view_est)
        t_gk_contact = float(rebound_info.get("t_contact", t_kick_1))
        # Menschliche Reaktionszeit nach dem Torwart-Abpraller (0.10 s), damit der Spieler
        # nicht hellseherisch VOR dem GK-Block losläuft.
        t_react_start = round(t_gk_contact + 0.10, 3)
        # Wenn derselbe Spieler nach dem 1. Abschluss (z. B. Kopfball) zum Nachschuss startet,
        # kürze nur den Teil der 1. Abschluss-Action, der NACH t_react_start liegt.
        if actor == rebound_info.get("first_shooter"):
            _acts_list = state.entity_actions.get(actor) or []
            if _acts_list:
                _last_a = _acts_list[-1]
                _la_start = round(sum(float(a.get("duration_sec", 0.0) or 0.0) for a in _acts_list[:-1]), 3)
                _la_dur = float(_last_a.get("duration_sec", 0.0) or 0.0)
                _trim_end = round(max(t_kick_1 + 0.22, t_react_start), 3)
                if _la_start + _la_dur > _trim_end + 0.05 and _trim_end > _la_start + 0.25:
                    _new_dur = round(_trim_end - _la_start, 3)
                    _last_a["duration_sec"] = _new_dur
                    _r_list = _last_a.get("routes") or []
                    if _r_list:
                        _last_r = dict(_r_list[-1])
                        _last_r["t"] = _new_dur
                        _last_a["routes"] = [r for r in _r_list if float(r.get("t", 0.0)) < _new_dur - 1e-4] + [_last_r]
                    state.entity_end_times[actor] = round(_la_start + _new_dur, 3)
        earliest_actor_t = float(state.entity_end_times.get(actor, 0.0))
        t_finish_start = round(max(t_react_start + 0.35, t_rebound - tapin_contact_sec), 3)
        # Realistische Sprintdauer aus Weltmetern (~7.5 m/s, max 0.90s), statt hart auf 0.25s zu komprimieren!
        _run_dist_m = None
        if hasattr(ctx.pitch, "screen_to_logical"):
            try:
                _rlx1, _rly1 = ctx.pitch.screen_to_logical(float(start_pos[0]), float(start_pos[1]))
                _rlx2, _rly2 = ctx.pitch.screen_to_logical(float(target_pos[0]), float(target_pos[1]))
                _run_dist_m = math.hypot(float(_rlx2) - float(_rlx1), float(_rly2) - float(_rly1))
            except Exception:
                _run_dist_m = None
        if _run_dist_m is not None and _run_dist_m > 0.5:
            ideal_run_dur = round(max(0.35, min(0.90, _run_dist_m / 7.5)), 3)
        else:
            raw_speed = float(step.speed or 6.5)
            speed_px = (raw_speed * 28.0) if raw_speed <= 20.0 else raw_speed
            ideal_run_dur = round(max(0.35, min(0.90, dist_px / max(180.0, speed_px))), 3)
        if actor == rebound_info.get("first_shooter"):
            t_run_start = round(max(earliest_actor_t, t_react_start), 3)
        else:
            t_run_start = round(max(earliest_actor_t, min(t_gk_contact + 0.05, t_finish_start - ideal_run_dur)), 3)
        if t_finish_start < t_run_start + ideal_run_dur:
            t_finish_start = round(t_run_start + ideal_run_dur, 3)
        dur = round(max(ideal_run_dur, t_finish_start - t_run_start), 3)
        t_start = t_run_start
        state.last_run_actual_start = t_run_start
    is_rebound_support_run = (
        bool(getattr(state, "is_rebound_sequence", False))
        and rebound_info is not None
        and (not has_ball)
        and (not is_rebound_run_in)
    )
    if not is_rebound_run_in:
        raw_speed = float(step.speed or 5.5)
        if step.duration:
            dur = float(step.duration)
        elif is_rebound_support_run and hasattr(ctx.pitch, "screen_to_logical"):
            # View-invariante FIFA-Meter-Laufzeit für Rebound-Nachsetzer (verhindert 10.5+ m/s
            # auf dem perspektivisch verkürzten fernen Flügel und synchronisiert act12/act3).
            _reb_run_m = None
            try:
                _rlx1, _rly1 = ctx.pitch.screen_to_logical(float(start_pos[0]), float(start_pos[1]))
                _rlx2, _rly2 = ctx.pitch.screen_to_logical(float(target_pos[0]), float(target_pos[1]))
                _reb_run_m = math.hypot(float(_rlx2) - float(_rlx1), float(_rly2) - float(_rly1))
            except Exception:
                _reb_run_m = None
            if _reb_run_m is not None and _reb_run_m > 0.5:
                _target_mps = min(7.0, max(6.0, raw_speed))
                dur = round(max(0.45, _reb_run_m / _target_mps), 3)
            else:
                speed_px = (raw_speed * 28.0) if raw_speed <= 20.0 else raw_speed
                dur = round(max(0.35, dist_px / max(10.0, speed_px)), 3)
        else:
            speed_px = (raw_speed * 28.0) if raw_speed <= 20.0 else raw_speed
            dur = round(max(0.35, dist_px / max(10.0, speed_px)), 3)

        if has_ball:
            t_start = state.current_time
        elif is_rebound_support_run:
            # Startet unmittelbar mit dem GK-Abklatscher (menschliche Antizipation, nicht Sekunden vorher)
            # und lässt die volle FIFA-Laufzeit auslaufen, sodass GK & Nachsetzer synchron bleiben.
            t_gk_c = float(rebound_info.get("t_contact", state.current_time))
            earliest_actor_t = float(state.entity_end_times.get(actor, 0.0))
            t_start = round(max(earliest_actor_t, t_gk_c - 0.10), 3)
        elif state.mode_timeline and float(state.mode_timeline[-1].get("t_end", 0.0)) > 0.05:
            # Empfänger-Einlauf vorziehen: bereits während des Zuspiels / der Ablage anlaufen,
            # statt reglos im idle zu warten bis der Ball bereits da ist.
            t_layoff_arrive = float(state.mode_timeline[-1]["t_end"])
            earliest_actor_t = float(state.entity_end_times.get(actor, 0.0))
            if earliest_actor_t < t_layoff_arrive:
                t_start = round(max(earliest_actor_t, t_layoff_arrive - dur - 0.15), 3)
            else:
                t_start = earliest_actor_t
        else:
            t_start = state.entity_end_times.get(actor, state.current_time)

    if step.action_override:
        action_id = step.action_override
    elif dist_px < 5.0:
        action_id = "idle"
    elif not has_ball and not is_rebound_run_in and (raw_speed < 1.35 or dist_px < 40.0) and raw_speed <= 4.5:
        # Paket F1.5 Anti-Treadmill: Minimale Wegstrecke (< 40px) oder Schrittgeschwindigkeit (< 1.35 m/s)
        # bleibt sauber auf idle, statt auf der Stelle zu joggen.
        action_id = "idle"
    else:
        action_id = "fast_run"
        # Paket F1.5: Moderater Off-Ball Support-Lauf (1.35..4.5 m/s & >= 40px) nutzt 'jog' statt 'fast_run',
        # sofern der Sprite gerendert vorliegt; sonst automatischer Fallback auf 'fast_run'.
        if not has_ball and not is_rebound_run_in and 1.35 <= raw_speed <= 4.5 and dist_px >= 40.0:
            from pipeline.core.action_library import has_rendered_action_sprite
            act_cfg = load_player_config(actor, ctx.project_root)
            act_club = act_cfg.get("club_id") or getattr(ctx.playbook, "home_team", "") or ""
            act_kit = act_cfg.get("kit_id") or getattr(ctx.playbook, "home_kit", "home") or "home"
            if has_rendered_action_sprite(ctx.project_root, act_club, act_kit, actor, "jog"):
                action_id = "jog"

    # Blickrichtung: Striktes Regisseur-Override, falls gewählt!
    prev_view = state.entity_views.get(actor, "CAM_back")
    target_run_view = resolve_actor_view_from_vectors(
        start_pos,
        target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=prev_view,
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        target_run_view = step.view_override

    # Drehungs-Logik: 1 Oktant (±45°) nahtloser Wechsel in HUB_RUN, >= 2 Oktanten (>= 90°) regulärer Turn
    turn_setting = getattr(step, "turn_transition", "none")
    needs_run_turn, forced_run_turn = should_execute_turn_transition(
        from_view=prev_view,
        to_view=target_run_view,
        turn_setting=turn_setting,
    )

    run_t_start = t_start
    if needs_run_turn and dist_px > 15.0:
        t_act, t_view, s_f, e_f, t_dur = resolve_turn_transition(
            project_root=ctx.project_root,
            actor=actor,
            from_view=prev_view,
            to_view=target_run_view,
            dx=dx,
            dy=dy,
            fps=ctx.fps,
            forced_action=forced_run_turn,
            face_mode=getattr(ctx.playbook, "face_mode", None) or (getattr(ctx, "bg_ctx", None) or {}).get("face_mode"),
        )
        state.schedule_actor_action(
            actor=actor,
            action_id=t_act,
            t_start=t_start,
            dur=t_dur,
            start_pos=start_pos,
            target_pos=start_pos,
            view=t_view,
            loop=False,
            start_frame=s_f,
        )
        run_t_start = round(t_start + t_dur, 3)
        run_view = compute_relative_turn_view(prev_view, t_act)
    else:
        if turn_setting in (False, "none", "False", "false") and (not step.view_override or step.view_override in ("auto", "")):
            oct_d = get_octant_distance(prev_view, target_run_view)
            run_view = target_run_view if oct_d <= 1 else prev_view
        else:
            run_view = target_run_view

    state.schedule_actor_action(
        actor=actor,
        action_id=action_id,
        t_start=run_t_start,
        dur=dur,
        start_pos=start_pos,
        target_pos=target_pos,
        view=run_view,
        loop=(action_id != "idle")
    )

    if is_rebound_support_run and next_step is not None and getattr(next_step, "step_type", None) in ("pass", "flank"):
        t_arr_pass = round(run_t_start + dur, 3)
        if state.mode_timeline:
            _last_b_end = float(state.mode_timeline[-1].get("t_end", 0.0))
            if t_arr_pass > _last_b_end + 0.01:
                _last_pts = (state.mode_timeline[-1].get("anim") or {}).get("pos") or []
                _bx_h = float(_last_pts[-1]["x"]) if _last_pts else float(target_pos[0])
                _by_h = float(_last_pts[-1]["y"]) if _last_pts else float(target_pos[1])
                _bgy_h = float(_last_pts[-1].get("ground_y", _by_h)) if _last_pts else _by_h
                _b_sc = get_ball_scale(_bgy_h, ctx.bg_ctx)
                _hold_d = round(t_arr_pass - _last_b_end, 3)
                state.add_ball_segment(
                    _last_b_end,
                    t_arr_pass,
                    [
                        {"t": 0.0, "x": round(_bx_h, 2), "y": round(_by_h, 2), "ground_y": round(_bgy_h, 2)},
                        {"t": _hold_d, "x": round(_bx_h, 2), "y": round(_by_h, 2), "ground_y": round(_bgy_h, 2)},
                    ],
                    [{"t": 0.0, "s": _b_sc}, {"t": _hold_d, "s": _b_sc}],
                    [{"t": 0.0, "r": 0.0}, {"t": _hold_d, "r": 0.0}],
                    prop_mode_id="ball_still",
                )
        state.current_time = max(float(state.current_time), t_arr_pass)

    if is_rebound_run_in:
        t_arr_finish = round(run_t_start + dur, 3)
        state.current_time = t_arr_finish
        state.rebound_direct_finish = {
            "shooter": actor,
            "t_rebound": float(rebound_info["t_rebound"]),
            "t_finish_start": t_arr_finish,
            "ball_contact_pos": rebound_info["reb_target"],
            "contact_sec": tapin_contact_sec,
        }

    if has_ball and dist_px > 5.0 and action_id != "idle":
        next_ball_target = _predict_next_step_ball_target(actor, target_pos, run_view, next_step, state, ctx)
        init_ball_for_run = state.ball_pos if (state.mode_timeline and state.ball_carrier == actor) else None
        ball_pos_keys, ball_scale_keys, ball_rot_keys, end_dribble_pos = compute_dribble_ball_keys(
            start_pos=start_pos,
            dx_move=dx,
            dy_move=dy,
            t_start=t_start,
            dur=dur,
            run_view=run_view,
            ctx=ctx,
            start_ball_pos=init_ball_for_run,
            target_end_ball_pos=next_ball_target,
        )
        state.add_ball_segment(t_start, round(t_start + dur, 3), ball_pos_keys, ball_scale_keys, ball_rot_keys)
        state.ball_pos = end_dribble_pos
        state.ball_carrier = actor

    if has_ball:
        state.current_time = round(t_start + dur, 3)
    state.entity_positions[actor] = target_pos
    state.entity_views[actor] = run_view


# ── 8. IDLE STEP ──────────────────────────────────────────────────────────────

def resolve_idle_step(step: PlayStep, state: PlayState, ctx: StepContext):
    """Explizites Innehalten / Positionieren eines Akteurs."""
    actor = resolve_actor_id(step.actor, ctx.playbook, default_role="striker")
    has_ball = (state.ball_carrier == actor)

    if has_ball:
        t_start = state.current_time
    else:
        t_start = state.entity_end_times.get(actor, state.current_time)

    dur = float(step.duration or 1.0)

    default_start = state.entity_positions.get(actor, state.ball_pos)
    pos = resolve_pos_to_screen(step.start_pos or step.target_pos, ctx.pitch, default_start)

    view = step.view_override if (step.view_override and step.view_override not in ("auto", None, "")) else state.entity_views.get(actor, "CAM_back")

    state.schedule_actor_action(
        actor=actor,
        action_id=step.action_override or "idle",
        t_start=t_start,
        dur=dur,
        start_pos=pos,
        target_pos=pos,
        view=view,
        loop=True
    )

    if has_ball:
        state.current_time = round(t_start + dur, 3)
    state.entity_positions[actor] = pos
    state.entity_views[actor] = view

