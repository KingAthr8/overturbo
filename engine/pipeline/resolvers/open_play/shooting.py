"""Layer 2: Shooting and rebound finish step resolvers."""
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

def resolve_initial_rebound_shot(step: PlayStep, state: PlayState, ctx: StepContext) -> Dict[str, Any]:
    """Initialer Torschuss bei einem Abstauber / Rebound:
    Der Schütze zieht ab, der Torwart wehrt nach vorne ab (gk_block_short oder Hechtparade),
    der Ball springt an die Rebound-Koordinate im Strafraum, und der Torwart friert regungslos
    am Boden ein (Keeper Freeze Rule), während der Nachschuss-Schütze bereits einläuft.
    """
    shooter = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    gk_actor = resolve_actor_id(step.secondary_actor, ctx.playbook, default_role="gk")
    t_start = state.current_time

    shooter_cur_pos = state.entity_positions.get(shooter)
    if step.start_pos:
        shot_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, shooter_cur_pos or state.ball_pos or (1280.0, 720.0))
    elif shooter_cur_pos:
        shot_pos = shooter_cur_pos
    elif state.mode_timeline and state.ball_pos:
        shot_pos = state.ball_pos
    else:
        shot_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos or (1280.0, 720.0))

    # Harter Strafraum-/Fünfer-Clamp vor dem Torwart:
    # Bei Rebound-/Abstauber-Nachschüssen realistische Fünfer-Zone (>= 3.2 m vor Torlinie),
    # damit der Spieler nicht während volley_r / tap_in 150px rückwärts vom Tor weggleitet!
    _is_reb_finish_pos = bool(getattr(state, "is_rebound_sequence", False) and getattr(state, "rebound_info", None))
    _min_goal_clearance_m = 3.2 if _is_reb_finish_pos else 8.0
    if hasattr(ctx.pitch, "screen_to_logical"):
        try:
            _slx_c, _sly_c = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
            _gx_c = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            _dir_c = 1.0 if _gx_c > 0 else -1.0
            if abs(_gx_c - _slx_c) < _min_goal_clearance_m and abs(_sly_c) <= 14.0:
                _slx_c = _gx_c - _dir_c * _min_goal_clearance_m
                shot_pos = ctx.pitch.logical_to_screen(_slx_c, _sly_c)
        except Exception:
            pass
    # Wenn der Nachschuss-Schütze gerade erst an den Rebound-Punkt gelaufen ist, dort sauber abschließen
    # statt mit einem Positions-Sprung wegzurutschen.
    if _is_reb_finish_pos and shooter_cur_pos is not None:
        if math.hypot(float(shot_pos[0]) - float(shooter_cur_pos[0]), float(shot_pos[1]) - float(shooter_cur_pos[1])) <= 35.0:
            shot_pos = shooter_cur_pos

    f_type = (step.finish_type or "power").lower()
    raw_finish_foot = str(getattr(step, "finish_foot", "") or "").strip().lower()
    if raw_finish_foot in ("left", "l", "right", "r"):
        f_foot = "left" if raw_finish_foot in ("left", "l") else "right"
    else:
        from pipeline.core.common import resolve_player_preferred_foot
        _club_hint = getattr(ctx.playbook, "attacking_team", None) if hasattr(ctx, "playbook") else None
        f_foot = resolve_player_preferred_foot(ctx.project_root, shooter, club_id=_club_hint)
    if f_type in ("header", "flying_header"):
        f_action = "header"
    elif f_type == "volley":
        f_action = "volley_l" if f_foot == "left" else "volley_r"
    elif f_type in ("tap_in", "tapin", "square_finish"):
        f_action = "pass_l" if f_foot == "left" else "pass_r"
    elif f_type == "chip":
        f_action = "chip_l" if f_foot == "left" else "chip_r"
    elif f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick"):
        f_action = "scissor_kick_l" if f_foot == "left" else "scissor_kick_r"
    else:
        f_action = "powershot_l" if f_foot == "left" else "powershot_r"
    if step.action_override:
        f_action = step.action_override

    shooter_view = determine_step_view(
        step, 0.0, -1.0, ctx, current_view=state.entity_views.get(shooter), default_front="CAM_back"
    )
    contact_sec, contact_anc = load_action_contact_timing(
        ctx.project_root, shooter, f_action, shooter_view
    )
    t_kick = round(t_start + contact_sec, 3)
    shot_act_dur = get_action_duration(f_action, round(contact_sec + 0.77, 3))
    state.schedule_actor_action(
        actor=shooter,
        action_id=f_action,
        t_start=t_start,
        dur=shot_act_dur,
        start_pos=shot_pos,
        target_pos=shot_pos,
        view=shooter_view,
        loop=False
    )

    p_sc = get_player_scale(shot_pos[1], ctx.bg_ctx)
    from pipeline.playbook_helpers import get_action_contact_screen_offset
    anc_x, anc_y = get_action_contact_screen_offset(
        f_action, shooter_view, p_sc, ctx.project_root / "config" / "actions"
    )
    if "header" in str(f_action).lower():
        # Kopfbälle exakt an die reale Kopf-Koordinate (Stirn/Scheitel) des gecachten Sprites binden
        try:
            from PIL import Image as _PILImage
            import numpy as _np
            _act_cfg_p = ctx.project_root / "config" / "actions" / "shoots" / "header.json"
            _act_cfg = json.loads(_act_cfg_p.read_text(encoding="utf-8-sig")) if _act_cfg_p.is_file() else {}
            _cframe = int((_act_cfg.get("timing") or {}).get("contact_frame", 30))
            _s_anc = ((_act_cfg.get("anchors_by_view") or {}).get(shooter_view) or {}).get("start_anchor") or {}
            _sole_x = float(_s_anc.get("x", 515.2))
            _sole_y = float(_s_anc.get("y", 749.2))
            _cw = float(_s_anc.get("canvas_w", 1024.0))
            _ch = float(_s_anc.get("canvas_h", 1080.0))
            from config.path_resolver import resolve_actions_output_dir
            from engine.pipeline.core.action_playback import resolve_source_action

            _club_atk = getattr(ctx.playbook, "attacking_team", None) or getattr(ctx.playbook, "home_team", "")
            _kit_atk = getattr(ctx.playbook, "home_kit", "home")
            _eff_fm = getattr(ctx.playbook, "face_mode", None) or (ctx.bg_ctx or {}).get("face_mode") or "stylized"
            _act_root = resolve_actions_output_dir(ctx.project_root, face_mode=_eff_fm)
            _spr_dir = _act_root / str(_club_atk) / str(_kit_atk) / str(shooter) / resolve_source_action(str(f_action)) / str(shooter_view)
            _cand_f = _spr_dir / f"{_cframe:04d}.webp"
            if not _cand_f.is_file():
                _cand_f = _spr_dir / f"{_cframe:04d}.png"
            if _cand_f.is_file():
                with _PILImage.open(_cand_f) as _him:
                    _ha = _np.array(_him.convert("RGBA"))[..., 3]
                _hys, _hxs = _np.where(_ha > 20)
                if len(_hys) > 0:
                    _y_top = int(_hys.min())
                    _head_xs = _hxs[_hys < _y_top + 18]
                    _hx_px = float(_np.mean(_head_xs)) if len(_head_xs) > 0 else float(_sole_x)
                    _hy_px = float(_y_top + 18)  # Stirn-Kontakt leicht unter Scheitel
                    _img_w, _img_h = _him.size
                    _sx_fac = float(_img_w) / _cw if _cw > 0 else 1.0
                    _sy_fac = float(_img_h) / _ch if _ch > 0 else 1.0
                    _eff_sc = float(p_sc)
                    if ctx.is_front and hasattr(ctx.pitch, "project_world_to_screen"):
                        # In 3D-Kameraprojektion entspricht scale_from_y der echten Darstellungsgröße
                        _eff_sc = max(0.50, min(1.05, float(p_sc) * 0.65 if float(p_sc) > 0.90 else float(p_sc)))
                    anc_x = (_hx_px / _sx_fac - _sole_x) * _eff_sc
                    anc_y = (_hy_px / _sy_fac - _sole_y) * _eff_sc
        except Exception:
            pass
    ball_sx = round(shot_pos[0] + anc_x, 1)
    ball_sy = round(shot_pos[1] + anc_y, 1)

    b_sc_shot = get_step_ball_scale(shot_pos[1], ctx)
    _incoming_seg = next(
        (m for m in reversed(state.mode_timeline) if float(m.get("t_end", 0.0)) >= t_kick - 0.03),
        None,
    )
    if _incoming_seg is not None:
        # Incoming flank/pass already covers [t_start..t_kick]: do NOT add overlapping hold ball,
        # and snap shot origin to the incoming ball endpoint for exact C0 continuity (0px gap).
        _inc_pts = (_incoming_seg.get("anim") or {}).get("pos") or []
        if _inc_pts:
            ball_sx = round(float(_inc_pts[-1]["x"]), 1)
            ball_sy = round(float(_inc_pts[-1]["y"]), 1)
    else:
        start_shot_pos = state.ball_pos if state.ball_pos is not None else shot_pos
        hold_pos = [
            {"t": t_start, "x": start_shot_pos[0], "y": start_shot_pos[1], "ground_y": start_shot_pos[1]},
            {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
        ]
        hold_scale = [{"t": t_start, "s": b_sc_shot}, {"t": t_kick, "s": b_sc_shot}]
        hold_rot = [{"t": t_start, "r": 0.0}, {"t": t_kick, "r": 0.0}]
        state.add_ball_segment(t_start, t_kick, hold_pos, hold_scale, hold_rot)

    target_str = step.finish_target or "goal_right_corner"
    is_defender_block = (str(step.outcome or "").strip().lower() == "defender_block")
    is_post_hit = (step.outcome == "miss_post" or "post" in str(step.outcome).lower())
    lp = ctx.pitch.goal_targets.get("left_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
    rp = ctx.pitch.goal_targets.get("right_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
    goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else 1280.0

    if is_post_hit:
        is_left_post = "left" in target_str.lower()
        post_prefix = "left" if is_left_post else "right"
        is_high = any(k in target_str.lower() for k in ("crossbar", "corner", "high", "top", "latte"))

        # Exact anchor from pitch.goal_targets (synced across front_view and side_view)
        post_anchor_bottom = ctx.pitch.goal_targets.get(f"{post_prefix}_post_goalline") or ctx.pitch.goal_targets.get(f"goal_{post_prefix}_post_goalline")
        post_anchor_top = ctx.pitch.goal_targets.get(f"{post_prefix}_crossbar") or ctx.pitch.goal_targets.get(f"goal_{post_prefix}_crossbar")

        if post_anchor_bottom and post_anchor_top:
            if is_high:
                target_x = float(post_anchor_top["x"])
                target_y = float(post_anchor_top["y"])
            else:
                # Pfostentreffer deterministisch auf ca. 30% Pfostenhöhe (Unterkante bis Latte)
                target_x = float(post_anchor_bottom["x"])
                target_y = float(post_anchor_bottom["y"]) - 0.30 * (float(post_anchor_bottom["y"]) - float(post_anchor_top["y"]))
        elif post_anchor_bottom:
            target_x = float(post_anchor_bottom["x"])
            target_y = float(post_anchor_bottom["y"])
        else:
            post_lx = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            right_ly_sign = 1.0 if post_lx > 0.0 else -1.0
            post_ly = (-3.66 if is_left_post else 3.66) * right_ly_sign
            target_x, target_y = resolve_pos_to_screen([post_lx, post_ly], ctx.pitch, (1280.0, 706.0))

        bt = {
            "ball_tx": round(target_x, 1),
            "ball_ty": round(target_y, 1),
            "target_side": post_prefix,
            "is_in_gk_corner": False,
            "target_modulated": False,
            "original_ball_tx": round(target_x, 1),
            "original_ball_ty": round(target_y, 1),
            "is_high": is_high,
        }
    else:
        bt = resolve_ball_target(
            target_lower=target_str.lower(),
            is_away_goal=ctx.is_away_goal,
            goal_targets=ctx.pitch.goal_targets,
            gk_behavior="block",
            is_goal=False,
            fallback_tx=1280.0,
            fallback_ty=706.5,
            gk_base_x=goal_mid_x,
        )
        # Echte TW-Parade (Abklatscher): Garantiert deutlichen Abstand zum Pfosten, damit
        # der Ball sichtbar auf den Torwarthandschuhen und keinesfalls am Pfosten einschlägt.
        lp_x = float(lp.get("x", 1090.5)) if isinstance(lp, dict) else 1090.5
        rp_x = float(rp.get("x", 1468.0)) if isinstance(rp, dict) else 1468.0
        post_margin = 65.0
        if ctx.is_front:
            bt["ball_tx"] = round(max(lp_x + post_margin, min(rp_x - post_margin, bt["ball_tx"])), 1)
            bt["ball_ty"] = round(max(585.0, bt["ball_ty"]), 1)

    dist_px = math.hypot(bt["ball_tx"] - ball_sx, bt["ball_ty"] - ball_sy)
    _shot_dist_m = None
    if hasattr(ctx.pitch, "screen_to_logical"):
        try:
            _gx_ref = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            _slx_r, _sly_r = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
            _shot_dist_m = max(1.0, math.hypot(_gx_ref - float(_slx_r), 0.0 - float(_sly_r)))
        except Exception:
            _shot_dist_m = None
    if _shot_dist_m is not None:
        # Weltmeter-basierte Flugzeit (view-invariant in front_view & side_view, ~26 m/s)
        flight_dur = round(max(0.40, min(0.85, _shot_dist_m / 26.0)), 3)
    else:
        flight_dur = round(max(0.40, min(0.85, dist_px / 650.0)), 3)

    if is_defender_block:
        # Block-Kontaktpunkt im Strafraum (~38% auf der Schusslinie Richtung Tor), kein Tornetz-Kontakt
        block_frac = 0.38
        bt["ball_tx"] = round(ball_sx + block_frac * (bt["ball_tx"] - ball_sx), 1)
        bt["ball_ty"] = round(shot_pos[1] + block_frac * (bt["ball_ty"] - shot_pos[1]), 1)
        flight_dur = round(max(0.18, min(0.35, flight_dur * 0.42)), 3)

    t_contact = round(t_kick + flight_dur, 3)

    gk_entity = None
    if not is_defender_block:
        # Torwart wehrt ab und friert am Boden ein (Keeper Freeze Rule)
        is_away_for_gk = bool(ctx.is_away_goal or getattr(ctx.pitch, "is_away", False))
        gk_view = ("CAM_side_left" if is_away_for_gk else "CAM_side_right") if not ctx.is_front else rotate_cam_view("CAM_front", ctx.view_id_str)
        shot_context = {
            "t_kick": t_kick,
            "flight_duration": flight_dur,
            "ball_tx": bt["ball_tx"],
            "ball_ty": bt["ball_ty"],
            "ball_sx": ball_sx,
            "ball_sy": ball_sy,
            "target_side": bt["target_side"],
            "is_goal": False,
            "is_away": ctx.is_away_goal,
            "gk_view": gk_view,
            "total_duration": t_contact + 4.5,
            "gk_behavior": "dive" if is_post_hit else "block",
            "recovery_mode": "scramble",
            "block_direction": str(getattr(step, "block_direction", None) or "ins_feld"),
            "target": target_str,
        }
        gk_pb = ctx.playbook or OpenPlayPlaybook(playbook_type="open_play", cast={"striker": shooter, "gk": gk_actor})
        if hasattr(gk_pb, "cast") and gk_pb.cast:
            if hasattr(gk_pb.cast, "gk"):
                gk_pb.cast.gk = gk_actor
            elif isinstance(gk_pb.cast, dict):
                gk_pb.cast["gk"] = gk_actor
        gk_entity, ball_impact = resolve_goalkeeper(gk_pb, shot_context, ctx.pitch, ctx.bg_ctx)

    # Ballflug Segment 1: Physikalische Gravitations-Kurve exakt auf Urbigs Handschuhhöhe
    # (verhindert sowohl Rasen-Kontakt in side_view als auch Durchtauchen unter dem Keeper in goal_review).
    contact_gy = float(bt["ball_ty"])
    contact_y = round(contact_gy, 1)
    if (not is_defender_block) and (not is_post_hit) and isinstance(gk_entity, dict):
        # Berechne reale Handschuh-Position (X & Y) am Ende von gk_jump_* / gk_block_* aus contact_anchor
        _gk_sp = gk_entity.get("spawn_offset") or {}
        _gk_x_at_c = float(_gk_sp.get("x", bt["ball_tx"]))
        _gk_y_at_c = float(_gk_sp.get("y", contact_gy))
        _gk_jump_aid = None
        _gk_jump_view = str(gk_entity.get("view") or "CAM_front")
        for _ga in gk_entity.get("actions") or []:
            _gr = _ga.get("routes") or []
            if len(_gr) >= 2:
                _gk_x_at_c += float(_gr[-1].get("x", 0.0)) - float(_gr[0].get("x", 0.0))
                _gk_y_at_c += float(_gr[-1].get("y", 0.0)) - float(_gr[0].get("y", 0.0))
            _gaid = str(_ga.get("action_id") or "")
            if "gk_jump" in _gaid or "gk_block" in _gaid or "gk_save_rebound" in _gaid:
                _gk_jump_aid = _gaid
                _gk_jump_view = str(_ga.get("view") or _gk_jump_view)
                break
        if _gk_jump_aid:
            # gk_entity["scale_mul"] enthält bereits die effektive Projektionsskala aus get_player_scale(gk_base_y, bg_ctx)
            _gk_eff_sc = float(gk_entity.get("scale_mul") or 0.575)
            _g_dx, _g_dy = get_action_contact_screen_offset(
                _gk_jump_aid, _gk_jump_view, _gk_eff_sc, ctx.project_root / "config" / "actions"
            )
            if abs(_g_dy) > 5.0:
                _glove_y = round(_gk_y_at_c + float(_g_dy), 1)
                # Sanft auf reale Handschuhhöhe ausrichten (sowohl für hohe Hechtsprünge als auch flache Boden-Blocks)
                contact_y = round(max(contact_gy - 42.0, min(contact_gy + 32.0, _glove_y)), 1)
                if ctx.is_front:
                    contact_gy = round(max(contact_gy, _gk_y_at_c), 1)
                else:
                    # In side_view hechtet der GK vor der Torlinie ins Feld -> Ball-Treffpunkt X/gy
                    # exakt an seine Handschuh-Position vor der Linie binden (nicht hinter ihm am Pfosten!).
                    _glove_x = round(_gk_x_at_c + float(_g_dx), 1)
                    bt["ball_tx"] = _glove_x
                    contact_gy = round(_gk_y_at_c, 1)
                    contact_y = round(_glove_y, 1)
    elif (not ctx.is_front) and (not is_defender_block) and (not is_post_hit):
        contact_y = round(contact_gy - 34.0, 1)

    b_sc_target = get_step_ball_scale(contact_gy, ctx)
    n_s1 = max(14, int(round(flight_dur * 30.0)))
    z0_s1 = max(0.0, float(shot_pos[1]) - float(ball_sy))
    z1_s1 = max(0.0, contact_gy - contact_y)
    z_arc_s1 = 14.0 if z0_s1 > 30.0 else 20.0
    shot_pos_keys = []
    shot_scale_keys = []
    shot_rot_keys = []
    for si in range(n_s1 + 1):
        u = si / float(n_s1)
        tk = round(t_kick + flight_dur * u, 4)
        xk = round(ball_sx + (bt["ball_tx"] - ball_sx) * u, 2)
        gyk = round(float(shot_pos[1]) + (contact_gy - float(shot_pos[1])) * u, 2)
        zk = (1.0 - u) * z0_s1 + u * z1_s1 + 4.0 * u * (1.0 - u) * z_arc_s1
        yk = round(gyk - zk, 2)
        sck = round(b_sc_shot + (b_sc_target - b_sc_shot) * u, 4)
        shot_pos_keys.append({"t": tk, "x": xk, "y": yk, "ground_y": gyk})
        shot_scale_keys.append({"t": tk, "s": sck})
        shot_rot_keys.append({"t": tk, "r": round(720.0 * u, 1)})
    shot_pos_keys[0] = {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": round(float(shot_pos[1]), 2)}
    shot_pos_keys[-1] = {"t": t_contact, "x": bt["ball_tx"], "y": contact_y, "ground_y": round(contact_gy, 2)}
    state.add_ball_segment(t_kick, t_contact, shot_pos_keys, shot_scale_keys, shot_rot_keys)

    # Ballflug Segment 2: Abpraller / Rebound in den Strafraum
    if ctx.is_front:
        default_reb = (1120.0, 780.0)
    else:
        _reb_dir = -1.0 if ctx.is_away_goal else 1.0
        default_reb = (round(bt["ball_tx"] + _reb_dir * 120.0, 1), round(min(1080.0, bt["ball_ty"] + 35.0), 1))
    raw_reb_pos = (
        getattr(step, "rebound_pos", None)
        or getattr(step, "rebound_target_pos", None)
        or getattr(step, "target_pos", None)
        or default_reb
    )
    reb_target = resolve_pos_to_screen(raw_reb_pos, ctx.pitch, default_reb)
    # Minimum clearance in front of goal line / GK so rebound_pos never lands behind the keeper
    if ctx.is_front:
        _min_reb_y = 720.0
        if reb_target[1] < _min_reb_y:
            print(f"[REBOUND_CLAMP] front_view rebound_pos y={reb_target[1]:.1f} behind GK line -> clamped to {_min_reb_y}", flush=True)
            reb_target = (reb_target[0], _min_reb_y)
    else:
        if ctx.is_away_goal and reb_target[0] > 2115.0:
            print(f"[REBOUND_CLAMP] side_view:away rebound_pos x={reb_target[0]:.1f} behind GK line -> clamped to 2115.0", flush=True)
            reb_target = (2115.0, reb_target[1])
        elif (not ctx.is_away_goal) and reb_target[0] < 445.0:
            print(f"[REBOUND_CLAMP] side_view:home rebound_pos x={reb_target[0]:.1f} behind GK line -> clamped to 445.0", flush=True)
            reb_target = (445.0, reb_target[1])
    t_reb_dur = 0.36 if is_defender_block else 0.40
    t_rebound = round(t_contact + t_reb_dur, 3)
    b_sc_reb = get_step_ball_scale(reb_target[1], ctx)
    reb_seg_idx = len(state.mode_timeline)
    reb_pos_keys = [
        {"t": t_contact, "x": bt["ball_tx"], "y": contact_y, "ground_y": round(contact_gy, 2)},
        {"t": round(t_contact + t_reb_dur * 0.5, 3), "x": round((bt["ball_tx"] + reb_target[0]) / 2.0, 1), "y": round((contact_y + reb_target[1]) / 2.0 - 25.0, 1), "ground_y": round((contact_gy + reb_target[1]) / 2.0, 1)},
        {"t": t_rebound, "x": reb_target[0], "y": reb_target[1], "ground_y": reb_target[1]},
    ]
    reb_scale_keys = [{"t": t_contact, "s": b_sc_target}, {"t": t_rebound, "s": b_sc_reb}]
    reb_rot_keys = [{"t": t_contact, "r": 720.0}, {"t": t_rebound, "r": 1080.0}]
    state.add_ball_segment(t_contact, t_rebound, reb_pos_keys, reb_scale_keys, reb_rot_keys)

    state.ball_pos = reb_target
    state.ball_carrier = None
    state.current_time = t_rebound
    state.rebound_info = {
        "first_shooter": shooter,
        "t_kick_1": t_kick,
        "t_contact": t_contact,
        "t_rebound": t_rebound,
        "reb_target": reb_target,
        "reb_seg_idx": reb_seg_idx,
        "contact_x": bt["ball_tx"],
        "contact_y": contact_y,
        "contact_gy": round(contact_gy, 2),
        "is_defender_block": is_defender_block,
        "block_direction": str(getattr(step, "block_direction", None) or "ins_feld"),
    }
    return {
        "gk_entity": gk_entity,
        "t_rebound": t_rebound,
        "rebound_pos": reb_target,
        "is_post_hit": is_post_hit,
        "is_defender_block": is_defender_block,
        "t_post": t_contact if is_post_hit else None,
    }


# ── 5. FINISH STEP ────────────────────────────────────────────────────────────

def resolve_finish_step(step: PlayStep, state: PlayState, ctx: StepContext) -> Dict[str, Any]:
    """Abschluss aufs Tor (Powershot, Finesse, Header, Volley) mit vollständiger
    Torwart-, Tornetz- und Banden-Kinetik, Contact-Timing und Contact-Anchor.
    """
    shot_mod = getattr(step, "shot_modifier", None) or getattr(ctx.playbook, "shot_modifier", None)
    is_deflected = (shot_mod == "deflected" or bool(getattr(step, "is_deflected", False)) or bool(getattr(ctx.playbook, "is_deflected", False)))
    shooter = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    if is_deflected:
        gk_actor = resolve_actor_id(None, ctx.playbook, default_role="gk")
        def_actor = resolve_actor_id(step.secondary_actor, ctx.playbook, default_role="defender")
    else:
        gk_actor = resolve_actor_id(step.secondary_actor, ctx.playbook, default_role="gk")
        def_actor = resolve_actor_id(None, ctx.playbook, default_role="defender")
    t_start = state.current_time

    # Regisseur-Treue & Standposition des Schützen:
    # Priorität 1: Wenn step.start_pos explizit gesetzt ist -> exakt dort schießen
    # Priorität 2: Wenn der Schütze bereits an einer Position steht -> exakt dort schießen
    # Priorität 3: Ballposition oder Spielfeldmitte als Fallback
    shooter_cur_pos = state.entity_positions.get(shooter)
    if step.start_pos:
        shot_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, shooter_cur_pos or state.ball_pos or (1280.0, 720.0))
    elif shooter_cur_pos:
        shot_pos = shooter_cur_pos
    elif state.mode_timeline and state.ball_pos:
        shot_pos = state.ball_pos
    else:
        shot_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos or (1280.0, 720.0))

    # Harter Strafraum-/Fünfer-Clamp vor dem Torwart:
    # Bei Rebound-/Abstauber-Nachschüssen realistische Fünfer-Zone (>= 3.2 m vor Torlinie),
    # damit der Spieler nicht während volley_r / tap_in 150px rückwärts vom Tor weggleitet!
    _is_reb_finish_pos = bool(getattr(state, "is_rebound_sequence", False) and getattr(state, "rebound_info", None))
    _min_goal_clearance_m = 3.2 if _is_reb_finish_pos else 8.0
    if hasattr(ctx.pitch, "screen_to_logical"):
        try:
            _slx_c, _sly_c = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
            _gx_c = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            _dir_c = 1.0 if _gx_c > 0 else -1.0
            if abs(_gx_c - _slx_c) < _min_goal_clearance_m and abs(_sly_c) <= 14.0:
                _slx_c = _gx_c - _dir_c * _min_goal_clearance_m
                shot_pos = ctx.pitch.logical_to_screen(_slx_c, _sly_c)
        except Exception:
            pass
    # Wenn der Nachschuss-Schütze gerade erst an den Rebound-Punkt gelaufen ist, dort sauber abschließen
    # statt mit einem Positions-Sprung wegzurutschen.
    if _is_reb_finish_pos and shooter_cur_pos is not None:
        if math.hypot(float(shot_pos[0]) - float(shooter_cur_pos[0]), float(shot_pos[1]) - float(shooter_cur_pos[1])) <= 35.0:
            shot_pos = shooter_cur_pos

    direct_flank = getattr(state, "direct_flank_finish", None)
    is_direct_flank = bool(direct_flank and direct_flank.get("shooter") == shooter)

    rebound_direct = getattr(state, "rebound_direct_finish", None)
    is_rebound_direct = bool(rebound_direct and rebound_direct.get("shooter") == shooter)

    f_type = (step.finish_type or "powershot").lower()
    raw_finish_foot = str(getattr(step, "finish_foot", "") or "").strip().lower()
    if raw_finish_foot in ("left", "l", "right", "r"):
        f_foot = "left" if raw_finish_foot in ("left", "l") else "right"
    else:
        from pipeline.core.common import resolve_player_preferred_foot
        _club_hint = getattr(ctx.playbook, "attacking_team", None) if hasattr(ctx, "playbook") else None
        f_foot = resolve_player_preferred_foot(ctx.project_root, shooter, club_id=_club_hint)
    if is_direct_flank and direct_flank and direct_flank.get("finish_action"):
        f_action = direct_flank["finish_action"]
    elif f_type in ("lob", "lob_finish") or str(getattr(step, "step_type", "")).lower() == "lob_finish" or str(getattr(step, "finish_trajectory", "")).lower() == "lob":
        f_action = resolve_lob_finish_action(f_foot)
    elif f_type in ("tap_in", "tapin", "square_finish"):
        f_action = "pass_l" if f_foot in ("left", "l") else "pass_r"
    elif f_type == "volley":
        f_action = "volley_l" if f_foot in ("left", "l") else "volley_r"
    elif f_type in ("power", "powershot"):
        f_action = "powershot_l" if f_foot in ("left", "l") else "powershot_r"
    elif f_type == "chip":
        f_action = "chip_l" if f_foot in ("left", "l") else "chip_r"
    elif f_type in ("header", "flying_header"):
        f_action = "header"
    elif f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick"):
        f_action = "scissor_kick_l" if f_foot in ("left", "l") else "scissor_kick_r"
    else:
        f_action = "powershot_l" if f_foot in ("left", "l") else "powershot_r"

    if step.action_override:
        f_action = step.action_override

    is_scissor = (
        f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick")
        or "scissor_kick" in str(f_action)
    )

    if direct_flank and direct_flank.get("shooter_view"):
        shooter_view = direct_flank["shooter_view"]
    elif is_scissor:
        shooter_view = rotate_cam_view("CAM_front", ctx.view_id_str)
    elif step.view_override and step.view_override not in ("auto", None, ""):
        shooter_view = step.view_override
    else:
        prev_shooter_view = state.entity_views.get(shooter, "CAM_back")
        lp = ctx.pitch.goal_targets.get("left_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
        rp = ctx.pitch.goal_targets.get("right_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
        goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else 1280.0
        target_str = step.finish_target or "goal_left_corner"
        is_goal = (step.outcome == "goal")
        bt_temp = resolve_ball_target(
            target_lower=target_str.lower(),
            is_away_goal=ctx.is_away_goal,
            goal_targets=ctx.pitch.goal_targets,
            is_goal=is_goal,
            gk_base_x=goal_mid_x,
        )
        if ctx.is_front:
            # In front_view zeigt ein Abschluss immer torwärts (Rücken zur Kamera):
            # Starke Y-Tiefen-Stauchung & oct_d-Lock würden seitliche Einläufer sonst auf CAM_side_* einfrieren.
            # Bei seitlichem Einlauf (CAM_side_right/left) aber 45°-Übergang (CAM_back_right/left) statt 90°-Snap!
            dx_goal = float(bt_temp["ball_tx"]) - float(shot_pos[0])
            if is_eight_way_active(ctx):
                if dx_goal < -110.0:
                    shooter_view = "CAM_back_left"
                elif dx_goal > 110.0:
                    shooter_view = "CAM_back_right"
                elif prev_shooter_view in ("CAM_side_right", "CAM_front_right"):
                    shooter_view = "CAM_back_right"
                elif prev_shooter_view in ("CAM_side_left", "CAM_front_left"):
                    shooter_view = "CAM_back_left"
                else:
                    shooter_view = "CAM_back"
            else:
                shooter_view = "CAM_back"
        else:
            # In side_view bei Volley/Dropkick/Header: wenn der Spieler bereits sauber torwärts
            # (CAM_side_right bei away, CAM_side_left bei home) einläuft, nicht unnötig auf
            # CAM_back_right/left kippen (vermeidet 45°-Kipp + Rück-Snap vor turn_to_run).
            _goal_facing_sv = "CAM_side_right" if ctx.is_away_goal else "CAM_side_left"
            _f_act_l = str(f_action).lower()
            if ("volley" in _f_act_l or "header" in _f_act_l) and prev_shooter_view == _goal_facing_sv:
                shooter_view = prev_shooter_view
            else:
                target_shot_view = resolve_actor_view_from_vectors(
                    shot_pos,
                    (bt_temp["ball_tx"], bt_temp["ball_ty"]),
                    camera_view=ctx.view_id_str,
                    fallback_view=prev_shooter_view,
                    use_eight_way=is_eight_way_active(ctx),
                )
                oct_d = get_octant_distance(prev_shooter_view, target_shot_view)
                shooter_view = target_shot_view if oct_d <= 1 else prev_shooter_view

    state.entity_views[shooter] = shooter_view

    # SSOT Contact-Timing & Contact-Anchor aus Action-Config laden
    contact_sec, contact_anc = load_action_contact_timing(
        ctx.project_root, shooter, f_action, shooter_view
    )
    is_dead_ball_fk = str(f_action or "").lower() in ("free_kick_r", "free_kick_l")
    if is_dead_ball_fk:
        from pipeline.playbook_helpers import get_action_timing
        contact_sec, _ = get_action_timing(str(f_action), contact_sec, 1.533)

    incoming_aerial = getattr(state, "incoming_aerial_contact", None)
    has_incoming_aerial = bool(
        (not is_direct_flank)
        and isinstance(incoming_aerial, dict)
        and float(incoming_aerial.get("landing_z", 0.0)) > 5.0
    )

    # Sofortiger Rebound-Tap-In ohne 400ms Ball-Klebezeit:
    # Ausholphase beginnt exakt bei (t_rebound - contact_sec), sodass Fußkontakt == t_rebound!
    rebound_info = getattr(state, "rebound_info", None)
    is_zero_stick_rebound = False
    if is_rebound_direct:
        t_reb_target = float(rebound_direct["t_rebound"])
        t_start = round(max(state.entity_end_times.get(shooter, 0.0), t_reb_target - contact_sec), 3)
        is_zero_stick_rebound = True
    elif has_incoming_aerial:
        t_inc_contact = float(incoming_aerial["t_contact"])
        t_start = _trim_actor_tail_for_midair_contact(state, shooter, t_inc_contact, contact_sec)
        t_start = round(max(0.0, min(t_start, t_inc_contact - contact_sec)), 3)
    elif getattr(state, "is_rebound_sequence", False) and rebound_info:
        # Nachschuss-Synchronisation (Pfosten-/TW-Abpraller -> tap_in / volley / power / finesse):
        # Zweite Abschluss-Action strikt auf t_rebound ausrichten, damit der Ball sichtbar
        # gedrückt wird und kein vorzeitiges raise_arms/Jubeln vor dem Kontakt entsteht.
        t_reb_target = float(rebound_info["t_rebound"])
        earliest_ok = max(float(rebound_info.get("t_kick_1", 0.0)), state.entity_end_times.get(shooter, 0.0))
        desired_start = round(t_reb_target - contact_sec, 3)
        if desired_start >= earliest_ok - 0.05:
            t_start = round(max(0.0, desired_start), 3)
            is_zero_stick_rebound = True
        else:
            # Läufer kommt knapp nach t_reb_target an -> sofort ab earliest_ok abschließen
            t_start = round(earliest_ok, 3)
            is_zero_stick_rebound = True

    # Standalone-Fallback: Falls Scissor Kick ohne vorherige Flanke aufgerufen wird
    if is_scissor and not is_direct_flank:
        dur_turn_180 = get_action_duration("fast_turn_180", 0.7)
        turn_view = state.entity_views.get(shooter, "CAM_back")
        state.schedule_actor_action(
            actor=shooter,
            action_id="fast_turn_180",
            t_start=t_start,
            dur=dur_turn_180,
            start_pos=shot_pos,
            target_pos=shot_pos,
            view=turn_view,
            loop=False,
        )
        t_start = round(t_start + dur_turn_180, 3)

    # Schuss-Start strikt nach laufenden Vor-Aktionen des Schützen ausrichten,
    # damit t_kick (Fußkontakt) niemals vor dem Beginn von powershot_r/f_action liegt.
    if not is_direct_flank and not is_zero_stick_rebound and not has_incoming_aerial:
        shooter_busy_until = float(state.entity_end_times.get(shooter, 0.0))
        if shooter_busy_until > t_start + 0.005:
            t_start = round(shooter_busy_until, 3)

    t_kick = round(t_start + contact_sec, 3)
    if has_incoming_aerial:
        t_kick = round(float(incoming_aerial["t_contact"]), 3)
    if is_zero_stick_rebound and rebound_info:
        t_kick = round(max(t_start + contact_sec, float(rebound_info["t_rebound"])), 3)

    # Schütze führt Schuss-Animation aus (Dauer aus Config, damit Landung vollständig ausgespielt wird)
    shot_act_dur = get_action_duration(f_action, round(contact_sec + 0.77, 3))
    _fk_runup = None
    if str(f_action or "").lower() in ("free_kick_r", "free_kick_l") and state.pending_deadball_runup:
        _fk_runup = state.pending_deadball_runup
        state.pending_deadball_runup = None
    state.schedule_actor_action(
        actor=shooter,
        action_id=f_action,
        t_start=t_start,
        dur=shot_act_dur,
        start_pos=_fk_runup["start_pos"] if _fk_runup else shot_pos,
        target_pos=_fk_runup["end_pos"] if _fk_runup else shot_pos,
        view=shooter_view,
        loop=False,
        routes=_fk_runup["build_routes"](shot_act_dur) if _fk_runup else None,
    )

    pre_scissor_view = None
    if is_scissor:
        pre_scissor_view = (
            direct_flank.get("pre_scissor_view")
            if (direct_flank and direct_flank.get("pre_scissor_view"))
            else rotate_cam_view("CAM_back", ctx.view_id_str)
        )
        # SSOT: Nach dem Scissor Kick schaut der Spieler wieder in der Ausgangscam (CAM_back)
        state.entity_views[shooter] = pre_scissor_view

    p_sc = get_player_scale(shot_pos[1], ctx.bg_ctx)
    from pipeline.playbook_helpers import get_action_contact_screen_offset
    anc_x, anc_y = get_action_contact_screen_offset(
        f_action, shooter_view, p_sc, ctx.project_root / "config" / "actions"
    )
    if "header" in str(f_action).lower():
        # Kopfbälle exakt an die reale Kopf-Koordinate (Stirn/Scheitel) des gecachten Sprites binden
        try:
            from PIL import Image as _PILImage
            import numpy as _np
            _act_cfg_p = ctx.project_root / "config" / "actions" / "shoots" / "header.json"
            _act_cfg = json.loads(_act_cfg_p.read_text(encoding="utf-8-sig")) if _act_cfg_p.is_file() else {}
            _cframe = int((_act_cfg.get("timing") or {}).get("contact_frame", 30))
            _s_anc = ((_act_cfg.get("anchors_by_view") or {}).get(shooter_view) or {}).get("start_anchor") or {}
            _sole_x = float(_s_anc.get("x", 515.2))
            _sole_y = float(_s_anc.get("y", 749.2))
            _cw = float(_s_anc.get("canvas_w", 1024.0))
            _ch = float(_s_anc.get("canvas_h", 1080.0))
            from config.path_resolver import resolve_actions_output_dir
            from engine.pipeline.core.action_playback import resolve_source_action

            _club_atk = getattr(ctx.playbook, "attacking_team", None) or getattr(ctx.playbook, "home_team", "")
            _kit_atk = getattr(ctx.playbook, "home_kit", "home")
            _eff_fm = getattr(ctx.playbook, "face_mode", None) or (ctx.bg_ctx or {}).get("face_mode") or "stylized"
            _act_root = resolve_actions_output_dir(ctx.project_root, face_mode=_eff_fm)
            _spr_dir = _act_root / str(_club_atk) / str(_kit_atk) / str(shooter) / resolve_source_action(str(f_action)) / str(shooter_view)
            _cand_f = _spr_dir / f"{_cframe:04d}.webp"
            if not _cand_f.is_file():
                _cand_f = _spr_dir / f"{_cframe:04d}.png"
            if _cand_f.is_file():
                with _PILImage.open(_cand_f) as _him:
                    _ha = _np.array(_him.convert("RGBA"))[..., 3]
                _hys, _hxs = _np.where(_ha > 20)
                if len(_hys) > 0:
                    _y_top = int(_hys.min())
                    _head_xs = _hxs[_hys < _y_top + 18]
                    _hx_px = float(_np.mean(_head_xs)) if len(_head_xs) > 0 else float(_sole_x)
                    _hy_px = float(_y_top + 18)  # Stirn-Kontakt leicht unter Scheitel
                    _img_w, _img_h = _him.size
                    _sx_fac = float(_img_w) / _cw if _cw > 0 else 1.0
                    _sy_fac = float(_img_h) / _ch if _ch > 0 else 1.0
                    _eff_sc = float(p_sc)
                    if ctx.is_front and hasattr(ctx.pitch, "project_world_to_screen"):
                        # In 3D-Kameraprojektion entspricht scale_from_y der echten Darstellungsgröße
                        _eff_sc = max(0.50, min(1.05, float(p_sc) * 0.65 if float(p_sc) > 0.90 else float(p_sc)))
                    anc_x = (_hx_px / _sx_fac - _sole_x) * _eff_sc
                    anc_y = (_hy_px / _sy_fac - _sole_y) * _eff_sc
        except Exception:
            pass

    b_sc_shot = get_step_ball_scale(shot_pos[1], ctx)
    if is_direct_flank:
        # Ball kam bereits per Flanke exakt zum Treffpunkt!
        ball_sx, ball_sy = direct_flank["ball_contact_pos"]
        state.direct_flank_finish = None
        state.incoming_aerial_contact = None
    elif has_incoming_aerial:
        # Ball kam per Luft-Ablage / Kopfball / Abpraller exakt am erhöhten Volley-/Kopfball-Kontaktpunkt an!
        ball_sx = round(float(incoming_aerial["ball_xy"][0]), 1)
        ball_sy = round(float(incoming_aerial["ball_xy"][1]), 1)
        state.incoming_aerial_contact = None
    elif is_zero_stick_rebound:
        # Vollständiger physikalischer Rebound-Flug über dt_bridge = t_contact_2 - t_gk_block:
        # Generische contact_anchor-Kalibrierung für ALLE Rebound-Abschlüsse (header, volley,
        # scissor_kick, powershot, pass) — nie mehr auf Standbein/Rasen klebend!
        reb_pos_exact = (
            rebound_direct["ball_contact_pos"]
            if is_rebound_direct
            else (rebound_info["reb_target"] if rebound_info else (state.ball_pos or shot_pos))
        )
        reb_x = round(float(reb_pos_exact[0]), 1)
        reb_y = round(float(reb_pos_exact[1]), 1)
        _f_act_reb_l = str(f_action).lower()
        is_volley_reb = "volley" in _f_act_reb_l
        is_header_reb = "header" in _f_act_reb_l
        is_scissor_reb = "scissor" in _f_act_reb_l
        end_gy = round(float(shot_pos[1]), 1) if abs(float(shot_pos[1]) - reb_y) <= 35.0 else reb_y

        _shooter_cfg_c = load_player_config(shooter, ctx.project_root)
        _eff_sc_c = get_player_scale(float(shot_pos[1]), ctx.bg_ctx, player_cfg=_shooter_cfg_c)
        _c_anc_x, _c_anc_y = get_action_contact_screen_offset(
            f_action, shooter_view, _eff_sc_c, ctx.project_root / "config" / "actions"
        )
        if abs(_c_anc_x) > 1.0 or abs(_c_anc_y) > 1.0:
            end_gx = round(float(shot_pos[0]) + float(_c_anc_x), 1)
            ball_sy = round(min(end_gy, float(shot_pos[1]) + float(_c_anc_y)), 1)
            contact_lift = max(0.0, round(end_gy - ball_sy, 1))
        elif is_volley_reb:
            contact_lift = 20.0 if ctx.is_front else 15.0
            end_gx = reb_x
            ball_sy = round(end_gy - contact_lift, 1)
        else:
            contact_lift = 0.0
            end_gx = reb_x
            ball_sy = round(end_gy, 1)
        ball_sx = end_gx

        _reb_idx = rebound_info.get("reb_seg_idx") if isinstance(rebound_info, dict) else None
        if (
            isinstance(rebound_info, dict)
            and _reb_idx is not None
            and 0 <= int(_reb_idx) < len(state.mode_timeline)
            and "contact_x" in rebound_info
        ):
            t_gk_blk = float(rebound_info["t_contact"])
            dt_bridge = round(max(0.12, t_kick - t_gk_blk), 4)
            sx = float(rebound_info["contact_x"])
            sy = float(rebound_info["contact_y"])
            sgy = float(rebound_info["contact_gy"])
            h0 = max(0.0, sgy - sy)
            h_contact = float(contact_lift)

            # Bounce-Anzahl: Bei hohen Luft-Nachschüssen (header / scissor) direkter hoher
            # Abprall-Bogen (0 Bounces) direkt auf den Kopf statt unnatürlichem 2m-Rasen-Bounce.
            # Bei Volley/Flachschuss 0/1/2 gedämpfte Bounces passend zu dt_bridge.
            if is_header_reb or is_scissor_reb or dt_bridge <= 0.48:
                n_bounces = 0
            elif dt_bridge <= 1.18:
                n_bounces = 1
            else:
                n_bounces = 2

            n_br = max(22, int(round(dt_bridge * 30.0)))
            b_sc_start = get_step_ball_scale(sgy, ctx)
            b_sc_end = get_step_ball_scale(end_gy, ctx)
            br_pos = []
            br_sc = []
            br_rot = []
            drag = 0.22
            for bi in range(n_br + 1):
                u = bi / float(n_br)
                tk = round(t_gk_blk + dt_bridge * u, 4)
                # Leicht abgebremste, streng monotone Bodenbewegung (ds/du >= 0.78 -> 0.000s X-Stillstand)
                s_prog = (1.0 - drag) * u + drag * (1.0 - math.pow(max(0.0, 1.0 - u), 1.35))
                xk = round(sx + (end_gx - sx) * s_prog, 2)
                gyk = round(sgy + (end_gy - sgy) * s_prog, 2)

                if n_bounces == 0:
                    z_arch = max(28.0, 0.28 * max(h0, h_contact) + 22.0) if (is_header_reb or is_scissor_reb) else max(22.0, 0.25 * max(h0, h_contact) + 18.0)
                    zk = (1.0 - u) * h0 + u * h_contact + 4.0 * u * (1.0 - u) * z_arch
                elif n_bounces == 1:
                    u_b1 = 0.58
                    if u <= u_b1:
                        w = u / u_b1
                        zk = (1.0 - w) * h0 + 4.0 * w * (1.0 - w) * 28.0
                    else:
                        w = (u - u_b1) / (1.0 - u_b1)
                        h_arch = max(12.0, 0.22 * h_contact + 10.0)
                        zk = w * h_contact + 4.0 * w * (1.0 - w) * h_arch
                else:
                    u_b1, u_b2 = 0.44, 0.72
                    if u <= u_b1:
                        w = u / u_b1
                        zk = (1.0 - w) * h0 + 4.0 * w * (1.0 - w) * 32.0
                    elif u <= u_b2:
                        w = (u - u_b1) / (u_b2 - u_b1)
                        zk = 4.0 * w * (1.0 - w) * max(40.0, 0.55 * h_contact)
                    else:
                        w = (u - u_b2) / (1.0 - u_b2)
                        h_arch = max(10.0, 0.20 * h_contact + 8.0)
                        zk = w * h_contact + 4.0 * w * (1.0 - w) * h_arch

                yk = round(gyk - max(0.0, zk), 2)
                sck = round(b_sc_start + (b_sc_end - b_sc_start) * s_prog, 4)
                br_pos.append({"t": tk, "x": xk, "y": yk, "ground_y": gyk})
                br_sc.append({"t": tk, "s": sck})
                br_rot.append({"t": tk, "r": round(720.0 + 360.0 * dt_bridge * s_prog, 1)})

            br_pos[0] = {"t": round(t_gk_blk, 4), "x": round(sx, 2), "y": round(sy, 2), "ground_y": round(sgy, 2)}
            br_pos[-1] = {"t": round(t_kick, 4), "x": ball_sx, "y": ball_sy, "ground_y": end_gy}

            # Ersetze den Platzhalter-Rebound-Abschnitt in-place (0s Lücke, 0s Levitation)
            seg_t0 = round(t_gk_blk, 3)
            seg_t1 = round(t_kick, 3)
            state.mode_timeline[int(_reb_idx)] = {
                "prop_mode_id": "ball_flight",
                "t_start": seg_t0,
                "t_end": seg_t1,
                "anim": {
                    "pos": [
                        {**p, "t": round(float(p["t"]) - seg_t0, 4)}
                        for p in br_pos
                    ],
                    "scale": [
                        {**sc, "t": round(float(sc["t"]) - seg_t0, 4)}
                        for sc in br_sc
                    ],
                    "rot": [
                        {**rt, "t": round(float(rt["t"]) - seg_t0, 4)}
                        for rt in br_rot
                    ],
                },
            }
            rebound_info["dt_bridge"] = dt_bridge
            rebound_info["n_bounces"] = n_bounces
        state.rebound_direct_finish = None
    elif is_dead_ball_fk:
        # Dead-Ball Direct Free Kick: keep ball 100% motionless (`ball_still`, 0.0 px drift)
        # at `state.ball_pos` (fk_pos) from `t_start` until exact `t_kick = t_start + contact_sec`
        locked_fk = state.ball_pos if state.ball_pos is not None else (round(shot_pos[0] + anc_x, 2), round(shot_pos[1] + anc_y, 2))
        ball_sx = round(float(locked_fk[0]), 2)
        ball_sy = round(float(locked_fk[1]), 2)
        lock_dur = round(max(0.0, t_kick - t_start), 3)
        b_sc_fk = get_step_ball_scale(ball_sy, ctx)
        if lock_dur > 0.0:
            state.mode_timeline.append({
                "prop_mode_id": "ball_still",
                "t_start": round(t_start, 3),
                "t_end": round(t_kick, 3),
                "anim": {
                    "pos": [
                        {"t": 0.0, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
                        {"t": lock_dur, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
                    ],
                    "scale": [
                        {"t": 0.0, "s": b_sc_fk},
                        {"t": lock_dur, "s": b_sc_fk},
                    ],
                },
            })
    else:
        ball_sx = round(shot_pos[0] + anc_x, 1)
        ball_sy = round(shot_pos[1] + anc_y, 1)

        # Paket F1.6: Open-Play Rolling Shot Lead-In (kein statisches Parken während der Ausholphase!).
        # Der Ball rollt mit sanfter Ausroll-Kurve und Bodenrotation exakt so vor, dass er bei t_kick
        # am Treffpunkt (ball_sx, ball_sy) eintrifft.
        t_windup_ball_start = t_start
        if state.mode_timeline and float(state.mode_timeline[-1].get("t_end", t_start)) < t_start - 0.01:
            t_windup_ball_start = round(float(state.mode_timeline[-1]["t_end"]), 3)
        start_shot_pos = state.ball_pos if state.ball_pos is not None else shot_pos
        windup_dur = max(0.01, t_kick - t_windup_ball_start)
        windup_dx = ball_sx - float(start_shot_pos[0])
        windup_dy = ball_sy - float(start_shot_pos[1])
        windup_dist = math.hypot(windup_dx, windup_dy)

        # Falls ein Open-Play-Finish ohne vorherigen Carry/Pass direkt startet (0px Abstand),
        # sanften 40px-Vorlauf in Schussrichtung ansetzen (Standards nutzen separate Resolver!).
        if windup_dist < 12.0 and not state.mode_timeline and windup_dur >= 0.12:
            lead_dx = 0.0
            lead_dy = 40.0 if ctx.is_front else 0.0
            if not ctx.is_front:
                lead_dx = -40.0 if ctx.is_away_goal else 40.0
            start_shot_pos = (round(ball_sx + lead_dx, 2), round(ball_sy + lead_dy, 2))
            windup_dx = ball_sx - start_shot_pos[0]
            windup_dy = ball_sy - start_shot_pos[1]
            windup_dist = math.hypot(windup_dx, windup_dy)

        is_aerial_windup = (
            "header" in str(f_action).lower()
            or "scissor" in str(f_action).lower()
            or "volley" in str(f_action).lower()
        )
        if is_aerial_windup and (windup_dur >= 0.08 or getattr(state, "aerial_cross_start_t", None) is not None):
            raw_cross_t_start = float(getattr(state, "aerial_cross_start_t", None) if getattr(state, "aerial_cross_start_t", None) is not None else t_start)
            state.aerial_cross_start_t = None
            cross_dur = round(min(0.78, max(0.08, t_kick - raw_cross_t_start)), 4)
            cross_t_start = round(t_kick - cross_dur, 4)
            # Echte Flanken-/Pass-Flugbahn vom Außenflügel (Boden z=0.1m -> Apex ~2.85m -> Kopfball):
            _slx_w, _sly_w = (0.0, 0.0)
            _wing_lx, _wing_ly = (0.0, 0.0)
            _has_world = hasattr(ctx.pitch, "screen_to_logical") and hasattr(ctx.pitch, "logical_to_screen")
            _use_3d_proj = bool(ctx.is_front and hasattr(ctx.pitch, "project_world_to_screen"))
            if _has_world:
                try:
                    _slx_w, _sly_w = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
                    _dir_w = 1.0 if (not ctx.is_front and ctx.is_away_goal) else -1.0
                    _wing_lx = _slx_w - _dir_w * 4.2
                    _wing_ly = (-28.0 if ctx.is_front else -16.5) if _sly_w >= 0.0 else (28.0 if ctx.is_front else 16.5)
                    _cross_sx, _cross_sy = ctx.pitch.logical_to_screen(_wing_lx, _wing_ly)
                    if ctx.is_front:
                        _frame_w = float(getattr(ctx.pitch, "width", 2560) or 2560)
                        if 180.0 <= _cross_sx <= (_frame_w - 180.0):
                            _wing_ly = -33.5 if _wing_ly < 0.0 else 33.5
                            _cross_sx, _cross_sy = ctx.pitch.logical_to_screen(_wing_lx, _wing_ly)
                except Exception:
                    _has_world = False
            if not _has_world:
                _cross_sx = float(shot_pos[0]) - (220.0 if ctx.is_away_goal else -220.0)
                _cross_sy = float(shot_pos[1]) - 60.0
            if cross_t_start > raw_cross_t_start + 0.01:
                _b_sc_wing = round(get_step_ball_scale(_cross_sy, ctx), 4)
                _pre_pos = [
                    {"t": round(raw_cross_t_start, 4), "x": round(float(_cross_sx), 2), "y": round(float(_cross_sy), 2), "ground_y": round(float(_cross_sy), 2)},
                    {"t": cross_t_start, "x": round(float(_cross_sx), 2), "y": round(float(_cross_sy), 2), "ground_y": round(float(_cross_sy), 2)},
                ]
                _pre_sc = [{"t": round(raw_cross_t_start, 4), "s": _b_sc_wing}, {"t": cross_t_start, "s": _b_sc_wing}]
                _pre_rot = [{"t": round(raw_cross_t_start, 4), "r": 0.0}, {"t": cross_t_start, "r": 0.0}]
                state.add_ball_segment(raw_cross_t_start, cross_t_start, _pre_pos, _pre_sc, _pre_rot)
            n_roll = max(10, int(round(cross_dur * 30.0)))
            head_lift_px = max(45.0, float(shot_pos[1]) - float(ball_sy))
            z_start_m = 0.10
            z_apex_m = 2.85
            z_head_m = 1.85
            px_per_m = head_lift_px / z_head_m if z_head_m > 0 else 45.0
            rot_sign = -1.0 if (ball_sx - _cross_sx) < -3.0 else 1.0
            hold_pos = []
            hold_scale = []
            hold_rot = []
            for ri in range(n_roll + 1):
                u = ri / float(n_roll)
                tk = round(cross_t_start + cross_dur * u, 4)
                z_m = (1.0 - u) * z_start_m + u * z_head_m + 4.0 * u * (1.0 - u) * (z_apex_m - 0.5 * (z_start_m + z_head_m))
                if _use_3d_proj and _has_world:
                    lx_u = _wing_lx + (_slx_w - _wing_lx) * u
                    ly_u = _wing_ly + (_sly_w - _wing_ly) * u
                    gx_u, gy_u, _ = ctx.pitch.project_world_to_screen(lx_u, ly_u, 0.0)
                    ax_u, ay_u, _ = ctx.pitch.project_world_to_screen(lx_u, ly_u, z_m)
                    xk = round(float(ax_u) + (ball_sx - float(ax_u)) * (u ** 2), 2)
                    yk = round(float(ay_u) + (ball_sy - float(ay_u)) * (u ** 2), 2)
                    gy_k = round(float(gy_u) + (float(shot_pos[1]) - float(gy_u)) * (u ** 2), 2)
                else:
                    xk = round(_cross_sx + (ball_sx - _cross_sx) * u, 2)
                    gy_k = round(_cross_sy + (float(shot_pos[1]) - _cross_sy) * u, 2)
                    yk = round(gy_k - z_m * px_per_m, 2)
                sck = round(get_step_ball_scale(gy_k, ctx), 4)
                rk = round(rot_sign * 540.0 * u, 1)
                hold_pos.append({"t": tk, "x": xk, "y": yk, "ground_y": gy_k})
                hold_scale.append({"t": tk, "s": sck})
                hold_rot.append({"t": tk, "r": rk})
            hold_pos[-1] = {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": round(float(shot_pos[1]), 2)}
            hold_scale[-1] = {"t": t_kick, "s": b_sc_shot}
            state.add_ball_segment(cross_t_start, t_kick, hold_pos, hold_scale, hold_rot)
            hold_pos = []
        elif windup_dist >= 8.0 and windup_dur >= 0.08:
            n_roll = max(6, int(round(windup_dur * 30.0)))
            rot_sign = -1.0 if windup_dx < -3.0 else 1.0
            total_roll_rot = round(rot_sign * max(110.0, min(320.0, windup_dist * 4.2)), 1)
            prev_rot = 0.0
            if state.mode_timeline:
                _prev_r = (state.mode_timeline[-1].get("anim") or {}).get("rot") or []
                if _prev_r:
                    prev_rot = float(_prev_r[-1].get("r", 0.0))
            hold_pos = []
            hold_scale = []
            hold_rot = []
            for ri in range(n_roll + 1):
                u = ri / float(n_roll)
                # Sanfte Ausroll-Kurve (Ease-Out): zügig aus dem Dribbling, sanft bremsend bis t_kick
                u_ease = 1.0 - math.pow(1.0 - u, 1.55)
                tk = round(t_windup_ball_start + windup_dur * u, 4)
                xk = round(float(start_shot_pos[0]) + windup_dx * u_ease, 2)
                yk = round(float(start_shot_pos[1]) + windup_dy * u_ease, 2)
                sck = round(get_step_ball_scale(yk, ctx), 4)
                rk = round(prev_rot + total_roll_rot * u_ease, 1)
                hold_pos.append({"t": tk, "x": xk, "y": yk, "ground_y": yk})
                hold_scale.append({"t": tk, "s": sck})
                hold_rot.append({"t": tk, "r": rk})
            hold_pos[0] = {"t": t_windup_ball_start, "x": round(float(start_shot_pos[0]), 2), "y": round(float(start_shot_pos[1]), 2), "ground_y": round(float(start_shot_pos[1]), 2)}
            hold_pos[-1] = {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy}
            hold_scale[-1] = {"t": t_kick, "s": b_sc_shot}
        else:
            prev_rot = 0.0
            if state.mode_timeline:
                _prev_r = (state.mode_timeline[-1].get("anim") or {}).get("rot") or []
                if _prev_r:
                    prev_rot = float(_prev_r[-1].get("r", 0.0))
            hold_pos = [
                {"t": t_windup_ball_start, "x": start_shot_pos[0], "y": start_shot_pos[1], "ground_y": start_shot_pos[1]},
                {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
            ]
            hold_scale = [{"t": t_windup_ball_start, "s": b_sc_shot}, {"t": t_kick, "s": b_sc_shot}]
            hold_rot = [{"t": t_windup_ball_start, "r": round(prev_rot, 1)}, {"t": t_kick, "r": round(prev_rot, 1)}]
        if hold_pos:
            state.add_ball_segment(t_windup_ball_start, t_kick, hold_pos, hold_scale, hold_rot)

    # Tor-Target auflösen
    target_str = step.finish_target or "goal_left_corner"
    if f_type == "chip":
        if "high" in target_str.lower():
            target_str = "goal_middle"
        elif "left" in target_str.lower() and "down" not in target_str.lower():
            target_str = "goal_left_down"
        elif "right" in target_str.lower() and "down" not in target_str.lower():
            target_str = "goal_right_down"
    canon_outcome = _normalize_shot_outcome(step.outcome)
    is_goal = (canon_outcome == "goal")
    is_miss_wide = (canon_outcome == "miss_wide")
    eff_gk_behavior = (
        "catch" if canon_outcome == "gk_catch"
        else ("block" if canon_outcome == "gk_block"
              else (getattr(step, "gk_behavior", None) or getattr(ctx.playbook, "gk_behavior", None) or "stay_on_line"))
    )

    lp = ctx.pitch.goal_targets.get("left_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
    rp = ctx.pitch.goal_targets.get("right_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
    goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else 1280.0

    bt = resolve_ball_target(
        target_lower=target_str.lower(),
        is_away_goal=ctx.is_away_goal,
        goal_targets=ctx.pitch.goal_targets,
        gk_behavior=eff_gk_behavior,
        is_goal=is_goal,
        fallback_tx=1280.0,
        fallback_ty=706.5,
        gk_base_x=goal_mid_x,
    )
    if is_miss_wide:
        # Send the ball visibly wide of the near post or over the crossbar (never into the net)
        if ctx.is_front:
            lp_x = float(lp.get("x", 1090.5))
            rp_x = float(rp.get("x", 1468.0))
            if "right" in target_str.lower():
                bt["ball_tx"] = round(rp_x + 85.0, 2)
                bt["ball_tx_low"] = bt["ball_tx"]
            else:
                bt["ball_tx"] = round(lp_x - 85.0, 2)
                bt["ball_tx_low"] = bt["ball_tx"]
            bt["ball_ty"] = round(float(bt["ball_ty"]) - 35.0, 2)
        else:
            # side_view: sail clearly over the crossbar and past the goal line
            bt["ball_ty"] = round(float(bt["ball_ty"]) - 75.0, 2)
            bt["ball_tx"] = round(float(bt["ball_tx"]) + (45.0 if ctx.is_away_goal else -45.0), 2)

    # Dynamische Flugzeit über Weltmeter-Distanz zum Tor (view-invariant; + optionaler shot_speed_factor aus xG/xGOT)
    dist_px = math.hypot(bt["ball_tx"] - ball_sx, bt["ball_ty"] - ball_sy)
    try:
        _raw_sf = float(getattr(ctx.playbook, "shot_speed_factor", 1.0) or 1.0)
    except (TypeError, ValueError):
        _raw_sf = 1.0
    _speed_factor = max(0.80, min(1.25, _raw_sf))
    _flight_dist_m = None
    if hasattr(ctx.pitch, "screen_to_logical"):
        try:
            _gx_fl = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            _slx_fl, _sly_fl = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
            _flight_dist_m = max(1.0, math.hypot(_gx_fl - float(_slx_fl), 0.0 - float(_sly_fl)))
        except Exception:
            _flight_dist_m = None
    if _flight_dist_m is not None:
        _base_flight_dur = max(0.50, min(1.05, _flight_dist_m / 26.0))
    else:
        _base_flight_dur = max(0.50, min(1.05, dist_px / 650.0))
    if abs(_speed_factor - 1.0) <= 1e-6:
        flight_dur = round(_base_flight_dur, 3)
    else:
        flight_dur = round(max(0.40, min(1.20, _base_flight_dur / _speed_factor)), 3)
    t_goal = t_kick + flight_dur

    is_aerial_finish = bool(
        is_direct_flank
        or "header" in str(f_action).lower()
        or "scissor" in str(f_action).lower()
        or "volley" in str(f_action).lower()
    )
    eff_ball_sy_ground = shot_pos[1] if is_aerial_finish else ball_sy
    shot_ground_pos = (float(shot_pos[0]), float(shot_pos[1]))

    # SSOT Trajektorien-Parameter aus ball_and_shots.json laden
    try:
        cfg_root = Path(ctx.project_root) / "config"
        _b_cfg = json.loads((cfg_root / "engine" / "ball_and_shots.json").read_text(encoding="utf-8-sig"))
        _traj_map = _b_cfg.get("trajectories", {})
        _traj_cfg = _traj_map.get(f_type, _traj_map.get("power", {}))
    except Exception:
        _traj_cfg = {}

    eff_zenith_m = float(_traj_cfg.get("zenith_meters", 1.5))
    try:
        _gx_est = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
        _slx_est, _sly_est = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
        _est_shot_dist_m = max(1.0, math.hypot(_gx_est - _slx_est, 0.0 - _sly_est))
    except Exception:
        _est_shot_dist_m = 14.0
    _f_act_l_zen = str(f_action).lower()
    if (
        f_type in ("tap_in", "tapin", "square_finish")
        and not bt["is_high"]
        and "header" not in _f_act_l_zen
        and "scissor" not in _f_act_l_zen
    ):
        eff_zenith_m = min(eff_zenith_m, 0.30)
    if (
        not is_aerial_finish
        and not bt["is_high"]
        and f_type not in ("chip", "lob", "panenka", "dipper", "header")
    ):
        eff_zenith_m = min(eff_zenith_m, max(0.18, min(0.75, round(_est_shot_dist_m * 0.035, 3))))

    is_away_for_gk = bool(ctx.is_away_goal or getattr(ctx.pitch, "is_away", False))
    if not ctx.is_front:
        gk_view = "CAM_side_left" if is_away_for_gk else "CAM_side_right"
    else:
        gk_view = rotate_cam_view("CAM_front", ctx.view_id_str)

    if is_dead_ball_fk:
        # Direct free kick: elevate arc cleanly over jumping wall + apply curve_px/effet
        has_fk_wall = (getattr(step, "wall_count", None) != 0)
        if has_fk_wall:
            eff_zenith_m = max(eff_zenith_m, 3.05 if bool(getattr(step, "wall_jump", True)) else 2.85)
        else:
            eff_zenith_m = max(eff_zenith_m, 2.35)
        raw_curve_px = getattr(step, "curve_px", None)
        if raw_curve_px is not None:
            fk_lat_curve = round(float(raw_curve_px) * 0.04, 2)
        else:
            fk_lat_curve = 1.6 if str(f_action).lower() == "free_kick_r" else -1.6
    else:
        has_fk_wall = False
        fk_lat_curve = None

    shot_context = {
        "t_kick": t_kick,
        "flight_duration": flight_dur,
        "ball_tx": bt["ball_tx"],
        "ball_ty": bt["ball_ty"],
        "ball_tx_low": bt.get("ball_tx_low", bt["ball_tx"]),
        "ball_ty_low": bt.get("ball_ty_low", bt["ball_ty"]),
        "ball_sx": ball_sx,
        "ball_sy": ball_sy,
        "ball_sy_ground": eff_ball_sy_ground,
        "passer_pos": getattr(state, "last_passer_pos", None),
        "passer_actor": getattr(state, "last_passer_actor", None),
        "last_pass_info": getattr(state, "last_pass_info", None),
        "passer_setup": getattr(ctx.playbook, "passer_setup", None),
        "finish_type": getattr(step, "finish_type", None) or getattr(ctx.playbook, "finish_type", None) or f_type,
        "shot_modifier": getattr(step, "shot_modifier", None) or getattr(ctx.playbook, "shot_modifier", None),
        "target_side": bt["target_side"],
        "is_corner": bt["is_corner"],
        "is_high": bt["is_high"],
        "is_goal": is_goal,
        "is_away": ctx.is_away_goal,
        "gk_view": gk_view,
        "total_duration": t_goal + 4.0,
        "gk_behavior": eff_gk_behavior,
        "block_direction": "neben_tor" if is_miss_wide else (step.block_direction or "ins_feld"),
        "is_miss": is_miss_wide,
        **(
            {"rebound_anchor": (
                {"x": float(_rp_scr[0]), "y": float(_rp_scr[1])}
                for _rp_scr in [resolve_pos_to_screen(getattr(step, "rebound_target_pos", None) or getattr(step, "rebound_pos", None), ctx.pitch, (1280.0, 820.0))]
            ).__next__()}
            if (canon_outcome == "gk_block" and (getattr(step, "rebound_target_pos", None) or getattr(step, "rebound_pos", None)))
            else {}
        ),
        **(
            {"rebound_apex_px": float(getattr(step, "rebound_apex_px"))}
            if getattr(step, "rebound_apex_px", None) is not None
            else {}
        ),
        "zenith_meters": eff_zenith_m,
        "apex_p": 0.42 if (is_dead_ball_fk and has_fk_wall) else float(_traj_cfg.get("apex_p", 0.5)),
        "is_free_kick": bool(is_dead_ball_fk),
        "is_free_kick_over_wall": bool(is_dead_ball_fk and has_fk_wall),
        "spin_degrees": float(_traj_cfg.get("spin_degrees", 720.0)),
        "target": target_str,
        **({"lateral_offset_logical": fk_lat_curve} if fk_lat_curve is not None else {}),
    }

    # Paket J1: Lupfer / Spitzeln (`lob_finish` / trajectory="lob") -> steile Bogen-Parabel über den Keeper
    if is_lob_finish_step(step, ctx.playbook):
        flight_dur = apply_lob_shot_context_overrides(shot_context, dist_px, t_kick)
        t_goal = t_kick + flight_dur
        shot_context["total_duration"] = t_goal + 4.0

    # Abgefälschter Schuss (Deflection) vs. aktiver Abwehrblock (defender_block)
    shot_mod = getattr(step, "shot_modifier", None) or getattr(ctx.playbook, "shot_modifier", None)
    is_deflected = (shot_mod == "deflected" or bool(getattr(step, "is_deflected", False)) or bool(getattr(ctx.playbook, "is_deflected", False)))
    is_defender_blocked = (not is_deflected) and (canon_outcome == "defender_block")
    t_deflect = None
    if is_deflected:
        is_goal = True
        initial_target = target_str
        if "right" in initial_target.lower():
            deflected_target = "goal_left_corner"
        elif "left" in initial_target.lower():
            deflected_target = "goal_right_corner"
        else:
            deflected_target = "goal_left_corner"
        
        bt_def = resolve_ball_target(
            target_lower=deflected_target.lower(),
            is_away_goal=ctx.is_away_goal,
            goal_targets=ctx.pitch.goal_targets,
            gk_behavior="block",
            is_goal=True,
            fallback_tx=1280.0,
            fallback_ty=706.5,
            gk_base_x=goal_mid_x,
        )
        
        # Der Schuss startet gezielt auf das ursprüngliche Ziel (z.B. rechte Torecke)
        init_tx = float(bt["ball_tx"])
        init_ty = float(bt["ball_ty"])
        init_ty_low = float(bt.get("ball_ty_low") or (init_ty + 114.0 if ctx.is_front else init_ty + 25.0))
        
        # Abfälschpunkt liegt bei 36% der Flugbahn exakt auf dem Vektor zum Initial-Ziel!
        p_def = 0.36
        deflect_x = round(shot_pos[0] + (init_tx - shot_pos[0]) * p_def, 1)
        deflect_ground_y = round(shot_pos[1] + (init_ty_low - shot_pos[1]) * p_def, 1)
        # Visuelle Ballhöhe beim Treffen der Grätsche (Knie-/Schienbeinhöhe ~20px über Rasen)
        deflect_y = round(deflect_ground_y - 20.0, 1)
        t_deflect = round(t_kick + 0.18, 3)

        # Defender block (body_block als realistischer Standard; slide_tackle explizit optional)
        # WICHTIG: Niemals jump_block oder wall_jump im offenen Spiel verwenden!
        deflect_style = (
            getattr(step, "deflect_style", None)
            or getattr(ctx.playbook, "deflect_style", None)
            or "body_block"
        )
        if not def_actor or def_actor == gk_actor:
            def_actor = resolve_actor_id(None, ctx.playbook, default_role="defender")
        if def_actor and def_actor != gk_actor:
            # Blickrichtung des Verteidigers: Er blickt dem Schützen/anfliegenden Ball entgegen
            vec_to_shooter_x = shot_pos[0] - deflect_x
            vec_to_shooter_y = shot_pos[1] - deflect_ground_y
            def_view = determine_step_view(
                step,
                vec_to_shooter_x,
                vec_to_shooter_y,
                ctx,
                current_view=None,
                default_front="CAM_front"
            )
            state.entity_views[def_actor] = def_view

            from pipeline.core.action_library import has_rendered_action_sprite

            def_cfg = load_player_config(def_actor, ctx.project_root)
            def_club = def_cfg.get("club_id") or getattr(ctx.playbook, "defending_team", None) or getattr(ctx.playbook, "away_team", "") or ""
            def_kit = def_cfg.get("kit_id") or getattr(ctx.playbook, "away_kit", "away") or "away"

            use_chest_block = (
                deflect_style in ("chest_block", "block_chest_turn", "wall_block")
                or (deflect_style == "auto" and bool(bt.get("is_high", False)))
            )

            if deflect_style == "slide_tackle":
                # Explizite Grätsche: contact_frame=18 (0.60s) exakt auf t_deflect synchronisiert!
                slide_contact_sec = 18.0 / 30.0
                t_block_start = round(max(0.0, t_deflect - slide_contact_sec), 3)
                t_block_dur = get_action_duration("slide_tackle", 1.80)
                block_action = "slide_tackle"
                start_block_x = deflect_x - 35.0 if bt["target_side"] == "right" else deflect_x + 35.0
                start_block_y = deflect_ground_y - 15.0 if ctx.is_front else deflect_ground_y
            elif use_chest_block:
                # Übergangs-Fallback auf aktives receive_r/l (archiviertes block_chest_turn_* entfernt)
                block_action = "receive_r" if bt["target_side"] == "right" else "receive_l"
                block_contact_sec = 15.0 / 30.0
                t_block_start = round(max(0.0, t_deflect - block_contact_sec), 3)
                t_block_dur = get_action_duration(block_action, 1.00)
                start_block_x = deflect_x - 18.0 if bt["target_side"] == "right" else deflect_x + 18.0
                start_block_y = deflect_ground_y - 6.0 if ctx.is_front else deflect_ground_y
            else:
                # Standard "body_block": Natürliches tiefes Fuß-/Schienbein-Blockmanöver (receive_r / receive_l)
                # mit contact_frame=15 (0.50s) exakt auf t_deflect synchronisiert!
                block_action = "receive_r" if bt["target_side"] == "right" else "receive_l"
                block_contact_sec = 15.0 / 30.0
                t_block_start = round(max(0.0, t_deflect - block_contact_sec), 3)
                t_block_dur = get_action_duration(block_action, 1.00)
                start_block_x = deflect_x - 20.0 if bt["target_side"] == "right" else deflect_x + 20.0
                start_block_y = deflect_ground_y - 8.0 if ctx.is_front else deflect_ground_y

            state.entity_positions[def_actor] = (start_block_x, start_block_y)

            state.schedule_actor_action(
                actor=def_actor,
                action_id=block_action,
                t_start=t_block_start,
                dur=t_block_dur,
                start_pos=(start_block_x, start_block_y),
                target_pos=(deflect_x, deflect_ground_y),
                view=def_view,
                loop=False
            )
            state.entity_positions[def_actor] = (deflect_x, deflect_ground_y)

            # Nach dem unglücklichen Abfälschen: Verteidiger bleibt fassungslos stehen
            t_dis = round(t_block_start + t_block_dur, 3)
            dur_dis = round(max(1.0, (t_goal + 4.0) - t_dis), 3)
            state.schedule_actor_action(
                actor=def_actor,
                action_id="disappointed",
                t_start=t_dis,
                dur=dur_dis,
                start_pos=(deflect_x, deflect_ground_y),
                target_pos=(deflect_x, deflect_ground_y),
                view=def_view,
                loop=True
            )

        # Torwart reagiert erst NACH t_kick (Push-Off bei t_kick + 0.12s) auf die ursprüngliche Schussrichtung!
        gk_pb = ctx.playbook or OpenPlayPlaybook(playbook_type="open_play", cast={"striker": shooter, "gk": gk_actor})
        gk_shot_ctx = dict(shot_context)
        gk_shot_ctx["is_goal"] = False
        gk_shot_ctx["is_deflection_reaction"] = True
        gk_shot_ctx["min_pushoff_after_kick_sec"] = 0.12
        gk_shot_ctx["target"] = initial_target
        gk_shot_ctx["ball_tx"] = bt["ball_tx"]
        gk_shot_ctx["ball_ty"] = bt["ball_ty"]
        gk_entity, ball_impact = resolve_goalkeeper(gk_pb, gk_shot_ctx, ctx.pitch, ctx.bg_ctx)

        # Ball fliegt abgefälscht ins entgegengesetzte Eck (scharfe, realistische 30fps-Parabel unter der Latte)
        deflect_flight_dur = 0.56
        t_goal = round(t_deflect + deflect_flight_dur, 3)
        b_sc_def = get_step_ball_scale(deflect_ground_y, ctx)
        target_tx = bt_def["ball_tx"]
        target_ty = bt_def["ball_ty"]
        target_ty_low = float(bt_def.get("ball_ty_low") or (target_ty + 114.0 if ctx.is_front else target_ty + 25.0))
        if not ctx.is_front:
            # In side_view sauber unterhalb der Querlatte ins Tor einfliegen (kein Clipping hinter bg_goal_mask)
            target_ty = round(max(float(target_ty), float(target_ty_low) - 88.0), 2)
        b_sc_goal = get_step_ball_scale(target_ty_low, ctx)

        # Segment 1: Schuss bis Verteidiger (Flug auf Kniehöhe zum Abprallpunkt)
        b_sc_shot = get_step_ball_scale(shot_pos[1], ctx)
        shot_keys_1 = [
            {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": shot_pos[1]},
            {"t": t_deflect, "x": deflect_x, "y": deflect_y, "ground_y": deflect_ground_y},
        ]
        state.add_ball_segment(t_kick, t_deflect, shot_keys_1, [{"t": t_kick, "s": b_sc_shot}, {"t": t_deflect, "s": b_sc_def}], [{"t": t_kick, "r": 0.0}, {"t": t_deflect, "r": 360.0}])

        # Segment 2: Abgefälschte Bogenlampe ins Gegeneck — 30fps-abgetastete glatte Parabel!
        # C0-stetig an t_deflect und t_goal, physikalisch stetiges ground_y & Tiefenskalierung,
        # giftige Bogenlampe (arc_lift = 105px, steigt über Keeper und senkt sich ins Eck).
        n_parabola_steps = max(16, int(round(deflect_flight_dur * 30.0)))
        arc_lift_px = 38.0 if ctx.is_front else 26.0
        shot_keys_2 = []
        scale_keys_2 = []
        rot_keys_2 = []
        for k_i in range(n_parabola_steps + 1):
            u = k_i / float(n_parabola_steps)
            tk = round(t_deflect + deflect_flight_dur * u, 4)
            xk = round(deflect_x + (target_tx - deflect_x) * u, 2)
            gyk = round(deflect_ground_y + (target_ty_low - deflect_ground_y) * u, 2)
            yk = round(deflect_y + (target_ty - deflect_y) * u - 4.0 * arc_lift_px * u * (1.0 - u), 2)
            sck = round(get_step_ball_scale(gyk, ctx), 4)
            rk = round(360.0 + 720.0 * u, 1)
            shot_keys_2.append({"t": tk, "x": xk, "y": yk, "ground_y": gyk})
            scale_keys_2.append({"t": tk, "s": sck})
            rot_keys_2.append({"t": tk, "r": rk})
        # Exakte Endpunkte garantieren C0-Stetigkeit ohne Rundungsdrift
        shot_keys_2[0] = {"t": t_deflect, "x": deflect_x, "y": deflect_y, "ground_y": deflect_ground_y}
        shot_keys_2[-1] = {"t": t_goal, "x": target_tx, "y": target_ty, "ground_y": target_ty_low}
        scale_keys_2[0] = {"t": t_deflect, "s": b_sc_def}
        scale_keys_2[-1] = {"t": t_goal, "s": b_sc_goal}
        state.add_ball_segment(t_deflect, t_goal, shot_keys_2, scale_keys_2, rot_keys_2)

        # Segment 3 & 4 (Paket F1.6): Realistische Schwerkraft-Fallphysik im Tornetz auf den Rasenboden (z = 0)
        # + kurzer gedämpfter 1. Boden-Aufprall + ruhiges Ausrollen innerhalb des Torraums (kein Schweben!).
        if ctx.is_front:
            goalline_y = float(lp.get("y", 706.5)) if isinstance(lp, dict) and "y" in lp else 706.5
            net_floor_y = round(max(target_ty_low, goalline_y - 3.5), 1)
        else:
            net_floor_y = round(float(target_ty_low), 1)

        drop_dur = 0.38
        bounce_dur = 0.16
        t_bounce_1 = round(t_goal + drop_dur, 3)
        t_settle = round(t_bounce_1 + bounce_dur, 3)  # t_goal + 0.54s (< 0.60s) -> z == 0!
        t_end_total = max(6.0, round(t_goal + 4.0, 3))
        z_in_net = 1900.0 if ctx.is_front else 2900.0
        b_sc_net = get_step_ball_scale(net_floor_y, ctx)

        drop_h = max(0.0, net_floor_y - target_ty)
        bounce_h = min(16.0, max(5.0, drop_h * 0.13)) if drop_h > 12.0 else 0.0
        if not ctx.is_front:
            # In side_view sichtbar tiefer ins Netz einlaufen statt senkrecht hinter dem Pfosten abzufallen
            net_drift_x = 34.0 if (ctx.is_away_goal or target_tx > 1280.0) else -34.0
        else:
            net_drift_x = 10.0 if target_tx < goal_mid_x else -10.0

        # Segment 3: Schwerkraft-Fall (y ~ t^2) + gedämpfter 1. Boden-Aufprall bei 30fps
        n_drop_steps = max(10, int(round(drop_dur * 30.0)))
        n_bounce_steps = max(5, int(round(bounce_dur * 30.0)))
        shot_keys_3 = []
        scale_keys_3 = []
        rot_keys_3 = []
        for di in range(n_drop_steps + 1):
            u = di / float(n_drop_steps)
            tk = round(t_goal + drop_dur * u, 4)
            xk = round(target_tx + net_drift_x * 0.65 * (1.0 - (1.0 - u) ** 2), 2)
            # Gravitation: beschleunigter Fall bis auf den Rasen (net_floor_y)
            yk = round(target_ty + drop_h * (u ** 2), 2)
            gyk = round(target_ty_low + (net_floor_y - target_ty_low) * u, 2)
            sck = round(get_step_ball_scale(gyk, ctx), 4)
            rk = round(1080.0 + 140.0 * u, 1)
            shot_keys_3.append({"t": tk, "x": xk, "y": yk, "ground_y": gyk})
            scale_keys_3.append({"t": tk, "s": sck})
            rot_keys_3.append({"t": tk, "r": rk})

        x_at_b1 = shot_keys_3[-1]["x"]
        for bi in range(1, n_bounce_steps + 1):
            v = bi / float(n_bounce_steps)
            tk = round(t_bounce_1 + bounce_dur * v, 4)
            xk = round(x_at_b1 + net_drift_x * 0.35 * v, 2)
            yk = round(net_floor_y - 4.0 * bounce_h * v * (1.0 - v), 2)
            rk = round(1220.0 + 50.0 * v, 1)
            shot_keys_3.append({"t": tk, "x": xk, "y": yk, "ground_y": net_floor_y})
            scale_keys_3.append({"t": tk, "s": round(b_sc_net, 4)})
            rot_keys_3.append({"t": tk, "r": rk})

        # Exakte Endpunkte für C0-Stetigkeit und garantiert z == 0 (y == ground_y == net_floor_y) bei t_settle
        x_settle = round(target_tx + net_drift_x, 2)
        shot_keys_3[0] = {"t": t_goal, "x": target_tx, "y": target_ty, "ground_y": target_ty_low}
        shot_keys_3[-1] = {"t": t_settle, "x": x_settle, "y": net_floor_y, "ground_y": net_floor_y}
        scale_keys_3[0] = {"t": t_goal, "s": round(b_sc_goal, 4)}
        scale_keys_3[-1] = {"t": t_settle, "s": round(b_sc_net, 4)}
        state.add_ball_segment(
            t_goal,
            t_settle,
            shot_keys_3,
            scale_keys_3,
            rot_keys_3,
            z_index=z_in_net,
            prop_mode_id="ball_flight",
        )

        # Segment 4: Ruhiges Ausrollen & Liegenbleiben auf dem Rasen im Tor (z == 0)
        x_final = round(x_settle + (6.0 if net_drift_x > 0 else -6.0), 2)
        shot_keys_4 = [
            {"t": t_settle, "x": x_settle, "y": net_floor_y, "ground_y": net_floor_y},
            {"t": round(min(t_end_total, t_settle + 0.65), 3), "x": x_final, "y": net_floor_y, "ground_y": net_floor_y},
            {"t": t_end_total, "x": x_final, "y": net_floor_y, "ground_y": net_floor_y},
        ]
        state.add_ball_segment(
            t_settle,
            t_end_total,
            shot_keys_4,
            [{"t": t_settle, "s": b_sc_net}, {"t": t_end_total, "s": b_sc_net}],
            [{"t": t_settle, "r": 1270.0}, {"t": t_end_total, "r": 1300.0}],
            z_index=z_in_net,
            prop_mode_id="ball_still",
        )

        shot_context["t_kick"] = t_deflect
        shot_context["flight_duration"] = deflect_flight_dur
        shot_context["ball_tx"] = bt_def["ball_tx"]
        shot_context["ball_ty"] = bt_def["ball_ty"]
        shot_context["is_goal"] = True
        shot_context["target"] = deflected_target
        target_str = deflected_target
    elif is_defender_blocked:
        # Aktiver Abwehrblock (outcome == "defender_block"):
        # Blocker fängt den Schuss bei 35% Flugbahn ab -> Ball prallt vom Tor weg, is_goal=False, GK bleibt wach.
        is_goal = False
        init_tx = float(bt["ball_tx"])
        init_ty_low = float(bt.get("ball_ty_low") or (float(bt["ball_ty"]) + (114.0 if ctx.is_front else 25.0)))
        p_blk = 0.35
        blk_x = round(shot_pos[0] + (init_tx - shot_pos[0]) * p_blk, 1)
        blk_gy = round(shot_pos[1] + (init_ty_low - shot_pos[1]) * p_blk, 1)
        blk_y = round(blk_gy - 22.0, 1)
        t_block = round(t_kick + 0.18, 3)

        blk_actor = (
            getattr(step, "secondary_actor", None)
            or getattr(ctx.playbook, "defender_id", None)
            or getattr(getattr(ctx.playbook, "cast", None), "defender", None)
            or "defender"
        )
        if blk_actor == shooter:
            blk_actor = "defender"
        blk_view = resolve_actor_view_from_vectors(
            (blk_x, blk_gy),
            shot_pos,
            camera_view=ctx.view_id_str,
            fallback_view="CAM_front" if ctx.is_front else ("CAM_side_left" if ctx.is_away_goal else "CAM_side_right"),
            use_eight_way=is_eight_way_active(ctx),
        )
        state.entity_views[blk_actor] = blk_view
        blk_act = "receive_r" if bt["target_side"] == "right" else "receive_l"
        t_blk_start = round(max(0.0, t_block - 15.0 / 30.0), 3)
        t_blk_dur = get_action_duration(blk_act, 1.00)
        state.schedule_actor_action(
            actor=blk_actor,
            action_id=blk_act,
            t_start=t_blk_start,
            dur=t_blk_dur,
            start_pos=(blk_x, blk_gy),
            target_pos=(blk_x, blk_gy),
            view=blk_view,
            loop=False,
        )
        state.entity_positions[blk_actor] = (blk_x, blk_gy)

        # Ball Segment 1: Schuss bis zum Block
        b_sc_s = get_ball_scale(ball_sy, ctx.bg_ctx)
        b_sc_b = get_ball_scale(blk_gy, ctx.bg_ctx)
        state.add_ball_segment(
            t_kick,
            t_block,
            [
                {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
                {"t": t_block, "x": blk_x, "y": blk_y, "ground_y": blk_gy},
            ],
            [{"t": t_kick, "s": b_sc_s}, {"t": t_block, "s": b_sc_b}],
            [{"t": t_kick, "r": 0.0}, {"t": t_block, "r": 240.0}],
            prop_mode_id="ball_flight",
        )

        # Ball Segment 2: Abprall weg vom Tor Richtung Halbfeld/Seitenlinie
        reb_dx = -0.55 * (init_tx - shot_pos[0]) + (95.0 if bt["target_side"] == "right" else -95.0)
        reb_dy = -0.35 * (init_ty_low - shot_pos[1]) + (35.0 if ctx.is_front else 25.0)
        reb_x = round(max(120.0, min(2440.0, blk_x + reb_dx)), 1)
        reb_gy = round(max(450.0, min(1320.0, blk_gy + reb_dy)), 1)
        t_reb_end = round(t_block + 0.65, 3)
        b_sc_r = get_ball_scale(reb_gy, ctx.bg_ctx)
        n_rb = 18
        rb_pos, rb_sc, rb_rot = [], [], []
        for k in range(n_rb + 1):
            u = k / float(n_rb)
            tk = round(t_block + 0.65 * u, 4)
            xk = round(blk_x + (reb_x - blk_x) * u, 2)
            gyk = round(blk_gy + (reb_gy - blk_gy) * u, 2)
            yk = round(blk_y + (reb_gy - blk_y) * u - 4.0 * 44.0 * u * (1.0 - u), 2)
            rb_pos.append({"t": tk, "x": xk, "y": yk, "ground_y": gyk})
            rb_sc.append({"t": tk, "s": round(b_sc_b + (b_sc_r - b_sc_b) * u, 4)})
            rb_rot.append({"t": tk, "r": round(240.0 + 480.0 * u, 1)})
        state.add_ball_segment(t_block, t_reb_end, rb_pos, rb_sc, rb_rot, prop_mode_id="ball_flight")

        t_end_blk = round(t_reb_end + 1.4, 3)
        state.add_ball_segment(
            t_reb_end,
            t_end_blk,
            [{"t": t_reb_end, "x": reb_x, "y": reb_gy, "ground_y": reb_gy}, {"t": t_end_blk, "x": reb_x, "y": reb_gy, "ground_y": reb_gy}],
            [{"t": t_reb_end, "s": b_sc_r}, {"t": t_end_blk, "s": b_sc_r}],
            [{"t": t_reb_end, "r": 720.0}, {"t": t_end_blk, "r": 720.0}],
            prop_mode_id="ball_still",
        )
        t_goal = t_block
        shot_context["is_goal"] = False
        shot_context["gk_behavior"] = "stay_on_line"
        shot_context["flight_duration"] = 0.18

    # Torwart auflösen (falls nicht bereits durch Deflection aufgelöst oder durch Rebound übernommen)
    gk_pb = ctx.playbook or OpenPlayPlaybook(playbook_type="open_play", cast={"striker": shooter, "gk": gk_actor})
    if hasattr(gk_pb, "model_copy"):
        gk_pb = gk_pb.model_copy(update={
            "outcome": canon_outcome,
            "gk_behavior": eff_gk_behavior,
            "block_direction": "neben_tor" if is_miss_wide else (step.block_direction or "ins_feld"),
        })
    if hasattr(gk_pb, "cast") and gk_pb.cast:
        if hasattr(gk_pb.cast, "gk"):
            gk_pb.cast.gk = gk_actor
        elif isinstance(gk_pb.cast, dict):
            gk_pb.cast["gk"] = gk_actor

    if not is_deflected and getattr(state, "first_gk_entity", None):
        from pipeline.resolvers.gk_resolver import append_gk_second_save_action
        gk_entity = append_gk_second_save_action(
            state.first_gk_entity,
            t_kick_2=t_kick,
            t_goal_2=t_goal,
            ball_tx_2=float(bt["ball_tx"]),
            ball_ty_2=float(bt["ball_ty"]),
            is_goal_2=bool(is_goal),
            gk_behavior_2=eff_gk_behavior,
            is_front=ctx.is_front,
            is_away=ctx.is_away_goal,
            total_duration=max(t_goal + 2.5, float(shot_context.get("total_duration", t_goal + 2.5))),
            bg_ctx=ctx.bg_ctx,
            target_side_2=str(bt.get("target_side") or target_str or ""),
        )
        ball_impact = {
            "ball_tx": bt["ball_tx"],
            "ball_ty": bt["ball_ty"],
            "t_goal": t_goal,
            "target_side": bt["target_side"],
            "is_goal": is_goal,
            "t_drop": t_goal + 0.35,
        }
    elif not is_deflected:
        gk_entity, ball_impact = resolve_goalkeeper(gk_pb, shot_context, ctx.pitch, ctx.bg_ctx)
        # In side_view bei echtem Torabschluss: Perspektiv-gestauchte gk_block_short_*
        # auf echten Hechtsprung (gk_jump_*) umstellen und Dive-Start auf <= t_kick synchronisieren.
        if gk_entity and not ctx.is_front and is_goal:
            gk_acts = gk_entity.get("actions") or []
            t_cur_gk = 0.0
            for _ga in gk_acts:
                _ga_id = str(_ga.get("action_id", ""))
                if _ga_id in ("gk_block_short_l", "gk_block_short_r"):
                    _ga["action_id"] = "gk_jump_l" if _ga_id.endswith("_l") else "gk_jump_r"
                    _ga["duration_sec"] = round(min(float(_ga.get("duration_sec", 1.4)), max(0.55, flight_dur + 0.15)), 3)
                    if t_cur_gk > t_kick + 0.02:
                        # Vorausgehendes gk_idle kuerzen, damit Dive spaetestens bei t_kick startet
                        _excess = t_cur_gk - t_kick
                        for _prev_ga in reversed(gk_acts[:gk_acts.index(_ga)]):
                            if _prev_ga.get("action_id") == "gk_idle" and float(_prev_ga.get("duration_sec", 0.0)) > 0.15:
                                _take = min(_excess, float(_prev_ga["duration_sec"]) - 0.10)
                                _prev_ga["duration_sec"] = round(float(_prev_ga["duration_sec"]) - _take, 3)
                                _excess -= _take
                                if _excess <= 1e-3:
                                    break
                    break
                t_cur_gk += float(_ga.get("duration_sec", 0.0))
        # SSOT GK Catch/Block Timing Alignment (Deadball & Open Play Saves):
        # Ensure GK dive NEVER starts before t_kick + reaction_time while keeping peak contact_frame
        # synchronized to t_save (t_goal) within ±0.05s by trimming excess pre-jump crouch frames.
        if gk_entity and canon_outcome in ("gk_catch", "gk_block"):
            _gk_acts = gk_entity.get("actions") or []
            _t_cur = 0.0
            for _di, _da in enumerate(_gk_acts):
                _da_id = str(_da.get("action_id") or "")
                if any(_da_id.startswith(p) for p in ("gk_jump_catch_", "gk_jump_", "gk_block_")):
                    _c_frame = 34
                    _fps_gk = 30.0
                    try:
                        from pipeline.core.common import resolve_action_path
                        _gfile = resolve_action_path(ctx.project_root / "config" / "actions", _da_id)
                        if _gfile.exists():
                            _gcfg = json.loads(_gfile.read_text(encoding="utf-8-sig"))
                            _gt = _gcfg.get("timing") or {}
                            _c_frame = int(_gt.get("contact_frame", 34) or 34)
                            _fps_gk = float(_gt.get("fps", 30.0) or 30.0)
                    except Exception:
                        pass
                    _old_sf = int(_da.get("start_frame") or 1)
                    _contact_rel_sec = max(0.20, (_c_frame - _old_sf) / max(1.0, _fps_gk))
                    _min_dive_start = round(t_kick + 0.08, 3)
                    _desired_dive_start = round(t_goal - _contact_rel_sec, 3)
                    # If natural dive start precedes t_kick + reaction, trim pre-jump windup frames
                    # (up to frame 16, before takeoff) so dive starts >= t_kick + 0.08 AND peaks at t_goal!
                    if _desired_dive_start < _min_dive_start:
                        _trim_sec = min(0.50, _min_dive_start - _desired_dive_start)
                        _trim_frames = int(round(_trim_sec * _fps_gk))
                        _new_sf = min(max(1, _c_frame - 8), _old_sf + _trim_frames)
                        _actual_trim = round((_new_sf - _old_sf) / max(1.0, _fps_gk), 3)
                        if _actual_trim > 0.005:
                            _da["start_frame"] = _new_sf
                            _da["duration_sec"] = round(max(0.40, float(_da.get("duration_sec", 1.5)) - _actual_trim), 3)
                            _rts = _da.get("routes") or []
                            if _rts:
                                _shifted = []
                                for _r in _rts:
                                    _nt = round(max(0.0, float(_r.get("t", 0.0)) - _actual_trim), 3)
                                    if not _shifted or _nt > _shifted[-1]["t"] + 1e-4:
                                        _shifted.append({"t": _nt, "x": _r.get("x", 0.0), "y": _r.get("y", 0.0)})
                                if _shifted and _shifted[0]["t"] > 0.0:
                                    _shifted.insert(0, {"t": 0.0, "x": 0.0, "y": 0.0})
                                _da["routes"] = _shifted
                            _contact_rel_sec = round((_c_frame - _new_sf) / max(1.0, _fps_gk), 3)
                            _desired_dive_start = round(t_goal - _contact_rel_sec, 3)
                    _delta_start = round(_desired_dive_start - _t_cur, 3)
                    if _delta_start > 0.03:
                        # Delay dive start cleanly by extending/inserting gk_idle before dive
                        if _di > 0 and str(_gk_acts[_di - 1].get("action_id") or "") == "gk_idle":
                            _prev_d = round(float(_gk_acts[_di - 1].get("duration_sec", 0.0)) + _delta_start, 3)
                            _gk_acts[_di - 1]["duration_sec"] = _prev_d
                            _gk_acts[_di - 1]["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _prev_d, "x": 0.0, "y": 0.0}]
                        else:
                            _gk_acts.insert(0, {
                                "action_id": "gk_idle",
                                "duration_sec": _delta_start,
                                "start_frame": 0,
                                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _delta_start, "x": 0.0, "y": 0.0}],
                            })
                    elif _delta_start < -0.03 and _di > 0:
                        # Shorten preceding gk_idle so dive peak hits t_goal on time
                        _need_cut = abs(_delta_start)
                        for _pi in range(_di - 1, -1, -1):
                            if str(_gk_acts[_pi].get("action_id") or "") == "gk_idle":
                                _pd = float(_gk_acts[_pi].get("duration_sec", 0.0))
                                _take = min(_need_cut, max(0.0, _pd - 0.04))
                                if _take > 0.005:
                                    _nd = round(_pd - _take, 3)
                                    _gk_acts[_pi]["duration_sec"] = _nd
                                    _gk_acts[_pi]["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _nd, "x": 0.0, "y": 0.0}]
                                    _need_cut -= _take
                                if _need_cut <= 0.01:
                                    break
                    break
                _t_cur += float(_da.get("duration_sec", 0.0) or 0.0)
    if gk_entity:
        gk_cfg = load_player_config(gk_actor, ctx.project_root)
        if "club_id" not in gk_entity or not gk_entity["club_id"]:
            gk_entity["club_id"] = gk_cfg.get("club_id") or getattr(ctx.playbook, "away_team", "vfb_stuttgart")
        if "kit_id" not in gk_entity or not gk_entity["kit_id"]:
            gk_entity["kit_id"] = gk_cfg.get("kit_id") or getattr(ctx.playbook, "away_kit", "gk_away")

    if is_deflected or is_defender_blocked:
        ball_props = [{
            "prop_entity_id": "ball",
            "prop_id": "ball_standard",
            "prop_mode_id": "ball_flight",
            "src": "assets/props/ball/ball_standard.png",
            "z_index": Z_BALL if ctx.is_front else 3150.0,
            "use_projection_scale": True,
            "scale_factor": 1.0,
            "mode_timeline": list(state.mode_timeline)
        }]
    else:
        # Ballphysik (Flug, Netz-Wobble oder Doppel-Bounce an die Bande)
        ball_props = resolve_shot_physics(
            playbook=gk_pb,
            shot_context=shot_context,
            ball_impact=ball_impact,
            bg_ctx=ctx.bg_ctx,
            pitch=ctx.pitch,
            fps=ctx.fps
        )

    state.current_time = round(t_goal + 3.0, 3)
    return {
        "gk_entity": gk_entity,
        "ball_props": ball_props,
        "shot_modifier": "deflected" if is_deflected else getattr(step, "shot_modifier", None),
        "is_deflected": is_deflected,
        "t_deflect": t_deflect if is_deflected else None,
        "is_rebound": bool(getattr(state, "is_rebound_sequence", False)),
        "t_kick": t_kick,
        "t_goal": t_goal,
        "t_finish_end": round(t_start + shot_act_dur, 3),
        "is_goal": is_goal,
        "outcome": canon_outcome,
        "shooter": shooter,
        "target": target_str,
        "ball_sx": ball_sx,
        "ball_sy": ball_sy,
        "shot_ground_x": shot_ground_pos[0],
        "shot_ground_y": shot_ground_pos[1],
        "ball_tx": bt["ball_tx"],
        "ball_ty": bt["ball_ty"],
        "target_side": bt["target_side"],
        "is_high": bt["is_high"],
        "is_scissor": is_scissor,
        "pre_scissor_view": pre_scissor_view
    }

