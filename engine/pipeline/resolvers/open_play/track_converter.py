"""Layer 2: Converts player tracks into atomic open-play steps."""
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
from pipeline.resolvers.open_play.passing import calculate_receiver_reception_point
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

def convert_player_tracks_to_steps(tracks: Dict[str, Any], pitch: Pitch) -> List[PlayStep]:
    """Konvertiert isolierte Multi-Player Tracks chronologisch entlang der Ballbesitz-Kette (Possession Chain)."""
    steps: List[PlayStep] = []
    if not tracks:
        return steps

    def get_val(obj, key, default=None):
        if hasattr(obj, key):
            val = getattr(obj, key)
            return val if val is not None else default
        elif isinstance(obj, dict):
            val = obj.get(key)
            return val if val is not None else default
        return default

    def camera_fields(action):
        return {
            "camera_focus": get_val(action, "camera_focus", "auto"),
            "camera_zoom": get_val(action, "camera_zoom"),
        }

    track_keys = list(tracks.keys())
    WITH_BALL_TYPES = {"carry", "skill", "finish", "pass", "flank", "corner_kick", "free_kick", "lob_finish", "self_layoff", "aerial_duel", "clearance_fail"}

    # Track-Zustände initialisieren
    cur_pos = {}
    actions_map = {}
    cursors = {}
    actor_id_map = {}
    actor_lookup = {}

    for k in track_keys:
        t = tracks[k]
        p_id = str(get_val(t, "player_id", k))
        role = str(get_val(t, "role", k)).lower()
        spawn = resolve_pos_to_screen(get_val(t, "spawn_pos"), pitch, (1200.0, 950.0))
        cur_pos[k] = spawn
        actions = list(get_val(t, "actions", []))
        actions_map[k] = actions
        cursors[k] = 0
        actor_id_map[k] = p_id

        # Lookup mapping (nach Key, Player-ID und Rolle)
        actor_lookup[k] = k
        actor_lookup[k.lower()] = k
        actor_lookup[p_id] = k
        actor_lookup[p_id.lower()] = k
        # Rollen-Hygiene: nur der echte Abschlussspieler (finish/lob_finish) behält role == 'striker'.
        has_finish_act = any(
            str(get_val(a, "action_type", "")).lower() in ("finish", "lob_finish")
            for a in actions_map[k]
        )
        has_pass_act = any(
            str(get_val(a, "action_type", "")).lower() in ("pass", "flank", "aerial_duel")
            for a in actions_map[k]
        )
        if role and str(role).lower() == "striker" and has_pass_act and not has_finish_act:
            role = "passer"
            if isinstance(tracks[k], dict):
                tracks[k]["role"] = "passer"
            elif hasattr(tracks[k], "role"):
                try:
                    setattr(tracks[k], "role", "passer")
                except Exception:
                    pass
        if role:
            actor_lookup[role] = k
            actor_lookup[role.lower()] = k

    # 1. Vorangehende Aktionen passiver/defensiver Akteure (z.B. Tackle vor Spielzugbeginn)
    for k in track_keys:
        t_acts = actions_map[k]
        while cursors[k] < len(t_acts):
            act = t_acts[cursors[k]]
            a_type = get_val(act, "action_type", "run")
            if a_type == "tackle":
                t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[k])
                raw_sec = get_val(act, "secondary_actor")
                sec_k = actor_lookup.get(str(raw_sec).lower(), raw_sec) if raw_sec else None
                sec_actor = actor_id_map.get(sec_k, raw_sec)
                steps.append(PlayStep(
                    step_type="tackle",
                    **camera_fields(act),
                    actor=actor_id_map[k],
                    secondary_actor=sec_actor,
                    action_override=get_val(act, "action_override", None),
                    tackle_style=get_val(act, "tackle_style", "stand") or "stand",
                    victim_behavior=get_val(act, "victim_behavior", "ground_freeze"),
                    start_pos=cur_pos[k],
                    target_pos=t_pos
                ))
                cur_pos[k] = t_pos
                cursors[k] += 1
            else:
                break

    # 2. Ermittle den initialen Ballbesitzer (Paket J2.6: Echte Graph-Wurzel über ALLE ball-übergebenden Aktionen!)
    BALL_TRANSFER_TYPES = ("pass", "flank", "corner_kick", "free_kick", "clearance", "clearance_fail", "aerial_duel", "gk_parry", "gk_parry_step")
    in_degree = {k: 0 for k in track_keys}
    out_degree = {k: 0 for k in track_keys}
    for k in track_keys:
        for act in actions_map[k][cursors[k]:]:
            a_t = get_val(act, "action_type")
            if a_t in BALL_TRANSFER_TYPES:
                if a_t == "aerial_duel" and bool(get_val(act, "self_follow", False)) and not get_val(act, "target_actor"):
                    continue
                raw_t = get_val(act, "target_actor")
                rk = (actor_lookup.get(str(raw_t).lower()) or actor_lookup.get(raw_t)) if raw_t else None
                if not rk and a_t in ("pass", "flank", "corner_kick", "free_kick", "clearance"):
                    rk = next((cand for cand in track_keys if cand != k), None)
                if rk and rk != k and rk in in_degree:
                    in_degree[rk] += 1
                    out_degree[k] += 1

    initial_carrier = None
    # Priorität 0: Expliziter Dead-Ball-Starter (corner_kick / free_kick) gewinnt immer — auch bei 2nd-Ball-Zyklen!
    for k in track_keys:
        t_acts = actions_map[k]
        idx = cursors[k]
        if idx < len(t_acts) and get_val(t_acts[idx], "action_type") in ("corner_kick", "free_kick"):
            initial_carrier = k
            break

    # Priorität A: Echte Graph-Wurzel (in_degree == 0 und ausgehende Ball-Übergabe, z. B. p2 -> p3 -> p1!)
    if not initial_carrier:
        for k in track_keys:
            if in_degree[k] == 0 and out_degree[k] > 0:
                initial_carrier = k
                break

    # Priorität B: Kein Transfer-Ziel (in_degree == 0) und startet mit Ball-Aktion (Solo-Angriff)
    if not initial_carrier:
        for k in track_keys:
            t_acts = actions_map[k]
            idx = cursors[k]
            if in_degree[k] == 0 and idx < len(t_acts) and get_val(t_acts[idx], "action_type") in WITH_BALL_TYPES:
                initial_carrier = k
                break

    # Priorität C: Klassischer Fallback (erster Track mit Ball-Action, dann Rolle, dann Tab 1)
    if not initial_carrier:
        for k in track_keys:
            t_acts = actions_map[k]
            idx = cursors[k]
            if idx < len(t_acts) and get_val(t_acts[idx], "action_type") in WITH_BALL_TYPES:
                initial_carrier = k
                break

    if not initial_carrier:
        for k in track_keys:
            role = str(get_val(tracks[k], "role", k)).lower()
            if role in ("passer", "winger", "carrier"):
                initial_carrier = k
                break

    if not initial_carrier:
        initial_carrier = track_keys[0]

    current_carrier_key = initial_carrier

    # 3. Ballbesitz-Kette chronologisch abarbeiten
    max_iterations = 100
    iter_count = 0

    while current_carrier_key and iter_count < max_iterations:
        iter_count += 1
        cur_k = current_carrier_key
        t_acts = actions_map[cur_k]
        idx = cursors[cur_k]

        if idx >= len(t_acts):
            # Aktueller Akteur hat keine Aktionen mehr -> prüfe restliche Tracks
            remaining_keys = [k for k in track_keys if cursors[k] < len(actions_map[k])]
            if not remaining_keys:
                break
            current_carrier_key = remaining_keys[0]
            continue

        act = t_acts[idx]
        a_type = get_val(act, "action_type", "run")
        p_actor = actor_id_map[cur_k]
        _step_len_before = len(steps)

        if a_type == "carry":
            t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[cur_k])
            steps.append(PlayStep(
                step_type="carry",
                **camera_fields(act),
                actor=p_actor,
                speed=get_val(act, "speed", 6.5),
                action_override=get_val(act, "action_override"),
                turn_transition=get_val(act, "turn_transition", "none"),
                view_override=get_val(act, "view_override", "auto"),
                start_pos=cur_pos[cur_k],
                target_pos=t_pos
            ))
            cur_pos[cur_k] = t_pos
            cursors[cur_k] += 1

        elif a_type == "run":
            # Paket J2.6: `run` ist IMMER ein ballfreier Lauf — niemals stillschweigend in `carry` umschreiben!
            t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[cur_k])
            steps.append(PlayStep(
                step_type="run",
                **camera_fields(act),
                actor=p_actor,
                speed=get_val(act, "speed", 6.5),
                action_override=get_val(act, "action_override") or "fast_run",
                turn_transition=get_val(act, "turn_transition", "none"),
                view_override=get_val(act, "view_override", "auto"),
                start_pos=cur_pos[cur_k],
                target_pos=t_pos
            ))
            cur_pos[cur_k] = t_pos
            cursors[cur_k] += 1

        elif a_type == "free_kick" and str(get_val(act, "delivery_type", "") or "").strip().lower() == "direct_shot":
            pass_camera = camera_fields(act)
            track_team_role = get_val(tracks.get(cur_k), "team_role", None)
            fk_foot = get_val(act, "foot", None) or get_val(act, "pass_foot", "auto")
            raw_wc = get_val(act, "wall_count", None)
            fk_target_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, (1280.0, 710.0)) if get_val(act, "target_pos") else None
            steps.append(PlayStep(
                step_type="free_kick",
                **pass_camera,
                actor=p_actor,
                team_role=track_team_role,
                secondary_actor=get_val(act, "secondary_actor", "gk"),
                action_override=get_val(act, "action_override", None),
                set_piece_type=get_val(act, "set_piece_type", "free_kick"),
                delivery_type="direct_shot",
                wall_count=int(raw_wc) if raw_wc is not None else None,
                wall_jump=bool(get_val(act, "wall_jump", True)),
                curve_px=float(get_val(act, "curve_px")) if get_val(act, "curve_px") is not None else None,
                foot=fk_foot if fk_foot in ("auto", "right", "left") else "auto",
                pass_foot=fk_foot if fk_foot in ("auto", "right", "left") else "auto",
                finish_target=get_val(act, "finish_target", "goal_left_corner"),
                outcome=get_val(act, "outcome", "goal"),
                gk_behavior=get_val(act, "gk_behavior", "stay_on_line"),
                block_direction=get_val(act, "block_direction", "ins_feld"),
                rebound_pos=get_val(act, "rebound_pos", None),
                rebound_target_pos=get_val(act, "rebound_target_pos", None),
                rebound_target_actor=get_val(act, "rebound_target_actor", None),
                rebound_apex_px=float(get_val(act, "rebound_apex_px")) if get_val(act, "rebound_apex_px") is not None else None,
                flight_dur=float(get_val(act, "flight_dur")) if get_val(act, "flight_dur") is not None else None,
                apex_height=float(get_val(act, "apex_height")) if get_val(act, "apex_height") is not None else None,
                view_override=get_val(act, "view_override", "auto"),
                start_pos=cur_pos[cur_k],
                target_pos=fk_target_pos,
                source_track_id=cur_k,
                source_action_index=idx,
            ))
            cursors[cur_k] += 1
            fk_out = str(get_val(act, "outcome", "goal") or "goal").strip().lower()
            fk_reb_raw = get_val(act, "rebound_target_actor", None) if fk_out == "rebound" else None
            fk_reb_k = (actor_lookup.get(str(fk_reb_raw).lower()) or actor_lookup.get(fk_reb_raw)) if fk_reb_raw else None
            if fk_out == "rebound" and fk_reb_k and fk_reb_k != cur_k and cursors[fk_reb_k] < len(actions_map[fk_reb_k]):
                current_carrier_key = fk_reb_k
                continue
            remaining_keys = [k for k in track_keys if cursors[k] < len(actions_map[k])]
            if remaining_keys:
                current_carrier_key = remaining_keys[0]
                continue
            break

        elif a_type in ("pass", "flank", "corner_kick", "free_kick", "clearance"):
            pass_camera = camera_fields(act)
            raw_target = get_val(act, "target_actor")
            rec_k = None
            if raw_target:
                rec_k = actor_lookup.get(str(raw_target).lower()) or actor_lookup.get(raw_target)
            if not rec_k:
                rec_k = next((k for k in track_keys if k != cur_k), cur_k)

            rec_track = tracks.get(rec_k)
            rec_actor = actor_id_map.get(rec_k, raw_target or "striker")

            target_sync = get_val(act, "target_sync", "receiver_run")
            explicit_idx = get_val(act, "target_action_index", None)
            pass_target = None

            if target_sync in ("receiver_run", "auto") and rec_track:
                pass_target = calculate_receiver_reception_point(rec_track, pitch, explicit_idx)
            elif target_sync == "receiver_stand" and rec_track:
                pass_target = resolve_pos_to_screen(get_val(rec_track, "spawn_pos"), pitch, (1200.0, 900.0))
            elif target_sync == "explicit_action" and rec_track and explicit_idx is not None:
                pass_target = calculate_receiver_reception_point(rec_track, pitch, explicit_idx)

            if pass_target is None:
                pass_target = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, (1250.0, 800.0))

            # Prüfe, ob der Empfänger vor Ballannahme Vorbereitungs- (turn, idle) und Anlauf-Aktionen (run) ausführen soll
            rec_acts = actions_map.get(rec_k, [])
            rec_idx = cursors.get(rec_k, 0)
            rec_action = get_val(act, "receiver_action", "fast_run")
            rec_view = get_val(act, "receiver_view", "auto")
            last_turn_view = None

            # 1. In-place Vorbereitungsaktionen des Empfängers abarbeiten (z.B. Körperdrehung / Warte-Idle vor dem Freilauf)
            while rec_idx < len(rec_acts):
                next_rec_act = rec_acts[rec_idx]
                n_type = get_val(next_rec_act, "action_type")
                if n_type == "turn":
                    t_view = get_val(next_rec_act, "view_override", "auto")
                    if t_view and t_view != "auto":
                        last_turn_view = t_view
                    steps.append(PlayStep(
                        step_type="turn",
                        **camera_fields(next_rec_act),
                        actor=rec_actor,
                        action_override=get_val(next_rec_act, "action_override", "turn_to_run_r"),
                        view_override=t_view,
                        duration=get_val(next_rec_act, "duration", 0.7),
                        start_pos=cur_pos[rec_k],
                        source_track_id=rec_k,
                        source_action_index=rec_idx,
                    ))
                    cursors[rec_k] += 1
                    rec_idx += 1
                elif n_type == "idle":
                    steps.append(PlayStep(
                        step_type="idle",
                        **camera_fields(next_rec_act),
                        actor=rec_actor,
                        duration=get_val(next_rec_act, "duration", 1.0),
                        start_pos=cur_pos[rec_k],
                        source_track_id=rec_k,
                        source_action_index=rec_idx,
                    ))
                    cursors[rec_k] += 1
                    rec_idx += 1
                else:
                    break

            rec_start_pos = cur_pos.get(rec_k, pass_target)
            _folded_rec_idx: Optional[int] = None

            # 2. Anlauf-Aktion (run/carry) des Empfängers zum Passempfangspunkt
            if rec_idx < len(rec_acts):
                next_rec_act = rec_acts[rec_idx]
                if get_val(next_rec_act, "action_type") in ("run", "carry"):
                    _folded_rec_idx = rec_idx
                    receiver_camera = camera_fields(next_rec_act)
                    if pass_camera["camera_focus"] == "auto" and receiver_camera["camera_focus"] != "auto":
                        pass_camera["camera_focus"] = receiver_camera["camera_focus"]
                    if pass_camera["camera_zoom"] is None:
                        pass_camera["camera_zoom"] = receiver_camera["camera_zoom"]
                    rec_action = get_val(next_rec_act, "action_override", "fast_run")
                    rv = get_val(next_rec_act, "view_override", "auto")
                    if rv and rv != "auto":
                        rec_view = rv
                    elif last_turn_view:
                        rec_view = last_turn_view
                    t_target = get_val(next_rec_act, "target_pos")
                    if t_target:
                        pass_target = resolve_pos_to_screen(t_target, pitch, pass_target)
                    cursors[rec_k] += 1
                    rec_idx += 1
            elif last_turn_view and rec_view in ("auto", None, ""):
                rec_view = last_turn_view

            track_team_role = get_val(tracks.get(cur_k), "team_role", None)
            if a_type in ("flank", "corner_kick", "free_kick"):
                fk_foot = get_val(act, "foot", None) or get_val(act, "pass_foot", "auto")
                raw_wc = get_val(act, "wall_count", None)
                steps.append(PlayStep(
                    step_type=a_type,
                    **pass_camera,
                    actor=p_actor,
                    team_role=track_team_role,
                    secondary_actor=rec_actor,
                    action_override=get_val(act, "action_override", None),
                    set_piece_type=get_val(act, "set_piece_type", "corner" if a_type == "corner_kick" else ("free_kick" if a_type == "free_kick" else None)),
                    corner_side=get_val(act, "corner_side", None),
                    delivery_type=get_val(act, "delivery_type", "cross" if a_type == "free_kick" else None),
                    wall_count=int(raw_wc) if raw_wc is not None else None,
                    wall_jump=bool(get_val(act, "wall_jump", True)),
                    curve_px=float(get_val(act, "curve_px")) if get_val(act, "curve_px") is not None else None,
                    foot=fk_foot if fk_foot in ("auto", "right", "left") else "auto",
                    pass_style="cross",
                    pass_foot=fk_foot if fk_foot in ("auto", "right", "left") else "auto",
                    flight_dur=float(get_val(act, "flight_dur", 1.05 if a_type in ("corner_kick", "free_kick") else 1.20)),
                    apex_height=float(get_val(act, "apex_height", 190.0 if a_type == "corner_kick" else (175.0 if a_type == "free_kick" else 200.0))),
                    flank_type=get_val(act, "flank_type", "high_cross"),
                    view_override=get_val(act, "view_override", "auto"),
                    receiver_view=rec_view,
                    receiver_action=rec_action,
                    receiver_start_pos=rec_start_pos,
                    start_pos=cur_pos[cur_k],
                    target_pos=pass_target,
                    source_track_id=cur_k,
                    source_action_index=idx,
                    receiver_source_track_id=rec_k if _folded_rec_idx is not None else None,
                    receiver_source_action_index=_folded_rec_idx,
                ))
            else:
                steps.append(PlayStep(
                    step_type=a_type,
                    **pass_camera,
                    actor=p_actor,
                    team_role=track_team_role,
                    secondary_actor=rec_actor,
                    action_override=get_val(act, "action_override", None),
                    clearance_style=get_val(act, "clearance_style", "header") if a_type == "clearance" else None,
                    pass_style=get_val(act, "pass_style", "cross" if a_type == "clearance" else "through_ball"),
                    pass_foot=get_val(act, "pass_foot", "auto"),
                    flight_dur=float(get_val(act, "flight_dur", 0.85 if a_type == "clearance" else 0.65)) if (get_val(act, "flight_dur") is not None or a_type == "clearance") else None,
                    apex_height=float(get_val(act, "apex_height", 130.0 if a_type == "clearance" else 0.0)) if (get_val(act, "apex_height") is not None or a_type == "clearance") else None,
                    flank_type=get_val(act, "flank_type"),
                    view_override=get_val(act, "view_override", "auto"),
                    receiver_view=rec_view,
                    receiver_action=rec_action,
                    receiver_start_pos=rec_start_pos,
                    start_pos=cur_pos[cur_k],
                    target_pos=pass_target,
                    source_track_id=cur_k,
                    source_action_index=idx,
                    receiver_source_track_id=rec_k if _folded_rec_idx is not None else None,
                    receiver_source_action_index=_folded_rec_idx,
                ))

            cursors[cur_k] += 1
            cur_pos[rec_k] = pass_target
            current_carrier_key = rec_k

        elif a_type == "finish":
            f_outcome = str(get_val(act, "outcome", "goal") or "goal").strip().lower()
            is_rebound_out = f_outcome in ("gk_block", "defender_block", "miss_post", "rebound")
            f_reb_pos = get_val(act, "rebound_pos", None) or (get_val(act, "target_pos", None) if is_rebound_out else None)
            steps.append(PlayStep(
                step_type="finish",
                **camera_fields(act),
                actor=p_actor,
                secondary_actor=get_val(act, "secondary_actor", "gk"),
                finish_type=get_val(act, "finish_type", "finesse"),
                finish_foot=get_val(act, "finish_foot", "auto"),
                action_override=get_val(act, "action_override", None),
                finish_target=get_val(act, "finish_target", "goal_left_corner"),
                outcome=f_outcome,
                block_direction=get_val(act, "block_direction", "ins_feld"),
                gk_behavior=get_val(act, "gk_behavior", "stay_on_line"),
                shot_modifier=get_val(act, "shot_modifier", None),
                rebound_pos=f_reb_pos,
                target_pos=f_reb_pos,
                start_pos=cur_pos[cur_k],
                source_track_id=cur_k,
                source_action_index=idx,
            ))
            cursors[cur_k] += 1
            next_act_same_track = actions_map[cur_k][cursors[cur_k]] if cursors[cur_k] < len(actions_map[cur_k]) else None
            next_is_parry = (
                next_act_same_track is not None
                and str(get_val(next_act_same_track, "action_type", "")).lower() in ("gk_parry", "gk_parry_step")
            )
            any_other_parry = any(
                cursors[ok] < len(actions_map[ok])
                and str(get_val(actions_map[ok][cursors[ok]], "action_type", "")).lower() in ("gk_parry", "gk_parry_step")
                for ok in track_keys
                if ok != cur_k
            )
            if next_is_parry:
                # Bleibe auf demselben Track, damit der direkt folgende `gk_parry` sofort verarbeitet wird
                pass
            elif any_other_parry:
                parry_k = next(
                    ok for ok in track_keys
                    if ok != cur_k and cursors[ok] < len(actions_map[ok])
                    and str(get_val(actions_map[ok][cursors[ok]], "action_type", "")).lower() in ("gk_parry", "gk_parry_step")
                )
                current_carrier_key = parry_k
            elif is_rebound_out or f_reb_pos is not None:
                # Keep player's true cur_pos[cur_k] (do NOT teleport to rebound_pos!) and continue
                # to subsequent run/turn/skill/finish steps on the same or another track.
                reb_screen = (
                    resolve_pos_to_screen(f_reb_pos, pitch, cur_pos[cur_k])
                    if f_reb_pos is not None
                    else None
                )
                d_cur = float("inf")
                if reb_screen is not None and cursors[cur_k] < len(actions_map[cur_k]):
                    cur_next_tp = get_val(actions_map[cur_k][cursors[cur_k]], "target_pos")
                    if cur_next_tp is not None:
                        cur_next_scr = resolve_pos_to_screen(cur_next_tp, pitch, cur_pos[cur_k])
                        d_cur = math.hypot(cur_next_scr[0] - reb_screen[0], cur_next_scr[1] - reb_screen[1])

                handoff_k = None
                handoff_score = (2, float("inf"))
                for ok in track_keys:
                    if ok == cur_k or cursors[ok] >= len(actions_map[ok]):
                        continue
                    ok_idx = cursors[ok]
                    ok_acts = actions_map[ok]
                    ok_next = ok_acts[ok_idx]

                    # 1. Check whether `ok` explicitly passes back to `cur_k` (either now or after one run/carry)
                    passes_back = False
                    for look_off in (0, 1):
                        li = ok_idx + look_off
                        if li >= len(ok_acts):
                            break
                        la = ok_acts[li]
                        la_type = str(get_val(la, "action_type", "") or "").lower()
                        if look_off == 1 and str(get_val(ok_next, "action_type", "") or "").lower() not in ("run", "carry", "turn", "idle"):
                            break
                        if la_type in ("pass", "flank", "aerial_duel"):
                            raw_ta = get_val(la, "target_actor")
                            ta_k = (actor_lookup.get(str(raw_ta).lower()) or actor_lookup.get(raw_ta)) if raw_ta else None
                            ta_idx = get_val(la, "target_action_index", None)
                            if ta_k == cur_k or (ta_idx is not None and int(ta_idx) == cursors[cur_k]):
                                passes_back = True
                                break

                    # 2. Check proximity of `ok`'s next action target_pos to `f_reb_pos`
                    d_ok = float("inf")
                    if reb_screen is not None:
                        ok_tp = get_val(ok_next, "target_pos")
                        if ok_tp is not None:
                            ok_scr = resolve_pos_to_screen(ok_tp, pitch, cur_pos[ok])
                            d_ok = math.hypot(ok_scr[0] - reb_screen[0], ok_scr[1] - reb_screen[1])

                    closer_to_rebound = (d_ok < 80.0 and (d_ok + 1.0) < d_cur)
                    if passes_back or closer_to_rebound:
                        cand_score = (0 if passes_back else 1, d_ok)
                        if cand_score < handoff_score:
                            handoff_score = cand_score
                            handoff_k = ok

                if handoff_k is not None:
                    current_carrier_key = handoff_k
                elif cursors[cur_k] < len(actions_map[cur_k]):
                    pass
                else:
                    rem_reb = [ok for ok in track_keys if cursors[ok] < len(actions_map[ok])]
                    if rem_reb:
                        current_carrier_key = rem_reb[0]
                    else:
                        break
            else:
                break

        elif a_type == "turn":
            steps.append(PlayStep(
                step_type="turn",
                **camera_fields(act),
                actor=p_actor,
                action_override=get_val(act, "action_override", "turn_to_run_r"),
                view_override=get_val(act, "view_override", "auto"),
                duration=get_val(act, "duration", 0.7),
                start_pos=cur_pos[cur_k]
            ))
            cursors[cur_k] += 1

        elif a_type == "tackle":
            t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[cur_k])
            raw_sec = get_val(act, "secondary_actor")
            sec_k = actor_lookup.get(str(raw_sec).lower(), raw_sec) if raw_sec else None
            sec_actor = actor_id_map.get(sec_k, raw_sec)
            steps.append(PlayStep(
                step_type="tackle",
                **camera_fields(act),
                actor=p_actor,
                secondary_actor=sec_actor,
                action_override=get_val(act, "action_override", None),
                tackle_style=get_val(act, "tackle_style", "stand") or "stand",
                victim_behavior=get_val(act, "victim_behavior", "ground_freeze"),
                start_pos=cur_pos[cur_k],
                target_pos=t_pos
            ))
            cur_pos[cur_k] = t_pos
            cursors[cur_k] += 1

        elif a_type == "skill":
            t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[cur_k])
            steps.append(PlayStep(
                step_type="skill",
                **camera_fields(act),
                actor=p_actor,
                skill_type=get_val(act, "skill_type", "turn_to_run_r"),
                view_override=get_val(act, "view_override", "auto"),
                start_pos=cur_pos[cur_k],
                target_pos=t_pos
            ))
            cur_pos[cur_k] = t_pos
            cursors[cur_k] += 1

        elif a_type in ("clearance_fail", "aerial_duel", "self_layoff", "lob_finish", "gk_parry", "gk_parry_step"):
            prep_steps: List[PlayStep] = []
            previous_cursors = dict(cursors)
            p_step, next_k, new_bpos = convert_primitive_track_action(
                a_type=a_type,
                act=act,
                cur_k=cur_k,
                p_actor=p_actor,
                cur_pos=cur_pos,
                tracks=tracks,
                track_keys=track_keys,
                actor_id_map=actor_id_map,
                actor_lookup=actor_lookup,
                pitch=pitch,
                actions_map=actions_map,
                cursors=cursors,
                prep_steps_out=prep_steps,
            )
            if prep_steps:
                steps.extend(prep_steps)
            primitive_camera = camera_fields(act)
            for key, old_cursor in previous_cursors.items():
                if key == cur_k:
                    continue
                for consumed in actions_map[key][old_cursor:cursors[key]]:
                    if get_val(consumed, "action_type") != "run":
                        continue
                    receiver_camera = camera_fields(consumed)
                    if primitive_camera["camera_focus"] == "auto" and receiver_camera["camera_focus"] != "auto":
                        primitive_camera["camera_focus"] = receiver_camera["camera_focus"]
                    if primitive_camera["camera_zoom"] is None:
                        primitive_camera["camera_zoom"] = receiver_camera["camera_zoom"]
            primitive_camera["source_track_id"] = cur_k
            primitive_camera["source_action_index"] = idx
            steps.append(p_step.model_copy(update=primitive_camera))
            cursors[cur_k] += 1
            if a_type == "lob_finish":
                break
            if next_k and next_k in cur_pos:
                if next_k != cur_k:
                    cur_pos[next_k] = new_bpos
                current_carrier_key = next_k
            else:
                remaining_keys = [k for k in track_keys if k != cur_k and cursors[k] < len(actions_map[k])]
                if remaining_keys:
                    nxt = remaining_keys[0]
                    cur_pos[nxt] = new_bpos
                    current_carrier_key = nxt

        elif a_type == "idle":
            steps.append(PlayStep(
                step_type="idle",
                **camera_fields(act),
                actor=p_actor,
                duration=get_val(act, "duration", 1.0),
                start_pos=cur_pos[cur_k]
            ))
            cursors[cur_k] += 1

        else:
            cursors[cur_k] += 1

        for _st_new in steps[_step_len_before:]:
            if _st_new.source_track_id is None:
                _st_new.source_track_id = cur_k
                _st_new.source_action_index = idx

    return steps

