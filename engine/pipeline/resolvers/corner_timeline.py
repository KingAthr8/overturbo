"""
Corner Kick Playbook Resolver for OverTurbo Engine.
Handles corner kicks from left/right flags, curved cross flight, striker finish (header/volley), and GK response.
Fully SSOT compliant with pitch.logical_to_screen meter placement and single unified ball physics.
"""
import json
import math
from pathlib import Path
from typing import Any, Dict

from pipeline.core.common import require, Z_SHOOTER, Z_GK, Z_BALL
from pipeline.core.pitch import Pitch, transform_cam_between_views
from pipeline.core.vector_math import resolve_actor_view_from_vectors, compute_lead_pass_target
from pipeline.playbook_models import CornerPlaybook
from pipeline.playbook_helpers import (
    init_base_timeline,
    get_action_timing,
    get_action_duration,
    get_shooter_placement,
    calculate_smart_camera_framing,
    get_celebration_camera_offset_y,
    get_action_contact_screen_offset,
    rotate_cam_view,
)
from pipeline.physics.player_physics import get_player_scale, load_player_config, get_player_speed
from pipeline.resolvers.referee_resolver import resolve_referees
from pipeline.resolvers.gk_resolver import resolve_goalkeeper
from pipeline.resolvers.shot_resolver import resolve_shot_physics
from pipeline.resolvers.shot_helpers import resolve_ball_target
from typing import Optional


def _resolve_turn_between_views(from_view: str, to_view: str) -> Optional[str]:
    from pipeline.resolvers.open_play_steps import compute_relative_turn_view
    from_v = str(from_view).strip()
    to_v = str(to_view).strip()
    if not from_v or not to_v or from_v == to_v:
        return None
    if compute_relative_turn_view(from_v, "fast_turn_180") == to_v:
        return "fast_turn_180"
    if compute_relative_turn_view(from_v, "turn_to_run_r") == to_v:
        return "turn_to_run_r"
    if compute_relative_turn_view(from_v, "turn_to_run_l") == to_v:
        return "turn_to_run_l"
    return "fast_turn_180"


def build_corner_timeline(playbook: CornerPlaybook, pitch: Pitch, view_id: str, bg_ctx: Dict = None) -> Dict:
    """
    Erstellt die Timeline für einen Eckball (Corner Kick).
    """
    fps = 30.0
    bg_ctx = bg_ctx or {}
    
    is_away_goal = bool(
        "away_goal" in str(playbook.view)
        or getattr(playbook, "is_away", False)
        or getattr(playbook, "is_away_goal", False)
        or getattr(playbook, "goal_side", "") == "away"
        or getattr(pitch, "is_away", False)
        or getattr(pitch, "goal_side", "") == "away"
        or (bg_ctx and bg_ctx.get("goal_side") == "away")
    )
    is_front = ("front" in view_id or "goal_view" in view_id or "goal_review" in view_id)
    is_side_view = "side" in str(bg_ctx.get("view_id", view_id)).lower()
    
    # ── Path & Configs ────────────────────────────────────────────────────────
    actions_dir = bg_ctx.get("paths_cfg", {}).get("project_root", Path(__file__).resolve().parent.parent.parent.parent)
    if isinstance(actions_dir, str):
        actions_dir = Path(actions_dir)
    actions_dir = actions_dir / "config" / "actions"

    _cfg_root = Path(__file__).parents[3] / "config"
    _corner_cfg_path = _cfg_root / "playbooks" / "corner_timing.json"
    try:
        _corner_cfg = json.loads(_corner_cfg_path.read_text(encoding="utf-8-sig"))
    except Exception:
        _corner_cfg = {}
    _corner_timing = _corner_cfg.get("timing", {})
    _corner_cam = _corner_cfg.get("camera", {})
    _corner_rebound = _corner_cfg.get("rebound", {})
    _short_cfg = _corner_cfg.get("short_corner", {})
    _ball_and_shots = json.loads((_cfg_root / "engine" / "ball_and_shots.json").read_text(encoding="utf-8-sig"))

    # ── Corner Flag & Kicker Position ─────────────────────────────────────────
    corner_side = getattr(playbook, "corner_side", "left").lower()
    kicker_foot = getattr(playbook, "kicker_foot", "r").lower()
    
    if is_front:
        corner_lx = -52.5
        corner_ly = 34.0 if corner_side == "left" else -34.0
    else:
        if is_away_goal:
            corner_lx = 52.5
            corner_ly = -34.0 if corner_side == "left" else 34.0
        else:
            corner_lx = -52.5
            corner_ly = 34.0 if corner_side == "left" else -34.0
    
    kicker_x, kicker_y = pitch.logical_to_screen(corner_lx, corner_ly)
    kicker_view = transform_cam_between_views(
        "CAM_side_right" if corner_side == "left" else "CAM_side_left",
        "front_view", "home", view_id, "away" if is_away_goal else "home"
    )
    striker_view = transform_cam_between_views(
        "CAM_back",
        "front_view", "home", view_id, "away" if is_away_goal else "home"
    )
    gk_view = transform_cam_between_views(
        "CAM_front",
        "front_view", "home", view_id, "away" if is_away_goal else "home"
    )

    # ── Corner Delivery Target in Box via 3D Homography (SSOT) ──────────────────
    front_view_name = "away_goal_view" if is_away_goal else "home_goal_view"
    pitch_front = pitch if is_front else Pitch({"view_id": "front_view", "original_view_id": front_view_name, "anchors": bg_ctx.get("anchors", {}), "canvas": bg_ctx.get("canvas", {"w": 2560, "h": 1440})})
    
    raw_target = getattr(playbook, "corner_anchor_target", None)
    if not raw_target and getattr(playbook, "click_x", None) is not None and getattr(playbook, "click_y", None) is not None:
        raw_target = {"x": playbook.click_x, "y": playbook.click_y}

    if raw_target and isinstance(raw_target, dict) and "x" in raw_target and "y" in raw_target:
        tx = float(raw_target["x"])
        ty = float(raw_target["y"])
        if abs(tx) <= 60.0 and abs(ty) <= 40.0:
            if is_front and is_away_goal and tx > 0.0:
                header_lx = -tx
                header_ly = -ty
            else:
                header_lx = tx
                header_ly = ty
        elif is_front:
            header_lx, header_ly = pitch.screen_to_logical(tx, ty)
        else:
            pb_view = str(getattr(playbook, "view_id", getattr(playbook, "view", ""))).lower()
            is_direct_side = (
                "side" in pb_view
                or (is_away_goal and tx >= 1450.0)
                or (not is_away_goal and tx <= 1050.0)
            )
            if is_direct_side:
                header_lx, header_ly = pitch.screen_to_logical(tx, ty)
            else:
                header_lx, header_ly = pitch_front.screen_to_logical(tx, ty)
                if is_away_goal:
                    header_lx = -header_lx
                    header_ly = -header_ly
    else:
        # Default target: 11m Penalty Spot (-41.5m for home, +41.5m for away)
        header_lx = (41.5 if is_away_goal else -41.5) if not is_front else -41.5
        header_ly = 0.0

    # Project 3D logical header spot to the ACTIVE view screen coordinates
    px_target_x, px_target_y = pitch.logical_to_screen(header_lx, header_ly)
    combined_anchors = {"corner_target": {"x": px_target_x, "y": px_target_y}}

    # ── Timings & Actions ──────────────────────────────────────────────────────
    delivery_type = getattr(playbook, "delivery_type", "cross")
    is_short_corner = (delivery_type == "short")
    is_pos_x_goal = (is_side_view and is_away_goal)
    goal_lx = 52.5 if is_pos_x_goal else -52.5
    goal_ly = 0.0

    raw_variant = getattr(playbook, "short_variant", None) or getattr(playbook, "short_action", "short_cross")
    short_variant = str(raw_variant).lower()
    if "cut_inside" in short_variant:
        short_variant = "short_cut_inside"
    elif "edge" in short_variant or "layoff" in short_variant:
        short_variant = "short_edge_layoff"
    else:
        short_variant = "short_cross"

    is_short_cross = is_short_corner and (short_variant == "short_cross")
    is_cut_inside = is_short_corner and (short_variant == "short_cut_inside")
    is_edge_layoff = is_short_corner and (short_variant == "short_edge_layoff")

    if is_short_corner:
        if is_cut_inside:
            if is_side_view:
                kicker_view = "CAM_side_right" if not is_away_goal else "CAM_side_left"
            else:
                kicker_view = "CAM_front"
        elif is_side_view:
            kicker_view = "CAM_side_right" if not is_away_goal else "CAM_side_left"
        else:
            kicker_view = "CAM_side_right" if corner_side == "left" else "CAM_side_left"

    raw_kicker_foot = str(getattr(playbook, "kicker_foot", getattr(playbook, "shooting_foot", "auto"))).lower()
    if is_short_corner:
        from pipeline.resolvers.open_play_steps import compute_relative_turn_view

        kicker_action = "pass_l" if raw_kicker_foot in ["left", "l"] else "pass_r"
        kick_contact_offset, kick_dur = get_action_timing(kicker_action, 0.40, 1.20)
        t_short_pass = kick_contact_offset
        short_pass_flight_dur = float(_short_cfg.get("short_pass_flight_dur_sec", 0.45))
        t_short_receive = round(t_short_pass + short_pass_flight_dur, 3)

        # Logical coordinates for short receiver (stands ready on reception spot!)
        flag_dir_x = -1.0 if is_pos_x_goal else 1.0
        srec_lx = corner_lx + flag_dir_x * 6.5
        srec_ly = corner_ly * 0.86

        srec_x, srec_y = pitch.logical_to_screen(srec_lx, srec_ly)
        srec_start_x, srec_start_y = srec_x, srec_y

        if is_side_view:
            srec_view = "CAM_front"
        else:
            srec_view = transform_cam_between_views(
                "CAM_side_right" if corner_side == "left" else "CAM_side_left",
                "front_view", "home", view_id, "away" if is_away_goal else "home"
            )

        # 3D Chiral Isomorphism: Base views defined in side_view:home, then transformed to view_id
        base_srec_receive_view = "CAM_side_left"
        srec_receive_view = transform_cam_between_views(
            base_srec_receive_view, "side_view", "home", view_id, "away" if is_away_goal else "home"
        )
        short_rec_id = getattr(playbook, "short_receiver", None) or getattr(playbook.cast, "short_receiver", None) or getattr(playbook.cast, "attacker", None) or "kimmich"
        kicker_id_cast = getattr(playbook.cast, "kicker", None) if hasattr(playbook, "cast") and playbook.cast else None
        striker_id_cast = getattr(playbook.cast, "striker", None) if hasattr(playbook, "cast") and playbook.cast else None
        gk_id_cast = getattr(playbook.cast, "gk", None) if hasattr(playbook, "cast") and playbook.cast else None

        # Kicker != Short Receiver Guard: Short receiver must never be the same player as the kicker
        if kicker_id_cast and short_rec_id == kicker_id_cast:
            club_id = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "werder_bremen")
            club_file = _cfg_root / "clubs" / f"{club_id}.json"
            chosen_rec = None
            if club_file.exists():
                try:
                    with open(club_file, "r", encoding="utf-8") as f:
                        club_data = json.load(f)
                    roster = club_data.get("roster", {})
                    candidates = roster.get("field_players", [])
                    for cand in candidates:
                        if cand not in (kicker_id_cast, striker_id_cast, gk_id_cast):
                            chosen_rec = cand
                            break
                except Exception:
                    pass
            if not chosen_rec:
                for fallback_cand in ["deman", "weiser", "stage", "agu", "alvero", "kimmich", "musiala", "muller"]:
                    if fallback_cand not in (kicker_id_cast, striker_id_cast, gk_id_cast):
                        chosen_rec = fallback_cand
                        break
            short_rec_id = chosen_rec or "deman"
            if hasattr(playbook, "cast") and playbook.cast:
                playbook.cast.short_receiver = short_rec_id
            if hasattr(playbook, "short_receiver"):
                playbook.short_receiver = short_rec_id

        receive_dur = float(_short_cfg.get("receive_dur_sec", 0.35))
        t_receive_end = round(t_short_receive + receive_dur, 3)

        # SSOT Goal Center for relative cut-inside turn alignment
        _gt_map = getattr(pitch, "goal_targets", {}) or {}
        _lp = _gt_map.get("left_post_goalline") or _gt_map.get("left_down") or _gt_map.get("left_low", {})
        _rp = _gt_map.get("right_post_goalline") or _gt_map.get("right_down") or _gt_map.get("right_low", {})
        if "x" in _lp and "x" in _rp:
            _goal_cx = (float(_lp["x"]) + float(_rp["x"])) / 2.0
            _goal_cy = (float(_lp["y"]) + float(_rp["y"])) / 2.0
        elif is_front:
            _goal_cx, _goal_cy = pitch.logical_to_screen(-52.5, 0.0) if hasattr(pitch, "logical_to_screen") else (1258.4, 765.1)
        else:
            _goal_cx, _goal_cy = pitch.logical_to_screen(52.5 if is_away_goal else -52.5, 0.0)

        if is_cut_inside:
            t_turn_start = t_receive_end
            _cam_fwd = {
                "CAM_back": (0.0, -1.0),
                "CAM_front": (0.0, 1.0),
                "CAM_side_right": (1.0, 0.0),
                "CAM_side_left": (-1.0, 0.0),
            }

            # 2b. Bestehender Anchor: Spot des Abschlusses (Schussposition nach dem Nach-innen-Ziehen)
            if raw_target:
                shot_origin_x = round(px_target_x, 2)
                shot_origin_y = round(px_target_y, 2)
                shot_lx, shot_ly = header_lx, header_ly
            else:
                shot_lx = 36.5 if is_pos_x_goal else -36.5
                shot_ly = math.copysign(6.5, corner_ly)
                _so_x, _so_y = pitch.logical_to_screen(shot_lx, shot_ly)
                shot_origin_x = round(_so_x, 2)
                shot_origin_y = round(_so_y, 2)

            # 2a. Neuer Turn-Anchor: Position, an der der Spieler den turn_to_run nach innen ausführt
            raw_short_ax = getattr(playbook, "short_anchor_x", None)
            raw_short_ay = getattr(playbook, "short_anchor_y", None)
            if raw_short_ax is None or raw_short_ay is None:
                raw_sa = getattr(playbook, "short_anchor", None)
                if isinstance(raw_sa, dict) and "x" in raw_sa and "y" in raw_sa:
                    raw_short_ax = float(raw_sa["x"])
                    raw_short_ay = float(raw_sa["y"])

            if raw_short_ax is not None and raw_short_ay is not None:
                _fx_sa = float(raw_short_ax)
                _fy_sa = float(raw_short_ay)
                if abs(_fx_sa) <= 60.0 and abs(_fy_sa) <= 40.0:
                    if is_front and is_away_goal and _fx_sa > 0.0:
                        ci_turn_lx, ci_turn_ly = -_fx_sa, -_fy_sa
                    else:
                        ci_turn_lx, ci_turn_ly = _fx_sa, _fy_sa
                    _tx, _ty = pitch.logical_to_screen(ci_turn_lx, ci_turn_ly)
                    ci_turn_x = round(_tx, 2)
                    ci_turn_y = round(_ty, 2)
                else:
                    ci_turn_x = round(_fx_sa, 2)
                    ci_turn_y = round(_fy_sa, 2)
                    ci_turn_lx, ci_turn_ly = pitch.screen_to_logical(ci_turn_x, ci_turn_y)
            else:
                if is_front:
                    ci_turn_x = 880.0 if corner_side == "left" else 1680.0
                    ci_turn_y = 800.0
                    ci_turn_lx, ci_turn_ly = pitch.screen_to_logical(ci_turn_x, ci_turn_y)
                else:
                    ci_turn_lx = 36.5 if is_pos_x_goal else -36.5
                    ci_turn_ly = math.copysign(20.0, corner_ly)
                    if (is_pos_x_goal and ci_turn_lx > srec_lx - 1.5) or (not is_pos_x_goal and ci_turn_lx < srec_lx + 1.5):
                        ci_turn_lx = srec_lx + (shot_lx - srec_lx) * 0.55
                    if math.hypot(shot_lx - ci_turn_lx, shot_ly - ci_turn_ly) < 2.5:
                        ci_turn_lx = srec_lx + (shot_lx - srec_lx) * 0.55
                        ci_turn_ly = srec_ly + (shot_ly - srec_ly) * 0.25
                    _tx, _ty = pitch.logical_to_screen(ci_turn_lx, ci_turn_ly)
                    ci_turn_x = round(_tx, 2)
                    ci_turn_y = round(_ty, 2)

            run_speed = get_player_speed("striker", bg_ctx)

            # 3D Vektor-basierte Kamera-Ausrichtung (relativ zur echten Angriffsrichtung & Torposition!)
            target_goal_side = "away" if is_away_goal else "home"
            fallback_srec_recv = transform_cam_between_views(
                "CAM_side_left", "side_view", "home", view_id, target_goal_side
            )
            fallback_drib1 = transform_cam_between_views(
                "CAM_side_right", "side_view", "home", view_id, target_goal_side
            )
            fallback_shot = "CAM_side_right" if (not is_front and is_away_goal) else (
                "CAM_side_left" if (not is_front and not is_away_goal) else "CAM_back"
            )

            srec_receive_view = resolve_actor_view_from_vectors(
                pos_start=(srec_x, srec_y),
                pos_end=(kicker_x, kicker_y),
                camera_view=view_id,
                fallback_view=fallback_srec_recv,
                coord_system="screen",
                use_eight_way=True,
            )
            # In side_view ist Screen-Y perspektivisch ~3x gestaucht: aspektkorrigierter Vektor
            # verhindert, dass echte diagonale 45°-Einläufe auf flaches CAM_side_* zurückfallen.
            _d1_dx = ci_turn_x - srec_x
            _d1_dy = (ci_turn_y - srec_y) * (3.0 if not is_front else 1.0)
            dribble1_view = resolve_actor_view_from_vectors(
                pos_start=(0.0, 0.0),
                pos_end=(_d1_dx, _d1_dy),
                camera_view=view_id,
                fallback_view=fallback_drib1,
                coord_system="screen",
                use_eight_way=True,
            )
            dribble2_view = resolve_actor_view_from_vectors(
                pos_start=(ci_turn_x, ci_turn_y),
                pos_end=(shot_origin_x, shot_origin_y),
                camera_view=view_id,
                fallback_view=fallback_shot,
                coord_system="screen",
                use_eight_way=True,
            )
            shot_view = resolve_actor_view_from_vectors(
                pos_start=(shot_origin_x, shot_origin_y),
                pos_end=(_goal_cx, _goal_cy),
                camera_view=view_id,
                fallback_view=fallback_shot,
                coord_system="screen",
                use_eight_way=True,
            )
            _resolved_turn = _resolve_turn_between_views(dribble1_view, dribble2_view)
            _turn_left_fb = (corner_side == "left") ^ (not is_front and is_away_goal)
            pre_shot_turn_action = _resolved_turn or ("turn_to_run_l" if _turn_left_fb else "turn_to_run_r")

            # 1. 180° Wende nach Annahme
            turn_action = "fast_turn_180"
            turn_dur = get_action_duration(turn_action, 0.70)
            t_leg1_start = round(t_turn_start + turn_dur, 3)

            # Leg 1: Dribbling von der Annahme zum Turn-Anchor (realistisches Tempo ~145-185 px/s, kein Kriechen)
            leg1_dist = math.hypot(ci_turn_x - srec_x, ci_turn_y - srec_y)
            if leg1_dist >= 8.0:
                leg1_speed = max(145.0, min(185.0, run_speed * 2.2))
                leg1_dur = max(0.45, min(1.65, round(leg1_dist / leg1_speed, 2)))
            else:
                leg1_dur = 0.0
                ci_turn_x, ci_turn_y = srec_x, srec_y
            t_leg1_end = round(t_leg1_start + leg1_dur, 3)

            # 2. Dynamischer turn_to_run am Turn-Anchor (Anchor 2a) — kompakt ohne unnötiges Stehenbleiben
            pre_shot_turn_start_frame = 18
            pre_shot_turn_dur = round((30 - pre_shot_turn_start_frame + 1) / fps, 3)  # 0.433s (Frames 18..30)
            t_pre_shot_turn_start = t_leg1_end
            t_cut_turn_end = round(t_pre_shot_turn_start + pre_shot_turn_dur, 3)

            # Leg 2: Nach innen ziehen vom Turn-Anchor bis zum Spot des Abschlusses (Anchor 2b)
            leg2_dist = math.hypot(shot_origin_x - ci_turn_x, shot_origin_y - ci_turn_y)
            if leg2_dist >= 8.0:
                leg2_speed = max(135.0, min(175.0, run_speed * 2.0))
                leg2_dur = max(0.45, min(1.30, round(leg2_dist / leg2_speed, 2)))
            else:
                leg2_dur = 0.0
                shot_origin_x, shot_origin_y = ci_turn_x, ci_turn_y

            t_dribble_end = round(t_cut_turn_end + leg2_dur, 3)
            t_shot_start = t_dribble_end

            raw_srec_foot = str(getattr(playbook, "striker_foot", getattr(playbook, "shooting_foot", "right"))).lower()
            shot_action = "powershot_l" if raw_srec_foot in ["left", "l"] else "powershot_r"
            shot_contact_offset, shot_dur = get_action_timing(shot_action, 0.4333, 1.3333)
            t_shot_contact = round(t_shot_start + shot_contact_offset, 3)
            t_second_delivery = t_shot_contact
            t_kick = t_shot_contact
            corner_flight_dur = 0.0
            t_header_contact = t_shot_contact
            t_cross_kick = t_second_delivery

        elif is_edge_layoff:
            raw_short_anchor_x = getattr(playbook, "short_anchor_x", None)
            raw_short_anchor_y = getattr(playbook, "short_anchor_y", None)
            if raw_short_anchor_x is None or raw_short_anchor_y is None:
                raw_sa = getattr(playbook, "short_anchor", None)
                if isinstance(raw_sa, dict) and "x" in raw_sa and "y" in raw_sa:
                    raw_short_anchor_x = float(raw_sa["x"])
                    raw_short_anchor_y = float(raw_sa["y"])

            # 16-Meter-Strafraumkante / Rückraum-Ablage
            edge_lx = (36.0 if is_pos_x_goal else -36.0) if not raw_target else header_lx
            edge_ly = 0.0 if not raw_target else header_ly
            edge_x, edge_y = pitch.logical_to_screen(edge_lx, edge_ly)

            if raw_short_anchor_x is not None and raw_short_anchor_y is not None:
                srec_pass_x = round(float(raw_short_anchor_x), 2)
                srec_pass_y = round(float(raw_short_anchor_y), 2)
                if hasattr(pitch, "screen_to_logical"):
                    try:
                        srec_pass_lx, srec_pass_ly = pitch.screen_to_logical(srec_pass_x, srec_pass_y)
                    except Exception:
                        srec_pass_lx, srec_pass_ly = srec_lx, srec_ly
                else:
                    srec_pass_lx, srec_pass_ly = srec_lx, srec_ly
            else:
                srec_pass_x, srec_pass_y = srec_x, srec_y
                srec_pass_lx, srec_pass_ly = srec_lx, srec_ly

            layoff_pass_view = resolve_actor_view_from_vectors(
                pos_start=(srec_pass_lx, srec_pass_ly),
                pos_end=(edge_lx, edge_ly),
                camera_view=view_id,
                fallback_view=compute_relative_turn_view(srec_receive_view, "fast_turn_180"),
                coord_system="logical",
            )
            turn_action = _resolve_turn_between_views(srec_receive_view, layoff_pass_view) or ("turn_to_run_l" if (edge_y <= srec_pass_y) else "turn_to_run_r")
            turn_dur = float(_short_cfg.get("turn_dur_sec", 0.35))
            t_turn_end = round(t_receive_end + turn_dur, 3)
            t_layoff_pass_start = t_turn_end

            raw_srec_foot = str(getattr(playbook, "kicker_foot", "r")).lower()
            layoff_pass_action = "pass_l" if raw_srec_foot in ["left", "l"] else "pass_r"
            layoff_contact_offset, layoff_pass_dur = get_action_timing(layoff_pass_action, 0.30, 1.0)
            t_second_delivery = round(t_layoff_pass_start + layoff_contact_offset, 3)

            layoff_speed = float(_short_cfg.get("edge_layoff_pass_speed_px_s", 750.0))
            layoff_dist = math.hypot(edge_x - srec_pass_x, edge_y - srec_pass_y)
            layoff_pass_dur_flight = max(float(_short_cfg.get("edge_layoff_min_flight_sec", 0.40)), min(float(_short_cfg.get("edge_layoff_max_flight_sec", 0.85)), round(layoff_dist / layoff_speed, 3)))
            t_shot_contact = round(t_second_delivery + layoff_pass_dur_flight, 3)
            t_kick = t_shot_contact
            t_header_contact = t_shot_contact
            corner_flight_dur = 0.0
            t_cross_kick = t_second_delivery

            shooter_lead_m = float(_short_cfg.get("shooter_run_in_offset_m", 7.0))
            sh_start_lx = edge_lx + (-shooter_lead_m if is_pos_x_goal else shooter_lead_m)
            sh_start_ly = 0.0
            sh_start_x, sh_start_y = pitch.logical_to_screen(sh_start_lx, sh_start_ly)

            shooter_view = resolve_actor_view_from_vectors(
                pos_start=(sh_start_lx, sh_start_ly),
                pos_end=(edge_lx, edge_ly),
                camera_view=view_id,
                fallback_view=striker_view,
                coord_system="logical",
            )
            raw_foot = str(getattr(playbook, "striker_foot", "right")).lower()
            shot_action = "powershot_l" if raw_foot in ["left", "l"] else "powershot_r"
            shot_contact_offset, shot_dur = get_action_timing(shot_action, 0.4333, 1.3333)

        else:  # is_short_cross: Winkel verkürzen & Halbfeld-Flanke
            # Check for user-defined intermediate anchor (short_anchor_x, short_anchor_y)
            raw_short_anchor_x = getattr(playbook, "short_anchor_x", None)
            raw_short_anchor_y = getattr(playbook, "short_anchor_y", None)
            if raw_short_anchor_x is None or raw_short_anchor_y is None:
                raw_sa = getattr(playbook, "short_anchor", None)
                if isinstance(raw_sa, dict) and "x" in raw_sa and "y" in raw_sa:
                    raw_short_anchor_x = float(raw_sa["x"])
                    raw_short_anchor_y = float(raw_sa["y"])

            if raw_short_anchor_x is not None and raw_short_anchor_y is not None:
                srec_cross_x = round(float(raw_short_anchor_x), 2)
                srec_cross_y = round(float(raw_short_anchor_y), 2)
                if hasattr(pitch, "screen_to_logical"):
                    try:
                        srec_cross_lx, srec_cross_ly = pitch.screen_to_logical(srec_cross_x, srec_cross_y)
                    except Exception:
                        srec_cross_lx, srec_cross_ly = srec_lx, srec_ly
                else:
                    srec_cross_lx, srec_cross_ly = srec_lx, srec_ly

                cross_dribble_dist = math.hypot(srec_cross_x - srec_x, srec_cross_y - srec_y)
                run_speed = get_player_speed("striker", bg_ctx)
                calc_dribble_dur = round(cross_dribble_dist / max(10.0, run_speed), 2)
                cross_dribble_dur = max(0.35, min(1.20, calc_dribble_dur))
            else:
                box_corner_lx = 36.0 if is_pos_x_goal else -36.0
                box_corner_ly = math.copysign(20.16, corner_ly)
                v_dx = box_corner_lx - srec_lx
                v_dy = box_corner_ly - srec_ly
                v_len = max(1.0, math.hypot(v_dx, v_dy))
                cross_dribble_meters = float(_short_cfg.get("cross_dribble_meters", 3.5))
                srec_cross_lx = srec_lx + (v_dx / v_len) * cross_dribble_meters
                srec_cross_ly = srec_ly + (v_dy / v_len) * cross_dribble_meters
                srec_cross_x, srec_cross_y = pitch.logical_to_screen(srec_cross_lx, srec_cross_ly)
                cross_dribble_dur = float(_short_cfg.get("cross_dribble_dur_sec", 0.50))

            post_turn180_cross_view = compute_relative_turn_view(srec_receive_view, "fast_turn_180")
            _dlx_c = srec_cross_lx - srec_lx
            _dly_c = srec_cross_ly - srec_ly
            _fwd_c = (-_dlx_c) if is_pos_x_goal else _dlx_c
            if _fwd_c > 0.5 and abs(_dly_c) <= _fwd_c * 1.65:
                cross_dribble_view = post_turn180_cross_view
            else:
                cross_dribble_view = resolve_actor_view_from_vectors(
                    pos_start=(srec_lx, srec_ly),
                    pos_end=(srec_cross_lx, srec_cross_ly),
                    camera_view=view_id,
                    fallback_view=post_turn180_cross_view,
                    coord_system="logical",
                )

            turn_action = _resolve_turn_between_views(srec_receive_view, cross_dribble_view) or "fast_turn_180"
            turn_start_frame = 10 if turn_action.startswith("turn_to_run") else 1
            turn_dur = (
                round((30 - turn_start_frame + 1) / fps, 3)
                if turn_action.startswith("turn_to_run")
                else get_action_duration(turn_action, 0.70)
            )
            t_turn_start = t_receive_end
            t_turn_end = round(t_turn_start + turn_dur, 3)

            t_cross_start = t_turn_end
            t_cross_kick = round(t_cross_start + cross_dribble_dur, 3)

            cross_action = "chip_r"
            cross_contact_offset, cross_act_dur = get_action_timing(cross_action, 0.633, 1.70)
            t_chip_contact = round(t_cross_kick + cross_contact_offset, 3)
            t_second_delivery = t_cross_kick

            corner_flight_dur = float(_corner_timing.get("corner_flight_dur_sec", 1.3))
            t_kick = t_chip_contact
            t_header_contact = round(t_kick + corner_flight_dur, 3)

            # Einlaufender Stürmer (Startposition im Strafraum)
            st_lead_m = float(_short_cfg.get("striker_run_in_lead_m", 3.5))
            st_start_lx = header_lx + (-st_lead_m if is_pos_x_goal else st_lead_m)
            _st_ly_neg = (corner_side == "left") ^ (not is_front and is_away_goal)
            st_start_ly = header_ly + (-2.0 if _st_ly_neg else 2.0)
            striker_spawn_x, striker_spawn_y = pitch.logical_to_screen(st_start_lx, st_start_ly)
    else:
        if raw_kicker_foot in ["left", "l"]:
            kicker_action = "free_kick_l"
        elif raw_kicker_foot in ["right", "r"]:
            kicker_action = "free_kick_r"
        else:
            kicker_action = "free_kick_r"

        kick_contact_offset, kick_dur = get_action_timing(kicker_action, 0.5333, 1.6666)
        t_kick = kick_contact_offset  # Time when kicker hits ball at corner flag
        t_second_delivery = t_kick

        corner_flight_dur = float(_corner_timing.get("corner_flight_dur_sec", 1.4))
        t_header_contact = t_kick + corner_flight_dur

    # ── Optionales 2-Kontakt-Relay (1. Pfosten Verlängerung -> 2. Pfosten Abschluss) ──
    _raw_relay = None if is_short_corner else getattr(playbook, "relay", None)
    has_relay = _raw_relay is not None
    relay_cfg = (_raw_relay.model_dump() if hasattr(_raw_relay, "model_dump") else dict(_raw_relay)) if has_relay else {}
    t_relay_contact = 0.0
    relay_flight_dur = 0.0
    relay_to_striker_dur = 0.0
    relay_lx, relay_ly = header_lx, header_ly
    relay_px_x, relay_px_y = px_target_x, px_target_y
    relay_contact_x, relay_contact_y = px_target_x, px_target_y
    relay_arr_x, relay_arr_y = px_target_x, px_target_y
    relay_start_z_px = 0.0
    relay_zenith_px = 0.0
    relay_action = "header"
    relay_view = striker_view
    relay_contact_offset = 0.567
    relay_act_dur = 1.167
    relay_scale = 1.0
    relay_actor_id = ""

    if has_relay:
        _r_pos = relay_cfg.get("pos")
        if isinstance(_r_pos, dict) and "x" in _r_pos and "y" in _r_pos:
            _rx, _ry = float(_r_pos["x"]), float(_r_pos["y"])
            if abs(_rx) <= 60.0 and abs(_ry) <= 40.0:
                if is_front and is_away_goal and _rx > 0.0:
                    relay_lx, relay_ly = -_rx, -_ry
                else:
                    relay_lx, relay_ly = _rx, _ry
            else:
                relay_lx, relay_ly = pitch.screen_to_logical(_rx, _ry)
        else:
            # Auto-Default nahe dem 1. Pfosten auf der Seite der Ecke (Vorzeichen aus corner_ly!)
            relay_lx = 46.5 if is_pos_x_goal else -46.5
            relay_ly = math.copysign(4.2, corner_ly) if abs(corner_ly) > 0.1 else (-4.2 if corner_side == "left" else 4.2)

        relay_px_x, relay_px_y = pitch.logical_to_screen(relay_lx, relay_ly)
        _r_act_kind = str(relay_cfg.get("action") or "header").strip().lower()
        _r_foot = str(relay_cfg.get("foot") or "auto").strip().lower()
        _r_left = _r_foot in ("left", "l")
        if _r_act_kind == "volley":
            relay_action = "volley_l" if _r_left else "volley_r"
        elif _r_act_kind == "pass":
            relay_action = "pass_l" if _r_left else "pass_r"
        else:
            relay_action = "header"

        relay_contact_offset, relay_act_dur = get_action_timing(relay_action, 0.633, 1.167)
        if relay_action == "header":
            relay_contact_offset = round(max(0.10, relay_contact_offset - (2.0 / fps)), 3)

        # Akteur für 1. Pfosten bestimmen (explizit oder Auto != kicker/striker)
        _excl_relay = {
            str(getattr(playbook.cast, "kicker", "") or "").strip().lower(),
            str(getattr(playbook.cast, "striker", "") or "").strip().lower(),
        }
        relay_actor_id = str(relay_cfg.get("actor") or "").strip()
        if not relay_actor_id or relay_actor_id.lower() in _excl_relay:
            _atk_c = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "")
            _c_json = _cfg_root.parent / "config" / "clubs" / f"{_atk_c}.json"
            if _c_json.is_file():
                try:
                    _cd = json.loads(_c_json.read_text(encoding="utf-8-sig"))
                    _pool = (_cd.get("roster", {}).get("attackers", []) or []) + (_cd.get("roster", {}).get("field_players", []) or [])
                    for _cand in _pool:
                        if str(_cand).strip().lower() not in _excl_relay:
                            relay_actor_id = str(_cand)
                            break
                except Exception:
                    pass
        if not relay_actor_id:
            relay_actor_id = str(getattr(playbook.cast, "striker", None) or "default_germany")

        _r_cfg_p = load_player_config(relay_actor_id, _cfg_root.parent)
        relay_scale = get_player_scale(relay_px_y, bg_ctx, player_cfg=_r_cfg_p)
        relay_view = resolve_actor_view_from_vectors(
            pos_start=(relay_px_x, relay_px_y),
            pos_end=(px_target_x, px_target_y),
            camera_view=view_id,
            coord_system="screen",
            fallback_view=striker_view,
            use_eight_way=True,
        )
        _r_dx_c, _r_dy_c = get_action_contact_screen_offset(
            action_id=relay_action,
            view_id=relay_view,
            p_scale=relay_scale,
            actions_dir=actions_dir,
        )
        # Realistische Kontakthöhe (header ~2.0-2.3m, volley ~0.8-1.0m, pass ~0.0m)
        if relay_action == "header":
            _min_rz = (95.0 if is_front else 46.0) * max(0.5, float(relay_scale))
            _r_dy_c = min(float(_r_dy_c), -_min_rz)
        elif relay_action in ("volley_l", "volley_r"):
            _min_rz = (48.0 if is_front else 22.0) * max(0.5, float(relay_scale))
            _r_dy_c = min(float(_r_dy_c), -_min_rz)
        else:
            _r_dy_c = 0.0
        relay_contact_x = round(relay_px_x, 2)
        relay_contact_y = round(relay_px_y + _r_dy_c, 2)
        relay_arr_x = round(relay_px_x - _r_dx_c, 1)
        relay_arr_y = round(relay_px_y, 1)
        relay_start_z_px = round(abs(_r_dy_c), 2)

        _r_dist_m = math.hypot(header_lx - relay_lx, header_ly - relay_ly)
        _req_r_dur = relay_cfg.get("flight_to_striker_sec")
        if _req_r_dur is not None:
            relay_to_striker_dur = round(max(0.50, min(0.95, float(_req_r_dur))), 3)
        else:
            relay_to_striker_dur = round(max(0.50, min(0.95, _r_dist_m / 13.5)), 3)
        relay_flight_dur = round(max(0.85, min(1.25, float(_corner_timing.get("corner_flight_dur_sec", 1.4)) * 0.78)), 3)
        t_relay_contact = round(t_kick + relay_flight_dur, 3)
        t_header_contact = round(t_relay_contact + relay_to_striker_dur, 3)
        corner_flight_dur = round(relay_flight_dur + relay_to_striker_dur, 3)

        _r_zen_m = 0.0 if _r_act_kind == "pass" else max(0.0, float(relay_cfg.get("zenith_m", 0.85)))
        relay_zenith_px = round(_r_zen_m * (52.0 if is_front else 26.0) * max(0.5, float(relay_scale)), 1)

    raw_finish = getattr(playbook, "finish_type", "header").lower()
    raw_foot = str(getattr(playbook, "striker_foot", "right")).lower()
    is_left_foot = raw_foot in ["left", "l"]
    if raw_finish == "volley":
        finish_action = "volley_l" if is_left_foot else "volley_r"
    elif raw_finish in ("power", "finesse"):
        # Übergangs-Alias für "finesse" auf powershot_l/r statt stillem Fallback auf header
        finish_action = "powershot_l" if is_left_foot else "powershot_r"
    elif raw_finish in ["scissor_kick", "scissor", "overhead_kick", "bicycle_kick"]:
        finish_action = "scissor_kick_l" if is_left_foot else "scissor_kick_r"
    else:
        finish_action = "header"
    
    finish_contact_offset, finish_dur = get_action_timing(finish_action, 1.0, 2.3333)
    if finish_action == "header":
        # SSOT: Header-Sprung-Scheitel liegt 2 Frames vor contact_frame (Frame 18 vs 20),
        # inkl. dynamischem frame_start-Trim aus action_library.
        from pipeline.core.action_library import get_action_render_trim
        _hdr_f_start, _ = get_action_render_trim("header")
        _hdr_apex_off = round(max(0.10, finish_contact_offset - (2.0 / fps)), 3)
        finish_contact_offset = _hdr_apex_off
    t_finish_start = max(0.0, t_header_contact - finish_contact_offset)
    t_finish_end = round(t_finish_start + finish_dur, 3)

    striker_id = getattr(playbook.cast, "striker", None) if hasattr(playbook, "cast") and playbook.cast else None
    striker_cfg = load_player_config(striker_id, _cfg_root.parent) if striker_id else None
    p_scale = get_player_scale(px_target_y, bg_ctx, player_cfg=striker_cfg)

    is_scissor = finish_action in ["scissor_kick_l", "scissor_kick_r"]
    if is_scissor:
        # Scissor Kick wird nach dem 180°-Turn aus der entgegengesetzten Kamera-Sicht ausgeführt
        finish_view_active = transform_cam_between_views(
            "CAM_front", "front_view", "home", view_id, "away" if is_away_goal else "home"
        )
    else:
        finish_view_active = striker_view

    dx_contact, dy_contact = get_action_contact_screen_offset(
        action_id=finish_action,
        view_id=finish_view_active,
        p_scale=p_scale,
        actions_dir=actions_dir
    )
    if finish_action in ("volley_l", "volley_r"):
        min_volley_z = (48.0 if is_front else 22.0) * max(0.45, float(p_scale))
        dy_contact = min(float(dy_contact), -min_volley_z)
    # SSOT: Der gesetzte Eckball-/Flanken-Anchor ist die exakte Ball-Treffposition
    header_contact_x = px_target_x
    header_contact_y = px_target_y + dy_contact
    striker_arr_x = round(px_target_x - dx_contact, 1)
    striker_arr_y = round(px_target_y, 1)

    # ── Target in Goal & Ball Physics ─────────────────────────────────────────
    finish_flight_dur = 0.48 if is_edge_layoff else (0.55 if is_cut_inside else float(_corner_timing.get("header_flight_dur_sec", 0.5)))
    t_goal = round(t_header_contact + finish_flight_dur, 3)

    target_str = getattr(playbook, "target", "goal_left_corner")
    target_lower = target_str.lower()
    lp = pitch.goal_targets.get("left_post_goalline", {}) if hasattr(pitch, "goal_targets") else {}
    rp = pitch.goal_targets.get("right_post_goalline", {}) if hasattr(pitch, "goal_targets") else {}
    goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else float(pitch.goal_targets.get("goal_middle", {}).get("x", 1280.0) if hasattr(pitch, "goal_targets") else 1280.0)

    bt = resolve_ball_target(
        target_lower=target_lower,
        is_away_goal=is_away_goal,
        goal_targets=pitch.goal_targets,
        gk_behavior=playbook.gk_behavior,
        is_goal=playbook.is_goal,
        fallback_tx=1280.0,
        fallback_ty=720.0,
        gk_base_x=goal_mid_x,
    )
    ball_tx = bt["ball_tx"]
    ball_ty = bt["ball_ty"]

    # ── Block & Rebound Follow-Up Resolution (SSOT) ─────────────────────────
    block_dir = getattr(playbook, "block_direction", "ins_feld")
    has_followup = bool(getattr(playbook, "has_followup", False))
    rebound_anchor = getattr(playbook, "rebound_anchor", None)
    followup_actor = getattr(playbook, "followup_actor", "striker")
    if followup_actor in ("shooter", "striker"):
        followup_actor = "striker"
    if is_cut_inside and followup_actor == "striker":
        followup_actor = "attacker"
    followup_action = str(getattr(playbook, "followup_action", "volley") or "volley").lower()
    followup_foot = str(getattr(playbook, "followup_foot", "auto") or "auto").lower()
    followup_player = getattr(playbook, "followup_player", "")
    followup_target_str = getattr(playbook, "followup_target", "goal_right_corner")
    f_ball_tx = ball_tx
    f_ball_ty = ball_ty
    f_ball_ty_low = bt.get("ball_ty_low", ball_ty)
    followup_flight_dur = 0.48
    t_rebound_contact = t_goal + 0.75
    rebound_target_height_z = 0.0
    f_dist_m = 9.0
    reb_x = ball_tx
    reb_y = float(bt.get("ball_ty_low", ball_ty))
    rebound_anchor_screen = None

    if not playbook.is_goal:
        pitch_y_far = float(bg_ctx.get("player_projection", {}).get("y_far", 944.0)) if bg_ctx else 944.0
        pitch_y_near = float(bg_ctx.get("player_projection", {}).get("y_near", 1317.0)) if bg_ctx else 1317.0
        _default_reb_y_cor = round(min(pitch_y_near - 25.0, max(pitch_y_far + 40.0, float(bt.get("ball_ty_low", ball_ty)) + 15.0)), 2) if is_side_view else 805.0
        if rebound_anchor and isinstance(rebound_anchor, dict) and "x" in rebound_anchor and "y" in rebound_anchor:
            _rx_raw = float(rebound_anchor["x"])
            _ry_raw = float(rebound_anchor["y"])
            if abs(_rx_raw) <= 60.0 and abs(_ry_raw) <= 40.0:
                if (not is_side_view) and is_away_goal and _rx_raw > 0.0:
                    _rx_raw = -_rx_raw
                    _ry_raw = -_ry_raw
                reb_x, reb_y = pitch.logical_to_screen(_rx_raw, _ry_raw)
                reb_x, reb_y = round(float(reb_x), 2), round(float(reb_y), 2)
            else:
                reb_x, reb_y = _rx_raw, _ry_raw
            if is_side_view and reb_y < pitch_y_far:
                reb_y = round(min(pitch_y_near - 25.0, max(pitch_y_far + 40.0, float(bt.get("ball_ty_low", ball_ty)) + 15.0)), 2)
            rebound_anchor_screen = {"x": reb_x, "y": reb_y}
        else:
            reb_x = ball_tx
            reb_y = _default_reb_y_cor

        f_bt = resolve_ball_target(
            target_lower=followup_target_str.lower(),
            is_away_goal=is_away_goal,
            goal_targets=pitch.goal_targets,
            gk_behavior="block",
            is_goal=True,
            fallback_tx=ball_tx,
            fallback_ty=ball_ty,
        )
        f_ball_tx = f_bt["ball_tx"]
        f_ball_ty = f_bt["ball_ty"]
        f_ball_ty_low = f_bt["ball_ty_low"]

        # Follow-up flight duration (rebound anchor -> goal target)
        if hasattr(pitch, "screen_to_logical"):
            try:
                rx_l, ry_l = pitch.screen_to_logical(reb_x, reb_y)
                fx_l, fy_l = pitch.screen_to_logical(f_ball_tx, f_ball_ty_low)
                f_dist_m = math.hypot(fx_l - rx_l, fy_l - ry_l)
                f_speed = 18.0 if followup_action == "header" else 26.0
                followup_flight_dur = round(max(0.35, min(0.90, f_dist_m / f_speed)), 2)
            except Exception:
                followup_flight_dur = 0.48
        else:
            followup_flight_dur = 0.48

        if block_dir == "ins_feld" and has_followup:
            is_left_f = followup_foot in ("left", "l")
            if followup_action == "header":
                f_act_id = "header"
                f_hdr_off, f_act_dur = get_action_timing("header", 0.567, 1.167)
                f_contact_sec = round(max(0.10, f_hdr_off - (2.0 / fps)), 3)
                base_reb_dur = 1.25
                deflect_speed = 9.5
            elif followup_action == "receive":
                f_act_id = "receive_l" if is_left_f else "receive_r"
                f_act_dur = get_action_duration(f_act_id, 1.000)
                f_contact_sec = 15.0 / 30.0
                base_reb_dur = 0.90
                deflect_speed = 11.5
            elif followup_action == "tap_in":
                f_act_id = "pass_l" if is_left_f else "pass_r"
                f_act_dur = get_action_duration(f_act_id, 1.067)
                f_contact_sec = 7.0 / 30.0
                base_reb_dur = 0.85
                deflect_speed = 11.5
            elif f_dist_m <= 14.0:
                # Paket H2.6: Schneller Strafraum-Nachschuss unter Druck -> kompakte Abschluss-Action
                # (`pass_r`/`pass_l`: nur 7 Frames / 0.233s Ausholphase statt 13 Frames bei powershot_r),
                # bei voller Schussgeschwindigkeit (`f_speed = 26.0 m/s`) Richtung Tor!
                f_act_id = "pass_l" if is_left_f else "pass_r"
                f_act_dur = get_action_duration(f_act_id, 1.067)
                f_contact_sec = 7.0 / 30.0
                base_reb_dur = 0.95
                deflect_speed = 10.5
            else:  # distanz > 14m: voller powershot
                f_act_id = "powershot_l" if is_left_f else "powershot_r"
                f_act_dur = get_action_duration(f_act_id, 1.333)
                f_contact_sec = 13.0 / 30.0
                base_reb_dur = 0.95
                deflect_speed = 11.5

            freeze_dur = 1.2 if followup_action != "receive" else 0.8

            # Calculate physical rebound deflection flight duration to the rebound anchor
            if hasattr(pitch, "screen_to_logical"):
                try:
                    gx_log, gy_log = pitch.screen_to_logical(ball_tx, bt.get("ball_ty_low", ball_ty))
                    rx_log, ry_log = pitch.screen_to_logical(reb_x, reb_y)
                    reb_dist_m = math.hypot(rx_log - gx_log, ry_log - gy_log)
                    calc_dur = round(reb_dist_m / deflect_speed, 2)
                    if followup_action == "header":
                        t_reb_dur = max(1.20, min(1.45, max(calc_dur, base_reb_dur)))
                    else:
                        t_reb_dur = max(0.85, min(1.45, calc_dur))
                except Exception:
                    t_reb_dur = base_reb_dur
            else:
                t_reb_dur = base_reb_dur

            t_reb_arrive = round(t_goal + t_reb_dur, 3)
            t_act_start = round(t_reb_arrive - f_contact_sec, 3)

            if is_side_view:
                followup_view = "CAM_side_right" if is_away_goal else "CAM_side_left"
            else:
                followup_view = "CAM_back"

            f_player_scale = get_player_scale(reb_y, bg_ctx)
            c_off_x, c_off_y = get_action_contact_screen_offset(f_act_id, followup_view, f_player_scale, actions_dir)

            target_root_x = round(reb_x - c_off_x, 2)
            target_root_y = round(reb_y, 2)
            rebound_target_height_z = round(abs(c_off_y), 2)

            if followup_actor == "striker":
                # Paket H2.6 (Same-Player Rebound):
                # 1. Früher Loslauf-Trigger direkt nach der Torwart-Parade (`t_parry + 0.08 s`):
                #    Kopfball-Nachlauf sauber auf die Landung kürzen statt 1.4s starr auszustehen.
                t_parry_trigger = round(t_goal + 0.08, 3)
                if finish_action == "header" and t_finish_end > t_parry_trigger:
                    finish_dur = round(max(finish_contact_offset + 0.45, t_parry_trigger - t_finish_start), 3)
                    t_finish_end = round(t_finish_start + finish_dur, 3)

                # 2. Echte Laufdistanz in Welt-Metern berechnen und Maximalgeschwindigkeit deckeln (<= 6.5 m/s, Ziel ~5.6 m/s)
                dx = round(target_root_x - striker_arr_x, 2)
                dy = round(target_root_y - striker_arr_y, 2)
                dist = math.hypot(dx, dy)
                if hasattr(pitch, "screen_to_logical"):
                    try:
                        st_lx, st_ly = pitch.screen_to_logical(striker_arr_x, striker_arr_y)
                        tg_lx, tg_ly = pitch.screen_to_logical(target_root_x, target_root_y)
                        run_dist_m = math.hypot(tg_lx - st_lx, tg_ly - st_ly)
                    except Exception:
                        run_dist_m = max(1.0, dist / 42.0)
                else:
                    run_dist_m = max(1.0, dist / 42.0)

                target_rebound_speed_mps = 5.6  # garantiert <= 6.5 m/s Maximalgeschwindigkeit!
                min_sprint_dur = round(max(0.45, run_dist_m / target_rebound_speed_mps), 3)
                t_sprint_start = round(max(t_finish_end, t_parry_trigger), 3)

                # Falls verfügbare Zeit nicht reicht (> 6.5 m/s wäre nötig): Rebound-Flugzeit moderat strecken
                if t_act_start < t_sprint_start + min_sprint_dur:
                    t_act_start = round(t_sprint_start + min_sprint_dur, 3)
                    t_reb_arrive = round(t_act_start + f_contact_sec, 3)
                else:
                    # Kein unnatürlich langsames Schleichen: Sprint direkt vor Schuss beginnen, aber früh nach Parade
                    max_sprint_dur = round(max(min_sprint_dur, run_dist_m / 4.2), 3)
                    if (t_act_start - t_sprint_start) > max_sprint_dur:
                        t_sprint_start = round(max(t_finish_end, t_act_start - max_sprint_dur), 3)

                t_rebound_contact = t_reb_arrive
                sprint_dur = round(max(0.40, t_act_start - t_sprint_start), 3)
                t_idle_gap = round(max(0.0, t_sprint_start - t_finish_end), 3)
            else:
                t_rebound_contact = round(t_act_start + f_contact_sec, 3)
        else:
            t_rebound_contact = round(t_goal + 0.75, 3)

    # ── Total Duration & Base Timeline Initialisieren ────────────────────────
    is_followup_goal = bool(not playbook.is_goal and block_dir == "ins_feld" and has_followup and followup_action != "receive")
    t_followup_goal = round(t_rebound_contact + followup_flight_dur, 3) if is_followup_goal else 0.0
    if playbook.is_goal:
        total_duration = round(t_goal + 4.5, 2)
    elif is_followup_goal:
        # Dynamisch vollständige Kette inkl. Jubel/Wipe-Puffer nach Nachschuss-Tor!
        req_total = max(t_act_start + f_act_dur + freeze_dur, t_followup_goal + 3.2)
        total_duration = round(req_total, 2)
    elif block_dir == "ins_feld" and has_followup:
        req_total = t_act_start + f_act_dur + freeze_dur
        total_duration = round(req_total, 2)
    else:
        total_duration = round(t_goal + 3.0, 2)

    tl = init_base_timeline(playbook, total_duration, view_id)
    tl["render"]["duration_sec"] = total_duration

    # ── Referees ──────────────────────────────────────────────────────────────
    resolve_referees(timeline=tl, pitch=pitch, view_id=view_id, bg_ctx=bg_ctx, total_duration=total_duration)

    # ── Approach Segments (Ball Flight from Corner Flag to Box) ────────────────
    if is_short_corner:
        from pipeline.core.common import resolve_action_path
        from pipeline.physics.ball_physics import get_action_view_offset

        # SSOT Reception & Turn Entry Foot Offset (nahtloser C0-Übergang: Kurzpass -> Receive -> Turn)
        p_sc_rec = get_player_scale(srec_y, bg_ctx)
        anc_start_dx, anc_start_dy = 0.0, 0.0
        turn_cfg_path = resolve_action_path(actions_dir, turn_action)
        if turn_cfg_path and turn_cfg_path.exists():
            try:
                _t_cfg = json.loads(turn_cfg_path.read_text(encoding="utf-8-sig"))
                _abv = _t_cfg.get("anchors_by_view", {})
                _v_cfg = _abv.get(srec_receive_view, {})
                _t_anc = _v_cfg.get("anchors", {}).get("start") if isinstance(_v_cfg, dict) else None
                if isinstance(_t_anc, dict) and "x" in _t_anc and "y" in _t_anc:
                    _px = float(_t_anc["x"])
                    _py = float(_t_anc["y"])
                    anc_start_dx = (_px - 960.0 if _px > 700.0 else _px - 512.0) if abs(_px) > 150.0 else _px
                    anc_start_dy = _py - 900.0 if abs(_py) > 150.0 else _py
            except Exception:
                pass

        rec_end_x = round(srec_x + anc_start_dx * p_sc_rec, 2)
        rec_end_y = round(srec_y + anc_start_dy * p_sc_rec, 2)
        pass_dist_rec = max(1.0, math.hypot(rec_end_x - kicker_x, rec_end_y - kicker_y))
        p_ux = (rec_end_x - kicker_x) / pass_dist_rec
        p_uy = (rec_end_y - kicker_y) / pass_dist_rec
        cushion_px = round(min(5.0, pass_dist_rec * 0.04), 2)
        rec_touch_x = round(rec_end_x - p_ux * cushion_px, 2)
        rec_touch_y = round(rec_end_y - p_uy * cushion_px, 2)

        def _player_z_at_y(y_val: float) -> float:
            if is_front:
                return float(Z_SHOOTER)
            base = 1500.0 if float(y_val) < 825.0 else 3200.0
            return round(base + float(y_val) * 0.1, 2)

        def _ball_z_for_player_view(p_view: str, y0: float, y1: float, act_name: str = "") -> float:
            y_mid = 0.5 * (float(y0) + float(y1))
            z_mid = _player_z_at_y(y_mid)
            pv = str(p_view or "")
            act_l = str(act_name or "").lower()
            if pv == "CAM_back":
                return round(z_mid - 50.0, 2)
            if pv == "CAM_front":
                return round(z_mid + 50.0, 2)
            is_explicit_left = act_l.endswith("_l") or "_l_" in act_l
            is_explicit_right = act_l.endswith("_r") or "_r_" in act_l
            if is_explicit_left and "powershot" in act_l:
                return round((z_mid + 50.0) if "side_left" in pv else (z_mid - 50.0), 2)
            if is_explicit_right and "powershot" in act_l:
                return round((z_mid + 50.0) if "side_right" in pv else (z_mid - 50.0), 2)
            return round(z_mid + 50.0, 2)

        if is_cut_inside:
            p_sc_turn_ci = get_player_scale(ci_turn_y, bg_ctx)
            p_sc_shot_ci = get_player_scale(shot_origin_y, bg_ctx)
            dx_shot_ci, _ = get_action_contact_screen_offset(
                action_id=shot_action,
                view_id=shot_view,
                p_scale=p_sc_shot_ci,
                actions_dir=actions_dir,
            )
            _sfx, _sfy = _cam_fwd.get(shot_view, (0.0, -1.0))
            ci_plant_px = round(max(10.0, min(18.0, 38.0 * p_sc_shot_ci)), 2)
            ci_dx_plant = round(_sfx * ci_plant_px, 2)
            ci_dy_plant = round(_sfy * ci_plant_px, 2)
            ci_follow_px = round(min(6.0, ci_plant_px * 0.35), 2)
            ci_dx_follow = round(_sfx * ci_follow_px, 2)
            ci_dy_follow = round(_sfy * ci_follow_px, 2)

            if shot_view == "CAM_back":
                dy_shot_ground = round(-26.0 * p_sc_shot_ci, 2)
            elif shot_view == "CAM_front":
                dy_shot_ground = round(26.0 * p_sc_shot_ci, 2)
            else:
                dy_shot_ground = 0.0

            ci_ball_strike_x = round(shot_origin_x + ci_dx_plant + dx_shot_ci, 2)
            ci_ball_strike_y = round(shot_origin_y + ci_dy_plant + dy_shot_ground, 2)

            def _get_turn_exit_offset(t_act_id: str, t_view: str):
                if not t_act_id:
                    return 0.0, 0.0
                _cfg_p = resolve_action_path(actions_dir, t_act_id)
                if _cfg_p and _cfg_p.exists():
                    try:
                        _cfg_d = json.loads(_cfg_p.read_text(encoding="utf-8-sig"))
                        _v_d = _cfg_d.get("anchors_by_view", {}).get(t_view, {})
                        _ex_d = _v_d.get("anchors", {}).get("exit") if isinstance(_v_d, dict) else None
                        if isinstance(_ex_d, dict) and "x" in _ex_d and "y" in _ex_d:
                            _ex = float(_ex_d["x"])
                            _ey = float(_ex_d["y"])
                            return ((_ex - 960.0 if _ex > 700.0 else _ex - 512.0) if abs(_ex) > 150.0 else _ex), (_ey - 900.0 if abs(_ey) > 150.0 else _ey)
                    except Exception:
                        pass
                return 0.0, 0.0

            # SSOT Exit-Anchor am Turn-Anchor (Anchor 2a)
            if pre_shot_turn_dur > 0.0 and pre_shot_turn_action:
                ci_exit_dx, ci_exit_dy = _get_turn_exit_offset(pre_shot_turn_action, dribble1_view)
                ci_ball_turn_exit_x = round(ci_turn_x + ci_exit_dx * p_sc_turn_ci, 2)
                ci_ball_turn_exit_y = round(ci_turn_y + ci_exit_dy * p_sc_turn_ci, 2)
            elif leg1_dur > 0.0:
                r1_ox, r1_oy = get_action_contact_screen_offset(
                    action_id="fast_run",
                    view_id=dribble1_view,
                    p_scale=p_sc_turn_ci,
                    actions_dir=actions_dir,
                )
                ci_ball_turn_exit_x = round(ci_turn_x + r1_ox, 2)
                ci_ball_turn_exit_y = round(ci_turn_y + r1_oy, 2)
            else:
                ex0_dx, ex0_dy = _get_turn_exit_offset(turn_action, srec_receive_view)
                ci_ball_turn_exit_x = round(srec_x + ex0_dx * p_sc_turn_ci, 2)
                ci_ball_turn_exit_y = round(srec_y + ex0_dy * p_sc_turn_ci, 2)

            # SSOT Pre-Shot Ballposition am Schuss-Anchor (Anchor 2b)
            if leg2_dur > 0.0:
                run2_off_x, run2_off_y = get_action_contact_screen_offset(
                    action_id="fast_run",
                    view_id=dribble2_view,
                    p_scale=p_sc_shot_ci,
                    actions_dir=actions_dir,
                )
                ci_ball_pre_shot_x = round(shot_origin_x + run2_off_x, 2)
                ci_ball_pre_shot_y = round(shot_origin_y + run2_off_y, 2)
            else:
                ci_ball_pre_shot_x = ci_ball_turn_exit_x
                ci_ball_pre_shot_y = ci_ball_turn_exit_y

            if abs(ci_ball_strike_x - ci_ball_pre_shot_x) < 0.05 and abs(ci_ball_strike_y - ci_ball_pre_shot_y) < 0.05:
                ci_ball_pre_shot_x = round(ci_ball_strike_x - (_sfx if abs(_sfx) > 0.1 else 1.0) * 0.5, 2)
                ci_ball_pre_shot_y = round(ci_ball_strike_y - _sfy * 0.5, 2)

            approach_segments = [
                {
                    "action": "idle",
                    "view": kicker_view,
                    "t_start": 0.0,
                    "t_end": t_short_pass,
                    "x0": kicker_x, "y0": kicker_y, "x1": kicker_x, "y1": kicker_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "z_index": _ball_z_for_player_view(kicker_view, kicker_y, kicker_y, "idle"),
                    "visible": True, "bounce_profile": "idle"
                },
                {
                    "action": kicker_action,
                    "view": kicker_view,
                    "t_start": t_short_pass,
                    "t_end": t_short_receive,
                    "x0": kicker_x, "y0": kicker_y, "x1": rec_touch_x, "y1": rec_touch_y,
                    "ground_y_start": kicker_y, "ground_y_end": rec_touch_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(srec_receive_view, kicker_y, rec_touch_y, kicker_action),
                    "visible": True, "bounce_profile": "flat_roll"
                },
                {
                    "action": "receive_r",
                    "view": srec_receive_view,
                    "t_start": t_short_receive,
                    "t_end": t_turn_start,
                    "x0": rec_touch_x, "y0": rec_touch_y, "x1": rec_end_x, "y1": rec_end_y,
                    "ground_y_start": rec_touch_y, "ground_y_end": rec_end_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(srec_receive_view, rec_touch_y, rec_end_y, "receive_r"),
                    "visible": True, "bounce_profile": "flat_roll"
                },
                {
                    "action": turn_action,
                    "view": srec_receive_view,
                    "t_start": t_turn_start,
                    "t_end": t_leg1_start,
                    "x0": srec_x, "y0": srec_y, "x1": srec_x, "y1": srec_y,
                    "ground_y_start": srec_y, "ground_y_end": srec_y,
                    "x0_log": srec_lx, "y0_log": srec_ly,
                    "x1_log": srec_lx, "y1_log": srec_ly,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(dribble1_view, srec_y, srec_y, turn_action),
                    "visible": True, "bounce_profile": "turn"
                },
            ]
            if leg1_dur > 0.0:
                approach_segments.append({
                    "action": "fast_run",
                    "view": dribble1_view,
                    "t_start": t_leg1_start,
                    "t_end": t_leg1_end,
                    "x0": srec_x, "y0": srec_y, "x1": ci_turn_x, "y1": ci_turn_y,
                    "ground_y_start": srec_y, "ground_y_end": ci_turn_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(dribble1_view, srec_y, ci_turn_y, "fast_run"),
                    "visible": True, "bounce_profile": "flat_dribble"
                })
            if pre_shot_turn_dur > 0.0 and pre_shot_turn_action:
                approach_segments.append({
                    "action": pre_shot_turn_action,
                    "view": dribble1_view,
                    "t_start": t_pre_shot_turn_start,
                    "t_end": t_cut_turn_end,
                    "x0": ci_turn_x, "y0": ci_turn_y, "x1": ci_turn_x, "y1": ci_turn_y,
                    "ground_y_start": ci_turn_y, "ground_y_end": ci_turn_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(dribble2_view, ci_turn_y, ci_turn_y, pre_shot_turn_action),
                    "visible": True, "bounce_profile": "turn"
                })
            if leg2_dur > 0.0:
                approach_segments.append({
                    "action": "fast_run",
                    "view": dribble2_view,
                    "t_start": t_cut_turn_end,
                    "t_end": t_dribble_end,
                    "x0": ci_turn_x, "y0": ci_turn_y, "x1": shot_origin_x, "y1": shot_origin_y,
                    "ground_y_start": ci_turn_y, "ground_y_end": shot_origin_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(dribble2_view, ci_turn_y, shot_origin_y, "fast_run"),
                    "visible": True, "bounce_profile": "flat_dribble"
                })
            approach_segments.append({
                "action": shot_action,
                "view": shot_view,
                "t_start": t_shot_start,
                "t_end": t_shot_contact,
                "x0": ci_ball_pre_shot_x, "y0": ci_ball_pre_shot_y, "x1": ci_ball_strike_x, "y1": ci_ball_strike_y,
                "ground_y_start": ci_ball_pre_shot_y, "ground_y_end": ci_ball_strike_y,
                "x_offset": 0.0, "y_offset": 0.0,
                "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                "z_index": _ball_z_for_player_view(shot_view, shot_origin_y, shot_origin_y + ci_dy_plant + ci_dy_follow, shot_action),
                "visible": True, "bounce_profile": "flat_roll"
            })
        elif is_edge_layoff:
            approach_segments = [
                {
                    "action": "idle",
                    "view": kicker_view,
                    "t_start": 0.0,
                    "t_end": t_short_pass,
                    "x0": kicker_x, "y0": kicker_y, "x1": kicker_x, "y1": kicker_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "visible": True, "bounce_profile": "idle"
                },
                {
                    "action": kicker_action,
                    "view": kicker_view,
                    "t_start": t_short_pass,
                    "t_end": t_short_receive,
                    "x0": kicker_x, "y0": kicker_y, "x1": srec_x, "y1": srec_y,
                    "ground_y_start": kicker_y, "ground_y_end": srec_y,
                    "x0_log": corner_lx, "y0_log": corner_ly,
                    "x1_log": srec_lx, "y1_log": srec_ly,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "visible": True, "bounce_profile": "flat_roll"
                },
                {
                    "action": "receive_r",
                    "view": srec_receive_view,
                    "t_start": t_short_receive,
                    "t_end": t_receive_end,
                    "x0": srec_x, "y0": srec_y, "x1": srec_x, "y1": srec_y,
                    "ground_y_start": srec_y, "ground_y_end": srec_y,
                    "x0_log": srec_lx, "y0_log": srec_ly,
                    "x1_log": srec_lx, "y1_log": srec_ly,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "visible": True, "bounce_profile": "idle"
                },
                {
                    "action": turn_action,
                    "view": srec_receive_view,
                    "t_start": t_receive_end,
                    "t_end": t_layoff_pass_start,
                    "x0": srec_x, "y0": srec_y, "x1": srec_pass_x, "y1": srec_pass_y,
                    "ground_y_start": srec_y, "ground_y_end": srec_pass_y,
                    "x0_log": srec_lx, "y0_log": srec_ly,
                    "x1_log": srec_pass_lx, "y1_log": srec_pass_ly,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "visible": True, "bounce_profile": "turn"
                },
                {
                    "action": layoff_pass_action,
                    "view": srec_receive_view,
                    "t_start": t_layoff_pass_start,
                    "t_end": t_shot_contact,
                    "x0": srec_pass_x, "y0": srec_pass_y, "x1": edge_x, "y1": edge_y,
                    "ground_y_start": srec_pass_y, "ground_y_end": edge_y,
                    "x0_log": srec_pass_lx, "y0_log": srec_pass_ly,
                    "x1_log": edge_lx, "y1_log": edge_ly,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "visible": True, "bounce_profile": "flat_roll"
                }
            ]
        else:  # is_short_cross
            # SSOT Geschwindigkeits-Synchronisation & HUB_RUN Plant-Stride für short_cross:
            # 1) Während fast_run laufen Spieler-Root und Ball-Basis exakt synchron (gleiche Strecke, 0 Lag!).
            # 2) Während der 20-Frame chip_r Ausholphase (HUB_RUN) macht der Spieler seinen natürlichen
            #    Ein-Schritt-Anlauf (plant_step_px) in die Flankenposition (srec_strike_root_x/y), während
            #    der Ball vor ihm her exakt auf den Zwischen-Anchor (srec_cross_x, srec_cross_y) rollt!
            srec_cross_x = round(float(srec_cross_x), 2)
            srec_cross_y = round(float(srec_cross_y), 2)
            p_sc_cross = get_player_scale(srec_cross_y, bg_ctx)
            dx_chip, dy_chip = get_action_contact_screen_offset(
                action_id=cross_action,
                view_id=cross_dribble_view,
                p_scale=p_sc_cross,
                actions_dir=actions_dir,
            )
            srec_strike_root_x = round(srec_cross_x - dx_chip, 2)
            srec_strike_root_y = round(srec_cross_y, 2)

            strike_dx = srec_strike_root_x - srec_x
            strike_dy = srec_strike_root_y - srec_y
            dist_strike_root = math.hypot(strike_dx, strike_dy)
            if dist_strike_root > 1.0:
                dir_cx = strike_dx / dist_strike_root
                dir_cy = strike_dy / dist_strike_root
            else:
                raw_dist = max(1.0, math.hypot(srec_cross_x - srec_x, srec_cross_y - srec_y))
                dir_cx = (srec_cross_x - srec_x) / raw_dist
                dir_cy = (srec_cross_y - srec_y) / raw_dist

            if dist_strike_root > 6.0:
                min_plant = max(12.0, round(38.0 * p_sc_cross, 2))
                plant_step_px = round(min(32.0, max(min_plant, dist_strike_root * 0.16), dist_strike_root * 0.35), 2)
            else:
                plant_step_px = 0.0

            dx_plant = round(dir_cx * plant_step_px, 2)
            dy_plant = round(dir_cy * plant_step_px, 2)
            srec_run_end_x = round(srec_strike_root_x - dx_plant, 2)
            srec_run_end_y = round(srec_strike_root_y - dy_plant, 2)

            follow_step_px = round(min(12.0, plant_step_px * 0.35), 2)
            dx_follow = round(dir_cx * follow_step_px, 2)
            dy_follow = round(dir_cy * follow_step_px, 2)

            fr_raw_x, fr_raw_y = get_action_view_offset(
                actions_dir / "locomotion" / "fast_run.json",
                cross_dribble_view,
                action_id="fast_run",
            )
            p_sc_run_end = get_player_scale(srec_run_end_y, bg_ctx)
            ball_run_end_x = round(srec_run_end_x + fr_raw_x * p_sc_run_end, 2)
            ball_run_end_y = round(srec_run_end_y + fr_raw_y * p_sc_run_end, 2)

            approach_segments = [
                {
                    "action": "idle",
                    "view": kicker_view,
                    "t_start": 0.0,
                    "t_end": t_short_pass,
                    "x0": kicker_x, "y0": kicker_y, "x1": kicker_x, "y1": kicker_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "z_index": _ball_z_for_player_view(kicker_view, kicker_y, kicker_y, "idle"),
                    "visible": True, "bounce_profile": "idle"
                },
                {
                    "action": kicker_action,
                    "view": kicker_view,
                    "t_start": t_short_pass,
                    "t_end": t_short_receive,
                    "x0": kicker_x, "y0": kicker_y, "x1": rec_touch_x, "y1": rec_touch_y,
                    "ground_y_start": kicker_y, "ground_y_end": rec_touch_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(srec_receive_view, kicker_y, rec_touch_y, kicker_action),
                    "visible": True, "bounce_profile": "flat_roll"
                },
                {
                    "action": "receive_r",
                    "view": srec_receive_view,
                    "t_start": t_short_receive,
                    "t_end": t_receive_end,
                    "x0": rec_touch_x, "y0": rec_touch_y, "x1": rec_end_x, "y1": rec_end_y,
                    "ground_y_start": rec_touch_y, "ground_y_end": rec_end_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(srec_receive_view, rec_touch_y, rec_end_y, "receive_r"),
                    "visible": True, "bounce_profile": "flat_roll"
                },
                {
                    "action": turn_action,
                    "view": srec_receive_view,
                    "t_start": t_turn_start,
                    "t_end": t_turn_end,
                    "x0": srec_x, "y0": srec_y, "x1": srec_x, "y1": srec_y,
                    "ground_y_start": srec_y, "ground_y_end": srec_y,
                    "x0_log": srec_lx, "y0_log": srec_ly,
                    "x1_log": srec_lx, "y1_log": srec_ly,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(cross_dribble_view, srec_y, srec_y, turn_action),
                    "visible": True, "bounce_profile": "turn"
                },
                {
                    "action": "fast_run",
                    "view": cross_dribble_view,
                    "t_start": t_cross_start,
                    "t_end": t_cross_kick,
                    "x0": srec_x, "y0": srec_y, "x1": srec_run_end_x, "y1": srec_run_end_y,
                    "ground_y_start": srec_y, "ground_y_end": srec_run_end_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(cross_dribble_view, srec_y, srec_run_end_y, "fast_run"),
                    "visible": True, "bounce_profile": "flat_dribble"
                },
                {
                    "action": cross_action,
                    "view": cross_dribble_view,
                    "t_start": t_cross_kick,
                    "t_end": t_chip_contact,
                    "x0": ball_run_end_x, "y0": ball_run_end_y, "x1": srec_cross_x, "y1": srec_cross_y,
                    "ground_y_start": ball_run_end_y, "ground_y_end": srec_cross_y,
                    "x_offset": 0.0, "y_offset": 0.0,
                    "start_z_px": 0.0, "end_z_px": 0.0, "zenith_px": 0.0,
                    "z_index": _ball_z_for_player_view(cross_dribble_view, srec_run_end_y, srec_cross_y, cross_action),
                    "visible": True, "bounce_profile": "flat_roll"
                },
                {
                    "action": cross_action,
                    "view": cross_dribble_view,
                    "t_start": t_chip_contact,
                    "t_end": t_header_contact,
                    "x0": srec_cross_x, "y0": srec_cross_y,
                    "x1": header_contact_x, "y1": px_target_y,
                    "ground_y_start": srec_cross_y, "ground_y_end": px_target_y,
                    "x0_log": srec_cross_lx, "y0_log": srec_cross_ly,
                    "x1_log": header_lx, "y1_log": header_ly,
                    "start_z_px": 0.0,
                    "end_z_px": abs(dy_contact), "visible": True, "bounce_profile": "flank_arc", "zenith_px": 260.0
                }
            ]
    elif has_relay:
        approach_segments = [
            {
                "action": "idle",
                "view": kicker_view,
                "t_start": 0.0,
                "t_end": t_kick,
                "x0": kicker_x,
                "y0": kicker_y,
                "x1": kicker_x,
                "y1": kicker_y,
                "x_offset": 0.0,
                "y_offset": 0.0,
                "visible": True,
                "bounce_profile": "idle",
            },
            {
                "action": kicker_action,
                "view": kicker_view,
                "t_start": t_kick,
                "t_end": t_relay_contact,
                "x0": kicker_x,
                "y0": kicker_y,
                "x1": relay_contact_x,
                "y1": relay_px_y,
                "ground_y_start": kicker_y,
                "ground_y_end": relay_px_y,
                "x0_log": corner_lx,
                "y0_log": corner_ly,
                "x1_log": relay_lx,
                "y1_log": relay_ly,
                "start_z_px": 0.0,
                "end_z_px": relay_start_z_px,
                "visible": True,
                "bounce_profile": "flank_arc",
                "zenith_px": 220.0,
            },
            {
                "action": relay_action,
                "view": relay_view,
                "t_start": t_relay_contact,
                "t_end": t_header_contact,
                "x0": relay_contact_x,
                "y0": relay_px_y,
                "x1": header_contact_x,
                "y1": px_target_y,
                "ground_y_start": relay_px_y,
                "ground_y_end": px_target_y,
                "x0_log": relay_lx,
                "y0_log": relay_ly,
                "x1_log": header_lx,
                "y1_log": header_ly,
                "start_z_px": relay_start_z_px,
                "end_z_px": abs(dy_contact),
                "visible": True,
                "bounce_profile": "flank_arc",
                "zenith_px": max(0.0, relay_zenith_px),
            },
        ]
    else:
        approach_segments = [
            {
                "action": "idle",
                "view": kicker_view,
                "t_start": 0.0,
                "t_end": t_kick,
                "x0": kicker_x,
                "y0": kicker_y,
                "x1": kicker_x,
                "y1": kicker_y,
                "x_offset": 0.0,
                "y_offset": 0.0,
                "visible": True,
                "bounce_profile": "idle"
            },
            {
                "action": kicker_action,
                "view": kicker_view,
                "t_start": t_kick,
                "t_end": t_header_contact,
                "x0": kicker_x,
                "y0": kicker_y,
                "x1": header_contact_x,
                "y1": px_target_y,
                "ground_y_start": kicker_y,
                "ground_y_end": px_target_y,
                "x0_log": corner_lx,
                "y0_log": corner_ly,
                "x1_log": header_lx,
                "y1_log": header_ly,
                "end_z_px": abs(dy_contact),
                "visible": True,
                "bounce_profile": "flank_arc",
                "zenith_px": 260.0
            }
        ]

    # ── GK Anchor & Placement ─────────────────────────────────────────────────
    if hasattr(pitch, "goal_targets") and pitch.goal_targets:
        gt = pitch.goal_targets
        lp = gt.get("left_post_goalline") or gt.get("left_down") or gt.get("left_low", {})
        rp = gt.get("right_post_goalline") or gt.get("right_down") or gt.get("right_low", {})
        if "x" in lp and "x" in rp:
            gk_base_x = (float(lp["x"]) + float(rp["x"])) / 2.0
            gk_base_y = (float(lp["y"]) + float(rp["y"])) / 2.0
        else:
            gk_lx = (52.5 if is_away_goal else -52.5) if not is_front else -52.5
            gk_base_x, gk_base_y = pitch.logical_to_screen(gk_lx, 0.0)
    else:
        gk_lx = (52.5 if is_away_goal else -52.5) if not is_front else -52.5
        gk_base_x, gk_base_y = pitch.logical_to_screen(gk_lx, 0.0)

    goal_mid_x = gk_base_x
    goal_mid_y = gk_base_y

    # ── Shot Context & Ball Physics ───────────────────────────────────────────
    target_side = bt.get("target_side", "left" if "left" in target_lower else ("right" if "right" in target_lower else "middle"))
    shot_context = {
        "t_cross_kick": t_second_delivery if is_short_corner else t_kick,
        "cross_flight_dur": corner_flight_dur,
        "goal_mid_x": goal_mid_x if is_front else gk_base_x,
        "t_kick": t_shot_contact if (is_cut_inside or is_edge_layoff) else t_header_contact,
        "flight_duration": finish_flight_dur,
        "target_side": target_side,
        "is_high": bt["is_high"],
        "is_corner": bt["is_corner"],
        "total_duration": total_duration,
        "is_front": is_front,
        "gk_fake_side_step": getattr(playbook, "gk_fake_side_step", True),
        "gk_speculate_side": getattr(playbook, "gk_speculate_side", "auto"),
        "force_correct": True,
        "is_away": is_away_goal,
        "is_cross": True if (not is_short_corner or is_short_cross) else False,
        "gk_goal_delay": float(_corner_timing.get("gk_goal_delay_sec", 0.15)),
        "gk_view": gk_view,
        "gk_base_x": gk_base_x,
        "gk_base_y": gk_base_y,
        "ball_tx": bt["ball_tx"],
        "ball_ty": bt["ball_ty"],
        "ball_tx_low": bt.get("ball_tx_low", bt["ball_tx"]),
        "ball_ty_low": bt.get("ball_ty_low", bt["ball_ty"]),
        "is_foreground_shot": bt.get("is_foreground_shot", False),
        "ball_sx": ci_ball_strike_x if is_cut_inside else (edge_x if is_edge_layoff else header_contact_x),
        "ball_sy": ci_ball_strike_y if is_cut_inside else (edge_y if is_edge_layoff else header_contact_y),
        "ball_sy_ground": ci_ball_strike_y if is_cut_inside else (edge_y if is_edge_layoff else px_target_y),
        "zenith_meters": 0.0 if (is_cut_inside or is_edge_layoff) else 0.5,
        "lateral_offset_logical": 0.0,
        "apex_p": 0.5,
        "spin_degrees": 720.0,
        "approach_segments": approach_segments,
        "playbook_type": "corner",
        "gk_behavior": getattr(playbook, "gk_behavior", "stay_on_line"),
        "block_direction": block_dir,
        "has_followup": has_followup,
        "followup_actor": followup_actor,
        "followup_action": followup_action,
        "followup_target": followup_target_str if (block_dir == "ins_feld" and has_followup) else "",
        "f_ball_tx": f_ball_tx if (block_dir == "ins_feld" and has_followup) else bt["ball_tx"],
        "f_ball_ty": f_ball_ty if (block_dir == "ins_feld" and has_followup) else bt["ball_ty"],
        "f_ball_ty_low": f_ball_ty_low if (block_dir == "ins_feld" and has_followup) else bt.get("ball_ty_low", bt["ball_ty"]),
        "followup_flight_duration": followup_flight_dur,
        "rebound_anchor": rebound_anchor_screen if rebound_anchor_screen is not None else rebound_anchor,
        "rebound_target_height_z": rebound_target_height_z if (block_dir == "ins_feld" and has_followup) else None,
        "rebound_cfg": _corner_rebound,
        "t_rebound_contact": t_rebound_contact if not playbook.is_goal else (t_goal + 0.75),
    }

    # ── Goalkeeper Entity ─────────────────────────────────────────────────────
    gk_entity, ball_impact = resolve_goalkeeper(playbook, shot_context, pitch, bg_ctx)
    if not playbook.is_goal and block_dir == "ins_feld" and has_followup:
        from pipeline.resolvers.gk_resolver import sanitize_gk_entity_timeline
        gk_entity = sanitize_gk_entity_timeline(gk_entity, total_duration)
    if gk_entity:
        tl["entities"].append(gk_entity)

    ball_props = resolve_shot_physics(playbook, shot_context, ball_impact, bg_ctx, pitch=pitch, fps=fps)
    if ball_props and "approach_segments" in shot_context:
        ball_props[0]["approach_segments"] = shot_context["approach_segments"]
    tl["approach_segments"] = approach_segments
    tl["props"].extend(ball_props)

    # ── Kicker Entity (At Corner Flag via SSOT get_shooter_placement) ─────────
    kicker_id = playbook.cast.kicker
    kicker_placement = get_shooter_placement(
        shooter_action_id=kicker_action,
        shooter_view=kicker_view,
        ball_screen_x=kicker_x,
        ball_screen_y=kicker_y,
        foot_px=kicker_x,
        foot_py=kicker_y,
        bg_ctx=bg_ctx
    )

    kick_dur = get_action_duration(kicker_action, 1.5)
    is_standing_fk = str(kicker_action or "").lower() in ("free_kick_r", "free_kick_l")
    if is_standing_fk:
        # Standing free_kick_r/l performs windup -> contact internally in sprite space:
        # keep root locked at (s_arr_x, s_arr_y) so contact_anchor hits (kicker_x, kicker_y)
        # with 0 px offset at exact contact_frame (t_kick).
        kicker_spawn_x = round(float(kicker_placement["s_arr_x"]), 2)
        kicker_spawn_y = round(float(kicker_placement["s_arr_y"]), 2)
        kicker_route_x = 0.0
        kicker_route_y = 0.0
        kicker_scale = round(float(kicker_placement["p_scale"]), 4)
    else:
        kicker_spawn_x = kicker_placement["s_off_x"]
        kicker_spawn_y = kicker_placement["s_off_y"]
        kicker_route_x = kicker_placement["shooter_route_x"]
        kicker_route_y = kicker_placement["shooter_route_y"]
        kicker_scale = get_player_scale(kicker_spawn_y, bg_ctx)

    if is_short_corner:
        kicker_post_view = kicker_view
    else:
        from pipeline.resolvers.open_play.primitives import resolve_face_the_ball_view

        kicker_post_x = float(kicker_spawn_x) + float(kicker_route_x)
        kicker_post_y = float(kicker_spawn_y) + float(kicker_route_y)
        kicker_post_view = resolve_face_the_ball_view(
            player_pos=(kicker_post_x, kicker_post_y),
            ball_pos=(float(px_target_x), float(px_target_y)),
            camera_view=view_id,
            fallback_view=kicker_view,
        )

    kicker_actions = [
        {
            "action_id": kicker_action,
            "view": kicker_view,
            "duration_sec": kick_dur,
            "events": [{"event_id": "kick_contact", "frame": kicker_placement["shooter_contact_f"]}],
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": kick_dur, "x": kicker_route_x, "y": kicker_route_y}
            ]
        },
        {
            "action_id": "idle",
            "view": kicker_post_view,
            "duration_sec": max(1.0, total_duration - kick_dur),
            "loop_allowed": True
        }
    ]

    from pipeline.playbook_helpers import resolve_team_kit
    _atk_kit_id = resolve_team_kit(playbook, "attacking")
    _def_kit_id = resolve_team_kit(playbook, "defending")

    tl["entities"].append({
        "entity_id": "player_kicker",
        "entity_type": "player",
        "player_id": kicker_id,
        "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
        "kit_id": _atk_kit_id,
        "view": kicker_view,
        "spawn_offset": {"x": kicker_spawn_x, "y": kicker_spawn_y},
        "scale_mul": kicker_scale,
        "t_offset": 0.0,
        "use_projection_scale": True,
        "z_index": Z_SHOOTER if is_front else round((1500.0 if float(kicker_spawn_y) < min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0]) else 3200.0) + float(kicker_spawn_y) * 0.1, 2),
        "actions": kicker_actions
    })

    if is_short_corner:
        srec_scale = get_player_scale(srec_y, bg_ctx)
        if is_cut_inside:
            dx_leg1 = round(ci_turn_x - srec_x, 2)
            dy_leg1 = round(ci_turn_y - srec_y, 2)
            dx_leg2 = round(shot_origin_x - ci_turn_x, 2)
            dy_leg2 = round(shot_origin_y - ci_turn_y, 2)

            srec_actions = [
                {
                    "action_id": "idle",
                    "view": srec_receive_view,
                    "duration_sec": t_short_receive,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": t_short_receive, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": "receive_r",
                    "view": srec_receive_view,
                    "duration_sec": receive_dur,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": receive_dur, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": turn_action,
                    "view": srec_receive_view,
                    **(
                        {"start_frame": turn_start_frame}
                        if turn_action.startswith("turn_to_run")
                        else {}
                    ),
                    "duration_sec": turn_dur,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": turn_dur, "x": 0.0, "y": 0.0}
                    ]
                },
            ]
            if leg1_dur > 0.0:
                srec_actions.append({
                    "action_id": "fast_run",
                    "view": dribble1_view,
                    "duration_sec": leg1_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": leg1_dur, "x": dx_leg1, "y": dy_leg1}
                    ]
                })
            if pre_shot_turn_dur > 0.0 and pre_shot_turn_action:
                srec_actions.append({
                    "action_id": pre_shot_turn_action,
                    "view": dribble1_view,
                    "start_frame": pre_shot_turn_start_frame,
                    "duration_sec": pre_shot_turn_dur,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": pre_shot_turn_dur, "x": 0.0, "y": 0.0}
                    ]
                })
            if leg2_dur > 0.0:
                srec_actions.append({
                    "action_id": "fast_run",
                    "view": dribble2_view,
                    "duration_sec": leg2_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": leg2_dur, "x": dx_leg2, "y": dy_leg2}
                    ]
                })
            srec_actions.append({
                "action_id": shot_action,
                "view": shot_view,
                "duration_sec": shot_dur,
                "events": [{"event_id": "kick_contact", "frame": int(shot_contact_offset * fps)}],
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": shot_contact_offset, "x": ci_dx_plant, "y": ci_dy_plant},
                    {"t": shot_dur, "x": round(ci_dx_plant + ci_dx_follow, 2), "y": round(ci_dy_plant + ci_dy_follow, 2), "ease": "ease_out"}
                ]
            })
            t_post_shot = round(t_shot_start + shot_dur, 3)
            post_shot_remain = max(1.0, round(total_duration - t_post_shot, 2))
            if playbook.is_goal:
                srec_actions.append({
                    "action_id": "raise_arms",
                    "view": shot_view,
                    "duration_sec": post_shot_remain,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": post_shot_remain, "x": 0.0, "y": 0.0}
                    ]
                })
            else:
                srec_actions.append({
                    "action_id": "idle",
                    "view": shot_view,
                    "duration_sec": post_shot_remain,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": post_shot_remain, "x": 0.0, "y": 0.0}
                    ]
                })
        elif is_edge_layoff:
            dx_pass = round(srec_pass_x - srec_x, 2)
            dy_pass = round(srec_pass_y - srec_y, 2)
            srec_actions = [
                {
                    "action_id": "idle",
                    "view": srec_receive_view,
                    "duration_sec": t_short_receive,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": t_short_receive, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": "receive_r",
                    "view": srec_receive_view,
                    "duration_sec": receive_dur,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": receive_dur, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": turn_action,
                    "view": srec_receive_view,
                    "duration_sec": turn_dur,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": turn_dur, "x": dx_pass, "y": dy_pass}
                    ]
                },
                {
                    "action_id": layoff_pass_action,
                    "view": layoff_pass_view,
                    "duration_sec": layoff_pass_dur,
                    "events": [{"event_id": "kick_contact", "frame": int(layoff_contact_offset * fps)}],
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": layoff_pass_dur, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": "idle",
                    "view": layoff_pass_view,
                    "duration_sec": max(1.0, round(total_duration - (t_layoff_pass_start + layoff_pass_dur), 2)),
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": max(1.0, round(total_duration - (t_layoff_pass_start + layoff_pass_dur), 2)), "x": 0.0, "y": 0.0}
                    ]
                }
            ]
        else:  # is_short_cross
            dx_cross = round(srec_run_end_x - srec_x, 2)
            dy_cross = round(srec_run_end_y - srec_y, 2)
            srec_actions = [
                {
                    "action_id": "idle",
                    "view": srec_receive_view,
                    "duration_sec": t_short_receive,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": t_short_receive, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": "receive_r",
                    "view": srec_receive_view,
                    "duration_sec": receive_dur,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": receive_dur, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": turn_action,
                    "view": srec_receive_view,
                    **(
                        {"start_frame": turn_start_frame}
                        if turn_action.startswith("turn_to_run")
                        else {}
                    ),
                    "duration_sec": turn_dur,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": turn_dur, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": "fast_run",
                    "view": cross_dribble_view,
                    "duration_sec": cross_dribble_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": cross_dribble_dur, "x": dx_cross, "y": dy_cross}
                    ]
                },
                {
                    "action_id": cross_action,
                    "view": cross_dribble_view,
                    "duration_sec": cross_act_dur,
                    "events": [{"event_id": "kick_contact", "frame": int(cross_contact_offset * fps)}],
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": cross_contact_offset, "x": dx_plant, "y": dy_plant},
                        {"t": cross_act_dur, "x": round(dx_plant + dx_follow, 2), "y": round(dy_plant + dy_follow, 2), "ease": "ease_out"}
                    ]
                },
                {
                    "action_id": "idle",
                    "view": cross_dribble_view,
                    "duration_sec": max(1.0, round(total_duration - (t_cross_kick + cross_act_dur), 2)),
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": max(1.0, round(total_duration - (t_cross_kick + cross_act_dur), 2)), "x": 0.0, "y": 0.0}
                    ]
                }
            ]
        tl["entities"].append({
            "entity_id": "player_short_receiver",
            "entity_type": "player",
            "player_id": short_rec_id,
            "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
            "kit_id": _atk_kit_id,
            "view": srec_view,
            "spawn_offset": {"x": srec_start_x, "y": srec_start_y},
            "scale_mul": srec_scale,
            "t_offset": 0.0,
            "use_projection_scale": True,
            "z_index": Z_SHOOTER if is_front else round((1500.0 if float(srec_y) < min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0]) else 3200.0) + float(srec_y) * 0.1, 2),
            "actions": srec_actions
        })

    # ── Receiver / Striker Entity (In Box via SSOT get_shooter_placement) ────
    # Bei short_cut_inside gibt es keinen zentralen Abnehmer im Strafraum — der Kurzpass-Empfänger ist alleiniger Schütze!
    dur_turn_180 = get_action_duration("fast_turn_180", 0.6) if is_scissor else 0.0

    striker_actions = []
    if is_cut_inside:
        pass
    elif is_edge_layoff:
        # Shooter lft aus dem Rckraum ein  startet exakt bei t_second_delivery!
        sh_run_dur = round(max(0.20, t_shot_contact - t_second_delivery), 3)
        dx_sh = round(edge_x - sh_start_x, 2)
        dy_sh = round(edge_y - sh_start_y, 2)

        # 1. Idle vor dem Pass (Kein Frhstart!)
        striker_actions.append({
            "action_id": "idle",
            "view": shooter_view,
            "duration_sec": t_second_delivery,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": t_second_delivery, "x": 0.0, "y": 0.0}
            ]
        })
        # 2. Fast run zur 16m-Kante
        striker_actions.append({
            "action_id": "fast_run",
            "view": shooter_view,
            "duration_sec": sh_run_dur,
            "loop_allowed": True,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": sh_run_dur, "x": dx_sh, "y": dy_sh}
            ]
        })
        # 3. Direktabnahme (bleibt exakt vor Ort an der 16m-Kante)
        striker_actions.append({
            "action_id": shot_action,
            "view": shooter_view,
            "duration_sec": shot_dur,
            "events": [{"event_id": "kick_contact", "frame": int(shot_contact_offset * fps)}],
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": shot_dur, "x": 0.0, "y": 0.0}
            ]
        })
        # 4. Jubel / Nach-Aktion vor Ort
        t_post_sh = round(t_second_delivery + sh_run_dur + shot_dur, 3)
        rem_dur = max(1.0, round(total_duration - t_post_sh, 2))
        if playbook.is_goal:
            striker_actions.append({
                "action_id": "raise_arms",
                "view": shooter_view,
                "duration_sec": rem_dur,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": rem_dur, "x": 0.0, "y": 0.0}
                ]
            })
        else:
            striker_actions.append({
                "action_id": "idle",
                "view": shooter_view,
                "duration_sec": rem_dur,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": rem_dur, "x": 0.0, "y": 0.0}
                ]
            })
    elif is_short_cross:
        # Stürmer startet bei striker_spawn_x/y, wartet in idle bis t_second_delivery, sprintet dann zum Flankenball!
        st_run_dur = round(max(0.20, (t_finish_start - dur_turn_180) - t_second_delivery), 3) if is_scissor else round(max(0.20, t_finish_start - t_second_delivery), 3)
        dx_st = round(striker_arr_x - striker_spawn_x, 2)
        dy_st = round(striker_arr_y - striker_spawn_y, 2)

        # 1. Idle während Kurzpass & Dribbling (Kein Frühstart!)
        striker_actions.append({
            "action_id": "idle",
            "view": striker_view,
            "duration_sec": t_second_delivery,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": t_second_delivery, "x": 0.0, "y": 0.0}
            ]
        })
        st_sprint_view = resolve_actor_view_from_vectors(
            (striker_spawn_x, striker_spawn_y),
            (striker_arr_x, striker_arr_y),
            camera_view=view_id,
            fallback_view=striker_view,
            use_eight_way=True,
        ) if math.hypot(dx_st, dy_st) >= 15.0 else striker_view
        # 2. Fast run zum Flanken-Abnehmer-Spot
        striker_actions.append({
            "action_id": "fast_run",
            "view": st_sprint_view,
            "duration_sec": st_run_dur,
            "loop_allowed": True,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": st_run_dur, "x": dx_st, "y": dy_st}
            ]
        })
        # 2b. 180° Turn vor dem Scissor Kick falls Direktverwertung
        if is_scissor:
            striker_actions.append({
                "action_id": "fast_turn_180",
                "view": striker_view,
                "duration_sec": dur_turn_180,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_turn_180, "x": 0.0, "y": 0.0}
                ]
            })
        # 3. Flanken-Abschluss (Kopfball / Volley / Scissor) exakt am Abnehmer-Spot
        striker_actions.append({
            "action_id": finish_action,
            "view": finish_view_active,
            "duration_sec": finish_dur,
            "events": [{"event_id": "kick_contact", "frame": int(finish_contact_offset * fps)}],
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": finish_dur, "x": 0.0, "y": 0.0}
            ]
        })
        # 4. Jubel vor Ort am Kopfball-Punkt (kein Durch-den-Strafraum-Gleiten!)
        rem_dur = max(1.0, round(total_duration - (t_second_delivery + st_run_dur + (dur_turn_180 if is_scissor else 0.0) + finish_dur), 2))
        post_view = striker_view if is_scissor else finish_view_active
        if playbook.is_goal:
            striker_actions.append({
                "action_id": "raise_arms",
                "view": post_view,
                "duration_sec": rem_dur,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": rem_dur, "x": 0.0, "y": 0.0}
                ]
            })
        else:
            striker_actions.append({
                "action_id": "idle",
                "view": post_view,
                "duration_sec": rem_dur,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": rem_dur, "x": 0.0, "y": 0.0}
                ]
            })
    else:
        # Bei Scissor-Kick fügt insert_hub_bridges_into_timeline vor fast_turn_180 (HUB_RUN)
        # automatisch bind_idle_to_run ein -> Dauer vorab von t_idle_dur abziehen!
        dur_bind_to_run = get_action_duration("bind_idle_to_run", 0.267) if is_scissor else 0.0
        t_idle_dur = max(0.0, t_finish_start - dur_turn_180 - dur_bind_to_run)

        # 1. Stand on spot in idle before 180° turn / kick contact
        if t_idle_dur > 0.01:
            striker_actions.append({
                "action_id": "idle",
                "view": striker_view,
                "duration_sec": t_idle_dur,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": t_idle_dur, "x": 0.0, "y": 0.0}
                ]
            })

        # 2. 180° Turn before scissor kick
        if is_scissor:
            striker_actions.append({
                "action_id": "fast_turn_180",
                "view": striker_view,
                "duration_sec": dur_turn_180,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_turn_180, "x": 0.0, "y": 0.0}
                ]
            })

        # 3. Scissor Kick (CAM_front) / Finish action on spot
        striker_actions.append({
            "action_id": finish_action,
            "view": finish_view_active,
            "duration_sec": finish_dur,
            "events": [{"event_id": "kick_contact", "frame": int(finish_contact_offset * fps)}],
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": finish_dur, "x": 0.0, "y": 0.0}
            ]
        })

        # 4. Action after finish: Goal celebration OR Follow-Up Rebound OR Idle
        if playbook.is_goal:
            run_dir = -1.0 if corner_side == "left" else 1.0
        
            if is_front:
                from pipeline.playbook_helpers import calculate_sideline_target_x
                if is_away_goal:
                    run_dir = -run_dir
                s_target_x = calculate_sideline_target_x(bg_ctx, run_dir, px_target_y, padding=60.0)
                total_target_x = round(s_target_x - striker_arr_x, 2)
                total_target_y = 0.0
                turn_view = striker_view if is_scissor else finish_view_active
                if turn_view == "CAM_back":
                    turn_action = "turn_to_run_l" if (total_target_x < 0) else "turn_to_run_r"
                else:
                    turn_action = "turn_to_run_r" if (total_target_x < 0) else "turn_to_run_l"
                from pipeline.resolvers.open_play_steps import compute_relative_turn_view
                run_view = compute_relative_turn_view(turn_view, turn_action)
            else:
                _, s_target_y = pitch.logical_to_screen(header_lx, 33.0)
                total_target_x = 0.0
                total_target_y = round(s_target_y - px_target_y, 2)
                turn_view = striker_view if is_scissor else finish_view_active
                turn_action = "turn_to_run_l" if turn_view == "CAM_side_left" else "turn_to_run_r"
                from pipeline.resolvers.open_play_steps import compute_relative_turn_view
                run_view = compute_relative_turn_view(turn_view, turn_action)
        
            turn_dur = get_action_duration(turn_action, 0.7)
            turn_move_dur = max(0.0, turn_dur - 1.0)
        
            run_speed = get_player_speed("celebration", bg_ctx)
            screen_dist = math.hypot(total_target_x, total_target_y)
            total_move_dur = screen_dist / run_speed if run_speed > 0 else 2.0
        
            if is_front:
                # Front View: Natürliches, sportliches Jubellauftempo (~122.5 px/s statt 280 px/s Rocket Sprint)
                # Aufteilung: Turn führt bereits weich in den Lauf (35px), Fast Run (2.0s) überbrückt die restlichen 245px
                run_dur_actual = 2.0
                turn_target_x = round(run_dir * 35.0, 2)
                turn_target_y = 0.0
                target_x = round(run_dir * 245.0, 2)
                target_y = 0.0
                t_turn_start_move = round(turn_dur * 0.5, 3)
            else:
                # Side View: Berechnet über move_scale und physical run_speed
                max_run_dur = 1.0
                run_dur_actual = min(max_run_dur, round(max(0.1, total_move_dur - turn_move_dur), 2))
                move_scale = (turn_move_dur + run_dur_actual) / total_move_dur if total_move_dur > 0 else 1.0
                eff_target_x = total_target_x * move_scale
                eff_target_y = total_target_y * move_scale
                ratio = turn_move_dur / (turn_move_dur + run_dur_actual) if (turn_move_dur + run_dur_actual) > 0 else 0.0
                turn_target_x = round(eff_target_x * ratio, 2)
                turn_target_y = round(eff_target_y * ratio, 2)
                target_x = round(eff_target_x - turn_target_x, 2)
                target_y = round(eff_target_y - turn_target_y, 2)
                t_turn_start_move = round(max(0.0, turn_dur - turn_move_dur), 3)

            raise_arms_dur = 1.5
            striker_actions.extend([
                { "action_id": turn_action, "duration_sec": turn_dur, "view": turn_view,
                  "routes": [
                      {"t": 0.0, "x": 0.0, "y": 0.0},
                      {"t": t_turn_start_move, "x": 0.0, "y": 0.0},
                      {"t": float(turn_dur), "x": float(turn_target_x), "y": float(turn_target_y)}
                  ]
                },
                { "action_id": "fast_run", "duration_sec": run_dur_actual, "loop_allowed": True, "view": run_view,
                  "routes": [
                      {"t": 0.0, "x": 0.0, "y": 0.0},
                      {"t": run_dur_actual, "x": target_x, "y": target_y}
                  ]
                },
                { "action_id": "raise_arms", "duration_sec": raise_arms_dur, "loop_allowed": False, "view": run_view,
                  "routes": [
                      {"t": 0.0, "x": 0.0, "y": 0.0},
                      {"t": float(raise_arms_dur), "x": 0.0, "y": 0.0}
                  ]
                }
            ])
        elif not playbook.is_goal and block_dir == "ins_feld" and has_followup and followup_actor == "striker":
            # Paket H2.5: Echte Laufrichtungs-Perspektive zum Abpraller (kein Seitwärts-Krebsgang in CAM_back!)
            reb_run_view = (
                resolve_actor_view_from_vectors(
                    pos_start=(striker_arr_x, striker_arr_y),
                    pos_end=(target_root_x, target_root_y),
                    camera_view=view_id,
                    coord_system="screen",
                    fallback_view=followup_view,
                    use_eight_way=True,
                )
                if math.hypot(dx, dy) >= 20.0
                else followup_view
            )
            if t_idle_gap > 0.05:
                striker_actions.append({
                    "action_id": "idle",
                    "duration_sec": t_idle_gap,
                    "view": reb_run_view,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_idle_gap, "x": 0.0, "y": 0.0}]
                })
            post_idle = max(0.5, round(total_duration - (t_act_start + f_act_dur), 2))
            striker_actions.extend([
                {
                    "action_id": "fast_run",
                    "duration_sec": sprint_dur,
                    "loop_allowed": True,
                    "view": reb_run_view,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(sprint_dur), "x": float(dx), "y": float(dy)}]
                },
                {
                    "action_id": f_act_id,
                    "duration_sec": f_act_dur,
                    "view": followup_view,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(f_act_dur), "x": 0.0, "y": 0.0}]
                },
                {
                    "action_id": "idle",
                    "duration_sec": post_idle,
                    "view": followup_view,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(post_idle), "x": 0.0, "y": 0.0}]
                }
            ])
        else:
            t_post_idle = max(0.5, round(total_duration - t_finish_end, 2))
            striker_actions.append({
                "action_id": "idle",
                "duration_sec": t_post_idle,
                "view": striker_view if is_scissor else finish_view_active,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_post_idle, "x": 0.0, "y": 0.0}]
            })
    if not is_cut_inside:
        _striker_spawn_pt = (
            {"x": sh_start_x, "y": sh_start_y}
            if is_edge_layoff
            else ({"x": striker_spawn_x, "y": striker_spawn_y} if is_short_cross else {"x": striker_arr_x, "y": striker_arr_y})
        )
        _striker_z_y = float(_striker_spawn_pt["y"])
        tl["entities"].append({
            "entity_id": "player_striker",
            "entity_type": "player",
            "player_id": striker_id,
            "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
            "kit_id": _atk_kit_id,
            "view": striker_view,
            "spawn_offset": _striker_spawn_pt,
            "scale_mul": get_player_scale(_striker_z_y, bg_ctx, player_cfg=striker_cfg),
            "t_offset": 0.0,
            "use_projection_scale": True,
            "z_index": Z_SHOOTER if is_front else round((1500.0 if _striker_z_y < min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0]) else 3200.0) + _striker_z_y * 0.1, 2),
            "actions": striker_actions
        })

    # ── Relay Entity (1. Pfosten Verlängerung -> 2. Pfosten Abschluss) ───────
    if has_relay:
        _r_run_dur = 0.55
        _r_act_start = round(max(0.0, t_relay_contact - relay_contact_offset), 3)
        _r_idle_pre = round(max(0.0, _r_act_start - _r_run_dur), 3)
        _r_spawn_lx = relay_lx + (-2.4 if is_pos_x_goal else 2.4)
        _r_spawn_x, _r_spawn_y = pitch.logical_to_screen(_r_spawn_lx, relay_ly)
        _r_spawn_x = round(_r_spawn_x, 1)
        _r_spawn_y = round(_r_spawn_y, 1)
        _r_dx = round(relay_arr_x - _r_spawn_x, 2)
        _r_dy = round(relay_arr_y - _r_spawn_y, 2)
        _r_run_view = resolve_actor_view_from_vectors(
            pos_start=(_r_spawn_x, _r_spawn_y),
            pos_end=(relay_arr_x, relay_arr_y),
            camera_view=view_id,
            coord_system="screen",
            fallback_view=relay_view,
            use_eight_way=True,
        )
        _r_actions = []
        if _r_idle_pre > 0.01:
            _r_actions.append({
                "action_id": "idle",
                "view": relay_view,
                "duration_sec": _r_idle_pre,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _r_idle_pre, "x": 0.0, "y": 0.0}],
            })
        if _r_act_start > _r_idle_pre + 0.05:
            _r_eff_run = round(_r_act_start - _r_idle_pre, 3)
            _r_actions.append({
                "action_id": "jog" if math.hypot(_r_dx, _r_dy) < 120.0 else "fast_run",
                "view": _r_run_view,
                "duration_sec": _r_eff_run,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _r_eff_run, "x": _r_dx, "y": _r_dy}],
            })
        else:
            _r_spawn_x, _r_spawn_y = relay_arr_x, relay_arr_y
        _r_actions.append({
            "action_id": relay_action,
            "view": relay_view,
            "duration_sec": round(relay_act_dur, 3),
            "loop_allowed": False,
            "events": [{"event_id": "kick_contact", "frame": int(round(relay_contact_offset * fps))}],
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(relay_act_dur, 3), "x": 0.0, "y": 0.0}],
        })
        _r_post_idle = round(max(0.5, total_duration - (_r_act_start + relay_act_dur)), 3)
        _r_actions.append({
            "action_id": "idle",
            "view": relay_view,
            "duration_sec": _r_post_idle,
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _r_post_idle, "x": 0.0, "y": 0.0}],
        })
        tl["entities"].append({
            "entity_id": "player_relay",
            "entity_type": "player",
            "player_id": relay_actor_id,
            "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
            "kit_id": _atk_kit_id,
            "view": relay_view,
            "spawn_offset": {"x": _r_spawn_x, "y": _r_spawn_y},
            "scale_mul": get_player_scale(_r_spawn_y, bg_ctx, player_cfg=load_player_config(relay_actor_id, _cfg_root.parent)),
            "t_offset": 0.0,
            "use_projection_scale": True,
            "z_index": Z_SHOOTER if is_front else round((1500.0 if float(_r_spawn_y) < min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0]) else 3200.0) + float(_r_spawn_y) * 0.1, 2),
            "actions": _r_actions,
        })
        tl.setdefault("world_positions", {})["t_relay_contact"] = round(t_relay_contact, 3)

    # ── Follow-Up Entity (Attacker or Defender running in) ───────────────────
    if not playbook.is_goal and block_dir == "ins_feld" and has_followup and followup_actor != "striker":
        spawn_y = round(float(px_target_y if is_side_view else 855.0), 2)
        if is_side_view:
            spawn_x = round(float(px_target_x), 2)
            dx = round(target_root_x - spawn_x, 2)
            dy = round(target_root_y - spawn_y, 2)
            dist = math.hypot(dx, dy)
        else:
            spawn_x = float(target_root_x)
            dx = 0.0
            dy = round(target_root_y - spawn_y, 2)
            dist = abs(dy)

        role_key = "striker" if followup_actor == "attacker" else "defender"
        run_speed = get_player_speed(role_key, bg_ctx)
        calc_dur = round(dist / max(10.0, run_speed), 3)
        sprint_dur = max(0.45, min(1.30, calc_dur))
        t_sprint_start = round(t_act_start - sprint_dur, 3)

        base_dir = _cfg_root.parent
        if followup_actor == "attacker":
            cand_id = followup_player.strip()
            excluded_players = {p for p in (kicker_id, striker_id, short_rec_id if is_short_corner else None) if p}
            if not cand_id or cand_id in excluded_players:
                if getattr(playbook.cast, "attacker", None) and playbook.cast.attacker not in excluded_players:
                    cand_id = playbook.cast.attacker
            if not cand_id or cand_id in excluded_players:
                f_club = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "werder_bremen")
                club_json_path = base_dir / "config" / "clubs" / f"{f_club}.json"
                try:
                    cdata = json.loads(club_json_path.read_text(encoding="utf-8-sig"))
                    roster_atks = cdata.get("roster", {}).get("attackers", []) + cdata.get("roster", {}).get("field_players", [])
                    for p_atk in roster_atks:
                        if p_atk not in excluded_players:
                            cand_id = p_atk
                            break
                except Exception:
                    pass
            if not cand_id or cand_id in excluded_players:
                cand_id = "default_germany"
            f_club_id = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "werder_bremen")
            f_kit_id = _atk_kit_id
        else:  # defender
            cand_id = followup_player.strip()
            if not cand_id:
                if getattr(playbook.cast, "defenders", None) and len(playbook.cast.defenders) > 0:
                    cand_id = playbook.cast.defenders[0]
            if not cand_id:
                f_club = getattr(playbook, "defending_team", "") or getattr(playbook, "away_team", "portugal")
                club_json_path = base_dir / "config" / "clubs" / f"{f_club}.json"
                try:
                    cdata = json.loads(club_json_path.read_text(encoding="utf-8-sig"))
                    roster_defs = cdata.get("roster", {}).get("defenders", []) + cdata.get("roster", {}).get("field_players", [])
                    if roster_defs:
                        cand_id = roster_defs[0]
                except Exception:
                    pass
            if not cand_id:
                cand_id = "default_germany"
            f_club_id = getattr(playbook, "defending_team", "") or getattr(playbook, "away_team", "portugal")
            f_kit_id = _def_kit_id

        spawn_scale = get_player_scale(spawn_y, bg_ctx)
        f_post_idle = max(0.5, round(total_duration - (t_act_start + f_act_dur), 2))
        ent_reb_run_view = (
            resolve_actor_view_from_vectors(
                pos_start=(spawn_x, spawn_y),
                pos_end=(target_root_x, target_root_y),
                camera_view=view_id,
                coord_system="screen",
                fallback_view=followup_view,
                use_eight_way=True,
            )
            if math.hypot(dx, dy) >= 20.0
            else followup_view
        )
        followup_entity = {
            "entity_id": f"player_{followup_actor}",
            "entity_type": "player",
            "player_id": cand_id,
            "club_id": f_club_id,
            "kit_id": f_kit_id,
            "view": followup_view,
            "spawn_offset": {"x": float(spawn_x), "y": float(spawn_y)},
            "scale_mul": spawn_scale,
            "z_index": 3500.0,
            "use_projection_scale": True,
            "actions": [
                {
                    "action_id": "idle",
                    "duration_sec": max(0.0, t_sprint_start),
                    "view": followup_view,
                    "t_start": 0.0,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(max(0.0, t_sprint_start)), "x": 0.0, "y": 0.0}]
                },
                {
                    "action_id": "fast_run",
                    "duration_sec": sprint_dur,
                    "loop_allowed": True,
                    "view": ent_reb_run_view,
                    "t_start": t_sprint_start,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(sprint_dur), "x": float(dx), "y": float(dy)}]
                },
                {
                    "action_id": f_act_id,
                    "duration_sec": f_act_dur,
                    "view": followup_view,
                    "t_start": t_act_start,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(f_act_dur), "x": 0.0, "y": 0.0}]
                },
                {
                    "action_id": "idle",
                    "duration_sec": f_post_idle,
                    "view": followup_view,
                    "t_start": round(t_act_start + f_act_dur, 3),
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(f_post_idle), "x": 0.0, "y": 0.0}]
                }
            ]
        }
        tl["entities"].append(followup_entity)

    # ── Camera Track & Dynamic Director (SSOT) ──
    def_zoom = float(_corner_cam.get("default_zoom_9_16", 1.70))
    raw_zoom = getattr(playbook, "zoom_strength", None)
    if raw_zoom is not None and float(raw_zoom) > 0.0:
        zoom_strength = float(raw_zoom)
        if abs(zoom_strength - 1.25) < 0.01:
            zoom_strength = def_zoom
    else:
        zoom_strength = def_zoom

    cam_mode = getattr(playbook, "camera_mode", "dynamic").lower()
    tl["camera_mode"] = cam_mode
    is_static = (cam_mode == "static")

    target_str = str(getattr(playbook, "target", "") or "goal_left_corner").lower()
    target_side = "left" if "left" in target_str else ("right" if "right" in target_str else "center")
    target_lower = target_str
    is_high = bt.get("is_high", ("corner" in target_lower or "high" in target_lower or "oben" in target_lower))

    if is_side_view:
        smart_kx, smart_ky = calculate_smart_camera_framing(
            ball_x=kicker_x,
            ball_y=kicker_y,
            target_x=px_target_x,
            target_y=px_target_y,
            shooter_spawn_x=kicker_x,
            shooter_spawn_y=kicker_y,
            zoom=zoom_strength,
            bg_ctx=bg_ctx,
            cam_cfg=_corner_cam,
            aspect_ratio=tl["render"].get("aspect_ratio", "9:16"),
            is_side_view=True
        )
        canvas_w = float(bg_ctx.get("canvas", {}).get("w", 2560.0)) if bg_ctx else 2560.0
        canvas_h = float(bg_ctx.get("canvas", {}).get("h", 1440.0)) if bg_ctx else 1440.0
        kicker_cam_x = round(max(0.0, min(canvas_w, kicker_x - (80.0 if is_away_goal else -80.0))), 2)
        kicker_cam_y = round(max(0.0, min(canvas_h, kicker_y - 80.0)), 2)
        box_cam_x = round(striker_arr_x, 2)
        box_cam_y = round(striker_arr_y - 50.0, 2)
        goal_x_side = 2145.5 if is_away_goal else 413.5
        pan_x_side = 100.0 if is_away_goal else -100.0
        impact_cam_x = round(goal_x_side + pan_x_side, 2)
        impact_cam_y = round(863.5 - 60.0 + (float(_corner_cam.get("target_pan_y_px", -45.0)) if is_high else 0.0), 2)
    else:
        smart_x, smart_y = calculate_smart_camera_framing(
            ball_x=kicker_x,
            ball_y=kicker_y,
            target_x=px_target_x,
            target_y=px_target_y,
            shooter_spawn_x=kicker_x,
            shooter_spawn_y=kicker_y,
            zoom=zoom_strength,
            bg_ctx=bg_ctx,
            cam_cfg=_corner_cam,
            aspect_ratio=tl["render"].get("aspect_ratio", "9:16")
        )
        kicker_cam_x = smart_x
        kicker_cam_y = smart_y
        box_cam_x = round(px_target_x, 2)
        box_cam_y = round(px_target_y - 40.0, 2)

        _gt_cam = getattr(pitch, "goal_targets", {}) or {}
        _gm_cam = _gt_cam.get("goal_middle") or _gt_cam.get("middle") or {}
        if "x" in _gm_cam:
            goal_center_x = float(_gm_cam["x"])
        else:
            _lp_c = _gt_cam.get("left_post_goalline") or {}
            _rp_c = _gt_cam.get("right_post_goalline") or {}
            goal_center_x = (float(_lp_c["x"]) + float(_rp_c["x"])) / 2.0 if ("x" in _lp_c and "x" in _rp_c) else 1258.4
        goal_center_y = float(_corner_cam.get("front_view_center_y", 745.0))
        corner_pan_x = float(_corner_cam.get("corner_pan_x_px", 100.0))
        target_pan_y = float(_corner_cam.get("target_pan_y_px", -45.0))
        if "left" in target_lower or target_side == "left":
            pan_x = -corner_pan_x
        elif "right" in target_lower or target_side == "right":
            pan_x = corner_pan_x
        else:
            pan_x = 0.0

        pan_y = target_pan_y if (is_high or "corner" in target_lower or "high" in target_lower) else (target_pan_y * 0.5)
        impact_cam_x = round(goal_center_x + pan_x, 2)
        impact_cam_y = round(goal_center_y + pan_y, 2)

    impact_hold = float(_corner_cam.get("impact_hold_sec", 0.25))
    impact_zoom = round(zoom_strength + float(_corner_cam.get("impact_zoom_boost", 0.08)), 2)
    t_impact_end = round(t_goal + impact_hold, 2)
    t_celebrate_start = round(t_goal + 0.5, 2)

    if is_static:
        tl["compensate_target_depth"] = False
        tl["camera_track"] = [
            {"t": 0.0, "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "linear"},
            {"t": total_duration, "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "linear"}
        ]
    else:
        tl["compensate_target_depth"] = True
        cw = float(bg_ctx.get("canvas", {}).get("w", 2560.0)) if bg_ctx else 2560.0
        ch = float(bg_ctx.get("canvas", {}).get("h", 1440.0)) if bg_ctx else 1440.0
        if is_short_corner:
            duo_mid_x = (kicker_x + srec_x) / 2.0
            duo_mid_y = (kicker_y + srec_y) / 2.0
            flag_cam_x = max(0.0, min(cw, round(duo_mid_x, 2)))
            flag_cam_y = max(0.0, min(ch, round(duo_mid_y - 30.0, 2)))
        else:
            flag_cam_x = max(0.0, min(cw, kicker_cam_x))
            flag_cam_y = max(0.0, min(ch, kicker_cam_y))

        if is_cut_inside:
            # Weiches Voraus-Mitführen beim Cut-in-Abschluss (35% Richtung Tor, Schütze bleibt im 9:16-Frame)
            _shot_lead_x = max(0.0, min(cw, round(shot_origin_x + 0.35 * (impact_cam_x - shot_origin_x), 2)))
            _shot_lead_y = max(0.0, min(ch, round((shot_origin_y - 40.0) + 0.25 * (impact_cam_y - (shot_origin_y - 40.0)), 2)))
            cam_track = [
                # Phase 1: Fokus auf Kurzpass-Duo an der Eckfahne
                {"t": 0.0, "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                {"t": round(max(0.0, t_short_pass + 0.05), 3), "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                # Phase 2: Mitgehen zum Kurzpass-Empfänger & 180°-Turn
                {"t": round(t_short_receive, 3), "x": max(0.0, min(cw, round(srec_x, 2))), "y": max(0.0, min(ch, round(srec_y - 40.0, 2))), "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                # Phase 3a: Dribbling zum Turn-Anchor & turn_to_run nach innen
                {"t": round(t_cut_turn_end, 3), "x": max(0.0, min(cw, round(ci_turn_x, 2))), "y": max(0.0, min(ch, round(ci_turn_y - 40.0, 2))), "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                # Phase 3b: Cut-Inside-Lauf zum Spot des Abschlusses (mit frühem Lead-in Richtung Tor)
                *(
                    [{"t": round(t_dribble_end, 3), "x": max(0.0, min(cw, round(shot_origin_x, 2))), "y": max(0.0, min(ch, round(shot_origin_y - 40.0, 2))), "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True}]
                    if t_shot_contact > t_dribble_end + 0.1
                    else []
                ),
                {"t": round(t_shot_contact, 3), "x": _shot_lead_x, "y": _shot_lead_y, "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                # Phase 4: Schuss zum Tor / Einschlag
                {"t": round(t_goal, 3), "x": max(0.0, min(cw, impact_cam_x)), "y": max(0.0, min(ch, impact_cam_y)), "zoom": impact_zoom, "ease": "ease_in_out", "pin_camera": True},
                # Impact Hold beim Einschlag
                {"t": t_impact_end, "x": max(0.0, min(cw, impact_cam_x)), "y": max(0.0, min(ch, impact_cam_y)), "zoom": impact_zoom, "ease": "ease_in_out", "pin_camera": True}
            ]
        elif is_edge_layoff:
            cam_track = [
                # Phase 1: Fokus auf Kurzpass-Duo an der Eckfahne
                {"t": 0.0, "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                {"t": round(max(0.0, t_short_pass + 0.05), 3), "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                {"t": round(t_short_receive, 3), "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                # Phase 2: Weicher Kameraschwenk zur 16m-Ablage
                {"t": round(t_second_delivery, 3), "x": max(0.0, min(cw, round((srec_x + edge_x) / 2.0, 2))), "y": max(0.0, min(ch, round((srec_y + edge_y) / 2.0 - 40.0, 2))), "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                {"t": round(t_shot_contact, 3), "x": max(0.0, min(cw, round(edge_x, 2))), "y": max(0.0, min(ch, round(edge_y - 40.0, 2))), "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                # Phase 3: Direktabnahme ins Tor
                {"t": round(t_goal, 3), "x": max(0.0, min(cw, impact_cam_x)), "y": max(0.0, min(ch, impact_cam_y)), "zoom": impact_zoom, "ease": "linear", "pin_camera": True},
                {"t": t_impact_end, "x": max(0.0, min(cw, impact_cam_x)), "y": max(0.0, min(ch, impact_cam_y)), "zoom": impact_zoom, "ease": "ease_in_out", "pin_camera": True}
            ]
        elif is_short_cross:
            cam_track = [
                # Phase 1: Fokus auf Kurzpass-Duo an der Eckfahne
                {"t": 0.0, "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                {"t": round(max(0.0, t_short_pass + 0.05), 3), "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                {"t": round(t_short_receive, 3), "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                # Phase 2: Weicher Schwenk zum Dribbling vor der Flanke
                {"t": round(t_second_delivery, 3), "x": max(0.0, min(cw, round(srec_cross_x, 2))), "y": max(0.0, min(ch, round(srec_cross_y - 40.0, 2))), "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                # Phase 3: Majesttische Gleitfahrt durch den Strafraum zum Abnehmer
                {"t": round(t_header_contact, 3), "x": max(0.0, min(cw, box_cam_x)), "y": max(0.0, min(ch, box_cam_y)), "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                # Phase 4: Tor-Einschlag
                {"t": round(t_goal, 3), "x": max(0.0, min(cw, impact_cam_x)), "y": max(0.0, min(ch, impact_cam_y)), "zoom": impact_zoom, "ease": "linear", "pin_camera": True},
                {"t": t_impact_end, "x": max(0.0, min(cw, impact_cam_x)), "y": max(0.0, min(ch, impact_cam_y)), "zoom": impact_zoom, "ease": "ease_in_out", "pin_camera": True}
            ]
        else:
            cam_track = [
                # Phase 1: Fokus auf Eckfahne & Kicker (bis über den Kontaktpunkt gepinnt)
                {"t": 0.0, "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                {"t": round(max(0.0, t_kick + 0.05), 3), "x": flag_cam_x, "y": flag_cam_y, "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                # Optionaler Zwischen-Keyframe bei 2-Kontakt-Relay (1. Pfosten -> 2. Pfosten)
                *(
                    [{"t": round(t_relay_contact, 3), "x": max(0.0, min(cw, round(relay_px_x, 2))), "y": max(0.0, min(ch, round(relay_px_y - 45.0, 2))), "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True}]
                    if has_relay
                    else []
                ),
                # Phase 2: Dynamischer Schwenk mit der Flanke direkt auf den Striker / Kopfball-Spot
                {"t": round(t_header_contact, 3), "x": max(0.0, min(cw, box_cam_x)), "y": max(0.0, min(ch, box_cam_y)), "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                # Phase 3: Schneller Pan mit dem Kopfball zur Torecke
                {"t": round(t_goal, 3), "x": max(0.0, min(cw, impact_cam_x)), "y": max(0.0, min(ch, impact_cam_y)), "zoom": impact_zoom, "ease": "linear", "pin_camera": True},
                # Impact Hold beim Einschlag
                {"t": t_impact_end, "x": max(0.0, min(cw, impact_cam_x)), "y": max(0.0, min(ch, impact_cam_y)), "zoom": impact_zoom, "ease": "ease_in_out", "pin_camera": True}
            ]
        # Phase 4: Rebound / Follow-Up ODER Striker Jubellauf
        if not playbook.is_goal and block_dir == "ins_feld" and has_followup:
            cam_track.append({
                "t": round(t_act_start, 3),
                "x": reb_x,
                "y": reb_y - 25.0,
                "zoom": zoom_strength + 0.15,
                "ease": "ease_in_out"
            })
            if followup_action != "receive":
                t_f_goal = round(t_rebound_contact + followup_flight_dur, 3)
                cam_track.append({
                    "t": t_f_goal,
                    "x": round((f_ball_tx + reb_x) / 2.0, 2),
                    "y": round((f_ball_ty + reb_y) / 2.0 - 20.0, 2),
                    "zoom": zoom_strength,
                    "ease": "ease_in_out"
                })
                cam_track.append({
                    "t": round(total_duration, 3),
                    "x": f_ball_tx,
                    "y": round(f_ball_ty - 10.0, 2),
                    "zoom": zoom_strength + 0.1,
                    "ease": "linear"
                })
            else:
                cam_track.append({
                    "t": round(total_duration, 3),
                    "x": reb_x,
                    "y": reb_y - 25.0,
                    "zoom": zoom_strength + 0.15,
                    "ease": "linear"
                })
        else:
            cel_offset_y = get_celebration_camera_offset_y(
                zoom=zoom_strength,
                bottom_margin_pct=float(_corner_cam.get("smart_framing_bottom_margin_pct", 0.12)),
                aspect_ratio=tl["render"].get("aspect_ratio", "9:16")
            )
            target_entity = ("player_short_receiver" if is_cut_inside else "player_striker") if playbook.is_goal else "player_gk"
            cam_track.append({
                "t": t_celebrate_start,
                "target_id": target_entity,
                "offset_x": 0.0,
                "offset_y": cel_offset_y,
                "zoom": zoom_strength,
                "ease": "linear",
                "continuous_follow": True
            })
        tl["camera_track"] = cam_track

    tl["render"] = tl.get("render", {})
    tl["render"]["aspect_ratio"] = getattr(playbook, "aspect_ratio", "9:16")
    if getattr(playbook, "aspect_ratio", "9:16") == "16:9":
        tl.pop("camera_track", None)
        tl["compensate_target_depth"] = False

    if playbook.is_goal:
        scoring_team = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "")
        if is_cut_inside:
            scorer_pid = getattr(playbook.cast, "short_receiver", "") or "player_short_receiver"
        else:
            scorer_pid = getattr(playbook.cast, "striker", "") or "player_striker"
        target_gx = 52.5 if (is_side_view and is_away_goal) else -52.5
        finish_type = str(getattr(playbook, "finish_type", "header") or "header").lower()
        if finish_action.startswith("volley_"):
            finish_lbl = "VOLLEY"
        elif finish_action.startswith("scissor_kick_"):
            finish_lbl = "FALLRÜCKZIEHER"
        elif finish_action.startswith("powershot_"):
            finish_lbl = "POWERSHOT"
        elif is_edge_layoff or is_cut_inside:
            finish_lbl = "DIREKTABNAHME"
        elif finish_action == "header" or finish_type == "header":
            finish_lbl = "KOPFBALL"
        else:
            finish_lbl = "DIREKTABNAHME"
        dist_m = round(math.hypot(target_gx - header_lx, 0.0 - header_ly), 1)

        tl["goal_event"] = {
            "is_goal": True,
            "t_goal": round(t_goal, 3),
            "target": getattr(playbook, "target", "goal_middle"),
            "scoring_team": scoring_team or "home",
            "scorer_id": scorer_pid,
            "scoring_player": scorer_pid,
            "distance_m": dist_m,
            "finish_label": finish_lbl,
        }
        tl["render"]["goal_event"] = tl["goal_event"]
    elif is_followup_goal:
        scoring_team = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "")
        if followup_actor == "striker":
            f_scorer_pid = getattr(playbook.cast, "striker", "") or "player_striker"
        else:
            f_scorer_pid = (
                (followup_player or "").strip()
                or getattr(playbook.cast, "attacker", "")
                or getattr(playbook.cast, "striker", "")
                or "player_attacker"
            )
        f_lbl = (
            "KOPFBALL"
            if followup_action == "header"
            else ("ABSTAUBER" if followup_action == "tap_in" else "NACHSCHUSS")
        )
        tl["goal_event"] = {
            "is_goal": True,
            "t_goal": round(t_followup_goal, 3),
            "t_shot": round(t_rebound_contact, 3),
            "target": followup_target_str,
            "scoring_team": scoring_team or "home",
            "scorer_id": f_scorer_pid,
            "scoring_player": f_scorer_pid,
            "distance_m": round(float(f_dist_m), 1),
            "finish_label": f_lbl,
            "is_rebound_goal": True,
        }
        tl["render"]["goal_event"] = tl["goal_event"]

    if getattr(playbook, "defender_matchups", None):
        from pipeline.resolvers.defender_matchup import attach_defender_matchups_to_timeline
        attach_defender_matchups_to_timeline(
            tl, playbook, pitch, view_id=view_id, is_front=is_front,
            is_away_goal=is_away_goal, total_duration=total_duration,
        )

    from pipeline.resolvers.defense_behavior import attach_defense_behavior_to_timeline
    attach_defense_behavior_to_timeline(
        tl, playbook, pitch, view_id=view_id, is_front=is_front,
        is_away_goal=is_away_goal, total_duration=total_duration,
        set_piece_type="corner_short" if is_short_corner else "corner",
        t_kick=float(t_short_receive if is_short_corner else t_kick),
        corner_side=str(getattr(playbook, "corner_side", "") or "").strip().lower() or None,
    )

    if getattr(playbook, "ambient_crowd", "off") != "off":
        from pipeline.resolvers.ambient_actors import inject_ambient_actors
        inject_ambient_actors(tl, playbook, pitch, bg_ctx)
        from pipeline.core.action_hubs import insert_hub_bridges_into_timeline
        return insert_hub_bridges_into_timeline(tl)

    return tl

