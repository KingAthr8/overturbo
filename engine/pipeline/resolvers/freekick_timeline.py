import json
import random
import math
import copy
from pathlib import Path
from typing import Any

from pipeline.core.pitch import Pitch
from pipeline.core.background import resolve_background
from pipeline.playbook_models import FreekickPlaybook
from pipeline.playbook_helpers import (
    init_base_timeline,
    build_wall_entities,
    get_action_duration,
    get_action_timing,
    get_action_contact_screen_offset,
    get_shooter_placement,
    get_camera_preset,
    rotate_cam_view,
    calculate_smart_camera_framing,
    get_celebration_camera_offset_y,
)
from pipeline.core.common import Z_SHOOTER, Z_BALL, Z_WALL
from pipeline.resolvers.gk_resolver import GK_CENTER_X, GK_SPAWN_Y, GK_LANDING_Y, GK_ROUTE_Y
from pipeline.resolvers.gk_resolver import resolve_goalkeeper
from pipeline.resolvers.shot_resolver import resolve_shot_physics
from pipeline.resolvers.shot_helpers import resolve_ball_target, calculate_shot_flight_duration
from pipeline.physics.player_physics import get_player_scale
from pipeline.core.vector_math import resolve_actor_view_from_vectors


from pipeline.resolvers.deadball_wall import (
    compute_wall_geometry,
    compute_wall_jump_timing,
    resolve_cached_wall_players as _resolve_cached_wall_players,
)

def build_freekick_timeline(playbook: FreekickPlaybook, pitch: Pitch, view_id: str, bg_ctx: dict = None) -> dict:
    bg_ctx = bg_ctx or {}
    is_away_goal = False
    if isinstance(playbook.view, list):
        is_away_goal = any("away_goal" in str(v) for v in playbook.view)
    else:
        is_away_goal = "away_goal" in str(playbook.view)
    if not is_away_goal:
        is_away_goal = bool(
            getattr(playbook, "is_away_goal", False)
            or getattr(playbook, "is_away", False)
            or getattr(playbook, "goal_side", "") == "away"
            or getattr(pitch, "goal_side", "") == "away"
            or getattr(pitch, "is_away", False)
            or (bg_ctx and bg_ctx.get("goal_side") == "away")
        )

    is_front = ("front" in view_id or "striker" in view_id or "goal_view" in view_id or "goal_review" in view_id)
    is_side_view = "side" in view_id
    
    direction = 1.0 if (is_side_view and is_away_goal) else -1.0
    goal_x = 52.5 if (is_side_view and is_away_goal) else -52.5

    paths_cfg = bg_ctx.get("paths_cfg", {}) if bg_ctx else {}
    base_dir = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent.parent.parent))
    actions_dir = base_dir / "config" / "actions"

    # ── Freekick-Config (SSOT: config/playbooks/freekick_timing.json) ─────────
    _fk_cfg_path = base_dir / "config" / "playbooks" / "freekick_timing.json"
    try:
        _fk_cfg = json.loads(_fk_cfg_path.read_text(encoding="utf-8-sig"))
    except Exception:
        _fk_cfg = {}
    _fk_timing  = _fk_cfg.get("timing", {})
    _fk_gk      = _fk_cfg.get("gk_positioning", {})
    _fk_wall    = _fk_cfg.get("wall", {})
    _fk_shot    = _fk_cfg.get("shot", {})
    _fk_proj    = _fk_cfg.get("projection_override", {})
    _fk_dcal    = _fk_cfg.get("distance_calibration", {})

    _ball_cfg_path = base_dir / "config" / "engine" / "ball_and_shots.json"
    try:
        _ball_cfg = json.loads(_ball_cfg_path.read_text(encoding="utf-8-sig"))
        trajectories_cfg = _ball_cfg.get("trajectories", {})
        traj_key = getattr(playbook, "ball_trajectory", "curveshoot")
        if traj_key == "chip" and "chip" not in trajectories_cfg:
            traj_key = "lob"
        traj_data = trajectories_cfg.get(traj_key, trajectories_cfg.get("curveshoot", {}))
    except Exception:
        traj_key = "curveshoot"
        traj_data = {}
        
    t_flight = float(traj_data.get("flight_duration", 1.3))
    fps = float(traj_data.get("fps", 30.0))
    _zenith_from_cfg = traj_data.get("zenith_meters", None)
    zenith_meters = float(_zenith_from_cfg) if _zenith_from_cfg is not None else 2.2
    lat_offset = float(traj_data.get("curve_magnitude", 95.0)) if traj_key == "curveshoot" else 0.0
    apex_p = float(traj_data.get("apex_p", 0.5))
    spin = float(traj_data.get("spin_degrees", 1080.0))

    shooter_id = playbook.cast.shooter
    strong_foot = "right"
    players_dir = Path(paths_cfg.get("players_dir", base_dir / "config" / "players"))
    shooter_cfg_file = players_dir / f"{shooter_id}.json"
    if not shooter_cfg_file.exists():
        matches = list(players_dir.glob(f"*/{shooter_id}.json"))
        if matches:
            shooter_cfg_file = matches[0]
    if shooter_cfg_file.exists():
        try:
            with open(shooter_cfg_file, "r", encoding="utf-8-sig") as f:
                p_data = json.load(f)
                strong_foot = p_data.get("preferred_foot", p_data.get("strong_foot", "right")).lower()
        except Exception:
            pass

    goal_y = 0.0
    
    click_x = float(getattr(playbook, "click_x", 1280.0))
    click_y = float(getattr(playbook, "click_y", 880.0))
    spot_pos = getattr(playbook, "spot_pos", None)
    if spot_pos is not None:
        try:
            if isinstance(spot_pos, dict):
                x0 = float(spot_pos["x"])
                y0 = float(spot_pos["y"])
            else:
                x0 = float(spot_pos[0])
                y0 = float(spot_pos[1])
            x0 = max(-52.5, min(52.5, x0))
            y0 = max(-34.0, min(34.0, y0))
            if is_front and is_away_goal and x0 > 0.0:
                x0 = -x0
                y0 = -y0
            click_x, click_y = pitch.logical_to_screen(x0, y0)
        except (IndexError, KeyError, TypeError, ValueError):
            spot_pos = None

    if spot_pos is None:
        if getattr(playbook, "ball_start", None) is not None:
            try:
                click_x = float(playbook.ball_start[0])
                click_y = float(playbook.ball_start[1])
            except (IndexError, TypeError, ValueError):
                pass
        
        if is_front:
            x0, y0 = pitch.screen_to_logical(click_x, click_y)
        else:
            # In side_view: If click_y is on the side_view pitch band (Y >= 650.0), it is a direct side_view screen click
            if click_y >= 650.0:
                x0, y0 = pitch.screen_to_logical(click_x, click_y)
            else:
                # Legacy front_view coordinates (e.g. click_y < 940) converted using SSOT front_view pitch
                pitch_cfg_path = base_dir / "config" / "pitch_anchors.json"
                try:
                    with open(pitch_cfg_path, "r", encoding="utf-8") as f:
                        _pa = json.load(f)
                    pitch_front = Pitch({
                        "view_id": "front_view",
                        "original_view_id": "front_view",
                        "anchors": _pa["front_view"]["anchors"],
                        "canvas": _pa["front_view"]["canvas"],
                        "goal_side": "home"
                    })
                    x0, y0 = pitch_front.screen_to_logical(click_x, click_y)
                    if is_away_goal:
                        x0 = -x0
                except Exception:
                    x0, y0 = (28.5, 0.0) if is_away_goal else (-28.5, 0.0)
    # Clamp to valid pitch boundaries
    x0 = max(-52.5, min(52.5, x0))
    y0 = max(-34.0, min(34.0, y0))
    
    # ── Metrische Distanz zur Goalline-Mitte per 3D-Homographie (SSOT) ──
    real_dx_m = abs(x0 - goal_x)
    real_dy_m = abs(y0 - 0.0)
    real_dist_m = math.hypot(real_dx_m, real_dy_m)
    dist_m = max(5.0, real_dist_m)
    dist_x = dist_m
    dist = dist_m
    t_flight = calculate_shot_flight_duration(dist_m, traj_data, fallback_duration=t_flight)
    
    if _zenith_from_cfg is None:
        _zf = _fk_dcal.get("zenith_factor", 0.10)
        _zmin = _fk_dcal.get("zenith_min", 0.8)
        _zmax = _fk_dcal.get("zenith_max", 4.5)
        zenith_meters = round(max(_zmin, min(_zmax, dist_m * _zf)), 2)
    
    target_lower = playbook.target.lower()
    _tgt_y_off = _fk_shot.get("target_y_logical_offset", 3.5)
    _jitter_x  = _fk_shot.get("target_jitter_x", 0.5)
    _jitter_y  = _fk_shot.get("target_jitter_y", 0.3)
    _shot_seed = getattr(playbook, "shared_shot_seed", None) or f"{shooter_id}:{round(x0, 2)}:{round(y0, 2)}:{target_lower}"
    _fk_rng = random.Random(str(_shot_seed))
    rx = round(_fk_rng.uniform(-_jitter_x, _jitter_x), 2)
    ry = round(_fk_rng.uniform(-_jitter_y, _jitter_y), 2)
    
    xt = goal_x
    if is_side_view and is_away_goal:
        yt = (goal_y + _tgt_y_off if "left" in target_lower else (goal_y - _tgt_y_off if "right" in target_lower else goal_y)) + ry
    else:
        yt = (goal_y - _tgt_y_off if "left" in target_lower else (goal_y + _tgt_y_off if "right" in target_lower else goal_y)) + ry

    raw_shooter_foot = str(getattr(playbook, "shooter_foot", getattr(playbook, "shooting_foot", "auto"))).lower()
    if raw_shooter_foot in ["left", "l"]:
        shooter_foot = "left"
    elif raw_shooter_foot in ["right", "r"]:
        shooter_foot = "right"
    else:
        shooter_foot = "left" if strong_foot == "left" else "right"

    explicit_action = getattr(playbook, "shooter_action", None)
    if explicit_action:
        shooter_action_id = explicit_action
    else:
        is_left = (shooter_foot == "left")
        shooter_action_id = "free_kick_l" if is_left else "free_kick_r"


    # Asset availability check: Falls der Spieler die Action nicht gerendert hat, Fallback auf verfügbare Kick-Action
    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir
    from pipeline.playbook_helpers import resolve_team_kit

    club_id = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "werder_bremen")
    kit_id = resolve_team_kit(playbook, "attacking")
    _fk_face_mode = normalize_face_mode(getattr(playbook, "face_mode", None) or (bg_ctx or {}).get("face_mode"))
    _fk_actions_root = resolve_actions_output_dir(base_dir, face_mode=_fk_face_mode)
    player_asset_dir = _fk_actions_root / club_id / kit_id / shooter_id / shooter_action_id
    if not player_asset_dir.exists():
        mirrored = shooter_action_id.replace("_r", "_l") if "_r" in shooter_action_id else shooter_action_id.replace("_l", "_r")
        if (_fk_actions_root / club_id / kit_id / shooter_id / mirrored).exists():
            shooter_action_id = mirrored
        else:
            fallback_fk = "free_kick_l" if shooter_foot == "left" else "free_kick_r"
            if (_fk_actions_root / club_id / kit_id / shooter_id / fallback_fk).exists():
                shooter_action_id = fallback_fk
            elif (_fk_actions_root / club_id / kit_id / shooter_id / "free_kick_r").exists():
                shooter_action_id = "free_kick_r"

    free_kick_dur = get_action_duration(shooter_action_id, 1.533)
    
    if hasattr(pitch, "goal_targets") and pitch.goal_targets:
        lp = pitch.goal_targets.get("left_post_goalline") or pitch.goal_targets.get("left_down") or pitch.goal_targets.get("left_low", {})
        rp = pitch.goal_targets.get("right_post_goalline") or pitch.goal_targets.get("right_down") or pitch.goal_targets.get("right_low", {})
        if "y" in lp and "y" in rp:
            Y_GOAL_LINE = (float(lp["y"]) + float(rp["y"])) / 2.0
        else:
            Y_GOAL_LINE = _fk_proj.get("y_goal_line", 766.0)
    else:
        Y_GOAL_LINE = _fk_proj.get("y_goal_line", 766.0)
        
    Y_BOTTOM    = _fk_proj.get("y_bottom",    1440.0)
    SCALE_MIN   = _fk_proj.get("scale_min",   0.5)
    SCALE_MAX   = _fk_proj.get("scale_max",   1.0)

    # Ball und Schütze dynamisch per Homographie aus (x0, y0) platzieren
    ball_sx, ball_sy = pitch.logical_to_screen(x0, y0)
    
    shooter_lx = x0 - 1.2 * direction
    shooter_ly = y0
    foot_px, foot_py = pitch.logical_to_screen(shooter_lx, shooter_ly)
        
    # Calculate dynamic spawn offset for shooter based on pitch depth axis
    offset_logical_px = _fk_shot.get("spawn_y_offset_px", 50.0)
    p0 = pitch.logical_to_screen(0, 0)
    p1 = pitch.logical_to_screen(0, 1)
    dy_vec_x = p1[0] - p0[0]
    dy_vec_y = p1[1] - p0[1]
    
    # Normalize
    dy_len = math.hypot(dy_vec_x, dy_vec_y)
    if dy_len > 0:
        dy_vec_x /= dy_len
        dy_vec_y /= dy_len
    else:
        dy_vec_x, dy_vec_y = 0.0, 1.0

    p0_x = pitch.logical_to_screen(0, 0)
    p1_x = pitch.logical_to_screen(-1, 0)
    dx_vec_x = p1_x[0] - p0_x[0]
    dx_vec_y = p1_x[1] - p0_x[1]
    dx_len = math.hypot(dx_vec_x, dx_vec_y)
    if dx_len > 0:
        dx_vec_x /= dx_len
        dx_vec_y /= dx_len
    else:
        dx_vec_x, dx_vec_y = 0.0, 1.0

    spawn_y_off = 0.0
    spawn_x_off = 0.0

    # ── Zone- & Winkel-Erkennung für Blickrichtungen (SSOT) ──────────────────
    # User-Vorgabe:
    # Verlängerte 16er-Linie (Tiefe <= 16.5m ab Torlinie) als Trennlinie:
    # Nur in den Zonen links und rechts NEBEN dem 16er (real_dx_m <= 16.5m und |y0| > 20.16m)
    # wird die side_CAM für Mauer und Schütze aktiviert.
    # Weiter draußen im Feld (vor dem 16er, real_dx_m > 16.5m) bleibt immer die
    # Standard Front- bzw. Back-CAM aktiv (Schütze CAM_back, Mauer CAM_front).
    side_max_depth = float(_fk_wall.get("side_cam_max_distance_depth_m", 16.5))
    side_min_lateral = float(_fk_wall.get("side_cam_min_lateral_m", 20.16))
    diag_min_lateral = float(_fk_wall.get("diag_cam_min_lateral_m", 9.5))
    diag_min_angle_deg = float(_fk_wall.get("diag_cam_min_angle_deg", 20.0))
    side_wall_far_y = float(_fk_wall.get("side_view_wall_far_y_m", -5.0))
    side_shooter_diag_depth = float(_fk_wall.get("side_view_shooter_diag_max_depth_m", 20.0))
    side_shooter_diag_tilt = float(_fk_wall.get("side_view_shooter_diag_min_tilt_deg", 15.0))

    shot_angle_deg = math.degrees(math.atan2(abs(y0), max(0.1, real_dx_m)))
    is_wide_fk = is_front and (real_dx_m <= side_max_depth) and (abs(y0) > side_min_lateral)
    is_diag_fk = is_front and (not is_wide_fk) and (
        abs(y0) > diag_min_lateral or shot_angle_deg >= diag_min_angle_deg
    )

    if is_side_view:
        goal_sx, goal_sy = pitch.logical_to_screen(goal_x, 0.0)
        scr_shot_tilt_deg = math.degrees(
            math.atan2(abs(goal_sy - ball_sy), max(1.0, abs(goal_sx - ball_sx)))
        )
        is_side_diag_shooter = (
            (real_dx_m <= side_shooter_diag_depth and abs(y0) > diag_min_lateral)
            or scr_shot_tilt_deg >= side_shooter_diag_tilt
        )
        if is_side_diag_shooter:
            if y0 > 0.0:
                shooter_view = "CAM_back_left" if not is_away_goal else "CAM_back_right"
            else:
                shooter_view = "CAM_front_left" if not is_away_goal else "CAM_front_right"
        else:
            shooter_view = "CAM_side_left" if not is_away_goal else "CAM_side_right"

        # Side view wall orientation: wall always faces the kicker (never shows backs toward kicker).
        # Home goal (left, kicker on right): CAM_front_right; Away goal (right, kicker on left): CAM_front_left.
        wall_view = "CAM_front_right" if not is_away_goal else "CAM_front_left"

        gk_view = "CAM_side_right" if not is_away_goal else "CAM_side_left"
    elif is_wide_fk:
        if ball_sx < 1280.0:
            shooter_view = "CAM_side_right"
            wall_view    = "CAM_side_left"
        else:
            shooter_view = "CAM_side_left"
            wall_view    = "CAM_side_right"
        gk_view = "CAM_front"
    elif is_diag_fk:
        if ball_sx < 1280.0:
            shooter_view = "CAM_back_right"
            wall_view    = "CAM_front_left"
        else:
            shooter_view = "CAM_back_left"
            wall_view    = "CAM_front_right"
        gk_view = "CAM_front"
    else:
        # Zentral oder vor dem 16er im Feld: Standard Front / Back CAM
        shooter_view = "CAM_back"
        wall_view    = "CAM_front"
        gk_view      = "CAM_front"

    # ── Delivery Type (Direktschuss vs. Freistoß-Flanke vs. Layoff) ──────────
    delivery_type = getattr(playbook, "delivery_type", "direct_shot")
    is_cross = (delivery_type == "cross")
    is_layoff = (delivery_type in ("layoff", "indirect", "indirect_shot"))

    orig_ball_sx = ball_sx
    orig_ball_sy = ball_sy

    from pipeline.playbook_helpers import get_shooter_placement
    if is_layoff:
        layoff_cfg = _fk_cfg.get("layoff", {})
        ball_roll_dur = float(layoff_cfg.get("ball_roll_dur_sec", 0.45))
        layoff_dir = getattr(playbook, "layoff_direction", "right") or "right"
        custom_off_x = getattr(playbook, "layoff_offset_x", None)
        custom_off_y = getattr(playbook, "layoff_offset_y", None)
        base_off_x = float(custom_off_x if custom_off_x is not None else layoff_cfg.get("offset_x_px", 110.0))
        base_off_y = float(custom_off_y if custom_off_y is not None else layoff_cfg.get("offset_y_px", -15.0))

        # Enforce direction: left is negative X offset, right is positive X offset
        if layoff_dir == "left":
            off_x_px = -abs(base_off_x)
        else:
            off_x_px = abs(base_off_x)
        off_y_px = base_off_y
        passer_runout_dur = float(layoff_cfg.get("passer_runout_dur_sec", 0.60))

        p_scale_initial = get_player_scale(orig_ball_sy, bg_ctx)

        if not is_side_view:
            # 1:1 screen pixel parity with UI Director Panel preview canvas
            dx_layoff = off_x_px
            dy_layoff = off_y_px
        else:
            if is_away_goal:
                dx_layoff = -off_y_px * 0.5
                dy_layoff = -off_x_px * p_scale_initial
            else:
                dx_layoff = off_y_px * 0.5
                dy_layoff = off_x_px * p_scale_initial

        shot_ball_sx = round(orig_ball_sx + dx_layoff, 2)
        shot_ball_sy = round(orig_ball_sy + dy_layoff, 2)

        shot_x0, shot_y0 = pitch.screen_to_logical(shot_ball_sx, shot_ball_sy)
        shot_foot_lx = shot_x0 - 1.2 * direction
        shot_foot_ly = shot_y0
        shot_foot_px, shot_foot_py = pitch.logical_to_screen(shot_foot_lx, shot_foot_ly)

        # Recompute distance to goal from the shot spot
        real_dx_m = abs(shot_x0 - goal_x)
        real_dy_m = abs(shot_y0 - 0.0)
        real_dist_m = math.hypot(real_dx_m, real_dy_m)
        dist_m = max(5.0, real_dist_m)
        dist_x = dist_m
        dist = dist_m
        t_flight = calculate_shot_flight_duration(dist_m, traj_data, fallback_duration=t_flight)
        if _zenith_from_cfg is None:
            _zf = _fk_dcal.get("zenith_factor", 0.10)
            _zmin = _fk_dcal.get("zenith_min", 0.8)
            _zmax = _fk_dcal.get("zenith_max", 4.5)
            zenith_meters = round(max(_zmin, min(_zmax, dist_m * _zf)), 2)

        placement = get_shooter_placement(
            shooter_action_id=shooter_action_id,
            shooter_view=shooter_view,
            ball_screen_x=shot_ball_sx,
            ball_screen_y=shot_ball_sy,
            foot_px=shot_foot_px,
            foot_py=shot_foot_py,
            bg_ctx=bg_ctx,
            spawn_y_offset=spawn_y_off,
            spawn_x_offset=spawn_x_off
        )
    else:
        shot_ball_sx = ball_sx
        shot_ball_sy = ball_sy
        shot_x0 = x0
        shot_y0 = y0
        placement = get_shooter_placement(
            shooter_action_id=shooter_action_id,
            shooter_view=shooter_view,
            ball_screen_x=ball_sx,
            ball_screen_y=ball_sy,
            foot_px=foot_px,
            foot_py=foot_py,
            bg_ctx=bg_ctx,
            spawn_y_offset=spawn_y_off,
            spawn_x_offset=spawn_x_off
        )
    
    shooter_contact_f = placement["shooter_contact_f"]
    
    shooter_idle_pre = _fk_timing.get("shooter_idle_pre_sec", 2.5)
    if getattr(playbook, "tts_enabled", False):
        shooter_idle_pre += _fk_timing.get("tts_extra_idle_sec", 3.0)

    if is_layoff:
        passer_view = resolve_actor_view_from_vectors(
            pos_start=(orig_ball_sx, orig_ball_sy),
            pos_end=(shot_ball_sx, shot_ball_sy),
            camera_view=bg_ctx.get("view_id", "front_view"),
            fallback_view="CAM_side_right" if dx_layoff >= 0 else "CAM_side_left"
        )
        pass_action_id = "pass_r" if dx_layoff >= 0 else "pass_l"
        pass_contact_offset, pass_dur = get_action_timing(pass_action_id, 0.233, 1.033)
        passer_idle_pre = _fk_timing.get("shooter_idle_pre_sec", 1.0)
        if getattr(playbook, "tts_enabled", False):
            passer_idle_pre += _fk_timing.get("tts_extra_idle_sec", 3.0)
        # Passer stands directly next to ball (NO approach run):
        t_layoff = round(passer_idle_pre + pass_contact_offset, 3)
        t_kick = round(t_layoff + ball_roll_dur, 3)
    else:
        t_layoff = None
        t_kick = placement["t_kick"] + shooter_idle_pre
    p_scale = placement["p_scale"]
    s_off_x = placement["s_off_x"]
    s_off_y = placement["s_off_y"]
    shooter_route_x = placement["shooter_route_x"]
    shooter_route_y = placement["shooter_route_y"]
    
    _post_tail = _fk_timing.get("post_goal_tail_sec", 0.5)

    if is_cross:
        # ── Cross Delivery Target in Box via 3D Homography (SSOT) ─────────────
        target_dict = getattr(playbook, "cross_target", None) or getattr(playbook, "freekick_cross_anchor_target", None) or getattr(playbook, "corner_anchor_target", None)
        if target_dict:
            ct = target_dict
            if "x" in ct and "y" in ct:
                tx = float(ct["x"])
                ty = float(ct["y"])
                if abs(tx) <= 60.0 and abs(ty) <= 40.0:
                    if is_front and is_away_goal and tx > 0.0:
                        header_lx, header_ly = -tx, -ty
                    else:
                        header_lx, header_ly = tx, ty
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
                header_lx = 41.5 if (is_side_view and is_away_goal) else -41.5
                header_ly = 0.0
        else:
            # Standard: 11m-Punkt (-41.5m im front_view/home_side, +41.5m im away_side)
            header_lx = 41.5 if (is_side_view and is_away_goal) else -41.5
            header_ly = 0.0

        px_target_x, px_target_y = pitch.logical_to_screen(header_lx, header_ly)
        cross_flight_dur = 1.3
        t_header_contact = t_kick + cross_flight_dur

        # ── Optionales 2-Kontakt-Relay (1. Pfosten -> 2. Pfosten) über Shared-Helper ──
        from pipeline.resolvers.deadball_relay import resolve_deadball_relay_touch
        _raw_fk_relay = getattr(playbook, "relay", None)
        has_fk_relay = _raw_fk_relay is not None
        fk_relay_info: Dict[str, Any] = {}
        if has_fk_relay:
            _fk_def_near_ly = math.copysign(4.2, y0) if abs(y0) > 0.1 else -4.2
            _fk_st_view_pre = ("CAM_side_right" if is_away_goal else "CAM_side_left") if is_side_view else rotate_cam_view("CAM_back", view_id)
            fk_relay_info = resolve_deadball_relay_touch(
                _raw_fk_relay,
                playbook=playbook,
                pitch=pitch,
                bg_ctx=bg_ctx,
                view_id=view_id,
                is_front=is_front,
                is_away_goal=is_away_goal,
                kicker_lx=x0,
                kicker_ly=y0,
                header_lx=header_lx,
                header_ly=header_ly,
                px_target_x=px_target_x,
                px_target_y=px_target_y,
                striker_view=_fk_st_view_pre,
                t_kick=t_kick,
                fps=fps,
                get_action_timing=get_action_timing,
                actions_dir=actions_dir,
                project_root=base_dir,
                default_near_post_ly=_fk_def_near_ly,
            )
            t_header_contact = fk_relay_info["t_header_contact"]
            cross_flight_dur = round(fk_relay_info["relay_flight_dur"] + fk_relay_info["relay_to_striker_dur"], 3)

        raw_finish = getattr(playbook, "finish_type", "header").lower()
        raw_foot = str(getattr(playbook, "striker_foot", "right")).lower()
        is_left_foot = raw_foot in ["left", "l"]
        if raw_finish == "volley":
            finish_action = "volley_l" if is_left_foot else "volley_r"
        elif raw_finish == "power":
            finish_action = "powershot_l" if is_left_foot else "powershot_r"
        elif raw_finish in ["scissor_kick", "scissor", "overhead_kick", "bicycle_kick"]:
            finish_action = "scissor_kick_l" if is_left_foot else "scissor_kick_r"
        else:
            finish_action = "header"

        finish_contact_offset, finish_dur = get_action_timing(finish_action, 1.0, 2.3333)
        if finish_action == "header":
            # SSOT wie corner_timeline.py: Header-Sprung-Scheitel liegt 2 Frames vor contact_frame
            finish_contact_offset = round(max(0.10, finish_contact_offset - (2.0 / fps)), 3)
        from pipeline.physics.player_physics import load_player_config
        striker_id = getattr(playbook.cast, "striker", None) if hasattr(playbook, "cast") and playbook.cast else None
        striker_cfg = load_player_config(striker_id, base_dir) if striker_id else None
        striker_scale = get_player_scale(px_target_y, bg_ctx, player_cfg=striker_cfg)

        striker_view = ("CAM_side_right" if is_away_goal else "CAM_side_left") if is_side_view else rotate_cam_view("CAM_back", view_id)
        is_scissor = finish_action in ["scissor_kick_l", "scissor_kick_r"]
        finish_view_active = "CAM_front" if (is_scissor and is_front) else striker_view
        dx_contact, dy_contact = get_action_contact_screen_offset(
            action_id=finish_action,
            view_id=finish_view_active,
            p_scale=striker_scale,
            actions_dir=actions_dir
        )
        if finish_action in ("volley_l", "volley_r"):
            min_volley_z = (48.0 if is_front else 22.0) * max(0.45, float(striker_scale))
            dy_contact = min(float(dy_contact), -min_volley_z)
        # SSOT: Der gesetzte Flanken-Anchor (px_target_x, px_target_y) ist die
        # exakte Ball-Treffposition. Der Ball fliegt exakt zum Anchor!
        header_contact_x = px_target_x
        header_contact_y = px_target_y + dy_contact
        striker_arr_x = round(px_target_x - dx_contact, 1)
        striker_arr_y = round(px_target_y, 1)

        finish_flight_dur = 0.60
        t_goal = round(t_header_contact + finish_flight_dur, 3)
        t_celebrate_start_pre = round(t_goal + _post_tail, 2)
        _turn_dur = get_action_duration("fast_turn_180", 0.7)
        _run_dur = get_action_duration("fast_run", 3.0)
        total_duration = round(t_celebrate_start_pre + _turn_dur + _run_dur, 2)
        if getattr(playbook, "tts_enabled", False):
            total_duration = round(total_duration + _fk_timing.get("tts_duration_extra_sec", 4.0), 2)
    else:
        t_goal = t_kick + t_flight
        t_celebrate_start_pre = round(t_goal + _post_tail, 2)
        _turn_dur = get_action_duration("fast_turn_180", 0.7)
        _run_dur = get_action_duration("fast_run", 3.0)
        total_duration = round(t_celebrate_start_pre + _turn_dur + _run_dur, 2)
        if getattr(playbook, "tts_enabled", False):
            total_duration = round(total_duration + _fk_timing.get("tts_duration_extra_sec", 4.0), 2)

    # ── Mauer-Größe bestimmen ────────────────────────────────────────────────
    real_dist_m = dist
    _wall_counts = sorted(_fk_wall.get("count_by_distance_m", [
        {"max_m": 22.0, "count": 5}, {"max_m": 28.0, "count": 4},
        {"max_m": 35.0, "count": 3}, {"max_m": 45.0, "count": 2},
        {"max_m": 99.0, "count": 1}
    ]), key=lambda e: e["max_m"])
    dist_wall_count = next((e["count"] for e in _wall_counts if real_dist_m < e["max_m"]), 1)

    if is_cross:
        # Bei Flanken steht in der Regel nur eine kleine Mauer (1-3 Spieler)
        if hasattr(playbook.cast, "wall") and playbook.cast.wall:
            num_wall = min(3, max(1, len(playbook.cast.wall)))
        else:
            num_wall = 2
    else:
        if hasattr(playbook.cast, "wall") and playbook.cast.wall:
            num_wall = len(playbook.cast.wall)
        else:
            num_wall = dist_wall_count

    dynamic_wall_cast = playbook.cast.wall[:num_wall] if hasattr(playbook.cast, "wall") and playbook.cast.wall else []
    wall_world_positions: list[tuple[float, float]] = []

    if is_side_view:
        # ── 3D Logical Homography Wall Placement (side_view bleibt unberuehrt) ─
        near_post_y = -3.66 if y0 < 0 else 3.66
        goal_x_log = 52.5 if is_away_goal else -52.5

        dx = goal_x_log - x0
        dy = near_post_y - y0
        L = math.hypot(dx, dy)
        ux = dx / L if L > 0 else direction
        uy = dy / L if L > 0 else 0.0

        wx_center_m = x0 + 9.15 * ux
        wy_center_m = y0 + 9.15 * uy

        nx, ny = -uy, ux
        if ny < 0:
            nx, ny = -nx, -ny

        wxc, wyc = pitch.logical_to_screen(wx_center_m, wy_center_m)
        p_dir = pitch.logical_to_screen(wx_center_m + nx, wy_center_m + ny)
        v_scr_x = p_dir[0] - wxc
        v_scr_y = p_dir[1] - wyc
        v_len = math.hypot(v_scr_x, v_scr_y)
        u_scr_x = v_scr_x / v_len if v_len > 0 else 0.0
        u_scr_y = v_scr_y / v_len if v_len > 0 else 1.0

        wx0, wy0 = wxc, wyc
        wall_scale = get_player_scale(wy0, bg_ctx)
        wall_dist_px = float(_fk_wall.get("step_x_px_side", 88.0)) * wall_scale

        step_screen_x = u_scr_x * wall_dist_px
        step_screen_y = u_scr_y * wall_dist_px
    else:
        # ── Einheitliche 3D-Welt-Mauer (front_view & goal_review identisch!) ──
        # Nutzt echte goal_2-Pfosten aus cameras.json statt hardcoded 1090.5/1468.0
        goal_mesh = getattr(pitch, "goal_mesh", None)
        if isinstance(goal_mesh, dict) and "overturbo_left_post" in goal_mesh and "overturbo_right_post" in goal_mesh:
            lp_y = float(goal_mesh["overturbo_left_post"][1])
            rp_y = float(goal_mesh["overturbo_right_post"][1])
            goal_x_log = float(goal_mesh["overturbo_left_post"][0])
        else:
            lp_y, rp_y, goal_x_log = 3.66, -3.66, -52.5

        near_post_y = lp_y if y0 >= 0.0 else rp_y
        # Bei zentralen Freistößen (|y0| < 2.2 m) oder flachen Schüssen ins Torwarteck:
        # Mauer seitlich auf den GEGENÜBERLIEGENDEN Pfosten versetzen, damit der Ball ins
        # Torwarteck niemals mitten durch die Körper der Mauer fliegt (#31).
        _tgt_l = str(getattr(playbook, "target", "") or "").lower()
        _is_low_or_central = (abs(y0) < 2.2) or ("down" in _tgt_l) or ("middle" in _tgt_l)
        if _is_low_or_central:
            if "left" in _tgt_l:
                near_post_y = rp_y
            elif "right" in _tgt_l:
                near_post_y = lp_y

        wall_spacing_m = float(_fk_wall.get("spacing_m", 0.88))
        # Bei zentralem/flachem Schuss die Mauer bewusst etwas weiter seitlich am kurzen Pfosten halten,
        # sodass der Schusskorridor ins Torwarteck frei bleibt.
        inward_bias = 1.25 if _is_low_or_central else 0.85
        _w_geom = compute_wall_geometry(
            pitch=pitch,
            ball_screen_xy=(ball_sx, ball_sy),
            target_screen_xy=(ball_sx, ball_sy),
            num_wall=max(1, num_wall),
            is_front=True,
            is_away_goal=is_away_goal,
            wall_dist_m=9.15,
            spacing_m=wall_spacing_m,
            ball_world_xy=(x0, y0),
            target_world_xy=(goal_x_log, near_post_y),
            inward_bias=inward_bias,
        )
        wx0, wy0 = float(_w_geom["wx0"]), float(_w_geom["wy0"])
        wall_scale = get_player_scale(wy0, bg_ctx)
        step_screen_x = float(_w_geom["wall_step"]["x"])
        step_screen_y = float(_w_geom["wall_step"]["y"])
        wall_world_positions = list(_w_geom["wall_world_positions"][:max(0, num_wall)])

    timeline = init_base_timeline(playbook, total_duration, view_id)
    
    t_after_kick = free_kick_dur
    post_kick_idle = round(max(0.0, total_duration - (shooter_idle_pre + free_kick_dur)), 2)
    
    from pipeline.resolvers.shot_helpers import resolve_placeholders

    t_contact_sec = placement.get("t_kick", free_kick_dur * 0.25)
    follow_x = shooter_route_x
    follow_y = shooter_route_y

    vars_dict = {
        "shooter_idle_pre": shooter_idle_pre,
        "shooter_action_id": shooter_action_id,
        "free_kick_dur": free_kick_dur,
        "shooter_contact_f": shooter_contact_f,
        "t_contact": placement["t_kick"],
        "t_kick": placement["t_kick"] + shooter_idle_pre,
        "shooter_route_x": shooter_route_x,
        "shooter_route_y": shooter_route_y,
        "post_kick_idle": post_kick_idle,
        "follow_x": round(follow_x, 2),
        "follow_y": round(follow_y, 2)
    }
    
    choreo = _fk_cfg.get("choreography", {})
    shooter_actions = resolve_placeholders(choreo.get("shooter", []), vars_dict) if (not is_cross and not is_layoff) else []

    if is_layoff:
        # Der 2. Schütze führt ausschließlich die free_kick Action für den Schuss inkl. Anlauf aus.
        # Er steht im Stillstand (idle) vorher abgestimmt, bis er flüssig zum Contact Anchor anläuft.
        shooter_contact_offset = placement["t_kick"]
        t_shooter_kick_start = round(max(0.0, t_kick - shooter_contact_offset), 3)
        shooter_idle_dur = t_shooter_kick_start

        shooter_actions = []
        if shooter_idle_dur > 0.001:
            shooter_actions.append({
                "action_id": "idle",
                "duration_sec": shooter_idle_dur,
                "loop_allowed": True,
                "view": shooter_view,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": shooter_idle_dur, "x": 0.0, "y": 0.0}]
            })
        shooter_actions.append({
            "action_id": shooter_action_id,
            "duration_sec": free_kick_dur,
            "view": shooter_view,
            "events": [{"event_id": "kick_contact", "frame": shooter_contact_f}],
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": shooter_contact_offset, "x": round(shooter_route_x, 2), "y": round(shooter_route_y, 2)},
                {"t": free_kick_dur, "x": round(shooter_route_x, 2), "y": round(shooter_route_y, 2)}
            ]
        })
    elif not shooter_actions:
        shooter_actions = [
            { "action_id": "idle", "duration_sec": shooter_idle_pre, "loop_allowed": True },
            { 
              "action_id": shooter_action_id, "duration_sec": free_kick_dur, 
              "events": [
                  {"event_id": "kick_contact", "frame": shooter_contact_f}
              ],
              "routes": [
                  {"t": 0.0, "x": 0.0, "y": 0.0},
                  {"t": placement["t_kick"], "x": round(shooter_route_x, 2), "y": round(shooter_route_y, 2)},
                  {"t": free_kick_dur, "x": round(shooter_route_x, 2), "y": round(shooter_route_y, 2)}
              ]
            }
        ]
    
    if is_cross:
        # Schütze hat die Flanke geschlagen und bleibt danach im Idle (Striker jubelt bei Tor)
        shooter_actions.append({
            "action_id": "idle",
            "duration_sec": max(1.0, total_duration - (shooter_idle_pre + free_kick_dur)),
            "loop_allowed": True
        })
    elif is_layoff and not playbook.is_goal:
        t_shot_end = t_shooter_kick_start + free_kick_dur
        shooter_rem_idle = round(max(0.1, total_duration - t_shot_end), 2)
        shooter_actions.append({
            "action_id": "idle",
            "duration_sec": shooter_rem_idle,
            "loop_allowed": True,
            "view": shooter_view,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": shooter_rem_idle, "x": 0.0, "y": 0.0}]
        })
    elif playbook.is_goal:
        if shooter_actions and shooter_actions[-1].get("action_id") == "idle":
            shooter_actions.pop()
            
        if "side" not in view_id:
            run_dir = 1.0 if is_away_goal else -1.0
        else:
            run_dir = 1.0 if is_away_goal else -1.0
        anchors = bg_ctx.get("anchors", {})
        canvas = bg_ctx.get("canvas", {"w": 2560, "h": 1440})
        scale_x = float(canvas["w"]) / 2560.0
        
        if "side" not in view_id:
            from pipeline.playbook_helpers import calculate_sideline_target_x
            target_x_abs = calculate_sideline_target_x(bg_ctx, run_dir, ball_sy, padding=60.0)
            
            s_target_x = target_x_abs
            total_target_x = round(s_target_x - ball_sx, 2)
            total_target_y = 0.0
            turn_view = "CAM_back"
            run_view = "CAM_side_left" if run_dir < 0 else "CAM_side_right"
            turn_action = "turn_to_run_l" if run_dir < 0 else "turn_to_run_r"
        else:
            # In side_view: X stays constant (total_target_x = 0.0), Y moves down to bottom sideline (+Y, target_ly = 33.0)
            _, s_target_y = pitch.logical_to_screen(x0, 33.0)
            total_target_x = 0.0
            total_target_y = round(s_target_y - ball_sy, 2)
            turn_action = "turn_to_run_r" if is_away_goal else "turn_to_run_l"
            turn_view = "CAM_side_right" if is_away_goal else "CAM_side_left"
            from pipeline.resolvers.open_play_steps import compute_relative_turn_view
            run_view = compute_relative_turn_view(turn_view, turn_action)
        turn_dur = get_action_duration(turn_action, 0.7)
        turn_move_dur = max(0.0, turn_dur - 1.0)
        
        from pipeline.physics.player_physics import get_player_speed
        run_speed = get_player_speed("celebration", bg_ctx)
        
        # Calculate dynamic duration based on fixed homography distance and physical speed
        screen_dist = __import__("math").hypot(total_target_x, total_target_y)
        total_move_dur = screen_dist / run_speed if run_speed > 0 else 2.0
        
        if "side" not in view_id:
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
        shooter_actions.extend([
            { "action_id": turn_action, "duration_sec": turn_dur, "view": turn_view,
              "routes": [
                  {"t": 0.0,      "x": 0.0, "y": 0.0},
                  {"t": t_turn_start_move, "x": 0.0, "y": 0.0},
                  {"t": float(turn_dur), "x": float(turn_target_x), "y": float(turn_target_y)}
              ]
            },
            { "action_id": "fast_run", "duration_sec": run_dur_actual, "loop_allowed": True, "view": run_view,
              "routes": [
                  {"t": 0.0,     "x": 0.0, "y": 0.0},
                  {"t": run_dur_actual, "x": target_x, "y": target_y}
              ]
            },
            { "action_id": "raise_arms", "duration_sec": raise_arms_dur, "loop_allowed": False, "view": run_view,
              "routes": [
                  {"t": 0.0, "x": 0.0, "y": 0.0},
                  {"t": raise_arms_dur, "x": 0.0, "y": 0.0}
              ]
            }
        ])
        
        req_total = t_after_kick + turn_dur + run_dur_actual + raise_arms_dur
        if req_total > total_duration:
            total_duration = round(req_total, 2)
            timeline["duration_sec"] = total_duration
            if "render" in timeline:
                timeline["render"]["duration_sec"] = total_duration
    
    shooter_scale = p_scale
    _far_post_y = min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0])
    shooter_z = Z_SHOOTER if is_front else round((1500.0 if s_off_y < _far_post_y else 3200.0) + s_off_y * 0.1, 2)
    timeline["entities"].append({
        "entity_id": "player_shooter",
        "entity_type": "player",
        "player_id": playbook.cast.shooter,
        "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
        "kit_id": kit_id,
        "view": shooter_view,
        "spawn_offset": {"x": s_off_x, "y": s_off_y},
        "scale_mul": shooter_scale,
        "z_index": shooter_z,
        "use_projection_scale": True,
        "actions": shooter_actions
    })

    if is_layoff:
        passer_id = getattr(playbook.cast, "passer", None)
        if not passer_id:
            atk_club = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "werder_bremen")
            club_json = base_dir / "config" / "clubs" / f"{atk_club}.json"
            if club_json.exists():
                try:
                    cdata = json.loads(club_json.read_text(encoding="utf-8-sig"))
                    roster = cdata.get("roster", {}).get("attackers", []) + cdata.get("roster", {}).get("field_players", [])
                    for p in roster:
                        if p != shooter_id:
                            passer_id = p
                            break
                except Exception:
                    pass
            if not passer_id:
                passer_id = "player_passer"

        passer_placement = get_shooter_placement(
            shooter_action_id=pass_action_id,
            shooter_view=passer_view,
            ball_screen_x=orig_ball_sx,
            ball_screen_y=orig_ball_sy,
            foot_px=foot_px,
            foot_py=foot_py,
            bg_ctx=bg_ctx,
            spawn_y_offset=spawn_y_off,
            spawn_x_offset=spawn_x_off
        )
        passer_contact_f = passer_placement["shooter_contact_f"]
        passer_scale = get_player_scale(passer_placement["s_off_y"], bg_ctx)
        passer_z = Z_SHOOTER if is_front else round((1500.0 if passer_placement["s_off_y"] < _far_post_y else 3200.0) + passer_placement["s_off_y"] * 0.1, 2)

        passer_after_pass = round(pass_dur - pass_contact_offset, 3)
        passer_rem_idle = round(max(0.1, total_duration - (t_layoff + passer_after_pass + 0.267)), 2)

        # Passer stands directly next to the ball (NO approach run):
        passer_actions = [
            {
                "action_id": "idle",
                "duration_sec": passer_idle_pre,
                "loop_allowed": True,
                "view": passer_view,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": passer_idle_pre, "x": 0.0, "y": 0.0}]
            },
            {
                "action_id": pass_action_id,
                "duration_sec": pass_dur,
                "view": passer_view,
                "events": [{"event_id": "kick_contact", "frame": passer_contact_f}],
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": pass_contact_offset, "x": round(passer_placement["shooter_route_x"], 2), "y": round(passer_placement["shooter_route_y"], 2)},
                    {"t": pass_dur, "x": round(passer_placement["shooter_route_x"], 2), "y": round(passer_placement["shooter_route_y"], 2)}
                ]
            },
            {
                "action_id": "bind_run_to_idle",
                "duration_sec": 0.267,
                "loop_allowed": False,
                "view": passer_view,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.267, "x": 0.0, "y": 0.0}]
            },
            {
                "action_id": "idle",
                "duration_sec": passer_rem_idle,
                "loop_allowed": True,
                "view": passer_view,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": passer_rem_idle, "x": 0.0, "y": 0.0}]
            }
        ]

        timeline["entities"].append({
            "entity_id": "player_passer",
            "entity_type": "player",
            "player_id": passer_id,
            "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
            "kit_id": kit_id,
            "view": passer_view,
            "spawn_offset": {"x": passer_placement["s_off_x"], "y": passer_placement["s_off_y"]},
            "scale_mul": passer_scale,
            "z_index": passer_z,
            "use_projection_scale": True,
            "actions": passer_actions
        })

    # ── Striker Entity bei Freistoß-Flanke ────────────────────────────────────
    # ── Striker Entity bei Freistoß-Flanke (Flanken-Abnehmer) ─────────────────
    if is_cross:
        striker_id = getattr(playbook.cast, "striker", None) or getattr(playbook.cast, "shooter", "player_generic")
        t_finish_start = max(0.0, t_header_contact - finish_contact_offset)
        is_scissor = finish_action in ["scissor_kick_l", "scissor_kick_r"]
        dur_turn_180 = get_action_duration("fast_turn_180", 0.6) if is_scissor else 0.0

        # Striker startet onside an realistischer Abseitslinie (~4.2 m vor dem Kopfball-Anchor,
        # geclamped in [10.0, 16.5] m vor der Torlinie), damit der Einlauf bei t_kick menschliches
        # Sprinttempo (~6.5-7.0 m/s) hat und Abwehrkette + aerial_challenge-Verteidiger mitkommen.
        _target_gl_m = abs(header_lx - goal_x)
        _spawn_gl_m = max(10.0, min(16.5, _target_gl_m + 4.2))
        _is_pos_x_goal = bool(is_side_view and is_away_goal)
        _spawn_lx = round((goal_x - _spawn_gl_m) if _is_pos_x_goal else (goal_x + _spawn_gl_m), 2)
        _sp_x, _sp_y = pitch.logical_to_screen(_spawn_lx, header_ly)
        if is_front:
            striker_spawn_x = round(_sp_x - dx_contact, 1)
            striker_spawn_y = round(_sp_y, 1)
            run_dist_x = round(striker_arr_x - striker_spawn_x, 1)
            run_dist_y = round(striker_arr_y - striker_spawn_y, 1)
        else:
            striker_spawn_x = round(_sp_x, 1)
            striker_spawn_y = striker_arr_y
            run_dist_x = round(striker_arr_x - striker_spawn_x, 1)
            run_dist_y = 0.0

        # Abseits-Regel (Real-Football-Rule):
        # Striker darf frühestens bei t_kick - 0.15s aus dem Stand anlaufen (inkl. bind_idle_to_run).
        # Falls der Header-Vorlauf (finish_contact_offset ~1.0s) die Anlaufzeit zusammendrückt,
        # kürzen wir den Header-Einstieg (start_frame) gezielt, damit der Sprint sauber bei t_kick startet
        # und der Striker bei t_kick garantiert onside auf/hinter der Abwehrlinie steht.
        min_run_start = max(0.3, round(t_kick + 0.05, 3))
        min_run_window = 0.55  # Platz für bind_idle_to_run (0.267s) + fast_run
        finish_start_frame = 1
        eff_finish_dur = finish_dur
        eff_finish_contact_offset = finish_contact_offset

        t_arrive = max(0.0, round(t_finish_start - dur_turn_180, 3))
        if not is_scissor and (t_arrive - min_run_start) < min_run_window and finish_contact_offset > 0.45:
            needed_shift = min(finish_contact_offset - 0.40, min_run_window - (t_arrive - min_run_start))
            trim_frames = max(0, int(round(needed_shift * fps)))
            if trim_frames > 0:
                finish_start_frame = 1 + trim_frames
                eff_finish_contact_offset = round(finish_contact_offset - (trim_frames / fps), 3)
                eff_finish_dur = round(max(0.4, finish_dur - (trim_frames / fps)), 3)
                t_finish_start = max(0.0, round(t_header_contact - eff_finish_contact_offset, 3))
                t_arrive = max(0.0, round(t_finish_start - dur_turn_180, 3))

        # bind_idle_to_run (0.267s) wird vom action_optimizer vor fast_run eingefügt -> idle bleibt bis min_run_start
        t_idle_dur = round(max(min_run_start, min(t_kick, max(0.0, t_arrive - 0.45))), 3)
        run_in_dur = round(max(0.35, t_arrive - t_idle_dur), 3)

        striker_actions = []

        # 1. Idle an der 16er-Kante bis zum Start des Einlaufens (Onside bei t_kick)
        if t_idle_dur > 0.01:
            striker_actions.append({
                "action_id": "idle",
                "view": striker_view,
                "duration_sec": t_idle_dur,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": t_idle_dur, "x": 0.0, "y": 0.0}
                ]
            })

        # 2. Dynamisches Einlaufen in den Strafraum zum Ziel-Anchor
        if math.hypot(run_dist_x, run_dist_y) >= 15.0:
            st_run_view = resolve_actor_view_from_vectors(
                (0.0, 0.0),
                (run_dist_x, run_dist_y),
                camera_view=view_id,
                fallback_view=striker_view,
                use_eight_way=True,
            )
        else:
            st_run_view = striker_view
        striker_actions.append({
            "action_id": "fast_run",
            "view": st_run_view,
            "duration_sec": run_in_dur,
            "loop_allowed": True,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": run_in_dur, "x": run_dist_x, "y": run_dist_y}
            ]
        })

        # 3. 180° Turn vor dem Scissor Kick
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

        # 4. Finish Action (Header / Volley / Scissor Kick) fest am Ziel-Anchor (kein künstlicher Z-Versatz)
        finish_act_dict = {
            "action_id": finish_action,
            "view": finish_view_active,
            "duration_sec": eff_finish_dur,
            "events": [{"event_id": "kick_contact", "frame": int(eff_finish_contact_offset * fps)}],
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": eff_finish_dur, "x": 0.0, "y": 0.0}
            ],
        }
        if finish_start_frame > 1:
            finish_act_dict["start_frame"] = finish_start_frame
        striker_actions.append(finish_act_dict)

        # 5. Jubellauf des Stürmers bei Tor / Remainder Idle bei Nicht-Tor
        if playbook.is_goal:
            if is_front:
                # In front_view:
                # Home goal: Schütze/Stürmer läuft immer nach LINKS (run_dir = -1.0, turn_to_run_l, CAM_side_left)
                # Away goal: Schütze/Stürmer läuft nach RECHTS (run_dir = 1.0, turn_to_run_r, CAM_side_right)
                run_dir = 1.0 if is_away_goal else -1.0
                from pipeline.playbook_helpers import calculate_sideline_target_x
                s_target_x = calculate_sideline_target_x(bg_ctx, run_dir, px_target_y, padding=60.0)
                total_target_x = round(s_target_x - striker_arr_x, 2)
                total_target_y = 0.0
                turn_view = "CAM_back"
                run_view = "CAM_side_left" if run_dir < 0 else "CAM_side_right"
                turn_action = "turn_to_run_l" if run_dir < 0 else "turn_to_run_r"
            else:
                # In side_view: Lauf nach unten zur Kamera (+Y, CAM_front)
                _, s_target_y = pitch.logical_to_screen(header_lx, 33.0)
                total_target_x = 0.0
                total_target_y = round(s_target_y - striker_arr_y, 2)
                turn_action = "turn_to_run_r" if is_away_goal else "turn_to_run_l"
                turn_view = "CAM_side_right" if is_away_goal else "CAM_side_left"
                from pipeline.resolvers.open_play_steps import compute_relative_turn_view
                run_view = compute_relative_turn_view(turn_view, turn_action)

            turn_dur = get_action_duration(turn_action, 0.7)
            turn_move_dur = max(0.0, turn_dur - 1.0)

            from pipeline.physics.player_physics import get_player_speed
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
                      {"t": raise_arms_dur, "x": 0.0, "y": 0.0}
                  ]
                }
            ])

            t_finish_end = round(t_finish_start + finish_dur, 3)
            req_total_striker = round(t_finish_end + turn_dur + run_dur_actual + raise_arms_dur, 2)
            if req_total_striker > total_duration:
                total_duration = req_total_striker
                timeline["duration_sec"] = total_duration
                if "render" in timeline:
                    timeline["render"]["duration_sec"] = total_duration
                for ent in timeline.get("entities", []):
                    if ent.get("entity_id") == "player_shooter" and ent.get("actions"):
                        ent["actions"][-1]["duration_sec"] = max(1.0, round(total_duration - (shooter_idle_pre + free_kick_dur), 2))
        else:
            t_finish_end = round(t_finish_start + finish_dur, 3)
            striker_rem = max(0.1, round(total_duration - t_finish_end, 2))
            striker_actions.append({
                "action_id": "idle",
                "duration_sec": striker_rem,
                "view": striker_view,
                "t_start": t_finish_end,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": striker_rem, "x": 0.0, "y": 0.0}]
            })

        striker_scale = get_player_scale(striker_spawn_y, bg_ctx)
        striker_z = Z_SHOOTER if is_front else round((1500.0 if striker_spawn_y < _far_post_y else 3200.0) + striker_spawn_y * 0.1, 2)
        timeline["entities"].append({
            "entity_id": "player_striker",
            "entity_type": "player",
            "player_id": striker_id,
            "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
            "kit_id": kit_id,
            "view": striker_view,
            "spawn_offset": {"x": striker_spawn_x, "y": striker_spawn_y},
            "scale_mul": striker_scale,
            "z_index": striker_z,
            "use_projection_scale": True,
            "actions": striker_actions
        })
    
    wall_start_offset = {"x": wx0, "y": wy0}
    wall_step = {"x": step_screen_x, "y": step_screen_y}
    
    D_x = xt - (shot_x0 if is_layoff else x0)
    D_y = yt - (shot_y0 if is_layoff else y0)
    len_D = math.hypot(D_x, D_y)
    
    t_wall, t_jump_start = compute_wall_jump_timing(t_kick, t_flight, len_D)
    
    wall_scale = get_player_scale(wy0, bg_ctx)
    def_club = getattr(playbook, "defending_team", "") or getattr(playbook, "away_team", "")
    home_team_pb = getattr(playbook, "home_team", "")
    def_kit = (
        getattr(playbook, "home_kit", "home")
        if (def_club and home_team_pb and def_club == home_team_pb)
        else getattr(playbook, "away_kit", "away")
    )
    exclude_wall_ids = {
        str(x)
        for x in (
            shooter_id,
            getattr(playbook.cast, "gk", ""),
            getattr(playbook.cast, "passer", ""),
            getattr(playbook.cast, "striker", ""),
        )
        if x
    }
    resolved_wall_cast = _resolve_cached_wall_players(
        requested_wall=list(dynamic_wall_cast),
        def_team=def_club,
        def_kit=def_kit,
        wall_view=wall_view,
        num_wall=num_wall,
        exclude_ids=exclude_wall_ids,
        base_dir=base_dir,
        paths_cfg=paths_cfg,
    )
    if resolved_wall_cast:
        dynamic_wall_cast = resolved_wall_cast

    wall_entities = build_wall_entities(
        dynamic_wall_cast, 
        wall_view, 
        "", 
        wall_start_offset, 
        wall_step,
        jump=getattr(playbook, "wall_jump", True),
        total_duration_sec=total_duration,
        scale_mul=wall_scale,
        t_jump_start=t_jump_start
    )
    for w_idx, w_ent in enumerate(wall_entities):
        w_ent["club_id"] = def_club
        w_ent["kit_id"] = def_kit
        if w_idx < len(wall_world_positions):
            w_ent["world_pos"] = [wall_world_positions[w_idx][0], wall_world_positions[w_idx][1]]
        if is_side_view:
            wy_val = float(w_ent.get("spawn_offset", {}).get("y", wy0))
            w_ent["z_index"] = round((1500.0 if wy_val < _far_post_y else 3200.0) + wy_val * 0.1, 2)
    timeline["entities"].extend(wall_entities)

    anchors = pitch.anchors
    gk_behavior = getattr(playbook, "gk_behavior", "block")

    # Free-Kick Seite relativ zur Spielfeldmitte:
    # ball_sx ist die tatsächliche Screen-X-Koordinate des Balls auf dem 2560er-Pitch.
    # Wenn der Freistoß links ist (ball_sx < goal_mid_x):
    #   - Mauer steht links -> Torwart steht RECHTS
    # Wenn der Freistoß rechts ist (ball_sx >= goal_mid_x):
    #   - Mauer steht rechts -> Torwart steht LINKS
    # Bei einer Flanke (cross): Torwart steht zentral im Tor.
    if is_front:
        goal_mid_x = float(pitch.goal_targets.get("goal_middle", pitch.goal_targets.get("middle", {})).get("x", 1280.0))
        fk_is_left = (ball_sx < goal_mid_x)
    else:
        if hasattr(pitch, "logical_to_screen"):
            goal_mid_x = float(pitch.logical_to_screen(goal_x, 0.0)[0])
        elif hasattr(pitch, "goal_targets") and pitch.goal_targets:
            _lp = pitch.goal_targets.get("left_post_goalline") or pitch.goal_targets.get("left_down", {})
            _rp = pitch.goal_targets.get("right_post_goalline") or pitch.goal_targets.get("right_down", {})
            if "x" in _lp and "x" in _rp:
                goal_mid_x = (float(_lp["x"]) + float(_rp["x"])) / 2.0
            else:
                goal_mid_x = float(pitch.goal_targets.get("goal_middle", {}).get("x", 1280.0))
        else:
            goal_mid_x = 1280.0
        # In side_view, attacker's left flank is:
        # away_goal (attacking +x): y0 < 0.0
        # home_goal (attacking -x): y0 > 0.0
        fk_is_left = (y0 < 0.0) if is_away_goal else (y0 > 0.0)
    fk_side = "left" if fk_is_left else "right"

    if is_cross:
        # Bei Freistoß-Flanke steht der Torwart zentral auf der Torlinie (kein Mauer-Offset!).
        if is_front:
            goal_mid_y = float(
                pitch.anchors["gk_spawn"]["y"]
                if (view_id == "goal_review" and isinstance(pitch.anchors, dict) and "gk_spawn" in pitch.anchors)
                else _fk_gk.get("gk_spawn_y", 706.5)
            )
            gk_base_s = (goal_mid_x, goal_mid_y)
        else:
            gk_base_s = pitch.logical_to_screen(goal_x, 0.0)
    elif is_front:
        if view_id == "goal_review" and isinstance(pitch.anchors, dict) and "gk_spawn" in pitch.anchors:
            goal_mid_y = float(pitch.anchors["gk_spawn"]["y"])
            lp_x = float(pitch.anchors.get("left_post_goalline", {}).get("x", 911.5))
            rp_x = float(pitch.anchors.get("right_post_goalline", {}).get("x", 1642.0))
            gw_px = rp_x - lp_x
            gk_left_x = round(lp_x + gw_px * 0.25, 1)
            gk_right_x = round(rp_x - gw_px * 0.25, 1)
        else:
            goal_mid_y = float(_fk_gk.get("gk_spawn_y", 706.5))
            gk_right_x = float(_fk_gk.get("gk_spawn_right_corner_x", 1374.0))
            gk_left_x  = float(_fk_gk.get("gk_spawn_left_corner_x", 1185.0))
        gk_base_s = (gk_right_x, goal_mid_y) if fk_is_left else (gk_left_x, goal_mid_y)
    else:
        gk_ly = -1.8 if fk_is_left else 1.8
        if is_away_goal:
            gk_ly = -gk_ly
        gk_base_s = pitch.logical_to_screen(goal_x, gk_ly)

    _fk_raw_outcome = str(getattr(playbook, "outcome", None) or "").strip().lower()
    if _fk_raw_outcome in ("miss_wide", "miss_over", "gk_catch", "gk_block"):
        playbook.is_goal = False
    elif _fk_raw_outcome == "goal":
        playbook.is_goal = True

    from pipeline.resolvers.deadball_relay import apply_deadball_miss_outcome
    bt = resolve_ball_target(
        target_lower=target_lower,
        is_away_goal=is_away_goal,
        goal_targets=pitch.goal_targets,
        gk_behavior=gk_behavior,
        is_goal=playbook.is_goal,
        fallback_tx=pitch.logical_to_screen(x0 + D_x, y0 + D_y)[0],
        fallback_ty=pitch.logical_to_screen(x0 + D_x, y0 + D_y)[1],
        gk_base_x=float(gk_base_s[0]),
    )
    ball_tx, ball_ty, _fk_is_miss_outcome = apply_deadball_miss_outcome(
        _fk_raw_outcome, bt, pitch.goal_targets, is_front=is_front, is_away_goal=is_away_goal
    )
    target_side = bt["target_side"]
    is_corner  = bt["is_corner"]
    is_lange_ecke = not bt.get("is_in_gk_corner", True)

    shared_target_world = getattr(playbook, "shared_shot_target_world", None)
    if (
        not is_side_view
        and getattr(pitch, "use_3d_camera", False)
        and isinstance(shared_target_world, (list, tuple))
        and len(shared_target_world) >= 3
    ):
        tx_m, ty_m, tz_m = float(shared_target_world[0]), float(shared_target_world[1]), float(shared_target_world[2])
        ball_tx, ball_ty, _ = pitch.project_world_to_screen(tx_m, ty_m, tz_m)
        ball_tx_low, ball_ty_low, _ = pitch.project_world_to_screen(tx_m, ty_m, 0.0)
        bt["ball_tx"] = ball_tx
        bt["ball_ty"] = ball_ty
        bt["ball_tx_low"] = ball_tx_low
        bt["ball_ty_low"] = ball_ty_low
    elif not is_side_view and getattr(pitch, "use_3d_camera", False):
        _gl_x_m = -52.5
        _goal_mesh = getattr(pitch, "goal_mesh", None)
        if isinstance(_goal_mesh, dict) and "overturbo_left_post" in _goal_mesh:
            _gl_x_m = float(_goal_mesh["overturbo_left_post"][0])
        _, _gl_y_px, _ = pitch.project_world_to_screen(_gl_x_m, 0.0, 0.0)
        _bt_x_px = float(bt.get("ball_tx_low", ball_tx))
        _, ty_m = pitch.screen_to_logical(_bt_x_px, _gl_y_px)
        tx_m = _gl_x_m
        _, _, _end_ppm = pitch.project_world_to_screen(tx_m, ty_m, 0.0)
        tz_m = max(0.0, (_gl_y_px - ball_ty) / max(10.0, _end_ppm))
        shared_target_world = [round(tx_m, 4), round(ty_m, 4), round(tz_m, 4)]
    else:
        shared_target_world = None

    if shared_target_world is not None:
        timeline["shared_shot_target_world"] = list(shared_target_world)
    timeline["world_positions"] = {
        "ball": [round(float(x0), 4), round(float(y0), 4)],
        "shooter": [round(float(shooter_lx), 4), round(float(shooter_ly), 4)],
        "wall": [list(wp) for wp in wall_world_positions],
        "t_kick": round(float(t_kick), 4),
    }

    # ── Ball Z-Index vor dem Schuss (SSOT Okklusions-Regel für Schuss- vs. Standfuß) ─
    # Rechtsfuß (free_kick_r):
    #   CAM_side_right: Schussfuß hinten/innen, Ball liegt im Vordergrund -> Ball verdeckt Spieler
    #   CAM_side_left: Standfuß (linker Fuß) steht im Vordergrund -> Standfuß verdeckt Ball
    # Linksfuß (free_kick_l):
    #   CAM_side_left: Schussfuß hinten/innen, Ball liegt im Vordergrund -> Ball verdeckt Spieler
    #   CAM_side_right: Standfuß (rechter Fuß) steht im Vordergrund -> Standfuß verdeckt Ball
    # CAM_back / andere: Spieler steht zwischen Kamera und Ball -> Spieler verdeckt den Ball
    if shooter_action_id == "free_kick_l":
        if shooter_view in ("CAM_side_left", "CAM_front_left", "CAM_front_right", "CAM_front"):
            idle_ball_z = Z_SHOOTER + 100.0  # Ball im Vordergrund (verdeckt Schussfuß)
        else:
            idle_ball_z = Z_SHOOTER - 100.0  # Standfuß/Spieler im Vordergrund (verdeckt Ball)
    else:
        if shooter_view in ("CAM_side_right", "CAM_front_left", "CAM_front_right", "CAM_front"):
            idle_ball_z = Z_SHOOTER + 100.0  # Ball im Vordergrund (verdeckt Schussfuß)
        else:
            idle_ball_z = Z_SHOOTER - 100.0  # Standfuß/Spieler im Vordergrund (verdeckt Ball)

    # ── Block & Rebound Follow-Up Resolution (SSOT) ─────────────────────────
    block_dir = getattr(playbook, "block_direction", "ins_feld")
    has_followup = bool(getattr(playbook, "has_followup", False))
    rebound_anchor = getattr(playbook, "rebound_anchor", None)
    followup_actor = getattr(playbook, "followup_actor", "attacker")
    if is_cross:
        if followup_actor in ("shooter", "striker"):
            followup_actor = "striker"
    else:
        if followup_actor in ("shooter", "striker"):
            followup_actor = "attacker"
    followup_action = getattr(playbook, "followup_action", "volley")
    followup_player = getattr(playbook, "followup_player", "")
    followup_target_str = getattr(playbook, "followup_target", "goal_right_corner")
    f_ball_tx = ball_tx
    f_ball_ty = ball_ty
    f_ball_ty_low = bt.get("ball_ty_low", ball_ty)
    followup_flight_dur = 0.48
    t_rebound_contact = t_goal + 0.75
    rebound_target_height_z = 0.0

    if not playbook.is_goal:
        if is_cross:
            pure_ball_tx = ball_tx
            pure_ball_ty = ball_ty
        else:
            pure_ball_tx = pitch.logical_to_screen(x0 + D_x, y0 + D_y)[0]
            pure_ball_ty = pitch.logical_to_screen(x0 + D_x, y0 + D_y)[1]

        _default_reb_y = round(min(1395.0, max(1230.0, float(bt.get("ball_ty_low", ball_ty)) + 15.0)), 2) if is_side_view else 805.0
        if rebound_anchor and isinstance(rebound_anchor, dict) and "x" in rebound_anchor and "y" in rebound_anchor:
            _rx_raw = float(rebound_anchor["x"])
            _ry_raw = float(rebound_anchor["y"])
            if abs(_rx_raw) <= 60.0 and abs(_ry_raw) <= 40.0 and hasattr(pitch, "logical_to_screen"):
                if is_front and is_away_goal and _rx_raw > 0.0:
                    _rx_raw, _ry_raw = -_rx_raw, -_ry_raw
                reb_x, reb_y = pitch.logical_to_screen(_rx_raw, _ry_raw)
            else:
                reb_x, reb_y = _rx_raw, _ry_raw
        else:
            reb_x = float(rebound_anchor.get("x", ball_tx)) if (rebound_anchor and isinstance(rebound_anchor, dict) and "x" in rebound_anchor) else ball_tx
            reb_y = float(rebound_anchor.get("y", _default_reb_y)) if (rebound_anchor and isinstance(rebound_anchor, dict) and "y" in rebound_anchor) else _default_reb_y

        f_bt = resolve_ball_target(
            target_lower=followup_target_str.lower(),
            is_away_goal=is_away_goal,
            goal_targets=pitch.goal_targets,
            gk_behavior="block",
            is_goal=True,
            fallback_tx=pure_ball_tx,
            fallback_ty=pure_ball_ty,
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
            if followup_action == "header":
                f_act_id = "header"
                f_act_dur = get_action_duration("header", 2.333)
                f_contact_sec = 30.0 / 30.0
                base_reb_dur = 1.25
                deflect_speed = 9.5
            elif followup_action == "receive":
                f_act_id = "receive_r"
                f_act_dur = get_action_duration("receive_r", 1.000)
                f_contact_sec = 15.0 / 30.0
                base_reb_dur = 0.90
                deflect_speed = 11.5
            else:  # volley
                f_act_id = "powershot_r"
                f_act_dur = get_action_duration("powershot_r", 1.333)
                f_contact_sec = 13.0 / 30.0
                base_reb_dur = 0.95
                deflect_speed = 11.5

            freeze_dur = 1.2 if followup_action in ("volley", "header") else 0.8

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
                        t_reb_dur = max(0.80, min(1.35, calc_dur))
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

            if is_cross and followup_actor == "striker":
                # Der Striker führt den Nachschuss selbst aus (Flankenabnehmer)
                t_finish_end = round(t_finish_start + finish_dur, 3)
                dx = round(target_root_x - striker_arr_x, 2)
                dy = round(target_root_y - striker_arr_y, 2)
                dist = math.hypot(dx, dy)
                from pipeline.physics.player_physics import get_player_speed
                run_speed = get_player_speed("striker", bg_ctx)
                calc_dur = round(dist / max(10.0, run_speed), 3)
                sprint_dur = max(0.40, min(1.20, calc_dur))

                min_run_gap = 0.45
                if t_act_start < t_finish_end + min_run_gap:
                    t_act_start = round(t_finish_end + min_run_gap, 3)
                    t_reb_arrive = round(t_act_start + f_contact_sec, 3)
                    t_rebound_contact = t_reb_arrive

                t_sprint_start = round(t_act_start - sprint_dur, 3)
                if t_sprint_start < t_finish_end:
                    t_sprint_start = t_finish_end
                    sprint_dur = round(t_act_start - t_sprint_start, 3)

                t_idle_gap = round(max(0.0, t_sprint_start - t_finish_end), 3)

                for ent in timeline["entities"]:
                    if ent.get("entity_id") == "player_striker":
                        # Entferne ggf. den vorab hinzugefügten trailing idle
                        if ent.get("actions") and ent["actions"][-1].get("action_id") == "idle" and abs(ent["actions"][-1].get("t_start", 0.0) - t_finish_end) < 0.05:
                            ent["actions"].pop()
                        if t_idle_gap > 0.05:
                            ent["actions"].append({
                                "action_id": "idle",
                                "duration_sec": t_idle_gap,
                                "view": followup_view,
                                "t_start": t_finish_end,
                                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_idle_gap, "x": 0.0, "y": 0.0}]
                            })
                        ent["actions"].extend([
                            {
                                "action_id": "fast_run",
                                "duration_sec": sprint_dur,
                                "loop_allowed": True,
                                "view": followup_view,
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
                                "duration_sec": freeze_dur,
                                "view": followup_view,
                                "t_start": round(t_act_start + f_act_dur, 3),
                                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(freeze_dur), "x": 0.0, "y": 0.0}]
                            }
                        ])
                        break
            else:
                # Follow-up player spawns at the Y height of the wall (wy0) or 16m edge and runs to rebound anchor
                spawn_y = round(float(wy0 if is_side_view else (855.0 if is_cross else wy0)), 2)
                if is_side_view:
                    spawn_x = round(float(wx0), 2)
                    dx = round(target_root_x - spawn_x, 2)
                    dy = round(target_root_y - spawn_y, 2)
                    dist = math.hypot(dx, dy)
                else:
                    spawn_x = float(target_root_x)
                    dx = 0.0
                    dy = round(target_root_y - spawn_y, 2)
                    dist = abs(dy)

                from pipeline.physics.player_physics import get_player_speed
                role_key = "striker" if followup_actor == "attacker" else "defender"
                run_speed = get_player_speed(role_key, bg_ctx)
                calc_dur = round(dist / max(10.0, run_speed), 3)
                sprint_dur = max(0.45, min(1.30, calc_dur))
                t_sprint_start = round(t_act_start - sprint_dur, 3)
                t_rebound_contact = round(t_act_start + f_contact_sec, 3)

                if followup_actor == "attacker":
                    cand_id = followup_player.strip()
                    excluded_players = {playbook.cast.shooter}
                    if is_cross and getattr(playbook.cast, "striker", None):
                        excluded_players.add(playbook.cast.striker)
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
                    f_kit_id = kit_id
                else:  # defender
                    cand_id = followup_player.strip()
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
                    f_kit_id = resolve_team_kit(playbook, "defending")

                spawn_scale = get_player_scale(spawn_y, bg_ctx)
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
                            "view": followup_view,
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
                            "duration_sec": freeze_dur,
                            "view": followup_view,
                            "t_start": round(t_act_start + f_act_dur, 3),
                            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(freeze_dur), "x": 0.0, "y": 0.0}]
                        }
                    ]
                }
                timeline["entities"].append(followup_entity)

            req_total = max(t_act_start + f_act_dur + freeze_dur, t_rebound_contact + 1.6) if followup_action in ("volley", "header") else (t_act_start + f_act_dur + freeze_dur)
            if req_total > total_duration:
                total_duration = round(req_total, 2)
                timeline["duration_sec"] = total_duration
                if "render" in timeline:
                    timeline["render"]["duration_sec"] = total_duration

                for ent in timeline["entities"]:
                    if ent.get("entity_id") == "player_shooter":
                        if ent.get("actions") and ent["actions"][-1].get("action_id") == "idle":
                            ent["actions"][-1]["duration_sec"] = max(1.0, round(total_duration - (shooter_idle_pre + free_kick_dur), 2))
                            if ent["actions"][-1].get("routes"):
                                ent["actions"][-1]["routes"] = [
                                    {"t": 0.0, "x": 0.0, "y": 0.0},
                                    {"t": float(ent["actions"][-1]["duration_sec"]), "x": 0.0, "y": 0.0}
                                ]
                    if is_cross and ent.get("entity_id") == "player_striker" and followup_actor != "striker":
                        if ent.get("actions") and ent["actions"][-1].get("action_id") == "idle":
                            ent_start = ent["actions"][-1].get("t_start", 0.0)
                            new_dur = round(total_duration - ent_start, 2)
                            if new_dur > 0:
                                ent["actions"][-1]["duration_sec"] = new_dur
                                ent["actions"][-1]["routes"] = [
                                    {"t": 0.0, "x": 0.0, "y": 0.0},
                                    {"t": float(new_dur), "x": 0.0, "y": 0.0}
                                ]
        else:
            t_rebound_contact = round(t_goal + 0.75, 3)

    if is_cross:
        _has_fk_rel = bool(locals().get("has_fk_relay", False) and locals().get("fk_relay_info"))
        if _has_fk_rel:
            _ri = fk_relay_info
            approach_segments = [
                {
                    "action": "idle",
                    "view": shooter_view,
                    "t_start": 0.0,
                    "t_end": t_kick,
                    "x0": ball_sx,
                    "y0": ball_sy,
                    "x1": ball_sx,
                    "y1": ball_sy,
                    "x_offset": 0.0,
                    "y_offset": 0.0,
                    "ground_y": ball_sy,
                    "visible": True,
                    "bounce_profile": "idle",
                    "z_index": idle_ball_z,
                },
                {
                    "action": shooter_action_id,
                    "view": shooter_view,
                    "t_start": t_kick,
                    "t_end": _ri["t_relay_contact"],
                    "x0": ball_sx,
                    "y0": ball_sy,
                    "x1": _ri["relay_contact_x"],
                    "y1": _ri["relay_px_y"],
                    "x0_log": x0,
                    "y0_log": y0,
                    "x1_log": _ri["relay_lx"],
                    "y1_log": _ri["relay_ly"],
                    "ground_y_start": ball_sy,
                    "ground_y_end": _ri["relay_px_y"],
                    "start_z_px": 0.0,
                    "end_z_px": _ri["relay_start_z_px"],
                    "visible": True,
                    "bounce_profile": "flank_arc",
                    "zenith_px": float(_fk_cfg.get("cross", {}).get("zenith_px", 240.0)) * 0.8,
                    "curve_px": (35.0 if (_ri["relay_contact_x"] > ball_sx) else -35.0),
                    "z_index": Z_BALL if is_front else 3400.0,
                },
                {
                    "action": _ri["relay_action"],
                    "view": _ri["relay_view"],
                    "t_start": _ri["t_relay_contact"],
                    "t_end": t_header_contact,
                    "x0": _ri["relay_contact_x"],
                    "y0": _ri["relay_px_y"],
                    "x1": header_contact_x,
                    "y1": px_target_y,
                    "x0_log": _ri["relay_lx"],
                    "y0_log": _ri["relay_ly"],
                    "x1_log": header_lx,
                    "y1_log": header_ly,
                    "ground_y_start": _ri["relay_px_y"],
                    "ground_y_end": px_target_y,
                    "start_z_px": _ri["relay_start_z_px"],
                    "end_z_px": abs(dy_contact),
                    "visible": True,
                    "bounce_profile": "flank_arc",
                    "zenith_px": max(0.0, _ri["relay_zenith_px"]),
                    "z_index": Z_BALL if is_front else 3400.0,
                },
            ]
            from pipeline.resolvers.deadball_relay import build_deadball_relay_entity
            timeline["entities"].append(
                build_deadball_relay_entity(
                    _ri,
                    playbook=playbook,
                    pitch=pitch,
                    bg_ctx=bg_ctx,
                    view_id=view_id,
                    is_front=is_front,
                    is_away_goal=is_away_goal,
                    atk_kit_id=kit_id,
                    total_duration=total_duration,
                    fps=fps,
                    project_root=base_dir,
                )
            )
            timeline.setdefault("world_positions", {})["t_relay_contact"] = round(_ri["t_relay_contact"], 3)
        else:
            approach_segments = [
                {
                    "action": "idle",
                    "view": shooter_view,
                    "t_start": 0.0,
                    "t_end": t_kick,
                    "x0": ball_sx,
                    "y0": ball_sy,
                    "x1": ball_sx,
                    "y1": ball_sy,
                    "x_offset": 0.0,
                    "y_offset": 0.0,
                    "ground_y": ball_sy,
                    "visible": True,
                    "bounce_profile": "idle",
                    "z_index": idle_ball_z
                },
                {
                    "action": shooter_action_id,
                    "view": shooter_view,
                    "t_start": t_kick,
                    "t_end": t_header_contact,
                    "x0": ball_sx,
                    "y0": ball_sy,
                    "x1": header_contact_x,
                    "y1": px_target_y,
                    "x0_log": x0,
                    "y0_log": y0,
                    "x1_log": header_lx,
                    "y1_log": header_ly,
                    "ground_y_start": ball_sy,
                    "ground_y_end": px_target_y,
                    "end_z_px": abs(dy_contact),
                    "visible": True,
                    "bounce_profile": "flank_arc",
                    "zenith_px": float(_fk_cfg.get("cross", {}).get("zenith_px", 320.0)),
                    "curve_px": (float(_fk_cfg.get("cross", {}).get("curve_px", 45.0)) if (header_contact_x > ball_sx) else -float(_fk_cfg.get("cross", {}).get("curve_px", 45.0))),
                    "z_index": Z_BALL if is_front else 3400.0
                }
            ]

        shot_context = {
            "t_cross_kick": t_kick,
            "cross_flight_dur": cross_flight_dur,
            "goal_mid_x": goal_mid_x,
            "t_kick": t_header_contact,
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
            "is_cross": True,
            "gk_goal_delay": float(_fk_timing.get("gk_goal_delay_sec", 0.15)),
            "gk_view": gk_view,
            "gk_base_x": float(gk_base_s[0]),
            "gk_base_y": float(gk_base_s[1]),
            "ball_tx": ball_tx,
            "ball_ty": ball_ty,
            "ball_tx_low": bt.get("ball_tx_low", ball_tx),
            "ball_ty_low": bt.get("ball_ty_low", ball_ty),
            "is_foreground_shot": bt.get("is_foreground_shot", False),
            "ball_sx": header_contact_x,
            "ball_sy": header_contact_y,
            "ball_sy_ground": px_target_y,
            "zenith_meters": 0.5,
            "lateral_offset_logical": 0.0,
            "apex_p": 0.5,
            "spin_degrees": 720.0,
            "approach_segments": approach_segments,
            "playbook_type": "freekick",
            "block_direction": getattr(playbook, "block_direction", "ins_feld"),
            "has_followup": getattr(playbook, "has_followup", False),
            "followup_actor": followup_actor,
            "followup_action": getattr(playbook, "followup_action", "volley"),
            "followup_target": followup_target_str if (block_dir == "ins_feld" and has_followup) else "",
            "f_ball_tx": f_ball_tx if (block_dir == "ins_feld" and has_followup) else ball_tx,
            "f_ball_ty": f_ball_ty if (block_dir == "ins_feld" and has_followup) else ball_ty,
            "f_ball_ty_low": f_ball_ty_low if (block_dir == "ins_feld" and has_followup) else bt.get("ball_ty_low", ball_ty),
            "followup_flight_duration": followup_flight_dur,
            "rebound_anchor": getattr(playbook, "rebound_anchor", None),
            "rebound_target_height_z": rebound_target_height_z if (block_dir == "ins_feld" and has_followup) else None,
            "rebound_cfg": _fk_cfg.get("rebound", {}),
            "t_rebound_contact": t_rebound_contact if not playbook.is_goal else (t_goal + 0.75),
            "target_world_3d": shared_target_world,
        }
    elif is_layoff:
        approach_segments = [
            {
                "action": "idle",
                "view": shooter_view,
                "t_start": 0.0,
                "t_end": t_layoff,
                "x0": orig_ball_sx,
                "y0": orig_ball_sy,
                "x1": orig_ball_sx,
                "y1": orig_ball_sy,
                "x_offset": 0.0,
                "y_offset": 0.0,
                "ground_y": orig_ball_sy,
                "visible": True,
                "bounce_profile": "idle",
                "z_index": idle_ball_z
            },
            {
                "action": pass_action_id,
                "view": shooter_view,
                "t_start": t_layoff,
                "t_end": t_kick,
                "x0": orig_ball_sx,
                "y0": orig_ball_sy,
                "x1": shot_ball_sx,
                "y1": shot_ball_sy,
                "x_offset": 0.0,
                "y_offset": 0.0,
                "ground_y": shot_ball_sy,
                "ground_y_start": orig_ball_sy,
                "ground_y_end": shot_ball_sy,
                "visible": True,
                "bounce_profile": "idle",
                "z_index": idle_ball_z
            }
        ]

        shot_context = {
            "t_kick": t_kick,
            "flight_duration": t_flight,
            "target_side": target_side,
            "is_high": bt["is_high"],
            "is_corner": is_corner,
            "total_duration": total_duration,
            "is_front": is_front,
            "gk_fake_side_step": getattr(playbook, "gk_fake_side_step", True),
            "gk_speculate_side": getattr(playbook, "gk_speculate_side", "auto"),
            "force_correct": True,
            "is_away": is_away_goal,
            "gk_view": gk_view,
            "gk_base_x": float(gk_base_s[0]),
            "gk_base_y": float(gk_base_s[1]),
            "ball_tx": ball_tx,
            "ball_ty": ball_ty,
            "ball_tx_low": bt.get("ball_tx_low", ball_tx),
            "ball_ty_low": bt.get("ball_ty_low", ball_ty),
            "is_foreground_shot": bt.get("is_foreground_shot", False),
            "x0": shot_x0,
            "y0": shot_y0,
            "ball_sx": shot_ball_sx,
            "ball_sy": shot_ball_sy,
            "zenith_meters": (
                max(zenith_meters, 2.85)
                if (num_wall > 0 and bt.get("is_high", False) and traj_key in ("curveshoot", "power"))
                else zenith_meters
            ),
            "is_free_kick_over_wall": bool(num_wall > 0 and bt.get("is_high", False)),
            "lateral_offset_logical": lat_offset,
            "apex_p": apex_p,
            "spin_degrees": spin,
            "curve_multiplier": 1.0,
            "curve_dir": (-1.0 if shooter_foot in ["right", "r"] else 1.0) if getattr(playbook, "ball_trajectory", "curveshoot") == "curveshoot" else 0.0,
            "approach_segments": approach_segments,
            "is_cross": False,
            "is_layoff": True,
            "gk_goal_delay": float(_fk_timing.get("gk_goal_delay_sec", 0.15)),
            "playbook_type": "freekick",
            "block_direction": getattr(playbook, "block_direction", "ins_feld"),
            "has_followup": getattr(playbook, "has_followup", False),
            "followup_actor": getattr(playbook, "followup_actor", "attacker"),
            "followup_action": getattr(playbook, "followup_action", "volley"),
            "followup_target": followup_target_str if (block_dir == "ins_feld" and has_followup) else "",
            "f_ball_tx": f_ball_tx if (block_dir == "ins_feld" and has_followup) else ball_tx,
            "f_ball_ty": f_ball_ty if (block_dir == "ins_feld" and has_followup) else ball_ty,
            "f_ball_ty_low": f_ball_ty_low if (block_dir == "ins_feld" and has_followup) else bt.get("ball_ty_low", ball_ty),
            "followup_flight_duration": followup_flight_dur,
            "rebound_anchor": getattr(playbook, "rebound_anchor", None),
            "rebound_target_height_z": rebound_target_height_z if (block_dir == "ins_feld" and has_followup) else None,
            "rebound_cfg": _fk_cfg.get("rebound", {}),
            "t_rebound_contact": t_rebound_contact if not playbook.is_goal else (t_goal + 0.75),
            "target_world_3d": shared_target_world,
        }
    else:
        approach_segments = [
            {
                "action": "idle",
                "view": shooter_view,
                "t_start": 0.0,
                "t_end": t_kick,
                "x0": ball_sx,
                "y0": ball_sy,
                "x1": ball_sx,
                "y1": ball_sy,
                "x_offset": 0.0,
                "y_offset": 0.0,
                "ground_y": ball_sy,
                "visible": True,
                "bounce_profile": "idle",
                "z_index": idle_ball_z
            }
        ]

        shot_context = {
            "t_kick": t_kick,
            "flight_duration": t_flight,
            "target_side": target_side,
            "is_high": bt["is_high"],
            "is_corner": is_corner,
            "total_duration": total_duration,
            "is_front": is_front,
            "gk_fake_side_step": getattr(playbook, "gk_fake_side_step", True),
            "gk_speculate_side": getattr(playbook, "gk_speculate_side", "auto"),
            "force_correct": True,
            "is_away": is_away_goal,
            "gk_view": gk_view,
            "gk_base_x": float(gk_base_s[0]),
            "gk_base_y": float(gk_base_s[1]),
            "ball_tx": ball_tx,
            "ball_ty": ball_ty,
            "ball_tx_low": bt.get("ball_tx_low", ball_tx),
            "ball_ty_low": bt.get("ball_ty_low", ball_ty),
            "is_foreground_shot": bt.get("is_foreground_shot", False),
            "x0": x0,
            "y0": y0,
            "ball_sx": ball_sx,
            "ball_sy": ball_sy,
            "zenith_meters": (
                max(zenith_meters, 2.85)
                if (num_wall > 0 and bt.get("is_high", False) and traj_key in ("curveshoot", "power"))
                else zenith_meters
            ),
            "is_free_kick_over_wall": bool(num_wall > 0 and bt.get("is_high", False)),
            "lateral_offset_logical": lat_offset,
            "apex_p": apex_p,
            "spin_degrees": spin,
            "curve_multiplier": 1.0,
            "curve_dir": (-1.0 if shooter_foot in ["right", "r"] else 1.0) if getattr(playbook, "ball_trajectory", "curveshoot") == "curveshoot" else 0.0,
            "approach_segments": approach_segments,
            "is_cross": False,
            "gk_goal_delay": float(_fk_timing.get("gk_goal_delay_sec", 0.15)),
            "playbook_type": "freekick",
            "block_direction": getattr(playbook, "block_direction", "ins_feld"),
            "has_followup": getattr(playbook, "has_followup", False),
            "followup_actor": getattr(playbook, "followup_actor", "attacker"),
            "followup_action": getattr(playbook, "followup_action", "volley"),
            "followup_target": followup_target_str if (block_dir == "ins_feld" and has_followup) else "",
            "f_ball_tx": f_ball_tx if (block_dir == "ins_feld" and has_followup) else ball_tx,
            "f_ball_ty": f_ball_ty if (block_dir == "ins_feld" and has_followup) else ball_ty,
            "f_ball_ty_low": f_ball_ty_low if (block_dir == "ins_feld" and has_followup) else bt.get("ball_ty_low", ball_ty),
            "followup_flight_duration": followup_flight_dur,
            "rebound_anchor": getattr(playbook, "rebound_anchor", None),
            "rebound_target_height_z": rebound_target_height_z if (block_dir == "ins_feld" and has_followup) else None,
            "rebound_cfg": _fk_cfg.get("rebound", {}),
            "t_rebound_contact": t_rebound_contact if not playbook.is_goal else (t_goal + 0.75),
            "target_world_3d": shared_target_world,
        }

    if _fk_is_miss_outcome:
        shot_context["ball_tx"] = ball_tx
        shot_context["ball_ty"] = ball_ty
        shot_context["is_miss"] = True
        shot_context["miss_outcome"] = _fk_raw_outcome
        shot_context["gk_behavior"] = "stay_on_line"
        shot_context["block_direction"] = "ueber_tor" if _fk_raw_outcome == "miss_over" else "neben_tor"

    gk_entity, ball_impact = resolve_goalkeeper(playbook, shot_context, pitch, bg_ctx)
    if not playbook.is_goal and block_dir == "ins_feld" and has_followup:
        from pipeline.resolvers.gk_resolver import sanitize_gk_entity_timeline
        gk_entity = sanitize_gk_entity_timeline(gk_entity, total_duration)
    
    # Mauer-Check für Block: Die Mauer steht zwischen Schütze und dem rechten/linken Eck.
    # Wenn der Ball geblockt wird, muss er evtl. am Block_Bounce Y abprallen.
    # Dies ist in resolve_shot_physics bereits als Fallback (goal_bounce_y) gelöst.
    
    timeline["entities"].append(gk_entity)

    if "props" not in timeline:
        timeline["props"] = []
    fps = traj_data.get("fps", 30.0)
    ball_props = resolve_shot_physics(
        playbook=playbook,
        shot_context=shot_context,
        ball_impact=ball_impact,
        bg_ctx=bg_ctx,
        pitch=pitch,
        fps=fps
    )

    timeline["props"].extend(ball_props)
    
    timeline["render"] = timeline.get("render", {})
    # Entfernungstext wurde absichtlich aus dem UI-Overlay entfernt
    timeline["render"]["aspect_ratio"] = getattr(playbook, "aspect_ratio", "9:16")
    
    # ── Camera Track & Dynamic Director (SSOT) ──
    _fk_cam = _fk_cfg.get("camera", {})
    def_zoom = float(_fk_cam.get("default_zoom_9_16", 1.75))
    raw_zoom = getattr(playbook, "zoom_strength", None)
    if raw_zoom is not None and float(raw_zoom) > 0.0:
        zoom_strength = float(raw_zoom)
        if abs(zoom_strength - 1.25) < 0.01:
            zoom_strength = def_zoom
    else:
        zoom_strength = def_zoom

    cam_mode = getattr(playbook, "camera_mode", "dynamic").lower()
    timeline["camera_mode"] = cam_mode
    is_static = (cam_mode == "static")

    is_high = ("high" in target_lower or "corner" in target_lower)
    target_side = "left" if "left" in target_lower else ("right" if "right" in target_lower else "middle")

    # 1. Goal Impact Framing
    if is_side_view:
        from pipeline.core.camera_3d import get_side_view_anchors

        _gc_side = get_side_view_anchors("away" if is_away_goal else "home")["goal_center"]
        goal_x_side = float(_gc_side["x"])
        pan_x_side = -float(_fk_cam.get("side_view_pan_x", -120.0)) if is_away_goal else float(_fk_cam.get("side_view_pan_x", -120.0))
        impact_cam_x = round(goal_x_side + pan_x_side, 2)
        impact_cam_y = round(float(_gc_side["y"]) - 60.0 + (float(_fk_cam.get("target_pan_y_px", -45.0)) if is_high else 0.0), 2)
        if is_cross:
            smart_x, smart_y = calculate_smart_camera_framing(
                ball_x=ball_sx,
                ball_y=ball_sy,
                target_x=px_target_x,
                target_y=px_target_y,
                shooter_spawn_x=s_off_x,
                shooter_spawn_y=s_off_y,
                zoom=zoom_strength,
                bg_ctx=bg_ctx,
                cam_cfg=_fk_cam,
                aspect_ratio=timeline["render"]["aspect_ratio"],
                is_side_view=True
            )
        else:
            smart_x, smart_y = calculate_smart_camera_framing(
                ball_x=ball_sx,
                ball_y=ball_sy,
                target_x=goal_x_side,
                target_y=863.5,
                shooter_spawn_x=s_off_x,
                shooter_spawn_y=s_off_y,
                zoom=zoom_strength,
                bg_ctx=bg_ctx,
                cam_cfg=_fk_cam,
                aspect_ratio=timeline["render"]["aspect_ratio"],
                is_side_view=True
            )
        base_cam_x = smart_x
        base_cam_y = smart_y
    else:
        goal_center_x = float(pitch.goal_targets.get("goal_middle", {}).get("x", 1280.0))
        goal_center_y = float(_fk_cam.get("front_view_center_y", 745.0))
        corner_pan_x = float(_fk_cam.get("corner_pan_x_px", 100.0)) + (35.0 if getattr(playbook, "ball_trajectory", "power") == "curveshoot" else 0.0)
        target_pan_y = float(_fk_cam.get("target_pan_y_px", -45.0))

        if "left" in target_lower or target_side == "left":
            pan_x = -corner_pan_x
        elif "right" in target_lower or target_side == "right":
            pan_x = corner_pan_x
        else:
            pan_x = 0.0

        pan_y = target_pan_y if (is_high or "corner" in target_lower or "high" in target_lower) else (target_pan_y * 0.5)
        impact_cam_x = round(goal_center_x + pan_x, 2)
        impact_cam_y = round(goal_center_y + pan_y, 2)

        if is_cross:
            smart_x, smart_y = calculate_smart_camera_framing(
                ball_x=ball_sx,
                ball_y=ball_sy,
                target_x=px_target_x,
                target_y=px_target_y,
                shooter_spawn_x=s_off_x,
                shooter_spawn_y=s_off_y,
                zoom=zoom_strength,
                bg_ctx=bg_ctx,
                cam_cfg=_fk_cam,
                aspect_ratio=timeline["render"]["aspect_ratio"]
            )
            base_cam_x = smart_x
            base_cam_y = smart_y
        else:
            smart_x, smart_y = calculate_smart_camera_framing(
                ball_x=ball_sx,
                ball_y=ball_sy,
                target_x=goal_center_x,
                target_y=goal_center_y,
                shooter_spawn_x=s_off_x,
                shooter_spawn_y=s_off_y,
                zoom=zoom_strength,
                bg_ctx=bg_ctx,
                cam_cfg=_fk_cam,
                aspect_ratio=timeline["render"]["aspect_ratio"]
            )
            base_cam_x = smart_x
            base_cam_y = smart_y

    if is_cross:
        t_goal = round(t_header_contact + finish_flight_dur, 3)
    else:
        t_goal = round(t_kick + t_flight, 3)
    t_celebrate_start = round(t_goal + float(_fk_timing.get("post_goal_tail_sec", 0.5)), 2)

    impact_hold = float(_fk_cam.get("impact_hold_sec", 0.25))
    impact_zoom = round(zoom_strength + float(_fk_cam.get("impact_zoom_boost", 0.08)), 2)
    t_impact_end = round(t_goal + impact_hold, 2)

    if not is_cross:
        # Direktschuss aufs Tor
        if is_static:
            timeline["compensate_target_depth"] = False
            timeline["camera_track"] = [
                {"t": 0.0, "x": base_cam_x, "y": base_cam_y, "zoom": zoom_strength, "ease": "linear"},
                {"t": total_duration, "x": base_cam_x, "y": base_cam_y, "zoom": zoom_strength, "ease": "linear"}
            ]
        else:
            timeline["compensate_target_depth"] = True
            t_hold_until = round(t_kick + 0.05, 3)
            cam_track = [
                # Phase 1: Pre-Kick Fokus felsenfest auf Schütze (pin_camera verhindert vorzeitiges Wegschwenken!)
                {"t": 0.0, "x": base_cam_x, "y": base_cam_y, "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                {"t": t_hold_until, "x": base_cam_x, "y": base_cam_y, "zoom": zoom_strength, "ease": "ease_out", "pin_camera": True},
                # Phase 2: Sanfter Pan mit dem Ballflug zur Zielecke
                {"t": round(t_goal, 3), "x": impact_cam_x, "y": impact_cam_y, "zoom": impact_zoom, "ease": "linear"},
                # Impact Hold beim Einschlag
                {"t": t_impact_end, "x": impact_cam_x, "y": impact_cam_y, "zoom": impact_zoom, "ease": "ease_in_out"}
            ]
            if playbook.is_goal and impact_hold >= 0.15:
                # Subtiler Kamera-Impact Shake (Mikro-Ruckeln beim Einschlag im Netz für Wucht & Dynamik)
                cam_track.extend([
                    {"t": round(t_goal + 0.04, 3), "x": round(impact_cam_x + 3.5, 2), "y": round(impact_cam_y - 4.0, 2), "zoom": impact_zoom, "ease": "linear"},
                    {"t": round(t_goal + 0.08, 3), "x": round(impact_cam_x - 3.0, 2), "y": round(impact_cam_y + 3.0, 2), "zoom": impact_zoom, "ease": "linear"},
                    {"t": round(t_goal + 0.13, 3), "x": round(impact_cam_x + 2.0, 2), "y": round(impact_cam_y - 2.0, 2), "zoom": impact_zoom, "ease": "linear"},
                    {"t": round(t_goal + 0.18, 3), "x": round(impact_cam_x - 1.0, 2), "y": round(impact_cam_y + 1.0, 2), "zoom": impact_zoom, "ease": "linear"},
                ])
                cam_track.sort(key=lambda k: k["t"])
            # Phase 3: Rebound / Follow-Up oder Jubellauf
            if not playbook.is_goal and block_dir == "ins_feld" and has_followup:
                cam_track.append({
                    "t": round(t_act_start, 3),
                    "x": reb_x,
                    "y": reb_y - 25.0,
                    "zoom": zoom_strength + 0.15,
                    "ease": "ease_in_out"
                })
                if followup_action in ("volley", "header"):
                    t_f_goal = round(t_rebound_contact + 0.50, 3)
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
                    bottom_margin_pct=float(_fk_cam.get("smart_framing_bottom_margin_pct", 0.12)),
                    aspect_ratio=timeline["render"]["aspect_ratio"]
                )
                target_entity = "player_shooter" if playbook.is_goal else "player_gk"
                cam_track.append({
                    "t": t_celebrate_start,
                    "target_id": target_entity,
                    "offset_x": 0.0,
                    "offset_y": cel_offset_y,
                    "zoom": zoom_strength,
                    "ease": "linear",
                    "continuous_follow": True
                })
            timeline["camera_track"] = cam_track
    else:
        # Freistoß-Flanke mit Kopfball / Volley im 16er
        box_cam_x = round(px_target_x, 2)
        box_cam_y = round(px_target_y - 40.0, 2)

        if is_static:
            timeline["compensate_target_depth"] = False
            timeline["camera_track"] = [
                {"t": 0.0, "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "linear"},
                {"t": total_duration, "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "linear"}
            ]
        else:
            timeline["compensate_target_depth"] = True
            t_hold_until = round(t_kick + 0.05, 3)
            cam_track = [
                # Phase 1: Fokus felsenfest auf Flankengeber bis nach dem Schusskontakt (kein Off-Screen-Abschuss!)
                {"t": 0.0, "x": base_cam_x, "y": base_cam_y, "zoom": zoom_strength, "ease": "linear", "pin_camera": True},
                {"t": t_hold_until, "x": base_cam_x, "y": base_cam_y, "zoom": zoom_strength, "ease": "ease_in_out", "pin_camera": True},
                # Phase 2: Weiche Gleitfahrt in den Strafraum zum Abnehmer
                {"t": round(t_header_contact, 3), "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "linear"},
                # Phase 3: Pan vom Kopfball-Kontakt zur Torecke
                {"t": round(t_goal, 3), "x": impact_cam_x, "y": impact_cam_y, "zoom": impact_zoom, "ease": "linear"},
                # Impact Hold
                {"t": t_impact_end, "x": impact_cam_x, "y": impact_cam_y, "zoom": impact_zoom, "ease": "ease_in_out"}
            ]
            # Phase 4: Rebound / Follow-Up oder Striker Jubel
            if not playbook.is_goal and block_dir == "ins_feld" and has_followup:
                cam_track.append({
                    "t": round(t_act_start, 3),
                    "x": reb_x,
                    "y": reb_y - 25.0,
                    "zoom": zoom_strength + 0.15,
                    "ease": "ease_in_out"
                })
                if followup_action in ("volley", "header"):
                    t_f_goal = round(t_rebound_contact + 0.50, 3)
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
                    bottom_margin_pct=float(_fk_cam.get("smart_framing_bottom_margin_pct", 0.12)),
                    aspect_ratio=timeline["render"]["aspect_ratio"]
                )
                target_entity = "player_striker" if playbook.is_goal else "player_gk"
                cam_track.append({
                    "t": t_celebrate_start,
                    "target_id": target_entity,
                    "offset_x": 0.0,
                    "offset_y": cel_offset_y,
                    "zoom": zoom_strength,
                    "ease": "linear",
                    "continuous_follow": True
                })
            timeline["camera_track"] = cam_track

    if getattr(playbook, "aspect_ratio", "9:16") == "16:9":
        timeline.pop("camera_track", None)
        timeline["compensate_target_depth"] = False
    if getattr(playbook, "tts_enabled", False):
        try:
            from pipeline.audio_helpers import (
                resolve_player_display_name,
                generate_intro_text,
                generate_outcome_text,
                generate_tts,
            )
            _players_dir = base_dir / "config" / "players"
            _voice_id = getattr(playbook, "tts_voice_id", "IKne3meq5aSn9XLyUdCD")
            _audio_dir = base_dir / "output" / "audio"

            _shooter_name = getattr(playbook, "shooter_name", "").strip() or \
                            resolve_player_display_name(playbook.cast.shooter, _players_dir)
            _gk_name = getattr(playbook, "gk_name", "").strip() or \
                        resolve_player_display_name(playbook.cast.gk, _players_dir)

            _audio_entries = []

            _intro_text = getattr(playbook, "tts_intro_text", "").strip() or \
                          generate_intro_text(
                              shooter_name=_shooter_name,
                              distance=float(getattr(playbook, "distance", dist_m)),
                          )
            _intro_path = _audio_dir / f"tts_intro_{playbook.out_name}.mp3"
            _intro_mp3 = generate_tts(_intro_text, _intro_path, voice_id=_voice_id)
            if _intro_mp3:
                _audio_entries.append({"src": _intro_mp3.replace("\\", "/"), "t_start": 0.0})

            _outcome_t = t_goal
            _outcome_text = getattr(playbook, "tts_outcome_text", "").strip() or \
                            generate_outcome_text(
                                is_goal=playbook.is_goal,
                                gk_name=_gk_name,
                            )
            _outcome_path = _audio_dir / f"tts_outcome_{playbook.out_name}.mp3"
            _outcome_mp3 = generate_tts(_outcome_text, _outcome_path, voice_id=_voice_id)
            if _outcome_mp3:
                _audio_entries.append({"src": _outcome_mp3.replace("\\", "/"), "t_start": _outcome_t})

            if _audio_entries:
                timeline["audio"] = _audio_entries

        except Exception as _tts_err:
            pass

    audio_obj = getattr(playbook, "audio", None)
    if audio_obj:
        timeline["audio_settings"] = audio_obj.model_dump() if hasattr(audio_obj, "model_dump") else (audio_obj.dict() if hasattr(audio_obj, "dict") else dict(audio_obj))
    else:
        timeline["audio_settings"] = {
            "enabled": getattr(playbook, "audio_enabled", True),
            "ambient_volume": getattr(playbook, "ambient_volume", 0.22),
            "sfx_volume": getattr(playbook, "sfx_volume", 0.8),
            "is_muted": False
        }

    is_followup_goal = bool(
        (not playbook.is_goal)
        and gk_behavior == "block"
        and block_dir == "ins_feld"
        and has_followup
        and followup_actor in ("shooter", "striker", "attacker")
    )
    if playbook.is_goal or is_followup_goal:
        scoring_team = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "")
        if not scoring_team:
            scoring_team = "home" if not is_away_goal else "away"

        if is_followup_goal and followup_actor == "attacker" and followup_player.strip():
            scorer_entity_id = f"player_{followup_actor}"
            scoring_pid = followup_player.strip()
        elif is_cross:
            scorer_entity_id = "player_striker"
            scoring_pid = getattr(playbook.cast, "striker", "") or "player_striker"
        else:
            scorer_entity_id = "player_shooter"
            scoring_pid = getattr(playbook.cast, "shooter", "") or "player_shooter"
        if has_followup and followup_actor == "attacker" and not is_followup_goal:
            scorer_entity_id = f"player_{followup_actor}"
            scoring_pid = followup_player.strip() or getattr(playbook.cast, "striker", "") or getattr(playbook.cast, "shooter", "") or scorer_entity_id

        target_gx = 52.5 if (is_side_view and is_away_goal) else -52.5
        if is_followup_goal:
            dist_m = 7.5
            finish_lbl = "NACHSCHUSS"
            eff_t_goal = round(t_rebound_contact + 0.45, 3)
            eff_target = getattr(playbook, "followup_target", None) or getattr(playbook, "target", "goal_left_corner")
        elif is_cross:
            shot_lx, shot_ly = header_lx, header_ly
            finish_lbl = "KOPFBALL" if getattr(playbook, "finish_type", getattr(playbook, "cross_finish", "header")) == "header" else "DIREKTABNAHME"
            dist_m = round(math.hypot(target_gx - shot_lx, 0.0 - shot_ly), 1)
            eff_t_goal = round(t_goal, 3)
            eff_target = getattr(playbook, "target", "goal_left_corner")
        else:
            shot_lx, shot_ly = x0, y0
            finish_lbl = "FREISTOSS"
            dist_m = round(math.hypot(target_gx - shot_lx, 0.0 - shot_ly), 1)
            eff_t_goal = round(t_goal, 3)
            eff_target = getattr(playbook, "target", "goal_left_corner")

        _fk_ge = {
            "is_goal": True,
            "is_rebound": is_followup_goal,
            "t_goal": eff_t_goal,
            "t_shot": round(t_header_contact if is_cross else t_kick, 3),
            "target": eff_target,
            "scoring_team": scoring_team,
            "scorer_id": scorer_entity_id,
            "scoring_player": scoring_pid,
            "distance_m": dist_m,
            "finish_label": finish_lbl,
        }
        if is_cross and bool(locals().get("has_fk_relay", False)) and locals().get("fk_relay_info"):
            _rel_aid = str(fk_relay_info.get("relay_actor_id") or "").strip()
            if _rel_aid and _rel_aid != scoring_pid:
                _fk_ge["assist_id"] = _rel_aid
                _fk_ge["assist_name"] = _rel_aid
        timeline["goal_event"] = _fk_ge
        if "render" in timeline:
            timeline["render"]["goal_event"] = timeline["goal_event"]
    elif _fk_is_miss_outcome:
        timeline["goal_event"] = {
            "is_goal": False,
            "outcome": _fk_raw_outcome,
            "t_goal": round(t_goal, 3),
            "t_shot": round(t_header_contact if is_cross else t_kick, 3),
            "target": getattr(playbook, "target", "goal_left_corner"),
            "scoring_team": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
            "scoring_player": getattr(playbook.cast, "striker", None) or getattr(playbook.cast, "shooter", ""),
        }
        if "render" in timeline:
            timeline["render"]["goal_event"] = timeline["goal_event"]

    if getattr(playbook, "defender_matchups", None):
        from pipeline.resolvers.defender_matchup import attach_defender_matchups_to_timeline
        attach_defender_matchups_to_timeline(
            timeline, playbook, pitch, view_id=view_id, is_front=is_front,
            is_away_goal=is_away_goal, total_duration=total_duration,
        )

    from pipeline.resolvers.defense_behavior import attach_defense_behavior_to_timeline
    _fk_delivery = str(getattr(playbook, "delivery_type", "direct_shot") or "direct_shot").strip().lower()
    _fk_sp_type = "freekick_cross" if _fk_delivery == "cross" else "freekick_direct"
    attach_defense_behavior_to_timeline(
        timeline, playbook, pitch, view_id=view_id, is_front=is_front,
        is_away_goal=is_away_goal, total_duration=total_duration,
        set_piece_type=_fk_sp_type,
        t_kick=float(t_kick),
    )

    if getattr(playbook, "ambient_crowd", "off") != "off":
        from pipeline.resolvers.ambient_actors import inject_ambient_actors
        inject_ambient_actors(timeline, playbook, pitch, bg_ctx)

    # SSOT 9.15m & Schusskorridor-Schutz für alle Nicht-Mauer-Verteidiger vor t_kick
    try:
        from pipeline.resolvers.open_play.set_pieces import enforce_free_kick_915m_clearance
        _fk_gx = 52.5 if (is_side_view and is_away_goal) else -52.5
        enforce_free_kick_915m_clearance(
            timeline.get("entities", []),
            fk_pos=(float(orig_ball_sx), float(orig_ball_sy)),
            t_kick=float(t_kick),
            defending_club=str(def_club or ""),
            pitch=pitch,
            goal_x=_fk_gx,
        )
    except Exception:
        pass

    from pipeline.core.action_hubs import insert_hub_bridges_into_timeline
    return insert_hub_bridges_into_timeline(timeline)
