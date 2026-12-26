from typing import Any, Dict, List
import math
from pathlib import Path
from pipeline.core.common import Z_BALL, Z_GK, Z_SHOOTER
from pipeline.physics.ball_physics import get_ball_scale, generate_ball_dribble_keys, generate_ball_approach_keys

def resolve_shot_physics(
    playbook: Any,
    shot_context: Dict[str, Any],
    ball_impact: Dict[str, Any],
    bg_ctx: Dict[str, Any],
    pitch: Any = None,
    fps: float = 30.0
) -> Dict[str, Any]:
    """
    Berechnet die Ballphysik (Flug + Abpraller/Rollen) basierend auf Keyframes.
    Gibt ein vollständiges Prop-Objekt für die Timeline zurück, das in FFmpeg via
    ffmpeg_expr.py als animiertes Bild eingefügt werden kann, inkl. routes/anim.
    """
    total_duration = float(shot_context.get("total_duration", 6.0))
    total_frames = int(total_duration * fps)
    is_away = bool(shot_context.get("is_away", False))
    
    t_kick = shot_context.get("t_kick", 0.0)
    t_goal = ball_impact.get("t_goal", shot_context.get("t_goal", t_kick + 1.3))
    t_flight = t_goal - t_kick
    is_goal_val = shot_context.get("is_goal", getattr(playbook, 'is_goal', False if getattr(playbook, 'outcome', '') in ('gk_catch', 'miss') else True))
    
    import json, pathlib
    _cfg_root = pathlib.Path(__file__).parents[3] / "config"
    _ball_and_shots = json.loads(
        (_cfg_root / "engine" / "ball_and_shots.json").read_text(encoding="utf-8-sig")
    )
    _ball_cfg = _ball_and_shots.get("ball_render_defaults", {})
    _ball_scale_factor   = float(_ball_cfg.get("scale_factor", 1.0))
    _ball_approach_scale = float(_ball_cfg.get("approach_scale", 1.0))
    _use_projection      = bool(_ball_cfg.get("use_projection_scale", True))
    
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower() if bg_ctx else False
    use_proj_for_view = _use_projection
    
    ball_sx = shot_context.get("ball_sx", 960.0)
    ball_sy = shot_context.get("ball_sy", 773.0)
    ball_tx = ball_impact.get("ball_tx", shot_context.get("ball_tx", 960.0))
    ball_ty = ball_impact.get("ball_ty", shot_context.get("ball_ty", 697.1))
    ball_tx_low = shot_context.get("ball_tx_low", ball_tx)
    ball_ty_low = shot_context.get("ball_ty_low")
    if ball_ty_low is None:
        if not is_side_view and pitch and hasattr(pitch, "goal_targets") and pitch.goal_targets:
            ball_ty_low = float(pitch.goal_targets.get("center_low", {}).get("y", 706.5))
        else:
            ball_ty_low = ball_ty

    ball_sy_ground = shot_context.get("ball_sy_ground", ball_sy)
    scale_start  = get_ball_scale(ball_sy_ground, bg_ctx)
    scale_target = get_ball_scale(ball_ty_low, bg_ctx)
    
    zenith_meters = float(shot_context.get("zenith_meters", 2.0))
    lat_offset = float(shot_context.get("lateral_offset_logical", 0.0))
    apex_p = float(shot_context.get("apex_p", 0.5))
    spin = float(shot_context.get("spin_degrees", 1440.0))
    
    if apex_p <= 0.0 or apex_p >= 1.0:
        apex_p = 0.5
    apex_a = apex_p / (1.0 - apex_p)
    
    curve_intensity = abs(lat_offset) * shot_context.get("curve_multiplier", 1.0)
    curve_dir = shot_context.get("curve_dir", 1.0)
    cp_max = curve_intensity * curve_dir
    
    t_drop = ball_impact.get("t_drop", t_goal + 0.3)
    
    is_high = shot_context.get("is_high", False)
    target_side = shot_context.get("target_side", "center")
    
    is_foreground_shot = shot_context.get("is_foreground_shot", False)

    # Dynamic logical vectors and scales using Pitch
    goal_lx = (52.5 if shot_context.get("is_away", False) else -52.5) if is_side_view else -52.5
    
    pixels_per_meter_z = 34.0
    cp_x_dir, cp_y_dir = 1.0, 0.0
    bounce_out_x, bounce_out_y = 0.0, 50.0
    roll_out_x, roll_out_y = 0.0, 100.0
    
    if pitch:
        # 1. Height Scale (Z) using Goal Width
        lp = pitch.anchors.get("left_post_goal_line")
        rp = pitch.anchors.get("right_post_goal_line")
        if lp and rp:
            gw = math.hypot(rp["x"] - lp["x"], rp["y"] - lp["y"])
        else:
            pL = pitch.logical_to_screen(goal_lx, 3.66)
            pR = pitch.logical_to_screen(goal_lx, -3.66)
            gw = math.hypot(pL[0] - pR[0], pL[1] - pR[1])
        if gw < 10.0: gw = 250.0
        is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()
        if is_side_view:
            pixels_per_meter_z = 17.87
        else:
            pixels_per_meter_z = gw / 7.32
        
        # 2. Curve Vector (along ly axis)
        p0 = pitch.logical_to_screen(0, 0)
        p1 = pitch.logical_to_screen(0, 1)
        cx, cy = p1[0] - p0[0], p1[1] - p0[1]
        clen = math.hypot(cx, cy)
        if clen > 0:
            cp_x_dir, cp_y_dir = cx / clen, cy / clen

    # 3D-Welt-Ballflugbahn (SSOT fuer front_view & goal_review)
    _use_3d_world_flight = bool(
        (not is_side_view)
        and pitch is not None
        and getattr(pitch, "use_3d_camera", False)
        and hasattr(pitch, "project_world_to_screen")
    )
    if _use_3d_world_flight:
        _start_lx, _start_ly = pitch.screen_to_logical(ball_sx, ball_sy_ground)
        _, _, _start_ppm = pitch.project_world_to_screen(_start_lx, _start_ly, 0.0)
        _start_z_m = max(0.0, (ball_sy_ground - ball_sy) / max(10.0, _start_ppm))

        _tw3d = shot_context.get("target_world_3d")
        if isinstance(_tw3d, (list, tuple)) and len(_tw3d) >= 3:
            _end_lx, _end_ly, _end_z_m = float(_tw3d[0]), float(_tw3d[1]), float(_tw3d[2])
        else:
            _end_lx, _end_ly = pitch.screen_to_logical(ball_tx_low, ball_ty_low)
            _, _, _end_ppm = pitch.project_world_to_screen(_end_lx, _end_ly, 0.0)
            _end_z_m = max(0.0, (ball_ty_low - ball_ty) / max(10.0, _end_ppm))

        # Konvertiere historischen front_view-Effet (ca. 65 px/m) in invariante Welt-Meter
        _curve_m = cp_max / 65.0
    else:
        _start_lx = _start_ly = _start_z_m = _end_lx = _end_ly = _end_z_m = _curve_m = 0.0

    # Dynamic flight spin direction matching Magnus physics:
    # In front_view:
    # - If curve displaces towards +X (bulging right, curving left into goal): spin is counter-clockwise (-spin)
    # - If curve displaces towards -X (bulging left, curving right into goal): spin is clockwise (+spin)
    # In side_view or linear cross-goal shots towards -X: spin is mirrored (-spin)
    if is_side_view:
        spin_dir = -1.0 if (ball_tx - ball_sx) < 0 else 1.0
        flight_spin = abs(spin) * spin_dir
    else:
        lateral_disp = cp_max * cp_x_dir
        if abs(lateral_disp) > 1e-3:
            spin_dir = -1.0 if lateral_disp > 0 else 1.0
            flight_spin = abs(spin) * spin_dir
        elif (ball_tx - ball_sx) < -50.0:
            flight_spin = -abs(spin)
        else:
            flight_spin = spin

    # 3. Bounce Out Vector: Ball prallt von den Händen des Torwarts zurück ins Feld Richtung Seitenaus!
    # C-07: In side_view liegt das Home-Tor links (x~152..413 -> Abpraller nach rechts +X ins Feld)
    # und das Away-Tor rechts (x~2145..2400 -> Abpraller nach links -X ins Feld).
    # Unbedingt auch bei pitch=None berechnen, damit kein UnboundLocalError auftritt.
    goal_center_x = 1280.0 if not is_side_view else (2400.0 if is_away else 152.0)

    # Richtungsbestimmung für den Abpraller (links vs rechts ins Seitenaus)
    if ball_tx < goal_center_x - 30.0:
        block_dir_x = -1.0  # nach links ins Seitenaus / ins Feld (side_view:away)
    elif ball_tx > goal_center_x + 30.0:
        block_dir_x = 1.0   # nach rechts ins Seitenaus / ins Feld (side_view:home)
    else:
        block_dir_x = -1.0 if (ball_tx - ball_sx) < 0 else 1.0

    # Distanzen für Abprall & Ausrollen zum Seitenaus
    bounce_out_x = (320.0 if not is_side_view else 180.0) * block_dir_x
    bounce_out_y = 180.0 if not is_side_view else 80.0
    roll_out_x = (550.0 if not is_side_view else 280.0) * block_dir_x
    roll_out_y = 280.0 if not is_side_view else 130.0

    goal_rot_dir = 1.0 if ball_tx > goal_center_x else -1.0
    block_rot_dir = 1.0 if bounce_out_x > 0 else -1.0
    
    # ── Drop-Animation (Corner -> Low) ──
    drop_dx = ball_tx_low - ball_tx
    drop_dy = ball_ty_low - ball_ty
    
    scale_start  = get_ball_scale(ball_sy_ground, bg_ctx)
    scale_target = get_ball_scale(ball_ty_low, bg_ctx)
    
    routes_pos = []
    routes_scale = []
    routes_rot = []
    
    routes_shadow_pos = []
    routes_shadow_scale = []
    
    t_visible = shot_context.get("t_visible", 0.0)
    initial_rot = float(shot_context.get("initial_rot", 0.0))
    approach_route   = shot_context.get("approach_route")
    approach_segments = shot_context.get("approach_segments")
    
    key_times = {0.0, t_kick, t_goal}
    flight_step_sec = 1.0 / 30.0
    t_curr = t_kick
    while t_curr < t_goal:
        key_times.add(round(t_curr, 4))
        t_curr += flight_step_sec

    # Sample post-goal / post-block phases at 30 fps for smooth animation
    t_post = t_goal
    while t_post <= total_duration:
        key_times.add(round(t_post, 4))
        t_post += flight_step_sec

    if approach_route:
        for r in approach_route:
            key_times.add(float(r["t"]))
    
    key_times.add(t_goal)
    key_times.add(round(t_goal + 0.10, 4))
    key_times.add(t_drop)
    key_times.add(total_frames / fps)

    # Deduplicate near-identical timestamps (<= 1e-3s, e.g. 30fps grid vs round(t_goal+0.3, 3))
    # while always preserving pinned landmarks (0.0, t_kick, t_goal, t_end).
    _pinned_kt = {round(float(x), 4) for x in (0.0, t_kick, t_goal, total_frames / fps)}
    _dedup_kt: List[float] = []
    for _kt in sorted(key_times):
        if _dedup_kt and abs(_kt - _dedup_kt[-1]) <= 1e-3:
            if round(float(_kt), 4) in _pinned_kt and round(float(_dedup_kt[-1]), 4) not in _pinned_kt:
                _dedup_kt[-1] = _kt
            continue
        _dedup_kt.append(_kt)
    key_times = set(_dedup_kt)
    
    from pipeline.playbook_helpers import get_net_jiggle_physics
    try:
        _net_phys = json.loads((_cfg_root / "engine" / "net_physics.json").read_text(encoding="utf-8-sig"))
    except Exception:
        _net_phys = {}
    amp_start, freq, decay = get_net_jiggle_physics(is_high=is_high, net_cfg=_net_phys)

    # Wenn approach_segments vorhanden: vollständige Segment-Logik (idle/fast_run/spin)
    _dribble_segments: List[Dict] = []
    _dribble_pos: List[Dict] = []
    _dribble_scale: List[Dict] = []
    _dribble_rot: List[Dict] = []

    _ball_dribble_physics = _ball_and_shots.get("ball_bounce_profiles", {})

    if approach_segments:
        actions_dir = bg_ctx.get("paths_cfg", {}).get("project_root", Path(__file__).resolve().parent.parent.parent.parent)
        if isinstance(actions_dir, str):
            actions_dir = Path(actions_dir)
        actions_dir = actions_dir / "config" / "actions"
        app_scale = 1.0
        _dribble_segments = generate_ball_approach_keys(
            segments=approach_segments,
            bg_ctx=bg_ctx,
            actions_dir=actions_dir,
            dribble_physics=_ball_dribble_physics,
            approach_scale=app_scale,
            use_projection_scale=use_proj_for_view,
        )
        # C0-Übergang: Wenn das finale Approach-Segment direkt an t_kick einen bodenaufliegenden
        # Ball mit Radius-Lift (y = ground_y - r) übergibt, startet ball_flight nahtlos dort.
        if _dribble_segments:
            _last_seg = _dribble_segments[-1]
            _last_pos = (_last_seg.get("anim") or {}).get("pos") or []
            if (
                _last_pos
                and abs(float(_last_seg.get("t_end", -999.0)) - float(t_kick)) < 0.05
                and abs(float(ball_sy) - float(ball_sy_ground)) < 1.0
            ):
                _lk = _last_pos[-1]
                _lk_x = float(_lk.get("x", ball_sx))
                _lk_y = float(_lk.get("y", ball_sy))
                _lk_gy = float(_lk.get("ground_y", _lk_y))
                if abs(_lk_x - float(ball_sx)) < 15.0 and 0.0 < (_lk_gy - _lk_y) <= 30.0:
                    ball_sx = _lk_x
                    ball_sy = _lk_y
                    ball_sy_ground = _lk_gy
                    scale_start = get_ball_scale(ball_sy_ground, bg_ctx)
                    if _use_3d_world_flight and pitch is not None:
                        _start_lx, _start_ly = pitch.screen_to_logical(ball_sx, ball_sy_ground)
                        _, _, _start_ppm = pitch.project_world_to_screen(_start_lx, _start_ly, 0.0)
                        _start_z_m = max(0.0, (ball_sy_ground - ball_sy) / max(10.0, _start_ppm))
    elif approach_route:
        # Legacy: einfache Route ohne Segment-Logik
        _dribble_pos, _dribble_scale, _dribble_rot = generate_ball_dribble_keys(
            route=approach_route,
            t_end=t_kick,
            bg_ctx=bg_ctx,
            bounce_px=10.0,
            action_path=shot_context.get("ball_foil_action_path"),
        )

    def _lerp_kf(keys: List[Dict], t_val: float, field: str, default: float = 0.0) -> float:
        """Interpoliert einen Wert aus vorgenerierten Keyframe-Listen."""
        if not keys:
            return default
        if t_val <= keys[0]["t"]:
            return float(keys[0].get(field, default))
        if t_val >= keys[-1]["t"]:
            return float(keys[-1].get(field, default))
        for i in range(len(keys) - 1):
            t0, t1 = keys[i]["t"], keys[i + 1]["t"]
            if t0 <= t_val <= t1:
                p = (t_val - t0) / max(1e-9, t1 - t0)
                return keys[i].get(field, default) + (keys[i + 1].get(field, default) - keys[i].get(field, default)) * p
        return float(keys[-1].get(field, default))

    # Geschlossene C1-Apex-Begrenzung vorab über die gesamte Kurve (kein p>=0.45-Sprung/Flatterball!)
    # Ausnahme: Direkter Freistoß über die Mauer darf im Mittelfeld/über der Mauer (p < 0.90)
    # höher als die Latte (2.44m) fliegen und erst vor der Torlinie (p >= 0.90) unter die Latte abtauchen!
    # Vorgezogenes apex_p=0.35 (nur bei is_free_kick_over_wall=True & Default apex_p=0.5) hebt ball_z(p_wall)
    # klar über die springende 2.45m-Mauer, ohne _safe_max_z global anzutasten.
    eff_zenith_m = zenith_meters
    is_fk_over_wall = bool(shot_context.get("is_free_kick_over_wall", False))
    _tgt_low_str = str(shot_context.get("target") or getattr(playbook, "target", "") or "").lower()
    _is_low_target = any(k in _tgt_low_str for k in ("down", "low"))
    _is_chip_shot = (
        float(zenith_meters) >= 3.0
        or str(shot_context.get("ball_trajectory", "")).lower() in ("chip", "lob", "panenka")
        or str(getattr(playbook, "finish_type", "")).lower() in ("chip", "lob", "panenka")
        or str(shot_context.get("finish_type", "")).lower() in ("chip", "lob", "panenka")
    )
    if _is_low_target and not is_fk_over_wall and not _is_chip_shot:
        eff_zenith_m = min(float(eff_zenith_m), 0.45)
    if is_fk_over_wall and abs(apex_p - 0.5) < 1e-3:
        apex_p = 0.35
        apex_a = apex_p / (1.0 - apex_p)
    if is_goal_val and _use_3d_world_flight:
        _g2_meta = getattr(pitch, "goal_2", None) or {}
        _cb_z_m = float(_g2_meta.get("z_max", 2.63))
        _safe_max_z = max(_end_z_m, _cb_z_m - 0.22)
        for _pi in range(21):
            _pp = _pi / 20.0
            if is_fk_over_wall and _pp < 0.90:
                continue
            _qq = _pp / (_pp + apex_a * (1.0 - _pp)) if (_pp + apex_a * (1.0 - _pp)) > 0 else 0.0
            _cs = 4.0 * _qq * (1.0 - _qq)
            _z_lin = _start_z_m + (_end_z_m - _start_z_m) * _pp
            if _cs > 1e-4 and _z_lin + eff_zenith_m * _cs > _safe_max_z:
                eff_zenith_m = min(eff_zenith_m, max(0.0, (_safe_max_z - _z_lin) / _cs))

    for t in sorted(list(key_times)):
        if _dribble_segments and t < t_kick:
            continue
            
        # FIX: Start the ball's timeline route at t_kick for static balls!
        if t < t_kick and not approach_route and not approach_segments:
            continue

        if t < t_visible and not approach_route and not approach_segments:
            # Move off-screen — only if no approach animation is driving the ball
            xs, ys, s, rot_val = -2000.0, -2000.0, 0.5, 0.0
            ys_base = ball_sy
        elif t <= t_kick:
            if _dribble_pos:
                # ── Lookup: Position + Rotation aus approach_segments ──────────
                xs      = _lerp_kf(_dribble_pos,   t, "x", ball_sx)
                ys      = _lerp_kf(_dribble_pos,   t, "y", ball_sy)
                s       = _ball_approach_scale       # aus ball_standard.json → approach_scale
                rot_val = _lerp_kf(_dribble_rot,   t, "r", 0.0)
                ys_base = ys
            else:
                xs, ys, s, rot_val = ball_sx, ball_sy, (1.0 if use_proj_for_view else scale_start), initial_rot
                ys_base = ball_sy_ground

        elif t <= t_goal:
            p = (t - t_kick) / max(0.01, t_flight)
            
            q = p / (p + apex_a * (1.0 - p)) if (p + apex_a * (1.0 - p)) > 0 else 0.0
            curve_shape = 4.0 * q * (1.0 - q)
            
            if _use_3d_world_flight:
                xm = _start_lx + (_end_lx - _start_lx) * p
                ym = _start_ly + (_end_ly - _start_ly) * p + (_curve_m * curve_shape)
                zm = max(0.0, _start_z_m + (_end_z_m - _start_z_m) * p + (eff_zenith_m * curve_shape))
                _, ys_base = pitch.logical_to_screen(xm, ym)
                xs, ys, _ = pitch.project_world_to_screen(xm, ym, zm)
            elif is_side_view:
                # Ground Y position on pitch plane (Depth)
                ys_base = ball_sy_ground + (ball_ty_low - ball_sy_ground) * p
                xs_base = ball_sx + (ball_tx - ball_sx) * p
                start_height_z = ball_sy_ground - ball_sy
                target_height_z = ball_ty_low - ball_ty
                is_chip = (
                    float(shot_context.get("zenith_meters", 2.0)) >= 3.0
                    or str(shot_context.get("ball_trajectory", "")).lower() in ("chip", "lob", "panenka")
                    or str(getattr(playbook, "finish_type", "")).lower() in ("chip", "lob", "panenka")
                    or str(shot_context.get("finish_type", "")).lower() in ("chip", "lob", "panenka")
                )
                if is_fk_over_wall:
                    arc_height_z = min(110.0, max(65.0, float(shot_context.get("zenith_meters", 2.85)) * 28.0)) * curve_shape
                elif is_chip:
                    arc_height_z = 90.0 * curve_shape
                else:
                    arc_height_z = min(20.0, max(4.0, float(shot_context.get("zenith_meters", 2.0)) * 8.5)) * curve_shape
                total_height_z = start_height_z + (target_height_z - start_height_z) * p + arc_height_z
                side_curve_px = min(16.0, abs(lat_offset) * 0.08) * curve_shape * curve_dir
                xs = xs_base
                ys = ys_base + side_curve_px - total_height_z
            else:
                ys_base = ball_sy_ground + (ball_ty_low - ball_sy_ground) * p
                xs_base = ball_sx + (ball_tx - ball_sx) * p
                start_height_z = ball_sy_ground - ball_sy
                target_height_z = ball_ty_low - ball_ty
                arc_height_z = (eff_zenith_m * pixels_per_meter_z) * curve_shape
                total_height_z = start_height_z + (target_height_z - start_height_z) * p + arc_height_z
                cp = cp_max * curve_shape
                xs = xs_base + (cp * cp_x_dir)
                ys = ys_base + (cp * cp_y_dir) - total_height_z
            
            # Scale is driven 100% PURELY by pitch depth (ys_base) via scale_from_y projection in front_view,
            # and by get_ball_scale in side_view.
            s = 1.0 if use_proj_for_view else (scale_start + (scale_target - scale_start) * p)
            rot_val = initial_rot + p * flight_spin
        elif (
            not (
                bool(shot_context.get("is_miss", False))
                or str(shot_context.get("miss_outcome") or getattr(playbook, "outcome", "") or "").strip().lower() in ("miss_over", "miss_wide")
                or (isinstance(ball_impact, dict) and ball_impact.get("type") == "miss")
            )
            and (getattr(playbook, "gk_behavior", "block") in ("catch", "claim_cross") or getattr(playbook, "outcome", "") == "gk_catch" or shot_context.get("gk_behavior") in ("catch", "claim_cross"))
            and not is_goal_val
        ) and t > t_goal:
            # Catch - hide the standalone ball because it's now attached to the GK model
            xs, ys, s, rot_val = -2000.0, -2000.0, 0.5, 0.0
            ys_base = ys
        elif is_goal_val and t > t_goal:
            # ── 4-PHASE POST-GOAL KINETICS (Net Impact -> Cushion -> Drop -> Turf Double-Bounce -> Roll-to-Rest) ──
            post_cfg = _ball_and_shots.get("post_goal_bounce", {})
            vkey = "side_view" if is_side_view else "front_view"
            cfg_v = post_cfg.get(vkey, {})

            t_cush = min(0.07, float(cfg_v.get("t_cushion", 0.16)))
            h_drop = max(0.0, ball_ty_low - ball_ty)

            # Fallzeit dynamisch skaliert anhand der Fallhoehe, sodass jeder Torball knackig (<= 0.29s) im Netz landet
            t_fall_min = min(0.08, float(cfg_v.get("t_fall_min", 0.12)))
            t_fall_max = min(0.22, float(cfg_v.get("t_fall_max", 0.42)))
            t_fall = max(t_fall_min, min(t_fall_max, t_fall_min + (h_drop / 114.0) * (t_fall_max - t_fall_min)))
            t_land = t_goal + t_cush + t_fall

            t_b1 = float(cfg_v.get("bounce_1_duration", 0.30))
            h_b1_min = float(cfg_v.get("bounce_1_height_min", 6.0))
            h_b1_max = float(cfg_v.get("bounce_1_height_max", 24.0))
            h_b1 = max(h_b1_min, min(h_b1_max, h_b1_min + (h_drop / 114.0) * (h_b1_max - h_b1_min)))

            t_b2 = float(cfg_v.get("bounce_2_duration", 0.20))
            h_b2_ratio = float(cfg_v.get("bounce_2_height_ratio", 0.35))
            h_b2 = h_b1 * h_b2_ratio

            t_bounce_end = t_land + t_b1 + t_b2
            t_roll = float(cfg_v.get("roll_duration", 0.80))
            roll_x_off = float(cfg_v.get("roll_x_offset", 14.0))
            roll_y_off = float(cfg_v.get("roll_y_offset", 8.0))

            if is_side_view:
                is_away_shot = bool(shot_context.get("is_away", False)) or (ball_tx > 1280.0)
                roll_dir_x = 1.0 if is_away_shot else -1.0
            else:
                roll_dir_x = goal_rot_dir

            # Continuous C0 rotation without boundary sign jumps
            spin_dir = math.copysign(1.0, flight_spin) if abs(flight_spin) > 1e-3 else roll_dir_x
            rot_base = initial_rot + flight_spin

            if is_side_view:
                # ── SIDE VIEW POST-GOAL KINETICS ──────────────────────────────────────────
                # Ball penetrates horizontally into the net pocket, falls along back mesh,
                # bounces on turf inside net, and rolls to rest at back of net.
                if t < t_goal + t_cush:
                    # Phase 1: High-speed penetration into net pocket & elastic cushioning
                    pc = (t - t_goal) / max(0.01, t_cush)
                    pen_x = roll_dir_x * 32.0 * math.sin(pc * math.pi * 0.5)
                    shake = roll_dir_x * math.sin(pc * math.pi * 3.0) * 3.0 * (1.0 - pc)
                    xs = ball_tx + pen_x + shake
                    z_curr = h_drop * (1.0 - 0.05 * pc)
                    ys_base = ball_ty_low
                    ys = ys_base - z_curr
                    rot_val = rot_base + spin_dir * pc * 90.0
                elif t < t_land:
                    # Phase 2: Free fall down along the back-net to the turf inside goal (C0-continuous with 0.95*h_drop at t_cush)
                    pf = (t - (t_goal + t_cush)) / max(0.01, t_fall)
                    xs = ball_tx + roll_dir_x * (32.0 + 4.0 * pf)
                    z_curr = (0.95 * h_drop) * (1.0 - (pf ** 1.8))
                    ys_base = ball_ty_low
                    ys = ys_base - z_curr
                    rot_val = rot_base + spin_dir * (90.0 + pf * 180.0)
                elif t < t_land + t_b1:
                    # Phase 3a: 1. Turf bounce inside the net
                    pb1 = (t - t_land) / max(0.01, t_b1)
                    xs = ball_tx + roll_dir_x * (36.0 + 4.0 * pb1)
                    z_curr = h_b1 * math.sin(pb1 * math.pi)
                    ys_base = ball_ty_low
                    ys = ys_base - z_curr
                    rot_val = rot_base + spin_dir * (270.0 + pb1 * 180.0)
                elif t < t_bounce_end:
                    # Phase 3b: 2. Minor turf bounce inside the net
                    pb2 = (t - (t_land + t_b1)) / max(0.01, t_b2)
                    xs = ball_tx + roll_dir_x * (40.0 + 3.0 * pb2)
                    z_curr = h_b2 * math.sin(pb2 * math.pi)
                    ys_base = ball_ty_low
                    ys = ys_base - z_curr
                    rot_val = rot_base + spin_dir * (450.0 + pb2 * 90.0)
                else:
                    # Phase 4: Roll to rest at the base of the goal net
                    pr = min(1.0, (t - t_bounce_end) / max(0.01, t_roll))
                    ease = 1.0 - (1.0 - pr) ** 2
                    xs = ball_tx + roll_dir_x * (43.0 + 7.0 * ease)
                    z_curr = 0.0
                    ys_base = ball_ty_low
                    ys = ys_base
                    rot_val = rot_base + spin_dir * (540.0 + ease * 90.0)
            else:
                # ── FRONT VIEW POST-GOAL KINETICS (100% Invariant) ────────────────────────
                if t < t_goal + t_cush:
                    # Phase 1: Netzkontakt & Daempfung (Ball federt im Tornetz ein)
                    pc = (t - t_goal) / max(0.01, t_cush)
                    shake = math.sin(pc * math.pi * 4.0) * 3.5 * (1.0 - pc) * roll_dir_x
                    xs = ball_tx + shake
                    z_curr = h_drop * (1.0 - 0.05 * pc)
                    ys_base = ball_ty_low
                    ys = ys_base - z_curr
                    rot_val = rot_base + spin_dir * pc * 90.0
                elif t < t_land:
                    # Phase 2: Freier Fall am Netz entlang bis zum Torboden (C0-stetig mit 0.95*h_drop bei t_cush)
                    pf = (t - (t_goal + t_cush)) / max(0.01, t_fall)
                    xs = ball_tx + (roll_dir_x * 2.0 * pf)
                    z_curr = (0.95 * h_drop) * (1.0 - (pf ** 1.8))
                    ys_base = ball_ty_low
                    ys = ys_base - z_curr
                    rot_val = rot_base + spin_dir * (90.0 + pf * 180.0)
                elif t < t_land + t_b1:
                    # Phase 3a: 1. Bodenabprall (kraftvoller Rebound vom Rasen)
                    pb1 = (t - t_land) / max(0.01, t_b1)
                    xs = ball_tx + roll_dir_x * (2.0 + 5.0 * pb1)
                    z_curr = h_b1 * math.sin(pb1 * math.pi)
                    ys_base = ball_ty_low + (roll_y_off * 0.4) * pb1
                    ys = ys_base - z_curr
                    rot_val = rot_base + spin_dir * (270.0 + pb1 * 180.0)
                elif t < t_bounce_end:
                    # Phase 3b: 2. Bodenabprall (kleiner Nachhuepfer)
                    pb2 = (t - (t_land + t_b1)) / max(0.01, t_b2)
                    xs = ball_tx + roll_dir_x * (7.0 + 3.0 * pb2)
                    z_curr = h_b2 * math.sin(pb2 * math.pi)
                    ys_base = ball_ty_low + roll_y_off * (0.4 + 0.3 * pb2)
                    ys = ys_base - z_curr
                    rot_val = rot_base + spin_dir * (450.0 + pb2 * 90.0)
                else:
                    # Phase 4: Ausrollen & Ruhelage im Tornetz auf dem Rasen
                    pr = min(1.0, (t - t_bounce_end) / max(0.01, t_roll))
                    ease = 1.0 - (1.0 - pr) ** 2
                    xs = ball_tx + roll_dir_x * (10.0 + (roll_x_off - 10.0) * ease)
                    z_curr = 0.0
                    ys_base = ball_ty_low + roll_y_off * (0.7 + 0.3 * ease)
                    ys = ys_base
                    rot_val = rot_base + spin_dir * (540.0 + ease * 90.0)

            s = 1.0 if use_proj_for_view else scale_target
        elif not is_goal_val:
            _miss_out_loop = str(shot_context.get("miss_outcome") or getattr(playbook, "outcome", "") or "").strip().lower()
            _is_miss_loop = (
                bool(shot_context.get("is_miss", False))
                or _miss_out_loop in ("miss_over", "miss_wide")
                or (isinstance(ball_impact, dict) and ball_impact.get("type") == "miss")
            )
            if _is_miss_loop:
                block_dir = "ueber_tor" if _miss_out_loop == "miss_over" else "neben_tor"
            else:
                block_dir = getattr(playbook, "block_direction", shot_context.get("block_direction", "ins_feld"))
            has_followup = bool(getattr(playbook, "has_followup", shot_context.get("has_followup", False)))
            rebound_anchor = shot_context.get("rebound_anchor") or getattr(playbook, "rebound_anchor", None)
            t_reb_contact = float(shot_context.get("t_rebound_contact", t_goal + 0.75))
            reb_dur = max(0.4, t_reb_contact - t_goal)

            cfg_out = _ball_and_shots.get("block_out_of_bounds", {})
            vkey = "side_view" if is_side_view else "front_view"

            if block_dir == "neben_tor":
                # Ball deflects sideways past the post into touch towards the perimeter board (Bande)
                neben_cfg = cfg_out.get("neben_tor", {}).get(vkey, {})
                t_flight = float(neben_cfg.get("flight_duration", 0.65))
                flight_arc_z = float(neben_cfg.get("flight_arc_z", 24.0))
                t_b1 = float(neben_cfg.get("bounce_1_duration", 0.40))
                h_b1 = float(neben_cfg.get("bounce_1_height", 18.0))
                t_b2 = float(neben_cfg.get("bounce_2_duration", 0.25))
                h_b2 = float(neben_cfg.get("bounce_2_height", 6.0))
                t_roll = float(neben_cfg.get("roll_duration", 0.50))
                roll_drift_x = float(neben_cfg.get("roll_drift_x", 30.0))
                spin_flight = float(neben_cfg.get("spin_flight", 360.0))
                spin_bounce = float(neben_cfg.get("spin_bounce", 270.0))

                start_z = max(0.0, ball_ty_low - ball_ty)
                start_ground_y = ball_ty_low
                start_x = ball_tx

                if is_side_view:
                    is_away_shot = bool(shot_context.get("is_away", False)) or (ball_tx > 1280.0)
                    lat_sign = -1.0 if "left" in str(target_side).lower() else 1.0
                    target_ground_y = float(neben_cfg.get("out_y", 1320.0))
                    if is_away_shot:
                        target_land_x = float(neben_cfg.get("away_out_x", 2505.0))
                        drift_x = float(neben_cfg.get("away_roll_drift_x", 25.0))
                        target_rest_x = target_land_x + abs(drift_x)
                    else:
                        target_land_x = float(neben_cfg.get("out_x", 55.0))
                        target_rest_x = target_land_x - abs(roll_drift_x)
                else:
                    goal_cx = 1282.5
                    lat_sign = -1.0 if (ball_tx < goal_cx or "left" in str(target_side).lower()) else 1.0
                    target_ground_y = float(neben_cfg.get("board_y_ground", 685.0))
                    target_rest_x = float(neben_cfg.get("board_x_left", 920.0)) if lat_sign < 0 else float(neben_cfg.get("board_x_right", 1640.0))
                    target_land_x = target_rest_x - lat_sign * roll_drift_x

                t_rel = t - t_goal
                t1 = t_flight
                t2 = t1 + t_b1
                t3 = t2 + t_b2
                t4 = t3 + t_roll

                if t_rel <= t1:
                    # Phase 1: Ballistic parry flight through the air past the post towards the board base
                    p = max(0.0, min(1.0, t_rel / max(0.01, t_flight)))
                    xs = start_x + (target_land_x - start_x) * p
                    ys_base = start_ground_y + (target_ground_y - start_ground_y) * p
                    arc_z = flight_arc_z * math.sin(p * math.pi)
                    cur_z = max(0.0, start_z * (1.0 - p) + arc_z)
                    ys = ys_base - cur_z
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + lat_sign * p * spin_flight
                elif t_rel <= t2:
                    # Phase 2: First ground bounce off the turf near the board base
                    p = (t_rel - t1) / max(0.01, t_b1)
                    x_hop_1 = target_land_x + (target_rest_x - target_land_x) * 0.50
                    xs = target_land_x + (x_hop_1 - target_land_x) * p
                    ys_base = target_ground_y
                    cur_z = max(0.0, h_b1 * math.sin(p * math.pi))
                    ys = ys_base - cur_z
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + lat_sign * (spin_flight + p * spin_bounce * 0.60)
                elif t_rel <= t3:
                    # Phase 3: Second damped hop on the turf
                    p = (t_rel - t2) / max(0.01, t_b2)
                    x_hop_1 = target_land_x + (target_rest_x - target_land_x) * 0.50
                    x_hop_2 = target_land_x + (target_rest_x - target_land_x) * 0.80
                    xs = x_hop_1 + (x_hop_2 - x_hop_1) * p
                    ys_base = target_ground_y
                    cur_z = max(0.0, h_b2 * math.sin(p * math.pi))
                    ys = ys_base - cur_z
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + lat_sign * (spin_flight + spin_bounce * 0.60 + p * spin_bounce * 0.25)
                elif t_rel <= t4:
                    # Phase 4: Rolling deceleration to a halt at the foot of the board
                    p = (t_rel - t3) / max(0.01, t_roll)
                    p_ease = 1.0 - (1.0 - p)**2
                    x_hop_2 = target_land_x + (target_rest_x - target_land_x) * 0.80
                    xs = x_hop_2 + (target_rest_x - x_hop_2) * p_ease
                    ys_base = target_ground_y
                    ys = ys_base
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + lat_sign * (spin_flight + spin_bounce * 0.85 + p_ease * spin_bounce * 0.15)
                else:
                    # Phase 5: Resting stably at the bottom edge of the perimeter board
                    xs = target_rest_x
                    ys_base = target_ground_y
                    ys = ys_base
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + lat_sign * (spin_flight + spin_bounce)

            elif block_dir == "ueber_tor":
                # Ball is tipped upward over crossbar and drops behind goal onto the turf at the rear board base
                ueber_cfg = cfg_out.get("ueber_tor", {}).get(vkey, {})
                t_flight = float(ueber_cfg.get("flight_duration", 0.95))
                pop_h = float(ueber_cfg.get("pop_height_px", 52.0))
                apex_p = float(ueber_cfg.get("apex_p", 0.30))
                t_b1 = float(ueber_cfg.get("bounce_1_duration", 0.40))
                h_b1 = float(ueber_cfg.get("bounce_1_height", 20.0))
                t_b2 = float(ueber_cfg.get("bounce_2_duration", 0.25))
                h_b2 = float(ueber_cfg.get("bounce_2_height", 6.0))
                t_roll = float(ueber_cfg.get("roll_duration", 0.45))
                spin_flight = float(ueber_cfg.get("spin_flight", 360.0))
                spin_bounce = float(ueber_cfg.get("spin_bounce", 180.0))

                start_z = max(0.0, ball_ty_low - ball_ty)
                start_ground_y = ball_ty_low
                start_x = ball_tx

                if is_side_view:
                    is_away_shot = bool(shot_context.get("is_away", False)) or (ball_tx > 1280.0)
                    target_ground_y = start_ground_y + float(ueber_cfg.get("out_y_offset", -15.0))
                    if is_away_shot:
                        target_rest_x = float(ueber_cfg.get("away_out_x", 2520.0))
                        target_land_x = target_rest_x - 20.0
                        roll_dir = 1.0
                    else:
                        target_rest_x = float(ueber_cfg.get("out_x", 40.0))
                        target_land_x = target_rest_x + 20.0
                        roll_dir = -1.0
                else:
                    # Ground baseline at the bottom of the rear perimeter barrier behind the goal
                    target_ground_y = float(ueber_cfg.get("board_y_ground", 644.0))
                    drift_ratio = float(ueber_cfg.get("drift_x_ratio", 0.08))
                    drift_x = (ball_tx - ball_sx) * drift_ratio
                    if ball_tx < 1250.0:
                        drift_x -= 15.0
                    elif ball_tx > 1315.0:
                        drift_x += 15.0
                    target_land_x = ball_tx + drift_x
                    roll_dir = 1.0 if drift_x >= 0 else -1.0
                    target_rest_x = target_land_x + roll_dir * 10.0

                t_rel = t - t_goal
                t1 = t_flight
                t2 = t1 + t_b1
                t3 = t2 + t_b2
                t4 = t3 + t_roll

                if t_rel <= t1:
                    # Phase 1: Ballistic arc over the crossbar and descent behind the net under gravity
                    p = max(0.0, min(1.0, t_rel / max(0.01, t_flight)))
                    p_depth = 1.0 - (1.0 - p)**1.8
                    xs = start_x + (target_land_x - start_x) * p_depth
                    ys_base = start_ground_y + (target_ground_y - start_ground_y) * p_depth

                    rise = pop_h * math.sin(p * math.pi) * (1.0 - 0.25 * p)
                    fall = start_z * (1.0 - (p ** 1.8))
                    cur_z = max(0.0, fall + rise)
                    ys = ys_base - cur_z
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + roll_dir * p * spin_flight
                elif t_rel <= t2:
                    # Phase 2: First ground bounce behind the net
                    p = (t_rel - t1) / max(0.01, t_b1)
                    x_hop_1 = target_land_x + (target_rest_x - target_land_x) * 0.55
                    xs = target_land_x + (x_hop_1 - target_land_x) * p
                    ys_base = target_ground_y
                    cur_z = max(0.0, h_b1 * math.sin(p * math.pi))
                    ys = ys_base - cur_z
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + roll_dir * (spin_flight + p * spin_bounce * 0.65)
                elif t_rel <= t3:
                    # Phase 3: Second small ground bounce
                    p = (t_rel - t2) / max(0.01, t_b2)
                    x_hop_1 = target_land_x + (target_rest_x - target_land_x) * 0.55
                    x_hop_2 = target_land_x + (target_rest_x - target_land_x) * 0.85
                    xs = x_hop_1 + (x_hop_2 - x_hop_1) * p
                    ys_base = target_ground_y
                    cur_z = max(0.0, h_b2 * math.sin(p * math.pi))
                    ys = ys_base - cur_z
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + roll_dir * (spin_flight + spin_bounce * 0.65 + p * spin_bounce * 0.25)
                elif t_rel <= t4:
                    # Phase 4: Ground roll & settlement at the rear board base
                    p = (t_rel - t3) / max(0.01, t_roll)
                    p_ease = 1.0 - (1.0 - p)**2
                    x_hop_2 = target_land_x + (target_rest_x - target_land_x) * 0.85
                    xs = x_hop_2 + (target_rest_x - x_hop_2) * p_ease
                    ys_base = target_ground_y
                    ys = ys_base
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + roll_dir * (spin_flight + spin_bounce * 0.90 + p_ease * spin_bounce * 0.10)
                else:
                    # Phase 5: Resting at the bottom of the rear barrier behind the goal
                    xs = target_rest_x
                    ys_base = target_ground_y
                    ys = ys_base
                    s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                    rot_val = initial_rot + flight_spin + roll_dir * (spin_flight + spin_bounce)

            else:  # "ins_feld" (Rebound back into pitch towards anchor)
                if rebound_anchor and isinstance(rebound_anchor, dict) and "x" in rebound_anchor and "y" in rebound_anchor:
                    rx_raw = float(rebound_anchor["x"])
                    ry_raw = float(rebound_anchor["y"])
                    if abs(rx_raw) <= 60.0 and abs(ry_raw) <= 40.0 and pitch is not None and hasattr(pitch, "logical_to_screen"):
                        reb_x, reb_y = pitch.logical_to_screen(rx_raw, ry_raw)
                    else:
                        reb_x, reb_y = rx_raw, ry_raw
                    pitch_y_far = float(bg_ctx.get("player_projection", {}).get("y_far", 944.0)) if bg_ctx else 944.0
                    pitch_y_near = float(bg_ctx.get("player_projection", {}).get("y_near", 1317.0)) if bg_ctx else 1317.0
                    if is_side_view and reb_y < pitch_y_far:
                        reb_y = round(min(pitch_y_near - 25.0, max(pitch_y_far + 40.0, float(ball_ty_low) + 15.0)), 2)
                else:
                    reb_x = ball_tx + (ball_tx - ball_sx) * -0.2
                    pitch_y_far = float(bg_ctx.get("player_projection", {}).get("y_far", 944.0)) if bg_ctx else 944.0
                    pitch_y_near = float(bg_ctx.get("player_projection", {}).get("y_near", 1317.0)) if bg_ctx else 1317.0
                    reb_y = round(min(pitch_y_near - 25.0, max(pitch_y_far + 40.0, float(ball_ty_low) + 15.0)), 2) if is_side_view else 805.0

                followup_act = str(getattr(playbook, "followup_action", shot_context.get("followup_action", "volley"))).lower()
                if "rebound_target_height_z" in shot_context and shot_context["rebound_target_height_z"] is not None:
                    target_height_z = float(shot_context["rebound_target_height_z"])
                elif "header" in followup_act:
                    target_height_z = 35.0
                elif "volley" in followup_act:
                    target_height_z = 15.0
                else:
                    target_height_z = 0.0


                if t <= t_reb_contact:
                    # Flight towards rebound spot
                    p = min(1.0, max(0.0, (t - t_goal) / reb_dur))
                    init_z = max(0.0, ball_ty_low - ball_ty)

                    # Dynamic physical ballistic arc height based on flight duration and gravity
                    # A longer duration corresponds to a higher arc through the air,
                    # extending the natural 3D flight path in space so that longer airtimes
                    # result in a higher, athletic parabolic loop instead of slow-motion floating!
                    reb_cfg = shot_context.get("rebound_cfg", {})
                    g_eff = float(reb_cfg.get("effective_gravity_px", 820.0))
                    ballistic_arc = 0.125 * g_eff * (reb_dur ** 2)

                    custom_arc = shot_context.get("rebound_arc_px")
                    if custom_arc is not None:
                        arc_height_px = float(custom_arc)
                    elif "header" in followup_act:
                        h_min = float(reb_cfg.get("header_arc_min_px", 130.0))
                        h_max = float(reb_cfg.get("header_arc_max_px", 250.0))
                        arc_height_px = max(h_min, min(h_max, ballistic_arc + 35.0))
                    elif "volley" in followup_act:
                        v_min = float(reb_cfg.get("volley_arc_min_px", 60.0))
                        v_max = float(reb_cfg.get("volley_arc_max_px", 150.0))
                        arc_height_px = max(v_min, min(v_max, ballistic_arc * 0.85))
                    else:  # receive / other
                        r_min = float(reb_cfg.get("receive_arc_min_px", 50.0))
                        r_max = float(reb_cfg.get("receive_arc_max_px", 130.0))
                        arc_height_px = max(r_min, min(r_max, ballistic_arc * 0.75))

                    parabola = 4.0 * p * (1.0 - p)
                    arch_z = init_z * (1.0 - p) + target_height_z * p + arc_height_px * parabola
                    xs = ball_tx + (reb_x - ball_tx) * p
                    ys_base = ball_ty_low + (reb_y - ball_ty_low) * p
                    ys = ys_base - arch_z
                    scale_bb = get_ball_scale(ys_base, bg_ctx) if not use_proj_for_view else 1.0
                    s = 1.0 if use_proj_for_view else (scale_target + (scale_bb - scale_target) * p)
                    rot_val = initial_rot + flight_spin + block_rot_dir * p * 360.0
                else:
                    # At / after contact:
                    dt = t - t_reb_contact
                    if has_followup:
                        # Followup strike / receive - action executes and holds (Decision 1:b)
                        if "receive" in followup_act:
                            xs = reb_x
                            ys_base = reb_y
                            settle_p = min(1.0, dt / 0.25) if dt > 0 else 0.0
                            current_z = target_height_z * (1.0 - settle_p)
                            ys = ys_base - current_z
                            s = 1.0 if use_proj_for_view else get_ball_scale(ys_base, bg_ctx)
                            rot_val = initial_rot + flight_spin + block_rot_dir * 360.0
                        else:
                            # Volley / Header: follow-up shot on goal (Nachschuss ins Tor!)
                            f_ball_tx = float(shot_context.get("f_ball_tx", ball_tx))
                            f_ball_ty = float(shot_context.get("f_ball_ty", ball_ty))
                            f_ball_ty_low = float(shot_context.get("f_ball_ty_low", ball_ty_low))
                            f_flight_dur = float(shot_context.get("followup_flight_duration", 0.50))
                            t_f_goal = t_reb_contact + f_flight_dur
                            t_f_drop = t_f_goal + 0.30

                            if t <= t_f_goal:
                                p_f = min(1.0, max(0.0, (t - t_reb_contact) / max(0.01, f_flight_dur)))
                                ys_base = reb_y + (f_ball_ty_low - reb_y) * p_f
                                xs_base = reb_x + (f_ball_tx - reb_x) * p_f
                                start_z = target_height_z
                                target_z = max(0.0, f_ball_ty_low - f_ball_ty)
                                arc_z = 22.0 * math.sin(p_f * math.pi)
                                total_z = start_z * (1.0 - p_f) + target_z * p_f + arc_z
                                xs = xs_base
                                ys = ys_base - total_z
                                scale_bb = get_ball_scale(ys_base, bg_ctx) if not use_proj_for_view else 1.0
                                s = 1.0 if use_proj_for_view else scale_bb
                                rot_val = initial_rot + flight_spin + block_rot_dir * 360.0 + p_f * 540.0
                            elif t <= t_f_drop:
                                p_net = (t - t_f_goal) / max(0.01, t_f_drop - t_f_goal)
                                net_shake_x = math.sin(p_net * math.pi * 6.0) * 3.5 * (1.0 - p_net)
                                xs = f_ball_tx + net_shake_x
                                ys_base = f_ball_ty_low
                                height_z = (f_ball_ty_low - f_ball_ty) * (1.0 - (p_net**2))
                                ys = ys_base - height_z
                                s = 1.0 if use_proj_for_view else scale_target
                                rot_val = initial_rot + flight_spin + block_rot_dir * 360.0 + 540.0 + p_net * 90.0
                            else:
                                t_after = t - t_f_drop
                                p_rest = min(1.0, t_after / 0.8)
                                ease_rest = 1.0 - (1.0 - p_rest)**2
                                xs = f_ball_tx + 8.0 * ease_rest
                                ys_base = f_ball_ty_low + 6.0 * ease_rest
                                ys = ys_base
                                s = 1.0 if use_proj_for_view else scale_target
                                rot_val = initial_rot + flight_spin + block_rot_dir * 360.0 + 630.0 + p_rest * 30.0
                    else:
                        # No followup: roll out on pitch
                        rollout_dur = max(0.5, total_duration - t_reb_contact)
                        p_roll = min(1.0, dt / rollout_dur)
                        p_ease = 1.0 - (1.0 - p_roll)**2
                        amp_bounce = 8.0 * (1.0 - p_roll)
                        bounce_y = abs(math.sin(p_roll * math.pi * 2.0)) * amp_bounce
                        xs = reb_x + (reb_x - ball_tx) * 0.15 * p_ease
                        if is_side_view:
                            pitch_y_far = float(bg_ctx.get("player_projection", {}).get("y_far", 944.0)) if bg_ctx else 944.0
                            pitch_y_near = float(bg_ctx.get("player_projection", {}).get("y_near", 1317.0)) if bg_ctx else 1317.0
                            ys_base = min(pitch_y_near - 5.0, max(pitch_y_far + 10.0, reb_y + 10.0 * p_ease))
                        else:
                            ys_base = reb_y + 40.0 * p_ease
                        ys = ys_base - bounce_y
                        scale_bb = get_ball_scale(ys_base, bg_ctx) if not use_proj_for_view else 1.0
                        s = scale_bb
                        rot_val = initial_rot + flight_spin + block_rot_dir * 360.0 + block_rot_dir * p_ease * 360.0
            
        routes_pos.append({"t": round(t, 4), "x": round(xs, 2), "y": round(ys, 2), "ground_y": round(ys_base, 2)})
        routes_scale.append({"t": round(t, 4), "s": round(s, 3)})
        routes_rot.append({"t": round(t, 4), "r": round(rot_val, 2)})
        
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()
    gk_base_z_index = 3100.0 if is_side_view else Z_GK
    # Flugphase (t_kick bis t_goal): Ball fliegt hinter Schütze (Z=4000) aber VOR Torwart (Z=2000 bzw. 3100 in side_view)
    dynamic_z_index = (gk_base_z_index + 900.0) if not is_side_view else 3150.0
    # Netzeinschlag (t >= t_goal bei is_goal=True): Ball ist im Tor hinter dem Torwart, und in side_view hinter 3.png (2900 < 2950 < 3100)
    z_index_in_net = (gk_base_z_index - 100.0) if not is_side_view else 2900.0
    # Ball hinter Tor (ueber_tor): Ball fliegt über die Latte und verschwindet HINTER der Netzmaske (1500 < 1800 bzw. 2800 < 2950)
    z_index_behind_goal = (gk_base_z_index - 500.0) if not is_side_view else 2800.0

    mode_timeline = []
    is_front = not is_side_view
    if _dribble_segments:
        for seg in _dribble_segments:
            is_moving_seg = (
                float(seg.get("t_end", 0.0)) > float(seg.get("t_start", 0.0))
                and (
                    seg.get("action") not in ("idle", None)
                    or seg.get("x0") != seg.get("x1")
                    or seg.get("y0") != seg.get("y1")
                )
            )
            seg["prop_mode_id"] = "ball_flight" if is_moving_seg else "ball_still"
            if "z_index" not in seg:
                seg_view = str(seg.get("view", "")).lower()
                shooter_act = str(shot_context.get("shooter_action_id", "")).lower()
                is_left_kicker = shooter_act.endswith("_l") or "_l_" in shooter_act
                if is_left_kicker:
                    if "side_left" in seg_view:
                        seg["z_index"] = Z_SHOOTER + 100.0  # Ball im Vordergrund
                    elif "side_right" in seg_view:
                        seg["z_index"] = Z_SHOOTER - 100.0  # Standfuß im Vordergrund
                    else:
                        seg["z_index"] = Z_SHOOTER - 100.0
                else:
                    if "side_right" in seg_view:
                        seg["z_index"] = Z_SHOOTER + 100.0  # Ball im Vordergrund
                    elif "side_left" in seg_view:
                        seg["z_index"] = Z_SHOOTER - 100.0  # Standfuß im Vordergrund
                    else:
                        seg["z_index"] = Z_SHOOTER - 100.0  # Spieler verdeckt Ball
            mode_timeline.append(seg)
    else:
        if t_kick > 0.0:
            sh_view = str(shot_context.get("shooter_view", "")).lower()
            shooter_act = str(shot_context.get("shooter_action_id", "")).lower()
            is_left_kicker = shooter_act.endswith("_l") or "_l_" in shooter_act
            if is_left_kicker:
                if "side_left" in sh_view:
                    idle_z = Z_SHOOTER + 100.0  # Ball im Vordergrund
                elif "side_right" in sh_view:
                    idle_z = Z_SHOOTER - 100.0  # Standfuß im Vordergrund
                else:
                    idle_z = Z_SHOOTER - 100.0
            else:
                if "side_right" in sh_view:
                    idle_z = Z_SHOOTER + 100.0  # Ball im Vordergrund
                elif "side_left" in sh_view:
                    idle_z = Z_SHOOTER - 100.0  # Standfuß im Vordergrund
                else:
                    idle_z = Z_SHOOTER - 100.0
            mode_timeline.append({
                "t_start": 0.0,
                "t_end": t_kick,
                "prop_mode_id": "ball_still",
                "z_index": idle_z,
                "anim": {
                    "pos": [{"t": round(k["t"], 4), "x": k["x"], "y": k["y"], **({"ground_y": k["ground_y"]} if "ground_y" in k else {})} for k in routes_pos if k["t"] <= t_kick],
                    "scale": [{"t": round(k["t"], 4), "s": k["s"]} for k in routes_scale if k["t"] <= t_kick],
                    "rot": [{"t": round(k["t"], 4), "r": k["r"]} for k in routes_rot if k["t"] <= t_kick]
                }
            })
            
    flight_t_start = t_kick

    is_goal_val = shot_context.get("is_goal", getattr(playbook, 'is_goal', False if getattr(playbook, 'outcome', '') in ('gk_catch', 'miss') else True))
    if is_goal_val:
        flight_keys_pos = [{"t": round(k["t"] - flight_t_start, 4), "x": k["x"], "y": k["y"], **({"ground_y": k["ground_y"]} if "ground_y" in k else {})} for k in routes_pos if flight_t_start <= k["t"] <= t_goal + 1e-4]
        flight_keys_scale = [{"t": round(k["t"] - flight_t_start, 4), "s": k["s"]} for k in routes_scale if flight_t_start <= k["t"] <= t_goal + 1e-4]
        flight_keys_rot = [{"t": round(k["t"] - flight_t_start, 4), "r": k["r"]} for k in routes_rot if flight_t_start <= k["t"] <= t_goal + 1e-4]

        net_keys_pos = [{"t": max(0.0, round(k["t"] - t_goal, 4)), "x": k["x"], "y": k["y"], **({"ground_y": k["ground_y"]} if "ground_y" in k else {})} for k in routes_pos if k["t"] >= t_goal - 1e-4]
        net_keys_scale = [{"t": max(0.0, round(k["t"] - t_goal, 4)), "s": k["s"]} for k in routes_scale if k["t"] >= t_goal - 1e-4]
        net_keys_rot = [{"t": max(0.0, round(k["t"] - t_goal, 4)), "r": k["r"]} for k in routes_rot if k["t"] >= t_goal - 1e-4]

        mode_timeline.extend([
            {
                "t_start": flight_t_start,
                "t_end": t_goal,
                "prop_mode_id": "ball_flight",
                "z_index": dynamic_z_index,
                "anim": {
                    "pos": flight_keys_pos,
                    "scale": flight_keys_scale,
                    "rot": flight_keys_rot
                }
            },
            {
                "t_start": t_goal,
                "t_end": shot_context.get("total_duration", 6.0),
                "prop_mode_id": "ball_flight",
                "z_index": z_index_in_net,
                "anim": {
                    "pos": net_keys_pos,
                    "scale": net_keys_scale,
                    "rot": net_keys_rot
                }
            }
        ])
    else:
        _miss_out_tl = str(shot_context.get("miss_outcome") or getattr(playbook, "outcome", "") or "").strip().lower()
        _is_miss_tl = (
            bool(shot_context.get("is_miss", False))
            or _miss_out_tl in ("miss_over", "miss_wide")
            or (isinstance(ball_impact, dict) and ball_impact.get("type") == "miss")
        )
        if _is_miss_tl:
            block_dir = "ueber_tor" if _miss_out_tl == "miss_over" else "neben_tor"
            is_catch = False
        else:
            block_dir = getattr(playbook, "block_direction", shot_context.get("block_direction", "ins_feld"))
            is_catch = (
                getattr(playbook, "gk_behavior", "block") == "catch"
                or getattr(playbook, "outcome", "") == "gk_catch"
                or shot_context.get("gk_behavior") == "catch"
            )
        if is_catch:
            # Standalone Ball endet exakt 1 Frame bevor der Blender-Ball im GK-Sprite
            # am Kontaktframe sichtbar wird (kein Doppelball, kein Leerframe).
            t_catch_end = round(max(flight_t_start, t_goal - (1.0 / max(1.0, fps))), 4)
            catch_pos = [
                {"t": round(k["t"] - flight_t_start, 4), "x": k["x"], "y": k["y"], **({"ground_y": k["ground_y"]} if "ground_y" in k else {})}
                for k in routes_pos
                if flight_t_start <= round(k["t"], 4) <= round(t_goal, 4) and k.get("x", 0) > -1000.0
            ]
            t_rel_goal = round(t_goal - flight_t_start, 4)
            if not catch_pos or abs(catch_pos[-1]["t"] - t_rel_goal) > 1e-4:
                catch_pos.append({
                    "t": t_rel_goal,
                    "x": round(ball_tx, 2),
                    "y": round(ball_ty, 2),
                    **({"ground_y": round(ball_ty_low, 2)} if ball_ty_low is not None else {})
                })

            catch_scale = [
                {"t": round(k["t"] - flight_t_start, 4), "s": k["s"]}
                for k in routes_scale
                if flight_t_start <= round(k["t"], 4) <= round(t_goal, 4)
            ]
            if not catch_scale or abs(catch_scale[-1]["t"] - t_rel_goal) > 1e-4:
                final_s = 1.0 if use_proj_for_view else scale_target
                catch_scale.append({"t": t_rel_goal, "s": round(final_s, 4)})

            catch_rot = [
                {"t": round(k["t"] - flight_t_start, 4), "r": k["r"]}
                for k in routes_rot
                if flight_t_start <= round(k["t"], 4) <= round(t_goal, 4)
            ]
            if not catch_rot or abs(catch_rot[-1]["t"] - t_rel_goal) > 1e-4:
                catch_rot.append({"t": t_rel_goal, "r": round(initial_rot + flight_spin, 2)})

            mode_timeline.extend([
                {
                    "t_start": flight_t_start,
                    "t_end": t_catch_end,
                    "prop_mode_id": "ball_flight",
                    "z_index": dynamic_z_index,
                    "anim": {
                        "pos": catch_pos,
                        "scale": catch_scale,
                        "rot": catch_rot
                    }
                }
            ])
        elif block_dir == "ueber_tor":
            # Switch layer: ball flies towards goal in front of GK, but once tipped over the crossbar (t >= t_crossbar),
            # it switches to z_index_behind_goal (behind GK and behind goal crossbar / net mask)!
            t_crossbar = round(t_goal + 0.10, 4)
            mode_timeline.extend([
                {
                    "t_start": flight_t_start,
                    "t_end": t_crossbar,
                    "prop_mode_id": "ball_flight",
                    "z_index": dynamic_z_index,
                    "anim": {
                        "pos": [{"t": round(k["t"] - flight_t_start, 4), "x": k["x"], "y": k["y"], **({"ground_y": k["ground_y"]} if "ground_y" in k else {})} for k in routes_pos if flight_t_start <= round(k["t"], 4) <= t_crossbar],
                        "scale": [{"t": round(k["t"] - flight_t_start, 4), "s": k["s"]} for k in routes_scale if flight_t_start <= round(k["t"], 4) <= t_crossbar],
                        "rot": [{"t": round(k["t"] - flight_t_start, 4), "r": k["r"]} for k in routes_rot if flight_t_start <= round(k["t"], 4) <= t_crossbar]
                    }
                },
                {
                    "t_start": t_crossbar,
                    "t_end": shot_context.get("total_duration", 6.0),
                    "prop_mode_id": "ball_flight",
                    "z_index": z_index_behind_goal,
                    "anim": {
                        "pos": [{"t": round(k["t"] - t_crossbar, 4), "x": k["x"], "y": k["y"], **({"ground_y": k["ground_y"]} if "ground_y" in k else {})} for k in routes_pos if round(k["t"], 4) >= t_crossbar],
                        "scale": [{"t": round(k["t"] - t_crossbar, 4), "s": k["s"]} for k in routes_scale if round(k["t"], 4) >= t_crossbar],
                        "rot": [{"t": round(k["t"] - t_crossbar, 4), "r": k["r"]} for k in routes_rot if round(k["t"], 4) >= t_crossbar]
                    }
                }
            ])
        else:
            mode_timeline.extend([
                {
                    "t_start": flight_t_start,
                    "t_end": shot_context.get("total_duration", 6.0),
                    "prop_mode_id": "ball_flight",
                    "z_index": dynamic_z_index,
                    "anim": {
                        "pos": [{"t": round(k["t"] - flight_t_start, 4), "x": k["x"], "y": k["y"], **({"ground_y": k["ground_y"]} if "ground_y" in k else {})} for k in routes_pos if flight_t_start <= k["t"]],
                        "scale": [{"t": round(k["t"] - flight_t_start, 4), "s": k["s"]} for k in routes_scale if flight_t_start <= k["t"]],
                        "rot": [{"t": round(k["t"] - flight_t_start, 4), "r": k["r"]} for k in routes_rot if flight_t_start <= k["t"]]
                    }
                }
            ])

    ball_prop = {
        "prop_entity_id": "ball",
        "prop_id": "ball_standard",
        "prop_mode_id": "ball_still",
        "src": "assets/props/ball/ball_standard.png",
        "z_index": dynamic_z_index,
        "use_projection_scale": use_proj_for_view,
        "scale_factor": _ball_scale_factor,
        "mode_timeline": mode_timeline
    }
    
    return [ball_prop]
