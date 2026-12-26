from pathlib import Path
from typing import Any
import math

from pipeline.core.common import require
from pipeline.core.pitch import Pitch
from pipeline.core.background import resolve_background
from pipeline.playbook_models import PenaltyPlaybook
from pipeline.playbook_helpers import init_base_timeline, get_ball_drop_physics, get_action_duration, get_camera_preset, calculate_smart_camera_framing, get_celebration_camera_offset_y
from pipeline.core.common import Z_SHOOTER
from pipeline.resolvers.gk_resolver import GK_SPAWN_Y, GK_CENTER_X, GK_LANDING_Y, GK_ROUTE_Y
from pipeline.resolvers.gk_resolver import resolve_goalkeeper
from pipeline.resolvers.shot_resolver import resolve_shot_physics
from pipeline.resolvers.shot_helpers import resolve_ball_target, calculate_shot_flight_duration

def build_penalty_timeline(playbook: PenaltyPlaybook, pitch: Pitch, view_id: str, bg_ctx: dict = None) -> dict:
    """
    Erstellt die Timeline für einen Elfmeter (Penalty).
    Der Schütze steht zentral, der Torwart auf der Linie. Keine Mauer.
    """
    # 1. Bestimme Kamerawinkel für die Akteure basierend auf der View
    is_away_goal = bool(
        "away_goal" in str(playbook.view)
        or getattr(playbook, "is_away", False)
        or getattr(playbook, "is_away_goal", False)
        or getattr(playbook, "goal_side", "") == "away"
        or getattr(pitch, "is_away", False)
        or getattr(pitch, "goal_side", "") == "away"
        or (bg_ctx and bg_ctx.get("goal_side") == "away")
    )
    is_front = ("front" in view_id or "striker" in view_id or "goal_view" in view_id or "goal_review" in view_id)
    
    # ── Target via Logical Coordinates (SSOT) ───────────────────────────────────
    direction = 1.0 if (not is_front and is_away_goal) else -1.0
    goal_x = 52.5 if (not is_front and is_away_goal) else -52.5
    goal_y = 0.0
    
    if is_front:
        from pipeline.playbook_helpers import rotate_cam_view
        shooter_view = rotate_cam_view("CAM_back", view_id)
        gk_view      = rotate_cam_view("CAM_front", view_id)
    else:
        shooter_view = "CAM_side_left" if not is_away_goal else "CAM_side_right"
        gk_view      = "CAM_side_right" if not is_away_goal else "CAM_side_left"
            
    # 2. Lade Flugkurven-Preset
    paths_cfg = bg_ctx.get("paths_cfg", {}) if bg_ctx else {}
    base_dir = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent.parent.parent))

    # ── Penalty-Config (SSOT: config/playbooks/penalty_timing.json) ──────────
    import json as _json
    _pen_cfg_path = base_dir / "config" / "playbooks" / "penalty_timing.json"
    try:
        _pen_cfg = _json.loads(_pen_cfg_path.read_text(encoding="utf-8-sig"))
    except Exception:
        _pen_cfg = {}
    _pen_timing   = _pen_cfg.get("timing",    {})
    _pen_placement = _pen_cfg.get("placement", {})
    _pen_shot     = _pen_cfg.get("shot",      {})

    # ── Ball and Shots Config (Trajectories) ──────────
    _ball_cfg_path = base_dir / "config" / "engine" / "ball_and_shots.json"
    import json
    try:
        _ball_cfg = json.loads(_ball_cfg_path.read_text(encoding="utf-8-sig"))
        trajectories_cfg = _ball_cfg.get("trajectories", {})
        traj_key = getattr(playbook, "ball_trajectory", "power")
        if getattr(playbook, "shot_style", "") == "panenka" or traj_key == "panenka":
            traj_key = "panenka"
        elif traj_key == "chip" and "chip" not in trajectories_cfg:
            traj_key = "lob"
        t_cfg = trajectories_cfg.get(traj_key, trajectories_cfg.get("power", {}))
    except Exception:
        traj_key = "power"
        t_cfg = {}
        
    fps = float(t_cfg.get("fps", 30.0))
    zenith_meters = float(t_cfg.get("zenith_meters", 1.2))
    lat_offset = float(t_cfg.get("curve_magnitude", 150.0)) if traj_key == "curveshoot" else 0.0
    apex_p = float(t_cfg.get("apex_p", 0.5))
    spin = float(t_cfg.get("spin_degrees", 720.0))

    penalty_x = goal_x - (11.0 * direction)
    penalty_y = 0.0

    anchors = pitch.anchors

    # ── Target via Logical Coordinates (SSOT) ───────────────────────────────────
    target_lower = getattr(playbook, "target", "mid_high").lower()
    gk_behavior = getattr(playbook, "gk_behavior", "block")

    target_side_for_fallback = "left" if "left" in target_lower else ("right" if "right" in target_lower else "center")
    target_y = -3.5 if target_side_for_fallback == "left" else (3.5 if target_side_for_fallback == "right" else 0.0)

    # ── Dynamische Schussdauer nach physikalischer Distanz (m / speed_mps) ─────
    shot_dist_meters = math.hypot(penalty_x - goal_x, penalty_y - target_y)
    flight_dur = calculate_shot_flight_duration(
        shot_dist_meters,
        t_cfg,
        fallback_duration=_pen_timing.get("flight_dur_sec", 0.5)
    )
    
    # Nutze exklusive 3D -> 2D Projektion für das Tor-Target!
    # ABER: Falls der User manuelle 2D-Anchors für das Target mitliefert (z.B. "left_corner"),
    # hat dieser Anchor absolute Priorität (insbesondere wichtig für side_view!)
    if target_lower in anchors:
        pure_ball_tx = float(anchors[target_lower]["x"])
        pure_ball_ty = float(anchors[target_lower]["y"])
    else:
        pure_ball_tx, pure_ball_ty = pitch.logical_to_screen(goal_x, target_y)

    # Hole noch die Metadaten aus dem alten Resolver (für is_high etc.)
    lp = pitch.goal_targets.get("left_post_goalline", {}) if hasattr(pitch, "goal_targets") else {}
    rp = pitch.goal_targets.get("right_post_goalline", {}) if hasattr(pitch, "goal_targets") else {}
    goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else 1279.25

    bt = resolve_ball_target(
        target_lower=target_lower,
        is_away_goal=is_away_goal,
        goal_targets=pitch.goal_targets,
        gk_behavior=gk_behavior,
        is_goal=playbook.is_goal,
        fallback_tx=pure_ball_tx,
        fallback_ty=pure_ball_ty,
        gk_base_x=goal_mid_x,
    )
    # Übernehme die berechneten Koordinaten aus der SSOT
    ball_tx     = bt["ball_tx"]
    ball_ty     = bt["ball_ty"]
    
    target_side = bt["target_side"]
    is_corner   = bt["is_corner"]
    is_high     = bt["is_high"]

    # ── Middle-Targets: GK bleibt zentriert (keine Seite) ────────────────────
    _target_lower = playbook.target.lower()
    if "middle_high" in _target_lower:
        target_side = "middle_high"
        is_high     = True
    elif "middle" in _target_lower and "high" not in _target_lower:
        target_side = "middle"
        is_high     = False

    # ── Shooter Placement: 3D-Meter in 2D projizieren ────────────────────────
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()

    # Logischer Elfmeterpunkt: Genau 11 logische Einheiten (Meter) vor dem Tor
    penalty_x = goal_x - (11.0 * direction)
    penalty_y = 0.0
    
    pure_ball_sx, pure_ball_sy = pitch.logical_to_screen(penalty_x, penalty_y)
    
    ball_screen_x = pure_ball_sx
    ball_screen_y = pure_ball_sy + _pen_placement.get("ball_offset_y_px", 0.0)

    from pipeline.playbook_helpers import get_shooter_placement
    
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()
    
    # Offset für Rechtsfuß: Der Schütze steht leicht links vom Ball (logisch gesehen)
    foot_ly = -0.5 * direction
    
    # ── Schussfuß & Action-ID dynamisch bestimmen ──
    shooter_id = getattr(getattr(playbook, "cast", None), "shooter", "default_germany")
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
        # TODO(Korb B): eigene panenka_l/r Action für geraden Lupfer-Anlauf
        is_left = (shooter_foot == "left")
        shooter_action_id = "free_kick_l" if is_left else "free_kick_r"


    # Asset availability check: Falls der Spieler die Action nicht gerendert hat, Fallback auf verfügbare Kick-Action
    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir
    from pipeline.playbook_helpers import resolve_team_kit

    club_id = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "werder_bremen")
    kit_id = resolve_team_kit(playbook, "attacking")
    _def_kit_id = resolve_team_kit(playbook, "defending")
    _pen_face_mode = normalize_face_mode(getattr(playbook, "face_mode", None) or (bg_ctx or {}).get("face_mode"))
    _pen_actions_root = resolve_actions_output_dir(base_dir, face_mode=_pen_face_mode)
    player_asset_dir = _pen_actions_root / club_id / kit_id / shooter_id / shooter_action_id
    if not player_asset_dir.exists():
        mirrored = shooter_action_id.replace("_r", "_l") if "_r" in shooter_action_id else shooter_action_id.replace("_l", "_r")
        if (_pen_actions_root / club_id / kit_id / shooter_id / mirrored).exists():
            shooter_action_id = mirrored
        else:
            fallback_fk = "free_kick_l" if shooter_foot == "left" else "free_kick_r"
            if (_pen_actions_root / club_id / kit_id / shooter_id / fallback_fk).exists():
                shooter_action_id = fallback_fk
            elif (_pen_actions_root / club_id / kit_id / shooter_id / "free_kick_r").exists():
                shooter_action_id = "free_kick_r"

    # Start zwingend auf der 16,5m Linie
    from pipeline.playbook_helpers import get_shooter_placement
    placement = get_shooter_placement(
        shooter_action_id=shooter_action_id,
        shooter_view=shooter_view,
        ball_screen_x=ball_screen_x,
        ball_screen_y=ball_screen_y,
        foot_px=ball_screen_x,
        foot_py=ball_screen_y,
        bg_ctx=bg_ctx
    )
    start_screen_x = placement["s_off_x"]
    start_screen_y = placement["s_off_y"]
    target_screen_x = placement["s_arr_x"]
    target_screen_y = placement["s_arr_y"]
    shooter_route_x = placement["shooter_route_x"]
    shooter_route_y = placement["shooter_route_y"]
    t_contact = placement["t_kick"]
    
    shooter_idle_pre = _pen_timing.get("shooter_idle_pre_sec", 2.5)
    if getattr(playbook, "tts_enabled", False):
        shooter_idle_pre += _pen_timing.get("tts_extra_idle_sec", 2.5)

    t_kick = round(t_contact + shooter_idle_pre, 3)
    
    free_kick_dur = get_action_duration(shooter_action_id, 1.533)
    t_goal = t_kick + flight_dur
    _post_tail = _pen_timing.get("post_goal_tail_sec", 0.5)
    t_celebrate_start = round(t_goal + _post_tail, 2)
    turn_dur = get_action_duration("fast_turn_180", 0.7)
    run_dur = get_action_duration("fast_run", 3.0)
    total_duration = round(t_celebrate_start + turn_dur + run_dur, 2)
    if getattr(playbook, "tts_enabled", False):
        total_duration = round(total_duration + _pen_timing.get("tts_duration_extra_sec", 4.0), 2)

    timeline = init_base_timeline(playbook, total_duration, view_id)
    
    # ── Camera Track & Dynamic Director (SSOT) ──
    _pen_cam = _pen_cfg.get("camera", {})
    def_zoom = float(_pen_cam.get("default_zoom_9_16", 1.80))
    raw_zoom = getattr(playbook, "zoom_strength", None)
    if raw_zoom is not None and float(raw_zoom) > 0.0:
        zoom_strength = float(raw_zoom)
        # Wenn der alte 1.25 Default übergeben wurde, hebe ihn automatisch auf den neuen 1.80 Standard an
        if abs(zoom_strength - 1.25) < 0.01:
            zoom_strength = def_zoom
    else:
        zoom_strength = def_zoom

    cam_mode = getattr(playbook, "camera_mode", "dynamic").lower()
    timeline["camera_mode"] = cam_mode
    is_static = (cam_mode == "static")

    # 1. Base Framing ermitteln
    if is_side_view:
        from pipeline.core.camera_3d import get_side_view_anchors

        _gc_side = get_side_view_anchors("away" if is_away_goal else "home")["goal_center"]
        goal_line_x = float(_gc_side["x"])
        goal_center_y = float(_gc_side["y"])
        smart_x, smart_y = calculate_smart_camera_framing(
            ball_x=float(ball_screen_x),
            ball_y=float(ball_screen_y),
            target_x=goal_line_x,
            target_y=goal_center_y,
            shooter_spawn_x=float(start_screen_x),
            shooter_spawn_y=float(start_screen_y),
            zoom=zoom_strength,
            bg_ctx=bg_ctx,
            cam_cfg=_pen_cam,
            aspect_ratio=timeline["render"].get("aspect_ratio", "9:16"),
            is_side_view=True
        )
        base_cam_x = smart_x
        base_cam_y = smart_y
        pan_x_side = -float(_pen_cam.get("side_view_pan_x", -120.0)) if is_away_goal else float(_pen_cam.get("side_view_pan_x", -120.0))
        impact_cam_x = round(goal_line_x + pan_x_side, 2)
        impact_cam_y = round(goal_center_y - 60.0 + (float(_pen_cam.get("target_pan_y_px", -45.0)) if is_high else 0.0), 2)
    else:
        # Front View: Tor zentriert bei X ~ 1258.4, Y ~ 745.0
        goal_center_x = float(ball_screen_x)
        goal_center_y = float(_pen_cam.get("front_view_center_y", 745.0))
        
        spawn_y_off = float(_pen_cfg.get("placement", {}).get("spawn_y_offset_px", 50.0))
        smart_x, smart_y = calculate_smart_camera_framing(
            ball_x=float(ball_screen_x),
            ball_y=float(ball_screen_y),
            target_x=goal_center_x,
            target_y=goal_center_y,
            shooter_spawn_x=float(ball_screen_x),
            shooter_spawn_y=float(ball_screen_y) + spawn_y_off,
            zoom=zoom_strength,
            bg_ctx=bg_ctx,
            cam_cfg=_pen_cam,
            aspect_ratio=timeline["render"].get("aspect_ratio", "9:16")
        )
        base_cam_x = smart_x
        base_cam_y = smart_y
        
        corner_pan_x = float(_pen_cam.get("corner_pan_x_px", 100.0))
        target_pan_y = float(_pen_cam.get("target_pan_y_px", -45.0))
        
        if "left" in target_lower or target_side == "left":
            pan_x = -corner_pan_x
        elif "right" in target_lower or target_side == "right":
            pan_x = corner_pan_x
        else:
            pan_x = 0.0
            
        pan_y = target_pan_y if (is_high or "corner" in target_lower or "high" in target_lower) else (target_pan_y * 0.5)
        
        impact_cam_x = round(goal_center_x + pan_x, 2)
        impact_cam_y = round(goal_center_y + pan_y, 2)

    impact_hold = float(_pen_cam.get("impact_hold_sec", 0.25))
    impact_zoom = round(zoom_strength + float(_pen_cam.get("impact_zoom_boost", 0.08)), 2)
    t_impact_end = round(t_goal + impact_hold, 2)

    if is_static:
        timeline["compensate_target_depth"] = False
        timeline["camera_track"] = [
            {"t": 0.0, "x": base_cam_x, "y": base_cam_y, "zoom": zoom_strength, "ease": "linear"},
            {"t": total_duration, "x": base_cam_x, "y": base_cam_y, "zoom": zoom_strength, "ease": "linear"}
        ]
    else:
        # Dynamic Director (3 Phasen)
        timeline["compensate_target_depth"] = True
        cam_track = [
            # Phase 1: Pre-Kick bis kurz vor Schusskontakt (Fokus felsenfest auf Schütze & Tor)
            {
                "t": 0.0,
                "x": base_cam_x,
                "y": base_cam_y,
                "zoom": zoom_strength,
                "ease": "linear"
            },
            {
                "t": round(max(0.0, t_kick - 0.05), 3),
                "x": base_cam_x,
                "y": base_cam_y,
                "zoom": zoom_strength,
                "ease": "ease_out"
            },
            # Phase 2: Dynamischer Schwenk in die Schussecke / Torwart-Parade
            {
                "t": round(t_goal, 3),
                "x": impact_cam_x,
                "y": impact_cam_y,
                "zoom": impact_zoom,
                "ease": "linear"
            },
            # Kurzer Verweil-Moment (Ball im Netz / Hechtsprung)
            {
                "t": t_impact_end,
                "x": impact_cam_x,
                "y": impact_cam_y,
                "zoom": impact_zoom,
                "ease": "ease_in_out"
            }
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
        # Phase 3: Jubel oder Parade
        cel_offset_y = get_celebration_camera_offset_y(
            zoom=zoom_strength,
            bottom_margin_pct=float(_pen_cam.get("smart_framing_bottom_margin_pct", 0.12)),
            aspect_ratio=timeline["render"].get("aspect_ratio", "9:16")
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

    timeline["duration"] = total_duration
    timeline["render"] = timeline.get("render", {})
    timeline["render"]["aspect_ratio"] = getattr(playbook, "aspect_ratio", "9:16")
    if getattr(playbook, "aspect_ratio", "9:16") == "16:9":
        timeline.pop("camera_track", None)
        timeline["compensate_target_depth"] = False

    t_after_kick = round(shooter_idle_pre + free_kick_dur, 2)
    post_kick_idle = round(max(0.0, total_duration - t_after_kick), 2)
    
    # Calculate follow-through momentum for perfectly linear translation
    # FIX: CONTACT-LOCK (No Drift after kick)
    # The route will end exactly at t_contact with full shooter_route_x and y
    follow_x = shooter_route_x
    follow_y = shooter_route_y
    
    vars_dict = {
        "shooter_idle_pre": shooter_idle_pre,
        "shooter_action_id": shooter_action_id,
        "run_up_dur": 0.0,
        "free_kick_dur": free_kick_dur,
        "shooter_contact_f": 23,
        "t_contact": t_contact,
        "t_kick": t_contact + shooter_idle_pre,
        "shooter_route_x": shooter_route_x,
        "shooter_route_y": shooter_route_y,
        "mid_x": 0.0,
        "mid_y": 0.0,
        "end_x": 0.0,
        "end_y": 0.0,
        "follow_x": follow_x,
        "follow_y": follow_y,
        "post_kick_idle": post_kick_idle
    }
    
    # Load choreography from penalty_timing.json SSOT
    from pipeline.resolvers.shot_helpers import resolve_placeholders
    choreo = _pen_cfg.get("choreography", {})
    shooter_actions = resolve_placeholders(choreo.get("shooter", []), vars_dict)
    
    # =========================================================================
    # FIX 3: STRICT 2-POINT ROUTE OVERRIDE (Anti-Freeze)
    # =========================================================================
    for action in shooter_actions:
        if action.get("action_id") in [shooter_action_id, "free_kick", "free_kick_r", "free_kick_l"]:
            action["routes"] = [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": float(t_contact), "x": float(shooter_route_x), "y": float(shooter_route_y)},
                {"t": float(free_kick_dur), "x": float(shooter_route_x), "y": float(shooter_route_y)}
            ]
    # ── Pre-initialize Rebound & Follow-Up Variables ─────────────────────────
    block_dir = getattr(playbook, "block_direction", "ins_feld")
    has_followup = bool(getattr(playbook, "has_followup", False))
    rebound_anchor = getattr(playbook, "rebound_anchor", None)
    followup_actor = getattr(playbook, "followup_actor", "shooter")
    followup_action = getattr(playbook, "followup_action", "volley")
    followup_player = getattr(playbook, "followup_player", "")
    followup_target_str = getattr(playbook, "followup_target", "goal_right_corner")
    f_ball_tx = ball_tx
    f_ball_ty = ball_ty
    f_ball_ty_low = bt.get("ball_ty_low", ball_ty)
    followup_flight_dur = 0.48
    t_rebound_contact = t_goal + 0.75
    rebound_target_height_z = 0.0

    # Entferne die alten hardcodierten Follow-up-Aktionen, falls der User komplett in idle freezen will.
    # Alternativ könnten wir sie behalten, wenn post_kick_idle = 0 wäre, aber "muss danach in idle freezen" ist eindeutig.
    if playbook.is_goal:

        # Falls in der config ein Idle-Block angehängt wurde, entfernen wir ihn für das Tor
        if shooter_actions and shooter_actions[-1].get("action_id") == "idle":
            shooter_actions.pop()
            
        fast_run_dur = 2.0
        from pipeline.physics.player_physics import get_player_speed
        run_speed = get_player_speed("celebration", bg_ctx)
        if "side" not in view_id:
            run_dir = 1.0 if is_away_goal else -1.0
        else:
            run_dir = 1.0 if view_id == "CAM_side_right" else -1.0
        
        # Visuelles Clamping über Anker!
        anchors = bg_ctx.get("anchors", {})
        canvas = bg_ctx.get("canvas", {"w": 2560, "h": 1440})
        scale_x = float(canvas["w"]) / 2560.0
        
        if "side" not in view_id:
            from pipeline.playbook_helpers import calculate_sideline_target_x
            target_x_abs = calculate_sideline_target_x(bg_ctx, run_dir, target_screen_y, padding=60.0)
            
            s_target_x = target_x_abs
            total_target_x = round(s_target_x - target_screen_x, 2)
            total_target_y = 0.0
            turn_view = "CAM_back"
            run_view = "CAM_side_left" if run_dir < 0 else "CAM_side_right"
            turn_action = "turn_to_run_l" if total_target_x < 0 else "turn_to_run_r"
        else:
            # In side_view: X stays constant (total_target_x = 0.0), Y moves down to bottom sideline (+Y, target_ly = 33.0)
            shooter_lx = -52.5 + 11.0 if not is_away_goal else (52.5 - 11.0)
            _, s_target_y = pitch.logical_to_screen(shooter_lx, 33.0)
            total_target_x = 0.0
            total_target_y = round(s_target_y - target_screen_y, 2)
            turn_action = "turn_to_run_r" if is_away_goal else "turn_to_run_l"
            turn_view = "CAM_side_right" if is_away_goal else "CAM_side_left"
            from pipeline.resolvers.open_play_steps import compute_relative_turn_view
            run_view = compute_relative_turn_view(turn_view, turn_action)
            
        turn_dur = get_action_duration(turn_action, 0.7)
        
        turn_move_dur = max(0.0, turn_dur - 1.0)
        
        # Calculate dynamic duration based on fixed homography distance and physical speed (shortened to save compute/time like in openplay)
        screen_dist = __import__("math").hypot(total_target_x, total_target_y)
        total_move_dur = screen_dist / run_speed if run_speed > 0 else 2.0
        
        if "side" not in view_id:
            # Front View: Natürliches, sportliches Jubellauftempo (~122.5 px/s statt 280 px/s Rocket Sprint)
            # Aufteilung: Turn führt bereits weich in den Lauf (35px), Fast Run (2.0s) überbrückt die restlichen 245px
            fast_run_dur = 2.0
            turn_target_x = round(run_dir * 35.0, 2)
            turn_target_y = 0.0
            target_x = round(run_dir * 245.0, 2)
            target_y = 0.0
            t_turn_start_move = round(turn_dur * 0.5, 3)
        else:
            # Side View: Berechnet über move_scale und physical run_speed
            max_run_dur = 1.0
            fast_run_dur = min(max_run_dur, round(max(0.1, total_move_dur - turn_move_dur), 2))
            move_scale = (turn_move_dur + fast_run_dur) / total_move_dur if total_move_dur > 0 else 1.0
            eff_target_x = total_target_x * move_scale
            eff_target_y = total_target_y * move_scale
            ratio = turn_move_dur / (turn_move_dur + fast_run_dur) if (turn_move_dur + fast_run_dur) > 0 else 0.0
            turn_target_x = round(eff_target_x * ratio, 2)
            turn_target_y = round(eff_target_y * ratio, 2)
            target_x = round(eff_target_x - turn_target_x, 2)
            target_y = round(eff_target_y - turn_target_y, 2)
            t_turn_start_move = round(max(0.0, turn_dur - turn_move_dur), 3)
        
        # Calculate EXACT mathematical t_start for the follow-up sequence
        exact_t_end = sum(float(a.get("duration_sec", 0.0)) for a in shooter_actions)
        
        # Shortened arm raise celebration (1.5s)
        raise_arms_dur = 1.5
        
        shooter_actions.extend([
            { "action_id": turn_action, "duration_sec": turn_dur, "view": turn_view,
              "t_start": exact_t_end,
              "routes": [
                  {"t": 0.0, "x": 0.0, "y": 0.0}, 
                  {"t": t_turn_start_move, "x": 0.0, "y": 0.0},
                  {"t": float(turn_dur), "x": float(turn_target_x), "y": float(turn_target_y)}
              ]
            },
            { "action_id": "fast_run", "duration_sec": fast_run_dur, "view": run_view, "loop_allowed": True,
              "t_start": exact_t_end + turn_dur,
              "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(fast_run_dur), "x": float(target_x), "y": float(target_y)}]
            },
            { "action_id": "raise_arms", "duration_sec": raise_arms_dur, "loop_allowed": False, "view": run_view,
              "t_start": exact_t_end + turn_dur + fast_run_dur,
              "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(raise_arms_dur), "x": 0.0, "y": 0.0}]
            }
        ])
        
        req_total = exact_t_end + turn_dur + fast_run_dur + raise_arms_dur
        total_duration = round(req_total, 2)
        timeline["duration_sec"] = total_duration
        if "render" in timeline:
            timeline["render"]["duration_sec"] = total_duration
    else:
        # Not a goal (Block / Catch / Miss)
        _is_side_pen = "side" in str(bg_ctx.get("view_id", "")).lower()
        pitch_y_far = float(bg_ctx.get("player_projection", {}).get("y_far", 944.0)) if bg_ctx else 944.0
        pitch_y_near = float(bg_ctx.get("player_projection", {}).get("y_near", 1317.0)) if bg_ctx else 1317.0
        _default_reb_y_pen = round(min(pitch_y_near - 25.0, max(pitch_y_far + 40.0, float(bt.get("ball_ty_low", ball_ty)) + 15.0)), 2) if _is_side_pen else 805.0
        reb_x = float(rebound_anchor.get("x", ball_tx)) if (rebound_anchor and isinstance(rebound_anchor, dict) and "x" in rebound_anchor) else ball_tx
        reb_y = float(rebound_anchor.get("y", _default_reb_y_pen)) if (rebound_anchor and isinstance(rebound_anchor, dict) and "y" in rebound_anchor) else _default_reb_y_pen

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
                from engine.pipeline.core.action_library import get_action_metadata
                try:
                    _hdr_meta = get_action_metadata("header", project_root=base_dir)
                except Exception:
                    _hdr_meta = {}
                _hdr_t = _hdr_meta.get("timing") or {}
                _hdr_fps = max(1.0, float(_hdr_t.get("fps", 30.0) or 30.0))
                _hdr_f_start = int(_hdr_t.get("frame_start", 1))
                _hdr_f_end = int(_hdr_t.get("frame_end", 35))
                _hdr_contact_f = int(_hdr_t.get("contact_frame", 20))
                _hdr_dur_ssot = round(max(1, _hdr_f_end - _hdr_f_start + 1) / _hdr_fps, 3)
                f_act_dur = get_action_duration("header", _hdr_dur_ssot)
                f_contact_sec = round(max(0, _hdr_contact_f - _hdr_f_start) / _hdr_fps, 3)
                base_reb_dur = round(max(0.85, f_contact_sec + 0.25), 2)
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
                    gx_log, gy_log = pitch.screen_to_logical(ball_tx, ball_ty_low)
                    rx_log, ry_log = pitch.screen_to_logical(reb_x, reb_y)
                    reb_dist_m = math.hypot(rx_log - gx_log, ry_log - gy_log)
                    calc_dur = round(reb_dist_m / deflect_speed, 2)
                    if followup_action == "header":
                        # Header contact derived dynamically from SSOT header.json (contact_frame=20 -> ~0.633s).
                        # Rebound ball arcs high and hangs long enough for the attacker to leap after seeing the GK block.
                        min_hdr_reb = round(max(0.85, f_contact_sec + 0.22), 2)
                        max_hdr_reb = round(max(min_hdr_reb + 0.25, f_contact_sec + 0.50), 2)
                        t_reb_dur = max(min_hdr_reb, min(max_hdr_reb, max(calc_dur, base_reb_dur)))
                    else:
                        t_reb_dur = max(0.80, min(1.35, calc_dur))
                except Exception:
                    t_reb_dur = base_reb_dur
            else:
                t_reb_dur = base_reb_dur

            t_reb_arrive = round(t_goal + t_reb_dur, 3)
            t_act_start = round(t_reb_arrive - f_contact_sec, 3)

            # Calculate exact contact anchor offset and player scale at rebound spot
            actions_dir = base_dir / "config" / "actions"
            from pipeline.playbook_helpers import get_action_contact_screen_offset
            from pipeline.physics.player_physics import get_player_scale
            f_player_scale = get_player_scale(reb_y, bg_ctx)
            c_off_x, c_off_y = get_action_contact_screen_offset(f_act_id, shooter_view, f_player_scale, actions_dir)

            # Player root position on pitch so that the action's contact anchor aligns with the ball
            target_root_x = round(reb_x - c_off_x, 2)
            target_root_y = round(reb_y, 2)
            rebound_target_height_z = round(abs(c_off_y), 2)

            if followup_actor == "shooter":
                if shooter_actions and shooter_actions[-1].get("action_id") == "idle":
                    shooter_actions.pop()

                cur_x = start_screen_x + shooter_route_x
                cur_y = start_screen_y + shooter_route_y
                dx = round(target_root_x - cur_x, 2)
                dy = round(target_root_y - cur_y, 2)
                dist = math.hypot(dx, dy)

                # Athletic sprint duration based on SSOT player speed (player_defaults.json)
                from pipeline.physics.player_physics import get_player_speed
                from pipeline.core.vector_math import resolve_actor_view_from_vectors
                run_speed = get_player_speed("striker", bg_ctx)
                calc_dur = round(dist / max(10.0, run_speed), 3)
                # Bind-Transition (bind_idle_to_run = 0.267s) vor fast_run einplanen, damit powershot nicht verschoben wird
                bind_reserve = 0.267
                max_sprint_window = max(0.35, round(t_act_start - (shooter_idle_pre + 0.70 + bind_reserve), 3))
                sprint_dur = round(min(max_sprint_window, max(0.40, min(1.20, calc_dur))), 3)
                t_sprint_start = round(t_act_start - sprint_dur, 3)
                t_rebound_contact = round(t_act_start + f_contact_sec, 3)

                # Dynamische Action-Kamera aus Bewegungsvektor (dx, dy) ableiten (kein seitliches Rutschen in CAM_back!)
                sprint_view = (
                    resolve_actor_view_from_vectors(
                        (0.0, 0.0),
                        (dx, dy),
                        camera_view=view_id,
                        fallback_view=shooter_view,
                        use_eight_way=True,
                    )
                    if dist >= 15.0
                    else shooter_view
                )

                # Delay / pause between kick and sprint is absorbed in idle BEFORE fast_run
                # so the player never hesitates or freezes right before the shot.
                # action_optimizer carves bind_idle_to_run out of fast_run, so free_kick joins directly at t_sprint_start.
                t_kick_finished = round(shooter_idle_pre + free_kick_dur, 3)
                if t_sprint_start >= t_kick_finished:
                    # Free kick completes full follow-through
                    if shooter_actions and shooter_actions[-1].get("action_id") == shooter_action_id:
                        shooter_actions[-1]["duration_sec"] = free_kick_dur
                        shooter_actions[-1]["routes"] = [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": float(t_contact), "x": float(shooter_route_x), "y": float(shooter_route_y)},
                            {"t": float(free_kick_dur), "x": float(shooter_route_x), "y": float(shooter_route_y)}
                        ]
                    idle_before_sprint = round(t_sprint_start - t_kick_finished, 3)
                    if idle_before_sprint > 0.01:
                        shooter_actions.append({
                            "action_id": "idle",
                            "duration_sec": idle_before_sprint,
                            "loop_allowed": True,
                            "view": shooter_view,
                            "t_start": t_kick_finished,
                            "routes": [
                                {"t": 0.0, "x": 0.0, "y": 0.0},
                                {"t": float(idle_before_sprint), "x": 0.0, "y": 0.0}
                            ]
                        })
                else:
                    # Quick rebound: trim free_kick follow-through cleanly so fast_run starts seamlessly at t_sprint_start
                    if shooter_actions and shooter_actions[-1].get("action_id") == shooter_action_id:
                        eff_kick_dur = round(max(0.70, t_sprint_start - shooter_idle_pre), 3)
                        shooter_actions[-1]["duration_sec"] = eff_kick_dur
                        shooter_actions[-1]["routes"] = [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": float(min(eff_kick_dur, t_contact)), "x": float(shooter_route_x), "y": float(shooter_route_y)},
                            {"t": float(eff_kick_dur), "x": float(shooter_route_x), "y": float(shooter_route_y)}
                        ]
                        idle_before_sprint = round(t_sprint_start - (shooter_idle_pre + eff_kick_dur), 3)
                        if idle_before_sprint > 0.01:
                            shooter_actions.append({
                                "action_id": "idle",
                                "duration_sec": idle_before_sprint,
                                "loop_allowed": True,
                                "view": shooter_view,
                                "t_start": round(shooter_idle_pre + eff_kick_dur, 3),
                                "routes": [
                                    {"t": 0.0, "x": 0.0, "y": 0.0},
                                    {"t": float(idle_before_sprint), "x": 0.0, "y": 0.0}
                                ]
                            })

                # Sicherstellen, dass initiales idle-Segment von t=0.0 sauber geloopt ist
                if shooter_actions and shooter_actions[0].get("action_id") == "idle":
                    shooter_actions[0]["loop_allowed"] = True
                    shooter_actions[0].setdefault("view", shooter_view)

                # Post-Shot Jubel statt steifem Idle-Freeze bei Nachschuss-Tor
                post_shot_action = "raise_arms" if followup_action in ("volley", "header") else "idle"
                post_shot_view = sprint_view if post_shot_action == "raise_arms" else shooter_view

                # Smooth sequential motion: fast_run ends exactly at t_act_start, flowing directly into f_act_id
                shooter_actions.extend([
                    {
                        "action_id": "fast_run",
                        "duration_sec": sprint_dur,
                        "loop_allowed": True,
                        "view": sprint_view,
                        "t_start": t_sprint_start,
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": float(sprint_dur), "x": float(dx), "y": float(dy)}
                        ]
                    },
                    {
                        "action_id": f_act_id,
                        "duration_sec": f_act_dur,
                        "view": shooter_view,
                        "t_start": t_act_start,
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": float(f_act_dur), "x": 0.0, "y": 0.0}
                        ]
                    },
                    {
                        "action_id": post_shot_action,
                        "duration_sec": freeze_dur,
                        "loop_allowed": (post_shot_action == "idle"),
                        "view": post_shot_view,
                        "t_start": round(t_act_start + f_act_dur, 3),
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": float(freeze_dur), "x": 0.0, "y": 0.0}
                        ]
                    }
                ])
                req_total = max(t_act_start + f_act_dur + freeze_dur, t_rebound_contact + 1.6) if followup_action in ("volley", "header") else (t_act_start + f_act_dur + freeze_dur)
                total_duration = round(req_total, 2)
                timeline["duration"] = total_duration
                timeline["duration_sec"] = total_duration
                if "render" in timeline:
                    timeline["render"]["duration_sec"] = total_duration

            else:  # attacker or defender
                # Spawn outside the penalty box behind the 16.5m line (visual line at Y=871.0 in front_view;
                # along X=goal_x - 18.0*direction in side_view)
                spawn_16m_x = float(target_root_x)
                if hasattr(pitch, "logical_to_screen"):
                    try:
                        spawn_box_lx = (goal_x - (18.0 * direction))
                        _, target_ly = pitch.screen_to_logical(target_root_x, target_root_y)
                        s_16m_x, s_16m_y = pitch.logical_to_screen(spawn_box_lx, target_ly)
                        spawn_16m_y = round(float(s_16m_y), 2)
                        if _is_side_pen:
                            spawn_16m_x = round(float(s_16m_x), 2)
                    except Exception:
                        spawn_16m_y = _default_reb_y_pen if _is_side_pen else 880.0
                else:
                    spawn_16m_y = _default_reb_y_pen if _is_side_pen else 880.0

                if not _is_side_pen:
                    # In front_view muss der Follow-Up-Spieler sauber hinter der 16er-Linie (y >= 872) warten
                    spawn_16m_y = max(spawn_16m_y, 872.0)

                dx = round(target_root_x - spawn_16m_x, 2)
                dy = round(target_root_y - spawn_16m_y, 2)
                dist = math.hypot(dx, dy)

                # Athletic sprint duration based on SSOT player speed (player_defaults.json)
                from pipeline.physics.player_physics import get_player_speed
                from pipeline.core.vector_math import resolve_actor_view_from_vectors
                role_key = "striker" if followup_actor == "attacker" else "defender"
                run_speed = get_player_speed(role_key, bg_ctx)
                calc_dur = round(dist / max(10.0, run_speed), 3)
                # Einlaufen beginnt nach dem Elfmeter-Abschuss (ab t_kick), nie zu spät aus dem Nichts
                sprint_dur = round(max(0.45, min(1.30, max(calc_dur, t_act_start - (t_kick + 0.15)))), 3)
                t_sprint_start = round(max(t_kick - 0.05, t_act_start - sprint_dur), 3)
                sprint_dur = round(max(0.35, t_act_start - t_sprint_start), 3)
                t_rebound_contact = round(t_act_start + f_contact_sec, 3)

                att_sprint_view = (
                    resolve_actor_view_from_vectors(
                        (0.0, 0.0),
                        (dx, dy),
                        camera_view=view_id,
                        fallback_view=shooter_view,
                        use_eight_way=True,
                    )
                    if dist >= 15.0
                    else shooter_view
                )
                att_post_action = "raise_arms" if (followup_actor == "attacker" and followup_action in ("volley", "header")) else "idle"

                if followup_actor == "attacker":
                    cand_id = followup_player.strip()
                    if not cand_id:
                        f_club = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "werder_bremen")
                        club_json_path = base_dir / "config" / "clubs" / f"{f_club}.json"
                        try:
                            cdata = json.loads(club_json_path.read_text(encoding="utf-8-sig"))
                            roster_atks = cdata.get("roster", {}).get("attackers", []) + cdata.get("roster", {}).get("field_players", [])
                            for p_atk in roster_atks:
                                if p_atk != playbook.cast.shooter:
                                    cand_id = p_atk
                                    break
                        except Exception:
                            pass
                    if not cand_id:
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
                    f_kit_id = _def_kit_id

                spawn_scale = get_player_scale(spawn_16m_y, bg_ctx)
                followup_entity = {
                    "entity_id": f"player_{followup_actor}",
                    "entity_type": "player",
                    "player_id": cand_id,
                    "club_id": f_club_id,
                    "kit_id": f_kit_id,
                    "view": shooter_view,
                    "spawn_offset": {"x": float(spawn_16m_x), "y": float(spawn_16m_y)},
                    "scale_mul": spawn_scale,
                    "z_index": (round((1500.0 if float(spawn_16m_y) < min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0]) else 3200.0) + float(spawn_16m_y) * 0.1, 2) if _is_side_pen else 3500.0),
                    "use_projection_scale": True,
                    "actions": [
                        {
                            "action_id": "idle",
                            "duration_sec": t_sprint_start,
                            "loop_allowed": True,
                            "view": shooter_view,
                            "t_start": 0.0,
                            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(t_sprint_start), "x": 0.0, "y": 0.0}]
                        },
                        {
                            "action_id": "fast_run",
                            "duration_sec": sprint_dur,
                            "loop_allowed": True,
                            "view": att_sprint_view,
                            "t_start": t_sprint_start,
                            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(sprint_dur), "x": float(dx), "y": float(dy)}]
                        },
                        {
                            "action_id": f_act_id,
                            "duration_sec": f_act_dur,
                            "view": shooter_view,
                            "t_start": t_act_start,
                            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(f_act_dur), "x": 0.0, "y": 0.0}]
                        },
                        {
                            "action_id": att_post_action,
                            "duration_sec": freeze_dur,
                            "loop_allowed": (att_post_action == "idle"),
                            "view": shooter_view,
                            "t_start": round(t_act_start + f_act_dur, 3),
                            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(freeze_dur), "x": 0.0, "y": 0.0}]
                        }
                    ]
                }
                timeline["entities"].append(followup_entity)
                req_total = max(t_act_start + f_act_dur + freeze_dur, t_rebound_contact + 1.6) if followup_action in ("volley", "header") else (t_act_start + f_act_dur + freeze_dur)
                total_duration = round(req_total, 2)
                timeline["duration"] = total_duration
                timeline["duration_sec"] = total_duration
                if "render" in timeline:
                    timeline["render"]["duration_sec"] = total_duration

            # Dynamic Camera Framing for Rebound
            if not is_static and "camera_track" in timeline:
                cam_track = timeline["camera_track"]
                filtered_track = [k for k in cam_track if k.get("t", 0.0) < t_goal - 1e-3]
                filtered_track.append({
                    "t": round(t_goal, 3),
                    "x": impact_cam_x,
                    "y": impact_cam_y,
                    "zoom": impact_zoom,
                    "ease": "linear"
                })
                filtered_track.append({
                    "t": round(t_act_start, 3),
                    "x": reb_x,
                    "y": reb_y - 25.0,
                    "zoom": zoom_strength + 0.15,
                    "ease": "ease_in_out"
                })
                if followup_action in ("volley", "header"):
                    t_f_goal = round(t_rebound_contact + 0.50, 3)
                    filtered_track.append({
                        "t": t_f_goal,
                        "x": round((f_ball_tx + reb_x) / 2.0, 2),
                        "y": round((f_ball_ty + reb_y) / 2.0 - 20.0, 2),
                        "zoom": zoom_strength,
                        "ease": "ease_in_out"
                    })
                    filtered_track.append({
                        "t": round(total_duration, 3),
                        "x": f_ball_tx,
                        "y": round(f_ball_ty - 10.0, 2),
                        "zoom": zoom_strength + 0.1,
                        "ease": "linear"
                    })
                else:
                    filtered_track.append({
                        "t": round(total_duration, 3),
                        "x": reb_x,
                        "y": reb_y - 25.0,
                        "zoom": zoom_strength + 0.15,
                        "ease": "linear"
                    })
                timeline["camera_track"] = filtered_track
        else:
            t_rebound_contact = round(t_goal + 0.75, 3)

    from pipeline.physics.player_physics import get_player_scale
    shooter_scale = get_player_scale(start_screen_y, bg_ctx)
    _is_side_pen_z = "side" in str(bg_ctx.get("view_id", "")).lower()

    timeline["entities"].append({
        "entity_id": "player_shooter",
        "entity_type": "player",
        "player_id": playbook.cast.shooter,
        "club_id": getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", ""),
        "kit_id": kit_id,
        "view": shooter_view,
        "spawn_offset": {"x": start_screen_x, "y": start_screen_y},
        "scale_mul": shooter_scale,
        "z_index": (round((1500.0 if float(start_screen_y) < min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0]) else 3200.0) + float(start_screen_y) * 0.1, 2) if _is_side_pen_z else Z_SHOOTER),
        "use_projection_scale": True,
        "actions": shooter_actions
    })

    # ── Trajectory: strong_foot für curve_dir ─────────────────────────────────
    strong_foot = "right"
    players_dir = Path(paths_cfg.get("players_dir", base_dir / "config" / "players"))
    shooter_cfg_file = players_dir / f"{playbook.cast.shooter}.json"
    if shooter_cfg_file.exists():
        try:
            with open(shooter_cfg_file, "r", encoding="utf-8-sig") as f:
                p_data = json.load(f)
                strong_foot = p_data.get("strong_foot", "right").lower()
        except Exception:
            pass

    # ── Shot Context (SSOT via resolve_ball_target) ───────────────────────────
    shot_context = {
        "t_kick": t_kick,
        "flight_duration": flight_dur,
        "target_side": target_side,
        "is_high": is_high,
        "is_corner": is_corner,
        "total_duration": total_duration,
        "is_front": is_front,
        "is_away": is_away_goal,
        "gk_view": gk_view,
        "gk_base_x": (float(pitch.goal_targets.get("left_post_goalline", {}).get("x", 0)) + float(pitch.goal_targets.get("right_post_goalline", {}).get("x", 0))) / 2.0 if hasattr(pitch, "goal_targets") else float(pitch.logical_to_screen(goal_x, 0.0)[0]),
        "gk_base_y": (float(pitch.goal_targets.get("left_post_goalline", {}).get("y", 0)) + float(pitch.goal_targets.get("right_post_goalline", {}).get("y", 0))) / 2.0 if hasattr(pitch, "goal_targets") else float(pitch.logical_to_screen(goal_x, 0.0)[1]),
        "ball_tx": ball_tx,
        "ball_ty": ball_ty,
        "ball_tx_low": bt.get("ball_tx_low", ball_tx),
        "ball_ty_low": bt.get("ball_ty_low", ball_ty),
        "is_foreground_shot": bt.get("is_foreground_shot", False),
        "ball_sx": ball_screen_x,
        "ball_sy": ball_screen_y,
        "zenith_meters": zenith_meters,
        "lateral_offset_logical": lat_offset,
        "apex_p": apex_p,
        "spin_degrees": spin,
        "shooter_view": shooter_view,
        "shooter_action_id": shooter_action_id,
        "curve_multiplier": 0.55,
        "curve_dir": (-1.0 if shooter_foot in ["right", "r"] else 1.0) if getattr(playbook, "ball_trajectory", "power") == "curveshoot" else 0.0,
        "is_penalty": True,
        "gk_fake_side_step": getattr(playbook, "gk_fake_side_step", True),
        "gk_speculate_side": getattr(playbook, "gk_speculate_side", "auto"),
        "playbook_type": "penalty",
        "ball_trajectory": traj_key,
        "shot_style": getattr(playbook, "shot_style", "power"),
        "is_panenka": (traj_key == "panenka" or getattr(playbook, "shot_style", "") == "panenka"),
        "block_direction": getattr(playbook, "block_direction", "ins_feld"),
        "has_followup": getattr(playbook, "has_followup", False),
        "followup_actor": getattr(playbook, "followup_actor", "shooter"),
        "followup_action": getattr(playbook, "followup_action", "volley"),
        "followup_target": followup_target_str if (block_dir == "ins_feld" and has_followup) else "",
        "f_ball_tx": f_ball_tx if (block_dir == "ins_feld" and has_followup) else ball_tx,
        "f_ball_ty": f_ball_ty if (block_dir == "ins_feld" and has_followup) else ball_ty,
        "f_ball_ty_low": f_ball_ty_low if (block_dir == "ins_feld" and has_followup) else bt.get("ball_ty_low", ball_ty),
        "followup_flight_duration": followup_flight_dur,
        "rebound_anchor": getattr(playbook, "rebound_anchor", None),
        "rebound_target_height_z": rebound_target_height_z if (block_dir == "ins_feld" and has_followup) else None,
        "rebound_cfg": _pen_cfg.get("rebound", {}),
        "t_rebound_contact": t_rebound_contact if not playbook.is_goal else (t_goal + 0.75),
    }

    gk_entity, ball_impact = resolve_goalkeeper(playbook, shot_context, pitch, bg_ctx)
    if not playbook.is_goal and block_dir == "ins_feld" and has_followup:
        from pipeline.resolvers.gk_resolver import sanitize_gk_entity_timeline
        gk_entity = sanitize_gk_entity_timeline(gk_entity, total_duration)
    timeline["entities"].append(gk_entity)

    if "props" not in timeline:
        timeline["props"] = []
    ball_props = resolve_shot_physics(playbook, shot_context, ball_impact, bg_ctx, pitch=pitch, fps=fps)
    timeline["props"].extend(ball_props)

    t_goal = round(ball_impact.get("t_goal", t_goal), 3)
    timeline["t_goal"] = t_goal

    if getattr(playbook, "tts_enabled", False):
        try:
            from pipeline.audio_helpers import resolve_player_display_name, generate_tts
            _players_dir = base_dir / "config" / "players"
            _voice_id = getattr(playbook, "tts_voice_id", "h3nWLtnyp5JkWNEyr02G")
            _audio_dir = base_dir / "output" / "audio"
            _shooter_name = getattr(playbook, "shooter_name", "").strip() or resolve_player_display_name(playbook.cast.shooter, _players_dir)
            _gk_name = getattr(playbook, "gk_name", "").strip() or resolve_player_display_name(playbook.cast.gk, _players_dir)
            
            _audio_entries = []
            _intro_text = getattr(playbook, "tts_intro_text", "").strip() or f"{_shooter_name} läuft an... Elfmeter!"
            _intro_path = _audio_dir / f"tts_intro_{playbook.out_name}.mp3"
            _intro_mp3 = generate_tts(_intro_text, _intro_path, voice_id=_voice_id)
            if _intro_mp3:
                _audio_entries.append({"src": _intro_mp3.replace("\\", "/"), "t_start": 0.0})
                
            _outcome_text = getattr(playbook, "tts_outcome_text", "").strip() or ("Elfmeter verwandelt! Das Tor zählt!" if playbook.is_goal else f"Elfmeter gehalten! {_gk_name} ist der Held!")
            _outcome_path = _audio_dir / f"tts_outcome_{playbook.out_name}.mp3"
            _outcome_mp3 = generate_tts(_outcome_text, _outcome_path, voice_id=_voice_id)
            if _outcome_mp3:
                _audio_entries.append({"src": _outcome_mp3.replace("\\", "/"), "t_start": t_goal})
                
            if _audio_entries:
                timeline["audio"] = _audio_entries
        except Exception as e:
            pass

    is_followup_goal = bool(
        (not playbook.is_goal)
        and gk_behavior == "block"
        and block_dir == "ins_feld"
        and has_followup
        and followup_actor in ("shooter", "attacker")
    )
    if playbook.is_goal or is_followup_goal:
        scoring_team = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "")
        if not scoring_team:
            scoring_team = "home" if not is_away_goal else "away"
        if is_followup_goal and followup_actor == "attacker" and followup_player.strip():
            scorer_pid = followup_player.strip()
            scorer_ent = f"player_{followup_actor}"
        else:
            scorer_pid = getattr(playbook.cast, "shooter", "") or "player_shooter"
            scorer_ent = "player_shooter"
        eff_t_goal = round(t_rebound_contact + 0.45, 3) if is_followup_goal else round(t_goal, 3)
        eff_target = (
            (getattr(playbook, "followup_target", None) or getattr(playbook, "target", "goal_left_corner"))
            if is_followup_goal
            else getattr(playbook, "target", "goal_left_corner")
        )
        timeline["goal_event"] = {
            "is_goal": True,
            "is_rebound": is_followup_goal,
            "t_goal": eff_t_goal,
            "target": eff_target,
            "scoring_team": scoring_team,
            "scorer_id": scorer_ent,
            "scoring_player": scorer_pid,
            "distance_m": 6.5 if is_followup_goal else 11.0,
            "finish_label": "NACHSCHUSS" if is_followup_goal else "ELFMETER",
        }
        if "render" in timeline:
            timeline["render"]["goal_event"] = timeline["goal_event"]

    if getattr(playbook, "ambient_crowd", "off") != "off":
        from pipeline.resolvers.ambient_actors import inject_ambient_actors
        inject_ambient_actors(timeline, playbook, pitch, bg_ctx)
        from pipeline.core.action_hubs import insert_hub_bridges_into_timeline
        return insert_hub_bridges_into_timeline(timeline)

    return timeline
