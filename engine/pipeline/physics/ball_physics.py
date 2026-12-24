import math
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union


def load_action_ball_foil(action_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Lädt ball_foil-Konfig aus einer Action-JSON-Datei.
    Gibt {'contact_frames': [...], 'cycle_frames': int, 'fps': float, 'contacts_data': [...]} zurück.
    """
    defaults = {
        "contact_frames": [],
        "cycle_frames": 17,
        "fps": 30.0,
        "contacts_data": []
    }
    try:
        path = Path(action_path)
        if not path.exists():
            return defaults
        with open(path, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
        foil = cfg.get("ball_foil", {})
        raw_contacts = foil.get("contacts", [])
        contacts = [int(c["frame"]) for c in raw_contacts if "frame" in c]
        cycle   = int(cfg.get("timing", {}).get("frame_end", defaults["cycle_frames"]))
        fps     = float(cfg.get("timing", {}).get("fps", defaults["fps"]))
        if contacts:
            defaults["contact_frames"] = contacts
        if raw_contacts:
            defaults["contacts_data"] = raw_contacts
        defaults["cycle_frames"] = cycle
        defaults["fps"] = fps
        defaults["bounce_map"] = foil.get("bounce_map", {})
        defaults["visibility_sequence"] = cfg.get("dribble", {}).get("ball_visibility_sequence", [])
        defaults["anchors_by_view"] = cfg.get("anchors_by_view", {})
    except Exception:
        pass
    return defaults


def get_contact_anchor(
    contact: Dict[str, Any],
    view_name: str,
    anchors_by_view: Optional[Dict[str, Any]] = None
) -> Optional[Tuple[float, float]]:
    """
    Extrahiert den unskalierten (dx, dy) Offset für eine Kamerasicht.
    Unterstützt:
    1. Absolute PNG-Canvas-Koordinaten (z.B. x=525.2, y=929.4 auf 1024x1080)
       relativ zum SSOT Player-Pivot (512.0, 900.0 aus player_defaults.json).
    2. Relative Offsets (z.B. x=14.0, y=-16.0).
    """
    foot = str(contact.get("foot", "")).lower() if isinstance(contact, dict) else ""
    
    # 1. Prüfe top-level anchors_by_view (z.B. CAM_back -> anchors -> right)
    view_cfg = None
    if anchors_by_view and isinstance(anchors_by_view, dict):
        if view_name in anchors_by_view:
            view_cfg = anchors_by_view[view_name]
        else:
            v_clean = view_name.lower().replace("-", "_")
            for k, val in anchors_by_view.items():
                k_clean = k.lower().replace("-", "_")
                if k_clean == v_clean:
                    view_cfg = val
                    break
                if "front" in v_clean and "front" in k_clean:
                    view_cfg = val
                    break
                if "back" in v_clean and "back" in k_clean:
                    view_cfg = val
                    break
                if "side" in v_clean and "side" in k_clean:
                    if ("right" in v_clean and "right" in k_clean) or ("left" in v_clean and "left" in k_clean):
                        view_cfg = val
                        break
                    if "right" not in k_clean and "left" not in k_clean:
                        view_cfg = val
                        break

    anchor_dict = None
    cw = 1024.0
    ch = 1080.0

    if view_cfg and isinstance(view_cfg, dict):
        canvas_cfg = view_cfg.get("canvas", {})
        if isinstance(canvas_cfg, dict):
            cw = float(canvas_cfg.get("w", 1024.0))
            ch = float(canvas_cfg.get("h", 1080.0))

        anchors_map = view_cfg.get("anchors", {})
        if isinstance(anchors_map, dict) and foot and foot in anchors_map:
            anchor_dict = anchors_map[foot]
        elif "contact_anchors" in view_cfg and foot and foot in view_cfg["contact_anchors"]:
            anchor_dict = view_cfg["contact_anchors"][foot]
        elif "contact_anchor" in view_cfg:
            anchor_dict = view_cfg["contact_anchor"]
        elif "contact_offset" in view_cfg:
            anchor_dict = view_cfg["contact_offset"]

    # 2. Falls nicht in anchors_by_view, prüfe contact.get("anchors_by_view")
    if not anchor_dict and isinstance(contact, dict):
        c_anchors = contact.get("anchors_by_view") or contact.get("contact_offset") or {}
        if isinstance(c_anchors, dict):
            if view_name in c_anchors:
                anchor_dict = c_anchors[view_name]
            else:
                v_clean = view_name.lower().replace("-", "_")
                for k, val in c_anchors.items():
                    k_clean = k.lower().replace("-", "_")
                    if k_clean == v_clean:
                        anchor_dict = val
                        break
                    if "front" in v_clean and "front" in k_clean:
                        anchor_dict = val
                        break
                    if "back" in v_clean and "back" in k_clean:
                        anchor_dict = val
                        break
                    if "side" in v_clean and "side" in k_clean:
                        if ("right" in v_clean and "right" in k_clean) or ("left" in v_clean and "left" in k_clean):
                            anchor_dict = val
                            break
                        if "right" not in k_clean and "left" not in k_clean:
                            anchor_dict = val
                            break

    if not anchor_dict or not isinstance(anchor_dict, dict):
        return None

    x_raw = float(anchor_dict.get("x", 0.0))
    y_raw = float(anchor_dict.get("y", 0.0))

    # Prüfe, ob es sich um eine absolute Canvas-Koordinate aus dem Blender-PNG handelt
    if abs(x_raw) > 150.0 or abs(y_raw) > 150.0:
        cw = float(anchor_dict.get("canvas_w", cw))
        ch = float(anchor_dict.get("canvas_h", ch))
        if x_raw > 700.0 or cw > 1024.0:
            ax = 960.0
            norm_x = (1920.0 / cw) if cw > 0 else 1.0
        else:
            ax = 512.0
            norm_x = (1024.0 / cw) if cw > 0 else 1.0
        ay = 900.0
        norm_y = (1080.0 / ch) if ch > 0 else 1.0

        dx = (x_raw * norm_x) - ax
        dy = (y_raw * norm_y) - ay
        return dx, dy
    else:
        return x_raw, y_raw


def get_action_view_offset(
    action_cfg_or_path: Union[str, Path, Dict[str, Any]],
    view_name: str,
    fallback_offsets: Optional[Dict[str, Any]] = None,
    action_id: str = ""
) -> Tuple[float, float]:
    """
    Ermittelt den unskalierten (dx, dy) Ball-Offset für eine Kamerasicht SSOT-konform
    direkt aus der Action-Config (anchors_by_view).
    Priorität:
    1. anchors_by_view[view].contact_offset
    2. anchors_by_view[view].contact_anchor
    3. anchors_by_view[view].anchors (z.B. right / left Fuß)
    4. fallback_offsets (falls übergeben)
    5. Standard-Fallback basierend auf Kamerasicht.
    """
    cfg: Dict[str, Any] = {}
    if isinstance(action_cfg_or_path, dict):
        cfg = action_cfg_or_path
    elif action_cfg_or_path:
        p = Path(action_cfg_or_path)
        if p.exists():
            try:
                cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            except Exception:
                cfg = {}

    anchors_by_view = cfg.get("anchors_by_view", {})
    view_cfg = None
    if isinstance(anchors_by_view, dict):
        if view_name in anchors_by_view:
            view_cfg = anchors_by_view[view_name]
        else:
            v_clean = view_name.lower().replace("-", "_")
            for k, val in anchors_by_view.items():
                k_clean = k.lower().replace("-", "_")
                if k_clean == v_clean:
                    view_cfg = val
                    break
                if "front" in v_clean and "front" in k_clean:
                    view_cfg = val
                    break
                if "back" in v_clean and "back" in k_clean:
                    view_cfg = val
                    break
                if "side" in v_clean and "side" in k_clean:
                    if ("right" in v_clean and "right" in k_clean) or ("left" in v_clean and "left" in k_clean):
                        view_cfg = val
                        break
                    if "right" not in k_clean and "left" not in k_clean:
                        view_cfg = val
                        break

    if isinstance(view_cfg, dict):
        # 1. contact_offset
        if "contact_offset" in view_cfg and isinstance(view_cfg["contact_offset"], dict):
            c_off = view_cfg["contact_offset"]
            return float(c_off.get("x", 0.0)), float(c_off.get("y", 0.0))

        # 2. contact_anchor
        if "contact_anchor" in view_cfg and isinstance(view_cfg["contact_anchor"], dict):
            c_anc = view_cfg["contact_anchor"]
            x_raw = float(c_anc.get("x", 0.0))
            y_raw = float(c_anc.get("y", 0.0))
            if abs(x_raw) <= 150.0 and abs(y_raw) <= 150.0:
                return x_raw, y_raw
            cw = float(c_anc.get("canvas_w", 1024.0))
            ch = float(c_anc.get("canvas_h", 1080.0))
            if x_raw > 700.0 or cw > 1024.0:
                dx = (x_raw * (1920.0 / cw if cw > 0 else 1.0)) - 960.0
            else:
                dx = (x_raw * (1024.0 / cw if cw > 0 else 1.0)) - 512.0
            dy = (y_raw * (1080.0 / ch if ch > 0 else 1.0)) - 900.0
            return round(dx, 2), round(dy, 2)

        # 3. anchors (right/left)
        if "anchors" in view_cfg and isinstance(view_cfg["anchors"], dict):
            anc_map = view_cfg["anchors"]
            anc = anc_map.get("right") or anc_map.get("left") or (next(iter(anc_map.values())) if anc_map else None)
            if isinstance(anc, dict):
                x_raw = float(anc.get("x", 0.0))
                y_raw = float(anc.get("y", 0.0))
                if abs(x_raw) <= 150.0 and abs(y_raw) <= 150.0:
                    return x_raw, y_raw
                cw = float(anc.get("canvas_w", 1024.0))
                ch = float(anc.get("canvas_h", 1080.0))
                if x_raw > 700.0 or cw > 1024.0:
                    dx = (x_raw * (1920.0 / cw if cw > 0 else 1.0)) - 960.0
                else:
                    dx = (x_raw * (1024.0 / cw if cw > 0 else 1.0)) - 512.0
                dy = (y_raw * (1080.0 / ch if ch > 0 else 1.0)) - 900.0
                return round(dx, 2), round(dy, 2)

    # 4. Fallback über optionale fallback_offsets
    if fallback_offsets and isinstance(fallback_offsets, dict):
        fb_view = fallback_offsets.get(view_name, {})
        if not fb_view:
            v_clean = view_name.lower().replace("-", "_")
            for k, val in fallback_offsets.items():
                if k.lower().replace("-", "_") == v_clean:
                    fb_view = val
                    break
        if isinstance(fb_view, dict):
            act_key = action_id or cfg.get("action_id", "") or (Path(action_cfg_or_path).stem if isinstance(action_cfg_or_path, (str, Path)) else "")
            if act_key in fb_view and isinstance(fb_view[act_key], dict):
                return float(fb_view[act_key].get("x", 0.0)), float(fb_view[act_key].get("y", 0.0))
            if "idle" in fb_view and isinstance(fb_view["idle"], dict):
                return float(fb_view["idle"].get("x", 0.0)), float(fb_view["idle"].get("y", 0.0))

    # 5. Standard-Fallback
    is_side = "side" in view_name.lower()
    if is_side:
        return (35.0 if "right" in view_name.lower() else -35.0), -15.0
    return 0.0, -20.0


def get_dribble_step_state(
    f_cycle: float,
    contacts_list: List[Dict[str, Any]],
    cycle_frames: int
) -> Tuple[float, Dict[str, Any], Dict[str, Any], float]:
    """
    Ermittelt für einen aktuellen Zyklus-Frame f_cycle:
    - tau: 0.0 (beim Startkontakt) bis 1.0 (beim nächsten Kontakt)
    - c_curr: der Startkontakt
    - c_next: der Zielkontakt
    - step_dur_frames: Dauer des Schritts in Frames
    """
    n = len(contacts_list)
    if n == 0:
        dummy = {"frame": 0, "anchor": None}
        return 0.0, dummy, dummy, float(cycle_frames)
    if n == 1:
        return 0.0, contacts_list[0], contacts_list[0], float(cycle_frames)
    
    for i in range(n):
        c_a = contacts_list[i]
        c_b = contacts_list[(i + 1) % n]
        f_a = float(c_a["frame"])
        f_b = float(c_b["frame"])
        if f_b <= f_a:
            f_b += cycle_frames
        
        f_test = f_cycle
        if f_test < f_a:
            f_test += cycle_frames
        
        if f_a <= f_test <= f_b:
            span = max(1.0, f_b - f_a)
            tau = (f_test - f_a) / span
            return tau, c_a, c_b, span
            
    return 0.0, contacts_list[0], contacts_list[1 % n], float(cycle_frames)



BALL_SPRITE_VISIBLE_PX = 932.0  # Visible round ball diameter inside 1024x1024 sprite (assets/props/ball/)


def get_visible_ball_diameter_px(y_ground: float, bg_ctx: Dict[str, Any]) -> float:
    """Returns the exact rendered visible ball diameter (px) matching worker_composite_layers.py."""
    if not bg_ctx or y_ground is None:
        return 0.0
    view_id = str(bg_ctx.get("view_id", "")).lower()
    is_front = ("front" in view_id or "back" in view_id or "goal" in view_id)
    proj = bg_ctx.get("prop_projection") or {}
    if not proj:
        def_proj = (
            (_load_ball_cfg().get("ball_render_defaults") or {}).get("default_projection") or {}
            if "_load_ball_cfg" in globals()
            else {}
        )
        proj = def_proj.get("front_view" if is_front else "side_view", {})
    scale_near = float(proj.get("scale_near", 0.387 if is_front else 0.266))
    scale_mul = float(bg_ctx.get("scale_mul_front", 0.0798))
    return BALL_SPRITE_VISIBLE_PX * scale_mul * get_ball_scale(y_ground, bg_ctx) * scale_near


def get_ball_scale(y_ground: float, bg_ctx: Dict[str, Any], target_y_far: float = None) -> float:
    """
    Returns the base perspective scale multiplier for the ball based on pitch depth (y_ground).
    Matches the exact depth perspective projection curve of get_player_scale() so the ball-to-player
    visual size ratio remains 100% constant throughout the run.
    """
    if not bg_ctx or y_ground is None:
        return 1.0

    view_id = str(bg_ctx.get("view_id", "")).lower()
    is_front = ("front" in view_id or "back" in view_id or "goal" in view_id)

    proj = bg_ctx.get("prop_projection") or bg_ctx.get("player_projection") or {}

    y_far = float(proj.get("y_far", 707.0 if is_front else 987.3))
    y_near = float(proj.get("y_near", 1296.0 if is_front else 1440.0))

    # Synchron zur Prop-/Ball-Projektion (3D-Kamera fuer front_view / goal_review, unclamped hinter 16m)
    from pipeline.core.common import normalize_view_id
    norm_v = normalize_view_id(view_id)
    if norm_v in ("front_view", "goal_review"):
        try:
            from pipeline.core.pitch import get_camera_px_per_meter_at_screen_y
            ppm = get_camera_px_per_meter_at_screen_y(norm_v, float(y_ground))
            # Always normalize to front_view's y_near ppm so goal_review scales proportionally
            # to its zoomed 3D camera ppm (matching player_physics.py PLAYER_SCALE_PER_PPM).
            ppm_near = get_camera_px_per_meter_at_screen_y("front_view", float(y_near))
            if ppm is not None and ppm_near is not None and ppm_near > 1e-5:
                return round(max(0.20, min(2.50, float(ppm) / float(ppm_near))), 4)
        except Exception:
            pass

    scale_far = float(proj.get("scale_far", 0.2489 if is_front else 0.1778))
    scale_near = float(proj.get("scale_near", 0.4587 if is_front else 0.2844))

    if y_ground <= y_far:
        return round(scale_far / scale_near, 4)
    if y_ground >= y_near and not proj.get("unclamped_near"):
        return 1.0

    p = (y_ground - y_far) / max(1e-5, y_near - y_far)
    base_depth_p = (scale_far + p * (scale_near - scale_far)) / scale_near
    return round(max(0.20, min(2.50, base_depth_p)), 4)


def generate_ball_dribble_keys(
    route: List[Dict[str, float]],
    t_end: float,
    bg_ctx: Dict[str, Any],
    bounce_px: float = 12.0,
    run_cycle_frames: int = 17,
    contact_frames: Optional[List[int]] = None,
    fps: float = 30.0,
    step: float = 0.033,
    action_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Erzeugt anim pos/scale/rot Keyframes für einen gedribbelten Ball entlang einer Route.

    Params
    ------
    route            : Waypoints [{t, x, y}, ...]
    t_end            : Letzter Keyframe-Zeitpunkt.
    bg_ctx           : Render-Kontext (prop_projection für Scale).
    bounce_px        : Maximale Bounce-Höhe in Pixeln.
    run_cycle_frames : Überschrieben durch action_path falls vorhanden.
    contact_frames   : Überschrieben durch action_path falls vorhanden.
    fps              : Überschrieben durch action_path falls vorhanden.
    step             : Zeitschritt zwischen Keyframes (~1/30s).
    action_path      : Optionaler Pfad zur Action-JSON  — liest ball_foil.contacts
                       + timing automatisch (hat Vorrang vor contact_frames).
    """
    # Action-Config hat Vorrang vor manuellen Parametern
    if action_path is not None:
        foil_cfg = load_action_ball_foil(action_path)
        contact_frames   = foil_cfg["contact_frames"]
        run_cycle_frames = foil_cfg["cycle_frames"]
        fps              = foil_cfg["fps"]
    elif contact_frames is None:
        contact_frames = [2, 10]  # fast_run.json defaults

    run_cycle_dur = run_cycle_frames / fps          # z.B. 17/30 = 0.567 s
    n_contacts    = len(contact_frames)
    hop_period    = run_cycle_dur / n_contacts       # 0.283 s pro Hop
    # Phase-Offset so dass erster Kontakt bei t=contact_frames[0]/fps liegt
    contact_phase_offset = contact_frames[0] / fps  # z.B. 2/30 = 0.067 s

    def _lerp_route(t: float) -> Tuple[float, float]:
        """Lineare Interpolation zwischen Waypoints."""
        if not route:
            return 0.0, 0.0
        pts = sorted(route, key=lambda p: float(p["t"]))
        if t <= pts[0]["t"]:
            return float(pts[0]["x"]), float(pts[0]["y"])
        if t >= pts[-1]["t"]:
            return float(pts[-1]["x"]), float(pts[-1]["y"])
        for i in range(len(pts) - 1):
            t0, t1 = float(pts[i]["t"]), float(pts[i + 1]["t"])
            if t0 <= t <= t1:
                p = (t - t0) / max(1e-6, t1 - t0)
                x = pts[i]["x"] + (pts[i + 1]["x"] - pts[i]["x"]) * p
                y = pts[i]["y"] + (pts[i + 1]["y"] - pts[i]["y"]) * p
                return x, y
        return float(pts[-1]["x"]), float(pts[-1]["y"])

    pos_keys:   List[Dict] = []
    scale_keys: List[Dict] = []
    rot_keys:   List[Dict] = []

    t = 0.0
    while t <= t_end + 1e-6:
        t_clamped = min(t, t_end)

        # ── Grundposition aus Route ──────────────────────────────────────────
        xs, ys_base = _lerp_route(t_clamped)

        # ── Projektion-Scale (Y-basiert, wie alle anderen Balls) ─────────────
        s = get_ball_scale(ys_base, bg_ctx)

        # ── Ping-Pong Bounce ─────────────────────────────────────────────────
        # phase=0 → Kontakt (grounded: Unterkante auf ys_base), phase=0.5 → maximaler Lift
        phase = ((t_clamped - contact_phase_offset) % hop_period) / max(1e-6, hop_period)
        y_bounce = -bounce_px * math.sin(phase * math.pi)
        ball_r_px = 0.5 * get_visible_ball_diameter_px(ys_base, bg_ctx)
        ys = ys_base + y_bounce - ball_r_px

        # ── Rollrotation ─────────────────────────────────────────────────────
        # 180° pro Hop (halbe Umdrehung zwischen je zwei Kontakten), gespiegelt bei Bewegung nach -X
        dx_route = pts[-1]["x"] - pts[0]["x"] if len(pts) > 1 else 0.0
        rot_dir = -1.0 if dx_route < -5.0 else 1.0
        rot = rot_dir * (t_clamped / hop_period) * 180.0

        pos_keys.append(  {"t": round(t_clamped, 4), "x": round(xs, 2),  "y": round(ys, 2)})
        scale_keys.append({"t": round(t_clamped, 4), "s": 1.0})  # Scale kommt aus placement.scale_mul, nicht anim
        rot_keys.append(  {"t": round(t_clamped, 4), "r": round(rot, 2)})

        if t >= t_end:
            break
        t = min(t + step, t_end)

    return pos_keys, scale_keys, rot_keys


def generate_ball_approach_keys(
    segments: List[Dict],
    bg_ctx: Dict[str, Any],
    actions_dir: Path,
    dribble_physics: Dict[str, Dict[str, float]] = None,
    approach_offsets: Dict[str, Dict[str, Dict[str, float]]] = None,
    step: float = 1.0 / 30.0,
    approach_scale: float = 1.0,
    use_projection_scale: bool = False,
) -> List[Dict]:
    """
    Erzeugt Ball-Keyframes für die Anlaufphase mit vollständiger Segment-Logik.
    Gibt nun eine Liste von Segmenten zurück (die jeweils eine eigene 'anim' und optional 'z_index' haben),
    damit diese als separate FFmpeg-Layer sortiert werden können.

    Jedes Segment-Dict enthält:
        action      : 'idle' | 'fast_run' | 'spin'
        t_start     : float
        t_end       : float
        x0, y0      : Startposition (Screen-Koordinaten)
        x1, y1      : Endposition   (optional bei idle/spin)
        visible     : bool  — False → Ball wird ausgeblendet (-2000,-2000)
        action_path : str   — Pfad zur Action-JSON (für fast_run, liest ball_foil.contacts)
        z_index     : float — (Optional) Überschreibt den globalen Z-Index für dieses Segment

    Verhalten:
        idle     → Ball steht still an (x0,y0), kein Bounce
        fast_run → Zigzag hin/her (±lateral_px in Screen-X) + Bounce (±bounce_px in Y),
                   beides synchron zu Contact-Frames aus action_path
        spin     → Ball auf (-2000,-2000) ausgeblendet (invisible)
    """
    out_segments: List[Dict] = []
    rot_deg = 0.0  # akkumuliert über Segmente — kein Modulo (FFmpeg interpol. korrekt)
    last_end_ball_pos = None
    last_end_ball_ground_pos = None

    if dribble_physics is None:
        dribble_physics = {}

    if approach_offsets is None:
        approach_offsets = {}

    for seg in segments:
        action  = str(seg.get("action", "idle"))
        view    = str(seg.get("view", "CAM_back"))
        t_start = float(seg["t_start"])
        t_end   = float(seg["t_end"])
        visible = bool(seg.get("visible", True))
        
        pos_keys:   List[Dict] = []
        scale_keys: List[Dict] = []
        rot_keys:   List[Dict] = []
        
        from pipeline.core.common import resolve_action_path
        action_path = resolve_action_path(actions_dir, action)

        bounce_px  = 0.0
        lateral_px = 0.0
        forward_px = 0.0

        profile_name = seg.get("bounce_profile", "idle")

        phys = dribble_physics.get(profile_name, dribble_physics.get("lateral_only", {}))
        bounce_px  = float(phys.get("bounce_px", 10.0))
        lateral_px = float(phys.get("lateral_px", 28.0))
        forward_px = float(phys.get("forward_px", 0.0))

        if t_end <= t_start:
            continue

        # ── SPIN / hidden ────────────────────────────────────────────────────
        if not visible:
            for t_pt in (t_start, t_end):
                rel_t = t_pt - t_start
                # Hide coordinate, but maintain roughly expected scale for consistency
                dyn_s = approach_scale * get_ball_scale(y0, bg_ctx) if not use_projection_scale else 1.0
                pos_keys.append(  {"t": round(rel_t, 4), "x": -2000.0, "y": -2000.0})
                scale_keys.append({"t": round(rel_t, 4), "s": round(dyn_s, 4)})
                rot_keys.append(  {"t": round(rel_t, 4), "r": round(rot_deg, 2)})
        else:
            x0 = float(seg.get("x0", 0.0))
            y0 = float(seg.get("y0", 0.0))
            x1 = float(seg.get("x1", x0))
            y1 = float(seg.get("y1", y0))

            # Action-JSON & Foils laden
            foil = load_action_ball_foil(action_path)
            contacts_data = foil.get("contacts_data", [])
            anchors_by_view = foil.get("anchors_by_view", {})
            parsed_contacts = []
            for c in contacts_data:
                c_f = int(c.get("frame", 0))
                anc = get_contact_anchor(c, view, anchors_by_view)
                parsed_contacts.append({
                    "frame": c_f,
                    "anchor": anc,
                    "foot": c.get("foot", "")
                })
            parsed_contacts.sort(key=lambda c: c["frame"])
            has_anchors = any(c["anchor"] is not None for c in parsed_contacts)

            # SSOT-Offset direkt aus der Action-Config laden (mit Fallback auf approach_offsets)
            raw_x_off, raw_y_off = get_action_view_offset(action_path, view, fallback_offsets=approach_offsets, action_id=action)
            if "x_offset" in seg:
                raw_x_off = float(seg["x_offset"])
            if "y_offset" in seg:
                raw_y_off = float(seg["y_offset"])

            profile_name = seg.get("bounce_profile", "idle")
            is_flank = (profile_name == "flank_arc" or bool(seg.get("zenith_px")))
            is_flat = (
                profile_name in ("flat_dribble", "flat_roll", "ground_roll")
                or bool(seg.get("no_bounce"))
                or (
                    "x_offset" in seg and float(seg["x_offset"]) == 0.0 and
                    "y_offset" in seg and float(seg["y_offset"]) == 0.0 and
                    float(seg.get("zenith_px", 0.0)) == 0.0 and
                    float(seg.get("end_z_px", 0.0)) == 0.0 and
                    profile_name != "flank_arc"
                )
            )
            is_running_cycle = (action == "fast_run" or (has_anchors and len(parsed_contacts) >= 2)) and (x0 != x1 or y0 != y1 or bool(seg.get("force_cycle")))

            # ── FLUG-PARABEL / FLANKE IM BOGEN (Corner, Flanke aus dem Spiel) ────────
            if is_flank:
                pitch = bg_ctx.get("pitch")
                if pitch is None:
                    try:
                        from pipeline.core.pitch import Pitch
                        pitch = Pitch(bg_ctx)
                    except Exception:
                        pitch = None

                has_log = (
                    pitch is not None 
                    and "x0_log" in seg and seg["x0_log"] is not None
                    and "y0_log" in seg and seg["y0_log"] is not None
                    and "x1_log" in seg and seg["x1_log"] is not None
                    and "y1_log" in seg and seg["y1_log"] is not None
                )

                zenith = float(seg.get("zenith_px", 260.0))
                ground_y_start = float(seg.get("ground_y_start", y0))
                ground_y_end = float(seg.get("ground_y_end", seg.get("ground_y", y1)))

                if has_log:
                    x0_log = float(seg["x0_log"])
                    y0_log = float(seg["y0_log"])
                    x1_log = float(seg["x1_log"])
                    y1_log = float(seg["y1_log"])

                    start_proj_x, start_proj_y = pitch.logical_to_screen(x0_log, y0_log)
                    start_proj_x = float(start_proj_x)
                    start_proj_y = float(start_proj_y)

                    target_proj_x, target_proj_y = pitch.logical_to_screen(x1_log, y1_log)
                    target_proj_x = float(target_proj_x)
                    target_proj_y = float(target_proj_y)

                    eff_x0 = last_end_ball_pos[0] if (last_end_ball_pos is not None and abs(x0 - last_end_ball_pos[0]) < 100.0) else x0
                    _prev_gy = last_end_ball_ground_pos[1] if last_end_ball_ground_pos is not None else (last_end_ball_pos[1] if last_end_ball_pos is not None else None)
                    eff_gy0 = _prev_gy if (_prev_gy is not None and abs(ground_y_start - _prev_gy) < 100.0 and "start_z_px" in seg and float(seg["start_z_px"]) == 0.0) else start_proj_y
                    start_offset_x = eff_x0 - start_proj_x
                    start_offset_y = eff_gy0 - start_proj_y
                    end_offset_x = x1 - target_proj_x

                    start_z = float(seg.get("start_z_px", start_proj_y - y0))
                    if start_z == 0.0 and last_end_ball_pos is not None and last_end_ball_ground_pos is not None and abs(x0 - last_end_ball_pos[0]) < 100.0:
                        start_z = max(0.0, float(last_end_ball_ground_pos[1]) - float(last_end_ball_pos[1]))
                    end_z  = float(seg.get("end_z_px", target_proj_y - y1))
                else:
                    start_z = float(seg.get("start_z_px", ground_y_start - y0))
                    if start_z == 0.0 and last_end_ball_pos is not None and last_end_ball_ground_pos is not None and abs(x0 - last_end_ball_pos[0]) < 100.0:
                        start_z = max(0.0, float(last_end_ball_ground_pos[1]) - float(last_end_ball_pos[1]))
                    end_z  = float(seg.get("end_z_px", ground_y_end - y1))

                curve_px = float(seg.get("curve_px", 0.0))
                if curve_px == 0.0 and seg.get("auto_curve", True):
                    # In front_view: Corner von links kurvt leicht Richtung Tor (+X), von rechts (-X)
                    curve_px = 35.0 if (x1 > x0) else -35.0

                dur = max(1e-6, t_end - t_start)
                flight_spin = float(seg.get("spin_deg", 1080.0))
                spin_dir = 1.0 if (x1 >= x0) else -1.0

                t = t_start
                while t <= t_end + 1e-6:
                    tc = min(t, t_end)
                    p = (tc - t_start) / dur
                    rel_t = tc - t_start

                    if has_log:
                        cur_x_log = x0_log + (x1_log - x0_log) * p
                        cur_y_log = y0_log + (y1_log - y0_log) * p
                        proj_x, proj_y_ground = pitch.logical_to_screen(cur_x_log, cur_y_log)

                        contact_offset_x = start_offset_x * (1.0 - p) + end_offset_x * p
                        contact_offset_y = start_offset_y * (1.0 - p)

                        xs_base = proj_x + contact_offset_x
                        ground_y_pt = proj_y_ground + contact_offset_y
                    else:
                        start_flank_x = last_end_ball_pos[0] if (last_end_ball_pos is not None and abs(x0 - last_end_ball_pos[0]) < 100.0) else x0
                        _prev_gy_nl = last_end_ball_ground_pos[1] if last_end_ball_ground_pos is not None else (last_end_ball_pos[1] if last_end_ball_pos is not None else None)
                        start_flank_y = _prev_gy_nl if (_prev_gy_nl is not None and abs(y0 - _prev_gy_nl) < 100.0) else ground_y_start
                        xs_base = start_flank_x + (x1 - start_flank_x) * p
                        ground_y_pt = start_flank_y + (ground_y_end - start_flank_y) * p

                    curve_shape = 4.0 * p * (1.0 - p)
                    height_z = start_z * (1.0 - p) + end_z * p + zenith * curve_shape
                    lat_curve = curve_px * curve_shape

                    xs = xs_base + lat_curve
                    ys = ground_y_pt - height_z

                    dyn_s = approach_scale * get_ball_scale(ground_y_pt, bg_ctx) if not use_projection_scale else 1.0
                    rot_val = rot_deg + p * flight_spin * spin_dir

                    pos_keys.append({"t": round(rel_t, 4), "x": round(xs, 2), "y": round(ys, 2), "ground_y": round(ground_y_pt, 2)})
                    scale_keys.append({"t": round(rel_t, 4), "s": round(dyn_s, 4)})
                    rot_keys.append({"t": round(rel_t, 4), "r": round(rot_val, 2)})

                    t += step

                rot_deg += flight_spin * spin_dir

            # ── STATISCH / KONTROLLIERT (idle, spin, receive, turn etc.) ─────────
            elif not is_running_cycle:
                from pipeline.physics.player_physics import get_player_scale
                # Stationär auf der Stelle
                if abs(x1 - x0) < 1e-4 and abs(y1 - y0) < 1e-4:
                    p_sc = get_player_scale(y0, bg_ctx)
                    
                    is_multi_contact_spin = (
                        ("spin" in action.lower() or profile_name == "spin_chop" or "spin" in profile_name)
                        and has_anchors
                        and len(parsed_contacts) >= 2
                        and parsed_contacts[0]["anchor"] is not None
                        and parsed_contacts[1]["anchor"] is not None
                    )
                    
                    if is_multi_contact_spin:
                        # Dynamische 2-Kontakt Ball-Chop Mechanik ("Ronaldo Chop"):
                        # Kontakt 1 (Frame 8): Führungsfuß nimmt den Ball auf
                        # Kontakt 2 (Frame 16): Die Hacke schlägt hinter dem Standbein hindurch ("Chop")
                        # Phase 3 (Frame 16 bis t_end): Ball wird in Folgerichtung geschossen und rollt vor
                        c1 = parsed_contacts[0]
                        c2 = parsed_contacts[1]
                        f1 = float(c1.get("frame", 8))
                        f2 = float(c2.get("frame", 16))
                        anc1 = c1["anchor"]
                        anc2 = c2["anchor"]
                        
                        fps_spin = float(foil.get("fps", 30.0))
                        dur_spin_seg = max(1e-4, t_end - t_start)
                        t1_rel = f1 / fps_spin
                        t2_rel = f2 / fps_spin
                        
                        # Richtungsvektor für den Ausfallschritt / Folge-Laufrichtung (Leg 2)
                        next_x = seg.get("next_x")
                        next_y = seg.get("next_y")
                        if next_x is not None and next_y is not None:
                            edx = float(next_x) - x0
                            edy = float(next_y) - y0
                            edist = math.hypot(edx, edy)
                            if edist > 1e-3:
                                dir_x = edx / edist
                                dir_y = edy / edist
                            else:
                                dir_x = 1.0 if "r" in action else -1.0
                                dir_y = 0.0
                        else:
                            dir_x = 1.0 if "r" in action else -1.0
                            dir_y = 0.0
                            
                        # Kontaktpunkte in Screen-Koordinaten
                        c1_x = x0 + anc1[0] * p_sc
                        c1_y = y0 + anc1[1] * p_sc
                        c2_x = x0 + anc2[0] * p_sc
                        c2_y = y0 + anc2[1] * p_sc
                        
                        # Startpunkt Frame 0: Nahtlos von vorheriger Ballposition oder sanft einrollend
                        if last_end_ball_pos is not None:
                            start_bx, start_by = last_end_ball_pos
                        else:
                            start_bx = c1_x - dir_x * (25.0 * p_sc)
                            start_by = c1_y - dir_y * (25.0 * p_sc)
                            
                        # Endpunkt Frame 30: Ball wird durch den Chop mit der Hacke vor den Spieler geschossen
                        chop_lead_px = float(seg.get("chop_lead_px", 75.0)) * p_sc
                        c3_x = c2_x + dir_x * chop_lead_px
                        c3_y = c2_y + dir_y * chop_lead_px
                        
                        t_curr = t_start
                        while t_curr <= t_end + 1e-6:
                            tc = min(t_curr, t_end)
                            rel_t = tc - t_start
                            
                            if rel_t <= t1_rel:
                                # Phase 1 (Frame 0 -> 8): Einrollen an den Führungsfuß
                                p = rel_t / max(1e-4, t1_rel)
                                p_s = 0.5 - 0.5 * math.cos(math.pi * p)
                                cur_x = start_bx + (c1_x - start_bx) * p_s
                                cur_y = start_by + (c1_y - start_by) * p_s
                                rot_delta = 60.0 * p
                            elif rel_t <= t2_rel:
                                # Phase 2 (Frame 8 -> 16): Ballführung quer hinter das Standbein zur Hacke
                                p = (rel_t - t1_rel) / max(1e-4, t2_rel - t1_rel)
                                p_s = 0.5 - 0.5 * math.cos(math.pi * p)
                                cur_x = c1_x + (c2_x - c1_x) * p_s
                                cur_y = c1_y + (c2_y - c1_y) * p_s
                                rot_delta = 60.0 + 120.0 * p
                            else:
                                # Phase 3 (Frame 16 -> 30): Hacken-Chop & Ball rollt vorwärts in den Folgelauf
                                p = (rel_t - t2_rel) / max(1e-4, dur_spin_seg - t2_rel)
                                p_ease = 1.0 - (1.0 - p) ** 2
                                cur_x = c2_x + (c3_x - c2_x) * p_ease
                                cur_y = c2_y + (c3_y - c2_y) * p_ease
                                rot_delta = 180.0 + 240.0 * p
                                
                            ground_y_pt = cur_y
                            dyn_s = approach_scale * get_ball_scale(ground_y_pt, bg_ctx) if not use_projection_scale else 1.0
                            pos_keys.append({"t": round(rel_t, 4), "x": round(cur_x, 2), "y": round(cur_y, 2), "ground_y": round(ground_y_pt, 2)})
                            scale_keys.append({"t": round(rel_t, 4), "s": round(dyn_s, 4)})
                            rot_keys.append({"t": round(rel_t, 4), "r": round(rot_deg + rot_delta, 2)})
                            
                            if t_curr >= t_end:
                                break
                            t_curr = min(t_curr + step, t_end)
                            
                        rot_deg += 420.0
                    else:
                        view_clean = view.lower().replace("-", "_")
                        matched_view_cfg = None
                        if anchors_by_view and isinstance(anchors_by_view, dict):
                            if view in anchors_by_view:
                                matched_view_cfg = anchors_by_view[view]
                            else:
                                for vk, vval in anchors_by_view.items():
                                    if vk.lower().replace("-", "_") == view_clean:
                                        matched_view_cfg = vval
                                        break
                        turn_anchors = (matched_view_cfg or {}).get("anchors", {}) if isinstance(matched_view_cfg, dict) else {}
                        has_turn_anchors = ("start" in turn_anchors and "exit" in turn_anchors)

                        is_turn_action = (
                            ("turn" in action.lower() or profile_name == "turn" or "turn" in profile_name)
                            and has_turn_anchors
                        )

                        if is_turn_action:
                            def _to_rel_anchor(pt):
                                px = float(pt.get("x", 512.0))
                                py = float(pt.get("y", 900.0))
                                dx = (px - 960.0 if px > 700.0 else px - 512.0) if abs(px) > 150.0 else px
                                dy = py - 900.0 if abs(py) > 150.0 else py
                                return dx, dy

                            anc_start = _to_rel_anchor(turn_anchors["start"])
                            anc_turn = _to_rel_anchor(turn_anchors.get("turn", turn_anchors["start"]))
                            anc_exit = _to_rel_anchor(turn_anchors["exit"])

                            p_start = (x0 + anc_start[0] * p_sc, y0 + anc_start[1] * p_sc)
                            p_turn  = (x0 + anc_turn[0] * p_sc,  y0 + anc_turn[1] * p_sc)
                            p_exit  = (x0 + anc_exit[0] * p_sc,  y0 + anc_exit[1] * p_sc)

                            # Nahtlos von vorheriger Ball-Bodenposition anbinden (C0-Übergang ohne Double-Lift)
                            _prev_turn_g = last_end_ball_ground_pos if last_end_ball_ground_pos is not None else last_end_ball_pos
                            if _prev_turn_g is not None and math.hypot(_prev_turn_g[0] - p_start[0], _prev_turn_g[1] - p_start[1]) <= 120.0 * max(0.25, p_sc):
                                start_bx, start_by = _prev_turn_g
                            else:
                                start_bx, start_by = p_start

                            # Falls p_turn auf gleicher X-Position wie start_bx liegt, sorge für
                            # eine saubere kontinuierliche Vorwärts-Kurve zur Exit-Position
                            if abs(p_turn[0] - start_bx) < 1.0 or (p_exit[0] > start_bx and p_turn[0] <= start_bx) or (p_exit[0] < start_bx and p_turn[0] >= start_bx):
                                p_turn = (
                                    0.5 * (start_bx + p_exit[0]),
                                    0.5 * (start_by + p_exit[1]) + (anc_turn[1] * p_sc)
                                )

                            dur_turn_seg = max(1e-4, t_end - t_start)
                            turn_dir = -1.0 if ("left" in view_clean or "_l" in action) else 1.0

                            t_curr = t_start
                            while t_curr <= t_end + 1e-6:
                                tc = min(t_curr, t_end)
                                rel_t = tc - t_start
                                frac = rel_t / dur_turn_seg

                                # 2-Phasen-Interpolation (Phase 1: start -> turn, Phase 2: turn -> exit)
                                if frac <= 0.5:
                                    p = frac / 0.5
                                    p_s = 0.5 - 0.5 * math.cos(math.pi * p)
                                    cur_x = start_bx + (p_turn[0] - start_bx) * p_s
                                    cur_y = start_by + (p_turn[1] - start_by) * p_s
                                    z_bounce = 0.0
                                else:
                                    p = (frac - 0.5) / 0.5
                                    p_s = 0.5 - 0.5 * math.cos(math.pi * p)
                                    cur_x = p_turn[0] + (p_exit[0] - p_turn[0]) * p_s
                                    cur_y = p_turn[1] + (p_exit[1] - p_turn[1]) * p_s
                                    z_bounce = 0.0

                                ground_y_pt = cur_y
                                ball_y_screen = cur_y - z_bounce - 0.5 * get_visible_ball_diameter_px(ground_y_pt, bg_ctx)
                                dyn_s = approach_scale * get_ball_scale(ground_y_pt, bg_ctx) if not use_projection_scale else 1.0
                                rot_delta = frac * 180.0 * turn_dir

                                pos_keys.append({"t": round(rel_t, 4), "x": round(cur_x, 2), "y": round(ball_y_screen, 2), "ground_y": round(ground_y_pt, 2)})
                                scale_keys.append({"t": round(rel_t, 4), "s": round(dyn_s, 4)})
                                rot_keys.append({"t": round(rel_t, 4), "r": round(rot_deg + rot_delta, 2)})

                                if t_curr >= t_end:
                                    break
                                t_curr = min(t_curr + step, t_end)

                            last_end_ball_pos = (pos_keys[-1]["x"], pos_keys[-1]["y"])
                            last_end_ball_ground_pos = (pos_keys[-1]["x"], pos_keys[-1]["ground_y"])
                            rot_deg += 180.0 * turn_dir
                        else:
                            is_idle = (action == "idle" or profile_name == "idle" or action in ("chip_r", "chip_l"))
                            _prev_idle_g = last_end_ball_ground_pos if last_end_ball_ground_pos is not None else last_end_ball_pos
                            if is_idle:
                                if _prev_idle_g is not None and "x_offset" in seg and float(seg.get("x_offset", 0.0)) == 0.0 and float(seg.get("y_offset", 0.0)) == 0.0:
                                    bx_pt = _prev_idle_g[0]
                                    ys_pt = _prev_idle_g[1]
                                else:
                                    bx_pt = round(x0 + float(seg.get("x_offset", 0.0)) * p_sc, 2)
                                    ys_pt = round(y0 + float(seg.get("y_offset", 0.0)) * p_sc, 2)
                                cur_rot = 0.0
                            else:
                                bx_pt = round(x0 + raw_x_off * p_sc, 2)
                                ys_pt = round(y0 + raw_y_off * p_sc, 2)
                                cur_rot = rot_deg

                            for t_pt in (t_start, t_end):
                                rel_t = t_pt - t_start
                                ground_y_pt = float(seg.get("ground_y", ys_pt))
                                ys_screen = (
                                    ys_pt - 0.5 * get_visible_ball_diameter_px(ground_y_pt, bg_ctx)
                                    if is_flat
                                    else ys_pt
                                )
                                dyn_s = approach_scale * get_ball_scale(ground_y_pt, bg_ctx) if not use_projection_scale else 1.0
                                pos_keys.append(  {"t": round(rel_t, 4), "x": bx_pt, "y": round(ys_screen, 2), "ground_y": round(ground_y_pt, 2)})
                                scale_keys.append({"t": round(rel_t, 4), "s": round(dyn_s, 4)})
                                rot_keys.append(  {"t": round(rel_t, 4), "r": round(cur_rot, 2)})
                            last_end_ball_pos = (pos_keys[-1]["x"], pos_keys[-1]["y"])
                            last_end_ball_ground_pos = (pos_keys[-1]["x"], pos_keys[-1]["ground_y"])
                else:
                    # Bewegung mit statischem Offset
                    pitch = bg_ctx.get("pitch")
                    if pitch is None:
                        try:
                            from pipeline.core.pitch import Pitch
                            pitch = Pitch(bg_ctx)
                        except Exception:
                            pitch = None

                    has_log = (
                        pitch is not None 
                        and "x0_log" in seg and seg["x0_log"] is not None
                        and "y0_log" in seg and seg["y0_log"] is not None
                        and "x1_log" in seg and seg["x1_log"] is not None
                        and "y1_log" in seg and seg["y1_log"] is not None
                    )
                    pass_dist = math.hypot(x1 - x0, y1 - y0)
                    speed_dir = 1.0 if (x1 >= x0) else -1.0

                    t = t_start
                    while True:
                        tc = min(t, t_end)
                        p = (tc - t_start) / max(1e-6, t_end - t_start)
                        rel_t = tc - t_start
                        if has_log:
                            cur_x_log = float(seg["x0_log"]) + (float(seg["x1_log"]) - float(seg["x0_log"])) * p
                            cur_y_log = float(seg["y0_log"]) + (float(seg["y1_log"]) - float(seg["y0_log"])) * p
                            proj_x, proj_y_ground = pitch.logical_to_screen(cur_x_log, cur_y_log)
                            xs_base = proj_x
                            ys_base = proj_y_ground
                            ground_y_pt = proj_y_ground
                        else:
                            xs_base = x0 + (x1 - x0) * p
                            ys_base = y0 + (y1 - y0) * p
                            ground_y_start = float(seg.get("ground_y_start", y0))
                            ground_y_end = float(seg.get("ground_y_end", seg.get("ground_y", y1)))
                            ground_y_pt = ground_y_start + (ground_y_end - ground_y_start) * p

                        if is_flat:
                            _prev_flat_g = last_end_ball_ground_pos if last_end_ball_ground_pos is not None else last_end_ball_pos
                            if _prev_flat_g is not None and math.hypot(x0 - _prev_flat_g[0], y0 - _prev_flat_g[1]) <= 120.0:
                                xs = _prev_flat_g[0] + (x1 - _prev_flat_g[0]) * p
                                ys_raw = _prev_flat_g[1] + (y1 - _prev_flat_g[1]) * p
                            else:
                                xs = xs_base
                                ys_raw = ys_base
                            ground_y_pt = ys_raw
                            # Lift ball center by +radius (-y) so bottom edge touches ground_y/feet
                            ys = ys_raw - 0.5 * get_visible_ball_diameter_px(ground_y_pt, bg_ctx)
                        else:
                            p_sc = get_player_scale(ground_y_pt, bg_ctx)
                            xs = xs_base + raw_x_off * p_sc
                            ys = ys_base + raw_y_off * p_sc

                        dyn_s = approach_scale * get_ball_scale(ground_y_pt, bg_ctx) if not use_projection_scale else 1.0
                        cur_rot = rot_deg + (p * (pass_dist / 0.7) * speed_dir if is_flat else 0.0)
                        pos_keys.append(  {"t": round(rel_t, 4), "x": round(xs, 2), "y": round(ys, 2), "ground_y": round(ground_y_pt, 2)})
                        scale_keys.append({"t": round(rel_t, 4), "s": round(dyn_s, 4)})
                        rot_keys.append(  {"t": round(rel_t, 4), "r": round(cur_rot, 2)})
                        if t >= t_end:
                            break
                        t = min(t + step, t_end)
                    if is_flat:
                        rot_deg += (pass_dist / 0.7) * speed_dir

            # ── ZYKLISCHER LAUF (fast_run etc.) ──────────────────────────────────
            else:
                contacts     = foil.get("contact_frames", [2, 10])
                if not contacts:
                    contacts = [2, 10]
                cycle_frames = foil.get("cycle_frames", 17)
                fps_a        = foil.get("fps", 30.0)
                cycle_dur    = cycle_frames / fps_a             # 0.567 s
                hop_dur      = cycle_dur / max(1, len(contacts))  # 0.283 s pro Hop
                contact_off  = contacts[0] / fps_a             # Offset erstes Kontakt

                run_dx = x1 - x0
                run_dy = y1 - y0

                # Normierter Lauf-Richtungsvektor und Senkrecht-Vektor (für Zigzag quer zur Route)
                seg_dist = math.hypot(run_dx, run_dy)
                if seg_dist > 1e-6:
                    nx = run_dx / seg_dist   # normierte Laufrichtung
                    ny = run_dy / seg_dist
                else:
                    nx, ny = 1.0, 0.0
                # 90° gegen Uhrzeigersinn = senkrecht links von Laufrichtung
                perp_x = -ny
                perp_y =  nx

                t = t_start
                while t <= t_end + 1e-6:
                    tc = min(t, t_end)
                    p  = (tc - t_start) / max(1e-6, t_end - t_start)

                    # Basisposition: lineare Interpolation entlang Route
                    xs_base = x0 + run_dx * p
                    ys_base = y0 + run_dy * p
                    
                    ground_y_start = float(seg.get("ground_y_start", y0))
                    ground_y_end = float(seg.get("ground_y_end", seg.get("ground_y", y1)))
                    ground_y_pt = ground_y_start + (ground_y_end - ground_y_start) * p

                    profile_name = seg.get("bounce_profile", "idle")
                    is_flank = (profile_name == "flank_arc" or bool(seg.get("zenith_px")))

                    # ── 3D Logical Pitch Homography für Flankenroute (SSOT) ───────────
                    pitch = bg_ctx.get("pitch")
                    if pitch is None:
                        try:
                            from pipeline.core.pitch import get_pitch
                            pitch = get_pitch(bg_ctx.get("view_id", "front_view"), bg_ctx)
                        except Exception:
                            pitch = None

                    has_log = (
                        pitch is not None 
                        and "x0_log" in seg and seg["x0_log"] is not None
                        and "y0_log" in seg and seg["y0_log"] is not None
                        and "x1_log" in seg and seg["x1_log"] is not None
                        and "y1_log" in seg and seg["y1_log"] is not None
                    )

                    if is_flank and has_log:
                        x0_log = float(seg["x0_log"])
                        y0_log = float(seg["y0_log"])
                        x1_log = float(seg["x1_log"])
                        y1_log = float(seg["y1_log"])

                        cur_x_log = x0_log + (x1_log - x0_log) * p
                        cur_y_log = y0_log + (y1_log - y0_log) * p
                        proj_x, proj_y_ground = pitch.logical_to_screen(cur_x_log, cur_y_log)
                        
                        target_proj_x = float(pitch.logical_to_screen(x1_log, y1_log)[0])
                        contact_offset_x = (x1 - target_proj_x) * p

                        xs_base = proj_x + contact_offset_x
                        ys_base = proj_y_ground
                        ground_y_pt = proj_y_ground

                    # Scale dynamisch anhand der reinen Bodenkoordinate (Tiefe auf dem Spielfeld)
                    # Wenn use_projection_scale aktiv ist, skaliert FFmpeg via scale_from_y über ground_y -> s = 1.0!
                    s = 1.0 if use_projection_scale else (approach_scale * get_ball_scale(ground_y_pt, bg_ctx))

                    # Relative Zeit innerhalb Segment
                    t_rel = tc - t_start

                    # Lokalen Frame in der Animation ermitteln
                    f_local = int(round(t_rel * fps_a)) % cycle_frames
                    
                    blender_shows_ball = False
                    for seq_cfg in foil.get("visibility_sequence", []):
                        frames = seq_cfg.get("frames", [])
                        frames_from = seq_cfg.get("frames_from", -1)
                        
                        if (frames_from >= 0 and f_local >= frames_from) or (f_local in frames):
                            obj = str(seq_cfg.get("object", ""))
                            if obj.startswith("ball") or obj == "ALL":
                                blender_shows_ball = bool(seq_cfg.get("visible", False))

                    from pipeline.physics.player_physics import get_player_scale
                    p_scale = get_player_scale(ground_y_pt, bg_ctx)

                    if blender_shows_ball:
                        xs, ys = -2000.0, -2000.0
                    else:
                        if is_flank:
                            zenith = float(seg.get("zenith_px", phys.get("bounce_px", 220.0)))
                            end_z  = float(seg.get("end_z_px", 0.0))
                            # Parabolische Bogenhöhe Z über dem Rasen (in Pixeln)
                            height_z = 4.0 * zenith * p * (1.0 - p) + end_z * p
                            y_bounce = -height_z
                            osc_amp = 0.0
                            fwd_amp = 0.0
                            seg_x_off_s = 0.0
                            seg_y_off_s = 0.0
                        elif is_flat:
                            osc_amp = 0.0
                            fwd_amp = 0.0
                            y_bounce = 0.0
                            if profile_name == "flat_dribble":
                                f_cycle = (t_rel * fps_a) % cycle_frames
                                tau, c_curr, c_next, step_span_f = get_dribble_step_state(f_cycle, parsed_contacts, cycle_frames)
                                if has_anchors and c_curr.get("anchor") is not None and c_next.get("anchor") is not None:
                                    anc0_x, anc0_y = c_curr["anchor"]
                                    anc1_x, anc1_y = c_next["anchor"]
                                    anc_x = (1.0 - tau) * anc0_x + tau * anc1_x
                                    anc_y = (1.0 - tau) * anc0_y + tau * anc1_y
                                    seg_x_off_s = anc_x * p_scale
                                    seg_y_off_s = anc_y * p_scale
                                else:
                                    is_side_cam = "side" in str(bg_ctx.get("view_id", "")).lower() or "side" in str(view).lower()
                                    if is_side_cam and abs(nx) > 0.1:
                                        seg_x_off_s = (abs(raw_x_off) if nx > 0 else -abs(raw_x_off)) * p_scale
                                    else:
                                        seg_x_off_s = raw_x_off * p_scale
                                    seg_y_off_s = raw_y_off * p_scale

                                # Dynamischer Kick-and-Chase-Impuls:
                                # Bei jedem Schrittkontakt stösst der Fuss den Ball nach vorne
                                kick_surge = math.sin(tau * math.pi) ** 1.1
                                fwd_amp = (38.0 * kick_surge) * p_scale
                            else:
                                seg_x_off_s = 0.0
                                seg_y_off_s = 0.0
                        else:
                            is_side_cam = "side" in str(bg_ctx.get("view_id", "")).lower() or "side" in str(view).lower()

                            cfg_bounce_px = float(phys.get("bounce_px", 8.0))
                            cfg_fwd_px = float(phys.get("forward_px", 12.0))

                            f_cycle = (t_rel * fps_a) % cycle_frames
                            tau, c_curr, c_next, step_span_f = get_dribble_step_state(f_cycle, parsed_contacts, cycle_frames)
                            step_hop_dur = step_span_f / fps_a

                            # Smooth ease-in am Anfang des Laufes & ease-out am Ende des Laufes
                            ease_in = min(1.0, t_rel / max(1e-4, step_hop_dur * 0.5))
                            t_remain = max(0.0, t_end - tc)
                            ease_out = min(1.0, t_remain / max(1e-4, step_hop_dur * 0.5))
                            ease_hop = ease_in * ease_out

                            if has_anchors and c_curr.get("anchor") is not None and c_next.get("anchor") is not None:
                                anc0_x, anc0_y = c_curr["anchor"]
                                anc1_x, anc1_y = c_next["anchor"]
                                anc_x = (1.0 - tau) * anc0_x + tau * anc1_x
                                anc_y = (1.0 - tau) * anc0_y + tau * anc1_y
                                seg_x_off_s = anc_x * p_scale
                                seg_y_off_s = anc_y * p_scale
                                osc_amp = 0.0
                                # Vorwaertsschwung (Bounce nach vorne und zurueck zur Fussspitze)
                                fwd_amp = (4.0 * cfg_fwd_px * tau * (1.0 - tau)) * p_scale * ease_hop
                            else:
                                # Fallback auf get_action_view_offset
                                if is_side_cam and abs(nx) > 0.1:
                                    seg_x_off_s = (abs(raw_x_off) if nx > 0 else -abs(raw_x_off)) * p_scale
                                else:
                                    seg_x_off_s = raw_x_off * p_scale
                                seg_y_off_s = raw_y_off * p_scale

                                hop_idx = int((t_rel - contact_off + 1e-4) / max(1e-6, hop_dur))
                                swing = 1.0 if (hop_idx % 2 == 0) else -1.0
                                osc_amp = (swing * 5.0 * math.sin(tau * math.pi)) * p_scale * ease_hop
                                fwd_amp = (4.0 * cfg_fwd_px * tau * (1.0 - tau)) * p_scale * ease_hop

                            # Universeller Boden-Bounce: Exakt an sichtbare Ballgroesse gekoppelt!
                            # Dadurch bleibt die Sprunghoehe relativ zum Ball ueberall auf dem Platz 100% konstant (ca. 8-10% des Balldurchmessers).
                            cur_ball_scale = get_ball_scale(ground_y_pt, bg_ctx)
                            effective_ball_dia = BALL_SPRITE_VISIBLE_PX * float(bg_ctx.get("scale_mul_front", 0.0798)) * cur_ball_scale
                            bounce_ratio = float(phys.get("bounce_ratio", 0.09)) if "bounce_ratio" in phys else min(0.12, cfg_bounce_px / 80.0)
                            effective_bounce = effective_ball_dia * bounce_ratio

                            y_bounce = -(effective_bounce * math.sin(tau * math.pi)) * ease_hop

                        xs = xs_base + perp_x * osc_amp + nx * fwd_amp + seg_x_off_s
                        ys = ys_base + perp_y * osc_amp + ny * fwd_amp + y_bounce + seg_y_off_s

                        if is_flat:
                            _prev_run_g = last_end_ball_ground_pos if last_end_ball_ground_pos is not None else last_end_ball_pos
                            if profile_name == "flat_dribble":
                                ys_raw = ys_base + ny * fwd_amp + seg_y_off_s
                                ground_y_pt = ys_raw
                                if _prev_run_g is not None and t_rel < 0.15 and math.hypot(xs - _prev_run_g[0], ys_raw - _prev_run_g[1]) > 1.0:
                                    blend = min(1.0, t_rel / 0.15)
                                    xs = (1.0 - blend) * _prev_run_g[0] + blend * xs
                                    ys_raw = (1.0 - blend) * _prev_run_g[1] + blend * ys_raw
                                    ground_y_pt = ys_raw
                                ys = ys_raw - 0.5 * get_visible_ball_diameter_px(ground_y_pt, bg_ctx)
                            elif _prev_run_g is not None and t_rel < 0.20 and math.hypot(x0 - _prev_run_g[0], y0 - _prev_run_g[1]) > 1.0:
                                blend = min(1.0, t_rel / 0.20)
                                xs = (1.0 - blend) * _prev_run_g[0] + blend * xs
                                ys_raw = (1.0 - blend) * _prev_run_g[1] + blend * ys
                                ground_y_pt = ys_raw
                                ys = ys_raw - 0.5 * get_visible_ball_diameter_px(ground_y_pt, bg_ctx)
                            else:
                                ys = ground_y_pt - 0.5 * get_visible_ball_diameter_px(ground_y_pt, bg_ctx)
                        elif last_end_ball_pos is not None and t_rel < 0.20:
                            blend = min(1.0, t_rel / 0.20)
                            xs = (1.0 - blend) * last_end_ball_pos[0] + blend * xs
                            ys = (1.0 - blend) * last_end_ball_pos[1] + blend * ys

                    # Stufenlose Kugel-Rotation (rotations-fortschritt getrieben von der echten Spieler-Laufdistanz)
                    speed_dir = nx if abs(nx) > 0.3 else ny
                    rot_deg += (step / hop_dur) * 180.0 * speed_dir

                    rel_t = tc - t_start
                    pos_keys.append(  {"t": round(rel_t, 4), "x": round(xs, 2), "y": round(ys, 2), "ground_y": round(ground_y_pt, 2)})
                    scale_keys.append({"t": round(rel_t, 4), "s": round(s, 4)})
                    rot_keys.append(  {"t": round(rel_t, 4), "r": round(rot_deg, 2)})

                    if t >= t_end:
                        break
                    t = min(t + step, t_end)

        # Segment zusammenbauen
        out_seg = {
            "prop_mode_id": seg.get("prop_mode_id", "ball_still"),
            "t_start": t_start,
            "t_end": t_end,
            "anim": {
                "pos": pos_keys,
                "scale": scale_keys,
                "rot": rot_keys
            }
        }
        if "z_index" in seg:
            out_seg["z_index"] = float(seg["z_index"])
            
        if pos_keys and (pos_keys[-1]["x"] > -1000.0):
            last_end_ball_pos = (pos_keys[-1]["x"], pos_keys[-1]["y"])
            last_end_ball_ground_pos = (pos_keys[-1]["x"], pos_keys[-1].get("ground_y", pos_keys[-1]["y"]))

        out_segments.append(out_seg)

    return out_segments


def generate_ball_windup_transition(
    start_state: Dict[str, Any],
    target_state: Dict[str, Any],
    t_start: float,
    t_end: float,
    bg_ctx: Dict[str, Any],
    fps: float = 30.0,
    use_projection_scale: bool = True,
    z_index: float = 4000.0,
    prop_mode_id: str = "ball_still",
) -> Tuple[Dict[str, Any], float]:
    """
    Generiert einen nahtlosen, physikalisch natürlichen Übergang vom Ende des Dribblings
    (mit eventuellem Bounce/Hop) zum Schuss- bzw. Pass-Kontaktanker (contact_anchor).
    
    Verhindert:
    1. Teleport-Sprung auf den contact_anchor zu Beginn der Ausholphase.
    2. Unnatürliches Einfrieren / Stillstand des Balls während der Spieler ausholt.
    3. Abrupte Rotations-Sprünge (Winkel wird sauber weitergeführt).
    
    Der Ball rollt über den Rasen mit natürlicher Verzögerung (u(p) = 1 - (1-p)^1.5)
    und trifft exakt bei t_end am contact_anchor ein. Eventuelle Sprunghöhe (Hop)
    wird sanft auf dem Rasen abgedämpft.
    
    Returns:
        (mode_segment_dict, final_rot_degrees)
    """
    t_start = round(float(t_start), 3)
    t_end = round(float(t_end), 3)
    dur = round(max(0.0, t_end - t_start), 4)

    x0 = float(start_state.get("x", target_state.get("x", 0.0)))
    y0 = float(start_state.get("y", target_state.get("y", 0.0)))
    gy0 = float(start_state.get("ground_y", y0))
    r0 = float(start_state.get("r", 0.0))

    x1 = float(target_state.get("x", x0))
    y1 = float(target_state.get("y", y0))
    gy1 = float(target_state.get("ground_y", y1))

    # Falls Windup vernachlässigbar kurz (< 0.01s): Sofortige Platzierung
    if dur < 0.01:
        s_val = 1.0 if use_projection_scale else round(get_ball_scale(gy1, bg_ctx), 4)
        seg = {
            "prop_mode_id": prop_mode_id,
            "t_start": t_start,
            "t_end": t_end,
            "z_index": z_index,
            "anim": {
                "pos": [{"t": 0.0, "x": round(x1, 1), "y": round(y1, 1), "ground_y": round(gy1, 1)}],
                "scale": [{"t": 0.0, "s": s_val}],
                "rot": [{"t": 0.0, "r": round(r0, 1)}],
            },
        }
        return seg, r0

    # Distanz & Rollrichtung auf dem Rasen
    dx = x1 - x0
    dy = y1 - y0
    dgy = gy1 - gy0
    dist = math.hypot(dx, dy)

    # Physikalische Kugelrotation berechnen
    speed_dir = 1.0
    if dist > 0.5:
        nx = dx / dist
        ny = dy / dist
        speed_dir = nx if abs(nx) > 0.3 else ny
    scale_mul = float(bg_ctx.get("scale_mul_front", 0.0798))
    mid_gy = 0.5 * (gy0 + gy1)
    bs = get_ball_scale(mid_gy, bg_ctx)
    effective_dia = max(10.0, BALL_SPRITE_VISIBLE_PX * scale_mul * bs)
    circumference = math.pi * effective_dia
    rot_total = (dist / circumference) * 360.0 * speed_dir

    pos_keys: List[Dict[str, Any]] = []
    scale_keys: List[Dict[str, Any]] = []
    rot_keys: List[Dict[str, Any]] = []

    step = 1.0 / max(1.0, fps)
    num_frames = max(1, int(round(dur * fps)))

    for frame_idx in range(num_frames + 1):
        rel_t = round(min(dur, frame_idx * step), 4)
        p = min(1.0, rel_t / dur) if dur > 0 else 1.0
        # Easing: Sanfte Roll-Verzögerung passend zum Tempo des letzten Dribbel-Schritts
        u = 1.0 - math.pow(1.0 - p, 1.4)

        cur_x = round(x0 + dx * u, 2)
        cur_y = round(y0 + dy * u, 2)
        cur_gy = round(gy0 + dgy * u, 2)

        cur_s = 1.0 if use_projection_scale else round(get_ball_scale(cur_gy, bg_ctx), 4)
        cur_r = round(r0 + rot_total * u, 1)

        pos_keys.append({"t": rel_t, "x": cur_x, "y": cur_y, "ground_y": cur_gy})
        scale_keys.append({"t": rel_t, "s": cur_s})
        rot_keys.append({"t": rel_t, "r": cur_r})

    # Letzter Keyframe garantiert exakt auf Zielwerte verankert
    pos_keys[-1]["x"] = round(x1, 2)
    pos_keys[-1]["y"] = round(y1, 2)
    pos_keys[-1]["ground_y"] = round(gy1, 2)
    final_r = rot_keys[-1]["r"]

    seg = {
        "prop_mode_id": prop_mode_id,
        "t_start": t_start,
        "t_end": t_end,
        "z_index": z_index,
        "anim": {
            "pos": pos_keys,
            "scale": scale_keys,
            "rot": rot_keys,
        },
    }
    return seg, final_r


def calculate_roll_rotation(dist: float, radius: float, duration_sec: float, rot_dir: float = 1.0) -> List[Dict[str, float]]:
    """Berechnet die stufenlose Abroll-Rotation einer Kugel auf Basis von Wegstrecke und Radius.
    rot_dir = -1.0 spiegelt die Drehung für Bewegung in -X Richtung.
    """
    circumference = 2.0 * math.pi * max(1.0, radius)
    rot_total = (dist / circumference) * 360.0 * rot_dir
    return [
        {"t": 0.0, "r": 0.0},
        {"t": float(duration_sec), "r": round(float(rot_total), 2)}
    ]

