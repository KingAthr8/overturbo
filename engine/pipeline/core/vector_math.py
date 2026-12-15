"""
vector_math.py - DFL 'Next Level' Vector & Spatial Math Engine for OverTurbo.
Contains:
  1. Universal Azimuth Resolver (resolve_actor_view_from_vectors)
  2. Analytical Lead-Passing Interceptor (compute_lead_pass_target)
  3. 3D-Z Ball-to-Canvas Projector with Ground Shadow Decoupling (project_3d_ball_to_canvas)
  4. Smart Barycenter Bounding-Box Framing for 9:16 and 16:9 (compute_smart_camera_framing)
"""

import math
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional, Union


def _resolve_project_root(project_root: Optional[Path] = None) -> Path:
    if project_root is not None:
        return Path(project_root)
    return Path(__file__).resolve().parent.parent.parent.parent


def load_vector_math_config(project_root: Optional[Path] = None) -> Dict[str, Any]:
    root = _resolve_project_root(project_root)
    cfg_path = root / "config" / "engine" / "event_mapping.json"
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _parse_point(p: Union[Tuple[float, float], List[float], Dict[str, float]]) -> Tuple[float, float]:
    """Extracts (x, y) float tuple from dict, tuple, or list."""
    if isinstance(p, dict):
        return (float(p.get("x", 0.0)), float(p.get("y", 0.0)))
    if isinstance(p, (list, tuple)):
        return (float(p[0]), float(p[1]))
    raise ValueError(f"Unsupported point format: {p}")


# ── 1. UNIVERSAL-AZIMUT-RESOLVER ──────────────────────────────────────────────

def resolve_actor_view_from_vectors(
    pos_start: Union[Tuple[float, float], List[float], Dict[str, float]],
    pos_end: Union[Tuple[float, float], List[float], Dict[str, float]],
    camera_view: str = "side_view",
    look_at_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, float]]] = None,
    fallback_view: str = "CAM_front",
    coord_system: str = "screen",
    tolerance: float = 1e-3,
    config: Optional[Dict[str, Any]] = None,
    use_eight_way: bool = True,
    available_views: Optional[List[str]] = None,
) -> str:
    """
    Universeller Vektor-Azimut-Resolver für OverTurbo (unterstützt 8 Kameras & 4 Kameras).
    Berechnet den relativen Betrachtungswinkel theta_rel zwischen dem
    Bewegungsvektor des Akteurs und der Blickachse der aktiven Szene-Kamera.

    Octant-Mapping (8-Kamera-System, use_eight_way=True):
      [-22.5°, +22.5°]                           -> CAM_back       (von Kamera weg)
      (+22.5°, +67.5°]                           -> CAM_back_right (diagonal weg nach rechts)
      (+67.5°, +112.5°]                          -> CAM_side_right (nach rechts)
      (+112.5°, +157.5°]                         -> CAM_front_right (diagonal zur Kamera nach rechts)
      (+157.5°, +180.0°] / [-180.0°, -157.5°)   -> CAM_front (auf Kamera zu)
      [-157.5°, -112.5°)                         -> CAM_front_left  (diagonal zur Kamera nach links)
      [-112.5°, -67.5°)                          -> CAM_side_left  (nach links)
      [-67.5°, -22.5°)                           -> CAM_back_left  (diagonal weg nach links)

    Quadrant-Mapping (4-Kamera-System Fallback, use_eight_way=False):
      [-45.0°, +45.0°]           -> CAM_back       (von Kamera weg)
      (+45.0°, +135.0°]          -> CAM_side_right (nach rechts)
      [-135.0°, -45.0°)          -> CAM_side_left  (nach links)
      (+135.0°, +180.0°] / [-180.0°, -135.0°) -> CAM_front (auf Kamera zu)

    Wichtige Sicherungen:
      - Stillstands-Guard (||pos_end - pos_start|| < tolerance): Nutzt look_at_pos oder fallback_view.
      - Winkel-Normalisierung: Zwingendes Intervall (-180.0°, +180.0°].
      - Graceful Fallback: Falls 8-Kamera-Asset nicht verfügbar, Fallback auf 4-Kamera-Mapping.
    """
    x1, y1 = _parse_point(pos_start)
    x2, y2 = _parse_point(pos_end)

    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)

    # 1. Stillstands-Guard
    if dist < tolerance:
        if look_at_pos is not None:
            lx, ly = _parse_point(look_at_pos)
            dx = lx - x1
            dy = ly - y1
            dist = math.hypot(dx, dy)
            if dist < tolerance:
                return fallback_view
        else:
            return fallback_view

    # 2. Vektor-Konvertierung je nach Koordinatensystem & Kameraansicht
    # In Screen-Space gilt: +X = rechts, +Y = unten (in den Vordergrund zur Kamera).
    # Die Standard-Kamera schaut in den Bildschirm hinein (von +Y nach -Y), theta_cam = -90.0°.
    cam_str = camera_view.lower()
    is_front = any(k in cam_str for k in ("front", "home_goal_view", "away_goal_view", "goal_view", "goal_review"))

    if coord_system == "logical":
        # Logical pitch meters (SSOT Pitch Homography):
        # - front_view (home & away): Tor bei lx = -52.5 (-Y oben), Mittellinie lx = 0 (+Y unten);
        #   linker Flügel ly = +34 (-X links), rechter Flügel ly = -34 (+X rechts) -> vx = -dy, vy = +dx.
        # - side_view (home & away): +lx nach rechts (+X), Far-Side ly = -34 (-Y oben),
        #   Near-Side ly = +34 (+Y unten) -> vx = +dx, vy = +dy.
        if is_front:
            vx = -dy
            vy = dx
        else:
            vx = dx
            vy = dy
    else:
        # Screen / Canvas Pixel
        # In Front-View ist die Y-Achse (Längsachse zum Tor) durch die Kameraperspektive verkürzt.
        # perspective_y_compensation kompensiert diese Verkürzung SSOT-konform.
        vx = dx
        vy = dy * 1.35 if is_front else dy

    # 3. Absoluter Azimut & relativer Winkel zur Kamera
    theta_abs = math.degrees(math.atan2(vy, vx))
    theta_cam = -90.0  # Blickwinkel der Screen-Kamera (nach oben/in die Szene)
    theta_rel = theta_abs - theta_cam

    # 4. Zwingende Normalisierung auf (-180.0°, +180.0°]
    theta_norm = ((theta_rel + 180.0) % 360.0) - 180.0
    if theta_norm == -180.0:
        theta_norm = 180.0

    # 5. 8-Octanten vs 4-Quadranten Quantisierung
    if use_eight_way:
        if -22.5 <= theta_norm <= 22.5:
            view = "CAM_back"
        elif 22.5 < theta_norm <= 67.5:
            view = "CAM_back_right"
        elif 67.5 < theta_norm <= 112.5:
            view = "CAM_side_right"
        elif 112.5 < theta_norm <= 157.5:
            view = "CAM_front_right"
        elif -67.5 <= theta_norm < -22.5:
            view = "CAM_back_left"
        elif -112.5 <= theta_norm < -67.5:
            view = "CAM_side_left"
        elif -157.5 <= theta_norm < -112.5:
            view = "CAM_front_left"
        else:
            view = "CAM_front"

        # Check availability
        if available_views is None or view in available_views:
            return view

    # 4-Quadranten Fallback
    if -45.0 <= theta_norm <= 45.0:
        return "CAM_back"
    elif 45.0 < theta_norm <= 135.0:
        return "CAM_side_right"
    elif -135.0 <= theta_norm < -45.0:
        return "CAM_side_left"
    else:
        return "CAM_front"


# ── 2. LEAD-PASSING ANALYTISCHER HELPER ───────────────────────────────────────

def compute_lead_pass_target(
    receiver_start: Union[Tuple[float, float], List[float], Dict[str, float]],
    receiver_vel_vec: Union[Tuple[float, float], List[float], Dict[str, float]],
    ball_start: Union[Tuple[float, float], List[float], Dict[str, float]],
    pass_speed_px_s: float,
    min_flight_dur: float = 0.2,
    max_flight_dur: float = 3.0,
) -> Tuple[float, float, float]:
    """
    Analytische Berechnung des Treffpunkts P_target für Schnittstellenpässe und Flanken.
    Löst die quadratische Gleichung:
      ||(P_rec0 - P_ball0) + v_rec * t||^2 = (S_ball * t)^2
    Gibt (target_x, target_y, t_flight) zurück.
    """
    rx0, ry0 = _parse_point(receiver_start)
    vrx, vry = _parse_point(receiver_vel_vec)
    bx0, by0 = _parse_point(ball_start)
    s_ball = float(pass_speed_px_s)

    if s_ball <= 1e-3:
        return (round(rx0, 2), round(ry0, 2), min_flight_dur)

    dx0 = rx0 - bx0
    dy0 = ry0 - by0
    rec_speed_sq = vrx * vrx + vry * vry

    # Stationärer Empfänger
    if rec_speed_sq < 1e-6:
        dist0 = math.hypot(dx0, dy0)
        t = max(min_flight_dur, min(max_flight_dur, dist0 / s_ball))
        return (round(rx0, 2), round(ry0, 2), round(t, 3))

    # Quadratische Koeffizienten: A*t^2 + B*t + C = 0
    a = rec_speed_sq - (s_ball * s_ball)
    b = 2.0 * (dx0 * vrx + dy0 * vry)
    c = dx0 * dx0 + dy0 * dy0

    disc = b * b - 4.0 * a * c
    if disc < 0:
        # Ball kann Empfänger bei gegebener Geschwindigkeit nicht einholen
        dist0 = math.hypot(dx0, dy0)
        t = max(min_flight_dur, min(max_flight_dur, dist0 / s_ball))
    else:
        sqrt_disc = math.sqrt(disc)
        if abs(a) < 1e-6:
            t = -c / b if abs(b) > 1e-6 else min_flight_dur
        else:
            t1 = (-b - sqrt_disc) / (2.0 * a)
            t2 = (-b + sqrt_disc) / (2.0 * a)
            candidates = [ct for ct in (t1, t2) if ct > 1e-3]
            t = min(candidates) if candidates else max(min_flight_dur, math.hypot(dx0, dy0) / s_ball)

    t = max(min_flight_dur, min(max_flight_dur, t))
    tx = rx0 + vrx * t
    ty = ry0 + vry * t

    return (round(tx, 2), round(ty, 2), round(t, 3))


# ── 3. 3D-Z-BALL-TO-CANVAS PROJECTION ─────────────────────────────────────────

def project_3d_ball_to_canvas(
    x_pitch: float,
    y_pitch: float,
    z_height: float,
    scale_z: float = 1.0,
) -> Dict[str, float]:
    """
    Projiziert die 3D-Ballposition (X, Y, Z) auf das 2.5D-Canvas und trennt
    die visuelle Ballhöhe (Y_screen) sauber von der Boden-Schattenkoordinate (Y_shadow).
      Y_screen = Y_pitch - (Z_height * scale_z)
      Y_shadow = Y_pitch
    """
    scale = float(scale_z)
    z = float(z_height)
    y_screen = float(y_pitch) - (z * scale)
    return {
        "x_screen": round(float(x_pitch), 2),
        "y_screen": round(y_screen, 2),
        "x_shadow": round(float(x_pitch), 2),
        "y_shadow": round(float(y_pitch), 2),
        "z_height": round(z, 2),
    }


# ── 4. SMART CAMERA FRAMING (BARYZENTRUM & CLAMPING) ─────────────────────────

def compute_smart_camera_framing(
    ball_pos: Union[Tuple[float, float], List[float], Dict[str, float]],
    shooter_pos: Union[Tuple[float, float], List[float], Dict[str, float]],
    gk_pos: Union[Tuple[float, float], List[float], Dict[str, float]],
    weights: Optional[Dict[str, float]] = None,
    aspect_ratio: Union[str, float] = "9:16",
    canvas_size: Union[Tuple[float, float], List[float], Dict[str, float]] = (1920.0, 1080.0),
    damping_factor: float = 0.35,
    previous_cam_pos: Optional[Tuple[float, float]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Berechnet das dynamische, baryzentrische Kamera-Framing für 9:16 (Shorts/TikTok)
    und 16:9 (Broadcast).

    - Berechnet das gewichtete Baryzentrum C = (w_ball*P_ball + w_shooter*P_shooter + w_gk*P_gk) / W.
    - Ermittelt die Bounding-Box der Akteure mit Sicherheitsabstand (Padding).
    - Clampt das resultierende Kamerafenster strikt innerhalb [0, canvas_width] x [0, canvas_height],
      sodass niemals schwarze Ränder außerhalb des Stadion-Canvas gerendert werden.
    """
    cfg = config or load_vector_math_config()
    framing_cfg = cfg.get("smart_camera_framing", {})

    w_cfg = framing_cfg.get("default_weights", {})
    w_dict = weights or {}
    w_ball = float(w_dict.get("ball", w_cfg.get("ball", 0.50)))
    w_shooter = float(w_dict.get("shooter", w_cfg.get("shooter", 0.35)))
    w_gk = float(w_dict.get("gk", w_cfg.get("gk", 0.15)))
    total_w = max(1e-4, w_ball + w_shooter + w_gk)

    bx, by = _parse_point(ball_pos)
    sx, sy = _parse_point(shooter_pos)
    gx, gy = _parse_point(gk_pos)

    # 1. Rohes Baryzentrum
    raw_cx = (w_ball * bx + w_shooter * sx + w_gk * gx) / total_w
    raw_cy = (w_ball * by + w_shooter * sy + w_gk * gy) / total_w

    # Damping / Trägheit gegenüber vorheriger Position
    if previous_cam_pos is not None:
        px, py = _parse_point(previous_cam_pos)
        d_factor = max(0.01, min(1.0, float(damping_factor)))
        cx = px + d_factor * (raw_cx - px)
        cy = py + d_factor * (raw_cy - py)
    else:
        cx = raw_cx
        cy = raw_cy

    # 2. Bounding-Box & Spannweite
    xs = [bx, sx, gx]
    ys = [by, sy, gy]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)

    # 3. Aspect Ratio Auflösung
    if isinstance(aspect_ratio, str):
        if "9:16" in aspect_ratio:
            ar = 9.0 / 16.0
        elif "16:9" in aspect_ratio:
            ar = 16.0 / 9.0
        elif ":" in aspect_ratio:
            parts = aspect_ratio.split(":")
            ar = float(parts[0]) / float(parts[1])
        else:
            ar = float(aspect_ratio)
    else:
        ar = float(aspect_ratio)

    canvas_w, canvas_h = _parse_point(canvas_size)

    # Padding & Minimal-Dimensionen
    padding_px = float(framing_cfg.get("padding_px", 120.0))
    margin_mult = float(framing_cfg.get("margin_multiplier", 1.15))

    req_w = max(240.0, (span_x + padding_px) * margin_mult)
    req_h = max(240.0, (span_y + padding_px) * margin_mult)

    # Auf Seitenverhältnis anpassen
    if (req_w / req_h) > ar:
        frame_w = req_w
        frame_h = req_w / ar
    else:
        frame_h = req_h
        frame_w = req_h * ar

    # Begrenzung auf maximale Canvas-Größe
    frame_w = min(canvas_w, frame_w)
    frame_h = min(canvas_h, frame_h)

    # 4. Canvas Clamping: Sicherstellen, dass kein Pixel über den Canvas-Rand ragt!
    half_w = frame_w / 2.0
    half_h = frame_h / 2.0

    min_cx = half_w
    max_cx = canvas_w - half_w
    clamped_cx = max(min_cx, min(max_cx, cx)) if max_cx >= min_cx else canvas_w / 2.0

    min_cy = half_h
    max_cy = canvas_h - half_h
    clamped_cy = max(min_cy, min(max_cy, cy)) if max_cy >= min_cy else canvas_h / 2.0

    zoom_factor = canvas_w / frame_w if frame_w > 0 else 1.0

    left = clamped_cx - half_w
    right = clamped_cx + half_w
    top = clamped_cy - half_h
    bottom = clamped_cy + half_h

    is_clamped = (abs(clamped_cx - cx) > 1e-2 or abs(clamped_cy - cy) > 1e-2)

    return {
        "cam_x": round(clamped_cx, 2),
        "cam_y": round(clamped_cy, 2),
        "frame_width": round(frame_w, 2),
        "frame_height": round(frame_h, 2),
        "zoom_factor": round(zoom_factor, 3),
        "barycenter_raw": (round(raw_cx, 2), round(raw_cy, 2)),
        "clamped": is_clamped,
        "window": {
            "left": round(left, 2),
            "right": round(right, 2),
            "top": round(top, 2),
            "bottom": round(bottom, 2),
        },
    }


def smooth_camera_trajectory(
    pos_keyframes: List[Dict[str, Any]],
    sigma: float = 1.0,
    radius: int = 2,
) -> List[Dict[str, Any]]:
    """
    Applies continuous bidirectional Gaussian smoothing over camera position keyframes.
    Filters out sudden velocity jerks and trajectory kinks while preserving start/end anchor locks.
    """
    if len(pos_keyframes) < 3:
        return pos_keyframes

    # Compute Gaussian kernel weights
    weights = [math.exp(-(j ** 2) / (2.0 * sigma * sigma)) for j in range(-radius, radius + 1)]
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    smoothed: List[Dict[str, Any]] = []
    n = len(pos_keyframes)

    for i in range(n):
        kf = dict(pos_keyframes[i])
        # Preserve first and last keyframe exactly
        if i == 0 or i == n - 1:
            smoothed.append(kf)
            continue

        window_weights = []
        x_vals = []
        y_vals = []

        for j_idx, j in enumerate(range(-radius, radius + 1)):
            k_idx = i + j
            if 0 <= k_idx < n:
                window_weights.append(weights[j_idx])
                x_vals.append(float(pos_keyframes[k_idx]["x"]))
                y_vals.append(float(pos_keyframes[k_idx]["y"]))

        sub_w_sum = sum(window_weights)
        if sub_w_sum > 0:
            smoothed_x = sum(w * x for w, x in zip(window_weights, x_vals)) / sub_w_sum
            smoothed_y = sum(w * y for w, y in zip(window_weights, y_vals)) / sub_w_sum
            kf["x"] = round(smoothed_x, 2)
            kf["y"] = round(smoothed_y, 2)
        smoothed.append(kf)

    return smoothed

