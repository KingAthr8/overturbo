import json
import cv2
import numpy as np
from pathlib import Path

from .common import require, normalize_view_id

_CAMERAS_CFG_CACHE: dict | None = None
_PPM_CACHE: dict[str, tuple] = {}
PLAYER_SCALE_PER_PPM = 0.004805
PROP_SCALE_PER_PPM = PLAYER_SCALE_PER_PPM * (0.210 / 0.284)


def _load_cameras_config() -> dict:
    """Cached loader for config/cameras.json (Blender 3D camera SSOT)."""
    global _CAMERAS_CFG_CACHE
    if _CAMERAS_CFG_CACHE is not None:
        return _CAMERAS_CFG_CACHE
    cfg_path = Path(__file__).resolve().parents[3] / "config" / "cameras.json"
    if cfg_path.is_file():
        try:
            _CAMERAS_CFG_CACHE = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            return _CAMERAS_CFG_CACHE
        except Exception:
            pass
    _CAMERAS_CFG_CACHE = {}
    return _CAMERAS_CFG_CACHE


def get_camera_px_per_meter_at_screen_y(view_id: str, y_ground: float) -> float | None:
    """
    Returns exact perspective px/m at screen ground depth `y_ground` for 3D camera views
    (`front_view`, `goal_review`), unclamped behind the 16m line.
    """
    norm_v = normalize_view_id(view_id)
    if norm_v not in ("front_view", "goal_review"):
        return None
    if norm_v not in _PPM_CACHE:
        cams = _load_cameras_config()
        cam_cfg = (cams.get("cameras") or {}).get(norm_v)
        if not cam_cfg or "mvp_world_to_clip" not in cam_cfg:
            _PPM_CACHE[norm_v] = None
        else:
            mvp = np.asarray(cam_cfg["mvp_world_to_clip"], dtype=np.float64)
            mvp_inv = np.linalg.inv(mvp)
            res = cam_cfg.get("resolution") or [2560, 1440]
            _PPM_CACHE[norm_v] = (mvp, mvp_inv, float(res[0]), float(res[1]))
    entry = _PPM_CACHE[norm_v]
    if entry is None:
        return None
    mvp, mvp_inv, W, H = entry
    # Sample center column (sx = W * 0.5, sy = y_ground) on ground plane z = 0.0
    x_ndc = 0.0
    y_ndc = 1.0 - (float(y_ground) / max(1.0, H)) * 2.0
    p0_h = mvp_inv @ np.array([x_ndc, y_ndc, -1.0, 1.0], dtype=np.float64)
    p1_h = mvp_inv @ np.array([x_ndc, y_ndc, 1.0, 1.0], dtype=np.float64)
    if abs(p0_h[3]) < 1e-9 or abs(p1_h[3]) < 1e-9:
        return None
    p0 = p0_h[:3] / p0_h[3]
    p1 = p1_h[:3] / p1_h[3]
    dz = p1[2] - p0[2]
    if abs(dz) < 1e-9:
        return None
    t = -p0[2] / dz
    hit = p0 + t * (p1 - p0)
    lx, ly = float(hit[0]), float(hit[1])
    c0 = mvp @ np.array([lx, ly, 0.0, 1.0], dtype=np.float64)
    c1 = mvp @ np.array([lx, ly, 1.0, 1.0], dtype=np.float64)
    if abs(c0[3]) < 1e-9 or abs(c1[3]) < 1e-9:
        return None
    sx0 = (c0[0] / c0[3] + 1.0) * 0.5 * W
    sy0 = (1.0 - c0[1] / c0[3]) * 0.5 * H
    sx1 = (c1[0] / c1[3] + 1.0) * 0.5 * W
    sy1 = (1.0 - c1[1] / c1[3]) * 0.5 * H
    return float(np.hypot(sx1 - sx0, sy1 - sy0))


def get_3d_camera_projection_cfg(view_id: str, is_prop: bool = False) -> dict | None:
    """
    Returns calibrated linear `scale_from_y` configuration spanning goal line -> canvas bottom (1440 px)
    with `unclamped_near=True` so FFmpeg and Python agree 100% beyond the 16m line.
    """
    norm_v = normalize_view_id(view_id)
    if norm_v not in ("front_view", "goal_review"):
        return None
    cams = _load_cameras_config()
    cam_cfg = (cams.get("cameras") or {}).get(norm_v)
    if not cam_cfg or "mvp_world_to_clip" not in cam_cfg:
        return None
    mvp = np.asarray(cam_cfg["mvp_world_to_clip"], dtype=np.float64)
    res = cam_cfg.get("resolution") or [2560, 1440]
    W, H = float(res[0]), float(res[1])
    c_gl = mvp @ np.array([-52.5, 0.0, 0.0, 1.0], dtype=np.float64)
    y_far = float((1.0 - c_gl[1] / c_gl[3]) * 0.5 * H) if abs(c_gl[3]) > 1e-9 else 707.0
    y_near = H
    ppm_far = get_camera_px_per_meter_at_screen_y(norm_v, y_far)
    ppm_near = get_camera_px_per_meter_at_screen_y(norm_v, y_near)
    if not ppm_far or not ppm_near:
        return None
    factor = PROP_SCALE_PER_PPM if is_prop else PLAYER_SCALE_PER_PPM
    return {
        "y_far": round(y_far, 2),
        "y_near": round(y_near, 2),
        "scale_far": round(ppm_far * factor, 4),
        "scale_near": round(ppm_near * factor, 4),
        "unclamped_near": True,
    }


class Pitch:
    """
    Handles the conversion between logical pitch coordinates (in meters) and
    screen pixel coordinates for a specific camera view.

    This class is the single source of truth for perspective transformation,
    as defined in docs/rules_scene_placement.md.
    """

    def __init__(self, bg_ctx: dict):
        """
        Initializes the Pitch transformer for a given view.

        Args:
            bg_ctx (dict): The resolved background context for a specific view.
        """
        self.view_id = normalize_view_id(bg_ctx["view_id"])
        self.original_view_id = bg_ctx.get("original_view_id", self.view_id)
        self.anchors = bg_ctx["anchors"]
        self.canvas = bg_ctx["canvas"]
        self.bg_ctx = bg_ctx

        # SSOT: Pfad relativ zur Skript-Position, kein Hardcoding
        pitch_cfg_path = Path(__file__).resolve().parents[3] / "config" / "engine" / "pitch.json"
        with open(pitch_cfg_path, "r", encoding="utf-8") as f:
            pitch_cfg = json.load(f)
            
        self.pitch_length = float(pitch_cfg.get("length", 105.0))
        self.pitch_width = float(pitch_cfg.get("width", 68.0))
        
        self.min_x = -self.pitch_length / 2.0
        self.max_x = self.pitch_length / 2.0
        self.min_y = -self.pitch_width / 2.0
        self.max_y = self.pitch_width / 2.0
        self.is_away = (
            "away_goal" in str(self.original_view_id).lower()
            or bg_ctx.get("goal_side") == "away"
            or "away" in str(bg_ctx.get("view_id", "")).lower()
        )
        self.goal_side = "away" if self.is_away else "home"
        self.is_front = (
            "goal_front" in self.view_id
            or "front_view" in self.view_id
            or "goal_view" in self.view_id
            or "goal_review" in self.view_id
        )

        if "goal_review" in self.view_id and isinstance(bg_ctx.get("anchors"), dict):
            # SSOT: goal_review nutzt seine eigenen kalibrierten Anker direkt aus assets/backgrounds/goal_review/anchors.json
            self.goal_targets = {}
            for k, v in bg_ctx["anchors"].items():
                if isinstance(v, dict) and "x" in v and "y" in v:
                    self.goal_targets[k] = v
                    self.goal_targets[k.replace(" ", "_")] = v
        elif (Path(__file__).resolve().parents[3] / "config" / "goal_targets.json").exists():
            targets_cfg_path = Path(__file__).resolve().parents[3] / "config" / "goal_targets.json"
            with open(targets_cfg_path, "r", encoding="utf-8") as f:
                raw_gt = json.load(f)
            if self.is_front:
                front_anchors = raw_gt.get("front_view", {}).get("anchors", {})
                self.goal_targets = {}
                for k, v in front_anchors.items():
                    self.goal_targets[k] = v
                    self.goal_targets[k.replace(" ", "_")] = v
            else:
                side_anchors = raw_gt.get("side_view", {}).get("anchors", {})
                prefix = "away_" if self.is_away else "home_"
                prefix_sp = "away " if self.is_away else "home "
                self.goal_targets = {}
                for k, v in side_anchors.items():
                    lk = k.strip().lower()
                    if lk.startswith(prefix):
                        core = lk[len(prefix):].replace(" ", "_")
                        self.goal_targets[core] = v
                    elif lk.startswith(prefix_sp):
                        core = lk[len(prefix_sp):].replace(" ", "_")
                        self.goal_targets[core] = v
                if "left_down" in self.goal_targets and "right_down" in self.goal_targets and "middle" not in self.goal_targets:
                    ld = self.goal_targets["left_down"]
                    rd = self.goal_targets["right_down"]
                    self.goal_targets["middle"] = {
                        "x": round((ld["x"] + rd["x"]) / 2.0, 1),
                        "y": round((ld["y"] + rd["y"]) / 2.0, 1)
                    }
                if "left_corner" in self.goal_targets and "right_corner" in self.goal_targets and "middle_high" not in self.goal_targets:
                    lc = self.goal_targets["left_corner"]
                    rc = self.goal_targets["right_corner"]
                    self.goal_targets["middle_high"] = {
                        "x": round((lc["x"] + rc["x"]) / 2.0, 1),
                        "y": round((lc["y"] + rc["y"]) / 2.0, 1)
                    }
                if "middle" in self.goal_targets:
                    self.goal_targets["goal_middle"] = self.goal_targets["middle"]
                if "middle_high" in self.goal_targets:
                    self.goal_targets["goal_middle_high"] = self.goal_targets["middle_high"]
        else:
            self.goal_targets = {}

        self.use_3d_camera = False
        self.camera_cfg = None
        self._mvp = None
        self._mvp_inv = None
        self._cam_w = float((self.canvas or {}).get("w", 2560.0))
        self._cam_h = float((self.canvas or {}).get("h", 1440.0))
        self.goal_mesh = None

        self._prepare_transform()

    def _prepare_transform(self):
        """Pre-calculates 3D Blender camera projection (front_view/goal_review) or Homography (side_view)."""
        normalized_view = normalize_view_id(self.view_id)
        
        self.is_front = (
            "goal_front" in normalized_view
            or "front_view" in normalized_view
            or "goal_review" in normalized_view
        )
        
        # Determine if we attack the negative x goal (default Home)
        self.is_away = (
            "away_goal" in str(self.original_view_id).lower()
            or self.bg_ctx.get("goal_side") == "away"
            or "away" in str(self.bg_ctx.get("view_id", "")).lower()
        )

        # 3D Blender Camera SSOT for front_view & goal_review (side_view stays on its working homography)
        if normalized_view in ("front_view", "goal_review"):
            cams_cfg = _load_cameras_config()
            cam_entry = (cams_cfg.get("cameras") or {}).get(normalized_view)
            if cam_entry and "mvp_world_to_clip" in cam_entry:
                self.camera_cfg = cam_entry
                self._mvp = np.asarray(cam_entry["mvp_world_to_clip"], dtype=np.float64)
                self._mvp_inv = np.linalg.inv(self._mvp)
                res = cam_entry.get("resolution") or [2560, 1440]
                self._cam_w = float(res[0])
                self._cam_h = float(res[1])
                self.goal_mesh = ((cams_cfg.get("field_geometry") or {}).get("goal_meshes") or {}).get("goal_2")
                self.use_3d_camera = True

        config_path = Path(__file__).resolve().parents[3] / "config" / "pitch_anchors.json"
        with open(config_path, "r", encoding="utf-8") as f:
            anchors_data = json.load(f)

        if not self.is_front:
            # Side View Mapping (Dedicated Half-Pitch 3D Box View):
            # Wir nutzen die ECHTEN, aktuellen 1440p-Anchors aus der pitch_anchors.json
            view_cfg = anchors_data.get("side_view", {}).get("anchors", {})

            if self.is_away:
                # Away Half Mapping:
                tr_x = float(view_cfg.get("away_left_corner", {}).get("x", 1955.0))
                tr_y = float(view_cfg.get("away_left_corner", {}).get("y", 681.0))

                mid_up_x = float(view_cfg.get("away_mid_side_up", view_cfg.get("mid_side_up", {})).get("x", 595.5))
                mid_up_y = float(view_cfg.get("away_mid_side_up", view_cfg.get("mid_side_up", {})).get("y", 681.0))

                mid_dn_x = float(view_cfg.get("away_mid_side_down", view_cfg.get("mid_side_down", {})).get("x", 69.0))
                mid_dn_y = float(view_cfg.get("away_mid_side_down", view_cfg.get("mid_side_down", {})).get("y", 1210.0))

                br_x = float(view_cfg.get("away_right_corner", {}).get("x", 2481.0))
                br_y = float(view_cfg.get("away_right_corner", {}).get("y", 1210.0))

                c_spot_x = float(view_cfg.get("away_center_spot", view_cfg.get("center_spot", {})).get("x", 406.0))
                c_spot_y = float(view_cfg.get("away_center_spot", view_cfg.get("center_spot", {})).get("y", 871.0))

                p_spot_x = float(view_cfg.get("away_penalty_spot", view_cfg.get("penalty_spot", {})).get("x", 1782.5))
                p_spot_y = float(view_cfg.get("away_penalty_spot", view_cfg.get("penalty_spot", {})).get("y", 870.0))

                src = np.array([
                    [self.max_x, self.min_y],  # 1. TR: Away Goal, Far Side (52.5, -34.0)
                    [0.0,        self.min_y],  # 2. MID_UP: Center Line, Far Side (0.0, -34.0)
                    [0.0,        self.max_y],  # 3. MID_DOWN: Center Line, Near Side (0.0, 34.0)
                    [self.max_x, self.max_y],  # 4. BR: Away Goal, Near Side (52.5, 34.0)
                    [0.0,        0.0],         # 5. Center Spot (0.0, 0.0)
                    [41.5,       0.0]          # 6. Penalty Spot (41.5, 0.0)
                ], dtype=np.float32)

                dst = np.array([
                    [tr_x, tr_y],
                    [mid_up_x, mid_up_y],
                    [mid_dn_x, mid_dn_y],
                    [br_x, br_y],
                    [c_spot_x, c_spot_y],
                    [p_spot_x, p_spot_y]
                ], dtype=np.float32)
            else:
                # Home Half Mapping:
                tl_x = float(view_cfg.get("home_right_corner", {}).get("x", 604.0))
                tl_y = float(view_cfg.get("home_right_corner", {}).get("y", 681.0))

                mid_up_x = float(view_cfg.get("mid_side_up", {}).get("x", 1963.5))
                mid_up_y = float(view_cfg.get("mid_side_up", {}).get("y", 681.0))

                mid_dn_x = float(view_cfg.get("mid_side_down", {}).get("x", 2490.0))
                mid_dn_y = float(view_cfg.get("mid_side_down", {}).get("y", 1210.0))

                bl_x = float(view_cfg.get("home_left_corner", {}).get("x", 78.0))
                bl_y = float(view_cfg.get("home_left_corner", {}).get("y", 1210.0))

                c_spot_x = float(view_cfg.get("center_spot", {}).get("x", 2153.0))
                c_spot_y = float(view_cfg.get("center_spot", {}).get("y", 871.0))

                p_spot_x = float(view_cfg.get("penalty_spot", {}).get("x", 776.5))
                p_spot_y = float(view_cfg.get("penalty_spot", {}).get("y", 870.0))

                src = np.array([
                    [self.min_x, self.min_y],  # 1. TL: Home Goal, Far Side (-52.5, -34.0)
                    [0.0,        self.min_y],  # 2. MID_UP: Center Line, Far Side (0.0, -34.0)
                    [0.0,        self.max_y],  # 3. MID_DOWN: Center Line, Near Side (0.0, 34.0)
                    [self.min_x, self.max_y],  # 4. BL: Home Goal, Near Side (-52.5, 34.0)
                    [0.0,        0.0],         # 5. Center Spot (0.0, 0.0)
                    [-41.5,      0.0]          # 6. Penalty Spot (-41.5, 0.0)
                ], dtype=np.float32)

                dst = np.array([
                    [tl_x, tl_y],
                    [mid_up_x, mid_up_y],
                    [mid_dn_x, mid_dn_y],
                    [bl_x, bl_y],
                    [c_spot_x, c_spot_y],
                    [p_spot_x, p_spot_y]
                ], dtype=np.float32)

            self.matrix, _ = cv2.findHomography(src, dst)
        else:
            # Front View / Goal Review Mapping (Dynamisch basierend auf Blickrichtung & 3D Pitch Anchors)
            if normalized_view == "goal_review" and isinstance(self.bg_ctx.get("anchors"), dict):
                gr_a = self.bg_ctx["anchors"]
                gr_keys = [
                    ("left_post_goalline", [-52.5, 3.66]),
                    ("right_post_goalline", [-52.5, -3.66]),
                    ("5m_left", [-47.0, 9.16]),
                    ("5m_right", [-47.0, -9.16]),
                    ("5m_mid", [-47.0, 0.0]),
                    ("11m", [-41.5, 0.0]),
                    ("16m_mid", [-36.0, 0.0]),
                ]
                gr_avail = [(k, pt) for k, pt in gr_keys if isinstance(gr_a.get(k), dict) and "x" in gr_a[k]]
                if len(gr_avail) >= 4:
                    src = np.array([pt for _, pt in gr_avail], dtype=np.float32)
                    dst = np.array([[float(gr_a[k]["x"]), float(gr_a[k]["y"])] for k, _ in gr_avail], dtype=np.float32)
                    self.matrix, _ = cv2.findHomography(src, dst)
                    self.inv_matrix = np.linalg.inv(self.matrix)
                    return

            view_cfg = anchors_data.get("front_view", {}).get("anchors", {})

            ground_keys = [
                ("16m_tl", [-52.5, 20.16]),
                ("16m_tr", [-52.5, -20.16]),
                ("16m_bl", [-36.0, 20.16]),
                ("16m_br", [-36.0, -20.16]),
                ("16m_mid", [-36.0, 0.0]),
                ("5m_tl", [-52.5, 9.16]),
                ("5m_tr", [-52.5, -9.16]),
                ("5m_bl", [-47.0, 9.16]),
                ("5m_br", [-47.0, -9.16]),
                ("5m_mid", [-47.0, 0.0]),
                ("penalty_spot", [-41.5, 0.0]),
                ("center_circle_top", [-9.15, 0.0]),
                ("center_halfway", [0.0, 0.0]),
            ]

            available_keys = [item for item in ground_keys if item[0] in view_cfg]
            if len(available_keys) >= 4:
                src_list = []
                dst_list = []
                for k, (gx, gy) in available_keys:
                    src_list.append([gx, gy])
                    dst_list.append([float(view_cfg[k]["x"]), float(view_cfg[k]["y"])])
                src = np.array(src_list, dtype=np.float32)
                dst = np.array(dst_list, dtype=np.float32)
                self.matrix, _ = cv2.findHomography(src, dst)
            else:
                raise ValueError("Nicht genügend gültige Spielfeld-Anker für front_view Homographie vorhanden.")

        self.inv_matrix = np.linalg.inv(self.matrix)

    def project_world_to_screen(self, lx: float, ly: float, z: float = 0.0) -> tuple[float, float, float]:
        """
        Projects 3D world pitch coordinates `(lx, ly, z)` in meters to screen pixel `(sx, sy, px_per_meter)`.
        Uses Blender 3D camera matrices when `use_3d_camera` is active (`front_view`, `goal_review`).
        """
        if self.use_3d_camera and self._mvp is not None:
            c0 = self._mvp @ np.array([float(lx), float(ly), float(z), 1.0], dtype=np.float64)
            w0 = float(c0[3])
            if abs(w0) < 1e-9:
                w0 = 1e-9 if w0 >= 0.0 else -1e-9
            sx0 = (float(c0[0]) / w0 + 1.0) * 0.5 * self._cam_w
            sy0 = (1.0 - float(c0[1]) / w0) * 0.5 * self._cam_h

            c1 = self._mvp @ np.array([float(lx), float(ly), float(z) + 1.0, 1.0], dtype=np.float64)
            w1 = float(c1[3])
            if abs(w1) < 1e-9:
                w1 = 1e-9 if w1 >= 0.0 else -1e-9
            sx1 = (float(c1[0]) / w1 + 1.0) * 0.5 * self._cam_w
            sy1 = (1.0 - float(c1[1]) / w1) * 0.5 * self._cam_h
            ppm = float(np.hypot(sx1 - sx0, sy1 - sy0))
            return float(sx0), float(sy0), ppm

        pt = np.array([[[lx, ly]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.matrix)
        sx, sy = float(out[0][0][0]), float(out[0][0][1])
        return sx, sy, 20.0

    def logical_to_screen(self, lx: float, ly: float) -> tuple[float, float]:
        """
        Converts logical pitch coordinates (meters, z=0) to screen pixel coordinates.
        """
        if self.use_3d_camera and self._mvp is not None:
            sx, sy, _ = self.project_world_to_screen(lx, ly, 0.0)
            return sx, sy
        pt = np.array([[[lx, ly]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.matrix)
        return float(out[0][0][0]), float(out[0][0][1])

    def screen_to_logical(self, sx: float, sy: float) -> tuple[float, float]:
        """
        Converts screen pixel coordinates (sx, sy) back to logical pitch coordinates (meters) at z=0.0.
        """
        if self.use_3d_camera and self._mvp_inv is not None:
            x_ndc = (float(sx) / max(1.0, self._cam_w)) * 2.0 - 1.0
            y_ndc = 1.0 - (float(sy) / max(1.0, self._cam_h)) * 2.0
            p0_h = self._mvp_inv @ np.array([x_ndc, y_ndc, -1.0, 1.0], dtype=np.float64)
            p1_h = self._mvp_inv @ np.array([x_ndc, y_ndc, 1.0, 1.0], dtype=np.float64)
            if abs(p0_h[3]) > 1e-9 and abs(p1_h[3]) > 1e-9:
                p0 = p0_h[:3] / p0_h[3]
                p1 = p1_h[:3] / p1_h[3]
                dz = float(p1[2] - p0[2])
                if abs(dz) > 1e-9:
                    t = -float(p0[2]) / dz
                    hit = p0 + t * (p1 - p0)
                    return float(hit[0]), float(hit[1])
        pt = np.array([[[sx, sy]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.inv_matrix)
        return float(out[0][0][0]), float(out[0][0][1])


_PITCH_CACHE: dict[tuple[str, str], Pitch] = {}

def get_pitch_for_view(view_id: str, goal_side: str = "home", paths_cfg: dict = None) -> Pitch:
    norm_view = normalize_view_id(view_id)
    gs = "away" if str(goal_side).lower() == "away" else "home"
    cache_key = (norm_view, gs)
    if cache_key in _PITCH_CACHE:
        return _PITCH_CACHE[cache_key]

    base_dir = Path(__file__).resolve().parents[3]
    if paths_cfg is None:
        from config.path_resolver import load_paths_config
        paths_cfg = load_paths_config(base_dir / "config" / "paths_config.json")
    from .background import load_background_config
    view_cfg = load_background_config(norm_view, paths_cfg)
    bg_ctx = {
        "view_id": norm_view,
        "original_view_id": view_id,
        "goal_side": gs,
        "anchors": view_cfg.get("anchors", {}),
        "canvas": view_cfg.get("canvas", {}),
        "player_projection": view_cfg.get("player_projection"),
        "prop_projection": view_cfg.get("prop_projection"),
        "paths_cfg": paths_cfg,
    }
    pitch = Pitch(bg_ctx=bg_ctx)
    _PITCH_CACHE[cache_key] = pitch
    return pitch


def transform_point_between_views(
    x: float,
    y: float,
    from_view: str,
    from_goal_side: str,
    to_view: str,
    to_goal_side: str,
    paths_cfg: dict = None,
) -> tuple[float, float]:
    """
    Transforms screen pixel coordinates (x, y) between different camera views
    while preserving attacker-relative handedness (Chirality Invariance).
    """
    from_raw = str(from_view).lower().strip()
    to_raw = str(to_view).lower().strip()

    from_v = normalize_view_id(from_view)
    to_v = normalize_view_id(to_view)
    from_gs = "away" if (str(from_goal_side).lower() == "away" or "away" in from_raw) else "home"
    to_gs = "away" if (str(to_goal_side).lower() == "away" or "away" in to_raw) else "home"

    if from_v == to_v and from_gs == to_gs:
        return round(float(x), 2), round(float(y), 2)

    # In front_view, all goal anchors and pitch coordinates are 100% IDENTICAL
    # between home and away (only the club crest and celebration direction change).
    if from_v == "front_view" and to_v == "front_view":
        return round(float(x), 2), round(float(y), 2)

    pitch_from = get_pitch_for_view(from_v, from_gs, paths_cfg)
    pitch_to = get_pitch_for_view(to_v, to_gs, paths_cfg)

    # 1. Screen to logical in from_view
    from_lx, from_ly = pitch_from.screen_to_logical(float(x), float(y))

    # 2. Chirality invariance (attacker-relative parity):
    # Only views where the attacked goal is on the positive X half (side_view:away)
    # have their goal/pitch axes inverted relative to views where the goal is on the negative X half
    # (side_view:home, front_view:home, front_view:away, goal_review).
    is_from_pos_x = (from_v == "side_view" and from_gs == "away")
    is_to_pos_x = (to_v == "side_view" and to_gs == "away")
    reflect = (is_from_pos_x != is_to_pos_x)
    if reflect:
        to_lx = -from_lx
        to_ly = -from_ly
    else:
        to_lx = from_lx
        to_ly = from_ly

    # 3. Logical to screen in to_view
    to_sx, to_sy = pitch_to.logical_to_screen(to_lx, to_ly)
    return round(float(to_sx), 2), round(float(to_sy), 2)


def logical_to_goal_relative(
    lx: float,
    ly: float,
    view_id: str,
    goal_side: str = "home",
) -> tuple[float, float]:
    """Konvertiert logische Spielfeldmeter `(lx, ly)` in kanonische torrelative Weltmeter
    `(goal_dist_m, lateral_m)`:
      - `goal_dist_m` in `[0..105]`: Abstand vor der angegriffenen Torlinie
      - `lateral_m` in `[-34..+34]`: Querposition relativ zur Torachse (aus Angreifer-POV)
    """
    is_away_side = ("side" in str(view_id or "").lower()) and (str(goal_side or "home").lower() == "away")
    if is_away_side:
        return round(52.5 - float(lx), 2), round(-float(ly), 2)
    return round(52.5 + float(lx), 2), round(float(ly), 2)


def goal_relative_to_logical(
    goal_dist_m: float,
    lateral_m: float,
    view_id: str,
    goal_side: str = "home",
) -> tuple[float, float]:
    """Konvertiert kanonische torrelative Weltmeter `(goal_dist_m, lateral_m)` in
    view-kompatible logische Spielfeldmeter `(lx, ly)`:
      - `side_view` + `away` -> Zieltor bei `+52.5 m`
      - `front_view`, `goal_review`, `side_view` + `home` -> Zieltor bei `-52.5 m`
    """
    gd = max(0.0, min(105.0, float(goal_dist_m)))
    lat = max(-34.0, min(34.0, float(lateral_m)))
    is_away_side = ("side" in str(view_id or "").lower()) and (str(goal_side or "home").lower() == "away")
    if is_away_side:
        return round(52.5 - gd, 2), round(-lat, 2)
    return round(-52.5 + gd, 2), round(lat, 2)


def normalize_playbook_positions_for_view(
    playbook_data: dict,
    target_view: str,
    target_goal_side: str = "home",
    paths_cfg: dict = None,
) -> dict:
    """Normalisiert alle Playbook-Positionen (`steps` & `player_tracks`) über torrelative
    Weltkoordinaten `(goal_dist_m, lateral_m)` auf die Zielkamera `(target_view, target_goal_side)`:
      1. Explizite `{goal_dist_m, lateral_m}`-Positionen werden kanonisch in `[lx, ly]`
         (für `steps`) bzw. Screen-Pixel (für `player_tracks`) projiziert.
      2. Falls ein Playbook mit `front_view`-Koordinaten (`lx < 0` in `steps` oder
         `front_view`-Screen-Pixel in `player_tracks`) als `side_view` (`away`) / Broadcast
         Highlight gerendert wird, werden alle Akteurs-Positionen automatisch auf das
         angegriffene `+52.5 m`-Tor gespiegelt/re-projiziert (niemals `x < 0` Off-Screen).
    """
    import copy

    pb = copy.deepcopy(playbook_data) if isinstance(playbook_data, dict) else playbook_data
    if not isinstance(pb, dict):
        return pb

    to_v = normalize_view_id(str(target_view or pb.get("view") or "front_view"))
    to_gs = "away" if str(target_goal_side or pb.get("goal_side") or "home").lower() == "away" else "home"
    is_away_side = (to_v == "side_view" and to_gs == "away")

    _pitch_cache = {"pitch": None}

    def _get_target_pitch():
        if _pitch_cache["pitch"] is None:
            from pipeline.core.background import resolve_background
            cfg = paths_cfg
            if cfg is None:
                from config.path_resolver import load_paths_config
                cfg = load_paths_config(Path(__file__).resolve().parents[3] / "config" / "paths_config.json")
            bg_c = resolve_background({"view_id": to_v, "goal_side": to_gs}, cfg)
            _pitch_cache["pitch"] = Pitch(bg_ctx=bg_c)
        return _pitch_cache["pitch"]

    def _is_goal_rel_dict(val) -> bool:
        return isinstance(val, dict) and ("goal_dist_m" in val and "lateral_m" in val)

    def _project_goal_rel(val: dict, as_screen: bool = False):
        lx, ly = goal_relative_to_logical(val["goal_dist_m"], val["lateral_m"], to_v, to_gs)
        if not as_screen:
            return [lx, ly]
        sx, sy = _get_target_pitch().logical_to_screen(lx, ly)
        return {"x": round(float(sx), 1), "y": round(float(sy), 1)}

    # 1. Steps normalisieren
    steps = pb.get("steps")
    if isinstance(steps, list) and steps:
        # Erst explizite {goal_dist_m, lateral_m} oder world_pos auflösen
        had_explicit_goal_rel = False
        for st in steps:
            if not isinstance(st, dict):
                continue
            for pk in ("start_pos", "target_pos", "pass_target", "spawn_pos", "receiver_start_pos", "pos"):
                pv = st.get(pk)
                if _is_goal_rel_dict(pv):
                    st[pk] = _project_goal_rel(pv, as_screen=False)
                    had_explicit_goal_rel = True
                elif isinstance(pv, dict) and _is_goal_rel_dict(pv.get("world_pos")):
                    st[pk] = _project_goal_rel(pv["world_pos"], as_screen=False)
                    had_explicit_goal_rel = True

        # Falls front_view-lokale negative lx-Koordinaten direkt als side_view(away) gerendert werden:
        if is_away_side and not had_explicit_goal_rel:
            fin_st = next(
                (s for s in steps if isinstance(s, dict) and s.get("step_type") in ("finish", "lob_finish", "free_kick")),
                None,
            )
            fin_sp = fin_st.get("start_pos") if isinstance(fin_st, dict) else None
            if isinstance(fin_sp, (list, tuple)) and len(fin_sp) >= 2:
                try:
                    if float(fin_sp[0]) < 0.0:
                        for st in steps:
                            if not isinstance(st, dict):
                                continue
                            for pk in ("start_pos", "target_pos", "pass_target", "spawn_pos", "receiver_start_pos", "pos"):
                                pv = st.get(pk)
                                if isinstance(pv, (list, tuple)) and len(pv) >= 2:
                                    gd, lat = logical_to_goal_relative(float(pv[0]), float(pv[1]), "front_view", "home")
                                    nlx, nly = goal_relative_to_logical(gd, lat, to_v, to_gs)
                                    st[pk] = [nlx, nly]
                except (TypeError, ValueError):
                    pass

    # 2. Player-Tracks normalisieren
    ptracks = pb.get("player_tracks")
    if isinstance(ptracks, dict) and ptracks:
        for _, tr in ptracks.items():
            if not isinstance(tr, dict):
                continue
            sp = tr.get("spawn_pos")
            if _is_goal_rel_dict(sp):
                tr["spawn_pos"] = _project_goal_rel(sp, as_screen=True)
            elif isinstance(sp, dict) and _is_goal_rel_dict(sp.get("world_pos")):
                tr["spawn_pos"] = _project_goal_rel(sp["world_pos"], as_screen=True)
            elif isinstance(sp, (list, tuple)) and len(sp) >= 2 and is_away_side:
                try:
                    if -55.0 <= float(sp[0]) < 0.0 and abs(float(sp[1])) <= 36.0:
                        gd, lat = logical_to_goal_relative(float(sp[0]), float(sp[1]), "front_view", "home")
                        nlx, nly = goal_relative_to_logical(gd, lat, to_v, to_gs)
                        tr["spawn_pos"] = [nlx, nly]
                except (TypeError, ValueError):
                    pass
            for act in (tr.get("actions") or []):
                if not isinstance(act, dict):
                    continue
                for pk in ("target_pos", "pass_target"):
                    pv = act.get(pk)
                    if _is_goal_rel_dict(pv):
                        act[pk] = _project_goal_rel(pv, as_screen=True)
                    elif isinstance(pv, dict) and _is_goal_rel_dict(pv.get("world_pos")):
                        act[pk] = _project_goal_rel(pv["world_pos"], as_screen=True)
                    elif isinstance(pv, (list, tuple)) and len(pv) >= 2 and is_away_side:
                        try:
                            if -55.0 <= float(pv[0]) < 0.0 and abs(float(pv[1])) <= 36.0:
                                gd, lat = logical_to_goal_relative(float(pv[0]), float(pv[1]), "front_view", "home")
                                nlx, nly = goal_relative_to_logical(gd, lat, to_v, to_gs)
                                act[pk] = [nlx, nly]
                        except (TypeError, ValueError):
                            pass

    return pb


def transform_logical_point_between_views(
    lx: float,
    ly: float,
    from_view: str,
    from_goal_side: str,
    to_view: str,
    to_goal_side: str,
    paths_cfg: dict = None,
) -> tuple[float, float]:
    """Transforms logical pitch coordinates between goal_sides without double-flipping front_view <-> side_view."""
    from_gs = "away" if str(from_goal_side).lower() == "away" else "home"
    to_gs = "away" if str(to_goal_side).lower() == "away" else "home"
    if from_gs != to_gs:
        return round(-float(lx), 2), round(-float(ly), 2)
    return round(float(lx), 2), round(float(ly), 2)


def transform_cam_between_views(
    cam_view: str,
    from_view: str,
    from_goal_side: str,
    to_view: str,
    to_goal_side: str,
) -> str:
    """
    Transforms player viewing angles (CAM_back, CAM_front, CAM_side_left, CAM_side_right)
    between camera views preserving attacker-relative orientation.
    """
    from_raw = str(from_view).lower().strip()
    to_raw = str(to_view).lower().strip()

    from_v = normalize_view_id(from_view)
    to_v = normalize_view_id(to_view)
    from_gs = "away" if (str(from_goal_side).lower() == "away" or "away" in from_raw) else "home"
    to_gs = "away" if (str(to_goal_side).lower() == "away" or "away" in to_raw) else "home"

    if from_v == to_v and from_gs == to_gs:
        return cam_view

    # In front_view, all viewing angles are identical between home and away
    if from_v == "front_view" and to_v == "front_view":
        return cam_view

    cv_raw = str(cam_view).strip()
    cv_upper = cv_raw.upper()

    cam_to_rel = {
        ("front_view", "home"): {
            "CAM_BACK": "TOWARDS_GOAL",
            "CAM_FRONT": "AWAY_FROM_GOAL",
            "CAM_SIDE_RIGHT": "TO_RIGHT_WING",
            "CAM_SIDE_LEFT": "TO_LEFT_WING",
            "CAM_BACK_RIGHT": "TOWARDS_GOAL_RIGHT_WING",
            "CAM_BACK_LEFT": "TOWARDS_GOAL_LEFT_WING",
            "CAM_FRONT_RIGHT": "AWAY_FROM_GOAL_RIGHT_WING",
            "CAM_FRONT_LEFT": "AWAY_FROM_GOAL_LEFT_WING",
        },
        ("front_view", "away"): {
            "CAM_BACK": "TOWARDS_GOAL",
            "CAM_FRONT": "AWAY_FROM_GOAL",
            "CAM_SIDE_RIGHT": "TO_RIGHT_WING",
            "CAM_SIDE_LEFT": "TO_LEFT_WING",
            "CAM_BACK_RIGHT": "TOWARDS_GOAL_RIGHT_WING",
            "CAM_BACK_LEFT": "TOWARDS_GOAL_LEFT_WING",
            "CAM_FRONT_RIGHT": "AWAY_FROM_GOAL_RIGHT_WING",
            "CAM_FRONT_LEFT": "AWAY_FROM_GOAL_LEFT_WING",
        },
        ("side_view", "home"): {
            "CAM_SIDE_LEFT": "TOWARDS_GOAL",
            "CAM_SIDE_RIGHT": "AWAY_FROM_GOAL",
            "CAM_BACK": "TO_RIGHT_WING",
            "CAM_FRONT": "TO_LEFT_WING",
            "CAM_BACK_LEFT": "TOWARDS_GOAL_RIGHT_WING",
            "CAM_FRONT_LEFT": "TOWARDS_GOAL_LEFT_WING",
            "CAM_BACK_RIGHT": "AWAY_FROM_GOAL_RIGHT_WING",
            "CAM_FRONT_RIGHT": "AWAY_FROM_GOAL_LEFT_WING",
        },
        ("side_view", "away"): {
            "CAM_SIDE_RIGHT": "TOWARDS_GOAL",
            "CAM_SIDE_LEFT": "AWAY_FROM_GOAL",
            "CAM_FRONT": "TO_RIGHT_WING",
            "CAM_BACK": "TO_LEFT_WING",
            "CAM_FRONT_RIGHT": "TOWARDS_GOAL_RIGHT_WING",
            "CAM_BACK_RIGHT": "TOWARDS_GOAL_LEFT_WING",
            "CAM_FRONT_LEFT": "AWAY_FROM_GOAL_RIGHT_WING",
            "CAM_BACK_LEFT": "AWAY_FROM_GOAL_LEFT_WING",
        },
    }

    rel_to_cam = {
        ("front_view", "home"): {
            "TOWARDS_GOAL": "CAM_back",
            "AWAY_FROM_GOAL": "CAM_front",
            "TO_RIGHT_WING": "CAM_side_right",
            "TO_LEFT_WING": "CAM_side_left",
            "TOWARDS_GOAL_RIGHT_WING": "CAM_back_right",
            "TOWARDS_GOAL_LEFT_WING": "CAM_back_left",
            "AWAY_FROM_GOAL_RIGHT_WING": "CAM_front_right",
            "AWAY_FROM_GOAL_LEFT_WING": "CAM_front_left",
        },
        ("front_view", "away"): {
            "TOWARDS_GOAL": "CAM_back",
            "AWAY_FROM_GOAL": "CAM_front",
            "TO_RIGHT_WING": "CAM_side_right",
            "TO_LEFT_WING": "CAM_side_left",
            "TOWARDS_GOAL_RIGHT_WING": "CAM_back_right",
            "TOWARDS_GOAL_LEFT_WING": "CAM_back_left",
            "AWAY_FROM_GOAL_RIGHT_WING": "CAM_front_right",
            "AWAY_FROM_GOAL_LEFT_WING": "CAM_front_left",
        },
        ("side_view", "home"): {
            "TOWARDS_GOAL": "CAM_side_left",
            "AWAY_FROM_GOAL": "CAM_side_right",
            "TO_RIGHT_WING": "CAM_back",
            "TO_LEFT_WING": "CAM_front",
            "TOWARDS_GOAL_RIGHT_WING": "CAM_back_left",
            "TOWARDS_GOAL_LEFT_WING": "CAM_front_left",
            "AWAY_FROM_GOAL_RIGHT_WING": "CAM_back_right",
            "AWAY_FROM_GOAL_LEFT_WING": "CAM_front_right",
        },
        ("side_view", "away"): {
            "TOWARDS_GOAL": "CAM_side_right",
            "AWAY_FROM_GOAL": "CAM_side_left",
            "TO_RIGHT_WING": "CAM_front",
            "TO_LEFT_WING": "CAM_back",
            "TOWARDS_GOAL_RIGHT_WING": "CAM_front_right",
            "TOWARDS_GOAL_LEFT_WING": "CAM_back_right",
            "AWAY_FROM_GOAL_RIGHT_WING": "CAM_front_left",
            "AWAY_FROM_GOAL_LEFT_WING": "CAM_back_left",
        },
    }

    from_map = cam_to_rel.get((from_v, from_gs), cam_to_rel.get(("front_view", "home")))
    rel_dir = from_map.get(cv_upper)
    if not rel_dir:
        for k, v in from_map.items():
            if k in cv_upper or cv_upper in k:
                rel_dir = v
                break

    if not rel_dir:
        return cam_view

    to_map = rel_to_cam.get((to_v, to_gs), rel_to_cam.get(("front_view", "home")))
    return to_map.get(rel_dir, cam_view)


VIRTUAL_VIEW_MODES = {
    "front_to_closeup_to_goal_replay",
    "front_to_side_celeb",
    "front_to_closeup_celeb",
    "deadball_director_cut",
    "side_to_front_replay",
    "all",
}
PHYSICAL_VIEW_IDS = {"front_view", "side_view", "goal_review", "side_closeup"}


def resolve_physical_source_view(playbook_data: dict) -> str:
    """
    Ermittelt die echte physische Quell-View der gespeicherten Playbook-Koordinaten.
    Verhindert, dass virtuelle UI-Schnitt-Modi (z. B. `front_to_closeup_to_goal_replay`)
    als Ordnername in `get_pitch_for_view(from_v)` landen.
    """
    if not isinstance(playbook_data, dict):
        return "front_view"

    for key in ("source_view", "coordinate_view"):
        raw = playbook_data.get(key)
        if isinstance(raw, str) and raw.strip():
            norm = normalize_view_id(raw)
            if norm not in VIRTUAL_VIEW_MODES and norm in PHYSICAL_VIEW_IDS:
                return norm

    candidates = [
        playbook_data.get("view_id"),
        playbook_data.get("view"),
        (playbook_data.get("camera") or {}).get("view") if isinstance(playbook_data.get("camera"), dict) else None,
    ]
    for raw in candidates:
        if isinstance(raw, str) and raw.strip():
            norm = normalize_view_id(raw)
            if norm not in VIRTUAL_VIEW_MODES and norm in PHYSICAL_VIEW_IDS:
                return norm

    pb_type = str(playbook_data.get("playbook_type") or playbook_data.get("type") or "").strip().lower()
    if pb_type in ("corner", "open_play"):
        return "side_view"
    return "front_view"


def transform_playbook_between_views(
    playbook_data: dict,
    to_view: str,
    to_goal_side: str,
    paths_cfg: dict = None,
) -> dict:
    """
    Transforms an entire playbook dict (positions, player tracks, camera views)
    to a new view and goal side preserving chirality invariance.
    """
    import copy
    pb = copy.deepcopy(playbook_data)
    from_view = resolve_physical_source_view(pb)
    from_goal_side = pb.get("goal_side") or ("away" if pb.get("is_away_goal") else "home")
    to_v = normalize_view_id(to_view)
    to_gs = "away" if str(to_goal_side).lower() == "away" else "home"

    pb["view"] = to_v
    pb["view_id"] = to_v
    pb["goal_side"] = to_gs
    pb["is_away_goal"] = (to_gs == "away")
    if isinstance(pb.get("camera"), dict):
        pb["camera"]["view"] = to_v

    if from_view == to_v and from_goal_side == to_gs:
        return pb

    # 1. Deadball click coordinates
    if "click_x" in pb and "click_y" in pb:
        nx, ny = transform_point_between_views(
            pb["click_x"], pb["click_y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
        )
        pb["click_x"] = nx
        pb["click_y"] = ny

    # 1b. Deadball corner target, short anchor & cross targets
    if "corner_anchor_target" in pb and isinstance(pb["corner_anchor_target"], dict):
        cat = pb["corner_anchor_target"]
        if "x" in cat and "y" in cat:
            cx_val = float(cat["x"])
            cy_val = float(cat["y"])
            if abs(cx_val) <= 60.0 and abs(cy_val) <= 40.0:
                # Bereits in logischen Welt-Metern: nicht als Screen-Pixel transformieren
                if from_goal_side != to_gs:
                    cx_val, cy_val = -cx_val, -cy_val
                pb["corner_anchor_target"] = {"x": cx_val, "y": cy_val}
            else:
                nx, ny = transform_point_between_views(
                    cx_val, cy_val, from_view, from_goal_side, to_v, to_gs, paths_cfg
                )
                pb["corner_anchor_target"] = {"x": nx, "y": ny}

    if "relay" in pb and isinstance(pb["relay"], dict):
        r_pos = pb["relay"].get("pos")
        if isinstance(r_pos, dict) and "x" in r_pos and "y" in r_pos:
            rx_val = float(r_pos["x"])
            ry_val = float(r_pos["y"])
            pb["relay"] = dict(pb["relay"])
            if abs(rx_val) <= 60.0 and abs(ry_val) <= 40.0:
                if from_goal_side != to_gs:
                    rx_val, ry_val = -rx_val, -ry_val
                pb["relay"]["pos"] = {"x": rx_val, "y": ry_val}
            else:
                nx, ny = transform_point_between_views(
                    rx_val, ry_val, from_view, from_goal_side, to_v, to_gs, paths_cfg
                )
                pb["relay"]["pos"] = {"x": nx, "y": ny}

    if "short_anchor" in pb and isinstance(pb["short_anchor"], dict):
        sa = pb["short_anchor"]
        if "x" in sa and "y" in sa:
            nx, ny = transform_point_between_views(
                sa["x"], sa["y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
            )
            pb["short_anchor"] = {"x": nx, "y": ny}
            if "short_anchor_x" in pb:
                pb["short_anchor_x"] = nx
            if "short_anchor_y" in pb:
                pb["short_anchor_y"] = ny
    elif (
        "short_anchor_x" in pb
        and "short_anchor_y" in pb
        and pb["short_anchor_x"] is not None
        and pb["short_anchor_y"] is not None
    ):
        nx, ny = transform_point_between_views(
            pb["short_anchor_x"], pb["short_anchor_y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
        )
        pb["short_anchor_x"] = nx
        pb["short_anchor_y"] = ny

    for _fk_target_key in ("freekick_cross_anchor_target", "cross_target"):
        if _fk_target_key in pb and isinstance(pb[_fk_target_key], dict):
            fcat = pb[_fk_target_key]
            if "x" in fcat and "y" in fcat:
                fx_val = float(fcat["x"])
                fy_val = float(fcat["y"])
                if abs(fx_val) <= 60.0 and abs(fy_val) <= 40.0:
                    # Bereits in logischen Welt-Metern: nicht als Screen-Pixel transformieren
                    if from_goal_side != to_gs:
                        fx_val, fy_val = -fx_val, -fy_val
                    pb[_fk_target_key] = {"x": fx_val, "y": fy_val}
                else:
                    nx, ny = transform_point_between_views(
                        fx_val, fy_val, from_view, from_goal_side, to_v, to_gs, paths_cfg
                    )
                    pb[_fk_target_key] = {"x": nx, "y": ny}

    if "rebound_anchor" in pb and isinstance(pb["rebound_anchor"], dict):
        ra = pb["rebound_anchor"]
        if "x" in ra and "y" in ra:
            _rax, _ray = float(ra["x"]), float(ra["y"])
            # Canonical logical meters (|x|<=60, |y|<=40) must NOT be passed through screen->logical!
            if abs(_rax) <= 60.0 and abs(_ray) <= 40.0:
                pb["rebound_anchor"] = {"x": _rax, "y": _ray}
            else:
                nx, ny = transform_point_between_views(
                    _rax, _ray, from_view, from_goal_side, to_v, to_gs, paths_cfg
                )
                pb["rebound_anchor"] = {"x": nx, "y": ny}

    if "finesse_anchors" in pb and isinstance(pb["finesse_anchors"], dict):
        for fa_k, fa_pt in pb["finesse_anchors"].items():
            if isinstance(fa_pt, dict) and "x" in fa_pt and "y" in fa_pt:
                nx, ny = transform_point_between_views(
                    fa_pt["x"], fa_pt["y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
                )
                pb["finesse_anchors"][fa_k] = {"x": nx, "y": ny}

    # 2. Player tracks (in OpenPlay / Sequencer)
    if "player_tracks" in pb and isinstance(pb["player_tracks"], dict):
        for track_id, track in pb["player_tracks"].items():
            if not isinstance(track, dict):
                continue
            if "spawn_pos" in track:
                sp = track["spawn_pos"]
                if isinstance(sp, dict) and "x" in sp and "y" in sp:
                    nx, ny = transform_point_between_views(
                        sp["x"], sp["y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
                    )
                    track["spawn_pos"] = {"x": nx, "y": ny}
                elif isinstance(sp, (list, tuple)) and len(sp) >= 2:
                    nx, ny = transform_point_between_views(
                        sp[0], sp[1], from_view, from_goal_side, to_v, to_gs, paths_cfg
                    )
                    track["spawn_pos"] = [nx, ny]
            if "initial_view" in track:
                track["initial_view"] = transform_cam_between_views(
                    track["initial_view"], from_view, from_goal_side, to_v, to_gs
                )
            if "actions" in track and isinstance(track["actions"], list):
                for act in track["actions"]:
                    if not isinstance(act, dict):
                        continue
                    if "target_pos" in act:
                        tp = act["target_pos"]
                        if isinstance(tp, dict) and "x" in tp and "y" in tp:
                            nx, ny = transform_point_between_views(
                                tp["x"], tp["y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
                            )
                            act["target_pos"] = {"x": nx, "y": ny}
                        elif isinstance(tp, (list, tuple)) and len(tp) >= 2:
                            nx, ny = transform_point_between_views(
                                tp[0], tp[1], from_view, from_goal_side, to_v, to_gs, paths_cfg
                            )
                            act["target_pos"] = [nx, ny]
                    if "pass_target" in act:
                        pt = act["pass_target"]
                        if isinstance(pt, dict) and "x" in pt and "y" in pt:
                            nx, ny = transform_point_between_views(
                                pt["x"], pt["y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
                            )
                            act["pass_target"] = {"x": nx, "y": ny}
                    if "view" in act:
                        act["view"] = transform_cam_between_views(
                            act["view"], from_view, from_goal_side, to_v, to_gs
                        )
                    if "view_override" in act and act["view_override"] and act["view_override"] != "auto":
                        act["view_override"] = transform_cam_between_views(
                            act["view_override"], from_view, from_goal_side, to_v, to_gs
                        )

    # 3. Sequencer steps (if separate list)
    if "steps" in pb and isinstance(pb["steps"], list):
        # Falls ein hand-authored front_view-Playbook mit goal_side=='away' negative front_view-lx
        # (z.B. finish.start_pos=[-42, 2]) liefert, für side_view (away = +52.5m) sauber spiegeln!
        _flip_wrong_half_away = False
        if to_v == "side_view" and to_gs == "away":
            _fin_step = next(
                (s for s in pb["steps"] if isinstance(s, dict) and s.get("step_type") in ("finish", "lob_finish", "free_kick")),
                None,
            )
            if _fin_step and isinstance(_fin_step.get("start_pos"), (list, tuple)) and len(_fin_step["start_pos"]) >= 2:
                try:
                    if float(_fin_step["start_pos"][0]) < 0.0:
                        _flip_wrong_half_away = True
                except (TypeError, ValueError):
                    pass
        for step in pb["steps"]:
            if not isinstance(step, dict):
                continue
            for pos_key in ("start_pos", "target_pos", "pass_target", "spawn_pos", "receiver_start_pos", "pos", "rebound_target_pos", "rebound_pos"):
                if pos_key in step:
                    p = step[pos_key]
                    if isinstance(p, dict) and "x" in p and "y" in p:
                        nx, ny = transform_point_between_views(
                            p["x"], p["y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
                        )
                        step[pos_key] = {"x": nx, "y": ny}
                    elif isinstance(p, (list, tuple)) and len(p) >= 2:
                        nx, ny = transform_logical_point_between_views(
                            p[0], p[1], from_view, from_goal_side, to_v, to_gs, paths_cfg
                        )
                        if _flip_wrong_half_away:
                            nx, ny = round(-float(nx), 2), round(-float(ny), 2)
                        step[pos_key] = [nx, ny]
            if "view" in step:
                step["view"] = transform_cam_between_views(
                    step["view"], from_view, from_goal_side, to_v, to_gs
                )
            if "view_override" in step and step["view_override"] and step["view_override"] != "auto":
                step["view_override"] = transform_cam_between_views(
                    step["view_override"], from_view, from_goal_side, to_v, to_gs
                )

    return pb


def transform_timeline_between_views(
    timeline_data: dict,
    to_view: str,
    to_goal_side: str = "home",
    paths_cfg: dict = None,
) -> dict:
    """
    Transforms an entire timeline dictionary (entities, routes, actions, props, ball trajectory,
    and camera tracks) between camera views using exact SSOT pitch homography.
    Guarantees 100% parity across camera views:
    - Identical timings (t_shot, t_goal)
    - Identical physical positions on the pitch (e.g. 16m line)
    - Identical roster and movement trajectories without drift or sliding.
    """
    import copy
    tl = copy.deepcopy(timeline_data)

    from_view = tl.get("world", {}).get("view_id") or tl.get("render", {}).get("view_id", "front_view")
    from_goal_side = tl.get("world", {}).get("goal_side") or tl.get("render", {}).get("goal_side", "home")
    to_v = normalize_view_id(to_view)
    to_gs = "away" if str(to_goal_side).lower() == "away" else "home"

    if from_view == to_v and from_goal_side == to_gs:
        return tl

    # 1. Update World & Render View Settings
    if "world" in tl:
        tl["world"]["view_id"] = to_v
        tl["world"]["original_view_id"] = f"{to_v}_{to_gs}"
        tl["world"]["goal_side"] = to_gs
        tl["world"]["is_away_goal"] = (to_gs == "away")

    if "render" in tl:
        tl["render"]["view_id"] = to_v
        tl["render"]["goal_side"] = to_gs
        tl["render"]["is_away_goal"] = (to_gs == "away")

    # 2. Transform Goal Event Target Anchor Name
    if "goal_event" in tl and isinstance(tl["goal_event"], dict):
        ge = tl["goal_event"]
        target = ge.get("target", "")
        if to_v == "side_view":
            prefix = "home_" if to_gs == "home" else "away_"
            if "right" in target:
                ge["target"] = f"{prefix}right_corner"
            elif "left" in target:
                ge["target"] = f"{prefix}left_corner"
            else:
                ge["target"] = f"{prefix}middle"

    # 3. Transform Entities (Spawns, Views, Actions, Routes)
    for entity in tl.get("entities", []):
        if not isinstance(entity, dict):
            continue
        if "view" in entity:
            entity["view"] = transform_cam_between_views(
                entity["view"], from_view, from_goal_side, to_v, to_gs
            )

        sp = entity.get("spawn_offset")
        if isinstance(sp, dict) and "x" in sp and "y" in sp:
            sx = float(sp["x"])
            sy = float(sp["y"])
            to_sx, to_sy = transform_point_between_views(
                sx, sy, from_view, from_goal_side, to_v, to_gs, paths_cfg
            )
            entity["spawn_offset"] = {"x": to_sx, "y": to_sy}
        else:
            to_sx, to_sy = 0.0, 0.0

        curr_from = (sx, sy)
        curr_to = (to_sx, to_sy)

        for act in entity.get("actions", []):
            if not isinstance(act, dict):
                continue
            if "view" in act:
                act["view"] = transform_cam_between_views(
                    act["view"], from_view, from_goal_side, to_v, to_gs
                )
            if "view_override" in act and act["view_override"] and act["view_override"] != "auto":
                act["view_override"] = transform_cam_between_views(
                    act["view_override"], from_view, from_goal_side, to_v, to_gs
                )
            if act.get("loop") or act.get("loop_allowed"):
                act["loop"] = True
                act["loop_allowed"] = True

            routes = act.get("routes")
            if routes and isinstance(routes, list):
                new_routes = []
                for rk in routes:
                    if not isinstance(rk, dict):
                        continue
                    dx = float(rk.get("x", 0.0))
                    dy = float(rk.get("y", 0.0))
                    t = rk.get("t")
                    abs_from_x = curr_from[0] + dx
                    abs_from_y = curr_from[1] + dy
                    abs_to_x, abs_to_y = transform_point_between_views(
                        abs_from_x, abs_from_y, from_view, from_goal_side, to_v, to_gs, paths_cfg
                    )
                    dx_new = round(abs_to_x - curr_to[0], 2)
                    dy_new = round(abs_to_y - curr_to[1], 2)
                    new_rk = {"t": t, "x": dx_new, "y": dy_new}
                    if "z" in rk:
                        new_rk["z"] = rk["z"]
                    new_routes.append(new_rk)
                act["routes"] = new_routes
                if routes:
                    curr_from = (curr_from[0] + float(routes[-1].get("x", 0.0)), curr_from[1] + float(routes[-1].get("y", 0.0)))
                    curr_to = (curr_to[0] + float(new_routes[-1].get("x", 0.0)), curr_to[1] + float(new_routes[-1].get("y", 0.0)))

    # 4. Transform Props (Ball Flight & Ground Projection)
    for prop in tl.get("props", []):
        if not isinstance(prop, dict):
            continue
        if prop.get("prop_entity_id") == "ball":
            for mode in prop.get("mode_timeline", []):
                anim = mode.get("anim", {})
                pos_keys = anim.get("pos", [])
                new_pos_keys = []
                for pk in pos_keys:
                    bx = float(pk["x"])
                    by = float(pk["y"])
                    gy = float(pk.get("ground_y", by))
                    h = gy - by
                    to_gx, to_gy = transform_point_between_views(
                        bx, gy, from_view, from_goal_side, to_v, to_gs, paths_cfg
                    )
                    new_pk = {
                        "t": pk["t"],
                        "x": to_gx,
                        "y": round(to_gy - h, 2),
                        "ground_y": to_gy
                    }
                    new_pos_keys.append(new_pk)
                anim["pos"] = new_pos_keys

    # 5. Transform Camera Track
    if "camera_track" in tl and isinstance(tl["camera_track"], list):
        for kf in tl["camera_track"]:
            if not isinstance(kf, dict):
                continue
            if "x" in kf and "y" in kf and not kf.get("target_id"):
                to_cx, to_cy = transform_point_between_views(
                    kf["x"], kf["y"], from_view, from_goal_side, to_v, to_gs, paths_cfg
                )
                kf["x"] = to_cx
                kf["y"] = to_cy
            if kf.get("target_id") and "offset_y" in kf:
                if to_v == "side_view":
                    kf["offset_y"] = -140.0

    return tl

