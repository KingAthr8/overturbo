"""
Read-only 3D Camera SSOT module loaded from `config/cameras_3d.json`.

Pure NumPy (zero `bpy` runtime dependency). Strictly separates:
  - Pitch world coordinates in FIFA meters (`project_pitch`, `unproject_to_plane`)
  - Visual 3D goal coordinates (`project_goal`, `goal_y_m_to_norm`, `goal_norm_to_y_m`)
    because the rendered 3D goal meshes in `blender/field.blend` are ~1.51x wider
    than FIFA 7.32 m (~11.02 m visual width, ~2.72 m visual height).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

_DEFAULT_CFG_PATH = Path(__file__).resolve().parents[3] / "config" / "cameras_3d.json"
_CACHE: Dict[str, Dict[str, Any]] = {}

VIEW_TO_BLENDER_CAM: Dict[str, str] = {
    "front_view": "Kamera_front",
    "goal_review": "Kamera_front_close",
    "side_view_full": "Kamera_side_full",
    "side_view_home": "Kamera_side_home",
    "side_view_away": "Kamera_side_home",  # exact horizontal flip of side_view_home
}


def _load_cameras_3d(cfg_path: Path | str | None = None) -> Dict[str, Any]:
    path = Path(cfg_path) if cfg_path is not None else _DEFAULT_CFG_PATH
    key = str(path.resolve())
    if key in _CACHE:
        return _CACHE[key]

    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    base_w, base_h = float(raw["res"][0]), float(raw["res"][1])
    cams: Dict[str, Dict[str, Any]] = {}
    for cname, c in raw["cameras"].items():
        P = np.asarray(c["projection_matrix"], dtype=np.float64)
        V = np.asarray(c["view_matrix"], dtype=np.float64)
        PV = P @ V
        PV_inv = np.linalg.inv(PV)
        cams[cname] = {
            "P": P,
            "V": V,
            "PV": PV,
            "PV_inv": PV_inv,
            "W": float(c.get("res_x", base_w)),
            "H": float(c.get("res_y", base_h)),
        }

    entry = {
        "raw": raw,
        "res": (base_w, base_h),
        "meta": raw["field_metadata"],
        "home_goal": raw["home_goal"],
        "away_goal": raw["away_goal"],
        "cams": cams,
    }
    _CACHE[key] = entry
    return entry


def _resolve_cam(view_id: str, cfg_path: Path | str | None = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if view_id not in VIEW_TO_BLENDER_CAM:
        raise ValueError(f"Unsupported view_id {view_id!r}; expected one of {sorted(VIEW_TO_BLENDER_CAM)}")
    entry = _load_cameras_3d(cfg_path)
    cam = entry["cams"][VIEW_TO_BLENDER_CAM[view_id]]
    return entry, cam


def _resolve_res(cam: Dict[str, Any], res: Optional[Tuple[int, int]]) -> Tuple[float, float]:
    if res is None:
        return (cam["W"], cam["H"])
    w, h = float(res[0]), float(res[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid output resolution: {res!r}")
    return (w, h)


def _world_to_bu(x_m: float, y_m: float, z_m: float, meta: Dict[str, Any]) -> Tuple[float, float, float]:
    s = float(meta["scale_bu_per_m"])
    y_mid = float(meta["y_mid_bu"])
    turf_z = float(meta["turf_z_bu"])
    bx = float(y_m) * s
    by = y_mid + float(x_m) * s
    bz = turf_z + float(z_m) * s
    return (bx, by, bz)


def _bu_to_world(bx: float, by: float, bz: float, meta: Dict[str, Any]) -> Tuple[float, float, float]:
    s = float(meta["scale_bu_per_m"])
    y_mid = float(meta["y_mid_bu"])
    turf_z = float(meta["turf_z_bu"])
    x_m = (float(by) - y_mid) / s
    y_m = float(bx) / s
    z_m = (float(bz) - turf_z) / s
    return (x_m, y_m, z_m)


def _project_bu(
    view_id: str,
    bx: float,
    by: float,
    bz: float,
    *,
    res: Optional[Tuple[int, int]] = None,
    cfg_path: Path | str | None = None,
) -> Tuple[float, float, float]:
    entry, cam = _resolve_cam(view_id, cfg_path)
    out_w, out_h = _resolve_res(cam, res)
    y_mid = float(entry["meta"]["y_mid_bu"])

    if view_id == "side_view_away":
        by_eff = 2.0 * y_mid - float(by)
        pt = np.array([bx, by_eff, bz, 1.0], dtype=np.float64)
        cam_pt = cam["V"] @ pt
        clip = cam["P"] @ cam_pt
        if clip[3] <= 1e-9:
            raise ValueError(f"Point ({bx}, {by}, {bz}) is behind camera for {view_id}")
        u_home = (clip[0] / clip[3] + 1.0) * 0.5 * out_w
        v = (1.0 - clip[1] / clip[3]) * 0.5 * out_h
        return (out_w - float(u_home), float(v), float(-cam_pt[2]))

    pt = np.array([bx, by, bz, 1.0], dtype=np.float64)
    cam_pt = cam["V"] @ pt
    clip = cam["P"] @ cam_pt
    if clip[3] <= 1e-9:
        raise ValueError(f"Point ({bx}, {by}, {bz}) is behind camera for {view_id}")
    u = (clip[0] / clip[3] + 1.0) * 0.5 * out_w
    v = (1.0 - clip[1] / clip[3]) * 0.5 * out_h
    return (float(u), float(v), float(-cam_pt[2]))


def goal_y_m_to_norm(y_m: float, *, cfg_path: Path | str | None = None) -> float:
    """Convert FIFA lateral goal coordinate in meters (`±3.66 m`) to normalized `[-1, +1]`."""
    entry = _load_cameras_3d(cfg_path)
    half_w_m = float(entry["meta"]["fifa_goal_half_width_m"])
    return float(y_m) / half_w_m


def goal_norm_to_y_m(gy_norm: float, *, cfg_path: Path | str | None = None) -> float:
    """Convert normalized goal coordinate `[-1, +1]` to FIFA meters (`±3.66 m`)."""
    entry = _load_cameras_3d(cfg_path)
    half_w_m = float(entry["meta"]["fifa_goal_half_width_m"])
    return float(gy_norm) * half_w_m


def project_pitch(
    view_id: str,
    x_m: float,
    y_m: float,
    z_m: float = 0.0,
    *,
    res: Optional[Tuple[int, int]] = None,
    cfg_path: Path | str | None = None,
) -> Tuple[float, float, float]:
    """
    Project a FIFA pitch world point `(x_m, y_m, z_m)` into `(u, v, depth_bu)`.
      - `x_m` in `[-52.5, +52.5]` (`-52.5` = home goal, `+52.5` = away goal)
      - `y_m` in `[-34.0, +34.0]` (`+y_m` = left post in front_view / near touchline in side_view)
      - `z_m` >= 0 (meters above turf)
    """
    entry, _ = _resolve_cam(view_id, cfg_path)
    bx, by, bz = _world_to_bu(x_m, y_m, z_m, entry["meta"])
    return _project_bu(view_id, bx, by, bz, res=res, cfg_path=cfg_path)


def project_goal(
    view_id: str,
    end: str,
    gy_norm: float,
    gz_norm: float = 0.0,
    fwd_m: float = 0.0,
    *,
    res: Optional[Tuple[int, int]] = None,
    cfg_path: Path | str | None = None,
) -> Tuple[float, float, float]:
    """
    Project a point on the rendered 3D goal frame (`goal_2` / `goal_2.001`) into `(u, v, depth_bu)`.
      - `end`: `"home"` (`-52.5 m`) or `"away"` (`+52.5 m`)
      - `gy_norm` in `[-1, +1]`: `+1` = left post from front_view (`+X` BU), `-1` = right post (`-X` BU)
      - `gz_norm` in `[0, 1]`: `0` = ground (`front_z_min`), `1` = crossbar (`front_z_max`)
      - `fwd_m`: true pitch-meters in front of the goal line (positive = into the pitch)
    """
    if end not in ("home", "away"):
        raise ValueError(f"end must be 'home' or 'away', got {end!r}")
    entry, _ = _resolve_cam(view_id, cfg_path)
    meta = entry["meta"]
    s = float(meta["scale_bu_per_m"])

    # Anchor gz_norm=0.0 on the exact turf plane (`turf_z_bu`) so ground-level goal projections
    # round-trip with zero Z-parallax against `unproject_to_plane(..., z_m=0.0)`, while gz_norm=1.0
    # still lands on the exact crossbar (`front_z_max`).
    z_base = float(meta["turf_z_bu"])

    # Note: side_view_away is the exact horizontal flip of side_view_home (home_goal geometry).
    # Using home_goal geometry when mirroring around y_mid_bu keeps goal height identical to the flipped plate!
    if view_id == "side_view_away" and end == "away":
        g = entry["home_goal"]
        x_mid = 0.5 * (float(g["front_x_min"]) + float(g["front_x_max"]))
        x_half = 0.5 * (float(g["front_x_max"]) - float(g["front_x_min"]))
        bx = x_mid + float(gy_norm) * x_half
        # Mirror home goal y_gl across y_mid_bu so _project_bu maps it back onto home_goal's exact y_gl
        y_mid = float(meta["y_mid_bu"])
        by_home = float(g["y_goalline"]) + float(fwd_m) * s
        by = 2.0 * y_mid - by_home
        bz = z_base + float(gz_norm) * (float(g["front_z_max"]) - z_base)
        return _project_bu(view_id, bx, by, bz, res=res, cfg_path=cfg_path)

    g = entry["away_goal"] if end == "away" else entry["home_goal"]
    x_mid = 0.5 * (float(g["front_x_min"]) + float(g["front_x_max"]))
    x_half = 0.5 * (float(g["front_x_max"]) - float(g["front_x_min"]))
    bx = x_mid + float(gy_norm) * x_half
    sgn_fwd = -1.0 if end == "away" else 1.0
    by = float(g["y_goalline"]) + sgn_fwd * float(fwd_m) * s
    bz = z_base + float(gz_norm) * (float(g["front_z_max"]) - z_base)
    return _project_bu(view_id, bx, by, bz, res=res, cfg_path=cfg_path)


def unproject_to_plane(
    view_id: str,
    u: float,
    v: float,
    z_m: float = 0.0,
    *,
    res: Optional[Tuple[int, int]] = None,
    cfg_path: Path | str | None = None,
) -> Tuple[float, float]:
    """
    Intersect the camera ray through pixel `(u, v)` with the horizontal plane `z = z_m`
    and return `(x_m, y_m)` in FIFA pitch meters.
    """
    entry, cam = _resolve_cam(view_id, cfg_path)
    out_w, out_h = _resolve_res(cam, res)
    meta = entry["meta"]

    u_eff = (out_w - float(u)) if view_id == "side_view_away" else float(u)
    x_ndc = (u_eff / out_w) * 2.0 - 1.0
    y_ndc = 1.0 - (float(v) / out_h) * 2.0

    p0_h = cam["PV_inv"] @ np.array([x_ndc, y_ndc, -1.0, 1.0], dtype=np.float64)
    p1_h = cam["PV_inv"] @ np.array([x_ndc, y_ndc, 1.0, 1.0], dtype=np.float64)
    if abs(p0_h[3]) < 1e-12 or abs(p1_h[3]) < 1e-12:
        raise ValueError(f"Degenerate ray for {view_id} at ({u}, {v})")
    p0 = p0_h[:3] / p0_h[3]
    p1 = p1_h[:3] / p1_h[3]

    target_bz = float(meta["turf_z_bu"]) + float(z_m) * float(meta["scale_bu_per_m"])
    dz = p1[2] - p0[2]
    if abs(dz) < 1e-12:
        raise ValueError(f"Ray parallel to ground plane for {view_id} at ({u}, {v})")
    t = (target_bz - p0[2]) / dz
    hit = p0 + t * (p1 - p0)
    x_m, y_m, _ = _bu_to_world(hit[0], hit[1], hit[2], meta)
    if view_id == "side_view_away":
        x_m = -x_m
    return (float(x_m), float(y_m))


def pixel_height_at(
    view_id: str,
    x_m: float,
    y_m: float,
    height_m: float = 1.85,
    *,
    res: Optional[Tuple[int, int]] = None,
    cfg_path: Path | str | None = None,
) -> float:
    """Return projected vertical pixel height of an upright `height_m` actor at `(x_m, y_m)`."""
    u0, v0, _ = project_pitch(view_id, x_m, y_m, 0.0, res=res, cfg_path=cfg_path)
    u1, v1, _ = project_pitch(view_id, x_m, y_m, height_m, res=res, cfg_path=cfg_path)
    return float(np.hypot(u1 - u0, v1 - v0))


def get_side_view_anchors(
    end: str,
    *,
    res: Optional[Tuple[int, int]] = None,
    cfg_path: Path | str | None = None,
) -> Dict[str, Any]:
    """
    Central 3D SSOT helper for `side_view_home` / `side_view_away` anchors.

    Returns 3D-projected screen coordinates (default 2560x1440, or scaled to `res`) for:
      - Goal frame on goal line (`fwd_m=0.0`): `left_post_goalline`, `right_post_goalline`,
        `left_crossbar`, `right_crossbar`, `goal_center`
      - Net-interior shot targets (`fwd_m=-1.2 m`): `left_corner`, `right_corner`,
        `left_down`, `right_down`, `middle`, `middle_high`, `goal_middle`, `goal_middle_high`
      - Key pitch spots: `penalty_spot` (11.0 m), `5m_mid` (5.5 m), `16m_mid` (16.5 m)
      - Derived geometry scalars: `far_post_y`, `goalline_slope_dx_dy`, `goal_half_width_px`,
        `near_post_height_px`, `far_post_height_px`.
    """
    if end not in ("home", "away"):
        raise ValueError(f"end must be 'home' or 'away', got {end!r}")
    view_id = "side_view_away" if end == "away" else "side_view_home"
    sgn_left = 1.0 if end == "home" else -1.0
    x_gl = -52.5 if end == "home" else 52.5
    sgn_fwd = 1.0 if end == "home" else -1.0

    def _pt_goal(gy: float, gz: float, fwd_m: float = 0.0) -> Dict[str, float]:
        u, v, _ = project_goal(view_id, end, gy, gz, fwd_m=fwd_m, res=res, cfg_path=cfg_path)
        return {"x": round(u, 2), "y": round(v, 2)}

    def _pt_pitch(dist_m: float, y_m: float = 0.0) -> Dict[str, float]:
        u, v, _ = project_pitch(view_id, x_gl + sgn_fwd * dist_m, y_m, 0.0, res=res, cfg_path=cfg_path)
        return {"x": round(u, 2), "y": round(v, 2)}

    lp = _pt_goal(sgn_left * 1.0, 0.0, 0.0)
    rp = _pt_goal(-sgn_left * 1.0, 0.0, 0.0)
    lb = _pt_goal(sgn_left * 1.0, 1.0, 0.0)
    rb = _pt_goal(-sgn_left * 1.0, 1.0, 0.0)
    gc = _pt_goal(0.0, 0.0, 0.0)

    # Shot targets sit ~1.2m inside the net behind the goal line so shots visibly hit the net
    net_depth_m = -1.2
    lc = _pt_goal(sgn_left * 0.85, 0.85, net_depth_m)
    rc = _pt_goal(-sgn_left * 0.85, 0.85, net_depth_m)
    ld = _pt_goal(sgn_left * 0.85, 0.15, net_depth_m)
    rd = _pt_goal(-sgn_left * 0.85, 0.15, net_depth_m)
    mid = _pt_goal(0.0, 0.25, net_depth_m)
    mid_hi = _pt_goal(0.0, 0.85, net_depth_m)

    # Landing anchors on the 3D goalposts/center (`fwd_m=0.0`); `gk_resolver` adds the
    # forward pitch penetration (`fwd_pitch_x`) symmetrically on top for both home & away.
    land_l = lp
    land_r = rp
    land_m = gc

    # Near post (+1.0 Blender X) vs far post (-1.0 Blender X)
    near_foot = lp if end == "home" else rp
    far_foot = rp if end == "home" else lp
    near_bar = lb if end == "home" else rb
    far_bar = rb if end == "home" else lb

    dy_posts = near_foot["y"] - far_foot["y"]
    dx_posts = near_foot["x"] - far_foot["x"]
    slope_dx_dy = round(dx_posts / dy_posts, 6) if abs(dy_posts) > 1e-6 else 0.0
    half_w_px = round(max(abs(dx_posts), abs(dy_posts)) * 0.5, 2)

    return {
        "view_id": view_id,
        "end": end,
        "left_post_goalline": lp,
        "right_post_goalline": rp,
        "left_crossbar": lb,
        "right_crossbar": rb,
        "goal_center": gc,
        "left_corner": lc,
        "right_corner": rc,
        "left_down": ld,
        "right_down": rd,
        "middle": mid,
        "middle_high": mid_hi,
        "goal_middle": mid,
        "goal_middle_high": mid_hi,
        "landing_side_left_down": land_l,
        "landing_side_left_corner": land_l,
        "landing_side_right_down": land_r,
        "landing_side_right_corner": land_r,
        "landing_mid_up": land_m,
        "penalty_spot": _pt_pitch(11.0, 0.0),
        "5m_mid": _pt_pitch(5.5, 0.0),
        "16m_mid": _pt_pitch(16.5, 0.0),
        "far_post_y": far_foot["y"],
        "goalline_slope_dx_dy": slope_dx_dy,
        "goal_half_width_px": half_w_px,
        "near_post_height_px": round(near_foot["y"] - near_bar["y"], 2),
        "far_post_height_px": round(far_foot["y"] - far_bar["y"], 2),
    }

