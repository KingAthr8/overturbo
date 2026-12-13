#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/verify_camera_projection.py

Unabhaengiger Reproduktions- & Reprojektions-Beweis ohne Blender:
Implementiert `project_world_to_screen(lx, ly, z, cam_cfg) -> (sx, sy, px_per_meter)`
ausschließlich auf Basis von `config/cameras.json`, vergleicht gegen die
kalibrierten Anker-JSONs und zeichnet Debug-Overlays nach `tmp/verify_cam_<view>.png`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
CAMERAS_JSON = REPO_ROOT / "config" / "cameras.json"


def project_world_to_screen(
    lx: float,
    ly: float,
    z: float,
    cam_cfg: Dict[str, Any],
) -> Tuple[float, float, float]:
    """
    Projiziert Overturbo-3D-Weltkoordinaten (Meter) ohne Blender direkt ueber
    `mvp_world_to_clip` in 2D-Screen-Pixel `(sx, sy)` sowie den lokalen
    vertikalen Pixel-pro-Meter-Faktor `px_per_meter`.
    """
    W, H = float(cam_cfg["resolution"][0]), float(cam_cfg["resolution"][1])
    mvp = np.asarray(cam_cfg["mvp_world_to_clip"], dtype=np.float64)

    def _proj(px: float, py: float, pz: float) -> Tuple[float, float, float]:
        clip = mvp @ np.array([px, py, pz, 1.0], dtype=np.float64)
        w = clip[3]
        if abs(w) < 1e-9:
            w = 1e-9 if w >= 0.0 else -1e-9
        x_ndc = clip[0] / w
        y_ndc = clip[1] / w
        return (x_ndc + 1.0) * 0.5 * W, (1.0 - y_ndc) * 0.5 * H, w

    sx, sy, _ = _proj(lx, ly, z)
    sx_up, sy_up, _ = _proj(lx, ly, z + 1.0)
    px_per_meter = math.hypot(sx_up - sx, sy_up - sy)
    return float(sx), float(sy), float(px_per_meter)


def _draw_polyline_3d(
    img: np.ndarray,
    pts_3d: Iterable[Tuple[float, float, float]],
    cam_cfg: Dict[str, Any],
    color: Tuple[int, int, int],
    thickness: int = 2,
    closed: bool = False,
) -> None:
    pts_list = list(pts_3d)
    if closed and pts_list:
        pts_list.append(pts_list[0])
    screen_pts: List[Tuple[int, int]] = []
    W, H = int(cam_cfg["resolution"][0]), int(cam_cfg["resolution"][1])
    for lx, ly, z in pts_list:
        sx, sy, _ = project_world_to_screen(lx, ly, z, cam_cfg)
        if not (math.isfinite(sx) and math.isfinite(sy)):
            continue
        screen_pts.append((int(round(sx)), int(round(sy))))

    for i in range(len(screen_pts) - 1):
        x0, y0 = screen_pts[i]
        x1, y1 = screen_pts[i + 1]
        # Nur zeichnen, wenn mindestens teilweise in erweitertem Bereich (verhindert Overflow bei w~0)
        if max(abs(x0), abs(x1)) > W * 6 or max(abs(y0), abs(y1)) > H * 6:
            continue
        cv2.line(img, (x0, y0), (x1, y1), color, thickness, lineType=cv2.LINE_AA)


def _draw_pitch_overlay(
    bg_path: Path,
    out_path: Path,
    cam_cfg: Dict[str, Any],
    field_geom: Dict[str, Any],
    anchor_rows: List[Tuple[str, float, float, float, float, float]],
) -> None:
    img = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[WARN] Hintergrund nicht lesbar: {bg_path}")
        return

    # 1. Cyan: FIFA-Spielfeldlinien (z = 0)
    cyan = (255, 255, 0)
    # Torlinie & Seitenlinien (Heim-Haelfte)
    _draw_polyline_3d(img, [(-52.5, -34.0, 0.0), (-52.5, 34.0, 0.0)], cam_cfg, cyan, 2)
    _draw_polyline_3d(img, [(-52.5, 34.0, 0.0), (0.0, 34.0, 0.0)], cam_cfg, cyan, 2)
    _draw_polyline_3d(img, [(-52.5, -34.0, 0.0), (0.0, -34.0, 0.0)], cam_cfg, cyan, 2)
    # 5m-Raum
    _draw_polyline_3d(
        img,
        [(-52.5, 9.16, 0.0), (-47.0, 9.16, 0.0), (-47.0, -9.16, 0.0), (-52.5, -9.16, 0.0)],
        cam_cfg, cyan, 2,
    )
    # 16m-Raum
    _draw_polyline_3d(
        img,
        [(-52.5, 20.16, 0.0), (-36.0, 20.16, 0.0), (-36.0, -20.16, 0.0), (-52.5, -20.16, 0.0)],
        cam_cfg, cyan, 2,
    )
    # 16m-D-Bogen (R=9.15 um (-41.5, 0), x >= -36.0)
    theta_max = math.acos(5.5 / 9.15)
    d_pts = [
        (-41.5 + 9.15 * math.cos(th), 9.15 * math.sin(th), 0.0)
        for th in np.linspace(-theta_max, theta_max, 36)
    ]
    _draw_polyline_3d(img, d_pts, cam_cfg, cyan, 2)

    # Mittellinie + Mittelkreis (fuer front_view / side_view)
    if cam_cfg.get("view_id") in ("front_view", "side_view"):
        _draw_polyline_3d(img, [(0.0, -34.0, 0.0), (0.0, 34.0, 0.0)], cam_cfg, cyan, 2)
        cc_pts = [
            (9.15 * math.cos(th), 9.15 * math.sin(th), 0.0)
            for th in np.linspace(-math.pi, math.pi, 72)
        ]
        _draw_polyline_3d(img, cc_pts, cam_cfg, cyan, 2)

    # 11m-Punkt
    sx_p, sy_p, _ = project_world_to_screen(-41.5, 0.0, 0.0, cam_cfg)
    if 0 <= sx_p <= 2560 and 0 <= sy_p <= 1440:
        cv2.circle(img, (int(round(sx_p)), int(round(sy_p))), 6, cyan, -1, lineType=cv2.LINE_AA)

    # 2. Magenta (duenn): Theoretischer FIFA-Torrahmen (±3.66m, z=2.44m)
    _draw_polyline_3d(
        img,
        [(-52.5, 3.66, 0.0), (-52.5, 3.66, 2.44), (-52.5, -3.66, 2.44), (-52.5, -3.66, 0.0)],
        cam_cfg, (255, 0, 255), 1,
    )

    # 3. Gelb: Tatsaechliches Blender-Tor-Mesh (goal_2 aus field.blend)
    g2 = (field_geom.get("goal_meshes") or {}).get("goal_2")
    if g2:
        lp = g2["overturbo_left_post"]
        rp = g2["overturbo_right_post"]
        gz = float(g2["overturbo_crossbar_z"])
        _draw_polyline_3d(
            img,
            [(lp[0], lp[1], 0.0), (lp[0], lp[1], gz), (rp[0], rp[1], gz), (rp[0], rp[1], 0.0)],
            cam_cfg, (0, 230, 255), 2,
        )

    # 4. Gemessene Anker (gruene Kreise) vs projizierte Punkte (rote Kreuze)
    for label, lx, ly, z, ex, ey in anchor_rows:
        px, py, _ = project_world_to_screen(lx, ly, z, cam_cfg)
        if not (-400 <= ex <= 2960 and -200 <= ey <= 1640):
            continue
        ie = (int(round(ex)), int(round(ey)))
        ip = (int(round(px)), int(round(py)))
        cv2.circle(img, ie, 7, (0, 255, 0), 2, lineType=cv2.LINE_AA)
        cv2.drawMarker(img, ip, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
        cv2.putText(
            img, label, (ie[0] + 10, ie[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, lineType=cv2.LINE_AA,
        )

    # Legende
    cv2.rectangle(img, (20, 18), (690, 118), (12, 16, 24), -1)
    cv2.putText(img, f"3D Cam Verify: {cam_cfg['view_id']} ({cam_cfg['camera_name']})", (34, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "Cyan=FIFA Pitch  Gelb=goal_2 Mesh  Magenta=FIFA 7.32x2.44  Gruen=Anchor  Rot=Proj",
                (34, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 240), 1, cv2.LINE_AA)
    errs = [math.hypot(project_world_to_screen(lx, ly, z, cam_cfg)[0] - ex,
                       project_world_to_screen(lx, ly, z, cam_cfg)[1] - ey)
            for _, lx, ly, z, ex, ey in anchor_rows]
    if errs:
        cv2.putText(img, f"Mean Error: {sum(errs)/len(errs):.2f} px  |  Max Error: {max(errs):.2f} px",
                    (34, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 140), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main() -> int:
    cams_data = json.loads(CAMERAS_JSON.read_text(encoding="utf-8"))
    field_geom = cams_data["field_geometry"]
    cameras = cams_data["cameras"]
    g2 = (field_geom.get("goal_meshes") or {}).get("goal_2")

    pa = json.loads((REPO_ROOT / "config" / "pitch_anchors.json").read_text(encoding="utf-8"))
    gr = json.loads((REPO_ROOT / "assets" / "backgrounds" / "goal_review" / "anchors.json").read_text(encoding="utf-8"))
    sv = json.loads((REPO_ROOT / "assets" / "backgrounds" / "side_view" / "anchors.json").read_text(encoding="utf-8"))
    gt = json.loads((REPO_ROOT / "config" / "goal_targets.json").read_text(encoding="utf-8"))

    # Exakte Landmark-Definitionen je View
    # Hinweis: Torpfosten/Latte nutzen die real vermessene goal_2-Mesh-Position aus field.blend,
    # zusaetzlich werden Boden-Anker gegen FIFA-Spielfeldkoordinaten geprueft.
    fv_a = pa["front_view"]["anchors"]
    fv_gt = gt["front_view"]["anchors"]
    fv_rows: List[Tuple[str, float, float, float, float, float]] = [
        ("goalline_center", -52.5, 0.0, 0.0, fv_a["goalline_center"]["x"], fv_a["goalline_center"]["y"]),
        ("5m_tl", -52.5, 9.16, 0.0, fv_a["5m_tl"]["x"], fv_a["5m_tl"]["y"]),
        ("5m_tr", -52.5, -9.16, 0.0, fv_a["5m_tr"]["x"], fv_a["5m_tr"]["y"]),
        ("5m_bl", -47.0, 9.16, 0.0, fv_a["5m_bl"]["x"], fv_a["5m_bl"]["y"]),
        ("5m_mid", -47.0, 0.0, 0.0, fv_a["5m_mid"]["x"], fv_a["5m_mid"]["y"]),
        ("5m_br", -47.0, -9.16, 0.0, fv_a["5m_br"]["x"], fv_a["5m_br"]["y"]),
        ("penalty_spot", -41.5, 0.0, 0.0, fv_a["penalty_spot"]["x"], fv_a["penalty_spot"]["y"]),
        ("16m_tl", -52.5, 20.16, 0.0, fv_a["16m_tl"]["x"], fv_a["16m_tl"]["y"]),
        ("16m_tr", -52.5, -20.16, 0.0, fv_a["16m_tr"]["x"], fv_a["16m_tr"]["y"]),
        ("16m_bl", -36.0, 20.16, 0.0, fv_a["16m_bl"]["x"], fv_a["16m_bl"]["y"]),
        ("16m_mid", -36.0, 0.0, 0.0, fv_a["16m_mid"]["x"], fv_a["16m_mid"]["y"]),
        ("16m_br", -36.0, -20.16, 0.0, fv_a["16m_br"]["x"], fv_a["16m_br"]["y"]),
        ("center_circle_top", -9.15, 0.0, 0.0, fv_a["center_circle_top"]["x"], fv_a["center_circle_top"]["y"]),
        ("center_halfway", 0.0, 0.0, 0.0, fv_a["center_halfway"]["x"], fv_a["center_halfway"]["y"]),
    ]
    if g2:
        lp, rp, gz = g2["overturbo_left_post"], g2["overturbo_right_post"], float(g2["overturbo_crossbar_z"])
        fv_rows.extend([
            ("goal_left_bot (mesh)", lp[0], lp[1], 0.0, fv_gt["left_post_goalline"]["x"], fv_gt["left_post_goalline"]["y"]),
            ("goal_right_bot (mesh)", rp[0], rp[1], 0.0, fv_gt["right_post_goalline"]["x"], fv_gt["right_post_goalline"]["y"]),
            ("goal_left_top (mesh)", lp[0], lp[1], gz, fv_gt["left_crossbar"]["x"], fv_gt["left_crossbar"]["y"]),
            ("goal_right_top (mesh)", rp[0], rp[1], gz, fv_gt["right_crossbar"]["x"], fv_gt["right_crossbar"]["y"]),
        ])

    gr_a = gr["anchors"]
    gr_rows: List[Tuple[str, float, float, float, float, float]] = [
        ("goal_line", -52.5, 0.0, 0.0, gr_a["goal_line"]["x"], gr_a["goal_line"]["y"]),
        ("5m_left", -47.0, 9.16, 0.0, gr_a["5m_left"]["x"], gr_a["5m_left"]["y"]),
        ("5m_mid", -47.0, 0.0, 0.0, gr_a["5m_mid"]["x"], gr_a["5m_mid"]["y"]),
        ("5m_right", -47.0, -9.16, 0.0, gr_a["5m_right"]["x"], gr_a["5m_right"]["y"]),
        ("11m", -41.5, 0.0, 0.0, gr_a["11m"]["x"], gr_a["11m"]["y"]),
        ("16m_mid", -36.0, 0.0, 0.0, gr_a["16m_mid"]["x"], gr_a["16m_mid"]["y"]),
    ]
    if g2:
        lp, rp, gz = g2["overturbo_left_post"], g2["overturbo_right_post"], float(g2["overturbo_crossbar_z"])
        gr_rows.extend([
            ("left_post (mesh)", lp[0], lp[1], 0.0, gr_a["left_post_goalline"]["x"], gr_a["left_post_goalline"]["y"]),
            ("right_post (mesh)", rp[0], rp[1], 0.0, gr_a["right_post_goalline"]["x"], gr_a["right_post_goalline"]["y"]),
            ("left_crossbar (mesh)", lp[0], lp[1], gz, gr_a["left_crossbar"]["x"], gr_a["left_crossbar"]["y"]),
            ("right_crossbar (mesh)", rp[0], rp[1], gz, gr_a["right_crossbar"]["x"], gr_a["right_crossbar"]["y"]),
        ])

    sv_a = pa["side_view"]["anchors"]
    sv_local = sv["anchors"]
    sv_rows: List[Tuple[str, float, float, float, float, float]] = [
        ("home_left_corner", -52.5, 34.0, 0.0, sv_a["home_left_corner"]["x"], sv_a["home_left_corner"]["y"]),
        ("home_right_corner", -52.5, -34.0, 0.0, sv_a["home_right_corner"]["x"], sv_a["home_right_corner"]["y"]),
        ("mid_side_down", 0.0, 34.0, 0.0, sv_a["mid_side_down"]["x"], sv_a["mid_side_down"]["y"]),
        ("mid_side_up", 0.0, -34.0, 0.0, sv_a["mid_side_up"]["x"], sv_a["mid_side_up"]["y"]),
        ("penalty_spot", -41.5, 0.0, 0.0, sv_a["penalty_spot"]["x"], sv_a["penalty_spot"]["y"]),
        ("center_spot", 0.0, 0.0, 0.0, sv_a["center_spot"]["x"], sv_a["center_spot"]["y"]),
    ]
    if g2:
        lp, rp, gz = g2["overturbo_left_post"], g2["overturbo_right_post"], float(g2["overturbo_crossbar_z"])
        sv_rows.extend([
            ("home_left_post (mesh)", lp[0], lp[1], 0.0, sv_local["home_left_post_goalline"]["x"], sv_local["home_left_post_goalline"]["y"]),
            ("home_right_post (mesh)", rp[0], rp[1], 0.0, sv_local["home_right_post_goalline"]["x"], sv_local["home_right_post_goalline"]["y"]),
            ("home_left_cb (mesh)", lp[0], lp[1], gz, sv_local["home_left_crossbar"]["x"], sv_local["home_left_crossbar"]["y"]),
            ("home_right_cb (mesh)", rp[0], rp[1], gz, sv_local["home_right_crossbar"]["x"], sv_local["home_right_crossbar"]["y"]),
        ])

    suites = [
        ("front_view", fv_rows, REPO_ROOT / "assets" / "backgrounds" / "front_view" / "preview.png", REPO_ROOT / "tmp" / "verify_cam_front_view.png"),
        ("goal_review", gr_rows, REPO_ROOT / "assets" / "backgrounds" / "goal_review" / "preview.png", REPO_ROOT / "tmp" / "verify_cam_goal_review.png"),
        ("side_view", sv_rows, REPO_ROOT / "assets" / "backgrounds" / "side_view" / "1.png", REPO_ROOT / "tmp" / "verify_cam_side_view.png"),
    ]

    for view_id, rows, bg_path, out_png in suites:
        cam_cfg = cameras[view_id]
        print(f"\n=== {view_id} ({cam_cfg['camera_name']}, {cam_cfg['type']}, {cam_cfg['resolution'][0]}x{cam_cfg['resolution'][1]}) ===")
        print(f"{'Landmark':24s} | {'Expected (px)':17s} | {'Projected (px)':17s} | {'dx':>7s} | {'dy':>7s} | {'hypot':>7s} | {'px/m':>6s}")
        print("-" * 102)
        errs = []
        for label, lx, ly, z, ex, ey in rows:
            px, py, ppm = project_world_to_screen(lx, ly, z, cam_cfg)
            dx = px - ex
            dy = py - ey
            err = math.hypot(dx, dy)
            errs.append(err)
            print(f"{label:24s} | ({ex:7.1f},{ey:7.1f}) | ({px:7.2f},{py:7.2f}) | {dx:+7.2f} | {dy:+7.2f} | {err:7.2f} | {ppm:6.1f}")
        print(f"--> Mean={sum(errs)/len(errs):.2f} px | Max={max(errs):.2f} px")
        _draw_pitch_overlay(bg_path, out_png, cam_cfg, field_geom, rows)
        print(f"--> Overlay: {out_png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
