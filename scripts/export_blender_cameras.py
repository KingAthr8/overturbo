#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/export_blender_cameras.py

Exportiert die exakten 3D-Kameramatrizen (ModelView, Projection mit pixel_aspect,
MVP, K/R/t und world_to_blender) aus `blender/field.blend` nach `config/cameras.json`.

Rein additiv / read-only auf `field.blend` (speichert die .blend-Datei niemals).

Aufruf (entweder direkt mit normalem Python -> startet Blender automatisch,
oder direkt ueber Blender CLI):
  python scripts/export_blender_cameras.py
  blender.exe --background blender/field.blend --python scripts/export_blender_cameras.py -- --out config/cameras.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BLEND = REPO_ROOT / "blender" / "field.blend"
DEFAULT_OUT = REPO_ROOT / "config" / "cameras.json"

CAMERA_TO_VIEW = {
    "Kamera_front": "front_view",
    "Kamera_front_close": "goal_review",
    "Kamera_side_home": "side_view",
    "Kamera_side_full": "side_full",
}


def _find_blender_exe(explicit: Optional[str] = None) -> str:
    candidates: List[str] = []
    if explicit:
        candidates.append(explicit)
    env_exe = os.environ.get("OVERTURBO_BLENDER_EXE", "").strip()
    if env_exe:
        candidates.append(env_exe)

    paths_cfg = REPO_ROOT / "config" / "paths_config.json"
    if paths_cfg.is_file():
        try:
            cfg = json.loads(paths_cfg.read_text(encoding="utf-8-sig"))
            ext_exe = str((cfg.get("external") or {}).get("blender_exe") or "").strip()
            if ext_exe:
                candidates.append(ext_exe)
        except Exception:
            pass

    candidates.extend([
        r"C:\tools\Blender Foundation\Blender 5.0\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
    ])
    which_bl = shutil.which("blender")
    if which_bl:
        candidates.append(which_bl)

    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError(
        "blender.exe nicht gefunden. Bitte --blender-exe oder OVERTURBO_BLENDER_EXE setzen."
    )


def _mat_to_list(mat: Any) -> List[List[float]]:
    return [[round(float(v), 10) for v in row] for row in mat]


def _compute_world_to_blender() -> Tuple[Any, Dict[str, Any]]:
    import bpy
    import numpy as np

    f_obj = bpy.data.objects.get("field")
    if f_obj is None:
        raise RuntimeError("Objekt 'field' nicht in field.blend gefunden.")

    f_pts = np.array([list(f_obj.matrix_world @ v.co) for v in f_obj.data.vertices], dtype=np.float64)
    bx_min, bx_max = float(f_pts[:, 0].min()), float(f_pts[:, 0].max())
    by_min, by_max = float(f_pts[:, 1].min()), float(f_pts[:, 1].max())
    z_ground = float(f_pts[:, 2].mean())

    # Standard-Fallback falls Textur nicht geladen
    u_mid = 1023.5 / 2048.0
    u_span = 1792.0 / 2048.0
    v_mid = 512.0 / 1024.0
    v_span = 871.0 / 1024.0

    # Exakte Linienpositionen aus der Spielfeld-Textur (18959976.png) ermitteln
    img = bpy.data.images.get("18959976.png")
    if img is not None and img.size[0] > 0 and img.size[1] > 0:
        W_t, H_t = int(img.size[0]), int(img.size[1])
        arr = np.array(img.pixels[:], dtype=np.float32).reshape(H_t, W_t, img.channels)
        lum = arr[:, :, :3].mean(axis=2)

        # Torlinien entlang Mittellinie (v = 0.5)
        mid_row = lum[H_t // 2, :]
        u_cols = np.where(mid_row > 0.45)[0]
        if len(u_cols) >= 2:
            # Aeusserste Torlinien links & rechts (nur aeussere Kante <8% bzw. >92%, nicht die 5m-Linie bei ~10.6%)
            left_cluster = u_cols[u_cols < W_t * 0.08]
            right_cluster = u_cols[u_cols > W_t * 0.92]
            if len(left_cluster) > 0 and len(right_cluster) > 0:
                u_away = (float(left_cluster.mean()) + 0.5) / float(W_t)
                u_home = (float(right_cluster.mean()) + 0.5) / float(W_t)
                u_mid = 0.5 * (u_away + u_home)
                u_span = abs(u_home - u_away)

        # Seitenlinien entlang Mittellinie (u = 0.5)
        mid_col = lum[:, W_t // 2]
        v_bot_cands = np.where(mid_col[: int(H_t * 0.20)] > 0.45)[0]
        v_top_cands = np.where(mid_col[int(H_t * 0.80) :] > 0.45)[0] + int(H_t * 0.80)
        if len(v_bot_cands) > 0 and len(v_top_cands) > 0:
            # Aeussere Kante der gruenen Begrenzung / weisse Seitenlinie (Pixel-Zentrum + 0.5)
            v_bot = (float(v_bot_cands[0]) + 0.5) / float(H_t)
            v_top = (float(v_top_cands[-1]) + 0.5) / float(H_t)
            v_mid = 0.5 * (v_bot + v_top)
            v_span = abs(v_top - v_bot)

    bx_span = bx_max - bx_min
    by_span = by_max - by_min
    bx_0 = bx_min + v_mid * bx_span
    by_0 = by_max - u_mid * by_span

    # Overturbo: lx in [-52.5, +52.5] -> Blender Y (by), ly in [-34.0, +34.0] -> Blender X (bx)
    sx_to_by = (u_span * by_span) / 105.0
    sy_to_bx = (v_span * bx_span) / 68.0
    sz_to_bz = 0.5 * (sx_to_by + sy_to_bx)

    # 4x4 affine Matrix: [bx, by, bz, 1]^T = M @ [lx, ly, z, 1]^T
    w2b = np.array([
        [0.0,      sy_to_bx, 0.0,      bx_0],
        [sx_to_by, 0.0,      0.0,      by_0],
        [0.0,      0.0,      sz_to_bz, z_ground],
        [0.0,      0.0,      0.0,      1.0],
    ], dtype=np.float64)

    # Goal_2 real mesh bounds (in Blender und rueckgerechnet in Overturbo-Meter)
    goal_info: Dict[str, Any] = {}
    b2w = np.linalg.inv(w2b)
    for gname in ("goal_2", "goal_2.001"):
        g_obj = bpy.data.objects.get(gname)
        if g_obj is None:
            continue
        gpts = np.array([list(g_obj.matrix_world @ v.co) for v in g_obj.data.vertices], dtype=np.float64)
        if gname == "goal_2":
            front = gpts[gpts[:, 1] > (gpts[:, 1].max() - 0.05)]
        else:
            front = gpts[gpts[:, 1] < (gpts[:, 1].min() + 0.05)]
        lp = front[(front[:, 0] > 0.3) & (front[:, 2] < 0.20)]
        rp = front[(front[:, 0] < -0.3) & (front[:, 2] < 0.20)]
        cb = front[(front[:, 2] > 0.20) & (np.abs(front[:, 0]) < 0.3)]
        if len(lp) and len(rp) and len(cb):
            lp_c = np.array([lp[:, 0].mean(), lp[:, 1].mean(), z_ground, 1.0])
            rp_c = np.array([rp[:, 0].mean(), rp[:, 1].mean(), z_ground, 1.0])
            cb_c = np.array([0.0, lp[:, 1].mean(), cb[:, 2].mean(), 1.0])
            lp_ot = (b2w @ lp_c)[:3]
            rp_ot = (b2w @ rp_c)[:3]
            cb_ot = (b2w @ cb_c)[:3]
            goal_info[gname] = {
                "blender_left_post": [round(float(v), 5) for v in lp_c[:3]],
                "blender_right_post": [round(float(v), 5) for v in rp_c[:3]],
                "blender_crossbar_z": round(float(cb[:, 2].mean()), 5),
                "blender_crossbar_top_z": round(float(cb[:, 2].max()), 5),
                "overturbo_left_post": [round(float(v), 4) for v in lp_ot],
                "overturbo_right_post": [round(float(v), 4) for v in rp_ot],
                "overturbo_crossbar_z": round(float(cb_ot[2]), 4),
                "width_m": round(float(lp_ot[1] - rp_ot[1]), 4),
                "height_m": round(float(cb_ot[2]), 4),
            }

    meta = {
        "field_blender_bbox": {
            "x": [round(bx_min, 6), round(bx_max, 6)],
            "y": [round(by_min, 6), round(by_max, 6)],
            "z_ground": round(z_ground, 6),
        },
        "pitch_origin_blender": [round(bx_0, 6), round(by_0, 6), round(z_ground, 6)],
        "scale_blender_per_meter": {
            "lx_to_by": round(sx_to_by, 8),
            "ly_to_bx": round(sy_to_bx, 8),
            "z_to_bz": round(sz_to_bz, 8),
        },
        "goal_meshes": goal_info,
    }
    return w2b, meta


def export_inside_blender(out_path: Path) -> None:
    import bpy
    import numpy as np

    # Alle LayerCollections nur im Speicher aktivieren (kein Save!),
    # damit versteckte/ausgeschlossene Collections (field, goals) reale matrix_world liefern.
    for lc in bpy.context.view_layer.layer_collection.children:
        lc.exclude = False
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()

    scn = bpy.context.scene
    res_w = int(scn.render.resolution_x)
    res_h = int(scn.render.resolution_y)
    pct = float(scn.render.resolution_percentage) / 100.0
    W = int(round(res_w * pct))
    H = int(round(res_h * pct))
    ax = float(scn.render.pixel_aspect_x)
    ay = float(scn.render.pixel_aspect_y)

    w2b, field_meta = _compute_world_to_blender()
    b2w = np.linalg.inv(w2b)

    # Pixel-Viewport-Matrix V: NDC [-1,1]x[-1,1] -> Screen Pixel [0..W]x[0..H] (Top-Left Origin)
    viewport = np.array([
        [0.5 * W,  0.0,     0.0, 0.5 * W],
        [0.0,     -0.5 * H, 0.0, 0.5 * H],
        [0.0,      0.0,     1.0, 0.0],
        [0.0,      0.0,     0.0, 1.0],
    ], dtype=np.float64)

    cameras_out: Dict[str, Any] = {}
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        if obj.type != "CAMERA" or obj.data is None:
            continue
        cd = obj.data
        view_id = CAMERA_TO_VIEW.get(obj.name, obj.name.lower())

        M_mv = np.array(obj.matrix_world.inverted(), dtype=np.float64)
        P_proj = np.array(
            obj.calc_matrix_camera(deps, x=W, y=H, scale_x=ax, scale_y=ay),
            dtype=np.float64,
        )
        mvp_world_to_clip = P_proj @ M_mv @ w2b

        # Aequivalente 3x4 Projektionsmatrix P_3x4: [sx*w, sy*w, w]^T = P_3x4 @ [lx, ly, z, 1]^T
        mvp_screen_4x4 = viewport @ mvp_world_to_clip
        P_3x4 = mvp_screen_4x4[[0, 1, 3], :]

        # K, R, t in CV-Konvention (Z_cam = -z_blender_cam)
        cam_flip = np.diag([1.0, 1.0, -1.0, 1.0])
        K_4x4 = viewport @ P_proj @ cam_flip
        K_3x3 = K_4x4[:3, :3].copy()
        K_3x3 = K_3x3 / K_3x3[2, 2]
        Rt_bl = (M_mv @ w2b)
        R_cv = cam_flip[:3, :3] @ Rt_bl[:3, :3]
        t_cv = cam_flip[:3, :3] @ Rt_bl[:3, 3]

        cameras_out[view_id] = {
            "view_id": view_id,
            "camera_name": obj.name,
            "type": str(cd.type),
            "resolution": [W, H],
            "pixel_aspect": [round(ax, 7), round(ay, 7)],
            "location": [round(float(v), 6) for v in obj.location],
            "rotation_euler_deg": [round(float(v * 57.29577951308232), 6) for v in obj.rotation_euler],
            "lens_mm": round(float(cd.lens), 6),
            "ortho_scale": round(float(cd.ortho_scale), 6),
            "sensor_width_mm": round(float(cd.sensor_width), 6),
            "sensor_height_mm": round(float(cd.sensor_height), 6),
            "sensor_fit": str(cd.sensor_fit),
            "shift_x": round(float(cd.shift_x), 6),
            "shift_y": round(float(cd.shift_y), 6),
            "clip_start": round(float(cd.clip_start), 6),
            "clip_end": round(float(cd.clip_end), 6),
            "world_to_blender": _mat_to_list(w2b),
            "blender_to_world": _mat_to_list(b2w),
            "modelview_matrix": _mat_to_list(M_mv),
            "projection_matrix": _mat_to_list(P_proj),
            "mvp_world_to_clip": _mat_to_list(mvp_world_to_clip),
            "P_3x4": _mat_to_list(P_3x4),
            "K": _mat_to_list(K_3x3),
            "R": _mat_to_list(R_cv),
            "t": [round(float(v), 10) for v in t_cv],
        }

    payload = {
        "schema_version": 1,
        "source_blend": "blender/field.blend",
        "coordinate_convention": {
            "overturbo_world": "lx in [-52.5, +52.5] (home goal=-52.5, away goal=+52.5), ly in [-34.0, +34.0] (+3.66=left post from front_view), z >= 0 (up)",
            "screen_origin": "top-left pixel (0, 0) to (W, H)",
            "projection_formula": "clip = mvp_world_to_clip @ [lx, ly, z, 1]; sx = (clip[0]/clip[3] + 1)*0.5*W; sy = (1 - clip[1]/clip[3])*0.5*H",
        },
        "field_geometry": field_meta,
        "cameras": cameras_out,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Exportiert nach {out_path} ({len(cameras_out)} Kameras: {list(cameras_out.keys())})")


def main() -> int:
    if "--" in sys.argv:
        raw_args = sys.argv[sys.argv.index("--") + 1 :]
    else:
        raw_args = sys.argv[1:]

    parser = argparse.ArgumentParser(description="Export Blender cameras from field.blend to config/cameras.json")
    parser.add_argument("--blend", type=Path, default=DEFAULT_BLEND)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--blender-exe", type=str, default=None)
    args = parser.parse_args(raw_args)

    try:
        import bpy  # noqa: F401
        in_blender = True
    except ImportError:
        in_blender = False

    if in_blender:
        export_inside_blender(args.out.resolve())
        return 0

    blender_exe = _find_blender_exe(args.blender_exe)
    cmd = [
        blender_exe,
        "--background",
        str(args.blend.resolve()),
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--out",
        str(args.out.resolve()),
    ]
    print(f"[RUN] {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
