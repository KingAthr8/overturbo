"""
engine/scripts/extract_head_uv_landmarks.py

Extrahiert die exakten 1024x1024-UV-Zielkoordinaten (SSOT) der anatomischen
3D-Gesichtsanker direkt aus dem Blender Base-Head-Mesh (`Player_01` in
`blender/player.blend`) inkl. der aktiven Shader-UV-Transformation in
`HRN_Master_MASK`.

Ausgaben:
  1. `config/engine/head_uv_landmarks.json` (SSOT fuer den elastischen Face-Warper)
  2. `scratch/uv_calibration/base_head_uv_wireframe_landmarks.png` (Visuelles Kontrollbild:
     3D-Relief + UV-Wireframe + beschriftete Ankerpunkte + Vergleich gegen bisherige `fuehrich.png`)

Aufruf:
  - Direkt ueber Projekt-.venv (startet Blender automatisch headless und zeichnet das Kontrollbild):
      C:\\overturbo\\.venv\\Scripts\\python.exe engine/scripts/extract_head_uv_landmarks.py
  - Oder direkt in Blender headless:
      blender blender/player.blend --background --factory-startup --python engine/scripts/extract_head_uv_landmarks.py
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_OUTPUT_JSON = ROOT_DIR / "config" / "engine" / "head_uv_landmarks.json"
DEFAULT_CALIB_DIR = ROOT_DIR / "scratch" / "uv_calibration"
DEFAULT_CONTROL_PNG = DEFAULT_CALIB_DIR / "base_head_uv_wireframe_landmarks.png"
DEFAULT_DUMP_NPZ = DEFAULT_CALIB_DIR / "player01_rest_uv_dump.npz"
DEFAULT_REFERENCE_FACE = ROOT_DIR / "leagues" / "bundesliga" / "vfb_stuttgart" / "assets" / "heads" / "fuehrich.png"

CANVAS_SIZE = 1024


# ---------------------------------------------------------------------------
# 1. Blender-Teil: 3D-Rest-Pose-Geometrie & Shader-UV-Transform auslesen
# ---------------------------------------------------------------------------

def _extract_from_blender_scene(
    dump_npz_path: Path,
    mesh_name: str = "Player_01",
    material_name: str = "HRN_Master_MASK",
) -> Dict[str, Any]:
    import bpy  # type: ignore[import]

    obj = bpy.data.objects.get(mesh_name)
    if obj is None:
        raise RuntimeError(f"Blender-Objekt '{mesh_name}' nicht in {bpy.data.filepath} gefunden.")
    me = obj.data
    mat = bpy.data.materials.get(material_name)
    if mat is None:
        raise RuntimeError(f"Material '{material_name}' nicht in {bpy.data.filepath} gefunden.")

    slot_indices = [i for i, s in enumerate(obj.material_slots) if s.material == mat]
    if not slot_indices:
        raise RuntimeError(f"Material '{material_name}' ist keinem Slot auf '{mesh_name}' zugewiesen.")
    slot_idx = slot_indices[0]

    uv_layer_obj = me.uv_layers.active
    if uv_layer_obj is None:
        raise RuntimeError(f"Kein aktiver UV-Layer auf '{mesh_name}' gefunden.")
    uv_layer_name = str(uv_layer_obj.name)
    uv_data = uv_layer_obj.data

    # Exakte Shader-UV-Transformation aus HRN_Master_MASK auslesen
    cu_in, cv_in = 0.4925, 0.38
    sx, sy, oy = 1.0, 1.0, 0.0
    cu_out, cv_out = 0.4925, 0.38

    if mat.node_tree:
        nodes = mat.node_tree.nodes
        cen_node = nodes.get("UV_Center_Offset")
        if cen_node and len(cen_node.inputs) > 1:
            v = cen_node.inputs[1].default_value
            cu_in, cv_in = float(v[0]), float(v[1])
        if nodes.get("face_scale_x"):
            sx = float(nodes["face_scale_x"].outputs[0].default_value)
        if nodes.get("face_scale_y"):
            sy = float(nodes["face_scale_y"].outputs[0].default_value)
        if nodes.get("face_offset_y"):
            oy = float(nodes["face_offset_y"].outputs[0].default_value)

        def _unlinked_const(node_name: str, fallback: float) -> float:
            n = nodes.get(node_name)
            if not n:
                return fallback
            for inp in n.inputs:
                if not inp.is_linked:
                    try:
                        return float(inp.default_value)
                    except Exception:
                        pass
            return fallback

        cu_out = _unlinked_const("u_tex", cu_in)
        cv_out = _unlinked_const("v_tex", cv_in)

    def uv_to_tex_px(u: float, v: float) -> Tuple[float, float]:
        u_tex = (u - cu_in) / sx + cu_out
        v_tex = ((v - cv_in) - oy) / sy + cv_out
        return u_tex * float(CANVAS_SIZE), (1.0 - v_tex) * float(CANVAS_SIZE)

    # Rest-Pose-Vertices (obj.data ohne Armature-Posenversatz -> exakte 3D-Symmetrie!)
    mat_w = obj.matrix_world
    mat_n = mat_w.to_3x3()

    vert_records: Dict[int, Tuple[float, ...]] = {}
    tris: List[Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]] = []

    for poly in me.polygons:
        if poly.material_index != slot_idx:
            continue
        loop_pts: List[Tuple[float, ...]] = []
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            co = mat_w @ me.vertices[vi].co
            no = (mat_n @ me.vertices[vi].normal).normalized()
            uv = uv_data[li].uv
            xpx, ypx = uv_to_tex_px(float(uv.x), float(uv.y))
            rec = (
                float(co.x),
                float(co.y),
                float(co.z),
                float(no.x),
                float(no.y),
                float(no.z),
                xpx,
                ypx,
                float(uv.x),
                float(uv.y),
            )
            loop_pts.append(rec)
            if vi not in vert_records:
                vert_records[vi] = rec
        for i in range(1, len(loop_pts) - 1):
            tris.append((loop_pts[0], loop_pts[i], loop_pts[i + 1]))

    verts_arr = np.array(list(vert_records.values()), dtype=np.float32)
    tris_arr = np.array(tris, dtype=np.float32)

    shader_meta = {
        "center_in": [round(cu_in, 6), round(cv_in, 6)],
        "scale_x": round(sx, 6),
        "scale_y": round(sy, 6),
        "offset_y": round(oy, 6),
        "center_out": [round(cu_out, 6), round(cv_out, 6)],
    }

    dump_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dump_npz_path,
        verts=verts_arr,
        tris=tris_arr,
        shader_meta_json=np.array(json.dumps(shader_meta)),
        mesh_name=np.array(mesh_name),
        material_name=np.array(material_name),
        uv_layer=np.array(uv_layer_name),
        blend_file=np.array(str(Path(bpy.data.filepath).name if bpy.data.filepath else "player.blend")),
    )
    print(f"[EXTRACT] 3D-Dump gespeichert: {dump_npz_path} ({len(verts_arr)} Verts, {len(tris_arr)} Tris)")
    return {
        "verts": verts_arr,
        "tris": tris_arr,
        "shader_meta": shader_meta,
        "mesh_name": mesh_name,
        "material_name": material_name,
        "uv_layer": uv_layer_name,
    }


# ---------------------------------------------------------------------------
# 2. 3D-Anatomie-Erkennung -> 1024x1024 UV-Ankerpunkte (SSOT)
# ---------------------------------------------------------------------------

def compute_landmarks_from_geometry(
    verts: np.ndarray,
    shader_meta: Dict[str, Any],
    mesh_name: str = "Player_01",
    material_name: str = "HRN_Master_MASK",
    uv_layer: str = "UV-Map",
    blend_file: str = "blender/player.blend",
) -> Dict[str, Any]:
    """
    Berechnet alle anatomischen Gesichtsanker deterministisch aus den 3D-Rest-Pose-Vertices
    `verts` (Spalten: x, y, z, nx, ny, nz, xpx, ypx, u, v).
    -X = Bildlinks (anatomisch rechts), +X = Bildrechts (anatomisch links),
    -Y = nach vorn Richtung Kamera, +Z = nach oben.
    """
    # Filter auf gueltigen vorderen Gesichts-UV-Bereich (schliesst Ausreisser am Rand aus)
    valid = verts[(verts[:, 6] >= 250.0) & (verts[:, 6] <= 780.0) & (verts[:, 7] >= 320.0) & (verts[:, 7] <= 920.0)]
    if len(valid) < 100:
        raise RuntimeError(f"Zu wenige gueltige Gesichts-Vertices im UV-Bereich: {len(valid)}")

    # 1. Nasenspitze: vorderster 3D-Vertex (minimales Y)
    nt_idx = int(np.argmin(valid[:, 1]))
    nose_tip_v = valid[nt_idx]
    xm, ym, zm = float(nose_tip_v[0]), float(nose_tip_v[1]), float(nose_tip_v[2])

    def _nearest_to_3d(target_x: float, target_z: float, subset: Optional[np.ndarray] = None) -> np.ndarray:
        arr = valid if subset is None else subset
        d2 = (arr[:, 0] - target_x) ** 2 + (arr[:, 2] - target_z) ** 2
        return arr[int(np.argmin(d2))]

    def _weighted_uv_at_3d(target_x: float, target_z: float, radius: float = 0.0045) -> Tuple[float, float]:
        d = np.hypot(valid[:, 0] - target_x, valid[:, 2] - target_z)
        near = valid[d <= radius]
        if len(near) == 0:
            v = _nearest_to_3d(target_x, target_z)
            return float(v[6]), float(v[7])
        w = 1.0 / np.maximum(d[d <= radius], 1e-4)
        return float(np.sum(near[:, 6] * w) / np.sum(w)), float(np.sum(near[:, 7] * w) / np.sum(w))

    # Hilfsfunktion fuer Mittellinien-Band |X - xm| < 0.005
    mid_band = valid[np.abs(valid[:, 0] - xm) <= 0.005]

    # 2. Nasenwurzel (nose_bridge / Nasion): zwischen den Augen ueber der Nasenspitze
    #    (dZ ~ +0.044..+0.052 m ueber Nasenspitze, wo die Stirn in den Nasenruecken uebergeht)
    bridge_band = mid_band[(mid_band[:, 2] >= zm + 0.042) & (mid_band[:, 2] <= zm + 0.052)]
    bridge_v = bridge_band[int(np.argmax(bridge_band[:, 1]))] if len(bridge_band) else _nearest_to_3d(xm, zm + 0.047)

    # 3. Nasenunterkante / Subnasale (nose_bottom): direkt unter dem Nasenloecher-Ueberhang
    #    wo nz maximal negativ (<-0.70) ins Philtrum uebergeht (dZ in [-0.019, -0.011])
    subnasale_band = mid_band[(mid_band[:, 2] >= zm - 0.019) & (mid_band[:, 2] <= zm - 0.011)]
    if len(subnasale_band):
        nose_bot_v = subnasale_band[int(np.argmin(subnasale_band[:, 5]))]  # steilstes -nz direkt unter Nasenspitze
    else:
        nose_bot_v = _nearest_to_3d(xm, zm - 0.015)

    # 4. Nasenfluegel (nose_wing_left / right): seitliche Nasenfluegel-Falte (max |nx| bei dZ in [-0.012, +0.002])
    wing_band = valid[(valid[:, 2] >= zm - 0.012) & (valid[:, 2] <= zm + 0.002)]
    wl_cand = wing_band[(wing_band[:, 0] < xm - 0.015) & (wing_band[:, 0] > xm - 0.036)]
    wr_cand = wing_band[(wing_band[:, 0] > xm + 0.015) & (wing_band[:, 0] < xm + 0.036)]
    wl_v = wl_cand[int(np.argmin(wl_cand[:, 3]))] if len(wl_cand) else _nearest_to_3d(xm - 0.026, zm - 0.006)
    wr_v = wr_cand[int(np.argmax(wr_cand[:, 3]))] if len(wr_cand) else _nearest_to_3d(xm + 0.026, zm - 0.006)

    # 5. Mundspalt (mouth_center): tiefste Einkerbung (max Y) zwischen Ober- & Unterlippe
    mouth_band = mid_band[(mid_band[:, 2] >= zm - 0.062) & (mid_band[:, 2] <= zm - 0.044)]
    mouth_ctr_v = mouth_band[int(np.argmax(mouth_band[:, 1]))] if len(mouth_band) else _nearest_to_3d(xm, zm - 0.053)
    z_mouth = float(mouth_ctr_v[2])

    # 6. Oberlippe (mouth_top) & Unterlippe (mouth_bottom): Vermilion-Kanten um den Mundspalt
    ul_band = mid_band[(mid_band[:, 2] > z_mouth + 0.005) & (mid_band[:, 2] <= z_mouth + 0.022)]
    # Oberlippen-Oberkante (Cupid's bow): vorderster Oberlippen-Kamm (min Y) + leicht nach oben zur Vermilion-Grenze
    ul_peak = ul_band[int(np.argmin(ul_band[:, 1]))] if len(ul_band) else _nearest_to_3d(xm, z_mouth + 0.011)
    # Vermilion-Rand liegt ~3 mm ueber dem Oberlippen-Peak
    mouth_top_uv = _weighted_uv_at_3d(xm, float(ul_peak[2]) + 0.003)

    ll_band = mid_band[(mid_band[:, 2] >= z_mouth - 0.020) & (mid_band[:, 2] < z_mouth - 0.006)]
    ll_peak = ll_band[int(np.argmin(ll_band[:, 1]))] if len(ll_band) else _nearest_to_3d(xm, z_mouth - 0.012)
    # Vermilion-Unterkante liegt ~3.5 mm unter dem Unterlippen-Peak
    mouth_bot_uv = _weighted_uv_at_3d(xm, float(ll_peak[2]) - 0.0035)

    # 7. Mundwinkel (mouth_left / right): seitliche Endpunkte der 3D-Lippenkontur auf Hoehe z_mouth
    #    Aus der 3D-Lippengeometrie: ~±0.039 m seitlich der Mittellinie
    mouth_half_w_3d = 0.0395
    ml_uv = _weighted_uv_at_3d(xm - mouth_half_w_3d, z_mouth)
    mr_uv = _weighted_uv_at_3d(xm + mouth_half_w_3d, z_mouth)

    # 8. Kinnspitze (chin_bottom): unterste nach vorn/unten abknickende Kinnkontur (nz ~ -0.60..-0.75)
    chin_band = mid_band[(mid_band[:, 2] <= z_mouth - 0.065) & (mid_band[:, 5] <= -0.45) & (mid_band[:, 5] >= -0.82)]
    if len(chin_band):
        chin_v = chin_band[int(np.argmin(chin_band[:, 2]))]
        chin_uv = (float(chin_v[6]), float(chin_v[7]))
    else:
        chin_uv = _weighted_uv_at_3d(xm, zm - 0.130)

    # 9. Augen (left/right center, inner, outer) aus 3D-Augenhoehlen auf Hoehe der Nasenwurzel
    z_eye = float(bridge_v[2]) - 0.002  # ~1.835..1.842 m (exakte Mitte der 3D-Orbitalmulde)
    eye_center_dx_3d = 0.0485  # 3D-Pupillenabstand vom Nasenruecken (ergibt ~162 px IPD auf 1024-UV)
    eye_inner_dx_3d = 0.0255   # Innerer Augenwinkel (MediaPipe 133 / 362)
    eye_outer_dx_3d = 0.0715   # Aeusserer Augenwinkel (MediaPipe 33 / 263)

    le_ctr_raw = _weighted_uv_at_3d(xm - eye_center_dx_3d, z_eye)
    re_ctr_raw = _weighted_uv_at_3d(xm + eye_center_dx_3d, z_eye)
    le_in_raw = _weighted_uv_at_3d(xm - eye_inner_dx_3d, z_eye - 0.0015)
    re_in_raw = _weighted_uv_at_3d(xm + eye_inner_dx_3d, z_eye - 0.0015)
    le_out_raw = _weighted_uv_at_3d(xm - eye_outer_dx_3d, z_eye + 0.0005)
    re_out_raw = _weighted_uv_at_3d(xm + eye_outer_dx_3d, z_eye + 0.0005)

    # 10. Optionale Stuetzpunkte: Augenbrauen-Mitte & Wangenknochen (symmetrisch)
    z_brow = z_eye + 0.0195
    brow_l_raw = _weighted_uv_at_3d(xm - eye_center_dx_3d, z_brow)
    brow_r_raw = _weighted_uv_at_3d(xm + eye_center_dx_3d, z_brow)

    z_cheek = zm + 0.011
    cheek_dx_3d = 0.068
    cheek_l_raw = _weighted_uv_at_3d(xm - cheek_dx_3d, z_cheek)
    cheek_r_raw = _weighted_uv_at_3d(xm + cheek_dx_3d, z_cheek)

    # Rohe gemessene Punkte sammeln
    raw_pts: Dict[str, Tuple[float, float]] = {
        "left_eye_center": le_ctr_raw,
        "left_eye_inner": le_in_raw,
        "left_eye_outer": le_out_raw,
        "right_eye_center": re_ctr_raw,
        "right_eye_inner": re_in_raw,
        "right_eye_outer": re_out_raw,
        "nose_bridge": (float(bridge_v[6]), float(bridge_v[7])),
        "nose_tip": (float(nose_tip_v[6]), float(nose_tip_v[7])),
        "nose_wing_left": (float(wl_v[6]), float(wl_v[7])),
        "nose_wing_right": (float(wr_v[6]), float(wr_v[7])),
        "nose_bottom": (float(nose_bot_v[6]), float(nose_bot_v[7])),
        "mouth_left": ml_uv,
        "mouth_right": mr_uv,
        "mouth_top": mouth_top_uv,
        "mouth_bottom": mouth_bot_uv,
        "mouth_center": (float(mouth_ctr_v[6]), float(mouth_ctr_v[7])),
        "chin_bottom": chin_uv,
        "eyebrow_left_mid": brow_l_raw,
        "eyebrow_right_mid": brow_r_raw,
        "cheek_left": cheek_l_raw,
        "cheek_right": cheek_r_raw,
    }

    # Symmetrie-Analyse der realen Mesh-UVs:
    # Die reale UV-Abwicklung von Player_01 hat ihre anatomische Mittellinie bei x ~ 519.5 px
    # (leicht rechts von 512.0 px). Wir bestimmen die exakte Symmetrieachse aus Nase/Mund/Augen
    # und symmetrisieren die linken/rechten Paare sanft, damit kein 2-3 px Mesh-Jitter entsteht.
    mid_keys = ["nose_bridge", "nose_tip", "nose_bottom", "mouth_top", "mouth_center", "mouth_bottom", "chin_bottom"]
    pair_keys = [
        ("left_eye_center", "right_eye_center"),
        ("left_eye_inner", "right_eye_inner"),
        ("left_eye_outer", "right_eye_outer"),
        ("nose_wing_left", "nose_wing_right"),
        ("mouth_left", "mouth_right"),
        ("eyebrow_left_mid", "eyebrow_right_mid"),
        ("cheek_left", "cheek_right"),
    ]

    axis_samples = [
        raw_pts["nose_tip"][0],
        raw_pts["nose_bottom"][0],
        raw_pts["mouth_center"][0],
        0.5 * (raw_pts["left_eye_center"][0] + raw_pts["right_eye_center"][0]),
        0.5 * (raw_pts["nose_wing_left"][0] + raw_pts["nose_wing_right"][0]),
        0.5 * (raw_pts["mouth_left"][0] + raw_pts["mouth_right"][0]),
    ]
    symmetry_axis_x = round(float(np.median(axis_samples)), 2)

    raw_max_x_asym = 0.0
    raw_max_y_asym = 0.0
    for lk, rk in pair_keys:
        lx, ly = raw_pts[lk]
        rx, ry = raw_pts[rk]
        raw_max_x_asym = max(raw_max_x_asym, abs(0.5 * (lx + rx) - symmetry_axis_x))
        raw_max_y_asym = max(raw_max_y_asym, abs(ly - ry))

    # Sauber symmetrisierte Zielkoordinaten (exakt auf der 3D-UV-Symmetrieachse des Meshes)
    landmarks: Dict[str, List[float]] = {}
    for mk in mid_keys:
        landmarks[mk] = [round(symmetry_axis_x, 2), round(raw_pts[mk][1], 2)]

    for lk, rk in pair_keys:
        lx, ly = raw_pts[lk]
        rx, ry = raw_pts[rk]
        half_span = 0.5 * (rx - lx)
        avg_y = 0.5 * (ly + ry)
        landmarks[lk] = [round(symmetry_axis_x - half_span, 2), round(avg_y, 2)]
        landmarks[rk] = [round(symmetry_axis_x + half_span, 2), round(avg_y, 2)]

    # Konsistenz: Augenmittelpunkte exakt mittig zwischen innerem & aeusserem Augenwinkel (keine Iris-Stauchung)
    for c_k, in_k, out_k in (
        ("left_eye_center", "left_eye_inner", "left_eye_outer"),
        ("right_eye_center", "right_eye_inner", "right_eye_outer"),
    ):
        landmarks[c_k] = [
            round(0.5 * (landmarks[in_k][0] + landmarks[out_k][0]), 2),
            round(0.5 * (landmarks[in_k][1] + landmarks[out_k][1]) - 1.5, 2),
        ]

    # Konsistenz: Nasenfluegel-Y leicht unterhalb Nasenspitze (Subnasale-Hoehe fuer MediaPipe 129/358)
    # In MediaPipe sitzen 129/358 am seitlichen Nasenfluegel-Ansatz ~45% zwischen nose_tip und nose_bottom.
    wing_y_ref = round(0.45 * landmarks["nose_tip"][1] + 0.55 * landmarks["nose_bottom"][1], 2)
    landmarks["nose_wing_left"][1] = wing_y_ref
    landmarks["nose_wing_right"][1] = wing_y_ref

    return {
        "schema_version": 1,
        "mesh_name": mesh_name,
        "blend_file": blend_file,
        "material_name": material_name,
        "uv_layer": uv_layer,
        "canvas_size": [CANVAS_SIZE, CANVAS_SIZE],
        "uv_flip_v": True,
        "shader_uv_transform": shader_meta,
        "symmetry": {
            "axis_x": symmetry_axis_x,
            "canvas_center_x": 512.0,
            "offset_from_512_px": round(symmetry_axis_x - 512.0, 2),
            "raw_mesh_max_pair_x_asym_px": round(raw_max_x_asym, 2),
            "raw_mesh_max_pair_y_asym_px": round(raw_max_y_asym, 2),
            "calibrated_max_pair_x_asym_px": 0.0,
            "calibrated_max_pair_y_asym_px": 0.0,
        },
        "landmarks": landmarks,
        "raw_measured_landmarks": {k: [round(v[0], 2), round(v[1], 2)] for k, v in raw_pts.items()},
    }


# ---------------------------------------------------------------------------
# 3. Visuelles Kontrollbild (UV-Wireframe + 3D-Relief + Fuehrich-Vergleich)
# ---------------------------------------------------------------------------

def render_uv_control_image(
    dump_npz_path: Path,
    landmarks_payload: Dict[str, Any],
    output_png_path: Path,
    reference_face_path: Optional[Path] = DEFAULT_REFERENCE_FACE,
) -> Path:
    import cv2

    d = np.load(dump_npz_path)
    verts = d["verts"]
    tris = d["tris"]

    H, W = CANVAS_SIZE, CANVAS_SIZE
    shade = np.zeros((H, W), dtype=np.float32)
    depth = np.zeros((H, W), dtype=np.float32)
    mask = np.zeros((H, W), dtype=np.uint8)
    wire = np.zeros((H, W, 3), dtype=np.uint8)

    light = np.array([0.15, -0.82, 0.55], dtype=np.float32)
    light /= np.linalg.norm(light)
    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())

    for tri in tris:
        pts = tri[:, 6:8]
        if np.any(pts < -60.0) or np.any(pts > CANVAS_SIZE + 60.0):
            continue
        ip = np.round(pts).astype(np.int32)
        n = tri[:, 3:6].mean(axis=0)
        n_len = float(np.linalg.norm(n))
        if n_len > 1e-6:
            n = n / n_len
        lit = float(np.clip(np.dot(n, light), 0.0, 1.0))
        dep = float((y_max - float(tri[:, 1].mean())) / max(1e-6, y_max - y_min))
        cv2.fillConvexPoly(shade, ip, lit)
        cv2.fillConvexPoly(depth, ip, dep)
        cv2.fillConvexPoly(mask, ip, 255)
        cv2.polylines(wire, [ip], True, (0, 215, 255), 1, cv2.LINE_AA)

    relief = np.clip((shade * 0.72 + depth * 0.28) * 255.0, 0, 255).astype(np.uint8)
    panel_left = cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR)
    panel_left[mask == 0] = (26, 28, 34)
    panel_left = cv2.addWeighted(panel_left, 0.85, wire, 0.28, 0)

    # Panel Rechts: Bisherige fuehrich.png + UV-Wireframe
    if reference_face_path and reference_face_path.is_file():
        ref_raw = cv2.imread(str(reference_face_path), cv2.IMREAD_UNCHANGED)
        if ref_raw is not None:
            if ref_raw.shape[2] == 4:
                alpha = ref_raw[:, :, 3:4].astype(np.float32) / 255.0
                bg = np.full((H, W, 3), (38, 40, 46), dtype=np.float32)
                ref_bgr = np.clip(ref_raw[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
            else:
                ref_bgr = ref_raw[:, :, :3]
            if ref_bgr.shape[:2] != (H, W):
                ref_bgr = cv2.resize(ref_bgr, (W, H), interpolation=cv2.INTER_CUBIC)
            panel_right = cv2.addWeighted(ref_bgr, 0.84, wire, 0.28, 0)
        else:
            panel_right = panel_left.copy()
    else:
        panel_right = panel_left.copy()

    sym_x = float(landmarks_payload["symmetry"]["axis_x"])
    lms = landmarks_payload["landmarks"]

    for panel, title in (
        (panel_left, f"3D BASE-HEAD RELIEF + UV SSOT (axis_x={sym_x:.1f})"),
        (panel_right, "OLD FUEHRICH.PNG vs. 3D UV TARGETS (GREEN)"),
    ):
        # Symmetrielinie & Canvas-Mitte 512
        cv2.line(panel, (512, 0), (512, H), (90, 90, 120), 1, cv2.LINE_AA)
        cv2.line(panel, (int(round(sym_x)), 0), (int(round(sym_x)), H), (0, 255, 140), 1, cv2.LINE_AA)

        # Ankerpunkte einzeichnen
        for name, (lx, ly) in lms.items():
            ix, iy = int(round(lx)), int(round(ly))
            if "eye" in name:
                col = (255, 220, 60)
            elif "nose" in name:
                col = (60, 255, 110)
            elif "mouth" in name:
                col = (80, 140, 255)
            elif "chin" in name:
                col = (255, 120, 220)
            else:
                col = (180, 180, 200)
            cv2.circle(panel, (ix, iy), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(panel, (ix, iy), 4, col, -1, cv2.LINE_AA)

        # Wichtige Kernlabels ueberlappungsfrei an den Raendern mit Fuehrungslinien platzieren
        callouts = [
            ("eyebrow_left_mid", (70, 495)),
            ("left_eye_center", (70, 548)),
            ("cheek_left", (70, 610)),
            ("nose_wing_left", (70, 655)),
            ("mouth_left", (70, 725)),
            ("nose_bridge", (720, 515)),
            ("right_eye_center", (720, 560)),
            ("nose_tip", (720, 622)),
            ("nose_bottom", (720, 662)),
            ("mouth_top", (720, 698)),
            ("mouth_center", (720, 732)),
            ("mouth_bottom", (720, 766)),
            ("chin_bottom", (720, 848)),
        ]
        for k, (tx, ty) in callouts:
            if k not in lms:
                continue
            ix, iy = int(round(lms[k][0])), int(round(lms[k][1]))
            line_end_x = tx + 215 if tx < 500 else tx - 8
            cv2.line(panel, (ix, iy), (line_end_x, ty - 4), (170, 175, 190), 1, cv2.LINE_AA)
            txt = f"{k} ({lms[k][0]:.0f},{lms[k][1]:.0f})"
            cv2.putText(panel, txt, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(panel, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 248, 255), 1, cv2.LINE_AA)

        cv2.rectangle(panel, (0, 0), (W, 42), (18, 20, 26), -1)
        cv2.putText(panel, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 245, 245), 2, cv2.LINE_AA)

    combined = np.hstack([panel_left, panel_right])
    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png_path), combined)
    print(f"[EXTRACT] Kontrollbild exportiert: {output_png_path}")
    return output_png_path


# ---------------------------------------------------------------------------
# 4. CLI-Einstiegspunkt (funktioniert in Blender UND direkt aus .venv!)
# ---------------------------------------------------------------------------

def _running_inside_blender() -> bool:
    try:
        import bpy  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    # Blender uebergibt eigene Args vor '--'
    argv = sys.argv[1:]
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]

    import argparse
    parser = argparse.ArgumentParser(description="Extrahiert Base-Head UV-Landmarks SSOT aus blender/player.blend")
    parser.add_argument("--blend", type=str, default=str(ROOT_DIR / "blender" / "player.blend"))
    parser.add_argument("--output-json", type=str, default=str(DEFAULT_OUTPUT_JSON))
    parser.add_argument("--control-png", type=str, default=str(DEFAULT_CONTROL_PNG))
    parser.add_argument("--dump-npz", type=str, default=str(DEFAULT_DUMP_NPZ))
    parser.add_argument("--ref-face", type=str, default=str(DEFAULT_REFERENCE_FACE))
    parser.add_argument("--from-dump", action="store_true", help="Nutzt vorhandenen NPZ-Dump ohne Blender-Start")
    args = parser.parse_args(argv)

    out_json = Path(args.output_json)
    out_png = Path(args.control_png)
    dump_npz = Path(args.dump_npz)
    ref_face = Path(args.ref_face) if args.ref_face else None

    if _running_inside_blender():
        extracted = _extract_from_blender_scene(dump_npz)
        payload = compute_landmarks_from_geometry(
            verts=extracted["verts"],
            shader_meta=extracted["shader_meta"],
            mesh_name=extracted["mesh_name"],
            material_name=extracted["material_name"],
            uv_layer=extracted["uv_layer"],
            blend_file="blender/player.blend",
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EXTRACT] SSOT geschrieben: {out_json}")
        try:
            render_uv_control_image(dump_npz, payload, out_png, ref_face)
        except Exception as e:
            print(f"[EXTRACT][INFO] Kontrollbild-Overlay in Blender uebersprungen ({e}); bitte via .venv mit --from-dump erzeugen.")
        return

    # Ausserhalb Blenders (.venv): ggf. Blender headless starten fuer den Dump
    if not args.from_dump or not dump_npz.is_file():
        from config.path_resolver import load_paths_config
        paths = load_paths_config(ROOT_DIR / "config" / "paths_config.json")
        blender_exe = str(paths["blender_exe"])
        cmd = [
            blender_exe,
            str(args.blend),
            "--background",
            "--factory-startup",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--output-json",
            str(out_json),
            "--control-png",
            str(out_png),
            "--dump-npz",
            str(dump_npz),
            "--ref-face",
            str(ref_face) if ref_face else "",
        ]
        print(f"[EXTRACT] Starte Blender headless: {' '.join(cmd[:5])} ...")
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"Blender-Extraktion fehlgeschlagen:\n{res.stdout}\n{res.stderr}")
        for line in res.stdout.splitlines():
            if "[EXTRACT]" in line:
                print(line)

    # Aus Dump SSOT-JSON (falls nicht schon frisch) & Kontrollbild erzeugen
    d = np.load(dump_npz)
    payload = compute_landmarks_from_geometry(
        verts=d["verts"],
        shader_meta=json.loads(str(d["shader_meta_json"])),
        mesh_name=str(d["mesh_name"]),
        material_name=str(d["material_name"]),
        uv_layer=str(d["uv_layer"]),
        blend_file="blender/player.blend",
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EXTRACT] SSOT verifiziert & geschrieben: {out_json}")
    render_uv_control_image(dump_npz, payload, out_png, ref_face)


if __name__ == "__main__":
    main()
