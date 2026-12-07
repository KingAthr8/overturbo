"""
engine/blender_core/face_uv_warper.py

Paket L1: Elastischer 2-Stufen-Landmark-Warp auf die exakte Blender Base-Head-UV-Map (SSOT).

Architektur:
  1. Laedt die kalibrierten 1024x1024-UV-Zielkoordinaten aus `config/engine/head_uv_landmarks.json`
     (extrahiert direkt aus `Player_01` + `HRN_Master_MASK` in `blender/player.blend`).
  2. Erkennt 468/478 Gesichts-Landmarks via MediaPipe (`FaceLandmarker` Tasks API in MediaPipe 1.x
     oder `mp.solutions.face_mesh` Legacy-Fallback) mit sauberem Fallback auf MTCNN-5-Punkt.
  3. Stufe 1 (Globale Similarity-Ausrichtung): isotrope Skalierung + Rotation + Translation
     anhand starrer Schaedel-Anker (Augen + Nasenwurzel), damit Kopfform, Stirn & Haare
     natuerlich proportioniert bleiben.
  4. Stufe 2 (Lokaler Thin-Plate-Spline RBF-Warp via `scipy.interpolate.RBFInterpolator` + `cv2.remap`):
     - Zieht Augen, Nasenruecken, Nasenspitze, Nasenfluegel, Subnasale, Mund & Kinn praezise
       (< 1.5 px) auf die 3D-UV-Zielkoordinaten.
     - Aeusserer Zero-Displacement-Ankerring (Canvas-Raender + aeusseres Gesichts-Oval) laesst das
       Verschiebungsfeld ausserhalb des Gesichts glatt auf 0 abklingen (kein Haar-/Nacken-Verzug).
     - Blitzschnelle Berechnung auf 256x256-Gitter + bikubisches Upscaling auf 1024x1024 (< 0.15 s).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover - Blender bundled Python may not include cv2
    cv2 = None  # type: ignore[assignment]
import numpy as np
try:
    from scipy.interpolate import RBFInterpolator
except ImportError:  # pragma: no cover - Blender bundled Python may not include scipy
    RBFInterpolator = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_LANDMARKS_JSON = ROOT_DIR / "config" / "engine" / "head_uv_landmarks.json"
DEFAULT_MEDIAPIPE_MODEL = ROOT_DIR / "assets" / "models" / "face_landmarker.task"

# Pflicht-Anker, die im SSOT JSON vorhanden sein muessen
REQUIRED_SSOT_LANDMARKS: Tuple[str, ...] = (
    "left_eye_center",
    "left_eye_inner",
    "left_eye_outer",
    "right_eye_center",
    "right_eye_inner",
    "right_eye_outer",
    "nose_bridge",
    "nose_tip",
    "nose_wing_left",
    "nose_wing_right",
    "nose_bottom",
    "mouth_left",
    "mouth_right",
    "mouth_top",
    "mouth_bottom",
    "mouth_center",
    "chin_bottom",
)

# 17 hochpraezise Kern-Anker fuer den lokalen TPS-Warp (1:1 anatomische Entsprechung ohne Brauen-/Wangen-Pinching)
CORE_WARP_ANCHORS: Tuple[str, ...] = REQUIRED_SSOT_LANDMARKS

# Starre Schaedel-Anker fuer Stufe 1 (globale Similarity-Ausrichtung)
STAGE1_ANCHOR_WEIGHTS: Dict[str, float] = {
    "left_eye_center": 2.0,
    "right_eye_center": 2.0,
    "left_eye_outer": 1.2,
    "right_eye_outer": 1.2,
    "left_eye_inner": 1.0,
    "right_eye_inner": 1.0,
    "nose_bridge": 1.8,
}

# Singleton-Cache fuer den MediaPipe FaceLandmarker (schneller Batch-Betrieb)
_MEDIAPIPE_LANDMARKER_CACHE: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# 1. SSOT laden
# ---------------------------------------------------------------------------

def load_head_uv_landmarks(json_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Laedt die kalibrierte Base-Head UV-Landmark-SSOT JSON."""
    p = Path(json_path) if json_path is not None else DEFAULT_LANDMARKS_JSON
    if not p.is_file():
        raise FileNotFoundError(
            f"Head-UV-Landmark-SSOT nicht gefunden: {p}. "
            "Bitte `engine/scripts/extract_head_uv_landmarks.py` ausfuehren."
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    lms = data.get("landmarks") or {}
    missing = [k for k in REQUIRED_SSOT_LANDMARKS if k not in lms]
    if missing:
        raise ValueError(f"Unvollstaendige Head-UV-Landmark-SSOT ({p}): fehlende Anker {missing}")
    return data


# ---------------------------------------------------------------------------
# 2. Landmark-Erkennung (MediaPipe 468/478 primaer + MTCNN Fallback)
# ---------------------------------------------------------------------------

def _extract_named_landmarks_from_mp(lm_seq: Sequence[Any], img_w: int, img_h: int) -> Dict[str, Tuple[float, float]]:
    """
    Mappt MediaPipe 468/478-Punkte auf die kanonischen SSOT-Ankernamen (Bildkoordinaten:
    `left_*` = Bildlinks / Subjekt-Rechts, `right_*` = Bildrechts / Subjekt-Links).
    """
    def _pt(idx: int) -> Tuple[float, float]:
        p = lm_seq[idx]
        return float(p.x) * float(img_w), float(p.y) * float(img_h)

    def _mid(i1: int, i2: int) -> Tuple[float, float]:
        x1, y1 = _pt(i1)
        x2, y2 = _pt(i2)
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    le_out = _pt(33)
    le_in = _pt(133)
    le_lid_mid = _mid(159, 145)
    # Blickrichtungs-unabhaengige Augenmitte (X mittig zwischen Winkeln, Y mittig zwischen Lidern)
    le_ctr = (0.5 * (le_out[0] + le_in[0]), le_lid_mid[1])

    re_in = _pt(362)
    re_out = _pt(263)
    re_lid_mid = _mid(386, 374)
    re_ctr = (0.5 * (re_in[0] + re_out[0]), re_lid_mid[1])

    # Nasenspitze: Pronasale (4) mit leichtem Gewicht auf untere Spitze (1) fuer exakte 3D-Peak-Deckung
    p4 = _pt(4)
    p1 = _pt(1)
    nose_tip = (0.75 * p4[0] + 0.25 * p1[0], 0.75 * p4[1] + 0.25 * p1[1])

    return {
        "left_eye_outer": le_out,
        "left_eye_inner": le_in,
        "left_eye_center": le_ctr,
        "right_eye_inner": re_in,
        "right_eye_outer": re_out,
        "right_eye_center": re_ctr,
        "nose_bridge": _pt(168),
        "nose_tip": nose_tip,
        "nose_wing_left": _pt(129),
        "nose_wing_right": _pt(358),
        "nose_bottom": _pt(2),
        "mouth_left": _pt(61),
        "mouth_right": _pt(291),
        "mouth_top": _pt(0),
        "mouth_bottom": _pt(17),
        "mouth_center": _mid(13, 14),
        "chin_bottom": _pt(152),
        "eyebrow_left_mid": _mid(105, 66),
        "eyebrow_right_mid": _mid(334, 296),
    }


def _detect_with_mediapipe(
    img_rgb: np.ndarray,
    model_path: Optional[Path | str] = None,
    min_confidence: float = 0.35,
) -> Optional[Dict[str, Tuple[float, float]]]:
    """Erkennt 468/478 Landmarks via MediaPipe Tasks API (1.x) oder Legacy FaceMesh."""
    try:
        import mediapipe as mp
    except ImportError:
        return None

    img_h, img_w = img_rgb.shape[:2]
    rgb_c = np.ascontiguousarray(img_rgb[:, :, :3], dtype=np.uint8)
    eff_conf = max(0.05, min(0.95, float(min_confidence)))

    # Pfad A: Moderne MediaPipe Tasks API (mediapipe >= 0.10 / 1.x)
    if hasattr(mp, "tasks"):
        eff_model = Path(model_path) if model_path is not None else DEFAULT_MEDIAPIPE_MODEL
        if not eff_model.is_file():
            warn_key = f"missing_model:{eff_model}"
            if warn_key not in _MEDIAPIPE_LANDMARKER_CACHE:
                _MEDIAPIPE_LANDMARKER_CACHE[warn_key] = True
                print(
                    f"   [WARPER][WARN] MediaPipe-Modell fehlt: {eff_model} — "
                    "Fallback auf MTCNN (nur 7 Anker statt 17 MediaPipe-Anker). "
                    "Modell-URL: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
                )
        else:
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision

                model_resolved = str(eff_model.resolve())
                cache_key = f"{model_resolved}|conf={eff_conf:.3f}"
                landmarker = _MEDIAPIPE_LANDMARKER_CACHE.get(cache_key)
                if landmarker is None:
                    opts = vision.FaceLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=model_resolved),
                        num_faces=1,
                        min_face_detection_confidence=eff_conf,
                        min_face_presence_confidence=eff_conf,
                    )
                    landmarker = vision.FaceLandmarker.create_from_options(opts)
                    _MEDIAPIPE_LANDMARKER_CACHE[cache_key] = landmarker

                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_c)
                res = landmarker.detect(mp_img)
                if res and res.face_landmarks:
                    return _extract_named_landmarks_from_mp(res.face_landmarks[0], img_w, img_h)

                # Stylized-3D-Haertung: falls glattes Shading die Erkennung erschwert,
                # einmalig mit lokalem CLAHE-Kontrast-Boost auf dem L-Kanal erneut versuchen
                if cv2 is not None and eff_conf <= 0.35:
                    lab = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2LAB)
                    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
                    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                    boosted = np.ascontiguousarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), dtype=np.uint8)
                    res_boost = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=boosted))
                    if res_boost and res_boost.face_landmarks:
                        return _extract_named_landmarks_from_mp(res_boost.face_landmarks[0], img_w, img_h)
            except Exception as e:
                print(f"   [WARPER][WARN] MediaPipe Tasks FaceLandmarker fehlgeschlagen ({e})")

    # Pfad B: Legacy mp.solutions.face_mesh (falls in aelterer Umgebung installiert)
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        try:
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=eff_conf,
            ) as fm:
                res = fm.process(rgb_c)
                if res and res.multi_face_landmarks:
                    return _extract_named_landmarks_from_mp(
                        res.multi_face_landmarks[0].landmark, img_w, img_h
                    )
        except Exception as e:
            print(f"   [WARPER][WARN] MediaPipe Legacy FaceMesh fehlgeschlagen ({e})")

    return None


def extract_mtcnn_fallback_landmarks(mtcnn_face_info: Optional[Dict[str, Any]]) -> Optional[Dict[str, Tuple[float, float]]]:
    """Konvertiert MTCNN 5-Punkt-Keypoints in das kanonische Anker-Dictionary."""
    if not mtcnn_face_info:
        return None
    kp = mtcnn_face_info.get("keypoints") or {}
    if not kp:
        return None

    out: Dict[str, Tuple[float, float]] = {}
    mapping = {
        "left_eye": "left_eye_center",
        "right_eye": "right_eye_center",
        "nose": "nose_tip",
        "mouth_left": "mouth_left",
        "mouth_right": "mouth_right",
    }
    for src_k, dst_k in mapping.items():
        pt = kp.get(src_k)
        if pt is not None and len(pt) >= 2:
            x, y = float(pt[0]), float(pt[1])
            if x > 0.0 or y > 0.0:
                out[dst_k] = (x, y)

    if "left_eye_center" in out and "right_eye_center" in out:
        lx, ly = out["left_eye_center"]
        rx, ry = out["right_eye_center"]
        out["nose_bridge"] = (0.5 * (lx + rx), 0.5 * (ly + ry))
    if "mouth_left" in out and "mouth_right" in out:
        mlx, mly = out["mouth_left"]
        mrx, mry = out["mouth_right"]
        out["mouth_center"] = (0.5 * (mlx + mrx), 0.5 * (mly + mry))

    return out if len(out) >= 2 else None


def detect_face_landmarks(
    img_rgb: np.ndarray,
    mtcnn_face_info: Optional[Dict[str, Any]] = None,
    model_path: Optional[Path | str] = None,
    min_confidence: float = 0.35,
) -> Tuple[Optional[Dict[str, Tuple[float, float]]], str]:
    """
    Erkennt Gesichts-Landmarks mit MediaPipe (primaer) und MTCNN-5-Punkt als sauberem Fallback.
    Gibt `(landmarks_dict, source_tag)` zurueck (`'mediapipe'`, `'mtcnn_fallback'` oder `'none'`).
    """
    mp_lms = _detect_with_mediapipe(img_rgb, model_path=model_path, min_confidence=min_confidence)
    if mp_lms:
        return mp_lms, "mediapipe"

    fb_lms = extract_mtcnn_fallback_landmarks(mtcnn_face_info)
    if fb_lms:
        return fb_lms, "mtcnn_fallback"

    return None, "none"


# ---------------------------------------------------------------------------
# 3. Stufe 1: Globale Similarity-Ausrichtung (Umeyama / Procrustes)
# ---------------------------------------------------------------------------

def compute_weighted_similarity_matrix(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Berechnet die gewichtete 2D-Aehnlichkeitstransformation (Umeyama / Procrustes):
    s * R * x + t (isotrope Skalierung, Rotation, Translation — keine Scherung).
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if weights is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    w_norm = w / max(1e-9, w_sum)

    src_c = np.sum(src * w_norm[:, None], axis=0)
    dst_c = np.sum(dst * w_norm[:, None], axis=0)

    src_d = src - src_c
    dst_d = dst - dst_c

    H = (src_d * w_norm[:, None]).T @ dst_d
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[1, :] *= -1.0
        R = Vt.T @ U.T

    var_src = float(np.sum(w_norm * np.sum(src_d ** 2, axis=1)))
    scale = float(S[0] + S[1]) / max(1e-6, var_src)

    t = dst_c - scale * (R @ src_c)
    M = np.zeros((2, 3), dtype=np.float32)
    M[:2, :2] = (scale * R).astype(np.float32)
    M[:2, 2] = t.astype(np.float32)
    return M


def _transform_landmarks_affine(
    landmarks: Dict[str, Tuple[float, float]],
    M: np.ndarray,
) -> Dict[str, Tuple[float, float]]:
    out: Dict[str, Tuple[float, float]] = {}
    A = M[:2, :2].astype(np.float64)
    t = M[:2, 2].astype(np.float64)
    for k, (x, y) in landmarks.items():
        p = A @ np.array([float(x), float(y)], dtype=np.float64) + t
        out[k] = (float(p[0]), float(p[1]))
    return out


# ---------------------------------------------------------------------------
# 4. Stufe 2: Lokaler Thin-Plate-Spline RBF-Warp mit Zero-Displacement-Ring
# ---------------------------------------------------------------------------

def build_outer_zero_ring(
    canvas_w: int = 1024,
    canvas_h: int = 1024,
    axis_x: float = 520.0,
    face_cy: float = 630.0,
    oval_rx: float = 310.0,
    oval_ry: float = 340.0,
) -> np.ndarray:
    """
    Erzeugt einen aeusseren Zero-Displacement-Ankerring:
      1. Gleichmaessig verteilte Punkte entlang aller 4 Canvas-Raender
      2. Elliptischer Sicherheitsring deutlich ausserhalb des Gesichtsovals
         (Haare, Ohren, Stirn-Oberkante & Nacken bleiben verzerrungsfrei!)
    """
    pts: List[Tuple[float, float]] = []

    # 1. Canvas-Raender (alle 128 px inkl. Ecken)
    xs = np.linspace(0.0, float(canvas_w - 1), 9)
    ys = np.linspace(0.0, float(canvas_h - 1), 9)
    for x in xs:
        pts.append((float(x), 0.0))
        pts.append((float(x), float(canvas_h - 1)))
    for y in ys[1:-1]:
        pts.append((0.0, float(y)))
        pts.append((float(canvas_w - 1), float(y)))

    # 2. Aeusserer Gesichts-Sicherheitsring (20 Punkte)
    for idx in range(20):
        ang = 2.0 * math.pi * float(idx) / 20.0
        px = axis_x + oval_rx * math.cos(ang)
        py = face_cy + oval_ry * math.sin(ang)
        if 20.0 < px < (canvas_w - 20.0) and 20.0 < py < (canvas_h - 20.0):
            pts.append((float(px), float(py)))

    return np.array(pts, dtype=np.float64)


def apply_tps_warp_from_landmarks(
    stage1_rgb: np.ndarray,
    src_landmarks: Dict[str, Tuple[float, float]],
    dst_landmarks: Dict[str, Sequence[float]],
    anchor_keys: Optional[Iterable[str]] = None,
    axis_x: float = 520.0,
    max_displacement_px: float = 85.0,
    smoothing: float = 0.5,
    grid_size: int = 256,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Wendet den lokalen Thin-Plate-Spline-Warp (`RBFInterpolator` + `cv2.remap`) auf das bereits
    global ausgerichtete `stage1_rgb` an.

    Fuer `cv2.remap` wird das inverse Verschiebungsfeld `f(dst) = src - dst` gefittet, sodass
    Pixel von `src_landmarks[k]` exakt an `dst_landmarks[k]` im Zielbild landen.
    """
    t0 = time.perf_counter()
    h, w = stage1_rgb.shape[:2]
    keys = list(anchor_keys) if anchor_keys is not None else list(CORE_WARP_ANCHORS)

    active_keys: List[str] = []
    dst_list: List[Tuple[float, float]] = []
    delta_list: List[Tuple[float, float]] = []
    raw_disps: Dict[str, float] = {}
    clamped_count = 0

    for k in keys:
        if k not in src_landmarks or k not in dst_landmarks:
            continue
        sx, sy = float(src_landmarks[k][0]), float(src_landmarks[k][1])
        dx_t, dy_t = float(dst_landmarks[k][0]), float(dst_landmarks[k][1])
        # Inverse Verschiebung fuer cv2.remap: map(dst) = dst + (src - dst) = src
        vx = sx - dx_t
        vy = sy - dy_t
        mag = math.hypot(vx, vy)
        raw_disps[k] = round(mag, 2)
        if mag > max_displacement_px and mag > 1e-6:
            scale = max_displacement_px / mag
            vx *= scale
            vy *= scale
            clamped_count += 1
        active_keys.append(k)
        dst_list.append((dx_t, dy_t))
        delta_list.append((vx, vy))

    if len(active_keys) < 3:
        return stage1_rgb.copy(), {
            "tps_applied": False,
            "active_anchors": len(active_keys),
            "reason": "too_few_anchors",
        }

    # Aeusseren Zero-Displacement-Ankerring hinzufuegen (nur Punkte, die >= 75 px von allen Gesichts-Ankern entfernt sind)
    ring_all = build_outer_zero_ring(canvas_w=w, canvas_h=h, axis_x=axis_x)
    face_arr = np.array(dst_list, dtype=np.float64)
    ring_filtered: List[np.ndarray] = []
    for rp in ring_all:
        min_d = float(np.min(np.linalg.norm(face_arr - rp[None, :], axis=1)))
        if min_d >= 75.0:
            ring_filtered.append(rp)
    ring_arr = np.array(ring_filtered, dtype=np.float64) if ring_filtered else np.zeros((0, 2), dtype=np.float64)

    ctrl_pts = np.vstack([face_arr, ring_arr]) if len(ring_arr) else face_arr
    ctrl_deltas = (
        np.vstack([np.array(delta_list, dtype=np.float64), np.zeros((len(ring_arr), 2), dtype=np.float64)])
        if len(ring_arr)
        else np.array(delta_list, dtype=np.float64)
    )

    # TPS-Interpolator fitten (kernel='thin_plate_spline')
    rbf = RBFInterpolator(ctrl_pts, ctrl_deltas, kernel="thin_plate_spline", smoothing=float(smoothing))

    # Gitter-Evaluation auf reduziertem Raster (256x256) + bikubisches Upscaling auf (w, h)
    gw = max(64, min(int(grid_size), w))
    gh = max(64, min(int(grid_size), h))
    gx = np.linspace(0.0, float(w - 1), gw, dtype=np.float64)
    gy = np.linspace(0.0, float(h - 1), gh, dtype=np.float64)
    mesh_x, mesh_y = np.meshgrid(gx, gy)
    query_pts = np.column_stack([mesh_x.ravel(), mesh_y.ravel()])

    pred_deltas = rbf(query_pts)
    dx_low = pred_deltas[:, 0].reshape(gh, gw).astype(np.float32)
    dy_low = pred_deltas[:, 1].reshape(gh, gw).astype(np.float32)

    if (gw, gh) != (w, h):
        dx_full = cv2.resize(dx_low, (w, h), interpolation=cv2.INTER_CUBIC)
        dy_full = cv2.resize(dy_low, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        dx_full = dx_low
        dy_full = dy_low

    # Sanftes Sicherheits-Clamping des gesamten Feldes gegen Ueberschwinger
    field_cap = float(max_displacement_px) * 1.15
    dx_full = np.clip(dx_full, -field_cap, field_cap)
    dy_full = np.clip(dy_full, -field_cap, field_cap)

    base_x, base_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    map_x = base_x + dx_full
    map_y = base_y + dy_full

    warped_rgb = cv2.remap(
        stage1_rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Restfehler an den Gesichts-Ankern + Rand-Stabilitaet auswerten
    eval_face = rbf(face_arr)
    target_deltas = np.array(delta_list, dtype=np.float64)
    anchor_residuals = np.linalg.norm(eval_face - target_deltas, axis=1)
    border_disp_max = float(
        max(
            np.max(np.abs(dx_full[0, :])),
            np.max(np.abs(dx_full[-1, :])),
            np.max(np.abs(dy_full[:, 0])),
            np.max(np.abs(dy_full[:, -1])),
        )
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    diag = {
        "tps_applied": True,
        "active_anchors": len(active_keys),
        "ring_anchors": int(len(ring_arr)),
        "clamped_anchors": clamped_count,
        "max_input_displacement_px": round(max(raw_disps.values()) if raw_disps else 0.0, 2),
        "max_anchor_residual_px": round(float(np.max(anchor_residuals)), 3),
        "mean_anchor_residual_px": round(float(np.mean(anchor_residuals)), 3),
        "border_max_disp_px": round(border_disp_max, 3),
        "elapsed_ms": round(elapsed_ms, 1),
        "per_anchor_displacement_px": raw_disps,
    }
    return warped_rgb, diag


# ---------------------------------------------------------------------------
# 5. Oeffentliche 2-Stufen-Hauptfunktion fuer team_cropper.py
# ---------------------------------------------------------------------------

def align_face_elastic_to_uv(
    img_rgb: np.ndarray,
    mtcnn_face_info: Optional[Dict[str, Any]] = None,
    landmarks_json_path: Optional[Path | str] = None,
    model_path: Optional[Path | str] = None,
    detected_landmarks: Optional[Dict[str, Tuple[float, float]]] = None,
    max_displacement_px: float = 85.0,
    smoothing: float = 0.5,
    min_confidence: float = 0.35,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Fuehrt die vollstaendige 2-Stufen-Ausrichtung (Globale Similarity + Lokaler TPS-Warp)
    auf die Blender Base-Head UV-Map durch.

    Parameter `detected_landmarks` erlaubt Offline-Unit-Tests ohne MediaPipe/MTCNN-Aufruf.
    Gibt `(aligned_1024_rgb, diagnostics_dict)` zurueck.
    """
    t_total = time.perf_counter()
    ssot = load_head_uv_landmarks(landmarks_json_path)
    dst_lms: Dict[str, List[float]] = ssot["landmarks"]
    canvas_w, canvas_h = int(ssot["canvas_size"][0]), int(ssot["canvas_size"][1])
    axis_x = float((ssot.get("symmetry") or {}).get("axis_x", 512.0))

    if detected_landmarks is not None:
        src_lms = {k: (float(v[0]), float(v[1])) for k, v in detected_landmarks.items()}
        detector_used = "injected"
    else:
        src_lms, detector_used = detect_face_landmarks(
            img_rgb,
            mtcnn_face_info=mtcnn_face_info,
            model_path=model_path,
            min_confidence=min_confidence,
        )

    if not src_lms:
        # Letzter Fallback: mittig skalieren ohne Crash
        resized = cv2.resize(img_rgb, (canvas_w, canvas_h), interpolation=cv2.INTER_CUBIC)
        return resized, {
            "mode": "elastic",
            "detector": "none",
            "tps_applied": False,
            "reason": "no_face_landmarks_detected",
        }

    # --- STUFE 1: Globale Similarity-Ausrichtung anhand Augen & Nasenwurzel ---
    s1_src: List[Tuple[float, float]] = []
    s1_dst: List[Tuple[float, float]] = []
    s1_w: List[float] = []

    for k, w_val in STAGE1_ANCHOR_WEIGHTS.items():
        if k in src_lms and k in dst_lms:
            s1_src.append(src_lms[k])
            s1_dst.append((float(dst_lms[k][0]), float(dst_lms[k][1])))
            s1_w.append(w_val)

    # Falls nur sehr wenige Stufe-1-Anker vorhanden sind (z. B. reiner 5-Punkt-Fallback), Nase dazunehmen
    if len(s1_src) < 3 and "nose_tip" in src_lms and "nose_tip" in dst_lms:
        s1_src.append(src_lms["nose_tip"])
        s1_dst.append((float(dst_lms["nose_tip"][0]), float(dst_lms["nose_tip"][1])))
        s1_w.append(1.5)

    if len(s1_src) >= 2:
        M = compute_weighted_similarity_matrix(
            np.array(s1_src, dtype=np.float64),
            np.array(s1_dst, dtype=np.float64),
            np.array(s1_w, dtype=np.float64),
        )
    else:
        M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    stage1_rgb = cv2.warpAffine(
        img_rgb,
        M,
        (canvas_w, canvas_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    stage1_lms = _transform_landmarks_affine(src_lms, M)

    # --- STUFE 2: Lokaler Thin-Plate-Spline RBF-Warp ---
    warped_rgb, tps_diag = apply_tps_warp_from_landmarks(
        stage1_rgb=stage1_rgb,
        src_landmarks=stage1_lms,
        dst_landmarks=dst_lms,
        anchor_keys=CORE_WARP_ANCHORS,
        axis_x=axis_x,
        max_displacement_px=max_displacement_px,
        smoothing=smoothing,
    )

    diag: Dict[str, Any] = {
        "mode": "elastic",
        "detector": detector_used,
        "stage1_anchors": len(s1_src),
        "total_elapsed_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
        **tps_diag,
    }
    return warped_rgb, diag


# ---------------------------------------------------------------------------
# 6. Paket L2.5: Anatomische Oval-Alpha-Maske & Perimeter-Farbabgleich
# ---------------------------------------------------------------------------

def _hex_to_rgb_tuple(hex_str: str, fallback: Tuple[int, int, int] = (216, 178, 156)) -> Tuple[int, int, int]:
    h = str(hex_str or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        except ValueError:
            pass
    return fallback


def blend_hex_colors(hex_a: str, hex_b: str, weight_a: float = 0.70) -> str:
    """Mischt zwei sRGB-Hex-Farben sanft (`weight_a` fuer `hex_a`, `1 - weight_a` fuer `hex_b`)."""
    wa = float(np.clip(weight_a, 0.0, 1.0))
    ra, ga, ba = _hex_to_rgb_tuple(hex_a)
    rb, gb, bb = _hex_to_rgb_tuple(hex_b)
    r = int(round(ra * wa + rb * (1.0 - wa)))
    g = int(round(ga * wa + gb * (1.0 - wa)))
    b = int(round(ba * wa + bb * (1.0 - wa)))
    return f"#{max(0, min(255, r)):02X}{max(0, min(255, g)):02X}{max(0, min(255, b)):02X}"


def build_anatomical_face_alpha_mask(
    canvas_size: Tuple[int, int] = (1024, 1024),
    ssot_data: Optional[Dict[str, Any]] = None,
    fade_start: float = 0.76,
    fade_end: float = 0.99,
) -> np.ndarray:
    """
    Erzeugt eine saubere anatomische Oval-Alpha-Maske (`float32` in `[0.0 .. 1.0]`)
    basierend auf den SSOT-UV-Ankern aus `config/engine/head_uv_landmarks.json`:
      - `alpha = 1.0` ueber Augen, Brauen, Nase, Mund, Innenwangen & Kinn/Bart.
      - Obere Kante laeuft sauber unterhalb der geometrischen Stirnfalte (`y ~ 430 px`, `Z ~ 1.91`) auf `0.0` aus.
      - Im unteren Wangen-/Koteletten-/Bartbereich (`y ~ 580..750 px`) sanft verbreitert, sodass Barttraeger
        (z. B. `arch_20`) natuerlich auslaufen, und zum Kinnwinkel hin weich entlang der 3D-Kiefernaht verjuengt,
        damit keine polygonale Treppenkante an `HRN_Master_MASK` entsteht.
    """
    ssot = ssot_data if ssot_data is not None else load_head_uv_landmarks()
    lms = ssot["landmarks"]
    w, h = int(canvas_size[0]), int(canvas_size[1])

    sx = float(w) / 1024.0
    sy = float(h) / 1024.0

    cx = float((ssot.get("symmetry") or {}).get("axis_x", 520.28)) * sx
    eye_y = 0.5 * (float(lms["left_eye_center"][1]) + float(lms["right_eye_center"][1])) * sy
    chin_y = float(lms["chin_bottom"][1]) * sy
    cy = 0.5 * ((eye_y - 102.0 * sy) + (chin_y + 11.0 * sy))  # ~656 px bei 1024

    eye_half_span = 0.5 * (float(lms["right_eye_outer"][0]) - float(lms["left_eye_outer"][0])) * sx  # ~116 px
    rx_base = max(135.0 * sx, eye_half_span * 1.41)  # ~164 px an Augen/Schlaefen
    ry_top = max(185.0 * sy, 0.5 * (chin_y - eye_y) * 1.58)  # ~225 px -> top_zero ~431 px (unter Stirnfalte!)
    ry_bot = max(205.0 * sy, 0.5 * (chin_y - eye_y) * 1.73)  # ~246 px -> deckt Kinn/Bart voll ab

    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")

    def _sstep(e0: float, e1: float, val: np.ndarray) -> np.ndarray:
        t_s = np.clip((val - e0) / max(1e-5, e1 - e0), 0.0, 1.0)
        return t_s * t_s * (3.0 - 2.0 * t_s)

    # Koteletten-/Wangen-Bart-Erweiterung bis ans physische Limit von HRN_Master_MASK:
    # - Bei y=640 (Ohrhoehe) bleibt rx<=178 (Ohrkante sauber ausgeblendet).
    # - Im unteren Wangen-/Kiefer-Bartbereich (y=660..790) maximale echte Bart-Textur (+24 px),
    #   zum Kinnwinkel erst ab y>765 sanft verjuengt (-26 px).
    y_norm = ys / max(1e-5, sy)
    beard_boost = (14.0 * sx) * _sstep(575.0, 625.0, y_norm) * (1.0 - _sstep(745.0, 815.0, y_norm))
    lower_jaw_boost = (16.0 * sx) * _sstep(655.0, 705.0, y_norm) * (1.0 - _sstep(775.0, 835.0, y_norm))
    jaw_taper = (-28.0 * sx) * _sstep(765.0, 845.0, y_norm)
    rx_eff = np.maximum(105.0 * sx, rx_base + beard_boost + lower_jaw_boost + jaw_taper)

    ry_eff = np.where(ys < cy, ry_top, ry_bot).astype(np.float32)

    nx = np.abs(xs - cx) / rx_eff
    ny = np.abs(ys - cy) / ry_eff
    p = 2.8
    r = np.power(np.power(nx, p) + np.power(ny, p), 1.0 / p)

    span = max(1e-5, float(fade_end) - float(fade_start))
    t = np.clip((r - float(fade_start)) / span, 0.0, 1.0)
    alpha = 1.0 - (t * t * (3.0 - 2.0 * t))
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def compute_face_perimeter_skin_hex(
    face_rgb: np.ndarray,
    ssot_data: Optional[Dict[str, Any]] = None,
    fallback_hex: str = "#D8B094",
    blend_with_fallback: float = 0.72,
) -> str:
    """
    Misst den natuerlichen Rand-Hautton direkt aus der bart- und haarfreien Uebergangszone
    (aeussere Wangen/Jochbein & untere Stirn-Mitte) der UV-ausgerichteten 1024x1024-Gesichtstextur.
    Funktioniert 100 % mit reinem NumPy (auch direkt innerhalb von Blender ohne cv2!).
    """
    if face_rgb is None or face_rgb.ndim != 3 or face_rgb.shape[2] < 3:
        return fallback_hex

    h, w = face_rgb.shape[:2]
    ssot = ssot_data if ssot_data is not None else load_head_uv_landmarks()
    cx = float((ssot.get("symmetry") or {}).get("axis_x", 520.28))
    lms = ssot["landmarks"]
    eye_y = 0.5 * (float(lms["left_eye_center"][1]) + float(lms["right_eye_center"][1]))
    nose_y = float(lms["nose_tip"][1])

    sx_scale = float(w) / 1024.0
    sy_scale = float(h) / 1024.0

    def _crop_patch(x0_1k: float, x1_1k: float, y0_1k: float, y1_1k: float) -> np.ndarray:
        ix0 = max(0, min(w - 1, int(round(x0_1k * sx_scale))))
        ix1 = max(ix0 + 1, min(w, int(round(x1_1k * sx_scale))))
        iy0 = max(0, min(h - 1, int(round(y0_1k * sy_scale))))
        iy1 = max(iy0 + 1, min(h, int(round(y1_1k * sy_scale))))
        patch = face_rgb[iy0:iy1, ix0:ix1]
        if patch.shape[2] >= 4:
            # Nur sichtbare Pixel mit Alpha > 128 beruecksichtigen
            vis = patch[:, :, 3] > 128
            return patch[vis][:, :3].reshape(-1, 3)
        return patch[:, :, :3].reshape(-1, 3)

    # 3 bart-/haarfreie Uebergangszonen genau am Rand der Face-Maske:
    # 1. Linke obere Wange / Jochbein (zwischen Auge und Nasenhoehe, aussen)
    p_cheek_l = _crop_patch(cx - 140.0, cx - 88.0, eye_y + 28.0, nose_y + 22.0)
    # 2. Rechte obere Wange / Jochbein
    p_cheek_r = _crop_patch(cx + 88.0, cx + 140.0, eye_y + 28.0, nose_y + 22.0)
    # 3. Untere Stirn-Uebergangszone (ueber Brauen, unter Haaransatz)
    p_forehead = _crop_patch(cx - 75.0, cx + 75.0, eye_y - 88.0, eye_y - 44.0)

    chunks = [c for c in (p_cheek_l, p_cheek_r, p_forehead) if len(c) > 0]
    if not chunks:
        return fallback_hex

    px = np.vstack(chunks).astype(np.float64)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    br = (r + g + b) / 3.0

    # Filter: keine weissen Hintergrundpixel (>242), keine tiefen Haare/Schatten (<45), menschliche Haut-Ratio
    skin_mask = (br >= 45.0) & (br <= 242.0) & (r >= g * 0.92) & (g >= b * 0.78)
    valid = px[skin_mask]
    if len(valid) < 25:
        valid = px[(br >= 40.0) & (br <= 242.0)]
    if len(valid) < 10:
        return fallback_hex

    med = np.median(valid, axis=0)
    perim_hex = f"#{int(round(med[0])):02X}{int(round(med[1])):02X}{int(round(med[2])):02X}"

    # Sanfte Harmonisierung mit dem konfigurierten skin.tint_hex (bewahrt Grundton, eliminiert Stufen!)
    return blend_hex_colors(perim_hex, fallback_hex, weight_a=blend_with_fallback)


def detect_beard_in_aligned_face(
    face_rgb: np.ndarray,
    ssot_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Erkennt automatisch (100 % NumPy, offline & ohne cv2), ob eine UV-ausgerichtete 1024x1024-
    Gesichtstextur einen deutlichen Kiefer-/Vollbart bzw. Bartstoppeln im unteren Wangen-/Kieferbereich
    traegt, der eine prozedurale Koteletten-/Kiefer-Bruecke auf `MAT_skin` benoetigt.

    Nutzt drei relative Merkmale gegenueber der bartfreien oberen Wange (Jochbein):
      - Luminanz-Abfall (`ref_L - L_px`)
      - Saettigungs-Abfall (unterscheidet echten Bart von warm-roetlichem Hautschatten!)
      - Lokale Hochfrequenz-Textur (`g_ratio`: Haarstrich-/Stoppel-Gradient vs. glatte Haut)

    Rueckgabe:
      {
        "has_beard": bool,
        "beard_hex": Optional[str],   # z.B. "#1F1E1C" oder None
        "beard_density": float,       # 0.0 .. 1.0
        "jaw_beard_ratio": float,
        "texture_ratio": float,
      }
    """
    empty_res: Dict[str, Any] = {
        "has_beard": False,
        "beard_hex": None,
        "beard_density": 0.0,
        "jaw_beard_ratio": 0.0,
        "texture_ratio": 1.0,
    }
    if face_rgb is None or face_rgb.ndim != 3 or face_rgb.shape[2] < 3:
        return empty_res

    h, w = face_rgb.shape[:2]
    ssot = ssot_data if ssot_data is not None else load_head_uv_landmarks()
    cx = float((ssot.get("symmetry") or {}).get("axis_x", 520.28))
    lms = ssot["landmarks"]
    eye_y = 0.5 * (float(lms["left_eye_center"][1]) + float(lms["right_eye_center"][1]))
    nose_y = float(lms["nose_tip"][1])

    sx = float(w) / 1024.0
    sy = float(h) / 1024.0

    rgb = face_rgb[:, :, :3].astype(np.float32)
    alpha = face_rgb[:, :, 3] if face_rgb.shape[2] >= 4 else np.full((h, w), 255, dtype=np.uint8)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = np.where(cmax > 1.0, (cmax - cmin) / np.maximum(cmax, 1.0), 0.0)
    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    grad = gx + gy

    def _sample(x0_1k: float, x1_1k: float, y0_1k: float, y1_1k: float):
        ix0 = max(0, min(w - 1, int(round(x0_1k * sx))))
        ix1 = max(ix0 + 1, min(w, int(round(x1_1k * sx))))
        iy0 = max(0, min(h - 1, int(round(y0_1k * sy))))
        iy1 = max(iy0 + 1, min(h, int(round(y1_1k * sy))))
        vis = alpha[iy0:iy1, ix0:ix1] > 180
        return (
            rgb[iy0:iy1, ix0:ix1][vis],
            lum[iy0:iy1, ix0:ix1][vis],
            sat[iy0:iy1, ix0:ix1][vis],
            grad[iy0:iy1, ix0:ix1][vis],
        )

    # Bartfreie Referenz: linke & rechte obere Wange / Jochbein
    _, cL_l, cL_s, cL_g = _sample(cx - 125.0, cx - 72.0, eye_y + 28.0, nose_y + 12.0)
    _, cR_l, cR_s, cR_g = _sample(cx + 72.0, cx + 125.0, eye_y + 28.0, nose_y + 12.0)
    ref_l_arr = np.concatenate([cL_l, cR_l]) if (len(cL_l) or len(cR_l)) else np.array([], dtype=np.float32)
    if len(ref_l_arr) < 32:
        return empty_res
    ref_l = float(np.median(ref_l_arr))
    ref_s = float(np.median(np.concatenate([cL_s, cR_s])))
    ref_g = float(np.median(np.concatenate([cL_g, cR_g])))

    # Unterer Wangen-/Kiefer-Bartbereich links & rechts (streng ausserhalb des Mundes!)
    jL_rgb, jL_l, jL_s, jL_g = _sample(cx - 134.0, cx - 78.0, 695.0, 795.0)
    jR_rgb, jR_l, jR_s, jR_g = _sample(cx + 78.0, cx + 134.0, 695.0, 795.0)
    if len(jL_l) + len(jR_l) < 32:
        return empty_res

    j_rgb = np.vstack([p for p in (jL_rgb, jR_rgb) if len(p) > 0])
    j_l = np.concatenate([p for p in (jL_l, jR_l) if len(p) > 0])
    j_s = np.concatenate([p for p in (jL_s, jR_s) if len(p) > 0])
    j_g = np.concatenate([p for p in (jL_g, jR_g) if len(p) > 0])

    dark_hair = (j_l < ref_l * 0.50) & ((ref_l - j_l) > 16.0)
    desat_beard = (j_l < ref_l * 0.78) & (j_s < ref_s - 0.015) & ((ref_l - j_l) > 14.0)
    textured_beard = (j_l < ref_l * 0.84) & (j_g > max(4.5, ref_g * 2.2)) & ((ref_l - j_l) > 10.0)
    b_mask = dark_hair | desat_beard | textured_beard

    jaw_ratio = float(np.mean(b_mask))
    tex_ratio = float(np.mean(j_g)) / max(0.5, ref_g)
    has_beard = bool(jaw_ratio >= 0.44 and tex_ratio >= 1.88)

    beard_hex: Optional[str] = None
    beard_density = 0.0
    if has_beard:
        b_px = j_rgb[b_mask] if np.any(b_mask) else j_rgb
        # 35. Perzentil trifft echte Barthaarfarbe ohne durchscheinende Haut-Highlights
        col = np.percentile(b_px, 35, axis=0)
        r_c = int(np.clip(round(float(col[0])), 0, 255))
        g_c = int(np.clip(round(float(col[1])), 0, 255))
        b_c = int(np.clip(round(float(col[2])), 0, 255))
        beard_hex = f"#{r_c:02X}{g_c:02X}{b_c:02X}"
        # Dichte aus Flaechenanteil + Dunkelheitskontrast ableiten (0.45 fuer Stoppeln .. 1.0 fuer Vollbart)
        dark_contrast = float(np.clip((ref_l - float(np.median(j_l[b_mask]))) / max(20.0, ref_l * 0.65), 0.0, 1.0))
        beard_density = float(np.clip(0.35 + 0.40 * jaw_ratio + 0.35 * dark_contrast, 0.42, 1.0))

    return {
        "has_beard": has_beard,
        "beard_hex": beard_hex,
        "beard_density": round(beard_density, 3),
        "jaw_beard_ratio": round(jaw_ratio, 3),
        "texture_ratio": round(tex_ratio, 3),
    }
