"""
Paket L1 Offline-Testsuite (`tests/test_face_uv_warper.py`):
  1. Validiert die Blender Base-Head UV-Landmark-SSOT (`config/engine/head_uv_landmarks.json`):
     - Alle Pflicht-Anker vorhanden, valide `0..1024`-Bounds, anatomische Reihenfolge
     - Strikte Links/Rechts-Symmetrie um die extrahierte Mesh-Symmetrieachse (nahe `x = 512`)
  2. Prueft die 2-Stufen-TPS-Warp-Mathematik auf einem synthetischen 1024x1024-Testbild (100 % offline):
     - Absichtlich stark verschobene Nasen-/Mund-/Kinn-Marker landen nach dem Warp auf `< 1.5 px` exakt im UV-Ziel
     - Aeusserer Bildrand (`Zero-Displacement-Ring`) bleibt unberuehrt (`< 1.0 px`)
     - Sanity-Clamping bei extremen Ausreissern ohne NaNs / Out-of-Bounds
     - Sauberer MTCNN-5-Punkt-Fallback ohne Crash
  3. Prueft die `team_cropper.py`-Integration:
     - `--align-mode` (`elastic` Default vs. `rigid`)
     - `[SKIP-FAST]`-Pfad bewahrt bestehende manuelle `skin.tint_hex` / `hair.tint_hex` Werte
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.blender_core.face_uv_warper import (
    CORE_WARP_ANCHORS,
    REQUIRED_SSOT_LANDMARKS,
    align_face_elastic_to_uv,
    apply_tps_warp_from_landmarks,
    extract_mtcnn_fallback_landmarks,
    load_head_uv_landmarks,
)


def _find_dot_centroid(img_rgb: np.ndarray, approx_xy: Tuple[float, float], channel_idx: int, radius: int = 24) -> Tuple[float, float]:
    """Findet den Subpixel-Schwerpunkt eines farbigen Testmarkers in der Umgebung von `approx_xy`."""
    h, w = img_rgb.shape[:2]
    cx, cy = int(round(approx_xy[0])), int(round(approx_xy[1]))
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    patch = img_rgb[y0:y1, x0:x1].astype(np.float64)
    other_ch = [i for i in range(3) if i != channel_idx]
    score = np.clip(patch[:, :, channel_idx] - 0.5 * (patch[:, :, other_ch[0]] + patch[:, :, other_ch[1]]), 0.0, 255.0)
    mask = score > 80.0
    assert np.any(mask), f"Kein Testmarker nahe {approx_xy} im Kanal {channel_idx} gefunden!"
    ys, xs = np.where(mask)
    weights = score[mask]
    mx = float(x0 + np.sum(xs * weights) / np.sum(weights))
    my = float(y0 + np.sum(ys * weights) / np.sum(weights))
    return mx, my


def test_l1_head_uv_landmarks_ssot_valid_bounds_symmetry_and_anatomy():
    """Validiert `config/engine/head_uv_landmarks.json` (Pflicht-Anker, Symmetrie, Bounds, Anatomie)."""
    ssot = load_head_uv_landmarks()

    assert ssot["mesh_name"] == "Player_01"
    assert ssot["canvas_size"] == [1024, 1024]
    assert ssot["uv_flip_v"] is True

    lms: Dict[str, list] = ssot["landmarks"]
    for req in REQUIRED_SSOT_LANDMARKS:
        assert req in lms, f"Pflicht-Anker fehlt in SSOT: {req}"
        x, y = float(lms[req][0]), float(lms[req][1])
        assert 0.0 <= x <= 1024.0, f"{req}.x ausserhalb [0, 1024]: {x}"
        assert 0.0 <= y <= 1024.0, f"{req}.y ausserhalb [0, 1024]: {y}"

    # Symmetrie-Check um die extrahierte 3D-UV-Symmetrieachse (nahe x = 512)
    sym = ssot["symmetry"]
    axis_x = float(sym["axis_x"])
    assert abs(axis_x - 512.0) <= 12.0, f"UV-Symmetrieachse zu weit von 512 entfernt: {axis_x}"

    for mid_k in ("nose_bridge", "nose_tip", "nose_bottom", "mouth_top", "mouth_center", "mouth_bottom", "chin_bottom"):
        assert abs(float(lms[mid_k][0]) - axis_x) <= 1.0, f"Mittellinien-Anker {mid_k} nicht auf axis_x={axis_x}: {lms[mid_k]}"

    pairs = [
        ("left_eye_center", "right_eye_center"),
        ("left_eye_inner", "right_eye_inner"),
        ("left_eye_outer", "right_eye_outer"),
        ("nose_wing_left", "nose_wing_right"),
        ("mouth_left", "mouth_right"),
    ]
    for lk, rk in pairs:
        lx, ly = float(lms[lk][0]), float(lms[lk][1])
        rx, ry = float(lms[rk][0]), float(lms[rk][1])
        assert lx < axis_x < rx, f"Paar {lk}/{rk} nicht gespiegelt um {axis_x}: {lx}, {rx}"
        assert abs(0.5 * (lx + rx) - axis_x) <= 0.5, f"Paar {lk}/{rk} X-Asymmetrie: mid={(lx+rx)/2}, axis={axis_x}"
        assert abs(ly - ry) <= 0.5, f"Paar {lk}/{rk} Y-Asymmetrie: {ly} vs {ry}"

    # Anatomische Vertikal-Reihenfolge (von oben nach unten im Bild)
    assert lms["left_eye_center"][1] < lms["nose_tip"][1] < lms["nose_bottom"][1]
    assert lms["nose_bottom"][1] < lms["mouth_top"][1] < lms["mouth_center"][1] < lms["mouth_bottom"][1]
    assert lms["mouth_bottom"][1] < lms["chin_bottom"][1]

    # Horizontale Augen-Reihenfolge
    assert lms["left_eye_outer"][0] < lms["left_eye_center"][0] < lms["left_eye_inner"][0] < axis_x
    assert axis_x < lms["right_eye_inner"][0] < lms["right_eye_center"][0] < lms["right_eye_outer"][0]


def test_l1_tps_warp_hits_shifted_nose_and_mouth_within_1_5px_while_preserving_border():
    """
    Prueft die TPS-Warp-Mathematik auf einem synthetischen 1024x1024-Testbild:
      - Absichtlich verschobene Nasen-, Mund- und Kinn-Marker landen nach dem Warp auf `< 1.5 px` exakt im UV-Ziel.
      - Marker nahe dem aeusseren Bildrand (Zero-Displacement-Ring) bleiben unberuehrt (`< 1.0 px`).
      - Keine NaNs, korrekte Shape/Dtype, schnelle Laufzeit.
    """
    ssot = load_head_uv_landmarks()
    dst_lms = {k: (float(v[0]), float(v[1])) for k, v in ssot["landmarks"].items()}
    axis_x = float(ssot["symmetry"]["axis_x"])

    # Absichtlich verzerrte Gesichtsproportionen (typischer Doppelnasen-/Tiefmund-Fall!)
    src_lms = dict(dst_lms)
    src_lms["nose_tip"] = (dst_lms["nose_tip"][0] - 8.0, dst_lms["nose_tip"][1] + 38.0)
    src_lms["nose_bottom"] = (dst_lms["nose_bottom"][0] - 8.0, dst_lms["nose_bottom"][1] + 40.0)
    src_lms["nose_wing_left"] = (dst_lms["nose_wing_left"][0] - 10.0, dst_lms["nose_wing_left"][1] + 36.0)
    src_lms["nose_wing_right"] = (dst_lms["nose_wing_right"][0] - 6.0, dst_lms["nose_wing_right"][1] + 36.0)
    src_lms["mouth_top"] = (dst_lms["mouth_top"][0] - 4.0, dst_lms["mouth_top"][1] + 44.0)
    src_lms["mouth_center"] = (dst_lms["mouth_center"][0] - 4.0, dst_lms["mouth_center"][1] + 45.0)
    src_lms["mouth_bottom"] = (dst_lms["mouth_bottom"][0] - 4.0, dst_lms["mouth_bottom"][1] + 46.0)
    src_lms["mouth_left"] = (dst_lms["mouth_left"][0] - 6.0, dst_lms["mouth_left"][1] + 45.0)
    src_lms["mouth_right"] = (dst_lms["mouth_right"][0] - 2.0, dst_lms["mouth_right"][1] + 45.0)
    src_lms["chin_bottom"] = (dst_lms["chin_bottom"][0] - 3.0, dst_lms["chin_bottom"][1] + 48.0)

    # Synthetisches 1024x1024-Testbild mit farbigen Markern an verschobenen Quellpositionen + Randmarkern
    img = np.full((1024, 1024, 3), 24, dtype=np.uint8)
    probe_markers = {
        "nose_tip": (0, (255, 20, 20)),        # Rot
        "mouth_center": (1, (20, 255, 20)),    # Gruen
        "left_eye_center": (2, (20, 20, 255)), # Blau
        "right_eye_center": (2, (20, 20, 255)),
        "chin_bottom": (0, (255, 20, 20)),
    }
    for k, (_, bgr_or_rgb) in probe_markers.items():
        sx, sy = src_lms[k]
        cv2.circle(img, (int(round(sx)), int(round(sy))), 5, bgr_or_rgb, -1, cv2.LINE_AA)

    border_pts = [(32.0, 32.0), (992.0, 32.0), (32.0, 992.0), (992.0, 992.0)]
    for bx, by in border_pts:
        cv2.circle(img, (int(bx), int(by)), 5, (20, 255, 20), -1, cv2.LINE_AA)

    warped, diag = apply_tps_warp_from_landmarks(
        stage1_rgb=img,
        src_landmarks=src_lms,
        dst_landmarks=dst_lms,
        anchor_keys=CORE_WARP_ANCHORS,
        axis_x=axis_x,
    )

    assert warped.shape == (1024, 1024, 3)
    assert warped.dtype == np.uint8
    assert not np.isnan(warped).any()
    assert diag["tps_applied"] is True
    assert diag["max_anchor_residual_px"] < 1.0
    assert diag["border_max_disp_px"] < 0.5

    # Exakte Pixel-Trefferpruefung auf dem gewarpten Bild (< 1.5 px!)
    for k, (ch_idx, _) in probe_markers.items():
        tx, ty = dst_lms[k]
        found_x, found_y = _find_dot_centroid(warped, (tx, ty), channel_idx=ch_idx)
        err = math.hypot(found_x - tx, found_y - ty)
        assert err < 1.5, f"Marker {k} verfehlte UV-Ziel ({tx:.1f},{ty:.1f}) -> ({found_x:.1f},{found_y:.1f}), err={err:.2f}px"

    # Aeusserer Bildrand bleibt unberuehrt (< 1.0 px!)
    for bx, by in border_pts:
        fx, fy = _find_dot_centroid(warped, (bx, by), channel_idx=1)
        berr = math.hypot(fx - bx, fy - by)
        assert berr < 1.0, f"Randmarker ({bx},{by}) wurde verzogen -> ({fx:.2f},{fy:.2f}), err={berr:.2f}px"


def test_l1_two_stage_elastic_alignment_handles_rotation_scale_and_outlier_clamping():
    """Prueft Stufe-1 (Rotation+Skalierung) + Stufe-2 (TPS) + Clamping + MTCNN-5-Punkt-Fallback."""
    ssot = load_head_uv_landmarks()
    dst_lms = {k: (float(v[0]), float(v[1])) for k, v in ssot["landmarks"].items()}

    # 1. Gedrehtes & skaliertes Quellbild (600x800) mit injizierten Landmarks + leicht verschobener Nase
    src_w, src_h = 600, 800
    angle_rad = math.radians(10.0)
    scale = 0.55
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

    def _to_src(pt: Tuple[float, float]) -> Tuple[float, float]:
        dx = (pt[0] - 512.0) * scale
        dy = (pt[1] - 580.0) * scale
        return (300.0 + dx * cos_a - dy * sin_a, 400.0 + dx * sin_a + dy * cos_a)

    src_lms = {k: _to_src(v) for k, v in dst_lms.items()}
    # Nase kohaerent zusaetzlich vertikal verziehen (+14 px im 0.55x Quellbild ~ +25.5 px im 1024-Canvas)
    for nk in ("nose_tip", "nose_bottom", "nose_wing_left", "nose_wing_right"):
        src_lms[nk] = (src_lms[nk][0], src_lms[nk][1] + 14.0)

    img = np.full((src_h, src_w, 3), 20, dtype=np.uint8)
    cv2.circle(img, (int(round(src_lms["nose_tip"][0])), int(round(src_lms["nose_tip"][1]))), 4, (255, 10, 10), -1, cv2.LINE_AA)

    aligned, diag = align_face_elastic_to_uv(img, detected_landmarks=src_lms)
    assert aligned.shape == (1024, 1024, 3)
    assert diag["mode"] == "elastic"
    assert diag["tps_applied"] is True
    fx, fy = _find_dot_centroid(aligned, dst_lms["nose_tip"], channel_idx=0)
    assert math.hypot(fx - dst_lms["nose_tip"][0], fy - dst_lms["nose_tip"][1]) < 1.5

    # 2. Extremes Ausreisser-Clamping (250 px Sprung darf keine NaNs / Crash erzeugen)
    outlier_lms = dict(dst_lms)
    outlier_lms["chin_bottom"] = (dst_lms["chin_bottom"][0], dst_lms["chin_bottom"][1] + 250.0)
    warped_clamped, diag_c = apply_tps_warp_from_landmarks(
        np.full((1024, 1024, 3), 120, dtype=np.uint8),
        src_landmarks=outlier_lms,
        dst_landmarks=dst_lms,
        max_displacement_px=80.0,
    )
    assert warped_clamped.shape == (1024, 1024, 3)
    assert diag_c["clamped_anchors"] >= 1

    # 3. MTCNN-5-Punkt-Fallback Mapping
    mtcnn_info = {
        "box": [100, 120, 220, 280],
        "keypoints": {
            "left_eye": (170, 210),
            "right_eye": (250, 212),
            "nose": (210, 260),
            "mouth_left": (180, 310),
            "mouth_right": (240, 310),
        },
    }
    fb = extract_mtcnn_fallback_landmarks(mtcnn_info)
    assert fb is not None
    assert {"left_eye_center", "right_eye_center", "nose_bridge", "nose_tip", "mouth_left", "mouth_right", "mouth_center"}.issubset(fb.keys())
    aligned_fb, diag_fb = align_face_elastic_to_uv(
        np.full((450, 420, 3), 160, dtype=np.uint8),
        detected_landmarks=fb,
    )
    assert aligned_fb.shape == (1024, 1024, 3)
    assert diag_fb["tps_applied"] is True


def test_l1_team_cropper_align_mode_and_skip_fast_preserves_manual_colors(tmp_path: Path, monkeypatch):
    """
    Prueft die Integration in `engine/scripts/team_cropper.py`:
      - CLI / Signatur unterstuetzt `align_mode='elastic'|'rigid'` (Default: `elastic`).
      - Im `[SKIP-FAST]`-Pfad (`force=False`) bleiben bestehende manuelle `skin.tint_hex` &
        `hair.tint_hex` unveraendert erhalten!
    """
    import inspect
    from engine.scripts import team_cropper

    sig_proc = inspect.signature(team_cropper.process_portrait)
    assert sig_proc.parameters["align_mode"].default == "elastic"
    sig_run = inspect.signature(team_cropper.run_cropper)
    assert sig_run.parameters["align_mode"].default == "elastic"

    # Isolierte Temp-Verzeichnisse fuer Leagues & Legacy-Config
    fake_leagues = tmp_path / "leagues"
    fake_players_cfg = tmp_path / "config_players"
    fake_base_heads = tmp_path / "assets_heads"
    club_dir = fake_leagues / "bundesliga" / "test_fc"
    raw_dir = club_dir / "assets" / "raw"
    heads_dir = club_dir / "assets" / "heads"
    cfg_dir = club_dir / "configs" / "players"
    for d in (raw_dir, heads_dir, cfg_dir, fake_players_cfg, fake_base_heads):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(team_cropper, "LEAGUES_DIR", str(fake_leagues))
    monkeypatch.setattr(team_cropper, "PLAYERS_CONFIG_DIR", str(fake_players_cfg))
    monkeypatch.setattr(team_cropper, "BASE_OUTPUT_DIR", str(fake_base_heads))

    # Vorhandene 1024x1024 Textur (einfarbig hellblau -> wuerde bei Neuanalyse andere Hex-Farben ergeben!)
    dummy_tex = np.full((1024, 1024, 3), (120, 180, 220), dtype=np.uint8)
    head_png = heads_dir / "tester.png"
    raw_jpg = raw_dir / "tester.jpg"
    cv2.imwrite(str(head_png), dummy_tex)
    cv2.imwrite(str(raw_jpg), dummy_tex)

    # Bestehende manuell gepflegte Config mit spezifischen Hex-Farben
    manual_skin = "#C68642"
    manual_hair = "#3A2210"
    cfg_file = cfg_dir / "tester.json"
    cfg_file.write_text(
        json.dumps(
            {
                "player_id": "tester",
                "club_id": "test_fc",
                "role": "outfield",
                "height_cm": 185,
                "skin": {"tint_hex": manual_skin},
                "hair": {"type": "quiff_1", "tint_hex": manual_hair},
                "gloves": {"tint_hex": manual_skin},
                "hands": {"tint_hex": manual_skin},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 1. SKIP-FAST (force=False): Manuelle Farben MUESSEN exakt erhalten bleiben!
    res = team_cropper.process_portrait(
        img_path=str(raw_jpg),
        output_dir=str(heads_dir),
        player_name="tester",
        club_name="test_fc",
        league_name="bundesliga",
        force=False,
        align_mode="elastic",
    )
    assert res is not None
    assert res["skin_hex"] == manual_skin
    assert res["hair_hex"] == manual_hair

    saved = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved["skin"]["tint_hex"] == manual_skin
    assert saved["hair"]["tint_hex"] == manual_hair
    assert saved["hair"]["type"] == "quiff_1"
    assert saved["hands"]["tint_hex"] == manual_skin

    # 2. Explizites Neuberechnen (`preserve_existing_colors=False` wie bei `--force`) aktualisiert Farben
    team_cropper.update_or_create_player_config(
        player_name="tester",
        club_name="test_fc",
        skin_hex="#E5B99A",
        hair_type="short_1",
        hair_hex="#181818",
        preserve_existing_colors=False,
        league_name="bundesliga",
    )
    updated = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert updated["skin"]["tint_hex"] == "#E5B99A"
    assert updated["hair"]["tint_hex"] == "#181818"

    # 3. Paket L2.5 `--preserve-hair`: Schuetzt manuell gesetzte hair.type & hair.tint_hex auch bei `--force`!
    assert inspect.signature(team_cropper.run_cropper).parameters["preserve_hair"].default is False
    team_cropper.update_or_create_player_config(
        player_name="tester",
        club_name="test_fc",
        skin_hex="#D29E7C",
        hair_type="afro_1",
        hair_hex="#998877",
        preserve_existing_colors=False,
        preserve_hair=True,
        league_name="bundesliga",
    )
    preserved_h = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert preserved_h["skin"]["tint_hex"] == "#D29E7C"  # Skin wurde sauber aktualisiert
    assert preserved_h["hair"]["type"] == "quiff_1"      # Hair-Type geschuetzt!
    assert preserved_h["hair"]["tint_hex"] == "#181818"  # Hair-Color geschuetzt!


def test_l2_5_anatomical_face_alpha_mask_and_perimeter_color_match():
    """
    Prueft Paket L2.5 Teil B (100 % offline):
      - `build_anatomical_face_alpha_mask` haelt Augen, Brauen, Nase, Mund & Kinn bei voller Deckkraft
        und fadet obere Stirn, aeussere Wangen (vor Ohren) sowie unteren Hals sauber auf 0.0 aus.
      - `compute_face_perimeter_skin_hex` trifft den Wangen-/Stirn-Randton exakt und ignoriert Bart/Hintergrund.
    """
    from engine.blender_core.face_uv_warper import (
        build_anatomical_face_alpha_mask,
        compute_face_perimeter_skin_hex,
    )

    ssot = load_head_uv_landmarks()
    lms = ssot["landmarks"]
    mask = build_anatomical_face_alpha_mask((1024, 1024), ssot_data=ssot)
    assert mask.shape == (1024, 1024)
    assert mask.dtype == np.float32
    assert 0.0 <= float(mask.min()) <= float(mask.max()) <= 1.0

    # Kerngesicht inkl. Augenbrauen (y~477 px): volle Deckkraft (~1.0)
    for core_k in ("left_eye_center", "right_eye_center", "left_eye_outer", "right_eye_outer", "nose_tip", "mouth_center"):
        x, y = int(round(lms[core_k][0])), int(round(lms[core_k][1]))
        assert float(mask[y, x]) >= 0.90, f"Kerngesichts-Anker {core_k} zu transparent: {mask[y, x]:.3f}"

    cx = int(round(ssot["symmetry"]["axis_x"]))
    assert float(mask[477, cx]) >= 0.90, f"Augenbrauen-Zone zu transparent: {mask[477, cx]:.3f}"

    # Randzonen (obere Stirn klar unterhalb der Z=1.924-Kante, Ohr-Uebergang links/rechts, tiefer Hals) -> 0.0!
    assert float(mask[428, cx]) <= 0.02, f"Obere Stirn (unterhalb Geometrie-Naht) nicht ausgeblendet: {mask[428, cx]:.3f}"
    assert float(mask[640, cx - 180]) <= 0.02, f"Linke Ohrkante nicht ausgeblendet: {mask[640, cx - 180]:.3f}"
    assert float(mask[640, cx + 180]) <= 0.02, f"Rechte Ohrkante nicht ausgeblendet: {mask[640, cx + 180]:.3f}"
    assert float(mask[920, cx]) <= 0.02, f"Halsbereich nicht ausgeblendet: {mask[920, cx]:.3f}"

    # Perimeter Color Match: synthetisches Gesicht mit gebraeuntem Rand (190, 140, 110), dunklem Bart & weissem Rand
    face = np.full((1024, 1024, 3), 255, dtype=np.uint8)
    face[450:860, 360:680] = (190, 140, 110)  # Rand-Hautton #BE8C6E
    face[700:860, 420:620] = (20, 18, 16)     # Dunkler Vollbart (muss ignoriert werden!)
    matched = compute_face_perimeter_skin_hex(face, ssot_data=ssot, fallback_hex="#F0D0B8", blend_with_fallback=1.0)
    assert matched == "#BE8C6E", f"Erwartet #BE8C6E aus Wangen-/Stirnrand, bekam {matched}"

    # Harmonisierung (72% Perimeter + 28% Fallback) liegt sauber dazwischen
    blended = compute_face_perimeter_skin_hex(face, ssot_data=ssot, fallback_hex="#F0D0B8", blend_with_fallback=0.72)
    br = int(blended[1:3], 16)
    assert 190 < br < 240, f"Harmonisiertes R ausserhalb Zwischenbereich: {blended}"
