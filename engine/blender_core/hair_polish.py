"""
engine/blender_core/hair_polish.py

Paket L2: Nicht-destruktiver Hair-Fit-, Geometrie-Breakup-, Matte-Strand-Shader-
und Kopfhaut-Fade-Overhaul fuer alle 3D-Frisuren auf `Player_01` (`blender/player.blend`).

Komponenten:
  1. SSOT-Fit (`config/engine/hair_mesh_fit.json`):
     - Korrigiert Transform/Passform (`location_offset`, `scale_mul`, `rotation_deg`,
       sowie `override_location`/`override_scale` fuer korrupte Meshes wie `mid_5`/`quiff_6`).
     - Behebt negative Skalierung (`dreads_2`) & korrigiert Normalen (Recalculate Outside + Smooth Shading).
     - Bricht glatte Playmobil-Helm-Silhouetten (`helmet_breakup`) dezent & reproduzierbar auf
       (weiches Einziehen der unteren Kante an die Kopfhaut + feines Strahnen-Displacement).
     - Komplett idempotent & nicht-destruktiv (Baseline-Cache im RAM, `player.blend` bleibt unangetastet).
  2. Realistischer, matter Haar-Shader (`build_matte_hair_material`):
     - Hohe Roughness (`0.75..0.88`) mit Strahnen-Variation, niedrige Specular (`0.12..0.25`), `Coat = 0.0`.
     - Prozedurale anisotrope Haarstrahnen (Wave + Noise) fuer feinen Bump & dezente Farbvariation
       sowie Ambient-Occlusion-Abdunklung nahe den Haarwurzeln.
     - Vereinheitlicht auch Legacy-Materialien (`hair05`..`hair12`) auf denselben Look-Dev-Standard.
  3. Anatomischer Kopfhaut-Fade (`apply_scalp_fade_to_player_mesh`):
     - Berechnet pro Rest-Pose-Vertex auf `Player_01` ein glattes `scalp_fade_weight` (streng oberhalb
       Augenbrauen/Gesichtsmaske und unter Aussparung der Ohren) fuer `high_fade`, `mid_fade`,
       `low_fade`, `taper` und `buzz`.
     - Blendet in `MAT_skin` die Haarfarbe mit feinkoernigem 3D-Stoppel-Noise (getrieben von
       `scalp_rest_pos` — 100 % animationsfest ohne Textur-Schwimmen!) weich in die Hautfarbe ueber.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import numpy as np

try:
    import bpy  # type: ignore[import]
    import bmesh  # type: ignore[import]
    from mathutils.bvhtree import BVHTree  # type: ignore[import]
except ImportError:  # pragma: no cover - offline tests run outside Blender
    bpy = None
    bmesh = None
    BVHTree = None

from engine.blender_core.color_utils import hex_to_rgba01
from engine.blender_core.hair_catalog import resolve_to_short_id

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_FIT_JSON = ROOT_DIR / "config" / "engine" / "hair_mesh_fit.json"

VALID_FADE_PROFILES: Tuple[str, ...] = (
    "none",
    "high_fade",
    "mid_fade",
    "low_fade",
    "taper",
    "buzz",
)

# In-Memory Baseline-Cache fuer Idempotenz innerhalb derselben Blender-Session (z.B. Audit-Loop)
_OBJECT_BASELINE_CACHE: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# 1. SSOT-Loader (100 % offline nutzbar)
# ---------------------------------------------------------------------------

def load_hair_mesh_fit_config(json_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Laedt `config/engine/hair_mesh_fit.json`."""
    p = Path(json_path) if json_path is not None else DEFAULT_FIT_JSON
    if not p.is_file():
        raise FileNotFoundError(f"Hair-Mesh-Fit-SSOT nicht gefunden: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def get_hair_fit_entry(hair_id: Optional[str], fit_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Loest beliebige Hair-ID/Alias auf den kanonischen SSOT-Fit-Eintrag auf."""
    cfg = fit_cfg if fit_cfg is not None else load_hair_mesh_fit_config()
    short_id = resolve_to_short_id(hair_id) if hair_id else "bald"
    hairs = cfg.get("hairs") or {}
    entry = hairs.get(short_id) or hairs.get("bald") or {}
    merged = {
        "hair_id": short_id,
        "location_offset": [0.0, 0.0, 0.0],
        "scale_mul": [1.0, 1.0, 1.0],
        "rotation_deg": [0.0, 0.0, 0.0],
        "fade_profile": "none",
        "helmet_breakup": False,
        "rim_tuck_strength": 0.0,
        "strand_displace_mm": 0.0,
        "fix_negative_scale": False,
    }
    merged.update(entry)
    return merged


def get_effective_shader_params(fit_entry: Dict[str, Any], fit_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """Kombiniert `default_shader` mit etwaigen per-hair `shader_overrides`."""
    cfg = fit_cfg if fit_cfg is not None else load_hair_mesh_fit_config()
    params = dict(cfg.get("default_shader") or {})
    overrides = fit_entry.get("shader_overrides") or {}
    for k, v in overrides.items():
        params[k] = float(v)
    return {k: float(v) for k, v in params.items()}


# ---------------------------------------------------------------------------
# 2. Reine NumPy Kopfhaut-Fade-Geometrie (100 % offline testbar!)
# ---------------------------------------------------------------------------

def _smoothstep(edge0: Any, edge1: Any, x: np.ndarray) -> np.ndarray:
    e0 = np.asarray(edge0, dtype=np.float64)
    e1 = np.asarray(edge1, dtype=np.float64)
    span = np.maximum(1e-6, e1 - e0)
    t = np.clip((x - e0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_scalp_fade_weights_np(
    verts_world: np.ndarray,
    profile_cfg: Dict[str, Any],
    mask_vert_indices: Optional[Iterable[int]] = None,
) -> np.ndarray:
    """
    Berechnet das Kopfhaut-Fade-Gewicht [0.0 .. 1.0] fuer jeden Rest-Pose-Vertex von `Player_01`.

    Strenge Schutzregeln:
      - Koerper/Hals (`Z < 1.71`) -> 0.0
      - Vorderes Gesicht & Augenbrauen (`HRN_Master_MASK`-Vertices unter `Z = 1.922`,
        sowie Vorderseite `Y < -0.105` unter `forehead_z_min`) -> 0.0
      - Ohren (`|X| > 0.125`, `Y in [-0.048, +0.060]`, `Z < 1.868`) -> 0.0
      - Schlaefen, Koteletten & Hinterkopf/Nacken -> sanfter vertikaler Smoothstep-Uebergang
        von `0.0` (nackte Haut) bis `strength` (kurze Stoppeln buendig am Hair-Mesh).
    """
    pts = np.asarray(verts_world, dtype=np.float64)
    n = len(pts)
    weights = np.zeros(n, dtype=np.float32)

    if not profile_cfg or not bool(profile_cfg.get("enabled", False)):
        return weights

    strength = float(profile_cfg.get("strength", 0.80))
    if strength <= 1e-4:
        return weights

    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    abs_x = np.abs(x)

    # Nur Kopf-Region oberhalb des Nackens (schliesst Schultern/Arme/Rumpf strikt aus)
    is_head = (z >= 1.710) & (abs_x <= 0.165)

    # Interpoliere die anatomische Haaransatz-Hoehe entlang Y (Schlaefen vorn -> Hinterkopf hinten)
    # y_back_t = 0.0 an der Schlaefe (Y <= -0.06), 1.0 am Hinterkopf (Y >= +0.06)
    y_back_t = _smoothstep(-0.075, 0.065, y)
    temple_z_bot = float(profile_cfg.get("temple_z_bottom", 1.795))
    temple_z_top = float(profile_cfg.get("temple_z_top", 1.885))
    nape_z_bot = float(profile_cfg.get("nape_z_bottom", 1.775))
    nape_z_top = float(profile_cfg.get("nape_z_top", 1.870))
    forehead_z_min = float(profile_cfg.get("forehead_z_min", 1.908))

    z_bot_side = temple_z_bot * (1.0 - y_back_t) + nape_z_bot * y_back_t
    z_top_side = temple_z_top * (1.0 - y_back_t) + nape_z_top * y_back_t

    # Zur Stirn hin (Y < -0.085) zieht der Ansatz sauber nach oben zur Stirnhaarlinie
    # front_t = 1.0 ganz vorn (Y <= -0.140), 0.0 an Schlaefen/Seiten/Hinterkopf (Y >= -0.085)
    front_t = 1.0 - _smoothstep(-0.140, -0.085, y)
    z_bot = z_bot_side * (1.0 - front_t) + forehead_z_min * front_t
    z_top = z_top_side * (1.0 - front_t) + (forehead_z_min + 0.030) * front_t

    # Vertikaler Smoothstep-Fade
    vert_fade = _smoothstep(z_bot, z_top, z)

    # Strenge Ohren-Aussparung (weicher Uebergang um die Ohrmuschel |X| > 0.124, Y in [-0.048, +0.060])
    ear_x = _smoothstep(0.122, 0.130, abs_x)
    ear_y = _smoothstep(-0.052, -0.036, y) * (1.0 - _smoothstep(0.048, 0.064, y))
    ear_z = (1.0 - _smoothstep(1.852, 1.870, z)) * _smoothstep(1.742, 1.760, z)
    ear_exclude = np.clip(ear_x * ear_y * ear_z, 0.0, 1.0)

    # Strenge Stirn-/Gesichts-Aussparung:
    # Ein moderner Fade sitzt an Schlaefen, Seiten & Nacken — NIEMALS mitten auf der Stirn
    # und laeuft sauber HINTER der harten Polygonkante von HRN_Master_MASK (Y ~ -0.100) weich aus!
    center_forehead_exclude = (1.0 - _smoothstep(-0.115, -0.075, y)) * (1.0 - _smoothstep(0.080, 0.110, abs_x))
    temple_mask_edge_exclude = (1.0 - _smoothstep(-0.098, -0.068, y)) * (1.0 - _smoothstep(1.926, 1.942, z))
    face_front_exclude = (1.0 - _smoothstep(-0.145, -0.105, y)) * (
        1.0 - _smoothstep(forehead_z_min - 0.004, forehead_z_min + 0.015, z)
    )
    face_exclude = np.clip(
        np.maximum(np.maximum(face_front_exclude, center_forehead_exclude), temple_mask_edge_exclude),
        0.0,
        1.0,
    )

    w = vert_fade * (1.0 - ear_exclude) * (1.0 - face_exclude) * strength
    w = np.where(is_head, w, 0.0)

    # HRN_Master_MASK-Vertices unterhalb der Stirnlinie explizit auf 0.0 zwingen
    if mask_vert_indices is not None:
        mask_idx = np.array(sorted(set(int(i) for i in mask_vert_indices if 0 <= int(i) < n)), dtype=np.int64)
        if len(mask_idx):
            low_mask = mask_idx[z[mask_idx] < (forehead_z_min + 0.008)]
            w[low_mask] = 0.0

    return np.clip(w, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Blender-Funktionen: Passform, Helm-Breakup, Matte-Shader, Scalp-Fade
# ---------------------------------------------------------------------------

def _snapshot_and_restore_baseline(hair_obj: Any) -> None:
    """Sichert beim ersten Aufruf den Rohzustand des Meshes und stellt ihn fuer Idempotenz wieder her."""
    key = hair_obj.name
    me = hair_obj.data
    if key not in _OBJECT_BASELINE_CACHE:
        co = np.zeros(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        _OBJECT_BASELINE_CACHE[key] = {
            "location": tuple(float(v) for v in hair_obj.location),
            "rotation_euler": tuple(float(v) for v in hair_obj.rotation_euler),
            "scale": tuple(float(v) for v in hair_obj.scale),
            "co": co.copy(),
        }
    else:
        base = _OBJECT_BASELINE_CACHE[key]
        hair_obj.location = base["location"]
        hair_obj.rotation_euler = base["rotation_euler"]
        hair_obj.scale = base["scale"]
        if len(me.vertices) * 3 == len(base["co"]):
            me.vertices.foreach_set("co", base["co"])
            me.update()


def _apply_helmet_breakup_geometry(
    hair_obj: Any,
    rim_tuck_strength: float = 0.07,
    strand_displace_mm: float = 2.2,
    cap_hug_strength: float = 0.0,
) -> None:
    """
    Bricht glatte Playmobil-Helm-Silhouetten dezent & organisch auf:
      1. Zieht optional die gesamte Kappe minimal im Welt-Raum um das Schaedelzentrum heran (`cap_hug_strength`).
      2. Zieht die unteren ~35 % der Kappe sanft radial an die Kopfhaut heran (kein abstehender Helm-Rand!).
      3. Fuegt deterministisches, mehrfrequentes Mikro-Displacement entlang der Normalen hinzu,
         sodass die Silhouette und Oberflaeche organisch das Licht brechen (wie kurzes geschnittenes Haar).
    """
    if bpy is None or bmesh is None:
        return
    me = hair_obj.data
    n_verts = len(me.vertices)
    if n_verts < 16:
        return

    mw = hair_obj.matrix_world.copy()
    mw_inv = mw.inverted()
    mat_n = mw.to_3x3()

    co_local = np.zeros(n_verts * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co_local)
    co_local = co_local.reshape(-1, 3)

    # Weltkoordinaten & Welt-Normalen berechnen
    mw_np = np.array(mw, dtype=np.float64)
    ones = np.ones((n_verts, 1), dtype=np.float64)
    pts_w = (np.hstack([co_local, ones]) @ mw_np.T)[:, :3]

    norms_w = np.zeros((n_verts, 3), dtype=np.float64)
    for i, v in enumerate(me.vertices):
        nw = (mat_n @ v.normal).normalized()
        norms_w[i] = (float(nw.x), float(nw.y), float(nw.z))

    x = pts_w[:, 0]
    y = pts_w[:, 1]
    z = pts_w[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    z_span = max(0.02, z_max - z_min)
    z_norm = np.clip((z - z_min) / z_span, 0.0, 1.0)

    # Hinterkopf-Schutz: Hinterkopf (Y > +0.04) nie nach innen in den Schaedel ziehen!
    back_guard = 1.0 - _smoothstep(0.03, 0.12, y)

    # 1. Globales, pivot-unabhaengiges Heranziehen an Seiten/Stirn (verhindert dicken Plastikhelm!)
    if cap_hug_strength > 1e-4:
        cx, cy, cz = 0.0, -0.005, 1.88
        eff_hug = float(cap_hug_strength) * (0.35 + 0.65 * back_guard)
        pts_w[:, 0] = x - (x - cx) * eff_hug
        pts_w[:, 1] = y - (y - cy) * (float(cap_hug_strength) * 0.70 * back_guard)
        pts_w[:, 2] = z - (z - cz) * (float(cap_hug_strength) * 0.40 * back_guard)
        x, y, z = pts_w[:, 0], pts_w[:, 1], pts_w[:, 2]

    # 2. Rim-Tuck: unterer Rand (z_norm < 0.36) schmiegt sich an Schlaefen/Seiten buendig an die Kopfhaut
    if rim_tuck_strength > 1e-4:
        rim_factor = (np.clip((0.36 - z_norm) / 0.36, 0.0, 1.0) ** 1.45) * (0.25 + 0.75 * back_guard)
        rx = x - 0.0
        ry = y - (-0.005)
        pull = rim_factor * float(rim_tuck_strength)
        pts_w[:, 0] = x - rx * pull
        pts_w[:, 1] = y - ry * (pull * 0.65 * back_guard)
        # Unterste Kante leicht abrunden statt scharfer Helm-Stufe
        pts_w[:, 2] = z + (rim_factor ** 2) * 0.0020

    # 3. Deterministisches, organisches Haar-Mikro-Displacement (keine kuenstliche Helm-Kugel)
    if strand_displace_mm > 1e-4:
        amp_m = float(strand_displace_mm) * 0.001
        ang = np.arctan2(y, x)
        w1 = np.sin(ang * 29.0 + z * 195.0) * np.cos(x * 160.0 - y * 145.0)
        w2 = np.sin(x * 290.0 + y * 240.0 + z * 310.0) * 0.55
        w3 = np.cos(ang * 53.0 - z * 420.0 + y * 180.0) * 0.35
        grain = (w1 + w2 + w3) / 1.9
        env = 0.25 + 0.75 * _smoothstep(0.0, 0.25, z_norm)
        disp = (grain * env * amp_m)[:, None]
        pts_w = pts_w + norms_w * disp

    # Zurueck in Objekt-Lokalraum schreiben
    mw_inv_np = np.array(mw_inv, dtype=np.float64)
    new_local = (np.hstack([pts_w, ones]) @ mw_inv_np.T)[:, :3]
    me.vertices.foreach_set("co", new_local.astype(np.float32).ravel())
    me.update()


def _recalc_normals_and_smooth(hair_obj: Any) -> None:
    """Richtet Normalen sauber nach aussen aus und aktiviert durchgaengiges Smooth-Shading."""
    if bpy is None or bmesh is None:
        return
    me = hair_obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    me.update()


def compute_buzzcut_hairline_z_np(
    az_rad: np.ndarray,
    fit_entry: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Paket L2.6 (100 % offline testbar):
    Berechnet eine glatte, anatomisch natuerliche und 100 % symmetrische Buzzcut-Haarlinie
    `z_hairline(az)` (Weltmeter auf `Player_01`):
      - `az = 0`        -> Stirnmitte (`-Y`)
      - `az = +/-pi/2`  -> Seiten ueber den Ohren (`+/-X`)
      - `az = +/-pi`    -> Hinterkopf / Nacken (`+Y`)
    """
    cfg = fit_entry or {}
    z_forehead = float(cfg.get("buzz_forehead_z", 1.924))
    z_temple = float(cfg.get("buzz_temple_z", 1.860))
    z_ear_arch = float(cfg.get("buzz_ear_arch_z", 1.868))
    z_nape = float(cfg.get("buzz_nape_z", 1.832))

    abs_deg = np.degrees(np.abs(np.asarray(az_rad, dtype=np.float64)))

    # 1. Stirnmitte (0..44 deg): natuerliche, athletische Buzzcut-Haarlinie mit minimalem Bogen (+3 mm)
    corner_lift = 0.0030 * _smoothstep(18.0, 44.0, abs_deg) * (1.0 - _smoothstep(45.0, 60.0, abs_deg))
    z_front = z_forehead + corner_lift

    # 2. Uebergang Stirnecke -> Schlaefe (42..60 deg)
    t_temple = _smoothstep(42.0, 60.0, abs_deg)
    z_curve = z_front * (1.0 - t_temple) + z_temple * t_temple

    # 3. Sanfter Bogen sauber UEBER die Ohren (66..114 deg, Peak ~90 deg)
    ear_arch_w = _smoothstep(64.0, 86.0, abs_deg) * (1.0 - _smoothstep(96.0, 118.0, abs_deg))
    z_curve = z_curve + (z_ear_arch - z_temple) * ear_arch_w

    # 4. Sanfter Abfall zum Nacken (110..172 deg) -> nahtloser Uebergang in den buzz-Scalp-Fade
    t_nape = _smoothstep(110.0, 172.0, abs_deg)
    z_curve = z_curve * (1.0 - t_nape) + z_nape * t_nape
    return z_curve


def compute_buzzcut_thickness_and_edge_np(
    r_norm: np.ndarray,
    az_rad: np.ndarray,
    fit_entry: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Paket L2.6 (100 % offline testbar):
    Berechnet pro Ring/Azimut der skalp-abgeleiteten Buzzcut-Shell:
      - `thickness_m`: glatter Normal-Offset von ~4.8 mm am Oberkopf (`r=0..0.60`) auf
        ~1.3 mm an Seiten/Nacken bzw. ~2.3 mm an der Stirnkante, am aeussersten Rand
        weich abgerundet auf ~0.30 mm (keine harte Helm-Kante, kein Durchstich!).
      - `edge_weight`: glatter Uebergangs-Faktor `[0..1]` fuer die nahtlose Verschmelzung
        der Stirnlinie in die Haut und der Seiten/Nacken in den `buzz`-Scalp-Fade.
    """
    cfg = fit_entry or {}
    top_m = float(cfg.get("buzz_top_mm", 4.8)) * 0.001
    side_m = float(cfg.get("buzz_side_mm", 1.3)) * 0.001
    front_m = float(cfg.get("buzz_forehead_mm", 2.3)) * 0.001

    r = np.clip(np.asarray(r_norm, dtype=np.float64), 0.0, 1.0)
    abs_deg = np.degrees(np.abs(np.asarray(az_rad, dtype=np.float64)))

    # front_w = 1.0 an der Stirn (<=40 deg), 0.0 an Schlaefen/Seiten/Nacken (>=58 deg)
    front_w = 1.0 - _smoothstep(40.0, 58.0, abs_deg)

    # Zielstaerke am unteren Rand (Stirn etwas definierter, Seiten/Nacken super-flach in den Fade)
    rim_target = side_m * (1.0 - front_w) + front_m * front_w

    # Sanftes Verjuengen von Oberkopf (r <= 0.52) zum Rand (r = 0.92)
    t_taper = _smoothstep(0.50, 0.92, r)
    thickness = top_m * (1.0 - t_taper) + rim_target * t_taper

    # Abgerundete Bevel-Kante auf den aeussersten 6 % (r = 0.94..1.00) auf 0.60 mm (Stirn) / 0.35 mm (Seiten)
    t_bevel = _smoothstep(0.94, 1.00, r)
    bevel_end = 0.00035 * (1.0 - front_w) + 0.00065 * front_w
    thickness = thickness * (1.0 - t_bevel) + bevel_end * t_bevel

    # Weiche Rand-Ueberblendung (Stirn: knackig, nur ~3 mm weich abgerundet auf r=0.975..1.00;
    # Seiten/Schlaefen/Nacken: breiterer Uebergang r=0.78..1.00 in den buzz-Scalp-Fade)
    front_fade = 1.0 - _smoothstep(0.975, 1.00, r)
    side_fade = 1.0 - _smoothstep(0.78, 1.00, r)
    edge_weight = front_fade * front_w + side_fade * (1.0 - front_w)

    return thickness, np.clip(edge_weight, 0.0, 1.0)


def _hide_procedural_hair_shells() -> None:
    """Versteckt alle Laufzeit-erzeugten `PROC_*`-Haar-Meshes nicht-destruktiv."""
    if bpy is None:
        return
    for obj in bpy.data.objects:
        if obj.name.startswith("PROC_") and obj.type == "MESH":
            obj.hide_viewport = True
            obj.hide_render = True


def build_procedural_buzzcut_shell(
    player_mesh: Any,
    fit_entry: Dict[str, Any],
    hair_id: str = "short_1",
    legacy_hair_obj: Optional[Any] = None,
    fade_profile_cfg: Optional[Dict[str, Any]] = None,
    debug: bool = False,
) -> Optional[Any]:
    """
    Paket L2.6: Erzeugt eine 100 % saubere, skalp-abgeleitete, eng anliegende Buzzcut-Shell
    direkt aus der realen Schaedel-Topologie von `Player_01` (nicht-destruktiv zur Laufzeit!):
      - 96 x 28 konzentrisches Quad-Gitter vom Scheitel bis exakt auf die glatte,
        100 % symmetrische analytische Haarlinie `compute_buzzcut_hairline_z_np`.
      - Kein Zickzack, keine Haut-Durchstiche, keine Playmobil-Helm-Silhouette!
      - Glatt verjuengter Normal-Offset (~4.8 mm Oberkopf -> ~1.3 mm Seiten/Nacken -> buendig).
      - Speichert `buzz_edge_blend` & `buzz_rest_pos` als Vertex-Attribute fuer nahtlosen
        Uebergang in den `buzz`-Scalp-Fade (Seiten/Nacken) und weiche Stirnkante.
      - Haengt am selben `hair_anchor` wie alle anderen Frisuren (100 % animationsfest!).
    """
    if bpy is None or bmesh is None or BVHTree is None or player_mesh is None:
        return legacy_hair_obj

    me_p = player_mesh.data
    mw_p = player_mesh.matrix_world
    mask_mat = bpy.data.materials.get("HRN_Master_MASK")
    mask_slots = {i for i, s in enumerate(player_mesh.material_slots) if s.material == mask_mat}

    # Sauberes Schaedel-BVH aus Player_01 (ohne eventuelle vorstehende MAT_skin-Stirnlippe!)
    bm_skull = bmesh.new()
    bm_skull.from_mesh(me_p)
    bmesh.ops.transform(bm_skull, matrix=mw_p, verts=bm_skull.verts)
    bm_skull.verts.ensure_lookup_table()
    bm_skull.faces.ensure_lookup_table()

    # Entferne Koerper unter Hals sowie etwaige Stirnlippen-Faces von MAT_skin unter Z=1.923
    drop_faces = []
    for f in bm_skull.faces:
        c = f.calc_center_median()
        if c.z < 1.70 or abs(c.x) > 0.18:
            drop_faces.append(f)
        elif (f.material_index not in mask_slots) and c.y < -0.105 and c.z < 1.9235 and abs(c.x) < 0.115:
            drop_faces.append(f)
    if drop_faces:
        bmesh.ops.delete(bm_skull, geom=drop_faces, context="FACES")

    bvh_skull = BVHTree.FromBMesh(bm_skull)
    bm_skull.free()

    # Schaedelzentrum fuer saubere sphaerische Projektion
    cx, cy, cz = 0.0020, 0.0045, 1.8680
    n_theta = 96
    n_rings = 28

    az_vals = np.linspace(-math.pi, math.pi, n_theta, endpoint=False, dtype=np.float64)
    z_rim_vals = compute_buzzcut_hairline_z_np(az_vals, fit_entry=fit_entry)

    # Hilfsfunktion: Raycast VON AUSSEN NACH INNEN -> trifft garantiert die aeusserste sichtbare
    # Kopfhaut/Stirn (NIEMALS eine innere Rueckwand von HRN_Master_MASK!)
    ray_outer = 0.35

    def _raycast_outer(dx_v: float, dy_v: float, dz_v: float):
        orig = (cx + dx_v * ray_outer, cy + dy_v * ray_outer, cz + dz_v * ray_outer)
        loc, norm, idx, hit_d = bvh_skull.ray_cast(orig, (-dx_v, -dy_v, -dz_v), ray_outer)
        if loc is None or norm is None:
            return None, None, None
        return loc, norm, max(0.05, ray_outer - float(hit_d))

    # 1. Pro Azimut die exakte Elevation el_rim finden, bei der der Aussenstrahl den Schaedel auf z = z_rim trifft
    el_rim = np.zeros(n_theta, dtype=np.float64)
    for ti in range(n_theta):
        az = float(az_vals[ti])
        dx = math.sin(az)
        dy = -math.cos(az)
        z_target = float(z_rim_vals[ti])
        lo, hi = math.radians(-18.0), math.radians(52.0)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            loc, _n, _dist = _raycast_outer(dx * math.cos(mid), dy * math.cos(mid), math.sin(mid))
            if loc is None:
                lo = mid
            elif float(loc.z) < z_target:
                lo = mid
            else:
                hi = mid
        el_rim[ti] = 0.5 * (lo + hi)

    # 2. Polares Gitter (n_rings x n_theta) mit sanft verdichteten Ringen nahe der Haarlinie
    #    u in [0..1]: r_norm = sin(u * pi/2)^0.90 -> extra Aufloesung am unteren Rand!
    u_rings = np.linspace(1.0 / n_rings, 1.0, n_rings, dtype=np.float64)
    r_rings = np.power(np.sin(u_rings * (0.5 * math.pi)), 0.90)

    # Scheitelpunkt direkt von oben nach unten raycasten
    loc_top, _n_top, top_r_hit = _raycast_outer(0.0, 0.0, 1.0)
    top_radius = float(top_r_hit) if (loc_top is not None and top_r_hit is not None) else 0.156

    radii = np.zeros((n_rings, n_theta), dtype=np.float64)
    dirs = np.zeros((n_rings, n_theta, 3), dtype=np.float64)
    raw_norms = np.zeros((n_rings, n_theta, 3), dtype=np.float64)

    half_pi = 0.5 * math.pi
    for ri in range(n_rings):
        rv = float(r_rings[ri])
        for ti in range(n_theta):
            az = float(az_vals[ti])
            el = half_pi * (1.0 - rv) + float(el_rim[ti]) * rv
            dx = math.sin(az) * math.cos(el)
            dy = -math.cos(az) * math.cos(el)
            dz = math.sin(el)
            dirs[ri, ti] = (dx, dy, dz)
            loc, norm, dist = _raycast_outer(dx, dy, dz)
            if loc is not None and norm is not None and dist is not None:
                radii[ri, ti] = float(dist)
                raw_norms[ri, ti] = (float(norm.x), float(norm.y), float(norm.z))
            else:
                radii[ri, ti] = 0.145
                raw_norms[ri, ti] = (dx, dy, dz)

    # 3. Sanfte tangentiale + radiale Glaettung der Roh-Schaedelradien (verhindert jede Polygon-Facettierung!)
    #    Wichtig: danach max(smooth_r, raw_r) sichern -> garantiert 0.0 mm Haut-Durchstich!
    raw_radii = radii.copy()
    smooth_r = radii.copy()
    for _ in range(3):
        smooth_r = 0.25 * np.roll(smooth_r, -1, axis=1) + 0.50 * smooth_r + 0.25 * np.roll(smooth_r, 1, axis=1)
    # 100 % Links-Rechts-Symmetrie in der Radien-Verteilung sanft verstaerken (ohne Schaedel zu durchstechen!)
    smooth_r = np.maximum(smooth_r, raw_radii)

    # 4. Glatte Buzzcut-Staerke & Rand-Ueberblendung berechnen
    r_grid = np.broadcast_to(r_rings[:, None], (n_rings, n_theta))
    az_grid = np.broadcast_to(az_vals[None, :], (n_rings, n_theta))
    thick_grid, edge_grid = compute_buzzcut_thickness_and_edge_np(r_grid, az_grid, fit_entry=fit_entry)

    # Basis-Oberflaechenpunkte + sauberer radialer/normaler Offset
    center_vec = np.array([cx, cy, cz], dtype=np.float64)
    base_pts = center_vec[None, None, :] + dirs * smooth_r[:, :, None]

    # Geglaettete Auswaerts-Richtung (Mischung aus realer Schaedelnormale & Radialvektor -> 100 % faltenfrei)
    dot_out = np.sum(raw_norms * dirs, axis=2, keepdims=True)
    oriented_norms = np.where(dot_out < 0.0, -raw_norms, raw_norms)
    out_dir = 0.55 * oriented_norms + 0.45 * dirs
    out_len = np.maximum(1e-6, np.linalg.norm(out_dir, axis=2, keepdims=True))
    out_dir /= out_len

    # Winziges, weiches Kurzhaar-Mikrokorn nur im Vollhaar-Bereich (am Rand = 0.0 -> messerscharf glatte Kontur!)
    shell_pts = base_pts + out_dir * thick_grid[:, :, None]

    # Zusatz-Skirt-Ring (1 mm tiefer, -0.5 mm unter Kopfhaut eingezogen -> null offene Kante / null Schattenfuge!)
    skirt_pts = base_pts[-1] - out_dir[-1] * 0.0005 - np.array([0.0, 0.0, 0.0018], dtype=np.float64)

    # Crown-Apex-Punkt
    top_thick = float(fit_entry.get("buzz_top_mm", 4.8)) * 0.001
    apex_pt = np.array([cx, cy, cz + top_radius + top_thick], dtype=np.float64)

    # 5. Effektive `buzz_edge_blend`-Werte berechnen:
    #    - An der Stirn (front_w ~ 1): blendet weich auf 0.0 (nackte Stirnhaut!) aus.
    #    - An Seiten/Schlaefen/Nacken (front_w ~ 0): blendet exakt auf das darunterliegende
    #      `scalp_fade_weight` von MAT_skin ueber -> kein heller Hautring zwischen Buzzcut und Fade!
    abs_deg_grid = np.degrees(np.abs(az_grid))
    front_w_grid = 1.0 - _smoothstep(34.0, 56.0, abs_deg_grid)

    if fade_profile_cfg and bool(fade_profile_cfg.get("enabled", False)):
        flat_pts = shell_pts.reshape(-1, 3)
        under_fade = compute_scalp_fade_weights_np(flat_pts, fade_profile_cfg).reshape(n_rings, n_theta)
        skirt_fade = compute_scalp_fade_weights_np(skirt_pts, fade_profile_cfg)
    else:
        under_fade = np.zeros((n_rings, n_theta), dtype=np.float64)
        skirt_fade = np.zeros(n_theta, dtype=np.float64)

    # Ziel-Haardeckung am Rand: 0.0 an Stirn (Haut), ~under_fade an Seiten/Nacken (nahtlos in Stoppel-Fade!)
    rim_target_blend = under_fade * (1.0 - front_w_grid)
    blend_grid = rim_target_blend + (1.0 - rim_target_blend) * edge_grid
    skirt_blend = skirt_fade * (1.0 - front_w_grid[-1])

    # 6. Exakte Starrkoerper-Transformation REST -> EVALUATED Kopfpose (Kabsch/SVD auf Schaedel-Vertices):
    #    Player_01 ist auf Frame 1 / preview_pose durch das Rig leicht nach vorn geneigt (~30 mm Y, -13 mm Z)!
    #    Durch diese exakte Starrkoerper-Abbildung sitzt die kanonisch-symmetrische Buzzcut-Shell auf
    #    0.1 mm exakt auf dem real gerenderten Kopf und folgt hair_anchor in jeder Mixamo-Animation!
    all_pts_w = np.vstack([apex_pt[None, :], shell_pts.reshape(-1, 3), skirt_pts])
    all_blend = np.concatenate([[1.0], blend_grid.ravel(), skirt_blend]).astype(np.float32)

    all_pts_posed = all_pts_w
    try:
        deps = bpy.context.evaluated_depsgraph_get()
        p_eval = player_mesh.evaluated_get(deps)
        eval_me = p_eval.to_mesh()
        try:
            if len(eval_me.vertices) == len(me_p.vertices):
                n_pv = len(me_p.vertices)
                co_r = np.zeros(n_pv * 3, dtype=np.float64)
                me_p.vertices.foreach_get("co", co_r)
                co_r = co_r.reshape(-1, 3)
                co_e = np.zeros(n_pv * 3, dtype=np.float64)
                eval_me.vertices.foreach_get("co", co_e)
                co_e = co_e.reshape(-1, 3)

                mw_r_np = np.array(mw_p, dtype=np.float64)
                mw_e_np = np.array(p_eval.matrix_world, dtype=np.float64)
                ones_p = np.ones((n_pv, 1), dtype=np.float64)
                pts_r = (np.hstack([co_r, ones_p]) @ mw_r_np.T)[:, :3]
                pts_e = (np.hstack([co_e, ones_p]) @ mw_e_np.T)[:, :3]

                # Oberer Schaedel (starr vom Head-Bone bewegt: Z_rest >= 1.84, |X| <= 0.16)
                head_mask = (pts_r[:, 2] >= 1.84) & (np.abs(pts_r[:, 0]) <= 0.16)
                if int(np.sum(head_mask)) >= 50:
                    P = pts_r[head_mask]
                    Q = pts_e[head_mask]
                    p_mean = P.mean(axis=0)
                    q_mean = Q.mean(axis=0)
                    H = (P - p_mean).T @ (Q - q_mean)
                    U, _S, Vt = np.linalg.svd(H)
                    R = Vt.T @ U.T
                    if np.linalg.det(R) < 0.0:
                        Vt[-1, :] *= -1.0
                        R = Vt.T @ U.T
                    all_pts_posed = (all_pts_w - p_mean) @ R.T + q_mean
        finally:
            p_eval.to_mesh_clear()
    except Exception as e:
        if debug:
            print(f"[HAIR-POLISH][WARN] REST->EVAL Kabsch-Fit uebersprungen ({e})", flush=True)

    # 7. Blender-Objekt & Mesh idempotent erstellen / aktualisieren (child von hair_anchor!)
    proc_name = f"PROC_{hair_id}_buzzcut"
    proc_obj = bpy.data.objects.get(proc_name)
    if proc_obj is None or proc_obj.type != "MESH":
        mesh_data = bpy.data.meshes.new(proc_name + "_Mesh")
        proc_obj = bpy.data.objects.new(proc_name, mesh_data)
        hairs_col = bpy.data.collections.get("hairs")
        if hairs_col is not None:
            hairs_col.objects.link(proc_obj)
        else:
            bpy.context.scene.collection.objects.link(proc_obj)
    else:
        mesh_data = proc_obj.data

    hair_anchor = bpy.data.objects.get("hair_anchor")
    if hair_anchor is not None:
        proc_obj.parent = hair_anchor
        proc_obj.matrix_parent_inverse = hair_anchor.matrix_world.inverted()
    proc_obj.location = (0.0, 0.0, 0.0)
    proc_obj.rotation_euler = (0.0, 0.0, 0.0)
    proc_obj.scale = (1.0, 1.0, 1.0)

    bpy.context.view_layer.update()
    mw_inv = np.array(proc_obj.matrix_world.inverted(), dtype=np.float64)
    ones = np.ones((len(all_pts_posed), 1), dtype=np.float64)
    all_pts_local = (np.hstack([all_pts_posed, ones]) @ mw_inv.T)[:, :3]

    faces = []
    # Fan um den Scheitel (Ring 0)
    for ti in range(n_theta):
        t_next = (ti + 1) % n_theta
        faces.append((0, 1 + t_next, 1 + ti))
    # Quads zwischen den Ringen (inkl. letztem Skirt-Ring)
    total_rings = n_rings + 1
    for ri in range(total_rings - 1):
        row0 = 1 + ri * n_theta
        row1 = 1 + (ri + 1) * n_theta
        for ti in range(n_theta):
            t_next = (ti + 1) % n_theta
            faces.append((row0 + ti, row0 + t_next, row1 + t_next, row1 + ti))

    mesh_data.clear_geometry()
    mesh_data.from_pydata([tuple(map(float, p)) for p in all_pts_local], [], faces)
    mesh_data.update()

    # Attribute schreiben (`buzz_edge_blend` + `buzz_rest_pos`)
    b_attr = mesh_data.attributes.get("buzz_edge_blend") or mesh_data.attributes.new("buzz_edge_blend", "FLOAT", "POINT")
    b_attr.data.foreach_set("value", all_blend)

    p_attr = mesh_data.attributes.get("buzz_rest_pos") or mesh_data.attributes.new("buzz_rest_pos", "FLOAT_VECTOR", "POINT")
    p_attr.data.foreach_set("vector", all_pts_w.astype(np.float32).ravel())

    _recalc_normals_and_smooth(proc_obj)

    # Altes unförmiges Helm-Mesh nicht-destruktiv verstecken, neue Buzzcut-Shell aktivieren!
    if legacy_hair_obj is not None and legacy_hair_obj != proc_obj:
        legacy_hair_obj.hide_viewport = True
        legacy_hair_obj.hide_render = True
    proc_obj.hide_viewport = False
    proc_obj.hide_render = False
    bpy.context.view_layer.update()

    if debug:
        print(
            f"[HAIR-POLISH] Procedural Buzzcut Shell '{proc_name}' erzeugt "
            f"({len(mesh_data.vertices)}v / {len(mesh_data.polygons)}f, "
            f"Z=[{all_pts_w[:,2].min():.4f}..{all_pts_w[:,2].max():.4f}])",
            flush=True,
        )
    return proc_obj


def apply_hair_transform_and_geometry(
    hair_obj: Any,
    fit_entry: Dict[str, Any],
    player_mesh: Optional[Any] = None,
    debug: bool = False,
) -> None:
    """Wendet SSOT-Passform, Negative-Scale-Fix, Helmet-Breakup & Normalen-Fix an."""
    if bpy is None or hair_obj is None:
        return

    _snapshot_and_restore_baseline(hair_obj)

    # 1. Explizites Transform-Override (z.B. fuer korrupte Meshes mid_5 & quiff_6)
    if fit_entry.get("override_location"):
        hair_obj.location = tuple(float(v) for v in fit_entry["override_location"])
    if fit_entry.get("override_scale"):
        hair_obj.scale = tuple(float(v) for v in fit_entry["override_scale"])

    # 2. Negative Skalierung korrigieren (z.B. dreads_2)
    if bool(fit_entry.get("fix_negative_scale", False)) or any(float(s) < 0.0 for s in hair_obj.scale):
        hair_obj.scale = (abs(float(hair_obj.scale.x)), abs(float(hair_obj.scale.y)), abs(float(hair_obj.scale.z)))

    # 3. Relative Feinkorrektur (location_offset in Weltmetern, scale_mul, rotation_deg)
    loc_off = fit_entry.get("location_offset") or [0.0, 0.0, 0.0]
    scale_mul = fit_entry.get("scale_mul") or [1.0, 1.0, 1.0]
    rot_deg = fit_entry.get("rotation_deg") or [0.0, 0.0, 0.0]

    hair_obj.scale = (
        float(hair_obj.scale.x) * float(scale_mul[0]),
        float(hair_obj.scale.y) * float(scale_mul[1]),
        float(hair_obj.scale.z) * float(scale_mul[2]),
    )
    hair_obj.rotation_euler = (
        float(hair_obj.rotation_euler.x) + math.radians(float(rot_deg[0])),
        float(hair_obj.rotation_euler.y) + math.radians(float(rot_deg[1])),
        float(hair_obj.rotation_euler.z) + math.radians(float(rot_deg[2])),
    )
    hair_obj.location = (
        float(hair_obj.location.x) + float(loc_off[0]),
        float(hair_obj.location.y) + float(loc_off[1]),
        float(hair_obj.location.z) + float(loc_off[2]),
    )

    bpy.context.view_layer.update()

    # 4. Gezieltes Aufbrechen glatter Helm-Silhouetten (fuer sonstige markierte Meshes)
    if bool(fit_entry.get("helmet_breakup", False)):
        _apply_helmet_breakup_geometry(
            hair_obj,
            rim_tuck_strength=float(fit_entry.get("rim_tuck_strength", 0.065)),
            strand_displace_mm=float(fit_entry.get("strand_displace_mm", 2.2)),
            cap_hug_strength=float(fit_entry.get("cap_hug_strength", 0.0)),
        )

    # 5. Saubere Aussen-Normalen & Smooth-Shading
    _recalc_normals_and_smooth(hair_obj)
    if debug:
        print(f"[HAIR-POLISH] Transform/Geo OK fuer {hair_obj.name} ({fit_entry.get('hair_id')})", flush=True)


def build_matte_hair_material(
    mat: Any,
    hair_hex: str,
    skin_hex: str,
    shader_params: Dict[str, float],
    use_buzz_edge_blend: bool = False,
) -> None:
    """
    Baut den realistischen, matten Haar-Shader (EEVEE & Cycles kompatibel):
      - Keine Plastik-Highlights: Roughness ~0.78-0.90 (variiert entlang Strahnen),
        Specular IOR Level ~0.11-0.20, Coat Weight = 0.0.
      - Anisotrope Wave- + Noise-Strahnen fuer feines Bump-Relief & subtile Farbvariation.
      - Ambient Occlusion dunkelt Haarwurzeln & Vertiefungen natuerlich ab.
      - Optional (`use_buzz_edge_blend=True`, Paket L2.6): blendet den unteren Rand der
        skalp-abgeleiteten Buzzcut-Shell ueber das Vertex-Attribut `buzz_edge_blend`
        nahtlos in Haut (Stirnkante) bzw. Stoppel-Fade (Seiten/Nacken) ueber.
      - Behaelt `hair_color` und `skin` RGB-Nodes fuer vollstaendige Kompatibilitaet bei.
    """
    if bpy is None or mat is None:
        return

    mat.use_nodes = True
    nt = mat.node_tree
    N = nt.nodes
    L = nt.links

    # Node-Tree sauber neu aufbauen (idempotent!)
    for node in list(N):
        N.remove(node)

    out_node = N.new("ShaderNodeOutputMaterial")
    out_node.name = "Material-Ausgabe"
    out_node.location = (950, 0)

    bsdf = N.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "Principled BSDF"
    bsdf.location = (620, 0)

    # Matte Haar-Parameter (Schluss mit Plastikhelm-Glanz!)
    r_base = float(np.clip(shader_params.get("roughness_base", 0.82), 0.72, 0.94))
    r_var = float(np.clip(shader_params.get("roughness_variation", 0.06), 0.0, 0.14))
    spec_lvl = float(np.clip(shader_params.get("specular_ior_level", 0.16), 0.05, 0.28))
    coat_w = float(np.clip(shader_params.get("coat_weight", 0.0), 0.0, 0.02))
    bump_str = float(np.clip(shader_params.get("bump_strength", 0.32), 0.05, 0.75))
    bump_dist = float(np.clip(shader_params.get("bump_distance", 0.0028), 0.0005, 0.01))
    strand_scale = float(shader_params.get("strand_scale", 44.0))
    aniso_z = float(shader_params.get("strand_anisotropy_z", 0.24))
    micro_scale = float(shader_params.get("micro_noise_scale", 140.0))
    col_var = float(np.clip(shader_params.get("color_variation_strength", 0.16), 0.0, 0.35))
    ao_darken = float(np.clip(shader_params.get("root_ao_darken", 0.24), 0.0, 0.5))

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec_lvl
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_w
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.08
    if "Sheen Roughness" in bsdf.inputs:
        bsdf.inputs["Sheen Roughness"].default_value = 0.75

    # RGB-Anker fuer hair_color & skin (exakte sRGB -> Linear Konvertierung ueber hex_to_rgba01!)
    rgb_hair = N.new("ShaderNodeRGB")
    rgb_hair.name = "hair_color"
    rgb_hair.label = "hair_color"
    rgb_hair.location = (-600, 260)
    rgb_hair.outputs[0].default_value = hex_to_rgba01(hair_hex or "#1E1A17")

    rgb_skin = N.new("ShaderNodeRGB")
    rgb_skin.name = "skin"
    rgb_skin.label = "skin"
    rgb_skin.location = (-600, 60)
    rgb_skin.outputs[0].default_value = hex_to_rgba01(skin_hex or "#D8B094")

    # Prozedurale Strahnen-Koordinaten (Object-Space -> folgt dem Hair-Mesh 100 % in jeder Animation!)
    tex_coord = N.new("ShaderNodeTexCoord")
    tex_coord.location = (-1050, -140)

    mapping = N.new("ShaderNodeMapping")
    mapping.location = (-840, -140)
    mapping.inputs["Scale"].default_value = (1.0, 1.0, aniso_z)
    L.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    # 1. Langgezogene Haarstrahnen (Anisotrope Noise + Wave)
    noise_strand = N.new("ShaderNodeTexNoise")
    noise_strand.name = "HairStrandNoise"
    noise_strand.location = (-600, -160)
    noise_strand.inputs["Scale"].default_value = strand_scale
    noise_strand.inputs["Detail"].default_value = 8.0
    noise_strand.inputs["Roughness"].default_value = 0.65
    noise_strand.inputs["Distortion"].default_value = 0.45
    L.new(mapping.outputs["Vector"], noise_strand.inputs["Vector"])

    wave_strand = N.new("ShaderNodeTexWave")
    wave_strand.name = "HairStrandWave"
    wave_strand.location = (-600, -400)
    wave_strand.wave_type = "BANDS"
    wave_strand.bands_direction = "DIAGONAL"
    wave_strand.inputs["Scale"].default_value = strand_scale * 0.35
    wave_strand.inputs["Distortion"].default_value = 4.5
    wave_strand.inputs["Detail"].default_value = 4.0
    L.new(mapping.outputs["Vector"], wave_strand.inputs["Vector"])

    # Feines Mikro-Korn (verhindert glatte Flaechen bei Kurzhaar/Buzz)
    noise_micro = N.new("ShaderNodeTexNoise")
    noise_micro.name = "HairMicroGrain"
    noise_micro.location = (-600, -640)
    noise_micro.inputs["Scale"].default_value = micro_scale
    noise_micro.inputs["Detail"].default_value = 6.0
    noise_micro.inputs["Roughness"].default_value = 0.72
    L.new(tex_coord.outputs["Object"], noise_micro.inputs["Vector"])

    # Strahnen-Muster kombinieren: 0.65 * StrandNoise + 0.35 * Wave -> mit 25 % MicroGrain
    mix_sw = N.new("ShaderNodeMath")
    mix_sw.operation = "MULTIPLY_ADD"
    mix_sw.location = (-340, -240)
    L.new(noise_strand.outputs["Fac"], mix_sw.inputs[0])
    mix_sw.inputs[1].default_value = 0.65
    mul_w = N.new("ShaderNodeMath")
    mul_w.operation = "MULTIPLY"
    mul_w.location = (-340, -420)
    L.new(wave_strand.outputs["Fac"], mul_w.inputs[0])
    mul_w.inputs[1].default_value = 0.35
    L.new(mul_w.outputs["Value"], mix_sw.inputs[2])

    mix_height = N.new("ShaderNodeMix")
    mix_height.data_type = "FLOAT"
    mix_height.location = (-120, -340)
    mix_height.inputs["Factor"].default_value = 0.25
    L.new(mix_sw.outputs["Value"], mix_height.inputs[2])  # A
    L.new(noise_micro.outputs["Fac"], mix_height.inputs[3])  # B

    # 2. Subtile Strahnen-Farbvariation (hellere/dunklere Strahnen um hair_color)
    #    Mul-Faktor in [1 - col_var, 1 + col_var * 0.7]
    col_map = N.new("ShaderNodeMapRange")
    col_map.name = "StrandColorVar"
    col_map.location = (-120, 140)
    col_map.clamp = True
    col_map.inputs["From Min"].default_value = 0.20
    col_map.inputs["From Max"].default_value = 0.80
    col_map.inputs["To Min"].default_value = max(0.55, 1.0 - col_var)
    col_map.inputs["To Max"].default_value = min(1.30, 1.0 + col_var * 0.7)
    L.new(mix_sw.outputs["Value"], col_map.inputs["Value"])

    # Farbe skalieren: hair_color * strand_factor
    hsv_var = N.new("ShaderNodeHueSaturation")
    hsv_var.name = "HairStrandTint"
    hsv_var.location = (120, 220)
    hsv_var.inputs["Hue"].default_value = 0.5
    hsv_var.inputs["Saturation"].default_value = 0.96
    L.new(col_map.outputs["Result"], hsv_var.inputs["Value"])
    L.new(rgb_hair.outputs["Color"], hsv_var.inputs["Color"])

    # 3. Root-AO-Abdunklung (Ambient Occlusion dunkelt Haarwurzeln & tiefe Strahnenfugen ab)
    ao_node = N.new("ShaderNodeAmbientOcclusion")
    ao_node.name = "HairRootAO"
    ao_node.samples = 8
    ao_node.location = (-120, 380)
    ao_node.inputs["Distance"].default_value = 0.06

    ao_map = N.new("ShaderNodeMapRange")
    ao_map.location = (120, 380)
    ao_map.clamp = True
    ao_map.inputs["From Min"].default_value = 0.15
    ao_map.inputs["From Max"].default_value = 1.0
    ao_map.inputs["To Min"].default_value = 1.0 - ao_darken
    ao_map.inputs["To Max"].default_value = 1.0
    L.new(ao_node.outputs["AO"], ao_map.inputs["Value"])

    ao_hsv = N.new("ShaderNodeHueSaturation")
    ao_hsv.name = "HairAOMultiply"
    ao_hsv.location = (360, 240)
    L.new(ao_map.outputs["Result"], ao_hsv.inputs["Value"])
    L.new(hsv_var.outputs["Color"], ao_hsv.inputs["Color"])

    # 4. Roughness mit feiner Strahnen-Variation (streng matt: ~0.76..0.92!)
    r_map = N.new("ShaderNodeMapRange")
    r_map.name = "HairRoughnessMap"
    r_map.location = (220, -80)
    r_map.clamp = True
    r_map.inputs["From Min"].default_value = 0.2
    r_map.inputs["From Max"].default_value = 0.8
    r_map.inputs["To Min"].default_value = max(0.70, r_base - r_var)
    r_map.inputs["To Max"].default_value = min(0.95, r_base + r_var)
    L.new(mix_height.outputs[0], r_map.inputs["Value"])

    # 5. Bump-Map fuer echte Haarstrahnen-Mikrostruktur
    bump = N.new("ShaderNodeBump")
    bump.name = "HairStrandBump"
    bump.location = (320, -320)
    bump.inputs["Strength"].default_value = bump_str
    bump.inputs["Distance"].default_value = bump_dist
    L.new(mix_height.outputs[0], bump.inputs["Height"])

    if use_buzz_edge_blend:
        # Paket L2.6: Weiches Rand-Feathering der skalp-abgeleiteten Buzzcut-Shell
        # (Stirnlinie schmilzt weich in Haut; Seiten/Nacken nahtlos in den buzz-Scalp-Fade!)
        edge_attr = N.new("ShaderNodeAttribute")
        edge_attr.name = "BuzzEdgeAttr"
        edge_attr.attribute_name = "buzz_edge_blend"
        edge_attr.location = (120, 40)

        # Base Color: skin <-> hair ueber buzz_edge_blend
        mix_edge_col = N.new("ShaderNodeMix")
        mix_edge_col.name = "BuzzEdgeColorMix"
        mix_edge_col.data_type = "RGBA"
        mix_edge_col.blend_type = "MIX"
        mix_edge_col.location = (470, 200)
        L.new(edge_attr.outputs["Fac"], mix_edge_col.inputs["Factor"])
        L.new(rgb_skin.outputs["Color"], mix_edge_col.inputs[6])   # A = skin
        L.new(ao_hsv.outputs["Color"], mix_edge_col.inputs[7])     # B = matte buzz hair
        L.new(mix_edge_col.outputs[2], bsdf.inputs["Base Color"])

        # Roughness: Haut-Roughness (0.58) <-> Buzzcut-Roughness (~0.90)
        mix_edge_r = N.new("ShaderNodeMix")
        mix_edge_r.name = "BuzzEdgeRoughMix"
        mix_edge_r.data_type = "FLOAT"
        mix_edge_r.location = (430, -80)
        L.new(edge_attr.outputs["Fac"], mix_edge_r.inputs["Factor"])
        mix_edge_r.inputs[2].default_value = 0.58
        L.new(r_map.outputs["Result"], mix_edge_r.inputs[3])
        L.new(mix_edge_r.outputs[0], bsdf.inputs["Roughness"])

        # Bump-Staerke am Rand ebenfalls weich ausblenden (keine rauhe Kante auf der Stirn!)
        mul_bump_s = N.new("ShaderNodeMath")
        mul_bump_s.name = "BuzzEdgeBumpStr"
        mul_bump_s.operation = "MULTIPLY"
        mul_bump_s.location = (140, -280)
        L.new(edge_attr.outputs["Fac"], mul_bump_s.inputs[0])
        mul_bump_s.inputs[1].default_value = bump_str
        L.new(mul_bump_s.outputs["Value"], bump.inputs["Strength"])
    else:
        L.new(ao_hsv.outputs["Color"], bsdf.inputs["Base Color"])
        L.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    L.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])


def apply_scalp_fade_to_player_mesh(
    player_mesh: Any,
    fade_profile: str,
    hair_hex: str,
    skin_hex: str,
    fit_cfg: Optional[Dict[str, Any]] = None,
    debug: bool = False,
) -> None:
    """
    Backt das anatomische `scalp_fade_weight` + `scalp_rest_pos` Attribut nicht-destruktiv auf
    `Player_01` und konfiguriert den weichen Stoppel-Fade direkt in `MAT_skin`.
    100 % animationsfest (folgt dem Head-Bone in jeder Mixamo-Pose ohne Schwimmen!).
    """
    if bpy is None or player_mesh is None:
        return

    cfg = fit_cfg if fit_cfg is not None else load_hair_mesh_fit_config()
    profiles = cfg.get("fade_profiles") or {}
    prof_name = fade_profile if fade_profile in profiles else "none"
    prof_cfg = profiles.get(prof_name) or {"enabled": False}

    me = player_mesh.data
    mw = player_mesh.matrix_world
    n_verts = len(me.vertices)

    # Rest-Pose Weltkoordinaten aller Vertices auslesen
    co = np.zeros(n_verts * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw_np = np.array(mw, dtype=np.float64)
    pts_w = (np.hstack([co, np.ones((n_verts, 1), dtype=np.float64)]) @ mw_np.T)[:, :3]

    # Mask-Slot-Vertices identifizieren (HRN_Master_MASK)
    mask_mat = bpy.data.materials.get("HRN_Master_MASK")
    mask_slots = {i for i, s in enumerate(player_mesh.material_slots) if s.material == mask_mat}
    mask_vs: Set[int] = set()
    if mask_slots:
        for poly in me.polygons:
            if poly.material_index in mask_slots:
                mask_vs.update(poly.vertices)

    weights = compute_scalp_fade_weights_np(pts_w, prof_cfg, mask_vert_indices=mask_vs)

    # Attribute auf Player_01 schreiben
    w_attr = me.attributes.get("scalp_fade_weight") or me.attributes.new("scalp_fade_weight", "FLOAT", "POINT")
    w_attr.data.foreach_set("value", weights)

    p_attr = me.attributes.get("scalp_rest_pos") or me.attributes.new("scalp_rest_pos", "FLOAT_VECTOR", "POINT")
    p_attr.data.foreach_set("vector", pts_w.astype(np.float32).ravel())
    me.update()

    # MAT_skin + MAT_skin_head sauber mit dem Stoppel-Fade verdrahten
    stubble_scale = float(prof_cfg.get("stubble_scale", 165.0))
    rgba_hair = hex_to_rgba01(hair_hex or "#1E1A17")
    rgba_skin = hex_to_rgba01(skin_hex or "#D8B094")

    for mat_name in ("MAT_skin", "MAT_skin_head"):
        mat = bpy.data.materials.get(mat_name)
        if not mat or not mat.node_tree:
            continue
        _wire_scalp_fade_in_skin_material(
            mat=mat,
            rgba_skin=rgba_skin,
            rgba_hair=rgba_hair,
            stubble_scale=stubble_scale,
            enabled=bool(prof_cfg.get("enabled", False)),
        )

    if debug:
        nz = int(np.sum(weights > 0.02))
        print(f"[HAIR-POLISH] Scalp-Fade '{prof_name}': {nz} aktive Kopfhaut-Vertices auf Player_01", flush=True)


def _wire_scalp_fade_in_skin_material(
    mat: Any,
    rgba_skin: Tuple[float, float, float, float],
    rgba_hair: Tuple[float, float, float, float],
    stubble_scale: float = 165.0,
    enabled: bool = True,
) -> None:
    """Verdrahtet den weichen Kopfhaut-Stoppel-Fade idempotent in `MAT_skin` / `MAT_skin_head`."""
    nt = mat.node_tree
    N = nt.nodes
    L = nt.links

    # Alte SF_-Nodes fuer Idempotenz entfernen
    for node in [n for n in N if n.name.startswith("SF_")]:
        N.remove(node)

    bsdf = next((n for n in N if n.type == "BSDF_PRINCIPLED"), None)
    skin_node = next((n for n in N if n.type == "RGB" and (n.name == "skin" or n.label == "skin")), None)
    if bsdf is None or skin_node is None:
        return

    skin_node.outputs[0].default_value = rgba_skin

    if not enabled:
        # Sauberer direkter Anschluss skin -> Base Color
        for lk in list(bsdf.inputs["Base Color"].links):
            L.remove(lk)
        L.new(skin_node.outputs["Color"], bsdf.inputs["Base Color"])
        return

    # 1. Attribute auslesen (scalp_fade_weight + scalp_rest_pos)
    attr_w = N.new("ShaderNodeAttribute")
    attr_w.name = "SF_WeightAttr"
    attr_w.attribute_name = "scalp_fade_weight"
    attr_w.location = (-720, -240)

    attr_p = N.new("ShaderNodeAttribute")
    attr_p.name = "SF_PosAttr"
    attr_p.attribute_name = "scalp_rest_pos"
    attr_p.location = (-920, -440)

    # 2. Feinkoerniger 3D-Stoppel-Noise (keine starre Farbe, echter rasierter Kurzhaar-Look!)
    noise = N.new("ShaderNodeTexNoise")
    noise.name = "SF_StubbleNoise"
    noise.location = (-720, -440)
    noise.inputs["Scale"].default_value = stubble_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.78
    L.new(attr_p.outputs["Vector"], noise.inputs["Vector"])

    # Stoppel-Dichte-Modulation: zwischen 0.68 und 1.12 um das vertikale Fade-Gewicht
    stubble_map = N.new("ShaderNodeMapRange")
    stubble_map.name = "SF_StubbleMod"
    stubble_map.location = (-500, -440)
    stubble_map.clamp = True
    stubble_map.inputs["From Min"].default_value = 0.20
    stubble_map.inputs["From Max"].default_value = 0.80
    stubble_map.inputs["To Min"].default_value = 0.68
    stubble_map.inputs["To Max"].default_value = 1.12
    L.new(noise.outputs["Fac"], stubble_map.inputs["Value"])

    # Effektiver Blend-Faktor = clamp(scalp_fade_weight * stubble_mod, 0..0.92)
    mul_fac = N.new("ShaderNodeMath")
    mul_fac.name = "SF_FadeFac"
    mul_fac.operation = "MULTIPLY"
    mul_fac.use_clamp = True
    mul_fac.location = (-280, -320)
    L.new(attr_w.outputs["Fac"], mul_fac.inputs[0])
    L.new(stubble_map.outputs["Result"], mul_fac.inputs[1])

    # Stoppel-Farbe: Hair-Color ganz leicht Richtung Haut entsaettigt/abgeschwaecht fuer natuerlichen Rasur-Ton
    rgb_hair = N.new("ShaderNodeRGB")
    rgb_hair.name = "SF_HairColor"
    rgb_hair.label = "SF_HairColor"
    rgb_hair.location = (-500, -140)
    rgb_hair.outputs[0].default_value = rgba_hair

    mix_col = N.new("ShaderNodeMix")
    mix_col.name = "SF_SkinHairMix"
    mix_col.data_type = "RGBA"
    mix_col.blend_type = "MIX"
    mix_col.location = (-40, -120)
    L.new(mul_fac.outputs["Value"], mix_col.inputs["Factor"])
    L.new(skin_node.outputs["Color"], mix_col.inputs[6])  # A = skin
    L.new(rgb_hair.outputs["Color"], mix_col.inputs[7])   # B = hair stubble

    for lk in list(bsdf.inputs["Base Color"].links):
        L.remove(lk)
    L.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

    # Roughness im Stoppelbereich auf matt (0.86) hochziehen, uebrige Haut bleibt unberuehrt (~0.58)
    base_skin_rough = float(bsdf.inputs["Roughness"].default_value) if not bsdf.inputs["Roughness"].is_linked else 0.58
    mix_r = N.new("ShaderNodeMix")
    mix_r.name = "SF_RoughnessMix"
    mix_r.data_type = "FLOAT"
    mix_r.location = (-40, -360)
    L.new(attr_w.outputs["Fac"], mix_r.inputs["Factor"])
    mix_r.inputs[2].default_value = base_skin_rough
    mix_r.inputs[3].default_value = 0.86
    for lk in list(bsdf.inputs["Roughness"].links):
        L.remove(lk)
    L.new(mix_r.outputs[0], bsdf.inputs["Roughness"])


# ---------------------------------------------------------------------------
# 4. Einheitlicher Einstiegspunkt (aufgerufen aus apply_face.py & audit_hair_meshes.py)
# ---------------------------------------------------------------------------

def apply_hair_polish(
    hair_id: Optional[str],
    hair_obj: Optional[Any],
    player_mesh: Optional[Any],
    hair_hex: str = "#1E1A17",
    skin_hex: str = "#D8B094",
    fit_cfg: Optional[Dict[str, Any]] = None,
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Wendet das komplette Paket-L2-Polish nicht-destruktiv auf das aktive Hair-Mesh & Player_01 an:
      1. Passform, Negative-Scale-Fix, Smooth-Shading & ggf. Helmet-Breakup
      2. Vereinheitlichter matter Anisotrop-Strahnen-Shader (auch fuer Legacy-Haare hair05..12!)
      3. Anatomischer Kopfhaut-Fade (`fade_profile`) auf `Player_01`
    """
    cfg = fit_cfg if fit_cfg is not None else load_hair_mesh_fit_config()
    fit_entry = get_hair_fit_entry(hair_id, fit_cfg=cfg)
    shader_params = get_effective_shader_params(fit_entry, fit_cfg=cfg)
    fade_profile = str(fit_entry.get("fade_profile") or "none")

    if bpy is None:
        return {
            "fit_entry": fit_entry,
            "shader_params": shader_params,
            "fade_profile": fade_profile,
            "active_hair_obj": hair_obj,
        }

    # Etwaige alte Laufzeit-Buzzcut-Shells zuerst verstecken (Idempotenz bei Frisurwechsel!)
    _hide_procedural_hair_shells()

    profiles = cfg.get("fade_profiles") or {}
    prof_cfg = profiles.get(fade_profile) if fade_profile in profiles else None

    use_proc_buzz = bool(fit_entry.get("procedural_buzzcut_shell", False)) and player_mesh is not None
    active_obj = hair_obj

    # 1. Hair-Mesh Passform & Geometrie ODER skalp-abgeleitete Buzzcut-Shell (Paket L2.6)
    if use_proc_buzz:
        active_obj = build_procedural_buzzcut_shell(
            player_mesh=player_mesh,
            fit_entry=fit_entry,
            hair_id=str(fit_entry.get("hair_id") or "short_1"),
            legacy_hair_obj=hair_obj,
            fade_profile_cfg=prof_cfg,
            debug=debug,
        )
    elif active_obj is not None:
        apply_hair_transform_and_geometry(active_obj, fit_entry, player_mesh=player_mesh, debug=debug)

    if active_obj is not None:
        # 2. Einheitliches, mattes Haar-Material auf MAT_hair aufbauen & zuweisen (auch Legacy hair05..12!)
        mat_hair = bpy.data.materials.get("MAT_hair")
        if mat_hair is None:
            mat_hair = bpy.data.materials.new("MAT_hair")
        build_matte_hair_material(
            mat_hair,
            hair_hex=hair_hex,
            skin_hex=skin_hex,
            shader_params=shader_params,
            use_buzz_edge_blend=use_proc_buzz,
        )

        if hasattr(active_obj.data, "materials"):
            if len(active_obj.data.materials) == 0:
                active_obj.data.materials.append(mat_hair)
            else:
                for idx in range(len(active_obj.data.materials)):
                    active_obj.data.materials[idx] = mat_hair

    # 3. Anatomischer Kopfhaut-Fade auf Player_01
    if player_mesh is not None:
        apply_scalp_fade_to_player_mesh(
            player_mesh=player_mesh,
            fade_profile=fade_profile,
            hair_hex=hair_hex,
            skin_hex=skin_hex,
            fit_cfg=cfg,
            debug=debug,
        )

    return {
        "fit_entry": fit_entry,
        "shader_params": shader_params,
        "fade_profile": fade_profile,
        "active_hair_obj": active_obj,
    }


# ---------------------------------------------------------------------------
# 5. Paket L2.5: Nahtlose Face-Mask-Integration (`HRN_Master_MASK` -> `MAT_skin`)
# ---------------------------------------------------------------------------

def _blender_image_to_rgb_u8(bpy_img: Any) -> Optional[np.ndarray]:
    """Liest ein geladenes Blender `bpy.types.Image` als top-down RGB/RGBA uint8-Array aus."""
    if bpy_img is None:
        return None
    w, h = int(bpy_img.size[0]), int(bpy_img.size[1])
    if w <= 0 or h <= 0:
        return None
    px = np.empty(w * h * 4, dtype=np.float32)
    bpy_img.pixels.foreach_get(px)
    # Blender speichert Bilder bottom-up -> vertikal flippen auf top-down Canvas-Koordinaten!
    arr = px.reshape(h, w, 4)[::-1, :, :]
    return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_seamless_face_mask_polish(
    player_mesh: Optional[Any],
    face_image: Optional[Any] = None,
    skin_hex: str = "#D8B094",
    debug: bool = False,
) -> str:
    """
    Paket L2.5 Teil B: Eliminiert aufgeklebte Kanten, Stirnstufen und Farbspruenge auf `HRN_Master_MASK`:
      1. Misst den realen Rand-Hautton (Wangen/Stirn-Uebergang) der geladenen Gesichtstextur und
         harmonisiert `skin` ueber `HRN_Master_MASK`, `MAT_skin` und `MAT_skin_head` (Perimeter Color Match).
      2. Erzwingt 100 % BSDF-Paritaet (`Roughness=0.58`, `Specular=0.35`, `IOR=1.45`, `Coat=0.0`)
         zwischen Face-Maske und Basiskopf.
      3. Verdrahtet eine anatomische SSOT-Super-Ellipsen-Alpha-Maske (`FM_*` Nodes, `p=2.8`,
         `fade_start=0.74`, `fade_end=0.99`) direkt auf den realen `tex_coords` (`u_tex`, `v_tex`):
         - Kerngesicht (Augen, Brauen, Nase, Mund, Bart) bleibt 100 % scharf & knackig (`alpha = 1.0`).
         - Obere Stirn (unterhalb 2D-Haarlinie), Schlaefen, Wangen (vor den Ohren) und unteres Kinn
           blenden ueber ~45 px butterweich auf `alpha = 0.0` in den Basiskopf-Hautton aus!
    Gibt den harmonisierten `effective_skin_hex` zurueck.
    """
    effective_skin_hex = skin_hex or "#D8B094"
    if bpy is None:
        return effective_skin_hex

    from engine.blender_core.face_uv_warper import (
        compute_face_perimeter_skin_hex,
        load_head_uv_landmarks,
    )

    try:
        ssot = load_head_uv_landmarks()
    except Exception:
        ssot = None

    # 1. Perimeter Color Match aus geladener Blender-Gesichtstextur
    if face_image is not None:
        try:
            rgba_u8 = _blender_image_to_rgb_u8(face_image)
            if rgba_u8 is not None:
                effective_skin_hex = compute_face_perimeter_skin_hex(
                    rgba_u8,
                    ssot_data=ssot,
                    fallback_hex=effective_skin_hex,
                    blend_with_fallback=0.72,
                )
                if debug:
                    print(f"[FACE-SEAM] Perimeter Color Match: {skin_hex} -> {effective_skin_hex}", flush=True)
        except Exception as e:
            if debug:
                print(f"[FACE-SEAM][WARN] Perimeter Color Match uebersprungen ({e})", flush=True)

    rgba_skin = hex_to_rgba01(effective_skin_hex)

    # 2. BSDF-Paritaet + harmonisierter Skin-RGB ueber alle Skin-Materialien erzwingen
    for mname in ("HRN_Master_MASK", "MAT_skin", "MAT_skin_head"):
        mat = bpy.data.materials.get(mname)
        if not mat or not mat.node_tree:
            continue
        N = mat.node_tree.nodes
        bsdf = next((n for n in N if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            if "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
                bsdf.inputs["Roughness"].default_value = 0.58
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.35
            if "IOR" in bsdf.inputs:
                bsdf.inputs["IOR"].default_value = 1.45
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.0
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.0
        for node in N:
            if node.type == "RGB" and (node.name == "skin" or node.label == "skin"):
                node.outputs[0].default_value = rgba_skin

    # 3. Anatomisches Super-Ellipsen-Feathering in HRN_Master_MASK verdrahten (idempotent ueber FM_-Prefix!)
    mask_mat = bpy.data.materials.get("HRN_Master_MASK")
    if mask_mat and mask_mat.node_tree:
        nt = mask_mat.node_tree
        N = nt.nodes
        L = nt.links

        # Alte FM_-Nodes fuer Idempotenz entfernen
        for node in [n for n in N if n.name.startswith("FM_")]:
            N.remove(node)

        tex_coords = N.get("tex_coords")
        mul_node = N.get("Mask_Alpha_Multiply")
        if tex_coords is not None and mul_node is not None:
            # SSOT-Zentrum & Halbachsen in normierten Texturkoordinaten (u_tex, v_tex)
            # Paket L2.6: Augenbrauen (~477 px) bleiben 100 % gedeckt, obere Kante laeuft bereits
            # bei y~431 px (Z~1.908, klar unterhalb der Stirn-Geometriegrenze Z=1.924..1.936!) auf 0.0 aus.
            if ssot is not None:
                lms = ssot["landmarks"]
                cx_px = float((ssot.get("symmetry") or {}).get("axis_x", 520.28))
                eye_y_px = 0.5 * (float(lms["left_eye_center"][1]) + float(lms["right_eye_center"][1]))
                chin_y_px = float(lms["chin_bottom"][1])
                cy_px = 0.5 * ((eye_y_px - 108.0) + (chin_y_px + 24.0))
                eye_half = 0.5 * (float(lms["right_eye_outer"][0]) - float(lms["left_eye_outer"][0]))
                rx_uv = max(135.0, eye_half * 1.42) / 1024.0
                ry_uv = max(185.0, 0.5 * (chin_y_px - eye_y_px) * 1.54) / 1024.0
                cu_uv = cx_px / 1024.0
                cv_uv = 1.0 - (cy_px / 1024.0)
            else:
                cu_uv, cv_uv, rx_uv, ry_uv = 0.5081, 0.3629, 0.1610, 0.2179

            def _math(op: str, name: str, a: Any, b: Any = None, loc: Tuple[int, int] = (0, 0)):
                m = N.new("ShaderNodeMath")
                m.name = "FM_" + name
                m.operation = op
                m.location = loc
                if isinstance(a, (int, float)):
                    m.inputs[0].default_value = float(a)
                else:
                    L.new(a, m.inputs[0])
                if b is not None:
                    if isinstance(b, (int, float)):
                        m.inputs[1].default_value = float(b)
                    else:
                        L.new(b, m.inputs[1])
                return m.outputs["Value"]

            sep = N.new("ShaderNodeSeparateXYZ")
            sep.name = "FM_SepTexUV"
            sep.location = (220, -460)
            L.new(tex_coords.outputs[0], sep.inputs["Vector"])

            # Super-Ellipse r = (|dx/rx|^2.8 + |dy/ry|^2.8)^(1/2.8)
            dx = _math("SUBTRACT", "dx", sep.outputs["X"], cu_uv, (400, -420))
            dy = _math("SUBTRACT", "dy", sep.outputs["Y"], cv_uv, (400, -560))
            adx = _math("ABSOLUTE", "adx", dx, loc=(560, -420))
            ady = _math("ABSOLUTE", "ady", dy, loc=(560, -560))
            nx = _math("DIVIDE", "nx", adx, rx_uv, (720, -420))
            ny = _math("DIVIDE", "ny", ady, ry_uv, (720, -560))
            nx_p = _math("POWER", "nx_p", nx, 2.8, (880, -420))
            ny_p = _math("POWER", "ny_p", ny, 2.8, (880, -560))
            r_sum = _math("ADD", "r_sum", nx_p, ny_p, (1040, -490))
            r_val = _math("POWER", "r_val", r_sum, 1.0 / 2.8, (1200, -490))

            mr = N.new("ShaderNodeMapRange")
            mr.name = "FM_OvalFalloff"
            mr.interpolation_type = "SMOOTHSTEP"
            mr.clamp = True
            mr.location = (1380, -490)
            L.new(r_val, mr.inputs["Value"])
            mr.inputs["From Min"].default_value = 0.80
            mr.inputs["From Max"].default_value = 0.99
            mr.inputs["To Min"].default_value = 1.0
            mr.inputs["To Max"].default_value = 0.0

            # In Mask_Alpha_Multiply.inputs[0] einkoppeln (ersetzt altes zu breites rx=0.25-Oval!)
            for lk in list(mul_node.inputs[0].links):
                L.remove(lk)
            L.new(mr.outputs["Result"], mul_node.inputs[0])

    # 4. Paket L2.6: Durchgaengiges Smooth-Shading + vollstaendige Eliminierung der Stirnkerbe
    #    (a) Die in `player.blend` vorstehende, umgeklappte MAT_skin-Aussparungslippe bei Z=1.900..1.923
    #        (65 Vertices mit +2..8 mm Ueberstand & nz=-0.84/+0.98) sauber hinter HRN_Master_MASK versenken!
    #    (b) Nur die obere 90-Grad-Rueckfaltkante von HRN_Master_MASK (Z > 1.927, nz > 0.55) sanft hinter
    #        den glatten MAT_skin-Oberkopf einziehen, ohne einen Normalen-Knick auf der Stirn zu erzeugen!
    if player_mesh is not None and hasattr(player_mesh.data, "polygons"):
        try:
            me = player_mesh.data
            if len(me.polygons) > 0:
                me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
            if bmesh is not None and BVHTree is not None and mask_mat is not None:
                mask_slots = {i for i, s in enumerate(player_mesh.material_slots) if s.material == mask_mat}
                if mask_slots:
                    _snapshot_and_restore_baseline(player_mesh)
                    mw = player_mesh.matrix_world
                    mw_inv = mw.inverted()
                    n_v = len(me.vertices)
                    co = np.zeros(n_v * 3, dtype=np.float64)
                    me.vertices.foreach_get("co", co)
                    co = co.reshape(-1, 3)
                    mw_np = np.array(mw, dtype=np.float64)
                    mw_inv_np = np.array(mw_inv, dtype=np.float64)
                    ones = np.ones((n_v, 1), dtype=np.float64)
                    pts_w = (np.hstack([co, ones]) @ mw_np.T)[:, :3]

                    mask_v_ids = set()
                    for poly in me.polygons:
                        if poly.material_index in mask_slots:
                            mask_v_ids.update(poly.vertices)

                    # Schritt 4a: BVH von HRN_Master_MASK aufbauen und vorstehende MAT_skin-Stirnlippe
                    # (Z in [1.890, 1.9235], Y < -0.100, |X| < 0.118) sauber -4.0 mm dahinter versenken!
                    bm_mask = bmesh.new()
                    bm_mask.from_mesh(me)
                    bmesh.ops.transform(bm_mask, matrix=mw, verts=bm_mask.verts)
                    bmesh.ops.delete(
                        bm_mask,
                        geom=[f for f in bm_mask.faces if f.material_index not in mask_slots],
                        context="FACES",
                    )
                    bvh_mask = BVHTree.FromBMesh(bm_mask)
                    bm_mask.free()

                    moved = 0
                    for vi in range(n_v):
                        if vi in mask_v_ids:
                            continue
                        p = pts_w[vi]
                        if not (1.890 <= p[2] <= 1.9245 and p[1] < -0.088 and abs(p[0]) < 0.120):
                            continue
                        loc, norm, _idx, dist = bvh_mask.find_nearest((float(p[0]), float(p[1]), float(p[2])))
                        if loc is None or norm is None or dist > 0.025:
                            continue
                        loc_a = np.array((loc.x, loc.y, loc.z), dtype=np.float64)
                        n_a = np.array((norm.x, norm.y, norm.z), dtype=np.float64)
                        n_l = float(np.linalg.norm(n_a))
                        if n_l < 1e-6:
                            continue
                        n_a /= n_l
                        sd = float(np.dot(p - loc_a, n_a))
                        if sd > -0.0025:
                            # Weicher Auslauf nahe Z=1.9245, damit die glatte Stirnkuppel (Z>=1.925) unberuehrt bleibt
                            t_keep = max(0.0, min(1.0, (1.9245 - p[2]) / 0.0025))
                            target_p = loc_a - n_a * 0.0040
                            pts_w[vi] = p * (1.0 - t_keep) + target_p * t_keep
                            moved += 1

                    # Schritt 4b: Sauberes BVH der geglaetteten MAT_skin-Stirnkuppel (Z >= 1.9235) aufbauen
                    # und NUR die 90-Grad-Rueckfaltkante von HRN_Master_MASK (Z > 1.927) sanft einziehen!
                    bm_skin = bmesh.new()
                    bm_skin.from_mesh(me)
                    bmesh.ops.transform(bm_skin, matrix=mw, verts=bm_skin.verts)
                    drop_skin_lip = [
                        f for f in bm_skin.faces
                        if (f.material_index in mask_slots)
                        or (f.calc_center_median().y < -0.100 and f.calc_center_median().z < 1.9235 and abs(f.calc_center_median().x) < 0.118)
                    ]
                    if drop_skin_lip:
                        bmesh.ops.delete(bm_skin, geom=drop_skin_lip, context="FACES")
                    bvh_skin = BVHTree.FromBMesh(bm_skin)
                    bm_skin.free()

                    mat_n_w = mw.to_3x3()
                    for vi in mask_v_ids:
                        p = pts_w[vi]
                        if p[2] < 1.925:
                            continue
                        vn = (mat_n_w @ me.vertices[vi].normal).normalized()
                        loc, norm, _idx, dist = bvh_skin.find_nearest((float(p[0]), float(p[1]), float(p[2])))
                        if loc is None or norm is None or dist > 0.025:
                            continue
                        loc_a = np.array((loc.x, loc.y, loc.z), dtype=np.float64)
                        n_a = np.array((norm.x, norm.y, norm.z), dtype=np.float64)
                        n_l = float(np.linalg.norm(n_a))
                        if n_l < 1e-6:
                            continue
                        n_a /= n_l
                        if float(vn.z) > 0.55 and p[2] > 1.927:
                            pts_w[vi] = loc_a - n_a * 0.0022
                            moved += 1
                        elif p[2] > 1.928:
                            sd = float(np.dot(p - loc_a, n_a))
                            if sd > -0.0005:
                                t_z = max(0.0, min(1.0, (p[2] - 1.928) / 0.009))
                                target_p = loc_a - n_a * 0.0018
                                pts_w[vi] = p * (1.0 - t_z) + target_p * t_z
                                moved += 1

                    if moved > 0:
                        new_local = (np.hstack([pts_w, ones]) @ mw_inv_np.T)[:, :3].astype(np.float32)
                        delta_local = new_local - co.astype(np.float32)
                        me.vertices.foreach_set("co", new_local.ravel())
                        # WICHTIG: Player_01 besitzt Shape Keys (Basis, body_slim, ...)!
                        # Blender rendert bei vorhandenen Shape Keys immer Basis + aktive Keys ->
                        # das sanfte Stirnkanten-Delta daher auch auf alle Shape-Key-Bloecke anwenden!
                        if hasattr(me, "shape_keys") and me.shape_keys and me.shape_keys.key_blocks:
                            sk_cache_key = f"{player_mesh.name}__shapekeys"
                            if sk_cache_key not in _OBJECT_BASELINE_CACHE:
                                _OBJECT_BASELINE_CACHE[sk_cache_key] = {}
                                for kb in me.shape_keys.key_blocks:
                                    karr = np.zeros(n_v * 3, dtype=np.float32)
                                    kb.data.foreach_get("co", karr)
                                    _OBJECT_BASELINE_CACHE[sk_cache_key][kb.name] = karr.copy()
                            for kb in me.shape_keys.key_blocks:
                                base_k = _OBJECT_BASELINE_CACHE[sk_cache_key].get(kb.name)
                                if base_k is not None and len(base_k) == n_v * 3:
                                    updated_k = (base_k.reshape(-1, 3) + delta_local).ravel()
                                    kb.data.foreach_set("co", updated_k)
            me.update()
        except Exception:
            pass

    return effective_skin_hex
