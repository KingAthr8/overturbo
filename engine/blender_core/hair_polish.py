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
    # Ein moderner Fade sitzt an Schlaefen, Seiten & Nacken — NIEMALS mitten auf der Stirn!
    center_forehead_exclude = (1.0 - _smoothstep(-0.115, -0.075, y)) * (1.0 - _smoothstep(0.080, 0.110, abs_x))
    face_front_exclude = (1.0 - _smoothstep(-0.145, -0.105, y)) * (
        1.0 - _smoothstep(forehead_z_min - 0.004, forehead_z_min + 0.015, z)
    )
    face_exclude = np.clip(np.maximum(face_front_exclude, center_forehead_exclude), 0.0, 1.0)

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


def _apply_bvh_buzzcut_hug(
    hair_obj: Any,
    player_mesh: Any,
    top_thickness_mm: float = 4.2,
    rim_thickness_mm: float = 0.4,
    strand_displace_mm: float = 1.4,
) -> None:
    """
    Paket L2.5: Zieht eine zu dicke Buzzcut-Kappe (z.B. `short_1` / `fade_buzzcut_clean`)
    mittels exakter `BVHTree`-Abstandsmessung eng an die reale 3D-Schaedelkontur von `Player_01`:
      - Krone / Oberkopf (`z_norm >= 0.45`): knackige ~4.2 mm Buzzcut-Staerke statt 25-40 mm Helm!
      - Schlaefen, Seiten ueber den Ohren & unterer Rand (`z_norm < 0.45`): laeuft flach bis auf
        ~0.4 mm buendig auf die Kopfhaut aus -> nahtloser Uebergang in den `buzz`-Scalp-Fade!
      - Feines deterministisches Buzzcut-Korn entlang der Schaedel-Normalen bricht jede Glattheit.
    """
    if bpy is None or bmesh is None or BVHTree is None or player_mesh is None:
        return
    me = hair_obj.data
    n_verts = len(me.vertices)
    if n_verts < 16:
        return

    # BVH auf dem Rest-Pose-Schaedel von Player_01 aufbauen
    bm_skull = bmesh.new()
    bm_skull.from_mesh(player_mesh.data)
    bmesh.ops.transform(bm_skull, matrix=player_mesh.matrix_world, verts=bm_skull.verts)
    bvh = BVHTree.FromBMesh(bm_skull)
    bm_skull.free()

    mw = hair_obj.matrix_world.copy()
    mw_inv = mw.inverted()
    mw_np = np.array(mw, dtype=np.float64)
    mw_inv_np = np.array(mw_inv, dtype=np.float64)

    co_local = np.zeros(n_verts * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co_local)
    co_local = co_local.reshape(-1, 3)

    ones = np.ones((n_verts, 1), dtype=np.float64)
    pts_w = (np.hstack([co_local, ones]) @ mw_np.T)[:, :3]

    z = pts_w[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    z_span = max(0.02, z_max - z_min)
    z_norm = np.clip((z - z_min) / z_span, 0.0, 1.0)

    top_m = float(top_thickness_mm) * 0.001
    rim_m = float(rim_thickness_mm) * 0.001
    amp_m = float(strand_displace_mm) * 0.001

    # Pro Vertex: naechsten Punkt + Aussen-Normale auf Player_01 bestimmen und auf Buzzcut-Zielstaerke setzen
    new_pts = pts_w.copy()
    for i in range(n_verts):
        p = pts_w[i]
        loc, norm, _idx, dist = bvh.find_nearest((float(p[0]), float(p[1]), float(p[2])))
        if loc is None or norm is None:
            continue
        loc_arr = np.array((loc.x, loc.y, loc.z), dtype=np.float64)
        n_arr = np.array((norm.x, norm.y, norm.z), dtype=np.float64)
        n_len = float(np.linalg.norm(n_arr))
        if n_len < 1e-6:
            continue
        n_arr /= n_len

        signed_d = float(np.dot(p - loc_arr, n_arr))
        # Innenkappen-Vertices (bereits im Schaedel, signed_d < -0.001) NIEMALS nach aussen ziehen!
        if signed_d < -0.001:
            continue

        zn = float(z_norm[i])
        # Sanfter Smoothstep von rim_m am unteren Rand zu top_m ab Oberkopf
        t_h = max(0.0, min(1.0, (zn - 0.05) / 0.45))
        t_smooth = t_h * t_h * (3.0 - 2.0 * t_h)
        target_d = rim_m + (top_m - rim_m) * t_smooth

        # Sanfter Uebergang zwischen Stirn-Vorderkante (y <= -0.12 -> 11.5 mm) und Schlaefen/Seiten (y >= -0.04 -> 2.8 mm)
        t_front = 1.0 - float(np.clip((float(p[1]) - (-0.12)) / 0.08, 0.0, 1.0))
        t_front = t_front * t_front * (3.0 - 2.0 * t_front)
        if abs(float(p[0])) > 0.095 and zn < 0.55:
            side_t = min(1.0, (abs(float(p[0])) - 0.095) / 0.045)
            target_d *= (1.0 - 0.35 * side_t * (1.0 - t_smooth) * (1.0 - t_front))

        # Sicherheits-Mindestabstand gleitet ohne Stufe von Stirn (11.5 mm) zu Seiten (2.8 mm)
        side_clear = max(0.0028, rim_m)
        min_clear = side_clear * (1.0 - t_front) + 0.0115 * t_front

        # Feines deterministisches Buzzcut-Korn
        ang = math.atan2(float(p[1]), float(p[0]))
        g = (
            math.sin(ang * 37.0 + float(p[2]) * 240.0) * math.cos(float(p[0]) * 190.0 - float(p[1]) * 175.0)
            + 0.5 * math.sin(float(p[0]) * 340.0 + float(p[1]) * 290.0 + float(p[2]) * 360.0)
        ) / 1.5
        grain_m = g * amp_m * (0.25 + 0.75 * t_smooth)

        eff_d = max(min_clear, target_d + grain_m)
        if signed_d > eff_d:
            # 88 % an die Schaedelkontur heranziehen -> eng anliegender Buzzcut statt Helm!
            blended_d = signed_d * 0.12 + eff_d * 0.88
            new_pts[i] = loc_arr + n_arr * blended_d
        elif signed_d < min_clear:
            new_pts[i] = loc_arr + n_arr * min_clear

    new_local = (np.hstack([new_pts, ones]) @ mw_inv_np.T)[:, :3]
    me.vertices.foreach_set("co", new_local.astype(np.float32).ravel())
    me.update()


def apply_hair_transform_and_geometry(
    hair_obj: Any,
    fit_entry: Dict[str, Any],
    player_mesh: Optional[Any] = None,
    debug: bool = False,
) -> None:
    """Wendet SSOT-Passform, Negative-Scale-Fix, BVH-Buzzcut-Hug, Helmet-Breakup & Normalen-Fix an."""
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

    # 4a. Exakter BVH-Schaedel-Hug fuer eng anliegende Buzzcuts (z.B. short_1)
    if bool(fit_entry.get("bvh_buzzcut_hug", False)) and player_mesh is not None:
        _apply_bvh_buzzcut_hug(
            hair_obj=hair_obj,
            player_mesh=player_mesh,
            top_thickness_mm=float(fit_entry.get("buzz_top_mm", 4.2)),
            rim_thickness_mm=float(fit_entry.get("buzz_rim_mm", 0.4)),
            strand_displace_mm=float(fit_entry.get("strand_displace_mm", 1.4)),
        )
    # 4b. Gezieltes Aufbrechen glatter Helm-Silhouetten (fuer sonstige markierte Meshes)
    elif bool(fit_entry.get("helmet_breakup", False)):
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
) -> None:
    """
    Baut den realistischen, matten Haar-Shader (EEVEE & Cycles kompatibel):
      - Keine Plastik-Highlights: Roughness ~0.78-0.88 (variiert entlang Strahnen),
        Specular IOR Level ~0.13-0.20, Coat Weight = 0.0.
      - Anisotrope Wave- + Noise-Strahnen fuer feines Bump-Relief & subtile Farbvariation.
      - Ambient Occlusion dunkelt Haarwurzeln & Vertiefungen natuerlich ab.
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

    L.new(ao_hsv.outputs["Color"], bsdf.inputs["Base Color"])

    # 4. Roughness mit feiner Strahnen-Variation (streng matt: ~0.76..0.90!)
    r_map = N.new("ShaderNodeMapRange")
    r_map.name = "HairRoughnessMap"
    r_map.location = (220, -80)
    r_map.clamp = True
    r_map.inputs["From Min"].default_value = 0.2
    r_map.inputs["From Max"].default_value = 0.8
    r_map.inputs["To Min"].default_value = max(0.70, r_base - r_var)
    r_map.inputs["To Max"].default_value = min(0.95, r_base + r_var)
    L.new(mix_height.outputs[0], r_map.inputs["Value"])
    L.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    # 5. Bump-Map fuer echte Haarstrahnen-Mikrostruktur
    bump = N.new("ShaderNodeBump")
    bump.name = "HairStrandBump"
    bump.location = (320, -320)
    bump.inputs["Strength"].default_value = bump_str
    bump.inputs["Distance"].default_value = bump_dist
    L.new(mix_height.outputs[0], bump.inputs["Height"])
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
        return {"fit_entry": fit_entry, "shader_params": shader_params, "fade_profile": fade_profile}

    # 1. Hair-Mesh Passform & Geometrie
    if hair_obj is not None:
        apply_hair_transform_and_geometry(hair_obj, fit_entry, player_mesh=player_mesh, debug=debug)

        # 2. Einheitliches, mattes Haar-Material auf MAT_hair aufbauen & zuweisen (auch Legacy hair05..12!)
        mat_hair = bpy.data.materials.get("MAT_hair")
        if mat_hair is None:
            mat_hair = bpy.data.materials.new("MAT_hair")
        build_matte_hair_material(mat_hair, hair_hex=hair_hex, skin_hex=skin_hex, shader_params=shader_params)

        if hasattr(hair_obj.data, "materials"):
            if len(hair_obj.data.materials) == 0:
                hair_obj.data.materials.append(mat_hair)
            else:
                for idx in range(len(hair_obj.data.materials)):
                    hair_obj.data.materials[idx] = mat_hair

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

    return {"fit_entry": fit_entry, "shader_params": shader_params, "fade_profile": fade_profile}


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
            if ssot is not None:
                lms = ssot["landmarks"]
                cx_px = float((ssot.get("symmetry") or {}).get("axis_x", 520.28))
                eye_y_px = 0.5 * (float(lms["left_eye_center"][1]) + float(lms["right_eye_center"][1]))
                chin_y_px = float(lms["chin_bottom"][1])
                cy_px = 0.5 * ((eye_y_px - 82.0) + (chin_y_px + 26.0))
                eye_half = 0.5 * (float(lms["right_eye_outer"][0]) - float(lms["left_eye_outer"][0]))
                rx_uv = max(135.0, eye_half * 1.42) / 1024.0
                ry_uv = max(185.0, 0.5 * (chin_y_px - eye_y_px) * 1.46) / 1024.0
                cu_uv = cx_px / 1024.0
                cv_uv = 1.0 - (cy_px / 1024.0)
            else:
                cu_uv, cv_uv, rx_uv, ry_uv = 0.5081, 0.3418, 0.1610, 0.2040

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

    # 4. Durchgaengiges Smooth-Shading + sanftes Stirnkanten-Glaetten am oberen HRN_Master_MASK-Uebergang
    if player_mesh is not None and hasattr(player_mesh.data, "polygons"):
        try:
            me = player_mesh.data
            if len(me.polygons) > 0:
                me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
            # Pruefe ob die obere Stirnkante von Slot 8 (Z > 1.915) ueber MAT_skin hervorsteht -> buendig angleichen!
            if bmesh is not None and BVHTree is not None and mask_mat is not None:
                mask_slots = {i for i, s in enumerate(player_mesh.material_slots) if s.material == mask_mat}
                if mask_slots:
                    _snapshot_and_restore_baseline(player_mesh)
                    mw = player_mesh.matrix_world
                    mw_inv = mw.inverted()
                    bm_skin = bmesh.new()
                    bm_skin.from_mesh(me)
                    bmesh.ops.transform(bm_skin, matrix=mw, verts=bm_skin.verts)
                    bmesh.ops.delete(
                        bm_skin,
                        geom=[f for f in bm_skin.faces if f.material_index in mask_slots],
                        context="FACES",
                    )
                    bvh_skin = BVHTree.FromBMesh(bm_skin)
                    bm_skin.free()

                    mask_v_ids = set()
                    for poly in me.polygons:
                        if poly.material_index in mask_slots:
                            mask_v_ids.update(poly.vertices)

                    n_v = len(me.vertices)
                    co = np.zeros(n_v * 3, dtype=np.float64)
                    me.vertices.foreach_get("co", co)
                    co = co.reshape(-1, 3)
                    mw_np = np.array(mw, dtype=np.float64)
                    mw_inv_np = np.array(mw_inv, dtype=np.float64)
                    ones = np.ones((n_v, 1), dtype=np.float64)
                    pts_w = (np.hstack([co, ones]) @ mw_np.T)[:, :3]

                    moved = 0
                    mat_n_w = mw.to_3x3()
                    for vi in mask_v_ids:
                        p = pts_w[vi]
                        if p[2] < 1.915:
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
                        # Die obere 90-Grad-Abschlusskante von Slot 8 (nz > 0.55 bei Z > 1.922) wirft
                        # unter Oberlicht eine helle horizontale Stirnstufe -> sanft unter MAT_skin versenken!
                        if float(vn.z) > 0.50 and p[2] > 1.922:
                            pts_w[vi] = loc_a - n_a * 0.0025
                            moved += 1
                        elif p[2] > 1.924:
                            sd = float(np.dot(p - loc_a, n_a))
                            if sd > -0.0008:
                                t_z = max(0.0, min(1.0, (p[2] - 1.924) / 0.014))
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
