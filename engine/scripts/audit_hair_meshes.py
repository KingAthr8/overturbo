"""
engine/scripts/audit_hair_meshes.py

Paket L2 Phase 1 & 4: Vollstaendiges, reproduzierbares Audit aller Hair-Meshes
im Katalog gegen den Base-Head (`Player_01` in `blender/player.blend`).

Funktionen:
  1. Vermisst jedes Hair-Mesh in `HAIR_CATALOG` gegen die Schaedelgeometrie von `Player_01`
     (Stirnansatz, Krone, Seitenbreite, Abstand zu Ohren/Nacken, Schweben/Clipping,
     Smooth-Shading-Anteil, negative Skalierung / invertierte Normalen, Material-Roughness/Specular/Coat).
  2. Exportiert maschinenlesbaren Report nach `scratch/hair_audit/hair_audit_report.json`
     (oder `--report-json`).
  3. Rendert in einer einzigen schnellen EEVEE-Session alle Katalog-Frisuren in 3 Nahaufnahme-Winkeln
     (`CAM_front`, `CAM_front_left`, `CAM_side_left` um den Kopf) und baut das Kontaktraster
     `scratch/hair_audit/catalog_before.png` bzw. `scratch/hair_audit/catalog_after.png`.

Aufruf (direkt ueber Projekt-.venv):
  C:\\overturbo\\.venv\\Scripts\\python.exe engine/scripts/audit_hair_meshes.py --mode before
  C:\\overturbo\\.venv\\Scripts\\python.exe engine/scripts/audit_hair_meshes.py --mode after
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

from engine.blender_core.hair_catalog import HAIR_CATALOG

AUDIT_DIR = ROOT_DIR / "scratch" / "hair_audit"


def _running_inside_blender() -> bool:
    try:
        import bpy  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# 1. Blender-Teil: Vermessung + 3-Winkel-EEVEE-Katalog-Render
# ---------------------------------------------------------------------------

def _measure_skull(player_obj: Any) -> Dict[str, Any]:
    """Extrahiert die exakten Schaedel-Referenzmasse aus `Player_01` (Rest-Pose)."""
    me = player_obj.data
    mw = player_obj.matrix_world
    pts = np.array([tuple(mw @ v.co) for v in me.vertices], dtype=np.float64)
    # Reiner Kopf ueber dem Hals (ohne Schultern: |X| <= 0.16, Z >= 1.66)
    head = pts[(pts[:, 2] >= 1.66) & (np.abs(pts[:, 0]) <= 0.16)]
    # Schaedelkappe ueber Augenbrauen (Z >= 1.84)
    cranium = head[head[:, 2] >= 1.84]
    # Stirn-Front (|X| <= 0.04, Z in [1.86, 1.94])
    forehead = head[(np.abs(head[:, 0]) <= 0.04) & (head[:, 2] >= 1.86) & (head[:, 2] <= 1.94)]
    # Hinterkopf (|X| <= 0.04, Z in [1.80, 1.92], Y > 0)
    occiput = head[(np.abs(head[:, 0]) <= 0.04) & (head[:, 2] >= 1.80) & (head[:, 2] <= 1.92) & (head[:, 1] > 0.0)]
    # Schlaefen/Ohren-Breite (Z in [1.78, 1.90])
    temples = head[(head[:, 2] >= 1.78) & (head[:, 2] <= 1.90)]

    return {
        "head_x_min": round(float(head[:, 0].min()), 4),
        "head_x_max": round(float(head[:, 0].max()), 4),
        "head_y_front": round(float(head[:, 1].min()), 4),
        "head_y_back": round(float(head[:, 1].max()), 4),
        "head_z_min": round(float(head[:, 2].min()), 4),
        "head_z_crown": round(float(head[:, 2].max()), 4),
        "cranium_x_half": round(float(max(abs(cranium[:, 0].min()), abs(cranium[:, 0].max()))), 4),
        "forehead_y_front": round(float(forehead[:, 1].min()), 4) if len(forehead) else -0.175,
        "occiput_y_back": round(float(occiput[:, 1].max()), 4) if len(occiput) else 0.145,
        "temples_x_half": round(float(max(abs(temples[:, 0].min()), abs(temples[:, 0].max()))), 4),
        "brow_z": 1.855,
        "ear_top_z": 1.845,
        "nape_z": 1.725,
        "skull_pts": head,
    }


def _audit_single_hair_mesh(obj: Any, skull: Dict[str, Any], entry: Dict[str, Any]) -> Dict[str, Any]:
    import bpy  # type: ignore[import]

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    eval_me = eval_obj.to_mesh()

    mw = eval_obj.matrix_world
    verts_w = np.array([tuple(mw @ v.co) for v in eval_me.vertices], dtype=np.float64)
    n_verts = int(len(eval_me.vertices))
    n_polys = int(len(eval_me.polygons))

    # Smooth-Shading-Anteil
    if n_polys > 0:
        smooth_flags = np.array([bool(p.use_smooth) for p in eval_me.polygons], dtype=bool)
        smooth_ratio = float(np.mean(smooth_flags))
    else:
        smooth_ratio = 0.0

    # Negative Skalierung / Determinante -> umgedrehte Normalen!
    det = float(mw.to_3x3().determinant())
    neg_scale = any(float(s) < 0.0 for s in obj.scale)

    # Normalen-Orientierung grob pruefen (zeigen Normalen von der Schaedelmitte (0, 0, 1.86) nach aussen?)
    head_center = np.array([0.0, -0.01, 1.86], dtype=np.float64)
    mat_n = mw.to_3x3()
    out_dots = []
    step = max(1, n_verts // 400)
    for idx in range(0, n_verts, step):
        v = eval_me.vertices[idx]
        p_w = np.array(mw @ v.co, dtype=np.float64)
        n_w = np.array((mat_n @ v.normal).normalized(), dtype=np.float64)
        if det < 0.0:
            n_w = -n_w
        d_vec = p_w - head_center
        d_len = float(np.linalg.norm(d_vec))
        if d_len > 1e-4:
            out_dots.append(float(np.dot(n_w, d_vec / d_len)))
    outward_normal_ratio = float(np.mean(np.array(out_dots) > -0.05)) if out_dots else 1.0

    eval_obj.to_mesh_clear()

    # Bounding Box & Relationen zum Schaedel
    x_min, x_max = float(verts_w[:, 0].min()), float(verts_w[:, 0].max())
    y_min, y_max = float(verts_w[:, 1].min()), float(verts_w[:, 1].max())
    z_min, z_max = float(verts_w[:, 2].min()), float(verts_w[:, 2].max())

    # Stirn-Front-Anteil (|X| <= 0.05, Y < -0.10): tiefste Z-Kante (Stirnansatz!) & Front-Ueberstand
    # Bei stark zurueckweichendem Haaransatz (z.B. short_4 / fade_receding_veteran) liegen vorn
    # keine Vertices vor Y=-0.11 -> darf nicht faelschlich als Nacken-Brow-Clip gewertet werden!
    front_v = verts_w[(np.abs(verts_w[:, 0]) <= 0.06) & (verts_w[:, 1] <= -0.11)]
    forehead_z_min = float(front_v[:, 2].min()) if len(front_v) else None
    forehead_y_min = float(front_v[:, 1].min()) if len(front_v) else y_min

    # Kronen-Abstand (|X| <= 0.05, |Y| <= 0.05, oberste Z-Lage vs. Schaedelkrone)
    crown_v = verts_w[(np.abs(verts_w[:, 0]) <= 0.05) & (np.abs(verts_w[:, 1]) <= 0.05)]
    crown_z_bottom = float(crown_v[:, 2].min()) if len(crown_v) else z_min
    crown_z_top = float(crown_v[:, 2].max()) if len(crown_v) else z_max
    crown_gap_mm = (crown_z_bottom - skull["head_z_crown"]) * 1000.0

    # Oberflaechen-Glattheit / Oberflaechen-Rauigkeit (Abstandsvarianz von lokaler Ellipsoid-Huelle)
    # Ein glatter Helm hat extrem geringe radiale Varianz ueber den oberen Schaedel
    top_v = verts_w[verts_w[:, 2] >= 1.88]
    if len(top_v) > 20:
        rel = top_v - np.array([0.0, 0.0, 1.86])
        radii = np.linalg.norm(rel, axis=1)
        radial_std_mm = float(np.std(radii) * 1000.0)
    else:
        radial_std_mm = 0.0

    # Material-Inspektion
    mat_names = [s.material.name for s in obj.material_slots if s.material]
    roughness_val = None
    specular_val = None
    coat_val = None
    has_bump = False
    if obj.material_slots and obj.material_slots[0].material and obj.material_slots[0].material.node_tree:
        nt = obj.material_slots[0].material.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            r_inp = bsdf.inputs.get("Roughness")
            roughness_val = round(float(r_inp.default_value), 3) if r_inp and not r_inp.is_linked else "linked"
            sp_inp = bsdf.inputs.get("Specular IOR Level")
            specular_val = round(float(sp_inp.default_value), 3) if sp_inp and not sp_inp.is_linked else "linked"
            ct_inp = bsdf.inputs.get("Coat Weight")
            coat_val = round(float(ct_inp.default_value), 3) if ct_inp and not ct_inp.is_linked else "linked"
        has_bump = any(n.type in ("BUMP", "NORMAL_MAP") for n in nt.nodes)

    # Automatische Problem-Flags
    flags: List[str] = []
    if neg_scale or det < 0.0:
        flags.append("NEGATIVE_SCALE_FLIPPED_NORMALS")
    if smooth_ratio < 0.5:
        flags.append("FLAT_SHADING")
    if isinstance(roughness_val, float) and roughness_val < 0.65:
        flags.append("PLASTIC_GLOSS")
    if isinstance(coat_val, float) and coat_val > 0.02:
        flags.append("CLEARCOAT_PLASTIC")
    if not has_bump:
        flags.append("NO_STRAND_BUMP")
    if forehead_z_min is not None and forehead_z_min < skull["brow_z"] - 0.012:
        flags.append("LOW_FOREHEAD_OR_BROW_CLIP")
    if forehead_z_min is not None and forehead_z_min > 1.945:
        flags.append("HIGH_TOUPET_GAP")
    if crown_gap_mm > 8.0:
        flags.append("CROWN_HOVER")
    if abs(0.5 * (x_min + x_max)) > 0.012:
        flags.append("OFF_CENTER_X")
    if z_min > 1.86:
        flags.append("NO_SIDE_OR_NAPE_COVERAGE")
    if any(m != "MAT_hair" for m in mat_names):
        flags.append("LEGACY_MATERIAL")

    return {
        "hair_id": entry["id"],
        "name": entry["name"],
        "category": entry["category"],
        "blender_object": obj.name,
        "verts": n_verts,
        "polys": n_polys,
        "smooth_ratio": round(smooth_ratio, 3),
        "neg_scale": neg_scale,
        "det": round(det, 5),
        "outward_normal_ratio": round(outward_normal_ratio, 3),
        "location": [round(float(v), 4) for v in obj.location],
        "scale": [round(float(v), 4) for v in obj.scale],
        "bbox_world": {
            "x_min": round(x_min, 4),
            "x_max": round(x_max, 4),
            "x_center": round(0.5 * (x_min + x_max), 4),
            "y_front": round(y_min, 4),
            "y_back": round(y_max, 4),
            "z_min": round(z_min, 4),
            "z_max": round(z_max, 4),
        },
        "forehead_z_min": round(forehead_z_min, 4) if forehead_z_min is not None else None,
        "forehead_y_min": round(forehead_y_min, 4),
        "crown_z_top": round(crown_z_top, 4),
        "crown_gap_mm": round(crown_gap_mm, 1),
        "radial_std_mm": round(radial_std_mm, 2),
        "materials": mat_names,
        "roughness": roughness_val,
        "specular": specular_val,
        "coat": coat_val,
        "has_bump": has_bump,
        "flags": flags,
    }


def _setup_audit_scene_and_cameras() -> Dict[str, Any]:
    import bpy  # type: ignore[import]
    from mathutils import Vector  # type: ignore[import]

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 320
    scene.render.resolution_y = 320
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    if hasattr(scene, "eevee"):
        try:
            scene.eevee.taa_render_samples = 16
        except Exception:
            pass

    # Neutraler Base-Head (keine ablenkende Spielergesichts-Textur -> neutrales Haut-Mesh + mittelbraune Haare)
    from engine.blender_core.color_utils import hex_to_rgba01
    neutral_skin = hex_to_rgba01("#D8B094")
    neutral_hair = hex_to_rgba01("#2C221A")

    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "RGB" and (node.name == "skin" or node.label == "skin"):
                node.outputs[0].default_value = neutral_skin
            if node.type == "RGB" and (node.name == "hair_color" or node.label == "hair_color"):
                node.outputs[0].default_value = neutral_hair

    # HRN_Master_MASK im neutralen Audit so stellen, dass die reine 3D-Kopfgeometrie klar lesbar bleibt
    # (oder standard Fuehrich-Gesicht zur Augenbrauen/Stirn-Referenz!)
    fuehrich_png = ROOT_DIR / "leagues" / "bundesliga" / "vfb_stuttgart" / "assets" / "heads" / "fuehrich.png"
    mask_mat = bpy.data.materials.get("HRN_Master_MASK")
    if mask_mat and mask_mat.node_tree and fuehrich_png.is_file():
        img = bpy.data.images.load(str(fuehrich_png), check_existing=True)
        for n in mask_mat.node_tree.nodes:
            if n.type == "TEX_IMAGE":
                n.image = img
                break

    # Player_01 sicher einblenden
    p01 = bpy.data.objects.get("Player_01")
    if p01:
        p01.hide_render = False
        p01.hide_viewport = False

    # 3 dedizierte Kopf-Nahaufnahme-Kameras (exakt auf 0°, 45° front_left, 90° side_left um Kopfzentrum)
    target = Vector((0.0, 0.0, 1.845))
    dist = 1.55
    cam_specs = {
        "CAM_front": Vector((0.0, -dist, 1.88)),
        "CAM_front_left": Vector((dist * 0.7071, -dist * 0.7071, 1.90)),
        "CAM_side_left": Vector((dist, 0.0, 1.88)),
    }
    cams: Dict[str, Any] = {}
    for cname, loc in cam_specs.items():
        cam_data = bpy.data.cameras.new(f"AUDIT_{cname}")
        cam_data.lens = 85.0
        cam_obj = bpy.data.objects.new(f"AUDIT_{cname}", cam_data)
        scene.collection.objects.link(cam_obj)
        cam_obj.location = loc
        direction = target - loc
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cams[cname] = cam_obj

    return cams


def _run_blender_audit(mode: str, report_json: Path, renders_dir: Path, hair_hex: str = "#2C221A") -> None:
    import bpy  # type: ignore[import]

    p01 = bpy.data.objects.get("Player_01")
    anchor = bpy.data.objects.get("hair_anchor")
    if not p01 or not anchor:
        raise RuntimeError("Player_01 oder hair_anchor nicht in player.blend gefunden.")

    skull = _measure_skull(p01)
    cams = _setup_audit_scene_and_cameras()

    # Alle Haare ausblenden
    hairs_col = bpy.data.collections.get("hairs")
    if hairs_col:
        hairs_col.hide_render = False
        hairs_col.hide_viewport = False

    children_by_norm = {
        o.name.split(".")[0].replace("_", "").lower(): o for o in anchor.children
    }
    for o in anchor.children:
        o.hide_viewport = True
        o.hide_render = True

    # Bei mode == 'after' das neue Hair-Polish-System importieren
    hair_polish_mod = None
    if mode == "after":
        from engine.blender_core import hair_polish as hair_polish_mod

    renders_dir.mkdir(parents=True, exist_ok=True)
    items_report: List[Dict[str, Any]] = []

    for entry in HAIR_CATALOG:
        hid = entry["id"]
        bname = entry["blender_object"]

        # Alle Hair-Children wieder ausblenden
        for o in anchor.children:
            o.hide_viewport = True
            o.hide_render = True

        obj = None
        if bname:
            obj = bpy.data.objects.get(bname) or children_by_norm.get(bname.replace("_", "").lower())

        if obj is not None:
            obj.hide_viewport = False
            obj.hide_render = False
            audited_obj = obj
            if hair_polish_mod is not None:
                res = hair_polish_mod.apply_hair_polish(
                    hair_id=hid,
                    hair_obj=obj,
                    player_mesh=p01,
                    hair_hex=hair_hex,
                    skin_hex="#D8B094",
                    debug=False,
                )
                if isinstance(res, dict) and res.get("active_hair_obj") is not None:
                    audited_obj = res["active_hair_obj"]
            bpy.context.view_layer.update()
            rec = _audit_single_hair_mesh(audited_obj, skull, entry)
        else:
            if hair_polish_mod is not None:
                hair_polish_mod.apply_hair_polish(
                    hair_id=hid,
                    hair_obj=None,
                    player_mesh=p01,
                    hair_hex=hair_hex,
                    skin_hex="#D8B094",
                    debug=False,
                )
            bpy.context.view_layer.update()
            rec = {
                "hair_id": hid,
                "name": entry["name"],
                "category": entry["category"],
                "blender_object": None,
                "verts": 0,
                "polys": 0,
                "flags": ["BALD_NO_MESH"],
            }

        items_report.append(rec)

        # 3 Winkel rendern
        for cname, cam_obj in cams.items():
            bpy.context.scene.camera = cam_obj
            out_png = renders_dir / f"{hid}_{cname}.png"
            bpy.context.scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

        print(f"[AUDIT-{mode.upper()}] {hid:10s} ({str(bname):24s}) verts={rec.get('verts', 0):6d} flags={rec.get('flags')}", flush=True)

    skull_clean = {k: v for k, v in skull.items() if k != "skull_pts"}
    report_payload = {
        "mode": mode,
        "blend_file": "blender/player.blend",
        "render_engine": bpy.context.scene.render.engine,
        "skull_metrics": skull_clean,
        "total_entries": len(items_report),
        "items": items_report,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[AUDIT] Report geschrieben: {report_json}", flush=True)


# ---------------------------------------------------------------------------
# 2. Kontaktraster bauen (in .venv via OpenCV)
# ---------------------------------------------------------------------------

def build_catalog_contact_sheet(
    report_json: Path,
    renders_dir: Path,
    output_png: Path,
    title: str,
) -> Path:
    import cv2

    rep = json.loads(report_json.read_text(encoding="utf-8"))
    items = rep["items"]

    # 3 Spalten von Karten pro Reihe; jede Karte zeigt [CAM_front | CAM_front_left | CAM_side_left] + Header/Flags
    cols = 3
    rows = (len(items) + cols - 1) // cols
    thumb = 190
    card_w = thumb * 3 + 24
    card_h = thumb + 76
    margin = 16
    hdr_h = 58

    canvas_w = margin * 2 + cols * card_w
    canvas_h = margin * 2 + hdr_h + rows * card_h
    canvas = np.full((canvas_h, canvas_w, 3), (20, 22, 28), dtype=np.uint8)

    cv2.putText(canvas, title, (margin, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (245, 248, 255), 2, cv2.LINE_AA)

    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = margin + c * card_w
        y0 = margin + hdr_h + r * card_h
        hid = item["hair_id"]
        bname = item.get("blender_object") or "none"
        flags = item.get("flags") or []

        # Kartenhintergrund
        border_col = (70, 76, 92)
        if any(f in flags for f in ("NEGATIVE_SCALE_FLIPPED_NORMALS", "LOW_FOREHEAD_OR_BROW_CLIP", "CROWN_HOVER")):
            border_col = (70, 90, 220)
        cv2.rectangle(canvas, (x0 + 4, y0 + 4), (x0 + card_w - 4, y0 + card_h - 4), (32, 36, 44), -1)
        cv2.rectangle(canvas, (x0 + 4, y0 + 4), (x0 + card_w - 4, y0 + card_h - 4), border_col, 1)

        # Header-Zeile
        hdr_txt = f"{hid} | {bname} ({item.get('verts', 0)}v)"
        cv2.putText(canvas, hdr_txt[:54], (x0 + 12, y0 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 245, 210), 1, cv2.LINE_AA)

        # Metrik-Zeile
        fz = item.get("forehead_z_min")
        cg = item.get("crown_gap_mm")
        rstd = item.get("radial_std_mm")
        rgh = item.get("roughness")
        meta_parts = []
        if fz is not None:
            meta_parts.append(f"fZ={fz:.3f}")
        if cg is not None:
            meta_parts.append(f"gap={cg:+.0f}mm")
        if rstd is not None:
            meta_parts.append(f"rStd={rstd:.1f}mm")
        if rgh is not None:
            meta_parts.append(f"R={rgh}")
        meta_txt = " ".join(meta_parts)
        cv2.putText(canvas, meta_txt[:66], (x0 + 12, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 198, 212), 1, cv2.LINE_AA)

        # Flags-Zeile
        flag_str = ", ".join(flags[:3]) if flags else "OK"
        f_col = (120, 245, 130) if not flags or flags == ["BALD_NO_MESH"] else (110, 185, 255)
        cv2.putText(canvas, flag_str[:68], (x0 + 12, y0 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.37, f_col, 1, cv2.LINE_AA)

        # 3 Winkel-Thumbs
        for vi, cname in enumerate(("CAM_front", "CAM_front_left", "CAM_side_left")):
            p = renders_dir / f"{hid}_{cname}.png"
            tx = x0 + 12 + vi * thumb
            ty = y0 + 68
            if p.is_file():
                im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if im is not None:
                    if im.shape[2] == 4:
                        a = im[:, :, 3:4].astype(np.float32) / 255.0
                        bg = np.full((im.shape[0], im.shape[1], 3), (48, 52, 62), dtype=np.float32)
                        bgr = np.clip(im[:, :, :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
                    else:
                        bgr = im[:, :, :3]
                    resized = cv2.resize(bgr, (thumb - 4, thumb - 4), interpolation=cv2.INTER_AREA)
                    canvas[ty:ty + thumb - 4, tx:tx + thumb - 4] = resized

    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), canvas)
    print(f"[AUDIT] Kontaktraster gespeichert: {output_png} ({canvas_w}x{canvas_h})")
    return output_png


# ---------------------------------------------------------------------------
# 3. CLI
# ---------------------------------------------------------------------------

def main() -> None:
    argv = sys.argv[1:]
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]

    import argparse
    parser = argparse.ArgumentParser(description="Audit & Kontaktraster aller 3D-Hair-Meshes in player.blend")
    parser.add_argument("--mode", choices=["before", "after"], default="before")
    parser.add_argument("--blend", type=str, default=str(ROOT_DIR / "blender" / "player.blend"))
    parser.add_argument("--report-json", type=str, default=None)
    parser.add_argument("--output-png", type=str, default=None)
    parser.add_argument("--hair-hex", type=str, default="#2C221A")
    args = parser.parse_args(argv)

    report_json = Path(args.report_json) if args.report_json else (
        AUDIT_DIR / ("hair_audit_report.json" if args.mode == "before" else "hair_audit_report_after.json")
    )
    renders_dir = AUDIT_DIR / f"renders_{args.mode}"
    output_png = Path(args.output_png) if args.output_png else (AUDIT_DIR / f"catalog_{args.mode}.png")

    if _running_inside_blender():
        _run_blender_audit(mode=args.mode, report_json=report_json, renders_dir=renders_dir, hair_hex=args.hair_hex)
        return

    from config.path_resolver import load_paths_config
    paths = load_paths_config(ROOT_DIR / "config" / "paths_config.json")
    blender_exe = str(paths["blender_exe"])
    cmd = [
        blender_exe,
        str(args.blend),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--mode",
        args.mode,
        "--report-json",
        str(report_json),
        "--hair-hex",
        args.hair_hex,
    ]
    print(f"[AUDIT] Starte Blender headless ({args.mode})...")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in res.stdout.splitlines():
        if "[AUDIT" in line or "[HAIR" in line:
            print(line)
    if res.returncode != 0:
        raise RuntimeError(f"Blender-Audit fehlgeschlagen:\n{res.stdout}\n{res.stderr}")

    title = (
        "OVERTURBO HAIR CATALOG AUDIT — BEFORE (RAW player.blend, 29 Entries x 3 Views)"
        if args.mode == "before"
        else "OVERTURBO HAIR CATALOG AUDIT — AFTER (Paket L2 Fit + Matte Strand Shader + Scalp Fade)"
    )
    build_catalog_contact_sheet(report_json, renders_dir, output_png, title=title)


if __name__ == "__main__":
    main()
