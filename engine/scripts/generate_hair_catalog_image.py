"""
Generates a comprehensive 2D visual contact sheet (`assets/ui/hair_catalog_grid.png`)
AND (via `--render-thumbs`) renders all 29 Hair-Picker thumbnails (`assets/ui/hair_thumbs/<id>.png`)
directly in Blender with the Paket L2.6 pipeline (matte strand shader, anatomical scalp fade,
procedural `short_1` buzzcut shell, fixed `mid_5`/`quiff_3`/`quiff_6`/`short_4`, and seamless face mask).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image, ImageDraw, ImageFont
from engine.blender_core.hair_catalog import HAIR_CATALOG


def _build_blender_thumb_script(
    thumbs_dir: Path,
    hair_hex: str = "#2B2118",
    res: int = 512,
) -> str:
    return f"""
import math, sys
from pathlib import Path
sys.path.insert(0, r'{str(ROOT_DIR)}')

import bpy
from mathutils import Vector

from engine.blender_core.hair_catalog import HAIR_CATALOG
from engine.blender_core.hair_polish import apply_hair_polish, apply_seamless_face_mask_polish
from engine.blender_core.color_utils import hex_to_rgba01

p01 = bpy.data.objects.get('Player_01')
anchor = bpy.data.objects.get('hair_anchor')
if not p01 or not anchor:
    raise RuntimeError('Player_01 oder hair_anchor fehlt in player.blend')

scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.film_transparent = True
scene.render.resolution_x = {int(res)}
scene.render.resolution_y = {int(res)}
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'

# Clean studio neutral slate training shirt (replaces bright lime default)
def _set_rgb(mat_name, node_names, hex_val):
    mat = bpy.data.materials.get(mat_name)
    if not mat or not mat.use_nodes or not mat.node_tree:
        return
    rgba = hex_to_rgba01(hex_val)
    for n in mat.node_tree.nodes:
        if n.type == 'RGB' and (n.name in node_names or n.label in node_names):
            n.outputs[0].default_value = rgba

_set_rgb('MAT_shirt', ('shirt', 'shirt_secondary', 'sleeve_color'), '#2C3545')
_set_rgb('MAT_shirt', ('trim_color',), '#CBD5E1')
_set_rgb('MAT_club', ('shirt',), '#2C3545')
_set_rgb('MAT_number', ('shirt',), '#2C3545')

# Clean neutral face texture + L2.6 seamless face-mask polish (no missing-texture magenta!)
base_img = None
ref_face_candidates = [
    Path(r'{str(ROOT_DIR)}') / 'assets' / 'heads' / 'vfb_stuttgart' / 'fuehrich.png',
    Path(r'{str(ROOT_DIR)}') / 'assets' / 'heads' / 'werder_bremen' / 'friedl.png',
]
ref_face_path = next((p for p in ref_face_candidates if p.is_file()), None)
mask_mat = bpy.data.materials.get('HRN_Master_MASK')
if mask_mat and mask_mat.node_tree:
    tex_node = next((n for n in mask_mat.node_tree.nodes if n.type == 'TEX_IMAGE'), None)
    if tex_node is not None and ref_face_path is not None:
        base_img = bpy.data.images.load(str(ref_face_path), check_existing=True)
        tex_node.image = base_img
eff_skin = apply_seamless_face_mask_polish(p01, face_image=base_img, skin_hex='#E8BEA2', debug=False)

# Balanced studio lighting (use existing scene lights gently + soft rim/fill, no blown-out highlights!)
for obj in list(bpy.data.objects):
    if obj.type == 'LIGHT' and obj.name.startswith('THUMB_'):
        bpy.data.objects.remove(obj, do_unlink=True)

def _add_light(name, ltype, loc, energy, size=1.0, rot=(0, 0, 0)):
    ld = bpy.data.lights.new(name, type=ltype)
    ld.energy = energy
    if ltype == 'AREA':
        ld.size = size
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = rot
    return lo

_add_light('THUMB_Key', 'AREA', (1.2, -1.7, 2.55), 35.0, 1.6, (math.radians(52), 0.0, math.radians(34)))
_add_light('THUMB_Rim', 'AREA', (0.1, 1.5, 2.50), 45.0, 1.4, (math.radians(-45), 0.0, math.radians(180)))

# Hero 3/4-front portrait camera (22 deg front-left: shows hairline, crown volume AND side fade/taper!)
deps = bpy.context.evaluated_depsgraph_get()
pe = p01.evaluated_get(deps)
pme = pe.to_mesh()
zs = [float((pe.matrix_world @ v.co).z) for v in pme.vertices]
z_crown = max(zs) if zs else 2.01
pe.to_mesh_clear()

target = Vector((0.005, -0.04, z_crown - 0.135))
dist = 1.08
az = math.radians(22.0)
cam_loc = Vector((target.x + dist * math.sin(az), target.y - dist * math.cos(az), target.z + 0.04))
cam_data = bpy.data.cameras.new('THUMB_CAM')
cam_data.lens = 85.0
cam_obj = bpy.data.objects.new('THUMB_CAM', cam_data)
scene.collection.objects.link(cam_obj)
cam_obj.location = cam_loc
cam_obj.rotation_euler = (target - cam_loc).to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam_obj

hairs_col = bpy.data.collections.get('hairs')
if hairs_col:
    hairs_col.hide_render = False
    hairs_col.hide_viewport = False

children_by_norm = {{
    o.name.split('.')[0].replace('_', '').lower(): o for o in anchor.children
}}

out_dir = Path(r'{str(thumbs_dir)}')
out_dir.mkdir(parents=True, exist_ok=True)

rendered = 0
for entry in HAIR_CATALOG:
    hid = entry['id']
    bname = entry['blender_object']

    for o in anchor.children:
        o.hide_viewport = True
        o.hide_render = True

    hobj = None
    if bname:
        hobj = bpy.data.objects.get(bname) or children_by_norm.get(bname.replace('_', '').lower())
        if hobj is not None:
            hobj.hide_viewport = False
            hobj.hide_render = False

    apply_hair_polish(
        hair_id=hid,
        hair_obj=hobj,
        player_mesh=p01,
        hair_hex='{hair_hex}',
        skin_hex=eff_skin,
        debug=False,
    )
    bpy.context.view_layer.update()

    out_png = out_dir / f'{{hid}}.png'
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    rendered += 1
    print(f'[THUMB] {{rendered:2d}}/{{len(HAIR_CATALOG)}} {{hid:10s}} -> {{out_png.name}}', flush=True)

print(f'[THUMB][DONE] Rendered {{rendered}}/{{len(HAIR_CATALOG)}} L2.6 hair picker thumbnails!', flush=True)
"""


def render_all_hair_thumbnails(
    thumbs_dir: Optional[Path] = None,
    hair_hex: str = "#2B2118",
    res: int = 512,
) -> Path:
    """Rendert alle 29 Hair-Picker-Thumbnails mit dem aktuellen L2.6-Setup in Blender."""
    from config.path_resolver import load_paths_config

    out_dir = Path(thumbs_dir) if thumbs_dir is not None else (ROOT_DIR / "assets" / "ui" / "hair_thumbs")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = load_paths_config(ROOT_DIR / "config" / "paths_config.json")
    blender_exe = str(paths["blender_exe"])
    blend_file = str(ROOT_DIR / paths["blend_files"]["action"])

    script_src = _build_blender_thumb_script(out_dir, hair_hex=hair_hex, res=res)
    with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="render_hair_thumbs_", delete=False, encoding="utf-8") as tf:
        tf.write(script_src)
        tmp_script = Path(tf.name)

    try:
        r = subprocess.run(
            [
                blender_exe,
                blend_file,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(tmp_script),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in r.stdout.splitlines():
            if "[THUMB]" in line or "[HAIR" in line:
                print(line, flush=True)
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr, flush=True)
            raise RuntimeError(f"Blender Thumbnail-Render fehlgeschlagen (Exit {r.returncode})")
    finally:
        try:
            tmp_script.unlink()
        except OSError:
            pass

    return out_dir


def generate_catalog_image(
    output_path: str = "assets/ui/hair_catalog_grid.png",
    thumbs_dir: Optional[Path] = None,
) -> Path:
    cols = 6
    rows = (len(HAIR_CATALOG) + cols - 1) // cols
    cell_w, cell_h = 320, 390
    grid_w, grid_h = cols * cell_w + 40, rows * cell_h + 120

    canvas = Image.new("RGBA", (grid_w, grid_h), (18, 22, 28, 255))
    draw = ImageDraw.Draw(canvas)

    # Fonts
    try:
        font_title = ImageFont.truetype("arial.ttf", 34)
        font_id = ImageFont.truetype("arialbd.ttf", 22)
        font_name = ImageFont.truetype("arialbd.ttf", 15)
        font_cat = ImageFont.truetype("arial.ttf", 12)
        font_sub = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font_title = font_id = font_name = font_cat = font_sub = ImageFont.load_default()

    draw.text((30, 25), "OverTurbo - 3D Haar-Katalog & Archetypen (Paket L2.6)", fill=(255, 255, 255, 255), font=font_title)
    draw.text(
        (30, 70),
        f"{len(HAIR_CATALOG) - 1} modulare 3D-Frisuren + Glatze ({len(HAIR_CATALOG)}/29) | "
        "short_1..6, mid_1..5, quiff_1..6, part_1..4, afro_1..3, dreads_1..3, long_1, bald",
        fill=(160, 175, 195, 255),
        font=font_sub,
    )

    cat_colors = {
        "short": (52, 152, 219),
        "mid": (46, 204, 113),
        "quiff": (243, 156, 18),
        "part": (155, 89, 182),
        "afro": (231, 76, 60),
        "dreads": (26, 188, 156),
        "bald": (149, 165, 166),
    }

    tdir = Path(thumbs_dir) if thumbs_dir is not None else (ROOT_DIR / "assets" / "ui" / "hair_thumbs")

    for idx, entry in enumerate(HAIR_CATALOG):
        r = idx // cols
        c = idx % cols
        x = 20 + c * cell_w
        y = 110 + r * cell_h

        # Card container
        draw.rounded_rectangle(
            (x + 6, y + 6, x + cell_w - 6, y + cell_h - 6),
            radius=12,
            fill=(28, 34, 44, 255),
            outline=(48, 58, 76, 255),
            width=1,
        )

        # Hair thumbnail
        thumb_path = tdir / f"{entry['id']}.png"
        if thumb_path.exists():
            with Image.open(thumb_path) as thumb:
                thumb_rgba = thumb.convert("RGBA").resize((260, 260), Image.Resampling.LANCZOS)
                canvas.alpha_composite(thumb_rgba, (x + 30, y + 15))

        # Category pill
        cat_key = entry["category"]
        c_col = cat_colors.get(cat_key, (100, 100, 100))
        draw.rounded_rectangle((x + 18, y + 285, x + 120, y + 308), radius=6, fill=c_col)
        draw.text((x + 24, y + 289), entry["category_label"][:14], fill=(255, 255, 255, 255), font=font_cat)

        # Short ID badge
        draw.text((x + 135, y + 286), entry["id"], fill=(0, 255, 204, 255), font=font_id)

        # Name
        draw.text((x + 18, y + 320), entry["name"], fill=(245, 245, 250, 255), font=font_name)

        # Description
        desc_short = entry["desc"]
        if len(desc_short) > 38:
            desc_short = desc_short[:35] + "..."
        draw.text((x + 18, y + 344), desc_short, fill=(145, 158, 175, 255), font=font_cat)

    out_p = Path(output_path)
    if not out_p.is_absolute():
        out_p = ROOT_DIR / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, "PNG")
    print(f"[OK] Saved catalog grid: {out_p}", flush=True)
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description="OverTurbo 3D Hair Picker Thumbnail & Contact-Sheet Generator (L2.6)")
    parser.add_argument("--render-thumbs", action="store_true", help="Alle 29 Hair-Thumbnails mit Blender (L2.6) neu rendern")
    parser.add_argument("--hair-hex", default="#2B2118", help="Haarfarbe fuer Thumbnails (Default: #2B2118)")
    parser.add_argument("--res", type=int, default=512, help="Aufloesung der quadratischen Thumbnails (Default: 512)")
    parser.add_argument("--output", default="assets/ui/hair_catalog_grid.png", help="Zielpfad fuer das Uebersichts-Grid")
    parser.add_argument("--copy-check", default="", help="Optionaler zweiter Ausgabepfad (z.B. scratch/hair_audit/picker_thumbnails_check.png)")
    args = parser.parse_args()

    tdir = ROOT_DIR / "assets" / "ui" / "hair_thumbs"
    if args.render_thumbs:
        render_all_hair_thumbnails(thumbs_dir=tdir, hair_hex=args.hair_hex, res=args.res)

    out_p = generate_catalog_image(output_path=args.output, thumbs_dir=tdir)
    if args.copy_check:
        cp = Path(args.copy_check)
        if not cp.is_absolute():
            cp = ROOT_DIR / cp
        cp.parent.mkdir(parents=True, exist_ok=True)
        Image.open(out_p).save(cp, "PNG")
        print(f"[OK] Copied check sheet: {cp}", flush=True)


if __name__ == "__main__":
    main()
