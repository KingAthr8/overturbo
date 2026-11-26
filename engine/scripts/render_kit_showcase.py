"""
Renders a multi-kit showcase gallery comparing 5 procedural kit variations on Player_01:
1. Brustring (VfB Stuttgart Style: White / Red)
2. Längsstreifen mit DFL-Rückennummern-Freifläche (Red / White)
3. Kontrast-Ärmel (Arsenal / RB Leipzig Look) mit Bündchen-Akzent
4. Querstreifen / Hoops (Green / White)
5. Diagonalschärpe / Sash (Charcoal / Gold)

Generates front & 3/4 back angles, then composites them into a high-res showcase graphic.
"""
from __future__ import annotations
import os
import sys
import shutil
import math
import json
from pathlib import Path

try:
    import bpy  # type: ignore
except ImportError:
    bpy = None

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VARIANTS = [
    {
        "id": "1_brustring",
        "name": "1. BRUSTRING",
        "subtitle": "VfB Stuttgart Style",
        "shirt": "#FFFFFF",
        "sec": "#E30613",
        "sleeve": "#FFFFFF",
        "trim": "#E30613",
        "pattern_id": 1.0,
        "ring_y": 0.62,
        "ring_height": 0.16,
        "back_patch": 1.0,
        "shorts": "#FFFFFF",
        "shorts_trim": "#E30613",
        "socks": "#FFFFFF",
        "socks_trim": "#E30613",
        "number": 9,
        "num_color": "black",
        "club_badge": "vfb_stuttgart",
    },
    {
        "id": "2_stripes",
        "name": "2. LÄNGSSTREIFEN",
        "subtitle": "DFL Nummern-Patch",
        "shirt": "#E30613",
        "sec": "#FFFFFF",
        "sleeve": "#E30613",
        "trim": "#111111",
        "pattern_id": 2.0,
        "stripe_scale": 6.0,
        "back_patch": 1.0,
        "shorts": "#111111",
        "shorts_trim": "#E30613",
        "socks": "#E30613",
        "socks_trim": "#FFFFFF",
        "number": 10,
        "num_color": "white",
    },
    {
        "id": "3_contrast_sleeves",
        "name": "3. KONTRAST-ÄRMEL",
        "subtitle": "Arsenal / Leipzig Look",
        "shirt": "#DC052D",
        "sec": "#FFFFFF",
        "sleeve": "#FFFFFF",
        "trim": "#FFFFFF",
        "pattern_id": 4.0,
        "back_patch": 1.0,
        "shorts": "#FFFFFF",
        "shorts_trim": "#DC052D",
        "socks": "#DC052D",
        "socks_trim": "#FFFFFF",
        "number": 7,
        "num_color": "white",
    },
    {
        "id": "4_hoops",
        "name": "4. QUERSTREIFEN",
        "subtitle": "Ringel-Streifen Hoops",
        "shirt": "#008040",
        "sec": "#FFFFFF",
        "sleeve": "#008040",
        "trim": "#008040",
        "pattern_id": 3.0,
        "back_patch": 1.0,
        "shorts": "#FFFFFF",
        "shorts_trim": "#008040",
        "socks": "#008040",
        "socks_trim": "#FFFFFF",
        "number": 11,
        "num_color": "white",
    },
    {
        "id": "5_sash",
        "name": "5. DIAGONALSCHÄRPE",
        "subtitle": "Goldene Brust-Schärpe",
        "shirt": "#1A1A1A",
        "sec": "#F5A623",
        "sleeve": "#1A1A1A",
        "trim": "#F5A623",
        "pattern_id": 5.0,
        "back_patch": 1.0,
        "shorts": "#1A1A1A",
        "shorts_trim": "#F5A623",
        "socks": "#1A1A1A",
        "socks_trim": "#F5A623",
        "number": 8,
        "num_color": "white",
    },
]


def setup_showcase_cameras():
    def get_or_create_cam(name):
        cam = bpy.data.objects.get(name)
        if not cam:
            cdata = bpy.data.cameras.new(name=name)
            cdata.lens = 50.0
            cam = bpy.data.objects.new(name, cdata)
            bpy.context.scene.collection.objects.link(cam)
        return cam

    # Target empty at player center
    target = bpy.data.objects.get("CAM_target")
    if not target:
        target = bpy.data.objects.new("CAM_target", None)
        target.location = (0, 0, 1.05)
        bpy.context.scene.collection.objects.link(target)

    # 1. Front Camera: tight full-body framing
    cam_front = get_or_create_cam("SHOW_CAM_front")
    cam_front.location = (0.0, -5.6, 1.1)
    cam_front.rotation_euler = (math.radians(90), 0, 0)

    # 2. Back 3/4 Angle Camera
    cam_angle = get_or_create_cam("SHOW_CAM_angle")
    cam_angle.location = (3.6, 4.5, 1.5)
    for c in list(cam_angle.constraints):
        cam_angle.constraints.remove(c)
    tt = cam_angle.constraints.new(type="TRACK_TO")
    tt.target = target
    tt.track_axis = "TRACK_NEGATIVE_Z"
    tt.up_axis = "UP_Y"
    
    return cam_front, cam_angle


def apply_kit(
    shirt_hex: str,
    sec_hex: str,
    sleeve_hex: str,
    trim_hex: str,
    pattern_id: float,
    ring_y: float = 0.62,
    ring_height: float = 0.16,
    ring_back: float = 0.0,
    stripe_scale: float = 6.0,
    back_patch: float = 1.0,
    shorts_hex: str = "#FFFFFF",
    shorts_trim_hex: str = "#E30613",
    shorts_pattern: float = 1.0,
    socks_hex: str = "#FFFFFF",
    socks_trim_hex: str = "#E30613",
    socks_pattern: float = 1.0,
    number_int: int = 9,
    number_color: str = "white",
    club_badge: Optional[str] = None,
):
    from engine.commands.command_utils import (
        apply_material_color,
        apply_named_material_color,
        apply_material_value,
        apply_material_image,
    )
    
    scene_cfg = {
        "materials": {
            "MAT_shirt": {"rgb_node": "shirt"},
            "MAT_shorts": {"rgb_node": "shorts"},
            "MAT_socks": {"rgb_node": "socks"},
            "MAT_number": {"rgb_node": "shirt", "png_node": "number"},
            "MAT_club": {"rgb_node": "shirt", "png_node": "club"},
        }
    }
    
    # 1. Base Colors
    apply_material_color(scene_cfg, "MAT_shirt", shirt_hex)
    apply_material_color(scene_cfg, "MAT_shorts", shorts_hex)
    apply_material_color(scene_cfg, "MAT_socks", socks_hex)
    apply_material_color(scene_cfg, "MAT_number", shirt_hex)
    apply_material_color(scene_cfg, "MAT_club", shirt_hex)
    
    # 2. Procedural Pattern Colors on MAT_shirt
    apply_named_material_color("MAT_shirt", "shirt_secondary", sec_hex)
    apply_named_material_color("MAT_shirt", "sleeve_color", sleeve_hex)
    apply_named_material_color("MAT_shirt", "trim_color", trim_hex)
    
    # 3. Procedural Pattern Values on MAT_shirt
    apply_material_value("MAT_shirt", "shirt_pattern", pattern_id)
    apply_material_value("MAT_shirt", "ring_y", ring_y)
    apply_material_value("MAT_shirt", "ring_height", ring_height)
    apply_material_value("MAT_shirt", "ring_back", ring_back)
    apply_material_value("MAT_shirt", "stripe_scale", stripe_scale)
    apply_material_value("MAT_shirt", "back_number_patch", back_patch)
    
    # 4. Shorts Trim & Pattern
    apply_named_material_color("MAT_shorts", "shorts_trim", shorts_trim_hex)
    apply_material_value("MAT_shorts", "shorts_pattern", shorts_pattern)
    
    # 5. Socks Trim & Pattern
    apply_named_material_color("MAT_socks", "socks_trim", socks_trim_hex)
    apply_material_value("MAT_socks", "socks_pattern", socks_pattern)
    
    # 6. Number image
    num_path = REPO_ROOT / "assets" / "numbers" / number_color / f"{number_int}.png"
    if num_path.is_file():
        apply_material_image(scene_cfg, "MAT_number", str(num_path))

    # 7. Club logo
    if club_badge:
        logo_path = REPO_ROOT / "assets" / "clubs" / "logo" / f"{club_badge}.png"
        if logo_path.is_file():
            apply_material_image(scene_cfg, "MAT_club", str(logo_path))
    else:
        empty_path = REPO_ROOT / "assets" / "empty.png"
        if empty_path.is_file():
            apply_material_image(scene_cfg, "MAT_club", str(empty_path))


def render_all_variants():
    out_dir = REPO_ROOT / "scratch" / "kit_showcase_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in dir(bpy.types) else "BLENDER_EEVEE"
    scene.render.resolution_x = 480
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    
    cam_front, cam_angle = setup_showcase_cameras()
    
    manifest = []
    
    for v in VARIANTS:
        print(f"[RENDER] Configuring Kit: {v['name']} ({v['subtitle']})...", flush=True)
        apply_kit(
            shirt_hex=v["shirt"],
            sec_hex=v["sec"],
            sleeve_hex=v["sleeve"],
            trim_hex=v["trim"],
            pattern_id=v["pattern_id"],
            ring_y=v.get("ring_y", 0.62),
            ring_height=v.get("ring_height", 0.16),
            ring_back=v.get("ring_back", 0.0),
            stripe_scale=v.get("stripe_scale", 6.0),
            back_patch=v.get("back_patch", 1.0),
            shorts_hex=v["shorts"],
            shorts_trim_hex=v["shorts_trim"],
            shorts_pattern=1.0,
            socks_hex=v["socks"],
            socks_trim_hex=v["socks_trim"],
            socks_pattern=1.0,
            number_int=v["number"],
            number_color=v["num_color"],
            club_badge=v.get("club_badge"),
        )
        
        # Front Render
        front_path = out_dir / f"{v['id']}_front.png"
        scene.camera = cam_front
        scene.render.filepath = str(front_path.resolve())
        bpy.ops.render.render(write_still=True)
        
        # Back Angle Render
        back_path = out_dir / f"{v['id']}_back.png"
        scene.camera = cam_angle
        scene.render.filepath = str(back_path.resolve())
        bpy.ops.render.render(write_still=True)
        
        manifest.append({
            "variant": v,
            "front": str(front_path.resolve()),
            "back": str(back_path.resolve()),
        })
        print(f"[RENDER] Done: {v['id']} (Front & Back)", flush=True)
        
    manifest_file = out_dir / "manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[RENDER] All 5 variants rendered successfully. Manifest written to {manifest_file}")


def composite_showcase():
    from PIL import Image, ImageDraw, ImageFont
    
    out_dir = REPO_ROOT / "scratch" / "kit_showcase_renders"
    manifest_file = out_dir / "manifest.json"
    if not manifest_file.exists():
        print("[SHOWCASE] Manifest file not found. Run render step first.")
        return
        
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    cols = len(manifest)
    card_w = 480
    card_h = 720
    header_h = 130
    footer_h = 40
    padding = 20
    
    total_w = cols * card_w + (cols + 1) * padding
    total_h = header_h + 2 * card_h + padding + footer_h
    
    img = Image.new("RGBA", (total_w, total_h), (18, 20, 24, 255))
    draw = ImageDraw.Draw(img)
    
    try:
        font_main = ImageFont.truetype("arialbd.ttf", 34)
        font_sub = ImageFont.truetype("arial.ttf", 22)
        font_title = ImageFont.truetype("arialbd.ttf", 46)
        font_subtitle = ImageFont.truetype("arial.ttf", 24)
        font_tag = ImageFont.truetype("arialbd.ttf", 20)
    except Exception:
        font_main = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_title = font_main
        font_subtitle = font_sub
        font_tag = font_sub

    # Global Title
    draw.text((padding, 25), "OVERTURBO  |  BUNDESLIGA KIT PATTERN SYSTEM 2.0", fill=(255, 255, 255), font=font_title)
    draw.text((padding, 80), "Parametrische Prozedurale Trikots: Brustring, Längsstreifen, Kontrast-Ärmel, Querstreifen & Schärpe", fill=(160, 175, 195), font=font_subtitle)
    
    for idx, item in enumerate(manifest):
        v = item["variant"]
        front_path = Path(item["front"])
        back_path = Path(item["back"])
        
        x = padding + idx * (card_w + padding)
        y_top = header_h
        
        # Column Background Card
        draw.rounded_rectangle([x, y_top, x + card_w, y_top + 2 * card_h + 10], radius=14, fill=(28, 32, 38, 255), outline=(55, 65, 80, 255), width=2)
        
        # Header Badge
        draw.rounded_rectangle([x + 10, y_top + 10, x + card_w - 10, y_top + 72], radius=8, fill=(40, 48, 60, 255))
        draw.text((x + 20, y_top + 16), v["name"], fill=(255, 215, 0), font=font_main)
        draw.text((x + 20, y_top + 45), v["subtitle"], fill=(200, 210, 225), font=font_sub)
        
        # Front Render
        if front_path.exists():
            f_img = Image.open(front_path).convert("RGBA")
            bbox = f_img.getbbox()
            if bbox:
                f_img = f_img.crop(bbox)
            # Scale proportionally to fit within card
            f_w = card_w - 40
            f_h = card_h - 90
            ratio = min(f_w / f_img.width, f_h / f_img.height)
            new_size = (int(f_img.width * ratio), int(f_img.height * ratio))
            f_img = f_img.resize(new_size, Image.Resampling.LANCZOS)
            offset_x = x + (card_w - new_size[0]) // 2
            offset_y = y_top + 80 + (f_h - new_size[1]) // 2
            img.paste(f_img, (offset_x, offset_y), f_img)
            draw.text((x + 25, y_top + 88), "FRONT", fill=(255, 255, 255, 220), font=font_tag)
            
        # Back Angle Render
        if back_path.exists():
            b_img = Image.open(back_path).convert("RGBA")
            bbox = b_img.getbbox()
            if bbox:
                b_img = b_img.crop(bbox)
            b_w = card_w - 40
            b_h = card_h - 90
            ratio = min(b_w / b_img.width, b_h / b_img.height)
            new_size = (int(b_img.width * ratio), int(b_img.height * ratio))
            b_img = b_img.resize(new_size, Image.Resampling.LANCZOS)
            offset_x = x + (card_w - new_size[0]) // 2
            offset_y = y_top + card_h + 20 + (b_h - new_size[1]) // 2
            img.paste(b_img, (offset_x, offset_y), b_img)
            draw.text((x + 25, y_top + card_h + 30), "RÜCKEN (DFL-PATCH)", fill=(255, 255, 255, 220), font=font_tag)

    # Save Composite
    showcase_out = REPO_ROOT / "assets" / "preview" / "kit_patterns_showcase.png"
    showcase_out.parent.mkdir(parents=True, exist_ok=True)
    img.save(showcase_out, "PNG")
    print(f"[SHOWCASE] Composite saved to {showcase_out}")
    
    # Copy to Artifact directory
    artifact_dir = Path("C:/Users/7uukkii/.gemini/antigravity/brain/fdd18dbe-a3f5-45ad-b1c3-699f96a63a00")
    if artifact_dir.is_dir():
        artifact_dest = artifact_dir / "kit_patterns_showcase.png"
        shutil.copy2(showcase_out, artifact_dest)
        print(f"[SHOWCASE] Copied to artifact directory: {artifact_dest}")


if __name__ == "__main__":
    if bpy is not None:
        render_all_variants()
    else:
        composite_showcase()
