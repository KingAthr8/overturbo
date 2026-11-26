"""
Generates a comprehensive 2D visual contact sheet of all 3D hair archetypes
in assets/ui/hair_catalog_grid.png.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parents[2]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from PIL import Image, ImageDraw, ImageFont
from engine.blender_core.hair_catalog import HAIR_CATALOG

def generate_catalog_image(output_path: str = "assets/ui/hair_catalog_grid.png"):
    cols = 6
    rows = (len(HAIR_CATALOG) + cols - 1) // cols
    cell_w, cell_h = 320, 390
    grid_w, grid_h = cols * cell_w + 40, rows * cell_h + 120

    canvas = Image.new('RGBA', (grid_w, grid_h), (18, 22, 28, 255))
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

    draw.text((30, 25), "OverTurbo - 3D Haar-Katalog & Archetypen", fill=(255, 255, 255, 255), font=font_title)
    draw.text((30, 70), "26 modulare 3D-Frisuren + Glatze | Schnelle Zuordnungs-IDs (short_1..6, mid_1..4, quiff_1..5, part_1..4, afro_1..3, dreads_1..3, long_1, bald)", fill=(160, 175, 195, 255), font=font_sub)

    cat_colors = {
        "short": (52, 152, 219),
        "mid": (46, 204, 113),
        "quiff": (243, 156, 18),
        "part": (155, 89, 182),
        "afro": (231, 76, 60),
        "dreads": (26, 188, 156),
        "bald": (149, 165, 166)
    }

    thumbs_dir = Path("assets/ui/hair_thumbs")

    for idx, entry in enumerate(HAIR_CATALOG):
        r = idx // cols
        c = idx % cols
        x = 20 + c * cell_w
        y = 110 + r * cell_h

        # Card container
        draw.rounded_rectangle((x + 6, y + 6, x + cell_w - 6, y + cell_h - 6), radius=12, fill=(28, 34, 44, 255), outline=(48, 58, 76, 255), width=1)

        # Hair thumbnail
        thumb_path = thumbs_dir / f"{entry['id']}.png"
        if thumb_path.exists():
            with Image.open(thumb_path) as thumb:
                thumb_resized = thumb.resize((260, 260), Image.Resampling.LANCZOS)
                canvas.alpha_composite(thumb_resized, (x + 30, y + 15))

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

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path, "PNG")
    print(f"[OK] Saved catalog grid: {output_path}")

if __name__ == "__main__":
    generate_catalog_image()
