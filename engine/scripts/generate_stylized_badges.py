"""
Procedural Stylized Badge (Pro-Crest) Generator for Overturbo.
Generates trademark-safe, high-res (512x512) 2D and 3D jersey crests
for all clubs based on geometric shape, club colors, heraldic partitions,
championship stars, and founding years.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_CLUBS_DIR = REPO_ROOT / "config" / "clubs"
OUTPUT_BADGES_DIR = REPO_ROOT / "assets" / "badges" / "stylized"
SHOWCASE_PATH = REPO_ROOT / "assets" / "badges" / "badge_showcase.png"

CLUB_HERITAGE: Dict[str, Dict[str, any]] = {
    "bayern_muenchen": {"shape": "circle", "code": "FCB", "year": "1900", "stars": 5, "pattern": "bavaria_diamonds", "trim": "#0066CC"},
    "bayer_leverkusen": {"shape": "shield", "code": "B04", "year": "1904", "stars": 1, "pattern": "center_band", "trim": "#E32219"},
    "borussia_dortmund": {"shape": "circle", "code": "BVB", "year": "1909", "stars": 2, "pattern": "solid", "trim": "#000000"},
    "borussia_moenchengladbach": {"shape": "diamond", "code": "BMG", "year": "1900", "stars": 2, "pattern": "center_band", "trim": "#008542"},
    "eintracht_frankfurt": {"shape": "shield", "code": "SGE", "year": "1899", "stars": 1, "pattern": "vertical_stripes", "trim": "#E1000F"},
    "elversberg": {"shape": "shield", "code": "SVE", "year": "1907", "stars": 0, "pattern": "vertical_stripes", "trim": "#000000"},
    "fc_augsburg": {"shape": "shield", "code": "FCA", "year": "1907", "stars": 0, "pattern": "sash", "trim": "#BA3733"},
    "germany": {"shape": "shield", "code": "GER", "year": "1900", "stars": 4, "pattern": "solid", "trim": "#FFCC00"},
    "hamburger_sv": {"shape": "diamond", "code": "HSV", "year": "1887", "stars": 1, "pattern": "diamond_inner", "trim": "#003399"},
    "heidenheim": {"shape": "shield", "code": "FCH", "year": "1846", "stars": 0, "pattern": "vertical_stripes", "trim": "#003B7B"},
    "holstein_kiel": {"shape": "shield", "code": "KSV", "year": "1900", "stars": 0, "pattern": "contrast_sleeves", "trim": "#004B93"},
    "koeln": {"shape": "circle", "code": "KOE", "year": "1948", "stars": 1, "pattern": "vertical_stripes", "trim": "#E30613"},
    "mainz_05": {"shape": "circle", "code": "M05", "year": "1905", "stars": 0, "pattern": "solid", "trim": "#FFFFFF"},
    "paderborn": {"shape": "shield", "code": "SCP", "year": "1907", "stars": 0, "pattern": "vertical_stripes", "trim": "#004B93"},
    "portugal": {"shape": "shield", "code": "POR", "year": "1914", "stars": 1, "pattern": "center_band", "trim": "#FFCC00"},
    "rb_leipzig": {"shape": "shield", "code": "RBL", "year": "2009", "stars": 0, "pattern": "contrast_sleeves", "trim": "#DD0741"},
    "referee": {"shape": "banner", "code": "REF", "year": "DFB", "stars": 0, "pattern": "solid", "trim": "#888888"},
    "sc_freiburg": {"shape": "shield", "code": "SCF", "year": "1904", "stars": 0, "pattern": "vertical_stripes", "trim": "#FFFFFF"},
    "schalke_04": {"shape": "circle", "code": "S04", "year": "1904", "stars": 0, "pattern": "solid", "trim": "#004D9D"},
    "st_pauli": {"shape": "circle", "code": "STP", "year": "1910", "stars": 0, "pattern": "vertical_stripes", "trim": "#5B3A29"},
    "tsg_hoffenheim": {"shape": "shield", "code": "TSG", "year": "1899", "stars": 0, "pattern": "sash", "trim": "#FFFFFF"},
    "union_berlin": {"shape": "banner", "code": "FCU", "year": "1966", "stars": 0, "pattern": "vertical_stripes", "trim": "#EB1923"},
    "vfb_stuttgart": {"shape": "shield", "code": "VFB", "year": "1893", "stars": 1, "pattern": "chest_ring", "trim": "#E30613"},
    "vfl_bochum": {"shape": "shield", "code": "BOC", "year": "1848", "stars": 0, "pattern": "sash", "trim": "#FFFFFF"},
    "vfl_wolfsburg": {"shape": "circle", "code": "WOB", "year": "1945", "stars": 1, "pattern": "center_band", "trim": "#4FA800"},
    "werder_bremen": {"shape": "diamond", "code": "SVW", "year": "1899", "stars": 1, "pattern": "diamond_inner", "trim": "#FFFFFF"},
}

# Alias for backwards compatibility with existing test imports
CLUB_DEFAULTS = CLUB_HERITAGE


def hex_to_rgb(hex_str: Optional[str], default: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    if not hex_str:
        return default
    s = str(hex_str).lstrip("#").strip()
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return default
    try:
        return tuple(int(s[i:i+2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def create_shape_mask(size: int, shape: str = "shield", pad: int = 120) -> Image.Image:
    S = size
    mask = Image.new("L", (S, S), 0)
    draw = ImageDraw.Draw(mask)

    if shape == "circle":
        draw.ellipse([pad, pad, S - pad, S - pad], fill=255)
    elif shape == "diamond":
        cx, cy = S / 2.0, S / 2.0
        pts = [(cx, pad), (S - pad, cy), (cx, S - pad), (pad, cy)]
        draw.polygon(pts, fill=255)
    elif shape == "banner":
        rad = int(S * 0.14)
        draw.rounded_rectangle([pad, pad + 100, S - pad, S - pad - 100], radius=rad, fill=255)
    else:  # shield
        cx = S / 2.0
        x0, x1 = pad, S - pad
        y0 = pad + 110
        y_waist = S * 0.58
        y_tip = S - pad

        pts = []
        steps = 24
        # Top gentle crest curve
        for i in range(steps + 1):
            t = i / steps
            x = x0 + t * (x1 - x0)
            dy = 45.0 * math.sin(t * math.pi)
            pts.append((x, y0 - dy))
        pts.append((x1, y_waist))

        # Right side bezier waist-to-tip
        for i in range(1, steps + 1):
            t = i / steps
            p0 = (x1, y_waist)
            p1 = (x1 * 0.94, y_tip * 0.85)
            p2 = (cx, y_tip)
            x = (1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
            y = (1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
            pts.append((x, y))

        # Left side bezier tip-to-waist
        for i in range(1, steps + 1):
            t = i / steps
            p0 = (cx, y_tip)
            p1 = (x0 + (x1 - x0) * 0.06, y_tip * 0.85)
            p2 = (x0, y_waist)
            x = (1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
            y = (1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
            pts.append((x, y))

        draw.polygon(pts, fill=255)

    return mask


def draw_star(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r_out: float,
    r_in: float,
    fill: Tuple[int, int, int, int] = (255, 215, 0, 255),
    outline: Tuple[int, int, int, int] = (160, 110, 10, 255),
    width: int = 4
) -> None:
    """Draws a 5-pointed geometric math star with soft drop shadow."""
    pts = []
    for i in range(10):
        angle = -math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))

    # Drop shadow
    s_pts = [(x + 4, y + 6) for x, y in pts]
    draw.polygon(s_pts, fill=(0, 0, 0, 160))
    draw.polygon(pts, fill=fill, outline=outline, width=width)


def render_stylized_crest(
    shape: str,
    primary_rgb: Tuple[int, int, int],
    secondary_rgb: Tuple[int, int, int],
    trim_rgb: Tuple[int, int, int],
    code: str,
    pattern: str = "solid",
    year: str = "",
    stars: int = 0,
    club_id: str = "",
    out_size: int = 512
) -> Image.Image:
    """
    Renders an authentic, luxury heraldic crest (Pro-Crest) using 4x supersampling (2048x2048)
    with multi-bevel 3D metallic rims, woven mesh fabric texture, heraldic partitions,
    Meistersterne, founding ribbon, and lens gloss highlight.
    """
    S = 2048
    p_rgb = primary_rgb
    s_rgb = secondary_rgb
    t_rgb = trim_rgb

    # 1. Bevel & Inset Masks
    m_outer = create_shape_mask(S, shape=shape, pad=80)
    m_bevel_light = create_shape_mask(S, shape=shape, pad=100)
    m_bevel_dark = create_shape_mask(S, shape=shape, pad=130)
    m_inner_gold = create_shape_mask(S, shape=shape, pad=160)
    m_inner_gap = create_shape_mask(S, shape=shape, pad=195)
    m_field = create_shape_mask(S, shape=shape, pad=225)

    badge = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    # Metallic Rim Palette Selection
    is_gold = any(c in str(trim_rgb) for c in ("#FF", "#FE", "#FD", "#FA", "#E5B", "#F59")) or stars >= 2 or (trim_rgb[0] > 210 and trim_rgb[1] > 180 and trim_rgb[2] < 60)
    if is_gold:
        rim_light = (255, 235, 120)
        rim_dark = (140, 95, 15)
        accent_rim = (255, 215, 0)
    else:
        rim_light = (250, 252, 255)
        rim_dark = (30, 34, 44)
        accent_rim = tuple(int(0.6 * t_rgb[i] + 0.4 * 220) for i in range(3))

    # Layer 1: Outer dark containment rim
    badge.paste(Image.new("RGBA", (S, S), (*rim_dark, 255)), (0, 0), m_outer)

    # Layer 2: Beveled metallic brushed gradient
    bevel_img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    b_draw = ImageDraw.Draw(bevel_img)
    for y in range(S):
        factor = y / S
        r = int(rim_light[0] * (1 - factor) + rim_dark[0] * factor)
        g = int(rim_light[1] * (1 - factor) + rim_dark[1] * factor)
        b = int(rim_light[2] * (1 - factor) + rim_dark[2] * factor)
        b_draw.line([(0, y), (S, y)], fill=(r, g, b, 255))
    badge.paste(bevel_img, (0, 0), m_bevel_light)

    # Layer 3: Inset shadow groove
    badge.paste(Image.new("RGBA", (S, S), (15, 18, 24, 255)), (0, 0), m_bevel_dark)
    # Layer 4: Inner accent pinstripe
    badge.paste(Image.new("RGBA", (S, S), (*accent_rim, 255)), (0, 0), m_inner_gold)
    # Layer 5: Deep inset containment
    badge.paste(Image.new("RGBA", (S, S), (10, 12, 16, 255)), (0, 0), m_inner_gap)

    # ── 2. Field Background & Heraldic Partitions ─────────────────────────────
    field = Image.new("RGBA", (S, S), (*p_rgb, 255))
    f_draw = ImageDraw.Draw(field)
    cx, cy = S / 2.0, S / 2.0

    # Woven textile mesh texture
    weave = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    w_draw = ImageDraw.Draw(weave)
    step = 16
    for i in range(-S, S * 2, step):
        w_draw.line([(i, 0), (i + S, S)], fill=(255, 255, 255, 10), width=3)
        w_draw.line([(i, S), (i + S, 0)], fill=(0, 0, 0, 14), width=3)
    field.paste(weave, (0, 0), weave)

    # Heraldic Patterns
    if pattern == "chest_ring":
        ry0, ry1 = int(S * 0.42), int(S * 0.60)
        f_draw.rectangle([0, ry0, S, ry1], fill=(*s_rgb, 255))
        f_draw.rectangle([0, ry0 - 24, S, ry0], fill=(*t_rgb, 255))
        f_draw.rectangle([0, ry1, S, ry1 + 24], fill=(*t_rgb, 255))
        f_draw.line([(0, ry0 - 24), (S, ry0 - 24)], fill=(255, 255, 255, 140), width=6)
        f_draw.line([(0, ry1 + 24), (S, ry1 + 24)], fill=(0, 0, 0, 100), width=6)
    elif pattern == "vertical_stripes":
        sw = int(S * 0.11)
        for i in range(-6, 7):
            if i % 2 == 0:
                sx = int(cx + i * sw - sw / 2.0)
                f_draw.rectangle([sx, 0, sx + sw, S], fill=(*s_rgb, 255))
                f_draw.line([(sx + sw // 2, 0), (sx + sw // 2, S)], fill=(*t_rgb, 140), width=10)
    elif pattern == "center_band":
        bw = int(S * 0.36)
        f_draw.rectangle([cx - bw // 2, 0, cx + bw // 2, S], fill=(*s_rgb, 255))
        f_draw.rectangle([cx - bw // 2 - 28, 0, cx - bw // 2, S], fill=(*t_rgb, 255))
        f_draw.rectangle([cx + bw // 2, 0, cx + bw // 2 + 28, S], fill=(*t_rgb, 255))
        f_draw.line([(cx - bw // 2 - 28, 0), (cx - bw // 2 - 28, S)], fill=(255, 255, 255, 140), width=6)
        f_draw.line([(cx + bw // 2 + 28, 0), (cx + bw // 2 + 28, S)], fill=(0, 0, 0, 100), width=6)
    elif pattern == "sash":
        sash_pts = [(S * 0.72, 0), (S * 1.02, 0), (S * 0.28, S), (-S * 0.02, S)]
        f_draw.polygon(sash_pts, fill=(*s_rgb, 255))
        f_draw.line([(S * 0.72, 0), (-S * 0.02, S)], fill=(*t_rgb, 255), width=28)
        f_draw.line([(S * 1.02, 0), (S * 0.28, S)], fill=(*t_rgb, 255), width=28)
    elif pattern in ("diamond_inner", "diamond"):
        d1 = [(cx, 360), (S - 360, cy), (cx, S - 360), (360, cy)]
        f_draw.polygon(d1, outline=(*s_rgb, 255), width=56)
        d2 = [(cx, 440), (S - 440, cy), (cx, S - 440), (440, cy)]
        f_draw.polygon(d2, outline=(*t_rgb, 255), width=20)
    elif pattern == "bavaria_diamonds" or club_id == "bayern_muenchen":
        bavaria_disc = Image.new("L", (S, S), 0)
        bd_draw = ImageDraw.Draw(bavaria_disc)
        bd_draw.ellipse([cx - 450, cy - 450, cx + 450, cy + 450], fill=255)
        bav_pat = Image.new("RGBA", (S, S), (0, 102, 204, 255))
        bp_draw = ImageDraw.Draw(bav_pat)
        r_sz = 140
        for rx in range(-S, S * 2, r_sz * 2):
            for ry in range(-S, S * 2, r_sz):
                off = r_sz if (ry // r_sz) % 2 else 0
                r_pts = [
                    (rx + off, ry),
                    (rx + off + r_sz, ry + r_sz / 2),
                    (rx + off, ry + r_sz),
                    (rx + off - r_sz, ry + r_sz / 2)
                ]
                bp_draw.polygon(r_pts, fill=(255, 255, 255, 255))
        field.paste(bav_pat, (0, 0), bavaria_disc)
        f_draw.ellipse([cx - 450, cy - 450, cx + 450, cy + 450], outline=(255, 255, 255, 255), width=32)
        f_draw.ellipse([cx - 470, cy - 470, cx + 470, cy + 470], outline=(20, 24, 30, 255), width=14)
    elif pattern == "contrast_sleeves":
        f_draw.ellipse([int(S * 0.08), int(S * 0.04), int(S * 0.92), int(S * 0.52)], fill=(*s_rgb, 255))
        f_draw.ellipse([int(S * 0.08), int(S * 0.04), int(S * 0.92), int(S * 0.52)], outline=(*t_rgb, 255), width=18)

    # Top Header Banner
    if shape in ("shield", "banner"):
        h_y0, h_y1 = int(S * 0.12), int(S * 0.28)
        f_draw.rectangle([0, h_y0, S, h_y1], fill=(18, 22, 30, 245))
        f_draw.line([(0, h_y1), (S, h_y1)], fill=(*t_rgb, 255), width=18)
        f_draw.line([(0, h_y1 + 18), (S, h_y1 + 18)], fill=(0, 0, 0, 140), width=6)
    elif shape == "circle":
        f_draw.ellipse([cx - 720, cy - 720, cx + 720, cy + 720], outline=(20, 24, 32, 230), width=120)
        f_draw.ellipse([cx - 660, cy - 660, cx + 660, cy + 660], outline=(*t_rgb, 255), width=16)

    badge.paste(field, (0, 0), m_field)

    # ── 3. Typography & Embellishments ────────────────────────────────────────
    font_path = "C:/Windows/Fonts/bahnschrift.ttf"
    if not os.path.exists(font_path):
        font_path = "C:/Windows/Fonts/arialbd.ttf"

    try:
        f_code = ImageFont.truetype(font_path, 340 if len(code) <= 3 else 270)
        f_year = ImageFont.truetype(font_path, 95)
    except Exception:
        f_code = f_year = ImageFont.load_default()

    draw = ImageDraw.Draw(badge)
    header_cy = int(S * 0.20) if shape in ("shield", "banner") else int(S * 0.22)

    # Draw Geometric Golden Stars
    if stars == 1:
        draw_star(draw, cx, header_cy, 60, 26)
    elif stars == 2:
        draw_star(draw, cx - 80, header_cy, 52, 23)
        draw_star(draw, cx + 80, header_cy, 52, 23)
    elif stars == 4:
        for sx in [-135, -45, 45, 135]:
            draw_star(draw, cx + sx, header_cy, 42, 19)
    elif stars >= 5:
        # Arc of 5 stars
        for sx, sy in [(-170, 15), (-85, 0), (0, -8), (85, 0), (170, 15)]:
            draw_star(draw, cx + sx, header_cy + sy, 40, 18)
    elif year and shape in ("shield", "banner"):
        year_str = f"EST. {year}" if year != "DFB" else "DFB"
        draw.text((cx, header_cy + 4), year_str, font=f_year, anchor="mm", fill=(0, 0, 0, 180))
        draw.text((cx, header_cy), year_str, font=f_year, anchor="mm", fill=(245, 248, 255, 255), stroke_width=3, stroke_fill=(20, 20, 20, 200))

    # Monogram Code
    code_cy = int(S * 0.54) if (stars > 0 or year) else int(S * 0.50)
    lum = 0.299 * p_rgb[0] + 0.587 * p_rgb[1] + 0.114 * p_rgb[2]
    main_txt_col = (255, 255, 255, 255) if (lum < 165 or pattern != "solid") else (18, 22, 30, 255)
    shadow_col = (10, 12, 18, 240) if main_txt_col[0] > 180 else (255, 255, 255, 200)

    draw.text((cx + 8, code_cy + 12), code, font=f_code, anchor="mm",
              fill=(0, 0, 0, 180), stroke_width=30, stroke_fill=(0, 0, 0, 180))
    draw.text((cx, code_cy), code, font=f_code, anchor="mm",
              fill=main_txt_col, stroke_width=24, stroke_fill=shadow_col)
    draw.text((cx, code_cy), code, font=f_code, anchor="mm", fill=main_txt_col)

    # Bottom Founding Year for Shields with Stars
    if year and shape == "shield" and stars > 0:
        bot_y = int(S * 0.82)
        draw.rounded_rectangle([cx - 240, bot_y - 45, cx + 240, bot_y + 45], radius=16,
                               fill=(18, 22, 30, 240), outline=(*t_rgb, 255), width=8)
        draw.text((cx, bot_y), str(year), font=f_year, anchor="mm", fill=(255, 255, 255, 255))
    elif year and shape == "circle":
        bot_y = int(S * 0.82)
        draw.text((cx, bot_y), str(year), font=f_year, anchor="mm", fill=(255, 255, 255, 230), stroke_width=4, stroke_fill=(0, 0, 0, 200))

    # ── 4. Lens Gloss Composite ───────────────────────────────────────────────
    gloss = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    g_draw = ImageDraw.Draw(gloss)
    g_draw.ellipse([-S * 0.35, -S * 0.65, S * 1.35, S * 0.62], fill=(255, 255, 255, 48))

    gloss_masked = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gloss_masked.paste(gloss, (0, 0), m_field)
    badge = Image.alpha_composite(badge, gloss_masked)

    return badge.resize((out_size, out_size), Image.Resampling.LANCZOS)


def generate_badge_for_club(club_id: str, out_dir: Path = OUTPUT_BADGES_DIR) -> Path:
    """
    Generates a stylized luxury badge PNG for the specified club_id.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    club_file = CONFIG_CLUBS_DIR / f"{club_id}.json"

    club_data = {}
    if club_file.exists():
        with open(club_file, "r", encoding="utf-8") as f:
            club_data = json.load(f)

    defaults = CLUB_HERITAGE.get(club_id, {
        "shape": "shield",
        "code": club_id[:3].upper(),
        "year": "",
        "stars": 0,
        "pattern": "solid",
        "trim": "#FFFFFF"
    })

    shape = club_data.get("badge_shape") or defaults.get("shape", "shield")
    code = club_data.get("badge_code") or defaults.get("code", club_id[:3].upper())
    year = str(club_data.get("founding_year") or defaults.get("year", ""))
    stars = int(club_data.get("stars") if club_data.get("stars") is not None else defaults.get("stars", 0))

    home_kit = (club_data.get("kits") or {}).get("home", {})
    primary_hex = home_kit.get("shirt") or "#222222"
    sec_hex = home_kit.get("shirt_secondary") or home_kit.get("trim_color") or "#FFFFFF"
    trim_hex = club_data.get("badge_trim") or defaults.get("trim") or home_kit.get("trim_color") or sec_hex
    pattern = defaults.get("pattern") or home_kit.get("shirt_pattern") or "solid"

    p_rgb = hex_to_rgb(primary_hex, (40, 40, 40))
    s_rgb = hex_to_rgb(sec_hex, (240, 240, 240))
    t_rgb = hex_to_rgb(trim_hex, (200, 200, 200))

    img = render_stylized_crest(
        shape=shape,
        primary_rgb=p_rgb,
        secondary_rgb=s_rgb,
        trim_rgb=t_rgb,
        code=code,
        pattern=pattern,
        year=year,
        stars=stars,
        club_id=club_id,
        out_size=512
    )

    target_path = out_dir / f"{club_id}.png"
    img.save(target_path, "PNG")
    return target_path


def generate_all_badges(out_dir: Path = OUTPUT_BADGES_DIR, showcase_file: Optional[Path] = None) -> List[Path]:
    """
    Generates stylized luxury badges for all clubs found in config/clubs/*.json
    and automatically builds the showcase sheet.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    for f in sorted(CONFIG_CLUBS_DIR.glob("*.json")):
        cid = f.stem
        p = generate_badge_for_club(cid, out_dir=out_dir)
        generated.append(p)
        print(f"  [OK] Generated luxury stylized badge: {cid} -> {p.name}")

    # Keep showcase sheet in sync (isolated under out_dir.parent when custom out_dir is passed)
    target_showcase = showcase_file if showcase_file is not None else (
        SHOWCASE_PATH if out_dir.resolve() == OUTPUT_BADGES_DIR.resolve() else out_dir.parent / "badge_showcase.png"
    )
    build_showcase_sheet(badges_dir=out_dir, out_file=target_showcase)

    return generated


def build_showcase_sheet(badges_dir: Path = OUTPUT_BADGES_DIR, out_file: Path = SHOWCASE_PATH) -> Path:
    """
    Assembles a broadcast-grade 4K overview grid of all stylized badges with heritage metadata.
    """
    out_file.parent.mkdir(parents=True, exist_ok=True)

    club_files = sorted(CONFIG_CLUBS_DIR.glob("*.json"))
    clubs = [f.stem for f in club_files if f.stem != "referee"]

    cols = 6
    rows = math.ceil(len(clubs) / cols)

    cell_w = 400
    cell_h = 440
    pad_x = 80
    pad_top = 220
    pad_bottom = 80

    grid_w = pad_x * 2 + cols * cell_w
    grid_h = pad_top + pad_bottom + rows * cell_h

    canvas = Image.new("RGBA", (grid_w, grid_h), (11, 14, 20, 255))
    draw = ImageDraw.Draw(canvas)

    font_path = "C:/Windows/Fonts/bahnschrift.ttf"
    if not os.path.exists(font_path):
        font_path = "C:/Windows/Fonts/segoeuib.ttf"

    try:
        f_title = ImageFont.truetype(font_path, 54)
        f_sub = ImageFont.truetype(font_path, 28)
        f_name = ImageFont.truetype(font_path, 24)
        f_code = ImageFont.truetype(font_path, 20)
    except Exception:
        f_title = f_sub = f_name = f_code = ImageFont.load_default()

    # Header Banner
    draw.text((grid_w / 2, 70), "OVERTURBO  •  LUXUS BUNDESLIGA PRO-CRESTS (18 CLUBS)", font=f_title, anchor="mm", fill=(255, 255, 255, 255))
    draw.text((grid_w / 2, 130), "Rechtssichere Luxus-Wappen der 18 Bundesligisten mit 3D-Metallrahmen, Meistersternen & Gründungsjahren", font=f_sub, anchor="mm", fill=(156, 163, 175, 255))
    draw.line([(pad_x, 175), (grid_w - pad_x, 175)], fill=(255, 255, 255, 40), width=2)

    badge_render_sz = 260

    for idx, cid in enumerate(clubs):
        r = idx // cols
        c = idx % cols

        cx = pad_x + c * cell_w + cell_w // 2
        cy = pad_top + r * cell_h + 150

        b_path = badges_dir / f"{cid}.png"
        if not b_path.exists():
            b_path = generate_badge_for_club(cid, out_dir=badges_dir)

        with Image.open(b_path) as bim:
            scaled_b = bim.resize((badge_render_sz, badge_render_sz), Image.Resampling.LANCZOS)

        # Card container
        card_x0 = cx - cell_w // 2 + 15
        card_y0 = pad_top + r * cell_h + 10
        card_x1 = cx + cell_w // 2 - 15
        card_y1 = card_y0 + cell_h - 20
        draw.rounded_rectangle([card_x0, card_y0, card_x1, card_y1], radius=16,
                               fill=(18, 23, 33, 200), outline=(255, 255, 255, 25), width=1)

        # Paste badge
        canvas.paste(scaled_b, (cx - badge_render_sz // 2, cy - badge_render_sz // 2), scaled_b)

        # Metadata
        c_file = CONFIG_CLUBS_DIR / f"{cid}.json"
        display_name = cid.replace("_", " ").title()
        if c_file.exists():
            try:
                with open(c_file, "r", encoding="utf-8") as f:
                    cdata = json.load(f)
                    display_name = cdata.get("display_name", display_name)
            except Exception:
                pass

        def_info = CLUB_HERITAGE.get(cid, {})
        code = def_info.get("code", "")
        shape = def_info.get("shape", "")
        year = def_info.get("year", "")
        stars = def_info.get("stars", 0)
        star_str = f" ★x{stars}" if stars > 0 else ""

        draw.text((cx, cy + badge_render_sz // 2 + 24), display_name, font=f_name, anchor="mm", fill=(255, 255, 255, 255))
        draw.text((cx, cy + badge_render_sz // 2 + 54), f"[{code}] • {shape.upper()} • {year}{star_str}", font=f_code, anchor="mm", fill=(250, 204, 21, 230))

    canvas.save(out_file, "PNG")
    print(f"Showcase sheet saved: {out_file}")
    return out_file


def main():
    parser = argparse.ArgumentParser(description="Generate luxury stylized badges for clubs")
    parser.add_argument("--club", type=str, help="Specific club to generate")
    parser.add_argument("--showcase", action="store_true", help="Build showcase image")
    args = parser.parse_args()

    if args.club:
        p = generate_badge_for_club(args.club)
        print(f"Generated luxury badge for {args.club}: {p}")
    else:
        generate_all_badges()

    if args.showcase or not args.club:
        build_showcase_sheet()


if __name__ == "__main__":
    main()
