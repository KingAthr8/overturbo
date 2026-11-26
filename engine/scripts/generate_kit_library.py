"""
Overturbo – Bundesliga Kit & Crest Library Generator.
Generates comprehensive visual overviews for club kits (Home, Away, GK)
and crests (stylized Pro-Crest vs. official logos), both per-club
(assets/kits/<club_id>/_kit_overview.png) and as a league-wide master library.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIG_CLUBS_DIR = REPO_ROOT / "config" / "clubs"
BADGES_STYLIZED_DIR = REPO_ROOT / "assets" / "badges" / "stylized"
CLUBS_LOGO_DIR = REPO_ROOT / "assets" / "clubs" / "logo"
KITS_OUTPUT_DIR = REPO_ROOT / "assets" / "kits"
MASTER_SHOWCASE_PATH = KITS_OUTPUT_DIR / "_bundesliga_kit_library.png"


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


def render_full_kit_graphic(
    kit_data: Dict[str, Any],
    badge_img: Optional[Image.Image] = None,
    size: Tuple[int, int] = (240, 360)
) -> Image.Image:
    """
    Renders an authentic 2D vector-grade football kit graphic (Shirt, Shorts, Socks)
    with pattern support (chest_ring, vertical_stripes, hoops, contrast_sleeves, sash, center_band, solid).
    """
    scale = 4
    W, H = size[0] * scale, size[1] * scale
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    shirt_hex = kit_data.get("shirt", "#FFFFFF")
    sec_hex = kit_data.get("shirt_secondary", kit_data.get("trim_color", "#E30613"))
    trim_hex = kit_data.get("trim_color", sec_hex)
    pattern = kit_data.get("shirt_pattern", "solid")

    shorts_hex = kit_data.get("shorts", shirt_hex)
    shorts_trim_hex = kit_data.get("shorts_trim", trim_hex)

    socks_hex = kit_data.get("socks", shirt_hex)
    socks_trim_hex = kit_data.get("socks_trim", trim_hex)

    p_col = (*hex_to_rgb(shirt_hex), 255)
    s_col = (*hex_to_rgb(sec_hex), 255)
    t_col = (*hex_to_rgb(trim_hex), 255)

    sh_col = (*hex_to_rgb(shorts_hex), 255)
    sh_trim_col = (*hex_to_rgb(shorts_trim_hex), 255)

    so_col = (*hex_to_rgb(socks_hex), 255)
    so_trim_col = (*hex_to_rgb(socks_trim_hex), 255)

    cx = W / 2.0

    # 1. SHIRT
    shirt_top = H * 0.05
    shirt_bot = H * 0.48
    torso_w = W * 0.54

    torso_pts = [
        (cx - torso_w / 2, shirt_top + H * 0.06),
        (cx + torso_w / 2, shirt_top + H * 0.06),
        (cx + torso_w * 0.48, shirt_bot),
        (cx - torso_w * 0.48, shirt_bot),
    ]

    sleeve_l = [
        (cx - torso_w / 2, shirt_top + H * 0.06),
        (cx - torso_w * 0.88, shirt_top + H * 0.22),
        (cx - torso_w * 0.68, shirt_top + H * 0.34),
        (cx - torso_w * 0.46, shirt_top + H * 0.22),
    ]
    sleeve_r = [
        (cx + torso_w / 2, shirt_top + H * 0.06),
        (cx + torso_w * 0.88, shirt_top + H * 0.22),
        (cx + torso_w * 0.68, shirt_top + H * 0.34),
        (cx + torso_w * 0.46, shirt_top + H * 0.22),
    ]

    slv_color = s_col if pattern == "contrast_sleeves" else p_col
    draw.polygon(sleeve_l, fill=slv_color)
    draw.polygon(sleeve_r, fill=slv_color)

    # Captain's Armband (on player's left arm = sleeve_r in frontal view)
    armband_hex = kit_data.get("captain_armband")
    if armband_hex:
        ab_col = (*hex_to_rgb(armband_hex), 255)
        u0, u1 = 0.32, 0.58
        armband_pts = [
            (cx + torso_w * (0.50 + 0.38 * u0), shirt_top + H * (0.06 + 0.16 * u0)),
            (cx + torso_w * (0.50 + 0.38 * u1), shirt_top + H * (0.06 + 0.16 * u1)),
            (cx + torso_w * (0.46 + 0.22 * u1), shirt_top + H * (0.22 + 0.12 * u1)),
            (cx + torso_w * (0.46 + 0.22 * u0), shirt_top + H * (0.22 + 0.12 * u0)),
        ]
        draw.polygon(armband_pts, fill=ab_col)
        draw.line([armband_pts[0], armband_pts[3]], fill=(0, 0, 0, 90), width=4)
        draw.line([armband_pts[1], armband_pts[2]], fill=(0, 0, 0, 90), width=4)

    cuff_l = [
        (cx - torso_w * 0.88, shirt_top + H * 0.22),
        (cx - torso_w * 0.68, shirt_top + H * 0.34),
        (cx - torso_w * 0.64, shirt_top + H * 0.31),
        (cx - torso_w * 0.84, shirt_top + H * 0.19),
    ]
    cuff_r = [
        (cx + torso_w * 0.88, shirt_top + H * 0.22),
        (cx + torso_w * 0.68, shirt_top + H * 0.34),
        (cx + torso_w * 0.64, shirt_top + H * 0.31),
        (cx + torso_w * 0.84, shirt_top + H * 0.19),
    ]
    draw.polygon(cuff_l, fill=t_col)
    draw.polygon(cuff_r, fill=t_col)

    torso_mask = Image.new("L", (W, H), 0)
    tm_draw = ImageDraw.Draw(torso_mask)
    tm_draw.polygon(torso_pts, fill=255)

    torso_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    tl_draw = ImageDraw.Draw(torso_layer)
    tl_draw.polygon(torso_pts, fill=p_col)

    if pattern == "chest_ring":
        ry0 = shirt_top + (shirt_bot - shirt_top) * 0.44
        ry1 = shirt_top + (shirt_bot - shirt_top) * 0.64
        tl_draw.rectangle([0, ry0, W, ry1], fill=s_col)
        tl_draw.rectangle([0, ry0 - 12, W, ry0], fill=t_col)
        tl_draw.rectangle([0, ry1, W, ry1 + 12], fill=t_col)
    elif pattern == "vertical_stripes":
        sw = int(torso_w * 0.16)
        for i in range(-5, 6):
            if i % 2 == 0:
                sx = int(cx + i * sw - sw / 2)
                tl_draw.rectangle([sx, 0, sx + sw, H], fill=s_col)
    elif pattern == "hoops":
        hw = int((shirt_bot - shirt_top) * 0.14)
        for y in range(int(shirt_top), int(shirt_bot), hw * 2):
            tl_draw.rectangle([0, y, W, y + hw], fill=s_col)
    elif pattern == "center_band":
        bw = int(torso_w * 0.40)
        tl_draw.rectangle([cx - bw / 2, 0, cx + bw / 2, H], fill=s_col)
        tl_draw.rectangle([cx - bw / 2 - 12, 0, cx - bw / 2, H], fill=t_col)
        tl_draw.rectangle([cx + bw / 2, 0, cx + bw / 2 + 12, H], fill=t_col)
    elif pattern == "sash":
        sash_pts = [
            (cx + torso_w * 0.5, shirt_top),
            (cx + torso_w * 0.1, shirt_top),
            (cx - torso_w * 0.5, shirt_bot),
            (cx - torso_w * 0.1, shirt_bot),
        ]
        tl_draw.polygon(sash_pts, fill=s_col)
        tl_draw.line([(cx + torso_w * 0.5, shirt_top), (cx - torso_w * 0.1, shirt_bot)], fill=t_col, width=12)
        tl_draw.line([(cx + torso_w * 0.1, shirt_top), (cx - torso_w * 0.5, shirt_bot)], fill=t_col, width=12)

    canvas.paste(torso_layer, (0, 0), torso_mask)

    # Collar
    collar_pts = [
        (cx - torso_w * 0.22, shirt_top + H * 0.06),
        (cx + torso_w * 0.22, shirt_top + H * 0.06),
        (cx, shirt_top + H * 0.14),
    ]
    draw.polygon(collar_pts, fill=t_col)
    inner_neck = [
        (cx - torso_w * 0.16, shirt_top + H * 0.05),
        (cx + torso_w * 0.16, shirt_top + H * 0.05),
        (cx, shirt_top + H * 0.11),
    ]
    draw.polygon(inner_neck, fill=(24, 28, 36, 255))

    # Badge on chest
    if badge_img:
        b_sz = int(torso_w * 0.22)
        b_x = int(cx - torso_w * 0.32)
        b_y = int(shirt_top + H * 0.16)
        scaled_b = badge_img.resize((b_sz, b_sz), Image.Resampling.LANCZOS)
        canvas.paste(scaled_b, (b_x, b_y), scaled_b)

    # 2. SHORTS
    shorts_top = shirt_bot + H * 0.02
    shorts_bot = shorts_top + H * 0.22
    shorts_w = torso_w * 0.94
    crotch_y = shorts_bot - H * 0.08

    shorts_pts = [
        (cx - shorts_w / 2, shorts_top),
        (cx + shorts_w / 2, shorts_top),
        (cx + shorts_w * 0.54, shorts_bot),
        (cx + 8, shorts_bot),
        (cx, crotch_y),
        (cx - 8, shorts_bot),
        (cx - shorts_w * 0.54, shorts_bot),
    ]
    draw.polygon(shorts_pts, fill=sh_col)

    stripe_w = int(shorts_w * 0.07)
    draw.polygon([
        (cx - shorts_w / 2, shorts_top),
        (cx - shorts_w / 2 + stripe_w, shorts_top),
        (cx - shorts_w * 0.54 + stripe_w, shorts_bot),
        (cx - shorts_w * 0.54, shorts_bot),
    ], fill=sh_trim_col)
    draw.polygon([
        (cx + shorts_w / 2, shorts_top),
        (cx + shorts_w / 2 - stripe_w, shorts_top),
        (cx + shorts_w * 0.54 - stripe_w, shorts_bot),
        (cx + shorts_w * 0.54, shorts_bot),
    ], fill=sh_trim_col)

    # 3. SOCKS
    socks_top = shorts_bot + H * 0.04
    socks_bot = H * 0.95
    sock_w = torso_w * 0.22
    gap = torso_w * 0.24

    sock_l = [
        (cx - gap / 2 - sock_w, socks_top),
        (cx - gap / 2, socks_top),
        (cx - gap / 2, socks_bot),
        (cx - gap / 2 - sock_w, socks_bot),
    ]
    sock_r = [
        (cx + gap / 2, socks_top),
        (cx + gap / 2 + sock_w, socks_top),
        (cx + gap / 2 + sock_w, socks_bot),
        (cx + gap / 2, socks_bot),
    ]

    draw.rounded_rectangle([sock_l[0][0], sock_l[0][1], sock_l[1][0], sock_l[2][1]], radius=12, fill=so_col)
    draw.rounded_rectangle([sock_r[0][0], sock_r[0][1], sock_r[1][0], sock_r[2][1]], radius=12, fill=so_col)

    cuff_h = H * 0.03
    draw.rounded_rectangle([sock_l[0][0], sock_l[0][1], sock_l[1][0], sock_l[0][1] + cuff_h], radius=6, fill=so_trim_col)
    draw.rounded_rectangle([sock_r[0][0], sock_r[0][1], sock_r[1][0], sock_r[0][1] + cuff_h], radius=6, fill=so_trim_col)

    shoe_l = [
        (sock_l[0][0] - 8, socks_bot - 4),
        (sock_l[1][0] + 8, socks_bot - 4),
        (sock_l[1][0] + 12, socks_bot + 16),
        (sock_l[0][0] - 14, socks_bot + 16),
    ]
    shoe_r = [
        (sock_r[0][0] - 8, socks_bot - 4),
        (sock_r[1][0] + 8, socks_bot - 4),
        (sock_r[1][0] + 14, socks_bot + 16),
        (sock_r[0][0] - 12, socks_bot + 16),
    ]
    draw.rounded_rectangle([shoe_l[0][0], shoe_l[0][1], shoe_l[1][0], shoe_l[2][1]], radius=6, fill=(18, 20, 24, 255))
    draw.rounded_rectangle([shoe_r[0][0], shoe_r[0][1], shoe_r[1][0], shoe_r[2][1]], radius=6, fill=(18, 20, 24, 255))

    return canvas.resize(size, Image.Resampling.LANCZOS)


def generate_club_kit_overview(club_id: str, out_path: Optional[Path] = None) -> Optional[Path]:
    """
    Generates a high-res (1920x1080) visual summary card for a single club's
    crests (stylized vs. official) and kits (Home, Away, GK).
    """
    club_json = CONFIG_CLUBS_DIR / f"{club_id}.json"
    if not club_json.exists():
        print(f"[WARN] Club config {club_id}.json not found!")
        return None

    with open(club_json, "r", encoding="utf-8") as f:
        club_data = json.load(f)

    dname = club_data.get("display_name", club_id.replace("_", " ").title())
    b_code = club_data.get("badge_code", club_id[:3].upper())
    b_shape = club_data.get("badge_shape", "shield").upper()
    stad_cols = club_data.get("stadium_colors", {})
    stad_p = stad_cols.get("primary", "#333333")
    stad_s = stad_cols.get("secondary", "#FFFFFF")

    kits = club_data.get("kits", {})
    home_kit = kits.get("home", {})
    away_kit = kits.get("away", {})
    gk_kit = kits.get("gk", {})

    stylized_path = BADGES_STYLIZED_DIR / f"{club_id}.png"
    stylized_img = Image.open(stylized_path).convert("RGBA") if stylized_path.exists() else None

    official_cand = [
        CLUBS_LOGO_DIR / f"{club_id}.png",
        CLUBS_LOGO_DIR / f"{club_id}.PNG",
        CLUBS_LOGO_DIR / f"fc_{club_id}.png",
        CLUBS_LOGO_DIR / f"fc_{club_id}.PNG",
    ]
    if club_id == "bayern_muenchen":
        official_cand.insert(0, CLUBS_LOGO_DIR / "fc_bayern.PNG")
    elif club_id == "schalke_04":
        official_cand.insert(0, CLUBS_LOGO_DIR / "fc_schalke.PNG")

    official_img = None
    for op in official_cand:
        if op.exists():
            try:
                official_img = Image.open(op).convert("RGBA")
                break
            except Exception:
                pass

    W, H = 1920, 1080
    canvas = Image.new("RGBA", (W, H), (14, 17, 24, 255))
    draw = ImageDraw.Draw(canvas)

    font_path = "C:/Windows/Fonts/bahnschrift.ttf"
    if not os.path.exists(font_path):
        font_path = "C:/Windows/Fonts/arialbd.ttf"

    try:
        f_title = ImageFont.truetype(font_path, 48)
        f_sub = ImageFont.truetype(font_path, 22)
        f_h2 = ImageFont.truetype(font_path, 26)
        f_bold = ImageFont.truetype(font_path, 20)
        f_sm = ImageFont.truetype(font_path, 16)
        f_code = ImageFont.truetype(font_path, 14)
    except Exception:
        f_title = f_sub = f_h2 = f_bold = f_sm = f_code = ImageFont.load_default()

    pad_x = 60
    draw.text((pad_x, 40), "OVERTURBO  •  KIT & CREST LIBRARY", font=f_sub, fill=(156, 163, 175, 255))
    draw.text((pad_x, 75), f"{dname.upper()}", font=f_title, fill=(255, 255, 255, 255))

    # Badge shape tag
    tag_str = f"[{b_code}]  •  {b_shape}"
    p_bbox = f_bold.getbbox(tag_str)
    tag_w = p_bbox[2] - p_bbox[0] + 32
    draw.rounded_rectangle([pad_x + 580, 80, pad_x + 580 + tag_w, 125], radius=8, fill=(30, 36, 48, 255), outline=(250, 204, 21, 200), width=1)
    draw.text((pad_x + 580 + tag_w / 2, 102), tag_str, font=f_bold, anchor="mm", fill=(250, 204, 21, 255))

    cap_id = club_data.get("captain") or (club_data.get("roster") or {}).get("captain")
    if cap_id:
        cap_tag = f"© KAPITÄN: {cap_id.upper()}"
        c_bbox = f_bold.getbbox(cap_tag)
        cap_w = c_bbox[2] - c_bbox[0] + 32
        cap_x = pad_x + 580 + tag_w + 16
        draw.rounded_rectangle([cap_x, 80, cap_x + cap_w, 125], radius=8, fill=(30, 36, 48, 255), outline=(34, 197, 94, 200), width=1)
        draw.text((cap_x + cap_w / 2, 102), cap_tag, font=f_bold, anchor="mm", fill=(34, 197, 94, 255))

    # Stadium color pills
    draw.text((W - pad_x - 280, 50), "STADION-FARBEN", font=f_sm, fill=(156, 163, 175, 255))
    draw.rounded_rectangle([W - pad_x - 280, 75, W - pad_x - 150, 115], radius=6, fill=stad_p, outline=(255, 255, 255, 40))
    draw.text((W - pad_x - 215, 95), stad_p, font=f_code, anchor="mm", fill=(255, 255, 255) if hex_to_rgb(stad_p)[0] < 150 else (20, 20, 20))
    draw.rounded_rectangle([W - pad_x - 140, 75, W - pad_x - 10, 115], radius=6, fill=stad_s, outline=(255, 255, 255, 40))
    draw.text((W - pad_x - 75, 95), stad_s, font=f_code, anchor="mm", fill=(255, 255, 255) if hex_to_rgb(stad_s)[0] < 150 else (20, 20, 20))

    draw.line([(pad_x, 150), (W - pad_x, 150)], fill=(255, 255, 255, 35), width=2)

    # Left: Badges
    badges_w = 440
    badges_y0 = 180
    badges_h = H - badges_y0 - 50
    draw.rounded_rectangle([pad_x, badges_y0, pad_x + badges_w, badges_y0 + badges_h], radius=14,
                           fill=(20, 25, 35, 220), outline=(255, 255, 255, 25), width=1)

    draw.text((pad_x + 25, badges_y0 + 25), "VEREINSWAPPEN", font=f_h2, fill=(255, 255, 255, 255))
    draw.text((pad_x + 25, badges_y0 + 58), "badge_mode: 'stylized' vs. 'official'", font=f_sm, fill=(156, 163, 175, 255))

    b1_y = badges_y0 + 95
    draw.rounded_rectangle([pad_x + 20, b1_y, pad_x + badges_w - 20, b1_y + 320], radius=10,
                           fill=(26, 32, 45, 255), outline=(250, 204, 21, 140), width=1)
    draw.text((pad_x + 35, b1_y + 15), "STILISIERTES PRO-CREST", font=f_bold, fill=(250, 204, 21, 255))
    draw.text((pad_x + 35, b1_y + 38), "Standard für 3D-Bake & B2B/Social Media", font=f_sm, fill=(200, 210, 225, 220))
    if stylized_img:
        s_sz = 210
        s_img = stylized_img.resize((s_sz, s_sz), Image.Resampling.LANCZOS)
        canvas.paste(s_img, (pad_x + (badges_w - s_sz) // 2, b1_y + 75), s_img)

    b2_y = b1_y + 340
    draw.rounded_rectangle([pad_x + 20, b2_y, pad_x + badges_w - 20, b2_y + 320], radius=10,
                           fill=(26, 32, 45, 255), outline=(255, 255, 255, 30), width=1)
    draw.text((pad_x + 35, b2_y + 15), "OFFIZIELLES ORIGINALWAPPEN", font=f_bold, fill=(255, 255, 255, 255))
    draw.text((pad_x + 35, b2_y + 38), "Laufzeit-Fallback via badge_mode='official'", font=f_sm, fill=(156, 163, 175, 220))
    if official_img:
        o_max = 210
        ratio = min(o_max / official_img.width, o_max / official_img.height)
        o_w, o_h = int(official_img.width * ratio), int(official_img.height * ratio)
        o_img = official_img.resize((o_w, o_h), Image.Resampling.LANCZOS)
        canvas.paste(o_img, (pad_x + (badges_w - o_w) // 2, b2_y + 75 + (o_max - o_h) // 2), o_img)
    else:
        draw.text((pad_x + badges_w // 2, b2_y + 160), "Offizielles Asset\nnicht hinterlegt", font=f_sm, anchor="mm", fill=(120, 130, 145, 255))

    # Right: 3 Kit Cards
    kits_x0 = pad_x + badges_w + 30
    kits_total_w = W - pad_x - kits_x0
    kit_card_w = (kits_total_w - 40) // 3
    kit_h = badges_h

    kit_cards_data = [
        ("HEIM-TRIKOT (HOME)", home_kit, (34, 197, 94, 255)),
        ("AUSWÄRTS (AWAY)", away_kit, (59, 130, 246, 255)),
        ("TORWART (GK)", gk_kit, (249, 115, 22, 255)),
    ]

    for idx, (k_title, k_data, accent_color) in enumerate(kit_cards_data):
        kx0 = kits_x0 + idx * (kit_card_w + 20)
        draw.rounded_rectangle([kx0, badges_y0, kx0 + kit_card_w, badges_y0 + kit_h], radius=14,
                               fill=(20, 25, 35, 220), outline=(255, 255, 255, 25), width=1)

        draw.rounded_rectangle([kx0 + 15, badges_y0 + 15, kx0 + kit_card_w - 15, badges_y0 + 65], radius=8,
                               fill=(28, 35, 48, 255))
        draw.text((kx0 + 30, badges_y0 + 40), k_title, font=f_bold, anchor="lm", fill=accent_color)

        # Dynamic pattern tag width
        pattern_name = k_data.get("shirt_pattern", "solid").upper()
        p_bbox = f_code.getbbox(pattern_name)
        pw = p_bbox[2] - p_bbox[0] + 24
        tag_x1 = kx0 + kit_card_w - 25
        tag_x0 = tag_x1 - pw
        draw.rounded_rectangle([tag_x0, badges_y0 + 24, tag_x1, badges_y0 + 56], radius=6,
                               fill=(15, 20, 28, 255), outline=accent_color, width=1)
        draw.text(((tag_x0 + tag_x1) / 2, badges_y0 + 40), pattern_name, font=f_code, anchor="mm", fill=accent_color)

        kit_gfx = render_full_kit_graphic(k_data, badge_img=stylized_img, size=(kit_card_w - 60, 430))
        canvas.paste(kit_gfx, (kx0 + 30, badges_y0 + 85), kit_gfx)

        spec_y = badges_y0 + 535
        draw.line([(kx0 + 20, spec_y), (kx0 + kit_card_w - 20, spec_y)], fill=(255, 255, 255, 25), width=1)

        specs = [
            ("Trikot (Shirt)", k_data.get("shirt", "-")),
            ("Muster (Sec)", k_data.get("shirt_secondary", "-")),
            ("Kragen (Trim)", k_data.get("trim_color", "-")),
            ("Hose (Shorts)", k_data.get("shorts", "-")),
            ("Stutzen (Socks)", k_data.get("socks", "-")),
            ("Kapitän-Binde", k_data.get("captain_armband", "-")),
            ("Nummern-Farbe", k_data.get("numbers_color", "-")),
        ]

        row_y = spec_y + 14
        for label, hex_v in specs:
            draw.text((kx0 + 25, row_y + 5), label, font=f_sm, fill=(156, 163, 175, 255))
            if str(hex_v).startswith("#"):
                draw.rounded_rectangle([kx0 + kit_card_w - 145, row_y, kx0 + kit_card_w - 120, row_y + 22], radius=4,
                                       fill=hex_v, outline=(255, 255, 255, 40))
                draw.text((kx0 + kit_card_w - 110, row_y + 5), hex_v, font=f_code, fill=(255, 255, 255, 255))
            else:
                draw.text((kx0 + kit_card_w - 145, row_y + 5), str(hex_v), font=f_code, fill=(255, 255, 255, 255))
            row_y += 30

        if k_data.get("ring_y"):
            draw.text((kx0 + 25, row_y + 12), f"ring_y: {k_data.get('ring_y')} • height: {k_data.get('ring_height')}", font=f_code, fill=(250, 204, 21, 230))
        elif k_data.get("stripe_scale"):
            draw.text((kx0 + 25, row_y + 12), f"stripe_scale: {k_data.get('stripe_scale')} • DFL-Patch: active", font=f_code, fill=(250, 204, 21, 230))
        elif k_data.get("back_number_patch"):
            draw.text((kx0 + 25, row_y + 12), "DFL-Rückennummer-Freifläche: aktiv", font=f_code, fill=(110, 200, 255, 230))

    if out_path is None:
        out_path = KITS_OUTPUT_DIR / club_id / "_kit_overview.png"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "PNG")
    print(f"  [OK] Saved club kit overview: {out_path.name}")
    return out_path


def generate_all_club_overviews() -> List[Path]:
    """
    Generates _kit_overview.png for each club in config/clubs/*.json
    saved under assets/kits/<club_id>/_kit_overview.png.
    """
    results = []
    club_files = sorted(CONFIG_CLUBS_DIR.glob("*.json"))
    for cf in club_files:
        cid = cf.stem
        out_p = KITS_OUTPUT_DIR / cid / "_kit_overview.png"
        res = generate_club_kit_overview(cid, out_path=out_p)
        if res:
            results.append(res)
    return results


def generate_master_kit_library(out_path: Optional[Path] = None) -> Path:
    """
    Generates a comprehensive master league poster (Showcase Board)
    displaying all 18 Bundesliga teams (and 2. Liga / Cup clubs)
    with their stylized Pro-Crests, Home Kits, Away Kits, and GK Kits.
    """
    if out_path is None:
        out_path = MASTER_SHOWCASE_PATH

    out_path.parent.mkdir(parents=True, exist_ok=True)

    club_files = sorted(CONFIG_CLUBS_DIR.glob("*.json"))
    # Filter out referee for the main league table, or include as last
    clubs = [cf.stem for cf in club_files if cf.stem != "referee"]

    cols = 6
    rows = math.ceil(len(clubs) / cols)

    card_w = 600
    card_h = 420
    pad_x = 80
    pad_top = 220
    pad_bottom = 80

    total_w = pad_x * 2 + cols * card_w
    total_h = pad_top + pad_bottom + rows * card_h

    canvas = Image.new("RGBA", (total_w, total_h), (11, 14, 20, 255))
    draw = ImageDraw.Draw(canvas)

    font_path = "C:/Windows/Fonts/bahnschrift.ttf"
    if not os.path.exists(font_path):
        font_path = "C:/Windows/Fonts/arialbd.ttf"

    try:
        f_super = ImageFont.truetype(font_path, 56)
        f_sub = ImageFont.truetype(font_path, 26)
        f_club = ImageFont.truetype(font_path, 24)
        f_tag = ImageFont.truetype(font_path, 16)
        f_lbl = ImageFont.truetype(font_path, 14)
    except Exception:
        f_super = f_sub = f_club = f_tag = f_lbl = ImageFont.load_default()

    # Header
    draw.text((total_w / 2, 75), "OVERTURBO  •  BUNDESLIGA KIT & CREST MASTER LIBRARY", font=f_super, anchor="mm", fill=(255, 255, 255, 255))
    draw.text((total_w / 2, 135), "Vollständige Übersicht aller Trikot-Variationen (Home, Away, GK) & Pro-Crests (18 Bundesliga-Clubs)", font=f_sub, anchor="mm", fill=(156, 163, 175, 255))
    draw.line([(pad_x, 180), (total_w - pad_x, 180)], fill=(255, 255, 255, 35), width=2)

    for idx, cid in enumerate(clubs):
        r = idx // cols
        c = idx % cols

        x0 = pad_x + c * card_w + 10
        y0 = pad_top + r * card_h + 10
        x1 = x0 + card_w - 20
        y1 = y0 + card_h - 20

        club_json = CONFIG_CLUBS_DIR / f"{cid}.json"
        cdata = {}
        if club_json.exists():
            with open(club_json, "r", encoding="utf-8") as f:
                cdata = json.load(f)

        dname = cdata.get("display_name", cid.replace("_", " ").title())
        b_code = cdata.get("badge_code", cid[:3].upper())
        b_shape = cdata.get("badge_shape", "shield").upper()
        kits = cdata.get("kits", {})
        home_k = kits.get("home", {})
        away_k = kits.get("away", {})
        gk_k = kits.get("gk", {})

        # Card container
        draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(18, 23, 33, 220), outline=(255, 255, 255, 25), width=1)

        # Club Header bar
        draw.rounded_rectangle([x0 + 12, y0 + 12, x1 - 12, y0 + 58], radius=8, fill=(26, 33, 46, 255))
        draw.text((x0 + 24, y0 + 35), dname.upper(), font=f_club, anchor="lm", fill=(255, 255, 255, 255))
        tag_str = f"[{b_code}] {b_shape}"
        draw.text((x1 - 24, y0 + 35), tag_str, font=f_tag, anchor="rm", fill=(250, 204, 21, 230))

        # Stylized Crest on the left
        stylized_p = BADGES_STYLIZED_DIR / f"{cid}.png"
        stylized_img = None
        if stylized_p.exists():
            stylized_img = Image.open(stylized_p).convert("RGBA")
            b_sz = 95
            b_mini = stylized_img.resize((b_sz, b_sz), Image.Resampling.LANCZOS)
            canvas.paste(b_mini, (x0 + 20, y0 + 75), b_mini)

        # Pattern Tag & Captain Info
        pat_name = home_k.get("shirt_pattern", "solid").upper()
        draw.text((x0 + 20 + 47, y0 + 185), pat_name, font=f_lbl, anchor="mm", fill=(110, 200, 255, 255))

        cap_id = cdata.get("captain") or (cdata.get("roster") or {}).get("captain") or ""
        if cap_id:
            cap_str = f"© {cap_id.title()}"
            draw.text((x0 + 20 + 47, y0 + 208), cap_str, font=f_lbl, anchor="mm", fill=(250, 204, 21, 255))
            ab_hex = home_k.get("captain_armband")
            if ab_hex:
                draw.rounded_rectangle([x0 + 20 + 47 - 22, y0 + 222, x0 + 20 + 47 + 22, y0 + 234], radius=3,
                                       fill=ab_hex, outline=(255, 255, 255, 40))

        # 3 Mini Kits: HOME, AWAY, GK
        kit_gfx_w = 120
        kit_gfx_h = 180

        kit_slots = [
            ("HOME", home_k, x0 + 140),
            ("AWAY", away_k, x0 + 285),
            ("GK", gk_k, x0 + 430),
        ]

        for k_lbl, k_data, k_x in kit_slots:
            if not k_data:
                continue
            # Mini Kit Container
            draw.rounded_rectangle([k_x, y0 + 70, k_x + kit_gfx_w + 10, y1 - 15], radius=8,
                                   fill=(24, 30, 42, 255), outline=(255, 255, 255, 18), width=1)
            draw.text((k_x + (kit_gfx_w + 10) / 2, y0 + 85), k_lbl, font=f_lbl, anchor="mm", fill=(200, 210, 225, 220))

            kit_img = render_full_kit_graphic(k_data, badge_img=stylized_img, size=(kit_gfx_w, kit_gfx_h))
            canvas.paste(kit_img, (k_x + 5, y0 + 100), kit_img)

            # Shirt hex dot
            s_hex = k_data.get("shirt")
            if s_hex and s_hex.startswith("#"):
                draw.ellipse([k_x + 20, y0 + 295, k_x + 36, y0 + 311], fill=s_hex, outline=(255, 255, 255, 40))
                draw.text((k_x + 44, y0 + 303), s_hex, font=f_lbl, anchor="lm", fill=(156, 163, 175, 255))

    canvas.save(out_path, "PNG")
    print(f"Master Kit Library saved: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Generate Kit & Crest Library Overviews")
    parser.add_argument("--club", type=str, help="Generate overview for a specific club")
    parser.add_argument("--all", action="store_true", help="Generate overviews for all clubs")
    parser.add_argument("--master", action="store_true", help="Generate the master league showcase board")
    args = parser.parse_args()

    if args.club:
        generate_club_kit_overview(args.club)
    elif args.master:
        generate_master_kit_library()
    else:
        # Default: generate all per-club overviews and the master library
        print("=== GENERATING PER-CLUB OVERVIEWS ===")
        generate_all_club_overviews()
        print("\n=== GENERATING MASTER BUNDESLIGA KIT LIBRARY ===")
        m = generate_master_kit_library()

        # Copy master showcase to artifact directory
        artifact_dir = Path("C:/Users/7uukkii/.gemini/antigravity/brain/fdd18dbe-a3f5-45ad-b1c3-699f96a63a00")
        if artifact_dir.is_dir():
            shutil.copy2(m, artifact_dir / "_bundesliga_kit_library.png")
            print(f"Copied master library to artifact dir: {artifact_dir / '_bundesliga_kit_library.png'}")


if __name__ == "__main__":
    main()
