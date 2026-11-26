#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine/scripts/generate_broadcast_ui_pack.py

Erzeugt das wiederverwendbare 3D Broadcast UI-Pack ("Bundesliga Creator Edition"):
1. assets/ui/broadcast_pack/scorebug/
   - base_loop/%04d.webp (90 Frames @ 30fps = 3.0s nahtloser Loop, 3D-Carbon-Kapsel mit wanderndem Specular Sweep)
   - wing_mask_left.png & wing_mask_right.png (Alpha-Masken fuer dynamische Vereinsfarben)
   - goal_flash/%04d.webp (45 Frames / 1.5s Tor-Impuls mit ausklappendem TOR!-Drawer)
2. assets/ui/broadcast_pack/lower_third/
   - base_seq/%04d.webp (105 Frames / 3.5s 3-Stufen-Bauchbinde: Mechanical Build-In, Hold & Specular, Build-Out)
   - accent_mask/%04d.webp (105 Frames synchrone Maske fuer dynamischen Vereinsfarben-Akzent)
"""

import math
import os
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UI_PACK_DIR = PROJECT_ROOT / "assets" / "ui" / "broadcast_pack"

SCOREBUG_DIR = UI_PACK_DIR / "scorebug"
LOWER_THIRD_DIR = UI_PACK_DIR / "lower_third"


def _create_carbon_tile(size: int = 8) -> Image.Image:
    """Erzeugt eine dezente 3D-Carbon-/Anthrazit-Kachel."""
    tile = Image.new("RGBA", (size, size), (20, 24, 31, 255))
    draw = ImageDraw.Draw(tile)
    half = size // 2
    # Diagonale Weave-Struktur
    draw.rectangle([0, 0, half - 1, half - 1], fill=(26, 32, 42, 255))
    draw.rectangle([half, half, size - 1, size - 1], fill=(26, 32, 42, 255))
    draw.rectangle([half, 0, size - 1, half - 1], fill=(16, 20, 26, 255))
    draw.rectangle([0, half, half - 1, size - 1], fill=(16, 20, 26, 255))
    # Feine Glanzkante
    draw.line([(0, 0), (size - 1, size - 1)], fill=(34, 42, 54, 255), width=1)
    return tile


def _tile_surface(w: int, h: int, tile: Image.Image) -> Image.Image:
    """Kachelt ein Muster ueber die angegebene Flaeche."""
    img = Image.new("RGBA", (w, h))
    tw, th = tile.size
    for y in range(0, h, th):
        for x in range(0, w, tw):
            img.paste(tile, (x, y))
    return img


def _draw_chamfer_box(draw: ImageDraw.ImageDraw, box: tuple, chamfer: int, fill=None, outline=None, width=1):
    """Zeichnet ein angeschraegtes 3D-Polygon (Chamfered Rectangle)."""
    x1, y1, x2, y2 = box
    points = [
        (x1 + chamfer, y1),
        (x2 - chamfer, y1),
        (x2, y1 + chamfer),
        (x2, y2 - chamfer),
        (x2 - chamfer, y2),
        (x1 + chamfer, y2),
        (x1, y2 - chamfer),
        (x1, y1 + chamfer),
    ]
    if fill:
        draw.polygon(points, fill=fill)
    if outline:
        draw.polygon(points, outline=outline)
        if width > 1:
            for i in range(len(points)):
                p1 = points[i]
                p2 = points[(i + 1) % len(points)]
                draw.line([p1, p2], fill=outline, width=width)


def _draw_3d_bevel_edges(img: Image.Image, box: tuple, chamfer: int, light_col, shadow_col, edge_w=2):
    """Zeichnet 3D-Lichtkanten (oben/links hell, unten/rechts dunkel)."""
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = box
    # Oben & Links: Licht-Reflexion
    draw.line([(x1 + chamfer, y1), (x2 - chamfer, y1)], fill=light_col, width=edge_w)
    draw.line([(x1, y1 + chamfer), (x1 + chamfer, y1)], fill=light_col, width=edge_w)
    draw.line([(x1, y1 + chamfer), (x1, y2 - chamfer)], fill=light_col, width=edge_w)

    # Unten & Rechts: Schatten-Kante
    draw.line([(x2, y1 + chamfer), (x2, y2 - chamfer)], fill=shadow_col, width=edge_w)
    draw.line([(x2 - chamfer, y2), (x2, y2 - chamfer)], fill=shadow_col, width=edge_w)
    draw.line([(x1 + chamfer, y2), (x2 - chamfer, y2)], fill=shadow_col, width=edge_w)


def _render_specular_glint(w: int, h: int, glint_x: float, angle_deg: float = 65.0, glint_w: float = 60.0, alpha_max: int = 140) -> Image.Image:
    """Erzeugt einen weichen, wandernden Specular-Lichtreflex."""
    glint = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glint)

    rad = math.radians(angle_deg)
    dx = math.tan(rad) * h

    # Heller Kern + weicher Rand
    x_top = glint_x
    x_bot = glint_x - dx

    poly_outer = [
        (x_top - glint_w, 0),
        (x_top + glint_w, 0),
        (x_bot + glint_w, h),
        (x_bot - glint_w, h),
    ]
    gdraw.polygon(poly_outer, fill=(255, 255, 255, int(alpha_max * 0.4)))

    poly_inner = [
        (x_top - glint_w * 0.35, 0),
        (x_top + glint_w * 0.35, 0),
        (x_bot + glint_w * 0.35, h),
        (x_bot - glint_w * 0.35, h),
    ]
    gdraw.polygon(poly_inner, fill=(255, 255, 255, alpha_max))
    poly_core = [
        (x_top - glint_w * 0.12, 0),
        (x_top + glint_w * 0.12, 0),
        (x_bot + glint_w * 0.12, h),
        (x_bot - glint_w * 0.12, h),
    ]
    gdraw.polygon(poly_core, fill=(255, 255, 255, min(255, int(alpha_max * 1.5))))

    return glint.filter(ImageFilter.GaussianBlur(radius=6.0))


# =============================================================================
# 1. SCOREBUG GENERATION (840 x 100)
# =============================================================================

def generate_scorebug_pack():
    print("  -> Generiere Scorebug-Komponenten...")
    loop_dir = SCOREBUG_DIR / "base_loop"
    flash_dir = SCOREBUG_DIR / "goal_flash"
    loop_dir.mkdir(parents=True, exist_ok=True)
    flash_dir.mkdir(parents=True, exist_ok=True)

    W, H = 840, 100
    tile = _create_carbon_tile(8)
    carbon_bg = _tile_surface(W, H, tile)

    # 1. Wing Masks (Deckungsgleich fuer dynamische Teameinfaerbung)
    mask_left = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    mldraw = ImageDraw.Draw(mask_left)
    # Linker Fluegel (Home Team: x=140..370, y=14..86)
    pts_left = [
        (150, 16), (370, 16), (360, 84), (135, 84)
    ]
    mldraw.polygon(pts_left, fill=(255, 255, 255, 230))
    # Unterer Leuchtstreifen
    mldraw.rectangle([135, 82, 360, 86], fill=(255, 255, 255, 255))
    mask_left.save(SCOREBUG_DIR / "wing_mask_left.png", "PNG")

    mask_right = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    mrdraw = ImageDraw.Draw(mask_right)
    # Rechter Fluegel (Away Team: x=470..700, y=14..86)
    pts_right = [
        (470, 16), (690, 16), (705, 84), (480, 84)
    ]
    mrdraw.polygon(pts_right, fill=(255, 255, 255, 230))
    # Unterer Leuchtstreifen
    mrdraw.rectangle([480, 82, 705, 86], fill=(255, 255, 255, 255))
    mask_right.save(SCOREBUG_DIR / "wing_mask_right.png", "PNG")

    # 2. Base Loop (90 Frames = 3.0s @ 30fps)
    n_frames = 90
    for frame_idx in range(1, n_frames + 1):
        frame = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(frame)

        # 3D Hauptkapsel Maske (x=30..810, y=12..88, H=76)
        capsule_box = (30, 12, 810, 88)
        mask_capsule = Image.new("L", (W, H), 0)
        c_draw = ImageDraw.Draw(mask_capsule)
        _draw_chamfer_box(c_draw, capsule_box, chamfer=14, fill=255)

        # Carbon-Koerper hineinpasten
        frame.paste(carbon_bg, (0, 0), mask=mask_capsule)

        # Abgedunkelter Rahmen & Center-Display
        _draw_chamfer_box(draw, capsule_box, chamfer=14, outline=(40, 48, 62, 220), width=2)

        # Unterteilung:
        # Linker Bereich (Uhr / Spielzeit): x=30..140
        draw.line([(140, 14), (140, 86)], fill=(32, 38, 50, 255), width=2)
        # Center Score Pill: x=365..475
        score_box = (365, 14, 475, 86)
        _draw_chamfer_box(draw, score_box, chamfer=8, fill=(12, 15, 20, 240), outline=(50, 60, 78, 255), width=1)
        # Rechter Bereich (Creator / League Tag): x=700..810
        draw.line([(700, 14), (700, 86)], fill=(32, 38, 50, 255), width=2)

        # 3D Chrome Bevel Kanten
        _draw_3d_bevel_edges(frame, capsule_box, chamfer=14, light_col=(220, 226, 236, 200), shadow_col=(10, 12, 16, 240), edge_w=2)
        _draw_3d_bevel_edges(frame, score_box, chamfer=8, light_col=(90, 105, 130, 180), shadow_col=(8, 10, 14, 255), edge_w=1)

        # Wandender Specular Sweep (ein Umlauf pro 90 Frames)
        t_norm = (frame_idx - 1) / n_frames
        glint_x = -150.0 + t_norm * (W + 300.0)
        glint = _render_specular_glint(W, H, glint_x, angle_deg=65.0, glint_w=55.0, alpha_max=85)

        # Glint auf die Kapsel maskieren und alpha-compositen
        g_mask = ImageChops.multiply(glint.split()[3], mask_capsule)
        glint_m = glint.copy()
        glint_m.putalpha(g_mask)
        frame = Image.alpha_composite(frame, glint_m)

        out_file = loop_dir / f"{frame_idx:04d}.webp"
        frame.save(out_file, "WEBP", quality=95)

    # 3. Goal Flash Sequence (45 Frames / 1.5s)
    for frame_idx in range(1, 46):
        frame = Image.new("RGBA", (W, 140), (0, 0, 0, 0))
        draw = ImageDraw.Draw(frame)

        # Progress 0.0 -> 1.0 -> 0.0 (Pulse & Ausklappender Drawer)
        t_prog = (frame_idx - 1) / 44.0
        alpha_pulse = math.sin(t_prog * math.pi)

        # Ausklappender Drawer unten (y=84..128, x=330..510)
        if frame_idx <= 35:
            drawer_h = int(min(42.0, (frame_idx / 10.0) * 42.0))
            if frame_idx > 25:
                drawer_h = int(max(0.0, 42.0 * (1.0 - (frame_idx - 25) / 10.0)))
            drawer_box = (330, 84, 510, 84 + drawer_h)
            _draw_chamfer_box(draw, drawer_box, chamfer=8, fill=(245, 158, 11, int(240 * alpha_pulse)), outline=(255, 255, 255, int(220 * alpha_pulse)), width=2)
            if drawer_h >= 24:
                # Text "TOR!"
                draw.text((420, 84 + drawer_h // 2 - 8), "TOR!", fill=(0, 0, 0, int(255 * alpha_pulse)), anchor="mm")

        # Energetischer Flash-Sweep ueber die Scorebug-Flaeche
        sweep_x = -100.0 + t_prog * (W + 200.0)
        flash = _render_specular_glint(W, 140, sweep_x, angle_deg=60.0, glint_w=90.0, alpha_max=int(220 * alpha_pulse))
        frame.paste(flash, (0, 0), mask=flash.split()[3])

        out_file = flash_dir / f"{frame_idx:04d}.webp"
        frame.save(out_file, "WEBP", quality=95)


# =============================================================================
# 2. LOWER THIRD GENERATION (920 x 200, 105 Frames @ 30fps = 3.5s)
# =============================================================================

def generate_lower_third_pack():
    print("  -> Generiere 3-Stufen-Bauchbinde (Lower Third)...")
    base_dir = LOWER_THIRD_DIR / "base_seq"
    accent_dir = LOWER_THIRD_DIR / "accent_mask"
    base_dir.mkdir(parents=True, exist_ok=True)
    accent_dir.mkdir(parents=True, exist_ok=True)

    W, H = 920, 200
    tile = _create_carbon_tile(8)
    carbon_bg = _tile_surface(W, H, tile)

    n_frames = 105
    for frame_idx in range(1, n_frames + 1):
        base_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        accent_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        b_draw = ImageDraw.Draw(base_img)
        a_draw = ImageDraw.Draw(accent_img)

        # 3 Phasen Berechnung:
        # Phase 1: Build-In (Frames 1..12, t=0.0..0.4s)
        # Phase 2: Hold & Specular Glint (Frames 13..93, t=0.4..3.1s)
        # Phase 3: Build-Out (Frames 94..105, t=3.1..3.5s)
        if frame_idx <= 12:
            p = frame_idx / 12.0
            ext_factor = 1.0 - math.pow(1.0 - p, 3)  # Cubic ease-out
            shield_scale = min(1.0, p * 1.25)
        elif frame_idx <= 93:
            ext_factor = 1.0
            shield_scale = 1.0
        else:
            p = (105 - frame_idx) / 12.0
            ext_factor = math.pow(max(0.0, p), 2)  # Quadratic ease-in
            shield_scale = max(0.0, p)

        if ext_factor <= 0.005 and shield_scale <= 0.005:
            base_img.save(base_dir / f"{frame_idx:04d}.webp", "WEBP", quality=95)
            accent_img.save(accent_dir / f"{frame_idx:04d}.webp", "WEBP", quality=95)
            continue

        # Hauptschiene Koordinaten
        # Maximal-Ausdehnung: x=140..880 (Breite = 740px), Y=68..168 (H=100px)
        rail_start_x = 140
        max_rail_w = 740
        cur_rail_w = int(max_rail_w * ext_factor)
        cur_rail_x2 = rail_start_x + cur_rail_w

        # Top-Kapsel (Distanz & Creator): Y=24..64 (H=40px)
        top_h = 40
        top_start_x = 150
        max_top_w = 640
        cur_top_w = int(max_top_w * ext_factor)
        cur_top_x2 = top_start_x + cur_top_w

        # --- A. TOP-KAPSEL (Distanz & Creator Badge) ---
        if cur_top_w > 20:
            top_box = (top_start_x, 24, cur_top_x2, 64)
            mask_top = Image.new("L", (W, H), 0)
            _draw_chamfer_box(ImageDraw.Draw(mask_top), top_box, chamfer=8, fill=255)
            base_img.paste(carbon_bg, (0, 0), mask=mask_top)
            _draw_chamfer_box(b_draw, top_box, chamfer=8, outline=(60, 72, 90, 220), width=1)
            _draw_3d_bevel_edges(base_img, top_box, chamfer=8, light_col=(200, 210, 225, 180), shadow_col=(10, 12, 16, 220), edge_w=1)

            # Akzent-Maske fuer Top-Kapsel linken Rand
            a_draw.rectangle([top_start_x, 24, top_start_x + 6, 64], fill=(255, 255, 255, 255))

        # --- B. HAUPTSCHIENE (Torschütze & Spielstand) ---
        if cur_rail_w > 25:
            rail_box = (rail_start_x, 66, cur_rail_x2, 168)
            mask_rail = Image.new("L", (W, H), 0)
            _draw_chamfer_box(ImageDraw.Draw(mask_rail), rail_box, chamfer=12, fill=255)
            base_img.paste(carbon_bg, (0, 0), mask=mask_rail)
            _draw_chamfer_box(b_draw, rail_box, chamfer=12, outline=(48, 58, 74, 240), width=2)
            _draw_3d_bevel_edges(base_img, rail_box, chamfer=12, light_col=(225, 232, 242, 210), shadow_col=(8, 10, 14, 255), edge_w=2)

            # Unterer Akzentstreifen & linker Fluegel fuer accent_mask
            accent_pts = [
                (rail_start_x, 66),
                (rail_start_x + 24, 66),
                (rail_start_x + 12, 168),
                (rail_start_x, 168)
            ]
            a_draw.polygon(accent_pts, fill=(255, 255, 255, 255))
            # Untere Leiste
            a_draw.rectangle([rail_start_x + 12, 162, cur_rail_x2, 168], fill=(255, 255, 255, 255))

        # --- C. WAPPEN-SCHILD LINKS (Hexagon/Chamfered Hero Shield) ---
        if shield_scale > 0.05:
            sc_cx, sc_cy = 100, 116
            sw_half = int(68 * shield_scale)
            sh_half = int(76 * shield_scale)
            shield_box = (sc_cx - sw_half, sc_cy - sh_half, sc_cx + sw_half, sc_cy + sh_half)

            mask_shield = Image.new("L", (W, H), 0)
            _draw_chamfer_box(ImageDraw.Draw(mask_shield), shield_box, chamfer=16, fill=255)
            base_img.paste(carbon_bg, (0, 0), mask=mask_shield)

            # Innerer dunkler Bezel fuer Wappen / Avatar
            _draw_chamfer_box(b_draw, shield_box, chamfer=16, outline=(245, 158, 11, 230), width=3)
            _draw_3d_bevel_edges(base_img, shield_box, chamfer=16, light_col=(255, 255, 255, 240), shadow_col=(6, 8, 12, 255), edge_w=2)

            # Vereinsfarben-Kontur im Schild fuer accent_mask (nur Rand, Mitte bleibt dunkel fuer Wappen/Avatar)
            accent_shield_box = (shield_box[0] + 5, shield_box[1] + 5, shield_box[2] - 5, shield_box[3] - 5)
            _draw_chamfer_box(a_draw, accent_shield_box, chamfer=14, outline=(255, 255, 255, 220), width=4)

        # --- D. SPECULAR SWEEP IM ACTIVE HOLD (Frames 15..85) ---
        if 15 <= frame_idx <= 85:
            t_sweep = (frame_idx - 15) / 70.0
            sweep_x = rail_start_x - 100.0 + t_sweep * (max_rail_w + 200.0)
            glint = _render_specular_glint(W, H, sweep_x, angle_deg=65.0, glint_w=65.0, alpha_max=85)

            # Auf Gesamtkombination maskieren und alpha-compositen
            mask_all = Image.new("L", (W, H), 0)
            if cur_rail_w > 25:
                _draw_chamfer_box(ImageDraw.Draw(mask_all), rail_box, chamfer=12, fill=255)
            if cur_top_w > 20:
                _draw_chamfer_box(ImageDraw.Draw(mask_all), top_box, chamfer=8, fill=255)
            g_mask = ImageChops.multiply(glint.split()[3], mask_all)
            glint_m = glint.copy()
            glint_m.putalpha(g_mask)
            base_img = Image.alpha_composite(base_img, glint_m)

        base_img.save(base_dir / f"{frame_idx:04d}.webp", "WEBP", quality=95)
        accent_img.save(accent_dir / f"{frame_idx:04d}.webp", "WEBP", quality=95)


def main():
    print("=======================================================")
    print("🎨 Starte Broadcast UI-Pack Asset-Generierung...")
    print("=======================================================")
    generate_scorebug_pack()
    generate_lower_third_pack()
    print("✅ Broadcast UI-Pack Assets erfolgreich erzeugt in:")
    print(f"   {UI_PACK_DIR}")


if __name__ == "__main__":
    main()
