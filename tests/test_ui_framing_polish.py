#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import inspect
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))


def test_scoreboard_crest_plaque_contrast_and_18_clubs(tmp_path):
    from pipeline.resolvers.ui_resolver import (
        _draw_scorebug_crest_plaque,
        get_or_create_creator_scorebug_loop,
        resolve_club_logo_path,
    )

    # 1. Direkter Kontrast-Check: Gelbes Logo auf gelbem Hintergrund -> helle Plakette sichtbar
    im = Image.new("RGBA", (840, 100), (253, 225, 0, 255))
    yellow_logo = Image.new("RGBA", (64, 64), (253, 225, 0, 255))
    _draw_scorebug_crest_plaque(im, yellow_logo, cx=178, cy=50, plaque_size=54, logo_box=40, radius=12)
    # Rand-Padding innerhalb der Plakette (x=154, y=50) muss hell-weiss sein statt Gelb
    r, g, b, a = im.getpixel((154, 50))
    assert r >= 230 and g >= 230 and b >= 230 and a >= 220
    # 1px-Rahmen bei x=151, y=50 hebt die Plakette sauber ab
    br, bg, bb, _ = im.getpixel((151, 50))
    assert br < 120 and bg < 120

    # 2. Scorebug-Generator erzeugt sb_v2_-Cache mit Plaketten ohne Kollision zu Team-Kürzeln (x=255 / x=585)
    fake_assets = tmp_path / "assets"
    (fake_assets / "ui" / "broadcast_pack").mkdir(parents=True, exist_ok=True)
    # Kopiere 2 echte Wappen oder nutze echte assets_root über tmp cache
    pat = get_or_create_creator_scorebug_loop(
        "borussia_dortmund", "werder_bremen", assets_root=ROOT / "assets", base_dir=ROOT, badge_mode="stylized"
    )
    frame1 = Path(str(pat).replace("%04d", "0001"))
    assert frame1.is_file()
    assert "sb_v2_" in str(frame1)
    with Image.open(frame1) as sb_im:
        assert sb_im.size[0] == 840 and sb_im.size[1] == 100
        # Plakette links [151..205] kollidiert nicht mit Kürzel (255), rechts [631..685] nicht mit (585)
        pr, pg, pb, pa = sb_im.getpixel((154, 50))
        assert pr >= 220 and pg >= 220 and pb >= 220

    # 3. Alle 18 Bundesliga-Klubs haben gültige Wappen oder sauber skalierbare Logos
    club_files = sorted((ROOT / "config" / "clubs").glob("*.json"))
    assert len(club_files) >= 18
    for cf in club_files:
        lp = resolve_club_logo_path(ROOT / "assets", cf.stem, badge_mode="stylized")
        if lp and lp.is_file():
            with Image.open(lp) as lim:
                assert lim.size[0] > 0 and lim.size[1] > 0


def test_lineup_continuous_header_home_and_away():
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.resolvers.ui_resolver import build_ui_elements
    import scripts.run_lineup as run_lineup

    wb_sq = run_lineup._load_club_squad("werder_bremen", ROOT)
    hsv_sq = run_lineup._load_club_squad("hamburger_sv", ROOT)
    cast_2 = {
        "home_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
        "away_team": {"gk": hsv_sq["gk"], "players": hsv_sq["defense"] + hsv_sq["midfield"] + hsv_sq["attack"], "formation": hsv_sq["formation"]},
    }
    for side, is_away in (("home", False), ("away", True)):
        tl = generate_timeline_from_playbook({
            "playbook_type": "lineup",
            "view": f"front_view:{side}",
            "goal_side": side,
            "is_away_goal": is_away,
            "home_team": "werder_bremen",
            "away_team": "hamburger_sv",
            "home_gk_kit": "gk_home",
            "away_gk_kit": "gk_home",
            "audio_enabled": False,
            "view_durations": {"view1_sec": 16.5, "view2_sec": 3.5},
            "cast": cast_2,
        })
        tl["render"]["overlay_style"] = "lineup"
        ui_els = build_ui_elements(
            render_cfg=tl["render"],
            paths_cfg={"fonts": {}},
            assets_root=ROOT / "assets",
            bg_ctx={"view_id": "front_view", "goal_side": side},
        )
        hero = [u for u in ui_els if u.get("sub_type") == "lineup_hero_card"]
        bar = [u for u in ui_els if u.get("sub_type") == "lineup_top_bar"]
        assert len(hero) == 1, f"Hero card missing for {side}"
        assert len(bar) == 1, f"Top bar missing for {side}"
        assert hero[0]["enable"] == "between(t,0,2.2)"
        assert hero[0]["fade_out_sec"] > 0.0
        assert bar[0]["enable"] == "gte(t,2.0)"
        assert bar[0]["fade_in_sec"] > 0.0


def test_act2_player_card_framing_z_order_and_clamped_start_offset():
    from pipeline.core.celebration_closeup import (
        apply_celebration_closeup_postpass,
        compute_closeup_crop_and_placement,
        compute_closeup_start_frame,
    )

    # 1. TV-Player-Card Framing (9:16): groesser (~63%+) & Unterkante hinter Lower-Third (>= 1946px)
    fr = compute_closeup_crop_and_placement(
        img_w=1024, img_h=1080, bbox=(350, 180, 670, 960),
        out_w=1440, out_h=2560, is_native_closeup=False, action_id="silly_jump_celebrate",
    )
    assert fr["scaled_h"] >= int(2560 * 0.60)
    assert (fr["overlay_y"] + fr["scaled_h"]) >= 1946

    # 2. Z-Order: Spieler-Sprite [spr_cu] wird VOR Lower-Third [card_cu] auf [bg_push] gelegt
    src = inspect.getsource(apply_celebration_closeup_postpass)
    pos_spr = src.index("[bg_push][spr_cu]overlay=")
    pos_card = src.index("[cu_s1][card_cu]overlay=")
    assert pos_spr < pos_card

    # 3. Geclampter Start-Offset (~0.55s = 16-17 Frames bei 30fps, sicher geclamped bei kurzen Actions)
    assert compute_closeup_start_frame(start_number=1, frame_count=90, fps=30, skip_sec=0.55) == 17
    assert compute_closeup_start_frame(start_number=1, frame_count=60, fps=30, skip_sec=0.55) == 17
    assert compute_closeup_start_frame(start_number=1, frame_count=20, fps=30, skip_sec=0.55) == 9  # 20 - 12 = 8 skip
    assert compute_closeup_start_frame(start_number=1, frame_count=10, fps=30, skip_sec=0.55) == 1  # 0 skip


def test_dark_glass_replay_badge_in_trim_timeline_for_replay():
    from pipeline.playbook_helpers import trim_timeline_for_replay

    tl = {
        "duration": 6.0,
        "duration_sec": 6.0,
        "render": {"duration_sec": 6.0, "aspect_ratio": "9:16"},
        "goal_event": {"is_goal": True, "t_goal": 2.5},
        "entities": [],
        "props": [],
        "ui_elements": [],
    }
    trimmed = trim_timeline_for_replay(tl, t_start=1.9, t_end=4.0)
    badges = [u for u in trimmed["ui_elements"] if u.get("sub_type") == "replay_badge"]
    assert len(badges) == 1
    b = badges[0]
    assert b["type"] == "overlay"
    assert b["style"] == "dark_glass"
    assert b["x"] == "W-w-56" and b["y"] == "175"

    png_p = Path(b["src"])
    assert png_p.is_file()
    with Image.open(png_p) as im:
        im_rgba = im.convert("RGBA")
        # Dunkler Glassmorphism-Hintergrund rechts oben im Pill
        r, g, b_col, a = im_rgba.getpixel((im_rgba.width - 14, 12))
        assert r < 40 and g < 40 and b_col < 50 and a >= 180
        # Roter Indikator-Punkt links mittig (dot_cx=28, dot_cy=h//2)
        dr, dg, db, da = im_rgba.getpixel((28, im_rgba.height // 2))
        assert dr > 200 and dg < 65 and db < 80 and da >= 220
