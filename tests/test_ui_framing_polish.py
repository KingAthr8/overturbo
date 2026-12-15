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

    # 1. TV-Hero-Closeup (9:16): naeher ran (~78-82%) & Kopf im oberen Drittel, Sprung unterhalb Scorebug (>= 14.5%)
    fr = compute_closeup_crop_and_placement(
        img_w=1024, img_h=1080, bbox=(350, 180, 670, 960),
        out_w=1440, out_h=2560, is_native_closeup=False, action_id="silly_jump_celebrate",
    )
    assert fr["scaled_h"] >= int(2560 * 0.72)
    assert fr["overlay_y"] >= int(2560 * 0.145)
    assert fr["overlay_y"] <= int(2560 * 0.25)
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


def test_canonical_club_display_in_front_view_header():
    from pipeline.resolvers.ui_resolver import _resolve_canonical_club_display_upper

    assert _resolve_canonical_club_display_upper("koeln", ROOT) == "1. FC KÖLN"
    assert _resolve_canonical_club_display_upper("bayern_muenchen", ROOT) == "FC BAYERN MÜNCHEN"
    assert _resolve_canonical_club_display_upper("werder_bremen", ROOT) == "SV WERDER BREMEN"
    assert _resolve_canonical_club_display_upper("tsg_hoffenheim", ROOT) == "TSG HOFFENHEIM"


def test_two_club_away_side_view_has_11_players_and_no_floating_crowd_flags():
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.resolvers.ui_resolver import build_ui_elements
    from pipeline.timeline_to_composite import _build_crowd_flag_layers
    import scripts.run_lineup as run_lineup

    wb_sq = run_lineup._load_club_squad("werder_bremen", ROOT)
    hsv_sq = run_lineup._load_club_squad("hamburger_sv", ROOT)
    cast_2 = {
        "home_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
        "away_team": {"gk": hsv_sq["gk"], "players": hsv_sq["defense"] + hsv_sq["midfield"] + hsv_sq["attack"], "formation": hsv_sq["formation"]},
    }
    tl_away = generate_timeline_from_playbook({
        "playbook_type": "lineup",
        "view": "side_view:away",
        "goal_side": "away",
        "is_away_goal": True,
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "audio_enabled": False,
        "view_durations": {"view1_sec": 13.0, "view2_sec": 3.5},
        "cast": cast_2,
    })
    players = [e for e in tl_away["entities"] if e.get("entity_type") == "player"]
    assert len(players) == 11
    assert all(e["club_id"] == "hamburger_sv" for e in players)
    assert tl_away["render"]["single_team_side_view"] is True

    tl_away["render"]["overlay_style"] = "lineup"
    ui_els = build_ui_elements(
        render_cfg=tl_away["render"],
        paths_cfg={"fonts": {}},
        assets_root=ROOT / "assets",
        bg_ctx={"view_id": "side_view", "goal_side": "away"},
    )
    texts = [str(u.get("text", "")) for u in ui_els if u.get("type") == "drawtext"]
    assert any("Hamburger SV" in t for t in texts)
    assert all("Werder Bremen" not in t for t in texts)

    # Keine frei schwebenden Kurven-Wappen in front_view
    assert _build_crowd_flag_layers(
        {"home_team": "schalke_04", "away_team": "rb_leipzig", "is_away_goal": True},
        {"view_id": "front_view", "anchors": {}},
        ROOT / "assets",
        6.0,
    ) == []


def test_lineup_front_view_contact_shadows_and_led_boards():
    import numpy as np
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.worker_composite_layers import _apply_led_boards_np
    import scripts.run_lineup as run_lineup

    wb_sq = run_lineup._load_club_squad("werder_bremen", ROOT)
    tl_front = generate_timeline_from_playbook({
        "playbook_type": "lineup",
        "view": "front_view:home",
        "goal_side": "home",
        "home_team": "werder_bremen",
        "away_team": "werder_bremen",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "audio_enabled": False,
        "view_durations": {"view1_sec": 13.0, "view2_sec": 3.5},
        "cast": {
            "home_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
            "away_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
        },
    })
    shadows = [b for b in tl_front["render"]["badge_layers"] if str(b.get("name", "")).startswith("contact_shadow_")]
    assert len(shadows) == 11
    assert Path(shadows[0]["png"]).is_file()
    player_z = {e["entity_id"]: e["z_index"] for e in tl_front["entities"] if e.get("entity_type") == "player"}
    for i, sh in enumerate(shadows):
        assert sh["placement"]["z_index"] < player_z[f"home_intro_{i}"]

    # LED-Banden werden im Maskenbereich dunkel & vereinsfarbig geskinnt (nicht hellgrau)
    base = np.full((144, 256, 4), 210, dtype=np.uint8)
    led_mask = np.zeros((144, 256, 4), dtype=np.uint8)
    led_mask[57:63, 20:236, 3] = 255
    skinned = _apply_led_boards_np(base, led_mask, (27, 127, 73), (255, 255, 255), "werder_bremen")
    assert skinned[59, 40, 0] < 80


def test_unique_jersey_numbers_across_all_16_local_clubs_and_gk_clash_guard():
    import json
    import scripts.run_matchday as run_matchday
    from pipeline.core.commentary_director import build_lineup_commentary_script
    from pipeline.core.live_ingest_helpers import resolve_tv_surname

    clubs = [
        d.name for d in sorted((ROOT / "assets" / "actions_stylized").iterdir())
        if d.is_dir() and (ROOT / "config" / "clubs" / f"{d.name}.json").is_file()
    ]
    assert len(clubs) >= 16
    for cid in clubs:
        cfg = json.loads((ROOT / "config" / "clubs" / f"{cid}.json").read_text(encoding="utf-8-sig"))
        sq = cfg["squad"]
        pids = [sq["gk"]] + list(sq["defense"]) + list(sq["midfield"]) + list(sq["attack"])
        nums = [
            json.loads((ROOT / "config" / "players" / cid / f"{p}.json").read_text(encoding="utf-8-sig")).get("number")
            for p in pids
        ]
        assert len(nums) == len(set(nums)), f"Doppelte Rueckennummer in {cid}: {list(zip(pids, nums))}"

    # Cache-sicherer GK-Clash-Check: Paderborn GK vs Freiburg Rot -> Warnt statt auf nicht-gecachtes gk_away zu schalten
    clash_res = run_matchday.check_kit_clash("sc_freiburg", "paderborn", root=ROOT)
    assert clash_res["gk_clash"] is True
    assert clash_res["gk_kit_overrides"] == {}
    assert len(clash_res["gk_clash_warnings"]) >= 1

    # Coufal -> Zaufal in TTS, COUFAL im Badge
    tsg_sq = json.loads((ROOT / "config" / "clubs" / "tsg_hoffenheim.json").read_text(encoding="utf-8-sig"))["squad"]
    sc_tsg = build_lineup_commentary_script("tsg_hoffenheim", tsg_sq, is_home=False, project_root=ROOT)
    assert "Zaufal" in sc_tsg["beats"]["defense"]
    assert resolve_tv_surname("coufal", ROOT) == "COUFAL"


def test_front_view_goalline_ad_boards_dark_and_hoffenheim_lineup_numbers_unique(tmp_path):
    import json
    import re
    import numpy as np
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.worker_composite_layers import get_or_build_stadium_master_plate

    # 1. Pixel-Assertion auf echter gerenderter front_view-Plate (auch für helles BVB-Gelb dunkel!)
    bg_dir = ROOT / "assets" / "backgrounds" / "front_view"
    plate_p = get_or_build_stadium_master_plate(
        "front_view",
        [bg_dir / "1.png", bg_dir / "2.png", bg_dir / "3.png"],
        2560,
        1440,
        tmp_path / "plates",
        stadium_layers_dir=bg_dir / "stadium_layers",
        home_club="borussia_dortmund",
    )
    arr = np.array(Image.open(plate_p).convert("RGB"))
    # Linke & Rechte vordere Werbebande: Median-Farbe dunkel (#14181F), kein blankes Hellgrau (>150)
    for x0, x1 in ((242, 1010), (1532, 2300)):
        med = np.median(arr[651:680, x0:x1], axis=(0, 1))
        assert med[0] < 40 and med[1] < 40 and med[2] < 45, f"Bande [{x0}..{x1}] noch zu hell: {med}"
    # Weißer Schriftzug ist ebenfalls vorhanden
    assert np.any((arr[654:676, 250:1000, 0] > 235) & (arr[654:676, 250:1000, 2] > 235))

    # 2. Hoffenheim liefert über lineup_timeline.py exakt 11 eindeutige Nummern (Machida #28, Burger #18)
    tsg_sq = json.loads((ROOT / "config" / "clubs" / "tsg_hoffenheim.json").read_text(encoding="utf-8-sig"))["squad"]
    cast_tsg = {
        "home_team": {"gk": tsg_sq["gk"], "players": tsg_sq["defense"] + tsg_sq["midfield"] + tsg_sq["attack"], "formation": tsg_sq["formation"]},
        "away_team": {"gk": tsg_sq["gk"], "players": tsg_sq["defense"] + tsg_sq["midfield"] + tsg_sq["attack"], "formation": tsg_sq["formation"]},
    }
    tl = generate_timeline_from_playbook({
        "playbook_type": "lineup",
        "view": "front_view:away",
        "goal_side": "away",
        "is_away_goal": True,
        "home_team": "koeln",
        "away_team": "tsg_hoffenheim",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "audio_enabled": False,
        "view_durations": {"view1_sec": 13.0, "view2_sec": 3.5},
        "cast": cast_tsg,
    })
    badges = [b for b in tl["render"]["badge_layers"] if str(b.get("name", "")).startswith("badge_")]
    assert len(badges) == 11
    nums = [int(re.search(r"_(\d+)_v2\.png$", b["png"]).group(1)) for b in badges]
    assert len(nums) == len(set(nums))
    assert any("machida_28_v2.png" in b["png"] for b in badges)
    assert any("burger_18_v2.png" in b["png"] for b in badges)

    # 3. Prebaked Club-Plate (assets/backgrounds/clubs/<club>/front_view.png) bekommt ebenfalls dunkle Banden
    from engine.worker_composite_layers import _ensure_prebaked_front_ad_boards, find_prebaked_club_stadium_asset
    prebaked = find_prebaked_club_stadium_asset(ROOT / "assets" / "backgrounds", "werder_bremen", "front_view", 2560, 1440, "png")
    if prebaked is not None:
        patched = _ensure_prebaked_front_ad_boards(
            prebaked, tmp_path / "prebaked_cache", "front_view", "werder_bremen", {}, {}, 2560, 1440
        )
        arr_pb = np.array(Image.open(patched).convert("RGB"))
        for x0, x1 in ((350, 900), (1600, 2150)):
            med_pb = np.median(arr_pb[655:675, x0:x1], axis=(0, 1))
            assert med_pb[0] < 40 and med_pb[1] < 40 and med_pb[2] < 45


def test_contact_shadow_strictly_before_all_player_sprites_in_composite():
    import api.main as api_main
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.timeline_to_composite import generate_composite_job
    import scripts.run_lineup as run_lineup

    wb_sq = run_lineup._load_club_squad("werder_bremen", ROOT)
    tl_front = generate_timeline_from_playbook({
        "playbook_type": "lineup",
        "view": "front_view:home",
        "goal_side": "home",
        "home_team": "werder_bremen",
        "away_team": "werder_bremen",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "audio_enabled": False,
        "view_durations": {"view1_sec": 19.89, "view2_sec": 3.5},
        "cast": {
            "home_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
            "away_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
        },
    })
    paths_cfg = api_main.load_paths_config(api_main.PATHS_JSON, face_mode="stylized")
    comp_job = generate_composite_job(tl_front, paths_cfg)
    names = [str(L.get("name", "")) for L in comp_job.get("layers", [])]
    sh_indices = [i for i, n in enumerate(names) if n.startswith("contact_shadow_")]
    pl_indices = [i for i, n in enumerate(names) if "_intro_" in n or "_player_" in n]
    assert len(sh_indices) == 11
    assert len(pl_indices) >= 11
    assert max(sh_indices) < min(pl_indices), f"Shadows {sh_indices} not strictly before players {pl_indices}"
