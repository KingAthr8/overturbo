"""Unit tests for video polish wave:
- Commit 1: Interim raw photo portrait resolution on goal card (lt_v4), circular head-biased crop, cache key mtime protection, fallback safety.
- Commit 2: Dark night-stadium floodlight backdrop and right ad-board continuity for goal_review.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.resolvers.ui_resolver import (
    _prepare_goal_card_portrait,
    get_or_create_creator_lower_third_seq,
    resolve_player_portrait_path,
)


def test_raw_photo_portrait_resolution_real_examples_and_missing_fallback():
    """resolve_player_portrait_path prefers leagues/bundesliga/<club>/assets/raw/<player>.jpg and falls back cleanly."""
    assets_root = ROOT / "assets"

    p_flekken = resolve_player_portrait_path("flekken", "bayer_leverkusen", assets_root=assets_root, base_dir=ROOT)
    assert p_flekken is not None
    assert p_flekken.as_posix().endswith("leagues/bundesliga/bayer_leverkusen/assets/raw/flekken.jpg")

    p_schlotti = resolve_player_portrait_path("schlotterbeck", "borussia_dortmund", assets_root=assets_root, base_dir=ROOT)
    assert p_schlotti is not None
    assert p_schlotti.as_posix().endswith("leagues/bundesliga/borussia_dortmund/assets/raw/schlotterbeck.jpg")

    # Missing player returns None cleanly (never crashes)
    p_missing = resolve_player_portrait_path("nonexistent_xyz_player_999", "borussia_dortmund", assets_root=assets_root, base_dir=ROOT)
    assert p_missing is None


def test_prepare_goal_card_portrait_head_biased_circular_crop():
    """Prepared portrait is 115x115 RGBA with transparent corners (circular mask) and normal brightness."""
    p_flekken = ROOT / "leagues" / "bundesliga" / "bayer_leverkusen" / "assets" / "raw" / "flekken.jpg"
    avatar = _prepare_goal_card_portrait(p_flekken, size=115)
    assert avatar is not None
    assert avatar.size == (115, 115)
    arr = np.asarray(avatar, dtype=np.uint8)
    # Outer corners transparent (circular mask)
    assert int(arr[0, 0, 3]) == 0
    assert int(arr[0, 114, 3]) == 0
    assert int(arr[114, 0, 3]) == 0
    # Center opaque and normally lit (not dark/crushed)
    center = arr[30:85, 30:85, :]
    assert float(center[:, :, 3].mean()) > 250.0
    assert float(center[:, :, :3].mean()) > 60.0


def test_lower_third_v4_cache_key_mtime_separation_and_no_frame1_dark_flash(tmp_path: Path):
    """Cache key uses lt_v4 + portrait mtime hash, busts on mtime change, has no Frame-1 black hole, and handles missing portrait."""
    # Set up isolated workspace with synthetic raw photo + minimal assets_root
    fake_root = tmp_path / "proj"
    raw_dir = fake_root / "leagues" / "bundesliga" / "test_club" / "assets" / "raw"
    raw_dir.mkdir(parents=True)
    raw_photo = raw_dir / "tester.jpg"
    Image.new("RGB", (400, 440), (210, 175, 145)).save(raw_photo, "JPEG")

    assets_root = fake_root / "assets"
    assets_root.mkdir(parents=True)

    common = dict(
        scorer_full_name="Test Scorer",
        scoring_team="test_club",
        club_accent_color="#FDE100",
        player_id="tester",
        player_number=4,
        score_display="1 : 0",
        time_str="26:00",
        distance_m=7.0,
        finish_label="DIREKTABNAHME",
        creator_brand_tag="",
        show_goal_distance=True,
        assets_root=assets_root,
        base_dir=fake_root,
        badge_mode="stylized",
    )

    pat1 = get_or_create_creator_lower_third_seq(**common)
    assert "lt_v4_" in pat1.parent.name
    assert "_p_" in pat1.parent.name

    # Frame 1 must ALREADY show the lit portrait (no black cutout flash on Frame 1!)
    f1 = np.asarray(Image.open(pat1.parent / "0001.png").convert("RGBA"), dtype=np.uint8)
    f25 = np.asarray(Image.open(pat1.parent / "0025.png").convert("RGBA"), dtype=np.uint8)
    # Portrait center is around (x=100, y=112)
    roi1 = f1[96:128, 84:116, :]
    roi25 = f25[96:128, 84:116, :]
    assert float(roi1[:, :, :3].mean()) > 95.0, f"Frame 1 portrait too dark: {roi1[:, :, :3].mean():.1f}"
    assert float(roi25[:, :, :3].mean()) > 130.0, f"Frame 25 portrait too dark: {roi25[:, :, :3].mean():.1f}"

    # Updating portrait mtime MUST yield a different cache directory
    st = raw_photo.stat()
    os.utime(raw_photo, (st.st_atime + 5.0, st.st_mtime + 5.0))
    pat2 = get_or_create_creator_lower_third_seq(**common)
    assert pat2.parent != pat1.parent, "Cache key did not change after portrait mtime update!"

    # Missing portrait falls back cleanly without crashing
    common_missing = dict(common, player_id="unknown_player_xyz")
    pat_missing = get_or_create_creator_lower_third_seq(**common_missing)
    assert (pat_missing.parent / "0105.png").is_file()
    assert pat_missing.parent.name.endswith("_p_none")


def test_goal_review_night_stadium_plate_atmosphere_and_right_adboard():
    """build_goal_review_stadium_plate replaces pitch-black sky with calm night floodlights and keeps right ad-board continuous."""
    from pipeline.core.goal_review_assets import build_goal_review_stadium_plate

    plate = build_goal_review_stadium_plate("bayern_muenchen", project_root=ROOT, force=True)
    assert plate.is_file()
    assert plate.name == "stadium_night_bayern_muenchen_v3.png"

    im = Image.open(plate)
    assert im.mode == "RGB"
    assert im.size == (2560, 1440)
    arr = np.asarray(im, dtype=np.uint8)

    # Upper sky/stands region (y=0..400): calm dark evening atmosphere, NEVER pitch-black (0) and NEVER garish (>65)
    upper_mean = float(arr[:400, :, :].mean())
    assert 8.0 <= upper_mean <= 55.0, f"Unexpected upper backdrop mean brightness: {upper_mean:.1f}"

    # Floodlight bokeh peaks high in sky (y=40..130): brighter than surrounding night sky
    flood_peak = float(arr[40:130, :, :].max())
    sky_corner = float(arr[0:20, 0:40, :].mean())
    assert flood_peak >= sky_corner + 35.0, f"Floodlight bokeh too weak: peak={flood_peak}, corner={sky_corner}"

    # Right white ad-board band (y=515..565) extends cleanly all the way to x=2559
    right_board = arr[515:565, 2450:2560, :]
    assert float(right_board.mean()) >= 165.0, f"Right ad-board edge too dark: {right_board.mean():.1f}"
    assert float(arr[515:565, 2559, :].mean()) >= 165.0


def test_goal_review_composite_job_uses_stadium_plate_below_net_and_post():
    """generate_composite_job wires stadium_night_*_v3.png as bg.src while preserving bg_net (1750) & goal_post (1950)."""
    import copy
    import json
    from config.path_resolver import load_paths_config
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.timeline_to_composite import generate_composite_job

    src = json.loads(
        (
            ROOT
            / "matchday"
            / "borussia_dortmund_bayern_muenchen"
            / "docs"
            / "api_job_1798260644810554700_deadball_3act_act12_timeline.json"
        ).read_text(encoding="utf-8")
    )
    pb = copy.deepcopy(src["playbook"])
    pb["steps"] = []
    pb["match_folder"] = ""
    _tl12, tl3, _meta = build_deadball_3act_timelines(pb, base_out_name="test_gr_night_plate", eff_face_mode="stylized")
    assert tl3 is not None

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    comp3 = generate_composite_job(tl3, paths_cfg)
    bg_src = str((comp3.get("bg") or {}).get("src") or "")
    assert "stadium_night_" in bg_src and bg_src.endswith("_v3.png"), f"Expected stadium_night plate, got {bg_src}"

    z_by_name = {
        str(L.get("name") or ""): float((L.get("placement") or {}).get("z_index", 0.0))
        for L in (comp3.get("layers") or [])
    }
    net_zs = [z for n, z in z_by_name.items() if n.startswith("bg_net_")]
    post_zs = [z for n, z in z_by_name.items() if n.startswith("bg_goal_frame_")]
    assert net_zs and all(z == 1750.0 for z in net_zs), f"Unexpected bg_net z_index: {net_zs}"
    assert post_zs and all(z == 1950.0 for z in post_zs), f"Unexpected bg_goal_frame z_index: {post_zs}"

