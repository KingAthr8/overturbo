"""Regression tests for Deadball Director Cut (longer front_view + celebration_closeup Act 3)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = PROJECT_ROOT / "engine"
for p in (PROJECT_ROOT, ENGINE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_deadball_closeup_config_uses_extended_front_window_and_3_5s_closeup():
    """Act 1+2 stays in front_view until t_goal + 1.50s, then transitions via wipe to 3.50s Close-Up."""
    from pipeline.core.celebration_closeup import (
        DEADBALL_CLOSEUP_DURATION_SEC,
        build_celebration_closeup_job_config,
    )

    tl = {
        "duration_sec": 7.53,
        "goal_event": {
            "is_goal": True,
            "t_goal": 3.68,
            "scoring_team": "bayern_muenchen",
            "scorer_id": "olise",
            "scoring_player": "olise",
            "distance_m": 11.0,
            "finish_label": "ELFMETER",
        },
        "entities": [
            {"entity_id": "player_shooter", "player_id": "olise", "club_id": "bayern_muenchen", "kit_id": "home"}
        ],
    }
    render = {
        "duration_sec": 7.53,
        "celebration_closeup": True,
        "celebration_transition": "wipe",
        "celebration_cut_offset_sec": 1.50,
        "celebration_closeup_duration_sec": DEADBALL_CLOSEUP_DURATION_SEC,
        "use_animated_lower_third": True,
        "keep_scorebug_in_closeup": True,
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "home_kit": "home",
        "away_kit": "home",
        "match_context": {"home_team": "bayern_muenchen", "away_team": "bayer_leverkusen", "home_score": 0, "away_score": 0, "time_str": "45:00"},
    }

    cc = build_celebration_closeup_job_config(tl, render, {}, PROJECT_ROOT / "assets", 1440, 2560)
    assert cc is not None
    assert cc["transition"] == "wipe"
    assert cc["t_cut"] == pytest.approx(5.18, abs=0.01)
    assert cc["closeup_duration_sec"] == pytest.approx(3.50, abs=0.01)
    assert cc["use_animated_lower_third"] is True
    assert cc["keep_scorebug_in_closeup"] is True
    assert cc["scorer_id"] == "olise"
    assert cc["club_id"] == "bayern_muenchen"
    assert cc["kit_id"] == "home"
    assert cc["score_display"] == "1 : 0"


def test_deadball_closeup_hits_local_stylized_cache_100_percent():
    """Olise and Kane celebration sprites resolve directly from assets/actions_stylized (0s Blender)."""
    from pipeline.core.celebration_closeup import (
        CLOSEUP_ACTION_OVERRIDES,
        compute_closeup_crop_and_placement,
        compute_sprite_alpha_bbox,
        resolve_scorer_closeup_sprite,
    )

    stylized_root = PROJECT_ROOT / "assets" / "actions_stylized"
    if not (stylized_root / "bayern_muenchen" / "home" / "olise").is_dir():
        pytest.skip("Local stylized cache not present")

    for pid in ("olise", "kane"):
        info = resolve_scorer_closeup_sprite(
            PROJECT_ROOT / "assets", "bayern_muenchen", "home", pid, actions_root=stylized_root
        )
        assert info is not None, f"Missing stylized celebration sprite for {pid}"
        assert info["action_id"] in (
            "celebrate_salute", "celebrate_sweet", "celebrate_muskle",
            "celebrate_breakdance", "celebrate_boxing", "celebrate_bow",
            "silly_jump_celebrate", "celebrate_signature_siuu", "raise_arms",
        )
        assert info["camera"] in ("CAM_closeup", "CAM_front")
        act_override = CLOSEUP_ACTION_OVERRIDES.get(info["action_id"], {})
        min_frames = 2 if act_override.get("loop_mode") == "loop" else 20
        assert info["frame_count"] >= min_frames

        img_w, img_h, bbox = compute_sprite_alpha_bbox(info["sample_files"])
        framing = compute_closeup_crop_and_placement(
            img_w, img_h, bbox, 1440, 2560, is_native_closeup=info["is_native_closeup"], action_id=info["action_id"]
        )
        # TV-Hero-Closeup (9:16 SSOT since f5d5d2d): height up to ~78-82% (2150px @ 2560h),
        # head/top cleanly below Scorebug (>=14.5%) and bottom tucked behind Lower-Third (<=92%).
        is_full_body = float(act_override.get("bottom_frac", 0.0) or 0.0) >= 0.95
        if is_full_body:
            assert 750 <= framing["scaled_h"] <= 2150
            assert framing["overlay_y"] >= 0
        else:
            assert 750 <= framing["scaled_h"] <= 2150
            assert framing["overlay_y"] >= int(2560 * 0.145)
            assert framing["overlay_y"] + framing["scaled_h"] <= int(2560 * 0.92), (
                "Player silhouette must stay cleanly above/behind the lower Goal Card!"
            )


def test_deadball_director_cut_ui_and_api_wiring():
    """index.html and api/main.py wire front_to_side_celeb / front_to_closeup_celeb to Close-Up Jubel."""
    html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    main_py = (PROJECT_ROOT / "api" / "main.py").read_text(encoding="utf-8")
    assert "Close-Up Jubel" in html
    assert "front_to_closeup_celeb" in html
    assert "DEADBALL_CLOSEUP_DURATION_SEC" in main_py
    assert 'pb_front["use_animated_lower_third"] = True' in main_py
    assert 'pb_front["keep_scorebug_in_closeup"] = True' in main_py


def test_celebration_closeup_postpass_executes_ffmpeg_with_clock_and_scorebug(tmp_path):
    """End-to-end FFmpeg check: continuous creator_clock + score drawtexts + wipe + animated lower third parse cleanly."""
    import subprocess
    from config.path_resolver import load_paths_config
    from pipeline.core.celebration_closeup import apply_celebration_closeup_postpass

    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    ffmpeg_exe = paths_cfg.get("ffmpeg_exe") or paths_cfg.get("ffmpeg") or "ffmpeg"
    if not Path(ffmpeg_exe).is_file():
        pytest.skip("ffmpeg not found")
    if not (PROJECT_ROOT / "assets" / "actions_stylized" / "bayern_muenchen" / "home" / "olise").is_dir():
        pytest.skip("Local stylized cache not present")

    part1 = tmp_path / "part1.mp4"
    subprocess.run(
        [ffmpeg_exe, "-y", "-f", "lavfi", "-i", "color=c=green:s=360x640:d=1.0:r=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(part1)],
        check=True,
        capture_output=True,
    )
    font_path = str(PROJECT_ROOT / "assets" / "fonts" / "bahnschrift.ttf")
    job = {
        "fps": 30,
        "face_mode": "stylized",
        "celebration_closeup": {
            "enabled": True,
            "transition": "wipe",
            "t_goal": 0.3,
            "t_cut": 0.5,
            "closeup_duration_sec": 0.6,
            "use_animated_lower_third": True,
            "keep_scorebug_in_closeup": True,
            "scorer_id": "olise",
            "scorer_name": "MICHAEL OLISE",
            "number": 17,
            "club_id": "bayern_muenchen",
            "club_display_name": "FC Bayern München",
            "kit_id": "home",
            "score_display": "1 : 0",
            "minute_str": "45:00",
            "distance_m": 11.0,
            "finish_label": "ELFMETER",
            "brand_tag": "@OVERTURBO",
            "badge_mode": "stylized",
            "aspect_ratio": "9:16",
            "out_w": 360,
            "out_h": 640,
        },
        "ui_elements": [
            {
                "type": "drawtext",
                "sub_type": "creator_clock",
                "fontfile": font_path,
                "text": "%{eif\\:floor((2700+t)/60)\\:d\\:2}\\:%{eif\\:floor(2700+t-60*floor((2700+t)/60))\\:d\\:2}",
                "fontcolor": "white",
                "fontsize": "20",
                "x": "20",
                "y": "20",
            },
            {
                "type": "drawtext",
                "sub_type": "creator_score_sep",
                "fontfile": font_path,
                "text": ":",
                "fontcolor": "#B4BECF",
                "fontsize": "20",
                "x": "180-(text_w/2)",
                "y": "20",
            },
            {
                "type": "drawtext",
                "sub_type": "home_score",
                "fontfile": font_path,
                "text": "1",
                "fontcolor": "white",
                "fontsize": "20",
                "x": "160-(text_w/2)",
                "y": "20",
                "enable": "gte(t, 0.3)",
            },
            {
                "type": "drawtext",
                "sub_type": "away_score",
                "fontfile": font_path,
                "text": "0",
                "fontcolor": "white",
                "fontsize": "20",
                "x": "200-(text_w/2)",
                "y": "20",
            },
        ],
    }

    res = apply_celebration_closeup_postpass(ffmpeg_exe, str(part1), job, paths_cfg)
    assert res["applied"] is True
    assert part1.stat().st_size > 1000

