"""Regression tests for front_to_side_celeb (camera follow, continuous clock, lower third) & synchronized lower-third out-fade."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = PROJECT_ROOT / "engine"
for p in (PROJECT_ROOT, ENGINE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_deadball_side_celebration_camera_resolves_player_id_and_follows_shooter():
    """
    When goal_event.scorer_id is a player_id ('olise') while the layer's entity_id is
    'player_shooter', _apply_side_view_celebration_zoom must map 'olise' -> 'player_shooter'
    and dynamically track the running shooter instead of staying static at (720, 1225).
    """
    from pipeline.timeline_to_composite import _apply_side_view_celebration_zoom

    job = {}
    bg_ctx = {"view_id": "side_view", "canvas": {"w": 2560, "h": 1440}}
    render = {
        "aspect_ratio": "9:16",
        "is_deadball_celebration": True,
        "goal_event": {
            "is_goal": True,
            "t_goal": 0.0,
            "scorer_id": "olise",
            "scoring_player": "olise",
        },
    }
    timeline = {
        "is_deadball_celebration": True,
        "entities": [
            {"entity_id": "player_shooter", "player_id": "olise", "actions": [{"action_id": "fast_run", "duration_sec": 3.0}]}
        ],
    }
    all_layers = [
        {
            "entity_id": "player_shooter",
            "player_id": "olise",
            "t_start": 0.0,
            "t_end": 3.0,
            "anim": {
                "pos": [
                    {"t": 0.0, "x": 1726.6, "y": 902.1},
                    {"t": 1.5, "x": 1820.0, "y": 920.0},
                    {"t": 3.0, "x": 1910.0, "y": 935.0},
                ]
            },
        }
    ]

    _apply_side_view_celebration_zoom(
        job=job,
        bg_ctx=bg_ctx,
        render=render,
        timeline=timeline,
        all_layers=all_layers,
        duration_sec=3.0,
        out_w=1440,
        out_h=2560,
    )

    cam = job["camera"]
    pos_kfs = cam["anim"]["pos"]
    assert len(pos_kfs) >= 4, "Deadball celebration camera must smoothly sample shooter path"
    assert pos_kfs[0]["x"] == pytest.approx(1726.6, abs=1.0)
    assert pos_kfs[-1]["x"] == pytest.approx(1910.0, abs=1.0)
    assert pos_kfs[-1]["x"] > pos_kfs[0]["x"] + 100.0, "Camera must follow moving shooter, not stay static!"


def test_deadball_side_celebration_continuous_clock_and_lower_third_t_start():
    """
    trim_timeline_for_deadball_side_celebration must:
      1) Shift creator_clock base seconds so clock continues seamlessly (e.g. 2704.133+t -> 45:04, not 45:00).
      2) Reset goal_lower_third t_start=0.0 (not 4.783s past clip end!) and enable='between(t, 0.0, ...)'.
      3) Drop expired creator_goal_flash from Segment 1.
    """
    from pipeline.playbook_helpers import trim_timeline_for_deadball_side_celebration

    tl = {
        "render": {"duration_sec": 7.53, "fps": 30},
        "goal_event": {"is_goal": True, "t_goal": 3.683, "scorer_id": "olise"},
        "props": [],
        "entities": [],
        "ui_elements": [
            {
                "type": "drawtext",
                "sub_type": "creator_clock",
                "text": "%{eif\\:floor((2700+t)/60)\\:d\\:2}\\:%{eif\\:floor(2700+t-60*floor((2700+t)/60))\\:d\\:2}",
            },
            {
                "type": "overlay",
                "sub_type": "creator_goal_flash",
                "t_start": 1.0,
                "enable": "between(t,1.0,2.5)",
            },
            {
                "type": "overlay",
                "sub_type": "goal_lower_third",
                "t_start": 4.783,
                "enable": "between(t,4.783,7.53)",
            },
        ],
    }

    trimmed = trim_timeline_for_deadball_side_celebration(tl)
    ui = trimmed["ui_elements"]

    # 1. Clock shifted forward (t_start = 3.683 + 0.65 = 4.333 -> clock_shift = 4.133 -> 2704.133+t)
    clock_el = next(e for e in ui if e.get("sub_type") == "creator_clock")
    assert "2700+t" not in clock_el["text"], f"Clock reset to 45:00! {clock_el['text']}"
    assert "2704.133+t" in clock_el["text"]

    # 2. Lower third starts at t_start=0.0 (visible immediately after White-Flash!)
    lt_el = next(e for e in ui if e.get("sub_type") == "goal_lower_third")
    assert lt_el["t_start"] == 0.0
    assert lt_el["enable"].startswith("between(t, 0.0,")

    # 3. Expired goal flash removed
    assert not any(e.get("sub_type") == "creator_goal_flash" for e in ui)


def test_creator_lower_third_out_fade_is_synchronized_no_empty_box(tmp_path):
    """Frame 105 must be fully transparent (alpha=0) and text fades together with the box in frames 94..105."""
    from pipeline.resolvers.ui_resolver import get_or_create_creator_lower_third_seq

    assets_root = tmp_path / "assets"
    (assets_root / "ui" / "broadcast_pack" / "cache").mkdir(parents=True)

    pat = get_or_create_creator_lower_third_seq(
        scorer_full_name="HARRY KANE",
        scoring_team="bayern_muenchen",
        club_accent_color="#DC052D",
        player_id="kane",
        player_number=9,
        score_display="2 : 0",
        time_str="67'",
        distance_m=16.5,
        finish_label="TOR",
        creator_brand_tag="@TEST",
        show_goal_distance=True,
        assets_root=assets_root,
        base_dir=PROJECT_ROOT,
        badge_mode="stylized",
    )
    seq_dir = pat.parent
    f93 = np.array(Image.open(seq_dir / "0093.png").convert("RGBA"))
    f100 = np.array(Image.open(seq_dir / "0100.png").convert("RGBA"))
    f105 = np.array(Image.open(seq_dir / "0105.png").convert("RGBA"))

    # Frame 105: completely invisible (no lingering empty box!)
    assert int(f105[:, :, 3].max()) == 0
    # Frame 100: visibly faded compared to hold frame 93, AND text region still has white/gold contrast
    assert float(f100[:, :, 3].mean()) < float(f93[:, :, 3].mean()) * 0.5
    text_patch_100 = f100[70:155, 165:700, :3]
    assert int(text_patch_100.max()) > 200, "Text disappeared before box finished fading out!"
