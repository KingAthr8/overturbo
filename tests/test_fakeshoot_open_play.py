"""Unit tests for opt-in fakeshoot_l / fakeshoot_r wiring in resolve_skill_step."""
from __future__ import annotations

import math
import pytest

from engine.pipeline.playbook_helpers import compute_relative_turn_view
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook


def test_compute_relative_turn_view_fakeshoot_matches_verified_f40_exit():
    # Verified on F40 sprites: fakeshoot_l cuts right (+2 octants), fakeshoot_r cuts left (-2 octants)
    assert compute_relative_turn_view("CAM_back", "fakeshoot_l") == "CAM_side_right"
    assert compute_relative_turn_view("CAM_back", "fakeshoot_r") == "CAM_side_left"
    assert compute_relative_turn_view("CAM_front", "fakeshoot_l") == "CAM_side_left"
    assert compute_relative_turn_view("CAM_front", "fakeshoot_r") == "CAM_side_right"
    assert compute_relative_turn_view("CAM_side_left", "fakeshoot_l") == "CAM_back"
    assert compute_relative_turn_view("CAM_side_left", "fakeshoot_r") == "CAM_front"


def test_fakeshoot_l_and_r_duration_mirror_ball_curve_and_exit_view():
    def _build(skill_id: str):
        pb = {
            "playbook_type": "open_play",
            "view": "front_view",
            "goal_side": "home",
            "aspect_ratio": "9:16",
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "attacking_team": "bayern_muenchen",
            "defending_team": "bayer_leverkusen",
            "cast": {"striker": "musiala", "gk": "flekken"},
            "steps": [
                {
                    "step_type": "skill",
                    "actor": "musiala",
                    "skill_type": skill_id,
                    "start_pos": {"x": 1280.0, "y": 980.0},
                    "view_override": "CAM_back",
                },
                {
                    "step_type": "finish",
                    "actor": "musiala",
                    "finish_type": "power",
                    "finish_target": "goal_left_corner",
                    "outcome": "goal",
                },
            ],
        }
        return generate_timeline_from_playbook(pb)

    tl_l = _build("fakeshoot_l")
    tl_r = _build("fakeshoot_r")

    st_l = next(e for e in tl_l["entities"] if e.get("player_id") == "musiala")
    st_r = next(e for e in tl_r["entities"] if e.get("player_id") == "musiala")

    act_l = next(a for a in st_l["actions"] if a.get("action_id") == "fakeshoot_l")
    act_r = next(a for a in st_r["actions"] if a.get("action_id") == "fakeshoot_r")

    # 1. Exact SSOT duration = 40 / 30 = 1.333s
    assert abs(float(act_l["duration_sec"]) - (40.0 / 30.0)) < 0.005
    assert abs(float(act_r["duration_sec"]) - (40.0 / 30.0)) < 0.005

    # 2. Ball stays close to player up to peak_fake_frame (15/40 = 0.375) and moves mirror-symmetrically after
    ball_l = next(p for p in tl_l["props"] if p.get("prop_entity_id") == "ball")
    ball_r = next(p for p in tl_r["props"] if p.get("prop_entity_id") == "ball")
    seg_l = ball_l["mode_timeline"][0]["anim"]["pos"]
    seg_r = ball_r["mode_timeline"][0]["anim"]["pos"]

    # At peak (~index 4 of 12, t~0.44s), displacement from 1280 is small (< 8px)
    assert abs(float(seg_l[4]["x"]) - 1280.0) < 8.0
    assert abs(float(seg_r[4]["x"]) - 1280.0) < 8.0

    # At exit (F40), fakeshoot_l pushes ball right (+x), fakeshoot_r pushes ball left (-x), mirror-symmetric
    dx_l = float(seg_l[-1]["x"]) - 1280.0
    dx_r = float(seg_r[-1]["x"]) - 1280.0
    assert dx_l > 12.0, f"Expected fakeshoot_l ball exit right (+x), got dx={dx_l}"
    assert dx_r < -12.0, f"Expected fakeshoot_r ball exit left (-x), got dx={dx_r}"
    assert abs(dx_l + dx_r) < 1.0, f"Expected mirror symmetry, got dx_l={dx_l}, dx_r={dx_r}"
