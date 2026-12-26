"""Unit tests for Runde 1 (ACT12 audit fixes: rebound handoff, carry anchor, face-ball/idle coalescing, matchup/hub bounds)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from config.path_resolver import load_paths_config
from pipeline.core.background import resolve_background
from pipeline.core.pitch import Pitch
from pipeline.resolvers.open_play.track_converter import convert_player_tracks_to_steps


def _make_side_away_pitch() -> Pitch:
    bg_ctx = resolve_background(
        {"view_id": "side_view", "original_view_id": "side_view", "goal_side": "away"},
        load_paths_config(ROOT / "config" / "paths_config.json"),
    )
    return Pitch(bg_ctx=bg_ctx)


def test_rebound_handoff_foreign_run_pass_and_striker_finish():
    """Foreign rebound: p1 runs to rebound pos + passes to p2 -> p2 runs + finishes without losing p1 actions or double-running."""
    pitch = _make_side_away_pitch()
    tracks = {
        "p1": {
            "player_id": "chukwuemeka",
            "role": "passer",
            "spawn_pos": {"x": 1820.3, "y": 739.1},
            "actions": [
                {
                    "action_type": "flank",
                    "target_pos": {"x": 1760.1, "y": 868.7},
                    "target_actor": "p2",
                    "pass_style": "cross",
                },
                {
                    "action_type": "run",
                    "target_pos": {"x": 1934.6, "y": 781.6},
                    "speed": 5.5,
                },
                {
                    "action_type": "pass",
                    "target_pos": {"x": 1926.4, "y": 884.1},
                    "target_actor": "p2",
                    "pass_style": "through_ball",
                },
            ],
        },
        "p2": {
            "player_id": "schlotterbeck",
            "role": "striker",
            "spawn_pos": {"x": 1482.8, "y": 849.0},
            "actions": [
                {
                    "action_type": "run",
                    "target_pos": {"x": 1760.1, "y": 868.7},
                    "speed": 6.5,
                },
                {
                    "action_type": "finish",
                    "target_pos": {"x": 1934.6, "y": 781.6},
                    "finish_type": "header",
                    "outcome": "gk_block",
                },
                {
                    "action_type": "run",
                    "target_pos": {"x": 1926.4, "y": 884.1},
                    "speed": 5.5,
                },
                {
                    "action_type": "finish",
                    "finish_type": "volley",
                    "outcome": "goal",
                },
            ],
        },
    }

    steps = convert_player_tracks_to_steps(tracks, pitch)
    sig = [(s.step_type, s.actor) for s in steps]
    assert sig == [
        ("flank", "chukwuemeka"),
        ("finish", "schlotterbeck"),
        ("run", "chukwuemeka"),
        ("pass", "chukwuemeka"),
        ("finish", "schlotterbeck"),
    ], f"Unexpected step chain: {sig}"

    # p1 run targets rebound spot; p1 pass targets p2's synchronized run destination (no separate duplicate p2 run step)
    p1_run = steps[2]
    p1_pass = steps[3]
    p2_fin = steps[4]
    assert math.hypot(p1_run.target_pos[0] - 1934.6, p1_run.target_pos[1] - 781.6) < 1.0
    assert p1_pass.secondary_actor == "schlotterbeck"
    assert p1_pass.pass_style == "through_ball"
    assert math.hypot(p1_pass.target_pos[0] - 1926.4, p1_pass.target_pos[1] - 884.1) < 1.0
    assert math.hypot(p2_fin.start_pos[0] - 1926.4, p2_fin.start_pos[1] - 884.1) < 1.0


def test_rebound_handoff_preserves_genuine_self_rebound():
    """Self-rebound stays on cur_k when cur_k runs directly to rebound_pos and no other track passes back."""
    pitch = _make_side_away_pitch()
    tracks = {
        "p1": {
            "player_id": "chukwuemeka",
            "role": "passer",
            "spawn_pos": {"x": 1820.0, "y": 740.0},
            "actions": [
                {
                    "action_type": "flank",
                    "target_pos": {"x": 1760.0, "y": 868.0},
                    "target_actor": "p2",
                    "pass_style": "cross",
                },
                {
                    # Unrelated drift far from rebound spot, no pass back to p2
                    "action_type": "run",
                    "target_pos": {"x": 1700.0, "y": 720.0},
                    "speed": 5.0,
                },
            ],
        },
        "p2": {
            "player_id": "schlotterbeck",
            "role": "striker",
            "spawn_pos": {"x": 1500.0, "y": 850.0},
            "actions": [
                {
                    "action_type": "run",
                    "target_pos": {"x": 1760.0, "y": 868.0},
                    "speed": 6.5,
                },
                {
                    "action_type": "finish",
                    "target_pos": {"x": 1910.0, "y": 860.0},
                    "finish_type": "header",
                    "outcome": "gk_block",
                },
                {
                    "action_type": "run",
                    "target_pos": {"x": 1910.0, "y": 860.0},
                    "speed": 6.0,
                },
                {
                    "action_type": "finish",
                    "finish_type": "volley",
                    "outcome": "goal",
                },
            ],
        },
    }

    steps = convert_player_tracks_to_steps(tracks, pitch)
    sig = [(s.step_type, s.actor) for s in steps]
    assert sig == [
        ("flank", "chukwuemeka"),
        ("finish", "schlotterbeck"),
        ("run", "schlotterbeck"),
        ("finish", "schlotterbeck"),
    ], f"Self-rebound should stay on schlotterbeck, got: {sig}"


def test_carry_after_fakeshoot_anchors_to_actual_carrier_pos_no_teleport_and_side_view():
    """Carry following an in-place fakeshoot_l uses actual carrier pos (no +208px ball teleport, realistic dur, CAM_side_right)."""
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb_data = {
        "playbook_type": "open_play",
        "view": "side_view:away",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "home_team": "borussia_dortmund",
        "away_team": "bayern_muenchen",
        "attacking_team": "borussia_dortmund",
        "defending_team": "bayern_muenchen",
        "home_kit": "home",
        "away_kit": "away",
        "use_eight_way": True,
        "ambient_crowd": "off",
        "defense_mode": "auto",
        "player_tracks": {
            "p1": {
                "player_id": "chukwuemeka",
                "role": "passer",
                "team_role": "attack",
                "spawn_pos": {"x": 1387.3, "y": 766.2},
                "actions": [
                    {"action_type": "carry", "target_pos": {"x": 1604.8, "y": 742.7}, "speed": 6.5, "turn_transition": "none"},
                    {"action_type": "skill", "skill_type": "fakeshoot_l", "target_pos": {"x": 1820.3, "y": 739.1}},
                    {"action_type": "carry", "target_pos": {"x": 1820.3, "y": 739.1}, "speed": 6.5, "turn_transition": "none"},
                    {"action_type": "finish", "finish_type": "powershot", "outcome": "goal"},
                ],
            }
        },
    }

    tl = generate_timeline_from_playbook(pb_data)
    p1 = next(e for e in tl["entities"] if e["entity_id"] == "player_chukwuemeka")
    # Find the fast_run immediately after fakeshoot_l
    acts = p1["actions"]
    fs_idx = next(i for i, a in enumerate(acts) if a["action_id"] == "fakeshoot_l")
    post_run = next(a for a in acts[fs_idx + 1:] if a["action_id"] in ("fast_run", "jog", "run"))

    assert float(post_run["duration_sec"]) > 0.8, f"Expected realistic carry duration (>0.8s), got {post_run['duration_sec']}"
    assert post_run["view"] == "CAM_side_right", f"Expected CAM_side_right on horizontal carry, got {post_run['view']}"

    # Check ball continuity right after fakeshoot_l (no +208px teleport!)
    ball_segs = tl["props"][0]["mode_timeline"]
    t_fs_end = sum(float(a["duration_sec"]) for a in acts[: fs_idx + 1])
    seg_before = min(ball_segs, key=lambda m: abs(float(m["t_end"]) - t_fs_end))
    seg_after = min(ball_segs, key=lambda m: abs(float(m["t_start"]) - t_fs_end))
    p_before = seg_before["anim"]["pos"][-1]
    p_after = seg_after["anim"]["pos"][0]
    jump_px = math.hypot(float(p_after["x"]) - float(p_before["x"]), float(p_after["y"]) - float(p_before["y"]))
    assert jump_px < 35.0, f"Ball teleported by {jump_px:.1f} px after fakeshoot_l!"
