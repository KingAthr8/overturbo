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


def test_face_the_ball_uses_ground_y_not_airborne_screen_y():
    """High airborne cross (screen y < player_y, ground_y > player_y) must not flip trailing idle to CAM_back."""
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
                "spawn_pos": {"x": 1820.3, "y": 739.1},
                "actions": [
                    {
                        "action_type": "flank",
                        "target_pos": {"x": 1760.1, "y": 868.7},
                        "target_actor": "p2",
                        "pass_style": "cross",
                        "flank_type": "high_cross",
                    }
                ],
            },
            "p2": {
                "player_id": "schlotterbeck",
                "role": "striker",
                "team_role": "attack",
                "spawn_pos": {"x": 1760.1, "y": 868.7},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "header",
                        "outcome": "goal",
                    }
                ],
            },
        },
    }

    tl = generate_timeline_from_playbook(pb_data)
    p1 = next(e for e in tl["entities"] if e["entity_id"] == "player_chukwuemeka")
    tail_idles = [a for a in p1["actions"] if a["action_id"] == "idle"]
    assert tail_idles, "Expected trailing idle on passer after cross"
    assert tail_idles[-1]["view"] != "CAM_back", (
        f"High cross airborne y should not flip passer trailing idle to CAM_back, got {tail_idles[-1]['view']}"
    )


def test_smoothed_bridge_idles_not_duplicated_across_face_ball_and_resmooth():
    """_smooth_ambient_action_views -> apply_face_the_ball_to_idle_actions -> _smooth_ambient_action_views produces zero consecutive identical idle blocks."""
    from pipeline.resolvers.ambient_actors import _smooth_ambient_action_views
    from pipeline.resolvers.open_play.primitives import apply_face_the_ball_to_idle_actions

    actions = [
        {
            "action_id": "idle",
            "duration_sec": 2.387,
            "view": "CAM_back_left",
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.387, "x": 0.0, "y": 0.0}],
        },
        {
            "action_id": "fast_run",
            "duration_sec": 1.505,
            "view": "CAM_side_right",
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.505, "x": 279.7, "y": 20.0}],
        },
    ]

    smoothed_1 = _smooth_ambient_action_views(actions, allow_split=True)
    ent = {
        "entity_id": "defender_matchup_0",
        "entity_type": "player",
        "player_id": "tah",
        "is_defender_matchup": True,
        "spawn_offset": {"x": 1509.08, "y": 854.55},
        "view": smoothed_1[0]["view"],
        "actions": smoothed_1,
    }
    ball_kfs = [
        {"t": 0.0, "x": 1420.0, "y": 765.0},
        {"t": 1.5, "x": 1610.0, "y": 760.0},
        {"t": 2.5, "x": 1800.0, "y": 745.0},
    ]
    apply_face_the_ball_to_idle_actions([ent], ball_kfs, camera_view="side_view", use_eight_way=True)
    smoothed_2 = _smooth_ambient_action_views(ent["actions"], allow_split=True)

    # No consecutive identical (idle, view) blocks
    for a, b in zip(smoothed_2, smoothed_2[1:]):
        assert not (a["action_id"] == "idle" and b["action_id"] == "idle" and a["view"] == b["view"]), (
            f"Found duplicate consecutive idle block: {smoothed_2}"
        )
    # Total duration strictly preserved
    tot_dur = round(sum(float(a["duration_sec"]) for a in smoothed_2), 3)
    assert abs(tot_dur - (2.387 + 1.505)) < 0.005


def test_defender_matchup_aligns_t0_and_splits_stationary_tail():
    """defender_matchup must not spike on first post-reaction segment and must split long stationary tail into idle."""
    from pipeline.resolvers.defender_matchup import (
        DefenderMatchup,
        build_defender_matchup_entity,
        MAX_FAST_RUN_SPEED_MPS,
    )

    pitch = _make_side_away_pitch()
    # Target attacker sprints from t=0..3.0s, then stands still from t=3.0..6.5s
    target_ent = {
        "entity_id": "player_chukwuemeka",
        "entity_type": "player",
        "player_id": "chukwuemeka",
        "role": "passer",
        "spawn_offset": {"x": 1387.3, "y": 766.2},
        "view": "CAM_side_right",
        "actions": [
            {
                "action_id": "fast_run",
                "duration_sec": 3.0,
                "view": "CAM_side_right",
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 3.0, "x": 433.0, "y": -27.0}],
            },
            {
                "action_id": "idle",
                "duration_sec": 3.565,
                "view": "CAM_side_right",
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 3.565, "x": 0.0, "y": 0.0}],
            },
        ],
    }

    m = DefenderMatchup(target_role="passer", mode="chase_trailing", defender_id="laimer")
    ent, _ = build_defender_matchup_entity(
        matchup=m,
        entities=[target_ent],
        pitch=pitch,
        duration_sec=6.565,
        defending_club="bayern_muenchen",
        defending_kit="away",
        used_player_ids={"chukwuemeka"},
        goal_x=52.5,
        is_front=False,
        view_id="side_view",
        t_goal=6.565,
        matchup_index=1,
    )
    assert ent is not None
    acts = ent["actions"]
    run_acts = [a for a in acts if a["action_id"] == "fast_run"]
    assert run_acts, f"Expected fast_run in matchup actions: {acts}"
    run_a = run_acts[0]
    rts = run_a["routes"]
    assert len(rts) >= 2

    # 1. Check first segment speed in world meters/sec (no 19.9 m/s spike!)
    sx0, sy0 = float(ent["spawn_offset"]["x"]), float(ent["spawn_offset"]["y"])
    lx0, ly0 = pitch.screen_to_logical(sx0 + rts[0]["x"], sy0 + rts[0]["y"])
    lx1, ly1 = pitch.screen_to_logical(sx0 + rts[1]["x"], sy0 + rts[1]["y"])
    dt0 = max(1e-4, float(rts[1]["t"]) - float(rts[0]["t"]))
    v0_mps = math.hypot(lx1 - lx0, ly1 - ly0) / dt0
    assert v0_mps <= MAX_FAST_RUN_SPEED_MPS + 1.2, f"First matchup segment spiked to {v0_mps:.2f} m/s"

    # 2. Check stationary tail was split into a trailing idle (not 3s of standing inside fast_run)
    run_idx = acts.index(run_a)
    assert run_idx + 1 < len(acts) and acts[run_idx + 1]["action_id"] == "idle", (
        f"Expected stationary tail split into idle after fast_run, got {[a['action_id'] for a in acts]}"
    )
    assert float(acts[run_idx + 1]["duration_sec"]) >= 1.5, (
        f"Expected substantial trailing idle after attacker stops, got {acts[run_idx + 1]['duration_sec']}"
    )


def test_action_hubs_bounds_short_core_cruise_peak_while_preserving_exact_displacement():
    """_apply_smooth_run_kinematics must bound peak/avg <= 1.18 on short run_core while preserving exact (dx, dy) and duration."""
    from pipeline.core.action_hubs import _apply_smooth_run_kinematics

    # Reproduces Schlotterbeck's tight rebound window: 0.267 + 0.155 + 0.267 = 0.689s, 167px total
    actions = [
        {
            "action_id": "bind_idle_to_run",
            "duration_sec": 0.267,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.267, "x": 64.5, "y": 6.0}],
        },
        {
            "action_id": "fast_run",
            "duration_sec": 0.155,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.155, "x": 37.5, "y": 3.4}],
        },
        {
            "action_id": "bind_run_to_idle",
            "duration_sec": 0.267,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.267, "x": 64.2, "y": 6.0}],
        },
    ]
    orig_dx = sum(a["routes"][-1]["x"] for a in actions)
    orig_dy = sum(a["routes"][-1]["y"] for a in actions)
    orig_dur = sum(a["duration_sec"] for a in actions)
    orig_dist = math.hypot(orig_dx, orig_dy)
    avg_px_s = orig_dist / orig_dur

    _apply_smooth_run_kinematics(actions)

    new_dx = sum(a["routes"][-1]["x"] for a in actions)
    new_dy = sum(a["routes"][-1]["y"] for a in actions)
    new_dur = sum(a["duration_sec"] for a in actions)
    assert abs(new_dx - orig_dx) < 0.05
    assert abs(new_dy - orig_dy) < 0.05
    assert abs(new_dur - orig_dur) < 1e-6

    max_v = 0.0
    for a in actions:
        rts = a["routes"]
        for r0, r1 in zip(rts, rts[1:]):
            dt = r1["t"] - r0["t"]
            if dt > 1e-6:
                v = math.hypot(r1["x"] - r0["x"], r1["y"] - r0["y"]) / dt
                max_v = max(max_v, v)

    ratio = max_v / avg_px_s
    assert ratio <= 1.18, f"Expected peak/avg <= 1.18, got {ratio:.3f} (max_v={max_v:.1f}, avg={avg_px_s:.1f})"
