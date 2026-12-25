"""Unit tests for opt-in fakeshoot_l / fakeshoot_r wiring in resolve_skill_step."""
from __future__ import annotations

import math
import pytest

from engine.pipeline.playbook_helpers import compute_relative_turn_view, get_octant_distance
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

    # At peak (~index 4 of 12, t~0.44s), ball sits cleanly IN FRONT of plant foot (y < 980 in CAM_back)
    # and slightly on the faking-foot side (not underneath the plant foot!)
    assert float(seg_l[4]["y"]) < 972.0 and float(seg_r[4]["y"]) < 972.0
    assert float(seg_l[4]["x"]) < 1280.0 and float(seg_r[4]["x"]) > 1280.0

    # At exit (F40), fakeshoot_l pushes ball right (+x), fakeshoot_r pushes ball left (-x), mirror-symmetric
    dx_l = float(seg_l[-1]["x"]) - 1280.0
    dx_r = float(seg_r[-1]["x"]) - 1280.0
    assert dx_l > 12.0, f"Expected fakeshoot_l ball exit right (+x), got dx={dx_l}"
    assert dx_r < -12.0, f"Expected fakeshoot_r ball exit left (-x), got dx={dx_r}"
    assert abs(dx_l + dx_r) < 1.0, f"Expected mirror symmetry, got dx_l={dx_l}, dx_r={dx_r}"

    # 3. Grounded player cut-step displacement from F15..F40 (0px at F15, non-zero & mirror-symmetric at F40)
    routes_l = act_l.get("routes") or []
    routes_r = act_r.get("routes") or []
    assert len(routes_l) >= 3 and float(routes_l[1]["x"]) == 0.0 and float(routes_l[-1]["x"]) > 5.0
    assert len(routes_r) >= 3 and float(routes_r[1]["x"]) == 0.0 and float(routes_r[-1]["x"]) < -5.0
    assert abs(float(routes_l[-1]["x"]) + float(routes_r[-1]["x"])) < 0.5

    # 4. No artificial brake to ~0 at F40 (last step speed > 10 px/s) and NO rot reset into next segment
    last_vx_l = (float(seg_l[-1]["x"]) - float(seg_l[-2]["x"])) / max(1e-4, float(seg_l[-1]["t"]) - float(seg_l[-2]["t"]))
    assert last_vx_l > 10.0, f"Expected non-zero exit speed at F40, got {last_vx_l:.2f} px/s"
    rot_end_0 = float(ball_l["mode_timeline"][0]["anim"]["rot"][-1]["r"])
    rot_start_1 = float(ball_l["mode_timeline"][1]["anim"]["rot"][0]["r"])
    assert abs(rot_end_0 - rot_start_1) < 1.0, f"Ball rot reset detected: {rot_end_0} -> {rot_start_1}"


def test_fakeshoot_l_carry_finish_celebration_no_view_snaps():
    """Verifies realistic fakeshoot_l -> carry (CAM_side_right) -> finish -> celebration turn without 45° snap."""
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
                "skill_type": "fakeshoot_l",
                "start_pos": {"x": 1280.0, "y": 980.0},
                "view_override": "CAM_back",
            },
            {
                "step_type": "carry",
                "actor": "musiala",
                "target_pos": {"x": 1385.0, "y": 970.0},
            },
            {
                "step_type": "finish",
                "actor": "musiala",
                "finish_type": "power",
                "finish_target": "goal_right_corner",
                "outcome": "goal",
            },
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    st = next(e for e in tl["entities"] if e.get("player_id") == "musiala")
    acts = [(a.get("action_id"), a.get("view")) for a in st["actions"]]

    # Carry after fakeshoot_l (jog or fast_run) must run in CAM_side_right (matching F40 exit!)
    carry_views = [v for aid, v in acts if aid in ("fast_run", "jog")]
    assert carry_views and carry_views[0] == "CAM_side_right", f"Expected carry in CAM_side_right, got {acts}"

    # No 90-deg view snap between carry (CAM_side_right) and finish (must be CAM_back_right, octant dist <= 1)
    shot_idx = next(i for i, (aid, _) in enumerate(acts) if "powershot" in str(aid))
    shot_view = acts[shot_idx][1]
    assert shot_view == "CAM_back_right", f"Expected CAM_back_right (45° from CAM_side_right), got {shot_view}"
    assert get_octant_distance(carry_views[0], shot_view) <= 1

    # Celebration turn after powershot_r must keep powershot_r's exact view (no snap to CAM_back!)
    turn_after = [(aid, v) for aid, v in acts[shot_idx + 1:] if "turn_to_run" in str(aid)]
    if turn_after:
        assert turn_after[0][1] == shot_view, f"Celebration turn snapped from {shot_view} to {turn_after[0][1]}"

    # Continuous ball rot AND monotonic forward motion (no pullback!) across carry -> finish windup
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    mt = ball["mode_timeline"]
    assert len(mt) >= 3
    for i in range(2):
        r_end = float(mt[i]["anim"]["rot"][-1]["r"])
        r_next = float(mt[i + 1]["anim"]["rot"][0]["r"])
        assert abs(r_end - r_next) < 1.0, f"Ball rot reset at seg {i}->{i+1}: {r_end} -> {r_next}"

    carry_pts = mt[1]["anim"]["pos"]
    for j in range(len(carry_pts) - 1):
        dx = float(carry_pts[j + 1]["x"]) - float(carry_pts[j]["x"])
        assert dx >= -0.25, f"Ball pullback during carry at key {j}: dx={dx:.2f} ({carry_pts[j]} -> {carry_pts[j+1]})"
    # Wind-up roll into shot contact must also keep rolling right (+x), not pull backwards!
    windup_pts = mt[2]["anim"]["pos"]
    assert float(windup_pts[-1]["x"]) >= float(windup_pts[0]["x"]) - 0.25, (
        f"Ball pulled backwards during shot windup: {windup_pts[0]} -> {windup_pts[-1]}"
    )


def test_fakeshoot_r_mirror_carry_finish_no_pullback_and_no_90deg_snap():
    """Mirror parity for fakeshoot_r: CAM_back -> CAM_side_left carry -> CAM_back_left finish, no pullback."""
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
                "skill_type": "fakeshoot_r",
                "start_pos": {"x": 1280.0, "y": 980.0},
                "view_override": "CAM_back",
            },
            {
                "step_type": "carry",
                "actor": "musiala",
                "target_pos": {"x": 1175.0, "y": 970.0},
            },
            {
                "step_type": "finish",
                "actor": "musiala",
                "finish_type": "power",
                "finish_foot": "left",
                "finish_target": "goal_left_corner",
                "outcome": "goal",
            },
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    st = next(e for e in tl["entities"] if e.get("player_id") == "musiala")
    acts = [(a.get("action_id"), a.get("view")) for a in st["actions"]]

    carry_views = [v for aid, v in acts if aid in ("fast_run", "jog")]
    assert carry_views and carry_views[0] == "CAM_side_left", f"Expected carry in CAM_side_left, got {acts}"

    shot_idx = next(i for i, (aid, _) in enumerate(acts) if "powershot" in str(aid))
    shot_view = acts[shot_idx][1]
    assert shot_view == "CAM_back_left", f"Expected CAM_back_left (45° from CAM_side_left), got {shot_view}"
    assert get_octant_distance(carry_views[0], shot_view) <= 1

    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    mt = ball["mode_timeline"]
    carry_pts = mt[1]["anim"]["pos"]
    for j in range(len(carry_pts) - 1):
        dx = float(carry_pts[j + 1]["x"]) - float(carry_pts[j]["x"])
        assert dx <= 0.25, f"Ball pullback during left carry at key {j}: dx={dx:.2f}"
    windup_pts = mt[2]["anim"]["pos"]
    assert float(windup_pts[-1]["x"]) <= float(windup_pts[0]["x"]) + 0.25, (
        f"Ball pulled backwards during left shot windup: {windup_pts[0]} -> {windup_pts[-1]}"
    )
