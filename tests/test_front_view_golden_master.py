"""
Unveränderliche Golden-Master-Baseline für front_view (home_goal_view).
Bündelt alle 10 bestehenden Kern-Suiten aus scratch/ für pytest:
1. test_dribble_and_turn_precision
2. test_ball_bounce_metrics
3. test_ball_rotation_direction
4. test_track_conversion
5. test_scissor_kick
6. test_goal_impact_and_rebound
7. test_turn_direction_and_no_perspective_prompt
8. test_open_play_sequence_suite
9. test_block_out_of_bounds_suite
10. test_save_modulation_suite
"""
import json
import math
import subprocess
import sys
from pathlib import Path
import pytest

pytestmark = pytest.mark.slow

from pipeline.core.common import normalize_view_id
from pipeline.playbook_models import (
    CornerCast,
    CornerPlaybook,
    FreekickCast,
    FreekickPlaybook,
    OpenPlayCast,
    OpenPlayPlaybook,
    PenaltyCast,
    PenaltyPlaybook,
    PlayStep,
    StepType,
    convert_legacy_to_steps,
)
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.resolvers.corner_timeline import build_corner_timeline
from pipeline.resolvers.freekick_timeline import build_freekick_timeline
from pipeline.resolvers.open_play_resolver import build_open_play_timeline
from pipeline.resolvers.open_play_steps import (
    convert_player_tracks_to_steps,
    execute_play_sequence,
)
from pipeline.resolvers.penalty_timeline import build_penalty_timeline
from pipeline.timeline_to_composite import _build_goal_and_net_layers


# =========================================================================
# 1. test_dribble_and_turn_precision.py
# =========================================================================
def test_fv_01_dribble_and_turn_precision(project_root: Path, pitch_front, bg_ctx_front):
    # [1] Asset Completeness Check
    turn_l_sr_dir = (
        project_root
        / "assets"
        / "actions"
        / "werder_bremen"
        / "home"
        / "weiser"
        / "turn_to_run_l"
        / "CAM_side_right"
    )
    if turn_l_sr_dir.exists():
        png_count = len(list(turn_l_sr_dir.glob("*.png")))
        assert png_count >= 30, f"Expected >= 30 frames in {turn_l_sr_dir}, found {png_count}"

    # [2] Full Open Play Sequence Check (Carry -> Turn -> Pass -> Turn -> Flank -> Volley)
    tracks = {
        "p1": {
            "player_id": "weiser",
            "role": "passer",
            "spawn_pos": {"x": 495.0, "y": 1155.0},
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 569.0, "y": 959.0}},
                {"action_type": "turn", "action_override": "turn_to_run_r", "duration": 0.7, "view_override": "CAM_side_right"},
                {"action_type": "pass", "target_actor": "p2", "pass_style": "through_ball", "target_pos": {"x": 1631.0, "y": 940.0}},
                {"action_type": "turn", "action_override": "turn_to_run_l", "duration": 0.7, "view_override": "CAM_back"},
                {"action_type": "run", "speed": 5.5, "target_pos": {"x": 724.0, "y": 807.0}},
                {"action_type": "finish", "finish_type": "volley", "finish_foot": "right", "outcome": "goal"},
            ],
        },
        "p2": {
            "player_id": "fullkrug",
            "role": "striker",
            "spawn_pos": {"x": 1831.0, "y": 943.0},
            "actions": [
                {"action_type": "run", "speed": 5.5, "target_pos": {"x": 1631.0, "y": 940.0}},
                {"action_type": "flank", "target_actor": "p1", "target_pos": {"x": 724.0, "y": 807.0}},
            ],
        },
    }

    steps = convert_player_tracks_to_steps(tracks, pitch_front)
    pb = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "home_goal_view",
            "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "outcome": "goal",
            "target": "goal_left_corner",
            "player_tracks": tracks,
        }
    )
    tl = execute_play_sequence(pb, steps, pitch_front, "home_goal_view", bg_ctx_front)

    ball_prop = [p for p in tl.get("props", []) if p.get("prop_entity_id") == "ball"][0]
    segs = ball_prop["mode_timeline"]

    # Check seamless transition Carry -> Turn (0.0px jump)
    carry_end = segs[0]["anim"]["pos"][-1]
    turn_start = segs[1]["anim"]["pos"][0]
    jump_carry_turn = math.hypot(carry_end["x"] - turn_start["x"], carry_end["y"] - turn_start["y"])
    assert jump_carry_turn < 0.05, f"Expected 0px jump between Carry and Turn, got {jump_carry_turn}px"

    # Check continuous positive velocity during Turn + turf hop
    turn_keys = segs[1]["anim"]["pos"]
    min_step_dist = min(
        math.hypot(turn_keys[k + 1]["x"] - turn_keys[k]["x"], turn_keys[k + 1]["ground_y"] - turn_keys[k]["ground_y"])
        for k in range(len(turn_keys) - 1)
    )
    max_turn_bounce = max(round(k["ground_y"] - k["y"], 2) for k in turn_keys)
    assert min_step_dist > 0.01, "Ball must never stall during turn!"
    assert max_turn_bounce > 0.5, "Expected subtle turf hop during turn exit push!"

    # Check zero windup slide before Weiser's pass (seg 2) and Füllkrug's flank (seg 4)
    w_pass_keys = segs[2]["anim"]["pos"]
    slide_pass = math.hypot(w_pass_keys[-1]["x"] - w_pass_keys[0]["x"], w_pass_keys[-1]["y"] - w_pass_keys[0]["y"])
    w_flank_keys = segs[4]["anim"]["pos"]
    slide_flank = math.hypot(w_flank_keys[-1]["x"] - w_flank_keys[0]["x"], w_flank_keys[-1]["y"] - w_flank_keys[0]["y"])
    assert slide_pass < 0.05, f"Expected 0px windup slide on pass, got {slide_pass}px"
    assert slide_flank < 0.05, f"Expected 0px windup slide on flank, got {slide_flank}px"

    # Check Weiser route accumulation invariance up to volley shot (first 6 actions)
    weiser_ent = next(e for e in tl["entities"] if e["player_id"] == "weiser")
    cur_x, cur_y = 495.0, 1155.0
    for a in weiser_ent["actions"][:6]:
        r_end = a["routes"][-1]
        cur_x += r_end["x"]
        cur_y += r_end["y"]
    volley_err = math.hypot(cur_x - 724.0, cur_y - 807.0)
    assert volley_err < 0.05, f"Expected Weiser at (724.0, 807.0), got ({cur_x}, {cur_y})"

    # [6] New template (Weiser Carry -> Turn -> Side-Right Carry -> Pass -> Füllkrug Carry -> Powershot)
    tracks_new = {
        "p1": {
            "player_id": "weiser",
            "role": "passer",
            "spawn_pos": {"x": 376.0, "y": 1138.0},
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 493.0, "y": 888.0}},
                {"action_type": "turn", "action_override": "turn_to_run_r", "duration": 0.7, "view_override": "CAM_side_right"},
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 853.0, "y": 900.0}, "view_override": "CAM_side_right"},
                {"action_type": "pass", "target_actor": "p2", "pass_style": "through_ball", "target_pos": {"x": 1261.0, "y": 871.0}},
            ],
        },
        "p2": {
            "player_id": "fullkrug",
            "role": "striker",
            "spawn_pos": {"x": 1270.0, "y": 1091.0},
            "actions": [
                {"action_type": "run", "speed": 4.5, "target_pos": {"x": 1261.0, "y": 871.0}},
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 1250.0, "y": 760.0}},
                {"action_type": "finish", "finish_type": "power", "finish_foot": "right", "outcome": "goal"},
            ],
        },
    }
    steps_new = convert_player_tracks_to_steps(tracks_new, pitch_front)
    pb_new = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "home_goal_view",
            "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "outcome": "goal",
            "target": "goal_left_corner",
            "player_tracks": tracks_new,
        }
    )
    tl_new = execute_play_sequence(pb_new, steps_new, pitch_front, "home_goal_view", bg_ctx_front)
    segs_new = [p for p in tl_new.get("props", []) if p.get("prop_entity_id") == "ball"][0]["mode_timeline"]

    t_end_turn = segs_new[1]["anim"]["pos"][-1]
    t_start_carry2 = segs_new[2]["anim"]["pos"][0]
    jump_turn_carry = math.hypot(t_end_turn["x"] - t_start_carry2["x"], t_end_turn["y"] - t_start_carry2["y"])
    min_y_side_right = min(k["y"] for k in segs_new[2]["anim"]["pos"])
    assert jump_turn_carry < 0.05, f"Expected 0px jump between Turn and Side-Right Carry, got {jump_turn_carry}px"
    assert min_y_side_right < 890.0, f"Expected CAM_side_right ball_y pulled up (<890.0), got {min_y_side_right}"

    # [7-8] Check zoom_strength=2.0 vs zoom_strength=3.5 and post-shot camera follow
    pb_z2 = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "home_goal_view",
            "aspect_ratio": "9:16",
            "zoom_strength": 2.0,
            "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "outcome": "goal",
            "target": "goal_left_corner",
            "player_tracks": tracks_new,
        }
    )
    pb_z35 = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "home_goal_view",
            "aspect_ratio": "9:16",
            "zoom_strength": 3.5,
            "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "outcome": "goal",
            "target": "goal_left_corner",
            "player_tracks": tracks_new,
        }
    )
    tl_z2 = execute_play_sequence(pb_z2, convert_player_tracks_to_steps(tracks_new, pitch_front), pitch_front, "home_goal_view", bg_ctx_front)
    tl_z35 = execute_play_sequence(pb_z35, convert_player_tracks_to_steps(tracks_new, pitch_front), pitch_front, "home_goal_view", bg_ctx_front)
    z2_vals = [kf["zoom"] for kf in tl_z2["camera_track"]]
    z35_vals = [kf["zoom"] for kf in tl_z35["camera_track"]]
    last_kf = tl_z2["camera_track"][-1]
    # Opening frame is clamped for wide passes (>600px) so passer & target stay framed; post-buildup reaches user zoom
    assert 2.0 in z2_vals and 3.5 in z35_vals, f"Expected zoom_strength 2.0 and 3.5 in tracks, got {z2_vals} and {z35_vals}"
    assert max(z35_vals) > max(z2_vals)
    assert last_kf.get("target_id") == "player_fullkrug" and last_kf.get("continuous_follow") is True


# =========================================================================
# 2. test_ball_bounce_metrics.py
# =========================================================================
def test_fv_02_ball_bounce_metrics(pitch_front, bg_ctx_front):
    tracks = {
        "p1": {
            "player_id": "weiser",
            "role": "passer",
            "spawn_pos": {"x": 495.0, "y": 1155.0},
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 569.0, "y": 959.0}},
                {"action_type": "turn", "action_override": "turn_to_run_r", "duration": 0.7, "view_override": "CAM_side_right"},
                {"action_type": "pass", "target_actor": "p2", "pass_style": "through_ball", "target_pos": {"x": 1631.0, "y": 940.0}},
            ],
        },
        "p2": {
            "player_id": "fullkrug",
            "role": "striker",
            "spawn_pos": {"x": 1831.0, "y": 943.0},
            "actions": [
                {"action_type": "run", "speed": 5.5, "target_pos": {"x": 1631.0, "y": 940.0}},
            ],
        },
    }
    steps = convert_player_tracks_to_steps(tracks, pitch_front)
    pb = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "home_goal_view",
            "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "outcome": "goal",
            "target": "goal_left_corner",
            "player_tracks": tracks,
        }
    )
    tl = execute_play_sequence(pb, steps, pitch_front, "home_goal_view", bg_ctx_front)
    ball_prop = [p for p in tl.get("props", []) if p.get("prop_entity_id") == "ball"][0]
    segs = ball_prop.get("mode_timeline", [])
    assert len(segs) >= 4, f"Expected at least 4 ball timeline segments, got {len(segs)}"
    for seg in segs:
        keys = seg.get("anim", {}).get("pos", [])
        assert len(keys) >= 2
        for k in keys:
            assert "ground_y" in k and "y" in k


# =========================================================================
# 3. test_ball_rotation_direction.py
# =========================================================================
def test_fv_03_ball_rotation_direction(pitch_front, bg_ctx_front):
    tracks = {
        "p1": {
            "player_id": "weiser",
            "role": "passer",
            "spawn_pos": {"x": 495.0, "y": 1155.0},
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 569.0, "y": 959.0}},
                {"action_type": "turn", "action_override": "turn_to_run_r", "duration": 0.7, "view_override": "CAM_side_right"},
                {"action_type": "pass", "target_actor": "p2", "pass_style": "through_ball", "target_pos": {"x": 1631.0, "y": 940.0}},
                {"action_type": "turn", "action_override": "turn_to_run_l", "duration": 0.7, "view_override": "CAM_back"},
                {"action_type": "run", "speed": 5.5, "target_pos": {"x": 724.0, "y": 807.0}},
                {"action_type": "finish", "finish_type": "volley", "finish_foot": "right", "outcome": "goal"},
            ],
        },
        "p2": {
            "player_id": "fullkrug",
            "role": "striker",
            "spawn_pos": {"x": 1831.0, "y": 943.0},
            "actions": [
                {"action_type": "run", "speed": 5.5, "target_pos": {"x": 1631.0, "y": 940.0}},
                {"action_type": "flank", "target_actor": "p1", "target_pos": {"x": 724.0, "y": 807.0}},
            ],
        },
    }
    steps = convert_player_tracks_to_steps(tracks, pitch_front)
    pb = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "home_goal_view",
            "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "outcome": "goal",
            "target": "goal_left_corner",
            "player_tracks": tracks,
        }
    )
    tl = execute_play_sequence(pb, steps, pitch_front, "home_goal_view", bg_ctx_front)
    ball_prop = tl.get("props", [])[0]
    mode_tl = ball_prop.get("mode_timeline", [])
    assert len(mode_tl) >= 6

    # Check left carry and turn_to_run_l negative rotation
    tracks_left = {
        "p1": {
            "player_id": "weiser",
            "role": "passer",
            "spawn_pos": {"x": 1600.0, "y": 1000.0},
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 1200.0, "y": 950.0}},
                {"action_type": "turn", "action_override": "turn_to_run_l", "duration": 0.7, "view_override": "CAM_side_left"},
            ],
        }
    }
    steps_l = convert_player_tracks_to_steps(tracks_left, pitch_front)
    pb_l = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "home_goal_view",
            "cast": {"passer": "weiser"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "player_tracks": tracks_left,
        }
    )
    tl_l = execute_play_sequence(pb_l, steps_l, pitch_front, "home_goal_view", bg_ctx_front)
    ball_l = tl_l.get("props", [])[0]
    for seg in ball_l.get("mode_timeline", []):
        anim = seg.get("anim", {})
        pos = anim.get("pos", [])
        rot = anim.get("rot", [])
        if not pos or not rot:
            continue
        dr = rot[-1]["r"] - rot[0]["r"]
        assert dr < 0.0, f"Expected dr < 0 for left movement, got {dr}"


# =========================================================================
# 4. test_track_conversion.py
# =========================================================================
def test_fv_04_track_conversion(pitch_front, bg_ctx_front):
    tracks = {
        "p1": {
            "player_id": "weiser",
            "role": "passer",
            "spawn_pos": {"x": 495.0, "y": 1155.0},
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 569.0, "y": 959.0}},
                {"action_type": "turn", "action_override": "turn_to_run_r", "duration": 0.7, "view_override": "CAM_side_right"},
                {"action_type": "pass", "target_actor": "p2", "pass_style": "through_ball", "target_pos": {"x": 1631.0, "y": 940.0}},
                {"action_type": "turn", "action_override": "turn_to_run_l", "duration": 0.7, "view_override": "CAM_back"},
                {"action_type": "run", "speed": 5.5, "target_pos": {"x": 724.0, "y": 807.0}},
                {"action_type": "finish", "finish_type": "volley", "finish_foot": "right", "outcome": "goal"},
            ],
        },
        "p2": {
            "player_id": "fullkrug",
            "role": "striker",
            "spawn_pos": {"x": 1831.0, "y": 943.0},
            "actions": [
                {"action_type": "run", "speed": 5.5, "target_pos": {"x": 1631.0, "y": 940.0}},
                {"action_type": "flank", "target_actor": "p1", "target_pos": {"x": 724.0, "y": 807.0}},
            ],
        },
    }
    steps = convert_player_tracks_to_steps(tracks, pitch_front)
    assert len(steps) == 6, f"Expected 6 converted steps, got {len(steps)}"
    pb = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "home_goal_view",
            "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "outcome": "goal",
            "target": "goal_left_corner",
            "player_tracks": tracks,
        }
    )
    tl = execute_play_sequence(pb, steps, pitch_front, "home_goal_view", bg_ctx_front)
    assert len(tl.get("entities", [])) >= 3


# =========================================================================
# 5. test_scissor_kick.py
# =========================================================================
def test_fv_05_scissor_kick():
    playbook_data = {
        "playbook_type": "open_play",
        "view": "home_goal_view",
        "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "player_tracks": {
            "p1": {
                "player_id": "weiser",
                "role": "passer",
                "spawn_pos": {"x": 135.0, "y": 964.0},
                "initial_view": "CAM_back",
                "actions": [
                    {
                        "action_type": "carry",
                        "action_override": "fast_run",
                        "speed": 6.5,
                        "target_pos": {"x": 269.0, "y": 742.0},
                    },
                    {
                        "action_type": "flank",
                        "target_actor": "p2",
                        "pass_style": "cross",
                        "flank_type": "high_cross",
                        "apex_height": 220.0,
                        "flight_dur": 1.65,
                        "target_sync": "receiver_run",
                        "target_pos": {"x": 1280.0, "y": 760.0},
                    },
                ],
            },
            "p2": {
                "player_id": "fullkrug",
                "role": "striker",
                "spawn_pos": {"x": 1250.0, "y": 950.0},
                "initial_view": "CAM_back",
                "actions": [
                    {
                        "action_type": "run",
                        "action_override": "fast_run",
                        "speed": 5.5,
                        "target_pos": {"x": 1280.0, "y": 760.0},
                    },
                    {
                        "action_type": "finish",
                        "finish_type": "scissor_kick",
                        "outcome": "goal",
                        "finish_target": "goal_left_corner",
                        "secondary_actor": "bredlow",
                    },
                ],
            },
        },
    }
    tl = generate_timeline_from_playbook(playbook_data)
    fullkrug = next(e for e in tl["entities"] if e["player_id"] == "fullkrug")
    act_ids = [(a["action_id"], a["view"]) for a in fullkrug["actions"]]
    assert any(aid == "fast_turn_180" and vw == "CAM_back" for aid, vw in act_ids), f"Missing fast_turn_180 in CAM_back: {act_ids}"
    assert any(aid.startswith("scissor_kick") and vw == "CAM_front" for aid, vw in act_ids), f"Missing scissor_kick in CAM_front: {act_ids}"


# =========================================================================
# 6. test_goal_impact_and_rebound.py
# =========================================================================
def test_fv_06_goal_impact_and_rebound(project_root: Path, pitch_front, bg_ctx_front):
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="home_goal_view",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast={"striker": "weiser", "gk": "bredlow"},
        steps=[
            PlayStep(step_type="run", actor="weiser", start_pos=(1280.0, 850.0), target_pos=(1280.0, 820.0), duration=1.0),
            PlayStep(step_type="finish", actor="weiser", secondary_actor="bredlow", finish_type="powershot", finish_target="goal_right_corner", outcome="goal"),
        ],
    )
    tl = execute_play_sequence(pb, pb.steps, pitch_front, "front_view", bg_ctx_front)

    assert tl.get("goal_event") is not None, "goal_event missing from timeline!"
    assert tl["goal_event"]["is_goal"] is True, "is_goal must be True"
    assert tl["goal_event"]["target"] == "goal_right_corner", "target must be goal_right_corner"

    ball_prop = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    flight_mode = None
    net_mode = None
    for m in ball_prop["mode_timeline"]:
        if m["z_index"] == 2900.0:
            flight_mode = m
        elif m["z_index"] == 1900.0:
            net_mode = m

    assert flight_mode is not None, "Flight mode not found"
    assert net_mode is not None, "Net mode not found"

    fk_last = flight_mode["anim"]["pos"][-1]
    nk_first = net_mode["anim"]["pos"][0]
    assert abs(fk_last["x"] - nk_first["x"]) < 1e-3, f"X mismatch at goal impact: {fk_last['x']} vs {nk_first['x']}"
    assert abs(fk_last["y"] - nk_first["y"]) < 1e-3, f"Y mismatch at goal impact: {fk_last['y']} vs {nk_first['y']}"

    ys = [k["y"] for k in net_mode["anim"]["pos"]]
    assert abs(min(ys) - 572.0) <= 0.5, f"Expected impact near 572.0, got {min(ys)}"
    assert max(ys) >= 686.0, f"Expected ground at >= 686.0, got {max(ys)}"

    ts = [k["t"] for k in net_mode["anim"]["pos"]]
    assert ts[0] == 0.0
    for i in range(len(ts) - 1):
        assert ts[i + 1] >= ts[i]  # duplicate t=0.3 seam keyframe shares identical y=623.46

    net_layers = _build_goal_and_net_layers(
        bg_view="front_view",
        assets_root=project_root / "assets",
        duration_sec=tl["duration_sec"],
        render_cfg=tl.get("render", {}),
        timeline=tl,
        prop_layers=[],
    )
    net_wobble_layer = next((l for l in net_layers if "net_wobble" in l.get("name", "")), None)
    assert net_wobble_layer is not None, "Net wobble layer NOT found in goal layers!"
    assert "top_right" in net_wobble_layer["name"]


# =========================================================================
# 7. test_turn_direction_and_no_perspective_prompt.py
# =========================================================================
def test_fv_07_turn_direction_and_no_perspective_prompt(pitch_front, bg_ctx_front):
    resolved_view = normalize_view_id("home_goal_view")

    # TEST 1: turn_to_run_r in CAM_back -> switches next action to CAM_side_right
    tracks_right = {
        "weiser": {
            "player_id": "weiser",
            "role": "winger",
            "label": "Weiser",
            "spawn_pos": {"x": 700, "y": 1050},
            "initial_view": "CAM_back",
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 750, "y": 950}},
                {"action_type": "turn", "action_override": "turn_to_run_r", "duration": 0.7},
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 950, "y": 950}},
                {"action_type": "finish", "finish_type": "power", "finish_target": "goal_right_corner", "outcome": "goal"},
            ],
        }
    }
    pb_right = OpenPlayPlaybook(playbook_type="open_play", view="home_goal_view", player_tracks=tracks_right)
    tl_right = execute_play_sequence(pb_right, [], pitch_front, resolved_view, bg_ctx_front)
    weiser_acts_r = next(e["actions"] for e in tl_right["entities"] if e.get("player_id") == "weiser")
    turn_act_r = next(a for a in weiser_acts_r if "turn" in a["action_id"] and "fast_run" not in a["action_id"])
    assert turn_act_r["action_id"] == "turn_to_run_r"
    assert turn_act_r["view"] == "CAM_back"
    assert weiser_acts_r[2]["view"] == "CAM_side_right"

    # TEST 2: turn_to_run_l in CAM_back -> switches next action to CAM_side_left
    tracks_left = {
        "weiser": {
            "player_id": "weiser",
            "role": "winger",
            "label": "Weiser",
            "spawn_pos": {"x": 700, "y": 1050},
            "initial_view": "CAM_back",
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 750, "y": 950}},
                {"action_type": "turn", "action_override": "turn_to_run_l", "duration": 0.7},
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 550, "y": 950}},
            ],
        }
    }
    pb_left = OpenPlayPlaybook(playbook_type="open_play", view="home_goal_view", player_tracks=tracks_left)
    tl_left = execute_play_sequence(pb_left, [], pitch_front, resolved_view, bg_ctx_front)
    weiser_acts_l = next(e["actions"] for e in tl_left["entities"] if e.get("player_id") == "weiser")
    turn_act_l = next(a for a in weiser_acts_l if "turn" in a["action_id"] and "fast_run" not in a["action_id"])
    assert turn_act_l["action_id"] == "turn_to_run_l"
    assert turn_act_l["view"] == "CAM_back"
    assert weiser_acts_l[2]["view"] == "CAM_side_left"

    # TEST 3: Explicit view_override on turn still executes turn in CAM_back
    tracks_override = {
        "weiser": {
            "player_id": "weiser",
            "spawn_pos": {"x": 700, "y": 1050},
            "initial_view": "CAM_back",
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 750, "y": 950}},
                {"action_type": "turn", "action_override": "turn_to_run_r", "view_override": "CAM_side_right", "duration": 0.7},
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 950, "y": 950}},
            ],
        }
    }
    pb_override = OpenPlayPlaybook(playbook_type="open_play", view="home_goal_view", player_tracks=tracks_override)
    tl_override = execute_play_sequence(pb_override, [], pitch_front, resolved_view, bg_ctx_front)
    weiser_acts_ov = next(e["actions"] for e in tl_override["entities"] if e.get("player_id") == "weiser")
    turn_act_ov = next(a for a in weiser_acts_ov if "turn" in a["action_id"] and "fast_run" not in a["action_id"])
    assert turn_act_ov["view"] == "CAM_back"
    assert weiser_acts_ov[2]["view"] == "CAM_side_right"

    # TEST 4: No turn keeps CAM_back
    tracks_no_turn = {
        "weiser": {
            "player_id": "weiser",
            "role": "winger",
            "label": "Weiser",
            "spawn_pos": {"x": 700, "y": 1050},
            "initial_view": "CAM_back",
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 750, "y": 950}},
                {"action_type": "run", "speed": 6.5, "target_pos": {"x": 950, "y": 800}},
                {"action_type": "finish", "finish_type": "power", "finish_target": "goal_right_corner", "outcome": "goal"},
            ],
        }
    }
    pb_no_turn = OpenPlayPlaybook(playbook_type="open_play", view="home_goal_view", player_tracks=tracks_no_turn)
    tl_no_turn = execute_play_sequence(pb_no_turn, [], pitch_front, resolved_view, bg_ctx_front)
    weiser_acts_nt = next(e["actions"] for e in tl_no_turn["entities"] if e.get("player_id") == "weiser")
    for i in range(3):
        assert weiser_acts_nt[i]["view"] in ("CAM_back", "CAM_back_right")


# =========================================================================
# 8. test_open_play_sequence_suite.py
# =========================================================================
def test_fv_08_open_play_sequence_suite(project_root: Path, pitch_front, bg_ctx_front, tmp_path: Path):
    resolved_view = normalize_view_id("home_goal_view")

    # TEST 1: Legacy Playbook
    legacy_pb = OpenPlayPlaybook(
        playbook_type="open_play",
        cast={"striker": "stiller", "passer": "chabot", "gk": "bredlow"},
        outcome="goal",
        target="goal_left_corner",
        view="home_goal_view",
        passer_setup="flank_cross",
        striker_run="run_into_box",
        finish_type="power",
    )
    tl_legacy = build_open_play_timeline(legacy_pb, pitch_front, resolved_view, bg_ctx_front)
    assert len(tl_legacy["entities"]) > 0 and len(tl_legacy["props"]) > 0

    # TEST 2: Legacy to Steps Adapter
    converted_steps = convert_legacy_to_steps(legacy_pb)
    assert len(converted_steps) >= 2
    pb_converted = OpenPlayPlaybook(
        playbook_type="open_play",
        cast={"striker": "stiller", "passer": "chabot", "gk": "bredlow"},
        outcome="goal",
        target="goal_left_corner",
        view="home_goal_view",
        steps=converted_steps,
    )
    tl_from_converted = build_open_play_timeline(pb_converted, pitch_front, resolved_view, bg_ctx_front)
    assert len(tl_from_converted["entities"]) > 0

    # TEST 3: Combinatorial Chain (Tackle -> Carry -> Pass -> Skill -> Finish)
    steps_chain = [
        PlayStep(step_type=StepType.TACKLE, actor="chabot", secondary_actor="opponent", start_pos=[-10.0, -15.0], target_pos=[-10.0, -15.0]),
        PlayStep(step_type=StepType.CARRY, actor="chabot", start_pos=[-10.0, -15.0], target_pos=[15.0, -18.0], speed=140.0),
        PlayStep(step_type=StepType.PASS, actor="chabot", secondary_actor="stiller", pass_style="cutback", start_pos=[15.0, -18.0], target_pos=[22.0, 0.0]),
        PlayStep(step_type=StepType.SKILL, actor="stiller", skill_type="fakeshoot_r", start_pos=[22.0, 0.0]),
        PlayStep(step_type=StepType.FINISH, actor="stiller", finish_type="power", finish_target="goal_left_corner", outcome="goal", start_pos=[22.0, 0.0]),
    ]
    pb_multi = OpenPlayPlaybook(
        playbook_type="open_play",
        cast={"striker": "stiller", "passer": "chabot", "gk": "bredlow"},
        outcome="goal",
        target="goal_left_corner",
        view="home_goal_view",
        steps=steps_chain,
    )
    tl_multi = build_open_play_timeline(pb_multi, pitch_front, resolved_view, bg_ctx_front)
    assert len(tl_multi["entities"]) >= 3 and len(tl_multi["props"]) >= 1

    # TEST 4: timeline_to_composite CLI validation (pure JSON compilation, no FFmpeg render!)
    test_tl_path = tmp_path / "test_multi_step_timeline.json"
    test_tl_path.write_text(json.dumps(tl_multi, indent=2), encoding="utf-8")
    comp_out_path = tmp_path / "test_multi_step_composite.json"
    res = subprocess.run(
        [
            sys.executable,
            str(project_root / "engine" / "pipeline" / "timeline_to_composite.py"),
            "--timeline",
            str(test_tl_path),
            "--paths",
            str(project_root / "config" / "paths_config.json"),
            "--comp_out",
            str(comp_out_path),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"timeline_to_composite failed: {res.stderr}"

    # TEST 5: Tiki-Taka Sequence (Pass -> Pass -> Finish)
    tiki_taka_steps = [
        PlayStep(step_type=StepType.PASS, actor="stiller", secondary_actor="undav", pass_style="flat", start_pos=[0.0, 0.0], target_pos=[15.0, -15.0]),
        PlayStep(step_type=StepType.PASS, actor="undav", secondary_actor="stiller", pass_style="through_ball", start_pos=[15.0, -15.0], target_pos=[24.0, 2.0]),
        PlayStep(step_type=StepType.FINISH, actor="stiller", finish_type="chip", finish_target="goal_right_corner", outcome="goal", start_pos=[24.0, 2.0]),
    ]
    pb_tiki = OpenPlayPlaybook(
        playbook_type="open_play",
        cast={"striker": "stiller", "passer": "undav", "gk": "bredlow"},
        outcome="goal",
        target="goal_right_corner",
        view="home_goal_view",
        steps=tiki_taka_steps,
    )
    tl_tiki = build_open_play_timeline(pb_tiki, pitch_front, resolved_view, bg_ctx_front)
    assert len(tl_tiki["entities"]) >= 3 and len(tl_tiki["props"]) >= 1


# =========================================================================
# 9. test_block_out_of_bounds_suite.py
# =========================================================================
def test_fv_09_block_out_of_bounds_suite(pitch_front, bg_ctx_front, pitch_side_home, bg_ctx_side_home):
    view_id = "home_goal_view"

    # 1. Freekick neben_tor (Left deflection)
    pb_fk_left = FreekickPlaybook(
        playbook_type="freekick",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser", "schmid", "friedl"]),
        is_goal=False,
        gk_behavior="block",
        block_direction="neben_tor",
        has_followup=False,
        target="goal_left_down",
    )
    tl_fk_left = build_freekick_timeline(pb_fk_left, pitch_front, view_id, bg_ctx_front)
    pos_l = tl_fk_left["props"][0]["mode_timeline"][1]["anim"]["pos"]
    final_l = pos_l[-1]
    assert abs(final_l["y"] - 685.0) < 1.0
    assert abs(final_l["ground_y"] - 685.0) < 1.0
    assert final_l["x"] <= 950.0

    # 2. Freekick neben_tor (Right deflection)
    pb_fk_right = FreekickPlaybook(
        playbook_type="freekick",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser", "schmid", "friedl"]),
        is_goal=False,
        gk_behavior="block",
        block_direction="neben_tor",
        has_followup=False,
        target="goal_right_down",
    )
    tl_fk_right = build_freekick_timeline(pb_fk_right, pitch_front, view_id, bg_ctx_front)
    final_r = tl_fk_right["props"][0]["mode_timeline"][1]["anim"]["pos"][-1]
    assert abs(final_r["y"] - 685.0) < 1.0
    assert abs(final_r["ground_y"] - 685.0) < 1.0
    assert final_r["x"] >= 1600.0

    # 3. Freekick ueber_tor
    pb_fk_u = FreekickPlaybook(
        playbook_type="freekick",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser", "schmid", "friedl"]),
        is_goal=False,
        gk_behavior="block",
        block_direction="ueber_tor",
        has_followup=False,
        target="goal_middle_high",
    )
    tl_fk_u = build_freekick_timeline(pb_fk_u, pitch_front, view_id, bg_ctx_front)
    m_behind = tl_fk_u["props"][0]["mode_timeline"][2]
    assert m_behind["z_index"] < 1800.0
    final_u = m_behind["anim"]["pos"][-1]
    assert abs(final_u["y"] - 644.0) < 1.0
    assert abs(final_u["ground_y"] - 644.0) < 1.0

    # 4. Penalty neben_tor & ueber_tor
    pb_pen_neben = PenaltyPlaybook(
        playbook_type="penalty",
        cast=PenaltyCast(shooter="fullkrug", gk="hein"),
        is_goal=False,
        gk_behavior="block",
        block_direction="neben_tor",
        has_followup=False,
        target="goal_left_corner",
    )
    tl_pen_n = build_penalty_timeline(pb_pen_neben, pitch_front, view_id, bg_ctx_front)
    assert abs(tl_pen_n["props"][0]["mode_timeline"][1]["anim"]["pos"][-1]["y"] - 685.0) < 1.0

    pb_pen_u = PenaltyPlaybook(
        playbook_type="penalty",
        cast=PenaltyCast(shooter="fullkrug", gk="hein"),
        is_goal=False,
        gk_behavior="block",
        block_direction="ueber_tor",
        has_followup=False,
        target="goal_left_corner",
    )
    tl_pen_u = build_penalty_timeline(pb_pen_u, pitch_front, view_id, bg_ctx_front)
    assert abs(tl_pen_u["props"][0]["mode_timeline"][2]["anim"]["pos"][-1]["y"] - 644.0) < 1.0

    # 5. Corner neben_tor & ueber_tor
    pb_cor_neben = CornerPlaybook(
        playbook_type="corner",
        cast=CornerCast(kicker="ducksch", striker="fullkrug", gk="hein"),
        is_goal=False,
        gk_behavior="block",
        block_direction="neben_tor",
        has_followup=False,
    )
    tl_cor_n = build_corner_timeline(pb_cor_neben, pitch_front, view_id, bg_ctx_front)
    assert abs(tl_cor_n["props"][0]["mode_timeline"][-1]["anim"]["pos"][-1]["y"] - 685.0) < 1.0

    pb_cor_u = CornerPlaybook(
        playbook_type="corner",
        cast=CornerCast(kicker="ducksch", striker="fullkrug", gk="hein"),
        is_goal=False,
        gk_behavior="block",
        block_direction="ueber_tor",
        has_followup=False,
    )
    tl_cor_u = build_corner_timeline(pb_cor_u, pitch_front, view_id, bg_ctx_front)
    assert abs(tl_cor_u["props"][0]["mode_timeline"][-1]["anim"]["pos"][-1]["y"] - 644.0) < 1.0

    # 6. Open Play neben_tor & ueber_tor
    pb_op_neben = OpenPlayPlaybook(
        playbook_type="open_play",
        cast=OpenPlayCast(striker="fullkrug", gk="hein", passer="ducksch"),
        is_goal=False,
        outcome="gk_block",
        gk_behavior="block",
        block_direction="neben_tor",
        has_followup=False,
    )
    tl_op_n = build_open_play_timeline(pb_op_neben, pitch_front, view_id, bg_ctx_front)
    last_op_n = tl_op_n["props"][0]["mode_timeline"][-1]["anim"]["pos"][-1]
    assert abs(last_op_n.get("ground_y", last_op_n["y"]) - 685.0) < 1.0
    assert last_op_n["y"] <= last_op_n.get("ground_y", last_op_n["y"]) + 1e-3

    pb_op_u = OpenPlayPlaybook(
        playbook_type="open_play",
        cast=OpenPlayCast(striker="fullkrug", gk="hein", passer="ducksch"),
        is_goal=False,
        outcome="gk_block",
        gk_behavior="block",
        block_direction="ueber_tor",
        has_followup=False,
    )
    tl_op_u = build_open_play_timeline(pb_op_u, pitch_front, view_id, bg_ctx_front)
    last_op_u = tl_op_u["props"][0]["mode_timeline"][-1]["anim"]["pos"][-1]
    assert 643.0 <= last_op_u.get("ground_y", last_op_u["y"]) <= 650.0
    assert last_op_u["y"] <= last_op_u.get("ground_y", last_op_u["y"]) + 1e-3

    # 7. Physical Bounces Verification
    pts = [p for p in pos_l if p["t"] >= 1.176]
    z_heights = [p["ground_y"] - p["y"] for p in pts]
    assert max(z_heights) > 15.0
    for p in pts[-5:]:
        assert abs(p["ground_y"] - p["y"]) < 0.01


# =========================================================================
# 10. test_save_modulation_suite.py
# =========================================================================
def test_fv_10_save_modulation_suite():
    from pipeline.core.action_library import get_action_metadata

    def _find_gk_contact_route(jump_act: dict) -> dict:
        timing = get_action_metadata(jump_act["action_id"]).get("timing", {})
        fps = float(timing.get("fps", 30.0) or 30.0)
        f_start = int(jump_act.get("start_frame") or timing.get("frame_start", 1))
        c_frame = int(timing.get("contact_frame", f_start))
        exp_t = max(0.0, (c_frame - f_start) / fps)
        routes = jump_act.get("routes") or []
        return min(routes, key=lambda r: abs(float(r.get("t", 0.0)) - exp_t))

    # 1. Freekick Far Corner Save
    pb_fk_far = {
        "playbook_type": "freekick",
        "delivery_type": "direct_shot",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "out_name": "fk_far",
        "view": "home_goal_view",
        "target": "goal_right_corner",
        "outcome": "gk_catch",
        "gk_behavior": "catch",
        "is_goal": False,
        "click_x": 1468.0,
        "click_y": 890.0,
        "cast": {"shooter": "weiser", "gk": "bredlow", "wall": ["zagadou", "chabot", "vagnoman", "assignon"]},
    }
    tl = generate_timeline_from_playbook(pb_fk_far)
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    jump = next(a for a in gk["actions"] if "jump" in a["action_id"])
    contact_route = _find_gk_contact_route(jump)
    assert contact_route["y"] > -80.0

    # 2. Freekick Near Corner Save
    pb_fk_near = {
        "playbook_type": "freekick",
        "delivery_type": "direct_shot",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "out_name": "fk_near",
        "view": "home_goal_view",
        "target": "goal_left_corner",
        "outcome": "gk_catch",
        "gk_behavior": "catch",
        "is_goal": False,
        "click_x": 1468.0,
        "click_y": 890.0,
        "cast": {"shooter": "weiser", "gk": "bredlow", "wall": ["zagadou", "chabot", "vagnoman", "assignon"]},
    }
    tl = generate_timeline_from_playbook(pb_fk_near)
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    jump = next(a for a in gk["actions"] if "jump" in a["action_id"])
    assert "gk_jump_short" in jump["action_id"]

    # 3. Penalty Corner Save
    pb_pen = {
        "playbook_type": "penalty",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "out_name": "pen_save",
        "view": "home_goal_view",
        "target": "goal_right_corner",
        "outcome": "gk_catch",
        "gk_behavior": "catch",
        "is_goal": False,
        "cast": {"shooter": "weiser", "gk": "bredlow"},
    }
    tl = generate_timeline_from_playbook(pb_pen)
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    jump = next(a for a in gk["actions"] if "jump" in a["action_id"])
    contact_route = _find_gk_contact_route(jump)
    assert contact_route["y"] > -80.0

    # 4. Corner Save
    pb_cor = {
        "playbook_type": "corner",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "out_name": "cor_save",
        "view": "home_goal_view",
        "target": "goal_right_corner",
        "outcome": "gk_catch",
        "gk_behavior": "catch",
        "is_goal": False,
        "striker_finish": "header",
        "cast": {"kicker": "weiser", "striker": "chabot", "gk": "bredlow"},
    }
    tl = generate_timeline_from_playbook(pb_cor)
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    assert any("jump" in a["action_id"] for a in gk["actions"])

    # 5. Open Play Save
    pb_op = {
        "playbook_type": "open_play",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "out_name": "op_save",
        "view": "home_goal_view",
        "target": "goal_right_corner",
        "outcome": "gk_catch",
        "gk_behavior": "catch",
        "play_type": "through_ball",
        "finish_type": "power",
        "cast": {"striker": "weiser", "passer": "chabot", "gk": "bredlow"},
    }
    tl = generate_timeline_from_playbook(pb_op)
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    jump = next(a for a in gk["actions"] if "jump" in a["action_id"])
    contact_route = _find_gk_contact_route(jump)
    assert contact_route["y"] > -80.0

    # 6. Goal Target Preservation
    pb_fk_goal = {
        "playbook_type": "freekick",
        "delivery_type": "direct_shot",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "out_name": "fk_goal",
        "view": "home_goal_view",
        "target": "goal_right_corner",
        "outcome": "goal",
        "is_goal": True,
        "click_x": 1468.0,
        "click_y": 890.0,
        "cast": {"shooter": "weiser", "gk": "bredlow", "wall": ["zagadou", "chabot", "vagnoman", "assignon"]},
    }
    tl_g = generate_timeline_from_playbook(pb_fk_goal)
    net_start_g = tl_g["props"][0]["mode_timeline"][-1]["anim"]["pos"][0]
    assert abs(net_start_g["x"] - 1438.0) < 1.0 and abs(net_start_g["y"] - 572.0) < 1.0
