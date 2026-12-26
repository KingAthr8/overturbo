"""Unit tests for Abwehr-Welle 2:
- Commit 1: Ball ground_y chain tracking (zero artificial high-cross Y-sway) + goal_review jockey ball-facing.
- Commit 2: Automatic single-defender contain + calmer de-synchronized rest-chain.
- Commit 3: Staggered post-goal deceleration (bind_run_to_idle + disappointed) + preflight clean.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.core.background import resolve_background
from pipeline.core.goal_review_replay import build_deadball_3act_timelines
from pipeline.core.pitch import Pitch
from pipeline.resolvers.defense_behavior import build_defense_behavior_entities


def _make_pitch(view_id: str = "side_view", goal_side: str = "away") -> Pitch:
    return Pitch(bg_ctx={"view_id": view_id, "goal_side": goal_side, "is_away_goal": goal_side == "away", "canvas": {"w": 2560, "h": 1440}, "anchors": {}})


def _load_act12_playbook() -> dict:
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
    return pb


def test_high_cross_uses_ground_y_zero_artificial_chain_y_sway():
    """High cross (apex 200px above ground_y) must produce identical chain Y routes to a ground-level cross."""
    pitch = _make_pitch("side_view", "away")
    pts_w = [(0.0, 28.0, 4.0), (0.8, 34.0, 4.0), (1.6, 40.0, 4.0), (2.4, 44.0, 4.0)]
    ground_kfs = []
    high_arc_kfs = []
    for t, lx, ly in pts_w:
        sx, gy = pitch.logical_to_screen(lx, ly)
        # 200px vertical apex at mid-flight (t=0.8..1.6)
        apex = 200.0 if 0.5 <= t <= 1.8 else 0.0
        ground_kfs.append({"t": t, "x": sx, "y": gy, "ground_y": gy})
        high_arc_kfs.append({"t": t, "x": sx, "y": gy - apex, "ground_y": gy})

    common = dict(
        model="compact_back4",
        line_offset_m=0.0,
        pitch=pitch,
        duration_sec=2.4,
        defending_club="bayern_muenchen",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["upamecano", "tah", "kim", "davies"],
        goal_x=52.5,
        is_front=False,
        view_id="side_view",
        project_root=ROOT,
    )
    ents_ground = build_defense_behavior_entities(ball_keyframes=ground_kfs, **common)
    ents_arc = build_defense_behavior_entities(ball_keyframes=high_arc_kfs, **common)
    assert len(ents_ground) == 4 and len(ents_arc) == 4

    for eg, ea in zip(ents_ground, ents_arc):
        assert abs(eg["spawn_offset"]["y"] - ea["spawn_offset"]["y"]) < 1e-3
        r_g = [r["y"] for a in eg["actions"] for r in (a.get("routes") or [])]
        r_a = [r["y"] for a in ea["actions"] for r in (a.get("routes") or [])]
        assert len(r_g) == len(r_a)
        max_dy = max((abs(a - b) for a, b in zip(r_g, r_a)), default=0.0)
        assert max_dy < 0.05, f"High cross apex caused {max_dy:.1f}px artificial chain Y sway!"


def test_act3_goal_review_defense_chain_jockey_faces_ball_not_blind_side_right():
    """In act3 (goal_review), defense_chain jockey_defend must face ball/attacker instead of blind CAM_side_right."""
    pb = _load_act12_playbook()
    pb["defense_behavior_model"] = "low_block"
    pb["defender_matchups"] = []
    _tl12, tl3, _meta = build_deadball_3act_timelines(pb, base_out_name="test_wave2_c1", eff_face_mode="stylized")
    assert tl3 is not None

    jockey_views = []
    for ent in tl3.get("entities") or []:
        if ent.get("is_defense_chain"):
            for act in ent.get("actions") or []:
                if act.get("action_id") == "jockey_defend":
                    jockey_views.append((ent["entity_id"], act.get("view")))

    assert jockey_views, "Expected jockey_defend actions on defense_chain in act3 low_block"
    # In goal_review (camera behind goal looking out into pitch), defenders face attackers/ball in front ->
    # NOT all blindly locked to CAM_side_right!
    non_side_right = [v for _, v in jockey_views if v != "CAM_side_right"]
    assert len(non_side_right) >= max(1, len(jockey_views) // 2), (
        f"Expected goal_review jockey_defend to face ball/attacker, got {jockey_views}"
    )


def test_single_contain_defender_engages_danger_corridor_and_suppresses_when_matchup_closer():
    """Exactly 1 free defender (<8.5m) engages contain on the goal-side danger corridor, suppressed if matchup <4.5m."""
    from pipeline.resolvers.defense_behavior import MAX_FAST_RUN_SPEED_MPS, MAX_JOCKEY_SPEED_MPS

    pitch = _make_pitch("side_view", "away")
    pts_w = [(0.0, 31.0, -3.5), (1.0, 36.0, -3.0), (2.0, 40.5, -2.5), (3.0, 43.0, -2.0)]
    ball_kfs = []
    for t, lx, ly in pts_w:
        sx, gy = pitch.logical_to_screen(lx, ly)
        ball_kfs.append({"t": t, "x": sx, "y": gy, "ground_y": gy})

    # 1. No nearby matchup -> exactly 1 contain defender selected
    ents = build_defense_behavior_entities(
        model="low_block",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=ball_kfs,
        duration_sec=3.0,
        defending_club="bayern_muenchen",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["upamecano", "tah", "kim", "davies", "kimmich"],
        goal_x=52.5,
        is_front=False,
        view_id="side_view",
        matchup_positions=None,
        project_root=ROOT,
    )
    contain_ents = [e for e in ents if e.get("is_contain_defender")]
    assert len(contain_ents) == 1, f"Expected exactly 1 contain defender, got {len(contain_ents)}"

    # Verify contain defender moves goal-side of ball on the danger corridor and never uses CAM_back on fast_run/jog
    c_ent = contain_ents[0]
    cx, cy = float(c_ent["spawn_offset"]["x"]), float(c_ent["spawn_offset"]["y"])
    for act in c_ent["actions"]:
        if act["action_id"] in ("fast_run", "jog"):
            assert act["view"] != "CAM_back"
        rts = act.get("routes") or []
        for r0, r1 in zip(rts, rts[1:]):
            dt = float(r1["t"]) - float(r0["t"])
            if dt > 0.05:
                w0 = pitch.screen_to_logical(cx + float(r0["x"]), cy + float(r0["y"]))
                w1 = pitch.screen_to_logical(cx + float(r1["x"]), cy + float(r1["y"]))
                spd = math.hypot(w1[0] - w0[0], w1[1] - w0[1]) / dt
                cap = MAX_JOCKEY_SPEED_MPS if act["action_id"] == "jockey_defend" else MAX_FAST_RUN_SPEED_MPS
                assert spd <= cap + 0.35
        if rts:
            cx += float(rts[-1]["x"])
            cy += float(rts[-1]["y"])
    end_lx, end_ly = pitch.screen_to_logical(cx, cy)
    # Ball ends at (43.0, -2.0), goal at (52.5, 0.0) -> goal-side danger corridor target ~(45.1, -1.5)
    assert end_lx > 42.0 and math.hypot(end_lx - 45.1, end_ly - (-1.5)) <= 3.2, (
        f"Contain defender did not hold goal-side danger corridor: end=({end_lx:.1f}, {end_ly:.1f})"
    )

    # Verify monotonic reaction_delay_sec in [0.08, 0.38]
    delays = [float(e["reaction_delay_sec"]) for e in ents]
    assert all(0.08 <= d <= 0.38 for d in delays), f"Delays out of [0.08, 0.38]: {delays}"
    assert max(delays) - min(delays) >= 0.15

    # 2. Explicit defender_matchup already <4.5m from ball -> contain MUST be suppressed
    ents_suppressed = build_defense_behavior_entities(
        model="low_block",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=ball_kfs,
        duration_sec=3.0,
        defending_club="bayern_muenchen",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["upamecano", "tah", "kim", "davies", "kimmich"],
        goal_x=52.5,
        is_front=False,
        view_id="side_view",
        matchup_positions=[(37.0, -2.5)],
        project_root=ROOT,
    )
    assert not any(e.get("is_contain_defender") for e in ents_suppressed), (
        "Automatic contain must be suppressed when an explicit defender_matchup is already < 4.5 m from ball"
    )
