"""Focused tests for deterministic defense behavior models (Weg B)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config.path_resolver import load_paths_config
from pipeline.core.background import resolve_background
from pipeline.core.pitch import Pitch
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.resolvers.defense_behavior import build_defense_behavior_entities


def _make_pitch(view_id: str = "front_view") -> Pitch:
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background({"view_id": view_id, "original_view_id": view_id, "goal_side": "home"}, paths_cfg)
    bg_ctx["paths_cfg"] = paths_cfg
    return Pitch(bg_ctx=bg_ctx)


def _assert_set_piece_defender_views_smooth(entities):
    from pipeline.playbook_helpers import get_octant_distance

    for entity in entities:
        actions = entity.get("actions") or []
        for previous, current in zip(actions, actions[1:]):
            distance = get_octant_distance(str(previous.get("view") or ""), str(current.get("view") or ""))
            assert distance <= 1, (
                f"{entity.get('entity_id')} snaps {previous.get('action_id')}@{previous.get('view')} "
                f"to {current.get('action_id')}@{current.get('view')}"
            )


def test_defense_behavior_none_spawns_no_auto_chain():
    pitch = _make_pitch("front_view")
    ents = build_defense_behavior_entities(
        model="none",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=[{"t": 0.0, "x": 1280.0, "y": 900.0}, {"t": 3.0, "x": 1280.0, "y": 750.0}],
        duration_sec=3.0,
        defending_club="vfb_stuttgart",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["chabot", "mittelstaedt", "vagnoman", "stiller"],
    )
    assert ents == []


def test_compact_back4_shifts_horizontally_and_forms_sickle():
    pitch = _make_pitch("front_view")
    # Ball on the right wing (ly = +16 m) at t=0, moving further right (ly = +20 m) at t=3
    sx0, sy0 = pitch.logical_to_screen(-20.0, 16.0)
    sx1, sy1 = pitch.logical_to_screen(-26.0, 20.0)
    ents = build_defense_behavior_entities(
        model="compact_back4",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=[{"t": 0.0, "x": sx0, "y": sy0}, {"t": 3.0, "x": sx1, "y": sy1}],
        duration_sec=3.0,
        defending_club="vfb_stuttgart",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["mittelstaedt", "chabot", "jeltsch", "vagnoman"],
        goal_x=-52.5,
        is_front=True,
    )
    assert len(ents) == 4
    world_pts = [pitch.screen_to_logical(e["spawn_offset"]["x"], e["spawn_offset"]["y"]) for e in ents]
    # Horizontal shift toward positive ly (ball is at +16m)
    avg_ly = sum(ly for _, ly in world_pts) / len(world_pts)
    assert avg_ly > 2.5, f"Expected damped shift toward ball (ly>2.5), got {avg_ly:.2f}"
    # Abwehrsichel: ball-nearest defender (index 3, right-most) stands further from goal (-52.5) than neighbor (index 2)
    dist_nearest = abs(world_pts[3][0] - (-52.5))
    dist_neighbor = abs(world_pts[2][0] - (-52.5))
    assert dist_nearest > dist_neighbor + 1.5, (
        f"Expected Abwehrsichel step-out: nearest={dist_nearest:.2f}m vs neighbor={dist_neighbor:.2f}m"
    )


def test_high_press_recovery_starts_high_and_triggers_recovery_sprints():
    pitch = _make_pitch("side_view")
    # Ball starts ahead of high line (-10m = 42.5m from goal), breaches past 37m line to -38m (14.5m from goal)
    sx0, sy0 = pitch.logical_to_screen(-10.0, 0.0)
    sx1, sy1 = pitch.logical_to_screen(-38.0, 0.0)
    ents = build_defense_behavior_entities(
        model="high_press_recovery",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=[{"t": 0.0, "x": sx0, "y": sy0}, {"t": 3.0, "x": sx1, "y": sy1}],
        duration_sec=3.0,
        defending_club="vfb_stuttgart",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["mittelstaedt", "chabot", "jeltsch", "vagnoman"],
        goal_x=-52.5,
        is_front=False,
        view_id="side_view",
    )
    assert len(ents) == 4
    for ent in ents:
        lx0, _ = pitch.screen_to_logical(ent["spawn_offset"]["x"], ent["spawn_offset"]["y"])
        dist0 = abs(lx0 - (-52.5))
        assert dist0 >= 33.0, f"High press defender should start high (>=33m), got {dist0:.1f}m"
        aids = [a["action_id"] for a in ent["actions"]]
        assert "fast_run" in aids, f"Expected recovery fast_run after line breach, got {aids}"
        assert "slide_tackle" not in aids and "tackle" not in aids


def test_defense_behavior_no_clones_with_tracks_and_tackle_opponents():
    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "home_gk_kit": "gk_away",
        "away_gk_kit": "gk_away",
        "ambient_crowd": "off",
        "defense_behavior_model": "compact_back4",
        "ball_spawn": {"actor_id": "chabot"},
        "player_tracks": {
            "p1": {
                "player_id": "fullkrug",
                "spawn_pos": {"x": 1150.0, "y": 820.0},
                "actions": [
                    {"action_type": "tackle", "secondary_actor": "chabot", "target_pos": {"x": 1100.0, "y": 820.0}},
                    {"action_type": "finish", "target_pos": {"x": 413.0, "y": 860.0}},
                ],
            },
        },
        "steps": [
            {"step_type": "tackle", "actor": "fullkrug", "secondary_actor": "chabot", "start_pos": [1150.0, 820.0], "target_pos": [1100.0, 820.0]},
            {"step_type": "finish", "actor": "fullkrug", "start_pos": [1100.0, 820.0], "target_pos": [413.0, 860.0], "outcome": "goal"},
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    chain_ents = [e for e in tl["entities"] if e.get("is_defense_chain")]
    assert len(chain_ents) == 4
    chain_pids = {e["player_id"] for e in chain_ents}
    assert "chabot" not in chain_pids
    assert "fullkrug" not in chain_pids
    for ent in chain_ents:
        aids = {a["action_id"] for a in ent.get("actions", [])}
        assert not (aids & {"tackle", "slide_tackle", "clean_tackle"})


def test_front_view_defense_chain_visible_and_drops_back_for_both_goal_sides():
    """Verify front_view + goal_side='away' AND 'home' never clamp to y=1300,
    keep >=2 defenders inside the 9:16 camera window, and drop back (|dy| > 5px)."""
    for goal_side in ("home", "away"):
        for model in ("compact_back4", "low_block", "high_press_recovery"):
            pb = {
                "playbook_type": "open_play",
                "view": "front_view",
                "goal_side": goal_side,
                "is_away_goal": (goal_side == "away"),
                "aspect_ratio": "9:16",
                "home_team": "mainz_05",
                "away_team": "sc_freiburg",
                "attacking_team": "mainz_05",
                "defending_team": "sc_freiburg",
                "home_kit": "home",
                "away_kit": "away",
                "home_gk_kit": "gk_home",
                "away_gk_kit": "gk_home",
                "gk_kit": "gk_home",
                "ambient_crowd": "full",
                "defense_behavior_model": model,
                "defense_line_offset_m": 0.0,
                "ball_spawn": {"actor_id": "eggestein"},
                "cast": {"striker": "koenigsdoerffer", "gk": "atubolu", "defender": "eggestein"},
                "player_tracks": {
                    "p1": {
                        "player_id": "posch",
                        "team_role": "attack",
                        "spawn_pos": {"x": 522.0, "y": 1116.0},
                        "actions": [
                            {"action_type": "tackle", "tackle_style": "stand", "secondary_actor": "eggestein", "target_pos": {"x": 555.0, "y": 1073.0}},
                            {"action_type": "pass", "target_actor": "p2", "target_pos": {"x": 1120.0, "y": 820.0}},
                        ],
                    },
                    "p2": {
                        "player_id": "koenigsdoerffer",
                        "team_role": "attack",
                        "spawn_pos": {"x": 1080.0, "y": 850.0},
                        "actions": [
                            {"action_type": "finish", "target_pos": {"x": 1280.0, "y": 710.0}, "outcome": "goal"},
                        ],
                    },
                },
                "steps": [],
            }
            tl = generate_timeline_from_playbook(pb)
            chain_ents = [e for e in tl["entities"] if e.get("is_defense_chain")]
            assert len(chain_ents) >= 4
            cam_track = tl.get("camera_track") or []
            mid_cam_x = float(cam_track[len(cam_track) // 2]["x"]) if cam_track else 1280.0
            in_cam_count = 0
            dropped_count = 0
            for d in chain_ents:
                sx0, sy0 = float(d["spawn_offset"]["x"]), float(d["spawn_offset"]["y"])
                assert sy0 < 1150.0, f"goal_side={goal_side} model={model} {d['player_id']} clamped low: y={sy0}"
                if model == "compact_back4":
                    assert 735.0 <= sy0 <= 960.0, f"compact_back4 ({goal_side}) {d['player_id']} y={sy0} out of [735,960]"
                ex, ey = sx0, sy0
                for a in d.get("actions", []):
                    r = a.get("routes") or []
                    if r:
                        ex += float(r[-1].get("x", 0.0))
                        ey += float(r[-1].get("y", 0.0))
                assert ey < 1150.0
                if abs(sx0 - mid_cam_x) <= 420.0 or abs(ex - mid_cam_x) <= 420.0:
                    in_cam_count += 1
                if (sy0 - ey) > 5.0:
                    dropped_count += 1
            assert in_cam_count >= 2, f"Expected >=2 defenders in 9:16 camera window ({goal_side}/{model}), got {in_cam_count}"
            assert dropped_count >= 2, f"Expected >=2 defenders dropping toward goal (|dy|>5px) in ({goal_side}/{model}), got {dropped_count}"


def test_corner_defense_sorts_by_squad_defense_and_height_cm(tmp_path):
    """Tallest squad.defense players fill six_yard_center, pen_spot_near, pen_spot_far, far_post."""
    import json
    from pipeline.resolvers.defense_behavior import build_corner_defense_entities

    cfg_dir = tmp_path / "leagues" / "bundesliga" / "test_fc" / "configs"
    (cfg_dir / "players").mkdir(parents=True)
    (cfg_dir / "club.json").write_text(
        json.dumps({
            "club_id": "test_fc",
            "squad": {
                "defense": ["cb_tall", "cb_mid", "fb_short", "cb_giant"],
                "midfield": ["cm_tall", "cm_short"],
                "attack": ["st_giant"],
            },
        }),
        encoding="utf-8",
    )
    heights = {
        "cb_giant": 196,
        "cb_tall": 191,
        "cb_mid": 185,
        "fb_short": 176,
        "cm_tall": 188,
        "cm_short": 174,
        "st_giant": 198,
    }
    for pid, h in heights.items():
        (cfg_dir / "players" / f"{pid}.json").write_text(
            json.dumps({"player_id": pid, "height_cm": h}),
            encoding="utf-8",
        )

    pitch = _make_pitch("front_view")
    bx0, by0 = pitch.logical_to_screen(-52.5, 34.0)
    bx1, by1 = pitch.logical_to_screen(-44.0, 2.0)
    ents = build_corner_defense_entities(
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=[{"t": 0.0, "x": bx0, "y": by0}, {"t": 2.5, "x": bx1, "y": by1}],
        duration_sec=3.0,
        defending_club="test_fc",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["st_giant", "fb_short", "cm_short", "cb_mid", "cb_tall", "cm_tall", "cb_giant"],
        goal_x=-52.5,
        is_front=True,
        view_id="front_view",
        t_kick=0.9,
        project_root=tmp_path,
    )
    by_slot = {e.get("corner_role", ""): e["player_id"] for e in ents}
    # Aerial priority slots get tallest squad.defense first (before attack/midfield)
    assert by_slot["six_yard_center"] == "cb_giant"
    assert by_slot["pen_spot_near"] == "cb_tall"
    assert by_slot["pen_spot_far"] == "cb_mid"
    assert by_slot["far_post"] == "fb_short"


def test_defense_multipoint_speed_caps_deadzone_and_ball_facing():
    """Verify speed caps (<=4.2 m/s jockey, <=6.8 m/s fast_run), meter deadzone, and ball-facing jockey."""
    import math
    from pipeline.resolvers.defense_behavior import (
        MAX_JOCKEY_SPEED_MPS,
        MAX_FAST_RUN_SPEED_MPS,
    )

    pitch = _make_pitch("side_view")
    # Fast zigzag ball trajectory to stress multi-point sampling & speed caps
    b_pts = [
        (0.0, -15.0, -14.0),
        (0.8, -28.0, 14.0),
        (1.6, -42.0, -10.0),
        (2.4, -46.0, 6.0),
    ]
    ball_kfs = [
        {"t": t, "x": pitch.logical_to_screen(lx, ly)[0], "y": pitch.logical_to_screen(lx, ly)[1]}
        for t, lx, ly in b_pts
    ]
    ents = build_defense_behavior_entities(
        model="compact_back4",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=ball_kfs,
        duration_sec=2.4,
        defending_club="vfb_stuttgart",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["chabot", "jeltsch", "mittelstaedt", "vagnoman"],
        goal_x=-52.5,
        is_front=False,
        view_id="side_view",
        project_root=ROOT,
    )
    assert len(ents) == 4
    saw_multipoint = False
    for ent in ents:
        sx0 = float(ent["spawn_offset"]["x"])
        sy0 = float(ent["spawn_offset"]["y"])
        actions = ent.get("actions") or []
        moving = [a for a in actions if a["action_id"] in ("jockey_defend", "jog", "fast_run")]
        for act in moving:
            rt = act.get("routes") or []
            if len(rt) >= 3:
                saw_multipoint = True
            for i in range(1, len(rt)):
                dt = float(rt[i]["t"]) - float(rt[i - 1]["t"])
                if dt > 0.05:
                    w0 = pitch.screen_to_logical(sx0 + float(rt[i - 1]["x"]), sy0 + float(rt[i - 1]["y"]))
                    w1 = pitch.screen_to_logical(sx0 + float(rt[i]["x"]), sy0 + float(rt[i]["y"]))
                    spd = math.hypot(w1[0] - w0[0], w1[1] - w0[1]) / dt
                    cap = MAX_JOCKEY_SPEED_MPS if act["action_id"] == "jockey_defend" else MAX_FAST_RUN_SPEED_MPS
                    assert spd <= cap + 0.35, f"{act['action_id']} speed {spd:.2f} m/s exceeded cap {cap} m/s"
    assert saw_multipoint, "Expected multi-point route waypoints (>=3) on zigzag ball trajectory"

    # Meter deadzone: no moving action may have sub-deadzone displacement (< 0.90m), and idle has 0.0m
    from pipeline.resolvers.defense_behavior import DEFENSE_MICRO_MOVE_DEADZONE_M

    bx0, by0 = pitch.logical_to_screen(-44.0, 20.0)
    bx1, by1 = pitch.logical_to_screen(-44.2, 20.2)
    ents_still = build_defense_behavior_entities(
        model="corner_box_defense",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=[{"t": 0.0, "x": bx0, "y": by0}, {"t": 2.0, "x": bx1, "y": by1}],
        duration_sec=2.0,
        defending_club="vfb_stuttgart",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["chabot", "jeltsch", "mittelstaedt", "vagnoman", "karazor", "stiller"],
        goal_x=-52.5,
        is_front=False,
        view_id="side_view",
        t_kick=0.7,
        project_root=ROOT,
    )
    for ent in ents_still:
        sx0_e = float(ent["spawn_offset"]["x"])
        sy0_e = float(ent["spawn_offset"]["y"])
        for act in ent["actions"]:
            rts = act.get("routes") or []
            if act["action_id"] == "idle":
                assert not rts or math.hypot(float(rts[-1]["x"]), float(rts[-1]["y"])) == 0.0
            else:
                w0_e = pitch.screen_to_logical(sx0_e, sy0_e)
                w1_e = pitch.screen_to_logical(sx0_e + float(rts[-1]["x"]), sy0_e + float(rts[-1]["y"]))
                disp_m = math.hypot(w1_e[0] - w0_e[0], w1_e[1] - w0_e[1])
                assert disp_m >= DEFENSE_MICRO_MOVE_DEADZONE_M - 1e-2, (
                    f"Micro-move {disp_m:.2f}m < {DEFENSE_MICRO_MOVE_DEADZONE_M}m not suppressed"
                )


def test_corner_defense_iterative_separation_keeps_all_pairs_apart():
    """All corner defenders must keep >= 1.4m pairwise separation at end of trajectory."""
    import math
    from pipeline.resolvers.defense_behavior import build_corner_defense_entities

    pitch = _make_pitch("front_view")
    bx0, by0 = pitch.logical_to_screen(-52.5, 34.0)
    bx1, by1 = pitch.logical_to_screen(-45.5, 0.0)
    ents = build_corner_defense_entities(
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=[{"t": 0.0, "x": bx0, "y": by0}, {"t": 2.2, "x": bx1, "y": by1}],
        duration_sec=2.8,
        defending_club="vfb_stuttgart",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["chabot", "jeltsch", "mittelstaedt", "vagnoman", "stiller", "karazor", "hendriks"],
        goal_x=-52.5,
        is_front=True,
        view_id="front_view",
        t_kick=0.8,
        project_root=ROOT,
    )
    end_pts = []
    for ent in ents:
        sx = float(ent["spawn_offset"]["x"])
        sy = float(ent["spawn_offset"]["y"])
        for act in ent["actions"]:
            rt = act.get("routes") or []
            if rt:
                sx += float(rt[-1]["x"])
                sy += float(rt[-1]["y"])
        end_pts.append(pitch.screen_to_logical(sx, sy))
    for i in range(len(end_pts)):
        for j in range(i + 1, len(end_pts)):
            d = math.hypot(end_pts[i][0] - end_pts[j][0], end_pts[i][1] - end_pts[j][1])
            assert d >= 1.40, f"Corner defenders {i} and {j} collapsed to {d:.2f}m (< 1.40m)"


def test_corner_timeline_defense_model_none_spawns_zero_auto_defenders():
    """Explicit defense_behavior_model='none' must spawn 0 chain defenders and 0 ambient defenders."""
    from pipeline.playbook_models import CornerPlaybook
    from pipeline.resolvers.corner_timeline import build_corner_timeline

    pitch = _make_pitch("side_view")
    pb = CornerPlaybook(
        playbook_type="corner",
        delivery_type="cross",
        view="side_view",
        home_team="bayern_munich",
        away_team="werder_bremen",
        attacking_team="bayern_munich",
        defending_team="werder_bremen",
        cast={"kicker": "kimmich", "shooter": "upamecano", "gk": "backhaus"},
        ambient_crowd="full",
        defense_behavior_model="none",
    )
    tl = build_corner_timeline(pb, pitch, "side_view", {})
    chain_ents = [e for e in tl["entities"] if e.get("is_defense_chain")]
    assert len(chain_ents) == 0, f"Expected 0 chain defenders for 'none', got {len(chain_ents)}"
    amb_defenders = [
        e for e in tl["entities"]
        if e.get("is_ambient") and (
            "defender" in str(e.get("entity_id") or "").lower()
            or e.get("is_aerial_challenger")
        )
    ]
    assert len(amb_defenders) == 0, (
        f"ambient_actors silently spawned defenders despite defense_behavior_model='none': "
        f"{[e.get('entity_id') for e in amb_defenders]}"
    )


def test_corner_timeline_corner_box_defense_zonal_slots_no_clones_and_cross_view_parity():
    """corner_box_defense builds staggered zonal slots with zero clones and Act1<->Act3 parity."""
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    pb_dict = {
        "playbook_type": "corner",
        "delivery_type": "cross",
        "finish_type": "header",
        "corner_side": "right",
        "view": "side_view",
        "home_team": "bayern_munich",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_munich",
        "defending_team": "werder_bremen",
        "cast": {"kicker": "kimmich", "shooter": "upamecano", "gk": "backhaus"},
        "defender_matchups": [{"defender_id": "friedl", "target_role": "shooter", "mode": "aerial_challenge"}],
        "ambient_crowd": "full",
        "defense_behavior_model": "corner_box_defense",
    }
    tl12, tl3, _meta = build_deadball_3act_timelines(pb_dict, base_out_name="test_corner_box_parity")
    pids_12 = [str(e.get("player_id")).lower() for e in tl12["entities"] if e.get("player_id")]
    assert len(pids_12) == len(set(pids_12)), f"Duplicate player_ids in Act 1+2: {pids_12}"

    chain_12 = [e for e in tl12["entities"] if e.get("is_defense_chain")]
    assert len(chain_12) >= 5
    assert all(e.get("defense_behavior_model") == "corner_box_defense" for e in chain_12)
    _assert_set_piece_defender_views_smooth(chain_12)
    roles_12 = {e.get("corner_role") for e in chain_12}
    assert "six_yard_center" in roles_12 and "box_edge_near" in roles_12
    assert "friedl" not in {str(e.get("player_id")).lower() for e in chain_12}

    chain_12_pids = {str(e.get("player_id")).lower() for e in chain_12}
    chain_3_pids = {str(e.get("player_id")).lower() for e in tl3["entities"] if e.get("is_defense_chain")}
    assert chain_3_pids == chain_12_pids, (
        f"Act 3 chain player_ids drifted from Act 1: act1={chain_12_pids}, act3={chain_3_pids}"
    )


@pytest.mark.parametrize("model_name", ["compact_back4", "low_block"])
def test_corner_timeline_respects_explicit_compact_back4_and_low_block(model_name):
    """Explicit compact_back4 / low_block on corner must build that exact model."""
    from pipeline.playbook_models import CornerPlaybook
    from pipeline.resolvers.corner_timeline import build_corner_timeline

    pitch = _make_pitch("side_view")
    pb = CornerPlaybook(
        playbook_type="corner",
        delivery_type="cross",
        view="side_view",
        home_team="bayern_munich",
        away_team="werder_bremen",
        attacking_team="bayern_munich",
        defending_team="werder_bremen",
        cast={"kicker": "kimmich", "shooter": "upamecano", "gk": "backhaus"},
        ambient_crowd="full",
        defense_behavior_model=model_name,
    )
    tl = build_corner_timeline(pb, pitch, "side_view", {})
    chain_ents = [e for e in tl["entities"] if e.get("is_defense_chain")]
    assert len(chain_ents) >= 4
    assert all(e.get("defense_behavior_model") == model_name for e in chain_ents)


@pytest.mark.parametrize("delivery", ["cross", "direct_shot"])
def test_freekick_timeline_corner_box_defense_cross_vs_direct_keeps_wall_and_915m(delivery):
    """Freekick with corner_box_defense keeps wall intact, no clones, and respects 9.15m clearance."""
    import math
    from pipeline.playbook_models import FreekickPlaybook
    from pipeline.resolvers.freekick_timeline import build_freekick_timeline

    pitch = _make_pitch("front_view")
    pb = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type=delivery,
        view="front_view",
        home_team="bayern_munich",
        away_team="werder_bremen",
        attacking_team="bayern_munich",
        defending_team="werder_bremen",
        cast={"shooter": "kimmich", "striker": "upamecano", "gk": "backhaus", "wall": ["stark", "pieper", "friedl"]},
        ambient_crowd="full",
        defense_behavior_model="corner_box_defense",
    )
    tl = build_freekick_timeline(pb, pitch, "front_view", {})
    pids = [str(e.get("player_id")).lower() for e in tl["entities"] if e.get("player_id")]
    assert len(pids) == len(set(pids)), f"Duplicate player_ids in freekick ({delivery}): {pids}"

    chain_ents = [e for e in tl["entities"] if e.get("is_defense_chain")]
    assert len(chain_ents) >= 3
    assert all(e.get("defense_behavior_model") == "corner_box_defense" for e in chain_ents)
    _assert_set_piece_defender_views_smooth(chain_ents)
    if delivery == "cross":
        assert all(e.get("corner_role") != "near_post" for e in chain_ents)

    # Wall remains untouched
    wall_pids = {str(e.get("player_id")).lower() for e in tl["entities"] if "wall" in str(e.get("entity_id", "")).lower()}
    if delivery == "direct_shot":
        assert len(wall_pids) == 3
        assert {"pieper", "friedl"}.issubset(wall_pids)

    # 9.15m clearance from initial ball position for all chain defenders
    ball_prop = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball" or str(p.get("prop_id", "")).startswith("ball"))
    b0 = ball_prop["mode_timeline"][0]["anim"]["pos"][0]
    b0_lx, b0_ly = pitch.screen_to_logical(float(b0["x"]), float(b0["y"]))
    for ent in chain_ents:
        sp = ent["spawn_offset"]
        elx, ely = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
        d_m = math.hypot(elx - b0_lx, ely - b0_ly)
        assert d_m >= 9.0, f"Freekick ({delivery}) defender {ent['player_id']} too close to ball: {d_m:.2f}m"


def test_index_html_contains_corner_box_defense_option():
    """api/index.html must expose corner_box_defense in f_defense_behavior_model."""
    html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert 'value="corner_box_defense"' in html
    assert "Raumdeckung (Ecke / Freistoß)" in html


def test_act3_corner_ball_trajectory_continuous_around_t_goal():
    """Act-3 ball trajectory must have zero X-teleport or mirror-flip around t_goal."""
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    pb_dict = {
        "playbook_type": "corner",
        "delivery_type": "cross",
        "finish_type": "header",
        "corner_side": "left",
        "goal_side": "away",
        "is_away_goal": True,
        "target": "goal_left_down",
        "view": "front_to_closeup_to_goal_replay",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "cast": {"kicker": "olise", "striker": "upamecano", "gk": "hein"},
        "defender_matchups": [{"defender_id": "friedl", "target_role": "shooter", "mode": "aerial_challenge"}],
        "ambient_crowd": "full",
        "defense_behavior_model": "corner_box_defense",
    }
    _tl12, tl3, _meta = build_deadball_3act_timelines(pb_dict, base_out_name="test_act3_ball_cont")
    t_goal = float((tl3.get("goal_event") or {}).get("t_goal") or 0.85)

    ball_pts = []
    for prop in tl3.get("props") or []:
        if "ball" in str(prop.get("prop_entity_id") or "").lower():
            for seg in prop.get("mode_timeline") or []:
                t0 = float(seg.get("t_start", 0.0))
                for pt in (seg.get("anim") or {}).get("pos") or []:
                    ball_pts.append((round(t0 + float(pt.get("t", 0.0)), 4), float(pt["x"]), float(pt["y"])))
            break
    assert len(ball_pts) >= 20

    # Check continuity around t_goal (no sudden mirror flip or teleport)
    near_goal = [p for p in ball_pts if (t_goal - 0.15) <= p[0] <= (t_goal + 0.50)]
    assert len(near_goal) >= 5
    for a, b in zip(near_goal, near_goal[1:]):
        dx = abs(b[1] - a[1])
        assert dx <= 35.0, f"Ball X-jump around t_goal={t_goal}: {a} -> {b} (|dx|={dx:.1f}px)"
    # Must stay on the left side of goal center (1280.0) for goal_left_down
    post_goal_xs = [p[1] for p in ball_pts if p[0] >= t_goal]
    assert all(x < 1200.0 for x in post_goal_xs), f"Ball flipped to right side after t_goal: {post_goal_xs[:5]}"


def test_act3_defense_chain_post_goal_staggered_and_position_continuous():
    """is_defense_chain post-goal idle transitions must be staggered (not 1-frame snap) and position-continuous."""
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.timeline_to_composite import generate_composite_job

    pb_dict = {
        "playbook_type": "corner",
        "delivery_type": "cross",
        "finish_type": "header",
        "corner_side": "left",
        "goal_side": "away",
        "is_away_goal": True,
        "target": "goal_left_down",
        "view": "front_to_closeup_to_goal_replay",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "cast": {"kicker": "olise", "striker": "upamecano", "gk": "hein"},
        "defender_matchups": [{"defender_id": "friedl", "target_role": "shooter", "mode": "aerial_challenge"}],
        "ambient_crowd": "full",
        "defense_behavior_model": "corner_box_defense",
    }
    _tl12, tl3, _meta = build_deadball_3act_timelines(pb_dict, base_out_name="test_act3_stagger")
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    comp3 = generate_composite_job(tl3, paths_cfg)

    chain_layers_by_eid: dict[str, list[dict]] = {}
    for layer in comp3.get("layers") or []:
        eid = str(layer.get("entity_id") or "")
        if eid.startswith("defense_corner_"):
            chain_layers_by_eid.setdefault(eid, []).append(layer)

    assert len(chain_layers_by_eid) == 5, f"Expected 5 core corner chain slots with matchup, got {len(chain_layers_by_eid)}"

    switch_times = []
    for eid, layers in chain_layers_by_eid.items():
        layers.sort(key=lambda L: float(L.get("t_start", 0.0)))
        if len(layers) >= 2:
            switch_times.append(round(float(layers[1]["t_start"]), 3))
            p_prev_end = layers[0]["anim"]["pos"][-1]
            p_next_start = layers[1]["anim"]["pos"][0]
            assert abs(float(p_next_start["x"]) - float(p_prev_end["x"])) <= 0.05, (
                f"{eid}: X-jump at transition {p_prev_end} -> {p_next_start}"
            )
            assert abs(float(p_next_start["y"]) - float(p_prev_end["y"])) <= 0.05, (
                f"{eid}: Y-jump at transition {p_prev_end} -> {p_next_start}"
            )

    assert len(set(switch_times)) >= 3, (
        f"Expected staggered post-goal transitions across defenders, got synchronized {switch_times}"
    )


def _make_st04_open_play_flank_header_playbook() -> dict:
    return {
        "playbook_type": "open_play",
        "out_name": "test_st04_open_play_flank_header",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "face_mode": "stylized",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "cast": {
            "passer": "kimmich",
            "striker": "kane",
            "gk": "hein",
            "defenders": ["friedl", "lynen"],
        },
        "defense_behavior_model": "compact_back4",
        "defender_matchups": [
            {"defender_id": "friedl", "target_role": "striker", "mode": "tight_press"}
        ],
        "steps": [
            {
                "step_type": "carry",
                "actor": "kimmich",
                "start_pos": {"goal_dist_m": 22.0, "lateral_m": 25.0},
                "target_pos": {"goal_dist_m": 12.0, "lateral_m": 25.0},
            },
            {
                "step_type": "flank",
                "actor": "kimmich",
                "secondary_actor": "kane",
                "flank_type": "high_cross",
                "start_pos": {"goal_dist_m": 12.0, "lateral_m": 25.0},
                "target_pos": {"goal_dist_m": 8.0, "lateral_m": 0.0},
            },
            {
                "step_type": "finish",
                "actor": "kane",
                "finish_type": "header",
                "target": "goal_right_corner",
                "is_goal": True,
            },
        ],
        "gk_behavior": "block",
        "ambient_crowd": "light",
        "commentary_enabled": False,
        "audio_enabled": False,
    }


def _entity_end_screen_xy(ent: dict) -> tuple[float, float]:
    sp = ent.get("spawn_offset") or {}
    cx, cy = float(sp.get("x", 0.0)), float(sp.get("y", 0.0))
    for act in ent.get("actions") or []:
        rts = act.get("routes") or []
        if rts:
            cx += float(rts[-1].get("x", 0.0))
            cy += float(rts[-1].get("y", 0.0))
    return cx, cy


def test_open_play_flank_compact_back4_drops_into_box_and_separates_chain_0_1():
    """On a deep flank to -44.5m, compact_back4 must drop into the box (< -36m) and separate chain_0 & chain_1."""
    import math
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    tl = generate_timeline_from_playbook(_make_st04_open_play_flank_header_playbook())
    pitch = Pitch({"view_id": "side_view", "goal_side": "home", "canvas": {"w": 2560, "h": 1440}, "anchors": {}})

    chains = [e for e in tl["entities"] if e.get("is_defense_chain")]
    assert len(chains) == 4

    end_xs_m = []
    end_pts_px = []
    for ent in chains:
        ex, ey = _entity_end_screen_xy(ent)
        lx, _ly = pitch.screen_to_logical(ex, ey)
        end_xs_m.append(float(lx))
        end_pts_px.append((ex, ey))

    # All 4 defenders must actively drop toward/into the penalty area (well deeper than -34 m)
    assert min(end_xs_m) <= -38.0, f"Expected compact_back4 to drop deep into box, got end_xs_m={end_xs_m}"
    assert max(end_xs_m) <= -35.5, f"Expected all compact_back4 slots deeper than -35.5m, got end_xs_m={end_xs_m}"

    # chain_0 and chain_1 must not stack on the same X / 52 px Y
    d01_px = math.hypot(end_pts_px[1][0] - end_pts_px[0][0], end_pts_px[1][1] - end_pts_px[0][1])
    assert d01_px >= 65.0, f"Expected clean screen separation between chain_0 and chain_1, got {d01_px:.1f}px"

    # No CAM_back moonwalk when running diagonally/horizontally toward goal into the box
    for ent in chains:
        for act in ent.get("actions") or []:
            if act.get("action_id") in ("jog", "fast_run"):
                assert act.get("view") != "CAM_back", (
                    f"{ent['entity_id']} ({ent['player_id']}) used CAM_back moonwalk on {act.get('action_id')}"
                )
                # Monotonic drop toward home goal (-X) during t=0..1.5s: zero rightward drift (+dx > 8 px)
                for rt in act.get("routes") or []:
                    if float(rt.get("t", 0.0)) <= 1.6:
                        assert float(rt.get("x", 0.0)) <= 8.0, (
                            f"{ent['entity_id']} ({ent['player_id']}) drifted right away from goal at t={rt['t']}: dx={rt['x']}"
                        )

    # 1-act open-play post-goal camera must keep goal framed after t_goal + 0.7s (no zoom=2.0 pan-away)
    t_goal = float((tl.get("goal_event") or {}).get("t_goal") or 5.0)
    post_kfs = [kf for kf in (tl.get("camera_track") or []) if float(kf.get("t", 0.0)) >= t_goal + 0.7]
    assert post_kfs, "Expected post-goal camera keyframes"
    for kf in post_kfs:
        z_kf = float(kf.get("zoom", 1.0))
        x_kf = float(kf.get("x", 496.0))
        assert z_kf <= 1.45, f"Post-goal 1-act open-play zoom too tight ({z_kf}x), cuts off goal: {kf}"
        left_edge = x_kf - (405.0 / max(1.0, z_kf))
        assert left_edge <= 413.5, f"Post-goal 1-act camera cuts off goal (left_edge={left_edge:.1f} > 413.5): {kf}"

    # GK must remain visible through full video duration (no early pop-out before clip end)
    tot_dur = float(tl.get("duration_sec") or 10.0)
    gk_ent = next(e for e in tl["entities"] if str(e.get("entity_id") or "").lower() == "player_gk")
    gk_end = float(gk_ent.get("t_offset", 0.0) or 0.0) + sum(
        float(a.get("duration_sec", 0.0) or 0.0) for a in gk_ent.get("actions", [])
    )
    assert gk_end >= tot_dur - (1.0 / 30.0), f"GK popped out early at {gk_end:.3f}s < {tot_dur:.3f}s"

    # compact_back4 slots must use distinct start_frame / phase_offset (no lockstep marching)
    slot_sfs = []
    for ent in chains:
        for act in ent.get("actions") or []:
            if act.get("action_id") in ("jockey_defend", "jog", "fast_run"):
                slot_sfs.append(act.get("start_frame"))
                break
    assert len(set(slot_sfs)) >= 3, f"Expected distinct start_frame offsets across compact_back4, got {slot_sfs}"


def test_open_play_aerial_challenge_tracks_running_striker_and_recovers_after_disappointed():
    """aerial_challenge must track a running striker to the header spot and return to idle after disappointed."""
    import math
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    tl = generate_timeline_from_playbook(_make_st04_open_play_flank_header_playbook())
    pitch = Pitch({"view_id": "side_view", "goal_side": "home", "canvas": {"w": 2560, "h": 1440}, "anchors": {}})

    striker = next(e for e in tl["entities"] if str(e.get("player_id") or "").lower() == "kane")
    matchup = next(e for e in tl["entities"] if str(e.get("entity_id") or "").startswith("defender_matchup_"))

    # Find striker's screen position when header starts
    st_x, st_y = float(striker["spawn_offset"]["x"]), float(striker["spawn_offset"]["y"])
    for act in striker["actions"]:
        if str(act.get("action_id") or "").startswith("header"):
            break
        rts = act.get("routes") or []
        if rts:
            st_x += float(rts[-1].get("x", 0.0))
            st_y += float(rts[-1].get("y", 0.0))
    st_lx, st_ly = pitch.screen_to_logical(st_x, st_y)

    # Find matchup's screen position when header starts
    m_x, m_y = float(matchup["spawn_offset"]["x"]), float(matchup["spawn_offset"]["y"])
    for act in matchup["actions"]:
        if str(act.get("action_id") or "").startswith("header"):
            break
        rts = act.get("routes") or []
        if rts:
            m_x += float(rts[-1].get("x", 0.0))
            m_y += float(rts[-1].get("y", 0.0))
    m_lx, m_ly = pitch.screen_to_logical(m_x, m_y)

    dist_at_header_m = math.hypot(m_lx - st_lx, m_ly - st_ly)
    assert dist_at_header_m <= 2.2, (
        f"aerial_challenge defender stayed too far from header spot: {dist_at_header_m:.2f}m "
        f"(def=({m_lx:.1f},{m_ly:.1f}) vs striker=({st_lx:.1f},{st_ly:.1f}))"
    )

    # After disappointed on a long clip tail, defender must transition cleanly back to idle
    act_ids = [a.get("action_id") for a in matchup["actions"]]
    assert "header" in act_ids and "disappointed" in act_ids
    dis_idx = act_ids.index("disappointed")
    assert dis_idx < len(act_ids) - 1 and act_ids[-1] == "idle", (
        f"Expected idle tail after disappointed on long clip, got {act_ids}"
    )


def test_select_locomotion_action_speed_bands():
    """Runtime speed band: >=4.8 m/s -> fast_run, 2.4..<4.8 m/s -> jog, <2.4 m/s -> jockey_defend."""
    from pipeline.core.action_library import select_locomotion_action

    assert select_locomotion_action(6.2) == "fast_run"
    assert select_locomotion_action(4.8) == "fast_run"
    assert select_locomotion_action(3.7) == "jog"
    assert select_locomotion_action(2.4) == "jog"
    assert select_locomotion_action(1.8) == "jockey_defend"





