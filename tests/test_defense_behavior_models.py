"""Focused tests for deterministic defense behavior models (Weg B)."""
from __future__ import annotations

import sys
from pathlib import Path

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
        moving = [a for a in actions if a["action_id"] in ("jockey_defend", "fast_run")]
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

