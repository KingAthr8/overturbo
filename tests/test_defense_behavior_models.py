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
