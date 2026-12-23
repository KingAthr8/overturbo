from __future__ import annotations
import json
from pathlib import Path
from pipeline.core.action_hubs import (
    BRIDGE_MAP,
    get_action_hubs,
    resolve_bridge_action,
    insert_hub_bridges_into_actions,
)
from pipeline.playbook_to_timeline import generate_timeline_from_playbook


def test_action_json_trims_and_hubs_present():
    base = Path(__file__).resolve().parents[1] / "config" / "actions"
    files = [p for p in base.rglob("*.json") if "_archived" not in p.parts]
    assert len(files) >= 54, f"Expected at least 54 active action JSONs, found {len(files)}"

    expected_trims = {
        "receive_l": (1, 30, "HUB_RUN", "HUB_RUN"),
        "receive_r": (1, 30, "HUB_RUN", "HUB_RUN"),
        "pass_l": (8, 39, "HUB_RUN", "HUB_RUN"),
        "pass_r": (8, 39, "HUB_RUN", "HUB_RUN"),
        "free_kick_l": (1, 46, "HUB_IDLE", "HUB_IDLE"),
        "free_kick_r": (1, 46, "HUB_IDLE", "HUB_IDLE"),
        "jump_block": (1, 30, "HUB_RUN", "HUB_RUN"),
        "turn_to_run_l": (1, 30, "HUB_IDLE", "HUB_RUN"),
        "turn_to_run_r": (1, 30, "HUB_IDLE", "HUB_RUN"),
        "roll_to_sit_left": (35, 85, "GROUND_GK", "GROUND_SIT"),
        "roll_to_sit_right": (35, 85, "GROUND_GK", "GROUND_SIT"),
        "gk_idle": (1, 40, "HUB_GK", "HUB_GK"),
        "gk_idle_ball": (1, 20, "HUB_GK_BALL", "HUB_GK_BALL"),
        "raise_arms": (32, 90, "HUB_IDLE", "HUB_IDLE"),
        "gk_block_short_l": (1, 60, "HUB_GK", "GROUND_GK"),
        "gk_block_short_r": (1, 60, "HUB_GK", "GROUND_GK"),
        "bind_idle_to_run": (1, 8, "HUB_IDLE", "HUB_RUN"),
        "bind_gk_ball_to_idle": (1, 8, "HUB_GK_BALL", "HUB_GK"),
    }

    by_stem = {p.stem: json.loads(p.read_text(encoding="utf-8-sig")) for p in files}
    assert "bind_ground_to_run" not in by_stem
    assert "bind_run_to_idle" not in by_stem
    for stem, (exp_s, exp_e, exp_sh, exp_eh) in expected_trims.items():
        assert stem in by_stem, f"Missing action JSON for {stem}"
        cfg = by_stem[stem]
        timing = cfg.get("timing", {})
        assert timing.get("frame_start") == exp_s, f"{stem}: expected frame_start={exp_s}, got {timing.get('frame_start')}"
        assert timing.get("frame_end") == exp_e, f"{stem}: expected frame_end={exp_e}, got {timing.get('frame_end')}"
        hubs = cfg.get("hubs", {})
        assert hubs.get("start_hub") == exp_sh, f"{stem}: expected start_hub={exp_sh}, got {hubs.get('start_hub')}"
        assert hubs.get("end_hub") == exp_eh, f"{stem}: expected end_hub={exp_eh}, got {hubs.get('end_hub')}"

    # Reverse-alias check: bind_run_to_idle resolves via bind_idle_to_run with swapped hubs & anchors (F08 <-> F01)
    from pipeline.core.action_library import get_action_metadata
    from pipeline.core.action_playback import is_reverse_action, resolve_reverse_frames, resolve_source_action

    assert resolve_source_action("bind_run_to_idle") == "bind_idle_to_run"
    assert is_reverse_action("bind_run_to_idle") is True
    assert get_action_hubs("bind_run_to_idle") == ("HUB_RUN", "HUB_IDLE")
    assert resolve_reverse_frames(list(range(1, 9)), 0, 10, hold_last=True) == [8, 7, 6, 5, 4, 3, 2, 1, 1, 1]

    rev_meta = get_action_metadata("bind_run_to_idle")
    src_meta = get_action_metadata("bind_idle_to_run")
    assert rev_meta["hubs"]["start_hub"] == "HUB_RUN"
    assert rev_meta["hubs"]["end_hub"] == "HUB_IDLE"
    assert rev_meta["anchors_by_view"]["CAM_front"]["start_anchor"] == src_meta["anchors_by_view"]["CAM_front"]["end_anchor"]
    assert rev_meta["anchors_by_view"]["CAM_front"]["end_anchor"] == src_meta["anchors_by_view"]["CAM_front"]["start_anchor"]


def test_hub_bridge_insertion_and_duration_invariance():
    # 1. HUB_IDLE -> HUB_RUN -> HUB_RUN -> HUB_IDLE
    actions = [
        {"action_id": "idle", "duration_sec": 1.0, "view": "CAM_side_right", "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.0, "x": 0.0, "y": 0.0}]},
        {"action_id": "fast_run", "duration_sec": 1.2, "view": "CAM_side_right", "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.2, "x": 180.0, "y": 0.0}]},
        {"action_id": "chip_l", "duration_sec": 1.7, "view": "CAM_side_right", "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.7, "x": 20.0, "y": 0.0}]},
        {"action_id": "disappointed", "duration_sec": 2.0, "view": "CAM_side_right", "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.0, "x": 0.0, "y": 0.0}]},
    ]
    orig_total = sum(a["duration_sec"] for a in actions)
    bridged = insert_hub_bridges_into_actions(actions, is_goalkeeper=False)
    act_ids = [a["action_id"] for a in bridged]

    # Expect bind_idle_to_run between idle and fast_run, NO bridge between fast_run and chip_l, and bind_run_to_idle between chip_l and disappointed
    assert act_ids == ["idle", "bind_idle_to_run", "fast_run", "chip_l", "bind_run_to_idle", "disappointed"]
    new_total = sum(a["duration_sec"] for a in bridged)
    assert abs(new_total - orig_total) < 1e-4, f"Total duration drifted: {orig_total} -> {new_total}"

    # Verify timestamp of chip_l start is 100% unchanged (1.0 + 1.2 = 2.2s)
    chip_idx = act_ids.index("chip_l")
    t_chip_start = sum(a["duration_sec"] for a in bridged[:chip_idx])
    assert abs(t_chip_start - 2.2) < 1e-4, f"Shot start time shifted: expected 2.2s, got {t_chip_start}"


def test_ground_to_run_and_gk_bridges():
    # Archived bind_ground_to_run must not be auto-injected for GROUND_FIELD -> HUB_RUN
    field_acts = [
        {"action_id": "get_tackled", "duration_sec": 1.6, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.6, "x": 30.0, "y": 0.0}]},
        {"action_id": "fast_run", "duration_sec": 1.5, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.5, "x": 150.0, "y": 0.0}]},
    ]
    bridged_field = insert_hub_bridges_into_actions(field_acts, is_goalkeeper=False)
    assert [a["action_id"] for a in bridged_field] == ["get_tackled", "fast_run"]

    # Goalkeeper standing transition: gk_idle_ball (HUB_GK_BALL) -> gk_idle (HUB_GK)
    gk_acts = [
        {"action_id": "gk_idle_ball", "duration_sec": 2.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.0, "x": 0.0, "y": 0.0}]},
        {"action_id": "gk_idle", "duration_sec": 1.5, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.5, "x": 0.0, "y": 0.0}]},
    ]
    bridged_gk = insert_hub_bridges_into_actions(gk_acts, is_goalkeeper=True)
    assert [a["action_id"] for a in bridged_gk] == ["gk_idle_ball", "bind_gk_ball_to_idle", "gk_idle"]

    # Archived bind_gk_idle_to_ball must not be auto-injected for HUB_GK -> HUB_GK_BALL
    gk_idle_to_ball = [
        {"action_id": "gk_idle", "duration_sec": 1.5, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.5, "x": 0.0, "y": 0.0}]},
        {"action_id": "gk_idle_ball", "duration_sec": 2.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.0, "x": 0.0, "y": 0.0}]},
    ]
    bridged_no_idle_to_ball = insert_hub_bridges_into_actions(gk_idle_to_ball, is_goalkeeper=True)
    assert [a["action_id"] for a in bridged_no_idle_to_ball] == ["gk_idle", "gk_idle_ball"]


def test_open_play_and_keeper_freeze_rule_with_bridges():
    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "outcome": "gk_catch",
        "target": "goal_right_down",
        "passer_setup": "flank_cross",
        "finish_type": "chip",
        "cast": {"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
    }
    tl = generate_timeline_from_playbook(pb)
    striker = next(e for e in tl["entities"] if e["entity_id"] == "player_striker")
    striker_ids = [a["action_id"] for a in striker["actions"]]
    # Striker finishes chip_l/r (HUB_RUN) and transitions via bind_run_to_idle into disappointed (HUB_IDLE)
    assert "bind_run_to_idle" in striker_ids, f"Expected bind_run_to_idle in striker actions: {striker_ids}"

    # Keeper Freeze Rule check (final two route points after landing must have 0 drift)
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    last_gk_act = gk["actions"][-1]
    assert not last_gk_act["action_id"].startswith("bind_"), "GK must freeze in save/follow-up, never in a bridge action"
    r_prev, r_end = last_gk_act["routes"][-2], last_gk_act["routes"][-1]
    assert abs(r_end["x"] - r_prev["x"]) < 1e-4
    assert abs(r_end["y"] - r_prev["y"]) < 1e-4
