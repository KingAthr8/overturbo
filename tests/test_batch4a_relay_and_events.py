"""Unit & integration tests for Audit Batch 4a:
1. deadball_relay.py: readable 1st->2nd-post X/Y spacing (home & away symmetric) +
   automatic assist_name propagation for relay goals (suppressed on miss_over).
2. Canonical timeline['events'] mirror populated cleanly for goal, save, and miss timelines
   while keeping timeline['goal_event'] 100% intact.
"""
from __future__ import annotations

import math

from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook


def _fk_relay_pb(goal_side: str = "home", outcome: str | None = None):
    pb = {
        "playbook_type": "freekick",
        "view": "side_view",
        "goal_side": goal_side,
        "is_away_goal": (goal_side == "away"),
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "broadcast_overlay_style": "bundesliga_creator",
        "delivery_type": "cross",
        "finish_type": "header",
        "target": "goal_right_corner",
        "is_goal": (outcome is None),
        "spot_pos": ([30.0, -22.0] if goal_side == "away" else [-30.0, 22.0]),
        "relay": {"actor": "olise", "action": "header"},
        "cast": {"shooter": "kimmich", "striker": "kane", "gk": "flekken", "wall": ["tapsoba", "bade"]},
    }
    if outcome is not None:
        pb["outcome"] = outcome
    return pb


def test_freekick_cross_relay_spacing_and_assist_home_and_away():
    for gs in ("home", "away"):
        tl = generate_timeline_from_playbook(_fk_relay_pb(gs))
        rel = next(e for e in tl["entities"] if e.get("entity_id") == "player_relay")
        stk = next(e for e in tl["entities"] if e.get("entity_id") == "player_striker")

        # Compute final contact positions (spawn + run-in route)
        def _contact_pos(ent):
            x = float(ent["spawn_offset"]["x"])
            y = float(ent["spawn_offset"]["y"])
            for a in ent.get("actions") or []:
                if a.get("action_id") == "header":
                    break
                rts = a.get("routes") or []
                if rts:
                    x += float(rts[-1]["x"])
                    y += float(rts[-1]["y"])
            return x, y

        rx, ry = _contact_pos(rel)
        sx, sy = _contact_pos(stk)
        sep_px = math.hypot(rx - sx, ry - sy)
        assert sep_px >= 65.0, f"Expected clearly readable 1st->2nd-post separation ({gs}), got {sep_px:.1f}px"

        # Assist propagated into goal_event, render, UI lower-third, and events[]
        assert tl["goal_event"]["assist_name"] == "olise"
        assert tl["render"]["assist_name"] == "olise"
        lt = next(u for u in (tl.get("ui_elements") or []) if u.get("sub_type") == "goal_lower_third")
        assert "OLIS" in str(lt.get("assist_name", "")).upper()

        ev = tl["events"][0]
        assert ev["type"] == "goal"
        assert ev["is_goal"] is True
        assert ev["assist_name"] == "olise"
        assert ev["source"] == "goal_event"


def test_freekick_cross_relay_miss_over_suppresses_assist_and_mirrors_event():
    tl = generate_timeline_from_playbook(_fk_relay_pb("home", outcome="miss_over"))
    assert tl["goal_event"]["is_goal"] is False
    assert not tl["goal_event"].get("assist_name")
    assert len(tl.get("events") or []) == 1
    ev = tl["events"][0]
    assert ev["type"] == "miss"
    assert ev["is_goal"] is False
    assert ev["outcome"] == "miss_over"
    assert ev["assist_name"] == ""
    assert ev["source"] == "goal_event"


def test_events_mirror_on_open_play_gk_save():
    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "outcome": "gk_catch",
        "cast": {"striker": "kane", "gk": "flekken"},
        "steps": [
            {
                "step_type": "finish",
                "actor": "kane",
                "start_pos": {"x": 850.0, "y": 870.0},
                "finish_type": "power",
                "finish_target": "goal_left_corner",
                "outcome": "gk_catch",
                "gk_behavior": "catch",
            }
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    assert len(tl.get("events") or []) == 1
    ev = tl["events"][0]
    assert ev["type"] == "save"
    assert ev["is_goal"] is False
    assert ev["outcome"] == "gk_catch"
    assert ev["t_event"] > 0.4
    assert ev["assist_name"] == ""
    assert ev["source"] == "goal_event"
