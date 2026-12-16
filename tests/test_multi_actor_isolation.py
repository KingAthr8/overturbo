"""End-to-end multi-actor isolation, tackle ownership, and team/kit tests.

Reproduces the exact Mainz 05 vs. SC Freiburg UI payload:
  - Posch tackles Eggestein (ball_spawn.actor_id = "eggestein")
  - Posch passes to Koenigsdoerffer
  - Koenigsdoerffer finishes & celebrates
  - defense_behavior_model = "high_press_recovery" + ambient_crowd = "full"
"""
from __future__ import annotations

import math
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


def _point_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))


def _build_mainz_freiburg_ui_payload(*, omit_secondary: bool = False) -> dict:
    tackle_step = {
        "step_type": "tackle",
        "actor": "posch",
        "tackle_style": "stand",
        "start_pos": {"x": 650.0, "y": 980.0},
        "target_pos": {"x": 850.0, "y": 940.0},
    }
    if not omit_secondary:
        tackle_step["secondary_actor"] = "eggestein"

    return {
        "playbook_type": "open_play",
        "view": "front_view",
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
        "defense_behavior_model": "high_press_recovery",
        "defense_line_offset_m": 0.0,
        "ball_spawn": {"actor_id": "eggestein"},
        "cast": {
            "striker": "koenigsdoerffer",
            "goalkeeper": "atubolu",
            "defender": "eggestein",
        },
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "spawn_pos": {"x": 650.0, "y": 980.0},
                "actions": [
                    {
                        "action_type": "tackle",
                        "tackle_style": "stand",
                        "secondary_actor": None if omit_secondary else "eggestein",
                        "target_pos": {"x": 850.0, "y": 940.0},
                    },
                    {
                        "action_type": "pass",
                        "target_actor": "p2",
                        "target_pos": {"x": 1150.0, "y": 820.0},
                    },
                ],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "spawn_pos": {"x": 1150.0, "y": 840.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [
            tackle_step,
            {
                "step_type": "pass",
                "actor": "posch",
                "secondary_actor": "koenigsdoerffer",
                "start_pos": {"x": 850.0, "y": 940.0},
                "target_pos": {"x": 1150.0, "y": 820.0},
            },
            {
                "step_type": "finish",
                "actor": "koenigsdoerffer",
                "start_pos": {"x": 1150.0, "y": 820.0},
                "target_pos": {"x": 1280.0, "y": 710.0},
                "outcome": "goal",
            },
        ],
    }


def _assert_all_isolation_invariants(tl: dict) -> None:
    entities = tl["entities"]

    # 1. Uniqueness: exactly 1 entity for posch, eggestein, koenigsdoerffer
    by_pid = {}
    for ent in entities:
        pid = str(ent.get("player_id") or "").lower()
        by_pid.setdefault(pid, []).append(ent)

    for required in ("posch", "eggestein", "koenigsdoerffer"):
        assert len(by_pid.get(required, [])) == 1, f"Expected exactly 1 entity for {required}, got {len(by_pid.get(required, []))}"

    posch = by_pid["posch"][0]
    eggestein = by_pid["eggestein"][0]
    koenig = by_pid["koenigsdoerffer"][0]

    # 2. Clean separation at t = 0.0 (no 3-man stack!)
    px, py = float(posch["spawn_offset"]["x"]), float(posch["spawn_offset"]["y"])
    ex, ey = float(eggestein["spawn_offset"]["x"]), float(eggestein["spawn_offset"]["y"])
    kx, ky = float(koenig["spawn_offset"]["x"]), float(koenig["spawn_offset"]["y"])

    assert math.hypot(kx - ex, ky - ey) > 150.0, f"Koenigsdoerffer too close to Eggestein at t=0: {(kx, ky)} vs {(ex, ey)}"
    assert math.hypot(kx - px, ky - py) > 150.0, f"Koenigsdoerffer too close to Posch at t=0: {(kx, ky)} vs {(px, py)}"
    assert math.hypot(px - ex, py - ey) > 80.0, f"Posch needs approach distance > 80px to Eggestein: {(px, py)} vs {(ex, ey)}"
    assert abs(kx - 1150.0) < 5.0 and abs(ky - 840.0) < 5.0, f"Koenigsdoerffer displaced from own track spawn: {(kx, ky)}"

    # 3. Exact role assignment (0 friendly fire!)
    eggestein_acts = [a["action_id"] for a in eggestein["actions"]]
    koenig_acts = [a["action_id"] for a in koenig["actions"]]
    posch_acts = [a["action_id"] for a in posch["actions"]]

    assert "get_tackled" in eggestein_acts, f"Eggestein must receive get_tackled, got {eggestein_acts}"
    assert "get_tackled" not in koenig_acts, f"Friendly fire! Koenigsdoerffer got get_tackled: {koenig_acts}"
    assert "get_tackled" not in posch_acts, f"Posch got get_tackled: {posch_acts}"
    for ent in entities:
        if str(ent.get("player_id") or "").lower() != "eggestein":
            assert "get_tackled" not in [a["action_id"] for a in ent.get("actions", [])]

    assert any(a in ("pass_l", "pass_r", "slide_tackle", "clean_tackle") for a in posch_acts)
    assert any(a.startswith(("powershot", "volley", "finesse", "chip", "header")) for a in koenig_acts), (
        f"Koenigsdoerffer must execute finish shot, got {koenig_acts}"
    )
    assert "raise_arms" in koenig_acts, f"Koenigsdoerffer must celebrate, got {koenig_acts}"
    assert tl["goal_event"]["scoring_player"] == "koenigsdoerffer"
    assert tl["goal_event"]["scorer_id"] == "player_koenigsdoerffer"

    # 4. Correct teams & kits (0 Mainz defenders!)
    assert posch["club_id"] == "mainz_05"
    assert koenig["club_id"] == "mainz_05"
    assert eggestein["club_id"] == "sc_freiburg"

    chain_ents = [e for e in entities if e.get("is_defense_chain")]
    assert len(chain_ents) == 4, f"Expected 4 defense_behavior defenders, got {len(chain_ents)}"
    for d in chain_ents:
        assert d["club_id"] == "sc_freiburg", f"Defense chain player {d['player_id']} has wrong club: {d['club_id']}"

    # 5. No penalty-box clumping within < 1.8m of Koenigsdoerffer's shot corridor
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home"}, paths_cfg)
    bg_ctx["paths_cfg"] = paths_cfg
    pitch = Pitch(bg_ctx=bg_ctx)
    klx, kly = pitch.screen_to_logical(kx, ky)
    for d in chain_ents:
        dlx, dly = pitch.screen_to_logical(float(d["spawn_offset"]["x"]), float(d["spawn_offset"]["y"]))
        dist_m = _point_seg_dist(dlx, dly, klx, kly, -52.5, 0.0)
        assert dist_m >= 1.8, f"Auto defender {d['player_id']} spawned in shooter corridor ({dist_m:.2f}m < 1.8m)"


def test_mainz_vs_freiburg_strict_multi_actor_isolation():
    tl = generate_timeline_from_playbook(_build_mainz_freiburg_ui_payload(omit_secondary=False))
    _assert_all_isolation_invariants(tl)


def test_mainz_vs_freiburg_missing_secondary_actor_never_causes_friendly_fire():
    tl = generate_timeline_from_playbook(_build_mainz_freiburg_ui_payload(omit_secondary=True))
    _assert_all_isolation_invariants(tl)
