"""Regression tests for FotMob deadball ingest & resolver fixes (all 7 deadball_01..07 scenarios)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = PROJECT_ROOT / "engine"
for p in (PROJECT_ROOT, ENGINE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load_and_convert(scenario_name: str):
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    raw = json.loads((PROJECT_ROOT / "config" / "scenarios" / scenario_name).read_text(encoding="utf-8"))
    ev = MatchEventPayload(**{k: v for k, v in raw.items() if k in MatchEventPayload.model_fields})
    pb = convert_match_event_to_playbook(ev)
    tl = generate_timeline_from_playbook(pb)
    return pb, tl


def test_deadball_01_and_02_penalty_rebounds_wire_followup_and_goal_event():
    # 01: Self rebound (Olise -> Flekken block -> Olise scores)
    pb1, tl1 = _load_and_convert("deadball_01_penalty_rebound_self.json")
    assert pb1["playbook_type"] == "penalty"
    assert pb1["is_goal"] is False
    assert pb1["gk_behavior"] == "block"
    assert pb1["has_followup"] is True
    assert pb1["followup_actor"] == "shooter"
    assert pb1["cast"]["shooter"] == "olise"
    ge1 = tl1["goal_event"]
    assert ge1["is_goal"] is True
    assert ge1["is_rebound"] is True
    assert ge1["scoring_player"] == "olise"
    assert ge1["finish_label"] == "NACHSCHUSS"

    # 02: Teammate rebound (Kane -> Flekken block -> Musiala scores & celebrates!)
    pb2, tl2 = _load_and_convert("deadball_02_penalty_rebound_teammate.json")
    assert pb2["playbook_type"] == "penalty"
    assert pb2["is_goal"] is False
    assert pb2["has_followup"] is True
    assert pb2["followup_actor"] == "attacker"
    assert pb2["followup_player"] == "musiala"
    assert pb2["cast"]["shooter"] == "kane"
    ge2 = tl2["goal_event"]
    assert ge2["is_goal"] is True
    assert ge2["scoring_player"] == "musiala"
    assert ge2["finish_label"] == "NACHSCHUSS"


def test_deadball_03_04_05_freekick_wall_rebound_and_cross_header():
    # 03: Direct left-foot 19m freekick with 4-man Leverkusen Core-15 wall (no friedl!)
    pb3, tl3 = _load_and_convert("deadball_03_freekick_direct_left_wall.json")
    assert pb3["delivery_type"] == "direct_shot"
    assert pb3["shooter_foot"] == "left"
    assert len(pb3["cast"]["wall"]) == 4
    assert "friedl" not in pb3["cast"]["wall"]
    assert tl3["goal_event"]["scoring_player"] == "olise"

    # 04: 25m freekick rebound teammate (Kane -> Flekken block -> Musiala scores!)
    pb4, tl4 = _load_and_convert("deadball_04_freekick_rebound_teammate.json")
    assert pb4["has_followup"] is True
    assert pb4["followup_actor"] == "attacker"
    assert pb4["followup_player"] == "musiala"
    assert pb4["cast"]["shooter"] == "kane"
    assert len(pb4["cast"]["wall"]) == 4
    assert "friedl" not in pb4["cast"]["wall"]
    assert tl4["goal_event"]["scoring_player"] == "musiala"
    assert tl4["goal_event"]["finish_label"] == "NACHSCHUSS"

    # 05: 32m half-space freekick cross + header (Kimmich -> Tah, 2-man wall)
    pb5, tl5 = _load_and_convert("deadball_05_freekick_cross_header.json")
    assert pb5["delivery_type"] == "cross"
    assert pb5["finish_type"] == "header"
    assert pb5["cast"]["passer"] == "kimmich"
    assert pb5["cast"]["striker"] == "tah"
    assert len(pb5["cast"]["wall"]) == 2
    assert "friedl" not in pb5["cast"]["wall"]
    assert tl5["goal_event"]["scoring_player"] == "tah"
    assert tl5["goal_event"]["finish_label"] == "KOPFBALL"


def test_deadball_06_and_07_corners_preserve_header_and_short_finesse():
    pb6, tl6 = _load_and_convert("deadball_06_corner_cross_header.json")
    assert pb6["delivery_type"] == "cross"
    assert pb6["finish_type"] == "header"
    assert tl6["goal_event"]["scoring_player"] == "kane"

    pb7, tl7 = _load_and_convert("deadball_07_corner_short_finesse.json")
    assert pb7["delivery_type"] == "short"
    assert pb7["finish_type"] == "finesse"
    assert tl7["goal_event"]["scoring_player"] == "musiala"


def test_german_fotmob_ticker_fallback_and_structured_priority():
    from pipeline.core.event_ingest import (
        MatchEventPayload,
        _extract_german_ticker_hints,
        convert_match_event_to_playbook,
    )

    hints = _extract_german_ticker_hints(
        "Flekken lässt den Ball nach vorne abklatschen, Nachschuss per Kopfball!"
    )
    assert hints["is_rebound"] is True
    assert hints["body_part"] == "head"
    assert hints["finish_type"] == "header"

    # Ticker-only fallback without explicit is_rebound flag triggers penalty rebound
    ev = MatchEventPayload(
        event_type="penalty",
        ticker_text="Flekken lässt den Strafstoß prallen, doch Musiala staubt im Nachschuss ab!",
        initial_shooter_id="kane",
        shooter_id="musiala",
        goalkeeper_id="flekken",
        home_team="bayern_muenchen",
        away_team="bayer_leverkusen",
    )
    pb = convert_match_event_to_playbook(ev)
    assert pb["has_followup"] is True
    assert pb["followup_player"] == "musiala"

    # Structured field always wins over ticker_text
    ev_override = MatchEventPayload(
        event_type="corner",
        ticker_text="Kopfball nach kurzer Ecke!",
        body_part="right_foot",
        finish_type="finesse",
        shot_modifier="short_corner",
        passer_id="kimmich",
        shooter_id="musiala",
        goalkeeper_id="flekken",
        home_team="bayern_muenchen",
        away_team="bayer_leverkusen",
    )
    pb_ov = convert_match_event_to_playbook(ev_override)
    assert pb_ov["finish_type"] == "finesse"
