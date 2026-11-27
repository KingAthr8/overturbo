"""
Paket H1: Unit- & Integrations-Tests für Live-Daten-Härtung.

Testet:
1. Scoreboard-Uhr-Parser ("53'", "53", "53:00", "53:24", "90+2'", "90+2", "45+1'") — nie 46:00.
2. Corner + is_rebound Routing (`event_type="corner"` UND `event_type="shot"` + `play_pattern="from_corner"`)
   -> `CornerPlaybook` mit `has_followup=True`, `initial_body_part="head"`, Same-Player ohne `"weiser"`-Crash,
   und dynamischer Clip-Dauer + `goal_event` für Nachschuss-Tor.
3. Rebound-Finish-Entkopplung: > 7 m / `goal_middle_high` -> echter Schuss statt blindem `tap_in`;
   Open-Play Rebound unterstützt `initial_body_part="head"` und Same-Player ohne `"weiser"`-Fallback.
4. `player_display_overrides` in UI-Resolver, Close-Up-Torkarte, Kommentar-Script und Lineup-Badges.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from pipeline.core.live_ingest_helpers import (
    build_scoreboard_clock_drawtext,
    format_match_minute_badge,
    parse_match_clock,
    resolve_corner_side,
    resolve_player_display,
    resolve_rebound_finish_spec,
)
from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.resolvers.ui_resolver import (
    build_creator_broadcast_elements,
    resolve_player_full_name,
)
from pipeline.core.celebration_closeup import build_celebration_closeup_job_config
from pipeline.core.audio_sfx import generate_commentary_script


# ==============================================================================
# 1. Scoreboard-Uhr-Parser
# ==============================================================================

def test_match_clock_parser_regular_minutes():
    for raw in ("53'", "53", "53:00"):
        parsed = parse_match_clock(raw)
        assert parsed["mode"] == "running"
        assert parsed["total_seconds"] == 53 * 60
        assert parsed["minute_badge"] == "53'"

        clk = build_scoreboard_clock_drawtext(raw)
        assert clk["is_stoppage"] is False
        assert "(3180+t)" in clk["text"]
        assert "2760" not in clk["text"]  # nie Fallback auf 46:00!

    parsed_sec = parse_match_clock("53:24")
    assert parsed_sec["mode"] == "running"
    assert parsed_sec["total_seconds"] == 53 * 60 + 24


def test_match_clock_parser_stoppage_time():
    for raw, exp_badge, exp_base, exp_add in [
        ("90+2'", "90+2'", 90, 2),
        ("90+2", "90+2'", 90, 2),
        ("45+1'", "45+1'", 45, 1),
        ("90:00+4", "90+4'", 90, 4),
    ]:
        parsed = parse_match_clock(raw)
        assert parsed["mode"] == "stoppage"
        assert parsed["base_minutes"] == exp_base
        assert parsed["stoppage_minutes"] == exp_add
        assert parsed["minute_badge"] == exp_badge
        assert format_match_minute_badge(raw) == exp_badge

        clk = build_scoreboard_clock_drawtext(raw)
        assert clk["is_stoppage"] is True
        assert f"{exp_base}+{exp_add}" in clk["text"]
        assert "'" not in clk["text"]  # kein ASCII-Single-Quote in FFmpeg drawtext!
        assert "2760" not in clk["text"]


def test_creator_scoreboard_clock_never_falls_back_to_46():
    paths_cfg = {"ui_font": "C:/Windows/Fonts/bahnschrift.ttf"}
    assets_root = ROOT / "assets"
    bg_ctx = {"canvas": {"w": 1440, "h": 2560}}

    for minute_str, expected_substr in [("53'", "(3180+t)"), ("90+2'", "90+2")]:
        render_cfg = {
            "aspect_ratio": "9:16",
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "match_context": {
                "home_team": "werder_bremen",
                "away_team": "vfb_stuttgart",
                "home_score": 0,
                "away_score": 0,
                "time_str": minute_str,
            },
            "goal_event": {"is_goal": False},
        }
        els = build_creator_broadcast_elements(render_cfg, paths_cfg, assets_root, bg_ctx)
        clock_els = [e for e in els if e.get("sub_type") == "creator_clock"]
        assert len(clock_els) == 1
        assert expected_substr in clock_els[0]["text"]
        assert "2760" not in clock_els[0]["text"]


# ==============================================================================
# 2. Corner + is_rebound Routing & Same-Player / Header
# ==============================================================================

def test_corner_rebound_routes_to_corner_playbook_same_player_header():
    for ev_type in ("shot", "open_play", "corner"):
        ev = MatchEventPayload(
            event_id=f"test_friedl_{ev_type}",
            event_type=ev_type,
            play_pattern="from_corner",
            coord_system="normalized_100",
            corner_side="left",
            start_x=92.5,
            start_y=42.0,
            end_x=92.5,
            end_y=42.0,
            initial_start_x=91.5,
            initial_start_y=51.0,
            goal_mouth_y=49.6,
            goal_mouth_z=2.24,
            outcome="goal",
            shooter_id="friedl",
            initial_shooter_id="friedl",
            initial_body_part="head",
            passer_id="lynen",
            goalkeeper_id="bredlow",
            defender_id="chabot",
            body_part="right_foot",
            is_rebound=True,
            initial_shot_outcome="gk_block",
            home_team="werder_bremen",
            away_team="vfb_stuttgart",
            attacking_team="werder_bremen",
            defending_team="vfb_stuttgart",
            home_kit="away",
            away_kit="away",
            view="front_view",
            target_goal_side="home",
            score_home=0,
            score_away=0,
            minute="53'",
            celebration_closeup=True,
        )
        pb = convert_match_event_to_playbook(ev, project_root=ROOT)
        assert pb["playbook_type"] == "corner"
        assert pb["corner_side"] == "left"
        assert pb["finish_type"] == "header"
        assert pb["is_goal"] is False
        assert pb["gk_behavior"] == "block"
        assert pb["block_direction"] == "ins_feld"
        assert pb["has_followup"] is True
        assert pb["followup_actor"] == "striker"
        assert pb["followup_target"] == "goal_middle_high"
        assert pb["followup_action"] == "power"  # 9.6m + goal_middle_high -> kein tap_in!
        assert pb["cast"]["kicker"] == "lynen"
        assert pb["cast"]["striker"] == "friedl"
        assert "weiser" not in str(pb["cast"])


def test_corner_rebound_omitted_initial_shooter_uses_shooter_not_kicker():
    ev = MatchEventPayload(
        event_type="shot",
        play_pattern="from_corner",
        coord_system="normalized_100",
        start_x=92.5,
        start_y=42.0,
        end_x=92.5,
        end_y=42.0,
        goal_mouth_y=49.6,
        goal_mouth_z=2.24,
        outcome="goal",
        shooter_id="friedl",
        passer_id="lynen",
        goalkeeper_id="bredlow",
        body_part="right_foot",
        is_rebound=True,
        initial_shot_outcome="gk_block",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        home_kit="away",
        away_kit="away",
        view="front_view",
    )
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    assert pb["playbook_type"] == "corner"
    assert pb["cast"]["kicker"] == "lynen"
    assert pb["cast"]["striker"] == "friedl"
    assert pb["followup_actor"] == "striker"
    assert pb["finish_type"] == "header"


def test_corner_rebound_timeline_has_full_duration_and_followup_goal_event():
    ev = MatchEventPayload(
        event_type="shot",
        play_pattern="from_corner",
        coord_system="normalized_100",
        corner_side="left",
        start_x=92.5,
        start_y=42.0,
        end_x=92.5,
        end_y=42.0,
        initial_start_x=91.5,
        initial_start_y=51.0,
        goal_mouth_y=49.6,
        goal_mouth_z=2.24,
        outcome="goal",
        shooter_id="friedl",
        initial_shooter_id="friedl",
        initial_body_part="head",
        passer_id="lynen",
        goalkeeper_id="bredlow",
        defender_id="chabot",
        body_part="right_foot",
        is_rebound=True,
        initial_shot_outcome="gk_block",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        attacking_team="werder_bremen",
        defending_team="vfb_stuttgart",
        home_kit="away",
        away_kit="away",
        view="front_view",
        target_goal_side="home",
        score_home=0,
        score_away=0,
        minute="53'",
        celebration_closeup=True,
    )
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    pb["home_gk_kit"] = "gk_away"
    pb["away_gk_kit"] = "gk_away"
    pb["gk_kit"] = "gk_away"
    tl = generate_timeline_from_playbook(pb)

    ge = tl.get("goal_event") or {}
    assert ge.get("is_goal") is True
    assert ge.get("scorer_id") == "friedl"
    assert ge.get("target") == "goal_middle_high"
    assert float(ge.get("t_goal", 0.0)) > 3.0
    assert float(tl["render"]["duration_sec"]) >= float(ge["t_goal"]) + 3.0
    # Same-Player: keine doppelte player_attacker-Entity!
    ent_ids = [e.get("entity_id") for e in tl.get("entities", [])]
    assert "player_kicker" in ent_ids
    assert "player_striker" in ent_ids
    assert "player_attacker" not in ent_ids


# ==============================================================================
# 3. Rebound-Finish-Entkopplung & Open-Play Same-Player/Header
# ==============================================================================

def test_rebound_finish_spec_avoids_blind_tap_in():
    # Distanz > 7m -> echter Schuss
    spec_dist = resolve_rebound_finish_spec("right_foot", None, "goal_left_down", 9.6)
    assert spec_dist["open_play_finish_type"] == "power"
    assert spec_dist["corner_followup_action"] == "power"
    assert spec_dist["action_id"] == "powershot_r"

    # Hoch unter die Latte (auch bei kurzer Distanz) -> echter Schuss
    spec_high = resolve_rebound_finish_spec("left_foot", None, "goal_middle_high", 5.5)
    assert spec_high["open_play_finish_type"] == "power"
    assert spec_high["action_id"] == "powershot_l"

    # Kurzer flacher Abstauber <= 7m ohne explizites finish_type -> tap_in
    spec_tap = resolve_rebound_finish_spec("right_foot", None, "goal_left_down", 4.5)
    assert spec_tap["open_play_finish_type"] == "tap_in"
    assert spec_tap["corner_followup_action"] == "tap_in"
    assert spec_tap["action_id"] == "pass_r"


def test_open_play_rebound_allows_same_player_and_header_without_weiser():
    ev = MatchEventPayload(
        event_type="open_play",
        play_pattern="regular_play",
        coord_system="normalized_100",
        start_x=92.5,
        start_y=42.0,
        end_x=92.5,
        end_y=42.0,
        initial_start_x=91.5,
        initial_start_y=51.0,
        goal_mouth_y=49.6,
        goal_mouth_z=2.24,
        outcome="goal",
        shooter_id="friedl",
        initial_shooter_id="friedl",
        initial_body_part="head",
        passer_id="lynen",
        goalkeeper_id="bredlow",
        body_part="right_foot",
        is_rebound=True,
        initial_shot_outcome="gk_block",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        home_kit="away",
        away_kit="away",
        view="front_view",
    )
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    assert pb["playbook_type"] == "open_play"
    steps = pb["steps"]
    assert len(steps) == 3
    assert steps[0]["actor"] == "friedl"
    assert steps[0]["action_override"] == "header"
    assert steps[0]["finish_type"] == "header"
    assert steps[2]["actor"] == "friedl"
    assert steps[2]["finish_type"] == "power"  # nicht blind tap_in!
    assert "weiser" not in str(steps)


# ==============================================================================
# 4. player_display_overrides (UI-Resolver, Torkarte, Kommentar, Lineup)
# ==============================================================================

def test_player_display_overrides_end_to_end():
    overrides = {
        "fullkrug": {"number": 10},
        "lynen": {"name": "Paul Erevbenagie", "number": 38},
    }

    # 1. Helper & UI-Resolver
    name_f, num_f = resolve_player_display("fullkrug", "werder_bremen", ROOT, overrides, resolve_player_full_name)
    assert name_f == "NICLAS FÜLLKRUG"
    assert num_f == 10

    name_l, num_l = resolve_player_display("lynen", "werder_bremen", ROOT, overrides, resolve_player_full_name)
    assert name_l == "PAUL EREVBENAGIE"
    assert num_l == 38
    assert resolve_player_full_name("lynen", "werder_bremen", ROOT, display_overrides=overrides) == "PAUL EREVBENAGIE"

    # 2. Celebration Close-Up Torkarte
    tl_mock = {
        "duration_sec": 6.5,
        "entities": [{"entity_id": "player_striker", "player_id": "fullkrug", "club_id": "werder_bremen", "kit_id": "away"}],
        "playbook": {"celebration_closeup": True, "player_display_overrides": overrides},
        "goal_event": {"is_goal": True, "t_goal": 2.0, "scoring_team": "werder_bremen", "scorer_id": "fullkrug", "distance_m": 18.2},
    }
    render_mock = {
        "celebration_closeup": True,
        "celebration_transition": "wipe",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "match_context": {"home_team": "werder_bremen", "away_team": "vfb_stuttgart", "home_score": 3, "away_score": 0, "time_str": "90+2'"},
        "goal_event": tl_mock["goal_event"],
        "player_display_overrides": overrides,
    }
    cc_cfg = build_celebration_closeup_job_config(tl_mock, render_mock, {}, ROOT / "assets", 1440, 2560)
    assert cc_cfg is not None
    assert cc_cfg["scorer_id"] == "fullkrug"  # Ready-Pool Sprite bleibt unverändert!
    assert cc_cfg["scorer_name"] == "NICLAS FÜLLKRUG"
    assert cc_cfg["number"] == 10  # Override statt statischer #11!
    assert cc_cfg["score_display"] == "4 : 0"
    assert cc_cfg["minute_str"] == "90+2'"

    # 3. Kommentar-Script nutzt Override-Namen
    com = generate_commentary_script(
        timeline={"render": {"playbook_type": "open_play", "player_display_overrides": overrides}, "goal_event": {"is_goal": True}},
        playbook_data={"playbook_type": "open_play", "cast": {"passer": "lynen", "striker": "fullkrug", "gk": "bredlow"}, "player_display_overrides": overrides},
        project_root=ROOT,
    )
    assert "lynen" not in com.get("text", "").lower()

    # 4. Lineup-Badges übernehmen Override-Namen & -Nummer
    pb_lu = {
        "playbook_type": "lineup",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "home_gk_kit": "gk_away",
        "away_gk_kit": "gk_away",
        "gk_kit": "gk_away",
        "player_display_overrides": {"lynen": {"name": "Chuki", "number": 20}},
        "cast": {
            "home_team": {
                "formation": "4-2-3-1",
                "gk": "hein",
                "players": ["deman", "friedl", "pieper", "arthur", "reis", "regeer", "njinmah", "lynen", "dinkci", "fullkrug"],
            },
            "away_team": {
                "formation": "3-5-2",
                "gk": "bredlow",
                "players": ["chabot", "zagadou", "vagnoman", "mittelstaedt", "fuehrich", "stiller", "karazor", "leweling", "undav", "demirovic"],
            },
        },
    }
    tl_lu = generate_timeline_from_playbook(pb_lu)
    badge_pngs = [str(b.get("png", "")) for b in tl_lu.get("render", {}).get("badge_layers", [])]
    assert any("chuki_20_v2.png" in p for p in badge_pngs)
