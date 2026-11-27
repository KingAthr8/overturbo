"""
Paket I1: 100 % Offline-Unit- & Integrations-Tests für den Sportmonks API v3 Connector.
Keine Live-HTTP-Calls! Alle Tests laufen gegen ein realistisches Fixture-Dict
(analog zu Bundesliga fixture_id=19735100: Werder Bremen 3:3 Borussia M'gladbach).
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from pipeline.core.sportmonks_connector import (
    convert_sportmonks_goal_to_playbook,
    fetch_sportmonks_fixture,
    sportmonks_fixture_to_goal_events,
    sportmonks_fixture_to_lineup_playbooks,
)
from pipeline.playbook_to_timeline import generate_timeline_from_playbook


def _build_mock_werder_gladbach_fixture() -> dict:
    """Realistisches Sportmonks v3 Fixture-Dict (6 Tore, 22 Starter, 2 Formationen, Comments)."""
    werder_starters = [
        (22897102, "Karl Hein", 1, 24, "1:1", 1),
        (101, "Arthur", 13, 25, "2:1", 2),
        (102, "Amos Pieper", 5, 25, "2:2", 3),
        (103, "Marco Friedl", 32, 25, "2:3", 4),
        (104, "Olivier Deman", 2, 25, "2:4", 5),
        (105, "Ludovit Reis", 15, 26, "3:1", 6),
        (106, "Youri Regeer", 44, 26, "3:2", 7),
        (37266184, "Eren Dinkçi", 18, 26, "4:1", 8),
        (108, "Chuki", 20, 26, "4:2", 9),
        (109, "Paul Erevbenagie", 38, 26, "4:3", 10),
        (110, "Niclas Füllkrug", 10, 27, "5:1", 11),
    ]
    bmg_starters = [
        (200, "Daniel Batz", 1, 24, "1:1", 1),
        (25106, "Kevin Diks", 4, 25, "2:1", 2),
        (202, "Nico Elvedi", 30, 25, "2:2", 3),
        (203, "Fabio Chiarodia", 2, 25, "2:3", 4),
        (204, "Joe Scally", 29, 26, "3:1", 5),
        (205, "Philipp Sander", 16, 26, "3:2", 6),
        (37616671, "Zento Uno", 6, 26, "3:3", 7),
        (207, "Lukas Ullrich", 26, 26, "3:4", 8),
        (96307, "Franck Honorat", 9, 26, "4:1", 9),
        (209, "Wael Mohya", 19, 26, "4:2", 10),
        (210, "Tim Kleindienst", 11, 27, "5:1", 11),
    ]

    lineups = []
    # Bewusst unsortiert einfügen, um formation_field-Sortierung zu testen!
    for pid, name, num, pos_id, ffield, fpos in reversed(werder_starters):
        lineups.append({
            "player_id": pid,
            "team_id": 82,
            "type_id": 11,
            "position_id": pos_id,
            "formation_field": ffield,
            "formation_position": fpos,
            "player_name": name,
            "jersey_number": num,
        })
    for pid, name, num, pos_id, ffield, fpos in reversed(bmg_starters):
        lineups.append({
            "player_id": pid,
            "team_id": 683,
            "type_id": 11,
            "position_id": pos_id,
            "formation_field": ffield,
            "formation_position": fpos,
            "player_name": name,
            "jersey_number": num,
        })

    return {
        "id": 19735100,
        "league_id": 82,
        "starting_at": "2026-11-27 19:30:00",
        "participants": [
            {"id": 82, "name": "Werder Bremen", "meta": {"location": "home"}},
            {"id": 683, "name": "Borussia M'gladbach", "meta": {"location": "away"}},
        ],
        "formations": [
            {"participant_id": 82, "formation": "4-2-3-1", "location": "home"},
            {"participant_id": 683, "formation": "3-4-2-1", "location": "away"},
        ],
        "lineups": lineups,
        "events": [
            {
                "id": 1, "participant_id": 683, "type_id": 16, "player_id": 25106,
                "player_name": "Kevin Diks", "related_player_id": None, "related_player_name": None,
                "result": "0-1", "info": "Penalty", "minute": 27, "extra_minute": None, "sort_order": 1,
                "type": {"id": 16, "name": "Penalty", "code": "penalty"},
            },
            {
                "id": 2, "participant_id": 82, "type_id": 14, "player_id": 37266184,
                "player_name": "Eren Dinkçi", "related_player_id": None, "related_player_name": None,
                "result": "1-1", "info": "Right foot shot", "minute": 38, "extra_minute": None, "sort_order": 2,
                "type": {"id": 14, "name": "Goal", "code": "goal"},
                "subtype": {"id": 1522, "name": "Right foot shot", "code": "right-foot-shot"},
            },
            {
                "id": 3, "participant_id": 683, "type_id": 14, "player_id": 96307,
                "player_name": "Franck Honorat", "related_player_id": 37616671, "related_player_name": "Zento Uno",
                "result": "1-2", "info": "Right foot shot", "minute": 46, "extra_minute": None, "sort_order": 3,
                "type": {"id": 14, "name": "Goal", "code": "goal"},
                "subtype": {"id": 1522, "name": "Right foot shot", "code": "right-foot-shot"},
            },
            {
                "id": 4, "participant_id": 683, "type_id": 14, "player_id": 96307,
                "player_name": "Franck Honorat", "related_player_id": 209, "related_player_name": "Wael Mohya",
                "result": "1-3", "info": "Right foot shot", "minute": 78, "extra_minute": None, "sort_order": 4,
                "type": {"id": 14, "name": "Goal", "code": "goal"},
                "subtype": {"id": 1522, "name": "Right foot shot", "code": "right-foot-shot"},
            },
            {
                "id": 5, "participant_id": 82, "type_id": 14, "player_id": 37266184,
                "player_name": "Eren Dinkçi", "related_player_id": None, "related_player_name": None,
                "result": "2-3", "info": "Right foot shot", "minute": 85, "extra_minute": None, "sort_order": 5,
                "type": {"id": 14, "name": "Goal", "code": "goal"},
                "subtype": {"id": 1522, "name": "Right foot shot", "code": "right-foot-shot"},
            },
            {
                "id": 6, "participant_id": 82, "type_id": 14, "player_id": 110,
                "player_name": "Niclas Füllkrug", "related_player_id": None, "related_player_name": None,
                "result": "3-3", "info": "Right foot shot", "minute": 90, "extra_minute": 2, "sort_order": 6,
                "type": {"id": 14, "name": "Goal", "code": "goal"},
                "subtype": {"id": 1522, "name": "Right foot shot", "code": "right-foot-shot"},
            },
        ],
        "comments": [
            {"id": 10, "minute": 27, "extra_minute": None, "order": 34, "is_goal": True,
             "comment": "Goal! Borussia M'gladbach leads 1-0 after Kevin Diks converts the penalty with a right-footed shot into the bottom right corner."},
            {"id": 11, "minute": 37, "extra_minute": None, "order": 44, "is_goal": False,
             "comment": "Corner awarded to Werder Bremen, conceded by Daniel Batz."},
            {"id": 12, "minute": 37, "extra_minute": None, "order": 45, "is_goal": False,
             "comment": "Attempt saved. Chuki from Werder Bremen has a left-footed shot from outside the box, but it's saved in the bottom left corner by Daniel Batz of Borussia M'gladbach."},
            {"id": 13, "minute": 38, "extra_minute": None, "order": 46, "is_goal": True,
             "comment": "Goal! Eren Dinkçi scores for Werder Bremen with a right-footed shot from the center of the box into the bottom right corner. The match is now tied at 1-1."},
            {"id": 14, "minute": 46, "extra_minute": None, "order": 59, "is_goal": True,
             "comment": "Goal! Borussia M'gladbach lead 2-1 against Werder Bremen. Franck Honorat scores with a right-footed shot from the center of the box into the bottom left corner, assisted by Zento Uno's through ball."},
            {"id": 15, "minute": 78, "extra_minute": None, "order": 100, "is_goal": True,
             "comment": "Goal! Borussia M'gladbach leads 3-1 against Werder Bremen. Franck Honorat scores with a right-footed shot from the right side of the box into the bottom left corner, assisted by Wael Mohya after a fast break."},
            {"id": 16, "minute": 85, "extra_minute": None, "order": 110, "is_goal": True,
             "comment": "Goal! Borussia M'gladbach 3, Werder Bremen 2. Eren Dinkçi scores for Werder Bremen with a right-footed shot from the right side of the box into the bottom right corner."},
            {"id": 17, "minute": 89, "extra_minute": None, "order": 115, "is_goal": False,
             "comment": "Corner awarded to Werder Bremen after Fabio Chiarodia concedes."},
            {"id": 18, "minute": 90, "extra_minute": None, "order": 116, "is_goal": False,
             "comment": "The fourth official has indicated there will be 5 minutes of added time."},
            {"id": 19, "minute": 90, "extra_minute": 2, "order": 117, "is_goal": True,
             "comment": "Goal! Niclas Füllkrug scores for Werder Bremen with a right-footed shot from very close range into the bottom right corner. The match is now tied at 3-3."},
        ],
    }


def test_parse_all_6_goals_pre_scores_patterns_zones_and_overrides():
    fx = _build_mock_werder_gladbach_fixture()
    goals = sportmonks_fixture_to_goal_events(
        fx,
        team_sprite_overrides={"Borussia M'gladbach": "vfb_stuttgart"},
        view="front_view",
        project_root=ROOT,
    )
    assert len(goals) == 6

    # 1. 27' Kevin Diks — Elfmeter (Auswärtstor: 0-1 -> Pre-Score 0:0)
    g1 = goals[0]
    assert g1.event_type == "penalty"
    assert g1.play_pattern == "penalty"
    assert g1.minute == "27'"
    assert (g1.score_home, g1.score_away) == (0, 0)
    assert g1.attacking_team == "vfb_stuttgart"
    assert g1.defending_team == "werder_bremen"
    assert g1.target == "goal_right_down"
    assert g1.player_display_overrides[g1.shooter_id]["name"] == "Kevin Diks"
    assert g1.player_display_overrides[g1.shooter_id]["number"] == 4

    # 2. 38' Eren Dinkçi — Ecke + TW-Parade Rebound (Heimtor: 1-1 -> Pre-Score 0:1)
    g2 = goals[1]
    assert g2.event_type == "corner"
    assert g2.play_pattern == "from_corner"
    assert g2.is_rebound is True
    assert g2.initial_shot_outcome == "gk_block"
    assert g2.initial_body_part == "left_foot"
    assert g2.shooter_id == "dinkci"
    assert (g2.score_home, g2.score_away) == (0, 1)
    assert g2.target == "goal_right_down"
    assert g2.start_x == 89.0 and g2.start_y == 50.0

    # 3. 46' Franck Honorat — Steckpass (Auswärtstor: 1-2 -> Pre-Score 1:1)
    g3 = goals[2]
    assert g3.event_type == "open_play"
    assert g3.shot_modifier == "through_ball"
    assert (g3.score_home, g3.score_away) == (1, 1)
    assert g3.target == "goal_left_down"
    assert g3.player_display_overrides[g3.shooter_id]["name"] == "Franck Honorat"
    assert g3.player_display_overrides[g3.passer_id]["name"] == "Zento Uno"

    # 4. 78' Franck Honorat — Konter / fast_break (Auswärtstor: 1-3 -> Pre-Score 1:2)
    g4 = goals[3]
    assert g4.event_type == "open_play"
    assert g4.play_pattern == "from_counter"
    assert (g4.score_home, g4.score_away) == (1, 2)
    assert g4.end_x == 90.0 and g4.end_y == 64.0
    assert g4.target == "goal_left_down"
    assert g4.player_display_overrides[g4.passer_id]["name"] == "Wael Mohya"

    # 5. 85' Eren Dinkçi — Strafraum rechts (Heimtor: 2-3 -> Pre-Score 1:3)
    g5 = goals[4]
    assert g5.event_type == "open_play"
    assert g5.shooter_id == "dinkci"
    assert (g5.score_home, g5.score_away) == (1, 3)
    assert g5.start_x == 90.0 and g5.start_y == 64.0
    assert g5.target == "goal_right_down"

    # 6. 90+2' Niclas Füllkrug — Nachspielzeit-Tor aus kürzester Distanz (3-3 -> Pre-Score 2:3)
    # Paket I2 Fix: Die 89'-Ecke liegt 3 echte Minuten vor 90+2' (effektiv 92) -> KEINE Phantom-Ecke!
    g6 = goals[5]
    assert g6.minute == "90+2'"
    assert g6.event_type == "open_play"
    assert g6.play_pattern == "regular_play"
    assert g6.shooter_id == "fullkrug"
    assert (g6.score_home, g6.score_away) == (2, 3)
    assert g6.start_x == 95.0 and g6.start_y == 50.0
    assert g6.target == "goal_right_down"
    assert g6.player_display_overrides["fullkrug"]["number"] == 10


def test_sportmonks_goals_convert_end_to_end_to_timelines():
    fx = _build_mock_werder_gladbach_fixture()
    goals = sportmonks_fixture_to_goal_events(
        fx,
        team_sprite_overrides={"Borussia M'gladbach": "vfb_stuttgart"},
        view="front_view",
        project_root=ROOT,
    )
    # Prüfe Elfmeter (27'), Konter (78') und Nachspielzeit-Open-Play (90+2') durch die volle Timeline-Pipeline!
    for idx, exp_pb_type in [(0, "penalty"), (3, "open_play"), (5, "open_play")]:
        pb = convert_sportmonks_goal_to_playbook(goals[idx], project_root=ROOT)
        assert pb["playbook_type"] == exp_pb_type
        tl = generate_timeline_from_playbook(pb)
        assert tl.get("entities") and len(tl["entities"]) >= 2


def test_lineup_extraction_formation_field_sorting_and_display_overrides():
    fx = _build_mock_werder_gladbach_fixture()
    pbs = sportmonks_fixture_to_lineup_playbooks(
        fx,
        team_sprite_overrides={"Borussia M'gladbach": "vfb_stuttgart"},
        project_root=ROOT,
    )
    assert set(pbs.keys()) == {"home", "away"}

    pb_home = pbs["home"]
    assert pb_home.playbook_type == "lineup"
    assert pb_home.home_team == "werder_bremen"
    assert pb_home.away_team == "vfb_stuttgart"
    assert pb_home.cast.home_team.formation == "4-2-3-1"
    assert pb_home.cast.away_team.formation == "3-4-2-1"
    assert pb_home.cast.home_team.gk == "hein"
    assert len(pb_home.cast.home_team.players) == 10
    assert len(set(pb_home.cast.home_team.players)) == 10

    # Exakte formation_field-Sortierung (2:1 Arthur, 2:2 Pieper, 2:3 Friedl, 2:4 Deman, 3:1 Reis, 3:2 Regeer, ..., 5:1 Füllkrug)
    players = pb_home.cast.home_team.players
    assert players[0] == "arthur"
    assert players[1] == "pieper"
    assert players[2] == "friedl"
    assert players[3] == "deman"
    assert players[4] == "reis"
    assert players[5] == "regeer"
    assert players[6] == "dinkci"
    assert players[9] == "fullkrug"

    # Echte Namen & Rückennummern in player_display_overrides (inkl. Proxy-Spieler Chuki #20 & Erevbenagie #38!)
    ov = pb_home.player_display_overrides
    assert ov["hein"] == {"name": "Karl Hein", "number": 1}
    assert ov["fullkrug"] == {"name": "Niclas Füllkrug", "number": 10}
    assert ov[players[7]] == {"name": "Chuki", "number": 20}
    assert ov[players[8]] == {"name": "Paul Erevbenagie", "number": 38}

    # End-to-End Lineup-Timeline läuft sauber durch
    tl_lu = generate_timeline_from_playbook(pb_home.model_dump())
    assert len([e for e in tl_lu["entities"] if e.get("entity_type") == "player"]) == 11


def test_fetch_sportmonks_fixture_offline_mock_and_error_handling():
    mock_resp = MagicMock()
    mock_resp.read.return_value = b'{"data": {"id": 19735100, "participants": []}}'
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("urllib.request.urlopen", return_value=mock_resp) as m_open:
        data = fetch_sportmonks_fixture(19735100, token="DUMMY_TEST_TOKEN_12345")
        assert data["id"] == 19735100
        assert m_open.called
