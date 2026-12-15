"""Unit-Tests für Spieltags-Batch-Runner (`scripts/run_matchday.py`) und Lower-Third-Umlaut-SSOT."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

import run_matchday  # noqa: E402
from pipeline.core.live_ingest_helpers import resolve_player_display  # noqa: E402


def test_lower_third_uniform_surname_umlauts_and_override():
    # Ohne Override -> einheitlicher Nachname in Großbuchstaben mit echten Umlauten
    assert resolve_player_display("groenbaek", "hamburger_sv", ROOT)[0] == "GRÖNBÄK"
    assert resolve_player_display("hoeler", "sc_freiburg", ROOT)[0] == "HÖLER"
    assert resolve_player_display("fullkrug", "werder_bremen", ROOT)[0] == "FÜLLKRUG"
    assert resolve_player_display("deman", "werder_bremen", ROOT)[0] == "DEMAN"
    # Rein phonetische / echte Nicht-Umlaut-Namen unverändert
    assert resolve_player_display("oermann", "bayer_leverkusen", ROOT)[0] == "OERMANN"
    assert resolve_player_display("aebischer", "union_berlin", ROOT)[0] == "AEBISCHER"
    assert resolve_player_display("guirassy", "borussia_dortmund", ROOT)[0] == "GUIRASSY"
    assert resolve_player_display("fellhauer", "fc_augsburg", ROOT)[0] == "FELLHAUER"
    assert resolve_player_display("aouchiche", "schalke_04", ROOT)[0] == "AOUCHICHE"
    assert resolve_player_display("burkardt", "eintracht_frankfurt", ROOT)[0] == "BURKARDT"

    # Mit explizitem Sportmonks-Override -> Override hat Vorrang
    ov = {"deman": {"name": "Olivier Deman", "number": 2}}
    name, num = resolve_player_display("deman", "werder_bremen", ROOT, display_overrides=ov)
    assert name == "OLIVIER DEMAN" and num == 2


def test_kit_clash_detection_and_demo_manifest_clash_free():
    clash = run_matchday.check_kit_clash("fc_augsburg", "borussia_moenchengladbach", root=ROOT)
    assert clash["clash"] is True

    no_clash = run_matchday.check_kit_clash("bayern_muenchen", "borussia_moenchengladbach", root=ROOT)
    assert no_clash["clash"] is False


def test_demo_14clubs_dry_run_valid_and_zero_clashes():
    manifest = ROOT / "config" / "matchdays" / "demo_14clubs.json"
    summary = run_matchday.preview_matchday(manifest, root=ROOT)
    assert summary["total_events"] == 7
    assert summary["invalid_count"] == 0
    assert summary["clash_count"] == 0
    for it in summary["items"]:
        assert it["valid"] is True
        assert it["goal_beat"]


def test_resolve_ffmpeg_and_ffprobe_without_path(monkeypatch):
    import shutil
    from pipeline.core.audio_director import resolve_ffmpeg_and_ffprobe

    monkeypatch.setattr(shutil, "which", lambda _: None)
    for k in ("OVERTURBO_FFMPEG_EXE", "FFMPEG_EXE", "OVERTURBO_FFPROBE_EXE", "FFPROBE_EXE"):
        monkeypatch.delenv(k, raising=False)

    ff, fp = resolve_ffmpeg_and_ffprobe({"ffmpeg": "ffmpeg"})
    assert Path(ff).is_file()
    assert Path(fp).is_file()
    assert "ffprobe" in Path(fp).name.lower()


def test_build_event_payload_forwards_passer_body_part_and_modifier():
    ev = {
        "fixture_id": 99101,
        "event_type": "open_play",
        "play_pattern": "regular_play",
        "coord_system": "normalized_100",
        "start_x": 79.0,
        "start_y": 38.0,
        "end_x": 89.0,
        "end_y": 50.0,
        "target": "goal_middle_high",
        "outcome": "goal",
        "body_part": "head",
        "shot_modifier": "pass",
        "finish_type": "header",
        "home_team": "bayer_leverkusen",
        "away_team": "werder_bremen",
        "attacking_team": "werder_bremen",
        "defending_team": "bayer_leverkusen",
        "shooter_id": "fullkrug",
        "passer_id": "friedl",
        "goalkeeper_id": "flekken",
        "minute": "10",
        "score_home": 0,
        "score_away": 0,
    }
    pb, tl12, tl3, meta, base_out, lt_name, lt_num = run_matchday._build_event_payload_and_timelines(
        ev, 1, "stylized", ROOT
    )
    assert pb["finish_type"] == "header"
    steps = pb["steps"]
    assert len(steps) == 3
    assert steps[1]["step_type"] == "pass"
    assert steps[1]["actor"] == "friedl"
    assert steps[1]["secondary_actor"] == "fullkrug"
    assert steps[1]["pass_style"] == "cross"
    assert steps[2]["step_type"] == "finish"
    assert steps[2]["finish_type"] == "header"
    assert steps[2]["action_override"] == "header"
    # Verify passer entity exists in Act 1+2 timeline
    ent_ids = {e["entity_id"] for e in tl12["entities"]}
    assert "player_friedl" in ent_ids
    assert "player_fullkrug" in ent_ids
