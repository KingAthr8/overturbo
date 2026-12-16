#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))


def _write_silence_wav(path: Path, dur_sec: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(44100 * dur_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00\x00\x00" * n)


def test_commentary_script_all_types_pronunciation_and_tag_policy():
    from pipeline.core.commentary_director import apply_audio_tag_policy, build_commentary_script

    for pb_type, finish_lbl, expect_word in (
        ("open_play", "KOPFBALL", "Kopfball"),
        ("freekick", "TOR", "Freistoß"),
        ("penalty", "ELFMETER", "Elfmeter"),
        ("corner", "ECKE", "Ecke"),
        ("open_play", "TOR", "Schuss"),
    ):
        tl = {
            "playbook": {"playbook_type": pb_type},
            "goal_event": {
                "is_goal": True,
                "t_goal": 2.6,
                "distance_m": 12.1,
                "finish_label": finish_lbl,
                "scoring_player": "buelter",
                "scoring_team": "bayern_muenchen",
            },
            "render": {
                "match_context": {
                    "home_team": "bayern_muenchen",
                    "away_team": "borussia_dortmund",
                    "home_score": 1,
                    "away_score": 1,
                    "minute": "66",
                }
            },
            "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "kobel"}],
        }
        sc = build_commentary_script(tl, project_root=ROOT)
        assert sc["setup_beat"] is not None
        assert "Bülter" in sc["goal_beat"]
        assert sc["action_desc"] == expect_word or expect_word in sc["action_desc"]
        assert "Zwei zu eins" in sc["goal_beat"]
        assert "die Bayern" in sc["goal_beat"]

    # Audio-Tag-Weiche
    raw = "[excited, shouts] TOOR! [like a sports commentator] Kopfball!"
    assert "[excited, shouts]" in apply_audio_tag_policy(raw, "elevenlabs", "eleven_v4_turbo")
    assert "[excited, shouts]" in apply_audio_tag_policy(raw, "elevenlabs", "eleven_v3")
    assert apply_audio_tag_policy(raw, "elevenlabs", "eleven_multilingual_v2") == "TOOR! Kopfball!"
    assert apply_audio_tag_policy(raw, "local", "piper") == "TOOR! Kopfball!"


def test_cult_persona_adds_live_commentary(monkeypatch):
    from pipeline.core.commentary_director import build_commentary_script

    tl = {
        "goal_event": {
            "is_goal": True,
            "t_goal": 2.6,
            "distance_m": 14.0,
            "scoring_player": "burkardt",
            "scoring_team": "eintracht_frankfurt",
            "finish_label": "TOR",
        },
        "render": {
            "match_context": {
                "fixture_id": 81,
                "minute": 52,
                "home_team": "eintracht_frankfurt",
                "away_team": "mainz_05",
                "home_score": 0,
                "away_score": 1,
            }
        },
        "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "zentner"}],
    }

    monkeypatch.delenv("OVERTURBO_COMMENTARY_PERSONA", raising=False)
    standard = build_commentary_script(tl, project_root=ROOT)
    assert standard["persona"] == "standard"

    monkeypatch.setenv("OVERTURBO_COMMENTARY_PERSONA", "cult")
    cult = build_commentary_script(tl, project_root=ROOT)
    assert cult["persona"] == "cult"
    assert cult["setup_beat"].startswith("[tense, speeding up] Schau dir das an...")
    assert "hat Platz — er zieht ab..." in cult["setup_beat"]
    assert cult["goal_beat"].startswith("[excited, shouts] JAAA!")
    assert "Eins zu eins — was für ein Ding!" in cult["goal_beat"]

    tl["goal_event"]["is_goal"] = False
    save = build_commentary_script(tl, project_root=ROOT)
    assert "hält den Abschluss" in save["goal_beat"]
    assert "JAAA!" not in save["goal_beat"]


def test_synthesize_commentary_beat_sha256_cache_and_fallback(tmp_path, monkeypatch):
    import urllib.error
    import urllib.request
    from pipeline.core import commentary_director as cd

    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk_test_dummy")
    calls = []

    class _FakeResp:
        def __init__(self, data: bytes):
            self._data = data
        def read(self):
            return self._data
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=20):
        import json as _j
        body = _j.loads(req.data.decode("utf-8"))
        calls.append(body)
        if body["model_id"] == "eleven_v4_turbo":
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return _fake_urlopen_ok()

    def _fake_urlopen_ok():
        return _FakeResp(b"ID3_FAKE_MP3")

    def _fake_subproc_run(cmd, **kwargs):
        out_wav = Path(cmd[-1])
        _write_silence_wav(out_wav, 1.2)
        class _R:
            returncode = 0
        return _R()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(cd.subprocess, "run", _fake_subproc_run)

    # 1. Aufruf: v4_turbo 404 -> Fallback auf eleven_v3 -> schreibt com_<sha16>.wav
    p1, mod1, hit1 = cd.synthesize_commentary_beat(
        "[shouts] TOOR! Upamecano!",
        provider="elevenlabs",
        model_id="eleven_v4_turbo",
        project_root=ROOT,
        cache_dir=tmp_path,
    )
    assert p1 is not None and p1.is_file() and mod1 == "eleven_v3" and not hit1
    assert len(calls) == 2
    expected_voice_settings = {
        "stability": 0.32,
        "similarity_boost": 0.78,
        "style": 0.65,
        "use_speaker_boost": True,
    }
    assert all(call["voice_settings"] == expected_voice_settings for call in calls)

    # 2. Aufruf mit eleven_v3: 100% Cache-Hit -> 0 weitere HTTP-Calls!
    p2, mod2, hit2 = cd.synthesize_commentary_beat(
        "[shouts] TOOR! Upamecano!",
        provider="elevenlabs",
        model_id="eleven_v3",
        project_root=ROOT,
        cache_dir=tmp_path,
    )
    assert p2 == p1 and hit2 and len(calls) == 2


def test_build_commentary_track_overlap_protection(tmp_path, monkeypatch):
    from pipeline.core import commentary_director as cd

    setup_w = tmp_path / "setup.wav"
    goal_w = tmp_path / "goal.wav"
    _write_silence_wav(setup_w, 4.0)  # Viel zu lang für 2.0s Fenster -> muss gedroppt werden
    _write_silence_wav(goal_w, 2.5)

    def _fake_synth(raw_text, **kwargs):
        return (goal_w, "eleven_v3", True) if "TOOR" in raw_text else (setup_w, "eleven_v3", True)

    monkeypatch.setattr(cd, "synthesize_commentary_beat", _fake_synth)
    monkeypatch.setattr(cd, "_probe_audio_duration_sec", lambda p, **kw: 4.0 if Path(p) == setup_w else 2.5)

    tl = {
        "goal_event": {"is_goal": True, "t_goal": 2.2, "distance_m": 12.0, "scoring_player": "upamecano"},
        "render": {"match_context": {"home_team": "bayern_muenchen", "away_team": "borussia_dortmund", "home_score": 1, "away_score": 1}},
        "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "kobel"}],
    }
    res = cd.build_commentary_track(
        tl_act12=tl,
        total_dur=10.0,
        out_wav=tmp_path / "out_vo.wav",
        provider="elevenlabs",
        project_root=ROOT,
        ffmpeg_exe=r"C:\tools\ffmpeg\bin\ffmpeg.exe",
        ffprobe_exe=r"C:\tools\ffmpeg\bin\ffprobe.exe",
    )
    assert res["commentary_wav"] is not None and Path(res["commentary_wav"]).is_file()
    assert res["setup_kept"] is False  # Overlap-Schutz hat zu langen setup_beat sauber gedroppt


def test_distance_ssot_matches_tor_card_rounding():
    from pipeline.core.commentary_director import build_commentary_script

    tl_12_1 = {
        "goal_event": {"is_goal": True, "t_goal": 2.8, "distance_m": 12.1, "scoring_player": "upamecano", "finish_label": "Kopfball"},
        "render": {"match_context": {"fixture_id": 19735134, "minute": 66, "home_team": "bayern_muenchen", "away_team": "borussia_dortmund", "home_score": 1, "away_score": 1}},
        "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "kobel"}],
    }
    s_12_1 = build_commentary_script(tl_12_1, playbook={"playbook_type": "open_play"}, project_root=ROOT)
    assert s_12_1["distance_words"] == "zwölf"

    # Kaufmännische Rundung: 12.5 -> 13 ("dreizehn Metern")
    tl_12_5 = {
        "render": {
            "playbook_type": "open_play",
            "goal_event": {"is_goal": True, "t_goal": 2.8, "distance_m": 12.5, "scoring_player": "upamecano", "finish_label": "Kopfball"},
            "match_context": {"fixture_id": 19735134, "minute": 66, "home_team": "bayern_muenchen", "away_team": "borussia_dortmund", "home_score": 1, "away_score": 1},
        },
        "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "kobel"}],
    }
    s_12_5 = build_commentary_script(tl_12_5, project_root=ROOT)
    assert s_12_5["distance_words"] == "dreizehn"


def test_equalizer_penalty_own_goal_late_goal_and_variance():
    from pipeline.core.commentary_director import build_commentary_script

    def _mk_tl(fixture_id=100, minute=60, sh=1, sa=1, pb="open_play", fl="TOR", dist=14.0, og=False, pid="kane"):
        return {
            "goal_event": {
                "is_goal": True,
                "is_own_goal": og,
                "t_goal": 2.6,
                "distance_m": dist,
                "scoring_player": pid,
                "scoring_team": "werder_bremen",
                "finish_label": fl,
            },
            "render": {
                "match_context": {
                    "fixture_id": fixture_id,
                    "minute": minute,
                    "home_team": "werder_bremen",
                    "away_team": "hamburger_sv",
                    "home_score": sh,
                    "away_score": sa,
                    "attacking_team": "werder_bremen",
                }
            },
            "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "fernandes"}],
        }

    # 1. Ausgleich (1:2 -> 2:2): kein "für Werder", sondern Ausgleich!
    eq = build_commentary_script(_mk_tl(sh=1, sa=2, pid="fullkrug"), playbook={"playbook_type": "open_play"}, project_root=ROOT)
    assert eq["is_equalizer"] is True
    assert "für Werder" not in eq["goal_beat"]
    assert "ausgleich" in eq["goal_beat"].lower() or "gleicht aus" in eq["goal_beat"].lower()

    # 2. Elfmeter: niemals "aus elf Metern"
    for fid in range(1, 10):
        pen = build_commentary_script(
            _mk_tl(fixture_id=fid, sh=0, sa=0, pb="penalty", fl="Elfmeter", dist=11.0, pid="fullkrug"),
            playbook={"playbook_type": "penalty"},
            project_root=ROOT,
        )
        assert "aus elf Metern" not in pen["goal_beat"]

    # 3. Eigentor: klares EIGENTOR!
    og = build_commentary_script(_mk_tl(sh=1, sa=1, og=True, pid="ebnoutalib"), playbook={"playbook_type": "open_play"}, project_root=ROOT)
    assert og["is_own_goal"] is True
    assert "eigentor" in og["goal_beat"].lower()
    assert "TOOR!" not in og["goal_beat"]

    # 4. Spätes Tor (minute >= 85, Führungstreffer 1:1 -> 2:1)
    late = build_commentary_script(_mk_tl(minute=89, sh=1, sa=1, pid="grull"), playbook={"playbook_type": "open_play"}, project_root=ROOT)
    assert late["is_late_goal"] is True and late["is_go_ahead"] is True
    assert "späte führung" in late["goal_beat"].lower() or "letzter minute" in late["goal_beat"].lower()

    # 5. Deterministische Beat-2-Varianz über verschiedene fixture_ids
    variants = {
        build_commentary_script(_mk_tl(fixture_id=fid, sh=0, sa=0, pid="deman"), playbook={"playbook_type": "open_play"}, project_root=ROOT)["goal_beat"]
        for fid in range(1, 40)
    }
    assert len(variants) >= 5
    # Gleicher Seed -> identisches Ergebnis
    assert (
        build_commentary_script(_mk_tl(fixture_id=7, sh=0, sa=0, pid="deman"), playbook={"playbook_type": "open_play"}, project_root=ROOT)["goal_beat"]
        == build_commentary_script(_mk_tl(fixture_id=7, sh=0, sa=0, pid="deman"), playbook={"playbook_type": "open_play"}, project_root=ROOT)["goal_beat"]
    )


def test_no_ticker_equalizer_phrasing_and_traumtor_distance_gate(monkeypatch):
    from pipeline.core.commentary_director import build_commentary_script

    monkeypatch.setenv("OVERTURBO_COMMENTARY_PERSONA", "standard")
    # Ausgleichs-Beats bleiben gesprochen statt in Ticker-Form zu verfallen.
    for fid in range(1, 30):
        tl_hsv = {
            "goal_event": {
                "is_goal": True, "t_goal": 2.6, "distance_m": 12.0,
                "scoring_player": "groenbaek", "scoring_team": "hamburger_sv", "finish_label": "TOR",
            },
            "render": {
                "match_context": {
                    "fixture_id": fid, "minute": 70,
                    "home_team": "hamburger_sv", "away_team": "werder_bremen",
                    "home_score": 1, "away_score": 2, "attacking_team": "hamburger_sv",
                }
            },
            "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "hein"}],
        }
        sc = build_commentary_script(tl_hsv, playbook={"playbook_type": "open_play"}, project_root=ROOT)
        assert "gleicht aus durch" not in sc["goal_beat"].lower()
        assert "bringt den hsv mit" not in sc["goal_beat"].lower()

    # 2. TRAUMTOR!-Gate: bei 7m Kopfball niemals "TRAUMTOR!", bei >=18m oder freekick erlaubt
    for fid in range(1, 30):
        tl_7m = {
            "goal_event": {
                "is_goal": True, "t_goal": 2.6, "distance_m": 7.4,
                "scoring_player": "aouchiche", "scoring_team": "schalke_04", "finish_label": "Kopfball",
            },
            "render": {
                "match_context": {
                    "fixture_id": fid, "minute": 31,
                    "home_team": "schalke_04", "away_team": "bayer_leverkusen",
                    "home_score": 0, "away_score": 0, "attacking_team": "schalke_04",
                }
            },
            "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "flekken"}],
        }
        sc_7m = build_commentary_script(tl_7m, playbook={"playbook_type": "corner"}, project_root=ROOT)
        assert "TRAUMTOR" not in sc_7m["goal_beat"]

    found_traumtor_22m = any(
        "TRAUMTOR" in build_commentary_script(
            {
                "goal_event": {"is_goal": True, "t_goal": 2.6, "distance_m": 22.0, "scoring_player": "grull", "scoring_team": "werder_bremen", "finish_label": "TOR"},
                "render": {"match_context": {"fixture_id": fid, "minute": 31, "home_team": "werder_bremen", "away_team": "mainz_05", "home_score": 0, "away_score": 0, "attacking_team": "werder_bremen"}},
                "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "zentner"}],
            },
            playbook={"playbook_type": "open_play"},
            project_root=ROOT,
        )["goal_beat"]
        for fid in range(1, 30)
    )
    assert found_traumtor_22m is True


def test_gk_ssot_fallback_resolves_defending_club_gk():
    from pipeline.core.commentary_director import build_commentary_script

    # Ohne player_gk in entities -> muss aus config/clubs/<def_club>.json auflösen
    tl_ef = {
        "goal_event": {"is_goal": False, "t_goal": 2.4, "scoring_player": "aouchiche", "scoring_team": "schalke_04"},
        "render": {"match_context": {"fixture_id": 1, "minute": 50, "home_team": "schalke_04", "away_team": "eintracht_frankfurt", "home_score": 0, "away_score": 0}},
        "entities": [],
    }
    sc_ef = build_commentary_script(tl_ef, playbook={"playbook_type": "open_play", "outcome": "save"}, project_root=ROOT)
    assert sc_ef["gk"] == "Atubolu"

    tl_scf = {
        "goal_event": {"is_goal": False, "t_goal": 2.4, "scoring_player": "aouchiche", "scoring_team": "schalke_04"},
        "render": {"match_context": {"fixture_id": 1, "minute": 50, "home_team": "schalke_04", "away_team": "sc_freiburg", "home_score": 0, "away_score": 0}},
        "entities": [],
    }
    sc_scf = build_commentary_script(tl_scf, playbook={"playbook_type": "open_play", "outcome": "save"}, project_root=ROOT)
    assert sc_scf["gk"] == "Backhaus"


def test_pronunciation_aouchiche_burkardt_and_steilpass():
    from pipeline.core.commentary_director import build_commentary_script

    tl_a = {
        "goal_event": {"is_goal": True, "t_goal": 2.6, "distance_m": 16.0, "scoring_player": "aouchiche", "scoring_team": "schalke_04", "finish_label": "TOR"},
        "render": {"match_context": {"fixture_id": 10, "minute": 40, "home_team": "schalke_04", "away_team": "sc_freiburg", "home_score": 0, "away_score": 0, "attacking_team": "schalke_04"}},
        "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "atubolu"}],
    }
    sc_a = build_commentary_script(tl_a, playbook={"playbook_type": "open_play"}, project_root=ROOT)
    assert "Auschisch" in sc_a["goal_beat"]

    tl_b = {
        "goal_event": {"is_goal": True, "t_goal": 2.6, "distance_m": 14.0, "scoring_player": "burkardt", "scoring_team": "eintracht_frankfurt", "finish_label": "TOR"},
        "render": {"match_context": {"fixture_id": 11, "minute": 52, "home_team": "eintracht_frankfurt", "away_team": "mainz_05", "home_score": 0, "away_score": 0, "attacking_team": "eintracht_frankfurt"}},
        "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "zentner"}],
    }
    sc_b = build_commentary_script(tl_b, playbook={"playbook_type": "open_play"}, project_root=ROOT)
    assert "Burkart" in sc_b["goal_beat"]

    setups = [
        build_commentary_script(
            {
                "goal_event": {"is_goal": True, "t_goal": 2.6, "distance_m": 14.0, "scoring_player": "burkardt", "scoring_team": "eintracht_frankfurt", "finish_label": "TOR"},
                "render": {"match_context": {"fixture_id": fid, "minute": 52, "home_team": "eintracht_frankfurt", "away_team": "mainz_05", "home_score": 0, "away_score": 0, "attacking_team": "eintracht_frankfurt"}},
                "entities": [{"entity_id": "player_gk", "entity_type": "goalkeeper", "player_id": "zentner"}],
            },
            playbook={"playbook_type": "open_play"},
            project_root=ROOT,
        )["setup_beat"] or ""
        for fid in range(1, 30)
    ]
    assert all("Ball rein auf" not in s for s in setups)
    assert any("Steilpass auf" in s for s in setups)
