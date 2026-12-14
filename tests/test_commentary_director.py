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
        assert "Zwei zu eins" in sc["goal_beat"]
        assert "die Bayern" in sc["goal_beat"]
        assert expect_word in sc["goal_beat"]

    # Audio-Tag-Weiche
    raw = "[excited, shouts] TOOR! [like a sports commentator] Kopfball!"
    assert "[excited, shouts]" in apply_audio_tag_policy(raw, "elevenlabs", "eleven_v4_turbo")
    assert "[excited, shouts]" in apply_audio_tag_policy(raw, "elevenlabs", "eleven_v3")
    assert apply_audio_tag_policy(raw, "elevenlabs", "eleven_multilingual_v2") == "TOOR! Kopfball!"
    assert apply_audio_tag_policy(raw, "local", "piper") == "TOOR! Kopfball!"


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
    assert "zwölf Metern" in s_12_1["goal_beat"]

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
    assert "dreizehn Metern" in s_12_5["goal_beat"]
