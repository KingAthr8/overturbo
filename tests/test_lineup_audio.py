"""Unit-Tests für 4-Beat-Lineup-Kommentar, Audio-driven View-Timing, 3-Bus-Mix & CLI."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

import run_lineup  # noqa: E402
from pipeline.core.audio_director import build_3act_master_audio_ffmpeg_cmd, build_lineup_master_audio_plan  # noqa: E402
from pipeline.core.commentary_director import (  # noqa: E402
    build_lineup_commentary_script,
    compute_lineup_view_timings,
)


def test_lineup_script_dreierkette_vs_viererkette_and_pronunciation():
    # 1. Dreierkette (z. B. 3-4-3) + "und"-Verknüpfung + pronunciation.json
    bayer_sq = {
        "formation": "3-4-3",
        "gk": "flekken",
        "defense": ["quansah", "tapsoba", "bade"],
        "midfield": ["fernandez", "garcia", "hofmann", "oermann"],
        "attack": ["diaby", "schick", "tillman"],
    }
    sc_3 = build_lineup_commentary_script("bayer_leverkusen", bayer_sq, is_home=True, project_root=ROOT)
    assert sc_3["formation_words"] == "Drei-Vier-Drei"
    assert "Drei-Vier-Drei" in sc_3["beats"]["gk_intro"]
    assert "In der Dreierkette: Quansah, Tapsoba und Bade." in sc_3["beats"]["defense"]
    assert "Örmann" in sc_3["beats"]["midfield"]

    # 2. Viererkette (sc_freiburg 4-3-3) + Umlaute Kübler/Höler
    scf_cfg = json.loads((ROOT / "config" / "clubs" / "sc_freiburg.json").read_text(encoding="utf-8-sig"))
    sc_4 = build_lineup_commentary_script("sc_freiburg", scf_cfg["squad"], is_home=True, project_root=ROOT)
    assert sc_4["formation_words"] == "Vier-Drei-Drei"
    assert "In der Viererkette:" in sc_4["beats"]["defense"]
    assert " und " in sc_4["beats"]["defense"]

    # 3. 1-Stürmer-Spitze (4-2-3-1)
    sq_1 = {
        "formation": "4-2-3-1",
        "gk": "backhaus",
        "defense": ["kuebler", "ginter", "lienhart", "makengo"],
        "midfield": ["eggestein", "engelhardt", "beste", "suzuki", "scherhant"],
        "attack": ["hoeler"],
    }
    sc_1 = build_lineup_commentary_script("sc_freiburg", sq_1, is_home=False, project_root=ROOT)
    assert "Vier-Zwei-Drei-Eins" in sc_1["beats"]["gk_intro"]
    assert "Kübler, Ginter, Lienhart und Makengo." in sc_1["beats"]["defense"]
    assert "ganz vorne in der Spitze: Höler." in sc_1["beats"]["attack"]


def test_lineup_audio_driven_view_switch_and_3bus_plan(tmp_path):
    tim = compute_lineup_view_timings({"gk_intro": 2.4, "defense": 3.0, "midfield": 2.6, "attack": 2.1}, pad_sec=0.35, gap_sec=0.15)
    # view1_sec = 2.4 + 0.15 + 3.0 + 0.35 = 5.9
    assert tim["view1_sec"] == 5.9
    assert tim["t_view_switch"] == 5.9
    # view2_sec = 2.6 + 0.15 + 2.1 + 0.35 = 5.2
    assert tim["view2_sec"] == 5.2
    assert tim["total_dur"] == 11.1

    vo_wav = tmp_path / "vo.wav"
    vo_wav.write_bytes(b"RIFF_VO")
    plan = build_lineup_master_audio_plan(
        total_dur=tim["total_dur"],
        view_switches=[tim["t_view_switch"]],
        commentary_wav=vo_wav,
        project_root=ROOT,
    )
    assert len(plan["events"]) == 1
    ev = plan["events"][0]
    assert ev["cue_id"] == "transition_whoosh_view_1"
    assert ev["bus"] == "sfx"
    assert abs(ev["t_start"] - 5.8) < 0.02

    cmd = build_3act_master_audio_ffmpeg_cmd("ffmpeg", "in.mp4", "out.mp4", plan)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "[_bed_ducked][_sfx_bus][_vo_mix]amix=" in fc
    assert "loudnorm=I=-14:TP=-1.5:LRA=7" in fc


def test_run_lineup_dry_run_1_and_2_clubs():
    s1 = run_lineup.preview_lineup([("werder_bremen", True)], root=ROOT)
    assert s1["mode"] == "single_club_2views"
    assert s1["all_valid"] is True
    assert len(s1["clubs"]) == 1
    assert "Füllkrug" in s1["clubs"][0]["beats"]["attack"]

    s2 = run_lineup.preview_lineup([("werder_bremen", True), ("hamburger_sv", False)], root=ROOT)
    assert s2["mode"] == "match_intro_4views"
    assert s2["all_valid"] is True
    assert len(s2["clubs"]) == 2
    assert len(s2["view_switches"]) == 3
    assert "Grönbäk" in s2["clubs"][1]["beats"]["attack"]
