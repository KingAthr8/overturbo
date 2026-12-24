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
    assert "In der Dreierkette: Quansah, Tapsoba und Badé." in sc_3["beats"]["defense"]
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
    tim = compute_lineup_view_timings({"gk_intro": 2.4, "defense": 3.0, "midfield": 2.6, "attack": 2.1})
    # 0.10 + 2.4 + 0.55 + 3.0 + 0.70 + 2.6 + 0.70 + 2.1 + 0.80 = 12.95s front_view, 3.5s side_view
    assert tim["view1_sec"] == 12.95
    assert tim["t_view_switch"] == 12.95
    assert tim["view2_sec"] == 3.5
    assert tim["total_dur"] == 16.45
    assert tim["beat_windows"]["attack"]["end_sec"] == 12.15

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
    assert abs(ev["t_start"] - 12.85) < 0.02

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


def test_run_lineup_live_with_real_pitch_and_timeline(tmp_path, monkeypatch):
    import asyncio
    import subprocess
    from types import SimpleNamespace
    import api.main as api_main
    from pipeline.core import audio_director as ad
    from pipeline.core import commentary_director as cd

    videos_dir = tmp_path / "videos"
    orig_load_paths = api_main.load_paths_config

    def _fake_load_paths(path, face_mode="stylized"):
        cfg = orig_load_paths(path, face_mode=face_mode)
        cfg["videos_output_dir"] = str(videos_dir)
        return cfg

    monkeypatch.setattr(api_main, "load_paths_config", _fake_load_paths)

    def _fake_ctrack(scripts, out_wav, **kwargs):
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        out_wav.write_bytes(b"RIFF_VO")
        return {
            "commentary_wav": out_wav,
            "timings": [{"view1_sec": 5.5, "view2_sec": 5.0}],
            "total_dur": 10.5,
            "view_switches": [5.5],
        }

    monkeypatch.setattr(cd, "build_lineup_commentary_track", _fake_ctrack)

    seen_timelines = []

    async def _fake_build(tl, jid, pb_type="lineup", face_mode="stylized"):
        seen_timelines.append(tl)
        out_file = videos_dir / tl["render"]["match_folder"] / f"{tl['render']['out_name']}.mp4"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"FAKE_VIEW_MP4")

    monkeypatch.setattr(api_main, "run_build_pipeline", _fake_build)

    def _fake_subproc(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"FAKE_CONCAT_MP4")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_subproc)

    def _fake_apply_audio(ffmpeg_exe, vid_in, out_mp4, plan):
        Path(out_mp4).write_bytes(b"FAKE_FINAL_MP4")
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(ad, "apply_3act_master_audio", _fake_apply_audio)

    out_mp4 = tmp_path / "lineup_werder.mp4"
    res = asyncio.run(
        run_lineup.run_lineup_live(
            [("werder_bremen", True)],
            out_mp4=out_mp4,
            root=ROOT,
            tts_provider="none",
        )
    )
    assert out_mp4.is_file()
    assert res["total_dur"] == 10.5
    assert len(seen_timelines) == 2
    for tl in seen_timelines:
        assert len(tl.get("entities", [])) >= 11
        gk_ents = [e for e in tl["entities"] if e.get("player_id") == "hein"]
        assert len(gk_ents) >= 1
        for ge in gk_ents:
            assert ge["kit_id"] == "gk_home"
            assert all(a["action_id"] == "gk_idle" for a in ge["actions"])


def test_lineup_cache_preflight_werder_hsv_and_abort_before_tts(tmp_path, monkeypatch):
    import asyncio
    import pytest
    from pipeline.core import commentary_director as cd

    for cid, expected_gk in (("werder_bremen", "hein"), ("hamburger_sv", "fernandes")):
        sq = run_lineup._load_club_squad(cid, ROOT)
        assert sq["gk"] == expected_gk
        val = run_lineup.validate_lineup_assets(cid, sq, root=ROOT)
        assert val["valid"] is True, f"{cid} missing: {val['missing_assets']}"
        assert val["missing_assets"] == []

    # Bei Cache-Miss muss run_lineup_live VOR TTS abbrechen (0 Credits!)
    tts_called = []
    monkeypatch.setattr(cd, "build_lineup_commentary_track", lambda *a, **kw: tts_called.append(True))
    monkeypatch.setattr(
        run_lineup,
        "validate_lineup_assets",
        lambda cid, sq, root=ROOT: {"club_id": cid, "valid": False, "outfield_count": 10, "missing_assets": ["gk_home/hein/gk_idle/CAM_front"]},
    )
    with pytest.raises(RuntimeError, match="0-Credit Cache-Pre-Flight"):
        asyncio.run(
            run_lineup.run_lineup_live(
                [("werder_bremen", True)],
                out_mp4=tmp_path / "abort.mp4",
                root=ROOT,
                tts_provider="elevenlabs",
            )
        )
    assert tts_called == []


def test_lineup_calm_front_view_choreography_umlauts_and_no_8s_cap():
    from pipeline.core.commentary_director import build_lineup_commentary_script, compute_lineup_view_timings
    from pipeline.core.live_ingest_helpers import resolve_tv_surname
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    wb_sq = run_lineup._load_club_squad("werder_bremen", ROOT)
    hsv_sq = run_lineup._load_club_squad("hamburger_sv", ROOT)

    # TTS bekommt Dinktschi, Badges bekommen DINKCI / FÜLLKRUG / GRÖNBÄK
    sc_wb = build_lineup_commentary_script("werder_bremen", wb_sq, is_home=True, project_root=ROOT)
    assert "Dinktschi" in sc_wb["beats"]["attack"]
    assert "[calm, composed sports presenter]" in sc_wb["beats"]["gk_intro"]
    assert "!" not in sc_wb["beats"]["gk_intro"]
    assert resolve_tv_surname("dinkci", ROOT) == "DINKCI"
    assert resolve_tv_surname("fullkrug", ROOT) == "FÜLLKRUG"
    assert resolve_tv_surname("groenbaek", ROOT) == "GRÖNBÄK"

    tim = compute_lineup_view_timings({"gk_intro": 3.2, "defense": 3.6, "midfield": 3.1, "attack": 2.8})
    assert tim["view1_sec"] > 14.0
    assert tim["view2_sec"] == 3.5
    assert tim["t_view_switch"] >= tim["beat_windows"]["attack"]["end_sec"] + 0.75

    pb_front = {
        "playbook_type": "lineup",
        "view": "front_view:home",
        "goal_side": "home",
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "view_durations": tim,
        "beat_windows": tim["beat_windows"],
        "cast": {
            "home_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
            "away_team": {"gk": hsv_sq["gk"], "players": hsv_sq["defense"] + hsv_sq["midfield"] + hsv_sq["attack"], "formation": hsv_sq["formation"]},
        },
    }
    tl_front = generate_timeline_from_playbook(pb_front)
    assert tl_front["duration_sec"] >= tim["beat_windows"]["attack"]["end_sec"] + 0.75
    appear = tl_front["render"]["row_appear_times"]
    assert appear["gk_intro"] < appear["defense"] < appear["midfield"] < appear["attack"]
    badge_names = {b["name"]: b["png"] for b in tl_front["render"]["badge_layers"]}
    assert any("f_llkrug" in p or "füllkrug" in p for p in badge_names.values())
    assert any("dinkci" in p for p in badge_names.values())


def test_lineup_long_beats_attack_visibility_and_single_club_side_view():
    from pipeline.core.commentary_director import compute_lineup_view_timings
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from pipeline.resolvers.ui_resolver import build_ui_elements

    wb_sq = run_lineup._load_club_squad("werder_bremen", ROOT)
    tim = compute_lineup_view_timings({"gk_intro": 3.8, "defense": 4.5, "midfield": 4.0, "attack": 4.0})
    att_s = tim["beat_windows"]["attack"]["start_sec"]
    att_e = tim["beat_windows"]["attack"]["end_sec"]
    assert att_s < tim["view1_sec"] - 4.0
    assert tim["view1_sec"] >= att_e + 0.79
    assert tim["view2_sec"] == 3.5

    cast_1club = {
        "home_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
        "away_team": {"gk": wb_sq["gk"], "players": wb_sq["defense"] + wb_sq["midfield"] + wb_sq["attack"], "formation": wb_sq["formation"]},
    }
    tl_front = generate_timeline_from_playbook({
        "playbook_type": "lineup",
        "view": "front_view:home",
        "goal_side": "home",
        "home_team": "werder_bremen",
        "away_team": "werder_bremen",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "audio_enabled": False,
        "view_durations": tim,
        "beat_windows": tim["beat_windows"],
        "cast": cast_1club,
    })
    assert tl_front["duration_sec"] == tim["view1_sec"]
    att_ids = set(wb_sq["attack"])
    att_ents = [e for e in tl_front["entities"] if e.get("player_id") in att_ids]
    assert len(att_ents) == 3
    for ae in att_ents:
        vw = ae.get("visibility_windows") or []
        assert len(vw) == 1
        assert abs(vw[0]["t_start"] - att_s) < 0.02
        assert vw[0]["t_end"] >= tim["view1_sec"]

    tl_side = generate_timeline_from_playbook({
        "playbook_type": "lineup",
        "view": "side_view:home",
        "goal_side": "home",
        "home_team": "werder_bremen",
        "away_team": "werder_bremen",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "audio_enabled": False,
        "view_durations": tim,
        "cast": cast_1club,
    })
    side_players = [e for e in tl_side["entities"] if e.get("entity_type") == "player"]
    assert len(side_players) == 11
    assert tl_side["duration_sec"] == 3.5
    side_badges = tl_side["render"]["badge_layers"]
    assert len(side_badges) == 11
    assert all(b["t_start"] == 0.0 and b["t_end"] == 3.5 for b in side_badges)

    # Single-Club-Header darf Klubnamen nicht doppelt anzeigen
    tl_side["render"]["overlay_style"] = "lineup"
    ui_els = build_ui_elements(
        render_cfg=tl_side["render"],
        paths_cfg={"fonts": {}},
        assets_root=ROOT / "assets",
        bg_ctx={"view_id": "side_view", "goal_side": "home"},
    )
    texts = [str(u.get("text", "")) for u in ui_els if u.get("type") == "drawtext"]
    assert any("Werder Bremen" in t and "4-3-3" in t for t in texts)
    assert all(t.count("Werder Bremen") <= 1 for t in texts)


def test_koeln_and_hoffenheim_pronunciation_and_tv_surnames():
    from pipeline.core.commentary_director import build_lineup_commentary_script
    from pipeline.core.live_ingest_helpers import resolve_tv_surname

    k_sq = run_lineup._load_club_squad("koeln", ROOT)
    h_sq = run_lineup._load_club_squad("tsg_hoffenheim", ROOT)
    sc_k = build_lineup_commentary_script("koeln", k_sq, is_home=True, project_root=ROOT)
    sc_h = build_lineup_commentary_script("tsg_hoffenheim", h_sq, is_home=False, project_root=ROOT)

    assert "Lochoschwili" in sc_k["beats"]["defense"]
    assert "Bülter, Said El Mala und Malek El Mala." in sc_k["beats"]["attack"]
    assert "Zaufal" in sc_h["beats"]["defense"] and "Matschida" in sc_h["beats"]["defense"]
    assert "Kramaritsch" in sc_h["beats"]["midfield"]
    assert "Hloschek" in sc_h["beats"]["attack"]

    assert resolve_tv_surname("malek_el_mala", ROOT) == "MALEK EL MALA"
    assert resolve_tv_surname("said_el_mala", ROOT) == "SAID EL MALA"
    assert resolve_tv_surname("lochoshvili", ROOT) == "LOCHOSHVILI"
    assert resolve_tv_surname("coufal", ROOT) == "COUFAL"
    assert resolve_tv_surname("machida", ROOT) == "MACHIDA"
    assert resolve_tv_surname("kramaric", ROOT) == "KRAMARIC"
    assert resolve_tv_surname("hlozek", ROOT) == "HLOŽEK"
