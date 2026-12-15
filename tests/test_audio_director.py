#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))


def test_custom_audio_slots_include_transition_whoosh_and_header_hit(tmp_path):
    from pipeline.core.audio_sfx import (
        CUE_TO_CUSTOM_SLOT,
        CUSTOM_AUDIO_SLOTS,
        resolve_audio_asset_path,
    )

    assert "transition_whoosh" in CUSTOM_AUDIO_SLOTS
    assert "transition_whoosh" in CUE_TO_CUSTOM_SLOT
    assert "header_hit" in CUE_TO_CUSTOM_SLOT

    # Fallback auf assets/sfx/ ohne Custom-Datei
    p_hdr, is_cust_hdr = resolve_audio_asset_path("header_hit", "assets/sfx/header_hit.wav", project_root=ROOT, custom_audio_dir=tmp_path)
    assert not is_cust_hdr and p_hdr.is_file()

    # Custom-Override hat Vorrang
    custom_w = tmp_path / "transition_whoosh.wav"
    custom_w.write_bytes(b"RIFF1234WAVE")
    p_w, is_cust_w = resolve_audio_asset_path("transition_whoosh", "assets/sfx/transition_whoosh.wav", project_root=ROOT, custom_audio_dir=tmp_path)
    assert is_cust_w and p_w == custom_w.resolve()


def test_audio_director_3act_timeline_and_filtergraph(tmp_path):
    from pipeline.core.audio_director import (
        build_3act_master_audio_ffmpeg_cmd,
        build_3act_master_audio_plan,
    )

    tl_act12 = {
        "goal_event": {"is_goal": True, "t_shot": 2.256, "t_goal": 2.86, "finish_label": "KOPFBALL"},
        "audio_cues": [{"cue_id": "crowd_base", "src": "x.wav", "t_start": 0.0}],
    }
    tl_act3 = {
        "goal_event": {"is_goal": True, "t_shot": 0.45, "t_goal": 0.95, "finish_label": "KOPFBALL"},
    }
    meta = {
        "act1_t_cut_sec": 4.26,
        "act2_closeup_dur_sec": 2.5,
        "act12_est_dur_sec": 6.76,
        "act3_slowmo_speed": 0.55,
    }

    plan = build_3act_master_audio_plan(
        tl_act12=tl_act12,
        tl_act3=tl_act3,
        meta=meta,
        dur_act12=6.76,
        dur_act3_out=3.818,
        project_root=ROOT,
        trans_dur=0.20,
    )
    assert plan["act3_offset"] == 6.56
    assert plan["total_dur"] == 10.378
    assert plan["ambient_bed"]["replay_lowpass_hz"] == 2500

    by_id = {e["cue_id"]: e for e in plan["events"]}
    assert "crowd_goal_roar" in by_id and abs(by_id["crowd_goal_roar"]["t_start"] - 2.90) < 0.05
    assert "kick_header" in by_id and abs(by_id["kick_header"]["t_start"] - 2.256) < 0.01
    assert "net_ripple" in by_id and abs(by_id["net_ripple"]["t_start"] - 2.86) < 0.01
    # Slow-Mo Act 3 Cues: 6.56 + 0.45 / 0.55 = 7.378, 6.56 + 0.95 / 0.55 = 8.287
    assert "kick_header_act3" in by_id and abs(by_id["kick_header_act3"]["t_start"] - 7.378) < 0.02
    assert "net_ripple_act3" in by_id and abs(by_id["net_ripple_act3"]["t_start"] - 8.287) < 0.02
    assert "transition_whoosh_act2" in by_id and abs(by_id["transition_whoosh_act2"]["t_start"] - 4.14) < 0.05
    assert "transition_whoosh_act3" in by_id and abs(by_id["transition_whoosh_act3"]["t_start"] - 6.50) < 0.05

    cmd_no_vo = build_3act_master_audio_ffmpeg_cmd("ffmpeg", "in.mp4", "out.mp4", plan)
    fc_no_vo = cmd_no_vo[cmd_no_vo.index("-filter_complex") + 1]
    assert "-c:v" in cmd_no_vo and cmd_no_vo[cmd_no_vo.index("-c:v") + 1] == "copy"
    assert "lowpass=f=2500" in fc_no_vo
    assert "loudnorm=I=-14:TP=-1.5:LRA=7" in fc_no_vo
    assert "alimiter=" in fc_no_vo
    assert "sidechaincompress" not in fc_no_vo

    # Mit Voiceover -> sidechaincompress-Ducking aktiv
    vo_wav = tmp_path / "vo.wav"
    with wave.open(str(vo_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00" * 44100)
    plan_vo = build_3act_master_audio_plan(
        tl_act12=tl_act12,
        tl_act3=tl_act3,
        meta=meta,
        dur_act12=6.76,
        dur_act3_out=3.818,
        project_root=ROOT,
        trans_dur=0.20,
        commentary_wav=vo_wav,
    )
    cmd_vo = build_3act_master_audio_ffmpeg_cmd("ffmpeg", "in.mp4", "out.mp4", plan_vo)
    fc_vo = cmd_vo[cmd_vo.index("-filter_complex") + 1]
    assert "[_bed_bus][_vo_sc]sidechaincompress=" in fc_vo
    assert "[_sfx_bus]" in fc_vo
    # Verifiziere, dass sfx_bus direkt in den finalen Mix geht (nach sidechaincompress), nicht durch sidechaincompress läuft
    sc_idx = fc_vo.index("sidechaincompress=")
    sfx_bus_def_idx = fc_vo.index("[_sfx_bus]")
    assert "[_bed_ducked][_sfx_bus][_vo_mix]amix=" in fc_vo
    assert sfx_bus_def_idx < sc_idx
    assert "loudnorm=I=-14:TP=-1.5:LRA=7" in fc_vo


def test_custom_audio_dir_priority_over_sfx_fallbacks(tmp_path):
    from pipeline.core.audio_director import build_3act_master_audio_plan

    custom_dir = tmp_path / "custom_audio"
    custom_dir.mkdir(parents=True, exist_ok=True)
    for slot in ("crowd_ambient.wav", "crowd_goal.mp3", "kick_power.wav", "header_hit.mp3", "net_swish.wav", "transition_whoosh.mp3"):
        (custom_dir / slot).write_bytes(b"RIFF_DUMMY")

    tl12 = {
        "goal_event": {"t_shot": 2.0, "t_goal": 2.6, "is_goal": True, "finish_label": "Kopfball"},
        "render": {"celebration_closeup": {"t_cut": 3.5}},
    }
    tl3 = {"goal_event": {"t_shot": 0.5, "t_goal": 1.1, "is_goal": True}}
    meta = {"act1_t_cut_sec": 3.5, "act3_slowmo_speed": 0.55}

    plan = build_3act_master_audio_plan(
        tl_act12=tl12,
        tl_act3=tl3,
        meta=meta,
        dur_act12=6.0,
        dur_act3_out=4.0,
        project_root=ROOT,
        custom_audio_dir=custom_dir,
    )
    assert Path(plan["ambient_bed"]["src"]) == (custom_dir / "crowd_ambient.wav").resolve()
    by_id = {e["cue_id"]: Path(e["src"]) for e in plan["events"]}
    assert by_id["crowd_goal_roar"] == (custom_dir / "crowd_goal.mp3").resolve()
    assert by_id["kick_header"] == (custom_dir / "header_hit.mp3").resolve()
    assert by_id["net_ripple"] == (custom_dir / "net_swish.wav").resolve()
    assert by_id["transition_whoosh_act3"] == (custom_dir / "transition_whoosh.mp3").resolve()

    # Auch normaler Power-Schuss nutzt custom kick_power.wav vor assets/sfx/kick_power.wav
    tl12_kick = {"goal_event": {"t_shot": 2.0, "t_goal": 2.6, "is_goal": True, "finish_label": "Torschuss"}}
    plan_kick = build_3act_master_audio_plan(
        tl_act12=tl12_kick, tl_act3=tl3, meta=meta, dur_act12=6.0, dur_act3_out=4.0,
        project_root=ROOT, custom_audio_dir=custom_dir,
    )
    by_id_kick = {e["cue_id"]: Path(e["src"]) for e in plan_kick["events"]}
    assert by_id_kick["kick_power"] == (custom_dir / "kick_power.wav").resolve()


def test_real_custom_whistle_slot_resolution():
    from pipeline.core.audio_sfx import resolve_audio_asset_path

    whistle_path, is_custom = resolve_audio_asset_path(
        "referee_whistle", "assets/sfx/whistle.wav", project_root=ROOT
    )
    assert is_custom is True
    assert whistle_path == (ROOT / "assets" / "audio" / "custom" / "whistle.wav").resolve()
    assert whistle_path.is_file()


def test_save_cue_and_crowd_sigh_custom_slot(tmp_path):
    from pipeline.core.audio_director import build_3act_master_audio_plan

    custom_dir = tmp_path / "custom_audio"
    custom_dir.mkdir(parents=True, exist_ok=True)
    (custom_dir / "crowd_sigh.wav").write_bytes(b"RIFF_SIGH")
    (custom_dir / "gk_catch.wav").write_bytes(b"RIFF_CATCH")
    (custom_dir / "gk_deflect.wav").write_bytes(b"RIFF_DEFLECT")

    tl12 = {"goal_event": {"t_shot": 2.0, "t_goal": 2.6, "is_goal": False, "gk_behavior": "catch"}}
    tl3 = {"goal_event": {"t_shot": 0.5, "t_goal": 1.1, "is_goal": False}}
    meta = {"act1_t_cut_sec": 3.5, "act3_slowmo_speed": 0.55}

    plan = build_3act_master_audio_plan(
        tl_act12=tl12, tl_act3=tl3, meta=meta, dur_act12=6.0, dur_act3_out=4.0,
        project_root=ROOT, custom_audio_dir=custom_dir,
    )
    by_id = {e["cue_id"]: e for e in plan["events"]}
    assert Path(by_id["crowd_sigh"]["src"]) == (custom_dir / "crowd_sigh.wav").resolve()
    assert by_id["crowd_sigh"]["bus"] == "bed"
    assert Path(by_id["gk_catch"]["src"]) == (custom_dir / "gk_catch.wav").resolve()
    assert by_id["gk_catch"]["bus"] == "sfx"
    assert "gk_catch_act3" in by_id

    # Abpraller/Parade -> gk_deflect
    tl12_def = {"goal_event": {"t_shot": 2.0, "t_goal": 2.6, "is_goal": False, "gk_behavior": "deflect"}}
    plan_def = build_3act_master_audio_plan(
        tl_act12=tl12_def, tl_act3=tl3, meta=meta, dur_act12=6.0, dur_act3_out=4.0,
        project_root=ROOT, custom_audio_dir=custom_dir,
    )
    by_id_def = {e["cue_id"]: e for e in plan_def["events"]}
    assert Path(by_id_def["gk_deflect"]["src"]) == (custom_dir / "gk_deflect.wav").resolve()
    assert by_id_def["gk_deflect"]["bus"] == "sfx"


def test_beat2_overflow_protection_short_clip_atempo(tmp_path):
    import wave
    from pipeline.core.audio_director import (
        build_3act_master_audio_ffmpeg_cmd,
        build_3act_master_audio_plan,
    )

    vo_wav = tmp_path / "vo_long.wav"
    n_frames = int(44100 * 10.5)
    with wave.open(str(vo_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00\x00\x00" * n_frames)

    tl12 = {"goal_event": {"t_shot": 2.0, "t_goal": 2.6, "is_goal": True}}
    tl3 = {"goal_event": {"t_shot": 0.5, "t_goal": 1.1, "is_goal": True}}
    meta = {"act1_t_cut_sec": 3.5, "act3_slowmo_speed": 0.55}

    plan = build_3act_master_audio_plan(
        tl_act12=tl12,
        tl_act3=tl3,
        meta=meta,
        dur_act12=5.8,
        dur_act3_out=3.7,
        commentary_wav=vo_wav,
        project_root=ROOT,
    )
    assert plan["total_dur"] == 9.3
    assert 1.0 < plan["vo_atempo"] <= 1.12

    cmd = build_3act_master_audio_ffmpeg_cmd("ffmpeg", "in.mp4", "out.mp4", plan)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert f"atempo={plan['vo_atempo']:.3f}" in fc
