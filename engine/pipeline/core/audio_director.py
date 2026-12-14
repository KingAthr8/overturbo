# engine/pipeline/core/audio_director.py
"""
Zentraler 3-Akt-Broadcast-Audio-Director (Phase 1):
- Durchgängiges Stadion-Bett (`crowd_ambient`) ohne harte Akt-Schnitte
  + dezente Replay-Akustik (Absenkung + Tiefpass `lowpass=f=2400`) in Akt 3.
- Einmaliger, durchtragender Torjubel (`crowd_goal`) ab Akt-1-`t_goal` über Akt 2 bis in Akt 3.
- Präzise Action-SFX (Akt 1 + zeitversetzt in Akt 3) & `transition_whoosh` an beiden Schnitten.
- Optionales `sidechaincompress`-Ducking (-6 bis -8 dB) bei anliegendem Voiceover (`commentary_wav`).
- Broadcast-Mastering via `loudnorm=I=-14:TP=-1.5:LRA=11` + `alimiter`.
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.core.audio_sfx import (
    _is_inside_custom_audio_dir,
    _resolve_project_root,
    resolve_audio_asset_path,
)


def ensure_transition_whoosh_asset(
    project_root: Optional[Path | str] = None,
) -> Path:
    """
    Stellt sicher, dass ein sauberer synthetischer `assets/sfx/transition_whoosh.wav`-Fallback
    existiert (schreibt niemals nach `assets/audio/custom/`).
    """
    root = _resolve_project_root(project_root)
    out_path = (root / "assets" / "sfx" / "transition_whoosh.wav").resolve()
    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path
    if _is_inside_custom_audio_dir(out_path, root):
        raise RuntimeError(f"Refusing to write synthetic asset inside custom dir: {out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sr = 44100
    dur = 0.34
    n_samples = int(sr * dur)
    # Sanfter gefilterter Rausch-/Sub-Sweep für Broadcast-Whoosh
    seed_state = 133742
    prev = 0.0
    frames = bytearray()
    for i in range(n_samples):
        u = i / float(max(1, n_samples - 1))
        env = math.sin(math.pi * u) ** 1.6
        seed_state = (1103515245 * seed_state + 12345) & 0x7FFFFFFF
        noise = ((seed_state / 0x7FFFFFFF) * 2.0 - 1.0)
        cutoff = 0.06 + 0.24 * math.sin(math.pi * u)
        prev = prev + cutoff * (noise - prev)
        sub = 0.22 * math.sin(2.0 * math.pi * (95.0 - 45.0 * u) * (i / sr))
        val = max(-0.95, min(0.95, (prev * 1.45 + sub) * env * 0.55))
        frames.extend(struct.pack("<h", int(val * 32767)))

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    return out_path


def _resolve_cue_file(
    cue_name: str,
    default_rel: str,
    root: Path,
    custom_audio_dir: Optional[Path | str] = None,
) -> Path:
    resolved, is_custom = resolve_audio_asset_path(
        cue_name, default_rel, project_root=root, custom_audio_dir=custom_audio_dir
    )
    if not is_custom and cue_name == "transition_whoosh" and not resolved.is_file():
        return ensure_transition_whoosh_asset(root)
    return resolved


def build_3act_master_audio_plan(
    tl_act12: Dict[str, Any],
    tl_act3: Dict[str, Any],
    meta: Dict[str, Any],
    dur_act12: float,
    dur_act3_out: float,
    project_root: Optional[Path | str] = None,
    custom_audio_dir: Optional[Path | str] = None,
    trans_dur: float = 0.20,
    commentary_wav: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Erzeugt die durchgängige 3-Akt-Master-Audio-Timeline aus `meta`, `tl_act12` und `tl_act3`.
    """
    root = _resolve_project_root(project_root)
    d12 = max(0.2, float(dur_act12))
    d3_out = max(0.4, float(dur_act3_out))
    td = max(0.0, float(trans_dur))
    act3_offset = round(max(0.1, d12 - td), 3)
    total_dur = round(max(0.5, act3_offset + d3_out), 3)
    slowmo_speed = max(0.25, min(1.0, float(meta.get("act3_slowmo_speed") or 0.55)))
    act2_cut = float(meta.get("act1_t_cut_sec") or max(0.5, d12 - 2.5))

    ge1 = tl_act12.get("goal_event") or tl_act12.get("render", {}).get("goal_event") or {}
    ge3 = tl_act3.get("goal_event") or tl_act3.get("render", {}).get("goal_event") or {}
    is_goal = bool(ge1.get("is_goal", True))

    t_shot_1 = float(ge1["t_shot"]) if ge1.get("t_shot") is not None else None
    t_goal_1 = float(ge1["t_goal"]) if ge1.get("t_goal") is not None else None
    t_shot_3_rel = float(ge3["t_shot"]) if ge3.get("t_shot") is not None else None
    t_goal_3_rel = float(ge3["t_goal"]) if ge3.get("t_goal") is not None else None

    finish_label = str(ge1.get("finish_label") or "").lower()
    shot_mod = str(ge1.get("shot_modifier") or "").lower()
    if "kopfball" in finish_label or "header" in finish_label:
        kick_cue = "kick_header"
        kick_default = "assets/sfx/header_hit.wav"
    elif "lupfer" in finish_label or "chip" in shot_mod or "lob" in shot_mod:
        kick_cue = "kick_chip"
        kick_default = "assets/sfx/kick_chip.wav"
    else:
        kick_cue = "kick_power"
        kick_default = "assets/sfx/kick_power.wav"

    # 1. Durchgängiges Stadion-Bett (Act 1 + Act 2 voll, Act 3 Replay mit Tiefpass + Absenkung)
    amb_path = _resolve_cue_file("crowd_ambient", "assets/sfx/crowd_ambient.wav", root, custom_audio_dir)

    events: List[Dict[str, Any]] = []

    # 2. Torjubel / Raunen einmalig ab t_goal_1 (trägt über Act 2 in Act 3)
    if t_goal_1 is not None and 0.0 <= t_goal_1 < total_dur:
        if is_goal:
            roar_p = _resolve_cue_file("crowd_goal_roar", "assets/sfx/crowd_goal_roar.wav", root, custom_audio_dir)
            events.append({
                "cue_id": "crowd_goal_roar",
                "src": str(roar_p),
                "t_start": round(t_goal_1 + 0.04, 3),
                "volume": 0.52,
                "fade_in_sec": 0.16,
                "fade_out_sec": 1.35,
                "max_dur_sec": round(min(4.5, max(1.2, total_dur - t_goal_1)), 3),
            })
        else:
            sigh_p = _resolve_cue_file("crowd_sigh", "assets/sfx/crowd_sigh.wav", root, custom_audio_dir)
            events.append({
                "cue_id": "crowd_sigh",
                "src": str(sigh_p),
                "t_start": round(t_goal_1 + 0.08, 3),
                "volume": 0.42,
                "fade_in_sec": 0.10,
                "fade_out_sec": 0.80,
                "max_dur_sec": round(min(2.6, max(0.8, total_dur - t_goal_1)), 3),
            })

    # 3. Action-SFX Act 1
    kick_p = _resolve_cue_file(kick_cue, kick_default, root, custom_audio_dir)
    net_p = _resolve_cue_file("net_ripple", "assets/sfx/net_ripple.wav", root, custom_audio_dir)
    if t_shot_1 is not None and 0.0 <= t_shot_1 < act3_offset:
        events.append({"cue_id": kick_cue, "src": str(kick_p), "t_start": round(t_shot_1, 3), "volume": 0.72})
    if is_goal and t_goal_1 is not None and 0.0 <= t_goal_1 < act3_offset:
        events.append({"cue_id": "net_ripple", "src": str(net_p), "t_start": round(t_goal_1, 3), "volume": 0.62})

    # Bestehende Zusatz-Cues aus tl_act12 übernehmen (Pfiff, Pfosten, Grätsche, Mauer — ohne doppelte crowd/kick/net)
    _skip_cues = {"crowd_base", "crowd_ambient", "crowd_goal_roar", "crowd_sigh", "kick_power", "kick_header", "kick_chip", "net_ripple"}
    for c in (tl_act12.get("audio_cues") or []):
        cid = str(c.get("cue_id") or "")
        if cid in _skip_cues:
            continue
        t_c = float(c.get("t_start", 0.0))
        if 0.0 <= t_c < act2_cut and c.get("src") and os.path.isfile(str(c["src"])):
            events.append({
                "cue_id": cid,
                "src": str(c["src"]),
                "t_start": round(t_c, 3),
                "volume": float(c.get("volume", 0.55)),
            })

    # 4. Action-SFX Act 3 (Slow-Mo-zeitversetzt: t_master = act3_offset + t_rel / slowmo_speed)
    if t_shot_3_rel is not None:
        t_shot_3_m = round(act3_offset + t_shot_3_rel / slowmo_speed, 3)
        if act3_offset <= t_shot_3_m < total_dur:
            events.append({"cue_id": f"{kick_cue}_act3", "src": str(kick_p), "t_start": t_shot_3_m, "volume": 0.56})
    if is_goal and t_goal_3_rel is not None:
        t_goal_3_m = round(act3_offset + t_goal_3_rel / slowmo_speed, 3)
        if act3_offset <= t_goal_3_m < total_dur:
            events.append({"cue_id": "net_ripple_act3", "src": str(net_p), "t_start": t_goal_3_m, "volume": 0.48})

    # 5. Broadcast-Transitions (Schnitt zu Act 2 & White-Flash zu Act 3)
    whoosh_p = _resolve_cue_file("transition_whoosh", "assets/sfx/transition_whoosh.wav", root, custom_audio_dir)
    if 0.2 <= act2_cut < act3_offset:
        events.append({
            "cue_id": "transition_whoosh_act2",
            "src": str(whoosh_p),
            "t_start": round(max(0.0, act2_cut - 0.12), 3),
            "volume": 0.46,
        })
    events.append({
        "cue_id": "transition_whoosh_act3",
        "src": str(whoosh_p),
        "t_start": round(max(0.0, act3_offset - 0.06), 3),
        "volume": 0.50,
    })

    vo_path: Optional[str] = None
    if commentary_wav is not None:
        vp = Path(commentary_wav)
        if vp.is_file() and vp.stat().st_size > 0:
            vo_path = str(vp.resolve())

    return {
        "total_dur": total_dur,
        "act2_cut": round(act2_cut, 3),
        "act3_offset": act3_offset,
        "slowmo_speed": slowmo_speed,
        "ambient_bed": {
            "src": str(amb_path),
            "volume_live": 0.24,
            "volume_replay": 0.14,
            "replay_lowpass_hz": 2400,
        },
        "events": [e for e in events if os.path.isfile(str(e.get("src", "")))],
        "commentary_wav": vo_path,
    }


def build_3act_master_audio_ffmpeg_cmd(
    ffmpeg_exe: str,
    video_in_mp4: str,
    video_out_mp4: str,
    audio_plan: Dict[str, Any],
) -> List[str]:
    """
    Erzeugt den FFmpeg-Befehl für den Master-Audio-Mux (`-c:v copy`, kein Re-Encoding!).
    Enthält durchgängiges Stadionbett (mit Act-3-Tiefpass), punktgenaue SFX, optionales
    `sidechaincompress`-Ducking bei Voiceover sowie `loudnorm=I=-14:TP=-1.5:LRA=11`.
    """
    total_dur = float(audio_plan["total_dur"])
    act3_offset = float(audio_plan["act3_offset"])
    amb = audio_plan["ambient_bed"]
    events = list(audio_plan.get("events") or [])
    vo_path = audio_plan.get("commentary_wav")

    cmd = [str(ffmpeg_exe), "-nostdin", "-y", "-i", str(video_in_mp4)]
    filter_parts: List[str] = []
    bed_labels: List[str] = []
    next_idx = 1

    # Input 1: Stadion-Bett (Endlos-Loop -> zweigeteilt für nahtlose Act-3-Replay-Akustik)
    if os.path.isfile(str(amb.get("src", ""))):
        cmd += ["-stream_loop", "-1", "-i", str(amb["src"])]
        in_i = next_idx
        next_idx += 1
        vol_live = float(amb.get("volume_live", 0.24))
        vol_rep = float(amb.get("volume_replay", 0.14))
        lp_hz = int(amb.get("replay_lowpass_hz", 2400))
        fade_out_st = round(max(0.0, total_dur - 0.55), 3)
        filter_parts.append(
            f"[{in_i}:a]aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"atrim=0:{total_dur + 0.10:.3f},asetpts=PTS-STARTPTS,asplit=2[_amb_a][_amb_b]"
        )
        filter_parts.append(
            f"[_amb_a]atrim=0:{min(total_dur, act3_offset + 0.15):.3f},asetpts=PTS-STARTPTS,"
            f"volume={vol_live:.3f},afade=t=in:st=0:d=0.25,afade=t=out:st={max(0.0, act3_offset - 0.05):.3f}:d=0.20[_amb_live]"
        )
        filter_parts.append(
            f"[_amb_b]atrim={act3_offset:.3f}:{total_dur + 0.05:.3f},asetpts=PTS-STARTPTS,"
            f"lowpass=f={lp_hz},volume={vol_rep:.3f},adelay={int(round(act3_offset * 1000))}|{int(round(act3_offset * 1000))},"
            f"afade=t=in:st={act3_offset:.3f}:d=0.18,afade=t=out:st={fade_out_st:.3f}:d=0.50[_amb_rep]"
        )
        bed_labels.extend(["[_amb_live]", "[_amb_rep]"])

    # Einzel-Cues (Torjubel, Kicks, Netz, Transitions)
    for ev_idx, ev in enumerate(events):
        cmd += ["-i", str(ev["src"])]
        in_i = next_idx
        next_idx += 1
        lbl = f"[_ev{ev_idx}]"
        delay_ms = max(0, int(round(float(ev.get("t_start", 0.0)) * 1000)))
        vol = float(ev.get("volume", 0.6))
        chain = [
            "aresample=44100",
            "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo",
        ]
        if ev.get("max_dur_sec"):
            md = float(ev["max_dur_sec"])
            chain.append(f"atrim=0:{md:.3f}")
            chain.append("asetpts=PTS-STARTPTS")
        if ev.get("fade_in_sec"):
            chain.append(f"afade=t=in:st=0:d={float(ev['fade_in_sec']):.3f}")
        if ev.get("fade_out_sec") and ev.get("max_dur_sec"):
            fo_d = min(float(ev["fade_out_sec"]), float(ev["max_dur_sec"]) * 0.5)
            fo_st = max(0.0, float(ev["max_dur_sec"]) - fo_d)
            chain.append(f"afade=t=out:st={fo_st:.3f}:d={fo_d:.3f}")
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}|{delay_ms}")
        chain.append(f"volume={vol:.3f}")
        filter_parts.append(f"[{in_i}:a]{','.join(chain)}{lbl}")
        bed_labels.append(lbl)

    if not bed_labels:
        # Fallback: Stille erzeugen
        filter_parts.append(f"anullsrc=r=44100:cl=stereo,atrim=0:{total_dur:.3f}[_bed]")
    elif len(bed_labels) == 1:
        filter_parts.append(f"{bed_labels[0]}apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f}[_bed]")
    else:
        filter_parts.append(
            "".join(bed_labels)
            + f"amix=inputs={len(bed_labels)}:duration=longest:normalize=0,apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f}[_bed]"
        )

    if vo_path:
        cmd += ["-i", vo_path]
        vo_i = next_idx
        next_idx += 1
        filter_parts.append(
            f"[{vo_i}:a]aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume=1.05,asplit=2[_vo_sc][_vo_mix]"
        )
        filter_parts.append(
            "[_bed][_vo_sc]sidechaincompress=threshold=0.03:ratio=4:attack=35:release=280:makeup=1[_bed_ducked]"
        )
        filter_parts.append(
            "[_bed_ducked][_vo_mix]amix=inputs=2:duration=longest:normalize=0,"
            "loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.92:level=false[_aout]"
        )
    else:
        filter_parts.append("[_bed]loudnorm=I=-14:TP=-1.5:LRA=11,alimiter=limit=0.92:level=false[_aout]")

    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", "0:v",
        "-map", "[_aout]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-ar", "44100",
        "-ac", "2",
        "-b:a", "192k",
        "-shortest",
        str(video_out_mp4),
    ]
    return cmd


def apply_3act_master_audio(
    ffmpeg_exe: str,
    video_in_mp4: str,
    video_out_mp4: str,
    audio_plan: Dict[str, Any],
    timeout_sec: int = 90,
) -> subprocess.CompletedProcess:
    """Führt den schnellen Master-Audio-Mux (`-c:v copy`) aus."""
    cmd = build_3act_master_audio_ffmpeg_cmd(ffmpeg_exe, video_in_mp4, video_out_mp4, audio_plan)
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_sec)
