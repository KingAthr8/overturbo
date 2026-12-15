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
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def resolve_ffmpeg_and_ffprobe(paths_cfg: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """
    Zentrale SSOT-Auflösung für `ffmpeg` und `ffprobe` (funktioniert auch ohne `PATH`-Eintrag
    unter Windows, indem Geschwister-Binaries neben `ffmpeg_exe` und Standard-Pfade geprüft werden).
    """
    cfg = paths_cfg or {}

    def _pick_exe(env_keys: Tuple[str, ...], cfg_keys: Tuple[str, ...], bin_names: Tuple[str, ...], fallbacks: Tuple[str, ...]) -> Optional[str]:
        for ek in env_keys:
            val = os.environ.get(ek, "").strip()
            if val and (os.path.isfile(val) or shutil.which(val)):
                return val
        for ck in cfg_keys:
            val = str(cfg.get(ck) or "").strip()
            if val and (os.path.isfile(val) or shutil.which(val)):
                return val
        for bn in bin_names:
            w = shutil.which(bn)
            if w:
                return w
        for fb in fallbacks:
            if os.path.isfile(fb):
                return fb
        return None

    ffmpeg_exe = _pick_exe(
        ("OVERTURBO_FFMPEG_EXE", "FFMPEG_EXE"),
        ("ffmpeg_exe", "ffmpeg"),
        ("ffmpeg", "ffmpeg.exe"),
        ("C:/tools/ffmpeg/bin/ffmpeg.exe", "C:/ffmpeg/bin/ffmpeg.exe"),
    ) or "ffmpeg"

    sibling_probes: List[str] = []
    if ffmpeg_exe and os.path.isabs(ffmpeg_exe):
        fp_dir = Path(ffmpeg_exe).parent
        sibling_probes.extend([str(fp_dir / "ffprobe.exe"), str(fp_dir / "ffprobe")])

    ffprobe_exe = _pick_exe(
        ("OVERTURBO_FFPROBE_EXE", "FFPROBE_EXE"),
        ("ffprobe_exe", "ffprobe"),
        ("ffprobe", "ffprobe.exe"),
        tuple(sibling_probes) + ("C:/tools/ffmpeg/bin/ffprobe.exe", "C:/ffmpeg/bin/ffprobe.exe"),
    ) or "ffprobe"

    return ffmpeg_exe, ffprobe_exe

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
    pb_outcome = str((tl_act12.get("playbook") or {}).get("outcome") or tl_act12.get("render", {}).get("outcome") or ge1.get("outcome") or "").lower()
    if "is_goal" in ge1:
        is_goal = bool(ge1["is_goal"])
    elif pb_outcome in ("save", "saved", "miss", "post", "woodwork", "blocked"):
        is_goal = False
    else:
        is_goal = True

    t_goal_1 = float(ge1["t_goal"]) if ge1.get("t_goal") is not None else (
        float(meta["act1_t_goal_sec"]) if meta.get("act1_t_goal_sec") is not None else round(max(1.2, act2_cut - 1.2), 3)
    )
    t_shot_1 = float(ge1["t_shot"]) if ge1.get("t_shot") is not None else round(max(0.3, t_goal_1 - 0.65), 3)
    t_goal_3_rel = float(ge3["t_goal"]) if ge3.get("t_goal") is not None else (
        float(meta["act3_t_goal_rel_sec"]) if meta.get("act3_t_goal_rel_sec") is not None else None
    )
    t_shot_3_rel = float(ge3["t_shot"]) if ge3.get("t_shot") is not None else (
        float(meta["act3_t_shot_rel_sec"]) if meta.get("act3_t_shot_rel_sec") is not None else (
            round(max(0.15, t_goal_3_rel - 0.55), 3) if t_goal_3_rel is not None else None
        )
    )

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

    # 2. Torjubel / Raunen einmalig ab t_goal_1 (trägt über Act 2 in Act 3) -> Bus A (bed)
    if t_goal_1 is not None and 0.0 <= t_goal_1 < total_dur:
        if is_goal:
            roar_p = _resolve_cue_file("crowd_goal_roar", "assets/sfx/crowd_goal_roar.wav", root, custom_audio_dir)
            events.append({
                "cue_id": "crowd_goal_roar",
                "bus": "bed",
                "src": str(roar_p),
                "t_start": round(t_goal_1 + 0.04, 3),
                "volume": 0.82,
                "fade_in_sec": 0.16,
                "fade_out_sec": 1.35,
                "max_dur_sec": round(min(4.5, max(1.2, total_dur - t_goal_1)), 3),
            })
        else:
            sigh_p = _resolve_cue_file("crowd_sigh", "assets/sfx/crowd_sigh.wav", root, custom_audio_dir)
            events.append({
                "cue_id": "crowd_sigh",
                "bus": "bed",
                "src": str(sigh_p),
                "t_start": round(t_goal_1 + 0.08, 3),
                "volume": 0.55,
                "fade_in_sec": 0.10,
                "fade_out_sec": 0.80,
                "max_dur_sec": round(min(2.6, max(0.8, total_dur - t_goal_1)), 3),
            })

    # 3. Action-SFX Act 1 -> Bus B (sfx, ungeduckt)
    kick_p = _resolve_cue_file(kick_cue, kick_default, root, custom_audio_dir)
    net_p = _resolve_cue_file("net_ripple", "assets/sfx/net_ripple.wav", root, custom_audio_dir)
    gk_behav = str(ge1.get("gk_behavior") or ge1.get("outcome") or "").lower()
    if any(tok in gk_behav for tok in ("deflect", "parry", "rebound", "tip", "punch")):
        save_cue, save_default = "gk_deflect", "assets/sfx/gk_deflect.wav"
    else:
        save_cue, save_default = "gk_catch", "assets/sfx/gk_catch.wav"
    save_p = _resolve_cue_file(save_cue, save_default, root, custom_audio_dir)

    if t_shot_1 is not None and 0.0 <= t_shot_1 < act3_offset:
        events.append({"cue_id": kick_cue, "bus": "sfx", "src": str(kick_p), "t_start": round(t_shot_1, 3), "volume": 0.95})
    if t_goal_1 is not None and 0.0 <= t_goal_1 < act3_offset:
        if is_goal:
            events.append({"cue_id": "net_ripple", "bus": "sfx", "src": str(net_p), "t_start": round(t_goal_1, 3), "volume": 0.85})
        else:
            events.append({"cue_id": save_cue, "bus": "sfx", "src": str(save_p), "t_start": round(t_goal_1, 3), "volume": 0.85})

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
                "bus": "sfx",
                "src": str(c["src"]),
                "t_start": round(t_c, 3),
                "volume": float(c.get("volume", 0.65)),
            })

    # 4. Action-SFX Act 3 (Slow-Mo-zeitversetzt: t_master = act3_offset + t_rel / slowmo_speed) -> Bus B (sfx)
    if t_shot_3_rel is not None:
        t_shot_3_m = round(act3_offset + t_shot_3_rel / slowmo_speed, 3)
        if act3_offset <= t_shot_3_m < total_dur:
            events.append({"cue_id": f"{kick_cue}_act3", "bus": "sfx", "src": str(kick_p), "t_start": t_shot_3_m, "volume": 0.72})
    if t_goal_3_rel is not None:
        t_goal_3_m = round(act3_offset + t_goal_3_rel / slowmo_speed, 3)
        if act3_offset <= t_goal_3_m < total_dur:
            if is_goal:
                events.append({"cue_id": "net_ripple_act3", "bus": "sfx", "src": str(net_p), "t_start": t_goal_3_m, "volume": 0.62})
            else:
                events.append({"cue_id": f"{save_cue}_act3", "bus": "sfx", "src": str(save_p), "t_start": t_goal_3_m, "volume": 0.62})

    # 5. Broadcast-Transitions (Schnitt zu Act 2 & White-Flash zu Act 3) -> Bus B (sfx)
    whoosh_p = _resolve_cue_file("transition_whoosh", "assets/sfx/transition_whoosh.wav", root, custom_audio_dir)
    if 0.2 <= act2_cut < act3_offset:
        events.append({
            "cue_id": "transition_whoosh_act2",
            "bus": "sfx",
            "src": str(whoosh_p),
            "t_start": round(max(0.0, act2_cut - 0.12), 3),
            "volume": 0.58,
        })
    events.append({
        "cue_id": "transition_whoosh_act3",
        "bus": "sfx",
        "src": str(whoosh_p),
        "t_start": round(max(0.0, act3_offset - 0.06), 3),
        "volume": 0.58,
    })

    vo_path: Optional[str] = None
    vo_atempo = 1.0
    if commentary_wav is not None:
        vp = Path(commentary_wav)
        if vp.is_file() and vp.stat().st_size > 0:
            vo_path = str(vp.resolve())
            try:
                with wave.open(vo_path, "rb") as wf:
                    fr = wf.getframerate()
                    if fr > 0:
                        vo_dur = wf.getnframes() / float(fr)
                        rem = max(0.5, total_dur - 0.10)
                        if vo_dur > rem:
                            vo_atempo = round(min(1.12, vo_dur / rem), 3)
            except Exception:
                pass

    return {
        "total_dur": total_dur,
        "act2_cut": round(act2_cut, 3),
        "act3_offset": act3_offset,
        "slowmo_speed": slowmo_speed,
        "ambient_bed": {
            "src": str(amb_path),
            "volume_live": 0.36,
            "volume_replay": 0.20,
            "replay_lowpass_hz": 2500,
        },
        "events": [e for e in events if os.path.isfile(str(e.get("src", "")))],
        "commentary_wav": vo_path,
        "vo_atempo": vo_atempo,
    }


def build_lineup_master_audio_plan(
    total_dur: float,
    view_switches: Optional[List[float]] = None,
    commentary_wav: Optional[Path | str] = None,
    project_root: Optional[Path | str] = None,
    custom_audio_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Erzeugt den 3-Bus-Master-Audio-Plan für 1-Klub- oder 2-Klub-Lineup-Videos:
      - Bus A (geduckt): Durchgängiges `crowd_ambient.wav` ohne Replay-Lowpass
      - Bus B (ungeduckt): `transition_whoosh.wav` an jedem View-/Team-Wechsel (`view_switches`)
      - Bus C (Voiceover): Sequenzielle 4-/8-Beat-Lineup-Spur mit `sidechaincompress` + `-14 LUFS`
    """
    root = _resolve_project_root(project_root)
    tot = round(max(1.0, float(total_dur)), 3)
    amb_path = _resolve_cue_file("crowd_ambient", "assets/sfx/crowd_ambient.wav", root, custom_audio_dir)
    whoosh_p = _resolve_cue_file("transition_whoosh", "assets/sfx/transition_whoosh.wav", root, custom_audio_dir)

    events: List[Dict[str, Any]] = []
    for idx, t_sw in enumerate(view_switches or []):
        t_val = float(t_sw)
        if 0.15 <= t_val < tot:
            events.append({
                "cue_id": f"transition_whoosh_view_{idx + 1}",
                "bus": "sfx",
                "src": str(whoosh_p),
                "t_start": round(max(0.0, t_val - 0.10), 3),
                "volume": 0.58,
            })

    vo_path: Optional[str] = None
    if commentary_wav is not None:
        vp = Path(commentary_wav)
        if vp.is_file() and vp.stat().st_size > 0:
            vo_path = str(vp.resolve())

    return {
        "total_dur": tot,
        "act2_cut": tot,
        "act3_offset": round(tot + 1.0, 3),  # kein Act-3-Lowpass beim Lineup
        "slowmo_speed": 1.0,
        "ambient_bed": {
            "src": str(amb_path),
            "volume_live": 0.32,
            "volume_replay": 0.32,
            "replay_lowpass_hz": 2500,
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
    sfx_labels: List[str] = []
    next_idx = 1

    # Input 1: Stadion-Bett (Bus A: Endlos-Loop -> zweigeteilt für nahtlose Act-3-Replay-Akustik)
    if os.path.isfile(str(amb.get("src", ""))):
        cmd += ["-stream_loop", "-1", "-i", str(amb["src"])]
        in_i = next_idx
        next_idx += 1
        vol_live = float(amb.get("volume_live", 0.36))
        vol_rep = float(amb.get("volume_replay", 0.20))
        lp_hz = int(amb.get("replay_lowpass_hz", 2500))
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

    # Einzel-Cues sauber auf Bus A (Stadionjubel/-raunen) oder Bus B (ungeduckte Action-/Transition-SFX) routen
    _bed_cue_ids = {"crowd_goal_roar", "crowd_sigh", "crowd_ambient", "crowd_base"}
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

        ev_bus = str(ev.get("bus") or ("bed" if str(ev.get("cue_id") or "") in _bed_cue_ids else "sfx")).lower()
        if ev_bus == "bed":
            bed_labels.append(lbl)
        else:
            sfx_labels.append(lbl)

    # Bus A (`_bed_bus`): Stadionbett + Torjubel
    if not bed_labels:
        filter_parts.append(f"anullsrc=r=44100:cl=stereo,atrim=0:{total_dur:.3f}[_bed_bus]")
    elif len(bed_labels) == 1:
        filter_parts.append(f"{bed_labels[0]}apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f}[_bed_bus]")
    else:
        filter_parts.append(
            "".join(bed_labels)
            + f"amix=inputs={len(bed_labels)}:duration=longest:normalize=0,apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f}[_bed_bus]"
        )

    # Bus B (`_sfx_bus`): Action-SFX & Broadcast-Transitions (ungeduckt!)
    has_sfx_bus = bool(sfx_labels)
    if len(sfx_labels) == 1:
        filter_parts.append(f"{sfx_labels[0]}apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f}[_sfx_bus]")
    elif len(sfx_labels) > 1:
        filter_parts.append(
            "".join(sfx_labels)
            + f"amix=inputs={len(sfx_labels)}:duration=longest:normalize=0,apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f}[_sfx_bus]"
        )

    if vo_path:
        cmd += ["-i", vo_path]
        vo_i = next_idx
        next_idx += 1
        vo_atempo = float(audio_plan.get("vo_atempo") or 1.0)
        atempo_str = f"atempo={vo_atempo:.3f}," if vo_atempo > 1.001 else ""
        filter_parts.append(
            f"[{vo_i}:a]aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"{atempo_str}volume=0.82,asplit=2[_vo_sc][_vo_mix]"
        )
        filter_parts.append(
            "[_bed_bus][_vo_sc]sidechaincompress=threshold=0.065:ratio=2.4:attack=18:release=340:makeup=1[_bed_ducked]"
        )
        mix_inputs = ["[_bed_ducked]"]
        if has_sfx_bus:
            mix_inputs.append("[_sfx_bus]")
        mix_inputs.append("[_vo_mix]")
        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=longest:normalize=0,"
            "loudnorm=I=-14:TP=-1.5:LRA=7,alimiter=limit=0.89:level=false[_aout]"
        )
    else:
        if has_sfx_bus:
            filter_parts.append(
                "[_bed_bus][_sfx_bus]amix=inputs=2:duration=longest:normalize=0,"
                "loudnorm=I=-14:TP=-1.5:LRA=7,alimiter=limit=0.89:level=false[_aout]"
            )
        else:
            filter_parts.append("[_bed_bus]loudnorm=I=-14:TP=-1.5:LRA=7,alimiter=limit=0.89:level=false[_aout]")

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
