# engine/pipeline/core/commentary_director.py
"""
Phase 2: Zentraler Kommentator-Director + austauschbares TTS + SHA256-Cache.
- 2-Beat-Skript-Generator (`setup_beat` + `goal_beat`) mit Aussprache-Lexikon.
- Audio-Tag-Weiche (`[...]` nur bei `elevenlabs` + `eleven_v3*`/`eleven_v4*`).
- ElevenLabs REST-API via `urllib.request` (kein SDK-Zwang) + automatischer Modell-Fallback.
- 2-Beat-Timing-Sync (`atempo <= 1.15x` / Overlap-Schutz) -> `commentary_wav` für `AudioDirector`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pipeline.core.audio_sfx import _resolve_project_root

DEFAULT_VOICE_ID = "h3nWLtnyp5JkWNEyr02G"
DEFAULT_MODEL_ID = "eleven_v4_turbo"

_GERMAN_UNITS = (
    "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun",
    "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn",
)
_GERMAN_TENS = ("", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig")


def number_to_german_words(n: int) -> str:
    n = int(round(n))
    if n < 0:
        return "null"
    if n < 20:
        return _GERMAN_UNITS[n]
    if n < 100:
        t, u = divmod(n, 10)
        if u == 0:
            return _GERMAN_TENS[t]
        u_word = "ein" if u == 1 else _GERMAN_UNITS[u]
        return f"{u_word}und{_GERMAN_TENS[t]}"
    return str(n)


def load_pronunciation_dict(project_root: Optional[Path | str] = None) -> Dict[str, Dict[str, str]]:
    root = _resolve_project_root(project_root)
    p = root / "config" / "engine" / "pronunciation.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            return {
                "clubs": dict(data.get("clubs") or {}),
                "players": dict(data.get("players") or {}),
            }
        except Exception:
            pass
    return {"clubs": {}, "players": {}}


def resolve_club_callout(club_id: str, pron: Dict[str, Dict[str, str]]) -> str:
    cid = str(club_id or "").strip().lower()
    if cid in pron.get("clubs", {}):
        return pron["clubs"][cid]
    cleaned = re.sub(r"^(fc_|sv_|sc_|rb_|vfb_|tsg_|1_fc_)", "", cid)
    return cleaned.replace("_", " ").strip().title() or "das Heimteam"


def resolve_player_pronunciation(
    player_id: str,
    display_name: Optional[str],
    pron: Dict[str, Dict[str, str]],
    project_root: Optional[Path | str] = None,
) -> Tuple[str, str]:
    """Gibt (FullName, LastName) mit angewandter Aussprache-Korrektur zurück."""
    pid = str(player_id or "").strip().lower()
    players_map = pron.get("players", {})
    raw_name = str(display_name or "").strip()
    if not raw_name and pid:
        root = _resolve_project_root(project_root)
        pcfg = root / "config" / "players" / f"{pid}.json"
        if pcfg.is_file():
            try:
                d = json.loads(pcfg.read_text(encoding="utf-8-sig"))
                raw_name = str(d.get("display_name") or d.get("name") or "").strip()
            except Exception:
                pass
    if not raw_name:
        raw_name = pid.replace("_", " ").title() or "Stürmer"

    parts = raw_name.split()
    last = parts[-1] if parts else raw_name
    if pid in players_map:
        corr = players_map[pid]
        if len(parts) > 1:
            parts[-1] = corr
            return " ".join(parts), corr
        return corr, corr
    return raw_name, last


def apply_audio_tag_policy(text: str, provider: str, model_id: str) -> str:
    """
    Behält `[...]`-Audio-Tags ausschließlich bei `elevenlabs` + `eleven_v3*`/`eleven_v4*`.
    Für alle anderen Modelle/Provider werden `[...]` sauber entfernt.
    """
    prov = str(provider or "").strip().lower()
    mod = str(model_id or "").strip().lower()
    if prov == "elevenlabs" and (mod.startswith("eleven_v3") or mod.startswith("eleven_v4")):
        return re.sub(r"\s+", " ", text).strip()
    stripped = re.sub(r"\[[^\]]*\]", "", text)
    return re.sub(r"\s+", " ", stripped).strip()


def build_commentary_script(
    tl_act12: Dict[str, Any],
    playbook: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Erzeugt deterministisch 2 kurze deutsche Kommentar-Beats (`setup_beat` + `goal_beat`)
    passend zu Tortyp, Distanz, Torschütze, Torwart und neuem Spielstand.
    """
    pron = load_pronunciation_dict(project_root)
    root = _resolve_project_root(project_root)
    render_raw = dict(tl_act12.get("render") or {})
    ge = tl_act12.get("goal_event") or render_raw.get("goal_event") or {}
    mc = render_raw.get("match_context") or (playbook or {}).get("match_context") or {}

    pb_type = str((playbook or {}).get("playbook_type") or (tl_act12.get("playbook") or {}).get("playbook_type") or render_raw.get("playbook_type") or "open_play").lower()
    render_for_ssot = dict(render_raw)
    if ge and not render_for_ssot.get("goal_event"):
        render_for_ssot["goal_event"] = ge
    if pb_type and not render_for_ssot.get("playbook_type"):
        render_for_ssot["playbook_type"] = pb_type

    from pipeline.resolvers.ui_resolver import calculate_goal_distance_and_finish_label

    ssot_dist_m, ssot_finish_lbl = calculate_goal_distance_and_finish_label(render_for_ssot, root)
    finish_label = str(ge.get("finish_label") or ssot_finish_lbl or "").lower()
    is_header = ("kopfball" in finish_label or "header" in finish_label)
    is_goal = bool(ge.get("is_goal", True))
    t_goal_1 = float(ge.get("t_goal") or 2.4)
    dist_m = int(math.floor(float(ssot_dist_m) + 0.5))
    dist_words = number_to_german_words(max(1, dist_m))

    scorer_pid = str(ge.get("scoring_player") or "").strip().lower()
    if not scorer_pid:
        sid = str(ge.get("scorer_id") or "")
        scorer_pid = sid.replace("player_", "") if sid.startswith("player_") else sid
    gk_pid = ""
    for ent in tl_act12.get("entities", []):
        if ent.get("entity_id") == "player_gk" or ent.get("entity_type") == "goalkeeper":
            gk_pid = str(ent.get("player_id") or "")
            break

    shooter_full, shooter_last = resolve_player_pronunciation(scorer_pid, None, pron, project_root)
    _, gk_last = resolve_player_pronunciation(gk_pid, None, pron, project_root)

    scoring_team = str(ge.get("scoring_team") or mc.get("attacking_team") or mc.get("home_team") or "").lower()
    home_team = str(mc.get("home_team") or "").lower()
    away_team = str(mc.get("away_team") or "").lower()
    club_call = resolve_club_callout(scoring_team or home_team, pron)

    h_sc = int(mc.get("home_score", 0))
    a_sc = int(mc.get("away_score", 0))
    if is_goal:
        if scoring_team and away_team and scoring_team == away_team:
            a_sc += 1
        else:
            h_sc += 1
    score_txt = f"{number_to_german_words(h_sc).capitalize()} zu {number_to_german_words(a_sc)}"

    seed_raw = f"{mc.get('fixture_id', '')}|{mc.get('minute', '')}|{scorer_pid}|{pb_type}|{ge.get('target', '')}"
    variant = int(hashlib.sha256(seed_raw.encode("utf-8")).hexdigest()[:8], 16)

    setup_beat: Optional[str] = None
    if t_goal_1 >= 1.8:
        if is_header:
            cands = [
                f"[like a sports commentator, speeding up] Flanke rein auf {shooter_last}...",
                f"[like a sports commentator, speeding up] Hoher Ball auf {shooter_last}...",
            ]
        elif pb_type == "freekick":
            cands = [
                f"[like a sports commentator, speeding up] {shooter_last} läuft an...",
                f"[like a sports commentator, speeding up] Direkter Freistoß, {shooter_last}...",
            ]
        elif pb_type == "penalty":
            cands = [
                f"[like a sports commentator, speeding up] {shooter_last} vom Punkt...",
                f"[like a sports commentator, speeding up] Elfmeter für {club_call}...",
            ]
        elif pb_type == "corner":
            cands = [
                f"[like a sports commentator, speeding up] Ecke rein in den Strafraum...",
                f"[like a sports commentator, speeding up] Hohe Ecke auf {shooter_last}...",
            ]
        else:
            cands = [
                f"[like a sports commentator, speeding up] Ball rein auf {shooter_last}...",
                f"[like a sports commentator, speeding up] {shooter_last} hat Platz...",
            ]
        setup_beat = cands[variant % len(cands)]

    if is_header:
        action_desc = "Kopfball"
    elif pb_type == "freekick":
        action_desc = "Freistoß"
    elif pb_type == "penalty":
        action_desc = "Elfmeter"
    elif pb_type == "corner":
        action_desc = "Abschluss nach Ecke"
    else:
        action_desc = "Schuss"

    if is_goal:
        goal_beat = (
            f"[excited, shouts] TOOR! {shooter_full}! {score_txt} für {club_call}! "
            f"[like a sports commentator] {action_desc} aus {dist_words} Metern, unhaltbar für {gk_last}!"
        )
    else:
        goal_beat = (
            f"[excited, shouts] GEHALTEN! {gk_last} pariert den {action_desc} von {shooter_last}!"
        )

    return {
        "setup_beat": setup_beat,
        "goal_beat": goal_beat,
        "t_goal_1": t_goal_1,
        "shooter": shooter_full,
        "gk": gk_last,
        "club": club_call,
        "score_txt": score_txt,
    }


def _probe_audio_duration_sec(path: Path, ffprobe_exe: str = "ffprobe") -> float:
    try:
        out = subprocess.check_output(
            [str(ffprobe_exe), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
        return float(out)
    except Exception:
        return 2.0


def synthesize_commentary_beat(
    raw_text: str,
    provider: str = "elevenlabs",
    voice_id: Optional[str] = None,
    model_id: Optional[str] = None,
    project_root: Optional[Path | str] = None,
    ffmpeg_exe: str = "ffmpeg",
    cache_dir: Optional[Path | str] = None,
) -> Tuple[Optional[Path], Optional[str], bool]:
    """
    Synthetisiert einen Kommentar-Beat mit SHA256-Cache (`com_<sha16>.wav`).
    Gibt `(wav_path, used_model, cache_hit)` zurück.
    """
    prov = str(provider or "none").strip().lower()
    if prov in ("none", "off", "false", "0", "") or not raw_text:
        return None, None, False

    root = _resolve_project_root(project_root)
    cdir = Path(cache_dir) if cache_dir is not None else (root / "assets" / "sfx" / "commentary_cache")
    cdir.mkdir(parents=True, exist_ok=True)

    eff_voice = (voice_id or os.environ.get("ELEVENLABS_VOICE_ID") or DEFAULT_VOICE_ID).strip()
    primary_model = (model_id or os.environ.get("ELEVENLABS_MODEL_ID") or DEFAULT_MODEL_ID).strip()

    if prov != "elevenlabs":
        return None, None, False

    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        print("[CommentaryDirector] WARN: ELEVENLABS_API_KEY fehlt -> Fallback auf SFX-Only.", flush=True)
        return None, None, False

    model_chain: List[str] = []
    for m in (primary_model, "eleven_v3", "eleven_multilingual_v2"):
        if m and m not in model_chain:
            model_chain.append(m)

    for cand_model in model_chain:
        eff_text = apply_audio_tag_policy(raw_text, prov, cand_model)
        key_src = f"{prov}|{cand_model}|{eff_voice}|{eff_text}"
        digest16 = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]
        wav_path = cdir / f"com_{digest16}.wav"
        if wav_path.is_file() and wav_path.stat().st_size > 0:
            return wav_path, cand_model, True

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{eff_voice}?output_format=mp3_44100_128"
        payload = json.dumps({"text": eff_text, "model_id": cand_model}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                mp3_bytes = resp.read()
        except urllib.error.HTTPError as he:
            if he.code in (400, 404, 422):
                print(f"[CommentaryDirector] Modell '{cand_model}' abgelehnt (HTTP {he.code}), versuche Fallback...", flush=True)
                continue
            print(f"[CommentaryDirector] WARN: ElevenLabs HTTP {he.code} -> Fallback auf SFX-Only.", flush=True)
            return None, None, False
        except Exception as exc:
            print(f"[CommentaryDirector] WARN: ElevenLabs Netzwerkfehler ({exc}) -> Fallback auf SFX-Only.", flush=True)
            return None, None, False

        tmp_mp3 = cdir / f"com_{digest16}.tmp.mp3"
        tmp_wav = cdir / f"com_{digest16}.tmp.wav"
        try:
            tmp_mp3.write_bytes(mp3_bytes)
            conv = subprocess.run(
                [str(ffmpeg_exe), "-nostdin", "-y", "-i", str(tmp_mp3), "-ar", "44100", "-ac", "2", str(tmp_wav)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            )
            if conv.returncode != 0 or not tmp_wav.is_file():
                continue
            os.replace(tmp_wav, wav_path)
            return wav_path, cand_model, False
        finally:
            tmp_mp3.unlink(missing_ok=True)
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)

    return None, None, False


def build_commentary_track(
    tl_act12: Dict[str, Any],
    total_dur: float,
    out_wav: Path | str,
    playbook: Optional[Dict[str, Any]] = None,
    provider: Optional[str] = None,
    voice_id: Optional[str] = None,
    model_id: Optional[str] = None,
    project_root: Optional[Path | str] = None,
    ffmpeg_exe: str = "ffmpeg",
    ffprobe_exe: str = "ffprobe",
    cache_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Erzeugt die synchrone 3-Akt-Kommentator-Spur (`commentary_wav`) aus `setup_beat` + `goal_beat`.
    Passt `setup_beat` per `atempo <= 1.15x` in das Zeitfenster vor `t_goal_1` ein oder droppt ihn bei Überlappung.
    """
    eff_provider = (provider or os.environ.get("OVERTURBO_TTS_PROVIDER") or "none").strip().lower()
    script = build_commentary_script(tl_act12, playbook=playbook, project_root=project_root)
    if eff_provider in ("none", "off", "false", "0", ""):
        return {"commentary_wav": None, "script": script, "provider": eff_provider, "model_used": None}

    goal_wav, model_used, goal_hit = synthesize_commentary_beat(
        script["goal_beat"],
        provider=eff_provider,
        voice_id=voice_id,
        model_id=model_id,
        project_root=project_root,
        ffmpeg_exe=ffmpeg_exe,
        cache_dir=cache_dir,
    )
    if goal_wav is None:
        return {"commentary_wav": None, "script": script, "provider": eff_provider, "model_used": None}

    t_goal_1 = float(script["t_goal_1"])
    goal_start = round(max(0.0, t_goal_1 - 0.05), 3)
    goal_dur = _probe_audio_duration_sec(goal_wav, ffprobe_exe=ffprobe_exe)

    setup_wav: Optional[Path] = None
    setup_dur = 0.0
    setup_atempo = 1.0
    setup_kept = False
    if script.get("setup_beat"):
        setup_wav, _, _ = synthesize_commentary_beat(
            script["setup_beat"],
            provider=eff_provider,
            voice_id=voice_id,
            model_id=model_used or model_id,
            project_root=project_root,
            ffmpeg_exe=ffmpeg_exe,
            cache_dir=cache_dir,
        )
        if setup_wav is not None:
            setup_dur = _probe_audio_duration_sec(setup_wav, ffprobe_exe=ffprobe_exe)
            avail = max(0.0, (t_goal_1 - 0.15) - 0.15)
            if setup_dur <= avail:
                setup_kept = True
            elif avail > 0.25 and (setup_dur / 1.15) <= avail:
                setup_atempo = round(min(1.15, setup_dur / avail), 3)
                setup_kept = True

    out_p = Path(out_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tot = round(max(float(total_dur), goal_start + goal_dur), 3)

    cmd = [str(ffmpeg_exe), "-nostdin", "-y"]
    filter_parts: List[str] = []
    labels: List[str] = []
    idx = 0

    if setup_kept and setup_wav is not None:
        cmd += ["-i", str(setup_wav)]
        ch = ["aresample=44100", "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"]
        if setup_atempo > 1.001:
            ch.append(f"atempo={setup_atempo:.3f}")
        ch.append("adelay=150|150")
        filter_parts.append(f"[{idx}:a]{','.join(ch)}[_s]")
        labels.append("[_s]")
        idx += 1

    cmd += ["-i", str(goal_wav)]
    delay_g_ms = int(round(goal_start * 1000))
    ch_g = ["aresample=44100", "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"]
    if delay_g_ms > 0:
        ch_g.append(f"adelay={delay_g_ms}|{delay_g_ms}")
    filter_parts.append(f"[{idx}:a]{','.join(ch_g)}[_g]")
    labels.append("[_g]")

    if len(labels) == 1:
        filter_parts.append(f"{labels[0]}apad=whole_dur={tot:.3f},atrim=0:{tot:.3f}[_vo]")
    else:
        filter_parts.append(f"{''.join(labels)}amix=inputs=2:duration=longest:normalize=0,apad=whole_dur={tot:.3f},atrim=0:{tot:.3f}[_vo]")

    cmd += ["-filter_complex", ";".join(filter_parts), "-map", "[_vo]", "-ar", "44100", "-ac", "2", str(out_p)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    if r.returncode != 0 or not out_p.is_file():
        return {"commentary_wav": None, "script": script, "provider": eff_provider, "model_used": model_used}

    return {
        "commentary_wav": out_p,
        "script": script,
        "provider": eff_provider,
        "model_used": model_used,
        "goal_cache_hit": goal_hit,
        "setup_kept": setup_kept,
        "setup_dur_sec": round(setup_dur, 3),
        "setup_atempo": setup_atempo,
        "goal_dur_sec": round(goal_dur, 3),
        "goal_start_sec": goal_start,
    }
