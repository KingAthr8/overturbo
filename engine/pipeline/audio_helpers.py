"""
audio_helpers.py - TTS Commentary Generator (ElevenLabs)
Kurze, getimete Kommentar-Clips fuer Freikick-Videos.
"""
from __future__ import annotations
import os
import json
import subprocess
from pathlib import Path


def resolve_player_display_name(player_id: str, players_dir=None) -> str:
    if players_dir:
        cfg_path = Path(players_dir) / f"{player_id}.json"
        if cfg_path.exists():
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                name = data.get("display_name") or data.get("name") or ""
                if name:
                    return name
            except Exception:
                pass
    return player_id.replace("_", " ").title()


def generate_intro_text(shooter_name: str, distance: float) -> str:
    """Kurzes Intro vor dem Schuss: ca. 3-4 Sekunden."""
    dist_str = str(int(round(distance)))
    return f"{shooter_name} mit dem Freistoss aus {dist_str} Metern..."


def generate_outcome_text(is_goal: bool, gk_name: str) -> str:
    """Kurzes Outcome direkt beim Kontakt: ca. 2-3 Sekunden."""
    if is_goal:
        return "Und das sitzt! Tor!"
    else:
        return f"Gehalten! {gk_name} ist da!"


def get_audio_duration(mp3_path, ffprobe_cmd: str = "ffprobe") -> float:
    """
    Gibt die Laenge einer MP3-Datei in Sekunden zurueck.
    Nutzt ffprobe (Teil von FFmpeg). Fallback: Schaetzung per Dateisgroesse.
    """
    try:
        out = subprocess.check_output(
            [ffprobe_cmd, "-v", "quiet", "-print_format", "json",
             "-show_streams", str(mp3_path)],
            text=True, stderr=subprocess.DEVNULL, timeout=10
        )
        data = json.loads(out)
        for s in data.get("streams", []):
            if "duration" in s:
                return float(s["duration"])
    except Exception:
        pass
    # Fallback: Dateigroesse -> ca. 128kbps = 16KB/s
    try:
        size = Path(mp3_path).stat().st_size
        return max(1.0, size / 16000.0)
    except Exception:
        return 3.0


def generate_tts(text: str, out_path, voice_id: str = "h3nWLtnyp5JkWNEyr02G", model_id: str = "eleven_multilingual_v2"):
    """
    Ruft ElevenLabs TTS auf und speichert Audio als MP3.
    Returns: Pfad zur MP3 oder None bei Fehler.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from elevenlabs.client import ElevenLabs
    except ImportError:
        print("[TTS] WARN: elevenlabs nicht installiert. pip install elevenlabs", flush=True)
        return None
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        print("[TTS] WARN: ELEVENLABS_API_KEY nicht gesetzt.", flush=True)
        return None
    try:
        client = ElevenLabs(api_key=api_key)
        print(f"[TTS] '{text[:60]}...' -> {out_path.name}", flush=True)
        audio_stream = client.text_to_speech.convert(
            voice_id=voice_id,
            text=text,
            model_id=model_id,
            output_format="mp3_44100_128",
        )
        with open(str(out_path), "wb") as f:
            for chunk in audio_stream:
                if chunk:
                    f.write(chunk)
        print(f"[TTS] Gespeichert: {out_path}", flush=True)
        return str(out_path)
    except Exception as e:
        print(f"[TTS] WARN: Fehler: {e}", flush=True)
        return None