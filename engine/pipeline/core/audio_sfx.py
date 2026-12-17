# engine/pipeline/core/audio_sfx.py
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import struct
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CUSTOM_AUDIO_SLOTS: Tuple[str, ...] = (
    "whistle",
    "kick_power",
    "kick_pass",
    "net_swish",
    "post_hit",
    "crowd_goal",
    "crowd_sigh",
    "crowd_ambient",
    "transition_whoosh",
    "gk_catch",
    "gk_deflect",
)

CUSTOM_AUDIO_EXTENSIONS: Tuple[str, ...] = (".wav", ".mp3")

# Maps internal audio_sfx.json cue_id / asset keys -> user-friendly custom slot base names
CUE_TO_CUSTOM_SLOT: Dict[str, Tuple[str, ...]] = {
    "referee_whistle": ("whistle",),
    "whistle": ("whistle",),
    "kick_power": ("kick_power",),
    "kick_header": ("header_hit", "kick_power"),
    "header_hit": ("header_hit", "kick_power"),
    "kick_pass": ("kick_pass",),
    "kick_chip": ("kick_pass",),
    "net_ripple": ("net_swish",),
    "net_swish": ("net_swish",),
    "post_crossbar_hit": ("post_hit",),
    "post_hit": ("post_hit",),
    "crowd_goal_roar": ("crowd_goal",),
    "goal_roar": ("crowd_goal",),
    "crowd_goal": ("crowd_goal",),
    "crowd_sigh": ("crowd_sigh",),
    "miss_sigh": ("crowd_sigh",),
    "gk_catch": ("gk_catch", "save"),
    "gk_deflect": ("gk_deflect", "save"),
    "save": ("gk_catch", "gk_deflect", "save"),
    "crowd_base": ("crowd_ambient",),
    "crowd_ambient": ("crowd_ambient",),
    "transition_whoosh": ("transition_whoosh",),
    "whoosh": ("transition_whoosh",),
}

_AMBIENT_CONFIG_ALIASES: Dict[str, str] = {
    "crowd_goal_roar": "goal_roar",
    "crowd_sigh": "miss_sigh",
}


def _resolve_project_root(project_root: Optional[Path | str] = None) -> Path:
    if project_root:
        return Path(project_root).resolve()
    return Path(__file__).resolve().parent.parent.parent.parent


def get_custom_audio_dir(
    project_root: Optional[Path | str] = None,
    custom_audio_dir: Optional[Path | str] = None,
) -> Path:
    """Returns the protected custom audio slot directory (`assets/audio/custom/`)."""
    if custom_audio_dir is not None:
        return Path(custom_audio_dir).resolve()
    return (_resolve_project_root(project_root) / "assets" / "audio" / "custom").resolve()


def _is_inside_custom_audio_dir(file_path: Path, project_root: Optional[Path | str] = None) -> bool:
    """Guard helper to ensure synthetic generators can NEVER write into assets/audio/custom/."""
    resolved = file_path.resolve()
    parts_lower = [p.lower() for p in resolved.parts]
    for i in range(len(parts_lower) - 2):
        if parts_lower[i] == "assets" and parts_lower[i + 1] == "audio" and parts_lower[i + 2] == "custom":
            return True
    try:
        custom_dir = get_custom_audio_dir(project_root)
        resolved.relative_to(custom_dir)
        return True
    except Exception:
        return False


def resolve_audio_asset_path(
    cue_name: str,
    default_rel_path: str,
    project_root: Optional[Path | str] = None,
    custom_audio_dir: Optional[Path | str] = None,
) -> Tuple[Path, bool]:
    """
    Resolves an audio cue asset with strict priority for user-supplied custom samples:
      1. Checks `assets/audio/custom/<slot>.wav` and `.mp3` for mapped custom slot names.
      2. Falls back seamlessly to the configured synthetic/default asset path under `project_root`.
    Returns:
      (resolved_absolute_path, is_custom)
    """
    root = _resolve_project_root(project_root)
    custom_dir = get_custom_audio_dir(root, custom_audio_dir=custom_audio_dir)

    if custom_dir.is_dir():
        slot_candidates = CUE_TO_CUSTOM_SLOT.get(str(cue_name).strip().lower(), ())
        for slot in slot_candidates:
            for ext in CUSTOM_AUDIO_EXTENSIONS:
                cand = custom_dir / f"{slot}{ext}"
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand.resolve(), True

    fallback_path = Path(default_rel_path)
    if not fallback_path.is_absolute():
        fallback_path = root / fallback_path
    return fallback_path, False


def load_audio_sfx_config(config_path: Optional[Path | str] = None, project_root: Optional[Path | str] = None) -> Dict[str, Any]:
    """Loads SSOT audio SFX configuration from config/engine/audio_sfx.json."""
    if config_path is None:
        root = _resolve_project_root(project_root)
        config_path = root / "config" / "engine" / "audio_sfx.json"
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio SFX configuration not found: {p}")
    with p.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


# ==============================================================================
# Synthetic SFX Asset Generator (Zero-Dependency Wave Synthesis with DSP Filters)
# ==============================================================================

class OnePoleLP:
    """Zero-dependency 1-pole recursive low-pass filter (6 dB/octave)."""
    def __init__(self, cutoff_hz: float, sample_rate: int = 44100):
        self.alpha = min(1.0, max(0.0001, 2.0 * math.pi * cutoff_hz / sample_rate))
        self.val = 0.0

    def process(self, x: float) -> float:
        self.val += self.alpha * (x - self.val)
        return self.val


class TwoPoleLP:
    """Zero-dependency 2-pole recursive low-pass filter (12 dB/octave)."""
    def __init__(self, cutoff_hz: float, sample_rate: int = 44100):
        self.lp1 = OnePoleLP(cutoff_hz, sample_rate)
        self.lp2 = OnePoleLP(cutoff_hz, sample_rate)

    def process(self, x: float) -> float:
        return self.lp2.process(self.lp1.process(x))


def _generate_pcm_wav(file_path: Path, duration_sec: float, generator_fn, sample_rate: int = 44100) -> Path:
    """Generates a mono 16-bit PCM WAV file using a sample generation callback."""
    if _is_inside_custom_audio_dir(file_path):
        raise PermissionError(
            f"Refusing to overwrite protected custom audio directory: {file_path}"
        )
    file_path.parent.mkdir(parents=True, exist_ok=True)
    num_samples = int(duration_sec * sample_rate)
    raw_samples = []

    for i in range(num_samples):
        t = i / float(sample_rate)
        # generator_fn returns float in [-1.0, 1.0]
        val = generator_fn(t, duration_sec)
        clamped = max(-1.0, min(1.0, val))
        sample_int = int(clamped * 32767.0)
        raw_samples.append(struct.pack("<h", sample_int))

    with wave.open(str(file_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(raw_samples))

    return file_path


def generate_synthetic_sfx_assets(
    project_root: Optional[Path | str] = None,
    force: bool = False,
    sample_rate: int = 44100,
) -> Dict[str, Path]:
    """
    Generates realistic, organic synthetic placeholder SFX WAV files in assets/sfx/
    using clean zero-dependency DSP filters (pink noise, true phase integration,
    Fox-40 whistle acoustics, resonant leather thuds).
    """
    root = _resolve_project_root(project_root)
    sfx_dir = root / "assets" / "sfx"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, Path] = {}

    # 1. referee_whistle.wav: Fox 40 tone (2450Hz + 2680Hz) with smooth 28Hz trill and soft envelope
    p_whistle = sfx_dir / "referee_whistle.wav"
    if force or not p_whistle.is_file():
        lp_w = TwoPoleLP(3200, sample_rate)
        dur_w = 0.32
        def _whistle_gen(t: float, dur: float) -> float:
            if t < 0.025:
                env = 0.5 * (1.0 - math.cos(math.pi * t / 0.025))
            elif t > dur_w - 0.035:
                env = 0.5 * (1.0 + math.cos(math.pi * (t - (dur_w - 0.035)) / 0.035))
            else:
                env = 1.0
            trill = math.sin(2.0 * math.pi * 28.0 * t) * 35.0
            s1 = math.sin(2.0 * math.pi * (2450.0 + trill) * t)
            s2 = math.sin(2.0 * math.pi * (2680.0 + trill) * t)
            air = lp_w.process(random.random() * 2.0 - 1.0) * 0.04
            return (s1 * 0.45 + s2 * 0.45 + air) * env * 0.65
        _generate_pcm_wav(p_whistle, dur_w, _whistle_gen, sample_rate)
    generated["referee_whistle"] = p_whistle

    # 2. kick_power.wav: Deep punchy strike with true phase integration (155Hz -> 46Hz) and soft leather thud
    p_kick_pow = sfx_dir / "kick_power.wav"
    if force or not p_kick_pow.is_file():
        lp_k = TwoPoleLP(750, sample_rate)
        f0, f1, k = 155.0, 46.0, 24.0
        def _kick_pow_gen(t: float, dur: float) -> float:
            phase = 2.0 * math.pi * (f1 * t + (f0 - f1) / k * (1.0 - math.exp(-k * t)))
            sub = math.sin(phase)
            thud = lp_k.process(random.random() * 2.0 - 1.0) * math.exp(-t * 90.0) * 0.35
            env = math.exp(-t * 15.0)
            return (sub * 0.85 + thud) * env
        _generate_pcm_wav(p_kick_pow, 0.26, _kick_pow_gen, sample_rate)
    generated["kick_power"] = p_kick_pow

    # 3. kick_pass.wav: Crisp ground pass contact (210Hz -> 75Hz)
    p_kick_pass = sfx_dir / "kick_pass.wav"
    if force or not p_kick_pass.is_file():
        lp_pass = TwoPoleLP(1100, sample_rate)
        f0, f1, k = 210.0, 75.0, 32.0
        def _kick_pass_gen(t: float, dur: float) -> float:
            phase = 2.0 * math.pi * (f1 * t + (f0 - f1) / k * (1.0 - math.exp(-k * t)))
            sub = math.sin(phase)
            click = lp_pass.process(random.random() * 2.0 - 1.0) * math.exp(-t * 120.0) * 0.30
            env = math.exp(-t * 22.0)
            return (sub * 0.80 + click) * env
        _generate_pcm_wav(p_kick_pass, 0.18, _kick_pass_gen, sample_rate)
    generated["kick_pass"] = p_kick_pass

    # 4. kick_chip.wav: Soft scooping strike (240Hz -> 95Hz)
    p_kick_chip = sfx_dir / "kick_chip.wav"
    if force or not p_kick_chip.is_file():
        f0, f1, k = 240.0, 95.0, 28.0
        def _kick_chip_gen(t: float, dur: float) -> float:
            phase = 2.0 * math.pi * (f1 * t + (f0 - f1) / k * (1.0 - math.exp(-k * t)))
            sub = math.sin(phase)
            attack = min(1.0, t / 0.008)
            env = attack * math.exp(-t * 18.0)
            return sub * env * 0.85
        _generate_pcm_wav(p_kick_chip, 0.20, _kick_chip_gen, sample_rate)
    generated["kick_chip"] = p_kick_chip

    # 5. header_hit.wav: Deep muffled header thud (110Hz -> 50Hz)
    p_header = sfx_dir / "header_hit.wav"
    if force or not p_header.is_file():
        lp_h = TwoPoleLP(450, sample_rate)
        f0, f1, k = 110.0, 50.0, 22.0
        def _header_gen(t: float, dur: float) -> float:
            phase = 2.0 * math.pi * (f1 * t + (f0 - f1) / k * (1.0 - math.exp(-k * t)))
            sub = math.sin(phase)
            thud = lp_h.process(random.random() * 2.0 - 1.0) * math.exp(-t * 60.0) * 0.25
            env = math.exp(-t * 16.0)
            return (sub * 0.75 + thud) * env
        _generate_pcm_wav(p_header, 0.22, _header_gen, sample_rate)
    generated["header_hit"] = p_header

    # 6. tackle_slide.wav: Filtered turf sliding friction swoosh
    p_tackle = sfx_dir / "tackle_slide.wav"
    if force or not p_tackle.is_file():
        lp_t = TwoPoleLP(1100, sample_rate)
        dur_t = 0.45
        def _tackle_gen(t: float, dur: float) -> float:
            env = math.sin(math.pi * (t / dur_t)) ** 1.2 if t < dur_t else 0.0
            noise = lp_t.process(random.random() * 2.0 - 1.0) * 1.6
            rumble = math.sin(2.0 * math.pi * 55.0 * t) * 0.2
            return (noise + rumble) * env * 0.70
        _generate_pcm_wav(p_tackle, dur_t, _tackle_gen, sample_rate)
    generated["tackle_slide"] = p_tackle

    # 7. wall_deflect.wav: Muffled body impact thud
    p_wall = sfx_dir / "wall_deflect.wav"
    if force or not p_wall.is_file():
        lp_wall = TwoPoleLP(400, sample_rate)
        def _wall_gen(t: float, dur: float) -> float:
            env = math.exp(-t * 16.0)
            thud = lp_wall.process(random.random() * 2.0 - 1.0) * 1.5
            sub = math.sin(2.0 * math.pi * 70.0 * t) * 0.6
            return (sub + thud * 0.4) * env * 0.85
        _generate_pcm_wav(p_wall, 0.24, _wall_gen, sample_rate)
    generated["wall_deflect"] = p_wall

    # 8. post_crossbar_hit.wav: Ringing metallic harmonic ping (1280Hz, 2560Hz, 3840Hz)
    p_post = sfx_dir / "post_crossbar_hit.wav"
    if force or not p_post.is_file():
        def _post_gen(t: float, dur: float) -> float:
            m1 = math.sin(2.0 * math.pi * 1280.0 * t) * math.exp(-t * 6.0) * 0.55
            m2 = math.sin(2.0 * math.pi * 2560.0 * t) * math.exp(-t * 9.0) * 0.30
            m3 = math.sin(2.0 * math.pi * 3840.0 * t) * math.exp(-t * 14.0) * 0.15
            return (m1 + m2 + m3) * 0.90
        _generate_pcm_wav(p_post, 0.65, _post_gen, sample_rate)
    generated["post_crossbar_hit"] = p_post

    # 9. gk_catch.wav: Padded latex glove catch slap
    p_catch = sfx_dir / "gk_catch.wav"
    if force or not p_catch.is_file():
        lp_c = TwoPoleLP(650, sample_rate)
        def _catch_gen(t: float, dur: float) -> float:
            slap = lp_c.process(random.random() * 2.0 - 1.0) * math.exp(-t * 80.0) * 0.65
            thud = math.sin(2.0 * math.pi * 95.0 * t) * math.exp(-t * 20.0) * 0.60
            return (slap + thud) * 0.85
        _generate_pcm_wav(p_catch, 0.20, _catch_gen, sample_rate)
    generated["gk_catch"] = p_catch

    # 10. gk_deflect.wav: Sharp glove parry deflection
    p_deflect = sfx_dir / "gk_deflect.wav"
    if force or not p_deflect.is_file():
        lp_d = TwoPoleLP(1100, sample_rate)
        def _deflect_gen(t: float, dur: float) -> float:
            slap = lp_d.process(random.random() * 2.0 - 1.0) * math.exp(-t * 70.0) * 0.70
            body = math.sin(2.0 * math.pi * 135.0 * t) * math.exp(-t * 18.0) * 0.50
            return (slap + body) * 0.85
        _generate_pcm_wav(p_deflect, 0.25, _deflect_gen, sample_rate)
    generated["gk_deflect"] = p_deflect

    # 11. net_ripple.wav: Ball-into-net acoustic model (impact thud + twine rustle)
    p_net = sfx_dir / "net_ripple.wav"
    if force or not p_net.is_file():
        lp_thud = TwoPoleLP(200, sample_rate)
        lp_twine = TwoPoleLP(900, sample_rate)
        def _net_gen(t: float, dur: float) -> float:
            thud = lp_thud.process(random.random() * 2.0 - 1.0) * math.exp(-t * 30.0) * 0.40
            env = math.sin(math.pi * min(1.0, t * 4.0)) * math.exp(-t * 3.2)
            twine = lp_twine.process(random.random() * 2.0 - 1.0) * 1.4 * env
            return (thud + twine) * 0.75
        _generate_pcm_wav(p_net, 0.70, _net_gen, sample_rate)
    generated["net_ripple"] = p_net

    # 12. crowd_ambient.wav: Deep warm stadium murmur loop (3.0s)
    p_ambient = sfx_dir / "crowd_ambient.wav"
    if force or not p_ambient.is_file():
        lp_amb = TwoPoleLP(500, sample_rate)
        dur_a = 3.0
        def _ambient_gen(t: float, dur: float) -> float:
            filtered = lp_amb.process(random.random() * 2.0 - 1.0) * 1.8
            hum = (math.sin(2.0 * math.pi * 110.0 * t) + 0.5 * math.sin(2.0 * math.pi * 165.0 * t)) * 0.05
            swell = 0.88 + 0.12 * math.sin(2.0 * math.pi * 0.33 * t)
            fade = math.sin(math.pi * (t / dur_a)) ** 0.15 if dur_a > 0 else 1.0
            return (filtered + hum) * swell * fade * 0.45
        _generate_pcm_wav(p_ambient, dur_a, _ambient_gen, sample_rate)
    generated["crowd_ambient"] = p_ambient

    # 13. crowd_goal_roar.wav: Swelling stadium cheer / goal roar (4.0s)
    p_roar = sfx_dir / "crowd_goal_roar.wav"
    if force or not p_roar.is_file():
        lp_roar = TwoPoleLP(650, sample_rate)
        dur_r = 4.0
        def _roar_gen(t: float, dur: float) -> float:
            if t < 0.45:
                env = (t / 0.45) ** 1.3
            else:
                env = math.exp(-(t - 0.45) * 0.50)
            roar = lp_roar.process(random.random() * 2.0 - 1.0) * 1.9
            warm = (math.sin(2.0 * math.pi * 130.0 * t) + 0.5 * math.sin(2.0 * math.pi * 195.0 * t)) * 0.06
            return (roar + warm) * env * 0.75
        _generate_pcm_wav(p_roar, dur_r, _roar_gen, sample_rate)
    generated["crowd_goal_roar"] = p_roar

    # 14. crowd_sigh.wav: Collective audience gasp/sigh (2.0s)
    p_sigh = sfx_dir / "crowd_sigh.wav"
    if force or not p_sigh.is_file():
        lp_sigh = TwoPoleLP(400, sample_rate)
        dur_s = 2.0
        def _sigh_gen(t: float, dur: float) -> float:
            env = math.sin(math.pi * min(1.0, t / dur_s)) * math.exp(-t * 0.70)
            sigh = lp_sigh.process(random.random() * 2.0 - 1.0) * 1.7
            tone = math.sin(2.0 * math.pi * (180.0 - 70.0 * (t / dur_s)) * t) * 0.08
            return (sigh + tone) * env * 0.65
        _generate_pcm_wav(p_sigh, dur_s, _sigh_gen, sample_rate)
    generated["crowd_sigh"] = p_sigh

    # 15. commentary_placeholder.wav: Synthetic speech formant voiceover (3.2s)
    p_com = sfx_dir / "commentary_placeholder.wav"
    if force or not p_com.is_file():
        dur_com = 3.2
        lp_c1 = TwoPoleLP(550, sample_rate)
        lp_c2 = TwoPoleLP(1500, sample_rate)
        def _com_gen(t: float, dur: float) -> float:
            syllable = (math.sin(2.0 * math.pi * 3.8 * t) + 1.0) * 0.5
            pitch_f0 = 125.0 + 20.0 * math.sin(2.0 * math.pi * 1.5 * t)
            glottal = math.sin(2.0 * math.pi * pitch_f0 * t) + 0.4 * math.sin(4.0 * math.pi * pitch_f0 * t)
            f1 = lp_c1.process(glottal) * 0.60
            f2 = lp_c2.process(glottal) * 0.35
            env = math.sin(math.pi * min(1.0, t / dur)) ** 0.5 if dur > 0 else 1.0
            return (f1 + f2) * syllable * env * 0.80
        _generate_pcm_wav(p_com, dur_com, _com_gen, sample_rate)
    generated["commentary_placeholder"] = p_com

    return generated


# ==============================================================================
# Timeline Event to Audio Cue Resolver
# ==============================================================================

def synthesize_commentary_voiceover(
    text: str,
    voice_id: str = "commentator_de_male",
    language: str = "de",
    project_root: Optional[Path | str] = None,
    force_fallback: bool = False,
    sample_rate: int = 44100,
) -> Tuple[Path, float]:
    """
    Multi-tier TTS synthesizer with automatic content-hash caching.
    Tier 1: ElevenLabs API (if ELEVENLABS_API_KEY is configured)
    Tier 2: Local OS TTS (edge-tts / pyttsx3 if installed)
    Tier 3: DSP-filtered Formant Speech Synthesizer (offline zero-dependency)

    Returns:
        (audio_file_path, duration_seconds)
    """
    root = _resolve_project_root(project_root)
    cache_dir = root / "assets" / "sfx" / "commentary_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    text_clean = text.strip()
    h = hashlib.sha256(f"{voice_id}_{language}_{text_clean}".encode("utf-8")).hexdigest()[:16]
    wav_cache_path = cache_dir / f"com_{h}.wav"
    mp3_cache_path = cache_dir / f"com_{h}.mp3"

    # Check cache
    if not force_fallback:
        if mp3_cache_path.is_file() and mp3_cache_path.stat().st_size > 100:
            try:
                from pipeline.audio_helpers import get_audio_duration
                dur = get_audio_duration(mp3_cache_path)
                return mp3_cache_path, dur
            except Exception:
                pass
        if wav_cache_path.is_file() and wav_cache_path.stat().st_size > 100:
            try:
                with wave.open(str(wav_cache_path), "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    dur = round(frames / float(rate), 3)
                    return wav_cache_path, dur
            except Exception:
                pass

    # Tier 1: Real ElevenLabs TTS via commentary_director SSOT (eleven_v4_turbo + DEFAULT_VOICE_ID)
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    tts_provider = os.environ.get("OVERTURBO_TTS_PROVIDER", "elevenlabs").strip().lower()
    if api_key and tts_provider != "none" and not force_fallback:
        try:
            from pipeline.core.commentary_director import (
                DEFAULT_VOICE_ID,
                _probe_audio_duration_sec,
                synthesize_commentary_beat,
            )
            eff_voice = voice_id if (voice_id and not voice_id.startswith("commentator_de_")) else DEFAULT_VOICE_ID
            res_path, _model_id, _hit = synthesize_commentary_beat(
                raw_text=text_clean,
                voice_id=eff_voice,
                project_root=root,
                provider="elevenlabs",
            )
            if res_path and Path(res_path).is_file():
                res_dur = float(_probe_audio_duration_sec(Path(res_path)) or 0.0)
                if res_dur > 0.05:
                    return Path(res_path), res_dur
        except Exception as e:
            print(f"[TTS] ElevenLabs unavailable, skipping commentary (no placeholder fallback): {e}", flush=True)

    # No silent placeholder / robotic formant fallback!
    print("[TTS] Skipped commentary voiceover (no live ElevenLabs TTS available).", flush=True)
    return None, 0.0


def generate_commentary_script(
    timeline: Dict[str, Any],
    playbook_data: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Generates a context-sensitive TV commentary script based on match events,
    involved players, and action outcomes (goal, save, woodwork, panenka, layoff, tackle).
    """
    root = _resolve_project_root(project_root)
    if config is None:
        config = load_audio_sfx_config(project_root=root)

    com_cfg = config.get("commentary", {})
    templates = com_cfg.get("templates", {})

    if playbook_data is None:
        playbook_data = timeline.get("playbook") or timeline.get("render", {}).get("playbook")

    # Detect Playbook Type
    pb_type = str(
        timeline.get("render", {}).get("playbook_type")
        or timeline.get("playbook_type")
        or (playbook_data.get("playbook_type") if playbook_data else "")
        or "open_play"
    ).lower()

    # Detect Players
    entities = timeline.get("entities", [])
    shooter_id = "Stürmer"
    passer_id = "Mitspieler"
    gk_id = "Torwart"

    display_overrides = (
        (playbook_data.get("player_display_overrides") if isinstance(playbook_data, dict) else None)
        or (timeline.get("render") or {}).get("player_display_overrides")
        or (timeline.get("playbook") or {}).get("player_display_overrides")
    )
    from pipeline.core.live_ingest_helpers import normalize_display_overrides
    _norm_ov = normalize_display_overrides(display_overrides)

    def _fmt_commentary_player(raw_pid: str) -> str:
        key = str(raw_pid or "").strip().lower()
        if key.startswith("player_"):
            key = key[len("player_"):]
        if key in _norm_ov and _norm_ov[key].get("name"):
            return str(_norm_ov[key]["name"]).strip()
        return str(raw_pid).replace("_", " ").title()

    for ent in entities:
        role = str(ent.get("role", "")).lower()
        eid = str(ent.get("entity_id", "")).lower()
        pid = ent.get("player_id") or ""
        if pid and pid != "none":
            clean_name = _fmt_commentary_player(pid)
            if any(k in eid or k in role for k in ["shooter", "striker", "kicker"]):
                shooter_id = clean_name
            elif any(k in eid or k in role for k in ["passer", "short_receiver"]):
                passer_id = clean_name
                if "short_receiver" in eid and any("powershot" in str(a.get("action_id", "")).lower() for a in ent.get("actions", [])):
                    for k_ent in entities:
                        if "kicker" in str(k_ent.get("entity_id", "")).lower() and k_ent.get("player_id"):
                            passer_id = _fmt_commentary_player(str(k_ent["player_id"]))
                    shooter_id = clean_name
            elif any(k in eid or k in role for k in ["gk", "keeper", "torwart"]):
                gk_id = clean_name

    # Paket J2 + SSOT: Torschütze & Vorlagengeber strikt aus goal_event / steps ableiten
    # (niemals stale cast["striker"] / receiver_id über echte goal_event/steps drüberbügeln!).
    def _norm_pid(val: Any) -> str:
        s = str(val or "").strip().lower()
        return s[len("player_"):] if s.startswith("player_") else s

    ge_src = timeline.get("goal_event") or (timeline.get("render") or {}).get("goal_event") or {}
    pb_dict_src = playbook_data if isinstance(playbook_data, dict) else (timeline.get("playbook") if isinstance(timeline.get("playbook"), dict) else {})
    steps_list = timeline.get("steps") or pb_dict_src.get("steps") or []

    finish_step_actor = None
    for st in steps_list:
        if isinstance(st, dict) and str(st.get("step_type", "")).lower() in ("finish", "lob_finish") and st.get("actor"):
            finish_step_actor = _norm_pid(st.get("actor"))

    shooter_raw_pid = _norm_pid(
        ge_src.get("scoring_player")
        or ge_src.get("scorer_id")
        or finish_step_actor
    )
    if shooter_raw_pid:
        shooter_id = _fmt_commentary_player(shooter_raw_pid)
    else:
        cast = pb_dict_src.get("cast", {}) if isinstance(pb_dict_src, dict) else {}
        if isinstance(cast, dict):
            if cast.get("shooter"):
                shooter_raw_pid = _norm_pid(cast["shooter"])
                shooter_id = _fmt_commentary_player(str(cast["shooter"]))
            if cast.get("striker"):
                shooter_raw_pid = _norm_pid(cast["striker"])
                shooter_id = _fmt_commentary_player(str(cast["striker"]))

    cast = pb_dict_src.get("cast", {}) if isinstance(pb_dict_src, dict) else {}
    if isinstance(cast, dict):
        if not steps_list:
            if cast.get("kicker"):
                passer_id = _fmt_commentary_player(str(cast["kicker"]))
            if cast.get("passer"):
                passer_id = _fmt_commentary_player(str(cast["passer"]))
        if cast.get("gk"):
            gk_id = _fmt_commentary_player(str(cast["gk"]))

    has_real_passer = False
    if pb_type in ("open_play", "finesse_shot"):
        if steps_list:
            # Suche echten Pass-/Flanken-/Carry-Schritt eines ANDEREN Angreifers vor dem Abschluss
            real_pass_actor = None
            for st in steps_list:
                if not isinstance(st, dict):
                    continue
                st_type = str(st.get("step_type", "")).lower()
                st_act = _norm_pid(st.get("actor"))
                st_role = str(st.get("team_role") or "attack").lower()
                if st_type in ("pass", "flank", "cross", "carry") and st_act and st_act != shooter_raw_pid and st_role != "defense":
                    real_pass_actor = st_act
                elif st_type in ("finish", "lob_finish") and st.get("outcome") in ("gk_block", "miss_post", "rebound") and st_act and st_act != shooter_raw_pid:
                    real_pass_actor = st_act
            if real_pass_actor:
                passer_id = _fmt_commentary_player(real_pass_actor)
                has_real_passer = True
            else:
                has_real_passer = False
        else:
            p_setup = str((playbook_data or {}).get("passer_setup", "")).lower() if isinstance(playbook_data, dict) else ""
            raw_cast_passer = _norm_pid((playbook_data.get("cast") or {}).get("passer")) if isinstance(playbook_data, dict) else ""
            has_pass_entity = any(
                not e.get("is_ambient")
                and _norm_pid(e.get("player_id")) not in ("", "none", shooter_raw_pid)
                and any(any(k in str(a.get("action_id", "")).lower() for k in ("pass", "chip", "cross")) for a in e.get("actions", []))
                for e in entities
            )
            if p_setup in ("solo_dribble", "none"):
                has_real_passer = False
            elif has_pass_entity:
                has_real_passer = True
            elif raw_cast_passer and raw_cast_passer != shooter_raw_pid and p_setup not in ("", "solo_dribble", "none"):
                has_real_passer = True
            else:
                has_real_passer = False
    else:
        has_real_passer = bool(passer_id and passer_id not in ("Mitspieler", "None", shooter_id))

    if not passer_id or passer_id in ("Mitspieler", "None") or passer_id == shooter_id:
        has_real_passer = False

    # Detect Outcome
    goal_event = timeline.get("goal_event", {})
    is_goal = bool(goal_event.get("is_goal", False))
    target_slot = str(goal_event.get("target", "")).lower()
    is_woodwork = any(k in target_slot for k in ["post", "crossbar", "woodwork", "latte", "pfosten"])

    # Detect Special Styles
    all_actions = []
    for ent in entities:
        for act in ent.get("actions", []):
            all_actions.append(str(act.get("action_id", "")).lower())

    is_panenka = (
        "panenka" in str(timeline).lower()
        or (playbook_data and (
            playbook_data.get("shot_style") == "panenka"
            or playbook_data.get("ball_trajectory") == "panenka"
        ))
    )
    is_layoff = (
        "layoff" in str(timeline).lower()
        or (playbook_data and playbook_data.get("delivery_type") == "layoff")
    )
    is_short_corner = (
        any("short_receiver" in str(e.get("entity_id", "")) for e in entities)
        or (playbook_data and playbook_data.get("delivery_type") == "short")
    )
    if is_short_corner and playbook_data:
        cast = playbook_data.get("cast", {})
        if isinstance(cast, dict):
            srec_val = cast.get("short_receiver") or playbook_data.get("short_receiver")
            sv_val = str(playbook_data.get("short_variant", playbook_data.get("short_action", ""))).lower()
            if "cut_inside" in sv_val and srec_val:
                shooter_id = str(srec_val).replace("_", " ").title()
            elif ("edge" in sv_val or "layoff" in sv_val) and srec_val:
                passer_id = str(srec_val).replace("_", " ").title()
    is_through_ball = (
        "through_ball" in str(timeline).lower()
        or (playbook_data and "through_ball" in str(playbook_data).lower())
    )
    is_square_pass = (
        "square_pass" in str(timeline).lower()
        or (playbook_data and "square_pass" in str(playbook_data).lower())
    )
    is_cutback = (
        "cutback" in str(timeline).lower()
        or (playbook_data and "cutback" in str(playbook_data).lower())
    )
    is_chip_rush = (
        ("rush_out" in str(timeline).lower() or any("gk_rush" in e for e in entities) or (playbook_data and str(playbook_data.get("gk_behavior")) == "rush_out"))
        and any(k in str(timeline).lower() or (playbook_data and k in str(playbook_data).lower()) for k in ["chip", "lob"])
    )
    is_corner_claim = (
        pb_type == "corner" and (
            "claim_cross" in str(timeline).lower()
            or any("gk_claim_cross" in e for e in entities)
            or (playbook_data and str(playbook_data.get("gk_behavior")) == "claim_cross")
        )
    )
    steps_list = timeline.get("steps") or (playbook_data.get("steps") if playbook_data else []) or []
    has_step_rebound = any(
        isinstance(s, dict) and (
            s.get("step_type") == "rebound"
            or s.get("shot_modifier") == "rebound"
            or (s.get("rebound_pos") is not None)
            or (s.get("finish_type") == "tap_in" and any(isinstance(prev, dict) and prev.get("outcome") in ("gk_block", "miss_post", "rebound") for prev in steps_list))
        )
        for s in steps_list
    )
    is_rebound = (
        has_step_rebound
        or bool(timeline.get("is_rebound"))
        or bool(timeline.get("goal_event", {}).get("is_rebound"))
        or (bool(timeline.get("rebound_anchor")) and bool(timeline.get("has_followup")))
        or (playbook_data and (
            playbook_data.get("shot_modifier") == "rebound"
            or playbook_data.get("outcome") == "rebound"
            or (playbook_data.get("rebound_pos") is not None)
            or (bool(playbook_data.get("has_followup")) and bool(playbook_data.get("rebound_anchor")))
        ))
    )
    has_step_deflected = any(
        isinstance(s, dict) and (
            s.get("shot_modifier") == "deflected"
            or s.get("outcome") == "defender_block"
            or s.get("defender_behavior") == "defender_block"
        )
        for s in steps_list
    )
    is_deflected = (
        has_step_deflected
        or (timeline.get("goal_event", {}).get("shot_modifier") == "deflected")
        or bool(timeline.get("is_deflected"))
        or (playbook_data and (
            playbook_data.get("shot_modifier") == "deflected"
            or playbook_data.get("outcome") == "defender_block"
            or playbook_data.get("defender_behavior") == "defender_block"
        ))
    )
    is_tackle = any("slide_tackle" in a for a in all_actions)

    # Select Template
    type_templates = templates.get(pb_type, templates.get("open_play", {}))
    chosen_key = "goal" if is_goal else "save"

    if pb_type == "penalty":
        if is_panenka:
            chosen_key = "panenka_goal" if is_goal else "panenka_save"
        elif is_woodwork:
            chosen_key = "woodwork"
        elif is_goal:
            chosen_key = "goal"
        else:
            chosen_key = "save"

    elif pb_type == "freekick":
        if is_layoff:
            chosen_key = "layoff_goal" if is_goal else "layoff_save"
        elif is_goal:
            chosen_key = "direct_goal"
        else:
            chosen_key = "direct_save"

    elif pb_type == "corner":
        if is_corner_claim:
            chosen_key = "corner_underrun_goal" if is_goal else "corner_claim_save"
        elif is_short_corner:
            sv = ""
            if playbook_data:
                sv = str(playbook_data.get("short_variant", playbook_data.get("short_action", ""))).lower()
            if not sv:
                tl_str = str(timeline).lower()
                sv = "cut_inside" if "cut_inside" in tl_str else ("edge_layoff" if ("layoff" in tl_str or "edge" in tl_str) else "short_cross")
            
            if "edge" in sv or "layoff" in sv:
                chosen_key = "short_edge_layoff_goal" if is_goal else "short_edge_layoff_save"
            elif "cut_inside" in sv:
                chosen_key = "short_cut_inside_goal" if is_goal else "short_cut_inside_save"
            else:
                chosen_key = "short_goal" if is_goal else "short_save"
        elif is_goal:
            chosen_key = "cross_goal"
        else:
            chosen_key = "cross_save"

    else:  # open_play
        if is_deflected and is_goal:
            chosen_key = "deflected_goal"
        elif is_rebound and is_goal:
            chosen_key = "rebound_goal" if has_real_passer else "solo_rebound_goal"
        elif is_tackle and not is_goal:
            chosen_key = "tackle"
        elif is_chip_rush:
            chosen_key = "chip_rush_goal" if is_goal else "save"
        elif is_square_pass and has_real_passer:
            chosen_key = "square_pass_goal" if is_goal else "save"
        elif is_cutback and has_real_passer:
            chosen_key = "cutback_goal" if is_goal else "save"
        elif is_through_ball and has_real_passer:
            chosen_key = "through_ball_goal" if is_goal else "through_ball_save"
        elif is_goal:
            chosen_key = "goal" if has_real_passer else "solo_goal"
        else:
            chosen_key = "save"

    template_str = type_templates.get(chosen_key) or type_templates.get("solo_goal" if (is_goal and not has_real_passer) else ("goal" if is_goal else "save")) or "{shooter} zieht ab!"
    if is_goal and not has_real_passer and "{passer}" in template_str:
        template_str = type_templates.get("solo_goal") or "{shooter} kommt im Strafraum zum Abschluss... und TOR!"
    script_text = template_str.format(shooter=shooter_id, passer=passer_id, goalkeeper=gk_id)

    # Integrate commentary_note & commentary_energy into prompt + cache key
    pb_meta = timeline.get("playbook") if isinstance(timeline.get("playbook"), dict) else {}
    render_meta = timeline.get("render") if isinstance(timeline.get("render"), dict) else {}
    mc_meta = render_meta.get("match_context") or timeline.get("match_context") or pb_meta.get("match_context") or {}
    ge_meta = timeline.get("goal_event") or render_meta.get("goal_event") or {}
    commentary_note = str(
        (mc_meta.get("commentary_note") if isinstance(mc_meta, dict) else None)
        or pb_meta.get("commentary_note")
        or (ge_meta.get("commentary_note") if isinstance(ge_meta, dict) else None)
        or ""
    ).strip()
    commentary_energy = str(
        (mc_meta.get("commentary_energy") if isinstance(mc_meta, dict) else None)
        or pb_meta.get("commentary_energy")
        or (ge_meta.get("commentary_energy") if isinstance(ge_meta, dict) else None)
        or "auto"
    ).strip().lower()
    if commentary_note:
        note_clean = commentary_note.rstrip(".!?") + "!"
        script_text = f"{note_clean} {script_text}"

    vol = float(com_cfg.get("volume", 0.85))
    voice_id = com_cfg.get("voice_id", "commentator_de_male")
    effective_voice_key = f"{voice_id}_{commentary_energy}" if commentary_energy not in ("", "auto") else voice_id

    # Multi-Tier TTS Synthesis & Caching
    cached_path, dur_syn = synthesize_commentary_voiceover(
        script_text,
        voice_id=effective_voice_key,
        language="de",
        project_root=root,
    )
    if cached_path is None or dur_syn <= 0.0:
        return None
    dur_est = dur_syn
    # Align commentary start with t_goal / t_shot so "TOR!" lands on the goal, not 1.5s early
    t_goal_ev = float((ge_meta.get("t_goal") if isinstance(ge_meta, dict) else 0.0) or 0.0)
    t_shot_ev = float((ge_meta.get("t_shot") if isinstance(ge_meta, dict) else 0.0) or 0.0)
    total_dur_tl = float(timeline.get("duration_sec") or render_meta.get("duration_sec") or 0.0)
    if t_goal_ev > 0.0 and dur_est > 0.0:
        t_start = round(max(0.20, t_goal_ev - dur_est * 0.80), 3)
        if t_shot_ev > 0.0:
            t_start = round(min(t_start, max(0.20, t_shot_ev)), 3)
        if total_dur_tl > dur_est + 0.15:
            t_start = round(min(t_start, total_dur_tl - dur_est - 0.10), 3)
    else:
        t_start = 0.20
    abs_src = cached_path
    try:
        rel_src = str(cached_path.relative_to(root)).replace("\\", "/")
    except Exception:
        rel_src = str(cached_path).replace("\\", "/")

    return {
        "cue_id": "commentary_track",
        "text": script_text,
        "template_key": chosen_key,
        "t_start": t_start,
        "duration_sec": round(dur_est, 2),
        "volume": vol,
        "src": str(abs_src).replace("\\", "/"),
        "rel_path": rel_src,
        "description": f"TV commentary: {script_text[:40]}...",
    }


def extract_audio_cues_from_timeline(
    timeline: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
    custom_audio_dir: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """
    Extracts frame-accurate audio cues from any generated timeline (open_play, freekick, penalty, corner).
    Returns a chronologically sorted list of audio cues with millisecond timestamps and SSOT parameters.
    """
    root = _resolve_project_root(project_root)
    if config is None:
        config = load_audio_sfx_config(project_root=root)

    if not config.get("enabled", True):
        return []

    cues_cfg = config.get("cues", {})
    ambient_cfg = config.get("ambient", {})

    total_duration_sec = float(timeline.get("duration_sec", 4.0))
    goal_event = timeline.get("goal_event", {})
    is_goal = bool(goal_event.get("is_goal", False))
    t_goal = goal_event.get("t_goal")
    target_slot = goal_event.get("target", "")

    # Check for woodwork
    is_woodwork = any(k in str(target_slot).lower() for k in ["post", "crossbar", "woodwork", "latte", "pfosten"])

    # Collect candidate cue events: list of (t_sec, cue_id, detail_label)
    raw_events: List[Tuple[float, str, str]] = []

    entities = timeline.get("entities", [])
    props = timeline.get("props", [])
    timeline_id = str(timeline.get("timeline_id", "")).lower()

    # 1. Stamped Entity Action Times
    # In OverTurbo, each entity's actions execute sequentially. We compute each action's t_start and t_end.
    fps = 30.0
    kicking_cues_present = False

    for ent in entities:
        ent_role = str(ent.get("role", "")).lower()
        ent_id = str(ent.get("entity_id", "")).lower()
        player_id = str(ent.get("player_id", "")).lower()
        is_gk_ent = (
            "gk" in ent_role
            or "keeper" in ent_role
            or "gk" in ent_id
            or "keeper" in ent_id
            or player_id in ("bredlow", "hein", "schlager", "kolke", "nuebel", "seimen", "drljaca", "funk", "hoecker", "smarkalev")
        )

        t_cursor = float(ent.get("t_start", 0.0))
        for act in ent.get("actions", []):
            dur = float(act.get("duration_sec", 0.0))
            act_t_start = t_cursor
            act_t_end = t_cursor + dur
            t_cursor += dur

            aid = str(act.get("action_id", "")).lower()
            events = act.get("events", [])
            cfg = act.get("action_cfg", {})
            if not cfg:
                try:
                    from .common import resolve_action_path, load_json
                    act_path = resolve_action_path(root / "config" / "actions", aid)
                    if act_path.exists():
                        cfg = load_json(act_path)
                except Exception:
                    cfg = {}

            trim_start = cfg.get("timing", {}).get("frame_start")
            if trim_start is None:
                try:
                    from .action_library import get_action_render_trim
                    trim_start = get_action_render_trim(aid, project_root=root)[0]
                except Exception:
                    trim_start = 1
            trim_start = int(trim_start)

            if act.get("start_frame") is not None:
                # Respektiere den physischen Action-Trim (analog zu player_segments.py:
                # start_number = max(f_start, first_frame)), damit getrimmte Actions wie
                # pass_r (frame_start=8) keinen +(trim_start - 1)/fps Audio-Versatz erzeugen.
                f_start = max(int(act["start_frame"]), trim_start)
            else:
                f_start = trim_start

            # Kick / pass / strike contact events
            contact_f = None
            for ev in events:
                if ev.get("event_id") == "kick_contact":
                    contact_f = int(ev.get("frame", f_start))
                    break

            if contact_f is None and any(k in aid for k in ["powershot", "pass", "chip", "header", "free_kick", "penalty"]):
                contact_f = int(cfg.get("timing", {}).get("contact_frame", 13))

            if contact_f is not None:
                t_contact = act_t_start + max(0, contact_f - f_start) / fps
                # Classify kick type
                if any(k in aid for k in ["chip", "lob"]):
                    cue_type = "kick_chip"
                elif any(k in aid for k in ["pass", "receive"]):
                    cue_type = "kick_pass"
                elif "header" in aid:
                    cue_type = "kick_header"
                else:
                    cue_type = "kick_power"
                raw_events.append((round(t_contact, 3), cue_type, f"{aid} contact"))
                kicking_cues_present = True

            # Slide Tackle
            if "slide_tackle" in aid:
                # Contact frame is frame 18 (0.60s offset)
                t_tackle_contact = act_t_start + max(0, 18 - f_start) / fps
                raw_events.append((round(t_tackle_contact, 3), "tackle_slide", "slide tackle clash"))

            # Goalkeeper saves / deflections (only if not a pure post impact)
            if is_gk_ent and (not is_goal or timeline.get("goal_event", {}).get("is_rebound")):
                t_post_ev = timeline.get("metadata", {}).get("t_post") or timeline.get("goal_event", {}).get("t_post")
                if t_post_ev is None and any(k in aid for k in ["gk_block", "gk_jump", "gk_catch", "gk_falling", "gk_grab"]):
                    contact_f = int(cfg.get("timing", {}).get("contact_frame", 34))
                    t_gk_contact = act_t_start + max(0, contact_f - f_start) / fps
                    cue_name = "gk_glove_catch" if "catch" in aid else "gk_deflect"
                    raw_events.append((round(t_gk_contact, 3), cue_name, f"goalkeeper {cue_name}"))

    # 2. Fallback to Ball Trajectory Timings (if action events were not stamped or present)
    for p in props:
        if "ball" in str(p.get("prop_id", "")).lower():
            modes = p.get("mode_timeline", [])
            for idx, m in enumerate(modes):
                m_t_start = float(m.get("t_start", 0.0))
                m_t_end = float(m.get("t_end", 0.0))
                # If no kick contact was found from entity actions, detect flight/roll start
                if not kicking_cues_present and idx > 0 and m_t_start > 0.05:
                    raw_events.append((round(m_t_start, 3), "kick_power", "ball flight / strike start"))

    # 3. Referee Whistle (Standards: Freekick, Penalty, Corner)
    is_deadball = any(k in timeline_id for k in ["freekick", "penalty", "corner", "fk", "pen"])
    if not is_deadball:
        # Check entities for deadball actions
        for ent in entities:
            for act in ent.get("actions", []):
                aid = str(act.get("action_id", "")).lower()
                if "free_kick" in aid or "penalty" in aid:
                    is_deadball = True
                    break

    if is_deadball:
        # Find start of movement before kicking
        t_whistle_ref = 0.5
        for ent in entities:
            eid = str(ent.get("entity_id", "")).lower()
            erole = str(ent.get("role", "")).lower()
            if any(k in eid or k in erole for k in ["shooter", "kicker", "passer"]):
                t_cur = float(ent.get("t_start", 0.0))
                for act in ent.get("actions", []):
                    aid = str(act.get("action_id", "")).lower()
                    dur = float(act.get("duration_sec", 0.0))
                    if not any(k in aid for k in ["idle", "freeze", "preview"]):
                        t_whistle_ref = t_cur
                        break
                    t_cur += dur
                break

        whistle_offset = cues_cfg.get("referee_whistle", {}).get("offset_ms", -350) / 1000.0
        t_whistle = max(0.0, t_whistle_ref + whistle_offset)
        raw_events.append((round(t_whistle, 3), "referee_whistle", "referee whistle"))

    # 4. Wall Impact / Deflection (t_wall / t_deflect) & GK Parry (t_parry)
    t_parry_ev = (timeline.get("metadata") or {}).get("t_parry")
    if t_parry_ev is not None:
        raw_events.append((round(float(t_parry_ev), 3), "gk_deflect", "gk parry deflect"))

    wall_impact_t = (
        timeline.get("metadata", {}).get("t_wall")
        or timeline.get("metadata", {}).get("t_deflect")
        or timeline.get("goal_event", {}).get("t_deflect")
        or timeline.get("shot_context", {}).get("t_wall")
    )
    if wall_impact_t:
        raw_events.append((round(float(wall_impact_t), 3), "wall_hit", "wall block deflection"))

    # Check for Woodwork (Post / Crossbar) - triggers both on direct woodwork misses and on rebound post goals
    t_post_t = timeline.get("metadata", {}).get("t_post") or timeline.get("goal_event", {}).get("t_post")
    if t_post_t is not None:
        raw_events.append((round(float(t_post_t), 3), "post_crossbar_hit", "woodwork ping"))
    elif not is_goal and is_woodwork:
        t_miss_ref = total_duration_sec * 0.6 if t_goal is None else float(t_goal)
        raw_events.append((round(t_miss_ref, 3), "post_crossbar_hit", "woodwork ping"))

    # 5. Outcome (Goal vs Miss)
    if is_goal and t_goal is not None:
        t_g = float(t_goal)
        raw_events.append((round(t_g, 3), "net_ripple", "net impact"))
        roar_delay = ambient_cfg.get("goal_roar", {}).get("delay_after_goal_ms", 50) / 1000.0
        raw_events.append((round(t_g + roar_delay, 3), "crowd_goal_roar", "stadium goal roar"))
    elif not is_goal:
        t_miss_ref = total_duration_sec * 0.6 if t_goal is None else float(t_goal)
        sigh_delay = ambient_cfg.get("miss_sigh", {}).get("delay_after_miss_ms", 100) / 1000.0
        raw_events.append((round(t_miss_ref + sigh_delay, 3), "crowd_sigh", "stadium miss sigh"))

    # 6. Ambient Base Track (crowd_base)
    raw_events.append((0.0, "crowd_base", "stadium crowd ambient"))

    # 7. Commentary Track (Context-Sensitive D2 Voiceover)
    audio_settings = timeline.get("audio_settings") or timeline.get("audio") or {}
    com_enabled = (
        bool(audio_settings.get("commentary_enabled", False))
        or bool(timeline.get("commentary_enabled", False))
        or bool(config.get("commentary", {}).get("enabled", False))
        or ("commentary" in timeline and isinstance(timeline["commentary"], dict))
    )

    if com_enabled:
        if "commentary" not in timeline or not isinstance(timeline["commentary"], dict):
            generated_com = generate_commentary_script(timeline, config=config, project_root=root)
            if isinstance(generated_com, dict):
                timeline["commentary"] = generated_com
        com = timeline.get("commentary")
        c_src = str((com or {}).get("src") or "").strip()
        if isinstance(com, dict) and c_src and not c_src.replace("\\", "/").endswith("commentary_placeholder.wav"):
            c_t = float(com.get("t_start", 0.20))
            c_dur = float(com.get("duration_sec", 3.2))
            c_vol = float(audio_settings.get("commentary_volume", com.get("volume", 0.85)))
            com["src"] = c_src.replace("\\", "/")
            com["volume"] = c_vol
            com["duration_sec"] = c_dur
            raw_events.append((round(c_t, 3), "commentary_track", com.get("text", "voiceover commentary")))

    # Sort events chronologically
    sorted_events = sorted(raw_events, key=lambda x: x[0])

    # De-duplicate events occurring at almost identical timestamps (< 30ms apart for same cue)
    filtered_events: List[Tuple[float, str, str]] = []
    for t_val, cue_name, desc in sorted_events:
        is_dup = False
        for f_t, f_cue, _ in filtered_events:
            if f_cue == cue_name and abs(f_t - t_val) < 0.030:
                is_dup = True
                break
        if not is_dup:
            filtered_events.append((t_val, cue_name, desc))

    # Build final audio cue structures (Custom Audio Slot Priority -> Synthetic Fallback)
    cues_output: List[Dict[str, Any]] = []

    for t_val, cue_name, desc in filtered_events:
        if cue_name == "commentary_track" and isinstance(timeline.get("commentary"), dict):
            com_d = timeline["commentary"]
            raw_src = str(com_d.get("src") or "").strip()
            if not raw_src or raw_src.replace("\\", "/").endswith("commentary_placeholder.wav"):
                continue
            abs_asset = Path(raw_src)
            rel_path_str = str(com_d.get("rel_path") or abs_asset).replace("\\", "/")
            vol = float(com_d.get("volume", 0.85))
            cues_output.append({
                "cue_id": cue_name,
                "src": str(abs_asset).replace("\\", "/"),
                "rel_path": rel_path_str,
                "t_start": round(t_val, 3),
                "timestamp_ms": int(round(t_val * 1000)),
                "duration_sec": float(com_d.get("duration_sec", 3.2)),
                "volume": vol,
                "is_custom": False,
                "loop": False,
                "description": desc,
            })
            continue

        alias_key = _AMBIENT_CONFIG_ALIASES.get(cue_name, "")
        cfg_entry = (
            cues_cfg.get(cue_name)
            or ambient_cfg.get(cue_name)
            or (ambient_cfg.get(alias_key) if alias_key else None)
            or {}
        )
        asset_rel = cfg_entry.get("asset", f"assets/sfx/{cue_name}.wav")
        abs_asset, is_custom = resolve_audio_asset_path(
            cue_name=cue_name,
            default_rel_path=asset_rel,
            project_root=root,
            custom_audio_dir=custom_audio_dir,
        )
        try:
            rel_resolved = str(abs_asset.relative_to(root)).replace("\\", "/")
        except Exception:
            rel_resolved = str(abs_asset).replace("\\", "/") if is_custom else asset_rel.replace("\\", "/")
        vol = float(cfg_entry.get("volume", 0.8))
        is_loop = bool(cfg_entry.get("loop", cue_name in ("crowd_base", "crowd_ambient")))

        cues_output.append({
            "cue_id": cue_name,
            "src": str(abs_asset).replace("\\", "/"),
            "rel_path": rel_resolved,
            "t_start": round(t_val, 3),
            "timestamp_ms": int(round(t_val * 1000)),
            "volume": vol,
            "is_custom": is_custom,
            "loop": is_loop,
            "description": desc,
        })

    return cues_output


# ==============================================================================
# FFmpeg Audio Filtergraph Builder
# ==============================================================================

def build_ffmpeg_audio_filtergraph(
    audio_cues: List[Dict[str, Any]],
    total_duration_sec: float,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], str]:
    """
    Constructs FFmpeg CLI input arguments and the filter_complex graph string.
    Applies:
      - adelay for millisecond-precision cue timing
      - volume adjustments per SSOT cue volume
      - amix for seamless multi-layer mixing
      - afade for smooth ambient in/out transitions
    Returns:
      (ffmpeg_input_args, filter_complex_str)
    """
    if not audio_cues:
        return [], ""

    input_args: List[str] = []
    filter_parts: List[str] = []
    mix_labels: List[str] = []

    for idx, cue in enumerate(audio_cues):
        src_path = cue.get("src", "")
        t_start = float(cue.get("t_start", 0.0))
        vol = float(cue.get("volume", 1.0))
        cue_id = cue.get("cue_id", "")
        delay_ms = int(round(t_start * 1000))

        # Add input argument
        input_args.extend(["-i", src_path])

        label = f"[_a{idx}]"
        filters: List[str] = [
            "aresample=44100",
            "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo",
        ]

        # 1. Timing delay
        if delay_ms > 0:
            filters.append(f"adelay={delay_ms}|{delay_ms}")
        else:
            filters.append("anull")

        # 2. Volume control
        if abs(vol - 1.0) > 0.01:
            filters.append(f"volume={vol:.2f}")

        # 3. Fade and Ducking for ambient tracks
        is_ambient = ("ambient" in cue_id or cue_id in ("crowd_base", "crowd_goal_roar", "crowd_sigh"))
        if is_ambient:
            fade_in = 0.3
            fade_out = 0.8
            start_fade_out = max(0.0, total_duration_sec - fade_out)
            filters.append(f"afade=t=in:ss=0:d={fade_in:.2f}")
            filters.append(f"afade=t=out:st={start_fade_out:.2f}:d={fade_out:.2f}")

            # Ducking: When commentary track is active, attenuate ambient by -8 dB (gain 0.398) with 150ms attack / 400ms release
            com_cue = next((c for c in audio_cues if c.get("cue_id") == "commentary_track"), None)
            if com_cue:
                c_t0 = float(com_cue.get("t_start", 0.0))
                c_dur = float(com_cue.get("duration_sec", 3.2))
                c_t1 = c_t0 + c_dur
                att_s = 0.15
                rel_s = 0.40
                duck_gain = 0.398  # -8 dB
                t0_att = c_t0 + att_s
                t1_rel = c_t1 + rel_s
                duck_expr = (
                    f"volume='if(lt(t,{c_t0:.2f}),1,"
                    f"if(lt(t,{t0_att:.2f}),1-(1-{duck_gain:.3f})*(t-{c_t0:.2f})/{att_s:.2f},"
                    f"if(lt(t,{c_t1:.2f}),{duck_gain:.3f},"
                    f"if(lt(t,{t1_rel:.2f}),{duck_gain:.3f}+(1-{duck_gain:.3f})*(t-{c_t1:.2f})/{rel_s:.2f},1))))':eval=frame"
                )
                filters.append(duck_expr)

        filter_chain = ",".join(filters)
        filter_parts.append(f"[{idx+1}:a]{filter_chain}{label}")
        mix_labels.append(label)

    # Multi-input amix + peak protection limiter
    if len(mix_labels) == 1:
        filter_parts[-1] = filter_parts[-1].replace(mix_labels[0], ",alimiter=limit=0.92:level=false[_aout]")
    else:
        filter_parts.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0,alimiter=limit=0.92:level=false[_aout]")

    filter_complex_str = ";".join(filter_parts)
    return input_args, filter_complex_str