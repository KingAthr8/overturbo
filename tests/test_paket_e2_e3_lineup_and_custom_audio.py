import json
import shutil
import subprocess
import sys
from pathlib import Path
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from config.path_resolver import load_paths_config
from engine.pipeline.core.audio_sfx import (
    CUSTOM_AUDIO_SLOTS,
    _generate_pcm_wav,
    build_ffmpeg_audio_filtergraph,
    extract_audio_cues_from_timeline,
    generate_synthetic_sfx_assets,
    resolve_audio_asset_path,
)
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.resolvers.lineup_timeline import get_or_create_name_badge
from engine.pipeline.timeline_to_composite import generate_composite_job
from engine.worker_composite_layers import build as build_ffmpeg_job, mix_audio_into_video


def _sample_werder_lineup_pb(view: str = "front_view") -> dict:
    return {
        "playbook_type": "lineup",
        "out_name": f"paket_e2_{view}_test",
        "view": view,
        "view_id": view,
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "home_gk_kit": "gk_away",
        "away_gk_kit": "gk_away",
        "cast": {
            "home_team": {
                "formation": "4-3-3",
                "gk": "hein",
                "players": [
                    "friedl", "pieper", "deman", "arthur",
                    "lynen", "regeer", "reis",
                    "dinkci", "fullkrug", "njinmah",
                ],
            },
            "away_team": {
                "formation": "4-3-3",
                "gk": "bredlow",
                "players": [
                    "mittelstaedt", "chabot", "zagadou", "vagnoman",
                    "stiller", "karazor", "fuehrich",
                    "leweling", "undav", "demirovic",
                ],
            },
        },
    }


def test_lineup_name_badge_number_chip_is_opaque(tmp_path):
    """E2.1: Jersey number chip inside name badge must be opaque (alpha >= 220, never alpha=26)."""
    badge_path = get_or_create_name_badge(
        "REGEER",
        tmp_path,
        number=44,
        club_color=(27, 127, 73),
        club_id="werder_bremen",
    )
    assert badge_path.is_file()
    assert badge_path.name.endswith("_v2.png"), "Expected versioned _v2 badge filename for cache invalidation"

    with Image.open(badge_path) as im:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        assert h == 54
        assert w >= 190

        # Sample interior of jersey number chip: pad_left = 20px (accent 8 + 12), chip height 32px centered -> y=11..43
        chip_alphas = []
        for x in range(22, 46):
            for y in range(15, 39):
                chip_alphas.append(rgba.getpixel((x, y))[3])
        assert min(chip_alphas) >= 220, f"Transparent hole detected in number chip! min alpha={min(chip_alphas)}"

        # Also verify capsule interior behind player name stays opaque (no text-shadow alpha hole)
        name_bg_alphas = [rgba.getpixel((x, 27))[3] for x in range(60, w - 16)]
        assert min(name_bg_alphas) >= 220, f"Transparent hole detected in name area! min alpha={min(name_bg_alphas)}"


def test_lineup_front_view_row_fade_visibility_and_side_view_untouched():
    """
    E2.2:
    - In front_view, earlier rows fade out during row_transition so GK (index 0) stands 100% unobstructed.
    - From t_zoom_out_start onwards, all 11 players fade back in simultaneously for the End-Pan.
    - Worker filtergraph emits native alpha fade=t=out / fade=t=in expressions.
    - side_view lineup remains completely untouched.
    """
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")

    # 1. Front View Lineup
    tl_front = generate_timeline_from_playbook(_sample_werder_lineup_pb("front_view"))
    assert len(tl_front["entities"]) == 11

    gk_ent = next(e for e in tl_front["entities"] if e["entity_id"] == "home_intro_0")
    outfield_ents = [e for e in tl_front["entities"] if e["entity_id"] != "home_intro_0"]
    assert "visibility_windows" not in gk_ent, "GK (backmost row) should remain visible throughout"
    assert all("visibility_windows" in e and len(e["visibility_windows"]) == 2 for e in outfield_ents)

    comp_front = generate_composite_job(tl_front, paths_cfg)
    player_layers = [L for L in comp_front["layers"] if str(L.get("entity_id", "")).startswith("home_intro_")]

    # Find GK focus midpoint from camera_track
    gk_kfs = [k for k in tl_front["camera_track"] if k.get("target_id") == "home_intro_0"]
    # Intro holds are indices 0,1; GK dwell is the pair right before zoom-out
    t_zoom_out = float(tl_front["render"]["summary_start_t"])
    gk_dwell_kfs = [k for k in gk_kfs if 2.0 < float(k["t"]) <= t_zoom_out + 0.01]
    assert len(gk_dwell_kfs) >= 2
    t_gk_mid = 0.5 * (float(gk_dwell_kfs[0]["t"]) + float(gk_dwell_kfs[1]["t"]))

    def _active_entities_at(t_eval: float) -> set[str]:
        active = set()
        for L in player_layers:
            if float(L["t_start"]) <= t_eval <= float(L["t_end"]):
                active.add(str(L["entity_id"]))
        return active

    # While GK is in focus, ONLY GK (home_intro_0) is visible — all 10 foreground players are faded out!
    active_at_gk = _active_entities_at(t_gk_mid)
    assert active_at_gk == {"home_intro_0"}, f"Expected only GK visible at t={t_gk_mid:.2f}s, got {sorted(active_at_gk)}"

    # Right after zoom-out fade-in begins, ALL 11 players are active again for the full-team End-Pan!
    active_at_pan = _active_entities_at(t_zoom_out + 0.40)
    expected_all_11 = {f"home_intro_{i}" for i in range(11)}
    assert active_at_pan == expected_all_11, f"Expected all 11 players visible at End-Pan, missing={expected_all_11 - active_at_pan}"

    # Verify FFmpeg filtergraph contains native alpha fade-out and fade-in filters
    ffmpeg_cmd = shutil.which("ffmpeg") or "ffmpeg"
    _, fc_str, _ = build_ffmpeg_job(comp_front, ffmpeg_cmd, paths_cfg)
    assert "fade=t=out:st=" in fc_str and ":alpha=1" in fc_str
    assert "fade=t=in:st=" in fc_str

    # 2. Side View Lineup must remain completely untouched
    tl_side = generate_timeline_from_playbook(_sample_werder_lineup_pb("side_view"))
    assert all("visibility_windows" not in e for e in tl_side["entities"])


def test_custom_audio_slot_priority_mp3_wav_and_overwrite_guard(tmp_path):
    """
    E3:
    - Protected assets/audio/custom/ directory + README.txt exists.
    - Custom .wav and .mp3 files take strict priority over synthetic SFX across all 7 slots.
    - generate_synthetic_sfx_assets(force=True) NEVER modifies or deletes files in assets/audio/custom/.
    - _generate_pcm_wav raises PermissionError if aimed at assets/audio/custom/.
    - FFmpeg audio mix normalizes custom 48kHz stereo MP3/WAV cleanly to 44.1kHz stereo AAC with limiter.
    """
    # 1. Protected folder & README exist in workspace
    readme_p = PROJECT_ROOT / "assets" / "audio" / "custom" / "README.txt"
    assert readme_p.is_file()
    readme_txt = readme_p.read_text(encoding="utf-8")
    for slot in CUSTOM_AUDIO_SLOTS:
        assert slot in readme_txt

    # 2. Isolated project tree with custom .wav AND .mp3 files
    custom_dir = tmp_path / "assets" / "audio" / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    # Copy SSOT audio config into tmp_path so extract_audio_cues_from_timeline works cleanly on tmp_path
    cfg_dst = tmp_path / "config" / "engine" / "audio_sfx.json"
    cfg_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "config" / "engine" / "audio_sfx.json", cfg_dst)

    whistle_wav = custom_dir / "whistle.wav"
    whistle_bytes = b"RIFF_CUSTOM_WHISTLE_MARKER_0123456789"
    whistle_wav.write_bytes(whistle_bytes)

    crowd_mp3 = custom_dir / "crowd_goal.mp3"
    crowd_bytes = b"ID3_CUSTOM_CROWD_GOAL_MP3_MARKER_9876543210"
    crowd_mp3.write_bytes(crowd_bytes)

    net_mp3 = custom_dir / "net_swish.mp3"
    net_mp3.write_bytes(b"ID3_CUSTOM_NET_SWISH_MP3")

    post_wav = custom_dir / "post_hit.wav"
    post_wav.write_bytes(b"RIFF_CUSTOM_POST_HIT_WAV")

    # Resolve checks (.wav, .mp3, and fallback when missing)
    p_w, is_c_w = resolve_audio_asset_path("referee_whistle", "assets/sfx/referee_whistle.wav", project_root=tmp_path)
    assert is_c_w is True and p_w == whistle_wav.resolve()

    p_g, is_c_g = resolve_audio_asset_path("crowd_goal_roar", "assets/sfx/crowd_goal_roar.wav", project_root=tmp_path)
    assert is_c_g is True and p_g == crowd_mp3.resolve()

    p_n, is_c_n = resolve_audio_asset_path("net_ripple", "assets/sfx/net_ripple.wav", project_root=tmp_path)
    assert is_c_n is True and p_n == net_mp3.resolve()

    p_p, is_c_p = resolve_audio_asset_path("post_crossbar_hit", "assets/sfx/post_crossbar_hit.wav", project_root=tmp_path)
    assert is_c_p is True and p_p == post_wav.resolve()

    # Missing custom slot -> seamless fallback to synth!
    p_kp, is_c_kp = resolve_audio_asset_path("kick_power", "assets/sfx/kick_power.wav", project_root=tmp_path)
    assert is_c_kp is False and p_kp == tmp_path / "assets" / "sfx" / "kick_power.wav"

    # Also test .mp3 fallback when .wav is absent for whistle
    whistle_wav.unlink()
    whistle_mp3 = custom_dir / "whistle.mp3"
    whistle_mp3_bytes = b"ID3_CUSTOM_WHISTLE_MP3_MARKER"
    whistle_mp3.write_bytes(whistle_mp3_bytes)
    p_w_mp3, is_c_w_mp3 = resolve_audio_asset_path("referee_whistle", "assets/sfx/referee_whistle.wav", project_root=tmp_path)
    assert is_c_w_mp3 is True and p_w_mp3 == whistle_mp3.resolve()
    # Restore whistle.wav for timeline + overwrite test
    whistle_wav.write_bytes(whistle_bytes)

    # 3. Hard Overwrite Guard: force-generating synth assets MUST leave custom files byte-identical!
    generate_synthetic_sfx_assets(project_root=tmp_path, force=True)
    assert whistle_wav.read_bytes() == whistle_bytes
    assert whistle_mp3.read_bytes() == whistle_mp3_bytes
    assert crowd_mp3.read_bytes() == crowd_bytes

    with pytest.raises(PermissionError):
        _generate_pcm_wav(custom_dir / "whistle.wav", 0.1, lambda t, d: 0.0)

    # 4. Timeline cue extraction picks up custom slots cleanly
    mock_tl = {
        "timeline_id": "penalty_goal_custom_audio",
        "duration_sec": 3.5,
        "goal_event": {"is_goal": True, "t_goal": 2.0, "target": "goal_left_corner"},
        "entities": [
            {
                "entity_id": "shooter",
                "role": "shooter",
                "t_start": 0.4,
                "actions": [{"action_id": "penalty_shot_r", "duration_sec": 1.2, "start_frame": 1, "events": [{"event_id": "kick_contact", "frame": 15}]}],
            }
        ],
    }
    cues = extract_audio_cues_from_timeline(mock_tl, project_root=tmp_path)
    by_id = {c["cue_id"]: c for c in cues}
    assert by_id["referee_whistle"]["is_custom"] is True
    assert by_id["referee_whistle"]["src"].endswith("assets/audio/custom/whistle.wav")
    assert by_id["net_ripple"]["is_custom"] is True
    assert by_id["net_ripple"]["src"].endswith("assets/audio/custom/net_swish.mp3")
    assert by_id["crowd_goal_roar"]["is_custom"] is True
    assert by_id["crowd_goal_roar"]["src"].endswith("assets/audio/custom/crowd_goal.mp3")
    assert by_id["kick_power"]["is_custom"] is False

    # 5. FFmpeg filtergraph normalization & real mix_audio_into_video with 48kHz stereo sample
    _, fc = build_ffmpeg_audio_filtergraph(cues, total_duration_sec=3.5)
    assert "aresample=44100" in fc
    assert "channel_layouts=stereo" in fc
    assert "alimiter=limit=0.92:level=false" in fc

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        vid = tmp_path / "test_vid.mp4"
        custom_48k = tmp_path / "custom_48k_stereo.wav"
        subprocess.run(
            [ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=0x112233:s=320x180:r=30:d=1.5",
             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vid)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [ffmpeg, "-y", "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=0.6",
             "-ac", "2", str(custom_48k)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        mix_audio_into_video(
            ffmpeg, str(vid),
            [{"src": str(custom_48k), "t_start": 0.1, "volume": 0.7, "cue_id": "crowd_base", "loop": True}],
            str(vid),
        )
        probe = json.loads(
            subprocess.check_output(
                [ffprobe, "-v", "quiet", "-print_format", "json", "-show_streams", str(vid)],
                text=True,
            )
        )
        a_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
        assert len(a_streams) == 1
        assert int(a_streams[0]["sample_rate"]) == 44100
        assert int(a_streams[0]["channels"]) == 2
