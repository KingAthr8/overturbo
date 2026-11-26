# tests/test_audio_sfx_engine.py
from __future__ import annotations

import json
from pathlib import Path
import wave
import pytest

from engine.pipeline.core.audio_sfx import (
    load_audio_sfx_config,
    generate_synthetic_sfx_assets,
    extract_audio_cues_from_timeline,
    build_ffmpeg_audio_filtergraph,
)
from engine.pipeline.playbook_models import (
    FreekickPlaybook,
    FreekickCast,
    PenaltyPlaybook,
    PenaltyCast,
)
from engine.pipeline.core.pitch import Pitch
from engine.pipeline.resolvers.freekick_timeline import build_freekick_timeline
from engine.pipeline.resolvers.penalty_timeline import build_penalty_timeline


@pytest.fixture
def base_context():
    base_dir = Path(__file__).resolve().parent.parent
    anchors_path = base_dir / "config" / "pitch_anchors.json"
    with open(anchors_path, "r", encoding="utf-8") as f:
        pa = json.load(f)

    pitch_front = Pitch({
        "view_id": "front_view",
        "original_view_id": "front_view",
        "anchors": pa["front_view"]["anchors"],
        "canvas": pa["front_view"]["canvas"],
        "goal_side": "home"
    })
    bg_ctx_front = {
        "view_id": "front_view",
        "canvas": pa["front_view"]["canvas"],
        "anchors": pa["front_view"]["anchors"],
        "goal_side": "home",
        "pitch": pitch_front,
        "paths_cfg": {"project_root": str(base_dir)}
    }
    return pitch_front, bg_ctx_front, base_dir


def test_audio_sfx_ssot_config_and_synthetic_assets(base_context):
    """
    Validates:
    1. config/engine/audio_sfx.json SSOT structure, cues, ambient, commentary.
    2. Zero-dependency generation of all 14 synthetic PCM WAV sound assets.
    3. Wave file headers (16-bit mono, 44.1 kHz).
    """
    _, _, base_dir = base_context
    cfg = load_audio_sfx_config(project_root=base_dir)
    assert cfg["version"] == "1.0.0"
    assert cfg["sample_rate"] == 44100
    assert "ambient" in cfg
    assert "cues" in cfg

    cues = cfg["cues"]
    for required_cue in [
        "referee_whistle", "kick_power", "kick_pass", "kick_chip",
        "kick_header", "tackle_slide", "wall_hit", "post_crossbar_hit",
        "gk_glove_catch", "gk_deflect", "net_ripple"
    ]:
        assert required_cue in cues, f"Missing required cue definition: {required_cue}"
        cue_def = cues[required_cue]
        assert "asset" in cue_def
        assert "volume" in cue_def
        assert cue_def["volume"] > 0.0

    # Test synthetic generation
    assets = generate_synthetic_sfx_assets(project_root=base_dir)
    assert len(assets) >= 14

    for name, p in assets.items():
        assert p.is_file(), f"Asset {name} was not generated: {p}"
        with wave.open(str(p), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2  # 16-bit
            assert wf.getframerate() == 44100
            assert wf.getnframes() > 0


def test_audio_cues_freekick_direct_and_layoff(base_context):
    """
    Tests audio cue extraction for:
    1. Layoff freekick (passer pass at t_layoff, shooter kick at t_kick, net at t_goal, roar at t_goal+50ms).
    2. Direct freekick (whistle, kick_power, net_ripple, goal_roar).
    """
    pitch, bg_ctx, _ = base_context

    # 1. Layoff Freekick
    pb_layoff = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="layoff",
        view="front_view",
        target="goal_left_corner",
        is_goal=True,
        cast=FreekickCast(
            shooter="fullkrug",
            passer="ducksch",
            gk="bredlow",
            wall=["default_germany"]
        ),
        click_x=1280.0,
        click_y=880.0
    )
    tl_layoff = build_freekick_timeline(pb_layoff, pitch, "front_view", bg_ctx)
    cues_layoff = extract_audio_cues_from_timeline(tl_layoff)

    cue_ids = [c["cue_id"] for c in cues_layoff]
    assert "crowd_base" in cue_ids
    assert "referee_whistle" in cue_ids
    assert "kick_pass" in cue_ids
    assert "kick_power" in cue_ids
    assert "net_ripple" in cue_ids
    assert "crowd_goal_roar" in cue_ids

    # Check timestamps
    c_pass = next(c for c in cues_layoff if c["cue_id"] == "kick_pass")
    c_kick = next(c for c in cues_layoff if c["cue_id"] == "kick_power")
    c_net = next(c for c in cues_layoff if c["cue_id"] == "net_ripple")
    c_roar = next(c for c in cues_layoff if c["cue_id"] == "crowd_goal_roar")

    assert c_pass["timestamp_ms"] == 1233  # exact t_layoff (passer stands at ball without run-up)
    assert c_kick["timestamp_ms"] == 1683  # exact t_kick
    assert c_net["timestamp_ms"] == 2488   # exact t_goal
    assert c_roar["timestamp_ms"] == 2538  # t_goal + 50ms

    # 2. Direct Freekick
    pb_direct = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        view="front_view",
        target="goal_left_corner",
        is_goal=True,
        cast=FreekickCast(
            shooter="fullkrug",
            gk="bredlow",
            wall=["default_germany"]
        ),
        click_x=1280.0,
        click_y=880.0
    )
    tl_direct = build_freekick_timeline(pb_direct, pitch, "front_view", bg_ctx)
    cues_direct = extract_audio_cues_from_timeline(tl_direct)
    cues_direct_ids = [c["cue_id"] for c in cues_direct]

    assert "kick_pass" not in cues_direct_ids  # Direct has no layoff pass
    assert "kick_power" in cues_direct_ids
    assert "net_ripple" in cues_direct_ids


def test_audio_cues_open_play_pass_tackle_shot_and_saves():
    """
    Tests audio cue extraction for open play:
    - Pass step (kick_pass)
    - Tackle step (tackle_slide)
    - Chip shot (kick_chip)
    - Goalkeeper save with miss sigh (gk_deflect + crowd_sigh)
    """
    mock_timeline = {
        "timeline_id": "open_play_tackle_and_chip",
        "duration_sec": 4.5,
        "goal_event": {
            "is_goal": False,
            "t_goal": 3.2,
            "target": "goal_center"
        },
        "entities": [
            {
                "entity_id": "passer",
                "role": "passer",
                "t_start": 0.0,
                "actions": [
                    {
                        "action_id": "pass_r",
                        "duration_sec": 1.0,
                        "start_frame": 8,
                        "events": [{"event_id": "kick_contact", "frame": 15}]
                    }
                ]
            },
            {
                "entity_id": "defender",
                "role": "defender",
                "t_start": 0.5,
                "actions": [
                    {
                        "action_id": "slide_tackle",
                        "duration_sec": 1.8,
                        "start_frame": 1,
                        "events": []
                    }
                ]
            },
            {
                "entity_id": "striker",
                "role": "striker",
                "t_start": 1.5,
                "actions": [
                    {
                        "action_id": "chip_r",
                        "duration_sec": 1.2,
                        "start_frame": 1,
                        "events": [{"event_id": "kick_contact", "frame": 14}]
                    }
                ]
            },
            {
                "entity_id": "gk",
                "role": "gk",
                "t_start": 2.0,
                "actions": [
                    {
                        "action_id": "gk_block_short_r",
                        "duration_sec": 2.0,
                        "action_cfg": {"timing": {"frame_start": 1, "contact_frame": 25}},
                        "events": []
                    }
                ]
            }
        ]
    }

    cues = extract_audio_cues_from_timeline(mock_timeline)
    cues_by_id = {c["cue_id"]: c for c in cues}

    # Pass contact: 0.0 + (15 - 8) / 30 = 0.233s -> 233ms
    assert "kick_pass" in cues_by_id
    assert cues_by_id["kick_pass"]["timestamp_ms"] == 233

    # Tackle clash: 0.5 + (18 - 1) / 30 = 0.5 + 0.567 = 1.067s -> 1067ms
    assert "tackle_slide" in cues_by_id
    assert cues_by_id["tackle_slide"]["timestamp_ms"] == 1067

    # Chip strike: 1.5 + (14 - 1) / 30 = 1.5 + 0.433 = 1.933s -> 1933ms
    assert "kick_chip" in cues_by_id
    assert cues_by_id["kick_chip"]["timestamp_ms"] == 1933

    # Goalkeeper deflection: 2.0 + (25 - 1) / 30 = 2.0 + 0.8 = 2.800s -> 2800ms
    assert "gk_deflect" in cues_by_id
    assert cues_by_id["gk_deflect"]["timestamp_ms"] == 2800

    # Miss sigh when save occurs
    assert "crowd_sigh" in cues_by_id
    assert cues_by_id["crowd_sigh"]["timestamp_ms"] == 3300  # 3.2s + 100ms delay


def test_audio_cues_penalty_and_woodwork_hit(base_context):
    """
    Tests audio cues for penalty and post/crossbar hit:
    - Whistle before penalty run-up
    - Kick power strike
    - Miss sigh on save/miss
    - Woodwork metallic ping (post_crossbar_hit) when post/crossbar hit
    """
    pitch, bg_ctx, _ = base_context
    pb = PenaltyPlaybook(
        playbook_type="penalty",
        view="front_view",
        target="goal_left_corner",
        is_goal=False,
        cast=PenaltyCast(
            shooter="fullkrug",
            gk="bredlow"
        )
    )
    tl = build_penalty_timeline(pb, pitch, "front_view", bg_ctx)
    cues = extract_audio_cues_from_timeline(tl)
    cues_ids = [c["cue_id"] for c in cues]

    assert "referee_whistle" in cues_ids
    assert "kick_power" in cues_ids
    assert "crowd_sigh" in cues_ids
    assert "net_ripple" not in cues_ids
    assert "crowd_goal_roar" not in cues_ids

    # Also test woodwork cue when woodwork target is present
    tl["goal_event"] = {"is_goal": False, "target": "crossbar_hit", "t_goal": 2.5}
    cues_woodwork = extract_audio_cues_from_timeline(tl)
    cues_woodwork_ids = [c["cue_id"] for c in cues_woodwork]
    assert "post_crossbar_hit" in cues_woodwork_ids
    assert "crowd_sigh" in cues_woodwork_ids


def test_build_ffmpeg_audio_filtergraph():
    """
    Tests that build_ffmpeg_audio_filtergraph creates valid FFmpeg commands:
    - -i arguments match cue count
    - adelay, volume, afade, and amix syntax is valid
    """
    mock_cues = [
        {"cue_id": "crowd_base", "src": "assets/sfx/crowd_ambient.wav", "t_start": 0.0, "volume": 0.45},
        {"cue_id": "referee_whistle", "src": "assets/sfx/referee_whistle.wav", "t_start": 0.40, "volume": 0.80},
        {"cue_id": "kick_power", "src": "assets/sfx/kick_power.wav", "t_start": 1.25, "volume": 0.90},
        {"cue_id": "net_ripple", "src": "assets/sfx/net_ripple.wav", "t_start": 2.10, "volume": 0.85},
    ]

    args, fc = build_ffmpeg_audio_filtergraph(mock_cues, total_duration_sec=3.5)

    assert args == [
        "-i", "assets/sfx/crowd_ambient.wav",
        "-i", "assets/sfx/referee_whistle.wav",
        "-i", "assets/sfx/kick_power.wav",
        "-i", "assets/sfx/net_ripple.wav",
    ]

    # Delays
    assert "anull" in fc  # for t=0.0
    assert "adelay=400|400" in fc
    assert "adelay=1250|1250" in fc
    assert "adelay=2100|2100" in fc

    # Volumes
    assert "volume=0.45" in fc
    assert "volume=0.80" in fc
    assert "volume=0.90" in fc
    assert "volume=0.85" in fc

    # Ambient fades
    assert "afade=t=in:ss=0:d=0.30" in fc

    # Amix & Limiter
    assert "amix=inputs=4:duration=longest:normalize=0" in fc
    assert "alimiter" in fc
