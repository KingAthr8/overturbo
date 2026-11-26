#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for 3D Ball Rendering Sequence & Dynamic Ground Contact Shadow on the Turf.
Ensures SSOT config purity, seamless 30-frame asset loop, dynamic ground shadow positioning,
and suppression of 2D FFmpeg rotate filter for 3D pre-rendered sequences.
"""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image
import pytest

from engine.pipeline.core.props_resolver import build_prop_layers
from engine.pipeline.resolvers.shot_resolver import resolve_shot_physics
from engine.pipeline.core.pitch import Pitch
from engine.worker_composite_layers import build as build_composite


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_ball_standard_ssot_config():
    """Verify SSOT configuration files for ball sources, modes, and shadow parameters."""
    cfg_path = PROJECT_ROOT / "config" / "props" / "ball_standard.json"
    assert cfg_path.exists(), "config/props/ball_standard.json must exist"
    ball_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    
    sources = ball_cfg.get("sources", {})
    assert "default" in sources
    assert "flight" in sources
    assert "still" in sources
    
    flight_src = sources["flight"]
    assert flight_src["type"] == "png_seq"
    assert flight_src["pattern"] == "assets/props/ball/anim/%04d.png"
    assert flight_src["start_number"] == 1
    assert flight_src["frame_count"] == 30
    assert flight_src["loop"] is True

    still_src = sources["still"]
    assert still_src["type"] == "png_single"
    assert still_src["png"] == "assets/props/ball/ball_standard.png"
    
    # Prop modes
    mode_flight = PROJECT_ROOT / "config" / "prop_modes" / "ball_flight.json"
    assert mode_flight.exists(), "config/prop_modes/ball_flight.json must exist"
    mf_data = json.loads(mode_flight.read_text(encoding="utf-8"))
    assert mf_data.get("source_key") == "flight"

    mode_still = PROJECT_ROOT / "config" / "prop_modes" / "ball_still.json"
    assert mode_still.exists(), "config/prop_modes/ball_still.json must exist"
    ms_data = json.loads(mode_still.read_text(encoding="utf-8"))
    assert ms_data.get("source_key") == "still"

    # Ball and shots SSOT shadow squash
    b_and_s = PROJECT_ROOT / "config" / "engine" / "ball_and_shots.json"
    bs_data = json.loads(b_and_s.read_text(encoding="utf-8"))
    render_defs = bs_data.get("ball_render_defaults", {})
    assert render_defs.get("shadow_squash") == 0.38
    assert render_defs.get("shadow_y_offset") == 0.0


def test_rendered_ball_3d_sequence_integrity():
    """Verify all 30 rendered frames exist, are 1024x1024 with valid alpha, and centered."""
    anim_dir = PROJECT_ROOT / "assets" / "props" / "ball" / "anim"
    assert anim_dir.is_dir(), "assets/props/ball/anim directory must exist"
    
    for i in range(1, 31):
        fpath = anim_dir / f"{i:04d}.png"
        assert fpath.exists(), f"Frame {fpath.name} is missing"
        assert fpath.stat().st_size > 1000, f"Frame {fpath.name} is too small / empty"
        
        with Image.open(fpath) as img:
            assert img.size == (1024, 1024), f"Frame {fpath.name} must be 1024x1024"
            assert img.mode == "RGBA", f"Frame {fpath.name} must be RGBA"

    # Also verify single still frame
    still_png = PROJECT_ROOT / "assets" / "props" / "ball" / "ball_standard.png"
    assert still_png.exists()
    with Image.open(still_png) as s_img:
        assert s_img.size == (1024, 1024)
        assert s_img.mode == "RGBA"


def test_shot_resolver_mode_timeline_uses_ball_flight_and_still(pitch_front, bg_ctx_front):
    """Verify resolve_shot_physics assigns ball_still before kick and ball_flight during trajectory."""
    class DummyPlaybook:
        shot_type = "curveshoot"
        outcome = "goal"
        target_corner = "goal_top_right"
        is_goal = True
        fps = 30.0

    shot_context = {
        "t_kick": 0.5,
        "flight_duration": 0.8,
        "target_side": "right",
        "is_high": True,
        "is_corner": False,
        "total_duration": 3.0,
        "is_front": True,
        "ball_tx": 1420.0,
        "ball_ty": 540.0,
        "ball_tx_low": 1420.0,
        "ball_ty_low": 630.0,
        "ball_sx": 1280.0,
        "ball_sy": 900.0,
        "zenith_meters": 3.0,
        "apex_p": 0.5,
        "spin_degrees": 360.0
    }

    ball_props = resolve_shot_physics(
        playbook=DummyPlaybook(),
        shot_context=shot_context,
        ball_impact={"t_flight": 0.8, "t_goal": 1.3},
        bg_ctx=bg_ctx_front,
        pitch=pitch_front,
        fps=30.0
    )

    assert len(ball_props) == 1
    bp = ball_props[0]
    mt = bp.get("mode_timeline", [])
    assert len(mt) >= 2, "Mode timeline must contain idle/approach and flight segments"
    
    # Segment 0: 0.0 to t_kick -> resting on pitch -> ball_still
    seg_idle = mt[0]
    assert seg_idle["t_end"] == 0.5
    assert seg_idle["prop_mode_id"] == "ball_still"
    assert all("ground_y" in k for k in seg_idle["anim"]["pos"])

    # Segment 1: t_kick to t_goal -> flying towards goal -> ball_flight
    seg_flight = mt[1]
    assert seg_flight["t_start"] == 0.5
    assert seg_flight["prop_mode_id"] == "ball_flight"
    assert all("ground_y" in k for k in seg_flight["anim"]["pos"])


def test_ball_layer_shadow_activation_and_geometry():
    """Verify that worker_composite_layers detects ball with ground_y and builds pitch ground shadow."""
    dummy_job = {
        "fps": 30,
        "duration_sec": 3.0,
        "out_mp4": "output/test_ball_shadow.mp4",
        "canvas": {"w": 1920, "h": 1080},
        "view": "front_view",
        "layers": [
            {
                "name": "ball_flight_seg",
                "entity_id": "ball",
                "src": {
                    "type": "png_seq",
                    "pattern": "assets/props/ball/anim/%04d.png",
                    "start_number": 1,
                    "frame_count": 30,
                    "loop": True
                },
                "placement": {
                    "kind": "prop_bg",
                    "scale_mul": 0.1302,
                    "shadow_squash": 0.38,
                    "shadow_y_offset": 0.0
                },
                "anim": {
                    "pos": [
                        {"t": 0.0, "x": 1280.0, "y": 850.0, "ground_y": 900.0},
                        {"t": 1.0, "x": 1380.0, "y": 650.0, "ground_y": 800.0}
                    ],
                    "rot": [
                        {"t": 0.0, "r": 0.0},
                        {"t": 1.0, "r": 360.0}
                    ]
                },
                "t_start": 0.0,
                "t_end": 1.0
            }
        ]
    }

    paths = {
        "background_assets_dir": "assets/backgrounds"
    }

    # Build filtergraph command without executing heavy render
    args, filtergraph, out_file = build_composite(dummy_job, ffmpeg="ffmpeg", paths=paths)

    # 1. Single-decode optimization (Paket B): ball PNG sequence is opened ONCE and split=2 for shadow
    seq_inputs = [a for a in args if "assets/props/ball/anim/%04d.png" in a or "assets\\props\\ball\\anim\\%04d.png" in a]
    assert len(seq_inputs) == 1, f"Expected single-decode ball input (shadow via split=2), got {seq_inputs}"
    assert "split=2[L0_s0][L0_sh_src]" in filtergraph

    # 2. Filtergraph must contain black color conversion for the shadow
    assert "colorchannelmixer" in filtergraph
    assert "aa=0.45" in filtergraph

    # 3. Filtergraph must contain shadow_squash (0.38)
    assert "*0.38" in filtergraph or "*(0.38)" in filtergraph, "Shadow squash factor 0.38 must be in scale expression"

    # 4. Shadow overlay position must center at ground_y (subtracting squashed height h/2)
    assert "-(w/2)" in filtergraph
    assert "-(h/2)" in filtergraph

    # 5. Since %04d sequence is used, 2D FFmpeg rotate filter must be suppressed!
    assert "rotate=" not in filtergraph, "2D FFmpeg rotate filter must NOT be present when using 3D PNG sequence"
