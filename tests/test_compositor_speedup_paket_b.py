# -*- coding: utf-8 -*-
"""
Unit tests for Paket B: 2.5D-MP4-Compositor Speed-Up (`engine/worker_composite_layers.py`):
1. Single-decode `split=2` shadow branching & active-window `-t` input trimming
2. Segmented Camera Pass + tight ROI pre-crop (eliminating 70-MP dynamic zoom upscale)
3. Off-screen camera frustum culling (+250px margin) & tail visibility clipping
4. NVENC/QSV 256x256 hardware probe (>= NVIDIA 145x49 minimum) + clean fallback
5. Static fullscreen sparse-alpha bbox crop (100% bit-identical goal mask optimization)
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import engine.worker_composite_layers as wcl
from engine.worker_composite_layers import (
    _build_camera_segments,
    _compute_ramp_roi,
    _get_static_fullscreen_alpha_crop,
    build as build_composite,
)


def _make_dummy_seq(seq_dir: Path, count: int = 5, size=(64, 64), color=(180, 40, 40, 255)) -> str:
    seq_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, count + 1):
        Image.new("RGBA", size, color).save(seq_dir / f"{idx:04d}.png", format="PNG")
    return str(seq_dir / "%04d.png")


def test_single_decode_split_shadows_and_active_window_trimming(tmp_path: Path):
    bg_root = tmp_path / "backgrounds"
    front_dir = bg_root / "front_view"
    front_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 360), (40, 120, 50)).save(front_dir / "1.png", format="PNG")

    nonloop_pat = _make_dummy_seq(tmp_path / "action_nonloop", count=6)
    dyn_loop_pat = _make_dummy_seq(tmp_path / "action_dyn_loop", count=4)
    paths = {"project_root": str(tmp_path), "background_assets_dir": str(bg_root)}

    job = {
        "fps": 30,
        "duration_sec": 6.0,
        "out_mp4": str(tmp_path / "out.mp4"),
        "canvas": {"w": 640, "h": 360},
        "view": "front_view",
        "use_stadium_plate_cache": False,
        "layers": [
            {
                "name": "nonloop_shooter",
                "entity_id": "player_undav",
                "png": nonloop_pat,
                "start_number": 1,
                "loop": False,
                "t_start": 1.0,
                "t_end": 2.0,
                "placement": {"kind": "player_bg", "scale_mul": 0.4},
                "anim": {"pos": [{"t": 1.0, "x": 320.0, "y": 220.0, "ground_y": 220.0}]},
            },
            {
                "name": "dyn_loop_runner",
                "entity_id": "player_runner",
                "png": dyn_loop_pat,
                "start_number": 1,
                "loop": True,
                "t_start": 0.5,
                "t_end": 2.5,
                "placement": {
                    "kind": "player_bg",
                    "scale_mul": 1.0,
                    "scale_from_y": {"y_far": 100.0, "y_near": 350.0, "scale_far": 0.25, "scale_near": 0.45},
                    "use_projection_scale": True,
                },
                "anim": {
                    "pos": [
                        {"t": 0.5, "x": 200.0, "y": 150.0, "ground_y": 150.0},
                        {"t": 2.5, "x": 400.0, "y": 300.0, "ground_y": 300.0},
                    ]
                },
            },
        ],
    }

    args, fg, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)

    # 1. No global `-threads 1` bottleneck
    assert "-threads" not in args[:8]
    assert "-filter_threads" in args and "-filter_complex_threads" in args

    # 2. Each sequence opened ONCE (zero duplicate shadow -i inputs)
    assert args.count(nonloop_pat) == 1
    assert args.count(dyn_loop_pat) == 1
    assert all("shadow_input_idx" not in L for L in job["layers"])

    # 3. Both layers branch shadows via split=2 after scaling + post-scale shadow squash
    assert "split=2[L0_s0][L0_sh_src]" in fg
    assert "split=2[L1_s0][L1_sh_src]" in fg
    assert "[L0_sh_src]scale=w=iw:h=" in fg
    assert "[L1_sh_src]scale=w=iw:h=" in fg

    # 4. Non-looping sequence is strictly trimmed via `-t` to its [1.0, 2.0] active window (~1.0667s)
    idx_nl = args.index(nonloop_pat)
    nl_window_slice = args[max(0, idx_nl - 8):idx_nl]
    assert "-t" in nl_window_slice
    t_val = float(nl_window_slice[nl_window_slice.index("-t") + 1])
    assert 1.0 <= t_val <= 1.15

    # 5. Dynamic-scale looping sequence uses RAM-loop before dynamic eval=frame scale (no disk -loop 1)
    idx_dl = args.index(dyn_loop_pat)
    dl_window_slice = args[max(0, idx_dl - 8):idx_dl]
    assert "-loop" not in dl_window_slice
    assert "loop=loop=-1:size=128:start=0" in fg
    assert ":eval=frame:flags=bilinear" in fg


def test_segmented_camera_pass_frame_partition_and_roi_precrop():
    zoom_kfs = [
        {"t": 0.0, "zoom": 1.15, "ease": "linear"},
        {"t": 0.812, "zoom": 1.15, "ease": "linear"},
        {"t": 1.812, "zoom": 1.23, "ease": "linear"},
        {"t": 2.612, "zoom": 1.23, "ease": "ease_in_out"},
        {"t": 2.912, "zoom": 2.45, "ease": "ease_in_out"},
    ]
    spans = _build_camera_segments(zoom_kfs, fps=30, duration=6.0)
    # Exact contiguous partition of [0, 180) with zero gaps or overlaps
    assert spans[0][2] == 0
    assert spans[-1][3] == 180
    for a, b in zip(spans, spans[1:]):
        assert a[3] == b[2]
    kinds = [s[0] for s in spans]
    assert kinds == ["const", "ramp", "const", "ramp", "const"]
    # Const tail (2.912..6.0s at 2.45x) covers >90 frames with ZERO mega-canvas upscale!
    assert spans[-1][1] == 2.45 and (spans[-1][3] - spans[-1][2]) >= 90

    # Verify tight ROI pre-crop on the 2.612..2.912s ramp is strictly smaller than 2560x1440
    cam = {
        "w": 1440,
        "h": 2560,
        "anim": {
            "zoom": zoom_kfs,
            "pos": [
                {"t": 0.0, "x": 1280.0, "y": 720.0},
                {"t": 6.0, "x": 1020.0, "y": 840.0},
            ],
        },
    }
    rx0, ry0, rw, rh = _compute_ramp_roi(cam, w=2560, h=1440, fps=30, f0=spans[3][2], f1=spans[3][3])
    assert rx0 % 2 == 0 and ry0 % 2 == 0 and rw % 2 == 0 and rh % 2 == 0
    assert rw < 2560 * 0.5  # Narrow 9:16 ROI instead of full 2560px canvas!


def test_offscreen_frustum_culling_and_tail_clipping(tmp_path: Path):
    bg_root = tmp_path / "backgrounds"
    front_dir = bg_root / "front_view"
    front_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2560, 1440), (35, 110, 45)).save(front_dir / "1.png", format="PNG")

    vis_pat = _make_dummy_seq(tmp_path / "vis_actor", count=4)
    off_pat = _make_dummy_seq(tmp_path / "off_actor", count=4)
    fs_png = tmp_path / "goal_mask.png"
    fs_img = Image.new("RGBA", (2560, 1440), (0, 0, 0, 0))
    fs_img.paste((255, 255, 255, 255), (1100, 540, 1460, 700))
    fs_img.save(fs_png, format="PNG")

    paths = {"project_root": str(tmp_path), "background_assets_dir": str(bg_root)}
    job = {
        "fps": 30,
        "duration_sec": 4.0,
        "out_mp4": str(tmp_path / "cull.mp4"),
        "canvas": {"w": 2560, "h": 1440},
        "view": "front_view",
        "use_stadium_plate_cache": False,
        "camera": {
            "w": 1440,
            "h": 2560,
            "anim": {
                "pos": [{"t": 0.0, "x": 1280.0, "y": 720.0}],
                "zoom": [{"t": 0.0, "zoom": 2.0}],  # Viewport width ~405px around x=1280 -> [1077..1483]
            },
        },
        "layers": [
            {
                "name": "fullscreen_goal_mask",
                "png": str(fs_png),
                "t_start": 0.0,
                "t_end": 4.0,
                "placement": {"kind": "fullscreen"},
                "anim": {},
            },
            {
                "name": "visible_center_player",
                "entity_id": "player_center",
                "png": vis_pat,
                "start_number": 1,
                "t_start": 0.0,
                "t_end": 4.0,
                "placement": {"kind": "player_bg", "scale_mul": 0.35},
                "anim": {"pos": [{"t": 0.0, "x": 1280.0, "y": 720.0, "ground_y": 720.0}]},
            },
            {
                "name": "far_left_offscreen_player",
                "entity_id": "player_offscreen",
                "png": off_pat,
                "start_number": 1,
                "t_start": 0.0,
                "t_end": 4.0,
                "placement": {"kind": "player_bg", "scale_mul": 0.35},
                # x=100 is >950px left of viewport [1077..1483] (far outside +250px margin)
                "anim": {"pos": [{"t": 0.0, "x": 100.0, "y": 720.0, "ground_y": 720.0}]},
            },
        ],
    }

    args, fg, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    # Visible player and fullscreen goal mask kept; far-offscreen player completely culled!
    assert vis_pat in args
    assert str(fs_png) in args
    assert off_pat not in args
    # Sparse fullscreen goal mask (~1.6% area) gets cropped cleanly to its tight alpha bbox
    crop_box = _get_static_fullscreen_alpha_crop(str(fs_png), 2560, 1440)
    assert crop_box is not None and crop_box[2] < 400 and crop_box[3] < 200
    assert f"crop=w={crop_box[2]}:h={crop_box[3]}:x={crop_box[0]}:y={crop_box[1]}" in fg


def test_nvenc_probe_uses_256x256_and_falls_back_cleanly(monkeypatch):
    seen_cmds = []

    def _fake_run(cmd, **kwargs):
        seen_cmds.append(cmd)
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"")

    monkeypatch.setattr(wcl, "_DETECTED_ENCODER_CONFIG", None)
    monkeypatch.setattr(wcl.subprocess, "run", _fake_run)

    enc_name, enc_args = wcl.get_optimal_encoder_args("ffmpeg", {}, {})
    assert enc_name == "libx264"
    assert "-c:v" in enc_args and "libx264" in enc_args
    nvenc_cmds = [c for c in seen_cmds if "h264_nvenc" in c]
    assert len(nvenc_cmds) == 1
    assert any("nullsrc=s=256x256" in tok for tok in nvenc_cmds[0])


def test_c04_loop_end_frame_and_phase_offset_applied_for_start_1(tmp_path: Path):
    bg_root = tmp_path / "backgrounds"
    front_dir = bg_root / "front_view"
    front_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 360), (40, 120, 50)).save(front_dir / "1.png", format="PNG")

    # 17 frames on disk; config/engine/action_playback.json sets fast_run end_frame=16
    fr_pat = _make_dummy_seq(tmp_path / "fast_run" / "CAM_front", count=17)
    paths = {"project_root": str(tmp_path), "background_assets_dir": str(bg_root)}
    job = {
        "fps": 30,
        "duration_sec": 3.0,
        "out_mp4": str(tmp_path / "c04.mp4"),
        "canvas": {"w": 640, "h": 360},
        "view": "front_view",
        "use_stadium_plate_cache": False,
        "layers": [
            {
                "name": "runner_start1_no_phase",
                "entity_id": "p1",
                "action_id": "fast_run",
                "png": fr_pat,
                "start_number": 1,
                "loop": True,
                "t_start": 0.0,
                "t_end": 2.0,
                "placement": {"kind": "player_bg", "scale_mul": 0.4},
                "anim": {"pos": [{"t": 0.0, "x": 200.0, "y": 220.0, "ground_y": 220.0}]},
            },
            {
                "name": "runner_start1_with_phase",
                "entity_id": "p2",
                "action_id": "fast_run",
                "png": fr_pat,
                "start_number": 1,
                "phase_offset": 5,
                "loop": True,
                "t_start": 0.0,
                "t_end": 2.0,
                "placement": {"kind": "player_bg", "scale_mul": 0.4},
                "anim": {"pos": [{"t": 0.0, "x": 400.0, "y": 220.0, "ground_y": 220.0}]},
            },
        ],
    }

    args, fg, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    # Both start==1 fast_run layers MUST trim the duplicate 17th frame via trim=end_frame=16
    assert fg.count("trim=end_frame=16,setpts=PTS-STARTPTS,loop=loop=-1:") == 2
    # Layer 2 with phase_offset=5 MUST apply trim=start_frame=5 after loop
    assert "trim=start_frame=5,setpts=PTS-STARTPTS," in fg
    # Both inputs start from frame 1 so the full 1..16 cycle is buffered
    assert args.count("-start_number") >= 2


def test_c12_png_single_fade_uses_loop_1_and_ui_fps_does_not_shadow_output_fps(tmp_path: Path):
    bg_root = tmp_path / "backgrounds"
    front_dir = bg_root / "front_view"
    front_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 360), (40, 120, 50)).save(front_dir / "1.png", format="PNG")

    sprite_png = tmp_path / "lineup_player.png"
    Image.new("RGBA", (64, 64), (200, 50, 50, 255)).save(sprite_png, format="PNG")
    ui_png = tmp_path / "scorebug.png"
    Image.new("RGBA", (120, 40), (10, 10, 10, 220)).save(ui_png, format="PNG")

    paths = {"project_root": str(tmp_path), "background_assets_dir": str(bg_root)}
    job = {
        "fps": 25,
        "duration_sec": 4.0,
        "out_mp4": str(tmp_path / "c12.mp4"),
        "canvas": {"w": 640, "h": 360},
        "view": "front_view",
        "use_stadium_plate_cache": False,
        "layers": [
            {
                "name": "fading_lineup_sprite",
                "entity_id": "p_lineup",
                "src": {"type": "png_single", "png": str(sprite_png)},
                "t_start": 1.0,
                "t_end": 3.0,
                "placement": {"kind": "player_bg", "scale_mul": 0.5, "fade_in_sec": 0.4},
                "anim": {"pos": [{"t": 1.0, "x": 320.0, "y": 240.0, "ground_y": 240.0}]},
            }
        ],
        "ui_elements": [
            {
                "type": "overlay",
                "src": str(ui_png),
                "x": "10",
                "y": "10",
                "framerate": 30,
            }
        ],
    }

    args, fg, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    # 1. Static png_single with fade_in_sec MUST receive -loop 1 and timeline-aligned PTS
    idx_sp = args.index(str(sprite_png))
    sp_window = args[max(0, idx_sp - 8):idx_sp]
    assert "-loop" in sp_window and sp_window[sp_window.index("-loop") + 1] == "1"
    assert "setpts=PTS-STARTPTS+1.0/TB" in fg
    assert "fade=t=in:st=1.0000:d=0.4000:alpha=1" in fg

    # 2. Output -r framerate MUST remain 25 (NOT shadowed by ui_elements framerate=30)
    r_idx = len(args) - 1 - args[::-1].index("-r")
    assert args[r_idx + 1] == "25"


def test_cull_skips_webp_conversion_and_ramp_uses_even_dims_and_iw_ow(tmp_path: Path):
    bg_root = tmp_path / "backgrounds"
    front_dir = bg_root / "front_view"
    front_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (2560, 1440), (35, 110, 45)).save(front_dir / "1.png", format="PNG")

    off_webp_dir = tmp_path / "off_webp"
    off_webp_dir.mkdir(parents=True)
    for i in range(1, 5):
        Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(off_webp_dir / f"{i:04d}.webp", format="WEBP")
    off_webp_pat = str(off_webp_dir / "%04d.webp")

    tall_vis_pat = _make_dummy_seq(tmp_path / "tall_bottom_vis", count=3)
    paths = {"project_root": str(tmp_path), "background_assets_dir": str(bg_root)}
    job = {
        "fps": 30,
        "duration_sec": 3.0,
        "out_mp4": str(tmp_path / "ramp_cull.mp4"),
        "canvas": {"w": 2560, "h": 1440},
        "view": "front_view",
        "use_stadium_plate_cache": False,
        "camera": {
            "w": 1440,
            "h": 2560,
            "anim": {
                "pos": [
                    {"t": 0.0, "x": 1280.0, "y": 720.0},
                    {"t": 3.0, "x": 1280.0, "y": 720.0},
                ],
                "zoom": [
                    {"t": 0.0, "zoom": 1.2},
                    {"t": 3.0, "zoom": 2.0},
                ],
            },
        },
        "layers": [
            {
                "name": "far_offscreen_webp_player",
                "entity_id": "p_off",
                "png": off_webp_pat,
                "start_number": 1,
                "t_start": 0.0,
                "t_end": 3.0,
                "placement": {"kind": "player_bg", "scale_mul": 0.4},
                "anim": {"pos": [{"t": 0.0, "x": 50.0, "y": 720.0, "ground_y": 720.0}]},
            },
            {
                "name": "bottom_edge_tall_player",
                "entity_id": "p_tall",
                "png": tall_vis_pat,
                "start_number": 1,
                "t_start": 0.0,
                "t_end": 3.0,
                "placement": {"kind": "player_bg", "scale_mul": 0.4},
                # At zoom=1.2, viewport bottom is vy1=1320; feet at y=1600 are 280px below vy1
                # (would be clipped by old 120px margin, kept by new bottom torso margin!)
                "anim": {"pos": [{"t": 0.0, "x": 1280.0, "y": 1600.0, "ground_y": 1600.0}]},
            },
        ],
    }

    args, fg, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    # Offscreen webp sequence was culled BEFORE WebP->PNG conversion (zero seq_0000 temp dirs referenced)
    assert not any("overturbo_webp_" in str(a) for a in args)
    # Tall player whose torso reaches into the bottom of the frame is NOT clipped
    assert tall_vis_pat in args
    # Dynamic zoom ramp scales to even dimensions and clamps crop against exact per-frame
    # scaled dimensions (NOT frozen frame-0 iw-ow/ih-oh which pins crop_y=0 into the tribune!)
    assert "trunc(" in fg
    assert "iw-ow" not in fg and "ih-oh" not in fg


def test_ramp_crop_y_tracks_scorer_without_tribune_jump_from_zoom_1(tmp_path: Path):
    """Regression: zoom 1.0 -> 2.15 ramp must keep crop_y centered on scorer (never pinned to y=0 tribune)."""
    import math
    import re as _re

    fg: list[str] = []
    cam = {
        "w": 1440,
        "h": 2560,
        "anim": {
            "pos": [
                {"t": 0.0, "x": 1280.0, "y": 720.0, "ease": "linear"},
                {"t": 1.0, "x": 1300.0, "y": 760.0, "ease": "ease_in_out"},
                {"t": 1.6, "x": 1360.0, "y": 800.0, "ease": "ease_in_out"},
                {"t": 3.0, "x": 1360.0, "y": 800.0, "ease": "linear"},
            ],
            "zoom": [
                {"t": 0.0, "zoom": 1.0, "ease": "linear"},
                {"t": 1.0, "zoom": 1.0, "ease": "ease_in_out"},
                {"t": 1.6, "zoom": 2.15, "ease": "ease_in_out"},
                {"t": 3.0, "zoom": 2.15, "ease": "linear"},
            ],
        },
    }
    wcl._build_camera_filter_node(fg, "[main]", cam, w=2560, h=1440, fps=30, duration=3.0)
    ramp_lines = [line for line in fg if "eval=frame" in line]
    assert ramp_lines, "Expected a dynamic zoom ramp filter node"
    ramp_line = ramp_lines[0]
    assert "ih-oh" not in ramp_line and "iw-ow" not in ramp_line

    # Extract crop y expression and evaluate at mid-ramp t=1.35s
    m_y = _re.search(r"crop=w=1440:h=2560:x='[^']+':y='([^']+)'", ramp_line)
    assert m_y, f"Could not parse ramp crop y expr from: {ramp_line[:300]}"
    y_expr = m_y.group(1)
    env = {
        "t": 1.35,
        "PI": math.pi,
        "cos": math.cos,
        "sin": math.sin,
        "max": max,
        "min": min,
        "trunc": math.trunc,
        "sgn": lambda v: 1.0 if v > 0 else (-1.0 if v < 0 else 0.0),
    }
    crop_y_mid = float(eval(y_expr, {"__builtins__": {}}, env))
    # Mid-ramp at zoom ~1.7x, scorer y~785 must produce crop_y >> 0 (around 800..1200px), NEVER 0 (roof/tribune)!
    assert crop_y_mid > 400.0, f"Ramp crop_y collapsed toward tribune: {crop_y_mid}"


def test_freekick_wall_faces_kicker_in_side_view_home_and_away():
    """Wall camera in side_view must face the kicker (CAM_front_right for home, CAM_front_left for away)."""
    import sys as _sys

    root = Path(__file__).resolve().parents[1]
    if str(root / "engine") not in _sys.path:
        _sys.path.insert(0, str(root / "engine"))
    from pipeline.core.pitch import Pitch
    from pipeline.playbook_models import FreekickPlaybook
    from pipeline.resolvers.deadball_wall import compute_wall_geometry
    from pipeline.resolvers.freekick_timeline import build_freekick_timeline

    # 1. deadball_wall.compute_wall_geometry parity for side_view:home & side_view:away
    p_home = Pitch({"view_id": "side_view", "goal_side": "home", "canvas": {"w": 2560, "h": 1440}, "anchors": {}})
    g_home = compute_wall_geometry(
        pitch=p_home,
        ball_screen_xy=p_home.logical_to_screen(-30.0, -6.0),
        target_screen_xy=p_home.logical_to_screen(-52.5, 0.0),
        num_wall=4,
        is_front=False,
        is_away_goal=False,
    )
    assert g_home["wall_view"] == "CAM_front_right"

    p_away = Pitch({"view_id": "side_view", "goal_side": "away", "canvas": {"w": 2560, "h": 1440}, "anchors": {}})
    g_away = compute_wall_geometry(
        pitch=p_away,
        ball_screen_xy=p_away.logical_to_screen(30.0, -6.0),
        target_screen_xy=p_away.logical_to_screen(52.5, 0.0),
        num_wall=4,
        is_front=False,
        is_away_goal=True,
    )
    assert g_away["wall_view"] == "CAM_front_left"

    # 2. freekick_timeline (exact 3_side_freekick_wall case with y0 < -5.0 in side_view:home & mirrored side_view:away)
    for goal_side, expected_view in (("home", "CAM_front_right"), ("away", "CAM_front_left")):
        bg = {"view_id": "side_view", "goal_side": goal_side, "canvas": {"w": 2560, "h": 1440}, "anchors": {}}
        pt = Pitch(bg)
        pb = FreekickPlaybook(
            playbook_type="freekick",
            delivery_type="direct_shot",
            view="side_view",
            goal_side=goal_side,
            distance=19.0,
            click_x=1073.0 if goal_side == "home" else 1487.0,
            click_y=837.0,
            target="goal_right_corner",
            home_team="bayern_muenchen",
            away_team="bayer_leverkusen",
            attacking_team="bayern_muenchen",
            defending_team="bayer_leverkusen",
            cast={"shooter": "olise", "gk": "flekken", "wall": ["tapsoba", "bade", "quansah", "andrich"]},
            ambient_crowd="off",
        )
        tl = build_freekick_timeline(pb, pt, "side_view", bg)
        wall_ents = [e for e in tl.get("entities", []) if "wall" in str(e.get("entity_id", "")).lower()]
        assert wall_ents, f"Expected wall entities for side_view:{goal_side}"
        for we in wall_ents:
            views = {a.get("view") or we.get("view") for a in we.get("actions", [])}
            assert expected_view in views, f"side_view:{goal_side} expected {expected_view}, got {views}"
            assert "CAM_back_right" not in views and "CAM_back_left" not in views


def test_webp_png_cache_multiprocess_concurrent_cold_dir_has_no_permission_error_or_tmp_leftovers(tmp_path):
    """Two parallel processes converting the same cold WebP folder must never fail with WinError 5 or leave .tmp files."""
    import json as _json
    import subprocess
    import sys
    from PIL import Image

    src_dir = tmp_path / "mini_webp_seq"
    src_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, 17):
        img = Image.new("RGBA", (32, 32), (i * 10 % 255, 120, 200, 255))
        img.save(src_dir / f"{i:04d}.webp", format="WEBP")

    cache_root = tmp_path / "cache"
    worker_code = (
        "import sys; from pathlib import Path; "
        "sys.path.insert(0, r'C:\\overturbo'); sys.path.insert(0, r'C:\\overturbo\\engine'); "
        "from worker_composite_layers import _ensure_cached_webp_seq_png; "
        "dst, n = _ensure_cached_webp_seq_png(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])); "
        "print(dst, n)"
    )

    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(src_dir), "1", "16", str(cache_root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(src_dir), "1", "16", str(cache_root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out1, err1 = p1.communicate(timeout=60)
    out2, err2 = p2.communicate(timeout=60)
    assert p1.returncode == 0, f"Worker 1 failed: {err1}"
    assert p2.returncode == 0, f"Worker 2 failed: {err2}"

    seq_dirs = list(cache_root.glob("seq_*"))
    assert len(seq_dirs) == 1
    seq_dir = seq_dirs[0]

    # Zero leftover .tmp files
    tmp_files = list(seq_dir.glob("*.tmp"))
    assert tmp_files == [], f"Unexpected leftover .tmp files: {tmp_files}"

    # All 16 PNGs present and non-empty
    for i in range(1, 17):
        png_p = seq_dir / f"{i:04d}.png"
        assert png_p.is_file() and png_p.stat().st_size > 0

    # .meta.json valid and contains all 16 frame signatures
    meta_data = _json.loads((seq_dir / ".meta.json").read_text(encoding="utf-8"))
    for i in range(1, 17):
        assert f"{i:04d}" in meta_data


def test_atomic_replace_with_retry_respects_stale_overwrite_flag(tmp_path, monkeypatch):
    """On persistent PermissionError, cold writes accept valid existing dst while stale overwrites raise; tmp is always cleaned."""
    import os
    import pytest
    import worker_composite_layers as wcl

    dst = tmp_path / "0001.png"
    dst.write_bytes(b"valid-png-bytes")

    monkeypatch.setattr(wcl.time, "sleep", lambda _s: None)

    def _always_perm_err(_src, _dst):
        err = PermissionError("Access denied")
        err.winerror = 5
        raise err

    monkeypatch.setattr(os, "replace", _always_perm_err)

    # 1. Cold write (allow_existing_on_conflict=True) accepts valid existing dst and cleans tmp
    tmp1 = tmp_path / ".0001.1.tmp"
    tmp1.write_bytes(b"new-bytes")
    replaced = wcl._atomic_replace_with_retry(str(tmp1), str(dst), allow_existing_on_conflict=True, max_attempts=3)
    assert replaced is False
    assert not tmp1.exists()

    # 2. Stale overwrite (allow_existing_on_conflict=False) must NOT silently keep stale dst, and still cleans tmp
    tmp2 = tmp_path / ".0001.2.tmp"
    tmp2.write_bytes(b"updated-bytes")
    with pytest.raises(PermissionError):
        wcl._atomic_replace_with_retry(str(tmp2), str(dst), allow_existing_on_conflict=False, max_attempts=3)
    assert not tmp2.exists()
