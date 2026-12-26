"""Unit tests for opt-in OVERTURBO_COMPOSITOR=cv2 module."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from engine.pipeline.compositor_cv2 import (
    build_render_asset_summary,
    can_render_with_cv2,
    crop_to_tight_premul,
    match_scorebug_overlay_index,
    _prepare_layer_specs,
    render_scorebug_text_variants,
    resolve_layer_frame_schedule,
    should_use_cv2_compositor,
)

PROJ_ROOT = Path(__file__).resolve().parent.parent


def test_default_compositor_remains_ffmpeg(monkeypatch):
    monkeypatch.delenv("OVERTURBO_COMPOSITOR", raising=False)
    assert should_use_cv2_compositor() is False

    monkeypatch.setenv("OVERTURBO_COMPOSITOR", "ffmpeg")
    assert should_use_cv2_compositor() is False

    monkeypatch.setenv("OVERTURBO_COMPOSITOR", "cv2")
    assert should_use_cv2_compositor() is True


def test_can_render_with_cv2_rejects_unsupported_edge_cases():
    base_job = {"camera": {"w": 1080, "h": 1920}, "layers": [], "ui_elements": []}
    ok, _ = can_render_with_cv2(base_job, preview_png=False)
    assert ok is True

    ok_prev, reason_prev = can_render_with_cv2(base_job, preview_png=True)
    assert ok_prev is False and "preview_png" in reason_prev

    ok_loop, _ = can_render_with_cv2({**base_job, "stadium_mode": "loop"})
    assert ok_loop is False

    ok_cu, _ = can_render_with_cv2({**base_job, "celebration_closeup": {"enabled": True}})
    assert ok_cu is True

    ok_box, _ = can_render_with_cv2({**base_job, "ui_elements": [{"type": "drawbox"}]})
    assert ok_box is False


def test_action_playback_frame_mapping_start_number_and_3phase():
    pb_cfg = json.loads((PROJ_ROOT / "config" / "engine" / "action_playback.json").read_text(encoding="utf-8"))

    # 1. Non-looping action with start_number=18 must start at frame 18, NOT frame 1
    layer_turn = {
        "name": "player_short_receiver_turn_to_run_l_05",
        "png": "C:/overturbo/assets/actions_stylized/bayern_muenchen/home/musiala/turn_to_run_l/CAM_side_left/%04d.webp",
        "start_number": 18,
        "action_id": "turn_to_run_l",
        "t_start": 3.383,
        "t_end": 3.816,
        "loop": False,
        "placement": {"kind": "player_bg", "z_index": 3200.0},
    }
    sp_turn = resolve_layer_frame_schedule(
        layer_turn, "stylized", pb_cfg, fps=30, duration=9.86, n_frames=296,
        disk_nums_override=list(range(1, 35)),
    )
    assert sp_turn is not None
    # At f_idx = 105 (t=3.50s), k = floor((3.5 - 3.383)*30) = 3 -> frame 18 + 3 = 21
    assert sp_turn["schedule"][105] == 21
    assert 1 not in sp_turn["used_nums"]

    # 2. 3-phase pingpong action (jockey_defend) uses action_playback.resolve_phase_frames
    layer_jockey = {
        "name": "defense_corner_4_jockey_defend_02",
        "png": "C:/overturbo/assets/actions_stylized/bayer_leverkusen/away/andrich/jockey_defend/CAM_side_left/%04d.webp",
        "start_number": 1,
        "action_id": "jockey_defend",
        "t_start": 0.0,
        "t_end": 1.0,
        "loop": True,
        "placement": {"kind": "player_bg", "z_index": 3200.0},
    }
    sp_jockey = resolve_layer_frame_schedule(
        layer_jockey, "stylized", pb_cfg, fps=30, duration=2.0, n_frames=60,
        disk_nums_override=list(range(1, 25)),
    )
    assert sp_jockey is not None
    seq = [sp_jockey["schedule"][f] for f in range(30)]
    # 3-phase pingpong reverses direction rather than wrapping straight back to 1
    assert any(seq[i + 1] < seq[i] for i in range(len(seq) - 1))


def test_cv2_render_summary_ignores_trimmed_layers_but_reports_missing_assets(tmp_path: Path):
    action_dir = tmp_path / "assets" / "actions_stylized" / "demo_fc" / "home" / "player" / "idle" / "CAM_front"
    action_dir.mkdir(parents=True)
    (action_dir / "0001.webp").touch()
    valid_pattern = str(action_dir / "%04d.webp").replace("\\", "/")
    layers = [
        {
            "name": "valid_idle",
            "entity_id": "player",
            "action_id": "idle",
            "png": valid_pattern,
            "t_start": 0.0,
            "t_end": 0.8,
            "placement": {"kind": "player_bg", "z_index": 100.0},
        },
        {
            "name": "trimmed_outside_clip",
            "entity_id": "player",
            "action_id": "jog",
            "png": str(action_dir / "not_present" / "%04d.webp").replace("\\", "/"),
            "t_start": 1.1,
            "t_end": 1.5,
        },
    ]

    needed_frames, layer_specs, missing = _prepare_layer_specs(
        layers, "stylized", {}, fps=10, duration=1.0, n_frames=10
    )
    assert needed_frames
    assert [spec["name"] for spec in layer_specs] == ["valid_idle"]
    assert build_render_asset_summary(missing) == {"status": "OK", "missing_assets": []}

    missing_layer = {
        "name": "missing_jog",
        "entity_id": "player",
        "action_id": "jog",
        "png": str(action_dir / "missing" / "%04d.webp").replace("\\", "/"),
        "t_start": 0.2,
        "t_end": 0.7,
    }
    _needed, _specs, missing = _prepare_layer_specs(
        [missing_layer], "stylized", {}, fps=10, duration=1.0, n_frames=10
    )
    summary = build_render_asset_summary(missing)
    assert summary["status"] == "DEGRADED"
    assert summary["missing_assets"] == [{
        "layer": "missing_jog",
        "entity_id": "player",
        "action_id": "jog",
        "src": missing_layer["png"],
    }]


def test_scorebug_drawtext_metadata_match_and_rendering():
    ui_specs = [
        {
            "sub_type": "creator_scorebug_base",
            "src": "C:/overturbo/assets/ui/broadcast_pack/cache/sb_v3_bayern_muenchen_FCB_bayer_leverkusen_B04_stylized/%04d.png",
            "x": 200, "y": 220, "w": 1040, "h": 124,
        },
        {
            "sub_type": "goal_lower_third",
            "src": "C:/overturbo/assets/ui/broadcast_pack/cache/lt_v3_test/%04d.png",
            "x": 73, "y": 1946, "w": 1146, "h": 249,
        },
    ]
    drawtexts = [
        {"type": "drawtext", "sub_type": "creator_clock", "fontfile": "", "text": "%{eif\\:floor((4440+t)/60)\\:d\\:2}\\:%{eif\\:floor(4440+t-60*floor((4440+t)/60))\\:d\\:2}", "fontcolor": "white", "fontsize": "32", "x": "305-(text_w/2)", "y": "279-(text_h/2)"},
        {"type": "drawtext", "sub_type": "home_score", "fontfile": "", "text": "2", "fontcolor": "white", "fontsize": "42", "x": "689-(text_w/2)", "y": "279-(text_h/2)", "enable": "lt(t, 5.356)"},
        {"type": "drawtext", "sub_type": "home_score", "fontfile": "", "text": "3", "fontcolor": "white", "fontsize": "42", "x": "689-(text_w/2)", "y": "279-(text_h/2)", "enable": "gte(t, 5.356)"},
    ]
    idx = match_scorebug_overlay_index(ui_specs, drawtexts)
    assert idx == 0

    # Render variants onto a synthetic opaque scorebug strip and confirm before/after goal flip differ
    base_bgra = np.zeros((124, 1040, 4), dtype=np.uint8)
    base_bgra[10:114, 20:1020, :3] = 20
    base_bgra[10:114, 20:1020, 3] = 255
    base_fr = crop_to_tight_premul(base_bgra, pad=0)
    variants, t_flip = render_scorebug_text_variants(base_fr, 200, 220, drawtexts, duration=6.0)
    assert abs(t_flip - 5.356) < 1e-3
    assert (1, False) in variants and (1, True) in variants
    # Drawn white pixels must differ from solid dark base AND differ between score '2' and '3'
    assert not np.array_equal(variants[(1, False)].bgra_premul, base_fr.bgra_premul)
    assert not np.array_equal(variants[(1, False)].bgra_premul, variants[(1, True)].bgra_premul)


def test_roi_crop_bounds_and_empty_frame_skip():
    # Empty fully-transparent image -> is_empty=True
    empty = np.zeros((200, 300, 4), dtype=np.uint8)
    fr_empty = crop_to_tight_premul(empty, pad=2)
    assert fr_empty.is_empty is True

    # Non-transparent patch at [50:90, 100:160]
    img = np.zeros((200, 300, 4), dtype=np.uint8)
    img[50:90, 100:160, 0] = 200
    img[50:90, 100:160, 3] = 128
    fr = crop_to_tight_premul(img, pad=2)
    assert fr.is_empty is False
    assert (fr.x0, fr.y0) == (98, 48)
    assert fr.bgra_premul.shape == (44, 64, 4)
    # Premultiplied BGR channel ~ 200 * 128 / 255 ≈ 100
    assert 98 <= int(fr.bgra_premul[5, 5, 0]) <= 102


def test_celebrate_signature_siuu_framing_clears_scorebug_and_side_edges():
    from engine.pipeline.core.celebration_closeup import (
        CLOSEUP_ACTION_OVERRIDES,
        compute_closeup_crop_and_placement,
    )

    # Measured 74-frame union bbox across kane/buelter/daka/jeong: x=[342..742], y=[293..830]
    union_bbox = (342, 293, 742, 830)
    stand_bbox = (430, 355, 610, 775)
    for out_w, out_h in ((1080, 1920), (1440, 2560)):
        f = compute_closeup_crop_and_placement(
            img_w=1024,
            img_h=1080,
            bbox=union_bbox,
            out_w=out_w,
            out_h=out_h,
            is_native_closeup=False,
            action_id="celebrate_signature_siuu",
            stand_bbox=stand_bbox,
        )
        # Full body + outstretched arms stay inside left and right edges
        margin_x = int(round(out_w * 0.02))
        assert f["overlay_x"] >= margin_x, f"Left margin too tight ({out_w}x{out_h}): {f}"
        assert f["overlay_x"] + f["scaled_w"] <= out_w - margin_x, f"Right edge clipped ({out_w}x{out_h}): {f}"

        # Jump apex (by0=293) stays cleanly below top scorebug bottom (~13.4% of out_h)
        scale = f["scaled_h"] / float(f["crop_h"])
        apex_y = f["overlay_y"] + (union_bbox[1] - f["crop_y"]) * scale
        assert apex_y >= out_h * 0.155, f"Siuu jump apex clips scorebug ({out_w}x{out_h}): apex_y={apex_y:.1f}px ({f})"

    # celebrate_bow skips side-profile windup and avoids 2s static hold tail
    bow_ov = CLOSEUP_ACTION_OVERRIDES["celebrate_bow"]
    assert float(bow_ov["skip_sec"]) >= 0.8
    assert float(bow_ov["closeup_duration_sec"]) <= 3.0


def test_portrait_916_ssot_1080x1920_and_cache_isolation(tmp_path: Path):
    from PIL import Image
    from config.path_resolver import load_paths_config
    from engine.pipeline.core.celebration_closeup import (
        WIPE_NUM_FRAMES,
        get_or_create_broadcast_wipe_seq,
        render_closeup_scorer_card,
        resolve_or_generate_closeup_bg,
    )

    # 1. SSOT render_profiles['9:16'] is (1080, 1920); '16:9' remains (2560, 1440)
    paths_cfg = load_paths_config(PROJ_ROOT / "config" / "paths_config.json")
    assert paths_cfg["render_profiles"]["9:16"] == {"w": 1080, "h": 1920}
    assert paths_cfg["render_profiles"]["16:9"] == {"w": 2560, "h": 1440}

    # 2. BG, Wipe, and Card produce exact 1080x1920 assets & ignore stale 1440x2560 cache files
    bg_cache = tmp_path / "bg_cache"
    bg_cache.mkdir()
    stale_bg = bg_cache / "bokeh_bayern_muenchen_1080x1920.png"
    Image.new("RGB", (1440, 2560), (255, 0, 0)).save(stale_bg)
    bg_p, _ = resolve_or_generate_closeup_bg(
        PROJ_ROOT / "assets", PROJ_ROOT, "bayern_muenchen", aspect_ratio="9:16", cache_dir=bg_cache
    )
    assert Image.open(bg_p).size == (1080, 1920)

    wipe_cache = tmp_path / "wipe_cache"
    wipe_pat = get_or_create_broadcast_wipe_seq(
        PROJ_ROOT / "assets", PROJ_ROOT, "bayern_muenchen", aspect_ratio="9:16", cache_dir=wipe_cache
    )
    assert "1080x1920" in str(wipe_pat)
    last_w = Path(str(wipe_pat).replace("%04d", f"{WIPE_NUM_FRAMES:04d}"))
    assert Image.open(last_w).size == (1080, 1920)

    card_p, cx, cy = render_closeup_scorer_card(
        PROJ_ROOT / "assets", PROJ_ROOT,
        scorer_name="HARRY KANE", number=9, club_id="bayern_muenchen",
        score_display="1 : 0", minute_str="64'", distance_m=18.2,
        finish_label="TOR", brand_tag="@OVERTURBO", aspect_ratio="9:16",
        out_path=tmp_path / "card_1080.png",
    )
    cw, ch = Image.open(card_p).size
    assert cw == 930 and ch == 214
    assert cx >= 0 and cx + cw <= 1080 and cy + ch <= 1650


def test_resolve_pos_rejects_unknown_dict_and_carry_fallback_is_goal_aware():
    from types import SimpleNamespace
    from engine.pipeline.resolvers.open_play.state import (
        default_attack_step_target,
        resolve_pos_to_screen,
    )

    with pytest.raises(ValueError, match="Unsupported position dict keys"):
        resolve_pos_to_screen({"logical_x": -22.0, "logical_y": -6.0}, None, (1280.0, 720.0))

    # Empty dict still falls back cleanly; valid screen dict works
    assert resolve_pos_to_screen({}, None, (1280.0, 720.0)) == (1280.0, 720.0)
    assert resolve_pos_to_screen({"x": 500.0, "y": 600.0}, None, (1280.0, 720.0)) == (500.0, 600.0)

    # Goal-aware side_view fallback: home goal (left) -> target_x < start_x; away goal (right) -> target_x > start_x
    tgt_home = default_attack_step_target((1280.0, 720.0), SimpleNamespace(is_front=False, is_away_goal=False))
    tgt_away = default_attack_step_target((1280.0, 720.0), SimpleNamespace(is_front=False, is_away_goal=True))
    assert tgt_home[0] < 1280.0 and tgt_away[0] > 1280.0


def test_clamped_closeup_celebrations_stay_inside_1080x1920_safe_margins():
    from engine.pipeline.core.celebration_closeup import (
        CLOSEUP_ACTION_OVERRIDES,
        compute_closeup_crop_and_placement,
        compute_sprite_alpha_bbox,
    )

    kane_root = PROJ_ROOT / "assets" / "actions_stylized" / "bayern_muenchen" / "home" / "kane"
    for act in (
        "celebrate_breakdance",
        "celebrate_muskle",
        "celebrate_signature_siuu",
        "celebrate_bow",
        "silly_jump_celebrate",
    ):
        adir = kane_root / act / "CAM_front"
        if not adir.is_dir():
            continue
        fs = sorted(adir.glob("*.webp"))
        ov = CLOSEUP_ACTION_OVERRIDES.get(act) or {}
        f0 = min(len(fs) - 1, int(round(float(ov.get("skip_sec", 0.55)) * 30)))
        f1 = min(len(fs), f0 + max(1, int(round(float(ov.get("closeup_duration_sec", 2.20)) * 30 * 0.85))))
        vis_fs = fs[f0:f1] if f1 > f0 else fs
        iw, ih, bbox = compute_sprite_alpha_bbox(vis_fs)
        _, _, sb = compute_sprite_alpha_bbox([vis_fs[0]])
        fr = compute_closeup_crop_and_placement(iw, ih, bbox, 1080, 1920, False, act, sb)
        sc = fr["scaled_h"] / float(fr["crop_h"])
        vis_x0 = fr["overlay_x"] + (bbox[0] - fr["crop_x"]) * sc
        vis_x1 = fr["overlay_x"] + (bbox[2] - fr["crop_x"]) * sc
        vis_y0 = fr["overlay_y"] + (bbox[1] - fr["crop_y"]) * sc
        vis_y1 = fr["overlay_y"] + (bbox[3] - fr["crop_y"]) * sc
        assert vis_x0 >= 24.0, f"{act} left edge clipped: vis_x0={vis_x0:.1f}"
        assert vis_x1 <= 1056.0, f"{act} right edge clipped: vis_x1={vis_x1:.1f}"
        assert vis_y0 >= 260.0, f"{act} clips scorebug: vis_y0={vis_y0:.1f}"
        if act == "celebrate_muskle":
            # Anchored closer to Scorer Card (pos_y~1358) without floating gap
            assert vis_y1 >= 1200.0, f"celebrate_muskle floats too high above Scorer Card: vis_y1={vis_y1:.1f}"
        if act == "celebrate_breakdance":
            # Entire breakdance sprite fits cleanly between scorebug (260) and Scorer Card (1358)
            assert vis_y1 <= 1358.0, f"celebrate_breakdance overlaps Scorer Card: vis_y1={vis_y1:.1f}"


def test_live_watcher_defaults_cv2_and_catalog_sha_with_ffmpeg_rollback(monkeypatch, tmp_path):
    from engine.pipeline.core.live_watcher import (
        DEFAULT_EXPECT_CATALOG_SHA,
        DEFAULT_LIVE_COMPOSITOR,
        LiveWatcherConfig,
        LiveMatchdayWatcher,
    )

    cfg = LiveWatcherConfig().normalized()
    assert cfg.compositor == DEFAULT_LIVE_COMPOSITOR == "cv2"
    assert cfg.expect_catalog_sha == DEFAULT_EXPECT_CATALOG_SHA == "75bf2217fac8"

    # Explicit config rollback to ffmpeg works when env is unset
    monkeypatch.delenv("OVERTURBO_COMPOSITOR", raising=False)
    cfg_ff = LiveWatcherConfig(compositor="ffmpeg").normalized()
    assert cfg_ff.compositor == "ffmpeg"

    # Env OVERTURBO_COMPOSITOR=ffmpeg overrides the default cv2 in _default_render_item
    watcher = LiveMatchdayWatcher(
        config=LiveWatcherConfig(),
        project_root=PROJ_ROOT,
        state_file=tmp_path / "inbox.json",
    )
    captured_env = {}

    class _DummyProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def _fake_run(cmd, cwd=None, env=None, **kwargs):
        captured_env.update(env or {})
        out_mp4 = tmp_path / "out.mp4"
        out_mp4.write_bytes(b"mp4")
        return _DummyProc()

    monkeypatch.setattr("engine.pipeline.core.live_watcher.subprocess.run", _fake_run)
    monkeypatch.setattr(
        "pipeline.playbook_to_timeline.generate_timeline_from_playbook",
        lambda pb: {"view_id": "front_view", "duration_sec": 3.0, "entities": []},
    )
    monkeypatch.setattr(
        "pipeline.timeline_to_composite.generate_composite_job",
        lambda tl, pcfg: {"layers": []},
    )

    # 1. Default without env -> cv2
    monkeypatch.delenv("OVERTURBO_COMPOSITOR", raising=False)
    watcher._default_render_item({"type": "open_play"}, tmp_path / "out.mp4")
    assert captured_env.get("OVERTURBO_COMPOSITOR") == "cv2"

    # 2. Rollback via env -> ffmpeg overrides default cv2
    captured_env.clear()
    monkeypatch.setenv("OVERTURBO_COMPOSITOR", "ffmpeg")
    watcher._default_render_item({"type": "open_play"}, tmp_path / "out.mp4")
    assert captured_env.get("OVERTURBO_COMPOSITOR") == "ffmpeg"


def test_postpass_encoder_qsv_default_fallback_and_env_rollback(monkeypatch, tmp_path):
    import engine.pipeline.core.celebration_closeup as cc

    # Prepare minimal fake part1 mp4 and stubbed sprite/bg/card so only the FFmpeg encoder loop runs
    p1 = tmp_path / "part1.mp4"
    p1.write_bytes(b"fake_p1")
    fake_spr = tmp_path / "0001.webp"
    fake_spr.write_bytes(b"spr")
    fake_bg = tmp_path / "bg.png"
    fake_bg.write_bytes(b"bg")
    fake_card = tmp_path / "card.png"
    fake_card.write_bytes(b"card")

    monkeypatch.setattr(cc, "resolve_scorer_closeup_sprite", lambda *a, **k: {
        "pattern": str(tmp_path / "%04d.webp"),
        "start_number": 1,
        "frame_count": 30,
        "camera": "CAM_front",
        "action_id": "celebrate_muskle",
        "is_native_closeup": False,
        "sample_files": [fake_spr],
    })
    monkeypatch.setattr(cc, "compute_sprite_alpha_bbox", lambda *a, **k: (1024, 1080, (350, 260, 680, 780)))
    monkeypatch.setattr(cc, "resolve_or_generate_closeup_bg", lambda *a, **k: (fake_bg, False))
    monkeypatch.setattr(cc, "render_closeup_scorer_card", lambda *a, **k: (fake_card, 80, 1358))

    job = {
        "fps": 30,
        "celebration_closeup": {
            "enabled": True,
            "out_w": 1080,
            "out_h": 1920,
            "t_cut": 2.0,
            "closeup_duration_sec": 2.0,
            "transition": "cut",
            "club_id": "bayern_muenchen",
            "kit_id": "home",
            "scorer_id": "kane",
            "use_animated_lower_third": False,
            "keep_scorebug_in_closeup": False,
        },
    }
    paths = {"project_root": str(PROJ_ROOT), "assets_root": str(PROJ_ROOT / "assets")}

    class _Res:
        def __init__(self, rc, stderr=""):
            self.returncode = rc
            self.stderr = stderr
            self.stdout = ""

    # 1. Default -> h264_qsv succeeds on first attempt
    calls = []
    def _run_qsv_ok(cmd, **kw):
        calls.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"qsv_out")
        return _Res(0)

    monkeypatch.delenv("OVERTURBO_POSTPASS_ENCODER", raising=False)
    monkeypatch.setattr(cc.subprocess, "run", _run_qsv_ok)
    r1 = cc.apply_celebration_closeup_postpass("ffmpeg", str(p1), job, paths)
    assert r1["encoder_used"] == "h264_qsv"
    assert r1["encoder_fallback"] is None
    assert len(calls) == 1 and "h264_qsv" in calls[0]

    # 2. Automatic fallback: h264_qsv fails -> retries with libx264
    calls.clear()
    def _run_qsv_fail_then_x264(cmd, **kw):
        calls.append(list(cmd))
        if "h264_qsv" in cmd:
            return _Res(1, "No QSV device")
        Path(cmd[-1]).write_bytes(b"x264_out")
        return _Res(0)

    monkeypatch.setattr(cc.subprocess, "run", _run_qsv_fail_then_x264)
    r2 = cc.apply_celebration_closeup_postpass("ffmpeg", str(p1), job, paths)
    assert r2["encoder_used"] == "libx264"
    assert r2["encoder_fallback"] and "h264_qsv" in r2["encoder_fallback"]
    assert len(calls) == 2 and "h264_qsv" in calls[0] and "libx264" in calls[1]

    # 3. Explicit rollback via env OVERTURBO_POSTPASS_ENCODER=libx264
    calls.clear()
    monkeypatch.setenv("OVERTURBO_POSTPASS_ENCODER", "libx264")
    monkeypatch.setattr(cc.subprocess, "run", _run_qsv_ok)
    r3 = cc.apply_celebration_closeup_postpass("ffmpeg", str(p1), job, paths)
    assert r3["encoder_used"] == "libx264"
    assert len(calls) == 1 and "libx264" in calls[0]


def test_live_watcher_preflight_build_reuse_and_degraded_gate(monkeypatch, tmp_path):
    from engine.pipeline.core.live_watcher import LiveMatchdayWatcher, LiveWatcherConfig
    from engine.pipeline.core.preflight_audit import PreflightReport

    watcher = LiveMatchdayWatcher(
        config=LiveWatcherConfig(mode="auto_render"),
        project_root=PROJ_ROOT,
        state_file=tmp_path / "inbox.json",
    )

    counts = {"tl": 0, "comp": 0}
    def _fake_tl(pb):
        counts["tl"] += 1
        return {"view_id": "front_view", "duration_sec": 3.0, "entities": []}

    def _fake_comp(tl, pcfg):
        counts["comp"] += 1
        return {"layers": [], "out_mp4": ""}

    monkeypatch.setattr("pipeline.playbook_to_timeline.generate_timeline_from_playbook", _fake_tl)
    monkeypatch.setattr("pipeline.timeline_to_composite.generate_composite_job", _fake_comp)
    monkeypatch.setattr(
        "engine.pipeline.core.preflight_audit.audit_scene_artifacts",
        lambda **kw: PreflightReport(catalog_sha="75bf2217fac8"),
    )

    class _ProcDegraded:
        returncode = 0
        stdout = '[COMPOSITE_SUMMARY] {"status": "DEGRADED", "missing_assets": [{"layer": "player_kane_idle", "src": "missing.webp"}]}\nCOMPOSITE DEGRADED (missing_assets=1)\n'
        stderr = ""

    def _fake_sub(cmd, **kw):
        job_path = Path(cmd[cmd.index("--job") + 1])
        job_data = json.loads(job_path.read_text(encoding="utf-8"))
        out_p = Path(job_data["out_mp4"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"mp4")
        return _ProcDegraded()

    monkeypatch.setattr("engine.pipeline.core.live_watcher.subprocess.run", _fake_sub)

    watcher.inbox["item_deg"] = {
        "item_id": "item_deg",
        "fixture_id": 2025,
        "minute": "42'",
        "scorer_name": "Kane",
        "status": "READY",
        "hydration": {"playbook": {"type": "open_play", "face_mode": "stylized"}},
    }

    url = watcher._render_inbox_item_sync("item_deg", auto_triggered=True)
    assert url is not None
    # Preflight build was reused: only 1x timeline + 1x composite build!
    assert counts == {"tl": 1, "comp": 1}, f"Expected single build via preflight reuse, got {counts}"

    # Post-render DEGRADED must trigger needs_approval=True + COMPOSITOR_DEGRADED reason
    it = watcher.inbox["item_deg"]
    assert it["compositor_status"] == "DEGRADED"
    assert len(it["missing_assets"]) == 1
    assert it["needs_approval"] is True
    assert "COMPOSITOR_DEGRADED" in str(it.get("approval_reason") or "")
    assert "player_kane_idle" in str(it.get("approval_reason") or "")

    # Direct call without prebuilt still builds cleanly
    watcher._default_render_item({"type": "open_play", "face_mode": "stylized"}, tmp_path / "direct.mp4")
    assert counts == {"tl": 2, "comp": 2}


def test_api_run_and_stream_defaults_to_cv2_and_respects_ffmpeg_rollback(monkeypatch):
    import asyncio
    import io
    from api import main as api_main

    captured_envs: list[dict] = []

    class _FakeProc:
        def __init__(self, cmd, stdout=None, stderr=None, env=None, bufsize=1):
            captured_envs.append(dict(env or {}))
            self.stdout = io.BytesIO(b"")
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(api_main.subprocess, "Popen", _FakeProc)

    # 1. Unset -> defaults to cv2 for UI/API subprocesses
    monkeypatch.delenv("OVERTURBO_COMPOSITOR", raising=False)
    asyncio.run(api_main.run_and_stream(["python", "-V"], "job_cv2", "TestStep"))
    assert captured_envs[-1].get("OVERTURBO_COMPOSITOR") == "cv2"

    # 2. Explicit rollback OVERTURBO_COMPOSITOR=ffmpeg -> preserved
    monkeypatch.setenv("OVERTURBO_COMPOSITOR", "ffmpeg")
    asyncio.run(api_main.run_and_stream(["python", "-V"], "job_ff", "TestStep"))
    assert captured_envs[-1].get("OVERTURBO_COMPOSITOR") == "ffmpeg"

    # 3. FFmpeg overlay coordinate expressions (e.g. act3 REPLAY badge 'W-w-56')
    from engine.pipeline.compositor_cv2 import _eval_ui_coord, layer_needs_shadow
    assert _eval_ui_coord("W-w-56", 1080, 1920, 220, 64) == 804
    assert _eval_ui_coord("(W-w)/2", 1080, 1920, 200, 64) == 440
    assert _eval_ui_coord(42, 1080, 1920, 200, 64) == 42

    # 4. Player/GK/ball shadows stay enabled; center-anchored badges & contact shadows never cast player shadows
    assert layer_needs_shadow("player_bg", "away_intro_0", "away_intro_0_gk_idle_00", {"z_index": 2364.0}, True) is True
    assert layer_needs_shadow("prop_bg", "ball", "ball_0", {"z_index": 3500.0}, True) is True
    assert layer_needs_shadow("", "", "badge_away_0", {"anchor": "center", "z_index": 5000.0}, False) is False
    assert layer_needs_shadow("", "", "contact_shadow_away_0", {"anchor": "center", "z_index": 1950.0}, False) is False
    assert layer_needs_shadow("fullscreen", "", "bg_goal_frame_front_view", {"z_index": 1950.0}, False) is False


def test_drawbox_fill_alpha_enable_and_honest_ffmpeg_fallback():
    from engine.pipeline.compositor_cv2 import (
        blend_drawbox_bgr,
        is_ui_enable_active,
        parse_drawbox_color,
        parse_ui_enable_window,
    )

    base_job = {"camera": {"w": 1920, "h": 1080}, "layers": []}
    valid_box = {
        "type": "drawbox",
        "x": "(W-700)/2",
        "y": "150",
        "w": "700",
        "h": "120",
        "color": "black@0.5",
        "t": "fill",
        "enable": "between(t,0.5,10.0)",
    }
    ok, reason = can_render_with_cv2({**base_job, "ui_elements": [valid_box]})
    assert ok is True, reason

    # Hex color + alpha + gte enable
    hex_box = {**valid_box, "color": "#1B7F49@0.95", "enable": "gte(t,2.0)"}
    assert can_render_with_cv2({**base_job, "ui_elements": [hex_box]})[0] is True

    # Honest fallback on unsupported thickness, unknown param, unknown enable, or unknown filter
    assert can_render_with_cv2({**base_job, "ui_elements": [{**valid_box, "t": "4"}]})[0] is False
    assert can_render_with_cv2({**base_job, "ui_elements": [{**valid_box, "replace": 1}]})[0] is False
    assert can_render_with_cv2({**base_job, "ui_elements": [{**valid_box, "enable": "sin(t)"}]})[0] is False
    assert can_render_with_cv2({**base_job, "ui_elements": [{"type": "drawgrid"}]})[0] is False

    # Color parsing + alpha blending math
    b, g, r, a = parse_drawbox_color("black@0.5")
    assert (b, g, r, a) == (0, 0, 0, 0.5)
    b2, g2, r2, a2 = parse_drawbox_color("#1B7F49@0.95")
    assert (b2, g2, r2) == (0x49, 0x7F, 0x1B) and abs(a2 - 0.95) < 1e-6

    frame = np.full((100, 100, 3), 200, dtype=np.uint8)
    blend_drawbox_bgr(frame, 10, 20, 30, 40, (0, 0, 0), 0.5)
    assert tuple(frame[30, 20]) == (100, 100, 100)
    assert tuple(frame[5, 5]) == (200, 200, 200)

    # Temporal enable window evaluation
    win = parse_ui_enable_window("between(t,0.5,10.0)")
    assert is_ui_enable_active(win, 0.49) is False
    assert is_ui_enable_active(win, 0.50) is True
    assert is_ui_enable_active(win, 5.00) is True
    assert is_ui_enable_active(win, 10.01) is False


def test_cv2_face_mode_photo_default_does_not_break_existing_stylized_sprites(tmp_path: Path):
    """When face_mode defaults to 'photo' on a composite job with existing actions_stylized/* paths,
    valid sprites must NOT be dropped as false DEGRADED missing_assets; genuinely missing files still report DEGRADED."""
    from PIL import Image
    from engine.pipeline.compositor_cv2 import _prepare_layer_specs, build_render_asset_summary

    styl_dir = tmp_path / "assets" / "actions_stylized" / "borussia_dortmund" / "gk_home" / "kobel" / "gk_idle" / "CAM_front"
    styl_dir.mkdir(parents=True)
    for fi in (1, 2, 3):
        Image.new("RGBA", (32, 32), (255, 255, 255, 255)).save(styl_dir / f"{fi:04d}.webp", "WEBP")

    valid_layer = {
        "name": "player_gk_gk_idle_00",
        "entity_id": "player_gk",
        "action_id": "gk_idle",
        "src": {"type": "webp_seq", "pattern": (styl_dir / "%04d.webp").as_posix(), "start_number": 1},
        "t_start": 0.0,
        "t_end": 1.0,
        "placement": {"kind": "player_bg", "z_index": 2000.0},
    }
    # 1. Valid stylized path with face_mode="photo" (no actions/ dir on disk) -> OK, 0 missing_assets
    _, specs_ok, miss_ok = _prepare_layer_specs([valid_layer], "photo", {}, 30, 1.0, 30)
    summary_ok = build_render_asset_summary(miss_ok)
    assert summary_ok["status"] == "OK"
    assert summary_ok["missing_assets"] == []
    assert len(specs_ok) == 1

    # 2. Genuinely missing sprite path -> DEGRADED with entry
    missing_layer = {
        "name": "player_ghost_missing_00",
        "entity_id": "player_ghost",
        "action_id": "idle",
        "src": {"type": "webp_seq", "pattern": (tmp_path / "assets" / "actions_stylized" / "missing_club" / "home" / "nobody" / "idle" / "CAM_front" / "%04d.webp").as_posix(), "start_number": 1},
        "t_start": 0.0,
        "t_end": 1.0,
        "placement": {"kind": "player_bg", "z_index": 2000.0},
    }
    _, _, miss_bad = _prepare_layer_specs([valid_layer, missing_layer], "photo", {}, 30, 1.0, 30)
    summary_bad = build_render_asset_summary(miss_bad)
    assert summary_bad["status"] == "DEGRADED"
    assert len(summary_bad["missing_assets"]) == 1
    assert summary_bad["missing_assets"][0]["layer"] == "player_ghost_missing_00"


