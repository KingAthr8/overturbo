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
from engine.pipeline.core.celebration_closeup import (
    CLOSEUP_DURATION_SEC,
    WIPE_NUM_FRAMES,
    WIPE_PEAK_FRAME_IDX,
    apply_celebration_closeup_postpass,
    build_celebration_closeup_job_config,
    compute_closeup_crop_and_placement,
    compute_sprite_alpha_bbox,
    get_or_create_broadcast_wipe_seq,
    render_closeup_scorer_card,
    resolve_or_generate_closeup_bg,
    resolve_scorer_closeup_sprite,
)
from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.timeline_to_composite import generate_composite_job
from engine.worker_composite_layers import mix_audio_into_video


def _make_dummy_sprite(path: Path, size=(1024, 1080), box=(400, 350, 620, 760)):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    for x in range(box[0], box[2]):
        for y in range(box[1], box[3]):
            im.putpixel((x, y), (220, 30, 30, 255))
    im.save(path)


def test_cam_closeup_takes_priority_over_cam_front_fallback(tmp_path):
    mock_assets = tmp_path / "assets"
    front_dir = mock_assets / "actions" / "vfb_stuttgart" / "away" / "fuehrich" / "raise_arms" / "CAM_front"
    _make_dummy_sprite(front_dir / "0001.png")

    # 1. Without CAM_closeup -> falls back cleanly to CAM_front
    res_fb = resolve_scorer_closeup_sprite(mock_assets, "vfb_stuttgart", "away", "fuehrich", face_mode="photo")
    assert res_fb is not None
    assert res_fb["camera"] == "CAM_front"
    assert res_fb["is_native_closeup"] is False

    img_w, img_h, bbox = compute_sprite_alpha_bbox(res_fb["sample_files"])
    framing_fb = compute_closeup_crop_and_placement(img_w, img_h, bbox, 1440, 2560, is_native_closeup=False)
    # Waist-up crop is shorter than full body height & scaled moderately
    assert framing_fb["crop_h"] < (bbox[3] - bbox[1])
    assert framing_fb["scaled_w"] <= int(1440 * 0.94)

    # 2. Once CAM_closeup exists -> CAM_closeup strictly wins!
    closeup_dir = mock_assets / "actions" / "vfb_stuttgart" / "away" / "fuehrich" / "raise_arms" / "CAM_closeup"
    _make_dummy_sprite(closeup_dir / "0001.png", size=(1080, 1080), box=(180, 120, 900, 1020))

    res_native = resolve_scorer_closeup_sprite(mock_assets, "vfb_stuttgart", "away", "fuehrich", face_mode="photo")
    assert res_native is not None
    assert res_native["camera"] == "CAM_closeup"
    assert res_native["is_native_closeup"] is True


def test_closeup_upper_third_stand_head_top_geometry():
    out_w, out_h = 1440, 2560
    union_bb = (345, 347, 650, 761)
    stand_bb = (441, 411, 598, 732)
    f = compute_closeup_crop_and_placement(
        1024, 1080, union_bb, out_w, out_h, is_native_closeup=False, action_id="raise_arms", stand_bbox=stand_bb
    )
    scale = f["scaled_h"] / float(f["crop_h"])
    stand_head_top_y = f["overlay_y"] + (stand_bb[1] - f["crop_y"]) * scale
    scaled_stand_h = (stand_bb[3] - stand_bb[1]) * scale
    assert 0.18 * out_h <= stand_head_top_y <= 0.23 * out_h, (
        f"Expected stand head_top_y in [18%, 23%] of frame_h, got {stand_head_top_y / out_h:.3f}"
    )
    assert 0.84 * out_h <= scaled_stand_h <= 0.90 * out_h, (
        f"Expected scaled stand height in [84%, 90%] of frame_h, got {scaled_stand_h / out_h:.3f}"
    )

    # Jump celebration still respects top guardrail (>= 13% below scorebug)
    jump_union_bb = (338, 266, 687, 763)
    jump_stand_bb = (410, 347, 610, 760)
    fj = compute_closeup_crop_and_placement(
        1024, 1080, jump_union_bb, out_w, out_h, is_native_closeup=False, action_id="silly_jump_celebrate", stand_bbox=jump_stand_bb
    )
    scale_j = fj["scaled_h"] / float(fj["crop_h"])
    jump_apex_top_y = fj["overlay_y"] + (jump_union_bb[1] - fj["crop_y"]) * scale_j
    assert jump_apex_top_y >= 0.13 * out_h - 2.0


def test_closeup_bg_custom_slot_priority_and_bokeh_fallback_dimensions(tmp_path):
    cache_dir = tmp_path / "cache_bg"

    # 1. Fallback Bokeh Backdrop (when assets/backgrounds/closeup/ does not exist)
    mock_assets_no_custom = tmp_path / "assets_fb"
    (mock_assets_no_custom / "backgrounds" / "front_view").mkdir(parents=True, exist_ok=True)
    # Copy real front_view/1.png or synthesize a tiny stadium stand image
    real_front = PROJECT_ROOT / "assets" / "backgrounds" / "front_view" / "1.png"
    if real_front.is_file():
        shutil.copy2(real_front, mock_assets_no_custom / "backgrounds" / "front_view" / "1.png")
    else:
        Image.new("RGB", (640, 360), (40, 80, 40)).save(mock_assets_no_custom / "backgrounds" / "front_view" / "1.png")

    bg_916, custom_916 = resolve_or_generate_closeup_bg(
        mock_assets_no_custom, PROJECT_ROOT, "vfb_stuttgart", aspect_ratio="9:16", cache_dir=cache_dir
    )
    assert custom_916 is False
    assert Image.open(bg_916).size == (1080, 1920)

    bg_169, custom_169 = resolve_or_generate_closeup_bg(
        mock_assets_no_custom, PROJECT_ROOT, "vfb_stuttgart", aspect_ratio="16:9", cache_dir=cache_dir
    )
    assert custom_169 is False
    assert Image.open(bg_169).size == (2560, 1440)

    # 2. Custom slot under assets/backgrounds/closeup/ takes strict priority!
    custom_dir = mock_assets_no_custom / "backgrounds" / "closeup"
    custom_dir.mkdir(parents=True, exist_ok=True)
    custom_916_src = custom_dir / "vfb_stuttgart_916.png"
    Image.new("RGB", (1080, 1920), (15, 25, 45)).save(custom_916_src)

    bg_slot, used_custom = resolve_or_generate_closeup_bg(
        mock_assets_no_custom, PROJECT_ROOT, "vfb_stuttgart", aspect_ratio="9:16", cache_dir=cache_dir
    )
    assert used_custom is True
    assert bg_slot == custom_916_src
    assert Image.open(bg_slot).size == (1080, 1920)


@pytest.mark.slow
def test_broadcast_wipe_peak_hard_cut_and_seamless_audio(tmp_path):
    # 1. Verify Wipe peak frame 0006 is 100% opaque across all corners & center
    wipe_pat = get_or_create_broadcast_wipe_seq(
        PROJECT_ROOT / "assets",
        PROJECT_ROOT,
        "vfb_stuttgart",
        aspect_ratio="9:16",
        cache_dir=tmp_path / "wipe_cache",
    )
    peak_file = Path(str(wipe_pat).replace("%04d", f"{WIPE_PEAK_FRAME_IDX + 1:04d}"))
    assert peak_file.is_file()
    with Image.open(peak_file) as pim:
        assert pim.size == (1080, 1920)
        alpha = pim.getchannel("A")
        assert alpha.getextrema() == (255, 255), "Wipe peak frame must cover 100% of the viewport opaquely"

    # 2. Verify Scorer Card renders cleanly inside 9:16 TikTok/Reels safe zone (1080x1920)
    card_p, cx, cy = render_closeup_scorer_card(
        PROJECT_ROOT / "assets",
        PROJECT_ROOT,
        scorer_name="CHRIS FÜHRICH",
        number=27,
        club_id="vfb_stuttgart",
        score_display="1 : 0",
        minute_str="46'",
        distance_m=11.4,
        finish_label="TOR",
        brand_tag="@OVERTURBO",
        aspect_ratio="9:16",
        out_path=tmp_path / "card.png",
    )
    assert card_p.is_file()
    cw, ch = Image.open(card_p).size
    assert cx >= 0 and cx + cw <= 1080, "Scorer card must stay inside 1080px horizontal bounds"
    assert cy + ch <= 1650, "Scorer card must leave safe margin at bottom of 1080x1920 frame"

    # 3. End-to-end fast FFmpeg postpass check (wipe AND hard_cut + seamless audio stream!)
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        return

    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    t_cut = 1.20
    # Generate a tiny 1.5s Part-1 test clip + 4s test audio WAV
    part1_base = tmp_path / "part1_base.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-f", "lavfi", "-i", "color=c=0x164e2e:s=1080x1920:r=30:d=1.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(part1_base),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    wav_file = tmp_path / "cheer.wav"
    subprocess.run(
        [
            ffmpeg, "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=4.5",
            str(wav_file),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    for mode in ("wipe", "hard_cut"):
        target_mp4 = tmp_path / f"out_{mode}.mp4"
        shutil.copy2(part1_base, target_mp4)
        fake_job = {
            "fps": 30,
            "celebration_closeup": {
                "enabled": True,
                "transition": mode,
                "t_goal": 0.4,
                "t_cut": t_cut,
                "closeup_duration_sec": CLOSEUP_DURATION_SEC,
                "scorer_id": "fuehrich",
                "scorer_name": "CHRIS FÜHRICH",
                "number": 27,
                "club_id": "vfb_stuttgart",
                "kit_id": "away",
                "score_display": "1 : 0",
                "minute_str": "46'",
                "distance_m": 12.0,
                "finish_label": "TOR",
                "brand_tag": "@OVERTURBO",
                "badge_mode": "stylized",
                "aspect_ratio": "9:16",
                "out_w": 1080,
                "out_h": 1920,
            },
        }
        info = apply_celebration_closeup_postpass(ffmpeg, str(target_mp4), fake_job, paths_cfg)
        assert info["applied"] is True
        assert info["transition"] == mode

        # Mix continuous audio across the joined clip
        mix_audio_into_video(ffmpeg, str(target_mp4), [{"src": str(wav_file), "t_start": 0.0, "volume": 0.8}], str(target_mp4))

        probe = json.loads(
            subprocess.check_output(
                [ffprobe, "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(target_mp4)],
                text=True,
            )
        )
        stream_types = {s.get("codec_type") for s in probe.get("streams", [])}
        assert "video" in stream_types and "audio" in stream_types, f"Expected video+audio streams in {mode} output"
        dur = float(probe["format"]["duration"])
        expected_dur = t_cut + CLOSEUP_DURATION_SEC
        assert abs(dur - expected_dur) < 0.20, f"Expected seamless duration ~{expected_dur:.2f}s, got {dur:.2f}s"


def test_celebration_closeup_disabled_on_non_goal_and_enabled_on_goal():
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")

    # 1. Non-goal (save) must NEVER activate celebration_closeup even if flag is True
    save_ev = MatchEventPayload(
        event_type="open_play",
        outcome="save",
        start_x=84.0,
        start_y=48.0,
        shooter_id="undav",
        goalkeeper_id="hein",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        home_kit="away",
        away_kit="away",
        view="front_view",
        celebration_closeup=True,
        celebration_transition="wipe",
        commentary_enabled=False,
    )
    pb_save = convert_match_event_to_playbook(save_ev, project_root=PROJECT_ROOT)
    tl_save = generate_timeline_from_playbook(pb_save)
    job_save = generate_composite_job(tl_save, paths_cfg)
    assert "celebration_closeup" not in job_save

    # 2. Goal with celebration_closeup=True populates composite job cleanly & trims Part 1
    goal_ev = save_ev.model_copy(update={"outcome": "goal"})
    pb_goal = convert_match_event_to_playbook(goal_ev, project_root=PROJECT_ROOT)
    tl_goal = generate_timeline_from_playbook(pb_goal)
    job_goal = generate_composite_job(tl_goal, paths_cfg)
    assert "celebration_closeup" in job_goal
    cc = job_goal["celebration_closeup"]
    assert cc["enabled"] is True
    assert cc["transition"] == "wipe"
    assert cc["t_cut"] > float(tl_goal["goal_event"]["t_goal"])
    assert float(job_goal["duration_sec"]) < float(tl_goal["duration_sec"])

    # 3. Verify Spotter UI contains closeup toggle & SpotterRenderRequest defaults to Wipe
    spotter_html = (PROJECT_ROOT / "api" / "spotter.html").read_text(encoding="utf-8")
    assert 'id="closeupRow"' in spotter_html
    from api.main import SpotterRenderRequest
    req = SpotterRenderRequest()
    assert req.celebration_closeup is True
    assert req.celebration_transition == "wipe"


def test_resolve_scorer_closeup_sprite_skips_short_stub_sequences(tmp_path):
    """Bug 3 regression: auto/random closeup selection must skip 2-frame stubs when animated sequences exist."""
    mock_assets = tmp_path / "assets"
    base = mock_assets / "actions_stylized" / "bayern_muenchen" / "home" / "tah"
    # 2-frame broken stub (like celebrate_sweet on disk)
    for i in (1, 2):
        _make_dummy_sprite(base / "celebrate_sweet" / "CAM_front" / f"{i:04d}.png")
    # Real 16-frame animated celebration
    for i in range(1, 17):
        _make_dummy_sprite(base / "celebrate_muskle" / "CAM_front" / f"{i:04d}.png")

    for seed in ("bayern_muenchen:tah:66:00", "borussia_dortmund:beier:82:00", "seed_a", "seed_b"):
        res = resolve_scorer_closeup_sprite(
            mock_assets,
            "bayern_muenchen",
            "home",
            "tah",
            actions_root=mock_assets / "actions_stylized",
            celebration_style="auto",
            seed=seed,
            face_mode="stylized",
        )
        assert res is not None
        assert res["action_id"] == "celebrate_muskle"
        assert int(res["frame_count"]) >= 10


def test_wcl_cli_face_mode_propagates_to_job_for_closeup():
    """R3 Fix 1: worker_composite_layers CLI must write resolved eff_face_mode into job['face_mode'] before postpasses."""
    wcl_src = (PROJECT_ROOT / "engine" / "worker_composite_layers.py").read_text(encoding="utf-8")
    assert 'job["face_mode"] = eff_face_mode' in wcl_src

    ar = PROJECT_ROOT / "assets" / "actions_stylized"
    if (ar / "bayern_muenchen" / "home" / "musiala").is_dir():
        sp = resolve_scorer_closeup_sprite(
            PROJECT_ROOT / "assets",
            "bayern_muenchen",
            "home",
            "musiala",
            actions_root=ar,
            celebration_style="auto",
            seed="bayern_muenchen:musiala:74:00",
            face_mode="stylized",
        )
        assert sp is not None
        assert int(sp["frame_count"]) >= 10
