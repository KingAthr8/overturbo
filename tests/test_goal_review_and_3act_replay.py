import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from pipeline.core.goal_review_assets import build_tinted_crowd_for_club, load_club_stadium_colors
from pipeline.core.goal_review_replay import (
    build_3act_stitch_ffmpeg_cmd,
    build_deadball_3act_timelines,
)
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.timeline_to_composite import generate_composite_job
import worker_composite_layers as wcl


def _load_paths_cfg() -> dict:
    from config.path_resolver import load_paths_config
    return load_paths_config(str(ROOT / "config" / "paths_config.json"), face_mode="stylized")


def test_goal_review_assets_resolution_and_alpha():
    gr_dir = ROOT / "assets" / "backgrounds" / "goal_review"
    for fname in ("crowd_base.png", "crowd_mask.png", "pitch.png", "net.png", "goal_post.png", "preview.png"):
        p = gr_dir / fname
        assert p.is_file(), f"Missing asset: {p}"
        im = Image.open(p)
        assert im.size == (2560, 1440), f"{fname} wrong size: {im.size}"
        if fname in ("pitch.png", "net.png", "goal_post.png"):
            assert im.mode == "RGBA"
            alpha = np.asarray(im)[..., 3]
            assert alpha.min() == 0 and alpha.max() == 255, f"{fname} missing clean transparency"


def test_goal_review_club_crowd_tint_and_shading():
    p_fcb, s_fcb = load_club_stadium_colors("bayern_muenchen", ROOT)
    p_b04, s_b04 = load_club_stadium_colors("bayer_leverkusen", ROOT)
    assert p_fcb.upper() == "#DC052D" and s_fcb.upper() == "#FFFFFF"
    assert p_b04.upper() == "#E32221" and s_b04.upper() == "#000000"

    fcb_path = build_tinted_crowd_for_club("bayern_muenchen", ROOT)
    b04_path = build_tinted_crowd_for_club("bayer_leverkusen", ROOT)
    assert fcb_path.is_file() and b04_path.is_file()

    arr_fcb = np.asarray(Image.open(fcb_path), dtype=np.float32)
    arr_b04 = np.asarray(Image.open(b04_path), dtype=np.float32)
    assert arr_fcb.shape == (1440, 2560, 3)
    assert arr_b04.shape == (1440, 2560, 3)

    # Secondary region (mask G > 200): Bayern (#FFFFFF) must be much brighter than Leverkusen (#000000)
    mask = np.asarray(Image.open(ROOT / "assets" / "backgrounds" / "goal_review" / "crowd_mask.png"))[..., :3]
    g_reg = mask[..., 1] > 200
    assert arr_fcb[g_reg].mean() > arr_b04[g_reg].mean() + 80.0
    # Leverkusen black secondary must still preserve shading (std > 1.0, not flat 0)
    assert arr_b04[g_reg].std() > 1.0


def test_goal_review_net_wobble_4_zones_exist():
    nw_root = ROOT / "assets" / "backgrounds" / "goal_review" / "net_wobble"
    for zone in ("top_left", "top_right", "bottom_left", "bottom_right"):
        zdir = nw_root / zone
        frames = sorted(zdir.glob("*.png"))
        assert len(frames) == 30, f"{zone}: expected 30 frames, got {len(frames)}"
        im = Image.open(frames[10])
        assert im.size == (2560, 1440) and im.mode == "RGBA"


def test_goal_review_z_order_and_100pct_stylized_cache_hit(tmp_path):
    ev = MatchEventPayload(**json.loads((ROOT / "config" / "scenarios" / "deadball_03_freekick_direct_left_wall.json").read_text(encoding="utf-8")))
    pb = convert_match_event_to_playbook(ev)
    pb["view"] = "goal_review"
    pb["face_mode"] = "stylized"
    tl = generate_timeline_from_playbook(pb)
    comp = generate_composite_job(tl, _load_paths_cfg())

    # Z-Order: net/net_wobble < ball_in_goal < goal_post < GK / players & ball_before_goalline
    z_net = min(float(l["placement"]["z_index"]) for l in comp["layers"] if l["name"].startswith("bg_net_"))
    z_post = next(float(l["placement"]["z_index"]) for l in comp["layers"] if l["name"].startswith("bg_goal_frame_"))
    z_gk = min(float(l["placement"]["z_index"]) for l in comp["layers"] if l["name"].startswith("player_gk_"))
    ball_in_goal_zs = [
        float(l["placement"]["z_index"])
        for l in comp["layers"]
        if l["name"].startswith("ball_") and float(l["placement"]["z_index"]) < z_gk
    ]
    assert ball_in_goal_zs, "Expected ball_in_goal layer"
    z_ball_in_goal = ball_in_goal_zs[0]
    assert z_net < z_ball_in_goal < z_post < z_gk, (
        f"Broken goal_review Z-order: net={z_net}, ball_in_goal={z_ball_in_goal}, post={z_post}, gk={z_gk}"
    )

    # 1. Keine Welt-Wappen / crowd_flag Layer in goal_review!
    badge_layers = [
        l["name"] for l in comp["layers"]
        if any(k in str(l.get("name", "")).lower() for k in ("crowd_flag", "flag_home", "flag_away", "world_badge"))
    ]
    assert badge_layers == [], f"Unexpected world-space badge layers in goal_review: {badge_layers}"

    # 100% Stylized Cache Hit (0 missing player sprites) & tinted_crowd + pitch as background
    for l in comp["layers"]:
        if l.get("entity_id", "").startswith("player_") and l.get("png"):
            png = l["png"]
            assert "actions_stylized" in png
            snum = int(l.get("start_number", 1))
            f0 = Path(png.replace("%04d", f"{snum:04d}")) if "%04d" in png else Path(png)
            assert f0.is_file(), f"Missing stylized sprite: {f0}"

    comp_copy = dict(comp)
    comp_copy["out_mp4"] = str(tmp_path / "gr_test.mp4")
    args, fc, _ = wcl.build(comp_copy, "ffmpeg", _load_paths_cfg(), preview_png=False)
    input0 = args[args.index("-i") + 1]
    assert "goal_review" in input0 and "bayern_muenchen" in input0 and Path(input0).is_file()
    assert "loop=loop=-1:size=512" not in fc


def test_deadball_3act_replay_timeline_and_stitch():
    ev = MatchEventPayload(**json.loads((ROOT / "config" / "scenarios" / "deadball_03_freekick_direct_left_wall.json").read_text(encoding="utf-8")))
    pb = convert_match_event_to_playbook(ev)
    pb["face_mode"] = "stylized"

    tl_act12, tl_act3, meta = build_deadball_3act_timelines(pb, "fk_test", eff_face_mode="stylized")

    # Akt 1+2: front_view + celebration_closeup (~1.8-2.1s, ohne 1.5s-Standbild)
    assert tl_act12["world"]["view_id"] == "front_view"
    assert tl_act12["render"]["celebration_closeup"] is True
    assert 1.35 <= float(tl_act12["render"]["celebration_cut_offset_sec"]) <= 2.90
    assert 1.80 <= float(tl_act12["render"]["celebration_closeup_duration_sec"]) <= 2.15

    # Akt 3: goal_review Slow-Mo Replay (~3.8-4.2s output at 0.55x)
    assert tl_act3["world"]["view_id"] == "goal_review"
    assert tl_act3["render"]["is_replay"] is True
    assert tl_act3["render"]["replay_badge"] is True
    assert tl_act3["render"]["hide_scorebug"] is True
    assert tl_act3["render"]["celebration_closeup"] is False
    assert abs(meta["act3_slowmo_speed"] - 0.55) < 0.01
    assert 3.6 <= meta["act3_out_dur_sec"] <= 4.4, f"Unexpected slow-mo duration: {meta['act3_out_dur_sec']}"

    # Scorebug & Uhr im Replay sauber ausgeblendet (kein schwebender weißer Text ohne Balken)
    comp_act3 = generate_composite_job(tl_act3, _load_paths_cfg())
    ui_subtypes = [u.get("sub_type") for u in comp_act3.get("ui_elements", [])]
    assert "creator_scorebug_base" not in ui_subtypes
    assert "creator_clock" not in ui_subtypes

    # Push-in zoom 1.0 -> 1.15 synchron zum Einschlag (Start vor t_goal_rel, Ziel kurz nach t_goal_rel, dann ruhig halten)
    cam = tl_act3["camera_track"]
    assert len(cam) == 4
    assert cam[0]["zoom"] == 1.0 and cam[1]["zoom"] == 1.0
    assert cam[2]["zoom"] == 1.15 and cam[3]["zoom"] == 1.15
    assert cam[1]["t"] < tl_act3["goal_event"]["t_goal"] < cam[2]["t"]
    assert cam[2]["x"] == cam[3]["x"] and cam[2]["y"] == cam[3]["y"]

    # All visible actors in replay start at t=0.0 (no pop-in)
    for ent in tl_act3["entities"]:
        if ent.get("actions"):
            t0 = float(ent["actions"][0].get("t_start", 0.0) or 0.0)
            assert t0 <= 0.05, f"Actor {ent['entity_id']} pops in late at t={t0}"

    # Stitch command uses 0.55x slow-mo video + fadewhite + finite apad/atrim + acrossfade (NO infinite aloop!)
    cmd = build_3act_stitch_ffmpeg_cmd(
        "ffmpeg", "a12.mp4", "a3.mp4", "out.mp4", dur_act12=6.3, slowmo_speed=0.55, dur_act3_out=4.0
    )
    fc_str = cmd[cmd.index("-filter_complex") + 1]
    assert "aloop=" not in fc_str and "atempo=" not in fc_str
    assert "fadewhite" in fc_str and "1.8182*PTS" in fc_str
    assert "apad=whole_dur=4.000" in fc_str and "atrim=0:4.000" in fc_str and "acrossfade=d=0.200" in fc_str


def test_3act_stitch_ffmpeg_real_end_to_end(tmp_path):
    import subprocess
    import time

    ffmpeg_exe = _load_paths_cfg()["ffmpeg"]
    a12 = tmp_path / "act12.mp4"
    a3 = tmp_path / "act3.mp4"
    out = tmp_path / "stitched.mp4"

    # Zwei winzige synthetische 1.5s-MP4s (Video + Audio) erzeugen
    for target, freq in ((a12, 440), (a3, 660)):
        r = subprocess.run(
            [
                str(ffmpeg_exe), "-y",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=1.5",
                "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration=1.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert r.returncode == 0, f"Synth MP4 failed: {r.stderr}"

    cmd = build_3act_stitch_ffmpeg_cmd(
        ffmpeg_exe=str(ffmpeg_exe),
        act12_mp4=str(a12),
        act3_mp4=str(a3),
        final_mp4=str(out),
        dur_act12=1.5,
        slowmo_speed=0.55,
        trans_dur=0.20,
        with_audio=True,
        dur_act3_out=round(1.5 / 0.55, 3),
    )
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    elapsed = time.monotonic() - t0
    assert res.returncode == 0, f"Stitch failed (rc={res.returncode}): {res.stderr[-800:]}"
    assert elapsed < 10.0, f"Stitch took too long: {elapsed:.2f}s"
    assert out.is_file() and out.stat().st_size > 10000


def test_webp_ffmpeg_safe_sanitizer_eliminates_exit69(tmp_path):
    import subprocess
    from pipeline.core.webp_compat import ensure_ffmpeg_safe_sprite_path, webp_has_vp8l_alpha

    ffmpeg_exe = _load_paths_cfg()["ffmpeg"]
    bad_webp = ROOT / "assets" / "actions_stylized" / "bayern_muenchen" / "home" / "brown" / "idle" / "CAM_back" / "0001.webp"
    assert bad_webp.is_file()
    assert webp_has_vp8l_alpha(bad_webp) is True

    # Gegenprobe: Original loest Exit-Code 69 / Invalid data aus
    raw_res = subprocess.run([str(ffmpeg_exe), "-v", "error", "-i", str(bad_webp), "-f", "null", "-"], capture_output=True, text=True)
    assert raw_res.returncode != 0 or "Invalid data" in raw_res.stderr

    # Sanitizer konvertiert verlustfrei in PNG-Cache (isoliert in tmp_path)
    safe_path = ensure_ffmpeg_safe_sprite_path(str(bad_webp), 1, tmp_path)
    assert safe_path.endswith(".png") and Path(safe_path).is_file()

    safe_res = subprocess.run([str(ffmpeg_exe), "-v", "error", "-i", safe_path, "-f", "null", "-"], capture_output=True, text=True)
    assert safe_res.returncode == 0
    assert safe_res.stderr.strip() == ""


def test_act1_wide_freekick_camera_holds_on_shooter_until_t_kick():
    ev = MatchEventPayload(**json.loads((ROOT / "config" / "scenarios" / "deadball_05_freekick_cross_header.json").read_text(encoding="utf-8")))
    pb = convert_match_event_to_playbook(ev)
    pb["face_mode"] = "stylized"
    tl = generate_timeline_from_playbook(pb)
    comp = generate_composite_job(tl, _load_paths_cfg())
    pos_keys = comp["camera"]["anim"]["pos"]
    assert len(pos_keys) >= 2
    # Kamera darf vor t_kick (~1.73s) NICHT vom Schützen wegschwenken!
    assert abs(float(pos_keys[1]["x"]) - float(pos_keys[0]["x"])) < 1.0, (
        f"Camera panned away before t_kick: x0={pos_keys[0]['x']} -> x1={pos_keys[1]['x']} at t={pos_keys[1]['t']}"
    )
    assert float(pos_keys[1]["t"]) >= 1.73
