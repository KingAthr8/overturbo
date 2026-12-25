# -*- coding: utf-8 -*-
"""
Regression tests for Paket F1.6:
1. Open-Play Rolling Shot Lead-In: Ball rolls continuously during wind-up (t_contact - 0.35s != t_contact)
   and arrives C0-continuously at contact_xy; set-pieces keep the ball stationary.
2. 2.5D Ball vs. Player Depth Sort: In front_view, a ground ball further toward goal than a CAM_back
   shooter's foot line (ground_y < player_foot_y) has z_index < z_shooter (never drawn over wind-up leg).
3. High-Goal Net Gravity Drop: High deflected goal drops onto the turf floor (z == 0, |ground_y - y| < 1px)
   within <= 0.60s after t_goal (no hovering in mid-air).
4. Broadcast Wipe Crest Contrast Medallion: wipe_v2 cache + crisp light contrast medallion behind crest
   while preserving 100% peak-frame opacity.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from config.path_resolver import load_paths_config
from engine.pipeline.core.celebration_closeup import (
    WIPE_PEAK_FRAME_IDX,
    get_or_create_broadcast_wipe_seq,
)
from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.timeline_to_composite import (
    _resolve_dynamic_ball_z_sorting,
    generate_composite_job,
)


def _sample_ball_at(ball_prop: dict, t_query: float):
    for seg in ball_prop.get("mode_timeline", []):
        t0 = float(seg["t_start"])
        t1 = float(seg["t_end"])
        if t0 - 1e-4 <= t_query <= t1 + 1e-4:
            rel_t = max(0.0, min(t1 - t0, t_query - t0))
            pts = seg["anim"]["pos"]
            if rel_t <= float(pts[0]["t"]):
                p = pts[0]
                return float(p["x"]), float(p["y"]), float(p.get("ground_y", p["y"]))
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                ta, tb = float(a["t"]), float(b["t"])
                if rel_t <= tb + 1e-5:
                    u = 0.0 if tb - ta < 1e-6 else max(0.0, min(1.0, (rel_t - ta) / (tb - ta)))
                    x = float(a["x"]) + u * (float(b["x"]) - float(a["x"]))
                    y = float(a["y"]) + u * (float(b["y"]) - float(a["y"]))
                    gy = float(a.get("ground_y", a["y"])) + u * (float(b.get("ground_y", b["y"])) - float(a.get("ground_y", a["y"])))
                    return x, y, gy
            p = pts[-1]
            return float(p["x"]), float(p["y"]), float(p.get("ground_y", p["y"]))
    raise AssertionError(f"Ball timeline has no segment covering t={t_query}")


def _build_deflected_chest_block_tl_and_job():
    raw = json.loads((PROJECT_ROOT / "config" / "scenarios" / "shot_deflected_goal.json").read_text(encoding="utf-8-sig"))
    raw["view"] = "front_view"
    raw["target_goal_side"] = "home"
    raw["deflect_style"] = "chest_block"
    pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    tl = generate_timeline_from_playbook(pb)
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    job = generate_composite_job(tl, paths_cfg)
    return tl, job


def test_open_play_rolling_shot_lead_in_and_c0_continuity():
    tl, _ = _build_deflected_chest_block_tl_and_job()
    ge = tl["goal_event"]
    t_contact = float(ge["t_shot"])
    ball = next(p for p in tl["props"] if "ball" in str(p.get("prop_id", "")).lower())

    x_pre, y_pre, _ = _sample_ball_at(ball, t_contact - 0.35)
    x_con, y_con, _ = _sample_ball_at(ball, t_contact)
    travel_px = math.hypot(x_con - x_pre, y_con - y_pre)

    assert travel_px >= 20.0, (
        f"Open-play ball must roll continuously into shot during wind-up, got only {travel_px:.2f}px "
        f"from ({x_pre:.1f},{y_pre:.1f}) to ({x_con:.1f},{y_con:.1f})"
    )

    # Verify C0 continuity across carry -> wind-up roll -> shot flight
    modes = ball["mode_timeline"]
    for i in range(len(modes) - 1):
        p_end = modes[i]["anim"]["pos"][-1]
        p_nxt = modes[i + 1]["anim"]["pos"][0]
        jump = math.hypot(float(p_nxt["x"]) - float(p_end["x"]), float(p_nxt["y"]) - float(p_end["y"]))
        assert jump < 0.5, f"Ball jump {jump:.2f}px between segments {i} and {i+1}"


def test_ball_ground_y_depth_sort_behind_cam_back_windup_leg():
    # 1. Pure unit test on _resolve_dynamic_ball_z_sorting
    shooter_layer = {
        "name": "player_undav_powershot_r_01",
        "entity_id": "player_undav",
        "action_id": "powershot_r",
        "view": "CAM_back",
        "z": 2448.35,
        "t_start": 0.412,
        "t_end": 1.745,
        "anim": {"pos": [{"t": 0.412, "x": 1282.5, "y": 896.7, "ground_y": 896.7}]},
    }
    ball_windup_layer = {
        "name": "ball_412",
        "prop_id": "ball",
        "z": 2900.0,
        "t_start": 0.412,
        "t_end": 0.812,
        "anim": {
            "pos": [
                {"t": 0.412, "x": 1295.0, "y": 892.0, "ground_y": 892.0},
                {"t": 0.612, "x": 1300.0, "y": 880.0, "ground_y": 880.0},
                {"t": 0.812, "x": 1303.8, "y": 873.7, "ground_y": 873.7},
            ]
        },
    }
    res = _resolve_dynamic_ball_z_sorting(
        [ball_windup_layer],
        [shooter_layer],
        {"view": "front_view", "view_id": "home_goal_view"},
        duration_sec=6.0,
        goal_event={"is_goal": True, "t_shot": 0.812, "t_goal": 1.712},
    )
    assert res[0]["z"] < shooter_layer["z"], (
        f"Ball ahead of CAM_back shooter (ground_y < foot_y) during wind-up must have z < shooter_z, "
        f"got {res[0]['z']} vs {shooter_layer['z']}"
    )

    # 2. End-to-end check on shot_deflected_goal composite job
    _, job = _build_deflected_chest_block_tl_and_job()
    undav_shot = next(
        l for l in job["layers"]
        if "undav" in str(l.get("name", "")).lower() and "powershot" in str(l.get("name", "")).lower()
    )
    undav_y = float((undav_shot.get("anim") or {}).get("pos", [{}])[0].get("ground_y", 0.0))
    # Select the ball segment during/leaving Undav's CAM_back powershot that moves ahead of him toward goal (ground_y < undav_y)
    ball_ahead = next(
        l for l in job["layers"]
        if str(l.get("name", "")).startswith("ball_")
        and float(l.get("t_start", -1)) >= float(undav_shot["t_start"])
        and float(l.get("t_start", 1e9)) < float(undav_shot["t_end"])
        and float((l.get("anim") or {}).get("pos", [{}])[-1].get("ground_y", 1e9)) < undav_y - 1.0
    )
    z_undav = float(undav_shot["placement"]["z_index"])
    z_ball = float(ball_ahead["placement"]["z_index"])
    assert z_ball < z_undav, f"Ball ahead of CAM_back Undav (z={z_ball}) must be strictly behind Undav (z={z_undav})"


def test_high_deflected_goal_net_gravity_drop_reaches_turf_within_06s():
    tl, _ = _build_deflected_chest_block_tl_and_job()
    t_goal = float(tl["goal_event"]["t_goal"])
    ball = next(p for p in tl["props"] if "ball" in str(p.get("prop_id", "")).lower())

    _, y_impact, gy_impact = _sample_ball_at(ball, t_goal)
    assert gy_impact - y_impact >= 80.0, f"Expected high impact in upper corner, got z_px={gy_impact - y_impact:.1f}"

    _, y_post, gy_post = _sample_ball_at(ball, t_goal + 0.60)
    z_after = abs(gy_post - y_post)
    assert z_after <= 1.0, (
        f"High goal ball must settle onto turf (z==0) within 0.60s after t_goal, "
        f"got y={y_post:.1f}, ground_y={gy_post:.1f} (z={z_after:.1f}px)"
    )
    # In front_view, grass floor inside the net is near goalline (~702.5px, NOT hovering at 678px!)
    assert y_post >= 698.0, f"Settled ball inside front_view net must rest on turf (>= 698px), got y={y_post:.1f}"


def test_broadcast_wipe_v2_crest_contrast_medallion(tmp_path):
    wipe_pat = get_or_create_broadcast_wipe_seq(
        PROJECT_ROOT / "assets",
        PROJECT_ROOT,
        "vfb_stuttgart",
        aspect_ratio="9:16",
        cache_dir=tmp_path / "wipe_cache",
    )
    assert "wipe_v2_" in str(wipe_pat), f"Expected wipe_v2 cache invalidation, got {wipe_pat}"

    peak_file = Path(str(wipe_pat).replace("%04d", f"{WIPE_PEAK_FRAME_IDX + 1:04d}"))
    assert peak_file.is_file()
    with Image.open(peak_file) as pim:
        assert pim.getchannel("A").getextrema() == (255, 255)
        # Sample the bright contrast medallion just above the crest inside the circle (scaled to native 1080px width)
        cx, cy = pim.width // 2, pim.height // 2
        medallion_dy = int(round(210 * pim.width / 1440.0))
        sample_px = pim.getpixel((cx, cy - medallion_dy))
        lum = 0.299 * sample_px[0] + 0.587 * sample_px[1] + 0.114 * sample_px[2]
        assert lum >= 200.0, f"Expected bright contrast medallion behind VfB crest (lum >= 200), got rgb={sample_px[:3]} (lum={lum:.1f})"
