#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import math
import sys
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))


def test_counter_through_ball_target_clamped_before_gk():
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    ev = MatchEventPayload(
        fixture_id=9901,
        home_team="bayer_leverkusen",
        away_team="werder_bremen",
        attacking_team="bayer_leverkusen",
        score_home=1,
        score_away=1,
        minute="78",
        event_type="open_play",
        play_pattern="from_counter",
        shot_modifier="through_ball",
        finish_type="powershot",
        outcome="goal",
        passer_id="garcia",
        shooter_id="schick",
        goalkeeper_id="hein",
        start_x=62.0,
        start_y=38.0,
        end_x=99.0,  # extrem nah an der Torlinie
        end_y=49.0,
        target="top_right",
    )
    pb = convert_match_event_to_playbook(ev)
    fin = [s for s in pb["steps"] if s["step_type"] == "finish"][0]
    # Strikt >= 8.0m vor der Auswärtstor-Linie (52.5 - 8.0 = 44.5)
    assert fin["start_pos"][0] <= 44.5

    tl = generate_timeline_from_playbook(pb)
    schick = [e for e in tl["entities"] if e.get("player_id") == "schick"][0]
    hein = [e for e in tl["entities"] if e.get("player_id") == "hein"][0]
    assert schick["spawn_offset"]["x"] < hein["spawn_offset"]["x"] - 40.0


def test_ball_under_crossbar_and_lands_in_net_until_end():
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    ev = MatchEventPayload(
        fixture_id=9807,
        home_team="sc_freiburg",
        away_team="paderborn",
        attacking_team="sc_freiburg",
        score_home=1,
        score_away=1,
        minute="68",
        event_type="open_play",
        finish_type="header",
        outcome="goal",
        shooter_id="hoeler",
        goalkeeper_id="noll",
        start_x=90.0,
        start_y=51.0,
        target="top_left",
    )
    pb = convert_match_event_to_playbook(ev)
    _, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_op")
    # In goal_review liegt die Querlatte (z=2.63m) in 2560x1440 bei y ~ 360px
    ball_props = [p for p in tl3.get("props", []) if "ball" in str(p.get("prop_id", "")).lower()]
    assert len(ball_props) >= 1
    from pipeline.timeline_to_composite import generate_composite_job
    import api.main as api_main
    paths_cfg = api_main.load_paths_config(api_main.PATHS_JSON, face_mode="stylized")
    comp = generate_composite_job(tl3, paths_cfg)
    t_goal = float(tl3["goal_event"]["t_goal"])
    ball_layers = [L for L in comp["layers"] if str(L.get("name", "")).startswith("ball_")]
    assert len(ball_layers) >= 2
    # Flug-Phase ab p>=0.45 bleibt unterhalb der Querlatte (y >= 340px)
    for bl in ball_layers:
        for kp in (bl.get("anim") or {}).get("pos", []):
            if t_goal - 0.30 <= float(kp["t"]) <= t_goal:
                assert float(kp["y"]) >= 340.0, f"Ball über Querlatte bei t={kp['t']}: y={kp['y']}"
    # Nach t_goal bleibt Ball sichtbar und fällt bis Clip-Ende Richtung Rasen
    last_ball = sorted(ball_layers, key=lambda x: float(x.get("t_end", 0.0)))[-1]
    assert float(last_ball["t_end"]) >= float(tl3["duration_sec"]) - 0.05
    last_pos = last_ball["anim"]["pos"][-1]
    assert last_pos["x"] > 0 and last_pos["y"] > 450.0


def test_header_contact_bound_to_real_sprite_head():
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    ev = MatchEventPayload(
        fixture_id=9807,
        home_team="sc_freiburg",
        away_team="paderborn",
        attacking_team="sc_freiburg",
        score_home=1,
        score_away=1,
        minute="68",
        event_type="open_play",
        finish_type="header",
        outcome="goal",
        shooter_id="hoeler",
        goalkeeper_id="noll",
        start_x=90.0,
        start_y=51.0,
        target="top_left",
    )
    pb = convert_match_event_to_playbook(ev)
    _, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_op")
    hoeler = [e for e in tl3["entities"] if e.get("player_id") == "hoeler"][0]
    hx = float(hoeler["spawn_offset"]["x"])
    # Reale Kopf-X-Position in hoeler/header/CAM_back_left/0030.webp liegt leicht rechts der Mitte (x~531 vs sole 515.2)
    from pipeline.timeline_to_composite import generate_composite_job
    import api.main as api_main
    comp = generate_composite_job(tl3, api_main.load_paths_config(api_main.PATHS_JSON, face_mode="stylized"))
    t_shot = float(tl3["goal_event"]["t_shot"])
    # Kontaktpunkt muss rechts von hx (nicht 15px links in leerer Luft!) liegen
    ball_at_shot = None
    for bl in comp["layers"]:
        if str(bl.get("name", "")).startswith("ball_"):
            for kp in (bl.get("anim") or {}).get("pos", []):
                if abs(float(kp["t"]) - t_shot) < 0.03:
                    ball_at_shot = kp
    assert ball_at_shot is not None
    assert float(ball_at_shot["x"]) >= hx - 2.0


def test_freekick_box_ambients_no_overlap_wall_preserved():
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    ev = MatchEventPayload(
        fixture_id=9804,
        home_team="schalke_04",
        away_team="rb_leipzig",
        attacking_team="schalke_04",
        score_home=1,
        score_away=1,
        minute="89",
        event_type="freekick",
        shot_type="direct",
        outcome="goal",
        shooter_id="aouchiche",
        goalkeeper_id="vandevoordt",
        start_x=79.0,
        start_y=44.0,
        target="goal_right_corner",
    )
    pb = convert_match_event_to_playbook(ev)
    tl = generate_timeline_from_playbook(pb)
    wall = [e for e in tl["entities"] if "wall_" in str(e.get("entity_id", ""))]
    ambs = [e for e in tl["entities"] if e.get("is_ambient")]
    assert len(wall) >= 3
    for i in range(len(ambs)):
        ax, ay = float(ambs[i]["spawn_offset"]["x"]), float(ambs[i]["spawn_offset"]["y"])
        for j in range(i + 1, len(ambs)):
            bx, by = float(ambs[j]["spawn_offset"]["x"]), float(ambs[j]["spawn_offset"]["y"])
            assert math.hypot(ax - bx, ay - by) >= 50.0, f"Ambient-Overlap: {ambs[i]['entity_id']} vs {ambs[j]['entity_id']}"


def test_goal_flash_dark_led_banner_contrast_for_bright_clubs():
    from pipeline.resolvers.ui_resolver import get_or_create_goal_flash_banner

    p = get_or_create_goal_flash_banner("borussia_dortmund", ROOT / "assets", ROOT, badge_mode="stylized")
    assert p.is_file()
    arr = np.array(Image.open(p).convert("RGB"))
    # Hintergrund-Median ist dunkles Anthrazit (#14181F), selbst bei gelbem BVB!
    med = np.median(arr[20:68, 120:720], axis=(0, 1))
    assert med[0] < 35 and med[1] < 35 and med[2] < 45
    # Gelber Akzentstreifen oben/unten vorhanden
    assert arr[2, 420, 0] > 200 and arr[2, 420, 1] > 180
