"""Regression tests for Audit Batch 2a: goal_side='away' parity, deadball_wall SSOT,
FK cross centered GK, penalty side_view runner dx, and chip_over_gk camera/celebration tail.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_penalty_side_view_followup_runner_has_nonzero_dx():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "penalty",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "is_goal": False,
        "gk_behavior": "block",
        "block_direction": "ins_feld",
        "has_followup": True,
        "followup_actor": "attacker",
        "followup_action": "volley",
        "target": "goal_left_down",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "cast": {"shooter": "kane", "gk": "flekken"},
    }
    tl = generate_timeline_from_playbook(pb)
    runner = next(e for e in tl["entities"] if e.get("entity_id") == "player_attacker")
    fast_run = next(a for a in runner["actions"] if a.get("action_id") == "fast_run")
    routes = fast_run.get("routes") or []
    assert len(routes) >= 2
    dx = float(routes[-1]["x"]) - float(routes[0]["x"])
    assert abs(dx) > 40.0, f"Expected side_view penalty runner to sprint horizontally from 16.5m line, got dx={dx}"


def test_freekick_cross_gk_centered_and_away_parity():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb_side_away = {
        "playbook_type": "freekick",
        "delivery_type": "cross",
        "view": "side_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "is_goal": True,
        "target": "goal_right_corner",
        "finish_type": "header",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "cast": {"shooter": "kimmich", "striker": "kane", "gk": "flekken"},
    }
    tl = generate_timeline_from_playbook(pb_side_away)
    gk = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
    striker = next(e for e in tl["entities"] if e.get("entity_id") == "player_striker")
    # Striker in side_view:away must face right (CAM_side_right)
    assert striker.get("view") == "CAM_side_right"
    # GK spawn must be centered on goal line (no wall-corner offset)
    gk_y = float(gk["spawn_offset"]["y"])
    assert 840.0 <= gk_y <= 890.0, f"Expected centered GK on side_view:away goal line, got y={gk_y}"

    # Front view with goal_side="away" and positive logical cross_target must reflect to -52.5 side
    pb_front_away = dict(pb_side_away, view="front_view", cross_target={"x": 42.0, "y": 3.0})
    tl_f = generate_timeline_from_playbook(pb_front_away)
    striker_f = next(e for e in tl_f["entities"] if e.get("entity_id") == "player_striker")
    assert 100.0 <= float(striker_f["spawn_offset"]["x"]) <= 2460.0
    assert 680.0 <= float(striker_f["spawn_offset"]["y"]) <= 1350.0


def test_deadball_wall_ssot_used_by_freekick():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "freekick",
        "delivery_type": "direct_shot",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "is_goal": True,
        "target": "goal_left_corner",
        "wall_count": 4,
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "cast": {"shooter": "kimmich", "gk": "flekken"},
    }
    tl = generate_timeline_from_playbook(pb)
    wall = [e for e in tl["entities"] if "wall" in str(e.get("entity_id", "")).lower()]
    assert len(wall) == 4
    pts = [e["world_pos"] for e in wall if "world_pos" in e]
    assert len(pts) == 4
    dist_01 = ((pts[1][0] - pts[0][0]) ** 2 + (pts[1][1] - pts[0][1]) ** 2) ** 0.5
    assert 0.70 <= dist_01 <= 1.05, f"Expected ~0.88m wall spacing without overlap, got {dist_01:.3f}m"


def test_chip_over_gk_camera_no_early_clip_and_preserves_celebration_pan():
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    raw = json.loads((PROJECT_ROOT / "config/scenarios/chip_over_gk.json").read_text(encoding="utf-8-sig"))
    pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    tl = generate_timeline_from_playbook(pb)
    ge = tl["goal_event"]
    t_shot = float(ge["t_shot"])
    t_goal = float(ge["t_goal"])
    cam = tl["camera_track"]

    # 1. At t_shot (~2.05s), camera left edge must NOT clip shooter Fullkrug (~1529px)
    fk_ent = next(e for e in tl["entities"] if e.get("entity_id") == "player_fullkrug")
    fk_x = float(fk_ent["spawn_offset"]["x"]) + float(fk_ent["actions"][0]["routes"][-1]["x"])
    kf_shot = min(cam, key=lambda k: abs(float(k["t"]) - t_shot))
    left_edge = float(kf_shot["x"]) - 405.0 / float(kf_shot["zoom"])
    assert left_edge < fk_x - 140.0, (
        f"Camera clips shooter at t_shot={t_shot}: left_edge={left_edge:.1f}, shooter_x={fk_x:.1f}"
    )

    # 2. Post-goal celebration tail must pan/zoom rather than staying frozen at impact_cam_x for 5s
    post = [k for k in cam if float(k["t"]) >= t_goal + 0.25]
    assert len(post) >= 2
    x_span = max(float(k["x"]) for k in post) - min(float(k["x"]) for k in post)
    z_span = max(float(k["zoom"]) for k in post) - min(float(k["zoom"]) for k in post)
    assert x_span > 20.0 or z_span > 0.05, f"Expected celebration pan/zoom after t_goal, got x_span={x_span}, z_span={z_span}"
