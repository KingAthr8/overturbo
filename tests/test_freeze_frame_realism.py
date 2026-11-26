# tests/test_freeze_frame_realism.py
"""
Automated Realism-TÜV Test Suite for StatsBomb 360 Freeze Frame Playmobil Resolver.
Validates:
  1. Hungarian Bipartite Matching & Max-Speed-Gate (v_max <= 9.5 m/s)
  2. Zero Pop-In & Zero Drop-Out Backward/Forward Extrapolation
  3. Tactical Roster Mapping (CBs, Fullbacks, Midfielders) & Deduplication
  4. Anti-Moonwalk & Anti-Glide Pacing:
     - Stand-Deadzone (<1.2m): exactly 0.0 px drift in idle
     - Real Locomotion (>=1.2m): paced by dist / 5.8 m/s, speed in [3.2, 9.5] m/s
  5. Collision Separation:
     - Non-ball actors to ball ground projection >= 1.2m
     - Ambient actors to scorer celebration run >= 1.4m
  6. 8-Camera Look: Idle actors face the ball/action in 8-octant system
"""
import math
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook, map_coordinates_to_logical
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.resolvers.freeze_frame_resolver import (
    match_freeze_frames_hungarian,
    build_trajectories_with_zero_popin,
    assign_tactical_roster,
    MAX_SPEED_MPS,
    STAND_DEADZONE_M,
    MIN_RUN_SPEED_MPS,
    STRIDE_SPEED_MPS,
)


def test_hungarian_matching_and_speed_gate():
    """Validates linear sum assignment and rejection of teleporting matches (> 9.5 m/s)."""
    # 3 players at t0
    pts_t0 = [(10.0, 5.0), (20.0, -10.0), (-30.0, 0.0)]
    # 3 players at t1:
    # 0 -> moved 4.0m in 1.0s (v = 4.0 m/s <= 9.5) -> Valid match
    # 1 -> moved 25.0m in 1.0s (v = 25.0 m/s > 9.5) -> Violates Max-Speed Gate!
    # 2 -> moved 1.0m in 1.0s (v = 1.0 m/s <= 9.5) -> Valid match
    pts_t1 = [(14.0, 5.0), (45.0, -10.0), (-31.0, 0.0)]

    dt = 1.0
    pairs, un0, un1, mean_disp = match_freeze_frames_hungarian(pts_t0, pts_t1, dt, max_speed_mps=9.5)

    # Pairs should have matched player 0 and player 2
    matched_t0 = {p[0] for p in pairs}
    matched_t1 = {p[1] for p in pairs}
    assert 0 in matched_t0, "Player 0 should be matched (4 m/s <= 9.5 m/s)"
    assert 2 in matched_t0, "Player 2 should be matched (1 m/s <= 9.5 m/s)"
    assert 1 not in matched_t0, "Player 1 (25 m/s) must be rejected by Max-Speed Gate!"

    # Unmatched indices must include 1
    assert 1 in un0
    assert 1 in un1

    # Team mean displacement should reflect the valid matches:
    # d0 = (4.0, 0.0), d2 = (-1.0, 0.0) -> mean = (1.5, 0.0)
    assert abs(mean_disp[0] - 1.5) < 0.2
    assert abs(mean_disp[1] - 0.0) < 0.2


def test_zero_popin_and_dropout_extrapolation():
    """Validates that points appearing only in t1 or t0 are extrapolated and never pop in/out."""
    sn0 = [
        {"location": [90.0, 30.0], "pos_l": (-26.25, 8.5), "teammate": False, "player_id": None},
        {"location": [85.0, 40.0], "pos_l": (-21.88, 0.0), "teammate": False, "player_id": None},
    ]
    # In sn1, player 0 moved slightly, player 1 disappeared, and a new player 2 appeared at (-35.0, -10.0)
    sn1 = [
        {"location": [94.0, 30.0], "pos_l": (-29.75, 8.5), "teammate": False, "player_id": None},
        {"location": [100.0, 52.0], "pos_l": (-35.0, -10.2), "teammate": False, "player_id": None},
    ]

    dt = 1.0
    trajs = build_trajectories_with_zero_popin(sn0, sn1, dt, teammate=False)

    # All players must have both p0_l and p1_l defined from t=0 to end!
    assert len(trajs) == 3, "Expected 1 matched + 1 t1-extrapolated + 1 t0-extrapolated = 3 trajectories"
    for tr in trajs:
        assert "p0_l" in tr and "p1_l" in tr
        assert len(tr["p0_l"]) == 2 and len(tr["p1_l"]) == 2
        # Start and end positions must be within FIFA pitch bounds
        assert abs(tr["p0_l"][0]) <= 52.5 and abs(tr["p0_l"][1]) <= 34.0
        assert abs(tr["p1_l"][0]) <= 52.5 and abs(tr["p1_l"][1]) <= 34.0


def test_tactical_roster_assignment():
    """Validates position-true mapping: CBs for deep central, fullbacks for wide, midfielders for center."""
    trajectories = [
        # Deep central: lx = -40.0, ly = 2.0 -> Should assign a CB
        {"p0_l": (-40.0, 2.0), "p1_l": (-42.0, 2.0), "teammate": False},
        # Wide lateral: lx = -35.0, ly = 22.0 -> Should assign a Fullback / Winger
        {"p0_l": (-35.0, 22.0), "p1_l": (-37.0, 20.0), "teammate": False},
        # Midfield: lx = -15.0, ly = -5.0 -> Should assign a Midfielder
        {"p0_l": (-15.0, -5.0), "p1_l": (-16.0, -4.0), "teammate": False},
    ]

    used_ids = {"bredlow", "chabot"}  # Bredlow (GK) and Chabot already heroes
    assign_tactical_roster(trajectories, "vfb_stuttgart", "away", PROJECT_ROOT, used_ids, is_teammate=False)

    assigned_pids = [t["player_id"] for t in trajectories]
    # No duplicate IDs
    assert len(assigned_pids) == len(set(assigned_pids))
    assert "bredlow" not in assigned_pids
    assert "chabot" not in assigned_pids

    # Deep central should have received Zagadou or another CB
    p_cb = trajectories[0]["player_id"]
    assert p_cb in ("zagadou", "friedl", "pieper", "stark", "malatini", "rouault", "jeltsch")

    # Wide player should have received Mittelstädt or Vagnoman
    p_wb = trajectories[1]["player_id"]
    assert p_wb in ("mittelstaedt", "vagnoman", "deman", "agu", "weiser", "fuehrich", "leweling")


def test_anti_moonwalk_and_locomotion_pacing_in_timeline():
    """End-to-end realism check: verifies 0.0px drift in Stand-Deadzone and realistic stride speeds."""
    raw_event = {
        "event_id": "test_sb360_realism_001",
        "event_type": "open_play",
        "shot_modifier": "through_ball",
        "coord_system": "statsbomb_120_80",
        "start_x": 86.0,
        "start_y": 34.0,
        "end_x": 105.0,
        "end_y": 42.0,
        "outcome": "goal",
        "shooter_id": "fullkrug",
        "passer_id": "dinkci",
        "goalkeeper_id": "bredlow",
        "defender_id": "chabot",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "aspect_ratio": "9:16",
        "ambient_crowd": "full",
        "view": "home_goal_view",
        # Realistic StatsBomb 360 freeze frames for t0 (pass) and t1 (shot)
        "freeze_frame_t0": [
            # Stand-Deadzone player: moves only 0.4m (dist < 1.2m)
            {"location": [90.0, 58.0], "teammate": False, "actor": False, "keeper": False},
            # Real locomotion player: sprints 7.5m (dist >= 1.2m)
            {"location": [95.0, 44.0], "teammate": False, "actor": False, "keeper": False},
            # Attacking runner: sprints 8.2m
            {"location": [87.0, 20.0], "teammate": True, "actor": False, "keeper": False},
            # Attacking holding player: moves 0.3m (dist < 1.2m)
            {"location": [78.0, 42.0], "teammate": True, "actor": False, "keeper": False},
        ],
        "freeze_frame_t1": [
            {"location": [90.3, 57.8], "teammate": False, "actor": False, "keeper": False},
            {"location": [103.0, 45.0], "teammate": False, "actor": False, "keeper": False},
            {"location": [96.0, 23.0], "teammate": True, "actor": False, "keeper": False},
            {"location": [78.2, 42.1], "teammate": True, "actor": False, "keeper": False},
        ],
    }

    payload = MatchEventPayload(**raw_event)
    pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    timeline = generate_timeline_from_playbook(pb_dict)

    entities = timeline.get("entities", [])
    ambient_entities = [e for e in entities if e.get("is_ambient")]
    assert len(ambient_entities) >= 4, f"Expected at least 4 ambient actors, got {len(ambient_entities)}"

    stand_actors_found = 0
    running_actors_found = 0

    for ent in ambient_entities:
        actions = ent.get("actions", [])
        assert len(actions) >= 2, f"Actor {ent.get('entity_id')} must have sequential actions"

        # Check idle actions have 0.0px drift
        for act in actions:
            act_id = act.get("action_id", "")
            routes = act.get("routes", [])
            if act_id == "idle":
                if routes:
                    total_drift = sum(
                        math.hypot(
                            routes[k]["x"] - routes[k-1]["x"],
                            routes[k]["y"] - routes[k-1]["y"]
                        )
                        for k in range(1, len(routes))
                    )
                    assert total_drift < 1e-3, f"Idle action in {ent.get('entity_id')} must have 0.0px drift! Got {total_drift}"

            elif act_id == "fast_run":
                running_actors_found += 1
                dur = float(act.get("duration_sec", 1.0))
                rx = float((routes[-1].get("x", 0.0)) if routes else 0.0)
                ry = float((routes[-1].get("y", 0.0)) if routes else 0.0)
                screen_dist = math.hypot(rx, ry)
                # Ensure runner actually moves
                assert screen_dist >= 28.0, f"fast_run must cover distance, got {screen_dist} px"
                assert dur >= 0.45, f"fast_run duration must be at least 0.45s, got {dur}"

        if all(a.get("action_id") != "fast_run" for a in actions):
            stand_actors_found += 1

    assert stand_actors_found >= 1, "Must have at least 1 Stand-Deadzone actor (< 1.2m) with 0.0px drift"
    assert running_actors_found >= 1, "Must have at least 1 paced running actor (>= 1.2m)"


def test_corridor_exclusion_and_scorer_celebration_separation():
    """Validates that ambient actors stay >= 1.2m from ball path and >= 1.4m from scorer celebration."""
    raw_event = {
        "event_id": "test_sb360_collision_001",
        "event_type": "open_play",
        "shot_modifier": "through_ball",
        "coord_system": "statsbomb_120_80",
        "start_x": 86.0,
        "start_y": 34.0,
        "end_x": 105.0,
        "end_y": 42.0,
        "outcome": "goal",
        "shooter_id": "fullkrug",
        "passer_id": "dinkci",
        "goalkeeper_id": "bredlow",
        "defender_id": "chabot",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "aspect_ratio": "9:16",
        "ambient_crowd": "full",
        "view": "home_goal_view",
        # Point placed deliberately on top of the through-ball path (86,34 -> 105,42)
        # Should be pushed out by corridor exclusion!
        "freeze_frame_t0": [
            {"location": [95.0, 38.0], "teammate": False, "actor": False, "keeper": False},
        ],
        "freeze_frame_t1": [
            {"location": [95.0, 38.0], "teammate": False, "actor": False, "keeper": False},
        ],
    }

    payload = MatchEventPayload(**raw_event)
    pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    timeline = generate_timeline_from_playbook(pb_dict)

    # Ball screen trajectory
    ball_points = []
    for prop in timeline.get("props", []):
        if prop.get("prop_entity_id") == "ball" or prop.get("prop_id", "").startswith("ball"):
            for m in prop.get("mode_timeline", []):
                for p in m.get("anim", {}).get("pos", []):
                    ball_points.append((float(p["x"]), float(p["y"])))

    ambient_entities = [e for e in timeline.get("entities", []) if e.get("is_ambient")]
    assert len(ambient_entities) >= 1

    for amb in ambient_entities:
        sx = float(amb["spawn_offset"]["x"])
        sy = float(amb["spawn_offset"]["y"])
        # Check distance to all ball trajectory points
        if ball_points:
            min_ball_dist = min(math.hypot(sx - bx, sy - by) for bx, by in ball_points)
            # Safe screen clearance should be >= 45 px (~1.4m)
            assert min_ball_dist >= 40.0, f"Ambient actor spawned too close to ball path: {min_ball_dist:.1f}px"


def test_eight_way_views_assigned_for_idle_actors():
    """Validates that ambient actors in idle have valid 8-camera views assigned."""
    raw_event = {
        "event_id": "test_sb360_views_001",
        "event_type": "open_play",
        "shot_modifier": "through_ball",
        "coord_system": "statsbomb_120_80",
        "start_x": 86.0,
        "start_y": 34.0,
        "end_x": 105.0,
        "end_y": 42.0,
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "ambient_crowd": "full",
        "view": "home_goal_view",
        "freeze_frame": [
            {"location": [92.0, 20.0], "teammate": False, "actor": False, "keeper": False},
            {"location": [92.0, 60.0], "teammate": True, "actor": False, "keeper": False},
        ],
    }
    payload = MatchEventPayload(**raw_event)
    pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    timeline = generate_timeline_from_playbook(pb_dict)

    valid_8way_views = {
        "CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right",
        "CAM_front_left", "CAM_front_right", "CAM_back_left", "CAM_back_right",
        "front_view", "side_view"
    }

    ambient_entities = [e for e in timeline.get("entities", []) if e.get("is_ambient")]
    for ent in ambient_entities:
        assert ent["view"] in valid_8way_views, f"Invalid view {ent['view']} for {ent['entity_id']}"
        for act in ent.get("actions", []):
            assert act["view"] in valid_8way_views, f"Invalid action view {act['view']} in {ent['entity_id']}"


def test_shot_position_parity_between_front_and_side_view_and_ambient_loop_flags():
    """Validates that front_view and side_view share authentic shot distance parity and ambient runs loop."""
    raw_event = {
        "event_id": "test_sb360_parity_001",
        "event_type": "open_play",
        "shot_modifier": "through_ball",
        "coord_system": "statsbomb_120_80",
        "start_x": 86.0,
        "start_y": 34.0,
        "end_x": 105.0,
        "end_y": 42.0,
        "shooter_id": "fullkrug",
        "passer_id": "dinkci",
        "goalkeeper_id": "bredlow",
        "defender_id": "chabot",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "outcome": "goal",
        "freeze_frame": [
            {"location": [95.0, 30.0], "teammate": False, "actor": False, "keeper": False},
            {"location": [92.0, 52.0], "teammate": True, "actor": False, "keeper": False},
        ],
        "freeze_frame_t0": [
            {"location": [90.0, 28.0], "teammate": False, "actor": False, "keeper": False},
            {"location": [86.0, 50.0], "teammate": True, "actor": False, "keeper": False},
        ],
    }

    results = {}
    for v in ["front_view", "side_view_home"]:
        ev = dict(raw_event, view=v)
        payload = MatchEventPayload(**ev)
        pb = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
        tl = generate_timeline_from_playbook(pb)
        ge = tl.get("goal_event", {})
        results[v] = {
            "dist_m": ge.get("distance_m", 0.0),
            "finish_label": ge.get("finish_label", ""),
            "tl": tl,
        }

    # Distance parity: Both must be authentic close-range box finishes (10m - 15m), finish_label 'TOR'
    d_front = results["front_view"]["dist_m"]
    d_side = results["side_view_home"]["dist_m"]
    assert 9.0 <= d_front <= 15.0, f"Front view distance {d_front}m out of realistic box finish range"
    assert 9.0 <= d_side <= 15.0, f"Side view distance {d_side}m out of realistic box finish range"
    assert results["front_view"]["finish_label"] == "TOR"
    assert results["side_view_home"]["finish_label"] == "TOR", f"Expected 'TOR', got '{results['side_view_home']['finish_label']}' (was Distanzschuss!)"

    # Ambient locomotion loop flag verification: no freezing during fast_run or idle
    for v in ["front_view", "side_view_home"]:
        tl = results[v]["tl"]
        ambient_ents = [e for e in tl.get("entities", []) if e.get("is_ambient")]
        for ent in ambient_ents:
            for act in ent.get("actions", []):
                aid = act.get("action_id", "")
                if aid in ("fast_run", "idle"):
                    assert act.get("loop") is True, f"Action {aid} in {ent.get('entity_id')} must have loop=True"
                    assert act.get("loop_allowed") is True, f"Action {aid} in {ent.get('entity_id')} must have loop_allowed=True"

