"""
WP 1 Invarianten-Tests für side_view: Open-Play-Parität, Turn-Ballführung & Kamera-Follow (Audit 1.4 & Audit 2).
"""
import math
from pathlib import Path

from pipeline.playbook_models import OpenPlayPlaybook
from pipeline.resolvers.open_play_steps import (
    StepContext,
    convert_player_tracks_to_steps,
    determine_step_view,
    execute_play_sequence,
)


def test_side_view_determine_step_view_axes(project_root: Path, pitch_side_home, bg_ctx_side_home):
    """
    Prüft, dass determine_step_view in side_view einen Screen-Bewegungsvektor (dx, dy)
    ohne doppelte Rotation den korrekten Kamera-Sprites zuordnet:
    - Lauf nach links (dx < 0, dy = 0)  -> CAM_side_left
    - Lauf nach rechts (dx > 0, dy = 0) -> CAM_side_right
    - Lauf nach oben zur Tribüne (dx = 0, dy < 0) -> CAM_back
    - Lauf nach unten zur Kamera (dx = 0, dy > 0) -> CAM_front
    """
    ctx = StepContext(
        project_root=project_root,
        pitch=pitch_side_home,
        bg_ctx=bg_ctx_side_home,
        view_id_str="side_view",
        is_front=False,
        is_away_goal=False,
        direction=-1.0,
    )
    assert determine_step_view(None, dx=-250.0, dy=0.0, ctx=ctx) == "CAM_side_left"
    assert determine_step_view(None, dx=250.0, dy=0.0, ctx=ctx) == "CAM_side_right"
    assert determine_step_view(None, dx=0.0, dy=-120.0, ctx=ctx) == "CAM_back"
    assert determine_step_view(None, dx=0.0, dy=120.0, ctx=ctx) == "CAM_front"


def test_side_view_turn_transition_and_exit_ball_pos_continuity(project_root: Path, pitch_side_home, bg_ctx_side_home):
    """
    Prüft in side_view (Auflage 3a/b/c):
    1. generate_turn_ball_keys nutzt den übergebenen Parameter exit_ball_pos als exakten Zielpunkt am Ende des Turns (0.000px Drift).
    2. Bei einem Pass-Step mit turn_transition='turn_to_run_r' aus CAM_side_left wechselt passer_view zu CAM_back (nicht hartcodiert zu CAM_side_right).
    """
    from pipeline.resolvers.open_play_steps import generate_turn_ball_keys
    from pipeline.playbook_models import PlayStep

    ctx = StepContext(
        project_root=project_root,
        pitch=pitch_side_home,
        bg_ctx=bg_ctx_side_home,
        view_id_str="side_view",
        is_front=False,
        is_away_goal=False,
        direction=-1.0,
    )
    target_exit = (1012.5, 1342.0)
    _, _, _, end_turn_pos = generate_turn_ball_keys(
        project_root=project_root,
        action_id="turn_to_run_r",
        view_id="CAM_side_left",
        pivot_pos=(1000.0, 1350.0),
        p_sc=0.30,
        ctx=ctx,
        t_start=1.0,
        turn_dur=0.7,
        s_frame=10,
        e_frame=30,
        start_ball_pos=(980.0, 1350.0),
        exit_ball_pos=target_exit,
    )
    err_exit = math.hypot(end_turn_pos[0] - target_exit[0], end_turn_pos[1] - target_exit[1])
    assert err_exit < 0.05, (
        f"generate_turn_ball_keys ignored exit_ball_pos={target_exit}, returned end_turn_pos={end_turn_pos} (err={err_exit:.2f}px)!"
    )

    # Pass-Step mit turn_transition='turn_to_run_r' nach Carry in CAM_side_left
    steps = [
        PlayStep(step_type="carry", actor="weiser", start_pos=(1400.0, 1350.0), target_pos=(1000.0, 1350.0), view_override="CAM_side_left", speed=6.5),
        PlayStep(step_type="pass", actor="weiser", secondary_actor="fullkrug", turn_transition="turn_to_run_r", pass_style="through_ball", start_pos=(1000.0, 1350.0), target_pos=(1000.0, 1250.0)),
        PlayStep(step_type="finish", actor="fullkrug", secondary_actor="bredlow", finish_type="power", finish_foot="right", outcome="goal", start_pos=(1000.0, 1250.0)),
    ]
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="side_view",
        cast={"passer": "weiser", "striker": "fullkrug", "gk": "bredlow"},
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        outcome="goal",
        target="goal_left_corner",
        steps=steps,
    )
    tl = execute_play_sequence(pb, steps, pitch_side_home, "side_view", bg_ctx_side_home)
    weiser_ent = next(e for e in tl["entities"] if e["player_id"] == "weiser")
    # Action 0: carry (CAM_side_left), Action 1: turn_to_run_r (CAM_side_left), Action 2: pass (must be CAM_back!)
    assert weiser_ent["actions"][2]["view"] == "CAM_back", (
        f"Expected CAM_back after turn_to_run_r from CAM_side_left in resolve_pass_step, got {weiser_ent['actions'][2]['view']}"
    )


def test_side_view_away_goal_camera_impact_follow(pitch_side_away, bg_ctx_side_away):
    """
    Prüft, dass die Kamera beim Schuss aufs rechte Tor (away_goal in side_view, x ≈ 2462)
    beim Einschlag (t_goal) zum rechten Tor schwenkt (x > 2000) statt zum hardcodierten linken Tor (x ≈ 175).
    """
    tracks = {
        "p1": {
            "player_id": "fullkrug",
            "role": "striker",
            "spawn_pos": {"x": 1800.0, "y": 1300.0},
            "initial_view": "CAM_side_right",
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 2050.0, "y": 1300.0}},
                {"action_type": "finish", "finish_type": "power", "finish_foot": "right", "outcome": "goal"},
            ],
        }
    }
    steps = convert_player_tracks_to_steps(tracks, pitch_side_away)
    pb = OpenPlayPlaybook.model_validate(
        {
            "playbook_type": "open_play",
            "view": "side_view",
            "aspect_ratio": "9:16",
            "zoom_strength": 2.5,
            "cast": {"striker": "fullkrug", "gk": "bredlow"},
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "outcome": "goal",
            "target": "goal_left_corner",
            "player_tracks": tracks,
        }
    )
    tl = execute_play_sequence(pb, steps, pitch_side_away, "side_view", bg_ctx_side_away)
    cam_track = tl.get("camera_track", [])
    impact_kf = cam_track[-3]
    assert impact_kf["x"] > 2000.0, (
        f"Camera impact keyframe in side_view (away_goal) panned to x={impact_kf['x']:.1f} (left goal) instead of right goal (x > 2000)!"
    )
