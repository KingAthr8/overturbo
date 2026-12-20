import pytest
from engine.pipeline.playbook_models import PenaltyPlaybook, FreekickPlaybook, ViewType
from engine.pipeline.playbook_helpers import trim_timeline_for_replay
from engine.pipeline.timeline_to_composite import _apply_side_view_celebration_zoom
from engine.pipeline.core.pitch import transform_point_between_views, transform_cam_between_views
from config.path_resolver import load_paths_config


@pytest.fixture
def paths_cfg(project_root):
    return load_paths_config(project_root / "config" / "paths_config.json")


def test_cross_conversion_side_away_to_front_away(paths_cfg):
    """
    WP D Part 1 Acceptance Test:
    Cross-conversion between side_view:away and front_view:away reflects coordinates.
    """
    # Penalty spot in side_view:away (x=1782.5, y=870.0) -> front_view:away
    pt_side_away = (1782.5, 870.0)
    pt_front_away = transform_point_between_views(
        pt_side_away[0], pt_side_away[1],
        from_view="side_view:away", from_goal_side="",
        to_view="front_view:away", to_goal_side="",
        paths_cfg=paths_cfg,
    )
    # In front_view:away, penalty spot is centered laterally (~1275) and vertically around ~780
    assert abs(pt_front_away[0] - 1274.9) < 2.0, f"X mismatch: {pt_front_away[0]}"
    assert abs(pt_front_away[1] - 780.2) < 2.0, f"Y mismatch: {pt_front_away[1]}"

    # Roundtrip precision: front_view:away -> side_view:away
    pt_back = transform_point_between_views(
        pt_front_away[0], pt_front_away[1],
        from_view="front_view:away", from_goal_side="",
        to_view="side_view:away", to_goal_side="",
        paths_cfg=paths_cfg,
    )
    assert abs(pt_back[0] - pt_side_away[0]) < 0.5, f"X roundtrip mismatch: {pt_back[0]}"
    assert abs(pt_back[1] - pt_side_away[1]) < 0.5, f"Y roundtrip mismatch: {pt_back[1]}"

    # Camera transformation: CAM_side_right (towards away goal) -> CAM_back in front_view:away
    cam_front = transform_cam_between_views("CAM_side_right", "side_view:away", "", "front_view:away", "")
    assert cam_front == "CAM_back", f"Camera angle mismatch: {cam_front}"


def test_side_view_celebration_zoom_16_9():
    """
    WP D Part 2 Acceptance Test:
    Dynamic Celebration Zoom in 16:9 side_view:
    - Normal camera zoom: 1.0 until t_goal + 0.35s
    - Eases smoothly into zoom = 1.85 at duration_sec
    - Targets shooter position (y = shooter_y - 55.0)
    """
    job = {}
    bg_ctx = {"view_id": "side_view:home"}
    render = {
        "goal_event": {"is_goal": True, "t_goal": 3.5},
    }
    timeline = {
        "entities": [
            {
                "entity_id": "shooter",
                "actions": [
                    {"action_id": "raise_arms", "duration_sec": 2.0}
                ]
            }
        ]
    }
    all_layers = [
        {
            "entity_id": "shooter",
            "t_start": 3.85,
            "t_end": 5.5,
            "anim": {
                "pos": [
                    {"t": 3.85, "x": 600.0, "y": 920.0},
                    {"t": 5.5, "x": 650.0, "y": 920.0},
                ]
            }
        }
    ]

    duration_sec = 5.5
    out_w, out_h = 2560, 1440

    _apply_side_view_celebration_zoom(
        job=job,
        bg_ctx=bg_ctx,
        render=render,
        timeline=timeline,
        all_layers=all_layers,
        duration_sec=duration_sec,
        out_w=out_w,
        out_h=out_h,
    )

    assert "camera" in job, "Camera track should be created for 16:9 side_view celebration zoom"
    cam = job["camera"]
    zoom_kfs = cam["anim"]["zoom"]
    pos_kfs = cam["anim"]["pos"]

    # Verify Zoom Keyframes (Fast snap in 0.9s, then lock on celebration)
    assert len(zoom_kfs) == 4
    # 1. t = 0.0 -> zoom = 1.0
    assert zoom_kfs[0]["t"] == 0.0
    assert zoom_kfs[0]["zoom"] == 1.0

    # 2. t = t_goal + 0.35s (3.85s) -> zoom = 1.0, ease = ease_in_out
    assert zoom_kfs[1]["t"] == 3.85
    assert zoom_kfs[1]["zoom"] == 1.0
    assert zoom_kfs[1]["ease"] == "ease_in_out"

    # 3. Commit ea7190f: pan_dur=0.75s -> t_arrival = 3.85 + 0.75 = 4.6s
    assert zoom_kfs[2]["t"] == 4.6
    assert zoom_kfs[2]["zoom"] == 1.85
    assert zoom_kfs[2]["ease"] == "ease_in_out"

    # 4. t = duration_sec (5.5s) -> holds zoom = 1.85 for remaining celebration
    assert zoom_kfs[3]["t"] == 5.5
    assert zoom_kfs[3]["zoom"] == 1.85

    # Verify Pos Keyframes
    assert len(pos_kfs) == 4
    # Center framing until t_goal + 0.35s
    assert pos_kfs[0]["x"] == 1280.0 and pos_kfs[0]["y"] == 720.0
    assert pos_kfs[1]["x"] == 1280.0 and pos_kfs[1]["y"] == 720.0
    # Commit ea7190f: pan_dur=0.75s -> t_arrival = 3.85 + 0.75 = 4.6s
    assert pos_kfs[2]["t"] == 4.6
    assert pos_kfs[2]["y"] == 865.0
    # Final frame focuses on shooter (x=650.0, y=920.0 - 55.0 = 865.0)
    assert pos_kfs[3]["t"] == 5.5
    assert pos_kfs[3]["x"] == 650.0
    assert pos_kfs[3]["y"] == 865.0  # 920.0 - 55.0


def test_side_view_celebration_zoom_ignored_on_front_view_or_no_goal():
    """
    Celebration zoom should NOT trigger on front_view or when no goal was scored.
    """
    # 1. front_view
    job_front = {}
    _apply_side_view_celebration_zoom(
        job=job_front,
        bg_ctx={"view_id": "front_view:home"},
        render={"goal_event": {"is_goal": True, "t_goal": 3.5}},
        timeline={"entities": [{"entity_id": "shooter"}]},
        all_layers=[],
        duration_sec=5.5,
    )
    assert "camera" not in job_front, "Celebration zoom should not trigger in front_view"

    # 2. No goal (is_goal = False)
    job_miss = {}
    _apply_side_view_celebration_zoom(
        job=job_miss,
        bg_ctx={"view_id": "side_view:home"},
        render={"goal_event": {"is_goal": False, "t_goal": 0.0}},
        timeline={"entities": [{"entity_id": "shooter"}]},
        all_layers=[],
        duration_sec=5.5,
    )
    assert "camera" not in job_miss, "Celebration zoom should not trigger when is_goal is False"


def test_smart_replay_trimming_window_and_overlay():
    """
    WP D Part 3 Acceptance Test:
    Smart Replay Trimming of front_view timeline:
    - Window starts at max(0.0, t_kick - 1.2s)
    - Window ends at min(duration, t_goal + 1.6s)
    - Shifts goal_event, props, entities, and camera
    - Adds broadcast 'REPLAY' badge to ui_elements
    """
    timeline = {
        "duration": 6.5,
        "render": {
            "duration_sec": 6.5,
            "goal_event": {"is_goal": True, "t_goal": 3.6},
        },
        "goal_event": {"is_goal": True, "t_goal": 3.6},
        "props": [
            {
                "prop_entity_id": "ball",
                "prop_id": "ball_standard",
                "mode_timeline": [
                    {"prop_mode_id": "ball_still", "t_start": 0.0, "t_end": 2.4},
                    {"prop_mode_id": "ball_flight", "t_start": 2.4, "t_end": 3.6},
                    {"prop_mode_id": "post_goal_bounce", "t_start": 3.6, "t_end": 6.5},
                ]
            }
        ],
        "entities": [
            {
                "entity_id": "shooter",
                "t_offset": 0.0,
                "actions": [
                    {"action_id": "idle", "duration_sec": 1.4},
                    {"action_id": "run", "duration_sec": 0.8},
                    {"action_id": "penalty_kick", "duration_sec": 0.4},
                    {"action_id": "raise_arms", "duration_sec": 3.9},
                ]
            }
        ],
        "ui_elements": [
            {
                "type": "drawtext",
                "sub_type": "home_score",
                "text": "1",
                "enable": "gte(t, 3.6)"
            }
        ]
    }

    trimmed = trim_timeline_for_replay(timeline)

    # Calculation:
    # t_kick = 2.4s
    # t_goal = 3.6s
    # t_start = max(0.0, 2.4 - 1.2) = 1.2s
    # t_end = min(6.5, 3.6 + 1.6) = 5.2s
    # replay_duration = 5.2 - 1.2 = 4.0s
    assert trimmed["render"]["duration_sec"] == 4.0
    assert trimmed["duration"] == 4.0
    assert trimmed["render"]["replay_window"] == {"t_start": 1.2, "t_end": 5.2}

    # Shifted goal_event: 3.6 - 1.2 = 2.4s
    assert trimmed["goal_event"]["t_goal"] == 2.4
    assert trimmed["render"]["goal_event"]["t_goal"] == 2.4

    # Props trimming:
    ball_modes = trimmed["props"][0]["mode_timeline"]
    # Still segment was [0.0, 2.4], now starts at 0.0 (1.2 - 1.2) and ends at 1.2 (2.4 - 1.2)
    assert ball_modes[0]["t_start"] == 0.0
    assert ball_modes[0]["t_end"] == 1.2
    # Flight segment was [2.4, 3.6], now [1.2, 2.4]
    assert ball_modes[1]["t_start"] == 1.2
    assert ball_modes[1]["t_end"] == 2.4
    # Bounce was [3.6, 6.5], now [2.4, 4.0] (clamped to replay duration 4.0)
    assert ball_modes[2]["t_start"] == 2.4
    assert ball_modes[2]["t_end"] == 4.0

    # REPLAY overlay badge in ui_elements
    ui_elems = trimmed["ui_elements"]
    replay_badges = [u for u in ui_elems if u.get("sub_type") == "replay_badge"]
    assert len(replay_badges) == 1, "Expected broadcast 'REPLAY' badge in ui_elements"
    badge = replay_badges[0]
    assert badge["type"] == "overlay"
    assert badge.get("style") == "dark_glass"
    assert "replay_badge" in str(badge.get("src", ""))
    assert "W-w-" in str(badge.get("x", ""))


def test_smart_replay_trimming_with_assist_event():
    """
    When an assist / cross event precedes the kick, replay starts at max(0.0, t_assist - 0.2s).
    """
    timeline = {
        "duration": 7.0,
        "render": {
            "duration_sec": 7.0,
            "goal_event": {"is_goal": True, "t_goal": 4.0},
        },
        "goal_event": {"is_goal": True, "t_goal": 4.0},
        "props": [
            {
                "prop_entity_id": "ball",
                "mode_timeline": [
                    {"prop_mode_id": "ball_flight", "t_start": 1.5, "t_end": 2.8},  # cross
                    {"prop_mode_id": "ball_flight", "t_start": 2.8, "t_end": 4.0},  # shot
                    {"prop_mode_id": "ball_bounce", "t_start": 4.0, "t_end": 7.0},
                ]
            }
        ],
        "entities": []
    }

    trimmed = trim_timeline_for_replay(timeline)

    # t_assist = 1.5s
    # t_kick = 2.8s
    # t_start = max(0.0, 1.5 - 0.2) = 1.3s
    # t_end = min(7.0, 4.0 + 1.6) = 5.6s
    # duration = 5.6 - 1.3 = 4.3s
    assert trimmed["render"]["replay_window"]["t_start"] == 1.3
    assert trimmed["render"]["replay_window"]["t_end"] == 5.6
    assert trimmed["render"]["duration_sec"] == 4.3
    assert trimmed["goal_event"]["t_goal"] == 2.7  # 4.0 - 1.3


def test_playbook_model_view_type_accepts_side_to_front_replay():
    """
    Verifies that PenaltyPlaybook and FreekickPlaybook validate 'side_to_front_replay'.
    """
    pen = PenaltyPlaybook(
        playbook_type="penalty",
        view="side_to_front_replay",
        target="goal_left_corner",
        is_goal=True,
        cast={"shooter": "fullkrug", "gk": "schlager"},
    )
    assert pen.view == "side_to_front_replay"

    fk = FreekickPlaybook(
        playbook_type="freekick",
        view="side_to_front_replay",
        target="goal_left_corner",
        is_goal=True,
        cast={"shooter": "fullkrug", "gk": "schlager", "wall": ["p1", "p2", "p3", "p4"]},
    )
    assert fk.view == "side_to_front_replay"
