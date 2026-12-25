import pytest
import asyncio
import math
from api.main import get_view_anchor_config
from engine.pipeline.playbook_models import (
    PenaltyPlaybook,
    FreekickPlaybook,
    CornerPlaybook,
    OpenPlayPlaybook,
    LineupPlaybook,
)

@pytest.mark.anyio
async def test_view_anchors_endpoint_side_view_home_and_away():
    """Verifies that get_view_anchor_config provides synchronized anchors and matrices for UI."""
    home_cfg = await get_view_anchor_config("side_view", "home")
    assert home_cfg["view_id"] == "side_view"
    assert home_cfg["goal_side"] == "home"
    assert home_cfg["inv_matrix"] is not None
    assert len(home_cfg["inv_matrix"]) == 3
    gt_home = home_cfg["goal_targets"]
    assert "middle" in gt_home and "middle_high" in gt_home
    assert gt_home["middle"]["x"] == 360.0
    assert gt_home["middle"]["y"] == 855.0

    away_cfg = await get_view_anchor_config("side_view", "away")
    assert away_cfg["view_id"] == "side_view"
    assert away_cfg["goal_side"] == "away"
    assert away_cfg["inv_matrix"] is not None
    assert len(away_cfg["inv_matrix"]) == 3
    gt_away = away_cfg["goal_targets"]
    assert "middle" in gt_away and "middle_high" in gt_away
    assert gt_away["middle"]["x"] == 2199.0
    assert gt_away["middle"]["y"] == 855.0

def test_playbook_models_accept_side_view_and_away_side():
    """Verifies that all playbook Pydantic models validate view_id, goal_side, and is_away_goal."""
    models_to_test = [
        (PenaltyPlaybook, "penalty", {"ball_trajectory": "curveshoot", "target": "goal_left_corner", "cast": {"shooter": "weiser", "gk": "bredlow"}}),
        (FreekickPlaybook, "freekick", {"delivery_type": "direct_shot", "target": "goal_right_corner", "cast": {"shooter": "stiller", "gk": "schlager", "wall": []}}),
        (CornerPlaybook, "corner", {"corner_side": "left", "target": "goal_middle", "cast": {"kicker": "weiser", "striker": "fullkrug", "gk": "bredlow"}}),
        (OpenPlayPlaybook, "open_play", {"steps": []}),
        (LineupPlaybook, "lineup", {"cast": {"home_team": {"gk": "schlager", "players": [], "formation": "4-3-3"}, "away_team": {"gk": "bredlow", "players": [], "formation": "4-3-3"}}}),
    ]

    for model_cls, pb_type, extra_args in models_to_test:
        pb = model_cls(
            playbook_type=pb_type,
            view="side_view",
            view_id="side_view",
            goal_side="away",
            is_away_goal=True,
            **extra_args
        )
        assert pb.view == "side_view"
        assert pb.view_id == "side_view"
        assert pb.goal_side == "away"
        assert pb.is_away_goal is True

def test_side_view_away_penalty_and_freekick_orientation():
    """Verifies that side_view:away sets shooter facing right and GK facing left."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    # 1. Penalty
    pen_pb = {
        "playbook_type": "penalty",
        "out_name": "test_away_pen",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "ball_trajectory": "curveshoot",
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl_pen = generate_timeline_from_playbook(pen_pb)
    assert tl_pen["world"]["goal_side"] == "away"
    assert tl_pen["render"]["goal_side"] == "away"
    assert tl_pen["render"]["is_away_goal"] is True

    shooter_pen = next(e for e in tl_pen["entities"] if e["entity_id"] == "player_shooter")
    gk_pen = next(e for e in tl_pen["entities"] if e["entity_id"] == "player_gk")

    assert shooter_pen["view"] == "CAM_side_right"
    assert gk_pen["view"] == "CAM_side_left"

    # Shooter spawn X should be near away penalty spot (~1750-1785), GK at right goal line (~2145)
    assert shooter_pen["spawn_offset"]["x"] > 1700.0
    assert gk_pen["spawn_offset"]["x"] > 2100.0

    # 2. Freekick
    fk_pb = {
        "playbook_type": "freekick",
        "out_name": "test_away_fk",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "ball_trajectory": "curveshoot",
        "delivery_type": "direct_shot",
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow", "wall": ["default_germany", "default_germany"]}
    }
    tl_fk = generate_timeline_from_playbook(fk_pb)
    assert tl_fk["world"]["goal_side"] == "away"
    assert tl_fk["render"]["goal_side"] == "away"
    assert tl_fk["render"]["is_away_goal"] is True

    shooter_fk = next(e for e in tl_fk["entities"] if e["entity_id"] == "player_shooter")
    gk_fk = next(e for e in tl_fk["entities"] if e["entity_id"] == "player_gk")
    wall_fk = [e for e in tl_fk["entities"] if "wall" in e["entity_id"]]

    assert shooter_fk["view"] == "CAM_side_right"
    assert gk_fk["view"] == "CAM_side_left"
    for w in wall_fk:
        assert w["view"] == "CAM_front_left"

def test_side_view_away_composite_job_resolution(project_root):
    """Verifies that composite layer builder selects away assets and net wobble for side_view:away."""
    from pathlib import Path
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.core.background import resolve_background
    from config.path_resolver import load_paths_config
    from engine.pipeline.timeline_to_composite import _build_goal_and_net_layers

    paths_cfg = load_paths_config(project_root / "config" / "paths_config.json")
    pb_data = {
        "playbook_type": "penalty",
        "out_name": "test_away_pen",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "ball_trajectory": "curveshoot",
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl = generate_timeline_from_playbook(pb_data)
    bg_ctx = resolve_background(tl["world"], paths_cfg)
    assert bg_ctx["goal_side"] == "away"
    assert any(k in bg_ctx["bg_src"].replace("\\", "/") for k in ("away_side/field_away_side.png", "away_side/pitch_away_side.png"))

    layers = _build_goal_and_net_layers("side_view", project_root / "assets", 5.0, [], tl["render"], tl)
    layer_names = {l["name"]: l for l in layers}

    assert any(k in layer_names for k in ("bg_net_static_side_view", "bg_net_pre_side_view", "bg_net_wobble_top_left_side_view"))
    assert any("net_away_side.png" in l.get("png", "") for l in layers if "net" in l["name"])
    assert "bg_goal_mask_side_view" in layer_names
    assert "goal_away_side.png" in layer_names["bg_goal_mask_side_view"]["png"]


def test_fix1_celebration_turn_direction_home_and_away():
    """Fix 1: Verifies correct celebration turn (turn_to_run_r for away, turn_to_run_l for home) in side_view."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    # Away Goal: shooter faces CAM_side_right -> turns towards camera (+Y) via turn_to_run_r -> CAM_front
    pb_away = {
        "playbook_type": "penalty",
        "out_name": "test_cel_away",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "is_goal": True,
        "ball_trajectory": "curveshoot",
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl_away = generate_timeline_from_playbook(pb_away)
    shooter_away = next(e for e in tl_away["entities"] if e["entity_id"] == "player_shooter")
    actions_away = [a["action_id"] for a in shooter_away["actions"]]
    assert "turn_to_run_r" in actions_away
    assert "turn_to_run_l" not in actions_away

    # Home Goal: shooter faces CAM_side_left -> turns towards camera (+Y) via turn_to_run_l -> CAM_front
    pb_home = {
        "playbook_type": "penalty",
        "out_name": "test_cel_home",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "home",
        "is_away_goal": False,
        "is_goal": True,
        "ball_trajectory": "curveshoot",
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl_home = generate_timeline_from_playbook(pb_home)
    shooter_home = next(e for e in tl_home["entities"] if e["entity_id"] == "player_shooter")
    actions_home = [a["action_id"] for a in shooter_home["actions"]]
    assert "turn_to_run_l" in actions_home
    assert "turn_to_run_r" not in actions_home


def test_fix2_gk_jump_to_sit_roll_direction_and_freeze_duration():
    """Fix 2: Verifies GK jump_r -> roll_to_sit_right, jump_l -> roll_to_sit_left, and freeze_dur <= scene duration."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "penalty",
        "out_name": "test_gk_roll",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "is_goal": True,
        "ball_trajectory": "curveshoot",
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl = generate_timeline_from_playbook(pb)
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    actions = gk["actions"]

    jump_idx = next(i for i, a in enumerate(actions) if "gk_jump" in a["action_id"])
    jump_action = actions[jump_idx]["action_id"]
    next_action = actions[jump_idx + 1]["action_id"]

    if "_r" in jump_action:
        assert next_action == "roll_to_sit_right"
    else:
        assert next_action == "roll_to_sit_left"

    # Verify freeze duration doesn't have legacy +15s buffer
    total_dur = tl["render"]["duration_sec"]
    freeze_action = actions[-1]
    assert freeze_action["duration_sec"] < total_dur


def test_fix3_dynamic_scoreboard_drawtext_on_goal():
    """Fix 3: Verifies dynamic drawtext score entries with lt(t, t_goal) and gte(t, t_goal) when goal is scored."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "penalty",
        "out_name": "test_dynamic_score",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "is_goal": True,
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "match_context": {
            "home_team": "Werder Bremen",
            "away_team": "VfB Stuttgart",
            "home_score": 0,
            "away_score": 0,
            "time_str": "45:00"
        },
        "ball_trajectory": "curveshoot",
        "target": "goal_left_corner",
        "cast": {"shooter": "fullkrug", "gk": "bredlow"}
    }
    tl = generate_timeline_from_playbook(pb)
    assert "goal_event" in tl
    assert tl["goal_event"]["is_goal"] is True
    t_goal = tl["goal_event"]["t_goal"]
    assert t_goal > 0.0

    ui_elements = tl.get("ui_elements", [])
    assert ui_elements, "ui_elements should be generated"

    home_score_items = [e for e in ui_elements if e.get("type") == "drawtext" and e.get("sub_type") == "home_score"]
    assert len(home_score_items) == 2, "Scoring team must have 2 dynamic drawtext items"

    pre_goal = next(e for e in home_score_items if "lt(t" in str(e.get("enable", "")))
    post_goal = next(e for e in home_score_items if "gte(t" in str(e.get("enable", "")))

    assert pre_goal["text"] == "0"
    assert post_goal["text"] == "1"
    assert f"lt(t, {round(t_goal, 3)})" in pre_goal["enable"]
    assert f"gte(t, {round(t_goal, 3)})" in post_goal["enable"]


def test_fix4_composite_job_root_bg_presence(project_root):
    """Fix 4: Verifies composite.json has root 'bg' field pointing to field image."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.core.background import resolve_background
    from engine.pipeline.core.composite_builder import build_composite_job
    from config.path_resolver import load_paths_config

    paths_cfg = load_paths_config(project_root / "config" / "paths_config.json")
    pb_away = {
        "playbook_type": "penalty",
        "out_name": "test_bg_away",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "ball_trajectory": "curveshoot",
        "target": "goal_left_corner",
        "cast": {"shooter": "weiser", "gk": "bredlow"}
    }
    tl_away = generate_timeline_from_playbook(pb_away)
    bg_ctx_away = resolve_background(tl_away["world"], paths_cfg)
    job_away = build_composite_job(tl_away, {}, bg_ctx_away, [])

    assert "bg" in job_away, "Root 'bg' must exist in composite job"
    assert "src" in job_away["bg"]
    assert any(k in job_away["bg"]["src"] for k in ("field_away_side.png", "pitch_away_side.png"))


def test_freekick_distance_calculation_front_view_away(project_root):
    """
    Verifies that in front_view:away, freekick distance calculation measures to the
    front goal at lx = -52.5m (yielding ~21-25m for box-edge clicks), NOT to +52.5m (~83m).
    """
    index_html = (project_root / "api" / "index.html").read_text(encoding="utf-8")
    
    # 1. Verify JS logic in api/index.html
    assert "function calculateFreekickDistance" in index_html
    assert "const targetGoalX = (vId === 'side_view' && gSide === 'away') ? 52.5 : -52.5;" in index_html

    # 2. Verify with actual Pitch homography for front_view:away
    from engine.pipeline.core.pitch import Pitch
    from engine.pipeline.core.background import resolve_background
    from config.path_resolver import load_paths_config

    paths_cfg = load_paths_config(project_root / "config" / "paths_config.json")
    bg_away = resolve_background({"view_id": "front_view", "goal_side": "away"}, paths_cfg)
    pitch_away = Pitch(bg_ctx=bg_away)

    # Box edge in front_view: x=1280, y=870
    lx, ly = pitch_away.screen_to_logical(1280.0, 870.0)
    
    # In front_view, target goal is at -52.5m
    v_id = "front_view"
    g_side = "away"
    target_goal_x = 52.5 if (v_id == "side_view" and g_side == "away") else -52.5
    assert target_goal_x == -52.5

    dist = math.hypot(abs(lx - target_goal_x), ly)
    assert 20.0 < dist < 24.0, f"Distance in front_view:away should be ~21.7m, got {dist:.1f}m (must not be 83m!)"


def test_open_play_ui_rebound_controls_gk_guard_and_preview_wiring(project_root):
    """Verifies goal_side preservation, defending GK guard, sequencer rebound/block controls, and preview canvas fixes."""
    html = (project_root / "api" / "index.html").read_text(encoding="utf-8")
    # Commit 2: goal_side & GK guard + sequencer/legacy rebound controls
    assert "function _resolveNeutralGoalSide()" in html
    assert "const explicitHome = val.endsWith(':home');" in html
    assert "function guardDefendingGkValue(gkVal, defId, atkId)" in html
    assert 'id="p_gk_guard_hint"' in html
    assert '<option value="defender_block"' in html
    assert '<option value="rebound"' in html
    assert "isReboundFinishCard" in html
    assert "outcome === 'gk_block' || outcome === 'defender_block' || outcome === 'miss_post'" in html

    # Commit 3: preview outcome badges, rebound arrows, gk_parry default, GK marker, side_view coords
    assert "'🧤 FESTGEHALTEN'" in html
    assert "'❌ VORBEI'" in html
    assert "'🥅 PFOSTEN'" in html
    assert "'💥 ABPRALLER'" in html
    assert "function _drawSequencerGkMarker()" in html
    assert "sideGoalX = (opViewInfo.goal_side === 'away') ? 2145.5 : 413.5;" in html



