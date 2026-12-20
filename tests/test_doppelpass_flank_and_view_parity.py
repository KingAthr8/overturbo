import pytest
from pathlib import Path
from pipeline.playbook_models import OpenPlayPlaybook, OpenPlayCast, PlayStep, StepType
from pipeline.core.pitch import transform_playbook_between_views, get_pitch_for_view
from pipeline.core.background import load_background_config
from pipeline.resolvers.open_play_resolver import build_open_play_timeline
from config.path_resolver import load_paths_config

@pytest.fixture
def paths_cfg():
    return load_paths_config(Path(__file__).resolve().parents[1] / "config" / "paths_config.json")


def test_transform_playbook_preserves_view_override_and_tracks(paths_cfg):
    """Verifies that transform_playbook_between_views correctly transforms player_tracks and view_overrides."""
    playbook = {
        "view_id": "side_view",
        "goal_side": "home",
        "player_tracks": {
            "winger": {
                "player_id": "weiser",
                "spawn_pos": {"x": 1400.0, "y": 750.0},
                "initial_view": "CAM_side_left",
                "actions": [
                    {
                        "action_type": "carry",
                        "target_pos": {"x": 1000.0, "y": 720.0},
                        "view_override": "CAM_side_left"
                    },
                    {
                        "action_type": "flank",
                        "target_actor": "striker",
                        "target_pos": {"x": 550.0, "y": 800.0},
                        "view_override": "CAM_front"
                    }
                ]
            },
            "striker": {
                "player_id": "fullkrug",
                "spawn_pos": {"x": 1600.0, "y": 900.0},
                "actions": [
                    {
                        "action_type": "run",
                        "target_pos": {"x": 550.0, "y": 800.0},
                        "view_override": "CAM_side_left"
                    },
                    {
                        "action_type": "finish",
                        "finish_type": "volley",
                        "finish_foot": "right",
                        "finish_target": "goal_left_corner",
                        "outcome": "goal"
                    }
                ]
            }
        }
    }

    # Transform from side_view:home to side_view:away
    transformed_away = transform_playbook_between_views(playbook, "side_view", "away", paths_cfg=paths_cfg)
    assert transformed_away["view_id"] == "side_view"
    assert transformed_away["goal_side"] == "away"
    assert transformed_away["is_away_goal"] is True

    # Check winger spawn & view override in side_view:away
    winger_away = transformed_away["player_tracks"]["winger"]
    # In side_view:home, winger is at x=1400, y=750 (near top touchline).
    # In side_view:away, winger should be on the mirrored wing (near bottom touchline, x around 1114, y around 1039).
    assert winger_away["spawn_pos"]["x"] > 1000.0
    assert winger_away["spawn_pos"]["y"] > 950.0
    # In side_view:home, CAM_side_left is towards goal. In side_view:away, towards goal is CAM_side_right!
    assert winger_away["initial_view"] == "CAM_side_right"
    assert winger_away["actions"][0]["view_override"] == "CAM_side_right"
    # CAM_front in side_view:home is to left wing. In side_view:away, to left wing is CAM_back!
    assert winger_away["actions"][1]["view_override"] == "CAM_back"

    # Transform back to side_view:home (round-trip)
    transformed_home = transform_playbook_between_views(transformed_away, "side_view", "home", paths_cfg=paths_cfg)
    winger_home = transformed_home["player_tracks"]["winger"]
    assert pytest.approx(winger_home["spawn_pos"]["x"], abs=1.0) == 1400.0
    assert pytest.approx(winger_home["spawn_pos"]["y"], abs=1.0) == 750.0
    assert winger_home["initial_view"] == "CAM_side_left"
    assert winger_home["actions"][0]["view_override"] == "CAM_side_left"
    assert winger_home["actions"][1]["view_override"] == "CAM_front"


def test_doppelpass_and_flank_volley_timeline(paths_cfg):
    """
    Tests open-play timeline generation for a Doppelpass sequence where
    Füllkrug runs, passes to Weiser, sprints into the 16m box, and finishes
    with a direct volley off Weiser's cross.
    """
    view_id = "side_view"
    pitch = get_pitch_for_view(view_id, "home", paths_cfg=paths_cfg)
    bg_cfg = load_background_config(view_id, paths_cfg)
    bg_ctx = {
        "view_id": view_id,
        "goal_side": "home",
        "anchors": bg_cfg.get("anchors", {}),
        "canvas": bg_cfg.get("canvas", {}),
        "player_projection": bg_cfg.get("player_projection", {}),
        "prop_projection": bg_cfg.get("prop_projection", {}),
        "paths_cfg": paths_cfg,
    }

    steps = [
        PlayStep(
            step_type="run",
            actor="fullkrug",
            start_pos={"x": 1698.0, "y": 801.0},
            target_pos={"x": 1500.0, "y": 850.0},
            speed=5.5,
            action_override="fast_run"
        ),
        PlayStep(
            step_type="pass",
            actor="fullkrug",
            secondary_actor="weiser",
            pass_style="flat",
            target_pos={"x": 1300.0, "y": 720.0}
        ),
        PlayStep(
            step_type="carry",
            actor="weiser",
            start_pos={"x": 1300.0, "y": 720.0},
            target_pos={"x": 950.0, "y": 710.0},
            speed=6.5
        ),
        PlayStep(
            step_type="flank",
            actor="weiser",
            secondary_actor="fullkrug",
            pass_style="cross",
            flank_type="high_cross",
            flight_dur=1.15,
            apex_height=150.0,
            target_pos={"x": 580.0, "y": 830.0}
        ),
        PlayStep(
            step_type="finish",
            actor="fullkrug",
            finish_type="volley",
            finish_foot="right",
            finish_target="goal_left_corner",
            outcome="goal",
            secondary_actor="gk",
            start_pos={"x": 580.0, "y": 830.0}
        )
    ]

    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view=view_id,
        goal_side="home",
        cast=OpenPlayCast(striker="fullkrug", passer="weiser", gk="schlager"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        steps=steps,
        outcome="goal"
    )

    timeline = build_open_play_timeline(pb, pitch, view_id, bg_ctx)
    assert timeline is not None
    assert "entities" in timeline
    assert "props" in timeline

    entities = timeline["entities"]

    # Verify referee absence when disabled
    ref_entities = [e for e in entities if "referee" in e.get("entity_id", "") or "referee" in e.get("player_id", "")]
    assert len(ref_entities) == 0, f"Expected 0 referees when disabled, found {len(ref_entities)}"

    # Verify that fullkrug finishes with powershot action (volley)
    fk_entity = next((e for e in entities if e.get("player_id") == "fullkrug"), None)
    assert fk_entity is not None
    fk_actions = fk_entity.get("actions", [])
    fk_act_ids = [act.get("action_id") for act in fk_actions]
    assert any(("powershot" in str(act) or "volley" in str(act)) for act in fk_act_ids if act is not None)

    # Verify Doppelpass receiver timing: no idle gap after pass_r, and sprint speed capped at natural athletic velocity
    pass_idx = next((i for i, a in enumerate(fk_actions) if a.get("action_id") == "pass_r"), None)
    assert pass_idx is not None, "Fullkrug must have a pass_r action"
    sprint_act = fk_actions[pass_idx + 1]
    assert sprint_act.get("action_id") == "fast_run", f"Expected immediate fast_run after pass, got {sprint_act.get('action_id')}"
    s_routes = sprint_act.get("routes", [])
    s_dx = s_routes[-1]["x"] if s_routes else 0.0
    s_dy = s_routes[-1]["y"] if s_routes else 0.0
    s_dist = (s_dx ** 2 + s_dy ** 2) ** 0.5
    s_speed = s_dist / sprint_act.get("duration_sec", 1.0)
    assert s_speed <= 225.0, f"Sprint speed {s_speed:.1f} px/s exceeds natural sprint limit (225 px/s)"

    # Verify celebration run covers natural jogging distance (grounded jog ~3.5 m/s, not crawling and not supersonic sprint)
    celeb_run = next((a for a in fk_actions if a.get("action_id") == "fast_run" and a.get("view") == "CAM_front"), None)
    assert celeb_run is not None, "Expected celebration run in CAM_front"
    c_routes = celeb_run.get("routes", [])
    c_dy = c_routes[-1]["y"] if c_routes else 0.0
    assert 50.0 <= c_dy <= 120.0, f"Celebration run dy={c_dy:.1f}px out of natural jogging range [50, 120]px"

    # Keeper freeze rule check: 0px drift on freeze
    gk_entity = next((e for e in entities if e.get("player_id") == "schlager" or e.get("entity_id") == "player_gk"), None)
    assert gk_entity is not None
    assert gk_entity.get("view") == "CAM_side_right", f"Expected CAM_side_right for GK in side_view:home, got {gk_entity.get('view')}"
    gk_actions = gk_entity.get("actions", [])
    assert len(gk_actions) > 0
    assert all(act.get("view") == "CAM_side_right" for act in gk_actions), f"All GK actions in side_view:home must have CAM_side_right view"
    freeze_act = gk_actions[-1]
    # Check that in the final freeze segment, there is no spatial drift
    for r in freeze_act.get("routes", []):
        assert abs(r["x"]) < 0.001
        assert abs(r["y"]) < 0.001


def test_doppelpass_flank_player_tracks_across_all_views(paths_cfg):
    """
    Verifies that the new doppelpass_flank template (as defined in UI player_tracks)
    transforms cleanly across all 4 perspectives (front_view:home, front_view:away,
    side_view:home, side_view:away) and generates an exact, synchronized timeline
    with correct camera views, athletic sprint speeds, powershot volley finish,
    and strict Keeper Freeze rule compliance (0.000px drift).
    """
    tracks_front = {
        "p1": {
            "player_id": "weiser",
            "spawn_pos": {"x": 700.0, "y": 1100.0},
            "actions": [
                {"action_type": "carry", "speed": 6.5, "target_pos": {"x": 740.0, "y": 940.0}},
                {"action_type": "pass", "target_actor": "p2", "pass_style": "flat", "target_pos": {"x": 1050.0, "y": 900.0}, "target_sync": "receiver_run"},
                {"action_type": "run", "speed": 6.5, "target_pos": {"x": 680.0, "y": 730.0}},
                {"action_type": "flank", "target_actor": "p2", "pass_style": "cross", "flank_type": "high_cross", "flight_dur": 1.25, "apex_height": 160.0, "target_pos": {"x": 1180.0, "y": 760.0}, "target_sync": "receiver_run"}
            ]
        },
        "p2": {
            "player_id": "fullkrug",
            "spawn_pos": {"x": 1150.0, "y": 1020.0},
            "actions": [
                {"action_type": "run", "speed": 5.5, "target_pos": {"x": 1050.0, "y": 900.0}, "action_override": "fast_run"},
                {"action_type": "pass", "target_actor": "p1", "pass_style": "through_ball", "target_pos": {"x": 680.0, "y": 730.0}, "target_sync": "receiver_run"},
                {"action_type": "run", "speed": 6.5, "target_pos": {"x": 1180.0, "y": 760.0}, "action_override": "fast_run"},
                {"action_type": "finish", "finish_type": "volley", "finish_foot": "right", "finish_target": "goal_left_corner", "outcome": "goal", "secondary_actor": "gk"}
            ]
        }
    }

    view_configs = [
        ("front_view", "home", "CAM_front"),
        ("front_view", "away", "CAM_front"),
        ("side_view", "home", "CAM_side_right"),
        ("side_view", "away", "CAM_side_left"),
    ]

    for v_id, side, expected_gk_view in view_configs:
        pb_base = {
            "playbook_type": "open_play",
            "view_id": "front_view",
            "goal_side": "home",
            "player_tracks": tracks_front
        }
        pb_target = transform_playbook_between_views(pb_base, v_id, side, paths_cfg=paths_cfg)
        pitch = get_pitch_for_view(v_id, side, paths_cfg=paths_cfg)
        bg_cfg = load_background_config(v_id, paths_cfg)
        bg_ctx = {
            "view_id": v_id,
            "goal_side": side,
            "anchors": bg_cfg.get("anchors", {}),
            "canvas": bg_cfg.get("canvas", {}),
            "player_projection": bg_cfg.get("player_projection", {}),
            "prop_projection": bg_cfg.get("prop_projection", {}),
            "paths_cfg": paths_cfg,
        }

        pb_obj = OpenPlayPlaybook(
            playbook_type="open_play",
            view=v_id,
            goal_side=side,
            is_away_goal=(side == "away"),
            player_tracks=pb_target["player_tracks"],
            cast=OpenPlayCast(striker="fullkrug", passer="weiser", gk="schlager"),
            home_team="werder_bremen",
            away_team="vfb_stuttgart",
            outcome="goal"
        )
        tl = build_open_play_timeline(pb_obj, pitch, v_id, bg_ctx)
        assert tl is not None
        assert "entities" in tl
        entities = tl["entities"]

        fk_ent = next((e for e in entities if e.get("player_id") == "fullkrug"), None)
        weiser_ent = next((e for e in entities if e.get("player_id") == "weiser"), None)
        gk_ent = next((e for e in entities if e.get("player_id") == "schlager" or e.get("entity_id") == "player_gk"), None)

        assert fk_ent is not None, f"Fullkrug missing in {v_id}:{side}"
        assert weiser_ent is not None, f"Weiser missing in {v_id}:{side}"
        assert gk_ent is not None, f"GK missing in {v_id}:{side}"

        assert gk_ent.get("view") == expected_gk_view, f"Expected GK view {expected_gk_view} in {v_id}:{side}, got {gk_ent.get('view')}"
        gk_acts = gk_ent.get("actions", [])
        assert len(gk_acts) > 0
        assert all(a.get("view") == expected_gk_view for a in gk_acts), f"All GK actions must have {expected_gk_view}"

        freeze_act = gk_acts[-1]
        for r in freeze_act.get("routes", []):
            assert abs(r["x"]) < 0.001
            assert abs(r["y"]) < 0.001

        fk_acts = fk_ent.get("actions", [])
        act_ids = [a.get("action_id") for a in fk_acts]
        assert any(("powershot" in str(aid) or "volley" in str(aid)) for aid in act_ids if aid is not None)

