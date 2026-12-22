import pytest
from pathlib import Path
import json

from pipeline.playbook_models import FreekickPlaybook, FreekickCast
from pipeline.core.pitch import Pitch
from pipeline.resolvers.freekick_timeline import build_freekick_timeline


@pytest.fixture
def test_context():
    base_dir = Path(__file__).resolve().parent.parent
    anchors_path = base_dir / "config" / "pitch_anchors.json"
    with open(anchors_path, "r", encoding="utf-8") as f:
        pa = json.load(f)

    pitch_front = Pitch({
        "view_id": "front_view",
        "original_view_id": "front_view",
        "anchors": pa["front_view"]["anchors"],
        "canvas": pa["front_view"]["canvas"],
        "goal_side": "home"
    })
    bg_ctx_front = {
        "view_id": "front_view",
        "canvas": pa["front_view"]["canvas"],
        "anchors": pa["front_view"]["anchors"],
        "goal_side": "home",
        "pitch": pitch_front,
        "paths_cfg": {"project_root": str(base_dir)}
    }

    pitch_side = Pitch({
        "view_id": "side_view",
        "original_view_id": "side_view",
        "anchors": pa["side_view"]["anchors"],
        "canvas": pa["side_view"]["canvas"],
        "goal_side": "home"
    })
    bg_ctx_side = {
        "view_id": "side_view",
        "canvas": pa["side_view"]["canvas"],
        "anchors": pa["side_view"]["anchors"],
        "goal_side": "home",
        "pitch": pitch_side,
        "paths_cfg": {"project_root": str(base_dir)}
    }

    return {
        "front": (pitch_front, bg_ctx_front),
        "side": (pitch_side, bg_ctx_side),
        "base_dir": base_dir
    }


def test_chip_shot_config_ssot(test_context):
    """Prüft die SSOT-Konfiguration für Chip / Lob in ball_and_shots.json."""
    base_dir = test_context["base_dir"]
    cfg_path = base_dir / "config" / "engine" / "ball_and_shots.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    trajectories = cfg.get("trajectories", {})

    for key in ("chip", "lob"):
        assert key in trajectories, f"Trajectory '{key}' missing from ball_and_shots.json"
        t = trajectories[key]
        assert t.get("zenith_meters") == 3.9, f"{key} zenith_meters should be 3.9, got {t.get('zenith_meters')}"
        assert t.get("speed_mps") == 17.0, f"{key} speed_mps should be 17.0, got {t.get('speed_mps')}"
        assert t.get("apex_p") == 0.48, f"{key} apex_p should be 0.48, got {t.get('apex_p')}"
        assert t.get("spin_degrees") == 360.0, f"{key} spin_degrees should be 360.0, got {t.get('spin_degrees')}"


def test_chip_shot_gk_flat_dive_and_keeper_freeze_rule_front_view(test_context):
    """
    Prüft, dass der Torwart beim Überlupfen flach abtaucht / spekuliert (gk_block_short_l/r oder gk_falling)
    und anschließend regungslos am Boden (GROUND_GK) im letzten Frame einfriert.
    """
    pitch, bg_ctx = test_context["front"]

    for target in ("goal_left_corner", "goal_right_corner", "goal_middle"):
        pb = FreekickPlaybook(
            playbook_type="freekick",
            ball_trajectory="chip",
            view="front_view",
            target=target,
            is_goal=True,
            cast=FreekickCast(
                shooter="fullkrug",
                gk="bredlow",
                wall=["default_germany", "default_germany_2"]
            ),
            click_x=1280.0,
            click_y=880.0
        )
        tl = build_freekick_timeline(pb, pitch, "front_view", bg_ctx)

        gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
        gk_actions = gk["actions"]

        # GK beginnt mit gk_idle
        assert gk_actions[0]["action_id"] == "gk_idle"

        # Zweite Aktion ist das flache Abtauchen / Fallen
        dive_act = gk_actions[1]
        assert dive_act["action_id"] in ("gk_block_short_l", "gk_block_short_r", "gk_jump_short_goal_l", "gk_jump_short_goal_r"), \
            f"Unexpected dive action: {dive_act['action_id']}"

        # Letzte Aktion ist der Keeper Freeze
        freeze_act = gk_actions[-1]
        assert freeze_act.get("freeze") is True, f"Freeze flag missing in {freeze_act}"
        assert freeze_act.get("start_frame") in (60, 76), f"Invalid start_frame: {freeze_act.get('start_frame')}"
        assert freeze_act.get("freeze_frame") in (60, 76), f"Invalid freeze_frame: {freeze_act.get('freeze_frame')}"

        # Keeper Freeze Rule: Keine Verschiebung auf X oder Y während des Freezes
        routes = freeze_act.get("routes", [])
        assert len(routes) >= 2, "Freeze segment must have start and end routes"
        r0, r1 = routes[0], routes[-1]
        assert abs(r1["x"] - r0["x"]) < 1e-4, f"X movement during freeze: {r0} vs {r1}"
        assert abs(r1["y"] - r0["y"]) < 1e-4, f"Y movement during freeze: {r0} vs {r1}"


def test_chip_shot_gk_flat_dive_side_view(test_context):
    """Prüft die Chip-Shot Reaktion auch in side_view."""
    pitch, bg_ctx = test_context["side"]

    pb = FreekickPlaybook(
        playbook_type="freekick",
        ball_trajectory="chip",
        view="side_view",
        goal_side="home",
        target="goal_left_corner",
        is_goal=True,
        cast=FreekickCast(
            shooter="fullkrug",
            gk="bredlow",
            wall=["default_germany"]
        ),
        click_x=1280.0,
        click_y=900.0
    )
    tl = build_freekick_timeline(pb, pitch, "side_view", bg_ctx)

    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    freeze_act = gk["actions"][-1]
    assert freeze_act.get("freeze") is True
    assert freeze_act.get("start_frame") in (60, 69)
    routes = freeze_act.get("routes", [])
    assert abs(routes[-1]["x"] - routes[0]["x"]) < 1e-4
    assert abs(routes[-1]["y"] - routes[0]["y"]) < 1e-4


def test_dipper_and_far_corner_freekick_gk_full_dive(test_context):
    """
    Verifies that high-zenith shots like dipper (zenith=8.0) or distant freekicks to the far corner
    do NOT falsely trigger the chip/lob flat speculative dive, but execute a full extension dive (gk_jump_r/l).
    """
    pitch, bg_ctx = test_context["front"]

    pb = FreekickPlaybook(
        playbook_type="freekick",
        out_name="freekick_demo",
        cast=FreekickCast(
            shooter="weiser",
            gk="bredlow",
            wall=["chabot", "karazor", "rouault", "undav"]
        ),
        target="goal_left_corner",
        view="front_view",
        is_goal=True,
        click_x=765.1,
        click_y=933.9,
        delivery_type="direct_shot",
        ball_trajectory="dipper"
    )
    tl = build_freekick_timeline(pb, pitch, "front_view", bg_ctx)

    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    action_ids = [a["action_id"] for a in gk["actions"]]

    # GK must dive with full extension (gk_jump_r) to far corner, NOT gk_block_short
    assert "gk_block_short_r" not in action_ids
    assert "gk_block_short_l" not in action_ids
    assert "gk_jump_r" in action_ids
    assert any("roll_to_sit" in a for a in action_ids)

