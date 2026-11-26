import pytest
from pathlib import Path
import json

from pipeline.playbook_models import FreekickPlaybook, FreekickCast
from pipeline.core.pitch import Pitch
from pipeline.resolvers.freekick_timeline import build_freekick_timeline


@pytest.fixture
def base_context():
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

    pitch_side_home = Pitch({
        "view_id": "side_view",
        "original_view_id": "side_view",
        "anchors": pa["side_view"]["anchors"],
        "canvas": pa["side_view"]["canvas"],
        "goal_side": "home"
    })
    bg_ctx_side_home = {
        "view_id": "side_view",
        "canvas": pa["side_view"]["canvas"],
        "anchors": pa["side_view"]["anchors"],
        "goal_side": "home",
        "pitch": pitch_side_home,
        "paths_cfg": {"project_root": str(base_dir)}
    }

    pitch_side_away = Pitch({
        "view_id": "side_view",
        "original_view_id": "side_view",
        "anchors": pa["side_view"]["anchors"],
        "canvas": pa["side_view"]["canvas"],
        "goal_side": "away"
    })
    bg_ctx_side_away = {
        "view_id": "side_view",
        "canvas": pa["side_view"]["canvas"],
        "anchors": pa["side_view"]["anchors"],
        "goal_side": "away",
        "pitch": pitch_side_away,
        "paths_cfg": {"project_root": str(base_dir)}
    }

    return {
        "front": (pitch_front, bg_ctx_front),
        "side_home": (pitch_side_home, bg_ctx_side_home),
        "side_away": (pitch_side_away, bg_ctx_side_away),
    }


def test_indirect_freekick_layoff_front_view(base_context):
    pitch, bg_ctx = base_context["front"]

    pb = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="layoff",
        view="front_view",
        target="goal_left_corner",
        is_goal=True,
        cast=FreekickCast(
            shooter="fullkrug",
            passer="ducksch",
            gk="bredlow",
            wall=["default_germany", "default_germany_2", "default_germany_3"]
        ),
        click_x=1280.0,
        click_y=880.0
    )

    tl = build_freekick_timeline(pb, pitch, "front_view", bg_ctx)

    # 1. Beide Angreifer existieren in der Timeline
    entity_ids = [e["entity_id"] for e in tl["entities"]]
    assert "player_passer" in entity_ids, "Passer entity missing from entities"
    assert "player_shooter" in entity_ids, "Shooter entity missing from entities"

    passer = next(e for e in tl["entities"] if e["entity_id"] == "player_passer")
    shooter = next(e for e in tl["entities"] if e["entity_id"] == "player_shooter")

    # 2. Passer nutzt pass_r/l mit Kick-Event aus dem Stand (KEIN Anlauf!), 90° Ausrichtung, und läuft aus über bind_run_to_idle -> idle
    passer_act_ids = [a["action_id"] for a in passer["actions"]]
    assert "fast_run" not in passer_act_ids, f"Passer should not have approach run (fast_run): {passer_act_ids}"
    assert any("pass" in aid for aid in passer_act_ids), f"Passer missing pass action: {passer_act_ids}"
    assert "bind_run_to_idle" in passer_act_ids, f"Passer missing bind_run_to_idle: {passer_act_ids}"
    assert passer_act_ids[-1] == "idle", "Passer should end in idle"
    assert passer["view"] in ("CAM_side_right", "CAM_side_left"), f"Passer must be oriented 90 degrees: {passer['view']}"

    # Finde t_layoff
    pass_act = next(a for a in passer["actions"] if "pass" in a["action_id"])
    assert pass_act.get("events"), "Pass action must contain kick_contact event"

    # 3. Shooter führt ausschließlich die free_kick Action für den Schuss inkl. Anlauf aus (KEIN Anlauf-fast_run vor dem Schuss)
    fk_act = next(a for a in shooter["actions"] if "free_kick" in a["action_id"])
    assert fk_act.get("events"), "Free kick action must contain kick_contact event"
    fk_idx = shooter["actions"].index(fk_act)
    pre_shot_act_ids = [a["action_id"] for a in shooter["actions"][:fk_idx]]
    assert "fast_run" not in pre_shot_act_ids, f"Shooter should NOT have separate fast_run before free_kick: {pre_shot_act_ids}"
    assert all(aid == "idle" for aid in pre_shot_act_ids), f"Pre-shot actions must only be idle: {pre_shot_act_ids}"

    # 4. Ball Prop existiert in der Timeline
    props = tl.get("props", [])
    ball = next((p for p in props if "ball" in str(p.get("id", "")) or "ball" in str(p.get("prop_id", "")) or "ball" in str(p.get("prop_entity_id", ""))), None)
    assert ball is not None, f"Ball prop missing from timeline props: {[p.get('id') or p.get('prop_id') for p in props]}"

    # 5. Mauer bleibt während des Layoff-Passes strikt im wall_jump Freeze Frame 1
    wall_entities = [e for e in tl["entities"] if "player_wall" in e["entity_id"]]
    assert len(wall_entities) == 3
    for w in wall_entities:
        pre_jump = w["actions"][0]
        assert pre_jump["action_id"] == "wall_jump"
        assert pre_jump.get("freeze") is True
        assert pre_jump.get("freeze_frame") == 1
        assert pre_jump.get("start_frame") == 1
        # Dauer des Freezes muss mindestens die Vorlagen-Ablage abdecken
        assert pre_jump["duration_sec"] >= 1.5, f"Wall jump freeze too short: {pre_jump['duration_sec']}"

    # 6. Torwart reagiert erst auf den Schuss (t_kick)
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    gk_idle = gk["actions"][0]
    assert gk_idle["action_id"] == "gk_idle"
    assert gk_idle["duration_sec"] >= 1.35, f"GK idle too short: {gk_idle['duration_sec']}"


def test_indirect_freekick_layoff_side_view_both_sides(base_context):
    for side_key, goal_side in [("side_home", "home"), ("side_away", "away")]:
        pitch, bg_ctx = base_context[side_key]

        pb = FreekickPlaybook(
            playbook_type="freekick",
            delivery_type="layoff",
            view="side_view",
            goal_side=goal_side,
            is_away_goal=(goal_side == "away"),
            target="goal_left_corner",
            is_goal=True,
            cast=FreekickCast(
                shooter="fullkrug",
                passer="ducksch",
                gk="bredlow",
                wall=["default_germany", "default_germany_2"]
            ),
            click_x=1280.0,
            click_y=900.0
        )

        tl = build_freekick_timeline(pb, pitch, "side_view", bg_ctx)

        passer = next((e for e in tl["entities"] if e["entity_id"] == "player_passer"), None)
        shooter = next((e for e in tl["entities"] if e["entity_id"] == "player_shooter"), None)
        assert passer is not None
        assert shooter is not None

        # Shooter Spawn-Position weicht vom Passer um den Layoff-Versatz ab
        p_spawn = passer["spawn_offset"]
        s_spawn = shooter["spawn_offset"]
        assert (abs(s_spawn["x"] - p_spawn["x"]) > 5.0 or abs(s_spawn["y"] - p_spawn["y"]) > 5.0), \
            f"Shooter and Passer should have distinct offsets: {p_spawn} vs {s_spawn}"


def test_indirect_freekick_layoff_left_direction(base_context):
    pitch, bg_ctx = base_context["front"]

    pb = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="layoff",
        layoff_direction="left",
        view="front_view",
        target="goal_right_corner",
        is_goal=True,
        cast=FreekickCast(
            shooter="fullkrug",
            passer="ducksch",
            gk="bredlow",
            wall=["default_germany", "default_germany_2"]
        ),
        click_x=1280.0,
        click_y=880.0
    )

    tl = build_freekick_timeline(pb, pitch, "front_view", bg_ctx)
    passer = next(e for e in tl["entities"] if e["entity_id"] == "player_passer")
    shooter = next(e for e in tl["entities"] if e["entity_id"] == "player_shooter")

    # Passer must be oriented 90° towards the left (CAM_side_left) and have NO approach run
    assert passer["view"] == "CAM_side_left"
    passer_act_ids = [a["action_id"] for a in passer["actions"]]
    assert "fast_run" not in passer_act_ids
    assert "pass_l" in passer_act_ids or "pass_r" in passer_act_ids

    # Shooter spawns to the left of the original ball position
    assert shooter["spawn_offset"]["x"] < 1280.0

