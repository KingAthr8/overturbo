import pytest
from pathlib import Path
import json

from pipeline.playbook_models import OpenPlayPlaybook
from pipeline.core.pitch import Pitch
from pipeline.resolvers.open_play_resolver import build_open_play_timeline
from pipeline.core.action_hubs import insert_hub_bridges_into_actions, get_action_hubs


@pytest.fixture
def pitch_and_bg():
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
    return pitch_front, bg_ctx_front


def test_tackle_hub_definitions():
    """Prüft die Hubs für Grätsche (slide_tackle) und Gefoulten (get_tackled)."""
    sh_tackle, eh_tackle = get_action_hubs("slide_tackle")
    assert sh_tackle == "HUB_RUN"
    assert eh_tackle == "HUB_RUN", "slide_tackle steht ab Frame 35..54 auf -> HUB_RUN"

    sh_fouled, eh_fouled = get_action_hubs("get_tackled")
    assert sh_fouled == "HUB_RUN"
    assert eh_fouled == "GROUND_FIELD", "get_tackled endet am Rasen -> GROUND_FIELD"


def test_action_hubs_ground_freeze_guard_never_bridges():
    """
    Fall A (Liegenbleiben):
    Ein Segment mit freeze: True (oder start_frame: 49) darf NIEMALS eine Aufsteh-Bridge erhalten.
    """
    actions_lying = [
        {"action_id": "get_tackled", "duration_sec": 1.633, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.633, "x": 0.0, "y": 0.0}]},
        {"action_id": "get_tackled", "duration_sec": 3.0, "freeze": True, "freeze_frame": 49, "start_frame": 49,
         "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 3.0, "x": 0.0, "y": 0.0}]}
    ]

    bridged = insert_hub_bridges_into_actions(actions_lying)
    assert len(bridged) == 2, f"Expected exactly 2 actions without bridge, got: {[a['action_id'] for a in bridged]}"
    assert bridged[0]["action_id"] == "get_tackled"
    assert bridged[1]["action_id"] == "get_tackled"
    assert bridged[1].get("freeze") is True
    assert bridged[1].get("start_frame") == 49


def test_action_hubs_bridges_ground_to_run_when_playing_on():
    """
    Fall B (Weiterspielen):
    Hat der getackelte Spieler einen echten Folgestep (z. B. fast_run), schaltet action_hubs
    automatisch bind_ground_to_run (1..12) ein.
    """
    actions_run = [
        {"action_id": "get_tackled", "duration_sec": 1.633, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.633, "x": 0.0, "y": 0.0}]},
        {"action_id": "fast_run", "duration_sec": 2.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.0, "x": 50.0, "y": 0.0}]}
    ]

    bridged = insert_hub_bridges_into_actions(actions_run)
    assert len(bridged) == 3, f"Expected 3 actions with bridge, got: {[a['action_id'] for a in bridged]}"
    assert bridged[0]["action_id"] == "get_tackled"
    assert bridged[1]["action_id"] == "bind_ground_to_run"
    assert bridged[2]["action_id"] == "fast_run"


def test_action_hubs_bridges_ground_to_idle_when_getting_up_to_stand():
    """
    Fall B2 (Aufstehen in den Stand):
    get_tackled gefolgt von idle schaltet bind_ground_to_idle ein.
    """
    actions_idle = [
        {"action_id": "get_tackled", "duration_sec": 1.633, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.633, "x": 0.0, "y": 0.0}]},
        {"action_id": "idle", "duration_sec": 2.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.0, "x": 0.0, "y": 0.0}]}
    ]

    bridged = insert_hub_bridges_into_actions(actions_idle)
    assert len(bridged) == 3, f"Expected 3 actions with bridge, got: {[a['action_id'] for a in bridged]}"
    assert bridged[0]["action_id"] == "get_tackled"
    assert bridged[1]["action_id"] == "bind_ground_to_idle"
    assert bridged[2]["action_id"] == "idle"


def test_open_play_tackle_step_execution_and_padding_freeze(pitch_and_bg):
    pitch, bg_ctx = pitch_and_bg

    from pipeline.playbook_models import PlayStep
    pb_data = {
        "playbook_type": "open_play",
        "out_name": "test_tackle_play",
        "view": "front_view",
        "cast": {
            "striker": "fullkrug",
            "defender": "chabot",
            "gk": "bredlow"
        },
        "steps": [
            PlayStep(
                step_type="tackle",
                actor="chabot",
                secondary_actor="fullkrug",
                action_override="slide_tackle",
                tackle_style="slide",
                target_pos={"x": 1280.0, "y": 900.0}
            ),
            PlayStep(
                step_type="carry",
                actor="chabot",
                target_pos={"x": 1400.0, "y": 900.0}
            )
        ]
    }
    pb = OpenPlayPlaybook(**pb_data)
    tl = build_open_play_timeline(pb, pitch, "front_view", bg_ctx)

    striker_ent = next(e for e in tl["entities"] if e["player_id"] == "fullkrug")
    defender_ent = next(e for e in tl["entities"] if e["player_id"] == "chabot")

    # Defender hat slide_tackle ausgeführt und läuft danach weiter (HUB_RUN -> HUB_RUN)
    def_acts = [a["action_id"] for a in defender_ent["actions"]]
    assert "slide_tackle" in def_acts

    # Striker wurde getackelt und hat keine Folge-Aktion -> muss im get_tackled Ground Freeze liegen bleiben!
    str_acts = striker_ent["actions"]
    assert any(a["action_id"] == "get_tackled" for a in str_acts)
    last_str_act = str_acts[-1]
    assert last_str_act["action_id"] == "get_tackled"
    assert last_str_act.get("freeze") is True, "Tackled player without next step must have freeze=True"
    assert last_str_act.get("start_frame") == 49, "Tackled player must freeze at frame 49"
