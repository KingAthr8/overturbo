import pytest
from pathlib import Path
from engine.pipeline.playbook_helpers import build_wall_entities
from engine.pipeline.timeline_to_composite import _build_inline_sequence
from engine.pipeline.core.player_segments import build_player_layers


def test_wall_freeze_pre_and_post_jump():
    """
    Verifies that wall entities:
    1. Start in defensive wall stance frozen on Frame 1 (groin protection) until takeoff.
    2. Execute the wall_jump action.
    3. Freeze on landing (Frame 40) after touchdown until the end of the shot sequence.
    4. Are properly formatted as png_single layers with loop=True for static frames.
    """
    wall_cast = ["assignon", "chabot", "vagnoman", "zagadou"]
    wall_ents = build_wall_entities(
        wall_cast,
        view="CAM_front",
        anchor="",
        start_offset={"x": 1280.0, "y": 790.0},
        step={"x": 28.0, "y": 0.0},
        jump=True,
        total_duration_sec=5.0,
        scale_mul=1.0,
        t_jump_start=1.2,
    )

    assert len(wall_ents) == 4

    for w_ent in wall_ents:
        actions = w_ent["actions"]
        assert len(actions) == 3, f"Expected 3 actions (pre-freeze, jump, post-freeze), got {len(actions)}"

        # 1. Pre-jump freeze
        pre = actions[0]
        assert pre["action_id"] == "wall_jump"
        assert pre.get("freeze") is True
        assert pre.get("freeze_frame") == 1
        assert pre.get("start_frame") == 1
        assert pre["duration_sec"] >= 1.2

        # 2. Jump
        jump_act = actions[1]
        assert jump_act["action_id"] == "wall_jump"
        assert not jump_act.get("freeze")
        assert jump_act["duration_sec"] == 1.3

        # 3. Post-jump freeze
        post = actions[2]
        assert post["action_id"] == "wall_jump"
        assert post.get("freeze") is True
        assert post.get("freeze_frame") == 40
        assert post.get("start_frame") == 40

        # Verify composite layer generation
        seq = _build_inline_sequence(w_ent, Path("config/actions"))
        layers, segs = build_player_layers(
            w_ent, seq, (1280.0, 790.0), {}, {"view_id": "front_view"}, Path("assets/actions")
        )

        assert len(layers) == 3
        # Pre layer must be single png frame 1
        assert layers[0]["loop"] is True
        assert layers[0]["png"].endswith("0001.png")
        assert layers[0]["src"]["type"] == "png_single"

        # Jump layer is sequence
        assert layers[1]["loop"] is False
        assert "%04d" in layers[1]["png"]

        # Post layer must be single png frame 40
        assert layers[2]["loop"] is True
        assert layers[2]["png"].endswith("0040.png")
        assert layers[2]["src"]["type"] == "png_single"
