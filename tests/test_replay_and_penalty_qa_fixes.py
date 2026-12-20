"""Regression tests for the 4 Replay & Penalty Video QA fixes (Bayern vs. Leverkusen)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = PROJECT_ROOT / "engine"
for p in (PROJECT_ROOT, ENGINE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


# ---------------------------------------------------------------------------
# 1. side_to_front_replay: Spawn/Route Delta Preservation, Timing & View Transform
# ---------------------------------------------------------------------------

def test_trim_timeline_for_replay_preserves_dropped_run_delta_and_preshot_buffer():
    """
    When trim_timeline_for_replay drops/cuts Kane's fast_run before powershot_r:
      1) Kane's spawn_offset must advance by the dropped run delta so shooter & ball match.
      2) Replay must start at least 0.5s before t_kick so the 0.2s White-Flash never eats the shot.
    """
    from pipeline.playbook_helpers import trim_timeline_for_replay

    tl = {
        "render": {"duration_sec": 7.5, "fps": 30},
        "goal_event": {"is_goal": True, "t_shot": 1.758, "t_goal": 2.484},
        "props": [
            {
                "prop_id": "ball",
                "prop_entity_id": "ball",
                "mode_timeline": [
                    {
                        "prop_mode_id": "ball_flight",
                        "t_start": 1.758,
                        "t_end": 2.484,
                        "pos": [
                            {"t": 1.758, "x": 1030.0, "y": 871.5},
                            {"t": 2.484, "x": 1438.0, "y": 572.0},
                        ],
                    }
                ],
            }
        ],
        "entities": [
            {
                "entity_id": "player_kane",
                "player_id": "kane",
                "t_offset": 0.0,
                "spawn_offset": {"x": 1298.2, "y": 857.1},
                "actions": [
                    {
                        "action_id": "fast_run",
                        "duration_sec": 1.358,
                        "start_frame": 1,
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": 1.358, "x": -268.3, "y": 14.4},
                        ],
                    },
                    {
                        "action_id": "powershot_r",
                        "duration_sec": 1.333,
                        "start_frame": 1,
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": 1.333, "x": 0.0, "y": 0.0},
                        ],
                    },
                ],
            }
        ],
    }

    # Test with explicit t_start=1.558 (drops fast_run completely) -> spawn_offset MUST be (1029.9, 871.5)
    trimmed_explicit = trim_timeline_for_replay(tl, t_start=1.558)
    kane = trimmed_explicit["entities"][0]
    assert kane["spawn_offset"]["x"] == pytest.approx(1029.9, abs=0.2)
    assert kane["spawn_offset"]["y"] == pytest.approx(871.5, abs=0.2)

    # Test default smart window: must start >= 0.5s before t_kick=1.758 (so t_start <= 1.258)
    trimmed_auto = trim_timeline_for_replay(tl)
    win = trimmed_auto["render"]["replay_window"]
    assert 1.758 - win["t_start"] >= 0.499, f"Replay starts too late before shot: {win}"
    # Ball flight in trimmed replay must start >= 0.5s (well after 0.2s White-Flash)
    ball_flight = trimmed_auto["props"][0]["mode_timeline"][0]
    assert ball_flight["t_start"] >= 0.499


def test_transform_playbook_transforms_steps_start_pos_and_main_preserves_from_view():
    """transform_playbook_between_views must transform start_pos/receiver_start_pos, and main.py must not clobber from_view."""
    from pipeline.core.pitch import transform_playbook_between_views

    pb = {
        "view": "side_view:away",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "steps": [
            {
                "step_type": "pass",
                "start_pos": {"x": 1156.0, "y": 909.0},
                "target_pos": {"x": 1529.0, "y": 871.0},
                "receiver_start_pos": {"x": 1260.0, "y": 886.0},
            }
        ],
    }
    transformed = transform_playbook_between_views(pb, "front_view", "away")
    st = transformed["steps"][0]
    assert st["start_pos"]["x"] != 1156.0
    assert st["receiver_start_pos"]["x"] != 1260.0
    assert st["target_pos"]["x"] != 1529.0

    # Verify api/main.py transforms pb_front BEFORE overwriting view_id to 'front_view'
    main_src = (PROJECT_ROOT / "api" / "main.py").read_text(encoding="utf-8")
    idx_seg2 = main_src.index("src_view = resolve_physical_source_view(playbook_data)")
    seg2_block = main_src[idx_seg2 : idx_seg2 + 950]
    assert seg2_block.index('transform_playbook_between_views(pb_front, "front_view", goal_side)') < seg2_block.index('pb_front["view_id"] = "front_view"')


# ---------------------------------------------------------------------------
# 2. Ambient Players in front_view Replay: Loop Frame Wrapping (No Pop-In)
# ---------------------------------------------------------------------------

def test_trim_timeline_for_replay_wraps_loop_action_start_frames():
    """Looping ambient actions (idle: 20 frames) must wrap start_frame into [1, 20], never 47!"""
    from pipeline.playbook_helpers import trim_timeline_for_replay

    tl = {
        "render": {"duration_sec": 6.0, "fps": 30},
        "goal_event": {"is_goal": True, "t_shot": 1.8, "t_goal": 2.5},
        "props": [],
        "entities": [
            {
                "entity_id": "player_ambient_attacker_6",
                "player_id": "olise",
                "t_offset": 0.0,
                "spawn_offset": {"x": 1535.0, "y": 868.0},
                "actions": [
                    {
                        "action_id": "idle",
                        "duration_sec": 3.2,
                        "start_frame": 1,
                        "loop": True,
                        "action_cfg": {"timing": {"frame_start": 1, "frame_end": 20}},
                    },
                    {
                        "action_id": "raise_arms",
                        "duration_sec": 2.0,
                        "start_frame": 1,
                    },
                ],
            }
        ],
    }

    trimmed = trim_timeline_for_replay(tl, t_start=1.558, t_end=4.1)
    idle_act = trimmed["entities"][0]["actions"][0]
    assert idle_act["action_id"] == "idle"
    assert 1 <= idle_act["start_frame"] <= 20, f"Invalid wrapped start_frame={idle_act['start_frame']}"


# ---------------------------------------------------------------------------
# 3. Penalty gk_dive='auto': Jumps to WRONG Corner (and Obeys Keeper Freeze Rule)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "target,expected_action_suffix,expected_dx_sign",
    [
        ("goal_left_corner", "_l", +1),   # Ball screen-left -> GK dives screen-right (+X, gk_jump_l)
        ("goal_right_corner", "_r", -1),  # Ball screen-right -> GK dives screen-left (-X, gk_jump_r)
    ],
)
def test_penalty_gk_dive_auto_jumps_to_wrong_corner(target, expected_action_suffix, expected_dx_sign):
    """In UI penalty with is_goal=True and gk_dive='auto', GK must dive to the opposite (wrong) corner."""
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch
    from pipeline.playbook_models import PenaltyPlaybook
    from pipeline.resolvers.penalty_timeline import build_penalty_timeline

    pb = PenaltyPlaybook(
        playbook_type="penalty",
        view="front_view",
        target=target,
        is_goal=True,
        gk_dive="auto",
        gk_behavior="block",
        cast={"shooter": "olise", "gk": "flekken"},
    )
    paths_cfg = {
        "assets_root": str(PROJECT_ROOT / "assets"),
        "project_root": str(PROJECT_ROOT),
        "actions_dir": str(PROJECT_ROOT / "config" / "actions"),
    }
    bg_ctx = resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg)
    pitch = Pitch(bg_ctx)
    tl = build_penalty_timeline(pb, pitch, "front_view", bg_ctx=bg_ctx)

    gk_ent = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
    dive_acts = [
        a for a in gk_ent["actions"]
        if any(k in str(a.get("action_id", "")) for k in ("gk_jump", "gk_block", "gk_falling"))
    ]
    assert dive_acts, f"GK did not dive at all: {[a.get('action_id') for a in gk_ent['actions']]}"
    dive_id = str(dive_acts[0]["action_id"])
    assert dive_id.endswith(expected_action_suffix), f"For {target}, expected *{expected_action_suffix}, got {dive_id}"

    # Verify total X travel direction matches expected wrong corner
    total_dx = 0.0
    for a in gk_ent["actions"]:
        r = a.get("routes") or a.get("route") or []
        if r:
            total_dx += float(r[-1].get("x", 0.0))
    assert (total_dx > 0) == (expected_dx_sign > 0), f"For {target}, expected dx sign {expected_dx_sign}, got {total_dx}"

    # Keeper Freeze Rule: final action has zero X/Y drift
    last_r = gk_ent["actions"][-1].get("routes") or gk_ent["actions"][-1].get("route") or []
    if len(last_r) >= 2:
        assert last_r[0].get("x") == last_r[-1].get("x")
        assert last_r[0].get("y") == last_r[-1].get("y")


# ---------------------------------------------------------------------------
# 4b. Fail-Fast Guard in cmd_action._apply_kit_materials for Missing Number PNG
# ---------------------------------------------------------------------------

def test_cmd_action_raises_on_missing_jersey_number_texture(tmp_path):
    """_apply_kit_materials must fail fast with FileNotFoundError instead of rendering a gray back."""
    from engine.commands.cmd_action import _apply_kit_materials

    noop_color = lambda *a, **kw: None
    noop_img = lambda *a, **kw: None
    kit_hex = {"shirt": "#DC052D", "shorts": "#DC052D", "socks": "#DC052D", "numbers_color": "white"}

    with pytest.raises(FileNotFoundError, match="Rueckennummer-Textur"):
        _apply_kit_materials(
            scene_cfg={},
            assets_root=str(tmp_path),
            club_id="bayern_muenchen",
            kit_hex=kit_hex,
            player_number=99,
            apply_material_color_fn=noop_color,
            apply_material_image_fn=noop_img,
        )
