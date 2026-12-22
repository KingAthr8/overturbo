from __future__ import annotations

from types import SimpleNamespace
import pytest

from engine.scripts.batch_prerender_squad import resolve_effective_kit_for_player
from engine.commands.cmd_action import _validate_action_timing_guard, _configure_action_balls
import engine.commands.cmd_action as cmd_action_mod


def test_explicit_kit_away_overrides_player_json_home():
    player_cfg = {"player_id": "bade", "club_id": "bayer_leverkusen", "role": "outfield", "kit_id": "home"}
    assert resolve_effective_kit_for_player(player_cfg, kit_type="away", kit_mode="auto") == "away"
    assert resolve_effective_kit_for_player(player_cfg, kit_type="home", kit_mode="auto") == "home"


def test_validate_action_timing_guard_exact_and_fail_fast():
    good_act = SimpleNamespace(frame_range=(1.0, 32.0))
    good_scene = SimpleNamespace(render=SimpleNamespace(fps=30, fps_base=1.0))
    _validate_action_timing_guard(good_act, "volley_l", 1, 32, 30.0, scene=good_scene)

    with pytest.raises(RuntimeError, match="Action fehlt"):
        _validate_action_timing_guard(None, "volley_l", 1, 32, 30.0, scene=good_scene)

    bad_act = SimpleNamespace(frame_range=(1.0, 67.0))
    with pytest.raises(RuntimeError, match="frame_range Mismatch"):
        _validate_action_timing_guard(bad_act, "volley_l", 1, 32, 30.0, scene=good_scene)

    bad_scene = SimpleNamespace(render=SimpleNamespace(fps=24, fps_base=1.0))
    with pytest.raises(RuntimeError, match="FPS Mismatch"):
        _validate_action_timing_guard(good_act, "volley_l", 1, 32, 30.0, scene=bad_scene)


def test_validate_action_timing_guard_allow_subrange():
    good_scene = SimpleNamespace(render=SimpleNamespace(fps=30, fps_base=1.0))
    long_act = SimpleNamespace(frame_range=(1.0, 187.0))
    mid_act = SimpleNamespace(frame_range=(1.0, 49.0))
    short_act = SimpleNamespace(frame_range=(1.0, 29.0))
    late_act = SimpleNamespace(frame_range=(10.0, 49.0))

    _validate_action_timing_guard(long_act, "receive_l", 1, 30, 30.0, scene=good_scene, allow_subrange=True)
    _validate_action_timing_guard(mid_act, "pass_l", 8, 39, 30.0, scene=good_scene, allow_subrange=True)

    with pytest.raises(RuntimeError, match="frame_range Mismatch"):
        _validate_action_timing_guard(long_act, "receive_l", 1, 30, 30.0, scene=good_scene)

    with pytest.raises(RuntimeError, match="Subrange ausserhalb"):
        _validate_action_timing_guard(short_act, "receive_l", 1, 30, 30.0, scene=good_scene, allow_subrange=True)

    with pytest.raises(RuntimeError, match="Subrange ausserhalb"):
        _validate_action_timing_guard(late_act, "pass_l", 8, 39, 30.0, scene=good_scene, allow_subrange=True)

    with pytest.raises(RuntimeError, match="Subrange ausserhalb"):
        _validate_action_timing_guard(long_act, "bad_inv", 30, 1, 30.0, scene=good_scene, allow_subrange=True)


def test_volley_hides_ball_even_when_supports_ball_true(monkeypatch):
    class FakeConstraint:
        def __init__(self):
            self.type = "CHILD_OF"
            self.influence = 1.0

    class FakeBall:
        def __init__(self):
            self.hide_render = False
            self.hide_viewport = False
            self.animation_data = None
            self.constraints = [FakeConstraint()]
            self.keyframes = []

        def animation_data_clear(self):
            self.animation_data = None

        def keyframe_insert(self, data_path, frame):
            self.keyframes.append((data_path, frame, getattr(self, data_path)))

    ball = FakeBall()
    fake_bpy = SimpleNamespace(
        data=SimpleNamespace(
            collections=SimpleNamespace(get=lambda name: None),
            objects=SimpleNamespace(get=lambda name: ball if name == "ball" else None),
        )
    )
    monkeypatch.setattr(cmd_action_mod, "bpy", fake_bpy)

    volley_cfg = {
        "timing": {"fps": 30.0, "frame_start": 1, "frame_end": 32, "contact_frame": 15},
        "usage": {"allowed_roles": ["field_player"], "ball_required": True, "supports_ball": True},
    }
    _configure_action_balls("volley_l", volley_cfg, debug=False)

    assert ball.hide_render is True
    assert ball.hide_viewport is True
    assert ball.constraints[0].influence == 0.0


def test_fakeshoot_without_contact_frame_hides_gk_ball(monkeypatch):
    class FakeConstraint:
        def __init__(self):
            self.type = "CHILD_OF"
            self.influence = 1.0

    class FakeBall:
        def __init__(self):
            self.hide_render = False
            self.hide_viewport = False
            self.animation_data = None
            self.constraints = [FakeConstraint()]
            self.keyframes = []

        def animation_data_clear(self):
            self.animation_data = None

        def keyframe_insert(self, data_path, frame):
            self.keyframes.append((data_path, frame, getattr(self, data_path)))

    ball = FakeBall()
    fake_bpy = SimpleNamespace(
        data=SimpleNamespace(
            collections=SimpleNamespace(get=lambda name: None),
            objects=SimpleNamespace(get=lambda name: ball if name == "ball" else None),
        )
    )
    monkeypatch.setattr(cmd_action_mod, "bpy", fake_bpy)

    fakeshoot_cfg = {
        "timing": {"fps": 30.0, "frame_start": 1, "frame_end": 70, "peak_fake_frame": 15},
        "usage": {"allowed_roles": ["field_player"], "ball_required": True, "supports_ball": True},
    }
    _configure_action_balls("fakeshoot_l", fakeshoot_cfg, debug=False)

    assert ball.hide_render is True
    assert ball.hide_viewport is True
    assert ball.constraints[0].influence == 0.0
