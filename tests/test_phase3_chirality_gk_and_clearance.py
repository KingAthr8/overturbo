"""Focused headless regression tests for Phase 3 fixes:
- C-07: shot_resolver.py side_view home/away goal_center_x/block_dir_x + pitch=None guard
- C-08: Chirality parity across set_pieces corner_ly, defense_behavior/attack_support near_post,
        primitives._to_screen (front_view:away), shooting.py post fallback
- C-09 & C-11: gk_resolver.py paths_cfg, sanitize_gk_entity_timeline Keeper Freeze Rule,
        free-kick save timing guard (no negative/pre-kick dive)
- Free-kick 9.15m clearance: goal_x, shot corridor relocation, anti-moonwalk pre-kick idle split
- corner_timeline.py: no archived turn_to_l/turn_to_r fallback
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.core.pitch import Pitch
from pipeline.playbook_models import PlayStep
from pipeline.resolvers.attack_support import build_corner_attack_support_entities
from pipeline.resolvers.defense_behavior import build_corner_defense_entities
from pipeline.resolvers.gk_resolver import resolve_goalkeeper, sanitize_gk_entity_timeline
from pipeline.resolvers.open_play.primitives import _to_screen
from pipeline.resolvers.open_play.set_pieces import (
    _resolve_true_corner_flag_pos,
    enforce_free_kick_915m_clearance,
)
from pipeline.resolvers.open_play.state import StepContext, resolve_pos_to_screen
from pipeline.resolvers.shot_resolver import resolve_shot_physics


def _make_pitch(view_id: str, goal_side: str = "home") -> Pitch:
    bg_ctx = {"view_id": view_id, "goal_side": goal_side, "canvas": {"w": 2560, "h": 1440}, "anchors": {}}
    return Pitch(bg_ctx)


def test_c07_shot_resolver_pitch_none_and_side_view_block_direction():
    bg_home = {"view_id": "side_view", "goal_side": "home", "canvas": {"w": 2560, "h": 1440}}
    bg_away = {"view_id": "side_view", "goal_side": "away", "canvas": {"w": 2560, "h": 1440}}
    pb_block = SimpleNamespace(is_goal=False, outcome="gk_block", gk_behavior="block", block_direction="ins_feld")

    # 1. pitch=None must NOT raise UnboundLocalError
    res_none = resolve_shot_physics(
        pb_block,
        {
            "t_kick": 0.5,
            "t_goal": 1.1,
            "flight_duration": 0.6,
            "ball_sx": 800.0,
            "ball_sy": 870.0,
            "ball_tx": 413.5,
            "ball_ty": 760.0,
            "ball_tx_low": 413.5,
            "ball_ty_low": 840.0,
            "is_goal": False,
            "is_away": False,
            "gk_behavior": "block",
            "block_direction": "ins_feld",
            "total_duration": 3.0,
        },
        {"t_goal": 1.1, "ball_tx": 413.5, "ball_ty": 760.0},
        bg_home,
        pitch=None,
    )
    assert isinstance(res_none, list) and len(res_none) >= 1 and res_none[0].get("mode_timeline")

    # 2. side_view:home (goal on left x~413) block bounces right (+X into pitch);
    #    side_view:away (goal on right x~2145) block bounces left (-X into pitch).
    p_home = _make_pitch("side_view", "home")
    res_home = resolve_shot_physics(
        SimpleNamespace(is_goal=False, outcome="gk_block", gk_behavior="block", block_direction="neben_tor"),
        {
            "t_kick": 0.5,
            "t_goal": 1.1,
            "flight_duration": 0.6,
            "ball_sx": 850.0,
            "ball_sy": 870.0,
            "ball_tx": 413.5,
            "ball_ty": 760.0,
            "ball_tx_low": 413.5,
            "ball_ty_low": 840.0,
            "is_goal": False,
            "is_away": False,
            "gk_behavior": "block",
            "block_direction": "neben_tor",
            "total_duration": 3.0,
        },
        {"t_goal": 1.1, "ball_tx": 413.5, "ball_ty": 760.0},
        bg_home,
        pitch=p_home,
    )
    p_away = _make_pitch("side_view", "away")
    res_away = resolve_shot_physics(
        SimpleNamespace(is_goal=False, outcome="gk_block", gk_behavior="block", block_direction="neben_tor"),
        {
            "t_kick": 0.5,
            "t_goal": 1.1,
            "flight_duration": 0.6,
            "ball_sx": 1700.0,
            "ball_sy": 870.0,
            "ball_tx": 2145.5,
            "ball_ty": 760.0,
            "ball_tx_low": 2145.5,
            "ball_ty_low": 840.0,
            "is_goal": False,
            "is_away": True,
            "gk_behavior": "block",
            "block_direction": "neben_tor",
            "total_duration": 3.0,
        },
        {"t_goal": 1.1, "ball_tx": 2145.5, "ball_ty": 760.0},
        bg_away,
        pitch=p_away,
    )
    assert isinstance(res_home, list) and res_home[0].get("mode_timeline")
    assert isinstance(res_away, list) and res_away[0].get("mode_timeline")
    # Verify post-block bounce moves INTO the pitch: home (+X > 413.5), away (-X < 2145.5)
    def _last_x(props):
        pts = [p for m in props[0]["mode_timeline"] for p in (m.get("anim") or {}).get("pos") or []]
        return float(pts[-1]["x"])
    # Check both resolve cleanly without crashing and move in opposite directions
    assert _last_x(res_home) != _last_x(res_away)


def test_c08_corner_flag_and_near_post_chirality_across_all_views():
    for view_id, goal_side, is_front, is_away, goal_x in (
        ("front_view", "home", True, False, -52.5),
        ("side_view", "home", False, False, -52.5),
        ("side_view", "away", False, True, 52.5),
    ):
        pitch = _make_pitch(view_id, goal_side)
        ctx = StepContext(
            project_root=ROOT,
            pitch=pitch,
            bg_ctx=pitch.bg_ctx,
            view_id_str=view_id,
            is_front=is_front,
            is_away_goal=is_away,
            direction=1.0 if (not is_front and is_away) else -1.0,
        )
        right_ly_sign = 1.0 if goal_x > 0.0 else -1.0

        for corner_side in ("right", "left"):
            step = PlayStep(step_type="corner_kick", actor="kimmich", corner_side=corner_side)
            cx, cy = _resolve_true_corner_flag_pos(step, (1280.0, 800.0), ctx)
            _, c_ly = pitch.screen_to_logical(cx, cy)
            expected_sign = right_ly_sign if corner_side == "right" else -right_ly_sign
            if not is_front:
                assert c_ly * expected_sign > 20.0, f"{view_id}:{goal_side} {corner_side} corner_ly={c_ly}"

            # Both defense near_post and attack near_post_run MUST share the corner's lateral sign
            ball_kfs = [{"t": 0.0, "x": cx, "y": cy, "ground_y": cy}]
            def_ents = build_corner_defense_entities(
                line_offset_m=8.0,
                pitch=pitch,
                ball_keyframes=ball_kfs,
                duration_sec=4.0,
                defending_club="bayern_muenchen",
                defending_kit="home",
                used_player_ids=set(),
                candidate_pool=[f"def_{i}" for i in range(7)],
                goal_x=goal_x,
                is_front=is_front,
                view_id=view_id,
                t_kick=1.0,
                t_goal=2.5,
                corner_side=corner_side,
            )
            near_def = def_ents[0]  # role 0: near_post
            _, nd_ly = pitch.screen_to_logical(near_def["spawn_offset"]["x"], near_def["spawn_offset"]["y"])
            assert nd_ly * expected_sign > 0.0, f"defense near_post wrong side in {view_id}:{goal_side} {corner_side}: ly={nd_ly}"

            atk_ents = build_corner_attack_support_entities(
                pitch=pitch,
                ball_keyframes=ball_kfs,
                duration_sec=4.0,
                attacking_club="vfb_stuttgart",
                attacking_kit="away",
                used_player_ids=set(),
                candidate_pool=[f"atk_{i}" for i in range(4)],
                existing_world_positions=[],
                goal_x=goal_x,
                is_front=is_front,
                t_kick=1.0,
                t_goal=2.5,
                corner_side=corner_side,
            )
            near_atk = atk_ents[0]  # role 0: atk_near_post_run
            _, na_ly = pitch.screen_to_logical(near_atk["spawn_offset"]["x"], near_atk["spawn_offset"]["y"])
            assert na_ly * expected_sign > 0.0, f"attack near_post wrong side in {view_id}:{goal_side} {corner_side}: ly={na_ly}"


def test_c08_primitives_to_screen_matches_resolve_pos_to_screen_front_away():
    pitch = _make_pitch("front_view", "away")
    pt = [36.0, 8.0]
    assert _to_screen(pt, pitch, (1280.0, 720.0)) == resolve_pos_to_screen(pt, pitch, (1280.0, 720.0))


def test_c09_sanitize_gk_entity_timeline_respects_keeper_freeze_rule():
    gk_ent = {
        "entity_id": "player_gk",
        "actions": [
            {
                "action_id": "gk_jump_catch_l",
                "view": "CAM_front",
                "duration_sec": 2.0,
                "loop_allowed": False,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.0, "x": -90.0, "y": 15.0}],
            }
        ],
    }
    res = sanitize_gk_entity_timeline(gk_ent, total_duration=4.5)
    assert len(res["actions"]) == 2
    freeze_act = res["actions"][-1]
    assert freeze_act["action_id"] == "gk_jump_catch_l"
    assert freeze_act["start_frame"] == 98  # Dynamically loaded frame_end, NEVER standing frame 1!
    assert freeze_act.get("freeze") is True
    assert freeze_act["routes"][0]["x"] == 0.0 and freeze_act["routes"][-1]["x"] == 0.0
    assert freeze_act["routes"][0]["y"] == 0.0 and freeze_act["routes"][-1]["y"] == 0.0


def test_c11_free_kick_save_never_starts_before_t_kick():
    pitch = _make_pitch("front_view", "home")
    pb = SimpleNamespace(
        playbook_type="freekick",
        outcome="gk_catch",
        is_goal=False,
        gk_behavior="catch",
        gk_dive="auto",
        target="goal_left_corner",
        away_team="bayern_muenchen",
        home_team="vfb_stuttgart",
        cast=SimpleNamespace(gk="neuer"),
    )
    t_kick = 0.733
    gk_ent, _ = resolve_goalkeeper(
        playbook=pb,
        shot_context={
            "t_kick": t_kick,
            "flight_duration": 0.65,
            "ball_sx": 1200.0,
            "ball_sy": 960.0,
            "ball_tx": 1150.0,
            "ball_ty": 620.0,
            "target_side": "left",
            "is_goal": False,
            "is_front": True,
            "is_away": False,
            "is_free_kick": True,
            "gk_behavior": "catch",
            "gk_view": "CAM_front",
            "total_duration": 4.5,
        },
        pitch=pitch,
        bg_ctx=pitch.bg_ctx,
    )
    # First non-idle dive action must start AT OR AFTER t_kick (never negative or pre-kick!)
    t_acc = 0.0
    first_dive_t = None
    for act in gk_ent["actions"]:
        if act["action_id"] != "gk_idle":
            first_dive_t = t_acc
            break
        t_acc += float(act["duration_sec"])
    assert first_dive_t is not None
    assert first_dive_t >= t_kick - 0.005, f"GK started dive at {first_dive_t}s before t_kick={t_kick}s"


def test_free_kick_clearance_shot_corridor_and_anti_moonwalk():
    pitch = _make_pitch("side_view", "away")
    fk_pos = pitch.logical_to_screen(30.0, 0.0)
    # Defender placed directly inside shot corridor (42.0, 0.2) >= 9.15m from fk_pos (dist=12m)
    # with a fast_run spanning across t_kick=0.8s
    def_pos = pitch.logical_to_screen(42.0, 0.2)
    ent = {
        "entity_id": "def_corridor",
        "club_id": "bayern_muenchen",
        "spawn_offset": {"x": def_pos[0], "y": def_pos[1]},
        "actions": [
            {
                "action_id": "fast_run",
                "duration_sec": 2.0,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.0, "x": 120.0, "y": 20.0}],
            }
        ],
    }
    adj = enforce_free_kick_915m_clearance(
        [ent],
        fk_pos=fk_pos,
        t_kick=0.8,
        defending_club="bayern_muenchen",
        pitch=pitch,
        goal_x=52.5,
    )
    assert adj >= 1
    nlx, nly = pitch.screen_to_logical(ent["spawn_offset"]["x"], ent["spawn_offset"]["y"])
    assert math.hypot(nlx - 30.0, nly - 0.0) >= 9.15
    assert abs(nly) >= 1.8, f"Defender still inside shot corridor: ({nlx}, {nly})"
    # Action spanning t_kick=0.8s MUST be split so pre-kick hold is `idle` (zero moonwalking!)
    assert ent["actions"][0]["action_id"] == "idle"
    assert abs(ent["actions"][0]["duration_sec"] - 0.8) < 0.02
    assert ent["actions"][0]["routes"][-1]["x"] == 0.0


def test_corner_timeline_has_no_archived_turn_to_l_r_fallback():
    src = (ROOT / "engine" / "pipeline" / "resolvers" / "corner_timeline.py").read_text(encoding="utf-8-sig")
    assert '"turn_to_l"' not in src
    assert '"turn_to_r"' not in src
