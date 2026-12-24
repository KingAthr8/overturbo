"""Unit & parity tests for Audit Batch 4b:
1. side_view high flank/relay ball segments render above box players (z_index >= 3400.0)
   while front_view keeps Z_BALL = 2900.0 unchanged.
2. convert_legacy_to_steps() supports solo_dribble, square_pass, cutback, gk_behavior,
   defender_behavior, rebound_anchor and emits turn_to_run_r (never archived spin_to_r).
3. Parity smoke-tests comparing legacy OpenPlayPlaybook -> convert_legacy_to_steps -> sequence.py
   across representative cases from arp_hubs, paket_h2, gk_rush_and_square_pass, paket1/2, fv_09/fv_10.
"""
from __future__ import annotations

import pytest

from engine.pipeline.playbook_models import OpenPlayPlaybook, convert_legacy_to_steps
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook


def test_side_view_flank_and_relay_ball_z_above_players_and_front_unchanged():
    # 1. Freekick Cross Relay in side_view
    pb_fk_side = {
        "playbook_type": "freekick",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "delivery_type": "cross",
        "finish_type": "header",
        "target": "goal_right_corner",
        "is_goal": True,
        "spot_pos": [-30.0, 22.0],
        "relay": {"actor": "olise", "action": "header"},
        "cast": {"shooter": "kimmich", "striker": "kane", "gk": "flekken", "wall": ["tapsoba", "bade"]},
    }
    tl_fk = generate_timeline_from_playbook(pb_fk_side)
    rel = next(e for e in tl_fk["entities"] if e.get("entity_id") == "player_relay")
    stk = next(e for e in tl_fk["entities"] if e.get("entity_id") == "player_striker")
    max_player_z = max(float(rel.get("z_index", 0.0)), float(stk.get("z_index", 0.0)))
    ball = next(p for p in tl_fk["props"] if p.get("prop_entity_id") == "ball")
    # Segments during the flank/relay flight (before t_shot) must sit above players in side_view
    t_shot = float(tl_fk["goal_event"]["t_shot"])
    air_segs = [s for s in ball["mode_timeline"] if float(s["t_start"]) > 0.5 and float(s["t_end"]) <= t_shot + 0.02]
    assert air_segs, "Expected flank/relay air ball segments"
    for seg in air_segs:
        assert float(seg.get("z_index", 0.0)) > max_player_z, (
            f"side_view air ball z_index={seg.get('z_index')} must exceed player z={max_player_z}"
        )

    # 2. Corner Inswinger in side_view
    pb_cor_side = {
        "playbook_type": "corner",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "corner_side": "left",
        "kicker_foot": "r",
        "delivery_type": "cross",
        "cross_curve": "inswinger",
        "target": "goal_left_corner",
        "is_goal": True,
        "cast": {"kicker": "kimmich", "striker": "kane", "gk": "flekken"},
    }
    tl_cor = generate_timeline_from_playbook(pb_cor_side)
    stk_c = next(e for e in tl_cor["entities"] if e.get("entity_id") == "player_striker")
    ball_c = next(p for p in tl_cor["props"] if p.get("prop_entity_id") == "ball")
    t_shot_c = float(tl_cor["goal_event"]["t_shot"])
    air_c = [s for s in ball_c["mode_timeline"] if float(s["t_start"]) > 0.5 and float(s["t_end"]) <= t_shot_c + 0.02]
    assert air_c and all(float(s.get("z_index", 0.0)) > float(stk_c.get("z_index", 0.0)) for s in air_c)

    # 3. front_view keeps Z_BALL = 2900.0 unchanged
    pb_fk_front = {**pb_fk_side, "view": "front_view"}
    tl_f = generate_timeline_from_playbook(pb_fk_front)
    ball_f = next(p for p in tl_f["props"] if p.get("prop_entity_id") == "ball")
    t_shot_f = float(tl_f["goal_event"]["t_shot"])
    air_f = [s for s in ball_f["mode_timeline"] if float(s["t_start"]) > 0.5 and float(s["t_end"]) <= t_shot_f + 0.02]
    assert air_f and all(float(s.get("z_index", 0.0)) == 2900.0 for s in air_f)


def test_convert_legacy_to_steps_completeness_and_no_archived_spin():
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="side_view",
        passer_setup="square_pass",
        striker_run="finesse_spin",
        finish_type="power",
        gk_behavior="rush_out",
        defender_behavior="defender_block",
        outcome="gk_block",
        rebound_anchor={"x": 800.0, "y": 870.0},
        cast={"striker": "kane", "passer": "kimmich", "gk": "flekken", "defender": "tapsoba"},
    )
    steps = convert_legacy_to_steps(pb)
    step_types = [s.step_type for s in steps]
    assert step_types == ["pass", "skill", "finish"]
    assert steps[0].pass_style == "square_pass"
    assert steps[1].skill_type == "turn_to_run_r"
    assert steps[2].gk_behavior == "rush_out"
    assert steps[2].secondary_actor == "tapsoba"
    assert steps[2].rebound_pos == {"x": 800.0, "y": 870.0}

    pb_solo = OpenPlayPlaybook(
        playbook_type="open_play",
        view="side_view",
        passer_setup="solo_dribble",
        striker_run="run_into_box",
        finish_type="power",
        cast={"striker": "kane", "passer": "kimmich", "gk": "flekken"},
    )
    steps_solo = convert_legacy_to_steps(pb_solo)
    assert [s.step_type for s in steps_solo] == ["finish"]


@pytest.mark.parametrize(
    "case_id,overrides",
    [
        ("arp_hubs_flank", {"view": "side_view", "passer_setup": "flank_cross", "finish_type": "header", "outcome": "goal"}),
        ("paket_h2_solo", {"view": "side_view", "passer_setup": "solo_dribble", "finish_type": "power", "outcome": "goal"}),
        ("gk_rush_square", {"view": "side_view", "passer_setup": "square_pass", "finish_type": "power", "gk_behavior": "rush_out", "outcome": "goal"}),
        ("paket12_through_save", {"view": "side_view", "passer_setup": "through_ball", "finish_type": "power", "gk_behavior": "catch", "outcome": "gk_catch"}),
        ("fv_09_block", {"view": "front_view", "passer_setup": "flank_cross", "finish_type": "power", "gk_behavior": "block", "outcome": "gk_block", "block_direction": "neben_tor"}),
        ("fv_10_save", {"view": "front_view", "passer_setup": "through_ball", "finish_type": "finesse", "gk_behavior": "catch", "outcome": "gk_catch"}),
    ],
)
def test_legacy_adapter_to_sequence_parity(case_id: str, overrides: dict):
    base = {
        "playbook_type": "open_play",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "cast": {"striker": "kane", "passer": "kimmich", "gk": "flekken", "defender": "tapsoba"},
        **overrides,
    }
    pb_obj = OpenPlayPlaybook.model_validate(base)
    steps = convert_legacy_to_steps(pb_obj)
    adapted = {**base, "steps": [s.model_dump() for s in steps]}

    tl_legacy = generate_timeline_from_playbook(base)
    tl_adapted = generate_timeline_from_playbook(adapted)

    # Both produce valid duration, GK entity, ball prop, and matching goal/non-goal status
    assert float(tl_adapted["render"]["duration_sec"]) > 1.0
    assert any(e.get("entity_id") == "player_gk" for e in tl_adapted["entities"])
    assert any(p.get("prop_entity_id") == "ball" for p in tl_adapted["props"])
    exp_goal = (overrides.get("outcome", "goal") == "goal")
    assert bool((tl_legacy.get("goal_event") or {}).get("is_goal", False)) is exp_goal
    assert bool((tl_adapted.get("goal_event") or {}).get("is_goal", False)) is exp_goal

    if case_id == "gk_rush_square":
        dist_m = float((tl_adapted.get("goal_event") or {}).get("distance_m", 999.0))
        assert dist_m < 26.0, f"Expected realistic box distance (< 26m) for gk_rush_square, got {dist_m}m"
        gk_ent = next(e for e in tl_adapted["entities"] if e.get("entity_id") == "player_gk")
        gk_acts = [a.get("action_id") for a in gk_ent.get("actions", [])]
        assert "gk_block_short_l" in gk_acts, f"Expected gk_block_short_l in adapted GK actions, got {gk_acts}"
