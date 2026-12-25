"""Unit & integration tests for Audit Batch 3b (0-Colab Gameplay Depth):
1. shot_resolver.py: is_free_kick_over_wall=True lifts ball_z(p_wall) cleanly above jumping wall
   while dipping under the crossbar at p=1.0 (leaving _safe_max_z globally unchanged).
2. Corner cross_curve: inswinger vs outswinger (opposite curve_px sign) vs flat (55% zenith_px)
   with home/away parity.
3. Freekick is_cross + RelayTouchConfig: 2-leg ball flight, player_relay entity, GK anchored on 2nd contact.
4. Optional outcome='miss_over'/'miss_wide' on Corner & Freekick: is_goal=False, ball outside frame,
   no Act-3 Goal Review, VORBEI! Creator Lower-Third.
5. open_play/passing.py: deep counter initial passer at ~40m in side_view is NOT clamped back to 28m.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_freekick_over_wall_clears_jumping_wall_height():
    raw = json.loads((PROJECT_ROOT / "config/scenarios/deadball_03_freekick_direct_left_wall.json").read_text(encoding="utf-8-sig"))
    pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    tl = generate_timeline_from_playbook(pb)
    wall0 = next(e for e in tl["entities"] if "wall" in str(e.get("entity_id", "")))
    wall_y = float(wall0["spawn_offset"]["y"])
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    # Find flight segment (first segment with > 5 keyframes)
    flight_seg = next(s for s in ball["mode_timeline"] if len((s.get("anim") or {}).get("pos") or []) > 5)
    pos = flight_seg["anim"]["pos"]
    # Closest point to wall ground_y
    pt_wall = min(pos, key=lambda pt: abs(float(pt.get("ground_y", pt["y"])) - wall_y))
    z_px_at_wall = float(pt_wall.get("ground_y", pt_wall["y"])) - float(pt_wall["y"])
    # Before Batch 3b, z_px at wall (~765.6) was ~135px (~1.9m); with apex_p=0.35 + p>=0.90 cap it must be >= 150px
    assert z_px_at_wall >= 150.0, f"Expected freekick ball clearly above jumping wall (>=150px), got {z_px_at_wall:.1f}px"
    # Ball still finishes cleanly under crossbar at t_goal (end of flight segment)
    end_pt = pos[-1]
    assert float(end_pt["y"]) >= 560.0, f"Freekick end point too high above crossbar: y={end_pt['y']}"


def test_corner_cross_curve_inswinger_outswinger_flat_and_parity():
    base = {
        "playbook_type": "corner",
        "view": "side_view",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "corner_side": "left",
        "kicker_foot": "r",
        "delivery_type": "cross",
        "target": "goal_left_corner",
        "is_goal": True,
        "cast": {"kicker": "kimmich", "striker": "kane", "gk": "flekken"},
    }
    for gs in ("home", "away"):
        tl_in = generate_timeline_from_playbook({**base, "goal_side": gs, "cross_curve": "inswinger"})
        tl_out = generate_timeline_from_playbook({**base, "goal_side": gs, "cross_curve": "outswinger"})
        tl_flat = generate_timeline_from_playbook({**base, "goal_side": gs, "cross_curve": "flat"})

        c_in = tl_in["world_positions"]["cross_curve"]
        c_out = tl_out["world_positions"]["cross_curve"]
        c_flat = tl_flat["world_positions"]["cross_curve"]

        assert c_in["curve_px"] * c_out["curve_px"] < 0.0, f"Inswinger/Outswinger must have opposite signs ({gs})"
        assert c_flat["curve_px"] == 0.0
        assert c_flat["zenith_px"] < c_in["zenith_px"] * 0.65

    # Home vs Away inswinger curves must mirror sign in side_view
    c_home = generate_timeline_from_playbook({**base, "goal_side": "home", "cross_curve": "inswinger"})["world_positions"]["cross_curve"]
    c_away = generate_timeline_from_playbook({**base, "goal_side": "away", "cross_curve": "inswinger"})["world_positions"]["cross_curve"]
    assert c_home["curve_px"] * c_away["curve_px"] < 0.0


def test_freekick_cross_relay_chain_and_gk_timing():
    for gs, exp_st_view, forbidden_rel_views in (
        ("home", "CAM_side_left", ("CAM_side_right", "CAM_front_right", "CAM_back_right")),
        ("away", "CAM_side_right", ("CAM_side_left", "CAM_front_left", "CAM_back_left")),
    ):
        pb = {
            "playbook_type": "freekick",
            "view": "side_view",
            "goal_side": gs,
            "is_away_goal": (gs == "away"),
            "aspect_ratio": "9:16",
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "attacking_team": "bayern_muenchen",
            "defending_team": "bayer_leverkusen",
            "delivery_type": "cross",
            "finish_type": "header",
            "target": "goal_right_corner",
            "is_goal": True,
            "spot_pos": ([30.0, -22.0] if gs == "away" else [-30.0, 22.0]),
            "relay": {"actor": "olise", "action": "header"},
            "cast": {"shooter": "kimmich", "striker": "kane", "gk": "flekken", "wall": ["tapsoba", "bade"]},
        }
        tl = generate_timeline_from_playbook(pb)
        relay_ent = next((e for e in tl["entities"] if e.get("entity_id") == "player_relay"), None)
        assert relay_ent is not None, f"Expected player_relay entity ({gs})"
        assert relay_ent["player_id"] == "olise"
        t_relay = float(tl["world_positions"]["t_relay_contact"])
        t_goal = float(tl["goal_event"]["t_goal"])
        assert 0.8 < t_relay < t_goal - 0.5

        # 1. player_relay hat am Ball-Übergabepunkt eine aktive Kopfball-Action mit sauberem contact_frame
        t_cur = 0.0
        rel_hdr = None
        rel_hdr_start = 0.0
        for a in relay_ent["actions"]:
            if a.get("action_id") == "header":
                rel_hdr = a
                rel_hdr_start = t_cur
                break
            t_cur += float(a.get("duration_sec", 0.0))
        assert rel_hdr is not None, f"Expected active header action on player_relay ({gs})"
        assert rel_hdr.get("view") not in forbidden_rel_views, (
            f"player_relay faced away from goal/striker ({gs}): view={rel_hdr.get('view')}"
        )
        assert rel_hdr_start <= t_relay <= rel_hdr_start + float(rel_hdr["duration_sec"]), (
            f"t_relay={t_relay:.3f} outside player_relay header [{rel_hdr_start:.3f}..{rel_hdr_start + float(rel_hdr['duration_sec']):.3f}]"
        )

        # 2. player_striker blickt beim Kopfball klar zum eigenen Zieltor (home=links, away=rechts)
        striker_ent = next(e for e in tl["entities"] if e.get("entity_id") == "player_striker")
        st_hdr = next(a for a in striker_ent["actions"] if a.get("action_id") == "header")
        assert st_hdr.get("view") == exp_st_view, (
            f"player_striker header view wrong for goal_side={gs}: got {st_hdr.get('view')}, expected {exp_st_view}"
        )

        # 3. GK dive must start AFTER t_relay (anchored on 2nd contact, not 1st post relay!)
        gk = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
        t_gk_dive = 0.0
        for a in gk["actions"]:
            if "jump" in a["action_id"] or "block" in a["action_id"]:
                break
            t_gk_dive += float(a["duration_sec"])
        assert t_gk_dive >= t_relay - 0.1, f"GK dived too early on 1st post relay ({gs}): t_gk_dive={t_gk_dive:.2f} vs t_relay={t_relay:.2f}"


def test_deadball_miss_outcomes_nongoal_ui_and_no_act3():
    pb_cor = {
        "playbook_type": "corner",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "broadcast_overlay_style": "bundesliga_creator",
        "corner_side": "left",
        "delivery_type": "cross",
        "target": "goal_left_corner",
        "outcome": "miss_over",
        "cast": {"kicker": "kimmich", "striker": "kane", "gk": "flekken"},
    }
    tl = generate_timeline_from_playbook(pb_cor)
    assert tl["goal_event"]["is_goal"] is False
    assert tl["goal_event"]["outcome"] == "miss_over"
    ng = [u for u in (tl.get("ui_elements") or []) if u.get("sub_type") == "nongoal_lower_third"]
    assert len(ng) == 1 and ng[0]["headline"] == "VORBEI!"

    tl12, tl3, meta = build_deadball_3act_timelines(pb_cor, base_out_name="test_cor_miss", eff_face_mode="stylized")
    assert tl12 is not None and tl3 is None and meta.get("skipped_act3_reason") == "non_goal"

    pb_fk_wide = {
        "playbook_type": "freekick",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "broadcast_overlay_style": "bundesliga_creator",
        "delivery_type": "direct_shot",
        "target": "goal_left_corner",
        "outcome": "miss_wide",
        "spot_pos": [-30.0, 4.0],
        "cast": {"shooter": "kane", "gk": "flekken", "wall": ["tapsoba", "bade"]},
    }
    tl_fk = generate_timeline_from_playbook(pb_fk_wide)
    assert tl_fk["goal_event"]["is_goal"] is False
    assert tl_fk["goal_event"]["outcome"] == "miss_wide"
    ng_fk = [u for u in (tl_fk.get("ui_elements") or []) if u.get("sub_type") == "nongoal_lower_third"]
    assert len(ng_fk) == 1 and ng_fk[0]["headline"] == "VORBEI!"


def test_open_play_deep_counter_passer_not_clamped_to_28m():
    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "cast": {"passer": "kimmich", "striker": "kane", "gk": "flekken"},
        "steps": [
            {
                "step_type": "pass",
                "actor": "kimmich",
                "secondary_actor": "kane",
                "pass_style": "through_ball",
                # ~40m from home goal (-52.5m -> -12.5m)
                "start_pos": {"x": -12.5, "y": 4.0},
                "target_pos": {"x": -34.0, "y": 2.0},
            },
            {
                "step_type": "finish",
                "actor": "kane",
                "finish_type": "power",
                "finish_target": "goal_left_corner",
                "outcome": "goal",
            },
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    passer = next(e for e in tl["entities"] if e.get("player_id") == "kimmich")
    # In side_view home goal is at x~413; 28m from goal is x~920, 40m from goal is x~1160+
    assert float(passer["spawn_offset"]["x"]) > 1020.0, (
        f"Deep counter passer was clamped back to 28m: spawn_x={passer['spawn_offset']['x']}"
    )


@pytest.mark.parametrize("pb_type,outcome,view", [
    ("corner", "miss_over", "side_view"),
    ("corner", "miss_wide", "side_view"),
    ("freekick", "miss_over", "front_view"),
    ("freekick", "miss_wide", "front_view"),
])
def test_deadball_miss_over_and_miss_wide_no_gk_catch_or_ball_snap(pb_type: str, outcome: str, view: str):
    if pb_type == "corner":
        pb = {
            "playbook_type": "corner",
            "view": view,
            "goal_side": "home",
            "aspect_ratio": "9:16",
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "attacking_team": "bayern_muenchen",
            "defending_team": "bayer_leverkusen",
            "corner_side": "left",
            "delivery_type": "cross",
            "finish_type": "header",
            "outcome": outcome,
            "gk_behavior": "catch",  # even if default/explicit catch, miss must override it
            "cast": {"kicker": "kimmich", "striker": "kane", "gk": "flekken"},
        }
    else:
        pb = {
            "playbook_type": "freekick",
            "view": view,
            "goal_side": "home",
            "aspect_ratio": "9:16",
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "attacking_team": "bayern_muenchen",
            "defending_team": "bayer_leverkusen",
            "delivery_type": "direct_shot",
            "target": "goal_left_corner",
            "outcome": outcome,
            "gk_behavior": "catch",
            "spot_pos": [-30.0, 4.0],
            "cast": {"shooter": "kane", "gk": "flekken", "wall": ["tapsoba", "bade"]},
        }

    tl = generate_timeline_from_playbook(pb)
    assert tl["goal_event"]["is_goal"] is False
    assert tl["goal_event"]["outcome"] == outcome

    # 1. GK must NEVER play a catch-dive action (no baked-ball sprite!)
    gk = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
    gk_acts = [str(a.get("action_id", "")) for a in gk.get("actions", [])]
    assert not any("catch" in act for act in gk_acts), f"Unexpected GK catch action on {pb_type}/{outcome}: {gk_acts}"

    # 2. Ball must continue flying past t_goal to total_duration (no catch_hide truncation or -2000 teleport!)
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    dur = float(tl["render"]["duration_sec"])
    max_t_end = max(float(seg.get("t_end", 0.0)) for seg in ball["mode_timeline"])
    assert max_t_end >= dur - 0.15, f"Ball truncated early at {max_t_end}s (dur={dur}s) on {pb_type}/{outcome}"
    all_pts = [pt for seg in ball["mode_timeline"] for pt in (seg.get("anim") or {}).get("pos", [])]
    assert all(float(pt["x"]) > -500.0 and float(pt["y"]) > -500.0 for pt in all_pts), (
        f"Unexpected -2000 catch-hide teleport in miss trajectory on {pb_type}/{outcome}"
    )
    if outcome == "miss_over" and view == "side_view":
        # Ball must cross over crossbar at ~t_goal (NOT t_kick+1.3 fallback) and settle behind home goal (x < 360, goal line ~413)
        last_pos = ball["mode_timeline"][-1]["anim"]["pos"][-1]
        assert 0.0 <= float(last_pos["x"]) < 360.0, f"Expected miss_over ball behind home goal (<360), got x={last_pos['x']}"
        assert float(ball["mode_timeline"][-1]["t_start"]) < 3.0, (
            f"miss_over crossbar switch too late (t_goal fallback?): {ball['mode_timeline'][-1]['t_start']}"
        )
