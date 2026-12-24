"""Unit & integration tests for Audit Batch 2b:
1. Non-goal Creator Lower-Third (Save / Miss / Block) with static scorebug and no goal flash.
2. Deflected goal 'ABGEFÄLSCHT' label.
3. Own goal 'EIGENTOR! (ET)' + team separation + suppressed assist.
4. Normal goal Assist line in Creator Lower-Third.
5. build_deadball_3act_timelines returns 1-act (tl_act3=None) for is_goal=False.
6. Open-Play outcome='defender_block' schedules blocker & rebounds ball away from goal.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_ROOT = PROJECT_ROOT / "assets"


def _base_render_cfg(**overrides):
    cfg = {
        "duration_sec": 6.5,
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "playbook_type": "open_play",
        "aspect_ratio": "9:16",
        "broadcast_overlay_style": "bundesliga_creator",
        "match_context": {
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "home_score": 1,
            "away_score": 0,
            "time_str": "62:10",
        },
        "cast": {"striker": "kane", "gk": "flekken", "defender": "tapsoba"},
        "goal_event": {
            "is_goal": True,
            "t_goal": 2.4,
            "t_shot": 1.8,
            "scoring_team": "bayern_muenchen",
            "scoring_player": "kane",
            "distance_m": 16.5,
            "finish_label": "VOLLSPANN",
        },
    }
    cfg.update(overrides)
    return cfg


def test_nongoal_save_and_miss_lower_third_static_scorebug():
    from engine.pipeline.resolvers.ui_resolver import build_creator_broadcast_elements

    for outcome, exp_head in (("gk_catch", "PARADE!"), ("miss_wide", "VORBEI!"), ("defender_block", "GEBLOCKT!")):
        rcfg = _base_render_cfg(
            outcome=outcome,
            goal_event={"is_goal": False, "t_goal": 2.2, "t_shot": 1.6, "outcome": outcome},
        )
        elems = build_creator_broadcast_elements(rcfg, {"project_root": str(PROJECT_ROOT)}, ASSETS_ROOT, {"view_id": "side_view"})
        sub_types = [e.get("sub_type") for e in elems]
        assert "creator_goal_flash" not in sub_types
        assert "goal_lower_third" not in sub_types
        ng = [e for e in elems if e.get("sub_type") == "nongoal_lower_third"]
        assert len(ng) == 1, f"Expected 1 nongoal_lower_third for outcome={outcome}, got {sub_types}"
        assert ng[0]["headline"] == exp_head
        # Scorebug must remain static (no post-goal score flip element)
        score_texts = [e.get("text") for e in elems if e.get("sub_type") in ("home_score", "away_score")]
        assert "2" not in score_texts


def test_deflected_goal_label_abgefaelscht():
    from engine.pipeline.resolvers.ui_resolver import calculate_goal_distance_and_finish_label

    rcfg = _base_render_cfg(
        goal_event={
            "is_goal": True,
            "is_deflected": True,
            "t_deflect": 1.95,
            "distance_m": 18.0,
            "finish_label": "VOLLSPANN",
        }
    )
    dist_m, lbl = calculate_goal_distance_and_finish_label(rcfg, PROJECT_ROOT)
    assert dist_m == 18.0
    assert "ABGEFÄLSCHT" in lbl


def test_own_goal_headline_team_and_no_assist():
    from engine.pipeline.resolvers.ui_resolver import build_creator_broadcast_elements

    rcfg = _base_render_cfg(
        is_own_goal=True,
        assist_name="kimmich",
        goal_event={
            "is_goal": True,
            "is_own_goal": True,
            "t_goal": 2.4,
            "scoring_team": "bayern_muenchen",
            "scoring_player": "tapsoba",
            "distance_m": 9.0,
            "finish_label": "TOR",
        },
    )
    elems = build_creator_broadcast_elements(rcfg, {"project_root": str(PROJECT_ROOT)}, ASSETS_ROOT, {"view_id": "front_view"})
    lt = next(e for e in elems if e.get("sub_type") == "goal_lower_third")
    assert lt["headline"] == "EIGENTOR! (ET)"
    assert lt["scoring_team"] == "bayern_muenchen"
    assert lt["assist_name"] == ""


def test_normal_goal_includes_assist_line():
    from engine.pipeline.resolvers.ui_resolver import build_creator_broadcast_elements

    rcfg = _base_render_cfg(assist_name="kimmich")
    elems = build_creator_broadcast_elements(rcfg, {"project_root": str(PROJECT_ROOT)}, ASSETS_ROOT, {"view_id": "front_view"})
    lt = next(e for e in elems if e.get("sub_type") == "goal_lower_third")
    assert lt["headline"] == "TOR!"
    assert "KIMMICH" in lt["assist_name"].upper()


def test_build_deadball_3act_skips_act3_on_nongoal():
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines

    pb = {
        "playbook_type": "penalty",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "is_goal": False,
        "gk_behavior": "catch",
        "target": "goal_left_down",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "cast": {"shooter": "kane", "gk": "flekken"},
    }
    tl12, tl3, meta = build_deadball_3act_timelines(pb, base_out_name="test_ng_pen", eff_face_mode="stylized")
    assert tl12 is not None
    assert tl3 is None
    assert meta.get("act1_only") is True
    assert meta.get("skipped_act3_reason") == "non_goal"


def test_open_play_defender_block_schedules_blocker_and_rebounds_away():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "defender_id": "tapsoba",
        "cast": {"striker": "kane", "gk": "flekken"},
        "steps": [
            {
                "step_type": "finish",
                "actor": "kane",
                "secondary_actor": "tapsoba",
                "start_pos": {"x": 1220.0, "y": 930.0},
                "finish_type": "power",
                "finish_target": "goal_right_down",
                "outcome": "defender_block",
            }
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    ge = tl.get("goal_event") or {}
    assert bool(ge.get("is_goal", False)) is False
    blocker = next((e for e in tl["entities"] if e.get("player_id") == "tapsoba"), None)
    assert blocker is not None, "Expected blocker entity 'tapsoba' to be scheduled"
    assert any(a.get("action_id") in ("receive_r", "receive_l") for a in blocker.get("actions") or [])
    # Ball must NOT end inside the goal net (final y must stay well in front of goal line ~706px)
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    last_pt = ball["mode_timeline"][-1]["anim"]["pos"][-1]
    assert float(last_pt["y"]) > 750.0, f"Blocked ball should rebound away from goal, got y={last_pt['y']}"


def test_gk_save_no_double_ball_real_gk_ui_and_compact_tail():
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "bayer_leverkusen",
        "outcome": "gk_catch",
        "broadcast_overlay_style": "bundesliga_creator",
        "match_context": {
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "home_score": 1,
            "away_score": 0,
            "time_str": "58:12",
        },
        "cast": {"striker": "kane", "gk": "flekken"},
        "steps": [
            {
                "step_type": "finish",
                "actor": "kane",
                "start_pos": {"x": 850.0, "y": 870.0},
                "finish_type": "power",
                "finish_target": "goal_left_corner",
                "outcome": "gk_catch",
                "gk_behavior": "catch",
            }
        ],
    }
    tl = generate_timeline_from_playbook(pb)
    ge = tl.get("goal_event") or {}
    assert ge.get("is_goal") is False
    t_save = float(ge.get("t_goal") or 0.0)
    assert t_save > 0.4
    # 1. No hanging standalone ball after GK catch contact (no double ball!)
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    last_seg_end = float(ball["mode_timeline"][-1]["t_end"])
    assert last_seg_end <= t_save + 0.02, f"Standalone ball lingered past catch: t_end={last_seg_end} vs t_save={t_save}"
    # 2. Compact post-save tail (<= t_save + 2.5s, no 5s freeze tail)
    dur = float(tl.get("duration_sec") or tl["render"]["duration_sec"])
    assert dur <= t_save + 2.5, f"Expected compact post-save duration, got {dur}s for t_save={t_save}s"
    # 3. Non-goal Lower-Third resolves real GK 'flekken' (never literal 'GK') AND encodes exact Scorebug minute (58)
    ng = next(u for u in (tl.get("ui_elements") or []) if u.get("sub_type") == "nongoal_lower_third")
    assert "flekken" in str(ng.get("src", "")).lower(), f"Expected real GK flekken in lower-third src, got {ng.get('src')}"
    assert "_t58" in str(ng.get("src", "")), f"Expected minute slug '_t58' matching Scorebug 58:12, got {ng.get('src')}"
    # 4. GK catch landing stays near goal line / post (no +65px fly-out into open 5m box)
    gk_ent = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
    jump_act = next(a for a in gk_ent["actions"] if "jump" in a["action_id"])
    routes = jump_act["routes"]
    assert len(routes) >= 3
    contact_pt = routes[-3]
    land_pt = routes[-1]
    assert abs(float(land_pt["x"]) - float(contact_pt["x"])) <= 20.0, (
        f"GK slid too far out of goal after catch: contact_x={contact_pt['x']} -> land_x={land_pt['x']}"
    )
    assert abs(float(land_pt["y"]) - float(contact_pt["y"])) <= 25.0, (
        f"GK slid too far vertically after catch: contact_y={contact_pt['y']} -> land_y={land_pt['y']}"
    )


def test_shot_deflected_goal_moderate_arc_and_clean_net_entry():
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    raw = json.loads((PROJECT_ROOT / "config/scenarios/shot_deflected_goal.json").read_text(encoding="utf-8-sig"))
    pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    tl = generate_timeline_from_playbook(pb)
    ge = tl["goal_event"]
    assert float(ge["t_goal"]) - float(ge["t_deflect"]) <= 0.60
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    # Post-deflection flight segment ends cleanly below the crossbar (y >= 720 in side_view)
    deflect_seg = next(m for m in ball["mode_timeline"] if abs(float(m["t_end"]) - float(ge["t_goal"])) < 0.02)
    last_pt = deflect_seg["anim"]["pos"][-1]
    assert float(last_pt["y"]) >= 725.0, f"Deflected ball too high on crossbar: y={last_pt['y']}"


def test_corner_short_presser_transitions_to_jockey_defend():
    import math
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    raw = json.loads((PROJECT_ROOT / "config/scenarios/deadball_07_corner_short_finesse.json").read_text(encoding="utf-8-sig"))
    pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    tl = generate_timeline_from_playbook(pb)
    presser = next(e for e in tl["entities"] if e.get("entity_id") == "defense_corner_4")
    acts = presser.get("actions") or []
    act_ids = [a.get("action_id") for a in acts]
    assert "jockey_defend" in act_ids, f"Expected presser to transition into jockey_defend, got {act_ids}"
    assert any(a in ("jog", "fast_run") for a in act_ids), f"Expected initial press run/jog, got {act_ids}"
    jockeys = [a for a in acts if a.get("action_id") == "jockey_defend"]
    assert jockeys, f"Expected presser to transition into jockey_defend, got {act_ids}"
    total_jockey_dur = sum(float(j.get("duration_sec", 0.0)) for j in jockeys)
    assert total_jockey_dur >= 1.2, (
        f"Expected meaningful Phase-2 jockey_defend (>= 1.2s), got {total_jockey_dur}s"
    )
    # Solange Musiala links von #6 steht, darf Phase 2a NICHT auf CAM_side_right (Rücken zu Musiala!) stehen
    assert jockeys[0].get("view") in ("CAM_side_left", "CAM_back_left", "CAM_back"), (
        f"First Phase-2 jockey_defend turned away from ball carrier on left: view={jockeys[0].get('view')}"
    )
    for j in jockeys:
        j_routes = j.get("routes") or []
        max_drift = max((math.hypot(float(r["x"]), float(r["y"])) for r in j_routes), default=0.0)
        assert max_drift <= 10.0, f"Phase-2 jockey_defend drift too large (ice-skating): {max_drift:.1f}px"

