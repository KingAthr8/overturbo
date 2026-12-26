"""Unit tests for Abwehr-Welle 1: Action/Route Anchor, block/slide_tackle_miss/slide_tackle_foul, ghost-ball guard, and no duplicate spawns."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.playbook_models import OpenPlayPlaybook
from pipeline.resolvers.defender_matchup import (
    DefenderMatchup,
    _FORBIDDEN_AUTONOMOUS_ACTIONS,
    _sample_entity_screen_pos,
)
from pipeline.playbook_to_timeline import generate_timeline_from_playbook


def _load_act12_playbook() -> dict:
    src = json.loads(
        (
            ROOT
            / "matchday"
            / "borussia_dortmund_bayern_muenchen"
            / "docs"
            / "api_job_1798260644810554700_deadball_3act_act12_timeline.json"
        ).read_text(encoding="utf-8")
    )
    pb = copy.deepcopy(src["playbook"])
    pb["steps"] = []
    pb["match_folder"] = ""
    return pb


def _resolve_pb(pb_dict: dict) -> dict:
    return generate_timeline_from_playbook(pb_dict)


def _action_time_range(ent: dict, action_id: str) -> tuple[float, float, dict]:
    t_cur = float(ent.get("t_offset", 0.0) or 0.0)
    for a in ent.get("actions") or []:
        dur = float(a.get("duration_sec", 0.0) or 0.0)
        if a.get("action_id") == action_id:
            return t_cur, t_cur + dur, a
        t_cur += dur
    raise AssertionError(f"action_id={action_id} not found in {[a.get('action_id') for a in ent.get('actions') or []]}")


def test_track_action_window_mapping_handles_compiled_idle_and_bind_expansion():
    """Logical player_tracks index (e.g. p1 action #2 carry, p2 action #3 finish) maps to exact compiled time window despite 10+ expanded animations."""
    pb = _load_act12_playbook()
    # Anchor defender to p1 action #2 (carry after fakeshoot_l -> compiled entity has many idle/bind actions!)
    pb["defender_matchups"] = [
        {
            "defender_id": "upamecano",
            "target_role": "passer",
            "mode": "slide_tackle_miss",
            "target_actor": "p1",
            "target_action_index": 2,
            "trigger_phase": "mid",
        }
    ]
    tl = _resolve_pb(pb)
    p1_ent = next(e for e in tl["entities"] if e.get("player_id") == "chukwuemeka")
    assert len(p1_ent["actions"]) >= 8, "Expected compiled entity to have >=8 expanded animations"
    def_ent = next(e for e in tl["entities"] if e.get("is_defender_matchup"))
    anc = def_ent.get("matchup_anchor") or {}
    assert anc.get("window_matched") is True, f"Expected exact (p1, 2) window match, got {anc}"
    # p1 action #2 is the carry after fakeshoot_l (~2.53s - 3.72s), mid ~3.13s (+0.12s miss lag)
    assert 2.5 <= float(anc["t_trigger"]) <= 4.1, f"Unexpected t_trigger for (p1, 2) mid: {anc}"


def test_block_mode_uses_receive_not_jump_block_and_clears_goal_shot_ray():
    """block mode uses receive_r/l (never jump_block/wall_jump), syncs F15 late on outcome='goal', and avoids torso clipping."""
    pb = _load_act12_playbook()
    # p2 action #3 is the final volley finish
    pb["defender_matchups"] = [
        {
            "defender_id": "upamecano",
            "target_role": "shooter",
            "mode": "block",
            "target_actor": "p2",
            "target_action_index": 3,
            "trigger_phase": "impact",
        }
    ]
    tl = _resolve_pb(pb)
    def_ent = next(e for e in tl["entities"] if e.get("is_defender_matchup"))
    aids = [a["action_id"] for a in def_ent["actions"]]
    assert any(a in ("receive_r", "receive_l") for a in aids), f"Expected receive_r/l for block, got {aids}"
    assert "jump_block" not in aids and "wall_jump" not in aids
    assert "slide_tackle" not in aids and "get_tackled" not in aids

    anc = def_ent["matchup_anchor"]
    assert anc["window_matched"] is True
    t_shot = float(tl["goal_event"]["t_shot"])
    # Late block attempt on goal outcome: t_trigger slightly after t_shot (+0.10..0.15s)
    assert anc["t_trigger"] >= t_shot + 0.05, f"Expected late block attempt after t_shot={t_shot}, got {anc}"

    # Verify blocker is not teleporting with >20 m/s start spike
    for a in def_ent["actions"]:
        rts = a.get("routes") or []
        for r0, r1 in zip(rts, rts[1:]):
            dt = float(r1["t"]) - float(r0["t"])
            if dt > 1e-4:
                spd_px = math.hypot(float(r1["x"]) - float(r0["x"]), float(r1["y"]) - float(r0["y"])) / dt
                assert spd_px < 480.0, f"Unrealistic speed spike in block defender: {spd_px:.1f} px/s in {a['action_id']}"


def test_slide_tackle_miss_leaves_attacker_untouched_and_slides_past():
    """slide_tackle_miss uses slide_tackle (F18), maintains lateral miss clearance, and does not modify target_ent."""
    pb = _load_act12_playbook()
    pb["defender_matchups"] = [
        {
            "defender_id": "upamecano",
            "target_role": "passer",
            "mode": "slide_tackle_miss",
            "target_actor": "p1",
            "target_action_index": 2,
            "trigger_phase": "mid",
        }
    ]
    tl = _resolve_pb(pb)
    def_ent = next(e for e in tl["entities"] if e.get("is_defender_matchup"))
    p1_ent = next(e for e in tl["entities"] if e.get("player_id") == "chukwuemeka")

    def_aids = [a["action_id"] for a in def_ent["actions"]]
    p1_aids = [a["action_id"] for a in p1_ent["actions"]]
    assert "slide_tackle" in def_aids
    assert "get_tackled" not in def_aids
    assert "get_tackled" not in p1_aids, "slide_tackle_miss must NOT modify target_ent into get_tackled"

    t_s0, _, slide_act = _action_time_range(def_ent, "slide_tackle")
    assert len(slide_act.get("routes") or []) == 3, "slide_tackle should have 3-point slide routes"
    t_trig = float(def_ent["matchup_anchor"]["t_trigger"])
    assert abs((t_s0 + 0.60) - t_trig) <= 0.08, f"F18 contact should align near t_trigger={t_trig}, t_s0={t_s0}"

    # Check lateral miss clearance at t_trigger
    dx, dy = _sample_entity_screen_pos(def_ent, t_trig)
    ax, ay = _sample_entity_screen_pos(p1_ent, t_trig)
    assert math.hypot(dx - ax, dy - ay) >= 12.0, "slide_tackle_miss should slide visibly past carrier"


def test_slide_tackle_foul_mid_buildup_aborts_play_at_exact_anchor():
    """Mid-buildup slide_tackle_foul (on skill: fakeshoot_l) stays at exact anchor, aborts play cleanly (is_goal=False, no ghost ball, no act3 replay)."""
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    pb = _load_act12_playbook()
    # p1[1] is skill: fakeshoot_l (start ~ 1.202s) and p1[2] is carry (start ~ 2.535s)
    pb["defender_matchups"] = [
        {
            "defender_id": "upamecano",
            "target_role": "passer",
            "mode": "slide_tackle_foul",
            "target_actor": "p1",
            "target_action_index": 2,
            "trigger_phase": "start",
        }
    ]
    tl = _resolve_pb(pb)
    def_ent = next(e for e in tl["entities"] if e.get("is_defender_matchup"))
    p1_ent = next(e for e in tl["entities"] if e.get("player_id") == "chukwuemeka")
    anc = def_ent["matchup_anchor"]
    assert anc.get("ghost_ball_deferred") is False, f"Mid-buildup foul must NOT silently defer: {anc}"
    assert anc.get("foul_abort") is True
    assert abs(float(anc["t_trigger"]) - float(anc["t_trigger_requested"])) < 1e-3
    t_foul = float(anc["t_trigger"])
    assert 2.0 <= t_foul <= 2.75, f"Expected exact carry start near ~2.535s, got {t_foul}"

    # Tackler slides at exact anchor t_foul (F18 = t_s0 + 0.60)
    t_s0, _, _ = _action_time_range(def_ent, "slide_tackle")
    assert abs((t_s0 + 0.60) - t_foul) <= 0.08

    # Victim enters get_tackled at t_foul + ground freeze frame 49
    t_gt0, _, _ = _action_time_range(p1_ent, "get_tackled")
    assert abs(t_gt0 - t_foul) <= 0.05
    assert p1_ent["actions"][-1]["action_id"] == "get_tackled"
    assert p1_ent["actions"][-1].get("freeze") is True
    assert p1_ent["actions"][-1].get("freeze_frame") == 49

    # Play aborted cleanly: no goal, no subsequent ball flight, shortened clip duration
    ge = tl.get("goal_event") or {}
    assert ge.get("is_goal") is False
    assert ge.get("outcome") == "foul"
    assert float(tl["duration_sec"]) <= t_foul + 2.35
    ball_mt = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")["mode_timeline"]
    valid_prop_modes = {p.stem for p in (ROOT / "config" / "prop_modes").glob("*.json")}
    for seg in ball_mt:
        assert seg.get("prop_mode_id") in valid_prop_modes, f"Invalid prop_mode_id: {seg.get('prop_mode_id')}"
    post_foul_segs = [seg for seg in ball_mt if float(seg["t_start"]) >= t_foul - 0.01]
    assert post_foul_segs, "Expected loose-ball roll-out + ball_still after foul"
    assert post_foul_segs[-1].get("prop_mode_id") == "ball_still"
    for seg in post_foul_segs:
        pts = (seg.get("anim") or {}).get("pos") or []
        if len(pts) >= 2:
            assert math.hypot(float(pts[-1]["x"]) - float(pts[0]["x"]), float(pts[-1]["y"]) - float(pts[0]["y"])) < 100.0

    # 3-act replay must cleanly skip act3 without crash
    tl12, tl3, meta = build_deadball_3act_timelines(pb, base_out_name="test_foul_abort", eff_face_mode="stylized")
    assert tl3 is None
    assert meta.get("is_goal") is False


def test_no_ball_segment_has_negative_local_timestamps():
    """No ball mode_timeline segment (including ball_still bridges) may contain negative local keyframe t values."""
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    pb = _load_act12_playbook()
    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_ball_t_nonneg", eff_face_mode="stylized")
    for tag, tl in (("act12", tl12), ("act3", tl3)):
        assert tl is not None
        ball_prop = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
        for idx, seg in enumerate(ball_prop.get("mode_timeline") or []):
            anim = seg.get("anim") or {}
            for ch in ("pos", "scale", "rot"):
                for k in anim.get(ch) or []:
                    assert float(k["t"]) >= -1e-6, (
                        f"[{tag}] Negative local t={k['t']} in ball seg #{idx} ({seg.get('prop_mode_id')}, "
                        f"{seg.get('t_start')}->{seg.get('t_end')}) channel={ch}"
                    )


def test_slide_tackle_foul_on_terminal_finish_fells_victim_cleanly():
    """Anchoring slide_tackle_foul on shooter's terminal finish fells shooter right after shot contact into get_tackled + ground_freeze."""
    pb = _load_act12_playbook()
    pb["defender_matchups"] = [
        {
            "defender_id": "upamecano",
            "target_role": "shooter",
            "mode": "slide_tackle_foul",
            "target_actor": "p2",
            "target_action_index": 3,
            "trigger_phase": "impact",
        }
    ]
    tl = _resolve_pb(pb)
    def_ent = next(e for e in tl["entities"] if e.get("is_defender_matchup"))
    p2_ent = next(e for e in tl["entities"] if e.get("player_id") == "schlotterbeck")
    assert "slide_tackle" in [a["action_id"] for a in def_ent["actions"]]
    assert "get_tackled" in [a["action_id"] for a in p2_ent["actions"]]
    t_shot = float(tl["goal_event"]["t_shot"])
    t_gt0, _, _ = _action_time_range(p2_ent, "get_tackled")
    # Shooter gets the shot off cleanly, then gets felled right after impact
    assert t_gt0 >= t_shot + 0.05, f"Victim must release shot before get_tackled: t_gt0={t_gt0}, t_shot={t_shot}"
    assert p2_ent["actions"][-1].get("freeze_frame") == 49


def test_autonomous_modes_still_forbid_tackle_actions_and_no_duplicate_defense_chain_spawn():
    """Autonomous modes never emit slide_tackle/get_tackled, and explicit matchup defender is excluded from defense_chain."""
    pb = _load_act12_playbook()
    pb["defense_behavior_model"] = "compact_back4"
    pb["defender_matchups"] = [
        {
            "defender_id": "upamecano",
            "target_role": "shooter",
            "mode": "tight_press",
        },
        {
            "defender_id": "tah",
            "target_role": "passer",
            "mode": "slide_tackle_miss",
            "target_actor": "p1",
            "target_action_index": 2,
            "trigger_phase": "mid",
        },
    ]
    tl = _resolve_pb(pb)
    matchups = [e for e in tl["entities"] if e.get("is_defender_matchup")]
    chain = [e for e in tl["entities"] if e.get("is_defense_chain")]
    assert len(matchups) == 2

    # Autonomous tight_press must NEVER contain forbidden actions
    tp_ent = next(e for e in matchups if e.get("player_id") == "upamecano")
    assert all(a["action_id"] not in _FORBIDDEN_AUTONOMOUS_ACTIONS for a in tp_ent["actions"])

    # Zero duplicate player_id between defender_matchups and defense_chain
    m_pids = {e["player_id"] for e in matchups}
    c_pids = {e["player_id"] for e in chain}
    assert m_pids.isdisjoint(c_pids), f"Duplicate spawn between matchup {m_pids} and defense_chain {c_pids}"


def test_defender_matchup_model_validates_anchor_fields():
    m = DefenderMatchup.model_validate({
        "defender_id": "upamecano",
        "target_role": "shooter",
        "mode": "slide_tackle_foul",
        "target_actor": "p2",
        "target_action_index": 3,
        "trigger_phase": "impact",
        "trigger_progress": 0.75,
    })
    assert m.mode == "slide_tackle_foul"
    assert m.target_actor == "p2"
    assert m.target_action_index == 3
    assert m.trigger_phase == "impact"
    assert m.trigger_progress == 0.75


def test_api_playbook_and_director_overrides_roundtrip_wave1_modes_and_anchors():
    """OpenPlayPlaybook and DirectorOverrideRequest accept and round-trip Wave 1 modes + anchor fields."""
    from pipeline.core.director_overrides import DirectorOverrideRequest

    for mode in ("block", "slide_tackle_miss", "slide_tackle_foul"):
        req = DirectorOverrideRequest.model_validate({
            "defender_id": "upamecano",
            "defender_mode": mode,
            "secondary_defender_id": "tah",
            "secondary_defender_mode": mode,
        })
        assert req.defender_mode == mode
        assert req.secondary_defender_mode == mode

    pb_dict = _load_act12_playbook()
    pb_dict["defender_matchups"] = [
        {
            "defender_id": "upamecano",
            "target_role": "shooter",
            "mode": "block",
            "target_actor": "p2",
            "target_action_index": 3,
            "trigger_phase": "impact",
        },
        {
            "defender_id": "tah",
            "target_role": "passer",
            "mode": "slide_tackle_miss",
            "target_actor": "p1",
            "target_action_index": 2,
            "trigger_phase": "mid",
        },
    ]
    pb_obj = OpenPlayPlaybook.model_validate(pb_dict)
    dumped = pb_obj.model_dump(mode="json")
    assert len(dumped["defender_matchups"]) == 2
    assert dumped["defender_matchups"][0]["target_actor"] == "p2"
    assert dumped["defender_matchups"][0]["target_action_index"] == 3
    assert dumped["defender_matchups"][1]["mode"] == "slide_tackle_miss"


def test_ui_wires_auto_promotion_anchor_controls_and_index_remapping():
    """api/index.html + static JS wire roster auto-promotion, new modes, anchor selects, and target_action_index remapping."""
    html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")
    prefill_js = (ROOT / "api" / "static" / "sportmonks_prefill.js").read_text(encoding="utf-8")
    watcher_js = (ROOT / "api" / "static" / "live_watcher_ui.js").read_text(encoding="utf-8")

    for tok in (
        "populateMatchupDefenderSelects",
        "refreshMatchupAnchorSelects",
        "remapTrackActionReferences",
        "drawDefenderMatchupAnchors",
        "f_matchup_mode_hint",
        "Mitten im Spielzug = Foul-Abbruch; am letzten Pass/Schuss = Vorteil.",
        "f_matchup_target_actor",
        "f_matchup_target_action_index",
        "f_matchup_trigger_phase",
        'value="block"',
        'value="slide_tackle_miss"',
        'value="slide_tackle_foul"',
        "remapTrackActionReferences(trackId, 'remove', actIdx)",
        "remapTrackActionReferences(trackId, 'swap', actIdx, targetIdx)",
    ):
        assert tok in html, f"Missing expected Wave 1 UI token in api/index.html: {tok}"

    assert "populateMatchupDefenderSelects" in prefill_js
    assert "refreshMatchupAnchorSelects" in prefill_js
    for mode_id in ("block", "slide_tackle_miss", "slide_tackle_foul"):
        assert f"'{mode_id}'" in watcher_js, f"Missing mode {mode_id} in live_watcher_ui.js"

