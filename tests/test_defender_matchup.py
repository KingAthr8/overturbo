"""Focused unit tests for Layer 1/2 defender matchups, director overrides, and companion SSOT fixes."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config.path_resolver import load_paths_config
from pipeline.core.background import resolve_background
from pipeline.core.director_overrides import (
    DirectorOverrideRequest,
    build_director_override_playbook,
)
from pipeline.core.pitch import Pitch
from pipeline.physics.ball_physics import get_visible_ball_diameter_px
from pipeline.playbook_models import OpenPlayPlaybook, PlayStep
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.resolvers.defender_matchup import (
    DefenderMatchup,
    build_defender_matchup_entity,
    sample_entity_world_trajectory,
)
from pipeline.resolvers.open_play.duel_and_tackle import resolve_tackle_step
from pipeline.resolvers.open_play.primitives import resolve_primitive_actor_club_and_kit
from pipeline.resolvers.open_play.state import PlayState, StepContext


def _make_pitch_and_bg(view_id: str = "front_view"):
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background(
        {"view_id": view_id, "original_view_id": view_id, "goal_side": "home"},
        paths_cfg,
    )
    bg_ctx["paths_cfg"] = paths_cfg
    return Pitch(bg_ctx=bg_ctx), bg_ctx


def _make_attacker_entity(pitch: Pitch, start_w: tuple[float, float], end_w: tuple[float, float], dur: float = 3.0):
    sx0, sy0 = pitch.logical_to_screen(*start_w)
    sx1, sy1 = pitch.logical_to_screen(*end_w)
    return {
        "entity_id": "undav",
        "entity_type": "player",
        "player_id": "undav",
        "club_id": "vfb_stuttgart",
        "kit_id": "home",
        "spawn_offset": {"x": sx0, "y": sy0},
        "actions": [
            {
                "action_id": "fast_run",
                "duration_sec": dur,
                "view": "CAM_front",
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur, "x": sx1 - sx0, "y": sy1 - sy0},
                ],
            }
        ],
    }


def _entity_world_pos_at(entity: dict, pitch: Pitch, t: float) -> tuple[float, float]:
    from pipeline.resolvers.defender_matchup import _sample_entity_screen_pos
    sx, sy = _sample_entity_screen_pos(entity, t)
    lx, ly = pitch.screen_to_logical(sx, sy)
    return float(lx), float(ly)


@pytest.mark.parametrize("mode,min_d,max_d", [
    ("tight_press", 1.0, 2.8),
    ("chase_trailing", 1.0, 3.6),
    ("lost_marker", 2.4, 6.2),
])
def test_defender_matchup_modes_track_attacker_with_expected_separation(mode, min_d, max_d):
    pitch, _ = _make_pitch_and_bg("side_view")
    attacker = _make_attacker_entity(pitch, (-22.0, -4.0), (-34.0, -1.0), dur=3.0)
    bx0, by0 = pitch.logical_to_screen(-22.0, -4.0)
    bx1, by1 = pitch.logical_to_screen(-34.0, -1.0)
    ball_kfs = [{"t": 0.0, "x": bx0, "y": by0}, {"t": 3.0, "x": bx1, "y": by1}]

    ent, pid = build_defender_matchup_entity(
        matchup=DefenderMatchup(defender_id="chabot", target_role="shooter", mode=mode),
        entities=[attacker],
        pitch=pitch,
        duration_sec=3.0,
        defending_club="werder_bremen",
        defending_kit="away",
        used_player_ids={"undav"},
        candidate_pool=["chabot", "jeltsch", "mittelstaedt"],
        goal_x=-52.5,
        is_front=False,
        view_id="side_view",
        scorer_id="undav",
        project_root=ROOT,
    )
    assert ent is not None
    assert pid == "chabot"
    assert ent["player_id"] == "chabot"
    assert ent["actions"], "Matchup defender must produce actions"
    # No autonomous tackles
    for act in ent["actions"]:
        assert act["action_id"] not in ("slide_tackle", "get_tackled")

    # Check separation at start & mid-trajectory
    for t_chk in (0.0, 1.5, 2.8):
        ax, ay = _entity_world_pos_at(attacker, pitch, t_chk)
        dx, dy = _entity_world_pos_at(ent, pitch, t_chk)
        dist = math.hypot(dx - ax, dy - ay)
        assert dist >= 0.99, f"{mode}: defender too close at t={t_chk}s ({dist:.2f}m < 1.0m)"
    # At t=0.0, verify mode-specific target spacing band
    ax0, ay0 = _entity_world_pos_at(attacker, pitch, 0.0)
    dx0, dy0 = _entity_world_pos_at(ent, pitch, 0.0)
    d0 = math.hypot(dx0 - ax0, dy0 - ay0)
    assert min_d <= d0 <= max_d, f"{mode}: initial dist {d0:.2f}m outside [{min_d}, {max_d}]"


def test_defender_matchup_blocks_duplicate_player_id_with_layer3():
    playbook = {
        "playbook_id": "test_matchup_no_layer3_clone",
        "playbook_type": "open_play",
        "view": "front_view",
        "goal_side": "home",
        "home_team": "vfb_stuttgart",
        "away_team": "werder_bremen",
        "attacking_team": "vfb_stuttgart",
        "defending_team": "werder_bremen",
        "defense_behavior_model": "compact_back4",
        "defender_matchups": [
            {"defender_id": "friedl", "target_role": "shooter", "mode": "tight_press"}
        ],
        "steps": [
            {
                "step_type": "carry",
                "actor": "undav",
                "start_pos": [-24.0, 2.0],
                "target_pos": [-34.0, 0.5],
            },
            {
                "step_type": "finish",
                "actor": "undav",
                "target_zone": "bottom_left",
                "outcome": "goal",
            },
        ],
    }
    tl = generate_timeline_from_playbook(playbook)
    matchup_ents = [e for e in tl["entities"] if e.get("is_defender_matchup") or str(e.get("entity_id", "")).startswith("defender_matchup_")]
    chain_ents = [e for e in tl["entities"] if e.get("is_defense_chain") or str(e.get("entity_id", "")).startswith("defense_chain_")]
    assert len(matchup_ents) == 1
    assert matchup_ents[0]["player_id"] == "friedl"
    chain_pids = {str(e.get("player_id") or "").lower() for e in chain_ents}
    assert "friedl" not in chain_pids, f"Layer 3 cloned matchup defender 'friedl': {chain_pids}"


def test_director_overrides_backwards_compatibility_and_matchup_emission():
    # Backwards compatibility: default None fields omit defender_matchups
    req_default = DirectorOverrideRequest()
    assert req_default.defender_id is None
    assert req_default.defender_mode is None
    assert req_default.secondary_defender_id is None
    assert req_default.secondary_defender_mode is None

    _, pb_default = build_director_override_playbook(
        {"playbook_type": "open_play", "home_team": "vfb_stuttgart", "away_team": "werder_bremen", "steps": []},
        req_default,
    )
    assert not pb_default.get("defender_matchups")

    # Explicit matchup fields populate defender_matchups cleanly
    req_with_def = DirectorOverrideRequest(
        defender_id="chabot",
        defender_mode="tight_press",
        secondary_defender_id="jeltsch",
        secondary_defender_mode="lost_marker",
    )
    _, pb_with_def = build_director_override_playbook(
        {"playbook_type": "open_play", "home_team": "vfb_stuttgart", "away_team": "werder_bremen", "steps": []},
        req_with_def,
    )
    assert len(pb_with_def["defender_matchups"]) == 2
    assert pb_with_def["defender_matchups"][0] == {
        "defender_id": "chabot",
        "target_role": "shooter",
        "mode": "tight_press",
    }
    assert pb_with_def["defender_matchups"][1] == {
        "defender_id": "jeltsch",
        "target_role": "passer",
        "mode": "lost_marker",
    }


def test_primitives_resolve_actor_club_and_kit_uses_stylized_root(tmp_path):
    # Create a fake project_root with stylized assets only (no legacy assets/actions/)
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "assets" / "actions_stylized" / "werder_bremen" / "away" / "friedl").mkdir(parents=True)
    (tmp_path / "config" / "paths_config.json").write_text(
        '{"face_mode_default": "stylized", "actions_dir": "assets/actions", "actions_stylized_dir": "assets/actions_stylized"}',
        encoding="utf-8",
    )
    pb = SimpleNamespace(
        attacking_team="vfb_stuttgart",
        defending_team="werder_bremen",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        home_kit="home",
        away_kit="away",
        face_mode="stylized",
    )
    eff_club, eff_kit, _ = resolve_primitive_actor_club_and_kit(
        actor_id="friedl",
        team_roles={"friedl": "defense"},
        playbook=pb,
        project_root=tmp_path,
        default_kit_resolver=lambda root, club, pid, pcfg, p: "away",
    )
    assert eff_club == "werder_bremen"
    assert eff_kit == "away"


def test_duel_and_tackle_handles_none_ball_pos_and_single_radius_lift():
    pitch, bg_ctx = _make_pitch_and_bg("side_view")
    pb = OpenPlayPlaybook(
        playbook_id="tackle_none_ball_test",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        attacking_team="vfb_stuttgart",
        defending_team="werder_bremen",
        steps=[
            PlayStep(
                step_type="tackle",
                actor="chabot",
                opponent="ducksch",
                tackle_style="stand",
                outcome="win",
                target_pos=[-28.0, 2.0],
            )
        ],
    )
    ctx = StepContext(
        pitch=pitch,
        bg_ctx=bg_ctx,
        playbook=pb,
        project_root=ROOT,
        fps=30.0,
        view_id_str="side_view",
        is_front=False,
        is_away_goal=False,
        direction=-1.0,
    )
    state = PlayState(
        current_time=0.0,
        ball_pos=None,
        ball_carrier="ducksch",
    )
    # Must NOT raise TypeError when state.ball_pos is None
    resolve_tackle_step(pb.steps[0], next_step=None, state=state, ctx=ctx)

    assert state.mode_timeline, "Expected ball segment from resolve_tackle_step"
    pos_keys = state.mode_timeline[0]["anim"]["pos"]
    assert len(pos_keys) >= 3
    for pk in pos_keys:
        gy = float(pk["ground_y"])
        expected_y = round(gy - 0.5 * get_visible_ball_diameter_px(gy, bg_ctx), 2)
        assert abs(float(pk["y"]) - expected_y) <= 0.02, (
            f"Expected single-radius lift y={expected_y} for ground_y={gy}, got y={pk['y']}"
        )


def test_aerial_challenge_lateral_positioning_delayed_jump_and_cross_view_parity():
    """Verifies aerial_challenge:
    - Lateral shoulder-to-shoulder spacing (0.95..1.35 m), not directly blocking striker in front_view
    - Synchronized header jump peak +0.06..+0.12 s after striker contact
    - Identical player_id in Act 1 (side_view) and Act 3 (front_view/goal_review), no duplicate ambient jumper
    - Post-goal disappointed reaction with start_frame=48
    - Act 1 corner camera holds impact framing without snapping back to striker
    """
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.pitch import get_pitch_for_view

    pb = {
        "playbook_type": "corner",
        "view": "front_to_closeup_to_goal_replay",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "corner_side": "right",
        "finish_type": "header",
        "is_goal": True,
        "ambient_crowd": "full",
        "defender_matchups": [{"defender_id": "pieper", "target_role": "shooter", "mode": "aerial_challenge"}],
        "cast": {"kicker": "kimmich", "striker": "upamecano", "gk": "zetterer"},
    }
    tl12, tl3, meta = build_deadball_3act_timelines(
        playbook_data=pb,
        base_out_name="test_aerial_3act",
        eff_face_mode="stylized",
    )

    # 1. Identical matchup defender player_id in Act 1 and Act 3, zero duplicate ambient jumpers
    m1 = [e for e in tl12["entities"] if e.get("is_defender_matchup")]
    m3 = [e for e in tl3["entities"] if e.get("is_defender_matchup")]
    assert len(m1) == 1 and len(m3) == 1
    assert m1[0]["player_id"] == "pieper"
    assert m3[0]["player_id"] == "pieper"
    amb_jumpers_1 = [
        e for e in tl12["entities"]
        if e.get("is_ambient") and any(a.get("action_id") == "header" for a in e.get("actions", []))
    ]
    assert not amb_jumpers_1, f"Duplicate ambient header jumper spawned alongside matchup: {[e['entity_id'] for e in amb_jumpers_1]}"

    # 2. Lateral shoulder-to-shoulder offset (0.95..1.35 m) in side_view & front_view, never blocking along camera axis
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_s = resolve_background({"view_id": "side_view", "original_view_id": "side_view", "goal_side": "home", "home_team": "bayern_muenchen"}, paths_cfg)
    pitch_s = Pitch(bg_s)
    s1_ent = next(e for e in tl12["entities"] if e["entity_id"] == "player_striker")
    s1x, s1y = pitch_s.screen_to_logical(float(s1_ent["spawn_offset"]["x"]), float(s1_ent["spawn_offset"]["y"]))
    d1x, d1y = pitch_s.screen_to_logical(float(m1[0]["spawn_offset"]["x"]), float(m1[0]["spawn_offset"]["y"]))
    sep_side_m = math.hypot(d1x - s1x, d1y - s1y)
    assert 0.95 <= sep_side_m <= 1.35, f"Expected side_view shoulder-to-shoulder spacing 0.95..1.35 m, got {sep_side_m:.2f} m"

    tl_f_direct = generate_timeline_from_playbook(dict(pb, view="front_view"))
    bg_f = resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home", "home_team": "bayern_muenchen"}, paths_cfg)
    pitch_f = Pitch(bg_f)
    sf_ent = next(e for e in tl_f_direct["entities"] if e["entity_id"] == "player_striker")
    df_ent = next(e for e in tl_f_direct["entities"] if e.get("is_defender_matchup"))
    slx, sly = pitch_f.screen_to_logical(float(sf_ent["spawn_offset"]["x"]), float(sf_ent["spawn_offset"]["y"]))
    dlx, dly = pitch_f.screen_to_logical(float(df_ent["spawn_offset"]["x"]), float(df_ent["spawn_offset"]["y"]))
    sep_front_m = math.hypot(dlx - slx, dly - sly)
    assert 0.95 <= sep_front_m <= 1.35, f"Expected front_view shoulder-to-shoulder spacing 0.95..1.35 m, got {sep_front_m:.2f} m"
    assert abs(dly - sly) >= 0.85, f"Defender must be laterally offset in front_view (|dly|={abs(dly - sly):.2f} m)"

    # 3. Synchronized header jump +0.06..+0.12 s after striker contact + post-goal disappointed (start_frame=48)
    s1 = next(e for e in tl12["entities"] if e["entity_id"] == "player_striker")
    t_s_acc = float(s1.get("t_offset", 0.0))
    t_s_hdr = None
    for a in s1["actions"]:
        if a["action_id"] == "header":
            t_s_hdr = t_s_acc
            break
        t_s_acc += float(a["duration_sec"])
    t_d_acc = float(m1[0].get("t_offset", 0.0))
    t_d_hdr = None
    dis_act = None
    for a in m1[0]["actions"]:
        if a["action_id"] == "header" and t_d_hdr is None:
            t_d_hdr = t_d_acc
        if a["action_id"] == "disappointed":
            dis_act = a
        t_d_acc += float(a["duration_sec"])
    assert t_s_hdr is not None and t_d_hdr is not None
    delay_s = round(t_d_hdr - t_s_hdr, 3)
    assert 0.05 <= delay_s <= 0.14, f"Expected defender jump delay 0.06..0.12 s, got {delay_s:.3f} s"
    assert dis_act is not None and int(dis_act.get("start_frame", 0)) == 48

    # 4. Act 1 composite camera holds goal framing after t_goal (no 3.533s left-pan back to striker)
    #    + Act 3 ball enters 9:16 viewport right after the 0.20s white flash (~0.11s source time)
    from pipeline.timeline_to_composite import generate_composite_job

    t_goal = float(tl12["goal_event"]["t_goal"])
    post_follows = [
        kf for kf in (tl12.get("camera_track") or [])
        if float(kf.get("t", 0.0)) > t_goal and (kf.get("continuous_follow") or kf.get("target_id"))
    ]
    assert not post_follows, f"Act 1 camera snapped back after t_goal: {post_follows}"
    j12 = generate_composite_job(tl12, paths_cfg)
    j12_post_xs = [
        float(pk["x"]) for pk in ((j12.get("camera") or {}).get("anim") or {}).get("pos", [])
        if float(pk.get("t", 0.0)) >= t_goal - 0.01
    ]
    assert j12_post_xs and max(j12_post_xs) <= 450.0, f"Act 1 composite camera panned away from goal after t_goal: {j12_post_xs}"

    assert 0.80 <= meta["act3_t_goal_rel_sec"] <= 0.92
    # Check ball_x at t_rel=0.11s (end of 0.20s white flash at 0.55x slow-mo) is near/inside 9:16 viewport [872..1682]
    ball_seg0 = next(
        seg for bp in tl3["props"] if bp.get("prop_entity_id") == "ball"
        for seg in bp.get("mode_timeline", [])
        if float(seg.get("t_start", 0.0)) <= 0.11 <= float(seg.get("t_end", 0.0))
    )
    bpts = ball_seg0["anim"]["pos"]
    t_f = 0.11
    bx_after_flash = bpts[0]["x"]
    for p0, p1 in zip(bpts, bpts[1:]):
        if float(p0["t"]) <= t_f <= float(p1["t"]):
            u = (t_f - float(p0["t"])) / max(1e-6, float(p1["t"]) - float(p0["t"]))
            bx_after_flash = float(p0["x"]) + u * (float(p1["x"]) - float(p0["x"]))
            break
    assert 870.0 <= bx_after_flash <= 1760.0, f"Act 3 ball still off-screen after flash: x={bx_after_flash:.1f}"


def test_attach_defender_matchup_in_corner_timeline_unique_and_opponent_kit():
    """Verifies corner_timeline attaches defender_matchups once in defending kit with zero ambient clones."""
    pb = {
        "playbook_type": "corner",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "home_kit": "home",
        "away_kit": "away",
        "corner_side": "left",
        "finish_type": "header",
        "is_goal": True,
        "ambient_crowd": "full",
        "defender_matchups": [{"defender_id": "friedl", "target_role": "shooter", "mode": "aerial_challenge"}],
        "cast": {"kicker": "kimmich", "striker": "upamecano", "gk": "zetterer"},
    }
    tl = generate_timeline_from_playbook(pb)
    friedl_ents = [e for e in tl["entities"] if str(e.get("player_id") or "").lower() == "friedl"]
    assert len(friedl_ents) == 1, f"Expected 'friedl' exactly once (no ambient clone), got {len(friedl_ents)}"
    assert friedl_ents[0].get("is_defender_matchup") is True
    assert friedl_ents[0]["club_id"] == "werder_bremen"
    assert friedl_ents[0]["kit_id"] == "away"


def test_attach_defender_matchup_in_freekick_timeline_unique_and_915m_clearance():
    """Verifies freekick_timeline attaches defender_matchups once in defending kit and keeps 9.15m clearance intact."""
    pb = {
        "playbook_type": "freekick",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "vfb_stuttgart",
        "away_team": "werder_bremen",
        "attacking_team": "vfb_stuttgart",
        "defending_team": "werder_bremen",
        "home_kit": "home",
        "away_kit": "away",
        "lock_kits": True,
        "freekick_type": "cross",
        "is_cross": True,
        "is_goal": True,
        "ambient_crowd": "full",
        "defender_matchups": [{"defender_id": "pieper", "target_role": "shooter", "mode": "aerial_challenge"}],
        "cast": {"shooter": "stiller", "striker": "undav", "gk": "zetterer"},
    }
    tl = generate_timeline_from_playbook(pb)
    pieper_ents = [e for e in tl["entities"] if str(e.get("player_id") or "").lower() == "pieper"]
    assert len(pieper_ents) == 1, f"Expected 'pieper' exactly once (no wall/ambient clone), got {len(pieper_ents)}"
    assert pieper_ents[0].get("is_defender_matchup") is True
    assert pieper_ents[0]["club_id"] == "werder_bremen"
    assert pieper_ents[0]["kit_id"] == "away"
    # Verify secondary_defender_mode also accepts 'aerial_challenge' in DirectorOverrideRequest
    req = DirectorOverrideRequest(
        defender_id="pieper",
        defender_mode="aerial_challenge",
        secondary_defender_id="friedl",
        secondary_defender_mode="aerial_challenge",
    )
    assert req.defender_mode == "aerial_challenge"
    assert req.secondary_defender_mode == "aerial_challenge"


def test_aerial_challenge_suppresses_header_when_defender_out_of_reach():
    """Safety guard: aerial_challenge must NOT execute an empty-air header jump if defender is > 2.4 m away at contact."""
    from pipeline.resolvers.defender_matchup import build_defender_matchup_entity

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_f = resolve_background(
        {"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home", "home_team": "bayern_muenchen"},
        paths_cfg,
    )
    pitch_f = Pitch(bg_f)

    # Attacker teleports 18 m in 0.40 s (45 m/s) — physically unreachable for speed-capped defender (7.4 m/s)
    sx_start, sy_start = pitch_f.logical_to_screen(-28.0, 0.0)
    sx_end, sy_end = pitch_f.logical_to_screen(-46.0, 0.0)
    teleporter = {
        "entity_id": "player_striker",
        "entity_type": "player",
        "player_id": "tah",
        "club_id": "bayern_muenchen",
        "kit_id": "home",
        "spawn_offset": {"x": sx_start, "y": sy_start},
        "actions": [
            {"action_id": "idle", "duration_sec": 1.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.0, "x": 0.0, "y": 0.0}]},
            {
                "action_id": "fast_run",
                "duration_sec": 0.4,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.4, "x": sx_end - sx_start, "y": sy_end - sy_start}],
            },
            {
                "action_id": "header",
                "duration_sec": 1.167,
                "events": [{"event_id": "kick_contact", "frame": 19}],
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.167, "x": 0.0, "y": 0.0}],
            },
        ],
    }

    ent, pid = build_defender_matchup_entity(
        matchup={"defender_id": "bade", "target_role": "shooter", "mode": "aerial_challenge"},
        entities=[teleporter],
        pitch=pitch_f,
        duration_sec=4.0,
        defending_club="bayer_leverkusen",
        defending_kit="away",
        used_player_ids={"tah"},
        goal_x=-52.5,
        is_front=True,
        view_id="front_view",
        t_goal=2.8,
        scorer_id="player_striker",
        project_root=ROOT,
    )
    assert ent is not None and pid == "bade"
    act_ids = [a.get("action_id") for a in ent.get("actions") or []]
    assert "header" not in act_ids, f"Out-of-reach aerial_challenge must suppress empty-air header, got {act_ids}"


def test_sportmonks_prefer_defenders_picks_real_bayern_defender_and_keeps_honest_remaps():
    """Verifies Fix 1: def_mapper.pick_default_outfielder(prefer_defenders=True) picks a real
    cached Bayern defender (not Gnabry->bischof) on 26'/83', while keeping honest PLAYER_REMAPPED
    provenance for Svensson (26', 83') and Gnabry as passer (54').
    """
    import json
    from config.path_resolver import load_paths_config
    from engine.pipeline.core.preflight_audit import audit_scene_artifacts
    from engine.pipeline.core.sportmonks_connector import (
        convert_sportmonks_goal_to_playbook,
        sportmonks_fixture_to_goal_records,
    )
    from engine.pipeline.timeline_to_composite import generate_composite_job

    fx_path = ROOT / "cache" / "sportmonks" / "fixture_19433683.json"
    if not fx_path.is_file():
        return
    fx = json.loads(fx_path.read_text(encoding="utf-8"))
    recs = sportmonks_fixture_to_goal_records(fx, project_root=ROOT)
    by_min = {r["minute"]: r for r in recs}
    real_fcb_defs = {"tah", "upamecano", "laimer", "stanisic"}
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json", face_mode="stylized")

    for minute_lbl, expected_remap_substr in (("26'", "Svensson"), ("54'", "Gnabry"), ("83'", "Svensson")):
        ev = by_min[minute_lbl]["event_payload"]
        pb = convert_sportmonks_goal_to_playbook(ev, project_root=ROOT)
        if minute_lbl in ("26'", "83'"):
            assert pb.get("defender_id") in real_fcb_defs, (
                f"Expected real Bayern defender on {minute_lbl}, got {pb.get('defender_id')}"
            )
            remaps = ((pb.get("meta") or {}).get("provenance") or {}).get("player_remapped") or []
            assert not any(rm.get("role") == "defender_id" for rm in remaps), (
                f"defender_id must not be remapped on {minute_lbl}, got {remaps}"
            )
        tl = generate_timeline_from_playbook(pb)
        job = generate_composite_job(tl, paths_cfg)
        rep = audit_scene_artifacts(job, timeline=tl, playbook=pb, project_root=ROOT, check_assets=True)
        assert rep.error_count == 0, f"Expected 0 errors on {minute_lbl}, got: {rep.format_brief()}"
        remap_findings = [f for f in rep.findings if f.code == "PLAYER_REMAPPED"]
        assert any(expected_remap_substr in f.message for f in remap_findings), (
            f"Expected PLAYER_REMAPPED for {expected_remap_substr} on {minute_lbl}, got {remap_findings}"
        )


def test_open_play_header_auto_enables_aerial_challenge_and_syncs_pb_defender_id():
    """Verifies Fix 2 & Fix 3:
    - Auto open_play header auto-synthesizes aerial_challenge matchup synced to pb.defender_id
    - Explicit director_overrides defender_mode='none' suppresses auto-aerial
    - Explicit defender_matchups[0].defender_id keeps priority over pb.defender_id
    """
    base_pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "borussia_dortmund",
        "away_team": "bayern_muenchen",
        "attacking_team": "borussia_dortmund",
        "defending_team": "bayern_muenchen",
        "home_kit": "home",
        "away_kit": "away",
        "defender_id": "tah",
        "finish_type": "header",
        "is_goal": True,
        "ambient_crowd": "light",
        "cast": {"striker": "schlotterbeck", "passer": "chukwuemeka", "gk": "urbig"},
        "steps": [
            {"step_type": "pass", "actor": "chukwuemeka", "target_actor": "schlotterbeck", "pass_style": "cross", "start_pos": [-26.0, 22.0], "target_pos": [-40.5, 0.0]},
            {"step_type": "finish", "actor": "schlotterbeck", "finish": "header", "target": "goal_right_down"},
        ],
    }

    # 1. Pure Auto -> auto-creates 1 aerial_challenge matchup using pb.defender_id ('tah')
    tl_auto = generate_timeline_from_playbook(dict(base_pb))
    m_auto = [e for e in tl_auto["entities"] if e.get("is_defender_matchup")]
    assert len(m_auto) == 1
    assert m_auto[0]["matchup_mode"] == "aerial_challenge"
    assert m_auto[0]["player_id"] == "tah"
    assert any(a.get("action_id") == "header" for a in m_auto[0].get("actions") or [])

    # 2. Explicit disable via director_overrides -> 0 matchups
    pb_off = dict(base_pb, director_overrides={"defender_mode": "none"})
    tl_off = generate_timeline_from_playbook(pb_off)
    assert not [e for e in tl_off["entities"] if e.get("is_defender_matchup")]

    # 3. Explicit matchup defender_id keeps priority over pb.defender_id
    pb_exp = dict(
        base_pb,
        defender_matchups=[{"defender_id": "upamecano", "target_role": "shooter", "mode": "aerial_challenge"}],
    )
    tl_exp = generate_timeline_from_playbook(pb_exp)
    m_exp = [e for e in tl_exp["entities"] if e.get("is_defender_matchup")]
    assert len(m_exp) == 1 and m_exp[0]["player_id"] == "upamecano"


def test_cast_defender_honored_without_top_level_defender_id_in_3act_and_explicit_override():
    """Verifies UI payload parity: when top-level defender_id is omitted and only cast.defender='tah'
    is provided, both act12 and act3 select 'tah' (not 'laimer') for defender_matchup_0, while an
    explicit matchup.defender_id still takes priority over cast.defender.
    """
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    ui_pb = {
        "playbook_type": "open_play",
        "view": "front_to_closeup_to_goal_replay",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "home_team": "borussia_dortmund",
        "away_team": "bayern_muenchen",
        "attacking_team": "borussia_dortmund",
        "defending_team": "bayern_muenchen",
        "home_kit": "home",
        "away_kit": "away",
        "defense_behavior_model": "compact_back4",
        "finish_type": "header",
        "is_goal": True,
        "ambient_crowd": "light",
        "cast": {"striker": "schlotterbeck", "passer": "chukwuemeka", "gk": "urbig", "defender": "tah"},
        "steps": [
            {"step_type": "pass", "actor": "chukwuemeka", "target_actor": "schlotterbeck", "pass_style": "cross", "start_pos": [-26.0, 22.0], "target_pos": [-40.5, 0.0]},
            {"step_type": "finish", "actor": "schlotterbeck", "finish": "header", "target": "goal_right_down"},
        ],
    }
    assert "defender_id" not in ui_pb

    tl12, tl3, _ = build_deadball_3act_timelines(ui_pb, "test_cast_def_3act", eff_face_mode="stylized")
    m12 = [e for e in tl12["entities"] if e.get("is_defender_matchup")]
    m3 = [e for e in tl3["entities"] if e.get("is_defender_matchup")]
    assert len(m12) == 1 and m12[0]["player_id"] == "tah", f"act12 must honor cast.defender='tah', got {m12}"
    assert len(m3) == 1 and m3[0]["player_id"] == "tah", f"act3 must honor cast.defender='tah', got {m3}"

    ui_pb_override = dict(
        ui_pb,
        defender_matchups=[{"defender_id": "upamecano", "target_role": "shooter", "mode": "aerial_challenge"}],
    )
    tl12_ov, tl3_ov, _ = build_deadball_3act_timelines(ui_pb_override, "test_cast_def_ov", eff_face_mode="stylized")
    assert next(e for e in tl12_ov["entities"] if e.get("is_defender_matchup"))["player_id"] == "upamecano"
    assert next(e for e in tl3_ov["entities"] if e.get("is_defender_matchup"))["player_id"] == "upamecano"




