import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from pipeline.core.goal_review_replay import build_deadball_3act_timelines
from pipeline.core.pitch import transform_playbook_between_views
from pipeline.playbook_to_timeline import generate_timeline_from_playbook


def _base_corner_pb(**overrides) -> dict:
    pb = {
        "playbook_type": "corner",
        "out_name": "test_corner_relay",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "face_mode": "stylized",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "corner_side": "left",
        "delivery_type": "cross",
        "corner_anchor_target": {"x": -46.2, "y": 4.0},
        "finish_type": "header",
        "target": "goal_right_corner",
        "is_goal": True,
        "gk_behavior": "block",
        "defense_behavior_model": "corner_box_defense",
        "ambient_crowd": "light",
        "commentary_enabled": False,
        "audio_enabled": False,
        "cast": {"kicker": "kimmich", "striker": "upamecano", "gk": "hein"},
    }
    pb.update(overrides)
    return pb


def test_corner_without_relay_remains_unchanged():
    """1. relay=None must NOT spawn player_relay and keeps normal 2 ball flight segments (cross + finish)."""
    tl = generate_timeline_from_playbook(_base_corner_pb())
    eids = [e.get("entity_id") for e in tl["entities"]]
    assert "player_relay" not in eids

    ball_prop = next(p for p in tl["props"] if "ball" in str(p.get("prop_entity_id", "")).lower())
    flights = [m for m in ball_prop["mode_timeline"] if "flight" in str(m.get("prop_mode_id", ""))]
    assert len(flights) == 2, f"Expected 2 flight segments (cross + finish), got {len(flights)}"


def test_corner_relay_header_to_header_and_volley_3act_kit_and_gk_timing():
    """2. relay (header->header and header->volley): player_relay, kit parity on away, logical pos transform, 3 flights, GK >= t_header, Act-3 covers both contacts."""
    # Check logical relay.pos survives front_view <-> goal_review transform without pixel corruption
    pb_raw = _base_corner_pb(
        view="side_view",
        relay={"actor": "kane", "action": "header", "pos": {"x": -46.5, "y": -4.2}, "zenith_m": 0.85},
    )
    pb_gr = transform_playbook_between_views(pb_raw, "goal_review", "home")
    assert pb_gr["relay"]["pos"] == {"x": -46.5, "y": -4.2}
    pb_away = transform_playbook_between_views(pb_raw, "side_view", "away")
    assert pb_away["relay"]["pos"] == {"x": 46.5, "y": 4.2}

    for finish_type in ("header", "volley"):
        pb = _base_corner_pb(
            view="front_to_closeup_to_goal_replay",
            finish_type=finish_type,
            relay={"actor": "kane", "action": "header", "pos": {"x": -46.5, "y": -4.2}, "zenith_m": 0.85},
        )
        tl12, tl3, meta = build_deadball_3act_timelines(
            playbook_data=pb,
            base_out_name=f"test_relay_{finish_type}",
            eff_face_mode="stylized",
        )

        # player_relay exists with correct player_id & attacking kit
        relay_e = next((e for e in tl12["entities"] if e.get("entity_id") == "player_relay"), None)
        assert relay_e is not None, "Expected player_relay entity"
        assert relay_e["player_id"] == "kane"
        assert relay_e["kit_id"] == "home"

        # Ball timeline: idle (0..t_kick) + cross (t_kick..t_relay) + relay (t_relay..t_header) + finish + net_rest
        ball_prop = next(p for p in tl12["props"] if "ball" in str(p.get("prop_entity_id", "")).lower())
        modes = ball_prop["mode_timeline"]
        assert len(modes) >= 5, f"Expected idle + cross + relay + finish + net_rest modes, got {len(modes)}"
        t_relay = float((tl12.get("world_positions") or {}).get("t_relay_contact") or 0.0)
        t_goal = float((tl12.get("goal_event") or {}).get("t_goal") or 0.0)
        t_header = float(modes[2]["t_end"])
        assert 0.5 < t_relay < t_header < t_goal, (
            f"Expected monotonic 0.5 < t_relay({t_relay}) < t_header({t_header}) < t_goal({t_goal})"
        )

        # Mid-air contact height at 1st post (t_relay): ball must NOT drop to grass between 1st & 2nd post!
        relay_pos = (modes[2].get("anim") or {}).get("pos") or []
        assert relay_pos
        start_alt_px = float(relay_pos[0].get("ground_y", 0.0)) - float(relay_pos[0].get("y", 0.0))
        assert start_alt_px >= 30.0, f"Relay start altitude too low ({start_alt_px:.1f} px — ball dropped to grass!)"

        # GK dive must anchor to 2nd contact (t_header), NOT 1st contact (t_relay)!
        gk = next(e for e in tl12["entities"] if e.get("entity_id") == "player_gk")
        t_gk = 0.0
        t_gk_jump = None
        for a in gk["actions"]:
            if str(a.get("action_id", "")).startswith("gk_jump"):
                t_gk_jump = t_gk
                break
            t_gk += float(a.get("duration_sec", 0.0))
        assert t_gk_jump is not None
        assert t_gk_jump >= t_header - 0.10, (
            f"GK jumped at 1st post ({t_gk_jump:.3f}s) instead of waiting for 2nd contact ({t_header:.3f}s)!"
        )

        # Act-3 replay trim includes BOTH contacts (t_trim_start <= t_relay)
        assert float(meta["act3_trim_start_sec"]) <= t_relay + 0.02, (
            f"Act-3 trim ({meta['act3_trim_start_sec']}) missed 1st post relay contact ({t_relay})!"
        )

    # Away attacking team kit parity on player_relay
    pb_away_team = _base_corner_pb(
        goal_side="away",
        is_away_goal=True,
        home_team="vfb_stuttgart",
        away_team="borussia_dortmund",
        attacking_team="borussia_dortmund",
        defending_team="vfb_stuttgart",
        home_kit="home",
        away_kit="away",
        cast={"kicker": "bellingham", "striker": "beier", "gk": "nuebel"},
        relay={"actor": "guirassy", "action": "header"},
    )
    tl_aw = generate_timeline_from_playbook(pb_away_team)
    r_aw = next(e for e in tl_aw["entities"] if e.get("entity_id") == "player_relay")
    assert r_aw["club_id"] == "borussia_dortmund"
    assert r_aw["kit_id"] == "away"


def test_defender_matchup_target_role_relay_attaches_to_player_relay():
    """3. defender_matchup with target_role='relay' docks cleanly onto player_relay (1st post)."""
    pb = _base_corner_pb(
        relay={"actor": "kane", "action": "header", "pos": {"x": -46.5, "y": -4.2}},
        defender_matchups=[
            {"defender_id": "friedl", "target_role": "relay", "mode": "aerial_challenge"},
            {"defender_id": "pieper", "target_role": "striker", "mode": "aerial_challenge"},
        ],
    )
    tl = generate_timeline_from_playbook(pb)
    relay_e = next(e for e in tl["entities"] if e.get("entity_id") == "player_relay")
    dm_friedl = next(e for e in tl["entities"] if e.get("player_id") == "friedl" and e.get("is_defender_matchup"))
    dm_pieper = next(e for e in tl["entities"] if e.get("player_id") == "pieper" and e.get("is_defender_matchup"))
    striker_e = next(e for e in tl["entities"] if e.get("entity_id") == "player_striker")

    # friedl must be closer to player_relay than to player_striker
    d_fr_rel = math.hypot(
        float(dm_friedl["spawn_offset"]["x"]) - float(relay_e["spawn_offset"]["x"]),
        float(dm_friedl["spawn_offset"]["y"]) - float(relay_e["spawn_offset"]["y"]),
    )
    d_fr_str = math.hypot(
        float(dm_friedl["spawn_offset"]["x"]) - float(striker_e["spawn_offset"]["x"]),
        float(dm_friedl["spawn_offset"]["y"]) - float(striker_e["spawn_offset"]["y"]),
    )
    assert d_fr_rel < d_fr_str, f"friedl (target_role='relay') should mark player_relay, not striker ({d_fr_rel:.1f} vs {d_fr_str:.1f})"
    assert dm_pieper["player_id"] == "pieper"


def test_corner_relay_auto_near_post_both_sides_and_act3_framing_and_jumps():
    """Verifies:
    - Auto-default relay.pos is ALWAYS on the near-post side (closer to kicker than far-post striker) for both corner_side='left' and 'right'
    - Act-3 9:16 replay camera keeps player_relay unclipped (>= 140 px from viewport edge)
    - Both defender_matchup_* entities are actively in their 'header' segment at their respective contact times in Act 3.
    """
    from pipeline.core.pitch import Pitch

    for c_side, far_y in (("left", -4.0), ("right", 4.0)):
        pb = _base_corner_pb(
            corner_side=c_side,
            corner_anchor_target={"x": -46.2, "y": far_y},
            relay={"actor": "kane", "action": "header"},  # pos=None -> Auto-Default 1st post!
        )
        tl = generate_timeline_from_playbook(pb)
        p_s = Pitch({"view_id": "side_view", "goal_side": "home", "canvas": {"w": 2560, "h": 1440}, "anchors": {}})
        k_e = next(e for e in tl["entities"] if e.get("entity_id") == "player_kicker")
        r_e = next(e for e in tl["entities"] if e.get("entity_id") == "player_relay")
        s_e = next(e for e in tl["entities"] if e.get("entity_id") == "player_striker")
        _, ky = p_s.screen_to_logical(float(k_e["spawn_offset"]["x"]), float(k_e["spawn_offset"]["y"]))
        _, ry = p_s.screen_to_logical(float(r_e["spawn_offset"]["x"]), float(r_e["spawn_offset"]["y"]))
        _, sy = p_s.screen_to_logical(float(s_e["spawn_offset"]["x"]), float(s_e["spawn_offset"]["y"]))
        assert abs(ry - ky) < abs(sy - ky), (
            f"corner_side={c_side}: auto relay (ly={ry:.2f}) must be closer to kicker (ly={ky:.2f}) than far-post striker (ly={sy:.2f})"
        )

    # Full 3-act check: left corner -> near post (+4.2) -> far post (-4.0), both matchups jumping in Act 3, player_relay unclipped
    pb3 = _base_corner_pb(
        view="front_to_closeup_to_goal_replay",
        corner_side="left",
        corner_anchor_target={"x": -46.2, "y": -4.0},
        relay={"actor": "kane", "action": "header", "pos": {"x": -46.5, "y": 4.2}, "zenith_m": 0.85},
        defender_matchups=[
            {"defender_id": "friedl", "target_role": "relay", "mode": "aerial_challenge"},
            {"defender_id": "pieper", "target_role": "striker", "mode": "aerial_challenge"},
        ],
    )
    _tl12, tl3, meta = build_deadball_3act_timelines(pb3, base_out_name="test_relay_framing", eff_face_mode="stylized")
    r3 = next(e for e in tl3["entities"] if e.get("entity_id") == "player_relay")
    cam0 = (tl3.get("camera_track") or [])[0]
    half_w = 405.0 / float(cam0.get("zoom", 1.0))
    rx3 = float(r3["spawn_offset"]["x"])
    margin = half_w - abs(rx3 - float(cam0["x"]))
    assert margin >= 140.0, f"player_relay clipped in Act 3 9:16 viewport: rx={rx3:.1f}, cam_x={cam0['x']:.1f}, margin={margin:.1f}px"

    # Both defender matchups actively in 'header' at their respective contact times in Act 3
    t_rel_3 = float((tl3.get("world_positions") or {}).get("t_relay_contact") or 1.825) - float(meta["act3_trim_start_sec"])
    t_hdr_3 = float((tl3.get("goal_event") or {}).get("t_shot") or 1.0)
    for pid, t_q in (("friedl", t_rel_3), ("pieper", t_hdr_3)):
        dm = next(e for e in tl3["entities"] if e.get("player_id") == pid and e.get("is_defender_matchup"))
        t_acc = float(dm.get("t_offset", 0.0) or 0.0)
        active_act = None
        for a in dm.get("actions") or []:
            d = float(a.get("duration_sec", 0.0) or 0.0)
            if t_acc - 0.05 <= t_q <= t_acc + d + 0.05:
                active_act = a.get("action_id")
                break
            t_acc += d
        assert active_act == "header", f"Act 3: {pid} expected 'header' at t={t_q:.3f}s, got {active_act}"
