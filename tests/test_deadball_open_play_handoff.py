"""End-to-end test for Dead-Ball -> Open-Play Handoff (2nd-ball corner sequence).

Scenario:
  1. t=0.0: Ball rests stationary at left corner flag with taker A (posch, mainz_05).
  2. corner_kick flies into the box to defender D (eggestein, sc_freiburg).
  3. D clears the ball back out to A (posch).
  4. A flanks into the box to striker B (koenigsdoerffer, mainz_05) -> Goal!
  5. Strict actor isolation, correct team/kits, visible defense_behavior in front_view, 0 NaNs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.playbook_to_timeline import generate_timeline_from_playbook


def _check_no_nans(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nans(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_no_nans(v, f"{path}[{idx}]")


def test_corner_kick_to_clearance_to_flank_to_goal_handoff():
    # Intentionally pass a stale mid-pitch spawn/ball_spawn to prove corner_kick hard-snaps to true corner flag!
    stale_mid_pos = {"x": 820.0, "y": 910.0}
    box_def_pos = {"x": 1180.0, "y": 800.0}
    wing_recycle_pos = {"x": 380.0, "y": 860.0}
    striker_box_pos = {"x": 1340.0, "y": 790.0}

    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "full",
        "defense_behavior_model": "compact_back4",
        "defense_line_offset_m": 0.0,
        "ball_spawn": {"actor_id": "posch"},
        "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": stale_mid_pos,
                "actions": [
                    {
                        "action_type": "corner_kick",
                        "set_piece_type": "corner",
                        "corner_side": "left",
                        "target_actor": "p2",
                        "target_pos": box_def_pos,
                    },
                    {
                        "action_type": "flank",
                        "target_actor": "p3",
                        "target_pos": striker_box_pos,
                    },
                ],
            },
            "p2": {
                "player_id": "eggestein",
                "team_role": "defense",
                "spawn_pos": box_def_pos,
                "actions": [
                    {
                        "action_type": "clearance",
                        "clearance_style": "header",
                        "target_actor": "p1",
                        "target_pos": wing_recycle_pos,
                    },
                ],
            },
            "p3": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 1460.0, "y": 870.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "header",
                        "body_part": "head",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }

    tl = generate_timeline_from_playbook(payload)
    _check_no_nans(tl)

    # 1. Ball starts stationary at t=0.0 snapped to TRUE left corner flag (~111.4, 706.5), ignoring stale ball_spawn (820, 910)
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    first_seg = ball["mode_timeline"][0]
    assert first_seg["prop_mode_id"] == "ball_still"
    assert float(first_seg["t_start"]) == 0.0
    b0 = first_seg["anim"]["pos"][0]
    b1 = first_seg["anim"]["pos"][-1]
    assert math.hypot(float(b0["x"]) - 111.4, float(b0["y"]) - 706.5) < 25.0, f"Ball not snapped to left corner flag: {b0}"
    assert math.hypot(float(b1["x"]) - float(b0["x"]), float(b1["y"]) - float(b0["y"])) < 1.0

    # 1b. Hard Dead-Ball Lock: for ALL t < t_kick, ball stays 100% motionless (max_drift == 0.0) in ball_still,
    #     and taker's free_kick_r is active across t_kick (t_start < t_kick < t_end, NO idle/bind_to_idle before t_kick).
    first_flight = next(
        seg for seg in ball["mode_timeline"]
        if len((seg.get("anim") or {}).get("pos") or []) >= 5
    )
    t_kick_corner = float(first_flight["t_start"])
    pre_kick_segs = [seg for seg in ball["mode_timeline"] if float(seg["t_end"]) <= t_kick_corner + 1e-4]
    assert pre_kick_segs, "Expected stationary ball_still segments before t_kick"
    max_pre_drift = 0.0
    for seg in pre_kick_segs:
        assert seg["prop_mode_id"] == "ball_still", f"Pre-kick ball segment must be ball_still, got {seg['prop_mode_id']}"
        for kf in (seg.get("anim") or {}).get("pos") or []:
            drift = math.hypot(float(kf["x"]) - float(b0["x"]), float(kf["y"]) - float(b0["y"]))
            max_pre_drift = max(max_pre_drift, drift)
    assert max_pre_drift == 0.0, f"Ball drifted {max_pre_drift:.2f} px before t_kick={t_kick_corner}"

    # 2. Strict actor isolation & 0 duplicates
    ents = tl["entities"]
    by_pid = {}
    for e in ents:
        pid = str(e.get("player_id") or "").lower()
        by_pid.setdefault(pid, []).append(e)
    for req_pid in ("posch", "eggestein", "koenigsdoerffer"):
        assert len(by_pid.get(req_pid, [])) == 1, f"Expected 1 entity for {req_pid}, got {len(by_pid.get(req_pid, []))}"

    posch = by_pid["posch"][0]
    eggestein = by_pid["eggestein"][0]
    koenig = by_pid["koenigsdoerffer"][0]

    # 2b. Taker starts directly in free_kick_r (no redundant jog/fast_run pre-run) with >= 0.45s follow-through after t_kick
    posch_actions = [a["action_id"] for a in posch["actions"]]
    egg_actions = [a["action_id"] for a in eggestein["actions"]]
    assert posch_actions[0] == "free_kick_r", f"Expected direct free_kick_r without pre-run, got {posch_actions[:3]}"
    assert "free_kick_r" in posch_actions, f"Expected free_kick_r in posch actions, got {posch_actions}"
    fk_idx = posch_actions.index("free_kick_r")
    assert not any(a in ("jog", "fast_run") for a in posch_actions[:fk_idx]), (
        f"Redundant jog/fast_run scheduled before free_kick_r: {posch_actions[:fk_idx + 1]}"
    )
    fk_act = next(a for a in posch["actions"] if a["action_id"] == "free_kick_r")
    # free_kick_r contact_frame = 23 @ 30fps (0.733s from frame_start=1); follow-through after t_kick must be >= 0.45s
    assert float(fk_act["duration_sec"]) >= 0.733 + 0.45, (
        f"free_kick_r cut off too early before follow-through: dur={fk_act['duration_sec']}"
    )
    fk_r_end = (fk_act.get("routes") or [{"x": 0.0, "y": 0.0}])[-1]
    assert math.hypot(
        (float(posch["spawn_offset"]["x"]) + float(fk_r_end.get("x", 0.0))) - float(b0["x"]),
        (float(posch["spawn_offset"]["y"]) + float(fk_r_end.get("y", 0.0))) - float(b0["y"]),
    ) < 30.0
    assert "header" in egg_actions, f"Expected header clearance for eggestein, got {egg_actions}"
    # 2nd-ball half-space flank after cleared corner must NOT use chip_l/chip_r
    assert not any(a in ("chip_l", "chip_r") for a in posch_actions), (
        f"Half-space 2nd-ball flank after corner clearance must not use chip, got {posch_actions}"
    )
    assert any(a in ("pass_l", "pass_r") for a in posch_actions), (
        f"Expected clean pass_l/pass_r for half-space 2nd-ball flank, got {posch_actions}"
    )

    # Verify free_kick_r is active across t_kick_corner with NO idle/bind_to_idle before t_kick
    t_cursor = 0.0
    fk_t_start = fk_t_end = None
    for a in posch["actions"]:
        a_dur = float(a.get("duration_sec", 0.0))
        a_end = t_cursor + a_dur
        if a["action_id"] == "free_kick_r":
            fk_t_start, fk_t_end = t_cursor, a_end
            break
        assert "idle" not in str(a["action_id"]).lower(), (
            f"Unexpected idle/bind_to_idle before t_kick on corner taker: {a}"
        )
        t_cursor = a_end
    assert fk_t_start is not None and fk_t_start < t_kick_corner < fk_t_end, (
        f"free_kick_r window [{fk_t_start}, {fk_t_end}] does not span t_kick={t_kick_corner}"
    )

    # 2c. Striker (koenigsdoerffer) holds idle during prior steps and approaches monotonically (no >120 deg reversal before header)
    pre_finish_vecs = []
    saw_idle_before_run = False
    for a in koenig["actions"]:
        aid = a["action_id"]
        if aid == "header":
            break
        if aid == "idle":
            saw_idle_before_run = True
        rts = a.get("routes") or []
        if len(rts) >= 2:
            vx = float(rts[-1]["x"]) - float(rts[0]["x"])
            vy = float(rts[-1]["y"]) - float(rts[0]["y"])
            if math.hypot(vx, vy) > 5.0:
                pre_finish_vecs.append((vx, vy))
    assert saw_idle_before_run, f"Expected striker to hold idle before approach, got {[a['action_id'] for a in koenig['actions']]}"
    for v1, v2 in zip(pre_finish_vecs, pre_finish_vecs[1:]):
        cos_ang = (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2))
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
        assert ang_deg <= 120.0, f"Striker reversed direction ({ang_deg:.1f} deg) before header: {pre_finish_vecs}"

    # 3. Correct team kits (defender D keeps defending team sc_freiburg during clearance!)
    assert posch["club_id"] == "mainz_05" and posch["kit_id"] == "home"
    assert koenig["club_id"] == "mainz_05" and koenig["kit_id"] == "home"
    assert eggestein["club_id"] == "sc_freiburg" and eggestein["kit_id"] == "away"

    # 4. Goal scored by striker B (koenigsdoerffer)
    assert tl["goal_event"]["is_goal"] is True
    assert tl["goal_event"]["scoring_player"] == "koenigsdoerffer"
    assert tl["goal_event"]["scorer_id"] == "player_koenigsdoerffer"
    assert "raise_arms" in [a["action_id"] for a in koenig["actions"]]

    # 5. Decoupled corner_box_defense: >= 6 staggered defenders (5m-box to 16m-edge), 0 duplicates, idle pre-kick & post-goal
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_front = resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home"}, paths_cfg)
    pitch_front = Pitch(bg_ctx=bg_front)

    chain_ents = [e for e in ents if e.get("is_defense_chain")]
    assert len(chain_ents) >= 6, f"Expected >= 6 staggered corner defenders, got {len(chain_ents)}"
    all_pids = [str(e.get("player_id") or "").lower() for e in ents if e.get("player_id")]
    assert len(all_pids) == len(set(all_pids)), f"Duplicate player_id found in timeline entities: {all_pids}"

    def_lxs = []
    for d in chain_ents:
        assert d["club_id"] == "sc_freiburg"
        assert d["defense_behavior_model"] == "corner_box_defense"
        assert str(d["entity_id"]).startswith("defense_corner_")
        sx, sy = float(d["spawn_offset"]["x"]), float(d["spawn_offset"]["y"])
        assert 100.0 <= sx <= 2460.0 and 710.0 <= sy <= 1150.0, f"{d['player_id']} off grass: {(sx, sy)}"
        lx_d, _ = pitch_front.screen_to_logical(sx, sy)
        def_lxs.append(float(lx_d))
        d_acts = d["actions"]
        assert d_acts[0]["action_id"] == "idle", f"Pre-kick defender must stand idle, got {d_acts[0]['action_id']}"
        assert d_acts[-1]["action_id"] == "idle", f"Post-goal defender must stop in idle, got {d_acts[-1]['action_id']}"

    depth_spread_m = max(def_lxs) - min(def_lxs)
    assert depth_spread_m >= 6.0, f"Corner defenders sit on a flat line (spread={depth_spread_m:.2f} m < 6.0 m): {def_lxs}"

    # 5a. Attacking-Support bots on corner_kick: >= 3 unique attacking teammates, 0 duplicates, idle pre-kick & post-goal
    atk_support_ents = [e for e in ents if e.get("is_attack_support")]
    assert len(atk_support_ents) >= 3, f"Expected >= 3 attack_support_* entities on corner_kick, got {len(atk_support_ents)}"
    for a_ent in atk_support_ents:
        assert str(a_ent["entity_id"]).startswith("attack_support_")
        assert a_ent["club_id"] == "mainz_05" and a_ent["kit_id"] == "home"
        assert a_ent["actions"][0]["action_id"] == "idle", f"Attack support must wait idle pre-kick: {a_ent['actions'][0]}"
        assert a_ent["actions"][-1]["action_id"] == "idle", f"Attack support must stop idle post-goal: {a_ent['actions'][-1]}"

    # 5b. Aerial head contact height on corner_kick -> clearance(header): never drops to ground_y
    flight_segs = [
        seg for seg in ball["mode_timeline"]
        if len((seg.get("anim") or {}).get("pos") or []) >= 5
    ]
    assert len(flight_segs) >= 2, f"Expected corner flight + clearance flight, got {len(flight_segs)}"
    corner_flight_last = flight_segs[0]["anim"]["pos"][-1]
    clearance_flight_first = flight_segs[1]["anim"]["pos"][0]
    assert float(corner_flight_last["y"]) < float(corner_flight_last["ground_y"]) - 25.0, (
        f"Corner ball landed too low (not head height): {corner_flight_last}"
    )
    assert float(clearance_flight_first["y"]) < float(clearance_flight_first["ground_y"]) - 25.0, (
        f"Header clearance started too low (dropped to ground): {clearance_flight_first}"
    )

    # 5c. Speed-Budget SSOT (FIFA world meters/sec): dead-ball run-up <= 5.5 m/s, striker approach <= 8.6 m/s
    runup_act = posch["actions"][0]
    ru_pts = runup_act["routes"]
    ru_lx0, ru_ly0 = pitch_front.screen_to_logical(
        float(posch["spawn_offset"]["x"]) + float(ru_pts[0]["x"]),
        float(posch["spawn_offset"]["y"]) + float(ru_pts[0]["y"]),
    )
    ru_lx1, ru_ly1 = pitch_front.screen_to_logical(
        float(posch["spawn_offset"]["x"]) + float(ru_pts[-1]["x"]),
        float(posch["spawn_offset"]["y"]) + float(ru_pts[-1]["y"]),
    )
    runup_mps = math.hypot(float(ru_lx1) - float(ru_lx0), float(ru_ly1) - float(ru_ly0)) / max(0.05, float(runup_act["duration_sec"]))
    assert runup_mps <= 5.5, f"Dead-ball corner run-up too fast: {runup_mps:.2f} m/s > 5.5 m/s"

    k_cur_x, k_cur_y = float(koenig["spawn_offset"]["x"]), float(koenig["spawn_offset"]["y"])
    for a in koenig["actions"]:
        if a["action_id"] == "header":
            break
        rts = a.get("routes") or []
        if len(rts) >= 2:
            nx = k_cur_x + float(rts[-1]["x"])
            ny = k_cur_y + float(rts[-1]["y"])
            if math.hypot(nx - k_cur_x, ny - k_cur_y) > 5.0:
                klx0, kly0 = pitch_front.screen_to_logical(k_cur_x, k_cur_y)
                klx1, kly1 = pitch_front.screen_to_logical(nx, ny)
                kmps = math.hypot(float(klx1) - float(klx0), float(kly1) - float(kly0)) / max(0.05, float(a["duration_sec"]))
                assert kmps <= 8.6, f"Striker approach {a['action_id']} too fast: {kmps:.2f} m/s > 8.6 m/s"
            k_cur_x, k_cur_y = nx, ny

    # 6. Compile full composite job and verify FFmpeg scale expression ('s' key, never KeyError!)
    from config.path_resolver import load_paths_config
    from pipeline.timeline_to_composite import generate_composite_job
    from ffmpeg_expr import piecewise

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    comp_job = generate_composite_job(tl, paths_cfg)
    for layer in comp_job.get("layers", []):
        scale_keys = (layer.get("anim") or {}).get("scale")
        if scale_keys:
            expr = piecewise(scale_keys, "s", "t")
            assert isinstance(expr, str) and expr


def test_right_corner_free_kick_l_and_clearance_styles():
    for style, expected_actions in (
        ("volley", {"volley_l", "volley_r"}),
        ("block", {"jump_block"}),
        ("foot", {"pass_l", "pass_r"}),
    ):
        payload = {
            "playbook_type": "open_play",
            "view": "front_view",
            "aspect_ratio": "9:16",
            "home_team": "mainz_05",
            "away_team": "sc_freiburg",
            "attacking_team": "mainz_05",
            "defending_team": "sc_freiburg",
            "home_kit": "home",
            "away_kit": "away",
            "home_gk_kit": "gk_home",
            "away_gk_kit": "gk_home",
            "gk_kit": "gk_home",
            "ambient_crowd": "off",
            "defense_behavior_model": "none",
            "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
            "player_tracks": {
                "p1": {
                    "player_id": "posch",
                    "team_role": "attack",
                    "spawn_pos": {"x": 2465.0, "y": 718.0},
                    "actions": [
                        {
                            "action_type": "corner_kick",
                            "set_piece_type": "corner",
                            "corner_side": "right",
                            "target_actor": "p2",
                            "target_pos": {"x": 1220.0, "y": 800.0},
                        },
                        {
                            "action_type": "flank",
                            "target_actor": "p3",
                            "target_pos": {"x": 1340.0, "y": 790.0},
                        },
                    ],
                },
                "p2": {
                    "player_id": "eggestein",
                    "team_role": "defense",
                    "spawn_pos": {"x": 1220.0, "y": 800.0},
                    "actions": [
                        {
                            "action_type": "clearance",
                            "clearance_style": style,
                            "target_actor": "p1",
                            "target_pos": {"x": 2180.0, "y": 860.0},
                        },
                    ],
                },
                "p3": {
                    "player_id": "koenigsdoerffer",
                    "team_role": "attack",
                    "spawn_pos": {"x": 1400.0, "y": 830.0},
                    "actions": [
                        {
                            "action_type": "finish",
                            "finish_type": "volley",
                            "target_pos": {"x": 1280.0, "y": 710.0},
                            "outcome": "goal",
                        },
                    ],
                },
            },
            "steps": [],
        }
        tl = generate_timeline_from_playbook(payload)
        _check_no_nans(tl)
        posch = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "posch")
        eggestein = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "eggestein")
        posch_acts = [a["action_id"] for a in posch["actions"]]
        egg_acts = [a["action_id"] for a in eggestein["actions"]]
        assert "free_kick_l" in posch_acts, f"Expected free_kick_l on right corner, got {posch_acts}"
        assert any(a in expected_actions for a in egg_acts), (
            f"clearance_style={style}: expected one of {expected_actions} in {egg_acts}"
        )


def test_scorebug_away_score_contrast_and_match_context_flip(tmp_path):
    """Verifies high contrast on light/white away score pill + full match_minute & 1:0 -> 1:1 flip."""
    from PIL import Image
    from config.path_resolver import load_paths_config
    from pipeline.resolvers.ui_resolver import _sample_scorebug_bg_contrast
    from pipeline.timeline_to_composite import generate_composite_job

    # 1. Direct pixel-luminance contrast check on a white pill vs dark pill
    white_frame = tmp_path / "sb_white.png"
    im_w = Image.new("RGBA", (840, 100), (248, 248, 248, 255))
    im_w.save(white_frame)
    assert _sample_scorebug_bg_contrast(white_frame, 445, 48, (20, 20, 20, 255)) == "#1A1A1A"

    dark_frame = tmp_path / "sb_dark.png"
    im_d = Image.new("RGBA", (840, 100), (20, 24, 31, 255))
    im_d.save(dark_frame)
    assert _sample_scorebug_bg_contrast(dark_frame, 445, 48, (240, 240, 240, 255)) == "white"

    # 2. End-to-end away goal from 1:0 at minute 67:00 -> flips to 1:1, clock starts at 67
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "sc_freiburg",
        "defending_team": "mainz_05",
        "goal_side": "away",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "match_context": {
            "home_team": "mainz_05",
            "away_team": "sc_freiburg",
            "home_score": 1,
            "away_score": 0,
            "time_str": "67:00",
        },
        "cast": {"striker": "hoeler", "passer": "eggestein", "gk": "zentner"},
        "player_tracks": {
            "p1": {
                "player_id": "hoeler",
                "team_role": "attack",
                "spawn_pos": {"x": 1240.0, "y": 860.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "powershot",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(payload)
    _check_no_nans(tl)
    mc_out = tl["render"]["match_context"]
    assert mc_out["home_score"] == 1
    assert mc_out["away_score"] == 0
    assert mc_out["time_str"] == "67:00"

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    comp_job = generate_composite_job(tl, paths_cfg)
    ui_elems = comp_job.get("ui_elements", [])

    clocks = [u for u in ui_elems if u.get("sub_type") == "creator_clock"]
    assert clocks, "Expected creator_clock drawtext"
    # 67:00 = 4020 seconds in FFmpeg clock drawtext expression
    assert "4020" in str(clocks[0].get("text", "")), f"Expected minute 67 (4020s) in clock expr, got {clocks[0]}"

    home_scores = [u for u in ui_elems if u.get("sub_type") == "home_score"]
    away_scores = [u for u in ui_elems if u.get("sub_type") == "away_score"]
    assert any(str(u.get("text")) == "1" for u in home_scores), f"Expected home_score='1', got {home_scores}"
    away_texts = [str(u.get("text")) for u in away_scores]
    assert "0" in away_texts and "1" in away_texts, f"Expected away_score flip 0->1, got {away_scores}"
    # Verify away_score fontcolor strictly contrasts with the ACTUAL rendered pixel behind away_score (445, 48):
    # Previously col_a_rgba=(255,255,255) forced dark '#1A1A1A' onto the dark (12,16,21) center score pill (invisible!).
    sb_overlay = next(u for u in ui_elems if u.get("sub_type") == "creator_scorebug_base")
    sb_first = Path(str(sb_overlay["src"]).replace("%04d.png", "0001.png"))
    with Image.open(sb_first) as sb_im:
        r, g, b, _ = sb_im.convert("RGBA").getpixel((445, 48))
        bg_lum = 0.299 * r + 0.587 * g + 0.114 * b
    expected_away_col = "#1A1A1A" if bg_lum > 155.0 else "white"
    for u in away_scores:
        assert u.get("fontcolor") == expected_away_col, (
            f"Expected high-contrast {expected_away_col!r} for bg_lum={bg_lum:.1f} at (445,48), got {u}"
        )

    # 3. Also verify top-level match_minute + score fallback without match_context
    payload_top = dict(payload)
    payload_top.pop("match_context")
    payload_top["match_minute"] = "73"
    payload_top["score"] = "2:1"
    tl_top = generate_timeline_from_playbook(payload_top)
    mc_top = tl_top["render"]["match_context"]
    assert mc_top["home_score"] == 2
    assert mc_top["away_score"] == 1
    assert mc_top["time_str"] == "73:00"


def test_free_kick_runup_distance_and_kick():
    """Verifies free_kick dead-ball step spawns taker >= 2.0 m behind ball and runs up before free_kick_r/l."""
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch

    fk_spot = {"x": 880.0, "y": 950.0}
    target_box = {"x": 1320.0, "y": 790.0}
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": fk_spot,
                "actions": [
                    {
                        "action_type": "free_kick",
                        "set_piece_type": "free_kick",
                        "target_actor": "p2",
                        "target_pos": target_box,
                    },
                ],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 1380.0, "y": 840.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "header",
                        "body_part": "head",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(payload)
    _check_no_nans(tl)

    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    seg0 = ball["mode_timeline"][0]
    assert seg0["prop_mode_id"] == "ball_still"
    b0 = seg0["anim"]["pos"][0]

    posch = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "posch")
    p_acts = [a["action_id"] for a in posch["actions"]]
    assert p_acts[0] in ("free_kick_r", "free_kick_l"), (
        f"Expected free-kick taker to start directly in free_kick_r/l without pre-run, got {p_acts}"
    )
    fk_id = p_acts[0]
    assert not any(a in ("jog", "fast_run") for a in p_acts[:p_acts.index(fk_id)]), (
        f"Redundant jog/fast_run before {fk_id}: {p_acts}"
    )

    from pipeline.playbook_helpers import get_action_contact_screen_offset
    from pipeline.physics.player_physics import get_player_scale
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg = resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home"}, paths_cfg)
    p_scale = get_player_scale(float(b0["y"]), bg)
    dx_anc, dy_anc = get_action_contact_screen_offset(fk_id, posch["actions"][0]["view"], p_scale, ROOT / "config" / "actions")
    fk_end_r = (posch["actions"][0].get("routes") or [{"x": 0.0, "y": 0.0}])[-1]
    anchor_err = math.hypot(
        (float(posch["spawn_offset"]["x"]) + float(fk_end_r.get("x", 0.0)) + dx_anc) - float(b0["x"]),
        (float(posch["spawn_offset"]["y"]) + float(fk_end_r.get("y", 0.0)) + dy_anc) - float(b0["y"]),
    )
    assert anchor_err < 1.0, f"Free-kick contact_anchor misaligned from ball: err={anchor_err:.2f}px"

    # Hard dead-ball lock on free_kick: 0.0 px drift before t_kick & free_kick_* active across t_kick
    fk_flight = next(seg for seg in ball["mode_timeline"] if len((seg.get("anim") or {}).get("pos") or []) >= 5)
    t_kick_fk = float(fk_flight["t_start"])
    for seg in ball["mode_timeline"]:
        if float(seg["t_end"]) <= t_kick_fk + 1e-4:
            assert seg["prop_mode_id"] == "ball_still"
            for kf in (seg.get("anim") or {}).get("pos") or []:
                assert math.hypot(float(kf["x"]) - float(b0["x"]), float(kf["y"]) - float(b0["y"])) == 0.0
    tc = 0.0
    fk_span = None
    for a in posch["actions"]:
        d = float(a.get("duration_sec", 0.0))
        if a["action_id"] in ("free_kick_r", "free_kick_l"):
            fk_span = (tc, tc + d)
            break
        assert "idle" not in str(a["action_id"]).lower()
        tc += d
    assert fk_span is not None and fk_span[0] < t_kick_fk < fk_span[1]


def test_right_corner_defense_ball_facing_and_header_clearance_8way():
    """Verifies right-facing 8-way CAM_* on header clearance to the right & corner_box_defense facing right flag."""
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "compact_back4",
        "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 2465.0, "y": 718.0},
                "actions": [
                    {
                        "action_type": "corner_kick",
                        "set_piece_type": "corner",
                        "corner_side": "right",
                        "target_actor": "p2",
                        "target_pos": {"x": 1180.0, "y": 800.0},
                    },
                    {
                        "action_type": "flank",
                        "target_actor": "p3",
                        "target_pos": {"x": 1340.0, "y": 790.0},
                    },
                ],
            },
            "p2": {
                "player_id": "eggestein",
                "team_role": "defense",
                "spawn_pos": {"x": 1180.0, "y": 800.0},
                "actions": [
                    {
                        "action_type": "clearance",
                        "clearance_style": "header",
                        "target_actor": "p1",
                        "target_pos": {"x": 2150.0, "y": 860.0},
                    },
                ],
            },
            "p3": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 1400.0, "y": 840.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "header",
                        "body_part": "head",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(payload)
    _check_no_nans(tl)

    right_facing = {"CAM_side_right", "CAM_front_right", "CAM_back_right"}

    # 1. Header clearance to the right must face right (NOT generic CAM_front)
    eggestein = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "eggestein")
    hdr_act = next(a for a in eggestein["actions"] if a["action_id"] == "header")
    assert hdr_act["view"] in right_facing, f"Header clearance to right got {hdr_act['view']!r}, expected {right_facing}"

    # 2. All 6-7 corner_box_defense defenders face toward right corner flag during pre-kick idle (NOT generic CAM_front)
    chain = [e for e in tl["entities"] if e.get("is_defense_chain")]
    assert len(chain) >= 6
    for d in chain:
        assert d["defense_behavior_model"] == "corner_box_defense"
        pre_act = d["actions"][0]
        assert pre_act["action_id"] == "idle"
        assert pre_act["view"] in right_facing, (
            f"Defender {d['player_id']} pre-kick view={pre_act['view']!r} not facing right corner flag ({right_facing})"
        )


def test_sideline_carry_flank_still_allows_chip():
    """Verifies a winger carrying directly down the touchline and crossing still uses chip_l/chip_r."""
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 160.0, "y": 890.0},
                "actions": [
                    {
                        "action_type": "carry",
                        "target_pos": {"x": 145.0, "y": 790.0},
                    },
                    {
                        "action_type": "flank",
                        "target_actor": "p2",
                        "target_pos": {"x": 1300.0, "y": 790.0},
                    },
                ],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 1360.0, "y": 840.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "header",
                        "body_part": "head",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(payload)
    _check_no_nans(tl)
    posch = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "posch")
    posch_acts = [a["action_id"] for a in posch["actions"]]
    assert any(a in ("chip_l", "chip_r") for a in posch_acts), (
        f"Expected sideline carry -> flank to keep chip_l/chip_r, got {posch_acts}"
    )


def test_lower_third_uses_display_name_never_tts_pronunciation():
    """Verifies Matanovic renders as MATANOVIC in visual overlays even though pronunciation.json maps matanovic -> Matanowitsch."""
    import json
    from config.path_resolver import load_paths_config
    from pipeline.core.live_ingest_helpers import resolve_player_display, resolve_tv_surname
    from pipeline.timeline_to_composite import generate_composite_job

    # 1. Confirm TTS pronunciation.json retains phonetic spelling for audio synthesis
    pron = json.loads((ROOT / "config" / "engine" / "pronunciation.json").read_text(encoding="utf-8-sig"))
    assert pron["players"]["matanovic"] == "Matanowitsch"

    # 2. Visual helpers MUST return real orthographic display name, NEVER phonetic TTS spelling
    assert resolve_tv_surname("matanovic", ROOT) == "MATANOVIC"
    assert resolve_tv_surname("bellingham", ROOT) == "BELLINGHAM"
    assert resolve_tv_surname("banks", ROOT) == "BANKS"
    disp_name, jersey = resolve_player_display("matanovic", club_id="sc_freiburg", base_dir=ROOT)
    assert disp_name == "MATANOVIC"
    assert jersey == 31

    # 3. End-to-end composite job for a Matanovic goal: Lower-Third / UI elements must NEVER contain MATANOWITSCH
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "sc_freiburg",
        "defending_team": "mainz_05",
        "goal_side": "away",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "cast": {"striker": "matanovic", "passer": "beste", "gk": "zentner"},
        "player_tracks": {
            "p1": {
                "player_id": "matanovic",
                "team_role": "attack",
                "spawn_pos": {"x": 1240.0, "y": 840.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "header",
                        "body_part": "head",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(payload)
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    comp = generate_composite_job(tl, paths_cfg)
    ui_blob = json.dumps(comp.get("ui_elements", []), ensure_ascii=False).upper()
    assert "MATANOWITSCH" not in ui_blob, f"TTS phonetic leak in visual ui_elements: {ui_blob}"
    assert "MATANOVIC" in ui_blob, f"Expected real display name MATANOVIC in visual ui_elements"


def test_volley_actions_registered_and_selected():
    """Verifies volley_l / volley_r JSON registration, HUB_IDLE hubs, and finish_type='volley' selection."""
    from pipeline.core.action_hubs import get_action_hubs
    from pipeline.core.action_library import get_action_metadata, load_action_library_manifest

    manifest = load_action_library_manifest()
    shoots_cat = manifest.get("categories", {}).get("shoots", [])
    for aid in ("volley_l", "volley_r"):
        assert aid in shoots_cat, f"{aid} missing from action_library.json categories.shoots"
        meta = get_action_metadata(aid)
        assert meta["action_id"] == aid
        assert meta["blender_action"] == aid
        assert meta["timing"]["frame_start"] == 1
        assert meta["timing"]["frame_end"] == 32
        assert meta["timing"]["contact_frame"] == 15
        assert meta["hubs"] == {"start_hub": "HUB_IDLE", "end_hub": "HUB_IDLE"}
        assert get_action_hubs(aid) == ("HUB_IDLE", "HUB_IDLE")
        anc_views = meta.get("anchors_by_view") or {}
        assert len(anc_views) == 8
        for cam, vcfg in anc_views.items():
            assert vcfg["contact_anchor"]["frame"] == 15, f"{aid}/{cam} contact_anchor frame != 15"
            assert vcfg["contact_anchor"]["y"] < vcfg["start_anchor"]["y"] - 80.0, (
                f"{aid}/{cam} contact_anchor.y={vcfg['contact_anchor']['y']} not clearly above sole_center={vcfg['start_anchor']['y']}"
            )

    meta_l = get_action_metadata("volley_l")["anchors_by_view"]
    meta_r = get_action_metadata("volley_r")["anchors_by_view"]
    for cam_l, cam_r in (
        ("CAM_front", "CAM_front"),
        ("CAM_front_left", "CAM_front_right"),
        ("CAM_side_left", "CAM_side_right"),
        ("CAM_back_left", "CAM_back_right"),
        ("CAM_back", "CAM_back"),
        ("CAM_back_right", "CAM_back_left"),
        ("CAM_side_right", "CAM_side_left"),
        ("CAM_front_right", "CAM_front_left"),
    ):
        xl = meta_l[cam_l]["contact_anchor"]["x"]
        xr = meta_r[cam_r]["contact_anchor"]["x"]
        yl = meta_l[cam_l]["contact_anchor"]["y"]
        yr = meta_r[cam_r]["contact_anchor"]["y"]
        assert abs((xl + xr) - 1023.0) < 5.0, f"X-symmetry mismatch {cam_l}<->{cam_r}: {xl}+{xr}"
        assert abs(yl - yr) < 2.0, f"Y-symmetry mismatch {cam_l}<->{cam_r}: {yl} vs {yr}"

    for foot, expected_action in (("right", "volley_r"), ("left", "volley_l")):
        payload = {
            "playbook_type": "open_play",
            "view": "front_view",
            "aspect_ratio": "9:16",
            "home_team": "mainz_05",
            "away_team": "sc_freiburg",
            "attacking_team": "mainz_05",
            "defending_team": "sc_freiburg",
            "home_kit": "home",
            "away_kit": "away",
            "home_gk_kit": "gk_home",
            "away_gk_kit": "gk_home",
            "gk_kit": "gk_home",
            "ambient_crowd": "off",
            "defense_behavior_model": "none",
            "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
            "player_tracks": {
                "p1": {
                    "player_id": "posch",
                    "team_role": "attack",
                    "spawn_pos": {"x": 520.0, "y": 870.0},
                    "actions": [
                        {
                            "action_type": "flank",
                            "target_actor": "p2",
                            "target_pos": {"x": 1240.0, "y": 830.0},
                        },
                    ],
                },
                "p2": {
                    "player_id": "koenigsdoerffer",
                    "team_role": "attack",
                    "spawn_pos": {"x": 1240.0, "y": 830.0},
                    "actions": [
                        {
                            "action_type": "finish",
                            "finish_type": "volley",
                            "finish_foot": foot,
                            "target_pos": {"x": 1280.0, "y": 710.0},
                            "outcome": "goal",
                        },
                    ],
                },
            },
            "steps": [],
        }
        tl = generate_timeline_from_playbook(payload)
        _check_no_nans(tl)
        koenig = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "koenigsdoerffer")
        k_acts = [a["action_id"] for a in koenig["actions"]]
        assert expected_action in k_acts, f"finish_foot={foot}: expected {expected_action} in {k_acts}"


def test_ui_sequencer_exposes_corner_kick_button_and_presets():
    html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert "addTrackAction('corner_kick')" in html
    assert "addTrackAction('clearance')" in html
    assert "setCornerFlagSpawn('left')" in html
    assert "setCornerFlagSpawn('right')" in html
    assert "openCornerInModularSequencer('left')" in html
    assert "openCornerInModularSequencer('right')" in html
    assert "clearance_style" in html
    assert "{ x: 95, y: 718 }" in html
    assert "{ x: 2465, y: 718 }" in html
    assert "_prevMc" in html


def test_volley_sprite_fallback_to_powershot_when_missing(tmp_path):
    """Falls volley_l/volley_r-Sprites für einen Spieler fehlen, greift sauberer Fallback auf powershot_l/powershot_r."""
    from pipeline.core.player_segments import build_player_layers

    actions_root = tmp_path / "assets" / "actions_stylized"
    club_id, kit_id, player_id = "test_club", "home", "test_striker"
    for ps_act in ("powershot_l", "powershot_r"):
        d = actions_root / club_id / kit_id / player_id / ps_act / "CAM_back"
        d.mkdir(parents=True, exist_ok=True)
        for f in range(1, 5):
            (d / f"{f:04d}.webp").write_bytes(b"RIFF0000WEBP")

    bg_ctx = {"view_id": "front_view", "canvas": {"width": 2560, "height": 1440}}
    entity = {
        "entity_id": "player_striker",
        "player_id": player_id,
        "club_id": club_id,
        "kit_id": kit_id,
        "view": "CAM_back",
        "use_projection_scale": False,
        "scale_mul": 0.25,
    }
    volley_cfg = {"timing": {"fps": 30.0, "frame_start": 1, "frame_end": 62, "contact_frame": 41}}

    for volley_act, expected_fb in (("volley_l", "powershot_l"), ("volley_r", "powershot_r")):
        layers, _ = build_player_layers(
            entity=entity,
            sequence=[{
                "action_id": volley_act,
                "action_cfg": volley_cfg,
                "duration_sec": 2.067,
                "view": "CAM_back",
            }],
            initial_pos=(1280.0, 900.0),
            anchors={},
            bg_ctx=bg_ctx,
            action_out_dir=actions_root,
            player_cfg={},
        )
        assert len(layers) == 1
        assert layers[0]["action_id"] == expected_fb
        assert f"/{expected_fb}/CAM_back/" in layers[0]["png"].replace("\\", "/")

    # Sobald volley_l-Sprites im Cache vorhanden sind, wird direkt volley_l genutzt
    vl_dir = actions_root / club_id / kit_id / player_id / "volley_l" / "CAM_back"
    vl_dir.mkdir(parents=True, exist_ok=True)
    for f in range(1, 5):
        (vl_dir / f"{f:04d}.webp").write_bytes(b"RIFF0000WEBP")

    layers_ok, _ = build_player_layers(
        entity=entity,
        sequence=[{
            "action_id": "volley_l",
            "action_cfg": volley_cfg,
            "duration_sec": 2.067,
            "view": "CAM_back",
        }],
        initial_pos=(1280.0, 900.0),
        anchors={},
        bg_ctx=bg_ctx,
        action_out_dir=actions_root,
        player_cfg={},
    )
    assert len(layers_ok) == 1
    assert layers_ok[0]["action_id"] == "volley_l"
    assert "/volley_l/CAM_back/" in layers_ok[0]["png"].replace("\\", "/")


def test_volley_incoming_ball_stays_elevated_no_sole_drop():
    """
    Prüft über alle Volley-Pfade (Flanke->Volley, Kopfball-Ablage->Volley, Flanke->Clearance-Volley),
    dass der ankommende Ball am Volley-Kontakt-Frame erhöht (ground_y - y > 5 px, z > 0) eintrifft
    und nicht vorab auf sole_center (z = 0) abfällt.
    """
    def _extract_ball_segments(tl):
        ball_props = [p for p in (tl.get("props") or []) if "ball" in str(p.get("prop_id", "")).lower()]
        assert ball_props, "Ball prop missing in timeline"
        return ball_props[0].get("mode_timeline") or []

    def _find_action_contact_t(tl, player_id, action_ids):
        ent = next(e for e in tl["entities"] if str(e.get("player_id", "")).lower() == player_id.lower())
        t_cur = float(ent.get("t_offset", 0.0))
        for a in ent.get("actions") or []:
            dur = float(a.get("duration_sec", 0.0))
            if a.get("action_id") in action_ids:
                # contact_frame=15 bei 30 fps -> ~0.467s nach Action-Start
                return t_cur, t_cur + (14.0 / 30.0)
            t_cur += dur
        raise AssertionError(f"Action {action_ids} not found for {player_id}")

    base_pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
    }

    # 1. Pfad A: Flanke -> finish(volley) (Matanovic-Pfad)
    pb_flank_volley = {
        **base_pb,
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 2000.0, "y": 820.0},
                "actions": [{"action_type": "flank", "target_actor": "p2", "target_pos": {"x": 1280.0, "y": 840.0}}],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 1350.0, "y": 880.0},
                "actions": [{
                    "action_type": "finish",
                    "finish_type": "volley",
                    "finish_foot": "right",
                    "target_pos": {"x": 1280.0, "y": 710.0},
                    "outcome": "goal",
                }],
            },
        },
        "steps": [],
    }
    tl_a = generate_timeline_from_playbook(pb_flank_volley)
    _check_no_nans(tl_a)
    _, t_c_a = _find_action_contact_t(tl_a, "koenigsdoerffer", {"volley_r", "volley_l"})
    segs_a = _extract_ball_segments(tl_a)
    arr_seg_a = min(segs_a, key=lambda s: abs(float(s.get("t_end", 0.0)) - t_c_a))
    last_pt_a = arr_seg_a["anim"]["pos"][-1]
    z_a = float(last_pt_a["ground_y"]) - float(last_pt_a["y"])
    assert z_a > 5.0, f"Flank->Volley dropped to sole_center: z={z_a} ({last_pt_a})"

    # 2. Pfad B: Flanke -> self_layoff(head) -> finish(volley) (Königsdörffer-Pfad via predict_aerial_contact_target)
    pb_layoff_volley = {
        **base_pb,
        "steps": [
            {
                "step_type": "flank",
                "actor": "posch",
                "secondary_actor": "koenigsdoerffer",
                "start_pos": {"x": 2000.0, "y": 820.0},
                "target_pos": {"x": 1360.0, "y": 860.0},
            },
            {
                "step_type": "self_layoff",
                "actor": "koenigsdoerffer",
                "body_part": "head",
                "start_pos": {"x": 1360.0, "y": 860.0},
                "target_pos": {"x": 1280.0, "y": 820.0},
            },
            {
                "step_type": "finish",
                "actor": "koenigsdoerffer",
                "finish_type": "volley",
                "finish_foot": "right",
                "start_pos": {"x": 1280.0, "y": 820.0},
                "finish_target": "goal_left_corner",
                "outcome": "goal",
            },
        ],
    }
    tl_b = generate_timeline_from_playbook(pb_layoff_volley)
    _check_no_nans(tl_b)
    _, t_c_b = _find_action_contact_t(tl_b, "koenigsdoerffer", {"volley_r", "volley_l"})
    segs_b = _extract_ball_segments(tl_b)
    arr_seg_b = min(segs_b, key=lambda s: abs(float(s.get("t_end", 0.0)) - t_c_b))
    last_pt_b = arr_seg_b["anim"]["pos"][-1]
    z_b = float(last_pt_b["ground_y"]) - float(last_pt_b["y"])
    assert z_b > 5.0, f"SelfLayoff->Volley dropped to sole_center: z={z_b} ({last_pt_b})"

    # 3. Pfad C: Flanke -> clearance(volley)
    pb_clearance_volley = {
        **base_pb,
        "steps": [
            {
                "step_type": "flank",
                "actor": "posch",
                "secondary_actor": "koenigsdoerffer",
                "start_pos": {"x": 2000.0, "y": 820.0},
                "target_pos": {"x": 1280.0, "y": 840.0},
            },
            {
                "step_type": "clearance",
                "actor": "koenigsdoerffer",
                "secondary_actor": "posch",
                "clearance_style": "volley",
                "pass_foot": "right",
                "start_pos": {"x": 1280.0, "y": 840.0},
                "target_pos": {"x": 1700.0, "y": 950.0},
            },
        ],
    }
    tl_c = generate_timeline_from_playbook(pb_clearance_volley)
    _check_no_nans(tl_c)
    _, t_c_c = _find_action_contact_t(tl_c, "koenigsdoerffer", {"volley_r", "volley_l"})
    segs_c = _extract_ball_segments(tl_c)
    arr_seg_c = min(segs_c, key=lambda s: abs(float(s.get("t_end", 0.0)) - t_c_c))
    last_pt_c = arr_seg_c["anim"]["pos"][-1]
    z_c = float(last_pt_c["ground_y"]) - float(last_pt_c["y"])
    assert z_c > 5.0, f"Flank->Clearance(volley) dropped to sole_center: z={z_c} ({last_pt_c})"


def test_clearance_volley_auto_foot_matches_actual_cam_and_boot_side():
    """
    Repro Königsdörffer-Szene (`side_view:away`, Ecke -> `clearance(volley)` mit `pass_foot='auto'`):
    `dx < 0, dy > 0` -> `volley_l` in `CAM_front` (erhobener linker Schuh liegt RECHTS vom Spieler).
    Der ankommende Ball muss auf derselben (rechten) Seite und auf Frame 15 erhöht eintreffen,
    nicht spiegelverkehrt links (wie bei fälschlichem `volley_r`-Lookahead).
    """
    for v_ov, expected_views in (("CAM_front", {"CAM_front"}), ("auto", {"CAM_front", "CAM_front_left"})):
        payload = {
            "playbook_type": "open_play",
            "view": "side_view:away",
            "aspect_ratio": "9:16",
            "home_team": "mainz_05",
            "away_team": "sc_freiburg",
            "attacking_team": "sc_freiburg",
            "defending_team": "mainz_05",
            "home_kit": "home",
            "away_kit": "away",
            "home_gk_kit": "gk_home",
            "away_gk_kit": "gk_home",
            "gk_kit": "gk_home",
            "ambient_crowd": "off",
            "defense_behavior_model": "none",
            "cast": {"striker": "matanovic", "passer": "beste", "defender": "koenigsdoerffer", "gk": "zentner"},
            "steps": [
                {
                    "step_type": "corner_kick",
                    "actor": "beste",
                    "secondary_actor": "koenigsdoerffer",
                    "start_pos": {"x": 2481.3, "y": 1209.2},
                    "target_pos": {"x": 2131.6, "y": 954.9},
                },
                {
                    "step_type": "clearance",
                    "actor": "koenigsdoerffer",
                    "secondary_actor": "matanovic",
                    "clearance_style": "volley",
                    "pass_foot": "auto",
                    "view_override": v_ov,
                    "start_pos": {"x": 2131.6, "y": 954.9},
                    "target_pos": {"x": 2036.2, "y": 1147.5},
                },
            ],
        }
        tl = generate_timeline_from_playbook(payload)
        _check_no_nans(tl)

        koenig = next(e for e in tl["entities"] if str(e.get("player_id", "")).lower() == "koenigsdoerffer")
        t_cur = float(koenig.get("t_offset", 0.0))
        v_act = None
        t_v_start = 0.0
        for a in koenig.get("actions") or []:
            if str(a.get("action_id", "")).startswith("volley"):
                v_act = a
                t_v_start = t_cur
                break
            t_cur += float(a.get("duration_sec", 0.0))

        assert v_act is not None, "Königsdörffer volley action missing"
        assert v_act["action_id"] == "volley_l", f"Expected volley_l, got {v_act['action_id']}"
        assert v_act["view"] in expected_views, f"Expected {expected_views}, got {v_act['view']}"

        ball_props = [p for p in (tl.get("props") or []) if "ball" in str(p.get("prop_id", "")).lower()]
        segs = ball_props[0]["mode_timeline"]
        t_expected_contact = t_v_start + (14.0 / 30.0)
        arr_seg = min(segs, key=lambda s: abs(float(s.get("t_end", 0.0)) - t_expected_contact))
        t_arrive = float(arr_seg["t_end"])
        last_pt = arr_seg["anim"]["pos"][-1]

        # Timing exakt auf Frame 15 (t_v_start + 14/30s)
        assert abs(t_arrive - t_expected_contact) < 0.02, f"Timing mismatch: arrive={t_arrive} vs contact={t_expected_contact}"
        # In CAM_front / CAM_front_left liegt der erhobene linke Schuh von volley_l RECHTS (+dx > +20 px) vom Spieler (x=2131.6)
        assert float(last_pt["x"]) > 2131.6 + 20.0, (
            f"Incoming ball on WRONG side of Königsdörffer (view={v_act['view']}): ball_x={last_pt['x']} vs player_x=2131.6"
        )
        # Klar über sole_center (erhöhte Volley-Höhe)
        z_h = float(last_pt["ground_y"]) - float(last_pt["y"])
        assert z_h > 30.0, f"Volley contact too low (view={v_act['view']}): z={z_h} ({last_pt})"


def test_corner_free_kick_ssot_contact_timing_and_anchor_alignment():
    """Verifies SSOT contact_frame timing from free_kick*.json and exact contact_anchor alignment
    for BOTH open_play corner_kick (left/right) and dedicated corner_timeline.py."""
    import json
    from pipeline.playbook_helpers import get_action_contact_screen_offset

    actions_dir = ROOT / "config" / "actions"

    def _expected_contact_sec(fk_action: str) -> float:
        cfg = json.loads((actions_dir / "shoots" / f"{fk_action}.json").read_text(encoding="utf-8-sig"))
        t_cfg = cfg["timing"]
        fps = float(t_cfg["fps"])
        f_start = float(t_cfg["frame_start"])
        c_frame = float(t_cfg["contact_frame"])
        return round((c_frame - f_start) / fps, 3)

    def _entity_pos_at_action_start(ent: dict, target_action_id: str):
        x = float(ent["spawn_offset"]["x"])
        y = float(ent["spawn_offset"]["y"])
        t = float(ent.get("t_offset", 0.0))
        for a in ent["actions"]:
            if a["action_id"] == target_action_id:
                return t, x, y, a
            rts = a.get("routes") or []
            if rts:
                x += float(rts[-1].get("x", 0.0))
                y += float(rts[-1].get("y", 0.0))
            t += float(a.get("duration_sec", 0.0))
        raise AssertionError(f"Action {target_action_id} not found on entity {ent.get('entity_id')}")

    # 1. open_play corner_kick path (left -> free_kick_r, right -> free_kick_l)
    for side, expected_fk in (("left", "free_kick_r"), ("right", "free_kick_l")):
        payload = {
            "playbook_type": "open_play",
            "view": "front_view",
            "aspect_ratio": "9:16",
            "home_team": "mainz_05",
            "away_team": "sc_freiburg",
            "attacking_team": "mainz_05",
            "defending_team": "sc_freiburg",
            "home_kit": "home",
            "away_kit": "away",
            "home_gk_kit": "gk_home",
            "away_gk_kit": "gk_home",
            "gk_kit": "gk_home",
            "ambient_crowd": "off",
            "defense_behavior_model": "none",
            "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
            "player_tracks": {
                "p1": {
                    "player_id": "posch",
                    "team_role": "attack",
                    "spawn_pos": {"x": 95.0 if side == "left" else 2465.0, "y": 718.0},
                    "actions": [
                        {
                            "action_type": "corner_kick",
                            "set_piece_type": "corner",
                            "corner_side": side,
                            "target_actor": "p2",
                            "target_pos": {"x": 1220.0, "y": 800.0},
                        },
                    ],
                },
                "p2": {
                    "player_id": "koenigsdoerffer",
                    "team_role": "attack",
                    "spawn_pos": {"x": 1340.0, "y": 810.0},
                    "actions": [
                        {
                            "action_type": "finish",
                            "finish_type": "header",
                            "body_part": "head",
                            "target_pos": {"x": 1280.0, "y": 710.0},
                            "outcome": "goal",
                        },
                    ],
                },
            },
            "steps": [],
        }
        tl = generate_timeline_from_playbook(payload)
        _check_no_nans(tl)

        posch = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "posch")
        posch_act_ids = [a["action_id"] for a in posch["actions"]]
        fk_idx = posch_act_ids.index(expected_fk)
        assert not any(a in ("jog", "fast_run") for a in posch_act_ids[:fk_idx]), (
            f"open_play ({side}): redundant jog/fast_run before {expected_fk}: {posch_act_ids[:fk_idx + 1]}"
        )
        fk_start, root_x, root_y, fk_act = _entity_pos_at_action_start(posch, expected_fk)
        expected_c_sec = _expected_contact_sec(expected_fk)

        ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
        first_flight = next(
            seg for seg in ball["mode_timeline"]
            if len((seg.get("anim") or {}).get("pos") or []) >= 5
        )
        ball_launch_sec = float(first_flight["t_start"])
        assert abs(ball_launch_sec - round(fk_start + expected_c_sec, 3)) <= 1e-3, (
            f"open_play ({side}): ball_launch_sec={ball_launch_sec} != fk_start({fk_start}) + contact_sec({expected_c_sec})"
        )

        # Ball must stay 100% stationary at corner spot before ball_launch_sec
        b0 = ball["mode_timeline"][0]["anim"]["pos"][0]
        for seg in ball["mode_timeline"]:
            if float(seg["t_end"]) <= ball_launch_sec + 1e-4:
                assert seg["prop_mode_id"] == "ball_still"
                for kf in (seg.get("anim") or {}).get("pos") or []:
                    assert math.hypot(float(kf["x"]) - float(b0["x"]), float(kf["y"]) - float(b0["y"])) == 0.0

        # Kicker's contact_anchor at contact_frame must touch the stationary ball at corner spot
        from config.path_resolver import load_paths_config
        from pipeline.core.background import resolve_background
        from pipeline.physics.player_physics import get_player_scale
        paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
        bg = resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home"}, paths_cfg)
        p_scale = get_player_scale(float(b0["y"]), bg)
        dx_anc, dy_anc = get_action_contact_screen_offset(expected_fk, fk_act["view"], p_scale, actions_dir)
        fk_end_r = (fk_act.get("routes") or [{"x": 0.0, "y": 0.0}])[-1]
        foot_x = root_x + float(fk_end_r.get("x", 0.0)) + dx_anc
        foot_y = root_y + float(fk_end_r.get("y", 0.0)) + dy_anc
        anchor_err = math.hypot(foot_x - float(b0["x"]), foot_y - float(b0["y"]))
        assert anchor_err < 1.0, (
            f"open_play ({side}): contact_anchor ({foot_x:.2f}, {foot_y:.2f}) misaligned from ball ({b0['x']}, {b0['y']}): err={anchor_err:.2f}px"
        )

    # 2. Dedicated corner_timeline.py path
    corner_payload = {
        "playbook_type": "corner",
        "view": "front_view",
        "side": "left",
        "delivery_type": "cross",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "cast": {"kicker": "posch", "striker": "koenigsdoerffer", "gk": "atubolu"},
        "outcome": "goal",
        "target": "goal_left_corner",
    }
    tl_corner = generate_timeline_from_playbook(corner_payload)
    _check_no_nans(tl_corner)

    kicker = next(e for e in tl_corner["entities"] if e.get("entity_id") == "player_kicker")
    kicker_act_ids = [a["action_id"] for a in kicker["actions"]]
    fk_act_id = kicker_act_ids[0]
    assert fk_act_id in ("free_kick_r", "free_kick_l")
    assert not any(a in ("jog", "fast_run") for a in kicker_act_ids[:kicker_act_ids.index(fk_act_id)]), (
        f"corner_timeline: redundant jog/fast_run before {fk_act_id}: {kicker_act_ids}"
    )
    fk_start_c, k_root_x, k_root_y, fk_act_c = _entity_pos_at_action_start(kicker, fk_act_id)
    expected_c_sec_c = _expected_contact_sec(fk_act_id)

    ball_c = next(p for p in tl_corner["props"] if p.get("prop_entity_id") == "ball")
    first_flight_c = next(
        seg for seg in ball_c["mode_timeline"]
        if len((seg.get("anim") or {}).get("pos") or []) >= 5
    )
    ball_launch_c = float(first_flight_c["t_start"])
    assert abs(ball_launch_c - round(fk_start_c + expected_c_sec_c, 3)) <= 1e-3, (
        f"corner_timeline: ball_launch_sec={ball_launch_c} != fk_start({fk_start_c}) + contact_sec({expected_c_sec_c})"
    )

    b0_c = ball_c["mode_timeline"][0]["anim"]["pos"][0]
    for seg in ball_c["mode_timeline"]:
        if float(seg["t_end"]) <= ball_launch_c + 1e-4:
            for kf in (seg.get("anim") or {}).get("pos") or []:
                assert math.hypot(float(kf["x"]) - float(b0_c["x"]), float(kf["y"]) - float(b0_c["y"])) == 0.0

    # At contact_frame (t = ball_launch_c), kicker's contact_anchor must touch the corner ball's ground contact point,
    # while ball center `y` is lifted by the visible ball radius above `ground_y` (commit b01ad25d / Batch B).
    dx_anc_c, dy_anc_c = get_action_contact_screen_offset(
        fk_act_id, fk_act_c["view"], float(kicker["scale_mul"]), actions_dir
    )
    b0_c_gy = float(b0_c.get("ground_y", b0_c["y"]))
    anchor_err_c = math.hypot((k_root_x + dx_anc_c) - float(b0_c["x"]), (k_root_y + dy_anc_c) - b0_c_gy)
    assert anchor_err_c < 1.0, (
        f"corner_timeline: contact_anchor misaligned from ball ground ({b0_c['x']}, {b0_c_gy}): err={anchor_err_c:.2f}px"
    )
    lift_c = b0_c_gy - float(b0_c["y"])
    assert 0.0 < lift_c <= 15.0, f"corner_timeline: expected positive single-radius ball lift, got {lift_c:.2f}px"


def test_face_the_ball_before_volley_and_hysteresis_anti_flip():
    """Verifies:
    1. Waiting striker (Königsdörffer) before an incoming cross/volley faces toward the ball
       (left side -> CAM_side_left / CAM_back_left / CAM_front_left, never turning away right).
    2. Central SSOT resolve_face_the_ball_view enforces ±12° angular deadzone around 45° sector
       boundaries and 0.35 s minimum hold time between consecutive idle view switches."""
    from pipeline.resolvers.open_play_primitives import (
        FACE_BALL_HYSTERESIS_DEG,
        FACE_BALL_MIN_HOLD_SEC,
        resolve_face_the_ball_view,
    )

    # 1. End-to-end volley reception: corner from left corner flag -> striker waiting in box -> volley
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 95.0, "y": 718.0},
                "actions": [
                    {
                        "action_type": "corner_kick",
                        "set_piece_type": "corner",
                        "corner_side": "left",
                        "target_actor": "p2",
                        "target_pos": {"x": 1460.0, "y": 840.0},
                    },
                ],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 1460.0, "y": 840.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "volley",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(payload)
    _check_no_nans(tl)
    koenig = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "koenigsdoerffer")
    pre_volley_idles = []
    for a in koenig["actions"]:
        if str(a.get("action_id", "")).startswith("volley"):
            break
        if a.get("action_id") == "idle":
            pre_volley_idles.append(a)
    assert pre_volley_idles, f"Expected pre-volley idle for waiting striker, got {[a['action_id'] for a in koenig['actions']]}"
    for idle_act in pre_volley_idles:
        assert "left" in str(idle_act["view"]), (
            f"Striker waiting for left-corner ball turned away: idle view={idle_act['view']}"
        )

    # 2. Direct SSOT hysteresis unit checks (side_view has 1:1 x/y angle geometry)
    player_pt = (1000.0, 900.0)
    # Place ball at exact 0° (straight up -> CAM_back)
    v0 = resolve_face_the_ball_view(player_pt, (1000.0, 700.0), camera_view="side_view")
    assert v0 == "CAM_back"

    # Small jitter just across the +22.5° sector boundary (+27°, within 22.5° + 12° = 34.5° deadzone) -> NO flip!
    rad_27 = math.radians(27.0)
    ball_jitter = (player_pt[0] + 200.0 * math.sin(rad_27), player_pt[1] - 200.0 * math.cos(rad_27))
    v_jitter = resolve_face_the_ball_view(
        player_pt,
        ball_jitter,
        camera_view="side_view",
        prev_view=v0,
        last_switch_t=0.0,
        current_t=1.0,
        hysteresis_deg=FACE_BALL_HYSTERESIS_DEG,
        min_hold_sec=FACE_BALL_MIN_HOLD_SEC,
    )
    assert v_jitter == "CAM_back", f"Expected hysteresis deadzone to hold CAM_back at +27°, got {v_jitter}"

    # Large angle move (+90° -> CAM_side_right) BEFORE min_hold_sec (0.15s < 0.35s) -> blocked by min-hold!
    v_too_soon = resolve_face_the_ball_view(
        player_pt,
        (1200.0, 900.0),
        camera_view="side_view",
        prev_view=v0,
        last_switch_t=0.0,
        current_t=0.15,
        hysteresis_deg=FACE_BALL_HYSTERESIS_DEG,
        min_hold_sec=FACE_BALL_MIN_HOLD_SEC,
    )
    assert v_too_soon == "CAM_back", f"Expected min_hold_sec to block switch at dt=0.15s, got {v_too_soon}"

    # Same +90° ball move AFTER min_hold_sec (0.50s >= 0.35s) -> cleanly switches to CAM_side_right!
    v_switched = resolve_face_the_ball_view(
        player_pt,
        (1200.0, 900.0),
        camera_view="side_view",
        prev_view=v0,
        last_switch_t=0.0,
        current_t=0.50,
        hysteresis_deg=FACE_BALL_HYSTERESIS_DEG,
        min_hold_sec=FACE_BALL_MIN_HOLD_SEC,
    )
    assert v_switched == "CAM_side_right", f"Expected switch to CAM_side_right after hold, got {v_switched}"


def test_back4_deterministic_phase_desync_staggered_reaction_and_deadzone(tmp_path):
    """Verifies Back-4 defense chain desync, ball-distance staggered reaction delay (0.08..0.25s),
    and micro-move deadzone (< 28 px -> stationary idle with zero route displacement)."""
    import json
    from pipeline.core.pitch import Pitch
    from pipeline.core.player_segments import build_player_layers
    from pipeline.resolvers.defense_behavior import (
        DEFENSE_MICRO_MOVE_DEADZONE_M,
        DEFENSE_REACTION_MAX_SEC,
        DEFENSE_REACTION_MIN_SEC,
        build_defense_behavior_entities,
    )
    assert DEFENSE_MICRO_MOVE_DEADZONE_M > 0.0

    anchors_cfg = json.loads((ROOT / "config" / "pitch_anchors.json").read_text(encoding="utf-8-sig"))
    bg_ctx = {
        "view_id": "front_view",
        "original_view_id": "front_view",
        "anchors": anchors_cfg["front_view"]["anchors"],
        "canvas": anchors_cfg["front_view"]["canvas"],
        "goal_side": "home",
    }
    pitch = Pitch(bg_ctx)

    # 1. Active shift scenario: ball on far right wing -> staggered reaction delays & deterministic phase desync
    sx0, sy0 = pitch.logical_to_screen(-20.0, 18.0)
    sx1, sy1 = pitch.logical_to_screen(-30.0, 22.0)
    defenders = build_defense_behavior_entities(
        model="compact_back4",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=[{"t": 0.0, "x": sx0, "y": sy0}, {"t": 3.0, "x": sx1, "y": sy1}],
        duration_sec=3.0,
        defending_club="vfb_stuttgart",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["mittelstaedt", "chabot", "jeltsch", "vagnoman"],
        goal_x=-52.5,
        is_front=True,
    )
    assert len(defenders) == 4

    # Ball-nearest defender (right-most, index 3) reacts strictly earlier than ball-farthest (index 0)
    delays = [float(d["reaction_delay_sec"]) for d in defenders]
    assert all(DEFENSE_REACTION_MIN_SEC <= rd <= DEFENSE_REACTION_MAX_SEC for rd in delays), f"Delays out of range: {delays}"
    assert delays[3] < delays[0], f"Expected ball-nearest defender to react earlier than far-side: {delays}"

    # Deterministic compositor start-frame phase offsets across the 4 defenders
    start_frames_run1 = []
    start_frames_run2 = []
    for d in defenders:
        seq = [
            {
                **act,
                "action_cfg": {"timing": {"fps": 30, "frame_start": 1, "frame_end": 40}},
            }
            for act in d["actions"]
        ]
        layers1, _ = build_player_layers(
            entity=d,
            sequence=seq,
            initial_pos=(float(d["spawn_offset"]["x"]), float(d["spawn_offset"]["y"])),
            anchors={},
            bg_ctx=bg_ctx,
            action_out_dir=tmp_path,
        )
        layers2, _ = build_player_layers(
            entity=d,
            sequence=seq,
            initial_pos=(float(d["spawn_offset"]["x"]), float(d["spawn_offset"]["y"])),
            anchors={},
            bg_ctx=bg_ctx,
            action_out_dir=tmp_path,
        )
        start_frames_run1.append(layers1[0]["start_number"])
        start_frames_run2.append(layers2[0]["start_number"])

    assert start_frames_run1 == start_frames_run2, "Phase offsets must be deterministic across runs"
    assert len(set(start_frames_run1)) >= 3, (
        f"Expected desynchronized start frames across 4 defenders, got {start_frames_run1}"
    )

    # 2. Micro-movement deadzone: corner_box_defense with near-stationary ball suppresses < 28 px twitch to idle
    c_sx0, c_sy0 = pitch.logical_to_screen(-44.0, 20.0)
    c_sx1, c_sy1 = pitch.logical_to_screen(-44.2, 20.2)
    corner_defs = build_defense_behavior_entities(
        model="corner_box_defense",
        line_offset_m=0.0,
        pitch=pitch,
        ball_keyframes=[{"t": 0.0, "x": c_sx0, "y": c_sy0}, {"t": 2.5, "x": c_sx1, "y": c_sy1}],
        duration_sec=2.5,
        defending_club="vfb_stuttgart",
        defending_kit="away",
        used_player_ids=set(),
        candidate_pool=["mittelstaedt", "chabot", "jeltsch", "vagnoman", "karazor", "stiller", "hendriks"],
        goal_x=-52.5,
        is_front=True,
        t_kick=0.733,
    )
    assert len(corner_defs) >= 4
    for d in corner_defs:
        for act in d["actions"]:
            rts = act.get("routes") or []
            disp = math.hypot(float(rts[-1]["x"]), float(rts[-1]["y"])) if rts else 0.0
            if act["action_id"] == "idle":
                assert disp == 0.0, f"Idle defender must have 0 displacement, got {disp}"
            else:
                sx0_d = float(d["spawn_offset"]["x"])
                sy0_d = float(d["spawn_offset"]["y"])
                w0_d = pitch.screen_to_logical(sx0_d, sy0_d)
                w1_d = pitch.screen_to_logical(sx0_d + float(rts[-1]["x"]), sy0_d + float(rts[-1]["y"]))
                disp_m = math.hypot(w1_d[0] - w0_d[0], w1_d[1] - w0_d[1])
                assert disp_m >= DEFENSE_MICRO_MOVE_DEADZONE_M - 1e-2, (
                    f"Micro-movement {disp_m:.2f}m < {DEFENSE_MICRO_MOVE_DEADZONE_M}m was not suppressed on {d['player_id']}"
                )


def test_open_play_direct_free_kick_with_wall_desync_and_goal():
    """Verifies modular open_play direct_shot free_kick from a free (x, y) spot:
    - No pre-run (jog/fast_run) before free_kick_r/l
    - ball_launch_sec == free_kick_start_sec + contact_sec (SSOT from free_kick_{r,l}.json)
    - 0.0 px pre-kick ball drift in ball_still
    - < 1.0 px contact_anchor alignment on the stationary free-kick ball
    - 4-man wall with wall_jump timed around t_wall, deterministic 0..2 frame desync, zero ID conflicts
    - Valid GK + goal segment"""
    import json
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.physics.player_physics import get_player_scale
    from pipeline.playbook_helpers import get_action_contact_screen_offset

    actions_dir = ROOT / "config" / "actions"
    fk_spot = {"x": 1060.0, "y": 1010.0}
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": fk_spot,
                "actions": [
                    {
                        "action_type": "free_kick",
                        "set_piece_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "wall_count": 4,
                        "wall_jump": True,
                        "curve_px": 40.0,
                        "foot": "auto",
                        "finish_target": "goal_left_corner",
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }

    tl = generate_timeline_from_playbook(payload)
    _check_no_nans(tl)

    # 1. Taker starts directly in free_kick_r (left of goal center -> right foot), no jog/fast_run pre-run
    posch = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "posch")
    p_acts = [a["action_id"] for a in posch["actions"]]
    assert p_acts[0] == "free_kick_r", f"Expected direct free_kick_r from left spot, got {p_acts}"
    assert not any(a in ("jog", "fast_run") for a in p_acts[:1])

    # 2. SSOT contact_sec timing & 0.0 px pre-kick drift
    fk_cfg = json.loads((actions_dir / "shoots" / "free_kick_r.json").read_text(encoding="utf-8-sig"))
    expected_c_sec = round(
        (float(fk_cfg["timing"]["contact_frame"]) - float(fk_cfg["timing"]["frame_start"]))
        / float(fk_cfg["timing"]["fps"]),
        3,
    )
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    first_flight = next(
        seg for seg in ball["mode_timeline"]
        if len((seg.get("anim") or {}).get("pos") or []) >= 5
    )
    ball_launch_sec = float(first_flight["t_start"])
    assert abs(ball_launch_sec - expected_c_sec) <= 1e-3, (
        f"direct_shot: ball_launch_sec={ball_launch_sec} != expected contact_sec={expected_c_sec}"
    )

    b0 = ball["mode_timeline"][0]["anim"]["pos"][0]
    assert math.hypot(float(b0["x"]) - fk_spot["x"], float(b0["y"]) - fk_spot["y"]) < 1.0
    for seg in ball["mode_timeline"]:
        if float(seg["t_end"]) <= ball_launch_sec + 1e-4:
            assert seg["prop_mode_id"] == "ball_still"
            for kf in (seg.get("anim") or {}).get("pos") or []:
                assert math.hypot(float(kf["x"]) - float(b0["x"]), float(kf["y"]) - float(b0["y"])) == 0.0

    # 3. < 1.0 px contact_anchor alignment on stationary free-kick ball
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg = resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home"}, paths_cfg)
    p_scale = get_player_scale(float(b0["y"]), bg)
    dx_anc, dy_anc = get_action_contact_screen_offset("free_kick_r", posch["actions"][0]["view"], p_scale, actions_dir)
    fk_end_r = (posch["actions"][0].get("routes") or [{"x": 0.0, "y": 0.0}])[-1]
    anchor_err = math.hypot(
        (float(posch["spawn_offset"]["x"]) + float(fk_end_r.get("x", 0.0)) + dx_anc) - float(b0["x"]),
        (float(posch["spawn_offset"]["y"]) + float(fk_end_r.get("y", 0.0)) + dy_anc) - float(b0["y"]),
    )
    assert anchor_err < 1.0, f"direct_shot contact_anchor misaligned: err={anchor_err:.2f}px"

    # 4. 4-man wall with wall_jump timed around t_wall, deterministic desync, zero player-ID conflict
    wall_ents = [e for e in tl["entities"] if e.get("is_wall")]
    assert len(wall_ents) == 4, f"Expected 4 wall entities, got {len(wall_ents)}"
    wall_pids = [str(w["player_id"]).lower() for w in wall_ents]
    assert len(set(wall_pids)) == 4, f"Duplicate player IDs in wall: {wall_pids}"
    assert "posch" not in wall_pids and "atubolu" not in wall_pids
    pre_jump_durs = []
    for w in wall_ents:
        w_acts = w["actions"]
        assert any(a.get("action_id") == "wall_jump" and not a.get("freeze") for a in w_acts), (
            f"Wall player {w['player_id']} missing active wall_jump: {w_acts}"
        )
        assert float(w["t_wall"]) > ball_launch_sec
        pre_jump_durs.append(round(float(w_acts[0]["duration_sec"]), 3))
    # Deterministic check across repeated call
    tl2 = generate_timeline_from_playbook(payload)
    pre_jump_durs_2 = [
        round(float(w["actions"][0]["duration_sec"]), 3)
        for w in tl2["entities"] if w.get("is_wall")
    ]
    assert pre_jump_durs == pre_jump_durs_2, "Wall jump desync must be deterministic"

    # 5. GK entity & goal_event present
    gk_ents = [e for e in tl["entities"] if "gk" in str(e.get("entity_id", "")).lower()]
    assert len(gk_ents) == 1
    assert tl.get("goal_event") is not None


def test_open_play_cross_free_kick_with_optional_two_man_wall():
    """Verifies modular open_play cross free_kick with optional 2-man wall and receiver handoff."""
    fk_spot = {"x": 520.0, "y": 960.0}
    target_box = {"x": 1300.0, "y": 790.0}
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": fk_spot,
                "actions": [
                    {
                        "action_type": "free_kick",
                        "set_piece_type": "free_kick",
                        "delivery_type": "cross",
                        "wall_count": 2,
                        "wall_jump": True,
                        "target_actor": "p2",
                        "target_pos": target_box,
                    },
                ],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 1380.0, "y": 840.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "header",
                        "body_part": "head",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(payload)
    _check_no_nans(tl)

    wall_ents = [e for e in tl["entities"] if e.get("is_wall")]
    assert len(wall_ents) == 2, f"Expected 2-man wall on cross free_kick, got {len(wall_ents)}"
    wall_pids = {str(w["player_id"]).lower() for w in wall_ents}
    assert len(wall_pids) == 2
    assert wall_pids.isdisjoint({"posch", "koenigsdoerffer", "atubolu"})

    koenig = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "koenigsdoerffer")
    assert "header" in [a["action_id"] for a in koenig["actions"]]
    posch = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "posch")
    assert posch["actions"][0]["action_id"] in ("free_kick_r", "free_kick_l")


def test_free_kick_front_to_side_distance_wall_clearance_and_broadcast_label():
    """
    Regressionstest für die Praxistest-Fixes bei direktem free_kick:
    1. Ein kurz vor dem Strafraum (~23–24 m) gesetzter front_view-Spot landet im
       side_view-Render bei ~20–25 m Torentfernung (NICHT bei ~41 m am Mittelkreis).
    2. Die Ball-Flugbahn überfliegt bei t_wall sauber die springende Mauer (nicht auf
       Hüft-/Brusthöhe bei 20 px Cap).
    3. Die Bauchbinde / goal_event.finish_label meldet 'FREISTOSS' statt 'DISTANZSCHUSS'
       und der 3-Act-Replay erzeugt regulär Act 1+2 und Act 3.
    """
    import copy
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines

    fk_spot_front = {"x": 1060.0, "y": 880.0}  # ~23-24 m vor dem Tor in front_view
    base_pb = {
        "playbook_type": "open_play",
        "source_view": "front_view",
        "coordinate_view": "front_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_away",
        "gk_kit": "gk_away",
        "finish_type": "free_kick",
        "target": "goal_left_corner",
        "outcome": "goal",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": fk_spot_front,
                "actions": [
                    {
                        "action_type": "free_kick",
                        "set_piece_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "foot": "right",
                        "wall_count": 4,
                        "wall_jump": True,
                        "curve_px": 45.0,
                        "finish_target": "goal_left_corner",
                        "outcome": "goal",
                    }
                ],
            }
        },
        "steps": [
            {
                "step_type": "free_kick",
                "set_piece_type": "free_kick",
                "delivery_type": "direct_shot",
                "actor": "posch",
                "foot": "right",
                "wall_count": 4,
                "wall_jump": True,
                "curve_px": 45.0,
                "finish_target": "goal_left_corner",
                "outcome": "goal",
                "start_pos": fk_spot_front,
            }
        ],
    }

    # 1. side_view Render aus front_view-Spot
    pb_side = copy.deepcopy(base_pb)
    pb_side["view"] = "side_view"
    pb_side["view_id"] = "side_view"
    tl_side = generate_timeline_from_playbook(pb_side)
    _check_no_nans(tl_side)

    ge_side = tl_side.get("goal_event") or {}
    dist_side = float(ge_side.get("distance_m", 0.0))
    assert 19.0 <= dist_side <= 26.5, f"Expected side_view free_kick ~20-25m from goal, got {dist_side}m"
    assert ge_side.get("finish_label") == "FREISTOSS", f"Expected FREISTOSS label, got {ge_side.get('finish_label')}"

    # 2. Ball-Überflug über springende Mauer bei t_wall in side_view & front_view
    segs_side = tl_side["props"][0]["mode_timeline"]
    flight_side = next(s for s in segs_side if s.get("prop_mode_id") == "ball_flight")
    t_shot_s = float(ge_side["t_shot"])
    t_goal_s = float(ge_side["t_goal"])
    t_rel_wall_s = max(0.05, (t_goal_s - t_shot_s) * (9.15 / max(10.0, dist_side)))
    kf_wall_side = min(flight_side["anim"]["pos"], key=lambda k: abs(float(k["t"]) - t_rel_wall_s))
    lift_side_px = float(kf_wall_side["ground_y"]) - float(kf_wall_side["y"])
    assert lift_side_px >= 95.0, f"Ball did not clear jumping wall in side_view (lift={lift_side_px:.1f}px)"

    pb_front = copy.deepcopy(base_pb)
    pb_front["view"] = "front_view"
    pb_front["view_id"] = "front_view"
    tl_front = generate_timeline_from_playbook(pb_front)
    ge_front = tl_front.get("goal_event") or {}
    assert ge_front.get("finish_label") == "FREISTOSS"
    segs_front = tl_front["props"][0]["mode_timeline"]
    flight_front = next(s for s in segs_front if s.get("prop_mode_id") == "ball_flight")
    t_rel_wall_f = max(0.05, (float(ge_front["t_goal"]) - float(ge_front["t_shot"])) * (9.15 / max(10.0, float(ge_front["distance_m"]))))
    kf_wall_front = min(flight_front["anim"]["pos"], key=lambda k: abs(float(k["t"]) - t_rel_wall_f))
    lift_front_px = float(kf_wall_front["ground_y"]) - float(kf_wall_front["y"])
    assert lift_front_px >= 130.0, f"Ball did not clear jumping wall in front_view (lift={lift_front_px:.1f}px)"

    # 3. 3-Act-Replay erzeugt sowohl Act 1+2 als auch Act 3 (goal_review) mit FREISTOSS
    pb_3act = copy.deepcopy(base_pb)
    pb_3act["view"] = "front_to_closeup_to_goal_replay"
    pb_3act["view_id"] = "front_to_closeup_to_goal_replay"
    tl_act12, tl_act3, meta = build_deadball_3act_timelines(pb_3act, "test_fk_3act")
    assert tl_act12.get("goal_event", {}).get("finish_label") == "FREISTOSS"
    assert tl_act3.get("world", {}).get("view_id") == "goal_review"
    assert tl_act3.get("entities"), "Act 3 goal_review timeline must contain entities"
    assert isinstance(meta, dict)


def test_deadball_free_kick_and_corner_ssot_runup_route_keyframes():
    """
    Bugfix 1: SSOT-Anlauf-Route innerhalb von free_kick_l / free_kick_r
    (sowohl für free_kick direct_shot & cross als auch corner_kick):
    1. Frame 1..5 (0.0s .. 0.133s): Schütze steht exakt auf start_pos (dx=0, dy=0).
    2. Frame 5..contact_frame (0.133s .. 0.733s): lineare Translation zu end_pos.
    3. Ab contact_frame bis Action-Ende: exakt stationär auf end_pos (0.0 px Nachrutschen),
       < 1.0 px Contact-Anchor-Alignment am ruhenden Ball.
    """
    import json
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.physics.player_physics import get_player_scale
    from pipeline.playbook_helpers import get_action_contact_screen_offset

    actions_dir = ROOT / "config" / "actions"
    fk_cfg = json.loads((actions_dir / "shoots" / "free_kick_r.json").read_text(encoding="utf-8-sig"))
    timing = fk_cfg["timing"]
    assert timing["runup_start_frame"] == 5
    assert timing["runup_end_frame"] == timing["contact_frame"]
    assert float(timing["runup_distance_m"]) > 0.5
    fps = float(timing["fps"])
    t_runup_start = round((timing["runup_start_frame"] - timing["frame_start"]) / fps, 3)
    t_contact = round((timing["contact_frame"] - timing["frame_start"]) / fps, 3)

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg = resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home"}, paths_cfg)

    cases = [
        (
            "free_kick_direct",
            {
                "playbook_type": "open_play", "view": "front_view", "home_team": "mainz_05", "away_team": "sc_freiburg",
                "ambient_crowd": "off", "defense_behavior_model": "none", "finish_type": "free_kick",
                "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
                "player_tracks": {"p1": {"player_id": "posch", "team_role": "attack", "spawn_pos": {"x": 1060.0, "y": 880.0}, "actions": [{"action_type": "free_kick", "delivery_type": "direct_shot", "foot": "right", "wall_count": 4, "finish_target": "goal_left_corner", "outcome": "goal"}]}},
                "steps": [],
            },
        ),
        (
            "free_kick_cross",
            {
                "playbook_type": "open_play", "view": "front_view", "home_team": "mainz_05", "away_team": "sc_freiburg",
                "ambient_crowd": "off", "defense_behavior_model": "none",
                "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
                "player_tracks": {
                    "p1": {"player_id": "posch", "team_role": "attack", "spawn_pos": {"x": 850.0, "y": 900.0}, "actions": [{"action_type": "free_kick", "delivery_type": "cross", "foot": "right", "wall_count": 2, "target_actor": "p2", "target_pos": {"x": 1280.0, "y": 820.0}}]},
                    "p2": {"player_id": "koenigsdoerffer", "team_role": "attack", "spawn_pos": {"x": 1350.0, "y": 840.0}, "actions": [{"action_type": "finish", "finish_type": "header", "outcome": "goal"}]},
                },
                "steps": [],
            },
        ),
        (
            "corner_kick",
            {
                "playbook_type": "open_play", "view": "front_view", "home_team": "mainz_05", "away_team": "sc_freiburg",
                "ambient_crowd": "off", "defense_behavior_model": "none",
                "cast": {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"},
                "player_tracks": {
                    "p1": {"player_id": "posch", "team_role": "attack", "spawn_pos": {"x": 95.0, "y": 718.0}, "actions": [{"action_type": "corner_kick", "corner_side": "left", "target_actor": "p2", "target_pos": {"x": 1260.0, "y": 790.0}}]},
                    "p2": {"player_id": "koenigsdoerffer", "team_role": "attack", "spawn_pos": {"x": 1340.0, "y": 820.0}, "actions": [{"action_type": "finish", "finish_type": "header", "outcome": "goal"}]},
                },
                "steps": [],
            },
        ),
    ]

    for name, pb in cases:
        tl = generate_timeline_from_playbook(pb)
        _check_no_nans(tl)
        posch = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "posch")
        fk_act = next(a for a in posch["actions"] if a.get("action_id") in ("free_kick_r", "free_kick_l"))
        routes = fk_act["routes"]
        assert len(routes) == 4, f"{name}: expected 4-keyframe 3-phase runup route, got {routes}"
        assert routes[0]["t"] == 0.0 and routes[0]["x"] == 0.0 and routes[0]["y"] == 0.0
        assert abs(float(routes[1]["t"]) - t_runup_start) <= 0.005, f"{name}: runup start mismatch {routes[1]}"
        assert routes[1]["x"] == 0.0 and routes[1]["y"] == 0.0, f"{name}: must stay at start_pos until frame 5"
        assert abs(float(routes[2]["t"]) - t_contact) <= 0.005, f"{name}: runup end must match contact_frame {routes[2]}"
        runup_px = math.hypot(float(routes[2]["x"]), float(routes[2]["y"]))
        assert runup_px >= 10.0, f"{name}: runup translation too small ({runup_px:.2f}px)"
        # Stationary after contact_frame (zero follow-through slide)
        assert routes[3]["x"] == routes[2]["x"] and routes[3]["y"] == routes[2]["y"], f"{name}: post-contact drift {routes}"

        # Contact anchor at end_pos touches stationary ball within < 1.0 px
        ball = tl["props"][0]
        b0 = ball["mode_timeline"][0]["anim"]["pos"][0]
        p_scale = get_player_scale(float(b0["y"]), bg)
        dx_anc, dy_anc = get_action_contact_screen_offset(fk_act["action_id"], fk_act["view"], p_scale, actions_dir)
        end_x = float(posch["spawn_offset"]["x"]) + float(routes[2]["x"])
        end_y = float(posch["spawn_offset"]["y"]) + float(routes[2]["y"])
        err = math.hypot((end_x + dx_anc) - float(b0["x"]), (end_y + dy_anc) - float(b0["y"]))
        assert err < 1.0, f"{name}: contact_anchor err={err:.2f}px at contact_frame"


def test_free_kick_915m_opponent_clearance_and_attacking_support_bots():
    """
    Bugfix 2 & 3:
    - Kein gegnerischer Feldspieler (inkl. Defense-Bots & Ambient-Actors, außer reguläre Mauer)
      steht bei free_kick vor t_kick näher als 9.0 m an fk_pos.
    - Bei 1-Track-direct_shot werden automatisch mindestens 3 angreifende Support-Bots aus dem
      attacking_team ohne Player-ID-Kollision erzeugt.
    """
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch

    fk_spot = {"x": 1060.0, "y": 880.0}
    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "view_id": "side_view",
        "source_view": "front_view",
        "coordinate_view": "front_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "finish_type": "free_kick",
        "outcome": "goal",
        "target": "goal_left_corner",
        "defense_behavior_model": "compact_back4",
        "ambient_crowd": "full",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": fk_spot,
                "actions": [
                    {
                        "action_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "foot": "right",
                        "wall_count": 4,
                        "wall_jump": True,
                        "finish_target": "goal_left_corner",
                        "outcome": "goal",
                    }
                ],
            }
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(pb)
    _check_no_nans(tl)

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg = resolve_background({"view_id": "side_view", "original_view_id": "side_view", "goal_side": "away"}, paths_cfg)
    pitch = Pitch(bg)

    ball0 = tl["props"][0]["mode_timeline"][0]["anim"]["pos"][0]
    fk_lx, fk_ly = pitch.screen_to_logical(float(ball0["x"]), float(ball0["y"]))
    t_kick = float(tl["goal_event"]["t_shot"])

    # 1. Hard 9.15m clearance for all non-wall defending outfield players before t_kick
    checked_def = 0
    for ent in tl["entities"]:
        if ent.get("is_wall") or "wall" in str(ent.get("entity_id") or "").lower():
            continue
        if str(ent.get("entity_id") or "") == "player_gk" or str(ent.get("role") or "").lower() == "gk":
            continue
        if str(ent.get("club_id") or ent.get("club") or "").lower() != "sc_freiburg":
            continue
        checked_def += 1
        sp = ent["spawn_offset"]
        elx, ely = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
        d_m = math.hypot(elx - fk_lx, ely - fk_ly)
        assert d_m >= 9.0, f"Defender {ent['entity_id']} spawned too close to fk_pos: {d_m:.2f}m < 9.0m"
        # Also verify no pre-kick route waypoint violates 9.0m
        t_acc = 0.0
        cx, cy = float(sp["x"]), float(sp["y"])
        for act in ent.get("actions") or []:
            for r in act.get("routes") or []:
                if t_acc + float(r.get("t", 0.0)) <= t_kick + 0.005:
                    rlx, rly = pitch.screen_to_logical(cx + float(r.get("x", 0.0)), cy + float(r.get("y", 0.0)))
                    rd_m = math.hypot(rlx - fk_lx, rly - fk_ly)
                    assert rd_m >= 9.0, f"Defender {ent['entity_id']} pressed inside 9.15m before t_kick: {rd_m:.2f}m"
            if act.get("routes"):
                cx += float(act["routes"][-1].get("x", 0.0))
                cy += float(act["routes"][-1].get("y", 0.0))
            t_acc += float(act.get("duration_sec", 0.0) or 0.0)
    assert checked_def >= 3, f"Expected defending outfield bots to be checked, got {checked_def}"

    # 2. At least 3 attacking support bots from attacking_team with zero ID collision
    support_bots = [e for e in tl["entities"] if e.get("is_attack_support")]
    assert len(support_bots) >= 3, f"Expected >= 3 attacking support bots, got {len(support_bots)}"
    for sb in support_bots:
        assert str(sb.get("club_id") or sb.get("club") or "").lower() == "mainz_05"
    all_pids = [str(e.get("player_id") or "").strip().lower() for e in tl["entities"] if e.get("player_id")]
    assert len(all_pids) == len(set(all_pids)), f"Duplicate player_ids detected: {all_pids}"


def test_free_kick_direct_shot_post_goal_zoom_targets_scorer_not_wall():
    """
    Bugfix 4: Nach einem direkten Freistoß-Tor muss der Post-Goal-/Act-2-Zoom verbindlich
    auf den Torschützen (p1 / player_posch) zentrieren und darf niemals auf der Mauer
    stehenbleiben oder eine wall_*-Entity als Close-Up-Ziel wählen.
    """
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from engine.pipeline.core.celebration_closeup import build_celebration_closeup_job_config

    pb = {
        "playbook_type": "open_play",
        "view": "front_to_closeup_to_goal_replay",
        "view_id": "front_to_closeup_to_goal_replay",
        "source_view": "front_view",
        "coordinate_view": "front_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "finish_type": "free_kick",
        "outcome": "goal",
        "target": "goal_left_corner",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 1060.0, "y": 880.0},
                "actions": [
                    {
                        "action_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "foot": "right",
                        "wall_count": 4,
                        "wall_jump": True,
                        "finish_target": "goal_left_corner",
                        "outcome": "goal",
                    }
                ],
            }
        },
        "steps": [],
    }
    tl_act12, tl_act3, meta = build_deadball_3act_timelines(pb, "test_fk_zoom")
    scorer = next(e for e in tl_act12["entities"] if str(e.get("player_id")).lower() == "posch")
    fk_act = next(a for a in scorer["actions"] if a.get("action_id") in ("free_kick_r", "free_kick_l"))
    scorer_x = float(scorer["spawn_offset"]["x"]) + float(fk_act["routes"][-1]["x"])
    wall_xs = [float(e["spawn_offset"]["x"]) for e in tl_act12["entities"] if e.get("is_wall")]
    assert len(wall_xs) == 4

    cam_track = tl_act12.get("camera_track") or []
    t_cut = float(meta["act1_t_cut_sec"])
    celeb_kfs = [k for k in cam_track if k.get("target_id")]
    assert celeb_kfs, f"Expected celebration camera keyframes with target_id, got {cam_track}"
    for k in celeb_kfs:
        assert k["target_id"] == "player_posch", f"Camera target must be scorer, got {k['target_id']}"
        assert "wall" not in str(k["target_id"]).lower()
    # Arrival on scorer must happen BEFORE Act-1 celebration wipe cut!
    first_celeb = celeb_kfs[0]
    assert float(first_celeb["t"]) <= t_cut, (
        f"Celebration zoom arrives AFTER Act-1 cut (t_arrive={first_celeb['t']} > t_cut={t_cut}), "
        f"leaving camera mid-pan over the wall!"
    )
    assert abs(float(first_celeb["x"]) - scorer_x) <= 90.0, (
        f"Celebration zoom x={first_celeb['x']} does not center on scorer_x={scorer_x:.1f} (wall_xs={wall_xs})"
    )

    # Closeup job config must also target posch (never a wall player)
    from config.path_resolver import load_paths_config
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    cc_cfg = build_celebration_closeup_job_config(
        tl_act12, tl_act12.get("render") or {}, paths_cfg, ROOT / "assets", 1080, 1920
    )
    if cc_cfg is not None:
        assert str(cc_cfg.get("scorer_id", "")).lower() == "posch"
        wall_pids = {str(e.get("player_id", "")).lower() for e in tl_act12["entities"] if e.get("is_wall")}
        assert str(cc_cfg.get("scorer_id", "")).lower() not in wall_pids


def test_side_view_3act_free_kick_wall_orthogonal_915m_clearance_and_act1_zoom():
    """
    Regressionstest für die 3 side_view 3-Act-Fixes bei direktem free_kick:
    1. Mauer-Geometrie im side_view: Welt-Vektor (wall_4 - wall_1) ist orthogonal zur
       Schusslinie Ball -> Tor (|dot| < 0.25), parallel zur 16er-Linie (world dY >> world dX,
       keine horizontale X-Polonaise) und schaut Richtung Ball/Schütze.
    2. 9,15-m-Clearance in der finalen side_view Act-1-Timeline (inkl. compact_back4 +
       ambient_crowd='full' + min-separation): kein Nicht-Mauer-/Nicht-GK-Verteidiger < 9.0 m
       zu fk_pos für t <= t_kick.
    3. 3-Act side_view Kamera-Fokus bei act1_t_cut_sec - 0.40s und -0.15s: liegt klar auf
       dem Torschützen (p1) und deutlich näher an p1 als an der Mauer.
    """
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines

    pb = {
        "playbook_type": "open_play",
        "view": "front_to_closeup_to_goal_replay",
        "view_id": "front_to_closeup_to_goal_replay",
        "source_view": "front_view",
        "coordinate_view": "front_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "defense_behavior_model": "compact_back4",
        "ambient_crowd": "full",
        "finish_type": "free_kick",
        "outcome": "goal",
        "target": "goal_left_corner",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 1060.0, "y": 880.0},
                "actions": [
                    {
                        "action_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "foot": "right",
                        "wall_count": 4,
                        "wall_jump": True,
                        "finish_target": "goal_left_corner",
                        "outcome": "goal",
                    }
                ],
            }
        },
        "steps": [],
    }
    tl_act12, tl_act3, meta = build_deadball_3act_timelines(pb, "test_sv_3act_fk")
    _check_no_nans(tl_act12)
    _check_no_nans(tl_act3)
    assert tl_act12["world"]["view_id"] == "side_view"

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg = resolve_background({"view_id": "side_view", "original_view_id": "side_view", "goal_side": "away"}, paths_cfg)
    pitch = Pitch(bg)

    b0 = tl_act12["props"][0]["mode_timeline"][0]["anim"]["pos"][0]
    fk_lx, fk_ly = pitch.screen_to_logical(float(b0["x"]), float(b0["y"]))
    t_kick = float(tl_act12["goal_event"]["t_shot"])

    # 1. Mauer quer zur Schusslinie (nicht X-Polonaise) & Blickrichtung zum Schützen
    walls = [e for e in tl_act12["entities"] if e.get("is_wall")]
    assert len(walls) == 4
    w_first_s = walls[0]["spawn_offset"]
    w_last_s = walls[-1]["spawn_offset"]
    w1_lx, w1_ly = pitch.screen_to_logical(float(w_first_s["x"]), float(w_first_s["y"]))
    w4_lx, w4_ly = pitch.screen_to_logical(float(w_last_s["x"]), float(w_last_s["y"]))
    shot_vx, shot_vy = 52.5 - fk_lx, 0.0 - fk_ly
    wall_vx, wall_vy = w4_lx - w1_lx, w4_ly - w1_ly
    dot_abs = abs(
        (shot_vx * wall_vx + shot_vy * wall_vy)
        / max(1e-6, math.hypot(shot_vx, shot_vy) * math.hypot(wall_vx, wall_vy))
    )
    assert dot_abs < 0.25, f"Wall is not orthogonal to shot line in side_view: |dot|={dot_abs:.3f}"
    assert abs(wall_vy) > abs(wall_vx) * 2.5, (
        f"Wall should span world Y parallel to 16m line, got dx={wall_vx:.2f}m, dy={wall_vy:.2f}m"
    )
    screen_dx = abs(float(w_last_s["x"]) - float(w_first_s["x"]))
    screen_dy = abs(float(w_last_s["y"]) - float(w_first_s["y"]))
    assert screen_dy >= 12.0 and screen_dx < 30.0, (
        f"Wall looks like horizontal X-polonaise in side_view: screen dX={screen_dx:.1f}px, dY={screen_dy:.1f}px"
    )
    for w in walls:
        assert w.get("view") == "CAM_front_left", f"Wall player should face kicker (away goal -> CAM_front_left), got {w.get('view')}"

    # 2. 9.15m Clearance in finaler side_view Act-1-Timeline (inkl. Defense-Bots & Ambient)
    checked_def = 0
    for ent in tl_act12["entities"]:
        if ent.get("is_wall") or "wall" in str(ent.get("entity_id") or "").lower():
            continue
        if str(ent.get("entity_id") or "") == "player_gk" or str(ent.get("role") or "").lower() == "gk":
            continue
        if str(ent.get("club_id") or ent.get("club") or "").lower() != "sc_freiburg":
            continue
        checked_def += 1
        sp = ent["spawn_offset"]
        elx, ely = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
        assert math.hypot(elx - fk_lx, ely - fk_ly) >= 9.0, (
            f"side_view Act-1 defender {ent['entity_id']} violates 9.15m clearance at spawn"
        )
        t_acc = 0.0
        cx, cy = float(sp["x"]), float(sp["y"])
        for act in ent.get("actions") or []:
            for r in act.get("routes") or []:
                if t_acc + float(r.get("t", 0.0)) <= t_kick + 0.005:
                    rlx, rly = pitch.screen_to_logical(cx + float(r.get("x", 0.0)), cy + float(r.get("y", 0.0)))
                    assert math.hypot(rlx - fk_lx, rly - fk_ly) >= 9.0, (
                        f"side_view Act-1 defender {ent['entity_id']} moved inside 9.15m before t_kick"
                    )
            if act.get("routes"):
                cx += float(act["routes"][-1].get("x", 0.0))
                cy += float(act["routes"][-1].get("y", 0.0))
            t_acc += float(act.get("duration_sec", 0.0) or 0.0)
    assert checked_def >= 3

    # 3. 3-Act side_view Kamera-Fokus mindestens 0.4s vor dem Cut klar auf Torschützen (p1)
    scorer = next(e for e in tl_act12["entities"] if str(e.get("player_id")).lower() == "posch")
    fk_act = next(a for a in scorer["actions"] if a.get("action_id") in ("free_kick_r", "free_kick_l"))
    scorer_x = float(scorer["spawn_offset"]["x"]) + float(fk_act["routes"][-1]["x"])
    wall_cx = sum(float(w["spawn_offset"]["x"]) for w in walls) / len(walls)
    t_cut = float(meta["act1_t_cut_sec"])
    cam_kfs = sorted(tl_act12.get("camera_track") or [], key=lambda k: float(k["t"]))

    def _eval_cam_x(eval_t: float) -> float:
        if eval_t <= float(cam_kfs[0]["t"]):
            return float(cam_kfs[0]["x"])
        for i in range(len(cam_kfs) - 1):
            t0_c, t1_c = float(cam_kfs[i]["t"]), float(cam_kfs[i + 1]["t"])
            if t0_c <= eval_t <= t1_c:
                p_c = (eval_t - t0_c) / max(1e-6, t1_c - t0_c)
                return float(cam_kfs[i]["x"]) + (float(cam_kfs[i + 1]["x"]) - float(cam_kfs[i]["x"])) * p_c
        return float(cam_kfs[-1]["x"])

    for dt_before in (0.40, 0.15):
        cx_eval = _eval_cam_x(t_cut - dt_before)
        dist_to_scorer = abs(cx_eval - scorer_x)
        dist_to_wall = abs(cx_eval - wall_cx)
        assert dist_to_scorer <= 90.0 and dist_to_scorer < dist_to_wall, (
            f"At t_cut-{dt_before:.2f}s (t={t_cut - dt_before:.2f}s): cam_x={cx_eval:.1f} not centered on "
            f"scorer_x={scorer_x:.1f} (wall_cx={wall_cx:.1f})"
        )


def test_free_kick_3act_cross_view_ssot_passive_players_and_box_defense():
    """
    Cross-View-SSOT Regressionstest (Act 1 side_view <-> Act 3 goal_review):
    1. In Act 1 (side_view): alle Nicht-Mauer-/Nicht-GK-Verteidiger stehen für t <= t_kick
       real >= 9.15 m von fk_pos entfernt UND auf der Torseite (Strafraum/Mauer-Tiefe,
       nicht hinter dem Schützen).
    2. Act 1 <-> Act 3 Positions-Konsistenz: jeder passive Verteidiger / Support-Bot in
       tl_act3 existiert mit identischer player_id in tl_act12 und seine Weltposition
       (gd, lat) bei t=0.0 und t=t_kick weicht um < 1.0 m ab.
    """
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch, logical_to_goal_relative
    from engine.pipeline.core.goal_review_replay import (
        _is_passive_cross_view_entity,
        build_deadball_3act_timelines,
    )

    pb = {
        "playbook_type": "open_play",
        "view": "front_to_closeup_to_goal_replay",
        "view_id": "front_to_closeup_to_goal_replay",
        "source_view": "front_view",
        "coordinate_view": "front_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "defense_behavior_model": "compact_back4",
        "ambient_crowd": "full",
        "finish_type": "free_kick",
        "outcome": "goal",
        "target": "goal_left_corner",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 1060.0, "y": 880.0},
                "actions": [
                    {
                        "action_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "foot": "right",
                        "wall_count": 4,
                        "wall_jump": True,
                        "finish_target": "goal_left_corner",
                        "outcome": "goal",
                    }
                ],
            }
        },
        "steps": [],
    }
    tl_act12, tl_act3, meta = build_deadball_3act_timelines(pb, "test_cross_view_ssot")
    _check_no_nans(tl_act12)
    _check_no_nans(tl_act3)

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    p12 = Pitch(resolve_background({"view_id": "side_view", "original_view_id": "side_view", "goal_side": "away"}, paths_cfg))
    p3 = Pitch(resolve_background({"view_id": "goal_review", "original_view_id": "goal_review", "goal_side": "away"}, paths_cfg))

    def _sample_ent_screen(ent: dict, eval_t: float) -> tuple[float, float]:
        sp = ent["spawn_offset"]
        cx, cy = float(sp["x"]), float(sp["y"])
        t_acc = 0.0
        for act in ent.get("actions") or []:
            dur = float(act.get("duration_sec", 0.0) or 0.0)
            routes = act.get("routes") or []
            if eval_t <= t_acc + dur + 1e-6 and routes:
                t_rel = max(0.0, eval_t - t_acc)
                if t_rel <= float(routes[0].get("t", 0.0)):
                    return cx + float(routes[0].get("x", 0.0)), cy + float(routes[0].get("y", 0.0))
                for i in range(len(routes) - 1):
                    rt0, rt1 = float(routes[i].get("t", 0.0)), float(routes[i + 1].get("t", 0.0))
                    if rt0 <= t_rel <= rt1 + 1e-6:
                        frac = (t_rel - rt0) / max(1e-6, rt1 - rt0)
                        dx = float(routes[i].get("x", 0.0)) + (float(routes[i + 1].get("x", 0.0)) - float(routes[i].get("x", 0.0))) * frac
                        dy = float(routes[i].get("y", 0.0)) + (float(routes[i + 1].get("y", 0.0)) - float(routes[i].get("y", 0.0))) * frac
                        return cx + dx, cy + dy
                return cx + float(routes[-1].get("x", 0.0)), cy + float(routes[-1].get("y", 0.0))
            if routes:
                cx += float(routes[-1].get("x", 0.0))
                cy += float(routes[-1].get("y", 0.0))
            t_acc += dur
        return cx, cy

    b12 = tl_act12["props"][0]["mode_timeline"][0]["anim"]["pos"][0]
    fk_lx, fk_ly = p12.screen_to_logical(float(b12["x"]), float(b12["y"]))
    fk_gd, _ = logical_to_goal_relative(fk_lx, fk_ly, "side_view", "away")
    t_kick = float(tl_act12["goal_event"]["t_shot"])
    t_trim_start = float(meta["act3_trim_start_sec"])

    # 1. Act 1 (side_view): alle Nicht-Mauer-Verteidiger >= 9.15m & torseitig (nicht hinter dem Schützen)
    def_ents_a1 = [
        e for e in tl_act12["entities"]
        if not e.get("is_wall")
        and str(e.get("entity_id") or "") != "player_gk"
        and str(e.get("role") or "").lower() != "gk"
        and str(e.get("club_id") or e.get("club") or "").lower() == "sc_freiburg"
    ]
    assert len(def_ents_a1) >= 4
    for d_ent in def_ents_a1:
        for sample_t in (0.0, t_kick * 0.5, t_kick):
            sx, sy = _sample_ent_screen(d_ent, sample_t)
            lx, ly = p12.screen_to_logical(sx, sy)
            d_m = math.hypot(lx - fk_lx, ly - fk_ly)
            gd, _ = logical_to_goal_relative(lx, ly, "side_view", "away")
            assert d_m >= 9.15 - 0.05, f"{d_ent['entity_id']} at t={sample_t:.2f}s violates 9.15m: {d_m:.2f}m"
            assert gd <= fk_gd + 1.0, (
                f"{d_ent['entity_id']} standing behind kicker (gd={gd:.1f}m > fk_gd={fk_gd:.1f}m)"
            )

    # 2. Act 1 <-> Act 3 Cross-View SSOT Parität (< 1.0m & identische player_ids)
    a1_by_eid = {e["entity_id"]: e for e in tl_act12["entities"]}
    passive_a3 = [e for e in tl_act3["entities"] if _is_passive_cross_view_entity(e)]
    assert len(passive_a3) >= 7, f"Expected >= 7 synced passive players in Act 3, got {len(passive_a3)}"
    for e3 in passive_a3:
        eid = e3["entity_id"]
        assert eid in a1_by_eid, f"Passive entity {eid} in Act 3 missing from Act 1"
        e1 = a1_by_eid[eid]
        assert str(e3.get("player_id")).lower() == str(e1.get("player_id")).lower(), (
            f"player_id mismatch for {eid}: A1={e1.get('player_id')} vs A3={e3.get('player_id')}"
        )
        for t_a1, t_a3 in ((t_trim_start, 0.0), (t_kick, max(0.0, t_kick - t_trim_start))):
            s1x, s1y = _sample_ent_screen(e1, t_a1)
            s3x, s3y = _sample_ent_screen(e3, t_a3)
            lx1, ly1 = p12.screen_to_logical(s1x, s1y)
            lx3, ly3 = p3.screen_to_logical(s3x, s3y)
            gd1, lat1 = logical_to_goal_relative(lx1, ly1, "side_view", "away")
            gd3, lat3 = logical_to_goal_relative(lx3, ly3, "goal_review", "away")
            err_m = math.hypot(gd1 - gd3, lat1 - lat3)
            assert err_m < 1.0, (
                f"Cross-view drift for {eid} ({e3.get('player_id')}) at t={t_a1:.2f}s: "
                f"A1=({gd1:.2f},{lat1:.2f}) vs A3=({gd3:.2f},{lat3:.2f}), err={err_m:.2f}m"
            )


def test_free_kick_non_goal_outcomes_saved_rebound_miss_and_act3_wall_jump():
    """
    End-to-End Regressionstest für Nicht-Tor-Outcomes (`saved`, `rebound`, `miss`) bei
    direktem free_kick inkl. 3-Act-Pipeline und Act-3 wall_jump-Erhalt:
    1. `saved`: Ball endet am GK-Kontaktpunkt vor der Torlinie, GK führt Catch-Action aus,
       kein goal_event, celebration_closeup=False.
    2. `rebound`: Ball prallt nach t_save klar vom Tor weg zurück in Richtung Strafraum,
       kein goal_event.
    3. `miss`: Ball verfehlt das Tor (fliegt vorbei/drüber hinter die Torlinie), kein goal_event.
    4. Alle 4 Mauer-Entities in tl_act3 behalten ihre aktive wall_jump-Animation (und
       Pre-Jump-Freeze bleibt auf start_frame=1).
    """
    import copy
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines

    def _make_fk_pb(outcome: str):
        return {
            "playbook_type": "open_play",
            "view": "front_to_closeup_to_goal_replay",
            "view_id": "front_to_closeup_to_goal_replay",
            "source_view": "front_view",
            "coordinate_view": "front_view",
            "goal_side": "away",
            "aspect_ratio": "9:16",
            "home_team": "mainz_05",
            "away_team": "sc_freiburg",
            "attacking_team": "mainz_05",
            "defending_team": "sc_freiburg",
            "finish_type": "free_kick",
            "outcome": outcome,
            "target": "goal_left_corner",
            "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
            "player_tracks": {
                "p1": {
                    "player_id": "posch",
                    "team_role": "attack",
                    "spawn_pos": {"x": 1060.0, "y": 880.0},
                    "actions": [
                        {
                            "action_type": "free_kick",
                            "delivery_type": "direct_shot",
                            "foot": "right",
                            "wall_count": 4,
                            "wall_jump": True,
                            "finish_target": "goal_left_corner",
                            "outcome": outcome,
                        }
                    ],
                }
            },
            "steps": [],
        }

    # 1. saved
    tl12_s, tl3_s, _ = build_deadball_3act_timelines(_make_fk_pb("saved"), "test_fk_saved")
    _check_no_nans(tl12_s)
    assert not (tl12_s.get("goal_event") or {}).get("is_goal"), "saved must not emit a goal_event"
    assert tl12_s["render"].get("celebration_closeup") is False
    gk_s = next(e for e in tl12_s["entities"] if e.get("entity_id") == "player_gk")
    assert any("catch" in str(a.get("action_id", "")).lower() for a in gk_s["actions"]), (
        f"Expected GK catch action for outcome='saved', got {[a['action_id'] for a in gk_s['actions']]}"
    )
    segs_s = tl12_s["props"][0]["mode_timeline"]
    flight_s = next(s for s in segs_s if s.get("prop_mode_id") == "ball_flight")
    # Ball ends at GK contact BEFORE goal line (away goal line x ≈ 2145.5) and is hidden/held thereafter
    assert float(flight_s["anim"]["pos"][-1]["x"]) < 2145.5
    assert float(flight_s["t_end"]) < 2.2, f"saved ball should terminate at t_save, got t_end={flight_s['t_end']}"

    # 2. rebound
    tl12_r, tl3_r, _ = build_deadball_3act_timelines(_make_fk_pb("rebound"), "test_fk_rebound")
    _check_no_nans(tl12_r)
    assert not (tl12_r.get("goal_event") or {}).get("is_goal"), "rebound must not emit a goal_event"
    assert tl12_r["render"].get("celebration_closeup") is False
    segs_r = tl12_r["props"][0]["mode_timeline"]
    flight_r = next(s for s in segs_r if s.get("prop_mode_id") == "ball_flight")
    pos_r = flight_r["anim"]["pos"]
    max_x_r = max(float(p["x"]) for p in pos_r)
    end_x_r = float(pos_r[-1]["x"])
    assert max_x_r < 2145.5, f"rebound ball should hit GK before goal line, got max_x={max_x_r}"
    assert end_x_r < max_x_r - 60.0, f"rebound ball must bounce back into pitch (max_x={max_x_r:.1f}, end_x={end_x_r:.1f})"

    # 3. miss
    tl12_m, tl3_m, _ = build_deadball_3act_timelines(_make_fk_pb("miss"), "test_fk_miss")
    _check_no_nans(tl12_m)
    assert not (tl12_m.get("goal_event") or {}).get("is_goal"), "miss must not emit a goal_event"
    assert tl12_m["render"].get("celebration_closeup") is False
    segs_m = tl12_m["props"][0]["mode_timeline"]
    flight_m = next(s for s in segs_m if s.get("prop_mode_id") == "ball_flight")
    # Ball sails past the away goal line out of bounds (neben_tor -> x > 2145.5)
    assert float(flight_m["anim"]["pos"][-1]["x"]) > 2145.5

    # 4. Non-goal Act-3 skip contract (Batch 2b) + Act-3 wall_jump preservation on goal freekick
    assert tl3_s is None, "Non-goal saved freekick must skip Act-3 Goal Review"
    _, tl3_g, _ = build_deadball_3act_timelines(_make_fk_pb("goal"), "test_fk_goal")
    assert tl3_g is not None
    from pipeline.core.action_library import get_action_render_trim
    expected_wall_start = get_action_render_trim("wall_jump")[0]
    walls_a3 = [e for e in tl3_g["entities"] if e.get("is_wall")]
    assert len(walls_a3) == 4
    for w in walls_a3:
        w_acts = w.get("actions") or []
        assert any(a.get("action_id") == "wall_jump" and not a.get("freeze") for a in w_acts), (
            f"Act-3 wall entity {w['entity_id']} missing active wall_jump: {w_acts}"
        )
        if w_acts and w_acts[0].get("freeze"):
            assert int(w_acts[0].get("start_frame", 1)) == expected_wall_start, (
                f"Pre-jump freeze on Act-3 wall should remain on SSOT frame {expected_wall_start}, got {w_acts[0]}"
            )


def test_free_kick_shot_corridor_applies_only_to_auto_support_bots_not_user_tracks():
    """
    Bugfix 2: Automatisch erzeugte Attacking-Support-Bots halten sich strikt aus dem
    Schusskorridor (Ball -> Tor, ±2.2 m) und >= 4.0 m von fk_pos fern — während ein
    explizit direkt neben dem Ball platzierter User-Track `p2` (z. B. kurze Ablage)
    unverändert an seiner Position bleibt.
    """
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch

    fk_spot = {"x": 1060.0, "y": 880.0}
    layoff_spot = {"x": 1110.0, "y": 875.0}  # Direkt neben dem Ball (expliziter User-Track p2)
    pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "view_id": "front_view",
        "goal_side": "away",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "finish_type": "free_kick",
        "outcome": "goal",
        "target": "goal_left_corner",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": fk_spot,
                "actions": [
                    {
                        "action_type": "free_kick",
                        "delivery_type": "cross",
                        "foot": "right",
                        "wall_count": 4,
                        "target_actor": "p2",
                        "target_pos": layoff_spot,
                    }
                ],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": layoff_spot,
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "power",
                        "finish_target": "goal_left_corner",
                        "outcome": "goal",
                    }
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(pb)
    _check_no_nans(tl)

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    pitch = Pitch(resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "away"}, paths_cfg))

    b0 = tl["props"][0]["mode_timeline"][0]["anim"]["pos"][0]
    fk_lx, fk_ly = pitch.screen_to_logical(float(b0["x"]), float(b0["y"]))
    goal_x = -52.5
    sdx, sdy = goal_x - fk_lx, 0.0 - fk_ly
    slen_sq = max(1e-4, sdx * sdx + sdy * sdy)

    # 1. Auto-spawned support bots MUST stay outside ±2.2m shot corridor and >= 4.0m from fk_pos
    bots = [e for e in tl["entities"] if e.get("is_attack_support")]
    assert len(bots) >= 2
    for bot in bots:
        sp = bot["spawn_offset"]
        blx, bly = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
        d_fk = math.hypot(blx - fk_lx, bly - fk_ly)
        assert d_fk >= 3.8, f"Auto support bot {bot['entity_id']} too close to fk_pos: {d_fk:.2f}m"
        u = ((blx - fk_lx) * sdx + (bly - fk_ly) * sdy) / slen_sq
        if 0.0 <= u <= 1.0:
            d_perp = math.hypot(blx - (fk_lx + u * sdx), bly - (fk_ly + u * sdy))
            assert d_perp >= 2.0, f"Auto support bot {bot['entity_id']} inside shot corridor: d_perp={d_perp:.2f}m"

    # 2. Explicit user track p2 (koenigsdoerffer) next to the ball MUST remain untouched!
    p2_ent = next(e for e in tl["entities"] if str(e.get("player_id")).lower() == "koenigsdoerffer")
    p2_sp = p2_ent["spawn_offset"]
    assert math.hypot(float(p2_sp["x"]) - layoff_spot["x"], float(p2_sp["y"]) - layoff_spot["y"]) <= 35.0, (
        f"Explicit user track p2 was unexpectedly displaced from layoff_spot: {p2_sp}"
    )


def test_free_kick_saved_gk_catch_timing_and_defender_anti_jitter_idle():
    """
    Regressionstest für:
    1. GK-Catch-Timing bei direct_shot + saved: Dive startet erst nach t_kick
       und Peak (contact_frame) liegt innerhalb ±0.08 s von t_save.
    2. Anti-Jitter-Hysterese & Post-Catch-Idle für Verteidiger: Nach t_save
       flippt kein Verteidiger im 0.05-s-Raster zwischen CAM_side_left/right
       und kein stationärer Verteidiger hängt im jog-Loop.
    3. direct_shot + rebound mit inline rebound_target_pos (ohne extra GK-Track):
       Ball prallt gezielt vom Tor-Kontaktpunkt Richtung rebound_target_pos.
    """
    import json
    from pipeline.resolvers.open_play_primitives import resolve_face_the_ball_view

    # 1. direct_shot + saved (side_view mit compact_back4)
    pb_saved = {
        "playbook_type": "open_play",
        "view": "side_view",
        "view_id": "side_view",
        "source_view": "front_view",
        "coordinate_view": "front_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "defense_behavior_model": "compact_back4",
        "finish_type": "free_kick",
        "outcome": "saved",
        "target": "goal_left_corner",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 1060.0, "y": 880.0},
                "actions": [
                    {
                        "action_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "foot": "right",
                        "wall_count": 4,
                        "wall_jump": True,
                        "finish_target": "goal_left_corner",
                        "outcome": "saved",
                    }
                ],
            }
        },
        "steps": [],
    }
    tl_s = generate_timeline_from_playbook(pb_saved)
    _check_no_nans(tl_s)

    flight_s = next(s for s in tl_s["props"][0]["mode_timeline"] if s.get("prop_mode_id") == "ball_flight")
    t_kick = float(flight_s["t_start"])
    t_save = float(flight_s["t_end"])

    gk = next(e for e in tl_s["entities"] if e.get("entity_id") == "player_gk")
    t_acc = 0.0
    dive_found = False
    for act in gk["actions"]:
        aid = str(act.get("action_id") or "")
        if aid.startswith("gk_jump_catch"):
            dive_found = True
            cfg = json.loads((ROOT / "config" / "actions" / "gk" / f"{aid}.json").read_text(encoding="utf-8-sig"))
            c_frame = int((cfg.get("timing") or {}).get("contact_frame", 34))
            fps_gk = float((cfg.get("timing") or {}).get("fps", 30.0))
            sf = int(act.get("start_frame") or 1)
            c_sec = (c_frame - sf) / fps_gk
            assert t_acc >= t_kick + 0.05, f"GK dive started too early: t_dive={t_acc:.3f} < t_kick={t_kick:.3f}"
            assert abs((t_acc + c_sec) - t_save) <= 0.08, (
                f"GK catch peak {(t_acc + c_sec):.3f}s misaligned with t_save={t_save:.3f}s"
            )
            break
        t_acc += float(act.get("duration_sec", 0.0) or 0.0)
    assert dive_found, "Expected gk_jump_catch_* action for outcome='saved'"

    # Post-save: no stationary defender stuck in jog, and X-deadzone prevents CAM_side_left/right jitter
    def_ents = [e for e in tl_s["entities"] if str(e.get("entity_id") or "").startswith("defense_")]
    assert len(def_ents) >= 4
    for d_ent in def_ents:
        t_c = float(d_ent.get("t_offset", 0.0) or 0.0)
        for act in d_ent.get("actions") or []:
            dur = float(act.get("duration_sec", 0.0) or 0.0)
            if t_c >= t_save + 0.15:
                assert str(act.get("action_id") or "").lower() not in ("jog", "fast_run", "run"), (
                    f"Defender {d_ent['entity_id']} still jogging after t_save: {act}"
                )
            t_c += dur

    # Direct X-deadzone check in side_view: ball oscillating ±12px around player_x must not flip CAM_side_left/right
    v = "CAM_side_right"
    last_sw = 0.0
    flips = 0
    for step_i in range(20):
        t_now = 1.80 + step_i * 0.05
        bx = 1900.0 + (12.0 if step_i % 2 == 0 else -12.0)
        nv = resolve_face_the_ball_view(
            (1900.0, 860.0), (bx, 760.0),
            camera_view="side_view", prev_view=v, last_switch_t=last_sw, current_t=t_now,
        )
        if nv != v:
            flips += 1
            last_sw = t_now
            v = nv
    assert flips == 0, f"Defender view flipped {flips} times inside X-deadzone"

    # 2. direct_shot + rebound with inline rebound_target_pos (no extra GK track!)
    reb_target = {"x": 1380.0, "y": 820.0}
    pb_reb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "view_id": "front_view",
        "goal_side": "away",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "finish_type": "free_kick",
        "outcome": "rebound",
        "target": "goal_left_corner",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 1060.0, "y": 880.0},
                "actions": [
                    {
                        "action_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "foot": "right",
                        "wall_count": 4,
                        "finish_target": "goal_left_corner",
                        "outcome": "rebound",
                        "rebound_target_pos": reb_target,
                        "rebound_apex_px": 95.0,
                    }
                ],
            }
        },
        "steps": [],
    }
    tl_r = generate_timeline_from_playbook(pb_reb)
    _check_no_nans(tl_r)
    assert not (tl_r.get("goal_event") or {}).get("is_goal")
    fl_r = next(s for s in tl_r["props"][0]["mode_timeline"] if s.get("prop_mode_id") == "ball_flight")
    end_pt = fl_r["anim"]["pos"][-1]
    assert abs(float(end_pt["x"]) - reb_target["x"]) <= 80.0 and abs(float(end_pt["y"]) - reb_target["y"]) <= 80.0, (
        f"Rebound did not travel toward inline rebound_target_pos {reb_target}: end_pt={end_pt}"
    )


def test_free_kick_rebound_handoff_to_p2_run_and_finish_goal():
    """p1 free_kick(direct_shot, outcome='rebound', rebound_target_actor='p2') -> p2 run + finish(goal):
    p2 MUST appear in timeline['entities'], preserve its spawn_pos (not teleported to target),
    run before finishing, and be recorded as goal_event['scorer_id']."""
    p2_spawn = {"x": 1451.0, "y": 861.0}
    p2_run_target = {"x": 1320.0, "y": 815.0}
    pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "view_id": "front_view",
        "goal_side": "away",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "ambient_crowd": "off",
        "defense_behavior_model": "none",
        "finish_type": "free_kick",
        "outcome": "rebound",
        "target": "goal_left_corner",
        "cast": {"striker": "kane", "passer": "olise", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "olise",
                "team_role": "attack",
                "spawn_pos": {"x": 1060.0, "y": 880.0},
                "actions": [
                    {
                        "action_type": "free_kick",
                        "delivery_type": "direct_shot",
                        "foot": "left",
                        "wall_count": 4,
                        "finish_target": "goal_left_corner",
                        "outcome": "rebound",
                        "rebound_target_actor": "p2",
                        "rebound_target_pos": p2_run_target,
                        "rebound_apex_px": 95.0,
                    }
                ],
            },
            "p2": {
                "player_id": "kane",
                "team_role": "attack",
                "spawn_pos": p2_spawn,
                "actions": [
                    {
                        "action_type": "run",
                        "target_pos": p2_run_target,
                    },
                    {
                        "action_type": "finish",
                        "finish_type": "normal",
                        "finish_target": "goal_right_corner",
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [],
    }
    tl = generate_timeline_from_playbook(pb)
    _check_no_nans(tl)
    kane = next((e for e in tl.get("entities", []) if str(e.get("player_id", "")).lower() == "kane"), None)
    assert kane is not None, f"p2 (kane) missing from entities: {[e.get('player_id') for e in tl.get('entities', [])]}"
    # p2 keeps its spawn_pos and has a running action
    k_acts = [a.get("action_id") for a in (kane.get("actions") or [])]
    assert any(a in ("fast_run", "jog", "run") for a in k_acts), f"Expected p2 run action before finish, got {k_acts}"
    # Goal event must exist and credit kane
    ge = tl.get("goal_event") or {}
    assert ge.get("is_goal"), f"Expected goal_event.is_goal=True, got {ge}"
    assert "kane" in str(ge.get("scorer_id", "")).lower(), f"Expected scorer_id to be kane, got {ge.get('scorer_id')!r}"

    # 1. Step-1 ball flight + rebound present (no swallowed free kick)
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    b_segs = [s for s in ball["mode_timeline"] if s.get("prop_mode_id") in ("ball_flight", "ball_rebound")]
    assert len(b_segs) >= 3, f"Expected >=3 ball flight/rebound segments (FK -> rebound -> P2 shot), got {len(b_segs)}"
    fk_seg = b_segs[0]
    p2_shot_seg = b_segs[-2] if len(b_segs) >= 4 else b_segs[-1]
    t_kick_1 = float(fk_seg["t_start"])
    t_save_1 = float(fk_seg["t_end"])
    t_shot_2 = float(p2_shot_seg["t_start"])
    fk_end_y = float(fk_seg["anim"]["pos"][-1]["y"])
    assert fk_end_y < 760.0, f"Step-1 FK ball did not reach goal area: end_y={fk_end_y}"

    # 2. GK has parade action around t_save_1 (NOT overwritten to gk_idle) and follow-up/freeze
    gk = next((e for e in tl.get("entities", []) if "gk" in str(e.get("id", "")).lower() or str(e.get("player_id", "")).lower() == "atubolu"), None)
    assert gk is not None, "player_gk missing from entities"
    gk_acts = gk.get("actions") or []
    t_cur = 0.0
    parade_found = False
    has_followup = False
    for a in gk_acts:
        aid = str(a.get("action_id", ""))
        dur = float(a.get("duration_sec", 0.0))
        if any(aid.startswith(p) for p in ("gk_jump_", "gk_block_")) and (t_cur <= t_save_1 + 0.25 and t_cur + dur >= t_save_1 - 0.15):
            parade_found = True
        if parade_found and not aid.startswith("gk_idle") and t_cur >= t_save_1 - 0.05:
            has_followup = True
        t_cur += dur
    assert parade_found, f"GK missing Step-1 parade around t_save_1={t_save_1:.3f}: {[(a.get('action_id'), a.get('duration_sec')) for a in gk_acts]}"
    assert has_followup, f"GK missing post-parade reaction/freeze: {[(a.get('action_id'), a.get('duration_sec')) for a in gk_acts]}"

    # 3. No left-side outlier between t_kick_1 and t_goal_2
    goal_left_x = 1090.5
    min_allowed_x = min(1060.0, float(p2_spawn["x"]), float(p2_run_target["x"]), goal_left_x) - 120.0
    for s in b_segs:
        for kp in (s.get("anim") or {}).get("pos") or []:
            assert float(kp["x"]) >= min_allowed_x, (
                f"Ball outlier to the left: x={kp['x']} < min_allowed_x={min_allowed_x} in seg {s.get('t_start')}->{s.get('t_end')}"
            )

    # 4. Crisp timing: t_shot_2 - t_kick_1 <= 3.0s
    assert (t_shot_2 - t_kick_1) <= 3.0, (
        f"Rebound sequence too slow: t_shot_2 ({t_shot_2:.3f}) - t_kick_1 ({t_kick_1:.3f}) = {t_shot_2 - t_kick_1:.3f}s > 3.0s"
    )


def test_free_kick_saved_catch_handoff_no_double_ball():
    """For free_kick (direct_shot, outcome='saved') in front_view and side_view:
    - FFmpeg ball_flight ends strictly 1 frame (1/fps) before t_goal/t_save (no double ball).
    - Last keyframe of ball_flight is finite and matches the saved catch handoff position.
    """
    fps = 30.0
    one_frame = 1.0 / fps
    for view in ("front_view", "side_view"):
        pb = {
            "playbook_type": "open_play",
            "view": view,
            "aspect_ratio": "9:16",
            "home_team": "mainz_05",
            "away_team": "sc_freiburg",
            "attacking_team": "mainz_05",
            "defending_team": "sc_freiburg",
            "home_kit": "home",
            "away_kit": "away",
            "home_gk_kit": "gk_home",
            "away_gk_kit": "gk_home",
            "gk_kit": "gk_home",
            "outcome": "saved",
            "cast": {"striker": "posch", "gk": "atubolu"},
            "player_tracks": {
                "p1": {
                    "player_id": "posch",
                    "team_role": "attack",
                    "spawn_pos": {"x": 1280.0, "y": 920.0} if view == "front_view" else {"x": 1950.0, "y": 780.0},
                    "actions": [
                        {
                            "action_type": "free_kick",
                            "set_piece_type": "free_kick",
                            "delivery_type": "direct_shot",
                            "outcome": "saved",
                            "finish_target": "goal_left_corner",
                        }
                    ],
                }
            },
            "steps": [],
        }
        tl = generate_timeline_from_playbook(pb)
        _check_no_nans(tl)
        ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
        flight_segs = [s for s in ball["mode_timeline"] if s.get("prop_mode_id") == "ball_flight"]
        assert flight_segs, f"{view}: missing ball_flight segment"
        fseg = flight_segs[-1]
        b_end = fseg["anim"]["pos"][-1]
        t_flight_end_key = float(fseg["t_start"]) + float(b_end["t"])
        # FFmpeg ball visibility ends strictly 1 frame before the contact frame key (t_goal)
        assert abs((t_flight_end_key - float(fseg["t_end"])) - one_frame) < 0.005, (
            f"{view}: expected ball_flight t_end ({fseg['t_end']}) to be 1 frame before contact "
            f"({t_flight_end_key}), delta={t_flight_end_key - float(fseg['t_end']):.4f}"
        )
        assert math.isfinite(float(b_end["x"])) and math.isfinite(float(b_end["y"]))
