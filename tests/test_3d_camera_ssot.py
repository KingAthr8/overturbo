#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests fuer Schritt 2 des 3D-Kamera-SSOT-Umbaus:
  1. 3D-Kameraprojektion (`front_view`, `goal_review` via `config/cameras.json`) vs. `side_view` (Homographie)
  2. Unclamped Perspektiv-Scale hinter der 16m-Linie in `goal_review`
  3. Cross-View-Konsistenz zwischen Akt 1 (`front_view`) und Akt 3 (`goal_review`) beim Freistoss:
     - identische Welt-Meter-Positionen (Ball, Schuetze, 4er-Mauer bei 9.15 m, Ambients)
     - identischer 3D-Ballzielpunkt & view-invariante 3D-Flugbahn
     - `t_trim_start <= t_kick - 0.30`
"""

import copy
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))


def test_3d_camera_pitch_roundtrip_and_side_view_untouched():
    from pipeline.core.pitch import get_pitch_for_view

    for view_id in ("front_view", "goal_review"):
        pitch = get_pitch_for_view(view_id, "home")
        assert pitch.use_3d_camera is True
        assert pitch.goal_mesh is not None

        for lx, ly in [(-52.5, 0.0), (-47.0, 9.16), (-41.5, 0.0), (-36.0, -5.0), (-30.0, 3.5)]:
            sx, sy, ppm = pitch.project_world_to_screen(lx, ly, 0.0)
            assert ppm > 40.0
            rx, ry = pitch.screen_to_logical(sx, sy)
            assert abs(rx - lx) < 1e-3
            assert abs(ry - ly) < 1e-3

    side_pitch = get_pitch_for_view("side_view", "home")
    assert side_pitch.use_3d_camera is False


def test_unclamped_perspective_scale_behind_16m_in_goal_review():
    from pipeline.core.background import resolve_background
    from pipeline.physics.player_physics import get_player_scale
    from pipeline.physics.ball_physics import get_ball_scale
    from ffmpeg_expr import build_scale_from_y_expr
    from config.path_resolver import load_paths_config

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background({"view_id": "goal_review", "goal_side": "away"}, paths_cfg)
    bg_ctx["paths_cfg"] = paths_cfg

    # 16m-Linie liegt bei ~1014 px, 20m hinter der 16er-Linie bei ~1220 px
    scale_16m = get_player_scale(1006.5, bg_ctx)
    scale_20m = get_player_scale(1220.0, bg_ctx)
    assert scale_20m > scale_16m, f"Expected scale_20m > scale_16m, got {scale_20m} <= {scale_16m}"

    ball_16m = get_ball_scale(1006.5, bg_ctx)
    ball_20m = get_ball_scale(1220.0, bg_ctx)
    assert ball_20m > ball_16m, f"Expected ball_20m > ball_16m, got {ball_20m} <= {ball_16m}"

    # Auch FFmpeg scale_from_y darf hinter y=1006.5 nicht clampen
    proj_cfg = bg_ctx["player_projection"]
    assert proj_cfg.get("unclamped_near") is True
    expr_16m = float(build_scale_from_y_expr("1006.5", proj_cfg, "1.0"))
    expr_20m = float(build_scale_from_y_expr("1220.0", proj_cfg, "1.0"))
    assert expr_20m > expr_16m


def test_freekick_act1_vs_act3_world_parity_and_trim():
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.pitch import get_pitch_for_view

    pb = {
        "playbook_type": "freekick",
        "delivery_type": "direct_shot",
        "view": "front_to_closeup_to_goal_replay",
        "source_view": "front_view",
        "goal_side": "away",
        "is_away_goal": True,
        "click_x": 1443.0,
        "click_y": 848.0,
        "target": "goal_right_corner",
        "ball_trajectory": "curveshoot",
        "shooter_foot": "left",
        "is_goal": True,
        "ambient_crowd": "full",
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "attacking_team": "hamburger_sv",
        "defending_team": "werder_bremen",
        "home_kit": "home",
        "away_kit": "home",
        "gk_kit": "gk_home",
        "cast": {
            "shooter": "daka",
            "gk": "hein",
            "wall": ["bornauw", "omari", "ouahdi", "adeline"],
        },
        "match_context": {
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "home_score": 1,
            "away_score": 0,
            "time_str": "24:00",
        },
    }

    tl12, tl3, meta = build_deadball_3act_timelines(copy.deepcopy(pb), "test_fk_ssot", "stylized")

    wp1 = tl12["world_positions"]
    wp3 = tl3["world_positions"]

    # 1. Identische Welt-Meter-Positionen fuer Ball, Schuetze und 4er-Mauer
    assert abs(wp1["ball"][0] - wp3["ball"][0]) < 1e-2
    assert abs(wp1["ball"][1] - wp3["ball"][1]) < 1e-2
    assert abs(wp1["shooter"][0] - wp3["shooter"][0]) < 1e-2
    assert abs(wp1["shooter"][1] - wp3["shooter"][1]) < 1e-2
    assert len(wp1["wall"]) == 4 and len(wp3["wall"]) == 4

    bx, by = wp1["ball"]
    for w1, w3 in zip(wp1["wall"], wp3["wall"]):
        assert abs(w1[0] - w3[0]) < 1e-3
        assert abs(w1[1] - w3[1]) < 1e-3
        # Jeder Mauerspieler steht ~9.15m vor dem Ball (kein Doppel-Halbierungs-Bug!)
        dist_wall = math.hypot(w1[0] - bx, w1[1] - by)
        assert 8.8 <= dist_wall <= 9.6, f"Unexpected wall distance {dist_wall:.2f}m"

    # 2. Identischer 3D-Ballzielpunkt (auf der Torebene ~ -52.5m, kein getrenntes Random-Wuerfeln)
    t1 = tl12["shared_shot_target_world"]
    t3 = tl3["shared_shot_target_world"]
    assert t1 == t3
    assert -53.5 <= t1[0] <= -52.0
    assert t1[2] > 1.0

    # 3. Act-3-Trim schuetzt t_kick (Ball liegt vor Abgabe am Boden)
    t_kick = float(wp3["t_kick"])
    assert meta["act3_trim_start_sec"] <= t_kick - 0.30, (
        f"act3_trim_start_sec={meta['act3_trim_start_sec']} cuts t_kick={t_kick}"
    )

    # 4. Geteilte Ambients behalten exakt dieselben Weltkoordinaten (und nur sichtbare ueberleben)
    amb1 = {a["pid"]: (a["lx"], a["ly"]) for a in tl12.get("ambient_world_plan", [])}
    amb3 = {a["pid"]: (a["lx"], a["ly"]) for a in tl3.get("ambient_world_plan", [])}
    assert len(amb1) > 0 and len(amb3) > 0
    for pid, pos3 in amb3.items():
        assert pid in amb1
        assert abs(pos3[0] - amb1[pid][0]) < 1e-3
        assert abs(pos3[1] - amb1[pid][1]) < 1e-3

    # 5. Mauer steht in goal_review auf dem kurzen Pfosten (nicht links ins Tor verschoben) mit ~0.88m Abstand
    for idx in range(len(wp3["wall"]) - 1):
        step_m = math.hypot(
            wp3["wall"][idx + 1][0] - wp3["wall"][idx][0],
            wp3["wall"][idx + 1][1] - wp3["wall"][idx][1],
        )
        assert 0.82 <= step_m <= 0.94, f"Unexpected wall spacing {step_m:.3f}m"

    p3 = get_pitch_for_view("goal_review", "away")
    rp_sx, _, _ = p3.project_world_to_screen(-52.5, -5.22, 0.0)
    wall_sxs = [
        e["spawn_offset"]["x"] for e in tl3["entities"] if str(e.get("entity_id", "")).startswith("player_wall_")
    ]
    assert max(wall_sxs) >= rp_sx - 20.0

    # 6. Act-3-Start-Framing schwenkt bei halbrechtem Freistoss leicht Richtung Schuetze/Mauer (> 1276.8)
    cam_start_x = float(tl3["camera_track"][0]["x"])
    assert 1276.8 < cam_start_x <= 1422.0, f"Expected right-biased start_cx, got {cam_start_x}"


def test_corner_meter_anchor_preserved_in_goal_review():
    import json
    from api.main import resolve_team_cast
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.pitch import transform_playbook_between_views

    raw = json.loads((ROOT / "config" / "scenarios" / "deadball_06_corner_cross_header.json").read_text(encoding="utf-8"))
    raw["run_mode"] = "competitive_mode"
    raw["view"] = "front_to_closeup_to_goal_replay"
    raw["home_team"] = "bayern_muenchen"
    raw["away_team"] = "bayer_leverkusen"
    raw["attacking_team"] = "bayern_muenchen"
    raw["defending_team"] = "bayer_leverkusen"
    raw["home_kit"] = "home"
    raw["away_kit"] = "home"
    raw["passer_id"] = "kimmich"
    raw["shooter_id"] = "kane"
    raw["goalkeeper_id"] = "flekken"
    raw["defender_id"] = "tapsoba"

    ev = MatchEventPayload(**{k: v for k, v in raw.items() if k in MatchEventPayload.model_fields})
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    pb["test_mode"] = False
    pb["face_mode"] = "stylized"
    pb["view"] = "front_to_closeup_to_goal_replay"
    resolve_team_cast(pb)

    orig_cat = dict(pb["corner_anchor_target"])
    assert abs(orig_cat["x"]) <= 60.0 and abs(orig_cat["y"]) <= 40.0

    pb_gr = transform_playbook_between_views(pb, "goal_review", "away")
    assert pb_gr["corner_anchor_target"] == orig_cat

    _, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_corner_gr_vis", eff_face_mode="stylized")
    strikers = [e for e in tl3["entities"] if e.get("entity_id") == "player_striker"]
    assert len(strikers) == 1
    sp = strikers[0]["spawn_offset"]
    assert 0.0 < float(sp["y"]) < 1440.0, f"Striker off-screen vertically: {sp}"
    assert 0.0 < float(sp["x"]) < 2560.0, f"Striker off-screen horizontally: {sp}"


def test_open_play_goal_review_is_front_and_box_header_coords():
    from api.main import resolve_team_cast
    from pipeline.core.director_prefill import load_sportmonks_fixture_cached
    from pipeline.core.goal_review_replay import (
        build_deadball_3act_timelines,
        build_goal_review_replay_camera_track,
    )
    from pipeline.core.sportmonks_connector import (
        convert_sportmonks_goal_to_playbook,
        sportmonks_fixture_to_goal_records,
    )

    fx, _ = load_sportmonks_fixture_cached(19735134, source="cache", project_root=ROOT)
    recs = sportmonks_fixture_to_goal_records(fx, view="front_to_closeup_to_goal_replay", project_root=ROOT)

    # Goal #1 (Laimer) & Goal #2 (Guirassy): goal_review must treat is_front=True -> CAM_front GK + realistic distance_m
    for idx, max_dist in ((0, 22.0), (1, 20.0)):
        pb = convert_sportmonks_goal_to_playbook(recs[idx]["event_payload"], project_root=ROOT)
        pb["test_mode"] = False
        pb["face_mode"] = "stylized"
        pb["view"] = "front_to_closeup_to_goal_replay"
        resolve_team_cast(pb)

        tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name=f"test_op_g{idx+1}", eff_face_mode="stylized")
        assert tl12["world"]["view_id"] == "side_view"
        assert tl3["world"]["view_id"] == "goal_review"
        ge12 = tl12["goal_event"]
        ge3 = tl3["goal_event"]
        assert float(ge3["distance_m"]) < max_dist, f"Goal #{idx+1} bogus distance_m={ge3['distance_m']}"
        assert abs(float(ge12["distance_m"]) - float(ge3["distance_m"])) <= 0.5, (
            f"Goal #{idx+1} distance_m mismatch Act1={ge12['distance_m']} vs Act3={ge3['distance_m']}"
        )
        if idx == 0:
            fin1 = [s for s in pb.get("steps", []) if s.get("step_type") == "finish"][-1]
            assert abs(float(fin1["start_pos"][1])) < 4.5, f"Laimer six-yard pos outside posts: {fin1['start_pos']}"
            # Check Goal #1 Act-3 flight arc has no high overhead arc or left boomerang
            ball_modes = [
                m for pr in tl3.get("props", []) if pr.get("prop_entity_id") == "ball"
                for m in pr.get("mode_timeline", [])
            ]
            t_shot_rel = float(tl3["goal_event"].get("t_shot") or 0.45)
            flight_m = [m for m in ball_modes if abs(float(m.get("t_start", -1)) - t_shot_rel) < 0.05]
            assert flight_m, f"Missing shot flight mode in Goal #1 Act 3: {[(m.get('t_start'), m.get('t_end')) for m in ball_modes]}"
            pts = (flight_m[0].get("anim") or {}).get("pos") or []
            assert all(float(p["y"]) > 570.0 for p in pts), f"Low-corner tap_in arced too high: {[p['y'] for p in pts]}"
            xs = [float(p["x"]) for p in pts]
            assert xs[-1] > xs[0], f"Expected forward-right trajectory into goal_right_down, got {xs[0]} -> {xs[-1]}"
        gk_ents = [e for e in tl3["entities"] if e.get("entity_id") == "player_gk"]
        assert len(gk_ents) == 1
        gk_views = {a.get("view") or gk_ents[0].get("view") for a in gk_ents[0].get("actions", [])}
        assert "CAM_front" in gk_views, f"Goal #{idx+1} GK did not use CAM_front: {gk_views}"
        assert "CAM_side_left" not in gk_views and "CAM_side_right" not in gk_views

    # Goal #3 (Upamecano header): shot location comes from end_x/end_y (box header), not pass origin (-29.92, 8.16)
    pb3 = convert_sportmonks_goal_to_playbook(recs[2]["event_payload"], project_root=ROOT)
    pb3["test_mode"] = False
    pb3["face_mode"] = "stylized"
    pb3["view"] = "front_to_closeup_to_goal_replay"
    resolve_team_cast(pb3)
    finish_steps = [s for s in pb3.get("steps", []) if s.get("step_type") == "finish"]
    assert finish_steps, "Missing finish step for Goal #3"
    fin_pos = finish_steps[-1]["start_pos"]
    assert abs(float(fin_pos[0])) > 35.0 and abs(float(fin_pos[1])) < 5.0, f"Unexpected header pos: {fin_pos}"

    tl12_g3, tl3_g3, _ = build_deadball_3act_timelines(pb3, base_out_name="test_op_g3", eff_face_mode="stylized")
    assert tl12_g3["world"]["view_id"] == "side_view"
    assert tl3_g3["world"]["view_id"] == "goal_review"
    assert 11.0 <= float(tl12_g3["goal_event"]["distance_m"]) <= 13.5, tl12_g3["goal_event"]
    assert 11.0 <= float(tl3_g3["goal_event"]["distance_m"]) <= 13.5, tl3_g3["goal_event"]
    assert abs(float(tl12_g3["goal_event"]["distance_m"]) - float(tl3_g3["goal_event"]["distance_m"])) <= 0.5
    gk3_ents = [e for e in tl3_g3["entities"] if e.get("entity_id") == "player_gk"]
    assert len(gk3_ents) == 1
    assert "CAM_front" in {a.get("view") or gk3_ents[0].get("view") for a in gk3_ents[0].get("actions", [])}
    upas = [e for e in tl3_g3["entities"] if e.get("entity_id") == "player_upamecano"]
    assert len(upas) == 1
    sp3 = upas[0]["spawn_offset"]
    assert 872.0 <= float(sp3["x"]) <= 1682.0, f"Upamecano outside 9:16 X viewport: {sp3}"
    assert 0.0 < float(sp3["y"]) < 1440.0, f"Upamecano outside vertical viewport: {sp3}"

    # Lateral open-play dynamic start_cx shifts toward scorer while clamped inside [1276.8 - 145, 1276.8 + 145]
    fake_tl = {
        "playbook": {"playbook_type": "open_play"},
        "goal_event": {"scorer_id": "player_striker", "target": "goal_right_down"},
        "entities": [{"entity_id": "player_striker", "spawn_offset": {"x": 650.0, "y": 950.0}}],
    }
    cam = build_goal_review_replay_camera_track(0.85, 2.2, fake_tl)
    assert cam[0]["x"] == 1131.8, f"Expected left-clamped start_cx 1131.8, got {cam[0]['x']}"


def test_open_play_side_to_goal_review_ambients_clearance_and_scorebug_contrast():
    from api.main import resolve_team_cast
    from pipeline.core.director_prefill import load_sportmonks_fixture_cached
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.sportmonks_connector import (
        convert_sportmonks_goal_to_playbook,
        sportmonks_fixture_to_goal_records,
    )
    from pipeline.resolvers.ui_resolver import _contrast_text_hex, _resolve_club_scorebug_rgba

    fx, _ = load_sportmonks_fixture_cached(19735134, source="cache", project_root=ROOT)
    ev = sportmonks_fixture_to_goal_records(fx, view="front_to_closeup_to_goal_replay", project_root=ROOT)[0]["event_payload"]
    pb = convert_sportmonks_goal_to_playbook(ev, project_root=ROOT)
    pb["test_mode"] = False
    pb["face_mode"] = "stylized"
    pb["view"] = "front_to_closeup_to_goal_replay"
    resolve_team_cast(pb)

    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_op_sv_polish", eff_face_mode="stylized")

    # 1. Act 3 carries over nearby defenders from side_view Act 1 (no empty box)
    amb_act3 = [e for e in tl3["entities"] if e.get("is_ambient")]
    assert len(amb_act3) >= 2, f"Expected shared Act-1 defenders in Act 3, got {len(amb_act3)}"

    # 2. Shooter follow-through in goal_review stays clear of GK (no goal-line collision)
    laimer = next(e for e in tl3["entities"] if e.get("entity_id") == "player_laimer")
    end_x = float(laimer["spawn_offset"]["x"]) + sum(
        float((a.get("routes") or [{}])[-1].get("x", 0.0)) for a in laimer.get("actions", [])
    )
    end_y = float(laimer["spawn_offset"]["y"]) + sum(
        float((a.get("routes") or [{}])[-1].get("y", 0.0)) for a in laimer.get("actions", [])
    )
    gk = next(e for e in tl3["entities"] if e.get("entity_id") == "player_gk")
    gk_x = float(gk["spawn_offset"]["x"]) + sum(
        float((a.get("routes") or [{}])[-1].get("x", 0.0)) for a in gk.get("actions", [])
    )
    gk_y = float(gk["spawn_offset"]["y"]) + sum(
        float((a.get("routes") or [{}])[-1].get("y", 0.0)) for a in gk.get("actions", [])
    )
    assert end_y > gk_y + 100.0, f"Shooter ran too close to goal line/GK: {(end_x, end_y)} vs GK {(gk_x, gk_y)}"

    # 3. Scoreboard wing contrast: FCB red -> white text, BVB yellow -> dark text
    col_fcb = _resolve_club_scorebug_rgba("bayern_muenchen", ROOT)
    col_bvb = _resolve_club_scorebug_rgba("borussia_dortmund", ROOT)
    assert _contrast_text_hex(col_fcb) == "white"
    assert _contrast_text_hex(col_bvb) == "#1A1A1A"
    # Commit 131a8e6 samples the actual pixel under score_a_cx (x=445: dark center box RGB ~(12,16,21)) -> white text
    away_scores = [u for u in tl12.get("ui_elements", []) if u.get("sub_type") == "away_score"]
    assert away_scores and all(u.get("fontcolor") == "white" for u in away_scores)


def test_open_play_world_trajectory_parity_act1_to_act3():
    import math
    from api.main import resolve_team_cast
    from pipeline.core.director_prefill import load_sportmonks_fixture_cached
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines, build_goal_review_replay_camera_track
    from pipeline.core.pitch import get_pitch_for_view
    from pipeline.core.sportmonks_connector import (
        convert_sportmonks_goal_to_playbook,
        sportmonks_fixture_to_goal_records,
    )
    from pipeline.core.vector_math import resolve_actor_view_from_vectors

    def _eval_rts(rts: list, t_loc: float) -> tuple[float, float]:
        if not rts:
            return 0.0, 0.0
        pts = [(float(p.get("t", 0.0)), float(p.get("x", 0.0)), float(p.get("y", 0.0))) for p in rts]
        if t_loc <= pts[0][0]:
            return pts[0][1], pts[0][2]
        for i in range(len(pts) - 1):
            t0, x0, y0 = pts[i]
            t1, x1, y1 = pts[i + 1]
            if t_loc <= t1:
                a = (t_loc - t0) / max(1e-6, t1 - t0)
                return x0 + (x1 - x0) * a, y0 + (y1 - y0) * a
        return pts[-1][1], pts[-1][2]

    def _ent_screen_at(ent: dict, t_q: float) -> tuple[float, float]:
        sx = float(ent["spawn_offset"]["x"])
        sy = float(ent["spawn_offset"]["y"])
        t_cur = float(ent.get("t_offset", 0.0))
        for a in ent.get("actions", []):
            t0 = t_cur
            dur = float(a.get("duration_sec", 0.05))
            t_cur += dur
            rts = a.get("routes") or []
            if t_q <= t0:
                break
            elif t_q >= t0 + dur:
                dx, dy = _eval_rts(rts, dur)
                sx += dx
                sy += dy
            else:
                dx, dy = _eval_rts(rts, t_q - t0)
                sx += dx
                sy += dy
                break
        return sx, sy

    fx, _ = load_sportmonks_fixture_cached(19735134, source="cache", project_root=ROOT)
    ev = sportmonks_fixture_to_goal_records(fx, view="front_to_closeup_to_goal_replay", project_root=ROOT)[0]["event_payload"]
    pb = convert_sportmonks_goal_to_playbook(ev, project_root=ROOT)
    pb["test_mode"] = False
    pb["face_mode"] = "stylized"
    pb["view"] = "front_to_closeup_to_goal_replay"
    resolve_team_cast(pb)

    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_op_world_sync", eff_face_mode="stylized")

    pitch_sv = get_pitch_for_view("side_view", "away")
    pitch_gr = get_pitch_for_view("goal_review", "away")

    t_kick_1 = float(tl12["goal_event"]["t_shot"])
    t_goal_1 = float(tl12["goal_event"]["t_goal"])
    t_kick_3 = float(tl3["goal_event"]["t_shot"])
    t_goal_3 = float(tl3["goal_event"]["t_goal"])

    cam_pts = build_goal_review_replay_camera_track(t_goal_3, float(tl3["render"]["duration_sec"]), tl3)
    cam_x_kick = float(cam_pts[0]["x"]) if cam_pts else 1280.0
    for i in range(len(cam_pts) - 1):
        if float(cam_pts[i]["t"]) <= t_kick_3 <= float(cam_pts[i + 1]["t"]):
            a = (t_kick_3 - float(cam_pts[i]["t"])) / max(1e-6, float(cam_pts[i + 1]["t"]) - float(cam_pts[i]["t"]))
            cam_x_kick = float(cam_pts[i]["x"]) + (float(cam_pts[i + 1]["x"]) - float(cam_pts[i]["x"])) * a
            break

    laimer1 = next(e for e in tl12["entities"] if e.get("player_id") == "laimer")
    laimer3 = next(e for e in tl3["entities"] if e.get("player_id") == "laimer")

    amb1_by_pid = {str(e.get("player_id")): e for e in tl12["entities"] if e.get("is_ambient")}
    amb3_list = [e for e in tl3["entities"] if e.get("is_ambient")]
    assert len(amb3_list) >= 4, f"Expected >= 4 shared ambients in Act 3, got {len(amb3_list)}"

    moving_defenders_in_window = 0
    defenders_in_916_crop = 0
    for e3 in amb3_list:
        pid = str(e3.get("player_id"))
        assert pid in amb1_by_pid, f"{pid} missing in Act 1"
        e1 = amb1_by_pid[pid]

        # 1. Relative vector (dlx, dly) to Laimer parity (including left/right sign) at t_kick-0.3s, t_kick, t_goal
        for dt_label, t1, t3 in (
            ("t_kick-0.3", t_kick_1 - 0.3, t_kick_3 - 0.3),
            ("t_kick", t_kick_1, t_kick_3),
            ("t_goal", t_goal_1, t_goal_3),
        ):
            lsx1, lsy1 = _ent_screen_at(laimer1, t1)
            llx1, lly1 = pitch_sv.screen_to_logical(lsx1, lsy1)
            lsx3, lsy3 = _ent_screen_at(laimer3, t3)
            llx3, lly3 = pitch_gr.screen_to_logical(lsx3, lsy3)

            sx1, sy1 = _ent_screen_at(e1, t1)
            lx1, ly1 = pitch_sv.screen_to_logical(sx1, sy1)
            sx3, sy3 = _ent_screen_at(e3, t3)
            lx3, ly3 = pitch_gr.screen_to_logical(sx3, sy3)

            dlx1, dly1 = lx1 - llx1, ly1 - lly1
            # Away-half mirror (-lx, -ly) -> relative vector flips sign identically to Laimer
            dlx3, dly3 = -(lx3 - llx3), -(ly3 - lly3)
            err_m = math.hypot(dlx1 - dlx3, dly1 - dly3)
            assert err_m < 0.25, f"{pid} @ {dt_label}: relative-to-Laimer mismatch {err_m:.3f}m (sv=({dlx1:.2f},{dly1:.2f}) vs gr=({dlx3:.2f},{dly3:.2f}))"

        # 2. Active run/jog segments + CAM_* consistency
        cur_x, cur_y = float(e3["spawn_offset"]["x"]), float(e3["spawn_offset"]["y"])
        for a in e3.get("actions", []):
            rts = a.get("routes") or []
            dx = float(rts[-1].get("x", 0.0)) if rts else 0.0
            dy = float(rts[-1].get("y", 0.0)) if rts else 0.0
            dist_px = math.hypot(dx, dy)
            if a.get("action_id") in ("jog", "fast_run", "run", "jockey_defend") and dist_px > 20.0:
                expected_cam = resolve_actor_view_from_vectors(
                    pos_start=(cur_x, cur_y),
                    pos_end=(cur_x + dx, cur_y + dy),
                    camera_view="goal_review",
                    coord_system="screen",
                    use_eight_way=True,
                )
                assert a.get("view") == expected_cam, f"{pid}: action {a.get('action_id')} view {a.get('view')} != {expected_cam}"
            cur_x += dx
            cur_y += dy

        if "defender" in str(e3.get("entity_id", "")):
            sx3_0, sy3_0 = _ent_screen_at(e3, 0.0)
            sx3_k, sy3_k = _ent_screen_at(e3, t_kick_3)
            sx3_g, sy3_g = _ent_screen_at(e3, t_goal_3)
            if cam_x_kick - 405.0 <= sx3_k <= cam_x_kick + 405.0:
                defenders_in_916_crop += 1
            if math.hypot(sx3_k - sx3_0, sy3_k - sy3_0) > 20.0 and math.hypot(sx3_g - sx3_0, sy3_g - sy3_0) > 40.0:
                moving_defenders_in_window += 1

    assert defenders_in_916_crop >= 3, f"Expected >= 3 defenders inside 9:16 crop [{cam_x_kick-405:.0f}..{cam_x_kick+405:.0f}] at t_kick, got {defenders_in_916_crop}"
    assert moving_defenders_in_window >= 3, f"Expected >= 3 defenders moving > 20px (kick) and > 40px (goal), got {moving_defenders_in_window}"

    # 3. Pairwise world distance >= 1.8 m across all passive actors at t_kick & t_goal (no '225' sprite stacking)
    #    and no defender occluding shooter from side_view camera at t_kick / t_goal
    for dt_label, t1, t3 in (("t_kick", t_kick_1, t_kick_3), ("t_goal", t_goal_1, t_goal_3)):
        lsx1, lsy1 = _ent_screen_at(laimer1, t1)
        pts_w3 = []
        for e3 in amb3_list:
            pid = str(e3.get("player_id"))
            sx3, sy3 = _ent_screen_at(e3, t3)
            lx3, ly3 = pitch_gr.screen_to_logical(sx3, sy3)
            pts_w3.append((pid, lx3, ly3))
            if "defender" in str(e3.get("entity_id", "")):
                e1 = amb1_by_pid[pid]
                sx1, sy1 = _ent_screen_at(e1, t1)
                assert not (sy1 > lsy1 + 5.0 and abs(sx1 - lsx1) < 55.0), (
                    f"{pid} occludes Laimer from side_view camera @ {dt_label}: def=({sx1:.1f},{sy1:.1f}) vs laimer=({lsx1:.1f},{lsy1:.1f})"
                )
        for i in range(len(pts_w3)):
            for j in range(i + 1, len(pts_w3)):
                p1, x1, y1 = pts_w3[i]
                p2, x2, y2 = pts_w3[j]
                d_pair = math.hypot(x1 - x2, y1 - y2)
                assert d_pair >= 1.8, f"Passive overlap @ {dt_label}: {p1} & {p2} only {d_pair:.2f}m apart (< 1.8m)"


def test_event_ingest_no_silent_club_leaks_and_scoreboard_collision_guard():
    import math
    from api.main import resolve_team_cast
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.resolvers.ui_resolver import _contrast_text_hex, _resolve_match_scorebug_colors

    ev = MatchEventPayload(
        event_type="open_play",
        run_mode="competitive_mode",
        home_team="koeln",
        away_team="mainz_05",
        attacking_team="koeln",
        defending_team="mainz_05",
        score_home=0,
        score_away=0,
        minute="68",
        start_x=81.0,
        start_y=52.0,
        view="front_to_closeup_to_goal_replay",
        is_goal=True,
        target="goal_right_down",
    )
    pb = convert_match_event_to_playbook(ev)
    pb["test_mode"] = False
    pb["face_mode"] = "stylized"
    pb["view"] = "front_to_closeup_to_goal_replay"
    resolve_team_cast(pb)

    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_no_leak_koe_m05", eff_face_mode="stylized")
    clubs_seen = {e.get("club_id") for e in tl12["entities"] + tl3["entities"] if e.get("entity_type") == "player"}
    assert clubs_seen == {"koeln", "mainz_05"}, f"Unexpected fallback club leak: {clubs_seen}"

    col_h, col_a = _resolve_match_scorebug_colors("koeln", "mainz_05", ROOT)
    rgb_dist = math.sqrt((col_h[0] - col_a[0]) ** 2 + (col_h[1] - col_a[1]) ** 2 + (col_h[2] - col_a[2]) ** 2)
    assert rgb_dist >= 75.0, f"Scoreboard wings too similar: {col_h} vs {col_a} (dist={rgb_dist:.1f})"
    assert _contrast_text_hex(col_h) in ("white", "#1A1A1A")
    assert _contrast_text_hex(col_a) in ("white", "#1A1A1A")


def test_upamecano_header_aerial_windup_and_side_view_gk_dive():
    from api.main import resolve_team_cast
    from pipeline.core.director_prefill import load_sportmonks_fixture_cached
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.sportmonks_connector import (
        convert_sportmonks_goal_to_playbook,
        sportmonks_fixture_to_goal_records,
    )

    fx, _ = load_sportmonks_fixture_cached(19735134, source="cache", project_root=ROOT)
    ev = sportmonks_fixture_to_goal_records(fx, view="front_to_closeup_to_goal_replay", project_root=ROOT)[2]["event_payload"]
    pb = convert_sportmonks_goal_to_playbook(ev, project_root=ROOT)
    pb["test_mode"] = False
    pb["face_mode"] = "stylized"
    pb["view"] = "front_to_closeup_to_goal_replay"
    resolve_team_cast(pb)

    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_upa_hdr", eff_face_mode="stylized")

    # 1. Pre-shot aerial cross in BOTH Act 1 (side_view) & Act 3 (goal_review):
    #    - at t_kick - 0.25s: airborne (above ground_y) AND real horizontal approach distance (not stuck on back)
    #    - at t_kick: arrives tightly at Upamecano's head contact position
    def _eval_ball_pos_at(mode: dict, t_local: float) -> tuple[float, float, float]:
        pts = (mode.get("anim") or {}).get("pos") or []
        if t_local <= float(pts[0]["t"]):
            return float(pts[0]["x"]), float(pts[0]["y"]), float(pts[0].get("ground_y", pts[0]["y"]))
        for i in range(len(pts) - 1):
            t0, t1 = float(pts[i]["t"]), float(pts[i + 1]["t"])
            if t_local <= t1:
                a = (t_local - t0) / max(1e-6, t1 - t0)
                x = float(pts[i]["x"]) + (float(pts[i + 1]["x"]) - float(pts[i]["x"])) * a
                y = float(pts[i]["y"]) + (float(pts[i + 1]["y"]) - float(pts[i]["y"])) * a
                gy = float(pts[i].get("ground_y", pts[i]["y"])) + (float(pts[i + 1].get("ground_y", pts[i + 1]["y"])) - float(pts[i].get("ground_y", pts[i]["y"]))) * a
                return x, y, gy
        return float(pts[-1]["x"]), float(pts[-1]["y"]), float(pts[-1].get("ground_y", pts[-1]["y"]))

    t_kick1 = float(tl12["goal_event"]["t_shot"])
    t_kick3 = float(tl3["goal_event"]["t_shot"])
    for label, tl, tk, min_air_px, min_dx_px in (
        ("Act 1", tl12, t_kick1, 70.0, 30.0),
        ("Act 3", tl3, t_kick3, 150.0, 40.0),
    ):
        pre_modes = [m for pr in tl["props"] if pr.get("prop_entity_id") == "ball" for m in pr.get("mode_timeline", []) if abs(float(m.get("t_end", -1)) - tk) < 0.05]
        shot_modes = [m for pr in tl["props"] if pr.get("prop_entity_id") == "ball" for m in pr.get("mode_timeline", []) if abs(float(m.get("t_start", -1)) - tk) < 0.05]
        assert pre_modes and shot_modes, f"{label}: missing pre/shot ball modes"
        m_pre = pre_modes[0]
        m_shot = shot_modes[0]
        t_q = max(0.0, (tk - 0.25) - float(m_pre["t_start"]))
        bx_pre, by_pre, bgy_pre = _eval_ball_pos_at(m_pre, t_q)
        bx_end, by_end, bgy_end = _eval_ball_pos_at(m_pre, float(m_pre["t_end"]) - float(m_pre["t_start"]))
        bx_shot0, by_shot0, _ = _eval_ball_pos_at(m_shot, 0.0)
        assert (bgy_pre - by_pre) > min_air_px, f"{label} @ t_kick-0.25s ball too low: gy={bgy_pre:.1f}, y={by_pre:.1f}"
        assert abs(bx_pre - bx_end) > min_dx_px, f"{label} @ t_kick-0.25s ball stuck on shooter X: pre_x={bx_pre:.1f}, head_x={bx_end:.1f}"
        assert abs(bx_end - bx_shot0) < 5.0 and abs(by_end - by_shot0) < 5.0, f"{label} continuity jump at t_kick: {(bx_end, by_end)} vs {(bx_shot0, by_shot0)}"
        assert (bgy_end - by_end) > min_air_px, f"{label} @ t_kick ball not at head height: gy={bgy_end:.1f}, y={by_end:.1f}"

    # 2. GK in side_view uses gk_jump_* (not gk_block_short_*) and starts <= t_kick1
    gk1 = next(e for e in tl12["entities"] if e.get("entity_id") == "player_gk")
    t_cur = 0.0
    dive_act = None
    dive_t0 = None
    for a in gk1.get("actions", []):
        if str(a.get("action_id", "")).startswith("gk_jump_"):
            dive_act = a
            dive_t0 = t_cur
            break
        t_cur += float(a.get("duration_sec", 0.0))
    assert dive_act is not None, f"Expected gk_jump_* in side_view, got {[a.get('action_id') for a in gk1.get('actions', [])]}"
    assert dive_t0 <= t_kick1 + 0.03, f"GK dive started too late: {dive_t0:.3f} > {t_kick1:.3f}"


def test_resolve_number_texture_path_supports_red_hex_and_fallbacks(tmp_path, monkeypatch):
    import sys
    import numpy as np
    from PIL import Image
    from engine.blender_core.color_utils import resolve_number_texture_path
    from engine.scripts.batch_prerender_squad import build_blender_worker_command

    assets_root = str(ROOT / "assets")
    red_p = resolve_number_texture_path(assets_root, "red", 30, shirt_hex="#FFFFFF")
    assert Path(red_p).is_file(), f"Missing red number texture: {red_p}"
    arr = np.array(Image.open(red_p).convert("RGBA"))
    fg = arr[arr[:, :, 3] > 200][:, :3]
    assert len(fg) > 100
    assert float(fg[:, 0].mean()) > 180.0 and float(fg[:, 1].mean()) < 40.0 and float(fg[:, 2].mean()) < 60.0

    # Block PIL completely (simulating Colab Blender's embedded Python) -> pure stdlib tinting
    (tmp_path / "numbers" / "white").mkdir(parents=True)
    (tmp_path / "numbers" / "black").mkdir(parents=True)
    Image.open(ROOT / "assets" / "numbers" / "white" / "17.png").save(tmp_path / "numbers" / "white" / "17.png")
    Image.open(ROOT / "assets" / "numbers" / "black" / "17.png").save(tmp_path / "numbers" / "black" / "17.png")

    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)

    red_stdlib = resolve_number_texture_path(str(tmp_path), "red", 17, shirt_hex="#FFFFFF")
    hex_p = resolve_number_texture_path(str(tmp_path), "#00AA55", 17, shirt_hex="#FFFFFF")
    monkeypatch.undo()

    assert Path(red_stdlib).is_file() and Path(hex_p).is_file()
    arr_r = np.array(Image.open(red_stdlib).convert("RGBA"))
    fg_r = arr_r[arr_r[:, :, 3] > 200][:, :3]
    assert float(fg_r[:, 0].mean()) > 200.0 and float(fg_r[:, 1].mean()) < 15.0

    arr_h = np.array(Image.open(hex_p).convert("RGBA"))
    fg_h = arr_h[arr_h[:, :, 3] > 200][:, :3]
    assert float(fg_h[:, 1].mean()) > 150.0 and float(fg_h[:, 0].mean()) < 20.0

    # Batch runner command must include --python-exit-code 1
    cmd = build_blender_worker_command("blender.exe", "player.blend", "engine/run_job.py", "j.json", "p.json", "s.json")
    idx_ec = cmd.index("--python-exit-code")
    assert cmd[idx_ec + 1] == "1"



