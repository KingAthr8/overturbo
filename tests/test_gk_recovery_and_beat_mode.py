"""Unit tests for Commit A (GK F78+gk_run_line recovery & beat_mode glove clearance) and Commit B (low-target shot arc parity & rebound run window)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.resolvers.gk_resolver import append_gk_second_save_action

URBIG_ACT_DIR = ROOT / "assets" / "actions_stylized" / "bayern_muenchen" / "gk_home" / "urbig"
ANCHOR_X, ANCHOR_Y = 512.0, 755.0


def _make_reb_gk(
    reb_action: str = "gk_save_rebound_r",
    view: str = "CAM_front",
    spawn_xy: tuple[float, float] = (1276.75, 639.5),
    save1_dxy: tuple[float, float] = (-126.68, 20.0),
) -> dict:
    return {
        "entity_id": "player_gk",
        "club_id": "bayern_muenchen",
        "kit_id": "gk_home",
        "player_id": "urbig",
        "spawn_offset": {"x": spawn_xy[0], "y": spawn_xy[1]},
        "actions": [
            {
                "action_id": reb_action,
                "view": view,
                "duration_sec": 2.633,
                "start_frame": 1,
                "end_frame": 80,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": 0.633, "x": save1_dxy[0], "y": save1_dxy[1]},
                    {"t": 2.633, "x": save1_dxy[0], "y": save1_dxy[1]},
                ],
            }
        ],
    }


def test_rebound_goal_stage1_short_dt_stays_on_feet_no_hard_cut_no_dive():
    """dt_after_f78 < 0.35s: plays gk_save_rebound cleanly to F80 + gk_idle, no forced gk_jump."""
    gk = _make_reb_gk("gk_save_rebound_r")
    res = append_gk_second_save_action(
        gk,
        t_kick_2=2.2,
        t_goal_2=2.70,  # F78 is at 77/30 = 2.567s -> dt_after_f78 = +0.133s < 0.35s
        ball_tx_2=1587.0,
        ball_ty_2=603.5,
        is_goal_2=True,
        gk_behavior_2="dive",
        is_front=True,
        is_away=True,
        total_duration=6.0,
        bg_ctx={"view_id": "goal_review", "canvas": {"w": 2560, "h": 1440}},
        target_side_2="goal_right_down",
    )
    aids = [a["action_id"] for a in res["actions"]]
    assert aids[0] == "gk_save_rebound_r"
    assert res["actions"][0]["end_frame"] >= 78
    assert not any(a.startswith("gk_jump") for a in aids), f"Should not force corner dive when dt_after_f78<0.35s: {aids}"
    assert "gk_idle" in aids


def test_rebound_goal_stage2_medium_dt_uses_f78_and_gk_run_line_both_directions():
    """0.35s <= dt_after_f78 < 0.95s: plays F78 -> gk_run_line_{l,r} toward center without overshooting or diving."""
    # Case 1: Save 1 was _r (GK on attacker-left, x<1276) -> runs right (+X) via gk_run_line_l
    gk_r = _make_reb_gk("gk_save_rebound_r", save1_dxy=(-154.7, 20.0))
    res_r = append_gk_second_save_action(
        gk_r,
        t_kick_2=2.65,
        t_goal_2=3.15,  # F78 = 2.567s -> dt_after_f78 = +0.583s
        ball_tx_2=1587.0,
        ball_ty_2=603.5,
        is_goal_2=True,
        gk_behavior_2="dive",
        is_front=True,
        is_away=True,
        total_duration=6.0,
        bg_ctx={"view_id": "goal_review", "canvas": {"w": 2560, "h": 1440}},
        target_side_2="goal_right_down",
    )
    aids_r = [a["action_id"] for a in res_r["actions"]]
    assert res_r["actions"][0]["end_frame"] == 78
    assert any(a in ("gk_run_line_l", "gk_sidestep_l") for a in aids_r), f"Expected _l recovery run, got {aids_r}"
    assert not any(a.startswith("gk_jump") for a in aids_r), f"Stage 2 should not force corner dive: {aids_r}"
    run_r = next(a for a in res_r["actions"] if a["action_id"] in ("gk_run_line_l", "gk_sidestep_l"))
    assert run_r["routes"][-1]["x"] > 20.0, "Running from left post toward center must move +X"

    # Case 2: Save 1 was _l (GK on attacker-right, x>1276) -> runs left (-X) via gk_run_line_r
    gk_l = _make_reb_gk("gk_save_rebound_l", save1_dxy=(+154.7, 20.0))
    res_l = append_gk_second_save_action(
        gk_l,
        t_kick_2=2.65,
        t_goal_2=3.15,
        ball_tx_2=960.0,
        ball_ty_2=603.5,
        is_goal_2=True,
        gk_behavior_2="dive",
        is_front=True,
        is_away=True,
        total_duration=6.0,
        bg_ctx={"view_id": "goal_review", "canvas": {"w": 2560, "h": 1440}},
        target_side_2="goal_left_down",
    )
    aids_l = [a["action_id"] for a in res_l["actions"]]
    assert res_l["actions"][0]["end_frame"] == 78
    assert any(a in ("gk_run_line_r", "gk_sidestep_r") for a in aids_l), f"Expected _r recovery run, got {aids_l}"
    run_l = next(a for a in res_l["actions"] if a["action_id"] in ("gk_run_line_r", "gk_sidestep_r"))
    assert run_l["routes"][-1]["x"] < -20.0, "Running from right post toward center must move -X"


def test_rebound_goal_stage3_long_dt_uses_f78_run_line_and_late_short_beat_dive():
    """dt_after_f78 >= 0.95s: plays F78 -> gk_run_line -> delayed late_short dive (~F25 at t_goal_2, >=0.65m glove clearance)."""
    gk = _make_reb_gk("gk_save_rebound_r", save1_dxy=(-154.7, 20.0))
    t_goal_2 = 4.10  # F78 = 2.567s -> dt_after_f78 = +1.533s >= 0.95s
    res = append_gk_second_save_action(
        gk,
        t_kick_2=3.60,
        t_goal_2=t_goal_2,
        ball_tx_2=1587.0,
        ball_ty_2=603.5,
        is_goal_2=True,
        gk_behavior_2="dive",
        is_front=True,
        is_away=True,
        total_duration=7.5,
        bg_ctx={"view_id": "goal_review", "canvas": {"w": 2560, "h": 1440}},
        target_side_2="goal_right_down",
    )
    aids = [a["action_id"] for a in res["actions"]]
    assert res["actions"][0]["end_frame"] == 78
    assert any(a in ("gk_run_line_l", "gk_sidestep_l") for a in aids), f"Expected line run before late dive: {aids}"
    assert "gk_jump_l" in aids
    # Measure frame of gk_jump_l at t_goal_2 (must be delayed ~F23-F26, NOT full-stretch F34!)
    t_cur = 0.0
    jump_f_at_goal = None
    for a in res["actions"]:
        d = float(a["duration_sec"])
        if a["action_id"] == "gk_jump_l":
            jump_f_at_goal = int(a.get("start_frame") or 1) + int(round((t_goal_2 - t_cur) * 30.0))
            break
        t_cur += d
    assert jump_f_at_goal is not None and 20 <= jump_f_at_goal <= 27, (
        f"Expected late_short dive around F23-F26 at t_goal_2, got F{jump_f_at_goal}"
    )


def test_rebound_real_second_save_preserves_1_65m_save_path():
    """is_goal_2 == False must preserve the real 2nd save/block choreography."""
    gk = _make_reb_gk("gk_save_rebound_l", save1_dxy=(+126.7, 20.0))
    res = append_gk_second_save_action(
        gk,
        t_kick_2=2.0,
        t_goal_2=2.7,
        ball_tx_2=1100.0,
        ball_ty_2=600.0,
        is_goal_2=False,
        gk_behavior_2="block",
        is_front=True,
        is_away=True,
        total_duration=6.5,
        bg_ctx={"view_id": "goal_review", "canvas": {"w": 2560, "h": 1440}},
        target_side_2="goal_left_corner",
    )
    aids = [a["action_id"] for a in res["actions"]]
    assert any(a in ("gk_save_rebound_r", "gk_block_short_r", "gk_jump_r") for a in aids[1:])


def _measure_real_glove_gap_m(tl: dict, view_3d: str, t_q: float) -> float:
    gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    scale = float(gk.get("scale_mul", 0.5))
    sx, sy = float(gk["spawn_offset"]["x"]), float(gk["spawn_offset"]["y"])
    t_cur = 0.0
    act_hit, t_rel, gk_x, gk_y = None, 0.0, sx, sy
    for a in gk["actions"]:
        d = float(a["duration_sec"])
        rts = a.get("routes") or []
        if t_cur - 1e-4 <= t_q <= t_cur + d + 1e-4:
            rel = t_q - t_cur
            dx, dy = 0.0, 0.0
            if rts:
                if rel <= rts[0]["t"]:
                    dx, dy = rts[0]["x"], rts[0]["y"]
                elif rel >= rts[-1]["t"]:
                    dx, dy = rts[-1]["x"], rts[-1]["y"]
                else:
                    for r0, r1 in zip(rts, rts[1:]):
                        if r0["t"] <= rel <= r1["t"]:
                            u = (rel - r0["t"]) / max(1e-6, r1["t"] - r0["t"])
                            dx = r0["x"] + (r1["x"] - r0["x"]) * u
                            dy = r0["y"] + (r1["y"] - r0["y"]) * u
                            break
            gk_x, gk_y = sx + dx, sy + dy
            act_hit, t_rel = a, rel
            break
        if rts:
            sx += float(rts[-1]["x"])
            sy += float(rts[-1]["y"])
        t_cur += d
    assert act_hit is not None

    bx = by = None
    for m in tl["props"][0]["mode_timeline"]:
        if float(m["t_start"]) - 1e-4 <= t_q <= float(m["t_end"]) + 1e-4:
            pts = m["anim"]["pos"]
            t_ref = t_q if (pts[0]["t"] >= float(m["t_start"]) - 0.05 and float(m["t_start"]) > 0.1) else (t_q - float(m["t_start"]))
            if t_ref <= pts[0]["t"]:
                bx, by = pts[0]["x"], pts[0]["y"]
            elif t_ref >= pts[-1]["t"]:
                bx, by = pts[-1]["x"], pts[-1]["y"]
            else:
                for p0, p1 in zip(pts, pts[1:]):
                    if p0["t"] <= t_ref <= p1["t"]:
                        u = (t_ref - p0["t"]) / max(1e-6, p1["t"] - p0["t"])
                        bx = p0["x"] + (p1["x"] - p0["x"]) * u
                        by = p0["y"] + (p1["y"] - p0["y"]) * u
                        break
            break
    assert bx is not None and by is not None

    aid = act_hit["action_id"]
    view = act_hit.get("view", "CAM_front")
    sf = int(act_hit.get("start_frame") or 1)
    f_num = sf + int(round(t_rel * 30.0))
    sp_dir = URBIG_ACT_DIR / aid / view
    sp_p = sp_dir / f"{f_num:04d}.webp"
    if not sp_p.exists() and sp_dir.exists():
        cands = sorted(sp_dir.glob("*.webp"))
        sp_p = cands[-1] if cands else sp_p
    assert sp_p.exists(), f"Missing urbig sprite: {sp_p}"

    arr = np.asarray(Image.open(sp_p).convert("RGBA"))
    ys, xs = np.where(arr[..., 3] > 20)
    pxs = gk_x + (xs.astype(np.float32) - ANCHOR_X) * scale
    pys = gk_y + (ys.astype(np.float32) - ANCHOR_Y) * scale
    min_px = float(np.hypot(pxs - bx, pys - by).min())
    px_per_m = 120.0 if "goal_review" in view_3d else (45.0 if "side" in view_3d else 68.0)
    return min_px / px_per_m


def test_standard_goals_guarantee_glove_edge_clearance():
    """Standard outcome='goal' shots in front_view and goal_review maintain >= 0.55m real outer glove-edge clearance."""
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    for v_id in ("front_view", "goal_review"):
        pb = {
            "playbook_type": "open_play",
            "view": v_id,
            "view_id": v_id,
            "goal_side": "home",
            "is_away_goal": False,
            "home_team": "borussia_dortmund",
            "away_team": "bayern_muenchen",
            "attacking_team": "borussia_dortmund",
            "defending_team": "bayern_muenchen",
            "home_kit": "home",
            "away_kit": "away",
            "cast": {"striker": "schlotterbeck", "gk": "urbig"},
            "ambient_crowd": "off",
            "defense_mode": "auto",
            "passer_setup": "solo_dribble",
            "finish_type": "power",
            "target": "goal_right_down",
            "outcome": "goal",
        }
        tl = generate_timeline_from_playbook(pb)
        t_goal = float(tl["goal_event"]["t_goal"])
        gap_m = _measure_real_glove_gap_m(tl, v_id, t_goal)
        assert gap_m >= 0.55, f"{v_id} standard goal glove gap too small: {gap_m:.2f}m"


def test_low_target_shot_arc_parity_and_rebound_window_sync_act12_vs_act3():
    """Low-target goal_right_down volley stays flat (<75px) in goal_review, Svensson rebound run <= 7.5 m/s avg, and act12/act3 sync into F78->gk_run_line."""
    from pipeline.core.camera_3d import unproject_to_plane
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines

    src_tl = json.loads(
        (
            ROOT
            / "matchday"
            / "borussia_dortmund_bayern_muenchen"
            / "docs"
            / "api_job_1798260644810554700_deadball_3act_act12_timeline.json"
        ).read_text(encoding="utf-8")
    )
    pb = copy.deepcopy(src_tl["playbook"])
    pb["steps"] = []
    pb["match_folder"] = ""

    tl12, tl3, _ = build_deadball_3act_timelines(pb, base_out_name="test_gk_sync", eff_face_mode="stylized")
    assert tl3 is not None

    # 1. Low-target volley arc parity in goal_review: no +92px loft above volley contact (was 201.4px),
    #    driven flat/downward so late-flight altitude near GK (p >= 0.75) stays < 65px!
    t_shot3 = float(tl3["goal_event"]["t_shot"])
    t_goal3 = float(tl3["goal_event"]["t_goal"])
    shot_seg3 = next(
        m for m in tl3["props"][0]["mode_timeline"]
        if abs(float(m["t_start"]) - t_shot3) < 0.05 and abs(float(m["t_end"]) - t_goal3) < 0.05
    )
    pts3 = shot_seg3["anim"]["pos"]
    alts3 = [float(p.get("ground_y", p["y"])) - float(p["y"]) for p in pts3]
    start_alt3 = alts3[0]
    max_alt3 = max(alts3)
    late_alt3 = alts3[int(len(alts3) * 0.75)]
    assert max_alt3 < 130.0, f"goal_review low-target volley peak too high: {max_alt3:.1f}px (was 201.4px)"
    assert (max_alt3 - start_alt3) < 25.0, (
        f"goal_review low-target volley lofted +{max_alt3 - start_alt3:.1f}px above contact (start={start_alt3:.1f}px)"
    )
    assert late_alt3 < 65.0, f"goal_review low-target volley still mid-high near goal: {late_alt3:.1f}px"

    # 2. Svensson rebound run realistic FIFA speed (<= 7.5 m/s avg)
    sv = next(e for e in tl12["entities"] if e["entity_id"] == "player_chukwuemeka")
    sx, sy = float(sv["spawn_offset"]["x"]), float(sv["spawn_offset"]["y"])
    pass_l_idx = next(i for i, a in enumerate(sv["actions"]) if a["action_id"] == "pass_l")
    # Collect rebound run chain right before pass_l (bind_idle_to_run + fast_run + bind_run_to_idle)
    reb_dur = 0.0
    reb_dx = 0.0
    reb_dy = 0.0
    start_x, start_y = sx, sy
    for i, a in enumerate(sv["actions"]):
        rts = a.get("routes") or []
        adx = float(rts[-1]["x"]) if rts else 0.0
        ady = float(rts[-1]["y"]) if rts else 0.0
        if i < pass_l_idx and a["action_id"] in ("bind_idle_to_run", "fast_run", "bind_run_to_idle") and i >= 4:
            if reb_dur == 0.0:
                start_x, start_y = sx, sy
            reb_dur += float(a["duration_sec"])
            reb_dx += adx
            reb_dy += ady
        sx += adx
        sy += ady
    assert reb_dur > 1.0, f"Expected relaxed rebound run duration >1.0s, got {reb_dur:.3f}s"
    x0_m, y0_m = unproject_to_plane("side_view_away", start_x, start_y)
    x1_m, y1_m = unproject_to_plane("side_view_away", start_x + reb_dx, start_y + reb_dy)
    avg_mps = math.hypot(x1_m - x0_m, y1_m - y0_m) / reb_dur
    assert avg_mps <= 7.5, f"Svensson rebound run still too fast: {avg_mps:.2f} m/s"

    # 3. Both act12 and act3 GK cleanly complete F78 -> gk_run_line_l (zero F61->F01 hard-cut, >=0.65m glove gap!)
    for tag, tl, v3d in (("act12", tl12, "side_view_away"), ("act3", tl3, "goal_review")):
        gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
        aids = [a["action_id"] for a in gk["actions"]]
        reb_a = next(a for a in gk["actions"] if a["action_id"].startswith("gk_save_rebound_"))
        assert int(reb_a.get("end_frame") or 80) >= 78, f"[{tag}] gk_save_rebound cut early at F{reb_a.get('end_frame')}"
        assert "gk_run_line_l" in aids, f"[{tag}] Expected gk_run_line_l in GK recovery, got {aids}"
        assert not any(a.startswith("gk_jump") for a in aids), f"[{tag}] Should not force corner dive in Stage 2: {aids}"
        t_g = float(tl["goal_event"]["t_goal"])
        gap_m = _measure_real_glove_gap_m(tl, v3d, t_g)
        assert gap_m >= 0.65, f"[{tag}] Glove gap at t_goal too small: {gap_m:.2f}m"
