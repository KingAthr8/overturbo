"""Reference regression tests for Multi-View / Broadcast-Sync ("Simulate Once, Project N Times").

Verifies Corner -> Clearance(header) -> Flank -> Header-Goal across:
  - front_view
  - side_view
  - goal_review

Invariants checked across all views:
  1. duration_sec, t_shot, and t_goal are identical (abs(diff) < 1e-3).
  2. All actors (including defense_chain_* and player_gk) have identical player_id, club_id, kit_id.
  3. Zero idle start drift (ball_x(0) sits inside the visible 9:16 camera window at t=0.0).
  4. Zero out-of-bounds defenders (start & end positions inside each view's grass bounds).
  5. Zero NaNs and clean composite compilation (with 's' scale keyframes).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "engine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config.path_resolver import load_paths_config
from ffmpeg_expr import piecewise
from pipeline.multiview_projection import project_timeline_to_view
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.timeline_to_composite import generate_composite_job


def _check_no_nans(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nans(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _check_no_nans(v, f"{path}[{idx}]")


def _corner_header_goal_payload(goal_side: str = "home") -> dict:
    return {
        "playbook_type": "open_play",
        "view": "front_view",
        "goal_side": goal_side,
        "is_away_goal": (goal_side == "away"),
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "sc_freiburg" if goal_side == "away" else "mainz_05",
        "defending_team": "mainz_05" if goal_side == "away" else "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "full",
        "defense_behavior_model": "compact_back4",
        "defense_line_offset_m": 0.0,
        "match_context": {
            "home_team": "mainz_05",
            "away_team": "sc_freiburg",
            "home_score": 1,
            "away_score": 0,
            "time_str": "67:00",
        },
        "cast": (
            {"striker": "hoeler", "passer": "grifo", "gk": "zentner"}
            if goal_side == "away"
            else {"striker": "koenigsdoerffer", "passer": "posch", "gk": "atubolu"}
        ),
        "player_tracks": {
            "p1": {
                "player_id": "grifo" if goal_side == "away" else "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 95.0, "y": 718.0},
                "actions": [
                    {
                        "action_type": "corner_kick",
                        "set_piece_type": "corner",
                        "corner_side": "left",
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
                "player_id": "posch" if goal_side == "away" else "eggestein",
                "team_role": "defense",
                "spawn_pos": {"x": 1180.0, "y": 800.0},
                "actions": [
                    {
                        "action_type": "clearance",
                        "clearance_style": "header",
                        "target_actor": "p1",
                        "target_pos": {"x": 380.0, "y": 860.0},
                    },
                ],
            },
            "p3": {
                "player_id": "hoeler" if goal_side == "away" else "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 1420.0, "y": 830.0},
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


def _roster_signature(tl: dict) -> list[tuple[str, str, str, str]]:
    return sorted(
        (
            str(e.get("entity_id") or ""),
            str(e.get("player_id") or "").lower(),
            str(e.get("club_id") or "").lower(),
            str(e.get("kit_id") or "").lower(),
        )
        for e in tl.get("entities", [])
    )


def _ball_start_xy(tl: dict) -> tuple[float, float]:
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    first_kf = ball["mode_timeline"][0]["anim"]["pos"][0]
    return float(first_kf["x"]), float(first_kf["y"])


@pytest.mark.parametrize("goal_side", ["home", "away"])
def test_multiview_corner_header_sync_across_front_side_and_goal_review(goal_side: str):
    payload = _corner_header_goal_payload(goal_side=goal_side)
    master_tl = generate_timeline_from_playbook(payload)
    _check_no_nans(master_tl)

    views = {
        "front_view": project_timeline_to_view(master_tl, "front_view", goal_side=goal_side),
        "side_view": project_timeline_to_view(master_tl, "side_view", goal_side=goal_side),
        "goal_review": project_timeline_to_view(master_tl, "goal_review", goal_side=goal_side),
    }

    ref_dur = float(master_tl["render"]["duration_sec"])
    ref_ge = master_tl.get("goal_event") or {}
    ref_t_goal = float(ref_ge.get("t_goal") or 0.0)
    ref_t_shot = float(ref_ge.get("t_shot") or ref_ge.get("t_kick") or 0.0)
    ref_roster = _roster_signature(master_tl)
    assert ref_dur > 1.0 and ref_t_goal > 0.0
    assert any(eid == "player_gk" for eid, _, _, _ in ref_roster), "Expected player_gk in roster"
    assert sum(1 for eid, _, _, _ in ref_roster if eid.startswith(("defense_chain_", "defense_corner_"))) >= 6
    assert sum(1 for eid, _, _, _ in ref_roster if eid.startswith("attack_support_")) >= 3

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")

    for vname, tl in views.items():
        _check_no_nans(tl, path=vname)

        # 1. Millisecond-exact timing sync across all views
        dur = float(tl["render"]["duration_sec"])
        ge = tl.get("goal_event") or {}
        t_goal = float(ge.get("t_goal") or 0.0)
        t_shot = float(ge.get("t_shot") or ge.get("t_kick") or 0.0)
        assert abs(dur - ref_dur) < 1e-3, f"{vname}: duration_sec drift {dur} vs {ref_dur}"
        assert abs(t_goal - ref_t_goal) < 1e-3, f"{vname}: t_goal drift {t_goal} vs {ref_t_goal}"
        assert abs(t_shot - ref_t_shot) < 1e-3, f"{vname}: t_shot drift {t_shot} vs {ref_t_shot}"

        # 2. Exact actor, defense_chain_*, GK, club_id & kit_id parity across all views
        assert _roster_signature(tl) == ref_roster, f"{vname}: roster/kit mismatch"

        # 3. Zero start drift: ball_x(0) sits inside visible 9:16 window at t=0.0
        cam_track = tl.get("camera_track") or []
        assert cam_track, f"{vname}: missing camera_track"
        cam0 = cam_track[0]
        cam0_x = float(cam0["x"])
        cam0_zoom = max(1.0, float(cam0.get("zoom", 1.0)))
        visible_half_w = 405.0 / cam0_zoom
        bx0, _ = _ball_start_xy(tl)
        assert abs(cam0_x - bx0) <= visible_half_w + 5.0, (
            f"{vname}: start camera drift |cam_x(0)={cam0_x} - ball_x(0)={bx0}| > {visible_half_w}"
        )

        # 4. Zero out-of-bounds defenders (start and end within canvas grass bounds) & valid 8-way CAM_* views
        valid_8way = {
            "CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right",
            "CAM_front_left", "CAM_front_right", "CAM_back_left", "CAM_back_right",
        }
        chain = [e for e in tl["entities"] if e.get("is_defense_chain")]
        assert len(chain) >= 6
        for d in chain:
            sx = float(d["spawn_offset"]["x"])
            sy = float(d["spawn_offset"]["y"])
            assert 40.0 <= sx <= 2520.0 and 380.0 <= sy <= 1320.0, f"{vname}: {d['player_id']} spawn OOB {(sx, sy)}"
            ex, ey = sx, sy
            for act in d.get("actions", []):
                assert act.get("view") in valid_8way, f"{vname}: invalid 8-way view {act.get('view')!r}"
                rts = act.get("routes") or []
                if rts:
                    ex += float(rts[-1].get("x", 0.0))
                    ey += float(rts[-1].get("y", 0.0))
            assert 40.0 <= ex <= 2520.0 and 380.0 <= ey <= 1320.0, f"{vname}: {d['player_id']} end OOB {(ex, ey)}"

        # 5. Clean composite compilation (valid 's' scale expressions, 0 errors)
        comp = generate_composite_job(tl, paths_cfg)
        for layer in comp.get("layers", []):
            scale_keys = (layer.get("anim") or {}).get("scale")
            if scale_keys:
                expr = piecewise(scale_keys, "s", "t")
                assert isinstance(expr, str) and expr

    # 6. Explicit world-meter depth-parity check: front_view vs side_view for every defense_corner_* entity
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch

    front_pitch = Pitch(
        bg_ctx=resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": goal_side}, paths_cfg)
    )
    side_pitch = Pitch(
        bg_ctx=resolve_background({"view_id": "side_view", "original_view_id": "side_view", "goal_side": goal_side}, paths_cfg)
    )

    def _end_xy(ent: dict) -> tuple[float, float]:
        ex, ey = float(ent["spawn_offset"]["x"]), float(ent["spawn_offset"]["y"])
        for act in ent.get("actions", []):
            rts = act.get("routes") or []
            if rts:
                ex += float(rts[-1].get("x", 0.0))
                ey += float(rts[-1].get("y", 0.0))
        return ex, ey

    f_defs = {e["entity_id"]: e for e in views["front_view"]["entities"] if (e.get("is_defense_chain") or e.get("is_attack_support"))}
    s_defs = {e["entity_id"]: e for e in views["side_view"]["entities"] if (e.get("is_defense_chain") or e.get("is_attack_support"))}
    assert set(f_defs.keys()) == set(s_defs.keys()) and len(f_defs) >= 9

    for eid in sorted(f_defs.keys()):
        ef, es = f_defs[eid], s_defs[eid]
        for phase, (fx, fy), (sx, sy) in (
            ("spawn", (float(ef["spawn_offset"]["x"]), float(ef["spawn_offset"]["y"])), (float(es["spawn_offset"]["x"]), float(es["spawn_offset"]["y"]))),
            ("end", _end_xy(ef), _end_xy(es)),
        ):
            lx_f, ly_f = front_pitch.screen_to_logical(fx, fy)
            lx_s, ly_s = side_pitch.screen_to_logical(sx, sy)
            if goal_side == "away":
                lx_s, ly_s = -lx_s, -ly_s
            assert abs(float(lx_f) - float(lx_s)) <= 0.6, (
                f"{eid} ({phase}, {goal_side}): lx drift front={lx_f:.2f}m vs side={lx_s:.2f}m"
            )
            assert abs(float(ly_f) - float(ly_s)) <= 0.6, (
                f"{eid} ({phase}, {goal_side}): ly drift front={ly_f:.2f}m vs side={ly_s:.2f}m"
            )
            goal_dist_f = 52.5 + float(lx_f)
            assert 2.0 <= goal_dist_f <= 18.5, (
                f"{eid} ({phase}, {goal_side}): support/defender outside [2.0m, 18.5m] box range (goal_dist={goal_dist_f:.2f}m)"
            )
