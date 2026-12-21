"""Reusable OverTurbo Engine Scenario-Test-Harness (Grundlagentestlauf).

Validates declarative scenario fixtures (tests/fixtures/scenarios/*.json) end-to-end
against the OverTurbo timeline/3-act pipeline with 9 named invariant checks:
  1. SCHEMA_BUILD
  2. ASSET_MANIFEST
  3. TIMING_SANITY
  4. BALL_CONTINUITY
  5. GK_AND_WALL
  6. SHOOTER_OCCLUSION
  7. CROSS_VIEW_SSOT
  8. OUTCOME_AND_SCOREBUG
  9. FLANK_RULE

Usage:
    python tools/run_engine_scenario_suite.py --mode timeline --mirror --report _archive/scenario_suite_report.md
    python tools/run_engine_scenario_suite.py --mode timeline --category freekick corner
    python tools/run_engine_scenario_suite.py --mode render --subset penalty_goal_low freekick_direct_goal_near_left
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "engine"
DEFAULT_FIXTURES_DIR = ROOT / "tests" / "fixtures" / "scenarios"
DEFAULT_REPORT_PATH = ROOT / "_archive" / "scenario_suite_report.md"
RENDER_OUT_DIR = ROOT / "_archive" / "scenario_suite_renders"

for _p in (str(ROOT), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

EXCLUDED_LEGACY_ACTIONS = frozenset({
    "celebrate",
    "celebrate_thankful",
    "jump",
    "preview_pose",
    "tpose",
    "turn_to_l",
    "turn_to_r",
})

SHOOT_ACTION_PREFIXES = (
    "powershot_",
    "free_kick_",
    "volley_",
    "scissor_kick_",
    "header",
    "chip_",
)

STATUS_RANK = {"PASS": 0, "SKIP": 0, "WARN": 1, "FAIL": 2, "UNSUPPORTED": -1}


def _load_action_manifest() -> Tuple[set[str], set[str], set[str]]:
    manifest_path = ROOT / "config" / "engine" / "action_library.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    outfield_8way = set(data.get("roles", {}).get("outfield", {}).get("actions") or [])
    front_celebs = set(data.get("front_cam_celebrations", {}).get("actions") or [])
    gk_actions = set(data.get("roles", {}).get("gk", {}).get("actions") or [])
    return outfield_8way | front_celebs, gk_actions, front_celebs


def _is_finite(val: Any) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _eval_rts(rts: List[Dict[str, Any]], t_loc: float) -> Tuple[float, float]:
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


def _eval_entity_screen_pos(ent: Dict[str, Any], t_query: float, pitch: Any = None) -> Optional[Tuple[float, float]]:
    """Evaluate entity screen (x, y) at time t_query using spawn_offset + cumulative action routes."""
    sp = ent.get("spawn_offset")
    if isinstance(sp, dict) and "x" in sp and "y" in sp:
        sx, sy = float(sp["x"]), float(sp["y"])
    elif ent.get("spawn_anchor") and pitch is not None:
        try:
            anch = ent["spawn_anchor"]
            if isinstance(anch, str):
                sx, sy = pitch.anchor_to_screen(anch)
            elif isinstance(anch, dict) and "x" in anch and "y" in anch:
                sx, sy = float(anch["x"]), float(anch["y"])
            else:
                return None
        except Exception:
            return None
    else:
        return None

    t_cur = float(ent.get("t_offset", 0.0))
    for a in ent.get("actions") or []:
        t0 = t_cur
        dur = float(a.get("duration_sec", 0.0))
        t_cur += dur
        rts = a.get("routes") or []
        if t_query <= t0:
            break
        elif t_query >= t0 + dur:
            dx, dy = _eval_rts(rts, dur)
            sx += dx
            sy += dy
        else:
            dx, dy = _eval_rts(rts, t_query - t0)
            sx += dx
            sy += dy
            break
    return sx, sy


def _make_pitch_for_timeline(tl: Dict[str, Any]):
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.common import normalize_view_id
    from pipeline.core.pitch import Pitch

    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    ren = tl.get("render") or {}
    w = tl.get("world") or {}
    raw_view = str(ren.get("view_id") or w.get("view_id") or "side_view")
    norm_view = normalize_view_id(raw_view)
    gs = str(ren.get("goal_side") or w.get("goal_side") or ("away" if ren.get("is_away_goal") else "home"))
    bg_ctx = resolve_background(
        {"view_id": norm_view, "original_view_id": raw_view, "goal_side": gs},
        paths_cfg,
    )
    return Pitch(bg_ctx=bg_ctx), norm_view, gs


def _flip_target_lr(target: Optional[str]) -> Optional[str]:
    if not isinstance(target, str):
        return target
    if "left" in target:
        return target.replace("left", "right")
    if "right" in target:
        return target.replace("right", "left")
    return target


def _mirror_pos_obj(obj: Any) -> Any:
    if isinstance(obj, dict) and "lateral_m" in obj:
        out = dict(obj)
        out["lateral_m"] = -float(out["lateral_m"])
        return out
    return obj


def _build_mirrored_scenario(sc: Dict[str, Any]) -> Dict[str, Any]:
    """Mirror a scenario from home -> away goal_side (or vice versa) with flipped lateral chirality."""
    m = copy.deepcopy(sc)
    m["id"] = f"{sc['id']}__mirror"
    m["title"] = f"{sc['title']} [MIRROR]"
    m["_is_mirror"] = True
    exp = m.get("expected")
    if isinstance(exp, dict) and isinstance(exp.get("flank_rule"), dict):
        fr = exp["flank_rule"]
        ef = str(fr.get("expected_foot") or "").lower()
        if ef in ("l", "r"):
            fr["expected_foot"] = "r" if ef == "l" else "l"
    pb = m.get("playbook")
    if not isinstance(pb, dict):
        return m
    old_gs = str(pb.get("goal_side") or "home")
    new_gs = "away" if old_gs == "home" else "home"
    pb["goal_side"] = new_gs
    pb["is_away_goal"] = (new_gs == "away")
    if pb.get("out_name"):
        pb["out_name"] = f"{pb['out_name']}_mirror"
    for k in ("target", "followup_target"):
        if k in pb:
            pb[k] = _flip_target_lr(pb[k])
    if "corner_side" in pb:
        pb["corner_side"] = "right" if pb["corner_side"] == "left" else "left"
    if "layoff_direction" in pb:
        pb["layoff_direction"] = "left" if pb["layoff_direction"] == "right" else "right"
    if isinstance(pb.get("spot_pos"), list) and len(pb["spot_pos"]) >= 2:
        pb["spot_pos"] = [-float(pb["spot_pos"][0]), -float(pb["spot_pos"][1])]
    if isinstance(pb.get("steps"), list):
        for st in pb["steps"]:
            if not isinstance(st, dict):
                continue
            if "finish_target" in st:
                st["finish_target"] = _flip_target_lr(st["finish_target"])
            if "corner_side" in st:
                st["corner_side"] = "right" if st["corner_side"] == "left" else "left"
    return m


def _load_sportmonks_goal_playbook(fixture_id: int, goal_index: int) -> Dict[str, Any]:
    from api.main import resolve_team_cast
    from pipeline.core.director_prefill import load_sportmonks_fixture_cached
    from pipeline.core.sportmonks_connector import (
        convert_sportmonks_goal_to_playbook,
        sportmonks_fixture_to_goal_records,
    )

    fx, _src = load_sportmonks_fixture_cached(fixture_id, source="cache", project_root=ROOT)
    recs = sportmonks_fixture_to_goal_records(fx, view="front_to_closeup_to_goal_replay", project_root=ROOT)
    if goal_index >= len(recs):
        raise IndexError(f"Sportmonks fixture {fixture_id} has only {len(recs)} goals (requested index {goal_index})")
    pb = convert_sportmonks_goal_to_playbook(recs[goal_index]["event_payload"], project_root=ROOT)
    pb["test_mode"] = False
    pb["face_mode"] = "stylized"
    pb["view"] = "front_to_closeup_to_goal_replay"
    pb["commentary_enabled"] = False
    pb["audio_enabled"] = False
    resolve_team_cast(pb)
    return pb


def _is_gk_entity(ent: Dict[str, Any]) -> bool:
    eid = str(ent.get("entity_id") or "").lower()
    role = str(ent.get("role") or "").lower()
    kit = str(ent.get("kit_id") or ent.get("kit") or "").lower()
    return role == "gk" or "player_gk" in eid or eid.endswith("_gk") or kit.startswith("gk")


def _extract_t_kick_and_shooter(tl: Dict[str, Any]) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    ge = tl.get("goal_event") or (tl.get("render") or {}).get("goal_event") or {}
    scorer_id = str(ge.get("scorer_id") or "").strip()
    entities = tl.get("entities") or []
    shooter_ent = None
    if scorer_id:
        for e in entities:
            if str(e.get("entity_id") or "") == scorer_id or str(e.get("player_id") or "") == scorer_id:
                shooter_ent = e
                break
    if shooter_ent is None:
        best_t = -1.0
        for e in entities:
            if _is_gk_entity(e):
                continue
            t_cur = float(e.get("t_offset", 0.0))
            for a in e.get("actions") or []:
                aid = str(a.get("action_id") or "")
                dur = float(a.get("duration_sec", 0.0))
                if any(aid.startswith(p) for p in SHOOT_ACTION_PREFIXES):
                    if t_cur >= best_t:
                        best_t = t_cur
                        shooter_ent = e
                t_cur += dur
    t_kick = None
    if ge.get("t_kick") is not None:
        t_kick = float(ge["t_kick"])
    elif ge.get("t_shot") is not None:
        t_kick = float(ge["t_shot"])
    if t_kick is None and shooter_ent is not None:
        t_cur = float(shooter_ent.get("t_offset", 0.0))
        last_shoot_t = None
        for a in shooter_ent.get("actions") or []:
            aid = str(a.get("action_id") or "")
            dur = float(a.get("duration_sec", 0.0))
            if any(aid.startswith(p) for p in SHOOT_ACTION_PREFIXES):
                last_shoot_t = t_cur + 0.45 * max(0.0, dur)
            t_cur += dur
        t_kick = last_shoot_t
    if t_kick is None and ge.get("t_goal") is not None:
        t_kick = max(0.0, float(ge["t_goal"]) - 0.55)
    return t_kick, shooter_ent


# ──────────────────────────────────────────────────────────────────────────────
# 9 NAMED INVARIANT CHECKS
# ──────────────────────────────────────────────────────────────────────────────

def check_asset_manifest(
    timelines: List[Tuple[str, Dict[str, Any]]],
    outfield_allowed: set[str],
    gk_allowed: set[str],
    front_celebs: set[str],
    check_disk: bool = True,
) -> Dict[str, Any]:
    legacy_hits: List[str] = []
    manifest_misses: List[str] = []
    disk_misses: List[str] = []
    checked_actions = 0

    for tag, tl in timelines:
        for ent in tl.get("entities") or []:
            eid = str(ent.get("entity_id") or "")
            pid = str(ent.get("player_id") or "").strip().lower()
            club = str(ent.get("club_id") or ent.get("club") or ent.get("team") or "").strip().lower()
            kit = str(ent.get("kit_id") or ent.get("kit") or ("gk_home" if _is_gk_entity(ent) else "home")).strip().lower()
            is_gk = _is_gk_entity(ent)
            allowed = gk_allowed if is_gk else outfield_allowed
            for act in ent.get("actions") or []:
                aid = str(act.get("action_id") or "").strip()
                if not aid:
                    continue
                checked_actions += 1
                if aid in EXCLUDED_LEGACY_ACTIONS:
                    legacy_hits.append(f"{tag}:{eid}:{aid}")
                elif aid not in allowed:
                    manifest_misses.append(f"{tag}:{eid}({'gk' if is_gk else 'outfield'}):{aid}")
                elif check_disk and club and pid:
                    kit_dir = "gk_home" if is_gk and kit in ("gk", "gk_away", "gk_home") else kit
                    act_dir = ROOT / "assets" / "actions_stylized" / club / kit_dir / pid / aid
                    if not act_dir.is_dir():
                        disk_misses.append(f"{club}/{kit_dir}/{pid}/{aid}")
                    else:
                        cam_dirs = [d for d in act_dir.iterdir() if d.is_dir() and d.name.startswith("CAM_")]
                        if not cam_dirs:
                            disk_misses.append(f"{club}/{kit_dir}/{pid}/{aid}(no CAM_*)")

    if legacy_hits or manifest_misses:
        return {
            "name": "ASSET_MANIFEST",
            "status": "FAIL",
            "detail": f"legacy={legacy_hits[:5]}, unlisted={manifest_misses[:5]}",
            "metrics": {"checked": checked_actions, "legacy": len(legacy_hits), "unlisted": len(manifest_misses), "disk_missing": len(disk_misses)},
        }
    if disk_misses:
        return {
            "name": "ASSET_MANIFEST",
            "status": "WARN",
            "detail": f"{len(disk_misses)} disk asset(s) missing: {sorted(set(disk_misses))[:4]}",
            "metrics": {"checked": checked_actions, "legacy": 0, "unlisted": 0, "disk_missing": len(disk_misses)},
        }
    return {
        "name": "ASSET_MANIFEST",
        "status": "PASS",
        "detail": f"{checked_actions} actions valid (44/22 manifest" + (" + disk OK)" if check_disk else ")"),
        "metrics": {"checked": checked_actions, "legacy": 0, "unlisted": 0, "disk_missing": 0},
    }


def check_timing_sanity(tl: Dict[str, Any], expected: Dict[str, Any]) -> Dict[str, Any]:
    ren = tl.get("render") or {}
    dur = ren.get("duration_sec")
    issues: List[str] = []
    warnings: List[str] = []
    if not _is_finite(dur) or float(dur) <= 0.1:
        issues.append(f"invalid duration_sec={dur!r}")
        dur_f = 0.0
    else:
        dur_f = float(dur)

    for ent in tl.get("entities") or []:
        eid = str(ent.get("entity_id") or "")
        t_cur = float(ent.get("t_offset", 0.0))
        if not _is_finite(t_cur) or t_cur < -0.05:
            issues.append(f"{eid} invalid t_offset={t_cur!r}")
            t_cur = 0.0
        for idx, act in enumerate(ent.get("actions") or []):
            d_act = act.get("duration_sec")
            aid = str(act.get("action_id") or "")
            if not _is_finite(d_act):
                issues.append(f"{eid}[{idx}]({aid}) non-finite duration_sec={d_act!r}")
                continue
            df = float(d_act)
            if df < -1e-4:
                issues.append(f"{eid}[{idx}]({aid}) negative duration_sec={df:.3f}")
            if aid not in ("idle", "gk_idle", "gk_idle_ball", "disappointed") and df < 0.03:
                warnings.append(f"{eid}[{idx}]({aid}) clipped dur={df:.3f}s")
            t_cur += max(0.0, df)

    ge = tl.get("goal_event") or {}
    t_goal = ge.get("t_goal")
    t_kick, _ = _extract_t_kick_and_shooter(tl)
    if t_kick is not None and dur_f > 0 and (t_kick < -0.05 or t_kick > dur_f + 0.15):
        issues.append(f"t_kick={t_kick:.3f}s outside [0, {dur_f:.3f}]")
    if expected.get("is_goal") and t_goal is not None:
        tg = float(t_goal)
        if tg <= 0 or (dur_f > 0 and tg > dur_f + 0.15):
            issues.append(f"t_goal={tg:.3f}s outside (0, {dur_f:.3f}]")
        if t_kick is not None and tg < t_kick - 0.10:
            warnings.append(f"t_goal({tg:.3f}) < t_kick({t_kick:.3f})")

    if issues:
        return {"name": "TIMING_SANITY", "status": "FAIL", "detail": "; ".join(issues[:4]), "metrics": {"duration_sec": round(dur_f, 3)}}
    if warnings:
        return {"name": "TIMING_SANITY", "status": "WARN", "detail": "; ".join(warnings[:4]), "metrics": {"duration_sec": round(dur_f, 3)}}
    return {"name": "TIMING_SANITY", "status": "PASS", "detail": f"dur={dur_f:.2f}s, all actions valid", "metrics": {"duration_sec": round(dur_f, 3)}}


def check_ball_continuity(tl: Dict[str, Any]) -> Dict[str, Any]:
    ball_prop = None
    for p in tl.get("props") or []:
        if p.get("prop_entity_id") == "ball":
            ball_prop = p
            break
    if ball_prop is None:
        return {"name": "BALL_CONTINUITY", "status": "FAIL", "detail": "no ball prop in timeline", "metrics": {"max_jump_px": None}}

    segs = []
    for seg in ball_prop.get("mode_timeline") or []:
        anim = seg.get("anim") or {}
        pos = anim.get("pos") or []
        pts = [
            (float(pt["t"]), float(pt["x"]), float(pt["y"]))
            for pt in pos
            if _is_finite(pt.get("t")) and _is_finite(pt.get("x")) and _is_finite(pt.get("y"))
        ]
        if pts:
            pts.sort(key=lambda item: item[0])
            ts = float(seg.get("t_start", seg.get("start_sec", pts[0][0])))
            te = float(seg.get("t_end", seg.get("end_sec", pts[-1][0])))
            mode_name = str(seg.get("prop_mode_id") or seg.get("mode") or "")
            segs.append((ts, te, pts, mode_name))
    if not segs:
        return {"name": "BALL_CONTINUITY", "status": "WARN", "detail": "ball has no anim.pos keyframes", "metrics": {"max_jump_px": 0.0}}

    segs.sort(key=lambda item: item[0])
    max_jump = 0.0
    max_jump_desc = ""
    for i in range(len(segs) - 1):
        _, te_a, pts_a, mode_a = segs[i]
        ts_b, _, pts_b, mode_b = segs[i + 1]
        _, xa, ya = pts_a[-1]
        _, xb, yb = pts_b[0]
        dt = abs(ts_b - te_a)
        if dt <= 0.12:
            dist = math.hypot(xb - xa, yb - ya)
            if dist > max_jump:
                max_jump = dist
                max_jump_desc = f"seg{i}({mode_a})->seg{i+1}({mode_b}) @t={te_a:.2f}s->{ts_b:.2f}s: {dist:.1f}px"

    status = "PASS"
    if max_jump > 160.0:
        status = "FAIL"
    elif max_jump > 85.0:
        status = "WARN"
    detail = f"max_jump={max_jump:.1f}px" + (f" ({max_jump_desc})" if max_jump_desc else "")
    return {"name": "BALL_CONTINUITY", "status": status, "detail": detail, "metrics": {"max_jump_px": round(max_jump, 1)}}


def check_gk_and_wall(tl: Dict[str, Any], pitch: Any, expected: Dict[str, Any]) -> Dict[str, Any]:
    entities = tl.get("entities") or []
    gk_ent = next((e for e in entities if _is_gk_entity(e)), None)
    issues: List[str] = []
    warnings: List[str] = []

    gk_actions: List[str] = []
    if gk_ent is None:
        if expected.get("gk_required", True):
            issues.append("no GK entity found")
    else:
        for a in gk_ent.get("actions") or []:
            aid = str(a.get("action_id") or "")
            if aid and aid not in ("gk_idle", "gk_idle_ball", "idle"):
                if aid not in gk_actions:
                    gk_actions.append(aid)
        if expected.get("gk_required", True) and not gk_actions:
            warnings.append("GK only idle (no reaction action)")

    # Wall 9.15m check
    wall_dist_m: Optional[float] = None
    wall_ents = [
        e for e in entities
        if "wall" in str(e.get("entity_id") or "").lower()
        or any(str(a.get("action_id") or "") == "wall_jump" for a in e.get("actions") or [])
    ]
    if expected.get("expect_wall") or wall_ents:
        if expected.get("expect_wall") and not wall_ents:
            warnings.append("expected wall entities, found 0")
        else:
            fk_meta = (tl.get("metadata") or {}).get("free_kick_deadball") or {}
            fk_world = None
            if isinstance(fk_meta.get("fk_pos"), (list, tuple)) and len(fk_meta["fk_pos"]) >= 2:
                fk_world = pitch.screen_to_logical(float(fk_meta["fk_pos"][0]), float(fk_meta["fk_pos"][1]))
            else:
                # Fallback: ball position at t=0
                for p in tl.get("props") or []:
                    if p.get("prop_entity_id") == "ball":
                        for seg in p.get("mode_timeline") or []:
                            pos = (seg.get("anim") or {}).get("pos") or []
                            if pos:
                                fk_world = pitch.screen_to_logical(float(pos[0]["x"]), float(pos[0]["y"]))
                                break
                        break
            if fk_world is not None and wall_ents:
                dists = []
                for we in wall_ents:
                    wpos = _eval_entity_screen_pos(we, 0.1, pitch)
                    if wpos is not None:
                        wlx, wly = pitch.screen_to_logical(wpos[0], wpos[1])
                        dists.append(math.hypot(wlx - fk_world[0], wly - fk_world[1]))
                if dists:
                    wall_dist_m = sum(dists) / len(dists)
                    if abs(wall_dist_m - 9.15) > 2.5:
                        issues.append(f"wall_dist={wall_dist_m:.2f}m (expected ~9.15m)")
                    elif abs(wall_dist_m - 9.15) > 1.25:
                        warnings.append(f"wall_dist={wall_dist_m:.2f}m (expected ~9.15m)")

    # Min player separation (anti-overlap) across sample timestamps
    t_kick, _ = _extract_t_kick_and_shooter(tl)
    dur = float((tl.get("render") or {}).get("duration_sec") or 3.0)
    sample_ts = [0.2]
    if t_kick is not None:
        sample_ts.append(t_kick)
    sample_ts.append(min(dur * 0.7, dur - 0.1))

    # Exclude deliberate tackle victim pairs during tackle window
    tackle_eids = {
        str(e.get("entity_id") or "")
        for e in entities
        if any(str(a.get("action_id") or "") in ("get_tackled", "slide_tackle") for a in e.get("actions") or [])
    }
    min_sep_m: Optional[float] = None
    min_sep_pair = ""
    non_gk = [e for e in entities if not _is_gk_entity(e)]
    for ts in sample_ts:
        coords = []
        for e in non_gk:
            eid = str(e.get("entity_id") or "")
            # Ignore wall-to-wall spacing (walls intentionally stand shoulder-to-shoulder ~0.55m)
            is_wall = "wall" in eid.lower() or any(str(a.get("action_id") or "") == "wall_jump" for a in e.get("actions") or [])
            pos = _eval_entity_screen_pos(e, ts, pitch)
            if pos is not None:
                lx, ly = pitch.screen_to_logical(pos[0], pos[1])
                coords.append((eid, is_wall, lx, ly))
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                e1, w1, x1, y1 = coords[i]
                e2, w2, x2, y2 = coords[j]
                if w1 and w2:
                    continue
                if e1 in tackle_eids and e2 in tackle_eids:
                    continue
                d = math.hypot(x2 - x1, y2 - y1)
                if min_sep_m is None or d < min_sep_m:
                    min_sep_m = d
                    min_sep_pair = f"{e1}<->{e2}@{ts:.2f}s"

    if min_sep_m is not None:
        if min_sep_m < 0.55:
            issues.append(f"player overlap {min_sep_m:.2f}m ({min_sep_pair})")
        elif min_sep_m < 1.00:
            warnings.append(f"tight player sep {min_sep_m:.2f}m ({min_sep_pair})")

    gk_summary = ",".join(gk_actions[:3]) if gk_actions else "gk_idle"
    status = "FAIL" if issues else ("WARN" if warnings else "PASS")
    parts = [f"gk={gk_summary}"]
    if wall_dist_m is not None:
        parts.append(f"wall={wall_dist_m:.2f}m")
    if min_sep_m is not None:
        parts.append(f"min_sep={min_sep_m:.2f}m")
    if issues or warnings:
        parts.append("; ".join((issues + warnings)[:3]))
    return {
        "name": "GK_AND_WALL",
        "status": status,
        "detail": " | ".join(parts),
        "metrics": {
            "gk_action": gk_summary,
            "wall_dist_m": round(wall_dist_m, 2) if wall_dist_m is not None else None,
            "min_player_dist_m": round(min_sep_m, 2) if min_sep_m is not None else None,
        },
    }


def check_shooter_occlusion(tl: Dict[str, Any], norm_view: str, pitch: Any = None) -> Dict[str, Any]:
    """Exact line-of-sight occlusion check at t_kick (and t_goal) matching tests/test_3d_camera_ssot.py:507."""
    t_kick, shooter_ent = _extract_t_kick_and_shooter(tl)
    if shooter_ent is None or t_kick is None:
        return {
            "name": "SHOOTER_OCCLUSION",
            "status": "SKIP",
            "detail": "no shooter/t_kick detected",
            "metrics": {"occluded": False, "dx_px": None, "dy_px": None, "blocker": None},
        }

    shooter_eid = str(shooter_ent.get("entity_id") or "")
    ge = tl.get("goal_event") or {}
    check_times = [("t_kick", t_kick)]
    if ge.get("is_goal") and ge.get("t_goal") is not None:
        check_times.append(("t_goal", float(ge["t_goal"])))

    occlusions: List[Tuple[str, str, float, float]] = []
    closest_fg: Optional[Tuple[str, float, float]] = None

    for t_label, ts in check_times:
        spos = _eval_entity_screen_pos(shooter_ent, ts, pitch)
        if spos is None:
            continue
        lsx, lsy = spos
        for ent in tl.get("entities") or []:
            eid = str(ent.get("entity_id") or "")
            if eid == shooter_eid or _is_gk_entity(ent):
                continue
            epos = _eval_entity_screen_pos(ent, ts, pitch)
            if epos is None:
                continue
            sx, sy = epos
            dx = sx - lsx
            dy = sy - lsy
            if dy > 5.0:
                if closest_fg is None or abs(dx) < abs(closest_fg[1]):
                    closest_fg = (eid, dx, dy)
                if abs(dx) < 55.0:
                    occlusions.append((t_label, eid, dx, dy))

    if occlusions:
        t_label, blocker, dx, dy = occlusions[0]
        # In side_view this is a hard FAIL (exact match to test_3d_camera_ssot.py:507); in front_view flag WARN
        status = "FAIL" if norm_view == "side_view" else "WARN"
        return {
            "name": "SHOOTER_OCCLUSION",
            "status": status,
            "detail": f"{blocker} occludes {shooter_eid} @ {t_label} ({norm_view}): dx={dx:+.1f}px, dy={dy:+.1f}px",
            "metrics": {"occluded": True, "dx_px": round(dx, 1), "dy_px": round(dy, 1), "blocker": blocker},
        }
    if closest_fg is not None:
        blocker, dx, dy = closest_fg
        return {
            "name": "SHOOTER_OCCLUSION",
            "status": "PASS",
            "detail": f"clear (closest fg: {blocker} dx={dx:+.1f}px, dy={dy:+.1f}px)",
            "metrics": {"occluded": False, "dx_px": round(dx, 1), "dy_px": round(dy, 1), "blocker": blocker},
        }
    return {
        "name": "SHOOTER_OCCLUSION",
        "status": "PASS",
        "detail": "clear (no foreground actors)",
        "metrics": {"occluded": False, "dx_px": None, "dy_px": None, "blocker": None},
    }


def check_cross_view_ssot(
    tl12: Optional[Dict[str, Any]],
    tl3: Optional[Dict[str, Any]],
    meta: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if tl12 is None or tl3 is None:
        return {
            "name": "CROSS_VIEW_SSOT",
            "status": "SKIP",
            "detail": "single-act scenario",
            "metrics": {"max_world_drift_m": None, "t_goal_drift_s": None},
        }

    issues: List[str] = []
    warnings: List[str] = []

    # 1. Camera bounds check on both Act 1/2 and Act 3
    for tag, tl in (("act12", tl12), ("act3", tl3)):
        for idx, kf in enumerate(tl.get("camera_track") or []):
            z = kf.get("zoom", 1.0)
            cx = kf.get("cx", 1280.0)
            cy = kf.get("cy", 720.0)
            if not (_is_finite(z) and _is_finite(cx) and _is_finite(cy)):
                issues.append(f"{tag}.cam[{idx}] non-finite")
                break
            if float(z) < 0.99 or float(z) > 6.0:
                issues.append(f"{tag}.cam[{idx}] zoom={z} OOB")
                break
            if not (-200.0 <= float(cx) <= 2760.0 and -200.0 <= float(cy) <= 1640.0):
                issues.append(f"{tag}.cam[{idx}] center=({cx},{cy}) OOB")
                break

    # 2. Entity ID parity
    e1_map = {str(e.get("entity_id") or ""): e for e in tl12.get("entities") or []}
    e3_map = {str(e.get("entity_id") or ""): e for e in tl3.get("entities") or []}
    shared_ids = sorted(set(e1_map.keys()) & set(e3_map.keys()))
    only_act1 = sorted(set(e1_map.keys()) - set(e3_map.keys()))
    only_act3 = sorted(set(e3_map.keys()) - set(e1_map.keys()))
    if only_act1 or only_act3:
        warnings.append(f"entity diff act1_only={len(only_act1)} act3_only={len(only_act3)}")

    # 3. Timing drift (t_goal_act1 vs trim_offset + t_goal_act3)
    ge1 = tl12.get("goal_event") or {}
    ge3 = tl3.get("goal_event") or {}
    t_goal_1 = ge1.get("t_goal")
    t_goal_3 = ge3.get("t_goal")
    trim_start = float(
        (meta or {}).get("t_trim_start")
        or (meta or {}).get("trim_start_sec")
        or (meta or {}).get("act3_trim_start_sec")
        or (tl3.get("render") or {}).get("replay_trim_start_sec")
        or 0.0
    )
    t_goal_drift_s: Optional[float] = None
    if t_goal_1 is not None and t_goal_3 is not None:
        t_goal_drift_s = abs(float(t_goal_1) - (float(t_goal_3) + trim_start))
        if t_goal_drift_s > 0.35:
            warnings.append(f"t_goal_drift={t_goal_drift_s:.3f}s")

    # 4. World-coordinate drift of shared entities at t_kick / t_goal
    p1, v1, gs1 = _make_pitch_for_timeline(tl12)
    p3, v3, gs3 = _make_pitch_for_timeline(tl3)
    t_sample_1 = float(t_goal_1) if t_goal_1 is not None else 1.5
    t_sample_3 = float(t_goal_3) if t_goal_3 is not None else max(0.0, t_sample_1 - trim_start)
    flip_away_half = (v1 == "side_view" and gs1 == "away" and v3 == "goal_review")

    max_drift_m: Optional[float] = None
    max_drift_eid = ""
    for eid in shared_ids:
        pos1 = _eval_entity_screen_pos(e1_map[eid], t_sample_1, p1)
        pos3 = _eval_entity_screen_pos(e3_map[eid], t_sample_3, p3)
        if pos1 is None or pos3 is None:
            continue
        lx1, ly1 = p1.screen_to_logical(pos1[0], pos1[1])
        lx3, ly3 = p3.screen_to_logical(pos3[0], pos3[1])
        if flip_away_half:
            lx3, ly3 = -lx3, -ly3
        d = math.hypot(lx1 - lx3, ly1 - ly3)
        if max_drift_m is None or d > max_drift_m:
            max_drift_m = d
            max_drift_eid = eid

    if max_drift_m is not None:
        if max_drift_m > 7.0:
            issues.append(f"world_drift={max_drift_m:.2f}m ({max_drift_eid})")
        elif max_drift_m > 3.5:
            warnings.append(f"world_drift={max_drift_m:.2f}m ({max_drift_eid})")

    status = "FAIL" if issues else ("WARN" if warnings else "PASS")
    parts = [f"shared={len(shared_ids)}"]
    if max_drift_m is not None:
        parts.append(f"drift={max_drift_m:.2f}m")
    if t_goal_drift_s is not None:
        parts.append(f"dt_goal={t_goal_drift_s:.3f}s")
    if issues or warnings:
        parts.append("; ".join((issues + warnings)[:3]))
    return {
        "name": "CROSS_VIEW_SSOT",
        "status": status,
        "detail": " | ".join(parts),
        "metrics": {
            "max_world_drift_m": round(max_drift_m, 2) if max_drift_m is not None else None,
            "t_goal_drift_s": round(t_goal_drift_s, 3) if t_goal_drift_s is not None else None,
        },
    }


def check_outcome_and_scorebug(tl: Dict[str, Any], expected: Dict[str, Any]) -> Dict[str, Any]:
    exp_goal = bool(expected.get("is_goal", True))
    ge = tl.get("goal_event") or {}
    actual_goal = bool(ge.get("is_goal", False))
    issues: List[str] = []

    if actual_goal != exp_goal:
        issues.append(f"goal_event.is_goal={actual_goal} != expected {exp_goal}")

    # Inspect scorebug UI elements for score flip (gte(t, ...))
    ui_elems = tl.get("ui_elements") or []
    score_flips = [
        el for el in ui_elems
        if isinstance(el, dict)
        and el.get("type") == "drawtext"
        and isinstance(el.get("enable"), str)
        and "gte(t," in el["enable"]
        and str(el.get("text") or "").strip().isdigit()
    ]
    if not exp_goal and score_flips:
        issues.append(f"scorebug flipped ({len(score_flips)} gte drawtext) despite is_goal=False")
    if exp_goal and ui_elems and not score_flips:
        # Check if scorebug was enabled at all
        has_scorebug = any(
            isinstance(el, dict) and el.get("type") == "drawtext" and str(el.get("text") or "").strip().isdigit()
            for el in ui_elems
        )
        if has_scorebug:
            issues.append("scorebug did not flip despite is_goal=True")

    if issues:
        return {"name": "OUTCOME_AND_SCOREBUG", "status": "FAIL", "detail": "; ".join(issues), "metrics": {"is_goal": actual_goal, "score_flips": len(score_flips)}}
    return {
        "name": "OUTCOME_AND_SCOREBUG",
        "status": "PASS",
        "detail": f"is_goal={actual_goal}, score_flips={len(score_flips)}",
        "metrics": {"is_goal": actual_goal, "score_flips": len(score_flips)},
    }


def check_flank_rule(tl: Dict[str, Any], expected: Dict[str, Any]) -> Dict[str, Any]:
    flank_rule = expected.get("flank_rule")
    finish_prefix = expected.get("finish_action_prefix")
    if not flank_rule and not finish_prefix:
        return {"name": "FLANK_RULE", "status": "SKIP", "detail": "n/a", "metrics": {}}

    issues: List[str] = []
    details: List[str] = []
    entities = tl.get("entities") or []

    if isinstance(flank_rule, dict):
        passer_actor = str(flank_rule.get("passer_actor") or "").lower()
        exp_family = str(flank_rule.get("expected_family") or "")
        exp_foot = str(flank_rule.get("expected_foot") or "")
        passer_ent = next(
            (e for e in entities if passer_actor in str(e.get("player_id") or "").lower() or passer_actor in str(e.get("entity_id") or "").lower()),
            None,
        )
        if passer_ent is None:
            issues.append(f"passer '{passer_actor}' not found")
        else:
            flank_acts = [
                str(a.get("action_id") or "")
                for a in passer_ent.get("actions") or []
                if str(a.get("action_id") or "").startswith(("chip_", "pass_"))
            ]
            if not flank_acts:
                issues.append(f"no chip_*/pass_* action on {passer_actor}")
            else:
                actual_act = flank_acts[-1]
                details.append(f"flank={actual_act}")
                if exp_family and not actual_act.startswith(f"{exp_family}_"):
                    issues.append(f"expected {exp_family}_* but got {actual_act}")
                if exp_foot and not actual_act.endswith(f"_{exp_foot}"):
                    issues.append(f"expected foot _{exp_foot} but got {actual_act}")

    if finish_prefix:
        all_acts = [
            str(a.get("action_id") or "")
            for e in entities
            if not _is_gk_entity(e)
            for a in e.get("actions") or []
        ]
        matched = [a for a in all_acts if a.startswith(finish_prefix)]
        if not matched:
            issues.append(f"expected finish '{finish_prefix}*', not emitted")
        else:
            details.append(f"finish={matched[-1]}")

    if issues:
        return {"name": "FLANK_RULE", "status": "FAIL", "detail": "; ".join(issues) + (f" ({', '.join(details)})" if details else ""), "metrics": {}}
    return {"name": "FLANK_RULE", "status": "PASS", "detail": ", ".join(details) or "OK", "metrics": {}}


# ──────────────────────────────────────────────────────────────────────────────
# SCENARIO EXECUTION & OPTIONAL RENDER
# ──────────────────────────────────────────────────────────────────────────────

def _render_timeline_mp4(tl: Dict[str, Any], label: str) -> str:
    from config.path_resolver import load_paths_config
    from pipeline.timeline_to_composite import generate_composite_job

    RENDER_OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths_cfg_path = ROOT / "config" / "paths_config.json"
    paths_cfg = load_paths_config(paths_cfg_path)
    paths_cfg["face_mode"] = "stylized"
    job_payload = generate_composite_job(tl, paths_cfg)
    out_mp4 = RENDER_OUT_DIR / f"{label}.mp4"
    job_payload["out_file"] = str(out_mp4)
    job_payload["face_mode"] = "stylized"
    job_json = RENDER_OUT_DIR / f"{label}.job.json"
    job_json.write_text(json.dumps(job_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    cmd = [
        sys.executable,
        str(ENGINE_DIR / "worker_composite_layers.py"),
        "--job",
        str(job_json),
        "--paths",
        str(paths_cfg_path),
        "--face-mode",
        "stylized",
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"compositor exited with code {res.returncode}")
    real_mp4 = Path(job_payload.get("out_mp4") or out_mp4)
    if real_mp4.exists() and real_mp4.resolve() != out_mp4.resolve():
        shutil.copy2(real_mp4, out_mp4)
    return str(out_mp4)


def run_single_scenario(
    sc: Dict[str, Any],
    outfield_allowed: set[str],
    gk_allowed: set[str],
    front_celebs: set[str],
    mode: str = "timeline",
    check_disk: bool = True,
) -> Dict[str, Any]:
    sc_id = sc["id"]
    cat = sc.get("category", "unknown")
    title = sc.get("title", sc_id)
    if sc.get("status") == "unsupported":
        return {
            "id": sc_id,
            "category": cat,
            "title": title,
            "overall": "UNSUPPORTED",
            "elapsed_s": 0.0,
            "unsupported_reason": sc.get("unsupported_reason", ""),
            "unsupported_refs": sc.get("unsupported_refs", []),
            "checks": [],
            "summary_metrics": {},
        }

    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    t0 = time.perf_counter()
    checks: List[Dict[str, Any]] = []
    expected = sc.get("expected") or {}
    tl_main: Optional[Dict[str, Any]] = None
    tl_act12: Optional[Dict[str, Any]] = None
    tl_act3: Optional[Dict[str, Any]] = None
    meta_3act: Optional[Dict[str, Any]] = None

    # 1. SCHEMA_BUILD
    try:
        if sc.get("loader") == "sportmonks_cached_goal":
            pb = _load_sportmonks_goal_playbook(int(sc["fixture_id"]), int(sc.get("goal_index", 0)))
        else:
            pb = copy.deepcopy(sc["playbook"])

        if sc.get("run_3act"):
            pb_3act = copy.deepcopy(pb)
            pb_3act["view"] = "front_to_closeup_to_goal_replay"
            tl_act12, tl_act3, meta_3act = build_deadball_3act_timelines(
                pb_3act,
                base_out_name=f"suite_{sc_id}_3act",
                eff_face_mode="stylized",
            )
            tl_main = tl_act12
            if sc.get("loader") != "sportmonks_cached_goal":
                # Also verify single-act build with the declared playbook view
                _tl_single = generate_timeline_from_playbook(copy.deepcopy(pb))
                tl_main = _tl_single
        else:
            tl_main = generate_timeline_from_playbook(copy.deepcopy(pb))
        checks.append({
            "name": "SCHEMA_BUILD",
            "status": "PASS",
            "detail": "3-act + single OK" if sc.get("run_3act") else "timeline OK",
            "metrics": {},
        })
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        checks.append({
            "name": "SCHEMA_BUILD",
            "status": "FAIL",
            "detail": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=6),
            "metrics": {},
        })
        return {
            "id": sc_id,
            "category": cat,
            "title": title,
            "overall": "FAIL",
            "elapsed_s": round(elapsed, 2),
            "checks": checks,
            "summary_metrics": {},
        }

    # Build pitch for main timeline
    pitch_main, norm_view, _gs = _make_pitch_for_timeline(tl_main)
    all_tls: List[Tuple[str, Dict[str, Any]]] = [("main", tl_main)]
    if tl_act3 is not None:
        all_tls.append(("act3", tl_act3))

    do_disk = check_disk and not bool(expected.get("skip_local_asset_club_check", False))

    # 2..9 Invariants
    c_asset = check_asset_manifest(all_tls, outfield_allowed, gk_allowed, front_celebs, check_disk=do_disk)
    c_time = check_timing_sanity(tl_main, expected)
    c_ball = check_ball_continuity(tl_main)
    c_gk = check_gk_and_wall(tl_main, pitch_main, expected)
    # For 3-Act scenarios whose Act 1 is side_view (like Sportmonks), check occlusion on Act 1 if main != act12
    tl_occ = tl_act12 if (tl_act12 is not None and str((tl_act12.get("render") or {}).get("view_id") or "") == "side_view") else tl_main
    occ_pitch, occ_view, _ = _make_pitch_for_timeline(tl_occ)
    c_occ = check_shooter_occlusion(tl_occ, occ_view, occ_pitch)
    c_xview = check_cross_view_ssot(tl_act12, tl_act3, meta_3act)
    c_out = check_outcome_and_scorebug(tl_main, expected)
    c_flank = check_flank_rule(tl_main, expected)

    checks.extend([c_asset, c_time, c_ball, c_gk, c_occ, c_xview, c_out, c_flank])

    render_path = None
    if mode == "render":
        try:
            render_path = _render_timeline_mp4(tl_main, sc_id)
        except Exception as exc:
            checks.append({
                "name": "RENDER_SMOKE",
                "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}",
                "metrics": {},
            })

    overall = "PASS"
    for c in checks:
        if STATUS_RANK.get(c["status"], 0) > STATUS_RANK.get(overall, 0):
            overall = c["status"]

    elapsed = time.perf_counter() - t0
    summary_metrics = {
        "max_ball_jump_px": c_ball["metrics"].get("max_jump_px"),
        "min_player_dist_m": c_gk["metrics"].get("min_player_dist_m"),
        "wall_dist_m": c_gk["metrics"].get("wall_dist_m"),
        "gk_action": c_gk["metrics"].get("gk_action"),
        "occ_dx_px": c_occ["metrics"].get("dx_px"),
        "occ_dy_px": c_occ["metrics"].get("dy_px"),
        "occ_blocker": c_occ["metrics"].get("blocker"),
        "occ_hit": c_occ["metrics"].get("occluded"),
        "act13_drift_m": c_xview["metrics"].get("max_world_drift_m"),
        "act13_dt_goal_s": c_xview["metrics"].get("t_goal_drift_s"),
        "render_mp4": render_path,
    }
    return {
        "id": sc_id,
        "category": cat,
        "title": title,
        "overall": overall,
        "elapsed_s": round(elapsed, 2),
        "checks": checks,
        "summary_metrics": summary_metrics,
    }


def _load_scenarios(fixtures_dir: Path, categories: Optional[List[str]], subset: Optional[List[str]], mirror: bool) -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []
    for fp in sorted(fixtures_dir.glob("*.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        for sc in payload.get("scenarios") or []:
            cat = str(sc.get("category") or payload.get("category") or fp.stem)
            sc["category"] = cat
            if categories and cat not in categories:
                continue
            if subset and sc["id"] not in subset:
                continue
            scenarios.append(sc)
            if mirror and sc.get("status") != "unsupported" and sc.get("mirrorable"):
                scenarios.append(_build_mirrored_scenario(sc))
    return scenarios


def _format_markdown_report(results: List[Dict[str, Any]], args: argparse.Namespace) -> str:
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "UNSUPPORTED": 0}
    for r in results:
        counts[r["overall"]] = counts.get(r["overall"], 0) + 1

    lines = [
        "# OverTurbo Engine Scenario-Test-Harness Report",
        "",
        f"- **Mode**: `{args.mode}` | **Mirror**: `{args.mirror}` | **Total**: `{len(results)}`",
        f"- **Summary**: `PASS={counts['PASS']}` | `WARN={counts['WARN']}` | `FAIL={counts['FAIL']}` | `UNSUPPORTED={counts['UNSUPPORTED']}`",
        "",
        "## Ampel-Tabelle",
        "",
        "| Status | Kategorie | Szenario | Ball-Sprung (px) | Min-Abstand (m) | Verdeckung `(dx, dy)` px | Act1<->3 Drift (m / s) | GK-Action | Befund / Ursache |",
        "|---|---|---|---:|---:|---|---|---|---|",
    ]
    for r in results:
        sm = r.get("summary_metrics") or {}
        if r["overall"] == "UNSUPPORTED":
            refs = ", ".join(r.get("unsupported_refs") or [])
            reason = f"{r.get('unsupported_reason', '')} ({refs})"
            lines.append(f"| `UNSUPPORTED` | `{r['category']}` | `{r['id']}` | — | — | — | — | — | {reason} |")
            continue
        ball_s = f"{sm['max_ball_jump_px']}" if sm.get("max_ball_jump_px") is not None else "—"
        sep_s = f"{sm['min_player_dist_m']}" if sm.get("min_player_dist_m") is not None else "—"
        if sm.get("occ_dx_px") is not None:
            occ_s = f"({sm['occ_dx_px']:+.1f}, {sm['occ_dy_px']:+.1f})"
            if sm.get("occ_hit"):
                occ_s = f"**HIT** {occ_s} `{sm.get('occ_blocker')}`"
        else:
            occ_s = "clear"
        if sm.get("act13_drift_m") is not None or sm.get("act13_dt_goal_s") is not None:
            dm = f"{sm['act13_drift_m']}m" if sm.get("act13_drift_m") is not None else "—"
            dt = f"{sm['act13_dt_goal_s']}s" if sm.get("act13_dt_goal_s") is not None else "—"
            xview_s = f"{dm} / {dt}"
        else:
            xview_s = "—"
        gk_s = f"`{sm.get('gk_action') or '—'}`"
        bad = [f"{c['name']}: {c['detail']}" for c in r.get("checks") or [] if c["status"] in ("FAIL", "WARN")]
        cause = " ; ".join(bad) if bad else "OK"
        lines.append(f"| `{r['overall']}` | `{r['category']}` | `{r['id']}` | {ball_s} | {sep_s} | {occ_s} | {xview_s} | {gk_s} | {cause} |")

    lines.append("")
    lines.append("## Detail-Befunde (WARN / FAIL)")
    lines.append("")
    any_bad = False
    for r in results:
        if r["overall"] in ("WARN", "FAIL"):
            any_bad = True
            lines.append(f"### `{r['id']}` (`{r['overall']}`)")
            for c in r.get("checks") or []:
                if c["status"] in ("WARN", "FAIL"):
                    lines.append(f"- **{c['name']}** [`{c['status']}`]: {c['detail']}")
            lines.append("")
    if not any_bad:
        lines.append("Keine WARN- oder FAIL-Eintraege.")
    return "\n".join(lines) + "\n"


def _parse_multi(values: Optional[List[str]]) -> Optional[List[str]]:
    if not values:
        return None
    out: List[str] = []
    for v in values:
        for item in v.split(","):
            item = item.strip()
            if item:
                out.append(item)
    return out or None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OverTurbo Engine Scenario-Test-Harness")
    parser.add_argument("--mode", choices=("timeline", "render"), default="timeline")
    parser.add_argument("--category", nargs="*", default=None, help="Filter by category (e.g. penalty freekick corner)")
    parser.add_argument("--subset", nargs="*", default=None, help="Filter by scenario ID(s)")
    parser.add_argument("--mirror", action="store_true", help="Also run mirrored goal_side (home<->away) variants")
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="Markdown report path (JSON written alongside)")
    parser.add_argument("--fixtures-dir", default=str(DEFAULT_FIXTURES_DIR), help="Directory with declarative scenario JSONs")
    parser.add_argument("--skip-disk-check", action="store_true", help="Skip local stylized asset folder check on disk")
    parser.add_argument("--yes-many-renders", action="store_true", help="Allow rendering >10 clips in --mode render")
    args = parser.parse_args(argv)

    categories = _parse_multi(args.category)
    subset = _parse_multi(args.subset)
    scenarios = _load_scenarios(Path(args.fixtures_dir), categories, subset, mirror=args.mirror)
    if not scenarios:
        print("No scenarios matched filter.", file=sys.stderr)
        return 2

    active_count = sum(1 for s in scenarios if s.get("status") != "unsupported")
    if args.mode == "render" and active_count > 10 and not args.yes_many_renders:
        print(
            f"Refusing to render {active_count} clips at once. Use --subset/--category or pass --yes-many-renders.",
            file=sys.stderr,
        )
        return 2

    outfield_allowed, gk_allowed, front_celebs = _load_action_manifest()
    print(f"=== OverTurbo Scenario Suite (mode={args.mode}, mirror={args.mirror}, total={len(scenarios)}) ===")

    results: List[Dict[str, Any]] = []
    for sc in scenarios:
        res = run_single_scenario(
            sc,
            outfield_allowed=outfield_allowed,
            gk_allowed=gk_allowed,
            front_celebs=front_celebs,
            mode=args.mode,
            check_disk=not args.skip_disk_check,
        )
        results.append(res)
        sm = res.get("summary_metrics") or {}
        if res["overall"] == "UNSUPPORTED":
            print(f"[UNSUP] {res['id']:38s} | {res.get('unsupported_reason', '')[:85]}")
        else:
            bad = [f"{c['name']}:{c['status']}" for c in res["checks"] if c["status"] in ("FAIL", "WARN")]
            print(
                f"[{res['overall']:4s}]  {res['id']:38s} | {res['elapsed_s']:4.2f}s | "
                f"ball={sm.get('max_ball_jump_px')}px | sep={sm.get('min_player_dist_m')}m | "
                f"gk={sm.get('gk_action')} | {', '.join(bad) if bad else 'OK'}"
            )

    report_md = Path(args.report)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(_format_markdown_report(results, args), encoding="utf-8")
    report_json = report_md.with_suffix(".json")
    report_json.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    counts = {k: sum(1 for r in results if r["overall"] == k) for k in ("PASS", "WARN", "FAIL", "UNSUPPORTED")}
    print(f"=== Done: PASS={counts['PASS']} WARN={counts['WARN']} FAIL={counts['FAIL']} UNSUPPORTED={counts['UNSUPPORTED']} ===")
    print(f"Reports: {report_md} & {report_json}")
    return 1 if counts["FAIL"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
