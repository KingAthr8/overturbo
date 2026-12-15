"""
Selbstständiger Offline-Matchday-Tester (0 ElevenLabs-Credits, 0 Blender-Fallbacks).

Phase 1 (Dry-Run über alle Tore einer Matchday-JSON, < 10 s):
  Ingest -> Playbook -> 3-Akt-Timeline -> Composite-Job
  Prüft pro Tor:
    1. 0 ungecachte Klub-/Spieler-/Action-Fallbacks (strikt 16 lokale Core-15-Klubs + Disk-Assets)
    2. Timing-Sync: t_shot >= t_finish_start
    3. Keine negativen X-Koordinaten (x < 0) bei aktiven Akteuren
    4. Gültiger player_gk (gk_home) & Torrahmen-Z-Order (bg_goal_frame_* >= 1950.0 in Act 3)

Phase 2 (--render-archetypes, 0-Credit Silent Batch Render):
  Wendet Multi-Step-Rezepte auf #01 (long_freekick_layoff) und #22 (cross_header_post_rebound) an,
  rendert die 6 Archetypen (#01, #22, #25, #29, #31, #37) stumm im 3-Akt-Format nach
  tmp/last_matchday_goals/batch_check/ und schreibt dort summary.md.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Harte 0-Credit-Sperre VOR allen Engine-Imports
os.environ["OVERTURBO_TTS_PROVIDER"] = "none"
os.environ["OVERTURBO_FORCE"] = "0"

_ORIG_URLOPEN = urllib.request.urlopen


def _guarded_urlopen(url, *args, **kwargs):
    target = getattr(url, "full_url", str(url))
    if "elevenlabs" in str(target).lower():
        raise RuntimeError(f"BLOCKED ElevenLabs network call in 0-credit offline verifier: {target}")
    return _ORIG_URLOPEN(url, *args, **kwargs)


urllib.request.urlopen = _guarded_urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from pipeline.core.director_overrides import (
    DirectorOverrideRequest,
    build_director_override_playbook,
)
from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from pipeline.core.goal_review_replay import build_deadball_3act_timelines
from pipeline.core.matchday_ssot import (
    auto_resolve_kits_for_fixture,
    clamp_player_to_cached_roster,
    get_cached_club_players,
    get_locally_cached_clubs,
)
from pipeline.timeline_to_composite import generate_composite_job


FINISH_ACTION_PREFIXES = (
    "powershot",
    "finesse",
    "volley",
    "header",
    "chip",
    "tap_in",
    "freekick",
    "penalty",
    "sidefoot",
    "shot",
)

ACTIVE_ROLES = {
    "striker",
    "shooter",
    "passer",
    "creator",
    "taker",
    "freekick_taker",
    "penalty_taker",
    "corner_taker",
    "goalkeeper",
    "keeper",
    "gk",
    "layoff",
    "receiver",
    "challenger",
}


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")[:48] or "goal"


def _load_paths_cfg(face_mode: str = "stylized") -> Dict[str, Any]:
    from config.path_resolver import load_paths_config

    return load_paths_config(ROOT / "config" / "paths_config.json", face_mode=face_mode)


def _clamp_club(club_id: Optional[str], cached_clubs: List[str], exclude: Optional[Set[str]] = None) -> str:
    cid = str(club_id or "").strip().lower()
    excl = {c.lower() for c in (exclude or set())}
    if cid in cached_clubs and cid not in excl:
        return cid
    cands = [c for c in cached_clubs if c not in excl] or cached_clubs
    idx = int(hashlib.sha256(f"club:{cid}".encode("utf-8")).hexdigest()[:8], 16)
    return cands[idx % len(cands)]


def _load_matchday_fixtures(ssot_path: Path) -> Dict[int, Dict[str, Any]]:
    if not ssot_path.is_file():
        return {}
    try:
        raw = json.loads(ssot_path.read_text(encoding="utf-8-sig"))
        return {
            int(fx["fixture_id"]): fx
            for fx in (raw.get("fixtures") or [])
            if isinstance(fx, dict) and fx.get("fixture_id") is not None
        }
    except Exception:
        return {}


def _build_archetype_override(goal_idx: int) -> Optional[DirectorOverrideRequest]:
    if goal_idx == 1:
        return DirectorOverrideRequest(
            scene_origin="long_freekick_layoff",
            assist_type="header_layoff",
            assist_side="left",
            passer_id="vitalie_becker",
            layoff_player_id="katic",
            shooter_id="karaman",
            finish_type="volley",
            target_grid="top_center",
            commentary_note="Langer Freistoss, Kopfball-Ablage auf den Volley",
            commentary_energy="traumtor",
        )
    if goal_idx == 22:
        return DirectorOverrideRequest(
            scene_origin="cross_header_post_rebound",
            assist_type="high_cross",
            assist_side="left",
            passer_id="raum",
            first_shooter_id="orban",
            shooter_id="nusa",
            finish_type="tap_in",
            target_grid="bottom_right",
            commentary_note="Flanke, Kopfball an den Pfosten und Nachschuss",
            commentary_energy="standard",
        )
    return None


def _sanitize_goal_event(
    goal_rec: Dict[str, Any],
    cached_clubs: List[str],
    fixtures_by_id: Dict[int, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Normalisiert ein Matchday-Tor strikt auf lokal gecachte Core-15-Klubs & Spieler."""
    draft = dict(goal_rec.get("inbox_draft") or {})
    if "event_payload" in draft and isinstance(draft["event_payload"], dict):
        draft = dict(draft["event_payload"])

    raw_home = str(draft.get("home_team") or "").strip().lower()
    raw_away = str(draft.get("away_team") or "").strip().lower()
    raw_atk = str(draft.get("attacking_team") or raw_home).strip().lower()

    home_club = _clamp_club(raw_home, cached_clubs)
    away_club = _clamp_club(raw_away, cached_clubs, exclude={home_club})
    club_remap = {raw_home: home_club, raw_away: away_club}

    atk_club = club_remap.get(raw_atk, home_club if raw_atk == raw_home else away_club)
    if atk_club not in (home_club, away_club):
        atk_club = home_club
    def_club = away_club if atk_club == home_club else home_club

    fx_id = goal_rec.get("fixture_id")
    fx = fixtures_by_id.get(int(fx_id)) if fx_id is not None else None
    fixture_ctx: Dict[str, Any] = {}
    if fx and fx.get("home", {}).get("club") == home_club and fx.get("away", {}).get("club") == away_club:
        fixture_ctx = {
            "home_kit": fx.get("home", {}).get("kit") or "home",
            "away_kit": fx.get("away", {}).get("kit") or "home",
            "home_gk_kit": fx.get("home", {}).get("gk_kit") or "gk_home",
            "away_gk_kit": fx.get("away", {}).get("gk_kit") or "gk_home",
            "stadium": fx.get("stadium"),
        }
    else:
        kits = auto_resolve_kits_for_fixture(home_club, away_club, project_root=ROOT)
        fixture_ctx = {
            "home_kit": kits["home_kit"],
            "away_kit": kits["away_kit"],
            "home_gk_kit": kits["home_gk_kit"],
            "away_gk_kit": kits["away_gk_kit"],
        }

    # Sicherstellen, dass nur wirklich lokal gecachte Kits verwendet werden
    if fixture_ctx["away_kit"] != "home":
        if not (ROOT / "assets" / "actions_stylized" / away_club / fixture_ctx["away_kit"]).is_dir():
            fixture_ctx["away_kit"] = "home"

    used_atk: Set[str] = set()
    shooter = clamp_player_to_cached_roster(
        draft.get("shooter_id") or "striker", atk_club, is_gk=False, project_root=ROOT
    )
    if shooter:
        used_atk.add(shooter)

    passer = None
    if draft.get("passer_id"):
        passer = clamp_player_to_cached_roster(
            draft.get("passer_id"), atk_club, is_gk=False, project_root=ROOT, exclude=used_atk
        )
        if passer:
            used_atk.add(passer)

    receiver = None
    if draft.get("receiver_id"):
        receiver = clamp_player_to_cached_roster(
            draft.get("receiver_id"), atk_club, is_gk=False, project_root=ROOT, exclude=used_atk
        )
        if receiver:
            used_atk.add(receiver)

    target_p = None
    if draft.get("target_player_id"):
        target_p = clamp_player_to_cached_roster(
            draft.get("target_player_id"), atk_club, is_gk=False, project_root=ROOT, exclude=used_atk
        )
        if target_p:
            used_atk.add(target_p)

    gk = clamp_player_to_cached_roster(
        draft.get("goalkeeper_id") or "gk", def_club, is_gk=True, project_root=ROOT
    )
    defender = clamp_player_to_cached_roster(
        draft.get("defender_id") or "def", def_club, is_gk=False, project_root=ROOT
    )

    draft["home_team"] = home_club
    draft["away_team"] = away_club
    draft["attacking_team"] = atk_club
    draft["defending_team"] = def_club
    draft["home_kit"] = fixture_ctx["home_kit"]
    draft["away_kit"] = fixture_ctx["away_kit"]
    draft["shooter_id"] = shooter
    draft["passer_id"] = passer
    draft["receiver_id"] = receiver
    draft["target_player_id"] = target_p
    draft["goalkeeper_id"] = gk
    draft["defender_id"] = defender
    draft["run_mode"] = "competitive_mode"
    draft["commentary_enabled"] = False
    draft["view"] = "front_to_closeup_to_goal_replay"

    # Bei Klub-Remap oder fehlenden Spielern: attackierende Zusatzspieler ggf. säubern
    if isinstance(draft.get("attacking_players"), list):
        clamped_extra = []
        for ap in draft["attacking_players"]:
            cp = clamp_player_to_cached_roster(ap, atk_club, is_gk=False, project_root=ROOT, exclude=used_atk)
            if cp:
                clamped_extra.append(cp)
                used_atk.add(cp)
        draft["attacking_players"] = clamped_extra or None

    return draft, fixture_ctx


def _build_playbook_for_goal(
    goal_rec: Dict[str, Any],
    cached_clubs: List[str],
    fixtures_by_id: Dict[int, Dict[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    goal_idx = int(goal_rec.get("index") or 0)
    ev, fixture_ctx = _sanitize_goal_event(goal_rec, cached_clubs, fixtures_by_id)
    override = _build_archetype_override(goal_idx)

    if override is not None:
        _, pb_dict = build_director_override_playbook(
            ev,
            override,
            fixture_ctx=fixture_ctx,
            project_root=ROOT,
        )
        recipe_tag = override.scene_origin
    else:
        allowed = set(MatchEventPayload.model_fields.keys())
        clean_ev = {k: v for k, v in ev.items() if k in allowed and v is not None}
        payload_obj = MatchEventPayload(**clean_ev)
        pb_dict = convert_match_event_to_playbook(payload_obj, project_root=ROOT)
        recipe_tag = str(pb_dict.get("playbook_type") or ev.get("event_type") or "open_play")

    pb_dict["home_kit"] = fixture_ctx["home_kit"]
    pb_dict["away_kit"] = fixture_ctx["away_kit"]
    pb_dict["home_gk_kit"] = fixture_ctx["home_gk_kit"]
    pb_dict["away_gk_kit"] = fixture_ctx["away_gk_kit"]
    pb_dict["face_mode"] = "stylized"
    pb_dict["test_mode"] = False
    pb_dict["commentary_enabled"] = False
    pb_dict["tts_provider"] = "none"
    pb_dict["view"] = "front_to_closeup_to_goal_replay"
    if fixture_ctx.get("stadium"):
        pb_dict.setdefault("match_context", {})["stadium"] = fixture_ctx["stadium"]

    return pb_dict, recipe_tag


def _check_action_assets_on_disk(
    timeline: Dict[str, Any],
    cached_clubs_set: Set[str],
    cached_rosters: Dict[str, Dict[str, Set[str]]],
) -> List[str]:
    issues: List[str] = []
    actions_root = ROOT / "assets" / "actions_stylized"
    for ent in timeline.get("entities") or []:
        eid = str(ent.get("entity_id") or "")
        if not eid.startswith("player_"):
            continue
        club = str(ent.get("club_id") or "").strip().lower()
        pid = str(ent.get("player_id") or "").strip().lower()
        role = str(ent.get("role") or "").strip().lower()
        is_gk = eid == "player_gk" or role in ("goalkeeper", "keeper", "gk")
        kit = str(ent.get("kit_id") or ent.get("kit") or ("gk_home" if is_gk else "home")).strip().lower()

        if club not in cached_clubs_set:
            issues.append(f"uncached_club:{eid}={club}")
            continue
        pool = cached_rosters[club]["gk"] if is_gk else cached_rosters[club]["field"]
        if pid not in pool:
            issues.append(f"uncached_player:{eid}={club}/{pid}")
            continue

        for act in ent.get("actions") or []:
            act_id = str(act.get("action_id") or "").strip()
            view = str(act.get("view") or "").strip()
            if not act_id or not view:
                continue
            vdir = actions_root / club / kit / pid / act_id / view
            if not vdir.is_dir() or not any(vdir.glob("*.webp")):
                issues.append(f"missing_asset:{club}/{kit}/{pid}/{act_id}/{view}")
    return issues


def _check_timing_sync(timeline: Dict[str, Any]) -> Tuple[bool, str]:
    ge = timeline.get("goal_event") or {}
    t_goal = ge.get("t_goal")
    t_shot_raw = ge.get("t_shot")
    if t_shot_raw is None:
        return True, "no_t_shot"
    t_shot = float(t_shot_raw)
    t_goal_f = float(t_goal) if t_goal is not None else (t_shot + 1.0)

    scorer_eid = str(ge.get("scorer_id") or "").strip().lower()
    scorer_pid = str(ge.get("scoring_player") or "").strip().lower()
    finish_starts: List[float] = []
    for ent in timeline.get("entities") or []:
        eid = str(ent.get("entity_id") or "").strip().lower()
        if not eid.startswith("player_") or eid == "player_gk" or "ambient" in eid:
            continue
        pid = str(ent.get("player_id") or "").strip().lower()
        if scorer_eid and eid != scorer_eid and (not scorer_pid or pid != scorer_pid):
            continue
        cur_t = 0.0
        for act in ent.get("actions") or []:
            aid = str(act.get("action_id") or "").lower()
            t_s = float(act["t_start"]) if "t_start" in act else cur_t
            dur = float(act.get("duration_sec", 0.0) or 0.0)
            if any(aid.startswith(pfx) for pfx in FINISH_ACTION_PREFIXES):
                if t_s <= t_goal_f + 0.15:
                    finish_starts.append(t_s)
            cur_t = t_s + dur

    if not finish_starts:
        return True, f"t_shot={t_shot:.2f}(no_finish_act)"

    t_finish_start = max(finish_starts)
    ok = t_shot >= (t_finish_start - 0.03)
    return ok, f"t_shot={t_shot:.2f},t_fin={t_finish_start:.2f}"


def _check_active_positions(timeline: Dict[str, Any], label: str) -> List[str]:
    bad: List[str] = []
    ge = timeline.get("goal_event") or {}
    scorer_eid = str(ge.get("scorer_id") or "").strip().lower()
    is_goal_review = label == "act3" or "goal_review" in str((timeline.get("render") or {}).get("view") or "").lower()

    for ent in timeline.get("entities") or []:
        eid = str(ent.get("entity_id") or "")
        if not eid.startswith("player_"):
            continue
        role = str(ent.get("role") or "").strip().lower()
        if "ambient" in eid or "wall" in eid or role in ("ambient", "wall", "crowd"):
            continue
        # In Act 3 (schmale 3D-Torkamera) stehen Eckball-Schützen / Flanken-Geber regulär an der
        # Seitenlinie außerhalb des 9:16-Frustums (x < 0 -> Frustum-Culling). Dort prüfen wir
        # Torwart, Torschütze & zentrale Strafraum-Akteure.
        if is_goal_review:
            first_aid = str(((ent.get("actions") or [{}])[0]).get("action_id") or "").lower()
            if eid == "player_kicker" or (
                eid not in ("player_gk", scorer_eid)
                and (first_aid.startswith("chip_") or first_aid.startswith("corner_") or role in ("passer", "creator", "taker"))
            ):
                continue

        sp = ent.get("spawn_offset") or {}
        base_x = float(sp.get("x", 0.0) or 0.0)
        if base_x < 0.0:
            bad.append(f"{label}:{eid}.spawn_x={base_x:.1f}")
            continue
        acc_dx = 0.0
        for act in ent.get("actions") or []:
            routes = act.get("routes") or []
            if routes:
                for pt in routes:
                    abs_x = base_x + acc_dx + float(pt.get("x", 0.0) or 0.0)
                    if abs_x < 0.0:
                        bad.append(f"{label}:{eid}.route_x={abs_x:.1f}")
                        break
                else:
                    acc_dx += float(routes[-1].get("x", 0.0) or 0.0)
                    continue
                break
    return bad


def _check_gk_and_goal_z(
    tl_act12: Dict[str, Any],
    tl_act3: Dict[str, Any],
    comp_act3: Dict[str, Any],
) -> List[str]:
    issues: List[str] = []
    for lbl, tl in (("act12", tl_act12), ("act3", tl_act3)):
        gks = [e for e in (tl.get("entities") or []) if str(e.get("entity_id") or "") == "player_gk"]
        if not gks:
            issues.append(f"missing_gk:{lbl}")
        else:
            gk = gks[0]
            if not gk.get("actions"):
                issues.append(f"empty_gk_actions:{lbl}")
            gk_kit = str(gk.get("kit_id") or gk.get("kit") or "").lower()
            if gk_kit != "gk_home":
                issues.append(f"gk_kit_{gk_kit}:{lbl}")

    # Torrahmen-Z-Order in Act 3 (goal_review) prüfen
    goal_frame_layers = [
        layer
        for layer in (comp_act3.get("layers") or [])
        if "bg_goal_frame" in str(layer.get("name") or "")
    ]
    if not goal_frame_layers:
        issues.append("missing_bg_goal_frame_act3")
    else:
        max_z = max(float((l.get("placement") or {}).get("z_index", 0.0)) for l in goal_frame_layers)
        if max_z < 1950.0:
            issues.append(f"low_z_goal_frame:{max_z:.1f}<1950")
    return issues


def run_phase1_dry_run(
    goals: List[Dict[str, Any]],
    cached_clubs: List[str],
    fixtures_by_id: Dict[int, Dict[str, Any]],
    paths_cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    cached_clubs_set = set(cached_clubs)
    cached_rosters: Dict[str, Dict[str, Set[str]]] = {}
    for c in cached_clubs:
        pool = get_cached_club_players(c, project_root=ROOT)
        cached_rosters[c] = {"field": set(pool["field"]), "gk": set(pool["gk"])}

    results: List[Dict[str, Any]] = []
    for rec in goals:
        idx = int(rec.get("index") or 0)
        match_lbl = str(rec.get("match") or "")
        minute = str(rec.get("minute") or "")
        scorer = str(rec.get("scorer_real") or "")
        t0 = time.perf_counter()
        row: Dict[str, Any] = {
            "index": idx,
            "match": match_lbl,
            "minute": minute,
            "scorer": scorer,
            "recipe": "",
            "ok": False,
            "uncached": [],
            "timing_ok": False,
            "timing_info": "",
            "neg_x": [],
            "gk_z": [],
            "error": None,
            "elapsed_ms": 0.0,
            "playbook": None,
            "tl_act12": None,
            "tl_act3": None,
            "meta": None,
        }
        try:
            pb_dict, recipe_tag = _build_playbook_for_goal(rec, cached_clubs, fixtures_by_id)
            row["recipe"] = recipe_tag
            base_name = f"verify_md_g{idx:02d}_{_slugify(scorer)}"
            tl_act12, tl_act3, meta = build_deadball_3act_timelines(
                pb_dict,
                base_out_name=base_name,
                eff_face_mode="stylized",
            )
            comp_act12 = generate_composite_job(tl_act12, paths_cfg)
            comp_act3 = generate_composite_job(tl_act3, paths_cfg)
            _ = comp_act12  # sicherstellen, dass Act12 Composite fehlerfrei baut

            uncached = _check_action_assets_on_disk(tl_act12, cached_clubs_set, cached_rosters)
            uncached += _check_action_assets_on_disk(tl_act3, cached_clubs_set, cached_rosters)
            # Deduplizieren mit Reihenfolge
            uncached = list(dict.fromkeys(uncached))

            t_ok12, t_info12 = _check_timing_sync(tl_act12)
            t_ok3, t_info3 = _check_timing_sync(tl_act3)
            timing_ok = bool(t_ok12 and t_ok3)
            timing_info = f"A12({t_info12}) A3({t_info3})"

            neg_x = _check_active_positions(tl_act12, "act12") + _check_active_positions(tl_act3, "act3")
            gk_z = _check_gk_and_goal_z(tl_act12, tl_act3, comp_act3)

            row["uncached"] = uncached
            row["timing_ok"] = timing_ok
            row["timing_info"] = timing_info
            row["neg_x"] = neg_x
            row["gk_z"] = gk_z
            row["ok"] = (not uncached) and timing_ok and (not neg_x) and (not gk_z)
            row["playbook"] = pb_dict
            row["tl_act12"] = tl_act12
            row["tl_act3"] = tl_act3
            row["meta"] = meta
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        results.append(row)
    return results


def _print_phase1_table(results: List[Dict[str, Any]], total_sec: float) -> None:
    print("\n=== PHASE 1: OFFLINE MATCHDAY DRY-RUN (39 TORE, 0 CREDITS) ===")
    print(f"{'#':>3} | {'Status':<6} | {'Recipe':<25} | {'Cache':<5} | {'Sync':<4} | {'Pos':<4} | {'GK/Z':<4} | {'Match & Scorer'}")
    print("-" * 112)
    passed = 0
    for r in results:
        if r["ok"]:
            passed += 1
        st = "PASS" if r["ok"] else "FAIL"
        c_ok = "OK" if not r["uncached"] else f"E({len(r['uncached'])})"
        s_ok = "OK" if r["timing_ok"] else "FAIL"
        p_ok = "OK" if not r["neg_x"] else f"E({len(r['neg_x'])})"
        g_ok = "OK" if not r["gk_z"] else f"E({len(r['gk_z'])})"
        lbl = f"{r['match']} ({r['minute']} {r['scorer']})"
        print(f"{r['index']:>3} | {st:<6} | {r['recipe']:<25} | {c_ok:<5} | {s_ok:<4} | {p_ok:<4} | {g_ok:<4} | {lbl}")
        if not r["ok"]:
            detail_parts = []
            if r["error"]:
                detail_parts.append(f"ERR={r['error']}")
            if r["uncached"]:
                detail_parts.append(f"uncached={r['uncached'][:4]}")
            if not r["timing_ok"]:
                detail_parts.append(f"sync={r['timing_info']}")
            if r["neg_x"]:
                detail_parts.append(f"neg_x={r['neg_x'][:4]}")
            if r["gk_z"]:
                detail_parts.append(f"gk_z={r['gk_z'][:4]}")
            print(f"      -> {'; '.join(detail_parts)}")
    print("-" * 112)
    print(f"Phase 1 Ergebnis: {passed}/{len(results)} PASS in {total_sec:.2f}s (0 ElevenLabs-Credits, 0 Blender-Fallbacks)\n")


def _probe_mp4_duration(mp4_path: Path, paths_cfg: Dict[str, Any]) -> float:
    ffprobe = paths_cfg.get("ffprobe_exe") or paths_cfg.get("ffprobe") or "C:/tools/ffmpeg/bin/ffprobe.exe"
    if not Path(str(ffprobe)).exists():
        ffprobe = shutil.which("ffprobe") or "ffprobe"
    try:
        res = subprocess.run(
            [
                str(ffprobe),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return round(float((res.stdout or "0").strip() or 0.0), 2)
    except Exception:
        return 0.0


async def _render_archetypes_async(
    phase1_results: List[Dict[str, Any]],
    archetype_indices: List[int],
    out_dir: Path,
    paths_cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    import api.main as api_main

    # Nach api.main-Import (.env override=True!) TTS-Sperre sofort wieder erzwingen
    os.environ["OVERTURBO_TTS_PROVIDER"] = "none"
    os.environ["OVERTURBO_FORCE"] = "0"

    # Harter Blender-Schutz im Render-Lauf
    orig_run_and_stream = api_main.run_and_stream
    blender_triggers: List[str] = []

    async def _guarded_run_and_stream(cmd, *args, **kwargs):
        if cmd and "blender" in str(cmd[0]).lower():
            blender_triggers.append(" ".join(str(x) for x in cmd[:4]))
            raise RuntimeError(f"BLOCKED Blender fallback in 0-Blender-Fallback verifier: {cmd[:4]}")
        return await orig_run_and_stream(cmd, *args, **kwargs)

    api_main.run_and_stream = _guarded_run_and_stream
    out_dir.mkdir(parents=True, exist_ok=True)
    by_idx = {r["index"]: r for r in phase1_results}
    videos_out_dir = Path(paths_cfg.get("videos_output_dir", paths_cfg.get("videos_out_dir", ROOT / "output" / "videos")))

    render_rows: List[Dict[str, Any]] = []
    try:
        for idx in archetype_indices:
            rec = by_idx.get(idx)
            if not rec or not rec.get("tl_act12") or not rec.get("tl_act3"):
                render_rows.append({"index": idx, "ok": False, "error": "missing_phase1_timelines"})
                continue

            pb = rec["playbook"]
            tl12 = rec["tl_act12"]
            tl3 = rec["tl_act3"]
            meta = rec["meta"]
            slug = _slugify(f"{rec['match']}_{rec['scorer']}")
            base_name = f"verify_batch_g{idx:02d}_{slug[:28]}"
            job_id = f"verify_offline_g{idx:02d}_{int(time.time())}"
            pb_type = str(pb.get("playbook_type") or "open_play")

            # Aktuelle out_name konsistent auf base_name ausrichten
            tl12["out_name"] = f"{base_name}_act12_director"
            tl12.setdefault("render", {})["out_name"] = f"{base_name}_act12_director"
            tl3["out_name"] = f"{base_name}_act3_goal_review"
            tl3.setdefault("render", {})["out_name"] = f"{base_name}_act3_goal_review"

            t0 = time.perf_counter()
            print(f"[PHASE 2] Rendere Archetyp #{idx:02d} ({rec['match']} — {rec['scorer']}, {rec['recipe']}) ...", flush=True)
            await api_main.run_deadball_3act_pipeline(
                tl_act12=tl12,
                tl_act3=tl3,
                meta=meta,
                job_id=job_id,
                base_out_name=base_name,
                pb_type=pb_type,
                face_mode="stylized",
            )
            elapsed = round(time.perf_counter() - t0, 1)
            job_state = dict(api_main.JOB_STORE.get(job_id) or {})

            mc = (tl12.get("render") or {}).get("match_context") or {}
            ht = mc.get("home_team", "")
            at = mc.get("away_team", "")
            match_folder = (tl12.get("render") or {}).get("match_folder", "") or (f"{ht}_{at}".lower() if ht and at else "")
            src_mp4 = ((videos_out_dir / match_folder) if match_folder else videos_out_dir) / f"{base_name}_3act_goal_replay.mp4"
            dst_mp4 = out_dir / f"goal_{idx:02d}_{_slugify(rec['scorer'])}_{_slugify(rec['recipe'])}.mp4"

            ok = job_state.get("status") == "success" and src_mp4.is_file()
            dur_s = 0.0
            size_mb = 0.0
            if ok:
                shutil.copy2(src_mp4, dst_mp4)
                dur_s = _probe_mp4_duration(dst_mp4, paths_cfg)
                size_mb = round(dst_mp4.stat().st_size / (1024 * 1024), 2)

            render_rows.append(
                {
                    "index": idx,
                    "match": rec["match"],
                    "minute": rec["minute"],
                    "scorer": rec["scorer"],
                    "recipe": rec["recipe"],
                    "ok": ok,
                    "mp4": str(dst_mp4) if ok else "",
                    "duration_s": dur_s,
                    "size_mb": size_mb,
                    "elapsed_s": elapsed,
                    "blender_triggers": len(blender_triggers),
                    "error": None if ok else (job_state.get("detail") or f"status={job_state.get('status')}"),
                }
            )
            print(
                f"[PHASE 2] #{idx:02d} -> {'OK' if ok else 'FAIL'} ({dur_s:.2f}s, {size_mb:.2f} MB, render={elapsed}s)",
                flush=True,
            )
    finally:
        api_main.run_and_stream = orig_run_and_stream

    return render_rows


def _write_summary_md(
    out_dir: Path,
    phase1_results: List[Dict[str, Any]],
    phase1_sec: float,
    phase2_rows: List[Dict[str, Any]],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1_pass = sum(1 for r in phase1_results if r["ok"])
    p2_pass = sum(1 for r in phase2_rows if r["ok"])
    lines = [
        "# Offline Matchday Verification Summary",
        "",
        f"- **Phase 1 (39-Goal Dry-Run):** `{p1_pass}/{len(phase1_results)}` PASS in `{phase1_sec:.2f}s`",
        f"- **Phase 2 (6-Archetype Silent Render):** `{p2_pass}/{len(phase2_rows)}` PASS",
        "- **ElevenLabs Credits Used:** `0` (`OVERTURBO_TTS_PROVIDER=none` + URL guard)",
        "- **Blender Fallbacks:** `0` (strict Core-15 cache + Blender process guard)",
        "",
        "## Phase 2 — Rendered Archetype Videos",
        "",
        "| # | Match | Scorer | Recipe | Status | Duration | Size | Render Time | Output MP4 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in phase2_rows:
        st = "PASS" if r["ok"] else f"FAIL ({r.get('error')})"
        mp4_cell = f"`{Path(r['mp4']).name}`" if r.get("mp4") else "-"
        lines.append(
            f"| #{r['index']:02d} | {r.get('match','')} | {r.get('scorer','')} ({r.get('minute','')}) "
            f"| `{r.get('recipe','')}` | {st} | {r.get('duration_s',0):.2f}s | {r.get('size_mb',0):.2f} MB "
            f"| {r.get('elapsed_s',0):.1f}s | {mp4_cell} |"
        )

    lines.extend(
        [
            "",
            "## Phase 1 — All 39 Goals Structural Matrix",
            "",
            "| # | Match | Scorer | Recipe | Status | Cache | Sync | Pos | GK/Z |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for r in phase1_results:
        lines.append(
            f"| #{r['index']:02d} | {r['match']} | {r['scorer']} ({r['minute']}) | `{r['recipe']}` "
            f"| {'PASS' if r['ok'] else 'FAIL'} | {'OK' if not r['uncached'] else len(r['uncached'])} "
            f"| {'OK' if r['timing_ok'] else 'FAIL'} | {'OK' if not r['neg_x'] else len(r['neg_x'])} "
            f"| {'OK' if not r['gk_z'] else len(r['gk_z'])} |"
        )

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Overturbo Offline Matchday Verifier (0 Credits, 0 Blender)")
    parser.add_argument(
        "--matchday-goals",
        default=str(ROOT / "tmp" / "last_matchday_goals" / "matchday_goals.json"),
        help="Pfad zur Matchday-Goals JSON",
    )
    parser.add_argument(
        "--matchday-ssot",
        default=str(ROOT / "data" / "matchdays" / "md_13.json"),
        help="Pfad zur Spieltags-SSOT JSON",
    )
    parser.add_argument(
        "--render-archetypes",
        action="store_true",
        help="Phase 2: Rendert die 6 Archetypen stumm (0 Credits) nach --out-dir",
    )
    parser.add_argument(
        "--archetypes",
        default="1,22,25,29,31,37",
        help="Komma-getrennte 1-basierte Tor-Indizes für Phase 2",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "tmp" / "last_matchday_goals" / "batch_check"),
        help="Ausgabeordner für Phase-2-MP4s und summary.md",
    )
    args = parser.parse_args()

    goals_path = Path(args.matchday_goals)
    if not goals_path.is_file():
        print(f"[ERROR] Matchday-Goals JSON nicht gefunden: {goals_path}", file=sys.stderr)
        return 2

    raw = json.loads(goals_path.read_text(encoding="utf-8-sig"))
    goals = list(raw.get("goals") or [])
    cached_clubs = get_locally_cached_clubs(ROOT)
    fixtures_by_id = _load_matchday_fixtures(Path(args.matchday_ssot))
    paths_cfg = _load_paths_cfg(face_mode="stylized")

    t0 = time.perf_counter()
    p1_results = run_phase1_dry_run(goals, cached_clubs, fixtures_by_id, paths_cfg)
    p1_sec = time.perf_counter() - t0
    _print_phase1_table(p1_results, p1_sec)

    p2_rows: List[Dict[str, Any]] = []
    out_dir = Path(args.out_dir)
    if args.render_archetypes:
        archetype_indices = [int(x.strip()) for x in args.archetypes.split(",") if x.strip().isdigit()]
        p2_rows = asyncio.run(_render_archetypes_async(p1_results, archetype_indices, out_dir, paths_cfg))
        summary_path = _write_summary_md(out_dir, p1_results, p1_sec, p2_rows)
        print(f"\n[SUMMARY] Geschrieben nach: {summary_path}")

    p1_all_ok = all(r["ok"] for r in p1_results)
    p2_all_ok = all(r["ok"] for r in p2_rows) if p2_rows else True
    return 0 if (p1_all_ok and p2_all_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
