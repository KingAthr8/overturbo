"""Layer 1/2: Explicit defender-vs-attacker matchup resolver (`DefenderMatchup`).

Separates explicit 1v1 defender assignments (tight press, chasing recovery,
or lost marker) from Layer 3 rest-defense chains (`defense_behavior.py`).
Active duels (`aerial_challenge`, `failed_clearance`, `tackle_duel`) remain
handled by the existing open-play primitives (`aerial_duel`, `clearance_fail`,
`tackle`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

VALID_MATCHUP_MODES = (
    "auto",
    "tight_press",
    "chase_trailing",
    "lost_marker",
    "aerial_challenge",
    "block",
    "slide_tackle_miss",
    "slide_tackle_foul",
)
EXPLICIT_TACKLE_MATCHUP_MODES = ("slide_tackle_miss", "slide_tackle_foul")
PRIMITIVE_DUEL_MODES = ("failed_clearance", "tackle_duel")
VALID_TARGET_ROLES = ("shooter", "passer", "striker", "taker")
_AERIAL_STRIKE_PREFIXES = ("header", "volley", "scissor_kick")

# In-memory mtime-keyed cache for club roster + player height_cm (eliminates repeated Disk-I/O per Act/Poll)
_ROSTER_HEIGHT_CACHE: Dict[Tuple[str, str], Tuple[float, Tuple[List[str], Dict[str, int], Dict[str, int]]]] = {}

MAX_JOCKEY_SPEED_MPS: float = 4.2
MAX_FAST_RUN_SPEED_MPS: float = 6.8
MATCHUP_MIN_SEPARATION_M: float = 1.0
MATCHUP_DEADZONE_M: float = 0.90

_FORBIDDEN_AUTONOMOUS_ACTIONS = frozenset({
    "tackle", "slide_tackle", "clean_tackle", "get_tackled",
})

_OCTANTS_CW = (
    "CAM_back",
    "CAM_back_right",
    "CAM_side_right",
    "CAM_front_right",
    "CAM_front",
    "CAM_front_left",
    "CAM_side_left",
    "CAM_back_left",
)


class DefenderMatchup(BaseModel):
    """Explicit Layer-1/2 defender matchup against a target attacking role or track action."""

    defender_id: Optional[str] = None
    target_role: Literal["shooter", "passer", "striker", "taker", "relay"] = "shooter"
    mode: Literal[
        "auto",
        "tight_press",
        "chase_trailing",
        "lost_marker",
        "aerial_challenge",
        "block",
        "slide_tackle_miss",
        "slide_tackle_foul",
    ] = "auto"
    target_actor: Optional[str] = None
    target_action_index: Optional[int] = None
    trigger_phase: Optional[Literal["start", "mid", "end", "impact"]] = None
    trigger_progress: Optional[float] = Field(default=None, ge=0.0, le=1.0)


def is_primitive_duel_mode(mode: Optional[str]) -> bool:
    """Returns True if mode maps to an existing open-play duel primitive."""
    return str(mode or "").strip().lower() in PRIMITIVE_DUEL_MODES


def load_club_defense_roster_and_heights(
    club_id: str,
    project_root: Optional[Path] = None,
) -> Tuple[List[str], Dict[str, int], Dict[str, int]]:
    """Loads ordered roster `(ordered_pids, line_priority_map, height_cm_map)` from SSOT `leagues/**` or `config/`.

    `line_priority_map` maps `player_id -> 0 (defense) | 1 (midfield) | 2 (attack) | 3 (other)`.
    `height_cm_map` maps `player_id -> height_cm` (default 180 when missing).
    """
    cid = str(club_id or "").strip().lower()
    if not cid:
        return [], {}, {}

    root = Path(project_root) if project_root else Path(__file__).resolve().parents[3]
    club_json: Optional[Path] = None
    players_dir: Optional[Path] = None

    leagues_dir = root / "leagues"
    if leagues_dir.is_dir():
        matches = sorted(leagues_dir.glob(f"*/{cid}/configs/club.json"))
        if matches:
            club_json = matches[0]
            cand_pdir = club_json.parent / "players"
            if cand_pdir.is_dir():
                players_dir = cand_pdir

    if club_json is None:
        legacy_club = root / "config" / "clubs" / f"{cid}.json"
        if legacy_club.is_file():
            club_json = legacy_club
    if players_dir is None:
        legacy_pdir = root / "config" / "players" / cid
        if legacy_pdir.is_dir():
            players_dir = legacy_pdir

    cache_key = (str(root.resolve()), cid)
    mtime_sig = 0.0
    try:
        if club_json is not None and club_json.is_file():
            mtime_sig += club_json.stat().st_mtime
        if players_dir is not None and players_dir.is_dir():
            mtime_sig += players_dir.stat().st_mtime
    except OSError:
        pass
    cached_entry = _ROSTER_HEIGHT_CACHE.get(cache_key)
    if cached_entry is not None and cached_entry[0] == mtime_sig:
        o_pids, l_prio, h_map = cached_entry[1]
        return list(o_pids), dict(l_prio), dict(h_map)

    ordered_pids: List[str] = []
    line_priority: Dict[str, int] = {}
    gk_ids: set[str] = set()

    if club_json is not None and club_json.is_file():
        try:
            cdata = json.loads(club_json.read_text(encoding="utf-8-sig"))
            squad = cdata.get("squad") or {}
            raw_gk = squad.get("gk") or squad.get("goalkeeper")
            if isinstance(raw_gk, str) and raw_gk.strip():
                gk_ids.add(raw_gk.strip().lower())
            elif isinstance(raw_gk, list):
                for g in raw_gk:
                    if isinstance(g, str) and g.strip():
                        gk_ids.add(g.strip().lower())

            for prio, group_keys in (
                (0, ("defense", "defenders")),
                (1, ("midfield", "midfielders")),
                (2, ("attack", "attackers")),
            ):
                for gkey in group_keys:
                    for p in (squad.get(gkey) or []):
                        if isinstance(p, str) and p.strip():
                            pid = p.strip().lower()
                            if pid not in gk_ids and pid not in line_priority:
                                line_priority[pid] = prio
                                ordered_pids.append(pid)

            roster = cdata.get("roster") or {}
            if isinstance(roster, dict):
                for prio, rkey in ((0, "defenders"), (1, "midfielders"), (2, "attackers"), (3, "field_players")):
                    for p in (roster.get(rkey) or []):
                        if isinstance(p, str) and p.strip():
                            pid = p.strip().lower()
                            if pid not in gk_ids and pid not in line_priority:
                                line_priority[pid] = prio
                                ordered_pids.append(pid)
            for p in (cdata.get("core_15") or []):
                if isinstance(p, str) and p.strip():
                    pid = p.strip().lower()
                    if pid not in gk_ids and pid not in line_priority:
                        line_priority[pid] = 3
                        ordered_pids.append(pid)
        except Exception:
            pass

    height_map: Dict[str, int] = {}
    if players_dir is not None and players_dir.is_dir():
        for pf in sorted(players_dir.glob("*.json")):
            try:
                pdata = json.loads(pf.read_text(encoding="utf-8-sig"))
                pid = str(pdata.get("player_id") or pdata.get("id") or pf.stem).strip().lower()
                h_val = pdata.get("height_cm")
                if h_val is not None:
                    height_map[pid] = int(round(float(h_val)))
            except Exception:
                continue

    _ROSTER_HEIGHT_CACHE[cache_key] = (mtime_sig, (list(ordered_pids), dict(line_priority), dict(height_map)))
    return ordered_pids, line_priority, height_map


def _sample_entity_screen_pos(entity: Dict[str, Any], t_query: float) -> Tuple[float, float]:
    """Samples an entity's screen `(x, y)` position at time `t_query`."""
    sp = entity.get("spawn_offset") or {}
    cur_x = float(sp.get("x", 1280.0))
    cur_y = float(sp.get("y", 720.0))
    t_acc = float(entity.get("t_offset", 0.0) or 0.0)
    for act in entity.get("actions") or []:
        dur = max(0.0, float(act.get("duration_sec", 0.0) or 0.0))
        routes = act.get("routes") or []
        if t_query <= t_acc:
            return cur_x, cur_y
        if t_query < t_acc + dur and dur > 1e-6:
            rel_t = t_query - t_acc
            if routes:
                if rel_t <= float(routes[0].get("t", 0.0)):
                    return cur_x + float(routes[0].get("x", 0.0)), cur_y + float(routes[0].get("y", 0.0))
                for r0, r1 in zip(routes, routes[1:]):
                    rt0, rt1 = float(r0.get("t", 0.0)), float(r1.get("t", 0.0))
                    if rt0 <= rel_t <= rt1:
                        u = (rel_t - rt0) / max(1e-6, rt1 - rt0)
                        dx = float(r0.get("x", 0.0)) + u * (float(r1.get("x", 0.0)) - float(r0.get("x", 0.0)))
                        dy = float(r0.get("y", 0.0)) + u * (float(r1.get("y", 0.0)) - float(r0.get("y", 0.0)))
                        return cur_x + dx, cur_y + dy
                return cur_x + float(routes[-1].get("x", 0.0)), cur_y + float(routes[-1].get("y", 0.0))
            return cur_x, cur_y
        if routes:
            cur_x += float(routes[-1].get("x", 0.0))
            cur_y += float(routes[-1].get("y", 0.0))
        t_acc += dur
    return cur_x, cur_y


def sample_entity_world_trajectory(
    entity: Dict[str, Any],
    pitch: Any,
    duration_sec: float,
    dt: float = 0.30,
) -> List[Tuple[float, float, float]]:
    """Samples `(t, lx, ly)` in FIFA world meters along `entity`'s resolved actions/routes."""
    dur = max(0.3, float(duration_sec or 3.0))
    step = max(0.15, float(dt))
    n_steps = max(2, int(math.ceil(dur / step)))
    out: List[Tuple[float, float, float]] = []
    for i in range(n_steps + 1):
        tq = round(min(dur, i * dur / n_steps), 3)
        sx, sy = _sample_entity_screen_pos(entity, tq)
        lx, ly = pitch.screen_to_logical(sx, sy)
        out.append((tq, float(lx), float(ly)))
    return out


def _resolve_target_entity(
    entities: List[Dict[str, Any]],
    target_role: str,
    defending_club: str,
    scorer_id: Optional[str] = None,
    target_actor: Optional[str] = None,
    track_actor_map: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Finds the target attacking entity in `entities` matching `target_actor` or `target_role`."""
    def_c = str(defending_club or "").strip().lower()
    attackers: List[Dict[str, Any]] = []
    for e in entities:
        if e.get("entity_type") != "player":
            continue
        eid = str(e.get("entity_id") or "").lower()
        if "gk" in eid or e.get("is_ambient") or e.get("is_defense_chain") or e.get("is_wall"):
            continue
        if def_c and str(e.get("club_id") or "").strip().lower() == def_c:
            continue
        attackers.append(e)

    if not attackers:
        return None

    if target_actor and str(target_actor).strip():
        ta_raw = str(target_actor).strip()
        ta_low = ta_raw.lower()
        mapped = (track_actor_map or {}).get(ta_raw) or (track_actor_map or {}).get(ta_low)
        cands = {ta_low}
        if mapped:
            cands.add(str(mapped).strip().lower())
        for e in attackers:
            eid = str(e.get("entity_id") or "").lower()
            pid = str(e.get("player_id") or "").lower()
            if pid in cands or eid in cands or any(eid == f"player_{c}" for c in cands):
                return e

    role = str(target_role or "shooter").strip().lower()
    sc_low = str(scorer_id or "").strip().lower()
    if role == "relay":
        for e in attackers:
            eid = str(e.get("entity_id") or "").lower()
            if eid == "player_relay" or "relay" in eid:
                return e
        return attackers[0]
    if role in ("shooter", "striker"):
        for e in attackers:
            eid = str(e.get("entity_id") or "").lower()
            pid = str(e.get("player_id") or "").lower()
            if sc_low and (eid == sc_low or pid == sc_low or eid == f"player_{sc_low}"):
                return e
        for e in attackers:
            eid = str(e.get("entity_id") or "").lower()
            if any(tok in eid for tok in ("striker", "shooter")):
                return e
        return attackers[0]

    # passer / taker
    for e in attackers:
        eid = str(e.get("entity_id") or "").lower()
        if any(tok in eid for tok in ("passer", "kicker", "taker")):
            return e
    for e in attackers:
        eid = str(e.get("entity_id") or "").lower()
        pid = str(e.get("player_id") or "").lower()
        if sc_low and (eid == sc_low or pid == sc_low or eid == f"player_{sc_low}"):
            continue
        return e
    return attackers[0]


def _pick_8way_view(dx_scr: float, dy_scr: float, fallback: str) -> str:
    if math.hypot(dx_scr, dy_scr) < 8.0:
        return fallback
    angle_deg = math.degrees(math.atan2(dx_scr, -dy_scr))
    return _OCTANTS_CW[int(round(angle_deg / 45.0)) % 8]


def _resolve_matchup_anchor_window(
    m: DefenderMatchup,
    target_ent: Dict[str, Any],
    track_action_windows: Optional[Dict[Tuple[str, int], Dict[str, Any]]],
    track_actor_map: Optional[Dict[str, str]],
) -> Optional[Dict[str, Any]]:
    """Looks up the resolved `{t_start, t_end, t_impact, ...}` window for `(target_actor, target_action_index)`."""
    if not track_action_windows or m.target_action_index is None:
        return None
    idx = int(m.target_action_index)
    keys: List[str] = []
    if m.target_actor and str(m.target_actor).strip():
        ta = str(m.target_actor).strip()
        keys.extend([ta, ta.lower()])
        mapped = (track_actor_map or {}).get(ta) or (track_actor_map or {}).get(ta.lower())
        if mapped:
            keys.append(str(mapped).strip().lower())
    pid = str(target_ent.get("player_id") or "").strip().lower()
    if pid:
        keys.append(pid)
    for k in keys:
        win = track_action_windows.get((k, idx))
        if win is not None:
            return win
    return None


def _resolve_anchor_trigger_time(
    m: DefenderMatchup,
    eff_mode: str,
    target_ent: Dict[str, Any],
    track_action_windows: Optional[Dict[Tuple[str, int], Dict[str, Any]]],
    track_actor_map: Optional[Dict[str, str]],
    t_active_end: float,
) -> Tuple[float, Optional[Dict[str, Any]]]:
    """Resolves `t_trigger` from an action/route anchor or falls back to sensible phase timing."""
    win = _resolve_matchup_anchor_window(m, target_ent, track_action_windows, track_actor_map)
    if win is not None:
        t0 = float(win.get("t_start", 0.0))
        t1 = max(t0, float(win.get("t_end", t0)))
        timp = float(win.get("t_impact", 0.5 * (t0 + t1)))
        if m.trigger_progress is not None:
            t_trig = t0 + float(m.trigger_progress) * max(0.0, t1 - t0)
        else:
            phase = m.trigger_phase or ("impact" if eff_mode in ("block", "slide_tackle_foul") else "mid")
            if phase == "start":
                t_trig = t0
            elif phase == "end":
                t_trig = t1
            elif phase == "impact":
                t_trig = timp
            else:
                t_trig = 0.5 * (t0 + t1)
        return round(max(0.15, min(t_active_end, t_trig)), 3), win

    # Fallback without explicit track_action_index: find last ball-release window for target_ent
    pid = str(target_ent.get("player_id") or "").strip().lower()
    if track_action_windows and pid:
        rel_wins = [
            w for (wk, _), w in track_action_windows.items()
            if (str(w.get("actor_id") or "").strip().lower() == pid or str(wk).strip().lower() == pid)
            and w.get("is_ball_release")
        ]
        if rel_wins and eff_mode in ("block", "slide_tackle_foul"):
            last_w = max(rel_wins, key=lambda w: float(w.get("t_impact", w.get("t_end", 0.0))))
            return round(max(0.15, min(t_active_end, float(last_w.get("t_impact", t_active_end - 0.35)))), 3), last_w

    if eff_mode in ("block", "slide_tackle_foul"):
        # Scan target_ent actions for shot/pass/kick action
        t_acc = float(target_ent.get("t_offset", 0.0) or 0.0)
        last_kick_t = None
        for act in (target_ent.get("actions") or []):
            aid = str(act.get("action_id") or "").lower()
            ad = max(0.0, float(act.get("duration_sec", 0.0) or 0.0))
            if any(aid.startswith(p) for p in ("powershot", "finesse", "volley", "header", "chip", "pass_", "free_kick", "scissor")):
                last_kick_t = t_acc + min(0.45, 0.45 * ad)
            t_acc += ad
        if last_kick_t is not None:
            return round(max(0.15, min(t_active_end, last_kick_t)), 3), None
        return round(max(0.25, t_active_end - 0.35), 3), None

    return round(max(0.25, 0.5 * t_active_end), 3), None


def _evaluate_foul_advantage_or_abort(
    target_ent: Dict[str, Any],
    t_trig_base: float,
    anc_win: Optional[Dict[str, Any]],
    track_action_windows: Optional[Dict[Tuple[str, int], Dict[str, Any]]],
    target_actor: Optional[str] = None,
) -> Tuple[float, bool, bool]:
    """2-case rule for `slide_tackle_foul`.

    Returns `(t_trigger_eff, ghost_deferred, foul_abort)`:
    - Case 1 (Advantage / late follow-through): ONLY when the anchored action itself
      is a ball-release (`pass`/`flank`/`finish`/`clearance`/`free_kick`/`corner_kick`),
      the actor has NO later ball-release action after it, AND `t_release - t_trig_base <= 0.50s`.
      Shifts by at most `<= 0.50s` to `t_release + 0.08s`; play/goal continues (`foul_abort=False`).
    - Case 2 (True mid-buildup foul abort): non-release anchor (e.g. `carry`, `skill`, `run`)
      or actor still has later ball actions. Keeps `t_trigger_eff == t_trig_base` exact
      (`ghost_deferred=False`, `foul_abort=True`) so the play aborts cleanly at the foul.
    """
    pid = str(target_ent.get("player_id") or "").strip().lower()
    ta_low = str(target_actor or "").strip().lower()

    if anc_win is not None and anc_win.get("is_ball_release") and anc_win.get("t_release") is not None:
        anc_rel = float(anc_win["t_release"])
        has_later_release = False
        if track_action_windows:
            for (wk, _), w in track_action_windows.items():
                w_act = str(w.get("actor_id") or "").strip().lower()
                wk_low = str(wk).strip().lower()
                if (pid and (w_act == pid or wk_low == pid)) or (ta_low and wk_low == ta_low):
                    if w.get("is_ball_release") and w.get("t_release") is not None:
                        if float(w["t_release"]) > anc_rel + 0.05:
                            has_later_release = True
                            break
        if not has_later_release and (anc_rel - t_trig_base) <= 0.50 and anc_rel >= t_trig_base - 0.10:
            t_eff = round(min(t_trig_base + 0.50, max(t_trig_base, anc_rel + 0.08)), 3)
            return t_eff, True, False

    return round(float(t_trig_base), 3), False, True


def _apply_foul_victim_get_tackled(
    target_ent: Dict[str, Any],
    t_contact: float,
    total_duration: float,
    victim_view: str,
) -> None:
    """Truncates `target_ent['actions']` cleanly at `t_contact` and appends `get_tackled` + ground freeze."""
    orig_actions = list(target_ent.get("actions") or [])
    t_acc = float(target_ent.get("t_offset", 0.0) or 0.0)
    new_actions: List[Dict[str, Any]] = []
    cut_t = max(t_acc, float(t_contact))

    for act in orig_actions:
        dur = max(0.0, float(act.get("duration_sec", 0.0) or 0.0))
        if t_acc + dur <= cut_t + 1e-4:
            new_actions.append(act)
            t_acc += dur
            continue
        rem_slice = round(max(0.0, cut_t - t_acc), 3)
        if rem_slice > 0.01:
            clamped = dict(act)
            clamped["duration_sec"] = rem_slice
            rts = list(act.get("routes") or [])
            if rts:
                clamped_rts: List[Dict[str, float]] = []
                end_x = float(rts[0].get("x", 0.0))
                end_y = float(rts[0].get("y", 0.0))
                for r0, r1 in zip(rts, rts[1:]):
                    rt0, rt1 = float(r0.get("t", 0.0)), float(r1.get("t", 0.0))
                    if rt0 <= rem_slice:
                        clamped_rts.append({"t": round(rt0, 3), "x": float(r0.get("x", 0.0)), "y": float(r0.get("y", 0.0))})
                    if rt0 <= rem_slice <= rt1:
                        u = (rem_slice - rt0) / max(1e-6, rt1 - rt0)
                        end_x = round(float(r0.get("x", 0.0)) + u * (float(r1.get("x", 0.0)) - float(r0.get("x", 0.0))), 2)
                        end_y = round(float(r0.get("y", 0.0)) + u * (float(r1.get("y", 0.0)) - float(r0.get("y", 0.0))), 2)
                        break
                else:
                    if rem_slice >= float(rts[-1].get("t", 0.0)):
                        clamped_rts = [{"t": float(r.get("t", 0.0)), "x": float(r.get("x", 0.0)), "y": float(r.get("y", 0.0))} for r in rts]
                        end_x, end_y = float(rts[-1].get("x", 0.0)), float(rts[-1].get("y", 0.0))
                if not clamped_rts:
                    clamped_rts.append({"t": 0.0, "x": float(rts[0].get("x", 0.0)), "y": float(rts[0].get("y", 0.0))})
                if clamped_rts[-1]["t"] < rem_slice - 1e-4:
                    clamped_rts.append({"t": rem_slice, "x": end_x, "y": end_y})
                else:
                    clamped_rts[-1] = {"t": rem_slice, "x": end_x, "y": end_y}
                clamped["routes"] = clamped_rts
            new_actions.append(clamped)
            t_acc = round(t_acc + rem_slice, 3)
        break

    if t_acc < cut_t - 0.01:
        gap = round(cut_t - t_acc, 3)
        prev_v = new_actions[-1].get("view", victim_view) if new_actions else victim_view
        new_actions.append({
            "action_id": "idle",
            "duration_sec": gap,
            "view": prev_v,
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": gap, "x": 0.0, "y": 0.0}],
        })
        t_acc = cut_t

    rem_total = round(max(0.0, float(total_duration) - t_acc), 3)
    if rem_total > 0.02:
        gt_full = round(49.0 / 30.0, 3)
        gt_dur = round(min(gt_full, rem_total), 3)
        new_actions.append({
            "action_id": "get_tackled",
            "duration_sec": gt_dur,
            "view": victim_view,
            "start_frame": 1,
            "end_frame": 49,
            "loop_allowed": False,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": gt_dur, "x": 0.0, "y": 0.0}],
        })
        freeze_rem = round(rem_total - gt_dur, 3)
        if freeze_rem > 0.02:
            new_actions.append({
                "action_id": "get_tackled",
                "duration_sec": freeze_rem,
                "view": victim_view,
                "freeze": True,
                "freeze_frame": 49,
                "start_frame": 49,
                "loop_allowed": False,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": freeze_rem, "x": 0.0, "y": 0.0}],
            })
    target_ent["actions"] = new_actions


def build_defender_matchup_entity(
    *,
    matchup: DefenderMatchup | Dict[str, Any],
    entities: List[Dict[str, Any]],
    pitch: Any,
    duration_sec: float,
    defending_club: str,
    defending_kit: str,
    used_player_ids: Iterable[str],
    candidate_pool: Optional[List[str]] = None,
    goal_x: float = -52.5,
    is_front: bool = True,
    view_id: str = "front_view",
    t_goal: Optional[float] = None,
    scorer_id: Optional[str] = None,
    project_root: Optional[Path] = None,
    matchup_index: int = 0,
    default_defender_id: Optional[str] = None,
    track_action_windows: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
    track_actor_map: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Builds a single Layer-1/2 defender entity tracking the target attacker's trajectory.

    Returns `(entity_dict, chosen_player_id)`. If no valid defender or target exists,
    returns `(None, None)`.
    """
    m = matchup if isinstance(matchup, DefenderMatchup) else DefenderMatchup(**matchup)
    blocked = {str(p).strip().lower() for p in used_player_ids if p}

    # 1. Select defender player_id (explicit > synced playbook.defender_id > squad.defense -> candidate_pool)
    chosen_pid: Optional[str] = None
    if m.defender_id and str(m.defender_id).strip().lower() not in blocked:
        chosen_pid = str(m.defender_id).strip().lower()
    else:
        ordered_roster, line_priority, _ = load_club_defense_roster_and_heights(defending_club, project_root=project_root)
        search_pool = list(ordered_roster) + [
            str(p).strip().lower() for p in (candidate_pool or []) if str(p).strip()
        ]
        # Prefer playbook.defender_id when it is a valid, unblocked real defender of defending_club
        if default_defender_id:
            cand_def = str(default_defender_id).strip().lower()
            has_known_defenders = any(line_priority.get(p, 99) == 0 for p in search_pool)
            if (
                cand_def
                and cand_def not in blocked
                and cand_def in search_pool
                and (line_priority.get(cand_def, 99) == 0 or not has_known_defenders)
            ):
                chosen_pid = cand_def
        if not chosen_pid:
            for cand in search_pool:
                if cand and cand not in blocked:
                    chosen_pid = cand
                    break

    if not chosen_pid:
        return None, None

    # 2. Resolve target attacker entity & sample world trajectory
    target_ent = _resolve_target_entity(
        entities,
        m.target_role,
        defending_club,
        scorer_id=scorer_id,
        target_actor=m.target_actor,
        track_actor_map=track_actor_map,
    )
    if target_ent is None:
        return None, None

    dur = max(0.8, float(duration_sec or 4.0))
    t_goal_clamped = (
        max(0.25, min(dur, float(t_goal)))
        if (t_goal is not None and float(t_goal) > 0.0)
        else None
    )
    t_active_end = t_goal_clamped if t_goal_clamped is not None else dur

    if is_front:
        try:
            g_lx, _ = pitch.screen_to_logical(1280.0, 706.0)
            eff_goal_x = float(g_lx)
        except Exception:
            eff_goal_x = -52.5
    else:
        eff_goal_x = float(goal_x)
    outward_sign = 1.0 if eff_goal_x < 0.0 else -1.0

    traj = sample_entity_world_trajectory(target_ent, pitch, t_active_end, dt=0.30)
    if len(traj) < 2:
        return None, None

    # Detect target aerial strike (header / volley / scissor_kick) & its exact contact time
    target_aerial_t_contact: Optional[float] = None
    _t_scan = float(target_ent.get("t_offset", 0.0) or 0.0)
    for _t_act in (target_ent.get("actions") or []):
        _aid_low = str(_t_act.get("action_id") or "").strip().lower()
        _ad = max(0.0, float(_t_act.get("duration_sec", 0.0) or 0.0))
        if any(_aid_low.startswith(pref) for pref in _AERIAL_STRIKE_PREFIXES):
            _fps_a = max(1.0, float(_t_act.get("fps", 30.0) or 30.0))
            _ev_t: Optional[float] = None
            for _ev in (_t_act.get("events") or []):
                if "contact" in str(_ev.get("event_id") or "").lower() or "kick" in str(_ev.get("event_id") or "").lower():
                    _f_ev = float(_ev.get("frame", 0.0) or 0.0)
                    _f_st = float(_t_act.get("start_frame") or 0.0)
                    _ev_t = _t_scan + max(0.0, (_f_ev - _f_st) / _fps_a)
                    break
            if _ev_t is None:
                from pipeline.playbook_helpers import get_action_timing
                _c_off, _ = get_action_timing(_aid_low, 0.567, _ad or 1.167)
                _ev_t = _t_scan + _c_off
            target_aerial_t_contact = round(_ev_t, 3)
            break
        _t_scan += _ad

    # 3. Resolve effective mode
    att_travel_m = math.hypot(traj[-1][1] - traj[0][1], traj[-1][2] - traj[0][2])
    eff_mode = m.mode
    if eff_mode == "auto":
        if target_aerial_t_contact is not None:
            eff_mode = "aerial_challenge"
        else:
            eff_mode = "chase_trailing" if att_travel_m >= 6.0 else "tight_press"
    elif eff_mode == "tight_press" and target_aerial_t_contact is not None:
        eff_mode = "aerial_challenge"

    # Mode parameters: (target_dist_m, reaction_delay_s, goal_side_factor, lat_offset_m, prefer_run)
    lat_sign = 1.0 if (traj[0][2] <= 0.0) else -1.0
    if eff_mode == "aerial_challenge":
        # Camera-aware lateral shoulder-to-shoulder offset (~1.10 m):
        # In front_view/goal_review, offset strongly along ly (perpendicular to camera axis lx)
        # so defender NEVER stands directly in front of the striker blocking them!
        # In side_view, slight goal-side + lateral offset keeps both clearly readable side-by-side.
        target_dist_m = 1.12
        reaction_delay = 0.08
        goal_side_dir = (-outward_sign * 0.15) if is_front else (-outward_sign * 0.72)
        lat_off_m = lat_sign * (1.10 if is_front else 0.85)
        prefer_fast_run = False
    elif eff_mode == "tight_press":
        target_dist_m = 1.60
        reaction_delay = 0.10
        goal_side_dir = -outward_sign  # between attacker and goal
        lat_off_m = lat_sign * 0.45
        prefer_fast_run = False
    elif eff_mode == "chase_trailing":
        target_dist_m = 2.05
        reaction_delay = 0.22
        goal_side_dir = outward_sign   # trailing behind attacker (away from goal)
        lat_off_m = lat_sign * 0.85
        prefer_fast_run = True
    else:  # lost_marker
        target_dist_m = 3.80
        reaction_delay = 0.45
        goal_side_dir = outward_sign * 0.75
        lat_off_m = lat_sign * 2.20
        prefer_fast_run = False

    def _desired_world_pt(att_lx: float, att_ly: float) -> Tuple[float, float]:
        # Offset vector from attacker with guaranteed >= MATCHUP_MIN_SEPARATION_M
        vx = goal_side_dir * target_dist_m
        vy = lat_off_m
        vn = math.hypot(vx, vy)
        if vn > 1e-4:
            vx = vx / vn * target_dist_m
            vy = vy / vn * target_dist_m
        dlx = att_lx + vx
        dly = max(-31.0, min(31.0, att_ly + vy))
        # Stay at least 4.5 m outside own goal line
        if abs(dlx - eff_goal_x) < 4.5:
            dlx = eff_goal_x + outward_sign * 4.5
        # Hard minimum separation >= 1.0 m from target attacker
        sep = math.hypot(dlx - att_lx, dly - att_ly)
        if sep < MATCHUP_MIN_SEPARATION_M + 0.05:
            ux = (dlx - att_lx) / sep if sep > 1e-4 else -outward_sign
            uy = (dly - att_ly) / sep if sep > 1e-4 else lat_sign
            dlx = att_lx + ux * (MATCHUP_MIN_SEPARATION_M + 0.15)
            dly = max(-31.0, min(31.0, att_ly + uy * (MATCHUP_MIN_SEPARATION_M + 0.15)))
        return round(dlx, 2), round(dly, 2)

    # 4. Build speed-capped multi-point world path
    start_lx, start_ly = _desired_world_pt(traj[0][1], traj[0][2])
    path_pts: List[Tuple[float, float, float]] = [(0.0, start_lx, start_ly)]
    cur_lx, cur_ly = start_lx, start_ly
    max_speed_mps = MAX_FAST_RUN_SPEED_MPS if prefer_fast_run else MAX_JOCKEY_SPEED_MPS
    max_req_speed = 0.0

    for (tq, att_lx, att_ly) in traj[1:]:
        if tq <= reaction_delay:
            path_pts.append((tq, cur_lx, cur_ly))
            continue
        if path_pts[-1][0] < reaction_delay:
            path_pts.append((reaction_delay, cur_lx, cur_ly))
        dt_seg = max(1e-3, tq - path_pts[-1][0])
        des_lx, des_ly = _desired_world_pt(att_lx, att_ly)
        step_d = math.hypot(des_lx - cur_lx, des_ly - cur_ly)
        req_v = step_d / dt_seg
        if req_v > max_req_speed:
            max_req_speed = req_v
        cap_v = (
            MAX_FAST_RUN_SPEED_MPS
            if (prefer_fast_run or (eff_mode in ("tight_press", "aerial_challenge") and req_v > MAX_JOCKEY_SPEED_MPS))
            else max_speed_mps
        )
        if step_d > cap_v * dt_seg and step_d > 1e-4:
            u = (cap_v * dt_seg) / step_d
            cur_lx = round(cur_lx + (des_lx - cur_lx) * u, 2)
            cur_ly = round(cur_ly + (des_ly - cur_ly) * u, 2)
        else:
            cur_lx, cur_ly = des_lx, des_ly

        # Re-check hard >= 1.0 m separation after speed clamping
        sep_after = math.hypot(cur_lx - att_lx, cur_ly - att_ly)
        if sep_after < MATCHUP_MIN_SEPARATION_M:
            ux = (cur_lx - att_lx) / sep_after if sep_after > 1e-4 else -outward_sign
            uy = (cur_ly - att_ly) / sep_after if sep_after > 1e-4 else lat_sign
            cur_lx = round(att_lx + ux * (MATCHUP_MIN_SEPARATION_M + 0.08), 2)
            cur_ly = round(max(-31.0, min(31.0, att_ly + uy * (MATCHUP_MIN_SEPARATION_M + 0.08))), 2)
        path_pts.append((tq, cur_lx, cur_ly))

    total_move_m = math.hypot(path_pts[-1][1] - start_lx, path_pts[-1][2] - start_ly)

    def _clamp_scr(sx_v: float, sy_v: float) -> Tuple[float, float]:
        if is_front:
            return round(max(120.0, min(2440.0, float(sx_v))), 2), round(max(720.0, min(1150.0, float(sy_v))), 2)
        return round(max(60.0, min(2500.0, float(sx_v))), 2), round(max(420.0, min(1290.0, float(sy_v))), 2)

    sx0, sy0 = _clamp_scr(*pitch.logical_to_screen(start_lx, start_ly))
    default_view = "CAM_front" if is_front else ("CAM_side_right" if outward_sign > 0 else "CAM_side_left")

    from pipeline.resolvers.open_play_primitives import (
        FACE_BALL_HYSTERESIS_DEG,
        FACE_BALL_MIN_HOLD_SEC,
        resolve_face_the_ball_view,
    )

    def _face_target(def_x: float, def_y: float, t_q: float, prev_v: Optional[str] = None, last_sw: Optional[float] = None) -> str:
        att_scr = _sample_entity_screen_pos(target_ent, t_q)
        return resolve_face_the_ball_view(
            (def_x, def_y),
            att_scr,
            camera_view=view_id,
            prev_view=prev_v,
            last_switch_t=last_sw,
            current_t=t_q,
            hysteresis_deg=FACE_BALL_HYSTERESIS_DEG,
            min_hold_sec=FACE_BALL_MIN_HOLD_SEC,
            fallback_view=default_view,
            use_eight_way=True,
        )

    pre_view = _face_target(sx0, sy0, 0.0)
    actions: List[Dict[str, Any]] = []
    anchor_meta: Optional[Dict[str, Any]] = None
    foul_abort = False

    if eff_mode in ("block", "slide_tackle_miss", "slide_tackle_foul"):
        t_trig_base, anc_win = _resolve_anchor_trigger_time(
            m, eff_mode, target_ent, track_action_windows, track_actor_map, t_active_end
        )
        t_trigger_eff = t_trig_base
        ghost_deferred = False

        if eff_mode == "block" and t_goal_clamped is not None:
            # Late block attempt on goal outcomes so ball visibly clears the blocker without torso clipping
            t_trigger_eff = round(min(max(0.25, t_active_end - 0.10), t_trig_base + 0.12), 3)
        elif eff_mode == "slide_tackle_miss":
            t_trigger_eff = round(min(max(0.35, dur - 0.70), t_trig_base + 0.12), 3)
        elif eff_mode == "slide_tackle_foul":
            t_trigger_eff, ghost_deferred, foul_abort = _evaluate_foul_advantage_or_abort(
                target_ent, t_trig_base, anc_win, track_action_windows, target_actor=m.target_actor
            )
            t_trigger_eff = round(min(max(0.25, dur - 0.50), t_trigger_eff), 3)

        att_sx, att_sy = _sample_entity_screen_pos(target_ent, t_trigger_eff)
        att_lx, att_ly = pitch.screen_to_logical(att_sx, att_sy)
        # Attacker motion vector near t_trigger_eff
        att_prev_sx, att_prev_sy = _sample_entity_screen_pos(target_ent, max(0.0, t_trigger_eff - 0.25))
        att_next_sx, att_next_sy = _sample_entity_screen_pos(target_ent, min(dur, t_trigger_eff + 0.25))
        p_lx, p_ly = pitch.screen_to_logical(att_prev_sx, att_prev_sy)
        n_lx, n_ly = pitch.screen_to_logical(att_next_sx, att_next_sy)
        mv_lx, mv_ly = n_lx - p_lx, n_ly - p_ly
        mv_norm = math.hypot(mv_lx, mv_ly)
        if mv_norm < 0.25:
            mv_lx, mv_ly = eff_goal_x - att_lx, 0.0 - att_ly
            mv_norm = max(1e-4, math.hypot(mv_lx, mv_ly))
        dir_x, dir_y = mv_lx / mv_norm, mv_ly / mv_norm
        perp_x, perp_y = -dir_y, dir_x
        side_s = 1.0 if att_ly <= 0.0 else -1.0

        def _clamp_w(wlx: float, wly: float) -> Tuple[float, float]:
            c_lx = float(wlx)
            if abs(c_lx - eff_goal_x) < 4.5:
                c_lx = eff_goal_x + outward_sign * 4.5
            c_lx = max(-50.0, min(50.0, c_lx))
            c_ly = max(-31.0, min(31.0, float(wly)))
            return round(c_lx, 2), round(c_ly, 2)

        def _append_approach(
            t_action_start: float,
            start_w: Tuple[float, float],
            arrive_w: Tuple[float, float],
            init_sx: float,
            init_sy: float,
        ) -> Tuple[float, float, str]:
            arr_sx, arr_sy = _clamp_scr(*pitch.logical_to_screen(*arrive_w))
            dist_w = math.hypot(arrive_w[0] - start_w[0], arrive_w[1] - start_w[1])
            if t_action_start <= 0.05:
                return init_sx, init_sy, pre_view
            if dist_w < 0.35:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": round(t_action_start, 3),
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_action_start, 3), "x": 0.0, "y": 0.0}],
                })
                return init_sx, init_sy, pre_view
            run_need = max(0.30, dist_w / 5.8)
            run_dur = round(min(t_action_start, max(0.25, run_need)), 3)
            wait_dur = round(max(0.0, t_action_start - run_dur), 3)
            if wait_dur > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": wait_dur,
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": wait_dur, "x": 0.0, "y": 0.0}],
                })
            dx_a = round(arr_sx - init_sx, 2)
            dy_a = round(arr_sy - init_sy, 2)
            run_v = _pick_8way_view(dx_a, dy_a, pre_view)
            actions.append({
                "action_id": "fast_run",
                "duration_sec": run_dur,
                "view": run_v,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": run_dur, "x": dx_a, "y": dy_a}],
            })
            return arr_sx, arr_sy, run_v

        if eff_mode == "block":
            # Shot corridor from attacker -> goal; NEVER use jump_block/wall_jump (use receive_r/l F15)
            gx_v, gy_v = eff_goal_x - att_lx, 0.0 - att_ly
            gn = max(1e-4, math.hypot(gx_v, gy_v))
            gx_u, gy_u = gx_v / gn, gy_v / gn
            gperp_x, gperp_y = -gy_u, gx_u
            lat_clear_m = 1.05 if t_goal_clamped is not None else 0.55
            block_w = _clamp_w(
                att_lx + gx_u * 1.85 + gperp_x * side_s * lat_clear_m,
                att_ly + gy_u * 1.85 + gperp_y * side_s * lat_clear_m,
            )
            block_contact_sec = 15.0 / 30.0
            t_block_start = round(max(0.0, t_trigger_eff - block_contact_sec), 3)
            max_app_m = min(4.2, MAX_FAST_RUN_SPEED_MPS * max(0.30, t_block_start - 0.08))
            app_dist = min(3.4, max_app_m)
            start_w = _clamp_w(
                block_w[0] + gperp_x * side_s * (app_dist * 0.85) + gx_u * (app_dist * 0.45),
                block_w[1] + gperp_y * side_s * (app_dist * 0.85) + gy_u * (app_dist * 0.45),
            )
            sx0, sy0 = _clamp_scr(*pitch.logical_to_screen(*start_w))
            pre_view = _face_target(sx0, sy0, 0.0)
            arr_sx, arr_sy, arr_v = _append_approach(t_block_start, start_w, block_w, sx0, sy0)
            block_dur = round(min(1.00, max(0.35, t_active_end - t_block_start)), 3)
            block_act = "receive_r" if side_s >= 0.0 else "receive_l"
            block_view = _face_target(arr_sx, arr_sy, t_trigger_eff, prev_v=arr_v, last_sw=t_block_start)
            actions.append({
                "action_id": block_act,
                "duration_sec": block_dur,
                "view": block_view,
                "start_frame": 1,
                "loop_allowed": False,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": block_dur, "x": 0.0, "y": 0.0}],
            })
            rem_pre = round(t_active_end - (t_block_start + block_dur), 3)
            if rem_pre > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": rem_pre,
                    "view": block_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem_pre, "x": 0.0, "y": 0.0}],
                })
            end_view = block_view
            anchor_meta = {
                "target_actor": m.target_actor,
                "target_action_index": m.target_action_index,
                "trigger_phase": m.trigger_phase,
                "t_trigger": t_trigger_eff,
                "window_matched": anc_win is not None,
            }
        else:
            # slide_tackle_miss or slide_tackle_foul (contact_frame=18 -> 0.60s)
            is_foul = (eff_mode == "slide_tackle_foul")
            slide_contact_sec = 18.0 / 30.0
            lat_off = 0.45 if is_foul else 1.65
            along_off = 0.0 if is_foul else -1.15
            contact_w = _clamp_w(
                att_lx + perp_x * side_s * lat_off + dir_x * along_off,
                att_ly + perp_y * side_s * lat_off + dir_y * along_off,
            )
            if not is_foul:
                # Guarantee clear visible miss separation on screen even under perspective foreshortening
                min_scr_miss = 50.0 if is_front else 26.0
                for _mult in (1.4, 1.8, 2.3):
                    _chk_sx, _chk_sy = _clamp_scr(*pitch.logical_to_screen(*contact_w))
                    if math.hypot(_chk_sx - att_sx, _chk_sy - att_sy) >= min_scr_miss:
                        break
                    contact_w = _clamp_w(
                        att_lx + perp_x * side_s * (lat_off * _mult) + dir_x * (along_off * _mult),
                        att_ly + perp_y * side_s * (lat_off * _mult) + dir_y * (along_off * _mult),
                    )
            # Slide vector crosses diagonally from defender's side toward/past attacker
            svx = -perp_x * side_s * 0.72 + dir_x * 0.69
            svy = -perp_y * side_s * 0.72 + dir_y * 0.69
            svn = max(1e-4, math.hypot(svx, svy))
            svx, svy = svx / svn, svy / svn
            slide_start_w = _clamp_w(contact_w[0] - svx * 1.40, contact_w[1] - svy * 1.40)
            slide_end_w = _clamp_w(contact_w[0] + svx * (1.20 if is_foul else 1.50), contact_w[1] + svy * (1.20 if is_foul else 1.50))

            t_slide_start = round(max(0.0, t_trigger_eff - slide_contact_sec), 3)
            eff_contact_rel = round(max(0.10, t_trigger_eff - t_slide_start), 3)
            max_app_m = min(4.4, MAX_FAST_RUN_SPEED_MPS * max(0.30, t_slide_start - 0.08))
            app_dist = min(3.4, max_app_m)
            start_w = _clamp_w(slide_start_w[0] - svx * app_dist, slide_start_w[1] - svy * app_dist)
            sx0, sy0 = _clamp_scr(*pitch.logical_to_screen(*start_w))
            pre_view = _face_target(sx0, sy0, 0.0)

            arr_sx, arr_sy, _ = _append_approach(t_slide_start, start_w, slide_start_w, sx0, sy0)
            c_sx, c_sy = _clamp_scr(*pitch.logical_to_screen(*contact_w))
            e_sx, e_sy = _clamp_scr(*pitch.logical_to_screen(*slide_end_w))
            eff_clip_end = round(min(dur, t_trigger_eff + 2.20), 3) if (is_foul and foul_abort) else t_active_end
            slide_dur = round(min(54.0 / 30.0, max(eff_contact_rel + 0.35, eff_clip_end - t_slide_start)), 3)
            slide_view = _pick_8way_view(e_sx - arr_sx, e_sy - arr_sy, pre_view)
            slide_routes = [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": min(eff_contact_rel, slide_dur), "x": round(c_sx - arr_sx, 2), "y": round(c_sy - arr_sy, 2)},
                {"t": slide_dur, "x": round(e_sx - arr_sx, 2), "y": round(e_sy - arr_sy, 2)},
            ]
            actions.append({
                "action_id": "slide_tackle",
                "duration_sec": slide_dur,
                "view": slide_view,
                "start_frame": 1,
                "end_frame": 54,
                "loop_allowed": False,
                "routes": slide_routes,
            })
            rem_pre = round(eff_clip_end - (t_slide_start + slide_dur), 3)
            if rem_pre > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": rem_pre,
                    "view": slide_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem_pre, "x": 0.0, "y": 0.0}],
                })
            end_view = slide_view

            if is_foul:
                att_v = _pick_8way_view(att_next_sx - att_prev_sx, att_next_sy - att_prev_sy, target_ent.get("view", default_view))
                _apply_foul_victim_get_tackled(target_ent, t_trigger_eff, eff_clip_end if foul_abort else dur, att_v)

            anchor_meta = {
                "target_actor": m.target_actor,
                "target_action_index": m.target_action_index,
                "trigger_phase": m.trigger_phase,
                "t_trigger": t_trigger_eff,
                "t_trigger_requested": t_trig_base,
                "ghost_ball_deferred": ghost_deferred,
                "foul_abort": foul_abort,
                "victim_entity_id": target_ent.get("entity_id") if is_foul else None,
                "window_matched": anc_win is not None,
            }
    elif eff_mode == "aerial_challenge" and target_aerial_t_contact is not None:
        # Synchronized aerial challenge: defender jumps +0.09s (2-3 frames) behind attacker's contact
        # so the striker reaches the ball slightly first while defender challenges shoulder-to-shoulder.
        from pipeline.playbook_helpers import get_action_timing
        _hdr_off, _hdr_dur = get_action_timing("header", 0.633, 1.167)
        _hdr_apex_off = max(0.20, round(_hdr_off - (2.0 / 30.0), 3))
        t_jump_delay = 0.09
        t_jump_start = round(max(0.0, min(t_active_end - 0.35, target_aerial_t_contact + t_jump_delay - _hdr_apex_off)), 3)
        t_jump_dur = round(min(_hdr_dur, max(0.45, t_active_end - t_jump_start)), 3)

        # Check if the target striker runs to the contact point (> 1.0 m):
        # if so, track along path_pts up to t_jump_start so defender jumps shoulder-to-shoulder
        # at the actual header contact location (static corner strikers keep idle -> header).
        approach_pts = [pt for pt in path_pts if pt[0] <= t_jump_start + 1e-3]
        if not approach_pts:
            approach_pts = [path_pts[0]]
        if approach_pts[-1][0] < t_jump_start - 0.02 and len(path_pts) > len(approach_pts):
            # Interpolate exact world point at t_jump_start
            t_a, x_a, y_a = approach_pts[-1]
            t_b, x_b, y_b = path_pts[len(approach_pts)]
            f_interp = max(0.0, min(1.0, (t_jump_start - t_a) / max(1e-4, t_b - t_a)))
            approach_pts.append((
                t_jump_start,
                round(x_a + (x_b - x_a) * f_interp, 2),
                round(y_a + (y_b - y_a) * f_interp, 2),
            ))
        approach_m = math.hypot(approach_pts[-1][1] - start_lx, approach_pts[-1][2] - start_ly)

        if approach_m >= 1.0 and t_jump_start > 0.25:
            # Find first timestamp where defender actually begins moving
            t_wait_a = 0.0
            for (tq_a, xl_a, yl_a) in approach_pts:
                if math.hypot(xl_a - start_lx, yl_a - start_ly) > 0.08:
                    break
                t_wait_a = round(tq_a, 3)
            t_wait_a = min(t_wait_a, max(0.0, t_jump_start - 0.25))
            if t_wait_a > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": t_wait_a,
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_wait_a, "x": 0.0, "y": 0.0}],
                })
            run_dur = round(max(0.20, t_jump_start - t_wait_a), 3)
            run_routes: List[Dict[str, float]] = [{"t": 0.0, "x": 0.0, "y": 0.0}]
            for (tq_a, plx_a, ply_a) in approach_pts:
                if tq_a <= t_wait_a + 1e-4:
                    continue
                psx_a, psy_a = _clamp_scr(*pitch.logical_to_screen(plx_a, ply_a))
                run_routes.append({
                    "t": round(min(run_dur, tq_a - t_wait_a), 3),
                    "x": round(psx_a - sx0, 2),
                    "y": round(psy_a - sy0, 2),
                })
            if run_routes[-1]["t"] < run_dur - 1e-3:
                run_routes.append({"t": run_dur, "x": run_routes[-1]["x"], "y": run_routes[-1]["y"]})
            sx_jump = round(sx0 + run_routes[-1]["x"], 2)
            sy_jump = round(sy0 + run_routes[-1]["y"], 2)
            app_speed = approach_m / max(0.20, run_dur)
            from pipeline.core.action_library import select_locomotion_action
            app_act = select_locomotion_action(
                app_speed,
                project_root=project_root,
                club=defending_club,
                kit=defending_kit,
                player_id=chosen_pid,
                low_speed_action="jockey_defend",
            )
            app_view = (
                _pick_8way_view(run_routes[-1]["x"], run_routes[-1]["y"], pre_view)
                if app_act in ("fast_run", "jog")
                else _face_target(0.5 * (sx0 + sx_jump), 0.5 * (sy0 + sy_jump), round(t_wait_a + 0.5 * run_dur, 3), prev_v=pre_view, last_sw=0.0)
            )
            actions.append({
                "action_id": app_act,
                "duration_sec": run_dur,
                "view": app_view,
                "loop_allowed": True,
                "routes": run_routes,
            })
            jump_view = _face_target(sx_jump, sy_jump, target_aerial_t_contact, prev_v=app_view, last_sw=t_wait_a)
            sx_end, sy_end = sx_jump, sy_jump
        else:
            if t_jump_start > 0.05:
                actions.append({
                    "action_id": "idle",
                    "duration_sec": t_jump_start,
                    "view": pre_view,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_jump_start, "x": 0.0, "y": 0.0}],
                })
            jump_view = _face_target(sx0, sy0, target_aerial_t_contact, prev_v=pre_view, last_sw=0.0)
            sx_end, sy_end = sx0, sy0

        # Safety-Guard: Kein Luft-Kopfball ins Leere, wenn der Verteidiger beim Kontakt > 2.4 m entfernt ist
        _AERIAL_MAX_CONTACT_DIST_M = 2.4
        try:
            _def_c_lx, _def_c_ly = pitch.screen_to_logical(sx_end, sy_end)
            _att_c_sx, _att_c_sy = _sample_entity_screen_pos(target_ent, target_aerial_t_contact)
            _att_c_lx, _att_c_ly = pitch.screen_to_logical(_att_c_sx, _att_c_sy)
            _contact_dist_m = math.hypot(_def_c_lx - _att_c_lx, _def_c_ly - _att_c_ly)
        except Exception:
            _contact_dist_m = 0.0

        if _contact_dist_m <= _AERIAL_MAX_CONTACT_DIST_M:
            actions.append({
                "action_id": "header",
                "duration_sec": t_jump_dur,
                "view": jump_view,
                "loop_allowed": False,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_jump_dur, "x": 0.0, "y": 0.0}],
            })
        else:
            actions.append({
                "action_id": "idle",
                "duration_sec": t_jump_dur,
                "view": jump_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_jump_dur, "x": 0.0, "y": 0.0}],
            })
        rem_pre_goal = round(t_active_end - (t_jump_start + t_jump_dur), 3)
        if rem_pre_goal > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": rem_pre_goal,
                "view": jump_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem_pre_goal, "x": 0.0, "y": 0.0}],
            })
        end_view = jump_view
    elif total_move_m < MATCHUP_DEADZONE_M:
        actions.append({
            "action_id": "idle",
            "duration_sec": round(t_active_end, 3),
            "view": pre_view,
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_active_end, 3), "x": 0.0, "y": 0.0}],
        })
        sx_end, sy_end = sx0, sy0
        end_view = pre_view
    else:
        t_wait = round(min(max(0.0, t_active_end - 0.30), reaction_delay), 3)
        if t_wait > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": t_wait,
                "view": pre_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_wait, "x": 0.0, "y": 0.0}],
            })
        move_dur = round(max(0.20, t_active_end - t_wait), 3)
        avg_speed = total_move_m / max(0.20, move_dur)
        if prefer_fast_run or avg_speed > MAX_JOCKEY_SPEED_MPS:
            move_act = "fast_run"
        else:
            move_act = "jockey_defend"

        routes: List[Dict[str, float]] = [{"t": 0.0, "x": 0.0, "y": 0.0}]
        for (tq, plx, ply) in path_pts:
            if tq <= t_wait + 1e-4:
                continue
            psx, psy = _clamp_scr(*pitch.logical_to_screen(plx, ply))
            routes.append({
                "t": round(min(move_dur, tq - t_wait), 3),
                "x": round(psx - sx0, 2),
                "y": round(psy - sy0, 2),
            })
        if routes[-1]["t"] < move_dur - 1e-3:
            routes.append({"t": move_dur, "x": routes[-1]["x"], "y": routes[-1]["y"]})

        sx_end = round(sx0 + routes[-1]["x"], 2)
        sy_end = round(sy0 + routes[-1]["y"], 2)
        if move_act == "jockey_defend":
            move_view = _face_target(
                0.5 * (sx0 + sx_end),
                0.5 * (sy0 + sy_end),
                round(t_wait + 0.5 * move_dur, 3),
                prev_v=pre_view,
                last_sw=0.0,
            )
        else:
            move_view = _pick_8way_view(routes[-1]["x"], routes[-1]["y"], pre_view)

        # Split long trailing stationary phase (>0.25s with <2px displacement) off move_act into `idle`
        stop_idx = len(routes) - 1
        end_rx, end_ry = routes[-1]["x"], routes[-1]["y"]
        while stop_idx > 0 and math.hypot(routes[stop_idx - 1]["x"] - end_rx, routes[stop_idx - 1]["y"] - end_ry) < 2.0:
            stop_idx -= 1
        t_stop = round(float(routes[stop_idx]["t"]), 3)
        tail_idle_dur = round(move_dur - t_stop, 3)

        if tail_idle_dur > 0.25 and t_stop >= 0.20:
            active_routes = routes[: stop_idx + 1]
            active_routes[-1] = {"t": t_stop, "x": end_rx, "y": end_ry}
            actions.append({
                "action_id": move_act,
                "duration_sec": t_stop,
                "view": move_view,
                "loop_allowed": True,
                "routes": active_routes,
            })
            actions.append({
                "action_id": "idle",
                "duration_sec": tail_idle_dur,
                "view": move_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": tail_idle_dur, "x": 0.0, "y": 0.0}],
            })
        else:
            actions.append({
                "action_id": move_act,
                "duration_sec": move_dur,
                "view": move_view,
                "loop_allowed": True,
                "routes": routes,
            })
        end_view = move_view

    post_dur = round(dur - t_active_end, 3)
    if t_goal_clamped is not None and post_dur > 0.05 and not foul_abort:
        from pipeline.core.action_library import get_action_render_trim
        _dis_sf, _dis_ef = get_action_render_trim("disappointed")
        _sf_int = int(_dis_sf) if _dis_sf is not None else 48
        _dis_clip_dur = (
            round(max(0.45, (int(_dis_ef) - _sf_int + 1) / 30.0), 3)
            if (_dis_ef is not None and int(_dis_ef) >= _sf_int)
            else 0.85
        )
        if post_dur > _dis_clip_dur + 0.35:
            _dis_dur = _dis_clip_dur
            _tail_idle = round(post_dur - _dis_dur, 3)
        else:
            _dis_dur = post_dur
            _tail_idle = 0.0
        actions.append({
            "action_id": "disappointed",
            "duration_sec": _dis_dur,
            "view": end_view,
            "start_frame": _sf_int,
            "loop_allowed": False,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _dis_dur, "x": 0.0, "y": 0.0}],
        })
        if _tail_idle > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": _tail_idle,
                "view": end_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _tail_idle, "x": 0.0, "y": 0.0}],
            })

    if eff_mode in EXPLICIT_TACKLE_MATCHUP_MODES:
        assert all(a["action_id"] != "get_tackled" for a in actions)
    else:
        assert all(a["action_id"] not in _FORBIDDEN_AUTONOMOUS_ACTIONS for a in actions)

    # Smooth any >= 90 deg view jumps (e.g. fast_run approach -> header) into <= 45 deg steps
    if len(actions) >= 2:
        from pipeline.resolvers.ambient_actors import _smooth_ambient_action_views
        actions = _smooth_ambient_action_views(actions, allow_split=True)

    entity: Dict[str, Any] = {
        "entity_id": f"defender_matchup_{matchup_index}",
        "entity_type": "player",
        "player_id": chosen_pid,
        "club_id": defending_club,
        "kit_id": defending_kit,
        "view": actions[0]["view"] if actions else pre_view,
        "is_ambient": False,
        "is_defender_matchup": True,
        "matchup_mode": eff_mode,
        "matchup_target_role": m.target_role,
        **({"matchup_anchor": anchor_meta} if anchor_meta is not None else {}),
        "spawn_offset": {"x": sx0, "y": sy0},
        "actions": actions,
    }
    return entity, chosen_pid


def attach_defender_matchups_to_timeline(
    timeline: Dict[str, Any],
    playbook: Any,
    pitch: Any,
    *,
    view_id: str,
    is_front: bool,
    is_away_goal: bool = False,
    total_duration: float = 4.0,
    t_goal: Optional[float] = None,
    project_root: Optional[Path] = None,
) -> List[str]:
    """Attaches explicit `playbook.defender_matchups` to a Corner/Freekick timeline before ambient actors.

    Returns the list of newly assigned defender `player_id`s (empty if no matchups configured).
    """
    matchups = list(getattr(playbook, "defender_matchups", None) or [])
    if not matchups:
        return []

    home_c = str(getattr(playbook, "home_team", "") or "").strip().lower()
    away_c = str(getattr(playbook, "away_team", "") or "").strip().lower()
    atk_c = str(getattr(playbook, "attacking_team", "") or home_c or "").strip().lower()
    def_club = str(getattr(playbook, "defending_team", "") or "").strip().lower()
    if not def_club or (atk_c and def_club == atk_c):
        def_club = away_c if (atk_c == home_c and away_c) else (home_c or away_c)
    if not def_club:
        return []

    def_kit = (
        str(getattr(playbook, "home_kit", "home") or "home")
        if (home_c and def_club == home_c)
        else str(getattr(playbook, "away_kit", "away") or "away")
    )
    used_pids = {
        str(e.get("player_id") or "").strip().lower()
        for e in (timeline.get("entities") or [])
        if e.get("player_id")
    }
    goal_x = -52.5 if is_front else (52.5 if is_away_goal else -52.5)
    ge = timeline.get("goal_event") or {}
    scorer_id = str(ge.get("scoring_player") or ge.get("scorer_id") or "").strip() or None
    eff_t_goal = t_goal if t_goal is not None else (float(ge["t_goal"]) if ge.get("t_goal") else None)

    added: List[str] = []
    for m_idx, m_raw in enumerate(matchups):
        try:
            m_obj = m_raw if isinstance(m_raw, DefenderMatchup) else DefenderMatchup.model_validate(m_raw)
        except Exception:
            continue
        ent, pid = build_defender_matchup_entity(
            matchup=m_obj,
            entities=timeline.get("entities") or [],
            pitch=pitch,
            duration_sec=total_duration,
            defending_club=def_club,
            defending_kit=def_kit,
            used_player_ids=used_pids,
            goal_x=goal_x,
            is_front=is_front,
            view_id=view_id,
            t_goal=eff_t_goal,
            scorer_id=scorer_id,
            project_root=project_root,
            matchup_index=m_idx,
            default_defender_id=(
                (getattr(playbook, "defender_id", None) or getattr(getattr(playbook, "cast", None), "defender", None))
                if m_idx == 0
                else None
            ),
        )
        if ent is not None:
            timeline.setdefault("entities", []).append(ent)
        if pid:
            used_pids.add(str(pid).strip().lower())
            added.append(str(pid).strip().lower())
    return added
