"""
Paket K: Live-Spieltags-Watcher (`/livescores/inplay`), Event-vor-Kommentar-Debounce,
VAR-Schutz, atomare Persistenz & Offline-Replay-Simulator.

Architektur:
- 100 % offline testbare, deterministische State-Machine (`process_inplay_snapshot`)
  entkoppelt vom HTTP-Transport und vom FastAPI-Router (`api/routes_live_watcher.py`).
- Alle blockierenden Operationen (Sportmonks HTTP, Video-Render) laufen im Background-Loop
  strikt über `asyncio.to_thread(...)`, sodass die Director-UI niemals blockiert.
- Token wird niemals geloggt oder im State persistiert.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .director_prefill import (
    _build_canvas_anchors,
    _cache_file_for_fixture,
    _pattern_badge,
    _sample_fixture_path,
    build_sequencer_tracks_from_playbook,
)
from .sportmonks_connector import (
    _TeamSpriteMapper,
    _extract_participants_map,
    _format_sportmonks_minute,
    _match_goal_comment_and_pre_context,
    _normalize_text,
    _pick_default_kits_for_club,
    _resolve_project_root,
    _unwrap_fixture,
    convert_sportmonks_goal_to_playbook,
    fetch_sportmonks_fixture,
    fetch_sportmonks_inplay,
    resolve_team_sprite_club,
    sportmonks_fixture_to_goal_records,
)

MIN_POLL_INTERVAL_SEC = 10.0
DEFAULT_POLL_INTERVAL_SEC = 15.0
DEFAULT_COMMENTARY_WAIT_SEC = 35.0
DEFAULT_LIVE_COMPOSITOR = "cv2"
DEFAULT_EXPECT_CATALOG_SHA = "e368e4123e22"
TERMINAL_OR_READY_STATUSES = {"READY", "RENDERING", "RENDERED", "ERROR", "DISMISSED"}


@dataclass
class LiveWatcherConfig:
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC
    commentary_wait_sec: float = DEFAULT_COMMENTARY_WAIT_SEC
    mode: str = "inbox"  # "inbox" | "auto_render"
    team_filter: str = ""
    league_ids: List[int] = field(default_factory=list)
    view: str = "front_view"
    aspect_ratio: str = "9:16"
    celebration_closeup: bool = True
    compositor: str = DEFAULT_LIVE_COMPOSITOR  # "cv2" (Default; Env OVERTURBO_COMPOSITOR=ffmpeg ueberschreibt) | "ffmpeg"
    expect_catalog_sha: str = DEFAULT_EXPECT_CATALOG_SHA  # 12-char CATALOG_SHA guard (Env OVERTURBO_EXPECT_CATALOG_SHA ueberschreibt)
    speculative_render: bool = True  # Vor-Render ab DETECTED (Env OVERTURBO_SPECULATIVE_RENDER=0 deaktiviert)

    def normalized(self) -> "LiveWatcherConfig":
        mode_clean = str(self.mode or "inbox").strip().lower()
        if mode_clean not in ("inbox", "auto_render"):
            mode_clean = "inbox"
        view_clean = str(self.view or "front_view").strip() or "front_view"
        aspect_clean = str(self.aspect_ratio or "9:16").strip() or "9:16"
        comp_clean = str(self.compositor or "").strip().lower()
        if comp_clean not in ("ffmpeg", "cv2"):
            comp_clean = DEFAULT_LIVE_COMPOSITOR
        sha_clean = str(self.expect_catalog_sha or "").strip()[:12]
        leagues: List[int] = []
        for lid in (self.league_ids or []):
            try:
                iv = int(lid)
                if iv > 0 and iv not in leagues:
                    leagues.append(iv)
            except (TypeError, ValueError):
                continue
        return LiveWatcherConfig(
            poll_interval_sec=max(MIN_POLL_INTERVAL_SEC, float(self.poll_interval_sec or DEFAULT_POLL_INTERVAL_SEC)),
            commentary_wait_sec=max(0.0, float(self.commentary_wait_sec if self.commentary_wait_sec is not None else DEFAULT_COMMENTARY_WAIT_SEC)),
            mode=mode_clean,
            team_filter=str(self.team_filter or "").strip(),
            league_ids=leagues,
            view=view_clean,
            aspect_ratio=aspect_clean,
            celebration_closeup=bool(self.celebration_closeup),
            compositor=comp_clean,
            expect_catalog_sha=sha_clean,
            speculative_render=bool(self.speculative_render),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "poll_interval_sec": self.poll_interval_sec,
            "commentary_wait_sec": self.commentary_wait_sec,
            "mode": self.mode,
            "team_filter": self.team_filter,
            "league_ids": list(self.league_ids),
            "view": self.view,
            "aspect_ratio": self.aspect_ratio,
            "celebration_closeup": self.celebration_closeup,
            "compositor": self.compositor,
            "expect_catalog_sha": self.expect_catalog_sha,
            "speculative_render": self.speculative_render,
        }


def _extract_goal_events_from_fixture(fx: Dict[str, Any]) -> List[Dict[str, Any]]:
    events = fx.get("events") or []
    goals: List[Dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        t_obj = ev.get("type") if isinstance(ev.get("type"), dict) else {}
        t_code = str(t_obj.get("code") or t_obj.get("developer_name") or "").lower()
        t_id = ev.get("type_id")
        if "disallowed" in t_code or "missed" in t_code:
            continue
        if t_id in (14, 15, 16) or t_code in ("goal", "penalty", "own-goal", "owngoal"):
            goals.append(ev)
    goals.sort(
        key=lambda e: (
            int(e.get("minute") or 0),
            int(e.get("extra_minute") or 0),
            int(e.get("sort_order") or 0),
            int(e.get("id") or 0),
        )
    )
    return goals


def make_goal_key(fixture_id: int, ev: Dict[str, Any]) -> str:
    """Eindeutiger Key pro Tor: `{fixture_id}:{event_id}` mit Fallback."""
    ev_id = ev.get("id")
    if ev_id is not None and str(ev_id).strip() != "":
        return f"{int(fixture_id)}:{ev_id}"
    m = int(ev.get("minute") or 0)
    ex = int(ev.get("extra_minute") or 0)
    pid = ev.get("player_id") or ev.get("player_name") or "unknown"
    return f"{int(fixture_id)}:{m}:{ex}:{pid}"


def _make_item_id(goal_key: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", f"goal_{goal_key}")


def _extract_live_score_and_minute(fx: Dict[str, Any]) -> Tuple[str, str]:
    scores = fx.get("scores") or []
    h_val, a_val = 0, 0
    found_score = False
    for sc in scores:
        if not isinstance(sc, dict):
            continue
        desc = str(sc.get("description") or "").upper()
        if desc in ("CURRENT", "2ND_HALF", "1ST_HALF", "FT"):
            s_obj = sc.get("score") or {}
            part = str(s_obj.get("participant") or "").lower()
            goals_n = int(s_obj.get("goals") or 0)
            if part == "home":
                h_val = goals_n
                found_score = True
            elif part == "away":
                a_val = goals_n
                found_score = True

    goals = _extract_goal_events_from_fixture(fx)
    if not found_score and goals:
        last_res = str(goals[-1].get("result") or "")
        m = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", last_res)
        if m:
            h_val, a_val = int(m.group(1)), int(m.group(2))

    # Spielminute aus Fixture-Metadaten, letztem Event oder Kommentar schätzen
    cur_min = fx.get("current_minute") or fx.get("minute")
    if cur_min is None:
        all_ev = [e for e in (fx.get("events") or []) if isinstance(e, dict) and e.get("minute") is not None]
        if all_ev:
            last_ev = max(all_ev, key=lambda e: (int(e.get("minute") or 0), int(e.get("extra_minute") or 0)))
            cur_min = _format_sportmonks_minute(last_ev.get("minute"), last_ev.get("extra_minute"))
        else:
            cur_min = "LIVE"
    else:
        cur_min = str(cur_min)
        if not cur_min.endswith("'") and cur_min.isdigit():
            cur_min = f"{cur_min}'"
    return f"{h_val}:{a_val}", str(cur_min)


def _slugify_filename(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "goal").lower()).strip("_")[:40] or "goal"


def _build_attacking_lineup(
    club_id: str,
    lineup: Any,
    display_overrides: Optional[Dict[str, Any]],
    project_root: Path,
) -> List[Dict[str, Any]]:
    from .live_ingest_helpers import resolve_player_display
    from .matchday_ssot import _load_club_cfg, get_cached_club_players

    club = str(club_id or "").strip().lower()
    if not club:
        return []

    cached = get_cached_club_players(club, project_root=project_root)
    cached_field = [
        player_id
        for player_id in (cached.get("field") or [])
        if player_id != "ghost_player" and not player_id.startswith("player_")
    ]
    goalkeepers = set(cached.get("gk") or [])
    club_cfg = _load_club_cfg(club, project_root)
    roster_cfg = club_cfg.get("roster") or {}
    squad_cfg = club_cfg.get("squad") or {}

    def player_ids(values: Any) -> List[str]:
        if not isinstance(values, (list, tuple)):
            return []
        result: List[str] = []
        for value in values:
            if isinstance(value, dict):
                value = value.get("player_id") or value.get("id")
            player_id = str(value or "").strip().lower()
            if player_id:
                result.append(player_id)
        return result

    configured_players = player_ids(roster_cfg.get("field_players"))
    if not configured_players:
        configured_players = [
            player_id
            for role in ("defense", "midfield", "attack")
            for player_id in player_ids(squad_cfg.get(role))
        ]
    goalkeepers.update(player_ids(roster_cfg.get("goalkeepers")))
    if squad_cfg.get("gk"):
        goalkeepers.add(str(squad_cfg["gk"]).strip().lower())

    candidates = player_ids(lineup) + configured_players + cached_field
    allowed = set(cached_field)
    result: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for player_id in candidates:
        if player_id in seen or player_id in goalkeepers:
            continue
        if allowed and player_id not in allowed:
            continue
        name, number = resolve_player_display(
            player_id,
            club,
            project_root,
            display_overrides,
        )
        display_name = str(name or player_id.replace("_", " ")).title()
        label = f"#{number} {display_name}" if number is not None else display_name
        result.append({
            "player_id": player_id,
            "name": display_name,
            "number": number,
            "label": label,
        })
        seen.add(player_id)
    return result


def _build_defending_lineup(
    club_id: str,
    lineup: Any,
    display_overrides: Optional[Dict[str, Any]],
    project_root: Path,
    exclude_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Builds the defending club's outfield roster sorted by `squad.defense` first, then rest."""
    from .live_ingest_helpers import resolve_player_display
    from .matchday_ssot import _load_club_cfg, get_cached_club_players
    from pipeline.resolvers.defender_matchup import load_club_defense_roster_and_heights

    club = str(club_id or "").strip().lower()
    if not club:
        return []

    cached = get_cached_club_players(club, project_root=project_root)
    cached_field = [
        pid
        for pid in (cached.get("field") or [])
        if pid != "ghost_player" and not pid.startswith("player_")
    ]
    goalkeepers = set(cached.get("gk") or [])
    club_cfg = _load_club_cfg(club, project_root)
    roster_cfg = club_cfg.get("roster") or {}
    squad_cfg = club_cfg.get("squad") or {}
    for gk_val in (roster_cfg.get("goalkeepers") or []):
        if isinstance(gk_val, str) and gk_val.strip():
            goalkeepers.add(gk_val.strip().lower())
    raw_sq_gk = squad_cfg.get("gk") or squad_cfg.get("goalkeeper")
    if isinstance(raw_sq_gk, str) and raw_sq_gk.strip():
        goalkeepers.add(raw_sq_gk.strip().lower())
    elif isinstance(raw_sq_gk, list):
        for g in raw_sq_gk:
            if isinstance(g, str) and g.strip():
                goalkeepers.add(g.strip().lower())

    ordered_defense_first, line_prio, _ = load_club_defense_roster_and_heights(
        club, project_root=project_root
    )

    def _extract_ids(values: Any) -> List[str]:
        if not isinstance(values, (list, tuple)):
            return []
        out: List[str] = []
        for v in values:
            if isinstance(v, dict):
                v = v.get("player_id") or v.get("id")
            s = str(v or "").strip().lower()
            if s:
                out.append(s)
        return out

    # Order: squad.defense first (from ordered_defense_first with prio==0), then lineup defenders,
    # then remaining ordered roster, then lineup rest, then cached_field.
    def_only = [pid for pid in ordered_defense_first if line_prio.get(pid, 3) == 0]
    lineup_ids = _extract_ids(lineup)
    rest_ordered = [pid for pid in ordered_defense_first if pid not in def_only]
    candidates = def_only + [p for p in lineup_ids if line_prio.get(p, 3) == 0] + rest_ordered + lineup_ids + cached_field

    allowed = set(cached_field)
    blocked = set(goalkeepers) | {str(x).strip().lower() for x in (exclude_ids or set()) if x}
    result: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for pid in candidates:
        if pid in seen or pid in blocked:
            continue
        if allowed and pid not in allowed:
            continue
        name, number = resolve_player_display(pid, club, project_root, display_overrides)
        display_name = str(name or pid.replace("_", " ")).title()
        label = f"#{number} {display_name}" if number is not None else display_name
        result.append({
            "player_id": pid,
            "name": display_name,
            "number": number,
            "label": label,
            "is_defender": line_prio.get(pid, 3) == 0,
        })
        seen.add(pid)
    return result


def _build_resolved_defaults(
    hyd: Dict[str, Any],
    atk_club: str,
    def_club: str,
    atk_lineup: List[Dict[str, Any]],
    def_lineup: List[Dict[str, Any]],
    project_root: Path,
) -> Dict[str, Any]:
    """Extracts human-readable resolved defaults from hydration without touching stored overrides."""
    from .live_ingest_helpers import resolve_player_display

    pb = hyd.get("playbook") or {}
    ev = hyd.get("event_payload") or {}
    cast = pb.get("cast") if isinstance(pb.get("cast"), dict) else {}
    disp_ov = hyd.get("player_display_overrides") or ev.get("player_display_overrides") or {}

    atk_by_id = {p["player_id"]: p["label"] for p in atk_lineup if p.get("player_id")}
    def_by_id = {p["player_id"]: p["label"] for p in def_lineup if p.get("player_id")}

    def _fmt_player(pid: Any, club: str, lookup: Dict[str, str]) -> str:
        p = str(pid or "").strip().lower()
        if not p or p in ("striker", "passer", "defender", "gk", "attacker", "ghost_player"):
            return ""
        if p in lookup:
            return lookup[p]
        try:
            name, num = resolve_player_display(p, club, project_root, disp_ov)
            dname = str(name or p.replace("_", " ")).title()
            return f"#{num} {dname}" if num is not None else dname
        except Exception:
            return p.replace("_", " ").title()

    pb_type = str(pb.get("playbook_type") or hyd.get("playbook_type") or ev.get("event_type") or "open_play").strip().lower()
    if pb_type in ("shot", "pass", "tackle"):
        pb_type = "open_play"

    shooter_id = str(ev.get("shooter_id") or cast.get("striker") or cast.get("shooter") or "").strip().lower()
    passer_id = str(ev.get("passer_id") or cast.get("passer") or cast.get("taker") or "").strip().lower()
    gk_id = str(ev.get("goalkeeper_id") or cast.get("gk") or "").strip().lower()

    matchups = pb.get("defender_matchups") or []
    first_m = matchups[0] if isinstance(matchups, list) and matchups and isinstance(matchups[0], dict) else {}
    defender_id = str(
        first_m.get("defender_id")
        or ev.get("defender_id")
        or (def_lineup[0]["player_id"] if def_lineup else "")
    ).strip().lower()
    defender_mode = str(first_m.get("mode") or "auto").strip().lower()

    finish_type = str(pb.get("finish_type") or ev.get("finish_type") or "").strip().lower()
    if not finish_type:
        bp = str(ev.get("body_part") or "").strip().lower()
        finish_type = "header" if "head" in bp else "finesse"

    raw_target = str(pb.get("target") or ev.get("target") or "").strip().lower()
    target_map = {
        "top_left": "top_left", "goal_left_top": "top_left",
        "top_center": "top_center", "goal_middle_top": "top_center",
        "top_right": "top_right", "goal_right_top": "top_right",
        "bottom_left": "bottom_left", "goal_left_bottom": "bottom_left", "goal_left_corner": "bottom_left",
        "bottom_center": "bottom_center", "goal_middle": "bottom_center",
        "bottom_right": "bottom_right", "goal_right_bottom": "bottom_right", "goal_right_corner": "bottom_right",
    }
    target_grid = target_map.get(raw_target, "")

    assist_side = str(pb.get("corner_side") or ev.get("assist_side") or "").strip().lower()
    if assist_side not in ("left", "right"):
        sy = ev.get("start_y")
        if isinstance(sy, (int, float)):
            assist_side = "left" if float(sy) < 42.0 else ("right" if float(sy) > 58.0 else "")

    assist_type = str(ev.get("shot_modifier") or "").strip().lower()
    if assist_type not in ("cross", "through_ball", "cutback", "rebound", "direct"):
        pp = str(ev.get("play_pattern") or "").strip().lower()
        if "counter" in pp:
            assist_type = "through_ball"
        elif "corner" in pp or pb_type == "corner":
            assist_type = "cross"
        else:
            assist_type = ""

    corner_variant = str(pb.get("corner_variant") or ("short" if pb.get("is_short_corner") else "direct")).strip().lower()
    freekick_variant = str(pb.get("freekick_type") or ("cross" if pb.get("is_cross") else "direct")).strip().lower()

    return {
        "playbook_type": pb_type,
        "shooter_id": shooter_id,
        "shooter_label": _fmt_player(shooter_id, atk_club, atk_by_id),
        "passer_id": passer_id,
        "passer_label": _fmt_player(passer_id, atk_club, atk_by_id),
        "defender_id": defender_id,
        "defender_label": _fmt_player(defender_id, def_club, def_by_id),
        "defender_mode": defender_mode,
        "goalkeeper_id": gk_id,
        "goalkeeper_label": _fmt_player(gk_id, def_club, {}),
        "assist_type": assist_type,
        "assist_side": assist_side,
        "finish_type": finish_type,
        "target_grid": target_grid,
        "corner_variant": corner_variant,
        "freekick_variant": freekick_variant,
    }


def _resolve_import_scores(ev: Dict[str, Any], g: Dict[str, Any], is_home_atk: bool) -> Tuple[str, str]:
    """Derives consistent `(score_before, score_after)` for imported goal JSONs without ever returning `X:Y -> X:Y`."""
    sb_h = max(0, int(ev.get("score_home", 0) or 0))
    sb_a = max(0, int(ev.get("score_away", 0) or 0))
    raw_before = str(g.get("score_before") or "").strip()
    raw_after = str(g.get("score_after") or "").strip()

    score_before = raw_before if raw_before else f"{sb_h}:{sb_a}"
    if not raw_after:
        sa_h = sb_h + (1 if is_home_atk else 0)
        sa_a = sb_a + (0 if is_home_atk else 1)
        return score_before, f"{sa_h}:{sa_a}"

    norm_b = score_before.replace("-", ":")
    norm_a = raw_after.replace("-", ":")
    if norm_a == "0:0":
        # 0:0 is impossible as a post-goal score -> treat as pre-goal 0:0 and increment scoring side
        sa_h = 1 if is_home_atk else 0
        sa_a = 0 if is_home_atk else 1
        return "0:0", f"{sa_h}:{sa_a}"
    if not raw_before and norm_a == norm_b:
        # `ev` already stored post-goal score -> derive pre-goal score cleanly
        parts = norm_a.split(":")
        if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
            ah, aa = int(parts[0].strip()), int(parts[1].strip())
            bh = max(0, ah - 1) if is_home_atk else ah
            ba = aa if is_home_atk else max(0, aa - 1)
            score_before = f"{bh}:{ba}"
    return score_before, raw_after


class LiveMatchdayWatcher:
    """
    Zentrale Live-Spieltags-Watcher State-Machine + Async-Background-Poller.

    - `process_inplay_snapshot(fixtures, now_ts)` ist 100 % synchron, deterministisch
      und offline testbar (ohne HTTP, ohne Sleep).
    - `start()` / `stop()` führen den Polling-Loop und etwaiges `auto_render`
      vollständig non-blocking über `asyncio.to_thread(...)` aus.
    """

    def __init__(
        self,
        project_root: Optional[Path | str] = None,
        state_file: Optional[Path | str] = None,
        config: Optional[LiveWatcherConfig] = None,
        inplay_fetcher: Optional[Callable[[], List[Dict[str, Any]]]] = None,
        fixture_fetcher: Optional[Callable[[int], Dict[str, Any]]] = None,
        render_fn: Optional[Callable[[Dict[str, Any], Path], Path]] = None,
        clock_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.project_root = _resolve_project_root(project_root)
        self.state_file = (
            Path(state_file)
            if state_file is not None
            else (self.project_root / "data" / "live_watcher_inbox.json")
        )
        self._state_mtime_ns: int = 0
        self.config: LiveWatcherConfig = (config or LiveWatcherConfig()).normalized()
        self._inplay_fetcher = inplay_fetcher
        self._fixture_fetcher = fixture_fetcher
        self._render_fn = render_fn
        self._clock = clock_fn or time.time

        self._lock = threading.RLock()
        self._lineup_cache: Dict[int, Dict[str, Any]] = {}
        self.seen_keys: Set[str] = set()
        self.inbox: Dict[str, Dict[str, Any]] = {}  # item_id -> full item dict
        self._key_to_item_id: Dict[str, str] = {}
        self.live_fixtures: List[Dict[str, Any]] = []

        # Laufzeit-Status
        self.running: bool = False
        self.simulating: bool = False
        self.poll_count: int = 0
        self.last_poll_ts: Optional[float] = None
        self.last_error: Optional[str] = None
        self._consecutive_errors: int = 0

        self._poll_task: Optional[asyncio.Task] = None
        self._sim_task: Optional[asyncio.Task] = None
        self._render_tasks: Set[asyncio.Task] = set()
        self._render_semaphore: Optional[asyncio.Semaphore] = None
        self._render_sem_loop: Optional[asyncio.AbstractEventLoop] = None

        self._load_state()

    # ── Persistenz (atomar) ───────────────────────────────────────────────────

    def _load_state(self) -> None:
        if not self.state_file.is_file():
            return
        try:
            st = self.state_file.stat()
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            self.seen_keys = set(str(k) for k in (raw.get("seen_keys") or []))
            loaded_inbox = raw.get("inbox") or {}
            if isinstance(loaded_inbox, dict):
                new_inbox: Dict[str, Dict[str, Any]] = {}
                new_key_map: Dict[str, str] = {}
                for item_id, item in loaded_inbox.items():
                    if isinstance(item, dict) and item.get("goal_key"):
                        new_inbox[str(item_id)] = item
                        new_key_map[str(item["goal_key"])] = str(item_id)
                self.inbox = new_inbox
                self._key_to_item_id = new_key_map
            self._state_mtime_ns = int(st.st_mtime_ns)
        except Exception:
            # Korruptes Cache-File darf Startup nie brechen
            pass

    def _reload_if_changed(self) -> None:
        """Lädt `data/live_watcher_inbox.json` neu, falls ein externes Skript sie geändert hat."""
        if not self.state_file.is_file():
            return
        try:
            mtime_ns = int(self.state_file.stat().st_mtime_ns)
        except OSError:
            return
        if mtime_ns != self._state_mtime_ns:
            self._load_state()

    def _save_state(self) -> None:
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "saved_ts": round(float(self._clock()), 3),
                "seen_keys": sorted(self.seen_keys),
                "inbox": self.inbox,
            }
            tmp_path = self.state_file.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            os.replace(str(tmp_path), str(self.state_file))
            try:
                self._state_mtime_ns = int(self.state_file.stat().st_mtime_ns)
            except OSError:
                pass
        except OSError:
            pass

    def reset_state(self) -> None:
        with self._lock:
            self.seen_keys.clear()
            self.inbox.clear()
            self._key_to_item_id.clear()
            self._lineup_cache.clear()
            self.live_fixtures = []
            self.last_error = None
            self.poll_count = 0
            self._consecutive_errors = 0
            self._save_state()

    # ── Filter & Lineup-Cache ─────────────────────────────────────────────────

    def _matches_filters(self, fx: Dict[str, Any]) -> bool:
        if self.config.league_ids:
            lid = fx.get("league_id")
            try:
                if lid is None or int(lid) not in self.config.league_ids:
                    return False
            except (TypeError, ValueError):
                return False

        raw_filter = str(self.config.team_filter or "").strip()
        if not raw_filter:
            return True

        tokens = [t.strip().lower() for t in raw_filter.split(",") if t.strip()]
        if not tokens:
            return True

        home_p, away_p = _extract_participants_map(fx)
        haystack = " ".join(
            str(v or "")
            for v in (
                fx.get("name"),
                home_p.get("name"),
                home_p.get("short_code"),
                away_p.get("name"),
                away_p.get("short_code"),
            )
        ).lower()
        return any(tok in haystack for tok in tokens)

    def _ensure_fixture_lineups(self, fx: Dict[str, Any]) -> Dict[str, Any]:
        """
        Stellt sicher, dass für jede aktive `fixture_id` Lineups & Formationen genau
        EINMALIG geladen und gecacht werden (spart Bandbreite beim 15s-Inplay-Polling).
        """
        fid = int(fx.get("id") or 0)
        if fid <= 0:
            return fx

        # Wenn der Snapshot selbst bereits Lineups mitbringt (z. B. Simulator/Test), direkt cachen
        if fx.get("lineups") and fid not in self._lineup_cache:
            self._lineup_cache[fid] = {
                "lineups": copy.deepcopy(fx.get("lineups") or []),
                "formations": copy.deepcopy(fx.get("formations") or []),
            }
            return fx

        if fid not in self._lineup_cache:
            full_fx: Optional[Dict[str, Any]] = None
            # 1. Lokaler Disk-Cache (`cache/sportmonks/fixture_{fid}.json`)
            cache_file = _cache_file_for_fixture(fid, self.project_root)
            if cache_file.is_file():
                try:
                    cached_raw = json.loads(cache_file.read_text(encoding="utf-8"))
                    full_fx = _unwrap_fixture(cached_raw)
                except Exception:
                    full_fx = None

            # 2. Sample-Fixture prüfen, falls identische ID
            if full_fx is None:
                sample_file = _sample_fixture_path(self.project_root)
                if sample_file.is_file():
                    try:
                        s_raw = json.loads(sample_file.read_text(encoding="utf-8"))
                        s_fx = _unwrap_fixture(s_raw)
                        if int(s_fx.get("id") or 0) == fid:
                            full_fx = s_fx
                    except Exception:
                        pass

            # 3. Einmaliger Live-Fetch über fixture_fetcher (oder fetch_sportmonks_fixture)
            if full_fx is None:
                try:
                    fetcher = self._fixture_fetcher or (
                        lambda f_id: fetch_sportmonks_fixture(f_id, project_root=self.project_root)
                    )
                    fetched = fetcher(fid)
                    full_fx = _unwrap_fixture(fetched) if isinstance(fetched, dict) else None
                except Exception:
                    full_fx = None

            self._lineup_cache[fid] = {
                "lineups": copy.deepcopy((full_fx or {}).get("lineups") or []),
                "formations": copy.deepcopy((full_fx or {}).get("formations") or []),
            }

        cached = self._lineup_cache.get(fid) or {}
        if cached.get("lineups") or cached.get("formations"):
            merged = dict(fx)
            if not merged.get("lineups") and cached.get("lineups"):
                merged["lineups"] = cached["lineups"]
            if not merged.get("formations") and cached.get("formations"):
                merged["formations"] = cached["formations"]
            return merged
        return fx

    # ── Hydration eines einzelnen Tors ────────────────────────────────────────

    def _hydrate_goal_for_inbox(
        self,
        fx: Dict[str, Any],
        target_ev: Dict[str, Any],
        goal_key: str,
    ) -> Dict[str, Any]:
        """
        Hydriert das erkannte Tor 1:1 über `sportmonks_connector` + `director_prefill`,
        sodass alle Playbook-Felder, `sequencer_tracks`, `player_display_overrides`
        und `team_display_overrides` fertig für die Director-UI bereitstehen.
        """
        home_p, away_p = _extract_participants_map(fx)
        home_name = str(home_p.get("name") or "Home")
        away_name = str(away_p.get("name") or "Away")
        home_club_id = resolve_team_sprite_club(home_name, project_root=self.project_root)
        away_club_id = resolve_team_sprite_club(away_name, project_root=self.project_root, avoid_club=home_club_id)
        _, h_gk_kit = _pick_default_kits_for_club(home_club_id, self.project_root)
        _, a_gk_kit = _pick_default_kits_for_club(away_club_id, self.project_root)

        records = sportmonks_fixture_to_goal_records(
            fixture_data=fx,
            view=self.config.view,
            aspect_ratio=self.config.aspect_ratio,
            celebration_closeup=self.config.celebration_closeup,
            project_root=self.project_root,
        )

        # Finde exakt den Record, der zu `target_ev` gehört
        ev_id_str = str(target_ev.get("id") or "").strip()
        target_min = _format_sportmonks_minute(target_ev.get("minute"), target_ev.get("extra_minute"))
        target_player = str(target_ev.get("player_name") or "").strip().lower()

        matched_rec: Optional[Dict[str, Any]] = None
        for rec in records:
            ev_p = rec["event_payload"]
            if ev_id_str and ev_p.event_id.endswith(f"_{ev_id_str}"):
                matched_rec = rec
                break
        if matched_rec is None:
            for rec in records:
                if rec["minute"] == target_min and (
                    not target_player or target_player in str(rec["scorer_name"]).lower()
                ):
                    matched_rec = rec
                    break
        if matched_rec is None and records:
            matched_rec = records[-1]

        if matched_rec is None:
            raise RuntimeError(f"Konnte kein Goal-Record für {goal_key} hydrieren.")

        ev_payload = matched_rec["event_payload"]

        # Spieltags-SSOT (`data/matchdays/md_<nr>.json`) für Trikotsatz, Stadion & Spielstand anwenden
        from pipeline.core.matchday_ssot import clamp_player_to_cached_roster, resolve_fixture_context
        fx_ctx = resolve_fixture_context(
            int(fx.get("id") or 0),
            project_root=self.project_root,
            goal_index=matched_rec["index"],
        )
        if fx_ctx:
            if fx_ctx.get("home_kit"):
                ev_payload.home_kit = fx_ctx["home_kit"]
            if fx_ctx.get("away_kit"):
                ev_payload.away_kit = fx_ctx["away_kit"]
            if fx_ctx.get("home_gk_kit"):
                h_gk_kit = fx_ctx["home_gk_kit"]
            if fx_ctx.get("away_gk_kit"):
                a_gk_kit = fx_ctx["away_gk_kit"]
            if fx_ctx.get("goals_count", 0) >= int(matched_rec["index"]):
                ev_payload.score_home = int(fx_ctx["score_home"])
                ev_payload.score_away = int(fx_ctx["score_away"])

        # Core-15 Cache-Guard: niemals uncached Spieler-IDs durchrutschen lassen (0 Blender-Fallbacks)
        # Jeden tatsaechlichen Remap strukturiert in ev_payload.provenance["player_remapped"] protokollieren!
        atk_c = str(ev_payload.attacking_team or home_club_id).strip().lower()
        def_c = str(ev_payload.defending_team or (away_club_id if atk_c == home_club_id else home_club_id)).strip().lower()
        clamp_remaps: List[Dict[str, Any]] = []
        for _role_f, _club_c, _is_gk, _excl in (
            ("shooter_id", atk_c, False, None),
            ("passer_id", atk_c, False, {ev_payload.shooter_id or ""}),
            ("goalkeeper_id", def_c, True, None),
            ("defender_id", def_c, False, None),
        ):
            _orig_pid = getattr(ev_payload, _role_f, None)
            if not _orig_pid:
                continue
            _eff_excl = {ev_payload.shooter_id or ""} if _role_f == "passer_id" else _excl
            _clamped = clamp_player_to_cached_roster(_orig_pid, _club_c, is_gk=_is_gk, project_root=self.project_root, exclude=_eff_excl)
            setattr(ev_payload, _role_f, _clamped)
            if _clamped and str(_clamped).strip().lower() != str(_orig_pid).strip().lower():
                clamp_remaps.append({
                    "role": _role_f,
                    "original": str(_orig_pid),
                    "requested": str(_orig_pid),
                    "mapped": str(_clamped),
                    "mapped_to": str(_clamped),
                    "team": _club_c,
                    "source": "roster_clamp",
                })
        if clamp_remaps:
            _prov = dict(ev_payload.provenance or {})
            _existing_pr = list(_prov.get("player_remapped") or [])
            _existing_pr.extend(clamp_remaps)
            _prov["player_remapped"] = _existing_pr
            ev_payload.provenance = _prov

        pb_dict = convert_sportmonks_goal_to_playbook(ev_payload, project_root=self.project_root)
        # Preserve raw Sportmonks commentary & provenance on playbook meta for preflight_audit.format_brief()
        _pb_meta = pb_dict.setdefault("meta", {})
        if isinstance(_pb_meta, dict):
            if matched_rec.get("commentary"):
                _pb_meta.setdefault("raw_comment", str(matched_rec["commentary"]))
            if "provenance" not in _pb_meta:
                _pb_meta["provenance"] = dict(ev_payload.provenance or {})
        pb_dict.setdefault("home_gk_kit", h_gk_kit)
        pb_dict.setdefault("away_gk_kit", a_gk_kit)
        if pb_dict.get("defending_team") == home_club_id:
            pb_dict["gk_kit"] = h_gk_kit
        else:
            pb_dict["gk_kit"] = a_gk_kit
        if fx_ctx and fx_ctx.get("stadium"):
            pb_dict.setdefault("match_context", {})["stadium"] = fx_ctx["stadium"]

        badge = _pattern_badge(
            str(ev_payload.event_type or "open_play"),
            str(ev_payload.play_pattern or "regular_play"),
            bool(ev_payload.is_rebound),
        )
        label = f"{matched_rec['minute']} · {matched_rec['score_after']} · {matched_rec['scorer_name']} · {badge}"
        seq_tracks = build_sequencer_tracks_from_playbook(pb_dict, project_root=self.project_root)
        canvas_anchors = _build_canvas_anchors(pb_dict)

        hydration_raw = {
            "fixture_id": int(fx.get("id") or 0),
            "match_name": str(fx.get("name") or f"{home_name} vs {away_name}"),
            "home_name": home_name,
            "away_name": away_name,
            "home_team": home_club_id,
            "away_team": away_club_id,
            "index": matched_rec["index"],
            "label": label,
            "badge": badge,
            "minute": matched_rec["minute"],
            "scoring_side": matched_rec["scoring_side"],
            "scoring_team_name": matched_rec["scoring_team_name"],
            "scorer_name": matched_rec["scorer_name"],
            "assist_name": matched_rec["assist_name"],
            "score_before": matched_rec["score_before"],
            "score_after": matched_rec["score_after"],
            "commentary": matched_rec["commentary"],
            "pre_context_comments": matched_rec["pre_context_comments"],
            "pre_events": matched_rec.get("pre_events") or [],
            "context_hint": matched_rec.get("context_hint") or "",
            "ingest_warnings": matched_rec.get("ingest_warnings") or [],
            "fixture_ssot": fx_ctx,
            "director_overrides": None,
            "playbook_type": pb_dict.get("playbook_type"),
            "event_payload": ev_payload.model_dump(mode="json"),
            "playbook": pb_dict,
            "sequencer_tracks": seq_tracks,
            "canvas_anchors": canvas_anchors,
            "player_display_overrides": pb_dict.get("player_display_overrides") or {},
            "team_display_overrides": pb_dict.get("team_display_overrides") or {
                home_club_id: home_name,
                away_club_id: away_name,
            },
        }
        return json.loads(json.dumps(hydration_raw, ensure_ascii=False, default=str))

    # ── Kern-State-Machine (100 % deterministisch & offline testbar!) ─────────

    def process_inplay_snapshot(
        self,
        fixtures: List[Dict[str, Any]],
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Verarbeitet einen Inplay-Snapshot (Liste von Sportmonks-Fixture-Dicts):
          1. Filtert nach `team_filter` & `league_ids`.
          2. Cacht Lineups einmalig pro neuer `fixture_id`.
          3. Führt Event-vor-Kommentar-Debounce (`DETECTED` -> `READY`) und VAR-Schutz
             (`DETECTED` -> `CANCELLED_VAR`) deterministisch aus.
          4. Persistiert Zustand atomar in `self.state_file`.

        Returns Zusammenfassung inkl. `newly_detected`, `newly_ready`, `cancelled_var`.
        """
        ts = float(now_ts if now_ts is not None else self._clock())
        newly_detected: List[str] = []
        newly_ready: List[str] = []
        cancelled_var: List[str] = []
        live_summary: List[Dict[str, Any]] = []

        with self._lock:
            self.poll_count += 1
            self.last_poll_ts = round(ts, 3)

            for raw_fx in (fixtures or []):
                if not isinstance(raw_fx, dict):
                    continue
                fx = _unwrap_fixture(raw_fx)
                if not self._matches_filters(fx):
                    continue

                fid = int(fx.get("id") or 0)
                if fid <= 0:
                    continue

                fx = self._ensure_fixture_lineups(fx)
                home_p, away_p = _extract_participants_map(fx)
                home_sm_id = home_p.get("id")
                home_name = str(home_p.get("name") or "Home")
                away_name = str(away_p.get("name") or "Away")
                score_str, min_str = _extract_live_score_and_minute(fx)

                live_summary.append({
                    "fixture_id": fid,
                    "league_id": fx.get("league_id"),
                    "match_name": str(fx.get("name") or f"{home_name} vs {away_name}"),
                    "home_name": home_name,
                    "away_name": away_name,
                    "score_display": score_str,
                    "minute": min_str,
                })

                goal_events = _extract_goal_events_from_fixture(fx)
                comments = fx.get("comments") or []
                current_keys: Set[str] = set()

                for ev in goal_events:
                    gkey = make_goal_key(fid, ev)
                    current_keys.add(gkey)

                    existing_id = self._key_to_item_id.get(gkey)
                    existing_item = self.inbox.get(existing_id) if existing_id else None

                    # Bereits fertig verarbeitetes oder persistiertes Tor -> niemals doppelt auslösen!
                    if gkey in self.seen_keys and (
                        existing_item is None or existing_item.get("status") in TERMINAL_OR_READY_STATUSES
                    ):
                        continue

                    t_obj = ev.get("type") if isinstance(ev.get("type"), dict) else {}
                    t_code = str(t_obj.get("code") or t_obj.get("developer_name") or "").lower()
                    is_own_goal = (ev.get("type_id") == 15) or ("own" in t_code)
                    is_home_ev = (ev.get("participant_id") == home_sm_id)
                    # Sportmonks v3 sets participant_id on own-goal events (type_id=15) to the benefiting team.
                    scoring_side = "home" if is_home_ev else "away"
                    scoring_team_name = home_name if scoring_side == "home" else away_name

                    minute_fmt = _format_sportmonks_minute(ev.get("minute"), ev.get("extra_minute"))
                    scorer_disp = str(ev.get("player_name") or "Torschütze").strip()
                    result_disp = str(ev.get("result") or score_str).replace("-", ":")

                    if existing_item is None:
                        item_id = _make_item_id(gkey)
                        existing_item = {
                            "item_id": item_id,
                            "goal_key": gkey,
                            "fixture_id": fid,
                            "match_name": f"{home_name} vs {away_name}",
                            "home_name": home_name,
                            "away_name": away_name,
                            "minute": minute_fmt,
                            "scorer_name": scorer_disp,
                            "scoring_team_name": scoring_team_name,
                            "scoring_side": scoring_side,
                            "score_after": result_disp,
                            "score_before": "",
                            "status": "DETECTED",
                            "first_seen_ts": round(ts, 3),
                            "updated_ts": round(ts, 3),
                            "ready_ts": None,
                            "ready_reason": None,
                            "commentary": "",
                            "playbook_type": None,
                            "badge": None,
                            "label": f"{minute_fmt} · {result_disp} · {scorer_disp}",
                            "dismissed": False,
                            "video_url": None,
                            "render_error": None,
                            "hydration": None,
                        }
                        self.inbox[item_id] = existing_item
                        self._key_to_item_id[gkey] = item_id
                        newly_detected.append(item_id)

                    if existing_item.get("status") == "DETECTED":
                        matched_comment, _ = _match_goal_comment_and_pre_context(ev, comments, scoring_team_name)
                        has_comment = bool(matched_comment and str(matched_comment.get("comment") or "").strip())
                        elapsed = ts - float(existing_item.get("first_seen_ts", ts))

                        if has_comment or elapsed >= self.config.commentary_wait_sec:
                            hydration = self._hydrate_goal_for_inbox(fx, ev, gkey)
                            if not has_comment and isinstance(hydration.get("playbook"), dict):
                                _pb_meta = hydration["playbook"].setdefault("meta", {})
                                if isinstance(_pb_meta, dict):
                                    _pb_prov = _pb_meta.setdefault("provenance", {})
                                    if isinstance(_pb_prov, dict):
                                        _pb_prov["commentary_timeout"] = True
                            existing_item["status"] = "READY"
                            existing_item["ready_ts"] = round(ts, 3)
                            existing_item["updated_ts"] = round(ts, 3)
                            existing_item["ready_reason"] = "commentary_arrived" if has_comment else "timeout_fallback"
                            existing_item["commentary"] = hydration.get("commentary") or ""
                            existing_item["score_before"] = hydration.get("score_before") or ""
                            existing_item["score_after"] = hydration.get("score_after") or result_disp
                            existing_item["scorer_name"] = hydration.get("scorer_name") or scorer_disp
                            existing_item["scoring_team_name"] = hydration.get("scoring_team_name") or scoring_team_name
                            existing_item["playbook_type"] = hydration.get("playbook_type")
                            existing_item["badge"] = hydration.get("badge")
                            existing_item["label"] = hydration.get("label") or existing_item["label"]
                            existing_item["hydration"] = hydration
                            self.seen_keys.add(gkey)
                            newly_ready.append(existing_item["item_id"])
                        elif (
                            self.config.mode == "auto_render"
                            and self._is_speculative_enabled()
                            and not existing_item.get("speculative_hydration")
                        ):
                            try:
                                existing_item["speculative_hydration"] = self._hydrate_goal_for_inbox(fx, ev, gkey)
                            except Exception:
                                pass

                # VAR-Schutz: DETECTED-Tore dieses Fixtures, die nicht mehr in `events` stehen -> CANCELLED_VAR!
                for item_id, item in list(self.inbox.items()):
                    if int(item.get("fixture_id") or 0) == fid and item.get("status") == "DETECTED":
                        if item.get("goal_key") not in current_keys:
                            item["status"] = "CANCELLED_VAR"
                            item["updated_ts"] = round(ts, 3)
                            item["ready_reason"] = "var_cancelled"
                            cancelled_var.append(item_id)

            self.live_fixtures = live_summary
            self._save_state()

        for cid in cancelled_var:
            self._discard_speculative_item(cid)

        return {
            "poll_count": self.poll_count,
            "live_fixtures_count": len(live_summary),
            "newly_detected": newly_detected,
            "newly_ready": newly_ready,
            "cancelled_var": cancelled_var,
        }

    # ── Synchroner Einmal-Poll & Auto-Render Helper ───────────────────────────

    def poll_once(self) -> Dict[str, Any]:
        fetcher = self._inplay_fetcher or (
            lambda: fetch_sportmonks_inplay(timeout=15.0, project_root=self.project_root)
        )
        fixtures = fetcher()
        self.last_error = None
        self._consecutive_errors = 0
        return self.process_inplay_snapshot(fixtures)

    _NON_VISUAL_PLAYBOOK_KEYS: Set[str] = {
        "commentary",
        "commentary_text",
        "commentary_script",
        "audio",
        "audio_config",
        "audio_override_wav",
        "tts_provider",
        "tts_voice_id",
        "tts_model",
        "tts_credits",
        "meta",
        "notes",
        "description",
        "event_id",
    }

    def _is_speculative_enabled(self) -> bool:
        env_val = os.environ.get("OVERTURBO_SPECULATIVE_RENDER", "").strip().lower()
        if env_val in ("0", "false", "off", "no"):
            return False
        if env_val in ("1", "true", "on", "yes"):
            return True
        return bool(getattr(self.config, "speculative_render", True))

    @classmethod
    def _visual_fingerprint(cls, playbook_dict: Dict[str, Any]) -> str:
        """SHA-256 fingerprint over all visual/choreography fields, ignoring pure commentary/audio/meta."""
        vis = {k: v for k, v in (playbook_dict or {}).items() if k not in cls._NON_VISUAL_PLAYBOOK_KEYS}
        raw = json.dumps(vis, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @staticmethod
    def _playbook_fingerprint(playbook_dict: Dict[str, Any]) -> str:
        raw = json.dumps(playbook_dict, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @staticmethod
    def _parse_composite_summary(stdout_text: str) -> Dict[str, Any]:
        for ln in reversed((stdout_text or "").splitlines()):
            s = ln.strip()
            if "[COMPOSITE_SUMMARY]" in s:
                idx = s.find("[COMPOSITE_SUMMARY]") + len("[COMPOSITE_SUMMARY]")
                payload = s[idx:].strip()
                try:
                    data = json.loads(payload)
                    if isinstance(data, dict):
                        missing = list(data.get("missing_assets") or [])
                        status = str(data.get("status") or ("DEGRADED" if missing else "OK")).upper()
                        if missing:
                            status = "DEGRADED"
                        return {"status": status, "missing_assets": missing}
                except Exception:
                    pass
        if "COMPOSITE DEGRADED" in (stdout_text or ""):
            return {"status": "DEGRADED", "missing_assets": []}
        return {"status": "OK", "missing_assets": []}

    def _default_render_item(
        self,
        playbook_dict: Dict[str, Any],
        out_mp4: Path,
        *,
        prebuilt: Optional[Dict[str, Any]] = None,
    ) -> Path:
        from config.path_resolver import load_paths_config, normalize_face_mode
        from pipeline.playbook_to_timeline import generate_timeline_from_playbook
        from pipeline.timeline_to_composite import generate_composite_job
        from .stage_timer import parse_timing_json

        eff_face_mode = normalize_face_mode(
            playbook_dict.get("face_mode") or os.environ.get("OVERTURBO_FACE_MODE") or "stylized"
        )
        paths_json = self.project_root / "config" / "paths_config.json"
        paths_cfg = load_paths_config(paths_json, face_mode=eff_face_mode)

        pb_sha = self._playbook_fingerprint(playbook_dict)
        build_s = 0.0
        if (
            isinstance(prebuilt, dict)
            and prebuilt.get("playbook_sha") == pb_sha
            and prebuilt.get("face_mode") == eff_face_mode
            and isinstance(prebuilt.get("comp_job"), dict)
        ):
            comp_job = copy.deepcopy(prebuilt["comp_job"])
        else:
            t_b0 = time.perf_counter()
            tl = generate_timeline_from_playbook(playbook_dict)
            comp_job = generate_composite_job(tl, paths_cfg)
            build_s = time.perf_counter() - t_b0
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        comp_job["out_mp4"] = str(out_mp4)
        comp_job["face_mode"] = eff_face_mode
        comp_json = out_mp4.with_suffix(".comp.json")
        comp_json.write_text(json.dumps(comp_job, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["OVERTURBO_FACE_MODE"] = eff_face_mode
        env["OVERTURBO_TIMING_PARENT"] = "1"
        env_comp = os.environ.get("OVERTURBO_COMPOSITOR", "").strip().lower()
        eff_compositor = env_comp if env_comp in ("ffmpeg", "cv2") else (self.config.compositor or DEFAULT_LIVE_COMPOSITOR)
        if eff_compositor in ("ffmpeg", "cv2"):
            env["OVERTURBO_COMPOSITOR"] = eff_compositor
        cmd = [
            sys.executable,
            str(paths_cfg["worker_composite_layers_py"]),
            "--job",
            str(comp_json),
            "--paths",
            str(paths_json),
        ]
        t_w0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(self.project_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        t_w_dt = time.perf_counter() - t_w0
        if proc.returncode != 0 or not out_mp4.is_file():
            raise RuntimeError(f"Auto-Render fehlgeschlagen (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
        summary = self._parse_composite_summary(proc.stdout or "")
        worker_timing = parse_timing_json(proc.stdout or "")
        with self._lock:
            meta_map = getattr(self, "_last_render_meta", None)
            if meta_map is None:
                meta_map = {}
                self._last_render_meta = meta_map
            meta_map[str(out_mp4)] = summary
            t_map = getattr(self, "_last_render_timing", None)
            if t_map is None:
                t_map = {}
                self._last_render_timing = t_map
            t_map[str(out_mp4)] = {
                "build": build_s,
                "worker_wall": t_w_dt,
                "worker": worker_timing,
                "mode": eff_compositor,
            }
        return out_mp4

    def apply_inbox_item_overrides(
        self,
        item_id: str,
        overrides: Any,
    ) -> Optional[Dict[str, Any]]:
        """Wendet die 5 Regiepult-Steuerungen auf einen Inbox-Entwurf an und regeneriert das Playbook."""
        from pipeline.core.director_overrides import DirectorOverrideRequest, build_director_override_playbook
        from pipeline.core.matchday_ssot import clamp_player_to_cached_roster, resolve_fixture_context

        with self._lock:
            item = self.inbox.get(item_id)
            if not item or not item.get("hydration"):
                return None
            hyd = copy.deepcopy(item["hydration"])
            fid = int(item.get("fixture_id") or hyd.get("fixture_id") or 0)
            goal_idx = int(hyd.get("index") or 1)

        ov_req = overrides if isinstance(overrides, DirectorOverrideRequest) else DirectorOverrideRequest(**dict(overrides))
        fx_ctx = resolve_fixture_context(fid, project_root=self.project_root, goal_index=goal_idx) or hyd.get("fixture_ssot")
        base_ev = dict(hyd.get("event_payload") or {})
        atk_c = str(base_ev.get("attacking_team") or base_ev.get("home_team") or "").strip().lower()
        def_c = str(base_ev.get("defending_team") or base_ev.get("away_team") or "").strip().lower()
        if atk_c:
            if base_ev.get("shooter_id"):
                base_ev["shooter_id"] = clamp_player_to_cached_roster(base_ev["shooter_id"], atk_c, is_gk=False, project_root=self.project_root)
            if ov_req.passer_id:
                ov_req = ov_req.model_copy(update={
                    "passer_id": clamp_player_to_cached_roster(
                        ov_req.passer_id, atk_c, is_gk=False, project_root=self.project_root, exclude={str(base_ev.get("shooter_id") or "")}
                    )
                })
        if def_c:
            if base_ev.get("goalkeeper_id"):
                base_ev["goalkeeper_id"] = clamp_player_to_cached_roster(base_ev["goalkeeper_id"], def_c, is_gk=True, project_root=self.project_root)
            if base_ev.get("defender_id"):
                base_ev["defender_id"] = clamp_player_to_cached_roster(base_ev["defender_id"], def_c, is_gk=False, project_root=self.project_root)
            ov_def_updates: Dict[str, Any] = {}
            if ov_req.defender_id:
                ov_def_updates["defender_id"] = clamp_player_to_cached_roster(
                    ov_req.defender_id, def_c, is_gk=False, project_root=self.project_root
                )
            if ov_req.secondary_defender_id:
                excl_d = {str(ov_def_updates.get("defender_id") or ov_req.defender_id or "")}
                ov_def_updates["secondary_defender_id"] = clamp_player_to_cached_roster(
                    ov_req.secondary_defender_id, def_c, is_gk=False, project_root=self.project_root, exclude=excl_d
                )
            if ov_def_updates:
                ov_req = ov_req.model_copy(update=ov_def_updates)

        new_ev, new_pb = build_director_override_playbook(
            base_event=base_ev,
            overrides=ov_req,
            fixture_ctx=fx_ctx,
            project_root=self.project_root,
        )
        seq_tracks = build_sequencer_tracks_from_playbook(new_pb, project_root=self.project_root)
        canvas_anchors = _build_canvas_anchors(new_pb)

        hyd["event_payload"] = new_ev
        hyd["playbook"] = new_pb
        hyd["playbook_type"] = new_pb.get("playbook_type")
        hyd["sequencer_tracks"] = seq_tracks
        hyd["canvas_anchors"] = canvas_anchors
        hyd["director_overrides"] = ov_req.model_dump()
        hyd["fixture_ssot"] = fx_ctx
        try:
            disp_ov_a = new_pb.get("player_display_overrides") or new_ev.get("player_display_overrides") or hyd.get("player_display_overrides") or {}
            atk_lu_a = _build_attacking_lineup(atk_c, hyd.get("attacking_lineup") or [], disp_ov_a, self.project_root)
            def_lu_a = _build_defending_lineup(def_c, hyd.get("defending_lineup") or [], disp_ov_a, self.project_root, exclude_ids={p["player_id"] for p in atk_lu_a if p.get("player_id")} if (def_c and def_c != atk_c) else None)
            hyd["attacking_lineup"] = atk_lu_a
            hyd["defending_lineup"] = def_lu_a
            hyd["resolved_defaults"] = _build_resolved_defaults(hyd, atk_c, def_c, atk_lu_a, def_lu_a, self.project_root)
        except Exception:
            pass
        hyd["player_display_overrides"] = (
            new_pb.get("player_display_overrides")
            or new_ev.get("player_display_overrides")
            or hyd.get("player_display_overrides")
            or {}
        )
        hyd["commentary_note"] = str(new_pb.get("commentary_note") or ov_req.commentary_note or "").strip()
        hyd["commentary_energy"] = new_pb.get("commentary_energy") or ov_req.commentary_energy or "standard"
        retained_warnings = [
            warning
            for warning in (hyd.get("ingest_warnings") or [])
            if not str(warning).startswith("Kurzformel wurde nicht angewendet:")
        ]
        hyd["ingest_warnings"] = list(
            dict.fromkeys([
                *retained_warnings,
                *(new_pb.get("ingest_warnings") or []),
            ])
        )

        with self._lock:
            if item_id in self.inbox:
                self.inbox[item_id]["hydration"] = hyd
                self.inbox[item_id]["playbook_type"] = new_pb.get("playbook_type")
                self.inbox[item_id]["director_overrides"] = ov_req.model_dump()
                self.inbox[item_id]["updated_ts"] = round(float(self._clock()), 3)
                self._save_state()

        steps = new_pb.get("steps") or []
        return {
            "item_id": item_id,
            "playbook_type": new_pb.get("playbook_type"),
            "finish_type": new_pb.get("finish_type"),
            "steps_summary": [
                {
                    "step_type": s.get("step_type"),
                    "actor": s.get("actor"),
                    "secondary_actor": s.get("secondary_actor"),
                    "pass_style": s.get("pass_style"),
                    "finish_type": s.get("finish_type"),
                }
                for s in steps
            ],
            "director_overrides": ov_req.model_dump(),
            "hydration": copy.deepcopy(hyd),
            **hyd,
        }

    def render_inbox_item_with_mode(
        self,
        item_id: str,
        silent_preview: bool = True,
        overrides: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Rendert einen Inbox-Entwurf entweder als stumme 0-Credit-Vorschau (`silent_preview=True`)
        oder als finalen Clip inkl. ElevenLabs-Kommentar (`silent_preview=False`).
        """
        if overrides is not None:
            ov_res = self.apply_inbox_item_overrides(item_id, overrides)
            if ov_res is None:
                return None

        with self._lock:
            item = self.inbox.get(item_id)
            if not item or not item.get("hydration") or not item["hydration"].get("playbook"):
                return None
            item["status"] = "RENDERING"
            item["updated_ts"] = round(float(self._clock()), 3)
            pb = copy.deepcopy(item["hydration"]["playbook"])
            pb["commentary_enabled"] = not bool(silent_preview)
            pb["tts_provider"] = "none" if silent_preview else "elevenlabs"
            fid = int(item.get("fixture_id") or 0)
            slug = _slugify_filename(f"{item.get('minute', '')}_{item.get('scorer_name', 'goal')}")
            suffix = "_preview.mp4" if silent_preview else "_final.mp4"
            out_dir = self.project_root / "output" / "live_matchday" / str(fid)
            out_mp4 = out_dir / f"{item_id}_{slug}{suffix}"
            self._save_state()

        try:
            from .stage_timer import StageTimer

            timer = StageTimer()
            rfn = self._render_fn or self._default_render_item
            t_r0 = time.perf_counter()
            final_path = rfn(pb, out_mp4)
            t_r_dt = time.perf_counter() - t_r0
            with self._lock:
                t_info = (getattr(self, "_last_render_timing", None) or {}).pop(str(out_mp4), None)
            if isinstance(t_info, dict):
                if t_info.get("build"):
                    timer.add("build", float(t_info["build"]))
                if isinstance(t_info.get("worker"), dict):
                    timer.merge_payload(t_info["worker"])
                else:
                    timer.add("encode", float(t_info.get("worker_wall") or t_r_dt))
                timer.set_meta(mode=t_info.get("mode"))
            else:
                timer.add("encode", t_r_dt)
            timer.finish()
            timer.emit_summary(spec="none")
            rel_url = f"/output/live_matchday/{fid}/{Path(final_path).name}"
            with self._lock:
                if item_id in self.inbox:
                    self.inbox[item_id]["status"] = "RENDERED"
                    self.inbox[item_id]["video_url"] = rel_url
                    self.inbox[item_id]["last_silent_preview"] = bool(silent_preview)
                    self.inbox[item_id]["render_error"] = None
                    self.inbox[item_id]["updated_ts"] = round(float(self._clock()), 3)
                    self._save_state()
            return {
                "ok": True,
                "item_id": item_id,
                "status": "RENDERED",
                "silent_preview": bool(silent_preview),
                "tts_provider": pb["tts_provider"],
                "tts_credits": 0 if silent_preview else None,
                "video_url": rel_url,
            }
        except Exception as exc:
            with self._lock:
                if item_id in self.inbox:
                    self.inbox[item_id]["status"] = "ERROR"
                    self.inbox[item_id]["render_error"] = str(exc)[:300]
                    self.inbox[item_id]["updated_ts"] = round(float(self._clock()), 3)
                    self._save_state()
            return {
                "ok": False,
                "item_id": item_id,
                "status": "ERROR",
                "silent_preview": bool(silent_preview),
                "error": str(exc)[:300],
            }

    def _get_render_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._render_semaphore is None or self._render_sem_loop is not loop:
            self._render_semaphore = asyncio.Semaphore(1)
            self._render_sem_loop = loop
        return self._render_semaphore

    def _run_auto_render_preflight(self, playbook_dict: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        """Runs preflight_audit + CATALOG_SHA check before auto-render.

        Returns (allowed, info_dict). Blocks auto-render (needs_approval=True) on
        any ERROR, CATALOG_SHA_MISMATCH, TEAM_REMAPPED, or PLAYER_REMAPPED.
        """
        from .preflight_audit import audit_scene_artifacts

        env_sha = os.environ.get("OVERTURBO_EXPECT_CATALOG_SHA", "").strip()[:12]
        expect_sha = (
            env_sha
            or (self.config.expect_catalog_sha or "").strip()[:12]
            or None
        )
        comp_job: Dict[str, Any] = {"layers": []}
        tl: Optional[Dict[str, Any]] = None
        prebuilt: Optional[Dict[str, Any]] = None
        build_s = 0.0
        if self._render_fn is None:
            from config.path_resolver import load_paths_config, normalize_face_mode
            from pipeline.playbook_to_timeline import generate_timeline_from_playbook
            from pipeline.timeline_to_composite import generate_composite_job

            t_b0 = time.perf_counter()
            eff_face_mode = normalize_face_mode(
                playbook_dict.get("face_mode") or os.environ.get("OVERTURBO_FACE_MODE") or "stylized"
            )
            paths_cfg = load_paths_config(self.project_root / "config" / "paths_config.json", face_mode=eff_face_mode)
            tl = generate_timeline_from_playbook(playbook_dict)
            comp_job = generate_composite_job(tl, paths_cfg)
            build_s = time.perf_counter() - t_b0
            prebuilt = {
                "playbook_sha": self._playbook_fingerprint(playbook_dict),
                "face_mode": eff_face_mode,
                "timeline": tl,
                "comp_job": comp_job,
            }

        t_a0 = time.perf_counter()
        rep = audit_scene_artifacts(
            comp_job=comp_job,
            timeline=tl,
            playbook=playbook_dict,
            project_root=self.project_root,
            check_assets=(self._render_fn is None),
            expect_catalog_sha=expect_sha,
        )
        audit_s = time.perf_counter() - t_a0
        blocking = [
            f for f in rep.findings
            if f.severity == "ERROR" or f.code in ("TEAM_REMAPPED", "PLAYER_REMAPPED", "CATALOG_SHA_MISMATCH")
        ]
        info = {
            "ok": len(blocking) == 0,
            "catalog_sha": rep.catalog_sha,
            "blocking_codes": sorted({f.code for f in blocking}),
            "findings": [f.__dict__ for f in rep.findings],
            "brief": rep.format_brief(),
            "prebuilt": prebuilt,
            "timings": {"build": round(build_s, 4), "audit": round(audit_s, 4)},
        }
        return (len(blocking) == 0), info

    def _cleanup_speculative_files(self, spec_mp4: Optional[Path | str]) -> None:
        if not spec_mp4:
            return
        p = Path(spec_mp4)
        for cand in (p, p.with_suffix(".comp.json"), p.with_suffix(".composite_summary.json")):
            try:
                if cand.is_file():
                    cand.unlink()
            except OSError:
                pass

    def _discard_speculative_item(self, item_id: str) -> None:
        """Cancels any running speculative task/subprocess and deletes *_spec.mp4 artifacts."""
        with self._lock:
            spec_procs = getattr(self, "_spec_procs", None) or {}
            proc = spec_procs.pop(item_id, None)
            spec_tasks = getattr(self, "_spec_tasks", None) or {}
            task = spec_tasks.pop(item_id, None)
            item = self.inbox.get(item_id)
            spec_path = item.get("speculative_mp4") if item else None
            if item is not None:
                if item.get("speculative_state") or spec_path or item.get("speculative_hydration"):
                    item["speculative_state"] = "DISCARDED"
                item["speculative_mp4"] = None
                item["speculative_visual_fp"] = None
                item["speculative_render_meta"] = None
                item["speculative_hydration"] = None
                self._save_state()

        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
        if task is not None:
            try:
                if not task.done():
                    task.cancel()
            except Exception:
                pass
        self._cleanup_speculative_files(spec_path)

    def _mux_speculative_to_final(
        self,
        spec_mp4: Path,
        playbook_dict: Dict[str, Any],
        out_mp4: Path,
    ) -> Path:
        """Finalizes a visual-fingerprint-matched *_spec.mp4 into out_mp4 via c:v copy (+ optional TTS audio mux)."""
        import shutil as _shutil

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        mux_fn = getattr(self, "_mux_fn", None)
        if callable(mux_fn):
            res = Path(mux_fn(spec_mp4, playbook_dict, out_mp4))
            self._cleanup_speculative_files(spec_mp4)
            return res

        audio_wav = str(playbook_dict.get("audio_override_wav") or "").strip()
        if audio_wav and Path(audio_wav).is_file():
            from config.path_resolver import load_paths_config
            paths_cfg = load_paths_config(self.project_root / "config" / "paths_config.json")
            ffmpeg_bin = str(paths_cfg.get("ffmpeg") or "ffmpeg")
            tmp_out = out_mp4.with_suffix(".mux_tmp.mp4")
            # Mix existing SFX track (0:a?) with new commentary WAV (1:a) while keeping video lossless (-c:v copy)
            cmd = [
                ffmpeg_bin, "-nostdin", "-y",
                "-i", str(spec_mp4),
                "-i", audio_wav,
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]",
                "-map", "0:v:0",
                "-map", "[aout]",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                str(tmp_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0 or not tmp_out.is_file():
                # Fallback if spec_mp4 had no audio stream: direct replace audio with -c:v copy
                cmd_fb = [
                    ffmpeg_bin, "-nostdin", "-y",
                    "-i", str(spec_mp4),
                    "-i", audio_wav,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart",
                    str(tmp_out),
                ]
                proc2 = subprocess.run(cmd_fb, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if proc2.returncode != 0 or not tmp_out.is_file():
                    raise RuntimeError(f"Speculative audio mux failed: {(proc2.stderr or proc.stderr)[-400:]}")
            if out_mp4.exists():
                out_mp4.unlink()
            tmp_out.rename(out_mp4)
        else:
            _shutil.copy2(spec_mp4, out_mp4)

        self._cleanup_speculative_files(spec_mp4)
        return out_mp4

    def _render_speculative_item_sync(self, item_id: str) -> Optional[Path]:
        """Speculatively pre-renders video for a DETECTED item into *_spec.mp4 (never final output!)."""
        if not self._is_speculative_enabled():
            return None

        from .stage_timer import StageTimer

        timer = StageTimer()
        with self._lock:
            item = self.inbox.get(item_id)
            if not item or item.get("status") != "DETECTED":
                return None
            spec_hyd = item.get("speculative_hydration") or item.get("hydration")
            if not spec_hyd or not spec_hyd.get("playbook"):
                return None
            spec_pb = copy.deepcopy(spec_hyd["playbook"])
            spec_pb["tts_provider"] = "none"
            fid = int(item.get("fixture_id") or 0)
            slug = _slugify_filename(f"{item.get('minute', '')}_{item.get('scorer_name', 'goal')}")
            out_dir = self.project_root / "output" / "live_matchday" / str(fid)
            spec_mp4 = out_dir / f"{item_id}_{slug}_spec.mp4"

        allowed, pf_info = self._run_auto_render_preflight(spec_pb)
        for _pk, _pv in (pf_info.get("timings") or {}).items():
            if _pv:
                timer.add(_pk, float(_pv))
        if not allowed:
            with self._lock:
                if item_id in self.inbox:
                    self.inbox[item_id]["speculative_state"] = "BLOCKED_PREFLIGHT"
                    self.inbox[item_id]["updated_ts"] = round(float(self._clock()), 3)
                    self._save_state()
            return None

        vis_fp = self._visual_fingerprint(spec_pb)
        with self._lock:
            item = self.inbox.get(item_id)
            if not item or item.get("status") in ("CANCELLED_VAR", "DISMISSED"):
                return None
            item["speculative_state"] = "RUNNING"
            item["speculative_mp4"] = str(spec_mp4)
            item["speculative_visual_fp"] = vis_fp
            item["updated_ts"] = round(float(self._clock()), 3)
            self._save_state()

        try:
            t_r0 = time.perf_counter()
            if self._render_fn is not None:
                rendered_p = Path(self._render_fn(spec_pb, spec_mp4))
            else:
                rendered_p = self._default_render_item(spec_pb, spec_mp4, prebuilt=pf_info.get("prebuilt"))
            t_r_dt = time.perf_counter() - t_r0

            with self._lock:
                meta_map = getattr(self, "_last_render_meta", None) or {}
                render_meta = meta_map.pop(str(spec_mp4), None)
                t_info = (getattr(self, "_last_render_timing", None) or {}).pop(str(spec_mp4), None)
            if isinstance(t_info, dict):
                if t_info.get("build"):
                    timer.add("build", float(t_info["build"]))
                if isinstance(t_info.get("worker"), dict):
                    timer.merge_payload(t_info["worker"])
                else:
                    timer.add("encode", float(t_info.get("worker_wall") or t_r_dt))
                timer.set_meta(mode=t_info.get("mode"))
            else:
                timer.add("encode", t_r_dt)
            if render_meta is None:
                sidecar = rendered_p.with_suffix(".composite_summary.json")
                if sidecar.is_file():
                    try:
                        render_meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    except Exception:
                        render_meta = None

            # VAR race guard: if cancelled/dismissed while rendering, discard immediately!
            with self._lock:
                cur_item = self.inbox.get(item_id)
                if not cur_item or cur_item.get("status") in ("CANCELLED_VAR", "DISMISSED"):
                    if cur_item is not None:
                        cur_item["speculative_state"] = "DISCARDED"
                        cur_item["speculative_mp4"] = None
                        cur_item["speculative_visual_fp"] = None
                        cur_item["speculative_render_meta"] = None
                        self._save_state()
                    self._cleanup_speculative_files(rendered_p)
                    return None
                cur_item["speculative_state"] = "READY_CACHE"
                cur_item["speculative_mp4"] = str(rendered_p)
                cur_item["speculative_visual_fp"] = vis_fp
                cur_item["speculative_render_meta"] = render_meta or {"status": "OK", "missing_assets": []}
                cur_item["speculative_mode"] = timer.meta.get("mode") or self.config.compositor or DEFAULT_LIVE_COMPOSITOR
                cur_item["updated_ts"] = round(float(self._clock()), 3)
                self._save_state()
            timer.finish()
            timer.emit_summary(spec="READY_CACHE")
            return rendered_p
        except Exception:
            self._cleanup_speculative_files(spec_mp4)
            with self._lock:
                if item_id in self.inbox and self.inbox[item_id].get("speculative_state") == "RUNNING":
                    self.inbox[item_id]["speculative_state"] = "DISCARDED"
                    self.inbox[item_id]["speculative_mp4"] = None
                    self._save_state()
            return None

    def _schedule_speculative_renders(self, newly_detected_ids: List[str]) -> None:
        if self.config.mode != "auto_render" or not newly_detected_ids or not self._is_speculative_enabled():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        sem = self._get_render_semaphore()
        spec_tasks = getattr(self, "_spec_tasks", None)
        if spec_tasks is None:
            spec_tasks = {}
            self._spec_tasks = spec_tasks

        async def _serialized_spec(target_id: str) -> None:
            async with sem:
                await asyncio.to_thread(self._render_speculative_item_sync, target_id)

        for iid in newly_detected_ids:
            with self._lock:
                it = self.inbox.get(iid)
                if not it or it.get("status") != "DETECTED" or not it.get("speculative_hydration"):
                    continue
            task = loop.create_task(_serialized_spec(iid))
            spec_tasks[iid] = task
            self._render_tasks.add(task)
            def _done(t, _iid=iid):
                self._render_tasks.discard(t)
                spec_tasks.pop(_iid, None)
            task.add_done_callback(_done)

    def _render_inbox_item_sync(self, item_id: str, auto_triggered: bool = False) -> Optional[str]:
        from .stage_timer import StageTimer

        timer = StageTimer()
        with self._lock:
            item = self.inbox.get(item_id)
            if not item or not item.get("hydration") or not item["hydration"].get("playbook"):
                return None
            pb = copy.deepcopy(item["hydration"]["playbook"])
            spec_mp4_str = item.get("speculative_mp4")
            spec_vis_fp = item.get("speculative_visual_fp")
            spec_state = item.get("speculative_state")
            spec_render_meta = copy.deepcopy(item.get("speculative_render_meta"))
            spec_mode = item.get("speculative_mode") or self.config.compositor or DEFAULT_LIVE_COMPOSITOR

        # Check speculative cache BEFORE running full preflight/render
        ready_vis_fp = self._visual_fingerprint(pb)
        spec_hit = bool(
            self._is_speculative_enabled()
            and spec_state == "READY_CACHE"
            and spec_mp4_str
            and Path(spec_mp4_str).is_file()
            and spec_vis_fp == ready_vis_fp
        )
        spec_invalidated = False
        if spec_mp4_str and not spec_hit and spec_state == "READY_CACHE":
            # Visual fields changed after commentary arrived -> invalidate & clean up *_spec.mp4
            spec_invalidated = True
            self._cleanup_speculative_files(spec_mp4_str)
            with self._lock:
                if item_id in self.inbox:
                    self.inbox[item_id]["speculative_state"] = "INVALIDATED"
                    self.inbox[item_id]["speculative_mp4"] = None
                    self.inbox[item_id]["speculative_visual_fp"] = None
                    self.inbox[item_id]["speculative_render_meta"] = None
                    self._save_state()

        prebuilt_from_pf: Optional[Dict[str, Any]] = None
        if auto_triggered and not spec_hit:
            allowed, pf_info = self._run_auto_render_preflight(pb)
            for _pk, _pv in (pf_info.get("timings") or {}).items():
                if _pv:
                    timer.add(_pk, float(_pv))
            if not allowed:
                with self._lock:
                    if item_id in self.inbox:
                        self.inbox[item_id]["status"] = "READY"
                        self.inbox[item_id]["needs_approval"] = True
                        self.inbox[item_id]["approval_reason"] = ", ".join(pf_info["blocking_codes"])
                        self.inbox[item_id]["preflight_findings"] = pf_info["findings"]
                        self.inbox[item_id]["preflight_brief"] = pf_info["brief"]
                        self.inbox[item_id]["updated_ts"] = round(float(self._clock()), 3)
                        self._save_state()
                return None
            prebuilt_from_pf = pf_info.get("prebuilt")

        with self._lock:
            item = self.inbox.get(item_id)
            if not item or not item.get("hydration") or not item["hydration"].get("playbook"):
                return None
            # Re-read playbook in case hydration/commentary updated while preflight ran
            pb = copy.deepcopy(item["hydration"]["playbook"])
            item["status"] = "RENDERING"
            item["needs_approval"] = False
            item["updated_ts"] = round(float(self._clock()), 3)
            fid = int(item.get("fixture_id") or 0)
            slug = _slugify_filename(f"{item.get('minute', '')}_{item.get('scorer_name', 'goal')}")
            out_dir = self.project_root / "output" / "live_matchday" / str(fid)
            out_mp4 = out_dir / f"{item_id}_{slug}.mp4"
            self._save_state()

        try:
            render_meta: Optional[Dict[str, Any]] = None
            if spec_hit:
                with timer.stage("mux"):
                    final_path = self._mux_speculative_to_final(Path(spec_mp4_str), pb, out_mp4)
                render_meta = spec_render_meta
                with self._lock:
                    if item_id in self.inbox:
                        self.inbox[item_id]["speculative_state"] = "USED_MUX"
                        self.inbox[item_id]["speculative_mp4"] = None
                ready_to_mp4 = timer.finish()
                timer.emit_summary(
                    mode=str(spec_mode),
                    enc="copy",
                    spec="USED_MUX",
                    ready_to_mp4=ready_to_mp4,
                )
            else:
                t_r0 = time.perf_counter()
                if self._render_fn is not None:
                    final_path = self._render_fn(pb, out_mp4)
                else:
                    final_path = self._default_render_item(pb, out_mp4, prebuilt=prebuilt_from_pf)
                t_r_dt = time.perf_counter() - t_r0
                with self._lock:
                    t_info = (getattr(self, "_last_render_timing", None) or {}).pop(str(out_mp4), None)
                if isinstance(t_info, dict):
                    if t_info.get("build"):
                        timer.add("build", float(t_info["build"]))
                    if isinstance(t_info.get("worker"), dict):
                        timer.merge_payload(t_info["worker"])
                    else:
                        timer.add("encode", float(t_info.get("worker_wall") or t_r_dt))
                    timer.set_meta(mode=t_info.get("mode"))
                else:
                    timer.add("encode", t_r_dt)
                timer.finish()
                timer.emit_summary(spec="INVALIDATED" if spec_invalidated else "none")

            if render_meta is None:
                with self._lock:
                    meta_map = getattr(self, "_last_render_meta", None) or {}
                    render_meta = meta_map.pop(str(out_mp4), None)
            if render_meta is None:
                sidecar = Path(final_path).with_suffix(".composite_summary.json")
                if sidecar.is_file():
                    try:
                        render_meta = json.loads(sidecar.read_text(encoding="utf-8"))
                    except Exception:
                        render_meta = None
            comp_status = str((render_meta or {}).get("status") or "OK").upper()
            missing_assets = list((render_meta or {}).get("missing_assets") or [])
            if missing_assets:
                comp_status = "DEGRADED"

            rel_url = f"/output/live_matchday/{fid}/{Path(final_path).name}"
            with self._lock:
                if item_id in self.inbox:
                    self.inbox[item_id]["status"] = "RENDERED"
                    self.inbox[item_id]["video_url"] = rel_url
                    self.inbox[item_id]["render_error"] = None
                    self.inbox[item_id]["compositor_status"] = comp_status
                    self.inbox[item_id]["missing_assets"] = missing_assets
                    if comp_status == "DEGRADED":
                        layer_names = [
                            str(m.get("layer") or m.get("entity_id") or m.get("action_id") or "?")
                            if isinstance(m, dict) else str(m)
                            for m in missing_assets[:3]
                        ]
                        detail = f"({len(missing_assets)}: {', '.join(layer_names)})" if layer_names else f"({len(missing_assets)})"
                        deg_tag = f"COMPOSITOR_DEGRADED{detail}"
                        prev_reason = str(self.inbox[item_id].get("approval_reason") or "").strip()
                        self.inbox[item_id]["needs_approval"] = True
                        self.inbox[item_id]["approval_reason"] = (
                            f"{prev_reason}, {deg_tag}" if prev_reason and deg_tag not in prev_reason else deg_tag
                        )
                    self.inbox[item_id]["updated_ts"] = round(float(self._clock()), 3)
                    self._save_state()
            return rel_url
        except Exception as exc:
            with self._lock:
                if item_id in self.inbox:
                    self.inbox[item_id]["status"] = "ERROR"
                    self.inbox[item_id]["render_error"] = str(exc)[:300]
                    self.inbox[item_id]["updated_ts"] = round(float(self._clock()), 3)
                    self._save_state()
            return None

    def _schedule_auto_renders(self, newly_ready_ids: List[str]) -> None:
        if self.config.mode != "auto_render" or not newly_ready_ids:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        sem = self._get_render_semaphore()

        async def _serialized_render(target_id: str) -> None:
            async with sem:
                await asyncio.to_thread(self._render_inbox_item_sync, target_id, True)

        for iid in newly_ready_ids:
            task = loop.create_task(_serialized_render(iid))
            self._render_tasks.add(task)
            task.add_done_callback(self._render_tasks.discard)

    # ── Async Background Polling Loop ─────────────────────────────────────────

    async def start(self, config: Optional[LiveWatcherConfig] = None) -> Dict[str, Any]:
        if config is not None:
            self.config = config.normalized()
        await self.stop_simulation()
        if self.running and self._poll_task and not self._poll_task.done():
            return self.get_status_payload()

        self.running = True
        self.last_error = None
        self._poll_task = asyncio.create_task(self._poll_loop())
        return self.get_status_payload()

    async def _poll_loop(self) -> None:
        try:
            while self.running:
                try:
                    res = await asyncio.to_thread(self.poll_once)
                    self._schedule_speculative_renders(res.get("newly_detected") or [])
                    self._schedule_auto_renders(res.get("newly_ready") or [])
                    sleep_sec = self.config.poll_interval_sec
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._consecutive_errors += 1
                    self.last_error = str(exc)[:240]
                    # Exponentielles Backoff bei Rate-Limit/Netzwerkfehler, max 120s
                    sleep_sec = min(120.0, self.config.poll_interval_sec * (2 ** min(3, self._consecutive_errors - 1)))
                await asyncio.sleep(sleep_sec)
        except asyncio.CancelledError:
            pass
        finally:
            self.running = False

    async def stop(self) -> Dict[str, Any]:
        self.running = False
        if self._poll_task and not self._poll_task.done():
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        self._poll_task = None
        await self.stop_simulation()
        return self.get_status_payload()

    async def stop_simulation(self) -> None:
        self.simulating = False
        if self._sim_task and not self._sim_task.done():
            self._sim_task.cancel()
            try:
                await self._sim_task
            except asyncio.CancelledError:
                pass
        self._sim_task = None

    async def start_simulation(
        self,
        tick_interval_sec: float = 2.0,
        reset_before_start: bool = True,
        sample_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        await self.stop()
        if reset_before_start:
            self.reset_state()

        sim = LiveMatchdaySimulator(project_root=self.project_root, sample_path=sample_path)
        self.simulating = True
        self.last_error = None

        async def _sim_runner() -> None:
            try:
                snapshots = sim.build_simulation_snapshots()
                base_ts = float(self._clock())
                for idx, snap in enumerate(snapshots):
                    if not self.simulating:
                        break
                    # Zeitraffer: jeder Tick simuliert +12s Spielzeit/Wartezeit
                    res = await asyncio.to_thread(
                        self.process_inplay_snapshot,
                        [snap],
                        base_ts + idx * 12.0,
                    )
                    self._schedule_auto_renders(res.get("newly_ready") or [])
                    if idx + 1 < len(snapshots):
                        await asyncio.sleep(max(0.05, float(tick_interval_sec)))
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                self.last_error = str(exc)[:240]
            finally:
                self.simulating = False

        self._sim_task = asyncio.create_task(_sim_runner())
        return self.get_status_payload()

    # ── Status & Inbox-Abfragen für FastAPI ───────────────────────────────────

    def dismiss_item(self, item_id: str) -> bool:
        with self._lock:
            item = self.inbox.get(item_id)
            if not item:
                return False
            item["dismissed"] = True
            if item.get("status") == "READY":
                item["status"] = "DISMISSED"
            item["updated_ts"] = round(float(self._clock()), 3)
            self._save_state()
            return True

    def get_inbox_item_hydration(self, item_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            self._reload_if_changed()
            item = self.inbox.get(item_id)
            if not item:
                return None
            out_item = copy.deepcopy(item)
        # Stelle sicher, dass open_play-Hydrations immer echte sequencer_tracks aus pb.steps liefern
        hyd = out_item.get("hydration")
        if isinstance(hyd, dict):
            pb_h = hyd.get("playbook") or {}
            if str(pb_h.get("playbook_type") or "") == "open_play" and not hyd.get("sequencer_tracks"):
                try:
                    from pipeline.core.director_prefill import build_sequencer_tracks_from_playbook
                    hyd["sequencer_tracks"] = build_sequencer_tracks_from_playbook(pb_h, project_root=self.project_root)
                except Exception:
                    pass
            if not hyd.get("label") and out_item.get("label"):
                hyd["label"] = out_item["label"]
            try:
                fx_ssot = hyd.get("fixture_ssot") or {}
                ev_h = hyd.get("event_payload") or {}
                atk_side = str(out_item.get("scoring_side") or hyd.get("scoring_side") or "home").lower()
                def_side = "home" if atk_side == "away" else "away"
                atk_c = str(fx_ssot.get("away_club" if atk_side == "away" else "home_club") or ev_h.get("attacking_team") or hyd.get("attacking_team") or "").strip().lower()
                def_c = str(fx_ssot.get("home_club" if def_side == "home" else "away_club") or ev_h.get("defending_team") or hyd.get("defending_team") or "").strip().lower()
                disp_ov = hyd.get("player_display_overrides") or ev_h.get("player_display_overrides")
                atk_lu = _build_attacking_lineup(atk_c, hyd.get("attacking_lineup") or ev_h.get("attacking_lineup") or fx_ssot.get("away_lineup" if atk_side == "away" else "home_lineup") or [], disp_ov, self.project_root)
                def_lu = _build_defending_lineup(def_c, hyd.get("defending_lineup") or ev_h.get("defending_lineup") or fx_ssot.get("home_lineup" if def_side == "home" else "away_lineup") or [], disp_ov, self.project_root, exclude_ids={p["player_id"] for p in atk_lu if p.get("player_id")} if (def_c and def_c != atk_c) else None)
                hyd["attacking_lineup"] = atk_lu
                hyd["defending_lineup"] = def_lu
                hyd["resolved_defaults"] = _build_resolved_defaults(hyd, atk_c, def_c, atk_lu, def_lu, self.project_root)
            except Exception:
                pass
        return out_item

    def import_cached_fixture_goals(
        self,
        fixture_id: int,
        *,
        clear_existing: bool = True,
    ) -> Dict[str, Any]:
        """
        Baut alle Tore eines lokal gecachten Sportmonks-Fixtures (`cache/sportmonks/fixture_<id>.json`)
        frisch über die aktuelle `sportmonks_connector -> event_ingest -> preflight_audit`-Kette
        in die Live-Inbox (0 Live-API-/TTS-Calls).
        """
        fx_path = self.project_root / "cache" / "sportmonks" / f"fixture_{int(fixture_id)}.json"
        if not fx_path.is_file():
            raise FileNotFoundError(f"Gecachtes Sportmonks-Fixture nicht gefunden: {fx_path}")

        fx = _unwrap_fixture(json.loads(fx_path.read_text(encoding="utf-8")))
        if clear_existing:
            self.reset_state()

        # Alle Tore direkt mit Kommentaren (commentary_wait_sec=0 für deterministischen Sofort-READY-Import)
        orig_wait = self.config.commentary_wait_sec
        self.config.commentary_wait_sec = 0.0
        try:
            t_imp = round(float(self._clock()), 3)
            res = self.process_inplay_snapshot([fx], now_ts=t_imp)
            imported_ids = list(res.get("newly_ready") or [])
            still_det = [iid for iid in (res.get("newly_detected") or []) if iid not in imported_ids]
            if still_det:
                res2 = self.process_inplay_snapshot([fx], now_ts=t_imp + 1.0)
                imported_ids.extend(iid for iid in (res2.get("newly_ready") or []) if iid not in imported_ids)
        finally:
            self.config.commentary_wait_sec = orig_wait
        for iid in imported_ids:
            with self._lock:
                it = self.inbox.get(iid)
                if not it or not (it.get("hydration") or {}).get("playbook"):
                    continue
                pb = copy.deepcopy(it["hydration"]["playbook"])
                pb["tts_provider"] = "none"
                it["hydration"]["playbook"] = pb
            allowed, pf_info = self._run_auto_render_preflight(pb)
            with self._lock:
                if iid in self.inbox:
                    self.inbox[iid]["needs_approval"] = not allowed
                    self.inbox[iid]["approval_reason"] = ", ".join(pf_info.get("blocking_codes") or [])
                    self.inbox[iid]["preflight_findings"] = pf_info.get("findings") or []
                    self.inbox[iid]["preflight_brief"] = pf_info.get("brief") or ""
                    self.inbox[iid]["error_count"] = sum(
                        1 for f in (pf_info.get("findings") or []) if f.get("severity") == "ERROR"
                    )
                    self.inbox[iid]["warn_count"] = sum(
                        1 for f in (pf_info.get("findings") or []) if f.get("severity") == "WARN"
                    )
                    self._save_state()

        return {
            "source": f"fixture_{int(fixture_id)}",
            "fixture_id": int(fixture_id),
            "imported_count": len(imported_ids),
            "imported_ids": imported_ids,
        }

    def import_matchday_goals_json(
        self,
        json_path: Optional[Path | str] = None,
        apply_goal01_volley_preset: bool = True,
        clear_existing: bool = True,
    ) -> Dict[str, Any]:
        """
        Importiert Tore aus `tmp/last_matchday_goals/matchday_goals.json` (Spieltag 13)
        frisch über die aktuelle `event_ingest -> preflight_audit`-Kette in die Live-Inbox.
        """
        from pipeline.core.director_overrides import DirectorOverrideRequest, _load_club_number_lookup
        from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
        from pipeline.core.matchday_ssot import (
            clamp_player_to_cached_roster,
            get_locally_cached_clubs,
            resolve_fixture_context,
        )

        src = Path(json_path) if json_path else (self.project_root / "tmp" / "last_matchday_goals" / "matchday_goals.json")
        if not src.is_file():
            raise FileNotFoundError(f"Matchday-Goals-JSON nicht gefunden: {src}")

        if clear_existing:
            self.reset_state()

        data = json.loads(src.read_text(encoding="utf-8"))
        goals = list(data.get("goals") or [])
        cached_clubs = set(get_locally_cached_clubs(self.project_root))
        imported_ids: List[str] = []
        now_ts = round(float(self._clock()), 3)
        player_number_cache: Dict[str, Dict[str, int]] = {}

        for idx, g in enumerate(goals, start=1):
            raw_draft = g.get("inbox_draft") or {}
            ev = dict(raw_draft.get("event_payload") if isinstance(raw_draft.get("event_payload"), dict) else raw_draft)
            fid = int(g.get("fixture_id") or ev.get("fixture_id") or (99000 + idx))
            ht = str(ev.get("home_team") or "bayer_leverkusen").strip().lower()
            at = str(ev.get("away_team") or "werder_bremen").strip().lower()
            atk = str(ev.get("attacking_team") or ht).strip().lower()
            is_home_atk = (atk == ht)

            # Nur lokal gecachte Core-15-Klubs zulassen (0 Blender-Fallbacks!)
            team_remapped: List[Dict[str, Any]] = []
            if cached_clubs and ht not in cached_clubs:
                orig_ht = ht
                ht = "bayer_leverkusen" if at != "bayer_leverkusen" else "borussia_dortmund"
                team_remapped.append({"role": "home_team", "original": orig_ht, "mapped": ht})
            if cached_clubs and at not in cached_clubs:
                orig_at = at
                at = "werder_bremen" if ht != "werder_bremen" else "sc_freiburg"
                team_remapped.append({"role": "away_team", "original": orig_at, "mapped": at})
            atk = ht if is_home_atk else at
            def_t = at if is_home_atk else ht

            h_kit_def, _ = _pick_default_kits_for_club(ht, self.project_root, preferred_kit="home")
            a_kit_def, _ = _pick_default_kits_for_club(at, self.project_root, preferred_kit="away", avoid_kit=h_kit_def)
            fx_ctx_pre = resolve_fixture_context(fid, project_root=self.project_root)

            ev["home_team"] = ht
            ev["away_team"] = at
            ev["attacking_team"] = atk
            ev["defending_team"] = def_t
            ev["home_kit"] = (fx_ctx_pre or {}).get("home_kit") or h_kit_def
            ev["away_kit"] = (fx_ctx_pre or {}).get("away_kit") or a_kit_def
            ev["run_mode"] = "competitive_mode"

            ingest_warnings: List[str] = []
            raw_player_overrides = ev.get("player_display_overrides")
            player_overrides = {
                str(player_id): dict(entry)
                for player_id, entry in (raw_player_overrides.items() if isinstance(raw_player_overrides, dict) else [])
                if isinstance(entry, dict)
            }
            old_actor_ids = {
                str(ev.get(key)).strip().lower()
                for key in ("shooter_id", "passer_id", "initial_shooter_id", "second_shooter_id", "rebound_shooter_id")
                if ev.get(key)
            }
            actor_mapper = _TeamSpriteMapper(atk, [], self.project_root)
            scorer_name = str(g.get("scorer_real") or g.get("scorer_name") or "").strip()
            mapped_scorer_id: Optional[str] = None
            unresolved_scorer = False
            if scorer_name:
                mapped_scorer_id, _ = actor_mapper.resolve(player_name=scorer_name)
                if mapped_scorer_id:
                    ev["shooter_id"] = mapped_scorer_id
                    number_map = player_number_cache.get(atk)
                    if number_map is None:
                        number_map = {
                            player_id: int(number)
                            for number, player_id in _load_club_number_lookup(atk, project_root=self.project_root).items()
                            if str(number).isdigit()
                        }
                        player_number_cache[atk] = number_map
                    matching_old_override = next(
                        (
                            entry
                            for entry in player_overrides.values()
                            if _normalize_text(str(entry.get("name") or "")) == _normalize_text(scorer_name)
                        ),
                        {},
                    )
                    scorer_override: Dict[str, Any] = {"name": scorer_name}
                    jersey_number = number_map.get(mapped_scorer_id) or matching_old_override.get("number")
                    if jersey_number is not None:
                        scorer_override["number"] = int(jersey_number)
                    player_overrides[mapped_scorer_id] = scorer_override
                else:
                    unresolved_scorer = True
                    ev["shooter_id"] = None
                    ingest_warnings.extend(actor_mapper.warnings)
                    ingest_warnings.append(
                        f"Torschütze {scorer_name!r} konnte nicht eindeutig im Kader {atk} aufgelöst werden; "
                        "die vorgebackene Spieler-ID wurde verworfen."
                    )

            has_source_event_context = any(key in g for key in ("raw_event_type", "comment", "pre_context"))
            if "assister_real" in g or "assister_name" in g:
                assister_name = str(g.get("assister_real") or g.get("assister_name") or "").strip()
                old_passer_id = str(ev.get("passer_id") or "").strip().lower()
                mapped_passer_id: Optional[str] = None
                if assister_name:
                    mapped_passer_id, _ = actor_mapper.resolve(
                        player_name=assister_name,
                        exclude_sprites={mapped_scorer_id} if mapped_scorer_id else None,
                    )
                    if mapped_passer_id:
                        passer_override: Dict[str, Any] = {"name": assister_name}
                        number_map = player_number_cache.get(atk)
                        if number_map is None:
                            number_map = {
                                player_id: int(number)
                                for number, player_id in _load_club_number_lookup(atk, project_root=self.project_root).items()
                                if str(number).isdigit()
                            }
                            player_number_cache[atk] = number_map
                        if number_map.get(mapped_passer_id) is not None:
                            passer_override["number"] = number_map[mapped_passer_id]
                        player_overrides[mapped_passer_id] = passer_override
                    else:
                        ingest_warnings.extend(actor_mapper.warnings)
                        ingest_warnings.append(
                            f"Vorlagengeber {assister_name!r} konnte nicht eindeutig im Kader {atk} aufgelöst werden; "
                            "die vorgebackene Passgeber-ID wurde entfernt."
                        )
                    ev["passer_id"] = mapped_passer_id
                elif has_source_event_context:
                    ev["passer_id"] = None
                if old_passer_id and ev.get("passer_id") != old_passer_id:
                    player_overrides.pop(old_passer_id, None)

            source_event_type = str(g.get("raw_event_type") or "").strip().lower()
            source_context = " ".join(
                str(g.get(key) or "")
                for key in ("comment", "pre_context")
            )
            is_source_rebound = bool(
                g.get("is_rebound") is True
                or g.get("initial_shot_outcome")
                or g.get("initial_shooter_real")
                or "rebound" in source_event_type
                or re.search(
                    r"\b(?:abpraller|nachschuss|rebound|attempt\s+(?:saved|blocked)|"
                    r"(?:hits?|strikes?)\s+the\s+(?:left\s+|right\s+)?(?:post|crossbar|bar|woodwork))\b",
                    source_context,
                    re.IGNORECASE,
                )
            )
            if source_event_type in {"shot", "open_play", "freekick", "penalty", "corner", "pass", "tackle"}:
                ev["event_type"] = source_event_type
            if has_source_event_context:
                ev["is_rebound"] = is_source_rebound
                if not is_source_rebound:
                    for key in (
                        "initial_shot_outcome",
                        "initial_shooter_id",
                        "second_shooter_id",
                        "rebound_shooter_id",
                        "initial_body_part",
                        "initial_start_x",
                        "initial_start_y",
                        "initial_target",
                    ):
                        ev[key] = None
                    if str(ev.get("shot_modifier") or "").lower() in {
                        "rebound",
                        "rebound_post",
                        "rebound_gk",
                        "rebound_fumble",
                    }:
                        ev["shot_modifier"] = None
                    for stale_id in old_actor_ids:
                        if stale_id != mapped_scorer_id and stale_id != ev.get("passer_id"):
                            player_overrides.pop(stale_id, None)
            ev["player_display_overrides"] = player_overrides
            no_source_assister = (
                ("assister_real" in g or "assister_name" in g)
                and not str(g.get("assister_real") or g.get("assister_name") or "").strip()
            )
            omit_unattributed_through_ball = (
                no_source_assister
                and not ev.get("passer_id")
                and str(ev.get("shot_modifier") or "").lower() == "through_ball"
                and not unresolved_scorer
            )
            if omit_unattributed_through_ball:
                ingest_warnings.append(
                    "Die Quelle markiert einen Steilpass, nennt aber keinen Vorlagengeber; "
                    "es wurde keine Passgeber-Spur erfunden."
                )

            if ev.get("shooter_id"):
                ev["shooter_id"] = clamp_player_to_cached_roster(ev["shooter_id"], atk, is_gk=False, project_root=self.project_root)
            if ev.get("passer_id"):
                ev["passer_id"] = clamp_player_to_cached_roster(
                    ev["passer_id"], atk, is_gk=False, project_root=self.project_root, exclude={str(ev.get("shooter_id") or "")}
                )
            if ev.get("goalkeeper_id"):
                ev["goalkeeper_id"] = clamp_player_to_cached_roster(ev["goalkeeper_id"], def_t, is_gk=True, project_root=self.project_root)
            if ev.get("defender_id"):
                ev["defender_id"] = clamp_player_to_cached_roster(ev["defender_id"], def_t, is_gk=False, project_root=self.project_root)

            allowed = set(MatchEventPayload.model_fields.keys())
            clean_ev = {k: v for k, v in ev.items() if k in allowed and v is not None}
            playbook_ev = dict(clean_ev)
            if omit_unattributed_through_ball:
                playbook_ev["shot_modifier"] = None
                if playbook_ev.get("end_x") is not None and playbook_ev.get("end_y") is not None:
                    playbook_ev["start_x"] = playbook_ev["end_x"]
                    playbook_ev["start_y"] = playbook_ev["end_y"]
                playbook_ev["end_x"] = playbook_ev.get("start_x", 88.5)
                playbook_ev["end_y"] = playbook_ev.get("start_y", 50.0)
                playbook_ev["ticker_text"] = None
                playbook_ev["description"] = None
            if unresolved_scorer:
                pb_dict = {"playbook_type": str(ev.get("event_type") or "open_play")}
            else:
                try:
                    pb_dict = convert_match_event_to_playbook(MatchEventPayload(**playbook_ev), project_root=self.project_root)
                except Exception:
                    pb_dict = {"playbook_type": str(ev.get("event_type") or "open_play")}
            if omit_unattributed_through_ball and isinstance(pb_dict.get("cast"), dict):
                pb_dict["cast"]["passer"] = ""
            if ingest_warnings:
                pb_dict["ingest_warnings"] = list(
                    dict.fromkeys([*(pb_dict.get("ingest_warnings") or []), *ingest_warnings])
                )
            _pb_meta_imp = pb_dict.setdefault("meta", {})
            if isinstance(_pb_meta_imp, dict):
                _imp_comment = str(g.get("comment") or ev.get("ticker_text") or "").strip()
                if _imp_comment:
                    _pb_meta_imp.setdefault("raw_comment", _imp_comment)
                _imp_prov = dict(_pb_meta_imp.get("provenance") or {})
                if team_remapped:
                    _imp_prov["team_remapped"] = team_remapped
                if unresolved_scorer and scorer_name:
                    _pr = list(_imp_prov.get("player_remapped") or [])
                    _pr.append({"role": "shooter_id", "requested": scorer_name, "original": scorer_name, "mapped": str(ev.get("shooter_id") or "unresolved"), "mapped_to": str(ev.get("shooter_id") or "unresolved"), "team": atk, "source": "st13_import"})
                    _imp_prov["player_remapped"] = _pr
                _pb_meta_imp["provenance"] = _imp_prov

            from pipeline.core.preflight_audit import audit_scene_artifacts
            _pf_rep = audit_scene_artifacts(
                comp_job={"layers": []},
                timeline=None,
                playbook=pb_dict,
                project_root=self.project_root,
                check_assets=False,
                expect_catalog_sha=self.config.expect_catalog_sha or None,
            )
            _pf_blocking = [
                f for f in _pf_rep.findings
                if f.severity == "ERROR" or f.code in ("TEAM_REMAPPED", "PLAYER_REMAPPED", "CATALOG_SHA_MISMATCH")
            ]

            is_goal_01 = (idx == 1 and ht == "hamburger_sv" and at == "schalke_04")
            item_id = "goal_01_hsv_s04" if is_goal_01 else f"st13_goal_{idx:02d}"
            goal_key = f"{fid}:{idx}"
            fx_ctx = fx_ctx_pre

            match_name = str(g.get("match") or f"{ht} vs {at}")
            parts_m = match_name.split(" vs. ") if " vs. " in match_name else [ht, at]
            home_name = parts_m[0]
            away_name = parts_m[1] if len(parts_m) > 1 else at
            scoring_side = "home" if is_home_atk else "away"
            scoring_team_name = home_name if is_home_atk else away_name
            score_before, score_after = _resolve_import_scores(ev, g, is_home_atk)

            preview_rel: Optional[str] = None
            if is_goal_01:
                cand_prev = self.project_root / "output" / "live_matchday" / str(fid) / "goal_01_hsv_s04_10_kenan_karaman_preview.mp4"
                if cand_prev.is_file():
                    preview_rel = f"/output/live_matchday/{fid}/{cand_prev.name}"

            try:
                from pipeline.core.director_prefill import build_sequencer_tracks_from_playbook
                seq_tracks = build_sequencer_tracks_from_playbook(pb_dict, project_root=self.project_root) if pb_dict.get("playbook_type") == "open_play" else {}
            except Exception:
                seq_tracks = {}

            with self._lock:
                self.seen_keys.add(goal_key)
                self._key_to_item_id[goal_key] = item_id
                self.inbox[item_id] = {
                    "item_id": item_id,
                    "goal_key": goal_key,
                    "fixture_id": fid,
                    "match_name": match_name,
                    "home_name": home_name,
                    "away_name": away_name,
                    "minute": str(g.get("minute") or ev.get("minute") or ""),
                    "scorer_name": str(g.get("scorer_real") or ev.get("shooter_id") or "Scorer"),
                    "scoring_team_name": scoring_team_name,
                    "scoring_side": scoring_side,
                    "score_before": score_before,
                    "score_after": score_after,
                    "status": "RENDERED" if preview_rel else "READY",
                    "first_seen_ts": round(now_ts + (len(goals) - idx) * 0.01, 3),
                    "updated_ts": now_ts,
                    "ready_ts": now_ts,
                    "ready_reason": "st13_import",
                    "commentary": str(g.get("comment") or ev.get("ticker_text") or ""),
                    "playbook_type": pb_dict.get("playbook_type"),
                    "badge": str(ev.get("play_pattern") or "regular_play"),
                    "label": f"{g.get('minute', '')} · {score_after} · {g.get('scorer_real', '')}",
                    "video_url": preview_rel,
                    "last_silent_preview": True if preview_rel else None,
                    "render_error": None,
                    "needs_approval": len(_pf_blocking) > 0,
                    "approval_reason": ", ".join(sorted({f.code for f in _pf_blocking})),
                    "preflight_brief": _pf_rep.format_brief(),
                    "preflight_findings": [f.__dict__ for f in _pf_rep.findings],
                    "error_count": _pf_rep.error_count,
                    "warn_count": _pf_rep.warn_count,
                    "dismissed": False,
                    "hydration": {
                        "fixture_id": fid,
                        "index": idx,
                        "label": f"{g.get('minute', '')} · {score_after} · {g.get('scorer_real', '')}",
                        "home_team": ht,
                        "away_team": at,
                        "attacking_team": atk,
                        "defending_team": def_t,
                        "scoring_side": scoring_side,
                        "event_payload": clean_ev,
                        "playbook": pb_dict,
                        "playbook_type": pb_dict.get("playbook_type"),
                        "sequencer_tracks": seq_tracks,
                        "player_display_overrides": pb_dict.get("player_display_overrides") or player_overrides,
                        "ingest_warnings": pb_dict.get("ingest_warnings") or [],
                        "fixture_ssot": fx_ctx,
                        "commentary": str(g.get("comment") or ""),
                        "pre_events": [],
                        "context_hint": f"ST 13 · {match_name} ({g.get('minute', '')}) · {ev.get('body_part', '')} / {ev.get('shot_modifier', 'solo')}",
                        "director_overrides": None,
                    },
                }

            if is_goal_01 and apply_goal01_volley_preset:
                self.apply_inbox_item_overrides(
                    item_id,
                    DirectorOverrideRequest(
                        scene_origin="long_freekick_layoff",
                        assist_type="header_layoff",
                        assist_side="left",
                        passer_id="katic",
                        finish_type="volley",
                        target_grid="top_center",
                        commentary_note="Langer Freistoß von der Mittellinie, Katic legt per Kopf ab und Karaman nimmt ihn volley!",
                        commentary_energy="standard",
                    ),
                )
            imported_ids.append(item_id)

        with self._lock:
            self._save_state()

        return {"ok": True, "imported": len(imported_ids), "imported_count": len(imported_ids), "item_ids": imported_ids, "state_file": str(self.state_file)}

    def get_status_payload(self, include_dismissed: bool = False) -> Dict[str, Any]:
        with self._lock:
            self._reload_if_changed()
            items_summary: List[Dict[str, Any]] = []
            for item in self.inbox.values():
                if not include_dismissed and item.get("dismissed"):
                    continue
                hyd = item.get("hydration") or {}
                fx_ssot = hyd.get("fixture_ssot") or {}
                atk_side = str(item.get("scoring_side") or hyd.get("scoring_side") or "home").lower()
                event_payload = hyd.get("event_payload") or {}
                atk_club = str(
                    fx_ssot.get("away_club" if atk_side == "away" else "home_club")
                    or event_payload.get("attacking_team")
                    or ""
                ).strip().lower()
                if not atk_club:
                    team_name = str(item.get("scoring_team_name") or "")
                    atk_club = resolve_team_sprite_club(team_name, project_root=self.project_root) if team_name else ""
                raw_lineup = (
                    hyd.get("attacking_lineup")
                    or event_payload.get("attacking_lineup")
                    or fx_ssot.get("away_lineup" if atk_side == "away" else "home_lineup")
                    or []
                )
                atk_lineup = _build_attacking_lineup(
                    atk_club,
                    raw_lineup,
                    hyd.get("player_display_overrides") or event_payload.get("player_display_overrides"),
                    self.project_root,
                )
                def_side = "home" if atk_side == "away" else "away"
                def_club = str(
                    fx_ssot.get("home_club" if def_side == "home" else "away_club")
                    or event_payload.get("defending_team")
                    or hyd.get("defending_team")
                    or ""
                ).strip().lower()
                if not def_club:
                    opp_name = str(item.get("home_name" if def_side == "home" else "away_name") or "")
                    def_club = resolve_team_sprite_club(opp_name, project_root=self.project_root) if opp_name else ""
                raw_def_lineup = (
                    hyd.get("defending_lineup")
                    or event_payload.get("defending_lineup")
                    or fx_ssot.get("home_lineup" if def_side == "home" else "away_lineup")
                    or []
                )
                atk_ids = {p["player_id"] for p in atk_lineup if p.get("player_id")}
                def_lineup = _build_defending_lineup(
                    def_club,
                    raw_def_lineup,
                    hyd.get("player_display_overrides") or event_payload.get("player_display_overrides"),
                    self.project_root,
                    exclude_ids=atk_ids if (def_club and def_club != atk_club) else None,
                )
                resolved_defaults = _build_resolved_defaults(
                    hyd, atk_club, def_club, atk_lineup, def_lineup, self.project_root
                )
                pb_for_ui = hyd.get("playbook") if isinstance(hyd.get("playbook"), dict) else {}
                pb_meta_ui = pb_for_ui.get("meta") if isinstance(pb_for_ui.get("meta"), dict) else {}
                ht_ui = pb_for_ui.get("home_team") or hyd.get("home_team") or ""
                at_ui = pb_for_ui.get("away_team") or hyd.get("away_team") or ""
                hk_ui = pb_for_ui.get("home_kit") or event_payload.get("home_kit") or "?"
                ak_ui = pb_for_ui.get("away_kit") or event_payload.get("away_kit") or "?"
                match_kit_str = f"{ht_ui}/{hk_ui} vs {at_ui}/{ak_ui}" if (ht_ui and at_ui) else ""
                raw_comment_ui = str(
                    pb_meta_ui.get("raw_comment") or item.get("commentary") or hyd.get("commentary") or ""
                ).strip()

                items_summary.append({
                    "item_id": item["item_id"],
                    "goal_key": item["goal_key"],
                    "fixture_id": item["fixture_id"],
                    "match_name": item["match_name"],
                    "home_name": item["home_name"],
                    "away_name": item["away_name"],
                    "minute": item["minute"],
                    "scorer_name": item["scorer_name"],
                    "scoring_team_name": item["scoring_team_name"],
                    "scoring_side": item["scoring_side"],
                    "score_before": item.get("score_before") or "",
                    "score_after": item.get("score_after") or "",
                    "status": item["status"],
                    "first_seen_ts": item["first_seen_ts"],
                    "updated_ts": item["updated_ts"],
                    "ready_ts": item.get("ready_ts"),
                    "ready_reason": item.get("ready_reason"),
                    "commentary": item.get("commentary") or hyd.get("commentary") or "",
                    "raw_comment": raw_comment_ui,
                    "pre_events": hyd.get("pre_events") or [],
                    "context_hint": hyd.get("context_hint") or "",
                    "ingest_warnings": hyd.get("ingest_warnings") or [],
                    "director_overrides": hyd.get("director_overrides"),
                    "attacking_lineup": atk_lineup,
                    "defending_lineup": def_lineup,
                    "resolved_defaults": resolved_defaults,
                    "last_silent_preview": item.get("last_silent_preview"),
                    "playbook_type": item.get("playbook_type") or pb_for_ui.get("playbook_type"),
                    "finish_type": pb_for_ui.get("raw_finish_type") or event_payload.get("finish_type"),
                    "match_kit": match_kit_str,
                    "badge": item.get("badge"),
                    "label": item.get("label") or "",
                    "has_hydration": bool(item.get("hydration")),
                    "video_url": item.get("video_url"),
                    "render_error": item.get("render_error"),
                    "needs_approval": bool(item.get("needs_approval", False)),
                    "approval_reason": str(item.get("approval_reason") or ""),
                    "preflight_brief": str(item.get("preflight_brief") or ""),
                    "error_count": int(item.get("error_count") or 0),
                    "warn_count": int(item.get("warn_count") or 0),
                    "speculative_state": item.get("speculative_state"),
                    "compositor_status": item.get("compositor_status"),
                    "missing_assets": list(item.get("missing_assets") or []),
                    "provenance": pb_meta_ui.get("provenance") if isinstance(pb_meta_ui.get("provenance"), dict) else {},
                    "dismissed": bool(item.get("dismissed", False)),
                })

            # Neueste oben sortieren
            items_summary.sort(
                key=lambda x: (float(x.get("first_seen_ts") or 0.0), str(x.get("item_id") or "")),
                reverse=True,
            )

            return {
                "running": self.running,
                "simulating": self.simulating,
                "mode": self.config.mode,
                "poll_interval_sec": self.config.poll_interval_sec,
                "commentary_wait_sec": self.config.commentary_wait_sec,
                "team_filter": self.config.team_filter,
                "league_ids": list(self.config.league_ids),
                "view": self.config.view,
                "last_poll_ts": self.last_poll_ts,
                "poll_count": self.poll_count,
                "last_error": self.last_error,
                "live_fixtures": list(self.live_fixtures),
                "inbox": items_summary,
                "seen_count": len(self.seen_keys),
            }


class LiveMatchdaySimulator:
    """
    100 % offline laufender Spieltags-Simulator auf Basis von `scratch/sportmonks_sample_fixture.json`
    (`fixture_id=19735100`, Werder Bremen 3:3 Borussia Mönchengladbach).

    Simuliert realistische Live-Übergänge:
      - Tick 0: 0:0 (Anpfiff, 12')
      - Tick 1: 27' Kevin Diks (Elfmeter) OHNE Kommentar -> `DETECTED` (Warte auf Kommentar)
      - Tick 2: 27'-Kommentar trifft ein -> `READY` (hydriert inkl. `Borussia Mönchengladbach`)
      - Tick 3: Simuliertes 41'-VAR-Phantom-Tor (`DETECTED`) + 46' Franck Honorat (ohne Kommentar)
      - Tick 4: 41'-Tor verschwindet (VAR -> `CANCELLED_VAR`!) + 46' & 78' Honorat Kommentare -> `READY`
      - Tick 5: 90+2' Niclas Füllkrug (`3:3`) inkl. Kommentar -> `READY`
    """

    def __init__(
        self,
        project_root: Optional[Path | str] = None,
        sample_path: Optional[Path | str] = None,
    ) -> None:
        self.project_root = _resolve_project_root(project_root)
        self.sample_path = Path(sample_path) if sample_path else _sample_fixture_path(self.project_root)

    def _load_base_fixture(self) -> Dict[str, Any]:
        if not self.sample_path.is_file():
            raise FileNotFoundError(f"Offline-Simulator-Sample fehlt: {self.sample_path}")
        raw = json.loads(self.sample_path.read_text(encoding="utf-8"))
        return _unwrap_fixture(raw)

    def build_simulation_snapshots(self) -> List[Dict[str, Any]]:
        base_fx = self._load_base_fixture()
        all_events = list(base_fx.get("events") or [])
        all_comments = list(base_fx.get("comments") or [])
        goals = _extract_goal_events_from_fixture(base_fx)

        def _make_snap(
            cur_min: str,
            h_score: int,
            a_score: int,
            included_goals: List[Dict[str, Any]],
            max_comment_minute: int,
            extra_events: Optional[List[Dict[str, Any]]] = None,
        ) -> Dict[str, Any]:
            snap = {
                "id": base_fx.get("id", 19735100),
                "league_id": base_fx.get("league_id", 82),
                "name": base_fx.get("name", "Werder Bremen vs Borussia Mönchengladbach"),
                "current_minute": cur_min,
                "participants": copy.deepcopy(base_fx.get("participants") or []),
                "lineups": copy.deepcopy(base_fx.get("lineups") or []),
                "formations": copy.deepcopy(base_fx.get("formations") or []),
                "scores": [
                    {"description": "CURRENT", "score": {"participant": "home", "goals": h_score}},
                    {"description": "CURRENT", "score": {"participant": "away", "goals": a_score}},
                ],
                "events": copy.deepcopy(included_goals) + copy.deepcopy(extra_events or []),
                "comments": [
                    copy.deepcopy(c)
                    for c in all_comments
                    if int(c.get("minute") or 0) <= max_comment_minute
                ],
            }
            return snap

        # Identifiziere die echten Tore aus 19735100
        g_27 = next((g for g in goals if int(g.get("minute") or 0) == 27), goals[0] if goals else None)
        g_38 = next((g for g in goals if int(g.get("minute") or 0) == 38), None)
        g_46 = next((g for g in goals if int(g.get("minute") or 0) == 46), None)
        g_78 = next((g for g in goals if int(g.get("minute") or 0) == 78), None)
        g_85 = next((g for g in goals if int(g.get("minute") or 0) == 85), None)
        g_92 = next((g for g in goals if int(g.get("minute") or 0) >= 90), goals[-1] if goals else None)

        home_p, _ = _extract_participants_map(base_fx)
        var_phantom = {
            "id": 999999041,
            "type_id": 14,
            "type": {"code": "goal", "developer_name": "GOAL"},
            "participant_id": home_p.get("id"),
            "player_id": 999999,
            "player_name": "VAR Check (Abseits)",
            "minute": 41,
            "extra_minute": None,
            "result": "2-1",
            "sort_order": 99,
        }

        snapshots: List[Dict[str, Any]] = []
        # Tick 0: 0:0, noch keine Tore
        snapshots.append(_make_snap("12'", 0, 0, [], max_comment_minute=12))

        # Tick 1: 27' Diks Elfer erscheint ZUERST ohne Kommentar (Kommentare nur bis 25') -> DETECTED!
        if g_27:
            snapshots.append(_make_snap("27'", 0, 1, [g_27], max_comment_minute=25))
            # Tick 2: 27'-Kommentar trifft nach -> READY!
            snapshots.append(_make_snap("28'", 0, 1, [g_27], max_comment_minute=28))

        # Tick 3: 38' + 41' VAR-Phantom (ohne Kommentar) + 46' Honorat (noch ohne 46'-Kommentar)
        t3_goals = [g for g in (g_27, g_38, g_46) if g is not None]
        snapshots.append(_make_snap("46'", 1, 2, t3_goals, max_comment_minute=40, extra_events=[var_phantom]))

        # Tick 4: 41' VAR-Phantom verschwindet (-> CANCELLED_VAR!), 46' & 78' Honorat Kommentare da -> READY!
        t4_goals = [g for g in (g_27, g_38, g_46, g_78) if g is not None]
        snapshots.append(_make_snap("78'", 1, 3, t4_goals, max_comment_minute=79))

        # Tick 5: 85' Dinkçi + 90+2' Füllkrug 3:3 inkl. aller Kommentare -> READY!
        t5_goals = [g for g in (g_27, g_38, g_46, g_78, g_85, g_92) if g is not None]
        snapshots.append(_make_snap("90+2'", 3, 3, t5_goals, max_comment_minute=120))

        return snapshots
