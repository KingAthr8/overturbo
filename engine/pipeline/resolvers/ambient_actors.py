#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine/pipeline/resolvers/ambient_actors.py

Zentraler Resolver fuer Ambient Squad Patterns (taktische Platz-Belebung).
Fuegt deterministisch, ressourcenschonend und mit harten Sicherheitsregeln
vorgerenderte Hintergrund-Akteure fuer Corner, Freekick, Penalty und Open Play ein.

Schutzregeln (SSOT):
  1. Automatische Kader-Ziehung aus dem ready-Pool (keine Duplikat-IDs zwischen Hero, Mauer und Ambient).
  2. No-Spawn Exclusion Corridor (Mindestabstand >= 2.8m / ~90px zu Ball-Trajektorien und Hero-Wegen).
  3. 8-Kamera-Blickausrichtung via resolve_actor_view_from_vectors(..., use_eight_way=True).
  4. Max. 2 Segmente pro Ambient-Spieler (Phase A: Idle facing ball; Phase B: taktischer Shift / Jubel / Enttaeuschung).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pipeline.core.vector_math import resolve_actor_view_from_vectors
from pipeline.physics.player_physics import get_player_scale
from pipeline.playbook_helpers import CAMERA_OCTANTS, get_octant_distance

_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def load_ambient_patterns_config(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Laedt die SSOT-Musterkonfiguration aus config/playbooks/ambient_patterns.json."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE

    root = project_root or Path(__file__).resolve().parents[3]
    cfg_file = root / "config" / "playbooks" / "ambient_patterns.json"
    if cfg_file.is_file():
        try:
            with open(cfg_file, "r", encoding="utf-8-sig") as f:
                _CONFIG_CACHE = json.load(f)
                return _CONFIG_CACHE
        except Exception:
            pass

    _CONFIG_CACHE = {"safe_distance_corridor_m": 2.8, "safe_distance_corridor_px": 90.0, "patterns": {}}
    return _CONFIG_CACHE


def _get_ready_outfield_players(
    club_id: str,
    preferred_kit: str,
    project_root: Path,
    role: str = "attacker",
    face_mode: Optional[str] = None,
) -> List[Tuple[str, str, str]]:
    """
    Ermittelt verfuegbare Feldspieler fuer Ambient-Slots:
      1. Bevorzugt bereits vorgerenderte Sprites im aktiven Dual-Cache (`actions_stylized` bzw. `actions`).
      2. Nutzt SSOT-Kaderdaten aus `leagues/**/<club_id>/configs/{club.json,players/*.json}` (Prioritaet: core_15),
         damit auf einem frischen Colab-Cache echte Club-Spieler statt Dummy-IDs (`ambient_defender_1`) gespawnt werden.
      3. Nur wenn weder vorgerenderte Sprites noch SSOT-Spieler fuer `club_id` existieren, greift der Legacy-Fallback.
    Gibt (player_id, resolved_club, resolved_kit) zurueck.
    """
    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir

    eff_face = normalize_face_mode(face_mode) if face_mode is not None else normalize_face_mode(None)
    actions_root = resolve_actions_output_dir(project_root, face_mode=eff_face)

    # SSOT club.json lookup (leagues/ first, then config/clubs/)
    club_json: Optional[Path] = None
    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        ssot_clubs = sorted(leagues_dir.glob(f"*/{club_id}/configs/club.json"))
        if ssot_clubs:
            club_json = ssot_clubs[0]
    if club_json is None:
        legacy_club = project_root / "config" / "clubs" / f"{club_id}.json"
        if legacy_club.is_file():
            club_json = legacy_club

    roster_role_order: List[str] = []
    known_gks = {"hein", "bredlow", "schlager", "kolke", "kobel", "neuer", "flekken", "hradecky", "blaswich"}
    if club_json is not None and club_json.is_file():
        try:
            with open(club_json, "r", encoding="utf-8-sig") as f:
                cdata = json.load(f)
                roster = cdata.get("roster") or {}
                squad = cdata.get("squad") or {}
                for gk_key in ("gk",):
                    if squad.get(gk_key):
                        known_gks.add(str(squad[gk_key]).strip().lower())
                    if roster.get(gk_key):
                        known_gks.add(str(roster[gk_key]).strip().lower())
                for g in (roster.get("match_squad_gk") or []) + (roster.get("goalkeepers") or []):
                    if g:
                        known_gks.add(str(g).strip().lower())

                if role == "defender":
                    raw_order = (
                        list(squad.get("defense") or [])
                        + list(roster.get("defenders") or [])
                        + list(squad.get("midfield") or [])
                        + list(roster.get("midfielders") or [])
                        + list(roster.get("field_players") or [])
                    )
                else:
                    raw_order = (
                        list(squad.get("attack") or [])
                        + list(roster.get("attackers") or [])
                        + list(squad.get("midfield") or [])
                        + list(roster.get("midfielders") or [])
                        + list(roster.get("field_players") or [])
                    )
                roster_role_order = list(dict.fromkeys(str(p).strip() for p in raw_order if p))
        except Exception:
            pass

    found_players: Dict[str, Tuple[str, str]] = {}  # player_id -> (resolved_club, resolved_kit)

    def _scan_kit_dir(c_id: str, kit_name: str):
        kdir = actions_root / c_id / kit_name
        if kdir.is_dir():
            for pdir in sorted(kdir.iterdir()):
                if pdir.is_dir() and (pdir / "idle").is_dir():
                    pid = pdir.name
                    if pid.startswith("gk_") or pid.lower() in known_gks:
                        continue
                    if pid not in found_players:
                        found_players[pid] = (c_id, kit_name)

    # 1. Preferred club and kit (already rendered in active Dual-Cache)
    if preferred_kit:
        _scan_kit_dir(club_id, preferred_kit)
    # 2. Away / Home fallbacks for the SAME club
    _scan_kit_dir(club_id, "away")
    _scan_kit_dir(club_id, "home")

    # 3. SSOT configured outfield players for `club_id` (core_15 prioritized first)
    #    Ensures fresh Colab/stylized runs spawn real configured squad players instead of dummy IDs!
    ssot_kit = preferred_kit or "home"
    cached_pids = set(found_players.keys())
    core15_set: set[str] = set()
    if leagues_dir.is_dir():
        ssot_pdirs = sorted(leagues_dir.glob(f"*/{club_id}/configs/players"))
        core15_pids: List[str] = []
        other_pids: List[str] = []
        for pdir in ssot_pdirs:
            for pf in sorted(pdir.glob("*.json")):
                pid = pf.stem
                if pid.startswith("gk_") or pid.lower() in known_gks:
                    continue
                try:
                    pcfg = json.loads(pf.read_text(encoding="utf-8-sig"))
                    prole = str(pcfg.get("role") or pcfg.get("position") or "").strip().lower()
                    if prole in ("gk", "keeper", "goalkeeper", "tw", "torwart"):
                        known_gks.add(pid.lower())
                        continue
                    if str(pcfg.get("render_tier") or "").strip().lower() == "core_15":
                        core15_pids.append(pid)
                        core15_set.add(pid)
                    else:
                        other_pids.append(pid)
                except Exception:
                    other_pids.append(pid)
        for pid in core15_pids + other_pids:
            if pid not in found_players:
                found_players[pid] = (club_id, ssot_kit)

    # 4. Legacy fallback ONLY if club has neither rendered sprites nor SSOT player configs
    if not found_players:
        for fallback_club in ("vfb_stuttgart", "werder_bremen"):
            _scan_kit_dir(fallback_club, "away")
            _scan_kit_dir(fallback_club, "home")

    # Order candidates: cached on disk first, then core_15 SSOT players, then remaining;
    # within each priority tier, honor tactical roster_role_order.
    role_rank = {pid: idx for idx, pid in enumerate(roster_role_order)}
    fallback_rank = len(roster_role_order) + 1000
    ordered_pids = sorted(
        found_players.keys(),
        key=lambda pid: (
            0 if pid in cached_pids else 1,
            0 if pid in core15_set else 1,
            role_rank.get(pid, fallback_rank),
            pid,
        ),
    )
    ordered: List[Tuple[str, str, str]] = [
        (pid, found_players[pid][0], found_players[pid][1])
        for pid in ordered_pids
    ]

    return ordered


def _point_to_segment_distance(
    px: float, py: float,
    x1: float, y1: float,
    x2: float, y2: float
) -> Tuple[float, float, float]:
    """
    Berechnet die kuerzeste Distanz von Punkt P=(px, py) zum Liniensegment (x1, y1)-(x2, y2).
    Gibt (dist, closest_x, closest_y) zurueck.
    """
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return math.hypot(px - x1, py - y1), x1, y1

    u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    cx = x1 + u * dx
    cy = y1 + u * dy
    return math.hypot(px - cx, py - cy), cx, cy


def _extract_corridor_segments(
    timeline: Dict[str, Any],
    pitch: Any,
    max_hero_t: Optional[float] = None
) -> List[Tuple[float, float, float, float]]:
    """
    Sammelt alle 2D-Schuss-, Pass-, Flanken- und Hero-Laufbahnsegmente in Screen-Koordinaten.
    """
    segments: List[Tuple[float, float, float, float]] = []

    # 1. Ball Trajectory Segments from timeline props
    for prop in timeline.get("props", []):
        if prop.get("prop_entity_id") == "ball" or prop.get("prop_id", "").startswith("ball"):
            for mode in prop.get("mode_timeline", []):
                pos_keys = mode.get("anim", {}).get("pos", [])
                if len(pos_keys) >= 2:
                    for i in range(len(pos_keys) - 1):
                        p0 = pos_keys[i]
                        p1 = pos_keys[i + 1]
                        x0, y0 = float(p0.get("x", 0.0)), float(p0.get("y", 0.0))
                        x1, y1 = float(p1.get("x", 0.0)), float(p1.get("y", 0.0))
                        if math.hypot(x1 - x0, y1 - y0) > 1.0:
                            segments.append((x0, y0, x1, y1))

    # 2. Hero Player Run Paths & Silhouettes from timeline entities
    goal_ev_tl = timeline.get("goal_event", {}) or {}
    is_deflected_tl = bool(goal_ev_tl.get("is_deflected") or goal_ev_tl.get("shot_modifier") == "deflected")

    for ent in timeline.get("entities", []):
        if ent.get("is_ambient"):
            continue
        sp_off = ent.get("spawn_offset", {})
        cur_x = float(sp_off.get("x", 0.0))
        cur_y = float(sp_off.get("y", 0.0))
        eid_l = str(ent.get("entity_id", "")).lower()
        is_scorer = any(k in eid_l for k in ("shooter", "striker", "scorer", "fullkrug"))
        is_gk = ("gk" in eid_l) or (str(ent.get("entity_type", "")).lower() == "goalkeeper")

        for act in ent.get("actions", []):
            act_id = str(act.get("action_id", "")).lower()
            t0 = act.get("t_start")
            routes = act.get("routes", [])
            # Scorer celebration & deflection/tackle blocks must always stay in exclusion corridor
            is_block_act = ("slide_tackle" in act_id) or (
                is_deflected_tl
                and not is_gk
                and not is_scorer
                and act_id in ("receive_l", "receive_r", "disappointed")
            )
            skip_for_time = (not is_scorer and not is_block_act and max_hero_t is not None and t0 is not None and float(t0) >= max_hero_t)

            if len(routes) >= 2:
                for i in range(len(routes) - 1):
                    r0 = routes[i]
                    r1 = routes[i + 1]
                    x0 = cur_x + float(r0.get("x", 0.0))
                    y0 = cur_y + float(r0.get("y", 0.0))
                    x1 = cur_x + float(r1.get("x", 0.0))
                    y1 = cur_y + float(r1.get("y", 0.0))
                    if not skip_for_time and math.hypot(x1 - x0, y1 - y0) > 3.0:
                        segments.append((x0, y0, x1, y1))

                end_x = cur_x + float(routes[-1].get("x", 0.0))
                end_y = cur_y + float(routes[-1].get("y", 0.0))
            else:
                end_x, end_y = cur_x, cur_y

            # Volle Silhouetten-Exklusion fuer Grätschen (slide_tackle ~170px horizontal)
            # und Deflection-Verteidiger (body_block / receive_l/r ~135px horizontal)
            # (einzelnes horizontales Segment ohne Kreuz-Sattelpunkt!)
            if "slide_tackle" in act_id:
                segments.append((end_x - 170.0, end_y, end_x + 170.0, end_y))
            elif is_deflected_tl and not is_gk and not is_scorer and act_id in ("receive_l", "receive_r"):
                segments.append((end_x - 135.0, end_y, end_x + 135.0, end_y))

            cur_x, cur_y = end_x, end_y

    return segments


def _enforce_corridor_exclusion(
    sx: float, sy: float,
    segments: List[Tuple[float, float, float, float]],
    min_dist_px: float = 90.0,
    max_iters: int = 10,
    min_sy: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Prueft den Mindestabstand zu allen Schuss- und Laufbahnkorridoren.
    Liegt der Punkt innerhalb eines Korridors, wird er orthogonal herausverschoben,
    bis zu JEDEM Segment ein sicherer Abstand von mindestens min_dist_px eingehalten wird.
    """
    cur_x, cur_y = sx, sy
    safe_target_dist = min_dist_px + 12.0  # z.B. 102px Puffer

    for _ in range(max_iters):
        worst_dist = 999999.0
        worst_seg: Optional[Tuple[float, float, float, float, float, float]] = None

        for x1, y1, x2, y2 in segments:
            dist, cx, cy = _point_to_segment_distance(cur_x, cur_y, x1, y1, x2, y2)
            if dist < worst_dist:
                worst_dist = dist
                worst_seg = (x1, y1, x2, y2, cx, cy)

        if worst_dist >= min_dist_px or worst_seg is None:
            break

        x1, y1, x2, y2, cx, cy = worst_seg
        seg_dx = x2 - x1
        seg_dy = y2 - y1
        seg_len = math.hypot(seg_dx, seg_dy)

        if seg_len < 1e-4:
            nx, ny = 0.0, 1.0
        else:
            nx = -seg_dy / seg_len
            ny = seg_dx / seg_len

        vx = cur_x - cx
        vy = cur_y - cy
        dot = vx * nx + vy * ny

        if dot < 0:
            nx = -nx
            ny = -ny
        elif dot == 0.0:
            if ny > 0:
                nx = -nx
                ny = -ny

        # Boundary guard: niemals hinter die Torlinie / in die Tribuene schieben
        if min_sy is not None and (cy + ny * safe_target_dist < min_sy):
            nx, ny = -nx, -ny

        cur_x = cx + nx * safe_target_dist
        cur_y = cy + ny * safe_target_dist
        if min_sy is not None and cur_y < min_sy:
            cur_y = min_sy

    return cur_x, cur_y



# ── Verhaltens-Bausteine (Behaviour Track) ──────────────────────────────────

_RUN_TO_IDLE_DUR = round(8.0 / 30.0, 3)  # 8 Frames @ 30fps (bind_run_to_idle)
_RUN_TO_IDLE_DECEL_M = 0.6    # Auslauf-Strecke waehrend run_to_idle (verhindert Rutschen/Moonwalk)
_BRIDGE_DUR = round(8.0 / 30.0, 3)


def _hash_jitter(seed: str, lo: float, hi: float) -> float:
    """Deterministischer Pseudo-Zufall (stabil ueber Laeufe & Golden Master)."""
    h = 2166136261
    for ch in seed:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return lo + (hi - lo) * ((h % 10007) / 10006.0)


def _min_corridor_dist(sx: float, sy: float, segments: List[Tuple[float, float, float, float]]) -> float:
    if not segments:
        return 1e9
    return min(_point_to_segment_distance(sx, sy, *s)[0] for s in segments)


def _entity_pos_at(ent: Dict[str, Any], t_query: float) -> Tuple[float, float]:
    """Screen-Position einer Entity zum Zeitpunkt t (Routes sind relativ pro Action & kumulativ)."""
    sp = ent.get("spawn_offset", {}) or {}
    cx, cy = float(sp.get("x", 0.0)), float(sp.get("y", 0.0))
    t_cur = 0.0
    for act in ent.get("actions", []) or []:
        dur = float(act.get("duration_sec") or 0.0)
        t0 = float(act["t_start"]) if act.get("t_start") is not None else t_cur
        routes = act.get("routes") or []
        end_x = float(routes[-1].get("x", 0.0)) if routes else 0.0
        end_y = float(routes[-1].get("y", 0.0)) if routes else 0.0
        if t_query < t0 + dur:
            local_t = max(0.0, t_query - t0)
            px, py = 0.0, 0.0
            for i in range(len(routes) - 1):
                r0, r1 = routes[i], routes[i + 1]
                ta, tb = float(r0.get("t", 0.0)), float(r1.get("t", 0.0))
                if local_t <= tb or i == len(routes) - 2:
                    u = 0.0 if tb - ta < 1e-6 else max(0.0, min(1.0, (local_t - ta) / (tb - ta)))
                    px = float(r0.get("x", 0.0)) + u * (float(r1.get("x", 0.0)) - float(r0.get("x", 0.0)))
                    py = float(r0.get("y", 0.0)) + u * (float(r1.get("y", 0.0)) - float(r0.get("y", 0.0)))
                    break
            return cx + px, cy + py
        cx += end_x
        cy += end_y
        t_cur = t0 + dur
    return cx, cy


class _BehaviourTrack:
    """
    Baut eine lueckenlose, physikalisch plausible Action-Kette fuer einen Ambient-Spieler.
    - Laeufe enden IMMER mit run_to_idle (Auslauf) statt abruptem Stopp -> kein Moonwalk/Rutschen.
    - Laufrichtung & Kamera-View stammen aus demselben logischen Vektor -> kein Rueckwaertslaufen.
    - Jubel (raise_arms ab Frame 32 im Stand bzw. direkt aus dem Lauf) -> kein kollektives
      'Anlauf-Zucken' durch bind_idle_to_run-Bridges.
    """

    def __init__(
        self,
        pitch: Any,
        view_id: str,
        spawn_s: Tuple[float, float],
        spawn_l: Tuple[float, float],
        idle_view: str,
        idle_action: str = "idle",
        run_action: str = "fast_run",
    ):
        self.pitch = pitch
        self.view_id = view_id
        self.spawn_s = spawn_s
        self.pos_l = spawn_l
        self.off = (0.0, 0.0)
        self.t = 0.0
        self.view = idle_view
        self.idle_action = idle_action
        self.run_action = run_action
        self.running = False
        self._prev_l = spawn_l
        self.actions: List[Dict[str, Any]] = []

    def _append(
        self,
        action_id: str,
        dur: float,
        view: str,
        dx: float = 0.0,
        dy: float = 0.0,
        loop: bool = False,
        start_frame: Optional[int] = None,
    ) -> None:
        dur = round(max(0.05, dur), 3)
        act: Dict[str, Any] = {
            "action_id": action_id,
            "duration_sec": dur,
            "view": view,
            "t_start": round(self.t, 3),
            "loop_allowed": loop,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": dur, "x": round(dx, 2), "y": round(dy, 2)},
            ],
        }
        if start_frame is not None:
            act["start_frame"] = int(start_frame)
        self.actions.append(act)
        self.t = round(self.t + dur, 3)
        self.off = (self.off[0] + dx, self.off[1] + dy)

    def _screen_delta_to(self, target_l: Tuple[float, float]) -> Tuple[float, float]:
        tx, ty = self.pitch.logical_to_screen(target_l[0], target_l[1])
        return (tx - (self.spawn_s[0] + self.off[0]), ty - (self.spawn_s[1] + self.off[1]))

    def _view_towards(self, target_l: Tuple[float, float], fallback: str) -> str:
        return resolve_actor_view_from_vectors(
            pos_start=self.pos_l, pos_end=target_l, camera_view=self.view_id,
            coord_system="logical", fallback_view=fallback, use_eight_way=True,
        )

    def look_at(self, target_l: Tuple[float, float]) -> None:
        if not self.running:
            self.view = resolve_actor_view_from_vectors(
                pos_start=self.pos_l, pos_end=self.pos_l, camera_view=self.view_id,
                look_at_pos=target_l, coord_system="logical", fallback_view=self.view, use_eight_way=True,
            )

    def stop(self) -> None:
        """Natuerlicher Auslauf aus dem Sprint (run_to_idle) in Laufrichtung."""
        if not self.running:
            return
        last = self.actions[-1]
        vx = float(last["routes"][-1]["x"])
        vy = float(last["routes"][-1]["y"])
        n = math.hypot(vx, vy)
        dx = dy = 0.0
        if n > 1e-3:
            # Auslauf-Distanz in Screen-Pixeln anhand der logischen Laufrichtung skalieren
            dlx = self.pos_l[0] - self._prev_l[0]
            dly = self.pos_l[1] - self._prev_l[1]
            dn = math.hypot(dlx, dly)
            if dn > 1e-3:
                tgt = (self.pos_l[0] + dlx / dn * _RUN_TO_IDLE_DECEL_M, self.pos_l[1] + dly / dn * _RUN_TO_IDLE_DECEL_M)
                dx, dy = self._screen_delta_to(tgt)
                self.pos_l = tgt
        self._append("bind_run_to_idle", _RUN_TO_IDLE_DUR, self.view, dx, dy)
        self.running = False

    def hold_until(
        self,
        t_end: float,
        look_target: Optional[Tuple[float, float]] = None,
        action_override: Optional[str] = None,
    ) -> None:
        if self.running:
            self.stop()
        if look_target is not None:
            self.look_at(look_target)
        hold_act = action_override or self.idle_action
        rem = t_end - self.t
        if rem > 0.04:
            if (
                self.actions
                and self.actions[-1].get("action_id") == hold_act
                and self.actions[-1].get("view") == self.view
                and abs(float((self.actions[-1].get("routes") or [{}])[-1].get("x", 0.0))) < 1e-3
                and abs(float((self.actions[-1].get("routes") or [{}])[-1].get("y", 0.0))) < 1e-3
            ):
                last = self.actions[-1]
                new_dur = round(float(last["duration_sec"]) + rem, 3)
                last["duration_sec"] = new_dur
                last["routes"] = [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": new_dur, "x": 0.0, "y": 0.0},
                ]
                self.t = round(float(last.get("t_start", 0.0)) + new_dur, 3)
            else:
                self._append(hold_act, rem, self.view, loop=True)

    def run_to(
        self,
        t_start: float,
        target_l: Tuple[float, float],
        speed_mps: float,
        t_latest_end: Optional[float] = None,
        run_action_override: Optional[str] = None,
    ) -> None:
        """Sprint oder Jog zum Ziel; die letzte Strecke wird vom Auslauf (run_to_idle) abgedeckt."""
        # Mindest-Idle vor dem Lauf, damit die Hub-Bridge (bind_idle_to_run) sauber herausgeschnitten werden kann
        if self.running:
            self.stop()
        t_start = max(t_start, self.t + _BRIDGE_DUR + 0.2)
        self.hold_until(t_start)
        dl = math.hypot(target_l[0] - self.pos_l[0], target_l[1] - self.pos_l[1])
        if dl < 0.8:
            return
        run_l = max(0.3, dl - _RUN_TO_IDLE_DECEL_M)
        ux, uy = (target_l[0] - self.pos_l[0]) / dl, (target_l[1] - self.pos_l[1]) / dl
        dur = run_l / max(1.0, speed_mps)
        if t_latest_end is not None and self.t + dur > t_latest_end:
            dur = max(0.35, t_latest_end - self.t)
            run_l = min(run_l, dur * speed_mps)
        run_end_l = (self.pos_l[0] + ux * run_l, self.pos_l[1] + uy * run_l)
        self.view = self._view_towards(run_end_l, self.view)
        dx, dy = self._screen_delta_to(run_end_l)
        self._prev_l = self.pos_l
        self.pos_l = run_end_l
        eff_run_act = run_action_override or self.run_action
        self._append(eff_run_act, dur, self.view, dx, dy, loop=True)
        self.running = True

    def finish(self, action_id: str, t_start: float, total: float, look_target: Optional[Tuple[float, float]] = None) -> None:
        """Abschluss-Reaktion (raise_arms ab frame_start=32 direkt aus dem Stand, disappointed/idle)."""
        if self.running:
            self.stop()
        self.hold_until(t_start)
        if look_target is not None:
            self.look_at(look_target)
        if total - self.t > 0.05:
            if action_id == "raise_arms":
                self._append("raise_arms", total - self.t, self.view, loop=False)
            elif action_id == "celebrate":
                # Deduplicated alias: celebrate.json is byte-identical to raise_arms (archived to save 720F/player).
                self._append("raise_arms", total - self.t, self.view, loop=True)
            elif action_id == "idle":
                self.hold_until(total, look_target)
            else:
                self._append(action_id, total - self.t, self.view, loop=False)


def _is_stationary_idle_action(act: Dict[str, Any]) -> bool:
    if str(act.get("action_id") or "") != "idle":
        return False
    rts = act.get("routes") or []
    dx = float(rts[-1].get("x", 0.0)) if rts else 0.0
    dy = float(rts[-1].get("y", 0.0)) if rts else 0.0
    return math.hypot(dx, dy) < 2.0


def _shortest_octant_intermediates(v_from: str, v_to: str) -> List[str]:
    """Returns intermediate CAMERA_OCTANTS strictly between v_from and v_to along the shortest arc."""
    i_a = CAMERA_OCTANTS.index(v_from)
    i_b = CAMERA_OCTANTS.index(v_to)
    cw = (i_b - i_a) % 8
    ccw = (i_a - i_b) % 8
    if cw <= ccw:
        return [CAMERA_OCTANTS[(i_a + k) % 8] for k in range(1, cw)]
    return [CAMERA_OCTANTS[(i_a - k) % 8] for k in range(1, ccw)]


def _step_one_octant(v_from: str, v_to: str) -> str:
    """Steps 1 octant (45 deg) from v_from toward v_to along the shortest arc."""
    i_a = CAMERA_OCTANTS.index(v_from)
    i_b = CAMERA_OCTANTS.index(v_to)
    cw = (i_b - i_a) % 8
    ccw = (i_a - i_b) % 8
    if cw == 0:
        return v_from
    return CAMERA_OCTANTS[(i_a + 1) % 8] if cw <= ccw else CAMERA_OCTANTS[(i_a - 1) % 8]


def _smooth_ambient_action_views(
    actions: List[Dict[str, Any]],
    *,
    allow_split: bool = True,
) -> List[Dict[str, Any]]:
    """
    Eliminates >=90 deg view snaps in ambient player action chains without changing
    total duration or non-idle movement vectors:
      1. Initial stationary `idle` before a run/jog/jockey aligns to the movement view
         (so carved `bind_idle_to_run` bridges also match the run direction).
      2. Intermediate stationary `idle`s bridge smoothly via a single <=45 deg midpoint
         view when possible, or split their tail into 45 deg turning `idle` steps.
      3. Remaining >=90 deg jumps (e.g. non-splittable boundaries) clamp the target
         view to 1 octant (45 deg) from the preceding view.
    """
    if len(actions) < 2:
        return actions

    work = [dict(a) for a in actions]

    # Pass 1: align short reaction/lead-in idle (<=0.50s) before immediate locomotion;
    # longer waiting idles (e.g. corner setup facing the flag) keep their initial view and
    # are smoothly bridged in Pass 2 without introducing >=90 deg VIEW_SNAPs.
    if (
        _is_stationary_idle_action(work[0])
        and float(work[0].get("duration_sec", 0.0) or 0.0) <= 0.50
        and str(work[1].get("action_id") or "") in ("fast_run", "jog", "jockey_defend", "run")
    ):
        v0 = str(work[0].get("view") or "")
        v1 = str(work[1].get("view") or "")
        if v0 in CAMERA_OCTANTS and v1 in CAMERA_OCTANTS and get_octant_distance(v0, v1) >= 2:
            work[0]["view"] = v1

    # Pass 2: forward sweep ensuring every adjacent pair has octant distance <= 1
    out: List[Dict[str, Any]] = [work[0]]
    for nxt_raw in work[1:]:
        nxt = dict(nxt_raw)
        prev = out[-1]
        v_prev = str(prev.get("view") or "")
        v_nxt = str(nxt.get("view") or "")
        if v_prev in CAMERA_OCTANTS and v_nxt in CAMERA_OCTANTS and get_octant_distance(v_prev, v_nxt) >= 2:
            bridged = False
            if _is_stationary_idle_action(prev) and len(out) >= 2:
                v_pp = str(out[-2].get("view") or "")
                if v_pp in CAMERA_OCTANTS:
                    if get_octant_distance(v_pp, v_nxt) <= 1:
                        prev["view"] = v_pp
                        bridged = True
                    else:
                        for cand in CAMERA_OCTANTS:
                            if get_octant_distance(v_pp, cand) <= 1 and get_octant_distance(cand, v_nxt) <= 1:
                                prev["view"] = cand
                                bridged = True
                                break
            if not bridged and allow_split and _is_stationary_idle_action(prev):
                mids = _shortest_octant_intermediates(v_prev, v_nxt)
                dur_prev = float(prev.get("duration_sec", 0.0))
                t0_prev = float(prev.get("t_start", 0.0))
                n_parts = len(mids) + 1
                if mids and dur_prev >= n_parts * 0.14:
                    step_dur = round(min(0.22, dur_prev / n_parts), 3)
                    keep_dur = round(dur_prev - len(mids) * step_dur, 3)
                    if keep_dur >= 0.10:
                        prev["duration_sec"] = keep_dur
                        prev["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": keep_dur, "x": 0.0, "y": 0.0}]
                        t_cur = round(t0_prev + keep_dur, 3)
                        for mid_i, v_mid in enumerate(mids):
                            seg_d = round(t0_prev + dur_prev - t_cur, 3) if mid_i == len(mids) - 1 else step_dur
                            out.append({
                                "action_id": "idle",
                                "duration_sec": seg_d,
                                "view": v_mid,
                                "t_start": t_cur,
                                "loop_allowed": True,
                                "is_view_bridge": True,
                                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": seg_d, "x": 0.0, "y": 0.0}],
                            })
                            t_cur = round(t_cur + seg_d, 3)
                        bridged = True
            if not bridged:
                nxt["view"] = _step_one_octant(v_prev, v_nxt)
        out.append(nxt)

    # Pass 3: coalesce adjacent stationary `idle` blocks that share the exact same view
    merged: List[Dict[str, Any]] = []
    for act in out:
        if (
            merged
            and _is_stationary_idle_action(merged[-1])
            and _is_stationary_idle_action(act)
            and str(merged[-1].get("view") or "") == str(act.get("view") or "")
            and not merged[-1].get("freeze")
            and not act.get("freeze")
            and merged[-1].get("start_frame") == act.get("start_frame")
        ):
            new_dur = round(
                float(merged[-1].get("duration_sec", 0.0) or 0.0)
                + float(act.get("duration_sec", 0.0) or 0.0),
                3,
            )
            merged[-1]["duration_sec"] = new_dur
            merged[-1]["routes"] = [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": new_dur, "x": 0.0, "y": 0.0},
            ]
        else:
            merged.append(act)

    return merged


def _lateral_safe_spot(
    pitch: Any,
    lx: float,
    ly: float,
    segments: List[Tuple[float, float, float, float]],
    min_px: float,
    occupied: List[Tuple[float, float]],
    prefer_sign: float,
    min_occ_px: float = 56.0,
    min_final_px: float = 42.0,
    world_occupied: Optional[List[Tuple[float, float]]] = None,
    min_world_m: float = 2.0,
) -> Tuple[float, float, float]:
    """Sucht auf GLEICHER Tiefe (lx = Abseitslinie) die naechste seitliche Position ausserhalb aller Korridore."""
    def _fits(sx: float, sy: float, cand_ly: float, corr_px: float, occ_px: float, check_world: bool) -> bool:
        if not (40.0 <= sx <= 2520.0):
            return False
        if corr_px > 0.0 and _min_corridor_dist(sx, sy, segments) < corr_px:
            return False
        if occ_px > 0.0 and any(math.hypot(sx - ox, sy - oy) < occ_px for ox, oy in occupied):
            return False
        if check_world and world_occupied and any(math.hypot(lx - wx, cand_ly - wy) < min_world_m for wx, wy in world_occupied):
            return False
        return True

    passes = (
        (min_px, max(min_occ_px, min_final_px), True),
        (min(min_px, 55.0), max(min_final_px, 46.0), True),
        (0.0, min_final_px, False),
    )
    for corr_px, occ_px, check_w in passes:
        for k in range(0, 34):
            signs = (1.0,) if k == 0 else (prefer_sign, -prefer_sign)
            for sgn in signs:
                cand_ly = round(ly + sgn * k * 0.9, 2)
                if abs(cand_ly) > 30.0:
                    continue
                sx, sy = pitch.logical_to_screen(lx, cand_ly)
                if _fits(sx, sy, cand_ly, corr_px, occ_px, check_w):
                    return sx, sy, cand_ly
    sx, sy = pitch.logical_to_screen(lx, ly)
    return sx, sy, ly


def inject_ambient_actors(
    timeline: Dict[str, Any],
    playbook: Any,
    pitch: Any,
    bg_ctx: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Zentraler Resolver-Einstiegspunkt:
    Injiziert deterministisch taktische Hintergrund-Akteure gemaess SSOT-Konfiguration.

    Verhaltensmodell (v2, 'weniger ist mehr'):
      * Vor dem Schuss: ruhige taktische Grundordnung, Blick auf den Ball.
      * FK-Flanke: Verteidiger halten die Abseitslinie auf Hoehe des Strikers; ein Teil der
        Kette (inkl. Manndecker des Strikers) laeuft mit dem Flankenball Richtung eigenes Tor zurueck.
        Genau ein Angreifer (cross_runner) startet in den Strafraum.
      * Nach dem Tor: zeitlich gestaffelte Reaktionen aus dem Stand. Angreifer jubeln ohne
        kollektives Anlauf-Zucken (raise_arms ab Frame 32); Verteidiger zeigen Enttaeuschung.
    """
    ambient_setting = getattr(playbook, "ambient_crowd", "off")
    if ambient_setting == "off" or str(ambient_setting).lower() in ("off", "none", "false", ""):
        return timeline

    # ── STATSBOMB 360 FREEZE-FRAME PLAYMOBIL RESOLVER ─────────────────────────
    # Falls der Feed echte 360-Spielerkoordinaten (freeze_frame) mitliefert,
    # nutzen wir vorrangig den datengetriebenen Playmobil-Resolver statt künstlicher Slots!
    has_freeze_frame = bool(
        getattr(playbook, "freeze_frame", None)
        or getattr(playbook, "freeze_frame_t0", None)
        or getattr(playbook, "freeze_frame_t1", None)
        or getattr(playbook, "freeze_frames", None)
        or (isinstance(playbook, dict) and (
            playbook.get("freeze_frame")
            or playbook.get("freeze_frame_t0")
            or playbook.get("freeze_frame_t1")
            or playbook.get("freeze_frames")
        ))
    )
    if has_freeze_frame:
        try:
            from pipeline.resolvers.freeze_frame_resolver import resolve_freeze_frame_ambient_actors
            res = resolve_freeze_frame_ambient_actors(timeline, playbook, pitch, bg_ctx)
            if res is not None:
                return res
        except Exception:
            # Bei Fehler sauberer Fallback auf SSOT-Slots
            pass

    density = "full" if str(ambient_setting).lower() == "full" else "light"

    bg_ctx = bg_ctx or {}
    paths_cfg = bg_ctx.get("paths_cfg", {})
    project_root = Path(paths_cfg.get("project_root", Path(__file__).resolve().parents[3]))

    cfg = load_ambient_patterns_config(project_root)
    patterns = cfg.get("patterns", {})
    min_corridor_px = float(cfg.get("safe_distance_corridor_px", 90.0))
    beh_cfg = cfg.get("behaviour", {}) or {}

    playbook_type = getattr(playbook, "playbook_type", "open_play")
    pattern_data = patterns.get(playbook_type) or patterns.get("open_play", {})
    if not pattern_data:
        return timeline

    slots: List[Dict[str, Any]] = [dict(s) for s in pattern_data.get(density, [])]
    if not slots:
        return timeline

    # 1. Bereits verwendete Spieler (Hero-Akteure, Mauer, GK, aktive Verteidiger & Luftzweikampf-Challenger)
    used_player_ids: Set[str] = set()
    for ent in timeline.get("entities", []):
        pid = ent.get("player_id")
        if pid:
            used_player_ids.add(str(pid))

    cast = getattr(playbook, "cast", None)
    if cast:
        for attr in ("shooter", "gk", "passer", "striker", "kicker", "defender", "attacker"):
            p_val = getattr(cast, attr, None)
            if p_val:
                used_player_ids.add(str(p_val))
        for attr in ("wall", "defenders"):
            arr_val = getattr(cast, attr, None)
            if isinstance(arr_val, list):
                for p_id in arr_val:
                    if p_id:
                        used_player_ids.add(str(p_id))

    # Paket J1: Aktive Tracks (insb. team_role="defense") & Steps (challenger_id / actor / secondary_actor)
    # strikt vom Ambient-Pool ausschließen, damit kein Spieler doppelt auf dem Platz steht!
    p_tracks = getattr(playbook, "player_tracks", None)
    if isinstance(p_tracks, dict):
        for tr in p_tracks.values():
            tr_pid = getattr(tr, "player_id", None) if not isinstance(tr, dict) else tr.get("player_id")
            if tr_pid:
                used_player_ids.add(str(tr_pid))
            tr_acts = getattr(tr, "actions", None) if not isinstance(tr, dict) else tr.get("actions")
            for act in tr_acts or []:
                for fld in ("challenger_id", "secondary_actor"):
                    v = getattr(act, fld, None) if not isinstance(act, dict) else act.get(fld)
                    if v:
                        used_player_ids.add(str(v))

    pb_steps = getattr(playbook, "steps", None)
    if isinstance(pb_steps, list):
        for st in pb_steps:
            for fld in ("actor", "secondary_actor", "challenger_id"):
                v = getattr(st, fld, None) if not isinstance(st, dict) else st.get(fld)
                if v:
                    used_player_ids.add(str(v))

    # Weg B Ownership:
    # - Open Play: Wenn defense_behavior.py bereits eine deterministische Abwehrkette erzeugt hat,
    #   keine Legacy-Ambient-Spieler mehr in den Strafraum klumpen.
    # - Standards (Corner/Freekick) oder explizit `defense_behavior_model == "none"`:
    #   Alle konkurrierenden Ambient-Verteidiger / `is_aerial_challenger`-Slots unterdrücken,
    #   offensives Umfeld (`role == "attacker"`) bleibt aber erhalten.
    _raw_def_model = getattr(playbook, "defense_behavior_model", None)
    _def_model_is_none = (
        _raw_def_model is not None
        and str(_raw_def_model).strip().lower() == "none"
    )
    _has_defense_chain = any(e.get("is_defense_chain") for e in timeline.get("entities", []))
    if _has_defense_chain and playbook_type == "open_play":
        return timeline
    _suppress_ambient_defenders = _has_defense_chain or _def_model_is_none
    if _suppress_ambient_defenders:
        slots = [
            s for s in slots
            if str(s.get("role", "attacker")).strip().lower() != "defender"
            and not bool(s.get("is_aerial_challenger", False))
        ]

    # 2. Kader-Pools (Team- & Kit-SSOT: home_kit/away_kit strikt am jeweiligen Club ausrichten)
    home_club = str(getattr(playbook, "home_team", "") or "").strip().lower()
    away_club = str(getattr(playbook, "away_team", "") or "").strip().lower()
    atk_club = str(getattr(playbook, "attacking_team", "") or home_club or "werder_bremen").strip().lower()
    def_club = str(getattr(playbook, "defending_team", "") or "").strip().lower()
    if def_club == "portugal" and away_club and away_club != "portugal":
        def_club = away_club
    if not def_club or def_club == atk_club:
        def_club = (away_club if atk_club == home_club else home_club) or away_club or "vfb_stuttgart"
    raw_home_kit = str(getattr(playbook, "home_kit", "home") or "home")
    raw_away_kit = str(getattr(playbook, "away_kit", "away") or "away")
    atk_kit = raw_home_kit if (home_club and atk_club == home_club) else raw_away_kit
    def_kit = raw_home_kit if (home_club and def_club == home_club) else raw_away_kit
    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir

    eff_face_mode = normalize_face_mode(
        (timeline.get("render") or {}).get("face_mode")
        or getattr(playbook, "face_mode", None)
        or "stylized"
    )
    _amb_actions_root = resolve_actions_output_dir(project_root, face_mode=eff_face_mode)
    if not (_amb_actions_root / atk_club / atk_kit).exists():
        if (_amb_actions_root / atk_club / "home").exists():
            atk_kit = "home"
    if not (_amb_actions_root / def_club / def_kit).exists():
        if (_amb_actions_root / def_club / "home").exists():
            def_kit = "home"

    atk_pool = _get_ready_outfield_players(atk_club, atk_kit, project_root, role="attacker", face_mode=eff_face_mode)
    def_pool = _get_ready_outfield_players(def_club, def_kit, project_root, role="defender", face_mode=eff_face_mode)

    world = timeline.get("world", {})
    view_id = str(
        timeline.get("view_id")
        or world.get("view_id")
        or bg_ctx.get("view_id")
        or getattr(playbook, "view_id", None)
        or getattr(playbook, "view", "side_view")
    )
    is_side_view = ("side" in view_id.lower())
    is_front = ("front" in view_id.lower() or "cam_front" in view_id.lower() or "goal_review" in view_id.lower() or getattr(pitch, "is_front", False))
    is_away_goal = bool(
        getattr(playbook, "is_away_goal", False)
        or getattr(playbook, "goal_side", "") == "away"
        or world.get("goal_side") == "away"
        or "away" in view_id.lower()
    )
    direction = 1.0 if (is_side_view and is_away_goal) else -1.0
    goal_x = 52.5 if (is_side_view and is_away_goal) else -52.5
    total_duration = float(
        timeline.get("duration_sec")
        or (timeline.get("render", {}) or {}).get("duration_sec")
        or world.get("duration_sec")
        or 6.0
    )

    # 3. Ball: Startposition, Schuss- und Kontaktzeitpunkte
    #    t_kick    = erster Zeitpunkt, an dem sich der Ball bewegt (robust ggue. Modus-Namen)
    #    t_contact = Beginn des naechsten Ball-Segments danach (z.B. Kopfball nach Flanke)
    ball_sx, ball_sy = 960.0, 720.0
    found_initial_ball = False
    moving_starts: List[float] = []
    for prop in timeline.get("props", []):
        if prop.get("prop_entity_id") == "ball" or str(prop.get("prop_id", "")).startswith("ball"):
            for m in prop.get("mode_timeline", []):
                pos_list = m.get("anim", {}).get("pos", [])
                if pos_list and not found_initial_ball:
                    ball_sx = float(pos_list[0].get("x", ball_sx))
                    ball_sy = float(pos_list[0].get("y", ball_sy))
                    found_initial_ball = True
                moved = any(
                    math.hypot(float(k.get("x", 0.0)) - float(pos_list[0].get("x", 0.0)),
                               float(k.get("y", 0.0)) - float(pos_list[0].get("y", 0.0))) > 2.0
                    for k in pos_list
                ) if pos_list else False
                if moved or m.get("prop_mode_id") in ("ball_flight", "ball_cross_arc"):
                    moving_starts.append(float(m.get("t_start", 0.0)))
            break
    moving_starts = sorted(set(round(t, 3) for t in moving_starts))
    t_kick = moving_starts[0] if moving_starts else 1.2

    try:
        ball_l = tuple(pitch.screen_to_logical(ball_sx, ball_sy))
    except Exception:
        ball_l = (-36.0, 0.0)

    goal_evt = timeline.get("goal_event") or timeline.get("render", {}).get("goal_event") or {}
    is_goal = bool(goal_evt.get("is_goal", getattr(playbook, "is_goal", True)))
    if "t_goal" in goal_evt:
        t_goal = float(goal_evt["t_goal"])
    elif "t_goal" in timeline:
        t_goal = float(timeline["t_goal"])
    else:
        t_goal = round(min(total_duration - 1.0, max(t_kick + 0.6, 2.4)), 3)
    t_contact = moving_starts[1] if len(moving_starts) > 1 else t_goal
    goal_center_l = (goal_x, 0.0)

    entities_by_id = {str(e.get("entity_id")): e for e in timeline.get("entities", [])}

    # Torschuetze & Jubel-Treffpunkt
    scorer_ent = None
    for cand in (goal_evt.get("scorer_id"), "player_striker", "player_shooter", "player_attacker"):
        if cand and cand in entities_by_id:
            scorer_ent = entities_by_id[cand]
            break
    celeb_l: Optional[Tuple[float, float]] = None
    if scorer_ent is not None:
        try:
            fx, fy = _entity_pos_at(scorer_ent, total_duration)
            celeb_l = tuple(pitch.screen_to_logical(fx, fy))
        except Exception:
            celeb_l = None

    # FK-Flanke & Striker (Abseitslinie)
    delivery_type = str(getattr(playbook, "delivery_type", "")).lower()
    is_cross_scene = (playbook_type == "freekick" and delivery_type == "cross")
    is_penalty_scene = (playbook_type == "penalty")
    striker_ent = entities_by_id.get("player_striker")
    striker_spawn_l: Optional[Tuple[float, float]] = None
    striker_contact_l: Optional[Tuple[float, float]] = None
    if striker_ent is not None:
        try:
            sp = striker_ent.get("spawn_offset", {})
            striker_spawn_l = tuple(pitch.screen_to_logical(float(sp["x"]), float(sp["y"])))
            cx, cy = _entity_pos_at(striker_ent, t_contact)
            striker_contact_l = tuple(pitch.screen_to_logical(cx, cy))
        except Exception:
            striker_spawn_l = striker_contact_l = None
    offside_lx = striker_spawn_l[0] if (is_cross_scene and striker_spawn_l) else None
    ball_side_sign = 1.0 if ball_l[1] >= 0.0 else -1.0

    corner_side = getattr(playbook, "corner_side", "left")
    corner_sign = 1.0 if corner_side == "left" else -1.0
    click_y = float(getattr(playbook, "click_y", 0.0))
    fk_opp_sign = -1.0 if click_y >= 0.0 else 1.0

    # 4. Korridore & radiale Deflection-/Tackle-Schutzzonen
    corridor_segments = _extract_corridor_segments(timeline, pitch, max_hero_t=t_kick + 0.4)
    existing_spawn_positions: List[Tuple[float, float]] = []
    block_exclusion_zones: List[Tuple[float, float, float]] = []  # (cx, cy, min_radius_px)
    is_deflected_scene = bool(goal_evt.get("is_deflected") or goal_evt.get("shot_modifier") == "deflected")
    for ent in timeline.get("entities", []):
        sp = ent.get("spawn_offset", {})
        if "x" in sp and "y" in sp:
            ex_x, ex_y = float(sp["x"]), float(sp["y"])
            existing_spawn_positions.append((ex_x, ex_y))
            # Auch Endpositionen von Hero-Akteuren & deterministischer Abwehrkette schützen
            if not ent.get("is_ambient") or ent.get("is_defense_chain"):
                cx, cy = ex_x, ex_y
                eid_l = str(ent.get("entity_id", "")).lower()
                is_gk_ent = ("gk" in eid_l) or (str(ent.get("entity_type", "")).lower() == "goalkeeper")
                is_sc_ent = any(k in eid_l for k in ("shooter", "striker", "scorer"))
                for act in ent.get("actions", []):
                    aid_l = str(act.get("action_id", "")).lower()
                    rts = act.get("routes") or []
                    if rts:
                        cx += float(rts[-1].get("x", 0.0))
                        cy += float(rts[-1].get("y", 0.0))
                    if "slide_tackle" in aid_l:
                        block_exclusion_zones.append((cx, cy, 175.0))
                    elif is_deflected_scene and not is_gk_ent and not is_sc_ent and aid_l in ("receive_l", "receive_r"):
                        block_exclusion_zones.append((cx, cy, 135.0))
                if math.hypot(cx - ex_x, cy - ex_y) > 5.0:
                    existing_spawn_positions.append((cx, cy))
    initial_hero_screen_pts = list(existing_spawn_positions)

    shared_world_plan = getattr(playbook, "shared_ambient_world_plan", None)
    if shared_world_plan is None and isinstance(playbook, dict):
        shared_world_plan = playbook.get("shared_ambient_world_plan")
    use_shared_goal_review_ambients = bool(
        isinstance(shared_world_plan, list)
        and "goal_review" in view_id.lower()
    )

    is_fk_goal_review = (playbook_type == "freekick" and "goal_review" in view_id.lower() and not use_shared_goal_review_ambients)
    fk_shooter_px: Optional[Tuple[float, float]] = None
    fk_corridor_seg: Optional[Tuple[float, float, float, float]] = None
    if is_fk_goal_review:
        sh_ent = entities_by_id.get("player_shooter")
        if sh_ent and isinstance(sh_ent.get("spawn_offset"), dict):
            fk_shooter_px = (
                float(sh_ent["spawn_offset"].get("x", ball_sx)),
                float(sh_ent["spawn_offset"].get("y", ball_sy)),
            )
            block_exclusion_zones.append((fk_shooter_px[0], fk_shooter_px[1], 260.0))
        block_exclusion_zones.append((ball_sx, ball_sy, 240.0))
        wall_pts = [
            (float(e["spawn_offset"]["x"]), float(e["spawn_offset"]["y"]))
            for e in timeline.get("entities", [])
            if "wall" in str(e.get("entity_id", "")).lower()
            and isinstance(e.get("spawn_offset"), dict)
            and "x" in e["spawn_offset"]
        ]
        if wall_pts:
            wc_x = sum(p[0] for p in wall_pts) / len(wall_pts)
            wc_y = sum(p[1] for p in wall_pts) / len(wall_pts)
        else:
            wc_x, wc_y = pitch.logical_to_screen(goal_x, 0.0)
        ref_sx, ref_sy = fk_shooter_px if fk_shooter_px is not None else (ball_sx, ball_sy)
        fk_corridor_seg = (ref_sx, ref_sy, wc_x, wc_y)
        corridor_segments.append(fk_corridor_seg)
        min_corridor_px = max(min_corridor_px, 200.0)

    # ── Pass 1: Platzierung ────────────────────────────────────────────────
    from pipeline.core.tactical_ambient import (
        _point_to_seg_dist_2d,
        build_unified_ambient_world_plan,
        enforce_world_anti_clumping,
        is_counter_play_pattern,
        is_in_shooter_sightline,
    )

    # Ermittle die exakte Weltposition des finalen Torschützen (wichtig für J2 Sichtlinien-Korridor)
    final_shooter_world: Optional[Tuple[float, float]] = None
    _goal_ev = timeline.get("goal_event") or {}
    _scorer_pid = str(_goal_ev.get("scoring_player") or "").strip().lower()
    for _ent in timeline.get("entities", []):
        if _ent.get("is_ambient"):
            continue
        _pid_l = str(_ent.get("player_id") or "").strip().lower()
        _eid_l = str(_ent.get("entity_id") or "").strip().lower()
        if (_scorer_pid and (_pid_l == _scorer_pid or _eid_l == f"player_{_scorer_pid}")) or (
            not _scorer_pid and any(k in _eid_l for k in ("shooter", "striker", "scorer"))
        ):
            _sp = _ent.get("spawn_offset") or {}
            _sx, _sy = float(_sp.get("x", 0.0)), float(_sp.get("y", 0.0))
            _shot_xy = (_sx, _sy)
            for _a in _ent.get("actions", []):
                _aid_l = str(_a.get("action_id", "")).lower()
                if any(k in _aid_l for k in ("powershot", "finesse", "volley", "header", "scissor", "pass", "chip")):
                    _shot_xy = (_sx, _sy)
                _rs = _a.get("routes") or []
                if _rs:
                    _sx += float(_rs[-1].get("x", 0.0))
                    _sy += float(_rs[-1].get("y", 0.0))
            try:
                _slx, _sly = pitch.screen_to_logical(_shot_xy[0], _shot_xy[1])
                final_shooter_world = (round(float(_slx), 2), round(float(_sly), 2))
            except Exception:
                pass
            if _scorer_pid:
                break

    is_counter_scene = (playbook_type == "open_play") and is_counter_play_pattern(playbook)
    use_unified_world_plan = playbook_type in ("open_play", "corner")
    unified_plan: Optional[Dict[str, Any]] = None
    if use_unified_world_plan:
        unified_plan = build_unified_ambient_world_plan(
            playbook=playbook,
            playbook_type=playbook_type,
            density=density,
            goal_x=goal_x,
            direction=direction,
            ball_l_fallback=ball_l,
            corner_side=corner_side,
            is_deflected=is_deflected_scene,
            pitch=pitch,
            shooter_world_override=final_shooter_world,
        )
        slots = unified_plan["slots"]
        if _suppress_ambient_defenders:
            slots = [
                s for s in slots
                if str(s.get("role", "attacker")).strip().lower() != "defender"
                and not bool(s.get("is_aerial_challenger", False))
            ]

    placed: List[Dict[str, Any]] = []
    placed_world_pts: List[Tuple[float, float]] = list(unified_plan["hero_pts"]) if unified_plan else []
    shared_trajectory_items: List[Dict[str, Any]] = []
    if use_shared_goal_review_ambients:
        # Uebernehme die exakten Welt-Ambients aus Akt 1 (kein Clamping / Neu-Wuerfeln);
        # Akteure ausserhalb des goal_review-Bildausschnitts werden sauber gecullt.
        for item in shared_world_plan:
            if not isinstance(item, dict):
                continue
            if _suppress_ambient_defenders and (
                str(item.get("role", "defender")).strip().lower() == "defender"
                or bool((item.get("slot") or {}).get("is_aerial_challenger", False))
            ):
                continue
            if isinstance(item.get("segments"), list) and len(item["segments"]) > 0:
                pid_w = str(item.get("pid") or f"ambient_{len(shared_trajectory_items) + 1}")
                if pid_w in used_player_ids:
                    continue
                used_player_ids.add(pid_w)
                shared_trajectory_items.append(item)
                continue
            if "lx" not in item or "ly" not in item:
                continue
            lx_w, ly_w = float(item["lx"]), float(item["ly"])
            if getattr(pitch, "is_front", False) and getattr(pitch, "is_away", False) and lx_w > 0.0:
                lx_w, ly_w = -lx_w, -ly_w
            sx_w, sy_w = pitch.logical_to_screen(lx_w, ly_w)
            if not (40.0 <= sx_w <= 2520.0 and 620.0 <= sy_w <= 1430.0):
                continue
            pid_w = str(item.get("pid") or f"ambient_{len(placed) + 1}")
            if pid_w in used_player_ids:
                continue
            used_player_ids.add(pid_w)
            placed_world_pts.append((lx_w, ly_w))
            existing_spawn_positions.append((sx_w, sy_w))
            placed.append({
                "slot": dict(item.get("slot") or {}),
                "role": str(item.get("role") or "defender"),
                "pid": pid_w,
                "club": str(item.get("club") or def_club),
                "kit": str(item.get("kit") or def_kit),
                "sx": round(float(sx_w), 2),
                "sy": round(float(sy_w), 2),
                "pos_l": (round(lx_w, 2), round(ly_w, 2)),
                "is_line": bool(item.get("is_line", False)),
            })
        slots = []

    for slot in slots:
        role = slot.get("role", "attacker")
        target_pool = atk_pool if role == "attacker" else def_pool
        chosen_club = atk_club if role == "attacker" else def_club
        chosen_kit = atk_kit if role == "attacker" else def_kit

        chosen_pid: Optional[str] = None
        for cand_pid, cand_club, cand_kit in target_pool:
            if cand_pid not in used_player_ids:
                chosen_pid, chosen_club, chosen_kit = cand_pid, cand_club, cand_kit
                used_player_ids.add(cand_pid)
                break
        if not chosen_pid:
            chosen_pid = f"ambient_{role}_{len(placed) + 1}"
            used_player_ids.add(chosen_pid)

        if use_unified_world_plan and unified_plan is not None:
            # Paket H2: Einheitlicher Weltkoordinaten-Bauplan (front_view & side_view identisch!)
            pos_l = (round(float(slot["lx"]), 2), round(float(slot["ly"]), 2))
            safe_sx, safe_sy = pitch.logical_to_screen(pos_l[0], pos_l[1])

            # Bei abgefälschten/Grätsch-Szenen: radiale Deflection-Schutzzone respektieren
            if block_exclusion_zones:
                for bx, by, br in block_exclusion_zones:
                    d_blk = math.hypot(safe_sx - bx, safe_sy - by)
                    if d_blk < br:
                        ux = (safe_sx - bx) / d_blk if d_blk > 1e-3 else (1.0 if safe_sx >= bx else -1.0)
                        uy = (safe_sy - by) / d_blk if d_blk > 1e-3 else 0.4
                        if is_front and (by + uy * (br + 18.0) < 762.0):
                            uy = max(0.40, abs(uy))
                            ux = (1.0 if ux >= 0.0 else -1.0) * max(0.55, abs(ux))
                            nu = math.hypot(ux, uy)
                            ux, uy = ux / nu, uy / nu
                        safe_sx = bx + ux * (br + 20.0)
                        safe_sy = by + uy * (br + 20.0)
                        try:
                            nlx, nly = pitch.screen_to_logical(safe_sx, safe_sy)
                            pos_l = enforce_world_anti_clumping(
                                nlx, nly, placed_world_pts, unified_plan["world_corridors"],
                                goal_x, direction, min_player_dist_m=2.2, min_corridor_dist_m=2.4,
                            )
                            safe_sx, safe_sy = pitch.logical_to_screen(pos_l[0], pos_l[1])
                        except Exception:
                            pass

            # Bei Corner & Open Play: sowohl Welt-Meter als auch Screen-Pixel-Trennung prüfen!
            # (Verhindert perspektivisches Aufeinanderkleben mehrerer Box-Spieler in side_view.)
            _min_screen_px = 52.0 if is_front else 42.0
            has_corner_rebound = bool(unified_plan.get("rebound_l")) if unified_plan else False

            def _has_screen_clearance(wsx: float, wsy: float) -> bool:
                return all(
                    math.hypot(wsx - ex, wsy - ey) >= _min_screen_px
                    for ex, ey in existing_spawn_positions
                )

            def _cor_arc_ok(wlx: float, wly: float) -> bool:
                wsx, wsy = pitch.logical_to_screen(wlx, wly)
                if not _has_screen_clearance(wsx, wsy):
                    return False
                if playbook_type == "corner":
                    if is_side_view and corridor_segments and not has_corner_rebound:
                        if _min_corridor_dist(wsx, wsy, corridor_segments) < min_corridor_px:
                            return False
                    elif is_front:
                        if 1145.0 <= wsx <= 1420.0 and wsy < 726.0:
                            return False
                return True

            is_chal_slot = bool(slot.get("is_aerial_challenger", False))
            min_p_chk = (1.90 if is_chal_slot else 2.05) if playbook_type == "corner" else 2.2
            min_p_res = (2.00 if is_chal_slot else 2.20) if playbook_type == "corner" else 2.5
            min_c_res = (1.25 if is_chal_slot else 1.50) if playbook_type == "corner" else 2.4
            slot_min_gd = slot.get("min_goal_dist_m") if playbook_type == "corner" else None
            # Für Open Play mit Unified-World-Plan ist die Welt-Meter-Entflechtung (min_p_chk=2.2m)
            # view-invariant; 2D-Pixel-Nachverschiebung nur für Corner-Box-Packing ausführen,
            # damit front_view und side_view exakt identische Weltkoordinaten behalten!
            use_screen_packing = (playbook_type == "corner")
            needs_world_resolve = (
                any(math.hypot(pos_l[0] - ox, pos_l[1] - oy) < min_p_chk for ox, oy in placed_world_pts)
                or (use_screen_packing and not _cor_arc_ok(pos_l[0], pos_l[1]))
            )
            if needs_world_resolve:
                pos_l = enforce_world_anti_clumping(
                    pos_l[0], pos_l[1], placed_world_pts, unified_plan["world_corridors"],
                    goal_x, direction, min_player_dist_m=min_p_res, min_corridor_dist_m=min_c_res,
                    extra_validator=_cor_arc_ok if use_screen_packing else None,
                    min_goal_dist_m=slot_min_gd,
                )
                safe_sx, safe_sy = pitch.logical_to_screen(pos_l[0], pos_l[1])

            # Harte finale Pixel-Invariante bei Corner-Packing: redundanten Slot eher überspringen als stapeln!
            _min_final_px = 46.0 if is_front else 38.0
            if use_screen_packing and any(math.hypot(safe_sx - ex, safe_sy - ey) < _min_final_px for ex, ey in existing_spawn_positions):
                continue

            placed_world_pts.append(pos_l)
            existing_spawn_positions.append((safe_sx, safe_sy))
            placed.append({
                "slot": slot, "role": role, "pid": chosen_pid, "club": chosen_club, "kit": chosen_kit,
                "sx": safe_sx, "sy": safe_sy, "pos_l": pos_l, "is_line": False,
            })
            continue

        raw_lx = float(slot.get("lx", -40.0))
        raw_ly = float(slot.get("ly", 0.0))
        if slot.get("mirror_with_side", False):
            raw_ly *= corner_sign
        elif slot.get("mirror_with_fk_opp", False):
            raw_ly *= fk_opp_sign
        if "ball_shift_factor" in slot:
            raw_ly += float(slot["ball_shift_factor"]) * ((ball_sy - 720.0) / 20.0)

        # Variiere Y-Tiefe / lx (Tiefe im Spielfeld) jedes Slots um mindestens +-1.5m bis 3.0m
        # damit niemals mehrere Ambient-Spieler auf derselben Tiefen-Linie (Zinnsoldaten) stehen!
        slot_idx = len(placed)
        if playbook_type == "open_play":
            depth_jitter = ((slot_idx % 3) - 1.0) * 2.2
            raw_lx += depth_jitter
            lat_jitter = (((slot_idx // 3) % 2) * 2.0 - 1.0) * 1.5
            raw_ly += lat_jitter

        is_line_slot = offside_lx is not None and raw_lx < -32.0
        if is_line_slot:
            # Abseitslinie: Angreifer UND Verteidiger stehen auf Hoehe des Strikers.
            # Verteidiger minimal torseitig (0.3m), niemals tief im 5er.
            line_lx = offside_lx + (0.3 * direction if role == "defender" else 0.0)
            prefer = 1.0 if raw_ly >= 0.0 else -1.0
            safe_sx, safe_sy, _ = _lateral_safe_spot(
                pitch, line_lx, raw_ly, corridor_segments, min_corridor_px, existing_spawn_positions, prefer,
                min_occ_px=56.0,
                min_final_px=52.0 if is_front else 42.0,
                world_occupied=placed_world_pts,
                min_world_m=2.0,
            )
        else:
            dist_from_goal = abs(-52.5 - raw_lx)
            eff_lx = goal_x - dist_from_goal * direction
            raw_sx, raw_sy = pitch.logical_to_screen(eff_lx, raw_ly)
            for ex_x, ex_y in existing_spawn_positions:
                if math.hypot(raw_sx - ex_x, raw_sy - ex_y) < 35.0:
                    raw_sx += 40.0 * (1.0 if raw_sx >= ex_x else -1.0)
                    raw_sy += 20.0 * (1.0 if raw_sy >= ex_y else -1.0)
            safe_sx, safe_sy = _enforce_corridor_exclusion(
                raw_sx, raw_sy, corridor_segments, min_dist_px=min_corridor_px, max_iters=10,
                min_sy=718.0 if is_front else None,
            )
            # Entflechtung von bereits platzierten Akteuren & radialen Deflection-Schutzzonen
            for _ in range(6):
                too_close = False
                for bx, by, br in block_exclusion_zones:
                    d_blk = math.hypot(safe_sx - bx, safe_sy - by)
                    if d_blk < br:
                        too_close = True
                        if d_blk > 1e-3:
                            ux = (safe_sx - bx) / d_blk
                            uy = (safe_sy - by) / d_blk
                        else:
                            ux, uy = (1.0 if safe_sx >= bx else -1.0), 0.4
                        # In front_view niemals in die Torwart-Hechtzone (y < 758px) nach oben drücken!
                        if is_front and (by + uy * (br + 15.0) < 762.0):
                            uy = max(0.35, abs(uy))
                            ux = (1.0 if ux >= 0.0 else -1.0) * max(0.55, abs(ux))
                            norm_u = math.hypot(ux, uy)
                            ux, uy = ux / norm_u, uy / norm_u
                        safe_sx = bx + ux * (br + 15.0)
                        safe_sy = by + uy * (br + 15.0)
                        break
                if too_close:
                    continue
                for ex_x, ex_y in existing_spawn_positions:
                    if math.hypot(safe_sx - ex_x, safe_sy - ex_y) < 55.0:
                        too_close = True
                        sign_x = 1.0 if safe_sx >= ex_x else -1.0
                        safe_sx += 58.0 * sign_x
                        if is_front:
                            safe_sy += 12.0
                        safe_sx, safe_sy = _enforce_corridor_exclusion(
                            safe_sx, safe_sy, corridor_segments, min_dist_px=min_corridor_px, max_iters=5,
                            min_sy=760.0 if is_front else None,
                        )
                        break
                if not too_close:
                    break

        # Finaler harter Schutz gegen Deflection-/Grätsch-Clipping (drückt seitlich/nach vorne weg vom Tor)
        for bx, by, br in block_exclusion_zones:
            d_blk = math.hypot(safe_sx - bx, safe_sy - by)
            if d_blk < br:
                if d_blk > 1e-3:
                    ux = (safe_sx - bx) / d_blk
                    uy = (safe_sy - by) / d_blk
                else:
                    ux, uy = (1.0 if safe_sx >= bx else -1.0), 0.4
                if is_front and (by + uy * (br + 15.0) < 762.0):
                    uy = max(0.40, abs(uy))
                    ux = (1.0 if ux >= 0.0 else -1.0) * max(0.55, abs(ux))
                    norm_u = math.hypot(ux, uy)
                    ux, uy = ux / norm_u, uy / norm_u
                safe_sx = bx + ux * (br + 18.0)
                safe_sy = by + uy * (br + 18.0)

        # Welt-Meter-Separation (insb. Freekick-Box-Spieler; Mauer bleibt als Hindernis fixiert).
        # Linien-Slots (Abseitslinie) behalten strikt ihre Tiefe line_lx -> nicht 2D Richtung Tor schieben!
        if not is_line_slot:
            try:
                _nlx, _nly = pitch.screen_to_logical(safe_sx, safe_sy)
                _nlx, _nly = enforce_world_anti_clumping(
                    _nlx, _nly, placed_world_pts, [],
                    goal_x, direction, min_player_dist_m=2.0, min_corridor_dist_m=2.0,
                )
                safe_sx, safe_sy = pitch.logical_to_screen(_nlx, _nly)
            except Exception:
                pass
        _min_sep_px = 52.0 if is_front else 42.0
        if any(math.hypot(safe_sx - ex, safe_sy - ey) < _min_sep_px for ex, ey in existing_spawn_positions):
            continue

        # ── Harte Torraum- / GK-Hechtzonen-Sperre (5m-Raum + GK-Hechtkorridor) ──
        def _clamp_out_of_goal_area(sx_in: float, sy_in: float) -> Tuple[float, float, Tuple[float, float]]:
            cx_s, cy_s = sx_in, sy_in
            # 1. Screen-Space GK-Hechtzone in front_view: y >= 758px im zentralen Torbereich x in [1020..1540]
            if is_front:
                if 1020.0 <= cx_s <= 1540.0 and cy_s < 758.0:
                    cy_s = 758.0
                else:
                    cy_s = max(726.0, cy_s)
            try:
                lx_c, ly_c = pitch.screen_to_logical(cx_s, cy_s)
            except Exception:
                lx_c, ly_c = raw_lx, raw_ly

            # 2. Logische Meter-Sperre: niemals im 5m-Raum (<= 5.5m zur Torlinie im zentralen Bereich |ly| <= 10m)
            # und strikt |lx| <= 47.0m im zentralen Torraum (bzw. |lx| <= 49.5m auf dem Flügel)
            ly_c = max(-33.0, min(33.0, float(ly_c)))
            max_abs_lx = 47.0 if abs(ly_c) <= 10.5 else 49.5
            clamped_logical = False
            if abs(float(lx_c)) > max_abs_lx:
                lx_c = max_abs_lx if float(lx_c) > 0 else -max_abs_lx
                clamped_logical = True
            if clamped_logical or not is_front:
                cx_s, cy_s = pitch.logical_to_screen(lx_c, ly_c)
                if is_front and 1020.0 <= cx_s <= 1540.0 and cy_s < 758.0:
                    cy_s = 758.0
                    try:
                        lx_c, ly_c = pitch.screen_to_logical(cx_s, cy_s)
                    except Exception:
                        pass
            return cx_s, cy_s, (round(float(lx_c), 2), round(float(ly_c), 2))

        safe_sx, safe_sy, pos_l = _clamp_out_of_goal_area(safe_sx, safe_sy)

        # Pairwise Anti-Stacking nach Torraum-Clamp (verhindert Stapeln mehrerer Ambients am selben Punkt).
        # Linien-Slots (is_line_slot) sind bereits lateral ueber _lateral_safe_spot entflochten.
        if not is_line_slot:
            for _ in range(5):
                stacked = False
                for ex_x, ex_y in existing_spawn_positions:
                    if math.hypot(safe_sx - ex_x, safe_sy - ex_y) < 55.0:
                        stacked = True
                        # Verschiebe seitlich & leicht weg vom Tor (+Y in front_view)
                        lat_dir = 1.0 if (safe_sx >= ex_x and safe_sx < 1800.0) else -1.0
                        safe_sx += lat_dir * 68.0
                        if is_front:
                            safe_sy += 24.0
                        # Auch Deflection-Schutzzone respektieren
                        for bx, by, br in block_exclusion_zones:
                            if math.hypot(safe_sx - bx, safe_sy - by) < br:
                                safe_sx = bx + (1.0 if safe_sx >= bx else -1.0) * (br + 20.0)
                                if is_front:
                                    safe_sy = max(safe_sy, by + 30.0)
                        safe_sx, safe_sy, pos_l = _clamp_out_of_goal_area(safe_sx, safe_sy)
                        break
                if not stacked:
                    break

        # Re-check corridor clearance after goal-area / anti-stacking adjustments (preserves >= 90px safety corridor)
        if not is_line_slot and corridor_segments:
            safe_sx, safe_sy = _enforce_corridor_exclusion(
                safe_sx, safe_sy, corridor_segments, min_dist_px=min_corridor_px, max_iters=6,
                min_sy=758.0 if (is_front and 1020.0 <= safe_sx <= 1540.0) else (726.0 if is_front else None),
            )
            try:
                pos_l = tuple(round(float(v), 2) for v in pitch.screen_to_logical(safe_sx, safe_sy))
            except Exception:
                pass

        # ── Harte Schutzregel fuer Penalty: Niemand im 16er oder Teilkreis ──
        if is_penalty_scene:
            pen_spot_lx = goal_x - 11.0 * direction
            cur_lx, cur_ly = pos_l

            # 1. Strikter 16.5m-Strafraum-Schutz (Mindestabstand >= 16.8m zur Torlinie)
            min_goal_dist = 16.8
            dist_goal_x = abs(goal_x - cur_lx)
            if dist_goal_x < min_goal_dist and abs(cur_ly) <= 20.15:
                cur_lx = goal_x - min_goal_dist * direction

            # 2. Strikter 9.15m-Teilkreis-Schutz (Mindestabstand >= 9.45m zum Elfmeterpunkt)
            dist_pen = math.hypot(cur_lx - pen_spot_lx, cur_ly)
            min_arc_r = 9.45
            if dist_pen < min_arc_r:
                scale = min_arc_r / max(0.1, dist_pen)
                cur_lx = pen_spot_lx + (cur_lx - pen_spot_lx) * scale
                cur_ly = cur_ly * scale
                if abs(goal_x - cur_lx) < min_goal_dist and abs(cur_ly) <= 20.15:
                    cur_lx = goal_x - min_goal_dist * direction

            pos_l = (round(cur_lx, 2), round(cur_ly, 2))
            safe_sx, safe_sy = pitch.logical_to_screen(pos_l[0], pos_l[1])

        if is_fk_goal_review:
            too_close_sh = (
                fk_shooter_px is not None
                and math.hypot(safe_sx - fk_shooter_px[0], safe_sy - fk_shooter_px[1]) < 220.0
            )
            too_close_ball = math.hypot(safe_sx - ball_sx, safe_sy - ball_sy) < 200.0
            in_fk_corridor = (
                fk_corridor_seg is not None
                and _point_to_segment_distance(safe_sx, safe_sy, *fk_corridor_seg)[0] < 160.0
            )
            out_of_view = not (60.0 <= safe_sx <= 2500.0 and 660.0 <= safe_sy <= 1400.0)
            if too_close_sh or too_close_ball or in_fk_corridor or out_of_view:
                continue

        placed_world_pts.append(pos_l)
        existing_spawn_positions.append((safe_sx, safe_sy))

        placed.append({
            "slot": slot, "role": role, "pid": chosen_pid, "club": chosen_club, "kit": chosen_kit,
            "sx": safe_sx, "sy": safe_sy, "pos_l": pos_l, "is_line": is_line_slot,
        })

    # ── Taktische Abseits-Regel für Angreifer-Ambients im Open Play ──────────
    # Im vereinheitlichten Welt-Bauplan (Paket H2) bereits view-invariant in Metern gelöst;
    # Legacy-Block nur für Nicht-Unified-Pfade aktiv halten.
    if playbook_type == "open_play" and placed and not use_unified_world_plan:
        def_goal_dists = [abs(goal_x - p["pos_l"][0]) for p in placed if p["role"] == "defender"]
        def_screen_ys = [p["sy"] for p in placed if p["role"] == "defender"]
        # Auch Hero-Verteidiger (z.B. abfälschender Verteidiger) in die Abseitslinie einbeziehen
        for ent in timeline.get("entities", []):
            if ent.get("is_ambient"):
                continue
            eid_l = str(ent.get("entity_id", "")).lower()
            if "gk" in eid_l or str(ent.get("entity_type", "")).lower() == "goalkeeper":
                continue
            if str(ent.get("club_id", "")).lower() == str(def_club).lower():
                sp = ent.get("spawn_offset", {})
                if "x" in sp and "y" in sp:
                    h_sx, h_sy = float(sp["x"]), float(sp["y"])
                    def_screen_ys.append(h_sy)
                    try:
                        h_lx, _ = pitch.screen_to_logical(h_sx, h_sy)
                        def_goal_dists.append(abs(goal_x - float(h_lx)))
                    except Exception:
                        pass

        ball_dist_to_goal = abs(goal_x - float(ball_l[0]))
        deepest_def_dist = min(def_goal_dists) if def_goal_dists else ball_dist_to_goal
        # Onside-Grenze: mindestens so weit vom Tor entfernt wie der tiefste Verteidiger (bzw. Ball), +0.6m Puffer
        min_atk_goal_dist = max(6.0, min(deepest_def_dist, ball_dist_to_goal) + 0.6)
        min_atk_sy = max(765.0, (min(def_screen_ys) + 8.0) if def_screen_ys else 765.0)

        for p_att in placed:
            if p_att["role"] != "attacker":
                continue
            cur_dist = abs(goal_x - p_att["pos_l"][0])
            needs_onside_pull = (cur_dist < min_atk_goal_dist) or (is_front and p_att["sy"] < min_atk_sy)
            if needs_onside_pull:
                new_lx = round(goal_x - (min_atk_goal_dist + 0.4) * direction, 2)
                new_ly = p_att["pos_l"][1]
                new_sx, new_sy = pitch.logical_to_screen(new_lx, new_ly)
                if is_front and new_sy < min_atk_sy:
                    new_sy = min_atk_sy
                    try:
                        n_lx2, n_ly2 = pitch.screen_to_logical(new_sx, new_sy)
                        new_lx, new_ly = round(float(n_lx2), 2), round(float(n_ly2), 2)
                    except Exception:
                        pass
                # Deflection-/Grätsch-Schutzzonen & andere Ambients respektieren (nur weg vom Tor schieben!)
                for bx, by, br in block_exclusion_zones:
                    if math.hypot(new_sx - bx, new_sy - by) < br:
                        new_sx = bx + (1.0 if new_sx >= bx else -1.0) * (br + 20.0)
                        if is_front:
                            new_sy = max(min_atk_sy, by + 40.0)
                        try:
                            n_lx2, n_ly2 = pitch.screen_to_logical(new_sx, new_sy)
                            new_lx, new_ly = round(float(n_lx2), 2), round(float(n_ly2), 2)
                        except Exception:
                            pass
                p_att["sx"] = new_sx
                p_att["sy"] = new_sy
                p_att["pos_l"] = (new_lx, new_ly)

    # Manndecker des Strikers (FK-Flanke): seitlich naechster Linien-Verteidiger
    marker_idx: Optional[int] = None
    if is_cross_scene and striker_spawn_l:
        best = 1e9
        for i, p in enumerate(placed):
            if p["role"] == "defender" and p["is_line"]:
                d = abs(p["pos_l"][1] - striker_spawn_l[1])
                if d < best:
                    best, marker_idx = d, i

    track_speed = float(beh_cfg.get("track_back_speed_mps", 6.2))

    # ── Pass 2: Verhalten ──────────────────────────────────────────────────
    from pipeline.core.action_library import has_rendered_action_sprite

    # Paket F1.5 + H2: Maximal die 1-2 nächstgelegenen Verteidiger am Ball/Schusskorridor
    # für aktives jockey_defend auswählen (inkl. Start-Frame-Versatz & sanftem Verschieben).
    jockey_rank_by_placed: Dict[int, int] = {}
    if playbook_type == "open_play" and not is_counter_scene:
        jock_cands: List[Tuple[float, int]] = []
        ref_b = unified_plan["shot_l"] if unified_plan else ball_l
        for c_idx, cp in enumerate(placed):
            if cp["role"] != "defender":
                continue
            d_ball_m = math.hypot(cp["pos_l"][0] - ref_b[0], cp["pos_l"][1] - ref_b[1])
            if d_ball_m <= 14.0:
                jock_cands.append((d_ball_m, c_idx))
        jock_cands.sort(key=lambda x: x[0])
        for _, c_idx in jock_cands:
            if len(jockey_rank_by_placed) >= 2:
                break
            cp = placed[c_idx]
            iv = resolve_actor_view_from_vectors(
                pos_start=(cp["sx"], cp["sy"]),
                pos_end=(cp["sx"], cp["sy"]),
                camera_view=view_id,
                look_at_pos=(ball_sx, ball_sy),
                coord_system="screen",
                use_eight_way=True,
            )
            if has_rendered_action_sprite(project_root, cp["club"], cp["kit"], cp["pid"], "jockey_defend", view=iv, face_mode=eff_face_mode):
                jockey_rank_by_placed[c_idx] = len(jockey_rank_by_placed)
    elif playbook_type == "corner":
        # Bei Ecken: 1-2 nächste Raum-/Manndecker nutzen jockey_defend ab t_kick,
        # die übrigen Strafraum-Spieler laufen gestaffelt im jog ein (nie eingefrorene Statuen!).
        cor_jock_cands: List[Tuple[float, int]] = []
        ref_hdr = unified_plan["shot_l"] if unified_plan else goal_center_l
        for c_idx, cp in enumerate(placed):
            if cp["role"] != "defender":
                continue
            d_hdr = math.hypot(cp["pos_l"][0] - ref_hdr[0], cp["pos_l"][1] - ref_hdr[1])
            cor_jock_cands.append((d_hdr, c_idx))
        cor_jock_cands.sort(key=lambda x: x[0])
        for _, c_idx in cor_jock_cands:
            if len(jockey_rank_by_placed) >= 2:
                break
            cp = placed[c_idx]
            iv_hdr = resolve_actor_view_from_vectors(
                pos_start=cp["pos_l"],
                pos_end=cp["pos_l"],
                camera_view=view_id,
                look_at_pos=ref_hdr,
                coord_system="logical",
                use_eight_way=True,
            )
            if has_rendered_action_sprite(project_root, cp["club"], cp["kit"], cp["pid"], "jockey_defend", view=iv_hdr, face_mode=eff_face_mode):
                jockey_rank_by_placed[c_idx] = len(jockey_rank_by_placed)

    # Paket H2.5: Bei Ecken mit Nachschuss (`rebound_l`) die 2 nächstgelegenen Verteidiger
    # gezielt Richtung Abpraller-Zone nachrücken lassen (sichtbarer Gegnerdruck beim Nachschuss!).
    corner_rebound_l: Optional[Tuple[float, float]] = (
        unified_plan.get("rebound_l") if (unified_plan and playbook_type == "corner") else None
    )
    rebound_press_indices: set[int] = set()
    if corner_rebound_l is not None:
        reb_cands: List[Tuple[float, int]] = []
        for c_idx, cp in enumerate(placed):
            if cp["role"] != "defender":
                continue
            d_reb = math.hypot(cp["pos_l"][0] - corner_rebound_l[0], cp["pos_l"][1] - corner_rebound_l[1])
            reb_cands.append((d_reb, c_idx))
        reb_cands.sort(key=lambda x: x[0])
        for _, c_idx in reb_cands[:2]:
            rebound_press_indices.add(c_idx)

    # End-Positionen aller bestehenden Nicht-Ambient-Entities (inkl. defender_matchup) sammeln
    _existing_end_screen_pts: List[Tuple[float, float]] = list(initial_hero_screen_pts)
    _existing_end_world_pts: List[Tuple[float, float]] = list(unified_plan["hero_pts"]) if unified_plan else []
    for _ent0 in timeline.get("entities", []):
        if _ent0.get("is_ambient") and not _ent0.get("is_defense_chain"):
            continue
        _sp0 = _ent0.get("spawn_offset") or {}
        if "x" not in _sp0 or "y" not in _sp0:
            continue
        _ex0, _ey0 = float(_sp0["x"]), float(_sp0["y"])
        for _a0 in (_ent0.get("actions") or []):
            _rt0 = _a0.get("routes") or []
            if _rt0:
                _ex0 += float(_rt0[-1].get("x", 0.0))
                _ey0 += float(_rt0[-1].get("y", 0.0))
        _existing_end_screen_pts.append((_ex0, _ey0))
        try:
            _elx0, _ely0 = pitch.screen_to_logical(_ex0, _ey0)
            _existing_end_world_pts.append((float(_elx0), float(_ely0)))
        except Exception:
            pass

    _hero_cnt_for_end = len(_existing_end_screen_pts)
    occupied_end_screen_pts: List[Tuple[float, float]] = list(_existing_end_screen_pts) + [
        (float(p_item["sx"]), float(p_item["sy"])) for p_item in placed
    ]
    _hero_w_cnt_for_end = len(_existing_end_world_pts)
    occupied_end_world_pts: List[Tuple[float, float]] = list(_existing_end_world_pts) + [
        (float(p_item["pos_l"][0]), float(p_item["pos_l"][1])) for p_item in placed
    ]
    _min_end_px = 46.0 if is_front else 38.0
    _min_end_world_m = 1.45

    def _end_collision(
        tx_chk: float,
        ty_chk: float,
        self_idx: int,
        tgt_l_chk: Optional[Tuple[float, float]] = None,
    ) -> bool:
        skip_slot = _hero_cnt_for_end + self_idx
        if any(
            k != skip_slot and math.hypot(tx_chk - ox, ty_chk - oy) < _min_end_px
            for k, (ox, oy) in enumerate(occupied_end_screen_pts)
        ):
            return True
        if tgt_l_chk is None:
            try:
                _wlx, _wly = pitch.screen_to_logical(tx_chk, ty_chk)
                tgt_l_chk = (float(_wlx), float(_wly))
            except Exception:
                tgt_l_chk = None
        if tgt_l_chk is not None:
            skip_w_slot = _hero_w_cnt_for_end + self_idx
            if any(
                k != skip_w_slot and math.hypot(tgt_l_chk[0] - oxw, tgt_l_chk[1] - oyw) < _min_end_world_m
                for k, (oxw, oyw) in enumerate(occupied_end_world_pts)
            ):
                return True
        return False

    def _register_end_pos(self_idx: int, end_sx: float, end_sy: float, end_l: Tuple[float, float]) -> None:
        occupied_end_screen_pts[_hero_cnt_for_end + self_idx] = (float(end_sx), float(end_sy))
        occupied_end_world_pts[_hero_w_cnt_for_end + self_idx] = (float(end_l[0]), float(end_l[1]))

    for idx, p in enumerate(placed):
        slot, role = p["slot"], p["role"]
        seed = f"{slot.get('slot_id', idx)}|{p['pid']}"

        idle_view = resolve_actor_view_from_vectors(
            pos_start=(p["sx"], p["sy"]),
            pos_end=(p["sx"], p["sy"]),
            camera_view=view_id,
            look_at_pos=(ball_sx, ball_sy),
            coord_system="screen",
            use_eight_way=True,
        )
        trk = _BehaviourTrack(pitch, view_id, (p["sx"], p["sy"]), p["pos_l"], idle_view)
        flight_look = striker_contact_l or (unified_plan["shot_l"] if unified_plan else None) or goal_center_l

        # Helper für sauberes, korridorfreies & anti-treadmill-geprüftes Jogging (>= 42px)
        def _try_tactical_jog(
            t_start_j: float,
            t_end_j: float,
            shift_vec_m: Tuple[float, float],
            speed_mps: float = 3.2,
            prefer_fast_run: bool = False,
            allow_rebound_close: bool = False,
        ) -> bool:
            dur_avail = round(t_end_j - t_start_j, 3)
            if dur_avail < 0.35:
                return False
            raw_tx = p["pos_l"][0] + float(shift_vec_m[0])
            raw_ty = p["pos_l"][1] + float(shift_vec_m[1])
            # Außerhalb des 5m-Raums und innerhalb der Seitenlinien halten
            raw_ty = max(-30.0, min(30.0, raw_ty))
            dist_g_t = abs(goal_x - raw_tx)
            if dist_g_t < (5.8 if abs(raw_ty) <= 10.5 else 3.2):
                raw_tx = goal_x - (5.8 if abs(raw_ty) <= 10.5 else 3.2) * direction
            tgt_l_c = (round(raw_tx, 2), round(raw_ty, 2))
            dl_m = math.hypot(tgt_l_c[0] - p["pos_l"][0], tgt_l_c[1] - p["pos_l"][1])
            if dl_m < 1.2:
                return False
            # Skalieren auf realistische Laufstrecke im verfügbaren Zeitfenster (keine Warp-Speed!)
            max_reach_m = dur_avail * speed_mps
            if dl_m > max_reach_m:
                u_sc = max_reach_m / dl_m
                tgt_l_c = (
                    round(p["pos_l"][0] + (tgt_l_c[0] - p["pos_l"][0]) * u_sc, 2),
                    round(p["pos_l"][1] + (tgt_l_c[1] - p["pos_l"][1]) * u_sc, 2),
                )
            tx_s, ty_s = pitch.logical_to_screen(tgt_l_c[0], tgt_l_c[1])
            # Zielpunkt darf nicht in Deflection-Zone liegen oder bei freiem Schuss in den Schusskorridor laufen
            if block_exclusion_zones and any(math.hypot(tx_s - bx_z, ty_s - by_z) < br_z for bx_z, by_z, br_z in block_exclusion_zones):
                return False
            if playbook_type == "open_play" and final_shooter_world is not None and not is_deflected_scene:
                if is_front and is_in_shooter_sightline(
                    tgt_l_c[0], tgt_l_c[1], final_shooter_world, direction,
                    half_width_m=0.95, depth_m=3.5, is_front=True,
                ):
                    # Seitlich (entlang Y) aus dem Sichtlinien-Korridor herauslenken
                    lat_sign = 1.0 if (tgt_l_c[1] >= final_shooter_world[1]) else -1.0
                    tgt_l_c = (tgt_l_c[0], round(final_shooter_world[1] + lat_sign * 1.25, 2))
                    tx_s, ty_s = pitch.logical_to_screen(tgt_l_c[0], tgt_l_c[1])
                elif not is_front:
                    # Kameratiefe in side_view aus pitch.logical_to_screen bestimmen (nicht raten)
                    _, _sy_p = pitch.logical_to_screen(final_shooter_world[0], final_shooter_world[1] + 1.0)
                    _, _sy_m = pitch.logical_to_screen(final_shooter_world[0], final_shooter_world[1] - 1.0)
                    _cam_depth_sign = 1.0 if _sy_p >= _sy_m else -1.0
                    if is_in_shooter_sightline(
                        tgt_l_c[0], tgt_l_c[1], final_shooter_world, direction,
                        half_width_m=2.05, depth_m=6.5, is_front=False, cam_depth_sign=_cam_depth_sign,
                    ):
                        # Seitlich (entlang X) aus dem side_view-Vordergrund lenken
                        lat_x_sign = -1.0 if (tgt_l_c[0] <= final_shooter_world[0]) else 1.0
                        cand_x = round(final_shooter_world[0] + lat_x_sign * 2.4, 2)
                        # 5m-Raum-Schutz respektieren statt den Lauf hart auf < 1.2m abzuwürgen
                        min_gx_off = 5.8 if abs(tgt_l_c[1]) <= 10.5 else 3.2
                        if abs(goal_x - cand_x) < min_gx_off:
                            cand_x = round(goal_x - min_gx_off * direction, 2)
                        tgt_l_c = (cand_x, tgt_l_c[1])
                        tx_s, ty_s = pitch.logical_to_screen(tgt_l_c[0], tgt_l_c[1])
            if use_unified_world_plan and unified_plan is not None:
                # Paket H2.5: Korridorprüfung in kanonischen Welt-Metern statt 2D-Screen-Pixeln!
                # Verhindert, dass perspektivische Y-Stauchung in side_view Läufe blockiert,
                # die in front_view stattfinden (100 % Bewegungs-Parität Front <-> Side).
                w_corrs = unified_plan.get("world_corridors") or []
                if not is_deflected_scene and not allow_rebound_close and w_corrs:
                    min_corr_m = 1.65 if is_counter_scene else (1.35 if playbook_type == "corner" else 2.2)
                    d_wc = min(_point_to_seg_dist_2d(tgt_l_c[0], tgt_l_c[1], *seg)[0] for seg in w_corrs)
                    if d_wc < min_corr_m:
                        mid_l = (round((p["pos_l"][0] + tgt_l_c[0]) * 0.5, 2), round((p["pos_l"][1] + tgt_l_c[1]) * 0.5, 2))
                        d_wc_mid = min(_point_to_seg_dist_2d(mid_l[0], mid_l[1], *seg)[0] for seg in w_corrs)
                        if d_wc_mid < min_corr_m * 0.80:
                            return False
                        tgt_l_c = mid_l
                        tx_s, ty_s = pitch.logical_to_screen(tgt_l_c[0], tgt_l_c[1])
            elif not is_deflected_scene and corridor_segments and _min_corridor_dist(tx_s, ty_s, corridor_segments) < max(65.0, min_corridor_px * 0.75):
                # Verkürze Lauf auf 60%, falls Zielpunkt zu nah am Schusskorridor liegt
                mid_l = (round((p["pos_l"][0] + tgt_l_c[0]) * 0.5, 2), round((p["pos_l"][1] + tgt_l_c[1]) * 0.5, 2))
                tx_s, ty_s = pitch.logical_to_screen(mid_l[0], mid_l[1])
                if _min_corridor_dist(tx_s, ty_s, corridor_segments) < max(60.0, min_corridor_px * 0.70):
                    return False
                tgt_l_c = mid_l

            # Mindestabstand >= 2.2 m zu allen bisherigen Laufzielen erzwingen (kein Sprite-Stacking wie '225')
            if occupied_end_world_pts:
                _self_w_slot = _hero_w_cnt_for_end + idx
                for _sep_iter in range(6):
                    too_close_w = False
                    for _ow_k, (ox_w, oy_w) in enumerate(occupied_end_world_pts):
                        if _ow_k == _self_w_slot:
                            continue
                        d_end_w = math.hypot(tgt_l_c[0] - ox_w, tgt_l_c[1] - oy_w)
                        if d_end_w < 2.25:
                            too_close_w = True
                            if d_end_w > 1e-3:
                                ux_w = (tgt_l_c[0] - ox_w) / d_end_w
                                uy_w = (tgt_l_c[1] - oy_w) / d_end_w
                            else:
                                ux_w, uy_w = -direction * 0.5, (0.86 if tgt_l_c[1] >= oy_w else -0.86)
                            nx_w = ox_w + ux_w * 2.45
                            ny_w = max(-30.0, min(30.0, oy_w + uy_w * 2.45))
                            if abs(goal_x - nx_w) < 5.8:
                                nx_w = goal_x - 5.8 * direction
                            tgt_l_c = (round(nx_w, 2), round(ny_w, 2))
                            tx_s, ty_s = pitch.logical_to_screen(tgt_l_c[0], tgt_l_c[1])
                            break
                    if not too_close_w:
                        break
            if _end_collision(tx_s, ty_s, idx, tgt_l_c):
                return False
            _register_end_pos(idx, tx_s, ty_s, tgt_l_c)

            jdx = round(tx_s - (p["sx"] + trk.off[0]), 2)
            jdy = round(ty_s - (p["sy"] + trk.off[1]), 2)
            dist_px = math.hypot(jdx, jdy)
            min_jog_px = 14.0 if playbook_type == "corner" else 42.0
            if not prefer_fast_run and dist_px < min_jog_px:
                return False
            if playbook_type == "corner" and _end_collision(tx_s, ty_s, idx):
                return False

            move_view = resolve_actor_view_from_vectors(
                pos_start=trk.pos_l,
                pos_end=tgt_l_c,
                camera_view=view_id,
                coord_system="logical",
                fallback_view=idle_view,
                use_eight_way=True,
            )
            if prefer_fast_run:
                trk.run_to(t_start_j, tgt_l_c, speed_mps, t_latest_end=t_end_j, run_action_override="fast_run")
                return True

            if not has_rendered_action_sprite(project_root, p["club"], p["kit"], p["pid"], "jog", view=move_view, face_mode=eff_face_mode):
                return False

            if t_start_j > trk.t + 0.05:
                trk.hold_until(t_start_j)
            actual_dur = round(max(0.35, t_end_j - trk.t), 3)
            trk._prev_l = trk.pos_l
            trk.pos_l = tgt_l_c
            trk.view = move_view
            trk._append("jog", actual_dur, move_view, dx=jdx, dy=jdy, loop=True, start_frame=1 + ((idx * 7) % 18))
            return True

        # Phase B: Reaktion auf den Schuss / die Flanke / Konter / Ecke
        if is_cross_scene and role == "attacker" and slot.get("cross_runner", False):
            # Einziger Angreifer, der mit der Flanke in den Strafraum startet
            shift = slot.get("shift_vector_m", {"dx": -3.2, "dy": 0.0})
            run_depth = max(4.0, abs(float(shift.get("dx", -3.2))) * 2.0)
            tgt = (p["pos_l"][0] + direction * run_depth, p["pos_l"][1] + float(shift.get("dy", 0.0)))
            trk.run_to(t_kick + _hash_jitter(seed, 0.02, 0.10), tgt, track_speed, t_latest_end=t_contact)
            trk.hold_until(min(t_goal, total_duration), look_target=flight_look)
        elif is_cross_scene and role == "defender" and p["is_line"]:
            t_react = t_kick + _hash_jitter(seed, 0.10, 0.28)
            if idx == marker_idx and striker_contact_l:
                # Manndecker begleitet den Striker zurueck (torseitig, ballabgewandte Schulter)
                tgt = (striker_contact_l[0] + direction * 0.6, striker_contact_l[1] - ball_side_sign * 1.4)
                trk.run_to(t_react, tgt, track_speed + 0.4, t_latest_end=t_contact + 0.1)
            else:
                # Gesamte Abwehrkette faellt mit dem Flankenball geschlossen Richtung Tor zurueck
                depth = _hash_jitter(seed, 3.2, 5.5)
                tgt = (p["pos_l"][0] + direction * depth, p["pos_l"][1] * 0.92)
                trk.run_to(t_react, tgt, track_speed, t_latest_end=t_contact + 0.3)
            trk.hold_until(min(t_goal, total_duration), look_target=flight_look)
        elif is_penalty_scene:
            # Nach Schussabgabe (t_kick): Kurzer, dynamischer Sprint Richtung Tor in den Sechzehner
            # (Nachschuss-/Klaerungslauf aller Akteure, gestaffelt nach menschlicher Reaktionszeit)
            t_react = t_kick + _hash_jitter(seed + "#pen_react", 0.04, 0.16)
            shift = slot.get("shift_vector_m", {"dx": -3.5, "dy": 0.0})
            run_depth = _hash_jitter(seed + "#pen_depth", 2.8, 3.8)
            tgt = (p["pos_l"][0] + direction * run_depth, p["pos_l"][1] * 0.85 + float(shift.get("dy", 0.0)) * 0.3)
            trk.run_to(t_react, tgt, track_speed, t_latest_end=min(t_goal + 0.25, total_duration - 1.2))
            trk.running = False
        elif is_counter_scene and min(t_goal, total_duration) >= 0.45:
            # Paket H2.6 Konter-Modus:
            # - Die 1-2 ballnächsten Verteidiger nutzen aktives `jockey_defend` mit Blick zum Ball/Schützen
            #   und verzögern rückwärts/seitlich Richtung eigener Strafraum (Welt-Meter -> 100 % Front/Side-Parität!).
            # - Der ballfernste Verteidiger sprintet im `fast_run` zur Absicherung mit; Angreifer rücken im `jog` nach.
            shift_m = slot.get("shift_m") or (-7.0 * direction, 0.0)
            move_mode = str(slot.get("move_mode", "fast_run"))
            t_cnt_start = _hash_jitter(seed + "#cnt", 0.06, 0.22)
            t_cnt_end = round(min(t_goal, total_duration - 0.5), 3)
            if move_mode == "jockey_defend" and role == "defender":
                ref_ball_cnt = unified_plan["shot_l"] if unified_plan else ball_l
                jock_view = resolve_actor_view_from_vectors(
                    pos_start=p["pos_l"],
                    pos_end=p["pos_l"],
                    camera_view=view_id,
                    look_at_pos=ref_ball_cnt,
                    coord_system="logical",
                    fallback_view=idle_view,
                    use_eight_way=True,
                )
                if has_rendered_action_sprite(project_root, p["club"], p["kit"], p["pid"], "jockey_defend", view=jock_view, face_mode=eff_face_mode):
                    dur_j = round(max(0.45, t_cnt_end - trk.t), 3)
                    raw_tx = p["pos_l"][0] + float(shift_m[0])
                    raw_ty = max(-28.0, min(28.0, p["pos_l"][1] + float(shift_m[1])))
                    if abs(goal_x - raw_tx) < 6.5:
                        raw_tx = goal_x - 6.5 * direction
                    dl_j = math.hypot(raw_tx - p["pos_l"][0], raw_ty - p["pos_l"][1])
                    max_j_m = dur_j * 3.6
                    if dl_j > max_j_m and dl_j > 1e-3:
                        u_j = max_j_m / dl_j
                        raw_tx = p["pos_l"][0] + (raw_tx - p["pos_l"][0]) * u_j
                        raw_ty = p["pos_l"][1] + (raw_ty - p["pos_l"][1]) * u_j
                    tgt_l_j = (round(raw_tx, 2), round(raw_ty, 2))
                    tx_j, ty_j = pitch.logical_to_screen(tgt_l_j[0], tgt_l_j[1])
                    jdx = round(tx_j - p["sx"], 2)
                    jdy = round(ty_j - p["sy"], 2)
                    trk._prev_l = trk.pos_l
                    trk.pos_l = tgt_l_j
                    trk.view = jock_view
                    trk._append(
                        "jockey_defend",
                        dur_j,
                        jock_view,
                        dx=jdx,
                        dy=jdy,
                        loop=True,
                        start_frame=1 + ((idx * 9) % 16),
                    )
                    trk.hold_until(min(t_goal, total_duration), look_target=ref_ball_cnt)
                else:
                    did_move = _try_tactical_jog(t_cnt_start, t_cnt_end, shift_m, speed_mps=5.5, prefer_fast_run=True)
                    if not did_move:
                        trk.hold_until(t_cnt_end, look_target=flight_look)
            elif move_mode == "fast_run" and role == "defender":
                did_move = _try_tactical_jog(t_cnt_start, t_cnt_end, shift_m, speed_mps=6.0, prefer_fast_run=True)
                if not did_move:
                    trk.hold_until(t_cnt_end, look_target=flight_look)
                else:
                    trk.hold_until(min(t_goal, total_duration), look_target=goal_center_l)
            else:
                did_move = _try_tactical_jog(t_cnt_start, t_cnt_end, shift_m, speed_mps=4.0, prefer_fast_run=False)
                if not did_move:
                    trk.hold_until(t_cnt_end, look_target=flight_look)
                else:
                    trk.hold_until(min(t_goal, total_duration), look_target=goal_center_l)
        elif playbook_type == "corner" and min(t_goal, total_duration) >= t_kick + 0.45:
            # Paket H2 + H2.5 + H2.6 Ecken-Strafraum:
            # Segment 1: ruhiges idle mit Blick zur Eckfahne bis t_kick / Kopfball-Timing
            # Segment 2:
            #   - Kopfball-Störer (`is_aerial_challenger`): synchronisierte `header`-Sprung-Action bei `t_contact`
            #     (springt minimal zu spät hoch -> echtes Luftzweikampf-Gefühl ohne 4. Segment!)
            #   - Übrige Raum-/Manndecker: `jockey_defend` oder `jog`; bei Nachschuss rücken die 2 nächsten
            #     Verteidiger gezielt Richtung Abpraller-Zone nach!
            # Segment 3 (Phase C): raise_arms / disappointed -> strikt <= 3 Segmente & kein fast_run!
            _has_matchup_aerial = any(
                e.get("is_defender_matchup")
                and any(str(a.get("action_id") or "") == "header" for a in (e.get("actions") or []))
                for e in timeline.get("entities", [])
            )
            is_aerial_chal = bool(slot.get("is_aerial_challenger", False)) and not _has_matchup_aerial
            if is_aerial_chal:
                # Synchronisiere Sprung dynamisch auf t_contact aus SSOT header.json (+0.05s knapper Rückstand!)
                from engine.pipeline.core.action_library import get_action_metadata
                try:
                    _hdr_meta = get_action_metadata("header", project_root=project_root)
                except Exception:
                    _hdr_meta = {}
                _hdr_t = _hdr_meta.get("timing") or {}
                _hdr_fps = max(1.0, float(_hdr_t.get("fps", 30.0) or 30.0))
                _hdr_f_start = int(_hdr_t.get("frame_start", 1))
                _hdr_f_end = int(_hdr_t.get("frame_end", 35))
                _hdr_contact_f = int(_hdr_t.get("contact_frame", 20))
                _hdr_contact_sec = max(0.0, (_hdr_contact_f - _hdr_f_start) / _hdr_fps)
                _hdr_full_dur = round(max(0.30, (_hdr_f_end - _hdr_f_start + 1) / _hdr_fps), 3)
                _chal_lead_sec = max(0.25, round(_hdr_contact_sec - 0.05, 3))
                _chal_min_dur = round(min(_hdr_full_dur, max(0.45, _hdr_contact_sec + 0.25)), 3)

                t_hdr_ref = t_contact if (t_contact > t_kick + 0.3) else (t_kick + 1.35)
                # header.json nutzt HUB_IDLE -> HUB_IDLE ab frame_start=1 (keine bind_*-Brücken, kein künstlicher Start-Offset nötig)
                t_chal_start = round(max(0.25, min(t_goal - 0.45, t_hdr_ref - _chal_lead_sec)), 3)
                t_chal_end = round(min(t_goal, total_duration - 0.35), 3)
                chal_view = resolve_actor_view_from_vectors(
                    pos_start=p["pos_l"],
                    pos_end=p["pos_l"],
                    camera_view=view_id,
                    look_at_pos=goal_center_l,
                    coord_system="logical",
                    fallback_view=idle_view,
                    use_eight_way=True,
                )
                if has_rendered_action_sprite(project_root, p["club"], p["kit"], p["pid"], "header", view=chal_view, face_mode=eff_face_mode):
                    trk.hold_until(t_chal_start)
                    dur_chal = round(max(_chal_min_dur, min(_hdr_full_dur, t_chal_end - trk.t)), 3)
                    # Leichter Einrück-Schritt Richtung Kopfball-Spot (~0.65 m)
                    hdr_l = unified_plan["shot_l"] if unified_plan else flight_look
                    vx_h = hdr_l[0] - p["pos_l"][0]
                    vy_h = hdr_l[1] - p["pos_l"][1]
                    dh = math.hypot(vx_h, vy_h)
                    cdx, cdy = 0.0, 0.0
                    if dh > 1.35:
                        step_h = min(0.65, dh - 1.15)
                        tgt_h = (round(p["pos_l"][0] + vx_h / dh * step_h, 2), round(p["pos_l"][1] + vy_h / dh * step_h, 2))
                        thx, thy = pitch.logical_to_screen(tgt_h[0], tgt_h[1])
                        cdx = round(max(-34.0, min(34.0, thx - p["sx"])), 2)
                        cdy = round(max(-22.0, min(22.0, thy - p["sy"])), 2)
                        if playbook_type == "corner" and _end_collision(p["sx"] + cdx, p["sy"] + cdy, idx, tgt_h):
                            cdx, cdy = 0.0, 0.0
                        else:
                            trk.pos_l = tgt_h
                            _register_end_pos(idx, p["sx"] + cdx, p["sy"] + cdy, tgt_h)
                    trk.view = chal_view
                    trk._append("header", dur_chal, chal_view, dx=cdx, dy=cdy, loop=False)
                else:
                    trk.hold_until(t_chal_end, look_target=flight_look)
            else:
                t_cor_move_start = round(max(0.25, min(t_goal - 0.45, t_kick + _hash_jitter(seed + "#cor_mv", 0.05, 0.26))), 3)
                t_cor_move_end = round(min(t_goal, total_duration - 0.35), 3)
                trk.hold_until(t_cor_move_start)
                shift_m = slot.get("shift_m") or (-2.2 * direction, 0.0)
                is_reb_presser = (idx in rebound_press_indices) and (corner_rebound_l is not None)
                if is_reb_presser and corner_rebound_l is not None:
                    rx, ry = corner_rebound_l
                    vx_r = rx - p["pos_l"][0]
                    vy_r = ry - p["pos_l"][1]
                    d_r = math.hypot(vx_r, vy_r)
                    if d_r > 1.85:
                        step_r = min(3.8, d_r - 1.65)
                        shift_m = (round(vx_r / d_r * step_r, 2), round(vy_r / d_r * step_r, 2))
                if idx in jockey_rank_by_placed:
                    j_rank = jockey_rank_by_placed[idx]
                    dur_jock = round(max(0.25, t_cor_move_end - trk.t), 3)
                    jock_look = corner_rebound_l if is_reb_presser and corner_rebound_l is not None else flight_look
                    jock_view = resolve_actor_view_from_vectors(
                        pos_start=trk.pos_l,
                        pos_end=trk.pos_l,
                        camera_view=view_id,
                        look_at_pos=jock_look,
                        coord_system="logical",
                        fallback_view=idle_view,
                        use_eight_way=True,
                    )
                    j_scale = 0.85 if is_reb_presser else 0.65
                    tgt_l_j = (
                        round(p["pos_l"][0] + float(shift_m[0]) * j_scale, 2),
                        round(p["pos_l"][1] + float(shift_m[1]) * j_scale, 2),
                    )
                    tx_j, ty_j = pitch.logical_to_screen(tgt_l_j[0], tgt_l_j[1])
                    j_cap_x = 68.0 if is_reb_presser else 42.0
                    j_cap_y = 44.0 if is_reb_presser else 28.0
                    jdx = round(max(-j_cap_x, min(j_cap_x, tx_j - p["sx"])), 2)
                    jdy = round(max(-j_cap_y, min(j_cap_y, ty_j - p["sy"])), 2)
                    if is_front and (p["sy"] + jdy < 726.0):
                        jdy = max(0.0, 726.0 - p["sy"])
                    if _end_collision(p["sx"] + jdx, p["sy"] + jdy, idx, tgt_l_j):
                        jdx, jdy = 0.0, 0.0
                    else:
                        trk.pos_l = tgt_l_j
                        _register_end_pos(idx, p["sx"] + jdx, p["sy"] + jdy, tgt_l_j)
                    trk.view = jock_view
                    trk._append(
                        "jockey_defend",
                        dur_jock,
                        jock_view,
                        dx=jdx,
                        dy=jdy,
                        loop=True,
                        start_frame=1 if j_rank == 0 else 10,
                    )
                else:
                    did_jog = _try_tactical_jog(
                        t_cor_move_start,
                        t_cor_move_end,
                        shift_m,
                        speed_mps=2.8 if is_reb_presser else 2.4,
                        prefer_fast_run=False,
                        allow_rebound_close=is_reb_presser,
                    )
                    if not did_jog:
                        trk.hold_until(
                            t_cor_move_end,
                            look_target=(corner_rebound_l if is_reb_presser and corner_rebound_l is not None else flight_look),
                        )
        elif idx in jockey_rank_by_placed and min(t_goal, total_duration) >= 0.30:
            # Lebendiges Jockey-Verteidigen exakt bis t_goal (danach sauber auf idle/disappointed auflösen!)
            j_rank = jockey_rank_by_placed[idx]
            dur_jock = round(min(t_goal, total_duration), 3)
            goal_s = pitch.logical_to_screen(goal_center_l[0], goal_center_l[1])
            bx, by = ball_sx - p["sx"], ball_sy - p["sy"]
            bn = max(1e-3, math.hypot(bx, by))
            gx, gy = goal_s[0] - p["sx"], goal_s[1] - p["sy"]
            gn = max(1e-3, math.hypot(gx, gy))
            vx = 0.65 * (bx / bn) + (0.35 if j_rank == 0 else -0.20) * (gx / gn)
            vy = 0.45 * (by / bn) + 0.30 * (gy / gn)
            vn = max(1e-3, math.hypot(vx, vy))
            jdx, jdy = 0.0, 0.0
            cand_dirs = [
                (vx / vn, vy / vn),
                (gx / gn, gy / gn),
                (0.75 * (gx / gn) + 0.35 * (bx / bn), 0.75 * (gy / gn) - 0.35 * (by / bn)),
            ]
            for dvx, dvy in cand_dirs:
                dvn = max(1e-3, math.hypot(dvx, dvy))
                for mag in (60.0 if j_rank == 0 else 68.0, 44.0, 28.0):
                    cx = p["sx"] + (dvx / dvn) * mag
                    cy = p["sy"] + (dvy / dvn) * mag
                    if is_front and cy < 758.0:
                        cy = max(p["sy"], 758.0)
                    if _min_corridor_dist(cx, cy, corridor_segments) < min_corridor_px:
                        continue
                    if any(math.hypot(cx - bx_z, cy - by_z) < br_z for bx_z, by_z, br_z in block_exclusion_zones):
                        continue
                    jdx, jdy = round(cx - p["sx"], 2), round(cy - p["sy"], 2)
                    break
                if jdx != 0.0 or jdy != 0.0:
                    break
            if jdx == 0.0 and jdy == 0.0:
                shift_m = slot.get("shift_m") or (-2.5 * direction, 0.0)
                did_fb = _try_tactical_jog(0.05, dur_jock, shift_m, speed_mps=4.6, prefer_fast_run=False)
                if not did_fb:
                    did_fb = _try_tactical_jog(0.05, dur_jock, (shift_m[0], 0.0), speed_mps=4.6, prefer_fast_run=False, allow_rebound_close=True)
                if not did_fb:
                    trk.hold_until(dur_jock, look_target=flight_look)
            else:
                trk._append(
                    "jockey_defend",
                    dur_jock,
                    idle_view,
                    dx=jdx,
                    dy=jdy,
                    loop=True,
                    start_frame=1 if j_rank == 0 else 10,
                )
        elif playbook_type == "open_play" and min(t_goal, total_duration) >= 0.45:
            # Paket H2 Open Play: Restliche Abwehrkette & mitlaufende Angreifer verschieben
            # geschlossen im jog Richtung Ball-/Schusskorridor (anti-treadmill >= 42px geprüft!).
            shift_m = slot.get("shift_m") or (-2.5 * direction, 0.0)
            t_op_start = round(_hash_jitter(seed + "#op_mv", 0.06, 0.25), 3)
            t_op_end = round(min(t_goal, total_duration - 0.3), 3)
            did_jog = _try_tactical_jog(t_op_start, t_op_end, shift_m, speed_mps=4.6, prefer_fast_run=False)
            if not did_jog:
                trk.hold_until(t_op_end, look_target=flight_look)
        else:
            trk.hold_until(min(t_goal, total_duration))

        # Phase C: Reaktion auf Tor / kein Tor (zeitlich gestaffelt, direkt aus dem Stand / Auslauf)
        if playbook_type == "corner":
            # Bei Ecken direkt an Segment 2 anschliessen, damit len(actions) <= 3 garantiert bleibt
            t_react_goal = trk.t
        else:
            t_react_goal = round(max(trk.t, min(total_duration - 0.4, t_goal + _hash_jitter(seed + "#goal", 0.22, 0.85))), 3)
        react_look = celeb_l or goal_center_l
        if is_penalty_scene:
            # Spezifisches Penalty-Outcome (kein 0.93s run_to_idle-Einfrieren auf Zwischenframe!):
            # Nach kurzem Nachlaufen direkt sauber in geloopte End-Pose (celebrate / idle).
            trk.running = False
            t_react_outcome = round(max(trk.t, min(total_duration - 0.35, t_goal + _hash_jitter(seed + "#pen_out", 0.12, 0.45))), 3)
            if is_goal:
                if role == "attacker":
                    trk.finish("celebrate", t_react_outcome, total_duration, look_target=react_look)
                else:
                    trk.finish("idle", t_react_outcome, total_duration, look_target=goal_center_l)
            else:
                if role == "defender":
                    trk.finish("celebrate", t_react_outcome, total_duration, look_target=goal_center_l)
                else:
                    trk.finish("idle", t_react_outcome, total_duration, look_target=goal_center_l)
        elif is_goal and role == "attacker":
            trk.finish("raise_arms", t_react_goal, total_duration, look_target=react_look)
        elif is_goal:
            trk.finish("disappointed", t_react_goal, total_duration, look_target=goal_center_l)
        elif role == "attacker":
            trk.finish("disappointed", t_react_goal, total_duration, look_target=goal_center_l)
        else:
            trk.finish("idle", t_react_goal, total_duration, look_target=ball_l)

        # Z-Index & Tiefe
        occupied_end_screen_pts[_hero_cnt_for_end + idx] = (round(p["sx"] + trk.off[0], 2), round(p["sy"] + trk.off[1], 2))
        safe_sx, safe_sy = p["sx"], p["sy"]
        scale_mul = get_player_scale(safe_sy, bg_ctx)
        if is_side_view:
            far_post_y = min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0])
            z_idx = round((1500.0 if safe_sy < far_post_y else 3200.0) + safe_sy * 0.1, 2)
        else:
            z_idx = round(2000.0 + safe_sy * 0.5, 2)

        smoothed_actions = _smooth_ambient_action_views(
            trk.actions,
            allow_split=(playbook_type != "corner"),
        )
        trk.actions = smoothed_actions
        eff_init_view = str(smoothed_actions[0].get("view") or idle_view) if smoothed_actions else idle_view

        ent_id = f"player_ambient_{role}_{idx + 1}"
        p["entity_id"] = ent_id
        timeline.setdefault("entities", []).append({
            "entity_id": ent_id,
            "entity_type": "player",
            "player_id": p["pid"],
            "club_id": p["club"],
            "kit_id": p["kit"],
            "view": eff_init_view,
            "spawn_offset": {"x": round(safe_sx, 2), "y": round(safe_sy, 2)},
            "scale_mul": round(scale_mul, 3),
            "z_index": z_idx,
            "use_projection_scale": True,
            "is_ambient": True,
            "actions": smoothed_actions,
        })

        if playbook_type == "open_play" and not use_shared_goal_review_ambients:
            cur_sx_w, cur_sy_w = float(safe_sx), float(safe_sy)
            cur_lx_w, cur_ly_w = pitch.screen_to_logical(cur_sx_w, cur_sy_w)
            world_segs = []
            for act in trk.actions:
                t0_a = float(act.get("t_start", 0.0))
                dur_a = float(act.get("duration_sec", 0.05))
                t1_a = round(t0_a + dur_a, 3)
                rts_a = act.get("routes") or []
                dx_a = float(rts_a[-1].get("x", 0.0)) if rts_a else 0.0
                dy_a = float(rts_a[-1].get("y", 0.0)) if rts_a else 0.0
                end_sx_w = cur_sx_w + dx_a
                end_sy_w = cur_sy_w + dy_a
                end_lx_w, end_ly_w = pitch.screen_to_logical(end_sx_w, end_sy_w)
                waypoints_w = None
                if dur_a > 0.35 and math.hypot(dx_a, dy_a) > 4.0:
                    n_wp = max(2, int(math.ceil(dur_a / 0.25)))
                    waypoints_w = []
                    for wi in range(n_wp + 1):
                        wf = wi / n_wp
                        wsx = cur_sx_w + dx_a * wf
                        wsy = cur_sy_w + dy_a * wf
                        wlx, wly = pitch.screen_to_logical(wsx, wsy)
                        waypoints_w.append({
                            "t": round(t0_a + dur_a * wf, 3),
                            "lx": round(float(wlx), 3),
                            "ly": round(float(wly), 3),
                        })
                world_segs.append({
                    "t_start": round(t0_a, 3),
                    "t_end": t1_a,
                    "start_lx": round(float(cur_lx_w), 3),
                    "start_ly": round(float(cur_ly_w), 3),
                    "end_lx": round(float(end_lx_w), 3),
                    "end_ly": round(float(end_ly_w), 3),
                    "action_id": str(act.get("action_id", "idle")),
                    "loop_allowed": bool(act.get("loop_allowed", False)),
                    "start_frame": act.get("start_frame"),
                    **({"waypoints": waypoints_w} if waypoints_w else {}),
                })
                cur_sx_w, cur_sy_w = end_sx_w, end_sy_w
                cur_lx_w, cur_ly_w = end_lx_w, end_ly_w
            p["world_segments"] = world_segs

    if shared_trajectory_items:
        idle_view = "CAM_front"
        t_kick_gr = float(goal_evt.get("t_shot") if goal_evt.get("t_shot") is not None else t_kick)
        win_start = max(0.0, t_kick_gr - 0.55)
        win_end = min(total_duration, t_goal + 0.65)
        is_front_away = bool(getattr(pitch, "is_front", False) and getattr(pitch, "is_away", False))

        def _gr_world_pt(lx_v: float, ly_v: float) -> Tuple[float, float]:
            if is_front_away and lx_v > 0.0:
                return -lx_v, -ly_v
            return lx_v, ly_v

        for t_idx, item in enumerate(shared_trajectory_items):
            ref_t_kick = float(item.get("ref_t_kick") if item.get("ref_t_kick") is not None else t_kick_gr)
            dt_shift = t_kick_gr - ref_t_kick
            shifted_segs = []
            for seg in item["segments"]:
                t0 = float(seg["t_start"]) + dt_shift
                t1 = float(seg["t_end"]) + dt_shift
                s_l = _gr_world_pt(float(seg["start_lx"]), float(seg["start_ly"]))
                e_l = _gr_world_pt(float(seg["end_lx"]), float(seg["end_ly"]))
                if t1 <= 0.0:
                    continue
                if t0 < 0.0:
                    alpha = (0.0 - t0) / max(1e-6, t1 - t0)
                    s_l = (s_l[0] + (e_l[0] - s_l[0]) * alpha, s_l[1] + (e_l[1] - s_l[1]) * alpha)
                    t0 = 0.0
                if t0 >= total_duration:
                    break
                if t1 > total_duration:
                    alpha = (total_duration - t0) / max(1e-6, t1 - t0)
                    e_l = (s_l[0] + (e_l[0] - s_l[0]) * alpha, s_l[1] + (e_l[1] - s_l[1]) * alpha)
                    t1 = total_duration
                if t1 - t0 < 0.02:
                    continue
                wps_shifted = None
                if isinstance(seg.get("waypoints"), list) and len(seg["waypoints"]) >= 2:
                    wps_shifted = []
                    for wp in seg["waypoints"]:
                        wt = float(wp["t"]) + dt_shift
                        wl = _gr_world_pt(float(wp["lx"]), float(wp["ly"]))
                        if 0.0 <= wt <= total_duration:
                            wps_shifted.append((wt, wl))
                    if not wps_shifted or wps_shifted[0][0] > t0 + 0.01:
                        wps_shifted.insert(0, (t0, s_l))
                    if wps_shifted[-1][0] < t1 - 0.01:
                        wps_shifted.append((t1, e_l))
                shifted_segs.append({
                    "t0": round(t0, 3),
                    "t1": round(t1, 3),
                    "s_l": s_l,
                    "e_l": e_l,
                    "action_id": str(seg.get("action_id", "idle")),
                    "loop_allowed": bool(seg.get("loop_allowed", False)),
                    "start_frame": seg.get("start_frame"),
                    "waypoints": wps_shifted,
                })

            if not shifted_segs:
                continue

            if shifted_segs[0]["t0"] > 0.02:
                shifted_segs.insert(0, {
                    "t0": 0.0,
                    "t1": shifted_segs[0]["t0"],
                    "s_l": shifted_segs[0]["s_l"],
                    "e_l": shifted_segs[0]["s_l"],
                    "action_id": "idle",
                    "loop_allowed": True,
                    "start_frame": None,
                })

            if shifted_segs[-1]["t1"] < total_duration - 0.02:
                last_s = shifted_segs[-1]
                if last_s["action_id"] in ("idle", "raise_arms", "disappointed"):
                    last_s["t1"] = round(total_duration, 3)
                else:
                    shifted_segs.append({
                        "t0": last_s["t1"],
                        "t1": round(total_duration, 3),
                        "s_l": last_s["e_l"],
                        "e_l": last_s["e_l"],
                        "action_id": "idle",
                        "loop_allowed": True,
                        "start_frame": None,
                    })

            # Visibility check across Act-3 trim window
            visible_in_window = False
            for s in shifted_segs:
                if s["t1"] < win_start or s["t0"] > win_end:
                    continue
                for pt_l in (s["s_l"], s["e_l"]):
                    psx, psy = pitch.logical_to_screen(pt_l[0], pt_l[1])
                    if 40.0 <= psx <= 2520.0 and 560.0 <= psy <= 1435.0:
                        visible_in_window = True
                        break
                if visible_in_window:
                    break
            if not visible_in_window:
                continue

            sx_init, sy_init = pitch.logical_to_screen(shifted_segs[0]["s_l"][0], shifted_segs[0]["s_l"][1])
            actions_out: List[Dict[str, Any]] = []
            for s in shifted_segs:
                sx0, sy0 = pitch.logical_to_screen(s["s_l"][0], s["s_l"][1])
                sx1, sy1 = pitch.logical_to_screen(s["e_l"][0], s["e_l"][1])
                dx_px = round(sx1 - sx0, 2)
                dy_px = round(sy1 - sy0, 2)
                dist_px = math.hypot(dx_px, dy_px)
                dur_s = round(max(0.05, s["t1"] - s["t0"]), 3)
                aid_s = s["action_id"]
                if aid_s in ("jog", "fast_run", "run", "run_to_idle", "jockey_defend") and dist_px > 4.0:
                    seg_view = resolve_actor_view_from_vectors(
                        pos_start=(sx0, sy0),
                        pos_end=(sx1, sy1),
                        camera_view=view_id,
                        coord_system="screen",
                        fallback_view=idle_view,
                        use_eight_way=True,
                    )
                else:
                    look_l = ball_l if s["t0"] < t_kick_gr else goal_center_l
                    lk_sx, lk_sy = pitch.logical_to_screen(look_l[0], look_l[1])
                    seg_view = resolve_actor_view_from_vectors(
                        pos_start=(sx0, sy0),
                        pos_end=(sx0, sy0),
                        camera_view=view_id,
                        look_at_pos=(lk_sx, lk_sy),
                        coord_system="screen",
                        fallback_view=idle_view,
                        use_eight_way=True,
                    )
                if s.get("waypoints") and len(s["waypoints"]) >= 2 and dist_px > 4.0:
                    route_pts_s = []
                    for wt, wl in s["waypoints"]:
                        wsx, wsy = pitch.logical_to_screen(wl[0], wl[1])
                        route_pts_s.append({
                            "t": round(max(0.0, min(dur_s, wt - s["t0"])), 4),
                            "x": round(wsx - sx0, 2),
                            "y": round(wsy - sy0, 2),
                        })
                    route_pts_s[0]["t"] = 0.0
                    route_pts_s[0]["x"] = 0.0
                    route_pts_s[0]["y"] = 0.0
                else:
                    n_sub = max(1, int(math.ceil(dur_s / 0.25))) if dist_px > 4.0 else 1
                    route_pts_s = [{"t": 0.0, "x": 0.0, "y": 0.0}]
                    for sub_i in range(1, n_sub + 1):
                        frac = sub_i / n_sub
                        wlx = s["s_l"][0] + (s["e_l"][0] - s["s_l"][0]) * frac
                        wly = s["s_l"][1] + (s["e_l"][1] - s["s_l"][1]) * frac
                        wsx, wsy = pitch.logical_to_screen(wlx, wly)
                        route_pts_s.append({
                            "t": round(dur_s * frac, 4),
                            "x": round(wsx - sx0, 2),
                            "y": round(wsy - sy0, 2),
                        })
                act_d: Dict[str, Any] = {
                    "action_id": aid_s,
                    "duration_sec": dur_s,
                    "view": seg_view,
                    "t_start": round(s["t0"], 3),
                    "loop_allowed": s["loop_allowed"],
                    "routes": route_pts_s,
                }
                if s.get("start_frame") is not None:
                    act_d["start_frame"] = int(s["start_frame"])
                actions_out.append(act_d)

            actions_out = _smooth_ambient_action_views(actions_out, allow_split=True)
            role_s = str(item.get("role") or "defender")
            ent_id_s = str(item.get("entity_id") or f"player_ambient_{role_s}_{t_idx + 1}")
            scale_mul_s = get_player_scale(sy_init, bg_ctx)
            z_idx_s = round(2000.0 + sy_init * 0.5, 2)
            timeline.setdefault("entities", []).append({
                "entity_id": ent_id_s,
                "entity_type": "player",
                "player_id": str(item.get("pid") or f"ambient_{t_idx + 1}"),
                "club_id": str(item.get("club") or def_club),
                "kit_id": str(item.get("kit") or def_kit),
                "view": actions_out[0]["view"] if actions_out else idle_view,
                "spawn_offset": {"x": round(sx_init, 2), "y": round(sy_init, 2)},
                "scale_mul": round(scale_mul_s, 3),
                "z_index": z_idx_s,
                "use_projection_scale": True,
                "is_ambient": True,
                "actions": actions_out,
            })

    _ref_t_kick_val = round(float(goal_evt.get("t_shot") if goal_evt.get("t_shot") is not None else t_kick), 3)
    timeline["ambient_world_plan"] = [
        {
            "entity_id": p.get("entity_id"),
            "pid": str(p["pid"]),
            "club": str(p["club"]),
            "kit": str(p["kit"]),
            "role": str(p["role"]),
            "lx": float(p["pos_l"][0]),
            "ly": float(p["pos_l"][1]),
            "is_line": bool(p["is_line"]),
            "slot": dict(p.get("slot") or {}),
            **({"segments": p["world_segments"], "ref_t_kick": _ref_t_kick_val, "ref_t_goal": round(float(t_goal), 3)} if p.get("world_segments") else {}),
        }
        for p in placed
    ]

    return timeline
