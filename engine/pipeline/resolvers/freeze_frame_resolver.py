# engine/pipeline/resolvers/freeze_frame_resolver.py
"""
StatsBomb 360 Freeze-Frame Playmobil-Resolver.
Architecture Standard: SSOT, Bipartite Hungarian Matching (scipy.optimize.linear_sum_assignment),
Physical Realism Gates (Max-Speed 9.5 m/s, Zero Pop-In/Drop-Out),
Anti-Moonwalk Locomotion Pacing (Stand-Deadzone < 1.2m, Stride-Paced fast_run dist / 5.8),
Position-True Tactical Roster Mapping, Dynamic Painter's Z-Sorting, and Corridor Exclusion.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from pipeline.core.event_ingest import map_coordinates_to_logical
from pipeline.core.vector_math import resolve_actor_view_from_vectors
from pipeline.physics.player_physics import get_player_scale
from pipeline.resolvers.ambient_actors import (
    _get_ready_outfield_players,
    _extract_corridor_segments,
    _enforce_corridor_exclusion,
    _point_to_segment_distance,
    _hash_jitter,
)

# SSOT Physical Constants
MAX_SPEED_MPS = 9.5          # Maximum human sprint speed (~34.2 km/h)
STRIDE_SPEED_MPS = 5.8       # Natural fast_run stride frequency speed (~20.8 km/h)
STAND_DEADZONE_M = 1.2       # Below 1.2m displacement -> 0.0px drift, pure idle with 8-way ball facing
MIN_RUN_SPEED_MPS = 3.2      # Minimum speed for fast_run (no slow gliding)
MIN_CORRIDOR_CLEARANCE_M = 1.6  # Separation to ball, hero runners, and scorer celebration


def _dist_2d(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def extract_freeze_frame_snapshots(
    playbook: Any,
    coord_system: str = "statsbomb_120_80",
    target_goal_side: str = "home",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float, float]:
    """
    Extracts t0 and t1 freeze frame snapshot player lists in OverTurbo logical meters (lx, ly).
    Supports all playbook input variants:
      - playbook.freeze_frame_t0 & playbook.freeze_frame_t1
      - playbook.freeze_frames = [{"t": t0, "players": [...]}, {"t": t1, "players": [...]}] or [ff0, ff1]
      - playbook.freeze_frame (single snapshot or dictionary)
    """
    ff_raw_t0: Optional[List[Dict[str, Any]]] = None
    ff_raw_t1: Optional[List[Dict[str, Any]]] = None
    t0: float = 0.45
    t1: float = 1.78

    # 1. Direct explicit snapshot fields
    if getattr(playbook, "freeze_frame_t0", None) is not None:
        ff_raw_t0 = getattr(playbook, "freeze_frame_t0")
    if getattr(playbook, "freeze_frame_t1", None) is not None:
        ff_raw_t1 = getattr(playbook, "freeze_frame_t1")

    # 2. Sequence list freeze_frames
    ff_list = getattr(playbook, "freeze_frames", None)
    if isinstance(ff_list, list) and len(ff_list) >= 2:
        item0 = ff_list[0]
        item1 = ff_list[1]
        if isinstance(item0, dict) and "players" in item0:
            ff_raw_t0 = item0.get("players", [])
            t0 = float(item0.get("t", t0))
        elif isinstance(item0, dict) and "freeze_frame" in item0:
            ff_raw_t0 = item0.get("freeze_frame", [])
            t0 = float(item0.get("t", t0))
        elif isinstance(item0, list):
            ff_raw_t0 = item0

        if isinstance(item1, dict) and "players" in item1:
            ff_raw_t1 = item1.get("players", [])
            t1 = float(item1.get("t", t1))
        elif isinstance(item1, dict) and "freeze_frame" in item1:
            ff_raw_t1 = item1.get("freeze_frame", [])
            t1 = float(item1.get("t", t1))
        elif isinstance(item1, list):
            ff_raw_t1 = item1

    # 3. Fallback to single freeze_frame attribute
    if ff_raw_t0 is None and getattr(playbook, "freeze_frame", None) is not None:
        raw_ff = getattr(playbook, "freeze_frame")
        if isinstance(raw_ff, list):
            ff_raw_t0 = raw_ff
            ff_raw_t1 = raw_ff

    # Dictionary access fallback if playbook is a dict
    if isinstance(playbook, dict):
        if ff_raw_t0 is None:
            ff_raw_t0 = playbook.get("freeze_frame_t0") or playbook.get("freeze_frame")
        if ff_raw_t1 is None:
            ff_raw_t1 = playbook.get("freeze_frame_t1") or playbook.get("freeze_frame")
        if isinstance(playbook.get("freeze_frames"), list) and len(playbook["freeze_frames"]) >= 2:
            f0 = playbook["freeze_frames"][0]
            f1 = playbook["freeze_frames"][1]
            ff_raw_t0 = f0.get("players", f0.get("freeze_frame", f0)) if isinstance(f0, dict) else f0
            ff_raw_t1 = f1.get("players", f1.get("freeze_frame", f1)) if isinstance(f1, dict) else f1
            if isinstance(f0, dict) and "t" in f0:
                t0 = float(f0["t"])
            if isinstance(f1, dict) and "t" in f1:
                t1 = float(f1["t"])

    # Collect known hero player IDs and logical positions to filter out duplicate ambient clones
    hero_pids: Set[str] = set()
    hero_locs: List[Tuple[float, float]] = []

    cast_obj = getattr(playbook, "cast", None) or (playbook.get("cast") if isinstance(playbook, dict) else None)
    if cast_obj:
        if isinstance(cast_obj, dict):
            for k, v in cast_obj.items():
                if isinstance(v, list):
                    for vi in v:
                        if vi:
                            hero_pids.add(str(vi).lower())
                elif v:
                    hero_pids.add(str(v).lower())
        else:
            for attr in ("shooter", "striker", "passer", "kicker", "gk", "defender", "wall"):
                v = getattr(cast_obj, attr, None)
                if isinstance(v, list):
                    for vi in v:
                        if vi:
                            hero_pids.add(str(vi).lower())
                elif v:
                    hero_pids.add(str(v).lower())

    pb_steps = getattr(playbook, "steps", None) or (playbook.get("steps") if isinstance(playbook, dict) else None)
    if pb_steps:
        for st in pb_steps:
            st_actor = getattr(st, "actor", None) or (st.get("actor") if isinstance(st, dict) else None)
            st_sec = getattr(st, "secondary_actor", None) or (st.get("secondary_actor") if isinstance(st, dict) else None)
            if st_actor:
                hero_pids.add(str(st_actor).lower())
            if st_sec:
                hero_pids.add(str(st_sec).lower())
            
            for pos_attr in ("start_pos", "target_pos", "rebound_pos", "receiver_start_pos"):
                p_val = getattr(st, pos_attr, None) or (st.get(pos_attr) if isinstance(st, dict) else None)
                if p_val and len(p_val) >= 2:
                    hero_locs.append((float(p_val[0]), float(p_val[1])))

    def _parse_snapshot(raw_items: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        if not raw_items:
            return []
        parsed = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            # Filter out hero actor and keeper
            if item.get("actor") is True:
                continue
            if item.get("keeper") is True:
                continue
            pid = str(item.get("player_id", "")).lower()
            pname = str(item.get("player_name", "")).lower()
            if pid and any(hp in pid for hp in hero_pids):
                continue
            if pname and any(hp in pname for hp in hero_pids):
                continue

            loc = item.get("location")
            if not loc or len(loc) < 2:
                continue
            rx, ry = float(loc[0]), float(loc[1])
            lx, ly = map_coordinates_to_logical(rx, ry, coord_system=coord_system, target_goal_side=target_goal_side)
            
            # Distance filter: Skip if ambient point is within 1.8m of a known hero step position
            if any(_dist_2d((lx, ly), h_pos) <= 1.8 for h_pos in hero_locs):
                continue

            teammate = bool(item.get("teammate", False))
            parsed.append({
                "raw_loc": (rx, ry),
                "pos_l": (lx, ly),
                "teammate": teammate,
                "player_id": item.get("player_id"),
                "raw_item": item,
            })
        return parsed

    parsed_t0 = _parse_snapshot(ff_raw_t0)
    parsed_t1 = _parse_snapshot(ff_raw_t1)
    return parsed_t0, parsed_t1, t0, t1


def match_freeze_frames_hungarian(
    points_t0: List[Tuple[float, float]],
    points_t1: List[Tuple[float, float]],
    dt: float,
    max_speed_mps: float = MAX_SPEED_MPS,
) -> Tuple[List[Tuple[int, int]], List[int], List[int], Tuple[float, float]]:
    """
    Performs optimal bipartite Hungarian matching (minimal Euclidean distance)
    with strict physical Max-Speed-Gating (dist <= max_speed_mps * dt).
    Calculates average team displacement vector for zero pop-in extrapolation.
    Returns:
      (matched_pairs, unmatched_t0_indices, unmatched_t1_indices, mean_displacement_vector)
    """
    n0 = len(points_t0)
    n1 = len(points_t1)
    if n0 == 0 or n1 == 0:
        return [], list(range(n0)), list(range(n1)), (0.0, 0.0)

    # Cost matrix C[i, j] = Euclidean distance
    cost_matrix = np.zeros((n0, n1), dtype=np.float64)
    for i in range(n0):
        for j in range(n1):
            cost_matrix[i, j] = _dist_2d(points_t0[i], points_t1[j])

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    max_dist_allowed = max_speed_mps * max(0.1, dt)
    matched_pairs: List[Tuple[int, int]] = []
    matched_t0 = set()
    matched_t1 = set()
    displacements: List[Tuple[float, float]] = []

    for r, c in zip(row_ind, col_ind):
        dist = cost_matrix[r, c]
        if dist <= max_dist_allowed:
            matched_pairs.append((r, c))
            matched_t0.add(r)
            matched_t1.add(c)
            p0 = points_t0[r]
            p1 = points_t1[c]
            displacements.append((p1[0] - p0[0], p1[1] - p0[1]))

    unmatched_t0 = [i for i in range(n0) if i not in matched_t0]
    unmatched_t1 = [j for j in range(n1) if j not in matched_t1]

    if displacements:
        mean_dx = float(np.mean([d[0] for d in displacements]))
        mean_dy = float(np.mean([d[1] for d in displacements]))
        # Clamp team mean displacement to realistic tactical shift (<= 5.0m)
        mag = math.hypot(mean_dx, mean_dy)
        if mag > 5.0:
            scale = 5.0 / mag
            mean_dx *= scale
            mean_dy *= scale
        mean_disp = (round(mean_dx, 2), round(mean_dy, 2))
    else:
        mean_disp = (0.0, 0.0)

    return matched_pairs, unmatched_t0, unmatched_t1, mean_disp


def build_trajectories_with_zero_popin(
    snapshot_t0: List[Dict[str, Any]],
    snapshot_t1: List[Dict[str, Any]],
    dt: float,
    teammate: bool,
) -> List[Dict[str, Any]]:
    """
    Processes players for one team:
      1. Bipartite Hungarian matching
      2. Max-Speed-Gate rejection
      3. Zero Pop-In / Drop-Out extrapolation via team mean shift
    Returns unified list of trajectory dicts:
      {"p0_l": (lx, ly), "p1_l": (lx, ly), "teammate": bool, "explicit_pid": str or None}
    """
    pts0 = [p["pos_l"] for p in snapshot_t0]
    pts1 = [p["pos_l"] for p in snapshot_t1]

    pairs, un0, un1, mean_disp = match_freeze_frames_hungarian(pts0, pts1, dt)

    trajectories: List[Dict[str, Any]] = []

    # 1. Matched valid pairs
    for i, j in pairs:
        p0 = pts0[i]
        p1 = pts1[j]
        exp_id = snapshot_t0[i].get("player_id") or snapshot_t1[j].get("player_id")
        trajectories.append({
            "p0_l": p0,
            "p1_l": p1,
            "teammate": teammate,
            "explicit_pid": exp_id,
        })

    # 2. Points only in t1 -> Zero Pop-In backward extrapolation
    for j in un1:
        p1 = pts1[j]
        p0 = (
            round(max(-52.5, min(52.5, p1[0] - mean_disp[0])), 2),
            round(max(-34.0, min(34.0, p1[1] - mean_disp[1])), 2),
        )
        trajectories.append({
            "p0_l": p0,
            "p1_l": p1,
            "teammate": teammate,
            "explicit_pid": snapshot_t1[j].get("player_id"),
        })

    # 3. Points only in t0 -> Zero Drop-Out forward extrapolation
    for i in un0:
        p0 = pts0[i]
        p1 = (
            round(max(-52.5, min(52.5, p0[0] + mean_disp[0])), 2),
            round(max(-34.0, min(34.0, p0[1] + mean_disp[1])), 2),
        )
        trajectories.append({
            "p0_l": p0,
            "p1_l": p1,
            "teammate": teammate,
            "explicit_pid": snapshot_t0[i].get("player_id"),
        })

    return trajectories


def assign_tactical_roster(
    trajectories: List[Dict[str, Any]],
    club_id: str,
    kit_id: str,
    project_root: Path,
    used_player_ids: Set[str],
    is_teammate: bool,
) -> None:
    """
    Assigns ready players to trajectories according to pitch position and tactical role:
      - Deep central (|ly| < 10m, near goal) -> CBs
      - Wide lateral (|ly| >= 10m) -> Fullbacks / Wingers
      - Midfield / Half-space -> Midfielders / Attackers
    Ensures zero duplicate player IDs across heroes and ambient actors.
    """
    ready_pool = _get_ready_outfield_players(club_id, kit_id, project_root, role="defender" if not is_teammate else "attacker")
    avail_by_id = {pid: (c, k) for pid, c, k in ready_pool if pid not in used_player_ids}

    # Tactical Priority Order SSOT
    if not is_teammate:  # Defending team (e.g. VfB Stuttgart)
        cb_pref = ["chabot", "zagadou", "friedl", "pieper", "stark", "malatini", "rouault", "jeltsch", "hendriks"]
        wb_pref = ["mittelstaedt", "vagnoman", "deman", "agu", "weiser", "njinmah", "fuehrich", "leweling"]
        mf_pref = ["stiller", "karazor", "lynen", "regeer", "reis", "undav", "demirovic", "el_khannouss", "stage"]
    else:  # Attacking team (e.g. Werder Bremen)
        cb_pref = ["friedl", "pieper", "stark", "malatini", "chabot", "zagadou"]
        wb_pref = ["deman", "njinmah", "agu", "weiser", "mittelstaedt", "vagnoman", "grull"]
        mf_pref = ["lynen", "regeer", "reis", "stage", "stiller", "karazor", "topp", "undav"]

    for traj in trajectories:
        exp_id = traj.get("explicit_pid")
        if exp_id and exp_id in avail_by_id:
            c, k = avail_by_id[exp_id]
            traj["player_id"] = exp_id
            traj["club_id"] = c
            traj["kit_id"] = k
            used_player_ids.add(exp_id)
            del avail_by_id[exp_id]
            continue

        p0 = traj["p0_l"]
        p1 = traj["p1_l"]
        avg_lx = (p0[0] + p1[0]) / 2.0
        avg_ly = (p0[1] + p1[1]) / 2.0

        chosen_pid: Optional[str] = None
        # Deep central: |ly| < 10.0m and lx < -25.0m
        if abs(avg_ly) < 10.0 and avg_lx < -25.0:
            for cand in cb_pref:
                if cand in avail_by_id:
                    chosen_pid = cand
                    break
        elif abs(avg_ly) >= 10.0:  # Wide lateral
            for cand in wb_pref:
                if cand in avail_by_id:
                    chosen_pid = cand
                    break
        else:  # Midfield / Half-space
            for cand in mf_pref:
                if cand in avail_by_id:
                    chosen_pid = cand
                    break

        if not chosen_pid and avail_by_id:
            chosen_pid = next(iter(avail_by_id.keys()))

        if chosen_pid:
            c, k = avail_by_id[chosen_pid]
            traj["player_id"] = chosen_pid
            traj["club_id"] = c
            traj["kit_id"] = k
            used_player_ids.add(chosen_pid)
            del avail_by_id[chosen_pid]
        else:
            # Fallback safe player ID
            traj["player_id"] = f"{club_id}_field_{len(used_player_ids)}"
            traj["club_id"] = club_id
            traj["kit_id"] = kit_id


def enforce_freeze_frame_corridor_exclusion(
    trajectories: List[Dict[str, Any]],
    pitch: Any,
    corridor_segments: List[Tuple[float, float, float, float]],
    min_dist_m: float = MIN_CORRIDOR_CLEARANCE_M,
) -> None:
    """
    Guarantees No-Intersection Rule im logischen Meter-Raum (lx, ly):
    Spieler halten mindestens min_dist_m (1.4m) Sicherheitsabstand zu Ballflugbahn,
    Hero-Läufen und Jubelkorridor.
    Orthogonaler Verschiebungsvektor wird identisch auf P0 UND P1 angewendet.
    """
    if not corridor_segments:
        return

    # Segmente in den logischen Meter-Raum transformieren
    logical_segs = []
    for s_x0, s_y0, s_x1, s_y1 in corridor_segments:
        try:
            l0 = pitch.screen_to_logical(s_x0, s_y0)
            l1 = pitch.screen_to_logical(s_x1, s_y1)
            logical_segs.append((l0[0], l0[1], l1[0], l1[1]))
        except Exception:
            continue

    def _pt_to_seg(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> Tuple[float, float, float]:
        sdx, sdy = x1 - x0, y1 - y0
        sl2 = sdx * sdx + sdy * sdy
        if sl2 < 1e-6:
            return math.hypot(px - x0, py - y0), x0, y0
        u = max(0.0, min(1.0, ((px - x0) * sdx + (py - y0) * sdy) / sl2))
        cx, cy = x0 + u * sdx, y0 + u * sdy
        return math.hypot(px - cx, py - cy), cx, cy

    def _seg_to_seg_closest(
        ax0: float, ay0: float, ax1: float, ay1: float,
        bx0: float, by0: float, bx1: float, by1: float,
    ) -> Tuple[float, float, float, float, float]:
        """Return `(dist, pa_x, pa_y, pb_x, pb_y)` between segments A (p0->p1) and B (hero)."""
        # Exact intersection check first
        dax, day = ax1 - ax0, ay1 - ay0
        dbx, dby = bx1 - bx0, by1 - by0
        denom = dax * dby - day * dbx
        if abs(denom) > 1e-9:
            rx, ry = bx0 - ax0, by0 - ay0
            t_a = (rx * dby - ry * dbx) / denom
            t_b = (rx * day - ry * dax) / denom
            if 0.0 <= t_a <= 1.0 and 0.0 <= t_b <= 1.0:
                ix = ax0 + t_a * dax
                iy = ay0 + t_a * day
                return 0.0, ix, iy, ix, iy

        # Otherwise minimum distance occurs at one of the 4 endpoint-to-segment pairs
        cands = []
        d, cx, cy = _pt_to_seg(ax0, ay0, bx0, by0, bx1, by1)
        cands.append((d, ax0, ay0, cx, cy))
        d, cx, cy = _pt_to_seg(ax1, ay1, bx0, by0, bx1, by1)
        cands.append((d, ax1, ay1, cx, cy))
        d, cx, cy = _pt_to_seg(bx0, by0, ax0, ay0, ax1, ay1)
        cands.append((d, cx, cy, bx0, by0))
        d, cx, cy = _pt_to_seg(bx1, by1, ax0, ay0, ax1, ay1)
        cands.append((d, cx, cy, bx1, by1))
        return min(cands, key=lambda c: c[0])

    for traj in trajectories:
        p0_l = list(traj["p0_l"])
        p1_l = list(traj["p1_l"])

        for _ in range(4):
            push_dx = 0.0
            push_dy = 0.0
            for lx0, ly0, lx1, ly1 in logical_segs:
                dist, pax, pay, pbx, pby = _seg_to_seg_closest(
                    p0_l[0], p0_l[1], p1_l[0], p1_l[1],
                    lx0, ly0, lx1, ly1,
                )
                if dist < min_dist_m:
                    overlap = (min_dist_m - dist) + 0.15
                    if dist > 1e-4:
                        nx = (pax - pbx) / dist
                        ny = (pay - pby) / dist
                    else:
                        # Segment crosses hero line: push orthogonally away from hero segment
                        hdx, hdy = lx1 - lx0, ly1 - ly0
                        hlen = math.hypot(hdx, hdy)
                        if hlen > 1e-4:
                            nx, ny = -hdy / hlen, hdx / hlen
                        else:
                            nx, ny = 0.0, 1.0
                        mid_x = 0.5 * (p0_l[0] + p1_l[0])
                        mid_y = 0.5 * (p0_l[1] + p1_l[1])
                        if (mid_x - pbx) * nx + (mid_y - pby) * ny < 0.0:
                            nx, ny = -nx, -ny
                    push_dx += nx * overlap
                    push_dy += ny * overlap

            if abs(push_dx) <= 1e-4 and abs(push_dy) <= 1e-4:
                break
            p0_l[0] += push_dx
            p0_l[1] += push_dy
            p1_l[0] += push_dx
            p1_l[1] += push_dy

        traj["p0_l"] = (p0_l[0], p0_l[1])
        traj["p1_l"] = (p1_l[0], p1_l[1])

    for tr in trajectories:
        p0 = tr["p0_l"]
        p1 = tr["p1_l"]
        tr["p0_l"] = (
            round(max(-51.0, min(51.0, p0[0])), 2),
            round(max(-33.0, min(33.0, p0[1])), 2),
        )
        tr["p1_l"] = (
            round(max(-51.0, min(51.0, p1[0])), 2),
            round(max(-33.0, min(33.0, p1[1])), 2),
        )
        tr["s0"] = pitch.logical_to_screen(tr["p0_l"][0], tr["p0_l"][1])
        tr["s1"] = pitch.logical_to_screen(tr["p1_l"][0], tr["p1_l"][1])


def enforce_pairwise_actor_separation(
    trajectories: List[Dict[str, Any]],
    pitch: Any,
    min_dist_m: float = 2.4,
    min_lateral_y_m: float = 2.25,
    max_iters: int = 20,
) -> None:
    """
    Kanonische Strafraum-Entzerrung (Anti-Clustering) AUSSCHLIESSLICH im logischen Meter-Raum (lx, ly).
    Garantiert >= 2.4m Abstand zwischen allen Spielern und >= 2.25m laterale Staffelung.
    Wendet jeden Verschiebungsvektor (push_dx_l, push_dy_l) identisch auf P0 UND P1 an,
    sodass die interne Laufdistanz ||P1 - P0|| strikt invariant bleibt und niemals
    künstliche Zusatz-Distanz zwischen den Snapshots entsteht!
    """
    n = len(trajectories)
    if n < 2:
        return

    for _ in range(max_iters):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                p0_i = trajectories[i]["p0_l"]
                p1_i = trajectories[i]["p1_l"]
                p0_j = trajectories[j]["p0_l"]
                p1_j = trajectories[j]["p1_l"]

                dx_m = p0_i[0] - p0_j[0]
                dy_m = p0_i[1] - p0_j[1]
                dist_m = math.hypot(dx_m, dy_m)

                push_dx = 0.0
                push_dy = 0.0
                need_repulse = False

                if dist_m < min_dist_m:
                    need_repulse = True
                    overlap = (min_dist_m - dist_m) / 2.0
                    if dist_m > 1e-4:
                        push_dx += (dx_m / dist_m) * overlap
                        push_dy += (dy_m / dist_m) * overlap
                    else:
                        push_dx += overlap

                # Kanonische laterale Entzerrung im Pitch-Y-Raum (Verhindert horizontales Überlappen)
                if abs(dy_m) < min_lateral_y_m and abs(dx_m) < 8.0:
                    need_repulse = True
                    overlap_y = (min_lateral_y_m - abs(dy_m)) / 2.0
                    sign_y = 1.0 if dy_m >= 0 else -1.0
                    push_dy += sign_y * overlap_y

                if need_repulse:
                    trajectories[i]["p0_l"] = (p0_i[0] + push_dx, p0_i[1] + push_dy)
                    trajectories[i]["p1_l"] = (p1_i[0] + push_dx, p1_i[1] + push_dy)

                    trajectories[j]["p0_l"] = (p0_j[0] - push_dx, p0_j[1] - push_dy)
                    trajectories[j]["p1_l"] = (p1_j[0] - push_dx, p1_j[1] - push_dy)
                    moved = True
        if not moved:
            break

    # Bounds clamp (strikt auf dem Rasen, niemals hinter die Torlinie)
    for tr in trajectories:
        p0 = tr["p0_l"]
        p1 = tr["p1_l"]
        tr["p0_l"] = (
            round(max(-51.0, min(51.0, p0[0])), 2),
            round(max(-33.0, min(33.0, p0[1])), 2),
        )
        tr["p1_l"] = (
            round(max(-51.0, min(51.0, p1[0])), 2),
            round(max(-33.0, min(33.0, p1[1])), 2),
        )
        tr["s0"] = pitch.logical_to_screen(tr["p0_l"][0], tr["p0_l"][1])
        tr["s1"] = pitch.logical_to_screen(tr["p1_l"][0], tr["p1_l"][1])


def resolve_freeze_frame_ambient_actors(
    timeline: Dict[str, Any],
    playbook: Any,
    pitch: Any,
    bg_ctx: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Central Entrypoint for StatsBomb 360 Freeze-Frame Playmobil-Resolver.
    Replaces arbitrary slot guessing with real match player tracking:
      1. Parses t0 (pass) and t1 (shot) freeze frame snapshots.
      2. Runs Hungarian matching + Max-Speed-Gate + Zero-Popin extrapolation.
      3. Applies No-Intersection corridor exclusion.
      4. Assigns position-true tactical roster.
      5. Paces locomotion: Stand-Deadzone (<1.2m) with 0.0px drift vs. stride-paced fast_run.
      6. Integrates with Painter's Z-sorting and 8-way camera look.
    """
    coord_sys = getattr(playbook, "coord_system", None) or "statsbomb_120_80"
    _world_side = (timeline.get("world") or {}).get("goal_side") if isinstance(timeline, dict) else None
    _render_side = (timeline.get("render") or {}).get("goal_side") if isinstance(timeline, dict) else None
    _pb_side = (
        getattr(playbook, "goal_side", None)
        or getattr(playbook, "target_goal_side", None)
        or (playbook.get("goal_side") if isinstance(playbook, dict) else None)
        or (playbook.get("target_goal_side") if isinstance(playbook, dict) else None)
    )
    _is_away_flag = bool(
        getattr(playbook, "is_away_goal", False)
        or (playbook.get("is_away_goal", False) if isinstance(playbook, dict) else False)
        or (timeline.get("world") or {}).get("is_away_goal", False)
        or getattr(pitch, "is_away", False)
    )
    _resolved_side = _pb_side or _world_side or _render_side or ("away" if _is_away_flag else "home")
    target_side = "away" if str(_resolved_side).strip().lower() == "away" else "home"

    sn0, sn1, t0_event, t1_event = extract_freeze_frame_snapshots(playbook, coord_system=coord_sys, target_goal_side=target_side)
    if not sn0 and not sn1:
        return None  # No freeze frame data present -> fallback to pattern system

    bg_ctx = bg_ctx or {}
    paths_cfg = bg_ctx.get("paths_cfg", {})
    project_root = Path(paths_cfg.get("project_root", Path(__file__).resolve().parents[3]))

    view_id = str(timeline.get("view_id") or getattr(playbook, "view", "home_goal_view"))
    is_side_view = ("side" in view_id.lower())
    dt_event = max(0.4, t1_event - t0_event)

    # 1. Used players deduplication
    used_player_ids: Set[str] = set()
    for ent in timeline.get("entities", []):
        pid = ent.get("player_id")
        if pid:
            used_player_ids.add(str(pid))
        eid = ent.get("entity_id")
        if eid:
            used_player_ids.add(str(eid))
    cast = getattr(playbook, "cast", None) or (playbook.get("cast") if isinstance(playbook, dict) else None)
    if cast:
        if isinstance(cast, dict):
            for k, v in cast.items():
                if isinstance(v, list):
                    for vi in v:
                        if vi:
                            used_player_ids.add(str(vi))
                elif v:
                    used_player_ids.add(str(v))
        else:
            for attr in ("shooter", "striker", "passer", "kicker", "gk", "defender", "wall"):
                p_val = getattr(cast, attr, None)
                if isinstance(p_val, list):
                    for vi in p_val:
                        if vi:
                            used_player_ids.add(str(vi))
                elif p_val:
                    used_player_ids.add(str(p_val))

    # Also collect all actors from playbook.steps
    pb_steps = getattr(playbook, "steps", None) or (playbook.get("steps") if isinstance(playbook, dict) else None)
    if pb_steps:
        for st in pb_steps:
            st_actor = getattr(st, "actor", None) or (st.get("actor") if isinstance(st, dict) else None)
            st_sec = getattr(st, "secondary_actor", None) or (st.get("secondary_actor") if isinstance(st, dict) else None)
            if st_actor:
                used_player_ids.add(str(st_actor))
            if st_sec:
                used_player_ids.add(str(st_sec))

    # 2. Separate into attacking teammates and defending opponents
    atk_sn0 = [p for p in sn0 if p["teammate"]]
    atk_sn1 = [p for p in sn1 if p["teammate"]]
    def_sn0 = [p for p in sn0 if not p["teammate"]]
    def_sn1 = [p for p in sn1 if not p["teammate"]]

    atk_trajs = build_trajectories_with_zero_popin(atk_sn0, atk_sn1, dt_event, teammate=True)
    def_trajs = build_trajectories_with_zero_popin(def_sn0, def_sn1, dt_event, teammate=False)

    all_trajs = atk_trajs + def_trajs
    if not all_trajs:
        return None

    # 3. Anti-Clustering & Corridor Exclusion im kanonischen logischen Meter-Raum
    enforce_pairwise_actor_separation(all_trajs, pitch, min_dist_m=2.4)
    corridor_segs = _extract_corridor_segments(timeline, pitch, max_hero_t=None)
    enforce_freeze_frame_corridor_exclusion(all_trajs, pitch, corridor_segs, min_dist_m=MIN_CORRIDOR_CLEARANCE_M)
    enforce_pairwise_actor_separation(all_trajs, pitch, min_dist_m=2.4)

    # 4. Tactical Roster Assignment
    atk_club = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "") or "werder_bremen"
    def_club = getattr(playbook, "defending_team", "") or getattr(playbook, "away_team", "") or "vfb_stuttgart"
    atk_kit = getattr(playbook, "home_kit", "away")
    def_kit = getattr(playbook, "away_kit", "away")

    assign_tactical_roster(atk_trajs, atk_club, atk_kit, project_root, used_player_ids, is_teammate=True)
    assign_tactical_roster(def_trajs, def_club, def_kit, project_root, used_player_ids, is_teammate=False)

    # 5. Timing benchmarks from timeline
    goal_ev = timeline.get("goal_event", {}) or {}
    t_goal = float(goal_ev.get("t_goal") or timeline.get("t_goal") or 3.25)
    t_shot = float(goal_ev.get("t_shot") or max(0.5, t_goal - 0.70))
    total_dur = float(timeline.get("duration_sec", 6.0))
    is_goal = bool(getattr(playbook, "is_goal", True) if hasattr(playbook, "is_goal") else goal_ev.get("is_goal", True))
    t_react_start = round(t_goal + 0.35, 3)

    # 6. Gaze Tracking Targets pro Phase (Screen-Space SSOT)
    if is_side_view:
        _gt = getattr(pitch, "goal_targets", {}) or {}
        _lp_g = _gt.get("left_post_goalline") or {}
        _rp_g = _gt.get("right_post_goalline") or {}
        if "x" in _lp_g and "x" in _rp_g:
            goal_center_s = (
                (float(_lp_g["x"]) + float(_rp_g["x"])) / 2.0,
                (float(_lp_g["y"]) + float(_rp_g["y"])) / 2.0,
            )
        else:
            goal_center_s = (2380.0, 720.0) if target_side == "away" else (180.0, 720.0)
    else:
        # In front_view: Torlinie Zentrum liegt bei (1279.0, 706.0)
        goal_center_s = (1279.0, 706.0)

    ball_s_pass = (1280.0, 720.0)
    ball_s_shot = goal_center_s
    for prop in timeline.get("props", []):
        if prop.get("prop_entity_id") == "ball" or prop.get("prop_id", "").startswith("ball"):
            for m in prop.get("mode_timeline", []):
                pkeys = m.get("anim", {}).get("pos", [])
                if not pkeys:
                    continue
                t_m = float(m.get("t_start", 0.0))
                for kf in pkeys:
                    abs_t = t_m + float(kf.get("t", 0.0))
                    if abs(abs_t - max(0.0, t_shot - 0.25)) < 0.3:
                        ball_s_pass = (float(kf.get("x", 1280.0)), float(kf.get("y", 720.0)))
                    if abs(abs_t - t_shot) < 0.25:
                        ball_s_shot = (float(kf.get("x", 1280.0)), float(kf.get("y", 720.0)))

    # Hero Celebration Position des Torschützen ermitteln
    shooter_celeb_s = None
    for ent in timeline.get("entities", []):
        eid = ent.get("entity_id", "")
        if any(k in eid for k in ("shooter", "striker", "scorer")) or ent.get("player_id") in used_player_ids:
            for act in ent.get("actions", []):
                if act.get("action_id") in ("celebration", "fast_run", "raise_arms", "knee_slide", "salute"):
                    r = act.get("routes", [])
                    sp = ent.get("spawn", {}).get("position", {})
                    sx = float(sp.get("x", 1280.0)) + float((r[-1].get("x", 0.0)) if r else 0.0)
                    sy = float(sp.get("y", 720.0)) + float((r[-1].get("y", 0.0)) if r else 0.0)
                    shooter_celeb_s = (sx, sy)
                    break
            if shooter_celeb_s:
                break
    if shooter_celeb_s is None:
        shooter_celeb_s = ball_s_shot or (1280.0, 720.0)

    def _resolve_gaze_view(pos_s: Tuple[float, float], target_s: Tuple[float, float]) -> str:
        return resolve_actor_view_from_vectors(
            pos_start=pos_s,
            pos_end=pos_s,
            camera_view=view_id,
            look_at_pos=target_s,
            coord_system="screen",
            use_eight_way=True,
        )

    # 1-2 nächststehende Mitspieler für Torjubel (raise_arms) ermitteln
    teammate_dists = []
    for i, tr in enumerate(all_trajs):
        if tr["teammate"]:
            s_target = tr.get("s1") or tr.get("s0")
            d_to_shooter = math.hypot(s_target[0] - shooter_celeb_s[0], s_target[1] - shooter_celeb_s[1])
            teammate_dists.append((d_to_shooter, i))
    teammate_dists.sort(key=lambda x: x[0])
    celebrating_teammate_indices = {idx for _, idx in teammate_dists[:2]}

    far_post_y = 825.0
    if is_side_view:
        far_post_y = min([float(v["y"]) for k, v in getattr(pitch, "goal_targets", {}).items() if "post_goalline" in k] or [825.0])

    # 7. Runner-Budget & Box-Crash Zuweisung
    # Maximal 3 nächstgelegene Spieler im Strafraum führen einen aktiven Lauf aus.
    MAX_AMBIENT_RUNNERS = 3
    box_target_l = (-48.5, 0.0) if target_side == "home" else (48.5, 0.0)

    # Identifiziere Lauf-Kandidaten:
    # 1. Spieler mit echter Verfolgung / Locomotion (dist_m >= 1.2m)
    # 2. Tornahe Box-Spieler (d_to_box <= 14.0m), die durch Box-Crash aktiviert werden
    running_candidates = []
    for i, tr in enumerate(all_trajs):
        d_box = math.hypot(tr["p0_l"][0] - box_target_l[0], tr["p0_l"][1] - box_target_l[1])
        d_mov = _dist_2d(tr["p0_l"], tr["p1_l"])
        if d_mov >= 1.2 or d_box <= 14.0:
            running_candidates.append((d_box, i))

    running_candidates.sort(key=lambda x: x[0])
    runner_rank_map = {idx: k for k, (_, idx) in enumerate(running_candidates[:MAX_AMBIENT_RUNNERS])}

    # Staggered timing SSOT für die maximal 3 aktiven Läufer:
    # Kein synchrones Starten/Stoppen! (0.05s / 0.22s / 0.40s Start, Durs 1.10s / 1.45s / 1.75s)
    stagger_starts = [0.05, 0.22, 0.40]
    stagger_durs = [1.10, 1.45, 1.75]

    # 7b. Box-Crash vorab auf all_trajs anwenden und anschließend Korridor- & Abstands-Schutz
    # erneut erzwingen, damit der Box-Crash niemals in Pass-/Schusslinien oder Mitspieler läuft!
    goal_dir_x = -1.0 if target_side == "home" else 1.0
    box_crash_applied = False
    for idx, traj in enumerate(all_trajs):
        p0_l = traj["p0_l"]
        p1_l = traj["p1_l"]
        is_teammate = traj["teammate"]
        is_designated_runner = (idx in runner_rank_map)
        if is_designated_runner:
            dist_m = _dist_2d(p0_l, p1_l)
            d_to_box = math.hypot(p0_l[0] - box_target_l[0], p0_l[1] - box_target_l[1])
            if dist_m >= 1.2 or d_to_box <= 14.0:
                if dist_m < 2.2 and d_to_box <= 14.0:
                    if not is_teammate:
                        target_x = max(-51.0, min(51.0, p0_l[0] + goal_dir_x * 2.8))
                        sign_post = 1.0 if p0_l[1] >= 0.0 else -1.0
                        target_y = max(-32.0, min(32.0, p0_l[1] + sign_post * 1.0))
                        p1_l = (round(target_x, 2), round(target_y, 2))
                    else:
                        target_x = max(-50.5, min(50.5, p0_l[0] + goal_dir_x * 3.2))
                        target_y = max(-32.0, min(32.0, p0_l[1] - 1.5))
                        p1_l = (round(target_x, 2), round(target_y, 2))
                    traj["p1_l"] = p1_l
                    traj["s1"] = pitch.logical_to_screen(p1_l[0], p1_l[1])
                    box_crash_applied = True
                elif abs(p1_l[0]) > 51.2:
                    clamped_x = -51.2 if p1_l[0] < 0 else 51.2
                    traj["p1_l"] = (clamped_x, p1_l[1])
                    traj["s1"] = pitch.logical_to_screen(clamped_x, p1_l[1])

    if box_crash_applied:
        enforce_freeze_frame_corridor_exclusion(all_trajs, pitch, corridor_segs, min_dist_m=MIN_CORRIDOR_CLEARANCE_M)
        enforce_pairwise_actor_separation(all_trajs, pitch, min_dist_m=2.4)

    from pipeline.core.action_library import has_rendered_action_sprite

    # Paket F1.5: Anti-Treadmill-Schwellen für jog & strikte Begrenzung von jockey_defend
    # auf maximal die 1-2 nächstgelegenen aktiven Verteidiger um den Ball / Schusskorridor.
    JOG_MIN_SPEED_MPS = 1.35
    JOG_MAX_SPEED_MPS = 4.50
    JOG_MIN_SCREEN_DIST_PX = 40.0
    MAX_JOCKEY_DEFENDERS = 2
    JOCKEY_MAX_BALL_DIST_PX = 360.0

    # 7c. Top 1-2 ballnahe Verteidiger für aktives jockey_defend bestimmen (mit Phasenversatz)
    jockey_candidates: List[Tuple[float, int]] = []
    for i, tr in enumerate(all_trajs):
        if tr["teammate"]:
            continue
        s0_c = tr.get("s0") or pitch.logical_to_screen(tr["p0_l"][0], tr["p0_l"][1])
        d_ball_px = min(
            math.hypot(s0_c[0] - ball_s_shot[0], s0_c[1] - ball_s_shot[1]),
            math.hypot(s0_c[0] - ball_s_pass[0], s0_c[1] - ball_s_pass[1]),
        )
        d_box_c = math.hypot(tr["p0_l"][0] - box_target_l[0], tr["p0_l"][1] - box_target_l[1])
        if d_ball_px <= JOCKEY_MAX_BALL_DIST_PX or d_box_c <= 11.5:
            jockey_candidates.append((d_ball_px, i))
    jockey_candidates.sort(key=lambda x: x[0])
    jockey_rank_map: Dict[int, int] = {}
    for _, cand_idx in jockey_candidates:
        if len(jockey_rank_map) >= MAX_JOCKEY_DEFENDERS:
            break
        tr_c = all_trajs[cand_idx]
        s0_c = tr_c.get("s0") or pitch.logical_to_screen(tr_c["p0_l"][0], tr_c["p0_l"][1])
        v_chk = _resolve_gaze_view(s0_c, ball_s_shot)
        if has_rendered_action_sprite(project_root, tr_c["club_id"], tr_c["kit_id"], tr_c["player_id"], "jockey_defend", view=v_chk):
            jockey_rank_map[cand_idx] = len(jockey_rank_map)

    def _compute_safe_jockey_shift(
        origin_s: Tuple[float, float],
        rank: int,
        target_mag_px: float = 30.0,
    ) -> Tuple[float, float]:
        """Berechnet eine sanfte seitlich/rückwärtige Jockey-Anpassung (20-40px),
        ohne in Schusskorridore oder die Torlinie/GK-Zone zu driften."""
        # Kombinierter Vektor: leicht Richtung Torlinie (abschirmen) + seitliche Anpassung zum Ball
        gx = goal_center_s[0] - origin_s[0]
        gy = goal_center_s[1] - origin_s[1]
        gn = max(1e-3, math.hypot(gx, gy))
        bx = ball_s_shot[0] - origin_s[0]
        by = ball_s_shot[1] - origin_s[1]
        bn = max(1e-3, math.hypot(bx, by))
        # Überwiegend seitliches Verschieben Richtung Ball + leichtes Zurückweichen Richtung Tor
        vx = 0.65 * (bx / bn) + 0.35 * (gx / gn)
        vy = 0.45 * (by / bn) + 0.35 * (gy / gn)
        if rank % 2 == 1:
            # Zweiter Verteidiger verschiebt leicht gegenläufig-diagonal (kein Klon-Muster)
            vx = 0.55 * (bx / bn) - 0.25 * (gx / gn)
        vn = max(1e-3, math.hypot(vx, vy))
        ux, uy = vx / vn, vy / vn
        for mag in (target_mag_px, target_mag_px * 0.75, 20.0):
            cand_x = origin_s[0] + ux * mag
            cand_y = origin_s[1] + uy * mag
            # In front_view niemals in die Torlinie / GK-Hechtzone (y < 758px) schieben
            if not is_side_view and cand_y < 758.0:
                cand_y = max(origin_s[1], 758.0)
            # Korridor-Mindestabstand wahren
            too_close_corr = False
            for sx1, sy1, sx2, sy2 in corridor_segs:
                from pipeline.resolvers.ambient_actors import _point_to_segment_distance
                if _point_to_segment_distance(cand_x, cand_y, sx1, sy1, sx2, sy2)[0] < 82.0:
                    too_close_corr = True
                    break
            if not too_close_corr:
                return round(cand_x - origin_s[0], 2), round(cand_y - origin_s[1], 2)
        return 0.0, 0.0

    for idx, traj in enumerate(all_trajs):
        p0_l = traj["p0_l"]
        p1_l = traj["p1_l"]
        s0 = traj.get("s0") or pitch.logical_to_screen(p0_l[0], p0_l[1])
        s1 = traj.get("s1") or pitch.logical_to_screen(p1_l[0], p1_l[1])
        pid = traj["player_id"]
        club = traj["club_id"]
        kit = traj["kit_id"]
        is_teammate = traj["teammate"]
        role = "attacker" if is_teammate else "defender"
        actions: List[Dict[str, Any]] = []

        is_designated_runner = (idx in runner_rank_map)
        dist_m = _dist_2d(p0_l, p1_l)
        d_to_box = math.hypot(p0_l[0] - box_target_l[0], p0_l[1] - box_target_l[1])
        screen_move_px = math.hypot(s1[0] - s0[0], s1[1] - s0[1])
        if is_designated_runner:
            if dist_m < 1.2 and d_to_box > 14.0:
                is_designated_runner = False
            elif screen_move_px < JOG_MIN_SCREEN_DIST_PX and dist_m < 1.8:
                # Anti-Treadmill: Minimale Rasen-Bewegung (< 40px) bleibt sauber im Stand!
                is_designated_runner = False

        # ── MODUS 1: AKTIVER BOX-RUNNER (MAXIMAL 3 ZENTRALE SPIELER) ───────────
        if is_designated_runner:
            k = runner_rank_map[idx]

            t_run_start = stagger_starts[k]
            run_dur = stagger_durs[k]
            t_run_end = round(t_run_start + run_dur, 3)

            view_idle_pre = _resolve_gaze_view(s0, ball_s_pass)
            view_run = resolve_actor_view_from_vectors(
                pos_start=s0,
                pos_end=s1,
                camera_view=view_id,
                look_at_pos=s1,
                coord_system="screen",
                use_eight_way=True,
            )

            # Paket F1.5: Anti-Treadmill-Regel für jog vs. fast_run vs. idle:
            # - >= 4.5 m/s -> fast_run (echter Sprint)
            # - 1.35..4.5 m/s UND >= 40 px Wegstrecke -> jog (sofern Sprite gerendert, sonst fast_run)
            # - darunter (< 1.35 m/s oder < 40 px) -> idle (kein Laufband auf der Stelle!)
            dx_run = round(s1[0] - s0[0], 2)
            dy_run = round(s1[1] - s0[1], 2)
            run_screen_dist = math.hypot(dx_run, dy_run)
            run_speed_mps = dist_m / max(0.35, run_dur)
            if run_speed_mps >= JOG_MAX_SPEED_MPS and run_screen_dist >= 28.0:
                run_act_id = "fast_run"
            elif (
                run_speed_mps >= JOG_MIN_SPEED_MPS
                and run_screen_dist >= JOG_MIN_SCREEN_DIST_PX
                and has_rendered_action_sprite(project_root, club, kit, pid, "jog", view=view_run)
            ):
                run_act_id = "jog"
            elif run_speed_mps >= JOG_MIN_SPEED_MPS and run_screen_dist >= JOG_MIN_SCREEN_DIST_PX:
                run_act_id = "fast_run"
            else:
                run_act_id = "idle"
                dx_run = 0.0
                dy_run = 0.0
                s1 = s0

            # 1. Pre-Run Stand an s0 (Blick zum Ball, ruhiges Idle vor Antritt)
            if t_run_start > 0.0:
                actions.append({
                    "action_id": "idle",
                    "view": view_idle_pre,
                    "t_start": 0.0,
                    "duration_sec": t_run_start,
                    "loop": True,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": t_run_start, "x": 0.0, "y": 0.0},
                    ],
                })

            # 2. Lauf zum Zielanker s1 (jog bei moderatem Tempo, fast_run bei Sprint, idle bei Minimalweg)
            actions.append({
                "action_id": run_act_id,
                "view": view_run if run_act_id != "idle" else view_idle_pre,
                "t_start": t_run_start,
                "duration_sec": run_dur,
                "loop": True,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": run_dur, "x": dx_run, "y": dy_run},
                ],
            })

            # 3. Post-Run Phase an s1: Nur Top-2 Verteidiger bis exakt t_goal in jockey_defend,
            # danach sauber auf idle auflösen (kein Weiter-Verteidigen nach Toreinschlag!).
            view_phase2_s1 = _resolve_gaze_view(s1, goal_center_s)
            view_phase3_celeb_s1 = _resolve_gaze_view(s1, shooter_celeb_s)
            jitter = round(0.08 * (idx % 4) + 0.05, 3)
            t_react_actual = round(t_react_start + jitter, 3)
            t_jockey_stop = round(min(t_goal, t_react_actual), 3)

            cur_t_post = t_run_end
            if (
                idx in jockey_rank_map
                and t_jockey_stop - cur_t_post >= 0.25
                and has_rendered_action_sprite(project_root, club, kit, pid, "jockey_defend", view=view_phase2_s1)
            ):
                j_rank = jockey_rank_map[idx]
                dur_jock = round(t_jockey_stop - cur_t_post, 3)
                jdx, jdy = _compute_safe_jockey_shift(s1, j_rank, target_mag_px=24.0)
                actions.append({
                    "action_id": "jockey_defend",
                    "view": view_phase2_s1,
                    "t_start": cur_t_post,
                    "duration_sec": dur_jock,
                    "start_frame": 1 if j_rank == 0 else 10,
                    "loop": True,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_jock, "x": jdx, "y": jdy},
                    ],
                })
                cur_t_post = t_jockey_stop

            if cur_t_post < t_react_actual - 0.02:
                dur_hold = round(t_react_actual - cur_t_post, 3)
                actions.append({
                    "action_id": "idle",
                    "view": view_phase2_s1,
                    "t_start": cur_t_post,
                    "duration_sec": dur_hold,
                    "loop": True,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_hold, "x": 0.0, "y": 0.0},
                    ],
                })

            # 4. Post-Goal Reaction an s1
            dur_p3 = max(0.35, round(total_dur - t_react_actual, 3))
            if is_goal:
                if is_teammate:
                    act_p3 = "raise_arms" if idx in celebrating_teammate_indices else "idle"
                    v_p3 = view_phase3_celeb_s1
                else:
                    act_p3 = "disappointed" if (k % 2 == 0) else "idle"
                    v_p3 = view_phase2_s1
            else:
                act_p3 = "disappointed" if is_teammate else "raise_arms"
                v_p3 = view_phase2_s1

            act_p3_dict: Dict[str, Any] = {
                "action_id": act_p3,
                "view": v_p3,
                "t_start": t_react_actual,
                "duration_sec": dur_p3,
                "loop": (act_p3 == "idle"),
                "loop_allowed": (act_p3 == "idle"),
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_p3, "x": 0.0, "y": 0.0},
                ],
            }
            # SSOT: raise_arms startet seit Katalog-Trim direkt an frame_start=32 (HUB_IDLE);
            # player_segments.py nutzt timing.frame_start automatisch, ohne den start_frame>1 Freeze-Guard auszulösen.
            actions.append(act_p3_dict)

            spawn_s = s0

        # ── MODUS 2: RUHIGE STAND-SPIELER (AB RANG 4 / RÜCKRAUM) ───────────────
        else:
            # Beruhigtes Gaze-Tracking: Genau 1 sauberer Wechsel ohne Hektik!
            # 0.0s Drift SSOT
            jitter = round(0.08 * (idx % 4) + 0.08, 3)
            t_react_actual = round(t_react_start + jitter, 3)

            # Initiale Ausrichtung: Blick zum Ball / Strafraumgeschehen
            d_to_box = math.hypot(p0_l[0] - box_target_l[0], p0_l[1] - box_target_l[1])
            initial_target = goal_center_s if d_to_box < 14.0 else ball_s_pass
            view_initial = _resolve_gaze_view(s0, initial_target)
            view_celeb = _resolve_gaze_view(s0, shooter_celeb_s)
            view_net = _resolve_gaze_view(s0, goal_center_s)

            # Phase 1: Maximal Top-2 ballnahe Verteidiger in lebendiger Jockey-Haltung (20-38px Anpassung + Phasenversatz),
            # die exakt bei t_goal aufgelöst wird; alle anderen Verteidiger & Angreifer bleiben ruhig in idle.
            t_jockey_end = round(min(t_goal, t_react_actual), 3)
            if (
                idx in jockey_rank_map
                and t_jockey_end >= 0.30
                and has_rendered_action_sprite(project_root, club, kit, pid, "jockey_defend", view=view_initial)
            ):
                j_rank = jockey_rank_map[idx]
                jdx, jdy = _compute_safe_jockey_shift(s0, j_rank, target_mag_px=30.0 if j_rank == 0 else 36.0)
                actions.append({
                    "action_id": "jockey_defend",
                    "view": view_initial,
                    "t_start": 0.0,
                    "duration_sec": t_jockey_end,
                    "start_frame": 1 if j_rank == 0 else 10,
                    "loop": True,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": t_jockey_end, "x": jdx, "y": jdy},
                    ],
                })
                if t_react_actual - t_jockey_end > 0.03:
                    dur_post_goal_hold = round(t_react_actual - t_jockey_end, 3)
                    actions.append({
                        "action_id": "idle",
                        "view": view_net,
                        "t_start": t_jockey_end,
                        "duration_sec": dur_post_goal_hold,
                        "loop": True,
                        "loop_allowed": True,
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": dur_post_goal_hold, "x": 0.0, "y": 0.0},
                        ],
                    })
            else:
                dur_p1 = t_react_actual
                actions.append({
                    "action_id": "idle",
                    "view": view_initial,
                    "t_start": 0.0,
                    "duration_sec": dur_p1,
                    "loop": True,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_p1, "x": 0.0, "y": 0.0},
                    ],
                })

            # Phase 2: Post-Goal Reaction ab t_react_actual
            dur_p2 = max(0.35, round(total_dur - t_react_actual, 3))
            if is_goal:
                if is_teammate:
                    act_p2 = "raise_arms" if idx in celebrating_teammate_indices else "idle"
                    v_p2 = view_celeb
                else:
                    act_p2 = "disappointed" if (idx % 2 == 0) else "idle"
                    v_p2 = view_net
            else:
                act_p2 = "disappointed" if is_teammate else "raise_arms"
                v_p2 = view_net

            act_p2_dict: Dict[str, Any] = {
                "action_id": act_p2,
                "view": v_p2,
                "t_start": t_react_actual,
                "duration_sec": dur_p2,
                "loop": (act_p2 == "idle"),
                "loop_allowed": (act_p2 == "idle"),
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_p2, "x": 0.0, "y": 0.0},
                ],
            }
            # SSOT: raise_arms startet seit Katalog-Trim direkt an frame_start=32 (HUB_IDLE);
            # player_segments.py nutzt timing.frame_start automatisch, ohne den start_frame>1 Freeze-Guard auszulösen.
            actions.append(act_p2_dict)

            spawn_s = s0

        # Painter's Z-Sorting
        spawn_y = float(spawn_s[1])
        scale_mul = get_player_scale(spawn_y, bg_ctx)
        if is_side_view:
            z_idx = round((1500.0 if spawn_y < far_post_y else 3200.0) + spawn_y * 0.1, 2)
        else:
            z_idx = round(2000.0 + spawn_y * 0.5, 2)

        timeline.setdefault("entities", []).append({
            "entity_id": f"player_ambient_sb360_{role}_{idx + 1}",
            "entity_type": "player",
            "player_id": pid,
            "club_id": club,
            "kit_id": kit,
            "view": actions[0]["view"],
            "spawn_offset": {"x": round(spawn_s[0], 2), "y": round(spawn_s[1], 2)},
            "scale_mul": round(scale_mul, 3),
            "z_index": z_idx,
            "use_projection_scale": True,
            "is_ambient": True,
            "actions": actions,
        })

    return timeline
