"""Shared SSOT Dead-Ball Wall Builder for Free Kicks (`freekick_timeline.py` & `open_play_steps.py`).

Centralizes:
  - Distance-aware default `wall_count` (`direct_shot`: 2..5, `cross`: 0 unless explicitly set)
  - 9.15 m FIFA wall geometry along the line `ball -> target` with 0.65 m perpendicular spacing
  - `t_wall` & `t_jump_start` timing aligned to `wall_jump` peak (frame 16-17 @ 30 fps)
  - Cached `wall_jump` player selection without cast/track ID conflicts
  - Entity construction via `build_wall_entities` (with deterministic 0..2 frame anti-robot desync)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from pipeline.physics.player_physics import get_player_scale
from pipeline.playbook_helpers import build_wall_entities


def _has_cached_sprite_frames(view_dir: Path) -> bool:
    if not view_dir.is_dir():
        return False
    try:
        return any(p.is_file() and p.suffix.lower() in (".png", ".webp") for p in view_dir.iterdir())
    except OSError:
        return False


def resolve_default_wall_count(
    delivery_type: str,
    dist_to_goal_m: float,
    wall_count: Optional[int] = None,
) -> int:
    """Returns wall player count in [0..5]: explicit value if provided, else distance-aware SSOT default."""
    if wall_count is not None:
        return max(0, min(5, int(wall_count)))
    dt = str(delivery_type or "cross").strip().lower()
    if dt != "direct_shot":
        return 0
    d = float(dist_to_goal_m)
    if d <= 21.0:
        return 5
    if d <= 26.0:
        return 4
    if d <= 32.0:
        return 3
    return 2


def compute_wall_jump_timing(
    t_kick: float,
    flight_dur: float,
    dist_m: float,
) -> Tuple[float, float]:
    """Computes `(t_wall, t_jump_start)` so `wall_jump` peaks (~frame 16-17 @ 30fps, 13f after frame_start=4) as the ball crosses 9.15 m."""
    t_wall = round(float(t_kick) + (9.15 / max(1.0, float(dist_m))) * float(flight_dur), 3)
    t_jump_start = max(0.0, min(round(float(t_kick) - 0.12, 3), round(t_wall - (13.0 / 30.0), 3)))
    return t_wall, t_jump_start


def compute_wall_geometry(
    pitch: Any,
    ball_screen_xy: Tuple[float, float],
    target_screen_xy: Tuple[float, float],
    num_wall: int,
    *,
    is_front: bool = True,
    is_away_goal: bool = False,
    wall_dist_m: float = 9.15,
    spacing_m: float = 0.65,
    ball_world_xy: Optional[Tuple[float, float]] = None,
    target_world_xy: Optional[Tuple[float, float]] = None,
    inward_bias: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes 9.15 m wall placement along `ball -> target` in canonical FIFA meters & screen space."""
    bx_s, by_s = float(ball_screen_xy[0]), float(ball_screen_xy[1])
    tx_s, ty_s = float(target_screen_xy[0]), float(target_screen_xy[1])
    if ball_world_xy is not None:
        lx0, ly0 = float(ball_world_xy[0]), float(ball_world_xy[1])
    else:
        lx0, ly0 = pitch.screen_to_logical(bx_s, by_s)
    if target_world_xy is not None:
        lxt, lyt = float(target_world_xy[0]), float(target_world_xy[1])
    else:
        lxt, lyt = pitch.screen_to_logical(tx_s, ty_s)

    dx_m = float(lxt) - float(lx0)
    dy_m = float(lyt) - float(ly0)
    dist_m = max(1.0, math.hypot(dx_m, dy_m))

    eff_wall_d = float(wall_dist_m) if target_world_xy is not None else min(float(wall_dist_m), max(4.5, dist_m * 0.65))
    ux, uy = dx_m / dist_m, dy_m / dist_m
    wx_m = float(lx0) + ux * eff_wall_d
    wy_m = float(ly0) + uy * eff_wall_d

    # Perpendicular unit vector along the wall line
    px, py = -uy, ux
    if inward_bias is not None:
        # Orient perpendicular vector toward goal center (y=0) and shift wall around near post
        inward_target_sign = -1.0 if float(lyt) >= 0.0 else 1.0
        if py * inward_target_sign < 0.0:
            px, py = -px, -py
        inward_shift_m = ((max(1, int(num_wall)) - 1) * 0.5 - float(inward_bias)) * float(spacing_m)
        wx_m += inward_shift_m * px
        wy_m += inward_shift_m * py

    wx0_s, wy0_s = pitch.logical_to_screen(wx_m, wy_m)
    wx1_s, wy1_s = pitch.logical_to_screen(wx_m + px * spacing_m, wy_m + py * spacing_m)
    step_sx = round(float(wx1_s) - float(wx0_s), 2)
    step_sy = round(float(wy1_s) - float(wy0_s), 2)

    half = (max(1, int(num_wall)) - 1) / 2.0
    world_positions: List[Tuple[float, float]] = [
        (round(wx_m + (i - half) * px * spacing_m, 3), round(wy_m + (i - half) * py * spacing_m, 3))
        for i in range(max(0, int(num_wall)))
    ]

    if is_front:
        wall_view = "CAM_front"
    else:
        # Side view: face the kicker with front/chest visible (never turn backs to kicker):
        # kicker on left (side_view:away) -> CAM_front_left; kicker on right (side_view:home) -> CAM_front_right.
        wall_view = "CAM_front_left" if (bx_s < float(wx0_s)) else "CAM_front_right"

    return {
        "wall_start_offset": {"x": round(float(wx0_s), 2), "y": round(float(wy0_s), 2)},
        "wall_step": {"x": step_sx, "y": step_sy},
        "wall_world_positions": world_positions,
        "dist_m": round(dist_m, 2),
        "wall_view": wall_view,
        "wx0": round(float(wx0_s), 2),
        "wy0": round(float(wy0_s), 2),
    }


def resolve_cached_wall_players(
    requested_wall: List[str],
    def_team: str,
    def_kit: str,
    wall_view: str,
    num_wall: int,
    exclude_ids: Iterable[str],
    base_dir: Path,
    paths_cfg: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Selects wall players prioritizing cached `wall_jump/<wall_view>` sprites on disk,
    with `core_15` tie-breaker and strict exclusion of active cast/track players."""
    if num_wall <= 0:
        return []

    excluded = {str(x).strip().lower() for x in exclude_ids if x}
    req_clean = [
        str(p).strip()
        for p in (requested_wall or [])
        if str(p).strip() and str(p).strip().lower() not in excluded
    ]
    req_order = {pid.lower(): idx for idx, pid in enumerate(req_clean)}

    from config.path_resolver import resolve_actions_output_dir

    try:
        primary_root = Path(resolve_actions_output_dir(paths_cfg or base_dir))
    except Exception:
        primary_root = resolve_actions_output_dir(base_dir, face_mode="stylized")

    candidate_roots: List[Path] = []
    for cand in (
        primary_root,
        resolve_actions_output_dir(base_dir, face_mode="stylized"),
        resolve_actions_output_dir(base_dir, face_mode="photo"),
    ):
        if cand not in candidate_roots and (cand / str(def_team)).is_dir():
            candidate_roots.append(cand)

    tier1_exact: List[str] = []
    tier2_view_any_kit: List[str] = []
    tier3_any_wall: List[str] = []

    def _add_unique(bucket: List[str], pid: str) -> None:
        if pid.lower() in excluded:
            return
        if all(x.lower() != pid.lower() for x in bucket):
            bucket.append(pid)

    team_dir = (candidate_roots[0] / str(def_team)) if candidate_roots else None
    if team_dir is not None and team_dir.is_dir():
        kit_dirs = sorted(
            d for d in team_dir.iterdir()
            if d.is_dir() and d.name != "preview" and not d.name.startswith("gk")
        )
        for kit_dir in kit_dirs:
            is_exact_kit = (kit_dir.name == def_kit)
            for player_dir in sorted(d for d in kit_dir.iterdir() if d.is_dir()):
                pid = player_dir.name
                wj_dir = player_dir / "wall_jump"
                if not wj_dir.is_dir():
                    continue
                if wall_view and _has_cached_sprite_frames(wj_dir / wall_view):
                    if is_exact_kit:
                        _add_unique(tier1_exact, pid)
                    else:
                        _add_unique(tier2_view_any_kit, pid)
                elif any(_has_cached_sprite_frames(sub) for sub in wj_dir.iterdir() if sub.is_dir()):
                    _add_unique(tier3_any_wall, pid)

    try:
        from pipeline.core.event_ingest import _is_core15_player
    except Exception:
        _is_core15_player = None

    def _sort_key(pid: str) -> Tuple[int, int, int, str]:
        pl = pid.lower()
        in_req = 0 if pl in req_order else 1
        req_idx = req_order.get(pl, 9999)
        is_c15 = 0 if (_is_core15_player and _is_core15_player(def_team, pid, base_dir)) else 1
        return (in_req, req_idx, is_c15, pl)

    selected: List[str] = []
    seen: set[str] = set()
    for bucket in (tier1_exact, tier2_view_any_kit, tier3_any_wall):
        for pid in sorted(bucket, key=_sort_key):
            if pid.lower() not in seen:
                seen.add(pid.lower())
                selected.append(pid)
                if len(selected) >= num_wall:
                    return selected

    for pid in req_clean:
        if pid.lower() not in seen:
            seen.add(pid.lower())
            selected.append(pid)
            if len(selected) >= num_wall:
                return selected

    # Fallback from club JSON roster if fewer cached players exist locally
    club_cfg_path = base_dir / "config" / "clubs" / f"{def_team}.json"
    if len(selected) < num_wall and club_cfg_path.is_file():
        try:
            c_cfg = json.loads(club_cfg_path.read_text(encoding="utf-8-sig"))
            sq = c_cfg.get("squad") or {}
            gk_ids = {str(g).strip().lower() for g in (sq.get("gk") or sq.get("goalkeeper") or []) if g}
            pool: List[str] = []
            for grp in ("defense", "midfield", "attack"):
                for p in (sq.get(grp) or []):
                    if isinstance(p, str):
                        pool.append(p.strip())
            for p in (c_cfg.get("core_15") or []):
                if isinstance(p, str):
                    pool.append(p.strip())
            for pid in pool:
                pl = pid.lower()
                if not pl or pl in excluded or pl in gk_ids or pl in seen:
                    continue
                seen.add(pl)
                selected.append(pid)
                if len(selected) >= num_wall:
                    break
        except Exception:
            pass

    return selected[:num_wall]


def build_deadball_wall_entities(
    *,
    pitch: Any,
    bg_ctx: Dict[str, Any],
    ball_screen_xy: Tuple[float, float],
    target_screen_xy: Tuple[float, float],
    t_kick: float,
    flight_dur: float,
    total_duration_sec: float,
    def_club: str,
    def_kit: str,
    num_wall: int,
    wall_jump: bool = True,
    requested_wall: Optional[List[str]] = None,
    exclude_ids: Iterable[str] = (),
    base_dir: Optional[Path] = None,
    paths_cfg: Optional[Dict[str, Any]] = None,
    is_front: bool = True,
    is_away_goal: bool = False,
) -> List[Dict[str, Any]]:
    """High-level SSOT wall builder for both `open_play_steps.py` and `freekick_timeline.py`."""
    if int(num_wall) <= 0:
        return []
    root = base_dir or Path(__file__).resolve().parents[3]
    geom = compute_wall_geometry(
        pitch=pitch,
        ball_screen_xy=ball_screen_xy,
        target_screen_xy=target_screen_xy,
        num_wall=int(num_wall),
        is_front=is_front,
        is_away_goal=is_away_goal,
    )
    t_wall, t_jump_start = compute_wall_jump_timing(t_kick, flight_dur, geom["dist_m"])
    wall_players = resolve_cached_wall_players(
        requested_wall=list(requested_wall or []),
        def_team=def_club,
        def_kit=def_kit,
        wall_view=geom["wall_view"],
        num_wall=int(num_wall),
        exclude_ids=exclude_ids,
        base_dir=root,
        paths_cfg=paths_cfg,
    )
    if not wall_players:
        return []

    wall_scale = get_player_scale(geom["wy0"], bg_ctx)
    entities = build_wall_entities(
        wall_players,
        geom["wall_view"],
        "",
        geom["wall_start_offset"],
        geom["wall_step"],
        jump=bool(wall_jump),
        total_duration_sec=total_duration_sec,
        scale_mul=wall_scale,
        t_jump_start=t_jump_start,
    )
    for idx, w_ent in enumerate(entities):
        w_ent["club_id"] = def_club
        w_ent["kit_id"] = def_kit
        w_ent["is_wall"] = True
        w_ent["t_wall"] = t_wall
        w_ent["t_jump_start"] = t_jump_start
        if idx < len(geom["wall_world_positions"]):
            wlx, wly = geom["wall_world_positions"][idx]
            w_ent["world_pos"] = [wlx, wly]
            # Project each wall player individually from world meters into active view pixels
            # for exact perspective spacing along the perpendicular wall line (especially in side_view).
            if not is_front and hasattr(pitch, "logical_to_screen"):
                try:
                    psx, psy = pitch.logical_to_screen(float(wlx), float(wly))
                    w_ent["spawn_offset"] = {"x": round(float(psx), 2), "y": round(float(psy), 2)}
                    w_ent["scale_mul"] = round(float(get_player_scale(float(psy), bg_ctx)), 4)
                except Exception:
                    pass
        if not is_front:
            wy_val = float(w_ent.get("spawn_offset", {}).get("y", geom["wy0"]))
            w_ent["z_index"] = round((1500.0 if wy_val < 825.0 else 3200.0) + wy_val * 0.1, 2)
    return entities
