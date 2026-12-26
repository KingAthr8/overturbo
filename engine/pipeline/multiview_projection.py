"""Canonical Multi-View Projection ("Simulate Once, Project N Times").

Takes a single simulated master timeline, converts all actor positions, routes,
and ball trajectories into canonical FIFA world coordinates `(lx, ly, lz)`, and
projects them onto any target camera view (`front_view`, `side_view`, `goal_review`).

Guarantees across all views:
  - Identical `duration_sec`, `t_shot`, `t_goal`, and action durations (0 ms drift)
  - Identical actor roster (`entity_id`, `player_id`, `club_id`, `kit_id`) incl. `defense_chain_*` & `player_gk`
  - Camera-relative 8-way `CAM_*` sprite orientations
  - Fresh 9:16 `broadcast_camera` track anchored on the projected ball from `t = 0.0`
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from config.path_resolver import load_paths_config
from pipeline.broadcast_camera import build_broadcast_camera
from pipeline.core.background import resolve_background
from pipeline.core.common import normalize_view_id
from pipeline.core.pitch import Pitch

_ENGINE_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _ENGINE_DIR.parent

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

_FRONT_LIKE_VIEWS = frozenset({"front_view", "goal_review", "behind_goal"})


def _is_front_like(view_id: str) -> bool:
    v = str(view_id or "").strip().lower()
    return v in _FRONT_LIKE_VIEWS or ("front" in v) or ("goal_review" in v)


def _depth_scale(y_px: float, bg_ctx: dict[str, Any], key: str = "player_projection") -> float:
    proj = bg_ctx.get(key) or bg_ctx.get("player_projection") or {}
    y_far = float(proj.get("y_far", 700.0))
    y_near = float(proj.get("y_near", 1250.0))
    s_far = float(proj.get("scale_far", 0.35))
    s_near = float(proj.get("scale_near", 0.85))
    if abs(y_near - y_far) < 1e-3:
        return max(0.15, s_far)
    t = max(0.0, min(1.0, (float(y_px) - y_far) / (y_near - y_far)))
    return max(0.15, s_far + t * (s_near - s_far))


def _ball_scale_for_y(y_px: float, bg_ctx: dict[str, Any]) -> float:
    proj = bg_ctx.get("prop_projection") or {}
    if proj:
        y_far = float(proj.get("y_far", 700.0))
        y_near = float(proj.get("y_near", 1250.0))
        s_far = float(proj.get("scale_far", 0.28))
        s_near = float(proj.get("scale_near", 0.65))
        if abs(y_near - y_far) > 1e-3:
            t = max(0.0, min(1.0, (float(y_px) - y_far) / (y_near - y_far)))
            return round(max(0.12, s_far + t * (s_near - s_far)), 3)
    return round(max(0.15, _depth_scale(y_px, bg_ctx) * 0.72), 3)


def _rotate_cam_octant(cam_view: str, step_delta: int) -> str:
    v = str(cam_view or "CAM_front").strip()
    if v not in _OCTANTS_CW:
        return v
    idx = _OCTANTS_CW.index(v)
    return _OCTANTS_CW[(idx + step_delta) % len(_OCTANTS_CW)]


def _cam_view_from_screen_vec(dx: float, dy: float, fallback: str) -> str:
    if math.hypot(dx, dy) < 8.0:
        return fallback
    # Screen coordinates: +x right, +y down (toward camera -> CAM_front), -y up (away -> CAM_back)
    angle_deg = math.degrees(math.atan2(dx, -dy))  # 0=up(CAM_back), 90=right, 180=down(CAM_front), -90=left
    oct_idx = int(round(angle_deg / 45.0)) % 8
    return _OCTANTS_CW[oct_idx]


def _clamp_entity_pos(
    x: float,
    y: float,
    dst_view: str,
    *,
    is_defense_chain: bool = False,
    is_gk: bool = False,
) -> tuple[float, float]:
    if is_defense_chain:
        if dst_view == "front_view":
            return round(max(140.0, min(2420.0, x)), 2), round(max(708.0, min(1140.0, y)), 2)
        if dst_view == "goal_review":
            return round(max(140.0, min(2420.0, x)), 2), round(max(645.0, min(1260.0, y)), 2)
        return round(max(80.0, min(2480.0, x)), 2), round(max(420.0, min(1280.0, y)), 2)
    if is_gk:
        return round(max(40.0, min(2520.0, x)), 2), round(max(300.0, min(1360.0, y)), 2)
    return round(max(20.0, min(2540.0, x)), 2), round(max(260.0, min(1380.0, y)), 2)


def _src_screen_to_world(
    sx: float,
    sy: float,
    src_pitch: Pitch,
    src_view: str,
    dst_view: str,
    goal_side: str,
) -> tuple[float, float]:
    lx, ly = src_pitch.screen_to_logical(float(sx), float(sy))
    lx = max(-52.5, min(52.5, float(lx)))
    ly = max(-34.0, min(34.0, float(ly)))
    src_front = _is_front_like(src_view)
    dst_front = _is_front_like(dst_view)
    if src_front != dst_front and str(goal_side).lower() == "away":
        # Front-like views always attack top goal (lx ~ -52.5 m).
        # Side view with goal_side == "away" attacks right goal (lx ~ +52.5 m).
        if src_front and lx < 0.0:
            lx, ly = -lx, -ly
        elif (not src_front) and lx > 0.0:
            lx, ly = -lx, -ly
    return lx, ly


def _world_to_dst_screen(lx: float, ly: float, dst_pitch: Pitch) -> tuple[float, float]:
    dx, dy = dst_pitch.logical_to_screen(float(lx), float(ly))
    return float(dx), float(dy)


def _yaw_octant_delta(src_view: str, dst_view: str, goal_side: str) -> int:
    src_front = _is_front_like(src_view)
    dst_front = _is_front_like(dst_view)
    if src_front == dst_front:
        return 0
    # front_view looks toward -X goal; side_view looks from sideline (-Y/+Y)
    # When attacking left goal (home): front->side rotates +90deg (+2 octants), away rotates -90deg (-2 octants)
    sign = -2 if str(goal_side).lower() == "away" else 2
    return sign if src_front else -sign


def project_timeline_to_view(
    master_timeline: dict[str, Any],
    target_view: str,
    *,
    goal_side: str | None = None,
    out_name: str | None = None,
    paths_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project a single simulated master timeline onto `target_view` without re-simulating.

    Supports `front_view`, `side_view`, and `goal_review` (with optional `:home`/`:away` suffix).
    Preserves all timing (`duration_sec`, `t_shot`, `t_goal`), entities, kits, and GK 1:1.
    """
    tl = copy.deepcopy(master_timeline)
    render = tl.setdefault("render", {})

    raw_target_str = str(target_view or "front_view").strip()
    inferred_side = None
    if ":" in raw_target_str:
        raw_target_base, inferred_side = raw_target_str.split(":", 1)
    else:
        raw_target_base = raw_target_str
    raw_target_base = raw_target_base.strip().lower()
    dst_view = normalize_view_id(raw_target_base)

    src_orig_view = str(render.get("original_view_id") or render.get("view_id") or "front_view").split(":")[0].strip().lower()
    src_view = normalize_view_id(str(render.get("view_id") or src_orig_view or "front_view"))

    eff_goal_side = str(
        goal_side
        or inferred_side
        or render.get("goal_side")
        or ("away" if render.get("is_away_goal") else "home")
    ).strip().lower()
    if eff_goal_side not in ("home", "away"):
        eff_goal_side = "home"

    if paths_cfg is None:
        paths_cfg = load_paths_config(_PROJECT_ROOT / "config" / "paths_config.json")

    src_bg = resolve_background(
        {"view_id": src_view, "original_view_id": src_orig_view, "goal_side": eff_goal_side},
        paths_cfg,
    )
    dst_bg = resolve_background(
        {"view_id": dst_view, "original_view_id": raw_target_base, "goal_side": eff_goal_side},
        paths_cfg,
    )
    src_pitch = Pitch(bg_ctx=src_bg)
    dst_pitch = Pitch(bg_ctx=dst_bg)

    same_physical_view = (src_view == dst_view and src_orig_view == raw_target_base)
    oct_delta = _yaw_octant_delta(src_view, dst_view, eff_goal_side)

    def _project_point(
        sx: float,
        sy: float,
        *,
        is_defense_chain: bool = False,
        is_gk: bool = False,
    ) -> tuple[float, float]:
        if same_physical_view:
            return _clamp_entity_pos(float(sx), float(sy), dst_view, is_defense_chain=is_defense_chain, is_gk=is_gk)
        lx, ly = _src_screen_to_world(sx, sy, src_pitch, src_view, dst_view, eff_goal_side)
        dx, dy = _world_to_dst_screen(lx, ly, dst_pitch)
        return _clamp_entity_pos(dx, dy, dst_view, is_defense_chain=is_defense_chain, is_gk=is_gk)

    # 1. Project all entities (preserving entity_id, player_id, club_id, kit_id, actions & durations 1:1)
    if not same_physical_view:
        for ent in tl.get("entities", []):
            is_def_chain = bool(ent.get("is_defense_chain") or ent.get("is_attack_support"))
            eid = str(ent.get("entity_id") or "").lower()
            is_gk = (eid == "player_gk") or (str(ent.get("role") or "").lower() == "gk")

            sp = ent.get("spawn_offset") or {"x": 1280.0, "y": 800.0}
            cur_src_x, cur_src_y = float(sp.get("x", 1280.0)), float(sp.get("y", 800.0))
            cur_dst_x, cur_dst_y = _project_point(
                cur_src_x, cur_src_y, is_defense_chain=is_def_chain, is_gk=is_gk
            )
            ent["spawn_offset"] = {"x": cur_dst_x, "y": cur_dst_y}

            if ent.get("view"):
                if is_gk:
                    ent["view"] = (
                        "CAM_front"
                        if _is_front_like(dst_view)
                        else ("CAM_side_left" if eff_goal_side == "away" else "CAM_side_right")
                    )
                else:
                    ent["view"] = _rotate_cam_octant(str(ent["view"]), oct_delta)

            for act in ent.get("actions", []):
                routes = act.get("routes")
                if isinstance(routes, list) and routes:
                    new_routes: list[dict[str, Any]] = []
                    last_src_rx, last_src_ry = 0.0, 0.0
                    last_dst_rx, last_dst_ry = 0.0, 0.0
                    for rk in routes:
                        rx = float(rk.get("x", 0.0))
                        ry = float(rk.get("y", 0.0))
                        pt_dst_x, pt_dst_y = _project_point(
                            cur_src_x + rx,
                            cur_src_y + ry,
                            is_defense_chain=is_def_chain,
                            is_gk=is_gk,
                        )
                        rel_x = round(pt_dst_x - cur_dst_x, 2)
                        rel_y = round(pt_dst_y - cur_dst_y, 2)
                        new_rk = dict(rk)
                        new_rk["x"] = rel_x
                        new_rk["y"] = rel_y
                        new_routes.append(new_rk)
                        last_src_rx, last_src_ry = rx, ry
                        last_dst_rx, last_dst_ry = rel_x, rel_y
                    act["routes"] = new_routes

                    # Recompute 8-way sprite orientation in destination view
                    if is_gk:
                        act["view"] = (
                            "CAM_front"
                            if _is_front_like(dst_view)
                            else ("CAM_side_left" if eff_goal_side == "away" else "CAM_side_right")
                        )
                    else:
                        base_rot = _rotate_cam_octant(str(act.get("view") or ent.get("view") or "CAM_front"), oct_delta)
                        act_id_low = str(act.get("action_id") or "").strip().lower()
                        # Preserve ball/target-facing orientation for jockey_defend, disappointed, idle
                        # instead of overwriting with sideways shift vector (CAM_side_right).
                        if act_id_low in ("jockey_defend", "disappointed", "idle"):
                            act["view"] = base_rot
                        elif math.hypot(last_dst_rx, last_dst_ry) >= 10.0:
                            act["view"] = _cam_view_from_screen_vec(last_dst_rx, last_dst_ry, base_rot)
                        else:
                            act["view"] = base_rot

                    cur_src_x += last_src_rx
                    cur_src_y += last_src_ry
                    cur_dst_x += last_dst_rx
                    cur_dst_y += last_dst_ry
                elif act.get("view"):
                    if is_gk:
                        act["view"] = (
                            "CAM_front"
                            if _is_front_like(dst_view)
                            else ("CAM_side_left" if eff_goal_side == "away" else "CAM_side_right")
                        )
                    else:
                        act["view"] = _rotate_cam_octant(str(act["view"]), oct_delta)

    # 2. Project ball & props through canonical (lx, ly, lz) preserving exact t_start / t_end
    if not same_physical_view:
        for prop in tl.get("props", []):
            for seg in prop.get("mode_timeline", []):
                anim = seg.get("anim")
                if not isinstance(anim, dict):
                    continue
                pos_keys = anim.get("pos")
                if not isinstance(pos_keys, list) or not pos_keys:
                    continue
                new_pos: list[dict[str, Any]] = []
                new_scale: list[dict[str, Any]] = []
                for kf in pos_keys:
                    sx = float(kf.get("x", 1280.0))
                    sy = float(kf.get("y", 800.0))
                    src_gy = float(kf.get("ground_y", sy))
                    z_px = max(0.0, src_gy - sy)

                    lx, ly = _src_screen_to_world(sx, src_gy, src_pitch, src_view, dst_view, eff_goal_side)
                    dst_x, dst_gy = _world_to_dst_screen(lx, ly, dst_pitch)
                    dst_x = max(20.0, min(2540.0, dst_x))
                    dst_gy = max(200.0, min(1400.0, dst_gy))
                    src_sc = _depth_scale(src_gy, src_bg)
                    dst_sc = _depth_scale(dst_gy, dst_bg)
                    z_ratio = max(0.55, min(1.85, dst_sc / max(0.20, src_sc)))
                    dst_z = z_px * z_ratio

                    dst_y = round(dst_gy - dst_z, 2)
                    dst_gy_r = round(dst_gy, 2)
                    new_kf = dict(kf)
                    new_kf["x"] = round(dst_x, 2)
                    new_kf["y"] = dst_y
                    new_kf["ground_y"] = dst_gy_r
                    new_pos.append(new_kf)
                    new_scale.append({"t": kf.get("t", 0.0), "s": _ball_scale_for_y(dst_gy_r, dst_bg)})

                anim["pos"] = new_pos
                if "scale" in anim:
                    anim["scale"] = new_scale

    # 3. Update view & background render metadata (never altering duration_sec, t_shot, t_goal, match_context)
    render["view_id"] = dst_view
    render["original_view_id"] = raw_target_base
    render["goal_side"] = eff_goal_side
    render["is_away_goal"] = (eff_goal_side == "away")
    if dst_bg.get("bg_src"):
        render["bg_src"] = dst_bg["bg_src"]
    if out_name:
        render["out_name"] = out_name
        tl["out_name"] = out_name

    # Keep playbook mirror consistent if attached
    if isinstance(tl.get("playbook"), dict):
        tl["playbook"]["view"] = raw_target_base
        tl["playbook"]["view_id"] = dst_view
        tl["playbook"]["goal_side"] = eff_goal_side
        tl["playbook"]["is_away_goal"] = (eff_goal_side == "away")

    # 4. Regenerate 9:16 broadcast camera track for destination view (no stale source pixel coords!)
    aspect = str(render.get("aspect_ratio") or (tl.get("playbook") or {}).get("aspect_ratio") or "9:16")
    if aspect == "9:16":
        zoom_mul = float((tl.get("playbook") or {}).get("zoom_multiplier", 1.0) or 1.0)
        tl["camera_track"] = []
        virtual_cam = build_broadcast_camera(tl, dst_pitch, zoom_multiplier=zoom_mul)
        if virtual_cam:
            tl["camera_track"] = virtual_cam
            tl["camera_track_source"] = "virtual_broadcast"
            tl["camera_mode"] = "follow"
            tl["compensate_target_depth"] = False

    ge = tl.get("goal_event") or render.get("goal_event") or {}
    tl["world_state_meta"] = {
        "mode": "simulate_once_project_n",
        "source_view": src_orig_view,
        "projected_view": raw_target_base,
        "goal_side": eff_goal_side,
        "duration_sec": float(render.get("duration_sec") or tl.get("duration_sec") or 0.0),
        "t_shot": ge.get("t_shot"),
        "t_goal": ge.get("t_goal"),
    }
    return tl
