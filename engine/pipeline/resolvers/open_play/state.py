"""Layer 1: Shared PlayState, StepContext, coordinate/view helpers, and shared Layer-2 helpers."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import math

from pipeline.core.common import require, Z_SHOOTER, Z_GK, Z_BALL
from pipeline.core.pitch import Pitch
from pipeline.core.vector_math import (
    resolve_actor_view_from_vectors,
    compute_lead_pass_target,
    project_3d_ball_to_canvas,
    compute_smart_camera_framing,
)
from pipeline.physics.ball_physics import get_ball_scale, get_action_view_offset
from pipeline.physics.player_physics import get_player_scale, load_player_config
from pipeline.playbook_helpers import (
    rotate_cam_view,
    get_action_duration,
    get_action_contact_screen_offset,
    init_base_timeline,
    calculate_smart_camera_framing,
    get_celebration_camera_offset_y,
    CAMERA_OCTANTS,
    get_octant_distance,
    get_octant_signed_distance,
    compute_relative_turn_view,
    should_execute_turn_transition,
)
from pipeline.playbook_models import OpenPlayPlaybook, PlayStep, StepType
from pipeline.resolvers.open_play.timing import (
    load_action_contact_timing,
    load_turn_anchors,
    load_open_play_timing,
    load_timing_config,
    load_transition_config,
)

def resolve_pos_to_screen(pos_val: Any, pitch: Pitch, default_pos: Tuple[float, float] = (1280.0, 720.0)) -> Tuple[float, float]:
    """Wandelt beliebige Positionsangaben (Meter-Tupel [x, y], Screen-Pixel Dict {'x': .., 'y': ..}) in Screen-Koordinaten um."""
    if pos_val is None:
        return default_pos
    if isinstance(pos_val, dict):
        if "x" in pos_val and "y" in pos_val:
            return (float(pos_val["x"]), float(pos_val["y"]))
        if "goal_dist_m" in pos_val and "lateral_m" in pos_val:
            from pipeline.core.pitch import goal_relative_to_logical
            is_front = bool(getattr(pitch, "is_front", False))
            is_away = bool(getattr(pitch, "is_away", False))
            view_id = "front_view" if is_front else "side_view"
            gs = "away" if is_away else "home"
            lx, ly = goal_relative_to_logical(pos_val["goal_dist_m"], pos_val["lateral_m"], view_id, gs)
            return pitch.logical_to_screen(lx, ly)
        if pos_val:
            raise ValueError(
                f"Unsupported position dict keys {sorted(pos_val.keys())}: "
                "expected {'x', 'y'}, {'goal_dist_m', 'lateral_m'}, or [logical_x, logical_y] meter list."
            )
        return default_pos
    if isinstance(pos_val, (list, tuple)) and len(pos_val) >= 2:
        lx, ly = float(pos_val[0]), float(pos_val[1])
        # Bei typischen Meter-Werten (Absolutwert <= 60m) per Homographie umrechnen
        if abs(lx) <= 60.0 and abs(ly) <= 40.0:
            if getattr(pitch, "is_front", False) and getattr(pitch, "is_away", False) and lx > 0.0:
                return pitch.logical_to_screen(-lx, -ly)
            return pitch.logical_to_screen(lx, ly)
        return (lx, ly)
    return default_pos


def default_attack_step_target(
    start_pos: Tuple[float, float],
    ctx: Any,
    step_px: float = 120.0,
) -> Tuple[float, float]:
    """Returns a goal-aware fallback target_pos when step.target_pos is omitted."""
    if getattr(ctx, "is_front", False):
        return (round(float(start_pos[0]), 2), round(float(start_pos[1]) - step_px, 2))
    dir_x = 1.0 if getattr(ctx, "is_away_goal", False) else -1.0
    return (round(float(start_pos[0]) + dir_x * step_px, 2), round(float(start_pos[1]), 2))


def resolve_actor_id(actor_name: Optional[str], playbook: Optional[OpenPlayPlaybook], default_role: str = "striker") -> str:
    """Löst einen Akteur (entweder direkte player_id wie 'fullkrug' oder Rollen-Alias wie 'striker') zu einer echten player_id auf."""
    if not actor_name:
        actor_name = default_role
    actor_str = str(actor_name).strip()
    cast = getattr(playbook, "cast", None) or (playbook.get("cast") if isinstance(playbook, dict) else None)
    if cast:
        if hasattr(cast, actor_str):
            val = getattr(cast, actor_str)
            if val:
                return str(val).strip()
        elif isinstance(cast, dict) and actor_str in cast:
            val = cast[actor_str]
            if val:
                return str(val).strip()
    # Fallback für Standard-Rollen, falls im Cast nichts hinterlegt ist
    default_role_map = {
        "striker": "fullkrug",
        "passer": "weiser",
        "attacker": "fullkrug",
        "defender": "stark",
        "gk": "bredlow",
    }
    if actor_str in default_role_map:
        return default_role_map[actor_str]
    return actor_str


@dataclass
class StepContext:
    project_root: Path
    pitch: Pitch
    bg_ctx: Dict[str, Any]
    view_id_str: str
    is_front: bool
    is_away_goal: bool
    direction: float
    fps: float = 30.0
    playbook: Optional[OpenPlayPlaybook] = None


def get_step_ball_scale(ground_y: float, ctx: StepContext) -> float:
    """SSOT Ball-Scale für Open-Play-Timeline:
    Für alle Views (front_view & side_view) ist use_projection_scale aktiv,
    wodurch der Compositor via scale_from_y über ground_y skaliert -> Keyframe-Scale = 1.0!
    """
    return 1.0


def is_eight_way_active(ctx: Any) -> bool:
    """Prüft, ob der 8-Kamera-Oktanten-Modus aktiv ist:
    Standardmäßig True (SSOT 8-Kamera-Standard).
    Nur wenn explizit playbook.use_eight_way == False gesetzt ist, wird auf 4 Kameras zurückgefallen.
    """
    if not ctx or not getattr(ctx, "playbook", None):
        return True
    pb = ctx.playbook
    if hasattr(pb, "use_eight_way"):
        return bool(pb.use_eight_way)
    if isinstance(pb, dict) and "use_eight_way" in pb:
        return bool(pb["use_eight_way"])
    return True


def determine_step_view(
    step: Optional[PlayStep],
    dx: float,
    dy: float,
    ctx: StepContext,
    current_view: Optional[str] = None,
    default_front: str = "CAM_back",
    use_eight_way: Optional[bool] = None,
) -> str:
    """Bestimmt die mathematisch exakte, konsistente Blickrichtung für einen Schritt
    basierend auf dem Bewegungsvektor (resolve_actor_view_from_vectors) oder X- vs. Y-Dominanz.
    """
    # 1. Manuelles Override aus PlayStep (falls explizit gesetzt und nicht 'auto')
    if step and getattr(step, "view_override", None) and step.view_override not in ("auto", None, ""):
        return step.view_override

    eight_way = is_eight_way_active(ctx) if use_eight_way is None else use_eight_way

    # 2. Vektorbasierte Auflösung über 8-Oktanten bzw. 4-Quadranten
    vec_view = resolve_actor_view_from_vectors(
        (0.0, 0.0),
        (dx, dy),
        camera_view=ctx.view_id_str,
        fallback_view=current_view or default_front,
        use_eight_way=eight_way,
    )

    # 3. Wenn der Akteur bereits eine Perspektive hat:
    if current_view:
        if eight_way:
            # Bei 8 Kameras: Leichter Richtungswechsel (1 Oktant / ±45°) -> direkter, nahtloser Wechsel in HUB_RUN!
            # Starker Richtungswechsel (>= 2 Oktanten / >= 90°) ohne Turn -> Beibehaltung der Ausgangsperspektive.
            oct_dist = get_octant_distance(current_view, vec_view)
            if oct_dist <= 1:
                return vec_view
            return current_view
        else:
            return current_view

    return vec_view


def load_dribble_anchors(
    project_root: Path, action_id: str = "fast_run", view_id: str = "CAM_back"
) -> Dict[str, Tuple[float, float]]:
    """Liest die Dribbling-Fußanker ('right', 'left', 'contact') direkt aus fast_run.json (SSOT).
    Gibt relative Offsets (dx, dy) bezüglich des Spieler-Pivots (512.0, 900.0) zurück.
    """
    cfg_path = project_root / "config" / "actions" / "locomotion" / f"{action_id}.json"
    if not cfg_path.exists():
        cfg_path = project_root / "config" / "actions" / "locomotion" / "fast_run.json"

    out: Dict[str, Tuple[float, float]] = {}
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            v_cfg = cfg.get("anchors_by_view", {}).get(view_id, {})
            c_anc = v_cfg.get("contact_anchor", {})
            if isinstance(c_anc, dict) and "x" in c_anc and "y" in c_anc:
                cx = float(c_anc["x"])
                cy = float(c_anc["y"])
                out["contact"] = ((cx - 960.0 if cx > 700.0 else cx - 512.0) if abs(cx) > 150.0 else cx, cy - 900.0 if abs(cy) > 150.0 else cy)
            ancs = v_cfg.get("anchors", {})
            if isinstance(ancs, dict):
                for k in ("right", "left"):
                    pt = ancs.get(k)
                    if isinstance(pt, dict) and "x" in pt and "y" in pt:
                        px = float(pt["x"])
                        py = float(pt["y"])
                        out[k] = ((px - 960.0 if px > 700.0 else px - 512.0) if abs(px) > 150.0 else px, py - 900.0 if abs(py) > 150.0 else py)
        except Exception:
            pass

    default_c = out.get("contact", (225.0 if "right" in view_id else (-225.0 if "left" in view_id else 25.0), 0.0))
    if "right" not in out:
        out["right"] = default_c
    if "left" not in out:
        out["left"] = default_c
    if "contact" not in out:
        out["contact"] = out["right"]
    return out


def resolve_flank_pass_action(
    step: Any,
    passer: str,
    pass_start_pos: Tuple[float, float],
    pass_target_pos: Tuple[float, float],
    dx_p: float,
    state: Any,
    ctx: Any,
) -> str:
    """SSOT-Regel fuer Flanken: `chip_l/r` nur bei explizitem `chip_cross` oder
    aus dem Lauf/Dribbling nahe der Aussenbahn (|lateral_m| >= 22 m, nicht nach Klaerung);
    sonst `pass_l/r` (Halbfeld, 2. Ball, Stand-Flanke).
    """
    _sp_raw = getattr(step, "start_pos", None)
    _tp_raw = getattr(step, "target_pos", None)
    _s_lat = _sp_raw.get("lateral_m") if isinstance(_sp_raw, dict) else getattr(_sp_raw, "lateral_m", None)
    _t_lat = _tp_raw.get("lateral_m") if isinstance(_tp_raw, dict) else getattr(_tp_raw, "lateral_m", None)
    if _s_lat is not None and _t_lat is not None:
        _s_lat, _t_lat = float(_s_lat), float(_t_lat)
    else:
        try:
            _, _s_lat = ctx.pitch.screen_to_logical(pass_start_pos[0], pass_start_pos[1])
            _, _t_lat = ctx.pitch.screen_to_logical(pass_target_pos[0], pass_target_pos[1])
        except Exception:
            _s_lat, _t_lat = (1.0, 0.0) if dx_p >= 0 else (0.0, 1.0)

    _prev_passer_acts = state.entity_actions.get(passer) or []
    _prev_passer_aid = str(_prev_passer_acts[-1].get("action_id") or "").lower() if _prev_passer_acts else ""
    _from_run_or_carry = any(
        tok in _prev_passer_aid for tok in ("dribble", "fast_run", "sprint", "jog", "run_with_ball")
    )
    _was_after_clearance = bool(isinstance(state.last_pass_info, dict) and state.last_pass_info.get("is_clearance"))
    _explicit_chip = (str(getattr(step, "flank_type", "") or "").lower() == "chip_cross")
    _use_chip_flank = _explicit_chip or (
        _from_run_or_carry and (not _was_after_clearance) and abs(float(_s_lat)) >= 22.0
    )

    _foot_pref = str(getattr(step, "pass_foot", "auto") or "auto").lower()
    if _foot_pref == "left":
        _use_left_foot = True
    elif _foot_pref == "right":
        _use_left_foot = False
    else:
        _use_left_foot = (_s_lat > _t_lat)

    if _use_chip_flank:
        return "chip_l" if _use_left_foot else "chip_r"
    return "pass_l" if _use_left_foot else "pass_r"


def _predict_next_step_ball_target(
    actor: str,
    anchor_pos: Tuple[float, float],
    post_view: str,
    next_step: Optional[Any],
    state: Any,
    ctx: Any,
) -> Optional[Tuple[float, float]]:
    """Berechnet vorausschauend den idealen Ball-Zielpunkt am Ende eines Carry- oder Turn-Steps,
    damit der Ball bei nachfolgendem Turn exakt am Start-Anker bzw. bei nachfolgendem
    Pass/Flanke/Schuss exakt auf dem Kick-Treffpunkt (ohne Geister-Rutschen beim Ausholen) liegt.
    """
    if next_step is None:
        return None
    next_actor = resolve_actor_id(getattr(next_step, "actor", None) or actor, ctx.playbook, default_role="striker")
    if next_actor != actor:
        return None

    p_sc = get_player_scale(anchor_pos[1], ctx.bg_ctx)
    st_type = getattr(next_step, "step_type", "")

    # Falls der nächste Step eine explizite oder implizite Körperdrehung vorschaltet:
    turn_setting = getattr(next_step, "turn_transition", None)
    if turn_setting in ("turn_to_run_l", "turn_to_run_r", "fast_turn_180", True, "true"):
        forced_turn = turn_setting if turn_setting in ("turn_to_run_l", "turn_to_run_r", "fast_turn_180") else None
        if not forced_turn:
            target_pos_val = resolve_pos_to_screen(getattr(next_step, "target_pos", None), ctx.pitch, anchor_pos)
            dx_t = target_pos_val[0] - anchor_pos[0]
            forced_turn = "turn_to_run_l" if dx_t < -15.0 else "turn_to_run_r"
        anchors = load_turn_anchors(ctx.project_root, forced_turn, post_view)
        anc_start = anchors.get("start")
        if anc_start:
            return (round(anchor_pos[0] + anc_start[0] * p_sc, 2), round(anchor_pos[1] + anc_start[1] * p_sc, 2))

    if st_type == "turn":
        turn_act_req = getattr(next_step, "action_override", None) or "turn_to_run_r"
        anchors = load_turn_anchors(ctx.project_root, turn_act_req, post_view)
        anc_start = anchors.get("start")
        if anc_start:
            return (round(anchor_pos[0] + anc_start[0] * p_sc, 2), round(anchor_pos[1] + anc_start[1] * p_sc, 2))
        return None

    if st_type in ("skill", "trick"):
        skill_action = getattr(next_step, "action_override", None) or getattr(next_step, "skill_type", "roulette")
        from pipeline.playbook_helpers import get_action_contact_screen_offset
        anc_x, anc_y = get_action_contact_screen_offset(
            skill_action, post_view, p_sc, ctx.project_root / "config" / "actions"
        )
        return (round(anchor_pos[0] + anc_x, 2), round(anchor_pos[1] + anc_y, 2))

    if st_type == "tackle":
        tackle_action = getattr(next_step, "action_override", None) or "clean_tackle"
        from pipeline.playbook_helpers import get_action_contact_screen_offset
        anc_x, anc_y = get_action_contact_screen_offset(
            tackle_action, post_view, p_sc, ctx.project_root / "config" / "actions"
        )
        return (round(anchor_pos[0] + anc_x, 2), round(anchor_pos[1] + anc_y, 2))

    if st_type in ("pass", "flank"):
        style = getattr(next_step, "pass_style", None) or "flat"
        is_flank_step = (st_type == "flank" or style == "cross")
        pass_target_pos = resolve_pos_to_screen(getattr(next_step, "target_pos", None), ctx.pitch, (anchor_pos[0] + 180.0, anchor_pos[1]))
        dx_p = pass_target_pos[0] - anchor_pos[0]
        dy_p = pass_target_pos[1] - anchor_pos[1]
        if getattr(next_step, "action_override", None):
            pass_action = next_step.action_override
        elif is_flank_step:
            pass_action = resolve_flank_pass_action(
                next_step, actor, anchor_pos, pass_target_pos, dx_p, state, ctx
            )
        elif style == "chip":
            p_foot = getattr(next_step, "pass_foot", "auto")
            if p_foot == "left":
                pass_action = "chip_l"
            elif p_foot == "right":
                pass_action = "chip_r"
            else:
                _sp_raw = getattr(next_step, "start_pos", None)
                _tp_raw = getattr(next_step, "target_pos", None)
                _s_lat = _sp_raw.get("lateral_m") if isinstance(_sp_raw, dict) else getattr(_sp_raw, "lateral_m", None)
                _t_lat = _tp_raw.get("lateral_m") if isinstance(_tp_raw, dict) else getattr(_tp_raw, "lateral_m", None)
                if _s_lat is not None and _t_lat is not None:
                    pass_action = "chip_l" if float(_s_lat) > float(_t_lat) else "chip_r"
                else:
                    pass_action = "chip_r" if anchor_pos[0] >= 960.0 else "chip_l"
        elif style == "through_ball":
            pass_action = "pass_r" if anchor_pos[0] >= 960.0 else "pass_l"
        else:
            pass_action = "pass_r"

        passer_view = determine_step_view(next_step, dx_p, dy_p, ctx, current_view=post_view, default_front="CAM_back")
        from pipeline.playbook_helpers import get_action_contact_screen_offset
        anc_x, anc_y = get_action_contact_screen_offset(
            pass_action, passer_view, p_sc, ctx.project_root / "config" / "actions"
        )
        return (round(anchor_pos[0] + anc_x, 2), round(anchor_pos[1] + anc_y, 2))

    if st_type == "finish":
        f_type = (getattr(next_step, "finish_type", None) or "powershot").lower()
        if f_type in ("header", "flying_header", "scissor", "scissor_kick", "overhead_kick", "bicycle_kick"):
            return None
        f_foot = getattr(next_step, "finish_foot", None) or "right"
        if getattr(next_step, "action_override", None):
            f_action = next_step.action_override
        elif f_type in ("tap_in", "tapin", "square_finish", "lob", "lob_finish"):
            f_action = "pass_l" if f_foot in ("left", "l") else "pass_r"
        elif f_type == "volley":
            f_action = "volley_l" if f_foot in ("left", "l") else "volley_r"
        elif f_type == "chip":
            f_action = "chip_l" if f_foot in ("left", "l") else "chip_r"
        else:
            f_action = "powershot_l" if f_foot in ("left", "l") else "powershot_r"
        shooter_view = determine_step_view(next_step, 0.0, -1.0, ctx, current_view=post_view, default_front="CAM_back")
        if (
            ctx.is_front
            and is_eight_way_active(ctx)
            and (not getattr(next_step, "view_override", None) or getattr(next_step, "view_override", None) in ("auto", ""))
        ):
            if post_view in ("CAM_side_right", "CAM_front_right"):
                shooter_view = "CAM_back_right"
            elif post_view in ("CAM_side_left", "CAM_front_left"):
                shooter_view = "CAM_back_left"
        from pipeline.playbook_helpers import get_action_contact_screen_offset
        anc_x, anc_y = get_action_contact_screen_offset(
            f_action, shooter_view, p_sc, ctx.project_root / "config" / "actions"
        )
        return (round(anchor_pos[0] + anc_x, 1), round(anchor_pos[1] + anc_y, 1))

    if st_type in ("carry", "run"):
        drib_act = getattr(next_step, "action_override", None) or "fast_run"
        next_target = resolve_pos_to_screen(
            getattr(next_step, "target_pos", None),
            ctx.pitch,
            default_attack_step_target(anchor_pos, ctx, 120.0),
        )
        dx_c = next_target[0] - anchor_pos[0]
        dy_c = next_target[1] - anchor_pos[1]
        c_view = determine_step_view(next_step, dx_c, dy_c, ctx, current_view=post_view, default_front="CAM_back")
        d_ancs = load_dribble_anchors(ctx.project_root, drib_act, c_view)
        anc_r = d_ancs["right"]
        return (round(anchor_pos[0] + anc_r[0] * p_sc, 2), round(anchor_pos[1] + anc_r[1] * p_sc, 2))

    return None


@dataclass
class PlayState:
    ctx: Optional[StepContext] = None
    current_time: float = 0.0
    ball_pos: Tuple[float, float] = (1280.0, 720.0)
    ball_carrier: Optional[str] = None
    entity_actions: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    entity_spawns: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    entity_positions: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    entity_end_times: Dict[str, float] = field(default_factory=dict)
    entity_views: Dict[str, str] = field(default_factory=dict)
    mode_timeline: List[Dict[str, Any]] = field(default_factory=list)
    cam_keyframes: List[Dict[str, Any]] = field(default_factory=list)
    direct_flank_finish: Optional[Dict[str, Any]] = None
    victim_behaviors: Dict[str, str] = field(default_factory=dict)
    tackle_opponents: List[Tuple[str, str]] = field(default_factory=list)
    bound_ball_actor: Optional[str] = None
    last_pass_info: Optional[Dict[str, Any]] = None
    last_passer_pos: Optional[Tuple[float, float]] = None
    last_passer_actor: Optional[str] = None
    wall_entities: List[Dict[str, Any]] = field(default_factory=list)
    pending_deadball_runup: Optional[Dict[str, Any]] = None
    free_kick_deadball_info: Optional[Dict[str, Any]] = None
    track_action_windows: Dict[Tuple[str, int], Dict[str, Any]] = field(default_factory=dict)

    def schedule_actor_action(
        self,
        actor: str,
        action_id: str,
        t_start: float,
        dur: float,
        start_pos: Tuple[float, float],
        target_pos: Tuple[float, float],
        view: str = "CAM_front",
        loop: bool = False,
        start_frame: int = 1,
        frame_sequence: Optional[List[int]] = None,
        routes: Optional[List[Dict[str, Any]]] = None,
    ):
        """Plant eine Aktion für einen Akteur ein.

        Schließt automatisch Lücken mit idle/run zur perfekten Timeline-Synchronisation
        und behält dabei konsistente Blickrichtungen bei.
        """
        if actor not in self.entity_actions:
            self.entity_actions[actor] = []
            self.entity_spawns[actor] = start_pos
            self.entity_positions[actor] = start_pos
            self.entity_end_times[actor] = 0.0
            if actor not in self.entity_views:
                self.entity_views[actor] = view

        cur_end = self.entity_end_times[actor]
        cur_pos = self.entity_positions[actor]

        # Lücke schließen, falls vorhanden
        if t_start > cur_end + 0.01:
            gap_dur = round(t_start - cur_end, 3)
            dx_gap = round(start_pos[0] - cur_pos[0], 2)
            dy_gap = round(start_pos[1] - cur_pos[1], 2)
            # Kleine Koordinaten-Diskrepanzen (z.B. nach Drehung oder Fuß-Offset <= 25px) als Idle behandeln, kein Drift-Sprint!
            if math.hypot(dx_gap, dy_gap) <= 25.0:
                gap_action = "idle"
                dx_gap = 0.0
                dy_gap = 0.0
                start_pos = cur_pos
            else:
                gap_action = "fast_run"

            last_view = self.entity_views.get(actor, view)

            if gap_action == "idle":
                gap_view = last_view  # Im Stillstand Blickrichtung NICHT flippen!
            else:
                if self.ctx:
                    gap_view = determine_step_view(None, dx_gap, dy_gap, self.ctx, current_view=last_view, default_front="CAM_back")
                else:
                    gap_view = "CAM_back" if dy_gap < 0 else last_view

            self.entity_actions[actor].append({
                "action_id": gap_action,
                "duration_sec": gap_dur,
                "view": gap_view,
                "loop_allowed": True,
                "start_frame": 1,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": gap_dur, "x": dx_gap, "y": dy_gap}
                ]
            })
            self.entity_positions[actor] = start_pos
            self.entity_end_times[actor] = t_start
            self.entity_views[actor] = gap_view

        # Haupt-Aktion einplanen (Invarianz: Route startet immer an der tatsächlichen aktuellen Entity-Position)
        actual_origin = self.entity_positions[actor]
        dx = round(target_pos[0] - actual_origin[0], 2)
        dy = round(target_pos[1] - actual_origin[1], 2)
        self.entity_actions[actor].append({
            "action_id": action_id,
            "duration_sec": dur,
            "view": view,
            "loop_allowed": loop,
            "start_frame": start_frame,
            "routes": routes or [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": dur, "x": dx, "y": dy}
            ]
        })
        if frame_sequence:
            self.entity_actions[actor][-1]["frame_sequence"] = list(frame_sequence)
        self.entity_positions[actor] = target_pos
        effective_start = max(cur_end, t_start)
        self.entity_end_times[actor] = round(effective_start + dur, 3)
        self.entity_views[actor] = view

    def add_ball_segment(
        self,
        t_start: float,
        t_end: float,
        pos_keys: List[Dict[str, Any]],
        scale_keys: List[Dict[str, Any]],
        rot_keys: List[Dict[str, Any]],
        z_index: Optional[float] = None,
        prop_mode_id: Optional[str] = None,
    ):
        """Fügt ein Segment zur mode_timeline des Balls hinzu (mit relativer Zeit für anim)."""
        if z_index is None:
            z_index = Z_BALL if (self.ctx is None or self.ctx.is_front) else 3150.0
        dur = max(0.01, t_end - t_start)
        rel_pos = []
        for k in pos_keys:
            rk = {"t": round(k["t"] - t_start, 4), "x": round(k["x"], 2), "y": round(k["y"], 2)}
            if "ground_y" in k:
                rk["ground_y"] = round(k["ground_y"], 2)
            rel_pos.append(rk)

        rel_scale = [{"t": round(k["t"] - t_start, 4), "s": round(k["s"], 3)} for k in scale_keys]
        rel_rot = [{"t": round(k["t"] - t_start, 4), "r": round(k["r"], 2)} for k in rot_keys]

        if prop_mode_id is None:
            is_moving = False
            if len(pos_keys) > 1:
                dx = abs(pos_keys[-1]["x"] - pos_keys[0]["x"])
                dy = abs(pos_keys[-1]["y"] - pos_keys[0]["y"])
                if dx > 1.0 or dy > 1.0:
                    is_moving = True
            if any(abs(k.get("r", 0.0)) > 0.1 for k in rot_keys):
                is_moving = True
            prop_mode_id = "ball_flight" if is_moving else "ball_still"

        seg = {
            "prop_mode_id": prop_mode_id,
            "t_start": round(t_start, 3),
            "t_end": round(t_end, 3),
            "z_index": z_index,
            "anim": {
                "pos": rel_pos,
                "scale": rel_scale,
                "rot": rel_rot
            }
        }
        self.mode_timeline.append(seg)


ROUTE_SPEED_MAX_MPS: Dict[str, float] = {
    "jog": 4.8,
    "run_up": 5.0,
    "fast_run": 7.2,
    "sprint": 8.5,
}


def _enforce_route_speed_budget(
    start_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    run_dur: float,
    action_id: str,
    pitch: Any,
    *,
    idle_buffer: float = 0.0,
) -> Tuple[Tuple[float, float], float, float]:
    """Enforce realistic FIFA world-meter speed budget (`v_max`) for open-play routes.

    Step A: If `dist_m > v_max * run_dur` and `idle_buffer > 0`, borrow time from `idle_buffer`
            so the run starts earlier without exceeding `v_max`.
    Step B: If still over budget, preserve exact direction `(start -> target)` and clamp
            `start_pos` along that vector to `d_max = v_max * eff_dur` before `target_pos`.
    Returns `(eff_start_pos, eff_run_dur, remaining_idle_buffer)`.
    """
    aid = str(action_id or "fast_run").lower()
    if "jog" in aid:
        v_max = ROUTE_SPEED_MAX_MPS["jog"]
    elif "sprint" in aid:
        v_max = ROUTE_SPEED_MAX_MPS["sprint"]
    elif "run_up" in aid:
        v_max = ROUTE_SPEED_MAX_MPS["run_up"]
    else:
        v_max = ROUTE_SPEED_MAX_MPS["fast_run"]

    eff_dur = max(0.15, float(run_dur))
    rem_idle = max(0.0, float(idle_buffer))
    try:
        lx0, ly0 = pitch.screen_to_logical(float(start_pos[0]), float(start_pos[1]))
        lx1, ly1 = pitch.screen_to_logical(float(target_pos[0]), float(target_pos[1]))
        dx_m = float(lx1) - float(lx0)
        dy_m = float(ly1) - float(ly0)
        dist_m = math.hypot(dx_m, dy_m)
    except Exception:
        return start_pos, round(eff_dur, 3), round(rem_idle, 3)

    if dist_m <= v_max * eff_dur + 1e-3:
        return start_pos, round(eff_dur, 3), round(rem_idle, 3)

    # Step A: Borrow from idle buffer before the run
    needed_dur = dist_m / v_max
    if rem_idle > 0.0:
        borrow = min(rem_idle, needed_dur - eff_dur)
        eff_dur += borrow
        rem_idle -= borrow

    if dist_m <= v_max * eff_dur + 1e-3:
        return start_pos, round(eff_dur, 3), round(rem_idle, 3)

    # Step B: Clamp start_pos along exact (start -> target) direction to d_max = v_max * eff_dur
    d_max = v_max * eff_dur
    ratio = d_max / max(1e-6, dist_m)
    cl_lx = float(lx1) - dx_m * ratio
    cl_ly = float(ly1) - dy_m * ratio
    try:
        cx, cy = pitch.logical_to_screen(cl_lx, cl_ly)
        clamped_start = (round(float(cx), 2), round(float(cy), 2))
        return clamped_start, round(eff_dur, 3), round(rem_idle, 3)
    except Exception:
        return start_pos, round(eff_dur, 3), round(rem_idle, 3)


def _normalize_shot_outcome(raw_outcome: Optional[str]) -> str:
    """SSOT outcome normalizer mapping UI/free-kick/legacy outcomes to canonical finish outcomes:
    - 'saved' / 'save' / 'save_catch' / 'catch' / 'gk_catch' -> 'gk_catch'
    - 'rebound' / 'save_parry' / 'parry' / 'block' / 'gk_block' -> 'gk_block'
    - 'miss' / 'wide' / 'over' / 'miss_wide' -> 'miss_wide'
    - 'post' / 'crossbar' / 'miss_post' -> 'miss_post'
    - 'goal' (default) -> 'goal'
    """
    val = str(raw_outcome or "goal").strip().lower()
    if val in ("saved", "save", "save_catch", "catch", "gk_catch"):
        return "gk_catch"
    if val in ("rebound", "save_parry", "parry", "block", "gk_block"):
        return "gk_block"
    if val in ("miss", "wide", "over", "miss_wide", "missed"):
        return "miss_wide"
    if val in ("post", "crossbar", "miss_post") or "post" in val:
        return "miss_post"
    if val == "defender_block":
        return "defender_block"
    return "goal"


def _resolve_actor_kit(
    project_root: Path,
    eff_club: str,
    actor_id: str,
    p_cfg: Dict[str, Any],
    playbook: Any,
) -> str:
    """Resolves active kit for actor, falling back across rendered action dirs (>= 5 dirs)."""
    is_gk = (p_cfg.get("role") == "gk") or str(p_cfg.get("kit_id", "")).startswith("gk")
    away_team = getattr(playbook, "away_team", "")
    home_team = getattr(playbook, "home_team", "")

    if is_gk:
        if eff_club and eff_club == away_team:
            pref = getattr(playbook, "away_gk_kit", "") or getattr(playbook, "gk_kit", "") or p_cfg.get("kit_id") or "gk_away"
        else:
            pref = getattr(playbook, "home_gk_kit", "") or getattr(playbook, "gk_kit", "") or p_cfg.get("kit_id") or "gk_home"
        fallbacks = ("gk_away", "gk_home", "gk", "away", "home")
    else:
        if eff_club and eff_club == away_team:
            pref = getattr(playbook, "away_kit", "") or "away"
        elif eff_club and eff_club == home_team:
            pref = getattr(playbook, "home_kit", "") or "home"
        else:
            pref = p_cfg.get("kit_id") or getattr(playbook, "home_kit", "home")
        fallbacks = ("away", "home", "gk_away", "gk_home", "gk")

    candidates: List[str] = []
    for cand in (pref, p_cfg.get("kit_id"), *fallbacks):
        if cand and cand not in candidates:
            candidates.append(cand)

    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir

    _kit_fm = normalize_face_mode(getattr(playbook, "face_mode", None))
    act_root = resolve_actions_output_dir(project_root, face_mode=_kit_fm)
    if eff_club:
        for cand in candidates:
            p = act_root / eff_club / cand / actor_id
            if p.exists() and sum(1 for d in p.iterdir() if d.is_dir()) >= 5:
                return cand

    return pref or p_cfg.get("kit_id") or ("gk_away" if is_gk else "home")

