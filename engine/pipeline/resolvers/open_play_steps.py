"""
open_play_steps.py – Modulare Atomare Step-Resolver für Open-Play Spielzug-Ketten.

Architektur:
- Staffelstab-Prinzip: Genau ein Akteur führt zu jedem Zeitpunkt den Ball oder der Ball fliegt/rollt.
- Beliebige Kombinationen: tackle -> carry -> pass -> skill -> finish.
- C0-Ball-Kontinuität & Subpixel-Präzision über Segmentgrenzen hinweg.
- Volle Unterstützung für logische Meter-Koordinaten (API-Standard) und Screen-Pixel.
- Standardkonforme mode_timeline Segmentierung für den Engine-Compositor.
"""
from typing import Dict, Any, List, Tuple, Optional, Union
from pathlib import Path
import math
import json
from dataclasses import dataclass, field

from pipeline.core.common import require, Z_SHOOTER, Z_GK, Z_BALL
from pipeline.core.pitch import Pitch
from pipeline.physics.player_physics import get_player_scale, load_player_config
from pipeline.physics.ball_physics import get_ball_scale, get_action_view_offset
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
from pipeline.resolvers.referee_resolver import resolve_referees
from engine.pipeline.core.vector_math import (
    resolve_actor_view_from_vectors,
    compute_lead_pass_target,
    project_3d_ball_to_canvas,
    compute_smart_camera_framing,
)
from pipeline.resolvers.gk_resolver import resolve_goalkeeper
from pipeline.resolvers.shot_resolver import resolve_shot_physics
from pipeline.resolvers.shot_helpers import resolve_ball_target
from pipeline.resolvers.open_play_resolver import (
    load_action_contact_timing,
    load_turn_anchors,
    load_open_play_timing,
)
from pipeline.playbook_models import OpenPlayPlaybook, PlayStep, StepType


def resolve_pos_to_screen(pos_val: Any, pitch: Pitch, default_pos: Tuple[float, float] = (1280.0, 720.0)) -> Tuple[float, float]:
    """Wandelt beliebige Positionsangaben (Meter-Tupel [x, y], Screen-Pixel Dict {'x': .., 'y': ..}) in Screen-Koordinaten um."""
    if pos_val is None:
        return default_pos
    if isinstance(pos_val, dict):
        if "x" in pos_val and "y" in pos_val:
            return (float(pos_val["x"]), float(pos_val["y"]))
    if isinstance(pos_val, (list, tuple)) and len(pos_val) >= 2:
        lx, ly = float(pos_val[0]), float(pos_val[1])
        # Bei typischen Meter-Werten (Absolutwert <= 60m) per Homographie umrechnen
        if abs(lx) <= 60.0 and abs(ly) <= 40.0:
            if getattr(pitch, "is_front", False) and getattr(pitch, "is_away", False) and lx > 0.0:
                return pitch.logical_to_screen(-lx, -ly)
            return pitch.logical_to_screen(lx, ly)
        return (lx, ly)
    return default_pos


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


def prepare_tackle_handoffs(
    steps: List[PlayStep],
    pitch: Pitch,
    playbook: OpenPlayPlaybook,
    min_distance_m: float = 1.2,
) -> List[str]:
    """Keep a distinct counter recipient clear of the tackle contact point."""
    warnings: List[str] = []
    possession_types = {"carry", "skill", "pass", "flank", "finish", "clearance_fail"}

    def to_logical(pos: Any, fallback: Tuple[float, float]) -> Tuple[float, float]:
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            return pitch.screen_to_logical(float(pos["x"]), float(pos["y"]))
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            x, y = float(pos[0]), float(pos[1])
            if abs(x) <= 60.0 and abs(y) <= 40.0:
                return x, y
            return pitch.screen_to_logical(x, y)
        return fallback

    for index, tackle in enumerate(steps):
        if tackle.step_type != "tackle":
            continue

        tackler = resolve_actor_id(tackle.actor, playbook, default_role="defender")
        contact_pos = tackle.target_pos or tackle.start_pos
        contact_screen = resolve_pos_to_screen(contact_pos, pitch)
        contact_world = to_logical(contact_pos, pitch.screen_to_logical(*contact_screen))

        for candidate in steps[index + 1:]:
            if candidate.step_type not in possession_types:
                continue

            recipient = resolve_actor_id(candidate.actor, playbook, default_role="striker")
            position_field = "start_pos"
            raw_position = candidate.start_pos

            if candidate.step_type in ("pass", "flank") and recipient == tackler:
                receiver = candidate.secondary_actor
                if not receiver or resolve_actor_id(receiver, playbook) == tackler:
                    continue
                recipient = resolve_actor_id(receiver, playbook)
                position_field = "receiver_start_pos"
                raw_position = candidate.receiver_start_pos

            if recipient == tackler:
                continue

            if raw_position is None:
                raw_position = {"x": contact_screen[0], "y": contact_screen[1]}
            receiver_screen = resolve_pos_to_screen(raw_position, pitch, contact_screen)
            receiver_world = to_logical(raw_position, pitch.screen_to_logical(*receiver_screen))
            dx = float(receiver_world[0] - contact_world[0])
            dy = float(receiver_world[1] - contact_world[1])
            distance = math.hypot(dx, dy)

            if distance < min_distance_m:
                target_screen = resolve_pos_to_screen(candidate.target_pos, pitch, receiver_screen)
                target_world = to_logical(candidate.target_pos, pitch.screen_to_logical(*target_screen))
                move_x = float(target_world[0] - receiver_world[0])
                move_y = float(target_world[1] - receiver_world[1])
                move_len = math.hypot(move_x, move_y)
                if move_len < 1e-6:
                    move_x, move_y, move_len = dx, dy, distance
                if move_len < 1e-6:
                    move_x, move_y, move_len = 1.0, 0.0, 1.0
                corrected_world = (
                    float(contact_world[0]) + move_x / move_len * min_distance_m,
                    float(contact_world[1]) + move_y / move_len * min_distance_m,
                )
                if (
                    isinstance(raw_position, (list, tuple))
                    and len(raw_position) >= 2
                    and abs(float(raw_position[0])) <= 60.0
                    and abs(float(raw_position[1])) <= 40.0
                ):
                    corrected_position: Any = [round(corrected_world[0], 2), round(corrected_world[1], 2)]
                else:
                    corrected_screen = pitch.logical_to_screen(*corrected_world)
                    corrected_position = {"x": round(corrected_screen[0], 2), "y": round(corrected_screen[1], 2)}
                setattr(candidate, position_field, corrected_position)
                warnings.append(
                    f"Ballübergabe nach Tackle zu {recipient} wurde auf mindestens "
                    f"{min_distance_m:.1f} m Abstand gesetzt."
                )
            break

    return warnings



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



def load_timing_config(project_root: Path) -> Dict[str, Any]:
    """Lädt SSOT-Konfiguration aus open_play_timing.json."""
    timing_file = project_root / "config" / "playbooks" / "open_play_timing.json"
    if timing_file.exists():
        try:
            return json.loads(timing_file.read_text(encoding="utf-8-sig"))
        except Exception:
            pass
    return {}


def load_transition_config(project_root: Path) -> Dict[str, Any]:
    """Lädt SSOT-Konfiguration für Übergänge und Vektor-Schwellwerte aus open_play_timing.json."""
    data = load_timing_config(project_root)
    default_cfg = {
        "lateral_threshold_ratio": 1.6,
        "perspective_y_compensation": 1.3,
        "min_lateral_dx_px": 50.0,
        "turn_start_frame": 10,
        "turn_max_target_frame": 35
    }
    return data.get("transitions", default_cfg)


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


def resolve_turn_transition(
    project_root: Path,
    actor: str,
    from_view: str,
    to_view: str,
    dx: float,
    dy: float,
    fps: float = 30.0,
    forced_action: Optional[str] = None
) -> Tuple[str, str, int, int, float]:
    """Ermittelt die korrekte turn_to_run Action (turn_to_run_l oder turn_to_run_r), View,
    Startframe (Frame 10) und Endframe (bis Frame 35, geclampt auf max_frame)
    für einen weichen Körperdrehungs-Übergang über alle 8 Kameras.
    """
    if forced_action in ("turn_to_run_l", "turn_to_run_r", "fast_turn_180"):
        primary_action = forced_action
    elif forced_action and "180" in str(forced_action):
        primary_action = "fast_turn_180"
    elif from_view in CAMERA_OCTANTS and to_view in CAMERA_OCTANTS and from_view != to_view:
        oct_dist = get_octant_distance(from_view, to_view)
        if oct_dist == 4:
            primary_action = "fast_turn_180"
        else:
            signed_dist = get_octant_signed_distance(from_view, to_view)
            primary_action = "turn_to_run_r" if signed_dist > 0 else "turn_to_run_l"
    else:
        # Drehung nach links vs rechts
        if dx < -15.0 or "left" in to_view.lower():
            primary_action = "turn_to_run_l"
        else:
            primary_action = "turn_to_run_r"

    turn_view = from_view or "CAM_back"
    actual_action = primary_action

    # Prüfe ob primary_action für actor in turn_view existiert
    cands = list((project_root / "assets" / "actions").rglob(f"{actor}/{primary_action}/{turn_view}"))
    if not cands and not forced_action:
        # Fallback auf gespiegelte Drehung NUR wenn keine explizite Action forciert wurde!
        mirror_action = "turn_to_run_r" if primary_action == "turn_to_run_l" else "turn_to_run_l"
        cands_mirror = list((project_root / "assets" / "actions").rglob(f"{actor}/{mirror_action}/{turn_view}"))
        if cands_mirror:
            actual_action = mirror_action
            cands = cands_mirror

    max_frame = 30
    min_frame = 1
    if cands:
        png_files = sorted([int(f.stem) for f in cands[0].glob("*.png") if f.stem.isdigit()])
        if png_files:
            min_frame = min(png_files)
            max_frame = max(png_files)

    t_cfg = load_transition_config(project_root)
    cfg_start = int(t_cfg.get("turn_start_frame", 10))
    cfg_end = int(t_cfg.get("turn_max_target_frame", 35))

    start_frame = max(cfg_start, min_frame)
    end_frame = min(cfg_end, max_frame)
    if end_frame < start_frame:
        end_frame = max_frame

    frame_count = max(1, end_frame - start_frame + 1)
    dur = round(frame_count / fps, 3)

    return actual_action, turn_view, start_frame, end_frame, dur


def generate_turn_ball_keys(
    project_root: Path,
    action_id: str,
    view_id: str,
    pivot_pos: Tuple[float, float],
    p_sc: float,
    ctx: Any,
    t_start: float,
    turn_dur: float,
    s_frame: int,
    e_frame: int,
    start_ball_pos: Optional[Tuple[float, float]] = None,
    exit_ball_pos: Optional[Tuple[float, float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Erzeugt synchrone Ball-Keyframes für eine Körperdrehung (turn_to_run_l/r)
    exakt 1:1 entlang der 3 SSOT-Anchors aus turn_to_run_l/r.json:
    - Frame 10 (frac=0.0): 'start' Anchor
    - Frame 20 (frac=0.5): 'turn' Anchor
    - Frame 30 (frac=1.0): 'exit' Anchor (oder explizit übergebener exit_ball_pos)
    """
    anchors = load_turn_anchors(project_root, action_id, view_id)
    is_left = "turn_to_run_l" in action_id
    anc_start = anchors.get("start", (-65.0 if is_left else 65.0, -45.0))
    anc_turn = anchors.get("turn", (-140.0 if is_left else 140.0, -50.0))
    anc_exit = anchors.get("exit", (-190.0 if is_left else 190.0, -50.0))

    # Screen-Koordinaten der 3 Anker relativ zum Standfuß/Pivot (SSOT aus JSON, kein Überschreiben!)
    p_start = (pivot_pos[0] + anc_start[0] * p_sc, pivot_pos[1] + anc_start[1] * p_sc)
    p_turn = (pivot_pos[0] + anc_turn[0] * p_sc, pivot_pos[1] + anc_turn[1] * p_sc)
    if exit_ball_pos is not None:
        p_exit = (float(exit_ball_pos[0]), float(exit_ball_pos[1]))
    else:
        p_exit = (pivot_pos[0] + anc_exit[0] * p_sc, pivot_pos[1] + anc_exit[1] * p_sc)

    # Falls start_ball_pos nahezu identisch ist (C0-Übergang aus Carry), von dort starten,
    # ansonsten direkt am konfigurierten 'start'-Anchor aus der JSON beginnen
    if start_ball_pos is not None and math.hypot(start_ball_pos[0] - p_start[0], start_ball_pos[1] - p_start[1]) <= 35.0 * max(0.25, p_sc):
        p_init = start_ball_pos
    else:
        p_init = p_start

    # Falls 'turn' und 'exit' in der JSON exakt gleich gesetzt wurden, minimalen Vorwärts-Roll garantieren
    if exit_ball_pos is None and math.hypot(p_exit[0] - p_turn[0], p_exit[1] - p_turn[1]) < 0.5:
        dir_sign = -1.0 if is_left else 1.0
        p_exit = (p_exit[0] + dir_sign * 15.0 * p_sc, p_exit[1])

    num_keys = max(10, int(turn_dur * ctx.fps))
    ball_pos_keys = []
    ball_scale_keys = []
    ball_rot_keys = []

    rot_direction = -1.0 if is_left else 1.0

    for i in range(num_keys + 1):
        frac = float(i) / num_keys
        t_curr = round(t_start + frac * turn_dur, 3)

        # Exakte 2-Phasen-Interpolation durch die 3 JSON-Anker:
        # Phase 1 (frac 0.0 -> 0.5, Frame 10 -> 20): p_init -> p_turn
        # Phase 2 (frac 0.5 -> 1.0, Frame 20 -> 30): p_turn -> p_exit
        if frac <= 0.5:
            sub_p = frac / 0.5
            bx = p_init[0] + sub_p * (p_turn[0] - p_init[0])
            ground_y = p_init[1] + sub_p * (p_turn[1] - p_init[1])
        else:
            sub_p = (frac - 0.5) / 0.5
            bx = p_turn[0] + sub_p * (p_exit[0] - p_turn[0])
            ground_y = p_turn[1] + sub_p * (p_exit[1] - p_turn[1])

        # Dezenter Turf-Hop nur während des Herausspielens in Phase 2 (exakt 0 bei frac=0.5 und frac=1.0)
        if 0.5 < frac < 1.0:
            push_phase = (frac - 0.5) / 0.5
            z_bounce = math.sin(push_phase * math.pi) * (6.0 * p_sc)
        else:
            z_bounce = 0.0

        by = ground_y - z_bounce
        rot = frac * 360.0 * rot_direction

        b_sc = get_step_ball_scale(ground_y, ctx)
        ball_pos_keys.append({"t": t_curr, "x": round(bx, 2), "y": round(by, 2), "ground_y": round(ground_y, 2)})
        ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
        ball_rot_keys.append({"t": t_curr, "r": round(rot, 2)})

    end_ball_pos = (round(p_exit[0], 2), round(p_exit[1], 2))
    return ball_pos_keys, ball_scale_keys, ball_rot_keys, end_ball_pos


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
        if getattr(next_step, "action_override", None):
            pass_action = next_step.action_override
        elif is_flank_step or style == "chip":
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

        pass_target_pos = resolve_pos_to_screen(getattr(next_step, "target_pos", None), ctx.pitch, (anchor_pos[0] + 180.0, anchor_pos[1]))
        dx_p = pass_target_pos[0] - anchor_pos[0]
        dy_p = pass_target_pos[1] - anchor_pos[1]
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
        from pipeline.playbook_helpers import get_action_contact_screen_offset
        anc_x, anc_y = get_action_contact_screen_offset(
            f_action, shooter_view, p_sc, ctx.project_root / "config" / "actions"
        )
        return (round(anchor_pos[0] + anc_x, 1), round(anchor_pos[1] + anc_y, 1))

    if st_type in ("carry", "run"):
        drib_act = getattr(next_step, "action_override", None) or "fast_run"
        next_target = resolve_pos_to_screen(getattr(next_step, "target_pos", None), ctx.pitch, (anchor_pos[0] + 120.0, anchor_pos[1]))
        dx_c = next_target[0] - anchor_pos[0]
        dy_c = next_target[1] - anchor_pos[1]
        c_view = determine_step_view(next_step, dx_c, dy_c, ctx, current_view=post_view, default_front="CAM_back")
        d_ancs = load_dribble_anchors(ctx.project_root, drib_act, c_view)
        anc_r = d_ancs["right"]
        return (round(anchor_pos[0] + anc_r[0] * p_sc, 2), round(anchor_pos[1] + anc_r[1] * p_sc, 2))

    return None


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


def compute_dribble_ball_keys(
    start_pos: Tuple[float, float],
    dx_move: float,
    dy_move: float,
    t_start: float,
    dur: float,
    run_view: str,
    ctx: Any,
    start_ball_pos: Optional[Tuple[float, float]] = None,
    target_end_ball_pos: Optional[Tuple[float, float]] = None,
    action_id: str = "fast_run",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Tuple[float, float]]:
    """Berechnet perspektivisch kalibrierte Kick-and-Chase Dribbling-Keyframes (synchron zu fast_run Frame 5 & 13)
    und liest die Fuß-Anker ('right' bei Frame 5, 'left' bei Frame 13) direkt aus fast_run.json (SSOT).
    """
    dist_move = max(1e-4, math.hypot(dx_move, dy_move))
    ux = dx_move / dist_move
    uy = dy_move / dist_move

    steps_count = max(8, int(dur * ctx.fps))
    ball_pos_keys = []
    ball_scale_keys = []
    ball_rot_keys = []

    drib_anchors = load_dribble_anchors(ctx.project_root, action_id, run_view)
    anc_r = drib_anchors["right"]
    anc_l = drib_anchors["left"]

    # Exakter ungeblendeter Startwert bei i=0 (elapsed_frames=0.0) für nahtlose C0-Kontinuität
    p_sc_0 = get_player_scale(start_pos[1], ctx.bg_ctx)
    t_phase_0 = (-4.0 / 8.5) % 1.0
    f_blend_0 = 0.5 * (1.0 - math.cos(2.0 * math.pi * (-4.0 / 17.0)))
    anc_dx_0 = (1.0 - f_blend_0) * anc_r[0] + f_blend_0 * anc_l[0]
    anc_dy_0 = (1.0 - f_blend_0) * anc_r[1] + f_blend_0 * anc_l[1]
    surge_0 = (42.0 * (math.sin(t_phase_0 * math.pi) ** 1.2)) * p_sc_0
    raw_x0 = start_pos[0] + anc_dx_0 * p_sc_0 + ux * surge_0
    raw_y0 = start_pos[1] + anc_dy_0 * p_sc_0 + uy * surge_0

    use_start_blend = False
    dx_in = 0.0
    dy_in = 0.0
    if start_ball_pos is not None:
        dist_in = math.hypot(start_ball_pos[0] - raw_x0, start_ball_pos[1] - raw_y0)
        if dist_in < 160.0 * max(0.25, p_sc_0):
            use_start_blend = True
            dx_in = start_ball_pos[0] - raw_x0
            dy_in = start_ball_pos[1] - raw_y0

    last_bx = start_pos[0]
    last_by = start_pos[1]

    for i in range(steps_count + 1):
        p = float(i) / steps_count
        t_curr = round(t_start + (p * dur), 3)

        player_x = start_pos[0] + p * dx_move
        player_y = start_pos[1] + p * dy_move
        p_sc = get_player_scale(player_y, ctx.bg_ctx)

        # fast_run hat 17 Frames (Kontakte bei Frame 5 [right] und Frame 13 [left] -> alle 8.5 Frames ein Touch)
        elapsed_frames = (t_curr - t_start) * 30.0
        touch_phase = ((elapsed_frames - 4.0) / 8.5) % 1.0
        foot_blend = 0.5 * (1.0 - math.cos(2.0 * math.pi * ((elapsed_frames - 4.0) / 17.0)))

        # Interpolierter Anker zwischen rechtem Fuß (Frame 5) und linkem Fuß (Frame 13) aus fast_run.json
        anc_dx = (1.0 - foot_blend) * anc_r[0] + foot_blend * anc_l[0]
        anc_dy = (1.0 - foot_blend) * anc_r[1] + foot_blend * anc_l[1]

        # Kick-and-Chase Impuls: 0 beim Schuhkontakt, Vorlage-Maximum in der Schrittmitte entlang der Laufrichtung
        kick_surge = math.sin(touch_phase * math.pi) ** 1.2
        surge_px = (42.0 * kick_surge) * p_sc
        z_bounce = math.sin(touch_phase * math.pi) * (16.0 * p_sc)

        base_gx = player_x + anc_dx * p_sc + ux * surge_px
        base_gy = player_y + anc_dy * p_sc + uy * surge_px

        if use_start_blend and p < 0.25:
            w_in = (1.0 - (p / 0.25)) ** 2
            base_gx += dx_in * w_in
            base_gy += dy_in * w_in
            z_bounce *= (1.0 - w_in)

        if target_end_ball_pos is not None and p > 0.70:
            w_out = ((p - 0.70) / 0.30) ** 2
            base_gx = (1.0 - w_out) * base_gx + w_out * target_end_ball_pos[0]
            base_gy = (1.0 - w_out) * base_gy + w_out * target_end_ball_pos[1]
            z_bounce *= (1.0 - w_out)

        cur_x = round(base_gx, 2)
        ground_y = round(base_gy, 2)
        cur_y = round(ground_y - z_bounce, 2)
        b_sc = get_step_ball_scale(ground_y, ctx)
        if abs(dx_move) >= 5.0:
            rot_dir = -1.0 if dx_move < 0.0 else 1.0
        else:
            rot_dir = 1.0 if dy_move >= 0.0 else -1.0
        rot = rot_dir * p * 360.0 * (dist_move / 50.0)

        ball_pos_keys.append({"t": t_curr, "x": cur_x, "y": cur_y, "ground_y": ground_y})
        ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
        ball_rot_keys.append({"t": t_curr, "r": round(rot, 2)})
        last_bx = cur_x
        last_by = cur_y

    return ball_pos_keys, ball_scale_keys, ball_rot_keys, (last_bx, last_by)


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


# ── 1. TACKLE STEP ────────────────────────────────────────────────────────────

def resolve_tackle_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Resolve a tackle contact, then hold the possession handoff until recovery."""
    winner = resolve_actor_id(step.actor, ctx.playbook, default_role="striker")
    raw_loser = step.secondary_actor or state.bound_ball_actor or state.ball_carrier
    loser = resolve_actor_id(raw_loser, ctx.playbook, default_role="defender")
    if loser == winner and state.bound_ball_actor and state.bound_ball_actor != winner:
        loser = state.bound_ball_actor
    t_start = state.current_time
    v_beh = getattr(step, "victim_behavior", "ground_freeze") or "ground_freeze"
    state.victim_behaviors[loser] = v_beh
    state.tackle_opponents.append((winner, loser))

    # Den Kontaktpunkt beim Ballführer lassen und den Tackler seitlich versetzen.
    tackle_pos = resolve_pos_to_screen(step.target_pos or step.start_pos, ctx.pitch, state.ball_pos)
    loser_start = state.entity_positions.get(loser)
    if loser_start is None:
        tackle_lx, tackle_ly = ctx.pitch.screen_to_logical(*tackle_pos)
        loser_start = ctx.pitch.logical_to_screen(
            tackle_lx - ctx.direction * 2.0,
            tackle_ly,
        )
        if state.ball_carrier == loser and state.ball_pos is not None:
            loser_start = state.ball_pos
    loser_lx, loser_ly = ctx.pitch.screen_to_logical(*loser_start)
    existing_winner_pos = state.entity_positions.get(winner)
    requested_winner_pos = (
        resolve_pos_to_screen(step.start_pos, ctx.pitch, tackle_pos)
        if step.start_pos is not None
        else existing_winner_pos
    )
    if requested_winner_pos is None:
        tackle_lx, tackle_ly = ctx.pitch.screen_to_logical(*tackle_pos)
        requested_winner_pos = ctx.pitch.logical_to_screen(
            tackle_lx - ctx.direction * 2.0,
            tackle_ly,
        )
    tackle_lx, tackle_ly = ctx.pitch.screen_to_logical(*tackle_pos)
    winner_lx, winner_ly = ctx.pitch.screen_to_logical(*requested_winner_pos)
    side_sign = 1.0 if winner_ly <= tackle_ly else -1.0
    if abs(winner_ly - tackle_ly) < 0.2:
        side_sign = 1.0 if ctx.direction >= 0 else -1.0
    contact_root = ctx.pitch.logical_to_screen(tackle_lx, tackle_ly + side_sign * 0.45)
    if existing_winner_pos is None and step.start_pos is None:
        contact_lx, contact_ly = ctx.pitch.screen_to_logical(*contact_root)
        requested_winner_pos = ctx.pitch.logical_to_screen(
            contact_lx - ctx.direction * 2.0,
            contact_ly,
        )
    from pipeline.playbook_helpers import get_action_duration
    tackle_style = getattr(step, "tackle_style", "stand") or "stand"
    if tackle_style == "stand":
        ball_side_sign = -side_sign
        tackle_action = (
            step.action_override
            if step.action_override in ("pass_l", "pass_r")
            else ("pass_l" if ball_side_sign > 0 else "pass_r")
        )
        frame_sequence = list(range(8, 16)) + list(range(14, 8, -1))
        tackle_action_dur = len(frame_sequence) / ctx.fps
        contact_offset = 7.0 / ctx.fps
        recovery_sec = 0.35
    else:
        tackle_action = step.action_override or "slide_tackle"
        if tackle_action in ("slide_tackle_l", "slide_tackle_r"):
            tackle_action = "slide_tackle"
        frame_sequence = None
        contact_offset = 18.0 / ctx.fps
        recovery_sec = 0.70
        tackle_action_dur = contact_offset + recovery_sec

    get_tackled_dur = get_action_duration("get_tackled", 49.0 / 30.0)
    winner_view = determine_step_view(
        step,
        contact_root[0] - requested_winner_pos[0],
        contact_root[1] - requested_winner_pos[1],
        ctx,
        current_view=state.entity_views.get(winner),
        default_front="CAM_back",
    )
    loser_view = "CAM_front" if ctx.is_front else rotate_cam_view("CAM_front", ctx.view_id_str)

    if tackle_style == "stand":
        winner_approach_dist = math.hypot(
            contact_root[0] - requested_winner_pos[0],
            contact_root[1] - requested_winner_pos[1],
        )
        loser_approach_dist = math.hypot(
            tackle_pos[0] - loser_start[0],
            tackle_pos[1] - loser_start[1],
        )
        approach_dur = round(
            max(
                7.0 / ctx.fps,
                winner_approach_dist / 250.0,
                loser_approach_dist / 250.0,
            ),
            3,
        )
        t_contact = round(t_start + approach_dur, 3)
        tackle_anim_start = round(t_contact - 7.0 / ctx.fps, 3)
        tackler_approach_dur = round(max(0.0, tackle_anim_start - t_start), 3)
        if tackler_approach_dur > 0.01:
            state.schedule_actor_action(
                actor=winner,
                action_id="fast_run",
                t_start=t_start,
                dur=tackler_approach_dur,
                start_pos=requested_winner_pos,
                target_pos=contact_root,
                view=winner_view,
                loop=True,
            )
        state.schedule_actor_action(
            actor=winner,
            action_id=tackle_action,
            t_start=tackle_anim_start,
            dur=tackle_action_dur,
            start_pos=contact_root,
            target_pos=contact_root,
            view=winner_view,
            loop=False,
            start_frame=8,
            frame_sequence=frame_sequence,
        )
    else:
        slide_start = (contact_root[0] - 40.0 * ctx.direction, contact_root[1])
        ball_lx, ball_ly = ctx.pitch.screen_to_logical(*tackle_pos)
        slide_ball_end = ctx.pitch.logical_to_screen(ball_lx + ctx.direction * 1.5, ball_ly)
        winner_approach_dist = math.hypot(
            contact_root[0] - requested_winner_pos[0],
            contact_root[1] - requested_winner_pos[1],
        )
        loser_approach_dist = math.hypot(
            tackle_pos[0] - loser_start[0],
            tackle_pos[1] - loser_start[1],
        )
        approach_dur = round(
            max(
                18.0 / ctx.fps,
                winner_approach_dist / 250.0,
                loser_approach_dist / 250.0,
            ),
            3,
        )
        t_contact = round(t_start + approach_dur, 3)
        slide_anim_start = round(t_contact - 18.0 / ctx.fps, 3)
        slide_approach_dur = round(max(0.0, slide_anim_start - t_start), 3)
        contact_offset = round(18.0 / ctx.fps, 3)
        tackle_action_dur = round(contact_offset + recovery_sec, 3)
        slide_routes = [
            {"t": 0.0, "x": 0.0, "y": 0.0},
            {
                "t": contact_offset,
                "x": round(contact_root[0] - slide_start[0], 2),
                "y": round(contact_root[1] - slide_start[1], 2),
            },
            {
                "t": tackle_action_dur,
                "x": round(slide_ball_end[0] - slide_start[0], 2),
                "y": round(slide_ball_end[1] - slide_start[1], 2),
            },
        ]
        if slide_approach_dur > 0.01:
            state.schedule_actor_action(
                actor=winner,
                action_id="fast_run",
                t_start=t_start,
                dur=slide_approach_dur,
                start_pos=requested_winner_pos,
                target_pos=slide_start,
                view=winner_view,
                loop=True,
            )
        state.schedule_actor_action(
            actor=winner,
            action_id=tackle_action,
            t_start=slide_anim_start,
            dur=tackle_action_dur,
            start_pos=slide_start,
            target_pos=slide_ball_end,
            view=winner_view,
            loop=False,
            routes=slide_routes,
        )

    t_recover = round(t_contact + recovery_sec, 3)
    ball_pre_contact_pos = loser_start
    initial_ball_pos = state.ball_pos
    if (
        loser not in state.entity_positions
        and initial_ball_pos is not None
        and math.hypot(initial_ball_pos[0] - loser_start[0], initial_ball_pos[1] - loser_start[1]) > 6.0
    ):
        ball_pre_contact_pos = initial_ball_pos
    loser_to_tackle = math.hypot(tackle_pos[0] - loser_start[0], tackle_pos[1] - loser_start[1])
    if loser_to_tackle > 6.0 and t_contact > t_start:
        state.schedule_actor_action(
            actor=loser,
            action_id="fast_run",
            t_start=t_start,
            dur=round(t_contact - t_start, 3),
            start_pos=loser_start,
            target_pos=tackle_pos,
            view=loser_view,
            loop=True,
        )
    elif t_contact > t_start:
        state.schedule_actor_action(
            actor=loser,
            action_id="idle",
            t_start=t_start,
            dur=round(t_contact - t_start, 3),
            start_pos=loser_start,
            target_pos=loser_start,
            view=loser_view,
            loop=True,
        )
    state.schedule_actor_action(
        actor=loser,
        action_id="get_tackled",
        t_start=t_contact,
        dur=get_tackled_dur,
        start_pos=tackle_pos,
        target_pos=tackle_pos,
        view=loser_view,
        loop=False
    )

    ball_end_pos = contact_root
    if tackle_style == "slide":
        ball_lx, ball_ly = ctx.pitch.screen_to_logical(*tackle_pos)
        ball_end_pos = ctx.pitch.logical_to_screen(ball_lx + ctx.direction * 1.5, ball_ly)

    b_sc = get_step_ball_scale(tackle_pos[1], ctx)
    ball_pos_keys = [
        {"t": t_start, "x": ball_pre_contact_pos[0], "y": ball_pre_contact_pos[1], "ground_y": ball_pre_contact_pos[1]},
        {"t": t_contact, "x": tackle_pos[0], "y": tackle_pos[1], "ground_y": tackle_pos[1]},
        {"t": t_recover, "x": ball_end_pos[0], "y": ball_end_pos[1], "ground_y": ball_end_pos[1]},
    ]
    ball_scale_keys = [
        {"t": t_start, "s": b_sc},
        {"t": t_contact, "s": b_sc},
        {"t": t_recover, "s": get_step_ball_scale(ball_end_pos[1], ctx)},
    ]
    dx_tackle = tackle_pos[0] - state.ball_pos[0]
    tackle_rot_dir = -1.0 if dx_tackle < -5.0 else 1.0
    ball_rot_keys = [
        {"t": t_start, "r": 0.0},
        {"t": t_contact, "r": round(tackle_rot_dir * 90.0, 1)},
        {"t": t_recover, "r": round(tackle_rot_dir * 450.0, 1) if tackle_style == "slide" else round(tackle_rot_dir * 90.0, 1)},
    ]
    state.add_ball_segment(t_start, t_recover, ball_pos_keys, ball_scale_keys, ball_rot_keys)

    next_actor = None
    if next_step is not None:
        next_actor = resolve_actor_id(
            getattr(next_step, "actor", None) or state.ball_carrier,
            ctx.playbook,
            default_role="striker",
        )

    explicit_pass = (
        next_step is not None
        and str(getattr(next_step, "step_type", "") or "").lower() in ("pass", "flank")
    )
    can_auto_ground_pass = (
        next_step is not None
        and next_actor != winner
        and not explicit_pass
        and str(getattr(next_step, "step_type", "") or "").lower() in ("carry", "receive", "finish", "lob_finish")
    )

    if can_auto_ground_pass:
        next_start = state.entity_positions.get(next_actor)
        if getattr(next_step, "start_pos", None) is not None:
            next_start = resolve_pos_to_screen(next_step.start_pos, ctx.pitch, next_start or ball_end_pos)
        if next_start is None:
            next_start = ball_end_pos

        pass_distance = math.hypot(next_start[0] - ball_end_pos[0], next_start[1] - ball_end_pos[1])
        pass_dur = round(max(0.30, min(0.90, pass_distance / 420.0)), 3)
        t_arrive = round(t_recover + pass_dur, 3)

        pass_action = "pass_r" if next_start[0] >= ball_end_pos[0] else "pass_l"
        state.schedule_actor_action(
            actor=winner,
            action_id=pass_action,
            t_start=t_recover,
            dur=pass_dur,
            start_pos=ball_end_pos,
            target_pos=ball_end_pos,
            view=winner_view,
            loop=False,
        )

        pass_pos_keys = [
            {"t": t_recover, "x": ball_end_pos[0], "y": ball_end_pos[1], "ground_y": ball_end_pos[1]},
            {"t": t_arrive, "x": next_start[0], "y": next_start[1], "ground_y": next_start[1]},
        ]
        pass_scale_keys = [
            {"t": t_recover, "s": get_step_ball_scale(ball_end_pos[1], ctx)},
            {"t": t_arrive, "s": get_step_ball_scale(next_start[1], ctx)},
        ]
        pass_rot_keys = [
            {"t": t_recover, "r": 0.0},
            {"t": t_arrive, "r": 540.0 if next_start[0] >= ball_end_pos[0] else -540.0},
        ]
        state.add_ball_segment(t_recover, t_arrive, pass_pos_keys, pass_scale_keys, pass_rot_keys)
        if state.mode_timeline:
            ground_pass_segment = state.mode_timeline[-1]
            ground_pass_segment["pass_type"] = "ground"
            ground_pass_segment["z"] = 0.0
        state.current_time = t_arrive
        state.ball_pos = next_start
        state.ball_carrier = next_actor
    else:
        state.current_time = t_recover
        state.ball_pos = ball_end_pos
        state.ball_carrier = None if step.outcome == "loose" else winner


# ── 2. CARRY STEP ─────────────────────────────────────────────────────────────

def resolve_carry_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Raumgewinn mit Ball (Sprint / Dribbling von start_pos nach target_pos)."""
    actor = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    t_start = state.current_time

    actor_cur_pos = state.entity_positions.get(actor)
    default_start = actor_cur_pos if actor_cur_pos is not None else state.ball_pos
    user_start = resolve_pos_to_screen(step.start_pos, ctx.pitch, default_start)
    if not step.start_pos or (actor_cur_pos is not None and math.hypot(user_start[0] - actor_cur_pos[0], user_start[1] - actor_cur_pos[1]) < 60.0):
        start_pos = default_start
    elif state.mode_timeline and state.ball_pos and actor_cur_pos is None and (step.actor == state.ball_carrier or math.hypot(user_start[0] - state.ball_pos[0], user_start[1] - state.ball_pos[1]) < 60.0):
        start_pos = state.ball_pos
    else:
        start_pos = user_start
    target_pos = resolve_pos_to_screen(step.target_pos, ctx.pitch, (start_pos[0] + 120.0, start_pos[1]))

    dist_px = math.hypot(target_pos[0] - start_pos[0], target_pos[1] - start_pos[1])
    raw_speed = float(step.speed or 5.5)
    speed_px = (raw_speed * 28.0) if raw_speed <= 20.0 else raw_speed
    dur = round(max(0.40, dist_px / max(10.0, speed_px)), 3)

    action_id = step.action_override or "fast_run"
    p_sc = get_player_scale(start_pos[1], ctx.bg_ctx)

    # Blickrichtung basierend auf Bewegungsvektor
    dx_move = target_pos[0] - start_pos[0]
    dy_move = target_pos[1] - start_pos[1]
    prev_carrier_view = state.entity_views.get(actor, "CAM_back")
    target_move_view = resolve_actor_view_from_vectors(
        start_pos,
        target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=prev_carrier_view,
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        target_move_view = step.view_override

    # Drehungs-Logik: 1 Oktant (±45°) nahtloser Wechsel in HUB_RUN, >= 2 Oktanten (>= 90°) regulärer Turn
    turn_setting = getattr(step, "turn_transition", "none")
    needs_carry_turn, forced_carry_turn = should_execute_turn_transition(
        from_view=prev_carrier_view,
        to_view=target_move_view,
        turn_setting=turn_setting,
    )

    carry_t_start = t_start
    if needs_carry_turn:
        t_act, t_view, s_f, e_f, t_dur = resolve_turn_transition(
            project_root=ctx.project_root,
            actor=actor,
            from_view=prev_carrier_view,
            to_view=target_move_view,
            dx=dx_move,
            dy=dy_move,
            fps=ctx.fps,
            forced_action=forced_carry_turn,
        )
        state.schedule_actor_action(
            actor=actor,
            action_id=t_act,
            t_start=t_start,
            dur=t_dur,
            start_pos=start_pos,
            target_pos=start_pos,
            view=t_view,
            loop=False,
            start_frame=s_f,
        )
        turn_pos_keys, turn_scale_keys, turn_rot_keys, end_turn_pos = generate_turn_ball_keys(
            project_root=ctx.project_root,
            action_id=t_act,
            view_id=t_view,
            pivot_pos=start_pos,
            p_sc=p_sc,
            ctx=ctx,
            t_start=t_start,
            turn_dur=t_dur,
            s_frame=s_f,
            e_frame=e_f,
            start_ball_pos=state.ball_pos,
        )
        state.add_ball_segment(t_start, round(t_start + t_dur, 3), turn_pos_keys, turn_scale_keys, turn_rot_keys)
        carry_t_start = round(t_start + t_dur, 3)
        state.ball_pos = end_turn_pos
        run_view = compute_relative_turn_view(prev_carrier_view, t_act)
    else:
        if turn_setting in (False, "none", "False", "false") and (not step.view_override or step.view_override in ("auto", "")):
            oct_d = get_octant_distance(prev_carrier_view, target_move_view)
            run_view = target_move_view if oct_d <= 1 else prev_carrier_view
        else:
            run_view = target_move_view

    carry_t_end = round(carry_t_start + dur, 3)
    state.schedule_actor_action(
        actor=actor,
        action_id=action_id,
        t_start=carry_t_start,
        dur=dur,
        start_pos=start_pos,
        target_pos=target_pos,
        view=run_view,
        loop=True
    )

    is_next_header = (
        next_step is not None
        and getattr(next_step, "step_type", "") == "finish"
        and (
            str(getattr(next_step, "finish_type", "") or "").lower() in ("header", "flying_header")
            or "header" in str(getattr(next_step, "action_override", "") or "").lower()
        )
    )
    if is_next_header and not state.mode_timeline:
        # Kein Geisterball am Stürmer-Fuß vor einer Flanke/Kopfball!
        state.aerial_cross_start_t = carry_t_start
        state.current_time = carry_t_end
        state.ball_pos = None
        state.ball_carrier = None
        state.entity_views[actor] = run_view
        return

    next_ball_target = _predict_next_step_ball_target(actor, target_pos, run_view, next_step, state, ctx)
    # Paket F1.6 Rolling Shot Lead-In: Wenn ein Open-Play-Carry direkt in einen Schuss ('finish')
    # mündet, übergibt der Carry den Ball ca. 38-46px VOR dem Kick-Treffpunkt in Laufrichtung,
    # damit der Ball während der Ausholphase kontinuierlich in den Schuss rollt (kein statisches Parken!).
    if (
        next_step is not None
        and getattr(next_step, "step_type", "") == "finish"
        and next_ball_target is not None
    ):
        vx_c = next_ball_target[0] - start_pos[0]
        vy_c = next_ball_target[1] - start_pos[1]
        v_len_c = math.hypot(vx_c, vy_c)
        if v_len_c >= 30.0:
            lead_back = min(46.0, max(35.0, v_len_c * 0.45)) if v_len_c >= 65.0 else (v_len_c * 0.45)
            next_ball_target = (
                round(next_ball_target[0] - (vx_c / v_len_c) * lead_back, 2),
                round(next_ball_target[1] - (vy_c / v_len_c) * lead_back, 2),
            )
    init_ball_for_carry = state.ball_pos if (state.mode_timeline and state.ball_carrier == actor) else None
    ball_pos_keys, ball_scale_keys, ball_rot_keys, end_dribble_pos = compute_dribble_ball_keys(
        start_pos=start_pos,
        dx_move=dx_move,
        dy_move=dy_move,
        t_start=carry_t_start,
        dur=dur,
        run_view=run_view,
        ctx=ctx,
        start_ball_pos=init_ball_for_carry,
        target_end_ball_pos=next_ball_target,
    )

    state.add_ball_segment(carry_t_start, carry_t_end, ball_pos_keys, ball_scale_keys, ball_rot_keys)

    state.current_time = carry_t_end
    state.ball_pos = end_dribble_pos
    state.ball_carrier = actor
    state.entity_views[actor] = run_view


# ── 3. SKILL STEP ─────────────────────────────────────────────────────────────

def resolve_skill_step(step: PlayStep, state: PlayState, ctx: StepContext):
    """Körpertäuschung / Spin / Chop / Haken."""
    actor = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    t_start = state.current_time
    skill_pos = resolve_pos_to_screen(step.start_pos or step.target_pos, ctx.pitch, state.ball_pos)

    skill_id = step.skill_type or step.action_override or "spin_to_r"
    skill_dur = 1.0  # SSOT Spin-Dauer
    skill_view = determine_step_view(step, 0.0, -1.0, ctx, current_view=state.entity_views.get(actor), default_front="CAM_back")

    state.schedule_actor_action(
        actor=actor,
        action_id=skill_id,
        t_start=t_start,
        dur=skill_dur,
        start_pos=skill_pos,
        target_pos=skill_pos,
        view=skill_view,
        loop=False
    )

    p_sc = get_player_scale(skill_pos[1], ctx.bg_ctx)
    cfg_path = ctx.project_root / "config" / "actions" / "locomotion" / f"{skill_id}.json"
    anc_1 = None
    anc_2 = None
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            anc_dict = cfg.get("anchors_by_view", {}).get(skill_view, {}).get("anchors", {})
            if "right" in anc_dict and "left" in anc_dict:
                c1 = anc_dict["right"] if "r" in skill_id else anc_dict["left"]
                c2 = anc_dict["left"] if "r" in skill_id else anc_dict["right"]
                anc_1 = ((float(c1["x"]) - 512.0) * p_sc, (float(c1["y"]) - 900.0) * p_sc)
                anc_2 = ((float(c2["x"]) - 512.0) * p_sc, (float(c2["y"]) - 900.0) * p_sc)
        except Exception:
            pass

    if anc_1 and anc_2:
        p1 = (skill_pos[0] + anc_1[0], skill_pos[1] + anc_1[1])
        p2 = (skill_pos[0] + anc_2[0], skill_pos[1] + anc_2[1])
        lead_dir = 1.0 if "r" in skill_id else -1.0
        p3 = (p2[0] + lead_dir * 35.0 * p_sc, p2[1] + 15.0 * p_sc)

        p_start_ball = state.ball_pos if state.ball_pos is not None else p1
        spin_keys = 10
        ball_pos_keys = []
        ball_scale_keys = []
        ball_rot_keys = []

        for i in range(spin_keys + 1):
            p = float(i) / spin_keys
            t_curr = round(t_start + (p * skill_dur), 3)
            if p <= 0.35:
                sub_p = p / 0.35
                cur_x = p_start_ball[0] + (p1[0] - p_start_ball[0]) * sub_p
                cur_y = p_start_ball[1] + (p1[1] - p_start_ball[1]) * sub_p
                rot = sub_p * 120.0 * lead_dir
            elif p <= 0.65:
                sub_p = (p - 0.35) / 0.30
                cur_x = p1[0] + (p2[0] - p1[0]) * sub_p
                cur_y = p1[1] + (p2[1] - p1[1]) * sub_p
                rot = (120.0 + sub_p * 240.0) * lead_dir
            else:
                sub_p = (p - 0.65) / 0.35
                cur_x = p2[0] + (p3[0] - p2[0]) * sub_p
                cur_y = p2[1] + (p3[1] - p2[1]) * sub_p
                rot = (360.0 + sub_p * 360.0) * lead_dir

            b_sc = get_step_ball_scale(cur_y, ctx)
            ball_pos_keys.append({"t": t_curr, "x": round(cur_x, 2), "y": round(cur_y, 2), "ground_y": round(cur_y, 2)})
            ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
            ball_rot_keys.append({"t": t_curr, "r": round(rot, 2)})

        state.add_ball_segment(t_start, t_start + skill_dur, ball_pos_keys, ball_scale_keys, ball_rot_keys)
        state.current_time = round(t_start + skill_dur, 3)
        state.ball_pos = (round(p3[0], 2), round(p3[1], 2))
        state.ball_carrier = actor
    else:
        # Ball bewegt sich im Halbkreis um den Standfuß
        r_chop = 22.0 * p_sc
        b_sc = get_step_ball_scale(skill_pos[1], ctx)

        spin_keys = 6
        ball_pos_keys = []
        ball_scale_keys = []
        ball_rot_keys = []

        chop_dir = -1.0 if ("_l" in skill_id or "left" in getattr(step, "view", "")) else 1.0
        for i in range(spin_keys + 1):
            p = float(i) / spin_keys
            t_curr = round(t_start + (p * skill_dur), 3)
            angle = math.pi * p
            bx = skill_pos[0] + math.sin(angle) * (r_chop * chop_dir)
            by = skill_pos[1] + (p * 5.0)
            ball_pos_keys.append({"t": t_curr, "x": round(bx, 2), "y": round(by, 2), "ground_y": round(by, 2)})
            ball_scale_keys.append({"t": t_curr, "s": round(b_sc, 4)})
            ball_rot_keys.append({"t": t_curr, "r": round(chop_dir * p * 720.0, 2)})

        state.add_ball_segment(t_start, t_start + skill_dur, ball_pos_keys, ball_scale_keys, ball_rot_keys)
        state.current_time = round(t_start + skill_dur, 3)
        state.ball_pos = (round(skill_pos[0], 2), round(skill_pos[1] + 5.0, 2))
        state.ball_carrier = actor


# ── 4. PASS STEP ──────────────────────────────────────────────────────────────

ROUTE_SPEED_MAX_MPS: Dict[str, float] = {
    "jog": 4.8,
    "run_up": 5.0,
    "fast_run": 7.2,
    "sprint": 8.5,
}


def _compute_dead_ball_runup_dur(
    runup_start: Tuple[float, float],
    ball_pos: Tuple[float, float],
    pitch: Any,
    target_mps: float = 4.5,
) -> float:
    """Compute realistic dead-ball run-up duration from true FIFA world-meter distance."""
    try:
        lx0, ly0 = pitch.screen_to_logical(float(runup_start[0]), float(runup_start[1]))
        lx1, ly1 = pitch.screen_to_logical(float(ball_pos[0]), float(ball_pos[1]))
        dist_m = math.hypot(float(lx1) - float(lx0), float(ly1) - float(ly0))
        if dist_m > 0.1:
            return round(max(0.45, min(0.95, dist_m / max(1.0, float(target_mps)))), 3)
    except Exception:
        pass
    return 0.55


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


def _compute_dead_ball_runup_start(
    ball_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    runup_dist_m: float,
    ctx: StepContext,
) -> Tuple[float, float]:
    """Compute a realistic run-up start position `runup_dist_m` meters behind `ball_pos`
    along the reverse kick line `(ball_pos -> target_pos)` in canonical FIFA meters."""
    try:
        b_lx, b_ly = ctx.pitch.screen_to_logical(float(ball_pos[0]), float(ball_pos[1]))
        t_lx, t_ly = ctx.pitch.screen_to_logical(float(target_pos[0]), float(target_pos[1]))
        dx_m = float(b_lx) - float(t_lx)
        dy_m = float(b_ly) - float(t_ly)
        norm_m = math.hypot(dx_m, dy_m)
        if norm_m < 1e-3:
            dx_m, dy_m, norm_m = (1.0 if b_lx < 0 else -1.0), 0.0, 1.0
        ux, uy = dx_m / norm_m, dy_m / norm_m
        r_lx = max(-54.5, min(54.5, float(b_lx) + ux * float(runup_dist_m)))
        r_ly = max(-36.5, min(36.5, float(b_ly) + uy * float(runup_dist_m)))
        rx, ry = ctx.pitch.logical_to_screen(r_lx, r_ly)
        rx = round(max(20.0, min(2540.0, float(rx))), 2)
        ry = round(max(300.0, min(1380.0, float(ry))), 2)
        if math.hypot(rx - float(ball_pos[0]), ry - float(ball_pos[1])) >= 18.0:
            return (rx, ry)
    except Exception:
        pass
    # Screen-space fallback if homography clamps near corner edge
    sdx = float(ball_pos[0]) - float(target_pos[0])
    sdy = float(ball_pos[1]) - float(target_pos[1])
    sn = math.hypot(sdx, sdy) or 1.0
    return (
        round(max(20.0, min(2540.0, float(ball_pos[0]) + (sdx / sn) * 55.0)), 2),
        round(max(300.0, min(1380.0, float(ball_pos[1]) + (sdy / sn) * 35.0)), 2),
    )


def _resolve_true_corner_flag_pos(step: PlayStep, raw_start: Tuple[float, float], ctx: StepContext) -> Tuple[float, float]:
    """Hard-snap corner ball position to the canonical corner flag anchor / FIFA world coordinate."""
    is_right = (step.corner_side == "right") or (step.corner_side is None and float(raw_start[0]) >= 1280.0)
    anchors = getattr(ctx.pitch, "anchors", None) or {}
    if ctx.is_front:
        anc = anchors.get("corner_right" if is_right else "corner_left")
        if isinstance(anc, dict) and "x" in anc and "y" in anc:
            return (
                round(max(40.0, min(2520.0, float(anc["x"]))), 2),
                round(max(300.0, min(1360.0, float(anc["y"]))), 2),
            )
        return (2452.6, 706.4) if is_right else (111.4, 706.5)
    try:
        goal_x = 52.5 if ctx.is_away_goal else -52.5
        corner_ly = 34.0 if is_right else -34.0
        cx, cy = ctx.pitch.logical_to_screen(goal_x, corner_ly)
        return (
            round(max(40.0, min(2520.0, float(cx))), 2),
            round(max(300.0, min(1360.0, float(cy))), 2),
        )
    except Exception:
        return (round(float(raw_start[0]), 2), round(float(raw_start[1]), 2))


def _build_deadball_free_kick_runup_plan(
    fk_action: str,
    ball_pos: Tuple[float, float],
    target_pos: Tuple[float, float],
    end_pos: Tuple[float, float],
    ctx: StepContext,
    clamp_to_pitch: bool = True,
) -> Dict[str, Any]:
    """
    SSOT Run-Up Route within `free_kick_l` / `free_kick_r` (shared by both `free_kick` and `corner_kick`):
    - Reads `runup_start_frame` (default 5), `runup_end_frame` (default `contact_frame`),
      `runup_distance_m` (default 1.8 m), `fps`, `frame_start` from `config/actions/shoots/{fk_action}.json`.
    - Computes `start_pos` backward from `end_pos` opposite to the kick vector `(target_pos - ball_pos)`
      in world meters via `ctx.pitch.screen_to_logical` / `logical_to_screen`
      (without pitch clamping for `corner_kick` so run-ups from outside the line work naturally).
    - Produces exact 3-phase relative route keyframes:
        1. Frame 1..`runup_start_frame`: stationary at `start_pos` `(0, 0)`
        2. `runup_start_frame`..`runup_end_frame` (`contact_frame`): linear translation to `end_pos` `(dx, dy)`
        3. `contact_frame`..action end: locked at `end_pos` `(dx, dy)` (zero follow-through slide)
    """
    fps = 30.0
    frame_start = 1
    contact_frame = 23
    runup_start_frame = 5
    runup_end_frame = 23
    runup_dist_m = 1.8
    try:
        cfg_path = ctx.project_root / "config" / "actions" / "shoots" / f"{fk_action}.json"
        if cfg_path.exists():
            data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            timing = data.get("timing") or {}
            fps = float(timing.get("fps", 30.0) or 30.0)
            frame_start = int(timing.get("frame_start", 1) or 1)
            contact_frame = int(timing.get("contact_frame", 23) or 23)
            runup_start_frame = int(timing.get("runup_start_frame", 5) or 5)
            runup_end_frame = int(timing.get("runup_end_frame", contact_frame) or contact_frame)
            runup_dist_m = float(timing.get("runup_distance_m", 1.8) or 1.8)
    except Exception:
        pass

    start_pos = end_pos
    if runup_dist_m > 0.05 and hasattr(ctx.pitch, "screen_to_logical") and hasattr(ctx.pitch, "logical_to_screen"):
        try:
            blx, bly = ctx.pitch.screen_to_logical(float(ball_pos[0]), float(ball_pos[1]))
            tlx, tly = ctx.pitch.screen_to_logical(float(target_pos[0]), float(target_pos[1]))
            elx, ely = ctx.pitch.screen_to_logical(float(end_pos[0]), float(end_pos[1]))
            dlx = float(tlx) - float(blx)
            dly = float(tly) - float(bly)
            norm = math.hypot(dlx, dly)
            if norm < 0.25:
                gx_ref = -52.5 if ctx.is_front else (52.5 if ctx.is_away_goal else -52.5)
                dlx = gx_ref - float(blx)
                dly = 0.0 - float(bly)
                norm = max(0.25, math.hypot(dlx, dly))
            ux, uy = dlx / norm, dly / norm
            slx = float(elx) - ux * runup_dist_m
            sly = float(ely) - uy * runup_dist_m
            if clamp_to_pitch:
                slx = max(-53.5, min(53.5, slx))
                sly = max(-35.0, min(35.0, sly))
            sx, sy = ctx.pitch.logical_to_screen(slx, sly)
            if math.isfinite(sx) and math.isfinite(sy):
                start_pos = (round(float(sx), 2), round(float(sy), 2))
        except Exception:
            start_pos = end_pos

    t_runup_start_rel = round(max(0.0, (runup_start_frame - frame_start) / max(1.0, fps)), 3)
    t_runup_end_rel = round(max(t_runup_start_rel + 0.033, (runup_end_frame - frame_start) / max(1.0, fps)), 3)
    dx = round(float(end_pos[0]) - float(start_pos[0]), 2)
    dy = round(float(end_pos[1]) - float(start_pos[1]), 2)

    def _build_routes(dur: float) -> List[Dict[str, Any]]:
        d_clamped = round(max(float(dur), t_runup_end_rel), 3)
        t_rs = min(t_runup_start_rel, d_clamped)
        t_re = min(t_runup_end_rel, d_clamped)
        pts = [{"t": 0.0, "x": 0.0, "y": 0.0}]
        if t_rs > 0.001:
            pts.append({"t": t_rs, "x": 0.0, "y": 0.0})
        pts.append({"t": t_re, "x": dx, "y": dy})
        if d_clamped > t_re + 0.001:
            pts.append({"t": d_clamped, "x": dx, "y": dy})
        return pts

    return {
        "action_id": fk_action,
        "start_pos": start_pos,
        "end_pos": (round(float(end_pos[0]), 2), round(float(end_pos[1]), 2)),
        "dx": dx,
        "dy": dy,
        "runup_start_frame": runup_start_frame,
        "runup_end_frame": runup_end_frame,
        "runup_distance_m": runup_dist_m,
        "t_runup_start_rel": t_runup_start_rel,
        "t_runup_end_rel": t_runup_end_rel,
        "build_routes": _build_routes,
    }


def enforce_free_kick_915m_clearance(
    entities: List[Dict[str, Any]],
    fk_pos: Tuple[float, float],
    t_kick: float,
    defending_club: str,
    pitch: Pitch,
    min_dist_m: float = 9.15,
    goal_x: Optional[float] = None,
) -> int:
    """
    SSOT 9.15m Dead-Ball Exclusion & Box-Defense Rule for Free Kicks:
    Ensures NO non-wall defending outfield player spawns or moves within `min_dist_m` (9.15 m)
    of `fk_pos` before `t_kick`, AND relocates any offending/behind-kicker defenders onto the
    goal side (penalty-box edge / flanking the wall) rather than pushing them behind the kicker.
    Wall entities (`is_wall=True`) remain on their regular 9.15m line.
    Returns number of entities adjusted.
    """
    if not entities or not hasattr(pitch, "screen_to_logical") or not hasattr(pitch, "logical_to_screen"):
        return 0
    try:
        fk_lx, fk_ly = pitch.screen_to_logical(float(fk_pos[0]), float(fk_pos[1]))
    except Exception:
        return 0
    def_c = str(defending_club or "").strip().lower()
    target_r_m = max(min_dist_m + 0.35, 9.50)
    eff_gx = float(goal_x) if goal_x is not None else (52.5 if float(fk_lx) >= 0.0 else -52.5)
    goal_dir = 1.0 if eff_gx > 0.0 else -1.0
    fk_gd = abs(eff_gx - float(fk_lx))
    adjusted = 0

    # Collect occupied wall world positions so relocated defenders stay cleanly separated (>= 2.2m)
    occ_pts: List[Tuple[float, float]] = []
    for e_occ in entities:
        if not isinstance(e_occ, dict):
            continue
        if e_occ.get("is_wall") or str(e_occ.get("entity_id") or "") == "player_gk":
            sp_o = e_occ.get("spawn_offset")
            if isinstance(sp_o, dict) and "x" in sp_o and "y" in sp_o:
                try:
                    olx, oly = pitch.screen_to_logical(float(sp_o["x"]), float(sp_o["y"]))
                    occ_pts.append((float(olx), float(oly)))
                except Exception:
                    pass

    # Tactical goal-side defensive slots along penalty box (never behind the kicker)
    box_gd_base = max(7.5, min(15.0, fk_gd - 4.0))
    lat_slot_candidates = [
        (box_gd_base, -10.5),
        (box_gd_base - 1.2, 10.5),
        (max(6.5, box_gd_base - 2.5), -5.5),
        (max(6.5, box_gd_base - 2.0), 6.0),
        (max(7.0, box_gd_base - 0.5), -15.0),
        (max(7.0, box_gd_base - 0.5), 15.0),
    ]
    slot_idx = 0

    for ent in entities:
        if not isinstance(ent, dict):
            continue
        if ent.get("is_wall"):
            continue
        eid = str(ent.get("entity_id") or "").lower()
        if eid == "player_gk" or "wall" in eid or str(ent.get("role") or "").lower() == "gk":
            continue
        ent_club = str(ent.get("club_id") or ent.get("club") or ent.get("team") or "").strip().lower()
        if def_c and ent_club != def_c:
            continue

        sp = ent.get("spawn_offset")
        if not isinstance(sp, dict) or "x" not in sp or "y" not in sp:
            continue
        try:
            elx, ely = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
        except Exception:
            continue

        dx_m = float(elx) - float(fk_lx)
        dy_m = float(ely) - float(fk_ly)
        dist_m = math.hypot(dx_m, dy_m)
        ent_gd = abs(eff_gx - float(elx))
        behind_kicker = (ent_gd > fk_gd + 1.0)
        spawn_moved = False

        if dist_m < min_dist_m or behind_kicker:
            # Place defender goal-side in the penalty-box defense zone, >= 9.35m from fk_pos
            chosen = None
            for attempt in range(len(lat_slot_candidates) + 6):
                cand_gd, cand_lat = lat_slot_candidates[(slot_idx + attempt) % len(lat_slot_candidates)]
                if attempt >= len(lat_slot_candidates):
                    cand_lat = cand_lat + (3.0 if cand_lat >= 0.0 else -3.0) * (attempt - len(lat_slot_candidates) + 1)
                nlx = max(-50.5, min(50.5, eff_gx - goal_dir * cand_gd))
                nly = max(-30.0, min(30.0, cand_lat))
                # Ensure >= target_r_m from fk_pos by expanding laterally along box if needed
                d_cand = math.hypot(nlx - fk_lx, nly - fk_ly)
                if d_cand < target_r_m:
                    need_dy = math.sqrt(max(0.0, target_r_m * target_r_m - (nlx - fk_lx) ** 2)) + 0.4
                    sgn = 1.0 if (cand_lat >= fk_ly) else -1.0
                    nly = max(-31.0, min(31.0, float(fk_ly) + sgn * need_dy))
                    if math.hypot(nlx - fk_lx, nly - fk_ly) < target_r_m:
                        nly = max(-31.0, min(31.0, float(fk_ly) - sgn * need_dy))
                if math.hypot(nlx - fk_lx, nly - fk_ly) >= min_dist_m + 0.15:
                    if all(math.hypot(nlx - ox, nly - oy) >= 2.2 for ox, oy in occ_pts):
                        chosen = (nlx, nly)
                        break
            slot_idx += 1
            if chosen is None:
                nlx = max(-50.5, min(50.5, eff_gx - goal_dir * max(6.5, box_gd_base)))
                sgn = -1.0 if fk_ly >= 0.0 else 1.0
                nly = max(-31.0, min(31.0, float(fk_ly) + sgn * (target_r_m + 1.0)))
                chosen = (nlx, nly)

            nlx, nly = chosen
            occ_pts.append((nlx, nly))
            nsx, nsy = pitch.logical_to_screen(nlx, nly)
            ent["spawn_offset"] = {"x": round(float(nsx), 2), "y": round(float(nsy), 2)}
            elx, ely = nlx, nly
            sp = ent["spawn_offset"]
            spawn_moved = True
            adjusted += 1
        else:
            occ_pts.append((float(elx), float(ely)))

        # Also prevent ANY pre-kick movement before t_kick (even when an action spans across t_kick!)
        t_acc = 0.0
        cur_sx = float(sp["x"])
        cur_sy = float(sp["y"])
        for act in ent.get("actions") or []:
            dur = float(act.get("duration_sec", 0.0) or 0.0)
            routes = act.get("routes")
            if isinstance(routes, list) and routes:
                if t_acc < t_kick - 0.01:
                    end_dx = float(routes[-1].get("x", 0.0) or 0.0)
                    end_dy = float(routes[-1].get("y", 0.0) or 0.0)
                    if t_acc + dur <= t_kick + 0.02:
                        if math.hypot(end_dx, end_dy) > 0.5:
                            act["action_id"] = "idle"
                            act["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(dur, 3), "x": 0.0, "y": 0.0}]
                            if not spawn_moved:
                                adjusted += 1
                    else:
                        # Action spans across t_kick: hold stationary at (0, 0) until t_rel_kick,
                        # then allow post-kick movement to resume cleanly after t_kick!
                        t_rel_kick = round(max(0.0, t_kick - t_acc), 3)
                        post_pts = [
                            dict(r) for r in routes
                            if float(r.get("t", 0.0) or 0.0) > t_rel_kick + 0.01
                        ]
                        new_r = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_rel_kick, "x": 0.0, "y": 0.0}]
                        if post_pts:
                            new_r.extend(post_pts)
                        else:
                            new_r.append({"t": round(dur, 3), "x": round(end_dx, 2), "y": round(end_dy, 2)})
                        act["routes"] = new_r
                        if not spawn_moved:
                            adjusted += 1
                last_r = act["routes"][-1]
                cur_sx += float(last_r.get("x", 0.0) or 0.0)
                cur_sy += float(last_r.get("y", 0.0) or 0.0)
            t_acc += dur

    return adjusted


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


def _build_free_kick_attack_support_entities(
    pitch: Pitch,
    fk_pos: Tuple[float, float],
    t_kick: float,
    t_goal: Optional[float],
    is_goal: bool,
    total_duration: float,
    attacking_club: str,
    attacking_kit: str,
    used_player_ids: set,
    candidate_pool: List[str],
    existing_entities: List[Dict[str, Any]],
    goal_x: float,
    view_id: str,
    use_eight_way: bool = True,
    count: int = 3,
) -> List[Dict[str, Any]]:
    """
    Auto-spawns 3-4 attacking support bots for `free_kick` plays (especially 1-track `direct_shot`)
    without player-ID collisions or overlap with wall/defenders:
      - 2-3 players on penalty box edge / flanks of the wall (rebound lurkers)
      - 1 deeper safety/cover player behind the free-kick line
    Before `t_kick`: calm `idle` facing the ball. From `t_kick`: gentle step-in toward box;
    celebration (`raise_arms`) on goal.
    """
    if count <= 0 or not candidate_pool or not hasattr(pitch, "screen_to_logical"):
        return []
    try:
        fk_lx, fk_ly = pitch.screen_to_logical(float(fk_pos[0]), float(fk_pos[1]))
    except Exception:
        return []

    goal_dir = 1.0 if float(goal_x) > 0.0 else -1.0  # direction from pitch center toward target goal
    fk_gd = abs(float(goal_x) - float(fk_lx))

    # Existing world positions to avoid overlap (minimum 2.8m spacing)
    occ_pts: List[Tuple[float, float]] = []
    for e in existing_entities or []:
        sp = e.get("spawn_offset")
        if isinstance(sp, dict) and "x" in sp and "y" in sp:
            try:
                elx, ely = pitch.screen_to_logical(float(sp["x"]), float(sp["y"]))
                occ_pts.append((float(elx), float(ely)))
            except Exception:
                pass

    # Candidate tactical slots in (goal_dist_m, lateral_m, role_tag)
    box_gd = max(14.5, min(18.5, fk_gd - 3.5))
    flank_gd = max(15.5, min(20.0, fk_gd - 2.0))
    cover_gd = min(42.0, max(30.0, fk_gd + 10.0))
    lat_sign = -1.0 if fk_ly >= 0.0 else 1.0
    slot_specs = [
        (box_gd, lat_sign * 7.5, "lurker_near"),
        (flank_gd, -lat_sign * 9.5, "lurker_far"),
        (max(13.5, box_gd - 1.5), lat_sign * 13.5, "lurker_wing"),
        (cover_gd, -lat_sign * 5.5, "cover_deep"),
    ]
    # Keep 3-4 bots: always include at least 2 box lurkers + 1 deeper cover player
    n_target = max(3, min(4, int(count)))
    chosen_slots = slot_specs[: max(2, n_target - 1)] + [slot_specs[-1]]

    available = [
        p for p in candidate_pool
        if isinstance(p, str) and p.strip() and p.strip().lower() not in used_player_ids
    ]
    if not available:
        return []

    # Shot corridor helper (ball -> goal): ONLY applies to auto-spawned support bots,
    # NEVER to explicit user tracks (p2, p3, ...) so short layoffs next to the ball stay untouched.
    _shot_dx = float(goal_x) - float(fk_lx)
    _shot_dy = 0.0 - float(fk_ly)
    _shot_len_sq = max(1e-4, _shot_dx * _shot_dx + _shot_dy * _shot_dy)

    def _in_shot_corridor(px_l: float, py_l: float) -> bool:
        if math.hypot(px_l - float(fk_lx), py_l - float(fk_ly)) < 4.0:
            return True
        u = ((px_l - float(fk_lx)) * _shot_dx + (py_l - float(fk_ly)) * _shot_dy) / _shot_len_sq
        if -0.05 <= u <= 1.05:
            proj_x = float(fk_lx) + u * _shot_dx
            proj_y = float(fk_ly) + u * _shot_dy
            if math.hypot(px_l - proj_x, py_l - proj_y) < 2.2:
                return True
        return False

    bots: List[Dict[str, Any]] = []
    dur_total = max(3.5, float(total_duration))
    for i, (slot_gd, slot_lat, role_tag) in enumerate(chosen_slots):
        if i >= len(available):
            break
        pid = available[i]
        used_player_ids.add(pid.strip().lower())

        lx = float(goal_x) - goal_dir * float(slot_gd)
        ly = max(-26.0, min(26.0, float(slot_lat)))
        # Ensure clean separation from wall, defenders, taker, and shot corridor (ball -> goal)
        for _ in range(12):
            too_close = any(math.hypot(lx - ox, ly - oy) < 2.8 for ox, oy in occ_pts)
            in_corr = _in_shot_corridor(lx, ly)
            if not too_close and not in_corr:
                break
            ly = max(-28.0, min(28.0, ly + (2.6 if ly >= float(fk_ly) else -2.6)))
            if too_close:
                lx = max(-48.0, min(48.0, lx - goal_dir * 1.2))
        occ_pts.append((lx, ly))

        sx, sy = pitch.logical_to_screen(lx, ly)
        # Target after t_kick: subtle step toward penalty box (deeper cover stays calmer)
        step_m = 1.2 if role_tag == "cover_deep" else 2.8
        tx_l = max(-49.0, min(49.0, lx + goal_dir * step_m))
        ty_l = ly * 0.85
        tsx, tsy = pitch.logical_to_screen(tx_l, ty_l)
        dx_s = round(float(tsx) - float(sx), 2)
        dy_s = round(float(tsy) - float(sy), 2)

        idle_view = resolve_actor_view_from_vectors(
            (sx, sy), fk_pos, camera_view=view_id, fallback_view="CAM_back", use_eight_way=use_eight_way
        )
        run_view = resolve_actor_view_from_vectors(
            (sx, sy), (tsx, tsy), camera_view=view_id, fallback_view=idle_view, use_eight_way=use_eight_way
        )

        # Deterministic slight reaction stagger after t_kick (0.06s - 0.18s)
        t_react = round(min(dur_total - 0.5, float(t_kick) + 0.06 + 0.04 * i), 3)
        actions: List[Dict[str, Any]] = []
        if t_react > 0.05:
            actions.append({
                "action_id": "idle",
                "duration_sec": t_react,
                "view": idle_view,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_react, "x": 0.0, "y": 0.0}],
            })

        move_dur = round(min(0.85, max(0.35, (float(t_goal) - t_react) if (t_goal and t_goal > t_react + 0.35) else 0.75)), 3)
        actions.append({
            "action_id": "jog",
            "duration_sec": move_dur,
            "view": run_view,
            "loop_allowed": True,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": move_dur, "x": dx_s, "y": dy_s}],
        })
        t_after = round(t_react + move_dur, 3)
        rem_dur = round(max(0.25, dur_total - t_after), 3)
        post_act = "raise_arms" if is_goal else "idle"
        actions.append({
            "action_id": post_act,
            "duration_sec": rem_dur,
            "view": run_view if is_goal else idle_view,
            "loop_allowed": not is_goal,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem_dur, "x": 0.0, "y": 0.0}],
        })

        bots.append({
            "entity_id": f"player_fk_support_{i + 1}",
            "entity_type": "player",
            "role": "attack_support",
            "is_attack_support": True,
            "player_id": pid,
            "club_id": attacking_club,
            "kit_id": attacking_kit,
            "club": attacking_club,
            "kit": attacking_kit,
            "view": idle_view,
            "spawn_offset": {"x": round(float(sx), 2), "y": round(float(sy), 2)},
            "actions": actions,
        })

    return bots


def resolve_corner_kick_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Dead-Ball -> Open-Play Handoff: hard-snaps stationary ball to the true corner flag,
    spawns taker directly at contact_anchor-aligned `kicker_root_pos` into `free_kick_r`/`free_kick_l`
    (which already contains its own run-up before `contact_frame`), and hands off to open_play."""
    taker = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="passer")
    raw_start = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos)
    corner_pos = _resolve_true_corner_flag_pos(step, raw_start, ctx)
    target_pos = resolve_pos_to_screen(step.target_pos, ctx.pitch, (1280.0, 800.0))
    t0 = round(float(state.current_time), 3)

    # True dead-ball corner kick action: free_kick_r (left corner) / free_kick_l (right corner)
    is_right = (step.corner_side == "right") or (step.corner_side is None and float(corner_pos[0]) >= 1280.0)
    if step.action_override:
        fk_action = step.action_override
    elif getattr(step, "pass_foot", "auto") == "left":
        fk_action = "free_kick_l"
    elif getattr(step, "pass_foot", "auto") == "right":
        fk_action = "free_kick_r"
    else:
        fk_action = "free_kick_l" if is_right else "free_kick_r"

    # SSOT Anchor Alignment: position taker root so contact_anchor touches stationary corner ball at contact_frame
    kick_view = resolve_actor_view_from_vectors(
        corner_pos,
        target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=state.entity_views.get(taker, "CAM_back"),
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        kick_view = step.view_override
    p_sc_kick = get_player_scale(corner_pos[1], ctx.bg_ctx)
    anc_x, anc_y = get_action_contact_screen_offset(
        fk_action, kick_view, p_sc_kick, ctx.project_root / "config" / "actions"
    )
    kicker_root_pos = (
        round(float(corner_pos[0]) - float(anc_x), 2),
        round(float(corner_pos[1]) - float(anc_y), 2),
    )

    # SSOT Run-Up Route (Frame 1..5 at start_pos -> Frame 5..contact_frame to kicker_root_pos -> stationary)
    runup_plan = _build_deadball_free_kick_runup_plan(
        fk_action=fk_action,
        ball_pos=corner_pos,
        target_pos=target_pos,
        end_pos=kicker_root_pos,
        ctx=ctx,
        clamp_to_pitch=False,
    )
    if not state.entity_actions.get(taker):
        state.entity_spawns[taker] = runup_plan["start_pos"]
        state.entity_positions[taker] = runup_plan["start_pos"]
    else:
        state.entity_positions[taker] = runup_plan["start_pos"]
    state.pending_deadball_runup = runup_plan

    state.current_time = t0
    state.ball_pos = corner_pos
    state.ball_carrier = taker

    # Hand off kick & aerial flight to standard resolve_pass_step
    delivery_step = step.model_copy(update={
        "step_type": "flank",
        "start_pos": {"x": float(kicker_root_pos[0]), "y": float(kicker_root_pos[1])},
        "action_override": fk_action,
        "view_override": kick_view,
        "turn_transition": False,
        "pass_style": step.pass_style if step.pass_style not in (None, "", "flat") else "cross",
        "flank_type": step.flank_type or "high_cross",
        "flight_dur": float(step.flight_dur or 1.05),
        "apex_height": float(step.apex_height or 190.0),
    })
    resolve_pass_step(delivery_step, state, ctx, next_step=next_step)


def resolve_free_kick_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None) -> Optional[Dict[str, Any]]:
    """Dead-Ball -> Open-Play Handoff for Free Kicks (`direct_shot` & `cross`):
    - Spawns taker directly at contact_anchor-aligned `kicker_root_pos` (no redundant pre-run).
    - Keeps ball stationary (`ball_still`, 0.0 px drift) at `fk_pos` until `t_kick = t0 + contact_sec`
      (SSOT from `free_kick_{r,l}.json`).
    - `direct_shot`: executes curved free kick directly at `finish_target` via `resolve_finish_step`
      (full GK/outcome/3-act compatibility) + distance-aware SSOT wall (`deadball_wall.py`).
    - `cross`: delegates to `resolve_pass_step` + optional SSOT wall when `wall_count > 0`."""
    from pipeline.resolvers.deadball_wall import (
        build_deadball_wall_entities,
        resolve_default_wall_count,
    )

    taker = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="passer")
    fk_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos)
    t0 = round(float(state.current_time), 3)
    eff_delivery = str(getattr(step, "delivery_type", None) or "cross").strip().lower()
    raw_foot = str(getattr(step, "foot", None) or getattr(step, "pass_foot", "auto") or "auto").strip().lower()

    def _collect_wall_exclude_ids() -> set[str]:
        ex: set[str] = {str(taker).strip().lower()}
        cast = getattr(ctx.playbook, "cast", None)
        if cast is not None:
            for attr in ("striker", "passer", "defender", "gk", "goalkeeper", "shooter", "kicker"):
                val = getattr(cast, attr, None) if not isinstance(cast, dict) else cast.get(attr)
                if val:
                    ex.add(str(val).strip().lower())
        tracks = getattr(ctx.playbook, "player_tracks", None) or {}
        if isinstance(tracks, dict):
            for tk, tr in tracks.items():
                pid = getattr(tr, "player_id", None) if not isinstance(tr, dict) else tr.get("player_id")
                if pid:
                    ex.add(str(pid).strip().lower())
                elif tk:
                    ex.add(str(tk).strip().lower())
        for pid in state.entity_actions.keys():
            ex.add(str(pid).strip().lower())
        return ex

    def _resolve_def_club_and_kit() -> Tuple[str, str]:
        pb = ctx.playbook
        home_c = str(getattr(pb, "home_team", "") or "").strip().lower()
        away_c = str(getattr(pb, "away_team", "") or "").strip().lower()
        atk_c = str(getattr(pb, "attacking_team", "") or home_c or "").strip().lower()
        def_c = str(getattr(pb, "defending_team", "") or "").strip().lower()
        if not def_c or (atk_c and def_c == atk_c):
            def_c = away_c if (atk_c == home_c and away_c) else (home_c or away_c)
        def_k = (
            str(getattr(pb, "home_kit", "home") or "home")
            if (def_c and home_c and def_c == home_c)
            else str(getattr(pb, "away_kit", "away") or "away")
        )
        return def_c, def_k

    def _maybe_attach_wall(
        ball_xy: Tuple[float, float],
        tgt_xy: Tuple[float, float],
        t_kick_w: float,
        flight_w: float,
        delivery_lbl: str,
        total_dur_est: float,
    ) -> None:
        try:
            blx, bly = ctx.pitch.screen_to_logical(float(ball_xy[0]), float(ball_xy[1]))
            tlx, tly = ctx.pitch.screen_to_logical(float(tgt_xy[0]), float(tgt_xy[1]))
            dist_m = max(1.0, math.hypot(float(tlx) - float(blx), float(tly) - float(bly)))
        except Exception:
            dist_m = 22.0
        eff_wc = resolve_default_wall_count(delivery_lbl, dist_m, getattr(step, "wall_count", None))
        if eff_wc <= 0:
            return
        def_c, def_k = _resolve_def_club_and_kit()
        if not def_c:
            return
        wall_ents = build_deadball_wall_entities(
            pitch=ctx.pitch,
            bg_ctx=ctx.bg_ctx,
            ball_screen_xy=ball_xy,
            target_screen_xy=tgt_xy,
            t_kick=t_kick_w,
            flight_dur=flight_w,
            total_duration_sec=max(6.0, total_dur_est),
            def_club=def_c,
            def_kit=def_k,
            num_wall=eff_wc,
            wall_jump=bool(getattr(step, "wall_jump", True)),
            exclude_ids=_collect_wall_exclude_ids(),
            base_dir=ctx.project_root,
            paths_cfg=ctx.bg_ctx.get("paths_cfg", {}),
            is_front=ctx.is_front,
            is_away_goal=ctx.is_away_goal,
        )
        if wall_ents:
            state.wall_entities.extend(wall_ents)

    if eff_delivery == "direct_shot":
        gt = getattr(ctx.pitch, "goal_targets", None) or {}
        g_mid = gt.get("goal_middle") or gt.get("mid_low") or {"x": 1280.0, "y": 710.0}
        goal_mid_x = float(g_mid.get("x", 1280.0))
        goal_mid_y = float(g_mid.get("y", 710.0))
        target_pos = (goal_mid_x, goal_mid_y)

        if step.action_override:
            fk_action = step.action_override
        elif raw_foot == "left":
            fk_action = "free_kick_l"
        elif raw_foot == "right":
            fk_action = "free_kick_r"
        else:
            # Auto foot selection: right foot from left side curling in, left foot from right side
            fk_action = "free_kick_r" if float(fk_pos[0]) < goal_mid_x else "free_kick_l"

        kick_view = resolve_actor_view_from_vectors(
            fk_pos,
            target_pos,
            camera_view=ctx.view_id_str,
            fallback_view=state.entity_views.get(taker, "CAM_back"),
            use_eight_way=is_eight_way_active(ctx),
        )
        if step.view_override and step.view_override not in ("auto", None, ""):
            kick_view = step.view_override
        p_sc_kick = get_player_scale(fk_pos[1], ctx.bg_ctx)
        anc_x, anc_y = get_action_contact_screen_offset(
            fk_action, kick_view, p_sc_kick, ctx.project_root / "config" / "actions"
        )
        kicker_root_pos = (
            round(float(fk_pos[0]) - float(anc_x), 2),
            round(float(fk_pos[1]) - float(anc_y), 2),
        )

        # SSOT Run-Up Route (Frame 1..5 at start_pos -> Frame 5..contact_frame to kicker_root_pos -> stationary)
        runup_plan = _build_deadball_free_kick_runup_plan(
            fk_action=fk_action,
            ball_pos=fk_pos,
            target_pos=target_pos,
            end_pos=kicker_root_pos,
            ctx=ctx,
            clamp_to_pitch=True,
        )
        if not state.entity_actions.get(taker):
            state.entity_spawns[taker] = runup_plan["start_pos"]
            state.entity_positions[taker] = runup_plan["start_pos"]
        else:
            state.entity_positions[taker] = runup_plan["start_pos"]
        state.pending_deadball_runup = runup_plan

        state.current_time = t0
        state.ball_pos = fk_pos
        state.ball_carrier = taker

        norm_fk_outcome = _normalize_shot_outcome(step.outcome)
        # Resolve inline rebound target (free point or outfield teammate) without any GK timeline step
        fk_reb_pos = getattr(step, "rebound_target_pos", None) or getattr(step, "rebound_pos", None)
        fk_reb_actor = getattr(step, "rebound_target_actor", None)
        if norm_fk_outcome == "gk_block" and fk_reb_pos is None:
            if next_step is not None:
                _ns_t = str(getattr(next_step, "step_type", "") or "").lower()
                if _ns_t == "run" and getattr(next_step, "target_pos", None) is not None:
                    _ns_xy = resolve_pos_to_screen(next_step.target_pos, ctx.pitch, (1280.0, 820.0))
                    fk_reb_pos = {"x": float(_ns_xy[0]), "y": float(_ns_xy[1])}
                elif _ns_t in ("finish", "lob_finish") and getattr(next_step, "start_pos", None) is not None:
                    _ns_xy = resolve_pos_to_screen(next_step.start_pos, ctx.pitch, (1280.0, 820.0))
                    fk_reb_pos = {"x": float(_ns_xy[0]), "y": float(_ns_xy[1])}
            if fk_reb_pos is None and fk_reb_actor:
                _ra_id = resolve_actor_id(fk_reb_actor, ctx.playbook, default_role="striker")
                _ra_pos = state.entity_positions.get(_ra_id) or state.entity_spawns.get(_ra_id)
                if _ra_pos is not None:
                    fk_reb_pos = {"x": float(_ra_pos[0]), "y": float(_ra_pos[1])}
        shot_step = step.model_copy(update={
            "step_type": "finish",
            "actor": taker,
            "start_pos": {"x": float(kicker_root_pos[0]), "y": float(kicker_root_pos[1])},
            "action_override": fk_action,
            "view_override": kick_view,
            "turn_transition": False,
            "finish_target": step.finish_target or "goal_left_corner",
            "outcome": norm_fk_outcome,
            "gk_behavior": "catch" if norm_fk_outcome == "gk_catch" else ("block" if norm_fk_outcome == "gk_block" else "stay_on_line"),
            "block_direction": step.block_direction or "ins_feld",
            "rebound_pos": fk_reb_pos,
            "rebound_target_pos": fk_reb_pos,
            "rebound_target_actor": fk_reb_actor,
            "rebound_apex_px": getattr(step, "rebound_apex_px", None),
        })
        res = resolve_finish_step(shot_step, state, ctx)
        t_kick_res = float(res.get("t_kick", t0 + 0.733))
        t_goal_res = float(res.get("t_goal", t_kick_res + 0.75))
        flight_res = max(0.25, round(t_goal_res - t_kick_res, 3))
        # Use GROUND-LEVEL goal-line point (z=0) for wall geometry, NEVER elevated crossbar ball_ty!
        lp_g = gt.get("left_post_goalline") or {}
        rp_g = gt.get("right_post_goalline") or {}
        if "x" in lp_g and "y" in lp_g and "x" in rp_g and "y" in rp_g:
            wall_tgt_x = (float(lp_g["x"]) + float(rp_g["x"])) / 2.0
            wall_tgt_y = (float(lp_g["y"]) + float(rp_g["y"])) / 2.0
        else:
            wall_tgt_x = float(res.get("ball_tx_low", goal_mid_x))
            wall_tgt_y = float(res.get("ball_ty_low", goal_mid_y))
        wall_tgt_xy = (round(wall_tgt_x, 2), round(wall_tgt_y, 2))
        _maybe_attach_wall(fk_pos, wall_tgt_xy, t_kick_res, flight_res, "direct_shot", t_goal_res + 4.5)
        state.free_kick_deadball_info = {
            "fk_pos": fk_pos,
            "t_kick": round(t_kick_res, 3),
            "t_goal": round(t_goal_res, 3) if res.get("is_goal") else None,
            "delivery_type": "direct_shot",
            "taker": taker,
            "target_pos": wall_tgt_xy,
            "outcome": step.outcome or "goal",
            "is_goal": bool(res.get("is_goal", False)),
        }
        if norm_fk_outcome == "gk_block" and res.get("gk_entity") is not None:
            t_reb_land = round(t_goal_res + 0.55, 3)
            reb_tgt_xy = (
                (float(fk_reb_pos["x"]), float(fk_reb_pos["y"]))
                if isinstance(fk_reb_pos, dict) and "x" in fk_reb_pos and "y" in fk_reb_pos
                else (float(goal_mid_x), float(goal_mid_y) + 95.0)
            )
            tx_1 = float(res.get("ball_tx", goal_mid_x))
            ty_1 = float(res.get("ball_ty", goal_mid_y))
            b_sx, b_sy = float(fk_pos[0]), float(fk_pos[1])
            reb_apex = float(getattr(step, "rebound_apex_px", None) or 95.0)
            _fps_fk = max(1.0, float(getattr(ctx, "fps", 30.0) or 30.0))
            _dt_f = 1.0 / _fps_fk
            # Segment 1: free-kick flight from fk_pos to GK block contact (tx_1, ty_1)
            f1_pos, f1_scale, f1_rot = [], [], []
            n1 = max(2, int(round((t_goal_res - t_kick_res) * _fps_fk)))
            for _k in range(n1 + 1):
                _u = _k / n1
                _t = round(t_kick_res + _u * (t_goal_res - t_kick_res), 4)
                _x = round(b_sx + _u * (tx_1 - b_sx), 2)
                _gy = round(b_sy + _u * (ty_1 - b_sy), 2)
                _y = round(_gy - 4.0 * 110.0 * _u * (1.0 - _u), 2)
                f1_pos.append({"t": _t, "x": _x, "y": _y, "ground_y": _gy})
                f1_scale.append({"t": _t, "s": 1.0})
                f1_rot.append({"t": _t, "r": round(720.0 * _u, 1)})
            state.add_ball_segment(t_kick_res, t_goal_res, f1_pos, f1_scale, f1_rot)
            # Segment 2: controlled rebound from GK contact (tx_1, ty_1) to reb_tgt_xy
            r_pos, r_scale, r_rot = [], [], []
            n2 = max(2, int(round((t_reb_land - t_goal_res) * _fps_fk)))
            for _k in range(n2 + 1):
                _u = _k / n2
                _t = round(t_goal_res + _u * (t_reb_land - t_goal_res), 4)
                _x = round(tx_1 + _u * (reb_tgt_xy[0] - tx_1), 2)
                _gy = round(ty_1 + _u * (reb_tgt_xy[1] - ty_1), 2)
                _y = round(_gy - 4.0 * reb_apex * _u * (1.0 - _u), 2)
                r_pos.append({"t": _t, "x": _x, "y": _y, "ground_y": _gy})
                r_scale.append({"t": _t, "s": 1.0})
                r_rot.append({"t": _t, "r": round(720.0 + 360.0 * _u, 1)})
            state.add_ball_segment(t_goal_res, t_reb_land, r_pos, r_scale, r_rot)
            state.first_gk_entity = res.get("gk_entity")
            state.is_rebound_sequence = True
            state.rebound_info = {
                "t_kick_1": round(t_kick_res, 3),
                "t_contact": round(t_goal_res, 3),
                "t_rebound": t_reb_land,
                "reb_target": reb_tgt_xy,
            }
            state.current_time = t_reb_land
            state.ball_pos = reb_tgt_xy
            state.ball_carrier = None
        return res

    # Cross / Pass free-kick path
    target_pos = resolve_pos_to_screen(step.target_pos, ctx.pitch, (1280.0, 800.0))
    dx_fk = float(target_pos[0]) - float(fk_pos[0])
    if step.action_override:
        fk_action = step.action_override
    elif raw_foot == "left":
        fk_action = "free_kick_l"
    elif raw_foot == "right":
        fk_action = "free_kick_r"
    else:
        fk_action = "free_kick_l" if dx_fk < 0.0 else "free_kick_r"

    # SSOT Anchor Alignment: position taker root so contact_anchor touches stationary free-kick ball at contact_frame
    kick_view = resolve_actor_view_from_vectors(
        fk_pos,
        target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=state.entity_views.get(taker, "CAM_back"),
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        kick_view = step.view_override
    p_sc_kick = get_player_scale(fk_pos[1], ctx.bg_ctx)
    anc_x, anc_y = get_action_contact_screen_offset(
        fk_action, kick_view, p_sc_kick, ctx.project_root / "config" / "actions"
    )
    kicker_root_pos = (
        round(float(fk_pos[0]) - float(anc_x), 2),
        round(float(fk_pos[1]) - float(anc_y), 2),
    )

    # SSOT Run-Up Route (Frame 1..5 at start_pos -> Frame 5..contact_frame to kicker_root_pos -> stationary)
    runup_plan = _build_deadball_free_kick_runup_plan(
        fk_action=fk_action,
        ball_pos=fk_pos,
        target_pos=target_pos,
        end_pos=kicker_root_pos,
        ctx=ctx,
        clamp_to_pitch=True,
    )
    if not state.entity_actions.get(taker):
        state.entity_spawns[taker] = runup_plan["start_pos"]
        state.entity_positions[taker] = runup_plan["start_pos"]
    else:
        state.entity_positions[taker] = runup_plan["start_pos"]
    state.pending_deadball_runup = runup_plan

    state.current_time = t0
    state.ball_pos = fk_pos
    state.ball_carrier = taker

    eff_flight_dur = float(step.flight_dur or 1.05)
    delivery_step = step.model_copy(update={
        "step_type": "flank",
        "start_pos": {"x": float(kicker_root_pos[0]), "y": float(kicker_root_pos[1])},
        "action_override": fk_action,
        "view_override": kick_view,
        "turn_transition": False,
        "pass_style": step.pass_style if step.pass_style not in (None, "", "flat") else "cross",
        "flank_type": step.flank_type or "high_cross",
        "flight_dur": eff_flight_dur,
        "apex_height": float(step.apex_height or 175.0),
    })
    resolve_pass_step(delivery_step, state, ctx, next_step=next_step)
    from pipeline.playbook_helpers import get_action_timing
    c_sec_fk, _ = get_action_timing(fk_action, 0.733, 1.533)
    t_kick_cross = round(t0 + c_sec_fk, 3)
    _maybe_attach_wall(fk_pos, target_pos, t_kick_cross, eff_flight_dur, "cross", state.current_time + 4.0)
    state.free_kick_deadball_info = {
        "fk_pos": fk_pos,
        "t_kick": t_kick_cross,
        "t_goal": None,
        "delivery_type": "cross",
        "taker": taker,
        "target_pos": target_pos,
        "outcome": step.outcome or "goal",
        "is_goal": False,
    }
    return None


def resolve_pass_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Pass / Flanke / Steilpass von Passer zu Receiver mit optionalem Körperdrehungs-Übergang
    (turn_to_run_l/r von Frame 10 bis 35) und SSOT Contact-Anchor Timing.
    """
    passer = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="passer")
    receiver = resolve_actor_id(step.secondary_actor, ctx.playbook, default_role="striker")
    t_start = state.current_time

    passer_cur_pos = state.entity_positions.get(passer)
    default_pass_start = passer_cur_pos if passer_cur_pos is not None else state.ball_pos
    user_start = resolve_pos_to_screen(step.start_pos, ctx.pitch, default_pass_start)
    if not step.start_pos or (passer_cur_pos is not None and (step.actor == state.ball_carrier or math.hypot(user_start[0] - passer_cur_pos[0], user_start[1] - passer_cur_pos[1]) < 60.0)):
        pass_start_pos = default_pass_start
    elif state.mode_timeline and state.ball_pos and passer_cur_pos is None and (step.actor == state.ball_carrier or math.hypot(user_start[0] - state.ball_pos[0], user_start[1] - state.ball_pos[1]) < 60.0):
        pass_start_pos = state.ball_pos
    else:
        pass_start_pos = user_start

    # Kompakterer Flanken-/Passgeber-Spawn in side_view (nur beim initialen stehenden Start-Pass,
    # niemals mitten in einer Kette nach einem Carry!):
    # Vorgeschaltete Passgeber max. 28 m vor der Torlinie (statt Mittelkreis), damit Passgeber,
    # Kopfball-Ablage und Vollstrecker eine geschlossene Sequenz im Kamerabild bilden.
    if (
        not ctx.is_front
        and not state.mode_timeline
        and passer_cur_pos is None
        and hasattr(ctx.pitch, "screen_to_logical")
        and hasattr(ctx.pitch, "logical_to_screen")
    ):
        try:
            _ps_lx, _ps_ly = ctx.pitch.screen_to_logical(float(pass_start_pos[0]), float(pass_start_pos[1]))
            _goal_lx = 52.5 if ctx.is_away_goal else -52.5
            _dir_to_goal = 1.0 if _goal_lx > 0 else -1.0
            _dist_to_goal = abs(_goal_lx - _ps_lx)
            if _dist_to_goal > 28.0:
                _clamped_lx = _goal_lx - _dir_to_goal * 28.0
                pass_start_pos = ctx.pitch.logical_to_screen(_clamped_lx, _ps_ly)
        except Exception:
            pass

    pass_target_pos = resolve_pos_to_screen(step.target_pos, ctx.pitch, (pass_start_pos[0] + 180.0, pass_start_pos[1]))
    style = step.pass_style or "flat"
    if style in ("through_ball", "square_pass", "cutback") and hasattr(ctx.pitch, "screen_to_logical"):
        try:
            _plx, _ply = ctx.pitch.screen_to_logical(float(pass_target_pos[0]), float(pass_target_pos[1]))
            _gx = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            _dir = 1.0 if _gx > 0 else -1.0
            if abs(_gx - _plx) < 8.0 and abs(_ply) <= 14.0:
                _plx = _gx - _dir * 8.0
                pass_target_pos = ctx.pitch.logical_to_screen(_plx, _ply)
        except Exception:
            pass

    # 🚀 Lead Target (Vorhaltepunkt) Berechnung für Schnittstellenpass (through_ball) / Querpass (square_pass) / Cutback
    # Nur berechnen, wenn explizit gewünscht (use_lead_target) oder kein festes Ziel (target_pos) vorgegeben ist.
    # Bei expliziten Koordinaten (z.B. aus Opta/StatsBomb-Daten) bleibt target_pos als SSOT erhalten,
    # damit der Schusspunkt über alle 8-Kamera-Perspektiven (Front-View, Side-View, etc.) absolut identisch ist!
    if style in ("through_ball", "square_pass", "cutback") and (getattr(step, "use_lead_target", False) or not step.target_pos):
        rec_known_pos = (
            resolve_pos_to_screen(step.receiver_start_pos, ctx.pitch, pass_target_pos)
            if step.receiver_start_pos
            else state.entity_positions.get(receiver)
        )
        if rec_known_pos is not None:
            rdx = pass_target_pos[0] - rec_known_pos[0]
            rdy = pass_target_pos[1] - rec_known_pos[1]
            rdist = math.hypot(rdx, rdy)
            if rdist > 15.0:
                dir_x = rdx / rdist
                dir_y = rdy / rdist
            else:
                is_away = bool(getattr(ctx, "is_away_goal", False) or getattr(ctx.pitch, "is_away", False))
                dir_x = (1.0 if is_away else -1.0) if not ctx.is_front else 0.0
                dir_y = 0.0 if not ctx.is_front else -1.0

            fast_sprint_speed = 195.0
            rec_vel = (dir_x * fast_sprint_speed, dir_y * fast_sprint_speed)
            pass_speed_approx = 420.0
            min_dur = float(step.flight_dur or 0.65)
            ltx, lty, _ = compute_lead_pass_target(
                receiver_start=rec_known_pos,
                receiver_vel_vec=rec_vel,
                ball_start=pass_start_pos,
                pass_speed_px_s=pass_speed_approx,
                min_flight_dur=min_dur,
                max_flight_dur=1.8,
            )
            pass_target_pos = (ltx, lty)
    pass_dist = math.hypot(pass_target_pos[0] - pass_start_pos[0], pass_target_pos[1] - pass_start_pos[1])
    dx_p = pass_target_pos[0] - pass_start_pos[0]
    dy_p = pass_target_pos[1] - pass_start_pos[1]
    is_flank_step = (step.step_type == "flank" or style == "cross")
    p_sc_passer = get_player_scale(pass_start_pos[1], ctx.bg_ctx)

    if is_flank_step:
        flight_dur = float(step.flight_dur or 1.20)
        # Bogenhöhe / Scheitelpunkt (Zenith)
        if getattr(step, "apex_height", None) is not None:
            apex_height = float(step.apex_height)
        else:
            # Default Flanken-Zenith: 200px skaliert mit Passer-Tiefe
            apex_height = round(200.0 * p_sc_passer, 1)

        # Flankenfuß & Action-Auswahl:
        # `chip_l`/`chip_r` nur bei explizitem `chip_cross` oder direkter Flanke aus dem Seitenlauf
        # nahe der Außenbahn (|lateral_m| >= 22 m, nicht nach abgewehrter Ecke / Klärung).
        # Im Halbfeld / bei 2.-Ball-Flanken wird stattdessen sauberes `pass_l`/`pass_r` verwendet.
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
        _from_run_or_carry = any(tok in _prev_passer_aid for tok in ("dribble", "fast_run", "sprint", "jog", "run_with_ball"))
        _was_after_clearance = bool(isinstance(state.last_pass_info, dict) and state.last_pass_info.get("is_clearance"))
        _explicit_chip = (str(getattr(step, "flank_type", "") or "").lower() == "chip_cross")
        _use_chip_flank = _explicit_chip or (_from_run_or_carry and (not _was_after_clearance) and abs(float(_s_lat)) >= 22.0)

        _foot_pref = str(getattr(step, "pass_foot", "auto") or "auto").lower()
        if _foot_pref == "left":
            _use_left_foot = True
        elif _foot_pref == "right":
            _use_left_foot = False
        else:
            _use_left_foot = (_s_lat > _t_lat)

        if _use_chip_flank:
            pass_action = "chip_l" if _use_left_foot else "chip_r"
        else:
            pass_action = "pass_l" if _use_left_foot else "pass_r"

    elif style == "chip":
        flight_dur = float(step.flight_dur or 0.85)
        apex_height = float(getattr(step, "apex_height", None) or 120.0)
        if getattr(step, "pass_foot", "auto") == "left":
            pass_action = "chip_l"
        elif getattr(step, "pass_foot", "auto") == "right":
            pass_action = "chip_r"
        else:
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
            pass_action = "chip_l" if _s_lat > _t_lat else "chip_r"

    elif style == "through_ball":
        flight_dur = float(step.flight_dur or 0.65)
        pass_action = "pass_r" if pass_start_pos[0] >= 960.0 else "pass_l"
        apex_height = 0.0
    elif style == "square_pass":
        flight_dur = float(step.flight_dur or 0.45)
        pass_action = "pass_r" if dx_p >= 0 else "pass_l"
        apex_height = 0.0
    elif style == "cutback":
        flight_dur = float(step.flight_dur or 0.55)
        pass_action = "pass_r" if dx_p >= 0 else "pass_l"
        apex_height = 0.0
    else:  # flat
        flight_dur = float(step.flight_dur or 0.55)
        pass_action = "pass_r"
        apex_height = 0.0

    prev_passer_view = state.entity_views.get(passer, "CAM_back")
    target_passer_view = resolve_actor_view_from_vectors(
        pass_start_pos,
        pass_target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=prev_passer_view,
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        target_passer_view = step.view_override

    # Drehungs-Logik: 1 Oktant (±45°) nahtloser Wechsel in HUB_RUN, >= 2 Oktanten (>= 90°) regulärer Turn
    turn_setting = getattr(step, "turn_transition", "none")
    needs_turn, forced_turn = should_execute_turn_transition(
        from_view=prev_passer_view,
        to_view=target_passer_view,
        turn_setting=turn_setting,
    )

    turn_dur = 0.0
    if needs_turn:
        turn_act, turn_view, s_frame, e_frame, turn_dur = resolve_turn_transition(
            project_root=ctx.project_root,
            actor=passer,
            from_view=prev_passer_view,
            to_view=target_passer_view,
            dx=dx_p,
            dy=dy_p,
            fps=ctx.fps,
            forced_action=forced_turn,
        )
        # Passer führt Drehungs-Übergang aus (Frame 10-35)
        state.schedule_actor_action(
            actor=passer,
            action_id=turn_act,
            t_start=t_start,
            dur=turn_dur,
            start_pos=pass_start_pos,
            target_pos=pass_start_pos,
            view=turn_view,
            loop=False,
            start_frame=s_frame,
        )

        # Nach der Drehung hat der Spieler die Zielperspektive relativ eingenommen
        passer_view = compute_relative_turn_view(prev_passer_view, turn_act)
        state.entity_views[passer] = passer_view

        p_sc_start = get_player_scale(pass_start_pos[1], ctx.bg_ctx)
        actual_pass_action = step.action_override or pass_action
        from pipeline.playbook_helpers import get_action_contact_screen_offset
        anc_x, anc_y = get_action_contact_screen_offset(
            actual_pass_action, passer_view, p_sc_start, ctx.project_root / "config" / "actions"
        )
        pass_kick_pos = (round(pass_start_pos[0] + anc_x, 2), round(pass_start_pos[1] + anc_y, 2))

        # Ball während der Drehung dynamisch entlang der 3 Anchors (start -> turn -> exit) führen
        turn_pos_keys, turn_scale_keys, turn_rot_keys, end_turn_pos = generate_turn_ball_keys(
            project_root=ctx.project_root,
            action_id=turn_act,
            view_id=turn_view,
            pivot_pos=pass_start_pos,
            p_sc=p_sc_start,
            ctx=ctx,
            t_start=t_start,
            turn_dur=turn_dur,
            s_frame=s_frame,
            e_frame=e_frame,
            start_ball_pos=state.ball_pos if (state.mode_timeline and state.ball_carrier == passer) else pass_start_pos,
            exit_ball_pos=pass_kick_pos,
        )
        state.add_ball_segment(t_start, round(t_start + turn_dur, 3), turn_pos_keys, turn_scale_keys, turn_rot_keys)
        state.ball_pos = end_turn_pos
    else:
        _force_target_view = (
            step.step_type == "clearance"
            or str(step.action_override or "").lower() in ("header", "free_kick_r", "free_kick_l")
        )
        if (
            not _force_target_view
            and turn_setting in (False, "none", "False", "false")
            and (not step.view_override or step.view_override in ("auto", ""))
        ):
            oct_d = get_octant_distance(prev_passer_view, target_passer_view)
            passer_view = target_passer_view if oct_d <= 1 else prev_passer_view
        else:
            passer_view = target_passer_view
        state.entity_views[passer] = passer_view

    t_pass_start = round(t_start + turn_dur, 3)

    # SSOT Contact-Timing und Contact-Anchor für den Pass aus Action-Config laden
    actual_pass_action = step.action_override or pass_action
    contact_sec, contact_anc = load_action_contact_timing(
        ctx.project_root, passer, actual_pass_action, passer_view
    )
    if str(actual_pass_action or "").lower() in ("free_kick_r", "free_kick_l"):
        from pipeline.playbook_helpers import get_action_timing
        contact_sec, _ = get_action_timing(str(actual_pass_action), contact_sec, 1.533)
    t_kick = round(t_pass_start + contact_sec, 3)

    # ── Erkennung von Direktabnahmen / Kopfbällen / Fallrückziehern (Flanke -> Abschluss) ──────────
    direct_finish_step = None
    finish_action = None
    rec_finish_view = "CAM_back"
    finish_contact_sec = 0.0
    rec_contact_anc_x = 0.0
    rec_contact_anc_y = 0.0
    landing_z = 0.0
    is_scissor = False
    dur_turn_180 = 0.0
    t_turn_start = 0.0

    if next_step and next_step.step_type == "finish":
        next_shooter = resolve_actor_id(next_step.actor, ctx.playbook, default_role="striker")
        if next_shooter == receiver:
            direct_finish_step = next_step
            f_type = (next_step.finish_type or ("header" if is_flank_step else "powershot")).lower()
            f_foot = getattr(next_step, "finish_foot", None) or "right"

            if next_step.action_override:
                finish_action = next_step.action_override
            elif f_type in ("header", "flying_header"):
                finish_action = "header"
            elif f_type == "volley":
                finish_action = "volley_l" if f_foot in ("left", "l") else "volley_r"
            elif f_type in ("power", "powershot"):
                finish_action = "powershot_l" if f_foot in ("left", "l") else "powershot_r"
            elif f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick"):
                finish_action = "scissor_kick_l" if f_foot in ("left", "l") else "scissor_kick_r"
            elif f_type in ("tap_in", "tapin", "square_finish", "lob", "lob_finish"):
                finish_action = "pass_l" if f_foot in ("left", "l") else "pass_r"
            elif f_type == "chip":
                finish_action = "chip_l" if f_foot in ("left", "l") else "chip_r"
            else:
                finish_action = "header" if is_flank_step else ("powershot_l" if f_foot in ("left", "l") else "powershot_r")

            is_scissor = (
                f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick")
                or "scissor_kick" in str(finish_action)
            )

            if is_scissor:
                # Scissor Kick wird mit dem Rücken zum Tor ausgeführt -> Gesicht zur Kamera (CAM_front)
                rec_finish_view = rotate_cam_view("CAM_front", ctx.view_id_str)
                dur_turn_180 = get_action_duration("fast_turn_180", 0.7)
            else:
                goal_dx, goal_dy = (0.0, -1.0) if ctx.is_front else ((1.0, 0.0) if ctx.is_away_goal else (-1.0, 0.0))
                def_v = "CAM_back" if ctx.is_front else ("CAM_side_right" if ctx.is_away_goal else "CAM_side_left")
                rec_finish_view = determine_step_view(
                    next_step, goal_dx, goal_dy, ctx,
                    current_view=state.entity_views.get(receiver),
                    default_front=def_v
                )

            finish_contact_sec, _ = load_action_contact_timing(
                ctx.project_root, receiver, finish_action, rec_finish_view
            )
            p_sc_rec = get_player_scale(pass_target_pos[1], ctx.bg_ctx)
            from pipeline.resolvers.open_play_primitives import compute_aerial_contact_offset
            rec_contact_anc_x, rec_contact_anc_y, landing_z = compute_aerial_contact_offset(
                finish_action, rec_finish_view, p_sc_rec, ctx
            )

    elif next_step is not None:
        from pipeline.resolvers.open_play_primitives import predict_aerial_contact_target
        aerial_pred = predict_aerial_contact_target(next_step, pass_target_pos, ctx, fallback_actor=receiver)
        if aerial_pred is not None:
            rec_contact_anc_x = aerial_pred["anc_x"]
            rec_contact_anc_y = aerial_pred["anc_y"]
            landing_z = aerial_pred["landing_z"]
            finish_contact_sec = aerial_pred["contact_sec"]
        else:
            chosen_rv = getattr(step, "receiver_view", None)
            if chosen_rv and chosen_rv not in ("auto", None, ""):
                rec_arr_view = chosen_rv
            elif receiver in state.entity_positions or getattr(step, "receiver_start_pos", None):
                r_s = (
                    resolve_pos_to_screen(step.receiver_start_pos, ctx.pitch, pass_target_pos)
                    if getattr(step, "receiver_start_pos", None)
                    else state.entity_positions[receiver]
                )
                rec_arr_view = determine_step_view(
                    None,
                    pass_target_pos[0] - r_s[0],
                    pass_target_pos[1] - r_s[1],
                    ctx,
                    current_view=state.entity_views.get(receiver),
                    default_front="CAM_back",
                )
            else:
                rec_arr_view = state.entity_views.get(receiver, "CAM_back")
            rec_next_ball = _predict_next_step_ball_target(receiver, pass_target_pos, rec_arr_view, next_step, state, ctx)
            if rec_next_ball is not None:
                rec_contact_anc_x = round(rec_next_ball[0] - pass_target_pos[0], 2)
                rec_contact_anc_y = round(rec_next_ball[1] - pass_target_pos[1], 2)
                if rec_contact_anc_y < -5.0:
                    landing_z = max(landing_z, round(-rec_contact_anc_y, 2))

    is_aerial_handoff = (not direct_finish_step) and (landing_z > 5.0) and (finish_contact_sec > 0.0)
    if direct_finish_step or is_aerial_handoff:
        # Mindestflugdauer, damit der Empfänger anlaufen und rechtzeitig vor t_arrive abspringen kann
        min_flight = round(finish_contact_sec + dur_turn_180 + 0.15, 3)
        flight_dur = max(flight_dur, min_flight)

    # Athletische Synchronisation: Ballflugdauer an den Laufweg des Abnehmers anpassen,
    # damit dieser niemals übermenschliche Sprintgeschwindigkeiten (> 220 px/s) ausführen muss.
    rec_pos_for_flight = (
        resolve_pos_to_screen(step.receiver_start_pos, ctx.pitch, pass_target_pos)
        if getattr(step, "receiver_start_pos", None)
        else state.entity_positions.get(receiver)
    )
    if rec_pos_for_flight is not None:
        rec_free_t = state.entity_end_times.get(receiver, 0.0) if receiver in state.entity_positions else 0.0
        dist_rec_flight = math.hypot(pass_target_pos[0] - rec_pos_for_flight[0], pass_target_pos[1] - rec_pos_for_flight[1])
        if dist_rec_flight > 30.0:
            max_rec_sprint = 220.0
            needed_rec_time = dist_rec_flight / max_rec_sprint
            pre_kick_rec_avail = max(0.0, t_kick - rec_free_t)
            post_flight_contact = finish_contact_sec if direct_finish_step else 0.0
            min_flight_runner = round(needed_rec_time - pre_kick_rec_avail + post_flight_contact, 3)
            if min_flight_runner > flight_dur:
                max_cap = 1.05 if style in ("through_ball", "flat", "square_pass", "cutback") else 2.5
                flight_dur = max(flight_dur, min(max_cap, min_flight_runner))

    t_arrive = round(t_kick + flight_dur, 3)
    t_finish_start = round(t_arrive - finish_contact_sec, 3) if (direct_finish_step or is_aerial_handoff) else t_arrive
    t_turn_start = round(t_finish_start - dur_turn_180, 3) if is_scissor else t_finish_start

    from pipeline.playbook_helpers import get_action_contact_screen_offset
    from pipeline.resolvers.open_play_primitives import compute_aerial_contact_offset
    p_sc_passer = get_player_scale(pass_start_pos[1], ctx.bg_ctx)
    anc_x, anc_y = get_action_contact_screen_offset(
        actual_pass_action, passer_view, p_sc_passer, ctx.project_root / "config" / "actions"
    )
    incoming_aerial = getattr(state, "incoming_aerial_contact", None)
    _pass_act_l = str(actual_pass_action or "").lower()
    is_aerial_header_kick = (
        _pass_act_l == "header"
        or _pass_act_l in ("volley_l", "volley_r")
        or bool(getattr(step, "is_aerial_kick", False))
    )
    if is_aerial_header_kick:
        anc_x, _, min_aerial_z = compute_aerial_contact_offset(actual_pass_action, passer_view, p_sc_passer, ctx)
        inc_z = float(incoming_aerial.get("landing_z", 0.0)) if isinstance(incoming_aerial, dict) else 0.0
        start_z = round(max(min_aerial_z, inc_z), 2)
        kick_ground_y = round(float(pass_start_pos[1]), 2)
        kick_ball_pos = (round(float(pass_start_pos[0]) + float(anc_x), 2), round(kick_ground_y - start_z, 2))
        if isinstance(incoming_aerial, dict):
            # Sync defender jump so head meets incoming ball at t_contact with zero ground drop/hover
            t_inc = float(incoming_aerial.get("t_contact", t_pass_start))
            t_pass_start = max(0.0, round(t_inc - contact_sec, 3))
            t_kick = round(t_inc, 3)
            t_arrive = round(t_kick + flight_dur, 3)
            t_finish_start = round(t_arrive - finish_contact_sec, 3) if (direct_finish_step or is_aerial_handoff) else t_arrive
            t_turn_start = round(t_finish_start - dur_turn_180, 3) if is_scissor else t_finish_start
            inc_xy = incoming_aerial.get("ball_xy")
            if inc_xy and len(inc_xy) >= 2:
                kick_ball_pos = (round(float(inc_xy[0]), 2), round(min(float(inc_xy[1]), kick_ground_y - start_z), 2))
    else:
        kick_ball_pos = (pass_start_pos[0] + anc_x, pass_start_pos[1] + anc_y)
        start_z = 0.0
        kick_ground_y = kick_ball_pos[1]

    # SSOT Landing-Target: Ball landet exakt am contact_anchor (z.B. Stirn/Kopf bei Kopfball, Volleyfuß oder Annahmefuß)
    ball_target_x = round(pass_target_pos[0] + rec_contact_anc_x, 2)
    ball_target_y = round(pass_target_pos[1] + rec_contact_anc_y, 2)

    # Passer: Pass- / Flanken- / Dead-Ball-Animation inkl. vollem Follow-Through nach t_kick
    if str(actual_pass_action or "").lower() in ("free_kick_r", "free_kick_l"):
        full_clip_dur = get_action_duration(str(actual_pass_action), 1.533)
        follow_through = max(0.55, min(0.85, float(full_clip_dur) - float(contact_sec)))
        pass_dur = round(contact_sec + follow_through, 3)
    else:
        pass_dur = round(contact_sec + (0.50 if is_flank_step else 0.35), 3)
    _db_runup = None
    if str(actual_pass_action or "").lower() in ("free_kick_r", "free_kick_l") and state.pending_deadball_runup:
        _db_runup = state.pending_deadball_runup
        state.pending_deadball_runup = None
    state.schedule_actor_action(
        actor=passer,
        action_id=actual_pass_action,
        t_start=t_pass_start,
        dur=pass_dur,
        start_pos=_db_runup["start_pos"] if _db_runup else pass_start_pos,
        target_pos=_db_runup["end_pos"] if _db_runup else pass_start_pos,
        view=passer_view,
        loop=False,
        routes=_db_runup["build_routes"](pass_dur) if _db_runup else None,
    )

    # Ball Phase 1: Bis zum Treffpunkt ruhig halten.
    # Bei Dead-Ball-Kicks (free_kick_r / free_kick_l) bleibt der Ball zu 100 % unbeweglich (`ball_still`, 0.0 px Drift)
    # exakt auf Eckfahne/Freistoßpunkt bis `t_kick`!
    b_sc_start = get_step_ball_scale(pass_start_pos[1], ctx)
    is_dead_ball_kick = str(actual_pass_action or "").lower() in ("free_kick_r", "free_kick_l")
    if is_dead_ball_kick:
        locked_spot = state.ball_pos if state.ball_pos is not None else pass_start_pos
        lx_lock = round(float(locked_spot[0]), 2)
        ly_lock = round(float(locked_spot[1]), 2)
        kick_ball_pos = (lx_lock, ly_lock)
        kick_ground_y = ly_lock
        lock_dur = round(max(0.0, t_kick - t_pass_start), 3)
        b_sc_lock = get_step_ball_scale(ly_lock, ctx)
        if lock_dur > 0.0:
            state.mode_timeline.append({
                "prop_mode_id": "ball_still",
                "t_start": round(t_pass_start, 3),
                "t_end": round(t_kick, 3),
                "anim": {
                    "pos": [
                        {"t": 0.0, "x": lx_lock, "y": ly_lock, "ground_y": ly_lock},
                        {"t": lock_dur, "x": lx_lock, "y": ly_lock, "ground_y": ly_lock},
                    ],
                    "scale": [
                        {"t": 0.0, "s": b_sc_lock},
                        {"t": lock_dur, "s": b_sc_lock},
                    ],
                },
            })
    elif not (is_aerial_header_kick and isinstance(incoming_aerial, dict)):
        windup_start_pos = state.ball_pos if (state.mode_timeline and state.ball_carrier == passer and state.ball_pos is not None) else kick_ball_pos
        if is_aerial_header_kick:
            windup_y = round(min(float(windup_start_pos[1]), float(kick_ball_pos[1])), 2)
            p1_pos = [
                {"t": t_pass_start, "x": round(float(windup_start_pos[0]), 2), "y": windup_y, "ground_y": kick_ground_y},
                {"t": t_kick, "x": round(float(kick_ball_pos[0]), 2), "y": round(float(kick_ball_pos[1]), 2), "ground_y": kick_ground_y},
            ]
        else:
            if math.hypot(windup_start_pos[0] - kick_ball_pos[0], windup_start_pos[1] - kick_ball_pos[1]) <= 60.0 * max(0.25, p_sc_passer):
                kick_ball_pos = windup_start_pos
                kick_ground_y = kick_ball_pos[1]
            p1_pos = [
                {"t": t_pass_start, "x": windup_start_pos[0], "y": windup_start_pos[1], "ground_y": windup_start_pos[1]},
                {"t": t_kick, "x": kick_ball_pos[0], "y": kick_ball_pos[1], "ground_y": kick_ball_pos[1]},
            ]
        p1_scale = [{"t": t_pass_start, "s": b_sc_start}, {"t": t_kick, "s": b_sc_start}]
        p1_rot = [{"t": t_pass_start, "r": 0.0}, {"t": t_kick, "r": 0.0}]
        state.add_ball_segment(t_pass_start, t_kick, p1_pos, p1_scale, p1_rot)

    # Ball Phase 2: Flugbahn (Parabel oder flacher Rollball) vom Treffpunkt zum Ziel-Anchor
    flight_keys = 16 if (is_flank_step or style == "chip") else 10
    p2_pos = []
    p2_scale = []
    p2_rot = []
    dx_flight = ball_target_x - kick_ball_pos[0]
    rot_sign = -1.0 if dx_flight < -10.0 else 1.0
    spin_deg = 720.0 if is_flank_step else 540.0
    is_ground_pass = (apex_height <= 0.0) and not is_flank_step and (style != "chip")

    for i in range(flight_keys + 1):
        p = float(i) / flight_keys
        p_pos = (1.0 - math.pow(1.0 - p, 1.75)) if is_ground_pass else p
        t_curr = round(t_kick + (p * flight_dur), 4)
        cur_x = kick_ball_pos[0] + p_pos * (ball_target_x - kick_ball_pos[0])
        ground_y = kick_ground_y + p_pos * (pass_target_pos[1] - kick_ground_y)
        z_arc = (1.0 - p) * start_z + p * landing_z + math.sin(p * math.pi) * apex_height

        # Authentischer Rasen-Bounce / Skip-Effekt für flache Pässe
        if is_ground_pass and landing_z <= 5.0:
            skip_bounce = abs(math.sin(p * 2.0 * math.pi)) * ((1.0 - p) ** 1.5) * (18.0 * p_sc_passer)
            z_arc += skip_bounce

        cur_y = ground_y - z_arc
        b_sc = get_step_ball_scale(ground_y, ctx)
        p2_pos.append({"t": t_curr, "x": round(cur_x, 2), "y": round(cur_y, 2), "ground_y": round(ground_y, 2)})
        p2_scale.append({"t": t_curr, "s": round(b_sc, 3)})
        p2_rot.append({"t": t_curr, "r": round(rot_sign * p_pos * spin_deg, 1)})

    state.add_ball_segment(t_kick, t_arrive, p2_pos, p2_scale, p2_rot)
    if is_aerial_handoff:
        state.incoming_aerial_contact = {
            "t_contact": t_arrive,
            "ball_xy": (ball_target_x, ball_target_y),
            "ground_y": pass_target_pos[1],
            "landing_z": landing_z,
        }
    else:
        state.incoming_aerial_contact = None

    # ── Receiver: Intelligenter Laufweg und Timing-Synchronisation ────────────
    r_cfg = load_timing_config(ctx.project_root).get("receiver", {})
    nat_speed = float(r_cfg.get("default_run_speed", 125.0))
    min_speed = float(r_cfg.get("min_run_speed", 85.0))

    chosen_rec_view = getattr(step, "receiver_view", None)
    chosen_rec_act = getattr(step, "receiver_action", None) or "fast_run"
    target_rec_time = t_turn_start if is_scissor else (t_finish_start if (direct_finish_step or is_aerial_handoff) else t_arrive)

    if receiver in state.entity_positions:
        # Case A: Receiver existiert bereits auf dem Platz (z.B. vorge-spawnter Stürmer oder Rückkehrer).
        # Starte IMMER exakt von seiner aktuellen Position (kein Teleport/Rückwärts-Jump zu stale receiver_start_pos!).
        rec_start = state.entity_positions[receiver]

        dx_rec = round(pass_target_pos[0] - rec_start[0], 2)
        dy_rec = round(pass_target_pos[1] - rec_start[1], 2)
        dist_rec = math.hypot(dx_rec, dy_rec)

        if chosen_rec_view and chosen_rec_view not in ("auto", None, ""):
            rec_view = chosen_rec_view
        else:
            rec_view = determine_step_view(None, dx_rec, dy_rec, ctx, current_view=state.entity_views.get(receiver), default_front="CAM_back")

        rec_free_time = state.entity_end_times.get(receiver, 0.0)
        total_avail_window = max(0.2, round(target_rec_time - rec_free_time, 3))
        # Wenn vor diesem Pass bereits andere Spielzüge liefen (z. B. corner_kick + clearance),
        # darf der Stürmer erst ab seinem eigentlichen Anlauf-Fenster (nahe t_start) loslaufen —
        # davor hält er sauber Position (idle) statt frühzeitig zu tief in den 5er zu driften.
        waiting_from_earlier_steps = (rec_free_time + 0.25 < t_start)

        _has_explicit_track_spawn = False
        _pb_tracks = getattr(ctx.playbook, "player_tracks", None) or {}
        for _tk, _tv in (_pb_tracks.items() if isinstance(_pb_tracks, dict) else []):
            _tpid = str(getattr(_tv, "player_id", None) or (_tv.get("player_id") if isinstance(_tv, dict) else _tk)).lower()
            _tsp = getattr(_tv, "spawn_pos", None) or (_tv.get("spawn_pos") if isinstance(_tv, dict) else None)
            if _tpid == str(receiver).lower() and _tsp is not None:
                _has_explicit_track_spawn = True
                break

        if dist_rec < 8.0 or chosen_rec_act == "idle":
            if chosen_rec_view and chosen_rec_view not in ("auto", None, ""):
                wait_view = chosen_rec_view
            else:
                from pipeline.resolvers.open_play_primitives import resolve_face_the_ball_view
                wait_view = resolve_face_the_ball_view(
                    rec_start,
                    pass_start_pos,
                    camera_view=ctx.view_id_str,
                    fallback_view=state.entity_views.get(receiver, rec_view),
                    use_eight_way=is_eight_way_active(ctx),
                )
            state.schedule_actor_action(
                actor=receiver,
                action_id="idle",
                t_start=rec_free_time,
                dur=total_avail_window,
                start_pos=rec_start,
                target_pos=rec_start,
                view=wait_view,
                loop=True
            )
        elif waiting_from_earlier_steps:
            # Halte Position (idle) während vorheriger Schritte, dann direkter monotoner Anlauf <= v_max zum Kontaktpunkt
            approach_cap = max(0.35, round(target_rec_time - max(rec_free_time, t_start - 0.15), 3))
            run_dur = round(max(0.35, min(approach_cap, dist_rec / nat_speed)), 3)
            idle_dur = round(max(0.0, total_avail_window - run_dur), 3)
            eff_start, run_dur, idle_dur = _enforce_route_speed_budget(
                rec_start, pass_target_pos, run_dur, chosen_rec_act, ctx.pitch, idle_buffer=idle_dur
            )
            if (not _has_explicit_track_spawn) and eff_start != rec_start and not state.entity_actions.get(receiver):
                state.entity_spawns[receiver] = eff_start
                state.entity_positions[receiver] = eff_start
                rec_start = eff_start
            if idle_dur > 0.05:
                from pipeline.resolvers.open_play_primitives import resolve_face_the_ball_view
                idle_view = resolve_face_the_ball_view(
                    rec_start,
                    pass_start_pos,
                    camera_view=ctx.view_id_str,
                    fallback_view=state.entity_views.get(receiver, rec_view),
                    use_eight_way=is_eight_way_active(ctx),
                )
                state.schedule_actor_action(
                    actor=receiver,
                    action_id="idle",
                    t_start=rec_free_time,
                    dur=idle_dur,
                    start_pos=rec_start,
                    target_pos=rec_start,
                    view=idle_view,
                    loop=True
                )
            state.schedule_actor_action(
                actor=receiver,
                action_id=chosen_rec_act,
                t_start=round(rec_free_time + idle_dur, 3),
                dur=run_dur,
                start_pos=rec_start,
                target_pos=pass_target_pos,
                view=rec_view,
                loop=True
            )
        else:
            speed_from_free = dist_rec / total_avail_window
            if speed_from_free >= min_speed:
                eff_dur = total_avail_window
                if not _has_explicit_track_spawn:
                    eff_start, eff_dur, _ = _enforce_route_speed_budget(
                        rec_start, pass_target_pos, total_avail_window, chosen_rec_act, ctx.pitch, idle_buffer=0.0
                    )
                    if eff_start != rec_start and not state.entity_actions.get(receiver):
                        state.entity_spawns[receiver] = eff_start
                        state.entity_positions[receiver] = eff_start
                        rec_start = eff_start
                state.schedule_actor_action(
                    actor=receiver,
                    action_id=chosen_rec_act,
                    t_start=rec_free_time,
                    dur=eff_dur,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )
            elif style in ("through_ball", "square_pass", "cutback") and speed_from_free >= 145.0:
                # Schnittstellenpass / Querpass / Cutback: Receiver sprintet im vollen Lauf (fast_run) ohne Standpause
                state.schedule_actor_action(
                    actor=receiver,
                    action_id="fast_run",
                    t_start=rec_free_time,
                    dur=total_avail_window,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )
            else:
                # Distanz ist kurz, sodass ein Dauerlauf zu langsam wäre (< min_speed).
                # Aufteilung in natürliches Warten (idle) und getimten Antritt zum Ball:
                run_dur = round(max(0.35, min(total_avail_window, dist_rec / nat_speed)), 3)
                idle_dur = round(total_avail_window - run_dur, 3)

                if idle_dur > 0.05:
                    idle_view = state.entity_views.get(receiver, rec_view)
                    state.schedule_actor_action(
                        actor=receiver,
                        action_id="idle",
                        t_start=rec_free_time,
                        dur=idle_dur,
                        start_pos=rec_start,
                        target_pos=rec_start,
                        view=idle_view,
                        loop=True
                    )
                state.schedule_actor_action(
                    actor=receiver,
                    action_id=chosen_rec_act,
                    t_start=round(rec_free_time + idle_dur, 3),
                    dur=run_dur,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )
    else:
        # Case B: Receiver wird neu gespawnt (z.B. Füllkrug beim ersten Pass)
        if step.receiver_start_pos:
            rec_start = resolve_pos_to_screen(step.receiver_start_pos, ctx.pitch, pass_target_pos)
            run_dx = pass_target_pos[0] - rec_start[0]
            run_dy = pass_target_pos[1] - rec_start[1]
            dist_rec = math.hypot(run_dx, run_dy)
            eff_rec_start = 0.0
            avail_dur = max(0.2, round(target_rec_time - eff_rec_start, 3))
            # Realistisches Sprinttempo-Clamp (<= 9.0 m/s): verhindert Überschall-Eislaufen bei langen Kontern
            if hasattr(ctx.pitch, "screen_to_logical") and dist_rec > 20.0:
                try:
                    _rlx0, _rly0 = ctx.pitch.screen_to_logical(float(rec_start[0]), float(rec_start[1]))
                    _rlx1, _rly1 = ctx.pitch.screen_to_logical(float(pass_target_pos[0]), float(pass_target_pos[1]))
                    _dist_m = math.hypot(_rlx1 - _rlx0, _rly1 - _rly0)
                    _max_dist_m = 9.0 * avail_dur
                    if _dist_m > _max_dist_m and _dist_m > 1e-3:
                        _ratio = _max_dist_m / _dist_m
                        _clx = _rlx1 - (_rlx1 - _rlx0) * _ratio
                        _cly = _rly1 - (_rly1 - _rly0) * _ratio
                        rec_start = ctx.pitch.logical_to_screen(_clx, _cly)
                        run_dx = pass_target_pos[0] - rec_start[0]
                        run_dy = pass_target_pos[1] - rec_start[1]
                        dist_rec = math.hypot(run_dx, run_dy)
                except Exception:
                    pass
        else:
            # Automatischer realistischer Anlaufweg basierend auf Passflugzeit
            eff_rec_start = t_start
            avail_dur = max(0.2, round(target_rec_time - t_start, 3))
            min_dist = float(r_cfg.get("min_approach_dist_px", 60.0))
            max_dist = float(r_cfg.get("max_approach_dist_px", 160.0))
            approach_dist = min(max_dist, max(min_dist, round(nat_speed * avail_dur, 1)))

            if not ctx.is_front:
                # In Side-View: Tor liegt horizontal auf der X-Achse (Home: -X links, Away: +X rechts)
                is_away = bool(getattr(ctx, "is_away_goal", False) or getattr(ctx.pitch, "is_away", False))
                goal_dir_x = 1.0 if is_away else -1.0
                if abs(dx_p) > 20.0:
                    dir_x = goal_dir_x
                    dir_y = 0.3 * (1.0 if dy_p >= 0 else -1.0)
                else:
                    dir_x = goal_dir_x
                    dir_y = 0.0
            else:
                # Vektorielle Anlaufrichtung: Dem Pass entgegen und aufs Tor zu (Front-View: Tor bei -Y)
                if dy_p < -10.0:
                    dir_x = 0.5 * (1.0 if dx_p >= 0 else -1.0) if abs(dx_p) > 20.0 else 0.0
                    dir_y = -1.0
                elif dy_p > 10.0:
                    dir_x = -0.5 * (1.0 if dx_p >= 0 else -1.0)
                    dir_y = 1.0
                else:
                    dir_x = -1.0 if dx_p >= 0 else 1.0
                    dir_y = -0.3

            norm_dir = math.hypot(dir_x, dir_y)
            ux = dir_x / norm_dir if norm_dir > 0 else (goal_dir_x if not ctx.is_front else 0.0)
            uy = dir_y / norm_dir if norm_dir > 0 else (0.0 if not ctx.is_front else -1.0)

            rec_start_x = round(pass_target_pos[0] - ux * approach_dist, 1)
            rec_start_y = round(pass_target_pos[1] - uy * approach_dist, 1)
            rec_start = (rec_start_x, rec_start_y)
            run_dx = pass_target_pos[0] - rec_start_x
            run_dy = pass_target_pos[1] - rec_start_y
            dist_rec = math.hypot(run_dx, run_dy)

        if chosen_rec_view and chosen_rec_view not in ("auto", None, ""):
            rec_view = chosen_rec_view
        else:
            rec_view = determine_step_view(None, run_dx, run_dy, ctx, current_view=None, default_front="CAM_back")

        if dist_rec < 8.0 or chosen_rec_act == "idle":
            state.schedule_actor_action(
                actor=receiver,
                action_id="idle",
                t_start=eff_rec_start,
                dur=avail_dur,
                start_pos=rec_start,
                target_pos=rec_start,
                view=rec_view,
                loop=True
            )
        else:
            speed_avail = dist_rec / avail_dur
            if speed_avail < min_speed and style not in ("through_ball", "square_pass", "cutback"):
                run_dur = round(max(0.35, min(avail_dur, dist_rec / nat_speed)), 3)
                idle_dur = round(avail_dur - run_dur, 3)
                if idle_dur > 0.05:
                    idle_view = state.entity_views.get(receiver, rec_view)
                    state.schedule_actor_action(
                        actor=receiver,
                        action_id="idle",
                        t_start=eff_rec_start,
                        dur=idle_dur,
                        start_pos=rec_start,
                        target_pos=rec_start,
                        view=idle_view,
                        loop=True
                    )
                state.schedule_actor_action(
                    actor=receiver,
                    action_id=chosen_rec_act,
                    t_start=round(eff_rec_start + idle_dur, 3),
                    dur=run_dur,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )
            else:
                state.schedule_actor_action(
                    actor=receiver,
                    action_id=chosen_rec_act,
                    t_start=eff_rec_start,
                    dur=avail_dur,
                    start_pos=rec_start,
                    target_pos=pass_target_pos,
                    view=rec_view,
                    loop=True
                )

    if is_scissor:
        turn_view = state.entity_views.get(receiver, "CAM_back")
        state.schedule_actor_action(
            actor=receiver,
            action_id="fast_turn_180",
            t_start=t_turn_start,
            dur=dur_turn_180,
            start_pos=pass_target_pos,
            target_pos=pass_target_pos,
            view=turn_view,
            loop=False,
        )
        state.entity_views[receiver] = rec_finish_view

    pass_info = {
        "passer": passer,
        "receiver": receiver,
        "pass_start_pos": pass_start_pos,
        "pass_target_pos": pass_target_pos,
        "t_pass_start": round(t_pass_start, 3),
        "t_pass_kick": round(t_kick, 3),
        "t_pass_arrive": round(t_arrive, 3),
        "pass_style": style,
        "is_flank_step": is_flank_step,
        "is_clearance": (step.step_type == "clearance"),
    }
    state.last_pass_info = pass_info

    if direct_finish_step:
        state.last_passer_pos = pass_start_pos
        state.last_passer_actor = passer
        state.current_time = round(t_finish_start, 3)
        state.ball_pos = (ball_target_x, ball_target_y)
        state.ball_carrier = receiver
        state.direct_flank_finish = {
            "shooter": receiver,
            "t_arrive": t_arrive,
            "t_finish_start": t_finish_start,
            "ball_contact_pos": (ball_target_x, ball_target_y),
            "contact_sec": finish_contact_sec,
            "contact_anc": {"x": rec_contact_anc_x, "y": rec_contact_anc_y},
            "finish_action": finish_action,
            "shooter_view": rec_finish_view,
            "is_scissor": is_scissor,
            "pre_scissor_view": turn_view if is_scissor else None,
        }
    else:
        state.last_passer_pos = pass_start_pos
        state.last_passer_actor = passer
        state.current_time = round(t_arrive, 3)
        state.ball_pos = (ball_target_x, ball_target_y)
        state.ball_carrier = receiver
        state.direct_flank_finish = None



def resolve_initial_rebound_shot(step: PlayStep, state: PlayState, ctx: StepContext) -> Dict[str, Any]:
    """Initialer Torschuss bei einem Abstauber / Rebound:
    Der Schütze zieht ab, der Torwart wehrt nach vorne ab (gk_block_short oder Hechtparade),
    der Ball springt an die Rebound-Koordinate im Strafraum, und der Torwart friert regungslos
    am Boden ein (Keeper Freeze Rule), während der Nachschuss-Schütze bereits einläuft.
    """
    shooter = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    gk_actor = resolve_actor_id(step.secondary_actor, ctx.playbook, default_role="gk")
    t_start = state.current_time

    shooter_cur_pos = state.entity_positions.get(shooter)
    if step.start_pos:
        shot_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, shooter_cur_pos or state.ball_pos or (1280.0, 720.0))
    elif shooter_cur_pos:
        shot_pos = shooter_cur_pos
    elif state.mode_timeline and state.ball_pos:
        shot_pos = state.ball_pos
    else:
        shot_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos or (1280.0, 720.0))

    # Harter Strafraum-/Fünfer-Clamp vor dem Torwart (>= 8.0 m vor Torlinie, nie in den Keeper!)
    if hasattr(ctx.pitch, "screen_to_logical"):
        try:
            _slx_c, _sly_c = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
            _gx_c = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            _dir_c = 1.0 if _gx_c > 0 else -1.0
            if abs(_gx_c - _slx_c) < 8.0 and abs(_sly_c) <= 14.0:
                _slx_c = _gx_c - _dir_c * 8.0
                shot_pos = ctx.pitch.logical_to_screen(_slx_c, _sly_c)
        except Exception:
            pass

    f_type = (step.finish_type or "power").lower()
    f_foot = getattr(step, "finish_foot", None) or "right"
    f_action = "powershot_l" if f_foot in ("left", "l") else "powershot_r"
    if step.action_override:
        f_action = step.action_override

    shooter_view = determine_step_view(
        step, 0.0, -1.0, ctx, current_view=state.entity_views.get(shooter), default_front="CAM_back"
    )
    contact_sec, contact_anc = load_action_contact_timing(
        ctx.project_root, shooter, f_action, shooter_view
    )
    t_kick = round(t_start + contact_sec, 3)
    shot_act_dur = get_action_duration(f_action, round(contact_sec + 0.77, 3))
    state.schedule_actor_action(
        actor=shooter,
        action_id=f_action,
        t_start=t_start,
        dur=shot_act_dur,
        start_pos=shot_pos,
        target_pos=shot_pos,
        view=shooter_view,
        loop=False
    )

    p_sc = get_player_scale(shot_pos[1], ctx.bg_ctx)
    from pipeline.playbook_helpers import get_action_contact_screen_offset
    anc_x, anc_y = get_action_contact_screen_offset(
        f_action, shooter_view, p_sc, ctx.project_root / "config" / "actions"
    )
    if "header" in str(f_action).lower():
        # Kopfbälle exakt an die reale Kopf-Koordinate (Stirn/Scheitel) des gecachten Sprites binden
        try:
            from PIL import Image as _PILImage
            import numpy as _np
            _act_cfg_p = ctx.project_root / "config" / "actions" / "shoots" / "header.json"
            _act_cfg = json.loads(_act_cfg_p.read_text(encoding="utf-8-sig")) if _act_cfg_p.is_file() else {}
            _cframe = int((_act_cfg.get("timing") or {}).get("contact_frame", 30))
            _s_anc = ((_act_cfg.get("anchors_by_view") or {}).get(shooter_view) or {}).get("start_anchor") or {}
            _sole_x = float(_s_anc.get("x", 515.2))
            _sole_y = float(_s_anc.get("y", 749.2))
            _cw = float(_s_anc.get("canvas_w", 1024.0))
            _ch = float(_s_anc.get("canvas_h", 1080.0))
            _club_atk = getattr(ctx.playbook, "attacking_team", None) or getattr(ctx.playbook, "home_team", "")
            _kit_atk = getattr(ctx.playbook, "home_kit", "home")
            _spr_dir = ctx.project_root / "assets" / "actions_stylized" / str(_club_atk) / str(_kit_atk) / str(shooter) / str(f_action) / str(shooter_view)
            _cand_f = _spr_dir / f"{_cframe:04d}.webp"
            if _cand_f.is_file():
                with _PILImage.open(_cand_f) as _him:
                    _ha = _np.array(_him.convert("RGBA"))[..., 3]
                _hys, _hxs = _np.where(_ha > 20)
                if len(_hys) > 0:
                    _y_top = int(_hys.min())
                    _head_xs = _hxs[_hys < _y_top + 18]
                    _hx_px = float(_np.mean(_head_xs)) if len(_head_xs) > 0 else float(_sole_x)
                    _hy_px = float(_y_top + 18)  # Stirn-Kontakt leicht unter Scheitel
                    _img_w, _img_h = _him.size
                    _sx_fac = float(_img_w) / _cw if _cw > 0 else 1.0
                    _sy_fac = float(_img_h) / _ch if _ch > 0 else 1.0
                    _eff_sc = float(p_sc)
                    if ctx.is_front and hasattr(ctx.pitch, "project_world_to_screen"):
                        # In 3D-Kameraprojektion entspricht scale_from_y der echten Darstellungsgröße
                        _eff_sc = max(0.50, min(1.05, float(p_sc) * 0.65 if float(p_sc) > 0.90 else float(p_sc)))
                    anc_x = (_hx_px / _sx_fac - _sole_x) * _eff_sc
                    anc_y = (_hy_px / _sy_fac - _sole_y) * _eff_sc
        except Exception:
            pass
    ball_sx = round(shot_pos[0] + anc_x, 1)
    ball_sy = round(shot_pos[1] + anc_y, 1)

    b_sc_shot = get_step_ball_scale(shot_pos[1], ctx)
    start_shot_pos = state.ball_pos if state.ball_pos is not None else shot_pos
    hold_pos = [
        {"t": t_start, "x": start_shot_pos[0], "y": start_shot_pos[1], "ground_y": start_shot_pos[1]},
        {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
    ]
    hold_scale = [{"t": t_start, "s": b_sc_shot}, {"t": t_kick, "s": b_sc_shot}]
    hold_rot = [{"t": t_start, "r": 0.0}, {"t": t_kick, "r": 0.0}]
    state.add_ball_segment(t_start, t_kick, hold_pos, hold_scale, hold_rot)

    target_str = step.finish_target or "goal_right_corner"
    is_post_hit = (step.outcome == "miss_post" or "post" in str(step.outcome).lower())
    lp = ctx.pitch.goal_targets.get("left_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
    rp = ctx.pitch.goal_targets.get("right_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
    goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else 1280.0

    if is_post_hit:
        is_left_post = "left" in target_str.lower()
        post_prefix = "left" if is_left_post else "right"
        is_high = any(k in target_str.lower() for k in ("crossbar", "corner", "high", "top", "latte"))

        # Exact anchor from pitch.goal_targets (synced across front_view and side_view)
        post_anchor_bottom = ctx.pitch.goal_targets.get(f"{post_prefix}_post_goalline") or ctx.pitch.goal_targets.get(f"goal_{post_prefix}_post_goalline")
        post_anchor_top = ctx.pitch.goal_targets.get(f"{post_prefix}_crossbar") or ctx.pitch.goal_targets.get(f"goal_{post_prefix}_crossbar")

        if post_anchor_bottom and post_anchor_top:
            if is_high:
                target_x = float(post_anchor_top["x"])
                target_y = float(post_anchor_top["y"])
            else:
                # Pfostentreffer deterministisch auf ca. 30% Pfostenhöhe (Unterkante bis Latte)
                target_x = float(post_anchor_bottom["x"])
                target_y = float(post_anchor_bottom["y"]) - 0.30 * (float(post_anchor_bottom["y"]) - float(post_anchor_top["y"]))
        elif post_anchor_bottom:
            target_x = float(post_anchor_bottom["x"])
            target_y = float(post_anchor_bottom["y"])
        else:
            post_ly = -3.66 if is_left_post else 3.66
            post_lx = 52.5 if ctx.is_away_goal else -52.5
            target_x, target_y = resolve_pos_to_screen([post_lx, post_ly], ctx.pitch, (1280.0, 706.0))

        bt = {
            "ball_tx": round(target_x, 1),
            "ball_ty": round(target_y, 1),
            "target_side": post_prefix,
            "is_in_gk_corner": False,
            "target_modulated": False,
            "original_ball_tx": round(target_x, 1),
            "original_ball_ty": round(target_y, 1),
            "is_high": is_high,
        }
    else:
        bt = resolve_ball_target(
            target_lower=target_str.lower(),
            is_away_goal=ctx.is_away_goal,
            goal_targets=ctx.pitch.goal_targets,
            gk_behavior="block",
            is_goal=False,
            fallback_tx=1280.0,
            fallback_ty=706.5,
            gk_base_x=goal_mid_x,
        )
        # Echte TW-Parade (Abklatscher): Garantiert deutlichen Abstand zum Pfosten, damit
        # der Ball sichtbar auf den Torwarthandschuhen und keinesfalls am Pfosten einschlägt.
        lp_x = float(lp.get("x", 1090.5)) if isinstance(lp, dict) else 1090.5
        rp_x = float(rp.get("x", 1468.0)) if isinstance(rp, dict) else 1468.0
        post_margin = 65.0
        if ctx.is_front:
            bt["ball_tx"] = round(max(lp_x + post_margin, min(rp_x - post_margin, bt["ball_tx"])), 1)
            bt["ball_ty"] = round(max(585.0, bt["ball_ty"]), 1)

    dist_px = math.hypot(bt["ball_tx"] - ball_sx, bt["ball_ty"] - ball_sy)
    flight_dur = round(max(0.40, min(0.85, dist_px / 650.0)), 3)
    t_contact = round(t_kick + flight_dur, 3)

    # Ballflug Segment 1: Schuss zum Torwart
    b_sc_target = get_step_ball_scale(bt["ball_ty"], ctx)
    shot_pos_keys = [
        {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": shot_pos[1]},
        {"t": t_contact, "x": bt["ball_tx"], "y": bt["ball_ty"], "ground_y": bt["ball_ty"]},
    ]
    shot_scale_keys = [{"t": t_kick, "s": b_sc_shot}, {"t": t_contact, "s": b_sc_target}]
    shot_rot_keys = [{"t": t_kick, "r": 0.0}, {"t": t_contact, "r": 720.0}]
    state.add_ball_segment(t_kick, t_contact, shot_pos_keys, shot_scale_keys, shot_rot_keys)

    # Torwart wehrt ab und friert am Boden ein (Keeper Freeze Rule)
    is_away_for_gk = bool(ctx.is_away_goal or getattr(ctx.pitch, "is_away", False))
    gk_view = ("CAM_side_left" if is_away_for_gk else "CAM_side_right") if not ctx.is_front else rotate_cam_view("CAM_front", ctx.view_id_str)
    shot_context = {
        "t_kick": t_kick,
        "flight_duration": flight_dur,
        "ball_tx": bt["ball_tx"],
        "ball_ty": bt["ball_ty"],
        "ball_sx": ball_sx,
        "ball_sy": ball_sy,
        "target_side": bt["target_side"],
        "is_goal": False,
        "is_away": ctx.is_away_goal,
        "gk_view": gk_view,
        "total_duration": t_contact + 4.5,
        "gk_behavior": "dive" if is_post_hit else "block",
        "block_direction": "ins_feld",
        "target": target_str,
    }
    gk_pb = ctx.playbook or OpenPlayPlaybook(playbook_type="open_play", cast={"striker": shooter, "gk": gk_actor})
    if hasattr(gk_pb, "cast") and gk_pb.cast:
        if hasattr(gk_pb.cast, "gk"):
            gk_pb.cast.gk = gk_actor
        elif isinstance(gk_pb.cast, dict):
            gk_pb.cast["gk"] = gk_actor
    gk_entity, ball_impact = resolve_goalkeeper(gk_pb, shot_context, ctx.pitch, ctx.bg_ctx)

    # Ballflug Segment 2: Abpraller / Rebound in den Strafraum
    reb_target = resolve_pos_to_screen(getattr(step, "rebound_pos", None) or (1120.0, 780.0), ctx.pitch, (1120.0, 780.0))
    t_reb_dur = 0.40
    t_rebound = round(t_contact + t_reb_dur, 3)
    b_sc_reb = get_step_ball_scale(reb_target[1], ctx)
    reb_pos_keys = [
        {"t": t_contact, "x": bt["ball_tx"], "y": bt["ball_ty"], "ground_y": bt["ball_ty"]},
        {"t": round(t_contact + 0.20, 3), "x": round((bt["ball_tx"] + reb_target[0]) / 2.0, 1), "y": round((bt["ball_ty"] + reb_target[1]) / 2.0 - 25.0, 1), "ground_y": round((bt["ball_ty"] + reb_target[1]) / 2.0, 1)},
        {"t": t_rebound, "x": reb_target[0], "y": reb_target[1], "ground_y": reb_target[1]},
    ]
    reb_scale_keys = [{"t": t_contact, "s": b_sc_target}, {"t": t_rebound, "s": b_sc_reb}]
    reb_rot_keys = [{"t": t_contact, "r": 720.0}, {"t": t_rebound, "r": 1080.0}]
    state.add_ball_segment(t_contact, t_rebound, reb_pos_keys, reb_scale_keys, reb_rot_keys)

    state.ball_pos = reb_target
    state.ball_carrier = None
    state.current_time = t_rebound
    state.rebound_info = {
        "t_kick_1": t_kick,
        "t_contact": t_contact,
        "t_rebound": t_rebound,
        "reb_target": reb_target,
    }
    return {
        "gk_entity": gk_entity,
        "t_rebound": t_rebound,
        "rebound_pos": reb_target,
        "is_post_hit": is_post_hit,
        "t_post": t_contact if is_post_hit else None,
    }


# ── 5. FINISH STEP ────────────────────────────────────────────────────────────

def resolve_finish_step(step: PlayStep, state: PlayState, ctx: StepContext) -> Dict[str, Any]:
    """Abschluss aufs Tor (Powershot, Finesse, Header, Volley) mit vollständiger
    Torwart-, Tornetz- und Banden-Kinetik, Contact-Timing und Contact-Anchor.
    """
    shot_mod = getattr(step, "shot_modifier", None) or getattr(ctx.playbook, "shot_modifier", None)
    is_deflected = (shot_mod == "deflected" or bool(getattr(step, "is_deflected", False)) or bool(getattr(ctx.playbook, "is_deflected", False)))
    shooter = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    if is_deflected:
        gk_actor = resolve_actor_id(None, ctx.playbook, default_role="gk")
        def_actor = resolve_actor_id(step.secondary_actor, ctx.playbook, default_role="defender")
    else:
        gk_actor = resolve_actor_id(step.secondary_actor, ctx.playbook, default_role="gk")
        def_actor = resolve_actor_id(None, ctx.playbook, default_role="defender")
    t_start = state.current_time

    # Regisseur-Treue & Standposition des Schützen:
    # Priorität 1: Wenn step.start_pos explizit gesetzt ist -> exakt dort schießen
    # Priorität 2: Wenn der Schütze bereits an einer Position steht -> exakt dort schießen
    # Priorität 3: Ballposition oder Spielfeldmitte als Fallback
    shooter_cur_pos = state.entity_positions.get(shooter)
    if step.start_pos:
        shot_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, shooter_cur_pos or state.ball_pos or (1280.0, 720.0))
    elif shooter_cur_pos:
        shot_pos = shooter_cur_pos
    elif state.mode_timeline and state.ball_pos:
        shot_pos = state.ball_pos
    else:
        shot_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos or (1280.0, 720.0))

    # Harter Strafraum-/Fünfer-Clamp vor dem Torwart (>= 8.0 m vor Torlinie, nie in den Keeper!)
    if hasattr(ctx.pitch, "screen_to_logical"):
        try:
            _slx_c, _sly_c = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
            _gx_c = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            _dir_c = 1.0 if _gx_c > 0 else -1.0
            if abs(_gx_c - _slx_c) < 8.0 and abs(_sly_c) <= 14.0:
                _slx_c = _gx_c - _dir_c * 8.0
                shot_pos = ctx.pitch.logical_to_screen(_slx_c, _sly_c)
        except Exception:
            pass

    direct_flank = getattr(state, "direct_flank_finish", None)
    is_direct_flank = bool(direct_flank and direct_flank.get("shooter") == shooter)

    rebound_direct = getattr(state, "rebound_direct_finish", None)
    is_rebound_direct = bool(rebound_direct and rebound_direct.get("shooter") == shooter)

    f_type = (step.finish_type or "powershot").lower()
    f_foot = getattr(step, "finish_foot", None) or "right"
    if is_direct_flank and direct_flank and direct_flank.get("finish_action"):
        f_action = direct_flank["finish_action"]
    elif f_type in ("lob", "lob_finish") or str(getattr(step, "step_type", "")).lower() == "lob_finish" or str(getattr(step, "finish_trajectory", "")).lower() == "lob":
        from pipeline.resolvers.open_play_primitives import resolve_lob_finish_action
        f_action = resolve_lob_finish_action(f_foot)
    elif f_type in ("tap_in", "tapin", "square_finish"):
        f_action = "pass_l" if f_foot in ("left", "l") else "pass_r"
    elif f_type == "volley":
        f_action = "volley_l" if f_foot in ("left", "l") else "volley_r"
    elif f_type in ("power", "powershot"):
        f_action = "powershot_l" if f_foot in ("left", "l") else "powershot_r"
    elif f_type == "chip":
        f_action = "chip_l" if f_foot in ("left", "l") else "chip_r"
    elif f_type in ("header", "flying_header"):
        f_action = "header"
    elif f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick"):
        f_action = "scissor_kick_l" if f_foot in ("left", "l") else "scissor_kick_r"
    else:
        f_action = "powershot_l" if f_foot in ("left", "l") else "powershot_r"

    if step.action_override:
        f_action = step.action_override

    is_scissor = (
        f_type in ("scissor", "scissor_kick", "overhead_kick", "bicycle_kick")
        or "scissor_kick" in str(f_action)
    )

    if direct_flank and direct_flank.get("shooter_view"):
        shooter_view = direct_flank["shooter_view"]
    elif is_scissor:
        shooter_view = rotate_cam_view("CAM_front", ctx.view_id_str)
    elif step.view_override and step.view_override not in ("auto", None, ""):
        shooter_view = step.view_override
    else:
        prev_shooter_view = state.entity_views.get(shooter, "CAM_back")
        lp = ctx.pitch.goal_targets.get("left_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
        rp = ctx.pitch.goal_targets.get("right_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
        goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else 1280.0
        target_str = step.finish_target or "goal_left_corner"
        is_goal = (step.outcome == "goal")
        bt_temp = resolve_ball_target(
            target_lower=target_str.lower(),
            is_away_goal=ctx.is_away_goal,
            goal_targets=ctx.pitch.goal_targets,
            is_goal=is_goal,
            gk_base_x=goal_mid_x,
        )
        if ctx.is_front:
            # In front_view zeigt ein Abschluss immer torwärts (Rücken zur Kamera):
            # Starke Y-Tiefen-Stauchung & oct_d-Lock würden seitliche Einläufer sonst auf CAM_side_* einfrieren.
            dx_goal = float(bt_temp["ball_tx"]) - float(shot_pos[0])
            if is_eight_way_active(ctx):
                if dx_goal < -110.0:
                    shooter_view = "CAM_back_left"
                elif dx_goal > 110.0:
                    shooter_view = "CAM_back_right"
                else:
                    shooter_view = "CAM_back"
            else:
                shooter_view = "CAM_back"
        else:
            target_shot_view = resolve_actor_view_from_vectors(
                shot_pos,
                (bt_temp["ball_tx"], bt_temp["ball_ty"]),
                camera_view=ctx.view_id_str,
                fallback_view=prev_shooter_view,
                use_eight_way=is_eight_way_active(ctx),
            )
            oct_d = get_octant_distance(prev_shooter_view, target_shot_view)
            shooter_view = target_shot_view if oct_d <= 1 else prev_shooter_view

    state.entity_views[shooter] = shooter_view

    # SSOT Contact-Timing & Contact-Anchor aus Action-Config laden
    contact_sec, contact_anc = load_action_contact_timing(
        ctx.project_root, shooter, f_action, shooter_view
    )
    is_dead_ball_fk = str(f_action or "").lower() in ("free_kick_r", "free_kick_l")
    if is_dead_ball_fk:
        from pipeline.playbook_helpers import get_action_timing
        contact_sec, _ = get_action_timing(str(f_action), contact_sec, 1.533)

    incoming_aerial = getattr(state, "incoming_aerial_contact", None)
    has_incoming_aerial = bool(
        (not is_direct_flank)
        and isinstance(incoming_aerial, dict)
        and float(incoming_aerial.get("landing_z", 0.0)) > 5.0
    )

    # Sofortiger Rebound-Tap-In ohne 400ms Ball-Klebezeit:
    # Ausholphase beginnt exakt bei (t_rebound - contact_sec), sodass Fußkontakt == t_rebound!
    rebound_info = getattr(state, "rebound_info", None)
    is_zero_stick_rebound = False
    if is_rebound_direct:
        t_reb_target = float(rebound_direct["t_rebound"])
        t_start = round(max(state.entity_end_times.get(shooter, 0.0), t_reb_target - contact_sec), 3)
        is_zero_stick_rebound = True
    elif has_incoming_aerial:
        from pipeline.resolvers.open_play_primitives import _trim_actor_tail_for_midair_contact
        t_inc_contact = float(incoming_aerial["t_contact"])
        t_start = _trim_actor_tail_for_midair_contact(state, shooter, t_inc_contact, contact_sec)
        t_start = round(max(0.0, min(t_start, t_inc_contact - contact_sec)), 3)
    elif getattr(state, "is_rebound_sequence", False) and rebound_info:
        # Nachschuss-Synchronisation (Pfosten-/TW-Abpraller -> tap_in / volley / power / finesse):
        # Zweite Abschluss-Action strikt auf t_rebound ausrichten, damit der Ball sichtbar
        # gedrückt wird und kein vorzeitiges raise_arms/Jubeln vor dem Kontakt entsteht.
        t_reb_target = float(rebound_info["t_rebound"])
        earliest_ok = max(float(rebound_info.get("t_kick_1", 0.0)), state.entity_end_times.get(shooter, 0.0))
        desired_start = round(t_reb_target - contact_sec, 3)
        if desired_start >= earliest_ok - 0.05:
            t_start = round(max(0.0, desired_start), 3)
            is_zero_stick_rebound = True
        else:
            # Läufer kommt knapp nach t_reb_target an -> sofort ab earliest_ok abschließen
            t_start = round(earliest_ok, 3)
            is_zero_stick_rebound = True

    # Standalone-Fallback: Falls Scissor Kick ohne vorherige Flanke aufgerufen wird
    if is_scissor and not is_direct_flank:
        dur_turn_180 = get_action_duration("fast_turn_180", 0.7)
        turn_view = state.entity_views.get(shooter, "CAM_back")
        state.schedule_actor_action(
            actor=shooter,
            action_id="fast_turn_180",
            t_start=t_start,
            dur=dur_turn_180,
            start_pos=shot_pos,
            target_pos=shot_pos,
            view=turn_view,
            loop=False,
        )
        t_start = round(t_start + dur_turn_180, 3)

    # Schuss-Start strikt nach laufenden Vor-Aktionen des Schützen ausrichten,
    # damit t_kick (Fußkontakt) niemals vor dem Beginn von powershot_r/f_action liegt.
    if not is_direct_flank and not is_zero_stick_rebound and not has_incoming_aerial:
        shooter_busy_until = float(state.entity_end_times.get(shooter, 0.0))
        if shooter_busy_until > t_start + 0.005:
            t_start = round(shooter_busy_until, 3)

    t_kick = round(t_start + contact_sec, 3)
    if has_incoming_aerial:
        t_kick = round(float(incoming_aerial["t_contact"]), 3)
    if is_zero_stick_rebound and rebound_info:
        t_kick = round(max(t_start + contact_sec, float(rebound_info["t_rebound"])), 3)

    # Schütze führt Schuss-Animation aus (Dauer aus Config, damit Landung vollständig ausgespielt wird)
    shot_act_dur = get_action_duration(f_action, round(contact_sec + 0.77, 3))
    _fk_runup = None
    if str(f_action or "").lower() in ("free_kick_r", "free_kick_l") and state.pending_deadball_runup:
        _fk_runup = state.pending_deadball_runup
        state.pending_deadball_runup = None
    state.schedule_actor_action(
        actor=shooter,
        action_id=f_action,
        t_start=t_start,
        dur=shot_act_dur,
        start_pos=_fk_runup["start_pos"] if _fk_runup else shot_pos,
        target_pos=_fk_runup["end_pos"] if _fk_runup else shot_pos,
        view=shooter_view,
        loop=False,
        routes=_fk_runup["build_routes"](shot_act_dur) if _fk_runup else None,
    )

    pre_scissor_view = None
    if is_scissor:
        pre_scissor_view = (
            direct_flank.get("pre_scissor_view")
            if (direct_flank and direct_flank.get("pre_scissor_view"))
            else rotate_cam_view("CAM_back", ctx.view_id_str)
        )
        # SSOT: Nach dem Scissor Kick schaut der Spieler wieder in der Ausgangscam (CAM_back)
        state.entity_views[shooter] = pre_scissor_view

    p_sc = get_player_scale(shot_pos[1], ctx.bg_ctx)
    from pipeline.playbook_helpers import get_action_contact_screen_offset
    anc_x, anc_y = get_action_contact_screen_offset(
        f_action, shooter_view, p_sc, ctx.project_root / "config" / "actions"
    )
    if "header" in str(f_action).lower():
        # Kopfbälle exakt an die reale Kopf-Koordinate (Stirn/Scheitel) des gecachten Sprites binden
        try:
            from PIL import Image as _PILImage
            import numpy as _np
            _act_cfg_p = ctx.project_root / "config" / "actions" / "shoots" / "header.json"
            _act_cfg = json.loads(_act_cfg_p.read_text(encoding="utf-8-sig")) if _act_cfg_p.is_file() else {}
            _cframe = int((_act_cfg.get("timing") or {}).get("contact_frame", 30))
            _s_anc = ((_act_cfg.get("anchors_by_view") or {}).get(shooter_view) or {}).get("start_anchor") or {}
            _sole_x = float(_s_anc.get("x", 515.2))
            _sole_y = float(_s_anc.get("y", 749.2))
            _cw = float(_s_anc.get("canvas_w", 1024.0))
            _ch = float(_s_anc.get("canvas_h", 1080.0))
            _club_atk = getattr(ctx.playbook, "attacking_team", None) or getattr(ctx.playbook, "home_team", "")
            _kit_atk = getattr(ctx.playbook, "home_kit", "home")
            _spr_dir = ctx.project_root / "assets" / "actions_stylized" / str(_club_atk) / str(_kit_atk) / str(shooter) / str(f_action) / str(shooter_view)
            _cand_f = _spr_dir / f"{_cframe:04d}.webp"
            if _cand_f.is_file():
                with _PILImage.open(_cand_f) as _him:
                    _ha = _np.array(_him.convert("RGBA"))[..., 3]
                _hys, _hxs = _np.where(_ha > 20)
                if len(_hys) > 0:
                    _y_top = int(_hys.min())
                    _head_xs = _hxs[_hys < _y_top + 18]
                    _hx_px = float(_np.mean(_head_xs)) if len(_head_xs) > 0 else float(_sole_x)
                    _hy_px = float(_y_top + 18)  # Stirn-Kontakt leicht unter Scheitel
                    _img_w, _img_h = _him.size
                    _sx_fac = float(_img_w) / _cw if _cw > 0 else 1.0
                    _sy_fac = float(_img_h) / _ch if _ch > 0 else 1.0
                    _eff_sc = float(p_sc)
                    if ctx.is_front and hasattr(ctx.pitch, "project_world_to_screen"):
                        # In 3D-Kameraprojektion entspricht scale_from_y der echten Darstellungsgröße
                        _eff_sc = max(0.50, min(1.05, float(p_sc) * 0.65 if float(p_sc) > 0.90 else float(p_sc)))
                    anc_x = (_hx_px / _sx_fac - _sole_x) * _eff_sc
                    anc_y = (_hy_px / _sy_fac - _sole_y) * _eff_sc
        except Exception:
            pass

    b_sc_shot = get_step_ball_scale(shot_pos[1], ctx)
    if is_direct_flank:
        # Ball kam bereits per Flanke exakt zum Treffpunkt!
        ball_sx, ball_sy = direct_flank["ball_contact_pos"]
        state.direct_flank_finish = None
        state.incoming_aerial_contact = None
    elif has_incoming_aerial:
        # Ball kam per Luft-Ablage / Kopfball / Abpraller exakt am erhöhten Volley-/Kopfball-Kontaktpunkt an!
        ball_sx = round(float(incoming_aerial["ball_xy"][0]), 1)
        ball_sy = round(float(incoming_aerial["ball_xy"][1]), 1)
        state.incoming_aerial_contact = None
    elif is_zero_stick_rebound:
        # Abpraller trifft exakt bei t_kick == t_rebound ein -> 0.0ms Klebezeit & C0-stetig!
        reb_pos_exact = (
            rebound_direct["ball_contact_pos"]
            if is_rebound_direct
            else (rebound_info["reb_target"] if rebound_info else (state.ball_pos or shot_pos))
        )
        ball_sx, ball_sy = round(float(reb_pos_exact[0]), 1), round(float(reb_pos_exact[1]), 1)
        state.rebound_direct_finish = None
    elif is_dead_ball_fk:
        # Dead-Ball Direct Free Kick: keep ball 100% motionless (`ball_still`, 0.0 px drift)
        # at `state.ball_pos` (fk_pos) from `t_start` until exact `t_kick = t_start + contact_sec`
        locked_fk = state.ball_pos if state.ball_pos is not None else (round(shot_pos[0] + anc_x, 2), round(shot_pos[1] + anc_y, 2))
        ball_sx = round(float(locked_fk[0]), 2)
        ball_sy = round(float(locked_fk[1]), 2)
        lock_dur = round(max(0.0, t_kick - t_start), 3)
        b_sc_fk = get_step_ball_scale(ball_sy, ctx)
        if lock_dur > 0.0:
            state.mode_timeline.append({
                "prop_mode_id": "ball_still",
                "t_start": round(t_start, 3),
                "t_end": round(t_kick, 3),
                "anim": {
                    "pos": [
                        {"t": 0.0, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
                        {"t": lock_dur, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
                    ],
                    "scale": [
                        {"t": 0.0, "s": b_sc_fk},
                        {"t": lock_dur, "s": b_sc_fk},
                    ],
                },
            })
    else:
        ball_sx = round(shot_pos[0] + anc_x, 1)
        ball_sy = round(shot_pos[1] + anc_y, 1)

        # Paket F1.6: Open-Play Rolling Shot Lead-In (kein statisches Parken während der Ausholphase!).
        # Der Ball rollt mit sanfter Ausroll-Kurve und Bodenrotation exakt so vor, dass er bei t_kick
        # am Treffpunkt (ball_sx, ball_sy) eintrifft.
        t_windup_ball_start = t_start
        if state.mode_timeline and float(state.mode_timeline[-1].get("t_end", t_start)) < t_start - 0.01:
            t_windup_ball_start = round(float(state.mode_timeline[-1]["t_end"]), 3)
        start_shot_pos = state.ball_pos if state.ball_pos is not None else shot_pos
        windup_dur = max(0.01, t_kick - t_windup_ball_start)
        windup_dx = ball_sx - float(start_shot_pos[0])
        windup_dy = ball_sy - float(start_shot_pos[1])
        windup_dist = math.hypot(windup_dx, windup_dy)

        # Falls ein Open-Play-Finish ohne vorherigen Carry/Pass direkt startet (0px Abstand),
        # sanften 40px-Vorlauf in Schussrichtung ansetzen (Standards nutzen separate Resolver!).
        if windup_dist < 12.0 and not state.mode_timeline and windup_dur >= 0.12:
            lead_dx = 0.0
            lead_dy = 40.0 if ctx.is_front else 0.0
            if not ctx.is_front:
                lead_dx = -40.0 if ctx.is_away_goal else 40.0
            start_shot_pos = (round(ball_sx + lead_dx, 2), round(ball_sy + lead_dy, 2))
            windup_dx = ball_sx - start_shot_pos[0]
            windup_dy = ball_sy - start_shot_pos[1]
            windup_dist = math.hypot(windup_dx, windup_dy)

        is_aerial_windup = (
            "header" in str(f_action).lower()
            or "scissor" in str(f_action).lower()
            or "volley" in str(f_action).lower()
        )
        if is_aerial_windup and (windup_dur >= 0.08 or getattr(state, "aerial_cross_start_t", None) is not None):
            raw_cross_t_start = float(getattr(state, "aerial_cross_start_t", None) if getattr(state, "aerial_cross_start_t", None) is not None else t_start)
            state.aerial_cross_start_t = None
            cross_dur = round(min(0.78, max(0.08, t_kick - raw_cross_t_start)), 4)
            cross_t_start = round(t_kick - cross_dur, 4)
            # Echte Flanken-/Pass-Flugbahn vom Außenflügel (Boden z=0.1m -> Apex ~2.85m -> Kopfball):
            _slx_w, _sly_w = (0.0, 0.0)
            _wing_lx, _wing_ly = (0.0, 0.0)
            _has_world = hasattr(ctx.pitch, "screen_to_logical") and hasattr(ctx.pitch, "logical_to_screen")
            _use_3d_proj = bool(ctx.is_front and hasattr(ctx.pitch, "project_world_to_screen"))
            if _has_world:
                try:
                    _slx_w, _sly_w = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
                    _dir_w = 1.0 if (not ctx.is_front and ctx.is_away_goal) else -1.0
                    _wing_lx = _slx_w - _dir_w * 4.2
                    _wing_ly = (-28.0 if ctx.is_front else -16.5) if _sly_w >= 0.0 else (28.0 if ctx.is_front else 16.5)
                    _cross_sx, _cross_sy = ctx.pitch.logical_to_screen(_wing_lx, _wing_ly)
                    if ctx.is_front:
                        _frame_w = float(getattr(ctx.pitch, "width", 2560) or 2560)
                        if 180.0 <= _cross_sx <= (_frame_w - 180.0):
                            _wing_ly = -33.5 if _wing_ly < 0.0 else 33.5
                            _cross_sx, _cross_sy = ctx.pitch.logical_to_screen(_wing_lx, _wing_ly)
                except Exception:
                    _has_world = False
            if not _has_world:
                _cross_sx = float(shot_pos[0]) - (220.0 if ctx.is_away_goal else -220.0)
                _cross_sy = float(shot_pos[1]) - 60.0
            if cross_t_start > raw_cross_t_start + 0.01:
                _b_sc_wing = round(get_step_ball_scale(_cross_sy, ctx), 4)
                _pre_pos = [
                    {"t": round(raw_cross_t_start, 4), "x": round(float(_cross_sx), 2), "y": round(float(_cross_sy), 2), "ground_y": round(float(_cross_sy), 2)},
                    {"t": cross_t_start, "x": round(float(_cross_sx), 2), "y": round(float(_cross_sy), 2), "ground_y": round(float(_cross_sy), 2)},
                ]
                _pre_sc = [{"t": round(raw_cross_t_start, 4), "s": _b_sc_wing}, {"t": cross_t_start, "s": _b_sc_wing}]
                _pre_rot = [{"t": round(raw_cross_t_start, 4), "r": 0.0}, {"t": cross_t_start, "r": 0.0}]
                state.add_ball_segment(raw_cross_t_start, cross_t_start, _pre_pos, _pre_sc, _pre_rot)
            n_roll = max(10, int(round(cross_dur * 30.0)))
            head_lift_px = max(45.0, float(shot_pos[1]) - float(ball_sy))
            z_start_m = 0.10
            z_apex_m = 2.85
            z_head_m = 1.85
            px_per_m = head_lift_px / z_head_m if z_head_m > 0 else 45.0
            rot_sign = -1.0 if (ball_sx - _cross_sx) < -3.0 else 1.0
            hold_pos = []
            hold_scale = []
            hold_rot = []
            for ri in range(n_roll + 1):
                u = ri / float(n_roll)
                tk = round(cross_t_start + cross_dur * u, 4)
                z_m = (1.0 - u) * z_start_m + u * z_head_m + 4.0 * u * (1.0 - u) * (z_apex_m - 0.5 * (z_start_m + z_head_m))
                if _use_3d_proj and _has_world:
                    lx_u = _wing_lx + (_slx_w - _wing_lx) * u
                    ly_u = _wing_ly + (_sly_w - _wing_ly) * u
                    gx_u, gy_u, _ = ctx.pitch.project_world_to_screen(lx_u, ly_u, 0.0)
                    ax_u, ay_u, _ = ctx.pitch.project_world_to_screen(lx_u, ly_u, z_m)
                    xk = round(float(ax_u) + (ball_sx - float(ax_u)) * (u ** 2), 2)
                    yk = round(float(ay_u) + (ball_sy - float(ay_u)) * (u ** 2), 2)
                    gy_k = round(float(gy_u) + (float(shot_pos[1]) - float(gy_u)) * (u ** 2), 2)
                else:
                    xk = round(_cross_sx + (ball_sx - _cross_sx) * u, 2)
                    gy_k = round(_cross_sy + (float(shot_pos[1]) - _cross_sy) * u, 2)
                    yk = round(gy_k - z_m * px_per_m, 2)
                sck = round(get_step_ball_scale(gy_k, ctx), 4)
                rk = round(rot_sign * 540.0 * u, 1)
                hold_pos.append({"t": tk, "x": xk, "y": yk, "ground_y": gy_k})
                hold_scale.append({"t": tk, "s": sck})
                hold_rot.append({"t": tk, "r": rk})
            hold_pos[-1] = {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": round(float(shot_pos[1]), 2)}
            hold_scale[-1] = {"t": t_kick, "s": b_sc_shot}
            state.add_ball_segment(cross_t_start, t_kick, hold_pos, hold_scale, hold_rot)
            hold_pos = []
        elif windup_dist >= 8.0 and windup_dur >= 0.08:
            n_roll = max(6, int(round(windup_dur * 30.0)))
            rot_sign = -1.0 if windup_dx < -3.0 else 1.0
            total_roll_rot = round(rot_sign * max(110.0, min(320.0, windup_dist * 4.2)), 1)
            hold_pos = []
            hold_scale = []
            hold_rot = []
            for ri in range(n_roll + 1):
                u = ri / float(n_roll)
                # Sanfte Ausroll-Kurve (Ease-Out): zügig aus dem Dribbling, sanft bremsend bis t_kick
                u_ease = 1.0 - math.pow(1.0 - u, 1.55)
                tk = round(t_windup_ball_start + windup_dur * u, 4)
                xk = round(float(start_shot_pos[0]) + windup_dx * u_ease, 2)
                yk = round(float(start_shot_pos[1]) + windup_dy * u_ease, 2)
                sck = round(get_step_ball_scale(yk, ctx), 4)
                rk = round(total_roll_rot * u_ease, 1)
                hold_pos.append({"t": tk, "x": xk, "y": yk, "ground_y": yk})
                hold_scale.append({"t": tk, "s": sck})
                hold_rot.append({"t": tk, "r": rk})
            hold_pos[0] = {"t": t_windup_ball_start, "x": round(float(start_shot_pos[0]), 2), "y": round(float(start_shot_pos[1]), 2), "ground_y": round(float(start_shot_pos[1]), 2)}
            hold_pos[-1] = {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy}
            hold_scale[-1] = {"t": t_kick, "s": b_sc_shot}
        else:
            hold_pos = [
                {"t": t_windup_ball_start, "x": start_shot_pos[0], "y": start_shot_pos[1], "ground_y": start_shot_pos[1]},
                {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": ball_sy},
            ]
            hold_scale = [{"t": t_windup_ball_start, "s": b_sc_shot}, {"t": t_kick, "s": b_sc_shot}]
            hold_rot = [{"t": t_windup_ball_start, "r": 0.0}, {"t": t_kick, "r": 0.0}]
        if hold_pos:
            state.add_ball_segment(t_windup_ball_start, t_kick, hold_pos, hold_scale, hold_rot)

    # Tor-Target auflösen
    target_str = step.finish_target or "goal_left_corner"
    if f_type == "chip":
        if "high" in target_str.lower():
            target_str = "goal_middle"
        elif "left" in target_str.lower() and "down" not in target_str.lower():
            target_str = "goal_left_down"
        elif "right" in target_str.lower() and "down" not in target_str.lower():
            target_str = "goal_right_down"
    canon_outcome = _normalize_shot_outcome(step.outcome)
    is_goal = (canon_outcome == "goal")
    is_miss_wide = (canon_outcome == "miss_wide")
    eff_gk_behavior = (
        "catch" if canon_outcome == "gk_catch"
        else ("block" if canon_outcome == "gk_block"
              else (getattr(step, "gk_behavior", None) or getattr(ctx.playbook, "gk_behavior", None) or "stay_on_line"))
    )

    lp = ctx.pitch.goal_targets.get("left_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
    rp = ctx.pitch.goal_targets.get("right_post_goalline", {}) if hasattr(ctx.pitch, "goal_targets") else {}
    goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else 1280.0

    bt = resolve_ball_target(
        target_lower=target_str.lower(),
        is_away_goal=ctx.is_away_goal,
        goal_targets=ctx.pitch.goal_targets,
        gk_behavior=eff_gk_behavior,
        is_goal=is_goal,
        fallback_tx=1280.0,
        fallback_ty=706.5,
        gk_base_x=goal_mid_x,
    )
    if is_miss_wide:
        # Send the ball visibly wide of the near post or over the crossbar (never into the net)
        if ctx.is_front:
            lp_x = float(lp.get("x", 1090.5))
            rp_x = float(rp.get("x", 1468.0))
            if "right" in target_str.lower():
                bt["ball_tx"] = round(rp_x + 85.0, 2)
                bt["ball_tx_low"] = bt["ball_tx"]
            else:
                bt["ball_tx"] = round(lp_x - 85.0, 2)
                bt["ball_tx_low"] = bt["ball_tx"]
            bt["ball_ty"] = round(float(bt["ball_ty"]) - 35.0, 2)
        else:
            # side_view: sail clearly over the crossbar and past the goal line
            bt["ball_ty"] = round(float(bt["ball_ty"]) - 75.0, 2)
            bt["ball_tx"] = round(float(bt["ball_tx"]) + (45.0 if ctx.is_away_goal else -45.0), 2)

    # Dynamische Flugzeit über Ball-Distanz zum Tor (+ optionaler shot_speed_factor aus xG/xGOT)
    dist_px = math.hypot(bt["ball_tx"] - ball_sx, bt["ball_ty"] - ball_sy)
    try:
        _raw_sf = float(getattr(ctx.playbook, "shot_speed_factor", 1.0) or 1.0)
    except (TypeError, ValueError):
        _raw_sf = 1.0
    _speed_factor = max(0.80, min(1.25, _raw_sf))
    _base_flight_dur = max(0.50, min(1.05, dist_px / 650.0))
    if abs(_speed_factor - 1.0) <= 1e-6:
        flight_dur = round(_base_flight_dur, 3)
    else:
        flight_dur = round(max(0.40, min(1.20, _base_flight_dur / _speed_factor)), 3)
    t_goal = t_kick + flight_dur

    is_aerial_finish = bool(
        is_direct_flank
        or "header" in str(f_action).lower()
        or "scissor" in str(f_action).lower()
    )
    eff_ball_sy_ground = shot_pos[1] if is_aerial_finish else ball_sy
    shot_ground_pos = (float(shot_pos[0]), float(shot_pos[1]))

    # SSOT Trajektorien-Parameter aus ball_and_shots.json laden
    try:
        cfg_root = Path(ctx.project_root) / "config"
        _b_cfg = json.loads((cfg_root / "engine" / "ball_and_shots.json").read_text(encoding="utf-8-sig"))
        _traj_map = _b_cfg.get("trajectories", {})
        _traj_cfg = _traj_map.get(f_type, _traj_map.get("power", {}))
    except Exception:
        _traj_cfg = {}

    eff_zenith_m = float(_traj_cfg.get("zenith_meters", 1.5))
    try:
        _gx_est = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
        _slx_est, _sly_est = ctx.pitch.screen_to_logical(float(shot_pos[0]), float(shot_pos[1]))
        _est_shot_dist_m = max(1.0, math.hypot(_gx_est - _slx_est, 0.0 - _sly_est))
    except Exception:
        _est_shot_dist_m = 14.0
    if not is_aerial_finish and f_type in ("tap_in", "tapin", "square_finish"):
        eff_zenith_m = min(eff_zenith_m, 0.30)
    if (
        not is_aerial_finish
        and not bt["is_high"]
        and f_type not in ("chip", "lob", "panenka", "dipper", "header")
    ):
        eff_zenith_m = min(eff_zenith_m, max(0.18, min(0.75, round(_est_shot_dist_m * 0.035, 3))))

    is_away_for_gk = bool(ctx.is_away_goal or getattr(ctx.pitch, "is_away", False))
    if not ctx.is_front:
        gk_view = "CAM_side_left" if is_away_for_gk else "CAM_side_right"
    else:
        gk_view = rotate_cam_view("CAM_front", ctx.view_id_str)

    if is_dead_ball_fk:
        # Direct free kick: elevate arc cleanly over jumping wall + apply curve_px/effet
        has_fk_wall = (getattr(step, "wall_count", None) != 0)
        if has_fk_wall:
            eff_zenith_m = max(eff_zenith_m, 3.05 if bool(getattr(step, "wall_jump", True)) else 2.85)
        else:
            eff_zenith_m = max(eff_zenith_m, 2.35)
        raw_curve_px = getattr(step, "curve_px", None)
        if raw_curve_px is not None:
            fk_lat_curve = round(float(raw_curve_px) * 0.04, 2)
        else:
            fk_lat_curve = 1.6 if str(f_action).lower() == "free_kick_r" else -1.6
    else:
        has_fk_wall = False
        fk_lat_curve = None

    shot_context = {
        "t_kick": t_kick,
        "flight_duration": flight_dur,
        "ball_tx": bt["ball_tx"],
        "ball_ty": bt["ball_ty"],
        "ball_tx_low": bt.get("ball_tx_low", bt["ball_tx"]),
        "ball_ty_low": bt.get("ball_ty_low", bt["ball_ty"]),
        "ball_sx": ball_sx,
        "ball_sy": ball_sy,
        "ball_sy_ground": eff_ball_sy_ground,
        "passer_pos": getattr(state, "last_passer_pos", None),
        "passer_actor": getattr(state, "last_passer_actor", None),
        "last_pass_info": getattr(state, "last_pass_info", None),
        "passer_setup": getattr(ctx.playbook, "passer_setup", None),
        "finish_type": getattr(step, "finish_type", None) or getattr(ctx.playbook, "finish_type", None) or f_type,
        "shot_modifier": getattr(step, "shot_modifier", None) or getattr(ctx.playbook, "shot_modifier", None),
        "target_side": bt["target_side"],
        "is_corner": bt["is_corner"],
        "is_high": bt["is_high"],
        "is_goal": is_goal,
        "is_away": ctx.is_away_goal,
        "gk_view": gk_view,
        "total_duration": t_goal + 4.0,
        "gk_behavior": eff_gk_behavior,
        "block_direction": "neben_tor" if is_miss_wide else (step.block_direction or "ins_feld"),
        "is_miss": is_miss_wide,
        **(
            {"rebound_anchor": (
                {"x": float(_rp_scr[0]), "y": float(_rp_scr[1])}
                for _rp_scr in [resolve_pos_to_screen(getattr(step, "rebound_target_pos", None) or getattr(step, "rebound_pos", None), ctx.pitch, (1280.0, 820.0))]
            ).__next__()}
            if (canon_outcome == "gk_block" and (getattr(step, "rebound_target_pos", None) or getattr(step, "rebound_pos", None)))
            else {}
        ),
        **(
            {"rebound_apex_px": float(getattr(step, "rebound_apex_px"))}
            if getattr(step, "rebound_apex_px", None) is not None
            else {}
        ),
        "zenith_meters": eff_zenith_m,
        "apex_p": 0.42 if (is_dead_ball_fk and has_fk_wall) else float(_traj_cfg.get("apex_p", 0.5)),
        "is_free_kick_over_wall": bool(is_dead_ball_fk and has_fk_wall),
        "spin_degrees": float(_traj_cfg.get("spin_degrees", 720.0)),
        "target": target_str,
        **({"lateral_offset_logical": fk_lat_curve} if fk_lat_curve is not None else {}),
    }

    # Paket J1: Lupfer / Spitzeln (`lob_finish` / trajectory="lob") -> steile Bogen-Parabel über den Keeper
    from pipeline.resolvers.open_play_primitives import apply_lob_shot_context_overrides, is_lob_finish_step
    if is_lob_finish_step(step, ctx.playbook):
        flight_dur = apply_lob_shot_context_overrides(shot_context, dist_px, t_kick)
        t_goal = t_kick + flight_dur
        shot_context["total_duration"] = t_goal + 4.0

    # Abgefälschter Schuss (Deflection)
    shot_mod = getattr(step, "shot_modifier", None) or getattr(ctx.playbook, "shot_modifier", None)
    is_deflected = (shot_mod == "deflected" or bool(getattr(step, "is_deflected", False)) or bool(getattr(ctx.playbook, "is_deflected", False)))
    t_deflect = None
    if is_deflected:
        is_goal = True
        initial_target = target_str
        if "right" in initial_target.lower():
            deflected_target = "goal_left_corner"
        elif "left" in initial_target.lower():
            deflected_target = "goal_right_corner"
        else:
            deflected_target = "goal_left_corner"
        
        bt_def = resolve_ball_target(
            target_lower=deflected_target.lower(),
            is_away_goal=ctx.is_away_goal,
            goal_targets=ctx.pitch.goal_targets,
            gk_behavior="block",
            is_goal=True,
            fallback_tx=1280.0,
            fallback_ty=706.5,
            gk_base_x=goal_mid_x,
        )
        
        # Der Schuss startet gezielt auf das ursprüngliche Ziel (z.B. rechte Torecke)
        init_tx = float(bt["ball_tx"])
        init_ty = float(bt["ball_ty"])
        init_ty_low = float(bt.get("ball_ty_low") or (init_ty + 114.0 if ctx.is_front else init_ty + 25.0))
        
        # Abfälschpunkt liegt bei 36% der Flugbahn exakt auf dem Vektor zum Initial-Ziel!
        p_def = 0.36
        deflect_x = round(shot_pos[0] + (init_tx - shot_pos[0]) * p_def, 1)
        deflect_ground_y = round(shot_pos[1] + (init_ty_low - shot_pos[1]) * p_def, 1)
        # Visuelle Ballhöhe beim Treffen der Grätsche (Knie-/Schienbeinhöhe ~20px über Rasen)
        deflect_y = round(deflect_ground_y - 20.0, 1)
        t_deflect = round(t_kick + 0.18, 3)

        # Defender block (body_block als realistischer Standard; slide_tackle explizit optional)
        # WICHTIG: Niemals jump_block oder wall_jump im offenen Spiel verwenden!
        deflect_style = (
            getattr(step, "deflect_style", None)
            or getattr(ctx.playbook, "deflect_style", None)
            or "body_block"
        )
        if not def_actor or def_actor == gk_actor:
            def_actor = resolve_actor_id(None, ctx.playbook, default_role="defender")
        if def_actor and def_actor != gk_actor:
            # Blickrichtung des Verteidigers: Er blickt dem Schützen/anfliegenden Ball entgegen
            vec_to_shooter_x = shot_pos[0] - deflect_x
            vec_to_shooter_y = shot_pos[1] - deflect_ground_y
            def_view = determine_step_view(
                step,
                vec_to_shooter_x,
                vec_to_shooter_y,
                ctx,
                current_view=None,
                default_front="CAM_front"
            )
            state.entity_views[def_actor] = def_view

            from pipeline.core.action_library import has_rendered_action_sprite

            def_cfg = load_player_config(def_actor, ctx.project_root)
            def_club = def_cfg.get("club_id") or getattr(ctx.playbook, "defending_team", None) or getattr(ctx.playbook, "away_team", "") or ""
            def_kit = def_cfg.get("kit_id") or getattr(ctx.playbook, "away_kit", "away") or "away"

            use_chest_block = (
                deflect_style in ("chest_block", "block_chest_turn", "wall_block")
                or (deflect_style == "auto" and bool(bt.get("is_high", False)))
            )

            if deflect_style == "slide_tackle":
                # Explizite Grätsche: contact_frame=18 (0.60s) exakt auf t_deflect synchronisiert!
                slide_contact_sec = 18.0 / 30.0
                t_block_start = round(max(0.0, t_deflect - slide_contact_sec), 3)
                t_block_dur = get_action_duration("slide_tackle", 1.80)
                block_action = "slide_tackle"
                start_block_x = deflect_x - 35.0 if bt["target_side"] == "right" else deflect_x + 35.0
                start_block_y = deflect_ground_y - 15.0 if ctx.is_front else deflect_ground_y
            elif use_chest_block:
                # Paket F1: Halbhoher/hoher Oberkörper-Abdrehblock (block_chest_turn_r / _l, contact_frame=12 -> 0.40s)
                # mit sicherem Fallback auf receive_r/l, falls Sprite noch nicht gerendert vorliegt.
                cand_chest_act = "block_chest_turn_r" if bt["target_side"] == "right" else "block_chest_turn_l"
                if has_rendered_action_sprite(ctx.project_root, def_club, def_kit, def_actor, cand_chest_act, view=def_view):
                    block_action = cand_chest_act
                    block_contact_sec = 12.0 / 30.0
                    t_block_start = round(max(0.0, t_deflect - block_contact_sec), 3)
                    t_block_dur = get_action_duration(block_action, 43.0 / 30.0)
                    deflect_y = round(deflect_ground_y - 46.0, 1)  # Brust-/Oberkörperhöhe
                else:
                    block_action = "receive_r" if bt["target_side"] == "right" else "receive_l"
                    block_contact_sec = 15.0 / 30.0
                    t_block_start = round(max(0.0, t_deflect - block_contact_sec), 3)
                    t_block_dur = get_action_duration(block_action, 1.00)
                start_block_x = deflect_x - 18.0 if bt["target_side"] == "right" else deflect_x + 18.0
                start_block_y = deflect_ground_y - 6.0 if ctx.is_front else deflect_ground_y
            else:
                # Standard "body_block": Natürliches tiefes Fuß-/Schienbein-Blockmanöver (receive_r / receive_l)
                # mit contact_frame=15 (0.50s) exakt auf t_deflect synchronisiert!
                block_action = "receive_r" if bt["target_side"] == "right" else "receive_l"
                block_contact_sec = 15.0 / 30.0
                t_block_start = round(max(0.0, t_deflect - block_contact_sec), 3)
                t_block_dur = get_action_duration(block_action, 1.00)
                start_block_x = deflect_x - 20.0 if bt["target_side"] == "right" else deflect_x + 20.0
                start_block_y = deflect_ground_y - 8.0 if ctx.is_front else deflect_ground_y

            state.entity_positions[def_actor] = (start_block_x, start_block_y)

            state.schedule_actor_action(
                actor=def_actor,
                action_id=block_action,
                t_start=t_block_start,
                dur=t_block_dur,
                start_pos=(start_block_x, start_block_y),
                target_pos=(deflect_x, deflect_ground_y),
                view=def_view,
                loop=False
            )
            state.entity_positions[def_actor] = (deflect_x, deflect_ground_y)

            # Nach dem unglücklichen Abfälschen: Verteidiger bleibt fassungslos stehen
            t_dis = round(t_block_start + t_block_dur, 3)
            dur_dis = round(max(1.0, (t_goal + 4.0) - t_dis), 3)
            state.schedule_actor_action(
                actor=def_actor,
                action_id="disappointed",
                t_start=t_dis,
                dur=dur_dis,
                start_pos=(deflect_x, deflect_ground_y),
                target_pos=(deflect_x, deflect_ground_y),
                view=def_view,
                loop=True
            )

        # Torwart reagiert erst NACH t_kick (Push-Off bei t_kick + 0.12s) auf die ursprüngliche Schussrichtung!
        gk_pb = ctx.playbook or OpenPlayPlaybook(playbook_type="open_play", cast={"striker": shooter, "gk": gk_actor})
        gk_shot_ctx = dict(shot_context)
        gk_shot_ctx["is_goal"] = False
        gk_shot_ctx["is_deflection_reaction"] = True
        gk_shot_ctx["min_pushoff_after_kick_sec"] = 0.12
        gk_shot_ctx["target"] = initial_target
        gk_shot_ctx["ball_tx"] = bt["ball_tx"]
        gk_shot_ctx["ball_ty"] = bt["ball_ty"]
        gk_entity, ball_impact = resolve_goalkeeper(gk_pb, gk_shot_ctx, ctx.pitch, ctx.bg_ctx)

        # Ball fliegt abgefälscht ins entgegengesetzte Eck (giftige, glatte 30fps-Parabel)
        deflect_flight_dur = 0.72
        t_goal = round(t_deflect + deflect_flight_dur, 3)
        b_sc_def = get_step_ball_scale(deflect_ground_y, ctx)
        target_tx = bt_def["ball_tx"]
        target_ty = bt_def["ball_ty"]
        target_ty_low = float(bt_def.get("ball_ty_low") or (target_ty + 114.0 if ctx.is_front else target_ty + 25.0))
        b_sc_goal = get_step_ball_scale(target_ty_low, ctx)

        # Segment 1: Schuss bis Verteidiger (Flug auf Kniehöhe zum Abprallpunkt)
        b_sc_shot = get_step_ball_scale(shot_pos[1], ctx)
        shot_keys_1 = [
            {"t": t_kick, "x": ball_sx, "y": ball_sy, "ground_y": shot_pos[1]},
            {"t": t_deflect, "x": deflect_x, "y": deflect_y, "ground_y": deflect_ground_y},
        ]
        state.add_ball_segment(t_kick, t_deflect, shot_keys_1, [{"t": t_kick, "s": b_sc_shot}, {"t": t_deflect, "s": b_sc_def}], [{"t": t_kick, "r": 0.0}, {"t": t_deflect, "r": 360.0}])

        # Segment 2: Abgefälschte Bogenlampe ins Gegeneck — 30fps-abgetastete glatte Parabel!
        # C0-stetig an t_deflect und t_goal, physikalisch stetiges ground_y & Tiefenskalierung,
        # giftige Bogenlampe (arc_lift = 105px, steigt über Keeper und senkt sich ins Eck).
        n_parabola_steps = max(16, int(round(deflect_flight_dur * 30.0)))
        arc_lift_px = 105.0 if ctx.is_front else 68.0
        shot_keys_2 = []
        scale_keys_2 = []
        rot_keys_2 = []
        for k_i in range(n_parabola_steps + 1):
            u = k_i / float(n_parabola_steps)
            tk = round(t_deflect + deflect_flight_dur * u, 4)
            xk = round(deflect_x + (target_tx - deflect_x) * u, 2)
            gyk = round(deflect_ground_y + (target_ty_low - deflect_ground_y) * u, 2)
            yk = round(deflect_y + (target_ty - deflect_y) * u - 4.0 * arc_lift_px * u * (1.0 - u), 2)
            sck = round(get_step_ball_scale(gyk, ctx), 4)
            rk = round(360.0 + 720.0 * u, 1)
            shot_keys_2.append({"t": tk, "x": xk, "y": yk, "ground_y": gyk})
            scale_keys_2.append({"t": tk, "s": sck})
            rot_keys_2.append({"t": tk, "r": rk})
        # Exakte Endpunkte garantieren C0-Stetigkeit ohne Rundungsdrift
        shot_keys_2[0] = {"t": t_deflect, "x": deflect_x, "y": deflect_y, "ground_y": deflect_ground_y}
        shot_keys_2[-1] = {"t": t_goal, "x": target_tx, "y": target_ty, "ground_y": target_ty_low}
        scale_keys_2[0] = {"t": t_deflect, "s": b_sc_def}
        scale_keys_2[-1] = {"t": t_goal, "s": b_sc_goal}
        state.add_ball_segment(t_deflect, t_goal, shot_keys_2, scale_keys_2, rot_keys_2)

        # Segment 3 & 4 (Paket F1.6): Realistische Schwerkraft-Fallphysik im Tornetz auf den Rasenboden (z = 0)
        # + kurzer gedämpfter 1. Boden-Aufprall + ruhiges Ausrollen innerhalb des Torraums (kein Schweben!).
        if ctx.is_front:
            goalline_y = float(lp.get("y", 706.5)) if isinstance(lp, dict) and "y" in lp else 706.5
            net_floor_y = round(max(target_ty_low, goalline_y - 3.5), 1)
        else:
            net_floor_y = round(float(target_ty_low), 1)

        drop_dur = 0.38
        bounce_dur = 0.16
        t_bounce_1 = round(t_goal + drop_dur, 3)
        t_settle = round(t_bounce_1 + bounce_dur, 3)  # t_goal + 0.54s (< 0.60s) -> z == 0!
        t_end_total = max(6.0, round(t_goal + 4.0, 3))
        z_in_net = 1900.0 if ctx.is_front else 2900.0
        b_sc_net = get_step_ball_scale(net_floor_y, ctx)

        drop_h = max(0.0, net_floor_y - target_ty)
        bounce_h = min(16.0, max(5.0, drop_h * 0.13)) if drop_h > 12.0 else 0.0
        net_drift_x = 10.0 if target_tx < goal_mid_x else -10.0

        # Segment 3: Schwerkraft-Fall (y ~ t^2) + gedämpfter 1. Boden-Aufprall bei 30fps
        n_drop_steps = max(10, int(round(drop_dur * 30.0)))
        n_bounce_steps = max(5, int(round(bounce_dur * 30.0)))
        shot_keys_3 = []
        scale_keys_3 = []
        rot_keys_3 = []
        for di in range(n_drop_steps + 1):
            u = di / float(n_drop_steps)
            tk = round(t_goal + drop_dur * u, 4)
            xk = round(target_tx + net_drift_x * 0.65 * (1.0 - (1.0 - u) ** 2), 2)
            # Gravitation: beschleunigter Fall bis auf den Rasen (net_floor_y)
            yk = round(target_ty + drop_h * (u ** 2), 2)
            gyk = round(target_ty_low + (net_floor_y - target_ty_low) * u, 2)
            sck = round(get_step_ball_scale(gyk, ctx), 4)
            rk = round(1080.0 + 140.0 * u, 1)
            shot_keys_3.append({"t": tk, "x": xk, "y": yk, "ground_y": gyk})
            scale_keys_3.append({"t": tk, "s": sck})
            rot_keys_3.append({"t": tk, "r": rk})

        x_at_b1 = shot_keys_3[-1]["x"]
        for bi in range(1, n_bounce_steps + 1):
            v = bi / float(n_bounce_steps)
            tk = round(t_bounce_1 + bounce_dur * v, 4)
            xk = round(x_at_b1 + net_drift_x * 0.35 * v, 2)
            yk = round(net_floor_y - 4.0 * bounce_h * v * (1.0 - v), 2)
            rk = round(1220.0 + 50.0 * v, 1)
            shot_keys_3.append({"t": tk, "x": xk, "y": yk, "ground_y": net_floor_y})
            scale_keys_3.append({"t": tk, "s": round(b_sc_net, 4)})
            rot_keys_3.append({"t": tk, "r": rk})

        # Exakte Endpunkte für C0-Stetigkeit und garantiert z == 0 (y == ground_y == net_floor_y) bei t_settle
        x_settle = round(target_tx + net_drift_x, 2)
        shot_keys_3[0] = {"t": t_goal, "x": target_tx, "y": target_ty, "ground_y": target_ty_low}
        shot_keys_3[-1] = {"t": t_settle, "x": x_settle, "y": net_floor_y, "ground_y": net_floor_y}
        scale_keys_3[0] = {"t": t_goal, "s": round(b_sc_goal, 4)}
        scale_keys_3[-1] = {"t": t_settle, "s": round(b_sc_net, 4)}
        state.add_ball_segment(
            t_goal,
            t_settle,
            shot_keys_3,
            scale_keys_3,
            rot_keys_3,
            z_index=z_in_net,
            prop_mode_id="ball_flight",
        )

        # Segment 4: Ruhiges Ausrollen & Liegenbleiben auf dem Rasen im Tor (z == 0)
        x_final = round(x_settle + (6.0 if net_drift_x > 0 else -6.0), 2)
        shot_keys_4 = [
            {"t": t_settle, "x": x_settle, "y": net_floor_y, "ground_y": net_floor_y},
            {"t": round(min(t_end_total, t_settle + 0.65), 3), "x": x_final, "y": net_floor_y, "ground_y": net_floor_y},
            {"t": t_end_total, "x": x_final, "y": net_floor_y, "ground_y": net_floor_y},
        ]
        state.add_ball_segment(
            t_settle,
            t_end_total,
            shot_keys_4,
            [{"t": t_settle, "s": b_sc_net}, {"t": t_end_total, "s": b_sc_net}],
            [{"t": t_settle, "r": 1270.0}, {"t": t_end_total, "r": 1300.0}],
            z_index=z_in_net,
            prop_mode_id="ball_still",
        )

        shot_context["t_kick"] = t_deflect
        shot_context["flight_duration"] = deflect_flight_dur
        shot_context["ball_tx"] = bt_def["ball_tx"]
        shot_context["ball_ty"] = bt_def["ball_ty"]
        shot_context["is_goal"] = True
        shot_context["target"] = deflected_target
        target_str = deflected_target

    # Torwart auflösen (falls nicht bereits durch Deflection aufgelöst oder durch Rebound übernommen)
    gk_pb = ctx.playbook or OpenPlayPlaybook(playbook_type="open_play", cast={"striker": shooter, "gk": gk_actor})
    if hasattr(gk_pb, "model_copy"):
        gk_pb = gk_pb.model_copy(update={
            "outcome": canon_outcome,
            "gk_behavior": eff_gk_behavior,
            "block_direction": "neben_tor" if is_miss_wide else (step.block_direction or "ins_feld"),
        })
    if hasattr(gk_pb, "cast") and gk_pb.cast:
        if hasattr(gk_pb.cast, "gk"):
            gk_pb.cast.gk = gk_actor
        elif isinstance(gk_pb.cast, dict):
            gk_pb.cast["gk"] = gk_actor

    if not is_deflected and getattr(state, "first_gk_entity", None):
        gk_entity = state.first_gk_entity
        ball_impact = {
            "ball_tx": bt["ball_tx"],
            "ball_ty": bt["ball_ty"],
            "t_goal": t_goal,
            "target_side": bt["target_side"],
            "is_goal": is_goal,
            "t_drop": t_goal + 0.35,
        }
    elif not is_deflected:
        gk_entity, ball_impact = resolve_goalkeeper(gk_pb, shot_context, ctx.pitch, ctx.bg_ctx)
        # In side_view bei echtem Torabschluss: Perspektiv-gestauchte gk_block_short_*
        # auf echten Hechtsprung (gk_jump_*) umstellen und Dive-Start auf <= t_kick synchronisieren.
        if gk_entity and not ctx.is_front and is_goal:
            gk_acts = gk_entity.get("actions") or []
            t_cur_gk = 0.0
            for _ga in gk_acts:
                _ga_id = str(_ga.get("action_id", ""))
                if _ga_id in ("gk_block_short_l", "gk_block_short_r"):
                    _ga["action_id"] = "gk_jump_l" if _ga_id.endswith("_l") else "gk_jump_r"
                    _ga["duration_sec"] = round(min(float(_ga.get("duration_sec", 1.4)), max(0.55, flight_dur + 0.15)), 3)
                    if t_cur_gk > t_kick + 0.02:
                        # Vorausgehendes gk_idle kuerzen, damit Dive spaetestens bei t_kick startet
                        _excess = t_cur_gk - t_kick
                        for _prev_ga in reversed(gk_acts[:gk_acts.index(_ga)]):
                            if _prev_ga.get("action_id") == "gk_idle" and float(_prev_ga.get("duration_sec", 0.0)) > 0.15:
                                _take = min(_excess, float(_prev_ga["duration_sec"]) - 0.10)
                                _prev_ga["duration_sec"] = round(float(_prev_ga["duration_sec"]) - _take, 3)
                                _excess -= _take
                                if _excess <= 1e-3:
                                    break
                    break
                t_cur_gk += float(_ga.get("duration_sec", 0.0))
        # SSOT GK Catch/Block Timing Alignment on dead-ball direct free kicks:
        # Ensure GK dive NEVER starts before t_kick + reaction_time while keeping peak contact_frame
        # synchronized to t_save (t_goal) within ±0.05s by trimming excess pre-jump crouch frames.
        if gk_entity and is_dead_ball_fk and canon_outcome in ("gk_catch", "gk_block"):
            _gk_acts = gk_entity.get("actions") or []
            _t_cur = 0.0
            for _di, _da in enumerate(_gk_acts):
                _da_id = str(_da.get("action_id") or "")
                if any(_da_id.startswith(p) for p in ("gk_jump_catch_", "gk_jump_", "gk_block_")):
                    _c_frame = 34
                    _fps_gk = 30.0
                    try:
                        from pipeline.core.common import resolve_action_path
                        _gfile = resolve_action_path(ctx.project_root / "config" / "actions", _da_id)
                        if _gfile.exists():
                            _gcfg = json.loads(_gfile.read_text(encoding="utf-8-sig"))
                            _gt = _gcfg.get("timing") or {}
                            _c_frame = int(_gt.get("contact_frame", 34) or 34)
                            _fps_gk = float(_gt.get("fps", 30.0) or 30.0)
                    except Exception:
                        pass
                    _old_sf = int(_da.get("start_frame") or 1)
                    _contact_rel_sec = max(0.20, (_c_frame - _old_sf) / max(1.0, _fps_gk))
                    _min_dive_start = round(t_kick + 0.08, 3)
                    _desired_dive_start = round(t_goal - _contact_rel_sec, 3)
                    # If natural dive start precedes t_kick + reaction, trim pre-jump windup frames
                    # (up to frame 16, before takeoff) so dive starts >= t_kick + 0.08 AND peaks at t_goal!
                    if _desired_dive_start < _min_dive_start:
                        _trim_sec = min(0.50, _min_dive_start - _desired_dive_start)
                        _trim_frames = int(round(_trim_sec * _fps_gk))
                        _new_sf = min(max(1, _c_frame - 8), _old_sf + _trim_frames)
                        _actual_trim = round((_new_sf - _old_sf) / max(1.0, _fps_gk), 3)
                        if _actual_trim > 0.005:
                            _da["start_frame"] = _new_sf
                            _da["duration_sec"] = round(max(0.40, float(_da.get("duration_sec", 1.5)) - _actual_trim), 3)
                            _rts = _da.get("routes") or []
                            if _rts:
                                _shifted = []
                                for _r in _rts:
                                    _nt = round(max(0.0, float(_r.get("t", 0.0)) - _actual_trim), 3)
                                    if not _shifted or _nt > _shifted[-1]["t"] + 1e-4:
                                        _shifted.append({"t": _nt, "x": _r.get("x", 0.0), "y": _r.get("y", 0.0)})
                                if _shifted and _shifted[0]["t"] > 0.0:
                                    _shifted.insert(0, {"t": 0.0, "x": 0.0, "y": 0.0})
                                _da["routes"] = _shifted
                            _contact_rel_sec = round((_c_frame - _new_sf) / max(1.0, _fps_gk), 3)
                            _desired_dive_start = round(t_goal - _contact_rel_sec, 3)
                    _delta_start = round(_desired_dive_start - _t_cur, 3)
                    if _delta_start > 0.03:
                        # Delay dive start cleanly by extending/inserting gk_idle before dive
                        if _di > 0 and str(_gk_acts[_di - 1].get("action_id") or "") == "gk_idle":
                            _prev_d = round(float(_gk_acts[_di - 1].get("duration_sec", 0.0)) + _delta_start, 3)
                            _gk_acts[_di - 1]["duration_sec"] = _prev_d
                            _gk_acts[_di - 1]["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _prev_d, "x": 0.0, "y": 0.0}]
                        else:
                            _gk_acts.insert(0, {
                                "action_id": "gk_idle",
                                "duration_sec": _delta_start,
                                "start_frame": 0,
                                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _delta_start, "x": 0.0, "y": 0.0}],
                            })
                    elif _delta_start < -0.03 and _di > 0:
                        # Shorten preceding gk_idle so dive peak hits t_goal on time
                        _need_cut = abs(_delta_start)
                        for _pi in range(_di - 1, -1, -1):
                            if str(_gk_acts[_pi].get("action_id") or "") == "gk_idle":
                                _pd = float(_gk_acts[_pi].get("duration_sec", 0.0))
                                _take = min(_need_cut, max(0.0, _pd - 0.04))
                                if _take > 0.005:
                                    _nd = round(_pd - _take, 3)
                                    _gk_acts[_pi]["duration_sec"] = _nd
                                    _gk_acts[_pi]["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _nd, "x": 0.0, "y": 0.0}]
                                    _need_cut -= _take
                                if _need_cut <= 0.01:
                                    break
                    break
                _t_cur += float(_da.get("duration_sec", 0.0) or 0.0)
    if gk_entity:
        gk_cfg = load_player_config(gk_actor, ctx.project_root)
        if "club_id" not in gk_entity or not gk_entity["club_id"]:
            gk_entity["club_id"] = gk_cfg.get("club_id") or getattr(ctx.playbook, "away_team", "vfb_stuttgart")
        if "kit_id" not in gk_entity or not gk_entity["kit_id"]:
            gk_entity["kit_id"] = gk_cfg.get("kit_id") or getattr(ctx.playbook, "away_kit", "gk_away")

    if is_deflected:
        ball_props = [{
            "prop_entity_id": "ball",
            "prop_id": "ball_standard",
            "prop_mode_id": "ball_flight",
            "src": "assets/props/ball/ball_standard.png",
            "z_index": Z_BALL if ctx.is_front else 3150.0,
            "use_projection_scale": True,
            "scale_factor": 1.0,
            "mode_timeline": list(state.mode_timeline)
        }]
    else:
        # Ballphysik (Flug, Netz-Wobble oder Doppel-Bounce an die Bande)
        ball_props = resolve_shot_physics(
            playbook=gk_pb,
            shot_context=shot_context,
            ball_impact=ball_impact,
            bg_ctx=ctx.bg_ctx,
            pitch=ctx.pitch,
            fps=ctx.fps
        )

    state.current_time = round(t_goal + 3.0, 3)
    return {
        "gk_entity": gk_entity,
        "ball_props": ball_props,
        "shot_modifier": "deflected" if is_deflected else getattr(step, "shot_modifier", None),
        "is_deflected": is_deflected,
        "t_deflect": t_deflect if is_deflected else None,
        "is_rebound": bool(getattr(state, "is_rebound_sequence", False)),
        "t_kick": t_kick,
        "t_goal": t_goal,
        "t_finish_end": round(t_start + shot_act_dur, 3),
        "is_goal": is_goal,
        "outcome": canon_outcome,
        "shooter": shooter,
        "target": target_str,
        "ball_sx": ball_sx,
        "ball_sy": ball_sy,
        "shot_ground_x": shot_ground_pos[0],
        "shot_ground_y": shot_ground_pos[1],
        "ball_tx": bt["ball_tx"],
        "ball_ty": bt["ball_ty"],
        "target_side": bt["target_side"],
        "is_high": bt["is_high"],
        "is_scissor": is_scissor,
        "pre_scissor_view": pre_scissor_view
    }


# ── 6. TURN STEP ──────────────────────────────────────────────────────────────

def resolve_turn_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Explizite Körperdrehung (turn_to_run_l, turn_to_run_r, fast_turn_180).
    Ermöglicht dem Regisseur die exakte Choreographie für jeden Akteur.
    Führt bei Ballbesitz den Ball dynamisch entlang der SSOT-Anchors (start -> turn -> exit).
    """
    actor = resolve_actor_id(step.actor or state.ball_carrier, ctx.playbook, default_role="striker")
    default_start = state.entity_positions.get(actor, state.ball_pos)
    turn_pos = resolve_pos_to_screen(step.start_pos or step.target_pos, ctx.pitch, default_start)

    # Prüfen, ob Akteur den Ball führt
    b_dist = math.hypot(turn_pos[0] - state.ball_pos[0], turn_pos[1] - state.ball_pos[1]) if state.ball_pos else 999.0
    has_ball = (state.ball_carrier == actor) or (b_dist < 60.0)

    if has_ball:
        t_start = state.current_time
    else:
        # Off-ball Player: startet sofort, sobald die eigene Voraktion abgeschlossen ist!
        t_start = state.entity_end_times.get(actor, state.current_time)

    # Die Drehung (Spin) wird STRIKT in der vorherigen Perspektive (from_view) ausgeführt!
    from_view = state.entity_views.get(actor, "CAM_back")

    # Ermitteln welche Turn-Action gewünscht ist
    turn_action_req = step.action_override or "turn_to_run_r"

    # Ziel-Perspektive NACH der Drehung (exklusiv für Folge-Aktionen):
    target_view_req = getattr(step, "target_view", None) or getattr(step, "view_override", None)
    if target_view_req and target_view_req not in ("auto", None, ""):
        to_view = target_view_req
    else:
        # Berechne die Zielperspektive basierend auf 8-Kamera-Oktanten und Drehrichtung:
        to_view = compute_relative_turn_view(from_view, turn_action_req)

    target_dx = 50.0 if "right" in to_view.lower() else (-50.0 if "left" in to_view.lower() else 0.0)

    actual_action, turn_view, s_frame, e_frame, turn_dur = resolve_turn_transition(
        project_root=ctx.project_root,
        actor=actor,
        from_view=from_view,
        to_view=to_view,
        dx=target_dx,
        dy=0.0,
        fps=ctx.fps,
        forced_action=turn_action_req
    )

    if step.duration:
        turn_dur = float(step.duration)

    # Actor plant die Drehung ein
    state.schedule_actor_action(
        actor=actor,
        action_id=actual_action,
        t_start=t_start,
        dur=turn_dur,
        start_pos=turn_pos,
        target_pos=turn_pos,
        view=turn_view,
        loop=False,
        start_frame=s_frame,
    )

    # Neue Blickrichtung nach der Drehung setzen: Exklusiv aus to_view
    post_view = to_view

    if has_ball:
        p_sc = get_player_scale(turn_pos[1], ctx.bg_ctx)
        next_kick_pos = _predict_next_step_ball_target(actor, turn_pos, post_view, next_step, state, ctx)
        turn_pos_keys, turn_scale_keys, turn_rot_keys, end_turn_pos = generate_turn_ball_keys(
            project_root=ctx.project_root,
            action_id=actual_action,
            view_id=turn_view,
            pivot_pos=turn_pos,
            p_sc=p_sc,
            ctx=ctx,
            t_start=t_start,
            turn_dur=turn_dur,
            s_frame=s_frame,
            e_frame=e_frame,
            start_ball_pos=state.ball_pos,
            exit_ball_pos=next_kick_pos,
        )
        state.add_ball_segment(t_start, round(t_start + turn_dur, 3), turn_pos_keys, turn_scale_keys, turn_rot_keys)
        state.ball_pos = end_turn_pos
        state.ball_carrier = actor

    state.entity_views[actor] = post_view
    state.entity_positions[actor] = turn_pos
    if has_ball:
        state.current_time = round(t_start + turn_dur, 3)


# ── 7. RUN STEP ───────────────────────────────────────────────────────────────

def resolve_run_step(step: PlayStep, state: PlayState, ctx: StepContext, next_step: Optional[PlayStep] = None):
    """Expliziter Laufweg / Freilauf eines beliebigen Akteurs (mit oder ohne Ball).
    Ermöglicht dem Regisseur volle Kontrolle über Passempfänger, Stürmer, Flügelspieler und Abwehrspieler.
    """
    actor = resolve_actor_id(step.actor, ctx.playbook, default_role="striker")

    if actor in state.entity_positions:
        default_start = state.entity_positions[actor]
    else:
        default_start = (1280.0, 720.0)

    start_pos = resolve_pos_to_screen(step.start_pos, ctx.pitch, default_start)
    target_pos = resolve_pos_to_screen(step.target_pos, ctx.pitch, (start_pos[0] + 120.0, start_pos[1]))

    dx = round(target_pos[0] - start_pos[0], 2)
    dy = round(target_pos[1] - start_pos[1], 2)
    dist_px = math.hypot(dx, dy)

    # Ballführung prüfen
    b_dist = math.hypot(start_pos[0] - state.ball_pos[0], start_pos[1] - state.ball_pos[1]) if state.ball_pos else 999.0
    has_ball = (state.ball_carrier == actor) and (b_dist < 180.0)

    # Rebound-Einlauf-Synchronisation:
    # Wenn dieser `run`-Step direkt vor einem Rebound-Tap-In steht, startet der Abstauber
    # unmittelbar nach dem Urschuss (t_kick_1) und erreicht target_pos exakt bei (t_rebound - contact_sec),
    # sodass der Fußkontakt des Tap-Ins ohne 400ms Pause exakt bei t_rebound eintrifft!
    rebound_info = getattr(state, "rebound_info", None)
    is_rebound_run_in = (
        bool(getattr(state, "is_rebound_sequence", False))
        and rebound_info is not None
        and (not has_ball)
        and next_step is not None
        and getattr(next_step, "step_type", None) == "finish"
    )
    if is_rebound_run_in:
        t_kick_1 = float(rebound_info["t_kick_1"])
        t_rebound = float(rebound_info["t_rebound"])
        reb_target = rebound_info["reb_target"]
        nf_type = str(getattr(next_step, "finish_type", None) or "tap_in").lower()
        nf_foot = getattr(next_step, "finish_foot", None) or "right"
        if getattr(next_step, "action_override", None):
            nf_action = next_step.action_override
        elif nf_type in ("tap_in", "tapin", "square_finish"):
            nf_action = "pass_l" if nf_foot in ("left", "l") else "pass_r"
        else:
            nf_action = "powershot_l" if nf_foot in ("left", "l") else "powershot_r"
        run_view_est = resolve_actor_view_from_vectors(
            start_pos, target_pos, camera_view=ctx.view_id_str,
            fallback_view="CAM_back", use_eight_way=is_eight_way_active(ctx),
        )
        tapin_contact_sec, _ = load_action_contact_timing(ctx.project_root, actor, nf_action, run_view_est)
        t_finish_start = round(max(t_kick_1 + 0.15, t_rebound - tapin_contact_sec), 3)
        raw_speed = float(step.speed or 6.5)
        speed_px = (raw_speed * 28.0) if raw_speed <= 20.0 else raw_speed
        ideal_run_dur = max(0.38, dist_px / max(30.0, speed_px))
        t_run_start = round(max(0.0, min(t_kick_1 + 0.05, t_finish_start - ideal_run_dur)), 3)
        dur = round(max(0.25, t_finish_start - t_run_start), 3)
        t_start = t_run_start
    if not is_rebound_run_in:
        raw_speed = float(step.speed or 5.5)
        if step.duration:
            dur = float(step.duration)
        else:
            speed_px = (raw_speed * 28.0) if raw_speed <= 20.0 else raw_speed
            dur = round(max(0.35, dist_px / max(10.0, speed_px)), 3)

        if has_ball:
            t_start = state.current_time
        elif state.mode_timeline and float(state.mode_timeline[-1].get("t_end", 0.0)) > 0.05:
            # Empfänger-Einlauf vorziehen: bereits während des Zuspiels / der Ablage anlaufen,
            # statt reglos im idle zu warten bis der Ball bereits da ist.
            t_layoff_arrive = float(state.mode_timeline[-1]["t_end"])
            earliest_actor_t = float(state.entity_end_times.get(actor, 0.0))
            if earliest_actor_t < t_layoff_arrive:
                t_start = round(max(earliest_actor_t, t_layoff_arrive - dur - 0.15), 3)
            else:
                t_start = earliest_actor_t
        else:
            t_start = state.entity_end_times.get(actor, state.current_time)

    if step.action_override:
        action_id = step.action_override
    elif dist_px < 5.0:
        action_id = "idle"
    elif not has_ball and not is_rebound_run_in and (raw_speed < 1.35 or dist_px < 40.0) and raw_speed <= 4.5:
        # Paket F1.5 Anti-Treadmill: Minimale Wegstrecke (< 40px) oder Schrittgeschwindigkeit (< 1.35 m/s)
        # bleibt sauber auf idle, statt auf der Stelle zu joggen.
        action_id = "idle"
    else:
        action_id = "fast_run"
        # Paket F1.5: Moderater Off-Ball Support-Lauf (1.35..4.5 m/s & >= 40px) nutzt 'jog' statt 'fast_run',
        # sofern der Sprite gerendert vorliegt; sonst automatischer Fallback auf 'fast_run'.
        if not has_ball and not is_rebound_run_in and 1.35 <= raw_speed <= 4.5 and dist_px >= 40.0:
            from pipeline.core.action_library import has_rendered_action_sprite
            act_cfg = load_player_config(actor, ctx.project_root)
            act_club = act_cfg.get("club_id") or getattr(ctx.playbook, "home_team", "") or ""
            act_kit = act_cfg.get("kit_id") or getattr(ctx.playbook, "home_kit", "home") or "home"
            if has_rendered_action_sprite(ctx.project_root, act_club, act_kit, actor, "jog"):
                action_id = "jog"

    # Blickrichtung: Striktes Regisseur-Override, falls gewählt!
    prev_view = state.entity_views.get(actor, "CAM_back")
    target_run_view = resolve_actor_view_from_vectors(
        start_pos,
        target_pos,
        camera_view=ctx.view_id_str,
        fallback_view=prev_view,
        use_eight_way=is_eight_way_active(ctx),
    )
    if step.view_override and step.view_override not in ("auto", None, ""):
        target_run_view = step.view_override

    # Drehungs-Logik: 1 Oktant (±45°) nahtloser Wechsel in HUB_RUN, >= 2 Oktanten (>= 90°) regulärer Turn
    turn_setting = getattr(step, "turn_transition", "none")
    needs_run_turn, forced_run_turn = should_execute_turn_transition(
        from_view=prev_view,
        to_view=target_run_view,
        turn_setting=turn_setting,
    )

    run_t_start = t_start
    if needs_run_turn and dist_px > 15.0:
        t_act, t_view, s_f, e_f, t_dur = resolve_turn_transition(
            project_root=ctx.project_root,
            actor=actor,
            from_view=prev_view,
            to_view=target_run_view,
            dx=dx,
            dy=dy,
            fps=ctx.fps,
            forced_action=forced_run_turn,
        )
        state.schedule_actor_action(
            actor=actor,
            action_id=t_act,
            t_start=t_start,
            dur=t_dur,
            start_pos=start_pos,
            target_pos=start_pos,
            view=t_view,
            loop=False,
            start_frame=s_f,
        )
        run_t_start = round(t_start + t_dur, 3)
        run_view = compute_relative_turn_view(prev_view, t_act)
    else:
        if turn_setting in (False, "none", "False", "false") and (not step.view_override or step.view_override in ("auto", "")):
            oct_d = get_octant_distance(prev_view, target_run_view)
            run_view = target_run_view if oct_d <= 1 else prev_view
        else:
            run_view = target_run_view

    state.schedule_actor_action(
        actor=actor,
        action_id=action_id,
        t_start=run_t_start,
        dur=dur,
        start_pos=start_pos,
        target_pos=target_pos,
        view=run_view,
        loop=(action_id != "idle")
    )

    if is_rebound_run_in:
        t_arr_finish = round(run_t_start + dur, 3)
        state.current_time = t_arr_finish
        state.rebound_direct_finish = {
            "shooter": actor,
            "t_rebound": float(rebound_info["t_rebound"]),
            "t_finish_start": t_arr_finish,
            "ball_contact_pos": rebound_info["reb_target"],
            "contact_sec": tapin_contact_sec,
        }

    if has_ball and dist_px > 5.0 and action_id != "idle":
        next_ball_target = _predict_next_step_ball_target(actor, target_pos, run_view, next_step, state, ctx)
        init_ball_for_run = state.ball_pos if (state.mode_timeline and state.ball_carrier == actor) else None
        ball_pos_keys, ball_scale_keys, ball_rot_keys, end_dribble_pos = compute_dribble_ball_keys(
            start_pos=start_pos,
            dx_move=dx,
            dy_move=dy,
            t_start=t_start,
            dur=dur,
            run_view=run_view,
            ctx=ctx,
            start_ball_pos=init_ball_for_run,
            target_end_ball_pos=next_ball_target,
        )
        state.add_ball_segment(t_start, round(t_start + dur, 3), ball_pos_keys, ball_scale_keys, ball_rot_keys)
        state.ball_pos = end_dribble_pos
        state.ball_carrier = actor

    if has_ball:
        state.current_time = round(t_start + dur, 3)
    state.entity_positions[actor] = target_pos
    state.entity_views[actor] = run_view


# ── 8. IDLE STEP ──────────────────────────────────────────────────────────────

def resolve_idle_step(step: PlayStep, state: PlayState, ctx: StepContext):
    """Explizites Innehalten / Positionieren eines Akteurs."""
    actor = resolve_actor_id(step.actor, ctx.playbook, default_role="striker")
    has_ball = (state.ball_carrier == actor)

    if has_ball:
        t_start = state.current_time
    else:
        t_start = state.entity_end_times.get(actor, state.current_time)

    dur = float(step.duration or 1.0)

    default_start = state.entity_positions.get(actor, state.ball_pos)
    pos = resolve_pos_to_screen(step.start_pos or step.target_pos, ctx.pitch, default_start)

    view = step.view_override if (step.view_override and step.view_override not in ("auto", None, "")) else state.entity_views.get(actor, "CAM_back")

    state.schedule_actor_action(
        actor=actor,
        action_id=step.action_override or "idle",
        t_start=t_start,
        dur=dur,
        start_pos=pos,
        target_pos=pos,
        view=view,
        loop=True
    )

    if has_ball:
        state.current_time = round(t_start + dur, 3)
    state.entity_positions[actor] = pos
    state.entity_views[actor] = view


# ── ZENTRALER MULTI-TRACK & CHAIN-ORCHESTRATOR ────────────────────────────────

def calculate_receiver_reception_point(rec_track: Any, pitch: Pitch, preferred_idx: Optional[int] = None) -> Tuple[float, float]:
    """Universelle Ballbesitz-Lebenszyklus-Regel:
    Ermittelt den deterministischen Ballannahme-Wegpunkt eines Empfängers vor der ersten Aktion mit Ball.
    """
    def get_v(o, k, d=None):
        if hasattr(o, k):
            v = getattr(o, k)
            return v if v is not None else d
        elif isinstance(o, dict):
            return o.get(k, d)
        return d

    spawn = resolve_pos_to_screen(get_v(rec_track, "spawn_pos"), pitch, (1200.0, 950.0))
    actions = get_v(rec_track, "actions", [])
    if preferred_idx is not None and 0 <= preferred_idx < len(actions):
        t_pos = get_v(actions[preferred_idx], "target_pos")
        if t_pos:
            return resolve_pos_to_screen(t_pos, pitch, spawn)

    with_ball_types = {"carry", "skill", "finish", "pass"}
    cur_start_pos = spawn
    cur_start_idx = 0
    in_off_ball = (not actions or get_v(actions[0], "action_type") not in with_ball_types)

    windows = []
    for i, a in enumerate(actions):
        a_type = get_v(a, "action_type")
        if in_off_ball:
            if a_type in with_ball_types:
                last_run_pos = None
                for j in range(cur_start_idx, i):
                    if get_v(actions[j], "action_type") == "run" and get_v(actions[j], "target_pos"):
                        last_run_pos = resolve_pos_to_screen(get_v(actions[j], "target_pos"), pitch, cur_start_pos)
                windows.append(last_run_pos if last_run_pos else cur_start_pos)
                in_off_ball = False
        else:
            if a_type == "pass":
                in_off_ball = True
                cur_start_idx = i + 1
                pos_before = cur_start_pos
                for k in range(i):
                    if get_v(actions[k], "action_type") != "pass" and get_v(actions[k], "target_pos"):
                        pos_before = resolve_pos_to_screen(get_v(actions[k], "target_pos"), pitch, cur_start_pos)
                cur_start_pos = pos_before

    if in_off_ball:
        last_run_pos = None
        for j in range(cur_start_idx, len(actions)):
            if get_v(actions[j], "action_type") == "run" and get_v(actions[j], "target_pos"):
                last_run_pos = resolve_pos_to_screen(get_v(actions[j], "target_pos"), pitch, cur_start_pos)
        windows.append(last_run_pos if last_run_pos else cur_start_pos)

    return windows[0] if windows else spawn


def convert_player_tracks_to_steps(tracks: Dict[str, Any], pitch: Pitch) -> List[PlayStep]:
    """Konvertiert isolierte Multi-Player Tracks chronologisch entlang der Ballbesitz-Kette (Possession Chain)."""
    steps: List[PlayStep] = []
    if not tracks:
        return steps

    def get_val(obj, key, default=None):
        if hasattr(obj, key):
            val = getattr(obj, key)
            return val if val is not None else default
        elif isinstance(obj, dict):
            val = obj.get(key)
            return val if val is not None else default
        return default

    def camera_fields(action):
        return {
            "camera_focus": get_val(action, "camera_focus", "auto"),
            "camera_zoom": get_val(action, "camera_zoom"),
        }

    track_keys = list(tracks.keys())
    WITH_BALL_TYPES = {"carry", "skill", "finish", "pass", "flank", "corner_kick", "free_kick", "lob_finish", "self_layoff", "aerial_duel", "clearance_fail"}

    # Track-Zustände initialisieren
    cur_pos = {}
    actions_map = {}
    cursors = {}
    actor_id_map = {}
    actor_lookup = {}

    for k in track_keys:
        t = tracks[k]
        p_id = str(get_val(t, "player_id", k))
        role = str(get_val(t, "role", k)).lower()
        spawn = resolve_pos_to_screen(get_val(t, "spawn_pos"), pitch, (1200.0, 950.0))
        cur_pos[k] = spawn
        actions = list(get_val(t, "actions", []))
        actions_map[k] = actions
        cursors[k] = 0
        actor_id_map[k] = p_id

        # Lookup mapping (nach Key, Player-ID und Rolle)
        actor_lookup[k] = k
        actor_lookup[k.lower()] = k
        actor_lookup[p_id] = k
        actor_lookup[p_id.lower()] = k
        # Rollen-Hygiene: nur der echte Abschlussspieler (finish/lob_finish) behält role == 'striker'.
        has_finish_act = any(
            str(get_val(a, "action_type", "")).lower() in ("finish", "lob_finish")
            for a in actions_map[k]
        )
        has_pass_act = any(
            str(get_val(a, "action_type", "")).lower() in ("pass", "flank", "aerial_duel")
            for a in actions_map[k]
        )
        if role and str(role).lower() == "striker" and has_pass_act and not has_finish_act:
            role = "passer"
            if isinstance(tracks[k], dict):
                tracks[k]["role"] = "passer"
            elif hasattr(tracks[k], "role"):
                try:
                    setattr(tracks[k], "role", "passer")
                except Exception:
                    pass
        if role:
            actor_lookup[role] = k
            actor_lookup[role.lower()] = k

    # 1. Vorangehende Aktionen passiver/defensiver Akteure (z.B. Tackle vor Spielzugbeginn)
    for k in track_keys:
        t_acts = actions_map[k]
        while cursors[k] < len(t_acts):
            act = t_acts[cursors[k]]
            a_type = get_val(act, "action_type", "run")
            if a_type == "tackle":
                t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[k])
                raw_sec = get_val(act, "secondary_actor")
                sec_k = actor_lookup.get(str(raw_sec).lower(), raw_sec) if raw_sec else None
                sec_actor = actor_id_map.get(sec_k, raw_sec)
                steps.append(PlayStep(
                    step_type="tackle",
                    **camera_fields(act),
                    actor=actor_id_map[k],
                    secondary_actor=sec_actor,
                    action_override=get_val(act, "action_override", None),
                    tackle_style=get_val(act, "tackle_style", "stand") or "stand",
                    victim_behavior=get_val(act, "victim_behavior", "ground_freeze"),
                    start_pos=cur_pos[k],
                    target_pos=t_pos
                ))
                cur_pos[k] = t_pos
                cursors[k] += 1
            else:
                break

    # 2. Ermittle den initialen Ballbesitzer (Paket J2.6: Echte Graph-Wurzel über ALLE ball-übergebenden Aktionen!)
    BALL_TRANSFER_TYPES = ("pass", "flank", "corner_kick", "free_kick", "clearance", "clearance_fail", "aerial_duel", "gk_parry", "gk_parry_step")
    in_degree = {k: 0 for k in track_keys}
    out_degree = {k: 0 for k in track_keys}
    for k in track_keys:
        for act in actions_map[k][cursors[k]:]:
            a_t = get_val(act, "action_type")
            if a_t in BALL_TRANSFER_TYPES:
                if a_t == "aerial_duel" and bool(get_val(act, "self_follow", False)) and not get_val(act, "target_actor"):
                    continue
                raw_t = get_val(act, "target_actor")
                rk = (actor_lookup.get(str(raw_t).lower()) or actor_lookup.get(raw_t)) if raw_t else None
                if not rk and a_t in ("pass", "flank", "corner_kick", "free_kick", "clearance"):
                    rk = next((cand for cand in track_keys if cand != k), None)
                if rk and rk != k and rk in in_degree:
                    in_degree[rk] += 1
                    out_degree[k] += 1

    initial_carrier = None
    # Priorität 0: Expliziter Dead-Ball-Starter (corner_kick / free_kick) gewinnt immer — auch bei 2nd-Ball-Zyklen!
    for k in track_keys:
        t_acts = actions_map[k]
        idx = cursors[k]
        if idx < len(t_acts) and get_val(t_acts[idx], "action_type") in ("corner_kick", "free_kick"):
            initial_carrier = k
            break

    # Priorität A: Echte Graph-Wurzel (in_degree == 0 und ausgehende Ball-Übergabe, z. B. p2 -> p3 -> p1!)
    if not initial_carrier:
        for k in track_keys:
            if in_degree[k] == 0 and out_degree[k] > 0:
                initial_carrier = k
                break

    # Priorität B: Kein Transfer-Ziel (in_degree == 0) und startet mit Ball-Aktion (Solo-Angriff)
    if not initial_carrier:
        for k in track_keys:
            t_acts = actions_map[k]
            idx = cursors[k]
            if in_degree[k] == 0 and idx < len(t_acts) and get_val(t_acts[idx], "action_type") in WITH_BALL_TYPES:
                initial_carrier = k
                break

    # Priorität C: Klassischer Fallback (erster Track mit Ball-Action, dann Rolle, dann Tab 1)
    if not initial_carrier:
        for k in track_keys:
            t_acts = actions_map[k]
            idx = cursors[k]
            if idx < len(t_acts) and get_val(t_acts[idx], "action_type") in WITH_BALL_TYPES:
                initial_carrier = k
                break

    if not initial_carrier:
        for k in track_keys:
            role = str(get_val(tracks[k], "role", k)).lower()
            if role in ("passer", "winger", "carrier"):
                initial_carrier = k
                break

    if not initial_carrier:
        initial_carrier = track_keys[0]

    current_carrier_key = initial_carrier

    # 3. Ballbesitz-Kette chronologisch abarbeiten
    max_iterations = 100
    iter_count = 0

    while current_carrier_key and iter_count < max_iterations:
        iter_count += 1
        cur_k = current_carrier_key
        t_acts = actions_map[cur_k]
        idx = cursors[cur_k]

        if idx >= len(t_acts):
            # Aktueller Akteur hat keine Aktionen mehr -> prüfe restliche Tracks
            remaining_keys = [k for k in track_keys if cursors[k] < len(actions_map[k])]
            if not remaining_keys:
                break
            current_carrier_key = remaining_keys[0]
            continue

        act = t_acts[idx]
        a_type = get_val(act, "action_type", "run")
        p_actor = actor_id_map[cur_k]

        if a_type == "carry":
            t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[cur_k])
            steps.append(PlayStep(
                step_type="carry",
                **camera_fields(act),
                actor=p_actor,
                speed=get_val(act, "speed", 6.5),
                action_override=get_val(act, "action_override"),
                turn_transition=get_val(act, "turn_transition", "none"),
                view_override=get_val(act, "view_override", "auto"),
                start_pos=cur_pos[cur_k],
                target_pos=t_pos
            ))
            cur_pos[cur_k] = t_pos
            cursors[cur_k] += 1

        elif a_type == "run":
            # Paket J2.6: `run` ist IMMER ein ballfreier Lauf — niemals stillschweigend in `carry` umschreiben!
            t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[cur_k])
            steps.append(PlayStep(
                step_type="run",
                **camera_fields(act),
                actor=p_actor,
                speed=get_val(act, "speed", 6.5),
                action_override=get_val(act, "action_override") or "fast_run",
                turn_transition=get_val(act, "turn_transition", "none"),
                view_override=get_val(act, "view_override", "auto"),
                start_pos=cur_pos[cur_k],
                target_pos=t_pos
            ))
            cur_pos[cur_k] = t_pos
            cursors[cur_k] += 1

        elif a_type == "free_kick" and str(get_val(act, "delivery_type", "") or "").strip().lower() == "direct_shot":
            pass_camera = camera_fields(act)
            track_team_role = get_val(tracks.get(cur_k), "team_role", None)
            fk_foot = get_val(act, "foot", None) or get_val(act, "pass_foot", "auto")
            raw_wc = get_val(act, "wall_count", None)
            fk_target_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, (1280.0, 710.0)) if get_val(act, "target_pos") else None
            steps.append(PlayStep(
                step_type="free_kick",
                **pass_camera,
                actor=p_actor,
                team_role=track_team_role,
                secondary_actor=get_val(act, "secondary_actor", "gk"),
                action_override=get_val(act, "action_override", None),
                set_piece_type=get_val(act, "set_piece_type", "free_kick"),
                delivery_type="direct_shot",
                wall_count=int(raw_wc) if raw_wc is not None else None,
                wall_jump=bool(get_val(act, "wall_jump", True)),
                curve_px=float(get_val(act, "curve_px")) if get_val(act, "curve_px") is not None else None,
                foot=fk_foot if fk_foot in ("auto", "right", "left") else "auto",
                pass_foot=fk_foot if fk_foot in ("auto", "right", "left") else "auto",
                finish_target=get_val(act, "finish_target", "goal_left_corner"),
                outcome=get_val(act, "outcome", "goal"),
                gk_behavior=get_val(act, "gk_behavior", "stay_on_line"),
                block_direction=get_val(act, "block_direction", "ins_feld"),
                rebound_pos=get_val(act, "rebound_pos", None),
                rebound_target_pos=get_val(act, "rebound_target_pos", None),
                rebound_target_actor=get_val(act, "rebound_target_actor", None),
                rebound_apex_px=float(get_val(act, "rebound_apex_px")) if get_val(act, "rebound_apex_px") is not None else None,
                flight_dur=float(get_val(act, "flight_dur")) if get_val(act, "flight_dur") is not None else None,
                apex_height=float(get_val(act, "apex_height")) if get_val(act, "apex_height") is not None else None,
                view_override=get_val(act, "view_override", "auto"),
                start_pos=cur_pos[cur_k],
                target_pos=fk_target_pos,
            ))
            cursors[cur_k] += 1
            fk_out = str(get_val(act, "outcome", "goal") or "goal").strip().lower()
            fk_reb_raw = get_val(act, "rebound_target_actor", None) if fk_out == "rebound" else None
            fk_reb_k = (actor_lookup.get(str(fk_reb_raw).lower()) or actor_lookup.get(fk_reb_raw)) if fk_reb_raw else None
            if fk_out == "rebound" and fk_reb_k and fk_reb_k != cur_k and cursors[fk_reb_k] < len(actions_map[fk_reb_k]):
                current_carrier_key = fk_reb_k
                continue
            remaining_keys = [k for k in track_keys if cursors[k] < len(actions_map[k])]
            if remaining_keys:
                current_carrier_key = remaining_keys[0]
                continue
            break

        elif a_type in ("pass", "flank", "corner_kick", "free_kick", "clearance"):
            pass_camera = camera_fields(act)
            raw_target = get_val(act, "target_actor")
            rec_k = None
            if raw_target:
                rec_k = actor_lookup.get(str(raw_target).lower()) or actor_lookup.get(raw_target)
            if not rec_k:
                rec_k = next((k for k in track_keys if k != cur_k), cur_k)

            rec_track = tracks.get(rec_k)
            rec_actor = actor_id_map.get(rec_k, raw_target or "striker")

            target_sync = get_val(act, "target_sync", "receiver_run")
            explicit_idx = get_val(act, "target_action_index", None)
            pass_target = None

            if target_sync in ("receiver_run", "auto") and rec_track:
                pass_target = calculate_receiver_reception_point(rec_track, pitch, explicit_idx)
            elif target_sync == "receiver_stand" and rec_track:
                pass_target = resolve_pos_to_screen(get_val(rec_track, "spawn_pos"), pitch, (1200.0, 900.0))
            elif target_sync == "explicit_action" and rec_track and explicit_idx is not None:
                pass_target = calculate_receiver_reception_point(rec_track, pitch, explicit_idx)

            if pass_target is None:
                pass_target = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, (1250.0, 800.0))

            # Prüfe, ob der Empfänger vor Ballannahme Vorbereitungs- (turn, idle) und Anlauf-Aktionen (run) ausführen soll
            rec_acts = actions_map.get(rec_k, [])
            rec_idx = cursors.get(rec_k, 0)
            rec_action = get_val(act, "receiver_action", "fast_run")
            rec_view = get_val(act, "receiver_view", "auto")
            last_turn_view = None

            # 1. In-place Vorbereitungsaktionen des Empfängers abarbeiten (z.B. Körperdrehung / Warte-Idle vor dem Freilauf)
            while rec_idx < len(rec_acts):
                next_rec_act = rec_acts[rec_idx]
                n_type = get_val(next_rec_act, "action_type")
                if n_type == "turn":
                    t_view = get_val(next_rec_act, "view_override", "auto")
                    if t_view and t_view != "auto":
                        last_turn_view = t_view
                    steps.append(PlayStep(
                        step_type="turn",
                        **camera_fields(next_rec_act),
                        actor=rec_actor,
                        action_override=get_val(next_rec_act, "action_override", "turn_to_run_r"),
                        view_override=t_view,
                        duration=get_val(next_rec_act, "duration", 0.7),
                        start_pos=cur_pos[rec_k]
                    ))
                    cursors[rec_k] += 1
                    rec_idx += 1
                elif n_type == "idle":
                    steps.append(PlayStep(
                        step_type="idle",
                        **camera_fields(next_rec_act),
                        actor=rec_actor,
                        duration=get_val(next_rec_act, "duration", 1.0),
                        start_pos=cur_pos[rec_k]
                    ))
                    cursors[rec_k] += 1
                    rec_idx += 1
                else:
                    break

            rec_start_pos = cur_pos.get(rec_k, pass_target)

            # 2. Anlauf-Aktion (run/carry) des Empfängers zum Passempfangspunkt
            if rec_idx < len(rec_acts):
                next_rec_act = rec_acts[rec_idx]
                if get_val(next_rec_act, "action_type") in ("run", "carry"):
                    receiver_camera = camera_fields(next_rec_act)
                    if pass_camera["camera_focus"] == "auto" and receiver_camera["camera_focus"] != "auto":
                        pass_camera["camera_focus"] = receiver_camera["camera_focus"]
                    if pass_camera["camera_zoom"] is None:
                        pass_camera["camera_zoom"] = receiver_camera["camera_zoom"]
                    rec_action = get_val(next_rec_act, "action_override", "fast_run")
                    rv = get_val(next_rec_act, "view_override", "auto")
                    if rv and rv != "auto":
                        rec_view = rv
                    elif last_turn_view:
                        rec_view = last_turn_view
                    t_target = get_val(next_rec_act, "target_pos")
                    if t_target:
                        pass_target = resolve_pos_to_screen(t_target, pitch, pass_target)
                    cursors[rec_k] += 1
                    rec_idx += 1
            elif last_turn_view and rec_view in ("auto", None, ""):
                rec_view = last_turn_view

            track_team_role = get_val(tracks.get(cur_k), "team_role", None)
            if a_type in ("flank", "corner_kick", "free_kick"):
                fk_foot = get_val(act, "foot", None) or get_val(act, "pass_foot", "auto")
                raw_wc = get_val(act, "wall_count", None)
                steps.append(PlayStep(
                    step_type=a_type,
                    **pass_camera,
                    actor=p_actor,
                    team_role=track_team_role,
                    secondary_actor=rec_actor,
                    action_override=get_val(act, "action_override", None),
                    set_piece_type=get_val(act, "set_piece_type", "corner" if a_type == "corner_kick" else ("free_kick" if a_type == "free_kick" else None)),
                    corner_side=get_val(act, "corner_side", None),
                    delivery_type=get_val(act, "delivery_type", "cross" if a_type == "free_kick" else None),
                    wall_count=int(raw_wc) if raw_wc is not None else None,
                    wall_jump=bool(get_val(act, "wall_jump", True)),
                    curve_px=float(get_val(act, "curve_px")) if get_val(act, "curve_px") is not None else None,
                    foot=fk_foot if fk_foot in ("auto", "right", "left") else "auto",
                    pass_style="cross",
                    pass_foot=fk_foot if fk_foot in ("auto", "right", "left") else "auto",
                    flight_dur=float(get_val(act, "flight_dur", 1.05 if a_type in ("corner_kick", "free_kick") else 1.20)),
                    apex_height=float(get_val(act, "apex_height", 190.0 if a_type == "corner_kick" else (175.0 if a_type == "free_kick" else 200.0))),
                    flank_type=get_val(act, "flank_type", "high_cross"),
                    view_override=get_val(act, "view_override", "auto"),
                    receiver_view=rec_view,
                    receiver_action=rec_action,
                    receiver_start_pos=rec_start_pos,
                    start_pos=cur_pos[cur_k],
                    target_pos=pass_target
                ))
            else:
                steps.append(PlayStep(
                    step_type=a_type,
                    **pass_camera,
                    actor=p_actor,
                    team_role=track_team_role,
                    secondary_actor=rec_actor,
                    action_override=get_val(act, "action_override", None),
                    clearance_style=get_val(act, "clearance_style", "header") if a_type == "clearance" else None,
                    pass_style=get_val(act, "pass_style", "cross" if a_type == "clearance" else "through_ball"),
                    pass_foot=get_val(act, "pass_foot", "auto"),
                    flight_dur=float(get_val(act, "flight_dur", 0.85 if a_type == "clearance" else 0.65)) if (get_val(act, "flight_dur") is not None or a_type == "clearance") else None,
                    apex_height=float(get_val(act, "apex_height", 130.0 if a_type == "clearance" else 0.0)) if (get_val(act, "apex_height") is not None or a_type == "clearance") else None,
                    flank_type=get_val(act, "flank_type"),
                    view_override=get_val(act, "view_override", "auto"),
                    receiver_view=rec_view,
                    receiver_action=rec_action,
                    receiver_start_pos=rec_start_pos,
                    start_pos=cur_pos[cur_k],
                    target_pos=pass_target
                ))

            cursors[cur_k] += 1
            cur_pos[rec_k] = pass_target
            current_carrier_key = rec_k

        elif a_type == "finish":
            f_outcome = get_val(act, "outcome", "goal")
            f_reb_pos = get_val(act, "rebound_pos", None)
            steps.append(PlayStep(
                step_type="finish",
                **camera_fields(act),
                actor=p_actor,
                secondary_actor=get_val(act, "secondary_actor", "gk"),
                finish_type=get_val(act, "finish_type", "finesse"),
                finish_foot=get_val(act, "finish_foot", "auto"),
                action_override=get_val(act, "action_override", None),
                finish_target=get_val(act, "finish_target", "goal_left_corner"),
                outcome=f_outcome,
                block_direction=get_val(act, "block_direction", "ins_feld"),
                gk_behavior=get_val(act, "gk_behavior", "stay_on_line"),
                shot_modifier=get_val(act, "shot_modifier", None),
                rebound_pos=f_reb_pos,
                start_pos=cur_pos[cur_k]
            ))
            cursors[cur_k] += 1
            next_act_same_track = actions_map[cur_k][cursors[cur_k]] if cursors[cur_k] < len(actions_map[cur_k]) else None
            next_is_parry = (
                next_act_same_track is not None
                and str(get_val(next_act_same_track, "action_type", "")).lower() in ("gk_parry", "gk_parry_step")
            )
            any_other_parry = any(
                cursors[ok] < len(actions_map[ok])
                and str(get_val(actions_map[ok][cursors[ok]], "action_type", "")).lower() in ("gk_parry", "gk_parry_step")
                for ok in track_keys
                if ok != cur_k
            )
            if next_is_parry:
                # Bleibe auf demselben Track, damit der direkt folgende `gk_parry` sofort verarbeitet wird
                pass
            elif any_other_parry:
                parry_k = next(
                    ok for ok in track_keys
                    if ok != cur_k and cursors[ok] < len(actions_map[ok])
                    and str(get_val(actions_map[ok][cursors[ok]], "action_type", "")).lower() in ("gk_parry", "gk_parry_step")
                )
                current_carrier_key = parry_k
            elif f_outcome in ("gk_block", "miss_post", "rebound") or f_reb_pos is not None:
                if f_reb_pos:
                    cur_pos[cur_k] = resolve_pos_to_screen(f_reb_pos, pitch, cur_pos[cur_k])
                current_carrier_key = None
            else:
                break

        elif a_type == "turn":
            steps.append(PlayStep(
                step_type="turn",
                **camera_fields(act),
                actor=p_actor,
                action_override=get_val(act, "action_override", "turn_to_run_r"),
                view_override=get_val(act, "view_override", "auto"),
                duration=get_val(act, "duration", 0.7),
                start_pos=cur_pos[cur_k]
            ))
            cursors[cur_k] += 1

        elif a_type == "tackle":
            t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[cur_k])
            raw_sec = get_val(act, "secondary_actor")
            sec_k = actor_lookup.get(str(raw_sec).lower(), raw_sec) if raw_sec else None
            sec_actor = actor_id_map.get(sec_k, raw_sec)
            steps.append(PlayStep(
                step_type="tackle",
                **camera_fields(act),
                actor=p_actor,
                secondary_actor=sec_actor,
                action_override=get_val(act, "action_override", None),
                tackle_style=get_val(act, "tackle_style", "stand") or "stand",
                victim_behavior=get_val(act, "victim_behavior", "ground_freeze"),
                start_pos=cur_pos[cur_k],
                target_pos=t_pos
            ))
            cur_pos[cur_k] = t_pos
            cursors[cur_k] += 1

        elif a_type == "skill":
            t_pos = resolve_pos_to_screen(get_val(act, "target_pos"), pitch, cur_pos[cur_k])
            steps.append(PlayStep(
                step_type="skill",
                **camera_fields(act),
                actor=p_actor,
                skill_type=get_val(act, "skill_type", "finesse_spin"),
                view_override=get_val(act, "view_override", "auto"),
                start_pos=cur_pos[cur_k],
                target_pos=t_pos
            ))
            cur_pos[cur_k] = t_pos
            cursors[cur_k] += 1

        elif a_type in ("clearance_fail", "aerial_duel", "self_layoff", "lob_finish", "gk_parry", "gk_parry_step"):
            from pipeline.resolvers.open_play_primitives import convert_primitive_track_action
            prep_steps: List[PlayStep] = []
            previous_cursors = dict(cursors)
            p_step, next_k, new_bpos = convert_primitive_track_action(
                a_type=a_type,
                act=act,
                cur_k=cur_k,
                p_actor=p_actor,
                cur_pos=cur_pos,
                tracks=tracks,
                track_keys=track_keys,
                actor_id_map=actor_id_map,
                actor_lookup=actor_lookup,
                pitch=pitch,
                actions_map=actions_map,
                cursors=cursors,
                prep_steps_out=prep_steps,
            )
            if prep_steps:
                steps.extend(prep_steps)
            primitive_camera = camera_fields(act)
            for key, old_cursor in previous_cursors.items():
                if key == cur_k:
                    continue
                for consumed in actions_map[key][old_cursor:cursors[key]]:
                    if get_val(consumed, "action_type") != "run":
                        continue
                    receiver_camera = camera_fields(consumed)
                    if primitive_camera["camera_focus"] == "auto" and receiver_camera["camera_focus"] != "auto":
                        primitive_camera["camera_focus"] = receiver_camera["camera_focus"]
                    if primitive_camera["camera_zoom"] is None:
                        primitive_camera["camera_zoom"] = receiver_camera["camera_zoom"]
            steps.append(p_step.model_copy(update=primitive_camera))
            cursors[cur_k] += 1
            if a_type == "lob_finish":
                break
            if next_k and next_k in cur_pos:
                if next_k != cur_k:
                    cur_pos[next_k] = new_bpos
                current_carrier_key = next_k
            else:
                remaining_keys = [k for k in track_keys if k != cur_k and cursors[k] < len(actions_map[k])]
                if remaining_keys:
                    nxt = remaining_keys[0]
                    cur_pos[nxt] = new_bpos
                    current_carrier_key = nxt

        elif a_type == "idle":
            steps.append(PlayStep(
                step_type="idle",
                **camera_fields(act),
                actor=p_actor,
                duration=get_val(act, "duration", 1.0),
                start_pos=cur_pos[cur_k]
            ))
            cursors[cur_k] += 1

        else:
            cursors[cur_k] += 1

    return steps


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

    act_root = project_root / "assets" / "actions"
    if eff_club:
        for cand in candidates:
            p = act_root / eff_club / cand / actor_id
            if p.exists() and sum(1 for d in p.iterdir() if d.is_dir()) >= 5:
                return cand

    return pref or p_cfg.get("kit_id") or ("gk_away" if is_gk else "home")


def _seg_point_dist_2d(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    sdx, sdy = x2 - x1, y2 - y1
    sl2 = sdx * sdx + sdy * sdy
    if sl2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    u = max(0.0, min(1.0, ((px - x1) * sdx + (py - y1) * sdy) / sl2))
    return math.hypot(px - (x1 + u * sdx), py - (y1 + u * sdy))


def build_ease_in_routes(dx: float, dy: float, duration_sec: float, power: float = 1.55) -> List[Dict[str, Any]]:
    """Erzeugt Multi-Keyframe-Routes mit sanfter Beschleunigung (Antritt: progress = u ** power)."""
    dur = max(0.05, float(duration_sec))
    n_keys = max(8, int(round(dur * 6.0)))
    routes: List[Dict[str, Any]] = []
    for ci in range(n_keys + 1):
        u = ci / float(n_keys)
        prog = u ** power
        routes.append({
            "t": round(dur * u, 3),
            "x": round(float(dx) * prog, 1),
            "y": round(float(dy) * prog, 1),
        })
    routes[0] = {"t": 0.0, "x": 0.0, "y": 0.0}
    routes[-1] = {"t": round(dur, 3), "x": round(float(dx), 1), "y": round(float(dy), 1)}
    return routes


def deflect_celebration_run_around_obstacles(
    run_origin: Tuple[float, float],
    run_vec: Tuple[float, float],
    obstacles: List[Tuple[float, float]],
    pitch: Any,
    min_clear_m: float = 1.35,
    canvas_bounds: Tuple[float, float, float, float] = (220.0, 2340.0, 650.0, 1240.0),
) -> Tuple[float, float]:
    """
    Prüft, ob ein passiver/ambient Spieler (z. B. stehender Verteidiger) nahe der
    Jubellauf-Strecke steht (< min_clear_m) und lenkt den Zielvektor leicht daran vorbei.
    """
    if not obstacles:
        return (round(float(run_vec[0]), 1), round(float(run_vec[1]), 1))

    ox0, oy0 = float(run_origin[0]), float(run_origin[1])
    vx0, vy0 = float(run_vec[0]), float(run_vec[1])
    if math.hypot(vx0, vy0) < 5.0:
        return (round(vx0, 1), round(vy0, 1))

    has_logical = hasattr(pitch, "screen_to_logical") and hasattr(pitch, "logical_to_screen")
    min_x, max_x, min_y, max_y = canvas_bounds

    def _min_clearance_m(cand_dx: float, cand_dy: float) -> float:
        tx, ty = ox0 + cand_dx, oy0 + cand_dy
        best_d = 999.0
        if has_logical:
            try:
                lx1, ly1 = pitch.screen_to_logical(ox0, oy0)
                lx2, ly2 = pitch.screen_to_logical(tx, ty)
                for obx, oby in obstacles:
                    olx, oly = pitch.screen_to_logical(float(obx), float(oby))
                    d_m = _seg_point_dist_2d(olx, oly, lx1, ly1, lx2, ly2)
                    if d_m < best_d:
                        best_d = d_m
                return best_d
            except Exception:
                pass
        for obx, oby in obstacles:
            d_px = _seg_point_dist_2d(float(obx), float(oby), ox0, oy0, tx, ty)
            d_m = d_px / 52.0
            if d_m < best_d:
                best_d = d_m
        return best_d

    base_clear = _min_clearance_m(vx0, vy0)
    if base_clear >= min_clear_m:
        return (round(vx0, 1), round(vy0, 1))

    candidates: List[Tuple[float, float, float]] = [(base_clear, vx0, vy0)]
    if has_logical:
        try:
            lx_s, ly_s = pitch.screen_to_logical(ox0, oy0)
            lx_e, ly_e = pitch.screen_to_logical(ox0 + vx0, oy0 + vy0)
            dlx, dly = lx_e - lx_s, ly_e - ly_s
            llen = math.hypot(dlx, dly)
            if llen > 0.1:
                px_u, py_u = -dly / llen, dlx / llen
                for off_m in (2.0, -2.0, 3.0, -3.0, 4.0, -4.0):
                    for mode in ("perp", "lx_bias", "ly_bias"):
                        if mode == "perp":
                            clx, cly = lx_e + px_u * off_m, ly_e + py_u * off_m
                        elif mode == "lx_bias":
                            clx, cly = lx_e + off_m, ly_e
                        else:
                            clx, cly = lx_e, ly_e + off_m
                        sx, sy = pitch.logical_to_screen(clx, cly)
                        sx = max(min_x, min(max_x, float(sx)))
                        sy = max(min_y, min(max_y, float(sy)))
                        cdx, cdy = sx - ox0, sy - oy0
                        cl = _min_clearance_m(cdx, cdy)
                        if cl >= min_clear_m:
                            return (round(cdx, 1), round(cdy, 1))
                        candidates.append((cl, cdx, cdy))
        except Exception:
            pass

    for off_y in (75.0, -75.0, 125.0, -125.0, 180.0, -180.0):
        sy = max(min_y, min(max_y, oy0 + vy0 + off_y))
        sx = max(min_x, min(max_x, ox0 + vx0))
        cdx, cdy = sx - ox0, sy - oy0
        cl = _min_clearance_m(cdx, cdy)
        if cl >= min_clear_m:
            return (round(cdx, 1), round(cdy, 1))
        candidates.append((cl, cdx, cdy))

    best = max(candidates, key=lambda item: item[0])
    return (round(best[1], 1), round(best[2], 1))


def avoid_ambient_obstacles_in_celebration(timeline: Dict[str, Any], pitch: Any) -> None:
    """
    Post-Pass nach `inject_ambient_actors` & `insert_hub_bridges_into_timeline`:
    1. Lenkt den Post-Goal-`fast_run` des Torschützen ggf. um nachträglich injizierte
       Ambient-Verteidiger (< 1.25 m) herum.
    2. Stellt sicher, dass der Post-Goal-`fast_run` seine Multi-Keyframe-Ease-In-Kurve
       (`progress = u ** 1.55`) auch nach `bind_run_to_idle`-Carving behält.
    """
    goal_event = timeline.get("goal_event") or {}
    if not goal_event.get("is_goal"):
        return
    scorer_eid = str(goal_event.get("scorer_id") or "")
    t_goal = float(goal_event.get("t_goal", 0.0) or 0.0)
    entities = timeline.get("entities") or []
    shooter_ent = next((e for e in entities if e.get("entity_id") == scorer_eid), None)
    if not shooter_ent:
        return

    acts = shooter_ent.get("actions") or []
    t_acc = 0.0
    cur_x = float((shooter_ent.get("spawn_offset") or {}).get("x", 1280.0))
    cur_y = float((shooter_ent.get("spawn_offset") or {}).get("y", 720.0))
    target_act = None
    run_origin = (cur_x, cur_y)
    t_run_start = 0.0
    for act in acts:
        aid = str(act.get("action_id") or "")
        dur = float(act.get("duration_sec", 0.0) or 0.0)
        if aid == "fast_run" and t_acc >= t_goal - 0.15 and dur >= 0.4:
            target_act = act
            run_origin = (cur_x, cur_y)
            t_run_start = t_acc
            break
        routes = act.get("routes") or []
        if routes:
            cur_x += float(routes[-1].get("x", 0.0))
            cur_y += float(routes[-1].get("y", 0.0))
        t_acc += dur

    if target_act is None:
        return

    routes = target_act.get("routes") or []
    if not routes:
        return
    dx = float(routes[-1].get("x", 0.0))
    dy = float(routes[-1].get("y", 0.0))
    run_dur = float(target_act.get("duration_sec", 1.0) or 1.0)

    # Hindernis-Positionen aller anderen Entities zum Zeitpunkt t_run_start sammeln
    obstacles: List[Tuple[float, float]] = []
    for ent in entities:
        if ent.get("entity_id") == scorer_eid:
            continue
        if ent.get("entity_type") not in ("player", "ambient", "referee"):
            continue
        sp = ent.get("spawn_offset") or {}
        if "x" not in sp or "y" not in sp:
            continue
        ex, ey = float(sp["x"]), float(sp["y"])
        et = 0.0
        for ea in ent.get("actions") or []:
            ed = float(ea.get("duration_sec", 0.0) or 0.0)
            er = ea.get("routes") or []
            if et + ed <= t_run_start + 0.25:
                if er:
                    ex += float(er[-1].get("x", 0.0))
                    ey += float(er[-1].get("y", 0.0))
            elif et < t_run_start + 0.25 and ed > 1e-4 and er:
                frac = max(0.0, min(1.0, (t_run_start + 0.25 - et) / ed))
                ex += float(er[-1].get("x", 0.0)) * frac
                ey += float(er[-1].get("y", 0.0)) * frac
                break
            else:
                break
            et += ed
        obstacles.append((ex, ey))

    new_dx, new_dy = deflect_celebration_run_around_obstacles(
        run_origin=run_origin,
        run_vec=(dx, dy),
        obstacles=obstacles,
        pitch=pitch,
        min_clear_m=1.25,
    )
    target_act["routes"] = build_ease_in_routes(new_dx, new_dy, run_dur, power=1.55)


def execute_play_sequence(
    playbook: OpenPlayPlaybook,
    steps: List[PlayStep],
    pitch: Pitch,
    view_id_str: str,
    bg_ctx: Dict[str, Any]
) -> Dict[str, Any]:
    """Führt eine Kette beliebiger PlaySteps chronologisch aus und baut die vollständige Timeline."""
    # Option A: Falls player_tracks übergeben wurden, in lückenlose Step-Kette konvertieren
    tracks_data = getattr(playbook, "player_tracks", None)
    if tracks_data and len(tracks_data) > 0:
        steps = convert_player_tracks_to_steps(tracks_data, pitch)

    paths_cfg = bg_ctx.get("paths_cfg", {})
    project_root = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent.parent.parent))

    is_front = ("front" in view_id_str or "goal_view" in view_id_str or "goal_review" in view_id_str)
    is_away_goal = bool(
        "away_goal" in str(playbook.view)
        or getattr(playbook, "is_away", False)
        or getattr(playbook, "is_away_goal", False)
        or getattr(playbook, "goal_side", "") == "away"
        or getattr(pitch, "is_away", False)
        or getattr(pitch, "goal_side", "") == "away"
        or (bg_ctx and bg_ctx.get("goal_side") == "away")
    )
    direction = 1.0 if (not is_front and is_away_goal) else -1.0

    ctx = StepContext(
        project_root=project_root,
        pitch=pitch,
        bg_ctx=bg_ctx,
        view_id_str=view_id_str,
        is_front=is_front,
        is_away_goal=is_away_goal,
        direction=direction,
        fps=30.0,
        playbook=playbook
    )

    preflight_warnings = prepare_tackle_handoffs(steps, pitch, playbook)
    state = PlayState(ctx=ctx)

    ball_spawn = getattr(playbook, "ball_spawn", None)
    _first_step_is_dead_ball = bool(steps) and (
        steps[0].step_type in ("corner_kick", "free_kick")
        or getattr(steps[0], "set_piece_type", None) in ("corner", "free_kick")
    )
    bound_ball_actor = None
    if ball_spawn and not _first_step_is_dead_ball:
        spawn_actor_id = getattr(ball_spawn, "actor_id", None)
        spawn_x = getattr(ball_spawn, "x", None)
        spawn_y = getattr(ball_spawn, "y", None)
        if isinstance(ball_spawn, dict):
            spawn_actor_id = ball_spawn.get("actor_id")
            spawn_x = ball_spawn.get("x")
            spawn_y = ball_spawn.get("y")

        if spawn_actor_id:
            spawn_actor = resolve_actor_id(str(spawn_actor_id), playbook)
            actor_pos = None
            first_tackle = next((step for step in steps if step.step_type == "tackle"), None)
            track_items = tracks_data.items() if isinstance(tracks_data, dict) else []
            for track_key, track in track_items:
                track_player_id = (
                    getattr(track, "player_id", None)
                    or (track.get("player_id") if isinstance(track, dict) else None)
                    or track_key
                )
                if str(spawn_actor_id) not in (str(track_key), str(track_player_id)):
                    continue
                actor_pos = (
                    getattr(track, "spawn_pos", None)
                    or (track.get("spawn_pos") if isinstance(track, dict) else None)
                )
                spawn_actor = str(track_player_id)
                break
            track_actor_pos = actor_pos
            if actor_pos is None:
                actor_step = next(
                    (
                        step for step in steps
                        if resolve_actor_id(step.actor, playbook) == spawn_actor
                    ),
                    None,
                )
                actor_pos = actor_step.start_pos if actor_step else None
            first_tackle_loser = (
                resolve_actor_id(first_tackle.secondary_actor or spawn_actor, playbook)
                if first_tackle is not None
                else None
            )
            if first_tackle is not None and first_tackle_loser == spawn_actor and track_actor_pos is None:
                tackle_pos = resolve_pos_to_screen(
                    first_tackle.target_pos or first_tackle.start_pos,
                    pitch,
                    state.ball_pos,
                )
                tackle_lx, tackle_ly = pitch.screen_to_logical(*tackle_pos)
                dribble_start_lx = tackle_lx - direction * 2.0
                actor_pos = pitch.logical_to_screen(dribble_start_lx, tackle_ly)
            state.ball_pos = resolve_pos_to_screen(actor_pos, pitch, state.ball_pos)
            state.ball_carrier = spawn_actor
            bound_ball_actor = spawn_actor
            state.bound_ball_actor = bound_ball_actor
        elif spawn_x is not None and spawn_y is not None:
            state.ball_pos = resolve_pos_to_screen(
                {"x": float(spawn_x), "y": float(spawn_y)},
                pitch,
                state.ball_pos,
            )
    elif steps:
        first_step = steps[0]
        if first_step.step_type == "tackle":
            state.ball_pos = resolve_pos_to_screen(first_step.target_pos, pitch, state.ball_pos)
        elif first_step.step_type in ("corner_kick", "free_kick"):
            state.ball_pos = resolve_pos_to_screen(first_step.start_pos, pitch, state.ball_pos)
            state.ball_carrier = resolve_actor_id(first_step.actor, playbook, default_role="passer")
        elif first_step.step_type in ("carry", "skill", "pass", "flank", "clearance", "finish"):
            state.ball_pos = resolve_pos_to_screen(first_step.start_pos, pitch, state.ball_pos)

    # Initial-Views und explizite Spawn-Positionen der Akteure aus den PlayerTracks vorbelegen
    if tracks_data:
        track_items = tracks_data.items() if isinstance(tracks_data, dict) else []
        for k, t in track_items:
            p_id = str(getattr(t, "player_id", None) or (t.get("player_id") if isinstance(t, dict) else k))
            init_v = getattr(t, "initial_view", None) or (t.get("initial_view") if isinstance(t, dict) else None)
            if init_v and init_v not in ("auto", None, ""):
                state.entity_views[p_id] = init_v
                state.entity_views[k] = init_v
            t_spawn = getattr(t, "spawn_pos", None) or (t.get("spawn_pos") if isinstance(t, dict) else None)
            if t_spawn is not None:
                scr_sp = resolve_pos_to_screen(t_spawn, pitch, None)
                if scr_sp is not None:
                    state.entity_spawns.setdefault(p_id, scr_sp)
                    state.entity_positions.setdefault(p_id, scr_sp)

    initial_ball_spawn_pos = state.ball_pos
    finish_result = None
    step_start_times: List[float] = []

    for i, step in enumerate(steps):
        step_start_times.append(round(float(state.current_time), 3))
        imm_next = steps[i + 1] if i + 1 < len(steps) else None
        cur_act = resolve_actor_id(step.actor or state.ball_carrier, playbook, default_role="striker")
        next_actor_step = next(
            (s for s in steps[i + 1:] if resolve_actor_id(s.actor or cur_act, playbook, default_role="striker") == cur_act),
            imm_next,
        )
        if step.step_type == "tackle":
            resolve_tackle_step(step, state, ctx, next_step=imm_next)
        elif step.step_type == "carry":
            resolve_carry_step(step, state, ctx, next_step=next_actor_step)
        elif step.step_type == "skill":
            resolve_skill_step(step, state, ctx)
        elif step.step_type == "corner_kick":
            rec_id = resolve_actor_id(step.secondary_actor, playbook, default_role="defender")
            next_rec_step = next(
                (s for s in steps[i + 1:] if resolve_actor_id(s.actor or rec_id, playbook, default_role="defender") == rec_id),
                imm_next,
            )
            resolve_corner_kick_step(step, state, ctx, next_step=next_rec_step)
        elif step.step_type == "free_kick":
            rec_id = resolve_actor_id(step.secondary_actor, playbook, default_role="striker")
            next_rec_step = next(
                (s for s in steps[i + 1:] if resolve_actor_id(s.actor or rec_id, playbook, default_role="striker") == rec_id),
                imm_next,
            )
            _fk_res = resolve_free_kick_step(step, state, ctx, next_step=next_rec_step)
            if isinstance(_fk_res, dict):
                finish_result = _fk_res
        elif step.step_type in ("pass", "flank", "clearance"):
            rec_id = resolve_actor_id(step.secondary_actor, playbook, default_role="striker")
            next_rec_step = next(
                (s for s in steps[i + 1:] if resolve_actor_id(s.actor or rec_id, playbook, default_role="striker") == rec_id),
                imm_next,
            )
            eff_step = step
            if step.step_type == "clearance" and not step.action_override:
                c_style = str(getattr(step, "clearance_style", None) or "header").lower()
                c_start = resolve_pos_to_screen(step.start_pos, ctx.pitch, state.ball_pos)
                c_target = resolve_pos_to_screen(step.target_pos, ctx.pitch, (1280.0, 900.0))
                dx_c = float(c_target[0]) - float(c_start[0])
                p_foot = str(getattr(step, "pass_foot", "auto") or "auto").lower()
                use_left = (p_foot == "left") or (p_foot not in ("right", "left") and dx_c < 0.0)
                if c_style == "volley":
                    from pipeline.resolvers.open_play_primitives import resolve_volley_action_id
                    mapped_act = resolve_volley_action_id(step, c_start, c_target)
                elif c_style == "block":
                    mapped_act = "jump_block"
                elif c_style == "foot":
                    mapped_act = "pass_l" if use_left else "pass_r"
                else:
                    mapped_act = "header"
                c_updates: Dict[str, Any] = {"action_override": mapped_act}
                if c_style in ("header", "block", "volley") and step.turn_transition in ("auto", None):
                    c_updates["turn_transition"] = False
                eff_step = step.model_copy(update=c_updates)
            resolve_pass_step(eff_step, state, ctx, next_step=next_rec_step)
        elif step.step_type == "turn":
            resolve_turn_step(step, state, ctx, next_step=next_actor_step)
        elif step.step_type == "run":
            resolve_run_step(step, state, ctx, next_step=next_actor_step)
        elif step.step_type == "idle":
            resolve_idle_step(step, state, ctx)
        elif step.step_type == "clearance_fail":
            from pipeline.resolvers.open_play_primitives import resolve_clearance_fail_step
            resolve_clearance_fail_step(step, state, ctx, resolve_actor_id, next_step=imm_next)
        elif step.step_type == "aerial_duel":
            from pipeline.resolvers.open_play_primitives import resolve_aerial_duel_step
            resolve_aerial_duel_step(step, state, ctx, resolve_actor_id, next_step=imm_next)
        elif step.step_type == "self_layoff":
            from pipeline.resolvers.open_play_primitives import resolve_self_layoff_step
            resolve_self_layoff_step(step, state, ctx, resolve_actor_id, next_step=imm_next)
        elif step.step_type in ("gk_parry", "gk_parry_step"):
            from pipeline.resolvers.open_play_primitives import resolve_gk_parry_step
            resolve_gk_parry_step(step, state, ctx, resolve_actor_id, next_step=imm_next)
        elif step.step_type in ("finish", "lob_finish"):
            next_is_gk_parry = (
                imm_next is not None
                and str(getattr(imm_next, "step_type", "") or "").lower() in ("gk_parry", "gk_parry_step")
            )
            has_subsequent_finish = any(s.step_type in ("finish", "lob_finish") for s in steps[i + 1:])
            step_is_rebound_initial = (has_subsequent_finish and step.outcome in ("gk_block", "miss_post", "rebound"))
            if next_is_gk_parry:
                from pipeline.resolvers.open_play_primitives import resolve_parry_coupled_shot
                resolve_parry_coupled_shot(step, state, ctx, resolve_actor_id, parry_step=imm_next)
            elif step_is_rebound_initial:
                res = resolve_initial_rebound_shot(step, state, ctx)
                state.direct_flank_finish = None
                state.first_gk_entity = res.get("gk_entity")
                state.is_rebound_sequence = True
                if res.get("is_post_hit") and res.get("t_post") is not None:
                    state.t_post = res.get("t_post")
            else:
                finish_result = resolve_finish_step(step, state, ctx)
                if getattr(state, "first_gk_entity", None):
                    finish_result["gk_entity"] = state.first_gk_entity
                    finish_result["is_rebound"] = True

    total_duration = max(6.0, state.current_time + 1.0)
    if bound_ball_actor and bound_ball_actor not in state.entity_actions:
        state.schedule_actor_action(
            actor=bound_ball_actor,
            action_id="idle",
            t_start=0.0,
            dur=total_duration,
            start_pos=initial_ball_spawn_pos,
            target_pos=initial_ball_spawn_pos,
            loop=True,
        )
    if finish_result and finish_result.get("is_goal"):
        t_g_clip = float(finish_result.get("t_goal", 1.8))
        # Genügend Luft für kompletten Torjubel-Sprint + mindestens 1.2s sichtbares raise_arms (~6.5-7.0s)
        total_duration = round(max(6.8, total_duration, t_g_clip + 5.0), 2)
    tl = init_base_timeline(playbook, total_duration, view_id_str)
    audio_obj = getattr(playbook, "audio", None)
    if audio_obj:
        tl["audio_settings"] = audio_obj.model_dump() if hasattr(audio_obj, "model_dump") else (audio_obj.dict() if hasattr(audio_obj, "dict") else dict(audio_obj))
    else:
        tl["audio_settings"] = {
            "enabled": getattr(playbook, "audio_enabled", True),
            "ambient_volume": getattr(playbook, "ambient_volume", 0.22),
            "sfx_volume": getattr(playbook, "sfx_volume", 0.8),
            "is_muted": False
        }
    tl["duration_sec"] = total_duration
    tl["render"]["duration_sec"] = total_duration

    # Schiedsrichter hinzufügen
    resolve_referees(timeline=tl, pitch=pitch, view_id=view_id_str, bg_ctx=bg_ctx, total_duration=total_duration)

    is_goal = finish_result.get("is_goal", False) if finish_result else False
    shooter = finish_result.get("shooter") if finish_result else None

    # Finale Ruheposition des Torwarts ermitteln (für Celebration-Clearance bei Nahdistanz-Toren)
    gk_final_pos: Optional[Tuple[float, float]] = None
    gk_ent_for_celeb = finish_result.get("gk_entity") if finish_result else None
    if gk_ent_for_celeb:
        g_sp = gk_ent_for_celeb.get("spawn_offset", {})
        gx_f = float(g_sp.get("x", 1279.25))
        gy_f = float(g_sp.get("y", 706.0))
        for ga in gk_ent_for_celeb.get("actions", []):
            gr = ga.get("routes") or []
            if gr:
                gx_f += float(gr[-1].get("x", 0.0))
                gy_f += float(gr[-1].get("y", 0.0))
        gk_final_pos = (gx_f, gy_f)

    def _seg_point_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        sdx, sdy = x2 - x1, y2 - y1
        sl2 = sdx * sdx + sdy * sdy
        if sl2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        u = max(0.0, min(1.0, ((px - x1) * sdx + (py - y1) * sdy) / sl2))
        return math.hypot(px - (x1 + u * sdx), py - (y1 + u * sdy))

    # Spieler-Entities erzeugen und verbleibende Restzeit auffüllen (Jubel bei Tor / Idle).
    # Torschütze zuerst verarbeiten, damit total_duration aus dem realen Ende der Post-Goal-Aktionen
    # (turn + natürlicher Jubellauf <= 6.5 m/s + raise_arms) statt aus einem starren 5s-Korsett folgt.
    celeb_run_vec: Tuple[float, float] = (0.0, 0.0)
    from pipeline.resolvers.open_play_primitives import (
        collect_actor_team_roles,
        resolve_primitive_actor_club_and_kit,
    )
    actor_team_roles = collect_actor_team_roles(playbook, steps)
    explicit_role_actors = {
        str(getattr(track, "player_id", "") or key)
        for key, track in (tracks_data or {}).items()
    }
    explicit_role_actors.update(
        resolve_actor_id(step.actor, playbook)
        for step in steps if step.actor and step.team_role in ("attack", "defense")
    )
    attacking_team = getattr(playbook, "attacking_team", None) or playbook.home_team
    defending_team = getattr(playbook, "defending_team", None) or playbook.away_team
    for winner, loser in state.tackle_opponents:
        if winner not in explicit_role_actors:
            winner_club = load_player_config(winner, project_root).get("club_id")
            if winner_club == attacking_team:
                actor_team_roles[winner] = "attack"
            elif winner_club == defending_team:
                actor_team_roles[winner] = "defense"
        if loser not in actor_team_roles:
            loser_club = load_player_config(loser, project_root).get("club_id")
            if loser_club == attacking_team:
                actor_team_roles[loser] = "attack"
            elif loser_club == defending_team:
                actor_team_roles[loser] = "defense"
            else:
                actor_team_roles[loser] = "attack" if actor_team_roles.get(winner) == "defense" else "defense"
    ordered_actor_items = list(state.entity_actions.items())
    if is_goal and shooter and shooter in state.entity_actions:
        ordered_actor_items.sort(key=lambda kv: 0 if kv[0] == shooter else 1)

    for actor_id, actions in ordered_actor_items:
        spawn_pos = state.entity_spawns.get(actor_id, (1280.0, 720.0))
        cur_end = state.entity_end_times.get(actor_id, total_duration)
        last_view = actions[-1]["view"] if actions else state.entity_views.get(actor_id, "CAM_back" if ctx.is_front else "CAM_front")

        # Restzeit bis total_duration polstern
        if cur_end < total_duration - 0.05:
            pad_dur = round(total_duration - cur_end, 3)
            cur_p = state.entity_positions.get(actor_id, spawn_pos)
            if is_goal and actor_id == shooter:
                # Schütze jubelt nach dem Tor
                # Home side: Schütze läuft standardmäßig nach links (CAM_side_left, -X)
                # Away side: Schütze läuft standardmäßig nach rechts (CAM_side_right, +X)
                is_away = bool(
                    ctx.is_away_goal
                    or getattr(pitch, "is_away", False)
                    or (not ctx.is_front and finish_result and finish_result.get("ball_tx", 0.0) > 1280.0)
                )
                dy_turn = 0.0
                dx_turn_mag = 35.0
                if not ctx.is_front:
                    # In side_view: Lauf nach unten zur Kamera (+Y, CAM_front)
                    celeb_run_view = "CAM_front"
                    celeb_dir = 1.0 if is_away else -1.0
                    run_dx = 0.0
                    run_dy = 75.0  # Realistischer Jubellauf (3.5 m/s); 220.0 war viel zu schnell!
                    if is_away:
                        turn_action_id = "turn_to_run_r"
                        turn_view = "CAM_side_right"
                    else:
                        turn_action_id = "turn_to_run_l"
                        turn_view = "CAM_side_left"
                    celeb_run_view = compute_relative_turn_view(turn_view, turn_action_id)
                else:
                    celeb_dir = 1.0 if is_away else -1.0
                    # Paket D.2: Kräftigerer horizontaler Jubellauf (360-440px) für spürbaren TV-Kameraschwenk
                    # Richtung freie Seitenlinie/Eckfahne (mit sauberem 2560px-Canvas-Clamp).
                    # Im goal_review-Replay kompakter auslaufen (+Y weg vom Tor/Keeper), damit kein
                    # Zusammenstoß zwischen Torschütze und Torwart entsteht.
                    is_goal_review_view = "goal_review" in str(ctx.view_id_str).lower()
                    base_run_mag = 160.0 if is_goal_review_view else 260.0
                    run_dx = base_run_mag * celeb_dir
                    run_dy = 95.0 if (is_goal_review_view and cur_p[1] < 860.0) else 0.0
                    if is_goal_review_view and cur_p[1] < 860.0:
                        dy_turn = 22.0

                    # Celebration-Clearance am Torwart vorbei (verhindert Kreuzen des sitzenden Keepers):
                    # Prüft bei Nahdistanz-Toren (cur_y < 860px), ob der Jubellauf
                    # zu nahe am Keeper vorbeiführt -> Diagonal-Ausweichen Richtung Kamera (+Y)
                    # und/oder Umschwenken auf die freie Torseite.
                    _clear_y_thresh = 860.0 if is_goal_review_view else 800.0
                    _clear_min_dist = 140.0 if is_goal_review_view else 105.0
                    if gk_final_pos is not None and cur_p[1] < _clear_y_thresh:
                        gkx, gky = gk_final_pos
                        gk_on_planned_side = ((gkx - cur_p[0]) * celeb_dir > -45.0)
                        p_turn_def = (cur_p[0] + celeb_dir * 35.0, cur_p[1] + dy_turn)
                        p_run_def = (p_turn_def[0] + run_dx, p_turn_def[1] + run_dy)
                        min_d_def = min(
                            _seg_point_dist(gkx, gky, cur_p[0], cur_p[1], p_turn_def[0], p_turn_def[1]),
                            _seg_point_dist(gkx, gky, p_turn_def[0], p_turn_def[1], p_run_def[0], p_run_def[1]),
                        )
                        if (abs(cur_p[1] - gky) < 95.0 and gk_on_planned_side) or (min_d_def < _clear_min_dist):
                            # Option A: Geplante Seite mit diagonaler Ausweich-Komponente nach vorne (+Y)
                            cand_a_dy = 115.0 if cur_p[1] < 765.0 else 95.0
                            cand_a_turn_dy = 25.0
                            p_t_a = (cur_p[0] + celeb_dir * 35.0, cur_p[1] + cand_a_turn_dy)
                            p_r_a = (p_t_a[0] + celeb_dir * base_run_mag, p_t_a[1] + cand_a_dy)
                            dist_a_run = _seg_point_dist(gkx, gky, p_t_a[0], p_t_a[1], p_r_a[0], p_r_a[1])
                            dist_a_turn_end = math.hypot(p_t_a[0] - gkx, p_t_a[1] - gky)

                            # Option B: Freie Gegenseite (-celeb_dir) weg vom Keeper + kräftiger Auslauf-Schritt nach vorne
                            alt_dir = -celeb_dir
                            cand_b_dy = 120.0
                            cand_b_turn_dy = 52.0
                            cand_b_turn_dx = 60.0
                            p_t_b = (cur_p[0] + alt_dir * cand_b_turn_dx, cur_p[1] + cand_b_turn_dy)
                            p_r_b = (p_t_b[0] + alt_dir * base_run_mag, p_t_b[1] + cand_b_dy)
                            dist_b_run = _seg_point_dist(gkx, gky, p_t_b[0], p_t_b[1], p_r_b[0], p_r_b[1])
                            dist_b_turn_end = math.hypot(p_t_b[0] - gkx, p_t_b[1] - gky)

                            if min(dist_a_run, dist_a_turn_end) < _clear_min_dist and min(dist_b_run, dist_b_turn_end) > min(dist_a_run, dist_a_turn_end):
                                celeb_dir = alt_dir
                                run_dx = base_run_mag * celeb_dir
                                run_dy = cand_b_dy
                                dy_turn = cand_b_turn_dy
                                dx_turn_mag = cand_b_turn_dx
                            else:
                                run_dy = cand_a_dy
                                dy_turn = cand_a_turn_dy
                                dx_turn_mag = 45.0 if min(dist_a_run, dist_a_turn_end) < _clear_min_dist else 35.0

                    # Sauberer Canvas-Clamp für den Jubellauf (innerhalb [220 .. 2340] x [650 .. 1240])
                    est_turn_x = cur_p[0] + celeb_dir * dx_turn_mag
                    est_turn_y = cur_p[1] + dy_turn
                    clamped_end_x = max(220.0, min(2340.0, est_turn_x + run_dx))
                    clamped_end_y = max(650.0, min(1240.0, est_turn_y + run_dy))
                    run_dx = round(clamped_end_x - est_turn_x, 1)
                    run_dy = round(clamped_end_y - est_turn_y, 1)

                    run_right = (celeb_dir > 0.0)
                    fallback_celeb_view = rotate_cam_view("CAM_side_right" if run_right else "CAM_side_left", ctx.view_id_str)
                    if run_dy > 15.0:
                        # 8-Wege-Kamera für diagonalen Jubellauf Richtung Kamera (CAM_front_right / CAM_front_left)
                        run_start_est = (cur_p[0] + celeb_dir * dx_turn_mag, cur_p[1] + dy_turn)
                        run_end_est = (run_start_est[0] + run_dx, run_start_est[1] + run_dy)
                        # Verfügbare Kamerawinkel des Akteurs für fast_run prüfen (Graceful Fallback auf 4-Wege)
                        avail_celeb_views: Optional[List[str]] = None
                        try:
                            act_root = Path(ctx.project_root) / "assets" / "actions"
                            if act_root.is_dir():
                                found_cams: List[str] = []
                                for cand_d in act_root.glob(f"*/*/{actor_id}/fast_run"):
                                    if cand_d.is_dir():
                                        cams_here = [sub.name for sub in cand_d.iterdir() if sub.is_dir() and sub.name.startswith("CAM_")]
                                        if cams_here:
                                            found_cams = cams_here
                                            break
                                if found_cams:
                                    avail_celeb_views = found_cams
                        except Exception:
                            avail_celeb_views = None

                        resolved_diag_view = resolve_actor_view_from_vectors(
                            run_start_est,
                            run_end_est,
                            camera_view=ctx.view_id_str,
                            fallback_view=fallback_celeb_view,
                            use_eight_way=is_eight_way_active(ctx),
                            available_views=avail_celeb_views,
                        )
                        # Bei deutlicher Diagonal-Komponente nach vorne (+Y > 15px) sicherstellen,
                        # dass 45°-Perspektive (CAM_front_right/left) greift, sofern Assets vorhanden sind
                        if resolved_diag_view in ("CAM_side_right", "CAM_side_left") and is_eight_way_active(ctx):
                            pref_diag = "CAM_front_right" if run_right else "CAM_front_left"
                            if avail_celeb_views is None or pref_diag in avail_celeb_views:
                                resolved_diag_view = pref_diag
                        celeb_run_view = resolved_diag_view
                    else:
                        celeb_run_view = fallback_celeb_view

                celeb_run_vec = (float(run_dx), float(run_dy))

                if ctx.is_front:
                    # Ausgangsansicht des Schützen VOR dem Jubel / nach dem Scissor Kick
                    if finish_result and finish_result.get("is_scissor"):
                        shooter_base_view = finish_result.get("pre_scissor_view") or rotate_cam_view("CAM_back", ctx.view_id_str)
                    else:
                        shooter_base_view = state.entity_views.get(actor_id) or rotate_cam_view("CAM_back", ctx.view_id_str)

                    # Übergangsdrehung in die Jubellauf-Richtung ermitteln
                    turn_action_id = None
                    turn_view = shooter_base_view

                    sb_lower = str(shooter_base_view).lower()
                    rot = (lambda v: rotate_cam_view(v, ctx.view_id_str))
                    if not run_right:
                        # Ziel ist CAM_side_left (nach links laufen)
                        if "back" in sb_lower:
                            turn_action_id = "turn_to_run_l"
                            turn_view = rot("CAM_back")
                        elif "side_right" in sb_lower:
                            turn_action_id = "fast_turn_180"
                            turn_view = rot("CAM_side_right")
                        elif "side_left" in sb_lower:
                            turn_action_id = None
                            turn_view = celeb_run_view
                        elif "front" in sb_lower:
                            turn_action_id = "turn_to_run_r"
                            turn_view = rot("CAM_front")
                    else:
                        # Ziel ist CAM_side_right (nach rechts laufen)
                        if "back" in sb_lower:
                            turn_action_id = "turn_to_run_r"
                            turn_view = rot("CAM_back")
                        elif "side_left" in sb_lower:
                            turn_action_id = "fast_turn_180"
                            turn_view = rot("CAM_side_left")
                        elif "side_right" in sb_lower:
                            turn_action_id = None
                            turn_view = celeb_run_view
                        elif "front" in sb_lower:
                            turn_action_id = "turn_to_run_l"
                            turn_view = rot("CAM_front")

                # 135°-Sprung vermeiden: turn_to_run_l/r aus CAM_back dreht um 90° auf CAM_side_left/right.
                # Falls celeb_run_view 3+ Oktanten (135°+) von turn_view entfernt wäre, glatt auf CAM_side_* ausrichten.
                if ctx.is_front and turn_action_id in ("turn_to_run_l", "turn_to_run_r"):
                    if get_octant_distance(turn_view, celeb_run_view) >= 3:
                        celeb_run_view = rotate_cam_view(
                            "CAM_side_right" if run_right else "CAM_side_left",
                            ctx.view_id_str,
                        )

                dur_turn = 0.0
                dx_turn = 0.0
                eff_dy_turn = 0.0
                if turn_action_id and pad_dur > 0.4:
                    raw_turn_dur = get_action_duration(turn_action_id, 0.7 if "180" in turn_action_id else 0.85)
                    dur_turn = round(min(0.85, raw_turn_dur), 3)
                    dx_turn = round(celeb_dir * dx_turn_mag, 1) if ("turn_to_run" in turn_action_id and ctx.is_front) else 0.0
                    eff_dy_turn = round(dy_turn, 1) if ("turn_to_run" in turn_action_id and ctx.is_front) else 0.0
                    # Drehung auf der Stelle: maximal 12 px Pivot-Schritt, davon 80 % erst im letzten Drittel
                    turn_step_len = math.hypot(dx_turn, eff_dy_turn)
                    max_turn_step_px = 12.0
                    if turn_step_len > max_turn_step_px:
                        t_sc = max_turn_step_px / turn_step_len
                        dx_turn = round(dx_turn * t_sc, 1)
                        eff_dy_turn = round(eff_dy_turn * t_sc, 1)
                    actions.append({
                        "action_id": turn_action_id,
                        "duration_sec": dur_turn,
                        "view": turn_view,
                        "loop_allowed": False,
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": round(dur_turn * 0.67, 3), "x": round(dx_turn * 0.20, 1), "y": round(eff_dy_turn * 0.20, 1)},
                            {"t": dur_turn, "x": dx_turn, "y": eff_dy_turn}
                        ]
                    })

                # Natürliches Jubellauf-Tempo (<= 6.5 m/s) + Hindernis-Abstoßung um stehende Spieler:
                run_origin_x = float(cur_p[0]) + dx_turn
                run_origin_y = float(cur_p[1]) + eff_dy_turn
                eff_run_dx = float(run_dx)
                eff_run_dy = float(run_dy)

                celeb_obstacles: List[Tuple[float, float]] = []
                for other_aid, other_pos in state.entity_positions.items():
                    if other_aid != actor_id and other_pos is not None:
                        celeb_obstacles.append((float(other_pos[0]), float(other_pos[1])))
                if gk_final_pos is not None:
                    celeb_obstacles.append((float(gk_final_pos[0]), float(gk_final_pos[1])))
                shared_amb = getattr(playbook, "shared_ambient_world_plan", None) or []
                if shared_amb and hasattr(ctx.pitch, "logical_to_screen"):
                    for amb_entry in shared_amb:
                        try:
                            alx = float(amb_entry.get("end_lx", amb_entry.get("lx", 0.0)))
                            aly = float(amb_entry.get("end_ly", amb_entry.get("ly", 0.0)))
                            asx, asy = ctx.pitch.logical_to_screen(alx, aly)
                            celeb_obstacles.append((float(asx), float(asy)))
                        except Exception:
                            pass
                if celeb_obstacles:
                    eff_run_dx, eff_run_dy = deflect_celebration_run_around_obstacles(
                        run_origin=(run_origin_x, run_origin_y),
                        run_vec=(eff_run_dx, eff_run_dy),
                        obstacles=celeb_obstacles,
                        pitch=ctx.pitch,
                        min_clear_m=1.35,
                    )

                try:
                    lx0_c, ly0_c = ctx.pitch.screen_to_logical(run_origin_x, run_origin_y)
                    lx1_c, ly1_c = ctx.pitch.screen_to_logical(run_origin_x + eff_run_dx, run_origin_y + eff_run_dy)
                    celeb_dist_m = math.hypot(lx1_c - lx0_c, ly1_c - ly0_c)
                except Exception:
                    p_sc_c = max(0.5, get_player_scale(run_origin_y, ctx.bg_ctx))
                    celeb_dist_m = math.hypot(eff_run_dx, eff_run_dy) / (52.0 * p_sc_c)

                max_celeb_speed_mps = 6.5
                run_dur = round(max(1.80, min(2.60, celeb_dist_m / 5.2 if celeb_dist_m > 0.5 else 2.0)), 3)
                if celeb_dist_m > 0.01 and (celeb_dist_m / run_dur) > max_celeb_speed_mps:
                    speed_scale = (max_celeb_speed_mps * run_dur) / celeb_dist_m
                    eff_run_dx = round(eff_run_dx * speed_scale, 1)
                    eff_run_dy = round(eff_run_dy * speed_scale, 1)
                else:
                    eff_run_dx = round(eff_run_dx, 1)
                    eff_run_dy = round(eff_run_dy, 1)

                celeb_run_vec = (eff_run_dx, eff_run_dy)
                if ctx.is_front and eff_run_dy > 15.0:
                    celeb_run_view = "CAM_front_right" if eff_run_dx >= 0.0 else "CAM_front_left"
                actions.append({
                    "action_id": "fast_run",
                    "duration_sec": run_dur,
                    "view": celeb_run_view,
                    "loop_allowed": True,
                    "routes": build_ease_in_routes(eff_run_dx, eff_run_dy, run_dur, power=1.55),
                })

                min_raise_reserve = 1.65
                rem_pad = max(min_raise_reserve, round(total_duration - (cur_end + dur_turn + run_dur), 3))
                if ctx.is_front:
                    raise_view = "CAM_front_right" if eff_run_dx > 10.0 else ("CAM_front_left" if eff_run_dx < -10.0 else "CAM_front")
                else:
                    raise_view = celeb_run_view
                actions.append({
                    "action_id": "raise_arms",
                    "duration_sec": rem_pad,
                    "view": raise_view,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": rem_pad, "x": 0.0, "y": 0.0}
                    ]
                })

                shooter_post_end = round(cur_end + dur_turn + run_dur + rem_pad, 2)
                if shooter_post_end > total_duration + 0.01:
                    total_duration = shooter_post_end
                    tl["duration_sec"] = total_duration
                    tl["render"]["duration_sec"] = total_duration
                    # Bereits angelegte Schiedsrichter-Entities auf die echte Enddauer verlängern
                    for ref_ent in tl.get("entities", []):
                        if ref_ent.get("entity_type") == "referee" and ref_ent.get("actions"):
                            ref_end = sum(float(a.get("duration_sec", 0.0)) for a in ref_ent["actions"])
                            ref_extra = round(total_duration - ref_end, 3)
                            if ref_extra > 0.01:
                                last_ra = ref_ent["actions"][-1]
                                new_rd = round(float(last_ra.get("duration_sec", 0.0)) + ref_extra, 3)
                                last_ra["duration_sec"] = new_rd
                                if last_ra.get("routes"):
                                    last_ra["routes"][-1]["t"] = new_rd
            elif actions and actions[-1].get("action_id") == "get_tackled":
                v_behavior = state.victim_behaviors.get(actor_id, "ground_freeze")
                if v_behavior == "get_up":
                    # Fall B: Steht auf & spielt weiter -> Idle anfügen.
                    # action_hubs.py fügt automatisch bind_ground_to_idle dazwischen ein!
                    actions.append({
                        "action_id": "idle",
                        "duration_sec": pad_dur,
                        "view": last_view,
                        "loop_allowed": True,
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": pad_dur, "x": 0.0, "y": 0.0}
                        ]
                    })
                else:
                    # Fall A: Spieler scheidet nach dem Tackling aus / bleibt am Boden liegen -> Ground Freeze
                    actions.append({
                        "action_id": "get_tackled",
                        "duration_sec": pad_dur,
                        "view": last_view,
                        "freeze": True,
                        "freeze_frame": 49,
                        "start_frame": 49,
                        "routes": [
                            {"t": 0.0, "x": 0.0, "y": 0.0},
                            {"t": pad_dur, "x": 0.0, "y": 0.0}
                        ]
                    })
            else:
                view_to_idle = last_view
                if finish_result and finish_result.get("is_scissor") and actor_id == shooter:
                    view_to_idle = finish_result.get("pre_scissor_view") or rotate_cam_view("CAM_back", ctx.view_id_str)
                actions.append({
                    "action_id": "idle",
                    "duration_sec": pad_dur,
                    "view": view_to_idle,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": pad_dur, "x": 0.0, "y": 0.0}
                    ]
                })

        eff_club, eff_kit, p_cfg = resolve_primitive_actor_club_and_kit(
            actor_id=actor_id,
            team_roles=actor_team_roles,
            playbook=playbook,
            project_root=project_root,
            default_kit_resolver=_resolve_actor_kit,
        )
        scale_mul = get_player_scale(spawn_pos[1], bg_ctx, player_cfg=p_cfg)

        initial_view = actions[0]["view"] if actions else "CAM_back"
        y_ref = float(spawn_pos[1])
        if ctx.is_front:
            player_z_index = round(2000.0 + y_ref * 0.5, 2)
        else:
            gt = getattr(ctx.pitch, "goal_targets", {})
            far_post_y = min([float(v["y"]) for k, v in gt.items() if "post_goalline" in k] or [825.0])
            player_z_index = round((1500.0 if y_ref < far_post_y else 3200.0) + y_ref * 0.1, 2)
        # Rollen-Hygiene auf Entity-Ebene: ausschließlich der echte Torschütze trägt role == 'striker',
        # vorgeschaltete Pass-/Flankengeber erhalten 'passer', Herausforderer 'defender'.
        if shooter and actor_id == shooter:
            eff_role = "striker"
        elif any(
            getattr(st, "step_type", "") in ("pass", "flank") and resolve_actor_id(st.actor, playbook, "passer") == actor_id
            for st in steps
        ):
            eff_role = "passer"
        elif any(
            getattr(st, "step_type", "") == "aerial_duel" and resolve_actor_id(st.actor, playbook, "passer") == actor_id
            for st in steps
        ):
            eff_role = "creator"
        elif actor_team_roles.get(actor_id) == "defense":
            eff_role = "defender"
        else:
            eff_role = "support"

        tl["entities"].append({
            "entity_id": f"player_{actor_id}",
            "entity_type": "player",
            "player_id": actor_id,
            "role": eff_role,
            "club_id": eff_club,
            "kit_id": eff_kit,
            "view": initial_view,
            "spawn_anchor": None,
            "spawn_offset": {"x": spawn_pos[0], "y": spawn_pos[1]},
            "scale_mul": scale_mul,
            "z_index": player_z_index,
            "use_projection_scale": True,
            "actions": actions
        })

    # Torwart hinzufügen (Paket J2: garantierte Monotonie, kein Rück-Teleport & exakt 1 player_gk!)
    gk_ent_final = finish_result.get("gk_entity") if (finish_result and finish_result.get("gk_entity")) else getattr(state, "first_gk_entity", None)
    if gk_ent_final:
        gk_parry_meta = getattr(state, "gk_parry_meta", None)
        if gk_parry_meta is not None:
            from pipeline.resolvers.gk_resolver import sanitize_gk_entity_timeline
            gk_ent_final = sanitize_gk_entity_timeline(
                gk_ent_final,
                total_duration=total_duration,
                recovery_mode=str(gk_parry_meta.get("recovery_mode", "stay_down")),
                t_parry=gk_parry_meta.get("t_parry"),
                t_next_shot=finish_result.get("t_kick") if finish_result else None,
            )
            if "metadata" not in tl:
                tl["metadata"] = {}

            tl["metadata"]["t_parry"] = gk_parry_meta.get("t_parry")
        if not any(e.get("entity_id") == "player_gk" for e in tl["entities"]):
            tl["entities"].append(gk_ent_final)

    # Ball-Prop hinzufügen (kombiniert die Dribble/Pass-Keys der Kette mit dem Torschuss)
    if finish_result and "ball_props" in finish_result and finish_result["ball_props"]:
        ball_props = finish_result["ball_props"]
        t_kick = finish_result.get("t_kick", 0.0)
        if not finish_result.get("is_deflected"):
            # Vor-Schuss-Segmente filtern
            pre_shot_modes = [m for m in state.mode_timeline if m.get("t_end", 0.0) <= t_kick + 1e-4]

            for prop in ball_props:
                if prop.get("prop_entity_id") == "ball":
                    existing_modes = prop.get("mode_timeline", [])
                    flight_modes = [m for m in existing_modes if m.get("t_start", 0.0) >= t_kick - 1e-4]
                    prop["mode_timeline"] = pre_shot_modes + flight_modes

        tl["props"].extend(ball_props)
        if is_goal:
            scoring_team = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "home")
            scoring_pid = finish_result.get("shooter") or getattr(playbook, "cast", {}).get("striker", "shooter")
            scorer_entity_id = f"player_{scoring_pid}"
            kick_bx = float(finish_result.get("shot_ground_x", finish_result.get("ball_sx", 1280.0)))
            kick_by = float(finish_result.get("shot_ground_y", finish_result.get("ball_sy", 770.0)))
            target_gx = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
            try:
                shot_lx, shot_ly = ctx.pitch.screen_to_logical(kick_bx, kick_by)
                dist_m = round(math.hypot(target_gx - shot_lx, 0.0 - shot_ly), 1)
            except Exception:
                dist_m = 16.0

            is_deflected_shot = bool(finish_result.get("is_deflected") or getattr(playbook, "is_deflected", False) or getattr(playbook, "shot_modifier", "") == "deflected" or finish_result.get("shot_modifier") == "deflected")
            is_rebound_seq = bool(finish_result.get("is_rebound", False) or getattr(state, "is_rebound_sequence", False))

            f_action = str(finish_result.get("action_id") or getattr(step, "action_override", "") or getattr(step, "finish_type", "")).lower()
            if is_deflected_shot:
                finish_lbl = "ABGEFÄLSCHT"
            elif is_rebound_seq:
                finish_lbl = "ABSTAUBER"
            elif (
                "free_kick" in f_action
                or str(getattr(step, "step_type", "")).lower() == "free_kick"
                or str(getattr(playbook, "finish_type", "")).lower() == "free_kick"
            ):
                finish_lbl = "FREISTOSS"
            elif "header" in f_action:
                finish_lbl = "KOPFBALL"
            elif "scissor" in f_action:
                finish_lbl = "SEITFALLZIEHER"
            elif "chip" in f_action or "lob" in f_action or str(finish_result.get("shot_modifier", "")).lower() == "lob" or str(getattr(step, "finish_type", "")).lower() in ("lob", "lob_finish") or str(getattr(step, "finish_trajectory", "")).lower() == "lob":
                finish_lbl = "LUPFER"
            elif "volley" in f_action:
                finish_lbl = "DIREKTABNAHME"
            elif (
                ("tap" in f_action or "square" in str(getattr(playbook, "passer_setup", "")).lower() or getattr(step, "finish_type", "") in ("tap_in", "tapin"))
                and dist_m <= 7.5
            ):
                finish_lbl = "ABSTAUBER"
            elif dist_m >= 22.0:
                finish_lbl = "DISTANZSCHUSS"
            else:
                finish_lbl = "TOR"

            t_post_val = getattr(state, "t_post", None) or finish_result.get("t_post")
            t_deflect_val = finish_result.get("t_deflect")

            tl["goal_event"] = {
                "is_goal": True,
                "t_shot": round(float(t_kick), 3),
                "t_goal": finish_result.get("t_goal", 0.0),
                "t_finish_end": finish_result.get("t_finish_end"),
                "target": finish_result.get("target", "goal_left_corner"),
                "is_rebound": is_rebound_seq,
                "is_deflected": is_deflected_shot,
                "t_post": t_post_val,
                "t_deflect": t_deflect_val,
                "shot_modifier": "deflected" if is_deflected_shot else (finish_result.get("shot_modifier") or getattr(playbook, "shot_modifier", "none")),
                "scoring_team": scoring_team,
                "scorer_id": scorer_entity_id,
                "scoring_player": scoring_pid,
                "distance_m": dist_m,
                "finish_label": finish_lbl,
            }
            if "metadata" not in tl:
                tl["metadata"] = {}

            if t_post_val is not None:
                tl["metadata"]["t_post"] = t_post_val
            if t_deflect_val is not None:
                tl["metadata"]["t_deflect"] = t_deflect_val
                tl["metadata"]["t_wall"] = t_deflect_val
            if "render" in tl:
                tl["render"]["goal_event"] = tl["goal_event"]
    elif state.mode_timeline:
        # Reines Spielzug-Video ohne Abschluss (Passfolge / Dribbling)
        ball_prop = {
            "prop_entity_id": "ball",
            "prop_id": "ball_standard",
            "prop_mode_id": "ball_still",
            "src": "assets/props/ball/ball_standard.png",
            "z_index": Z_BALL if ctx.is_front else 3150.0,
            "use_projection_scale": True,
            "scale_factor": 1.0,
            "mode_timeline": state.mode_timeline
        }
        tl["props"].append(ball_prop)

    tl.setdefault("metadata", {})["step_start_times"] = list(step_start_times)
    tl["metadata"]["camera_steps"] = [
        {
            "t": start,
            "step_type": step.step_type,
            "actor": resolve_actor_id(step.actor, playbook),
            "focus": step.camera_focus or "auto",
            "zoom": step.camera_zoom,
        }
        for start, step in zip(step_start_times, steps)
    ]
    if preflight_warnings:
        tl.setdefault("metadata", {})["preflight_warnings"] = list(preflight_warnings)

    # ── Pro-Abwehr-Regie (`defense_mode == "pro"` mit Keypoint-Triggern) ──────
    _def_mode = str(getattr(playbook, "defense_mode", "auto") or "auto").strip().lower()
    _def_dirs = getattr(playbook, "defense_directives", None) or []
    if _def_mode == "pro" and isinstance(_def_dirs, list) and len(_def_dirs) > 0:
        from pipeline.core.matchday_ssot import get_cached_club_players

        _def_club = str(getattr(playbook, "defending_team", "") or getattr(playbook, "away_team", "") or "").strip().lower()
        _home_c = str(getattr(playbook, "home_team", "") or "").strip().lower()
        _def_kit = (
            str(getattr(playbook, "home_kit", "home") or "home")
            if (_def_club and _home_c and _def_club == _home_c)
            else str(getattr(playbook, "away_kit", "home") or "home")
        )
        _proj_root = Path(__file__).resolve().parents[3]
        _cached_def_pool = get_cached_club_players(_def_club, project_root=_proj_root).get("field") or []
        _used_def_pids = {str(e.get("player_id") or "").lower() for e in tl.get("entities", [])}

        _gx_d = 52.5 if (not ctx.is_front and ctx.is_away_goal) else -52.5
        _dir_d = 1.0 if _gx_d > 0 else -1.0
        _t_goal_d = float((tl.get("goal_event") or {}).get("t_goal") or (total_duration * 0.5))

        # Tiefste Angreifer-Distanz für `offside_line`-Preset ermitteln
        _att_dists_d: List[float] = []
        for _aid_d, _apos_d in state.entity_spawns.items():
            if _aid_d == "gk":
                continue
            try:
                _alx_d, _ = ctx.pitch.screen_to_logical(float(_apos_d[0]), float(_apos_d[1]))
                _gd_d = abs(_gx_d - float(_alx_d))
                if _gd_d >= 3.5:
                    _att_dists_d.append(_gd_d)
            except Exception:
                pass
        _deepest_att_d = min(_att_dists_d) if _att_dists_d else 12.0
        _offside_d = max(4.5, round(_deepest_att_d - 1.2, 2))

        for _d_idx, _d_cfg in enumerate(_def_dirs):
            if not isinstance(_d_cfg, dict):
                continue
            # Cached Verteidiger-ID wählen
            _req_pid = str(_d_cfg.get("player_id") or "").strip().lower()
            if _req_pid and _req_pid in _cached_def_pool and _req_pid not in _used_def_pids:
                _def_pid = _req_pid
            else:
                _avail = [p for p in _cached_def_pool if p not in _used_def_pids] or _cached_def_pool
                _def_pid = _avail[_d_idx % len(_avail)] if _avail else f"pro_def_{_d_idx + 1}"
            _used_def_pids.add(_def_pid)

            _preset = str(_d_cfg.get("preset") or "offside_line").strip().lower()
            _beh = str(_d_cfg.get("behavior") or "passive").strip().lower()
            _tgt_att_key = str(_d_cfg.get("target_attacker") or shooter or "striker").strip().lower()
            _trig_idx = int(_d_cfg.get("trigger_step") or 0)
            if step_start_times:
                _t_trig = float(step_start_times[max(0, min(_trig_idx, len(step_start_times) - 1))])
            else:
                _t_trig = 0.8

            # Ziel-Angreifer-Position in Weltmetern ermitteln
            _tgt_pos_scr = state.entity_positions.get(_tgt_att_key) or state.entity_spawns.get(_tgt_att_key)
            if _tgt_pos_scr is None and shooter:
                _tgt_pos_scr = state.entity_positions.get(shooter) or state.entity_spawns.get(shooter)
            try:
                if _tgt_pos_scr is not None:
                    _tgt_lx, _tgt_ly = ctx.pitch.screen_to_logical(float(_tgt_pos_scr[0]), float(_tgt_pos_scr[1]))
                else:
                    _tgt_lx, _tgt_ly = (_gx_d - _deepest_att_d * _dir_d, 0.0)
            except Exception:
                _tgt_lx, _tgt_ly = (_gx_d - _deepest_att_d * _dir_d, 0.0)

            # Startposition auflösen (explizite start_pos > Preset)
            _sp_raw = _d_cfg.get("start_pos")
            if isinstance(_sp_raw, dict) and "goal_dist_m" in _sp_raw:
                _gd_s = max(4.2, min(48.0, float(_sp_raw.get("goal_dist_m", _offside_d))))
                _lat_s = max(-28.0, min(28.0, float(_sp_raw.get("lateral_m", 0.0))))
                _dlx = round(_gx_d - _gd_s * _dir_d, 2)
                _dly = round(_lat_s * (1.0 if _gx_d < 0 else -1.0), 2)
            elif isinstance(_sp_raw, (list, tuple)) and len(_sp_raw) >= 2:
                _dlx, _dly = float(_sp_raw[0]), float(_sp_raw[1])
            elif _preset == "man_mark":
                _dlx = round(_tgt_lx + 1.45 * _dir_d, 2)
                _dly = round(_tgt_ly + (1.45 if (_d_idx % 2 == 0) else -1.45), 2)
            elif _preset == "dm_zone":
                _dm_d = max(18.0, _deepest_att_d + 5.0)
                _dlx = round(_gx_d - _dm_d * _dir_d, 2)
                _dly = round((-2.5 + 2.5 * _d_idx), 2)
            else:
                # offside_line
                _dlx = round(_gx_d - _offside_d * _dir_d, 2)
                _dly = round((-4.0 + 3.2 * _d_idx), 2)

            _dsx, _dsy = ctx.pitch.logical_to_screen(_dlx, _dly)
            _d_scale = get_player_scale(_dsy, ctx.bg_ctx)
            _d_view_idle = "CAM_front" if ctx.is_front else ("CAM_side_left" if _gx_d > 0 else "CAM_side_right")

            # Zielpunkt & Aktion nach Verhalten + Keypoint-Trigger bauen
            _d_acts: List[Dict[str, Any]] = []
            _cur_t_d = 0.0

            if _beh in ("mark_tight", "eng_am_gegner", "tackle", "graetsche", "block", "schussblock"):
                # Zielpunkt 1.55 m vom Ziel-Angreifer (Anti-Overlap >= 1.4 m!)
                _vx_m = float(_tgt_lx) - _dlx
                _vy_m = float(_tgt_ly) - _dly
                _vlen_m = math.hypot(_vx_m, _vy_m)
                _stop_gap = 1.55
                if _vlen_m > _stop_gap + 0.15:
                    _end_lx = round(_dlx + (_vx_m / _vlen_m) * (_vlen_m - _stop_gap), 2)
                    _end_ly = round(_dly + (_vy_m / _vlen_m) * (_vlen_m - _stop_gap), 2)
                else:
                    _end_lx, _end_ly = _dlx, _dly
                _esx, _esy = ctx.pitch.logical_to_screen(_end_lx, _end_ly)
                _dx_scr = round(float(_esx) - float(_dsx), 2)
                _dy_scr = round(float(_esy) - float(_dsy), 2)
                _run_view = resolve_actor_view_from_vectors((float(_dsx), float(_dsy)), (float(_esx), float(_esy)), camera_view=view_id_str, fallback_view=_d_view_idle) or _d_view_idle

                _act_trigger_t = round(max(0.15, _t_trig), 3)
                _run_dur_d = round(min(1.2, max(0.35, _act_trigger_t)), 3)
                _pre_idle = round(max(0.0, _act_trigger_t - _run_dur_d), 3)
                if _pre_idle >= 0.08:
                    _d_acts.append({
                        "action_id": "idle",
                        "duration_sec": _pre_idle,
                        "view": _d_view_idle,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _pre_idle, "x": 0.0, "y": 0.0}],
                    })
                    _cur_t_d += _pre_idle

                if math.hypot(_dx_scr, _dy_scr) > 6.0:
                    _d_acts.append({
                        "action_id": "fast_run",
                        "duration_sec": _run_dur_d,
                        "view": _run_view,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _run_dur_d, "x": _dx_scr, "y": _dy_scr}],
                    })
                    _cur_t_d += _run_dur_d

                if _beh in ("tackle", "graetsche"):
                    # Weg B: Aktive Tackles laufen exklusiv über `tackle`-Steps; legacy directive fällt auf Jockeying zurück.
                    _jock_dur = get_action_duration("jockey_defend", 0.9)
                    _d_acts.append({
                        "action_id": "jockey_defend",
                        "duration_sec": _jock_dur,
                        "view": _run_view,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _jock_dur, "x": 0.0, "y": 0.0}],
                    })
                    _cur_t_d += _jock_dur
                elif _beh in ("block", "schussblock"):
                    _blk_dur = get_action_duration("jump_block", 1.0)
                    _d_acts.append({
                        "action_id": "jump_block",
                        "duration_sec": _blk_dur,
                        "view": _d_view_idle,
                        "loop_allowed": False,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _blk_dur, "x": 0.0, "y": 0.0}],
                    })
                    _cur_t_d += _blk_dur
                else:
                    # mark_tight -> jockey_defend
                    _jock_dur = round(max(0.6, min(1.8, _t_goal_d - _cur_t_d)), 3)
                    _d_acts.append({
                        "action_id": "jockey_defend",
                        "duration_sec": _jock_dur,
                        "view": _d_view_idle,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _jock_dur, "x": 0.0, "y": 0.0}],
                    })
                    _cur_t_d += _jock_dur
            else:
                # passive / Raumdeckung
                _hold_d = round(max(0.4, min(total_duration * 0.5, _t_trig + 0.5)), 3)
                _d_acts.append({
                    "action_id": "idle",
                    "duration_sec": _hold_d,
                    "view": _d_view_idle,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _hold_d, "x": 0.0, "y": 0.0}],
                })
                _cur_t_d += _hold_d

            _rem_d = round(total_duration - _cur_t_d, 3)
            if _rem_d > 0.05:
                _end_act = "disappointed" if is_goal else "idle"
                _d_acts.append({
                    "action_id": _end_act,
                    "duration_sec": _rem_d,
                    "view": _d_view_idle,
                    "loop_allowed": (_end_act == "idle"),
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _rem_d, "x": 0.0, "y": 0.0}],
                })

            tl["entities"].append({
                "entity_id": f"player_pro_def_{_d_idx + 1}",
                "entity_type": "player",
                "role": "pro_defender",
                "player_id": _def_pid,
                "club_id": _def_club,
                "kit_id": _def_kit,
                "view": _d_view_idle,
                "spawn_offset": {"x": round(float(_dsx), 2), "y": round(float(_dsy), 2)},
                "scale_mul": round(float(_d_scale), 4),
                "z_index": round(2000.0 + float(_dsy) * 0.5, 2),
                "use_projection_scale": True,
                "defense_directive": {
                    "preset": _preset,
                    "behavior": _beh,
                    "trigger_step": _trig_idx,
                    "trigger_t": round(float(_t_trig), 3),
                    "target_attacker": _tgt_att_key,
                },
                "actions": _d_acts,
            })
        tl.setdefault("metadata", {})["defense_mode"] = "pro"

    # ── Weg B: Deterministische Abwehr-Verhaltensmodelle (Restverteidigung) ──
    _explicit_fields = getattr(playbook, "model_fields_set", set()) or set()
    # Attach SSOT dead-ball wall entities (if any) before defense chain generation so _used_pids excludes them
    if state.wall_entities:
        tl["entities"].extend(state.wall_entities)

    _def_model = getattr(playbook, "defense_behavior_model", None)
    _def_offset_m = float(getattr(playbook, "defense_line_offset_m", 0.0) or 0.0)
    _should_run_defense_model = (
        _def_model is not None
        and str(_def_model).strip().lower() != "none"
        and "defense_behavior_model" in _explicit_fields
    )
    if _should_run_defense_model:
        from pipeline.resolvers.defense_behavior import build_defense_behavior_entities
        from pipeline.core.common import load_json
        _used_pids = {
            str(e.get("player_id") or "").strip().lower()
            for e in tl.get("entities", [])
            if e.get("player_id")
        }
        for _w_id, _l_id in (state.tackle_opponents or []):
            if _w_id:
                _used_pids.add(str(_w_id).strip().lower())
            if _l_id:
                _used_pids.add(str(_l_id).strip().lower())
        _db_home_c = str(getattr(playbook, "home_team", "") or "").strip().lower()
        _db_away_c = str(getattr(playbook, "away_team", "") or "").strip().lower()
        _db_atk_c = str(getattr(playbook, "attacking_team", "") or _db_home_c or "").strip().lower()
        _db_club = str(getattr(playbook, "defending_team", "") or "").strip().lower()
        if not _db_club or (_db_atk_c and _db_club == _db_atk_c):
            _db_club = _db_away_c if (_db_atk_c == _db_home_c and _db_away_c) else (_db_home_c or _db_away_c)
        _db_kit = (
            str(getattr(playbook, "home_kit", "home") or "home")
            if (_db_club and _db_home_c and _db_club == _db_home_c)
            else str(getattr(playbook, "away_kit", "away") or "away")
        )
        if _db_club and not (project_root / "assets" / "actions_stylized" / _db_club / _db_kit).exists():
            if (project_root / "assets" / "actions_stylized" / _db_club / "home").exists():
                _db_kit = "home"
        _def_club_cfg_path = project_root / "config" / "clubs" / f"{_db_club}.json"
        _def_pool: List[str] = []
        if _def_club_cfg_path.exists():
            try:
                _def_cfg = load_json(_def_club_cfg_path)
                _sq = _def_cfg.get("squad") or {}
                for _grp in ("defense", "midfield", "attack"):
                    for _p in (_sq.get(_grp) or []):
                        if isinstance(_p, str) and _p not in _def_pool:
                            _def_pool.append(_p)
                for _p in (_def_cfg.get("core_15") or []):
                    if isinstance(_p, str) and _p not in _def_pool:
                        _def_pool.append(_p)
            except Exception:
                pass
        _ball_kfs: List[Dict[str, Any]] = []
        for _pr in tl.get("props", []):
            if _pr.get("prop_entity_id") == "ball":
                for _seg in (_pr.get("mode_timeline") or []):
                    _seg_t0 = float(_seg.get("t_start", 0.0))
                    for _bk in ((_seg.get("anim") or {}).get("pos") or []):
                        _ball_kfs.append({
                            "t": round(_seg_t0 + float(_bk.get("t", 0.0)), 3),
                            "x": float(_bk["x"]),
                            "y": float(_bk["y"]),
                        })
        _eff_db_goal_x = -52.5 if ctx.is_front else (52.5 if is_away_goal else -52.5)
        _shot_corridor_w = None
        if shooter and shooter in state.entity_spawns:
            _sh_sx, _sh_sy = state.entity_spawns[shooter]
            _sh_lx, _sh_ly = pitch.screen_to_logical(float(_sh_sx), float(_sh_sy))
            _shot_corridor_w = ((float(_sh_lx), float(_sh_ly)), (_eff_db_goal_x, 0.0))
        _starts_with_corner = bool(steps) and (
            steps[0].step_type == "corner_kick"
            or getattr(steps[0], "set_piece_type", None) == "corner"
        )
        _eff_def_model = "corner_box_defense" if (_starts_with_corner and str(_def_model).strip().lower() != "none") else str(_def_model)
        _t_kick_def = 0.0
        if state.free_kick_deadball_info is not None:
            _t_kick_def = float(state.free_kick_deadball_info.get("t_kick", 0.733))
        elif _starts_with_corner:
            _t_kick_def = 0.95
            for _pr in tl.get("props", []):
                if _pr.get("prop_entity_id") == "ball":
                    _segs = _pr.get("mode_timeline") or []
                    for _seg in _segs:
                        _pts = (_seg.get("anim") or {}).get("pos") or []
                        if len(_pts) >= 2:
                            _dx0 = abs(float(_pts[-1]["x"]) - float(_pts[0]["x"]))
                            _dy0 = abs(float(_pts[-1]["y"]) - float(_pts[0]["y"]))
                            if math.hypot(_dx0, _dy0) > 40.0:
                                _t_kick_def = round(float(_seg.get("t_start", 0.95)), 3)
                                break
        _t_goal_def = (
            float(finish_result["t_goal"])
            if (
                isinstance(finish_result, dict)
                and finish_result.get("t_goal")
                and (finish_result.get("is_goal") or finish_result.get("outcome") == "gk_catch")
            )
            else None
        )
        _def_chain_entities = build_defense_behavior_entities(
            model=_eff_def_model,
            line_offset_m=_def_offset_m,
            pitch=pitch,
            ball_keyframes=_ball_kfs,
            duration_sec=total_duration,
            defending_club=_db_club,
            defending_kit=_db_kit,
            used_player_ids=_used_pids,
            candidate_pool=_def_pool,
            goal_x=_eff_db_goal_x,
            is_front=ctx.is_front,
            view_id=view_id_str,
            shot_corridor_world=_shot_corridor_w,
            t_kick=_t_kick_def,
            t_goal=_t_goal_def,
            corner_side=getattr(steps[0], "corner_side", None) if _starts_with_corner else None,
        )
        tl["entities"].extend(_def_chain_entities)

        # Eigenständige Attacking-Support-Bots bei Ecken (3-4 gestaffelte Off-Ball-Angreifer)
        if _starts_with_corner and _db_atk_c:
            from pipeline.resolvers.attack_support import build_corner_attack_support_entities
            _atk_kit = (
                str(getattr(playbook, "home_kit", "home") or "home")
                if (_db_home_c and _db_atk_c == _db_home_c)
                else str(getattr(playbook, "away_kit", "away") or "away")
            )
            if not (project_root / "assets" / "actions_stylized" / _db_atk_c / _atk_kit).exists():
                if (project_root / "assets" / "actions_stylized" / _db_atk_c / "home").exists():
                    _atk_kit = "home"
            _atk_club_cfg_path = project_root / "config" / "clubs" / f"{_db_atk_c}.json"
            _atk_pool: List[str] = []
            _atk_gk_ids: set[str] = set()
            if _atk_club_cfg_path.exists():
                try:
                    _atk_cfg = load_json(_atk_club_cfg_path)
                    _asq = _atk_cfg.get("squad") or {}
                    for _g in (_asq.get("gk") or _asq.get("goalkeeper") or []):
                        if isinstance(_g, str):
                            _atk_gk_ids.add(_g.strip().lower())
                    for _grp in ("attack", "midfield", "defense"):
                        for _p in (_asq.get(_grp) or []):
                            if isinstance(_p, str) and _p.strip().lower() not in _atk_gk_ids and _p not in _atk_pool:
                                _atk_pool.append(_p)
                    for _p in (_atk_cfg.get("core_15") or []):
                        if isinstance(_p, str) and _p.strip().lower() not in _atk_gk_ids and _p not in _atk_pool:
                            _atk_pool.append(_p)
                except Exception:
                    pass
            _used_all_pids = {
                str(e.get("player_id") or "").strip().lower()
                for e in tl.get("entities", [])
                if e.get("player_id")
            } | _atk_gk_ids
            _existing_w_pts: List[Tuple[float, float]] = []
            for _ex_e in tl.get("entities", []):
                _sp = _ex_e.get("spawn_offset")
                if isinstance(_sp, dict) and "x" in _sp and "y" in _sp:
                    try:
                        _ex_lx, _ex_ly = pitch.screen_to_logical(float(_sp["x"]), float(_sp["y"]))
                        _existing_w_pts.append((float(_ex_lx), float(_ex_ly)))
                    except Exception:
                        pass
            _atk_support_entities = build_corner_attack_support_entities(
                pitch=pitch,
                ball_keyframes=_ball_kfs,
                duration_sec=total_duration,
                attacking_club=_db_atk_c,
                attacking_kit=_atk_kit,
                used_player_ids=_used_all_pids,
                candidate_pool=_atk_pool,
                existing_world_positions=_existing_w_pts,
                goal_x=_eff_db_goal_x,
                is_front=ctx.is_front,
                shot_corridor_world=_shot_corridor_w,
                t_kick=_t_kick_def,
                t_goal=_t_goal_def,
                corner_side=getattr(steps[0], "corner_side", None),
            )
            tl["entities"].extend(_atk_support_entities)

    # ── SSOT Free-Kick 9.15m Gegner-Schutz & Attacking-Support-Bots ──────────
    if state.free_kick_deadball_info is not None:
        from pipeline.core.common import load_json
        _fk_info = state.free_kick_deadball_info
        _fk_pos = _fk_info["fk_pos"]
        _fk_t_kick = float(_fk_info.get("t_kick", 0.733))
        _fk_t_goal = _fk_info.get("t_goal")
        if _fk_t_goal is None and isinstance(finish_result, dict) and finish_result.get("is_goal"):
            _fk_t_goal = float(finish_result.get("t_goal", 0.0) or 0.0)
        _fk_is_goal = bool(_fk_info.get("is_goal") or (isinstance(finish_result, dict) and finish_result.get("is_goal")))

        _fk_home_c = str(getattr(playbook, "home_team", "") or "").strip().lower()
        _fk_away_c = str(getattr(playbook, "away_team", "") or "").strip().lower()
        _fk_atk_c = str(getattr(playbook, "attacking_team", "") or _fk_home_c or "").strip().lower()
        _fk_def_c = str(getattr(playbook, "defending_team", "") or "").strip().lower()
        if not _fk_def_c or (_fk_atk_c and _fk_def_c == _fk_atk_c):
            _fk_def_c = _fk_away_c if (_fk_atk_c == _fk_home_c and _fk_away_c) else (_fk_home_c or _fk_away_c)

        # Store metadata so post-ambient passes (open_play_resolver) enforce the same 9.15m rule
        tl.setdefault("metadata", {})["free_kick_deadball"] = {
            "fk_pos": [float(_fk_pos[0]), float(_fk_pos[1])],
            "t_kick": round(_fk_t_kick, 3),
            "defending_club": _fk_def_c,
            "attacking_club": _fk_atk_c,
        }

        # 1. Hard 9.15m clearance for all non-wall defending outfield players before t_kick
        enforce_free_kick_915m_clearance(
            tl.get("entities", []),
            fk_pos=_fk_pos,
            t_kick=_fk_t_kick,
            defending_club=_fk_def_c,
            pitch=pitch,
        )

        # 2. Auto-spawn 3-4 attacking support bots if fewer than 4 attacking outfield entities exist
        _existing_atk_outfield = [
            e for e in tl.get("entities", [])
            if str(e.get("club_id") or e.get("club") or "").strip().lower() == _fk_atk_c
            and str(e.get("entity_id") or "") != "player_gk"
            and str(e.get("role") or "").lower() != "gk"
            and not e.get("is_wall")
        ]
        if _fk_atk_c and len(_existing_atk_outfield) < 4:
            _need_bots = max(3, 4 - len(_existing_atk_outfield))
            _fk_atk_kit = (
                str(getattr(playbook, "home_kit", "home") or "home")
                if (_fk_home_c and _fk_atk_c == _fk_home_c)
                else str(getattr(playbook, "away_kit", "away") or "away")
            )
            if not (project_root / "assets" / "actions_stylized" / _fk_atk_c / _fk_atk_kit).exists():
                if (project_root / "assets" / "actions_stylized" / _fk_atk_c / "home").exists():
                    _fk_atk_kit = "home"
            _fk_atk_pool: List[str] = []
            _fk_atk_gks: set[str] = set()
            _fk_cfg_path = project_root / "config" / "clubs" / f"{_fk_atk_c}.json"
            if _fk_cfg_path.exists():
                try:
                    _fc = load_json(_fk_cfg_path)
                    _sq = _fc.get("squad") or {}
                    for _g in (_sq.get("gk") or _sq.get("goalkeeper") or []):
                        if isinstance(_g, str):
                            _fk_atk_gks.add(_g.strip().lower())
                    for _grp in ("attack", "midfield", "defense"):
                        for _p in (_sq.get(_grp) or []):
                            if isinstance(_p, str) and _p.strip().lower() not in _fk_atk_gks and _p not in _fk_atk_pool:
                                _fk_atk_pool.append(_p)
                    for _p in (_fc.get("core_15") or []):
                        if isinstance(_p, str) and _p.strip().lower() not in _fk_atk_gks and _p not in _fk_atk_pool:
                            _fk_atk_pool.append(_p)
                except Exception:
                    pass
            _fk_used_pids = {
                str(e.get("player_id") or "").strip().lower()
                for e in tl.get("entities", [])
                if e.get("player_id")
            } | _fk_atk_gks
            _fk_atk_bots = _build_free_kick_attack_support_entities(
                pitch=pitch,
                fk_pos=_fk_pos,
                t_kick=_fk_t_kick,
                t_goal=_fk_t_goal,
                is_goal=_fk_is_goal,
                total_duration=total_duration,
                attacking_club=_fk_atk_c,
                attacking_kit=_fk_atk_kit,
                used_player_ids=_fk_used_pids,
                candidate_pool=_fk_atk_pool,
                existing_entities=tl.get("entities", []),
                goal_x=(-52.5 if ctx.is_front else (52.5 if is_away_goal else -52.5)),
                view_id=view_id_str,
                use_eight_way=is_eight_way_active(ctx),
                count=_need_bots,
            )
            tl["entities"].extend(_fk_atk_bots)

    # Kamera-Regie (Dynamisches 9:16 Framing)
    is_side_view = ("side" in str(view_id_str).lower())
    timing_cfg = load_open_play_timing(project_root)
    _open_play_cam = timing_cfg.get("camera", {})

    if is_side_view:
        def_zoom = float(_open_play_cam.get("default_zoom_side_view_9_16", 1.15))
    else:
        def_zoom = float(_open_play_cam.get("default_zoom_9_16", 1.15))

    raw_zoom = getattr(playbook, "zoom_strength", None)
    if raw_zoom is not None and float(raw_zoom) > 0.0:
        user_zoom = float(raw_zoom)
        if abs(user_zoom - 1.25) < 0.01 or abs(user_zoom - 1.70) < 0.01 or abs(user_zoom - 1.75) < 0.01:
            user_zoom = def_zoom
    else:
        user_zoom = def_zoom

    cam_mode = getattr(playbook, "camera_mode", "dynamic").lower()
    tl["camera_mode"] = cam_mode

    aspect_ratio_val = getattr(playbook, "aspect_ratio", "9:16")
    canvas_w = float((bg_ctx.get("canvas") or {}).get("w", 2560.0))
    canvas_h = float((bg_ctx.get("canvas") or {}).get("h", 1440.0))

    from pipeline.playbook_helpers import (
        build_celebration_camera_keyframes,
        clamp_camera_center_to_canvas,
    )

    if aspect_ratio_val == "16:9":
        if is_goal and finish_result and cam_mode != "static":
            t_g_16 = float(finish_result.get("t_goal", 1.5))
            target_ent_16 = f"player_{shooter}" if shooter else "player_gk"
            celeb_kfs_16 = build_celebration_camera_keyframes(
                t_goal=t_g_16,
                total_duration=total_duration,
                impact_cam_x=canvas_w / 2.0,
                impact_cam_y=canvas_h / 2.0,
                impact_zoom=1.0,
                target_entity=target_ent_16,
                timeline=tl,
                aspect_ratio="16:9",
                is_side_view=is_side_view,
                user_zoom=1.0,
                celeb_run_dx=celeb_run_vec[0],
                celeb_run_dy=celeb_run_vec[1],
                canvas_w=canvas_w,
                canvas_h=canvas_h,
            )
            cam_16 = [{"t": 0.0, "x": canvas_w / 2.0, "y": canvas_h / 2.0, "zoom": 1.0, "ease": "linear"}] + celeb_kfs_16
            seen_t16 = set()
            uniq_16 = []
            for kf in cam_16:
                if kf["t"] not in seen_t16:
                    seen_t16.add(kf["t"])
                    uniq_16.append(kf)
            uniq_16.sort(key=lambda k: k["t"])
            tl["camera_track"] = uniq_16
            tl["compensate_target_depth"] = True
        else:
            tl.pop("camera_track", None)
            tl["compensate_target_depth"] = False
    elif cam_mode == "static":
        tl["compensate_target_depth"] = False
        tl["camera_track"] = [
            {"t": 0.0, "x": 1280.0, "y": 720.0, "zoom": round(user_zoom, 2), "ease": "linear"},
            {"t": round(total_duration, 2), "x": 1280.0, "y": 720.0, "zoom": round(user_zoom, 2), "ease": "linear"},
        ]
    else:
        # Dynamisches Kamera-Tracking entlang der Spielzug-Stationen + Dead-Ball 3-Phasen-Abschlussregie
        cam_track = []
        t_k_val = float(finish_result.get("t_kick", 0.0)) if finish_result else None

        is_away_cam = bool(
            getattr(ctx, "is_away_goal", False)
            or getattr(pitch, "is_away", False)
            or (finish_result and finish_result.get("ball_tx", 0.0) > 1280.0)
        )
        gt = getattr(pitch, "goal_targets", {})
        lp = gt.get("left_post_goalline", {})
        rp = gt.get("right_post_goalline", {})
        if lp and rp and "x" in lp and "x" in rp:
            goal_x_side = (float(lp["x"]) + float(rp["x"])) / 2.0
            goal_y_side = (float(lp["y"]) + float(rp["y"])) / 2.0
        else:
            goal_x_side = 2145.5 if is_away_cam else 413.5
            goal_y_side = 863.5

        goal_center_x = (
            float(pitch.goal_targets.get("goal_middle", {}).get("x", 1258.4))
            if hasattr(pitch, "goal_targets")
            else 1258.4
        )

        kick_bx_ref = float(finish_result.get("ball_sx", 1280.0)) if finish_result else 1280.0
        kick_by_ref = float(finish_result.get("ball_sy", 770.0)) if finish_result else 770.0
        is_portrait_cam = "9:16" in str(aspect_ratio_val)

        # Paket I2.5: Ersten echten Ballbesitzer / Pass- bzw. Flankenursprung aus dem frühesten
        # Ball-Event (mode_timeline) bzw. frühesten Pass/Flank-Step ermitteln — NICHT blind tracks[0]!
        pass_origin_x: Optional[float] = None
        pass_origin_y: Optional[float] = None
        first_flight_t: Optional[float] = None
        max_pre_shot_seg_dist = 0.0

        pre_shot_segs = []
        for seg in state.mode_timeline:
            t_s = float(seg.get("t_start", 0.0))
            if t_k_val is not None and t_s >= t_k_val - 0.02:
                continue
            anim_pos = seg.get("anim", {}).get("pos", [])
            if not anim_pos:
                continue
            pre_shot_segs.append(seg)
            if pass_origin_x is None:
                pass_origin_x = float(anim_pos[0]["x"])
                pass_origin_y = float(anim_pos[0]["y"])
            if len(anim_pos) >= 2:
                seg_d = math.hypot(
                    float(anim_pos[-1]["x"]) - float(anim_pos[0]["x"]),
                    float(anim_pos[-1]["y"]) - float(anim_pos[0]["y"]),
                )
                if seg_d > max_pre_shot_seg_dist:
                    max_pre_shot_seg_dist = seg_d
                if first_flight_t is None and str(seg.get("prop_mode_id", "")) == "ball_flight" and seg_d > 60.0:
                    first_flight_t = t_s

        # Fallback, falls erster Passgeber direkt aus dem frühesten Pass/Flank-Step stammt
        first_pass_step = next((s for s in steps if s.step_type in ("pass", "flank")), None)
        passer_spawn_x: Optional[float] = None
        passer_spawn_y: Optional[float] = None
        if first_pass_step is not None and first_pass_step.start_pos is not None:
            p_sx, p_sy = resolve_pos_to_screen(first_pass_step.start_pos, pitch, (pass_origin_x or 1280.0, 900.0))
            passer_spawn_x = float(p_sx)
            passer_spawn_y = float(p_sy)
        else:
            passer_actor = getattr(playbook.cast, "passer", None) if hasattr(playbook, "cast") else None
            for e in tl.get("entities", []):
                if passer_actor and passer_actor in e.get("entity_id", ""):
                    sp = e.get("spawn_offset")
                    if sp and "x" in sp:
                        passer_spawn_x = float(sp["x"])
                        break

        pre_shot_span_px = (
            math.hypot(kick_bx_ref - pass_origin_x, kick_by_ref - (pass_origin_y or kick_by_ref))
            if pass_origin_x is not None
            else 0.0
        )
        max_pre_shot_dx = max(
            (
                abs(float(s["anim"]["pos"][-1]["x"]) - float(s["anim"]["pos"][0]["x"]))
                for s in pre_shot_segs
                if len(s.get("anim", {}).get("pos", [])) >= 2
            ),
            default=0.0,
        )
        pre_shot_dx_span = abs(kick_bx_ref - pass_origin_x) if pass_origin_x is not None else 0.0
        wide_pass_dx = max(max_pre_shot_dx, pre_shot_dx_span)
        is_long_buildup = (max_pre_shot_seg_dist > 320.0) or (pre_shot_span_px > 320.0)

        # Paket I2.5 + Front-View Auto-Zoom:
        # - side_view 9:16: offener Start-Zoom (1.00-1.12) bei langen Pässen/Flanken.
        # - front_view: bei weiten Quer-/Flankenpässen (> 600 px) dynamisch auf 1.16-1.35 öffnen
        #   und bei sehr weiten Flanken (> 900 px) weich bis 1.00 öffnen (<= 1.08 ab 1000 px),
        #   damit Passgeber auf dem Flügel & Zielspieler im Strafraum ohne Zwischenschwenk im Frame bleiben.
        if is_side_view and is_portrait_cam and is_long_buildup:
            buildup_zoom = round(max(1.0, min(user_zoom, 1.04)), 2)
        elif is_side_view and is_portrait_cam and first_pass_step is not None and user_zoom > 1.20:
            buildup_zoom = round(min(user_zoom, 1.12), 2)
        elif (not is_side_view) and wide_pass_dx > 600.0 and user_zoom > 1.00:
            if wide_pass_dx <= 900.0:
                target_wide_zoom = 1.35 - 0.19 * ((wide_pass_dx - 600.0) / 300.0)
            else:
                target_wide_zoom = max(1.00, 1.16 - 0.16 * ((wide_pass_dx - 900.0) / 200.0))
            buildup_zoom = round(min(user_zoom, target_wide_zoom), 2)
        else:
            buildup_zoom = round(user_zoom, 2)

        def _compute_side_ball_first_cam(
            bx_v: float,
            by_v: float,
            z_v: float,
            look_x: float,
            look_y: float,
            margin_px: float = 125.0,
        ) -> Tuple[float, float]:
            r_half_s = (((canvas_h * (9.0 / 16.0)) if is_portrait_cam else canvas_w) / max(0.5, z_v)) / 2.0
            smart_cx, smart_cy = calculate_smart_camera_framing(
                ball_x=bx_v,
                ball_y=by_v,
                target_x=look_x,
                target_y=look_y,
                shooter_spawn_x=bx_v,
                shooter_spawn_y=by_v,
                zoom=z_v,
                bg_ctx=bg_ctx,
                cam_cfg=_open_play_cam,
                aspect_ratio=aspect_ratio_val,
                is_side_view=True,
            )
            # Ball/Passgeber MUSS mit Randpuffer im 9:16-Viewport bleiben — niemals Richtung Tor abschneiden!
            eff_margin = min(margin_px, max(45.0, r_half_s * 0.35))
            cam_x_v = float(smart_cx)
            if bx_v > cam_x_v + r_half_s - eff_margin:
                cam_x_v = bx_v + eff_margin - r_half_s
            elif bx_v < cam_x_v - r_half_s + eff_margin:
                cam_x_v = bx_v - eff_margin + r_half_s
            return clamp_camera_center_to_canvas(
                cam_x_v, smart_cy, z_v, aspect_ratio=aspect_ratio_val, canvas_w=canvas_w, canvas_h=canvas_h
            )

        def _compute_front_ball_first_cam(
            bx_v: float,
            z_v: float,
            by_v: Optional[float] = None,
            margin_px: float = 125.0,
        ) -> Tuple[float, float]:
            half_vis_w = (((canvas_h * (9.0 / 16.0)) if is_portrait_cam else canvas_w) / max(0.5, z_v)) / 2.0
            offset_ratio = float(_open_play_cam.get("front_ball_goal_offset_ratio", 0.50))
            front_mid_x = bx_v * (1.0 - offset_ratio) + goal_center_x * offset_ratio
            front_cam_x = front_mid_x
            if bx_v > front_cam_x + half_vis_w - margin_px:
                front_cam_x = bx_v + margin_px - half_vis_w
            elif bx_v < front_cam_x - half_vis_w + margin_px:
                front_cam_x = bx_v - margin_px + half_vis_w
            ref_passer_x = pass_origin_x if pass_origin_x is not None else passer_spawn_x
            if ref_passer_x is not None and abs(bx_v - ref_passer_x) <= max(0.0, 2.0 * half_vis_w - 2.0 * margin_px):
                if ref_passer_x > goal_center_x:
                    front_cam_x = max(ref_passer_x + 100.0 - half_vis_w, front_cam_x)
                else:
                    front_cam_x = min(ref_passer_x - 100.0 + half_vis_w, front_cam_x)
            front_cam_x = max(half_vis_w, min(canvas_w - half_vis_w, front_cam_x))
            base_y = float(_open_play_cam.get("front_view_center_y", 685.0))
            if by_v is not None:
                # Vertikales Tracking in front_view weich mit der aktuellen Ball-/Akteurs-ground_y
                # mitführen (clamped auf den sichtbaren Rasenbereich 685..1120 + Canvas-Grenzen).
                raw_y = base_y + (float(by_v) - base_y) * 0.72
                raw_y = max(base_y, min(1120.0, raw_y))
                front_cam_x, front_cam_y = clamp_camera_center_to_canvas(
                    front_cam_x,
                    raw_y,
                    z_v,
                    aspect_ratio=aspect_ratio_val,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                )
            else:
                front_cam_y = base_y
            return round(front_cam_x, 1), round(front_cam_y, 1)

        # 1. Ball-First-Start bei t=0.0 (und bis zum ersten Abspiel) fixieren
        if pass_origin_x is not None and pass_origin_y is not None:
            if is_side_view:
                sx0, sy0 = _compute_side_ball_first_cam(
                    pass_origin_x,
                    pass_origin_y,
                    buildup_zoom,
                    look_x=(
                        passer_spawn_x
                        if passer_spawn_x is not None and not is_long_buildup
                        else (kick_bx_ref if is_long_buildup else goal_x_side)
                    ),
                    look_y=(
                        passer_spawn_y
                        if passer_spawn_y is not None and not is_long_buildup
                        else (kick_by_ref if is_long_buildup else goal_y_side)
                    ),
                    margin_px=130.0,
                )
                if passer_spawn_x is not None and passer_spawn_y is not None:
                    sx0, sy0 = clamp_camera_center_to_canvas(
                        passer_spawn_x,
                        passer_spawn_y,
                        buildup_zoom,
                        aspect_ratio=aspect_ratio_val,
                        canvas_w=canvas_w,
                        canvas_h=canvas_h,
                    )
                cam_track.append({
                    "t": 0.0,
                    "x": sx0,
                    "y": sy0,
                    "zoom": buildup_zoom,
                    "ease": "ease_in_out",
                    "pin_camera": True,
                })
                if first_flight_t is not None and 0.05 < first_flight_t < ((t_k_val - 0.05) if t_k_val is not None else 999.0):
                    cam_track.append({
                        "t": round(first_flight_t, 3),
                        "x": sx0,
                        "y": sy0,
                        "zoom": buildup_zoom,
                        "ease": "ease_in_out",
                        "pin_camera": True,
                    })
            else:
                front_start_y = passer_spawn_y if passer_spawn_y is not None else pass_origin_y
                fx0, fy0 = _compute_front_ball_first_cam(
                    pass_origin_x, buildup_zoom, by_v=front_start_y, margin_px=130.0
                )
                cam_track.append({
                    "t": 0.0,
                    "x": fx0,
                    "y": fy0,
                    "zoom": buildup_zoom,
                    "ease": "ease_in_out",
                    "pin_camera": True,
                })

        # 2. Sanfter Schwenk entlang der Aufbau-/Flugparabel-Segmente bis zum Schusskontakt
        for seg in pre_shot_segs:
            t_s = float(seg.get("t_start", 0.0))
            t_e = float(seg.get("t_end", t_s))
            anim_pos = seg.get("anim", {}).get("pos", [])
            if not anim_pos:
                continue
            seg_dist = (
                math.hypot(float(anim_pos[-1]["x"]) - float(anim_pos[0]["x"]), float(anim_pos[-1]["y"]) - float(anim_pos[0]["y"]))
                if len(anim_pos) >= 2
                else 0.0
            )

            # Bei langen Pässen/Flanken mehrere Punkte auf der Flugkurve sampeln für weiches Mitführen
            if str(seg.get("prop_mode_id", "")) == "ball_flight" and len(anim_pos) >= 3 and seg_dist > 100.0:
                sample_fracs = (0.33, 0.67, 1.0) if seg_dist > 260.0 else (0.5, 1.0)
                for frac in sample_fracs:
                    k_idx = min(len(anim_pos) - 1, max(1, int(round(frac * (len(anim_pos) - 1)))))
                    kf_p = anim_pos[k_idx]
                    t_kf = round(t_s + float(kf_p.get("t", frac * max(0.0, t_e - t_s))), 3)
                    if t_k_val is not None and t_kf >= t_k_val - 0.04:
                        continue
                    bx, by = float(kf_p["x"]), float(kf_p["y"])
                    zoom_progress = (
                        max(0.0, min(1.0, t_kf / t_k_val))
                        if t_k_val is not None and t_k_val > 0.0
                        else frac
                    )
                    z_interp = round(buildup_zoom + (user_zoom - buildup_zoom) * zoom_progress, 2)
                    if is_side_view:
                        cx_f, cy_f = _compute_side_ball_first_cam(bx, by, z_interp, goal_x_side, goal_y_side, margin_px=115.0)
                        cam_track.append({
                            "t": t_kf,
                            "x": cx_f,
                            "y": cy_f,
                            "zoom": z_interp,
                            "ease": "ease_in_out",
                            "continuous_follow": True,
                        })
                    else:
                        gy_f = float(kf_p.get("ground_y", by))
                        cx_f, cy_f = _compute_front_ball_first_cam(bx, z_interp, by_v=gy_f, margin_px=125.0)
                        cam_track.append({
                            "t": t_kf,
                            "x": cx_f,
                            "y": cy_f,
                            "zoom": z_interp,
                            "ease": "ease_in_out",
                            "continuous_follow": True,
                        })
                continue

            if t_s <= 0.02 and cam_track:
                continue
            first_k = anim_pos[0]
            bx, by = float(first_k["x"]), float(first_k["y"])
            if is_side_view:
                cx_s, cy_s = _compute_side_ball_first_cam(bx, by, buildup_zoom, goal_x_side, goal_y_side, margin_px=120.0)
                cam_track.append({
                    "t": round(t_s, 3),
                    "x": cx_s,
                    "y": cy_s,
                    "zoom": buildup_zoom,
                    "ease": "ease_in_out",
                    "continuous_follow": True,
                })
            else:
                gy_s = float(first_k.get("ground_y", by))
                cx_s, cy_s = _compute_front_ball_first_cam(bx, buildup_zoom, by_v=gy_s, margin_px=125.0)
                cam_track.append({
                    "t": round(t_s, 3),
                    "x": cx_s,
                    "y": cy_s,
                    "zoom": buildup_zoom,
                    "ease": "ease_in_out",
                    "continuous_follow": True,
                })

        if finish_result:
            t_k = float(finish_result.get("t_kick", 0.0))
            t_g = float(finish_result.get("t_goal", t_k + 0.70))
            kick_bx = float(finish_result.get("shot_ground_x", finish_result.get("ball_sx", 1280.0)))
            kick_by = float(finish_result.get("shot_ground_y", finish_result.get("ball_sy", 770.0)))

            target_str_lower = str(finish_result.get("target") or getattr(playbook, "target", "goal_left_corner")).lower()
            target_side = finish_result.get(
                "target_side",
                "left" if "left" in target_str_lower else ("right" if "right" in target_str_lower else "middle"),
            )
            is_high = finish_result.get(
                "is_high",
                ("corner" in target_str_lower or "high" in target_str_lower or "crossbar" in target_str_lower),
            )
            t_early_side_arrive = None
            side_impact_hold = 0.35
            if is_side_view:
                from pipeline.core.tactical_ambient import compute_side_view_9_16_goal_framing
                side_framing = compute_side_view_9_16_goal_framing(
                    goal_x_side=goal_x_side,
                    goal_y_side=goal_y_side,
                    kick_bx=kick_bx,
                    t_kick=t_k,
                    t_goal=t_g,
                    user_zoom=user_zoom,
                    is_away_cam=is_away_cam,
                    is_high=is_high,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                )
                impact_cam_x = side_framing["impact_cam_x"]
                impact_cam_y = side_framing["impact_cam_y"]
                impact_zoom_side = side_framing["impact_zoom"]
                t_early_side_arrive = side_framing["t_early_arrive"]
                side_impact_hold = side_framing["impact_hold_sec"]
                smart_kx, smart_ky = calculate_smart_camera_framing(
                    ball_x=kick_bx,
                    ball_y=kick_by,
                    target_x=goal_x_side,
                    target_y=goal_y_side,
                    shooter_spawn_x=kick_bx,
                    shooter_spawn_y=kick_by,
                    zoom=user_zoom,
                    bg_ctx=bg_ctx,
                    cam_cfg=_open_play_cam,
                    aspect_ratio=getattr(playbook, "aspect_ratio", "9:16"),
                    is_side_view=True
                )
                # Bei t_kick Schütze + Tor im 9:16-Frame halten (Schütze darf nicht links/rechts abgeschnitten werden)
                r_half_shot_sv = (
                    ((canvas_h * (9.0 / 16.0)) if is_portrait_cam else canvas_w) / max(0.5, user_zoom)
                ) / 2.0
                shot_margin_sv = min(110.0, max(55.0, r_half_shot_sv * 0.25))
                if kick_bx < smart_kx - r_half_shot_sv + shot_margin_sv:
                    smart_kx = round(kick_bx - shot_margin_sv + r_half_shot_sv, 1)
                elif kick_bx > smart_kx + r_half_shot_sv - shot_margin_sv:
                    smart_kx = round(kick_bx + shot_margin_sv - r_half_shot_sv, 1)
            else:
                impact_zoom_side = None
                goal_center_x = (
                    float(pitch.goal_targets.get("goal_middle", {}).get("x", 1258.4))
                    if hasattr(pitch, "goal_targets")
                    else 1258.4
                )
                goal_center_y = float(_open_play_cam.get("front_view_center_y", 745.0))
                corner_pan_x = float(_open_play_cam.get("corner_pan_x_px", 100.0))
                target_pan_y = float(_open_play_cam.get("target_pan_y_px", -45.0))
                if "left" in target_str_lower or target_side == "left":
                    pan_x = -corner_pan_x
                elif "right" in target_str_lower or target_side == "right":
                    pan_x = corner_pan_x
                else:
                    pan_x = 0.0
                pan_y = target_pan_y if is_high else (target_pan_y * 0.5)
                impact_cam_x = round(goal_center_x + pan_x, 2)
                impact_cam_y = round(goal_center_y + pan_y, 2)
                # Paket I2: Akteurs- & Tor-bewusstes 9:16-Framing statt hartem [1240..1360]-Clamp
                is_portrait_front = "9:16" in str(aspect_ratio_val)
                r_half_front = (
                    ((canvas_h * (9.0 / 16.0)) if is_portrait_front else canvas_w) / max(0.5, user_zoom)
                ) / 2.0
                mid_x = (kick_bx + impact_cam_x) / 2.0
                actor_margin_px = 135.0
                if kick_bx > impact_cam_x:
                    smart_kx = max(mid_x, kick_bx + actor_margin_px - r_half_front)
                elif kick_bx < impact_cam_x:
                    smart_kx = min(mid_x, kick_bx - actor_margin_px + r_half_front)
                else:
                    smart_kx = mid_x
                smart_kx = round(max(r_half_front, min(canvas_w - r_half_front, smart_kx)), 1)
                smart_ky = round(goal_center_y, 1)

            # 1. Schuss-Kontaktpunkt am Fuß des Schützen
            kx_clamped, ky_clamped = clamp_camera_center_to_canvas(
                smart_kx, smart_ky, user_zoom, aspect_ratio=aspect_ratio_val, canvas_w=canvas_w, canvas_h=canvas_h
            )
            is_wide_front_shot = (not is_side_view) and (abs(kick_bx - goal_center_x) > 180.0)
            cam_track.append({
                "t": round(t_k, 3),
                "x": kx_clamped,
                "y": ky_clamped,
                "zoom": round(user_zoom, 2),
                "ease": "ease_in_out",
                **({"pin_camera": True} if (is_side_view or is_wide_front_shot) else {}),
            })

            impact_zoom = (
                impact_zoom_side
                if (is_side_view and impact_zoom_side is not None)
                else round(user_zoom + float(_open_play_cam.get("impact_zoom_boost", 0.05)), 2)
            )

            # 1b. Side-View Distanzschuss: Früher Lead-In-Schwenk zum Tor VOR dem Einschlag!
            if is_side_view and t_early_side_arrive is not None and t_early_side_arrive < t_g - 0.05:
                ea_cx, ea_cy = clamp_camera_center_to_canvas(
                    impact_cam_x, impact_cam_y, impact_zoom, aspect_ratio=aspect_ratio_val, canvas_w=canvas_w, canvas_h=canvas_h
                )
                cam_track.append({
                    "t": round(t_early_side_arrive, 3),
                    "x": ea_cx,
                    "y": ea_cy,
                    "zoom": round(impact_zoom, 2),
                    "ease": "ease_in_out",
                    "pin_camera": True,
                })

            # 2. Paket D: Dynamischer 3-Phasen-TV-Torjubel-Kameraschwenk
            #    (Impact Hold t_goal..t_goal+0.50s in side_view -> Smooth Pan/Zoom -> Aktives Mitziehen)
            #    Nach t_goal strikt dem echten Torschützen (goal_event["scoring_player"]) folgen!
            scoring_player_id = str((tl.get("goal_event") or {}).get("scoring_player") or shooter or "").strip()
            target_entity = f"player_{scoring_player_id}" if (is_goal and scoring_player_id) else "player_gk"
            celeb_kfs = build_celebration_camera_keyframes(
                t_goal=t_g,
                total_duration=total_duration,
                impact_cam_x=impact_cam_x,
                impact_cam_y=impact_cam_y,
                impact_zoom=impact_zoom,
                target_entity=target_entity,
                timeline=tl,
                aspect_ratio=aspect_ratio_val,
                is_side_view=is_side_view,
                user_zoom=user_zoom,
                celeb_run_dx=celeb_run_vec[0],
                celeb_run_dy=celeb_run_vec[1],
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                impact_hold_sec=side_impact_hold,
                pin_impact=is_side_view,
            )
            cam_track.extend(celeb_kfs)

        if cam_track:
            # Duplikate bei gleichem t entfernen
            unique_cam = []
            seen_t = set()
            for kf in cam_track:
                t_val = kf["t"]
                if t_val not in seen_t:
                    seen_t.add(t_val)
                    unique_cam.append(kf)
            unique_cam.sort(key=lambda k: k["t"])
            tl["camera_track"] = unique_cam
            tl["compensate_target_depth"] = True

    # Post-Catch Idle Cleanup: sobald der Ball sicher beim Keeper liegt (outcome == "gk_catch" / "saved"),
    # wechseln stationäre Verteidiger sauber in `idle` statt am Platz im `jog`-Loop zu hängen.
    if isinstance(finish_result, dict) and finish_result.get("outcome") == "gk_catch" and finish_result.get("t_goal"):
        _t_save_idle = float(finish_result["t_goal"])
        for _ent_i in tl.get("entities", []):
            if not isinstance(_ent_i, dict) or _ent_i.get("is_wall"):
                continue
            _eid_i = str(_ent_i.get("entity_id") or "").lower()
            if _eid_i == "player_gk" or "wall" in _eid_i or str(_ent_i.get("role") or "").lower() == "gk":
                continue
            _t_c = float(_ent_i.get("t_offset", 0.0) or 0.0)
            for _a_i in _ent_i.get("actions") or []:
                _d_i = float(_a_i.get("duration_sec", 0.0) or 0.0)
                _aid_i = str(_a_i.get("action_id") or "").lower()
                if _aid_i in ("jog", "fast_run", "run") and (_t_c >= _t_save_idle + 0.05 or _t_c + _d_i > _t_save_idle + 0.25):
                    _rts_i = _a_i.get("routes") or []
                    _dx_i = float(_rts_i[-1].get("x", 0.0)) if _rts_i else 0.0
                    _dy_i = float(_rts_i[-1].get("y", 0.0)) if _rts_i else 0.0
                    if math.hypot(_dx_i, _dy_i) < 18.0:
                        _a_i["action_id"] = "idle"
                        _a_i["routes"] = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(_d_i, 3), "x": 0.0, "y": 0.0}]
                _t_c += _d_i

    # Global Face-the-Ball SSOT pass with hysteresis for all stationary waiting idle segments
    from pipeline.resolvers.open_play_primitives import apply_face_the_ball_to_idle_actions
    _global_ball_kfs: List[Dict[str, float]] = []
    for _pr in tl.get("props", []):
        if _pr.get("prop_entity_id") == "ball":
            for _seg in (_pr.get("mode_timeline") or []):
                _t0 = float(_seg.get("t_start", 0.0))
                for _kp in ((_seg.get("anim") or {}).get("pos") or []):
                    _global_ball_kfs.append({
                        "t": round(_t0 + float(_kp.get("t", 0.0)), 4),
                        "x": float(_kp["x"]),
                        "y": float(_kp["y"]),
                    })
            break
    if _global_ball_kfs:
        _global_ball_kfs.sort(key=lambda k: k["t"])
        apply_face_the_ball_to_idle_actions(
            tl.get("entities", []),
            _global_ball_kfs,
            camera_view=view_id_str,
            use_eight_way=is_eight_way_active(ctx),
        )

    tl["playbook"] = playbook.model_dump() if hasattr(playbook, "model_dump") else (playbook if isinstance(playbook, dict) else getattr(playbook, "__dict__", {}))
    from pipeline.core.action_hubs import insert_hub_bridges_into_timeline
    return insert_hub_bridges_into_timeline(tl)
