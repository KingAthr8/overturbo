"""
Universal Open Play Resolver for OverTurbo Engine.
Architecture Standard: SSOT, Universal 90-Degree Camera Rotation Matrix, Perspective-Aware Z-Layering,
and Multi-Phase Dynamic Ball Coupling.
"""
from pathlib import Path
from typing import Any, Dict, Tuple, Optional, List
import json
import math

from pipeline.core.common import require, Z_SHOOTER, Z_GK, Z_BALL
from pipeline.core.action_hubs import insert_hub_bridges_into_timeline
from pipeline.core.pitch import Pitch
from pipeline.core.background import resolve_background
from pipeline.playbook_models import OpenPlayPlaybook
from pipeline.playbook_helpers import (
    init_base_timeline,
    rotate_cam_view,
    get_action_duration,
    get_action_contact_screen_offset,
    calculate_smart_camera_framing,
    get_celebration_camera_offset_y,
)
from pipeline.core.vector_math import resolve_actor_view_from_vectors
from pipeline.physics.player_physics import get_player_scale, load_player_config, get_player_speed
from pipeline.resolvers.referee_resolver import resolve_referees
from pipeline.resolvers.gk_resolver import resolve_goalkeeper
from pipeline.resolvers.shot_resolver import resolve_shot_physics
from pipeline.resolvers.shot_helpers import resolve_ball_target
from pipeline.physics.ball_physics import get_ball_scale, generate_ball_approach_keys, get_action_view_offset, generate_ball_windup_transition


def load_open_play_timing(project_root: Path) -> Dict[str, Any]:
    """Lädt SSOT Timing-Konstanten aus open_play_timing.json."""
    cfg_path = project_root / "config" / "playbooks" / "open_play_timing.json"
    if cfg_path.exists():
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except Exception:
            pass
    return {
        "passer": {
            "idle_pre_sec": 1.5,
            "run_speed": 110.0,
            "flight_duration": {
                "wing_cross_left": 0.70,
                "wing_cross_right": 0.70,
                "through_ball": 0.50,
                "solo_dribble": 0.0,
                "none": 0.0,
            },
        },
        "striker": {
            "run_speed": 120.0,
            "spin_contact_frame": 30,
            "spin_duration_sec": 1.0,
            "finish_contact_frames": {
                "finesse": 16,
                "power": 14,
                "header": 12,
                "volley": 10,
                "chip": 15,
            },
        },
        "camera": {
            "target_zoom": 1.25,
            "compensate_target_depth": True,
            "default_zoom_9_16": 1.75,
            "corner_pan_x_px": 100.0,
            "target_pan_y_px": -45.0,
            "impact_hold_sec": 0.25,
            "impact_zoom_boost": 0.08,
            "front_view_center_y": 745.0,
            "side_view_pan_x": -120.0,
            "smart_framing_enabled": True,
            "smart_framing_ref_dx_px": 300.0,
            "smart_framing_edge_margin_pct": 0.18,
            "smart_framing_actor_padding_px": 35.0,
            "smart_framing_bottom_margin_pct": 0.12,
            "smart_framing_target_top_margin_px": 60.0,
            "passer_y_tracking_ratio": 0.40,
            "passer_run_zoom_delta": 0.05,
        },
        "post_goal": {
            "tail_sec": 3.0,
            "post_goal_tail_sec": 0.5,
            "tts_extra_sec": 4.0,
            "celebration_run_speed": 140.0,
            "raise_arms_dur_sec": 2.0,
        },
    }


def load_action_contact_timing(project_root: Path, player_id: str, action_id: str, view_id: str = "CAM_back") -> Tuple[float, Dict]:
    """Liest contact_frame und contact_offset/anchor SSOT-konform direkt aus der Action-Config in config/actions/."""
    action_cfg_path = project_root / "config" / "actions" / "shoots" / f"{action_id}.json"
    if not action_cfg_path.exists():
        candidates = list((project_root / "config" / "actions").rglob(f"{action_id}.json"))
        if candidates:
            action_cfg_path = candidates[0]

    contact_sec = 0.5
    contact_anchor = {}

    if action_cfg_path.exists():
        try:
            cfg = json.loads(action_cfg_path.read_text(encoding="utf-8-sig"))
            timing = cfg.get("timing", {})
            contact_frame = timing.get("contact_frame") or timing.get("kick_frame")
            fps = float(cfg.get("fps", timing.get("fps", 30.0)))

            # Ersten existierenden PNG-Frame auf Festplatte ermitteln
            png_dir = project_root / "assets" / "actions" / player_id / action_id / view_id
            first_png_f = int(timing.get("frame_start", 0))
            if png_dir.exists():
                png_files = sorted(list(png_dir.glob("*.png")))
                if png_files:
                    try:
                        first_png_f = int(png_files[0].stem)
                    except ValueError:
                        pass

            if contact_frame is not None:
                rel_frame = max(0, float(contact_frame) - float(first_png_f))
                contact_sec = rel_frame / fps

            anchors_by_view = cfg.get("anchors_by_view", {})
            view_cfg = anchors_by_view.get(view_id, {}) if isinstance(anchors_by_view, dict) else {}

            c_anchor = view_cfg.get("contact_anchor") or cfg.get("contact_anchor") or {}
            if not c_anchor and isinstance(view_cfg.get("anchors"), dict):
                anc_dict = view_cfg["anchors"]
                foot_key = "right" if "_r" in action_id else ("left" if "_l" in action_id else None)
                if foot_key and foot_key in anc_dict:
                    c_anchor = anc_dict[foot_key]
                elif "contact" in anc_dict:
                    c_anchor = anc_dict["contact"]
                elif "exit" in anc_dict:
                    c_anchor = anc_dict["exit"]
                elif "turn" in anc_dict:
                    c_anchor = anc_dict["turn"]
                elif anc_dict:
                    c_anchor = next(iter(anc_dict.values()))

            s_anchor = view_cfg.get("start_anchor") or cfg.get("start_anchor") or {}

            if isinstance(c_anchor, dict) and "x" in c_anchor and "y" in c_anchor:
                x_raw = float(c_anchor.get("x", 512.0))
                y_raw = float(c_anchor.get("y", 900.0))

                if abs(x_raw) <= 150.0 and abs(y_raw) <= 150.0:
                    contact_anchor = {"x": round(x_raw, 2), "y": round(y_raw, 2)}
                else:
                    cw = float(c_anchor.get("canvas_w", 1024.0))
                    ch = float(c_anchor.get("canvas_h", 1080.0))
                    cx = x_raw * (1024.0 / cw if cw > 0 else 1.0)
                    cy = y_raw * (1080.0 / ch if ch > 0 else 1.0)

                    if s_anchor and "x" in s_anchor and "y" in s_anchor:
                        sw = float(s_anchor.get("canvas_w", 1024.0))
                        sh = float(s_anchor.get("canvas_h", 1080.0))
                        ax = float(s_anchor.get("x", 512.0)) * (1024.0 / sw if sw > 0 else 1.0)
                        ay = float(s_anchor.get("y", 900.0)) * (1080.0 / sh if sh > 0 else 1.0)
                    else:
                        ax = 512.0
                        ay = 900.0

                    contact_anchor = {"x": round(cx - ax, 2), "y": round(cy - ay, 2)}
            else:
                c_off = view_cfg.get("contact_offset") or cfg.get("contact_offset") or {}
                if isinstance(c_off, dict):
                    contact_anchor = {"x": float(c_off.get("x", 0.0)), "y": float(c_off.get("y", 0.0))}
        except Exception:
            pass

    return contact_sec, contact_anchor


def load_turn_anchors(project_root: Path, action_id: str, view_id: str = "CAM_back") -> Dict[str, Tuple[float, float]]:
    """Liest die Multi-Anchor-Punkte ('start', 'turn', 'exit') einer Drehungsaktion (turn_to_run_l/r).
    Gibt relative Offsets (dx, dy) bezüglich (512.0, 900.0) zurück.
    """
    action_cfg_path = project_root / "config" / "actions" / "locomotion" / f"{action_id}.json"
    if not action_cfg_path.exists():
        candidates = list((project_root / "config" / "actions").rglob(f"{action_id}.json"))
        if candidates:
            action_cfg_path = candidates[0]

    out: Dict[str, Tuple[float, float]] = {}
    if action_cfg_path.exists():
        try:
            cfg = json.loads(action_cfg_path.read_text(encoding="utf-8-sig"))
            anchors_by_view = cfg.get("anchors_by_view", {})
            v_cfg = anchors_by_view.get(view_id, {})
            anchors = v_cfg.get("anchors", {})
            for name, pt in anchors.items():
                px = float(pt.get("x", 512.0))
                py = float(pt.get("y", 900.0))
                dx = (px - 960.0 if px > 700.0 else px - 512.0) if abs(px) > 150.0 else px
                dy = py - 900.0 if abs(py) > 150.0 else py
                out[name] = (dx, dy)
        except Exception:
            pass

    if "start" not in out:
        is_left = "turn_to_run_l" in action_id
        out["start"] = (-40.0 if is_left else 40.0, 10.0)
        out["turn"] = (-105.0 if is_left else 105.0, -20.0)
        out["exit"] = (-160.0 if is_left else 160.0, 15.0)
    return out



def resolve_available_action_view(
    project_root: Path, player_id: str, action_id: str, requested_view: str
) -> Tuple[str, str]:
    """
    Prüft, ob die geforderte Action + Kamera-Ansicht im Assets-Ordner existiert.
    Unterstützt sowohl die moderne geschachtelte Struktur (assets/actions/*/*/<player_id>/<action_id>)
    als auch die flache Struktur.
    Falls der Blickwinkel in der primären Action fehlt (z.B. turn_to_run_r in CAM_back),
    wird erst geprüft, ob die gespiegelte Action (turn_to_run_l) in der gewünschten
    CAM_back Ansicht existiert, damit die Kamera-Perspektive IMMER gewahrt bleibt!
    """
    # 1. Moderne geschachtelte Struktur prüfen
    actions_root = project_root / "assets" / "actions"
    matched_dirs = list(actions_root.glob(f"*/*/{player_id}/{action_id}")) if actions_root.exists() else []
    if matched_dirs:
        for md in matched_dirs:
            if (md / requested_view).exists():
                return action_id, requested_view

    # 2. Flache Struktur prüfen
    player_action_dir = actions_root / player_id / action_id
    if player_action_dir.exists() and (player_action_dir / requested_view).exists():
        return action_id, requested_view

    # Fallback für gespiegelte Fuß- & Spin-Actions in derselben geforderten Kamera-Ansicht
    fallback_map = {
        "pass_l": "pass_r",
        "pass_r": "pass_l",
        "chip_l": "chip_r",
        "chip_r": "chip_l",
        "powershot_l": "powershot_r",
        "powershot_r": "powershot_l",
        "spin_to_l": "spin_to_r",
        "spin_to_r": "spin_to_l",
        "turn_to_l": "turn_to_r",
        "turn_to_r": "turn_to_l",
        "turn_to_run_l": "turn_to_run_r",
        "turn_to_run_r": "turn_to_run_l",
    }
    fallback_action = fallback_map.get(action_id)
    if fallback_action:
        fb_matched = list(actions_root.glob(f"*/*/{player_id}/{fallback_action}")) if actions_root.exists() else []
        for fbm in fb_matched:
            if (fbm / requested_view).exists():
                return fallback_action, requested_view
        fb_dir = actions_root / player_id / fallback_action
        if fb_dir.exists() and (fb_dir / requested_view).exists():
            return fallback_action, requested_view

    if matched_dirs:
        av = [d.name for d in matched_dirs[0].iterdir() if d.is_dir() and d.name.startswith("CAM_")]
        if av:
            return action_id, av[0]

    if player_action_dir.exists():
        available_views = [d.name for d in player_action_dir.iterdir() if d.is_dir() and d.name.startswith("CAM_")]
        if available_views:
            return action_id, available_views[0]

    return action_id, requested_view


def load_action_event_frame(project_root: Path, action_id: str, event_id: str = "turn_move", default_frame: int = 30) -> int:
    """Liest den Event-Frame (z.B. turn_move) aus einer Action-Config."""
    cfg_candidates = list((project_root / "config" / "actions").rglob(f"{action_id}.json"))
    if cfg_candidates:
        try:
            cfg = json.loads(cfg_candidates[0].read_text(encoding="utf-8-sig"))
            for ev in cfg.get("events", []):
                if ev.get("event_id") == event_id and "frame" in ev:
                    return int(ev["frame"])
        except Exception:
            pass
    return default_frame


def load_action_switch_duration(project_root: Path, action_id: str, default_dur: float = 1.0) -> float:
    """Liest die exakte Dauer der Spin/Turn-Aktion bis zum Action-Switch aus der JSON-Config (z.B. chain_at_frame)."""
    cfg_candidates = list((project_root / "config" / "actions").rglob(f"{action_id}.json"))
    if cfg_candidates:
        try:
            cfg = json.loads(cfg_candidates[0].read_text(encoding="utf-8-sig"))
            fps = float(cfg.get("timing", {}).get("fps", 30.0))

            # 1. Event-Check (z.B. event_id == "spin_move" oder "turn_move")
            for ev in cfg.get("events", []):
                if "frame" in ev and ev.get("event_id") in ["spin_move", "turn_move", "switch"]:
                    return round(float(ev["frame"]) / fps, 3)

            # 2. Playbook-Check (chain_at_frame oder use_frames[1])
            pb = cfg.get("playbook", {})
            if "chain_at_frame" in pb:
                return round(float(pb["chain_at_frame"]) / fps, 3)
            if "use_frames" in pb and len(pb["use_frames"]) > 1:
                return round(float(pb["use_frames"][1]) / fps, 3)

            # 3. Timing-Check (frame_end)
            if "frame_end" in cfg.get("timing", {}):
                return round(float(cfg["timing"]["frame_end"]) / fps, 3)
        except Exception:
            pass
    return default_dur


def build_open_play_timeline(playbook: OpenPlayPlaybook, pitch: Pitch, view_id: str, bg_ctx: Dict = None) -> Dict:
    """
    Zentraler Resolver für alle variablen Open-Play Angriffs-Szenen.
    Vollständig SSOT-konform mit Rotationsmatrix, dynamischer Ballkopplung und Z-Layering.
    """
    fps = 30.0
    bg_ctx = bg_ctx or {}
    paths_cfg = bg_ctx.get("paths_cfg", {})
    project_root = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent.parent.parent))
    timing_cfg = load_open_play_timing(project_root)
    try:
        ball_and_shots_cfg = json.loads((project_root / "config" / "engine" / "ball_and_shots.json").read_text(encoding="utf-8-sig"))
    except Exception:
        ball_and_shots_cfg = {}

    if isinstance(view_id, dict):
        view_id_str = str(view_id.get("view_id", "side_view"))
    else:
        view_id_str = str(view_id)

    is_front = ("front" in view_id_str or "goal_view" in view_id_str or "goal_review" in view_id_str)
    is_away_goal = bool(
        "away_goal" in str(playbook.view)
        or getattr(playbook, "is_away", False)
        or getattr(playbook, "is_away_goal", False)
        or getattr(playbook, "goal_side", "") == "away"
        or (bg_ctx and bg_ctx.get("goal_side") == "away")
    )
    is_side_view = ("side" in str(view_id_str).lower())
    direction = 1.0 if (is_side_view and is_away_goal) else -1.0

    # Wenn modulare Player-Tracks oder Step-Kette definiert sind -> Modularer Multi-Track Resolver
    has_tracks = bool(getattr(playbook, "player_tracks", None) and len(playbook.player_tracks) > 0)
    has_steps = bool(getattr(playbook, "steps", None) and len(playbook.steps) > 0)
    if has_tracks or has_steps:
        from pipeline.resolvers.open_play_steps import (
            avoid_ambient_obstacles_in_celebration,
            enforce_free_kick_915m_clearance,
            execute_play_sequence,
        )
        seq_tl = execute_play_sequence(playbook, getattr(playbook, "steps", None) or [], pitch, view_id_str, bg_ctx)
        if getattr(playbook, "ambient_crowd", "off") != "off":
            from pipeline.resolvers.ambient_actors import inject_ambient_actors
            inject_ambient_actors(seq_tl, playbook, pitch, bg_ctx)
            _fk_meta = (seq_tl.get("metadata") or {}).get("free_kick_deadball")
            if isinstance(_fk_meta, dict) and _fk_meta.get("fk_pos"):
                enforce_free_kick_915m_clearance(
                    seq_tl.get("entities", []),
                    fk_pos=(float(_fk_meta["fk_pos"][0]), float(_fk_meta["fk_pos"][1])),
                    t_kick=float(_fk_meta.get("t_kick", 0.733)),
                    defending_club=str(_fk_meta.get("defending_club") or ""),
                    pitch=pitch,
                )
        seq_tl = insert_hub_bridges_into_timeline(seq_tl)
        avoid_ambient_obstacles_in_celebration(seq_tl, pitch)
        return seq_tl

    # 1. Base Timeline initialisieren (playbook, duration_sec, view_id)
    tl = init_base_timeline(playbook, 6.0, view_id_str)

    # 2. Referees auflösen (SSOT)
    resolve_referees(timeline=tl, pitch=pitch, view_id=view_id_str, bg_ctx=bg_ctx, total_duration=6.0)

    striker_id = playbook.cast.striker
    passer_id = playbook.cast.passer
    gk_id = playbook.cast.gk

    striker_cfg = load_player_config(striker_id, project_root)
    passer_cfg = load_player_config(passer_id, project_root)
    gk_cfg = load_player_config(gk_id, project_root)

    # Target-Punkt für den Schuss auflösen (Tor-Anker aus goal_targets.json)
    is_goal = (playbook.outcome == "goal")
    playbook.is_goal = is_goal
    gk_behavior = "catch" if playbook.outcome == "gk_catch" else getattr(playbook, "gk_behavior", "stay_on_line")
    lp = pitch.goal_targets.get("left_post_goalline", {}) if hasattr(pitch, "goal_targets") else {}
    rp = pitch.goal_targets.get("right_post_goalline", {}) if hasattr(pitch, "goal_targets") else {}
    goal_mid_x = (float(lp.get("x", 1090.5)) + float(rp.get("x", 1468.0))) / 2.0 if ("x" in lp and "x" in rp) else float(pitch.goal_targets.get("goal_middle", {}).get("x", 1280.0) if hasattr(pitch, "goal_targets") else 1280.0)

    bt = resolve_ball_target(
        target_lower=playbook.target.lower(),
        is_away_goal=is_away_goal,
        goal_targets=pitch.goal_targets,
        gk_behavior=gk_behavior,
        is_goal=is_goal,
        fallback_tx=1280.0,
        fallback_ty=720.0,
        gk_base_x=goal_mid_x,
    )

    # 3. Action-ID Mapping (Dynamic Foot & Finish Action from UI or Auto)
    shooting_foot = getattr(playbook, "shooting_foot", "auto")
    if shooting_foot == "right":
        is_left_foot = False
    elif shooting_foot == "left":
        is_left_foot = True
    else:
        if playbook.striker_anchor_start and playbook.striker_anchor_shot:
            is_left_foot = (float(playbook.striker_anchor_start["y"]) > float(playbook.striker_anchor_shot["y"]))
        else:
            is_left_foot = ("right" in playbook.passer_setup)

    if playbook.finish_type in ["power", "volley"]:
        finish_action = "powershot_l" if is_left_foot else "powershot_r"
    elif playbook.finish_type == "finesse":
        finish_action = "pass_l" if is_left_foot else "pass_r"
    elif playbook.finish_type == "chip":
        finish_action = "chip_l" if is_left_foot else "chip_r"
    elif playbook.finish_type == "receive":
        finish_action = "receive_l" if is_left_foot else "receive_r"
    elif playbook.finish_type == "scissor_kick":
        finish_action = "scissor_kick_l" if is_left_foot else "scissor_kick_r"
    else:
        finish_action_map = {
            "header": "header",
            "flying_header": "header",
        }
        finish_action = finish_action_map.get(playbook.finish_type, "powershot_r")

    # 4. Positionen & Anker berechnen (Logical Meters -> Screen Pixels)
    # Flanken- / Passer-Anker (3-Anker-Tool Unterstützung)
    if getattr(playbook, "passer_anchor_start", None):
        passer_start_sx = float(playbook.passer_anchor_start["x"])
        passer_start_sy = float(playbook.passer_anchor_start["y"])
    elif playbook.passer_anchor:
        passer_start_sx = float(playbook.passer_anchor["x"])
        passer_start_sy = float(playbook.passer_anchor["y"])
    else:
        if playbook.passer_setup == "through_ball":
            passer_lx = 18.0 * direction
            passer_ly = 0.0  # Steilpass durch die Mitte
        else:
            passer_lx = 25.0 * direction
            passer_ly = 20.0 if "left" in playbook.passer_setup else -20.0
        passer_start_sx, passer_start_sy = pitch.logical_to_screen(passer_lx, passer_ly)

    if getattr(playbook, "passer_anchor_cross", None):
        passer_cross_sx = float(playbook.passer_anchor_cross["x"])
        passer_cross_sy = float(playbook.passer_anchor_cross["y"])
    else:
        if playbook.passer_setup == "through_ball":
            passer_cross_lx = 28.0 * direction
            passer_cross_ly = 0.0  # Steilpass-Annahme durch die Mitte
            passer_cross_sx, passer_cross_sy = pitch.logical_to_screen(passer_cross_lx, passer_cross_ly)
        else:
            passer_cross_sx = passer_start_sx
            passer_cross_sy = passer_start_sy

    # Stürmer-Ziel (Abschlussposition im Strafraum)
    if getattr(playbook, "passer_anchor_target", None):
        striker_sx = float(playbook.passer_anchor_target["x"])
        striker_sy = float(playbook.passer_anchor_target["y"])
    elif playbook.striker_anchor_shot:
        striker_sx = float(playbook.striker_anchor_shot["x"])
        striker_sy = float(playbook.striker_anchor_shot["y"])
    else:
        striker_lx = 33.0 * direction
        striker_ly = 0.0
        striker_sx, striker_sy = pitch.logical_to_screen(striker_lx, striker_ly)

    # Automatische Fußauswahl für den Flankengeber (Bildschirmmitte X = 960px)
    # x < 960.0 (Linke Feldhälfte): Linker Fuß -> chip_l | x >= 960.0 (Rechte Feldhälfte): Rechter Fuß -> chip_r
    if passer_cross_sx < 960.0:
        cross_pass_action = "chip_l"
    else:
        cross_pass_action = "chip_r"

    passer_sx = passer_cross_sx
    passer_sy = passer_cross_sy

    # Stürmer-Startposition
    if playbook.striker_anchor_start:
        striker_start_sx = float(playbook.striker_anchor_start["x"])
        striker_start_sy = float(playbook.striker_anchor_start["y"])
    elif playbook.passer_setup == "flank_cross":
        striker_start_sx = striker_sx
        striker_start_sy = striker_sy + 80.0
    else:
        striker_start_lx = 22.0 * direction
        striker_start_ly = 0.0
        striker_start_sx, striker_start_sy = pitch.logical_to_screen(striker_start_lx, striker_start_ly)

    # Stürmer-Spin-Position (für 3-Anker Finesse Spin)
    if getattr(playbook, "striker_anchor_spin", None):
        striker_spin_sx = float(playbook.striker_anchor_spin["x"])
        striker_spin_sy = float(playbook.striker_anchor_spin["y"])
    else:
        striker_spin_sx = (striker_start_sx + striker_sx) / 2.0
        striker_spin_sy = (striker_start_sy + striker_sy) / 2.0

    # Dynamic Camera Matrix Definitions (8-Camera Vector Resolution)
    use_8w = getattr(playbook, "use_eight_way", True)
    if playbook.striker_run == "cut_inside":
        # Reinziehen: 8-Kamera-Vektorblickwinkel vom Start- zum Schusspunkt auflösen
        approach_view = resolve_actor_view_from_vectors(
            (striker_start_sx, striker_start_sy),
            (striker_sx, striker_sy),
            camera_view=view_id_str,
            fallback_view=("CAM_side_right" if striker_start_sx < striker_sx else "CAM_side_left"),
            use_eight_way=use_8w,
        )
        striker_finish_view = approach_view
    else:
        dx_st = striker_sx - striker_start_sx
        dy_st = striker_sy - striker_start_sy
        if math.hypot(dx_st, dy_st) > 5.0:
            approach_view = resolve_actor_view_from_vectors(
                (striker_start_sx, striker_start_sy),
                (striker_sx, striker_sy),
                camera_view=view_id_str,
                fallback_view=rotate_cam_view("CAM_back", view_id_str),
                use_eight_way=use_8w,
            )
        else:
            approach_view = rotate_cam_view("CAM_back", view_id_str)

        if playbook.finish_type == "scissor_kick" or finish_action in ["scissor_kick_l", "scissor_kick_r"]:
            striker_finish_view = rotate_cam_view("CAM_front", view_id_str)
        elif "back" in view_id_str or "front" in view_id_str or "goal" in view_id_str:
            striker_finish_view = approach_view
        else:
            striker_finish_view = approach_view

    # Passer-Blickwinkel (Flanke / Steilpass):
    passer_move_dist = math.hypot(passer_cross_sx - passer_start_sx, passer_cross_sy - passer_start_sy)
    if passer_move_dist > 5.0:
        passer_cam_view = resolve_actor_view_from_vectors(
            (passer_start_sx, passer_start_sy),
            (passer_cross_sx, passer_cross_sy),
            camera_view=view_id_str,
            fallback_view=rotate_cam_view("CAM_back", view_id_str),
            use_eight_way=use_8w,
        )
    else:
        passer_cam_view = resolve_actor_view_from_vectors(
            (passer_start_sx, passer_start_sy),
            (striker_sx, striker_sy),
            camera_view=view_id_str,
            fallback_view=rotate_cam_view("CAM_back" if playbook.passer_setup in ["flank_cross", "through_ball"] else "CAM_side_right", view_id_str),
            use_eight_way=use_8w,
        )

    # Prüfen ob die Action+View als Render-Asset existiert
    finish_action, striker_finish_view = resolve_available_action_view(
        project_root, striker_id, finish_action, striker_finish_view
    )
    celebration_run_view = resolve_actor_view_from_vectors(
        (striker_sx, striker_sy),
        (striker_sx - (150.0 if not is_away_goal else -150.0), striker_sy + 20.0),
        camera_view=view_id_str,
        fallback_view=rotate_cam_view("CAM_side_left", view_id_str),
        use_eight_way=use_8w,
    )

    # Perspective-Aware Z-Layering for Ball Approach
    ball_approach_z_index = (Z_SHOOTER - 100.0) if is_front else (Z_SHOOTER + 100.0)

    # Passer-Position (Flügel / Mittelfeld)
    if playbook.passer_anchor:
        passer_sx = float(playbook.passer_anchor["x"])
        passer_sy = float(playbook.passer_anchor["y"])
    else:
        passer_lx = 25.0 * direction
        passer_ly = 20.0 if "left" in playbook.passer_setup else -20.0
        passer_sx, passer_sy = pitch.logical_to_screen(passer_lx, passer_ly)

    # 5. Timing-Chronologie (Phase 1 -> Phase 2 -> Phase 3 -> Phase 4)
    dist1 = math.hypot(striker_spin_sx - striker_start_sx, striker_spin_sy - striker_start_sy)
    dist2 = math.hypot(striker_sx - striker_spin_sx, striker_sy - striker_spin_sy)
    total_dribble_dist = (dist1 + dist2) if playbook.striker_run == "finesse_spin" else math.hypot(striker_sx - striker_start_sx, striker_sy - striker_start_sy)

    t_idle_pre = float(timing_cfg.get("passer", {}).get("idle_pre_sec", 1.5)) if playbook.passer_setup not in ["none", "solo_dribble"] else 0.0
    pass_flight_dur = float(
        timing_cfg.get("passer", {}).get("flight_duration", {}).get(playbook.passer_setup, 0.60)
    )

    t_pass_release = t_idle_pre + 0.5

    # Spin-Aktion & Blickrichtungen im Voraus aus der Config auflösen
    raw_spin_id = "spin_to_l" if is_left_foot else "spin_to_r"
    spin_action_id, spin_view = resolve_available_action_view(
        project_root, striker_id, raw_spin_id, approach_view
    )
    if "spin_to_r" in spin_action_id or raw_spin_id == "spin_to_r":
        spin_target_view = rotate_cam_view("CAM_side_right", view_id_str)
    else:
        spin_target_view = rotate_cam_view("CAM_side_left", view_id_str)

    # Exakter contact_frame aus der Action-Config dynamisch geladen
    finish_contact_sec, finish_contact_anchor = load_action_contact_timing(project_root, striker_id, finish_action, spin_target_view if playbook.striker_run == "finesse_spin" else striker_finish_view)

    t_pass_action_start = 0.0
    t_receive = None

    if playbook.passer_setup == "flank_cross":
        passer_dist = math.hypot(passer_cross_sx - passer_start_sx, passer_cross_sy - passer_start_sy)
        passer_run_dur = round(max(0.4, passer_dist / 150.0), 3) if passer_dist > 5.0 else 0.0
        cross_kick_sec, passer_contact_anchor = load_action_contact_timing(project_root, passer_id, cross_pass_action, passer_cam_view)
        p_sc_passer = get_player_scale(passer_cross_sy, bg_ctx, player_cfg=passer_cfg)
        passer_x_off = float(passer_contact_anchor.get("x", 0.0)) * p_sc_passer
        passer_y_off = float(passer_contact_anchor.get("y", 0.0)) * p_sc_passer
        passer_kick_sx = round(passer_cross_sx + passer_x_off, 1)
        passer_kick_sy = round(passer_cross_sy + passer_y_off, 1)
        t_pass_action_start = passer_run_dur
        t_pass_release = round(passer_run_dur + cross_kick_sec, 3)
        pass_flight_dur = 1.2
        # Ball-Ankunft am Stürmer muss EXAKT dem Schusskontakt-Frame (t_shot_contact) der Abschluss-Action entsprechen!
        t_shot_contact = round(t_pass_release + pass_flight_dur, 3)
        t_striker_receive = round(max(0.0, t_shot_contact - finish_contact_sec), 3)
    elif playbook.passer_setup == "through_ball":
        # ── STEILPASS (Through Ball) ──────────────────────────────────────────
        passer_dist = 0.0
        passer_run_dur = 0.0

        # SSOT Fußauswahl für den Steilpass:
        # wenn passer_start_sx > passer_cross_sx -> pass_r (rechter Fuß)
        # wenn passer_start_sx <= passer_cross_sx -> pass_l (linker Fuß)
        if passer_start_sx > passer_cross_sx:
            cross_pass_action = "pass_r"
        else:
            cross_pass_action = "pass_l"

        # Exakter contact_frame & contact_anchor aus pass_l / pass_r Config geladen
        cross_kick_sec, passer_contact_anchor = load_action_contact_timing(project_root, passer_id, cross_pass_action, passer_cam_view)
        p_sc_passer = get_player_scale(passer_start_sy, bg_ctx, player_cfg=passer_cfg)
        passer_x_off = float(passer_contact_anchor.get("x", 0.0)) * p_sc_passer
        passer_y_off = float(passer_contact_anchor.get("y", 0.0)) * p_sc_passer

        passer_kick_sx = round(passer_start_sx + passer_x_off, 1)
        passer_kick_sy = round(passer_start_sy + passer_y_off, 1)

        # Offsets für den Stürmer an Anker 3 (Ballannahme / Weiterlauf) SSOT-konform aus der Action-Config laden
        striker_receive_action = "fast_run"
        action_cfg_path = project_root / "config" / "actions" / "locomotion" / f"{striker_receive_action}.json"
        raw_x_off, raw_y_off = get_action_view_offset(
            action_cfg_or_path=action_cfg_path,
            view_name=approach_view,
            action_id=striker_receive_action,
        )
        p_sc_receive = get_player_scale(passer_cross_sy, bg_ctx, player_cfg=passer_cfg)
        receive_ball_x_off = raw_x_off * p_sc_receive
        receive_ball_y_off = raw_y_off * p_sc_receive

        receive_ball_sx = round(passer_cross_sx + receive_ball_x_off, 1)
        receive_ball_sy = round(passer_cross_sy + receive_ball_y_off, 1)

        # Realistische Bodenpass-Flugdauer (Passer-Kick-Position bis Anker 3 Ballmitnahme-Position)
        pass_dist = math.hypot(receive_ball_sx - passer_kick_sx, receive_ball_sy - passer_kick_sy)
        pass_flight_dur = round(max(0.4, min(0.8, pass_dist / 350.0)), 3)

        # Stürmer Anlaufdauer ohne Ball (Anker 2 zu Anker 3)
        dist_striker_run = math.hypot(passer_cross_sx - striker_start_sx, passer_cross_sy - striker_start_sy)
        t_striker_run_dur = round(max(0.6, dist_striker_run / 150.0), 3)

        # Stürmer & Ball kommen EXAKT ZEITGLEICH bei t_receive an Anker 3 an!
        t_receive = round(max(cross_kick_sec + 0.3, t_striker_run_dur), 3)

        # Pass-Release Zeitpunkt (wann der Fuß den Ball beim Pass trifft):
        t_pass_release = round(t_receive - pass_flight_dur, 3)

        # Zeitpunkt, an dem die Pass-Animation des Passgebers startet:
        t_pass_action_start = round(t_pass_release - cross_kick_sec, 3)
        if t_pass_action_start < 0.0:
            t_pass_action_start = 0.0
            t_pass_release = round(cross_kick_sec, 3)
            t_receive = round(t_pass_release + pass_flight_dur, 3)

        # Nach Anker 3 (Ballmitnahme & Turn) läuft der Stürmer MIT BALL zum Schusspunkt
        if playbook.striker_run == "finesse_spin":
            # "von links kommend" (< x mid) -> turn_to_run_r aus CAM_back
            # "von rechts kommend" (>= x mid) -> turn_to_run_l aus CAM_back
            if striker_start_sx < 960.0 or passer_cross_sx < striker_sx:
                turn_action_id = "turn_to_run_r"
                spin_target_view = rotate_cam_view("CAM_side_right", view_id_str)
            else:
                turn_action_id = "turn_to_run_l"
                spin_target_view = rotate_cam_view("CAM_side_left", view_id_str)

            turn_req_view = rotate_cam_view("CAM_back", view_id_str)

            turn_action_id, turn_view = resolve_available_action_view(
                project_root, striker_id, turn_action_id, turn_req_view
            )
            dur_turn = load_action_switch_duration(project_root, turn_action_id, 0.9)
            dur_spin = dur_turn

            dist_striker_run = math.hypot(passer_cross_sx - striker_start_sx, passer_cross_sy - striker_start_sy)
            t_run_to_turn = round(max(0.5, dist_striker_run / 150.0), 3)

            t_receive = round(t_run_to_turn + dur_turn, 3)
            if t_receive < cross_kick_sec + 0.3:
                t_receive = round(cross_kick_sec + 0.3, 3)

            dist_dribble = math.hypot(striker_sx - passer_cross_sx, striker_sy - passer_cross_sy)
            t_leg2_dur = max(0.4, round(dist_dribble / 150.0, 2))
            t_leg1_dur = t_run_to_turn
            t_striker_receive = round(t_receive + t_leg2_dur, 2)
        else:
            dur_spin = 0.0
            dist_striker_run = math.hypot(passer_cross_sx - striker_start_sx, passer_cross_sy - striker_start_sy)
            t_striker_run_dur = round(max(0.6, dist_striker_run / 150.0), 3)

            t_receive = round(max(cross_kick_sec + 0.3, t_striker_run_dur), 3)
            dist_dribble = math.hypot(striker_sx - passer_cross_sx, striker_sy - passer_cross_sy)
            t_leg1_dur = max(0.5, round(dist_dribble / 150.0, 2))
            t_leg2_dur = 0.0
            t_striker_receive = round(t_receive + t_leg1_dur, 2)

        t_pass_release = round(t_receive - pass_flight_dur, 3)
        t_pass_action_start = round(t_pass_release - cross_kick_sec, 3)
        if t_pass_action_start < 0.0:
            t_pass_action_start = 0.0
            t_pass_release = round(cross_kick_sec, 3)
            t_receive = round(t_pass_release + pass_flight_dur, 3)
            if playbook.striker_run == "finesse_spin":
                t_striker_receive = round(t_receive + t_leg2_dur, 2)
            else:
                t_striker_receive = round(t_receive + t_leg1_dur, 2)

        t_shot_contact = round(t_striker_receive + finish_contact_sec, 3)
    else:
        passer_dist = 0.0
        passer_run_dur = 0.0
        if playbook.striker_run == "finesse_spin":
            dur_spin = load_action_switch_duration(project_root, spin_action_id, 1.0)
            t_leg1_dur = max(0.4, round(dist1 / 150.0, 2))
            t_leg2_dur = max(0.4, round(dist2 / 150.0, 2))
            t_striker_receive = round(t_leg1_dur + dur_spin + t_leg2_dur, 2) if playbook.passer_setup in ["none", "solo_dribble"] else t_pass_release + pass_flight_dur
        else:
            dur_spin = 0.0
            t_leg1_dur = max(1.5, round(total_dribble_dist / 150.0, 2))
            t_leg2_dur = 0.0
            t_striker_receive = round(t_leg1_dur, 2) if playbook.passer_setup in ["none", "solo_dribble"] else t_pass_release + pass_flight_dur
        
        t_shot_contact = round(t_striker_receive + finish_contact_sec, 3)

    # Flugdauer aus trajectories (ball_and_shots.json SSOT)
    trajectories_cfg = ball_and_shots_cfg.get("trajectories", {})
    traj_key = "curveshoot" if playbook.finish_type in ["finesse", "curveshoot"] else playbook.finish_type
    trajectory_cfg = trajectories_cfg.get(traj_key, trajectories_cfg.get("power", {}))
    t_flight_dur = float(trajectory_cfg.get("flight_duration", 0.85))
    t_goal = round(t_shot_contact + t_flight_dur, 3)

    # Finish Action Offset & Shooter Placement (100% SSOT wie in corner_timeline.py)
    from pipeline.playbook_helpers import get_action_contact_screen_offset, get_shooter_placement
    p_sc_finish = get_player_scale(striker_sy, bg_ctx, player_cfg=striker_cfg)

    striker_actions_dir = project_root / "config" / "actions"
    finish_x_off, finish_y_off = get_action_contact_screen_offset(
        action_id=finish_action,
        view_id=spin_target_view if playbook.striker_run == "finesse_spin" else striker_finish_view,
        p_scale=p_sc_finish,
        actions_dir=striker_actions_dir
    )

    striker_kick_sx = round(striker_sx + finish_x_off, 1)
    striker_kick_sy = round(striker_sy + finish_y_off, 1)

    # 100% SSOT: Anker 3 (striker_sx, striker_sy) IST DIE SCHUSS/SOLE_CENTER POSITION DES STÜRMERS AUF DEM RASEN!
    striker_placement = {
        "t_kick": 0.0,
        "shooter_contact_f": finish_contact_sec * 30.0,
        "s_arr_x": striker_sx,
        "s_arr_y": striker_sy,
        "shooter_route_x": 0.0,
        "shooter_route_y": 0.0,
        "s_off_x": striker_sx,
        "s_off_y": striker_sy
    }

    if playbook.passer_setup == "flank_cross" and not playbook.striker_anchor_start:
        # Stürmer startet 80px hinter Anker 3, damit er vorwärts genau auf Anker 3 (16m-Linie) einläuft!
        striker_start_sx = striker_sx
        striker_start_sy = striker_sy + 80.0

    # ── Block & Rebound Follow-Up Resolution (SSOT) ─────────────────────────
    block_dir = getattr(playbook, "block_direction", "ins_feld")
    has_followup = bool(getattr(playbook, "has_followup", False))
    rebound_anchor = getattr(playbook, "rebound_anchor", None)
    followup_actor = getattr(playbook, "followup_actor", "striker")
    if followup_actor in ("shooter", "striker"):
        followup_actor = "striker"
    has_passer = (playbook.passer_setup not in ["none", "solo_dribble"] and bool(passer_id))
    if followup_actor == "passer" and not has_passer:
        followup_actor = "striker"
    followup_action = getattr(playbook, "followup_action", "volley")
    followup_player = getattr(playbook, "followup_player", "")
    followup_target_str = getattr(playbook, "followup_target", "goal_right_corner")
    f_ball_tx = bt["ball_tx"]
    f_ball_ty = bt["ball_ty"]
    f_ball_ty_low = bt.get("ball_ty_low", bt["ball_ty"])
    followup_flight_dur = 0.48
    t_rebound_contact = t_goal + 0.75
    rebound_target_height_z = 0.0
    _open_play_rebound = timing_cfg.get("rebound", {})

    dur_finish = get_action_duration(finish_action, 1.0)
    t_finish_end = round(t_striker_receive + dur_finish, 3)
    if has_passer:
        dur_cross = get_action_duration(cross_pass_action, 1.2 if playbook.passer_setup == "flank_cross" else 1.0)
        t_cross_end = round(t_pass_action_start + dur_cross, 3)
    else:
        dur_cross = 0.0
        t_cross_end = 0.0

    if not is_goal:
        reb_x = float(rebound_anchor.get("x", bt["ball_tx"])) if (rebound_anchor and isinstance(rebound_anchor, dict) and "x" in rebound_anchor) else bt["ball_tx"]
        reb_y = float(rebound_anchor.get("y", 805.0)) if (rebound_anchor and isinstance(rebound_anchor, dict) and "y" in rebound_anchor) else 805.0

        f_bt = resolve_ball_target(
            target_lower=followup_target_str.lower(),
            is_away_goal=is_away_goal,
            goal_targets=pitch.goal_targets,
            gk_behavior="block",
            is_goal=True,
            fallback_tx=bt["ball_tx"],
            fallback_ty=bt["ball_ty"],
        )
        f_ball_tx = f_bt["ball_tx"]
        f_ball_ty = f_bt["ball_ty"]
        f_ball_ty_low = f_bt["ball_ty_low"]

        # Follow-up flight duration (rebound anchor -> goal target)
        if hasattr(pitch, "screen_to_logical"):
            try:
                rx_l, ry_l = pitch.screen_to_logical(reb_x, reb_y)
                fx_l, fy_l = pitch.screen_to_logical(f_ball_tx, f_ball_ty_low)
                f_dist_m = math.hypot(fx_l - rx_l, fy_l - ry_l)
                f_speed = 18.0 if followup_action == "header" else 26.0
                followup_flight_dur = round(max(0.35, min(0.90, f_dist_m / f_speed)), 2)
            except Exception:
                followup_flight_dur = 0.48
        else:
            followup_flight_dur = 0.48

        if block_dir == "ins_feld" and has_followup:
            actions_dir = project_root / "config" / "actions"
            if followup_action == "header":
                f_act_id = "header"
                f_act_dur = get_action_duration("header", 2.333)
                f_contact_sec = 30.0 / 30.0
                base_reb_dur = 1.25
                deflect_speed = 9.5
            elif followup_action == "receive":
                f_act_id = "receive_r"
                f_act_dur = get_action_duration("receive_r", 1.000)
                f_contact_sec = 15.0 / 30.0
                base_reb_dur = 0.90
                deflect_speed = 11.5
            else:  # volley
                f_act_id = "powershot_r"
                f_act_dur = get_action_duration("powershot_r", 1.333)
                f_contact_sec = 13.0 / 30.0
                base_reb_dur = 0.95
                deflect_speed = 11.5

            freeze_dur = 1.2 if followup_action in ("volley", "header") else 0.8

            if hasattr(pitch, "screen_to_logical"):
                try:
                    gx_log, gy_log = pitch.screen_to_logical(bt["ball_tx"], bt.get("ball_ty_low", bt["ball_ty"]))
                    rx_log, ry_log = pitch.screen_to_logical(reb_x, reb_y)
                    reb_dist_m = math.hypot(rx_log - gx_log, ry_log - gy_log)
                    calc_dur = round(reb_dist_m / deflect_speed, 2)
                    if followup_action == "header":
                        t_reb_dur = max(1.20, min(1.45, max(calc_dur, base_reb_dur)))
                    else:
                        t_reb_dur = max(0.80, min(1.35, calc_dur))
                except Exception:
                    t_reb_dur = base_reb_dur
            else:
                t_reb_dur = base_reb_dur

            t_reb_arrive = round(t_goal + t_reb_dur, 3)
            t_act_start = round(t_reb_arrive - f_contact_sec, 3)

            if is_side_view:
                followup_view = "CAM_side_right" if is_away_goal else "CAM_side_left"
            else:
                followup_view = "CAM_back"

            f_player_scale = get_player_scale(reb_y, bg_ctx)
            c_off_x, c_off_y = get_action_contact_screen_offset(f_act_id, followup_view, f_player_scale, actions_dir)

            target_root_x = round(reb_x - c_off_x, 2)
            target_root_y = round(reb_y, 2)
            rebound_target_height_z = round(abs(c_off_y), 2)

            if followup_actor == "striker":
                dx = round(target_root_x - striker_sx, 2)
                dy = round(target_root_y - striker_sy, 2)
                dist = math.hypot(dx, dy)
                run_speed = get_player_speed("striker", bg_ctx)
                calc_dur = round(dist / max(10.0, run_speed), 3)
                sprint_dur = max(0.40, min(1.20, calc_dur))

                min_run_gap = 0.45
                if t_act_start < t_finish_end + min_run_gap:
                    t_act_start = round(t_finish_end + min_run_gap, 3)
                    t_reb_arrive = round(t_act_start + f_contact_sec, 3)
                    t_rebound_contact = t_reb_arrive

                t_sprint_start = round(t_act_start - sprint_dur, 3)
                if t_sprint_start < t_finish_end:
                    t_sprint_start = t_finish_end
                    sprint_dur = round(t_act_start - t_sprint_start, 3)

                t_idle_gap = round(max(0.0, t_sprint_start - t_finish_end), 3)
                t_rebound_contact = round(t_act_start + f_contact_sec, 3)
            elif followup_actor == "passer":
                passer_loc_x = passer_cross_sx if playbook.passer_setup == "flank_cross" else (passer_start_sx if (getattr(playbook, "passer_anchor_start", None) or playbook.passer_anchor) else passer_sx)
                passer_loc_y = passer_cross_sy if playbook.passer_setup == "flank_cross" else (passer_start_sy if (getattr(playbook, "passer_anchor_start", None) or playbook.passer_anchor) else passer_sy)
                dx_p = round(target_root_x - passer_loc_x, 2)
                dy_p = round(target_root_y - passer_loc_y, 2)
                dist_p = math.hypot(dx_p, dy_p)
                passer_speed = get_player_speed("passer", bg_ctx)
                calc_p_dur = round(dist_p / max(10.0, passer_speed), 3)
                sprint_p_dur = max(0.50, min(2.50, calc_p_dur))

                if t_act_start < t_cross_end + 0.40:
                    t_act_start = round(t_cross_end + 0.40, 3)
                    t_reb_arrive = round(t_act_start + f_contact_sec, 3)
                    t_rebound_contact = t_reb_arrive

                t_sprint_p_start = round(t_act_start - sprint_p_dur, 3)
                if t_sprint_p_start < t_cross_end:
                    t_sprint_p_start = t_cross_end
                    sprint_p_dur = round(t_act_start - t_sprint_p_start, 3)

                t_idle_gap_p = round(max(0.0, t_sprint_p_start - t_cross_end), 3)
                t_rebound_contact = round(t_act_start + f_contact_sec, 3)
            else:
                t_rebound_contact = round(t_act_start + f_contact_sec, 3)
        else:
            t_rebound_contact = round(t_goal + 0.75, 3)

    disappointed_dur = load_action_switch_duration(project_root, "disappointed", 3.1)
    if is_goal:
        total_dur = round(t_goal + 3.5, 2)
    elif block_dir == "ins_feld" and has_followup:
        req_total = max(t_act_start + f_act_dur + freeze_dur, t_rebound_contact + 1.6) if followup_action in ("volley", "header") else (t_act_start + f_act_dur + freeze_dur)
        total_dur = round(req_total, 2)
    else:
        total_dur = round(t_goal + disappointed_dur, 2)

    total_duration = total_dur
    tl["duration_sec"] = total_dur
    tl["render"]["duration_sec"] = total_dur

    # 6. Dynamische Ball-Kopplung
    mode_timeline = []
    dribble_keys: List[Dict[str, Any]] = []

    # Phase 1: Passer / Setup Ballführung
    if playbook.passer_setup == "flank_cross":
        passer_actions_dir = project_root / "config" / "actions"

        passer_dribble_keys: List[Dict[str, Any]] = []

        # Phase 1a: Flankengeber Dribble-Lauf zum Flankenort
        if passer_run_dur > 0.05:
            dribble_segments = [{
                "action": "fast_run",
                "view": passer_cam_view,
                "t_start": 0.0,
                "t_end": passer_run_dur,
                "x0": passer_start_sx,
                "y0": passer_start_sy,
                "x1": passer_cross_sx,
                "y1": passer_cross_sy,
                "bounce_profile": "dribble_standard",
            }]
            passer_dribble_keys = generate_ball_approach_keys(
                segments=dribble_segments,
                bg_ctx=bg_ctx,
                actions_dir=passer_actions_dir,
                dribble_physics=ball_and_shots_cfg.get("ball_bounce_profiles", {}),
                use_projection_scale=is_front,
            )
            for k in passer_dribble_keys:
                k["prop_mode_id"] = "ball_still"
                k["z_index"] = ball_approach_z_index
            mode_timeline.extend(passer_dribble_keys)

        # Phase 1b: Ausholphase beim Flanken-Schlag (nahtloser Übergang Dribble -> Flanken-Launch)
        if t_pass_release > passer_run_dur + 0.01:
            if passer_dribble_keys and "anim" in passer_dribble_keys[-1] and passer_dribble_keys[-1]["anim"].get("pos"):
                last_dribble_pos = passer_dribble_keys[-1]["anim"]["pos"][-1]
                last_dribble_rot = passer_dribble_keys[-1]["anim"].get("rot", [{}])[-1].get("r", 0.0)
                p1b_start = {
                    "x": float(last_dribble_pos["x"]),
                    "y": float(last_dribble_pos["y"]),
                    "ground_y": float(last_dribble_pos.get("ground_y", passer_cross_sy)),
                    "r": float(last_dribble_rot),
                }
            else:
                p1b_start = {
                    "x": passer_cross_sx,
                    "y": passer_cross_sy,
                    "ground_y": passer_cross_sy,
                    "r": 0.0,
                }
            p1b_target = {
                "x": passer_kick_sx,
                "y": passer_kick_sy,
                "ground_y": passer_cross_sy,
            }
            p1b_seg, _ = generate_ball_windup_transition(
                start_state=p1b_start,
                target_state=p1b_target,
                t_start=passer_run_dur,
                t_end=t_pass_release,
                bg_ctx=bg_ctx,
                fps=fps,
                use_projection_scale=is_front,
                z_index=ball_approach_z_index,
            )
            mode_timeline.append(p1b_seg)

        # Phase 2: Parabolische Flanken-Flugbahn in der Luft (1:1 flank_arc in ball_physics.py SSOT wie in corner_timeline.py)
        passer_cross_lx, passer_cross_ly = pitch.screen_to_logical(passer_cross_sx, passer_cross_sy)
        striker_lx, striker_ly = pitch.screen_to_logical(striker_sx, striker_sy)

        flank_segment = [{
            "action": "free_kick_r",
            "view": passer_cam_view,
            "t_start": round(t_pass_release, 3),
            "t_end": round(t_shot_contact, 3),
            "x0": passer_kick_sx,
            "y0": passer_kick_sy,
            "x1": striker_kick_sx,
            "y1": striker_kick_sy,
            "ground_y_start": passer_cross_sy,
            "ground_y_end": striker_sy,
            "x0_log": passer_cross_lx,
            "y0_log": passer_cross_ly,
            "x1_log": striker_lx,
            "y1_log": striker_ly,
            "start_z_px": passer_cross_sy - passer_kick_sy,
            "end_z_px": abs(finish_y_off),
            "bounce_profile": "flank_arc",
            "zenith_px": 220.0 * p_sc_finish,
        }]
        flank_keys = generate_ball_approach_keys(
            segments=flank_segment,
            bg_ctx=bg_ctx,
            actions_dir=passer_actions_dir,
            dribble_physics=ball_and_shots_cfg.get("ball_bounce_profiles", {}),
            use_projection_scale=is_front,
        )
        for k in flank_keys:
            k["prop_mode_id"] = "ball_still"
            k["z_index"] = Z_BALL
        mode_timeline.extend(flank_keys)
    elif playbook.passer_setup == "through_ball":
        # ── STEILPASS BALL-TIMELINE ─────────────────────────────────────────
        pass_dx = receive_ball_sx - passer_kick_sx
        rot_dir = -1.0 if pass_dx < -5.0 else 1.0
        # 1. Ruhemoment am Fuß des Passgebers (Anker 1)
        mode_timeline.append({
            "t_start": 0.0,
            "t_end": t_pass_release,
            "prop_mode_id": "ball_still",
            "z_index": ball_approach_z_index,
            "anim": {
                "pos": [{"t": 0.0, "x": passer_kick_sx, "y": passer_kick_sy, "ground_y": passer_start_sy},
                        {"t": round(t_pass_release, 3), "x": passer_kick_sx, "y": passer_kick_sy, "ground_y": passer_start_sy}],
                "scale": [{"t": 0.0, "s": 1.0}, {"t": round(t_pass_release, 3), "s": 1.0}],
                "rot": [{"t": 0.0, "r": 0.0}, {"t": round(t_pass_release, 3), "r": round(rot_dir * 180.0, 1)}]
            }
        })
        # 2. Flacher Steilpass-Bodenpass von Anker 1 (Passer-Kick-Position) zur nahtlosen Ballmitnahme-Position (receive_ball_sx/sy)
        mode_timeline.append({
            "t_start": round(t_pass_release, 3),
            "t_end": round(t_receive, 3),
            "prop_mode_id": "ball_still",
            "z_index": Z_BALL,
            "anim": {
                "pos": [{"t": 0.0, "x": passer_kick_sx, "y": passer_kick_sy, "ground_y": passer_start_sy},
                        {"t": round(pass_flight_dur, 3), "x": receive_ball_sx, "y": receive_ball_sy, "ground_y": passer_cross_sy}],
                "scale": [{"t": 0.0, "s": 1.0}, {"t": round(pass_flight_dur, 3), "s": 1.0}],
                "rot": [{"t": 0.0, "r": round(rot_dir * 180.0, 1)}, {"t": round(pass_flight_dur, 3), "r": round(rot_dir * 540.0, 1)}]
            }
        })
        # 3. Dribbling mit dem Stürmer ab Anker 3 (Ballmitnahme) bis Schusspunkt
        if playbook.passer_setup == "through_ball" and playbook.striker_run == "finesse_spin":
            dribble_segments = [
                {
                    "action": "fast_run",
                    "view": spin_target_view,
                    "t_start": round(t_receive, 3),
                    "t_end": round(t_striker_receive, 3),
                    "x0": passer_cross_sx,
                    "y0": passer_cross_sy,
                    "x1": striker_sx,
                    "y1": striker_sy,
                    "bounce_profile": "dribble_standard",
                }
            ]
        elif playbook.striker_run == "finesse_spin":
            dribble_segments = [
                {
                    "action": "fast_run",
                    "view": approach_view,
                    "t_start": round(t_receive, 3),
                    "t_end": round(t_receive + t_leg1_dur, 3),
                    "x0": passer_cross_sx,
                    "y0": passer_cross_sy,
                    "x1": striker_spin_sx,
                    "y1": striker_spin_sy,
                    "bounce_profile": "dribble_standard",
                },
                {
                    "action": spin_action_id,
                    "view": spin_view,
                    "t_start": round(t_receive + t_leg1_dur, 3),
                    "t_end": round(t_receive + t_leg1_dur + dur_spin, 3),
                    "x0": striker_spin_sx,
                    "y0": striker_spin_sy,
                    "x1": striker_spin_sx,
                    "y1": striker_spin_sy,
                    "next_x": striker_sx,
                    "next_y": striker_sy,
                },
                {
                    "action": "fast_run",
                    "view": spin_target_view,
                    "t_start": round(t_receive + t_leg1_dur + dur_spin, 3),
                    "t_end": round(t_striker_receive, 3),
                    "x0": striker_spin_sx,
                    "y0": striker_spin_sy,
                    "x1": striker_sx,
                    "y1": striker_sy,
                    "bounce_profile": "dribble_standard",
                }
            ]
        else:
            dribble_segments = [
                {
                    "action": "fast_run",
                    "view": approach_view,
                    "t_start": round(t_receive, 3),
                    "t_end": round(t_striker_receive, 3),
                    "x0": passer_cross_sx,
                    "y0": passer_cross_sy,
                    "x1": striker_sx,
                    "y1": striker_sy,
                    "bounce_profile": "dribble_standard",
                }
            ]
        actions_dir = project_root / "config" / "actions"
        dribble_keys = generate_ball_approach_keys(
            segments=dribble_segments,
            bg_ctx=bg_ctx,
            actions_dir=actions_dir,
            dribble_physics=ball_and_shots_cfg.get("ball_bounce_profiles", {}),
            use_projection_scale=is_front,
        )
        for key in dribble_keys:
            key["prop_mode_id"] = "ball_still"
            key["z_index"] = ball_approach_z_index
        mode_timeline.extend(dribble_keys)
    elif playbook.passer_setup != "none" and pass_flight_dur > 0.0:
        # Standard Passflug
        pass_dx = striker_kick_sx - passer_sx
        rot_dir = -1.0 if pass_dx < -5.0 else 1.0
        mode_timeline.append({
            "t_start": 0.0,
            "t_end": t_pass_release,
            "prop_mode_id": "ball_still",
            "z_index": ball_approach_z_index,
            "anim": {
                "pos": [{"t": 0.0, "x": round(passer_sx, 1), "y": round(passer_sy, 1)},
                        {"t": round(t_pass_release, 3), "x": round(passer_sx, 1), "y": round(passer_sy, 1)}],
                "scale": [{"t": 0.0, "s": 1.0}, {"t": round(t_pass_release, 3), "s": 1.0}],
                "rot": [{"t": 0.0, "r": 0.0}, {"t": round(t_pass_release, 3), "r": round(rot_dir * 180.0, 1)}]
            }
        })
        mode_timeline.append({
            "t_start": round(t_pass_release, 3),
            "t_end": round(t_striker_receive, 3),
            "prop_mode_id": "ball_still",
            "z_index": Z_BALL,
            "anim": {
                "pos": [{"t": round(t_pass_release, 3), "x": round(passer_sx, 1), "y": round(passer_sy, 1)},
                        {"t": round(t_striker_receive, 3), "x": striker_kick_sx, "y": striker_kick_sy}],
                "scale": [{"t": round(t_pass_release, 3), "s": 1.0}, {"t": round(t_striker_receive, 3), "s": 1.0}],
                "rot": [{"t": round(t_pass_release, 3), "r": round(rot_dir * 180.0, 1)}, {"t": round(t_striker_receive, 3), "r": round(rot_dir * 540.0, 1)}]
            }
        })
    else:
        # Solo Dribble: Ball-Approach direkt mit dem Stürmer (exakt synchron zur Laufdauer des Stürmers)
        if playbook.striker_run == "finesse_spin":
            dribble_segments = [
                # Leg 1: Dribble-Lauf vom Start zum Spin-Punkt (proportionaler Speed)
                {
                    "action": "fast_run",
                    "view": approach_view,
                    "t_start": 0.0,
                    "t_end": round(t_leg1_dur, 3),
                    "x0": striker_start_sx,
                    "y0": striker_start_sy,
                    "x1": striker_spin_sx,
                    "y1": striker_spin_sy,
                    "bounce_profile": "dribble_standard",
                },
                # Spin-Phase: Ball bleibt am Fuß während des 360° Spin
                {
                    "action": spin_action_id,
                    "view": spin_view,
                    "t_start": round(t_leg1_dur, 3),
                    "t_end": round(t_leg1_dur + dur_spin, 3),
                    "x0": striker_spin_sx,
                    "y0": striker_spin_sy,
                    "x1": striker_spin_sx,
                    "y1": striker_spin_sy,
                    "next_x": striker_sx,
                    "next_y": striker_sy,
                },
                # Leg 2: Dribble-Lauf vom Spin-Punkt zum Schusspunkt (identischer konstanter Speed)
                {
                    "action": "fast_run",
                    "view": spin_target_view,
                    "t_start": round(t_leg1_dur + dur_spin, 3),
                    "t_end": round(t_striker_receive, 3),
                    "x0": striker_spin_sx,
                    "y0": striker_spin_sy,
                    "x1": striker_sx,
                    "y1": striker_sy,
                    "bounce_profile": "dribble_standard",
                }
            ]
        else:
            dribble_segments = [
                {
                    "action": "fast_run",
                    "view": approach_view,
                    "t_start": 0.0,
                    "t_end": round(t_striker_receive, 3),
                    "x0": striker_start_sx,
                    "y0": striker_start_sy,
                    "x1": striker_sx,
                    "y1": striker_sy,
                    "bounce_profile": "dribble_standard",
                }
            ]

        actions_dir = project_root / "config" / "actions"
        dribble_keys = generate_ball_approach_keys(
            segments=dribble_segments,
            bg_ctx=bg_ctx,
            actions_dir=actions_dir,
            dribble_physics=ball_and_shots_cfg.get("ball_bounce_profiles", {}),
            use_projection_scale=is_front,
        )
        for key in dribble_keys:
            key["prop_mode_id"] = "ball_still"
            key["z_index"] = ball_approach_z_index
        mode_timeline.extend(dribble_keys)

    # Ruhemoment / Ausholphase an der Schussposition / contact_anchor (vom Eintreffen des Stürmers bis zum Schuss-Kontakt)
    shot_initial_rot = 0.0
    if playbook.passer_setup != "flank_cross" and t_shot_contact > t_striker_receive + 0.01:
        if dribble_keys and "anim" in dribble_keys[-1] and dribble_keys[-1]["anim"].get("pos"):
            last_dribble_pos = dribble_keys[-1]["anim"]["pos"][-1]
            last_dribble_rot = dribble_keys[-1]["anim"].get("rot", [{}])[-1].get("r", 0.0)
            striker_windup_start = {
                "x": float(last_dribble_pos["x"]),
                "y": float(last_dribble_pos["y"]),
                "ground_y": float(last_dribble_pos.get("ground_y", striker_sy)),
                "r": float(last_dribble_rot),
            }
        else:
            striker_windup_start = {
                "x": striker_kick_sx,
                "y": striker_kick_sy,
                "ground_y": striker_sy,
                "r": 0.0,
            }
        striker_windup_target = {
            "x": striker_kick_sx,
            "y": striker_kick_sy,
            "ground_y": striker_sy,
        }
        windup_seg, shot_initial_rot = generate_ball_windup_transition(
            start_state=striker_windup_start,
            target_state=striker_windup_target,
            t_start=round(t_striker_receive, 3),
            t_end=round(t_shot_contact, 3),
            bg_ctx=bg_ctx,
            fps=fps,
            use_projection_scale=is_front,
            z_index=ball_approach_z_index,
        )
        mode_timeline.append(windup_seg)
    elif dribble_keys and "anim" in dribble_keys[-1] and dribble_keys[-1]["anim"].get("rot"):
        shot_initial_rot = float(dribble_keys[-1]["anim"]["rot"][-1].get("r", 0.0))

    if playbook.finish_type in ["finesse", "curveshoot"]:
        lat_offset = float(trajectory_cfg.get("curve_magnitude", 15.0))
        curve_dir = 1.0 if is_left_foot else -1.0
        spin_degrees = 1080.0
    else:
        lat_offset = 0.0
        curve_dir = 0.0
        spin_degrees = 720.0

    # 7. Torwart-Kinetik & Ball-Physik auflösen (SSOT wie in freekick / finesse_shot)
    is_away_for_gk = bool(is_away_goal or getattr(pitch, "is_away", False))
    if not is_front:
        gk_view_val = "CAM_side_left" if is_away_for_gk else "CAM_side_right"
    else:
        gk_view_val = rotate_cam_view("CAM_front", view_id)

    shot_context = {
        "ball_sx": striker_kick_sx,
        "ball_sy": striker_kick_sy,
        "ball_sy_ground": striker_sy,
        "ball_tx": bt["ball_tx"],
        "ball_ty": bt["ball_ty"],
        "ball_tx_low": bt["ball_tx_low"],
        "ball_ty_low": bt["ball_ty_low"],
        "is_high": bt["is_high"],
        "target_side": bt["target_side"],
        "is_away": is_away_goal,
        "is_front": is_front,
        "gk_fake_side_step": getattr(playbook, "gk_fake_side_step", True),
        "gk_speculate_side": getattr(playbook, "gk_speculate_side", "auto"),
        "gk_view": gk_view_val,
        "force_correct": True,
        "is_goal": is_goal,
        "gk_behavior": gk_behavior,
        "zenith_meters": float(trajectory_cfg.get("zenith_meters", 2.8 if playbook.finish_type in ["chip", "header"] else 1.5)),
        "lateral_offset_logical": lat_offset,
        "curve_dir": curve_dir,
        "curve_multiplier": 1.0,
        "apex_p": float(trajectory_cfg.get("apex_p", 0.5)),
        "spin_degrees": spin_degrees,
        "initial_rot": shot_initial_rot,
        "t_kick": t_shot_contact,
        "flight_duration": t_flight_dur,
        "t_goal": t_goal,
        "total_duration": total_dur,
        "playbook_type": "open_play",
        "block_direction": block_dir,
        "has_followup": has_followup,
        "followup_actor": followup_actor,
        "followup_action": followup_action,
        "followup_target": followup_target_str if (block_dir == "ins_feld" and has_followup) else "",
        "f_ball_tx": f_ball_tx if (block_dir == "ins_feld" and has_followup) else bt["ball_tx"],
        "f_ball_ty": f_ball_ty if (block_dir == "ins_feld" and has_followup) else bt["ball_ty"],
        "f_ball_ty_low": f_ball_ty_low if (block_dir == "ins_feld" and has_followup) else bt.get("ball_ty_low", bt["ball_ty"]),
        "followup_flight_duration": followup_flight_dur,
        "rebound_anchor": rebound_anchor,
        "rebound_target_height_z": rebound_target_height_z if (block_dir == "ins_feld" and has_followup) else None,
        "rebound_cfg": _open_play_rebound,
        "t_rebound_contact": t_rebound_contact if not is_goal else (t_goal + 0.75),
    }

    gk_entity, ball_impact = resolve_goalkeeper(playbook, shot_context, pitch, bg_ctx)
    if gk_entity:
        tl["entities"].append(gk_entity)

    ball_props = resolve_shot_physics(playbook, shot_context, ball_impact, bg_ctx, pitch=pitch, fps=fps)

    # Ergänze die Anlauf-Timeline in den Ball-Props (entfernt statische Dummy-Bälle an der Schussposition vor dem Schuss)
    for prop in ball_props:
        if prop.get("prop_entity_id") == "ball":
            existing_modes = prop.get("mode_timeline", [])
            flight_modes = [m for m in existing_modes if m.get("t_start", 0.0) >= t_shot_contact - 1e-4]
            prop["mode_timeline"] = mode_timeline + flight_modes

    tl["props"].extend(ball_props)

    # 8. Stürmer-Aktionen choreografieren & Ansichts-Kontinuität
    celebration_run_view = rotate_cam_view("CAM_side_left", view_id)
    dur_finish = get_action_duration(finish_action, 1.0)
    dur_celebration = float(timing_cfg.get("post_goal", {}).get("raise_arms_dur_sec", 2.0))

    if playbook.passer_setup == "through_ball":
        # Steilpass: Stürmer läuft erst OHNE BALL von Anker 2 zu Anker 3 (t_receive)
        run_no_ball = {
            "action_id": "fast_run",
            "view": approach_view,
            "duration_sec": round(t_receive, 2),
            "loop_allowed": True,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": round(t_receive, 2), "x": round(passer_cross_sx - striker_start_sx, 1), "y": round(passer_cross_sy - striker_start_sy, 1)}
            ]
        }
        if playbook.striker_run == "finesse_spin":
            striker_finish_view = spin_target_view
            striker_actions = [
                {
                    "action_id": "fast_run",
                    "view": approach_view,
                    "duration_sec": t_run_to_turn,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": t_run_to_turn, "x": round(passer_cross_sx - striker_start_sx, 1), "y": round(passer_cross_sy - striker_start_sy, 1)}
                    ]
                },
                {
                    "action_id": turn_action_id,
                    "view": turn_view,
                    "duration_sec": dur_turn,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_turn, "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": "fast_run",
                    "view": spin_target_view,
                    "duration_sec": t_leg2_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": t_leg2_dur, "x": round(striker_sx - passer_cross_sx, 1), "y": round(striker_sy - passer_cross_sy, 1)}
                    ]
                },
                {
                    "action_id": finish_action,
                    "view": striker_finish_view,
                    "duration_sec": dur_finish,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_finish, "x": 0.0, "y": 0.0}
                    ]
                }
            ]
        else:
            striker_actions = [
                run_no_ball,
                {
                    "action_id": "fast_run",
                    "view": approach_view,
                    "duration_sec": t_leg1_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": t_leg1_dur, "x": round(striker_sx - passer_cross_sx, 1), "y": round(striker_sy - passer_cross_sy, 1)}
                    ]
                },
                {
                    "action_id": finish_action,
                    "view": striker_finish_view,
                    "duration_sec": dur_finish,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_finish, "x": 0.0, "y": 0.0}
                    ]
                }
            ]
    elif playbook.striker_run == "finesse_spin":
        striker_finish_view = spin_target_view

        striker_actions = [
            {
                "action_id": "fast_run",
                "view": approach_view,
                "duration_sec": t_leg1_dur,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": t_leg1_dur, "x": round(striker_spin_sx - striker_start_sx, 1), "y": round(striker_spin_sy - striker_start_sy, 1)}
                ]
            },
            {
                "action_id": spin_action_id,
                "view": spin_view,
                "duration_sec": dur_spin,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_spin, "x": 0.0, "y": 0.0}
                ]
            },
            {
                "action_id": "fast_run",
                "view": spin_target_view,
                "duration_sec": t_leg2_dur,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": t_leg2_dur, "x": round(striker_sx - striker_spin_sx, 1), "y": round(striker_sy - striker_spin_sy, 1)}
                ]
            },
            {
                "action_id": finish_action,
                "view": striker_finish_view,
                "duration_sec": dur_finish,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_finish, "x": 0.0, "y": 0.0}
                ]
            }
        ]
    else:
        striker_finish_view = approach_view
        if playbook.striker_run == "stand_hold":
            striker_actions = [
                {
                    "action_id": "idle",
                    "view": striker_finish_view,
                    "duration_sec": round(t_striker_receive, 2),
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": round(t_striker_receive, 2), "x": 0.0, "y": 0.0}
                    ]
                },
                {
                    "action_id": finish_action,
                    "view": striker_finish_view,
                    "duration_sec": dur_finish,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_finish, "x": 0.0, "y": 0.0}
                    ]
                }
            ]
        elif finish_action in ["scissor_kick_l", "scissor_kick_r"]:
            dur_turn_180 = load_action_switch_duration(project_root, "fast_turn_180", 0.7)
            dur_run_before_turn = round(max(0.1, t_striker_receive - dur_turn_180), 2)
            ratio_turn = dur_run_before_turn / max(0.01, t_striker_receive)
            run_x = round((striker_placement["s_off_x"] - striker_start_sx) * ratio_turn, 1)
            run_y = round((striker_placement["s_off_y"] - striker_start_sy) * ratio_turn, 1)
            turn_x = round((striker_placement["s_off_x"] - striker_start_sx) - run_x, 1)
            turn_y = round((striker_placement["s_off_y"] - striker_start_sy) - run_y, 1)

            striker_actions = [
                {
                    "action_id": "fast_run",
                    "view": approach_view,
                    "duration_sec": dur_run_before_turn,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_run_before_turn, "x": run_x, "y": run_y}
                    ]
                },
                {
                    "action_id": "fast_turn_180",
                    "view": approach_view,
                    "duration_sec": dur_turn_180,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_turn_180, "x": turn_x, "y": turn_y}
                    ]
                },
                {
                    "action_id": finish_action,
                    "view": rotate_cam_view("CAM_front", view_id_str),
                    "duration_sec": dur_finish,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_finish, "x": 0.0, "y": 0.0}
                    ]
                }
            ]
        else:
            striker_actions = [
                {
                    "action_id": "fast_run",
                    "view": approach_view,
                    "duration_sec": round(t_striker_receive, 2),
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": round(t_striker_receive, 2), "x": round(striker_placement["s_off_x"] - striker_start_sx, 1), "y": round(striker_placement["s_off_y"] - striker_start_sy, 1)}
                    ]
                },
                {
                    "action_id": finish_action,
                    "view": striker_finish_view,
                    "duration_sec": dur_finish,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": dur_finish, "x": 0.0, "y": 0.0}
                    ]
                }
            ]

    # 8. Übergangs-Drehung nach dem Schuss vor dem Jubellauf bestimmen
    celebration_run_view = resolve_actor_view_from_vectors(
        (striker_sx, striker_sy),
        (striker_sx - (150.0 if not is_away_goal else -150.0), striker_sy + 20.0),
        camera_view=view_id_str,
        fallback_view=rotate_cam_view("CAM_side_left" if not is_away_goal else "CAM_side_right", view_id_str),
        use_eight_way=use_8w,
    )
    
    # Kanonische Ausrichtung des Schusses ermitteln (CAM_back, CAM_side_right, CAM_side_left)
    canonical_finish_view = "CAM_back"
    for act in striker_actions:
        if act.get("action_id") == finish_action:
            v_str = str(act.get("view", striker_finish_view)).lower()
            if "side_right" in v_str:
                canonical_finish_view = "CAM_side_right"
            elif "side_left" in v_str:
                canonical_finish_view = "CAM_side_left"
            elif "back" in v_str:
                canonical_finish_view = "CAM_back"

    turn_action_id = None
    if not is_away_goal:
        # HOME GOAL: Spieler läuft im Jubel nach links (Kamera-Vordergrund)
        if canonical_finish_view == "CAM_back":
            turn_action_id = "turn_to_run_l"
        elif canonical_finish_view == "CAM_side_right":
            turn_action_id = "fast_turn_180"
        elif canonical_finish_view == "CAM_side_left":
            turn_action_id = None
    else:
        # AWAY GOAL: Spieler läuft im Jubel nach rechts
        if canonical_finish_view == "CAM_back":
            turn_action_id = "turn_to_run_r"
        elif canonical_finish_view == "CAM_side_left":
            turn_action_id = "fast_turn_180"
        elif canonical_finish_view == "CAM_side_right":
            turn_action_id = None

    dur_turn = 0.0
    dx_turn = 0.0
    if is_goal and turn_action_id:
        dur_turn = get_action_duration(turn_action_id, 1.0)
        # Event-Frame (turn_move) aus der Config laden (z.B. Frame 30 / 30fps = 1.0s)
        default_ev_f = 30 if "turn_to_run" in turn_action_id else 0
        turn_move_frame = load_action_event_frame(project_root, turn_action_id, "turn_move", default_frame=default_ev_f)
        t_turn_move = round(min(dur_turn, turn_move_frame / 30.0), 3)

        # Fortbewegungstempo im Jubel (100 px/sec)
        celeb_dir = -1.0 if not is_away_goal else 1.0
        v_celeb = celeb_dir * 100.0

        # Strecke, die während des restlichen Drehens (ab turn_move) zurückgelegt wird
        t_move_dur_in_turn = max(0.0, dur_turn - t_turn_move)
        dx_turn = round(v_celeb * t_move_dur_in_turn, 1)

        if t_turn_move > 0.01 and t_turn_move < dur_turn - 0.01:
            routes_turn = [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": t_turn_move, "x": 0.0, "y": 0.0},
                {"t": round(dur_turn, 3), "x": dx_turn, "y": 0.0}
            ]
        else:
            routes_turn = [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": round(dur_turn, 3), "x": dx_turn, "y": 0.0}
            ]

        striker_actions.append({
            "action_id": turn_action_id,
            "view": striker_finish_view,
            "duration_sec": dur_turn,
            "loop_allowed": False,
            "routes": routes_turn
        })

    # Jubellauf nach dem Tor oder Rebound-Nachschuss
    if is_goal:
        striker_actions.extend([
            {
                "action_id": "fast_run",
                "view": celebration_run_view,
                "duration_sec": 1.5,
                "loop_allowed": True,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": 1.5, "x": -150.0 if not is_away_goal else 150.0, "y": 0.0}
                ]
            },
            {
                "action_id": "raise_arms",
                "view": celebration_run_view,
                "duration_sec": dur_celebration,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_celebration, "x": 0.0, "y": 0.0}
                ]
            }
        ])
    elif not is_goal and block_dir == "ins_feld" and has_followup and followup_actor == "striker":
        if t_idle_gap > 0.05:
            striker_actions.append({
                "action_id": "idle",
                "duration_sec": t_idle_gap,
                "view": followup_view,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_idle_gap, "x": 0.0, "y": 0.0}]
            })
        post_idle = max(0.5, round(total_dur - (t_act_start + f_act_dur), 2))
        striker_actions.extend([
            {
                "action_id": "fast_run",
                "duration_sec": sprint_dur,
                "loop_allowed": True,
                "view": followup_view,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(sprint_dur), "x": float(dx), "y": float(dy)}]
            },
            {
                "action_id": f_act_id,
                "duration_sec": f_act_dur,
                "view": followup_view,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(f_act_dur), "x": 0.0, "y": 0.0}]
            },
            {
                "action_id": "idle",
                "duration_sec": post_idle,
                "view": followup_view,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(post_idle), "x": 0.0, "y": 0.0}]
            }
        ])
    else:
        striker_post_dur = max(0.5, round(total_dur - t_finish_end, 2))
        striker_actions.append({
            "action_id": "disappointed",
            "view": striker_finish_view,
            "duration_sec": striker_post_dur,
            "loop_allowed": False,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": striker_post_dur, "x": 0.0, "y": 0.0}
            ]
        })

    atk_club = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "")
    atk_kit = getattr(playbook, "home_kit", "home")
    def_club = getattr(playbook, "defending_team", "") or getattr(playbook, "away_team", "")
    def_kit = getattr(playbook, "away_kit", "away")

    striker_spawn_x = striker_placement["s_off_x"] if playbook.striker_run == "stand_hold" else striker_start_sx
    striker_spawn_y = striker_placement["s_off_y"] if playbook.striker_run == "stand_hold" else striker_start_sy

    striker_scale = get_player_scale(striker_spawn_y, bg_ctx, player_cfg=striker_cfg)
    tl["entities"].append({
        "entity_id": "player_striker",
        "entity_type": "player",
        "player_id": striker_id,
        "club_id": atk_club,
        "kit_id": atk_kit,
        "name": f"Striker ({striker_id})",
        "view": approach_view,
        "spawn_offset": {"x": striker_spawn_x, "y": striker_spawn_y},
        "scale_mul": striker_scale,
        "use_projection_scale": True,
        "z_index": Z_SHOOTER,
        "actions": striker_actions
    })

    # 9. Passer Entity (falls vorhanden und aktiv)
    if playbook.passer_setup not in ["none", "solo_dribble"] and passer_id:
        if playbook.passer_setup == "flank_cross":
            passer_dist = math.hypot(passer_cross_sx - passer_start_sx, passer_cross_sy - passer_start_sy)
            passer_run_dur = round(max(0.4, passer_dist / 150.0), 3) if passer_dist > 5.0 else 0.0
            
            passer_acts = []
            if passer_run_dur > 0.0:
                passer_acts.append({
                    "action_id": "fast_run",
                    "view": passer_cam_view,
                    "duration_sec": passer_run_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": passer_run_dur, "x": round(passer_cross_sx - passer_start_sx, 1), "y": round(passer_cross_sy - passer_start_sy, 1)}
                    ]
                })
            dur_cross = get_action_duration(cross_pass_action, 1.2)
            if t_pass_action_start > passer_run_dur + 0.01:
                passer_acts.append({
                    "action_id": "idle",
                    "view": passer_cam_view,
                    "duration_sec": round(t_pass_action_start - passer_run_dur, 2),
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": round(t_pass_action_start - passer_run_dur, 2), "x": 0.0, "y": 0.0}
                    ]
                })
            passer_acts.append({
                "action_id": cross_pass_action,
                "view": passer_cam_view,
                "duration_sec": dur_cross,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_cross, "x": 0.0, "y": 0.0}
                ]
            })

            if not is_goal and block_dir == "ins_feld" and has_followup and followup_actor == "passer":
                if t_idle_gap_p > 0.05:
                    passer_acts.append({
                        "action_id": "idle",
                        "view": followup_view,
                        "duration_sec": t_idle_gap_p,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_idle_gap_p, "x": 0.0, "y": 0.0}]
                    })
                post_idle_p = max(0.5, round(total_dur - (t_act_start + f_act_dur), 2))
                passer_acts.extend([
                    {
                        "action_id": "fast_run",
                        "view": followup_view,
                        "duration_sec": sprint_p_dur,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(sprint_p_dur), "x": float(dx_p), "y": float(dy_p)}]
                    },
                    {
                        "action_id": f_act_id,
                        "view": followup_view,
                        "duration_sec": f_act_dur,
                        "loop_allowed": False,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(f_act_dur), "x": 0.0, "y": 0.0}]
                    },
                    {
                        "action_id": "idle",
                        "view": followup_view,
                        "duration_sec": post_idle_p,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(post_idle_p), "x": 0.0, "y": 0.0}]
                    }
                ])
            else:
                rem_dur = round(max(0.5, total_dur - (t_pass_action_start + dur_cross)), 2)
                passer_acts.append({
                    "action_id": "idle",
                    "view": passer_cam_view,
                    "duration_sec": rem_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": rem_dur, "x": 0.0, "y": 0.0}
                    ]
                })
            
            passer_scale = get_player_scale(passer_start_sy, bg_ctx, player_cfg=passer_cfg)
            tl["entities"].append({
                "entity_id": "player_passer",
                "entity_type": "player",
                "player_id": passer_id,
                "club_id": atk_club,
                "kit_id": atk_kit,
                "name": f"Passer ({passer_id})",
                "view": passer_cam_view,
                "spawn_offset": {"x": passer_start_sx, "y": passer_start_sy},
                "scale_mul": passer_scale,
                "use_projection_scale": True,
                "z_index": Z_SHOOTER - 10.0,
                "actions": passer_acts
            })
        elif playbook.passer_setup == "through_ball":
            dur_cross = get_action_duration(cross_pass_action, 1.0)
            passer_acts = []
            if t_pass_action_start > 0.05:
                passer_acts.append({
                    "action_id": "idle",
                    "view": passer_cam_view,
                    "duration_sec": round(t_pass_action_start, 2),
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": round(t_pass_action_start, 2), "x": 0.0, "y": 0.0}
                    ]
                })
            passer_acts.append({
                "action_id": cross_pass_action,
                "view": passer_cam_view,
                "duration_sec": dur_cross,
                "loop_allowed": False,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": dur_cross, "x": 0.0, "y": 0.0}
                ]
            })

            if not is_goal and block_dir == "ins_feld" and has_followup and followup_actor == "passer":
                if t_idle_gap_p > 0.05:
                    passer_acts.append({
                        "action_id": "idle",
                        "view": followup_view,
                        "duration_sec": t_idle_gap_p,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_idle_gap_p, "x": 0.0, "y": 0.0}]
                    })
                post_idle_p = max(0.5, round(total_dur - (t_act_start + f_act_dur), 2))
                passer_acts.extend([
                    {
                        "action_id": "fast_run",
                        "view": followup_view,
                        "duration_sec": sprint_p_dur,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(sprint_p_dur), "x": float(dx_p), "y": float(dy_p)}]
                    },
                    {
                        "action_id": f_act_id,
                        "view": followup_view,
                        "duration_sec": f_act_dur,
                        "loop_allowed": False,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(f_act_dur), "x": 0.0, "y": 0.0}]
                    },
                    {
                        "action_id": "idle",
                        "view": followup_view,
                        "duration_sec": post_idle_p,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(post_idle_p), "x": 0.0, "y": 0.0}]
                    }
                ])
            else:
                rem_dur = round(max(0.5, total_dur - (t_pass_action_start + dur_cross)), 2)
                passer_acts.append({
                    "action_id": "idle",
                    "view": passer_cam_view,
                    "duration_sec": rem_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": rem_dur, "x": 0.0, "y": 0.0}
                    ]
                })
            passer_scale = get_player_scale(passer_start_sy, bg_ctx, player_cfg=passer_cfg)
            tl["entities"].append({
                "entity_id": "player_passer",
                "entity_type": "player",
                "player_id": passer_id,
                "club_id": atk_club,
                "kit_id": atk_kit,
                "name": f"Passer ({passer_id})",
                "view": passer_cam_view,
                "spawn_offset": {"x": passer_start_sx, "y": passer_start_sy},
                "scale_mul": passer_scale,
                "use_projection_scale": True,
                "z_index": Z_SHOOTER - 10.0,
                "actions": passer_acts
            })
        else:
            dur_cross = 1.2
            passer_acts = [
                {
                    "action_id": "pass_r" if "right" in playbook.passer_setup else "pass_l",
                    "view": passer_cam_view,
                    "duration_sec": dur_cross,
                    "loop_allowed": False,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": 1.2, "x": 0.0, "y": 0.0}
                    ]
                }
            ]
            if not is_goal and block_dir == "ins_feld" and has_followup and followup_actor == "passer":
                if t_idle_gap_p > 0.05:
                    passer_acts.append({
                        "action_id": "idle",
                        "view": followup_view,
                        "duration_sec": t_idle_gap_p,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_idle_gap_p, "x": 0.0, "y": 0.0}]
                    })
                post_idle_p = max(0.5, round(total_dur - (t_act_start + f_act_dur), 2))
                passer_acts.extend([
                    {
                        "action_id": "fast_run",
                        "view": followup_view,
                        "duration_sec": sprint_p_dur,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(sprint_p_dur), "x": float(dx_p), "y": float(dy_p)}]
                    },
                    {
                        "action_id": f_act_id,
                        "view": followup_view,
                        "duration_sec": f_act_dur,
                        "loop_allowed": False,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(f_act_dur), "x": 0.0, "y": 0.0}]
                    },
                    {
                        "action_id": "idle",
                        "view": followup_view,
                        "duration_sec": post_idle_p,
                        "loop_allowed": True,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": float(post_idle_p), "x": 0.0, "y": 0.0}]
                    }
                ])
            else:
                rem_dur = round(max(0.5, total_dur - dur_cross), 2)
                passer_acts.append({
                    "action_id": "idle",
                    "view": passer_cam_view,
                    "duration_sec": rem_dur,
                    "loop_allowed": True,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": rem_dur, "x": 0.0, "y": 0.0}
                    ]
                })
            passer_scale = get_player_scale(passer_sy, bg_ctx, player_cfg=passer_cfg)
            tl["entities"].append({
                "entity_id": "player_passer",
                "entity_type": "player",
                "player_id": passer_id,
                "club_id": atk_club,
                "kit_id": atk_kit,
                "name": f"Passer ({passer_id})",
                "view": passer_cam_view,
                "spawn_offset": {"x": passer_sx, "y": passer_sy},
                "scale_mul": passer_scale,
                "use_projection_scale": True,
                "z_index": Z_SHOOTER - 10.0,
                "actions": passer_acts
            })

    # Gesamtdauer festlegen (SSOT: Bei Tor -> Jubellauf; Bei Rebound Follow-Up -> Nachschuss; Bei Parade/Catch ohne Nachschuss -> Enttäuschung)
    if is_goal:
        total_dur = t_shot_contact + dur_finish + dur_turn + 1.5 + dur_celebration
    elif block_dir == "ins_feld" and has_followup:
        req_total = max(t_act_start + f_act_dur + freeze_dur, t_rebound_contact + 1.6) if followup_action in ("volley", "header") else (t_act_start + f_act_dur + freeze_dur)
        total_dur = req_total
    else:
        disappointed_dur = load_action_switch_duration(project_root, "disappointed", 3.1)
        total_dur = t_shot_contact + dur_finish + dur_turn + disappointed_dur

    tl["duration_sec"] = round(total_dur, 2)
    if "render" in tl:
        tl["render"]["duration_sec"] = round(total_dur, 2)

    # ── Follow-Up Entity (Attacker or Defender running in) ───────────────────
    if not is_goal and block_dir == "ins_feld" and has_followup and followup_actor in ("attacker", "defender"):
        role_key = "striker" if followup_actor == "attacker" else "defender"
        run_speed = get_player_speed(role_key, bg_ctx)

        if followup_actor == "attacker":
            # 1. Startposition im Spielaufbau (hinter/neben dem Stürmer, 100% onside)
            spawn_y = round(min(1320.0, max(striker_start_sy + 40.0, 1150.0)), 1)
            if target_root_x >= striker_sx:
                spawn_x = round(min(1800.0, striker_start_sx + 140.0), 1)
            else:
                spawn_x = round(max(700.0, striker_start_sx - 140.0), 1)

            # 2. Onside-Checkpoint zum Schusszeitpunkt t_shot_contact
            # Entsprechend der Abseitsregeln strikt hinter Schütze & Balllinie
            onside_y = round(max(striker_sy + 50.0, 890.0), 1)
            onside_x = round(target_root_x + (spawn_x - target_root_x) * 0.40, 1)

            # Phase 1: Mitlaufen im Angriff bis zum Schuss
            dx_adv = round(onside_x - spawn_x, 1)
            dy_adv = round(onside_y - spawn_y, 1)
            t_advance = round(max(0.40, t_shot_contact), 3)

            # Phase 2: Verzögertes Anlaufen zum Rebound-Punkt
            dx_sprint = round(target_root_x - onside_x, 1)
            dy_sprint = round(target_root_y - onside_y, 1)
            dist_sprint = math.hypot(dx_sprint, dy_sprint)
            ideal_sprint_dur = dist_sprint / max(10.0, run_speed)
            sprint_dur = round(max(0.45, min(1.30, ideal_sprint_dur)), 3)

            t_sprint_start = round(t_act_start - sprint_dur, 3)
            t_delay = round(t_sprint_start - t_shot_contact, 3)
            if t_delay < 0.10:
                t_sprint_start = t_shot_contact
                sprint_dur = round(max(0.30, t_act_start - t_sprint_start), 3)
                t_delay = 0.0

            cand_id = followup_player.strip()
            excluded_players = {passer_id, striker_id}
            if not cand_id or cand_id in excluded_players:
                if getattr(playbook.cast, "attacker", None) and playbook.cast.attacker not in excluded_players:
                    cand_id = playbook.cast.attacker
            if not cand_id or cand_id in excluded_players:
                club_json_path = project_root / "config" / "clubs" / f"{atk_club}.json"
                try:
                    cdata = json.loads(club_json_path.read_text(encoding="utf-8-sig"))
                    roster_atks = cdata.get("roster", {}).get("attackers", []) + cdata.get("roster", {}).get("field_players", [])
                    for p_atk in roster_atks:
                        if p_atk not in excluded_players:
                            cand_id = p_atk
                            break
                except Exception:
                    pass
            if not cand_id or cand_id in excluded_players:
                cand_id = "default_germany"
            f_club_id = atk_club
            f_kit_id = atk_kit
        else:  # defender
            # Defender rückt mit der Abwehrkette nach hinten
            spawn_y = round(max(780.0, striker_start_sy - 150.0), 1)
            spawn_x = round(striker_start_sx + (50.0 if target_root_x >= striker_sx else -50.0), 1)

            onside_x = round((spawn_x + target_root_x) / 2.0, 1)
            onside_y = round(max(760.0, min(840.0, striker_sy - 30.0)), 1)

            dx_adv = round(onside_x - spawn_x, 1)
            dy_adv = round(onside_y - spawn_y, 1)
            t_advance = round(max(0.40, t_shot_contact), 3)

            dx_sprint = round(target_root_x - onside_x, 1)
            dy_sprint = round(target_root_y - onside_y, 1)
            dist_sprint = math.hypot(dx_sprint, dy_sprint)
            ideal_sprint_dur = dist_sprint / max(10.0, run_speed)
            sprint_dur = round(max(0.45, min(1.30, ideal_sprint_dur)), 3)

            t_sprint_start = round(t_act_start - sprint_dur, 3)
            t_delay = round(t_sprint_start - t_shot_contact, 3)
            if t_delay < 0.10:
                t_sprint_start = t_shot_contact
                sprint_dur = round(max(0.30, t_act_start - t_sprint_start), 3)
                t_delay = 0.0

            cand_id = followup_player.strip()
            if not cand_id:
                if getattr(playbook.cast, "defender", None):
                    cand_id = playbook.cast.defender
                elif getattr(playbook.cast, "defenders", None) and len(playbook.cast.defenders) > 0:
                    cand_id = playbook.cast.defenders[0]
            if not cand_id:
                club_json_path = project_root / "config" / "clubs" / f"{def_club}.json"
                try:
                    cdata = json.loads(club_json_path.read_text(encoding="utf-8-sig"))
                    roster_defs = cdata.get("roster", {}).get("defenders", []) + cdata.get("roster", {}).get("field_players", [])
                    if roster_defs:
                        cand_id = roster_defs[0]
                except Exception:
                    pass
            if not cand_id:
                cand_id = "default_germany"
            f_club_id = def_club
            f_kit_id = def_kit

        # Action-Kette zusammenbauen
        fu_actions = [
            # 1. Mitlaufen bis zum Torschuss (Phase 1)
            {
                "action_id": "fast_run",
                "duration_sec": t_advance,
                "loop_allowed": True,
                "view": followup_view,
                "t_start": 0.0,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_advance, "x": dx_adv, "y": dy_adv}]
            }
        ]

        # 2. Verzögertes Anlaufen / Orientierungsphase (Phase 2a)
        if t_delay >= 0.10:
            fu_actions.append({
                "action_id": "idle",
                "duration_sec": t_delay,
                "loop_allowed": True,
                "view": followup_view,
                "t_start": t_shot_contact,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_delay, "x": 0.0, "y": 0.0}]
            })

        # 3. Zielsprint zum Rebound-Punkt (Phase 2b)
        fu_actions.append({
            "action_id": "fast_run",
            "duration_sec": sprint_dur,
            "loop_allowed": True,
            "view": followup_view,
            "t_start": t_sprint_start,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": sprint_dur, "x": dx_sprint, "y": dy_sprint}]
        })

        # 4. Nachschuss / Klärung (Phase 3)
        fu_actions.append({
            "action_id": f_act_id,
            "duration_sec": f_act_dur,
            "view": followup_view,
            "t_start": t_act_start,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": f_act_dur, "x": 0.0, "y": 0.0}]
        })

        # 5. Post-Action Idle
        f_post_idle = max(0.5, round(total_dur - (t_act_start + f_act_dur), 2))
        fu_actions.append({
            "action_id": "idle",
            "duration_sec": f_post_idle,
            "view": followup_view,
            "t_start": round(t_act_start + f_act_dur, 3),
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": f_post_idle, "x": 0.0, "y": 0.0}]
        })

        spawn_scale = get_player_scale(spawn_y, bg_ctx)
        followup_entity = {
            "entity_id": f"player_{followup_actor}",
            "entity_type": "player",
            "player_id": cand_id,
            "club_id": f_club_id,
            "kit_id": f_kit_id,
            "view": followup_view,
            "spawn_offset": {"x": float(spawn_x), "y": float(spawn_y)},
            "scale_mul": spawn_scale,
            "z_index": 3500.0,
            "use_projection_scale": True,
            "actions": fu_actions
        }
        tl["entities"].append(followup_entity)

    # ── 10. REGISSEUR-KAMERA (9:16 Dynamic Framing & Celebration Follow) ─────────
    _open_play_cam = timing_cfg.get("camera", {})
    is_side_view = ("side" in str(view_id_str).lower())
    if is_side_view:
        def_zoom = float(_open_play_cam.get("default_zoom_side_view_9_16", 1.15))
    else:
        def_zoom = float(_open_play_cam.get("default_zoom_9_16", 1.15))
    raw_zoom = getattr(playbook, "zoom_strength", None)
    if raw_zoom is not None and float(raw_zoom) > 0.0:
        zoom_strength = float(raw_zoom)
        if abs(zoom_strength - 1.25) < 0.01 or abs(zoom_strength - 1.70) < 0.01 or abs(zoom_strength - 1.75) < 0.01:
            zoom_strength = def_zoom
    else:
        zoom_strength = def_zoom

    cam_mode = getattr(playbook, "camera_mode", "dynamic").lower()
    tl["camera_mode"] = cam_mode
    is_static = (cam_mode == "static")

    # 1. Goal Impact Framing
    target_str_lower = getattr(playbook, "target", "goal_left_corner").lower()
    target_side = bt.get("target_side", "left" if "left" in target_str_lower else ("right" if "right" in target_str_lower else "middle"))
    is_high = bt.get("is_high", ("corner" in target_str_lower or "high" in target_str_lower))

    if is_side_view:
        goal_x_side = 2145.5 if is_away_goal else 413.5
        pan_x_side = float(_open_play_cam.get("side_view_pan_x", 20.0))
        if is_away_goal:
            impact_cam_x = round(goal_x_side - abs(pan_x_side), 2)
        else:
            impact_cam_x = round(goal_x_side + abs(pan_x_side), 2)
        impact_cam_y = round(863.5 - 60.0 + (float(_open_play_cam.get("target_pan_y_px", -45.0)) if is_high else 0.0), 2)
        smart_bx, smart_by = calculate_smart_camera_framing(
            ball_x=striker_sx,
            ball_y=striker_sy,
            target_x=goal_x_side,
            target_y=863.5,
            shooter_spawn_x=striker_sx,
            shooter_spawn_y=striker_sy,
            zoom=zoom_strength,
            bg_ctx=bg_ctx,
            cam_cfg=_open_play_cam,
            aspect_ratio=tl["render"].get("aspect_ratio", "9:16"),
            is_side_view=True
        )
        box_cam_x = smart_bx
        box_cam_y = smart_by
    else:
        goal_center_x = 1258.4
        goal_center_y = float(_open_play_cam.get("front_view_center_y", 745.0))
        corner_pan_x = float(_open_play_cam.get("corner_pan_x_px", 100.0))
        target_pan_y = float(_open_play_cam.get("target_pan_y_px", -45.0))

        if "left" in target_str_lower or target_side == "left":
            pan_x = -corner_pan_x
        elif "right" in target_str_lower or target_side == "right":
            pan_x = corner_pan_x
        else:
            pan_x = 0.0

        pan_y = target_pan_y if (is_high or "corner" in target_str_lower or "high" in target_str_lower) else (target_pan_y * 0.5)
        impact_cam_x = round(goal_center_x + pan_x, 2)
        impact_cam_y = round(goal_center_y + pan_y, 2)

        smart_bx, smart_by = calculate_smart_camera_framing(
            ball_x=striker_sx,
            ball_y=striker_sy,
            target_x=goal_center_x,
            target_y=goal_center_y,
            shooter_spawn_x=striker_sx,
            shooter_spawn_y=striker_sy,
            zoom=zoom_strength,
            bg_ctx=bg_ctx,
            cam_cfg=_open_play_cam,
            aspect_ratio=tl["render"].get("aspect_ratio", "9:16")
        )
        box_cam_x = smart_bx
        box_cam_y = smart_by

    has_passer = (playbook.passer_setup not in ["none", "solo_dribble"] and bool(passer_id))
    if has_passer:
        passer_run_zoom_delta = float(_open_play_cam.get("passer_run_zoom_delta", 0.05))
        passer_start_zoom = round(max(0.5, zoom_strength - passer_run_zoom_delta), 2)
        passer_cross_zoom = zoom_strength

        if is_side_view:
            smart_start_px, smart_start_py = calculate_smart_camera_framing(
                ball_x=passer_start_sx,
                ball_y=passer_start_sy,
                target_x=goal_x_side,
                target_y=863.5,
                shooter_spawn_x=passer_start_sx,
                shooter_spawn_y=passer_start_sy,
                zoom=passer_start_zoom,
                bg_ctx=bg_ctx,
                cam_cfg=_open_play_cam,
                aspect_ratio=tl["render"].get("aspect_ratio", "9:16"),
                is_side_view=True
            )
            passer_start_cam_x = smart_start_px
            passer_start_cam_y = smart_start_py

            smart_cross_px, smart_cross_py = calculate_smart_camera_framing(
                ball_x=passer_cross_sx,
                ball_y=passer_cross_sy,
                target_x=goal_x_side,
                target_y=863.5,
                shooter_spawn_x=passer_cross_sx,
                shooter_spawn_y=passer_cross_sy,
                zoom=passer_cross_zoom,
                bg_ctx=bg_ctx,
                cam_cfg=_open_play_cam,
                aspect_ratio=tl["render"].get("aspect_ratio", "9:16"),
                is_side_view=True
            )
            passer_cross_cam_x = smart_cross_px
            passer_cross_cam_y = smart_cross_py
        else:
            # Startpunkt Kamera-Ausschnitt: Fokus auf Flankengeber bei t=0 mit leichtem Anzoom-Start
            smart_start_px, smart_start_py = calculate_smart_camera_framing(
                ball_x=passer_start_sx,
                ball_y=passer_start_sy,
                target_x=striker_sx,
                target_y=passer_start_sy,
                shooter_spawn_x=passer_start_sx,
                shooter_spawn_y=passer_start_sy,
                zoom=passer_start_zoom,
                bg_ctx=bg_ctx,
                cam_cfg=_open_play_cam,
                aspect_ratio=tl["render"].get("aspect_ratio", "9:16")
            )
            passer_start_cam_x = smart_start_px
            passer_start_cam_y = smart_start_py

            # Flanken-Ort Kamera-Ausschnitt: Volle Ziel-Zoomstärke, Füße bei ~88% Bildhöhe
            smart_cross_px, smart_cross_py = calculate_smart_camera_framing(
                ball_x=passer_cross_sx,
                ball_y=passer_cross_sy,
                target_x=striker_sx,
                target_y=passer_cross_sy,
                shooter_spawn_x=passer_cross_sx,
                shooter_spawn_y=passer_cross_sy,
                zoom=passer_cross_zoom,
                bg_ctx=bg_ctx,
                cam_cfg=_open_play_cam,
                aspect_ratio=tl["render"].get("aspect_ratio", "9:16")
            )
            passer_cross_cam_x = smart_cross_px
            if playbook.passer_setup == "through_ball":
                # Beim Steilpass ist passer_cross der Annahmepunkt des Stürmers (volle Smart-Framing-Führung)
                passer_cross_cam_y = smart_cross_py
            else:
                # Mittelding: Sanft gedämpfte Y-Kamerafahrt (z.B. 40%), damit der Spieler sichtbar
                # in die Tiefe durch den Zoom läuft, der Rasen dominant bleibt und nicht übermäßig
                # auf die Tribüne gezoomt wird, während der Kopf sicher unter dem Scoreboard bleibt.
                passer_y_tracking_ratio = float(_open_play_cam.get("passer_y_tracking_ratio", 0.40))
                passer_cross_cam_y = round(passer_start_cam_y + passer_y_tracking_ratio * (smart_cross_py - passer_start_cam_y), 2)
    else:
        if is_side_view:
            smart_sx, smart_sy = calculate_smart_camera_framing(
                ball_x=striker_start_sx,
                ball_y=striker_start_sy,
                target_x=goal_x_side,
                target_y=863.5,
                shooter_spawn_x=striker_start_sx,
                shooter_spawn_y=striker_start_sy,
                zoom=zoom_strength,
                bg_ctx=bg_ctx,
                cam_cfg=_open_play_cam,
                aspect_ratio=tl["render"].get("aspect_ratio", "9:16"),
                is_side_view=True
            )
            start_cam_x = smart_sx
            start_cam_y = smart_sy
        else:
            smart_sx, smart_sy = calculate_smart_camera_framing(
                ball_x=striker_start_sx,
                ball_y=striker_start_sy,
                target_x=goal_center_x,
                target_y=goal_center_y,
                shooter_spawn_x=striker_start_sx,
                shooter_spawn_y=striker_start_sy,
                zoom=zoom_strength,
                bg_ctx=bg_ctx,
                cam_cfg=_open_play_cam,
                aspect_ratio=tl["render"].get("aspect_ratio", "9:16")
            )
            start_cam_x = smart_sx
            start_cam_y = smart_sy

    impact_hold = float(_open_play_cam.get("impact_hold_sec", 0.25))
    impact_zoom = round(zoom_strength + float(_open_play_cam.get("impact_zoom_boost", 0.08)), 2)
    t_impact_end = round(t_goal + impact_hold, 2)
    post_goal_tail = float(timing_cfg.get("post_goal", {}).get("post_goal_tail_sec", 0.5) if isinstance(timing_cfg.get("post_goal"), dict) else 0.5)
    t_celebrate_start = round(t_goal + post_goal_tail, 2)

    if is_static:
        tl["compensate_target_depth"] = False
        tl["camera_track"] = [
            {"t": 0.0, "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "linear"},
            {"t": round(total_dur, 2), "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "linear"}
        ]
    else:
        tl["compensate_target_depth"] = True
        if has_passer:
            cam_track = []
            has_passer_run = (passer_run_dur > 0.05 and (abs(passer_start_cam_x - passer_cross_cam_x) > 2.0 or abs(passer_start_cam_y - passer_cross_cam_y) > 2.0))
            if has_passer_run:
                # Phase 1a: Kamera zieht in X und Y mit dem Lauf des Flankengebers mit und zoomt dynamisch an.
                # Füße bleiben im unteren Drittel, Kopf bleibt sicher unter dem Scoreboard!
                cam_track.append({
                    "t": 0.0,
                    "x": passer_start_cam_x,
                    "y": passer_start_cam_y,
                    "zoom": passer_start_zoom,
                    "ease": "linear"
                })
                cam_track.append({
                    "t": round(passer_run_dur, 3),
                    "x": passer_cross_cam_x,
                    "y": passer_cross_cam_y,
                    "zoom": passer_cross_zoom,
                    "ease": "linear"
                })
                # Phase 1b: Flanken-Ausholbewegung vor dem Kickkontakt
                if t_pass_release - 0.05 > passer_run_dur + 0.02:
                    cam_track.append({
                        "t": round(t_pass_release - 0.05, 3),
                        "x": passer_cross_cam_x,
                        "y": passer_cross_cam_y,
                        "zoom": passer_cross_zoom,
                        "ease": "ease_in_out"
                    })
            else:
                # Kein Anlauf des Passgebers (z. B. Steilpass durch die Mitte aus dem Stand):
                # 1. Start auf dem Passgeber bei t=0.0 (Fokus auf dem Vorlagengeber!)
                cam_track.append({
                    "t": 0.0,
                    "x": passer_start_cam_x,
                    "y": passer_start_cam_y,
                    "zoom": zoom_strength,
                    "ease": "linear"
                })
                # 2. Kamera hält auf dem Passgeber bis zum Moment des Pass-Releases
                if t_pass_release > 0.05:
                    cam_track.append({
                        "t": round(max(0.0, t_pass_release - 0.02), 3),
                        "x": passer_start_cam_x,
                        "y": passer_start_cam_y,
                        "zoom": zoom_strength,
                        "ease": "ease_in_out"
                    })
                # 3. Wenn Steilpass mit separater Ballannahme vor dem Schuss (Anker 2 -> Dribbeln -> Anker 3):
                # Kamera gleitet mit dem Steilpass zum Stürmer bei der Ballannahme
                if playbook.passer_setup == "through_ball" and t_receive is not None and t_shot_contact > t_receive + 0.25 and (abs(passer_cross_cam_x - box_cam_x) > 10.0 or abs(passer_cross_cam_y - box_cam_y) > 10.0):
                    cam_track.append({
                        "t": round(t_receive, 3),
                        "x": passer_cross_cam_x,
                        "y": passer_cross_cam_y,
                        "zoom": zoom_strength,
                        "ease": "linear"
                    })
                    if playbook.striker_run == "finesse_spin" and dur_spin > 0.05:
                        # Kamera hält beim Spin an Anker 2 still
                        cam_track.append({
                            "t": round(t_receive + dur_spin, 3),
                            "x": passer_cross_cam_x,
                            "y": passer_cross_cam_y,
                            "zoom": zoom_strength,
                            "ease": "linear"
                        })

            # Phase 2: Weiche Gleitfahrt in den Strafraum zum Abnehmer / Stürmer
            if playbook.passer_setup == "through_ball" and t_shot_contact > t_pass_release + 0.35:
                t_pass_mid = round(t_pass_release + 0.5 * (t_shot_contact - t_pass_release), 3)
                cam_track.append({
                    "t": t_pass_mid,
                    "x": round(0.5 * (passer_start_cam_x + box_cam_x), 2),
                    "y": round(0.5 * (passer_start_cam_y + box_cam_y), 2),
                    "zoom": zoom_strength,
                    "ease": "ease_in_out"
                })
            cam_track.append({
                "t": round(t_shot_contact, 3),
                "x": box_cam_x,
                "y": box_cam_y,
                "zoom": zoom_strength,
                "ease": "ease_in_out"
            })
            # Phase 3: Pan vom Torschuss zur Zielecke
            cam_track.append({
                "t": round(t_goal, 3),
                "x": impact_cam_x,
                "y": impact_cam_y,
                "zoom": impact_zoom,
                "ease": "ease_in_out"
            })
            # Impact Hold beim Einschlag
            cam_track.append({
                "t": t_impact_end,
                "x": impact_cam_x,
                "y": impact_cam_y,
                "zoom": impact_zoom,
                "ease": "ease_in_out"
            })
        else:
            # Direktschuss / Solo-Ablauf
            cam_track = [
                {"t": 0.0, "x": start_cam_x, "y": start_cam_y, "zoom": zoom_strength, "ease": "linear"}
            ]
            if playbook.striker_run == "finesse_spin" and dur_spin > 0.05:
                # 1. Begleitung von Start bis zum Spin-Punkt (Leg 1)
                t_spin_start = round(t_leg1_dur, 3)
                t_spin_end = round(t_leg1_dur + dur_spin, 3)

                if is_side_view:
                    spin_cam_x = round(striker_spin_sx, 2)
                    spin_cam_y = round(striker_spin_sy - 60.0, 2)
                else:
                    smart_spin_px, smart_spin_py = calculate_smart_camera_framing(
                        ball_x=striker_spin_sx,
                        ball_y=striker_spin_sy,
                        target_x=striker_sx if abs(striker_sx - striker_spin_sx) > 5.0 else goal_center_x,
                        target_y=striker_sy,
                        shooter_spawn_x=striker_spin_sx,
                        shooter_spawn_y=striker_spin_sy,
                        zoom=zoom_strength,
                        bg_ctx=bg_ctx,
                        cam_cfg=_open_play_cam,
                        aspect_ratio=tl["render"].get("aspect_ratio", "9:16")
                    )
                    spin_cam_x = smart_spin_px
                    spin_cam_y = smart_spin_py

                cam_track.append({
                    "t": t_spin_start,
                    "x": spin_cam_x,
                    "y": spin_cam_y,
                    "zoom": zoom_strength,
                    "ease": "linear"
                })
                # 2. Stillstand während des Spins: Kamera hält Position exakt fest (keine Bewegung in X!)
                cam_track.append({
                    "t": t_spin_end,
                    "x": spin_cam_x,
                    "y": spin_cam_y,
                    "zoom": zoom_strength,
                    "ease": "linear"
                })
                # 3. Begleitung von Spin-Punkt bis zum Schuss (Leg 2)
                cam_track.append({
                    "t": round(t_shot_contact, 3),
                    "x": box_cam_x,
                    "y": box_cam_y,
                    "zoom": zoom_strength,
                    "ease": "linear"
                })
            else:
                if math.hypot(start_cam_x - box_cam_x, start_cam_y - box_cam_y) > 30.0:
                    cam_track.append({"t": round(t_shot_contact, 3), "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "linear"})
                else:
                    cam_track.append({"t": round(max(0.0, t_shot_contact - 0.05), 3), "x": box_cam_x, "y": box_cam_y, "zoom": zoom_strength, "ease": "ease_out"})

            cam_track.append({"t": round(t_goal, 3), "x": impact_cam_x, "y": impact_cam_y, "zoom": impact_zoom, "ease": "linear"})
            cam_track.append({"t": t_impact_end, "x": impact_cam_x, "y": impact_cam_y, "zoom": impact_zoom, "ease": "ease_in_out"})

        # Phase 4: Rebound / Follow-Up ODER Celebration
        if not is_goal and block_dir == "ins_feld" and has_followup:
            cam_track.append({
                "t": round(t_act_start, 3),
                "x": reb_x,
                "y": reb_y - 25.0,
                "zoom": zoom_strength + 0.15,
                "ease": "ease_in_out"
            })
            if followup_action in ("volley", "header"):
                t_f_goal = round(t_rebound_contact + 0.50, 3)
                cam_track.append({
                    "t": t_f_goal,
                    "x": round((f_ball_tx + reb_x) / 2.0, 2),
                    "y": round((f_ball_ty + reb_y) / 2.0 - 20.0, 2),
                    "zoom": zoom_strength,
                    "ease": "ease_in_out"
                })
                cam_track.append({
                    "t": round(total_dur, 3),
                    "x": f_ball_tx,
                    "y": round(f_ball_ty - 10.0, 2),
                    "zoom": zoom_strength + 0.1,
                    "ease": "linear"
                })
            else:
                cam_track.append({
                    "t": round(total_dur, 3),
                    "x": reb_x,
                    "y": reb_y - 25.0,
                    "zoom": zoom_strength + 0.15,
                    "ease": "linear"
                })
        else:
            cel_offset_y = get_celebration_camera_offset_y(
                zoom=zoom_strength,
                bottom_margin_pct=float(_open_play_cam.get("smart_framing_bottom_margin_pct", 0.12)),
                aspect_ratio=tl["render"].get("aspect_ratio", "9:16")
            )
            target_entity = "player_striker" if is_goal else "player_gk"
            cam_track.append({
                "t": t_celebrate_start,
                "target_id": target_entity,
                "offset_x": 0.0,
                "offset_y": cel_offset_y,
                "zoom": zoom_strength,
                "ease": "linear",
                "continuous_follow": True
            })
        tl["camera_track"] = cam_track

    tl["render"] = tl.get("render", {})
    tl["render"]["aspect_ratio"] = getattr(playbook, "aspect_ratio", "9:16")
    if getattr(playbook, "aspect_ratio", "9:16") == "16:9":
        tl.pop("camera_track", None)
        tl["compensate_target_depth"] = False

    if is_goal:
        scoring_team = getattr(playbook, "attacking_team", "") or getattr(playbook, "home_team", "home")
        scoring_pid = getattr(playbook.cast, "striker", "striker") if hasattr(playbook, "cast") else "striker"
        scorer_entity_id = f"player_{scoring_pid}"
        target_gx = 52.5 if (not is_front and is_away_goal) else -52.5
        try:
            shot_lx, shot_ly = pitch.screen_to_logical(striker_shot_sx, striker_shot_sy)
            dist_m = round(math.hypot(target_gx - shot_lx, 0.0 - shot_ly), 1)
        except Exception:
            dist_m = 16.0
        f_type = getattr(playbook, "finish_type", "power")
        if f_type in ("header", "flying_header"):
            finish_lbl = "KOPFBALL"
        elif f_type in ("scissor", "scissor_kick"):
            finish_lbl = "SEITFALLZIEHER"
        elif f_type == "chip":
            finish_lbl = "LUPFER"
        elif f_type == "volley":
            finish_lbl = "DIREKTABNAHME"
        elif dist_m >= 22.0:
            finish_lbl = "DISTANZSCHUSS"
        else:
            finish_lbl = "TOR"

        tl["goal_event"] = {
            "is_goal": True,
            "t_goal": t_goal,
            "target": getattr(playbook, "target", "goal_left_corner"),
            "scoring_team": scoring_team,
            "scorer_id": scorer_entity_id,
            "scoring_player": scoring_pid,
            "distance_m": dist_m,
            "finish_label": finish_lbl,
        }
        tl["render"]["goal_event"] = tl["goal_event"]

    if getattr(playbook, "ambient_crowd", "off") != "off":
        from pipeline.resolvers.ambient_actors import inject_ambient_actors
        inject_ambient_actors(tl, playbook, pitch, bg_ctx)

    return insert_hub_bridges_into_timeline(tl)
