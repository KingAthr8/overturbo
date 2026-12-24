"""Layer 0: Pure timing/config loaders for Open-Play resolvers."""
from pathlib import Path
from typing import Any, Dict, Tuple, Optional, List
import json
import math
import os


def _resolve_open_play_face_mode(face_mode: Optional[str] = None) -> str:
    """Resolves face_mode for open-play asset lookups: explicit arg -> OVERTURBO_FACE_MODE -> 'stylized'."""
    from config.path_resolver import normalize_face_mode

    if face_mode is not None:
        return normalize_face_mode(face_mode)
    env_mode = os.environ.get("OVERTURBO_FACE_MODE", "").strip()
    return normalize_face_mode(env_mode or "stylized")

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
                "header": 20,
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


def load_action_contact_timing(
    project_root: Path,
    player_id: str,
    action_id: str,
    view_id: str = "CAM_back",
    face_mode: Optional[str] = None,
) -> Tuple[float, Dict]:
    """Liest contact_frame und contact_offset/anchor SSOT-konform direkt aus der Action-Config in config/actions/."""
    from config.path_resolver import resolve_actions_output_dir
    from engine.pipeline.core.action_library import get_action_metadata
    from engine.pipeline.core.action_playback import resolve_source_action
    from engine.pipeline.core.common import resolve_action_path

    source_action_id = resolve_source_action(action_id)
    action_cfg_path = resolve_action_path(
        project_root / "config" / "actions", source_action_id, include_archived=False
    )
    cfg: Optional[Dict[str, Any]] = None
    if action_cfg_path is not None and action_cfg_path.exists():
        try:
            cfg = get_action_metadata(action_id, project_root=project_root)
        except Exception:
            try:
                cfg = json.loads(action_cfg_path.read_text(encoding="utf-8-sig"))
            except Exception:
                cfg = None

    contact_sec = 0.5
    contact_anchor = {}

    if isinstance(cfg, dict) and cfg:
        try:
            timing = cfg.get("timing", {})
            contact_frame = timing.get("contact_frame") or timing.get("kick_frame")
            fps = float(cfg.get("fps", timing.get("fps", 30.0)))

            # Ersten existierenden Sprite-Frame (.webp/.png) im aktiven Dual-Cache ermitteln
            eff_mode = _resolve_open_play_face_mode(face_mode)
            actions_root = resolve_actions_output_dir(project_root, face_mode=eff_mode)
            first_frame = int(timing.get("frame_start", 1))
            sprite_dir: Optional[Path] = None
            if actions_root.is_dir():
                nested = sorted(actions_root.glob(f"*/*/{player_id}/{source_action_id}/{view_id}"))
                if nested:
                    sprite_dir = nested[0]
                else:
                    flat = actions_root / player_id / source_action_id / view_id
                    if flat.is_dir():
                        sprite_dir = flat
            if sprite_dir is not None and sprite_dir.is_dir():
                frame_files = sorted(
                    p for p in sprite_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in (".webp", ".png")
                )
                if frame_files:
                    try:
                        first_frame = int(frame_files[0].stem)
                    except ValueError:
                        pass

            if contact_frame is not None:
                rel_frame = max(0, float(contact_frame) - float(first_frame))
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
    from engine.pipeline.core.action_playback import resolve_source_action
    from engine.pipeline.core.common import resolve_action_path

    source_action_id = resolve_source_action(action_id)
    action_cfg_path = resolve_action_path(
        project_root / "config" / "actions", source_action_id, include_archived=False
    )

    out: Dict[str, Tuple[float, float]] = {}
    if action_cfg_path is not None and action_cfg_path.exists():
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
    project_root: Path,
    player_id: str,
    action_id: str,
    requested_view: str,
    face_mode: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Prüft, ob die geforderte Action + Kamera-Ansicht im aktiven Dual-Cache existiert.
    Unterstützt sowohl die geschachtelte Struktur (`<actions_root>/*/*/<player_id>/<source_action>`)
    als auch die flache Legacy-Struktur und respektiert Reverse-Aliase über `resolve_source_action`.
    Falls der Blickwinkel in der primären Action fehlt (z.B. turn_to_run_r in CAM_back),
    wird erst geprüft, ob die gespiegelte Action (turn_to_run_l) in der gewünschten
    CAM_back Ansicht existiert, damit die Kamera-Perspektive IMMER gewahrt bleibt!
    """
    from config.path_resolver import resolve_actions_output_dir
    from engine.pipeline.core.action_playback import resolve_source_action

    eff_mode = _resolve_open_play_face_mode(face_mode)
    actions_root = resolve_actions_output_dir(project_root, face_mode=eff_mode)
    source_action_id = resolve_source_action(action_id)

    def _view_has_frames(action_dir: Path, view: str) -> bool:
        vdir = action_dir / view
        if not vdir.is_dir():
            return False
        try:
            return any(p.is_file() and p.suffix.lower() in (".webp", ".png") for p in vdir.iterdir())
        except OSError:
            return False

    # 1. Moderne geschachtelte Struktur prüfen
    matched_dirs = sorted(actions_root.glob(f"*/*/{player_id}/{source_action_id}")) if actions_root.is_dir() else []
    for md in matched_dirs:
        if _view_has_frames(md, requested_view) or (md / requested_view).is_dir():
            return action_id, requested_view

    # 2. Flache Struktur prüfen
    player_action_dir = actions_root / player_id / source_action_id
    if player_action_dir.is_dir() and (player_action_dir / requested_view).is_dir():
        return action_id, requested_view

    # Fallback für gespiegelte aktive Fuß- & Dreh-Actions in derselben geforderten Kamera-Ansicht
    fallback_map = {
        "pass_l": "pass_r",
        "pass_r": "pass_l",
        "chip_l": "chip_r",
        "chip_r": "chip_l",
        "powershot_l": "powershot_r",
        "powershot_r": "powershot_l",
        "turn_to_run_l": "turn_to_run_r",
        "turn_to_run_r": "turn_to_run_l",
    }
    fallback_action = fallback_map.get(action_id)
    if fallback_action:
        fb_source = resolve_source_action(fallback_action)
        fb_matched = sorted(actions_root.glob(f"*/*/{player_id}/{fb_source}")) if actions_root.is_dir() else []
        for fbm in fb_matched:
            if (fbm / requested_view).is_dir():
                return fallback_action, requested_view
        fb_dir = actions_root / player_id / fb_source
        if fb_dir.is_dir() and (fb_dir / requested_view).is_dir():
            return fallback_action, requested_view

    if matched_dirs:
        av = sorted(d.name for d in matched_dirs[0].iterdir() if d.is_dir() and d.name.startswith("CAM_"))
        if av:
            return action_id, av[0]

    if player_action_dir.is_dir():
        available_views = sorted(d.name for d in player_action_dir.iterdir() if d.is_dir() and d.name.startswith("CAM_"))
        if available_views:
            return action_id, available_views[0]

    return action_id, requested_view


def load_action_event_frame(project_root: Path, action_id: str, event_id: str = "turn_move", default_frame: int = 30) -> int:
    """Liest den Event-Frame (z.B. turn_move) SSOT-konform aus einer aktiven Action-Config."""
    from engine.pipeline.core.action_playback import resolve_source_action
    from engine.pipeline.core.common import resolve_action_path

    cfg_path = resolve_action_path(
        project_root / "config" / "actions", resolve_source_action(action_id), include_archived=False
    )
    if cfg_path is not None and cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            for ev in cfg.get("events", []):
                if ev.get("event_id") == event_id and "frame" in ev:
                    return int(ev["frame"])
        except Exception:
            pass
    return default_frame


def load_action_switch_duration(project_root: Path, action_id: str, default_dur: float = 1.0) -> float:
    """
    Liest die exakte Dauer der Action bis zum Action-Switch SSOT-konform über
    `action_library.get_action_metadata()` (ohne ungefiltertes `rglob` auf `_archived/`).
    Berechnet getrimmte Actions exakt als `(frame_end - frame_start + 1) / fps`.
    """
    from engine.pipeline.core.action_library import get_action_metadata

    try:
        cfg = get_action_metadata(action_id, project_root=project_root)
    except Exception:
        return default_dur

    try:
        timing = cfg.get("timing") or {}
        fps = float(timing.get("fps", 30.0) or 30.0)
        if fps <= 0:
            return default_dur
        f_start = int(timing.get("frame_start", 1))

        # 1. Event-Check (z.B. event_id == "spin_move" oder "turn_move")
        for ev in cfg.get("events", []):
            if "frame" in ev and ev.get("event_id") in ["spin_move", "turn_move", "switch"]:
                ev_f = int(ev["frame"])
                return round(max(1, ev_f - f_start + 1) / fps, 3)

        # 2. Playbook-Check (chain_at_frame oder use_frames[1])
        pb = cfg.get("playbook", {})
        if "chain_at_frame" in pb:
            chain_f = int(pb["chain_at_frame"])
            return round(max(1, chain_f - f_start + 1) / fps, 3)
        if "use_frames" in pb and len(pb["use_frames"]) > 1:
            u_start = int(pb["use_frames"][0])
            u_end = int(pb["use_frames"][1])
            return round(max(1, u_end - u_start + 1) / fps, 3)

        # 3. Timing-Check: getrimmte Dauer (frame_end - frame_start + 1) / fps
        if "frame_end" in timing:
            f_end = int(timing["frame_end"])
            return round(max(1, f_end - f_start + 1) / fps, 3)
    except Exception:
        pass
    return default_dur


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

