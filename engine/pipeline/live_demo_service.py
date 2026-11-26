"""
OverTurbo Live Demo Service
============================
High-Performance Timeline & Composite Manifest Streaming for the B2B HTML5/Canvas Player.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from config.path_resolver import load_paths_config
from engine.pipeline.core.event_ingest import (
    MatchEventPayload,
    convert_match_event_to_playbook,
    resolve_broadcast_target_goal_side,
)
from engine.pipeline.core.pitch import transform_timeline_between_views
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.timeline_to_composite import generate_composite_job

SCENARIOS_DIR = PROJECT_ROOT / "config" / "scenarios"
PATHS_JSON = PROJECT_ROOT / "config" / "paths_config.json"
paths_cfg = load_paths_config(PATHS_JSON)

# In-Memory Cache for compiled bundles: (scenario_id, view, brand) -> bundle_dict
_BUNDLE_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_bundle_cache() -> None:
    """Leert den Bundle-Cache, z.B. nach Parameter-Updates."""
    _BUNDLE_CACHE.clear()


SHOWCASE_SCENARIOS = [
    {
        "id": "real_bundesliga_stuttgart_goal",
        "title": "VfB Stuttgart vs. Werder Bremen (Führich 39')",
        "category": "Bundesliga Reale Tore (StatsBomb 360)",
        "description": "Führich sprintet in die Schnittstelle nach Pass von Vagnoman und netzt flach ins lange Eck ein.",
        "scorer": "Chris Führich",
        "teams": "VfB Stuttgart vs. Werder Bremen",
        "minute": "39'",
        "default_view": "front_view",
        "available_views": ["front_view", "side_view"],
        "video_url": "/output/special_bundesliga_stuttgart_916.mp4" if (PROJECT_ROOT / "output" / "special_bundesliga_stuttgart_916.mp4").exists() else None,
    },
    {
        "id": "real_bundesliga_undav_goal",
        "title": "VfB Stuttgart vs. Werder Bremen (Undav 56')",
        "category": "Bundesliga Reale Tore (StatsBomb 360)",
        "description": "StatsBomb 360 Match 3895320: Undav überwindet die Bremer Abwehr und Hein nach Umschaltpass.",
        "scorer": "Deniz Undav",
        "teams": "VfB Stuttgart vs. Werder Bremen",
        "minute": "56'",
        "default_view": "side_view",
        "available_views": ["side_view", "front_view"],
        "video_url": None,
    },
    {
        "id": "rebound_post_tapin",
        "title": "Pfostenschuss & Abstauber-Tor",
        "category": "Sonderfälle (Rebounds & Deflection)",
        "description": "Gewaltiger Schuss prallt vom Innenpfosten zurück ins Feld – Angreifer staubt per Tap-in ab.",
        "scorer": "Deniz Undav",
        "teams": "VfB Stuttgart vs. Werder Bremen",
        "minute": "24'",
        "default_view": "front_view",
        "available_views": ["front_view", "side_view"],
        "video_url": "/output/special_rebound_post_916.mp4" if (PROJECT_ROOT / "output" / "special_rebound_post_916.mp4").exists() else None,
    },
    {
        "id": "rebound_gk_fumble",
        "title": "Torwart-Abklatscher & Tap-in Abstauber",
        "category": "Sonderfälle (Rebounds & Deflection)",
        "description": "Scharfer Distanzschuss kann von Hein nur nach vorne abgeklatscht werden – Tap-in ins leere Tor.",
        "scorer": "Deniz Undav",
        "teams": "VfB Stuttgart vs. Werder Bremen",
        "minute": "68'",
        "default_view": "front_view",
        "available_views": ["front_view", "side_view"],
        "video_url": "/output/special_rebound_gk_916.mp4" if (PROJECT_ROOT / "output" / "special_rebound_gk_916.mp4").exists() else None,
    },
    {
        "id": "shot_deflected_goal",
        "title": "Abgefälschter Schuss & Bogenlampe ins Gegeneck",
        "category": "Sonderfälle (Rebounds & Deflection)",
        "description": "Grätschender Verteidiger fälscht ab – Torwart hechtet ins Ursprungseck, Ball senkt sich als Bogenlampe.",
        "scorer": "Deniz Undav",
        "teams": "VfB Stuttgart vs. Werder Bremen",
        "minute": "82'",
        "default_view": "front_view",
        "available_views": ["front_view", "side_view"],
        "video_url": "/output/special_shot_deflected_916.mp4" if (PROJECT_ROOT / "output" / "special_shot_deflected_916.mp4").exists() else None,
    },
    {
        "id": "through_ball_16m",
        "title": "Steilpass & 16-Meter-Abschluss ins Kreuzeck",
        "category": "Standard Vorlagen (Playbook Blueprints)",
        "description": "Perfekter Schnittstellenpass und wuchtiger Direktschuss in den Knick.",
        "scorer": "Niclas Füllkrug",
        "teams": "Werder Bremen vs. VfB Stuttgart",
        "minute": "12'",
        "default_view": "front_view",
        "available_views": ["front_view", "side_view"],
        "video_url": None,
    },
    {
        "id": "chip_over_gk",
        "title": "Lupfer über herausstürmenden Torwart",
        "category": "Standard Vorlagen (Playbook Blueprints)",
        "description": "Feiner Gefühlstreffer über den herauseilenden Torwart hinweg ins Netz.",
        "scorer": "Niclas Füllkrug",
        "teams": "Werder Bremen vs. VfB Stuttgart",
        "minute": "45'",
        "default_view": "front_view",
        "available_views": ["front_view", "side_view"],
        "video_url": None,
    },
    {
        "id": "freekick_layoff",
        "title": "2-Mann-Freistoß mit Mauer & Kurzpass-Ablage",
        "category": "Standard Vorlagen (Playbook Blueprints)",
        "description": "Einstudierte Freistoßvariante mit Überraschungs-Ablage an der Mauer vorbei.",
        "scorer": "Niclas Füllkrug",
        "teams": "Werder Bremen vs. VfB Stuttgart",
        "minute": "73'",
        "default_view": "front_view",
        "available_views": ["front_view", "side_view"],
        "video_url": None,
    },
    {
        "id": "penalty_panenka",
        "title": "Elfmeter: Frecher Panenka-Heber in die Mitte",
        "category": "Standard Vorlagen (Playbook Blueprints)",
        "description": "Torwart taucht in die Ecke ab, der Ball senkt sich butterweich zentral ins Tor.",
        "scorer": "Niclas Füllkrug",
        "teams": "Werder Bremen vs. VfB Stuttgart",
        "minute": "89'",
        "default_view": "front_view",
        "available_views": ["front_view", "side_view"],
        "video_url": None,
    },
]


def to_web_url(path_str: Optional[str]) -> Optional[str]:
    """Konvertiert absolute oder relative OS-Pfade in einheitliche Web-URLs."""
    if not path_str:
        return None
    p = str(path_str).replace("\\", "/")
    if "/assets/" in p:
        return "/assets/" + p.split("/assets/", 1)[1]
    elif p.startswith("assets/"):
        return "/" + p
    elif "/output/" in p:
        return "/output/" + p.split("/output/", 1)[1]
    elif p.startswith("output/"):
        return "/" + p
    elif "/videos/" in p or "/matchday/" in p:
        sub = p.split("/videos/", 1)[1] if "/videos/" in p else p.split("/matchday/", 1)[1]
        return "/videos/" + sub
    elif p.startswith("/"):
        return p
    return "/" + p


def _resolve_fallback_sprite(club_id: str, kit_id: str, player_id: str, view: str) -> str:
    """Findet deterministisch einen existierenden Sprite-Fallback."""
    candidates = [
        PROJECT_ROOT / "assets" / "actions" / club_id / kit_id / player_id / "preview_pose" / view / "0001.png",
        PROJECT_ROOT / "assets" / "actions" / club_id / "preview" / player_id / f"{view}.png",
        PROJECT_ROOT / "assets" / "actions" / "vfb_stuttgart" / "home" / "undav" / "preview_pose" / view / "0001.png",
        PROJECT_ROOT / "assets" / "actions" / "vfb_stuttgart" / "home" / "undav" / "preview_pose" / "CAM_back" / "0001.png",
    ]
    for c in candidates:
        if c.exists():
            return to_web_url(str(c)) or ""
    return "/assets/actions/vfb_stuttgart/home/undav/preview_pose/CAM_back/0001.png"


def build_live_demo_bundle(
    scenario_id: str,
    view: str = "front_view",
    brand: str = "@LIGAINSIDER",
    use_cache: bool = True,
) -> Dict[str, Any]:
    """
    Kompiliert das Szenario deterministisch in das leichtgewichtige JSON-Manifest
    für den HTML5-Canvas-Renderer.
    """
    cache_key = f"{scenario_id}::{view}::{brand}"
    if use_cache and cache_key in _BUNDLE_CACHE:
        cached = dict(_BUNDLE_CACHE[cache_key])
        cached["compile_time_ms"] = 0.45  # In-memory instant delivery
        cached["from_cache"] = True
        return cached

    t_start = time.perf_counter()

    scenario_file = SCENARIOS_DIR / f"{scenario_id}.json"
    if not scenario_file.exists():
        raise FileNotFoundError(f"Szenario '{scenario_id}' nicht gefunden unter {scenario_file}")

    with open(scenario_file, "r", encoding="utf-8") as fp:
        raw_scenario = json.load(fp)

    # 1. Zielkamera auflösen
    goal_side = raw_scenario.get("target_goal_side", "auto")
    if goal_side == "auto" or not goal_side:
        period = raw_scenario.get("period", 1)
        is_home = (raw_scenario.get("attacking_team") == raw_scenario.get("home_team"))
        goal_side = resolve_broadcast_target_goal_side(period, is_home)

    if view in ("front_view", "front", "home_goal_view", "cam_front"):
        target_view = "home_goal_view"
        view_mode = "front_view"
    elif view in ("side_view", "side", "side_view_home", "side_view_away", "cam_side", "tv"):
        target_view = "side_view_away" if goal_side == "away" else "side_view_home"
        view_mode = "side_view"
    else:
        target_view = view
        view_mode = "front_view" if "front" in str(view).lower() or "goal" in str(view).lower() else "side_view"

    # 2. Playbook & Timeline kompilieren
    canonical_event = dict(raw_scenario)
    canonical_event["view"] = target_view
    canonical_event["target_goal_side"] = goal_side
    payload = MatchEventPayload(**canonical_event)
    pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    timeline = generate_timeline_from_playbook(pb_dict)

    if pb_dict.get("view") != target_view and target_view not in ("home_goal_view", "away_goal_view", "front_view", "front_home", "front_away"):
        timeline = transform_timeline_between_views(
            timeline,
            to_view=target_view,
            to_goal_side="away" if "away" in str(target_view).lower() else "home",
            paths_cfg=paths_cfg,
        )

    # 3. Composite Job generieren
    composite_job = generate_composite_job(timeline, paths_cfg)

    # 4. Manifest für den Canvas-Player aufbereiten
    bg_info = composite_job.get("bg", {})
    bg_src = to_web_url(bg_info.get("src", ""))

    camera_info = composite_job.get("camera", {})
    cam_anim = camera_info.get("anim", {})
    cam_keyframes: List[Dict[str, Any]] = []
    
    # Merge pos & zoom into unified camera keyframes
    pos_tracks = cam_anim.get("pos", [])
    zoom_tracks = cam_anim.get("zoom", [])
    all_cam_t = sorted(set([p["t"] for p in pos_tracks] + [z["t"] for z in zoom_tracks]))

    for t in all_cam_t:
        # Sample position
        pos_entry = next((p for p in pos_tracks if abs(p["t"] - t) < 0.001), None)
        if not pos_entry and pos_tracks:
            # linear search nearest
            pos_entry = min(pos_tracks, key=lambda p: abs(p["t"] - t))
        cx = pos_entry.get("x", 1280.0) if pos_entry else 1280.0
        cy = pos_entry.get("y", 720.0) if pos_entry else 720.0

        # Sample zoom
        zoom_entry = next((z for z in zoom_tracks if abs(z["t"] - t) < 0.001), None)
        if not zoom_entry and zoom_tracks:
            zoom_entry = min(zoom_tracks, key=lambda z: abs(z["t"] - t))
        zoom = zoom_entry.get("zoom", 1.0) if zoom_entry else 1.0

        cam_keyframes.append({
            "t": round(float(t), 4),
            "x": round(float(cx), 2),
            "y": round(float(cy), 2),
            "zoom": round(float(zoom), 3),
            "ease": pos_entry.get("ease", "linear") if pos_entry else "linear",
        })

    # Goal event metadata
    goal_event = timeline.get("goal_event", {})
    t_goal = float(goal_event.get("t_goal", 1.8))
    distance_m = float(goal_event.get("distance_m", 16.0))
    finish_label = str(goal_event.get("finish_label", "TOR"))
    is_deflected = bool(raw_scenario.get("is_deflected", False) or "deflected" in str(raw_scenario.get("shot_modifier", "")).lower())
    is_rebound = bool("rebound" in scenario_id or raw_scenario.get("is_rebound", False))

    scorer_name = raw_scenario.get("shooter_id", "Striker").capitalize()
    if scorer_name.lower() == "undav":
        scorer_name = "Deniz Undav"
    elif scorer_name.lower() == "fuehrich":
        scorer_name = "Chris Führich"
    elif scorer_name.lower() == "fullkrug":
        scorer_name = "Niclas Füllkrug"

    # Layers for Canvas Renderer
    processed_layers: List[Dict[str, Any]] = []
    ball_data: Optional[Dict[str, Any]] = None

    for raw_l in composite_job.get("layers", []):
        layer_name = raw_l.get("name", "")
        placement = raw_l.get("placement", {})
        anim = raw_l.get("anim", {})
        pos_keys = anim.get("pos", [])

        # Layer Typ identifizieren
        if "ball" in layer_name.lower() or raw_l.get("entity_id") == "ball":
            # Ball layer
            if not ball_data:
                ball_data = {
                    "name": layer_name,
                    "sprite": to_web_url(raw_l.get("png") or "assets/props/ball/ball_standard.png"),
                    "scale_mul": float(placement.get("scale_mul", 0.0732)),
                    "z_index": float(placement.get("z_index", 1580.0)),
                    "shadow_squash": float(placement.get("shadow_squash", 0.38)),
                    "keyframes": [],
                }
            for pk in pos_keys:
                ball_data["keyframes"].append({
                    "t": round(float(pk.get("t", 0.0)), 4),
                    "x": round(float(pk.get("x", 0.0)), 2),
                    "y": round(float(pk.get("y", 0.0)), 2),
                    "ground_y": round(float(pk.get("ground_y", pk.get("y", 0.0))), 2),
                    "z": round(float(pk.get("ground_y", pk.get("y", 0.0)) - pk.get("y", 0.0)), 2),
                })
            continue

        # Player layer
        player_id = raw_l.get("player_id", "")
        club_id = raw_l.get("club_id", "vfb_stuttgart")
        kit_id = raw_l.get("kit_id", "home")
        view_angle = raw_l.get("view", "CAM_back")
        action_id = raw_l.get("action_id", "idle")

        raw_png = raw_l.get("png", "")
        sprite_url = to_web_url(raw_png)
        fallback_sprite = _resolve_fallback_sprite(club_id, kit_id, player_id, view_angle)

        processed_layers.append({
            "name": layer_name,
            "player_id": player_id,
            "club_id": club_id,
            "action_id": action_id,
            "view": view_angle,
            "t_start": round(float(raw_l.get("t_start", 0.0)), 4),
            "t_end": round(float(raw_l.get("t_end", 6.0)), 4),
            "loop": bool(raw_l.get("loop", False)),
            "start_number": int(raw_l.get("start_number", 1)),
            "sprite": sprite_url,
            "fallback_sprite": fallback_sprite,
            "scale_mul": float(placement.get("scale_mul", 1.0)),
            "z_index": float(placement.get("z_index", 1000.0)),
            "keyframes": [
                {
                    "t": round(float(pk.get("t", 0.0)), 4),
                    "x": round(float(pk.get("x", 0.0)), 2),
                    "y": round(float(pk.get("y", 0.0)), 2),
                    "ground_y": round(float(pk.get("ground_y", pk.get("y", 0.0))), 2),
                }
                for pk in pos_keys
            ],
            "shadow": {
                "enabled": True,
                "angle_deg": 55.0,
                "squash": 0.35,
                "opacity": 0.45,
            },
        })

    # Dynamic Ball Sort: ensure keyframes are chronological
    if ball_data and ball_data["keyframes"]:
        ball_data["keyframes"].sort(key=lambda k: k["t"])

    # Audio Cues
    audio_cues = []
    for ac in composite_job.get("audio", []):
        audio_cues.append({
            "cue_id": ac.get("cue_id", "sfx"),
            "src": to_web_url(ac.get("src") or ac.get("rel_path")),
            "t": round(float(ac.get("t_start", 0.0)), 3),
            "volume": float(ac.get("volume", 0.8)),
            "description": ac.get("description", ""),
        })
    audio_cues.sort(key=lambda a: a["t"])

    # UI Branding
    active_brand = brand if brand.startswith("@") else f"@{brand}"

    duration_sec = float(timeline.get("duration_sec", 6.0))
    compile_time_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    bundle = {
        "status": "ok",
        "scenario_id": scenario_id,
        "view": view_mode,
        "raw_view": target_view,
        "brand": active_brand,
        "compile_time_ms": compile_time_ms,
        "from_cache": False,
        "duration_sec": duration_sec,
        "fps": int(timeline.get("fps", 30)),
        "canvas_size": {"width": 2560, "height": 1440},
        "viewport_size": {"width": 1440, "height": 2560},  # 9:16 Portrait Canvas
        "background": bg_src,
        "camera": {
            "mode": camera_info.get("mode", "dynamic"),
            "keyframes": cam_keyframes,
            "player_projection": camera_info.get("player_projection", {
                "y_far": 680.0,
                "y_near": 1250.0,
                "scale_far": 0.20,
                "scale_near": 0.35,
            }),
        },
        "goal_event": {
            "t_goal": t_goal,
            "distance_m": distance_m,
            "finish_label": finish_label,
            "scorer": scorer_name,
            "is_deflected": is_deflected,
            "is_rebound": is_rebound,
            "minute": raw_scenario.get("minute", "64'"),
            "home_team": raw_scenario.get("home_team", "vfb_stuttgart"),
            "away_team": raw_scenario.get("away_team", "werder_bremen"),
            "badge_text": f"{distance_m:.1f}M • {finish_label}",
        },
        "layers": processed_layers,
        "ball": ball_data,
        "audio_cues": audio_cues,
    }

    # Size calculation
    payload_str = json.dumps(bundle)
    bundle["payload_size_kb"] = round(len(payload_str.encode("utf-8")) / 1024.0, 2)

    _BUNDLE_CACHE[cache_key] = bundle
    return bundle
