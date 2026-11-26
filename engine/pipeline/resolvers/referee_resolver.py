"""
Referee Resolver Module (SSOT: config/engine/referee_settings.json)

Dedizierte Steuerzentrale und autonomer Resolver für Schiedsrichter.
Vollkommen entkoppelt von Team-Formationen, Ball-Physik und Spielereffekten.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pipeline.physics.player_physics import get_player_scale

_BASE_DIR = Path(__file__).resolve().parents[3]
_REFEREE_SETTINGS_PATH = _BASE_DIR / "config" / "engine" / "referee_settings.json"


def load_referee_settings() -> dict[str, Any]:
    """Lädt die Schiedsrichter-Steuerzentrale aus der SSOT Config."""
    if _REFEREE_SETTINGS_PATH.exists():
        with open(_REFEREE_SETTINGS_PATH, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    return {}


def resolve_referees(
    timeline: dict[str, Any],
    pitch: Any,
    view_id: str,
    bg_ctx: dict[str, Any],
    total_duration: float
) -> list[dict[str, Any]]:
    """
    Eigenständiger, vollkommen isolierter Worker für Schiedsrichter.
    Erzeugt Schiedsrichter-Entitäten und hängt sie autonom an die Timeline an.
    """
    cfg = load_referee_settings()
    if not cfg.get("enabled", False):
        return []

    referee_id = str(cfg.get("referee_id", "default_referee"))
    positions_cfg = cfg.get("positions", {})
    
    # Bestimme Ansichts-Kategorie (z.B. side_view vs front_view)
    view_key = "side_view" if "side" in str(view_id).lower() else "front_view"
    ref_list = positions_cfg.get(view_key, [])
    
    referee_entities = []
    
    for idx, ref in enumerate(ref_list):
        log_x = float(ref.get("log_x", 0.0))
        log_y = float(ref.get("log_y", 0.0))
        r_view_id = str(ref.get("view", "CAM_front"))
        y_adjust = float(ref.get("screen_offset_y", 0.0))
        
        # Geometrische Transformation über SSOT Pitch Transformer
        off_x, off_y = pitch.logical_to_screen(log_x, log_y)
        off_y += y_adjust
        
        # Echte Skalierung basierend auf der Screen-Y Tiefe
        scale_mul = get_player_scale(off_y, bg_ctx)
        z_index = int(off_y)
        
        ref_entity = {
            "entity_id": f"referee_{idx}",
            "entity_type": "player",
            "player_id": referee_id,
            "view": r_view_id,
            "spawn_offset": {"x": round(off_x, 4), "y": round(off_y, 4)},
            "scale_mul": scale_mul,
            "z_index": z_index,
            "flip_x": False if "side" in view_id else (True if r_view_id == "CAM_back" else False),
            "actions": [{ "action_id": "idle", "duration_sec": float(total_duration), "loop_allowed": True }]
        }
        
        referee_entities.append(ref_entity)
        timeline["entities"].append(ref_entity)
        
    return referee_entities
