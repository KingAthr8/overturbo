from typing import Dict, Any, Tuple
from pathlib import Path
import json

_BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent   # = project root
_PLAYER_DEFAULTS: Dict[str, Any] = {}
try:
    _PLAYER_DEFAULTS = json.loads(
        (_BASE_DIR / "config" / "engine" / "player_defaults.json").read_text(encoding="utf-8-sig")
    )
except Exception:
    pass

_BASE_SCALE_FRONT: float = float(_PLAYER_DEFAULTS.get("base_scale", {}).get("front_view", 1.0))
_BASE_SCALE_SIDE: float = float(_PLAYER_DEFAULTS.get("base_scale", {}).get("side_view", 1.0))
_HEIGHT_REF_CM: float = float(_PLAYER_DEFAULTS.get("height_reference_cm", 180.0))


_GK_PHYS_SPAWN: Dict[str, Any] = {}
try:
    _GK_PHYS_SPAWN = json.loads(
        (_BASE_DIR / "config" / "gk" / "gk_physics.json").read_text(encoding="utf-8-sig")
    ).get("spawn", {})
except Exception:
    pass

def _load_player_defaults() -> Dict[str, Any]:
    try:
        cfg_path = _BASE_DIR / "config" / "engine" / "player_defaults.json"
        if cfg_path.exists():
            return json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except Exception:
        pass
    return {}

def load_player_config(player_id: str, project_root: Path = None) -> Dict[str, Any]:
    """Loads player configuration from config/players or leagues/**/configs/players, supporting recursive search."""
    if not player_id:
        return {}
    base = project_root or _BASE_DIR
    
    # 1. Check leagues/ first (SSOT for league squads)
    leagues_dir = base / "leagues"
    if leagues_dir.exists():
        try:
            matches = list(leagues_dir.glob(f"**/players/{player_id}.json"))
            if matches:
                return json.loads(matches[0].read_text(encoding="utf-8-sig"))
        except Exception:
            pass

    # 2. Check config/players
    p_dir = base / "config" / "players"
    exact = p_dir / f"{player_id}.json"
    if exact.exists():
        try:
            return json.loads(exact.read_text(encoding="utf-8-sig"))
        except Exception:
            return {}
    try:
        matches = list(p_dir.glob(f"**/{player_id}.json"))
        if matches:
            return json.loads(matches[0].read_text(encoding="utf-8-sig"))
    except Exception:
        pass
    return {}

def get_player_scale(
    y_ground: float,
    bg_ctx: Dict[str, Any],
    player_cfg: Dict[str, Any] = None,
    explicit_scale_mul: float = None,
    include_depth_projection: bool = True
) -> float:
    """
    Calculates the final baked scale for a player based on their logical ground Y coordinate.
    Combines base scale rules, global player_scale, physical height, player config scale, and dynamic depth projection.
    """
    if not bg_ctx:
        bg_ctx = {}
    
    p_defaults = _load_player_defaults()
    base_scale_cfg = p_defaults.get("base_scale", {})
    base_scale_front = float(base_scale_cfg.get("front_view", 1.0))
    base_scale_side  = float(base_scale_cfg.get("side_view",  1.0))
    height_ref_cm    = float(p_defaults.get("height_reference_cm", 180.0))

    view_id = str(bg_ctx.get("view_id", "")).strip().lower()
    from pipeline.core.common import normalize_view_id
    try:
        norm_view = normalize_view_id(view_id)
    except Exception:
        norm_view = view_id
    is_front = norm_view == "front_view" or "front" in norm_view or "goal" in norm_view

    # Base scale — aus config/engine/player_defaults.json (SSOT)
    if explicit_scale_mul is not None:
        base_scale = float(explicit_scale_mul)
    else:
        base_scale = base_scale_front if is_front else base_scale_side
            
    # Apply global playbook scale
    global_scale = float(bg_ctx.get("player_scale", 1.0))
    
    # Apply player config scale and physical height modifier — Referenz aus config (SSOT)
    cfg_scale = 1.0
    height_factor = 1.0
    if player_cfg:
        raw_scale = player_cfg.get("scale") or player_cfg.get("player_scale") or player_cfg.get("scale_mul")
        if raw_scale is not None:
            try:
                cfg_scale = float(raw_scale)
            except (ValueError, TypeError):
                pass
        height_cm = float(player_cfg.get("height_cm", height_ref_cm))
        height_factor = height_cm / height_ref_cm

    # Dynamic depth perspective scale based on y_ground
    depth_scale = 1.0
    if include_depth_projection and y_ground is not None:
        used_3d_cam = False
        if norm_view in ("front_view", "goal_review"):
            try:
                from pipeline.core.pitch import get_camera_px_per_meter_at_screen_y, PLAYER_SCALE_PER_PPM
                ppm = get_camera_px_per_meter_at_screen_y(norm_view, float(y_ground))
                if ppm is not None and ppm > 1.0:
                    depth_scale = max(0.12, min(1.80, float(ppm) * PLAYER_SCALE_PER_PPM))
                    used_3d_cam = True
            except Exception:
                used_3d_cam = False

        if not used_3d_cam:
            proj = bg_ctx.get("player_projection")
            if not proj:
                def_proj = _PLAYER_DEFAULTS.get("default_projection", {})
                proj_key = "front_view" if is_front else "side_view"
                proj = def_proj.get(proj_key)

            if proj:
                y_far = float(proj.get("y_far", 944.0 if not is_front else 707.0))
                y_near = float(proj.get("y_near", 1317.0 if not is_front else 1296.0))
                scale_far = float(proj.get("scale_far", 0.1778 if not is_front else 0.2489))
                scale_near = float(proj.get("scale_near", 0.2844 if not is_front else 0.4587))

                if y_ground <= y_far:
                    depth_scale = scale_far
                elif y_ground >= y_near and not proj.get("unclamped_near"):
                    depth_scale = scale_near
                else:
                    p = (y_ground - y_far) / max(1e-5, y_near - y_far)
                    depth_scale = max(0.12, min(1.80, scale_far + p * (scale_near - scale_far)))
        
    return round(base_scale * global_scale * cfg_scale * height_factor * depth_scale, 4)

def get_gk_spawn_y(anchors: Dict[str, Any]) -> float:
    """
    Ermittelt die einheitliche Y-Position (Tiefen-Ebene) für den Torwart.
    Liest den Wert aus der sauberen JSON-Datenstruktur, dann aus gk_physics.json Offsets.
    """
    if "gk_landing_line" in anchors:
        return float(anchors["gk_landing_line"]["y"])
        
    # Fallback auf spezifische GK Anker in der JSON
    for key in anchors.keys():
        if key.endswith("_gk"):
            return float(anchors[key]["y"])
            
    # Legacy Fallback: goal_line + Offset (Offset aus gk_physics.json, SSOT)
    if "goal_line" in anchors:
        gk_line_offset = float(_GK_PHYS_SPAWN.get("gk_line_offset", 15.0))
        return float(anchors["goal_line"]["y"]) + gk_line_offset
        
    return float(_GK_PHYS_SPAWN.get("default_fallback_y", 750.0))


def get_player_speed(role: str = "striker", bg_ctx: Dict[str, Any] = None) -> float:
    """
    Ermittelt die geschwindigkeits-relevante Bewegung (Pixel pro Sekunde) aus player_defaults.json SSOT.
    Unterstützt Rollen: 'striker', 'defender', 'celebration', 'passer'.
    Unterscheidet automatisch zwischen front_view und side_view.
    """
    view_id = str(bg_ctx.get("view_id", "")).strip().lower() if bg_ctx else "front_view"
    is_side = "side" in view_id
    view_key = "side_view" if is_side else "front_view"

    speed_cfg = _PLAYER_DEFAULTS.get("speed", {})
    px_cfg = speed_cfg.get("pixels_per_sec", {}).get(view_key, {})

    role_key = role.lower()
    if role_key in px_cfg:
        return float(px_cfg[role_key])

    # Fallback für Basiskonfiguration
    if is_side:
        if role_key == "defender":
            return float(speed_cfg.get("defender_logical_px_per_sec", 140.0))
        return float(speed_cfg.get("striker_logical_px_per_sec", 110.0))
    else:
        if role_key == "defender":
            return float(speed_cfg.get("defender_logical_px_per_sec", 115.0))
        return float(speed_cfg.get("striker_logical_px_per_sec", 85.0))