from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from .common import load_json, require


def load_cfg(cfg_dir: str | Path, cfg_id: str) -> dict[str, Any]:
    path = Path(cfg_dir) / f"{cfg_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    return load_json(path)


def resolve_anchor(bg_ctx: dict[str, Any], name: str) -> tuple[float, float]:
    anchors = require(bg_ctx, "anchors", "bg_ctx")
    if name not in anchors:
        raise KeyError(f"Unknown anchor '{name}'")
    a = anchors[name]
    return float(a["x"]), float(a["y"])


def spawn_offset(prop_ref: dict[str, Any]) -> tuple[float, float]:
    raw = prop_ref.get("spawn_offset", {}) or {}
    return float(raw.get("x", 0.0)), float(raw.get("y", 0.0))


def const_pos(x: float, y: float, duration_sec: float) -> list[dict[str, float]]:
    return [
        {"t": 0.0, "x": float(x), "y": float(y)},
        {"t": float(duration_sec), "x": float(x), "y": float(y)},
    ]


def linear_pos(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    duration_sec: float,
) -> list[dict[str, float]]:
    return [
        {"t": 0.0, "x": float(x0), "y": float(y0)},
        {"t": float(duration_sec), "x": float(x1), "y": float(y1)},
    ]


def resolve_source(prop_cfg: dict[str, Any], mode_cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    sources = require(prop_cfg, "sources", f"prop '{prop_cfg.get('id', '?')}'")
    source_key = require(mode_cfg, "source_key", f"prop_mode '{mode_cfg.get('id', '?')}'")

    if source_key not in sources:
        if "default" in sources:
            source_key = "default"
        else:
            raise KeyError(
                f"Unknown source_key '{source_key}' in prop_mode '{mode_cfg.get('id', '?')}'. "
                f"Available: {list(sources.keys())}"
            )

    src_val = sources[source_key]
    if isinstance(src_val, str):
        src_val = {"type": "png_single", "png": src_val}

    return str(source_key), copy.deepcopy(src_val)

def normalize_src(src: dict[str, Any]) -> dict[str, Any]:
    src_type = src.get("type")

    if src_type == "png_seq":
        return {
            "type": "png_seq",
            "pattern": require(src, "pattern", "prop source"),
            "start_number": int(src.get("start_number", 0)),
            "frame_count": int(src.get("frame_count", 1)),
            "loop": bool(src.get("loop", False)),
        }

    if src_type == "png_single":
        return {
            "type": "png_single",
            "png": require(src, "png", "prop source"),
        }

    # toleranter fallback
    if "pattern" in src:
        return {
            "type": "png_seq",
            "pattern": src["pattern"],
            "start_number": int(src.get("start_number", 0)),
            "frame_count": int(src.get("frame_count", 1)),
            "loop": bool(src.get("loop", False)),
        }

    if "png" in src:
        return {
            "type": "png_single",
            "png": src["png"],
        }

    raise ValueError(f"Unsupported prop source config: {src}")


def _sample_anim_at_time(anim_keys: list[dict[str, Any]], t: float, field: str) -> float:
    if not anim_keys:
        return 0.0
    keys = sorted(anim_keys, key=lambda k: float(k["t"]))
    if t <= float(keys[0]["t"]):
        return float(keys[0][field])
    if t >= float(keys[-1]["t"]):
        return float(keys[-1][field])
    for i in range(len(keys) - 1):
        t0, v0 = float(keys[i]["t"]), float(keys[i][field])
        t1, v1 = float(keys[i+1]["t"]), float(keys[i+1][field])
        if t0 <= t <= t1:
            if t1 == t0: return v0
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    return 0.0


def _sample_target_pos(segments: list[dict[str, Any]], global_t: float) -> tuple[float, float]:
    for seg in segments:
        t0 = float(seg.get("t_start", 0.0))
        t1 = float(seg.get("t_end", 0.0))
        if t0 <= global_t <= t1:
            anim = seg.get("anim", {})
            if "pos" in anim and anim["pos"]:
                return _sample_anim_at_time(anim["pos"], global_t, "x"), _sample_anim_at_time(anim["pos"], global_t, "y")
            if "x" in seg and "y" in seg:
                return float(seg["x"]), float(seg["y"])
    
    # Fallback zum Startpunkt
    if segments and "initial_pos" in segments[0]:
        return float(segments[0]["initial_pos"]["x"]), float(segments[0]["initial_pos"]["y"])
    return 0.0, 0.0




def resolve_static_anchor(prop_ref: dict[str, Any], bg_ctx: dict[str, Any], pitch: Any = None) -> tuple[float, float]:
    """
    anchor_source:
      - spawn  -> spawn_anchor + spawn_offset
      - target -> target_anchor + target_offset
    default = spawn
    """
    anchor_source = str(prop_ref.get("anchor_source", "spawn")).strip().lower()

    if anchor_source == "target":
        if pitch and "target_logical" in prop_ref:
            lx = float(prop_ref["target_logical"].get("x", 0.0))
            ly = float(prop_ref["target_logical"].get("y", 0.0))
            return pitch.logical_to_screen(lx, ly)

        target_anchor = require(prop_ref, "target_anchor", "prop segment")
        x, y = resolve_anchor(bg_ctx, str(target_anchor))
        tx = float(prop_ref.get("target_offset", {}).get("x", 0.0))
        ty = float(prop_ref.get("target_offset", {}).get("y", 0.0))
        return x + tx, y + ty

    if pitch and "spawn_logical" in prop_ref:
        lx = float(prop_ref["spawn_logical"].get("x", 0.0))
        ly = float(prop_ref["spawn_logical"].get("y", 0.0))
        return pitch.logical_to_screen(lx, ly)

    spawn_anchor_name = prop_ref.get("spawn_anchor")
    if spawn_anchor_name:
        x, y = resolve_anchor(bg_ctx, str(spawn_anchor_name))
    else:
        # If no anchor is given, assume the offset is from the world origin (0,0).
        # This is common for props whose positions are calculated absolutely in the playbook.
        x, y = 0.0, 0.0

    ox, oy = spawn_offset(prop_ref)
    return x + ox, y + oy


def build_prop_layers(
    props_cfg,
    prop_cfg_dir=None,
    prop_modes_dir=None,
    entity_segments=None,
    bg_ctx=None,
    pitch=None,
):
    if entity_segments is None:
        entity_segments = {}

    if bg_ctx is None:
        bg_ctx = {}

    layers: list[dict[str, Any]] = []

    duration_sec = float(bg_ctx.get("duration_sec", 0.0))

    for prop_ref in props_cfg:
        prop_entity_id = require(prop_ref, "prop_entity_id", "prop_ref")
        prop_id = require(prop_ref, "prop_id", f"prop '{prop_entity_id}'")
        prop_mode_id = require(prop_ref, "prop_mode_id", f"prop '{prop_entity_id}'")

        prop_cfg = load_cfg(prop_cfg_dir, prop_id)
        mode_cfg = load_cfg(prop_modes_dir, prop_mode_id)
        
        global_t_start = float(prop_ref.get("t_start", 0.0))

        source_key, src_raw = resolve_source(prop_cfg, mode_cfg)
        src = normalize_src(src_raw)

        render_defaults = prop_cfg.get("render_defaults", {})
        
        # SSOT: Falls ball_standard keine render_defaults hat, aus ball_and_shots lesen
        if not render_defaults and prop_id.startswith("ball"):
            engine_dir = Path(prop_cfg_dir).parent / "engine"
            try:
                ball_cfg = load_cfg(engine_dir, "ball_and_shots")
                render_defaults = ball_cfg.get("ball_render_defaults", {})
            except Exception:
                pass

        placement_kind = str(render_defaults.get("placement_kind", "prop_bg")).strip().lower()
        # alten Tippfehler still normalisieren
        if placement_kind == "prob_bg":
            placement_kind = "prop_bg"

        from pipeline.physics.prop_physics import get_prop_base_scale
        base_scale = get_prop_base_scale(render_defaults, bg_ctx)
            
        player_scale = float(bg_ctx.get("player_scale", 1.0))
        scale_factor = float(prop_ref.get("scale_factor", 1.0))

        placement = {
            "kind": placement_kind,
            "scale_mul": base_scale * scale_factor,
        }
        if "shadow_squash" in render_defaults:
            placement["shadow_squash"] = float(render_defaults["shadow_squash"])
        if "shadow_y_offset" in render_defaults:
            placement["shadow_y_offset"] = float(render_defaults["shadow_y_offset"])

        anim_cfg = prop_ref.get("anim", {})

        if "z_index" in prop_ref:
            placement["z_index"] = float(prop_ref["z_index"])

        if "use_projection_scale" in prop_ref:
            placement["use_projection_scale"] = bool(prop_ref["use_projection_scale"])
        elif "use_projection_scale" in render_defaults:
            placement["use_projection_scale"] = bool(render_defaults["use_projection_scale"])

        if placement.get("use_projection_scale"):
            if bg_ctx.get("prop_projection"):
                proj = bg_ctx["prop_projection"]
            elif bg_ctx.get("player_projection"):
                proj = bg_ctx["player_projection"]
            else:
                proj = {
                    "y_far": 766.5,
                    "y_near": 1440.0,
                    "scale_far": 0.5,
                    "scale_near": 1.0
                }
            placement["scale_from_y"] = copy.deepcopy(proj)

        motion = mode_cfg.get("motion")
        pos_keys = None

        if "pos" in anim_cfg:
            pos_keys = anim_cfg["pos"]
        elif "pos" in prop_ref:
            pos_keys = prop_ref["pos"]
        # ---------- FOLLOW ENTITY (Dribble / Carry) ----------
        elif motion and motion.get("type") == "follow_entity":
            target_id = require(prop_ref, "target_entity_id", f"prop '{prop_entity_id}' follow")
            segments = entity_segments.get(target_id, [])
            ox, oy = spawn_offset(prop_ref)

            pos_keys = []
            steps = max(2, int(duration_sec * 15))
            for i in range(steps + 1):
                local_t = (i / steps) * duration_sec
                global_t = global_t_start + local_t
                tx, ty = _sample_target_pos(segments, global_t)
                pos_keys.append({"t": round(local_t, 4), "x": round(tx + ox, 2), "y": round(ty + oy, 2)})

        # ---------- SHOT: spawn -> target ----------
        elif motion and motion.get("type") == "to_target_anchor":
            target_anchor_name = require(prop_ref, "target_anchor", f"prop '{prop_entity_id}' shot")

            spawn_anchor_name = prop_ref.get("spawn_anchor")
            if spawn_anchor_name:
                x0, y0 = resolve_anchor(bg_ctx, str(spawn_anchor_name))
                ox, oy = spawn_offset(prop_ref)
                x0 += ox
                y0 += oy
            else:
                # Nahtloser Uebergang: Letzte Position des Props aus vorigem Segment übernehmen
                if layers and "anim" in layers[-1] and "pos" in layers[-1]["anim"] and layers[-1]["anim"]["pos"]:
                    last_pos = layers[-1]["anim"]["pos"][-1]
                    x0, y0 = float(last_pos["x"]), float(last_pos["y"])
                else:
                    x0, y0 = 0.0, 0.0

            x1, y1 = resolve_anchor(bg_ctx, str(target_anchor_name))
            tx = float(prop_ref.get("target_offset", {}).get("x", 0.0))
            ty = float(prop_ref.get("target_offset", {}).get("y", 0.0))
            x1 += tx
            y1 += ty

            zenith = float(prop_ref.get("zenith_height", motion.get("zenith_height", 0.0)))
            if abs(zenith) > 0.1:
                from pipeline.physics.ball_physics import calculate_trajectory
                pos_keys, _ = calculate_trajectory((x0, y0), (x1, y1), duration_sec, zenith, 0.0, 15.0, bg_ctx)
            else:
                pos_keys = linear_pos(x0, y0, x1, y1, duration_sec)

        # ---------- STILL / STATIC ----------
        if pos_keys is None:
            x, y = resolve_static_anchor(prop_ref, bg_ctx, pitch)
            pos_keys = const_pos(x, y, duration_sec)

        final_anim = dict(anim_cfg)
        final_anim["pos"] = pos_keys

        t_start_val = float(prop_ref.get("t_start", 0.0))
        layer = {
            "name": f"{prop_entity_id}_{int(t_start_val*1000)}",
            "entity_id": str(prop_entity_id),
            "src": src,
            "placement": placement,
            "anim": final_anim,
            "t_start": float(prop_ref.get("t_start", 0.0)),
            "t_end": float(prop_ref.get("t_end", duration_sec)),
        }

        # optionale top-level png Bequemlichkeit
        if src.get("type") == "png_single" and "png" in src:
            layer["png"] = src["png"]
            
        # Bounce-Physik durchreichen (aus der Timeline oder als Fallback vom Mode)
        bounce_cfg = prop_ref.get("bounce") or mode_cfg.get("bounce")
        if bounce_cfg:
            layer["anim"]["bounce"] = bounce_cfg

        if "scale" in prop_ref:
            layer["anim"]["scale"] = prop_ref["scale"]

        # Rotation
        if "rot" in prop_ref:
            layer["anim"]["rot"] = prop_ref["rot"]
        elif source_key not in ("roll", "shot"):
            rot_cfg = mode_cfg.get("rotation", {})
            if rot_cfg.get("enabled"):
                rot_mode = rot_cfg.get("mode", "constant")
                
                # Physikalisches Abrollen (Dribbling)
                if rot_mode == "roll_with_travel" and pos_keys:
                    dist = 0.0
                    for i in range(1, len(pos_keys)):
                        dx = pos_keys[i]["x"] - pos_keys[i-1]["x"]
                        dy = pos_keys[i]["y"] - pos_keys[i-1]["y"]
                        dist += math.hypot(dx, dy)
                    
                    dx_total = pos_keys[-1]["x"] - pos_keys[0]["x"]
                    rot_dir = -1.0 if dx_total < -5.0 else 1.0
                    radius = float(rot_cfg.get("radius", 15.0))
                    from pipeline.physics.ball_physics import calculate_roll_rotation
                    layer["anim"]["rot"] = calculate_roll_rotation(dist, radius, duration_sec, rot_dir=rot_dir)
                else:
                    # Zeitbasierte Rotation
                    frames_per_360 = float(rot_cfg.get("frames_per_360", 16.0))
                    if frames_per_360 <= 0:
                        frames_per_360 = 16.0

                    deg_end = ((duration_sec * 30.0) / frames_per_360) * 360.0
                    layer["anim"]["rot"] = [
                        {"t": 0.0, "r": 0.0},
                        {"t": float(duration_sec), "r": float(deg_end)},
                    ]

        layers.append(layer)

    return layers