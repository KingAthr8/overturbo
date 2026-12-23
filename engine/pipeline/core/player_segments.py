from __future__ import annotations

import logging
import zlib
from pathlib import Path
from typing import Any

from .common import require

logger = logging.getLogger(__name__)


DESYNC_LOOP_ACTIONS = frozenset({"idle", "jockey_defend", "gk_idle"})


def compute_deterministic_phase_offset(player_id: str, action_id: str, frame_count: int) -> int:
    """Returns a deterministic start-frame phase offset in [0, frame_count - 1]
    for looping waiting/jockeying actions so teammates/defenders never breathe
    or sway in lockstep across the backline."""
    n = int(frame_count)
    if n <= 1:
        return 0
    aid = str(action_id or "").strip().lower()
    if aid not in DESYNC_LOOP_ACTIONS:
        return 0
    key = f"{str(player_id or '').strip().lower()}:{aid}".encode("utf-8")
    return int(zlib.crc32(key) % n)


def _build_route_pos_keys(
    start_pos: tuple[float, float],
    route: list[dict[str, Any]] | dict[str, Any] | None,
    t_start: float,
    t_end: float,
    anchors: dict[str, dict[str, float]] | None = None,
    action_id: str = "",
    start_ground_y: float | None = None,
    is_side_view: bool = False,
) -> tuple[list[dict[str, float]], tuple[float, float], float]:
    """
    Convert relative route keys into world-space keys.

    Route t values are normalized 0..1 over the segment duration.
    Route can now use 'target_anchor' to resolve absolute positions.
    """
    x0, y0 = float(start_pos[0]), float(start_pos[1])
    anchors = anchors or {}
    base_ground_y = float(start_ground_y) if start_ground_y is not None else y0

    raw_keys = route.get("keys") if isinstance(route, dict) else route
    
    # V2 STANDARD: Keine "Motion Profile" Fallbacks mehr! 
    # Wenn keine Route in der Timeline definiert ist, bleibt die Entity exakt stehen.
    if not raw_keys or not isinstance(raw_keys, list) or len(raw_keys) == 0:
        pos_keys = [
            {"t": float(t_start), "x": x0, "y": y0, "ground_y": base_ground_y},
            {"t": float(t_end), "x": x0, "y": y0, "ground_y": base_ground_y},
        ]
        return pos_keys, (x0, y0), base_ground_y

    duration = float(t_end) - float(t_start)
    if duration < 0:
        raise ValueError(f"Invalid segment time window: t_start={t_start}, t_end={t_end}")

    AERIAL_KEYWORDS = ("jump", "dive", "catch", "fall", "falling", "land", "landing", "header")
    is_aerial_action = any(kw in str(action_id).lower() for kw in AERIAL_KEYWORDS)
    is_ground_action = any(kw in str(action_id).lower() for kw in ("turn_to_run", "raise_arms", "celebrat", "disappointed"))
    is_static_hold = (duration >= 0.5 and (not raw_keys or all(float(k.get("x", 0.0)) == 0.0 and float(k.get("y", 0.0)) == 0.0 for k in raw_keys if isinstance(k, dict))))
    is_already_airborne = (y0 < (base_ground_y - 0.5)) and not is_static_hold and not is_ground_action
    if is_ground_action:
        base_ground_y = y0

    pos_keys: list[dict[str, float]] = []
    for i, item in enumerate(raw_keys):
        if not isinstance(item, dict):
            raise ValueError(f"route key {i} is not an object: {item!r}")

        if "t" in item:
            local_t = float(item["t"])
            world_t = float(t_start) + local_t
        elif "t_norm" in item:
            local_t = float(item["t_norm"]) * duration
            world_t = float(t_start) + local_t
        else:
            world_t = float(t_end)  # Fallback, falls ein t_event nicht vom Resolver umgewandelt wurde

        if "target_anchor" in item:
            anchor_id = str(item["target_anchor"])
            if anchor_id not in anchors:
                raise KeyError(f"Unknown anchor '{anchor_id}' in route key {i}")
            ax = float(anchors[anchor_id].get("x", 0.0))
            ay = float(anchors[anchor_id].get("y", 0.0))
            ox = float(item.get("target_offset", {}).get("x", 0.0))
            oy = float(item.get("target_offset", {}).get("y", 0.0))
            abs_x = ax + ox
            abs_y = ay + oy
            rel_x = abs_x - x0
            rel_y = abs_y - y0
        else:
            rel_x = float(require(item, "x", f"route.keys[{i}]"))
            rel_y = float(require(item, "y", f"route.keys[{i}]"))
            abs_x = x0 + rel_x
            abs_y = y0 + rel_y

        # ground_y: Bleibt bei Z-Sprüngen / Flug- / Fallphasen auf der Boden-Ebene (Z=0),
        # folgt aber bei allen Boden-Bewegungen (z.B. Ausrollen roll_to_sit, Jubellauf) der echten Y-Position!
        is_last_key = (i == len(raw_keys) - 1)
        has_landed = is_last_key and any(kw in str(action_id).lower() for kw in ("fall", "falling", "land", "landing", "sit", "header"))

        if "ground_y" in item:
            ground_y_val = float(item["ground_y"])
        elif "z" in item:
            # Z-Koordinate definiert Höhe über dem Rasen: y_screen = y_ground - z => y_ground = y_screen + z
            ground_y_val = abs_y + float(item["z"])
        elif is_static_hold or has_landed or is_ground_action:
            ground_y_val = abs_y
        elif not is_side_view and (is_aerial_action or is_already_airborne) and abs_y < base_ground_y:
            # Entity befindet sich in der Luft (Höhe Z = base_ground_y - abs_y > 0).
            # ground_y bleibt exakt auf der Boden-Ebene (base_ground_y),
            # sodass die Tiefenskalierung (scale_from_y) und der Schatten nicht nach oben wegschrumpfen!
            ground_y_val = base_ground_y
        elif not is_side_view and is_aerial_action and rel_y < -10.0:
            ground_y_val = abs_y - rel_y
        else:
            ground_y_val = abs_y

        k = {
            "t": float(world_t),
            "x": abs_x,
            "y": abs_y,
            "ground_y": ground_y_val,
        }
        if "ease" in item:
            k["ease"] = str(item["ease"])
            
        pos_keys.append(k)

    end_pos = (float(pos_keys[-1]["x"]), float(pos_keys[-1]["y"]))
    end_ground_y = float(pos_keys[-1]["ground_y"])
    return pos_keys, end_pos, end_ground_y


def _pattern_for_dir(d: Path) -> str:
    """Returns %04d.webp pattern if webp frames exist, else %04d.png."""
    if (d / "0001.webp").exists() or any(d.glob("*.webp")):
        return str(d / "%04d.webp").replace("\\", "/")
    return str(d / "%04d.png").replace("\\", "/")


def _png_pattern(
    action_out_dir: Path,
    player_id: str,
    action_id: str,
    view: str,
    club_id: str = "",
    kit_id: str = "",
) -> str:
    is_stylized_cache = action_out_dir.name == "actions_stylized"
    project_root = (
        action_out_dir.parent.parent
        if action_out_dir.name in ("actions", "actions_stylized")
        else Path(__file__).resolve().parents[3]
    )
    search_bases = (action_out_dir,) if is_stylized_cache else (action_out_dir, project_root / "assets" / "actions")

    # 1. Neue saubere Struktur mit Kit: assets/actions[_stylized]/<club_id>/<kit_id>/<player_id>/<action_id>/<view>/0001.webp
    if club_id and kit_id:
        if kit_id in ("gk", "gk_home", "gk_away"):
            fallback_order = (kit_id, "gk_away", "gk_home", "gk")
        else:
            fallback_order = (kit_id, "away", "home", "gk_away", "gk_home", "gk")
        kit_candidates = list(dict.fromkeys(k for k in fallback_order if k))
        for cand in kit_candidates:
            for base in search_bases:
                p_kit = base / club_id / cand / player_id / action_id / view
                if p_kit.exists() and (any(p_kit.glob("*.webp")) or any(p_kit.glob("*.png"))):
                    return _pattern_for_dir(p_kit)

    # 2. Struktur mit club_id ohne kit_id: assets/actions[_stylized]/<club_id>/<player_id>/<action_id>/<view>/0001.webp
    if club_id:
        for base in search_bases:
            p_club = base / club_id / player_id / action_id / view
            if p_club.exists():
                return _pattern_for_dir(p_club)
    
    # 3. Flache Struktur: assets/actions/<player_id>/<action_id>/<view>/0001.png
    if (action_out_dir / player_id / action_id / view).exists():
        return _pattern_for_dir(action_out_dir / player_id / action_id / view)
        
    if club_id and kit_id:
        return str(action_out_dir / club_id / kit_id / player_id / action_id / view / "%04d.png").replace("\\", "/")
    if club_id:
        return str(action_out_dir / club_id / player_id / action_id / view / "%04d.png").replace("\\", "/")
    return str(action_out_dir / player_id / action_id / view / "%04d.png").replace("\\", "/")


def _pick_best_view(requested_view: str, available_views: list[str]) -> str:
    if not available_views:
        return requested_view
    if requested_view in available_views:
        return requested_view
    req_lower = requested_view.lower()
    if "front" in req_lower:
        for pref in ["cam_front", "front", "cam_side_left", "cam_side_right", "cam_back"]:
            for v in available_views:
                if pref == v.lower():
                    return v
    if "side_left" in req_lower:
        for pref in ["cam_side_left", "cam_side_right", "cam_front", "cam_back"]:
            for v in available_views:
                if pref == v.lower():
                    return v
    if "side_right" in req_lower:
        for pref in ["cam_side_right", "cam_side_left", "cam_front", "cam_back"]:
            for v in available_views:
                if pref == v.lower():
                    return v
    if "side" in req_lower:
        for pref in ["cam_side_left", "cam_side_right", "cam_front", "cam_back"]:
            for v in available_views:
                if pref == v.lower():
                    return v
    for pref in ["cam_front", "cam_side_left", "cam_side_right", "cam_back"]:
        for v in available_views:
            if pref == v.lower():
                return v
    return available_views[0]


def _resolve_placement_kind(entity: dict[str, Any]) -> str:
    return str(entity.get("placement_kind", "player_bg"))


_SPRITE_NORM_CACHE: dict[tuple[str, str, str, str], float] = {}
_REF_FIG_HEIGHTS_CACHE: dict[str, float] | None = None


def _get_reference_figure_heights() -> dict[str, float]:
    global _REF_FIG_HEIGHTS_CACHE
    if _REF_FIG_HEIGHTS_CACHE is not None:
        return _REF_FIG_HEIGHTS_CACHE
    defaults = {"idle": 412.0, "gk_idle": 348.0}
    try:
        import json as _json
        pd_path = Path(__file__).resolve().parents[3] / "config" / "engine" / "player_defaults.json"
        if pd_path.is_file():
            data = _json.loads(pd_path.read_text(encoding="utf-8-sig"))
            rf = data.get("reference_figure_height_px")
            if isinstance(rf, dict):
                for k in ("idle", "gk_idle"):
                    if k in rf and float(rf[k]) > 0:
                        defaults[k] = float(rf[k])
    except Exception:
        pass
    _REF_FIG_HEIGHTS_CACHE = defaults
    return defaults


def compute_sprite_scale_norm_factor(
    action_out_dir: Path,
    club_id: str,
    kit_id: str,
    player_id: str,
) -> float:
    """
    Generic sprite figure-height normalizer (SSOT for photo & stylized caches).
    Measures the visible alpha bounding-box height of the player's standing reference frame
    (`idle/CAM_front` or `gk_idle/CAM_front`) and returns `ref_h / actual_h`, so sprites
    rendered at different resolutions or camera framings (e.g. 1920x1080 legacy photo vs
    1024x1080 stylized vs 512x540) all render at the exact same physical 1.80 m world height.
    """
    cache_key = (str(action_out_dir), club_id, kit_id, player_id)
    if cache_key in _SPRITE_NORM_CACHE:
        return _SPRITE_NORM_CACHE[cache_key]

    ref_heights = _get_reference_figure_heights()
    candidates: list[tuple[str, Path]] = []
    for ref_act in ("idle", "gk_idle"):
        if club_id and kit_id:
            candidates.append((ref_act, action_out_dir / club_id / kit_id / player_id / ref_act / "CAM_front"))
        if club_id:
            for sub in KIT_SUBDIR_FALLBACKS:
                candidates.append((ref_act, Path(action_out_dir, club_id, *sub, player_id, ref_act, "CAM_front")))
        candidates.append((ref_act, action_out_dir / player_id / ref_act / "CAM_front"))

    factor = 1.0
    try:
        from PIL import Image
        for ref_act, cam_dir in candidates:
            if not cam_dir.is_dir():
                continue
            frames = sorted(list(cam_dir.glob("*.webp")) + list(cam_dir.glob("*.png")))
            if not frames:
                continue
            with Image.open(frames[0]) as im:
                alpha = im.convert("RGBA").getchannel("A")
                bbox = alpha.getbbox()
                if bbox is not None:
                    actual_h = float(bbox[3] - bbox[1])
                    if actual_h >= 20.0:
                        ref_h = float(ref_heights.get(ref_act, 412.0))
                        raw_factor = ref_h / actual_h
                        # Avoid micro-jitter on identical canonical sprites (<2% diff -> 1.0)
                        if abs(raw_factor - 1.0) < 0.02:
                            factor = 1.0
                        else:
                            factor = round(max(0.35, min(2.5, raw_factor)), 4)
                        break
    except Exception:
        factor = 1.0

    _SPRITE_NORM_CACHE[cache_key] = factor
    return factor


def build_player_layers(
    entity: dict[str, Any],
    sequence: list[dict[str, Any]],
    initial_pos: tuple[float, float],
    anchors: dict[str, Any],
    bg_ctx: dict[str, Any],
    action_out_dir: Path,
    player_cfg: dict[str, Any] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build player layers for composite job and normalized entity segment data.

    Final truth model:
    - World start comes from spawn_anchor / spawn_offset.
    - If step.route exists, that route drives the segment path.
    - If NO route exists, the entity stays absolutely static.
    """
    from pipeline.physics.player_physics import get_player_scale

    entity_id = str(require(entity, "entity_id", "timeline.entity"))
    player_id = str(require(entity, "player_id", "timeline.entity"))
    club_id = str(entity.get("club_id") or (player_cfg.get("club_id") if player_cfg else "") or "").strip()
    kit_id = str(entity.get("kit_id") or (player_cfg.get("kit_id") if player_cfg else "") or "").strip()
    view = str(require(entity, "view", "timeline.entity"))
    is_side = "side" in str(view).lower() or "side" in str(bg_ctx.get("view_id", "")).lower()

    placement_kind = _resolve_placement_kind(entity)
    
    projection_cfg = bg_ctx.get("player_projection")
    use_proj = projection_cfg is not None and entity.get("use_projection_scale", True)

    from pipeline.physics.player_physics import get_player_scale

    if use_proj:
        scale_mul = get_player_scale(
            None,
            bg_ctx,
            player_cfg,
            explicit_scale_mul=entity.get("base_scale_mul"),
            include_depth_projection=False
        )
        if "scale_modifier" in entity:
            scale_mul *= float(entity["scale_modifier"])
    else:
        has_explicit_scale = "scale_mul" in entity and entity["scale_mul"] is not None
        if has_explicit_scale:
            scale_mul = get_player_scale(
                initial_pos[1],
                bg_ctx,
                player_cfg,
                explicit_scale_mul=float(entity["scale_mul"]),
                include_depth_projection=False
            )
        else:
            scale_mul = get_player_scale(initial_pos[1], bg_ctx, player_cfg, include_depth_projection=True)
        if "scale_modifier" in entity:
            scale_mul *= float(entity["scale_modifier"])

    sprite_norm = compute_sprite_scale_norm_factor(action_out_dir, club_id, kit_id, player_id)
    if sprite_norm != 1.0:
        scale_mul = round(scale_mul * sprite_norm, 4)

    t_cursor = float(entity.get("t_offset", 0.0))
    prev_pos = (float(initial_pos[0]), float(initial_pos[1]))
    prev_ground_y = float(initial_pos[1])

    layers: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []

    for idx, step in enumerate(sequence):
        action_id = str(require(step, "action_id", f"sequence[{idx}]"))
        action_cfg = require(step, "action_cfg", f"sequence[{idx}]")
        duration_sec = float(require(step, "duration_sec", f"sequence[{idx}]"))
        loop_flag = bool(step.get("loop", step.get("loop_allowed", False)))
        
        step_view = step.get("view", view)

        # Den korrekten Start-Frame aus der Action-Config auslesen (Fallback 0)
        # Step kann via "start_frame" überschreiben (z.B. pass ab frame 10 starten)
        f_start = int(step.get("start_frame") if step.get("start_frame") is not None
                      else action_cfg.get("timing", {}).get("frame_start", 0))

        if duration_sec <= 0:
            raise ValueError(
                f"Invalid non-positive segment duration for entity '{entity_id}', "
                f"action '{action_id}', index {idx}: {duration_sec}"
            )

        t_start = float(t_cursor)
        t_end = float(t_cursor + duration_sec)

        # Lese Route primär aus dem Timeline-Step, Fallback auf die Action-Config
        route = step.get("routes") or step.get("route") or action_cfg.get("route")
        
        pos_keys, end_pos, end_ground_y = _build_route_pos_keys(
            start_pos=prev_pos,
            route=route,
            t_start=t_start,
            t_end=t_end,
            anchors=anchors,
            action_id=action_id,
            start_ground_y=prev_ground_y,
            is_side_view=is_side,
        )

        resolved_rot = step.get("rot_deg")
        if resolved_rot is None:
            resolved_rot = action_cfg.get("rot_deg")

        actual_view = step_view
        from .action_playback import resolve_source_action
        source_act_id = resolve_source_action(action_id)
        actual_act_id = source_act_id
        fallback_used = False

        def _get_valid_dir(act: str, vw: str) -> Path | None:
            project_root = action_out_dir.parent.parent if action_out_dir.name == "actions" else Path(__file__).resolve().parents[3]
            # 1. Check with club_id and kit_id
            if club_id and kit_id:
                for base in (action_out_dir, project_root / "assets" / "actions"):
                    d = base / club_id / kit_id / player_id / act / vw
                    if d.exists() and (list(d.glob("*.webp")) or (list(d.glob("*.webp")) or list(d.glob("*.png")))):
                        return d
            # 2. Check with club_id (home / away fallback or direct)
            if club_id:
                for base in (action_out_dir, project_root / "assets" / "actions"):
                    for sub in KIT_SUBDIR_FALLBACKS:
                        parts = [base, club_id] + sub + [player_id, act, vw]
                        d = Path(*parts)
                        if d.exists() and (list(d.glob("*.webp")) or (list(d.glob("*.webp")) or list(d.glob("*.png")))):
                            return d
            # 3. Check direct player_id (legacy fallback only if no club_id)
            if not club_id:
                for base in (action_out_dir, project_root / "assets" / "actions"):
                    d = base / player_id / act / vw
                    if d.exists() and (list(d.glob("*.webp")) or (list(d.glob("*.webp")) or list(d.glob("*.png")))):
                        return d
            return None

        valid_dir = _get_valid_dir(actual_act_id, actual_view)
        if not valid_dir:
            # Versuche andere View für selbe Action
            project_root = action_out_dir.parent.parent if action_out_dir.name == "actions" else Path(__file__).resolve().parents[3]
            base_dir = None
            if club_id and kit_id:
                base_dir = action_out_dir / club_id / kit_id / player_id / actual_act_id
                if not base_dir.exists():
                    base_dir = project_root / "assets" / "actions" / club_id / kit_id / player_id / actual_act_id
            if not base_dir or not base_dir.exists():
                if club_id:
                    for sub in KIT_SUBDIR_FALLBACKS:
                        parts = [action_out_dir, club_id] + sub + [player_id, actual_act_id]
                        b = Path(*parts)
                        if b.exists():
                            base_dir = b
                            break
                        parts2 = [project_root, "assets", "actions", club_id] + sub + [player_id, actual_act_id]
                        b2 = Path(*parts2)
                        if b2.exists():
                            base_dir = b2
                            break
            if not base_dir or not base_dir.exists():
                if not club_id:
                    base_dir = action_out_dir / player_id / actual_act_id
                    if not base_dir.exists():
                        base_dir = project_root / "assets" / "actions" / player_id / actual_act_id
            if base_dir and base_dir.exists():
                avail = [d.name for d in base_dir.iterdir() if d.is_dir() and (list(d.glob("*.webp")) or list(d.glob("*.png")))]
                if avail:
                    actual_view = _pick_best_view(actual_view, avail)
                    valid_dir = _get_valid_dir(actual_act_id, actual_view)
            
            if not valid_dir:
                alt_map: dict[str, tuple[str, ...]] = {
                    "volley_l": ("powershot_l", "volley_r", "powershot_r"),
                    "volley_r": ("powershot_r", "volley_l", "powershot_l"),
                    "pass_l": ("pass_r",),
                    "pass_r": ("pass_l",),
                    "chip_l": ("chip_r",),
                    "chip_r": ("chip_l",),
                    "powershot_l": ("powershot_r",),
                    "powershot_r": ("powershot_l",),
                    "spin_to_l": ("spin_to_r",),
                    "spin_to_r": ("spin_to_l",),
                    "turn_to_run_l": ("turn_to_run_r",),
                    "turn_to_run_r": ("turn_to_run_l",),
                }
                alt_candidates = alt_map.get(actual_act_id, ())
                for alt_act in alt_candidates:
                    base_alt = None
                    if club_id and kit_id:
                        base_alt = action_out_dir / club_id / kit_id / player_id / alt_act
                        if not base_alt.exists():
                            base_alt = project_root / "assets" / "actions" / club_id / kit_id / player_id / alt_act
                    if not base_alt or not base_alt.exists():
                        if club_id:
                            for sub in KIT_SUBDIR_FALLBACKS:
                                b = Path(action_out_dir, club_id, *sub, player_id, alt_act)
                                if b.exists():
                                    base_alt = b
                                    break
                                b2 = Path(project_root, "assets", "actions", club_id, *sub, player_id, alt_act)
                                if b2.exists():
                                    base_alt = b2
                                    break
                    if not base_alt or not base_alt.exists():
                        if not club_id:
                            base_alt = action_out_dir / player_id / alt_act
                            if not base_alt.exists():
                                base_alt = project_root / "assets" / "actions" / player_id / alt_act
                    if base_alt and base_alt.exists():
                        avail = [d.name for d in base_alt.iterdir() if d.is_dir() and (list(d.glob("*.webp")) or list(d.glob("*.png")))]
                        if avail:
                            orig_act = actual_act_id
                            actual_act_id = alt_act
                            fallback_used = True
                            actual_view = _pick_best_view(actual_view, avail)
                            valid_dir = _get_valid_dir(actual_act_id, actual_view) or (base_alt / actual_view)
                            if orig_act != actual_act_id:
                                print(
                                    f"   [FALLBACK] Sprites fuer '{orig_act}' fehlen ({club_id}/{kit_id}/{player_id}) -> nutze '{actual_act_id}' ({actual_view}).",
                                    flush=True,
                                )
                            break

            # Ultimate Safeguard: Falls nach allen Versuchen immer noch kein Ordner existiert, auf idle oder fast_run ausweichen
            if not valid_dir:
                safe_candidates = ["idle", "fast_run"] if "idle" in actual_act_id.lower() else ["fast_run", "idle"]
                for safe_act in safe_candidates:
                    safe_dir = None
                    if club_id and kit_id:
                        safe_dir = action_out_dir / club_id / kit_id / player_id / safe_act
                        if not safe_dir.exists():
                            safe_dir = project_root / "assets" / "actions" / club_id / kit_id / player_id / safe_act
                    if not safe_dir or not safe_dir.exists():
                        if club_id:
                            for sub in KIT_SUBDIR_FALLBACKS:
                                b = Path(action_out_dir, club_id, *sub, player_id, safe_act)
                                if b.exists():
                                    safe_dir = b
                                    break
                                b2 = Path(project_root, "assets", "actions", club_id, *sub, player_id, safe_act)
                                if b2.exists():
                                    safe_dir = b2
                                    break
                    if not safe_dir or not safe_dir.exists():
                        if not club_id:
                            safe_dir = action_out_dir / player_id / safe_act
                            if not safe_dir.exists():
                                safe_dir = project_root / "assets" / "actions" / player_id / safe_act
                    if safe_dir and safe_dir.exists():
                        avail = [d.name for d in safe_dir.iterdir() if d.is_dir() and (list(d.glob("*.webp")) or list(d.glob("*.png")))]
                        if avail:
                            actual_act_id = safe_act
                            fallback_used = True
                            actual_view = _pick_best_view(actual_view, avail)
                            valid_dir = safe_dir / actual_view
                            break

        is_freeze = bool(step.get("freeze", False)) or (step.get("freeze_frame") is not None)
        has_explicit_start_frame = step.get("start_frame") is not None

        frame_files = []
        stems: list[int] = []
        if valid_dir:
            frame_files = sorted(list(valid_dir.glob("*.webp")) + list(valid_dir.glob("*.png")))
            if frame_files:
                try:
                    stems = [int(p.stem) for p in frame_files if p.stem.isdigit()]
                    if stems:
                        first_f, last_f = stems[0], stems[-1]
                        if f_start < first_f:
                            f_start = first_f
                        elif f_start > last_f:
                            # Verhindert unsichtbare/gedroppte Layer wenn Replay-Trim start_frame > last_f setzt
                            if loop_flag or actual_act_id.lower() in (
                                "idle", "gk_idle", "jog", "fast_run", "run", "jockey_defend", "walk"
                            ):
                                f_start = first_f + ((f_start - first_f) % max(1, last_f - first_f + 1))
                            else:
                                logger.warning(
                                    "player_segments: clamping out-of-range start_frame for action='%s' "
                                    "(f_start=%s > last_f=%s, disk_range=%s..%s) -> fallback to last_f=%s",
                                    actual_act_id, f_start, last_f, first_f, last_f, last_f,
                                )
                                f_start = last_f
                except ValueError:
                    pass

        # Deterministic phase desync for looping idle / jockey_defend / gk_idle actions
        # (never applied to frozen actions or actions with an explicit start_frame).
        phase_offset = 0
        if (
            not is_freeze
            and not has_explicit_start_frame
            and loop_flag
            and actual_act_id.lower() in DESYNC_LOOP_ACTIONS
        ):
            if stems:
                first_f_eff = stems[0]
                frame_count_eff = max(1, stems[-1] - stems[0] + 1)
            else:
                timing_cfg = action_cfg.get("timing", {}) if isinstance(action_cfg, dict) else {}
                first_f_eff = int(timing_cfg.get("frame_start", max(1, f_start)))
                last_f_cfg = int(timing_cfg.get("frame_end", first_f_eff + 29))
                frame_count_eff = max(1, last_f_cfg - first_f_eff + 1)
                if frame_count_eff <= 1:
                    frame_count_eff = 30
            phase_offset = compute_deterministic_phase_offset(player_id, actual_act_id, frame_count_eff)
            f_start = first_f_eff + phase_offset

        layer: dict[str, Any] = {
            "name": f"{entity_id}_{action_id}_{idx:02d}",
            "png": _pattern_for_dir(valid_dir) if valid_dir else _png_pattern(action_out_dir, player_id, actual_act_id, actual_view, club_id=club_id, kit_id=kit_id),
            "start_number": f_start,
            "player_id": player_id,
            "club_id": club_id,
            "kit_id": kit_id,
            "entity_id": entity_id,
            "action_id": actual_act_id if fallback_used else action_id,
            "view": actual_view,
            "t_start": round(t_start, 4),
            "t_end": round(t_end, 4),
            "loop": loop_flag,
            "placement": {
                "kind": placement_kind,
                "scale_mul": scale_mul,
                "initial_pos_x": initial_pos[0],
                "initial_pos_y": initial_pos[1],
            },
        }
        if phase_offset > 0:
            layer["phase_offset"] = phase_offset

        if is_freeze:
            ff = int(step.get("freeze_frame", step.get("start_frame", 1)))
            if valid_dir and frame_files:
                frame_stems = [int(p.stem) for p in frame_files if p.stem.isdigit()]
                if frame_stems and ff not in frame_stems:
                    ff = min(frame_stems, key=lambda x: abs(x - ff))
            single_frame = layer["png"].replace("%04d", f"{ff:04d}")
            layer["png"] = single_frame
            layer["src"] = {"type": "png_single", "png": single_frame}
            layer["loop"] = True

        if "z_index" in entity:
            layer["placement"]["z_index"] = float(entity["z_index"])
            
        needs_flip = bool(entity.get("flip_x", False))
        req_v = str(step_view).lower()
        act_v = str(actual_view).lower()
        if ("side_right" in req_v and "side_left" in act_v) or ("side_left" in req_v and "side_right" in act_v):
            needs_flip = not needs_flip
            
        if needs_flip:
            layer["flip_x"] = True
        
        layer["anim"] = {
            "pos": pos_keys,
        }

        if projection_cfg and entity.get("use_projection_scale", True):
            layer["placement"]["scale_from_y"] = projection_cfg
            layer["placement"]["use_projection_scale"] = True

        if resolved_rot:
            layer["anim"]["rot"] = resolved_rot

        vis_windows = entity.get("visibility_windows")
        if isinstance(vis_windows, list) and len(vis_windows) > 0:
            import copy
            for w_idx, vw in enumerate(vis_windows):
                w_t0 = max(t_start, float(vw.get("t_start", t_start)))
                w_t1 = min(t_end, float(vw.get("t_end", t_end)))
                if w_t1 - w_t0 <= 0.01:
                    continue
                sub_layer = copy.deepcopy(layer)
                sub_layer["name"] = f"{layer['name']}_vis{w_idx}"
                sub_layer["t_start"] = round(w_t0, 4)
                sub_layer["t_end"] = round(w_t1, 4)
                fi = float(vw.get("fade_in_sec", 0.0) or 0.0)
                fo = float(vw.get("fade_out_sec", 0.0) or 0.0)
                if fi > 0.0:
                    sub_layer["placement"]["fade_in_sec"] = round(fi, 4)
                if fo > 0.0:
                    sub_layer["placement"]["fade_out_sec"] = round(fo, 4)
                # Keep static pos endpoints aligned to window span
                if pos_keys:
                    x_s, y_s, gy_s = pos_keys[0]["x"], pos_keys[0]["y"], pos_keys[0].get("ground_y", pos_keys[0]["y"])
                    x_e, y_e, gy_e = pos_keys[-1]["x"], pos_keys[-1]["y"], pos_keys[-1].get("ground_y", pos_keys[-1]["y"])
                    sub_layer["anim"]["pos"] = [
                        {"t": round(w_t0, 4), "x": x_s, "y": y_s, "ground_y": gy_s},
                        {"t": round(w_t1, 4), "x": x_e, "y": y_e, "ground_y": gy_e},
                    ]
                layers.append(sub_layer)
        else:
            layers.append(layer)



        seg_anim = {"pos": pos_keys}
        if resolved_rot:
            seg_anim["rot"] = resolved_rot

        segments.append(
            {
                "name": layer["name"],
                "entity_id": entity_id,
                "player_id": player_id,
                "action_id": action_id,
                "sequence_index": idx,
                "t_start": round(t_start, 4),
                "t_end": round(t_end, 4),
                "duration_sec": duration_sec,
                "loop": loop_flag,
                "anim": seg_anim,
                "start_pos": prev_pos,
                "end_pos": end_pos,
                "placement_kind": placement_kind,
                "scale_mul": scale_mul,
                "projection_cfg": projection_cfg,
                "view": step_view,
                "route": route,
            }
        )

        prev_pos = end_pos
        prev_ground_y = end_ground_y
        t_cursor = t_end

    return layers, segments


KIT_SUBDIR_FALLBACKS = ([], ["home"], ["away"], ["gk"], ["gk_away"], ["gk_home"])
