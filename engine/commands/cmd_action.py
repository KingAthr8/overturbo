# engine/commands/cmd_action.py
from __future__ import annotations

import gc
import inspect
import json
import os
from pathlib import Path
from typing import Any, Dict, List

try:
    import bpy  # type: ignore
except ImportError:  # pragma: no cover
    bpy = None  # type: ignore

from engine.blender_core.io_json import read_json
from engine.blender_core.color_utils import resolve_kit_hexes_v2
from engine.blender_core.apply_face import apply_boot_color, apply_face
from engine.blender_core.appearance_config import (
    get_boot_color_entry,
    normalize_archetype_id,
    resolve_stylized_face_asset,
)
from config.path_resolver import normalize_face_mode, resolve_actions_output_dir
from engine.blender_core.render_frames import (
    configure_fast_render_scene,
    render_frames_all_cams,
)
from engine.blender_core.webp_async_encoder import (
    AsyncWebPEncoder,
    DEFAULT_WEBP_METHOD,
    DEFAULT_WEBP_QUALITY,
    resolve_venv_python,
)


PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]


def _find_rig(rig_name: str | None = None):
    # Primary search: ARP Master Rig "rig"
    arp_rig = bpy.data.objects.get("rig")
    if arp_rig and arp_rig.type == "ARMATURE":
        return arp_rig
    if rig_name:
        obj = bpy.data.objects.get(rig_name)
        if obj and obj.type == "ARMATURE":
            return obj
    # fallback: first armature
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            return obj
    raise RuntimeError("No ARMATURE rig found.")


def _apply_action(rig_obj, action_name: str):
    act = bpy.data.actions.get(action_name)
    if act is None:
        raise RuntimeError(f"Action not found in Blender: {action_name}")

    if rig_obj.animation_data is None:
        rig_obj.animation_data_create()
    rig_obj.animation_data.action = act
    if hasattr(act, "slots") and len(act.slots) > 0:
        rig_obj.animation_data.action_slot = act.slots[0]

    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    return act


def _validate_action_timing_guard(
    action_obj: Any,
    action_name: str,
    frame_start: int,
    frame_end: int,
    fps: float,
    scene: Any = None,
    allow_subrange: bool = False,
) -> None:
    """Fail-fast guard: verifies exact action frame_range (or containment if allow_subrange) and scene FPS."""
    if action_obj is None:
        raise RuntimeError(f"[GUARD] Action fehlt in Blender: '{action_name}'")
    fr = getattr(action_obj, "frame_range", None)
    if fr is not None and len(fr) >= 2:
        act_start, act_end = float(fr[0]), float(fr[1])
        if allow_subrange:
            if (
                float(frame_start) > float(frame_end)
                or float(frame_start) < act_start - 0.01
                or float(frame_end) > act_end + 0.01
            ):
                raise RuntimeError(
                    f"[GUARD] Action frame_range Subrange ausserhalb fuer '{action_name}': "
                    f"json=[{frame_start}, {frame_end}] nicht in blend=[{act_start:g}, {act_end:g}]"
                )
        elif abs(act_start - float(frame_start)) > 0.01 or abs(act_end - float(frame_end)) > 0.01:
            raise RuntimeError(
                f"[GUARD] Action frame_range Mismatch fuer '{action_name}': "
                f"blend=[{act_start:g}, {act_end:g}] != json=[{frame_start}, {frame_end}]"
            )
    if scene is not None and hasattr(scene, "render") and hasattr(scene.render, "fps"):
        scene_fps = float(scene.render.fps) / float(getattr(scene.render, "fps_base", 1.0) or 1.0)
        if abs(scene_fps - float(fps)) > 0.05:
            raise RuntimeError(
                f"[GUARD] Scene FPS Mismatch fuer '{action_name}': "
                f"scene={scene_fps:g} != json={fps:g}"
            )


def _resolve_action_ids(job_cfg: Dict[str, Any]) -> List[str]:
    """
    Resolves either a single `action_id` or a batch list `action_ids` for single-session rendering.
    Preserves order and removes duplicates/empty entries.
    """
    raw_ids = job_cfg.get("action_ids")
    if isinstance(raw_ids, list):
        cleaned: List[str] = []
        seen = set()
        for item in raw_ids:
            aid = str(item or "").strip()
            if aid and aid not in seen:
                cleaned.append(aid)
                seen.add(aid)
        if cleaned:
            return cleaned

    single = str(job_cfg.get("action_id") or "").strip()
    if single:
        return [single]

    raise RuntimeError("job.action_id or job.action_ids missing")


def _configure_action_balls(action_id: str, action_cfg: Dict[str, Any], debug: bool = False) -> None:
    """Configures GK hand-ball Child-Of constraints and outfield dribble ball visibility for a single action."""
    if bpy is None:
        return

    props_col = bpy.data.collections.get("props")
    if props_col:
        props_col.hide_render = False
        props_col.hide_viewport = False

    ball_obj = bpy.data.objects.get("ball") or bpy.data.objects.get("balL") or bpy.data.objects.get("Ball")
    if ball_obj:
        # Clear any existing animation data on the ball to prevent ghost keyframes across batch actions
        if ball_obj.animation_data:
            ball_obj.animation_data_clear()

        child_of_constraints = [c for c in getattr(ball_obj, "constraints", []) if c.type == "CHILD_OF"]

        def _set_ball_constraint_influence(inf_val: float):
            for c in child_of_constraints:
                c.influence = float(inf_val)

        contact_frame = action_cfg.get("timing", {}).get("contact_frame")
        usage_cfg = action_cfg.get("usage", {})
        supports_ball = bool(usage_cfg.get("supports_ball", False) or usage_cfg.get("ball_required", False))
        BALL_HOLD_ACTIONS = ("gk_idle_ball", "gk_grab_down_l", "gk_grab_down_r", "gk_jump_short_catch_l", "gk_jump_short_catch_r")

        is_holding_action = (action_id == "gk_idle_ball")
        is_gk_ball_action = action_id.startswith("gk_")
        is_active_ball_action = is_gk_ball_action and (supports_ball or action_id in BALL_HOLD_ACTIONS)

        if not is_active_ball_action:
            _set_ball_constraint_influence(0.0)
            ball_obj.hide_render = True
            ball_obj.hide_viewport = True
            ball_obj.keyframe_insert(data_path="hide_render", frame=0)
            ball_obj.keyframe_insert(data_path="hide_viewport", frame=0)
            if debug:
                print(f"[ACTION] Ball control: HIDDEN & Child-Of influence=0.0 for {action_id}", flush=True)
        elif is_holding_action or contact_frame is None or int(contact_frame) <= 1:
            _set_ball_constraint_influence(1.0)
            ball_obj.hide_render = False
            ball_obj.hide_viewport = False
            ball_obj.keyframe_insert(data_path="hide_render", frame=0)
            ball_obj.keyframe_insert(data_path="hide_viewport", frame=0)
            if debug:
                print(f"[ACTION] Ball control: VISIBLE from start & Child-Of influence=1.0 for {action_id}", flush=True)
        elif action_id.startswith("gk_") and contact_frame is not None:
            _set_ball_constraint_influence(1.0)
            ball_obj.hide_render = True
            ball_obj.hide_viewport = True
            ball_obj.keyframe_insert(data_path="hide_render", frame=0)
            ball_obj.keyframe_insert(data_path="hide_viewport", frame=0)

            ball_obj.hide_render = False
            ball_obj.hide_viewport = False
            ball_obj.keyframe_insert(data_path="hide_render", frame=int(contact_frame))
            ball_obj.keyframe_insert(data_path="hide_viewport", frame=int(contact_frame))
            if debug:
                print(f"[ACTION] Ball control: VISIBLE at frame {contact_frame} & Child-Of influence=1.0 for {action_id}", flush=True)
        else:
            _set_ball_constraint_influence(0.0)
            ball_obj.hide_render = True
            ball_obj.hide_viewport = True
            ball_obj.keyframe_insert(data_path="hide_render", frame=0)
            ball_obj.keyframe_insert(data_path="hide_viewport", frame=0)

    # ── ball_l / ball_r / ball_under_l / ball_under_r: Visibility Keyframing ──
    ALL_BALL_OBJECTS = ("ball_l", "ball_r", "ball_under_l", "ball_under_r")
    dribble_cfg = action_cfg.get("dribble", {})
    vis_sequence = dribble_cfg.get("ball_visibility_sequence", [])
    frame_end = int(action_cfg.get("timing", {}).get("frame_end", 39))

    if vis_sequence:
        obj_frame_map: Dict[str, Dict[int, bool]] = {name: {} for name in ALL_BALL_OBJECTS}

        for entry in vis_sequence:
            obj_name = entry.get("object", "")
            visible = bool(entry.get("visible", False))
            frames_from = entry.get("frames_from")

            if obj_name == "ALL":
                targets = list(ALL_BALL_OBJECTS)
            else:
                targets = [obj_name] if obj_name in ALL_BALL_OBJECTS else []

            if frames_from is not None:
                for tgt in targets:
                    for f in range(int(frames_from), frame_end + 2):
                        obj_frame_map[tgt][f] = visible
            else:
                for f in entry.get("frames", []):
                    for tgt in targets:
                        obj_frame_map[tgt][int(f)] = visible

        for obj_name in ALL_BALL_OBJECTS:
            bobj = bpy.data.objects.get(obj_name)
            if bobj is None:
                continue
            if bobj.animation_data:
                bobj.animation_data_clear()

            fmap = obj_frame_map[obj_name]
            if not fmap:
                bobj.hide_render = True
                bobj.hide_viewport = True
                print(f"[ACTION] {obj_name}: komplett aus (nicht in sequence)", flush=True)
                continue

            bobj.hide_render = True
            bobj.hide_viewport = True
            bobj.keyframe_insert(data_path="hide_render", frame=0)
            bobj.keyframe_insert(data_path="hide_viewport", frame=0)

            prev_vis = False
            on_ranges = []
            range_start = None
            for f in sorted(fmap.keys()):
                cur_vis = fmap[f]
                if cur_vis != prev_vis:
                    bobj.hide_render = not cur_vis
                    bobj.hide_viewport = not cur_vis
                    bobj.keyframe_insert(data_path="hide_render", frame=f)
                    bobj.keyframe_insert(data_path="hide_viewport", frame=f)
                    if cur_vis:
                        range_start = f
                    elif range_start is not None:
                        on_ranges.append(f"{range_start}–{f-1}")
                        range_start = None
                    prev_vis = cur_vis
            if range_start is not None:
                on_ranges.append(f"{range_start}+")
            print(f"[ACTION] {obj_name} sichtbar: {', '.join(on_ranges) if on_ranges else 'nie'}", flush=True)

    else:
        for _ball_name in ("ball_l", "ball_r"):
            _bobj = bpy.data.objects.get(_ball_name)
            if _bobj is None:
                continue
            if _bobj.animation_data:
                _bobj.animation_data_clear()

            _visible_frames = []
            if dribble_cfg.get("blender_ball_object") == _ball_name:
                _visible_frames = [int(f) for f in dribble_cfg.get("blender_ball_frames", [])]

            if _visible_frames:
                _bobj.hide_render = True
                _bobj.hide_viewport = True
                _bobj.keyframe_insert(data_path="hide_render", frame=0)
                _bobj.keyframe_insert(data_path="hide_viewport", frame=0)
                _bobj.hide_render = False
                _bobj.hide_viewport = False
                _bobj.keyframe_insert(data_path="hide_render", frame=_visible_frames[0])
                _bobj.keyframe_insert(data_path="hide_viewport", frame=_visible_frames[0])
                _last_f = _visible_frames[-1] + 1
                _bobj.hide_render = True
                _bobj.hide_viewport = True
                _bobj.keyframe_insert(data_path="hide_render", frame=_last_f)
                _bobj.keyframe_insert(data_path="hide_viewport", frame=_last_f)
                print(f"[ACTION] {_ball_name} sichtbar: Frames {_visible_frames[0]}-{_visible_frames[-1]}", flush=True)
            else:
                _bobj.hide_render = True
                _bobj.hide_viewport = True
                print(f"[ACTION] {_ball_name}: komplett aus", flush=True)

        for _ball_name in ("ball_under_l", "ball_under_r"):
            _bobj = bpy.data.objects.get(_ball_name)
            if _bobj is None:
                continue
            if _bobj.animation_data:
                _bobj.animation_data_clear()
            _bobj.hide_render = True
            _bobj.hide_viewport = True


def _apply_kit_materials(
    scene_cfg: Dict[str, Any],
    assets_root: str,
    club_id: str,
    kit_hex: Dict[str, Any],
    player_number: Any,
    apply_material_color_fn: Any,
    apply_material_image_fn: Any,
    is_captain: bool = False,
    debug: bool = False,
) -> None:
    """Applies kit colors, patterns, club badge, shirt number, and captain armband once per kit configuration."""
    from .command_utils import apply_material_value, apply_named_material_color

    # 1. Base kit colors
    apply_material_color_fn(scene_cfg, "MAT_shirt", kit_hex.get("shirt"), debug=debug)
    apply_material_color_fn(scene_cfg, "MAT_shorts", kit_hex.get("shorts"), debug=debug)
    apply_material_color_fn(scene_cfg, "MAT_socks", kit_hex.get("socks"), debug=debug)
    apply_material_color_fn(scene_cfg, "MAT_number", kit_hex.get("shirt"), debug=debug)
    apply_material_color_fn(scene_cfg, "MAT_club", kit_hex.get("shirt"), debug=debug)

    # 2. Procedural Pattern Colors on MAT_shirt
    sec_col = kit_hex.get("shirt_secondary") or kit_hex.get("shirt")
    slv_col = kit_hex.get("sleeve_color") or kit_hex.get("shirt")
    trm_col = kit_hex.get("trim_color") or kit_hex.get("trim") or kit_hex.get("shirt")
    apply_named_material_color("MAT_shirt", "shirt_secondary", sec_col, debug=debug)
    apply_named_material_color("MAT_shirt", "sleeve_color", slv_col, debug=debug)
    apply_named_material_color("MAT_shirt", "trim_color", trm_col, debug=debug)

    # 3. Procedural Pattern Values on MAT_shirt
    pat_id = float(kit_hex.get("shirt_pattern_id", 0.0))
    apply_material_value("MAT_shirt", "shirt_pattern", pat_id, debug=debug)
    apply_material_value("MAT_shirt", "ring_y", float(kit_hex.get("ring_y", 0.62)), debug=debug)
    apply_material_value("MAT_shirt", "ring_height", float(kit_hex.get("ring_height", 0.16)), debug=debug)
    apply_material_value("MAT_shirt", "ring_back", float(kit_hex.get("ring_back", 0.0)), debug=debug)
    apply_material_value("MAT_shirt", "stripe_scale", float(kit_hex.get("stripe_scale", 6.0)), debug=debug)
    apply_material_value("MAT_shirt", "back_number_patch", float(kit_hex.get("back_number_patch", 1.0)), debug=debug)

    # 4. MAT_shorts trim & pattern
    shorts_trim_col = kit_hex.get("shorts_trim") or kit_hex.get("shorts")
    apply_named_material_color("MAT_shorts", "shorts_trim", shorts_trim_col, debug=debug)
    apply_material_value("MAT_shorts", "shorts_pattern", float(kit_hex.get("shorts_pattern", 0.0)), debug=debug)

    # 5. MAT_socks trim & pattern
    socks_trim_col = kit_hex.get("socks_trim") or kit_hex.get("socks")
    apply_named_material_color("MAT_socks", "socks_trim", socks_trim_col, debug=debug)
    apply_material_value("MAT_socks", "socks_pattern", float(kit_hex.get("socks_pattern", 0.0)), debug=debug)

    # 6. MAT_armband (Captain's armband on left upper arm)
    armband_col = kit_hex.get("captain_armband") or kit_hex.get("trim_color") or kit_hex.get("shirt_secondary") or "#FFD700"
    apply_named_material_color("MAT_armband", "shirt", slv_col, debug=debug)
    apply_named_material_color("MAT_armband", "armband_color", armband_col, debug=debug)
    apply_material_value("MAT_armband", "is_captain", 1.0 if is_captain else 0.0, debug=debug)

    club_badge = kit_hex.get("club_badge") or club_id
    badge_mode = kit_hex.get("badge_mode", "stylized")
    if club_id == "referee":
        apply_material_image_fn(scene_cfg, "MAT_club", os.path.join(assets_root, "empty.png"), debug=debug)
    elif club_badge:
        stylized_candidates = [
            os.path.join(assets_root, "badges", "stylized", f"{club_badge}.png"),
            os.path.join(assets_root, "badges", "stylized", f"{club_badge}.PNG"),
            os.path.join(assets_root, "badges", "stylized", f"{club_id}.png"),
            os.path.join(assets_root, "badges", "stylized", f"{club_id}.PNG"),
        ]
        official_candidates = [
            os.path.join(assets_root, "clubs", "logo", f"{club_badge}.png"),
            os.path.join(assets_root, "clubs", "logo", f"{club_badge}.PNG"),
            os.path.join(assets_root, "clubs", "logo", f"{club_badge}"),
            os.path.join(assets_root, "clubs", f"{club_badge}.png"),
            os.path.join(assets_root, "clubs", f"{club_badge}.PNG"),
            os.path.join(assets_root, "clubs", f"{club_badge}"),
            os.path.join(assets_root, "logos", f"{club_badge}.png"),
            os.path.join(assets_root, "logos", f"{club_badge}.PNG"),
        ]
        if str(badge_mode).lower() == "official":
            candidates = official_candidates + stylized_candidates
        else:
            candidates = stylized_candidates + official_candidates

        found_badge_path = None
        for cbp in candidates:
            if os.path.isfile(cbp):
                found_badge_path = cbp
                break
        if found_badge_path:
            apply_material_image_fn(scene_cfg, "MAT_club", found_badge_path, debug=debug)
        elif debug:
            print(f"[WARN] Club badge '{club_badge}' not found in assets/badges/stylized or assets/clubs.", flush=True)

    num_col_name = kit_hex.get("numbers_color") or "white"
    if club_id == "referee" or player_number is None or str(player_number).strip().lower() in ("", "0", "none", "null"):
        apply_material_image_fn(scene_cfg, "MAT_number", os.path.join(assets_root, "empty.png"), debug=debug)
    else:
        try:
            from engine.blender_core.color_utils import resolve_number_texture_path
        except ImportError:
            from blender_core.color_utils import resolve_number_texture_path
        number_path = resolve_number_texture_path(
            assets_root, num_col_name, player_number, shirt_hex=kit_hex.get("shirt")
        )
        if not os.path.isfile(number_path):
            raise FileNotFoundError(
                f"Fehlende Rueckennummer-Textur fuer club='{club_id}' number='{player_number}': {number_path}"
            )
        apply_material_image_fn(scene_cfg, "MAT_number", number_path, debug=debug)


def run(job_path: str, paths_path: str, scene_path: str, debug: bool = False):
    print("=== CMD_ACTION RUN ===", flush=True)

    from .command_utils import (
        apply_material_color,
        apply_material_image,
        CacheValidator,
        compute_file_sha256_short,
        load_dir_map,
        resolve_cameras,
        configure_gloves_shading,
        resolve_action_name,
        resolve_action_timing,
    )

    job_cfg = read_json(job_path)
    paths_cfg = read_json(paths_path)
    scene_cfg = read_json(scene_path)

    project_root = str(paths_cfg.get("project_root") or PROJECT_ROOT_FALLBACK)
    assets_root = paths_cfg.get("assets_root")
    face_mode = normalize_face_mode(job_cfg.get("face_mode") or paths_cfg.get("face_mode"))
    raw_actions_output_dir = paths_cfg.get("actions_output_dir")
    players_dir = paths_cfg.get("players_dir")
    clubs_dir = paths_cfg.get("clubs_dir")
    actions_dir = paths_cfg.get("actions_dir")

    if not assets_root or not raw_actions_output_dir:
        raise RuntimeError("paths_config missing assets_root/actions_output_dir")
    if not players_dir or not clubs_dir or not actions_dir:
        raise RuntimeError("paths_config missing players_dir/clubs_dir/actions_dir")

    actions_output_dir = str(resolve_actions_output_dir(paths_cfg, face_mode=face_mode))

    players = load_dir_map(players_dir, "player_id")
    clubs = load_dir_map(clubs_dir, "club_id")

    player_id = (job_cfg.get("player_id") or "").strip()
    if not player_id:
        raise RuntimeError("job.player_id missing")
    player = players.get(player_id) or players.get(player_id.lower())
    if not isinstance(player, dict):
        raise RuntimeError(f"player not found: {player_id}")

    club_id = (job_cfg.get("club_id") or player.get("club_id") or "").strip()
    base_kit_id = (job_cfg.get("kit_id") or player.get("kit_id") or "home").strip()
    action_ids = _resolve_action_ids(job_cfg)

    # Fail-Fast SSOT Render Guard: block archived actions and reverse/playback aliases
    # BEFORE any Blender scene setup, cache cleanup, or target directory creation!
    from engine.pipeline.core.action_library import assert_renderable_action

    for _guard_aid in action_ids:
        assert_renderable_action(_guard_aid, project_root=project_root, actions_dir=actions_dir)

    # Captain resolution
    club_obj = clubs.get(club_id) or clubs.get(club_id.lower()) or {}
    club_captain = str(club_obj.get("captain") or (club_obj.get("roster") or {}).get("captain") or "").strip().lower()
    is_captain_job = job_cfg.get("is_captain")
    if is_captain_job is None:
        is_captain_job = job_cfg.get("captain")
    if is_captain_job is not None:
        is_captain = bool(is_captain_job)
    else:
        is_captain = (player_id.lower() == club_captain) if club_captain else False

    force_render = bool(job_cfg.get("force", False)) or os.environ.get("OVERTURBO_FORCE", "0") == "1"

    # Authoritative SSOT overlay from leagues/**/<club>/configs/players/<player>.json
    # (prevents cross-club player_id collisions and ensures latest Picker/SSOT fields always win)
    if club_id:
        for ssot_p in sorted(Path(project_root).glob(f"leagues/**/{club_id}/configs/players/{player_id}.json")):
            if ssot_p.is_file():
                try:
                    ssot_player = read_json(str(ssot_p))
                    if isinstance(ssot_player, dict):
                        player = {**player, **ssot_player}
                except Exception:
                    pass
                break
        # Also ensure club_obj comes authoritatively from leagues/**/<club>/configs/club.json if present
        for ssot_c in sorted(Path(project_root).glob(f"leagues/**/{club_id}/configs/club.json")):
            if ssot_c.is_file():
                try:
                    ssot_club = read_json(str(ssot_c))
                    if isinstance(ssot_club, dict):
                        club_obj = {**club_obj, **ssot_club}
                        clubs[club_id] = club_obj
                        clubs[club_id.lower()] = club_obj
                        club_captain = str(
                            club_obj.get("captain")
                            or (club_obj.get("roster") or {}).get("captain")
                            or ""
                        ).strip().lower()
                        if is_captain_job is None and club_captain:
                            is_captain = player_id.lower() == club_captain
                except Exception:
                    pass
                break

    # Appearance: face_mode ('photo' vs 'stylized'), face_archetype & boot_color
    face_archetype_id = normalize_archetype_id(player.get("face_archetype"))
    boot_color_id = str(player.get("boot_color") or "").strip().lower()
    boot_entry = get_boot_color_entry(boot_color_id, project_root=project_root) if boot_color_id else None
    effective_shoes_hex = (
        str(boot_entry.get("hex"))
        if isinstance(boot_entry, dict) and boot_entry.get("hex")
        else (player.get("shoes") or {}).get("tint_hex")
    )

    # Portable Face Content-Hash (face_sha256) + Legacy face_mtime
    effective_skin_hex = (player.get("skin") or {}).get("tint_hex")
    face_tex_rel = (
        player.get("face_texture")
        or player.get("face_texture_path")
        or player.get("playerhead_png")
        or player.get("face_png")
    )
    face_mtime = 0.0
    face_sha256 = ""

    if face_mode == "stylized":
        stylized_path, arch_entry = resolve_stylized_face_asset(face_archetype_id, project_root=project_root)
        if stylized_path is not None and stylized_path.is_file():
            try:
                face_tex_rel = str(stylized_path.relative_to(Path(project_root).resolve())).replace("\\", "/")
            except ValueError:
                face_tex_rel = f"assets/face_archetypes/cropped/{stylized_path.name}"
            try:
                face_mtime = os.path.getmtime(str(stylized_path))
                face_sha256 = compute_file_sha256_short(str(stylized_path))
            except Exception:
                pass
            if isinstance(arch_entry, dict) and arch_entry.get("skin_hex"):
                effective_skin_hex = str(arch_entry["skin_hex"]).strip()
        else:
            print(
                f"[ACTION][WARN] [STYLIZED] Spieler '{player_id}' (face_archetype={face_archetype_id!r}) "
                "hat keine gecroppte Archetyp-Textur — Fallback auf Photo-Textur.",
                flush=True,
            )

    if not face_sha256 and face_tex_rel:
        for base in [project_root, assets_root, "."]:
            c_p = os.path.join(str(base), str(face_tex_rel))
            if os.path.isfile(c_p):
                try:
                    face_mtime = os.path.getmtime(c_p)
                    face_sha256 = compute_file_sha256_short(c_p)
                except Exception:
                    pass
                break

    hair_cfg = player.get("hair")
    hair_type = (hair_cfg.get("type") if isinstance(hair_cfg, dict) else None) or player.get("hair_type")

    raw_role = str(player.get("role") or player.get("position") or "").strip().lower()
    is_keeper_player = raw_role in ("keeper", "goalkeeper", "gk", "tw", "torwart")

    # ---- PHASE 1: BUILD EXECUTION PLAN & DELTA CACHE VALIDATION ----
    pending_plan: List[Dict[str, Any]] = []

    for action_id in action_ids:
        kit_id = base_kit_id
        is_keeper_action = is_keeper_player or action_id.startswith("gk_")
        if is_keeper_action:
            if kit_id in ("home", "default"):
                kit_id = "gk_home"
            elif kit_id == "away":
                kit_id = "gk_away"

        out_name = (
            (job_cfg.get("out_name") or f"{player_id}_{action_id}").strip()
            if len(action_ids) == 1
            else f"{player_id}_{action_id}"
        )

        action_path = os.path.join(actions_dir, f"{action_id}.json")
        if not os.path.exists(action_path):
            found = sorted(
                p for p in Path(actions_dir).rglob(f"{action_id}.json")
                if "_archived" not in p.parts
            )
            if found:
                action_path = str(found[0])

        action_cfg = read_json(action_path)
        rig_name = (action_cfg.get("rig_obj") or "").strip() or None
        single_job_view = {**job_cfg, "action_id": action_id}
        views_by_action = job_cfg.get("views_by_action")
        if isinstance(views_by_action, dict) and views_by_action.get(action_id):
            single_job_view["views"] = views_by_action[action_id]
        action_name = resolve_action_name(single_job_view, action_cfg)

        fps, frame_start, frame_end = resolve_action_timing(action_cfg)
        cameras = resolve_cameras(single_job_view, scene_cfg, action_cfg=action_cfg)

        effective_kit = kit_id or "home"
        if club_id:
            out_dir = os.path.join(actions_output_dir, club_id, effective_kit, player_id, action_id)
        else:
            out_dir = os.path.join(actions_output_dir, player_id, action_id)

        kit_hex = resolve_kit_hexes_v2(clubs, club_id, effective_kit)
        expected_frames = max(1, frame_end - frame_start + 1)

        current_metadata = {
            "action_name": action_name,
            "fps": fps,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "is_captain": is_captain,
            "colors": {
                "shirt": kit_hex.get("shirt"),
                "shorts": kit_hex.get("shorts"),
                "socks": kit_hex.get("socks"),
                "captain_armband": kit_hex.get("captain_armband") if is_captain else None,
                "skin": effective_skin_hex,
                "shoes": effective_shoes_hex,
                "hair": (player.get("hair") or {}).get("tint_hex"),
                "gloves": (player.get("hands") or player.get("gloves") or {}).get("tint_hex"),
                "hands": (player.get("hands") or player.get("gloves") or {}).get("tint_hex"),
            },
            "face_mode": face_mode,
            "face_archetype": face_archetype_id if face_mode == "stylized" else "",
            "boot_color": boot_color_id,
            "kit_pattern": {
                "shirt_pattern": kit_hex.get("shirt_pattern", "solid"),
                "shirt_secondary": kit_hex.get("shirt_secondary"),
                "sleeve_color": kit_hex.get("sleeve_color"),
                "trim_color": kit_hex.get("trim_color"),
                "ring_y": kit_hex.get("ring_y", 0.62),
                "ring_height": kit_hex.get("ring_height", 0.16),
                "ring_back": kit_hex.get("ring_back", 0.0),
                "stripe_scale": kit_hex.get("stripe_scale", 6.0),
                "back_number_patch": kit_hex.get("back_number_patch", 1.0),
                "shorts_trim": kit_hex.get("shorts_trim"),
                "shorts_pattern": kit_hex.get("shorts_pattern", 0.0),
                "socks_trim": kit_hex.get("socks_trim"),
                "socks_pattern": kit_hex.get("socks_pattern", 0.0),
            },
            "face_texture": str(face_tex_rel or ""),
            "face_sha256": face_sha256,
            "face_mtime": face_mtime,
            "hair_type": str(hair_type or ""),
        }

        validator = CacheValidator(out_dir, force=force_render)
        cameras_to_render = validator.get_actions_to_render(
            cameras, expected_frames, current_metadata=current_metadata
        )

        if not cameras_to_render:
            print(
                f"[SKIP] Action '{action_id}' für {cameras} bereits komplett gerendert! "
                f"({expected_frames} Frames in {out_dir})",
                flush=True,
            )
            continue

        pending_plan.append(
            {
                "action_id": action_id,
                "action_cfg": action_cfg,
                "action_name": action_name,
                "rig_name": rig_name,
                "fps": fps,
                "frame_start": frame_start,
                "frame_end": frame_end,
                "effective_kit": effective_kit,
                "kit_hex": kit_hex,
                "out_dir": out_dir,
                "out_name": out_name,
                "cameras_to_render": cameras_to_render,
                "current_metadata": current_metadata,
                "validator": validator,
            }
        )

    if not pending_plan:
        print(f"[SKIP] Alle angeforderten Actions ({len(action_ids)}) für '{player_id}' sind bereits aktuell.", flush=True)
        return

    # ---- PHASE 2: SINGLE-SESSION PLAYER IDENTITY SETUP (1x PRO SPIELER!) ----
    print(
        f"[BATCH] Initialisiere Spieler '{player_id}' einmalig im Speicher für {len(pending_plan)} Action(s)...",
        flush=True,
    )

    skin_tint = effective_skin_hex
    apply_material_color(scene_cfg, "MAT_skin", skin_tint, debug=debug)
    apply_material_color(scene_cfg, "MAT_skin_head", skin_tint, debug=debug)
    if boot_entry is not None:
        apply_boot_color(player, project_root=project_root, debug=debug)
    else:
        apply_material_color(scene_cfg, "MAT_shoes", (player.get("shoes") or {}).get("tint_hex"), debug=debug)
    apply_material_color(scene_cfg, "MAT_hair", (player.get("hair") or {}).get("tint_hex"), debug=debug)
    gloves_tint = (player.get("hands") or player.get("gloves") or {}).get("tint_hex")
    if is_keeper_player:
        if not gloves_tint:
            gloves_tint = "#000000"
    elif face_mode == "stylized" and skin_tint:
        # Outfielders: sync hands to stylized skin tone for seamless arms-to-hands transition
        gloves_tint = skin_tint
    apply_material_color(scene_cfg, "MAT_gloves", gloves_tint, debug=debug)
    configure_gloves_shading(role=player.get("role"), debug=debug)

    apply_face(
        player_id=player_id,
        player_cfg=player,
        assets_root=assets_root,
        project_root=project_root,
        face_mode=face_mode,
        debug=debug,
    )

    player_number = job_cfg.get("number")
    if player_number is None:
        player_number = player.get("number")

    if bpy is not None:
        configure_fast_render_scene(bpy.context.scene)
        if bpy.context.scene.render.engine == "CYCLES":
            bpy.context.scene.cycles.threads_mode = "FIXED"
            bpy.context.scene.cycles.threads = 0

    render_ext = str(job_cfg.get("image_format", "webp")).lower().lstrip(".")
    if render_ext not in ("webp", "png"):
        render_ext = "webp"

    use_async_webp = (
        bpy is not None
        and render_ext == "webp"
        and bool(job_cfg.get("async_webp", True))
        and os.environ.get("OVERTURBO_ASYNC_WEBP", "1").strip() != "0"
    )
    webp_quality = int(job_cfg.get("webp_quality", DEFAULT_WEBP_QUALITY))
    webp_method = int(job_cfg.get("webp_method", DEFAULT_WEBP_METHOD))
    python_exe = resolve_venv_python(project_root=project_root, paths_cfg=paths_cfg) if use_async_webp else None
    shared_encoder = None
    if use_async_webp and python_exe:
        try:
            shared_encoder = AsyncWebPEncoder(
                python_exe=python_exe,
                quality=webp_quality,
                method=webp_method,
                debug=debug,
            ).start()
            print(
                f"[BATCH] Async WebP-Encoder aktiv (q={webp_quality}, method={webp_method})",
                flush=True,
            )
        except Exception as exc:
            print(f"[BATCH][WARN] Async WebP-Encoder Fallback auf Blender WEBP: {exc}", flush=True)
            shared_encoder = None

    applied_kit_id: str | None = None

    # ---- PHASE 3: IN-MEMORY MULTI-ACTION LOOP ----
    total_pending = len(pending_plan)
    try:
        for idx, item in enumerate(pending_plan, 1):
            action_id = item["action_id"]
            action_cfg = item["action_cfg"]
            action_name = item["action_name"]
            rig_name = item["rig_name"]
            fps = item["fps"]
            frame_start = item["frame_start"]
            frame_end = item["frame_end"]
            effective_kit = item["effective_kit"]
            kit_hex = item["kit_hex"]
            out_dir = item["out_dir"]
            out_name = item["out_name"]
            cameras_to_render = item["cameras_to_render"]
            current_metadata = item["current_metadata"]
            validator = item["validator"]

            print(
                f"⏳ Render-Fortschritt: {player_id} -> {action_id} ({idx}/{total_pending}) | Cams: {cameras_to_render}",
                flush=True,
            )
            validator.cleanup_targets(cameras_to_render)

            if effective_kit != applied_kit_id:
                if "badge_mode" in job_cfg and "badge_mode" not in kit_hex:
                    kit_hex["badge_mode"] = job_cfg["badge_mode"]
                _apply_kit_materials(
                    scene_cfg=scene_cfg,
                    assets_root=assets_root,
                    club_id=club_id,
                    kit_hex=kit_hex,
                    player_number=player_number,
                    apply_material_color_fn=apply_material_color,
                    apply_material_image_fn=apply_material_image,
                    is_captain=is_captain,
                    debug=debug,
                )
                applied_kit_id = effective_kit

            _configure_action_balls(action_id=action_id, action_cfg=action_cfg, debug=debug)

            rig = _find_rig(rig_name)
            applied_act = _apply_action(rig, action_name)

            if bpy is not None:
                scene = bpy.context.scene
                scene.render.fps = int(round(float(fps)))
                scene.frame_start = frame_start
                scene.frame_end = frame_end
                _timing_cfg = action_cfg.get("timing") if isinstance(action_cfg, dict) else None
                _allow_subrange = (
                    bool(_timing_cfg.get("allow_subrange", False))
                    if isinstance(_timing_cfg, dict)
                    else False
                )
                _validate_action_timing_guard(
                    applied_act,
                    action_name,
                    frame_start,
                    frame_end,
                    fps,
                    scene=scene,
                    allow_subrange=_allow_subrange,
                )

            render_kwargs: Dict[str, Any] = {
                "cameras": cameras_to_render,
                "out_dir": out_dir,
                "out_name": out_name,
                "frame_start": frame_start,
                "frame_end": frame_end,
                "ext": render_ext,
                "debug": debug,
            }
            try:
                sig_params = inspect.signature(render_frames_all_cams).parameters
                accepts_async = (
                    "async_encoder" in sig_params
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                )
            except (TypeError, ValueError):
                accepts_async = False
            if accepts_async:
                render_kwargs.update(
                    {
                        "async_encoder": shared_encoder,
                        "use_async_webp": use_async_webp,
                        "python_exe": python_exe,
                        "webp_quality": webp_quality,
                        "webp_method": webp_method,
                    }
                )

            files = render_frames_all_cams(**render_kwargs)

            print(f"=== DONE [{idx}/{total_pending}] {action_id} ===", flush=True)
            print("OUT_DIR:", out_dir, flush=True)
            print("WROTE:", len(files), "frames", flush=True)

            os.makedirs(out_dir, exist_ok=True)
            metadata_path = os.path.join(out_dir, "cache_metadata.json")
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(current_metadata, f, indent=2)

            for cam_name in cameras_to_render:
                cam_dir = os.path.join(out_dir, cam_name)
                if os.path.isdir(cam_dir):
                    cam_meta_path = os.path.join(cam_dir, "cache_metadata.json")
                    with open(cam_meta_path, "w", encoding="utf-8") as f:
                        json.dump(current_metadata, f, indent=2)

            # Lightweight memory hygiene between actions in long multi-action sessions
            gc.collect()
    finally:
        if shared_encoder is not None:
            shared_encoder.close()
