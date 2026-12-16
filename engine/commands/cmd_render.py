# engine/commands/cmd_render.py
from __future__ import annotations

import os
import shutil
from typing import Any, Dict, List, Optional

from engine.blender_core.io_json import read_json
from engine.blender_core.color_utils import resolve_kit_hexes_v2
from engine.blender_core.apply_face import apply_face
from engine.blender_core.render_stills import render_view_sequence


def run(job_path: str, paths_path: str, scene_path: str, debug: bool = False):
    print("=== CMD_RENDER RUN ===", flush=True)

    job_cfg   = read_json(job_path)
    paths_cfg = read_json(paths_path)
    scene_cfg = read_json(scene_path)

    # Importiere die neuen Utility-Funktion erst nach dem Cache-Check
    from .command_utils import apply_material_color, apply_named_material_color, apply_material_value, apply_material_image, CacheValidator, safe_name, load_dir_map, resolve_cameras, configure_gloves_shading

    # basics
    assets_root = paths_cfg.get("assets_root")
    output_root = paths_cfg.get("output_root")
    players_dir = paths_cfg.get("players_dir")
    clubs_dir   = paths_cfg.get("clubs_dir")

    if not assets_root or not output_root:
        raise RuntimeError("paths_config missing assets_root/output_root")
    if not players_dir or not clubs_dir:
        raise RuntimeError("paths_config missing players_dir/clubs_dir")

    # load all players/clubs as maps (robust + scalable)
    players = load_dir_map(players_dir, "player_id")
    clubs   = load_dir_map(clubs_dir, "club_id")

    player_id = (job_cfg.get("player_id") or "").strip()
    if not player_id:
        raise RuntimeError("job.player_id missing")

    player = players.get(player_id) or players.get(player_id.lower())
    if not isinstance(player, dict):
        raise RuntimeError(f"player not found: {player_id}")

    club_id = (job_cfg.get("club_id") or player.get("club_id") or "").strip()
    kit_id  = (job_cfg.get("kit_id")  or "kit_home").strip()
    if not club_id:
        raise RuntimeError("club_id missing (job.club_id or player.club_id)")

    cameras = resolve_cameras(job_cfg, scene_cfg)
    # output naming
    out_name = safe_name(job_cfg.get("out_name") or f"{player_id}_{club_id}_{job_cfg.get('key','job')}")
    out_dir  = os.path.join(output_root, "preview", out_name)

    # ---- CACHE CHECK ----
    force_render = job_cfg.get("force", False) or os.environ.get("OVERTURBO_FORCE", "0") == "1"
    
    validator = CacheValidator(out_dir, force=force_render)
    # Für Stills gibt es keine Unterordner, die Dateien liegen direkt im out_dir
    cameras_to_render = validator.get_stills_to_render(cameras, out_name)
                
    if not cameras_to_render:
        print(f"[SKIP] Stills '{out_name}' für {cameras} bereits komplett gerendert!", flush=True)
        return
        
    print(f"[CACHE] Rendere nur fehlende Kameras: {cameras_to_render}", flush=True)
    
    # Bereinige die Zieldateien, die neu gerendert werden.
    for cam in cameras_to_render:
        stale_file = os.path.join(out_dir, f"{out_name}_{cam}.png")
        if os.path.exists(stale_file):
            os.remove(stale_file)

    # ---- APPLY KIT COLORS ----
    kit_hex = resolve_kit_hexes_v2(clubs, club_id, kit_id)

    apply_material_color(scene_cfg, "MAT_shirt",   kit_hex.get("shirt"),  palette=None, debug=debug)
    apply_material_color(scene_cfg, "MAT_shorts",  kit_hex.get("shorts"), palette=None, debug=debug)
    apply_material_color(scene_cfg, "MAT_socks",   kit_hex.get("socks"),  palette=None, debug=debug)

    # ---- APPLY PROCEDURAL PATTERNS ----
    sec_col = kit_hex.get("shirt_secondary") or kit_hex.get("shirt")
    slv_col = kit_hex.get("sleeve_color") or kit_hex.get("shirt")
    trm_col = kit_hex.get("trim_color") or kit_hex.get("trim") or kit_hex.get("shirt")
    apply_named_material_color("MAT_shirt", "shirt_secondary", sec_col, debug=debug)
    apply_named_material_color("MAT_shirt", "sleeve_color", slv_col, debug=debug)
    apply_named_material_color("MAT_shirt", "trim_color", trm_col, debug=debug)

    pat_id = float(kit_hex.get("shirt_pattern_id", 0.0))
    apply_material_value("MAT_shirt", "shirt_pattern", pat_id, debug=debug)
    apply_material_value("MAT_shirt", "ring_y", float(kit_hex.get("ring_y", 0.62)), debug=debug)
    apply_material_value("MAT_shirt", "ring_height", float(kit_hex.get("ring_height", 0.16)), debug=debug)
    apply_material_value("MAT_shirt", "ring_back", float(kit_hex.get("ring_back", 0.0)), debug=debug)
    apply_material_value("MAT_shirt", "stripe_scale", float(kit_hex.get("stripe_scale", 6.0)), debug=debug)
    apply_material_value("MAT_shirt", "back_number_patch", float(kit_hex.get("back_number_patch", 1.0)), debug=debug)

    shorts_trim_col = kit_hex.get("shorts_trim") or kit_hex.get("shorts")
    apply_named_material_color("MAT_shorts", "shorts_trim", shorts_trim_col, debug=debug)
    apply_material_value("MAT_shorts", "shorts_pattern", float(kit_hex.get("shorts_pattern", 0.0)), debug=debug)

    socks_trim_col = kit_hex.get("socks_trim") or kit_hex.get("socks")
    apply_named_material_color("MAT_socks", "socks_trim", socks_trim_col, debug=debug)
    apply_material_value("MAT_socks", "socks_pattern", float(kit_hex.get("socks_pattern", 0.0)), debug=debug)

    # ---- APPLY SHIRT COLOR TO NUMBER & BADGE BACKGROUND ----
    apply_material_color(scene_cfg, "MAT_number", kit_hex.get("shirt"),  palette=None, debug=debug)
    apply_material_color(scene_cfg, "MAT_club",    kit_hex.get("shirt"),  palette=None, debug=debug)

    # ---- APPLY PLAYER COLORS ON Player_01 ----
    skin_tint = (player.get("skin") or {}).get("tint_hex")
    apply_material_color(scene_cfg, "MAT_skin",      skin_tint,                                   palette=None, debug=debug)
    apply_material_color(scene_cfg, "MAT_skin_head", skin_tint,                                   palette=None, debug=debug)
    apply_material_color(scene_cfg, "MAT_shoes",     (player.get("shoes")  or {}).get("tint_hex"), palette=None, debug=debug)
    apply_material_color(scene_cfg, "MAT_hair",      (player.get("hair")   or {}).get("tint_hex"), palette=None, debug=debug)
    gloves_tint = (player.get("hands") or player.get("gloves") or {}).get("tint_hex")
    if not gloves_tint and str(player.get("role") or "").lower() in ("gk", "goalkeeper"):
        gloves_tint = "#000000"
    apply_material_color(scene_cfg, "MAT_gloves",    gloves_tint, palette=None, debug=debug)
    configure_gloves_shading(role=player.get("role"), debug=debug)

    # ---- APPLY BADGE AND NUMBER TEXTURES ----
    club_badge = kit_hex.get("club_badge") or club_id
    badge_mode = job_cfg.get("badge_mode") or kit_hex.get("badge_mode", "stylized")
    if club_id == "referee":
        apply_material_image(scene_cfg, "MAT_club", os.path.join(assets_root, "empty.png"), debug=debug)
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
            apply_material_image(scene_cfg, "MAT_club", found_badge_path, debug=debug)

    player_number = job_cfg.get("number")
    if player_number is None:
        player_number = player.get("number")
        
    num_col_name = kit_hex.get("numbers_color") or "white"
    if club_id == "referee" or player_number is None or str(player_number).strip().lower() in ("", "0", "none", "null"):
        apply_material_image(scene_cfg, "MAT_number", os.path.join(assets_root, "empty.png"), debug=debug)
    else:
        try:
            from engine.blender_core.color_utils import resolve_number_texture_path
        except ImportError:
            from blender_core.color_utils import resolve_number_texture_path
        number_path = resolve_number_texture_path(
            assets_root, num_col_name, player_number, shirt_hex=kit_hex.get("shirt")
        )
        apply_material_image(scene_cfg, "MAT_number", number_path, debug=debug)

    # ---- APPLY MODULAR HEAD & FACE (Texture, Skin, Hair) ----
    apply_face(
        player_id=player_id,
        player_cfg=player,
        assets_root=assets_root,
        face_mode=job_cfg.get("face_mode"),
        debug=debug,
    )

    # ---- RENDER STILL PNGS ----
    files = render_view_sequence(
        cameras=cameras_to_render,
        out_dir=out_dir,
        out_name=out_name,
        ext="png",
        debug=debug
    )

    print("=== DONE ===", flush=True)
    print("OUT_DIR:", out_dir, flush=True)
    for f in files:
        print("WROTE:", f, flush=True)