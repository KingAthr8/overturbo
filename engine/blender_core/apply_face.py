from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# bpy is only available inside Blender. Allow importing this module in non-Blender
# environments (e.g. linters, unit tests) by falling back to None.
try:
    import bpy  # type: ignore[import]
except ImportError:  # pragma: no cover - environment dependent
    bpy = None

from engine.blender_core.color_utils import hex_to_rgba01
from engine.blender_core.appearance_config import (
    get_boot_color_entry,
    normalize_archetype_id,
    resolve_stylized_face_asset,
)
from config.path_resolver import normalize_face_mode

_REPO_ROOT = Path(__file__).resolve().parents[2]


def apply_boot_color(
    player_cfg: Optional[Dict[str, Any]],
    project_root: Optional[Path | str] = None,
    debug: bool = False,
) -> Optional[str]:
    """
    Dynamically overrides MAT_shoes in Blender using config/boot_colors.json when
    `player_cfg["boot_color"]` is configured (e.g. "neon_volt", "metallic_gold").
    Sets both the `shoes` RGB node (rgb_linear) and Principled BSDF Roughness/Metallic.
    Returns the applied boot_color ID, or None if not set / bpy unavailable.
    """
    if not isinstance(player_cfg, dict):
        return None
    boot_id = str(player_cfg.get("boot_color") or "").strip().lower()
    if not boot_id:
        return None

    eff_root = Path(project_root).resolve() if project_root else _REPO_ROOT
    entry = get_boot_color_entry(boot_id, project_root=eff_root)
    if entry is None:
        print(f"[BOOTS][WARN] Unknown boot_color '{boot_id}' (not in config/boot_colors.json) — keeping fallback.", flush=True)
        return None

    if bpy is None:
        return boot_id

    rgb_lin = entry.get("rgb_linear")
    if isinstance(rgb_lin, (list, tuple)) and len(rgb_lin) >= 3:
        rgba = (float(rgb_lin[0]), float(rgb_lin[1]), float(rgb_lin[2]), 1.0)
    else:
        rgba = hex_to_rgba01(str(entry.get("hex") or "#14161A"))

    roughness = float(entry.get("roughness", 0.38))
    metallic = float(entry.get("metallic", 0.05))

    shoe_mats = _find_materials_by_name("MAT_shoes")
    if not shoe_mats:
        print("[BOOTS][WARN] Material 'MAT_shoes' not found in Blender scene!", flush=True)
        return None

    for mat in shoe_mats:
        if not mat.use_nodes or not mat.node_tree:
            continue
        rgb_updated = False
        for node in mat.node_tree.nodes:
            if node.type == "RGB" and (node.name == "shoes" or node.label == "shoes"):
                if hasattr(node, "outputs") and len(node.outputs) > 0:
                    node.outputs[0].default_value = rgba
                    rgb_updated = True
            elif node.type == "BSDF_PRINCIPLED":
                r_inp = node.inputs.get("Roughness")
                m_inp = node.inputs.get("Metallic")
                bc_inp = node.inputs.get("Base Color")
                if r_inp is not None and not r_inp.is_linked:
                    r_inp.default_value = roughness
                if m_inp is not None and not m_inp.is_linked:
                    m_inp.default_value = metallic
                if bc_inp is not None and not bc_inp.is_linked and not rgb_updated:
                    bc_inp.default_value = rgba
        if debug:
            print(
                f"[BOOTS][OK] Applied boot_color '{boot_id}' ({entry.get('hex')}) to '{mat.name}' "
                f"(rgb_linear={rgba[:3]}, roughness={roughness}, metallic={metallic})",
                flush=True,
            )

    return boot_id


def _find_materials_by_name(material_name: str) -> List[Any]:
    """Finds all material instances matching material_name or material_name.001, etc."""
    if bpy is None:
        return []
    candidates = []
    for m in bpy.data.materials:
        if m.name == material_name or m.name.startswith(material_name + "."):
            candidates.append(m)
    return candidates


def _set_rgb_node_in_material(material_name: str, rgb_node_name: str, rgba: Tuple[float, float, float, float], debug: bool = False) -> int:
    """Sets the output value of a named RGB node in all matching material instances."""
    materials = _find_materials_by_name(material_name)
    applied = 0
    for mat in materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.name == rgb_node_name or node.label == rgb_node_name:
                if hasattr(node, "outputs") and len(node.outputs) > 0:
                    node.outputs[0].default_value = rgba
                    applied += 1
                    if debug:
                        print(f"[FACE][DBG] Set RGB node '{rgb_node_name}' in material '{mat.name}' to {rgba}", flush=True)
                break
    return applied


def apply_modular_head(
    player: Union[Dict[str, Any], str],
    assets_root: str = "assets",
    debug: bool = False,
    **kwargs: Any
) -> None:
    """
    Applies the modular head system in Blender (Auto-Rig Pro / Player_01 setup):
    1. Player_01 Mesh: Ensures unified mesh 'Player_01' is visible.
    2. Texture Swap: Updates the Image Texture node ('face_png' / TEX_IMAGE) in HRN_Master_MASK to player PNG.
    3. Skin Sync: Updates RGB node 'skin' across HRN_Master_MASK, MAT_skin_head, MAT_skin.
    4. Hair Sync & Toggle: Sets all children of 'hair_anchor' to hidden (hide_viewport=True, hide_render=True)
       and enables only the matched hairstyle, syncing 'hair_color' RGB node on MAT_hair.
    """
    if bpy is None:
        if debug:
            print("[FACE][WARN] bpy not available. Running outside Blender environment.", flush=True)
        return

    eff_project_root = Path(kwargs.get("project_root") or _REPO_ROOT)

    # Normalize player data
    if isinstance(player, str):
        player_id = player.strip()
        player_cfg: Dict[str, Any] = {"player_id": player_id}
        # Try loading player config from disk: prioritize leagues/ structure
        for base_p in [
            eff_project_root / "leagues",
            eff_project_root / "config" / "players",
            Path("config/players"),
        ]:
            if base_p.exists():
                found = list(base_p.rglob(f"{player_id}.json"))
                if found:
                    cfg_path = found[0]
                    break
        else:
            cfg_path = eff_project_root / "config" / "players" / f"{player_id}.json"
        if cfg_path.exists():
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    player_cfg = json.load(f)
            except Exception as e:
                if debug:
                    print(f"[FACE][WARN] Could not load player config for {player_id}: {e}", flush=True)
    elif isinstance(player, dict):
        player_cfg = player
        player_id = str(player_cfg.get("player_id") or player_cfg.get("player_ident") or "player")
    else:
        print(f"[FACE][ERROR] Invalid player parameter: {type(player)}", flush=True)
        return

    if debug:
        print(f"[FACE][INFO] Applying modular head for: {player_id}", flush=True)

    # ---------------------------------------------------------
    # 1. Unified Player Mesh Visibility & Body Type Shape Keys (Player_01)
    # ---------------------------------------------------------
    player_mesh = bpy.data.objects.get("Player_01")
    if player_mesh:
        player_mesh.hide_render = False
        player_mesh.hide_viewport = False
        if debug:
            print("[FACE][OK] 'Player_01' unified mesh enabled.", flush=True)

        # Statur / Körpertyp Shape Keys steuern (standard, slim, muscular, stocky)
        body_type = str(player_cfg.get("body_type") or player_cfg.get("body_shape") or "standard").strip().lower()
        if body_type in ("athletic", "default"):
            body_type = "standard"

        if hasattr(player_mesh.data, "shape_keys") and player_mesh.data.shape_keys:
            for key_name in ["body_slim", "body_muscular", "body_stocky"]:
                kb = player_mesh.data.shape_keys.key_blocks.get(key_name)
                if kb:
                    kb.value = 0.0

            if body_type != "standard":
                target_key = f"body_{body_type}" if not body_type.startswith("body_") else body_type
                kb = player_mesh.data.shape_keys.key_blocks.get(target_key)
                if kb:
                    kb.value = 1.0
                    if debug:
                        print(f"[FACE][OK] Applied body shape key '{target_key}' on Player_01", flush=True)
    else:
        print("[FACE][WARN] 'Player_01' object not found in scene!", flush=True)

    # ---------------------------------------------------------
    # 2. Texture Swap on HRN_Master_MASK (TEX_IMAGE / face_png)
    # ---------------------------------------------------------
    eff_face_mode = normalize_face_mode(kwargs.get("face_mode"))
    stylized_skin_hex: Optional[str] = None
    stylized_skin_linear: Optional[Tuple[float, float, float, float]] = None
    stylized_has_beard: bool = False
    stylized_beard_hex: Optional[str] = None
    stylized_beard_density: float = 0.80
    resolved_face_path = None

    if eff_face_mode == "stylized":
        arch_id = normalize_archetype_id(player_cfg.get("face_archetype"))
        if not arch_id:
            print(
                f"[FACE][WARN] [STYLIZED] Spieler '{player_id}' hat noch kein 'face_archetype' zugewiesen "
                "(config/players oder Appearance-Picker pruefen) — Fallback auf Photo-Textur.",
                flush=True,
            )
        else:
            stylized_path, arch_entry = resolve_stylized_face_asset(arch_id, project_root=eff_project_root)
            if stylized_path is not None and stylized_path.is_file():
                resolved_face_path = str(stylized_path.resolve())
                if isinstance(arch_entry, dict):
                    if arch_entry.get("skin_hex"):
                        stylized_skin_hex = str(arch_entry["skin_hex"]).strip()
                    lin = arch_entry.get("skin_rgb_linear")
                    if isinstance(lin, (list, tuple)) and len(lin) >= 3:
                        stylized_skin_linear = (float(lin[0]), float(lin[1]), float(lin[2]), 1.0)
                    stylized_has_beard = bool(arch_entry.get("has_beard", False))
                    if arch_entry.get("beard_hex"):
                        stylized_beard_hex = str(arch_entry["beard_hex"]).strip()
                    if arch_entry.get("beard_density") is not None:
                        stylized_beard_density = float(arch_entry["beard_density"])
                print(
                    f"[FACE][OK] [STYLIZED] Nutze Archetyp '{arch_id}' ({stylized_path.name}, "
                    f"skin={stylized_skin_hex or 'player_fallback'}, "
                    f"beard={stylized_beard_hex if stylized_has_beard else 'none'}) fuer '{player_id}'.",
                    flush=True,
                )
            else:
                print(
                    f"[FACE][WARN] [STYLIZED] Gecroppte Archetyp-Textur fuer '{arch_id}' "
                    f"(Spieler '{player_id}') fehlt unter assets/face_archetypes/cropped/{arch_id}.png "
                    "— Fallback auf Photo-Textur.",
                    flush=True,
                )

    face_tex_rel = (
        player_cfg.get("face_texture")
        or player_cfg.get("face_texture_path")
        or player_cfg.get("playerhead_png")
        or player_cfg.get("face_png")
    )
    club_id = str(player_cfg.get("club_id") or "").strip()

    if not resolved_face_path:
        candidate_paths: List[str] = []
        if face_tex_rel:
            candidate_paths.append(str(face_tex_rel))
            candidate_paths.append(str(eff_project_root / str(face_tex_rel)))
            candidate_paths.append(os.path.join(assets_root, str(face_tex_rel)))

        if club_id and player_id:
            # Prioritize compact leagues/ structure: leagues/<league>/<club>/assets/heads/<player>.png
            try:
                for head_match in eff_project_root.glob(f"leagues/**/{club_id}/assets/heads/{player_id}.png"):
                    candidate_paths.append(str(head_match))
            except Exception:
                pass
            candidate_paths.append(str(eff_project_root / "assets" / "heads" / club_id / f"{player_id}.png"))
            candidate_paths.append(os.path.join(assets_root, "heads", club_id, f"{player_id}.png"))

        if player_id:
            try:
                for head_match in eff_project_root.glob(f"leagues/**/assets/heads/{player_id}.png"):
                    candidate_paths.append(str(head_match))
            except Exception:
                pass
            candidate_paths.append(str(eff_project_root / "assets" / "heads" / f"{player_id}.png"))
            candidate_paths.append(os.path.join(assets_root, "heads", f"{player_id}.png"))

        for p in candidate_paths:
            if p and os.path.isfile(p):
                resolved_face_path = os.path.abspath(p)
                break

    mask_mats = _find_materials_by_name("HRN_Master_MASK")
    if not mask_mats and player_mesh:
        for slot in player_mesh.material_slots:
            if slot.material and slot.material.name.startswith("HRN_Master_MASK"):
                mask_mats.append(slot.material)
    if not mask_mats:
        print("[FACE][WARN] Material 'HRN_Master_MASK' not found in Blender scene!", flush=True)

    loaded_face_img = None
    if resolved_face_path:
        try:
            img = bpy.data.images.load(resolved_face_path, check_existing=True)
            loaded_face_img = img
            target_labels = ("face_png", "Image Texture", "face_texture", "Bildtextur", "Bildtexturen")
            for mat in mask_mats:
                if not mat.use_nodes or not mat.node_tree:
                    continue
                tex_node = None
                for n in mat.node_tree.nodes:
                    if n.name in target_labels or n.label in target_labels:
                        tex_node = n
                        break
                if not tex_node:
                    for n in mat.node_tree.nodes:
                        if n.type == "TEX_IMAGE":
                            tex_node = n
                            break

                if tex_node and tex_node.type == "TEX_IMAGE":
                    tex_node.image = img
                    if debug:
                        print(f"[FACE][OK] Applied face texture '{os.path.basename(resolved_face_path)}' to node '{tex_node.name}' (label='{tex_node.label}') in material '{mat.name}'", flush=True)
                else:
                    print(f"[FACE][WARN] No TEX_IMAGE node found in material '{mat.name}'!", flush=True)
        except Exception as e:
            print(f"[FACE][ERROR] Failed to load face texture from '{resolved_face_path}': {e}", flush=True)
    else:
        if debug:
            print(f"[FACE][WARN] No face texture file found on disk for player '{player_id}'.", flush=True)

    # 2b. Face Projection and Mask Parameter Overrides (always configurable per player)
    param_map = {
        "face_scale_x": player_cfg.get("face_scale_x", player_cfg.get("face_width")),
        "face_scale_y": player_cfg.get("face_scale_y", player_cfg.get("face_height")),
        "face_offset_y": player_cfg.get("face_offset_y"),
        "face_fade_start": player_cfg.get("face_fade_start", player_cfg.get("fade_start")),
        "face_fade_end": player_cfg.get("face_fade_end", player_cfg.get("fade_end")),
        "face_rx": player_cfg.get("face_rx"),
        "face_ry": player_cfg.get("face_ry"),
    }
    for param_name, param_val in param_map.items():
        if param_val is not None:
            try:
                val_f = float(param_val)
                for mat in mask_mats:
                    if not mat.use_nodes or not mat.node_tree:
                        continue
                    v_node = mat.node_tree.nodes.get(param_name)
                    if v_node and hasattr(v_node, "outputs") and len(v_node.outputs) > 0:
                        v_node.outputs[0].default_value = val_f
                        if debug:
                            print(f"[FACE][DBG] Set Value node '{param_name}' in material '{mat.name}' to {val_f}", flush=True)
            except Exception as e:
                print(f"[FACE][WARN] Could not set param '{param_name}' = {param_val}: {e}", flush=True)

    # ---------------------------------------------------------
    # 3. Skin Sync (RGB node 'skin' across HRN_Master_MASK, MAT_skin_head, MAT_skin)
    # ---------------------------------------------------------
    skin_data = player_cfg.get("skin")
    skin_hex = None
    if isinstance(skin_data, dict):
        skin_hex = skin_data.get("tint_hex")
    elif isinstance(skin_data, str):
        skin_hex = skin_data
    if not skin_hex:
        skin_hex = player_cfg.get("skin_tint_hex") or player_cfg.get("skin_hex")

    # Im stylized-Modus hat der gesampelte Archetyp-Hautton Prioritaet (nahtloser Kopf-zu-Hals/Arme-Uebergang)
    if eff_face_mode == "stylized" and stylized_skin_hex:
        skin_hex = stylized_skin_hex

    if skin_hex or stylized_skin_linear is not None:
        try:
            rgba_skin = stylized_skin_linear if (eff_face_mode == "stylized" and stylized_skin_linear is not None) else hex_to_rgba01(skin_hex)
            skin_materials = ["HRN_Master_MASK", "MAT_skin_head", "MAT_skin", "MAT_hair"]
            for smat in skin_materials:
                hits = _set_rgb_node_in_material(smat, "skin", rgba_skin, debug=debug)
                if debug:
                    print(f"[FACE][INFO] Skin sync on '{smat}': {hits} node(s) updated.", flush=True)
        except Exception as e:
            print(f"[FACE][ERROR] Failed to apply skin color '{skin_hex}': {e}", flush=True)

    # ---------------------------------------------------------
    # 4. Hair Sync & Toggle (hair_anchor.children & RGB node 'hair_color')
    # ---------------------------------------------------------
    hair_data = player_cfg.get("hair")
    hair_type = ""
    hair_hex = "#1A1A1A"  # Default black placeholder

    if isinstance(hair_data, dict):
        hair_type = str(hair_data.get("type") or "").strip()
        hair_hex = str(hair_data.get("tint_hex") or hair_hex).strip()
    elif isinstance(hair_data, str):
        hair_hex = hair_data.strip()

    if player_cfg.get("hair_type"):
        hair_type = str(player_cfg.get("hair_type")).strip()
    if player_cfg.get("hair_tint_hex"):
        hair_hex = str(player_cfg.get("hair_tint_hex")).strip()

    is_hair_disabled = (
        not hair_type
        or hair_type.strip().lower() in ("none", "off", "no_hair", "texture_only", "false", "disabled", "0", "bald", "null", "clean", "none_mesh")
    )

    # Ensure collection 'hairs' is unhidden in render and viewport
    hairs_col = bpy.data.collections.get("hairs")
    if hairs_col:
        hairs_col.hide_render = False
        hairs_col.hide_viewport = False

    # Complete Hair Alias & Archetype Mapping (6 Groups: 20 BD + 10 Legacy)
    HAIR_ALIASES: Dict[str, str] = {
        # Legacy Engine Styles (hair01 - hair12)
        "hair01": "crop_forward_mop",
        "hair1": "crop_forward_mop",
        "hair02": "quiff_volume_pomp",
        "hair2": "quiff_volume_pomp",
        "hair03": "crop_forward_mop",
        "hair3": "crop_forward_mop",
        "hair04": "quiff_volume_pomp",
        "hair4": "quiff_volume_pomp",
        "hair05": "hair05",
        "hair5": "hair05",
        "hair06": "part_side_flow",
        "hair6": "part_side_flow",
        "hair07": "hair07",
        "hair7": "hair07",
        "hair08": "afro_ringlets_sphere",
        "hair8": "afro_ringlets_sphere",
        "hair09": "hair09",
        "hair9": "hair09",
        "hair10": "hair10",
        "hair11": "hair11",
        "hair12": "hair12",

        # Group 1: 01_SHORT_FADE
        "fade_buzzcut_clean": "fade_buzzcut_clean",
        "fade_buzzcut": "fade_buzzcut_clean",
        "buzzcut": "fade_buzzcut_clean",
        "fade_high_tight": "fade_buzzcut_clean",
        "bd_hair_04": "fade_buzzcut_clean",
        "hair16": "fade_buzzcut_clean",

        "fade_box_crop": "fade_box_crop",
        "fade_textured_crop": "fade_box_crop",
        "box_crop": "fade_box_crop",
        "bd_hair_08": "fade_box_crop",
        "hair20": "fade_box_crop",

        "fade_crew_caesar": "fade_crew_caesar",
        "caesar_cut": "fade_crew_caesar",
        "crew_cut": "fade_crew_caesar",
        "bd_hair_11": "fade_crew_caesar",
        "hair23": "fade_crew_caesar",

        "fade_receding_veteran": "fade_receding_veteran",
        "fade_receding": "fade_receding_veteran",
        "bald_fade": "fade_receding_veteran",
        "receding": "fade_receding_veteran",
        "bd_hair_13": "fade_receding_veteran",
        "hair25": "fade_receding_veteran",

        # Group 2: 02_TEXTURED_CROP
        "crop_broccoli_fade": "crop_broccoli_fade",
        "crop_broccoli": "crop_broccoli_fade",
        "broccoli": "crop_broccoli_fade",
        "broccoli_cut": "crop_broccoli_fade",
        "topp_hair": "crop_broccoli_fade",
        "bd_hair_07": "crop_broccoli_fade",
        "hair19": "crop_broccoli_fade",

        "crop_forward_mop": "crop_forward_mop",
        "crop_forward_fringe": "crop_forward_mop",
        "mop_fringe": "crop_forward_mop",
        "forward_fringe": "crop_forward_mop",
        "bd_hair_03": "crop_forward_mop",
        "hair15": "crop_forward_mop",

        "crop_messy_texture": "crop_messy_texture",
        "crop_messy_spikes": "crop_messy_texture",
        "messy_texture": "crop_messy_texture",
        "messy_spikes": "crop_messy_texture",
        "bd_hair_10": "crop_messy_texture",
        "hair22": "crop_messy_texture",

        # Group 3: 03_QUIFF_VOLUME
        "quiff_modern_high": "quiff_modern_high",
        "quiff_modern": "quiff_modern_high",
        "quiff_high": "quiff_modern_high",
        "quiff_pomp": "quiff_modern_high",
        "bd_hair_06": "quiff_modern_high",
        "hair18": "quiff_modern_high",

        "quiff_textured_crest": "quiff_textured_crest",
        "quiff_crest": "quiff_textured_crest",
        "mohawk_taper": "quiff_textured_crest",
        "bd_hair_02": "quiff_textured_crest",
        "hair14": "quiff_textured_crest",

        "quiff_brush_side": "quiff_brush_side",
        "quiff_side_swept": "quiff_brush_side",
        "quiff_taper_brush": "quiff_brush_side",
        "comb_over_taper": "quiff_brush_side",
        "bd_hair_15": "quiff_brush_side",
        "hair27": "quiff_brush_side",

        "quiff_volume_pomp": "quiff_volume_pomp",
        "pompadour_volume": "quiff_volume_pomp",
        "bd_hair_16": "quiff_volume_pomp",
        "hair28": "quiff_volume_pomp",

        # Group 4: 04_CLASSIC_PARTED
        "part_side_flow": "part_side_flow",
        "part_wavy_flow": "part_side_flow",
        "surfer_flow": "part_side_flow",
        "bd_hair_01": "part_side_flow",
        "hair13": "part_side_flow",

        "part_middle_curtains": "part_middle_curtains",
        "part_middle_curtain": "part_middle_curtains",
        "curtain_bangs": "part_middle_curtains",
        "curtains": "part_middle_curtains",
        "bd_hair_18": "part_middle_curtains",
        "hair30": "part_middle_curtains",

        "part_classic_executive": "part_classic_executive",
        "part_sharp_side": "part_classic_executive",
        "part_slicked_back": "part_classic_executive",
        "side_part_classic": "part_classic_executive",
        "bd_hair_20": "part_classic_executive",
        "hair32": "part_classic_executive",

        # Group 5: 05_AFRO_CURLS
        "afro_ringlets_sphere": "afro_ringlets_sphere",
        "afro_natural_sphere": "afro_ringlets_sphere",
        "afro_sphere": "afro_ringlets_sphere",
        "bd_hair_14": "afro_ringlets_sphere",
        "hair26": "afro_ringlets_sphere",

        "afro_blowout_taper": "afro_blowout_taper",
        "afro_tight_high": "afro_blowout_taper",
        "blowout_afro": "afro_blowout_taper",
        "bd_hair_17": "afro_blowout_taper",
        "hair29": "afro_blowout_taper",

        # Group 6: 06_BRAIDS_DREADS_LONG
        "braids_undercut_strands": "braids_undercut_strands",
        "braids_cornrows": "braids_undercut_strands",
        "braids_strands": "braids_undercut_strands",
        "bd_hair_05": "braids_undercut_strands",
        "hair17": "braids_undercut_strands",

        "dreads_crop_top": "dreads_crop_top",
        "dreads_fade_drop": "dreads_crop_top",
        "dreads_short": "dreads_crop_top",
        "bd_hair_09": "dreads_crop_top",
        "hair21": "dreads_crop_top",

        "long_half_tied_bun": "long_half_tied_bun",
        "long_man_bun": "long_half_tied_bun",
        "man_bun": "long_half_tied_bun",
        "long_tied_half": "long_half_tied_bun",
        "bd_hair_12": "long_half_tied_bun",
        "hair24": "long_half_tied_bun",

        "dreads_mullet_flow": "dreads_mullet_flow",
        "dreads_mullet": "dreads_mullet_flow",
        "bd_hair_19": "dreads_mullet_flow",
        "hair31": "dreads_mullet_flow",
    }
    # Canonical SSOT Hair Catalog resolution
    try:
        from engine.blender_core.hair_catalog import resolve_to_blender_object, get_hair_entry
        cat_entry = get_hair_entry(hair_type)
        if cat_entry and cat_entry.get("id") == "bald":
            is_hair_disabled = True
        elif cat_entry and cat_entry.get("blender_object"):
            hair_type = cat_entry["blender_object"]
    except Exception:
        pass

    norm_lookup = hair_type.strip().lower()
    if norm_lookup in HAIR_ALIASES:
        orig_hair_type = hair_type
        hair_type = HAIR_ALIASES[norm_lookup]
        if debug:
            print(f"[FACE][INFO] Mapped hair '{orig_hair_type}' -> '{hair_type}'.", flush=True)

    hair_anchor = bpy.data.objects.get("hair_anchor")
    if hair_anchor:
        hair_children = list(hair_anchor.children)
        # Step 1: Set all hair children to hidden by default (viewport AND render)
        for obj in hair_children:
            obj.hide_viewport = True
            obj.hide_render = True

        # Step 2: Only enable the matched hair object if hair is not disabled
        active_hair_obj = None
        if is_hair_disabled:
            print(f"[FACE][INFO] Hair mesh disabled ('{hair_type or 'none'}'). All {len(hair_children)} hair_anchor children hidden.", flush=True)
        else:
            norm_target = hair_type.replace("_", "").lower()
            matched_hair = False
            for obj in hair_children:
                norm_obj_name = obj.name.split(".")[0].replace("_", "").lower()
                if norm_obj_name == norm_target:
                    obj.hide_viewport = False
                    obj.hide_render = False
                    active_hair_obj = obj
                    matched_hair = True
                    if debug:
                        print(f"[FACE][OK] Enabled hair_anchor child: '{obj.name}'", flush=True)
            if not matched_hair:
                fallback_obj = bpy.data.objects.get("crop_broccoli_fade") or bpy.data.objects.get("part_side_flow")
                if fallback_obj:
                    fallback_obj.hide_viewport = False
                    fallback_obj.hide_render = False
                    active_hair_obj = fallback_obj
                    hair_type = fallback_obj.name
                    print(f"[FACE][WARN] Hair '{hair_type}' not found among hair_anchor.children. Falling back to '{fallback_obj.name}'.", flush=True)
                else:
                    print(f"[FACE][WARN] Hair '{hair_type}' not found among hair_anchor.children. All hairs remain hidden.", flush=True)
    else:
        active_hair_obj = None
        print("[FACE][WARN] Object 'hair_anchor' not found in scene!", flush=True)

    # Paket L2.5: Nahtlose Face-Mask-Integration (Super-Ellipsen-Feathering, BSDF-Paritaet & Perimeter Color Match)
    effective_skin_hex = skin_hex or "#D8B094"
    try:
        from engine.blender_core.hair_polish import apply_seamless_face_mask_polish
        effective_skin_hex = apply_seamless_face_mask_polish(
            player_mesh=player_mesh,
            face_image=loaded_face_img,
            skin_hex=effective_skin_hex,
            debug=debug,
        )
    except Exception as e:
        print(f"[FACE][WARN] Face-Mask-Seam-Polish uebersprungen ({e})", flush=True)

    # Paket L2: Nicht-destruktiver Hair-Fit, Matte-Strand-Shader, Kopfhaut-Taper, Bart-Bruecke & AO/SSS
    try:
        from engine.blender_core.hair_polish import apply_hair_polish
        apply_hair_polish(
            hair_id="bald" if is_hair_disabled else hair_type,
            hair_obj=active_hair_obj,
            player_mesh=player_mesh,
            hair_hex=hair_hex or "#1A1A1A",
            skin_hex=effective_skin_hex,
            has_beard=stylized_has_beard,
            beard_hex=stylized_beard_hex,
            beard_density=stylized_beard_density,
            debug=debug,
        )
    except Exception as e:
        print(f"[FACE][WARN] Hair-Polish-Overhaul uebersprungen ({e})", flush=True)

    # Sync hair color across hair materials
    if hair_hex:
        try:
            rgba_hair = hex_to_rgba01(hair_hex)
            hair_materials = ["MAT_hair", hair_type, "hair_color"] if hair_type else ["MAT_hair", "hair_color"]
            for hmat in hair_materials:
                _set_rgb_node_in_material(hmat, "hair_color", rgba_hair, debug=debug)

            # Global sweep: check all materials for 'hair_color' node
            for mat in bpy.data.materials:
                if mat.use_nodes and mat.node_tree:
                    for node in mat.node_tree.nodes:
                        if (node.name == "hair_color" or node.label == "hair_color") and hasattr(node, "outputs") and len(node.outputs) > 0:
                            node.outputs[0].default_value = rgba_hair
        except Exception as e:
            print(f"[FACE][ERROR] Failed to apply hair color '{hair_hex}': {e}", flush=True)

    # 5. Dynamic Boot Color Override (MAT_shoes via config/boot_colors.json)
    applied_boot = apply_boot_color(player_cfg, project_root=eff_project_root, debug=debug)

    print(
        f"[FACE][SUCCESS] Modular head configured on Player_01 for '{player_id}' "
        f"(mode: {eff_face_mode}, hair: {hair_type or 'none'}, boot: {applied_boot or 'default'}).",
        flush=True,
    )


def apply_face(
    player_id: Optional[str] = None,
    collection_name: str = "heads",
    debug: bool = False,
    player_cfg: Optional[Dict[str, Any]] = None,
    assets_root: str = "assets",
    **kwargs: Any
) -> None:
    """
    Unified entry point for head application on Player_01.
    """
    apply_modular_head(
        player=player_cfg if player_cfg is not None else (player_id or "player"),
        assets_root=assets_root,
        debug=debug,
        **kwargs
    )

