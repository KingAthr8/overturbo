#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PBR Material Audit & Finalization for `blender/player.blend` (`Player_01`).

Calibrates:
- Skin & Face Harmony (`HRN_Master_MASK`, `MAT_skin_head`, `MAT_skin`):
  Roughness = 0.58, Specular IOR Level = 0.35, IOR = 1.45, Sheen = 0.0, Coat = 0.0
- Hair (`MAT_hair`):
  Roughness = 0.52, Specular IOR Level = 0.36, IOR = 1.48, Coat = 0.04, Sheen = 0.32
- Matte Sportswear Textiles (`MAT_shirt`, `MAT_shorts`, `MAT_socks`):
  Shirt/Shorts: Roughness = 0.80, Specular = 0.28, IOR = 1.46, Sheen = 0.18
  Socks:        Roughness = 0.83, Specular = 0.25, IOR = 1.46, Sheen = 0.22
- Decals & Applications (`MAT_number`, `MAT_club`):
  Zero-fringe Smoothstep Alpha Clean `[0.08, 0.96]` + Alpha-driven Roughness/Sheen Mix
  so transparent quad borders match `MAT_shirt` 100% without bright halos or specular seams.
- Equipment (`MAT_shoes`, `MAT_gloves`):
  Shoes:  Roughness = 0.40, Specular = 0.48, IOR = 1.48, Coat = 0.08
  Gloves: Roughness = 0.65, Specular = 0.35, IOR = 1.46
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import bpy
except ImportError:
    bpy = None

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


PBR_TARGETS = {
    "HRN_Master_MASK": {
        "Roughness": 0.58,
        "Specular IOR Level": 0.35,
        "IOR": 1.45,
        "Metallic": 0.0,
        "Coat Weight": 0.0,
        "Sheen Weight": 0.0,
    },
    "MAT_skin_head": {
        "Roughness": 0.58,
        "Specular IOR Level": 0.35,
        "IOR": 1.45,
        "Metallic": 0.0,
        "Coat Weight": 0.0,
        "Sheen Weight": 0.0,
    },
    "MAT_skin": {
        "Roughness": 0.58,
        "Specular IOR Level": 0.35,
        "IOR": 1.45,
        "Metallic": 0.0,
        "Coat Weight": 0.0,
        "Sheen Weight": 0.0,
    },
    "MAT_hair": {
        "Roughness": 0.52,
        "Specular IOR Level": 0.36,
        "IOR": 1.48,
        "Metallic": 0.0,
        "Coat Weight": 0.04,
        "Sheen Weight": 0.32,
    },
    "MAT_shirt": {
        "Roughness": 0.80,
        "Specular IOR Level": 0.28,
        "IOR": 1.46,
        "Metallic": 0.0,
        "Coat Weight": 0.0,
        "Sheen Weight": 0.18,
        "Sheen Roughness": 0.65,
    },
    "MAT_shorts": {
        "Roughness": 0.80,
        "Specular IOR Level": 0.28,
        "IOR": 1.46,
        "Metallic": 0.0,
        "Coat Weight": 0.0,
        "Sheen Weight": 0.18,
        "Sheen Roughness": 0.65,
    },
    "MAT_socks": {
        "Roughness": 0.83,
        "Specular IOR Level": 0.25,
        "IOR": 1.46,
        "Metallic": 0.0,
        "Coat Weight": 0.0,
        "Sheen Weight": 0.22,
        "Sheen Roughness": 0.70,
    },
    "MAT_shoes": {
        "Roughness": 0.40,
        "Specular IOR Level": 0.48,
        "IOR": 1.48,
        "Metallic": 0.0,
        "Coat Weight": 0.08,
        "Coat Roughness": 0.25,
        "Sheen Weight": 0.0,
    },
    "MAT_gloves": {
        "Roughness": 0.65,
        "Specular IOR Level": 0.35,
        "IOR": 1.46,
        "Metallic": 0.0,
        "Coat Weight": 0.0,
        "Sheen Weight": 0.0,
    },
}


def _ensure_mat_skin_head():
    """Ensure `MAT_skin_head` exists as a clean synced material datablock for runtime skin sync."""
    mat = bpy.data.materials.get("MAT_skin_head")
    if mat is None:
        mat = bpy.data.materials.new(name="MAT_skin_head")
    mat.use_fake_user = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    rgb = nodes.new("ShaderNodeRGB")
    rgb.name = "skin"
    rgb.label = "skin"
    rgb.outputs[0].default_value = (0.6514, 0.2874, 0.2195, 1.0)
    rgb.location = (-320, 120)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "Principled BSDF"
    bsdf.location = (-40, 120)

    out = nodes.new("ShaderNodeOutputMaterial")
    out.name = "Material-Ausgabe"
    out.location = (260, 120)

    links.new(rgb.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _configure_decal_material(mat_name: str, tex_node_name: str, decal_roughness: float, decal_sheen: float):
    """
    Rebuilds/upgrades `MAT_number` and `MAT_club` for zero-fringe alpha blending and
    seamless roughness/sheen transition onto `MAT_shirt` (Roughness=0.80, Sheen=0.18).
    """
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        raise RuntimeError(f"Material {mat_name} missing in player.blend")

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links

    shirt_node = nodes.get("shirt")
    tex_node = nodes.get(tex_node_name)
    mix_node = nodes.get("Mischen")
    bsdf = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    out_node = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)

    if not (shirt_node and tex_node and mix_node and bsdf and out_node):
        raise RuntimeError(f"Unexpected node structure in {mat_name}")

    # Remove previous helper nodes if re-running
    for helper_name in ("Alpha_Clean", "Roughness_Mix", "Sheen_Mix"):
        old = nodes.get(helper_name)
        if old is not None:
            nodes.remove(old)

    tex_node.extension = "CLIP"
    tex_node.interpolation = "Linear"
    if tex_node.image and hasattr(tex_node.image, "alpha_mode"):
        tex_node.image.alpha_mode = "STRAIGHT"

    # Smoothstep clamp [0.08, 0.96] suppresses bilinear RGB bleed from (255,255,255,0) border texels
    alpha_clean = nodes.new("ShaderNodeMapRange")
    alpha_clean.name = "Alpha_Clean"
    alpha_clean.label = "Zero-Fringe Alpha"
    alpha_clean.interpolation_type = "SMOOTHSTEP"
    alpha_clean.clamp = True
    alpha_clean.inputs["From Min"].default_value = 0.08
    alpha_clean.inputs["From Max"].default_value = 0.96
    alpha_clean.inputs["To Min"].default_value = 0.0
    alpha_clean.inputs["To Max"].default_value = 1.0
    alpha_clean.location = (-220, -80)

    # Mix Roughness: 0.80 (MAT_shirt) -> decal_roughness where decal is opaque
    rough_mix = nodes.new("ShaderNodeMapRange")
    rough_mix.name = "Roughness_Mix"
    rough_mix.label = "Shirt->Decal Roughness"
    rough_mix.interpolation_type = "LINEAR"
    rough_mix.clamp = True
    rough_mix.inputs["From Min"].default_value = 0.0
    rough_mix.inputs["From Max"].default_value = 1.0
    rough_mix.inputs["To Min"].default_value = 0.80
    rough_mix.inputs["To Max"].default_value = decal_roughness
    rough_mix.location = (40, -160)

    # Mix Sheen: 0.18 (MAT_shirt) -> decal_sheen where decal is opaque
    sheen_mix = nodes.new("ShaderNodeMapRange")
    sheen_mix.name = "Sheen_Mix"
    sheen_mix.label = "Shirt->Decal Sheen"
    sheen_mix.interpolation_type = "LINEAR"
    sheen_mix.clamp = True
    sheen_mix.inputs["From Min"].default_value = 0.0
    sheen_mix.inputs["From Max"].default_value = 1.0
    sheen_mix.inputs["To Min"].default_value = 0.18
    sheen_mix.inputs["To Max"].default_value = decal_sheen
    sheen_mix.location = (40, -340)

    # Re-wire cleanly
    links.new(tex_node.outputs["Alpha"], alpha_clean.inputs["Value"])
    links.new(alpha_clean.outputs["Result"], mix_node.inputs["Factor"])
    links.new(shirt_node.outputs["Color"], mix_node.inputs[6])
    links.new(tex_node.outputs["Color"], mix_node.inputs[7])
    links.new(mix_node.outputs[2], bsdf.inputs["Base Color"])

    links.new(alpha_clean.outputs["Result"], rough_mix.inputs["Value"])
    links.new(rough_mix.outputs["Result"], bsdf.inputs["Roughness"])

    if "Sheen Weight" in bsdf.inputs:
        links.new(alpha_clean.outputs["Result"], sheen_mix.inputs["Value"])
        links.new(sheen_mix.outputs["Result"], bsdf.inputs["Sheen Weight"])
    if "Sheen Roughness" in bsdf.inputs:
        bsdf.inputs["Sheen Roughness"].default_value = 0.65
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.28
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.46
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0

    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])


def apply_player_pbr_calibration(save_blend: bool = True) -> dict:
    if bpy is None:
        raise RuntimeError("bpy is required")

    from engine.blender_core.setup_face_mask import configure_hrn_master_mask

    _ensure_mat_skin_head()
    configure_hrn_master_mask(save_blend=False)

    summary = {}
    for mat_name, params in PBR_TARGETS.items():
        mat = bpy.data.materials.get(mat_name)
        if mat is None:
            raise RuntimeError(f"Expected material '{mat_name}' missing")
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is None:
            raise RuntimeError(f"No Principled BSDF in '{mat_name}'")
        for sock_name, val in params.items():
            if sock_name in bsdf.inputs:
                for lk in list(bsdf.inputs[sock_name].links):
                    mat.node_tree.links.remove(lk)
                bsdf.inputs[sock_name].default_value = val
        summary[mat_name] = {
            "roughness": round(float(bsdf.inputs["Roughness"].default_value), 3),
            "specular": round(float(bsdf.inputs["Specular IOR Level"].default_value), 3),
            "ior": round(float(bsdf.inputs["IOR"].default_value), 3),
        }

    # Configure decals: vinyl heat-transfer number (0.54) and woven embroidered club badge (0.62)
    _configure_decal_material("MAT_number", "number", decal_roughness=0.54, decal_sheen=0.02)
    _configure_decal_material("MAT_club", "club", decal_roughness=0.62, decal_sheen=0.10)
    summary["MAT_number"] = {"decal_roughness": 0.54, "base_roughness": 0.80, "alpha_clean": [0.08, 0.96]}
    summary["MAT_club"] = {"decal_roughness": 0.62, "base_roughness": 0.80, "alpha_clean": [0.08, 0.96]}

    # Clear any temporary preview image pointers on MAT_number / MAT_club before saving canonical blend
    for m_name, t_name in (("MAT_number", "number"), ("MAT_club", "club")):
        tn = bpy.data.materials[m_name].node_tree.nodes.get(t_name)
        if tn:
            tn.image = None

    if save_blend:
        bpy.ops.wm.save_mainfile()
        print(f"[PBR] Saved calibrated player.blend -> {bpy.data.filepath}", flush=True)

    return summary


def render_pbr_preview(out_dir: Path) -> list[Path]:
    """Renders a 3-camera PBR showcase (`CAM_head`, `CAM_front`, `CAM_back`) in memory without modifying player.blend."""
    from engine.blender_core.apply_face import apply_face
    from engine.commands.command_utils import (
        apply_material_color,
        apply_material_image,
        configure_gloves_shading,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    scene_cfg = json.loads((REPO_ROOT / "config" / "scene_map.json").read_text(encoding="utf-8"))
    player_cfg = json.loads(
        (REPO_ROOT / "config" / "players" / "werder_bremen" / "weiser.json").read_text(encoding="utf-8")
    )
    club_cfg = json.loads((REPO_ROOT / "config" / "clubs" / "werder_bremen.json").read_text(encoding="utf-8"))
    kit = club_cfg["kits"]["home"]

    skin_hex = player_cfg["skin"]["tint_hex"]
    apply_material_color(scene_cfg, "MAT_skin", skin_hex)
    apply_material_color(scene_cfg, "MAT_skin_head", skin_hex)
    apply_material_color(scene_cfg, "MAT_shoes", player_cfg["shoes"]["tint_hex"])
    apply_material_color(scene_cfg, "MAT_hair", player_cfg["hair"]["tint_hex"])
    apply_material_color(scene_cfg, "MAT_gloves", player_cfg["gloves"]["tint_hex"])
    configure_gloves_shading(role="outfield")

    apply_material_color(scene_cfg, "MAT_shirt", kit["shirt"])
    apply_material_color(scene_cfg, "MAT_shorts", kit["shorts"])
    apply_material_color(scene_cfg, "MAT_socks", kit["socks"])
    apply_material_color(scene_cfg, "MAT_number", kit["shirt"])
    apply_material_color(scene_cfg, "MAT_club", kit["shirt"])

    badge_path = REPO_ROOT / "assets" / "clubs" / "logo" / "werder_bremen.png"
    num_path = REPO_ROOT / "assets" / "numbers" / "white" / f"{player_cfg['number']}.png"
    apply_material_image(scene_cfg, "MAT_club", str(badge_path))
    apply_material_image(scene_cfg, "MAT_number", str(num_path))

    apply_face(
        player_id="weiser",
        player_cfg=player_cfg,
        assets_root=str(REPO_ROOT / "assets"),
        project_root=str(REPO_ROOT),
    )

    # Set idle pose frame 1 for clean showcase
    rig = bpy.data.objects.get("rig")
    idle_act = bpy.data.actions.get("idle")
    if rig and idle_act:
        if rig.animation_data is None:
            rig.animation_data_create()
        rig.animation_data.action = idle_act
        if hasattr(idle_act, "slots") and len(idle_act.slots) > 0:
            rig.animation_data.action_slot = idle_act.slots[0]

    # Hide auxiliary props/balls during clean material preview
    for bname in ("ball", "balL", "Ball", "ball_l", "ball_r", "ball_under_l", "ball_under_r"):
        bo = bpy.data.objects.get(bname)
        if bo:
            bo.hide_render = True

    sc = bpy.context.scene
    sc.frame_set(1)
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.resolution_x = 1280
    sc.render.resolution_y = 1280

    rendered = []
    for cam_name in ("CAM_head", "CAM_front", "CAM_back"):
        cam_obj = bpy.data.objects.get(cam_name)
        if not cam_obj:
            continue
        sc.camera = cam_obj
        out_p = out_dir / f"pbr_{cam_name}.png"
        sc.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        rendered.append(out_p)
        print(f"[PBR] Rendered preview -> {out_p}", flush=True)

    return rendered


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--preview-dir", type=str, default="")
    args = ap.parse_args(argv)

    summary = apply_player_pbr_calibration(save_blend=not args.no_save)
    print("[PBR] Calibration Summary:", json.dumps(summary, indent=2), flush=True)
    if args.preview_dir:
        render_pbr_preview(Path(args.preview_dir))


if __name__ == "__main__":
    main()
