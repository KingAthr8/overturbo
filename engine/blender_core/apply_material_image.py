# engine/blender_core/apply_material_image.py
from __future__ import annotations

try:
    import bpy  # type: ignore
except ImportError:
    bpy = None
import os

def set_image_node(material_name: str, image_node_name: str, image_path: str) -> None:
    """
    Sets the image path for an Image Texture node inside a material.
    Applies to material_name AND all variants like material_name.001, .002, ...
    """
    candidates = []
    for m in bpy.data.materials:
        if m.name == material_name or m.name.startswith(material_name + "."):
            candidates.append(m)

    if not candidates:
        print(f"[MAT_IMG][WARN] Material not found: {material_name}. Skipping.", flush=True)
        return

    if not image_path or not os.path.exists(image_path):
        print(f"[MAT_IMG][WARN] Image path not valid: {image_path}", flush=True)
        return

    # Load image into Blender (or get if already loaded)
    img = bpy.data.images.load(image_path, check_existing=True)
    if hasattr(img, "alpha_mode"):
        img.alpha_mode = "STRAIGHT"

    applied = 0
    for mat in candidates:
        if not mat.use_nodes or not mat.node_tree:
            print(f"[MAT_IMG][WARN] Material has no node tree: {mat.name}", flush=True)
            continue

        target_node = None
        for n in mat.node_tree.nodes:
            if n.name == image_node_name or n.label == image_node_name:
                target_node = n
                break
                
        if not target_node:
            print(f"[MAT_IMG][WARN] Image node '{image_node_name}' not found in material '{mat.name}'", flush=True)
            continue

        if target_node.type != "TEX_IMAGE":
            print(f"[MAT_IMG][WARN] Node '{image_node_name}' in material '{mat.name}' is not an Image Texture!", flush=True)
            continue

        target_node.image = img
        if hasattr(target_node, "extension"):
            target_node.extension = "CLIP"
        applied += 1

    print(f"[MAT_IMG] material={material_name} hits={applied} node={image_node_name} image={os.path.basename(image_path)}", flush=True)

def set_material_image(material_name: str, image_node_name: str, image_path: str, debug: bool = False) -> None:
    """
    Compatibility wrapper used by cmd_action.py.
    """
    set_image_node(material_name, image_node_name, image_path)
    if debug:
        print(f"[MAT_IMG][DBG] set_material_image ok: {material_name}.{image_node_name} -> {image_path}", flush=True)
