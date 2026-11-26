# engine/core/apply_material_rgb.py
from __future__ import annotations

from typing import Tuple, Union, Optional
try:
    import bpy  # type: ignore
except ImportError:
    bpy = None

RGBA = Tuple[float, float, float, float]


def set_rgb_node(material_name: str, rgb_node_name: str, rgba: RGBA) -> None:
    """
    Robust: applies to material_name AND all variants like material_name.001, .002, ...
    because Blender often duplicates materials on append/override.
    """
    candidates = []
    for m in bpy.data.materials:
        if m.name == material_name or m.name.startswith(material_name + "."):
            candidates.append(m)

    if not candidates:
        print(f"[MAT_RGB][WARN] Material not found: {material_name}. Skipping.", flush=True)
        return

    applied = 0
    for mat in candidates:
        if not mat.use_nodes or not mat.node_tree:
            print(f"[MAT_RGB][WARN] Material has no node tree: {mat.name}", flush=True)
            continue

        target_node = None
        for n in mat.node_tree.nodes:
            if n.name == rgb_node_name or n.label == rgb_node_name:
                target_node = n
                break
                
        if not target_node:
            print(f"[MAT_RGB][WARN] RGB node '{rgb_node_name}' not found in material '{mat.name}'", flush=True)
            continue

        target_node.outputs[0].default_value = rgba
        applied += 1

    print(f"[MAT_RGB] material={material_name} hits={applied} node={rgb_node_name} rgba={rgba}", flush=True)


def set_material_rgb(material_name: str, rgb_node_name: str, rgba: RGBA, debug: bool = False) -> None:
    """
    Compatibility wrapper used by cmd_render.py.
    """
    set_rgb_node(material_name, rgb_node_name, rgba)
    if debug:
        print(f"[MAT_RGB][DBG] set_material_rgb ok: {material_name}.{rgb_node_name}", flush=True)


def set_value_node(material_name: str, value_node_name: str, value: float, debug: bool = False) -> None:
    """
    Applies a float value to a ShaderNodeValue in material_name and any duplicates (.001, etc.).
    """
    if bpy is None:
        return
    candidates = []
    for m in bpy.data.materials:
        if m.name == material_name or m.name.startswith(material_name + "."):
            candidates.append(m)

    if not candidates:
        if debug:
            print(f"[MAT_VAL][WARN] Material not found: {material_name}", flush=True)
        return

    applied = 0
    for mat in candidates:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for n in mat.node_tree.nodes:
            if n.name == value_node_name or n.label == value_node_name:
                if hasattr(n, "outputs") and len(n.outputs) > 0:
                    n.outputs[0].default_value = float(value)
                    applied += 1
                break

    if debug:
        print(f"[MAT_VAL] material={material_name} hits={applied} node={value_node_name} val={value}", flush=True)

