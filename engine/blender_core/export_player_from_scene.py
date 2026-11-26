# engine/tools/export_player_from_scene.py
from __future__ import annotations
import sys
import argparse
import json
import os
from pathlib import Path

import bpy  # type: ignore


def rgba01_to_hex(rgb):
    r = int(max(0, min(1, float(rgb[0]))) * 255 + 0.5)
    g = int(max(0, min(1, float(rgb[1]))) * 255 + 0.5)
    b = int(max(0, min(1, float(rgb[2]))) * 255 + 0.5)
    return f"#{r:02x}{g:02x}{b:02x}"


def read_json(p: str):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(p: str, data):
    Path(os.path.dirname(p)).mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def rel_to_assets(path_abs: str, assets_root: str) -> str:
    if not path_abs:
        return ""
    p = Path(path_abs)
    if p.exists():
        try:
            rel = p.resolve().as_posix().replace(Path(assets_root).resolve().as_posix() + "/", "")
            return rel
        except Exception:
            pass
    # fallback: normalize slashes, best-effort
    return str(path_abs).replace("\\", "/")


def get_material(name: str):
    m = bpy.data.materials.get(name)
    if not m or not m.use_nodes or not m.node_tree:
        raise RuntimeError(f"Material not found or has no nodes: {name}")
    return m


def get_node_rgb_hex(mat_name: str, node_name: str) -> str:
    mat = get_material(mat_name)
    node = mat.node_tree.nodes.get(node_name)
    if not node:
        raise RuntimeError(f"Node '{node_name}' not found in material '{mat_name}'")
    # ShaderNodeRGB: output[0].default_value is RGBA
    rgba = node.outputs[0].default_value
    return rgba01_to_hex(rgba)


def get_image_path(mat_name: str, image_node_name: str) -> str:
    mat = get_material(mat_name)
    node = mat.node_tree.nodes.get(image_node_name)
    if not node or getattr(node, "image", None) is None:
        return ""
    img = node.image
    # img.filepath may be relative to blend, try resolved path
    try:
        return bpy.path.abspath(img.filepath)
    except Exception:
        return img.filepath


def get_factor_value(mat_name: str, mix_node_name: str, input_name: str) -> float:
    mat = get_material(mat_name)
    node = mat.node_tree.nodes.get(mix_node_name)
    if not node:
        raise RuntimeError(f"Mix node '{mix_node_name}' not found in '{mat_name}'")
    sock = node.inputs.get(input_name)
    if not sock:
        # sometimes input is "Fac" depending on node type; best-effort fallback
        sock = node.inputs.get("Fac")
    if not sock:
        raise RuntimeError(f"Factor input '{input_name}' not found in '{mat_name}.{mix_node_name}'")
    return float(sock.default_value)


def detect_hair_style(collection_name: str) -> str:
    col = bpy.data.collections.get(collection_name)
    if not col:
        return ""
    # pick first visible mesh object in that collection
    for obj in col.objects:
        if obj.type != "MESH":
            continue
        if obj.hide_viewport:
            continue
        if not obj.visible_get():
            continue
        return obj.name
    return ""

def parse_args():
    argv = []
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]

    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--player_id", required=True)
    ap.add_argument("--player_ident", required=True)
    ap.add_argument("--club_id", default="")
    ap.add_argument("--debug", action="store_true")

    return ap.parse_args(argv)

def main():
    a = parse_args()
    paths_cfg = read_json(a.paths)
    scene_cfg = read_json(a.scene)
    tpl = read_json(a.template)

    assets_root = paths_cfg.get("assets_root") or ""
    mats = (scene_cfg.get("materials") or {})

    def mat_rgb_node(mat_key: str) -> str:
        cfg = mats.get(mat_key) or {}
        return (cfg.get("rgb_node") or "").strip()

    # basic slots
    tpl["player_id"] = a.player_id
    tpl["player_ident"] = a.player_ident
    tpl["club_id"] = a.club_id or ""

    # colors
    tpl["skin"]["tint_hex"]  = get_node_rgb_hex("MAT_skin",  mat_rgb_node("MAT_skin"))
    tpl["shoes"]["tint_hex"] = get_node_rgb_hex("MAT_shoes", mat_rgb_node("MAT_shoes"))
    tpl["hair"]["tint_hex"]  = get_node_rgb_hex("MAT_hair",  mat_rgb_node("MAT_hair"))
    tpl["iris"]["tint_hex"]  = get_node_rgb_hex("MAT_iris",  mat_rgb_node("MAT_iris"))

    # hair style from collection
    hair_col_name = ((scene_cfg.get("collections") or {}).get("hair") or "hair").strip()
    tpl["hair"]["style"] = detect_hair_style(hair_col_name)

    # face block (MAT_face)
    face_cfg = mats.get("MAT_face") or {}
    face_image_node = (face_cfg.get("image_node") or "").strip()
    face_tint_rgb_node = (face_cfg.get("tint_rgb_node") or "").strip()
    face_tint_mix_node = (face_cfg.get("tint_mix_node") or "").strip()
    face_factor_input = (face_cfg.get("tint_factor_input") or "Factor").strip()

    face_img_abs = get_image_path("MAT_face", face_image_node)
    tpl["face"]["png"] = rel_to_assets(face_img_abs, assets_root)
    tpl["face"]["tint_hex"] = get_node_rgb_hex("MAT_face", face_tint_rgb_node) if face_tint_rgb_node else ""
    tpl["face"]["tint_factor"] = get_factor_value("MAT_face", face_tint_mix_node, face_factor_input) if face_tint_mix_node else 0.0

    # face_to_skin (MAT_face_to_skin)
    ft_cfg = mats.get("MAT_face_to_skin") or {}
    ft_image_node = (ft_cfg.get("image_node") or "").strip()
    ft_tint_rgb_node = (ft_cfg.get("tint_rgb_node") or "").strip()
    ft_tint_mix_node = (ft_cfg.get("tint_mix_node") or "").strip()
    ft_factor_input = (ft_cfg.get("tint_factor_input") or "Factor").strip()

    ft_img_abs = get_image_path("MAT_face_to_skin", ft_image_node)
    tpl["face_to_skin"]["png"] = rel_to_assets(ft_img_abs, assets_root)
    tpl["face_to_skin"]["tint_hex"] = get_node_rgb_hex("MAT_face_to_skin", ft_tint_rgb_node) if ft_tint_rgb_node else ""
    tpl["face_to_skin"]["tint_factor"] = get_factor_value("MAT_face_to_skin", ft_tint_mix_node, ft_factor_input) if ft_tint_mix_node else 0.0

    write_json(a.out, tpl)

    print("=== EXPORT_PLAYER DONE ===", flush=True)
    print("OUT:", a.out, flush=True)
    if a.debug:
        print(json.dumps(tpl, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()