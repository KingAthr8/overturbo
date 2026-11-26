#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Synchronized builder for the production `HRN_Master_MASK` face shader in `blender/player.blend`.

Implements:
1. UV Center Offset at `(0.4925, 0.38, 0.0)`
2. Inverse UV Projection (`DIVIDE` by `face_scale_x` / `face_scale_y` after `dy - face_offset_y`)
   so values > 1.0 enlarge the projected face texture cleanly around the center.
3. Dual-Zone Profile Taper:
   `profile_factor(dy) = 1.0 - 0.80 * max(dy, 0.0) + 0.20 * min(dy, 0.0)`
   combining upper temple taper (`0.80`) and lower chin taper (`0.20`) so boundary quads
   between Slot 10 (`HRN_Master_MASK`) and Slot 8 (`MAT_skin_head`) fade to 0.0 alpha without
   visible stair-stepping.
4. Elliptical Smoothstep Falloff (`[face_fade_start=0.70, face_fade_end=1.185]`) multiplied
   with `Bildtexturen.Alpha` into `Skin_Face_Mix`.
"""

try:
    import bpy
except ImportError:
    bpy = None

FACE_CENTER_U = 0.4925
FACE_CENTER_V = 0.38

DEFAULT_FACE_SCALE_X = 1.0
DEFAULT_FACE_SCALE_Y = 0.94
DEFAULT_FACE_OFFSET_Y = 0.0

DEFAULT_FACE_FADE_START = 0.7
DEFAULT_FACE_FADE_END = 1.185
DEFAULT_FACE_RX = 0.16
DEFAULT_FACE_RY = 0.3

TEMPLE_TAPER_COEFF = 0.8
CHIN_TAPER_COEFF = 0.2

DEFAULT_SKIN_RGBA = (0.6514, 0.2874, 0.2195, 1.0)


def configure_hrn_master_mask(mat=None, save_blend: bool = False):
    """Configure or rebuild the production `HRN_Master_MASK` shader node tree."""
    if bpy is None:
        raise RuntimeError("bpy is required to configure HRN_Master_MASK")

    if mat is None:
        mat = bpy.data.materials.get("HRN_Master_MASK")
    if not mat:
        raise RuntimeError("HRN_Master_MASK not found")

    mat.use_nodes = True
    nt = mat.node_tree
    N = nt.nodes
    L = nt.links

    # Preserve core texture, skin, BSDF, output, and UV input nodes
    nodes_to_keep = {
        "Principled BSDF",
        "Material-Ausgabe",
        "Bildtexturen",
        "skin",
        "UV_Coord",
        "UV_Center_Offset",
        "UV_Offset_XY",
    }
    for n in list(N):
        if n.name not in nodes_to_keep:
            N.remove(n)

    tex = N["Bildtexturen"]
    uvc = N["UV_Coord"]
    cen = N["UV_Center_Offset"]
    sep = N["UV_Offset_XY"]
    skin_node = N["skin"]
    bsdf = N["Principled BSDF"]
    out_node = N["Material-Ausgabe"]

    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.58
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.45

    # UV Center Offset: UV - (0.4925, 0.38, 0.0)
    cen.operation = "SUBTRACT"
    cen.label = "UV - Face Center"
    cen.inputs[1].default_value = (FACE_CENTER_U, FACE_CENTER_V, 0.0)
    L.new(uvc.outputs["UV"], cen.inputs[0])
    L.new(cen.outputs[0], sep.inputs[0])

    x0, y0 = -200, 200

    def make_val(name: str, default_val: float, loc: tuple[int, int]):
        n = N.new("ShaderNodeValue")
        n.name = name
        n.label = name
        n.outputs[0].default_value = default_val
        n.location = (x0 + loc[0], y0 + loc[1])
        return n

    def make_math(
        op: str,
        name: str,
        a,
        b=None,
        loc: tuple[int, int] = (0, 0),
        c=None,
        label: str | None = None,
    ):
        n = N.new("ShaderNodeMath")
        n.name = name
        n.label = label if label is not None else name
        n.operation = op
        n.location = (x0 + loc[0], y0 + loc[1])
        for idx, s in enumerate((a, b, c)):
            if s is None:
                continue
            if isinstance(s, (int, float)):
                n.inputs[idx].default_value = s
            else:
                L.new(s, n.inputs[idx])
        return n.outputs[0]

    # --- 1. PROJECTION SCALE PARAMETERS (Inverse UV DIVIDE) ---
    v_scale_x = make_val("face_scale_x", DEFAULT_FACE_SCALE_X, (-300, 300))
    v_scale_y = make_val("face_scale_y", DEFAULT_FACE_SCALE_Y, (-300, 200))
    v_offset_y = make_val("face_offset_y", DEFAULT_FACE_OFFSET_Y, (-300, 100))

    dx = sep.outputs["X"]
    dy = sep.outputs["Y"]

    scaled_dx = make_math("DIVIDE", "scaled_dx", dx, v_scale_x.outputs[0], (0, 300))
    dy_sub_offset = make_math(
        "SUBTRACT",
        "dy_sub_offset",
        dy,
        v_offset_y.outputs[0],
        (-100, 180),
        label="dy - offset_y",
    )
    scaled_dy = make_math("DIVIDE", "scaled_dy", dy_sub_offset, v_scale_y.outputs[0], (80, 180))

    u_tex = make_math("ADD", "u_tex", scaled_dx, FACE_CENTER_U, (250, 300))
    v_tex = make_math("ADD", "v_tex", scaled_dy, FACE_CENTER_V, (250, 180))

    cmb_tex = N.new("ShaderNodeCombineXYZ")
    cmb_tex.name = "tex_coords"
    cmb_tex.label = "Texture Coords"
    cmb_tex.location = (x0 + 480, y0 + 240)
    L.new(u_tex, cmb_tex.inputs["X"])
    L.new(v_tex, cmb_tex.inputs["Y"])
    L.new(cmb_tex.outputs[0], tex.inputs["Vector"])

    # --- 2. MASK FALLOFF & DUAL-ZONE PROFILE TAPER ---
    v_fade_start = make_val("face_fade_start", DEFAULT_FACE_FADE_START, (-300, -100))
    v_fade_end = make_val("face_fade_end", DEFAULT_FACE_FADE_END, (-300, -200))
    v_base_rx = make_val("face_rx", DEFAULT_FACE_RX, (-300, -300))
    v_base_ry = make_val("face_ry", DEFAULT_FACE_RY, (-300, -400))

    # profile_factor(dy) = (1.0 - 0.80 * max(dy, 0.0)) + 0.20 * min(dy, 0.0)
    pos_dy = make_math("MAXIMUM", "pos_dy", dy, 0.0, (0, -140), label="pos_dy (dy > 0)")
    temple_scale = make_math(
        "MULTIPLY",
        "temple_scale",
        pos_dy,
        TEMPLE_TAPER_COEFF,
        (180, -140),
        label="temple_scale (0.80)",
    )
    neg_dy = make_math("MINIMUM", "neg_dy", dy, 0.0, (0, -280))
    chin_scale = make_math(
        "MULTIPLY",
        "chin_scale",
        neg_dy,
        CHIN_TAPER_COEFF,
        (180, -280),
        label="chin_scale (0.20)",
    )
    taper_sub = make_math("SUBTRACT", "taper_sub", 1.0, temple_scale, (360, -140), label="1.0 - temple")
    profile_factor = make_math("ADD", "profile_factor", taper_sub, chin_scale, (500, -200))
    rx = make_math("MULTIPLY", "rx_effective", v_base_rx.outputs[0], profile_factor, (660, -200))

    # Normalized radius: r = sqrt((dx / rx_effective)^2 + (dy / face_ry)^2)
    nx = make_math("DIVIDE", "nx", dx, rx, (840, -100))
    ny = make_math("DIVIDE", "ny", dy, v_base_ry.outputs[0], (840, -250))

    cmb_norm = N.new("ShaderNodeCombineXYZ")
    cmb_norm.name = "norm_vec"
    cmb_norm.label = "Norm Vec"
    cmb_norm.location = (x0 + 1020, y0 - 150)
    L.new(nx, cmb_norm.inputs["X"])
    L.new(ny, cmb_norm.inputs["Y"])

    len_node = N.new("ShaderNodeVectorMath")
    len_node.name = "norm_radius"
    len_node.label = "Radius (r)"
    len_node.operation = "LENGTH"
    len_node.location = (x0 + 1200, y0 - 150)
    L.new(cmb_norm.outputs[0], len_node.inputs[0])

    # Smoothstep falloff: from fade_start (1.0) to fade_end (0.0)
    mr = N.new("ShaderNodeMapRange")
    mr.name = "mask_falloff"
    mr.label = "Mask Falloff"
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    mr.location = (x0 + 1420, y0 - 150)
    L.new(len_node.outputs["Value"], mr.inputs["Value"])
    L.new(v_fade_start.outputs[0], mr.inputs["From Min"])
    L.new(v_fade_end.outputs[0], mr.inputs["From Max"])
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0

    # Multiply with PNG alpha
    mul = N.new("ShaderNodeMath")
    mul.name = "Mask_Alpha_Multiply"
    mul.label = "Mask * PNG Alpha"
    mul.operation = "MULTIPLY"
    mul.location = (x0 + 1660, y0 - 50)
    L.new(mr.outputs["Result"], mul.inputs[0])
    L.new(tex.outputs["Alpha"], mul.inputs[1])

    # Mix Skin and Face
    mix = N.new("ShaderNodeMix")
    mix.name = "Skin_Face_Mix"
    mix.label = "Blend Skin -> Face"
    mix.data_type = "RGBA"
    mix.blend_type = "MIX"
    mix.location = (x0 + 1900, y0 + 100)
    L.new(mul.outputs["Value"], mix.inputs["Factor"])
    L.new(skin_node.outputs["Color"], mix.inputs[6])  # A = skin
    L.new(tex.outputs["Color"], mix.inputs[7])        # B = face
    L.new(mix.outputs[2], bsdf.inputs["Base Color"])
    L.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Sync default skin across materials to avoid uninitialized seams
    skin_node.outputs[0].default_value = DEFAULT_SKIN_RGBA
    for mat_name in ["MAT_skin_head", "MAT_skin", "MAT_hair"]:
        m = bpy.data.materials.get(mat_name)
        if m and m.node_tree:
            for sn in m.node_tree.nodes:
                if sn.type == "RGB" and (sn.name == "skin" or sn.label == "skin"):
                    sn.outputs[0].default_value = DEFAULT_SKIN_RGBA

    if save_blend:
        bpy.ops.wm.save_mainfile()
        print(f"Saved {bpy.data.filepath} successfully with updated HRN_Master_MASK!")

    return mat


if __name__ == "__main__":
    print("Configuring HRN_Master_MASK in:", bpy.data.filepath if bpy else "<no-bpy>")
    configure_hrn_master_mask(save_blend=True)
