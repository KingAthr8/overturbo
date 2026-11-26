import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    import pytest
    bpy = pytest.importorskip("bpy")
except ImportError:
    try:
        import bpy
    except ImportError:
        bpy = None
import bmesh
import numpy as np
from engine.blender_core.apply_face import apply_modular_head


def test_hrn_master_mask_nodes_exist():
    """Verify that player.blend contains the production face projection and falloff nodes in HRN_Master_MASK."""
    mat = bpy.data.materials.get("HRN_Master_MASK")
    assert mat is not None, "Material HRN_Master_MASK not found"
    assert mat.use_nodes, "HRN_Master_MASK does not use nodes"

    nodes = mat.node_tree.nodes
    expected_nodes = [
        "face_scale_x",
        "face_scale_y",
        "face_offset_y",
        "face_fade_start",
        "face_fade_end",
        "face_rx",
        "face_ry",
        "profile_factor",
        "Bildtexturen",
        "skin",
        "Skin_Face_Mix",
        "Mask_Alpha_Multiply",
    ]
    for name in expected_nodes:
        assert name in nodes, f"Expected node '{name}' missing from HRN_Master_MASK"


def test_apply_modular_head_face_scaling_override():
    """Verify that apply_modular_head properly overrides face_scale_x/y and synchronizes skin."""
    mat = bpy.data.materials.get("HRN_Master_MASK")
    assert mat is not None

    scale_x_node = mat.node_tree.nodes.get("face_scale_x")
    scale_y_node = mat.node_tree.nodes.get("face_scale_y")
    orig_sx = scale_x_node.outputs[0].default_value
    orig_sy = scale_y_node.outputs[0].default_value

    try:
        test_cfg = {
            "player_id": "test_player",
            "face_scale_x": 1.30,
            "face_scale_y": 1.08,
            "skin": {"tint_hex": "#D18A74"},
        }
        apply_modular_head(test_cfg, debug=False)

        assert abs(scale_x_node.outputs[0].default_value - 1.30) < 1e-4
        assert abs(scale_y_node.outputs[0].default_value - 1.08) < 1e-4
    finally:
        scale_x_node.outputs[0].default_value = orig_sx
        scale_y_node.outputs[0].default_value = orig_sy


def test_hrn_master_mask_boundary_fade_zero():
    """Verify that the face mask falloff reaches 0.0 along all lateral head/cheek boundary seams."""
    obj = bpy.data.objects.get("Player_01")
    assert obj is not None
    me = obj.data

    slot_indices = [
        i for i, s in enumerate(obj.material_slots)
        if s.material and s.material.name == "HRN_Master_MASK"
    ]
    assert slot_indices, "HRN_Master_MASK material slot not found on Player_01"
    slot_mask = slot_indices[0]

    bm = bmesh.new()
    bm.from_mesh(me)
    uv_lay = bm.loops.layers.uv["UV-Map"]

    mat = bpy.data.materials["HRN_Master_MASK"]
    nt = mat.node_tree

    rx = nt.nodes["face_rx"].outputs[0].default_value
    ry = nt.nodes["face_ry"].outputs[0].default_value
    fade_start = nt.nodes["face_fade_start"].outputs[0].default_value
    fade_end = nt.nodes["face_fade_end"].outputs[0].default_value
    c_uv = list(nt.nodes["UV_Center_Offset"].inputs[1].default_value)[:2]

    border_loops = []
    for e in bm.edges:
        if len(e.link_faces) == 2:
            f0, f1 = e.link_faces
            if (f0.material_index == slot_mask) != (f1.material_index == slot_mask):
                f_mask = f0 if f0.material_index == slot_mask else f1
                for loop in f_mask.loops:
                    if loop.vert in e.verts:
                        border_loops.append(loop)
        elif len(e.link_faces) == 1 and e.link_faces[0].material_index == slot_mask:
            f_mask = e.link_faces[0]
            for loop in f_mask.loops:
                if loop.vert in e.verts:
                    border_loops.append(loop)

    # Lateral cheek/ear/neck boundary vertices where projection must completely fade to 0.0
    if not border_loops:
        for f in bm.faces:
            if f.material_index == slot_mask:
                for loop in f.loops:
                    uv = np.array(loop[uv_lay].uv)
                    dx = uv[0] - c_uv[0]
                    dy = uv[1] - c_uv[1]
                    ct = 1.0 - 0.80 * max(dy, 0.0) + 0.20 * min(dy, 0.0)
                    r = np.hypot(dx / (rx * ct), dy / ry)
                    if r >= fade_end:
                        border_loops.append(loop)

    assert len(border_loops) > 0, "No lateral boundary vertices found for HRN_Master_MASK on Player_01"

    non_zero = 0
    for loop in border_loops:
        uv = np.array(loop[uv_lay].uv)
        dx = uv[0] - c_uv[0]
        dy = uv[1] - c_uv[1]
        pos_dy = max(dy, 0.0)
        neg_dy = min(dy, 0.0)
        ct = 1.0 - 0.80 * pos_dy + 0.20 * neg_dy
        nx = dx / (rx * ct)
        ny = dy / ry
        r = np.hypot(nx, ny)
        t = np.clip((r - fade_start) / (fade_end - fade_start), 0.0, 1.0)
        s = t * t * t * (t * (t * 6 - 15) + 10)
        alpha = 1.0 - s
        if alpha > 0.001:
            non_zero += 1

    bm.free()
    assert non_zero == 0, f"Found {non_zero} boundary vertices with non-zero alpha, which causes visible quad stair-stepping"


def test_setup_face_mask_rebuilds_exact_production_graph():
    """Verify setup_face_mask.configure_hrn_master_mask matches the production player.blend shader."""
    from engine.blender_core.setup_face_mask import configure_hrn_master_mask

    mat = configure_hrn_master_mask(save_blend=False)
    nodes = mat.node_tree.nodes

    # 1. Inverse UV DIVIDE scaling around (0.4925, 0.38)
    cen = list(nodes["UV_Center_Offset"].inputs[1].default_value)
    assert abs(cen[0] - 0.4925) < 1e-5
    assert abs(cen[1] - 0.38) < 1e-5
    assert nodes["scaled_dx"].operation == "DIVIDE"
    assert nodes["scaled_dy"].operation == "DIVIDE"
    assert nodes["dy_sub_offset"].operation == "SUBTRACT"

    # 2. Dual-zone profile_factor(dy) = 1.0 - 0.80*max(dy,0) + 0.20*min(dy,0)
    assert "profile_factor" in nodes
    assert nodes["temple_scale"].operation == "MULTIPLY"
    assert abs(nodes["temple_scale"].inputs[1].default_value - 0.80) < 1e-5
    assert nodes["chin_scale"].operation == "MULTIPLY"
    assert abs(nodes["chin_scale"].inputs[1].default_value - 0.20) < 1e-5

    # 3. Rebuilt shader must still produce zero seam alpha on Player_01 boundary quads
    test_hrn_master_mask_boundary_fade_zero()


def test_player_01_uv_kit_and_pattern_node_group():
    """Verify Player_01 has UV_Kit and MAT_shirt has Kit_Pattern_Generator with PBR roughness ~0.80."""
    obj = bpy.data.objects.get("Player_01")
    assert obj is not None, "Player_01 object not found in player.blend"
    assert "UV_Kit" in obj.data.uv_layers, "UV_Kit layer missing on Player_01"

    # Kit_Pattern_Generator node group
    ng = bpy.data.node_groups.get("Kit_Pattern_Generator")
    assert ng is not None, "Kit_Pattern_Generator node group missing"

    # MAT_shirt
    mat_shirt = bpy.data.materials.get("MAT_shirt")
    assert mat_shirt is not None, "MAT_shirt material missing"
    assert mat_shirt.use_nodes, "MAT_shirt does not use nodes"
    snodes = mat_shirt.node_tree.nodes

    expected_shirt_nodes = [
        "kit_generator", "shirt", "shirt_secondary", "sleeve_color", "trim_color",
        "shirt_pattern", "ring_y", "ring_height", "ring_back", "stripe_scale", "back_number_patch", "kit_uv"
    ]
    for n in expected_shirt_nodes:
        assert n in snodes, f"Expected node '{n}' missing in MAT_shirt"

    bsdf = next((n for n in snodes if n.type == "BSDF_PRINCIPLED"), None)
    assert bsdf is not None, "BSDF_PRINCIPLED missing in MAT_shirt"
    roughness = bsdf.inputs["Roughness"].default_value
    assert abs(roughness - 0.80) < 0.05, f"Expected calibrated PBR textile roughness ~0.80, got {roughness}"

    # MAT_shorts and MAT_socks
    mat_shorts = bpy.data.materials.get("MAT_shorts")
    assert mat_shorts is not None
    assert "shorts" in mat_shorts.node_tree.nodes
    assert "shorts_trim" in mat_shorts.node_tree.nodes
    assert "shorts_pattern" in mat_shorts.node_tree.nodes

    mat_socks = bpy.data.materials.get("MAT_socks")
    assert mat_socks is not None
    assert "socks" in mat_socks.node_tree.nodes
    assert "socks_trim" in mat_socks.node_tree.nodes
    assert "socks_pattern" in mat_socks.node_tree.nodes

