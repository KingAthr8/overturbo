# -*- coding: utf-8 -*-
"""
OverTurbo Kit System Upgrade Script for Player_01 in blender/player.blend
========================================================================
1. Erstellt/aktualisiert die verformungsfreie UV-Map `UV_Kit` auf `Player_01`:
   - MAT_shirt:
     * Zone 0: Torso Front (U=[0,1], V=[0,1], vertikal & horizontal gerade)
     * Zone 1: Torso Back (U=[1,2], V=[0,1])
     * Zone 2: Left Sleeve (U=[2,3], V=[0,1])
     * Zone 3: Right Sleeve (U=[3,4], V=[0,1])
     * Zone 4: Collar / Kragen (U=[4,5], V=[0,1])
     * Zone 5: Cuffs / Ärmelbündchen (U=[5,6], V=[0,1])
   - MAT_shorts:
     * Zone 0: Shorts Body (U=[0,1], V=[0,1])
     * Zone 1: Side Stripe (U=[1,2], V=[0,1])
     * Zone 2: Hem Trim (U=[2,3], V=[0,1])
   - MAT_socks:
     * Zone 0: Socks Body (U=[0,1], V=[0,1])
     * Zone 1: Top Cuff / Rings (U=[1,2], V=[0,1])

2. Baut den parametrischen Node-Graph `Kit_Pattern_Generator` und bindet ihn
   in `MAT_shirt`, `MAT_shorts` und `MAT_socks` ein.

3. Speichert die aktualisierte `blender/player.blend` Datei ab.
"""

import sys
import bpy
import bmesh
from pathlib import Path

def setup_kit_uv_map(obj):
    mesh = obj.data
    
    # 1. Sicherstellen, dass UV_Kit existiert
    uv_layer = mesh.uv_layers.get("UV_Kit")
    if not uv_layer:
        uv_layer = mesh.uv_layers.new(name="UV_Kit")
    
    uv_data = uv_layer.data
    
    # Slot indices ermitteln
    mat_slots = {}
    for i, s in enumerate(obj.material_slots):
        if s.material:
            mat_slots[s.material.name] = i
            
    shirt_idx = mat_slots.get("MAT_shirt")
    shorts_idx = mat_slots.get("MAT_shorts")
    socks_idx = mat_slots.get("MAT_socks")
    
    print(f"[UV_KIT] Richte UV-Koordinaten fuer Slots ein: shirt={shirt_idx}, shorts={shorts_idx}, socks={socks_idx}")
    
    for poly in mesh.polygons:
        midx = poly.material_index
        pts = [mesh.vertices[v].co for v in poly.vertices]
        cx = sum(p.x for p in pts) / len(pts)
        cy = sum(p.y for p in pts) / len(pts)
        cz = sum(p.z for p in pts) / len(pts)
        
        if midx == shirt_idx:
            # Klassifiziere Zone
            if cy > 161.0 and abs(cx) < 14.0:
                zone = 4.0 # Collar
                for l_idx in poly.loop_indices:
                    v_co = mesh.vertices[mesh.loops[l_idx].vertex_index].co
                    u_norm = max(0.0, min(1.0, (v_co.x + 14.0) / 28.0))
                    v_norm = max(0.0, min(1.0, (v_co.y - 161.0) / 9.0))
                    uv_data[l_idx].uv = (zone + u_norm, v_norm)
            elif cx < -38.5:
                zone = 5.0 # Left Cuff
                for l_idx in poly.loop_indices:
                    uv_data[l_idx].uv = (zone + 0.25, 0.5)
            elif cx > 38.5:
                zone = 5.0 # Right Cuff
                for l_idx in poly.loop_indices:
                    uv_data[l_idx].uv = (zone + 0.75, 0.5)
            elif cx < -21.0:
                zone = 2.0 # Left Sleeve
                for l_idx in poly.loop_indices:
                    v_co = mesh.vertices[mesh.loops[l_idx].vertex_index].co
                    u_norm = max(0.0, min(1.0, (-v_co.x - 21.0) / 18.0))
                    v_norm = max(0.0, min(1.0, (v_co.y - 100.0) / 60.0))
                    uv_data[l_idx].uv = (zone + u_norm, v_norm)
            elif cx > 21.0:
                zone = 3.0 # Right Sleeve
                for l_idx in poly.loop_indices:
                    v_co = mesh.vertices[mesh.loops[l_idx].vertex_index].co
                    u_norm = max(0.0, min(1.0, (v_co.x - 21.0) / 18.0))
                    v_norm = max(0.0, min(1.0, (v_co.y - 100.0) / 60.0))
                    uv_data[l_idx].uv = (zone + u_norm, v_norm)
            elif cz >= -0.5:
                zone = 0.0 # Torso Front
                for l_idx in poly.loop_indices:
                    v_co = mesh.vertices[mesh.loops[l_idx].vertex_index].co
                    u_norm = max(0.0, min(1.0, (v_co.x + 21.0) / 42.0))
                    v_norm = max(0.0, min(1.0, (v_co.y - 100.0) / 61.0))
                    uv_data[l_idx].uv = (zone + u_norm, v_norm)
            else:
                zone = 1.0 # Torso Back
                for l_idx in poly.loop_indices:
                    v_co = mesh.vertices[mesh.loops[l_idx].vertex_index].co
                    u_norm = max(0.0, min(1.0, (v_co.x + 21.0) / 42.0))
                    v_norm = max(0.0, min(1.0, (v_co.y - 100.0) / 61.0))
                    uv_data[l_idx].uv = (zone + u_norm, v_norm)
                    
        elif midx == shorts_idx:
            # Shorts: Y=[62, 100], X=[-25, 25]
            if abs(cx) > 17.5:
                zone = 1.0 # Side Stripe
            elif cy < 65.5:
                zone = 2.0 # Hem Trim
            else:
                zone = 0.0 # Body
            for l_idx in poly.loop_indices:
                v_co = mesh.vertices[mesh.loops[l_idx].vertex_index].co
                u_norm = max(0.0, min(1.0, (v_co.x + 25.0) / 50.0))
                v_norm = max(0.0, min(1.0, (v_co.y - 62.0) / 38.0))
                uv_data[l_idx].uv = (zone + u_norm, v_norm)
                
        elif midx == socks_idx:
            # Socks: Y=[13.3, 51.6]
            if cy > 46.0:
                zone = 1.0 # Top Cuff / Ring
            else:
                zone = 0.0 # Main Socks
            for l_idx in poly.loop_indices:
                v_co = mesh.vertices[mesh.loops[l_idx].vertex_index].co
                u_norm = max(0.0, min(1.0, (v_co.x + 23.0) / 46.0))
                v_norm = max(0.0, min(1.0, (v_co.y - 13.0) / 38.0))
                uv_data[l_idx].uv = (zone + u_norm, v_norm)

    print("[UV_KIT] UV_Kit erfolgreich initialisiert und belegt!")


def create_kit_pattern_node_group():
    ng_name = "Kit_Pattern_Generator"
    if ng_name in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[ng_name])
        
    ng = bpy.data.node_groups.new(ng_name, "ShaderNodeTree")
    
    # Interface
    ng.interface.new_socket(name="Vector", in_out="INPUT", socket_type="NodeSocketVector")
    ng.interface.new_socket(name="Color_Primary", in_out="INPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Color_Secondary", in_out="INPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Color_Sleeve", in_out="INPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Color_Trim", in_out="INPUT", socket_type="NodeSocketColor")
    ng.interface.new_socket(name="Pattern_ID", in_out="INPUT", socket_type="NodeSocketFloat")
    
    sock_ry = ng.interface.new_socket(name="Ring_Y", in_out="INPUT", socket_type="NodeSocketFloat")
    sock_ry.default_value = 0.62
    sock_rh = ng.interface.new_socket(name="Ring_Height", in_out="INPUT", socket_type="NodeSocketFloat")
    sock_rh.default_value = 0.16
    sock_rb = ng.interface.new_socket(name="Ring_Back", in_out="INPUT", socket_type="NodeSocketFloat")
    sock_rb.default_value = 0.0
    sock_sc = ng.interface.new_socket(name="Stripe_Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    sock_sc.default_value = 6.0
    sock_bp = ng.interface.new_socket(name="Back_Patch", in_out="INPUT", socket_type="NodeSocketFloat")
    sock_bp.default_value = 1.0
    
    ng.interface.new_socket(name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    
    nodes = ng.nodes
    links = ng.links
    
    inp = nodes.new("NodeGroupInput")
    inp.location = (-1200, 0)
    
    out = nodes.new("NodeGroupOutput")
    out.location = (1600, 0)
    
    # Separate XYZ
    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-950, 400)
    links.new(inp.outputs["Vector"], sep.inputs["Vector"])
    
    # u_zone = floor(U)
    m_zone = nodes.new("ShaderNodeMath")
    m_zone.operation = "FLOOR"
    m_zone.location = (-750, 500)
    links.new(sep.outputs["X"], m_zone.inputs[0])
    
    # u_local = fract(U)
    m_ulocal = nodes.new("ShaderNodeMath")
    m_ulocal.operation = "FRACT"
    m_ulocal.location = (-750, 350)
    links.new(sep.outputs["X"], m_ulocal.inputs[0])
    
    # v_local = clamp(Y, 0, 1)
    v_local = sep.outputs["Y"]
    
    # --- PATTERN 1: CHEST RING ---
    # abs(v_local - Ring_Y)
    sub_ry = nodes.new("ShaderNodeMath")
    sub_ry.operation = "SUBTRACT"
    sub_ry.location = (-550, 600)
    links.new(v_local, sub_ry.inputs[0])
    links.new(inp.outputs["Ring_Y"], sub_ry.inputs[1])
    
    abs_ry = nodes.new("ShaderNodeMath")
    abs_ry.operation = "ABSOLUTE"
    abs_ry.location = (-400, 600)
    links.new(sub_ry.outputs[0], abs_ry.inputs[0])
    
    half_rh = nodes.new("ShaderNodeMath")
    half_rh.operation = "MULTIPLY"
    half_rh.location = (-400, 480)
    links.new(inp.outputs["Ring_Height"], half_rh.inputs[0])
    half_rh.inputs[1].default_value = 0.5
    
    lt_ring = nodes.new("ShaderNodeMath")
    lt_ring.operation = "LESS_THAN"
    lt_ring.location = (-250, 550)
    links.new(abs_ry.outputs[0], lt_ring.inputs[0])
    links.new(half_rh.outputs[0], lt_ring.inputs[1])
    
    # ring_allowed = (u_zone < 0.5) + Ring_Back * (u_zone < 1.5)
    is_front = nodes.new("ShaderNodeMath")
    is_front.operation = "LESS_THAN"
    is_front.location = (-550, 400)
    links.new(m_zone.outputs[0], is_front.inputs[0])
    is_front.inputs[1].default_value = 0.5
    
    is_back_z = nodes.new("ShaderNodeMath")
    is_back_z.operation = "COMPARE"
    is_back_z.location = (-550, 280)
    links.new(m_zone.outputs[0], is_back_z.inputs[0])
    is_back_z.inputs[1].default_value = 1.0
    is_back_z.inputs[2].default_value = 0.4
    
    ring_back_allow = nodes.new("ShaderNodeMath")
    ring_back_allow.operation = "MULTIPLY"
    ring_back_allow.location = (-400, 280)
    links.new(is_back_z.outputs[0], ring_back_allow.inputs[0])
    links.new(inp.outputs["Ring_Back"], ring_back_allow.inputs[1])
    
    ring_zone_allow = nodes.new("ShaderNodeMath")
    ring_zone_allow.operation = "ADD"
    ring_zone_allow.location = (-250, 350)
    links.new(is_front.outputs[0], ring_zone_allow.inputs[0])
    links.new(ring_back_allow.outputs[0], ring_zone_allow.inputs[1])
    
    mask_ring = nodes.new("ShaderNodeMath")
    mask_ring.operation = "MULTIPLY"
    mask_ring.location = (-100, 450)
    links.new(lt_ring.outputs[0], mask_ring.inputs[0])
    links.new(ring_zone_allow.outputs[0], mask_ring.inputs[1])
    
    # --- PATTERN 2: VERTICAL STRIPES ---
    mul_stripe = nodes.new("ShaderNodeMath")
    mul_stripe.operation = "MULTIPLY"
    mul_stripe.location = (-550, 150)
    links.new(m_ulocal.outputs[0], mul_stripe.inputs[0])
    links.new(inp.outputs["Stripe_Scale"], mul_stripe.inputs[1])
    
    fract_stripe = nodes.new("ShaderNodeMath")
    fract_stripe.operation = "FRACT"
    fract_stripe.location = (-400, 150)
    links.new(mul_stripe.outputs[0], fract_stripe.inputs[0])
    
    mask_stripes = nodes.new("ShaderNodeMath")
    mask_stripes.operation = "GREATER_THAN"
    mask_stripes.location = (-250, 150)
    links.new(fract_stripe.outputs[0], mask_stripes.inputs[0])
    mask_stripes.inputs[1].default_value = 0.5
    
    # --- PATTERN 3: HOOPS ---
    mul_hoop = nodes.new("ShaderNodeMath")
    mul_hoop.operation = "MULTIPLY"
    mul_hoop.location = (-550, 0)
    links.new(v_local, mul_hoop.inputs[0])
    mul_hoop.inputs[1].default_value = 8.0
    
    fract_hoop = nodes.new("ShaderNodeMath")
    fract_hoop.operation = "FRACT"
    fract_hoop.location = (-400, 0)
    links.new(mul_hoop.outputs[0], fract_hoop.inputs[0])
    
    mask_hoops = nodes.new("ShaderNodeMath")
    mask_hoops.operation = "GREATER_THAN"
    mask_hoops.location = (-250, 0)
    links.new(fract_hoop.outputs[0], mask_hoops.inputs[0])
    mask_hoops.inputs[1].default_value = 0.5
    
    # --- PATTERN 5: SASH ---
    sub_sash = nodes.new("ShaderNodeMath")
    sub_sash.operation = "SUBTRACT"
    sub_sash.location = (-550, -150)
    links.new(m_ulocal.outputs[0], sub_sash.inputs[0])
    links.new(v_local, sub_sash.inputs[1])
    
    abs_sash = nodes.new("ShaderNodeMath")
    abs_sash.operation = "ABSOLUTE"
    abs_sash.location = (-400, -150)
    links.new(sub_sash.outputs[0], abs_sash.inputs[0])
    
    mask_sash = nodes.new("ShaderNodeMath")
    mask_sash.operation = "LESS_THAN"
    mask_sash.location = (-250, -150)
    links.new(abs_sash.outputs[0], mask_sash.inputs[0])
    mask_sash.inputs[1].default_value = 0.12
    
    # --- PATTERN 6: CENTER BAND ---
    sub_cb = nodes.new("ShaderNodeMath")
    sub_cb.operation = "SUBTRACT"
    sub_cb.location = (-550, -300)
    links.new(m_ulocal.outputs[0], sub_cb.inputs[0])
    sub_cb.inputs[1].default_value = 0.5
    
    abs_cb = nodes.new("ShaderNodeMath")
    abs_cb.operation = "ABSOLUTE"
    abs_cb.location = (-400, -300)
    links.new(sub_cb.outputs[0], abs_cb.inputs[0])
    
    mask_center = nodes.new("ShaderNodeMath")
    mask_center.operation = "LESS_THAN"
    mask_center.location = (-250, -300)
    links.new(abs_cb.outputs[0], mask_center.inputs[0])
    mask_center.inputs[1].default_value = 0.15
    
    # --- PATTERN SELECTOR VIA COMPARE ---
    # Check which Pattern_ID is active (1 to 6)
    def make_cmp(target_id, loc_y):
        cmp_node = nodes.new("ShaderNodeMath")
        cmp_node.operation = "COMPARE"
        cmp_node.location = (50, loc_y)
        links.new(inp.outputs["Pattern_ID"], cmp_node.inputs[0])
        cmp_node.inputs[1].default_value = float(target_id)
        cmp_node.inputs[2].default_value = 0.4
        return cmp_node
        
    cmp1 = make_cmp(1, 450)
    cmp2 = make_cmp(2, 150)
    cmp3 = make_cmp(3, 0)
    cmp4 = make_cmp(4, -100)
    cmp5 = make_cmp(5, -200)
    cmp6 = make_cmp(6, -300)
    
    # Weighted pattern contributions
    m_w1 = nodes.new("ShaderNodeMath")
    m_w1.operation = "MULTIPLY"
    m_w1.location = (220, 450)
    links.new(mask_ring.outputs[0], m_w1.inputs[0])
    links.new(cmp1.outputs[0], m_w1.inputs[1])
    
    m_w2 = nodes.new("ShaderNodeMath")
    m_w2.operation = "MULTIPLY"
    m_w2.location = (220, 150)
    links.new(mask_stripes.outputs[0], m_w2.inputs[0])
    links.new(cmp2.outputs[0], m_w2.inputs[1])
    
    m_w3 = nodes.new("ShaderNodeMath")
    m_w3.operation = "MULTIPLY"
    m_w3.location = (220, 0)
    links.new(mask_hoops.outputs[0], m_w3.inputs[0])
    links.new(cmp3.outputs[0], m_w3.inputs[1])
    
    m_w5 = nodes.new("ShaderNodeMath")
    m_w5.operation = "MULTIPLY"
    m_w5.location = (220, -150)
    links.new(mask_sash.outputs[0], m_w5.inputs[0])
    links.new(cmp5.outputs[0], m_w5.inputs[1])
    
    m_w6 = nodes.new("ShaderNodeMath")
    m_w6.operation = "MULTIPLY"
    m_w6.location = (220, -300)
    links.new(mask_center.outputs[0], m_w6.inputs[0])
    links.new(cmp6.outputs[0], m_w6.inputs[1])
    
    # Sum of pattern masks
    add_12 = nodes.new("ShaderNodeMath")
    add_12.operation = "ADD"
    add_12.location = (400, 300)
    links.new(m_w1.outputs[0], add_12.inputs[0])
    links.new(m_w2.outputs[0], add_12.inputs[1])
    
    add_35 = nodes.new("ShaderNodeMath")
    add_35.operation = "ADD"
    add_35.location = (400, -50)
    links.new(m_w3.outputs[0], add_35.inputs[0])
    links.new(m_w5.outputs[0], add_35.inputs[1])
    
    add_all = nodes.new("ShaderNodeMath")
    add_all.operation = "ADD"
    add_all.location = (550, 150)
    links.new(add_12.outputs[0], add_all.inputs[0])
    links.new(add_35.outputs[0], add_all.inputs[1])
    
    add_final = nodes.new("ShaderNodeMath")
    add_final.operation = "ADD"
    add_final.location = (700, 50)
    links.new(add_all.outputs[0], add_final.inputs[0])
    links.new(m_w6.outputs[0], add_final.inputs[1])
    
    # Clamp pattern factor to [0, 1]
    pat_factor = nodes.new("ShaderNodeMath")
    pat_factor.operation = "MINIMUM"
    pat_factor.location = (850, 50)
    links.new(add_final.outputs[0], pat_factor.inputs[0])
    pat_factor.inputs[1].default_value = 1.0
    
    # --- BACK NUMBER PATCH LOGIC ---
    # If on Back (zone 1) and Back_Patch > 0.5 -> suppress pattern
    suppress_back = nodes.new("ShaderNodeMath")
    suppress_back.operation = "MULTIPLY"
    suppress_back.location = (850, 200)
    links.new(is_back_z.outputs[0], suppress_back.inputs[0])
    links.new(inp.outputs["Back_Patch"], suppress_back.inputs[1])
    
    one_minus_suppress = nodes.new("ShaderNodeMath")
    one_minus_suppress.operation = "SUBTRACT"
    one_minus_suppress.location = (1000, 200)
    one_minus_suppress.inputs[0].default_value = 1.0
    links.new(suppress_back.outputs[0], one_minus_suppress.inputs[1])
    
    torso_factor_clean = nodes.new("ShaderNodeMath")
    torso_factor_clean.operation = "MULTIPLY"
    torso_factor_clean.location = (1150, 100)
    links.new(pat_factor.outputs[0], torso_factor_clean.inputs[0])
    links.new(one_minus_suppress.outputs[0], torso_factor_clean.inputs[1])
    
    # Mix Primary with Secondary for Torso
    mix_torso = nodes.new("ShaderNodeMix")
    mix_torso.data_type = "RGBA"
    mix_torso.location = (1300, 200)
    links.new(torso_factor_clean.outputs[0], mix_torso.inputs["Factor"])
    links.new(inp.outputs["Color_Primary"], mix_torso.inputs[6]) # A
    links.new(inp.outputs["Color_Secondary"], mix_torso.inputs[7]) # B
    
    # --- SLEEVES & TRIM MIXING ---
    # is_sleeve_zone: (u_zone >= 1.5) and (u_zone < 3.5)
    sleeve_ge = nodes.new("ShaderNodeMath")
    sleeve_ge.operation = "GREATER_THAN"
    sleeve_ge.location = (850, -200)
    links.new(m_zone.outputs[0], sleeve_ge.inputs[0])
    sleeve_ge.inputs[1].default_value = 1.5
    
    sleeve_lt = nodes.new("ShaderNodeMath")
    sleeve_lt.operation = "LESS_THAN"
    sleeve_lt.location = (850, -320)
    links.new(m_zone.outputs[0], sleeve_lt.inputs[0])
    sleeve_lt.inputs[1].default_value = 3.5
    
    is_sleeve_zone = nodes.new("ShaderNodeMath")
    is_sleeve_zone.operation = "MULTIPLY"
    is_sleeve_zone.location = (1000, -250)
    links.new(sleeve_ge.outputs[0], is_sleeve_zone.inputs[0])
    links.new(sleeve_lt.outputs[0], is_sleeve_zone.inputs[1])
    
    # Sleeve color: if Pattern_ID == 4 (cmp4), use Color_Sleeve, else Color_Primary
    mix_sleeve_col = nodes.new("ShaderNodeMix")
    mix_sleeve_col.data_type = "RGBA"
    mix_sleeve_col.location = (1150, -200)
    links.new(cmp4.outputs[0], mix_sleeve_col.inputs["Factor"])
    links.new(inp.outputs["Color_Primary"], mix_sleeve_col.inputs[6])
    links.new(inp.outputs["Color_Sleeve"], mix_sleeve_col.inputs[7])
    
    # Mix Torso with Sleeve
    mix_body = nodes.new("ShaderNodeMix")
    mix_body.data_type = "RGBA"
    mix_body.location = (1300, -50)
    links.new(is_sleeve_zone.outputs[0], mix_body.inputs["Factor"])
    links.new(mix_torso.outputs[2], mix_body.inputs[6]) # Result A
    links.new(mix_sleeve_col.outputs[2], mix_body.inputs[7]) # Result B
    
    # is_trim_zone: u_zone >= 3.5 (Collar=4, Cuffs=5)
    is_trim = nodes.new("ShaderNodeMath")
    is_trim.operation = "GREATER_THAN"
    is_trim.location = (1150, -400)
    links.new(m_zone.outputs[0], is_trim.inputs[0])
    is_trim.inputs[1].default_value = 3.5
    
    # Final Mix with Trim Color
    mix_final = nodes.new("ShaderNodeMix")
    mix_final.data_type = "RGBA"
    mix_final.location = (1450, 0)
    links.new(is_trim.outputs[0], mix_final.inputs["Factor"])
    links.new(mix_body.outputs[2], mix_final.inputs[6])
    links.new(inp.outputs["Color_Trim"], mix_final.inputs[7])
    
    links.new(mix_final.outputs[2], out.inputs["Color"])
    
    print("[SHADER_GROUP] Kit_Pattern_Generator Node-Group erfolgreich aufgebaut!")
    return ng


def upgrade_materials():
    ng = create_kit_pattern_node_group()
    
    # 1. UPGRADE MAT_shirt
    mat_shirt = bpy.data.materials.get("MAT_shirt")
    if mat_shirt:
        mat_shirt.use_nodes = True
        nodes = mat_shirt.node_tree.nodes
        links = mat_shirt.node_tree.links
        
        # Suchen oder Erstellen von RGB Nodes
        def get_or_create_rgb(node_name, default_rgba, loc):
            n = nodes.get(node_name)
            if not n:
                n = nodes.new("ShaderNodeRGB")
                n.name = node_name
                n.label = node_name
            n.location = loc
            n.outputs[0].default_value = default_rgba
            return n
            
        def get_or_create_val(node_name, default_val, loc):
            n = nodes.get(node_name)
            if not n:
                n = nodes.new("ShaderNodeValue")
                n.name = node_name
                n.label = node_name
            n.location = loc
            n.outputs[0].default_value = default_val
            return n
            
        n_shirt = get_or_create_rgb("shirt", (1.0, 1.0, 1.0, 1.0), (-600, 100))
        n_sec = get_or_create_rgb("shirt_secondary", (0.89, 0.02, 0.07, 1.0), (-600, -100))
        n_slv = get_or_create_rgb("sleeve_color", (1.0, 1.0, 1.0, 1.0), (-600, -300))
        n_trm = get_or_create_rgb("trim_color", (0.89, 0.02, 0.07, 1.0), (-600, -500))
        
        v_pat = get_or_create_val("shirt_pattern", 0.0, (-400, 400)) # Default solid
        v_ry = get_or_create_val("ring_y", 0.62, (-400, 300))
        v_rh = get_or_create_val("ring_height", 0.16, (-400, 200))
        v_rb = get_or_create_val("ring_back", 0.0, (-400, 100))
        v_sc = get_or_create_val("stripe_scale", 6.0, (-400, 0))
        v_bp = get_or_create_val("back_number_patch", 1.0, (-400, -100))
        
        # UV Map Node
        n_uv = nodes.get("kit_uv")
        if not n_uv:
            n_uv = nodes.new("ShaderNodeUVMap")
            n_uv.name = "kit_uv"
        n_uv.uv_map = "UV_Kit"
        n_uv.location = (-400, 550)
        
        # Pattern Group Node
        n_grp = nodes.get("kit_generator")
        if not n_grp:
            n_grp = nodes.new("ShaderNodeGroup")
            n_grp.name = "kit_generator"
        n_grp.node_tree = ng
        n_grp.location = (-100, 200)
        
        # Links verbinden
        links.new(n_uv.outputs["UV"], n_grp.inputs["Vector"])
        links.new(n_shirt.outputs[0], n_grp.inputs["Color_Primary"])
        links.new(n_sec.outputs[0], n_grp.inputs["Color_Secondary"])
        links.new(n_slv.outputs[0], n_grp.inputs["Color_Sleeve"])
        links.new(n_trm.outputs[0], n_grp.inputs["Color_Trim"])
        links.new(v_pat.outputs[0], n_grp.inputs["Pattern_ID"])
        links.new(v_ry.outputs[0], n_grp.inputs["Ring_Y"])
        links.new(v_rh.outputs[0], n_grp.inputs["Ring_Height"])
        links.new(v_rb.outputs[0], n_grp.inputs["Ring_Back"])
        links.new(v_sc.outputs[0], n_grp.inputs["Stripe_Scale"])
        links.new(v_bp.outputs[0], n_grp.inputs["Back_Patch"])
        
        # An Principled BSDF anschließen
        bsdf = None
        for n in nodes:
            if n.type == "BSDF_PRINCIPLED":
                bsdf = n
                break
        if bsdf:
            links.new(n_grp.outputs["Color"], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.80
            bsdf.inputs["Specular IOR Level"].default_value = 0.28
            bsdf.inputs["Sheen Weight"].default_value = 0.18
        print("[MAT_shirt] Parametrischer Multi-Pattern Shader erfolgreich verkabelt!")
        
    # 2. UPGRADE MAT_shorts
    mat_shorts = bpy.data.materials.get("MAT_shorts")
    if mat_shorts:
        mat_shorts.use_nodes = True
        nodes = mat_shorts.node_tree.nodes
        links = mat_shorts.node_tree.links
        
        n_shorts = nodes.get("shorts")
        if not n_shorts:
            n_shorts = nodes.new("ShaderNodeRGB")
            n_shorts.name = "shorts"
            n_shorts.label = "shorts"
            n_shorts.outputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
            
        n_strim = nodes.get("shorts_trim")
        if not n_strim:
            n_strim = nodes.new("ShaderNodeRGB")
            n_strim.name = "shorts_trim"
            n_strim.label = "shorts_trim"
            n_strim.outputs[0].default_value = (0.89, 0.02, 0.07, 1.0)
            
        v_spat = nodes.get("shorts_pattern")
        if not v_spat:
            v_spat = nodes.new("ShaderNodeValue")
            v_spat.name = "shorts_pattern"
            v_spat.label = "shorts_pattern"
            v_spat.outputs[0].default_value = 0.0
            
        n_uv = nodes.get("shorts_uv")
        if not n_uv:
            n_uv = nodes.new("ShaderNodeUVMap")
            n_uv.name = "shorts_uv"
        n_uv.uv_map = "UV_Kit"
        
        sep = nodes.get("shorts_sep")
        if not sep:
            sep = nodes.new("ShaderNodeSeparateXYZ")
            sep.name = "shorts_sep"
        links.new(n_uv.outputs["UV"], sep.inputs["Vector"])
        
        # Zone check: u >= 1.0 (Side or Hem)
        cmp_trim = nodes.get("shorts_cmp")
        if not cmp_trim:
            cmp_trim = nodes.new("ShaderNodeMath")
            cmp_trim.name = "shorts_cmp"
            cmp_trim.operation = "GREATER_THAN"
            cmp_trim.inputs[1].default_value = 0.9
        links.new(sep.outputs["X"], cmp_trim.inputs[0])
        
        mul_pat = nodes.get("shorts_mul")
        if not mul_pat:
            mul_pat = nodes.new("ShaderNodeMath")
            mul_pat.name = "shorts_mul"
            mul_pat.operation = "MULTIPLY"
        links.new(cmp_trim.outputs[0], mul_pat.inputs[0])
        links.new(v_spat.outputs[0], mul_pat.inputs[1])
        
        mix_s = nodes.get("shorts_mix")
        if not mix_s:
            mix_s = nodes.new("ShaderNodeMix")
            mix_s.name = "shorts_mix"
            mix_s.data_type = "RGBA"
        links.new(mul_pat.outputs[0], mix_s.inputs["Factor"])
        links.new(n_shorts.outputs[0], mix_s.inputs[6])
        links.new(n_strim.outputs[0], mix_s.inputs[7])
        
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            links.new(mix_s.outputs[2], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.80
        print("[MAT_shorts] Shorts Trim Shader erfolgreich verkabelt!")
        
    # 3. UPGRADE MAT_socks
    mat_socks = bpy.data.materials.get("MAT_socks")
    if mat_socks:
        mat_socks.use_nodes = True
        nodes = mat_socks.node_tree.nodes
        links = mat_socks.node_tree.links
        
        n_socks = nodes.get("socks")
        if not n_socks:
            n_socks = nodes.new("ShaderNodeRGB")
            n_socks.name = "socks"
            n_socks.label = "socks"
            n_socks.outputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
            
        n_strim = nodes.get("socks_trim")
        if not n_strim:
            n_strim = nodes.new("ShaderNodeRGB")
            n_strim.name = "socks_trim"
            n_strim.label = "socks_trim"
            n_strim.outputs[0].default_value = (0.89, 0.02, 0.07, 1.0)
            
        v_spat = nodes.get("socks_pattern")
        if not v_spat:
            v_spat = nodes.new("ShaderNodeValue")
            v_spat.name = "socks_pattern"
            v_spat.label = "socks_pattern"
            v_spat.outputs[0].default_value = 0.0
            
        n_uv = nodes.get("socks_uv")
        if not n_uv:
            n_uv = nodes.new("ShaderNodeUVMap")
            n_uv.name = "socks_uv"
        n_uv.uv_map = "UV_Kit"
        
        sep = nodes.get("socks_sep")
        if not sep:
            sep = nodes.new("ShaderNodeSeparateXYZ")
            sep.name = "socks_sep"
        links.new(n_uv.outputs["UV"], sep.inputs["Vector"])
        
        # Zone check: u >= 1.0 (Top cuff)
        cmp_trim = nodes.get("socks_cmp")
        if not cmp_trim:
            cmp_trim = nodes.new("ShaderNodeMath")
            cmp_trim.name = "socks_cmp"
            cmp_trim.operation = "GREATER_THAN"
            cmp_trim.inputs[1].default_value = 0.9
        links.new(sep.outputs["X"], cmp_trim.inputs[0])
        
        mul_pat = nodes.get("socks_mul")
        if not mul_pat:
            mul_pat = nodes.new("ShaderNodeMath")
            mul_pat.name = "socks_mul"
            mul_pat.operation = "MULTIPLY"
        links.new(cmp_trim.outputs[0], mul_pat.inputs[0])
        links.new(v_spat.outputs[0], mul_pat.inputs[1])
        
        mix_s = nodes.get("socks_mix")
        if not mix_s:
            mix_s = nodes.new("ShaderNodeMix")
            mix_s.name = "socks_mix"
            mix_s.data_type = "RGBA"
        links.new(mul_pat.outputs[0], mix_s.inputs["Factor"])
        links.new(n_socks.outputs[0], mix_s.inputs[6])
        links.new(n_strim.outputs[0], mix_s.inputs[7])
        
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            links.new(mix_s.outputs[2], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.82
        print("[MAT_socks] Socks Trim Shader erfolgreich verkabelt!")


def main():
    blend_path = Path("blender/player.blend").resolve()
    print(f"[UPGRADE] Starte Kit-Upgrade fuer: {blend_path}")
    
    obj = bpy.data.objects.get("Player_01")
    if not obj:
        print("[ERROR] Player_01 nicht gefunden!")
        return
        
    setup_kit_uv_map(obj)
    upgrade_materials()
    
    # Datei speichern
    bpy.ops.wm.save_mainfile(filepath=str(blend_path))
    print(f"[UPGRADE] Datei erfolgreich gespeichert: {blend_path}")


if __name__ == "__main__":
    main()
