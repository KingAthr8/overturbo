#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Builds atmospheric 3D stadium stands, perimeter LED boards, roof canopy, floodlights,
dense 3D spectator crowd, fence banners (Zaunfahnen), and waving Ultra flags (Blockfahnen)
directly inside `blender/field.blend`, then bakes pixel-aligned 2560x1440 RGBA passes
through the exact existing `field.blend` cameras (`Kamera` = front_view, `Kamera.003` = side_view).

SUPREME INVARIANCE RULE:
Never modifies position, rotation, focal length, or sensor parameters of existing cameras
(`Kamera`, `Kamera.001`, `Kamera.003`) or transforms/geometry of pitch, lines, and goals
(`field`, `field_2`, `goal_2`, `goal_2.001`, `net_1`, `net_1.001`, `sign_4..8`, `Sonne`),
preserving 100% compatibility with `config/pitch_anchors.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

try:
    import bpy
    import bmesh
    from mathutils import Matrix, Vector
except ImportError:
    bpy = None
    bmesh = None
    Matrix = None
    Vector = None


REPO_ROOT = Path(__file__).resolve().parents[2]
COLLECTION_NAME = "stadium_tribunes"
STAD_PREFIX = "STAD_"

PROTECTED_CAMERAS = ("Kamera", "Kamera.001", "Kamera.003")
PROTECTED_SCENE_OBJECTS = (
    "field",
    "field_2",
    "goal_2",
    "goal_2.001",
    "net_1",
    "net_1.001",
    "sign_4",
    "sign_5",
    "sign_6",
    "sign_8",
    "Sonne",
)


# ==============================================================================
# 1. SNAPSHOT & INVARIANCE VERIFICATION
# ==============================================================================


def snapshot_protected_state() -> Dict[str, dict]:
    snap: Dict[str, dict] = {}
    for name in (*PROTECTED_CAMERAS, *PROTECTED_SCENE_OBJECTS):
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        entry = {
            "location": tuple(float(v) for v in obj.location),
            "rotation_euler": tuple(float(v) for v in obj.rotation_euler),
            "scale": tuple(float(v) for v in obj.scale),
            "hide_render": bool(obj.hide_render),
            "hide_viewport": bool(obj.hide_viewport),
        }
        if obj.type == "CAMERA" and obj.data is not None:
            cd = obj.data
            entry["camera"] = {
                "lens": float(cd.lens),
                "type": str(cd.type),
                "sensor_width": float(cd.sensor_width),
                "sensor_height": float(cd.sensor_height),
                "sensor_fit": str(cd.sensor_fit),
                "shift_x": float(cd.shift_x),
                "shift_y": float(cd.shift_y),
                "clip_start": float(cd.clip_start),
                "clip_end": float(cd.clip_end),
            }
        elif obj.type == "MESH" and obj.data is not None:
            entry["verts"] = len(obj.data.vertices)
        snap[name] = entry
    return snap


def assert_protected_invariance(before: Dict[str, dict]) -> None:
    after = snapshot_protected_state()
    if set(before.keys()) != set(after.keys()):
        raise RuntimeError(f"Protected object set changed: before={sorted(before)}, after={sorted(after)}")

    for name, b in before.items():
        a = after[name]
        for vec_key in ("location", "rotation_euler", "scale"):
            diffs = [abs(x - y) for x, y in zip(b[vec_key], a[vec_key])]
            if max(diffs) > 1e-6:
                raise RuntimeError(f"Invariance violation on {name}.{vec_key}: {b[vec_key]} != {a[vec_key]}")
        if b["hide_render"] != a["hide_render"]:
            raise RuntimeError(f"Invariance violation on {name}.hide_render: {b['hide_render']} != {a['hide_render']}")
        if "camera" in b:
            for ck, cv in b["camera"].items():
                av = a["camera"][ck]
                if isinstance(cv, float):
                    if abs(cv - av) > 1e-6:
                        raise RuntimeError(f"Camera invariance violation on {name}.{ck}: {cv} != {av}")
                elif cv != av:
                    raise RuntimeError(f"Camera invariance violation on {name}.{ck}: {cv} != {av}")
        if "verts" in b and b["verts"] != a["verts"]:
            raise RuntimeError(f"Mesh vertex count changed on {name}: {b['verts']} != {a['verts']}")


# ==============================================================================
# 2. CLEANUP & COLLECTION HELPERS
# ==============================================================================


def clean_existing_stadium() -> None:
    col = bpy.data.collections.get(COLLECTION_NAME)
    if col is not None:
        for obj in list(col.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(col)

    for obj in list(bpy.data.objects):
        if obj.name.startswith(STAD_PREFIX):
            bpy.data.objects.remove(obj, do_unlink=True)

    for mesh in list(bpy.data.meshes):
        if mesh.name.startswith(STAD_PREFIX) and mesh.users == 0:
            bpy.data.meshes.remove(mesh)

    for light in list(bpy.data.lights):
        if light.name.startswith(STAD_PREFIX) and light.users == 0:
            bpy.data.lights.remove(light)

    for mat in list(bpy.data.materials):
        if mat.name.startswith(STAD_PREFIX):
            bpy.data.materials.remove(mat)


def ensure_stadium_collection() -> "bpy.types.Collection":
    col = bpy.data.collections.new(COLLECTION_NAME)
    bpy.context.scene.collection.children.link(col)
    return col


# ==============================================================================
# 3. MATERIALS (BASE PBR + VERTEX-SHADED CLUB NEUTRAL + EMISSIVE LIGHTS)
# ==============================================================================


def _make_principled_mat(
    name: str,
    color: Tuple[float, float, float, float],
    roughness: float = 0.75,
    metallic: float = 0.0,
    specular: float = 0.35,
    emission_color: Tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    use_vcol_tint: bool = False,
) -> "bpy.types.Material":
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 0)
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular

    if use_vcol_tint:
        attr = nodes.new("ShaderNodeAttribute")
        attr.location = (-360, 80)
        attr.attribute_name = "Col"

        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.location = (-120, 80)
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs[6].default_value = color
        links.new(attr.outputs["Color"], mix.inputs[7])
        links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    if emission_color is not None and emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_color
            bsdf.inputs["Emission Strength"].default_value = emission_strength
            if use_vcol_tint:
                links.new(mix.outputs[2], bsdf.inputs["Emission Color"])

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_sky_dome_material(name: str) -> "bpy.types.Material":
    """Atmospheric evening broadcast stadium sky with subtle horizon floodlight glow."""
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 0)

    emi = nodes.new("ShaderNodeEmission")
    emi.location = (400, 0)
    emi.inputs["Strength"].default_value = 1.0

    geom = nodes.new("ShaderNodeNewGeometry")
    geom.location = (-480, 0)

    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-280, 0)

    map_r = nodes.new("ShaderNodeMapRange")
    map_r.location = (-80, 0)
    map_r.inputs["From Min"].default_value = 0.05
    map_r.inputs["From Max"].default_value = 2.60
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.location = (140, 0)
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.075, 0.115, 0.195, 1.0)  # Floodlit stadium mist near roof horizon
    elems[1].position = 1.0
    elems[1].color = (0.014, 0.024, 0.052, 1.0)  # Deep Bundesliga evening night sky

    e_mid = elems.new(0.42)
    e_mid.color = (0.032, 0.055, 0.105, 1.0)

    links.new(geom.outputs["Position"], sep.inputs["Vector"])
    links.new(sep.outputs["Z"], map_r.inputs["Value"])
    links.new(map_r.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], emi.inputs["Color"])
    links.new(emi.outputs["Emission"], out.inputs["Surface"])
    return mat


def create_stadium_materials() -> Dict[str, "bpy.types.Material"]:
    mats = {
        "tarmac": _make_principled_mat(f"{STAD_PREFIX}MAT_Tarmac", (0.042, 0.048, 0.058, 1.0), roughness=0.88, specular=0.22),
        "concrete": _make_principled_mat(f"{STAD_PREFIX}MAT_Concrete", (0.145, 0.155, 0.172, 1.0), roughness=0.86, specular=0.25, use_vcol_tint=True),
        "concrete_dark": _make_principled_mat(f"{STAD_PREFIX}MAT_ConcreteDark", (0.068, 0.074, 0.086, 1.0), roughness=0.88, specular=0.22),
        "stairs": _make_principled_mat(f"{STAD_PREFIX}MAT_Stairs", (0.235, 0.242, 0.255, 1.0), roughness=0.82, specular=0.28, use_vcol_tint=True),
        "stair_yellow": _make_principled_mat(f"{STAD_PREFIX}MAT_StairEdge", (0.58, 0.46, 0.09, 1.0), roughness=0.68, specular=0.32),
        "steel": _make_principled_mat(f"{STAD_PREFIX}MAT_RoofSteel", (0.095, 0.105, 0.122, 1.0), roughness=0.46, metallic=0.72, specular=0.50),
        "roof_deck": _make_principled_mat(f"{STAD_PREFIX}MAT_RoofDeck", (0.055, 0.062, 0.076, 1.0), roughness=0.62, metallic=0.35, specular=0.40),
        "roof_poly": _make_principled_mat(
            f"{STAD_PREFIX}MAT_RoofTranslucent",
            (0.18, 0.23, 0.30, 1.0),
            roughness=0.36,
            specular=0.52,
            emission_color=(0.24, 0.30, 0.40, 1.0),
            emission_strength=0.35,
        ),
        "railing": _make_principled_mat(f"{STAD_PREFIX}MAT_Railing", (0.34, 0.36, 0.40, 1.0), roughness=0.38, metallic=0.80, specular=0.55),
        "vip_glass": _make_principled_mat(
            f"{STAD_PREFIX}MAT_VIPGlass",
            (0.06, 0.08, 0.11, 1.0),
            roughness=0.18,
            specular=0.65,
            emission_color=(0.85, 0.62, 0.30, 1.0),
            emission_strength=0.65,
        ),
        "vomitory_glow": _make_principled_mat(
            f"{STAD_PREFIX}MAT_VomitoryGlow",
            (0.32, 0.22, 0.10, 1.0),
            roughness=0.65,
            emission_color=(0.95, 0.66, 0.28, 1.0),
            emission_strength=1.45,
        ),
        "floodlight": _make_principled_mat(
            f"{STAD_PREFIX}MAT_Floodlight",
            (0.95, 0.97, 1.0, 1.0),
            roughness=0.20,
            emission_color=(0.92, 0.96, 1.0, 1.0),
            emission_strength=9.5,
        ),
        "led_frame": _make_principled_mat(f"{STAD_PREFIX}MAT_LEDFrame", (0.025, 0.028, 0.035, 1.0), roughness=0.55, metallic=0.40),
        # Club-tintable neutral greyscale materials (lit in base pass + isolated in mask passes)
        "club_primary_cloth": _make_principled_mat(
            f"{STAD_PREFIX}MAT_ClubPrimaryCloth",
            (0.56, 0.56, 0.56, 1.0),
            roughness=0.82,
            specular=0.26,
            use_vcol_tint=True,
        ),
        "club_secondary_cloth": _make_principled_mat(
            f"{STAD_PREFIX}MAT_ClubSecondaryCloth",
            (0.62, 0.62, 0.62, 1.0),
            roughness=0.80,
            specular=0.28,
            use_vcol_tint=True,
        ),
        "club_primary_led": _make_principled_mat(
            f"{STAD_PREFIX}MAT_ClubPrimaryLED",
            (0.58, 0.58, 0.58, 1.0),
            roughness=0.35,
            specular=0.40,
            emission_color=(0.62, 0.62, 0.62, 1.0),
            emission_strength=1.35,
            use_vcol_tint=True,
        ),
        "club_secondary_led": _make_principled_mat(
            f"{STAD_PREFIX}MAT_ClubSecondaryLED",
            (0.66, 0.66, 0.66, 1.0),
            roughness=0.35,
            specular=0.40,
            emission_color=(0.72, 0.72, 0.72, 1.0),
            emission_strength=1.45,
            use_vcol_tint=True,
        ),
        "crowd_neutral": _make_principled_mat(
            f"{STAD_PREFIX}MAT_CrowdNeutral",
            (0.16, 0.175, 0.205, 1.0),
            roughness=0.84,
            specular=0.24,
            use_vcol_tint=True,
        ),
        "crowd_heads": _make_principled_mat(
            f"{STAD_PREFIX}MAT_CrowdHeads",
            (0.46, 0.34, 0.27, 1.0),
            roughness=0.62,
            specular=0.32,
            use_vcol_tint=True,
        ),
        "flag_pole": _make_principled_mat(f"{STAD_PREFIX}MAT_FlagPole", (0.72, 0.74, 0.77, 1.0), roughness=0.40, metallic=0.60),
        "sky": _make_sky_dome_material(f"{STAD_PREFIX}MAT_SkyDome"),
    }
    return mats


# ==============================================================================
# 4. STADIUM PERIMETER SPLINE &BMESH BUILDER UTILITIES
# ==============================================================================


class MeshAccumulator:
    """Fast batch mesh builder with per-face RGB vertex color (`Col`) support."""

    def __init__(self, name: str, material: "bpy.types.Material"):
        self.name = name
        self.material = material
        self.bm = bmesh.new()
        self.col_layer = self.bm.loops.layers.color.new("Col")

    def add_quad(
        self,
        p0: Vector,
        p1: Vector,
        p2: Vector,
        p3: Vector,
        color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        two_sided: bool = False,
    ) -> None:
        verts = [self.bm.verts.new(p) for p in (p0, p1, p2, p3)]
        try:
            f = self.bm.faces.new(verts)
            for loop in f.loops:
                loop[self.col_layer] = color
        except ValueError:
            pass
        if two_sided:
            verts_b = [self.bm.verts.new(p) for p in (p3, p2, p1, p0)]
            try:
                fb = self.bm.faces.new(verts_b)
                for loop in fb.loops:
                    loop[self.col_layer] = color
            except ValueError:
                pass

    def add_box(
        self,
        center: Vector,
        tangent: Vector,
        outward: Vector,
        up: Vector,
        half_w: float,
        half_d: float,
        half_h: float,
        color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        skip_bottom: bool = True,
    ) -> None:
        dx = tangent * half_w
        dy = outward * half_d
        dz = up * half_h

        v000 = center - dx - dy - dz
        v100 = center + dx - dy - dz
        v110 = center + dx + dy - dz
        v010 = center - dx + dy - dz
        v001 = center - dx - dy + dz
        v101 = center + dx - dy + dz
        v111 = center + dx + dy + dz
        v011 = center - dx + dy + dz

        # Front (-outward, facing pitch), Back (+outward), Left, Right, Top
        self.add_quad(v000, v100, v101, v001, color)
        self.add_quad(v110, v010, v011, v111, color)
        self.add_quad(v010, v000, v001, v011, color)
        self.add_quad(v100, v110, v111, v101, color)
        self.add_quad(v001, v101, v111, v011, color)
        if not skip_bottom:
            self.add_quad(v010, v110, v100, v000, color)

    def build_object(self, collection: "bpy.types.Collection", smooth: bool = False) -> "bpy.types.Object | None":
        if len(self.bm.faces) == 0:
            self.bm.free()
            return None
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        mesh = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(mesh)
        self.bm.free()
        if smooth:
            for poly in mesh.polygons:
                poly.use_smooth = True
        mesh.materials.append(self.material)
        obj = bpy.data.objects.new(self.name, mesh)
        collection.objects.link(obj)
        return obj


def build_perimeter_stations() -> List[dict]:
    """
    Constructs a continuous, corner-rounded U+Bowl stadium perimeter just outside `field_2`:
      1. East-North run -> North Stand (`Y = -6.96`, `X` from `+9.60` down to `-4.35`)
      2. NW Corner Arc (`center = (-4.35, -6.18)`, radius `0.78`, `270° -> 180°` smoothly joining `X = -5.13`)
      3. West Gegengerade (`X = -5.13`, `Y` from `-6.18` up to `+6.30`)
      4. SW Corner Arc (`center = (-4.35, +6.30)`, radius `0.78`, `180° -> 90°` smoothly joining `Y = +7.08`)
      5. South Stand (`Y = +7.08`, `X` from `-4.35` up to `+9.60`)

    Height scale `h_scale` transitions smoothly from `1.00` on North/South stands
    to `1.22` on the West Gegengerade so the full roof canopy + upper tier + lower tier
    fit cleanly inside `2560x1440` for BOTH `Kamera` (front_view) and `Kamera.003` (side_view).
    """
    raw_pts: List[Tuple[Vector, Vector, float, str]] = []

    # 1. North Stand: X = +9.60 -> -4.35 at Y = -6.96 (outward = (0, -1, 0))
    n_north = 74
    for i in range(n_north):
        t = i / float(n_north)
        x = 9.60 + (-4.35 - 9.60) * t
        raw_pts.append((Vector((x, -6.96, 0.0)), Vector((0.0, -1.0, 0.0)), 0.90, "north"))

    # 2. NW Corner Arc: (-4.35, -6.96) -> (-5.13, -6.18), center = (-4.35, -6.18), r = 0.78
    n_arc = 14
    cx, cy_nw, r_c = -4.35, -6.18, 0.78
    for i in range(n_arc):
        u = i / float(n_arc)
        ang = -0.5 * math.pi - 0.5 * math.pi * u  # -90 deg -> -180 deg
        out_v = Vector((math.cos(ang), math.sin(ang), 0.0)).normalized()
        pos = Vector((cx + r_c * out_v.x, cy_nw + r_c * out_v.y, 0.0))
        h_sc = 0.90 + 0.26 * (0.5 - 0.5 * math.cos(math.pi * u))
        raw_pts.append((pos, out_v, h_sc, "nw_corner"))

    # 3. West Gegengerade: Y = -6.18 -> +6.30 at X = -5.13 (outward = (-1, 0, 0))
    n_west = 68
    for i in range(n_west):
        t = i / float(n_west)
        y = -6.18 + (6.30 - (-6.18)) * t
        raw_pts.append((Vector((-5.13, y, 0.0)), Vector((-1.0, 0.0, 0.0)), 1.16, "west"))

    # 4. SW Corner Arc: (-5.13, +6.30) -> (-4.35, +7.08), center = (-4.35, +6.30), r = 0.78
    cy_sw = 6.30
    for i in range(n_arc):
        u = i / float(n_arc)
        ang = -math.pi - 0.5 * math.pi * u  # -180 deg -> -270 deg (+90 deg)
        out_v = Vector((math.cos(ang), math.sin(ang), 0.0)).normalized()
        pos = Vector((cx + r_c * out_v.x, cy_sw + r_c * out_v.y, 0.0))
        h_sc = 1.16 - 0.26 * (0.5 - 0.5 * math.cos(math.pi * u))
        raw_pts.append((pos, out_v, h_sc, "sw_corner"))

    # 5. South Stand: X = -4.35 -> +9.60 at Y = +7.08 (outward = (0, +1, 0))
    n_south = 74
    for i in range(n_south + 1):
        t = i / float(n_south)
        x = -4.35 + (9.60 - (-4.35)) * t
        raw_pts.append((Vector((x, 7.08, 0.0)), Vector((0.0, 1.0, 0.0)), 0.90, "south"))

    stations: List[dict] = []
    arc_s = 0.0
    for idx, (pos, out_v, h_sc, zone) in enumerate(raw_pts):
        if idx > 0:
            arc_s += (pos - raw_pts[idx - 1][0]).length
        if idx == 0:
            tang = (raw_pts[1][0] - pos).normalized()
        elif idx == len(raw_pts) - 1:
            tang = (pos - raw_pts[idx - 1][0]).normalized()
        else:
            tang = (raw_pts[idx + 1][0] - raw_pts[idx - 1][0]).normalized()
        stations.append(
            {
                "pos": pos,
                "out": out_v,
                "tan": tang,
                "h_scale": h_sc,
                "zone": zone,
                "s": arc_s,
            }
        )
    return stations


def _pt_at(st: dict, d: float, z: float) -> Vector:
    """World point at radial setback `d` behind perimeter front and vertical height `z`."""
    return Vector((st["pos"].x + st["out"].x * d, st["pos"].y + st["out"].y * d, z))


# ==============================================================================
# 5. GEOMETRY CONSTRUCTION (ARCHITECTURE, LED, CROWD, FLAGS, LIGHTS)
# ==============================================================================


def build_stadium_geometry(col: "bpy.types.Collection", mats: Dict[str, "bpy.types.Material"]) -> Dict[str, List["bpy.types.Object"]]:
    rng = random.Random(20261109)
    stations = build_perimeter_stations()
    up_vec = Vector((0.0, 0.0, 1.0))

    # Accumulators grouped by semantic render-layer role
    acc_tarmac = MeshAccumulator(f"{STAD_PREFIX}TarmacApron", mats["tarmac"])
    acc_conc = MeshAccumulator(f"{STAD_PREFIX}Arch_Concrete", mats["concrete"])
    acc_conc_dark = MeshAccumulator(f"{STAD_PREFIX}Arch_DarkPlenum", mats["concrete_dark"])
    acc_stairs = MeshAccumulator(f"{STAD_PREFIX}Arch_Stairs", mats["stairs"])
    acc_stair_edge = MeshAccumulator(f"{STAD_PREFIX}Arch_StairEdges", mats["stair_yellow"])
    acc_rail = MeshAccumulator(f"{STAD_PREFIX}Arch_Railings", mats["railing"])
    acc_vip_glass = MeshAccumulator(f"{STAD_PREFIX}Arch_VIPGlass", mats["vip_glass"])
    acc_vomitory = MeshAccumulator(f"{STAD_PREFIX}Arch_VomitoryGlow", mats["vomitory_glow"])
    acc_roof_deck = MeshAccumulator(f"{STAD_PREFIX}Roof_CanopyDeck", mats["roof_deck"])
    acc_roof_poly = MeshAccumulator(f"{STAD_PREFIX}Roof_InnerLip", mats["roof_poly"])
    acc_roof_steel = MeshAccumulator(f"{STAD_PREFIX}Roof_SteelTrusses", mats["steel"])
    acc_floodlight = MeshAccumulator(f"{STAD_PREFIX}Roof_Floodlights", mats["floodlight"])

    acc_led_frame = MeshAccumulator(f"{STAD_PREFIX}LED_Frames", mats["led_frame"])
    acc_led_prim = MeshAccumulator(f"{STAD_PREFIX}LED_Primary", mats["club_primary_led"])
    acc_led_sec = MeshAccumulator(f"{STAD_PREFIX}LED_Secondary", mats["club_secondary_led"])

    acc_seats_prim = MeshAccumulator(f"{STAD_PREFIX}Seats_Primary", mats["club_primary_cloth"])
    acc_seats_sec = MeshAccumulator(f"{STAD_PREFIX}Seats_Secondary", mats["club_secondary_cloth"])

    acc_banner_prim = MeshAccumulator(f"{STAD_PREFIX}Zaunfahnen_Primary", mats["club_primary_cloth"])
    acc_banner_sec = MeshAccumulator(f"{STAD_PREFIX}Zaunfahnen_Secondary", mats["club_secondary_cloth"])

    acc_crowd_prim = MeshAccumulator(f"{STAD_PREFIX}Crowd_Primary", mats["club_primary_cloth"])
    acc_crowd_sec = MeshAccumulator(f"{STAD_PREFIX}Crowd_Secondary", mats["club_secondary_cloth"])
    acc_crowd_neut = MeshAccumulator(f"{STAD_PREFIX}Crowd_Neutral", mats["crowd_neutral"])
    acc_crowd_heads = MeshAccumulator(f"{STAD_PREFIX}Crowd_Heads", mats["crowd_heads"])

    # 5.1 Technical Tarmac Apron (`Z = -0.026`)
    acc_tarmac.add_quad(
        Vector((-19.0, -21.0, -0.026)),
        Vector((15.0, -21.0, -0.026)),
        Vector((15.0, 21.0, -0.026)),
        Vector((-19.0, 21.0, -0.026)),
    )

    # 5.2 Atmospheric Sky Dome Backdrop around N/W/S bowl
    bm_sky = bmesh.new()
    sky_segs = 48
    sky_rings = [(-0.10, 21.5), (0.55, 21.2), (1.35, 20.5), (2.35, 19.2), (3.40, 17.0)]
    sky_grid: List[List["bmesh.types.BMVert"]] = []
    for z_h, rad in sky_rings:
        ring_v = []
        for si in range(sky_segs + 1):
            # Span 35 deg -> 325 deg so entire -Y, -X, +Y hemisphere is enclosed
            ang = math.radians(25.0 + 310.0 * (si / float(sky_segs)))
            vx = 2.0 + rad * math.cos(ang)
            vy = rad * math.sin(ang)
            ring_v.append(bm_sky.verts.new((vx, vy, z_h)))
        sky_grid.append(ring_v)
    for r_i in range(len(sky_grid) - 1):
        for si in range(sky_segs):
            bm_sky.faces.new((sky_grid[r_i][si + 1], sky_grid[r_i][si], sky_grid[r_i + 1][si], sky_grid[r_i + 1][si + 1]))
    bmesh.ops.recalc_face_normals(bm_sky, faces=bm_sky.faces)
    sky_mesh = bpy.data.meshes.new(f"{STAD_PREFIX}SkyBackdrop")
    bm_sky.to_mesh(sky_mesh)
    bm_sky.free()
    for p in sky_mesh.polygons:
        p.use_smooth = True
    sky_mesh.materials.append(mats["sky"])
    sky_obj = bpy.data.objects.new(f"{STAD_PREFIX}SkyBackdrop", sky_mesh)
    col.objects.link(sky_obj)

    # 5.3 Swept Tier Architecture, Stairs, Vomitories, VIP Logen, LED Boards & Cantilevered Roof
    lower_rows = 14
    upper_rows = 12

    for i in range(len(stations) - 1):
        s0 = stations[i]
        s1 = stations[i + 1]
        mid_s = 0.5 * (s0["s"] + s1["s"])
        hs0 = s0["h_scale"]
        hs1 = s1["h_scale"]
        seg_tan = (s1["pos"] - s0["pos"]).normalized()
        seg_out = (s0["out"] + s1["out"]).normalized()
        seg_len = (s1["pos"] - s0["pos"]).length

        # Determine staircases (`Aufgaenge`) every 8 segments and vomitory portals (`Mundloecher`) every 16 segments
        is_aisle = (i % 8 == 3)
        is_vomitory = (i % 16 == 11) and (s0["zone"] in ("north", "west", "south"))

        # --- A) Continuous 3D Perimeter LED Boards (`d = 0.02`, `Z = -0.02 .. +0.102`) ---
        led_z0, led_z1 = -0.020, 0.102
        # Rear support casing
        acc_led_frame.add_quad(
            _pt_at(s0, 0.055, led_z0),
            _pt_at(s1, 0.055, led_z0),
            _pt_at(s1, 0.055, led_z1 + 0.008),
            _pt_at(s0, 0.055, led_z1 + 0.008),
            two_sided=True,
        )
        # Top cap of LED board
        acc_led_frame.add_quad(
            _pt_at(s0, 0.015, led_z1 + 0.006),
            _pt_at(s1, 0.015, led_z1 + 0.006),
            _pt_at(s1, 0.058, led_z1 + 0.006),
            _pt_at(s0, 0.058, led_z1 + 0.006),
        )
        # Emissive club-segmented LED face (tilted slightly upward for broadcast visibility)
        led_pattern = (i // 3) % 4
        led_acc = acc_led_prim if led_pattern in (0, 2) else acc_led_sec
        led_v = 0.92 if (i % 3 != 0) else 0.76
        led_col = (led_v, led_v, led_v, 1.0)
        led_acc.add_quad(
            _pt_at(s0, 0.012, led_z0 + 0.012),
            _pt_at(s1, 0.012, led_z0 + 0.012),
            _pt_at(s1, 0.026, led_z1),
            _pt_at(s0, 0.026, led_z1),
            color=led_col,
        )

        # --- B) Perimeter Walkway & Front Parapet Wall (`Brüstung`, `d = 0.28`, `Z = 0.00 .. 0.185`) ---
        par_z = 0.185
        acc_conc_dark.add_quad(_pt_at(s0, 0.04, 0.0), _pt_at(s1, 0.04, 0.0), _pt_at(s1, 0.28, 0.0), _pt_at(s0, 0.28, 0.0))
        acc_conc.add_quad(
            _pt_at(s0, 0.28, 0.0),
            _pt_at(s1, 0.28, 0.0),
            _pt_at(s1, 0.28, par_z),
            _pt_at(s0, 0.28, par_z),
            color=(0.78, 0.79, 0.82, 1.0),
        )
        # Parapet top coping + steel front safety rail
        acc_conc.add_quad(
            _pt_at(s0, 0.28, par_z),
            _pt_at(s1, 0.28, par_z),
            _pt_at(s1, 0.35, par_z),
            _pt_at(s0, 0.35, par_z),
            color=(0.92, 0.92, 0.94, 1.0),
        )
        acc_rail.add_box(
            0.5 * (_pt_at(s0, 0.30, par_z + 0.024) + _pt_at(s1, 0.30, par_z + 0.024)),
            seg_tan,
            seg_out,
            up_vec,
            seg_len * 0.5,
            0.006,
            0.005,
        )

        # Draped `Zaunfahnen` (Club Fence Banners) along ~62% of the parapet wall
        banner_group = (i // 5) % 3
        if banner_group in (0, 1) and not is_aisle:
            bz0, bz1 = 0.098, par_z - 0.008
            # Striped two-tone club fence banner (outer border + inner band)
            mid_z = bz0 + 0.62 * (bz1 - bz0)
            if banner_group == 0:
                acc_banner_prim.add_quad(
                    _pt_at(s0, 0.274, mid_z),
                    _pt_at(s1, 0.274, mid_z),
                    _pt_at(s1, 0.274, bz1),
                    _pt_at(s0, 0.274, bz1),
                    color=(0.94, 0.94, 0.94, 1.0),
                )
                acc_banner_sec.add_quad(
                    _pt_at(s0, 0.274, bz0),
                    _pt_at(s1, 0.274, bz0),
                    _pt_at(s1, 0.274, mid_z),
                    _pt_at(s0, 0.274, mid_z),
                    color=(0.96, 0.96, 0.96, 1.0),
                )
            else:
                acc_banner_sec.add_quad(
                    _pt_at(s0, 0.274, mid_z),
                    _pt_at(s1, 0.274, mid_z),
                    _pt_at(s1, 0.274, bz1),
                    _pt_at(s0, 0.274, bz1),
                    color=(0.95, 0.95, 0.95, 1.0),
                )
                acc_banner_prim.add_quad(
                    _pt_at(s0, 0.274, bz0),
                    _pt_at(s1, 0.274, bz0),
                    _pt_at(s1, 0.274, mid_z),
                    _pt_at(s0, 0.274, mid_z),
                    color=(0.88, 0.88, 0.88, 1.0),
                )

        # --- C) Stepped Lower Tier (`Unterrang`, 14 rows: `d = 0.35 .. 2.38`) ---
        d_low_start = 0.35
        step_d_low = 0.145
        z_low_base = 0.155
        step_z_low_0 = (0.475 * hs0) / lower_rows
        step_z_low_1 = (0.475 * hs1) / lower_rows

        for r in range(lower_rows):
            d0 = d_low_start + r * step_d_low
            d1 = d0 + step_d_low
            zr0_bot = z_low_base + r * step_z_low_0
            zr0_top = zr0_bot + step_z_low_0
            zr1_bot = z_low_base + r * step_z_low_1
            zr1_top = zr1_bot + step_z_low_1

            if is_vomitory and 4 <= r <= 8:
                # Glowing recessed Vomitory Portal (`Mundloch`)
                if r == 4:
                    v_top0 = z_low_base + 9 * step_z_low_0
                    v_top1 = z_low_base + 9 * step_z_low_1
                    v_d_back = d_low_start + 9 * step_d_low
                    # Glowing amber concourse backplate
                    acc_vomitory.add_quad(
                        _pt_at(s0, d0 + 0.08, zr0_bot),
                        _pt_at(s1, d0 + 0.08, zr1_bot),
                        _pt_at(s1, d0 + 0.08, v_top1 - 0.02),
                        _pt_at(s0, d0 + 0.08, v_top0 - 0.02),
                    )
                    # Concrete portal frame lintel + steel crush rail above vomitory
                    acc_conc.add_quad(
                        _pt_at(s0, d0, v_top0 - 0.022),
                        _pt_at(s1, d0, v_top1 - 0.022),
                        _pt_at(s1, v_d_back, v_top1),
                        _pt_at(s0, v_d_back, v_top0),
                        color=(0.82, 0.83, 0.86, 1.0),
                    )
                    acc_rail.add_box(
                        0.5 * (_pt_at(s0, v_d_back, v_top0 + 0.032) + _pt_at(s1, v_d_back, v_top1 + 0.032)),
                        seg_tan,
                        seg_out,
                        up_vec,
                        seg_len * 0.52,
                        0.007,
                        0.026,
                    )
                continue

            target_acc = acc_stairs if is_aisle else acc_conc
            shade = 0.88 + 0.08 * ((r % 2) - 0.5)
            step_col = (shade, shade, shade * 1.02, 1.0)
            # Riser (vertical face) + Tread (horizontal step)
            target_acc.add_quad(
                _pt_at(s0, d0, zr0_bot),
                _pt_at(s1, d0, zr1_bot),
                _pt_at(s1, d0, zr1_top),
                _pt_at(s0, d0, zr0_top),
                color=step_col,
            )
            target_acc.add_quad(
                _pt_at(s0, d0, zr0_top),
                _pt_at(s1, d0, zr1_top),
                _pt_at(s1, d1, zr1_top),
                _pt_at(s0, d1, zr0_top),
                color=step_col,
            )

            if is_aisle:
                # Yellow safety step nosing on concrete staircases (`Aufgänge`)
                acc_stair_edge.add_quad(
                    _pt_at(s0, d0 - 0.003, zr0_top - 0.008),
                    _pt_at(s1, d0 - 0.003, zr1_top - 0.008),
                    _pt_at(s1, d0 + 0.020, zr1_top + 0.001),
                    _pt_at(s0, d0 + 0.020, zr0_top + 0.001),
                )
                if r % 3 == 1:
                    # Central aisle handrail (`Wellenbrecher / Geländer`)
                    rail_c = 0.5 * (_pt_at(s0, d0 + 0.06, zr0_top + 0.036) + _pt_at(s1, d0 + 0.06, zr1_top + 0.036))
                    acc_rail.add_box(rail_c, seg_tan, seg_out, up_vec, 0.008, step_d_low * 1.35, 0.024)
            else:
                # Subtle club-mosaic seat backrests along step edges (visible between spectators)
                seat_acc = acc_seats_prim if ((i + r) % 4 != 0) else acc_seats_sec
                seat_v = 0.72 + 0.22 * rng.random()
                seat_c = 0.5 * (_pt_at(s0, d1 - 0.035, zr0_top + 0.022) + _pt_at(s1, d1 - 0.035, zr1_top + 0.022))
                seat_acc.add_box(
                    seat_c,
                    seg_tan,
                    seg_out,
                    up_vec,
                    seg_len * 0.44,
                    0.014,
                    0.020,
                    color=(seat_v, seat_v, seat_v, 1.0),
                )

                # Crush barriers (`Wellenbrecher`) every 5 rows
                if r in (4, 9) and (i % 4 == 1):
                    wb_c = 0.5 * (_pt_at(s0, d0 + 0.03, zr0_top + 0.040) + _pt_at(s1, d0 + 0.03, zr1_top + 0.040))
                    acc_rail.add_box(wb_c, seg_tan, seg_out, up_vec, seg_len * 0.42, 0.006, 0.026)

                # Dense 3D Spectator Crowd on Lower Tier!
                n_fans = max(2, int(round(seg_len / 0.095)))
                for f_idx in range(n_fans):
                    if rng.random() < 0.06:
                        continue  # Natural micro-breathing room so seats/rails peek through
                    u_f = (f_idx + 0.18 + 0.64 * rng.random()) / float(n_fans)
                    base_xy = _pt_at(s0, d0 + 0.075, zr0_top).lerp(_pt_at(s1, d0 + 0.075, zr1_top), u_f)
                    _add_spectator_3d(
                        rng=rng,
                        pos=base_xy,
                        tan=seg_tan,
                        out=seg_out,
                        up=up_vec,
                        zone=s0["zone"],
                        tier="lower",
                        row_idx=r,
                        seg_idx=i,
                        acc_prim=acc_crowd_prim,
                        acc_sec=acc_crowd_sec,
                        acc_neut=acc_crowd_neut,
                        acc_heads=acc_crowd_heads,
                    )

        # --- D) Mid-Tier VIP Skyboxes & Club LED Ribbon Fascia (`d = 2.38 .. 2.60`) ---
        d_vip = d_low_start + lower_rows * step_d_low
        z_vip_bot0 = z_low_base + lower_rows * step_z_low_0
        z_vip_bot1 = z_low_base + lower_rows * step_z_low_1
        z_vip_mid0 = z_vip_bot0 + 0.088 * hs0
        z_vip_mid1 = z_vip_bot1 + 0.088 * hs1
        z_vip_top0 = z_vip_mid0 + 0.064 * hs0
        z_vip_top1 = z_vip_mid1 + 0.064 * hs1

        # Warm glowing VIP hospitality glass bays framed by dark concrete mullions
        if i % 6 == 0:
            acc_conc_dark.add_quad(
                _pt_at(s0, d_vip, z_vip_bot0),
                _pt_at(s1, d_vip, z_vip_bot1),
                _pt_at(s1, d_vip, z_vip_mid1),
                _pt_at(s0, d_vip, z_vip_mid0),
            )
        else:
            acc_vip_glass.add_quad(
                _pt_at(s0, d_vip + 0.03, z_vip_bot0),
                _pt_at(s1, d_vip + 0.03, z_vip_bot1),
                _pt_at(s1, d_vip + 0.03, z_vip_mid1),
                _pt_at(s0, d_vip + 0.03, z_vip_mid0),
            )

        # Cantilevered Upper-Tier Balcony Concrete Ledge + Glowing Club LED Ribbon Fascia
        acc_conc.add_quad(
            _pt_at(s0, d_vip - 0.06, z_vip_mid0),
            _pt_at(s1, d_vip - 0.06, z_vip_mid1),
            _pt_at(s1, d_vip + 0.20, z_vip_mid1),
            _pt_at(s0, d_vip + 0.20, z_vip_mid0),
            color=(0.76, 0.77, 0.80, 1.0),
            two_sided=True,
        )
        fascia_acc = acc_led_prim if ((i // 4) % 3 != 2) else acc_led_sec
        fv = 0.88 if (i % 2 == 0) else 0.74
        fascia_acc.add_quad(
            _pt_at(s0, d_vip - 0.062, z_vip_mid0 + 0.006),
            _pt_at(s1, d_vip - 0.062, z_vip_mid1 + 0.006),
            _pt_at(s1, d_vip - 0.062, z_vip_top1 - 0.006),
            _pt_at(s0, d_vip - 0.062, z_vip_top0 - 0.006),
            color=(fv, fv, fv, 1.0),
        )
        acc_conc_dark.add_quad(
            _pt_at(s0, d_vip - 0.06, z_vip_top0),
            _pt_at(s1, d_vip - 0.06, z_vip_top1),
            _pt_at(s1, d_vip + 0.20, z_vip_top1),
            _pt_at(s0, d_vip + 0.20, z_vip_top0),
        )

        # --- E) Stepped Upper Tier (`Oberrang`, 12 steeper rows: `d = 2.58 .. 4.26`) ---
        d_up_start = d_vip + 0.20
        step_d_up = 0.140
        step_z_up_0 = (0.310 * hs0) / upper_rows
        step_z_up_1 = (0.310 * hs1) / upper_rows

        for r in range(upper_rows):
            d0 = d_up_start + r * step_d_up
            d1 = d0 + step_d_up
            zr0_bot = z_vip_top0 + r * step_z_up_0
            zr0_top = zr0_bot + step_z_up_0
            zr1_bot = z_vip_top1 + r * step_z_up_1
            zr1_top = zr1_bot + step_z_up_1

            if is_vomitory and 2 <= r <= 5:
                if r == 2:
                    vt0 = z_vip_top0 + 6 * step_z_up_0
                    vt1 = z_vip_top1 + 6 * step_z_up_1
                    acc_vomitory.add_quad(
                        _pt_at(s0, d0 + 0.06, zr0_bot),
                        _pt_at(s1, d0 + 0.06, zr1_bot),
                        _pt_at(s1, d0 + 0.06, vt1 - 0.015),
                        _pt_at(s0, d0 + 0.06, vt0 - 0.015),
                    )
                continue

            target_acc = acc_stairs if is_aisle else acc_conc
            shade_u = 0.80 + 0.06 * ((r % 2) - 0.5)
            u_col = (shade_u, shade_u, shade_u * 1.03, 1.0)
            target_acc.add_quad(_pt_at(s0, d0, zr0_bot), _pt_at(s1, d0, zr1_bot), _pt_at(s1, d0, zr1_top), _pt_at(s0, d0, zr0_top), color=u_col)
            target_acc.add_quad(_pt_at(s0, d0, zr0_top), _pt_at(s1, d0, zr1_top), _pt_at(s1, d1, zr1_top), _pt_at(s0, d1, zr0_top), color=u_col)

            if is_aisle:
                acc_stair_edge.add_quad(
                    _pt_at(s0, d0 - 0.003, zr0_top - 0.006),
                    _pt_at(s1, d0 - 0.003, zr1_top - 0.006),
                    _pt_at(s1, d0 + 0.018, zr1_top + 0.001),
                    _pt_at(s0, d0 + 0.018, zr0_top + 0.001),
                )
            else:
                n_fans_u = max(2, int(round(seg_len / 0.105)))
                for f_idx in range(n_fans_u):
                    if rng.random() < 0.10:
                        continue
                    u_f = (f_idx + 0.2 + 0.6 * rng.random()) / float(n_fans_u)
                    base_xy = _pt_at(s0, d0 + 0.072, zr0_top).lerp(_pt_at(s1, d0 + 0.072, zr1_top), u_f)
                    _add_spectator_3d(
                        rng=rng,
                        pos=base_xy,
                        tan=seg_tan,
                        out=seg_out,
                        up=up_vec,
                        zone=s0["zone"],
                        tier="upper",
                        row_idx=r,
                        seg_idx=i,
                        acc_prim=acc_crowd_prim,
                        acc_sec=acc_crowd_sec,
                        acc_neut=acc_crowd_neut,
                        acc_heads=acc_crowd_heads,
                    )

        # --- F) Rear Stadium Wall & Cantilevered Roof Canopy + Steel Trusses + Floodlight Gantry ---
        d_back = d_up_start + upper_rows * step_d_up
        z_back_bot0 = z_vip_top0 + upper_rows * step_z_up_0
        z_back_bot1 = z_vip_top1 + upper_rows * step_z_up_1
        z_roof_rear0 = z_back_bot0 + 0.085 * hs0
        z_roof_rear1 = z_back_bot1 + 0.085 * hs1
        z_roof_tip0 = z_roof_rear0 + 0.055 * hs0
        z_roof_tip1 = z_roof_rear1 + 0.055 * hs1

        d_roof_mid = 2.35
        d_roof_tip = 1.48

        # Dark rear shadow wall under the roof
        acc_conc_dark.add_quad(
            _pt_at(s0, d_back, z_back_bot0 - 0.05),
            _pt_at(s1, d_back, z_back_bot1 - 0.05),
            _pt_at(s1, d_back, z_roof_rear1),
            _pt_at(s0, d_back, z_roof_rear0),
            two_sided=True,
        )

        # Opaque rear roof deck (`d_back -> d_roof_mid`)
        z_roof_mid0 = z_roof_rear0 + 0.65 * (z_roof_tip0 - z_roof_rear0)
        z_roof_mid1 = z_roof_rear1 + 0.65 * (z_roof_tip1 - z_roof_rear1)
        acc_roof_deck.add_quad(
            _pt_at(s0, d_back + 0.15, z_roof_rear0),
            _pt_at(s1, d_back + 0.15, z_roof_rear1),
            _pt_at(s1, d_roof_mid, z_roof_mid1),
            _pt_at(s0, d_roof_mid, z_roof_mid0),
            two_sided=True,
        )

        # Translucent inner polycarbonate canopy strip (`d_roof_mid -> d_roof_tip`)
        acc_roof_poly.add_quad(
            _pt_at(s0, d_roof_mid, z_roof_mid0),
            _pt_at(s1, d_roof_mid, z_roof_mid1),
            _pt_at(s1, d_roof_tip, z_roof_tip1),
            _pt_at(s0, d_roof_tip, z_roof_tip0),
            two_sided=True,
        )

        # Bold Front Fascia Beam of Stadium Roof (`Stadiondach-Kante`)
        fascia_h = 0.032
        acc_roof_steel.add_quad(
            _pt_at(s0, d_roof_tip, z_roof_tip0 - fascia_h),
            _pt_at(s1, d_roof_tip, z_roof_tip1 - fascia_h),
            _pt_at(s1, d_roof_tip, z_roof_tip1 + 0.008),
            _pt_at(s0, d_roof_tip, z_roof_tip0 + 0.008),
            two_sided=True,
        )

        # Exposed Cantilever Steel Trusses + Roof Support Columns every 5 segments
        if i % 5 == 2:
            col_c = 0.5 * (_pt_at(s0, d_back - 0.04, 0.5 * (z_back_bot0 + z_roof_rear0)) + _pt_at(s1, d_back - 0.04, 0.5 * (z_back_bot1 + z_roof_rear1)))
            acc_roof_steel.add_box(col_c, seg_tan, seg_out, up_vec, 0.022, 0.028, 0.07 * hs0)

            p_rear = _pt_at(s0, d_back, z_roof_rear0 - 0.035)
            p_tip = _pt_at(s0, d_roof_tip + 0.04, z_roof_tip0 - 0.022)
            beam_dir = (p_tip - p_rear).normalized()
            beam_len = (p_tip - p_rear).length
            acc_roof_steel.add_box(0.5 * (p_rear + p_tip), seg_tan, beam_dir, up_vec, 0.016, beam_len * 0.5, 0.018)

            # Upper tension tie-rod above the roof lip (iconic Bundesliga stadium roof silhouette!)
            mast_top = _pt_at(s0, d_back - 0.10, z_roof_rear0 + 0.14 * hs0)
            acc_roof_steel.add_box(
                0.5 * (_pt_at(s0, d_back - 0.10, z_roof_rear0) + mast_top),
                seg_tan,
                seg_out,
                up_vec,
                0.018,
                0.020,
                0.075 * hs0,
            )
            rod_tip = _pt_at(s0, d_roof_tip + 0.22, z_roof_tip0 + 0.006)
            rod_dir = (rod_tip - mast_top).normalized()
            rod_len = (rod_tip - mast_top).length
            acc_roof_steel.add_box(0.5 * (mast_top + rod_tip), seg_tan, rod_dir, up_vec, 0.008, rod_len * 0.5, 0.008)

        # Glowing LED Floodlight Gantry Pods along the roof canopy edge (angled 32 deg toward pitch!)
        if i % 3 == 0:
            fl_c = 0.5 * (
                _pt_at(s0, d_roof_tip + 0.05, z_roof_tip0 - fascia_h - 0.016)
                + _pt_at(s1, d_roof_tip + 0.05, z_roof_tip1 - fascia_h - 0.016)
            )
            acc_led_frame.add_box(fl_c + seg_out * 0.018, seg_tan, seg_out, up_vec, seg_len * 0.44, 0.024, 0.020)
            fl_tilt_up = (up_vec * 0.84 - seg_out * 0.54).normalized()
            acc_floodlight.add_quad(
                fl_c - seg_tan * (seg_len * 0.40) - fl_tilt_up * 0.019,
                fl_c + seg_tan * (seg_len * 0.40) - fl_tilt_up * 0.019,
                fl_c + seg_tan * (seg_len * 0.40) + fl_tilt_up * 0.019,
                fl_c - seg_tan * (seg_len * 0.40) + fl_tilt_up * 0.019,
                two_sided=True,
            )

    # 5.4 Waving 3D Ultra `Blockfahnen` (Animated 100-Frame Keyframe Cycle in `field.blend`!)
    flag_objs_prim, flag_objs_sec, flag_pole_objs = _build_animated_blockfahnen(col, stations, mats, rng)

    # 5.5 Stadium Atmosphere Fill Lights (inside `stadium_tribunes` so tiers & roof trusses read crisply)
    light_objs = _create_stadium_lights(col)

    # Finalize merged mesh objects
    groups: Dict[str, List["bpy.types.Object"]] = {
        "architecture": [sky_obj],
        "primary": list(flag_objs_prim),
        "secondary": list(flag_objs_sec),
        "flags": list(flag_objs_prim) + list(flag_objs_sec),
        "crowd": [],
        "led": [],
        "lights": light_objs,
    }

    for acc in (
        acc_tarmac,
        acc_conc,
        acc_conc_dark,
        acc_stairs,
        acc_stair_edge,
        acc_rail,
        acc_vip_glass,
        acc_vomitory,
        acc_roof_deck,
        acc_roof_poly,
        acc_roof_steel,
        acc_floodlight,
        acc_led_frame,
    ):
        o = acc.build_object(col)
        if o:
            groups["architecture"].append(o)
    groups["architecture"].extend(flag_pole_objs)

    for acc, bucket in (
        (acc_led_prim, ("primary", "led")),
        (acc_led_sec, ("secondary", "led")),
        (acc_seats_prim, ("primary",)),
        (acc_seats_sec, ("secondary",)),
        (acc_banner_prim, ("primary",)),
        (acc_banner_sec, ("secondary",)),
        (acc_crowd_prim, ("primary", "crowd")),
        (acc_crowd_sec, ("secondary", "crowd")),
        (acc_crowd_neut, ("architecture", "crowd")),
        (acc_crowd_heads, ("architecture", "crowd")),
    ):
        o = acc.build_object(col)
        if o:
            for b in bucket:
                groups[b].append(o)

    return groups


def _add_spectator_3d(
    rng: random.Random,
    pos: Vector,
    tan: Vector,
    out: Vector,
    up: Vector,
    zone: str,
    tier: str,
    row_idx: int,
    seg_idx: int,
    acc_prim: MeshAccumulator,
    acc_sec: MeshAccumulator,
    acc_neut: MeshAccumulator,
    acc_heads: MeshAccumulator,
) -> None:
    """Adds a stylized 3D spectator (torso + head + optional cheering arms / overhead fan scarf)."""
    # Home Ultra concentration in North curve & lower rows
    if zone == "north" and tier == "lower":
        p_prim, p_sec = 0.54, 0.22
    elif tier == "lower":
        p_prim, p_sec = 0.44, 0.20
    else:
        p_prim, p_sec = 0.38, 0.18

    roll = rng.random()
    if roll < p_prim:
        torso_acc = acc_prim
        v = 0.68 + 0.32 * rng.random()
    elif roll < p_prim + p_sec:
        torso_acc = acc_sec
        v = 0.75 + 0.25 * rng.random()
    else:
        torso_acc = acc_neut
        v = 0.55 + 0.45 * rng.random()

    t_col = (v, v, v, 1.0)
    h_scale = 0.90 + 0.22 * rng.random()
    torso_h = 0.044 * h_scale
    torso_w = 0.033 * (0.92 + 0.18 * rng.random())
    torso_d = 0.021

    torso_center = pos + up * torso_h
    torso_acc.add_box(torso_center, tan, out, up, torso_w, torso_d, torso_h, color=t_col)

    # 3D Head / Hair cap
    hv = 0.58 + 0.42 * rng.random()
    head_r = 0.016 * h_scale
    head_center = pos + up * (2.0 * torso_h + head_r * 0.95)
    acc_heads.add_box(head_center, tan, out, up, head_r, head_r, head_r * 1.08, color=(hv, hv * 0.94, hv * 0.90, 1.0))

    # Cheering arms & stretched 2-handed overhead `Fanschals`!
    pose_roll = rng.random()
    scarf_chance = 0.14 if (tier == "lower" and row_idx <= 8) else 0.06
    if pose_roll < scarf_chance:
        # Raised arms + horizontal club scarf held above head!
        arm_h = 0.028 * h_scale
        for side_s in (-1.0, 1.0):
            arm_c = head_center + tan * (side_s * torso_w * 0.95) + up * (arm_h * 0.55)
            torso_acc.add_box(arm_c, tan, out, up, 0.008, 0.008, arm_h, color=t_col)
        scarf_top = head_center + up * (arm_h * 1.08)
        # Alternate two-color striped scarf!
        acc_prim.add_box(scarf_top - tan * 0.022, tan, out, up, 0.024, 0.005, 0.011, color=(0.92, 0.92, 0.92, 1.0))
        acc_sec.add_box(scarf_top + tan * 0.022, tan, out, up, 0.024, 0.005, 0.011, color=(0.96, 0.96, 0.96, 1.0))
    elif pose_roll < scarf_chance + 0.22:
        # Single or double raised cheering arm
        arm_h = 0.025 * h_scale
        arm_side = -1.0 if rng.random() < 0.5 else 1.0
        arm_c = head_center + tan * (arm_side * torso_w * 0.92) + up * (arm_h * 0.45)
        torso_acc.add_box(arm_c, tan, out, up, 0.008, 0.008, arm_h, color=t_col)
        if rng.random() < 0.45:
            arm_c2 = head_center - tan * (arm_side * torso_w * 0.92) + up * (arm_h * 0.45)
            torso_acc.add_box(arm_c2, tan, out, up, 0.008, 0.008, arm_h, color=t_col)


def _build_animated_blockfahnen(
    col: "bpy.types.Collection",
    stations: List[dict],
    mats: Dict[str, "bpy.types.Material"],
    rng: random.Random,
) -> Tuple[List["bpy.types.Object"], List["bpy.types.Object"], List["bpy.types.Object"]]:
    """
    Creates 18 3D cloth-rippled waving Ultra flags (`Blockfahnen` / `Schwenkfahnen`) across the
    North Curve, NW/SW Corners, West Gegengerade, and South Curve, complete with cyclic 100-frame
    keyframe animation (`25fps` = 4.0s loop) directly inside `field.blend`.
    """
    # Select station indices + row setbacks for rich coverage in BOTH `front_view` and `side_view`
    flag_specs = [
        # Visible prominently in `front_view` (North Curve X in [-4.2 .. +4.2]) + left edge of `side_view/home_side`
        (26, 0.58, 0.24, 0.36, 0.25, "checkered", -0.22),
        (34, 0.96, 0.36, 0.44, 0.30, "hoops", 0.26),
        (41, 0.52, 0.22, 0.34, 0.23, "diagonal", 0.18),
        (48, 1.18, 0.42, 0.50, 0.34, "bordered", -0.24),
        (55, 0.68, 0.27, 0.40, 0.27, "checkered", 0.20),
        (63, 1.02, 0.38, 0.44, 0.30, "hoops", -0.18),
        (70, 0.56, 0.24, 0.35, 0.24, "diagonal", 0.22),
        # NW Corner & West Gegengerade (prominent across `side_view/home_side` & `side_view/away_side`!)
        (80, 0.78, 0.31, 0.42, 0.28, "bordered", 0.20),
        (94, 0.62, 0.26, 0.38, 0.26, "checkered", -0.22),
        (106, 1.12, 0.42, 0.48, 0.32, "hoops", 0.24),
        (118, 0.72, 0.29, 0.40, 0.27, "diagonal", -0.18),
        (131, 1.04, 0.40, 0.46, 0.31, "bordered", 0.22),
        (143, 0.64, 0.27, 0.38, 0.26, "checkered", -0.20),
        (153, 0.92, 0.36, 0.42, 0.28, "hoops", 0.19),
        # SW Corner & South Stand (visible on right edge of `side_view/away_side`!)
        (164, 0.76, 0.30, 0.40, 0.28, "diagonal", -0.22),
        (178, 0.66, 0.26, 0.38, 0.26, "checkered", 0.20),
        (190, 1.02, 0.38, 0.44, 0.30, "bordered", -0.18),
        (202, 0.62, 0.25, 0.36, 0.24, "hoops", 0.22),
    ]

    prim_objs: List["bpy.types.Object"] = []
    sec_objs: List["bpy.types.Object"] = []
    pole_objs: List["bpy.types.Object"] = []

    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 100

    for f_i, (st_idx, d_off, z_off, fw, fh, pattern, tilt_rad) in enumerate(flag_specs):
        if st_idx >= len(stations):
            continue
        st = stations[st_idx]
        pivot = _pt_at(st, d_off, z_off * st["h_scale"])
        tan_v = st["tan"]
        out_v = st["out"]
        up_v = Vector((0.0, 0.0, 1.0))

        # Local object matrix aligned to stand tangent
        rot_mat = Matrix((tan_v, out_v, up_v)).transposed().to_4x4()
        rot_mat.translation = pivot

        pole_obj = _create_flag_pole_object(col, f"{STAD_PREFIX}FlagPole_{f_i:02d}", fh * 1.65, mats["flag_pole"], rot_mat, tilt_rad)
        pole_objs.append(pole_obj)

        # Build 2-material rippled cloth meshes parented to the animated pole!
        acc_p = MeshAccumulator(f"{STAD_PREFIX}Blockfahne_Prim_{f_i:02d}", mats["club_primary_cloth"])
        acc_s = MeshAccumulator(f"{STAD_PREFIX}Blockfahne_Sec_{f_i:02d}", mats["club_secondary_cloth"])

        nu, nv = 8, 5
        phase0 = f_i * 0.85
        for iu in range(nu):
            for iv in range(nv):
                u0, u1 = iu / float(nu), (iu + 1) / float(nu)
                v0, v1 = iv / float(nv), (iv + 1) / float(nv)

                def _flag_local(uu: float, vv: float) -> Vector:
                    x = uu * fw
                    z = fh * 0.45 + vv * fh
                    # Natural 3D sinusoidal cloth billow increasing away from pole (`uu`)
                    wave = uu * (0.042 * math.sin(uu * 5.2 + vv * 2.1 + phase0) + 0.018 * math.cos(vv * 4.0 - phase0))
                    sag = -0.035 * (uu ** 1.4)
                    return Vector((x, wave, z + sag))

                q00 = _flag_local(u0, v0)
                q10 = _flag_local(u1, v0)
                q11 = _flag_local(u1, v1)
                q01 = _flag_local(u0, v1)

                # Cloth fold shading variation
                fold_shade = 0.84 + 0.16 * math.cos((u0 + 0.5 / nu) * 5.2 + phase0)
                f_col = (fold_shade, fold_shade, fold_shade, 1.0)

                if pattern == "checkered":
                    is_prim = ((iu // 2 + iv) % 2 == 0)
                elif pattern == "hoops":
                    is_prim = (iv % 2 == 0)
                elif pattern == "diagonal":
                    is_prim = ((u0 + v0) < 0.98) and not (0.40 < (u0 + 0.6 * v0) < 0.68)
                else:  # bordered
                    is_prim = (0 < iu < nu - 1) and (0 < iv < nv - 1)

                target = acc_p if is_prim else acc_s
                target.add_quad(q00, q10, q11, q01, color=f_col, two_sided=True)

        op = acc_p.build_object(col, smooth=True)
        os_obj = acc_s.build_object(col, smooth=True)
        for fo in (op, os_obj):
            if fo is not None:
                fo.parent = pole_obj
                fo.matrix_parent_inverse = Matrix.Identity(4)
        if op is not None:
            prim_objs.append(op)
        if os_obj is not None:
            sec_objs.append(os_obj)

        # Insert seamless 100-frame cyclic wave keyframes (`frame 1 == frame 101`) in stand-local orientation!
        base_rot3 = rot_mat.to_3x3()
        amp_roll = 0.11 + 0.04 * (f_i % 3)
        amp_yaw = 0.10 + 0.03 * ((f_i + 1) % 3)
        freq = 2 if (f_i % 2 == 0) else 1
        for kf_frame in (1, 26, 51, 76, 101):
            theta = 2.0 * math.pi * freq * ((kf_frame - 1) / 100.0) + phase0
            local_eul = Matrix.Rotation(amp_yaw * math.cos(theta), 3, "Z") @ (
                Matrix.Rotation(tilt_rad + amp_roll * math.sin(theta), 3, "Y")
                @ Matrix.Rotation(-0.12 + 0.05 * math.cos(theta), 3, "X")
            )
            pole_obj.rotation_euler = (base_rot3 @ local_eul).to_euler()
            pole_obj.keyframe_insert(data_path="rotation_euler", frame=kf_frame)

    bpy.context.scene.frame_set(12)  # Dynamic mid-wave pose for static bake!
    return prim_objs, sec_objs, pole_objs


def _create_flag_pole_object(
    col: "bpy.types.Collection",
    name: str,
    height: float,
    mat: "bpy.types.Material",
    world_mat: Matrix,
    tilt_rad: float,
) -> "bpy.types.Object":
    acc = MeshAccumulator(name, mat)
    r = 0.006
    acc.add_box(
        Vector((0.0, 0.0, height * 0.5)),
        Vector((1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
        r,
        r,
        height * 0.5,
    )
    obj = acc.build_object(col)
    local_init = (Matrix.Rotation(tilt_rad, 3, "Y") @ Matrix.Rotation(-0.10, 3, "X")).to_4x4()
    obj.matrix_world = world_mat @ local_init
    return obj


def _create_stadium_lights(col: "bpy.types.Collection") -> List["bpy.types.Object"]:
    """Creates stadium floodlight fill lights scoped strictly to `stadium_tribunes`."""
    specs = [
        (f"{STAD_PREFIX}Light_NorthFill", "AREA", (0.0, -3.2, 2.35), (math.radians(-62.0), 0.0, 0.0), 65.0, (0.94, 0.97, 1.0), 6.0),
        (f"{STAD_PREFIX}Light_WestFill", "AREA", (-1.5, 0.0, 2.65), (math.radians(62.0), 0.0, math.radians(90.0)), 85.0, (0.94, 0.97, 1.0), 8.0),
        (f"{STAD_PREFIX}Light_SouthFill", "AREA", (0.0, 3.2, 2.35), (math.radians(62.0), 0.0, 0.0), 55.0, (0.94, 0.97, 1.0), 6.0),
        (f"{STAD_PREFIX}Light_RimWarm", "SUN", (4.0, 4.0, 3.0), (math.radians(52.0), math.radians(18.0), math.radians(135.0)), 1.35, (1.0, 0.95, 0.88), 1.0),
    ]
    out: List["bpy.types.Object"] = []
    for name, ltype, loc, rot, energy, color, size in specs:
        ld = bpy.data.lights.new(name=name, type=ltype)
        ld.energy = energy
        ld.color = color
        if hasattr(ld, "size"):
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = rot
        col.objects.link(lo)
        out.append(lo)
    return out


# ==============================================================================
# 6. MULTI-LAYER 2560x1440 RGBA BAKING (HOLDOUT 3D Z-OCCLUSION)
# ==============================================================================


def _make_holdout_mat() -> "bpy.types.Material":
    mat = bpy.data.materials.new(f"{STAD_PREFIX}TMP_Holdout")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    ho = nt.nodes.new("ShaderNodeHoldout")
    nt.links.new(ho.outputs["Holdout"], out.inputs["Surface"])
    return mat


def _make_vcol_mask_mat() -> "bpy.types.Material":
    """Emits vertex tonal variation `Col` with `Alpha = 1.0` so masks carry both clean coverage & 3D fan/fold texture."""
    mat = bpy.data.materials.new(f"{STAD_PREFIX}TMP_MaskEmit")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emi = nt.nodes.new("ShaderNodeEmission")
    emi.inputs["Strength"].default_value = 1.0
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Col"
    nt.links.new(attr.outputs["Color"], emi.inputs["Color"])
    nt.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    return mat


def bake_stadium_layers(
    groups: Dict[str, List["bpy.types.Object"]],
    backgrounds_dir: Path,
    res_w: int = 2560,
    res_h: int = 1440,
) -> Dict[str, Dict[str, str]]:
    """
    Renders pixel-aligned 2560x1440 RGBA layers through the exact `field.blend` cameras:
      - `front_view` -> `Kamera`
      - `side_view/home_side` -> `Kamera.003`
      - `side_view/away_side` -> symmetric camera mirroring `Kamera.003` (`Y = +2.75`), removed immediately after render.
    """
    sc = bpy.context.scene

    # Save scene & object render state
    orig_cam = sc.camera
    orig_res_x, orig_res_y, orig_pct = sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage
    orig_film = sc.render.film_transparent
    orig_view_transform = sc.view_settings.view_transform
    orig_look = sc.view_settings.look
    orig_exp = sc.view_settings.exposure
    orig_gamma = sc.view_settings.gamma
    orig_filepath = sc.render.filepath
    orig_color_mode = sc.render.image_settings.color_mode
    orig_file_format = sc.render.image_settings.file_format

    col_field = bpy.data.collections.get("field")
    col_goals = bpy.data.collections.get("goals")
    orig_col_hide = {
        "field": col_field.hide_render if col_field else True,
        "goals": col_goals.hide_render if col_goals else False,
    }
    orig_obj_hide = {o.name: o.hide_render for o in bpy.data.objects}

    # Create temporary symmetric camera for `side_view/away_side` matching `Kamera.003` 1:1
    cam_front = bpy.data.objects["Kamera"]
    cam_side_home = bpy.data.objects["Kamera.003"]
    away_cam_data = cam_side_home.data.copy()
    away_cam_data.name = f"{STAD_PREFIX}TMP_CamAwayData"
    cam_side_away = bpy.data.objects.new(f"{STAD_PREFIX}TMP_CamAway", away_cam_data)
    cam_side_away.location = (cam_side_home.location.x, -cam_side_home.location.y, cam_side_home.location.z)
    cam_side_away.rotation_euler = tuple(cam_side_home.rotation_euler)
    cam_side_away.scale = tuple(cam_side_home.scale)
    sc.collection.objects.link(cam_side_away)

    mat_holdout = _make_holdout_mat()
    mat_mask_emit = _make_vcol_mask_mat()

    all_stad_meshes = [
        o for o in bpy.data.collections[COLLECTION_NAME].objects if o.type == "MESH"
    ]
    saved_slots = {
        o.name: [s.material for s in o.material_slots] for o in all_stad_meshes
    }

    written_manifest: Dict[str, Dict[str, str]] = {}

    try:
        # Hide pitch, goals, and legacy adboards so ONLY `stadium_tribunes` renders into RGBA layers
        if col_field:
            col_field.hide_render = True
        if col_goals:
            col_goals.hide_render = True
        for o in bpy.data.objects:
            if not o.name.startswith(STAD_PREFIX) and o.type in ("MESH", "EMPTY"):
                o.hide_render = True

        sc.render.resolution_x = int(res_w)
        sc.render.resolution_y = int(res_h)
        sc.render.resolution_percentage = 100
        sc.render.film_transparent = True
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGBA"

        views_to_bake = [
            ("front_view", cam_front, backgrounds_dir / "front_view" / "stadium_layers"),
            ("side_view_home", cam_side_home, backgrounds_dir / "side_view" / "home_side" / "stadium_layers"),
            ("side_view_away", cam_side_away, backgrounds_dir / "side_view" / "away_side" / "stadium_layers"),
        ]

        for view_key, cam_obj, out_dir in views_to_bake:
            out_dir.mkdir(parents=True, exist_ok=True)
            sc.camera = cam_obj
            written_manifest[view_key] = {}

            # 1. `tribune_base.png` (AgX view transform, full EEVEE lighting & shadows)
            for o in all_stad_meshes:
                for idx, orig_m in enumerate(saved_slots[o.name]):
                    o.material_slots[idx].material = orig_m
            sc.view_settings.view_transform = orig_view_transform
            sc.view_settings.look = orig_look
            sc.view_settings.exposure = orig_exp
            sc.view_settings.gamma = orig_gamma

            base_out = out_dir / "tribune_base.png"
            sc.render.filepath = str(base_out)
            bpy.ops.render.render(write_still=True)
            written_manifest[view_key]["tribune_base"] = str(base_out)

            # 2..6. 3D Holdout-Occluded Mask Passes (`Standard` view transform for exact [0..1] linearity)
            sc.view_settings.view_transform = "Standard"
            sc.view_settings.look = "None"
            sc.view_settings.exposure = 0.0
            sc.view_settings.gamma = 1.0

            mask_passes = [
                ("tribune_mask_primary", set(groups["primary"])),
                ("tribune_mask_secondary", set(groups["secondary"])),
                ("tribune_mask_flags", set(groups["flags"])),
                ("tribune_mask_crowd", set(groups["crowd"])),
                ("tribune_mask_led", set(groups["led"])),
            ]
            # Sky backdrop should be hidden during mask passes so background outside target geometry has Alpha = 0
            sky_o = bpy.data.objects.get(f"{STAD_PREFIX}SkyBackdrop")
            if sky_o:
                sky_o.hide_render = True

            for pass_name, target_set in mask_passes:
                for o in all_stad_meshes:
                    if o == sky_o:
                        continue
                    rep_mat = mat_mask_emit if (o in target_set) else mat_holdout
                    for idx in range(len(o.material_slots)):
                        o.material_slots[idx].material = rep_mat

                mask_out = out_dir / f"{pass_name}.png"
                sc.render.filepath = str(mask_out)
                bpy.ops.render.render(write_still=True)
                written_manifest[view_key][pass_name] = str(mask_out)

            if sky_o:
                sky_o.hide_render = False

    finally:
        # Restore original stadium materials
        for o in all_stad_meshes:
            for idx, orig_m in enumerate(saved_slots[o.name]):
                o.material_slots[idx].material = orig_m

        # Remove temporary camera & helper mask materials
        bpy.data.objects.remove(cam_side_away, do_unlink=True)
        bpy.data.cameras.remove(away_cam_data)
        bpy.data.materials.remove(mat_holdout)
        bpy.data.materials.remove(mat_mask_emit)

        # Restore original scene settings & hide_render flags 100%
        if col_field:
            col_field.hide_render = orig_col_hide["field"]
        if col_goals:
            col_goals.hide_render = orig_col_hide["goals"]
        for o_name, h_val in orig_obj_hide.items():
            o_ref = bpy.data.objects.get(o_name)
            if o_ref is not None:
                o_ref.hide_render = h_val

        # Keep stadium_tribunes hidden in default pitch-only renders? No, keep stadium_tribunes visible in viewport
        # and renderable in field.blend while preserving every protected object's exact hide_render state!
        sc.camera = orig_cam
        sc.render.resolution_x = orig_res_x
        sc.render.resolution_y = orig_res_y
        sc.render.resolution_percentage = orig_pct
        sc.render.film_transparent = orig_film
        sc.view_settings.view_transform = orig_view_transform
        sc.view_settings.look = orig_look
        sc.view_settings.exposure = orig_exp
        sc.view_settings.gamma = orig_gamma
        sc.render.filepath = orig_filepath
        sc.render.image_settings.color_mode = orig_color_mode
        sc.render.image_settings.file_format = orig_file_format

    return written_manifest


# ==============================================================================
# 7. CLI ENTRY POINT
# ==============================================================================


def main() -> int:
    if bpy is None:
        raise RuntimeError("This script must be executed inside Blender (`blender -b field.blend -P ...`).")

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build 3D stadium stands in field.blend and bake RGBA passes.")
    parser.add_argument("--no-save", action="store_true", help="Do not save field.blend after building.")
    parser.add_argument("--no-bake", action="store_true", help="Skip 2560x1440 RGBA layer baking.")
    parser.add_argument("--backgrounds-dir", default=str(REPO_ROOT / "assets" / "backgrounds"))
    args = parser.parse_args(argv)

    anchors_path = REPO_ROOT / "config" / "pitch_anchors.json"
    anchors_sha_before = hashlib.sha256(anchors_path.read_bytes()).hexdigest() if anchors_path.is_file() else None

    protected_before = snapshot_protected_state()
    print(f"[STADIUM] Snapshotted {len(protected_before)} protected cameras/pitch/goal objects.", flush=True)

    clean_existing_stadium()
    col = ensure_stadium_collection()
    mats = create_stadium_materials()
    groups = build_stadium_geometry(col, mats)

    total_verts = sum(len(o.data.vertices) for o in col.objects if o.type == "MESH")
    print(
        f"[STADIUM] Built '{COLLECTION_NAME}' with {len(col.objects)} objects and {total_verts:,} vertices.",
        flush=True,
    )

    # Verify camera & pitch invariance BEFORE baking and BEFORE saving!
    assert_protected_invariance(protected_before)

    manifest = {}
    if not args.no_bake:
        bg_dir = Path(args.backgrounds_dir)
        manifest = bake_stadium_layers(groups, bg_dir, res_w=2560, res_h=1440)
        print("[STADIUM] Baked 2560x1440 RGBA passes:", json.dumps(manifest, indent=2), flush=True)

    # Re-verify invariance after baking & state restoration, then save `blender/field.blend`
    assert_protected_invariance(protected_before)

    if not args.no_save and bpy.data.filepath:
        bpy.ops.wm.save_mainfile()
        print(f"[STADIUM] Saved updated blend file: {bpy.data.filepath}", flush=True)

    if anchors_sha_before is not None:
        anchors_sha_after = hashlib.sha256(anchors_path.read_bytes()).hexdigest()
        if anchors_sha_before != anchors_sha_after:
            raise RuntimeError("pitch_anchors.json changed unexpectedly!")

    print("[STADIUM][SUCCESS] Camera & Homography Invariance 100% verified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
