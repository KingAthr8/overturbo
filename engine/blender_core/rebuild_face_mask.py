"""Rebuild HRN_Master_MASK: mesh-edge distance mask + controllable face projection.

- Backs up player.blend first.
- Bakes per-vertex attribute 'face_edge_dist' (0 at mask mesh edge -> 1 deepest inside, 3D distance).
- Replaces the old fixed UV ellipse (+ jaw taper) with: Attribute -> smoothstep feather.
- Adds UV warp before the face texture: width/height scale + edge expansion (only lower face).
- Exposes labelled Value nodes: face_edge_feather, face_width, face_height, face_edge_expand.
"""
import bpy, shutil, os
import numpy as np

BLEND = bpy.data.filepath
BACKUP = os.path.join(os.path.dirname(BLEND), "player_pre_face_mask_v2_backup.blend")
if not os.path.exists(BACKUP):
    shutil.copy2(BLEND, BACKUP)
    print("[BACKUP]", BACKUP)

DEFAULTS = {"face_edge_feather": 0.10, "face_width": 1.0, "face_height": 1.0, "face_edge_expand": 0.22}
RX, RY = 0.155, 0.215          # half extents of mask island in UV (measured)
LOWER_FROM, LOWER_TO = 0.25, -0.50  # ny range over which edge expansion fades in (0 at eyes, 1 below mouth)

mat = bpy.data.materials["HRN_Master_MASK"]
obj = bpy.data.objects["Player_01"]
me = obj.data
slot = [i for i, s in enumerate(obj.material_slots) if s.material == mat][0]

# ---------------------------------------------------------------- 1. bake attribute
from collections import Counter
ec = Counter()
mask_verts = set()
for p in me.polygons:
    if p.material_index != slot:
        continue
    vs = list(p.vertices)
    mask_verts.update(vs)
    for a, b in zip(vs, vs[1:] + vs[:1]):
        ec[tuple(sorted((a, b)))] += 1
bnd = [k for k, c in ec.items() if c == 1]
co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
A = co[[a for a, _ in bnd]]; B = co[[b for _, b in bnd]]; AB = B - A
mv = np.array(sorted(mask_verts)); P = co[mv]
t = np.clip(((P[:, None] - A[None]) * AB[None]).sum(-1) / np.maximum((AB ** 2).sum(-1), 1e-12)[None], 0, 1)
dist = np.linalg.norm(P[:, None] - (A[None] + t[..., None] * AB[None]), axis=-1).min(1)
dist_n = dist / dist.max()
vals = np.zeros(len(me.vertices), dtype=np.float32); vals[mv] = dist_n
attr = me.attributes.get("face_edge_dist") or me.attributes.new("face_edge_dist", "FLOAT", "POINT")
attr.data.foreach_set("value", vals)
print(f"[ATTR] face_edge_dist on {len(mv)} verts, {len(bnd)} boundary edges, max 3D dist {dist.max():.4f}")

# ---------------------------------------------------------------- 2. node rebuild
nt = mat.node_tree; N = nt.nodes; L = nt.links
for name in ("UV_Jaw_Taper", "UV_Norm_X", "UV_Norm_Y", "UV_Norm_Vec", "UV_Ellipse_Radius", "UV_Edge_Feather"):
    if name in N: N.remove(N[name])
for name in [n.name for n in N if n.name.startswith("FP_")]:
    N.remove(N[name])

tex = N["Bildtexturen"]; uvc = N["UV_Coord"]; cen = N["UV_Center_Offset"]; sep = N["UV_Offset_XY"]
mul = N["Mask_Alpha_Multiply"]
x0, y0 = cen.location.x, cen.location.y - 500

def node(t, name, label=None, loc=(0, 0), **kw):
    n = N.new(t); n.name = "FP_" + name; n.label = label or name; n.location = (x0 + loc[0], y0 + loc[1])
    for k, v in kw.items(): setattr(n, k, v)
    return n
def val(name, v, loc):
    n = node("ShaderNodeValue", name, name, loc); n.outputs[0].default_value = v
    n.name = name  # stable name for apply_face overrides
    return n
def math(op, name, a, b=None, loc=(0, 0), c=None):
    n = node("ShaderNodeMath", name, loc=loc, operation=op)
    for i, s in enumerate((a, b, c)):
        if s is None: continue
        if isinstance(s, (int, float)): n.inputs[i].default_value = s
        else: L.new(s, n.inputs[i])
    return n.outputs[0]

v_feather = val("face_edge_feather", DEFAULTS["face_edge_feather"], (-200, -700))
v_width = val("face_width", DEFAULTS["face_width"], (-200, -100))
v_height = val("face_height", DEFAULTS["face_height"], (-200, -200))
v_expand = val("face_edge_expand", DEFAULTS["face_edge_expand"], (-200, -300))

# --- mask: attribute -> smoothstep(0..feather)
at = node("ShaderNodeAttribute", "edge_dist", "face_edge_dist", (0, -800)); at.attribute_name = "face_edge_dist"; at.attribute_type = "GEOMETRY"
mr = node("ShaderNodeMapRange", "edge_feather", "Edge Feather (smoothstep)", (250, -800), interpolation_type="SMOOTHSTEP", clamp=True)
L.new(at.outputs["Fac"], mr.inputs["Value"])
mr.inputs["From Min"].default_value = 0.0
L.new(v_feather.outputs[0], mr.inputs["From Max"])
mr.inputs["To Min"].default_value = 0.0; mr.inputs["To Max"].default_value = 1.0
L.new(mr.outputs["Result"], mul.inputs[0])

# --- uv warp
X, Y = sep.outputs["X"], sep.outputs["Y"]
nx = math("DIVIDE", "nx", X, RX, (200, 0)); ny = math("DIVIDE", "ny", Y, RY, (200, -100))
n2 = math("ADD", "n2", math("MULTIPLY", "nx2", nx, nx, (400, 0)), math("MULTIPLY", "ny2", ny, ny, (400, -100)), (600, -50))
n4 = math("MULTIPLY", "n4", n2, n2, (800, -50))
lw = node("ShaderNodeMapRange", "lower_weight", "Lower-Face Weight", (400, -300), interpolation_type="SMOOTHSTEP", clamp=True)
L.new(ny, lw.inputs["Value"]); lw.inputs["From Min"].default_value = LOWER_FROM; lw.inputs["From Max"].default_value = LOWER_TO
lw.inputs["To Min"].default_value = 0.0; lw.inputs["To Max"].default_value = 1.0
f = math("MULTIPLY_ADD", "expand_factor", math("MULTIPLY", "n4_lower", n4, lw.outputs["Result"], (1000, -100)), v_expand.outputs[0], (1200, -100), c=1.0)
ux = math("MULTIPLY", "ux", math("DIVIDE", "x_w", X, v_width.outputs[0], (1000, 100)), f, (1400, 50))
uy = math("MULTIPLY", "uy", math("DIVIDE", "y_h", Y, v_height.outputs[0], (1000, 0)), f, (1400, -50))
cmb = node("ShaderNodeCombineXYZ", "uv_local", loc=(1600, 0)); L.new(ux, cmb.inputs["X"]); L.new(uy, cmb.inputs["Y"])
add = node("ShaderNodeVectorMath", "uv_tex", "UV + Face Center", (1800, 0), operation="ADD")
L.new(cmb.outputs[0], add.inputs[0]); add.inputs[1].default_value = cen.inputs[1].default_value
for lk in list(tex.inputs["Vector"].links): L.remove(lk)
L.new(add.outputs[0], tex.inputs["Vector"])

print("[NODES] rebuilt. Links into texture:", [l.from_node.name for l in tex.inputs["Vector"].links])
bpy.ops.wm.save_mainfile()
print("[SAVED]", BLEND)
