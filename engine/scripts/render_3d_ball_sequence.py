import bpy
import os
import math

print("\n" + "="*70)
print("RENDERING 30-FRAME 3D BALL ROTATION SEQUENCE UNDER 4-MAST STADIUM LIGHTS")
print("="*70)

scene = bpy.context.scene

# 1. Get and clean ball object
ball = bpy.data.objects.get('ball')
if not ball:
    raise RuntimeError("Object 'ball' not found in player.blend")

ball.animation_data_clear()
ball.constraints.clear()
ball.parent = None
ball.matrix_parent_inverse.identity()
ball.delta_location = (0.0, 0.0, 0.0)
ball.location = (0.0, 0.0, 1.0)
ball.rotation_mode = 'XYZ'
ball.rotation_euler = (0.0, 0.0, 0.0)
ball.hide_render = False
ball.hide_viewport = False

# Enable props collection in view layer
props_col = bpy.data.collections.get('props')
if props_col:
    props_col.hide_render = False
    props_col.hide_viewport = False

def enable_in_view_layer(layer_col):
    layer_col.exclude = False
    for child in layer_col.children:
        enable_in_view_layer(child)

enable_in_view_layer(bpy.context.view_layer.layer_collection)

# Hide character rig and meshes
for obj in bpy.data.objects:
    if obj != ball and obj.type in ('MESH', 'ARMATURE'):
        obj.hide_render = True

# 2. Material Tuning (High-End Synthetic Leather Football)
mat_white = bpy.data.materials.get('White')
if mat_white and mat_white.node_tree:
    bsdf = mat_white.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Roughness'].default_value = 0.32
        if 'Specular IOR Level' in bsdf.inputs:
            bsdf.inputs['Specular IOR Level'].default_value = 0.55
        elif 'Specular' in bsdf.inputs:
            bsdf.inputs['Specular'].default_value = 0.55

mat_black = bpy.data.materials.get('Black')
if mat_black and mat_black.node_tree:
    bsdf = mat_black.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Roughness'].default_value = 0.32
        if 'Specular IOR Level' in bsdf.inputs:
            bsdf.inputs['Specular IOR Level'].default_value = 0.55
        elif 'Specular' in bsdf.inputs:
            bsdf.inputs['Specular'].default_value = 0.55

# 3. Setup Orthographic Camera calibrated to 1014px diameter on 1024x1024 canvas
# Ball mesh diameter is 0.3432m
# Desired diameter: 1014 / 1024 * ortho_scale = 0.3432 -> ortho_scale = 0.3432 * 1024 / 1014 = 0.34658m
cam_data = bpy.data.cameras.new("BallOrthoCam")
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 0.3432 * (1024.0 / 1014.0)
cam_obj = bpy.data.objects.new("BallOrthoCamObj", cam_data)
scene.collection.objects.link(cam_obj)

# Front view with authentic stadium broadcast elevation pitch (~20-24 deg down from zenith)
cam_obj.location = (0.0, -2.0, 1.7)
cam_obj.rotation_euler = (math.radians(70.0), 0.0, 0.0)
scene.camera = cam_obj

# 4. Render Settings
scene.render.resolution_x = 1024
scene.render.resolution_y = 1024
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'

# EEVEE sample settings (fast and crisp)
if hasattr(scene, "eevee"):
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32

out_dir = os.path.abspath("assets/props/ball/anim")
os.makedirs(out_dir, exist_ok=True)

# 5. Render 30 Frames (1 to 30) for seamless 360 degree loop
total_frames = 30
for f_idx in range(total_frames):
    fn = f_idx + 1
    # Normalized loop progress p in [0, 1)
    p = f_idx / float(total_frames)
    rad = p * 2.0 * math.pi
    
    # 3D rotational vector:
    # Forward roll (X-axis: 1 full turn) combined with pitch-angle roll (Z-axis: 1 full turn)
    ball.rotation_euler = (rad, 0.0, rad)
    bpy.context.view_layer.update()
    
    fp = os.path.join(out_dir, f"{fn:04d}.png")
    scene.render.filepath = fp
    bpy.ops.render.render(write_still=True)
    if fn % 5 == 0 or fn == 1 or fn == total_frames:
        print(f"  [RENDER] Frame {fn:02d}/{total_frames} ({math.degrees(rad):.1f} deg) -> {fp}")

print("="*70)
print(f"[SUCCESS] 30-frame 3D ball rotation sequence saved in: {out_dir}")
print("="*70 + "\n")
