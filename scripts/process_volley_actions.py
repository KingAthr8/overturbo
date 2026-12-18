"""Reproducible headless Blender 5.0 script to clean, align, idle-blend & X-mirror
`volley_l_IN_PLACE_remap` into production `volley_l` and `volley_r` actions in `player.blend`.

Usage:
    blender --background blender/player.blend --python scripts/process_volley_actions.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.blender_core.action_factory import project_action_anchors

SOURCE_ACTION_CANDIDATES = ("volley_l_IN_PLACE_remap", "volley_l.IN_PLACE_remap")
IDLE_ACTION_NAME = "idle"
REF_KICK_ACTION_NAME = "powershot_l"
OUT_LEFT_NAME = "volley_l"
OUT_RIGHT_NAME = "volley_r"

SPEED_SCALE = 2.0           # 60fps Rokoko source -> 30fps realtime (2.0x time-scale)
BLEND_IN_FRAMES = 4         # frames 1..4 smooth cosine blend from idle
BLEND_OUT_START_FRAME = 24  # start smooth cosine blend back into idle at frame 24
TARGET_FRAME_END = 32       # trim action to 1..32 (~1.067s at 30fps; 8-frame blend-out 24..32)
TARGET_CONTACT_FRAME = 15   # verified Matanovic 0015.webp strike contact frame (0.500s at 30fps)


def _get_action_fcurves(act):
    if act is None:
        return []
    if hasattr(act, "layers") and act.layers and hasattr(act, "slots") and act.slots:
        bag = act.layers[0].strips[0].channelbag(act.slots[0])
        if bag is not None:
            return bag.fcurves
    if hasattr(act, "fcurves"):
        return act.fcurves
    return []


def _ensure_action_channelbag(act, template_slot_name: str = "rig"):
    """Ensure Blender 5.x layered action has a layer, strip, slot, and channelbag."""
    if hasattr(act, "layers"):
        if not act.slots:
            act.slots.new(id_type="OBJECT", name=template_slot_name)
        slot = act.slots[0]
        if not act.layers:
            layer = act.layers.new(name="Layer")
        else:
            layer = act.layers[0]
        if not layer.strips:
            strip = layer.strips.new(type="KEYFRAME")
        else:
            strip = layer.strips[0]
        bag = strip.channelbag(slot, ensure=True)
        return bag.fcurves
    return act.fcurves


def _assign_action(rig, act):
    rig.animation_data_create()
    rig.animation_data.action = act
    if hasattr(act, "slots") and act.slots:
        try:
            rig.animation_data.action_slot = act.slots[0]
        except Exception:
            pass


def _swap_lr_data_path(dp: str) -> str:
    if '.l"]' in dp:
        return dp.replace('.l"]', '.r"]')
    if '.r"]' in dp:
        return dp.replace('.r"]', '.l"]')
    return dp


def _mirror_sign(data_path: str, array_index: int) -> float:
    prop = data_path.split(".")[-1]
    if prop == "location":
        return -1.0 if array_index == 0 else 1.0
    if prop == "rotation_euler":
        return -1.0 if array_index in (1, 2) else 1.0
    if prop == "rotation_quaternion":
        return -1.0 if array_index in (2, 3) else 1.0
    return 1.0


def _cosine_ease(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return 0.5 * (1.0 - math.cos(math.pi * u))


def _bake_sampled_action(
    name: str,
    curve_samples: dict[tuple[str, int], list[tuple[int, float]]],
    slot_name: str = "rig",
):
    old = bpy.data.actions.get(name)
    if old is not None:
        bpy.data.actions.remove(old, do_unlink=True)
    act = bpy.data.actions.new(name=name)
    act.use_fake_user = True
    fcurves = _ensure_action_channelbag(act, template_slot_name=slot_name)
    for (dp, idx), pts in curve_samples.items():
        fc = fcurves.new(data_path=dp, index=idx)
        fc.keyframe_points.add(len(pts))
        for k_i, (fr, val) in enumerate(pts):
            kp = fc.keyframe_points[k_i]
            kp.co = (float(fr), float(val))
            kp.interpolation = "LINEAR"
        fc.update()
    return act


def main():
    rig = bpy.data.objects.get("rig") or next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if rig is None:
        raise RuntimeError("No armature object found in player.blend")

    src_act = None
    for cand in SOURCE_ACTION_CANDIDATES:
        src_act = bpy.data.actions.get(cand)
        if src_act is not None:
            break
    if src_act is None:
        raise RuntimeError(f"None of {SOURCE_ACTION_CANDIDATES} found in player.blend")

    idle_act = bpy.data.actions.get(IDLE_ACTION_NAME)
    ref_act = bpy.data.actions.get(REF_KICK_ACTION_NAME)
    if idle_act is None:
        raise RuntimeError("Missing 'idle' action in player.blend")

    src_fcs = list(_get_action_fcurves(src_act))
    idle_fcs_map = {(fc.data_path, fc.array_index): fc for fc in _get_action_fcurves(idle_act)}

    # 1. Detect trim range (skip T-pose on frame 0/1; end at landing/balance around 65-70)
    _assign_action(rig, src_act)
    scene = bpy.context.scene
    src_end_max = int(round(src_act.frame_range[1]))

    # Find first frame where root/foot moves away from T-pose (frame 1)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    fl_tpose = (rig.matrix_world @ rig.pose.bones["c_foot_fk.l"].head).copy()

    trim_start = 2
    for f in range(1, min(15, src_end_max)):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        fl = rig.matrix_world @ rig.pose.bones["c_foot_fk.l"].head
        if (fl - fl_tpose).length > 0.05:
            trim_start = f
            break

    # Find contact frame (peak forward -Y extension of left kicking foot in frames 30..50)
    # and landing/balance end frame (lowest Z of kicking foot in frames 62..72)
    best_contact_src = 42
    best_forward_y = 1e9
    best_end_src = 68
    best_land_z = 1e9
    contact_foot_vec = Vector((0.0, -1.0, 0.0))

    for f in range(trim_start, min(76, src_end_max + 1)):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        fl = rig.matrix_world @ rig.pose.bones["c_foot_fk.l"].head
        rt = rig.matrix_world @ rig.pose.bones["c_root_master.x"].head
        if 32 <= f <= 48 and fl.y < best_forward_y:
            best_forward_y = fl.y
            best_contact_src = f
            contact_foot_vec = Vector((fl.x - rt.x, fl.y - rt.y, 0.0))
        if 62 <= f <= 72 and fl.z < best_land_z:
            best_land_z = fl.z
            best_end_src = f

    total_frames = TARGET_FRAME_END
    trim_end = trim_start + int(round((total_frames - 1) * SPEED_SCALE))
    contact_frame = TARGET_CONTACT_FRAME

    # 2. Measure canonical kick forward angle from powershot_l (at follow-through frame 16)
    ref_vec = Vector((0.0, -1.0, 0.0))
    if ref_act is not None:
        _assign_action(rig, ref_act)
        scene.frame_set(16)
        bpy.context.view_layer.update()
        ps_fl = rig.matrix_world @ rig.pose.bones["c_foot_fk.l"].head
        ps_rt = rig.matrix_world @ rig.pose.bones["c_root_master.x"].head
        ref_vec = Vector((ps_fl.x - ps_rt.x, ps_fl.y - ps_rt.y, 0.0))

    ang_ref = math.atan2(ref_vec.y, ref_vec.x)
    ang_cur = math.atan2(contact_foot_vec.y, contact_foot_vec.x)
    z_delta_rad = ang_ref - ang_cur
    # Normalize to [-pi, pi]
    while z_delta_rad > math.pi:
        z_delta_rad -= 2.0 * math.pi
    while z_delta_rad < -math.pi:
        z_delta_rad += 2.0 * math.pi

    # 3. Sample all curves on frames 1..total_frames with Z-rotation alignment on c_root_master.x
    #    and smooth cosine blends into/out of `idle` frame 1 (HUB_IDLE compatibility).
    root_rot_dp = 'pose.bones["c_root_master.x"].rotation_euler'
    root_loc_dp = 'pose.bones["c_root_master.x"].location'
    root_bone = rig.pose.bones["c_root_master.x"]
    root_rot_mode = root_bone.rotation_mode or "XYZ"

    # Gather raw source fcurves by key
    src_fc_map = {(fc.data_path, fc.array_index): fc for fc in src_fcs}

    # Pre-compute Z-aligned root rotation_euler for each source frame in [trim_start, trim_end]
    rot_z_mat = Matrix.Rotation(z_delta_rad, 3, "Z")
    bone_rest_mat = root_bone.bone.matrix_local.to_3x3()
    bone_rest_inv = bone_rest_mat.inverted()
    local_z_delta = bone_rest_inv @ rot_z_mat @ bone_rest_mat

    aligned_root_eulers: dict[int, tuple[float, float, float]] = {}
    has_root_euler = all((root_rot_dp, i) in src_fc_map for i in range(3))
    if has_root_euler:
        for dst_f in range(1, total_frames + 1):
            sf = float(trim_start) + (dst_f - 1) * SPEED_SCALE
            ex = src_fc_map[(root_rot_dp, 0)].evaluate(sf)
            ey = src_fc_map[(root_rot_dp, 1)].evaluate(sf)
            ez = src_fc_map[(root_rot_dp, 2)].evaluate(sf)
            m_cur = Euler((ex, ey, ez), root_rot_mode).to_matrix()
            m_new = local_z_delta @ m_cur
            e_new = m_new.to_euler(root_rot_mode, Euler((ex, ey, ez), root_rot_mode))
            aligned_root_eulers[dst_f] = (float(e_new.x), float(e_new.y), float(e_new.z))

    # Build blended left curves (`volley_l`)
    left_samples: dict[tuple[str, int], list[tuple[int, float]]] = {}
    for (dp, idx), fc in src_fc_map.items():
        idle_fc = idle_fcs_map.get((dp, idx))
        idle_val = float(idle_fc.evaluate(1.0)) if idle_fc is not None else None
        pts: list[tuple[int, float]] = []
        for dst_f in range(1, total_frames + 1):
            sf = float(trim_start) + (dst_f - 1) * SPEED_SCALE
            if dp == root_rot_dp and dst_f in aligned_root_eulers and idx in (0, 1, 2):
                val = aligned_root_eulers[dst_f][idx]
            else:
                val = float(fc.evaluate(sf))

            # Smooth cosine blend-in (frames 1..BLEND_IN_FRAMES) from idle
            # and smooth cosine blend-out (frames BLEND_OUT_START_FRAME..total_frames) back into idle
            if idle_val is not None:
                if dst_f <= BLEND_IN_FRAMES:
                    w = _cosine_ease((dst_f - 1) / max(1, BLEND_IN_FRAMES - 1))
                    val = idle_val + w * (val - idle_val)
                elif dst_f >= BLEND_OUT_START_FRAME:
                    u = (total_frames - dst_f) / max(1, total_frames - BLEND_OUT_START_FRAME)
                    w = _cosine_ease(u)
                    val = idle_val + w * (val - idle_val)
            pts.append((dst_f, round(val, 6)))
        left_samples[(dp, idx)] = pts

    # 4. Build X-mirrored right curves (`volley_r`) using proven powershot_l <-> powershot_r mirror rule
    right_samples: dict[tuple[str, int], list[tuple[int, float]]] = {}
    for (dp, idx), pts in left_samples.items():
        mir_dp = _swap_lr_data_path(dp)
        sign = _mirror_sign(dp, idx)
        right_samples[(mir_dp, idx)] = [(fr, round(val * sign, 6)) for fr, val in pts]

    slot_name = (
        getattr(src_act.slots[0], "name_display", None)
        or getattr(src_act.slots[0], "name", None)
        or "rig"
    ) if (hasattr(src_act, "slots") and src_act.slots) else "rig"
    act_l = _bake_sampled_action(OUT_LEFT_NAME, left_samples, slot_name=slot_name)
    act_r = _bake_sampled_action(OUT_RIGHT_NAME, right_samples, slot_name=slot_name)

    # Pin canonical ball-strike contact frame (verified from rendered 0015.webp sprites)
    _assign_action(rig, act_l)
    contact_frame = TARGET_CONTACT_FRAME

    # Verify baked left & right contact foot positions and re-project 8-way anchors
    scene.frame_set(contact_frame)
    bpy.context.view_layer.update()
    vl_fl = (rig.matrix_world @ rig.pose.bones["c_foot_fk.l"].head).copy()
    vl_rt = (rig.matrix_world @ rig.pose.bones["c_root_master.x"].head).copy()
    vl_vec = [round(vl_fl.x - vl_rt.x, 3), round(vl_fl.y - vl_rt.y, 3), round(vl_fl.z, 3)]
    proj_l = project_action_anchors(
        rig_obj=rig,
        action_obj=act_l,
        canvas_w=1024,
        canvas_h=1080,
        frame_start=1,
        frame_end=total_frames,
        contact_frame=contact_frame,
        action_id=OUT_LEFT_NAME,
        motion_class="kick",
    )

    _assign_action(rig, act_r)
    scene.frame_set(contact_frame)
    bpy.context.view_layer.update()
    vr_fr = (rig.matrix_world @ rig.pose.bones["c_foot_fk.r"].head).copy()
    vr_rt = (rig.matrix_world @ rig.pose.bones["c_root_master.x"].head).copy()
    vr_vec = [round(vr_fr.x - vr_rt.x, 3), round(vr_fr.y - vr_rt.y, 3), round(vr_fr.z, 3)]
    proj_r = project_action_anchors(
        rig_obj=rig,
        action_obj=act_r,
        canvas_w=1024,
        canvas_h=1080,
        frame_start=1,
        frame_end=total_frames,
        contact_frame=contact_frame,
        action_id=OUT_RIGHT_NAME,
        motion_class="kick",
    )

    # Update SSOT action metadata JSONs (timing & freshly projected 8-way anchors)
    updated_jsons: list[str] = []
    for aid, proj in ((OUT_LEFT_NAME, proj_l), (OUT_RIGHT_NAME, proj_r)):
        json_path = PROJECT_ROOT / "config" / "actions" / "shoots" / f"{aid}.json"
        if json_path.exists():
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            timing = meta.setdefault("timing", {})
            timing["frame_start"] = 1
            timing["frame_end"] = total_frames
            timing["contact_frame"] = contact_frame
            meta["anchors_by_view"] = proj["anchors_by_view"]
            json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            updated_jsons.append(str(json_path))

    # Restore default idle on rig so player.blend stays tidy
    _assign_action(rig, idle_act)
    scene.frame_set(1)
    bpy.ops.wm.save_mainfile()

    summary = {
        "source_action": src_act.name,
        "speed_scale": SPEED_SCALE,
        "trim_start_src": trim_start,
        "trim_end_src": trim_end,
        "frame_start": 1,
        "frame_end": total_frames,
        "blend_in_frames": BLEND_IN_FRAMES,
        "blend_out_start_frame": BLEND_OUT_START_FRAME,
        "blend_out_span": total_frames - BLEND_OUT_START_FRAME,
        "contact_frame": contact_frame,
        "contact_sec": round(contact_frame / 30.0, 3),
        "duration_sec": round(total_frames / 30.0, 3),
        "z_rot_deg": round(math.degrees(z_delta_rad), 2),
        "left_contact_foot_rel": vl_vec,
        "right_contact_foot_rel": vr_vec,
        "left_action": act_l.name,
        "left_fake_user": bool(act_l.use_fake_user),
        "right_action": act_r.name,
        "right_fake_user": bool(act_r.use_fake_user),
        "fcurve_count_left": len(left_samples),
        "fcurve_count_right": len(right_samples),
        "updated_jsons": updated_jsons,
    }
    print("VOLLEY_PROCESS_SUMMARY:" + json.dumps(summary))


if __name__ == "__main__":
    main()
