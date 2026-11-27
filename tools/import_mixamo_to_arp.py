#!/usr/bin/env python3
"""
OverTurbo Headless Mixamo-FBX -> Auto-Rig Pro (ARP) FK Retargeting Importer
===========================================================================

Retargets standard Mixamo FBX animations (Y Bot / X Bot, 30 fps, Without Skin / With Skin)
onto the Auto-Rig Pro master rig (`rig`, 54 pure FK controller bones in T-Pose) inside
`blender/player.blend` — with ZERO Auto-Rig Pro addon dependency in Blender 5.3!

Can be invoked EITHER directly via Python (auto-launches Blender headless):
  python tools/import_mixamo_to_arp.py \
      --fbx blender/mixamo_fbx/jog.fbx \
      --action-name jog \
      --in-place \
      --out-blend blender/player_mixamo_test.blend

OR directly inside Blender CLI:
  blender --background --factory-startup blender/player.blend \
      --python tools/import_mixamo_to_arp.py -- \
      --fbx blender/mixamo_fbx/jog.fbx \
      --action-name jog \
      --in-place \
      --out-blend blender/player_mixamo_test.blend
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import bpy  # type: ignore
    from mathutils import Euler, Matrix, Vector  # type: ignore
    IN_BLENDER = True
except ImportError:
    bpy = None
    Euler = Matrix = Vector = None
    IN_BLENDER = False


# Strict topological parent -> child order for ARP FK controller bones
# Format: (mixamo_base_name, arp_fk_bone_name)
MIXAMO_TO_ARP_FK_MAP: List[Tuple[str, str]] = [
    # Root & Spine & Head
    ("Hips", "c_root_master.x"),
    ("Spine", "c_spine_01.x"),
    ("Spine2", "c_spine_02.x"),
    ("Neck", "c_neck.x"),
    ("Head", "c_head.x"),
    # Left Arm & Fingers
    ("LeftShoulder", "c_shoulder.l"),
    ("LeftArm", "c_arm_fk.l"),
    ("LeftForeArm", "c_forearm_fk.l"),
    ("LeftHand", "c_hand_fk.l"),
    ("LeftHandThumb1", "c_thumb1.l"),
    ("LeftHandThumb2", "c_thumb2.l"),
    ("LeftHandThumb3", "c_thumb3.l"),
    ("LeftHandIndex1", "c_index1.l"),
    ("LeftHandIndex2", "c_index2.l"),
    ("LeftHandIndex3", "c_index3.l"),
    ("LeftHandMiddle1", "c_middle1.l"),
    ("LeftHandMiddle2", "c_middle2.l"),
    ("LeftHandMiddle3", "c_middle3.l"),
    ("LeftHandRing1", "c_ring1.l"),
    ("LeftHandRing2", "c_ring2.l"),
    ("LeftHandRing3", "c_ring3.l"),
    ("LeftHandPinky1", "c_pinky1.l"),
    ("LeftHandPinky2", "c_pinky2.l"),
    ("LeftHandPinky3", "c_pinky3.l"),
    # Right Arm & Fingers
    ("RightShoulder", "c_shoulder.r"),
    ("RightArm", "c_arm_fk.r"),
    ("RightForeArm", "c_forearm_fk.r"),
    ("RightHand", "c_hand_fk.r"),
    ("RightHandThumb1", "c_thumb1.r"),
    ("RightHandThumb2", "c_thumb2.r"),
    ("RightHandThumb3", "c_thumb3.r"),
    ("RightHandIndex1", "c_index1.r"),
    ("RightHandIndex2", "c_index2.r"),
    ("RightHandIndex3", "c_index3.r"),
    ("RightHandMiddle1", "c_middle1.r"),
    ("RightHandMiddle2", "c_middle2.r"),
    ("RightHandMiddle3", "c_middle3.r"),
    ("RightHandRing1", "c_ring1.r"),
    ("RightHandRing2", "c_ring2.r"),
    ("RightHandRing3", "c_ring3.r"),
    ("RightHandPinky1", "c_pinky1.r"),
    ("RightHandPinky2", "c_pinky2.r"),
    ("RightHandPinky3", "c_pinky3.r"),
    # Left Leg
    ("LeftUpLeg", "c_thigh_fk.l"),
    ("LeftLeg", "c_leg_fk.l"),
    ("LeftFoot", "c_foot_fk.l"),
    ("LeftToeBase", "c_toes_fk.l"),
    # Right Leg
    ("RightUpLeg", "c_thigh_fk.r"),
    ("RightLeg", "c_leg_fk.r"),
    ("RightFoot", "c_foot_fk.r"),
    ("RightToeBase", "c_toes_fk.r"),
]

IK_FK_SWITCH_BONES = (
    "c_foot_ik.l",
    "c_foot_ik.r",
    "c_hand_ik.l",
    "c_hand_ik.r",
)

HUB_SOURCE_ACTION_MAP = {
    "HUB_IDLE": "idle",
    "HUB_RUN": "fast_run",
}


def _swap_mixamo_lr(base_name: str) -> str:
    if base_name.startswith("Left"):
        return "Right" + base_name[4:]
    if base_name.startswith("Right"):
        return "Left" + base_name[5:]
    return base_name


def _resolve_mixamo_bone_name(src_arm: Any, base_name: str) -> Optional[str]:
    """Matches mixamorig:Hips, mixamorig1:Hips, or plain Hips."""
    bones = src_arm.data.bones
    direct_candidates = [
        f"mixamorig:{base_name}",
        base_name,
    ]
    for cand in direct_candidates:
        if cand in bones:
            return cand
    low_target = base_name.lower()
    for b in bones:
        clean = b.name.split(":")[-1].lower()
        if clean == low_target:
            return b.name
    return None


def _iter_action_fcurves(act: Any) -> List[Any]:
    """Supports both Blender 5.x Layered Actions (layers->strips->channelbags) and legacy act.fcurves."""
    fcurves: List[Any] = []
    if act is None:
        return fcurves
    if hasattr(act, "layers") and len(act.layers) > 0:
        for lay in act.layers:
            for strip in getattr(lay, "strips", []):
                for cb in getattr(strip, "channelbags", []):
                    fcurves.extend(list(getattr(cb, "fcurves", [])))
    elif hasattr(act, "fcurves"):
        fcurves.extend(list(act.fcurves))
    return fcurves


def _fix_euler_flips_blender5(act: Any, threshold_rad: float = math.pi) -> Dict[str, Any]:
    """Fixes 2*pi Euler rotation jumps on Blender 5.x layered actions (and delegates to action_factory when legacy)."""
    flips_detected = 0
    flips_corrected = 0
    corrected_curves: List[str] = []

    for fcurve in _iter_action_fcurves(act):
        if "rotation_euler" not in fcurve.data_path:
            continue
        kps = fcurve.keyframe_points
        if len(kps) < 2:
            continue
        curve_changed = False
        for i in range(1, len(kps)):
            prev_val = float(kps[i - 1].co[1])
            curr_val = float(kps[i].co[1])
            diff = curr_val - prev_val
            if abs(diff) > threshold_rad:
                flips_detected += 1
                turns = round(diff / (2.0 * math.pi))
                if turns != 0:
                    kps[i].co[1] = curr_val - turns * 2.0 * math.pi
                    flips_corrected += 1
                    curve_changed = True
        if curve_changed:
            corrected_curves.append(f"{fcurve.data_path}[{fcurve.array_index}]")
            fcurve.update()

    return {
        "flips_detected": flips_detected,
        "flips_corrected": flips_corrected,
        "corrected_curves": corrected_curves,
    }


def _reset_armature_pose(arm_obj: Any) -> None:
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    for pb in arm_obj.pose.bones:
        pb.matrix_basis.identity()
        if "ik_fk_switch" in pb:
            pb["ik_fk_switch"] = 1.0


def _ensure_fk_mode(rig: Any) -> None:
    for bname in IK_FK_SWITCH_BONES:
        pb = rig.pose.bones.get(bname)
        if pb is not None:
            pb["ik_fk_switch"] = 1.0


def _sample_hub_pose(rig: Any, hub_name: str, bone_names: List[str]) -> Optional[Dict[str, Dict[str, Tuple[float, float, float]]]]:
    """Samples frame 1 of the reference hub action (HUB_IDLE -> idle, HUB_RUN -> fast_run)."""
    ref_act_name = HUB_SOURCE_ACTION_MAP.get(hub_name)
    if not ref_act_name:
        return None
    ref_act = bpy.data.actions.get(ref_act_name)
    if ref_act is None:
        print(f"[WARN] Hub reference action '{ref_act_name}' for {hub_name} not found in blend.", flush=True)
        return None

    if rig.animation_data is None:
        rig.animation_data_create()
    rig.animation_data.action = ref_act
    if hasattr(ref_act, "slots") and len(ref_act.slots) > 0:
        rig.animation_data.action_slot = ref_act.slots[0]
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    snapshot: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    for bname in bone_names:
        pb = rig.pose.bones.get(bname)
        if pb is None:
            continue
        snapshot[bname] = {
            "rotation_euler": (float(pb.rotation_euler[0]), float(pb.rotation_euler[1]), float(pb.rotation_euler[2])),
            "location": (float(pb.location[0]), float(pb.location[1]), float(pb.location[2])),
        }
    return snapshot


def _apply_hub_cosine_blend(
    act: Any,
    hub_pose: Dict[str, Dict[str, Tuple[float, float, float]]],
    edge: str,
    n_frames: int = 5,
) -> int:
    """Applies action_factory.blend_values_cosine() to all FCurves of `act` at start or end edge."""
    from engine.blender_core.action_factory import blend_values_cosine

    blended_curves = 0
    for fc in _iter_action_fcurves(act):
        dp = fc.data_path
        if 'pose.bones["' not in dp:
            continue
        bname = dp.split('pose.bones["', 1)[1].split('"]', 1)[0]
        if bname not in hub_pose:
            continue
        prop = "rotation_euler" if dp.endswith(".rotation_euler") else ("location" if dp.endswith(".location") else None)
        if prop is None or fc.array_index not in (0, 1, 2):
            continue
        kps = fc.keyframe_points
        if len(kps) < 2:
            continue
        vals = [float(kp.co[1]) for kp in kps]
        tgt = float(hub_pose[bname][prop][fc.array_index])
        # Avoid 2*pi shortest-arc mismatch when blending Euler angles
        if prop == "rotation_euler":
            ref_val = vals[0] if edge == "start" else vals[-1]
            diff = tgt - ref_val
            turns = round(diff / (2.0 * math.pi))
            tgt -= turns * 2.0 * math.pi
        new_vals = blend_values_cosine(vals, tgt, edge=edge, n_frames=min(n_frames, len(vals)))
        for kp, nv in zip(kps, new_vals):
            kp.co[1] = nv
        fc.update()
        blended_curves += 1
    return blended_curves


def _measure_min_boot_z(rig: Any, depsgraph: Any) -> float:
    """Measures the lowest world-space Z of the player mesh (boot soles), falling back to toe bones."""
    player_mesh = bpy.data.objects.get("Player_01")
    if player_mesh is not None and player_mesh.type == "MESH":
        eval_obj = player_mesh.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            mw = eval_obj.matrix_world
            min_z = min((mw @ v.co).z for v in me.vertices)
            return float(min_z)
        finally:
            eval_obj.to_mesh_clear()

    # Fallback: foot/toe bones (sole bottom is ~0.052m below toes_01 bone head)
    cand_z = []
    for bname in ("toes_01.l", "toes_01.r", "foot.l", "foot.r"):
        pb = rig.pose.bones.get(bname)
        if pb is not None:
            cand_z.append((rig.matrix_world @ pb.matrix.translation).z - (0.052 if "toes" in bname else 0.180))
    return min(cand_z) if cand_z else 0.0


def retarget_fbx_to_arp_action(
    fbx_path: Path,
    action_name: str,
    in_place: bool = False,
    mirror: bool = False,
    hub_start: str = "none",
    hub_end: str = "none",
    hub_blend_frames: int = 5,
    ground_correct: bool = True,
    fps: int = 30,
) -> Dict[str, Any]:
    """
    Core Blender 5.3 headless retargeting routine:
      1. Captures exact rest-pose world matrices of ARP `rig` (T-Pose) and imported Mixamo FBX (T-Pose).
      2. Computes per-bone rest-pose rotation offset R_offset = R_src_rest_w^T @ R_tgt_rest_w
         (with exact S_x = diag(-1,1,1) reflection & L/R bone swap when mirror=True).
      3. Evaluates source Mixamo animation frame-by-frame in topological parent->child order,
         computing exact local pose rotations via R_basis = R_tgt_base_w^T @ R_tgt_desired_w(f)
         with continuous Euler unwrapping.
      4. Scales hip translation by (arp_hip_z / mixamo_hip_z), supports --in-place (locks X/Y, keeps Z bobbing),
         and applies constant boot-sole ground-contact correction so boots touch Z=0.0 cleanly.
      5. Applies optional Cosine Hub Blending, Blender 5 Action Slot 1, use_fake_user=True,
         and 2*pi Euler-flip cleanup via action_factory conventions.
      6. Deletes the temporary Mixamo armature & imported action completely from the blend.
    """
    from engine.blender_core.action_factory import validate_action_slot_and_fake_user, validate_rig

    rig = validate_rig()
    scene = bpy.context.scene
    scene.render.fps = int(fps)

    # 1. Sample hub poses BEFORE clearing pose if requested
    all_target_bones = [t for _, t in MIXAMO_TO_ARP_FK_MAP]
    hub_start_pose = _sample_hub_pose(rig, hub_start, all_target_bones) if hub_start != "none" else None
    hub_end_pose = _sample_hub_pose(rig, hub_end, all_target_bones) if hub_end != "none" else None

    # 2. Capture ARP rest-pose world matrices
    _reset_armature_pose(rig)
    _ensure_fk_mode(rig)
    bpy.context.view_layer.update()

    # Measure resting boot-sole Z in idle so ground contact matches existing actions identically
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rest_boot_z = _measure_min_boot_z(rig, depsgraph)

    arp_rest_rot_w: Dict[str, Any] = {}
    arp_rest_pos_w: Dict[str, Any] = {}
    for _, tgt_name in MIXAMO_TO_ARP_FK_MAP:
        db = rig.data.bones.get(tgt_name)
        if db is None:
            continue
        mw = rig.matrix_world @ db.matrix_local
        arp_rest_rot_w[tgt_name] = mw.to_3x3().normalized()
        arp_rest_pos_w[tgt_name] = (rig.matrix_world @ db.head_local).copy()

    # 3. Import Mixamo FBX and track all newly created data-blocks for clean teardown
    before_objs = set(bpy.data.objects.keys())
    before_arms = set(bpy.data.armatures.keys())
    before_meshes = set(bpy.data.meshes.keys())
    before_actions = set(bpy.data.actions.keys())

    bpy.ops.import_scene.fbx(filepath=str(fbx_path.resolve()))

    new_objs = [bpy.data.objects[n] for n in bpy.data.objects.keys() if n not in before_objs]
    src_arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
    if src_arm is None:
        raise RuntimeError(f"No ARMATURE found in imported FBX: {fbx_path}")

    src_act = src_arm.animation_data.action if src_arm.animation_data else None
    if src_act is None:
        new_acts = [bpy.data.actions[n] for n in bpy.data.actions.keys() if n not in before_actions]
        src_act = new_acts[0] if new_acts else None
    if src_act is None:
        raise RuntimeError(f"No animation Action found in imported FBX: {fbx_path}")

    f_start = max(1, int(round(src_act.frame_range[0])))
    f_end = max(f_start, int(round(src_act.frame_range[1])))

    # Build resolved bone mapping pairs & rest-pose offset matrices
    # S_x mirrors across YZ plane (flipping X)
    S_x = Matrix(((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))

    mapped_pairs: List[Tuple[str, str]] = []
    r_offsets: Dict[str, Any] = {}
    src_hips_name = _resolve_mixamo_bone_name(src_arm, "Hips")
    if src_hips_name is None:
        raise RuntimeError("Could not find 'Hips' bone in imported Mixamo armature.")

    src_hips_rest_pos_w = (src_arm.matrix_world @ src_arm.data.bones[src_hips_name].head_local).copy()
    arp_hips_rest_pos_w = arp_rest_pos_w["c_root_master.x"].copy()
    hip_scale = float(arp_hips_rest_pos_w.z / max(0.1, src_hips_rest_pos_w.z))

    for mix_base, tgt_name in MIXAMO_TO_ARP_FK_MAP:
        if tgt_name not in arp_rest_rot_w or tgt_name not in rig.pose.bones:
            continue
        eff_mix_base = _swap_mixamo_lr(mix_base) if mirror else mix_base
        src_name = _resolve_mixamo_bone_name(src_arm, eff_mix_base)
        if src_name is None:
            continue

        src_db = src_arm.data.bones[src_name]
        r_src_rest_w = (src_arm.matrix_world @ src_db.matrix_local).to_3x3().normalized()
        if mirror:
            r_src_rest_w = S_x @ r_src_rest_w @ S_x
        r_tgt_rest_w = arp_rest_rot_w[tgt_name]
        # R_tgt_world(f) = R_src_world(f) @ R_offset
        r_offsets[tgt_name] = r_src_rest_w.transposed() @ r_tgt_rest_w
        mapped_pairs.append((src_name, tgt_name))

    # 4. Create (or replace) target Blender Action on `rig`
    existing_act = bpy.data.actions.get(action_name)
    if existing_act is not None:
        bpy.data.actions.remove(existing_act, do_unlink=True)

    new_act = bpy.data.actions.new(name=action_name)
    if rig.animation_data is None:
        rig.animation_data_create()
    rig.animation_data.action = new_act
    # Blender 5.x Action Slot binding
    if hasattr(new_act, "slots"):
        slot = new_act.slots[0] if len(new_act.slots) > 0 else new_act.slots.new(id_type="OBJECT", name=rig.name)
        rig.animation_data.action_slot = slot

    # Keyframe IK/FK switches = 1.0 on frame 1 so ARP ALWAYS stays in pure FK mode
    _ensure_fk_mode(rig)
    for bname in IK_FK_SWITCH_BONES:
        pb = rig.pose.bones.get(bname)
        if pb is not None:
            pb["ik_fk_switch"] = 1.0
            pb.keyframe_insert(data_path='["ik_fk_switch"]', frame=1)

    # Record frame-1 source hip XY so we start cleanly centered at X=0, Y=0 (even when not in_place)
    scene.frame_set(f_start)
    bpy.context.view_layer.update()
    src_hips_f0_w = (src_arm.matrix_world @ src_arm.pose.bones[src_hips_name].matrix.translation).copy()

    # Pre-capture root base rotation matrix in rest pose for exact world -> local delta conversion
    root_pb = rig.pose.bones["c_root_master.x"]
    root_base_rot_w = arp_rest_rot_w["c_root_master.x"]
    root_base_rot_w_inv = root_base_rot_w.transposed()

    # 5. Frame-by-frame hierarchical FK retargeting
    prev_eulers: Dict[str, Any] = {}
    baked_frames: List[int] = []
    boot_z_samples: List[float] = []

    for src_f in range(f_start, f_end + 1):
        out_f = src_f - f_start + 1
        baked_frames.append(out_f)

        scene.frame_set(src_f)
        bpy.context.view_layer.update()

        # Snapshot all source bone world transforms at frame `src_f`
        src_world_rots: Dict[str, Any] = {}
        for src_name, _ in mapped_pairs:
            spb = src_arm.pose.bones[src_name]
            r_w = (src_arm.matrix_world @ spb.matrix).to_3x3().normalized()
            if mirror:
                r_w = S_x @ r_w @ S_x
            src_world_rots[src_name] = r_w

        src_hips_w = (src_arm.matrix_world @ src_arm.pose.bones[src_hips_name].matrix.translation).copy()

        # Root translation: scaled hip height delta + optional in-place XY lock
        delta_z = (src_hips_w.z - src_hips_rest_pos_w.z) * hip_scale
        if in_place:
            delta_x = 0.0
            delta_y = 0.0
        else:
            delta_x = (src_hips_w.x - src_hips_f0_w.x) * hip_scale * (-1.0 if mirror else 1.0)
            delta_y = (src_hips_w.y - src_hips_f0_w.y) * hip_scale

        world_delta = Vector((delta_x, delta_y, delta_z))
        local_delta = root_base_rot_w_inv @ world_delta
        root_pb.location = local_delta
        root_pb.keyframe_insert(data_path="location", frame=out_f)

        # Reset all mapped target rotations before sweeping topologically from root -> leaves
        for _, tgt_name in mapped_pairs:
            pb = rig.pose.bones[tgt_name]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()

        for src_name, tgt_name in mapped_pairs:
            pb = rig.pose.bones[tgt_name]
            # With pb.rotation_euler == (0,0,0), pb.matrix gives the exact parent+constraint base frame!
            r_tgt_base_w = (rig.matrix_world @ pb.matrix).to_3x3().normalized()
            r_tgt_desired_w = src_world_rots[src_name] @ r_offsets[tgt_name]
            r_basis = r_tgt_base_w.transposed() @ r_tgt_desired_w

            prev_e = prev_eulers.get(tgt_name)
            eul = r_basis.to_euler("XYZ", prev_e) if prev_e is not None else r_basis.to_euler("XYZ")
            pb.rotation_euler = eul
            prev_eulers[tgt_name] = eul.copy()
            pb.keyframe_insert(data_path="rotation_euler", frame=out_f)

            # Update depsgraph so children see the exact newly rotated parent!
            bpy.context.view_layer.update()

        # Sample lowest boot vertex Z on this frame for ground-contact calibration
        if ground_correct:
            depsgraph = bpy.context.evaluated_depsgraph_get()
            boot_z_samples.append(_measure_min_boot_z(rig, depsgraph))

    # 6. Ground-contact Z calibration: shift c_root_master.x uniformly so boots kiss Z=0.0 without floating/sinking
    ground_shift_z = 0.0
    if ground_correct and boot_z_samples:
        # Use 5th-percentile / min boot Z across clip so lowest stance phase sits on ground (target ~0.005m)
        min_boot_z = min(boot_z_samples)
        target_ground_z = max(0.0, min(0.012, rest_boot_z))
        ground_shift_z = target_ground_z - min_boot_z
        if abs(ground_shift_z) > 0.002:
            shift_local = root_base_rot_w_inv @ Vector((0.0, 0.0, ground_shift_z))
            for fc in _iter_action_fcurves(new_act):
                if fc.data_path == 'pose.bones["c_root_master.x"].location' and fc.array_index in (0, 1, 2):
                    delta_comp = float(shift_local[fc.array_index])
                    if abs(delta_comp) > 1e-6:
                        for kp in fc.keyframe_points:
                            kp.co[1] = float(kp.co[1]) + delta_comp
                        fc.update()

    # 7. Optional Cosine Hub Blending (via action_factory.blend_values_cosine)
    hub_blended_start = 0
    hub_blended_end = 0
    if hub_start_pose is not None:
        hub_blended_start = _apply_hub_cosine_blend(new_act, hub_start_pose, edge="start", n_frames=hub_blend_frames)
    if hub_end_pose is not None:
        hub_blended_end = _apply_hub_cosine_blend(new_act, hub_end_pose, edge="end", n_frames=hub_blend_frames)

    # 8. Action Factory Validation: Slot 1, use_fake_user=True, 2*pi Euler-flip cleanup
    slot_report = validate_action_slot_and_fake_user(rig, new_act)
    flip_report = _fix_euler_flips_blender5(new_act)

    # 9. Cleanly delete ALL temporary Mixamo objects, armatures, meshes & imported actions
    for obj in new_objs:
        if obj.name in bpy.data.objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    for arm_name in list(bpy.data.armatures.keys()):
        if arm_name not in before_arms:
            bpy.data.armatures.remove(bpy.data.armatures[arm_name], do_unlink=True)
    for mesh_name in list(bpy.data.meshes.keys()):
        if mesh_name not in before_meshes:
            bpy.data.meshes.remove(bpy.data.meshes[mesh_name], do_unlink=True)
    for act_name_tmp in list(bpy.data.actions.keys()):
        if act_name_tmp not in before_actions and act_name_tmp != action_name:
            bpy.data.actions.remove(bpy.data.actions[act_name_tmp], do_unlink=True)

    scene.frame_start = 1
    scene.frame_end = len(baked_frames)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    return {
        "action_name": action_name,
        "fbx": str(fbx_path),
        "frame_start": 1,
        "frame_end": len(baked_frames),
        "frame_count": len(baked_frames),
        "fps": int(fps),
        "in_place": in_place,
        "mirror": mirror,
        "hip_scale": round(hip_scale, 4),
        "rest_boot_z": round(rest_boot_z, 4),
        "min_boot_z_before_fix": round(min(boot_z_samples), 4) if boot_z_samples else 0.0,
        "ground_shift_z": round(ground_shift_z, 4),
        "mapped_bone_count": len(mapped_pairs),
        "mapped_pairs": mapped_pairs,
        "hub_start": hub_start,
        "hub_end": hub_end,
        "hub_blended_curves": (hub_blended_start, hub_blended_end),
        "slot_report": slot_report,
        "flip_report": flip_report,
    }


def _parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Headless Mixamo-FBX -> ARP FK Retargeting Importer")
    ap.add_argument("--fbx", required=True, help="Path to source Mixamo .fbx file (e.g. blender/mixamo_fbx/jog.fbx)")
    ap.add_argument("--action-name", required=True, help="Target Blender Action name (e.g. jog)")
    ap.add_argument("--in-place", action="store_true", help="Lock root X/Y translation to 0 while keeping vertical Z bobbing")
    ap.add_argument("--mirror", action="store_true", help="Create X-mirrored Action (L/R bone swap + YZ reflection)")
    ap.add_argument("--mirror-name", default="", help="Optional: also create a mirrored sibling action with this name")
    ap.add_argument("--hub-start", choices=["HUB_IDLE", "HUB_RUN", "none"], default="none", help="Cosine blend start edge to hub pose")
    ap.add_argument("--hub-end", choices=["HUB_IDLE", "HUB_RUN", "none"], default="none", help="Cosine blend end edge to hub pose")
    ap.add_argument("--hub-blend-frames", type=int, default=5, help="Number of cosine blend frames for hub edges (default: 5)")
    ap.add_argument("--no-ground-correct", action="store_true", help="Disable automatic boot-sole Z=0 ground correction")
    ap.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    ap.add_argument("--src-blend", default="blender/player.blend", help="Source blend file when running via Python wrapper")
    ap.add_argument("--out-blend", required=True, help="Output .blend path (NEVER blindly overwrites player.blend without backup)")
    ap.add_argument("--render-verify-dir", default="", help="Optional: render 6 verification PNGs (CAM_front + CAM_side_left) to this folder")
    return ap.parse_args(argv)


def _render_verify_frames(action_name: str, frame_count: int, out_dir: Path) -> List[str]:
    """Renders 6 quick verification PNGs (start, 1/4, mid, 3/4 across CAM_front + CAM_side_left)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    f1 = 1
    f_q1 = max(1, int(round(frame_count * 0.25)))
    f_mid = max(1, int(round(frame_count * 0.50)))
    f_q3 = max(1, int(round(frame_count * 0.75)))

    shots = [
        ("CAM_front", f1, "f01"),
        ("CAM_front", f_q1, "q1"),
        ("CAM_front", f_mid, "mid"),
        ("CAM_side_left", f1, "f01"),
        ("CAM_side_left", f_mid, "mid"),
        ("CAM_side_left", f_q3, "q3"),
    ]
    written: List[str] = []
    for cam_name, fr, tag in shots:
        cam = bpy.data.objects.get(cam_name)
        if cam is None:
            continue
        scene.camera = cam
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        out_png = out_dir / f"{action_name}_{cam_name}_{tag}_f{fr:02d}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        written.append(str(out_png))
    return written


def _ensure_player_backup(src_blend: Path) -> Path:
    backup = src_blend.parent / "player_pre_mixamo_backup.blend"
    if src_blend.is_file() and not backup.is_file():
        shutil.copy2(src_blend, backup)
        print(f"[SAFEGUARD] Created backup: {backup}", flush=True)
    return backup


def _run_inside_blender(args: argparse.Namespace) -> int:
    fbx_path = Path(args.fbx)
    if not fbx_path.is_absolute():
        fbx_path = (PROJECT_ROOT / fbx_path).resolve()
    if not fbx_path.is_file():
        raise FileNotFoundError(f"Mixamo FBX not found: {fbx_path}")

    out_blend = Path(args.out_blend)
    if not out_blend.is_absolute():
        out_blend = (PROJECT_ROOT / out_blend).resolve()

    # Safety guard: if targeting player.blend directly, ensure backup exists first!
    if out_blend.name.lower() == "player.blend":
        _ensure_player_backup(out_blend)

    # If --mirror-name is supplied alongside --mirror, keep primary action unmirrored and mirror only --mirror-name
    primary_mirror = bool(args.mirror) and not bool(args.mirror_name)
    report = retarget_fbx_to_arp_action(
        fbx_path=fbx_path,
        action_name=args.action_name,
        in_place=args.in_place,
        mirror=primary_mirror,
        hub_start=args.hub_start,
        hub_end=args.hub_end,
        hub_blend_frames=args.hub_blend_frames,
        ground_correct=not args.no_ground_correct,
        fps=args.fps,
    )
    print(f"[IMPORT OK] Action '{report['action_name']}' | frames=1..{report['frame_end']} ({report['fps']}fps) | "
          f"mapped_bones={report['mapped_bone_count']} | hip_scale={report['hip_scale']} | "
          f"min_boot_z={report['min_boot_z_before_fix']} -> shift_z={report['ground_shift_z']:+.4f}m | "
          f"flips_fixed={report['flip_report']['flips_corrected']}", flush=True)

    if args.mirror_name:
        rep_mir = retarget_fbx_to_arp_action(
            fbx_path=fbx_path,
            action_name=args.mirror_name,
            in_place=args.in_place,
            mirror=True,
            hub_start=args.hub_start,
            hub_end=args.hub_end,
            hub_blend_frames=args.hub_blend_frames,
            ground_correct=not args.no_ground_correct,
            fps=args.fps,
        )
        print(f"[IMPORT OK] Mirrored Action '{rep_mir['action_name']}' | frames=1..{rep_mir['frame_end']} | "
              f"mapped_bones={rep_mir['mapped_bone_count']}", flush=True)
        # Re-bind primary action before verify render
        rig = bpy.data.objects["rig"]
        prim_act = bpy.data.actions[args.action_name]
        rig.animation_data.action = prim_act
        if hasattr(prim_act, "slots") and len(prim_act.slots) > 0:
            rig.animation_data.action_slot = prim_act.slots[0]

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[SAVED] {out_blend}", flush=True)

    if args.render_verify_dir:
        verify_dir = Path(args.render_verify_dir)
        if not verify_dir.is_absolute():
            verify_dir = (PROJECT_ROOT / verify_dir).resolve()
        written = _render_verify_frames(args.action_name, report["frame_count"], verify_dir)
        print(f"[VERIFY PNGS] ({len(written)} files):", flush=True)
        for wp in written:
            print(f"  - {wp}", flush=True)

    return 0


def _run_python_wrapper(argv: List[str]) -> int:
    """Allows calling `python tools/import_mixamo_to_arp.py ...` directly outside Blender."""
    args = _parse_args(argv)
    from config.path_resolver import load_paths_config

    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    blender_exe = Path(paths_cfg["blender_exe"])
    if not blender_exe.is_file():
        raise FileNotFoundError(f"Blender executable not found: {blender_exe}")

    src_blend = Path(args.src_blend)
    if not src_blend.is_absolute():
        src_blend = (PROJECT_ROOT / src_blend).resolve()
    _ensure_player_backup(src_blend)

    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        str(src_blend),
        "--python",
        str(Path(__file__).resolve()),
        "--",
        *argv,
    ]
    print(f"[WRAPPER] Launching Blender headless: {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    res = subprocess.run(cmd, env=env)
    return int(res.returncode)


def main() -> int:
    if IN_BLENDER:
        script_argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
        args = _parse_args(script_argv)
        return _run_inside_blender(args)
    else:
        return _run_python_wrapper(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
