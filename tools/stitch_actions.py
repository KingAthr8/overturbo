#!/usr/bin/env python3
"""
OverTurbo JSON-driven Action Stitcher & Transition Analyzer (Blender 5.0.1+)
=============================================================================
Supports Blender 5.x Layered Actions via `bpy_extras.anim_utils.action_get_channelbag_for_slot`
(zero dependency on removed `action.fcurves`).

Usage:
  blender --background <player.blend> --python tools/stitch_actions.py -- \
      --recipe tools/recipes/gk_jump_l_to_roll.json [--analyze-only]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy  # type: ignore
from bpy_extras import anim_utils  # type: ignore
from mathutils import Euler, Matrix, Quaternion, Vector  # type: ignore

DEFAULT_COMPARE_BONES: Tuple[str, ...] = (
    "c_root_master.x",
    "c_root.x",
    "c_spine_01.x",
    "c_spine_03.x",
    "c_head.x",
    "c_shoulder.l",
    "c_shoulder.r",
    "c_hand_fk.l",
    "c_hand_fk.r",
    "c_thigh_fk.l",
    "c_thigh_fk.r",
    "c_leg_fk.l",
    "c_leg_fk.r",
    "c_foot_fk.l",
    "c_foot_fk.r",
)


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="OverTurbo Blender 5.0.1 Action Stitcher")
    p.add_argument("--recipe", required=True, help="Path to stitch recipe JSON")
    p.add_argument("--analyze-only", action="store_true", help="Only scan cut frame candidates")
    return p.parse_args(argv)


def _find_ffmpeg() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in (r"C:\tools\ffmpeg\bin\ffmpeg.exe",):
        if Path(cand).is_file():
            return cand
    return None


def _is_finger_bone(bone_name: str) -> bool:
    low = bone_name.lower()
    return any(t in low for t in ("thumb", "index", "middle", "ring", "pinky"))


def _resolve_path(raw: str) -> Path:
    return Path(os.path.expandvars(str(raw))).expanduser().resolve()


def _get_channelbag(act: Any) -> Any:
    if not getattr(act, "slots", None) or len(act.slots) == 0:
        raise RuntimeError(f"Action '{act.name}' has no slots (expected Blender 5.x layered action).")
    cb = anim_utils.action_get_channelbag_for_slot(act, act.slots[0])
    if cb is None or not hasattr(cb, "fcurves"):
        raise RuntimeError(f"Could not obtain ActionChannelbag for action '{act.name}'.")
    return cb


def _bind_action(rig: Any, act: Any) -> None:
    if rig.animation_data is None:
        rig.animation_data_create()
    rig.animation_data.action = act
    if hasattr(rig.animation_data, "action_slot") and getattr(act, "slots", None):
        rig.animation_data.action_slot = act.slots[0]


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def _wrap_angle_deg(deg: float) -> float:
    while deg > 180.0:
        deg -= 360.0
    while deg < -180.0:
        deg += 360.0
    return deg


def _wrap_angle_rad(rad: float) -> float:
    while rad > math.pi:
        rad -= 2.0 * math.pi
    while rad < -math.pi:
        rad += 2.0 * math.pi
    return rad


def _spine_xy_yaw(snap: Dict[str, Vector], root_bone: str) -> float:
    r = snap.get(root_bone)
    s = snap.get("c_spine_03.x") or snap.get("c_spine_02.x") or snap.get("c_spine_01.x")
    if r is None or s is None:
        return 0.0
    dx = float(s.x - r.x)
    dy = float(s.y - r.y)
    if dx * dx + dy * dy < 1e-6:
        return 0.0
    return math.atan2(dy, dx)


def _sample_world_snapshot(scene: Any, rig: Any, frame: int, bones: Sequence[str]) -> Dict[str, Vector]:
    scene.frame_set(int(frame))
    bpy.context.view_layer.update()
    mw = rig.matrix_world
    out: Dict[str, Vector] = {}
    for bn in bones:
        pb = rig.pose.bones.get(bn)
        if pb is not None:
            out[bn] = (mw @ pb.head).copy()
    return out


def _pose_distance(
    s1: Dict[str, Vector],
    s2: Dict[str, Vector],
    bones: Sequence[str],
    root_bone: str,
    align_yaw: bool = False,
) -> Tuple[float, float, float]:
    r1 = s1.get(root_bone)
    r2 = s2.get(root_bone)
    if r1 is None or r2 is None:
        return 999.0, 999.0, 0.0

    y1 = _spine_xy_yaw(s1, root_bone)
    y2 = _spine_xy_yaw(s2, root_bone)
    yaw_delta = _wrap_angle_rad(y1 - y2)
    rot_m = Matrix.Rotation(yaw_delta, 3, "Z") if align_yaw else Matrix.Identity(3)

    diffs: List[float] = []
    for bn in bones:
        if bn not in s1 or bn not in s2:
            continue
        p1 = Vector((s1[bn].x - r1.x, s1[bn].y - r1.y, s1[bn].z))
        p2_xy = Vector((s2[bn].x - r2.x, s2[bn].y - r2.y, 0.0))
        p2_xy = rot_m @ p2_xy
        p2 = Vector((p2_xy.x, p2_xy.y, s2[bn].z))
        diffs.append((p1 - p2).length)

    if not diffs:
        return 999.0, 999.0, math.degrees(yaw_delta)
    return sum(diffs), sum(diffs) / len(diffs), math.degrees(yaw_delta)


def run_analyze(scene: Any, rig: Any, recipe: Dict[str, Any]) -> None:
    root_bone = str(recipe.get("root_bone") or "c_root_master.x")
    bones = list(recipe.get("compare_bones") or DEFAULT_COMPARE_BONES)
    ana = recipe.get("analyze") or {}
    segs = recipe.get("segments") or []

    if ana:
        from_act = str(ana["from_action"])
        f0, f1 = int(ana["from_range"][0]), int(ana["from_range"][1])
        to_actions = list(ana.get("compare_actions") or [ana["to_action"]])
        t0, t1 = int(ana["to_range"][0]), int(ana["to_range"][1])
        top_k = int(ana.get("top_k", 5))
        align_yaw_score = bool(ana.get("align_yaw_for_score", True))
    elif len(segs) >= 2:
        from_act = str(segs[0]["action"])
        f0, f1 = int(segs[0]["frame_start"]), int(segs[0]["frame_end"])
        to_actions = [str(segs[1]["action"])]
        t0, t1 = int(segs[1]["frame_start"]), int(segs[1]["frame_end"])
        top_k = 5
        align_yaw_score = bool(segs[1].get("align_root_yaw", True))
    else:
        raise ValueError("Recipe needs either 'analyze' block or >=2 'segments'.")

    act_from = bpy.data.actions.get(from_act)
    if act_from is None:
        raise KeyError(f"Action not found: {from_act}")
    _bind_action(rig, act_from)
    from_snaps: Dict[int, Dict[str, Vector]] = {
        f: _sample_world_snapshot(scene, rig, f, bones) for f in range(f0, f1 + 1)
    }

    for to_name in to_actions:
        act_to = bpy.data.actions.get(to_name)
        if act_to is None:
            print(f"[ANALYZE][SKIP] Action not found: {to_name}")
            continue
        _bind_action(rig, act_to)
        to_snaps: Dict[int, Dict[str, Vector]] = {
            f: _sample_world_snapshot(scene, rig, f, bones) for f in range(t0, t1 + 1)
        }
        # End-frame yaw of target action (for checking final facing relative to CAM_front)
        to_end_f = int(round(float(act_to.frame_range[1])))
        to_end_snap = _sample_world_snapshot(scene, rig, to_end_f, bones)
        to_end_yaw_raw = _spine_xy_yaw(to_end_snap, root_bone)

        candidates = []
        for ff, s1 in from_snaps.items():
            for tf, s2 in to_snaps.items():
                raw_sum, raw_avg, yaw_d = _pose_distance(s1, s2, bones, root_bone, align_yaw=False)
                aln_sum, aln_avg, _ = _pose_distance(s1, s2, bones, root_bone, align_yaw=True)
                score = aln_avg if align_yaw_score else raw_avg
                end_yaw_aligned = _wrap_angle_deg(math.degrees(to_end_yaw_raw) + yaw_d)
                candidates.append((score, ff, tf, raw_avg, aln_avg, yaw_d, end_yaw_aligned, s1, s2))

        candidates.sort(key=lambda x: x[0])
        print(f"\n=== ANALYZE: {from_act} [{f0}..{f1}] -> {to_name} [{t0}..{t1}] (sort={'yaw_aligned' if align_yaw_score else 'raw'}, end_F={to_end_f} raw_yaw={math.degrees(to_end_yaw_raw):+.1f}) ===")
        print(f"{'#':<3} {'Pair':<12} {'raw_avg':<9} {'aln_avg':<9} {'yaw_d':<8} {'end_yaw':<9} {'rm.z(A->B)':<14} {'hd.z(A->B)':<14} {'shZ_A(L/R)':<14} {'shZ_B(L/R)'}")
        for idx, (score, ff, tf, raw_avg, aln_avg, yaw_d, end_yaw_aln, s1, s2) in enumerate(candidates[:top_k], 1):
            rm1, rm2 = s1[root_bone], s2[root_bone]
            hd1, hd2 = s1.get("c_head.x", Vector()), s2.get("c_head.x", Vector())
            sh1l, sh1r = s1.get("c_shoulder.l", Vector()), s1.get("c_shoulder.r", Vector())
            sh2l, sh2r = s2.get("c_shoulder.l", Vector()), s2.get("c_shoulder.r", Vector())
            print(
                f"{idx:<3} F{ff:02d}->F{tf:02d}    {raw_avg:<9.4f} {aln_avg:<9.4f} {yaw_d:<+8.1f} {end_yaw_aln:<+9.1f} "
                f"{rm1.z:+.2f}->{rm2.z:+.2f}    {hd1.z:+.2f}->{hd2.z:+.2f}    "
                f"{sh1l.z:+.2f}/{sh1r.z:+.2f}    {sh2l.z:+.2f}/{sh2r.z:+.2f}"
            )


def _discover_channels(act_names: Sequence[str]) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Discovers all keyed pose bones and custom property paths across source actions."""
    keyed_bones: set[str] = set()
    custom_props: set[Tuple[str, str]] = set()
    for aname in act_names:
        act = bpy.data.actions[aname]
        cb = _get_channelbag(act)
        for fc in cb.fcurves:
            dp = fc.data_path
            if not dp.startswith('pose.bones["'):
                continue
            rest = dp[len('pose.bones["') :]
            bn, tail = rest.split('"]', 1)
            if tail.startswith('["') and tail.endswith('"]'):
                prop = tail[2:-2]
                custom_props.add((bn, prop))
            else:
                keyed_bones.add(bn)
    return sorted(keyed_bones), sorted(custom_props)


def _sample_rig_pose(
    scene: Any,
    rig: Any,
    act: Any,
    frame: int,
    keyed_bones: Sequence[str],
    custom_props: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    _bind_action(rig, act)
    scene.frame_set(int(frame))
    bpy.context.view_layer.update()

    bones_data: Dict[str, Dict[str, Any]] = {}
    for bn in keyed_bones:
        pb = rig.pose.bones.get(bn)
        if pb is None:
            continue
        rm = pb.rotation_mode
        if rm == "QUATERNION":
            q = pb.rotation_quaternion.copy().normalized()
        else:
            q = pb.rotation_euler.to_quaternion().normalized()
        bones_data[bn] = {
            "loc": pb.location.copy(),
            "quat": q,
            "scale": pb.scale.copy(),
            "rot_mode": rm,
        }

    props_data: Dict[Tuple[str, str], float] = {}
    for bn, prop in custom_props:
        pb = rig.pose.bones.get(bn)
        if pb is not None and prop in pb:
            try:
                props_data[(bn, prop)] = float(pb[prop])
            except Exception:
                pass

    return {"bones": bones_data, "props": props_data}


def _apply_pose_sample(rig: Any, sample: Dict[str, Any], prev_eulers: Dict[str, Euler]) -> None:
    for bn, bd in sample["bones"].items():
        pb = rig.pose.bones.get(bn)
        if pb is None:
            continue
        pb.location = bd["loc"]
        pb.scale = bd["scale"]
        q: Quaternion = bd["quat"]
        rm = pb.rotation_mode
        if rm == "QUATERNION":
            pb.rotation_quaternion = q
        else:
            prev_e = prev_eulers.get(bn)
            e = q.to_euler(rm, prev_e) if prev_e is not None else q.to_euler(rm)
            prev_eulers[bn] = e.copy()
            pb.rotation_euler = e
    for (bn, prop), val in sample["props"].items():
        pb = rig.pose.bones.get(bn)
        if pb is not None and prop in pb:
            pb[prop] = val
    bpy.context.view_layer.update()


def _parse_frame_ref(ref: str) -> Tuple[str, int]:
    act_name, fr_s = str(ref).split(":", 1)
    return act_name.strip(), int(fr_s.strip())


def _blend_samples(s1: Dict[str, Any], s2: Dict[str, Any], alpha: float) -> Dict[str, Any]:
    w = _smoothstep(alpha)
    bones_out: Dict[str, Dict[str, Any]] = {}
    all_b = set(s1["bones"].keys()) | set(s2["bones"].keys())
    for bn in all_b:
        if bn in s1["bones"] and bn in s2["bones"]:
            b1, b2 = s1["bones"][bn], s2["bones"][bn]
            q1: Quaternion = b1["quat"].copy().normalized()
            q2: Quaternion = b2["quat"].copy().normalized()
            if q1.dot(q2) < 0.0:
                q2.negate()
            bones_out[bn] = {
                "loc": b1["loc"].lerp(b2["loc"], w),
                "quat": q1.slerp(q2, w).normalized(),
                "scale": b1["scale"].lerp(b2["scale"], w),
                "rot_mode": b2["rot_mode"],
            }
        else:
            bones_out[bn] = (s2["bones"].get(bn) or s1["bones"][bn]).copy()

    props_out: Dict[Tuple[str, str], float] = {}
    all_p = set(s1["props"].keys()) | set(s2["props"].keys())
    for key in all_p:
        v1 = s1["props"].get(key, s2["props"].get(key, 0.0))
        v2 = s2["props"].get(key, v1)
        props_out[key] = v2 if w >= 0.5 else v1

    return {"bones": bones_out, "props": props_out}


def _root_world_matrix_from_sample(rig: Any, root_bone: str, sample: Dict[str, Any]) -> Matrix:
    """Computes rig pose bone matrix in world space for `root_bone` from sample."""
    pb = rig.pose.bones[root_bone]
    old_loc = pb.location.copy()
    old_rm = pb.rotation_mode
    old_q = pb.rotation_quaternion.copy()
    old_e = pb.rotation_euler.copy()
    bd = sample["bones"][root_bone]
    pb.location = bd["loc"]
    if old_rm == "QUATERNION":
        pb.rotation_quaternion = bd["quat"]
    else:
        pb.rotation_euler = bd["quat"].to_euler(old_rm)
    bpy.context.view_layer.update()
    wm = (rig.matrix_world @ pb.matrix).copy()
    pb.location = old_loc
    if old_rm == "QUATERNION":
        pb.rotation_quaternion = old_q
    else:
        pb.rotation_euler = old_e
    bpy.context.view_layer.update()
    return wm


def _apply_root_world_transform_to_sample(rig: Any, root_bone: str, sample: Dict[str, Any], target_wm: Matrix) -> None:
    """Sets `root_bone` local location/quat in `sample` so its world matrix equals `target_wm`."""
    pb = rig.pose.bones[root_bone]
    pose_mat = rig.matrix_world.inverted() @ target_wm
    # Compute basis matrix respecting parent & rest matrix
    pb_mat = rig.convert_space(
        pose_bone=pb,
        matrix=pose_mat,
        from_space="POSE",
        to_space="LOCAL",
    )
    loc, rot, _scale = pb_mat.decompose()
    sample["bones"][root_bone]["loc"] = loc
    sample["bones"][root_bone]["quat"] = rot.normalized()


def _find_rig_meshes(rig: Any) -> List[Any]:
    meshes = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        if obj.name.lower().startswith("ball"):
            continue
        has_armature_mod = any(
            m.type == "ARMATURE" and m.object == rig for m in obj.modifiers
        )
        if has_armature_mod and len(obj.data.vertices) > 0:
            meshes.append(obj)
    return meshes


def _eval_min_mesh_z(depsgraph: Any, meshes: Sequence[Any]) -> Optional[float]:
    min_z: Optional[float] = None
    for obj in meshes:
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        try:
            n = len(me.vertices)
            if n == 0:
                continue
            step = 1 if n <= 15000 else max(1, n // 4000)
            mw = ev.matrix_world
            for i in range(0, n, step):
                wz = float((mw @ me.vertices[i].co).z)
                if math.isnan(wz) or math.isinf(wz) or wz < -2.0 or wz > 10.0:
                    continue
                if min_z is None or wz < min_z:
                    min_z = wz
        finally:
            ev.to_mesh_clear()
    return min_z


def _render_preview_mp4(
    scene: Any,
    rig: Any,
    out_mp4: Path,
    tmp_dir: Path,
    frame_start: int,
    frame_end: int,
    hide_ball: bool = False,
) -> None:
    front_dir = tmp_dir / f"{out_mp4.stem}_front"
    side_dir = tmp_dir / f"{out_mp4.stem}_side"
    if front_dir.exists():
        shutil.rmtree(front_dir)
    if side_dir.exists():
        shutil.rmtree(side_dir)
    front_dir.mkdir(parents=True, exist_ok=True)
    side_dir.mkdir(parents=True, exist_ok=True)

    orig_cam = scene.camera
    orig_engine = scene.render.engine
    orig_rx, orig_ry = scene.render.resolution_x, scene.render.resolution_y
    orig_pct = scene.render.resolution_percentage
    orig_fmt = scene.render.image_settings.file_format
    orig_fp = scene.render.filepath
    orig_stamp = scene.render.use_stamp
    orig_stamp_frame = scene.render.use_stamp_frame
    orig_stamp_note = scene.render.use_stamp_note
    orig_note_txt = scene.render.stamp_note_text
    orig_fs, orig_fe = scene.frame_start, scene.frame_end

    ball_hide_orig: Dict[str, bool] = {}
    if hide_ball:
        for obj in bpy.data.objects:
            if obj.type == "MESH" and obj.name.lower().startswith("ball"):
                ball_hide_orig[obj.name] = bool(obj.hide_render)
                obj.hide_render = True

    # Use existing CAM_front / CAM_side_left or create temp cameras
    cam_front = bpy.data.objects.get("CAM_front")
    cam_side = bpy.data.objects.get("CAM_side_left") or bpy.data.objects.get("CAM_side_right")
    temp_cams: List[Any] = []

    def _make_cam(name: str, loc: Tuple[float, float, float], target: Tuple[float, float, float]) -> Any:
        cdata = bpy.data.cameras.new(name)
        cobj = bpy.data.objects.new(name, cdata)
        scene.collection.objects.link(cobj)
        cobj.location = Vector(loc)
        direction = Vector(target) - cobj.location
        cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        temp_cams.append(cobj)
        return cobj

    if cam_front is None:
        cam_front = _make_cam("_stitch_cam_front", (0.0, -5.0, 1.0), (0.0, 0.0, 0.85))
    if cam_side is None:
        cam_side = _make_cam("_stitch_cam_side", (-5.0, 0.0, 1.0), (0.0, 0.0, 0.85))

    try:
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.render.resolution_x = 640
        scene.render.resolution_y = 360
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.use_stamp = True
        scene.render.use_stamp_frame = True
        scene.render.use_stamp_note = True
        if hasattr(scene.render, "stamp_font_size"):
            scene.render.stamp_font_size = 18
        elif hasattr(scene.render, "use_stamp_font_size"):
            scene.render.use_stamp_font_size = 18
        scene.frame_start = frame_start
        scene.frame_end = frame_end
        scene.render.fps = 30
        scene.render.fps_base = 1.0

        for label, cam_obj, out_d in (("FRONT", cam_front, front_dir), ("SIDE", cam_side, side_dir)):
            scene.camera = cam_obj
            scene.render.stamp_note_text = label
            scene.render.filepath = str(out_d / "frame_")
            bpy.ops.render.render(animation=True)

        ffmpeg = _find_ffmpeg()
        if ffmpeg:
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-framerate", "30",
                "-start_number", str(frame_start),
                "-i", str(front_dir / "frame_%04d.png"),
                "-framerate", "30",
                "-start_number", str(frame_start),
                "-i", str(side_dir / "frame_%04d.png"),
                "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]",
                "-map", "[v]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                str(out_mp4),
            ]
            subprocess.run(cmd, check=True)
            print(f"[PREVIEW][OK] Saved side-by-side MP4: {out_mp4} (ffmpeg={ffmpeg})")
        else:
            print(f"[PREVIEW][WARN] ffmpeg not found; PNG frames saved in {front_dir} and {side_dir}")
    finally:
        for bname, old_hide in ball_hide_orig.items():
            bobj = bpy.data.objects.get(bname)
            if bobj is not None:
                bobj.hide_render = old_hide
        scene.camera = orig_cam
        scene.render.engine = orig_engine
        scene.render.resolution_x, scene.render.resolution_y = orig_rx, orig_ry
        scene.render.resolution_percentage = orig_pct
        scene.render.image_settings.file_format = orig_fmt
        scene.render.filepath = orig_fp
        scene.render.use_stamp = orig_stamp
        scene.render.use_stamp_frame = orig_stamp_frame
        scene.render.use_stamp_note = orig_stamp_note
        scene.render.stamp_note_text = orig_note_txt
        scene.frame_start, scene.frame_end = orig_fs, orig_fe
        for cobj in temp_cams:
            bpy.data.objects.remove(cobj, do_unlink=True)


def run_stitch(scene: Any, rig: Any, recipe: Dict[str, Any]) -> None:
    segs = recipe.get("segments") or []
    if not segs:
        raise ValueError("Recipe 'segments' is empty.")
    root_bone = str(recipe.get("root_bone") or "c_root_master.x")
    out_action_name = str(recipe.get("output_action") or "stitched_action")
    ground_clamp_z = recipe.get("ground_clamp_z")
    out_blend = _resolve_path(recipe.get("output_blend") or r"%TEMP%\overturbo_stitch_test\player_stitch_test.blend")
    out_mp4 = _resolve_path(recipe.get("output_preview_mp4") or r"%TEMP%\overturbo_stitch_test\preview_stitch.mp4")
    do_preview = bool(recipe.get("preview", False))
    compare_bones = list(recipe.get("compare_bones") or DEFAULT_COMPARE_BONES)

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    act_names = list(dict.fromkeys(str(s["action"]) for s in segs))
    keyed_bones, custom_props = _discover_channels(act_names)
    print(f"[STITCH] Discovered {len(keyed_bones)} keyed bones, {len(custom_props)} custom props across {act_names}")

    # Sample segments with optional lock frames
    final_samples: List[Dict[str, Any]] = []
    seam_markers: List[Dict[str, Any]] = []

    for seg_idx, seg in enumerate(segs):
        act_name = str(seg["action"])
        act = bpy.data.actions.get(act_name)
        if act is None:
            raise KeyError(f"Action not found: {act_name}")
        fs, fe = int(seg["frame_start"]), int(seg["frame_end"])
        blend_in = int(seg.get("blend_in", 0)) if seg_idx > 0 else 0
        align_xy = bool(seg.get("align_root_xy", False)) if seg_idx > 0 else False
        align_yaw = bool(seg.get("align_root_yaw", False)) if seg_idx > 0 else False

        seg_samples = [
            _sample_rig_pose(scene, rig, act, f, keyed_bones, custom_props)
            for f in range(fs, fe + 1)
        ]

        if seg.get("lock_first_frame_from"):
            la, lf = _parse_frame_ref(seg["lock_first_frame_from"])
            seg_samples[0] = _sample_rig_pose(scene, rig, bpy.data.actions[la], lf, keyed_bones, custom_props)
        if seg.get("lock_last_frame_from"):
            la, lf = _parse_frame_ref(seg["lock_last_frame_from"])
            seg_samples[-1] = _sample_rig_pose(scene, rig, bpy.data.actions[la], lf, keyed_bones, custom_props)

        if seg_idx > 0 and (align_xy or align_yaw) and final_samples:
            prev_s = final_samples[-1]
            curr_s = seg_samples[0]
            wm_prev = _root_world_matrix_from_sample(rig, root_bone, prev_s)
            wm_curr = _root_world_matrix_from_sample(rig, root_bone, curr_s)

            # Compute yaw delta from spine XY direction (more stable than root local axis on dives)
            _apply_pose_sample(rig, prev_s, {})
            snap_prev = {bn: (rig.matrix_world @ rig.pose.bones[bn].head).copy() for bn in compare_bones if bn in rig.pose.bones}
            _apply_pose_sample(rig, curr_s, {})
            snap_curr = {bn: (rig.matrix_world @ rig.pose.bones[bn].head).copy() for bn in compare_bones if bn in rig.pose.bones}

            yaw_prev = _spine_xy_yaw(snap_prev, root_bone)
            yaw_curr = _spine_xy_yaw(snap_curr, root_bone)
            yaw_delta = _wrap_angle_rad(yaw_prev - yaw_curr) if align_yaw else 0.0
            rot_z = Matrix.Rotation(yaw_delta, 4, "Z")

            pivot = wm_curr.translation.copy()
            target_xy = wm_prev.translation.copy() if align_xy else pivot.copy()

            for s_item in seg_samples:
                wm_i = _root_world_matrix_from_sample(rig, root_bone, s_item)
                rel = wm_i.translation - pivot
                rel_rot = (rot_z.to_3x3() @ Vector((rel.x, rel.y, 0.0)))
                new_t = Vector((
                    target_xy.x + rel_rot.x,
                    target_xy.y + rel_rot.y,
                    wm_i.translation.z,  # Z height never shifted by root alignment!
                ))
                new_r = rot_z.to_3x3() @ wm_i.to_3x3()
                new_wm = new_r.to_4x4()
                new_wm.translation = new_t
                _apply_root_world_transform_to_sample(rig, root_bone, s_item, new_wm)

            print(
                f"[ALIGN] Seg {seg_idx} ({act_name} F{fs}..F{fe}): align_xy={align_xy}, "
                f"align_yaw={align_yaw} (yaw_delta={math.degrees(yaw_delta):+.1f} deg)"
            )

        # Record seam diagnostic before blending
        if seg_idx > 0 and final_samples:
            seam_start_idx = len(final_samples)
            seam_markers.append({
                "seg_idx": seg_idx,
                "from_action": segs[seg_idx - 1]["action"],
                "to_action": act_name,
                "frame_before": seam_start_idx,
                "blend_in": blend_in,
                "align_xy": align_xy,
                "align_yaw": align_yaw,
            })

            if blend_in > 0:
                actual_blend = min(blend_in, len(final_samples), len(seg_samples))
                # Overlap last `actual_blend` frames of prev with first `actual_blend` frames of next
                for k in range(actual_blend):
                    alpha = (k + 1) / float(actual_blend + 1)
                    prev_idx = len(final_samples) - actual_blend + k
                    final_samples[prev_idx] = _blend_samples(final_samples[prev_idx], seg_samples[k], alpha)
                final_samples.extend(seg_samples[actual_blend:])
            else:
                final_samples.extend(seg_samples)
        else:
            final_samples.extend(seg_samples)

    # Create target Blender 5.0.1 layered action via template .copy()
    template_act = bpy.data.actions[str(segs[0]["action"])]
    existing_out = bpy.data.actions.get(out_action_name)
    if existing_out is not None:
        bpy.data.actions.remove(existing_out)
    out_act = template_act.copy()
    out_act.name = out_action_name
    out_act.use_fake_user = True
    _bind_action(rig, out_act)

    cb_out = _get_channelbag(out_act)
    # Remove all existing fcurves cleanly
    for fc in list(cb_out.fcurves):
        cb_out.fcurves.remove(fc)

    # Optional ground clamp across stitched frames
    meshes = _find_rig_meshes(rig) if ground_clamp_z is not None else []
    clamp_lifts: List[Tuple[int, float]] = []
    prev_eulers: Dict[str, Euler] = {}

    if ground_clamp_z is not None:
        clamp_z = float(ground_clamp_z)
        print(f"[CLAMP] Evaluating {len(meshes)} visible rig-bound meshes ({[m.name for m in meshes]}) against Z={clamp_z:+.3f}m...")
        for idx, sample in enumerate(final_samples, 1):
            _apply_pose_sample(rig, sample, prev_eulers)
            dg = bpy.context.evaluated_depsgraph_get()
            mz = _eval_min_mesh_z(dg, meshes)
            if mz is not None and mz < clamp_z:
                lift = clamp_z - mz
                wm = _root_world_matrix_from_sample(rig, root_bone, sample)
                wm.translation.z += lift
                _apply_root_world_transform_to_sample(rig, root_bone, sample, wm)
                clamp_lifts.append((idx, lift))

    # Write final keyframes to Blender 5.0.1 ActionChannelbag
    prev_eulers.clear()
    scene.frame_start = 1
    scene.frame_end = len(final_samples)
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    for idx, sample in enumerate(final_samples, 1):
        _apply_pose_sample(rig, sample, prev_eulers)
        for bn in sample["bones"].keys():
            pb = rig.pose.bones.get(bn)
            if pb is None:
                continue
            pb.keyframe_insert(data_path="location", frame=idx)
            pb.keyframe_insert(data_path="scale", frame=idx)
            if pb.rotation_mode == "QUATERNION":
                pb.keyframe_insert(data_path="rotation_quaternion", frame=idx)
            else:
                pb.keyframe_insert(data_path="rotation_euler", frame=idx)
        for (bn, prop), val in sample["props"].items():
            pb = rig.pose.bones.get(bn)
            if pb is not None and prop in pb:
                pb.keyframe_insert(data_path=f'["{prop}"]', frame=idx)

    # Diagnostics
    max_euler_jump = 0.0
    max_euler_info = ""
    max_body_jump = 0.0
    max_body_info = ""
    max_root_jump = 0.0
    max_root_info = ""
    for i in range(1, len(final_samples)):
        s_prev, s_curr = final_samples[i - 1], final_samples[i]
        # Root jump
        if root_bone in s_prev["bones"] and root_bone in s_curr["bones"]:
            wm1 = _root_world_matrix_from_sample(rig, root_bone, s_prev)
            wm2 = _root_world_matrix_from_sample(rig, root_bone, s_curr)
            rj = (wm2.translation - wm1.translation).length
            if rj > max_root_jump:
                max_root_jump = rj
                max_root_info = f"F{i}->F{i+1}"
        # Max angular jump across keyed bones (via quaternion angle)
        for bn in keyed_bones:
            if bn not in s_prev["bones"] or bn not in s_curr["bones"]:
                continue
            q1 = s_prev["bones"][bn]["quat"].normalized()
            q2 = s_curr["bones"][bn]["quat"].normalized()
            dot = max(-1.0, min(1.0, abs(q1.dot(q2))))
            ang_deg = math.degrees(2.0 * math.acos(dot))
            if ang_deg > max_euler_jump:
                max_euler_jump = ang_deg
                max_euler_info = f"{bn} @ F{i}->F{i+1}"
            if (not _is_finger_bone(bn)) and ang_deg > max_body_jump:
                max_body_jump = ang_deg
                max_body_info = f"{bn} @ F{i}->F{i+1}"

    print("\n=== STITCH DIAGNOSTICS ===")
    print(f"output_action: {out_action_name} (frames 1..{len(final_samples)}, 30 fps)")
    print(f"max_bone_rotation_jump (all): {max_euler_jump:.2f} deg ({max_euler_info})")
    print(f"max_bone_rotation_jump (body, no fingers): {max_body_jump:.2f} deg ({max_body_info})")
    print(f"max_root_world_step ({root_bone}): {max_root_jump:.4f} m ({max_root_info})")
    if clamp_lifts:
        max_f, max_l = max(clamp_lifts, key=lambda x: x[1])
        print(f"ground_clamp_z={ground_clamp_z}: lifted {len(clamp_lifts)}/{len(final_samples)} frames, max={max_l:.4f}m @ F{max_f}")
    else:
        print(f"ground_clamp_z={ground_clamp_z}: 0 frames lifted")
    for sm in seam_markers:
        print(f"seam: {sm['from_action']} -> {sm['to_action']} around F{sm['frame_before']} (blend_in={sm['blend_in']}, align_xy={sm['align_xy']}, align_yaw={sm['align_yaw']})")

    # Save test .blend copy (NEVER touching original player.blend!)
    orig_blend = Path(bpy.data.filepath).resolve() if bpy.data.filepath else None
    if orig_blend is not None and out_blend.resolve() == orig_blend:
        raise RuntimeError(f"Refusing to overwrite input blend file: {orig_blend}")
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[SAVED] {out_blend}")

    if do_preview:
        _render_preview_mp4(
            scene,
            rig,
            out_mp4,
            out_blend.parent,
            1,
            len(final_samples),
            hide_ball=bool(recipe.get("preview_hide_ball", False)),
        )


def main() -> None:
    args = _parse_args()
    recipe_path = _resolve_path(args.recipe)
    recipe = json.loads(recipe_path.read_text(encoding="utf-8-sig"))
    scene = bpy.context.scene
    rig = bpy.data.objects.get("rig")
    if rig is None or rig.type != "ARMATURE":
        raise RuntimeError("Armature 'rig' not found in blend file.")
    if args.analyze_only:
        run_analyze(scene, rig, recipe)
    else:
        run_stitch(scene, rig, recipe)


if __name__ == "__main__":
    main()
