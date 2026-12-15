#!/usr/bin/env python3
"""
Batch-Retargeter für die 7 Mixamo-Jubel-Animationen -> Auto-Rig Pro (`blender/player.blend`, 30 fps, In-Place)
inkl. automatischer Erzeugung der 7 Action-JSONs unter `config/actions/celebration/` (`views: ["CAM_front"]`).

Ausführung (headless Blender):
  "C:\tools\Blender Foundation\Blender 5.0\blender.exe" --background --factory-startup ^
      C:\overturbo\blender\player.blend --python C:\overturbo\tools\batch_retarget_celebrations.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import bpy  # type: ignore
from bpy_extras.object_utils import world_to_camera_view  # type: ignore
from mathutils import Vector  # type: ignore

from tools.import_mixamo_to_arp import retarget_fbx_to_arp_action


CELEBRATION_SPECS: List[Tuple[str, str, List[str]]] = [
    ("celebrate_salute", "Salute-Torjubel (Militärgruß) für das 9:16-Act-2-Closeup.", ["celebration", "closeup", "salute"]),
    ("celebrate_thankful", "Dankbarer Torjubel (Blick/Gestik nach oben) für das 9:16-Act-2-Closeup.", ["celebration", "closeup", "thankful"]),
    ("celebrate_sweet", "Lässiger Sweet-Torjubel für das 9:16-Act-2-Closeup.", ["celebration", "closeup", "sweet"]),
    ("celebrate_muskle", "Muskel-Pose-Torjubel (Flex) für das 9:16-Act-2-Closeup.", ["celebration", "closeup", "muskle"]),
    ("celebrate_breakdance", "Breakdance-Torjubel (In-Place mit Z-Bodenbewegung) für das 9:16-Act-2-Closeup.", ["celebration", "closeup", "breakdance", "ground"]),
    ("celebrate_boxing", "Box-Torjubel (Schattenboxen) für das 9:16-Act-2-Closeup.", ["celebration", "closeup", "boxing"]),
    ("celebrate_bow", "Verbeugungs-Torjubel (Bow) für das 9:16-Act-2-Closeup.", ["celebration", "closeup", "bow"]),
]


def _project_bone_to_cam_px(scene: Any, cam_obj: Any, world_pt: Vector, w: int = 1024, h: int = 1080) -> Tuple[float, float]:
    co = world_to_camera_view(scene, cam_obj, world_pt)
    px = round(float(co.x) * w, 1)
    py = round((1.0 - float(co.y)) * h, 1)
    return px, py


def _measure_cam_front_anchors(rig: Any, frame_start: int, frame_end: int) -> Dict[str, Any]:
    scene = bpy.context.scene
    cam = bpy.data.objects.get("CAM_front")
    w = int(scene.render.resolution_x or 1024)
    h = int(scene.render.resolution_y or 1080)
    if cam is None:
        return {
            "start_anchor": {"frame": frame_start, "anchor": "sole_center", "x": 512.0, "y": 740.0, "canvas_w": w, "canvas_h": h},
            "end_anchor": {"frame": frame_end, "anchor": "root", "x": 512.0, "y": 555.0, "canvas_w": w, "canvas_h": h},
        }

    # Start anchor: sole_center at frame_start
    scene.frame_set(frame_start)
    bpy.context.view_layer.update()
    fl = rig.pose.bones.get("foot.l") or rig.pose.bones.get("c_foot_fk.l")
    fr = rig.pose.bones.get("foot.r") or rig.pose.bones.get("c_foot_fk.r")
    if fl and fr:
        pl = rig.matrix_world @ fl.matrix.translation
        pr = rig.matrix_world @ fr.matrix.translation
        sole_w = Vector(((pl.x + pr.x) * 0.5, (pl.y + pr.y) * 0.5, 0.0))
    else:
        sole_w = Vector((0.0, 0.0, 0.0))
    sx, sy = _project_bone_to_cam_px(scene, cam, sole_w, w=w, h=h)

    # End anchor: root at frame_end
    scene.frame_set(frame_end)
    bpy.context.view_layer.update()
    rb = rig.pose.bones.get("c_root_master.x")
    root_w = (rig.matrix_world @ rb.matrix.translation) if rb else Vector((0.0, 0.0, 0.95))
    ex, ey = _project_bone_to_cam_px(scene, cam, root_w, w=w, h=h)

    return {
        "start_anchor": {"frame": frame_start, "anchor": "sole_center", "x": sx, "y": sy, "canvas_w": w, "canvas_h": h},
        "end_anchor": {"frame": frame_end, "anchor": "root", "x": ex, "y": ey, "canvas_w": w, "canvas_h": h},
    }


def main() -> int:
    blend_path = PROJECT_ROOT / "blender" / "player.blend"
    backup_path = PROJECT_ROOT / "blender" / "player_pre_celebrations_backup.blend"
    if blend_path.is_file() and not backup_path.is_file():
        shutil.copy2(blend_path, backup_path)
        print(f"[SAFEGUARD] Backup erstellt: {backup_path}", flush=True)

    fbx_dir = PROJECT_ROOT / "blender" / "mixamo_fbx"
    out_json_dir = PROJECT_ROOT / "config" / "actions" / "celebration"
    out_json_dir.mkdir(parents=True, exist_ok=True)

    rig = bpy.data.objects.get("rig")
    if rig is None:
        raise RuntimeError("ARP Master Rig 'rig' nicht in player.blend gefunden!")

    summary: List[Dict[str, Any]] = []
    for action_id, desc, tags in CELEBRATION_SPECS:
        fbx_path = fbx_dir / f"{action_id}.fbx"
        if not fbx_path.is_file():
            raise FileNotFoundError(f"Mixamo FBX fehlt: {fbx_path}")

        rep = retarget_fbx_to_arp_action(
            fbx_path=fbx_path,
            action_name=action_id,
            in_place=True,
            mirror=False,
            hub_start="none",
            hub_end="none",
            ground_correct=True,
            fps=30,
        )
        f_start = int(rep["frame_start"])
        f_end = int(rep["frame_end"])
        dur_sec = round(float(f_end) / 30.0, 3)

        anchors_front = _measure_cam_front_anchors(rig, f_start, f_end)
        action_json = {
            "action_id": action_id,
            "blender_action": action_id,
            "description": desc,
            "timing": {
                "fps": 30.0,
                "frame_start": f_start,
                "frame_end": f_end,
                "duration_sec": dur_sec,
            },
            "loop": False,
            "views": ["CAM_front"],
            "motion_class": "celebration",
            "semantic_role": "celebration",
            "tags": tags,
            "usage": {
                "allowed_roles": ["field_player"],
                "ball_required": False,
                "supports_ball": False,
            },
            "hubs": {
                "start_hub": "HUB_IDLE",
                "end_hub": "HUB_IDLE",
            },
            "anchors_by_view": {
                "CAM_front": anchors_front,
            },
        }
        out_file = out_json_dir / f"{action_id}.json"
        out_file.write_text(json.dumps(action_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        summary.append({
            "action_id": action_id,
            "frames": f"{f_start}..{f_end}",
            "duration_sec": dur_sec,
            "mapped_bones": rep["mapped_bone_count"],
            "flips_fixed": rep["flip_report"]["flips_corrected"],
            "ground_shift_z": rep["ground_shift_z"],
            "json": str(out_file),
        })
        print(
            f"[CELEB OK] {action_id:<22} | frames={f_start}..{f_end} ({dur_sec:.2f}s) | "
            f"bones={rep['mapped_bone_count']} | shift_z={rep['ground_shift_z']:+.4f}m | "
            f"flips={rep['flip_report']['flips_corrected']}",
            flush=True,
        )

    # Alle 7 neuen Actions sauber in blender/player.blend speichern
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[SAVED] {blend_path} mit {len(summary)} neuen ARP-Celebration-Actions!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
