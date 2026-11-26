# engine/blender_core/action_factory.py
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import bpy  # type: ignore
    import bpy_extras  # type: ignore
    import mathutils  # type: ignore
    HAS_BPY = True
except ImportError:
    bpy = None
    bpy_extras = None
    mathutils = None
    HAS_BPY = False


HUB_POSES = {
    "HUB_IDLE": {"description": "Standard idle standing pose"},
    "HUB_RUN": {"description": "Running cycle contact stride pose"},
    "HUB_GK": {"description": "Goalkeeper ready stance pose"},
    "HUB_GK_BALL": {"description": "Goalkeeper ball holding pose"},
    "GROUND_FIELD": {"description": "Outfield player grounded pose"},
    "GROUND_GK": {"description": "Goalkeeper grounded pose"},
    "GROUND_SIT": {"description": "Goalkeeper sitting up pose"},
}

CARDINAL_CAMERAS = ["CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right"]
DIAGONAL_CAMERAS = ["CAM_front_left", "CAM_front_right", "CAM_back_left", "CAM_back_right"]
STANDARD_CAMERAS = CARDINAL_CAMERAS + DIAGONAL_CAMERAS


# ==============================================================================
# Step 1: Rig & Action Validation
# ==============================================================================

def validate_rig(rig_obj: Any = None) -> Any:
    """
    Validates that the ARP Master Rig 'rig' is present and is an ARMATURE.
    """
    if HAS_BPY and rig_obj is None:
        rig_obj = bpy.data.objects.get("rig")
        if rig_obj is None or rig_obj.type != "ARMATURE":
            raise RuntimeError("Auto-Rig Pro master rig 'rig' (type ARMATURE) not found in scene.")
    return rig_obj


def validate_action_slot_and_fake_user(rig_obj: Any, action_obj: Any) -> Dict[str, Any]:
    """
    Validates that the action can be assigned to Slot 1 (Blender 5.0.1 action slots),
    ensures use_fake_user=True, and checks animation_data.
    """
    report = {
        "action_assigned": False,
        "slot_assigned": False,
        "slot_name": None,
        "use_fake_user": False,
    }

    if not HAS_BPY:
        # Mock validation for standalone / unit tests
        report["action_assigned"] = True
        report["slot_assigned"] = True
        report["slot_name"] = "Slot 1"
        report["use_fake_user"] = True
        return report

    if rig_obj.animation_data is None:
        rig_obj.animation_data_create()

    rig_obj.animation_data.action = action_obj
    report["action_assigned"] = True

    # Blender 5.0.1 action slot support
    if hasattr(action_obj, "slots") and len(action_obj.slots) > 0:
        rig_obj.animation_data.action_slot = action_obj.slots[0]
        report["slot_assigned"] = True
        report["slot_name"] = getattr(action_obj.slots[0], "name", "Slot 1")
    else:
        report["slot_assigned"] = True
        report["slot_name"] = "default"

    # Enforce fake user
    action_obj.use_fake_user = True
    report["use_fake_user"] = True

    try:
        bpy.context.view_layer.update()
    except Exception:
        pass

    return report


def detect_and_fix_euler_flips(
    action_obj: Any = None,
    curves_data: Optional[Dict[str, List[Tuple[float, float]]]] = None,
    threshold_rad: float = 3.14159,
) -> Dict[str, Any]:
    """
    Detects and corrects 2pi Euler rotation jumps (> threshold_rad between adjacent keyframes).
    Works both with Blender FCurves and purely numerical curve data for testing.
    """
    flips_detected = 0
    flips_corrected = 0
    corrected_curves: List[str] = []

    if HAS_BPY and action_obj is not None and hasattr(action_obj, "fcurves"):
        for fcurve in action_obj.fcurves:
            if "rotation_euler" not in fcurve.data_path:
                continue
            kps = fcurve.keyframe_points
            if len(kps) < 2:
                continue
            curve_has_flip = False
            for i in range(1, len(kps)):
                prev_val = kps[i - 1].co[1]
                curr_val = kps[i].co[1]
                diff = curr_val - prev_val
                if abs(diff) > threshold_rad:
                    flips_detected += 1
                    # Correct by multiples of 2*pi
                    turns = round(diff / (2.0 * math.pi))
                    if turns != 0:
                        kps[i].co[1] -= turns * 2.0 * math.pi
                        flips_corrected += 1
                        curve_has_flip = True
            if curve_has_flip:
                corrected_curves.append(f"{fcurve.data_path}[{fcurve.array_index}]")
                fcurve.update()

    elif curves_data is not None:
        # Pure Python numerical path for unit tests and simulation
        for curve_name, points in curves_data.items():
            if len(points) < 2:
                continue
            curve_has_flip = False
            for i in range(1, len(points)):
                t_prev, val_prev = points[i - 1]
                t_curr, val_curr = points[i]
                diff = val_curr - val_prev
                if abs(diff) > threshold_rad:
                    flips_detected += 1
                    turns = round(diff / (2.0 * math.pi))
                    if turns != 0:
                        points[i] = (t_curr, val_curr - turns * 2.0 * math.pi)
                        flips_corrected += 1
                        curve_has_flip = True
            if curve_has_flip:
                corrected_curves.append(curve_name)

    return {
        "flips_detected": flips_detected,
        "flips_corrected": flips_corrected,
        "corrected_curves": corrected_curves,
    }


# ==============================================================================
# Step 2: Hub Harmonization & Cosine Blending
# ==============================================================================

def calculate_cosine_weights(n_frames: int = 4, direction: str = "in") -> List[float]:
    """
    Calculates smooth cosine easing weights over n_frames:
      - 'in':  transitions smoothly from 0.0 to 1.0 (approaching action)
      - 'out': transitions smoothly from 1.0 to 0.0 (approaching hub pose)
    Formula: w(t) = 0.5 * (1 - cos(pi * t / (n - 1))) for t in [0..n-1]
    """
    if n_frames <= 1:
        return [1.0 if direction == "in" else 0.0]

    weights: List[float] = []
    for i in range(n_frames):
        p = i / float(n_frames - 1)
        w = 0.5 * (1.0 - math.cos(math.pi * p))
        if direction == "out":
            w = 1.0 - w
        weights.append(round(w, 5))
    return weights


def blend_values_cosine(
    values: List[float],
    target_value: float,
    edge: str = "start",
    n_frames: int = 4,
) -> List[float]:
    """
    Blends a list of numerical values towards target_value at the specified edge:
      - edge='start': first n_frames blend from target_value to original values
      - edge='end':   last n_frames blend from original values to target_value
    """
    if len(values) < n_frames:
        n_frames = len(values)
    if n_frames <= 0:
        return list(values)

    result = list(values)
    if edge == "start":
        weights = calculate_cosine_weights(n_frames, direction="in")
        for i in range(n_frames):
            w = weights[i]
            # At w=0 (first frame): target_value; at w=1: original result[i]
            result[i] = round((1.0 - w) * target_value + w * result[i], 5)
    elif edge == "end":
        weights = calculate_cosine_weights(n_frames, direction="out")
        offset = len(values) - n_frames
        for i in range(n_frames):
            w = weights[i]
            # At w=1 (start of blend): original; at w=0 (last frame): target_value
            result[offset + i] = round(w * result[offset + i] + (1.0 - w) * target_value, 5)
    return result


# ==============================================================================
# Step 3: 3D to 2D Auto-Anchor Projection
# ==============================================================================

def project_3d_to_canvas_pure(
    coord_3d: Tuple[float, float, float] | List[float],
    cam_name: str,
    canvas_w: int = 1024,
    canvas_h: int = 1080,
) -> Tuple[float, float]:
    """
    Analytical projection fallback matching Blender's 8 cameras:
      - CAM_front, CAM_back, CAM_side_left, CAM_side_right
      - CAM_front_left, CAM_front_right, CAM_back_left, CAM_back_right
    Returns (px_x, px_y) in canvas pixels with (0,0) at top-left.
    """
    x, y, z = coord_3d[0], coord_3d[1], coord_3d[2]
    center_x = canvas_w * 0.5
    ground_y = 900.0 if (canvas_w == 1024 and canvas_h == 1080) else (canvas_h * 0.82)
    scale_factor = ((canvas_h / 1080.0) * 337.5) if canvas_h == 1080 else ((canvas_h / 512.0) * 160.0)

    if cam_name == "CAM_front":
        px_x = center_x + (x * scale_factor)
        px_y = ground_y - (z * scale_factor) + (y * scale_factor * 0.15)
    elif cam_name == "CAM_back":
        px_x = center_x - (x * scale_factor)
        px_y = ground_y - (z * scale_factor) - (y * scale_factor * 0.15)
    elif cam_name == "CAM_side_left":
        px_x = center_x + (y * scale_factor)
        px_y = ground_y - (z * scale_factor) - (x * scale_factor * 0.15)
    elif cam_name == "CAM_side_right":
        px_x = center_x - (y * scale_factor)
        px_y = ground_y - (z * scale_factor) + (x * scale_factor * 0.15)
    elif cam_name == "CAM_front_left":
        px_x = center_x + ((x + y) * 0.7071 * scale_factor)
        px_y = ground_y - (z * scale_factor) + ((-x + y) * 0.7071 * scale_factor * 0.15)
    elif cam_name == "CAM_front_right":
        px_x = center_x + ((x - y) * 0.7071 * scale_factor)
        px_y = ground_y - (z * scale_factor) + ((x + y) * 0.7071 * scale_factor * 0.15)
    elif cam_name == "CAM_back_left":
        px_x = center_x + ((-x + y) * 0.7071 * scale_factor)
        px_y = ground_y - (z * scale_factor) - ((x + y) * 0.7071 * scale_factor * 0.15)
    elif cam_name == "CAM_back_right":
        px_x = center_x - ((x + y) * 0.7071 * scale_factor)
        px_y = ground_y - (z * scale_factor) - ((-x + y) * 0.7071 * scale_factor * 0.15)
    else:
        px_x = center_x + (x * scale_factor)
        px_y = ground_y - (z * scale_factor)

    return round(px_x, 1), round(px_y, 1)


def get_bone_world_pos(rig: Any, bone_name: str) -> Optional[Tuple[float, float, float]]:
    """Returns world translation for a given pose bone if running inside Blender."""
    if HAS_BPY and rig is not None and hasattr(rig, "pose") and bone_name in rig.pose.bones:
        v = rig.matrix_world @ rig.pose.bones[bone_name].matrix.translation
        return (v.x, v.y, v.z)
    return None


def get_anchor_empty_pos(empty_name: str) -> Optional[Tuple[float, float, float]]:
    """Returns world translation for a named ANCHOR_* Empty if running inside Blender."""
    if HAS_BPY:
        obj = bpy.data.objects.get(empty_name)
        if obj is not None:
            v = obj.matrix_world.translation
            return (v.x, v.y, v.z)
    return None


def _apply_offset_3d(
    point: Optional[Tuple[float, float, float]],
    offset_3d: Optional[Tuple[float, float, float]],
) -> Optional[Tuple[float, float, float]]:
    if point is not None and offset_3d is not None and len(offset_3d) == 3:
        return (
            point[0] + float(offset_3d[0]),
            point[1] + float(offset_3d[1]),
            point[2] + float(offset_3d[2]),
        )
    return point


def project_action_anchors(
    rig_obj: Any = None,
    action_obj: Any = None,
    cameras: Optional[List[str]] = None,
    canvas_w: int = 1024,
    canvas_h: int = 1080,
    frame_start: int = 1,
    frame_end: Optional[int] = None,
    contact_frame: Optional[int] = None,
    action_id: str = "action",
    motion_class: str = "run",
    mock_bones_3d: Optional[Dict[str, Tuple[float, float, float]]] = None,
    contact_offset_3d: Optional[Tuple[float, float, float]] = None,
    start_offset_3d: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, Any]:
    """
    Projects 3D bones (sole_center, hand_center, head_top, root) across all 8 cameras onto canvas pixels.
    Generates start_anchor, contact_anchor (if contact_frame given), and end_anchor.
    """
    if cameras is None:
        cameras = STANDARD_CAMERAS

    if frame_end is None:
        frame_end = frame_start + 10

    is_kick = any(k in action_id.lower() or k in motion_class.lower() for k in ["kick", "shot", "chip", "pass", "powershot", "free_kick"])
    is_left = ("_l" in action_id or "left" in action_id.lower()) and not ("_r" in action_id)
    is_gk = "gk" in action_id.lower()
    is_header = "header" in action_id.lower()

    # Collect 3D positions
    start_3d = (0.0, 0.0, 0.0)
    contact_3d = None
    end_3d = (0.0, 0.0, 0.0)

    if HAS_BPY and rig_obj is not None:
        scn = bpy.context.scene
        # Frame start
        scn.frame_set(frame_start)
        bpy.context.view_layer.update()
        fl = get_bone_world_pos(rig_obj, "foot.l")
        fr = get_bone_world_pos(rig_obj, "foot.r")
        if fl and fr:
            start_3d = ((fl[0] + fr[0]) * 0.5, (fl[1] + fr[1]) * 0.5, 0.0)

        # Contact frame
        if contact_frame is not None:
            scn.frame_set(contact_frame)
            bpy.context.view_layer.update()
            if is_header:
                contact_3d = get_anchor_empty_pos("ANCHOR_head")
                if contact_3d is None:
                    hp = get_bone_world_pos(rig_obj, "head.x") or get_bone_world_pos(rig_obj, "c_head.x")
                    if hp:
                        contact_3d = (hp[0], hp[1] - 0.12, hp[2] + 0.05)
            elif is_gk:
                hl = get_anchor_empty_pos("ANCHOR_hand_l") or get_bone_world_pos(rig_obj, "hand.l")
                hr = get_anchor_empty_pos("ANCHOR_hand_r") or get_bone_world_pos(rig_obj, "hand.r")
                if hl and hr:
                    contact_3d = ((hl[0] + hr[0]) * 0.5, (hl[1] + hr[1]) * 0.5, (hl[2] + hr[2]) * 0.5)
                elif hr:
                    contact_3d = hr
                elif hl:
                    contact_3d = hl
            elif is_kick:
                anchor_name = "ANCHOR_foot_l" if is_left else "ANCHOR_foot_r"
                contact_3d = get_anchor_empty_pos(anchor_name)
                if contact_3d is None:
                    f_bone = "foot.l" if is_left else "foot.r"
                    t_bone = "toes_01.l" if is_left else "toes_01.r"
                    pf = get_bone_world_pos(rig_obj, f_bone)
                    pt = get_bone_world_pos(rig_obj, t_bone)
                    if pf and pt:
                        contact_3d = (pf[0] * 0.4 + pt[0] * 0.6, pf[1] * 0.4 + pt[1] * 0.6, pf[2] * 0.4 + pt[2] * 0.6)

        # Frame end
        scn.frame_set(frame_end)
        bpy.context.view_layer.update()
        root_end = get_bone_world_pos(rig_obj, "c_root_master.x") or get_bone_world_pos(rig_obj, "c_root.x")
        if root_end:
            end_3d = root_end

    elif mock_bones_3d is not None:
        start_3d = mock_bones_3d.get("start", (0.0, 0.0, 0.0))
        contact_3d = mock_bones_3d.get("contact")
        end_3d = mock_bones_3d.get("end", (0.0, 0.0, 0.0))

    start_3d = _apply_offset_3d(start_3d, start_offset_3d) or start_3d
    contact_3d = _apply_offset_3d(contact_3d, contact_offset_3d)

    anchors_by_view: Dict[str, Any] = {}

    for cam in cameras:
        cam_anchors: Dict[str, Any] = {}

        # Project using Blender camera if present, otherwise pure analytical pinhole
        if HAS_BPY and bpy.data.objects.get(cam):
            cam_obj = bpy.data.objects[cam]
            scn = bpy.context.scene

            # Start anchor
            uv_start = bpy_extras.object_utils.world_to_camera_view(scn, cam_obj, mathutils.Vector(start_3d))
            cam_anchors["start_anchor"] = {
                "frame": frame_start,
                "anchor": "sole_center",
                "x": round(uv_start.x * canvas_w, 1),
                "y": round((1.0 - uv_start.y) * canvas_h, 1),
                "canvas_w": canvas_w,
                "canvas_h": canvas_h,
            }

            # Contact anchor
            if contact_frame is not None and contact_3d is not None:
                uv_contact = bpy_extras.object_utils.world_to_camera_view(scn, cam_obj, mathutils.Vector(contact_3d))
                target_name = "head_top" if is_header else ("hand_center" if is_gk else "sole_center")
                cam_anchors["contact_anchor"] = {
                    "frame": contact_frame,
                    "anchor": target_name,
                    "x": round(uv_contact.x * canvas_w, 1),
                    "y": round((1.0 - uv_contact.y) * canvas_h, 1),
                    "canvas_w": canvas_w,
                    "canvas_h": canvas_h,
                }

            # End anchor
            uv_end = bpy_extras.object_utils.world_to_camera_view(scn, cam_obj, mathutils.Vector(end_3d))
            cam_anchors["end_anchor"] = {
                "frame": frame_end,
                "anchor": "root",
                "x": round(uv_end.x * canvas_w, 1),
                "y": round((1.0 - uv_end.y) * canvas_h, 1),
                "canvas_w": canvas_w,
                "canvas_h": canvas_h,
            }
        else:
            # Pure analytical projection
            sx, sy = project_3d_to_canvas_pure(start_3d, cam, canvas_w=canvas_w, canvas_h=canvas_h)
            cam_anchors["start_anchor"] = {
                "frame": frame_start,
                "anchor": "sole_center",
                "x": sx,
                "y": sy,
                "canvas_w": canvas_w,
                "canvas_h": canvas_h,
            }
            if contact_frame is not None and contact_3d is not None:
                cx, cy = project_3d_to_canvas_pure(contact_3d, cam, canvas_w=canvas_w, canvas_h=canvas_h)
                target_name = "head_top" if is_header else ("hand_center" if is_gk else "sole_center")
                cam_anchors["contact_anchor"] = {
                    "frame": contact_frame,
                    "anchor": target_name,
                    "x": cx,
                    "y": cy,
                    "canvas_w": canvas_w,
                    "canvas_h": canvas_h,
                }
            ex, ey = project_3d_to_canvas_pure(end_3d, cam, canvas_w=canvas_w, canvas_h=canvas_h)
            cam_anchors["end_anchor"] = {
                "frame": frame_end,
                "anchor": "root",
                "x": ex,
                "y": ey,
                "canvas_w": canvas_w,
                "canvas_h": canvas_h,
            }

        anchors_by_view[cam] = cam_anchors

    return {
        "action_id": action_id,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "contact_frame": contact_frame,
        "canvas_w": canvas_w,
        "canvas_h": canvas_h,
        "anchors_by_view": anchors_by_view,
    }


# ==============================================================================
# SSOT JSON Builder & Exporter
# ==============================================================================

def build_action_ssot_data(
    action_id: str,
    category: str,
    blender_action: str,
    frame_start: int,
    frame_end: int,
    fps: float = 30.0,
    contact_frame: Optional[int] = None,
    start_hub: str = "HUB_RUN",
    end_hub: str = "HUB_RUN",
    anchors_by_view: Optional[Dict[str, Any]] = None,
    motion_class: str = "run",
    semantic_role: Optional[str] = None,
    tags: Optional[List[str]] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Builds the standardized SSOT action JSON structure.
    """
    data: Dict[str, Any] = {
        "action_id": action_id,
        "blender_action": blender_action,
        "category": category,
        "description": description or f"Auto-generated action configuration for '{action_id}'.",
        "timing": {
            "fps": fps,
            "frame_start": frame_start,
            "frame_end": frame_end,
        },
        "hubs": {
            "start_hub": start_hub,
            "end_hub": end_hub,
        },
        "motion_class": motion_class,
        "semantic_role": semantic_role or action_id,
        "tags": tags or ["calibrated", "auto_anchor"],
    }
    if contact_frame is not None:
        data["timing"]["contact_frame"] = contact_frame

    if anchors_by_view:
        data["anchors_by_view"] = anchors_by_view

    return data


def save_action_ssot_json(
    action_data: Dict[str, Any],
    output_path: Optional[Path | str] = None,
    project_root: Optional[Path | str] = None,
) -> Path:
    """
    Saves or updates the action SSOT JSON under config/actions/<category>/<action_id>.json.
    """
    if output_path is None:
        if project_root is None:
            project_root = Path(__file__).resolve().parent.parent.parent
        root = Path(project_root)
        cat = action_data.get("category", "locomotion")
        aid = action_data["action_id"]
        target = root / "config" / "actions" / cat / f"{aid}.json"
    else:
        target = Path(output_path)

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(action_data, f, indent=2, ensure_ascii=False)
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description="OverTurbo Headless Action Factory & Auto-Anchor Calibration")
    ap.add_argument("--action", help="Action identifier (e.g. powershot_r, wall_jump)")
    ap.add_argument("--category", default="locomotion", help="Action category folder")
    ap.add_argument("--blend-hub", choices=list(HUB_POSES.keys()), help="Target hub pose for cosine edge blending")
    ap.add_argument("--blend-edge", choices=["start", "end"], default="start")
    ap.add_argument("--canvas-res", type=int, default=512, help="Canvas resolution width and height")
    ap.add_argument("--dry-run", action="store_true", help="Print schema without writing to disk")
    args = ap.parse_args()

    print(f"=== Action Factory: {args.action or 'all'} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
