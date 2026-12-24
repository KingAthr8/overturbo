"""
engine/scripts/project_action_anchors.py

Automatisches 2D-Kamera-Anker-Projektions- und Inspektions-Tool für OverTurbo.
Berechnet aus dem 3D Auto-Rig Pro Skelett ('rig') und dem 'Player_01' Mesh in
'blender/player.blend' über die echten Projektionsmatrizen aller 4 Kameras
(CAM_front, CAM_back, CAM_side_left, CAM_side_right) die exakten 2D-Pixelkoordinaten
für Contact- und Start-Anker (1920x1080).

Verwendung:
    python engine/scripts/project_action_anchors.py --action powershot_r
    python engine/scripts/project_action_anchors.py --category shoots
    python engine/scripts/project_action_anchors.py --category gk
    python engine/scripts/project_action_anchors.py --all
    python engine/scripts/project_action_anchors.py --action powershot_r --apply
"""

import os
import sys
import json
import shutil
import argparse
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass



PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.path_resolver import load_paths_config, resolve_blender_exe

BLEND_FILE = PROJECT_ROOT / "blender" / "player.blend"
ACTIONS_DIR = PROJECT_ROOT / "config" / "actions"


def find_blender() -> Path:
    """Resolves Blender executable portably via path_resolver / env / PATH / paths_config.json."""
    paths_cfg_file = PROJECT_ROOT / "config" / "paths_config.json"
    configured_blender: Optional[str] = None
    if paths_cfg_file.is_file():
        try:
            paths_cfg = load_paths_config(paths_cfg_file)
            configured_blender = paths_cfg.get("blender_exe") or None
        except Exception:
            configured_blender = None

    resolved = resolve_blender_exe(configured=configured_blender, project_root=PROJECT_ROOT)
    if resolved and Path(resolved).is_file():
        return Path(resolved)

    which = shutil.which("blender")
    if which:
        return Path(which)

    raise FileNotFoundError(
        "Blender executable not found. Set OVERTURBO_BLENDER_EXE, install 'blender' on PATH, "
        "or configure external.blender_exe in config/paths_config.json."
    )


def resolve_action_files(category: Optional[str] = None, action_id: Optional[str] = None) -> List[Path]:
    """Finds active target action JSON files based on filters (excludes `_archived` & `preview_pose`)."""
    from engine.pipeline.core.action_library import (
        NON_SELECTABLE_UI_ACTIONS,
        assert_renderable_action,
        get_archived_action_ids,
    )
    from engine.pipeline.core.common import resolve_action_path

    archived_ids = get_archived_action_ids(PROJECT_ROOT)

    def _is_active_action_file(p: Path) -> bool:
        try:
            rel_parts = p.relative_to(ACTIONS_DIR).parts
        except ValueError:
            rel_parts = p.parts
        if "_archived" in rel_parts:
            return False
        if p.stem in NON_SELECTABLE_UI_ACTIONS or p.stem in archived_ids:
            return False
        return True

    if action_id:
        assert_renderable_action(action_id, project_root=PROJECT_ROOT)
        resolved = resolve_action_path(ACTIONS_DIR, action_id, include_archived=False)
        if resolved is None or not resolved.is_file():
            raise FileNotFoundError(f"Action JSON for '{action_id}' not found in {ACTIONS_DIR}")
        return [resolved]

    if category:
        if str(category).strip().lower() == "_archived":
            raise ValueError("Category '_archived' is excluded from anchor projection.")
        cat_dir = ACTIONS_DIR / category
        if not cat_dir.is_dir():
            raise FileNotFoundError(f"Category directory '{category}' not found in {ACTIONS_DIR}")
        return [p for p in sorted(cat_dir.glob("*.json")) if _is_active_action_file(p)]

    # Return all active action files (strictly excluding `_archived` & `preview_pose`)
    return [p for p in sorted(ACTIONS_DIR.rglob("*.json")) if _is_active_action_file(p)]


BLENDER_WORKER_SCRIPT = """
import bpy
import bpy_extras
import mathutils
import sys
import json

def get_bone_world_pos(rig, bone_name):
    if bone_name in rig.pose.bones:
        return rig.matrix_world @ rig.pose.bones[bone_name].matrix.translation
    return None

def get_anchor_empty_pos(empty_name):
    obj = bpy.data.objects.get(empty_name)
    if obj is not None:
        return obj.matrix_world.translation.copy()
    return None

def compute_action_anchors(action_request):
    rig = bpy.data.objects.get("rig")
    if not rig:
        return {"error": "Armature 'rig' not found in blend"}

    action_name = action_request.get("blender_action")
    action_obj = bpy.data.actions.get(action_name)
    if not action_obj:
        return {"error": f"Blender Action '{action_name}' not found"}

    if rig.animation_data is None:
        rig.animation_data_create()
    rig.animation_data.action = action_obj
    if hasattr(action_obj, "slots") and len(action_obj.slots) > 0:
        rig.animation_data.action_slot = action_obj.slots[0]

    scn = bpy.context.scene
    scn.render.resolution_x = 1024
    scn.render.resolution_y = 1080
    scn.render.resolution_percentage = 100

    cams = [
        "CAM_front",
        "CAM_back",
        "CAM_side_left",
        "CAM_side_right",
        "CAM_front_left",
        "CAM_front_right",
        "CAM_back_left",
        "CAM_back_right",
    ]
    cam_objs = {c: bpy.data.objects.get(c) for c in cams}
    for c, obj in cam_objs.items():
        if not obj:
            return {"error": f"Camera '{c}' not found in blend"}

    timing = action_request.get("timing", {})
    contact_frame = timing.get("contact_frame")
    frame_start = timing.get("frame_start", 1)
    frame_end = timing.get("frame_end", int(action_obj.frame_range[1]))
    motion_class = action_request.get("motion_class", "")
    act_id = action_request.get("action_id", "")

    # Determine contact target bone(s)
    # 1. Kicks: right foot vs left foot
    is_left_foot = ("_l" in act_id or "left" in act_id.lower()) and not ("_r" in act_id)
    is_kick = any(k in motion_class.lower() or k in act_id.lower() for k in ["kick", "shot", "chip", "pass", "powershot", "free_kick"])
    is_gk = "gk" in act_id.lower() or "keeper" in action_request.get("tags", [])
    is_header = "header" in act_id.lower()

    results = {
        "action_id": act_id,
        "blender_action": action_name,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "contact_frame": contact_frame,
        "anchors_by_view": {}
    }

    # Evaluate Contact Frame
    if contact_frame is not None:
        scn.frame_set(int(contact_frame))
        bpy.context.view_layer.update()

        contact_3d = None
        if is_header:
            # Forehead empty (fallback to head bone + world offset)
            contact_3d = get_anchor_empty_pos("ANCHOR_head")
            if contact_3d is None:
                p_head = get_bone_world_pos(rig, "head.x") or get_bone_world_pos(rig, "c_head.x")
                if p_head:
                    # Slight forehead forward offset (-Y in character local space)
                    contact_3d = p_head + mathutils.Vector((0.0, -0.12, 0.05))
        elif is_gk:
            # Hands midpoint via empties (fallback to hand bones)
            p_hr = get_anchor_empty_pos("ANCHOR_hand_r") or get_bone_world_pos(rig, "hand.r")
            p_hl = get_anchor_empty_pos("ANCHOR_hand_l") or get_bone_world_pos(rig, "hand.l")
            if p_hr and p_hl:
                contact_3d = (p_hr + p_hl) * 0.5
            elif p_hr:
                contact_3d = p_hr
            elif p_hl:
                contact_3d = p_hl
        elif is_kick:
            # Striking foot: empty (fallback to instep weighted midpoint of foot and toes_01)
            anchor_name = "ANCHOR_foot_l" if is_left_foot else "ANCHOR_foot_r"
            contact_3d = get_anchor_empty_pos(anchor_name)
            if contact_3d is None:
                f_bone = "foot.l" if is_left_foot else "foot.r"
                t_bone = "toes_01.l" if is_left_foot else "toes_01.r"
                p_f = get_bone_world_pos(rig, f_bone)
                p_t = get_bone_world_pos(rig, t_bone)
                if p_f and p_t:
                    # 60% toes, 40% foot = instep sweet spot
                    contact_3d = p_f * 0.4 + p_t * 0.6
                elif p_t:
                    contact_3d = p_t
                elif p_f:
                    contact_3d = p_f

        c_off_3d = action_request.get("contact_offset_3d")
        if contact_3d is not None and isinstance(c_off_3d, (list, tuple)) and len(c_off_3d) == 3:
            contact_3d = contact_3d + mathutils.Vector((float(c_off_3d[0]), float(c_off_3d[1]), float(c_off_3d[2])))

        if contact_3d:
            results["contact_3d"] = [round(v, 4) for v in contact_3d]

    # Evaluate Start Frame (sole/ground contact)
    scn.frame_set(int(frame_start))
    bpy.context.view_layer.update()
    p_fl = get_bone_world_pos(rig, "foot.l")
    p_fr = get_bone_world_pos(rig, "foot.r")
    if p_fl and p_fr:
        start_3d = (p_fl + p_fr) * 0.5
        start_3d.z = 0.0 # Sole level on the pitch
    else:
        start_3d = mathutils.Vector((0.0, 0.0, 0.0))
    s_off_3d = action_request.get("start_offset_3d")
    if isinstance(s_off_3d, (list, tuple)) and len(s_off_3d) == 3:
        start_3d = start_3d + mathutils.Vector((float(s_off_3d[0]), float(s_off_3d[1]), float(s_off_3d[2])))
    results["start_3d"] = [round(v, 4) for v in start_3d]

    # Evaluate End Frame (root position)
    scn.frame_set(int(frame_end))
    bpy.context.view_layer.update()
    root_end = get_bone_world_pos(rig, "c_root_master.x") or get_bone_world_pos(rig, "c_root.x") or get_bone_world_pos(rig, "root.x")
    if root_end:
        end_3d = root_end
    else:
        end_3d = mathutils.Vector((0.0, 0.0, 0.0))
    results["end_3d"] = [round(v, 4) for v in end_3d]

    # Project to each camera (Safe Canvas 1024x1080)
    for cam_name, cam_obj in cam_objs.items():
        results["anchors_by_view"][cam_name] = {}
        
        # Start anchor
        uv_start = bpy_extras.object_utils.world_to_camera_view(scn, cam_obj, start_3d)
        results["anchors_by_view"][cam_name]["start_anchor"] = {
            "frame": int(frame_start),
            "anchor": "sole_center",
            "x": round(uv_start.x * 1024.0, 1),
            "y": round((1.0 - uv_start.y) * 1080.0, 1),
            "canvas_w": 1024,
            "canvas_h": 1080
        }

        # Contact anchor
        if contact_frame is not None and "contact_3d" in results:
            c_pos = mathutils.Vector(results["contact_3d"])
            uv_contact = bpy_extras.object_utils.world_to_camera_view(scn, cam_obj, c_pos)
            results["anchors_by_view"][cam_name]["contact_anchor"] = {
                "frame": int(contact_frame),
                "anchor": "head_top" if is_header else ("hand_center" if is_gk else "sole_center"),
                "x": round(uv_contact.x * 1024.0, 1),
                "y": round((1.0 - uv_contact.y) * 1080.0, 1),
                "canvas_w": 1024,
                "canvas_h": 1080
            }

        # End anchor
        uv_end = bpy_extras.object_utils.world_to_camera_view(scn, cam_obj, end_3d)
        results["anchors_by_view"][cam_name]["end_anchor"] = {
            "frame": int(frame_end),
            "anchor": "root",
            "x": round(uv_end.x * 1024.0, 1),
            "y": round((1.0 - uv_end.y) * 1080.0, 1),
            "canvas_w": 1024,
            "canvas_h": 1080
        }

    # Keeper Freeze Rule Verification
    if is_gk:
        # Check end frames
        scn.frame_set(int(frame_end))
        bpy.context.view_layer.update()
        root_end_pos = get_bone_world_pos(rig, "c_root.x") or get_bone_world_pos(rig, "root.x")
        
        # Check frame_end - 1
        if frame_end > frame_start:
            scn.frame_set(int(frame_end - 1))
            bpy.context.view_layer.update()
            root_prev_pos = get_bone_world_pos(rig, "c_root.x") or get_bone_world_pos(rig, "root.x")
            
            if root_end_pos and root_prev_pos:
                drift_x = abs(root_end_pos.x - root_prev_pos.x)
                drift_y = abs(root_end_pos.y - root_prev_pos.y)
                results["keeper_freeze_check"] = {
                    "is_frozen": (drift_x < 0.001 and drift_y < 0.001),
                    "drift_x": round(drift_x, 5),
                    "drift_y": round(drift_y, 5)
                }

    return results

if __name__ == "__main__":
    # Args are passed after '--'
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not args:
        print(json.dumps({"error": "No action requests provided"}))
        sys.exit(1)
    
    request_file = args[0]
    with open(request_file, "r", encoding="utf-8") as f:
        requests = json.load(f)

    all_results = {}
    for req in requests:
        act_id = req.get("action_id")
        all_results[act_id] = compute_action_anchors(req)

    print("__OVERTURBO_RESULT_START__")
    print(json.dumps(all_results, indent=2))
    print("__OVERTURBO_RESULT_END__")
"""


def run_blender_projection(requests: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Runs headless Blender worker script to calculate all 3D-to-2D projections."""
    blender_bin = find_blender()
    scratch_dir = PROJECT_ROOT / "scratch"
    scratch_dir.mkdir(exist_ok=True)
    
    req_file = scratch_dir / "anchor_projection_req.json"
    worker_script_path = scratch_dir / "worker_project_anchors.py"

    with open(req_file, "w", encoding="utf-8") as f:
        json.dump(requests, f, indent=2)

    with open(worker_script_path, "w", encoding="utf-8") as f:
        f.write(BLENDER_WORKER_SCRIPT)

    cmd = [
        str(blender_bin),
        "-b",
        str(BLEND_FILE),
        "--python",
        str(worker_script_path),
        "--",
        str(req_file)
    ]

    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    
    out = res.stdout
    if "__OVERTURBO_RESULT_START__" not in out:
        raise RuntimeError(f"Blender failed to return valid projection results:\n{out}\n{res.stderr}")

    start_idx = out.index("__OVERTURBO_RESULT_START__") + len("__OVERTURBO_RESULT_START__")
    end_idx = out.index("__OVERTURBO_RESULT_END__")
    json_str = out[start_idx:end_idx].strip()
    return json.loads(json_str)


def inspect_and_update(action_files: List[Path], apply: bool = False, backup: bool = True):
    requests = []
    file_map = {}

    for p in action_files:
        try:
            with open(p, "r", encoding="utf-8-sig") as f:
                d = json.load(f)
            act_id = d.get("action_id") or d.get("id") or p.stem
            b_act = d.get("blender_action") or act_id
            timing = d.get("timing", {})
            req = {
                "action_id": act_id,
                "blender_action": b_act,
                "timing": timing,
                "motion_class": d.get("motion_class", ""),
                "tags": d.get("tags", []),
                "contact_offset_3d": d.get("contact_offset_3d"),
                "start_offset_3d": d.get("start_offset_3d"),
            }
            requests.append(req)
            file_map[act_id] = (p, d)
        except Exception as e:
            print(f"[WARN] Failed to read {p}: {e}")

    if not requests:
        print("No actions to process.")
        return

    print(f"\n🚀 Berechne mathematische 2D-Anker für {len(requests)} Aktion(en) über Blender 5.0...")
    results = run_blender_projection(requests)

    cams = [
        "CAM_front",
        "CAM_back",
        "CAM_side_left",
        "CAM_side_right",
        "CAM_front_left",
        "CAM_front_right",
        "CAM_back_left",
        "CAM_back_right",
    ]
    total_actions = len(results)
    actions_with_diff = 0
    updated_actions = 0

    print("\n" + "="*80)
    print(f"{'AKTION':<22} | {'CAM':<14} | {'TYP':<14} | {'IST (x, y)':<18} | {'SOLL (x, y)':<18} | {'DELTA':<8}")
    print("="*80)

    for act_id, res in results.items():
        if "error" in res:
            print(f"❌ {act_id:<20}: {res['error']}")
            continue

        p, orig_data = file_map[act_id]
        abv = orig_data.setdefault("anchors_by_view", {})
        proj_abv = res.get("anchors_by_view", {})
        has_diff = False

        for cam in cams:
            cam_orig = abv.get(cam, {})
            cam_proj = proj_abv.get(cam, {})

            # 1. Contact Anchor
            if "contact_anchor" in cam_proj:
                ca_proj = cam_proj["contact_anchor"]
                ca_orig = cam_orig.get("contact_anchor")
                
                if ca_orig is None:
                    has_diff = True
                    print(f"{act_id:<22} | {cam:<14} | {'contact':<14} | {'FEHLT':<18} | ({ca_proj['x']}, {ca_proj['y']}) | NEW")
                else:
                    dx = round(abs(ca_orig.get("x", 0) - ca_proj["x"]), 1)
                    dy = round(abs(ca_orig.get("y", 0) - ca_proj["y"]), 1)
                    if dx > 1.0 or dy > 1.0:
                        has_diff = True
                        ist_str = f"({ca_orig.get('x')}, {ca_orig.get('y')})"
                        soll_str = f"({ca_proj['x']}, {ca_proj['y']})"
                        delta_str = f"Δx:{dx} Δy:{dy}"
                        print(f"{act_id:<22} | {cam:<14} | {'contact':<14} | {ist_str:<18} | {soll_str:<18} | {delta_str}")

            # 2. Start Anchor
            if "start_anchor" in cam_proj:
                sa_proj = cam_proj["start_anchor"]
                sa_orig = cam_orig.get("start_anchor")
                if sa_orig is not None:
                    dx = round(abs(sa_orig.get("x", 0) - sa_proj["x"]), 1)
                    dy = round(abs(sa_orig.get("y", 0) - sa_proj["y"]), 1)
                    if dx > 2.0 or dy > 2.0:
                        has_diff = True
                        ist_str = f"({sa_orig.get('x')}, {sa_orig.get('y')})"
                        soll_str = f"({sa_proj['x']}, {sa_proj['y']})"
                        delta_str = f"Δx:{dx} Δy:{dy}"
                        print(f"{act_id:<22} | {cam:<14} | {'start':<14} | {ist_str:<18} | {soll_str:<18} | {delta_str}")

        # Check Keeper Freeze
        if "keeper_freeze_check" in res:
            kfc = res["keeper_freeze_check"]
            if not kfc["is_frozen"]:
                print(f"⚠️ [KEEPER_FREEZE_WARNING] {act_id}: Drift erkannt am Action-Ende! (Δx={kfc.get('drift_x', 0)}, Δy={kfc.get('drift_y', 0)})")
            else:
                print(f"✅ [KEEPER_FREEZE_OK] {act_id}: Exakt eingefroren am Ende (Δx={kfc.get('drift_x', 0)}, Δy={kfc.get('drift_y', 0)}).")

        if has_diff:
            actions_with_diff += 1

        if apply:
            # Save backup first before modifying orig_data
            if backup and not str(p).endswith(".bak"):
                bak_p = p.with_suffix(".json.bak")
                with open(bak_p, "w", encoding="utf-8") as f:
                    json.dump(orig_data, f, indent=2)

            # Write back exact anchors for all 8 cameras (1024x1080 Safe Canvas)
            for cam, anchors in proj_abv.items():
                cam_entry = abv.setdefault(cam, {})
                for k, v in anchors.items():
                    existing = cam_entry.get(k, {})
                    merged = dict(existing)
                    merged.update(v)
                    cam_entry[k] = merged

            with open(p, "w", encoding="utf-8") as f:
                json.dump(orig_data, f, indent=2)
            updated_actions += 1

    print("="*80)
    print(f"\n📊 Zusammenfassung:")
    print(f" - Geprüfte Aktionen: {total_actions}")
    print(f" - Aktionen mit Abweichungen: {actions_with_diff}")
    if apply:
        print(f" - Aktualisierte JSON-Dateien: {updated_actions} (Änderungen wurden geschrieben!)")
    else:
        print(f" - Modus: READ-ONLY / DIFF. Führe mit '--apply' aus, um die JSON-Dateien zu aktualisieren.")


def main():
    parser = argparse.ArgumentParser(description="Berechnet automatische 2D-Kamera-Anker aus 3D-Bones.")
    parser.add_argument("--action", type=str, help="Spezifische Action-ID (z. B. powershot_r, gk_jump_catch_r)")
    parser.add_argument("--category", type=str, choices=["shoots", "gk", "defense", "locomotion"], help="Aktions-Kategorie")
    parser.add_argument("--all", action="store_true", help="Alle Aktionen in config/actions prüfen")
    parser.add_argument("--apply", action="store_true", help="Ergebnisse direkt in die Action-JSONs schreiben")
    parser.add_argument("--no-backup", action="store_true", help="Kein .bak Backup vor dem Überschreiben anlegen")

    args = parser.parse_args()

    if not args.action and not args.category and not args.all:
        parser.print_help()
        print("\nBeispiel: python engine/scripts/project_action_anchors.py --category shoots")
        sys.exit(0)

    try:
        action_files = resolve_action_files(category=args.category, action_id=args.action)
        inspect_and_update(action_files, apply=args.apply, backup=not args.no_backup)
    except Exception as e:
        print(f"\n❌ Fehler: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
