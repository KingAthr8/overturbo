from __future__ import annotations

try:
    import bpy  # type: ignore
except ImportError:  # pragma: no cover
    bpy = None  # type: ignore


def get_fcurves(action):
    """
    Blender 5.0+ Slotted Actions compatible helper to retrieve F-Curves
    from action.fcurves (legacy) or action.layers -> strips -> channelbags.
    """
    if action is None:
        return None
    if hasattr(action, "fcurves") and len(action.fcurves) > 0:
        return action.fcurves
    if hasattr(action, "layers"):
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, "channelbags") and len(strip.channelbags) > 0:
                    return strip.channelbags[0].fcurves
                if hasattr(strip, "channelbag") and hasattr(action, "slots") and len(action.slots) > 0:
                    cb = strip.channelbag(action.slots[0])
                    if cb:
                        return cb.fcurves
    return None


def apply_action(armature_obj: bpy.types.Object, action_name: str, debug: bool = False):
    """
    Applies an existing Action (already in the .blend) to the given armature object,
    including Blender 5.0.1 Slotted Action assignment (action.slots[0]).
    """
    if not armature_obj or armature_obj.type != "ARMATURE":
        raise TypeError("apply_action expects an ARMATURE object")

    act = bpy.data.actions.get(action_name)
    if not act:
        lname = action_name.lower()
        for a in bpy.data.actions:
            if a.name.lower() == lname:
                act = a
                break

    if not act:
        raise KeyError(f"Action '{action_name}' not found in bpy.data.actions")

    if not armature_obj.animation_data:
        armature_obj.animation_data_create()

    armature_obj.animation_data.action = act
    if hasattr(act, "slots") and len(act.slots) > 0:
        armature_obj.animation_data.action_slot = act.slots[0]

    try:
        bpy.context.view_layer.update()
    except Exception:
        pass

    if debug:
        slot_info = getattr(armature_obj.animation_data, "action_slot", None)
        print(f"[ACTION] applied '{act.name}' (slot={slot_info}) to '{armature_obj.name}'", flush=True)


def apply_action_to_rig(rig_name: str = "rig", action_name: str = "", frame: int = 1, debug: bool = False):
    """
    Compatibility wrapper used by cmd_render.py.
    - finds the ARP master rig ('rig' prioritized, fallback to rig_name)
    - applies action + slot
    - sets scene frame
    """
    rig = bpy.data.objects.get("rig") or (bpy.data.objects.get(rig_name) if rig_name else None)
    if not rig:
        raise KeyError(f"Rig not found: {rig_name}")
    if rig.type != "ARMATURE":
        raise TypeError(f"Object '{rig.name}' is not an ARMATURE (type={rig.type})")

    res = apply_action(rig, action_name, debug=debug)

    try:
        bpy.context.scene.frame_set(int(frame))
        bpy.context.view_layer.update()
    except Exception:
        pass

    return res
