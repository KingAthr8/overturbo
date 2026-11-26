from typing import Any
from pipeline.playbook_helpers import init_base_timeline, get_action_duration

def build_goal_celebration_timeline(playbook: Any, pitch: Any, view_id: str, bg_ctx: dict) -> dict:
    total_duration = 5.0
    
    try:
        paths_cfg = bg_ctx.get("paths_cfg", {})
        action_dur = get_action_duration(playbook.cast.action, paths_cfg)
        if action_dur > 0:
            total_duration = action_dur
    except Exception:
        pass
        
    timeline = init_base_timeline(playbook, total_duration, view_id)
    if "props" not in timeline:
        timeline["props"] = []

    anchors = bg_ctx.get("anchors", {})
    mid_pitch = anchors.get("mid_pitch", {"x": 960, "y": 540})
    
    timeline["camera_track"] = [
        {"t": 0.0, "x": float(mid_pitch["x"]), "y": float(mid_pitch["y"]), "zoom": 1.0},
        {"t": total_duration, "x": float(mid_pitch["x"]), "y": float(mid_pitch["y"]), "zoom": 1.0}
    ]
    
    timeline["entities"].append({
        "entity_id": "celebrating_player",
        "entity_type": "player",
        "player_id": playbook.cast.player,
        "view": "CAM_front",
        "spawn_anchor": "mid_pitch",
        "spawn_offset": {"x": 0.0, "y": 300.0},
        "scale_mul": 1.0,
        "use_projection_scale": False,
        "t_offset": 0.0,
        "actions": [
            {"action_id": playbook.cast.action, "duration_sec": total_duration, "loop_allowed": False}
        ]
    })
    
    if hasattr(playbook, "overlay") and playbook.overlay:
        timeline["render"]["overlay_data"] = playbook.overlay.model_dump()
        
    return timeline
