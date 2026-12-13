from typing import Dict, Any
from pipeline.core.common import normalize_view_id

def get_prop_base_scale(render_defaults: Dict[str, Any], bg_ctx: Dict[str, Any]) -> float:
    """
    Calculates the base physical scale for a prop based on the current view.
    Applies the correct perspective multipliers matching the player physics.
    """
    if "scale_mul" not in render_defaults:
        raise KeyError("Missing 'scale_mul' in prop render_defaults")
        
    base_scale = float(render_defaults["scale_mul"])
    
    view_id = bg_ctx.get("view_id", "")
    normalized_view = normalize_view_id(str(view_id))
    
    if normalized_view in ("front_view", "goal_review") and "scale_mul_front" in render_defaults:
        base_scale = float(render_defaults["scale_mul_front"])
    
    return base_scale
