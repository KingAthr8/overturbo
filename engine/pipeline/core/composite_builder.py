import copy

try:
    from core.common import normalize_view_id
except ImportError:
    from engine.pipeline.core.common import normalize_view_id


def _resolve_home_club(timeline: dict, bg_ctx: dict) -> str:
    render = timeline.get("render") or {}
    world = timeline.get("world") or {}
    mc = render.get("match_context") or timeline.get("match_context") or {}
    pb = timeline.get("playbook") or {}
    cast_home = ((pb.get("cast") or {}).get("home_team") or {}) if isinstance(pb, dict) else {}
    if isinstance(cast_home, str):
        cast_home_id = cast_home
    elif isinstance(cast_home, dict):
        cast_home_id = cast_home.get("club_id") or cast_home.get("team_id") or ""
    else:
        cast_home_id = ""

    for candidate in (
        render.get("home_club"),
        timeline.get("home_club"),
        world.get("home_club"),
        mc.get("home_club"),
        render.get("home_team"),
        world.get("home_team"),
        cast_home_id,
        mc.get("home_team"),
        (bg_ctx or {}).get("home_club"),
    ):
        if candidate and str(candidate).strip():
            return str(candidate).strip().lower().replace(" ", "_").replace("-", "_")
    return ""


def build_composite_job(timeline, template_cfg, bg_ctx, layers):
    job = copy.deepcopy(template_cfg)

    render = timeline["render"]
    world = timeline.get("world") or {}

    job["fps"] = render["fps"]
    job["duration_sec"] = render["duration_sec"]
    job["canvas"] = bg_ctx["canvas"]
    job["view"] = normalize_view_id(bg_ctx["view_id"])
    job["goal_side"] = bg_ctx.get("goal_side") or world.get("goal_side") or "home"

    home_club = _resolve_home_club(timeline, bg_ctx)
    if home_club:
        job["home_club"] = home_club

    stadium_mode = (
        render.get("stadium_mode")
        or world.get("stadium_mode")
        or timeline.get("stadium_mode")
        or (bg_ctx or {}).get("stadium_mode")
    )
    stadium_loop = (
        render.get("stadium_loop")
        if "stadium_loop" in render
        else world.get("stadium_loop", timeline.get("stadium_loop"))
    )
    if stadium_mode:
        job["stadium_mode"] = str(stadium_mode).strip().lower()
    if stadium_loop is not None:
        job["stadium_loop"] = bool(stadium_loop)

    stadium_colors = render.get("stadium_colors") or world.get("stadium_colors") or timeline.get("stadium_colors")
    if isinstance(stadium_colors, dict):
        job["stadium_colors"] = dict(stadium_colors)

    if bg_ctx.get("bg_src"):
        job["bg"] = {
            "src": str(bg_ctx["bg_src"]).replace("\\", "/"),
            "loop": bool(bg_ctx.get("bg_loop", False)),
        }

    job["layers"] = layers

    return job
