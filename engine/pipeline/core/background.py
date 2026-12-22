import json
from pathlib import Path
from .common import load_json, require, normalize_view_id


def resolve_background(world, paths_cfg):
    """
    Löst die Hintergrund-Konfiguration auf.
    NEUE LOGIK: Liest `anchors.json` direkt aus dem View-Ordner (z.B. assets/backgrounds/side_view/anchors.json).
    Die alte, zentrale `pitch_standard.json` wird nicht mehr benötigt.
    """
    view_id = normalize_view_id(require(world, "view_id", "timeline.world"))
    view_cfg = load_background_config(view_id, paths_cfg)
    canvas = require(view_cfg, "canvas", f"anchors.json für View '{view_id}'")
    anchors = view_cfg.get("anchors", {})

    # 3D Camera SSOT Projection fuer front_view / goal_review (verhindert 16m-Line-Clamping)
    player_proj = view_cfg.get("player_projection")
    prop_proj = view_cfg.get("prop_projection")
    if view_id in ("front_view", "goal_review"):
        try:
            from .pitch import get_3d_camera_projection_cfg
            cam_p_proj = get_3d_camera_projection_cfg(view_id, is_prop=False)
            cam_b_proj = get_3d_camera_projection_cfg(view_id, is_prop=True)
            if cam_p_proj:
                player_proj = cam_p_proj
            if cam_b_proj:
                prop_proj = cam_b_proj
        except Exception:
            pass
    if not player_proj:
        try:
            base_dir = Path(__file__).resolve().parent.parent.parent.parent
            defaults = json.loads((base_dir / "config" / "engine" / "player_defaults.json").read_text(encoding="utf-8-sig"))
            is_front = view_id in ("front_view", "goal_review", "cam_front", "front", "cam_back", "back_view")
            vkey = "front_view" if is_front else "side_view"
            player_proj = defaults.get("default_projection", {}).get(vkey, {})
            
            # Dynamically override y_far and y_near from active pitch_anchors.json
            try:
                pitch_anchors = json.loads((base_dir / "config" / "pitch_anchors.json").read_text(encoding="utf-8-sig"))
                if vkey == "side_view":
                    active_anchors = pitch_anchors.get("side_view", {}).get("anchors", {})
                    if "mid_side_up" in active_anchors:
                        player_proj["y_far"] = float(active_anchors["mid_side_up"]["y"])
                    if "mid_side_down" in active_anchors:
                        player_proj["y_near"] = float(active_anchors["mid_side_down"]["y"])
            except Exception:
                pass
        except Exception:
            player_proj = None

    if not prop_proj:
        prop_proj = view_cfg.get("prop_projection")
    if not prop_proj:
        try:
            base_dir = Path(__file__).resolve().parent.parent.parent.parent
            ball_cfg_file = base_dir / "config" / "engine" / "ball_and_shots.json"
            if ball_cfg_file.exists():
                ball_data = json.loads(ball_cfg_file.read_text(encoding="utf-8-sig"))
                is_front = view_id in ("front_view", "goal_review", "cam_front", "front", "cam_back", "back_view")
                vkey = "front_view" if is_front else "side_view"
                ball_def_proj = ball_data.get("ball_render_defaults", {}).get("default_projection", {}).get(vkey)
                if ball_def_proj:
                    prop_proj = dict(ball_def_proj)
                    if player_proj:
                        if "y_far" in player_proj:
                            prop_proj["y_far"] = player_proj["y_far"]
                        if "y_near" in player_proj:
                            prop_proj["y_near"] = player_proj["y_near"]
                        if "scale_far" in player_proj:
                            prop_proj["scale_far"] = player_proj["scale_far"]
                        if "scale_near" in player_proj:
                            prop_proj["scale_near"] = player_proj["scale_near"]
        except Exception:
            prop_proj = None

    return {
        "view_id": view_id,
        "original_view_id": world.get("original_view_id", view_id),
        "goal_side": world.get("goal_side", "home"),
        "canvas": {
            "w": require(canvas, "w", f"canvas in anchors.json für View '{view_id}'"),
            "h": require(canvas, "h", f"canvas in anchors.json für View '{view_id}'"),
        },
        "anchors": anchors,
        "player_projection": player_proj,
        "prop_projection": prop_proj,
        "scale_mul_front": (lambda: (
            float(__import__("json").loads((Path(__file__).resolve().parents[3] / "config" / "engine" / "ball_and_shots.json").read_text(encoding="utf-8-sig")).get("ball_render_defaults", {}).get("scale_mul_front", 0.0798))
            if (Path(__file__).resolve().parents[3] / "config" / "engine" / "ball_and_shots.json").is_file()
            else 0.0798
        ))(),
        "bg_src": next((str(p).replace("\\", "/") for p in [
            Path(paths_cfg.get("assets_root", Path(__file__).resolve().parents[3] / "assets")) / "backgrounds" / view_id / ("away_side" if world.get("goal_side") == "away" else "home_side") / f"field_{'away_side' if world.get('goal_side') == 'away' else 'home_side'}.png",
            Path(paths_cfg.get("assets_root", Path(__file__).resolve().parents[3] / "assets")) / "backgrounds" / view_id / ("away_side" if world.get("goal_side") == "away" else "home_side") / f"pitch_{'away_side' if world.get('goal_side') == 'away' else 'home_side'}.png",
            Path(paths_cfg.get("assets_root", Path(__file__).resolve().parents[3] / "assets")) / "backgrounds" / view_id / "field.png",
            Path(paths_cfg.get("assets_root", Path(__file__).resolve().parents[3] / "assets")) / "backgrounds" / view_id / "1.png",
            Path(paths_cfg.get("assets_root", Path(__file__).resolve().parents[3] / "assets")) / "backgrounds" / view_id / "pitch.png",
        ] if p.exists()), None),
    }


def load_background_config(view_id: str, paths_cfg: dict) -> dict:
    """Loads a background anchor config for a normalized view ID."""
    normalized_view = normalize_view_id(view_id)
    assets_root = Path(require(paths_cfg, "assets_root", "paths"))
    view_dir = assets_root / "backgrounds" / normalized_view
    if not view_dir.is_dir():
        raise FileNotFoundError(f"View-Ordner für '{normalized_view}' nicht gefunden unter: {view_dir}")

    anchor_file = view_dir / "anchors.json"
    if not anchor_file.exists():
        raise FileNotFoundError(f"anchors.json nicht gefunden für View '{normalized_view}' in {view_dir}")

    view_cfg = load_json(anchor_file)
    if not isinstance(view_cfg, dict):
        raise TypeError(f"Anchors-Konfiguration für View '{normalized_view}' muss ein Objekt sein.")
    if "canvas" not in view_cfg:
        raise KeyError(f"Missing 'canvas' in anchors.json for view '{normalized_view}'")

    return view_cfg


def list_background_views(paths_cfg: dict) -> list[str]:
    """Returns all normalized views that have a valid anchors.json file."""
    assets_root = Path(require(paths_cfg, "assets_root", "paths"))
    backgrounds_root = assets_root / "backgrounds"
    if not backgrounds_root.is_dir():
        raise FileNotFoundError(f"Backgrounds-Ordner nicht gefunden: {backgrounds_root}")

    views: list[str] = []
    for child in sorted(backgrounds_root.iterdir()):
        if not child.is_dir():
            continue
        anchor_file = child / "anchors.json"
        if anchor_file.exists():
            views.append(normalize_view_id(child.name))
    return views
