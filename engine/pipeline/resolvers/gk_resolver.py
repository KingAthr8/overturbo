from typing import Any, Dict, Tuple
from pipeline.core.pitch import Pitch

from pipeline.core.common import resolve_action_path, Z_GK
from pipeline.physics.player_physics import get_player_scale, load_player_config
from pathlib import Path
import json
import math


def _load_gk_physics() -> dict:
    """Lädt config/gk/gk_physics.json stets frisch von der Festplatte. Fallback: leeres Dict."""
    _path = Path(__file__).resolve().parents[3] / "config" / "gk" / "gk_physics.json"
    try:
        return json.loads(_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}

_GK_PHYSICS = _load_gk_physics()

# ── Modul-Level Konstanten (SSOT: config/gk/gk_physics.json) ─────────────────
# Exportiert für andere Module (finesse_shot_timeline, penalty_timeline, …)
GK_SPAWN_Y   = float(_GK_PHYSICS.get("spawn",   {}).get("y",        735.0))
GK_CENTER_X  = float(_GK_PHYSICS.get("spawn",   {}).get("center_x", 960.0))
GK_LANDING_Y = float(_GK_PHYSICS.get("landing", {}).get("y",        755.0))
GK_ROUTE_Y   = round(GK_LANDING_Y - GK_SPAWN_Y, 1)   # = 20.0


# ──────────────────────────────────────────────────────────────────────────────
# POV MIRRORING MATRIX
# Blender action names are from the GK's own perspective (GK faces the camera
# in home_goal_view). The FFmpeg coordinate system is from camera perspective
# → GK's left/right is INVERTED on screen.
#
#   gk_jump_l / gk_jump_short_l  →  GK jumps to HIS left  →  Screen +X (RIGHT)
#   gk_jump_r / gk_jump_short_r  →  GK jumps to HIS right →  Screen -X (LEFT)
# ──────────────────────────────────────────────────────────────────────────────
_GK_POV_SIGN: dict = {
    "gk_jump_l":             +1,
    "gk_jump_r":             -1,
    "gk_jump_short_l":       +1,
    "gk_jump_short_r":       -1,
    "gk_jump_catch_l":       +1,
    "gk_jump_catch_r":       -1,
    "gk_jump_short_catch_l": +1,
    "gk_jump_short_catch_r": -1,
    "gk_jump_l_catch":       +1,
    "gk_jump_r_catch":       -1,
    "gk_jump_short_l_catch": +1,
    "gk_jump_short_r_catch": -1,
    "gk_block_short_l":      +1,
    "gk_block_short_r":      -1,
    "gk_grab_down_l":        +1,
    "gk_grab_down_r":        -1,
    "gk_sidestep_l":         +1,
    "gk_sidestep_r":         -1,
    "gk_save_rebound_l":     +1,
    "gk_save_rebound_r":     -1,
    "gk_run_line_l":         +1,
    "gk_run_line_r":         -1,
}

def gk_pov_screen_sign(action_name: str, is_away_goal: bool = False) -> int:
    """Returns the screen-space X sign (+1 or -1) for a given GK action.

    Across ALL views (front_view, side_view home and away):
      gk_jump_l / gk_sidestep_l (GK moves to HIS left)  -> screen-right (+1)
      gk_jump_r / gk_sidestep_r (GK moves to HIS right) -> screen-left  (-1)
    """
    return _GK_POV_SIGN.get(
        action_name,
        _GK_POV_SIGN.get(action_name.replace("_catch", ""), +1)
    )


def _resolve_gk_club_and_kit(
    playbook: Any,
    bg_ctx: Dict[str, Any] | None = None,
    gk_id: str | None = None,
    gk_cfg: Dict[str, Any] | None = None,
) -> Tuple[str, str, str, Dict[str, Any]]:
    """Resolves (gk_id, gk_club, gk_kit_id, gk_cfg) with project-root & kit-fallback checks."""
    pb_get = playbook.get if isinstance(playbook, dict) else (lambda k, d="": getattr(playbook, k, d))
    def_club = pb_get("defending_team", "") or pb_get("away_team", "")
    atk_club = pb_get("attacking_team", "") or pb_get("home_team", "")
    home_club = pb_get("home_team", "") or pb_get("attacking_team", "")
    if gk_id is None:
        cast_obj = pb_get("cast", None)
        gk_id = (cast_obj.get("gk") if isinstance(cast_obj, dict) else getattr(cast_obj, "gk", None)) or "none"
    if gk_cfg is None:
        gk_cfg = load_player_config(gk_id) or {}

    if def_club and def_club == home_club:
        gk_kit_id = pb_get("home_gk_kit", "") or pb_get("gk_kit", "") or "gk_home"
    else:
        gk_kit_id = pb_get("away_gk_kit", "") or pb_get("gk_kit", "") or "gk_home"

    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir

    root_val = (bg_ctx or {}).get("paths_cfg", {}).get("project_root")
    project_root = Path(root_val) if root_val else Path(__file__).resolve().parents[3]
    _raw_face = pb_get("face_mode", None) or (bg_ctx or {}).get("face_mode") or "stylized"
    if str(_raw_face).strip().lower() in ("", "auto", "none"):
        _raw_face = "stylized"
    eff_face = normalize_face_mode(_raw_face)
    act_dirs = [
        resolve_actions_output_dir(project_root, face_mode=eff_face),
        resolve_actions_output_dir(project_root, face_mode="photo" if eff_face == "stylized" else "stylized"),
    ]

    def _has_rendered_actions(path: Path) -> bool:
        return path.exists() and sum(1 for d in path.iterdir() if d.is_dir()) >= 5

    kit_candidates = []
    for k in (gk_kit_id, "gk_home", "gk_away", "gk"):
        if k and k not in kit_candidates:
            kit_candidates.append(k)

    # [GK_GUARD] Prevent attacking team's GK (e.g. BVB's 'kobel') from standing in defending_team's goal (e.g. FCB)
    if (
        def_club
        and atk_club
        and def_club != atk_club
        and str(gk_id or "").strip().lower() not in ("", "none")
    ):
        _gk_in_def = any(
            _has_rendered_actions(ad / def_club / k / gk_id) or _has_rendered_actions(ad / def_club / gk_id)
            for ad in act_dirs
            for k in kit_candidates
        )
        _gk_cfg_club = str(gk_cfg.get("club_id") or "").strip().lower()
        _gk_in_atk = (_gk_cfg_club == str(atk_club).strip().lower()) or any(
            _has_rendered_actions(ad / atk_club / k / gk_id) or _has_rendered_actions(ad / atk_club / gk_id)
            for ad in act_dirs
            for k in kit_candidates
        )
        if not _gk_in_def and _gk_in_atk:
            _old_gk = gk_id
            _remapped_gk = ""
            try:
                from pipeline.core.matchday_ssot import clamp_player_to_cached_roster
                _cand = clamp_player_to_cached_roster("", def_club, is_gk=True, project_root=project_root)
                if _cand and str(_cand).strip().lower() not in ("", "none", str(_old_gk).strip().lower()):
                    _remapped_gk = str(_cand).strip()
            except Exception:
                _remapped_gk = ""
            if not _remapped_gk:
                # Fallback: first rendered GK folder under def_club
                for ad in act_dirs:
                    for k in kit_candidates:
                        _kdir = ad / def_club / k
                        if _kdir.is_dir():
                            for _sub in sorted(_kdir.iterdir()):
                                if _sub.is_dir() and _has_rendered_actions(_sub):
                                    _remapped_gk = _sub.name
                                    break
                        if _remapped_gk:
                            break
                    if _remapped_gk:
                        break
            if _remapped_gk:
                print(
                    f"[GK_GUARD] cast.gk='{_old_gk}' belongs to attacking_team '{atk_club}', "
                    f"not defending_team '{def_club}' -> remapped to '{_remapped_gk}'",
                    flush=True,
                )
                gk_id = _remapped_gk
                gk_cfg = load_player_config(gk_id) or {}

    club_candidates = []
    for c in (def_club, gk_cfg.get("club_id", "")):
        if c and c not in club_candidates:
            club_candidates.append(c)

    for act_dir in act_dirs:
        for c in club_candidates:
            for k in kit_candidates:
                if _has_rendered_actions(act_dir / c / k / gk_id):
                    return gk_id, c, k, gk_cfg
            if _has_rendered_actions(act_dir / c / gk_id):
                return gk_id, c, gk_kit_id, gk_cfg

    if def_club:
        for k in kit_candidates:
            if (act_dir / def_club / k / gk_id).exists():
                return gk_id, def_club, k, gk_cfg
        if (act_dir / def_club / gk_id).exists():
            return gk_id, def_club, gk_kit_id, gk_cfg

    gk_club = gk_cfg.get("club_id") or def_club or ""
    return gk_id, gk_club, gk_kit_id, gk_cfg



def resolve_gk_action(
    target_side: str,
    is_high: bool,
    is_goal: bool,
    is_front: bool,
    is_away_goal: bool,
    gk_behavior: str,
    use_short_jump: bool = False,
    gk_dive_override: str = None,
    force_correct: bool = False,
    is_corner: bool = False,
    is_down: bool = False,
    is_in_gk_corner: bool = False,
) -> str:
    """Canonical, playbook-independent GK action resolver.

    Determines the correct gk_jump_* action name based on shot direction,
    camera perspective, GK-Ecke (Torwartecke), and GK behaviour.

    Args:
        target_side:      "left" / "right" / "center" (from shooter POV)
        is_high:          True if ball goes to the upper part of the goal
        is_goal:          True if the shot results in a goal
        is_front:         True if camera is in front of the goal (goal_view / striker_view)
        is_away_goal:     True if the attacking team shoots at the away goal
        gk_behavior:      "block" | "catch"
        use_short_jump:   Legacy flag, True when the ball goes into GK corner
        gk_dive_override: Explicit UI override or action id
        force_correct:    GK always jumps to the correct side
        is_corner:        True if targeted at upper corner
        is_down:          True if targeted at lower down area
        is_in_gk_corner:  True if shot goes into the GK's guarded corner (Torwartecke)

    Returns:
        Full action id string, e.g. "gk_block_short_l", "gk_grab_down_r", "gk_jump_l"
    """
    # 0) Explicit full action ID override (e.g. "gk_block_short_l", "gk_grab_down_r", etc.)
    if gk_dive_override and any(str(gk_dive_override).startswith(prefix) for prefix in ("gk_jump", "gk_block", "gk_grab", "gk_sidestep")):
        return str(gk_dive_override)

    in_corner = is_in_gk_corner or use_short_jump

    # 1) Derive screen direction from target side or explicit UI override
    if gk_dive_override and any(k in str(gk_dive_override).lower() for k in ("left", "right", "links", "rechts")):
        gk_should_go_screen_right = any(k in str(gk_dive_override).lower() for k in ("right", "rechts"))
    else:
        target_str = str(target_side).lower()
        if any(k in target_str for k in ("left", "links")):
            ball_goes_screen_right = False
        elif any(k in target_str for k in ("right", "rechts")):
            ball_goes_screen_right = True
        else:
            ball_goes_screen_right = True  # center: default right

        if force_correct or not is_goal or in_corner:
            gk_should_go_screen_right = ball_goes_screen_right
        else:
            # Goal outside GK corner: GK can guess wrong if not force_correct
            gk_should_go_screen_right = not ball_goes_screen_right

    # Universal perspective action mapping across all views:
    # Screen-right (+X) -> GK dives to HIS left  -> "_l"
    # Screen-left  (-X) -> GK dives to HIS right -> "_r"
    side_suffix = "_l" if gk_should_go_screen_right else "_r"

    if in_corner:
        if is_corner or is_high:
            # Corner / High in GK-Ecke:
            if not is_goal and gk_behavior == "catch":
                action_base = "gk_jump_short_catch"
            else:
                action_base = "gk_jump_short"
        else:
            # Down in GK-Ecke:
            if not is_goal and gk_behavior == "catch":
                # Catch -> gk_grab_down (Frames 1-64, contact frame 18, ball in blender)
                action_base = "gk_grab_down"
            else:
                # Block / Goal -> gk_block_short (Frames 1-104, contact frame 44, no ball, no follow-up)
                action_base = "gk_block_short"
    else:
        # Weite Ecke / Far Corner / Central dive:
        if not is_goal and gk_behavior == "catch":
            action_base = "gk_jump_catch"
        elif is_front and (not is_goal) and gk_behavior == "block" and is_down and (not is_high) and (not is_corner):
            # Front-View / goal_review flache Parade (goal_*_down): flacher Boden-Block statt hoch schwebendem gk_jump
            action_base = "gk_block_short"
        else:
            action_base = "gk_jump"

    return f"{action_base}{side_suffix}"





def apply_choreography_template(template_name: str, ctx: dict, fps: float) -> list:
    import copy
    import json
    
    # Lade stets die aktuellste Choreography-Konfiguration frisch von der Platte
    templates = _load_gk_physics().get("choreography", {})
    template = templates.get(template_name, [])
    
    if not template:
        print(f"[GK_ERROR] Choreography template '{template_name}' not found!", flush=True)
        return []

    # Helper function to recursively interpolate strings
    def interpolate(obj):
        if isinstance(obj, str):
            for k, v in ctx.items():
                obj = obj.replace(f"{{{k}}}", str(v))
            # Try to convert to float/int if possible, unless it's an action id
            if obj.replace('.', '', 1).replace('-', '', 1).isdigit() and "{" not in obj:
                val = float(obj)
                if val.is_integer():
                    return int(val)
                return val
            return obj
        elif isinstance(obj, dict):
            return {k: interpolate(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [interpolate(v) for v in obj]
        return obj

    interpolated_actions = interpolate(template)
    
    # Optional cleanup for generated actions
    cleaned = []
    for act in interpolated_actions:
        if act.get("duration_sec", 0) > 0.05:
            cleaned.append(act)
    return cleaned

def _get_drawn_goal_half_width_px(bg_ctx: dict | None, is_side_view: bool, is_away_goal: bool = False) -> float:
    """Returns exact half-width in screen pixels between the drawn goalposts (maps to 3.66 m SSOT)."""
    if is_side_view:
        from pipeline.core.camera_3d import get_side_view_anchors

        _canvas = (bg_ctx or {}).get("canvas") if isinstance(bg_ctx, dict) else None
        _res = (int(_canvas["w"]), int(_canvas["h"])) if isinstance(_canvas, dict) and "w" in _canvas and "h" in _canvas else None
        return float(get_side_view_anchors("away" if is_away_goal else "home", res=_res)["goal_half_width_px"])
    anchors = (bg_ctx.get("anchors") or {}) if isinstance(bg_ctx, dict) else {}
    c_left = anchors.get("left_post_goalline")
    c_right = anchors.get("right_post_goalline")
    if (not c_left or not c_right):
        try:
            cfg_path = Path(__file__).resolve().parents[3] / "config" / "goal_targets.json"
            if cfg_path.exists():
                gt_all = json.loads(cfg_path.read_text(encoding="utf-8"))
                gt_a = (gt_all.get("front_view") or {}).get("anchors") or {}
                c_left = gt_a.get("left_post_goalline")
                c_right = gt_a.get("right_post_goalline")
        except Exception:
            pass
    if isinstance(c_left, dict) and isinstance(c_right, dict) and "x" in c_left and "x" in c_right:
        span = abs(float(c_right["x"]) - float(c_left["x"]))
        if span >= 20.0:
            return round(span * 0.5, 2)
    return 188.75


def get_goalline_slope_dx_dy(bg_ctx: dict, is_away_goal: bool = False) -> float:
    """
    Gibt die Steigung der Torlinie (dx / dy) in der aktuellen View zurück.
    Wenn der GK sich um 1 Pixel in Y bewegt, muss er sich um diesen Wert in X bewegen, 
    um auf der Torlinie zu bleiben.
    """
    if not bg_ctx:
        return 0.0

    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()
    if not is_side_view:
        return 0.0

    from pipeline.core.camera_3d import get_side_view_anchors

    _canvas = bg_ctx.get("canvas") if isinstance(bg_ctx, dict) else None
    _res = (int(_canvas["w"]), int(_canvas["h"])) if isinstance(_canvas, dict) and "w" in _canvas and "h" in _canvas else None
    return float(get_side_view_anchors("away" if is_away_goal else "home", res=_res)["goalline_slope_dx_dy"])

def _keeper_has_action_on_disk(
    club_id: str,
    kit_id: str,
    gk_id: str,
    action_id: str,
    bg_ctx: Dict[str, Any] | None = None,
) -> bool:
    """Prüft, ob ein Keeper die gerenderten Sprite-Assets für `action_id` tatsächlich auf Disk hat.
    Sichert den sauberen Fallback für alle Keeper ohne Pilot-Assets (z. B. die übrigen 17 Keeper)."""
    try:
        from config.path_resolver import resolve_actions_output_dir
        paths_cfg = (bg_ctx or {}).get("paths_cfg") or {}
        project_root = Path(paths_cfg.get("project_root") or Path(__file__).resolve().parents[3])
        face_mode = str((bg_ctx or {}).get("face_mode") or "stylized")
        act_root = Path(resolve_actions_output_dir(project_root, face_mode=face_mode))
        cam_dir = act_root / str(club_id) / str(kit_id) / str(gk_id) / str(action_id) / "CAM_front"
        return (cam_dir / "0001.webp").is_file() or (cam_dir / "0001.png").is_file()
    except Exception:
        return False


def resolve_gk_line_move_action(
    dist_m: float,
    side_suffix: str,
    club_id: str,
    kit_id: str,
    gk_id: str,
    bg_ctx: Dict[str, Any] | None = None,
    min_run_dist_m: float = 1.2,
) -> Tuple[str, float]:
    """Wählt für lange Linien-Wege (> 1.2 m) `gk_run_line_l/_r` (2.31 m/s), sofern der Keeper
    die Assets auf Disk hat (Pilot: `urbig`), und fällt sonst sauber auf `gk_sidestep_l/_r` (1.23 m/s) zurück."""
    sfx = "_l" if str(side_suffix).endswith("_l") or str(side_suffix).lower() in ("l", "left") else "_r"
    if abs(float(dist_m)) > float(min_run_dist_m):
        cand = f"gk_run_line{sfx}"
        if _keeper_has_action_on_disk(club_id, kit_id, gk_id, cand, bg_ctx=bg_ctx):
            return cand, 2.31
    return f"gk_sidestep{sfx}", 1.23


def build_gk_dive_actions(is_goal: bool,
                          gk_jump_action: str,
                          is_front: bool,
                          reaction_delay_sec: float = 0.0,
                          t_kick: float = 0.0,
                          total_duration: float = 6.0,
                          gk_jump_dur: float = 1.6,
                          fps: float = 30.0,
                          bg_ctx: dict = None,
                          use_short_jump: bool = False,
                          is_corner: bool = False,
                          is_high: bool = False,
                          is_away_goal: bool = False,
                          gk_route_x_override: float = None,
                          gk_route_y_override: float = None,
                          mirror_x: bool = False,
                          gk_behavior: str = "block",
                          landing_x_override: float = None,
                          landing_y_override: float = None,
                          gk_jump_f: int = 23,
                          gk_mid_f: int = 28,
                          gk_land_f: int = 45,
                          gk_contact_f: int = 34,
                          gk_contact_y_offset: float = 0.0,
                          use_step_dive: bool = False,
                          step_action: str = "gk_sidestep_r",
                          step_dur: float = 0.567,
                          step_x: float = 0.0,
                          step_y: float = 0.0,
                          gk_start_f: int = 0) -> dict:
    
    gk_contact_y_offset = gk_contact_y_offset / 2.0

    t_gk_start = max(0.0, t_kick + reaction_delay_sec)
    gk_reaction_offset = round(max(0.01, t_gk_start - t_kick), 3) if reaction_delay_sec >= 0 else 0.0

    contact_elapsed_f = max(1, gk_contact_f - gk_start_f)
    jump_elapsed_f = max(0, gk_jump_f - gk_start_f)
    mid_elapsed_f = max(0, gk_mid_f - gk_start_f)
    land_elapsed_f = max(0, gk_land_f - gk_start_f)

    t_jump = jump_elapsed_f / fps
    t_mid = (jump_elapsed_f + contact_elapsed_f) / (2.0 * fps)
    t_land = land_elapsed_f / fps
    t_contact = contact_elapsed_f / fps

    t_target = t_contact

    if reaction_delay_sec < 0:
        flight_dur = max(0.4, (t_gk_start + t_target) - t_kick) 
    else:
        flight_dur = max(0.5, gk_reaction_offset + t_target)
        
    t_goal = t_kick + flight_dur
    t_cut = max(0.1, t_goal - t_gk_start + 0.5)
    
    is_block_short = gk_jump_action.startswith("gk_block_short")
    is_short_jump = bool(use_short_jump or gk_jump_action.startswith("gk_jump_short"))
    if is_block_short:
        if is_goal:
            # Tor: Exakt vor contact_frame (Frame 43 ist der letzte Frame ohne Ball).
            # Da frame_start=1 ist, bedeutet (gk_contact_f - 2) / fps genau 42 Schritte (1.400s),
            # sodass Frame 43 erreicht wird und Frame 44 (mit Ball) NIEMALS aufblitzt!
            gk_jump_cut_frame = max(1, gk_contact_f - 2)
            gk_jump_cut_duration = min(gk_jump_dur, round(gk_jump_cut_frame / fps, 3))
        else:
            # Block: Am contact_frame (Frame 44) treffen und danach zu roll_to_sit wechseln
            gk_jump_cut_frame = gk_contact_f
            gk_jump_cut_duration = min(gk_jump_dur, round(gk_jump_cut_frame / fps, 3))
    elif not is_goal and gk_behavior == "catch":
        # Catch: Führt den Sprung komplett durch (mit Ball in den Händen)
        gk_jump_cut_frame = gk_contact_f
        gk_jump_cut_duration = gk_jump_dur
    else:
        # Tor ODER Block/Save:
        # Exakt am/vor contact_frame wird auf die Folge-Action (roll_to_sit bzw. gk_jump_short_goal_*) gewechselt!
        # Bei Tor vor contact_frame (damit der Ball im Sprite nicht aufblitzt); bei Block am contact_frame.
        if is_goal:
            gk_jump_cut_frame = max(1, gk_contact_f - 2 if is_short_jump else gk_contact_f - 1)
        else:
            gk_jump_cut_frame = max(1, gk_contact_f - 1 if is_short_jump else gk_contact_f)
        if gk_start_f > 1:
            gk_jump_cut_duration = min(gk_jump_dur, round(max(1, gk_jump_cut_frame - gk_start_f) / fps, 3))
        else:
            gk_jump_cut_duration = min(gk_jump_dur, round(gk_jump_cut_frame / fps, 3))
    
    if gk_route_x_override is not None:
        gk_route_x = gk_route_x_override
    else:
        gk_route_x = 0.0

    if mirror_x:
        gk_route_x = -gk_route_x

    if gk_route_y_override is not None:
        gk_route_y = gk_route_y_override
    elif use_short_jump or gk_jump_action.startswith("gk_jump_short"):
        gk_route_y = 0.0
    else:
        from pipeline.resolvers.gk_resolver import GK_ROUTE_Y, GK_SPAWN_Y, GK_LANDING_Y
        gk_route_y = GK_ROUTE_Y   # = 29.5 px

    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower() if bg_ctx else False
    slope_dx_dy = get_goalline_slope_dx_dy(bg_ctx, is_away_goal=is_away_goal) if is_side_view else 0.0
    if is_side_view and gk_route_x_override is None and slope_dx_dy != 0.0:
        gk_route_x += slope_dx_dy * gk_route_y

    if not is_block_short and (use_short_jump or gk_jump_action.startswith("gk_jump_short")):
        if is_goal:
            follow_up_action = "gk_jump_short_goal_r" if "_r" in gk_jump_action else "gk_jump_short_goal_l"
        else:
            # Non-goal saves/blocks stay on gk_jump_short_l/r seamlessly (never switch to a goal clip)
            follow_up_action = gk_jump_action
        roll_action_id = follow_up_action
    else:
        base_action = gk_jump_action.replace("_catch", "").replace("_short", "").replace("_block", "")
        roll_action_id = "roll_to_sit_right" if "_r" in base_action else "roll_to_sit_left"
        follow_up_action = roll_action_id

    # Dynamically find the end frames of the animations to freeze accurately
    import json
    from pipeline.core.common import resolve_action_path
    
    # Try to resolve actions_dir from bg_ctx (paths_cfg or legacy paths) or repo default
    from pathlib import Path
    _paths_dict = (
        (bg_ctx.get("paths_cfg") or bg_ctx.get("paths") or {})
        if isinstance(bg_ctx, dict)
        else {}
    )
    actions_dir = Path(_paths_dict.get(
        "actions_dir",
        Path(__file__).resolve().parents[3] / "config" / "actions"
    ))
        
    jump_end_f = 98  # fallback
    is_goal_follow_up = follow_up_action.startswith("gk_jump_short_goal")
    is_same_jump_follow_up = (follow_up_action == gk_jump_action)
    if is_goal_follow_up:
        roll_start_f = min(76, max(1, gk_jump_cut_frame + 1))
        roll_end_f = 75
        roll_dur = round(max(1, 76 - roll_start_f) / fps, 3)
    elif is_same_jump_follow_up:
        roll_start_f = min(83, max(1, gk_jump_cut_frame + 1))
        roll_end_f = 82
        roll_dur = round(max(1, 83 - roll_start_f) / fps, 3)
    else:
        roll_start_f = 35 # fallback
        roll_end_f = 84  # fallback
        roll_dur = round(50.0 / fps, 3) # fallback
    
    if actions_dir:
        try:
            j_path = resolve_action_path(actions_dir, gk_jump_action)
            if j_path and j_path.exists():
                with open(j_path, "r", encoding="utf-8-sig") as f:
                    j_cfg = json.load(f)
                    jump_end_f = int(j_cfg.get("timing", {}).get("frame_end", jump_end_f)) - 2
            
            r_path = resolve_action_path(actions_dir, roll_action_id)
            if r_path and r_path.exists():
                with open(r_path, "r", encoding="utf-8-sig") as f:
                    r_cfg = json.load(f)
                    if is_goal_follow_up or is_same_jump_follow_up:
                        r_end = int(r_cfg.get("timing", {}).get("frame_end", 76 if is_goal_follow_up else 83))
                        roll_start_f = min(r_end, max(1, gk_jump_cut_frame + 1))
                    else:
                        roll_start_f = int(r_cfg.get("timing", {}).get("frame_start", 35))
                        r_end = int(r_cfg.get("timing", {}).get("frame_end", 85))
                    r_start = roll_start_f
                    roll_end_f = r_end - 1
                    roll_dur = round(max(1, r_end - r_start) / fps, 3)
        except Exception as e:
            print(f"[GK_RESOLVER] Warning loading action timing: {e}", flush=True)

    # Context-Variablen auswerten – nutze Modul-Level-Dict (bereits geladen)

    t_land_actual = t_land
    t_slide_end = round(t_land_actual + (10.0 / fps), 4)

    current_physics = _load_gk_physics()
    default_fwd_y = float(current_physics.get("jump", {}).get("landing_forward_y", 20.0)) if not is_side_view else 0.0

    # SSOT Landing Target für roll_to_sit / Landing:
    target_final_x = landing_x_override if landing_x_override is not None else round(gk_route_x, 2)
    if landing_y_override is not None:
        target_final_y = round(landing_y_override, 2)
    elif not is_side_view:
        target_final_y = default_fwd_y
    elif abs(slope_dx_dy) > 1e-5:
        target_final_y = round(target_final_x / slope_dx_dy, 2)
    else:
        target_final_y = 0.0

    # Apex Z-Achsen-Flugkurve im Mid-Flight (ca. Frame 25 / 0.85s):
    is_corner_or_high = bool(is_corner or is_high)

    # Reach am Frame 34 (bzw. contact_frame / Apex):
    if (use_short_jump or gk_jump_action.startswith("gk_jump_short")) and not is_block_short:
        jump_x_contact_val = round(gk_route_x, 2)
        jump_y_contact_val = round(gk_route_y, 2)
    elif not is_goal and gk_behavior in ("catch", "save", "block"):
        # CATCH / SAVE / BLOCK: Hände (contact_anchor aus PNG-Config) landen am Frame 34/44 exakt am Ball (ball_tx, ball_ty)!
        jump_x_contact_val = round(gk_route_x, 2)
        jump_y_contact_val = round(gk_route_y, 2)
    else:
        # GOAL DIVE:
        jump_x_contact_val = target_final_x
        if is_side_view:
            jump_y_contact_val = target_final_y
        else:
            jump_y_contact_val = round(gk_route_y, 2) if gk_route_y is not None else 0.0

    if use_step_dive:
        # Der Torwart hat während des vorgeschalteten Sidesteps bereits step_x (und in side_view step_y) zurückgelegt!
        # Der nachfolgende Sprung muss nur noch die verbleibende Distanz überbrücken:
        jump_x_contact_val = round(jump_x_contact_val - step_x, 2)
        target_final_x = round(target_final_x - step_x, 2)
        if is_side_view:
            jump_y_contact_val = round(jump_y_contact_val - step_y, 2)
            target_final_y = round(target_final_y - step_y, 2)

    # Exakte native 30fps Flüssigkeit:
    route_slow_factor = 1.0
    
    t_mid_val = round((jump_elapsed_f + contact_elapsed_f) / (2.0 * fps), 3)
    t_contact_val = round(contact_elapsed_f / fps, 3)
    t_land_val = round(land_elapsed_f / fps, 3)
    jump_dur_val = round(gk_jump_cut_duration, 3)
    if (is_goal or is_short_jump or gk_behavior != "catch") and (is_block_short or gk_behavior != "catch"):
        t_contact_val = jump_dur_val

    # Während des Sprungs bewegt sich der Keeper bereits nach vorne (nach unten im 2D, ca. 30% bei Mid, 55% bei Contact):
    # WICHTIG: Bei Catch landet der Kontaktframe exakt am Ball (jump_y_contact_val entspricht ball_ty).
    # Hier darf KEIN zusätzliches Vorwärts-Drift-Offset addiert werden, sonst verfehlen die Hände den Ball!
    # Die Bodenlandung (target_final_y) erfolgt erst danach flüssig beim Abstieg (t_land).
    if gk_behavior == "catch" and not is_goal:
        fwd_contact = 0.0
        fwd_mid = 0.0
    else:
        fwd_contact = round(target_final_y * 0.55, 2) if not is_side_view else 0.0
        fwd_mid = round(target_final_y * 0.30, 2) if not is_side_view else 0.0

    if not is_goal and gk_behavior in ("catch", "save", "block") and not (use_short_jump or gk_jump_action.startswith("gk_jump_short")):
        # Bei Catch / Block / Save in weite Ecke: verzögerte X-Route (35%)
        jump_x_mid_val = round(jump_x_contact_val * 0.35, 2)
    else:
        jump_x_mid_val = round(jump_x_contact_val * 0.50, 2)

    jump_y_mid_val = round(jump_y_contact_val * 0.50 + fwd_mid, 2)
    jump_y_contact_val = round(jump_y_contact_val + fwd_contact, 2)
    if not is_side_view and target_final_y > 0.0 and jump_y_contact_val > target_final_y:
        # Prevent forward-dive Y overshoot above target_final_y so follow-up gk_jump_short_goal_*
        # never applies a negative upward Y-route that detaches the sprite from ground_y/shadow.
        jump_y_contact_val = round(target_final_y, 2)
        jump_y_mid_val = round(min(jump_y_mid_val, jump_y_contact_val * 0.65), 2)

    t_slide_end_val = round(t_land_val + (10.0 / fps), 3)

    # Landung und Rutschen nach dem Contact-Frame (Apex):
    if not is_side_view and is_corner_or_high and abs(jump_y_contact_val) > 20.0 and not is_block_short and not (use_short_jump or gk_jump_action.startswith("gk_jump_short")):
        # Weite Hechtsprünge in die Torecke (gk_jump / gk_jump_catch):
        # Der GK befindet sich am contact_frame (Frame 34 / Apex) in der Luft (z.B. Y = -110px).
        # Von Frame 34 bis Frame 45 (11 Frames Abstieg zum Rasen) trägt der horizontale Impuls (vx)
        # den Keeper weiter in Hechtrichtung, sodass er nicht senkrecht wie ein nasser Sack abstürzt!
        t_flight_up = max(0.1, t_contact - t_jump)
        t_flight_down = max(0.1, t_land - t_contact)
        momentum_ratio = float(current_physics.get("jump", {}).get("corner_dive_descent_ratio", round(min(0.70, max(0.40, t_flight_down / t_flight_up)), 2)))
        extra_x_land = round(jump_x_contact_val * momentum_ratio, 2)
        slide_x_land = round(jump_x_contact_val + extra_x_land, 2)
        
        slide_px = float(current_physics.get("jump", {}).get("corner_dive_slide_px", 20.0))
        sign_dir = 1.0 if jump_x_contact_val >= 0 else -1.0
        slide_x_5f = round(slide_x_land + (sign_dir * slide_px), 2)
        
        jump_y_land = target_final_y
        jump_y_end = target_final_y
    elif (use_short_jump or gk_jump_action.startswith("gk_jump_short")) and not is_block_short and gk_behavior == "catch" and not is_goal:
        current_physics = _load_gk_physics()
        step_corner_px = float(current_physics.get("jump", {}).get("short_jump_step_corner_px", 25.0))
        step_end_f = int(current_physics.get("jump", {}).get("short_jump_step_end_frame", 65))

        if abs(jump_x_contact_val) > 1e-3:
            sign_dir = 1.0 if jump_x_contact_val > 0 else -1.0
        else:
            sign_dir = float(gk_pov_screen_sign(gk_jump_action, is_away_goal))

        slide_x_land = target_final_x
        jump_y_land = target_final_y
        slide_x_5f = round(slide_x_land + (sign_dir * step_corner_px), 2)
        jump_y_end = target_final_y
        t_slide_end_val = round((step_end_f - gk_start_f) / fps, 3)
    else:
        slide_x_land = target_final_x
        jump_y_land = target_final_y
        slide_x_5f = target_final_x
        jump_y_end = target_final_y

    is_grab_down = gk_jump_action.startswith("gk_grab_down")
    if is_grab_down and gk_behavior == "catch" and not is_goal:
        # GK erreicht Catch-Position via Sidestep, verbleibt bis t_contact dort (0.0, 0.0).
        # Die Blender-Animation von gk_grab_down beinhaltet bereits eine Vorwärtsstreckung
        # des Körpers auf den Rasen (+125px im Render, ~22px auf dem Pitch).
        # Daher darf hier KEINE zusätzliche Vorwärts-Route (+20px) addiert werden (Doppelverschiebung!),
        # damit der Torwart exakt auf der einheitlichen Landehöhe (~785px) zum Liegen kommt.
        # Ebenso entfällt ein seitliches Weiterrutschen nach dem Fangen:
        grab_phys = current_physics.get("grab_down", {})
        lateral_slide_x = float(grab_phys.get("lateral_slide_x", 0.0))
        forward_slide_y = float(grab_phys.get("forward_slide_y", 0.0))
        side_sign = 1.0 if "_l" in gk_jump_action else -1.0
        slide_x_land = round(side_sign * lateral_slide_x, 2)
        jump_y_land = forward_slide_y
        slide_x_5f = slide_x_land
        jump_y_end = forward_slide_y

        jump_x_contact_val = 0.0
        jump_y_contact_val = 0.0
        jump_x_mid_val = 0.0
        jump_y_mid_val = 0.0

    # roll_to_sit führt KEINE eigene Route-Verschiebung mehr aus (0.0)!
    follow_up_rel_x = 0.0
    follow_up_rel_y = 0.0
    follow_up_sit_t = round(max(0.1, min(roll_dur, 1.0)), 3)
    follow_up_x_end = 0.0
    follow_up_y_land = 0.0

    # Falling Action / Follow-Up Landing:
    # Berechne den vertikalen Abstieg vom Apex (jump_y_contact_val) bis zur einheitlichen Boden-Landeposition (target_final_y):
    if use_short_jump or gk_jump_action.startswith("gk_jump_short"):
        # gk_jump_short_goal_*: landet sauber in GROUND_SIT:
        t_fall_land_val = round(max(0.05, (28 - roll_start_f) / fps), 3)
        fall_y_land_val = round(target_final_y - jump_y_contact_val, 2)
    elif not is_block_short:
        # Standard dive (gk_jump_l / gk_jump_r) gefolgt von roll_to_sit:
        # Erreicht bei Frame 45 den Boden:
        t_fall_land_val = round(max(0.05, (45 - roll_start_f) / fps), 3)
        fall_y_land_val = round(target_final_y - jump_y_contact_val, 2)
    else:
        # is_block_short (Bodenblock):
        t_fall_land_val = round(max(0.05, (46 - roll_start_f) / fps), 3)
        fall_y_land_val = round(target_final_y - jump_y_contact_val, 2)

    # Berechne die horizontale Weiterbewegung (X-Route) während der Landung (Apex -> Boden-Landespot):
    # Nach dem Kontaktframe (Apex) fällt der Torwart nicht senkrecht herab, sondern trägt seinen
    # horizontalen Sprungimpuls (vx) flüssig weiter bis zur Bodenlandung und rollt sich ab.
    if abs(jump_x_contact_val) > 1e-3:
        fall_sign = 1.0 if jump_x_contact_val > 0 else -1.0
    else:
        fall_sign = float(gk_pov_screen_sign(gk_jump_action, is_away_goal))

    descent_ratio = float(current_physics.get("jump", {}).get("corner_dive_descent_ratio", 0.60))
    ground_slide_px = float(current_physics.get("jump", {}).get("corner_dive_slide_px", 20.0))

    if is_side_view:
        if not is_goal and gk_behavior in ("block", "save") and abs(target_final_x - jump_x_contact_val) > 2.0:
            # Side-View Paraden-Ausrollen ins Feld vor die Torlinie (identisch zur front_view-Tiefe ~1.3m)
            delta_x = target_final_x - jump_x_contact_val
            fall_x_land_val = round(delta_x * 0.78, 2)
            fall_x_end_val = round(delta_x, 2)
        else:
            fall_x_land_val = 0.0
            fall_x_end_val = 0.0
    elif abs(target_final_x - jump_x_contact_val) > 10.0:
        # Explizite Differenz zum World-Space-SSOT Landing-Target:
        # Exakte Endposition = step_x + jump_x_contact_val + fall_x_end_val == landing_x_override!
        delta_x = target_final_x - jump_x_contact_val
        if not is_goal and gk_behavior in ("block", "save", "catch"):
            fall_x_land_val = round(delta_x * 0.78, 2)
            fall_x_end_val = round(delta_x, 2)
        else:
            fall_x_land_val = round(delta_x, 2)
            fall_x_end_val = round(fall_x_land_val + (fall_sign * ground_slide_px * 0.5), 2)
    elif use_short_jump or gk_jump_action.startswith("gk_jump_short"):
        # Kurzer Hechtsprung (gk_jump_short_goal_*):
        fall_x_land_val = round(jump_x_contact_val * 0.35 + (fall_sign * 15.0), 2)
        fall_x_end_val = round(fall_x_land_val + (fall_sign * 10.0), 2)
    elif not is_block_short:
        # Standard Hechtsprung (gk_jump_l / gk_jump_r -> roll_to_sit):
        fall_x_land_val = round(jump_x_contact_val * descent_ratio, 2)
        fall_x_end_val = round(fall_x_land_val + (fall_sign * ground_slide_px), 2)
    else:
        # is_block_short (Bodenblock):
        fall_x_land_val = round(jump_x_contact_val * 0.40, 2)
        fall_x_end_val = round(fall_x_land_val + (fall_sign * 15.0), 2)

    # Freeze-Dauer bis zum Ende des gesamten Videos (geclampt auf Szenendauer)
    effective_step_dur = step_dur if use_step_dive else 0.0
    gk_elapsed = t_gk_start + effective_step_dur + jump_dur_val + roll_dur
    freeze_dur = round(max(0.1, total_duration - gk_elapsed), 3)

    # Context dictionary for JSON interpolation
    # contact_frame (t_contact) is the APEX (Scheitelpunkt) of the jump curve!
    ctx = {
        "t_kick": round(t_kick, 3),
        "t_gk_start": round(t_gk_start, 3),
        "step_action": step_action,
        "step_dur": round(step_dur, 3),
        "step_x": round(step_x, 2),
        "step_y": round(step_y, 2),
        "t_move_start": round((jump_elapsed_f / fps) * route_slow_factor, 3),
        "t_mid": t_mid_val,
        "jump_x_mid": jump_x_mid_val,
        "jump_y_mid": jump_y_mid_val,
        "jump_action": gk_jump_action,
        "gk_jump_f": gk_jump_f,
        "gk_land_f": gk_land_f,
        "t_land": t_land_val,
        "t_slide_end": t_slide_end_val,
        "t_contact": t_contact_val,
        
        "jump_dur": jump_dur_val,
        "jump_x_land": slide_x_land,
        "jump_y_land": jump_y_land,
        "jump_x_end": slide_x_5f,
        "jump_y_end": jump_y_end,
        
        "jump_x_contact": jump_x_contact_val,
        "jump_y_contact": jump_y_contact_val,  # APEX (Scheitelpunkt) at t_contact!
        "jump_freeze_f": jump_end_f,
        
        "follow_up_action": roll_action_id,
        "follow_up_dur": roll_dur,
        "follow_up_start_frame": roll_start_f,
        "follow_up_sit_t": follow_up_sit_t,
        "follow_up_rel_x": follow_up_rel_x,
        "follow_up_rel_y": follow_up_rel_y,
        "follow_up_start": roll_end_f,
        "follow_up_stop": round(max(0.01, min(roll_dur, (45 - roll_start_f) / fps)), 3),
        "follow_up_x_end": follow_up_x_end,
        "follow_up_y_land": follow_up_y_land,
        "t_fall_land": t_fall_land_val,
        "t_slide_stop": round(min(roll_dur, t_fall_land_val + 0.167), 3),
        "fall_x_land": fall_x_land_val,
        "fall_y_land": fall_y_land_val,
        "fall_x_end": fall_x_end_val,
        "freeze_dur": freeze_dur
    }

    # ── Self-contained HUB_GK -> HUB_GK Rebound Save (gk_save_rebound_l / _r) ──
    # Enthält Absprung (F12), Parade (F20), Landung (F37) und geerdetes Aufstehen bis gk_idle (F80)
    # in einer einzigen nahtlosen Action — kein roll_to_sit_* nötig!
    if gk_jump_action.startswith("gk_save_rebound_"):
        sf_reb = max(1, int(gk_start_f or 1))
        reb_full_dur = round(max(0.5, (80 - sf_reb) / fps), 3)
        t_move_s = round(max(0.0, (gk_jump_f - sf_reb) / fps), 3)
        t_c_reb = round(max(t_move_s + 0.05, (gk_contact_f - sf_reb) / fps), 3)
        t_l_reb = round(max(t_c_reb + 0.05, (gk_land_f - sf_reb) / fps), 3)
        reb_routes = [{"t": 0.0, "x": 0.0, "y": 0.0}]
        if t_move_s > 0.01:
            reb_routes.append({"t": t_move_s, "x": 0.0, "y": 0.0})
        reb_routes.append({"t": t_c_reb, "x": round(jump_x_contact_val, 2), "y": round(jump_y_contact_val, 2)})
        reb_routes.append({"t": t_l_reb, "x": round(target_final_x, 2), "y": round(target_final_y, 2)})
        reb_routes.append({"t": reb_full_dur, "x": round(target_final_x, 2), "y": round(target_final_y, 2)})

        gk_actions = []
        if t_gk_start > 0.001:
            gk_actions.append({
                "action_id": "gk_idle",
                "duration_sec": round(t_gk_start, 3),
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_gk_start, 3), "x": 0.0, "y": 0.0}],
            })
        if use_step_dive and effective_step_dur > 0.001:
            gk_actions.append({
                "action_id": step_action,
                "duration_sec": round(effective_step_dur, 3),
                "loop_allowed": False,
                "start_frame": 1,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(effective_step_dur, 3), "x": round(step_x, 2), "y": round(step_y, 2)}],
            })
        gk_actions.append({
            "action_id": gk_jump_action,
            "duration_sec": reb_full_dur,
            "loop_allowed": False,
            "start_frame": sf_reb,
            "end_frame": 80,
            "routes": reb_routes,
        })
        rem_after = round(max(0.0, total_duration - (t_gk_start + effective_step_dur + reb_full_dur)), 3)
        if rem_after > 0.01:
            gk_actions.append({
                "action_id": "gk_idle",
                "duration_sec": rem_after,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem_after, "x": 0.0, "y": 0.0}],
            })
        return {
            "gk_actions": gk_actions,
            "flight_dur": flight_dur,
            "t_goal": t_goal,
            "t_gk_start": t_gk_start,
            "step_dur": effective_step_dur,
        }

    # Decide template
    if is_grab_down and use_step_dive and gk_behavior == "catch" and not is_goal:
        template = "catch_grab_down_step"
        gk_remaining = round(max(0.1, total_duration - (t_gk_start + effective_step_dur + gk_jump_dur)), 3)
        ctx["jump_dur"] = round(gk_jump_dur + gk_remaining, 3)
        ctx["freeze_dur"] = 0.0
    elif is_block_short:
        template = "block_step_dive" if use_step_dive else "block_standard"
    elif not is_goal and gk_behavior == "catch":
        if use_step_dive:
            template = "catch_step_dive"
            gk_remaining = round(max(0.1, total_duration - (t_gk_start + effective_step_dur + gk_jump_dur)), 3)
            ctx["jump_dur"] = round(gk_jump_dur + gk_remaining, 3)
            ctx["freeze_dur"] = 0.0
        else:
            template = "catch"
            gk_remaining = round(max(0.1, total_duration - (t_gk_start + gk_jump_dur)), 3)
            ctx["jump_dur"] = round(gk_jump_dur + gk_remaining, 3)
            ctx["freeze_dur"] = 0.0
    elif use_step_dive:
        template = "block_step_dive"
    else:
        template = "block_short" if (use_short_jump or gk_jump_action.startswith("gk_jump_short")) else "block_standard"

    gk_actions = apply_choreography_template(template, ctx, fps)
    if gk_start_f > 1:
        for _ga in gk_actions:
            if _ga.get("action_id") == gk_jump_action and "start_frame" not in _ga:
                _ga["start_frame"] = int(gk_start_f)
                break

    return {
        "gk_actions": gk_actions,
        "flight_dur": flight_dur,
        "t_goal": t_goal,
        "t_gk_start": t_gk_start,
        "step_dur": effective_step_dur
    }

def _resolve_cross_goalkeeper(
    playbook: Any,
    shot_context: Dict[str, Any],
    pitch: Pitch,
    bg_ctx: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Spezifischer Resolver fuer die Torwart-Bewegung bei Freistoss-Flanken:
    1. Standposition: Der GK startet in seiner Torwartecke (lange Ecke) bei gk_base_x.
    2. Waehrend des Flankenflugs (t_cross_kick bis t_header_contact):
       Der GK fuehrt Sidesteps (gk_sidestep_r / gk_sidestep_l) in Richtung Tormitte (ca. 1258.4) aus.
    3. Ab t_header_contact:
       Der GK springt NICHT mit einem Short-Jump, sondern fuehrt den normalen Hechtsprung (gk_jump_l / gk_jump_r)
       aus, push-off an Frame 16, contact an Frame 34 (t_goal), gefolgt von roll_to_sit.
    """
    t_cross_kick = float(shot_context.get("t_cross_kick", 0.0))
    cross_flight_dur = float(shot_context.get("cross_flight_dur", 1.3))
    t_header_contact = float(shot_context.get("t_kick", t_cross_kick + cross_flight_dur))
    flight_dur = float(shot_context.get("flight_duration", 0.60))
    t_goal = round(t_header_contact + flight_dur, 3)
    t_drop = round(t_goal + 0.3, 3)
    
    total_duration = float(shot_context.get("total_duration", 6.0))
    if "side" in str(bg_ctx.get("view_id", "")).lower():
        gk_view = "CAM_side_left" if bool(shot_context.get("is_away", False)) else "CAM_side_right"
    else:
        from pipeline.playbook_helpers import rotate_cam_view
        gk_view = shot_context.get("gk_view") or rotate_cam_view("CAM_front", str(bg_ctx.get("view_id", "front_view")))
    is_front = "front" in str(bg_ctx.get("view_id", "")).lower() or "goal" in str(bg_ctx.get("view_id", "")).lower()
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()
    is_away = bool(shot_context.get("is_away", False))
    
    gk_base_x = float(shot_context.get("gk_base_x", 1345.0))
    gk_base_y = float(shot_context.get("gk_base_y", GK_SPAWN_Y))
    if is_side_view and "goal_mid_x" not in shot_context and hasattr(pitch, "goal_targets"):
        _lp_c = pitch.goal_targets.get("left_post_goalline", {})
        _rp_c = pitch.goal_targets.get("right_post_goalline", {})
        if "x" in _lp_c and "x" in _rp_c:
            goal_mid_x = (float(_lp_c["x"]) + float(_rp_c["x"])) / 2.0
        else:
            goal_mid_x = gk_base_x
    else:
        goal_mid_x = float(shot_context.get("goal_mid_x", 1258.4))
    
    ball_tx = float(shot_context.get("ball_tx", 960.0))
    ball_ty = float(shot_context.get("ball_ty", 697.1))
    target_side = str(shot_context.get("target_side", "center")).lower()
    is_corner = bool(shot_context.get("is_corner", False) or "corner" in target_side or "high" in target_side)
    is_goal_scored = bool(shot_context.get("is_goal", getattr(playbook, "is_goal", True)))
    gk_behavior = str(shot_context.get("gk_behavior", getattr(playbook, "gk_behavior", "block"))).lower()
    is_corner_playbook = bool(
        shot_context.get("playbook_type") == "corner"
        or getattr(playbook, "playbook_type", "") == "corner"
    )

    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower() if bg_ctx else False
    slope_dy_dx = get_goalline_slope_dx_dy(bg_ctx, is_away_goal=is_away) if is_side_view else 0.0

    # 3. Hechtsprung ab t_header_contact:
    # In side_view nutzen wir gk_jump_r / gk_jump_l (ohne Ball für Tore/Blocks) bzw.
    # gk_jump_catch_* für Catches, gefolgt von roll_to_sit_right / roll_to_sit_left.
    # WICHTIG: gk_jump_short_* darf bei Toren NICHT genutzt werden, da in Frame 27-83
    # ein 3D-Ball im Sprite gerendert ist (Phantom-Ball in Torwarthänden bei Tor!).
    _miss_out_cross = str(shot_context.get("miss_outcome") or getattr(playbook, "outcome", "") or "").strip().lower()
    is_miss_shot = bool(shot_context.get("is_miss", False)) or _miss_out_cross in ("miss_over", "miss_wide")
    dive_to_screen_left = (ball_tx < goal_mid_x)
    is_catch = (not is_miss_shot) and (gk_behavior == "catch" and not is_goal_scored)

    if is_catch:
        dive_action = "gk_jump_catch_r" if dive_to_screen_left else "gk_jump_catch_l"
        roll_action = "roll_to_sit_right" if "_r" in dive_action else "roll_to_sit_left"
    else:
        dive_action = "gk_jump_r" if dive_to_screen_left else "gk_jump_l"
        roll_action = "roll_to_sit_right" if "_r" in dive_action else "roll_to_sit_left"


    gk_actions = []

    if is_corner_playbook:
        # ── Corner Playbook: Torwart startet in der Tormitte (goal_mid_x) ───────────
        # Waehrend des Flankenflugs wartet der GK in der Mitte, fuehrt kurz vor dem
        # Kopfball/Abschluss EINEN kurzen Sidestep in Hechtrichtung aus, und springt
        # anschliessend ab t_header_contact in die Torecke.
        gk_base_x = goal_mid_x
        if dive_to_screen_left:
            step_action = "gk_sidestep_r"
            step_dir_sign = -1.0
        else:
            step_action = "gk_sidestep_l"
            step_dir_sign = 1.0

        _sidestep_cfg = _GK_PHYSICS.get("sidestep", {})
        _step_dur = float(_sidestep_cfg.get("default_duration_sec", 0.567))
        _step_px = float(_sidestep_cfg.get("corner_step_px", 45.0))
        if is_side_view:
            _step_px = 6.0  # Minimized subtle sidestep in side view (scaled to ~78px goal width)
        step_dx = round(step_dir_sign * _step_px, 2)
        step_dy = round(step_dx * slope_dy_dx, 2) if is_side_view else 0.0

        t_pre_step_idle = max(0.04, round(t_header_contact - _step_dur, 3))
        if t_pre_step_idle > 0.02:
            gk_actions.append({
                "action_id": "gk_idle",
                "duration_sec": t_pre_step_idle,
                "start_frame": 0,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": t_pre_step_idle, "x": 0.0, "y": 0.0}
                ]
            })

        gk_actions.append({
            "action_id": step_action,
            "duration_sec": _step_dur,
            "start_frame": 1,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": _step_dur, "x": step_dx, "y": step_dy}
            ]
        })
        gk_root_before_jump_x = round(goal_mid_x + step_dx, 2)

    else:
        # ── FK Flanke: Unveraendert (Start in Torwartecke, 2 Sidesteps zur Mitte) ───
        # 1. Idle in Torwartecke vor der Freistoss-Flanke
        if t_cross_kick > 0.01:
            gk_actions.append({
                "action_id": "gk_idle",
                "duration_sec": round(t_cross_kick, 3),
                "start_frame": 0,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": round(t_cross_kick, 3), "x": 0.0, "y": 0.0}
                ]
            })

        # 2. Linien-Lauf (gk_run_line_*, >1.2m bei 2.31m/s) oder Sidesteps waehrend des Flankenflugs zur Tormitte
        dist_to_mid = goal_mid_x - gk_base_x
        _gk_id_c, _gk_club_c, _gk_kit_c, _ = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx)
        _hw_c = _get_drawn_goal_half_width_px(bg_ctx or {}, is_side_view=is_side_view, is_away_goal=is_away)
        _dist_mid_m = abs(dist_to_mid) / max(10.0, _hw_c) * 3.66
        _line_sfx = "_r" if dist_to_mid < 0 else "_l"
        step_action, _line_ref_speed = resolve_gk_line_move_action(
            _dist_mid_m, _line_sfx, _gk_club_c, _gk_kit_c, _gk_id_c, bg_ctx=bg_ctx
        )
        _is_fast_line_run = step_action.startswith("gk_run_line_")
        _step_dur = round(max(0.45, min(cross_flight_dur - 0.06, _dist_mid_m / _line_ref_speed)), 3) if _is_fast_line_run else 0.567

        total_step_time = _step_dur if _is_fast_line_run else (2 * _step_dur)
        t_pre_step_idle = max(0.04, round(cross_flight_dur - total_step_time, 3))

        if t_pre_step_idle > 0.02:
            gk_actions.append({
                "action_id": "gk_idle",
                "duration_sec": t_pre_step_idle,
                "start_frame": 0,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": t_pre_step_idle, "x": 0.0, "y": 0.0}
                ]
            })

        if _is_fast_line_run:
            _run_dy = round(dist_to_mid * slope_dy_dx, 2) if is_side_view else 0.0
            gk_actions.append({
                "action_id": step_action,
                "duration_sec": _step_dur,
                "loop_allowed": True,
                "start_frame": 1,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": _step_dur, "x": round(dist_to_mid, 2), "y": _run_dy}
                ]
            })
        else:
            step1_dx = round(dist_to_mid * 0.5, 2)
            step1_dy = round(step1_dx * slope_dy_dx, 2) if is_side_view else 0.0
            gk_actions.append({
                "action_id": step_action,
                "duration_sec": _step_dur,
                "start_frame": 1,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": _step_dur, "x": step1_dx, "y": step1_dy}
                ]
            })

            step2_dx = round(dist_to_mid - step1_dx, 2)
            step2_dy = round(step2_dx * slope_dy_dx, 2) if is_side_view else 0.0
            gk_actions.append({
                "action_id": step_action,
                "duration_sec": _step_dur,
                "start_frame": 1,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": _step_dur, "x": step2_dx, "y": step2_dy}
                ]
            })
        gk_root_before_jump_x = goal_mid_x

    gk_id, gk_club, gk_kit_id, gk_cfg = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx)

    if is_miss_shot:
        _elapsed_pre = round(sum(float(a.get("duration_sec", 0.0)) for a in gk_actions), 3)
        _rem_idle = round(max(0.1, total_duration - _elapsed_pre), 3)
        gk_actions.append({
            "action_id": "gk_idle",
            "duration_sec": _rem_idle,
            "start_frame": 0,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": _rem_idle, "x": 0.0, "y": 0.0},
            ],
        })
        for act in gk_actions:
            if not act.get("view"):
                act["view"] = gk_view
        from pipeline.core.action_hubs import insert_hub_bridges_into_actions
        gk_actions = insert_hub_bridges_into_actions(
            gk_actions,
            is_goalkeeper=True,
            default_view=gk_view,
        )
        gk_entity = {
            "entity_id": "player_gk",
            "entity_type": "player",
            "player_id": gk_id,
            "club_id": gk_club,
            "kit_id": gk_kit_id,
            "view": gk_view,
            "spawn_anchor": None,
            "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
            "scale_mul": get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg),
            "z_index": 3100.0 if is_side_view else Z_GK,
            "use_projection_scale": True,
            "actions": gk_actions,
        }
        _t_imp_cross = round(t_header_contact + float(shot_context.get("flight_duration", 0.5)), 3)
        return gk_entity, {"type": "miss", "t_goal": _t_imp_cross, "t_impact": _t_imp_cross, "has_contact": False}

    gk_scale = get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg)

    # Exakter Contact-Anchor aus der Action-Config laden (SSOT):
    paths_cfg = bg_ctx.get("paths_cfg", {})
    base_dir = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent.parent.parent)) if ('paths_cfg' in locals() and paths_cfg.get("project_root")) else Path(__file__).resolve().parents[3]
    actions_dir = base_dir / "config" / "actions"
    from pipeline.playbook_helpers import get_action_contact_screen_offset
    dx_contact, dy_contact = get_action_contact_screen_offset(
        action_id=dive_action,
        view_id=gk_view,
        p_scale=gk_scale,
        actions_dir=actions_dir
    )

    gk_start_x = gk_root_before_jump_x
    gk_start_y = round(gk_base_y + (step_dy if is_corner_playbook else 0.0), 2)

    # Lade Action-Timing (jump_start_frame, contact_frame, jump_end_frame) aus Action-Config (SSOT):
    gk_action_file = resolve_action_path(actions_dir, dive_action)
    jump_start_frame = 16
    jump_contact_frame = 34
    jump_end_frame = 45
    if gk_action_file and gk_action_file.exists():
        try:
            with open(gk_action_file, "r", encoding="utf-8-sig") as f:
                _j_cfg = json.load(f)
            _t = _j_cfg.get("timing", {})
            jump_start_frame = int(_t.get("jump_start_frame", 17)) - 1  # 0-indexed (16)
            jump_contact_frame = int(_t.get("contact_frame", 34))
            jump_end_frame = int(_t.get("jump_end_frame", 45))
        except Exception:
            pass

    fps = 30.0
    t_contact_rel = round(max(1, jump_contact_frame - jump_start_frame) / fps, 3) # 18 frames = 0.600s
    jump_total_dur = round(max(1, jump_end_frame - jump_start_frame) / fps, 3)     # 29 frames = 0.967s

    # 3D logical pitch perspective-aware jump calculation in side_view:
    if is_side_view and hasattr(pitch, "logical_to_screen"):
        base_lx = 52.5 if is_away else -52.5
        fwd_dir = -1.0 if is_away else 1.0

        # In logical pitch coordinates:
        # For Home (-52.5m): near post is +3.66m (+Y), far post is -3.66m (-Y).
        # Screen-left is near post (+Y). Dive to screen-left -> target +Y.
        # For Away (+52.5m): near post is +3.66m (+Y), far post is -3.66m (-Y).
        # Screen-right is near post (+Y). Dive to screen-left -> target -Y.
        if not is_away:
            target_ly = 2.0 if dive_to_screen_left else -2.0
        else:
            target_ly = -2.0 if dive_to_screen_left else 2.0

        if is_catch:
            target_ly *= 1.15

        # Landing: 1.2m forward onto pitch turf in front of goal line
        land_lx = base_lx + (fwd_dir * 1.2)
        land_ly = target_ly
        land_sx, land_sy = pitch.logical_to_screen(land_lx, land_ly)

        # Apex: halfway forward (0.6m), 80% lateral, vertical lift towards ball
        apex_lx = base_lx + (fwd_dir * 0.6)
        apex_ly = target_ly * 0.80
        apex_sx, apex_sy = pitch.logical_to_screen(apex_lx, apex_ly)
        lift_px = min(40.0, max(15.0, abs(ball_ty - gk_base_y) * 0.35))
        apex_sy = apex_sy - lift_px

        jump_x_contact = round(apex_sx - gk_start_x, 2)
        jump_y_contact = round(apex_sy - gk_start_y, 2)
        jump_x_land = round(land_sx - gk_start_x, 2)
        jump_y_land = round(land_sy - gk_start_y, 2)
        target_root_x = round(gk_start_x + jump_x_contact, 2)
        target_root_y = round(gk_start_y + jump_y_contact, 2)
    else:
        if not is_goal_scored:
            target_root_x = ball_tx - dx_contact
            target_root_y = ball_ty - dy_contact
        else:
            _is_deflected_or_tip = bool(
                shot_context.get("is_deflected", False)
                or "fingertip" in str(shot_context.get("shot_modifier") or "").lower()
            )
            if is_side_view:
                goal_miss_x = 14.0 if not _is_deflected_or_tip else 8.0
            else:
                _hw_px_c = _get_drawn_goal_half_width_px(bg_ctx, is_side_view=False, is_away_goal=is_away)
                _min_miss_c = round((_hw_px_c / 3.66) * 0.60, 1) if not _is_deflected_or_tip else 35.0
                goal_miss_x = max(35.0, _min_miss_c)
            sign_dir = -1.0 if dive_to_screen_left else 1.0
            target_root_x = (ball_tx - sign_dir * goal_miss_x) - dx_contact
            target_root_y = ball_ty - dy_contact

        jump_x_contact = round(target_root_x - gk_start_x, 2)
        # In front_view taucht der Torwart lateral entlang der Torlinie.
        # Die 3D-Sprite-Animation enthält bereits den vertikalen Sprung in die Höhe.
        # Screen-Y darf den Keeper daher nicht anheben (Double-Lift & fliegender Schatten!),
        # sondern verbleibt während des Fluges auf der Linie (0.0) und landet auf dem Rasen (20.0).
        jump_y_contact = 0.0 if not is_side_view else round(target_root_y - gk_base_y, 2)
        descent_ratio = float(_GK_PHYSICS.get("jump", {}).get("corner_dive_descent_ratio", 0.45))
        extra_x_land = round(jump_x_contact * descent_ratio, 2)
        jump_x_land = round(jump_x_contact + extra_x_land, 2)
        jump_y_land = 20.0 if not is_side_view else 0.0

    jump_x_mid = round(jump_x_contact * 0.45, 2)
    jump_y_mid = round(jump_y_contact * 0.50, 2)
    t_move_start = 0.033

    # Sanfter parabolischer Zwischenschritt beim Abstieg (halbe Abstiegszeit):
    t_mid_descent = round(t_contact_rel + (jump_total_dur - t_contact_rel) * 0.5, 3)
    x_mid_descent = round(jump_x_contact + (jump_x_land - jump_x_contact) * 0.50, 2)
    y_mid_descent = round(jump_y_contact + (jump_y_land - jump_y_contact) * 0.50, 2)

    z_apex = round(lift_px, 2) if (is_side_view and 'lift_px' in locals()) else 0.0
    z_mid = round(z_apex * 0.5, 2)

    if is_catch or not is_goal_scored:
        # Catch (gk_jump_catch_r/l) & Block (gk_jump_r/l, ballfrei!):
        # Action komplett bis jump_end_frame (98, inkl. Aufsteh-Phase) durchlaufen lassen
        # und dort ohne roll_to_sit einfrieren (Keeper Freeze Rule).
        gk_actions.append({
            "action_id": dive_action,
            "duration_sec": jump_total_dur,
            "start_frame": jump_start_frame,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0},
                {"t": t_move_start, "x": 0.0, "y": 0.0, "z": 0.0},
                {"t": round(t_contact_rel * 0.5, 3), "x": jump_x_mid, "y": jump_y_mid, "z": z_mid},
                {"t": t_contact_rel, "x": jump_x_contact, "y": jump_y_contact, "z": z_apex},
                {"t": t_mid_descent, "x": x_mid_descent, "y": y_mid_descent, "z": z_mid},
                {"t": jump_total_dur, "x": jump_x_land, "y": jump_y_land, "z": 0.0}
            ]
        })
        catch_rem = round(max(0.1, total_duration - (t_header_contact + jump_total_dur)), 2)
        gk_actions.append({
            "action_id": dive_action,
            "duration_sec": catch_rem,
            "start_frame": jump_end_frame,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": catch_rem, "x": 0.0, "y": 0.0}
            ]
        })
    else:
        # Bei Tor / Gegentreffer (is_goal_scored=True):
        # Der Sprung gk_jump_* taucht bis zum contact_frame (Apex / Scheitelpunkt t_contact_rel) ab.
        # Exakt am contact_frame übernimmt roll_to_sit_right (bzw. roll_to_sit_left) ab frame_start=35!
        # Frame 35 schließt nahtlos an Frame 34 an, führt den Abstieg zum Rasen (Frame 35..45)
        # und rollt flüssig in den Sitz (Frame 45..85), wo er nach der Keeper Freeze Rule regungslos einfriert.
        dive_dur = t_contact_rel  # 18 Frames = 0.600s
        gk_actions.append({
            "action_id": dive_action,
            "duration_sec": dive_dur,
            "start_frame": jump_start_frame,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0},
                {"t": t_move_start, "x": 0.0, "y": 0.0, "z": 0.0},
                {"t": round(t_contact_rel * 0.5, 3), "x": jump_x_mid, "y": jump_y_mid, "z": z_mid},
                {"t": t_contact_rel, "x": jump_x_contact, "y": jump_y_contact, "z": z_apex}
            ]
        })

        if roll_action.startswith("gk_jump_short_goal"):
            roll_start_frame = min(76, max(1, int(jump_start_frame) + int(round(dive_dur * fps))))
            roll_end_frame = 76
        else:
            roll_start_frame = 35  # SSOT frame_start von roll_to_sit_right/left
            roll_end_frame = 85

        roll_nominal_dur = round(max(0.5, (roll_end_frame - roll_start_frame) / fps), 3)
        max_roll_time = max(0.2, total_duration - (t_header_contact + dive_dur) - 0.2)
        roll_dur = round(min(roll_nominal_dur, max_roll_time), 3)

        t_fall_land = round(max(0.05, min(roll_dur, (45 - roll_start_frame) / fps)), 3)
        t_slide_stop = round(min(roll_dur, t_fall_land + 0.167), 3)

        fall_sign = -1.0 if dive_to_screen_left else 1.0
        ground_slide_px = 0.0 if is_side_view else float(_GK_PHYSICS.get("jump", {}).get("corner_dive_slide_px", 15.0))
        fall_x_land = round(jump_x_land - jump_x_contact, 2)
        fall_x_end = round(fall_x_land + (fall_sign * ground_slide_px), 2)
        fall_y_land = round(jump_y_land - jump_y_contact, 2)

        gk_actions.append({
            "action_id": roll_action,
            "duration_sec": roll_dur,
            "start_frame": roll_start_frame,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": t_fall_land, "x": fall_x_land, "y": fall_y_land},
                {"t": t_slide_stop, "x": fall_x_end, "y": fall_y_land},
                {"t": roll_dur, "x": fall_x_end, "y": fall_y_land}
            ]
        })

        t_elapsed = t_header_contact + dive_dur + roll_dur
        freeze_dur = round(max(0.1, total_duration - t_elapsed), 3)
        freeze_frame = (roll_end_frame - 1)
        gk_actions.append({
            "action_id": roll_action,
            "duration_sec": freeze_dur,
            "start_frame": freeze_frame,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": freeze_dur, "x": 0.0, "y": 0.0}
            ]
        })
    gk_id, gk_club, gk_kit_id, gk_cfg = _resolve_gk_club_and_kit(
        playbook, bg_ctx=bg_ctx, gk_id=gk_id, gk_cfg=gk_cfg
    )

    for act in gk_actions:
        if not act.get("view"):
            act["view"] = gk_view

    from pipeline.core.action_hubs import insert_hub_bridges_into_actions
    gk_actions = insert_hub_bridges_into_actions(
        gk_actions,
        is_goalkeeper=True,
        default_view=gk_view,
    )

    gk_entity = {
        "entity_id": "player_gk",
        "entity_type": "player",
        "player_id": gk_id,
        "club_id": gk_club,
        "kit_id": gk_kit_id,
        "view": gk_view,
        "spawn_anchor": None,
        "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
        "scale_mul": get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg),
        "z_index": 3100.0 if is_side_view else Z_GK,
        "use_projection_scale": True,
        "actions": gk_actions
    }
    
    ball_impact = {
        "t_goal": t_goal,
        "t_drop": t_drop,
        "ball_tx": ball_tx,
        "ball_ty": ball_ty
    }
    
    if is_corner_playbook:
        print(f"[GK_CORNER] Spawn at center x={gk_base_x:.1f}, sidestep={step_action} dx={step_dx:+.1f} to x={gk_root_before_jump_x:.1f}, normal dive={dive_action} to root_x={target_root_x:.1f} (ball_tx={ball_tx:.1f}), contact at t={t_goal:.2f}", flush=True)
    else:
        print(f"[GK_CROSS] Spawn at Torwartecke x={gk_base_x:.1f}, sidesteps to mid x={goal_mid_x:.1f}, normal dive={dive_action} to root_x={target_root_x:.1f} (ball_tx={ball_tx:.1f}), contact at t={t_goal:.2f}", flush=True)
    return gk_entity, ball_impact

def _resolve_chip_goalkeeper(
    playbook: Any,
    shot_context: Dict[str, Any],
    pitch: Pitch,
    bg_ctx: Dict[str, Any],
    gk_base_x: float,
    gk_base_y: float,
    gk_view: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Torwart-Reaktion für das Überlupfen (Chip / Lupfer ins Tor):
    - Flaches Abtauchen / Spekulieren mit gk_block_short_l/r (1..60) oder gk_jump_short_goal_r (1..76)
    - Striktes Einhalten der Keeper Freeze Rule: Am Ende friert der GK regungslos am Boden (GROUND_GK)
      im letzten Frame (frame_end: 60 bzw. 69) ein (freeze: True, freeze_frame=frame_end, start_frame=frame_end).
    - Während des Freeze-Frames bleibt die Position absolut konstant auf dem Landing-Wert (kein Drift).
    - Der Ball segelt im hohen Bogen (zenith ~3.9m) über den Torwart hinweg ins Netz.
    """
    t_kick = float(shot_context.get("t_kick", 0.0))
    flight_dur = float(shot_context.get("flight_duration", 1.15))
    total_duration = float(shot_context.get("total_duration", 6.0))
    ball_tx = float(shot_context.get("ball_tx", gk_base_x))
    ball_ty = float(shot_context.get("ball_ty", gk_base_y))
    target_side = str(shot_context.get("target_side", "center")).lower()
    is_away = bool(shot_context.get("is_away", False))
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()

    gk_beh_check = str(shot_context.get("gk_behavior") or getattr(playbook, "gk_behavior", "")).lower()
    if gk_beh_check == "rush_out":
        return _resolve_rush_out_goalkeeper(playbook, shot_context, pitch, bg_ctx, gk_base_x, gk_base_y, gk_view)

    is_panenka = bool(
        shot_context.get("is_panenka", False)
        or getattr(playbook, "ball_trajectory", "") == "panenka"
        or getattr(playbook, "shot_style", "") == "panenka"
    )
    if is_panenka and ("center" in target_side or "middle" in target_side):
        dive_side_hint = str(getattr(playbook, "gk_dive", "") or shot_context.get("gk_dive", "")).lower()
        if "right" in dive_side_hint or "rechts" in dive_side_hint:
            target_side = "right"
        elif "left" in dive_side_hint or "links" in dive_side_hint:
            target_side = "left"
        elif "fall" in dive_side_hint:
            target_side = "center"
        else:
            target_side = "right"

    if "left" in target_side or "links" in target_side:
        dive_action = "gk_block_short_r"
        frame_end = 60
        route_dx = -50.0 if not is_side_view else (-25.0 if not is_away else 25.0)
        route_dy = 15.0 if not is_side_view else 35.0
    elif "right" in target_side or "rechts" in target_side:
        dive_action = "gk_block_short_l"
        frame_end = 60
        route_dx = 50.0 if not is_side_view else (25.0 if not is_away else -25.0)
        route_dy = 15.0 if not is_side_view else 35.0
    else:
        dive_action = "gk_jump_short_goal_r"
        frame_end = 76
        route_dx = 0.0
        route_dy = 18.0 if not is_side_view else 25.0

    action_dur = round(frame_end / 30.0, 3)
    t_dive_start = round(t_kick, 2)
    t_dive_end = round(t_dive_start + action_dur, 3)
    freeze_dur = round(max(0.1, total_duration - t_dive_end), 2)

    gk_actions = []
    if t_dive_start > 0.01:
        gk_actions.append({
            "action_id": "gk_idle",
            "duration_sec": t_dive_start,
            "loop_allowed": True,
            "view": gk_view,
            "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_dive_start, "x": 0.0, "y": 0.0}]
        })

    gk_actions.append({
        "action_id": dive_action,
        "duration_sec": action_dur,
        "loop_allowed": False,
        "view": gk_view,
        "routes": [
            {"t": 0.0, "x": 0.0, "y": 0.0},
            {"t": round(action_dur * 0.6, 3), "x": round(route_dx, 2), "y": round(route_dy, 2)},
            {"t": action_dur, "x": round(route_dx, 2), "y": round(route_dy, 2)}
        ]
    })

    if freeze_dur > 0.01:
        gk_actions.append({
            "action_id": dive_action,
            "duration_sec": freeze_dur,
            "loop_allowed": False,
            "view": gk_view,
            "freeze": True,
            "freeze_frame": frame_end,
            "start_frame": frame_end,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": freeze_dur, "x": 0.0, "y": 0.0}
            ]
        })

    gk_id = getattr(playbook.cast, "gk", "none")
    gk_cfg = load_player_config(gk_id)
    gk_scale = get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg)
    gk_z = 3100.0 if is_side_view else Z_GK

    _, gk_club, gk_kit_id, _ = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx, gk_id=gk_id)
    gk_entity = {
        "entity_id": "player_gk",
        "entity_type": "player",
        "player_id": gk_id,
        "club_id": gk_club,
        "kit_id": gk_kit_id,
        "view": gk_view,
        "spawn_anchor": None,
        "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
        "scale_mul": gk_scale,
        "z_index": gk_z,
        "use_projection_scale": True,
        "actions": gk_actions
    }

    _bimp = _GK_PHYSICS.get("ball_impact", {})
    _goal_bounce_y = float(_bimp.get("goal_bounce_y", 725.8))
    t_goal = round(t_kick + flight_dur, 3)

    ball_impact = {
        "t_goal": t_goal,
        "t_drop": round(t_goal + 0.3, 3),
        "ball_tx": ball_tx,
        "ball_ty": ball_ty,
        "goal_bounce_x_target": ball_tx,
        "goal_bounce_y": gk_base_y if is_side_view else _goal_bounce_y,
        "goal_rot_dir": 1.0,
        "block_bounce_x": gk_base_x,
        "block_bounce_y": gk_base_y,
        "block_rot_dir": 1.0,
        "roll_target_x": gk_base_x,
        "roll_target_y": gk_base_y,
    }
    return gk_entity, ball_impact


def _resolve_rush_out_goalkeeper(
    playbook: Any,
    shot_context: Dict[str, Any],
    pitch: Pitch,
    bg_ctx: Dict[str, Any],
    gk_base_x: float,
    gk_base_y: float,
    gk_view: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Torwart-Reaktion fuer das Heraustuermen (GK Rush / Sweeper Keeper 1v1):
    1. Lupfer / 1v1 Steilpass:
       - Der GK wartet zunaechst auf der Linie (gk_idle) und laeuft erst los, wenn der Pass zum Schuetzen
         gespielt wird (t_pass_release).
       - Ziel des Torwarts ist direkt der Schuetze (striker_sx, striker_sy), NICHT der Passer!
       - Beim Lupfer wirft der GK die Arme hoch und stuerzt nach hinten/unten (gk_jump_short_goal_r).
    2. Querpass / 2v1 Cutback (Schweinchen in der Mitte):
       - Phase 1: Der GK laeuft zunaechst auf den Ballfuehrenden (passer_pos) zu, um den kurzen Winkel zuzumachen (CAM_front_right/left).
       - Phase 2: Sobald der Querpass gespielt wird (t_pass_release), passt der GK dynamisch seine Route an
         und hechtet/faellt in Richtung des rollenden Balls (zur Passbahn, z.B. gk_block_short_r).
    3. Keeper Freeze Rule:
       - Regungsloser Boden-Freeze am Ende des Hechtsprungs/Sturzes mit 0.0px Drift.
    """
    from pipeline.core.vector_math import resolve_actor_view_from_vectors

    t_kick = float(shot_context.get("t_kick", 0.0))
    flight_dur = float(shot_context.get("flight_duration", 1.15))
    total_duration = float(shot_context.get("total_duration", 6.0))
    ball_tx = float(shot_context.get("ball_tx", gk_base_x))
    ball_ty = float(shot_context.get("ball_ty", gk_base_y))
    is_away = bool(shot_context.get("is_away", False))
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()

    finish_type = str(shot_context.get("finish_type") or getattr(playbook, "finish_type", "")).lower()
    shot_mod = str(shot_context.get("shot_modifier") or getattr(playbook, "shot_modifier", "")).lower()
    passer_setup = str(shot_context.get("passer_setup") or getattr(playbook, "passer_setup", "")).lower()
    last_pass_info = shot_context.get("last_pass_info") or {}
    pass_style = str(last_pass_info.get("pass_style", "")).lower()
    passer_pos = shot_context.get("passer_pos") or last_pass_info.get("pass_start_pos")

    is_square_pass = (
        "square" in passer_setup
        or "cutback" in passer_setup
        or "square" in pass_style
        or "cutback" in pass_style
        or finish_type in ("tap_in", "tapin", "square_finish", "abstauber")
    )

    gk_actions: list[dict[str, Any]] = []

    if is_square_pass:
        # ── 1. QUERPASS / CUTBACK (2v1 Sweaty Goal) ───────────────────────────
        # Phase 1: GK laeuft zunaechst auf den Ballfuehrenden (passer_pos) zu
        if passer_pos and isinstance(passer_pos, (list, tuple)) and len(passer_pos) >= 2:
            p_x, p_y = float(passer_pos[0]), float(passer_pos[1])
        elif passer_pos and isinstance(passer_pos, dict):
            p_x, p_y = float(passer_pos.get("x", gk_base_x)), float(passer_pos.get("y", gk_base_y))
        else:
            p_x, p_y = (gk_base_x + 80.0, gk_base_y + 120.0)

        vec1_x = p_x - gk_base_x
        vec1_y = p_y - gk_base_y
        dist1 = math.hypot(vec1_x, vec1_y)
        dir1_x = (vec1_x / dist1) if dist1 > 1.0 else 0.0
        dir1_y = (vec1_y / dist1) if dist1 > 1.0 else (1.0 if not is_side_view else (1.0 if not is_away else -1.0))

        # Phase 1 endet, sobald der Passer den Ball querlegt
        t_pass_release = float(last_pass_info.get("t_pass_kick") or last_pass_info.get("t_pass_start") or (t_kick * 0.55))
        t_phase1 = round(max(0.15, min(t_kick - 0.15, t_pass_release)), 3)

        rush1_dist = max(35.0, min(dist1 * 0.40, 85.0))
        rush1_dx = round(dir1_x * rush1_dist, 2)
        rush1_dy = round(dir1_y * rush1_dist, 2)

        rush1_view = resolve_actor_view_from_vectors(
            (0.0, 0.0),
            (rush1_dx, rush1_dy),
            camera_view=str(bg_ctx.get("view_id", "front_view")),
            fallback_view=gk_view,
            use_eight_way=True,
        )

        gk_actions.append({
            "action_id": "fast_run",
            "duration_sec": t_phase1,
            "loop_allowed": True,
            "view": rush1_view,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": t_phase1, "x": rush1_dx, "y": rush1_dy}
            ]
        })

        # Phase 2: Schweinchen in der Mitte - Dynamische Anpassung & Fallen in Ballrichtung!
        striker_x = float(shot_context.get("ball_sx", shot_context.get("striker_pos", {}).get("x", gk_base_x)))
        striker_y = float(shot_context.get("ball_sy_ground", shot_context.get("ball_sy", gk_base_y + 120.0)))
        pass_dx = striker_x - p_x

        if pass_dx < -10.0:
            # Ball rollt nach links -> GK hechtet nach links zum Ball (gk_block_short_r)
            dive_action = "gk_block_short_r"
            frame_end = 60
            dive_dx = -55.0 if not is_side_view else (-25.0 if not is_away else 25.0)
            dive_dy = 15.0 if not is_side_view else 20.0
        elif pass_dx > 10.0:
            # Ball rollt nach rechts -> GK hechtet nach rechts zum Ball (gk_block_short_l)
            dive_action = "gk_block_short_l"
            frame_end = 60
            dive_dx = 55.0 if not is_side_view else (25.0 if not is_away else -25.0)
            dive_dy = 15.0 if not is_side_view else 20.0
        else:
            dive_action = "gk_block_short_r"
            frame_end = 60
            dive_dx = 0.0
            dive_dy = 20.0

        action_dur = round(frame_end / 30.0, 3)
        gk_actions.append({
            "action_id": dive_action,
            "duration_sec": action_dur,
            "loop_allowed": False,
            "view": rush1_view if "front" in str(bg_ctx.get("view_id", "")).lower() else gk_view,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": round(action_dur * 0.55, 3), "x": round(dive_dx, 2), "y": round(dive_dy, 2)},
                {"t": action_dur, "x": round(dive_dx, 2), "y": round(dive_dy, 2)}
            ]
        })

        # Phase 3: Keeper Freeze Rule am Boden
        t_dive_end = round(t_phase1 + action_dur, 3)
        freeze_dur = round(max(0.1, total_duration - t_dive_end), 2)
        if freeze_dur > 0.01:
            gk_actions.append({
                "action_id": dive_action,
                "duration_sec": freeze_dur,
                "loop_allowed": False,
                "view": rush1_view if "front" in str(bg_ctx.get("view_id", "")).lower() else gk_view,
                "freeze": True,
                "freeze_frame": frame_end,
                "start_frame": frame_end,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": freeze_dur, "x": 0.0, "y": 0.0}
                ]
            })

        rush_x = round(gk_base_x + rush1_dx, 2)
        rush_y = round(gk_base_y + rush1_dy, 2)
        final_gk_x = round(rush_x + dive_dx, 2)
        final_gk_y = round(rush_y + dive_dy, 2)

    else:
        # ── 2. LUPFER / 1v1 STEILPASS (Chip Shot 1v1) ─────────────────────────
        # Ziel des GK ist IMMER direkt der Schütze (striker), NICHT der Passer!
        rush_target_x = float(shot_context.get("ball_sx", shot_context.get("striker_pos", {}).get("x", gk_base_x)))
        rush_target_y = float(shot_context.get("ball_sy_ground", shot_context.get("ball_sy", gk_base_y + (220.0 if not is_side_view else 0.0))))

        vec_x = rush_target_x - gk_base_x
        vec_y = rush_target_y - gk_base_y
        dist = math.hypot(vec_x, vec_y)

        max_rush = 260.0 if is_side_view else 140.0
        min_rush = 60.0 if is_side_view else 50.0
        rush_dist = max(min_rush, min(dist * 0.45, max_rush)) if dist > 1.0 else min_rush
        dir_x = (vec_x / dist) if dist > 1.0 else 0.0
        dir_y = (vec_y / dist) if dist > 1.0 else (1.0 if not is_side_view else (1.0 if not is_away else -1.0))

        rush_dx = dir_x * rush_dist
        rush_dy = dir_y * rush_dist
        rush_x = round(gk_base_x + rush_dx, 2)
        rush_y = round(gk_base_y + rush_dy, 2)

        rush_view = resolve_actor_view_from_vectors(
            (0.0, 0.0),
            (rush_dx, rush_dy),
            camera_view=str(bg_ctx.get("view_id", "front_view")),
            fallback_view=gk_view,
            use_eight_way=True,
        )

        # Wann laeuft der GK los? Erst wenn der Ball zum Schuetzen gespielt wird!
        t_rush_start = float(last_pass_info.get("t_pass_kick") or last_pass_info.get("t_pass_start") or 0.0)

        if t_rush_start > 0.05 and t_kick > (t_rush_start + 0.10):
            # Phase 1: Warten auf der Linie im gk_idle
            gk_actions.append({
                "action_id": "gk_idle",
                "duration_sec": t_rush_start,
                "loop_allowed": True,
                "view": gk_view,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": t_rush_start, "x": 0.0, "y": 0.0}
                ]
            })
            rush_dur = round(max(0.15, t_kick - t_rush_start), 3)
        else:
            # Kein Vorpass (z.B. Direkt-Dribbling des Stürmers aufs Tor)
            t_rush_start = 0.0
            rush_dur = round(max(0.15, t_kick), 2)

        # Phase 2: Rausstürmen im Vollsprint direkt auf den Schützen zu
        gk_actions.append({
            "action_id": "fast_run",
            "duration_sec": rush_dur,
            "loop_allowed": True,
            "view": rush_view,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": rush_dur, "x": round(rush_dx, 2), "y": round(rush_dy, 2)}
            ]
        })

        # Phase 3: Beim Schuss / Lupfer stürzt der GK nach hinten/unten (gk_jump_short_goal_r)
        dive_action = "gk_jump_short_goal_r"
        frame_end = 76
        route_dx = 0.0
        route_dy = 15.0 if not is_side_view else 20.0
        action_dur = round(frame_end / 30.0, 3)

        gk_actions.append({
            "action_id": dive_action,
            "duration_sec": action_dur,
            "loop_allowed": False,
            "view": rush_view if "front" in str(bg_ctx.get("view_id", "")).lower() else gk_view,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": round(action_dur * 0.6, 3), "x": round(route_dx, 2), "y": round(route_dy, 2)},
                {"t": action_dur, "x": round(route_dx, 2), "y": round(route_dy, 2)}
            ]
        })

        # Phase 4: Keeper Freeze Rule
        t_dive_end = round(t_rush_start + rush_dur + action_dur, 3)
        freeze_dur = round(max(0.1, total_duration - t_dive_end), 2)
        if freeze_dur > 0.01:
            gk_actions.append({
                "action_id": dive_action,
                "duration_sec": freeze_dur,
                "loop_allowed": False,
                "view": rush_view if "front" in str(bg_ctx.get("view_id", "")).lower() else gk_view,
                "freeze": True,
                "freeze_frame": frame_end,
                "start_frame": frame_end,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": freeze_dur, "x": 0.0, "y": 0.0}
                ]
            })

        final_gk_x = round(rush_x + route_dx, 2)
        final_gk_y = round(rush_y + route_dy, 2)

    gk_id = getattr(playbook.cast, "gk", "none")
    gk_cfg = load_player_config(gk_id)
    gk_scale = get_player_scale(rush_y, bg_ctx, player_cfg=gk_cfg)
    gk_z = 3100.0 if is_side_view else Z_GK

    eff_rush_dx = rush1_dx if is_square_pass else rush_dx
    eff_rush_dy = rush1_dy if is_square_pass else rush_dy
    eff_route_dx = dive_dx if is_square_pass else route_dx
    eff_route_dy = dive_dy if is_square_pass else route_dy

    _, gk_club, gk_kit_id, _ = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx, gk_id=gk_id)
    gk_entity = {
        "entity_id": "player_gk",
        "entity_type": "player",
        "player_id": gk_id,
        "club_id": gk_club,
        "kit_id": gk_kit_id,
        "view": gk_view,
        "spawn_anchor": None,
        "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
        "scale_mul": gk_scale,
        "z_index": gk_z,
        "use_projection_scale": True,
        "actions": gk_actions,
        "gk_rush": {
            "active": True,
            "behavior": "rush_out",
            "rush_x": rush_x,
            "rush_y": rush_y,
            "rush_dx": round(eff_rush_dx, 2),
            "rush_dy": round(eff_rush_dy, 2),
            "final_x": final_gk_x,
            "final_y": final_gk_y,
            "is_square_pass": is_square_pass,
        }
    }

    _bimp = _GK_PHYSICS.get("ball_impact", {})
    _goal_bounce_y = float(_bimp.get("goal_bounce_y", 725.8))
    t_goal = round(t_kick + flight_dur, 3)

    ball_impact = {
        "t_goal": t_goal,
        "t_drop": round(t_goal + 0.3, 3),
        "ball_tx": ball_tx,
        "ball_ty": ball_ty,
        "goal_bounce_x_target": ball_tx,
        "goal_bounce_y": gk_base_y if is_side_view else _goal_bounce_y,
        "goal_rot_dir": 1.0,
        "block_bounce_x": rush_x,
        "block_bounce_y": rush_y,
        "block_rot_dir": 1.0,
        "roll_target_x": rush_x,
        "roll_target_y": rush_y,
        "gk_rush_x": rush_x,
        "gk_rush_y": rush_y,
    }
    return gk_entity, ball_impact

def _resolve_claim_cross_goalkeeper(
    playbook: Any,
    shot_context: Dict[str, Any],
    pitch: Pitch,
    bg_ctx: Dict[str, Any],
    gk_base_x: float,
    gk_base_y: float,
    gk_view: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Torwart-Reaktion fuer das Herauskommen bei Ecken und hohen Flanken (claim_cross):
    - Der Torwart sprintet mit fast_run dynamisch aus dem Tor heraus Richtung Duellpunkt.
    - Momentum-Uebertrag: Der Lauf stoppt NICHT abrupt am Punkt, sondern bildet ca. 65% des Anlaufs.
      Der Absprung (gk_jump_catch bzw. gk_jump_short) erfolgt mit start_frame=16 direkt aus dem
      vollen Lauf heraus (ohne statisches Kniebeugen/Ausholen) und ueberbrueckt die verbleibenden
      ca. 35% der Distanz im Flug (kein Sprung auf der Stelle!).
    - Fall A (outcome == "save" / "catch"):
      GK sprintet an, springt aus vollem Lauf ab, faengt den Ball am hoechsten Punkt (contact_frame 34)
      vor dem Stuermer ab und landet im Keeper Freeze.
    - Fall B (outcome == "goal" / "Fliegenfaenger"):
      GK sprintet an, springt dynamisch ins Luftduell ab (start_frame 16), unterlaeuft den Ball,
      stuerzt per gk_jump_short_goal_r zu Boden und friert an der vorgerueckten Position auf dem Rasen ein
      (Keeper Freeze Rule, 0.0px Drift).
    """
    t_kick = float(shot_context.get("t_kick", 1.8))
    t_cross_kick = float(shot_context.get("t_cross_kick", 0.0))
    total_duration = float(shot_context.get("total_duration", 6.0))
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()
    is_away = bool(shot_context.get("is_away", False))
    is_goal = bool(shot_context.get("is_goal", getattr(playbook, "is_goal", False)))
    ball_tx = float(shot_context.get("ball_tx", gk_base_x))
    ball_ty = float(shot_context.get("ball_ty", gk_base_y))

    striker_sx = float(shot_context.get("ball_sx", shot_context.get("striker_pos", {}).get("x", gk_base_x)))
    striker_sy = float(shot_context.get("ball_sy_ground", shot_context.get("ball_sy", gk_base_y)))

    # Berechne Gesamt-Distanz zur Zweikampfzone vor dem Schuetzen
    if is_side_view:
        dir_sign = 1.0 if striker_sx >= gk_base_x else -1.0
        dist_x = abs(striker_sx - gk_base_x)
        if is_goal:
            # Fliegenfaenger / Unterlaufen: GK verschaetzt sich und springt am 5-Meter-Raum ins Leere (~65% Distanz)
            # Dadurch segelt der Ball ueber ihn hinweg zum Stuermer und es verbleibt ein sauberer physischer Abstand (>110px).
            rush_target_x = gk_base_x + dist_x * 0.65 * dir_sign
            rush_target_y = gk_base_y + (striker_sy - gk_base_y) * 0.50
        else:
            # Catch / Save: GK hechtet direkt zum Fangpunkt vor den Schuetzen
            duel_offset_x = 35.0 * dir_sign if dist_x > 60.0 else 0.0
            rush_target_x = striker_sx - duel_offset_x
            rush_target_y = striker_sy
        rush_total_dx = rush_target_x - gk_base_x
        rush_total_dy = rush_target_y - gk_base_y
        run_view = "CAM_side_right" if dir_sign > 0 else "CAM_side_left"
    else:
        # Front View: GK sprintet nach vorne (+Y zur Kamera) und lateral zum Schuetzen
        if is_goal:
            rush_target_x = gk_base_x + (striker_sx - gk_base_x) * 0.60
            rush_target_y = gk_base_y + max(35.0, (striker_sy - gk_base_y) * 0.60)
        else:
            rush_target_x = gk_base_x + (striker_sx - gk_base_x) * 0.80
            rush_target_y = gk_base_y + max(40.0, (striker_sy - gk_base_y) * 0.85)
        rush_total_dx = rush_target_x - gk_base_x
        rush_total_dy = rush_target_y - gk_base_y
        run_view = "CAM_front"

    # Momentum-Aufteilung:
    # Der Anlauf (fast_run) traegt ~65% des Weges, der Hechtsprung ~35% im Flug
    run_share = 0.65
    run_dx = round(rush_total_dx * run_share, 2)
    run_dy = round(rush_total_dy * run_share, 2)
    jump_dx = round(rush_total_dx - run_dx, 2)
    jump_dy = round(rush_total_dy - run_dy, 2)

    claim_x = round(gk_base_x + rush_total_dx, 2)
    claim_y = round(gk_base_y + rush_total_dy, 2)

    # Timing: GK beschleunigt bei Ecken-Kick, springt vor dem Kopfballkontakt dynamisch ab
    if not is_goal:
        # Case A: Catch (Contact/Apex bei Frame 34, Start bei Frame 16 -> 18 Frames = 0.60s Vorlauf)
        t_jump_start = round(max(t_cross_kick + 0.35, t_kick - 0.60), 3)
    else:
        # Case B: Short Jump (Apex bei Frame 26, Start bei Frame 16 -> 10 Frames = 0.333s Vorlauf)
        t_jump_start = round(max(t_cross_kick + 0.35, t_kick - 0.333), 3)

    t_run_dur = round(max(0.35, t_jump_start - t_cross_kick), 3)

    gk_actions: List[Dict[str, Any]] = []

    # 1. Pre-corner idle (falls Ecke mit Verzoegerung getreten wird)
    if t_cross_kick > 0.05:
        gk_actions.append({
            "action_id": "gk_idle",
            "duration_sec": t_cross_kick,
            "loop_allowed": True,
            "view": gk_view,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": t_cross_kick, "x": 0.0, "y": 0.0}
            ]
        })

    # 2. fast_run: Goalkeeper sprintet schwungvoll aus dem Tor Richtung Absprungpunkt
    gk_actions.append({
        "action_id": "fast_run",
        "duration_sec": t_run_dur,
        "loop_allowed": True,
        "view": run_view,
        "routes": [
            {"t": 0.0, "x": 0.0, "y": 0.0},
            {"t": t_run_dur, "x": round(run_dx, 2), "y": round(run_dy, 2)}
        ]
    })

    if not is_goal:
        # Case A: Save / Catch
        if is_side_view:
            jump_action = "gk_jump_catch_r" if dir_sign > 0 else "gk_jump_catch_l"
        else:
            jump_action = "gk_jump_catch_r" if rush_total_dx < -15.0 else "gk_jump_catch_l"

        # Frame 16 (direkter Absprung aus Lauf ohne Stand-Ausholen) bis Frame 98
        frame_start = 16
        frame_end = 98
        jump_dur = round((frame_end - frame_start) / 30.0, 3)

        gk_actions.append({
            "action_id": jump_action,
            "duration_sec": jump_dur,
            "loop_allowed": False,
            "start_frame": frame_start,
            "view": gk_view,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": round(jump_dur * 0.25, 3), "x": round(jump_dx * 0.70, 2), "y": round(jump_dy * 0.70, 2)},
                {"t": round(jump_dur * 0.45, 3), "x": round(jump_dx, 2), "y": round(jump_dy, 2)},
                {"t": jump_dur, "x": round(jump_dx, 2), "y": round(jump_dy, 2)}
            ]
        })

        t_elapsed = t_jump_start + jump_dur
        freeze_dur = round(max(0.1, total_duration - t_elapsed), 2)
        if freeze_dur > 0.01:
            gk_actions.append({
                "action_id": jump_action,
                "duration_sec": freeze_dur,
                "loop_allowed": False,
                "view": gk_view,
                "freeze": True,
                "freeze_frame": frame_end,
                "start_frame": frame_end,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": freeze_dur, "x": 0.0, "y": 0.0}
                ]
            })
        final_x = round(gk_base_x + run_dx + jump_dx, 2)
        final_y = round(gk_base_y + run_dy + jump_dy, 2)

    else:
        # Case B: Goal / Fliegenfaenger (Short Jump ins Luftduell, Flanke unterlaufen, Landung & Freeze auf Rasen)
        # Ablauf:
        # 1. Absprung direkt aus vollem Lauf bei Frame 16 (start_frame=16) mit gk_jump_short_r/l (ball-free!)
        # 2. Steigflug zum Apex bei Frame 26 (Flanke segelt ueber den Keeper zum Stuermer am 2. Pfosten)
        # 3. Sinkflug & Touchdown auf dem Rasen (Frames 27..37)
        # 4. Ausgleiten auf dem Rasen bis Frame 83 (kein Haltungsbruch, kein kuenstlicher Schnitt!)
        # 5. Keeper Freeze Rule: Regungsloses Einfrieren auf dem Rasen bei Frame 83 mit strikt 0.0px Drift!
        if is_side_view:
            jump_action = "gk_jump_short_r" if dir_sign > 0 else "gk_jump_short_l"
        else:
            jump_action = "gk_jump_short_r" if rush_total_dx >= 0 else "gk_jump_short_l"

        frame_start = 16
        frame_end = 83  # Kompletter Hechtsprung inklusive Landung und Ausgleiten auf dem Rasen
        jump_dur = round((frame_end - frame_start) / 30.0, 3)  # 2.233s (Frames 16..83)

        # Kinematische Momentum-Verteilung:
        # - Frame 16..26 (t: 0.0 -> 0.333s): Steigflug zum Apex (Traegt 65% des Sprung-Impulses)
        # - Frame 26..37 (t: 0.333s -> 0.700s): Sinkflug & Aufprall/Abfangen auf dem Rasen (100% des Sprung-Impulses)
        # - Frame 37..83 (t: 0.700s -> 2.233s): Ausgleiten auf dem Rasen (+ zusaetzlicher Boden-Rutschweg)
        slide_dx = round(15.0 * dir_sign, 2) if is_side_view else 0.0
        slide_dy = 8.0 if is_side_view else 12.0

        gk_actions.append({
            "action_id": jump_action,
            "duration_sec": jump_dur,
            "loop_allowed": False,
            "start_frame": frame_start,
            "frame_end": frame_end,
            "view": gk_view,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": 0.333, "x": round(jump_dx * 0.65, 2), "y": round(jump_dy * 0.65, 2)},
                {"t": 0.700, "x": round(jump_dx, 2), "y": round(jump_dy, 2)},
                {"t": jump_dur, "x": round(jump_dx + slide_dx, 2), "y": round(jump_dy + slide_dy, 2)}
            ]
        })

        # Keeper Freeze Rule: Einfrieren auf dem Rasen im Endframe (83) mit absolut 0.0px Drift!
        t_elapsed = t_jump_start + jump_dur
        freeze_dur = round(max(0.1, total_duration - t_elapsed), 2)
        if freeze_dur > 0.01:
            gk_actions.append({
                "action_id": jump_action,
                "duration_sec": freeze_dur,
                "loop_allowed": False,
                "view": gk_view,
                "freeze": True,
                "freeze_frame": frame_end,
                "start_frame": frame_end,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": freeze_dur, "x": 0.0, "y": 0.0}
                ]
            })

        final_x = round(gk_base_x + run_dx + jump_dx + slide_dx, 2)
        final_y = round(gk_base_y + run_dy + jump_dy + slide_dy, 2)

    gk_id = getattr(playbook.cast, "gk", "none")
    gk_cfg = load_player_config(gk_id)
    gk_scale = get_player_scale(claim_y, bg_ctx, player_cfg=gk_cfg)
    gk_z = round(3200.0 + float(claim_y) * 0.1, 2) if is_side_view else Z_GK

    _, gk_club, gk_kit_id, _ = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx, gk_id=gk_id)
    gk_entity = {
        "entity_id": "player_gk",
        "entity_type": "player",
        "player_id": gk_id,
        "club_id": gk_club,
        "kit_id": gk_kit_id,
        "view": gk_view,
        "spawn_anchor": None,
        "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
        "scale_mul": gk_scale,
        "z_index": gk_z,
        "use_projection_scale": True,
        "actions": gk_actions,
        "gk_claim_cross": {
            "active": True,
            "behavior": "claim_cross",
            "is_goal": is_goal,
            "claim_x": claim_x,
            "claim_y": claim_y,
            "rush_dx": round(rush_total_dx, 2),
            "rush_dy": round(rush_total_dy, 2),
            "run_dx": round(run_dx, 2),
            "run_dy": round(run_dy, 2),
            "jump_dx": round(jump_dx, 2),
            "jump_dy": round(jump_dy, 2),
            "final_x": final_x,
            "final_y": final_y,
        }
    }

    _bimp = _GK_PHYSICS.get("ball_impact", {})
    _goal_bounce_y = float(_bimp.get("goal_bounce_y", 725.8))
    t_goal = round(t_kick + float(shot_context.get("flight_duration", 0.6)), 3)

    ball_impact = {
        "t_goal": t_goal,
        "t_drop": round(t_goal + 0.3, 3),
        "ball_tx": ball_tx if is_goal else claim_x,
        "ball_ty": ball_ty if is_goal else claim_y,
        "goal_bounce_x_target": ball_tx,
        "goal_bounce_y": gk_base_y if is_side_view else _goal_bounce_y,
        "goal_rot_dir": 1.0,
        "block_bounce_x": claim_x,
        "block_bounce_y": claim_y,
        "block_rot_dir": 1.0,
        "roll_target_x": claim_x,
        "roll_target_y": claim_y,
        "gk_rush_x": claim_x,
        "gk_rush_y": claim_y,
    }
    return gk_entity, ball_impact


def resolve_goalkeeper(
    playbook: Any,
    shot_context: Dict[str, Any],
    pitch: Pitch,
    bg_ctx: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Zentraler Resolver für die Torwart-Logik und Ball-Abpraller.
    
    shot_context erwartet:
    - t_kick (float)
    - flight_duration (float)
    - target_side ("left", "right", "center")
    - is_high (bool)
    - is_corner (bool) -> bestimmt use_short_jump
    - total_duration (float)
    - is_front (bool)
    - is_away (bool)
    - gk_view (str)
    - gk_base_x (float)
    - ball_tx (float)
    - ball_ty (float)
    """
    
    t_kick = shot_context.get("t_kick", 0.0)
    flight_dur = shot_context.get("flight_duration", 1.3)
    target_side = shot_context.get("target_side", "center")
    is_high = shot_context.get("is_high", False)
    is_corner = shot_context.get("is_corner", False)
    total_duration = shot_context.get("total_duration", 6.0)
    is_front = shot_context.get("is_front", True)
    is_away = shot_context.get("is_away", False)
    if "side" in str(bg_ctx.get("view_id", "")).lower():
        gk_view = "CAM_side_left" if bool(shot_context.get("is_away", False)) else "CAM_side_right"
    else:
        from pipeline.playbook_helpers import rotate_cam_view
        gk_view = shot_context.get("gk_view") or rotate_cam_view("CAM_front", str(bg_ctx.get("view_id", "front_view")))
    if shot_context.get("gk_base_x") is not None:
        gk_base_x = float(shot_context["gk_base_x"])
        gk_base_y = float(shot_context.get("gk_base_y", GK_SPAWN_Y))
    elif hasattr(pitch, "goal_targets") and pitch.goal_targets:
        gt = pitch.goal_targets
        lp = gt.get("left_post_goalline") or gt.get("left_down") or gt.get("left_low", {})
        rp = gt.get("right_post_goalline") or gt.get("right_down") or gt.get("right_low", {})
        if "x" in lp and "x" in rp:
            gk_base_x = (float(lp["x"]) + float(rp["x"])) / 2.0
            gk_base_y = (float(lp["y"]) + float(rp["y"])) / 2.0
        else:
            gk_base_x = GK_CENTER_X
            gk_base_y = GK_SPAWN_Y
    else:
        gk_base_x = GK_CENTER_X
        gk_base_y = GK_SPAWN_Y
    
    is_front = "front" in str(bg_ctx.get("view_id", "")).lower() or "goal" in str(bg_ctx.get("view_id", "")).lower()
    ball_tx = shot_context.get("ball_tx", 960.0)
    ball_ty = shot_context.get("ball_ty", 697.1)

    gk_behavior = shot_context.get("gk_behavior", getattr(playbook, "gk_behavior", "catch" if getattr(playbook, "outcome", "") == "gk_catch" else "stay_on_line"))
    gk_dive = getattr(playbook, "gk_dive", "auto")
    gk_dive_norm = str(gk_dive or "auto").strip().lower()
    gk_fake_side_step = bool(shot_context.get("gk_fake_side_step", getattr(playbook, "gk_fake_side_step", True)))
    gk_speculate_side = str(shot_context.get("gk_speculate_side", getattr(playbook, "gk_speculate_side", "auto")) or "auto").lower()
    is_goal_scored = shot_context.get("is_goal", getattr(playbook, 'is_goal', False if getattr(playbook, 'outcome', '') in ('gk_catch', 'miss') else True))
    _explicit_dir_dives = (
        "left", "right", "left_high", "right_high",
        "left_low", "right_low", "low_left", "low_right",
        "high_left", "high_right",
        "unten_links", "unten_rechts", "hoch_links", "hoch_rechts",
        "idle",
    )
    has_explicit_dive = is_goal_scored and gk_dive_norm in _explicit_dir_dives
    has_explicit_center_dive = is_goal_scored and gk_dive_norm in ("middle", "middle_high")

    # 🚀 EARLY EXIT: GK Rush / Sweeper Keeper 🚀
    if gk_behavior == "rush_out":
        return _resolve_rush_out_goalkeeper(playbook, shot_context, pitch, bg_ctx, gk_base_x, gk_base_y, gk_view)

    # 🚀 EARLY EXIT: Claim Cross / Herauskommen bei Ecke & Flanke 🚀
    if gk_behavior == "claim_cross":
        return _resolve_claim_cross_goalkeeper(playbook, shot_context, pitch, bg_ctx, gk_base_x, gk_base_y, gk_view)

    # 🚀 EARLY EXIT: Freistoss-Flanke (cross) 🚀
    if shot_context.get("is_cross", False):
        return _resolve_cross_goalkeeper(playbook, shot_context, pitch, bg_ctx)

    # 🚀 EARLY EXIT: Miss Over / Miss Wide (kein GK-Catch/Block, Ball fliegt vorbei/drüber) 🚀
    _miss_out_main = str(shot_context.get("miss_outcome") or getattr(playbook, "outcome", "") or "").strip().lower()
    if bool(shot_context.get("is_miss", False)) or _miss_out_main in ("miss_over", "miss_wide"):
        gk_id, gk_club, gk_kit_id, gk_cfg = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx)
        _is_side = "side" in str(bg_ctx.get("view_id", "")).lower() if bg_ctx else False
        _tot_dur = float(shot_context.get("total_duration", 6.0))
        _t_imp = float(shot_context.get("t_kick", 0.0)) + float(shot_context.get("flight_duration", 0.6))
        gk_entity = {
            "entity_id": "player_gk",
            "entity_type": "player",
            "player_id": gk_id,
            "club_id": gk_club,
            "kit_id": gk_kit_id,
            "view": gk_view,
            "spawn_anchor": None,
            "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
            "scale_mul": get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg),
            "z_index": 3100.0 if _is_side else Z_GK,
            "use_projection_scale": True,
            "actions": [{
                "action_id": "gk_idle",
                "duration_sec": round(max(0.1, _tot_dur), 3),
                "start_frame": 0,
                "view": gk_view,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": round(max(0.1, _tot_dur), 3), "x": 0.0, "y": 0.0},
                ],
            }],
        }
        return gk_entity, {"type": "miss", "t_goal": round(_t_imp, 3), "t_impact": round(_t_imp, 3), "has_contact": False}

    # 🚀 EARLY EXIT: Chip Shot / Lupfer (Überlupfen mit flachem Spekulieren & Keeper Freeze) 🚀
    traj_name = getattr(playbook, "ball_trajectory", "") or shot_context.get("ball_trajectory", "")
    shot_style = getattr(playbook, "shot_style", "") or shot_context.get("shot_style", "")
    finish_name = getattr(playbook, "finish_type", "")
    zenith_val = float(shot_context.get("zenith_meters") or 0.0)
    is_panenka = (
        traj_name == "panenka"
        or shot_style == "panenka"
        or finish_name == "panenka"
        or shot_context.get("is_panenka", False)
    )
    is_chip = (
        traj_name in ("chip", "lob")
        or finish_name in ("chip", "lob")
        or shot_context.get("is_chip", False)
        or is_panenka
    )
    if is_chip and is_goal_scored and not has_explicit_dive and not has_explicit_center_dive:
        return _resolve_chip_goalkeeper(playbook, shot_context, pitch, bg_ctx, gk_base_x, gk_base_y, gk_view)

    # Hohe zentrale Schüsse (goal_middle_high / top_center / goal_mouth_z >= 1.55)
    # dürfen NICHT im flachen GK_MIDDLE-Idle landen, sondern aktivieren gk_jump_short_r.
    _pb_target_str = str(
        shot_context.get("target")
        or (getattr(playbook, "target", None) if not isinstance(playbook, dict) else playbook.get("target"))
        or ""
    ).lower()
    _gm_z = shot_context.get("goal_mouth_z")
    if _gm_z is None:
        _gm_z = getattr(playbook, "goal_mouth_z", None) if not isinstance(playbook, dict) else playbook.get("goal_mouth_z")
    try:
        _gm_z_val = float(_gm_z) if _gm_z is not None else 0.0
    except (TypeError, ValueError):
        _gm_z_val = 0.0
    if has_explicit_center_dive:
        target_side = gk_dive_norm

    if target_side in ("middle", "center") and (
        bool(is_high)
        or any(tok in _pb_target_str for tok in ("high", "top_center", "top_middle", "crossbar"))
        or _gm_z_val >= 1.55
    ):
        target_side = "middle_high"

    # 🚀 EARLY EXIT: target_side == 'middle' 🚀
    # GK bleibt in idle an x=gk_base_x, y=gk_base_y
    if (
        target_side in ("middle", "center")
        and (is_goal_scored or (target_side == "middle" and gk_behavior == "catch"))
        and not has_explicit_dive
    ):
        is_catch = (gk_behavior == "catch" and not is_goal_scored)
        gk_id = getattr(getattr(playbook, "cast", None), "gk", "none") if hasattr(playbook, "cast") else (playbook.get("cast", {}).get("gk", "none") if isinstance(playbook, dict) else "none")
        gk_cfg = load_player_config(gk_id)
        _is_side_early = "side" in str(bg_ctx.get("view_id", "")).lower()

        if is_catch:
            t_catch = t_kick + flight_dur
            _freeze_dur = round(max(0.1, total_duration - t_catch), 2)
            gk_actions = [
                {"action_id": "gk_idle", "duration_sec": round(t_catch, 2), "loop_allowed": True,
                 "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_catch, 2), "x": 0.0, "y": 0.0}]},
                {"action_id": "gk_idle_ball", "duration_sec": _freeze_dur, "loop_allowed": False,
                 "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _freeze_dur, "x": 0.0, "y": 0.0}]}
            ]
            # Exakte Handposition für gk_idle_ball berechnen
            gk_scale_mid = get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg)
            if _is_side_early:
                is_away = bool(shot_context.get("is_away", False))
                delta_catch_x = (527.5 - 512.0) * gk_scale_mid if not is_away else (496.5 - 512.0) * gk_scale_mid
                delta_catch_y = (475.8 - 900.0) * gk_scale_mid
            else:
                delta_catch_x = (514.6 - 512.0) * gk_scale_mid
                delta_catch_y = (583.9 - 900.0) * gk_scale_mid

            ball_tx = round(gk_base_x + delta_catch_x, 2)
            ball_ty = round(gk_base_y + delta_catch_y, 2)
            shot_context["ball_tx"] = ball_tx
            shot_context["ball_ty"] = ball_ty
        else:
            idle_dur = round(total_duration, 2)
            gk_actions = [
                {"action_id": "gk_idle", "duration_sec": idle_dur, "loop_allowed": True,
                 "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": idle_dur, "x": 0.0, "y": 0.0}]}
            ]

        for act in gk_actions:
            if not act.get("view"):
                act["view"] = gk_view
        _, gk_club, gk_kit_id, _ = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx, gk_id=gk_id, gk_cfg=gk_cfg)
        gk_entity = {
            "entity_id": "player_gk",
            "entity_type": "player",
            "player_id": gk_id,
            "club_id": gk_club,
            "kit_id": gk_kit_id,
            "view": gk_view,
            "spawn_anchor": None,
            "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
            "scale_mul": get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg),
            "z_index": 3100.0 if _is_side_early else Z_GK,
            "use_projection_scale": True,
            "actions": gk_actions
        }
        _bimp = _GK_PHYSICS.get("ball_impact", {})
        _goal_bounce_y = float(_bimp.get("goal_bounce_y", 725.8))
        _goal_bounce_xoff = float(_bimp.get("goal_bounce_x_offset", 40.0))
        ball_impact = {
            "t_goal": t_kick + flight_dur,
            "t_drop": t_kick + flight_dur + 0.3,
            "ball_tx": ball_tx, "ball_ty": ball_ty,
            "goal_bounce_x_target": ball_tx,
            "goal_bounce_y": gk_base_y if _is_side_early else _goal_bounce_y,
            "goal_rot_dir": 1.0,
            "block_bounce_x": gk_base_x if _is_side_early else GK_CENTER_X,
            "block_bounce_y": gk_base_y if _is_side_early else float(_bimp.get("center", {}).get("block_bounce", {}).get("y", 756.5)),
            "block_rot_dir": 1.0,
            "roll_target_x": gk_base_x if _is_side_early else GK_CENTER_X,
            "roll_target_y": gk_base_y if _is_side_early else float(_bimp.get("center", {}).get("roll_target", {}).get("y", 767.9)),
        }
        print(f"[GK_MIDDLE] Idle-only GK at x={gk_base_x if _is_side_early else GK_CENTER_X} y={gk_base_y if _is_side_early else GK_SPAWN_Y} (catch_target={ball_tx:.1f}, {ball_ty:.1f})", flush=True)
        return gk_entity, ball_impact

    # 🚀 EARLY EXIT: target_side == 'middle_high' 🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀🚀
    # GK springt gk_jump_short_r (+10px X), auf contact-frame wechsel zu falling, landet auf GK_LANDING_Y
    _is_side_mh_chk = "side" in str(bg_ctx.get("view_id", "")).lower()
    if (
        target_side == "middle_high"
        and not has_explicit_dive
        and not (gk_behavior == "catch" and not is_goal_scored)
        and (_is_side_mh_chk or abs(float(ball_tx) - float(gk_base_x)) < 35.0)
    ):
        from pipeline.playbook_helpers import get_action_duration
        _mid_x_offset = float(_GK_PHYSICS.get("jump", {}).get("middle_high_x_offset", 10.0))
        t_goal = t_kick + flight_dur

        # Deterministische Seitenwahl: Zielseite (ball_tx) -> Tie-Breaker Schuss-Startseite (ball_sx) -> Fallback "l"
        _dx_target = float(ball_tx) - float(gk_base_x)
        if abs(_dx_target) >= 5.0:
            _mh_side = "l" if _dx_target > 0.0 else "r"
        else:
            _sx_raw = shot_context.get("ball_sx", shot_context.get("striker_pos", {}).get("x", gk_base_x))
            _dx_origin = float(_sx_raw) - float(gk_base_x)
            if abs(_dx_origin) >= 5.0:
                _mh_side = "l" if _dx_origin > 0.0 else "r"
            else:
                _mh_side = "l"

        _jump_action = f"gk_jump_short_{_mh_side}"
        _jump_goal_action = f"gk_jump_short_goal_{_mh_side}"
        _jump_catch_action = f"gk_jump_short_catch_{_mh_side}"
        _jump_dur_full = get_action_duration(_jump_action, 2.767)
        _jump_goal_dur = get_action_duration(_jump_goal_action, round(76.0 / 30.0, 3))

        _is_side_mh = "side" in str(bg_ctx.get("view_id", "")).lower()
        is_catch = (gk_behavior == "catch" and not is_goal_scored)
        _route_y = 0.0 if _is_side_mh else round(GK_LANDING_Y - GK_SPAWN_Y, 1)

        if is_catch:
            _jump_dur_full_catch = get_action_duration(_jump_catch_action, _jump_dur_full)
            _jump_dur = round(max(0.2, total_duration - t_kick), 3)
            gk_actions_mh = [
                {"action_id": "gk_idle", "duration_sec": round(t_kick, 2), "loop_allowed": True,
                 "start_frame": 0,
                 "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_kick, 2), "x": 0.0, "y": 0.0}]},
                {"action_id": _jump_catch_action, "duration_sec": _jump_dur, "loop_allowed": False,
                 "routes": [
                     {"t": 0.0,                             "x": 0.0,   "y": 0.0},
                     {"t": round(t_goal - t_kick, 3),       "x": -10.0, "y": 0.0},
                     {"t": _jump_dur_full_catch,            "x": -10.0, "y": _route_y},
                     {"t": _jump_dur,                       "x": -10.0, "y": _route_y}
                 ]}
            ]
        elif is_goal_scored:
            # Zentral hohe Tore (middle_high / top_center / goal_middle_high):
            # Sauber gebackene Übergangs-Action gk_jump_short_goal_l/r (1..76) + Freeze auf Frame 76
            _contact_lead = round(27.0 / 30.0, 3)
            t_dive_start = round(max(0.0, min(t_goal, max(t_kick, t_goal - _contact_lead))), 3)
            _freeze_dur = round(max(0.1, total_duration - t_dive_start - _jump_goal_dur), 2)
            gk_actions_mh = []
            if t_dive_start > 0.01:
                gk_actions_mh.append(
                    {"action_id": "gk_idle", "duration_sec": t_dive_start, "loop_allowed": True,
                     "start_frame": 0,
                     "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_dive_start, "x": 0.0, "y": 0.0}]}
                )
            gk_actions_mh.append(
                {"action_id": _jump_goal_action, "duration_sec": _jump_goal_dur, "loop_allowed": False,
                 "routes": [
                     {"t": 0.0, "x": 0.0, "y": 0.0},
                     {"t": round(min(_jump_goal_dur, max(0.2, t_goal - t_dive_start)), 3), "x": 0.0, "y": _route_y},
                     {"t": _jump_goal_dur, "x": 0.0, "y": _route_y}
                 ]}
            )
            if _freeze_dur > 0.05:
                gk_actions_mh.append(
                    {"action_id": _jump_goal_action, "duration_sec": _freeze_dur, "loop_allowed": False,
                     "freeze": True, "freeze_frame": 76, "start_frame": 76,
                     "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _freeze_dur, "x": 0.0, "y": 0.0}]}
                )
        else:
            # Gehaltene hohe zentrale Schüsse (is_goal=False, Parade): gk_jump_short_l/r komplett (1..83), stehend & ballfrei
            _jump_dur = round(max(0.2, total_duration - t_kick), 3)
            gk_actions_mh = [
                {"action_id": "gk_idle", "duration_sec": round(t_kick, 2), "loop_allowed": True,
                 "start_frame": 0,
                 "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_kick, 2), "x": 0.0, "y": 0.0}]},
                {"action_id": _jump_action, "duration_sec": _jump_dur, "loop_allowed": False,
                 "routes": [
                     {"t": 0.0,                             "x": 0.0, "y": 0.0},
                     {"t": round(min(_jump_dur, max(0.2, t_goal - t_kick)), 3), "x": 0.0, "y": 0.0},
                     {"t": _jump_dur,                       "x": 0.0, "y": 0.0}
                 ]}
            ]

        gk_id = getattr(getattr(playbook, "cast", None), "gk", "none") if hasattr(playbook, "cast") else (playbook.get("cast", {}).get("gk", "none") if isinstance(playbook, dict) else "none")
        gk_cfg = load_player_config(gk_id)
        for act in gk_actions_mh:
            if not act.get("view"):
                act["view"] = gk_view
        _, gk_club, gk_kit_id, _ = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx, gk_id=gk_id, gk_cfg=gk_cfg)
        gk_entity = {
            "entity_id": "player_gk",
            "entity_type": "player",
            "player_id": gk_id,
            "club_id": gk_club,
            "kit_id": gk_kit_id,
            "view": gk_view,
            "spawn_anchor": None,
            "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
            "scale_mul": get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg),
            "z_index": 3100.0 if _is_side_mh else Z_GK,
            "use_projection_scale": True,
            "actions": gk_actions_mh
        }
        _bimp = _GK_PHYSICS.get("ball_impact", {})
        _goal_bounce_y = float(_bimp.get("goal_bounce_y", 725.8))
        ball_impact = {
            "t_goal": t_goal,
            "t_drop": t_goal + 0.3,
            "ball_tx": ball_tx, "ball_ty": ball_ty,
            "goal_bounce_x_target": ball_tx,
            "goal_bounce_y": gk_base_y if _is_side_mh else _goal_bounce_y,
            "goal_rot_dir": 1.0,
            "block_bounce_x": (gk_base_x + _mid_x_offset) if _is_side_mh else (GK_CENTER_X + _mid_x_offset),
            "block_bounce_y": gk_base_y if _is_side_mh else float(_bimp.get("center", {}).get("block_bounce", {}).get("y", 756.5)),
            "block_rot_dir": -1.0,
            "roll_target_x": (gk_base_x + _mid_x_offset) if _is_side_mh else (GK_CENTER_X + _mid_x_offset),
            "roll_target_y": gk_base_y if _is_side_mh else float(_bimp.get("center", {}).get("roll_target", {}).get("y", 767.9)),
        }
        if is_goal_scored and not is_catch:
            print(f"[GK_MIDDLE_HIGH] {_jump_goal_action} at t={t_dive_start:.2f} (t_goal={t_goal:.2f})", flush=True)
        else:
            print(f"[GK_MIDDLE_HIGH] {_jump_action if not is_catch else _jump_catch_action} (side={_mh_side}), contact at t={t_goal:.2f}", flush=True)
        return gk_entity, ball_impact

    import math
    
    # Calculate visible goal width in pixels to determine perspective foreshortening
    if hasattr(pitch, "goal_targets"):
        lp = pitch.goal_targets.get("left_low", {})
        rp = pitch.goal_targets.get("right_low", {})
        if "x" in lp and "x" in rp:
            goal_width_px = math.hypot(rp["x"] - lp["x"], rp["y"] - lp["y"])
        else:
            goal_width_px = 250.0
    else:
        goal_width_px = 250.0
        
    if goal_width_px < 10.0:
        goal_width_px = 250.0 # fallback for front_view approx
        
    # The constants in _GK_PHYSICS were tuned for front_view where the goal is ~250px wide.
    perspective_scale = goal_width_px / 250.0
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()

    _goalline_slope_dy_dx = 0.0
    _span_x_scale = 1.0
    if is_side_view and hasattr(pitch, "goal_targets"):
        _lp_gl = pitch.goal_targets.get("left_post_goalline", {})
        _rp_gl = pitch.goal_targets.get("right_post_goalline", {})
        if "x" in _lp_gl and "x" in _rp_gl:
            _dx_gl = float(_rp_gl["x"]) - float(_lp_gl["x"])
            _dy_gl = float(_rp_gl["y"]) - float(_lp_gl["y"])
            if abs(_dx_gl) > 1e-5:
                _goalline_slope_dy_dx = _dy_gl / _dx_gl
                _span_x_scale = max(0.1, abs(_dx_gl) / 377.5)
            elif is_side_view:
                _goalline_slope_dy_dx = 1.0 if is_away else -1.0

    force_correct = (gk_dive == "correct")
    # GOAL + Corner: GK springt in die richtige Richtung (fast-gefangen), nur ±10px daneben
    # Short Jump: GK springt IMMER zum Target (nie weg) — force_correct
    dist_x_to_ball = ball_tx - gk_base_x
    
    # Normalize the distance using perspective_scale so side_view can trigger long jumps
    if is_side_view:
        # In side view, the goal line is diagonal, so lateral distance involves both X and Y screen coords.
        lateral_dist = math.hypot(ball_tx - gk_base_x, ball_ty - gk_base_y)
        normalized_dist_x = lateral_dist / perspective_scale if perspective_scale > 0 else lateral_dist
    else:
        # In front view, the goal line is purely horizontal
        normalized_dist_x = dist_x_to_ball / perspective_scale if perspective_scale > 0 else dist_x_to_ball    
    _short_thresh = float(_GK_PHYSICS.get("jump", {}).get("short_jump_threshold", 150.0))
    _preshot_thresh = float(_GK_PHYSICS.get("sidestep", {}).get("preshot_threshold_px", 120.0))
    if is_side_view and hasattr(pitch, "goal_targets"):
        _lp_gl = pitch.goal_targets.get("left_post_goalline", {})
        _rp_gl = pitch.goal_targets.get("right_post_goalline", {})
        if "x" in _lp_gl and "x" in _rp_gl:
            goal_center_x = (float(_lp_gl["x"]) + float(_rp_gl["x"])) / 2.0
        else:
            goal_center_x = gk_base_x
    elif is_side_view:
        goal_center_x = gk_base_x
    else:
        goal_center_x = 1258.4
    is_penalty = bool(
        getattr(playbook, "playbook_type", "") == "penalty"
        or shot_context.get("is_penalty", False)
        or shot_context.get("playbook_type") == "penalty"
    )

    # Pre-Shot Stellungsspiel (Winkelverkürzung zur kurzen Ecke)
    _sidestep_cfg = _GK_PHYSICS.get("sidestep", {})
    _step_px_nominal = float(_sidestep_cfg.get("step_px", 28.0))
    _step_dur = float(_sidestep_cfg.get("default_duration_sec", 0.567))
    _trigger_thresh = float(_sidestep_cfg.get("trigger_threshold_px", 95.0))
    _preshot_min_lead = float(_sidestep_cfg.get("preshot_min_lead_sec", 1.0))

    is_keeper_centered = abs(gk_base_x - goal_center_x) <= (30.0 * _span_x_scale if is_side_view else 30.0)
    shooter_sx = shot_context.get("ball_sx")

    use_preshot_step = False
    preshot_dx = 0.0
    preshot_dy = 0.0
    preshot_step_action = "gk_sidestep_r"

    if is_keeper_centered and not is_penalty:
        if is_side_view:
            shooter_sy = shot_context.get("ball_sy") or shot_context.get("ball_sy_ground")
            y0 = shot_context.get("y0")
            is_flank_attack = False
            flank_near_post_dir = 0
            if y0 is not None:
                # In logical pitch coords:
                # away_goal (facing +x): y < 0 is Far Post (left), y > 0 is Near Post (right)
                # home_goal (facing -x): y < 0 is Far Post (right), y > 0 is Near Post (left)
                if abs(float(y0)) >= 10.0 and t_kick >= _preshot_min_lead:
                    is_flank_attack = True
                    if is_away:
                        flank_near_post_dir = -1 if float(y0) < 0 else 1
                    else:
                        flank_near_post_dir = 1 if float(y0) < 0 else -1
            elif shooter_sy is not None and t_kick >= _preshot_min_lead:
                flank_offset_y = float(shooter_sy) - gk_base_y
                if abs(flank_offset_y) >= 60.0:
                    is_flank_attack = True
                    if is_away:
                        flank_near_post_dir = -1 if flank_offset_y < 0 else 1
                    else:
                        flank_near_post_dir = 1 if flank_offset_y < 0 else -1

            if is_flank_attack:
                use_preshot_step = True
                preshot_step_px = round(_step_px_nominal * _span_x_scale, 2)
                preshot_dx = preshot_step_px if flank_near_post_dir > 0 else -preshot_step_px
                preshot_dy = round(preshot_dx * _goalline_slope_dy_dx, 2)
                preshot_step_action = "gk_sidestep_l" if flank_near_post_dir > 0 else "gk_sidestep_r"
                print(f"[GK_PRESHOT_SIDE] Flank angle coverage: step={preshot_step_action} ({preshot_dx:+.1f}px, {preshot_dy:+.1f}px)", flush=True)

        elif shooter_sx is not None:
            shooter_offset_from_center = float(shooter_sx) - goal_center_x
            if abs(shooter_offset_from_center) >= _preshot_thresh and t_kick >= _preshot_min_lead:
                use_preshot_step = True
                if shooter_offset_from_center > 0:
                    preshot_dx = _step_px_nominal
                    preshot_step_action = "gk_sidestep_l"
                else:
                    preshot_dx = -_step_px_nominal
                    preshot_step_action = "gk_sidestep_r"
                print(f"[GK_PRESHOT] Angle coverage: shooter_x={shooter_sx:.1f} -> step={preshot_step_action} ({preshot_dx:+.1f}px) to cover near post", flush=True)

    effective_gk_base_x = gk_base_x + preshot_dx
    effective_gk_base_y = gk_base_y + preshot_dy

    # GK-Ecke (Torwartecke) Erkennung:
    gk_offset = effective_gk_base_x - goal_center_x
    _gk_corner_thresh = (25.0 * _span_x_scale) if is_side_view else 25.0
    if gk_offset > _gk_corner_thresh:
        gk_corner = "right"
    elif gk_offset < -_gk_corner_thresh:
        gk_corner = "left"
    else:
        gk_corner = None

    # Target-Ecke (shot_context["target"] hat Vorrang vor Top-Level playbook.target bei Rebound-Erstschüssen!):
    _target_corner_thresh = (15.0 * _span_x_scale) if is_side_view else 15.0
    _ctx_target_str = str(shot_context.get("target") or "").lower()
    target_str = (
        (str(target_side).lower() + " " + _ctx_target_str)
        if _ctx_target_str
        else (str(target_side).lower() + " " + str(getattr(playbook, "target", "")).lower())
    )
    if any(k in target_str for k in ("right", "rechts")):
        target_corner = "right"
    elif any(k in target_str for k in ("left", "links")):
        target_corner = "left"
    elif is_side_view:
        y_diff = ball_ty - gk_base_y
        if is_away:
            target_corner = "left" if y_diff < -15.0 else ("right" if y_diff > 15.0 else "center")
        else:
            target_corner = "left" if y_diff > 15.0 else ("right" if y_diff < -15.0 else "center")
    else:
        if ball_tx > goal_center_x + _target_corner_thresh:
            target_corner = "right"
        elif ball_tx < goal_center_x - _target_corner_thresh:
            target_corner = "left"
        else:
            target_corner = "center"

    # UI override handling für short dives:
    gk_dive_for_resolver = None
    explicit_short = False
    if gk_dive and str(gk_dive).lower() not in ("auto", "correct", "idle", "middle", "middle_high", "none", ""):
        gk_dive_str = str(gk_dive).lower()
        if any(k in gk_dive_str for k in ("short", "block_short", "grab_down")):
            explicit_short = True
            gk_dive_for_resolver = "left" if any(k in gk_dive_str for k in ("left", "links")) else "right"
        else:
            gk_dive_for_resolver = gk_dive

    effective_short_thresh = _short_thresh if not is_side_view else (_short_thresh * _span_x_scale)
    if is_side_view:
        dist_from_eff_gk = math.hypot(ball_tx - effective_gk_base_x, ball_ty - effective_gk_base_y)
    else:
        dist_from_eff_gk = abs(ball_tx - effective_gk_base_x)

    is_in_gk_corner = False
    if explicit_short:
        is_in_gk_corner = True
    elif gk_corner is not None:
        if target_corner == gk_corner:
            if is_goal_scored and not is_side_view and dist_from_eff_gk > effective_short_thresh:
                is_in_gk_corner = False
            else:
                is_in_gk_corner = True
        else:
            is_in_gk_corner = False
    else:
        if not is_penalty and dist_from_eff_gk <= (effective_short_thresh * 0.5) and target_corner != "center":
            is_in_gk_corner = True

    shared_gk_jump_action = getattr(playbook, "shared_gk_jump_action", None)
    if shared_gk_jump_action:
        _shared_gk_str = str(shared_gk_jump_action).strip()
        if _shared_gk_str.startswith(("gk_jump_short", "gk_block_short", "gk_grab_down")):
            is_in_gk_corner = True
        elif _shared_gk_str.startswith(("gk_jump_l", "gk_jump_r", "gk_jump_catch")):
            is_in_gk_corner = False

    use_short_jump_dynamic = is_in_gk_corner

    # High / Corner vs Down Bestimmung
    is_corner_shot = bool(is_corner or is_high or "corner" in target_str or "high" in target_str or "hoch" in target_str)
    is_down_shot = bool("down" in target_str or "unten" in target_str or "low" in target_str or not is_corner_shot)

    force_correct = shot_context.get("force_correct", False)
    _is_penalty_auto_goal = (
        is_penalty
        and is_goal_scored
        and str(gk_dive or "auto").strip().lower() == "auto"
    )
    if _is_penalty_auto_goal:
        # UI-Beschreibung fuer Elfmeter + Tor + gk_dive="auto":
        # "Zufaellige falsche Ecke" -> GK hechtet in die entgegengesetzte Ecke!
        force_correct = False
    elif is_in_gk_corner or (is_goal_scored and is_corner_shot) or getattr(playbook, "playbook_type", "") in ("open_play", "finesse_shot", "cross", "penalty", "corner", "freekick"):
        force_correct = True

    # Action bestimmen
    # Bei zentralem Ziel ("center") die tatsächliche Richtung relativ zur GK-Position ableiten,
    # damit der Keeper bei einem Block/Save nie in die falsche Richtung hechtet (z.B. gk_jump_short_l bei ball_tx < gk_base_x).
    eff_target_side = target_side
    if not gk_dive_for_resolver and (
        str(target_side).lower() == "center"
        or (not is_side_view and str(target_side).lower() in ("middle", "middle_high"))
    ):
        eff_target_side = "right" if (ball_tx >= effective_gk_base_x) else "left"

    gk_jump_action = resolve_gk_action(
        target_side=eff_target_side,
        is_high=is_high,
        is_goal=is_goal_scored,
        is_front=is_front,
        is_away_goal=is_away,
        gk_behavior=gk_behavior,
        use_short_jump=is_in_gk_corner,
        gk_dive_override=gk_dive_for_resolver,
        force_correct=force_correct,
        is_corner=is_corner_shot,
        is_down=is_down_shot,
        is_in_gk_corner=is_in_gk_corner,
    )
    if shared_gk_jump_action and str(shared_gk_jump_action).strip().startswith(
        ("gk_jump", "gk_block", "gk_grab", "gk_catch_middle", "gk_save_rebound")
    ):
        _sh_act = str(shared_gk_jump_action).strip()
        # In front_view/goal_review bei flacher Block-Parade (goal_*_down): gleiche Sprungseite (_l/_r)
        # wie in side_view behalten, aber flachen Boden-Block (gk_block_short_*) statt hoch schwebendem gk_jump_* nutzen!
        if (
            is_front
            and (not is_goal_scored)
            and gk_behavior == "block"
            and is_down_shot
            and (not is_corner_shot)
            and (not is_high)
            and _sh_act in ("gk_jump_l", "gk_jump_r")
        ):
            gk_jump_action = "gk_block_short_l" if _sh_act.endswith("_l") else "gk_block_short_r"
        else:
            gk_jump_action = _sh_act

    # Scramble / Doppelparaden-Pilot (HUB_GK -> HUB_GK):
    # Wenn ein Block mit Folge-Schuss ansteht (recovery_mode="scramble") und der Keeper
    # gk_save_rebound_l/_r auf Disk besitzt (aktuell Pilot: urbig), nutze diese statt roll_to_sit_*.
    # Alle anderen Keeper fallen automatisch und verlustfrei auf das bisherige Verhalten zurück.
    _rec_mode = str(shot_context.get("recovery_mode") or "").strip().lower()
    if (
        _rec_mode == "scramble"
        and (not is_goal_scored)
        and gk_behavior == "block"
        and (not gk_jump_action.startswith("gk_save_rebound_"))
    ):
        _reb_side = "_l" if "_l" in gk_jump_action else "_r"
        _reb_cand = f"gk_save_rebound{_reb_side}"
        _chk_gk_id, _chk_gk_club, _chk_gk_kit, _ = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx)
        if _keeper_has_action_on_disk(_chk_gk_club, _chk_gk_kit, _chk_gk_id, _reb_cand, bg_ctx=bg_ctx):
            print(
                f"[GK_SCRAMBLE] {_chk_gk_club}/{_chk_gk_kit}/{_chk_gk_id}: "
                f"{gk_jump_action} -> {_reb_cand} (HUB_GK->HUB_GK auf Disk verfuegbar)",
                flush=True,
            )
            gk_jump_action = _reb_cand
            use_short_jump_dynamic = False
            is_in_gk_corner = False

    # 2b. Anchors laden — GK Route Targets als SSOT
    anchors = pitch.anchors
    is_side_view = "side" in str(bg_ctx.get("view_id", "")).lower()

    if gk_dive_for_resolver:
        screen_side = "left" if any(k in str(gk_dive_for_resolver).lower() for k in ("left", "links")) else "right"
    else:
        screen_side = "right" if "_l" in gk_jump_action else ("left" if "_r" in gk_jump_action else target_side)

    # GK Dive High/Low Bestimmung inkl. UI-Klartext ("hoch_links", "hoch_rechts", "left_high", "right_high")
    if gk_dive in ("left_high", "right_high", "hoch_links", "hoch_rechts", "high_left", "high_right"):
        gk_is_diving_high = True
    elif gk_dive in ("left", "right", "unten_links", "unten_rechts", "left_low", "right_low", "low_left", "low_right"):
        gk_is_diving_high = False
    else:
        gk_is_diving_high = bool(is_corner or is_high)

    # Wähle den passenden GK-Landing-Anchor aus goal_targets (SSOT aus landing_anchors.txt!)
    if hasattr(pitch, "goal_targets"):
        gt = pitch.goal_targets
        prefix = ("away_" if is_away else "home_") if is_side_view else ""
        if screen_side == "center":
            landing_key = f"{prefix}landing_mid_up"
        else:
            var_name = "corner" if gk_is_diving_high else "down"
            landing_key = f"{prefix}landing_side_{screen_side}_{var_name}"

        landing_anchor = (
            gt.get(landing_key) 
            or gt.get(f"{prefix}{screen_side}_low", {}) 
            or gt.get(landing_key.replace(prefix, ""), {})
        )
        _anchor_route_x_abs = float(landing_anchor.get("x", gk_base_x))
        _anchor_landing_y = float(landing_anchor.get("y", gk_base_y))
    else:
        _anchor_route_x_abs = gk_base_x
        _anchor_landing_y = gk_base_y

    # Relative Distanz: Anchor-Body-Target minus gk_base_x (immer positiv, Vorzeichen kommt von _screen_sign)
    _screen_sign = gk_pov_screen_sign(gk_jump_action, is_away_goal=is_away)
    _anchor_dist_abs = abs(_anchor_route_x_abs - gk_base_x)
    # Y-Route: Delta von gk_base_y zu _anchor_landing_y (positiv = nach unten im Screen)
    _anchor_route_y = _anchor_landing_y - gk_base_y
    print(f"[GK_ANCHOR] screen_side={screen_side} anchor_x={_anchor_route_x_abs} gk_base_x={gk_base_x} dist_abs={_anchor_dist_abs:.1f} sign={_screen_sign:+d} goal={getattr(playbook, 'is_goal', True)}", flush=True)


    if use_short_jump_dynamic:
        # ── Kurze Ecke (|dist_x| <= 100px) ────────────────────────────────────
        if not getattr(playbook, 'is_goal', True):
            # Save/Block: GK zu Anchor-Ziel.
            pixel_travel = _anchor_dist_abs
        else:
            # Goal: GK springt WEG vom Ball → 60px in Action-Richtung
            pixel_travel = _GK_PHYSICS.get("jump", {}).get("goal_miss_x_short", 60.0)
    else:
        # ── Lange Ecke ─────────────────────────────────────────────────────────
        if not getattr(playbook, 'is_goal', True):
            # Save: Körper springt in Richtung des Balls, Hände reichen ~373px skaliert weiter
            scale_mul = 1.0
            try:
                scale_mul = get_player_scale(GK_SPAWN_Y, bg_ctx)
            except Exception:
                pass

            scaled_hand_offset = round(_GK_PHYSICS.get("jump", {}).get("hand_reach_px", 373.0) * scale_mul, 2)
            # Anchor-Distance: exaktes Ziel aus anchors.json minus GK spawn_x
            if _anchor_dist_abs > scaled_hand_offset:
                pixel_travel = round((_anchor_dist_abs - scaled_hand_offset) * 2.2, 2)
            else:
                # Ball liegt innerhalb Handreichweite, GK braucht kaum Körperbewegung
                pixel_travel = round(_anchor_dist_abs * 0.6, 2)
        else:
            # Goal: The GK jumps in the wrong direction or misses
            pixel_travel = _GK_PHYSICS.get("jump", {}).get("goal_miss_x_long", 119.0)

    # In side view, the perspective foreshortening is severe. The sprite also scales up, 
    # making movement look massive. We drastically reduce pixel travel here.
    if is_side_view:
        perspective_scale = perspective_scale * 0.4
        
    scaled_pixel_travel = pixel_travel * perspective_scale

    # =========================================================================
    # FIX 1: STRICT ANCHOR-BASED TRANSLATION (Decouple from Ball entirely)
    # =========================================================================
    default_route_x = _anchor_route_x_abs - gk_base_x
    default_route_y = _anchor_landing_y - gk_base_y
    
    gk_route_x_ov = shot_context.get("override_route_x", default_route_x)
    gk_route_y_ov = shot_context.get("override_route_y", default_route_y)
    print(f"[GK_RULE] dist_x={dist_x_to_ball:+.1f} anchor_dist={_anchor_dist_abs:.1f} short={use_short_jump_dynamic} action={gk_jump_action} route_x={gk_route_x_ov:+.1f} route_y={gk_route_y_ov:+.1f} behavior={gk_behavior} goal={getattr(playbook, 'is_goal', True)}", flush=True)

    # 3. Action-Timing + Anchor laden
    paths_cfg = bg_ctx.get("paths_cfg", {})
    base_dir = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent.parent.parent))
    actions_dir = base_dir / "config" / "actions"

    gk_action_file = resolve_action_path(actions_dir, gk_jump_action)
    def_jump_f    = 17
    def_mid_f     = 22 if (use_short_jump_dynamic or gk_jump_action.startswith("gk_jump_short")) else 28
    def_land_f    = 37 if (use_short_jump_dynamic or gk_jump_action.startswith("gk_jump_short")) else 45
    def_contact_f = 27 if (use_short_jump_dynamic or gk_jump_action.startswith("gk_jump_short")) else 34
    gk_jump_f, gk_mid_f, gk_land_f, gk_contact_f = def_jump_f, def_mid_f, def_land_f, def_contact_f
    gk_start_f = 0
    gk_jump_dur = 2.0
    # Fallback-Werte aus Config (config/gk/gk_physics.json → native_render)
    _nat = _GK_PHYSICS.get("native_render", {})
    _ACT_ANCHOR_X  = _nat.get("default_anchor_x", 1280.0)
    _ACT_ANCHOR_Y  = _nat.get("default_anchor_y", 720.0)
    _ACT_SCALE_MUL = _nat.get("default_scale_mul",   0.1)
    if gk_action_file.exists():
        try:
            with open(gk_action_file, "r", encoding="utf-8-sig") as f:
                gk_act_cfg = json.load(f)
            timing       = gk_act_cfg.get("timing", {})
            gk_start_f   = int(timing.get("frame_start", 0))
            gk_jump_f    = int(timing.get("jump_start_frame", def_jump_f))
            gk_mid_f     = int(timing.get("jump_mid_frame",   def_mid_f))
            gk_land_f    = int(timing.get("jump_end_frame",   def_land_f))
            gk_contact_f = int(timing.get("contact_frame", def_contact_f))
            gk_jump_dur  = float(timing.get("frame_end",   98)) / 30.0
            # Anchor: Position der Hände/Kontaktpunkt im nativen 2560x1440 Render
            _ACT_ANCHOR_X  = float(timing.get("anchor_x", 1280.0))
            _ACT_ANCHOR_Y  = float(timing.get("anchor_y", 720.0))
            _ACT_SCALE_MUL = float(gk_act_cfg.get("defaults", {}).get("scale_mul", 0.1))
        except Exception:
            pass

    # 4b. Landing-Anchor Offsets relativ zu effective_gk_base & X/Y Route Targets
    landing_x_ov = round(_anchor_route_x_abs - effective_gk_base_x, 2)
    default_fwd_y = float(_GK_PHYSICS.get("jump", {}).get("landing_forward_y", 20.0))
    if is_side_view:
        if abs(_anchor_landing_y - gk_base_y) >= 1.0:
            fwd_land_y = round(_anchor_landing_y - gk_base_y, 2)
        else:
            fwd_land_y = round(landing_x_ov * _goalline_slope_dy_dx, 2)
    else:
        fwd_land_y = default_fwd_y
    landing_y_ov = fwd_land_y

    is_goal_scored = shot_context.get("is_goal", getattr(playbook, 'is_goal', False if getattr(playbook, 'outcome', '') in ('gk_catch', 'miss') else True))
    gk_jumped_wrong_way = is_goal_scored and ((_screen_sign > 0) != (ball_tx > effective_gk_base_x))

    # Lade View-spezifischen Contact-Anchor aus der Action-Config:
    if is_front:
        cam_view = "CAM_front"
    elif is_side_view:
        cam_view = "CAM_side_left" if is_away else "CAM_side_right"
    else:
        cam_view = "CAM_back"
    anchors_by_view = gk_act_cfg.get("anchors_by_view", {}) if ('gk_act_cfg' in locals() and gk_act_cfg) else {}
    view_contact_cfg = anchors_by_view.get(cam_view, {})
    if not view_contact_cfg and "CAM_front" in anchors_by_view:
        view_contact_cfg = anchors_by_view.get("CAM_front", {})
    contact_anchor_dict = view_contact_cfg.get("contact_anchor", {})

    gk_id = getattr(getattr(playbook, "cast", None), "gk", "none") if hasattr(playbook, "cast") else (playbook.get("cast", {}).get("gk", "none") if isinstance(playbook, dict) else "none")
    gk_cfg = load_player_config(gk_id)
    gk_scale = get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg)

    delta_anchor_x = 0.0
    delta_anchor_y = 0.0
    if contact_anchor_dict and "x" in contact_anchor_dict and "y" in contact_anchor_dict:
        c_x = float(contact_anchor_dict["x"])
        c_y = float(contact_anchor_dict["y"])
        cw = float(contact_anchor_dict.get("canvas_w", 1024.0))
        ch = float(contact_anchor_dict.get("canvas_h", 1080.0))
        cx = c_x * (1024.0 / cw if cw > 0 else 1.0)
        cy = c_y * (1080.0 / ch if ch > 0 else 1.0)
        delta_anchor_x = (cx - 512.0) * gk_scale
        delta_anchor_y = (cy - 900.0) * gk_scale

    is_short_jump = gk_jump_action.startswith("gk_jump_short")
    is_grab_down = gk_jump_action.startswith("gk_grab_down")
    is_block_short = gk_jump_action.startswith("gk_block_short")
    if (is_short_jump or is_grab_down or is_block_short) and contact_anchor_dict and "x" in contact_anchor_dict and "y" in contact_anchor_dict:
        if not is_goal_scored and not gk_jumped_wrong_way:
            # CATCH / BLOCK / SAVE:
            # Ball und Contact Anchor stimmen exakt überein (Hands landen auf ball_tx, ball_ty):
            if is_side_view:
                # In side_view ist die halbe Torbreite nur ±38.5 px (X & Y entlang der Torlinie):
                # Begrenze gk_route_x_ov sauber innerhalb der Torbreite statt Front-View-Anchor abzuziehen.
                _raw_sv_x = ball_tx - effective_gk_base_x
                gk_route_x_ov = round(max(-32.0, min(32.0, _raw_sv_x)), 2)
                if is_penalty:
                    fwd_pitch_x = 18.0 if not is_away else -18.0
                    fwd_pitch_y = 6.0
                else:
                    # Side-View-Catch/Block/Save: sauber an der Torlinie bleiben statt +65px rauszuschießen
                    fwd_pitch_x = 12.0 if not is_away else -12.0
                    fwd_pitch_y = 6.0
                landing_x_ov = round(gk_route_x_ov + fwd_pitch_x, 2)
                landing_y_ov = round(gk_route_x_ov * _goalline_slope_dy_dx + fwd_pitch_y, 2)
            else:
                gk_route_x_ov = round((ball_tx - delta_anchor_x) - effective_gk_base_x, 2)
                if is_block_short and gk_behavior == "block":
                    # Gemeinsame 2D-World-Space-SSOT auch für flachen Front-View/goal_review-Block (gk_block_short_*):
                    _goal_hw_px_s = _get_drawn_goal_half_width_px(bg_ctx, is_side_view=False, is_away_goal=is_away)
                    _tgt_ls = str(shot_context.get("target") or target_side or "").lower()
                    if any(k in _tgt_ls for k in ("down", "low", "mid", "center")):
                        _tgt_ly_ms = 1.55
                    elif any(k in _tgt_ls for k in ("corner", "top", "high", "upper")):
                        _tgt_ly_ms = 2.00
                    else:
                        _tgt_ly_ms = 1.65
                    _w_land_xs = round((1.0 if _screen_sign > 0 else -1.0) * (_tgt_ly_ms / 3.66) * _goal_hw_px_s, 2)
                    landing_x_ov = round(max(gk_route_x_ov, _w_land_xs) if _screen_sign > 0 else min(gk_route_x_ov, _w_land_xs), 2)
                    landing_y_ov = fwd_land_y
                else:
                    landing_x_ov = gk_route_x_ov
                    if is_grab_down and gk_behavior == "catch":
                        grab_phys = _GK_PHYSICS.get("grab_down", {})
                        landing_y_ov = float(grab_phys.get("forward_slide_y", 0.0))
                    else:
                        landing_y_ov = fwd_land_y

            if is_side_view:
                if gk_behavior == "catch" and not is_goal_scored:
                    gk_route_y_ov = round((ball_ty - delta_anchor_y) - gk_base_y, 2)
                    landing_y_ov = round(max(gk_route_y_ov - 22.0, min(gk_route_y_ov + 22.0, landing_y_ov)), 2)
                else:
                    jump_lift = min(15.0, max(0.0, abs(ball_ty - delta_anchor_y - (gk_base_y + landing_y_ov)) * 0.25)) if (is_corner_shot or gk_is_diving_high) else 0.0
                    gk_route_y_ov = round(landing_y_ov - jump_lift, 2)
            elif is_block_short and gk_behavior == "block":
                # Flacher Boden-Block in front_view/goal_review: kein Hochziehen (-35px) ins obere Netzdrittel!
                gk_route_y_ov = 0.0
            else:
                raw_short_ry = (ball_ty - delta_anchor_y) - gk_base_y
                gk_route_y_ov = round(max(-35.0, min(25.0, raw_short_ry)), 2)
            print(f"[GK_{gk_behavior.upper()}_CONTACT] ball_tx={ball_tx:.1f} ball_ty={ball_ty:.1f} (anc_dx={delta_anchor_x:+.1f}, anc_dy={delta_anchor_y:+.1f}) -> route_x={gk_route_x_ov:+.1f} route_y={gk_route_y_ov:+.1f}", flush=True)
        else:
            # GOAL:
            # Torwart hechtet zum Ball in die Ecke, aber mit garantierter Handschuh-Clearance
            # (>= 0.60 m in front_view/goal_review, außer explizit deflected/fingertip):
            _is_deflected_or_tip = bool(
                shot_context.get("is_deflected", False)
                or "fingertip" in str(shot_context.get("shot_modifier") or "").lower()
            )
            _beat_mode_s = str(
                shot_context.get("beat_mode") or getattr(playbook, "gk_beat_mode", None) or "auto"
            ).strip().lower()
            goal_miss_x = float(_GK_PHYSICS.get("jump", {}).get("goal_miss_x_short", 35.0))
            if is_side_view:
                goal_miss_x = max(goal_miss_x * _span_x_scale, 14.0 if not _is_deflected_or_tip else 8.0)
                dive_dir = 1.0 if ball_tx > effective_gk_base_x else -1.0
                target_contact_x = ball_tx - (dive_dir * goal_miss_x)
                gk_route_x_ov = round(target_contact_x - effective_gk_base_x, 2)
            else:
                if not _is_deflected_or_tip:
                    _goal_hw_px_m = _get_drawn_goal_half_width_px(bg_ctx, is_side_view=False, is_away_goal=is_away)
                    _min_clear_px = round((_goal_hw_px_m / 3.66) * 0.60, 1)
                    goal_miss_x = max(goal_miss_x, _min_clear_px)
                if _beat_mode_s == "rooted":
                    gk_route_x_ov = 0.0
                    target_contact_x = effective_gk_base_x
                else:
                    target_contact_x = ball_tx - (_screen_sign * goal_miss_x)
                    gk_route_x_ov = round((target_contact_x - delta_anchor_x) - effective_gk_base_x, 2)
            if is_side_view:
                if is_penalty:
                    fwd_pitch_x = 25.0 if not is_away else -25.0
                    fwd_pitch_y = 8.0
                else:
                    fwd_pitch_x = 65.0 if not is_away else -65.0
                    fwd_pitch_y = 10.0
                landing_x_ov = round(gk_route_x_ov + fwd_pitch_x, 2)
                landing_y_ov = round(gk_route_x_ov * _goalline_slope_dy_dx + fwd_pitch_y, 2)
            else:
                landing_x_ov = gk_route_x_ov
                landing_y_ov = fwd_land_y
            if is_side_view:
                if gk_behavior == "catch" and not is_goal_scored:
                    gk_route_y_ov = round((ball_ty - delta_anchor_y) - gk_base_y, 2)
                else:
                    jump_lift = min(15.0, max(0.0, abs(ball_ty - delta_anchor_y - (gk_base_y + landing_y_ov)) * 0.25)) if (is_corner_shot or gk_is_diving_high) else 0.0
                    gk_route_y_ov = round(landing_y_ov - jump_lift, 2)
            else:
                raw_short_ry = (ball_ty - delta_anchor_y) - gk_base_y
                gk_route_y_ov = round(max(-35.0, min(25.0, raw_short_ry)), 2)
            print(f"[GK_GOAL_JUMP] Goal short dive (miss_x={goal_miss_x:.1f}px): target_x={target_contact_x:.1f} -> route_x={gk_route_x_ov:+.1f} route_y={gk_route_y_ov:+.1f}", flush=True)
    else:
        # Weite Sprünge (Contact Anchor aus Blender abziehen):
        hand_reach_screen = abs(delta_anchor_x) if delta_anchor_x != 0.0 else (float(_GK_PHYSICS.get("jump", {}).get("hand_reach_px", 373.0)) * gk_scale)
        if not is_goal_scored and not gk_jumped_wrong_way:
            # ── CATCH / BLOCK / SAVE (is_goal = False): Gemeinsame 2D-World-Space-SSOT (ly & lx vor Torlinie) ──
            # Sowohl seitliche Position (ly_m auf Torhalbbreite 3.66m) als auch Tiefe VOR der Torlinie
            # (~1.30m im Fünferraum, statt auf der Linie vor dem Pfosten!) sind view-invariant über
            # side_view, front_view und goal_review synchronisiert.
            raw_route_x = ball_tx - effective_gk_base_x
            _goal_hw_px = _get_drawn_goal_half_width_px(bg_ctx, is_side_view=is_side_view, is_away_goal=is_away)
            _tgt_l = str(shot_context.get("target") or target_side or "").lower()
            if gk_behavior == "block":
                # View-invariantes semantisches Welt-Meter-Ziel (unabhängig von View-spezifischen goal_targets-Offsets):
                # down/mid -> 1.55m (~42% Torhalbbreite), corner/top -> 2.00m (~55% Torhalbbreite)
                if any(k in _tgt_l for k in ("down", "low", "mid", "center")):
                    _target_end_ly_m = 1.55
                elif any(k in _tgt_l for k in ("corner", "top", "high", "upper")):
                    _target_end_ly_m = 2.00
                else:
                    _shot_rel_frac = min(1.0, abs(raw_route_x) / max(10.0, _goal_hw_px))
                    _target_end_ly_m = min(2.05, max(1.30, _shot_rel_frac * 2.20))
            else:
                _shot_rel_frac = min(1.0, abs(raw_route_x) / max(10.0, _goal_hw_px))
                _target_end_ly_m = min(2.20, max(1.30, _shot_rel_frac * 2.45))
            _target_end_frac = (1.0 if _screen_sign > 0 else -1.0) * (_target_end_ly_m / 3.66)

            if is_side_view:
                # Side-View via 3D Camera SSOT (`camera_3d.project_goal`):
                # Gemeinsame Torlinien-Mitte (`gy_norm`), identische Tiefe VOR der Torlinie (`fwd_m_1`)
                # wie in `append_gk_second_save_action` (`1.05 m` bei block/save) — kein 8px-Drift!
                from pipeline.core.camera_3d import project_goal

                _sv_vid = "side_view_away" if is_away else "side_view_home"
                _sv_end = "away" if is_away else "home"
                _canvas_sv = bg_ctx.get("canvas") if isinstance(bg_ctx, dict) else None
                _res_sv = (
                    (int(_canvas_sv["w"]), int(_canvas_sv["h"]))
                    if isinstance(_canvas_sv, dict) and "w" in _canvas_sv and "h" in _canvas_sv
                    else None
                )
                # _screen_sign > 0 = screen-right (+X) -> in side_view_away = near post (+gy), in side_view_home = far post (-gy)
                _gy_sign_sv = (1.0 if _screen_sign > 0 else -1.0) if is_away else (-1.0 if _screen_sign > 0 else 1.0)
                _gy_norm_1 = _gy_sign_sv * (_target_end_ly_m / 3.66)
                if is_penalty:
                    _fwd_dive_m, _fwd_total_m = 0.45, 0.65
                elif gk_behavior in ("block", "save"):
                    _fwd_dive_m, _fwd_total_m = 0.50, 1.05
                else:
                    _fwd_dive_m, _fwd_total_m = 0.25, 0.25
                _dive_u, _, _ = project_goal(_sv_vid, _sv_end, _gy_norm_1, 0.0, fwd_m=_fwd_dive_m, res=_res_sv)
                _land_u, _land_v, _ = project_goal(_sv_vid, _sv_end, _gy_norm_1, 0.0, fwd_m=_fwd_total_m, res=_res_sv)
                gk_route_x_ov = round(_dive_u - effective_gk_base_x, 2)
                landing_x_ov = round(_land_u - effective_gk_base_x, 2)
                landing_y_ov = round(_land_v - effective_gk_base_y, 2)
            else:
                if delta_anchor_x != 0.0:
                    raw_target_x = (ball_tx - delta_anchor_x) - effective_gk_base_x
                    if _screen_sign > 0:
                        gk_route_x_ov = round(max(20.0, raw_target_x), 2)
                    else:
                        gk_route_x_ov = round(min(-20.0, raw_target_x), 2)
                else:
                    if _screen_sign > 0:
                        gk_route_x_ov = round(max(20.0, raw_route_x - hand_reach_screen), 2)
                    else:
                        gk_route_x_ov = round(min(-20.0, raw_route_x + hand_reach_screen), 2)
                # Front-View / goal_review: Kontakt-Frame (F34) bleibt exakt an ball_tx (gk_route_x_ov),
                # und roll_to_sit landet exakt auf demselben Welt-Meter-Ziel (_target_end_frac * _goal_hw_px)!
                if gk_behavior == "block":
                    _world_land_x = round(_target_end_frac * _goal_hw_px, 2)
                    if _screen_sign > 0:
                        landing_x_ov = round(max(gk_route_x_ov, _world_land_x), 2)
                    else:
                        landing_x_ov = round(min(gk_route_x_ov, _world_land_x), 2)
                else:
                    landing_x_ov = gk_route_x_ov
                landing_y_ov = fwd_land_y
            
            # Y-Verschiebung: Dynamisch an tatsächliche Ball-Höhe angepasst (kein starres -110px Schweben)
            is_corner = bool(shot_context.get("is_corner", False) or "corner" in str(target_side).lower() or gk_is_diving_high)
            if is_side_view:
                if gk_behavior == "catch" and not is_goal_scored:
                    target_route_y = (ball_ty - delta_anchor_y) - gk_base_y
                    gk_route_y_ov = round(max(-75.0, min(75.0, target_route_y)), 2)
                    landing_y_ov = round(max(gk_route_y_ov - 22.0, min(gk_route_y_ov + 22.0, landing_y_ov)), 2)
                else:
                    jump_lift = min(15.0, max(0.0, abs(ball_ty - delta_anchor_y - (gk_base_y + landing_y_ov)) * 0.25)) if (is_corner or is_high or gk_is_diving_high) else 0.0
                    gk_route_y_ov = round(landing_y_ov - jump_lift, 2)
            elif (gk_behavior == "catch" and not is_goal_scored):
                target_route_y = (ball_ty - delta_anchor_y) - gk_base_y
                max_up = -110.0
                gk_route_y_ov = round(max(max_up, min(75.0, target_route_y)), 2)
            elif is_corner and not is_in_gk_corner:
                target_route_y = (ball_ty - delta_anchor_y) - gk_base_y
                max_up = -110.0
                gk_route_y_ov = round(max(max_up, min(0.0, target_route_y)), 2)
            else:
                gk_route_y_ov = 0.0
                
            print(f"[GK_{gk_behavior.upper()}_CONTACT] ball_tx={ball_tx:.1f} ball_ty={ball_ty:.1f} (anc_dx={delta_anchor_x:+.1f}, anc_dy={delta_anchor_y:+.1f}) -> route_x={gk_route_x_ov:+.1f} route_y={gk_route_y_ov:+.1f} | Landing anchor: ({landing_x_ov:+.1f}, {landing_y_ov:+.1f})", flush=True)
        else:
            # ── GOAL (is_goal = True): Sprung zum Landungsanchor ──
            if is_in_gk_corner:
                raw_route_x = ball_tx - effective_gk_base_x
                gk_route_x_ov = round(raw_route_x * 0.67, 2)
                if is_side_view:
                    if is_penalty:
                        fwd_pitch_x = 25.0 if not is_away else -25.0
                        fwd_pitch_y = 8.0
                    else:
                        fwd_pitch_x = 65.0 if not is_away else -65.0
                        fwd_pitch_y = 10.0
                    landing_x_ov = round(gk_route_x_ov + fwd_pitch_x, 2)
                    landing_y_ov = round(gk_route_x_ov * _goalline_slope_dy_dx + fwd_pitch_y, 2)
                else:
                    landing_x_ov = gk_route_x_ov
                    landing_y_ov = fwd_land_y
                if is_side_view:
                    jump_lift = min(15.0, max(0.0, abs(ball_ty - delta_anchor_y - (gk_base_y + landing_y_ov)) * 0.25)) if (is_corner_shot or gk_is_diving_high) else 0.0
                    gk_route_y_ov = round(landing_y_ov - jump_lift, 2)
                else:
                    gk_route_y_ov = 0.0
            elif is_penalty:
                # Penalty Goal: Landung weiter mittig ausführen, um Sprunglänge anzupassen
                penalty_dive_ratio = float(_GK_PHYSICS.get("jump", {}).get("penalty_dive_ratio", 0.50))
                raw_landing_dist_x = _anchor_route_x_abs - effective_gk_base_x
                lat_dive_x = round(raw_landing_dist_x * penalty_dive_ratio, 2)
                gk_route_x_ov = lat_dive_x
                if is_side_view:
                    fwd_pitch_x = 25.0 if not is_away else -25.0
                    fwd_pitch_y = 8.0
                    landing_x_ov = round(lat_dive_x + fwd_pitch_x, 2)
                    landing_y_ov = round(lat_dive_x * _goalline_slope_dy_dx + fwd_pitch_y, 2)
                    jump_lift = min(15.0, max(0.0, abs(ball_ty - delta_anchor_y - (gk_base_y + landing_y_ov)) * 0.25)) if (is_corner_shot or gk_is_diving_high) else 0.0
                    gk_route_y_ov = round(landing_y_ov - jump_lift, 2)
                else:
                    landing_x_ov = lat_dive_x
                    landing_y_ov = fwd_land_y
                    gk_route_y_ov = 0.0
            else:
                # Goal Dive in die weite Ecke (Freekick, Open Play):
                # Natürliche Streckung in Richtung der Ecke mit SSOT goal_dive_ratio
                goal_dive_ratio = float(shot_context.get("gk_goal_dive_ratio", _GK_PHYSICS.get("jump", {}).get("goal_dive_ratio", 0.50)))
                raw_landing_dist_x = _anchor_route_x_abs - effective_gk_base_x
                lat_dive_x = round(raw_landing_dist_x * goal_dive_ratio, 2)
                gk_route_x_ov = lat_dive_x
                if is_side_view:
                    fwd_pitch_x = 65.0 if not is_away else -65.0
                    fwd_pitch_y = 10.0
                    landing_x_ov = round(lat_dive_x + fwd_pitch_x, 2)
                    landing_y_ov = round(lat_dive_x * _goalline_slope_dy_dx + fwd_pitch_y, 2)
                    jump_lift = min(15.0, max(0.0, abs(ball_ty - delta_anchor_y - (gk_base_y + landing_y_ov)) * 0.25)) if (is_corner_shot or gk_is_diving_high) else 0.0
                    gk_route_y_ov = round(landing_y_ov - jump_lift, 2)
                else:
                    landing_x_ov = lat_dive_x
                    landing_y_ov = fwd_land_y
                    gk_route_y_ov = 0.0
            print(f"[GK_GOAL_JUMP] Goal dive to landing anchor: ({landing_x_ov:+.1f}, {landing_y_ov:+.1f}) (reach={hand_reach_screen:.1f}px)", flush=True)

    # 5. Check for Step-and-Dive (Sidestep vor weitem Sprung)
    raw_landing_dist_x = _anchor_route_x_abs - effective_gk_base_x
    target_travel_x = landing_x_ov if (is_goal_scored or gk_jumped_wrong_way) else (ball_tx - effective_gk_base_x)

    use_step_dive = False
    step_action_name = "gk_sidestep_r"
    step_x_val = 0.0
    step_y_val = 0.0

    lateral_dist_needed = abs(target_travel_x) / _span_x_scale if is_side_view else abs(target_travel_x)
    time_budget = t_kick + flight_dur
    # GK braucht ausreichend Vorlauf- und Flugzeit für den Sidestep + Absprung
    has_enough_time = time_budget >= (_step_dur + (gk_contact_f / 30.0) - 0.20)

    if gk_fake_side_step and is_goal_scored and is_short_jump and has_enough_time:
        use_step_dive = True
        step_amount = round(min(8.0, _step_px_nominal * _span_x_scale), 2) if is_side_view else _step_px_nominal
        if gk_speculate_side in ("left", "right"):
            step_action_name = f"gk_sidestep_{'l' if gk_speculate_side == 'left' else 'r'}"
            step_x_val = step_amount if gk_speculate_side == "left" else -step_amount
        elif _screen_sign > 0:
            step_x_val = -step_amount
            step_action_name = "gk_sidestep_r"
        else:
            step_x_val = step_amount
            step_action_name = "gk_sidestep_l"
        step_y_val = round(step_x_val * _goalline_slope_dy_dx, 2) if is_side_view else 0.0
        print(f"[GK_BLOCK_SHORT_WRONG_STEP] Short jump goal -> wrong sidestep (wrong foot): step={step_action_name} ({step_x_val:+.1f}px, {step_y_val:+.1f}px), target_travel_x={target_travel_x:+.1f}px", flush=True)
    elif not is_penalty:
        if is_grab_down and gk_behavior == "catch" and not is_goal_scored:
            use_step_dive = True
            step_x_val = target_travel_x
            step_action_name = "gk_sidestep_l" if "_l" in gk_jump_action else "gk_sidestep_r"
            step_y_val = round(step_x_val * _goalline_slope_dy_dx, 2) if is_side_view else 0.0
            print(f"[GK_GRAB_DOWN_STEP] Target catch_x={target_travel_x:+.1f}px -> step={step_action_name} ({step_x_val:+.1f}px, {step_y_val:+.1f}px)", flush=True)
        elif is_goal_scored and not is_short_jump and has_enough_time and lateral_dist_needed >= _trigger_thresh:
            # Bei regulaerer weiten jump action (Tor in die lange Ecke):
            # Sidestep in dieselbe Richtung wie der Hechtsprung (in die Jump-Ecke):
            use_step_dive = True
            nominal_step = _step_px_nominal if lateral_dist_needed >= (_step_px_nominal + 20.0) else round(lateral_dist_needed * 0.5, 1)
            step_amount = round(min(10.0, nominal_step * _span_x_scale), 2) if is_side_view else nominal_step
            if target_travel_x > 0:
                step_x_val = step_amount
                step_action_name = "gk_sidestep_l"
            else:
                step_x_val = -step_amount
                step_action_name = "gk_sidestep_r"
            step_y_val = round(step_x_val * _goalline_slope_dy_dx, 2) if is_side_view else 0.0
            print(f"[GK_GOAL_STEP] Wide jump goal -> sidestep towards jump corner: step={step_action_name} ({step_x_val:+.1f}px, {step_y_val:+.1f}px), target_travel_x={target_travel_x:+.1f}px", flush=True)
        elif is_in_gk_corner and not is_goal_scored and (gk_behavior in ("catch", "block", "save") or getattr(playbook, "outcome", "") in ("gk_catch", "gk_block")):
            # Catch / Block in GK-Ecke oder Tormitte (Short-Jump):
            # Wenn der horizontale Abstand zum Ball-Impact größer als die Reichweite von gk_jump_short_* (~55px) ist,
            # führt der Keeper zuerst einen sauberen gk_sidestep_l / gk_sidestep_r Richtung Ball aus,
            # um die verbleibende X-Route des Short-Jumps auf realistische Reichweite zu reduzieren.
            short_step_thresh = min(_trigger_thresh, 55.0) if is_short_jump else _trigger_thresh
            if has_enough_time and lateral_dist_needed >= short_step_thresh:
                use_step_dive = True
                if is_short_jump and not is_side_view:
                    # So viel Weg wie nötig per Sidestep abbauen, damit der Short-Jump nicht quer durchs Tor gleitet
                    nominal_step = round(min(max(_step_px_nominal, lateral_dist_needed * 0.62), max(28.0, lateral_dist_needed - 24.0)), 1)
                else:
                    nominal_step = _step_px_nominal if lateral_dist_needed >= (_step_px_nominal + 20.0) else round(lateral_dist_needed * 0.5, 1)
                step_amount = round(min(10.0, nominal_step * _span_x_scale), 2) if is_side_view else nominal_step
                if target_travel_x > 0:
                    step_x_val = step_amount
                    step_action_name = "gk_sidestep_l"
                else:
                    step_x_val = -step_amount
                    step_action_name = "gk_sidestep_r"
                step_y_val = round(step_x_val * _goalline_slope_dy_dx, 2) if is_side_view else 0.0
                print(f"[GK_CORNER_SAVE_STEP] Corner catch/block -> additional step: step={step_action_name} ({step_x_val:+.1f}px, {step_y_val:+.1f}px), remaining jump={target_travel_x - step_x_val:+.1f}px", flush=True)
        elif not is_in_gk_corner and has_enough_time and lateral_dist_needed >= _trigger_thresh and not bool(shot_context.get("is_deflection_reaction", False)):
            use_step_dive = True
            nominal_step = _step_px_nominal if lateral_dist_needed >= (_step_px_nominal + 20.0) else round(lateral_dist_needed * 0.5, 1)
            step_amount = round(min(10.0, nominal_step * _span_x_scale), 2) if is_side_view else nominal_step
            # Sidestep in dieselbe Screen-Richtung wie der Sprung:
            if target_travel_x > 0:
                step_x_val = step_amount
                step_action_name = "gk_sidestep_l"
            else:
                step_x_val = -step_amount
                step_action_name = "gk_sidestep_r"
            step_y_val = round(step_x_val * _goalline_slope_dy_dx, 2) if is_side_view else 0.0

            print(f"[GK_STEP_DIVE] Triggered: target_x={target_travel_x:+.1f}px -> step={step_action_name} ({step_x_val:+.1f}px, {step_y_val:+.1f}px), remaining jump={target_travel_x - step_x_val:+.1f}px", flush=True)

    # 6. Reaction Delay & GK Jump Route Duration berechnen
    is_deflection_reaction = bool(shot_context.get("is_deflection_reaction", False))
    if is_deflection_reaction and not use_step_dive:
        # Abgefälschter Schuss: Torwart steht bei t_kick noch klar auf beiden Beinen und
        # springt erst nach dem Schuss (Push-Off Frame gk_jump_f bei t_kick + 0.08..0.15s)
        # in die ursprüngliche Schussecke ab (gekürzter Einstieg wie bei claim_cross).
        gk_start_f = max(gk_start_f, max(1, gk_jump_f - 3))
        contact_elapsed_f = max(1, gk_contact_f - gk_start_f)
        t_target = (contact_elapsed_f / 30.0)
        pushoff_offset_sec = max(0, gk_jump_f - gk_start_f) / 30.0
        min_pushoff_after = float(shot_context.get("min_pushoff_after_kick_sec", 0.12))
        react_delay = round(max(0.02, min_pushoff_after - pushoff_offset_sec), 3)
    else:
        contact_elapsed_f = max(1, gk_contact_f - gk_start_f)
        t_target = (contact_elapsed_f / 30.0) + (_step_dur if use_step_dive else 0.0)

        if is_goal_scored:
            # TOR (is_goal = True):
            # Der GK soll NACH dem Ball in der Torecke ankommen, wenn der Ball bereits im Netz zappelt.
            # Ball trifft bei t_goal = t_kick + flight_dur ein.
            # GK contact-frame (Apex des Sprungs) ist bei t_gk_start + t_target = t_kick + react_delay + t_target.
            # GK kommt also bei (t_goal + post_goal_delay) in der Ecke an ->
            # react_delay = flight_dur - t_target + post_goal_delay.
            post_goal_delay = float(shot_context.get("gk_goal_delay", _GK_PHYSICS.get("jump", {}).get("goal_post_arrival_sec", 0.35)))
            raw_delay = flight_dur - t_target + post_goal_delay
            if is_penalty:
                # Im Penalty antizipiert der Keeper den Schuss während des Anlaufs / Beinschwungs:
                # t_gk_start startet ca. 0.10s nach Beginn des Schützen-Anlaufs (t_kick - penalty_jump_lead_sec),
                # sodass der Absprung (Frame 23) unmittelbar nach dem Schusskontakt erfolgt
                # und der Keeper während des gesamten Ballflugs in der Luft ist!
                penalty_jump_lead = float(_GK_PHYSICS.get("jump", {}).get("penalty_jump_lead_sec", 0.63))
                react_delay = round(-penalty_jump_lead, 3)
            else:
                min_delay = -float(_step_dur) - 0.08 if use_step_dive else -0.08
                max_delay = max(0.05, flight_dur - 0.15)
                react_delay = round(max(min_delay, min(max_delay, raw_delay)), 3)
        else:
            # PARADE / CATCH / BLOCK / MISS (is_goal = False): Exakte Antizipation (flight_dur - t_target),
            # sodass GK contact exakt im selben Frame wie t_goal eintrifft!
            # C-11 Guard: Bei free_kick (saved/rebound/miss) oder negativem (t_save - contact_sec)
            # darf der Keeper nicht bei t < 0 oder vor t_kick abspringen -> Anlauf-Crouch dynamisch trimmen.
            _is_free_kick_shot = bool(
                str(getattr(playbook, "playbook_type", "") or "").lower() == "freekick"
                or shot_context.get("is_free_kick")
                or shot_context.get("is_free_kick_over_wall")
                or str(shot_context.get("deadball_type", "") or "").lower() == "free_kick"
            )
            raw_delay = flight_dur - t_target
            min_allowed_delay = 0.02 if (_is_free_kick_shot and not is_penalty) else -float(t_kick)
            if (not is_penalty) and (raw_delay < min_allowed_delay):
                # Trim idle crouch lead-in frames up to push-off frame so contact still aligns with t_save
                max_trim_f = max(gk_start_f, min(gk_jump_f, gk_contact_f - 6))
                need_trim_sec = min_allowed_delay - raw_delay
                new_start_f = min(max_trim_f, gk_start_f + int(math.ceil(need_trim_sec * 30.0)))
                gk_start_f = new_start_f
                contact_elapsed_f = max(1, gk_contact_f - gk_start_f)
                t_target = (contact_elapsed_f / 30.0) + (_step_dur if use_step_dive else 0.0)
                raw_delay = flight_dur - t_target
                if raw_delay < min_allowed_delay and use_step_dive:
                    # Drop pre-dive sidestep if it would force a jump before t_kick / t < 0
                    print(f"[GK_STEP_DIVE] Cancelled by C-11 guard: raw_delay={raw_delay:.3f} < min_allowed_delay={min_allowed_delay:.3f}", flush=True)
                    use_step_dive = False
                    step_action_name = "gk_sidestep_l"
                    step_x_val = 0.0
                    step_y_val = 0.0
                    t_target = contact_elapsed_f / 30.0
                    raw_delay = flight_dur - t_target
                react_delay = round(max(0.0 if _is_free_kick_shot else -float(t_kick), raw_delay), 3)
            else:
                react_delay = round(raw_delay, 3)

    # 7. Build Physics (Delegated entirely to build_gk_dive_actions and JSON templates)
    t_goal = t_kick + flight_dur
    
    if gk_jump_action == "gk_idle" or gk_dive == "idle":
        if use_preshot_step and total_duration >= (_step_dur + 0.5):
            t_pre_step = _step_dur
            t_after_idle = round(max(0.1, total_duration - 0.3 - t_pre_step), 2)
            gk_actions = [
                {"action_id": "gk_idle", "duration_sec": 0.3, "loop_allowed": True, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.3, "x": 0.0, "y": 0.0}]},
                {"action_id": preshot_step_action, "duration_sec": t_pre_step, "loop_allowed": False, "start_frame": 1, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_pre_step, "x": round(preshot_dx, 2), "y": round(preshot_dy, 2)}]},
                {"action_id": "gk_idle", "duration_sec": t_after_idle, "loop_allowed": True, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_after_idle, "x": 0.0, "y": 0.0}]}
            ]
        else:
            gk_actions = [{"action_id": "gk_idle", "duration_sec": total_duration, "loop_allowed": True, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": total_duration, "x": 0.0, "y": 0.0}]}]
        flight_dur_actual = flight_dur
    elif gk_jump_action == "gk_catch_middle" or (gk_dive == "middle" and gk_behavior == "catch" and not is_goal_scored):
        t_catch = t_kick + flight_dur
        _catch_dur = round(max(0.1, total_duration - t_catch), 2)
        gk_actions = [
            {"action_id": "gk_idle", "duration_sec": round(t_catch, 2), "loop_allowed": True, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(t_catch, 2), "x": 0.0, "y": 0.0}]},
            {"action_id": "gk_catch_middle", "duration_sec": _catch_dur, "loop_allowed": False, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": _catch_dur, "x": 0.0, "y": 0.0}]}
        ]
        flight_dur_actual = flight_dur
    else:
        gk_physics_routes = build_gk_dive_actions(
            is_goal=is_goal_scored,
            gk_jump_action=gk_jump_action,
            is_front=is_front,
            reaction_delay_sec=react_delay,
            t_kick=t_kick,
            total_duration=total_duration,
            gk_jump_dur=gk_jump_dur,
            fps=30.0,
            bg_ctx=bg_ctx,
            use_short_jump=use_short_jump_dynamic,
            is_corner=gk_is_diving_high,
            is_high=gk_is_diving_high,
            is_away_goal=is_away,
            gk_route_x_override=gk_route_x_ov,
            gk_route_y_override=gk_route_y_ov,
            landing_x_override=landing_x_ov,
            landing_y_override=landing_y_ov,
            gk_behavior=gk_behavior,
            gk_jump_f=gk_jump_f,
            gk_mid_f=gk_mid_f,
            gk_land_f=gk_land_f,
            gk_contact_f=gk_contact_f,
            gk_contact_y_offset=0.0,
            use_step_dive=use_step_dive,
            step_action=step_action_name,
            step_dur=_step_dur,
            step_x=step_x_val,
            step_y=step_y_val,
            gk_start_f=gk_start_f
        )
        gk_actions = gk_physics_routes.get("gk_actions", [])
        is_catch = (gk_behavior == "catch" and not is_goal_scored)
        t_gk_start_val = gk_physics_routes.get("t_gk_start", max(0.0, t_kick + react_delay))
        t_contact_from_start = (_step_dur if use_step_dive else 0.0) + (contact_elapsed_f / 30.0)
        t_handover = round(t_gk_start_val + t_contact_from_start, 3)
        if is_catch:
            t_goal = t_handover
            flight_dur_actual = round(t_goal - t_kick, 3)
        else:
            flight_dur_actual = float(shot_context.get("flight_duration", 0.7))
            t_goal = t_kick + flight_dur_actual

        # Pre-Shot Sidestep in die GK-Aktionskette einweben:
        if use_preshot_step and t_gk_start_val >= (_step_dur + 0.15):
            t_pre_start = max(0.05, round(min(0.4, t_gk_start_val - _step_dur - 0.15), 3))
            t_pre_idle1 = t_pre_start
            t_pre_step = _step_dur
            t_pre_idle2 = round(t_gk_start_val - (t_pre_idle1 + t_pre_step), 3)

            preshot_actions = [
                {
                    "action_id": "gk_idle",
                    "duration_sec": t_pre_idle1,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_pre_idle1, "x": 0.0, "y": 0.0}]
                },
                {
                    "action_id": preshot_step_action,
                    "duration_sec": t_pre_step,
                    "loop_allowed": False,
                    "start_frame": 1,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_pre_step, "x": round(preshot_dx, 2), "y": round(preshot_dy, 2)}]
                }
            ]
            if t_pre_idle2 > 0.001:
                preshot_actions.append({
                    "action_id": "gk_idle",
                    "duration_sec": t_pre_idle2,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": t_pre_idle2, "x": 0.0, "y": 0.0}]
                })

            if gk_actions and gk_actions[0].get("action_id") == "gk_idle":
                gk_actions = preshot_actions + gk_actions[1:]
            else:
                gk_actions = preshot_actions + gk_actions

    t_drop = t_goal + 0.3

    gk_id, gk_club, gk_kit_id, gk_cfg = _resolve_gk_club_and_kit(playbook, bg_ctx=bg_ctx)

    for act in gk_actions:
        if not act.get("view"):
            act["view"] = gk_view

    from pipeline.core.action_hubs import insert_hub_bridges_into_actions
    gk_actions = insert_hub_bridges_into_actions(
        gk_actions,
        is_goalkeeper=True,
        default_view=gk_view,
    )

    gk_entity = {
        "entity_id": "player_gk",
        "entity_type": "player",
        "player_id": gk_id,
        "club_id": gk_club,
        "kit_id": gk_kit_id,
        "view": gk_view,
        "spawn_anchor": None,
        "spawn_offset": {"x": gk_base_x, "y": gk_base_y},
        "scale_mul": get_player_scale(gk_base_y, bg_ctx, player_cfg=gk_cfg),
        "z_index": 3100.0 if is_side_view else Z_GK,
        "use_projection_scale": True,
        "actions": gk_actions
    }
    
    ball_impact = {
        "t_goal": t_goal,
        "t_drop": t_drop,
        "ball_tx": ball_tx,
        "ball_ty": ball_ty
    }
    return gk_entity, ball_impact


def sanitize_gk_entity_timeline(
    gk_entity: Dict[str, Any],
    total_duration: float,
    recovery_mode: str = "stay_down",
    t_parry: float | None = None,
    t_next_shot: float | None = None,
) -> Dict[str, Any]:
    """
    Paket J2 Guard (keine Doppel-Layer, keine Zeit-Überlappungen, kein Rück-Teleport):
    Normalisiert alle sequentiellen Actions des echten `player_gk` nach einer Parade
    auf exakt `total_duration`, ohne den Keeper je zurück in die Tormitte zu teleportieren.
    """
    if not gk_entity or not isinstance(gk_entity, dict):
        return gk_entity
    actions = gk_entity.get("actions") or []
    if not actions:
        return gk_entity

    cleaned = []
    t_cursor = 0.0
    for act in actions:
        dur = max(0.0, float(act.get("duration_sec", 0.0)))
        if dur <= 1e-4:
            continue
        act_copy = dict(act)
        act_copy["duration_sec"] = round(dur, 3)
        # Entferne ggf. explizite t_start/t_end-Stempel, die mit sequentieller Summe kollidieren könnten
        act_copy.pop("t_start", None)
        act_copy.pop("t_end", None)
        cleaned.append(act_copy)
        t_cursor = round(t_cursor + dur, 3)

    target_dur = round(max(0.5, float(total_duration)), 3)
    if cleaned and t_cursor < target_dur - 0.02:
        rem = round(target_dur - t_cursor, 3)
        last = cleaned[-1]
        last_aid = str(last.get("action_id", "")).lower()
        last_view = last.get("view") or gk_entity.get("view") or "CAM_front"
        can_scramble = (
            str(recovery_mode or "stay_down").lower() == "scramble"
            and t_parry is not None
            and t_next_shot is not None
            and (float(t_next_shot) - float(t_parry)) > 1.6
        )
        if (can_scramble and "roll_to_sit" in last_aid) or last_aid.startswith("gk_save_rebound_"):
            cleaned.append({
                "action_id": "gk_idle",
                "view": last_view,
                "duration_sec": rem,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem, "x": 0.0, "y": 0.0}],
            })
        else:
            # Stay-Down: Keeper bleibt exakt an seiner Landeposition liegen (dx=0, dy=0 -> kein Teleport!)
            last_routes = last.get("routes") or []
            if len(last_routes) >= 2 and abs(float(last_routes[-1].get("x", 0.0))) < 1e-3 and abs(float(last_routes[-1].get("y", 0.0))) < 1e-3:
                new_d = round(float(last["duration_sec"]) + rem, 3)
                last["duration_sec"] = new_d
                last["routes"][-1]["t"] = new_d
            else:
                # Keeper Freeze Rule (C-09): Immer exakt im dynamisch geladenen frame_end der
                # letzten Catch-/Dive-/Folgeaktion einfrieren (0.0 px Drift), nie auf stehendes Frame 1!
                hold_aid = str(last.get("action_id") or "roll_to_sit_right")
                if hold_aid.lower() in ("gk_idle", "gk_idle_ball"):
                    cleaned.append({
                        "action_id": hold_aid,
                        "view": last_view,
                        "duration_sec": rem,
                        "loop_allowed": True,
                        "start_frame": int(last.get("start_frame") or 1),
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem, "x": 0.0, "y": 0.0}],
                    })
                else:
                    hold_frame = last.get("freeze_frame") or last.get("end_frame")
                    if hold_frame is None:
                        try:
                            from pathlib import Path
                            import json as _json
                            from pipeline.core.common import resolve_action_path
                            _act_dir = Path(__file__).resolve().parents[3] / "config" / "actions"
                            _ap = resolve_action_path(_act_dir, hold_aid)
                            if _ap and _ap.exists():
                                _acfg = _json.loads(_ap.read_text(encoding="utf-8-sig"))
                                hold_frame = int(_acfg.get("timing", {}).get("frame_end", 0) or 0) or None
                        except Exception:
                            hold_frame = None
                    if hold_frame is None:
                        hold_frame = 85 if "roll_to_sit" in hold_aid.lower() else (98 if "gk_jump" in hold_aid.lower() else int(last.get("start_frame") or 1))
                    hold_frame = max(1, int(hold_frame))
                    cleaned.append({
                        "action_id": hold_aid,
                        "view": last_view,
                        "duration_sec": rem,
                        "loop_allowed": False,
                        "freeze": True,
                        "start_frame": hold_frame,
                        "freeze_frame": hold_frame,
                        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": rem, "x": 0.0, "y": 0.0}],
                    })
    elif cleaned and t_cursor > target_dur + 0.05:
        overflow = round(t_cursor - target_dur, 3)
        last = cleaned[-1]
        if float(last["duration_sec"]) > overflow + 0.20:
            new_d = round(float(last["duration_sec"]) - overflow, 3)
            last["duration_sec"] = new_d
            routes = last.get("routes") or []
            if len(routes) >= 2:
                routes[-1]["t"] = new_d

    gk_entity["actions"] = cleaned
    return gk_entity


def append_gk_second_save_action(
    gk_entity: Dict[str, Any],
    *,
    t_kick_2: float,
    t_goal_2: float,
    ball_tx_2: float,
    ball_ty_2: float,
    is_goal_2: bool,
    gk_behavior_2: str,
    is_front: bool,
    is_away: bool,
    total_duration: float,
    bg_ctx: Dict[str, Any] | None = None,
    target_side_2: str = "",
    beat_mode: str = "auto",
) -> Dict[str, Any]:
    """
    Hängt nach einer `gk_save_rebound_l/_r`-Erstparade (`HUB_GK -> HUB_GK`) eine echte
    2. Torwart-Aktion für den Nachschuss an:
      - `is_goal_2=False`: echte 2. Parade (Doppelparade).
      - `is_goal_2=True`: natürliches 3-Stufen-Zeitbudget ab `F78` (`HUB_GK`-Standup):
          * `dt_after_f78 < 0.35s` (oder `beat_mode="rooted"`): sauber aufstehen & stehenbleiben (kein Hard-Cut / kein erzwungener Dive).
          * `0.35s <= dt_after_f78 < 0.95s`: `F78` -> `gk_run_line_{l,r}` Richtung Tor-Mitte (kein erzwungener Eck-Dive).
          * `dt_after_f78 >= 0.95s`: `F78` -> optional `gk_run_line_{l,r}` -> verzögerter `late_short`-Beat-Dive (`goal_dive_ratio=0.50`, F23–F25 bei `t_goal_2`).
    Für alle Keeper ohne `gk_save_rebound_*` (bisherige `roll_to_sit_*`-Kette) bleibt
    `gk_entity` vollständig unverändert.
    """
    if not isinstance(gk_entity, dict):
        return gk_entity
    actions = gk_entity.get("actions") or []
    reb_idx = None
    t_reb_start = 0.0
    t_acc = 0.0
    for i, a in enumerate(actions):
        aid = str(a.get("action_id") or "")
        if aid.startswith("gk_save_rebound_"):
            reb_idx = i
            t_reb_start = t_acc
            break
        t_acc += float(a.get("duration_sec", 0.0))
    if reb_idx is None:
        return gk_entity

    fps = 30.0
    reb_act = dict(actions[reb_idx])
    sf_reb = max(1, int(reb_act.get("start_frame") or 1))
    dur_reb = float(reb_act.get("duration_sec", round((80 - sf_reb) / fps, 3)))
    t_reb_end = round(t_reb_start + dur_reb, 3)

    # Kumulierte GK-Position nach der 1. Parade (0 px Teleport!)
    sp = gk_entity.get("spawn_offset") or {}
    gk_cur_x = float(sp.get("x", 1280.0))
    gk_cur_y = float(sp.get("y", 720.0))
    for a in actions[: reb_idx + 1]:
        rts = a.get("routes") or []
        if len(rts) >= 2:
            gk_cur_x += float(rts[-1].get("x", 0.0)) - float(rts[0].get("x", 0.0))
            gk_cur_y += float(rts[-1].get("y", 0.0)) - float(rts[0].get("y", 0.0))

    gk_view = str(reb_act.get("view") or gk_entity.get("view") or ("CAM_front" if is_front else ("CAM_side_left" if is_away else "CAM_side_right")))
    is_side_view = not is_front
    gk_club = str(gk_entity.get("club_id") or "")
    gk_kit = str(gk_entity.get("kit_id") or "gk_home")
    gk_id = str(gk_entity.get("player_id") or "")

    # 3D-Kamera-SSOT auflösen (geteilt für alle Zweige)
    from pipeline.core.camera_3d import goal_y_m_to_norm, project_goal, unproject_to_plane

    fwd_m_2 = 1.05
    _raw_vid = str((bg_ctx or {}).get("view_id") or "").strip().lower()
    if is_side_view:
        _cam3d_view = "side_view_away" if is_away else "side_view_home"
        _cam3d_end = "away" if is_away else "home"
    else:
        if _raw_vid == "goal_review":
            _cam3d_view = "goal_review"
        elif _raw_vid == "front_view":
            _cam3d_view = "front_view"
        else:
            _hw_probe = _get_drawn_goal_half_width_px(bg_ctx or {}, is_side_view=False, is_away_goal=is_away)
            _cam3d_view = "goal_review" if _hw_probe > 260.0 else "front_view"
        _cam3d_end = "home"

    _canvas = (bg_ctx or {}).get("canvas") if isinstance(bg_ctx, dict) else None
    _res_3d = (
        (int(_canvas["w"]), int(_canvas["h"]))
        if isinstance(_canvas, dict) and "w" in _canvas and "h" in _canvas
        else None
    )

    # 2. Sprungrichtung: View-invariant über target_side_2 (wie resolve_gk_action), Fallback auf ball_tx_2 vs gk_cur_x
    _ts2 = str(target_side_2 or "").strip().lower()
    if "left" in _ts2:
        side_2 = "_r"
    elif "right" in _ts2:
        side_2 = "_l"
    else:
        side_2 = "_l" if float(ball_tx_2) >= gk_cur_x else "_r"

    def _trim_reb_to_frame(end_f: int) -> Tuple[Dict[str, Any], float]:
        eff_ef = max(sf_reb + 1, min(80, int(end_f)))
        c_dur = round(max(0.50, (eff_ef - sf_reb) / fps), 3)
        out_r = dict(reb_act)
        out_r["duration_sec"] = c_dur
        out_r["end_frame"] = eff_ef
        old_rts = out_r.get("routes") or [{"t": 0.0, "x": 0.0, "y": 0.0}]
        tr_rts = [dict(r) for r in old_rts if float(r.get("t", 0.0)) < c_dur - 1e-4]
        end_x = float(old_rts[-1].get("x", 0.0))
        end_y = float(old_rts[-1].get("y", 0.0))
        tr_rts.append({"t": c_dur, "x": end_x, "y": end_y})
        out_r["routes"] = tr_rts
        return out_r, c_dur

    # ── BRANCH A: `is_goal_2 == True` (3-Stufen-Recovery ab F78 + beat_mode Handschuh-Freigang) ──
    if is_goal_2:
        standup_f = 78
        t_reb_f78 = round(t_reb_start + max(0.0, (standup_f - sf_reb) / fps), 3)
        dt_after_f78 = round(float(t_goal_2) - t_reb_f78, 3)
        eff_beat = str(beat_mode or "auto").strip().lower()
        new_actions = [dict(a) for a in actions[:reb_idx]]

        # Tor-Mitte auf identischer Tiefe fwd_m_2 = 1.05 m vor der Torlinie
        cx_goal, cy_goal, _ = project_goal(_cam3d_view, _cam3d_end, 0.0, 0.0, fwd_m=fwd_m_2, res=_res_3d)
        try:
            _, cur_ym_3d = unproject_to_plane(_cam3d_view, gk_cur_x, gk_cur_y, res=_res_3d)
            vis_half_w_m = 0.5774 / 0.104765
            cur_dist_center_m = min(3.5, abs(float(cur_ym_3d)) / vis_half_w_m * 3.66)
        except Exception:
            cur_dist_center_m = 1.55

        # Laufrichtung aus Save-1-Seite zur Tor-Mitte (gk_save_rebound_r -> gk_run_line_l; _l -> _r)
        reb_aid_str = str(reb_act.get("action_id") or "")
        side_run = "_l" if reb_aid_str.endswith("_r") else "_r"

        if dt_after_f78 < 0.35 or eff_beat == "rooted":
            # Stufe 1: Zu wenig Zeit nach F78 -> sauber aufstehen (bis F78/F80) & stehenbleiben (kein Hard-Cut, kein Dive!)
            full_reb, full_dur = _trim_reb_to_frame(80)
            new_actions.append(full_reb)
            t_cursor = round(t_reb_start + full_dur, 3)
            idle_tail = round(max(0.10, float(total_duration) - t_cursor), 3)
            new_actions.append({
                "action_id": "gk_idle",
                "view": gk_view,
                "duration_sec": idle_tail,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": idle_tail, "x": 0.0, "y": 0.0}],
            })
            t_cursor = round(t_cursor + idle_tail, 3)
            mode_tag = "stay_on_feet"
            dx2_log, dy2_log = 0.0, 0.0
            act2_log = "gk_idle"
            sf2_log = 1
        elif dt_after_f78 < 0.95 and eff_beat != "wrong_way":
            # Stufe 2: 0.35s <= dt_after_f78 < 0.95s -> sauber bis F78 ausspielen, dann gk_run_line_{l,r}
            # Richtung Tor-Mitte (kein erzwungener Eck-Dive, kein Überschießen über die Mitte!)
            f78_reb, f78_dur = _trim_reb_to_frame(standup_f)
            new_actions.append(f78_reb)
            t_cursor = round(t_reb_start + f78_dur, 3)

            line_act, line_speed_mps = resolve_gk_line_move_action(
                dist_m=max(1.25, cur_dist_center_m),
                side_suffix=side_run,
                club_id=gk_club,
                kit_id=gk_kit,
                gk_id=gk_id,
                bg_ctx=bg_ctx,
                min_run_dist_m=0.5,
            )
            eff_run_mps = min(2.80, max(1.23, float(line_speed_mps)))
            run_dur = round(min(max(0.35, dt_after_f78), 0.90), 3)
            move_frac = min(1.0, (eff_run_mps * run_dur) / max(0.5, cur_dist_center_m))
            run_dx = round((cx_goal - gk_cur_x) * move_frac, 2)
            run_dy = round((cy_goal - gk_cur_y) * move_frac, 2)

            new_actions.append({
                "action_id": line_act,
                "view": gk_view,
                "duration_sec": run_dur,
                "loop_allowed": True,
                "start_frame": 1,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": run_dur, "x": run_dx, "y": run_dy},
                ],
            })
            t_cursor = round(t_cursor + run_dur, 3)

            idle_tail = round(max(0.10, float(total_duration) - t_cursor), 3)
            new_actions.append({
                "action_id": "gk_idle",
                "view": gk_view,
                "duration_sec": idle_tail,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": idle_tail, "x": 0.0, "y": 0.0}],
            })
            t_cursor = round(t_cursor + idle_tail, 3)
            mode_tag = "run_line_beaten"
            dx2_log, dy2_log = run_dx, run_dy
            act2_log = line_act
            sf2_log = 1
        else:
            # Stufe 3: dt_after_f78 >= 0.95s (oder wrong_way) -> F78 -> optional gk_run_line ->
            # beat_mode="late_short" (goal_dive_ratio=0.50 ab aktueller Position, +0.25s verzögert -> F23-F25 bei t_goal_2)
            f78_reb, f78_dur = _trim_reb_to_frame(standup_f)
            new_actions.append(f78_reb)
            t_cursor = round(t_reb_start + f78_dur, 3)

            contact_f2 = 34
            # +0.25s Verspätung -> bei t_goal_2 ist gk_jump erst bei ~F25 (kein Handschuh-Treffer!)
            beat_delay_frames = 8
            lead_2_beat = round(max(0.35, (contact_f2 - 1 - beat_delay_frames) / fps), 3)
            t_dive2_start = round(max(t_cursor, float(t_goal_2) - lead_2_beat), 3)

            gap_before_dive = round(t_dive2_start - t_cursor, 3)
            if gap_before_dive >= 0.35 and cur_dist_center_m > 0.8:
                line_act, line_speed_mps = resolve_gk_line_move_action(
                    dist_m=max(1.25, cur_dist_center_m),
                    side_suffix=side_run,
                    club_id=gk_club,
                    kit_id=gk_kit,
                    gk_id=gk_id,
                    bg_ctx=bg_ctx,
                    min_run_dist_m=0.5,
                )
                eff_run_mps = min(2.80, max(1.23, float(line_speed_mps)))
                move_frac = min(0.85, (eff_run_mps * gap_before_dive) / max(0.5, cur_dist_center_m))
                run_dx = round((cx_goal - gk_cur_x) * move_frac, 2)
                run_dy = round((cy_goal - gk_cur_y) * move_frac, 2)
                new_actions.append({
                    "action_id": line_act,
                    "view": gk_view,
                    "duration_sec": gap_before_dive,
                    "loop_allowed": True,
                    "start_frame": 1,
                    "routes": [
                        {"t": 0.0, "x": 0.0, "y": 0.0},
                        {"t": gap_before_dive, "x": run_dx, "y": run_dy},
                    ],
                })
                gk_cur_x = round(gk_cur_x + run_dx, 2)
                gk_cur_y = round(gk_cur_y + run_dy, 2)
                t_cursor = round(t_cursor + gap_before_dive, 3)
            elif gap_before_dive > 0.01:
                new_actions.append({
                    "action_id": "gk_idle",
                    "view": gk_view,
                    "duration_sec": gap_before_dive,
                    "loop_allowed": True,
                    "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": gap_before_dive, "x": 0.0, "y": 0.0}],
                })
                t_cursor = round(t_cursor + gap_before_dive, 3)

            dive_side = ("_r" if side_2 == "_l" else "_l") if eff_beat == "wrong_way" else side_2
            act2_id = f"gk_jump{dive_side}"
            target_ly_m_2 = 1.65
            sign_attacker_left = 1.0 if dive_side == "_r" else -1.0
            gy_norm_2 = (-sign_attacker_left if (is_side_view and is_away) else sign_attacker_left) * goal_y_m_to_norm(target_ly_m_2)
            _target_x_2, _target_y_2, _ = project_goal(_cam3d_view, _cam3d_end, gy_norm_2, 0.0, fwd_m=fwd_m_2, res=_res_3d)
            beat_ratio = float(_GK_PHYSICS.get("jump", {}).get("goal_dive_ratio", 0.50))
            dx2 = round((_target_x_2 - gk_cur_x) * beat_ratio, 2)
            dy2 = round((_target_y_2 - gk_cur_y) * beat_ratio, 2)

            dur2 = round((contact_f2 - 1) / fps, 3)
            new_actions.append({
                "action_id": act2_id,
                "view": gk_view,
                "duration_sec": dur2,
                "loop_allowed": False,
                "start_frame": 1,
                "routes": [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": round(dur2 * 0.5, 3), "x": round(dx2 * 0.5, 2), "y": round(dy2 * 0.5, 2)},
                    {"t": dur2, "x": dx2, "y": dy2},
                ],
            })
            t_cursor = round(t_cursor + dur2, 3)
            roll2_id = "roll_to_sit_left" if dive_side == "_l" else "roll_to_sit_right"
            roll2_dur = round(50.0 / fps, 3)
            new_actions.append({
                "action_id": roll2_id,
                "view": gk_view,
                "duration_sec": roll2_dur,
                "loop_allowed": False,
                "start_frame": 35,
                "end_frame": 84,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": roll2_dur, "x": 0.0, "y": 0.0}],
            })
            t_cursor = round(t_cursor + roll2_dur, 3)
            freeze2_dur = round(max(0.10, float(total_duration) - t_cursor), 3)
            new_actions.append({
                "action_id": roll2_id,
                "view": gk_view,
                "duration_sec": freeze2_dur,
                "loop_allowed": False,
                "freeze": True,
                "start_frame": 84,
                "freeze_frame": 84,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": freeze2_dur, "x": 0.0, "y": 0.0}],
            })
            t_cursor = round(t_cursor + freeze2_dur, 3)
            mode_tag = "wrong_way" if eff_beat == "wrong_way" else "late_short"
            dx2_log, dy2_log = dx2, dy2
            act2_log = act2_id
            sf2_log = 1

        gk_entity["actions"] = new_actions
        gk_entity = sanitize_gk_entity_timeline(
            gk_entity,
            total_duration=max(float(total_duration), t_cursor),
            recovery_mode="scramble",
        )
        print(
            f"[GK_DOUBLE_SAVE] {gk_id}: {reb_act.get('action_id')} (dt_after_f78={dt_after_f78:+.3f}s, mode={mode_tag}) -> "
            f"{act2_log} (sf={sf2_log}, t_goal_2={t_goal_2:.3f}s, dx2={dx2_log:+.1f}, dy2={dy2_log:+.1f})",
            flush=True,
        )
        return gk_entity

    # ── BRANCH B: `is_goal_2 == False` (echte 2. Parade / Doppelparade, unverändert) ──
    beh_2 = str(gk_behavior_2 or "block").lower()
    if beh_2 == "block" and _keeper_has_action_on_disk(gk_club, gk_kit, gk_id, f"gk_save_rebound{side_2}", bg_ctx=bg_ctx):
        act2_id = f"gk_save_rebound{side_2}"
        contact_f2 = 20
        land_f2 = 37
        end_f2 = 80
        needs_roll2 = False
    elif beh_2 == "catch":
        act2_id = f"gk_jump_catch{side_2}"
        contact_f2 = 34
        land_f2 = 45
        end_f2 = 98
        needs_roll2 = False
    elif beh_2 == "block" and is_front:
        act2_id = f"gk_block_short{side_2}"
        contact_f2 = 44
        land_f2 = 52
        end_f2 = 60
        needs_roll2 = True
    else:
        act2_id = f"gk_jump{side_2}"
        contact_f2 = 34
        land_f2 = 45
        end_f2 = 98
        needs_roll2 = True

    # Timing-Brücke: Falls t_goal_2 enger als volle 2.00s Recovery kommt, sauber ab Aufsteh-Phase
    # (F56..F79) in die 2. Parade überblenden + ggf. Vorlauf von act2 moderat trimmen.
    sf_2 = 1
    lead_2_sec = (contact_f2 - sf_2) / fps
    t_dive2_start = round(float(t_goal_2) - lead_2_sec, 3)
    t_min_standup = round(t_reb_start + max(0.85, (56 - sf_reb) / fps), 3)
    if t_dive2_start < t_min_standup:
        shortfall = t_min_standup - t_dive2_start
        max_trim_f = max(0, contact_f2 - 12)
        trim_f = min(max_trim_f, int(round(shortfall * fps)))
        sf_2 = 1 + trim_f
        lead_2_sec = (contact_f2 - sf_2) / fps
        t_dive2_start = round(max(t_reb_start + 0.90, float(t_goal_2) - lead_2_sec), 3)

    # 1. Parade sauber bis t_dive2_start abschließen oder ggf. gk_idle-Brücke einfügen
    new_actions = [dict(a) for a in actions[:reb_idx]]
    if t_dive2_start < t_reb_end - 0.01:
        cut_dur = round(max(0.85, t_dive2_start - t_reb_start), 3)
        reb_act["duration_sec"] = cut_dur
        reb_act["end_frame"] = min(80, sf_reb + int(round(cut_dur * fps)))
        old_rts = reb_act.get("routes") or [{"t": 0.0, "x": 0.0, "y": 0.0}]
        trimmed_rts = [dict(r) for r in old_rts if float(r.get("t", 0.0)) < cut_dur - 1e-4]
        end_x = float(old_rts[-1].get("x", 0.0))
        end_y = float(old_rts[-1].get("y", 0.0))
        trimmed_rts.append({"t": cut_dur, "x": end_x, "y": end_y})
        reb_act["routes"] = trimmed_rts
        new_actions.append(reb_act)
        t_cursor = round(t_reb_start + cut_dur, 3)
    else:
        new_actions.append(reb_act)
        t_cursor = t_reb_end
        idle_gap = round(t_dive2_start - t_cursor, 3)
        if idle_gap > 0.01:
            new_actions.append({
                "action_id": "gk_idle",
                "view": gk_view,
                "duration_sec": idle_gap,
                "loop_allowed": True,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": idle_gap, "x": 0.0, "y": 0.0}],
            })
            t_cursor = round(t_cursor + idle_gap, 3)

    target_ly_m_2 = 1.65
    sign_attacker_left = 1.0 if side_2 == "_r" else -1.0
    gy_norm_2 = (-sign_attacker_left if (is_side_view and is_away) else sign_attacker_left) * goal_y_m_to_norm(target_ly_m_2)
    _target_x_2, _target_y_2, _ = project_goal(_cam3d_view, _cam3d_end, gy_norm_2, 0.0, fwd_m=fwd_m_2, res=_res_3d)
    dx2 = round(_target_x_2 - gk_cur_x, 2)
    dy2 = round(_target_y_2 - gk_cur_y, 2)

    t_c2 = round(max(0.15, (contact_f2 - sf_2) / fps), 3)
    if act2_id.startswith("gk_save_rebound_"):
        dur2 = round(max(0.5, (end_f2 - sf_2) / fps), 3)
        t_l2 = round(min(dur2, max(t_c2 + 0.05, (land_f2 - sf_2) / fps)), 3)
        new_actions.append({
            "action_id": act2_id,
            "view": gk_view,
            "duration_sec": dur2,
            "loop_allowed": False,
            "start_frame": sf_2,
            "end_frame": end_f2,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": t_c2, "x": round(dx2 * 0.85, 2), "y": round(dy2 * 0.85, 2)},
                {"t": t_l2, "x": dx2, "y": dy2},
                {"t": dur2, "x": dx2, "y": dy2},
            ],
        })
        t_cursor = round(t_cursor + dur2, 3)
    else:
        cut_f2 = contact_f2 - 1 if is_goal_2 else contact_f2
        dur2 = round(max(0.25, (cut_f2 - sf_2) / fps), 3)
        new_actions.append({
            "action_id": act2_id,
            "view": gk_view,
            "duration_sec": dur2,
            "loop_allowed": False,
            "start_frame": sf_2,
            "routes": [
                {"t": 0.0, "x": 0.0, "y": 0.0},
                {"t": round(dur2 * 0.5, 3), "x": round(dx2 * 0.5, 2), "y": round(dy2 * 0.5, 2)},
                {"t": dur2, "x": dx2, "y": dy2},
            ],
        })
        t_cursor = round(t_cursor + dur2, 3)
        if needs_roll2:
            roll2_id = "roll_to_sit_left" if side_2 == "_l" else "roll_to_sit_right"
            roll2_dur = round(50.0 / fps, 3)
            new_actions.append({
                "action_id": roll2_id,
                "view": gk_view,
                "duration_sec": roll2_dur,
                "loop_allowed": False,
                "start_frame": 35,
                "end_frame": 84,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": roll2_dur, "x": 0.0, "y": 0.0}],
            })
            t_cursor = round(t_cursor + roll2_dur, 3)
            # Keeper Freeze Rule: separater Freeze-Block auf exakt F84 (0.0 px Drift),
            # damit sanitize_gk_entity_timeline nicht roll_to_sit (sf=35) verlängert.
            freeze2_dur = round(max(0.10, float(total_duration) - t_cursor), 3)
            new_actions.append({
                "action_id": roll2_id,
                "view": gk_view,
                "duration_sec": freeze2_dur,
                "loop_allowed": False,
                "freeze": True,
                "start_frame": 84,
                "freeze_frame": 84,
                "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": freeze2_dur, "x": 0.0, "y": 0.0}],
            })
            t_cursor = round(t_cursor + freeze2_dur, 3)

    gk_entity["actions"] = new_actions
    gk_entity = sanitize_gk_entity_timeline(
        gk_entity,
        total_duration=max(float(total_duration), t_cursor),
        recovery_mode="scramble",
    )
    print(
        f"[GK_DOUBLE_SAVE] {gk_id}: {reb_act.get('action_id')} (cut_end={t_dive2_start:.3f}s) -> "
        f"{act2_id} (sf={sf_2}, t_goal_2={t_goal_2:.3f}s, dx2={dx2:+.1f}, dy2={dy2:+.1f})",
        flush=True,
    )
    return gk_entity