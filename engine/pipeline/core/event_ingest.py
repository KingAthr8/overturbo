# engine/pipeline/core/event_ingest.py
"""
Headless Live-Data Ingest & Event-to-Playbook Converter.
Maps standard live match data feeds (Opta, StatsBomb, FotMob) into
fully validated OverTurbo Playbooks and 2.5D Canvas coordinates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field

from pipeline.playbook_models import (
    PenaltyPlaybook,
    PenaltyCast,
    FreekickPlaybook,
    FreekickCast,
    CornerPlaybook,
    CornerCast,
    OpenPlayPlaybook,
    OpenPlayCast,
    PlayStep,
    AudioConfig,
    MatchContext,
)


def _resolve_project_root(project_root: Optional[Path | str] = None) -> Path:
    if project_root:
        return Path(project_root).resolve()
    return Path(__file__).resolve().parent.parent.parent.parent


def _load_club_roster_dict(team_id: str, project_root: Path) -> Dict[str, Any]:
    """Loads club config preferring SSOT `leagues/*/<team_id>/configs/club.json` over `config/clubs/<team_id>.json`."""
    merged: Dict[str, Any] = {}
    legacy_path = project_root / "config" / "clubs" / f"{team_id}.json"
    if legacy_path.is_file():
        try:
            with legacy_path.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    merged.update(data)
        except Exception:
            pass

    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        for ssot_path in sorted(leagues_dir.glob(f"*/{team_id}/configs/club.json")):
            if ssot_path.is_file():
                try:
                    with ssot_path.open("r", encoding="utf-8-sig") as f:
                        data = json.load(f)
                        if isinstance(data, dict):
                            merged.update(data)
                except Exception:
                    pass
                break
    return merged


def _discover_ready_team_players(
    team_id: str,
    project_root: Path,
    face_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Scans the active Dual-Cache actions root (`assets/actions_stylized` or `assets/actions`)
    for `<team_id>/<kit>/<player>/` to find actually rendered Ready-Pool outfield players
    (having idle + fast_run) and goalkeepers (having gk_idle).
    """
    from config.path_resolver import resolve_actions_output_dir

    outfield: List[str] = []
    gks: List[str] = []
    outfield_kits: Dict[str, str] = {}
    gk_kits: Dict[str, str] = {}

    actions_root = resolve_actions_output_dir(project_root, face_mode=face_mode)
    team_dir = actions_root / str(team_id)
    if team_dir.is_dir():
        for kit_dir in sorted(team_dir.iterdir()):
            if not kit_dir.is_dir() or kit_dir.name == "preview":
                continue
            kit_name = kit_dir.name
            is_gk_kit = kit_name.startswith("gk")
            for player_dir in sorted(kit_dir.iterdir()):
                if not player_dir.is_dir():
                    continue
                pid = player_dir.name
                if is_gk_kit:
                    if (player_dir / "gk_idle").is_dir():
                        if pid not in gks:
                            gks.append(pid)
                            gk_kits[pid] = kit_name
                else:
                    if (player_dir / "idle").is_dir() and (player_dir / "fast_run").is_dir():
                        if pid not in outfield:
                            outfield.append(pid)
                            outfield_kits[pid] = kit_name

    return {
        "outfield": outfield,
        "gk": gks,
        "outfield_kits": outfield_kits,
        "gk_kits": gk_kits,
        "has_rendered_pool": bool(outfield or gks),
    }


def _select_wall_players(
    def_team: str,
    preferred_defender: Optional[str],
    exclude_ids: set,
    project_root: Path,
    count: int = 3,
) -> List[str]:
    """Selects valid defending-team wall players prioritizing rendered Ready-Pool defenders."""
    club_data = _load_club_roster_dict(def_team, project_root)
    roster = club_data.get("roster", {}) if isinstance(club_data, dict) else {}
    club_defenders = list(roster.get("defenders", []) or [])
    club_midfielders = list(roster.get("midfielders", []) or [])
    club_field = list(roster.get("field_players", []) or [])

    ready = _discover_ready_team_players(def_team, project_root)
    ready_outfield = ready["outfield"]
    ready_set = set(ready_outfield)

    selected: List[str] = []

    def _add_candidate(pid: Optional[str]) -> None:
        if not pid or pid in exclude_ids or pid in selected:
            return
        if ready_outfield and pid not in ready_set:
            return
        selected.append(pid)

    if ready_outfield:
        _add_candidate(preferred_defender)
        for pid in club_defenders:
            _add_candidate(pid)
            if len(selected) >= count:
                return selected
        for pid in club_midfielders:
            _add_candidate(pid)
            if len(selected) >= count:
                return selected
        for pid in ready_outfield:
            _add_candidate(pid)
            if len(selected) >= count:
                return selected
        return selected

    # Fallback for clubs without local rendered sprites (e.g. unit-test clubs)
    _add_candidate(preferred_defender)
    for pid in club_defenders + club_midfielders + club_field:
        _add_candidate(pid)
        if len(selected) >= count:
            return selected

    for fallback in ("friedl", "pieper", "chabot", "zagadou"):
        _add_candidate(fallback)
        if len(selected) >= min(count, 2):
            break
    return selected


def _select_short_corner_receiver(
    atk_team: str,
    kicker: str,
    striker: str,
    gk: str,
    project_root: Path,
) -> str:
    """Selects a short-corner receiver guaranteed to be distinct from the kicker."""
    ready = _discover_ready_team_players(atk_team, project_root)
    ready_outfield = ready["outfield"]
    if ready_outfield:
        for pid in ready_outfield:
            if pid not in (kicker, striker, gk):
                return pid
        for pid in ready_outfield:
            if pid != kicker and pid != gk:
                return pid

    club_data = _load_club_roster_dict(atk_team, project_root)
    roster = club_data.get("roster", {}) if isinstance(club_data, dict) else {}
    for group in ("midfielders", "attackers", "field_players", "defenders"):
        for pid in roster.get(group, []) or []:
            if pid and pid not in (kicker, striker, gk):
                return pid

    if striker and striker != kicker:
        return striker

    for fallback in ("musiala", "stiller", "deman", "friedl", "undav"):
        if fallback != kicker:
            return fallback
    return "stiller" if kicker != "stiller" else "undav"


def _resolve_open_play_finish_action(
    body_part: Optional[str],
    is_chip: bool,
    atk_team: str,
    shooter: str,
    project_root: Path,
) -> Tuple[str, str]:
    """Resolves open-play finish action & foot respecting body_part ('left_foot', 'right_foot', 'head')."""
    bp = str(body_part or "right_foot").lower()
    if bp == "head":
        return "header", "auto"

    if bp in ("left_foot", "left", "l"):
        candidate = "chip_l" if is_chip else "powershot_l"
        fallback = "chip_r" if is_chip else "powershot_r"
        cfg_ok = (project_root / "config" / "actions" / "shoots" / f"{candidate}.json").is_file()
        if not cfg_ok:
            return fallback, "left"
        ready = _discover_ready_team_players(atk_team, project_root)
        if shooter in ready["outfield_kits"]:
            from config.path_resolver import resolve_actions_output_dir

            kit = ready["outfield_kits"][shooter]
            actions_root = resolve_actions_output_dir(project_root)
            asset_ok = (actions_root / atk_team / kit / shooter / candidate).is_dir()
            return (candidate if asset_ok else fallback), "left"
        return candidate, "left"

    return ("chip_r" if is_chip else "powershot_r"), "right"


def load_event_mapping_config(
    config_path: Optional[Path | str] = None,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Loads SSOT event mapping configuration from config/engine/event_mapping.json."""
    if config_path is None:
        root = _resolve_project_root(project_root)
        config_path = root / "config" / "engine" / "event_mapping.json"
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Event mapping configuration not found: {p}")
    with p.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


# ==============================================================================
# Match Event Payload (Opta / StatsBomb / FotMob Compatible)
# ==============================================================================

class MatchEventPayload(BaseModel):
    event_id: Optional[str] = None
    event_type: Literal["shot", "open_play", "freekick", "penalty", "corner", "pass", "tackle"] = "shot"
    play_pattern: Optional[Literal[
        "regular_play", "from_corner", "from_free_kick", "from_counter", "fast_break",
        "penalty", "set_piece", "from_throw_in", "from_goal_kick"
    ]] = None
    coord_system: Literal["normalized_100", "statsbomb_120_80", "logical_meters"] = "normalized_100"

    # Pitch Coordinates
    start_x: float = 88.5
    start_y: float = 50.0
    end_x: Optional[float] = 100.0
    end_y: Optional[float] = 50.0

    # Goal Mouth Coordinates (Optional precise goal impact)
    goal_mouth_y: Optional[float] = None
    goal_mouth_z: Optional[float] = None
    target: Optional[str] = None
    finish_target: Optional[str] = None

    # Outcome
    outcome: Literal["goal", "save", "miss", "post", "woodwork", "blocked", "won"] = "goal"

    # Players
    shooter_id: Optional[str] = "kane"
    passer_id: Optional[str] = "musiala"
    goalkeeper_id: Optional[str] = "bredlow"
    defender_id: Optional[str] = "stark"

    # Shot / Action Characteristics
    body_part: Optional[Literal["right_foot", "left_foot", "head", "other"]] = "right_foot"
    shot_modifier: Optional[str] = None  # e.g. "panenka", "chip", "layoff", "short_corner", "through_ball", "tackle", "power"
    finish_type: Optional[str] = None    # e.g. "chip", "powershot", "tap_in", "header"
    gk_behavior: Optional[str] = None    # e.g. "rush_out", "stay_on_line", "block", "catch"

    # Match / Team Context
    home_team: str = "bayern_muenchen"
    away_team: str = "werder_bremen"
    attacking_team: Optional[str] = None
    defending_team: Optional[str] = None
    home_kit: str = "home"
    away_kit: str = "away"

    # Analytics / Director
    xg: Optional[float] = None
    commentary_enabled: bool = True
    commentary_volume: float = 0.85
    view: Optional[str] = None
    aspect_ratio: Literal["16:9", "9:16"] = "9:16"
    ambient_crowd: Literal["off", "light", "full"] = "full"
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"

    # StatsBomb 360 Freeze Frame Real-Position Resolver (Playmobil SSOT)
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None

    # Broadcast / TV Director Context (Weg A: Automatische TV-Broadcast-Parität)
    period: Optional[int] = 1
    target_goal_side: Optional[Literal["auto", "home", "away"]] = "auto"

    # Special Goal Sequences (Deflected Shot, GK Rebound, Post Rebound)
    corner_side: Optional[Literal["left", "right"]] = None
    is_deflected: bool = False
    deflect_style: Optional[Literal["body_block", "slide_tackle", "chest_block"]] = None
    is_rebound: bool = False
    initial_shot_outcome: Optional[Literal["gk_block", "miss_post", "rebound"]] = None
    initial_shooter_id: Optional[str] = None
    initial_body_part: Optional[Literal["right_foot", "left_foot", "head", "other"]] = None
    initial_start_x: Optional[float] = None
    initial_start_y: Optional[float] = None
    initial_target: Optional[str] = None

    # Optional Match Scoreboard / Creator Branding (Live-Spotter & Broadcast)
    score_home: Optional[int] = None
    score_away: Optional[int] = None
    minute: Optional[str] = None
    creator_brand_tag: Optional[str] = None
    player_display_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    team_display_overrides: Optional[Dict[str, str]] = None

    # Paket E1: Broadcast Wipe & Frontal Celebration Close-Up
    celebration_closeup: bool = False
    celebration_transition: Literal["wipe", "hard_cut"] = "wipe"


# ==============================================================================
# Broadcast TV-Director Helpers (Weg A)
# ==============================================================================

def resolve_broadcast_target_goal_side(
    period: Optional[int] = 1,
    is_home_team: bool = True,
    explicit_side: Optional[str] = None,
) -> str:
    """
    Weg A: Automatische TV-Broadcast-Parität.
    Ermittelt die exakte TV-Angriffsrichtung basierend auf der festen Position der
    Führungskamera auf der Haupttribüne der Bundesliga-Stadien:
      - Linkes Tor (-52.5m) = 'home' (Heimkurve / Cannstatter Kurve / Südtribüne)
      - Rechtes Tor (+52.5m) = 'away' (Gästekurve / Untertürkheimer Kurve / Nordtribüne)

    Standard Bundesliga-Konvention für Seitenwahl & Halbzeiten:
      - 2. Halbzeit (period == 2):
          * Heimteam greift auf die eigene Heimkurve an (LINKS -> 'home')
          * Auswärtsteam greift auf die Gästekurve an (RECHTS -> 'away')
      - 1. Halbzeit (period == 1):
          * Heimteam greift auf die Gästekurve an (RECHTS -> 'away')
          * Auswärtsteam greift auf die Heimkurve an (LINKS -> 'home')
    """
    if explicit_side in ("home", "away"):
        return explicit_side
    p = int(period or 1)
    if p == 2:
        return "home" if is_home_team else "away"
    else:
        return "away" if is_home_team else "home"


# ==============================================================================
# Coordinate Space Transformation & Target Mapping
# ==============================================================================

def map_coordinates_to_logical(
    x: float,
    y: float,
    coord_system: str = "normalized_100",
    config: Optional[Dict[str, Any]] = None,
    target_goal_side: str = "home",
) -> Tuple[float, float]:
    """
    Transforms any incoming coordinate format (Opta 0..100, StatsBomb 0..120x80)
    into OverTurbo SSOT logical meters:
      lx: [-52.5..52.5] (length)
      ly: [-34.0..34.0] (width)

    target_goal_side:
      "home": Attacking team attacks the Home Goal at lx = -52.5m (Standard for front_view and default side_view).
              Here, x_max (the opponent goal in feed data) maps to lx = -52.5m!
      "away": Attacking team attacks the Away Goal at lx = +52.5m (used if side_view attacks away goal).
              Here, x_max maps to lx = +52.5m!
    """
    if coord_system == "logical_meters":
        return (round(float(x), 2), round(float(y), 2))

    cfg = config or load_event_mapping_config()
    coord_cfg = cfg.get("coordinate_systems", {}).get(coord_system, {})

    x_min = float(coord_cfg.get("x_min", 0.0))
    x_max = float(coord_cfg.get("x_max", 100.0))
    y_min = float(coord_cfg.get("y_min", 0.0))
    y_max = float(coord_cfg.get("y_max", 100.0))

    # Clamp
    clamped_x = max(x_min, min(x_max, float(x)))
    clamped_y = max(y_min, min(y_max, float(y)))

    # Normalized ratio [0.0..1.0]
    norm_x = (clamped_x - x_min) / (x_max - x_min) if x_max > x_min else 0.5
    norm_y = (clamped_y - y_min) / (y_max - y_min) if y_max > y_min else 0.5

    # Logical meters
    if target_goal_side == "away":
        lx = norm_x * 105.0 - 52.5
    else:
        # Standard: x_max maps to home goal (-52.5m)
        lx = - (norm_x * 105.0 - 52.5)

    # In soccer data grids (Opta, StatsBomb), y=0 is top touchline and y=max is bottom touchline.
    # In OverTurbo logical coordinates, center is 0.0, left is +34.0m, right is -34.0m.
    if coord_cfg.get("invert_y", True):
        ly = (0.5 - norm_y) * 68.0
    else:
        ly = (norm_y - 0.5) * 68.0

    return (round(lx, 2), round(ly, 2))


def resolve_goal_target_from_event(
    event: MatchEventPayload,
    config: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Maps goal_mouth_y and goal_mouth_z (or end_y fallback) to OverTurbo target anchors:
    - goal_left_corner (top left)
    - goal_right_corner (top right)
    - goal_middle_high (top center)
    - goal_left_down (bottom left)
    - goal_right_down (bottom right)
    - goal_middle (bottom center)
    """
    if getattr(event, "target", None):
        return event.target
    if getattr(event, "finish_target", None):
        return event.finish_target

    cfg = config or load_event_mapping_config()
    thresh = cfg.get("goal_target_thresholds", {})
    high_z = float(thresh.get("high_z_meters", 1.45))
    tol_y = float(thresh.get("center_y_tolerance_meters", 1.25))
    slots = thresh.get("slots", {})

    # If post/woodwork is explicitly specified in outcome
    if event.outcome in ("post", "woodwork"):
        return "goal_left_corner" if (event.end_y or 50.0) >= 50.0 else "goal_right_corner"

    # 1. High precision with goal_mouth_z and goal_mouth_y
    if event.goal_mouth_z is not None and event.goal_mouth_y is not None:
        is_high = float(event.goal_mouth_z) >= high_z
        # Goal mouth in StatsBomb is typically 36.0..44.0 (center 40.0, total width 8.0 yards = 7.32m)
        # Goal mouth in Opta is typically 45.0..55.0 (center 50.0, total width 10.0%)
        center_ref = 40.0 if event.coord_system == "statsbomb_120_80" else (0.0 if event.coord_system == "logical_meters" else 50.0)
        diff_y = float(event.goal_mouth_y) - center_ref

        if event.coord_system == "logical_meters":
            eff_tol = tol_y
        elif event.coord_system == "statsbomb_120_80":
            eff_tol = tol_y / 0.9144  # ~1.367 units (1 yard = 0.9144m)
        else:
            eff_tol = (tol_y / 68.0) * 100.0  # ~1.838 units in normalized grid

        if abs(diff_y) <= eff_tol:
            side = "center"
        elif diff_y < 0:
            side = "left"  # towards left post
        else:
            side = "right"  # towards right post

        if is_high:
            if side == "left":
                return slots.get("top_left", "goal_left_corner")
            elif side == "right":
                return slots.get("top_right", "goal_right_corner")
            else:
                return slots.get("top_center", "goal_middle_high")
        else:
            if side == "left":
                return slots.get("bottom_left", "goal_left_down")
            elif side == "right":
                return slots.get("bottom_right", "goal_right_down")
            else:
                return slots.get("bottom_center", "goal_middle")

    # 2. Fallback based on end_y
    ey = event.end_y if event.end_y is not None else event.start_y
    center_y = 40.0 if event.coord_system == "statsbomb_120_80" else (0.0 if event.coord_system == "logical_meters" else 50.0)
    dy = ey - center_y

    if abs(dy) < 3.0:
        return "goal_middle"
    elif dy < 0:
        return "goal_left_corner"
    else:
        return "goal_right_corner"


# ==============================================================================
# AI Camera Director
# ==============================================================================

def select_optimal_camera_view(
    start_x: float,
    start_y: float,
    coord_system: str = "normalized_100",
    event_type: str = "open_play",
    config: Optional[Dict[str, Any]] = None,
    target_goal_side: str = "home",
) -> str:
    """
    AI Camera Director für OverTurbo (DFL 'Next Level' Technologie-Transfer).
    Wählt raumbasiert die dramaturgisch und technisch optimale Kameraperspektive:
      - Zentral vor dem Tor (Distanz D_tor < 20m und Schusswinkel < 35°) -> 'front_view'
      - Außenbahnen (|Y| > 15m) oder Distanzschüsse (D_tor > 25m) -> 'side_view'
    """
    cfg = config or load_event_mapping_config()
    lx, ly = map_coordinates_to_logical(start_x, start_y, coord_system, cfg, target_goal_side=target_goal_side)

    dir_cfg = cfg.get("ai_camera_director", {})
    thresh = dir_cfg.get("thresholds", {})
    central_dist = float(thresh.get("central_box_dist_meters", 20.0))
    central_angle = float(thresh.get("central_box_max_angle_deg", 35.0))
    wing_y = float(thresh.get("wing_min_abs_y_meters", 15.0))
    dist_shot = float(thresh.get("distance_shot_min_meters", 25.0))

    ev = str(event_type or "").lower()
    if ev == "penalty":
        return "front_view"
    if ev == "corner":
        return "side_view"

    # Distanz und Winkel zum Zieltor (Home: -52.5, 0.0 | Away: +52.5, 0.0)
    goal_x = 52.5 if target_goal_side == "away" else -52.5
    dx = abs(goal_x - lx)
    dy = abs(0.0 - ly)
    d_tor = math.hypot(dx, dy)
    angle_deg = abs(math.degrees(math.atan2(dy, dx))) if dx > 0 else 90.0

    if abs(ly) >= wing_y:
        return "side_view"
    if d_tor >= dist_shot:
        return "side_view"
    if d_tor < central_dist and angle_deg < central_angle:
        return "front_view"

    if ev == "freekick":
        return "front_view" if d_tor < central_dist else "side_view"

    return "side_view"


# ==============================================================================
# Event to Playbook Converter
# ==============================================================================

def convert_match_event_to_playbook(
    event: MatchEventPayload,
    config: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Translates an incoming live MatchEventPayload into a fully validated OverTurbo Playbook dictionary.
    Selects PenaltyPlaybook, FreekickPlaybook, CornerPlaybook, or OpenPlayPlaybook.
    """
    root = _resolve_project_root(project_root)
    cfg = config or load_event_mapping_config(project_root=root)

    # 1. Pitch Coordinates & Orientation (Weg A: Automatische TV-Broadcast-Parität)
    is_home_attacker = (event.attacking_team == event.home_team) if event.attacking_team else True
    is_explicit_front = event.view in ("front_view", "front", "home_goal_view")

    if event.target_goal_side in ("home", "away") and not is_explicit_front:
        target_goal_side = event.target_goal_side
    elif event.view and "away" in str(event.view).lower():
        target_goal_side = "away"
    elif event.view and "home" in str(event.view).lower():
        target_goal_side = "home"
    elif is_explicit_front:
        target_goal_side = "home"
    elif event.period is not None and getattr(event, "target_goal_side", "auto") == "auto":
        target_goal_side = resolve_broadcast_target_goal_side(event.period, is_home_attacker)
    else:
        target_goal_side = "home"

    step_dir = 1.0 if target_goal_side == "away" else -1.0

    lx, ly = map_coordinates_to_logical(event.start_x, event.start_y, event.coord_system, cfg, target_goal_side=target_goal_side)
    target_slot = resolve_goal_target_from_event(event, cfg)
    is_goal = (event.outcome == "goal")

    if event.end_x is not None and event.end_y is not None:
        end_lx, end_ly = map_coordinates_to_logical(event.end_x, event.end_y, event.coord_system, cfg, target_goal_side=target_goal_side)
    else:
        end_lx = round(lx + step_dir * 15.0, 2)
        end_ly = round(ly * 0.7, 2)

    # 2. Actors & Teams
    atk_team = event.attacking_team or event.home_team
    def_team = event.defending_team or event.away_team
    shooter = event.shooter_id or "kane"
    passer = event.passer_id or "musiala"
    gk = event.goalkeeper_id or "bredlow"
    defender = event.defender_id or "stark"

    foot = "right" if event.body_part == "right_foot" else ("left" if event.body_part == "left_foot" else "auto")

    # Audio & Commentary configuration
    audio_cfg = AudioConfig(
        enabled=True,
        ambient_volume=0.22,
        sfx_volume=0.8,
        commentary_enabled=event.commentary_enabled,
        commentary_volume=event.commentary_volume,
    )

    # Detect Playbook Type & Camera Director view
    mod = str(event.shot_modifier or "").lower()
    ev_type = str(event.event_type or "").lower()
    pattern = str(event.play_pattern or "").lower()

    if event.view and event.view not in ("auto", ""):
        chosen_view = event.view
    else:
        chosen_view = select_optimal_camera_view(event.start_x, event.start_y, event.coord_system, ev_type, cfg, target_goal_side=target_goal_side)

    # Weg A: Normalisiere generische Ansichten ('side_view') auf die echte TV-Halbzeitseite
    if chosen_view in ("side_view", "side", "tv"):
        chosen_view = "side_view_away" if target_goal_side == "away" else "side_view_home"
    elif chosen_view in ("front_view", "front"):
        chosen_view = "front_view"

    # Optional Match Scoreboard / Creator Brand Tag
    match_ctx: Optional[MatchContext] = None
    extra_meta: Dict[str, Any] = {}
    if event.score_home is not None or event.score_away is not None or event.minute is not None:
        _sh = int(event.score_home or 0)
        _sa = int(event.score_away or 0)
        _min_raw = str(event.minute or "45").strip()
        _time_str = _min_raw if (":" in _min_raw or "'" in _min_raw) else f"{_min_raw}:00"
        match_ctx = MatchContext(
            home_team=event.home_team,
            away_team=event.away_team,
            home_score=_sh,
            away_score=_sa,
            time_str=_time_str,
        )
        extra_meta["match_context"] = match_ctx
        extra_meta["match_minute"] = _min_raw
        extra_meta["score"] = f"{_sh}:{_sa}"
    if event.creator_brand_tag:
        extra_meta["creator_brand_tag"] = event.creator_brand_tag
    if event.player_display_overrides:
        extra_meta["player_display_overrides"] = event.player_display_overrides
    if event.team_display_overrides:
        extra_meta["team_display_overrides"] = dict(event.team_display_overrides)
    if event.play_pattern:
        extra_meta["play_pattern"] = str(event.play_pattern)
    extra_meta["celebration_closeup"] = bool(event.celebration_closeup)
    extra_meta["celebration_transition"] = str(event.celebration_transition or "wipe")

    is_rebound_seq = bool(
        event.is_rebound
        or event.initial_shot_outcome
        or mod in ("rebound_post", "rebound_gk", "rebound_fumble")
    )

    # ── CASE A: PENALTY PLAYBOOK ──────────────────────────────────────────────
    is_penalty = (
        ev_type == "penalty"
        or pattern == "penalty"
        or mod == "panenka"
    )

    if is_penalty:
        is_panenka = (mod == "panenka")
        pb = PenaltyPlaybook(
            playbook_type="penalty",
            view=chosen_view if chosen_view else "front_view",
            goal_side=target_goal_side,
            is_away_goal=(target_goal_side == "away"),
            ball_trajectory="panenka" if is_panenka else ("chip" if mod in ("chip", "lob") else "power"),
            shot_style="panenka" if is_panenka else "power",
            target=target_slot,
            shooter_foot=foot if foot in ("right", "left") else "auto",
            is_goal=is_goal,
            gk_behavior="block" if is_goal else "catch",
            cast=PenaltyCast(shooter=shooter, gk=gk),
            home_team=event.home_team,
            away_team=event.away_team,
            attacking_team=atk_team,
            defending_team=def_team,
            home_kit=event.home_kit,
            away_kit=event.away_kit,
            aspect_ratio=event.aspect_ratio,
            ambient_crowd=event.ambient_crowd,
            broadcast_overlay_style=event.broadcast_overlay_style,
            audio=audio_cfg,
            commentary_enabled=event.commentary_enabled,
            commentary_volume=event.commentary_volume,
            freeze_frame=event.freeze_frame,
            freeze_frame_t0=event.freeze_frame_t0,
            freeze_frame_t1=event.freeze_frame_t1,
            freeze_frames=event.freeze_frames,
            **extra_meta,
        )
        pb_dict = pb.model_dump()
        _enrich_playbook_with_director(pb_dict, is_goal, chosen_view, event, root)
        return pb_dict

    # ── CASE B: CORNER PLAYBOOK (inkl. Corner + GK-Parade + Rebound Follow-Up) ──
    is_corner_rebound = bool(
        is_rebound_seq
        and (ev_type == "corner" or pattern == "from_corner")
    )
    is_corner = (
        ev_type == "corner"
        or mod == "short_corner"
        or is_corner_rebound
        or (pattern == "from_corner" and ev_type not in ("open_play", "shot"))
        or (abs(lx) >= 50.0 and abs(ly) >= 30.0 and ev_type not in ("open_play", "shot"))
    )

    if is_corner:
        from pipeline.core.live_ingest_helpers import (
            resolve_corner_side,
            resolve_rebound_finish_spec,
        )

        is_short = (mod in ("short_corner", "short"))
        corner_side = resolve_corner_side(
            explicit_corner_side=getattr(event, "corner_side", None),
            start_y=event.start_y,
            initial_start_y=event.initial_start_y,
            logical_y=ly,
            coord_system=event.coord_system,
            target_goal_side=target_goal_side,
        )
        short_rec = (
            _select_short_corner_receiver(atk_team, passer, shooter, gk, root)
            if is_short
            else None
        )

        if is_corner_rebound:
            # 1. Abschluss (Kopfball/Volley nach der Ecke -> Torwart-Parade ins Feld)
            # Same-Player explizit erlaubt: ohne initial_shooter_id köpft shooter selbst!
            first_shooter = event.initial_shooter_id or shooter
            is_same_player = (first_shooter == shooter)
            init_bp = str(getattr(event, "initial_body_part", None) or "head").lower()
            finish_type = "header" if init_bp == "head" else "volley"

            goal_x_c = 52.5 if target_goal_side == "away" else -52.5
            if event.initial_start_x is not None and event.initial_start_y is not None:
                init_lx, init_ly = map_coordinates_to_logical(
                    event.initial_start_x,
                    event.initial_start_y,
                    event.coord_system,
                    cfg,
                    target_goal_side=target_goal_side,
                )
            else:
                init_lx = round(goal_x_c - step_dir * 10.5, 2)
                init_ly = round(ly * 0.25, 2)
            corner_target = {"x": round(float(init_lx), 2), "y": round(float(init_ly), 2)}

            # Rebound-Position (2. Abschluss -> Nachschuss-Tor)
            reb_lx = float(end_lx if end_lx is not None else lx)
            reb_ly = float(end_ly if end_ly is not None else ly)
            # Sicherheitsabstand zur Grundlinie & Tor
            reb_dist_m = math.hypot(abs(goal_x_c - reb_lx), reb_ly)
            reb_spec = resolve_rebound_finish_spec(
                body_part=event.body_part,
                explicit_finish_type=getattr(event, "finish_type", None),
                target_slot=target_slot,
                distance_m=reb_dist_m,
            )

            init_target = event.initial_target or (
                "goal_left_down" if "right" in str(target_slot).lower() else "goal_right_down"
            )
            pb = CornerPlaybook(
                playbook_type="corner",
                view=chosen_view if chosen_view else "side_view",
                goal_side=target_goal_side,
                is_away_goal=(target_goal_side == "away"),
                delivery_type="short" if is_short else "cross",
                short_receiver=short_rec,
                corner_anchor_target=corner_target,
                corner_side=corner_side,
                finish_type=finish_type,
                target=init_target,
                is_goal=False,
                gk_behavior="block",
                block_direction="ins_feld",
                has_followup=True,
                followup_actor="striker" if is_same_player else "attacker",
                followup_player="" if is_same_player else shooter,
                followup_action=reb_spec["corner_followup_action"],
                followup_foot=reb_spec["foot"],
                followup_target=target_slot,
                rebound_anchor={"x": round(reb_lx, 2), "y": round(reb_ly, 2)},
                cast=CornerCast(
                    kicker=passer,
                    striker=first_shooter,
                    gk=gk,
                    attacker="" if is_same_player else shooter,
                    short_receiver=short_rec,
                ),
                home_team=event.home_team,
                away_team=event.away_team,
                attacking_team=atk_team,
                defending_team=def_team,
                home_kit=event.home_kit,
                away_kit=event.away_kit,
                aspect_ratio=event.aspect_ratio,
                ambient_crowd=event.ambient_crowd,
                broadcast_overlay_style=event.broadcast_overlay_style,
                audio=audio_cfg,
                commentary_enabled=event.commentary_enabled,
                commentary_volume=event.commentary_volume,
                freeze_frame=event.freeze_frame,
                freeze_frame_t0=event.freeze_frame_t0,
                freeze_frame_t1=event.freeze_frame_t1,
                freeze_frames=event.freeze_frames,
                **extra_meta,
            )
            pb_dict = pb.model_dump()
            _enrich_playbook_with_director(pb_dict, is_goal, chosen_view, event, root)
            return pb_dict

        finish_type = "header" if event.body_part == "head" else "volley"
        corner_target = None
        if (
            event.end_x is not None
            and event.end_y is not None
            and end_lx is not None
            and end_ly is not None
            and not (abs(end_lx) >= 51.5 and abs(end_ly) <= 0.5)
        ):
            corner_target = {"x": round(float(end_lx), 2), "y": round(float(end_ly), 2)}

        pb = CornerPlaybook(
            playbook_type="corner",
            view=chosen_view if chosen_view else "side_view",
            goal_side=target_goal_side,
            is_away_goal=(target_goal_side == "away"),
            delivery_type="short" if is_short else "cross",
            short_receiver=short_rec,
            corner_anchor_target=corner_target,
            corner_side=corner_side,
            finish_type=finish_type,
            target=target_slot,
            is_goal=is_goal,
            gk_behavior="block" if is_goal else "catch",
            cast=CornerCast(kicker=passer, striker=shooter, gk=gk, short_receiver=short_rec),
            home_team=event.home_team,
            away_team=event.away_team,
            attacking_team=atk_team,
            defending_team=def_team,
            home_kit=event.home_kit,
            away_kit=event.away_kit,
            aspect_ratio=event.aspect_ratio,
            ambient_crowd=event.ambient_crowd,
            broadcast_overlay_style=event.broadcast_overlay_style,
            audio=audio_cfg,
            commentary_enabled=event.commentary_enabled,
            commentary_volume=event.commentary_volume,
            freeze_frame=event.freeze_frame,
            freeze_frame_t0=event.freeze_frame_t0,
            freeze_frame_t1=event.freeze_frame_t1,
            freeze_frames=event.freeze_frames,
            **extra_meta,
        )
        pb_dict = pb.model_dump()
        _enrich_playbook_with_director(pb_dict, is_goal, chosen_view, event, root)
        return pb_dict

    # ── CASE C: FREEKICK PLAYBOOK ─────────────────────────────────────────────
    is_freekick = (
        ev_type == "freekick"
        or (pattern in ("from_free_kick", "set_piece") and ev_type not in ("open_play", "shot"))
        or (mod == "layoff" and ev_type not in ("open_play", "shot"))
    )

    if is_freekick:
        is_layoff = (mod == "layoff")
        traj = "power" if is_layoff else ("chip" if mod in ("chip", "lob") else "curveshoot")
        goal_x_fk = 52.5 if target_goal_side == "away" else -52.5
        fk_dist = round(max(12.0, min(42.0, math.hypot(abs(lx - goal_x_fk), ly))), 2)
        wall_players = _select_wall_players(
            def_team=def_team,
            preferred_defender=defender,
            exclude_ids={shooter, gk},
            project_root=root,
            count=3,
        )

        pb = FreekickPlaybook(
            playbook_type="freekick",
            view=chosen_view if chosen_view else "front_view",
            goal_side=target_goal_side,
            is_away_goal=(target_goal_side == "away"),
            delivery_type="layoff" if is_layoff else "direct_shot",
            spot_pos=[round(float(lx), 2), round(float(ly), 2)],
            distance=fk_dist,
            ball_trajectory=traj,
            target=target_slot,
            shooter_foot=foot if foot in ("right", "left") else "auto",
            is_goal=is_goal,
            gk_behavior="block" if is_goal else "catch",
            cast=FreekickCast(shooter=shooter, striker=shooter, passer=passer, gk=gk, wall=wall_players),
            home_team=event.home_team,
            away_team=event.away_team,
            attacking_team=atk_team,
            defending_team=def_team,
            home_kit=event.home_kit,
            away_kit=event.away_kit,
            aspect_ratio=event.aspect_ratio,
            ambient_crowd=event.ambient_crowd,
            broadcast_overlay_style=event.broadcast_overlay_style,
            audio=audio_cfg,
            commentary_enabled=event.commentary_enabled,
            commentary_volume=event.commentary_volume,
            freeze_frame=event.freeze_frame,
            freeze_frame_t0=event.freeze_frame_t0,
            freeze_frame_t1=event.freeze_frame_t1,
            freeze_frames=event.freeze_frames,
            **extra_meta,
        )
        pb_dict = pb.model_dump()
        _enrich_playbook_with_director(pb_dict, is_goal, chosen_view, event, root)
        return pb_dict

    # ── CASE D: OPEN PLAY PLAYBOOK (Counter, Through Ball, Tackle, Carry, Rebound) ─────
    # Build structured sequential steps for open play
    is_through_ball = (mod == "through_ball" or ev_type == "pass")
    is_tackle = (mod == "tackle" or ev_type == "tackle")
    is_deflected_shot = bool(event.is_deflected or mod == "deflected" or getattr(event, "shot_modifier", "") == "deflected")

    steps: List[PlayStep] = []

    if is_rebound_seq:
        from pipeline.core.live_ingest_helpers import resolve_rebound_finish_spec

        # Szenario A (miss_post -> Goal) & Szenario B (gk_block -> Goal)
        # Same-Player explizit erlaubt (kein kaputter "weiser"-Fallback mehr!)
        init_shooter = event.initial_shooter_id or passer or shooter

        if event.initial_start_x is not None and event.initial_start_y is not None:
            init_lx, init_ly = map_coordinates_to_logical(event.initial_start_x, event.initial_start_y, event.coord_system, cfg, target_goal_side=target_goal_side)
        else:
            init_lx = round(lx - step_dir * 8.0, 2)
            init_ly = ly

        reb_lx = end_lx if end_lx is not None else lx
        reb_ly = end_ly if end_ly is not None else ly

        init_outcome = event.initial_shot_outcome or ("miss_post" if "post" in mod else "gk_block")
        init_target = event.initial_target or ("goal_left_down" if "left" in str(target_slot).lower() else "goal_right_down")

        init_bp = str(getattr(event, "initial_body_part", None) or "right_foot").lower()
        if init_bp == "head":
            init_action_ov = "header"
            init_finish_type = "header"
        elif init_bp == "left_foot":
            init_action_ov = "powershot_l"
            init_finish_type = "power"
        else:
            init_action_ov = "powershot_r"
            init_finish_type = "power"

        # Step 1: Initialer Abschluss (Kopfball oder Schuss) an Pfosten / GK mit Rebound ins Feld
        steps.append(PlayStep(
            step_type="finish",
            actor=init_shooter,
            secondary_actor=gk,
            action_override=init_action_ov,
            finish_type=init_finish_type,
            gk_behavior="block",
            finish_target=init_target,
            outcome=init_outcome,
            start_pos=[init_lx, init_ly],
            rebound_pos=[reb_lx, reb_ly],
            duration=1.8,
        ))

        # Step 2: Aktiver Einlauf zum Abpraller (bei Same-Player direkt vom 1. Schuss-Punkt!)
        if init_shooter == shooter:
            run_start_lx = init_lx
            run_start_ly = init_ly
        else:
            lat_sign = 1.0 if (reb_ly - init_ly) >= 0.0 else -1.0
            if abs(reb_ly - init_ly) < 0.5:
                lat_sign = 1.0 if reb_ly >= 0.0 else -1.0
            run_start_lx = round(max(-49.5, min(49.5, reb_lx - step_dir * 2.1)), 2)
            run_start_ly = round(max(-16.0, min(16.0, reb_ly + lat_sign * 1.4)), 2)
        steps.append(PlayStep(
            step_type="run",
            actor=shooter,
            start_pos=[run_start_lx, run_start_ly],
            target_pos=[reb_lx, reb_ly],
            speed=6.5,
        ))

        # Step 3: Distanz-/Ziel-abhängiger Nachschuss (kein blindes tap_in > 7m oder hoch!)
        goal_x_op = 52.5 if target_goal_side == "away" else -52.5
        reb_dist_m = math.hypot(abs(goal_x_op - float(reb_lx)), float(reb_ly))
        reb_spec = resolve_rebound_finish_spec(
            body_part=event.body_part,
            explicit_finish_type=getattr(event, "finish_type", None),
            target_slot=target_slot,
            distance_m=reb_dist_m,
        )
        steps.append(PlayStep(
            step_type="finish",
            actor=shooter,
            secondary_actor=gk,
            finish_type=reb_spec["open_play_finish_type"],
            finish_foot=reb_spec["foot"],
            gk_behavior="stay_on_line",
            finish_target=target_slot,
            outcome="goal" if is_goal else "gk_block",
            start_pos=[reb_lx, reb_ly],
            duration=1.8,
        ))
    elif is_tackle:
        # Step 1: Carry / Dribble into contest
        steps.append(PlayStep(
            step_type="carry",
            actor=passer,
            start_pos=[round(lx - step_dir * 6.0, 2), ly],
            target_pos=[lx, ly],
            duration=1.0,
        ))
        # Step 2: Slide Tackle clash
        steps.append(PlayStep(
            step_type="tackle",
            actor=defender,
            secondary_actor=passer,
            start_pos=[round(lx + step_dir * 1.5, 2), round(ly + 1.0, 2)],
            target_pos=[lx, ly],
            action_override="slide_tackle_r",
            victim_behavior="ground_freeze",
            outcome="won",
            duration=1.4,
        ))
    elif is_through_ball:
        # Step 1: Midfield Carry (geclampt, damit Passer nicht hinter der Grundlinie startet)
        carry_start_lx = round(max(-50.5, min(50.5, lx - step_dir * 5.0)), 2)
        steps.append(PlayStep(
            step_type="carry",
            actor=passer,
            start_pos=[carry_start_lx, ly],
            target_pos=[lx, ly],
            duration=0.8,
        ))
        # Step 2: Through Ball / Grundlinien-Rückpass (Cutback) into space
        # Grundlinien-Guard: Verhindert, dass receiver_start_pos bei grundliniennahen Pässen
        # (z.B. lx = -49.1m) auf die Torlinie (-52.1m) gedrückt wird und der Stürmer rückwärts läuft!
        goal_x_tb = -52.5 if target_goal_side == "home" else 52.5
        eff_end_lx = float(end_lx if end_lx is not None else lx)
        eff_end_ly = float(end_ly if end_ly is not None else ly)
        raw_rec_lx = lx + step_dir * 3.0
        is_cutback_or_near_goalline = (
            abs(lx - goal_x_tb) < 7.5
            or abs(raw_rec_lx - goal_x_tb) < 3.8
            or ((eff_end_lx - lx) * step_dir < -0.5)
        )
        if is_cutback_or_near_goalline:
            # Stürmer läuft von hinten (weiter vom Tor entfernt als end_lx) in den Rückpass ein!
            rec_start_lx = round(max(-48.5, min(48.5, eff_end_lx - step_dir * 3.2)), 2)
            rec_start_ly = round(eff_end_ly * 0.55, 2)
        else:
            rec_start_lx = round(max(-48.5, min(48.5, raw_rec_lx)), 2)
            rec_start_ly = round(ly * 0.4, 2)

        steps.append(PlayStep(
            step_type="pass",
            actor=passer,
            secondary_actor=shooter,
            pass_style="through_ball",
            receiver_action="fast_run",
            receiver_start_pos=[rec_start_lx, rec_start_ly],
            start_pos=[lx, ly],
            target_pos=[eff_end_lx, eff_end_ly],
            flight_dur=0.65,
        ))
        # Step 3: Finish on goal
        is_chip = (mod in ("chip", "lob") or getattr(event, "finish_type", None) in ("chip", "lob"))
        f_type_val = "chip" if is_chip else (getattr(event, "finish_type", None) or "power")
        gk_beh_val = getattr(event, "gk_behavior", None) or ("rush_out" if is_chip else "stay_on_line")
        finish_act, finish_foot_val = _resolve_open_play_finish_action(
            event.body_part, is_chip, atk_team, shooter, root
        )
        # Lupfer schlagen generell unten im Tor ein, um Lattentreffer-Optik zu vermeiden
        if is_chip:
            if "high" in str(target_slot).lower():
                target_slot = "goal_middle"
            elif "left" in str(target_slot).lower() and "down" not in str(target_slot).lower():
                target_slot = "goal_left_down"
            elif "right" in str(target_slot).lower() and "down" not in str(target_slot).lower():
                target_slot = "goal_right_down"
        steps.append(PlayStep(
            step_type="finish",
            actor=shooter,
            secondary_actor=defender if is_deflected_shot else gk,
            action_override=finish_act,
            finish_type=f_type_val,
            finish_foot=finish_foot_val,
            gk_behavior=gk_beh_val,
            finish_target=target_slot,
            outcome="goal" if is_goal else "gk_block",
            shot_modifier="deflected" if is_deflected_shot else mod,
            deflect_style=event.deflect_style if is_deflected_shot else None,
            start_pos=[eff_end_lx, eff_end_ly],
            duration=1.8,
        ))
    else:
        # Standard Open Play Shot
        is_chip = (mod in ("chip", "lob") or getattr(event, "finish_type", None) in ("chip", "lob"))
        f_type_val = "chip" if is_chip else (getattr(event, "finish_type", None) or "power")
        gk_beh_val = getattr(event, "gk_behavior", None) or ("rush_out" if is_chip else "stay_on_line")
        finish_act, finish_foot_val = _resolve_open_play_finish_action(
            event.body_part, is_chip, atk_team, shooter, root
        )
        steps.append(PlayStep(
            step_type="carry",
            actor=shooter,
            start_pos=[round(max(-50.5, min(50.5, lx - step_dir * 6.0)), 2), ly],
            target_pos=[lx, ly],
            duration=1.0,
        ))
        steps.append(PlayStep(
            step_type="finish",
            actor=shooter,
            secondary_actor=defender if is_deflected_shot else gk,
            action_override=finish_act,
            finish_type=f_type_val,
            finish_foot=finish_foot_val,
            gk_behavior=gk_beh_val,
            finish_target=target_slot,
            outcome="goal" if is_goal else "gk_block",
            shot_modifier="deflected" if is_deflected_shot else mod,
            deflect_style=event.deflect_style if is_deflected_shot else None,
            start_pos=[lx, ly],
            duration=1.8,
        ))

    open_play_pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view=chosen_view if chosen_view else "side_view",
        goal_side=target_goal_side,
        is_away_goal=(target_goal_side == "away"),
        use_eight_way=True,
        steps=steps,
        is_goal=is_goal,
        cast=OpenPlayCast(passer=passer, striker=shooter, gk=gk, defender=defender),
        home_team=event.home_team,
        away_team=event.away_team,
        attacking_team=atk_team,
        defending_team=def_team,
        home_kit=event.home_kit,
        away_kit=event.away_kit,
        aspect_ratio=event.aspect_ratio,
        ambient_crowd=event.ambient_crowd,
        broadcast_overlay_style=event.broadcast_overlay_style,
        audio=audio_cfg,
        commentary_enabled=event.commentary_enabled,
        commentary_volume=event.commentary_volume,
        freeze_frame=event.freeze_frame,
        freeze_frame_t0=event.freeze_frame_t0,
        freeze_frame_t1=event.freeze_frame_t1,
        freeze_frames=event.freeze_frames,
        **extra_meta,
    )
    pb_dict = open_play_pb.model_dump()
    _enrich_playbook_with_director(pb_dict, is_goal, chosen_view, event, root)
    return pb_dict


def _enrich_playbook_with_director(
    pb_dict: Dict[str, Any],
    is_goal: bool,
    chosen_view: str,
    event: MatchEventPayload,
    project_root: Path,
) -> None:
    """Enriches playbook dictionary with AI Camera Director replay suggestions and commentary script."""
    # 1. Replay suggestion on goal from side_view
    if is_goal and ("side" in str(chosen_view)):
        pb_dict["replay_view"] = "side_to_front_replay"

    # 2. D2 commentary script & synthesized audio metadata
    if event.commentary_enabled:
        try:
            from engine.pipeline.core.audio_sfx import generate_commentary_script, synthesize_commentary_voiceover
            dummy_tl = {
                "goal_event": {"is_goal": is_goal},
                "render": {"playbook_type": pb_dict.get("playbook_type")},
            }
            com_script = generate_commentary_script(dummy_tl, playbook_data=pb_dict, project_root=project_root)
            pb_dict["commentary_script"] = com_script
            com_text = com_script.get("text", "")
            if com_text:
                voice_meta = synthesize_commentary_voiceover(com_text, project_root=project_root)
                pb_dict["commentary_audio"] = voice_meta
        except Exception:
            pass
