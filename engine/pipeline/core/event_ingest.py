# engine/pipeline/core/event_ingest.py
"""
Headless Live-Data Ingest & Event-to-Playbook Converter.
Maps standard live match data feeds (Opta, StatsBomb, FotMob) into
fully validated OverTurbo Playbooks and 2.5D Canvas coordinates.
"""
from __future__ import annotations

import json
import hashlib
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field, model_validator  # pyright: ignore[reportMissingImports]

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


def _sanitize_path_segment(value: Any) -> str:
    """Strips path separators, traversal sequences, and glob wildcards from ID segments."""
    raw = str(value or "").strip()
    if not raw or ".." in raw or "/" in raw or "\\" in raw:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", raw):
        return ""
    return raw


def _load_club_roster_dict(team_id: str, project_root: Path) -> Dict[str, Any]:
    """Loads club config preferring SSOT `leagues/*/<team_id>/configs/club.json` over `config/clubs/<team_id>.json`."""
    safe_team = _sanitize_path_segment(team_id)
    if not safe_team:
        return {}
    merged: Dict[str, Any] = {}
    legacy_path = project_root / "config" / "clubs" / f"{safe_team}.json"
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
        for ssot_path in sorted(leagues_dir.glob(f"*/{safe_team}/configs/club.json")):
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
    (having idle + fast_run), wall players (also having wall_jump), and goalkeepers (gk_idle).
    """
    import os as _os

    safe_team = _sanitize_path_segment(team_id)
    if not safe_team:
        return {
            "outfield": [],
            "wall_ready": [],
            "gk": [],
            "outfield_kits": {},
            "gk_kits": {},
            "has_rendered_pool": False,
        }

    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir

    eff_face = normalize_face_mode(
        face_mode if face_mode is not None else (_os.environ.get("OVERTURBO_FACE_MODE") or "stylized")
    )
    primary_root = resolve_actions_output_dir(project_root, face_mode=eff_face)
    fallback_root = resolve_actions_output_dir(
        project_root, face_mode="photo" if eff_face == "stylized" else "stylized"
    )
    actions_root = primary_root if (primary_root / safe_team).is_dir() else (
        fallback_root if (fallback_root / safe_team).is_dir() else primary_root
    )

    outfield: List[str] = []
    wall_ready: List[str] = []
    gks: List[str] = []
    outfield_kits: Dict[str, str] = {}
    gk_kits: Dict[str, str] = {}

    team_dir = actions_root / safe_team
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
                        if (player_dir / "wall_jump").is_dir() and pid not in wall_ready:
                            wall_ready.append(pid)

    return {
        "outfield": outfield,
        "wall_ready": wall_ready,
        "gk": gks,
        "outfield_kits": outfield_kits,
        "gk_kits": gk_kits,
        "has_rendered_pool": bool(outfield or gks),
    }


def _is_core15_player(
    team_id: str,
    player_id: str,
    project_root: Path,
    club_data: Optional[Dict[str, Any]] = None,
) -> bool:
    """Returns True if the player belongs to the club's Core-15 pool (`render_tier == 'core_15'`)."""
    pid = _sanitize_path_segment(player_id).lower()
    safe_team = _sanitize_path_segment(team_id)
    if not pid or not safe_team:
        return False
    cdata = club_data if isinstance(club_data, dict) else _load_club_roster_dict(safe_team, project_root)
    core15_list = cdata.get("core_15_players") if isinstance(cdata, dict) else None
    if isinstance(core15_list, list) and core15_list:
        if pid in {str(x).strip().lower() for x in core15_list}:
            return True

    candidates: List[Path] = []
    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        candidates.extend(sorted(leagues_dir.glob(f"*/{safe_team}/configs/players/{pid}.json")))
    candidates.append(project_root / "config" / "players" / safe_team / f"{pid}.json")
    for p_path in candidates:
        if p_path.is_file():
            try:
                pdata = json.loads(p_path.read_text(encoding="utf-8-sig"))
                tier = str(pdata.get("render_tier") or pdata.get("tier") or "").strip().lower()
                if tier == "core_15" or pdata.get("is_core_15") is True:
                    return True
                if tier:
                    return False
            except Exception:
                pass

    if team_id in LOCAL_CORE15:
        return pid in {str(x).lower() for x in LOCAL_CORE15[team_id].get("field", ())}
    return False


def _select_wall_players(
    def_team: str,
    preferred_defender: Optional[str],
    exclude_ids: set,
    project_root: Path,
    count: int = 3,
    face_mode: Optional[str] = None,
) -> List[str]:
    """Selects valid defending-team wall players prioritizing rendered Core-15 + wall_jump Ready-Pool defenders."""
    club_data = _load_club_roster_dict(def_team, project_root)
    roster = club_data.get("roster", {}) if isinstance(club_data, dict) else {}
    squad = club_data.get("squad", {}) if isinstance(club_data, dict) else {}

    club_defenders = list(squad.get("defense", []) or []) + list(roster.get("defenders", []) or [])
    club_midfielders = list(squad.get("midfield", []) or []) + list(roster.get("midfielders", []) or [])
    club_attackers = list(squad.get("attack", []) or [])
    club_field = list(roster.get("field_players", []) or [])

    ready = _discover_ready_team_players(def_team, project_root, face_mode=face_mode)
    wall_ready_list = list(ready.get("wall_ready") or [])
    outfield_ready_list = list(ready.get("outfield") or [])
    wall_ready_set = set(wall_ready_list)
    outfield_ready_set = set(outfield_ready_list)
    excluded_norm = {str(x).strip().lower() for x in exclude_ids if x}

    ordered_pool: List[str] = []
    seen_pool: set = set()
    for pid in (
        ([preferred_defender] if preferred_defender else [])
        + club_defenders
        + club_midfielders
        + club_attackers
        + club_field
        + wall_ready_list
        + outfield_ready_list
    ):
        clean_pid = str(pid or "").strip()
        if not clean_pid or clean_pid.lower() in excluded_norm or clean_pid.lower() in seen_pool:
            continue
        seen_pool.add(clean_pid.lower())
        ordered_pool.append(clean_pid)

    tier_wall_core15: List[str] = []
    tier_wall_other: List[str] = []
    tier_outfield_core15: List[str] = []
    tier_outfield_other: List[str] = []
    tier_roster_fallback: List[str] = []

    for pid in ordered_pool:
        is_c15 = _is_core15_player(def_team, pid, project_root, club_data=club_data)
        if pid in wall_ready_set:
            (tier_wall_core15 if is_c15 else tier_wall_other).append(pid)
        elif pid in outfield_ready_set:
            (tier_outfield_core15 if is_c15 else tier_outfield_other).append(pid)
        elif not ready.get("has_rendered_pool"):
            tier_roster_fallback.append(pid)

    selected: List[str] = []
    for bucket in (tier_wall_core15, tier_wall_other, tier_outfield_core15, tier_outfield_other, tier_roster_fallback):
        for pid in bucket:
            if pid not in selected:
                selected.append(pid)
                if len(selected) >= count:
                    return selected

    if not ready.get("has_rendered_pool"):
        for fallback in ("friedl", "pieper", "chabot", "zagadou"):
            if fallback.lower() not in excluded_norm and fallback not in selected:
                selected.append(fallback)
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


def _ensure_distinct_corner_kicker(
    kicker: str,
    striker: str,
    gk: str,
    team_id: str,
    project_root: Path,
) -> str:
    """Ensures corner kicker and box striker are never the same player when >= 2 outfielders exist."""
    k_clean = str(kicker or "").strip()
    s_clean = str(striker or "").strip()
    s_lower = s_clean.lower()
    gk_clean = str(gk or "").strip().lower()
    if k_clean and k_clean.lower() != s_lower and k_clean.lower() != gk_clean:
        return k_clean

    ready = _discover_ready_team_players(team_id, project_root)
    ready_outfield = list(ready.get("outfield") or ())
    if not ready_outfield and team_id in LOCAL_CORE15:
        ready_outfield = list(LOCAL_CORE15[team_id].get("field") or ())

    excluded = {s_lower, gk_clean}
    candidates = [pid for pid in ready_outfield if pid and str(pid).strip().lower() not in excluded]
    if candidates:
        seed = f"corner-kicker:{team_id}:{s_clean}:{k_clean}"
        return candidates[_stable_index(seed, len(candidates))]

    club_data = _load_club_roster_dict(team_id, project_root)
    roster = club_data.get("roster", {}) if isinstance(club_data, dict) else {}
    for group in ("midfielders", "field_players", "attackers", "defenders"):
        for pid in roster.get(group, []) or []:
            if pid and str(pid).strip().lower() not in excluded:
                return pid

    for fallback in ("kimmich", "musiala", "stiller", "chuki", "regeer", "deman"):
        if fallback.lower() not in excluded:
            return fallback
    return k_clean or "kimmich"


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
            from engine.pipeline.core.action_library import has_rendered_action_sprite
            from engine.pipeline.core.action_playback import resolve_source_action

            kit = ready["outfield_kits"][shooter]
            src_cand = resolve_source_action(candidate)
            asset_ok = (
                has_rendered_action_sprite(project_root, atk_team, kit, shooter, src_cand, face_mode="stylized")
                or has_rendered_action_sprite(project_root, atk_team, kit, shooter, src_cand, face_mode="photo")
            )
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
    shooter_id: Optional[str] = None
    passer_id: Optional[str] = None
    receiver_id: Optional[str] = None
    target_player_id: Optional[str] = None
    attacking_players: Optional[List[Union[str, Dict[str, Any]]]] = None
    goalkeeper_id: Optional[str] = None
    defender_id: Optional[str] = None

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
    run_mode: Literal["test_mode", "competitive_mode"] = "competitive_mode"
    home_kit: str = "home"
    away_kit: str = "away"

    # Analytics / Director
    xg: Optional[float] = None
    xgot: Optional[float] = None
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
    second_shooter_id: Optional[str] = None
    rebound_shooter_id: Optional[str] = None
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
    gk_fake_side_step: bool = True
    gk_speculate_side: Literal["auto", "left", "right", "opposite"] = "auto"

    # Optional German/English FotMob / Liveticker text (fallback only; structured fields always win)
    ticker_text: Optional[str] = None
    description: Optional[str] = None

    # Optional provenance / fallback audit metadata (backwards-compatible)
    provenance: Optional[Dict[str, Any]] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_xgot_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("xgot") is None:
            for alias in ("xGOT", "XGOT", "expected_goals_on_target"):
                if data.get(alias) is not None:
                    data = dict(data)
                    data["xgot"] = data[alias]
                    break
        return data


LOCAL_CORE15 = {
    "werder_bremen": {
        "keeper": "hein",
        "field": (
            "arthur", "chuki", "deman", "dinkci", "friedl", "fullkrug",
            "grull", "lynen", "njinmah", "pieper", "regeer", "reis",
            "schmetgens", "weiser",
        ),
    },
    "hamburger_sv": {
        "keeper": "fernandes",
        "field": (
            "adeline", "bornauw", "capaldo", "daka", "groenbaek", "lemke",
            "lokonga", "muheim", "omari", "ouahdi", "remberg",
            "torunarigha", "vieira", "wolfe",
        ),
    },
}


CLUB_ALIAS_MAP: Dict[str, str] = {
    # 1. FC Köln
    "koeln": "koeln",
    "fc_koeln": "koeln",
    "1_fc_koeln": "koeln",
    "koln": "koeln",
    "fc_koln": "koeln",
    "1_fc_koln": "koeln",
    "fc_cologne": "koeln",
    "cologne": "koeln",
    "1_fc_cologne": "koeln",
    "effzeh": "koeln",
    # FC Augsburg
    "fc_augsburg": "fc_augsburg",
    "augsburg": "fc_augsburg",
    "fca": "fc_augsburg",
    "fc_augsburg_1907": "fc_augsburg",
    # FC Bayern München
    "bayern_muenchen": "bayern_muenchen",
    "fc_bayern_muenchen": "bayern_muenchen",
    "fc_bayern": "bayern_muenchen",
    "bayern": "bayern_muenchen",
    "bayern_munich": "bayern_muenchen",
    "fc_bayern_munich": "bayern_muenchen",
    "fcb": "bayern_muenchen",
    # Bayer 04 Leverkusen
    "bayer_leverkusen": "bayer_leverkusen",
    "bayer_04_leverkusen": "bayer_leverkusen",
    "leverkusen": "bayer_leverkusen",
    "bayer_04": "bayer_leverkusen",
    "b04": "bayer_leverkusen",
    # Borussia Dortmund
    "borussia_dortmund": "borussia_dortmund",
    "dortmund": "borussia_dortmund",
    "bvb": "borussia_dortmund",
    "bvb_09": "borussia_dortmund",
    "borussia_dortmund_09": "borussia_dortmund",
    # Borussia Mönchengladbach
    "borussia_moenchengladbach": "borussia_moenchengladbach",
    "borussia_monchengladbach": "borussia_moenchengladbach",
    "monchengladbach": "borussia_moenchengladbach",
    "moenchengladbach": "borussia_moenchengladbach",
    "gladbach": "borussia_moenchengladbach",
    "bmg": "borussia_moenchengladbach",
    "borussia_mgladbach": "borussia_moenchengladbach",
    # Eintracht Frankfurt
    "eintracht_frankfurt": "eintracht_frankfurt",
    "frankfurt": "eintracht_frankfurt",
    "sge": "eintracht_frankfurt",
    "eintracht": "eintracht_frankfurt",
    # SV Elversberg
    "elversberg": "elversberg",
    "sv_elversberg": "elversberg",
    "sv_07_elversberg": "elversberg",
    "sve": "elversberg",
    # Hamburger SV
    "hamburger_sv": "hamburger_sv",
    "hsv": "hamburger_sv",
    "hamburg": "hamburger_sv",
    "hamburger": "hamburger_sv",
    # 1. FSV Mainz 05
    "mainz_05": "mainz_05",
    "mainz": "mainz_05",
    "1_fsv_mainz_05": "mainz_05",
    "fsv_mainz_05": "mainz_05",
    "fsv_mainz": "mainz_05",
    # SC Paderborn 07
    "paderborn": "paderborn",
    "sc_paderborn": "paderborn",
    "sc_paderborn_07": "paderborn",
    "scp": "paderborn",
    "scp07": "paderborn",
    # RB Leipzig
    "rb_leipzig": "rb_leipzig",
    "leipzig": "rb_leipzig",
    "rbl": "rb_leipzig",
    "rasenballsport_leipzig": "rb_leipzig",
    # SC Freiburg
    "sc_freiburg": "sc_freiburg",
    "freiburg": "sc_freiburg",
    "scf": "sc_freiburg",
    # FC Schalke 04
    "schalke_04": "schalke_04",
    "schalke": "schalke_04",
    "fc_schalke_04": "schalke_04",
    "s04": "schalke_04",
    # TSG Hoffenheim
    "tsg_hoffenheim": "tsg_hoffenheim",
    "hoffenheim": "tsg_hoffenheim",
    "tsg_1899_hoffenheim": "tsg_hoffenheim",
    "1899_hoffenheim": "tsg_hoffenheim",
    "tsg": "tsg_hoffenheim",
    # 1. FC Union Berlin
    "union_berlin": "union_berlin",
    "1_fc_union_berlin": "union_berlin",
    "fc_union_berlin": "union_berlin",
    "union": "union_berlin",
    "fcu": "union_berlin",
    # VfB Stuttgart
    "vfb_stuttgart": "vfb_stuttgart",
    "stuttgart": "vfb_stuttgart",
    "vfb": "vfb_stuttgart",
    # SV Werder Bremen
    "werder_bremen": "werder_bremen",
    "sv_werder_bremen": "werder_bremen",
    "werder": "werder_bremen",
    "bremen": "werder_bremen",
    "svw": "werder_bremen",
}


def normalize_club_id(team_id: Optional[str], project_root: Optional[Path] = None) -> str:
    """Normalizes EN/DE feed club names (e.g. 'fc_cologne', '1. FC Köln') to canonical OverTurbo club IDs."""
    raw = str(team_id or "").strip().lower()
    if not raw:
        return ""
    raw = (
        raw.replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("ß", "ss")
    )
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    if not slug:
        return ""
    canonical = CLUB_ALIAS_MAP.get(slug, slug)
    if project_root is not None and (project_root / "config" / "clubs" / f"{canonical}.json").is_file():
        return canonical
    return canonical


def _stable_index(value: str, count: int) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest, byteorder="big") % count


def _is_local_team(team_id: str, project_root: Path) -> bool:
    clean = normalize_club_id(team_id, project_root)
    return bool(clean and (project_root / "config" / "clubs" / f"{clean}.json").is_file())


def _is_local_player(player_id: str, project_root: Path) -> bool:
    clean = str(player_id or "").strip().lower()
    if not clean or "/" in clean or "\\" in clean:
        return False
    players_dir = project_root / "config" / "players"
    return any(path.is_file() for path in players_dir.glob(f"*/{clean}.json"))


def _map_unknown_team(
    team_id: str,
    project_root: Path,
    *,
    force_fixed: bool = False,
) -> str:
    clean = normalize_club_id(team_id, project_root)
    if not force_fixed and _is_local_team(clean, project_root):
        return clean
    fixed_teams = ("werder_bremen", "hamburger_sv")
    return fixed_teams[_stable_index(f"team:{clean}", len(fixed_teams))]


def _fixed_player_set(team_id: str) -> tuple[str, tuple[str, ...]]:
    if team_id in LOCAL_CORE15:
        return LOCAL_CORE15[team_id]["keeper"], LOCAL_CORE15[team_id]["field"]
    fixed_teams = ("werder_bremen", "hamburger_sv")
    selected = fixed_teams[_stable_index(f"player-set:{team_id}", len(fixed_teams))]
    return LOCAL_CORE15[selected]["keeper"], LOCAL_CORE15[selected]["field"]


def _map_unknown_player(
    player_id: str,
    team_id: str,
    project_root: Path,
    *,
    keeper: bool = False,
    force_fixed: bool = False,
) -> str:
    clean = str(player_id or "").strip().lower()
    if not force_fixed and _is_local_player(clean, project_root):
        return clean
    keeper_id, field_ids = _fixed_player_set(team_id)
    if keeper:
        return keeper_id
    return field_ids[_stable_index(f"player:{team_id}:{clean}", len(field_ids))]


def _normalize_event_fallbacks(event: MatchEventPayload, project_root: Path) -> MatchEventPayload:
    test_mode = event.run_mode == "test_mode"
    if test_mode:
        mapped_home = "werder_bremen"
        mapped_away = "hamburger_sv"
        original_home = normalize_club_id(event.home_team, project_root)
        original_away = normalize_club_id(event.away_team, project_root)
        original_attacking = normalize_club_id(event.attacking_team or event.home_team, project_root)
        default_defending = original_home if original_attacking == original_away else original_away
        original_defending = normalize_club_id(event.defending_team, project_root) if event.defending_team else default_defending
        if original_attacking == original_away:
            mapped_attacking = mapped_away
        elif original_attacking == original_home:
            mapped_attacking = mapped_home
        else:
            mapped_attacking = _map_unknown_team(
                original_attacking,
                project_root,
                force_fixed=True,
            )
        if original_defending == original_home:
            mapped_defending = mapped_home
        elif original_defending == original_away:
            mapped_defending = mapped_away
        else:
            mapped_defending = _map_unknown_team(
                original_defending,
                project_root,
                force_fixed=True,
            )
    else:
        mapped_home = _map_unknown_team(event.home_team, project_root)
        mapped_away = _map_unknown_team(event.away_team, project_root)
        mapped_attacking = _map_unknown_team(
            event.attacking_team or mapped_home,
            project_root,
        )
        default_def = mapped_home if mapped_attacking == mapped_away else mapped_away
        mapped_defending = _map_unknown_team(
            event.defending_team or default_def,
            project_root,
        )

    updates: Dict[str, Any] = {
        "home_team": mapped_home,
        "away_team": mapped_away,
        "attacking_team": mapped_attacking,
        "defending_team": mapped_defending,
        "player_display_overrides": None if test_mode else event.player_display_overrides,
    }

    prov: Dict[str, Any] = dict(event.provenance) if isinstance(event.provenance, dict) else {}
    team_remaps: List[Dict[str, str]] = list(prov.get("team_remapped") or [])
    player_remaps: List[Dict[str, str]] = list(prov.get("player_remapped") or [])

    if not test_mode:
        for t_role, raw_t, mapped_t in (
            ("home_team", event.home_team, mapped_home),
            ("away_team", event.away_team, mapped_away),
            ("attacking_team", event.attacking_team or event.home_team, mapped_attacking),
            ("defending_team", event.defending_team, mapped_defending),
        ):
            if not raw_t:
                continue
            norm_raw = normalize_club_id(raw_t, project_root)
            if mapped_t != norm_raw:
                team_remaps.append({"role": t_role, "original": str(raw_t), "mapped": str(mapped_t)})

    for field in (
        "shooter_id", "passer_id", "receiver_id", "target_player_id",
        "initial_shooter_id", "second_shooter_id", "rebound_shooter_id",
    ):
        value = getattr(event, field, None)
        if value is not None:
            mapped_p = _map_unknown_player(
                value,
                mapped_attacking,
                project_root,
                force_fixed=test_mode,
            )
            updates[field] = mapped_p
            if not test_mode and mapped_p != str(value).strip().lower():
                player_remaps.append({
                    "role": field,
                    "original": str(value),
                    "mapped": str(mapped_p),
                    "team": str(mapped_attacking),
                })

    for field in ("goalkeeper_id", "defender_id"):
        value = getattr(event, field, None)
        if value is not None:
            mapped_p = _map_unknown_player(
                value,
                mapped_defending,
                project_root,
                keeper=(field == "goalkeeper_id"),
                force_fixed=test_mode,
            )
            updates[field] = mapped_p
            if not test_mode and mapped_p != str(value).strip().lower():
                player_remaps.append({
                    "role": field,
                    "original": str(value),
                    "mapped": str(mapped_p),
                    "team": str(mapped_defending),
                })

    if team_remaps:
        prov["team_remapped"] = team_remaps
    if player_remaps:
        prov["player_remapped"] = player_remaps
    if prov:
        updates["provenance"] = prov

    attacking_players = []
    for entry in event.attacking_players or []:
        if isinstance(entry, str):
            attacking_players.append(
                _map_unknown_player(
                    entry,
                    mapped_attacking,
                    project_root,
                    force_fixed=test_mode,
                )
            )
            continue
        mapped_entry = dict(entry)
        player_id = mapped_entry.get("player_id")
        if player_id is not None:
            role = str(mapped_entry.get("role") or "").strip().lower()
            mapped_entry["player_id"] = _map_unknown_player(
                player_id,
                mapped_attacking,
                project_root,
                keeper=(role in ("gk", "goalkeeper", "keeper")),
                force_fixed=test_mode,
            )
        attacking_players.append(mapped_entry)
    updates["attacking_players"] = attacking_players or None

    return event.model_copy(update=updates)


def _parse_goal_target_from_text(text: Optional[str]) -> Optional[str]:
    """
    Deterministischer EN/DE Text-Parser für die Torecke aus `ticker_text` / `description`.
    Priorisiert explizite Eck-/Kombinationsangaben (z.B. 'bottom-left corner', 'links oben')
    vor allgemeinen Wörtern wie 'centre' (damit 'from the centre of the box to the bottom-left corner'
    zuverlässig 'goal_left_down' liefert).
    """
    txt = str(text or "").strip().lower()
    if not txt:
        return None
    norm = re.sub(r"[-_]+", " ", txt)

    # 1. Explizite Zweifach-Treffer (Ecke + Höhe) zuerst prüfen
    explicit_combos: List[Tuple[Tuple[str, ...], str]] = [
        (("bottom left", "low left", "links unten", "unten links", "flach links"), "goal_left_down"),
        (("top left", "high left", "links oben", "oben links", "linker winkel", "linken winkel"), "goal_left_corner"),
        (("bottom right", "low right", "rechts unten", "unten rechts", "flach rechts"), "goal_right_down"),
        (("top right", "high right", "rechts oben", "oben rechts", "rechter winkel", "rechten winkel"), "goal_right_corner"),
        (("top centre", "top center", "high centre", "high center", "top middle", "mittig oben", "oben mittig", "unter die latte"), "goal_middle_high"),
        (("bottom centre", "bottom center", "low centre", "low center", "bottom middle", "mittig unten", "unten mittig", "flach mittig"), "goal_middle"),
    ]
    for phrases, slot in explicit_combos:
        if any(p in norm for p in phrases):
            return slot

    # 2. Allgemeine horizontale & vertikale Signale kombinieren
    side: Optional[str] = None
    if any(k in norm for k in ("left corner", "linkes eck", "linke ecke", "links ins", "ins linke", "links am")):
        side = "left"
    elif any(k in norm for k in ("right corner", "rechtes eck", "rechte ecke", "rechts ins", "ins rechte", "rechts am")):
        side = "right"
    elif any(k in norm for k in ("to the centre", "to the center", "in the middle", "in die mitte", "mittig", "zentral")):
        side = "middle"

    if side is None:
        return None

    is_high = any(k in norm for k in ("top ", " high", "roof", "oben", "winkel", "latte", "lattenkreuz"))
    is_down = any(k in norm for k in ("bottom", "low", "flach", "unten"))

    if side == "left":
        return "goal_left_down" if (is_down and not is_high) else "goal_left_corner"
    if side == "right":
        return "goal_right_down" if (is_down and not is_high) else "goal_right_corner"
    return "goal_middle_high" if is_high else "goal_middle"


def _extract_german_ticker_hints(ticker_text: Optional[str]) -> Dict[str, Any]:
    """
    Lightweight DE/EN FotMob/Sportmonks liveticker fallback parser.
    Extracts structured hints ONLY when explicit structured payload fields are absent.
    """
    txt = str(ticker_text or "").strip().lower()
    if not txt:
        return {}
    norm = re.sub(r"[-_]+", " ", txt)
    hints: Dict[str, Any] = {}
    if any(k in norm for k in ("nachschuss", "abpraller", "prallen", "abklatschen", "staubt", "rebound")):
        hints["is_rebound"] = True
        hints["initial_shot_outcome"] = "gk_block"
    if any(k in norm for k in ("über die mauer", "ueber die mauer", "zirkelt")):
        hints["shot_modifier"] = "curveshoot"
    if any(k in norm for k in ("abgelegt", "angetippt")):
        hints["shot_modifier"] = "layoff"
    if any(k in norm for k in ("freistoßflanke", "freistossflanke", "halbfeld")):
        hints["shot_modifier"] = "cross"
    if any(k in norm for k in ("kurze ecke", "kurz aus", "short corner")):
        hints["shot_modifier"] = "short_corner"
    if any(k in norm for k in ("kopfball", "köpft", "koepft", "einköpft", "einkoepft", "headed", "header")):
        hints["body_part"] = "head"
        hints["finish_type"] = "header"
    elif any(k in norm for k in ("left footed", "left foot", "mit links", "linkem fuß", "linkem fuss", "linker fuß", "linker fuss")):
        hints["body_part"] = "left_foot"
    elif any(k in norm for k in ("right footed", "right foot", "mit rechts", "rechtem fuß", "rechtem fuss", "rechter fuß", "rechter fuss")):
        hints["body_part"] = "right_foot"
    elif any(k in norm for k in ("other body part", "chest", "knee")):
        hints["body_part"] = "other"
    if any(k in norm for k in ("fast break", "counter", "konter")):
        hints["play_pattern"] = "from_counter"
    if any(k in norm for k in ("schlenzt", "schlenzer", "curled", "finesse")):
        hints["finish_type"] = "finesse"
    if any(k in norm for k in ("verlädt", "verlaedt")):
        hints["gk_dive"] = "auto"
    parsed_tgt = _parse_goal_target_from_text(txt)
    if parsed_tgt:
        hints["target"] = parsed_tgt
    return hints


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
    invert_y = bool(coord_cfg.get("invert_y", True))
    if target_goal_side == "away":
        lx = norm_x * 105.0 - 52.5
        # Im TV-Side-View nach rechts (away) liegt StatsBomb y=0 oben (-34.0m) und y=80 unten (+34.0m).
        ly = (norm_y - 0.5) * 68.0 if invert_y else (0.5 - norm_y) * 68.0
    else:
        # Standard: x_max maps to home goal (-52.5m), left is +34.0m, right is -34.0m.
        lx = - (norm_x * 105.0 - 52.5)
        ly = (0.5 - norm_y) * 68.0 if invert_y else (norm_y - 0.5) * 68.0

    return (round(lx, 2), round(ly, 2))


def _compute_shot_metrics(event: MatchEventPayload) -> Tuple[Dict[str, Any], float, bool]:
    """
    Berechnet strukturierte xG/xGOT-Metriken, `shot_quality_tier`, `shot_speed_factor`
    und einen GK-Fehltritt-Impuls (`gk_fake_side_step`) aus `xg` / `xgot`.
    """
    xg_val = float(event.xg) if event.xg is not None else None
    xgot_val = float(event.xgot) if event.xgot is not None else None
    delta = round(xgot_val - xg_val, 3) if (xg_val is not None and xgot_val is not None) else None

    if xgot_val is not None and (xgot_val >= 0.75 or (delta is not None and delta >= 0.25)):
        tier = "clinical"
        speed_factor = 1.12
        gk_fake = bool(event.gk_fake_side_step)
    elif xgot_val is not None and str(event.outcome or "").lower() == "goal" and xgot_val < 0.35:
        tier = "soft_or_deflected"
        speed_factor = 0.88
        gk_fake = True if "gk_fake_side_step" not in getattr(event, "model_fields_set", set()) else bool(event.gk_fake_side_step)
    else:
        tier = "standard"
        speed_factor = 1.0
        gk_fake = bool(event.gk_fake_side_step)

    metrics = {
        "xg": round(xg_val, 3) if xg_val is not None else None,
        "xgot": round(xgot_val, 3) if xgot_val is not None else None,
        "xgot_delta": delta,
        "shot_quality_tier": tier,
    }
    return metrics, speed_factor, gk_fake


def resolve_goal_target_with_diagnostics(
    event: MatchEventPayload,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[str], Dict[str, Any]]:
    """
    Ermittelt die Torecke entlang der Prioritätskette:
      1. Exakte goal_mouth_y / goal_mouth_z Koordinaten
      2. Explizites `target` / `finish_target`
      3. EN/DE Text-Parser aus `ticker_text` + `description`
      4. Bisheriger `end_y`/Posten-Default-Fallback

    Gibt `(chosen_target, ingest_warnings, goal_mouth_meta)` zurück.
    """
    cfg = config or load_event_mapping_config()
    thresh = cfg.get("goal_target_thresholds", {})
    high_z = float(thresh.get("high_z_meters", 1.45))
    tol_y = float(thresh.get("center_y_tolerance_meters", 1.25))
    slots = thresh.get("slots", {})

    # 1. Kandidat aus goal_mouth_y / goal_mouth_z
    coord_target: Optional[str] = None
    goal_mouth_meta: Dict[str, Any] = {}
    if event.goal_mouth_y is not None:
        is_high = (float(event.goal_mouth_z) >= high_z) if event.goal_mouth_z is not None else False
        center_ref = 40.0 if event.coord_system == "statsbomb_120_80" else (0.0 if event.coord_system == "logical_meters" else 50.0)
        half_span = 4.0 if event.coord_system == "statsbomb_120_80" else (3.66 if event.coord_system == "logical_meters" else 5.0)
        diff_y = float(event.goal_mouth_y) - center_ref
        norm_y = max(0.0, min(1.0, (diff_y + half_span) / (2.0 * half_span)))
        goal_mouth_meta["goal_mouth_norm_y"] = round(norm_y, 3)
        if event.goal_mouth_z is not None:
            goal_mouth_meta["goal_mouth_norm_z"] = round(max(0.0, min(1.0, float(event.goal_mouth_z) / 2.44)), 3)

        if event.coord_system == "logical_meters":
            eff_tol = tol_y
        elif event.coord_system == "statsbomb_120_80":
            eff_tol = tol_y / 0.9144
        else:
            eff_tol = (tol_y / 68.0) * 100.0

        if abs(diff_y) <= eff_tol:
            side = "center"
        elif diff_y < 0:
            side = "left"
        else:
            side = "right"

        if is_high:
            coord_target = slots.get("top_left", "goal_left_corner") if side == "left" else (
                slots.get("top_right", "goal_right_corner") if side == "right" else slots.get("top_center", "goal_middle_high")
            )
        else:
            coord_target = slots.get("bottom_left", "goal_left_down") if side == "left" else (
                slots.get("bottom_right", "goal_right_down") if side == "right" else slots.get("bottom_center", "goal_middle")
            )

    # 2. Kandidat aus explizitem target / finish_target
    explicit_target: Optional[str] = getattr(event, "target", None) or getattr(event, "finish_target", None)

    # 3. Kandidat aus Text-Parser (ticker_text + description)
    combined_text = " ".join(
        p for p in (getattr(event, "ticker_text", None), getattr(event, "description", None)) if p
    ).strip()
    text_target: Optional[str] = _parse_goal_target_from_text(combined_text)

    # Prioritätsentscheidung
    if coord_target is not None:
        chosen_target = coord_target
        winner_label = "goal_mouth_coords"
    elif explicit_target is not None:
        chosen_target = explicit_target
        winner_label = "explicit_target"
    elif text_target is not None:
        chosen_target = text_target
        winner_label = "text_parser"
    elif event.outcome in ("post", "woodwork"):
        chosen_target = "goal_left_corner" if (event.end_y or 50.0) >= 50.0 else "goal_right_corner"
        winner_label = "post_fallback"
    else:
        ey = event.end_y if event.end_y is not None else event.start_y
        center_y = 40.0 if event.coord_system == "statsbomb_120_80" else (0.0 if event.coord_system == "logical_meters" else 50.0)
        dy = ey - center_y
        if abs(dy) < 3.0:
            chosen_target = "goal_middle"
        elif dy < 0:
            chosen_target = "goal_left_corner"
        else:
            chosen_target = "goal_right_corner"
        winner_label = "end_y_fallback"

    # Konflikt-Check zwischen vorhandenen Quellen (goal_mouth_coords > explicit_target > text_parser)
    warnings: List[str] = []
    sources: List[Tuple[str, str]] = []
    if coord_target is not None:
        sources.append(("goal_mouth_coords", coord_target))
    if explicit_target is not None:
        sources.append(("explicit_target", explicit_target))
    if text_target is not None:
        sources.append(("text_parser", text_target))

    for i in range(len(sources)):
        name_a, val_a = sources[i]
        for j in range(i + 1, len(sources)):
            name_b, val_b = sources[j]
            if val_a != val_b:
                warnings.append(
                    f"Ziel-Konflikt zwischen {name_a} ('{val_a}') und {name_b} ('{val_b}'); "
                    f"Priorität '{winner_label}' -> '{chosen_target}' aktiv."
                )

    return chosen_target, warnings, goal_mouth_meta


def resolve_goal_target_from_event(
    event: MatchEventPayload,
    config: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Maps goal_mouth_y and goal_mouth_z (or explicit target / text parser / end_y fallback)
    to OverTurbo target anchors.
    """
    chosen, _, _ = resolve_goal_target_with_diagnostics(event, config)
    return chosen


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
    original_home_team = normalize_club_id(event.home_team, root) or str(event.home_team or "")
    original_away_team = normalize_club_id(event.away_team, root) or str(event.away_team or "")
    event = _normalize_event_fallbacks(event, root)

    # 1. Pitch Coordinates & Orientation (Weg A: Automatische TV-Broadcast-Parität)
    is_home_attacker = (event.attacking_team == event.home_team) if event.attacking_team else True
    is_explicit_front = event.view in ("front_view", "front", "home_goal_view")

    if event.run_mode == "test_mode":
        # Test mode uses one canonical attacking direction: left-to-right,
        # always attacking the right-hand goal.
        target_goal_side = "away"
    elif event.target_goal_side in ("home", "away") and not is_explicit_front:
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
    target_slot, target_warnings, goal_mouth_meta = resolve_goal_target_with_diagnostics(event, cfg)
    is_goal = (event.outcome == "goal")

    if event.end_x is not None and event.end_y is not None:
        end_lx, end_ly = map_coordinates_to_logical(event.end_x, event.end_y, event.coord_system, cfg, target_goal_side=target_goal_side)
    else:
        end_lx = round(lx + step_dir * 15.0, 2)
        end_ly = round(ly * 0.7, 2)

    # 2. Actors & Teams
    atk_team = event.attacking_team or event.home_team
    def_team = event.defending_team or event.away_team
    if event.run_mode == "test_mode":
        shooter = event.second_shooter_id or event.rebound_shooter_id or event.shooter_id or "kane"
        passer = event.passer_id or "musiala"
        receiver = event.receiver_id or event.target_player_id or shooter
        gk = event.goalkeeper_id or "bredlow"
        defender = event.defender_id or "stark"
    else:
        atk_team_norm = normalize_club_id(atk_team, root) or str(atk_team or "")
        def_team_norm = normalize_club_id(def_team, root) or str(def_team or "")
        atk_pool = _discover_ready_team_players(atk_team_norm, root)
        def_pool = _discover_ready_team_players(def_team_norm, root)
        atk_out = atk_pool.get("outfield") or []
        def_out = def_pool.get("outfield") or []
        def_gks = def_pool.get("gk") or def_pool.get("gks") or []

        shooter = event.second_shooter_id or event.rebound_shooter_id or event.shooter_id
        if not shooter:
            shooter = atk_out[0] if atk_out else "player_1"
        passer = event.passer_id
        if not passer:
            non_sh = [p for p in atk_out if p != shooter]
            passer = non_sh[0] if non_sh else (atk_out[0] if atk_out else shooter)
        receiver = event.receiver_id or event.target_player_id or shooter
        gk = event.goalkeeper_id
        if not gk:
            gk = def_gks[0] if def_gks else "gk_1"
        defender = event.defender_id
        if not defender:
            defender = def_out[0] if def_out else "defender_1"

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
    combined_text = " ".join(
        p for p in (getattr(event, "ticker_text", None), getattr(event, "description", None)) if p
    ).strip()
    ticker_hints = _extract_german_ticker_hints(combined_text)
    mod = str(event.shot_modifier or ticker_hints.get("shot_modifier") or "").lower()
    ev_type = str(event.event_type or "").lower()
    eff_play_pattern = event.play_pattern
    if ("play_pattern" not in getattr(event, "model_fields_set", set()) or not eff_play_pattern) and ticker_hints.get("play_pattern"):
        eff_play_pattern = ticker_hints["play_pattern"]
    pattern = str(eff_play_pattern or "").lower()
    eff_body_part = event.body_part or ticker_hints.get("body_part")
    if "body_part" not in getattr(event, "model_fields_set", set()) and ticker_hints.get("body_part"):
        eff_body_part = ticker_hints["body_part"]
    eff_finish_type = str(event.finish_type or ticker_hints.get("finish_type") or "").strip().lower()
    if eff_body_part == "right_foot":
        foot = "right"
    elif eff_body_part == "left_foot":
        foot = "left"

    shot_metrics, shot_speed_factor, eff_gk_fake_side_step = _compute_shot_metrics(event)
    if goal_mouth_meta:
        shot_metrics.update(goal_mouth_meta)

    if event.view and event.view not in ("auto", ""):
        chosen_view = event.view
    else:
        chosen_view = select_optimal_camera_view(event.start_x, event.start_y, event.coord_system, ev_type, cfg, target_goal_side=target_goal_side)

    # Test mode uses one canonical physical side: side_view_away (right goal).
    if event.run_mode == "test_mode" and str(chosen_view).lower() in (
        "side_view", "side", "tv", "side_view_home", "side_view_away",
    ):
        chosen_view = "side_view_away"
    elif event.run_mode == "test_mode" and str(chosen_view).lower() in (
        "front_view", "front", "front_view_home", "front_view_away",
        "front_view:home", "front_view:away",
    ):
        chosen_view = "front_view"
    # Weg A: Normalisiere generische Ansichten ('side_view') auf die echte TV-Halbzeitseite
    elif chosen_view in ("side_view", "side", "tv"):
        chosen_view = "side_view_away" if target_goal_side == "away" else "side_view_home"
    elif chosen_view in ("front_view", "front"):
        chosen_view = "front_view"

    # Optional Match Scoreboard / Creator Brand Tag
    match_ctx: Optional[MatchContext] = None
    extra_meta: Dict[str, Any] = {}
    has_test_team_remap = (
        event.run_mode == "test_mode"
        and (
            (original_home_team and original_home_team != event.home_team)
            or (original_away_team and original_away_team != event.away_team)
        )
    )
    if event.score_home is not None or event.score_away is not None or event.minute is not None or has_test_team_remap:
        _sh = int(event.score_home or 0)
        _sa = int(event.score_away or 0)
        _min_raw = str(event.minute or "45").strip()
        _time_str = _min_raw if (":" in _min_raw or "'" in _min_raw) else f"{_min_raw}:00"
        match_ctx = MatchContext(
            home_team=original_home_team,
            away_team=original_away_team,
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
    extra_meta["run_mode"] = event.run_mode
    if eff_play_pattern:
        extra_meta["play_pattern"] = str(eff_play_pattern)
    extra_meta["celebration_closeup"] = bool(event.celebration_closeup)
    extra_meta["celebration_transition"] = str(event.celebration_transition or "wipe")
    extra_meta["ingest_warnings"] = list(target_warnings)
    extra_meta["shot_metrics"] = shot_metrics
    extra_meta["shot_speed_factor"] = shot_speed_factor
    extra_meta["gk_fake_side_step"] = eff_gk_fake_side_step

    is_rebound_seq = bool(
        event.is_rebound
        or event.initial_shot_outcome
        or mod in ("rebound_post", "rebound_gk", "rebound_fumble")
        or ticker_hints.get("is_rebound", False)
    )

    # ── CASE A: PENALTY PLAYBOOK ──────────────────────────────────────────────
    is_penalty = (
        ev_type == "penalty"
        or pattern == "penalty"
        or mod == "panenka"
    )

    if is_penalty:
        is_panenka = (mod == "panenka")
        if is_rebound_seq:
            first_shooter = event.initial_shooter_id or shooter
            is_same_player = (str(first_shooter).lower() == str(shooter).lower())
            init_bp = str(event.initial_body_part or eff_body_part or "right_foot").lower()
            init_foot = "left" if init_bp == "left_foot" else ("right" if init_bp == "right_foot" else "auto")
            fu_action = "header" if eff_body_part == "head" else "volley"
            init_tgt = event.initial_target or target_slot
            pb = PenaltyPlaybook(
                playbook_type="penalty",
                view=chosen_view if chosen_view else "front_view",
                goal_side=target_goal_side,
                is_away_goal=(target_goal_side == "away"),
                ball_trajectory="panenka" if is_panenka else "power",
                shot_style="panenka" if is_panenka else "power",
                target=init_tgt,
                shooter_foot=init_foot,
                is_goal=False,
                gk_behavior="block",
                block_direction="ins_feld",
                has_followup=True,
                followup_actor="shooter" if is_same_player else "attacker",
                followup_player="" if is_same_player else shooter,
                followup_action=fu_action,
                followup_target=target_slot,
                cast=PenaltyCast(shooter=first_shooter, gk=gk),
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
        else:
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
                gk_dive=ticker_hints.get("gk_dive", "auto") if is_goal else "correct",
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
        corner_box_striker = (event.initial_shooter_id or shooter) if is_corner_rebound else shooter
        corner_kicker = _ensure_distinct_corner_kicker(passer, corner_box_striker, gk, atk_team, root)
        short_rec = (
            _select_short_corner_receiver(atk_team, corner_kicker, shooter, gk, root)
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
                    kicker=corner_kicker,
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

        if eff_finish_type in ("finesse", "power", "header", "volley", "scissor_kick", "overhead_kick", "bicycle_kick"):
            finish_type = eff_finish_type
        elif eff_body_part == "head":
            finish_type = "header"
        elif is_short:
            finish_type = "finesse"
        else:
            finish_type = "volley"

        short_variant = "short_cross"
        _ticker_l = str(getattr(event, "ticker_text", "") or "").lower()
        if is_short and (
            finish_type in ("finesse", "power", "volley")
            or any(k in _ticker_l for k in ("nach innen", "schlenzt", "strafraumkante", "zieht", "schließt", "hämmert"))
        ):
            short_variant = "short_cut_inside"
            if shooter and shooter != corner_kicker:
                short_rec = shooter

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
            short_variant=short_variant,
            short_receiver=short_rec,
            corner_anchor_target=corner_target,
            corner_side=corner_side,
            finish_type=finish_type,
            striker_foot=foot if foot in ("left", "right") else "right",
            target=target_slot,
            is_goal=is_goal,
            gk_behavior="block" if is_goal else "catch",
            cast=CornerCast(kicker=corner_kicker, striker=shooter, gk=gk, short_receiver=short_rec),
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
        goal_x_fk = 52.5 if target_goal_side == "away" else -52.5
        fk_dist = round(max(12.0, min(42.0, math.hypot(abs(lx - goal_x_fk), ly))), 2)
        is_cross_fk = bool(
            (not is_layoff)
            and (not is_rebound_seq)
            and (
                mod == "cross"
                or eff_body_part == "head"
                or eff_finish_type == "header"
                or (fk_dist >= 28.0 and event.passer_id and event.passer_id != shooter)
            )
        )
        # Mauergröße plausibel nach Distanz & Typ (4 bei 18-26m direkt, 2 bei >28m/Flanke, 3 sonst)
        if is_cross_fk or fk_dist > 28.0:
            wall_cnt = 2
        elif fk_dist <= 26.0:
            wall_cnt = 4
        else:
            wall_cnt = 3

        fk_passer = (
            _ensure_distinct_corner_kicker(passer, shooter, gk, atk_team, root)
            if (is_cross_fk or is_layoff)
            else passer
        )
        first_fk_shooter = (
            (event.initial_shooter_id or shooter)
            if is_rebound_seq
            else (fk_passer if is_cross_fk else shooter)
        )
        wall_players = _select_wall_players(
            def_team=def_team,
            preferred_defender=defender,
            exclude_ids={first_fk_shooter, shooter, fk_passer, gk},
            project_root=root,
            count=wall_cnt,
        )

        if is_rebound_seq:
            is_same_player = (str(first_fk_shooter).lower() == str(shooter).lower())
            init_bp = str(event.initial_body_part or eff_body_part or "right_foot").lower()
            init_foot = "left" if init_bp == "left_foot" else ("right" if init_bp == "right_foot" else "auto")
            fu_action = "header" if eff_body_part == "head" else "volley"
            init_tgt = event.initial_target or target_slot
            pb = FreekickPlaybook(
                playbook_type="freekick",
                view=chosen_view if chosen_view else "front_view",
                goal_side=target_goal_side,
                is_away_goal=(target_goal_side == "away"),
                delivery_type="direct_shot",
                spot_pos=[round(float(lx), 2), round(float(ly), 2)],
                distance=fk_dist,
                ball_trajectory="power",
                target=init_tgt,
                shooter_foot=init_foot,
                is_goal=False,
                gk_behavior="block",
                block_direction="ins_feld",
                has_followup=True,
                followup_actor="shooter" if is_same_player else "attacker",
                followup_player="" if is_same_player else shooter,
                followup_action=fu_action,
                followup_target=target_slot,
                cast=FreekickCast(
                    shooter=first_fk_shooter,
                    striker=shooter,
                    passer=passer,
                    gk=gk,
                    wall=wall_players,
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
        elif is_cross_fk:
            fk_fin = "header" if (eff_body_part == "head" or eff_finish_type == "header") else "volley"
            cross_anchor = None
            if event.end_x is not None and event.end_y is not None and end_lx is not None and end_ly is not None:
                cross_anchor = {"x": round(float(end_lx), 2), "y": round(float(end_ly), 2)}
            pb = FreekickPlaybook(
                playbook_type="freekick",
                view=chosen_view if chosen_view else "front_view",
                goal_side=target_goal_side,
                is_away_goal=(target_goal_side == "away"),
                delivery_type="cross",
                finish_type=fk_fin,
                spot_pos=[round(float(lx), 2), round(float(ly), 2)],
                freekick_cross_anchor_target=cross_anchor,
                distance=fk_dist,
                ball_trajectory="curveshoot",
                target=target_slot,
                shooter_foot="right",
                striker_foot=foot if foot in ("left", "right") else "right",
                is_goal=is_goal,
                gk_behavior="block" if is_goal else "catch",
                cast=FreekickCast(
                    shooter=fk_passer,
                    striker=shooter,
                    passer=fk_passer,
                    gk=gk,
                    wall=wall_players,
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
        else:
            traj = "power" if is_layoff else ("chip" if mod in ("chip", "lob") else "curveshoot")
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
                cast=FreekickCast(shooter=shooter, striker=shooter, passer=fk_passer, gk=gk, wall=wall_players),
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
    is_through_ball = (
        mod == "through_ball"
        or ev_type == "pass"
        or (
            pattern == "from_counter"
            and passer
            and passer != shooter
        )
    )
    _fields_set = getattr(event, "model_fields_set", set())
    has_explicit_end_pos = (
        event.end_x is not None
        and event.end_y is not None
        and "end_x" in _fields_set
        and "end_y" in _fields_set
    )
    has_distinct_pass_vec = bool(
        has_explicit_end_pos
        and end_lx is not None
        and end_ly is not None
        and math.hypot(float(end_lx) - float(lx), float(end_ly) - float(ly)) >= 2.5
    )
    is_assisted_open_play = bool(
        passer
        and passer != shooter
        and (
            mod in ("pass", "cross", "cutback", "square_pass", "lob", "chip")
            or has_distinct_pass_vec
        )
    )
    is_header_open_play = bool(
        eff_body_part == "head"
        or eff_finish_type in ("header", "flying_header")
    )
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

        rebound_shooter = event.rebound_shooter_id or event.second_shooter_id or shooter

        # Step 2: Aktiver Einlauf zum Abpraller (bei Same-Player direkt vom 1. Schuss-Punkt!)
        if init_shooter == rebound_shooter:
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
            actor=rebound_shooter,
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
            actor=rebound_shooter,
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
            action_override="slide_tackle",
            tackle_style="slide",
            victim_behavior="ground_freeze",
            outcome="won",
            duration=1.4,
        ))
    elif is_through_ball or is_assisted_open_play:
        is_counter_shot = (
            ev_type == "shot"
            and pattern == "from_counter"
            and mod != "through_ball"
        )
        if is_counter_shot:
            # Bei einem Konter-Torschuss-Event (event_type="shot", play_pattern="from_counter") ist (lx, ly)
            # die finale Abschlusspoition; der Passgeber startet dahinter in der Halbspur Richtung Tor (+step_dir).
            finish_lx = round(float(lx), 2)
            finish_ly = round(float(ly), 2)
            pass_origin_lx = round(max(-48.0, min(48.0, finish_lx - step_dir * 12.0)), 2)
            lat_offset = -7.0 if finish_ly >= 0.0 else 7.0
            pass_origin_ly = round(max(-24.0, min(24.0, finish_ly + lat_offset)), 2)
            carry_start_lx = round(max(-50.5, min(50.5, pass_origin_lx - step_dir * 5.5)), 2)
            carry_start_ly = pass_origin_ly
            rec_start_lx = round(max(-48.5, min(48.5, finish_lx - step_dir * 4.5)), 2)
            rec_start_ly = round(max(-20.0, min(20.0, finish_ly - (1.8 if lat_offset > 0 else -1.8))), 2)

            steps.append(PlayStep(
                step_type="carry",
                actor=passer,
                start_pos=[carry_start_lx, carry_start_ly],
                target_pos=[pass_origin_lx, pass_origin_ly],
                duration=0.8,
            ))
            steps.append(PlayStep(
                step_type="pass",
                actor=passer,
                secondary_actor=receiver,
                pass_style="through_ball",
                receiver_action="fast_run",
                receiver_start_pos=[rec_start_lx, rec_start_ly],
                start_pos=[pass_origin_lx, pass_origin_ly],
                target_pos=[finish_lx, finish_ly],
                flight_dur=0.65,
            ))
            eff_end_lx, eff_end_ly = finish_lx, finish_ly
        else:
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
            # Harter Strafraum-/Fünfer-Clamp vor dem Torwart (>= 8.0 m vor Torlinie bei Konter/Steilpass)
            if abs(goal_x_tb - eff_end_lx) < 8.0:
                eff_end_lx = round(goal_x_tb - step_dir * 8.0, 2)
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
                if step_dir * (eff_end_lx - rec_start_lx) < 2.0:
                    rec_start_lx = round(eff_end_lx - step_dir * 2.5, 2)
                rec_start_ly = round(ly * 0.4, 2)

            pass_style_val = (
                "cross"
                if (mod == "cross" or is_header_open_play)
                else ("through_ball" if (mod == "through_ball" or pattern == "from_counter") else "flat")
            )
            pass_flight_dur = 0.78 if pass_style_val == "cross" else 0.65
            steps.append(PlayStep(
                step_type="pass",
                actor=passer,
                secondary_actor=receiver,
                pass_style=pass_style_val,
                receiver_action="fast_run",
                receiver_start_pos=[rec_start_lx, rec_start_ly],
                start_pos=[lx, ly],
                target_pos=[eff_end_lx, eff_end_ly],
                flight_dur=pass_flight_dur,
            ))
        # Step 3: Finish on goal
        is_chip = (mod in ("chip", "lob") or getattr(event, "finish_type", None) in ("chip", "lob"))
        f_type_val = "header" if is_header_open_play else ("chip" if is_chip else (eff_finish_type or "power"))
        gk_beh_val = getattr(event, "gk_behavior", None) or ("rush_out" if is_chip else "stay_on_line")
        finish_act, finish_foot_val = _resolve_open_play_finish_action(
            eff_body_part, is_chip, atk_team, shooter, root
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
            actor=receiver,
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
        f_type_val = "header" if is_header_open_play else ("chip" if is_chip else (eff_finish_type or "power"))
        gk_beh_val = getattr(event, "gk_behavior", None) or ("rush_out" if is_chip else "stay_on_line")
        finish_act, finish_foot_val = _resolve_open_play_finish_action(
            eff_body_part, is_chip, atk_team, shooter, root
        )
        is_assist_shot = (
            (mod in ("pass", "through_ball", "cross") or bool(event.passer_id and event.passer_id != event.shooter_id))
            and end_lx is not None
            and end_ly is not None
            and abs(float(end_lx)) < 51.0
        )
        shot_lx = float(end_lx) if is_assist_shot else lx
        shot_ly = float(end_ly) if is_assist_shot else ly
        goal_x_op = -52.5 if target_goal_side == "home" else 52.5
        if abs(goal_x_op - shot_lx) < 8.0 and abs(shot_ly) <= 14.0:
            shot_lx = round(goal_x_op - step_dir * 8.0, 2)
        steps.append(PlayStep(
            step_type="carry",
            actor=shooter,
            start_pos=[round(max(-50.5, min(50.5, shot_lx - step_dir * 6.0)), 2), shot_ly],
            target_pos=[shot_lx, shot_ly],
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
            start_pos=[shot_lx, shot_ly],
            duration=1.8,
        ))

    _valid_op_finishes = {
        "finesse", "power", "volley", "header", "chip", "lob",
        "lob_finish", "receive", "flying_header", "scissor_kick", "tap_in",
    }
    _last_fin_step = next((s.finish_type for s in reversed(steps) if s.step_type == "finish" and s.finish_type), None)
    _op_finish_type = (
        "header" if is_header_open_play
        else (_last_fin_step if _last_fin_step in _valid_op_finishes else "finesse")
    )
    open_play_pb = OpenPlayPlaybook(
        playbook_type="open_play",
        finish_type=_op_finish_type,
        view=chosen_view if chosen_view else "side_view",
        goal_side=target_goal_side,
        is_away_goal=(target_goal_side == "away"),
        use_eight_way=True,
        steps=steps,
        is_goal=is_goal,
        target=target_slot if target_slot in {
            "goal_left_corner",
            "goal_right_corner",
            "goal_middle",
            "goal_left_down",
            "goal_right_down",
            "goal_middle_high",
        } else "goal_left_corner",
        cast=OpenPlayCast(
            passer=passer,
            striker=shooter,
            gk=gk,
            defender=defender,
            attacker=receiver,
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
    if chosen_view == "front_to_closeup_to_goal_replay":
        pb_dict["view"] = "front_view"
        pb_dict["view_id"] = "front_view"
        pb_dict["replay_view"] = chosen_view
        pb_dict["replay_mode"] = chosen_view

    pb_dict["shooter_id"] = event.shooter_id
    pb_dict["passer_id"] = event.passer_id
    pb_dict["receiver_id"] = event.receiver_id or event.target_player_id
    pb_dict["target_player_id"] = event.target_player_id
    pb_dict["attacking_players"] = event.attacking_players
    pb_dict["goalkeeper_id"] = event.goalkeeper_id
    pb_dict["defender_id"] = event.defender_id
    pb_dict["initial_shooter_id"] = event.initial_shooter_id
    pb_dict["second_shooter_id"] = event.second_shooter_id
    pb_dict["rebound_shooter_id"] = event.rebound_shooter_id
    _combined_txt_dir = " ".join(p for p in (getattr(event, "ticker_text", None), getattr(event, "description", None)) if p).strip()
    _dir_hints = _extract_german_ticker_hints(_combined_txt_dir)
    if "body_part" not in getattr(event, "model_fields_set", set()) and _dir_hints.get("body_part"):
        pb_dict["body_part"] = _dir_hints["body_part"]
    else:
        pb_dict["body_part"] = event.body_part
    pb_dict["raw_finish_type"] = event.finish_type
    if "gk_fake_side_step" in pb_dict:
        pb_dict["gk_fake_side_step"] = bool(pb_dict["gk_fake_side_step"])
    else:
        pb_dict["gk_fake_side_step"] = event.gk_fake_side_step
    pb_dict["gk_speculate_side"] = event.gk_speculate_side
    if isinstance(event.provenance, dict) and event.provenance:
        meta = pb_dict.setdefault("meta", {})
        if isinstance(meta, dict):
            meta["provenance"] = dict(event.provenance)

    # 0. Match GK kit to actually cached Ready-Pool GK kit (e.g. 'gk_home' when 'gk_away' isn't pre-rendered)
    try:
        home_team_id = str(pb_dict.get("home_team") or event.home_team or "").strip()
        away_team_id = str(pb_dict.get("away_team") or event.away_team or "").strip()
        def_team_id = str(pb_dict.get("defending_team") or away_team_id or "").strip()
        cast_gk = str((pb_dict.get("cast") or {}).get("gk") or "").strip()

        def _pick_cached_gk_kit(team_id: str, preferred_kit: str, gk_pid: str = "") -> str:
            if not team_id:
                return preferred_kit
            pool = _discover_ready_team_players(team_id, project_root)
            gk_kits = pool.get("gk_kits") or {}
            if gk_pid and gk_pid in gk_kits:
                return str(gk_kits[gk_pid])
            if gk_kits:
                vals = list(gk_kits.values())
                if preferred_kit in vals:
                    return preferred_kit
                return str(vals[0])
            return preferred_kit

        pb_dict["home_gk_kit"] = _pick_cached_gk_kit(
            home_team_id,
            str(pb_dict.get("home_gk_kit") or "gk_home"),
            cast_gk if def_team_id == home_team_id else "",
        )
        pb_dict["away_gk_kit"] = _pick_cached_gk_kit(
            away_team_id,
            str(pb_dict.get("away_gk_kit") or "gk_away"),
            cast_gk if def_team_id == away_team_id else "",
        )
        pb_dict["gk_kit"] = (
            pb_dict["home_gk_kit"] if def_team_id == home_team_id else pb_dict["away_gk_kit"]
        )
    except Exception:
        pass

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
