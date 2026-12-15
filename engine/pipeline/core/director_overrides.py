"""
5-Regler-Regiepult für eingehende Live-Tor-Entwürfe (`Inbox-Entwurf`).
Überschreibt automatische Sportmonks-/Ingest-Felder deterministisch und sauber,
damit der Operator komplexe Szenen (z. B. langer Freistoß -> Kopfball-Ablage -> Volley)
in < 10 Sekunden steuern kann.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook


TARGET_GRID_MAP: Dict[str, Tuple[str, float, float]] = {
    "top_left": ("goal_left_corner", 22.0, 2.05),
    "top_center": ("goal_middle_high", 50.0, 1.88),
    "top_right": ("goal_right_corner", 78.0, 2.05),
    "bottom_left": ("goal_left_down", 22.0, 0.55),
    "bottom_center": ("goal_middle", 50.0, 0.55),
    "bottom_right": ("goal_right_down", 78.0, 0.55),
}


class DirectorOverrideRequest(BaseModel):
    # 1. Szenen-Ursprung
    scene_origin: Literal[
        "open_play",
        "long_freekick_layoff",
        "counter",
        "corner",
        "direct_freekick",
        "penalty",
        "rebound",
        "own_goal",
    ] = "open_play"
    # 2. Vorlage & Seite
    assist_type: Literal[
        "solo",
        "flat_pass",
        "through_ball",
        "high_cross",
        "header_layoff",
        "rebound_deflect",
    ] = "solo"
    assist_side: Literal["left", "center", "right"] = "center"
    passer_id: Optional[str] = None
    # 3. Abschluss-Art
    finish_type: Literal["finesse", "power", "volley", "header", "tap_in"] = "finesse"
    # 4. 3x2 Tor-Zielraster
    target_grid: Literal[
        "top_left",
        "top_center",
        "top_right",
        "bottom_left",
        "bottom_center",
        "bottom_right",
    ] = "top_right"
    # 5. Kommentator-Regiehinweis & Energie-Tag
    commentary_note: str = Field(default="", max_length=240)
    commentary_energy: Literal["standard", "traumtor", "last_minute"] = "standard"


def apply_director_overrides(
    base_event: Dict[str, Any],
    overrides: DirectorOverrideRequest,
    fixture_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Wendet die 5 Regiepult-Steuerungen auf ein Basis-`event_payload`-Dict an und
    übernimmt optional Trikotsatz/Spielstand aus der Spieltags-SSOT (`fixture_ctx`).
    """
    ev = dict(base_event or {})

    # Spieltags-SSOT zuerst als Basis anwenden (Trikotsatz & chronologischer Spielstand)
    if fixture_ctx:
        if fixture_ctx.get("home_club"):
            ev.setdefault("home_team", fixture_ctx["home_club"])
        if fixture_ctx.get("away_club"):
            ev.setdefault("away_team", fixture_ctx["away_club"])
        if fixture_ctx.get("home_kit"):
            ev["home_kit"] = fixture_ctx["home_kit"]
        if fixture_ctx.get("away_kit"):
            ev["away_kit"] = fixture_ctx["away_kit"]
        if fixture_ctx.get("score_home") is not None and "score_home" not in base_event:
            ev["score_home"] = int(fixture_ctx["score_home"])
        if fixture_ctx.get("score_away") is not None and "score_away" not in base_event:
            ev["score_away"] = int(fixture_ctx["score_away"])

    # 1. Szenen-Ursprung
    origin = overrides.scene_origin
    ev["is_rebound"] = False
    ev["is_own_goal"] = False

    if origin == "open_play":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
    elif origin == "long_freekick_layoff":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "from_free_kick"
    elif origin == "counter":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "from_counter"
    elif origin == "corner":
        ev["event_type"] = "corner"
        ev["play_pattern"] = "from_corner"
        ev["corner_side"] = "left" if overrides.assist_side == "left" else "right"
    elif origin == "direct_freekick":
        ev["event_type"] = "freekick"
        ev["play_pattern"] = "from_free_kick"
    elif origin == "penalty":
        ev["event_type"] = "penalty"
        ev["play_pattern"] = "penalty"
    elif origin == "rebound":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
        ev["is_rebound"] = True
        ev.setdefault("initial_shot_outcome", "gk_block")
    elif origin == "own_goal":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
        ev["is_own_goal"] = True

    # 2. Vorlage & Seite
    side_y_map = {"left": 18.0, "center": 50.0, "right": 82.0}
    layoff_y_map = {"left": 32.0, "center": 50.0, "right": 68.0}
    side = overrides.assist_side
    atype = overrides.assist_type

    if overrides.passer_id:
        ev["passer_id"] = str(overrides.passer_id).strip().lower()

    if atype == "solo":
        ev["passer_id"] = None
        if ev.get("event_type") == "open_play":
            ev["shot_modifier"] = None
    elif atype == "flat_pass":
        ev["shot_modifier"] = "pass"
        ev["start_x"] = 78.0
        ev["start_y"] = layoff_y_map[side]
        ev["end_x"] = 88.0
        ev["end_y"] = 50.0
    elif atype == "through_ball":
        ev["shot_modifier"] = "through_ball"
        ev["start_x"] = 66.0
        ev["start_y"] = layoff_y_map[side]
        ev["end_x"] = 86.0
        ev["end_y"] = 50.0
    elif atype == "high_cross":
        ev["shot_modifier"] = "cross"
        ev["start_x"] = 82.0
        ev["start_y"] = side_y_map[side]
        ev["end_x"] = 90.0
        ev["end_y"] = 50.0
    elif atype == "header_layoff":
        # Hoher Ablage-Ball auf Brust-/Kniehöhe (ideal für Volley / Dropkick)
        ev["shot_modifier"] = "cross"
        ev["start_x"] = 81.0
        ev["start_y"] = layoff_y_map[side]
        ev["end_x"] = 88.5
        ev["end_y"] = 50.0
    elif atype == "rebound_deflect":
        ev["is_rebound"] = True
        ev["initial_shot_outcome"] = ev.get("initial_shot_outcome") or "gk_block"
        ev["shot_modifier"] = "rebound"

    # 3. Abschluss-Art
    ft = overrides.finish_type
    ev["finish_type"] = ft
    if ft == "header":
        ev["body_part"] = "head"
    elif ev.get("body_part") == "head":
        ev["body_part"] = "right_foot"

    # 4. 3x2 Tor-Zielraster
    tgt_slot, gm_y, gm_z = TARGET_GRID_MAP[overrides.target_grid]
    ev["target"] = tgt_slot
    ev["finish_target"] = tgt_slot
    ev["goal_mouth_y"] = gm_y
    ev["goal_mouth_z"] = gm_z

    # 5. Kommentator-Regiehinweis & Energie-Tag (als Metadaten für CommentaryDirector)
    ev["_director_commentary_note"] = overrides.commentary_note.strip()
    ev["_director_commentary_energy"] = overrides.commentary_energy
    ev["_director_overrides"] = overrides.model_dump()
    return ev


def build_director_override_playbook(
    base_event: Dict[str, Any],
    overrides: DirectorOverrideRequest,
    fixture_ctx: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Erzeugt aus Basis-Event + 5 Regie-Overrides sowohl das aktualisierte `event_payload`
    als auch das fertige Playbook-Dict inkl. `match_context.commentary_note` / `commentary_energy`.
    """
    merged_ev = apply_director_overrides(base_event, overrides, fixture_ctx=fixture_ctx)
    note = str(merged_ev.pop("_director_commentary_note", "") or "")
    energy = str(merged_ev.pop("_director_commentary_energy", "standard") or "standard")
    raw_ov = merged_ev.pop("_director_overrides", overrides.model_dump())

    allowed = set(MatchEventPayload.model_fields.keys())
    clean_ev = {k: v for k, v in merged_ev.items() if k in allowed and v is not None}
    payload_obj = MatchEventPayload(**clean_ev)
    pb_dict = convert_match_event_to_playbook(payload_obj, project_root=project_root)

    if fixture_ctx:
        if fixture_ctx.get("home_gk_kit"):
            pb_dict["home_gk_kit"] = fixture_ctx["home_gk_kit"]
        if fixture_ctx.get("away_gk_kit"):
            pb_dict["away_gk_kit"] = fixture_ctx["away_gk_kit"]
        if fixture_ctx.get("stadium"):
            pb_dict.setdefault("match_context", {})["stadium"] = fixture_ctx["stadium"]

    mc = pb_dict.setdefault("match_context", {})
    if note:
        mc["commentary_note"] = note
        pb_dict["commentary_note"] = note
    mc["commentary_energy"] = energy
    pb_dict["commentary_energy"] = energy
    pb_dict["director_overrides"] = raw_ov
    if overrides.scene_origin == "own_goal":
        pb_dict["is_own_goal"] = True
        mc["is_own_goal"] = True

    return payload_obj.model_dump(mode="json"), pb_dict
