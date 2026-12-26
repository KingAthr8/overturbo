"""
5-Regler-Regiepult für eingehende Live-Tor-Entwürfe (`Inbox-Entwurf`).
Überschreibt automatische Sportmonks-/Ingest-Felder deterministisch und sauber,
damit der Operator komplexe Szenen (z. B. langer Freistoß -> Kopfball-Ablage -> Volley)
in < 10 Sekunden steuern kann.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from .action_library import get_front_cam_celebrations
from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook

VALID_CELEBRATION_STYLES: Tuple[str, ...] = (
    "auto",
    *get_front_cam_celebrations(),
    "raise_arms",
)
CelebrationStyle = Literal.__getitem__(VALID_CELEBRATION_STYLES)


TARGET_GRID_MAP: Dict[str, Tuple[str, float, float]] = {
    "top_left": ("goal_left_corner", 22.0, 2.05),
    "top_center": ("goal_middle_high", 50.0, 1.88),
    "top_right": ("goal_right_corner", 78.0, 2.05),
    "bottom_left": ("goal_left_down", 22.0, 0.55),
    "bottom_center": ("goal_middle", 50.0, 0.55),
    "bottom_right": ("goal_right_down", 78.0, 0.55),
}


class DirectorOverrideRequest(BaseModel):
    # 1. Szenen-Ursprung / Multi-Step-Rezept
    scene_origin: Optional[Literal[
        "open_play",
        "solo_dribble",
        "through_ball_break",
        "cross_direct_finish",
        "double_pass",
        "long_freekick_layoff",
        "cross_header_post_rebound",
        "shot_gk_rebound",
        "counter",
        "corner",
        "direct_freekick",
        "penalty",
        "rebound",
        "own_goal",
    ]] = None
    # 2. Vorlage & Seite + Multi-Step-Rollen
    assist_type: Optional[Literal[
        "solo",
        "flat_pass",
        "through_ball",
        "high_cross",
        "header_layoff",
        "rebound_deflect",
    ]] = None
    assist_side: Optional[Literal["left", "center", "right"]] = None
    passer_id: Optional[str] = None
    first_shooter_id: Optional[str] = None
    layoff_player_id: Optional[str] = None
    shooter_id: Optional[str] = None
    # Optional: 1-Zeilen-Kurzformel (z. B. "flanke(21) -> kopfball(14, pfosten) -> nachschuss(27)")
    action_formula: str = Field(default="", max_length=240)
    # 3. Abschluss-Art
    finish_type: Optional[Literal["finesse", "power", "volley", "header", "tap_in"]] = None
    # 4. 3x2 Tor-Zielraster
    target_grid: Optional[Literal[
        "top_left",
        "top_center",
        "top_right",
        "bottom_left",
        "bottom_center",
        "bottom_right",
    ]] = None
    # 5. Kommentator-Regiehinweis & Energie-Tag + Act-2 Jubel-Stil
    commentary_note: str = Field(default="", max_length=240)
    commentary_energy: Optional[Literal["standard", "traumtor", "last_minute"]] = None
    celebration_style: Optional[CelebrationStyle] = None
    # 6. Optionale Schicht-1/2-Verteidiger-Matchups (rückwärtskompatibel, None = Auto/unverändert)
    defender_id: Optional[str] = None
    defender_mode: Optional[Literal[
        "auto",
        "tight_press",
        "chase_trailing",
        "lost_marker",
        "aerial_challenge",
        "block",
        "slide_tackle_miss",
        "slide_tackle_foul",
        "failed_clearance",
        "tackle_duel",
    ]] = None
    secondary_defender_id: Optional[str] = None
    secondary_defender_mode: Optional[Literal[
        "auto",
        "tight_press",
        "chase_trailing",
        "lost_marker",
        "aerial_challenge",
        "block",
        "slide_tackle_miss",
        "slide_tackle_foul",
    ]] = None


def _load_club_number_lookup(club_id: Optional[str], project_root: Optional[Path | str] = None) -> Dict[str, str]:
    """Lädt eine Map `{rückennummer_str -> player_id}` aus `config/players/<club>/*.json`."""
    out: Dict[str, str] = {}
    if not club_id:
        return out
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[3]
    pdir = root / "config" / "players" / str(club_id).strip().lower()
    if not pdir.is_dir():
        return out
    for jf in sorted(pdir.glob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8-sig"))
            pid = str(data.get("player_id") or data.get("id") or jf.stem).strip().lower()
            num = data.get("number")
            if num is not None and str(num).strip():
                out[str(int(num))] = pid
        except Exception:
            continue
    return out


def _resolve_formula_player(
    token: str,
    roster: Any,
    club_id: Optional[str] = None,
    project_root: Optional[Path | str] = None,
    exclude: Optional[set[str]] = None,
) -> Optional[str]:
    """Löst eine Rückennummer (z. B. '21') oder einen Namen/Slug (z. B. 'katic') gegen den gecachten Kader auf."""
    raw = str(token or "").strip().lower()
    if not raw:
        return None
    excl = exclude or set()

    # 1. Roster-Struktur normalisieren: akzeptiert List[str], List[dict], Dict[str, str|int]
    num_map: Dict[str, str] = {}
    name_pool: List[str] = []
    if isinstance(roster, dict):
        for k, v in roster.items():
            ks = str(k).strip().lower()
            vs = str(v).strip().lower()
            if ks.isdigit():
                num_map[ks] = vs
                if vs not in name_pool:
                    name_pool.append(vs)
            elif vs.isdigit():
                num_map[vs] = ks
                if ks not in name_pool:
                    name_pool.append(ks)
            else:
                if ks not in name_pool:
                    name_pool.append(ks)
                if vs and vs not in name_pool:
                    name_pool.append(vs)
    elif isinstance(roster, (list, tuple, set)):
        for entry in roster:
            if isinstance(entry, dict):
                pid = str(entry.get("player_id") or entry.get("id") or "").strip().lower()
                num = entry.get("number")
                if pid:
                    if pid not in name_pool:
                        name_pool.append(pid)
                    if num is not None and str(num).strip().isdigit():
                        num_map[str(int(num))] = pid
            elif isinstance(entry, str) and entry.strip():
                pid = entry.strip().lower()
                if pid not in name_pool:
                    name_pool.append(pid)

    # Ergänze Nummern aus config/players/<club>/ falls nicht im roster-Dict übergeben
    disk_nums = _load_club_number_lookup(club_id, project_root=project_root)
    for num_k, pid_v in disk_nums.items():
        if num_k not in num_map:
            num_map[num_k] = pid_v
        if pid_v not in name_pool:
            name_pool.append(pid_v)

    resolved: Optional[str] = None
    clean_num = raw.lstrip("#")
    if clean_num.isdigit():
        resolved = num_map.get(str(int(clean_num)))
    if not resolved:
        # Exakter Treffer oder Teilstring-Match (z. B. "becker" -> "vitalie_becker")
        if raw in name_pool:
            resolved = raw
        else:
            for cand in name_pool:
                if raw in cand or cand.endswith(f"_{raw}") or cand.startswith(f"{raw}_"):
                    resolved = cand
                    break

    if club_id:
        from pipeline.core.matchday_ssot import clamp_player_to_cached_roster
        return clamp_player_to_cached_roster(
            resolved or raw,
            club_id,
            is_gk=False,
            project_root=project_root,
            exclude=excl,
        )
    if resolved and resolved not in excl:
        return resolved
    for cand in name_pool:
        if cand not in excl:
            return cand
    return resolved or raw


def parse_action_formula(
    formula: str,
    roster: Any = None,
    club_id: Optional[str] = None,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Parst kompakte 1-Zeilen-Regieformeln in strukturierte Multi-Step-Rollen & Rezept-IDs.

    Beispiele:
      - "flanke(21) -> kopfball(14, pfosten) -> nachschuss(27)"
      - "schuss(7, tw_abpraller) -> abstauber(11)"
      - "flanke(becker) -> ablage(katic) -> volley(karaman)"
    """
    raw = str(formula or "").strip()
    if not raw:
        return {"parsed": False, "tokens": []}

    parts = re.split(r"(?:->|→)", raw)
    if any(not part.strip() for part in parts):
        return {
            "parsed": False,
            "tokens": [],
            "error": "Leere Aktionsschritte; Schritte müssen mit '->' oder '→' getrennt sein.",
        }

    allowed_verbs = {
        "flanke", "cross", "ecke", "freistoss", "freistoß", "langer_ball", "pass",
        "steilpass", "ablage", "kopfball", "kopfballablage", "header", "duell",
        "nachschuss", "abstauber", "tap_in", "tapin", "schuss", "shot", "powershot",
        "distanzschuss", "fernschuss", "volley", "finish", "abschluss", "direktabnahme",
        "finesse", "schlenzer",
    }
    tokens: List[Dict[str, Any]] = []
    used_actors: set[str] = set()

    for index, part in enumerate(parts, start=1):
        m = re.fullmatch(r"\s*([a-zA-ZäöüÄÖÜß_]+)\s*(?:\(([^)]*)\))?\s*", part)
        if not m:
            return {
                "parsed": False,
                "tokens": [],
                "error": f"Aktionsschritt {index} ist ungültig: {part.strip()!r}.",
            }
        verb = m.group(1).strip().lower()
        if verb not in allowed_verbs:
            return {
                "parsed": False,
                "tokens": [],
                "error": f"Unbekannte Aktion {verb!r} in Schritt {index}.",
            }
        args = [a.strip() for a in (m.group(2) or "").split(",") if a.strip()]
        actor_tok = args[0] if args else ""
        mods = [a.lower() for a in args[1:]]
        actor_id = (
            _resolve_formula_player(actor_tok, roster, club_id=club_id, project_root=project_root, exclude=used_actors)
            if actor_tok
            else None
        )
        if actor_id:
            used_actors.add(actor_id)
        tokens.append({"verb": verb, "actor": actor_id, "modifiers": mods})

    if not tokens:
        return {"parsed": False, "tokens": [], "error": "Die Kurzformel enthält keine Aktionen."}

    verbs = [t["verb"] for t in tokens]
    all_mods = {m for t in tokens for m in t["modifiers"]}

    scene_origin = "open_play"
    passer_id: Optional[str] = None
    first_shooter_id: Optional[str] = None
    layoff_player_id: Optional[str] = None
    shooter_id: Optional[str] = tokens[-1].get("actor")
    finish_type = "power"

    last_v = verbs[-1]
    if last_v in ("kopfball", "header"):
        finish_type = "header"
    elif last_v in ("volley", "direktabnahme"):
        finish_type = "volley"
    elif last_v in ("abstauber", "tap_in", "tapin", "nachschuss"):
        finish_type = "tap_in"
    elif last_v in ("finesse", "schlenzer"):
        finish_type = "finesse"
    else:
        finish_type = "power"

    has_post_mod = any(k in all_mods for k in ("pfosten", "post", "latte", "crossbar", "alu"))
    has_gk_reb_mod = any(k in all_mods for k in ("tw_abpraller", "abpraller", "tw", "gk_block", "parade", "rebound"))

    if (
        len(tokens) >= 3
        and verbs[0] in ("flanke", "cross", "ecke", "freistoss", "pass")
        and (has_post_mod or verbs[1] in ("kopfball", "header"))
        and verbs[-1] in ("nachschuss", "abstauber", "tap_in", "tapin", "schuss", "volley", "finish")
        and has_post_mod
    ):
        scene_origin = "cross_header_post_rebound"
        passer_id = tokens[0].get("actor")
        first_shooter_id = tokens[1].get("actor")
        shooter_id = tokens[-1].get("actor")
    elif (
        len(tokens) >= 2
        and (has_gk_reb_mod or verbs[-1] in ("abstauber", "nachschuss"))
        and verbs[0] in ("schuss", "shot", "powershot", "distanzschuss", "fernschuss", "kopfball")
    ):
        scene_origin = "shot_gk_rebound"
        first_shooter_id = tokens[0].get("actor")
        shooter_id = tokens[-1].get("actor")
    elif (
        len(tokens) >= 3
        and verbs[0] in ("flanke", "freistoss", "langer_ball", "cross", "pass")
        and verbs[1] in ("ablage", "kopfball", "kopfballablage", "layoff", "duell")
    ):
        scene_origin = "long_freekick_layoff"
        passer_id = tokens[0].get("actor")
        layoff_player_id = tokens[1].get("actor")
        shooter_id = tokens[-1].get("actor")
    elif len(tokens) == 2 and verbs[0] in ("flanke", "pass", "steilpass", "ablage", "cross"):
        scene_origin = "open_play"
        passer_id = tokens[0].get("actor")
        shooter_id = tokens[1].get("actor")

    return {
        "parsed": True,
        "scene_origin": scene_origin,
        "passer_id": passer_id,
        "first_shooter_id": first_shooter_id,
        "layoff_player_id": layoff_player_id,
        "shooter_id": shooter_id,
        "finish_type": finish_type,
        "tokens": tokens,
    }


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
    if origin is not None:
        ev["is_rebound"] = origin in ("cross_header_post_rebound", "shot_gk_rebound", "rebound")
        ev["is_own_goal"] = origin == "own_goal"

    if origin == "open_play":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
    elif origin == "solo_dribble":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
        ev["passer_id"] = None
        ev["shot_modifier"] = None
    elif origin == "through_ball_break":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
        ev["shot_modifier"] = "through_ball"
    elif origin == "cross_direct_finish":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
        ev["shot_modifier"] = "cross"
    elif origin == "double_pass":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
        ev["shot_modifier"] = "pass"
    elif origin == "long_freekick_layoff":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "from_free_kick"
    elif origin == "cross_header_post_rebound":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
        ev["is_rebound"] = True
        ev["initial_shot_outcome"] = "miss_post"
    elif origin == "shot_gk_rebound":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "regular_play"
        ev["is_rebound"] = True
        ev["initial_shot_outcome"] = "gk_block"
    elif origin == "counter":
        ev["event_type"] = "open_play"
        ev["play_pattern"] = "from_counter"
    elif origin == "corner":
        ev["event_type"] = "corner"
        ev["play_pattern"] = "from_corner"
        ev["corner_side"] = (
            "left" if overrides.assist_side == "left" else
            "right" if overrides.assist_side == "right" else
            ev.get("corner_side") or "right"
        )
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
    side = overrides.assist_side or "center"
    atype = overrides.assist_type

    if overrides.passer_id:
        ev["passer_id"] = str(overrides.passer_id).strip().lower()
    if overrides.shooter_id:
        ev["shooter_id"] = str(overrides.shooter_id).strip().lower()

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
    if ft is not None:
        ev["finish_type"] = ft
        if ft == "header":
            ev["body_part"] = "head"
        elif ev.get("body_part") == "head":
            ev["body_part"] = "right_foot"

    # 4. 3x2 Tor-Zielraster
    if overrides.target_grid is not None:
        tgt_slot, gm_y, gm_z = TARGET_GRID_MAP[overrides.target_grid]
        ev["target"] = tgt_slot
        ev["finish_target"] = tgt_slot
        ev["goal_mouth_y"] = gm_y
        ev["goal_mouth_z"] = gm_z

    # 5. Kommentator-Regiehinweis & Energie-Tag (als Metadaten für CommentaryDirector)
    ev["_director_commentary_note"] = overrides.commentary_note.strip()
    ev["_director_commentary_energy"] = overrides.commentary_energy or "standard"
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
    # Optional: 1-Zeilen-Kurzformel zuerst parsen und auf Overrides anwenden
    effective_ov = overrides
    formula_warning: Optional[str] = None
    if str(overrides.action_formula or "").strip():
        atk_club_f = str(base_event.get("attacking_team") or base_event.get("home_team") or "").strip().lower()
        roster_f: List[str] = []
        if atk_club_f:
            try:
                from pipeline.core.matchday_ssot import get_cached_club_players
                roster_f = list(get_cached_club_players(atk_club_f, project_root=project_root).get("field") or [])
            except Exception:
                roster_f = []
        parsed_f = parse_action_formula(
            overrides.action_formula,
            roster=roster_f,
            club_id=atk_club_f or None,
            project_root=project_root,
        )
        if parsed_f.get("parsed"):
            ov_data = overrides.model_dump()
            if parsed_f.get("scene_origin"):
                ov_data["scene_origin"] = parsed_f["scene_origin"]
            for rk in ("passer_id", "first_shooter_id", "layoff_player_id", "shooter_id"):
                if parsed_f.get(rk):
                    ov_data[rk] = parsed_f[rk]
            if parsed_f.get("finish_type"):
                ov_data["finish_type"] = parsed_f["finish_type"]
            effective_ov = DirectorOverrideRequest(**ov_data)
        else:
            formula_warning = (
                "Kurzformel wurde nicht angewendet: "
                f"{parsed_f.get('error') or 'Aktionen konnten nicht geparst werden.'}"
            )

    merged_ev = apply_director_overrides(base_event, effective_ov, fixture_ctx=fixture_ctx)
    note = str(merged_ev.pop("_director_commentary_note", "") or "")
    energy = str(merged_ev.pop("_director_commentary_energy", "standard") or "standard")
    raw_ov = merged_ev.pop("_director_overrides", effective_ov.model_dump())

    allowed = set(MatchEventPayload.model_fields.keys())
    clean_ev = {k: v for k, v in merged_ev.items() if k in allowed and v is not None}
    payload_obj = MatchEventPayload(**clean_ev)
    pb_dict = convert_match_event_to_playbook(payload_obj, project_root=project_root)

    # Explizite Multi-Step-Rezepte mit gecachten Core-15-Spielern & kanonischen (goal_dist_m, lateral_m)
    origin_eff = effective_ov.scene_origin
    if origin_eff in (
        "solo_dribble",
        "through_ball_break",
        "cross_direct_finish",
        "double_pass",
        "cross_header_post_rebound",
        "shot_gk_rebound",
    ) or (
        origin_eff == "long_freekick_layoff" and effective_ov.layoff_player_id
    ):
        from pipeline.core.matchday_ssot import clamp_player_to_cached_roster

        atk_c = str(pb_dict.get("attacking_team") or pb_dict.get("home_team") or "").strip().lower()
        def_c = str(pb_dict.get("defending_team") or pb_dict.get("away_team") or "").strip().lower()
        cast_d = pb_dict.setdefault("cast", {})

        def _clamp_atk(pid: Optional[str], excl: set[str]) -> str:
            candidates = [pid]
            if atk_c:
                from pipeline.core.matchday_ssot import get_cached_club_players

                candidates.extend(
                    get_cached_club_players(atk_c, project_root=project_root).get("field") or []
                )
            for candidate in candidates:
                if not candidate:
                    continue
                actor_id = (
                    clamp_player_to_cached_roster(
                        candidate,
                        atk_c,
                        is_gk=False,
                        project_root=project_root,
                        exclude=excl,
                    )
                    if atk_c
                    else str(candidate).strip().lower()
                )
                if actor_id and actor_id not in excl:
                    return actor_id
            return str(pid or "striker").strip().lower()

        shooter_pid = _clamp_atk(effective_ov.shooter_id or cast_d.get("striker") or clean_ev.get("shooter_id"), set())
        used_a = {shooter_pid}
        tgt_slot = TARGET_GRID_MAP[effective_ov.target_grid or "top_right"][0]
        side_lat = 20.0 if effective_ov.assist_side == "left" else (-20.0 if effective_ov.assist_side == "right" else 16.0)
        ft_eff = effective_ov.finish_type or clean_ev.get("finish_type") or "finesse"

        if origin_eff == "cross_header_post_rebound":
            first_sh = _clamp_atk(effective_ov.first_shooter_id or cast_d.get("passer"), used_a)
            used_a.add(first_sh)
            passer_pid = _clamp_atk(effective_ov.passer_id, used_a)
            cast_d["striker"] = shooter_pid
            cast_d["passer"] = passer_pid
            pb_dict["steps"] = [
                {
                    "step_type": "flank",
                    "actor": passer_pid,
                    "secondary_actor": first_sh,
                    "start_pos": {"goal_dist_m": 22.0, "lateral_m": side_lat},
                    "target_pos": {"goal_dist_m": 10.5, "lateral_m": -2.0},
                },
                {
                    "step_type": "finish",
                    "actor": first_sh,
                    "start_pos": {"goal_dist_m": 10.5, "lateral_m": -2.0},
                    "finish_type": "header",
                    "action_override": "header",
                    "finish_target": "goal_left_corner",
                    "outcome": "miss_post",
                    "rebound_pos": {"goal_dist_m": 9.0, "lateral_m": 2.5},
                },
                {
                    "step_type": "run",
                    "actor": shooter_pid,
                    "start_pos": {"goal_dist_m": 15.0, "lateral_m": 4.5},
                    "target_pos": {"goal_dist_m": 9.0, "lateral_m": 2.5},
                },
                {
                    "step_type": "finish",
                    "actor": shooter_pid,
                    "start_pos": {"goal_dist_m": 9.0, "lateral_m": 2.5},
                    "finish_type": ft_eff,
                    "finish_target": tgt_slot,
                    "outcome": "goal",
                },
            ]
            pb_dict["is_rebound"] = True
            pb_dict["finish_type"] = ft_eff
            pb_dict["target"] = tgt_slot
        elif origin_eff == "shot_gk_rebound":
            first_sh = _clamp_atk(effective_ov.first_shooter_id or effective_ov.passer_id or cast_d.get("passer"), used_a)
            cast_d["striker"] = shooter_pid
            cast_d["passer"] = first_sh
            pb_dict["steps"] = [
                {
                    "step_type": "carry",
                    "actor": first_sh,
                    "start_pos": {"goal_dist_m": 22.0, "lateral_m": -4.0},
                    "target_pos": {"goal_dist_m": 15.5, "lateral_m": -2.0},
                },
                {
                    "step_type": "finish",
                    "actor": first_sh,
                    "start_pos": {"goal_dist_m": 15.5, "lateral_m": -2.0},
                    "finish_type": "power",
                    "finish_target": "goal_left_down",
                    "outcome": "gk_block",
                    "rebound_pos": {"goal_dist_m": 9.5, "lateral_m": 3.0},
                },
                {
                    "step_type": "run",
                    "actor": shooter_pid,
                    "start_pos": {"goal_dist_m": 15.5, "lateral_m": 5.0},
                    "target_pos": {"goal_dist_m": 9.5, "lateral_m": 3.0},
                },
                {
                    "step_type": "finish",
                    "actor": shooter_pid,
                    "start_pos": {"goal_dist_m": 9.5, "lateral_m": 3.0},
                    "finish_type": ft_eff,
                    "finish_target": tgt_slot,
                    "outcome": "goal",
                },
            ]
            pb_dict["is_rebound"] = True
            pb_dict["finish_type"] = ft_eff
            pb_dict["target"] = tgt_slot
        elif origin_eff == "long_freekick_layoff":
            layoff_pid = _clamp_atk(effective_ov.layoff_player_id, used_a)
            used_a.add(layoff_pid)
            passer_pid = _clamp_atk(effective_ov.passer_id, used_a)
            def_pid = (
                clamp_player_to_cached_roster(cast_d.get("defender"), def_c, is_gk=False, project_root=project_root)
                if def_c
                else str(cast_d.get("defender") or "defender")
            )
            cast_d["striker"] = shooter_pid
            cast_d["passer"] = passer_pid
            cast_d["defender"] = def_pid
            pb_dict["steps"] = [
                {
                    "step_type": "flank",
                    "actor": passer_pid,
                    "secondary_actor": layoff_pid,
                    "start_pos": {"goal_dist_m": 26.0, "lateral_m": side_lat},
                    "target_pos": {"goal_dist_m": 12.5, "lateral_m": -6.0},
                },
                {
                    "step_type": "aerial_duel",
                    "actor": layoff_pid,
                    "challenger_id": def_pid,
                    "secondary_actor": shooter_pid,
                    "start_pos": {"goal_dist_m": 12.5, "lateral_m": -6.0},
                    "target_pos": {"goal_dist_m": 10.5, "lateral_m": 2.0},
                    "winner": "actor",
                },
                {
                    "step_type": "run",
                    "actor": shooter_pid,
                    "start_pos": {"goal_dist_m": 17.5, "lateral_m": 4.0},
                    "target_pos": {"goal_dist_m": 10.5, "lateral_m": 2.0},
                },
                {
                    "step_type": "finish",
                    "actor": shooter_pid,
                    "start_pos": {"goal_dist_m": 10.5, "lateral_m": 2.0},
                    "finish_type": ft_eff,
                    "finish_target": tgt_slot,
                    "outcome": "goal",
                },
            ]
            pb_dict["finish_type"] = ft_eff
            pb_dict["target"] = tgt_slot
        elif origin_eff in ("solo_dribble", "through_ball_break", "cross_direct_finish", "double_pass"):
            from pipeline.core.matchday_ssot import get_cached_club_players

            cached_attackers = (
                get_cached_club_players(atk_c, project_root=project_root).get("field") or []
                if atk_c
                else []
            )

            def _recipe_actor(candidate: Optional[str], excluded: set[str]) -> str:
                options = [candidate, *cached_attackers]
                for option in options:
                    if not option:
                        continue
                    actor_id = (
                        clamp_player_to_cached_roster(
                            str(option),
                            atk_c,
                            is_gk=False,
                            project_root=project_root,
                            exclude=excluded,
                        )
                        if atk_c
                        else str(option).strip().lower()
                    )
                    if actor_id and actor_id not in excluded:
                        return actor_id
                return str(candidate or "striker").strip().lower()

            shooter_pid = _recipe_actor(
                effective_ov.shooter_id or clean_ev.get("shooter_id") or cast_d.get("striker"),
                set(),
            )
            passer_pid = _recipe_actor(
                effective_ov.passer_id or clean_ev.get("passer_id") or cast_d.get("passer"),
                {shooter_pid},
            )
            cast_d["striker"] = shooter_pid
            cast_d["passer"] = passer_pid
            tgt_slot = TARGET_GRID_MAP[effective_ov.target_grid or "top_right"][0]
            default_finish = "volley" if origin_eff == "cross_direct_finish" else "finesse"
            ft_eff = effective_ov.finish_type or clean_ev.get("finish_type") or default_finish
            finish_step = {
                "step_type": "finish",
                "actor": shooter_pid,
                "start_pos": {"goal_dist_m": 10.0, "lateral_m": 0.0},
                "finish_type": ft_eff,
                "finish_target": tgt_slot,
                "outcome": "goal",
            }

            if origin_eff == "solo_dribble":
                pb_dict["steps"] = [
                    {
                        "step_type": "carry",
                        "actor": shooter_pid,
                        "start_pos": {"goal_dist_m": 24.0, "lateral_m": side_lat},
                        "target_pos": {"goal_dist_m": 10.0, "lateral_m": 0.0},
                    },
                    finish_step,
                ]
            elif origin_eff == "through_ball_break":
                pb_dict["steps"] = [
                    {
                        "step_type": "pass",
                        "actor": passer_pid,
                        "secondary_actor": shooter_pid,
                        "pass_style": "through_ball",
                        "start_pos": {"goal_dist_m": 28.0, "lateral_m": side_lat},
                        "target_pos": {"goal_dist_m": 11.0, "lateral_m": 0.0},
                        "receiver_start_pos": {"goal_dist_m": 18.0, "lateral_m": 3.0},
                        "receiver_action": "fast_run",
                    },
                    finish_step,
                ]
            elif origin_eff == "cross_direct_finish":
                pb_dict["steps"] = [
                    {
                        "step_type": "flank",
                        "actor": passer_pid,
                        "secondary_actor": shooter_pid,
                        "pass_style": "cross",
                        "start_pos": {"goal_dist_m": 24.0, "lateral_m": side_lat},
                        "target_pos": {"goal_dist_m": 9.5, "lateral_m": 0.0},
                        "receiver_start_pos": {"goal_dist_m": 15.0, "lateral_m": 3.0},
                        "receiver_action": "fast_run",
                    },
                    finish_step,
                ]
            else:
                first_pass = {
                    "step_type": "pass",
                    "actor": passer_pid,
                    "secondary_actor": shooter_pid,
                    "pass_style": "flat",
                    "start_pos": {"goal_dist_m": 28.0, "lateral_m": 0.0},
                    "target_pos": {"goal_dist_m": 22.0, "lateral_m": 4.0},
                    "receiver_start_pos": {"goal_dist_m": 22.0, "lateral_m": 4.0},
                }
                return_pass = {
                    "step_type": "pass",
                    "actor": shooter_pid,
                    "secondary_actor": passer_pid,
                    "pass_style": "flat",
                    "start_pos": {"goal_dist_m": 22.0, "lateral_m": 4.0},
                    "target_pos": {"goal_dist_m": 28.0, "lateral_m": 0.0},
                    "receiver_start_pos": {"goal_dist_m": 28.0, "lateral_m": 0.0},
                }
                final_pass = {
                    "step_type": "pass",
                    "actor": passer_pid,
                    "secondary_actor": shooter_pid,
                    "pass_style": "through_ball",
                    "start_pos": {"goal_dist_m": 28.0, "lateral_m": 0.0},
                    "target_pos": {"goal_dist_m": 10.0, "lateral_m": 0.0},
                    "receiver_start_pos": {"goal_dist_m": 19.0, "lateral_m": 2.0},
                    "receiver_action": "fast_run",
                }
                pb_dict["steps"] = [first_pass, return_pass, final_pass, finish_step]
            pb_dict["finish_type"] = ft_eff
            pb_dict["target"] = tgt_slot

    if fixture_ctx:
        if fixture_ctx.get("home_gk_kit"):
            pb_dict["home_gk_kit"] = fixture_ctx["home_gk_kit"]
        if fixture_ctx.get("away_gk_kit"):
            pb_dict["away_gk_kit"] = fixture_ctx["away_gk_kit"]
        if fixture_ctx.get("stadium"):
            pb_dict.setdefault("match_context", {})["stadium"] = fixture_ctx["stadium"]

    mc = pb_dict.get("match_context")
    if not isinstance(mc, dict):
        mc = {}
        pb_dict["match_context"] = mc
    if note:
        mc["commentary_note"] = note
        pb_dict["commentary_note"] = note
    mc["commentary_energy"] = energy
    pb_dict["commentary_energy"] = energy
    pb_dict["celebration_style"] = str(effective_ov.celebration_style or "auto")
    pb_dict["director_overrides"] = raw_ov

    # Schicht-1/2-Matchups nur ergänzen, wenn explizit im Override gesetzt (rückwärtskompatibel!)
    from pipeline.resolvers.defender_matchup import VALID_MATCHUP_MODES

    matchup_entries: List[Dict[str, Any]] = []
    if effective_ov.defender_id or (
        effective_ov.defender_mode and effective_ov.defender_mode in VALID_MATCHUP_MODES
    ):
        m_mode = (
            effective_ov.defender_mode
            if effective_ov.defender_mode in VALID_MATCHUP_MODES
            else "auto"
        )
        matchup_entries.append({
            "defender_id": effective_ov.defender_id,
            "target_role": "shooter",
            "mode": m_mode,
        })
    if effective_ov.secondary_defender_id or (
        effective_ov.secondary_defender_mode and effective_ov.secondary_defender_mode in VALID_MATCHUP_MODES
    ):
        m2_mode = (
            effective_ov.secondary_defender_mode
            if effective_ov.secondary_defender_mode in VALID_MATCHUP_MODES
            else "auto"
        )
        matchup_entries.append({
            "defender_id": effective_ov.secondary_defender_id,
            "target_role": "passer",
            "mode": m2_mode,
        })
    if matchup_entries:
        pb_dict["defender_matchups"] = matchup_entries
    if formula_warning:
        warnings = list(pb_dict.get("ingest_warnings") or [])
        warnings.append(formula_warning)
        pb_dict["ingest_warnings"] = list(dict.fromkeys(warnings))
    if overrides.scene_origin == "own_goal":
        pb_dict["is_own_goal"] = True
        mc["is_own_goal"] = True

    return payload_obj.model_dump(mode="json"), pb_dict
