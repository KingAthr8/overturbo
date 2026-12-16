"""
Paket I2: Sportmonks -> Director-UI Hydration & Cache Helper.

Kapselt Caching, Sequencer-Track-Projektion (Meter -> 2560x1440 Canvas-Pixel)
und das kompakte JSON-Schema für `GET /api/sportmonks/fixture/{fixture_id}`,
damit `api/main.py` schlank bleibt und die bestehende Director-UI (`api/index.html`)
alle Dropdowns, Canvas-Spuren und `player_display_overrides` 1:1 vorbefüllen kann.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .pitch import get_pitch_for_view, resolve_physical_source_view
from .sportmonks_connector import (
    _extract_participants_map,
    _pick_default_kits_for_club,
    _resolve_project_root,
    _unwrap_fixture,
    convert_sportmonks_goal_to_playbook,
    fetch_sportmonks_fixture,
    resolve_team_sprite_club,
    sportmonks_fixture_to_goal_records,
    sportmonks_fixture_to_lineup_playbooks,
)

TRACK_COLORS = ["#00e5ff", "#00e676", "#ffab40", "#ff5252", "#b388ff"]


def _cache_file_for_fixture(fixture_id: int, root: Path) -> Path:
    return root / "cache" / "sportmonks" / f"fixture_{int(fixture_id)}.json"


def _sample_fixture_path(root: Path) -> Path:
    return root / "scratch" / "sportmonks_sample_fixture.json"


def _read_json_file(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fixture_cache(fixture_id: int, payload: Dict[str, Any], root: Path) -> Path:
    cache_path = _cache_file_for_fixture(fixture_id, root)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache_path


def load_sportmonks_fixture_cached(
    fixture_id: int,
    source: str = "auto",
    project_root: Optional[Path | str] = None,
) -> Tuple[Dict[str, Any], str]:
    """
    Lädt ein Sportmonks-Fixture aus Sample, lokalem Disk-Cache oder Live-API.

    - `source="sample"`: Lädt `scratch/sportmonks_sample_fixture.json` (Fallback: Cache).
    - `source="cache"`: Lädt nur lokal (Cache oder passendes Sample), kein HTTP-Call.
    - `source="auto"`: Cache -> passendes Sample -> Live-Fetch (+ Disk-Cache).
    - `source="live"`: Frischer Live-Fetch (+ Disk-Cache).
    """
    root = _resolve_project_root(project_root)
    src = str(source or "auto").strip().lower()
    cache_path = _cache_file_for_fixture(fixture_id, root)
    sample_path = _sample_fixture_path(root)

    if src == "sample":
        if sample_path.exists():
            return _read_json_file(sample_path), "sample"
        if cache_path.exists():
            return _read_json_file(cache_path), "cache"
        raise FileNotFoundError(
            f"Lokales Sportmonks-Sample nicht gefunden ({sample_path.name})."
        )

    if src in ("cache", "auto"):
        if cache_path.exists():
            return _read_json_file(cache_path), "cache"
        if sample_path.exists():
            sample_data = _read_json_file(sample_path)
            sample_fx = _unwrap_fixture(sample_data)
            if int(sample_fx.get("id") or 0) == int(fixture_id):
                return sample_data, "sample"
        if src == "cache":
            raise FileNotFoundError(
                f"Fixture {fixture_id} nicht im lokalen Cache gefunden ({cache_path.name})."
            )

    # Live-Fetch via bestehendem Connector (liest Token sicher aus ENV/.env)
    live_data = fetch_sportmonks_fixture(int(fixture_id), project_root=root)
    try:
        _save_fixture_cache(int(fixture_id), live_data, root)
    except OSError:
        pass
    return live_data, "live"


def _to_canvas_px(
    pos: Any,
    pitch: Any,
    fallback: Tuple[float, float] = (1280.0, 920.0),
) -> Dict[str, int]:
    """
    Konvertiert eine Position (`[lx, ly]` in logischen Metern ODER `{"x": px, "y": px}`)
    zuverlässig in 2560x1440 Canvas-Pixel für den Director-UI-Sequencer.
    """
    if pos is None:
        return {"x": int(round(fallback[0])), "y": int(round(fallback[1]))}

    if isinstance(pos, dict):
        x_val = float(pos.get("x", fallback[0]))
        y_val = float(pos.get("y", fallback[1]))
    elif isinstance(pos, (list, tuple)) and len(pos) >= 2:
        x_val = float(pos[0])
        y_val = float(pos[1])
    else:
        return {"x": int(round(fallback[0])), "y": int(round(fallback[1]))}

    # Logische Meter liegen im Bereich x in [-55..55], y in [-38..38]
    if abs(x_val) <= 60.0 and abs(y_val) <= 45.0:
        sx, sy = pitch.logical_to_screen(x_val, y_val)
    else:
        sx, sy = x_val, y_val

    sx_c = max(60.0, min(2500.0, float(sx)))
    sy_c = max(220.0, min(1400.0, float(sy)))
    return {"x": int(round(sx_c)), "y": int(round(sy_c))}


def _format_actor_label(sprite_id: str, overrides: Dict[str, Dict[str, Any]]) -> str:
    ov = overrides.get(sprite_id) or {}
    name = str(ov.get("name") or sprite_id.replace("_", " ").title())
    num = ov.get("number")
    if num is not None and str(num).strip() != "":
        return f"{name} (#{num})"
    return name


def build_sequencer_tracks_from_playbook(
    pb_dict: Dict[str, Any],
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Wandelt `OpenPlayPlaybook.steps` (logische Meter) in das native `playerTracks`-Format
    des Director-UI `Open Play Scene Builder` (2560x1440 Canvas-Pixel) um, sodass alle
    Spieler-Spuren und Wegpunkte sofort sichtbar und per Maus verschiebbar sind.
    """
    if str(pb_dict.get("playbook_type") or "") != "open_play":
        return {}

    steps = pb_dict.get("steps") or []
    if not steps:
        return {}

    view_id = resolve_physical_source_view(pb_dict)
    goal_side = str(pb_dict.get("goal_side") or ("away" if pb_dict.get("is_away_goal") else "home"))
    pitch = get_pitch_for_view(view_id, goal_side)
    overrides = pb_dict.get("player_display_overrides") or {}
    cast = pb_dict.get("cast") or {}
    offense_actors = {
        str(cast.get(k) or "")
        for k in ("passer", "striker", "shooter", "attacker", "receiver")
        if cast.get(k)
    }
    defender_actor = str(cast.get("defender") or "")
    passer_actor = str(cast.get("passer") or "")

    tracks: Dict[str, Dict[str, Any]] = {}
    actor_to_key: Dict[str, str] = {}

    def _ensure_track(
        actor_id: str,
        spawn_px: Dict[str, int],
        team_role: str = "attack",
        role: Optional[str] = None,
    ) -> str:
        eff_team_role = "defense" if team_role == "defense" else "attack"
        if actor_id in actor_to_key:
            key = actor_to_key[actor_id]
            if eff_team_role == "attack" and tracks[key].get("team_role") != "attack":
                tracks[key]["team_role"] = "attack"
                if role:
                    tracks[key]["role"] = role
                elif tracks[key].get("role") == "defender":
                    tracks[key]["role"] = "passer" if actor_id == passer_actor else "striker"
            return key
        key = f"p{len(tracks) + 1}"
        color = TRACK_COLORS[(len(tracks)) % len(TRACK_COLORS)]
        actor_to_key[actor_id] = key
        eff_role = role or (
            "defender"
            if eff_team_role == "defense"
            else ("passer" if actor_id == passer_actor else "striker")
        )
        tracks[key] = {
            "player_id": actor_id,
            "label": _format_actor_label(actor_id, overrides),
            "color": color,
            "team_role": eff_team_role,
            "role": eff_role,
            "spawn_pos": dict(spawn_px),
            "actions": [],
        }
        return key

    for step in steps:
        s_type = str(step.get("step_type") or "").lower()
        actor = str(step.get("actor") or "striker")
        step_team_role = (
            "defense"
            if (
                str(step.get("team_role") or "").lower() == "defense"
                or (s_type == "tackle" and actor == defender_actor and actor not in offense_actors)
            )
            else "attack"
        )
        start_px = _to_canvas_px(step.get("start_pos"), pitch)
        target_px = _to_canvas_px(step.get("target_pos") or step.get("start_pos"), pitch, fallback=(start_px["x"], start_px["y"]))
        if s_type in ("pass", "cross", "flank"):
            k = _ensure_track(actor, start_px, team_role="attack", role="passer")
        elif s_type == "finish":
            k = _ensure_track(actor, start_px, team_role="attack", role="striker")
            tracks[k]["team_role"] = "attack"
            tracks[k]["role"] = "striker"
        else:
            k = _ensure_track(actor, start_px, team_role=step_team_role)

        if s_type == "carry":
            act: Dict[str, Any] = {
                "action_type": "carry",
                "speed": float(step.get("speed") or 6.5),
                "target_pos": target_px,
            }
            if step.get("action_override"):
                act["action_override"] = step["action_override"]
            tracks[k]["actions"].append(act)

        elif s_type == "run":
            act = {
                "action_type": "run",
                "speed": float(step.get("speed") or 6.5),
                "target_pos": target_px,
                "action_override": step.get("action_override") or "fast_run",
            }
            tracks[k]["actions"].append(act)

        elif s_type in ("pass", "cross", "flank"):
            sec_actor = str(step.get("secondary_actor") or "")
            rec_spawn_px = _to_canvas_px(
                step.get("receiver_start_pos") or step.get("target_pos"),
                pitch,
                fallback=(target_px["x"], target_px["y"]),
            )
            sec_key = _ensure_track(sec_actor, rec_spawn_px, team_role="attack", role="striker") if sec_actor else "p2"
            pass_style = str(step.get("pass_style") or ("cross" if s_type in ("cross", "flank") else "flat"))
            is_flank = s_type in ("cross", "flank") or pass_style == "cross"
            act = {
                "action_type": "flank" if is_flank else "pass",
                "target_actor": sec_key,
                "pass_style": pass_style,
                "flight_dur": float(step.get("flight_dur") or 0.7),
                "target_pos": target_px,
                "target_sync": "receiver_run",
            }
            if is_flank:
                act["flank_type"] = step.get("flank_type") or "high_cross"
                act["apex_height"] = float(step.get("apex_height") or 160.0)
            tracks[k]["actions"].append(act)

            # Empfänger-Laufweg zum Pass-Zielpunkt ergänzen (falls noch kein Run dort endet)
            if sec_actor and sec_key in tracks:
                rec_acts = tracks[sec_key]["actions"]
                last_rec = rec_acts[-1] if rec_acts else None
                if not last_rec or last_rec.get("target_pos") != target_px:
                    rec_acts.append({
                        "action_type": "run",
                        "speed": 6.5,
                        "target_pos": target_px,
                        "action_override": step.get("receiver_action") or "fast_run",
                    })

        elif s_type == "tackle":
            tracks[k]["actions"].append({
                "action_type": "tackle",
                "target_pos": target_px,
                "outcome": step.get("outcome") or "won",
                "secondary_actor": step.get("secondary_actor") or "opponent",
                "tackle_style": step.get("tackle_style") or "stand",
                "action_override": step.get("action_override"),
            })

        elif s_type == "finish":
            act = {
                "action_type": "finish",
                "finish_type": step.get("finish_type") or "power",
                "finish_foot": step.get("finish_foot") or "auto",
                "finish_target": step.get("finish_target") or "goal_left_corner",
                "outcome": step.get("outcome") or "goal",
                "secondary_actor": "gk",
            }
            if step.get("gk_behavior"):
                act["gk_behavior"] = step["gk_behavior"]
            if step.get("action_override"):
                act["action_override"] = step["action_override"]
            if step.get("rebound_pos"):
                act["rebound_pos"] = _to_canvas_px(step["rebound_pos"], pitch)
            tracks[k]["actions"].append(act)

    return tracks


def _project_deadball_anchor_px(
    pos: Any,
    view_id: str,
    goal_side: str,
    pitch: Any,
) -> Dict[str, int]:
    """Projiziert Deadball-Koordinaten (Meter oder Pixel) ins 2560x1440 Canvas-Format."""
    if (
        pos is not None
        and view_id in ("front_view", "goal_review")
        and goal_side == "away"
    ):
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            xv, yv = float(pos["x"]), float(pos["y"])
            if abs(xv) <= 60.0 and abs(yv) <= 45.0 and xv > 0.0:
                return _to_canvas_px([-xv, -yv], get_pitch_for_view(view_id, "home"))
        elif isinstance(pos, (list, tuple)) and len(pos) >= 2:
            xv, yv = float(pos[0]), float(pos[1])
            if abs(xv) <= 60.0 and abs(yv) <= 45.0 and xv > 0.0:
                return _to_canvas_px([-xv, -yv], get_pitch_for_view(view_id, "home"))
        return _to_canvas_px(pos, get_pitch_for_view(view_id, "home"))
    return _to_canvas_px(pos, pitch)


def _build_canvas_anchors(pb_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Konvertiert ggf. vorhandene Anchor-Punkte (Corner/Freekick/Penalty) ins Canvas-Pixel-Format."""
    pb_type = str(pb_dict.get("playbook_type") or "")
    anchors: Dict[str, Any] = {}
    if pb_type == "open_play":
        view_id = resolve_physical_source_view(pb_dict)
        goal_side = str(pb_dict.get("goal_side") or ("away" if pb_dict.get("is_away_goal") else "home"))
        pitch = get_pitch_for_view(view_id, goal_side)
        ball_spawn = pb_dict.get("ball_spawn")
        if hasattr(ball_spawn, "model_dump"):
            ball_spawn = ball_spawn.model_dump()

        steps = pb_dict.get("steps") or []
        if ball_spawn:
            actor_id = str(ball_spawn.get("actor_id") or "")
            if actor_id:
                cast = pb_dict.get("cast") or {}
                actor_id = str(cast.get(actor_id) or actor_id)
                actor_pos = None
                for step in steps:
                    if str(step.get("actor") or "") == actor_id and step.get("start_pos") is not None:
                        actor_pos = step["start_pos"]
                        break
                if actor_pos is None:
                    tracks = pb_dict.get("player_tracks") or {}
                    for track in tracks.values():
                        player_id = track.get("player_id") if isinstance(track, dict) else getattr(track, "player_id", None)
                        if str(player_id or "") == actor_id:
                            actor_pos = track.get("spawn_pos") if isinstance(track, dict) else getattr(track, "spawn_pos", None)
                            break
                if actor_pos is not None:
                    anchors["ball_spawn"] = _to_canvas_px(actor_pos, pitch)
            elif ball_spawn.get("x") is not None and ball_spawn.get("y") is not None:
                anchors["ball_spawn"] = _to_canvas_px(ball_spawn, pitch)
        elif steps:
            first = steps[0]
            first_type = str(first.get("step_type") or "").lower()
            if first_type == "tackle":
                spawn_pos = first.get("target_pos") or first.get("start_pos")
            elif first_type not in ("pass", "flank"):
                spawn_pos = first.get("start_pos")
            else:
                spawn_pos = None
            if spawn_pos is not None:
                anchors["ball_spawn"] = _to_canvas_px(spawn_pos, pitch)

        warnings = _build_tackle_preflight_warnings(steps, pitch)
        if warnings:
            anchors["preflight_warnings"] = warnings

    if pb_type in ("corner", "freekick", "penalty"):
        view_id = resolve_physical_source_view(pb_dict)
        goal_side = str(pb_dict.get("goal_side") or ("away" if pb_dict.get("is_away_goal") else "home"))
        pitch = get_pitch_for_view(view_id, goal_side)
        if pb_type == "corner":
            if pb_dict.get("corner_anchor_target"):
                anchors["corner_anchor_target"] = _project_deadball_anchor_px(
                    pb_dict["corner_anchor_target"], view_id, goal_side, pitch
                )
            if pb_dict.get("short_anchor"):
                anchors["short_anchor"] = _project_deadball_anchor_px(
                    pb_dict["short_anchor"], view_id, goal_side, pitch
                )
            if pb_dict.get("rebound_anchor"):
                anchors["rebound_anchor"] = _project_deadball_anchor_px(
                    pb_dict["rebound_anchor"], view_id, goal_side, pitch
                )
        elif pb_type == "freekick":
            if pb_dict.get("spot_pos"):
                anchors["spot_pos"] = _project_deadball_anchor_px(
                    pb_dict["spot_pos"], view_id, goal_side, pitch
                )
            cross_raw = pb_dict.get("freekick_cross_anchor_target") or pb_dict.get("cross_target")
            if cross_raw:
                anchors["cross_target"] = _project_deadball_anchor_px(
                    cross_raw, view_id, goal_side, pitch
                )
            if pb_dict.get("rebound_anchor"):
                anchors["rebound_anchor"] = _project_deadball_anchor_px(
                    pb_dict["rebound_anchor"], view_id, goal_side, pitch
                )
        elif pb_type == "penalty":
            if pb_dict.get("rebound_anchor"):
                anchors["rebound_anchor"] = _project_deadball_anchor_px(
                    pb_dict["rebound_anchor"], view_id, goal_side, pitch
                )
    return anchors


def _build_tackle_preflight_warnings(steps: List[Dict[str, Any]], pitch: Any) -> List[str]:
    """Find a following, distinct ball recipient placed inside the tackle contact zone."""
    warnings: List[str] = []
    possession_types = {"carry", "skill", "pass", "flank", "finish", "clearance_fail"}
    for index, tackle in enumerate(steps):
        if str(tackle.get("step_type") or "").lower() != "tackle":
            continue
        tackler = str(tackle.get("actor") or "")
        contact = _to_canvas_px(tackle.get("target_pos") or tackle.get("start_pos"), pitch)
        contact_world = pitch.screen_to_logical(contact["x"], contact["y"])

        for candidate in steps[index + 1:]:
            if str(candidate.get("step_type") or "").lower() not in possession_types:
                continue
            actor = str(candidate.get("actor") or "")
            field = "start_pos"
            pos = candidate.get("start_pos")
            if (
                str(candidate.get("step_type") or "").lower() in ("pass", "flank")
                and actor == tackler
                and candidate.get("secondary_actor")
            ):
                actor = str(candidate["secondary_actor"])
                field = "receiver_start_pos"
                pos = candidate.get(field)
            if not actor or actor == tackler:
                continue
            if pos is None:
                pos = candidate.get("target_pos")
            if pos is not None:
                receiver = _to_canvas_px(pos, pitch)
                receiver_world = pitch.screen_to_logical(receiver["x"], receiver["y"])
                distance = ((receiver_world[0] - contact_world[0]) ** 2 + (receiver_world[1] - contact_world[1]) ** 2) ** 0.5
                if distance < 1.2:
                    warnings.append(
                        f"Mögliche Tackle-/Konter-Kollision: {actor} startet nur "
                        f"{distance:.1f} m vom Tackling-Kontakt entfernt."
                    )
            break
    return warnings


def ensure_distinct_corner_cast(
    pb_dict: Dict[str, Any],
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Defensiver Klon-Schutz: stellt sicher, dass `cast.kicker` != `cast.striker` bei Eckbällen."""
    if not isinstance(pb_dict, dict) or str(pb_dict.get("playbook_type") or "") != "corner":
        return pb_dict
    cast = pb_dict.get("cast")
    if not isinstance(cast, dict):
        return pb_dict
    kicker = str(cast.get("kicker") or "").strip()
    striker = str(cast.get("striker") or "").strip()
    gk = str(cast.get("gk") or "").strip()
    if striker and (not kicker or kicker.lower() == striker.lower()):
        from .event_ingest import _ensure_distinct_corner_kicker

        root = _resolve_project_root(project_root)
        atk_team = str(pb_dict.get("attacking_team") or pb_dict.get("home_team") or "werder_bremen")
        cast["kicker"] = _ensure_distinct_corner_kicker(kicker, striker, gk, atk_team, root)
    return pb_dict


def _pattern_badge(ev_type: str, play_pattern: str, is_rebound: bool) -> str:
    if ev_type == "penalty":
        return "Penalty"
    if ev_type == "freekick":
        return "Freekick"
    if ev_type == "corner":
        return "Corner + Rebound" if is_rebound else "Corner"
    if play_pattern == "from_counter":
        return "Counter"
    if is_rebound:
        return "Rebound"
    return "Open Play"


def _compute_final_score(fx: Dict[str, Any], goal_records: List[Dict[str, Any]]) -> Tuple[int, int]:
    if goal_records:
        last_sa = str(goal_records[-1].get("score_after") or "0:0")
        m = re.match(r"^(\d+):(\d+)$", last_sa)
        if m:
            return int(m.group(1)), int(m.group(2))
    scores = fx.get("scores") or []
    h_val, a_val = 0, 0
    for sc in scores:
        desc = str(sc.get("description") or "").upper()
        if desc in ("CURRENT", "FT", "2ND_HALF"):
            s_obj = sc.get("score") or {}
            part = str(s_obj.get("participant") or "").lower()
            goals_n = int(s_obj.get("goals") or 0)
            if part == "home":
                h_val = goals_n
            elif part == "away":
                a_val = goals_n
    return h_val, a_val


def build_director_hydration_payload(
    fixture_data: Dict[str, Any],
    team_sprite_overrides: Optional[Dict[str, str]] = None,
    view: str = "front_view",
    aspect_ratio: str = "9:16",
    source_used: str = "cache",
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Erzeugt das vollständige Director-UI-Hydrations-JSON für ein Sportmonks-Fixture:
    - Match-Header (Fixture-ID, echte Teamnamen, Proxy-Clubs, Endstand, Quelle)
    - `goals`: alle Tore inkl. Short-Label, englischer Original-Commentary-Zeile,
      `event_payload`, aufgelöstem `playbook` und `sequencer_tracks` (Canvas-Pixel)
    - `lineups`: `{"home": LineupPlaybook-Dict, "away": LineupPlaybook-Dict}`
    """
    root = _resolve_project_root(project_root)
    fx = _unwrap_fixture(fixture_data)
    home_p, away_p = _extract_participants_map(fx)
    home_name = str(home_p.get("name") or "Home")
    away_name = str(away_p.get("name") or "Away")

    home_club_id = resolve_team_sprite_club(home_name, team_sprite_overrides, project_root=root)
    away_club_id = resolve_team_sprite_club(away_name, team_sprite_overrides, project_root=root, avoid_club=home_club_id)
    h_kit, h_gk_kit = _pick_default_kits_for_club(home_club_id, root)
    a_kit, a_gk_kit = _pick_default_kits_for_club(away_club_id, root)

    goal_records = sportmonks_fixture_to_goal_records(
        fixture_data=fx,
        team_sprite_overrides=team_sprite_overrides,
        view=view,
        aspect_ratio=aspect_ratio,
        project_root=root,
    )

    goals_out: List[Dict[str, Any]] = []
    for rec in goal_records:
        ev_payload = rec["event_payload"]
        pb_dict = convert_sportmonks_goal_to_playbook(ev_payload, project_root=root)
        ensure_distinct_corner_cast(pb_dict, project_root=root)
        # Stelle sicher, dass GK-Kits konsistent für beide Teams gesetzt sind
        pb_dict.setdefault("home_gk_kit", h_gk_kit)
        pb_dict.setdefault("away_gk_kit", a_gk_kit)
        if pb_dict.get("defending_team") == home_club_id:
            pb_dict["gk_kit"] = h_gk_kit
        else:
            pb_dict["gk_kit"] = a_gk_kit

        badge = _pattern_badge(
            str(ev_payload.event_type or "open_play"),
            str(ev_payload.play_pattern or "regular_play"),
            bool(ev_payload.is_rebound),
        )
        label = f"{rec['minute']} · {rec['score_after']} · {rec['scorer_name']} · {badge}"

        seq_tracks = build_sequencer_tracks_from_playbook(pb_dict, project_root=root)
        canvas_anchors = _build_canvas_anchors(pb_dict)

        goals_out.append({
            "index": rec["index"],
            "label": label,
            "badge": badge,
            "minute": rec["minute"],
            "scoring_side": rec["scoring_side"],
            "scoring_team_name": rec["scoring_team_name"],
            "scorer_name": rec["scorer_name"],
            "assist_name": rec["assist_name"],
            "score_before": rec["score_before"],
            "score_after": rec["score_after"],
            "commentary": rec["commentary"],
            "pre_context_comments": rec["pre_context_comments"],
            "playbook_type": pb_dict.get("playbook_type"),
            "event_payload": ev_payload.model_dump(mode="json"),
            "playbook": pb_dict,
            "sequencer_tracks": seq_tracks,
            "canvas_anchors": canvas_anchors,
        })

    lineup_pbs = sportmonks_fixture_to_lineup_playbooks(
        fixture_data=fx,
        team_sprite_overrides=team_sprite_overrides,
        view=view,
        aspect_ratio=aspect_ratio,
        project_root=root,
    )
    lineups_out = {
        side: {
            "side": side,
            "team_name": home_name if side == "home" else away_name,
            "club_id": home_club_id if side == "home" else away_club_id,
            "formation": pb.cast.home_team.formation,
            "label": f"{'🏠' if side == 'home' else '✈️'} {home_name if side == 'home' else away_name} ({pb.cast.home_team.formation})",
            "playbook": pb.model_dump(mode="json"),
        }
        for side, pb in lineup_pbs.items()
    }

    final_h, final_a = _compute_final_score(fx, goal_records)

    return {
        "fixture_id": int(fx.get("id") or 0),
        "source": source_used,
        "match_name": str(fx.get("name") or f"{home_name} vs {away_name}"),
        "starting_at": fx.get("starting_at"),
        "home_team": home_club_id,
        "away_team": away_club_id,
        "home_name": home_name,
        "away_name": away_name,
        "home_kit": h_kit,
        "away_kit": a_kit,
        "home_gk_kit": h_gk_kit,
        "away_gk_kit": a_gk_kit,
        "score_display": f"{final_h}:{final_a}",
        "team_proxies": {
            home_name: home_club_id,
            away_name: away_club_id,
        },
        "team_display_overrides": {
            home_club_id: home_name,
            away_club_id: away_name,
        },
        "goals": goals_out,
        "lineups": lineups_out,
    }
