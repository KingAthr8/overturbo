import json
import argparse
import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _ENGINE_DIR.parent
for _p in (str(_PROJECT_ROOT), str(_ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from pydantic import ValidationError
except ImportError:
    ValidationError = ValueError

import importlib
from pipeline.core.pitch import Pitch
from pipeline.core.background import resolve_background
from pipeline.playbook_models import get_playbook_model
from pipeline.core.common import normalize_view_id
from pipeline.resolvers.ui_resolver import build_ui_elements

def normalize_playbook_payload(playbook_data: dict) -> dict:
    """Central SSOT normalizer before Pydantic validation.

    Reconciles drift between UI, Sportmonks prefill, and Live-Watcher payloads:
    1. Audio / commentary / silent_preview flags resolved in one place.
    2. ball_spawn.actor_id resolved against player_tracks keys -> player_id.
    3. tackle steps missing secondary_actor inherit ball_spawn.actor_id when distinct.
    """
    data = dict(playbook_data)

    # 1. Audio & commentary SSOT
    silent_preview = bool(data.get("silent_preview", False))
    raw_audio = data.get("audio")
    audio_dict = dict(raw_audio) if isinstance(raw_audio, dict) else None
    if silent_preview:
        effective_commentary = False
    elif "commentary_enabled" in data and data["commentary_enabled"] is not None:
        effective_commentary = bool(data["commentary_enabled"])
    elif audio_dict is not None and audio_dict.get("commentary_enabled") is not None:
        effective_commentary = bool(audio_dict["commentary_enabled"])
    else:
        effective_commentary = True
    data["silent_preview"] = silent_preview
    data["commentary_enabled"] = effective_commentary
    if audio_dict is not None:
        audio_dict["commentary_enabled"] = effective_commentary
        data["audio"] = audio_dict

    # 2. Team / kit & ball_spawn.actor_id & tackle secondary_actor reconciliation
    home_t = str(data.get("home_team") or "").strip().lower()
    away_t = str(data.get("away_team") or "").strip().lower()
    atk_t = str(data.get("attacking_team") or home_t or "").strip().lower()
    def_t = str(data.get("defending_team") or "").strip().lower()
    if not def_t or (atk_t and def_t == atk_t):
        if home_t and away_t and home_t != away_t:
            def_t = away_t if atk_t == home_t else home_t
        elif away_t:
            def_t = away_t
    if atk_t:
        data["attacking_team"] = atk_t
    if def_t:
        data["defending_team"] = def_t

    # 2b. Sync cast["gk"] from goalkeeper_id / cast["goalkeeper"] so GK never falls back to default bredlow
    cast_raw = data.get("cast")
    if isinstance(cast_raw, dict):
        gk_alias = data.get("goalkeeper_id") or cast_raw.get("goalkeeper") or cast_raw.get("gk")
        if gk_alias and not cast_raw.get("gk"):
            cast_copy = dict(cast_raw)
            cast_copy["gk"] = str(gk_alias).strip()
            data["cast"] = cast_copy

    tracks = data.get("player_tracks")
    track_key_to_pid: dict[str, str] = {}
    attacking_track_pids: set[str] = set()
    defending_track_pids: list[str] = []
    if isinstance(tracks, dict):
        for tk, tv in tracks.items():
            if isinstance(tv, dict) and tv.get("player_id"):
                pid_str = str(tv["player_id"]).strip()
                track_key_to_pid[str(tk)] = pid_str
                if str(tv.get("team_role") or "attack").lower() == "defense":
                    defending_track_pids.append(pid_str)
                else:
                    attacking_track_pids.add(pid_str.lower())

    ball_spawn = data.get("ball_spawn")
    resolved_spawn_actor = None
    if isinstance(ball_spawn, dict) and ball_spawn.get("actor_id"):
        bs_copy = dict(ball_spawn)
        raw_aid = str(bs_copy["actor_id"]).strip()
        resolved_spawn_actor = track_key_to_pid.get(raw_aid, raw_aid)
        bs_copy["actor_id"] = resolved_spawn_actor
        data["ball_spawn"] = bs_copy

    tackle_target_actor = resolved_spawn_actor or (defending_track_pids[0] if defending_track_pids else None)

    # Also sanitize player_tracks[*].actions[*].secondary_actor so convert_player_tracks_to_steps
    # never overrides normalized steps with an attacking teammate (e.g. "p2").
    if isinstance(tracks, dict) and tackle_target_actor:
        new_tracks = {}
        for tk, tv in tracks.items():
            if not isinstance(tv, dict):
                new_tracks[tk] = tv
                continue
            tv_copy = dict(tv)
            tr_pid = str(tv_copy.get("player_id") or tk).strip()
            raw_actions = tv_copy.get("actions")
            if isinstance(raw_actions, list):
                new_acts = []
                for act in raw_actions:
                    if isinstance(act, dict) and str(act.get("action_type") or "").lower() == "tackle":
                        raw_sec = str(act.get("secondary_actor") or "").strip()
                        sec_resolved = track_key_to_pid.get(raw_sec, raw_sec) if raw_sec else ""
                        needs_bind = (
                            not sec_resolved
                            or sec_resolved.lower() in ("defender", "opponent", "striker", "attacker")
                            or (
                                sec_resolved.lower() in attacking_track_pids
                                and tackle_target_actor.lower() not in attacking_track_pids
                            )
                        )
                        if needs_bind and tr_pid.lower() != tackle_target_actor.lower():
                            act = dict(act)
                            act["secondary_actor"] = tackle_target_actor
                    new_acts.append(act)
                tv_copy["actions"] = new_acts
            new_tracks[tk] = tv_copy
        data["player_tracks"] = new_tracks

    steps = data.get("steps")
    if isinstance(steps, list) and tackle_target_actor:
        new_steps = []
        for st in steps:
            if isinstance(st, dict) and st.get("step_type") == "tackle":
                st_actor = track_key_to_pid.get(str(st.get("actor") or ""), str(st.get("actor") or ""))
                raw_sec = str(st.get("secondary_actor") or "").strip()
                sec_resolved = track_key_to_pid.get(raw_sec, raw_sec) if raw_sec else ""
                needs_bind = (
                    not sec_resolved
                    or sec_resolved.lower() in ("defender", "opponent", "striker", "attacker")
                    or (
                        sec_resolved.lower() in attacking_track_pids
                        and tackle_target_actor.lower() not in attacking_track_pids
                    )
                )
                if needs_bind and st_actor.lower() != tackle_target_actor.lower():
                    st = dict(st)
                    st["secondary_actor"] = tackle_target_actor
            new_steps.append(st)
        data["steps"] = new_steps

    # 3. Defense behavior model & line offset normalization (Weg B)
    from pipeline.resolvers.defense_behavior import (
        clamp_defense_line_offset,
        normalize_defense_behavior_model,
    )
    if "defense_behavior_model" in data and data["defense_behavior_model"] is not None:
        data["defense_behavior_model"] = normalize_defense_behavior_model(data["defense_behavior_model"])
    if "defense_line_offset_m" in data and data["defense_line_offset_m"] is not None:
        data["defense_line_offset_m"] = clamp_defense_line_offset(data["defense_line_offset_m"])

    from pipeline.playbook_helpers import resolve_kit_clash
    data = resolve_kit_clash(data, _PROJECT_ROOT)

    return data


def generate_timeline_from_playbook(playbook_data: dict) -> dict:
    playbook_data = normalize_playbook_payload(playbook_data)
    playbook_type = playbook_data.get("playbook_type")
    if not playbook_type:
        raise ValueError("Playbook JSON fehlt 'playbook_type'")

    # Kanonische torrelative Normalisierung ({goal_dist_m, lateral_m} & front->side_away)
    # noch vor der Pydantic-Validierung anwenden, damit alle Views konsistente Koordinaten erhalten.
    raw_v = playbook_data.get("view", "side_view")
    if isinstance(raw_v, list):
        raw_v = raw_v[0] if raw_v else "side_view"
    pre_resolved_view = normalize_view_id(str(raw_v or "side_view"))
    pre_gs = playbook_data.get("goal_side")
    if not pre_gs or (pre_gs == "home" and ("away" in str(raw_v).lower() or bool(playbook_data.get("is_away_goal")))):
        pre_gs = "away" if (bool(playbook_data.get("is_away_goal")) or "away" in str(raw_v).lower()) else "home"
    from pipeline.core.pitch import normalize_playbook_positions_for_view
    # Cross-view pixel coordinate transformation (e.g. front_view -> side_view / Broadcast Replay):
    # Convert pixel-based player_tracks / steps / ball_spawn through canonical FIFA world meters.
    raw_src_view = playbook_data.get("coordinate_view") or playbook_data.get("source_view")
    if raw_src_view:
        src_view_norm = normalize_view_id(str(raw_src_view))
        if src_view_norm in ("front_view", "side_view") and pre_resolved_view in ("front_view", "side_view") and src_view_norm != pre_resolved_view:
            import copy as _copy
            from config.path_resolver import load_paths_config as _load_pcfg
            _pcfg = _load_pcfg(_PROJECT_ROOT / "config" / "paths_config.json")
            _src_bg = resolve_background({"view_id": src_view_norm, "original_view_id": src_view_norm, "goal_side": str(pre_gs)}, _pcfg)
            _dst_bg = resolve_background({"view_id": pre_resolved_view, "original_view_id": pre_resolved_view, "goal_side": str(pre_gs)}, _pcfg)
            _src_pitch = Pitch(bg_ctx=_src_bg)
            _dst_pitch = Pitch(bg_ctx=_dst_bg)

            def _xform_px(pos_obj):
                if isinstance(pos_obj, dict) and "x" in pos_obj and "y" in pos_obj and "goal_dist_m" not in pos_obj:
                    sx, sy = float(pos_obj["x"]), float(pos_obj["y"])
                    lx, ly = _src_pitch.screen_to_logical(sx, sy)
                    lx = max(-51.0, min(51.0, float(lx)))
                    ly = max(-33.0, min(33.0, float(ly)))
                    if src_view_norm == "front_view" and pre_resolved_view == "side_view" and str(pre_gs) == "away" and lx < 0.0:
                        lx, ly = -lx, -ly
                    elif src_view_norm == "side_view" and pre_resolved_view == "front_view" and str(pre_gs) == "away" and lx > 0.0:
                        lx, ly = -lx, -ly
                    nx, ny = _dst_pitch.logical_to_screen(lx, ly)
                    out_p = dict(pos_obj)
                    out_p["x"] = round(float(nx), 2)
                    out_p["y"] = round(float(ny), 2)
                    return out_p
                return pos_obj

            playbook_data = _copy.deepcopy(playbook_data)
            if isinstance(playbook_data.get("ball_spawn"), dict):
                playbook_data["ball_spawn"] = _xform_px(playbook_data["ball_spawn"])
            if isinstance(playbook_data.get("player_tracks"), dict):
                for _tr in playbook_data["player_tracks"].values():
                    if not isinstance(_tr, dict):
                        continue
                    if "spawn_pos" in _tr:
                        _tr["spawn_pos"] = _xform_px(_tr["spawn_pos"])
                    for _act in (_tr.get("actions") or []):
                        if isinstance(_act, dict) and "target_pos" in _act:
                            _act["target_pos"] = _xform_px(_act["target_pos"])
            if isinstance(playbook_data.get("steps"), list):
                for _st in playbook_data["steps"]:
                    if not isinstance(_st, dict):
                        continue
                    if "start_pos" in _st:
                        _st["start_pos"] = _xform_px(_st["start_pos"])
                    if "target_pos" in _st:
                        _st["target_pos"] = _xform_px(_st["target_pos"])
            playbook_data["coordinate_view"] = pre_resolved_view
            playbook_data["source_view"] = pre_resolved_view

    playbook_data = normalize_playbook_positions_for_view(playbook_data, pre_resolved_view, str(pre_gs))

    model_class = get_playbook_model(playbook_type)
    try:
        pb = model_class.model_validate(playbook_data)
    except ValidationError as e:
        print("[PLAYBOOK ERROR] Playbook Validation Error:", flush=True)
        print(e)
        details = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', '')} (input={err.get('input')!r})"
            for err in e.errors()[:5]
        )
        raise ValueError(
            f"Playbook JSON entspricht nicht dem Schema für '{playbook_type}': {details}"
        ) from e
        
    if isinstance(pb.view, list):
        pb.view = pb.view[0] if pb.view else "side_view"
        
    base_dir = Path(__file__).resolve().parent.parent.parent
    paths_json = base_dir / "config" / "paths_config.json"
    
    import sys
    sys.path.insert(0, str(base_dir))
    sys.path.insert(0, str(base_dir / "engine"))
    from config.path_resolver import load_paths_config
    paths_cfg = load_paths_config(paths_json)
        
    resolved_view = normalize_view_id(pb.view)
    goal_side = getattr(pb, "goal_side", None)
    if playbook_type == "lineup":
        _explicit_lu_team = str(getattr(pb, "lineup_team", None) or "").strip().lower()
        if _explicit_lu_team in ("home", "away"):
            goal_side = _explicit_lu_team
    if not goal_side or (goal_side == "home" and ("away" in str(pb.view).lower() or getattr(pb, "is_away_goal", False))):
        if getattr(pb, "is_away_goal", False) or "away" in str(pb.view).lower():
            goal_side = "away"
        else:
            goal_side = "home"
    if hasattr(pb, "goal_side"):
        setattr(pb, "goal_side", goal_side)
    if hasattr(pb, "is_away_goal"):
        setattr(pb, "is_away_goal", (goal_side == "away"))
    bg_ctx = resolve_background({
        "view_id": resolved_view,
        "original_view_id": pb.view,
        "goal_side": goal_side,
    }, paths_cfg)
    bg_ctx["player_scale"] = float(getattr(pb, "player_scale", 1.0))
    bg_ctx["paths_cfg"] = paths_cfg
    pitch = Pitch(bg_ctx=bg_ctx)

    # Dynamischer Resolver-Lookup
    try:
        if playbook_type == "open_play":
            resolver_module = importlib.import_module("pipeline.resolvers.open_play_resolver")
            build_timeline_fn = getattr(resolver_module, "build_open_play_timeline")
        else:
            resolver_module = importlib.import_module(f"pipeline.resolvers.{playbook_type}_timeline")
            build_timeline_fn = getattr(resolver_module, f"build_{playbook_type}_timeline")
    except (ImportError, AttributeError) as e:
        raise ValueError(f"Kein Resolver für Playbook-Typ '{playbook_type}' gefunden: {e}")
        
    tl = build_timeline_fn(pb, pitch, resolved_view, bg_ctx)
    if playbook_type != "lineup":
        from pipeline.core.tactical_ambient import enforce_all_players_min_separation
        _scorer_eid = str((tl.get("goal_event") or {}).get("scorer_id") or "").strip()
        _prot_eids = {x for x in (_scorer_eid, "player_shooter", "player_striker", "player_gk") if x}
        for _ent_p in (tl.get("entities") or []):
            if _ent_p.get("is_defender_matchup") and _ent_p.get("matchup_mode") == "aerial_challenge":
                _prot_eids.add(str(_ent_p.get("entity_id") or ""))
        if playbook_type == "open_play":
            from pipeline.resolvers.open_play_steps import resolve_actor_id
            tracks = getattr(pb, "player_tracks", None) or {}
            bound_actor = getattr(getattr(pb, "ball_spawn", None), "actor_id", None)
            if bound_actor:
                track = tracks.get(bound_actor)
                _prot_eids.add(f"player_{resolve_actor_id(track.player_id if track else bound_actor, pb)}")
            for step in getattr(pb, "steps", []) or []:
                if getattr(step, "step_type", "") != "tackle":
                    continue
                _prot_eids.add(f"player_{resolve_actor_id(step.actor, pb, default_role='striker')}")
                _prot_eids.add(f"player_{resolve_actor_id(step.secondary_actor, pb, default_role='defender')}")
            for track_key, track in tracks.items():
                track_pid = getattr(track, "player_id", None) or track_key
                _prot_eids.add(f"player_{resolve_actor_id(track_pid, pb)}")
            for entity in tl.get("entities") or []:
                if any(action.get("action_id") == "get_tackled" for action in entity.get("actions") or []):
                    _prot_eids.add(str(entity.get("entity_id") or ""))
        enforce_all_players_min_separation(tl.get("entities") or [], pitch, min_dist_m=1.45, protected_eids=_prot_eids)
        # Re-enforce 9.15m dead-ball clearance after min-separation so no defender is nudged back inside 9.15m
        _fk_meta_post = (tl.get("metadata") or {}).get("free_kick_deadball")
        if isinstance(_fk_meta_post, dict) and _fk_meta_post.get("fk_pos"):
            from pipeline.resolvers.open_play_steps import enforce_free_kick_915m_clearance
            enforce_free_kick_915m_clearance(
                tl.get("entities") or [],
                fk_pos=(float(_fk_meta_post["fk_pos"][0]), float(_fk_meta_post["fk_pos"][1])),
                t_kick=float(_fk_meta_post.get("t_kick", 0.733)),
                defending_club=str(_fk_meta_post.get("defending_club") or ""),
                pitch=pitch,
            )
        from pipeline.core.action_hubs import insert_hub_bridges_into_timeline
        insert_hub_bridges_into_timeline(tl)
        
    virtual_camera = None
    if (playbook_type not in ("lineup", "penalty", "freekick", "free_kick", "corner")
            and getattr(pb, "aspect_ratio", None) == "9:16"
            and getattr(pb, "camera_mode", "") != "static"):
        from pipeline.broadcast_camera import build_broadcast_camera
        virtual_camera = build_broadcast_camera(tl, pitch, getattr(pb, "zoom_multiplier", 1.0))
    if virtual_camera:
        tl["camera_track"] = virtual_camera
        tl["camera_track_source"] = "virtual_broadcast"
        tl["camera_mode"] = "follow"
        tl["compensate_target_depth"] = False
    elif "camera_track" in tl and hasattr(pb, "zoom_multiplier"):
        for kf in tl["camera_track"]:
            if "zoom" in kf:
                kf["zoom"] = round(kf["zoom"] * pb.zoom_multiplier, 3)
                
    if hasattr(pb, "aspect_ratio"):
        tl["render"]["aspect_ratio"] = pb.aspect_ratio
        
    mc_dict = pb.match_context.model_dump() if (hasattr(pb, "match_context") and pb.match_context) else {}
    raw_mc_in = playbook_data.get("match_context") if isinstance(playbook_data.get("match_context"), dict) else {}
    if not mc_dict.get("home_team") and getattr(pb, "home_team", ""):
        mc_dict["home_team"] = getattr(pb, "home_team", "")
    if not mc_dict.get("away_team") and getattr(pb, "away_team", ""):
        mc_dict["away_team"] = getattr(pb, "away_team", "")

    # Sync top-level match_minute / time_str into match_context when explicit time_str is absent or still default
    raw_time_explicit = raw_mc_in.get("time_str")
    top_min = playbook_data.get("time_str") or playbook_data.get("match_minute")
    if top_min is not None and str(top_min).strip():
        cur_t = str(mc_dict.get("time_str") or "").strip()
        if (not raw_time_explicit) or (cur_t in ("", "45:00", "00:00")):
            norm_t = str(top_min).strip().replace("'", "")
            if norm_t and ":" not in norm_t and "+" not in norm_t and norm_t.isdigit():
                norm_t = f"{int(norm_t):02d}:00"
            mc_dict["time_str"] = norm_t

    # Sync top-level score ("1:0" / "1 - 0") or home_score / away_score into match_context
    has_explicit_mc_score = ("home_score" in raw_mc_in) or ("away_score" in raw_mc_in)
    if not has_explicit_mc_score:
        top_score_str = playbook_data.get("score")
        if isinstance(top_score_str, str) and top_score_str.strip():
            import re as _re_mc
            _sm = _re_mc.search(r"(\d+)\s*[:\-–]\s*(\d+)", top_score_str.strip())
            if _sm:
                mc_dict["home_score"] = int(_sm.group(1))
                mc_dict["away_score"] = int(_sm.group(2))
        if playbook_data.get("home_score") is not None:
            mc_dict["home_score"] = int(playbook_data["home_score"])
        if playbook_data.get("away_score") is not None:
            mc_dict["away_score"] = int(playbook_data["away_score"])

    if mc_dict:
        tl["render"]["match_context"] = mc_dict
        
    tl["playbook"] = pb.model_dump() if hasattr(pb, "model_dump") else (pb if isinstance(pb, dict) else getattr(pb, "__dict__", {}))
    role_fields = (
        "shooter_id", "passer_id", "receiver_id", "target_player_id",
        "attacking_players",
        "run_mode",
        "goalkeeper_id", "defender_id", "initial_shooter_id",
        "second_shooter_id", "rebound_shooter_id", "body_part",
        "gk_fake_side_step", "gk_speculate_side",
        "is_own_goal", "assist_name", "outcome",
    )
    _is_rebound_goal = bool((tl.get("goal_event") or {}).get("is_rebound", False))
    for field in role_fields:
        if field in playbook_data and playbook_data[field] is not None:
            tl["playbook"][field] = playbook_data[field]
            if field == "body_part" and _is_rebound_goal:
                continue
            tl["render"][field] = playbook_data[field]

    raw_finish_type = playbook_data.get("raw_finish_type")
    if raw_finish_type:
        tl["playbook"]["finish_type"] = raw_finish_type
        tl["render"]["finish_type"] = raw_finish_type

    cast = getattr(pb, "cast", None)
    if cast is not None:
        cast_role_map = {
            "shooter_id": getattr(cast, "striker", None) or getattr(cast, "shooter", None),
            "passer_id": getattr(cast, "passer", None) or getattr(cast, "kicker", None),
            "receiver_id": getattr(cast, "short_receiver", None) or getattr(cast, "attacker", None),
            "goalkeeper_id": getattr(cast, "gk", None),
            "defender_id": getattr(cast, "defender", None),
            "initial_shooter_id": getattr(cast, "shooter", None),
            "rebound_shooter_id": getattr(pb, "followup_player", None) or getattr(cast, "striker", None) or getattr(cast, "shooter", None),
        }
        for field, value in cast_role_map.items():
            if value and field not in tl["render"]:
                tl["render"][field] = value
                tl["playbook"][field] = value
    tl["render"]["view_id"] = resolved_view
    goal_side = getattr(pb, "goal_side", None) or ("away" if getattr(pb, "is_away_goal", False) else "home")
    tl["render"]["goal_side"] = goal_side
    tl["render"]["is_away_goal"] = (goal_side == "away")
    if "world" in tl:
        tl["world"]["goal_side"] = goal_side
        tl["world"]["is_away_goal"] = (goal_side == "away")
    tl["render"]["home_team"] = getattr(pb, "home_team", "")
    tl["render"]["away_team"] = getattr(pb, "away_team", "")
    tl["render"]["attacking_team"] = getattr(pb, "attacking_team", "")
    if "goal_event" in tl:
        tl["render"]["goal_event"] = tl["goal_event"]
        _ge_ast = tl["goal_event"]
        if (
            isinstance(_ge_ast, dict)
            and bool(_ge_ast.get("is_goal", False))
            and not bool(_ge_ast.get("is_own_goal", False))
            and _ge_ast.get("assist_name")
            and not tl["render"].get("assist_name")
        ):
            tl["render"]["assist_name"] = _ge_ast["assist_name"]
    tl["render"]["playbook_type"] = playbook_type
    if playbook_type == "lineup":
        tl["render"]["home_formation"] = pb.cast.home_team.formation
        tl["render"]["away_formation"] = pb.cast.away_team.formation

    overlay_obj = getattr(pb, "overlay", None)
    if overlay_obj is None:
        if playbook_type == "lineup":
            overlay_dict = {
                "style": "lineup",
                "show_formation": True,
                "show_clock": False,
                "show_score": False,
                "show_flags": True,
                "show_team_names": True
            }
        else:
            overlay_dict = {
                "style": "scoreboard",
                "show_formation": False,
                "show_clock": True,
                "show_score": True,
                "show_flags": True,
                "show_team_names": True
            }
    else:
        overlay_dict = overlay_obj.model_dump()
    
    # Merge with existing overlay data (like info_text from freekick_timeline)
    existing_overlay = tl["render"].get("overlay", {})
    # Update overlay_dict with existing_overlay so that existing_overlay takes precedence!
    overlay_dict.update(existing_overlay)
    
    badge_mode = getattr(pb, "badge_mode", None) or playbook_data.get("badge_mode") or "stylized"
    tl["render"]["badge_mode"] = badge_mode
    if "badge_mode" not in overlay_dict:
        overlay_dict["badge_mode"] = badge_mode
        
    tl["render"]["overlay"] = overlay_dict
    
    tl["render"]["preview_png"] = getattr(pb, "preview_png", False)
    tl["render"]["preview_sec"] = getattr(pb, "preview_sec", 0.0)
    tl["render"]["celebration_closeup"] = bool(
        getattr(pb, "celebration_closeup", playbook_data.get("celebration_closeup", False))
    )
    tl["render"]["celebration_transition"] = str(
        getattr(pb, "celebration_transition", playbook_data.get("celebration_transition", "wipe")) or "wipe"
    )
    tl["render"]["celebration_style"] = str(
        getattr(pb, "celebration_style", playbook_data.get("celebration_style", "auto")) or "auto"
    )
    _display_ov = getattr(pb, "player_display_overrides", None)
    if _display_ov is None and isinstance(playbook_data, dict):
        _display_ov = playbook_data.get("player_display_overrides")
    if _display_ov:
        tl["render"]["player_display_overrides"] = _display_ov

    _team_disp_ov = getattr(pb, "team_display_overrides", None)
    if _team_disp_ov is None and isinstance(playbook_data, dict):
        _team_disp_ov = playbook_data.get("team_display_overrides")
    if _team_disp_ov:
        tl["render"]["team_display_overrides"] = dict(_team_disp_ov)

    # Resolve UI elements here so it is part of the final timeline
    assets_root = Path(paths_cfg["assets_root"])
    ui_elements = build_ui_elements(tl["render"], paths_cfg, assets_root, bg_ctx)
    if ui_elements:
        tl["ui_elements"] = ui_elements

    if hasattr(pb, "audio") and pb.audio:
        tl["audio_settings"] = pb.audio.model_dump()
    else:
        tl["audio_settings"] = {
            "enabled": getattr(pb, "audio_enabled", True),
            "ambient_volume": getattr(pb, "ambient_volume", 0.22),
            "sfx_volume": getattr(pb, "sfx_volume", 0.8),
            "commentary_enabled": getattr(pb, "commentary_enabled", False),
            "commentary_volume": getattr(pb, "commentary_volume", 0.85),
        }

    # Canonical events[] mirror (Liveticker / Multi-Event preparation; leaves goal_event 100% intact)
    if isinstance(tl.get("goal_event"), dict) and tl["goal_event"] and not tl.get("events"):
        _ge = tl["goal_event"]
        _is_g = bool(_ge.get("is_goal", False))
        _is_og = bool(_ge.get("is_own_goal", False) or tl["render"].get("is_own_goal", False))
        _out = str(_ge.get("outcome") or tl["render"].get("outcome") or ("goal" if _is_g else "non_goal")).strip().lower()
        tl["render"]["outcome"] = "goal" if _is_g else _out
        if _is_og and _is_g:
            _ev_type = "own_goal"
        elif _is_g:
            _ev_type = "goal"
        elif _out in ("gk_catch", "gk_block", "saved", "save"):
            _ev_type = "save"
        elif _out == "defender_block":
            _ev_type = "block"
        else:
            _ev_type = "miss"
        _ast_name = "" if (_is_og or not _is_g) else str(_ge.get("assist_name") or tl["render"].get("assist_name") or "").strip()
        _ast_id = "" if (_is_og or not _is_g) else str(_ge.get("assist_id") or _ast_name).strip()
        tl["events"] = [
            {
                "type": _ev_type,
                "t_event": round(float(_ge.get("t_goal") or _ge.get("t_event") or 0.0), 3),
                "t_shot": round(float(_ge.get("t_shot") or _ge.get("t_kick") or 0.0), 3),
                "outcome": _out,
                "is_goal": _is_g,
                "team": str(_ge.get("scoring_team") or tl["render"].get("attacking_team") or ""),
                "scorer_id": str(_ge.get("scoring_player") or _ge.get("scorer_id") or ""),
                "assist_id": _ast_id,
                "assist_name": _ast_name,
                "source": "goal_event",
            }
        ]

    if isinstance(playbook_data, dict) and isinstance(playbook_data.get("meta"), dict) and playbook_data["meta"]:
        tl.setdefault("meta", {}).update(playbook_data["meta"])

    return tl

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--playbook", required=True)
    ap.add_argument("--out_timeline", required=True)
    args = ap.parse_args()
    
    with open(args.playbook, "r", encoding="utf-8-sig") as f:
        raw_pb = json.load(f)
        
    tl = generate_timeline_from_playbook(raw_pb)
        
    with open(args.out_timeline, "w", encoding="utf-8") as f:
        json.dump(tl, f, indent=2)
