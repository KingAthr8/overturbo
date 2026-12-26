#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

from core.common import load_json, require, save_json, normalize_view_id, resolve_club_logo_path
from core.background import resolve_background
from core.player_segments import build_player_layers
from core.pitch import Pitch
from core.props_resolver import build_prop_layers
from core.props_resolver import _sample_anim_at_time
from core.composite_builder import build_composite_job
from core.common import require, resolve_action_path


_GOAL_AND_NET_LAYER_PREFIXES = ("bg_goal_frame_", "bg_goal_mask_", "bg_net_")


def _layer_sort_key(layer: dict[str, Any]) -> tuple[int, float]:
    """Z-sort key: real bg_* in bucket 0, contact_shadow_* in bucket 1, content + goal/net layers strictly by z_index in bucket 2."""
    lname = str(layer.get("name", ""))
    placement = layer.get("placement", {})
    if "z_index" in placement:
        z_val = float(placement["z_index"])
    else:
        pos = layer.get("anim", {}).get("pos", [])
        z_val = float(pos[0]["y"]) if pos else 0.0
    if lname.startswith("contact_shadow_"):
        return (1, z_val)
    if lname.startswith("bg_") and not lname.startswith(_GOAL_AND_NET_LAYER_PREFIXES):
        return (0, z_val)
    return (2, z_val)


def _build_inline_sequence(entity: dict[str, Any], actions_dir: Path) -> list[dict[str, Any]]:
    from core.action_playback import apply_playback_anchor_swap, resolve_source_action
    seq = []
    for act in entity.get("actions", []):
        act_id = act["action_id"]
        src_act_id = resolve_source_action(act_id)
        cfg_path = resolve_action_path(actions_dir, src_act_id)
        if not cfg_path.exists() and src_act_id != act_id:
            cfg_path = resolve_action_path(actions_dir, act_id)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Action config missing: {cfg_path}")
        action_cfg = load_json(cfg_path)
        if src_act_id != act_id:
            action_cfg = apply_playback_anchor_swap(action_cfg, act_id)

        routes_arr = act.get("routes") or act.get("route") or []
        step = {
            "action_id": act_id,
            "until_event": act.get("until_event"),
            "loop": bool(act.get("loop", act.get("loop_allowed", False))),
            "loop_allowed": bool(act.get("loop_allowed", act.get("loop", False))),
            "action_cfg": action_cfg,
            "events": act.get("events", []),
            "route": routes_arr,
            "routes": routes_arr,
            "rot": act.get("rot", [])
        }
        
        if "start_frame" in act:
            step["start_frame"] = act["start_frame"]
        if "freeze" in act:
            step["freeze"] = bool(act["freeze"])
        if "freeze_frame" in act:
            step["freeze_frame"] = act["freeze_frame"]
            
        if "duration_sec" in act:
            step["duration_sec"] = float(act["duration_sec"])
        if "view" in act:
            step["view"] = str(act["view"])
        if "ball_foil_action" in act:
            step["ball_foil_action"] = str(act["ball_foil_action"])
        frame_sequence = act.get("frame_sequence")
        if isinstance(frame_sequence, list) and frame_sequence:
            action_fps = float((step["action_cfg"].get("timing") or {}).get("fps", 30.0) or 30.0)
            frame_duration = 1.0 / action_fps
            for frame in frame_sequence:
                frame_step = dict(step)
                frame_step["start_frame"] = int(frame)
                frame_step["duration_sec"] = frame_duration
                frame_step["routes"] = [
                    {"t": 0.0, "x": 0.0, "y": 0.0},
                    {"t": frame_duration, "x": 0.0, "y": 0.0},
                ]
                frame_step["route"] = frame_step["routes"]
                seq.append(frame_step)
        else:
            seq.append(step)
    return seq


def _stamp_sequence_times(sequence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Add absolute t_start/t_end to expanded sequence steps.
    """
    out: list[dict[str, Any]] = []
    t_cursor = 0.0

    for step in sequence:
        dur = float(step["duration_sec"])
        s = dict(step)
        s["t_start"] = round(t_cursor, 4)
        s["t_end"] = round(t_cursor + dur, 4)
        out.append(s)
        t_cursor += dur

    return out


def _collect_events(sequence: list[dict[str, Any]], fps: float) -> dict[str, float]:
    """
    Reads step-local events from expanded sequence and converts them to global seconds.

    Expected step shape:
      {
        "t_start": 1.6667,
        "action_cfg": {"timing": {"frame_start": 0, ...}},
        "events": [{"event_id": "kick_contact", "frame": 23}]
      }
    """
    event_times: dict[str, float] = {}

    for step in sequence:
        t_start = float(step.get("t_start", 0.0))
        action_cfg = step.get("action_cfg") or {}
        timing = action_cfg.get("timing") or {}
        frame_start = int(timing.get("frame_start", 0))
        step_events = step.get("events") or []

        for ev in step_events:
            event_id = str(ev["event_id"])
            frame_local = int(ev["frame"])

            # local frame index within action
            frame_offset = max(0, frame_local - frame_start)
            t_event = t_start + (frame_offset / float(fps))
            event_times[event_id] = round(t_event, 4)

    return event_times


def _resolve_prop_mode_timeline(
    prop_ref: dict[str, Any],
    event_times: dict[str, float],
    duration_sec: float,
) -> list[dict[str, Any]]:
    """
    Converts timeline.props[].mode_timeline into explicit timed prop segments.

    Important:
    - item-level overrides like anchor_source must survive
    - so we merge the full item into the resolved segment
    """
    raw = prop_ref.get("mode_timeline") or []

    if not raw:
        if "prop_mode_id" in prop_ref:
            return [
                {
                    **prop_ref,
                    "prop_mode_id": prop_ref["prop_mode_id"],
                    "t_start": 0.0,
                    "t_end": float(duration_sec),
                }
            ]
        return []

    out: list[dict[str, Any]] = []

    for item in raw:
        # start with base prop
        seg = dict(prop_ref)

        # IMPORTANT:
        # carry all item-specific overrides into the segment
        seg.update(item)

        # normalize required mode field
        seg["prop_mode_id"] = item.get("prop_mode_id", seg.get("prop_mode_id", "ball_still"))

        # start
        if "t_start" in item:
            seg["t_start"] = float(item["t_start"])
        elif "after_event" in item:
            ev = str(item["after_event"])
            if ev not in event_times:
                raise KeyError(f"mode_timeline references unknown event '{ev}'")
            seg["t_start"] = float(event_times[ev])
        else:
            seg["t_start"] = 0.0

        # end
        if "t_end" in item:
            seg["t_end"] = float(item["t_end"])
        elif "until_event" in item:
            ev = str(item["until_event"])
            if ev not in event_times:
                raise KeyError(f"mode_timeline references unknown event '{ev}'")
            seg["t_end"] = float(event_times[ev])
        else:
            seg["t_end"] = float(duration_sec)

        # clamp / normalize
        seg["t_start"] = max(0.0, min(float(duration_sec), float(seg["t_start"])))
        seg["t_end"] = max(float(seg["t_start"]), min(float(duration_sec) + 10.0, float(seg["t_end"])))

        # NEU: Event-Zeiten für Animationen (rot/pos/scale) automatisch auflösen.
        # Wir berechnen den Wert als lokales `t` relativ zum `t_start` des Segments,
        # da `_shift_layer_times` diese später wieder in die globale Zeitleiste schiebt.
        for anim_key in ("rot", "pos", "scale"):
            if anim_key in seg:
                new_anim = []
                for k in seg[anim_key]:
                    new_k = dict(k)
                    if "t_event" in new_k:
                        ev = str(new_k.pop("t_event"))
                        if ev not in event_times:
                            raise KeyError(f"Anim key references unknown event '{ev}'")
                        ev_t = float(event_times[ev]) + float(new_k.pop("t_offset", 0.0))
                        new_k["t"] = max(0.0, ev_t - seg["t_start"])
                    new_anim.append(new_k)
                seg[anim_key] = new_anim

        out.append(seg)

    return out


def _shift_layer_times(layer: dict[str, Any], seg_t0: float, seg_t1: float) -> dict[str, Any]:
    """
    Takes a layer returned for local segment duration [0..seg_len]
    and shifts it into global timeline time [seg_t0..seg_t1].
    """
    shifted = dict(layer)
    shifted["t_start"] = round(float(seg_t0), 4)
    shifted["t_end"] = round(float(seg_t1), 4)

    anim = dict(shifted.get("anim") or {})
    for key_name in ("pos", "rot", "scale"):
        if key_name in anim:
            new_keys = []
            for k in anim[key_name]:
                new_k = dict(k)
                new_k["t"] = round(float(seg_t0) + float(k["t"]), 4)
                new_keys.append(new_k)
            anim[key_name] = new_keys

    shifted["anim"] = anim
    return shifted


def _build_camera_track(
    camera_track_def: list[dict[str, Any]],
    event_times: dict[str, float],
    all_layers: list[dict[str, Any]],
    duration_sec: float,
    out_w: int = 2560,
    out_h: int = 1440,
    view_id: str = "",
    playbook_type: str = "",
) -> dict[str, Any]:
    """
    Calculates the camera track (pan and zoom) by resolving event times and 
    following target entities across their layer segments.
    """
    camera = {
        "w": out_w, 
        "h": out_h,
        "anim": { "pos": [], "zoom": [] }
    }
    
    # Vorab-Gruppierung der Layer nach entity_id (z.B. ball_still + ball_shot)
    layers_by_entity = {}
    for L in all_layers:
        ent = L.get("entity_id") or L.get("prop_entity_id")
        if ent:
            layers_by_entity.setdefault(ent, []).append(L)

    camera_kfs_resolved = []
    for kf in camera_track_def:
        if "t_event" in kf:
            ev = str(kf["t_event"])
            if ev not in event_times:
                raise KeyError(f"camera_track references unknown event '{ev}'")
            t_val = float(event_times[ev]) + float(kf.get("t_offset", 0.0))
        else:
            t_val = float(kf["t"])
        camera_kfs_resolved.append((t_val, kf))
    
    # Sort keyframes by time
    camera_kfs_resolved.sort(key=lambda x: x[0])

    for i, (t_val, kf) in enumerate(camera_kfs_resolved):
        zoom_val = float(kf.get("zoom", 1.0))
        target_id = kf.get("target_id")
        ease_val = str(kf.get("ease", "ease_in_out"))
        x_val, y_val = float(kf.get("x", 0.0)), float(kf.get("y", 0.0))
        offset_x, offset_y = float(kf.get("offset_x", 0.0)), float(kf.get("offset_y", 0.0))

        # Helper to get target pos at a specific time
        def get_target_pos(tid, eval_t):
            al = None
            for L in layers_by_entity.get(tid, []):
                if float(L.get("t_start", 0)) <= eval_t <= float(L.get("t_end", duration_sec)):
                    al = L
                    break
            if not al and len(layers_by_entity.get(tid, [])) > 0:
                al = min(layers_by_entity[tid], key=lambda l: min(abs(eval_t - float(l.get("t_start", 0))), abs(eval_t - float(l.get("t_end", duration_sec)))))
            if al and "pos" in al.get("anim", {}):
                return _sample_anim_at_time(al["anim"]["pos"], eval_t, "x"), _sample_anim_at_time(al["anim"]["pos"], eval_t, "y")
            return 0.0, 0.0

        if target_id and target_id in layers_by_entity:
            sample_t = 0.0 if kf.get("lock_to_spawn") else t_val
            x_val, y_val = get_target_pos(target_id, sample_t)
                        
        camera["anim"]["pos"].append({
            "t": t_val,
            "x": x_val + offset_x,
            "y": y_val + offset_y,
            "ease": ease_val,
            **({"pin_camera": True} if kf.get("pin_camera") else {}),
        })
        camera["anim"]["zoom"].append({"t": t_val, "zoom": zoom_val, "ease": ease_val})
        
        # If continuous follow, sample every 0.1s until the next keyframe or duration_sec
        if kf.get("continuous_follow") and target_id and target_id in layers_by_entity:
            end_t = camera_kfs_resolved[i+1][0] if i + 1 < len(camera_kfs_resolved) else duration_sec
            step = 0.1
            curr_t = t_val + step
            while curr_t < end_t - 0.01:
                cx, cy = get_target_pos(target_id, curr_t)
                camera["anim"]["pos"].append({"t": curr_t, "x": cx + offset_x, "y": cy + offset_y, "ease": "linear"})
                # We don't interpolate zoom here, piecewise zoom handles that
                curr_t += step

    camera["anim"]["pos"] = sorted(camera["anim"]["pos"], key=lambda k: k["t"])
    camera["anim"]["zoom"] = sorted(camera["anim"]["zoom"], key=lambda k: k["t"])

    try:
        from pipeline.core.vector_math import smooth_camera_trajectory
        # Line-up-Kameras & explizite/spärliche Keyframe-Tracks niemals mit breitem Radius
        # glätten (sonst werden Goal-Impact-Keyframes wie x=433px in side_view um 350px verzogen!).
        has_dense_follow = any(
            bool(kf.get("continuous_follow")) and bool(kf.get("target_id"))
            for kf in camera_track_def
        )
        is_lineup_cam = (str(playbook_type).lower() == "lineup")
        if has_dense_follow and not is_lineup_cam and len(camera["anim"]["pos"]) >= 16:
            orig_pos = camera["anim"]["pos"]
            if "side" in str(view_id).lower():
                smoothed = smooth_camera_trajectory(orig_pos, sigma=1.6, radius=3)
            else:
                smoothed = smooth_camera_trajectory(orig_pos, sigma=1.0, radius=2)
            # Gepinnte Goal-/Impact-Keyframes niemals weg-glätten!
            for idx_p, orig_kf in enumerate(orig_pos):
                if orig_kf.get("pin_camera"):
                    smoothed[idx_p]["x"] = orig_kf["x"]
                    smoothed[idx_p]["y"] = orig_kf["y"]
            camera["anim"]["pos"] = smoothed
        # Internes Flag wieder entfernen, damit das Output-JSON sauber bleibt
        for p_kf in camera["anim"]["pos"]:
            p_kf.pop("pin_camera", None)
    except Exception:
        pass

    # Strikte 2560x1440 Canvas-Grenzabsicherung (verhindert schwarze Ränder bei Zoom/Pan)
    try:
        from pipeline.playbook_helpers import clamp_camera_center_to_canvas
        aspect_str = "9:16" if out_h > out_w else "16:9"
        zoom_keys = camera["anim"]["zoom"]
        for p_kf in camera["anim"]["pos"]:
            z_at_t = _sample_anim_at_time(zoom_keys, float(p_kf["t"]), "zoom") if zoom_keys else 1.0
            cx, cy = clamp_camera_center_to_canvas(
                float(p_kf["x"]),
                float(p_kf["y"]),
                max(1.0, float(z_at_t)),
                aspect_ratio=aspect_str,
                canvas_w=2560.0,
                canvas_h=1440.0,
            )
            p_kf["x"] = cx
            p_kf["y"] = cy
    except Exception:
        pass
    
    return camera


def _handle_dynamic_background(
    bg_ctx: dict[str, Any],
    assets_root: Path,
    home_club: str = "",
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """
    Checks for a crowd video corresponding to the view (side_view / front_view), or builds
    the cached dark night-stadium floodlight backdrop plate for `goal_review` so the sky
    above the crossbar is never pitch black and stays strictly below bg_net (z=1750) / goal_post (z=1950).
    """
    bg_view = normalize_view_id(str(bg_ctx.get("view_id", "")))
    if bg_view == "goal_review":
        try:
            from pipeline.core.goal_review_assets import build_goal_review_stadium_plate
            project_root = assets_root.parent if assets_root.name == "assets" else assets_root
            plate_path = build_goal_review_stadium_plate(
                club_id=str(home_club or "neutral").strip().lower() or "neutral",
                project_root=project_root,
            )
            if plate_path and plate_path.is_file():
                return None, {"bg_src": plate_path.as_posix()}
        except Exception as exc:
            print(f"[Composite] Warnung goal_review Nachtstadion-Plate Fallback auf pitch.png: {exc}", flush=True)
        return None, {}

    crowd_video_path = None
    
    if bg_view == "side_view":
        crowd_video_path = assets_root / "backgrounds" / "crowd_side_left.mp4"
    elif bg_view == "front_view":
        crowd_video_path = assets_root / "backgrounds" / "crowd_goal_front.mp4"
        
    if crowd_video_path and crowd_video_path.exists():
        pitch_overlay_layer = {
            "name": f"bg_pitch_overlay_{bg_view}",
            "png": bg_ctx["bg_src"],
            "src": {"type": "png_single", "png": bg_ctx["bg_src"]},
            "placement": {"kind": "fullscreen", "scale_mul": 1.0, "use_projection_scale": False},
            "anim": {"pos": [{"t": 0.0, "x": 0.0, "y": 0.0}]},
            "t_start": 0.0,
            "t_end": float(bg_ctx.get("duration_sec", 10.0)),
        }
        bg_ctx_updates = {
            "bg_src": crowd_video_path.as_posix(),
            "bg_loop": True
        }
        return pitch_overlay_layer, bg_ctx_updates

    return None, {}


def _build_goal_mask_layer(bg_view: str, assets_root: Path, duration_sec: float) -> dict[str, Any] | None:
    """Builds the legacy goal mask layer which is Y-sorted with other content."""
    normalized_view = normalize_view_id(str(bg_view))
    goal_mask_path = None
    if normalized_view == "front_view":
        possible_paths = [
            assets_root / "backgrounds" / "front_view" / "3.png",
            assets_root / "backgrounds" / "goal_front_mask.png",
            assets_root / "bg" / "goal_front_mask.png",
            assets_root / "overlay" / "goal_front_mask.png",
        ]
        goal_mask_path = next((p for p in possible_paths if p.exists()), None)
    elif normalized_view == "side_view":
        possible_paths = [
            assets_root / "backgrounds" / "side_view" / "3.png",
            assets_root / "backgrounds" / "side_view" / "goals.png",
            assets_root / "backgrounds" / "goals_side_mask.png",
            assets_root / "overlay" / "goals_side_mask.png"
        ]
        goal_mask_path = next((p for p in possible_paths if p.exists()), None)
        
    if goal_mask_path:
        mask_z_index = 1800.0 if normalized_view == "front_view" else 2950.0
        return {
            "name": f"bg_goal_mask_{bg_view}",
            "png": goal_mask_path.as_posix(),
            "src": {"type": "png_single", "png": goal_mask_path.as_posix()},
            "placement": {"kind": "fullscreen", "scale_mul": 1.0, "use_projection_scale": False, "z_index": mask_z_index},
            "anim": {"pos": [{"t": 0.0, "x": 0.0, "y": 0.0}]},
            "t_start": 0.0,
            "t_end": float(duration_sec),
        }
    return None


def _build_goal_and_net_layers(
    bg_view: str,
    assets_root: Path,
    duration_sec: float,
    prop_layers: list[dict[str, Any]],
    render_cfg: dict[str, Any],
    timeline: dict[str, Any],
) -> list[dict[str, Any]]:
    """Builds the goal frame and net layers.

    In front_view:
      - Net layer (z=1750.0):
          * Static net.png before impact.
          * If a goal is scored, animated wobble sequence matching impact zone at t_goal.
          * Static net.png after wobble ends.
          * If no goal, static net.png for the full duration.
      - Goal frame layer (z=1800.0):
          * Rigid goal.png (posts and crossbar) placed behind ball in net and behind GK.
      - Ball in net sits at z=1850..1900.
      - Goalkeeper sits at z=2000.
    In side_view (or fallback):
      - Uses 3.png as before (z=2950.0 for side_view, 1800.0 for fallback).
    """
    normalized_view = normalize_view_id(str(bg_view))
    if normalized_view == "side_view":
        sv_dir = assets_root / "backgrounds" / "side_view"
        gs = str(render_cfg.get("goal_side") or (timeline.get("world", {}) if timeline else {}).get("goal_side") or "home").lower()
        subfolder = "away_side" if gs == "away" else "home_side"
        net_cand = sv_dir / subfolder / f"net_{subfolder}.png"
        goal_cand = sv_dir / subfolder / f"goal_{subfolder}.png"
        if net_cand.exists() and goal_cand.exists():
            net_path = net_cand
            goal_path = goal_cand
        else:
            net_path = sv_dir / "net.png"
            goal_path = sv_dir / "goals.png"
        wobble_root = sv_dir / "net_wobble"
        z_net = 2940.0
        z_goal = 2950.0
        goal_frame_name = f"bg_goal_mask_{bg_view}"
        if not (net_path.exists() and goal_path.exists()):
            old_layer = _build_goal_mask_layer(bg_view, assets_root, duration_sec)
            return [old_layer] if old_layer else []
    elif normalized_view == "goal_review":
        net_path = assets_root / "backgrounds" / "goal_review" / "net.png"
        goal_path = assets_root / "backgrounds" / "goal_review" / "goal_post.png"
        wobble_root = assets_root / "backgrounds" / "goal_review" / "net_wobble"
        # SSOT Z-Order für goal_review:
        # tinted_crowd (bg 0) -> pitch (bg 1) -> net/net_wobble (1750) -> ball_in_goal (1850..1900)
        # -> goal_post (1950) -> GK / Spieler (2000+) & Ball vor Torlinie (3100+)
        z_net = 1750.0
        z_goal = 1950.0
        goal_frame_name = f"bg_goal_frame_{bg_view}"
        if not (net_path.exists() and goal_path.exists()):
            old_layer = _build_goal_mask_layer(bg_view, assets_root, duration_sec)
            return [old_layer] if old_layer else []
    elif normalized_view == "front_view":
        net_path = assets_root / "backgrounds" / "front_view" / "net.png"
        goal_path = assets_root / "backgrounds" / "front_view" / "goal.png"
        wobble_root = assets_root / "backgrounds" / "front_view" / "net_wobble"
        z_net = 1750.0
        z_goal = 1950.0
        goal_frame_name = f"bg_goal_frame_{bg_view}"
        if not (net_path.exists() and goal_path.exists()):
            old_layer = _build_goal_mask_layer(bg_view, assets_root, duration_sec)
            return [old_layer] if old_layer else []
    else:
        old_layer = _build_goal_mask_layer(bg_view, assets_root, duration_sec)
        return [old_layer] if old_layer else []

    try:
        from pipeline.physics.net_wobble import get_net_wobble_zone
    except ImportError:
        def get_net_wobble_zone(t: str) -> str:
            t = str(t).lower()
            if "left" in t:
                return "top_left" if any(k in t for k in ("corner", "high", "top", "crossbar")) else "bottom_left"
            if "right" in t:
                return "top_right" if any(k in t for k in ("corner", "high", "top", "crossbar")) else "bottom_right"
            return "middle_high" if any(k in t for k in ("high", "top", "crossbar")) else "middle"

    # Detect goal impact event, time, and target zone
    is_goal = False
    t_goal = 0.0
    zone = "middle"

    goal_event = render_cfg.get("goal_event") or timeline.get("goal_event")
    if goal_event:
        is_goal = bool(goal_event.get("is_goal", True))
        t_goal = float(goal_event.get("t_goal", 0.0))
        target_name = goal_event.get("target") or goal_event.get("zone", "middle")
        zone = get_net_wobble_zone(str(target_name))
    else:
        ball_goal_layer = next(
            (l for l in prop_layers if float(l.get("placement", {}).get("z_index", 0.0)) in (1900.0, 2900.0)),
            None
        )
        if ball_goal_layer:
            is_goal = True
            t_goal = float(ball_goal_layer.get("t_start", 0.0))
            pos_keys = ball_goal_layer.get("anim", {}).get("pos", [])
            if pos_keys:
                bx = float(pos_keys[0].get("x", 1268.75))
                by = float(pos_keys[0].get("y", 640.0))
                if normalized_view == "front_view":
                    if bx > 1320.0:
                        zone = "top_right" if by < 635.0 else "bottom_right"
                    elif bx < 1215.0:
                        zone = "top_left" if by < 635.0 else "bottom_left"
                    else:
                        zone = "middle_high" if by < 620.0 else "middle"
                else:
                    # In side_view: vertical position within goal
                    zone = "top_right" if by < 1030.0 else "bottom_right"

    # For side_view, match goal_side prefix (home_ / away_)
    if normalized_view == "side_view":
        gs = str(render_cfg.get("goal_side") or timeline.get("world", {}).get("goal_side") or "home").lower()
        if not gs or gs not in ("home", "away"):
            bx_check = float(ball_goal_layer.get("anim", {}).get("pos", [{}])[0].get("x", 0.0)) if ball_goal_layer else 0.0
            gs = "away" if bx_check > 1280.0 else "home"
        zone_key = f"{gs}_{zone}"
    else:
        zone_key = zone

    layers: list[dict[str, Any]] = []

    # 1. Net Layer(s) at z_index = z_net (behind goal frame, ball, and GK)
    zone_dir = wobble_root / zone_key
    if not zone_dir.exists():
        zone_dir = wobble_root / zone
    if not zone_dir.exists() and normalized_view == "goal_review":
        # Fallback für mittige Treffer auf die 4 kalibrierten goal_review-Zonen
        fb_zone = "top_right" if "high" in str(zone) else "bottom_right"
        zone_dir = wobble_root / fb_zone
    if zone_dir.exists() and (zone_dir / "0000.png").exists():
        has_wobble_seq = True
        wobble_start_num = 0
    elif zone_dir.exists() and (zone_dir / "0001.png").exists():
        has_wobble_seq = True
        wobble_start_num = 1
    else:
        has_wobble_seq = False
        wobble_start_num = 0

    # Paket J2: Garantiertes Net-Wobble bei ALLEN echten Toren (auch Kurzdistanz / Abstauber / Lupfer).
    # Nur ein explizites `disable_net_wobble`-Flag schaltet die Netz-Animation ab.
    if render_cfg.get("disable_net_wobble") or timeline.get("disable_net_wobble"):
        has_wobble_seq = False

    if is_goal and has_wobble_seq:
        wobble_dur = 1.0  # 30 frames at 30 fps
        t_w_start = round(max(0.0, t_goal), 3)
        t_w_end = round(min(duration_sec, t_w_start + wobble_dur), 3)

        if t_w_start > 0.0:
            layers.append({
                "name": f"bg_net_pre_{bg_view}",
                "png": net_path.as_posix(),
                "src": {"type": "png_single", "png": net_path.as_posix()},
                "placement": {"kind": "fullscreen", "scale_mul": 1.0, "use_projection_scale": False, "z_index": z_net},
                "anim": {"pos": [{"t": 0.0, "x": 0.0, "y": 0.0}]},
                "t_start": 0.0,
                "t_end": t_w_start,
            })

        layers.append({
            "name": f"bg_net_wobble_{zone}_{bg_view}",
            "png": (zone_dir / "%04d.png").as_posix(),
            "start_number": wobble_start_num,
            "src": {
                "type": "png_seq",
                "pattern": (zone_dir / "%04d.png").as_posix(),
                "start_number": wobble_start_num,
                "loop": False,
            },
            "placement": {"kind": "fullscreen", "scale_mul": 1.0, "use_projection_scale": False, "z_index": z_net},
            "anim": {"pos": [{"t": 0.0, "x": 0.0, "y": 0.0}]},
            "t_start": t_w_start,
            "t_end": t_w_end,
        })

        if t_w_end < duration_sec:
            layers.append({
                "name": f"bg_net_post_{bg_view}",
                "png": net_path.as_posix(),
                "src": {"type": "png_single", "png": net_path.as_posix()},
                "placement": {"kind": "fullscreen", "scale_mul": 1.0, "use_projection_scale": False, "z_index": z_net},
                "anim": {"pos": [{"t": 0.0, "x": 0.0, "y": 0.0}]},
                "t_start": t_w_end,
                "t_end": float(duration_sec),
            })
    else:
        layers.append({
            "name": f"bg_net_static_{bg_view}",
            "png": net_path.as_posix(),
            "src": {"type": "png_single", "png": net_path.as_posix()},
            "placement": {"kind": "fullscreen", "scale_mul": 1.0, "use_projection_scale": False, "z_index": z_net},
            "anim": {"pos": [{"t": 0.0, "x": 0.0, "y": 0.0}]},
            "t_start": 0.0,
            "t_end": float(duration_sec),
        })

    # 2. Goal Frame Layer at z_index = z_goal
    layers.append({
        "name": goal_frame_name,
        "png": goal_path.as_posix(),
        "src": {"type": "png_single", "png": goal_path.as_posix()},
        "placement": {"kind": "fullscreen", "scale_mul": 1.0, "use_projection_scale": False, "z_index": z_goal},
        "anim": {"pos": [{"t": 0.0, "x": 0.0, "y": 0.0}]},
        "t_start": 0.0,
        "t_end": float(duration_sec),
    })

    return layers


def _build_crowd_flag_layers(render_cfg: dict[str, Any], bg_ctx: dict[str, Any], assets_root: Path, duration_sec: float) -> list[dict[str, Any]]:
    """Deaktiviert: Keine frei in der Luft schwebenden Kurven-Wappen (Wappen sitzen geerdet im Scoreboard/Banner/Banden)."""
    return []


def _legacy_build_crowd_flag_layers_disabled(render_cfg: dict[str, Any], bg_ctx: dict[str, Any], assets_root: Path, duration_sec: float) -> list[dict[str, Any]]:
    """Builds animated crowd flag layers."""
    bg_view = normalize_view_id(str(bg_ctx.get("view_id", "")))
    if "side" in bg_view or bg_view == "goal_review":
        return []
    if render_cfg.get("playbook_type") == "lineup":
        return []

    mc = render_cfg.get("match_context") or {}
    if not mc and not render_cfg.get("home_team") and not render_cfg.get("away_team"):
        return []

    import math, json
    flag_layers = []
    anchors = bg_ctx.get("anchors", {})

    # ── Flag-Wobble-Parameter aus SSOT ──────────────────────────────────────
    try:
        _net_phys = json.loads((assets_root.parent / "config" / "engine" / "net_physics.json").read_text(encoding="utf-8-sig"))
    except Exception:
        _net_phys = {}
    _fw = _net_phys.get("flag_wobble", {})
    
    teams = {
        "home": mc.get("home_team") or render_cfg.get("home_team") or "",
        "away": mc.get("away_team") or render_cfg.get("away_team") or "",
    }
    
    # Define spots based on view
    if bg_view == "front_view":
        is_away_goal = (
            render_cfg.get("is_away_goal", False)
            or render_cfg.get("goal_side") == "away"
            or bg_ctx.get("goal_side") == "away"
            or "away" in str(bg_ctx.get("view_id", "")).lower()
        )
        default_focus = "away" if is_away_goal else "home"
        focus_team = render_cfg.get("focus_team", default_focus)
        # Prefer explicit flag anchors if present. Falls back to center-based placement.
        spots = {"home": [], "away": []}
        # If dedicated anchors exist, use them
        if "flag_home_anchor" in anchors and "flag_away_anchor" in anchors:
            spots["home"] = [{"x": float(anchors["flag_home_anchor"]["x"]), "y": float(anchors["flag_home_anchor"]["y"])}]
            spots["away"] = [{"x": float(anchors["flag_away_anchor"]["x"]), "y": float(anchors["flag_away_anchor"]["y"])}]
        # If a single middle anchor is provided, center both flags on it
        elif "flag_middle_anchor" in anchors:
            mx = float(anchors["flag_middle_anchor"]["x"])
            my = float(anchors["flag_middle_anchor"]["y"])
            spots["home"] = [{"x": mx, "y": my}]
            spots["away"] = [{"x": mx, "y": my}]
        
        if not spots:
            try:
                # If everything else fails, map center and place flags dynamically
                from pipeline.core.pitch import Pitch
                p = Pitch(bg_ctx)
                # NEGATIVE Y is the Far Side. To put flags high up in the crowd (above y_far=987.3), we use a large negative Y (e.g. -70.0)
                cx, cy = p.logical_to_screen(0.0, -70.0)
                spots["home"] = [{"x": cx - 500, "y": cy}]
                spots["away"] = [{"x": cx + 500, "y": cy}]
            except Exception as e:
                cw = float(bg_ctx["canvas"].get("w", 1365))
                crowd_x = cw / 2.0
                if "pitch_center" in anchors:
                    crowd_x = float(anchors["pitch_center"].get("x", crowd_x))
                crowd_y = 200.0
                if "start_crowd" in anchors:
                    crowd_y = float(anchors["start_crowd"].get("y", 468.0)) - 180.0
                if focus_team in spots:
                    spots[focus_team] = [{"x": crowd_x, "y": crowd_y}]
        # Only keep the flag of the focus team to avoid overlaps and incorrect flag display in crowd
        other_team = "away" if focus_team == "home" else "home"
        if other_team in spots:
            spots[other_team] = []

        _fw_cfg = _fw.get("16_9", {})
        flag_scale_mul = float(_fw_cfg.get("scale_mul",   0.7))
        flag_scale_y   = float(_fw_cfg.get("scale_y",     0.6))
        y_wobble       = float(_fw_cfg.get("amplitude_y", 6.0))
        flag_freq_hz   = float(_fw_cfg.get("freq_hz",     4.0))
    else: # Side view
        flag_home = (
            anchors.get("flag_home_anchor") 
            or anchors.get("flag_home") 
            or anchors.get("a")
            or (anchors.get("anchors") or {}).get("a")
            or (anchors.get("flags") or {}).get("home") 
            or anchors.get("home") 
            or anchors.get("flag 2") 
            or anchors.get("flag_2")
        )
        flag_away = (
            anchors.get("flag_away_anchor") 
            or anchors.get("flag_away") 
            or anchors.get("b")
            or (anchors.get("anchors") or {}).get("b")
            or (anchors.get("flags") or {}).get("away") 
            or anchors.get("away") 
            or anchors.get("flag_1")
        )
        
        cw = float(bg_ctx.get("canvas", {}).get("w", 2560))
        ch = float(bg_ctx.get("canvas", {}).get("h", 1440))
        scale_x = cw / 1280.0
        scale_y = ch / 720.0

        if flag_home and flag_away:
            hx, hy = float(flag_home["x"]), float(flag_home["y"])
            ax, ay = float(flag_away["x"]), float(flag_away["y"])
            # Auto-Scale falls die Koordinaten im 1280x720 Basis-Format übergeben wurden
            if hx <= 1280 and ax <= 1280 and hy <= 720 and ay <= 720 and cw > 1280:
                hx *= scale_x
                hy *= scale_y
                ax *= scale_x
                ay *= scale_y
            
            # Beide Flaggen zueinander ausrichten: auf die selbe Höhe (Y) bringen
            flag_y = hy
            spots = {
                "home": [{"x": hx, "y": flag_y}],
                "away": [{"x": ax, "y": flag_y}]
            }
        # Prefer explicit crowd edge anchors for lower block placement
        elif "crowd_left_edge" in anchors and "crowd_right_edge" in anchors:
            spots = {
                "home": [{"x": float(anchors["crowd_left_edge"]["x"]), "y": float(anchors["crowd_left_edge"]["y"]) }],
                "away": [{"x": float(anchors["crowd_right_edge"]["x"]), "y": float(anchors["crowd_right_edge"]["y"]) }]
            }
        else:
            spots = {"home": [{"x": 990.0, "y": 630.0}], "away": [{"x": 1576.0, "y": 630.0}]}

        _fw_cfg = _fw.get("9_16", {})
        y_wobble       = float(_fw_cfg.get("amplitude_y", 6.0))
        flag_freq_hz   = float(_fw_cfg.get("freq_hz",     4.0))

    target_flag_h = 80 if bg_view == "front_view" else 140
    flag_alpha = 0.65 if bg_view == "front_view" else 0.80
    badge_mode = (render_cfg.get("overlay") or {}).get("badge_mode") or render_cfg.get("badge_mode", "stylized")

    for team_key, team_name in teams.items():
        if not team_name: continue
        
        flag_path = resolve_club_logo_path(assets_root, team_name, badge_mode=badge_mode)
        if (not flag_path or not flag_path.exists()) and render_cfg.get(f"{team_key}_team"):
            flag_path = resolve_club_logo_path(assets_root, render_cfg.get(f"{team_key}_team"), badge_mode=badge_mode)
        
        if flag_path and flag_path.exists():
            # Wie beim Banner-Text: Proportionale Einpassung auf exakt dieselbe Bauhöhe ohne Verzerrung
            try:
                from PIL import Image
                with Image.open(flag_path) as im:
                    ow, oh = im.size
                scale = target_flag_h / float(oh)
                flag_w = max(1, int(round(ow * scale)))
                flag_h = target_flag_h
            except Exception:
                flag_w, flag_h = target_flag_h, target_flag_h

            for i, spot in enumerate(spots.get(team_key, [])):
                # In front_view: Wappen etwas tiefer auf der Tribüne platzieren, um niemals mit oberem Scorebug zu kollidieren
                spot_y = spot["y"] + (80.0 if bg_view == "front_view" else 0.0)
                flag_layers.append({
                    "name": f"crowd_flag_{team_key}_{i}",
                    "png": flag_path.as_posix(),
                    "src": {"type": "png_single", "png": flag_path.as_posix()},
                    "t_start": 0.0, "t_end": float(duration_sec),
                    "placement": {
                        "kind": "absolute",
                        "scale_mul": 1.0,
                        "scale_y": 1.0,
                        "use_projection_scale": False,
                        "width": flag_w,
                        "height": flag_h,
                        "anchor": "center",
                        "colorchannelmixer": f"aa={flag_alpha:.2f}",
                        "alpha": flag_alpha,
                    },
                    "anim": {
                        "pos": [{"t": 0.0, "x": spot["x"], "y": spot_y}],
                        "wobble": {
                            "amplitude": 6.0,
                            "freq_hz": flag_freq_hz,
                            "offset": 0.0
                        }
                    }
                })
    return flag_layers


def _build_weather_layer(world_cfg: dict[str, Any], assets_root: Path, duration_sec: float) -> dict[str, Any] | None:
    """Builds a weather overlay layer (e.g., rain)."""
    weather = world_cfg.get("weather", "clear")
    if weather == "rain":
        return {
            "name": "weather_rain",
            "src": {
                "type": "png_seq",
                "pattern": (assets_root / "weather" / "rain" / "%04d.png").as_posix(),
                "start_number": 1,
                "loop": True
            },
            "placement": {"kind": "fullscreen", "scale_mul": 1.0},
            "anim": { "pos": [{"t": 0.0, "x": 0.0, "y": 0.0}] },
            "t_start": 0.0,
            "t_end": float(duration_sec)
        }
    return None






def _apply_side_view_celebration_zoom(
    job: dict[str, Any],
    bg_ctx: dict[str, Any],
    render: dict[str, Any],
    timeline: dict[str, Any],
    all_layers: list[dict[str, Any]],
    duration_sec: float,
    out_w: int = 2560,
    out_h: int = 1440,
) -> None:
    """
    WP D: Dynamic Celebration Zoom in side_view (16:9 and 9:16).
    Normal camera until t_goal + 0.35s, then eases into zoom=1.85 and centers on shooter (y - 55.0).
    """
    bg_view = normalize_view_id(str(bg_ctx.get("view_id", "")))
    if "side" not in bg_view:
        return
    if render.get("hold_impact_camera_until_cut"):
        return

    goal_event = render.get("goal_event") or timeline.get("goal_event")
    if not goal_event:
        return
    is_goal = bool(goal_event.get("is_goal", True))
    t_goal = float(goal_event.get("t_goal", 0.0))
    is_deadball_celeb = bool(render.get("is_deadball_celebration") or timeline.get("is_deadball_celebration"))
    if not is_goal:
        return
    if not is_deadball_celeb and t_goal <= 0.0:
        return

    is_portrait = ("9:16" in str(render.get("aspect_ratio", "")) or out_h > out_w)
    if is_deadball_celeb:
        t_celeb = 0.0
        pan_dur = 0.90
    elif is_portrait:
        # Phase A (0.0s bis t_goal + 1.1s): Live-Spielzug & Toreinschlag clean
        # Phase B: 9:16 Hero Celebration Close-Up ab t_goal + 0.9s weich/entschlossen einfahren
        t_celeb = round(t_goal + 0.90, 3)
        pan_dur = 0.20  # Ankunft bei t_goal + 1.10s exakt wenn die Bauchbinde einfährt
        if t_celeb >= duration_sec - 0.1:
            return
    else:
        # 16:9 Broadcast: Dynamischer Celebration Zoom startet bei t_goal + 0.35s
        t_celeb = round(t_goal + 0.35, 3)
        pan_dur = 0.90
        if t_celeb >= duration_sec - 0.1:
            return

    # Find shooter / scorer entity (NEVER select wall_* / is_wall entities!)
    def _is_wall_ent(ent_obj: dict) -> bool:
        if ent_obj.get("is_wall"):
            return True
        return "wall" in str(ent_obj.get("entity_id") or "").lower()

    shooter_id = None
    if goal_event.get("scorer_id") and "wall" not in str(goal_event["scorer_id"]).lower():
        shooter_id = goal_event["scorer_id"]
    elif goal_event.get("scoring_player"):
        shooter_id = f"player_{str(goal_event['scoring_player']).strip()}"
    elif goal_event.get("shooter_id") and "wall" not in str(goal_event["shooter_id"]).lower():
        shooter_id = goal_event["shooter_id"]

    entities = timeline.get("entities", [])
    if not shooter_id:
        for ent in entities:
            if _is_wall_ent(ent):
                continue
            for act in ent.get("actions", []):
                if act.get("action_id") in ("raise_arms", "celebrate", "knee_slide", "salute"):
                    shooter_id = ent.get("entity_id")
                    break
            if shooter_id:
                break

    if not shooter_id:
        for ent in entities:
            if _is_wall_ent(ent):
                continue
            eid = ent.get("entity_id", "")
            if eid in ("striker", "player_striker"):
                shooter_id = eid
                break

    if not shooter_id:
        for ent in entities:
            if _is_wall_ent(ent):
                continue
            eid = ent.get("entity_id", "")
            if eid in ("shooter", "player_shooter"):
                shooter_id = eid
                break
            if ent.get("player_role") in ("shooter", "striker", "scorer"):
                shooter_id = eid
                break

    if not shooter_id:
        for ent in entities:
            if _is_wall_ent(ent):
                continue
            eid = ent.get("entity_id", "")
            if "gk" not in eid.lower():
                shooter_id = eid
                break

    pan_dur = 0.75  # Snappy, broadcast-speed camera whip/travel to celebrating player
    t_arrival = round(min(float(duration_sec), t_celeb + pan_dur), 3)

    # Determine shooter position at arrival time and at duration_sec
    layers_by_entity: dict[str, list[dict[str, Any]]] = {}
    entity_id_by_player_id: dict[str, str] = {}
    wall_eids = {str(e.get("entity_id") or "") for e in entities if _is_wall_ent(e)}
    for L in all_layers:
        ent_id = L.get("entity_id") or L.get("prop_entity_id")
        if ent_id:
            layers_by_entity.setdefault(ent_id, []).append(L)
            pid = str(L.get("player_id") or "").strip().lower()
            if pid and ent_id not in wall_eids and "wall" not in str(ent_id).lower() and pid not in entity_id_by_player_id:
                entity_id_by_player_id[pid] = ent_id

    for ent in entities:
        if _is_wall_ent(ent):
            continue
        eid = str(ent.get("entity_id") or "").strip()
        pid = str(ent.get("player_id") or "").strip().lower()
        if eid and pid and pid not in entity_id_by_player_id:
            entity_id_by_player_id[pid] = eid

    # Resolve scorer_id (which may be a player_id like 'olise' or 'player_posch')
    if shooter_id and (shooter_id not in layers_by_entity or shooter_id in wall_eids):
        raw_key = str(shooter_id).strip().lower()
        bare_key = raw_key[len("player_"):] if raw_key.startswith("player_") else raw_key
        mapped_eid = (
            entity_id_by_player_id.get(raw_key)
            or entity_id_by_player_id.get(bare_key)
            or entity_id_by_player_id.get(str(goal_event.get("scoring_player") or "").strip().lower())
        )
        if mapped_eid and mapped_eid in layers_by_entity and mapped_eid not in wall_eids:
            shooter_id = mapped_eid
        else:
            # Fallback to canonical shooter/striker entity_id present in layers (never wall)
            for cand in ("player_shooter", "shooter", "player_striker", "striker"):
                if cand in layers_by_entity and cand not in wall_eids:
                    shooter_id = cand
                    break

    def _get_entity_pos_at_t(eid: str, eval_t: float) -> tuple[float, float]:
        if not eid or eid not in layers_by_entity:
            return float(out_w / 2.0), float(out_h / 2.0)
        al = None
        for L in layers_by_entity[eid]:
            if float(L.get("t_start", 0)) <= eval_t <= float(L.get("t_end", duration_sec)):
                al = L
                break
        if not al and len(layers_by_entity[eid]) > 0:
            al = min(
                layers_by_entity[eid],
                key=lambda l: min(abs(eval_t - float(l.get("t_start", 0))), abs(eval_t - float(l.get("t_end", duration_sec))))
            )
        if al and "pos" in al.get("anim", {}):
            return (
                _sample_anim_at_time(al["anim"]["pos"], eval_t, "x"),
                _sample_anim_at_time(al["anim"]["pos"], eval_t, "y")
            )
        return float(out_w / 2.0), float(out_h / 2.0)

    shooter_x_arr, shooter_y_arr = _get_entity_pos_at_t(shooter_id, t_arrival)
    shooter_x_end, shooter_y_end = _get_entity_pos_at_t(shooter_id, duration_sec)

    target_cam_y_arr = shooter_y_arr - 55.0
    target_cam_y_end = shooter_y_end - 55.0

    if is_deadball_celeb:
        # Deadball Director Cut: Start immediately locked at 1.85x and smoothly track celebrating shooter
        dur_f = max(0.0, float(duration_sec))
        sample_times = [0.0]
        if dur_f > 0.0:
            step_s = 0.25
            t_cur = step_s
            while t_cur < dur_f - 0.05:
                sample_times.append(round(t_cur, 3))
                t_cur += step_s
            sample_times.append(round(dur_f, 3))

        pos_list = []
        for st in sample_times:
            sx, sy = _get_entity_pos_at_t(shooter_id, st)
            pos_list.append({"t": st, "x": round(sx, 2), "y": round(sy - 55.0, 2), "ease": "linear"})
        zoom_list = [{"t": 0.0, "zoom": 1.85, "ease": "linear"}]
        if dur_f > 0.0:
            zoom_list.append({"t": round(dur_f, 3), "zoom": 1.85, "ease": "linear"})

        job["camera"] = {
            "w": out_w,
            "h": out_h,
            "mode": "follow",
            "compensate_target_depth": False,
            "anim": {
                "pos": pos_list,
                "zoom": zoom_list,
            },
        }
        return

    if "camera" not in job:
        # 16:9 mode: Build dynamic celebration camera with fast snap
        pos_list = [
            {"t": 0.0, "x": float(out_w / 2.0), "y": float(out_h / 2.0), "ease": "linear"},
            {"t": t_celeb, "x": float(out_w / 2.0), "y": float(out_h / 2.0), "ease": "ease_in_out"},
            {"t": t_arrival, "x": round(shooter_x_arr, 2), "y": round(target_cam_y_arr, 2), "ease": "ease_in_out"},
        ]
        zoom_list = [
            {"t": 0.0, "zoom": 1.0, "ease": "linear"},
            {"t": t_celeb, "zoom": 1.0, "ease": "ease_in_out"},
            {"t": t_arrival, "zoom": 1.85, "ease": "ease_in_out"},
        ]
        if float(duration_sec) > t_arrival:
            pos_list.append({"t": float(duration_sec), "x": round(shooter_x_end, 2), "y": round(target_cam_y_end, 2), "ease": "linear"})
            zoom_list.append({"t": float(duration_sec), "zoom": 1.85, "ease": "linear"})

        job["camera"] = {
            "w": out_w,
            "h": out_h,
            "mode": "follow",
            "compensate_target_depth": False,
            "anim": {
                "pos": pos_list,
                "zoom": zoom_list,
            },
        }
    else:
        # 9:16 mode: Transition existing camera from t_celeb with fast snap to shooter
        cam = job["camera"]
        pos_kfs = [k for k in cam["anim"].get("pos", []) if float(k["t"]) < t_celeb]
        zoom_kfs = [k for k in cam["anim"].get("zoom", []) if float(k["t"]) < t_celeb]

        cur_x = _sample_anim_at_time(cam["anim"].get("pos", []), t_celeb, "x") if cam["anim"].get("pos") else float(out_w / 2.0)
        cur_y = _sample_anim_at_time(cam["anim"].get("pos", []), t_celeb, "y") if cam["anim"].get("pos") else float(out_h / 2.0)
        cur_z = _sample_anim_at_time(cam["anim"].get("zoom", []), t_celeb, "zoom") if cam["anim"].get("zoom") else 1.0
        celeb_z = round(cur_z * 1.40, 2) if (cur_z > 1.05 and "9:16" in str(render.get("aspect_ratio", ""))) else 1.85

        pos_kfs.append({"t": t_celeb, "x": round(cur_x, 2), "y": round(cur_y, 2), "ease": "ease_in_out"})
        pos_kfs.append({"t": t_arrival, "x": round(shooter_x_arr, 2), "y": round(target_cam_y_arr, 2), "ease": "ease_in_out"})

        zoom_kfs.append({"t": t_celeb, "zoom": round(cur_z, 3), "ease": "ease_in_out"})
        zoom_kfs.append({"t": t_arrival, "zoom": celeb_z, "ease": "ease_in_out"})

        if float(duration_sec) > t_arrival:
            pos_kfs.append({"t": float(duration_sec), "x": round(shooter_x_end, 2), "y": round(target_cam_y_end, 2), "ease": "linear"})
            zoom_kfs.append({"t": float(duration_sec), "zoom": celeb_z, "ease": "linear"})

        cam["anim"]["pos"] = sorted(pos_kfs, key=lambda k: k["t"])
        cam["anim"]["zoom"] = sorted(zoom_kfs, key=lambda k: k["t"])


def _sample_pos_at_t(layer: dict[str, Any], t: float) -> tuple[float, float, float]:
    """
    Samples (x, y, ground_y) for a layer at world time t using linear interpolation.
    """
    pos_keys = layer.get("anim", {}).get("pos", [])
    if not pos_keys:
        placement = layer.get("placement", {})
        px = float(placement.get("initial_pos_x", 0.0))
        py = float(placement.get("initial_pos_y", 0.0))
        return px, py, py

    if len(pos_keys) == 1 or t <= float(pos_keys[0]["t"]):
        k0 = pos_keys[0]
        return float(k0["x"]), float(k0["y"]), float(k0.get("ground_y", k0["y"]))

    if t >= float(pos_keys[-1]["t"]):
        kl = pos_keys[-1]
        return float(kl["x"]), float(kl["y"]), float(kl.get("ground_y", kl["y"]))

    for i in range(len(pos_keys) - 1):
        k0, k1 = pos_keys[i], pos_keys[i + 1]
        t0, t1 = float(k0["t"]), float(k1["t"])
        if t0 <= t <= t1:
            ratio = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            x = float(k0["x"]) + ratio * (float(k1["x"]) - float(k0["x"]))
            y = float(k0["y"]) + ratio * (float(k1["y"]) - float(k0["y"]))
            gy0 = float(k0.get("ground_y", k0["y"]))
            gy1 = float(k1.get("ground_y", k1["y"]))
            gy = gy0 + ratio * (gy1 - gy0)
            return x, y, gy

    kl = pos_keys[-1]
    return float(kl["x"]), float(kl["y"]), float(kl.get("ground_y", kl["y"]))


def calculate_scene_depth(
    ground_y: float,
    view_id: str = "front_view",
    pos_x: Optional[float] = None,
    is_away: bool = False,
    is_ball: bool = False,
    in_net: bool = False,
) -> float:
    """
    Universelle 2.5D Tiefenberechnung (SSOT Ground-Y Tiefen-Erkennung):
    - Berücksichtigt die echte Tiefe auf dem Rasen (ground_y): Größeres ground_y = näher an der Kamera.
    - Behandelt Sonderzonen: Tornetz (in_net), Torpfosten (far_post in side_view) und offenes Spielfeld.
    """
    _norm_v = normalize_view_id(str(view_id or ""))
    is_front = ("front" in _norm_v or "goal_review" in _norm_v)
    if in_net:
        return 1900.0 if is_front else 2900.0

    if is_front:
        return round(2000.0 + ground_y * 0.5, 2)
    else:
        is_behind_far_post = False
        if pos_x is not None:
            is_at_goal = (pos_x <= 460.0 if not is_away else pos_x >= 2090.0)
            is_behind_far_post = is_at_goal and (ground_y < 825.0)
        else:
            is_behind_far_post = (ground_y < 825.0)

        if is_behind_far_post and not is_ball:
            return round(1500.0 + ground_y * 0.1, 2)

        return round(3200.0 + ground_y * 0.1, 2)


def _calc_player_z_index(
    ground_y: float,
    far_post_y: float = 825.0,
    pos_x: Optional[float] = None,
    is_away: bool = False,
) -> float:
    """
    Computes dynamic z_index based on ground_y depth in side_view.
    """
    return calculate_scene_depth(ground_y, view_id="side_view", pos_x=pos_x, is_away=is_away)


def _split_player_layer(
    layer: dict[str, Any],
    t_cross: float,
    fps: float = 25.0,
    far_post_y: float = 825.0,
    is_away: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Splits a player layer cleanly at t_cross into two sub-layers:
    - Sub-layer 1: [t_start, t_cross] with z_index based on its sub-segment midpoint ground_y
    - Sub-layer 2: [t_cross, t_end] with start_number offset by elapsed frames and updated z_index
    """
    import copy
    t0 = float(layer["t_start"])
    t1 = float(layer["t_end"])
    f_start = int(layer.get("start_number", 0))
    dt1 = t_cross - t0
    frames1 = max(0, int(round(dt1 * fps)))

    orig_keys = layer.get("anim", {}).get("pos", [])
    x0, y0, gy0 = _sample_pos_at_t(layer, t0)
    x1, y1, gy1 = _sample_pos_at_t(layer, t1)
    x_cross, y_cross, gy_cross = _sample_pos_at_t(layer, t_cross)

    # 1. Sub-layer 1 [t0, t_cross]
    sub1 = copy.deepcopy(layer)
    sub1["name"] = f"{layer['name']}_p1"
    sub1["t_start"] = round(t0, 4)
    sub1["t_end"] = round(t_cross, 4)
    sub1["start_number"] = f_start

    mid_keys1 = [dict(k) for k in orig_keys if t0 < float(k["t"]) < t_cross]
    keys1 = [{"t": round(t0, 4), "x": x0, "y": y0, "ground_y": gy0}] + mid_keys1 + [
        {"t": round(t_cross, 4), "x": x_cross, "y": y_cross, "ground_y": gy_cross}
    ]
    sub1.setdefault("anim", {})["pos"] = keys1
    t_mid1 = (t0 + t_cross) / 2.0
    x_mid1, _, gy_mid1 = _sample_pos_at_t(sub1, t_mid1)
    sub1.setdefault("placement", {})["z_index"] = _calc_player_z_index(gy_mid1, far_post_y, pos_x=x_mid1, is_away=is_away)

    # 2. Sub-layer 2 [t_cross, t1]
    sub2 = copy.deepcopy(layer)
    sub2["name"] = f"{layer['name']}_p2"
    sub2["t_start"] = round(t_cross, 4)
    sub2["t_end"] = round(t1, 4)
    sub2_start = f_start + frames1
    png_path = str(layer.get("png", ""))
    if "%04d" in png_path:
        seq_dir = Path(png_path).parent
        if seq_dir.is_dir():
            raw_files = list(seq_dir.glob("*.webp")) or list(seq_dir.glob("*.png"))
            disk_frames = sorted(int(p.stem) for p in raw_files if p.stem.isdigit())
            if disk_frames:
                min_f = disk_frames[0]
                max_f = disk_frames[-1]
                if layer.get("loop", False):
                    loop_frames = list(disk_frames)
                    act_id = str(layer.get("action_id") or "").strip()
                    if act_id:
                        try:
                            from core.action_playback import apply_playback_bounds, load_playback_cfg
                            _act_cfg = (load_playback_cfg().get("actions") or {}).get(act_id) or {}
                            if _act_cfg:
                                loop_frames = apply_playback_bounds(loop_frames, _act_cfg)
                        except Exception:
                            pass
                    if loop_frames:
                        base_f = loop_frames[0]
                        eff_f0 = max(base_f, f_start)
                        sub2_start = loop_frames[(eff_f0 - base_f + frames1) % len(loop_frames)]
                else:
                    # Subrange-safe clamping for frame_start > 1 (e.g. pass_l 8..39, roll_to_sit 35..85, disappointed 48..70)
                    eff_f0 = max(min_f, f_start)
                    sub2_start = min(max_f, eff_f0 + frames1)
    sub2["start_number"] = sub2_start

    # 3-phase & reverse-alias actions: propagate playback offset cleanly across z-split sub-layers
    try:
        from core.action_playback import load_playback_cfg, is_three_phase, is_reverse_action
        _pb_all = load_playback_cfg()
        _act_id_str = str(layer.get("action_id", ""))
        _act_cfg = (_pb_all.get("actions") or {}).get(_act_id_str)
        if _act_cfg and is_three_phase(_act_cfg):
            _pbk = layer.get("playback") or {}
            _off0 = int(_pbk.get("offset", max(0, f_start - 1)))
            _outro0 = bool(_pbk.get("has_outro", layer.get("is_action_end", True)))
            sub1["playback"] = {"offset": _off0, "has_outro": False}
            sub2["playback"] = {"offset": _off0 + frames1, "has_outro": _outro0}
        elif _act_cfg and is_reverse_action(_act_id_str, _pb_all):
            _pbk = layer.get("playback") or {}
            _off0 = int(_pbk.get("offset", max(0, f_start - 1)))
            sub1["playback"] = {"offset": _off0}
            sub2["playback"] = {"offset": _off0 + frames1}
    except Exception:
        pass

    mid_keys2 = [dict(k) for k in orig_keys if t_cross < float(k["t"]) < t1]
    keys2 = [{"t": round(t_cross, 4), "x": x_cross, "y": y_cross, "ground_y": gy_cross}] + mid_keys2 + [
        {"t": round(t1, 4), "x": x1, "y": y1, "ground_y": gy1}
    ]
    sub2.setdefault("anim", {})["pos"] = keys2
    t_mid2 = (t_cross + t1) / 2.0
    x_mid2, _, gy_mid2 = _sample_pos_at_t(sub2, t_mid2)
    sub2.setdefault("placement", {})["z_index"] = _calc_player_z_index(gy_mid2, far_post_y, pos_x=x_mid2, is_away=is_away)

    return sub1, sub2


def _resolve_dynamic_front_view_player_z_sorting(
    player_layers: list[dict[str, Any]],
    bg_ctx: dict[str, Any],
    duration_sec: float,
) -> list[dict[str, Any]]:
    """
    Dynamisches Z-Sorting in front_view (Tiefenschichtung):
    Aktive Spieler und Hintergrundspieler werden mathematisch konsistent nach ihrer Tiefe (ground_y)
    geschichtet (z_index = 2000.0 + ground_y * 0.5).
    Spieler, die weiter hinten auf dem Feld stehen (kleineres Y, z.B. 740 am Tor),
    haben einen niedrigeren Z-Index (2370) als Spieler, die näher an der Kamera stehen
    (größeres Y, z.B. 900 -> 2450), sodass ein Schütze beim Jubellauf hinter Mitspielern/Gegnern verschwindet.
    """
    for L in player_layers:
        eid = str(L.get("entity_id", "")).lower()
        if "gk" in eid or eid in ("player_gk", "home_player_0", "away_player_0"):
            continue
        t0 = float(L.get("t_start", 0.0))
        t1 = float(L.get("t_end", duration_sec))
        t_mid = (t0 + t1) / 2.0
        _, _, gy_mid = _sample_pos_at_t(L, t_mid)
        L.setdefault("placement", {})["z_index"] = round(2000.0 + gy_mid * 0.5, 2)
    return player_layers


def _extract_front_goal_plane(
    bg_ctx: dict[str, Any],
    player_layers: list[dict[str, Any]],
    view_id: str,
) -> tuple[Optional[float], float, float]:
    """
    Liefert `(goal_line_y, goal_x_min, goal_x_max)` für `front_view` / `goal_review`
    aus `bg_ctx['anchors']` mit sicherem Fallback auf `player_gk`-`ground_y`.
    """
    anchors = (bg_ctx.get("anchors") or {}) if isinstance(bg_ctx, dict) else {}
    lp = anchors.get("left_post_goalline") or anchors.get("goal_left")
    rp = anchors.get("right_post_goalline") or anchors.get("goal_right")
    goal_line_y: Optional[float] = None
    is_gr = "goal_review" in str(view_id or "").lower()
    gx_min = 780.0 if is_gr else 1000.0
    gx_max = 1780.0 if is_gr else 1560.0

    if isinstance(lp, dict) and isinstance(rp, dict) and "x" in lp and "x" in rp:
        try:
            x1, x2 = float(lp["x"]), float(rp["x"])
            gx_min, gx_max = min(x1, x2) - 25.0, max(x1, x2) + 25.0
            if "y" in lp and "y" in rp:
                goal_line_y = 0.5 * (float(lp["y"]) + float(rp["y"]))
        except (TypeError, ValueError):
            pass

    if goal_line_y is None:
        gk_ys: list[float] = []
        for P in player_layers:
            eid = str(P.get("entity_id") or "").lower()
            if "gk" in eid or eid in ("player_gk", "home_player_0", "away_player_0"):
                pos = (P.get("anim") or {}).get("pos") or []
                if pos:
                    gk_ys.append(float(pos[0].get("ground_y", pos[0].get("y", 0.0))))
        if gk_ys:
            goal_line_y = min(gk_ys)

    return goal_line_y, gx_min, gx_max


def _slice_ball_layer_segment(
    layer: dict[str, Any],
    sub_t0: float,
    sub_t1: float,
    sub_z: float,
    sub_idx: int,
    is_split: bool,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Erzeugt ein zeitlich sauber geschnittenes Ball-Sub-Layer mit interpolierten Rand-Keyframes."""
    import copy

    orig_t0 = float(layer.get("t_start", 0.0))
    sub = copy.deepcopy(layer) if is_split else layer
    sub["t_start"] = round(sub_t0, 4)
    sub["t_end"] = round(sub_t1, 4)
    if is_split:
        orig_name = str(layer.get("name") or "ball")
        sub["name"] = f"{orig_name}_z{sub_idx}"

    pos = list((layer.get("anim") or {}).get("pos") or [])
    if is_split and pos:
        x0, y0, gy0 = _sample_pos_at_t(layer, sub_t0)
        x1, y1, gy1 = _sample_pos_at_t(layer, sub_t1)
        has_gy = any("ground_y" in p for p in pos)

        def _make_kf(t_val: float, xv: float, yv: float, gyv: float) -> dict[str, Any]:
            kf: dict[str, Any] = {"t": round(t_val, 4), "x": round(xv, 2), "y": round(yv, 2)}
            if has_gy:
                kf["ground_y"] = round(gyv, 2)
            return kf

        inner = [copy.deepcopy(p) for p in pos if sub_t0 + 1e-4 < float(p.get("t", 0.0)) < sub_t1 - 1e-4]
        sliced = [_make_kf(sub_t0, x0, y0, gy0)] + inner + [_make_kf(sub_t1, x1, y1, gy1)]
        sub.setdefault("anim", {})["pos"] = sliced

        # Sequenz-Startframe bei animierten Ball-Sprites konsistent weiterführen
        elapsed_f = max(0, int(round((sub_t0 - orig_t0) * fps)))
        if elapsed_f > 0:
            src_dict = sub.get("src") if isinstance(sub.get("src"), dict) else None
            if src_dict and src_dict.get("type") in ("png_seq", "webp_seq"):
                base_sn = int(src_dict.get("start_number", sub.get("start_number", 1)))
                fc = int(src_dict.get("frame_count") or 0)
                if fc > 0 and bool(src_dict.get("loop", True)):
                    new_sn = base_sn + (elapsed_f % fc)
                else:
                    new_sn = base_sn + elapsed_f
                src_dict["start_number"] = new_sn
                if "start_number" in sub:
                    sub["start_number"] = new_sn
            elif "start_number" in sub:
                sub["start_number"] = int(sub["start_number"]) + elapsed_f

    placement = sub.setdefault("placement", {})
    placement["z_index"] = round(sub_z, 2)
    if "z" in sub:
        sub["z"] = placement["z_index"]
    return sub


def _resolve_dynamic_ball_z_sorting(
    prop_layers: list[dict[str, Any]],
    player_layers: list[dict[str, Any]],
    bg_ctx: dict[str, Any],
    duration_sec: float,
    goal_event: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """
    Universelles, deterministisches Depth-Rank-Z-Sorting + Segment-Splitting für alle Ball-Layer:
    - Tiefe basiert immer auf der projizierten Rasen-Tiefe `ball_ground_y(t)` (niemals Luft-Pixelhöhe `sprite_y`).
    - Vergleicht `ball_ground_y(t)` gegen `ground_y(t)` JEDES überlappenden Spielers (Stürmer, Matchup,
      Abwehrkette, Ambient, GK — keine hardcoded Rollenliste, kein fehlerhafter Altitude-Vordergrund-Override).
    - Kreuzt der Ball in `front_view`/`goal_review` innerhalb des Torrahmens die Torlinien-Ebene
      (`ball_ground_y <= goal_line_y + 1.5`), fällt `z_ball` sofort hinter Torrahmen (`1950`) & GK (`2000`)
      auf `1900.0` (bleibt vor dem Rücknetz `1750`).
    - Ändert sich während eines Ball-Flugs die Tiefen-Rangfolge (Spieler-Überlappung oder Torlinie),
      wird das Segment sauber an den Übergängen in Sub-Segmente aufgeteilt (mit Kontakt-Schutz `±2 Frames`,
      Mindest-Splitdauer und Max-Split-Limit gegen FFmpeg-Input-Explosion).
    """
    view_id = str(bg_ctx.get("view_id") or bg_ctx.get("view") or "front_view")
    _norm_v2 = normalize_view_id(view_id)
    is_front_view = ("front" in _norm_v2 or "goal_review" in _norm_v2)
    is_side_view = ("side" in _norm_v2)
    is_away = bool(bg_ctx.get("is_away_goal", False)) or str(bg_ctx.get("goal_side", "")).lower() == "away"

    t_shot_ref: Optional[float] = None
    if isinstance(goal_event, dict) and goal_event.get("t_shot") is not None:
        try:
            t_shot_ref = float(goal_event["t_shot"])
        except (TypeError, ValueError):
            t_shot_ref = None
    elif bg_ctx.get("t_shot") is not None:
        try:
            t_shot_ref = float(bg_ctx["t_shot"])
        except (TypeError, ValueError):
            t_shot_ref = None

    t_goal_ref: Optional[float] = None
    if isinstance(goal_event, dict) and bool(goal_event.get("is_goal", False)) and goal_event.get("t_goal") is not None:
        try:
            t_goal_ref = float(goal_event["t_goal"])
        except (TypeError, ValueError):
            t_goal_ref = None

    net_threshold = 2000.0 if is_front_view else 2950.0
    goal_line_y, goal_x_min, goal_x_max = (
        _extract_front_goal_plane(bg_ctx, player_layers, view_id)
        if is_front_view
        else (None, 0.0, 0.0)
    )

    CONTACT_GUARD_SEC = 0.067
    MIN_SPLIT_DUR_SEC = 0.067
    MAX_SPLITS_PER_SEGMENT = 3
    SAMPLE_DT = 1.0 / 30.0

    out_prop_layers: list[dict[str, Any]] = []

    for L in prop_layers:
        name = str(L.get("name", "")).lower()
        if not (name.startswith("ball") or "ball" in str(L.get("prop_entity_id", "")).lower()):
            out_prop_layers.append(L)
            continue

        placement = L.setdefault("placement", {})
        cur_z = float(placement.get("z_index", L.get("z", 2900.0)))

        # Ball bereits im Tornetz (hinter Torpfosten / Netzmaske)
        if cur_z < net_threshold:
            out_prop_layers.append(L)
            continue

        t0 = float(L.get("t_start", 0.0))
        t1 = float(L.get("t_end", duration_sec))
        seg_dur = max(0.0, t1 - t0)
        bx0, by0, b_gy0 = _sample_pos_at_t(L, t0)
        _, _, b_gy1 = _sample_pos_at_t(L, t1)
        is_receding_front = is_front_view and (b_gy1 < b_gy0 - 5.0)

        def _is_ball_behind_back_shooter(player_layer: dict[str, Any], p_gy_val: float, b_gy_val: float, t_q: float) -> bool:
            if not is_receding_front or not (b_gy_val < p_gy_val - 3.0):
                return False
            pv = str(player_layer.get("view") or player_layer.get("view_id") or "").strip().lower()
            if t_shot_ref is not None and t_q > t_shot_ref + 1e-4:
                return True
            return pv == "cam_back"

        # Kicker zum Startzeitpunkt t0 ermitteln (für Kontakt-Schutz in den ersten 2 Frames)
        kicker_layer: Optional[dict[str, Any]] = None
        for P in player_layers:
            eid = str(P.get("entity_id", "")).lower()
            if "gk" in eid or eid in ("player_gk", "home_player_0", "away_player_0"):
                continue
            if any(k in eid for k in ("ambient", "crowd", "referee", "statist")):
                continue
            pt0 = float(P.get("t_start", 0.0))
            pt1 = float(P.get("t_end", duration_sec))
            if not (pt0 - 0.05 <= t0 <= pt1 + 0.05):
                continue
            px0, py0, p_gy0 = _sample_pos_at_t(P, t0)
            if math.hypot(px0 - bx0, py0 - by0) <= 90.0:
                p_action = str(P.get("action_id") or P.get("action") or "").lower()
                if any(k in p_action for k in ("pass", "powershot", "chip", "kick", "finish", "direct_shot", "cross", "corner", "penalty")):
                    if not _is_ball_behind_back_shooter(P, p_gy0, b_gy0, t0):
                        kicker_layer = P
                    break

        def _eval_depth_state(t_q: float) -> tuple[float, tuple[Any, ...]]:
            """Berechnet `(z_index, rank_signature)` für den Ball zum Zeitpunkt `t_q`."""
            bx, by, b_gy = _sample_pos_at_t(L, t_q)
            altitude = max(0.0, b_gy - by)
            base_z = calculate_scene_depth(b_gy, view_id=view_id, pos_x=bx, is_away=is_away, is_ball=True)

            # 1. Torlinien-/Netz-Übergang in front_view / goal_review
            # Bei Toren mit bekanntem t_goal erst beim echten Torlinien-Durchtritt (~1 Frame vor t_goal)
            # auf in_net (1900) abfallen, damit der Ball im Flug nicht vorzeitig hinter GK (2000) verschwindet.
            if (
                is_front_view
                and goal_line_y is not None
                and goal_x_min <= bx <= goal_x_max
                and b_gy <= goal_line_y + 1.5
                and (is_receding_front or b_gy <= goal_line_y - 1.5)
                and (t_goal_ref is None or t_q > t_goal_ref + 1e-4)
            ):
                return 1900.0, ("in_net",)

            # 2. Aktiver Ballführer am Boden (ohne GK / Statisten)
            carrier_layer: Optional[dict[str, Any]] = None
            carrier_dist: float = 999999.0
            if altitude <= 35.0:
                for P in player_layers:
                    eid = str(P.get("entity_id", "")).lower()
                    if "gk" in eid or eid in ("player_gk", "home_player_0", "away_player_0"):
                        continue
                    if any(k in eid for k in ("ambient", "crowd", "referee", "statist")):
                        continue
                    pt0 = float(P.get("t_start", 0.0))
                    pt1 = float(P.get("t_end", duration_sec))
                    if not (pt0 - 0.05 <= t_q <= pt1 + 0.05):
                        continue
                    px, py, p_gy = _sample_pos_at_t(P, t_q)
                    if _is_ball_behind_back_shooter(P, p_gy, b_gy, t_q):
                        continue
                    if abs(px - bx) <= 65.0 and abs(p_gy - b_gy) <= 35.0:
                        d = math.hypot(px - bx, py - by)
                        if d < carrier_dist:
                            carrier_dist = d
                            carrier_layer = P

            if carrier_layer is not None and carrier_dist <= 65.0:
                p_view = str(carrier_layer.get("view") or carrier_layer.get("view_id") or "").lower()
                p_action = str(carrier_layer.get("action_id") or carrier_layer.get("action") or "").lower()
                p_z = float(carrier_layer.get("placement", {}).get("z_index", carrier_layer.get("z", base_z)))
                is_kick = any(k in p_action for k in ("pass", "powershot", "chip", "kick", "finish", "direct_shot", "cross", "corner", "penalty"))
                _, _, p_gy = _sample_pos_at_t(carrier_layer, t_q)
                at_contact_moment = (t_shot_ref is not None and abs(t_q - t_shot_ref) <= 0.035)
                back_depth_margin = 3.0 if p_view == "cam_back" else 8.0
                ball_physically_behind_kicker = (
                    is_front_view
                    and ("back" in p_view)
                    and (b_gy < p_gy - back_depth_margin)
                    and (altitude < 85.0)
                    and not at_contact_moment
                )
                if is_kick:
                    cz = min(base_z, p_z - 2.0) if ball_physically_behind_kicker else (p_z + 2.0)
                elif "back" in p_view:
                    cz = (p_z - 2.0) if (b_gy < p_gy - 5.0) else (p_z + 2.0)
                elif "front" in p_view:
                    cz = p_z + 2.0
                elif is_side_view:
                    cz = p_z + 1.0
                else:
                    cz = base_z
                return round(cz, 2), ("carrier", str(carrier_layer.get("entity_id") or ""), cz < p_z)

            # 3. Freier Ballflug / Pass / Torschuss: reine ground_y-Tiefen-Rangfolge gegen ALLE überlappenden Spieler
            final_z = base_z
            if kicker_layer is not None and (t_q <= t0 + CONTACT_GUARD_SEC):
                kz = float(kicker_layer.get("placement", {}).get("z_index", kicker_layer.get("z", base_z)))
                final_z = max(final_z, kz + 2.0)

            behind_ids: list[str] = []
            front_ids: list[str] = []
            for P in player_layers:
                pt0 = float(P.get("t_start", 0.0))
                pt1 = float(P.get("t_end", duration_sec))
                if not (pt0 - 0.02 <= t_q <= pt1 + 0.02):
                    continue
                eid = str(P.get("entity_id", "")).lower()
                is_gk_p = ("gk" in eid or eid in ("player_gk", "home_player_0", "away_player_0"))
                x_tol = 140.0 if is_gk_p else 85.0
                px, _, p_gy = _sample_pos_at_t(P, t_q)
                if abs(px - bx) > x_tol:
                    continue

                pz = float(P.get("placement", {}).get("z_index", P.get("z", 0.0)))
                if b_gy < p_gy - 2.0:
                    if is_front_view and is_gk_p and t_goal_ref is not None and t_q <= t_goal_ref + 1e-4:
                        continue
                    # In front_view: fliegt ein nicht-wegfliegender Ball klar ÜBER Kopfhöhe des näheren Feldspielers
                    # (Sprite-Höhe 430-470px @ 1024x1080 -> 480 * p_scale ≈ 135px @ scale 0.28),
                    # darf er nicht abgeschnitten werden; wegfliegende Kopfbälle/Schüsse, flache Bälle & side_view bleiben strikt dahinter.
                    if is_front_view and not is_gk_p and not is_receding_front:
                        _p_pl = P.get("placement") or {}
                        _sfy = _p_pl.get("scale_from_y") if isinstance(_p_pl, dict) else None
                        if isinstance(_sfy, dict) and "scale_near" in _sfy and "scale_far" in _sfy:
                            _yf = float(_sfy.get("y_far", 681.0))
                            _yn = float(_sfy.get("y_near", 1210.0))
                            _u = max(0.0, min(1.0, (p_gy - _yf) / max(1.0, _yn - _yf)))
                            _p_sc = (float(_sfy["scale_far"]) + _u * (float(_sfy["scale_near"]) - float(_sfy["scale_far"]))) * float(_p_pl.get("scale_mul", 1.0))
                        else:
                            _p_sc = 0.28 * float(_p_pl.get("scale_mul", 1.0))
                        _head_clear_px = max(90.0, 480.0 * _p_sc)
                        if by < p_gy - _head_clear_px:
                            final_z = max(final_z, pz + 1.0)
                            front_ids.append(eid or str(id(P)))
                            continue
                    # Ball liegt räumlich HINTER Spieler P -> zwingend hinter P rendern
                    final_z = min(final_z, pz - 1.0)
                    behind_ids.append(eid or str(id(P)))
                elif b_gy > p_gy + 2.0 and not is_gk_p:
                    # Ball liegt räumlich VOR Feldspieler P
                    final_z = max(final_z, pz + 1.0)
                    front_ids.append(eid or str(id(P)))

            sig = ("flight", tuple(sorted(set(behind_ids))))
            return round(final_z, 2), sig

        # Kurze oder statische Segmente ohne Split direkt auswerten
        if seg_dur < (2.0 * MIN_SPLIT_DUR_SEC + 0.02):
            z_single, _ = _eval_depth_state(0.5 * (t0 + t1))
            out_prop_layers.append(_slice_ball_layer_segment(L, t0, t1, z_single, 0, is_split=False))
            continue

        # Über das Segment in 30fps-Schritten samplen und echte Tiefen-Rangwechsel finden
        n_steps = max(2, int(math.ceil(seg_dur / SAMPLE_DT)))
        sample_ts = [min(t1, t0 + i * (seg_dur / n_steps)) for i in range(n_steps + 1)]
        samples = [(ts, *_eval_depth_state(ts)) for ts in sample_ts]

        split_times: list[float] = []
        last_sig = samples[0][2]
        last_z = samples[0][1]
        last_cut = t0
        for ts, z_val, sig in samples[1:]:
            if sig != last_sig:
                # Übergang nur dann splitten, wenn nicht im Kontakt-Schutzfenster und Mindestdauer erfüllt
                in_net_flip = (sig[0] == "in_net") != (last_sig[0] == "in_net")
                z_changed = abs(z_val - last_z) >= 1.5 or in_net_flip
                if (
                    z_changed
                    and (ts - last_cut) >= MIN_SPLIT_DUR_SEC
                    and (t1 - ts) >= MIN_SPLIT_DUR_SEC
                    and (ts - t0) >= CONTACT_GUARD_SEC
                    and (in_net_flip or (t1 - ts) >= CONTACT_GUARD_SEC)
                ):
                    split_times.append(round(ts, 4))
                    last_cut = ts
                    last_sig = sig
                    last_z = z_val
                    if len(split_times) >= MAX_SPLITS_PER_SEGMENT:
                        break
            else:
                last_z = z_val

        boundaries = [t0] + split_times + [t1]
        raw_segs: list[tuple[float, float, float]] = []
        for st0, st1 in zip(boundaries, boundaries[1:]):
            sub_samples = [z_v for (ts_v, z_v, sg_v) in samples if st0 - 1e-4 <= ts_v < st1 - 1e-4]
            sub_sigs = [sg_v for (ts_v, _, sg_v) in samples if st0 - 1e-4 <= ts_v < st1 - 1e-4]
            if not sub_samples:
                sub_samples = [z_v for (ts_v, z_v, sg_v) in samples if st0 - 1e-4 <= ts_v <= st1 + 1e-4]
                sub_sigs = [sg_v for (ts_v, _, sg_v) in samples if st0 - 1e-4 <= ts_v <= st1 + 1e-4]
            if any(sg[0] == "in_net" for sg in sub_sigs):
                sub_z = 1900.0
            elif sub_samples:
                z_mid, _ = _eval_depth_state(0.5 * (st0 + st1))
                # Wenn irgendein Sample im Sub-Segment hinter einem Spieler liegt, dieses tiefere z respektieren
                behind_zs = [z_v for (ts_v, z_v, sg_v) in samples if st0 - 1e-4 <= ts_v < st1 - 1e-4 and sg_v[0] == "flight" and sg_v[1]]
                sub_z = min(behind_zs) if behind_zs else z_mid
            else:
                sub_z, _ = _eval_depth_state(0.5 * (st0 + st1))
            # Benachbarte Sub-Segmente mit identischem z_index sauber zusammenführen (keine redundanten FFmpeg-Inputs)
            if raw_segs and abs(raw_segs[-1][2] - sub_z) < 1.5:
                raw_segs[-1] = (raw_segs[-1][0], st1, min(raw_segs[-1][2], sub_z))
            else:
                raw_segs.append((st0, st1, sub_z))

        is_split = len(raw_segs) > 1
        for sub_idx, (st0, st1, sub_z) in enumerate(raw_segs):
            out_prop_layers.append(
                _slice_ball_layer_segment(L, st0, st1, sub_z, sub_idx, is_split=is_split)
            )

    return out_prop_layers


def _resolve_dynamic_side_view_player_z_sorting(
    player_layers: list[dict[str, Any]],
    bg_ctx: dict[str, Any],
    duration_sec: float,
    far_post_y: float = 825.0,
) -> list[dict[str, Any]]:
    """
    WP E Baustelle 2: Dynamisches Segment-Z-Sorting & Y-Crossing-Split in side_view.
    1. Berechnet z_index dynamisch anhand des Segment-ground_y (z_index = 3200.0 + seg_ground_y * 0.1).
    2. Wenn sich ein Spieler während eines Segments in Y bewegt und die Y-Tiefe eines nahen Mitspielers/Gegners
       mit |dx| < 140px kreuzt, teilt es das Segment am Schnittzeitpunkt t_cross in zwei Sub-Layer mit
       jeweils aktualisiertem z_index.
    """
    fps = float(bg_ctx.get("fps", 30.0))
    is_away = "away" in str(bg_ctx.get("view_id") or bg_ctx.get("view") or "").lower()

    def _is_outfield_player(L: dict[str, Any]) -> bool:
        if L.get("placement", {}).get("kind") != "player_bg":
            return False
        eid = str(L.get("entity_id", "")).lower()
        if eid in ("player_gk", "home_player_0", "away_player_0") or "gk" in eid:
            return False
        if float(L.get("placement", {}).get("z_index", 0.0)) == 3100.0:
            return False
        return True

    other_layers = [L for L in player_layers if not _is_outfield_player(L)]
    outfield_layers = [dict(L) for L in player_layers if _is_outfield_player(L)]

    # Initial base z_index for all outfield segments based on segment midpoint
    for L in outfield_layers:
        t0 = float(L.get("t_start", 0.0))
        t1 = float(L.get("t_end", duration_sec))
        t_mid = (t0 + t1) / 2.0
        x_mid, _, gy_mid = _sample_pos_at_t(L, t_mid)
        L.setdefault("placement", {})["z_index"] = _calc_player_z_index(gy_mid, far_post_y, pos_x=x_mid, is_away=is_away)

    # Iterative crossing detection & split
    max_passes = 6
    for _ in range(max_passes):
        crossing_found = False
        n = len(outfield_layers)
        for i in range(n):
            if crossing_found:
                break
            for j in range(i + 1, n):
                l_a = outfield_layers[i]
                l_b = outfield_layers[j]
                if l_a.get("entity_id") == l_b.get("entity_id"):
                    continue

                t0_a, t1_a = float(l_a["t_start"]), float(l_a["t_end"])
                t0_b, t1_b = float(l_b["t_start"]), float(l_b["t_end"])

                t_overlap_start = max(t0_a, t0_b)
                t_overlap_end = min(t1_a, t1_b)

                if t_overlap_end - t_overlap_start < 0.08:
                    continue

                # Sample depths at overlap boundaries
                _, _, gy_a0 = _sample_pos_at_t(l_a, t_overlap_start)
                _, _, gy_b0 = _sample_pos_at_t(l_b, t_overlap_start)
                d_gy0 = gy_a0 - gy_b0

                _, _, gy_a1 = _sample_pos_at_t(l_a, t_overlap_end)
                _, _, gy_b1 = _sample_pos_at_t(l_b, t_overlap_end)
                d_gy1 = gy_a1 - gy_b1

                # Check sign change with genuine depth delta
                if (d_gy0 * d_gy1 < 0) and (abs(d_gy0 - d_gy1) >= 4.0):
                    denom = abs(d_gy0) + abs(d_gy1)
                    t_cross = t_overlap_start + (abs(d_gy0) / denom) * (t_overlap_end - t_overlap_start)
                    t_cross = round(t_cross, 4)

                    # Spatial proximity in X at crossing
                    xa_cross, _, _ = _sample_pos_at_t(l_a, t_cross)
                    xb_cross, _, _ = _sample_pos_at_t(l_b, t_cross)
                    dx = abs(xa_cross - xb_cross)

                    if dx < 140.0:
                        split_a = (t_cross - t0_a >= 0.04) and (t1_a - t_cross >= 0.04)
                        split_b = (t_cross - t0_b >= 0.04) and (t1_b - t_cross >= 0.04)

                        if split_a or split_b:
                            if split_a:
                                sub_a1, sub_a2 = _split_player_layer(l_a, t_cross, fps, far_post_y, is_away=is_away)
                                outfield_layers[i] = sub_a1
                                outfield_layers.append(sub_a2)
                            if split_b:
                                sub_b1, sub_b2 = _split_player_layer(l_b, t_cross, fps, far_post_y, is_away=is_away)
                                outfield_layers[j] = sub_b1
                                outfield_layers.append(sub_b2)
                            crossing_found = True
                            break

        if not crossing_found:
            break

    return other_layers + outfield_layers


def generate_composite_job(timeline: dict[str, Any], paths_cfg: dict[str, Any]) -> dict[str, Any]:
    world = require(timeline, "world", "timeline")
    render = require(timeline, "render", "timeline")
    entities = require(timeline, "entities", "timeline")
    props = timeline.get("props", []) or []

    fps = float(require(render, "fps", "timeline.render"))
    duration_sec = float(require(render, "duration_sec", "timeline.render"))

    # -----------------------------------------
    # 1. Resolve Contexts (BG, Pitch, Paths)
    # -----------------------------------------
    bg_ctx = resolve_background(world, paths_cfg)
    bg_ctx["duration_sec"] = duration_sec
    bg_ctx["fps"] = fps
    bg_ctx["player_scale"] = float(render.get("player_scale", 1.0))
    anchors = bg_ctx.get("anchors", {}) or {}
    
    pitch = Pitch(bg_ctx=bg_ctx)

    actions_dir = Path(require(paths_cfg, "actions_dir", "paths"))
    props_dir = Path(require(paths_cfg, "props_dir", "paths"))
    prop_modes_dir = Path(require(paths_cfg, "prop_modes_dir", "paths"))
    players_dir = Path(require(paths_cfg, "players_dir", "paths"))
    actions_render_root = Path(require(paths_cfg, "actions_output_dir", "paths"))
    assets_root = Path(paths_cfg.get("assets_root", Path(__file__).resolve().parent.parent.parent / "assets"))

    # -----------------------------------------
    # 2. Resolve Events and Build Content Layers (Players & Props)
    # -----------------------------------------
    player_layers: list[dict[str, Any]] = []
    entity_segments: dict[str, list[dict[str, Any]]] = {}
    event_times: dict[str, float] = {}

    project_root_dir = Path(paths_cfg.get("project_root") or Path(__file__).resolve().parent.parent.parent)
    leagues_dir = project_root_dir / "leagues"

    for entity in entities:
        entity_id = require(entity, "entity_id", "timeline.entity")
        player_id = require(entity, "player_id", "timeline.entity")
        entity_club_id = str(entity.get("club_id") or "").strip()

        player_cfg_path: Path | None = None
        if leagues_dir.is_dir():
            if entity_club_id:
                ssot_matches = sorted(leagues_dir.glob(f"*/{entity_club_id}/configs/players/{player_id}.json"))
                if ssot_matches:
                    player_cfg_path = ssot_matches[0]
            if player_cfg_path is None:
                ssot_any = sorted(leagues_dir.glob(f"*/*/configs/players/{player_id}.json"))
                if ssot_any:
                    player_cfg_path = ssot_any[0]
        if player_cfg_path is None:
            cand_club = (players_dir / entity_club_id / f"{player_id}.json") if entity_club_id else None
            if cand_club and cand_club.exists():
                player_cfg_path = cand_club
            elif (players_dir / f"{player_id}.json").exists():
                player_cfg_path = players_dir / f"{player_id}.json"
            else:
                matches = sorted(players_dir.glob(f"**/{player_id}.json"))
                if matches:
                    player_cfg_path = matches[0]
        player_cfg = load_json(player_cfg_path) if (player_cfg_path and player_cfg_path.exists()) else {}

        if not entity.get("actions"):
            raise ValueError(f"Entity '{entity_id}' is missing inline 'actions' in timeline.")

        sequence = _build_inline_sequence(entity, actions_dir)
        stamped_sequence = []
        t_cursor = float(entity.get("t_offset", 0.0))
        
        for step in sequence:
            if step.get("until_event"):
                ev = step["until_event"]
                if ev not in event_times:
                    raise KeyError(f"Action references unknown or future event '{ev}'. Ensure the emitting entity is listed earlier.")
                dur = max(0.0, event_times[ev] - t_cursor)
            elif "duration_sec" in step:
                dur = float(step["duration_sec"])
            else:
                timing = step.get("action_cfg", {}).get("timing", {})
                f_start = int(timing.get("frame_start", 0))
                f_end = int(timing.get("frame_end", 30))
                a_fps = float(timing.get("fps", 30.0))
                dur = max(0.0, (f_end - f_start + 1.0) / a_fps) if a_fps > 0 else 0.0
                
            s = dict(step)
            s["t_start"] = round(t_cursor, 4)
            s["t_end"] = round(t_cursor + dur, 4)
            s["duration_sec"] = dur
            stamped_sequence.append(s)
            t_cursor += dur

            # Collect events from this step immediately
            action_cfg = s.get("action_cfg") or {}
            timing = action_cfg.get("timing") or {}
            frame_start = int(timing.get("frame_start", 0))
            
            # Events aus Timeline oder Fallback aus Action-Config
            step_events = s.get("events", [])
            if not step_events and "events" in action_cfg:
                step_events = action_cfg["events"]
                s["events"] = step_events

            for ev in step_events:
                event_id = str(ev["event_id"])
                frame_local = int(ev.get("frame", frame_start))
                frame_offset = max(0, frame_local - frame_start)
                t_event = s["t_start"] + (frame_offset / float(fps))
                event_times[event_id] = round(t_event, 4)

            # NEU: t_event in lokalen Routen auflösen und in lokale Sekunden umwandeln
            if s.get("route"):
                resolved_route = []
                for rk in s.get("route"):
                    new_rk = dict(rk)
                    if "t_event" in new_rk:
                        ev = str(new_rk.pop("t_event"))
                        if ev not in event_times:
                            raise KeyError(f"Action route references unknown or future event '{ev}'")
                        ev_global_t = event_times[ev] + float(new_rk.pop("t_offset", 0.0))
                        local_t = max(0.0, ev_global_t - s["t_start"])
                        new_rk["t"] = round(local_t, 4)
                    resolved_route.append(new_rk)
                stamped_sequence[-1]["route"] = resolved_route
                stamped_sequence[-1]["routes"] = resolved_route # FIX: Synchronisiert beide Keys

            # NEU: Auch 'rot' Keys auflösen (unterstützt lokale Zeiten und t_event)
            if s.get("rot"):
                resolved_rot = []
                for rk in s.get("rot"):
                    new_rk = dict(rk)
                    if "t_event" in new_rk:
                        ev = str(new_rk.pop("t_event"))
                        if ev not in event_times:
                            raise KeyError(f"Action rot references unknown or future event '{ev}'")
                        ev_global_t = event_times[ev] + float(new_rk.pop("t_offset", 0.0))
                        new_rk["t"] = round(ev_global_t - s["t_start"], 4)
                    resolved_rot.append(new_rk)
                stamped_sequence[-1]["rot"] = resolved_rot



        anchor_id = entity.get("spawn_anchor")
        ax = float(anchors.get(anchor_id, {}).get("x", 0.0)) if anchor_id else 0.0
        ay = float(anchors.get(anchor_id, {}).get("y", 0.0)) if anchor_id else 0.0
        ox = float(entity.get("spawn_offset", {}).get("x", 0.0))
        oy = float(entity.get("spawn_offset", {}).get("y", 0.0))
        initial_pos = (ax + ox, ay + oy)

        layers, segments = build_player_layers(
            entity=entity,
            sequence=stamped_sequence,
            initial_pos=initial_pos,
            anchors=anchors,
            bg_ctx=bg_ctx,
            action_out_dir=actions_render_root,
            player_cfg=player_cfg,
        )

        player_layers.extend(layers)
        entity_segments[entity_id] = segments

    # Build prop layers from their mode timelines
    prop_layers: list[dict[str, Any]] = []

    for prop_ref in props:
        resolved_segments = _resolve_prop_mode_timeline(
            prop_ref=prop_ref,
            event_times=event_times,
            duration_sec=duration_sec,
        )

        for seg_ref in resolved_segments:
            seg_t0 = float(seg_ref["t_start"])
            seg_t1 = float(seg_ref["t_end"])
            seg_dur = max(0.0, seg_t1 - seg_t0)

            if seg_dur <= 0:
                continue

            seg_bg_ctx = dict(bg_ctx)

            seg_bg_ctx["player_projection"] = bg_ctx.get("player_projection")
            seg_bg_ctx["prop_projection"] = bg_ctx.get("prop_projection")
            seg_bg_ctx["duration_sec"] = seg_dur
            seg_bg_ctx["fps"] = fps

            built = build_prop_layers(
                props_cfg=[seg_ref],
                prop_cfg_dir=props_dir,
                prop_modes_dir=prop_modes_dir,
                entity_segments=entity_segments,
                bg_ctx=seg_bg_ctx,
                pitch=pitch,
            )

            for layer in built:
                prop_layers.append(_shift_layer_times(layer, seg_t0, seg_t1))

    # -----------------------------------------
    # 3. Build Environment & FX Layers
    # -----------------------------------------
    _bg_home_club = str(
        render.get("home_team")
        or (render.get("match_context") or {}).get("home_team")
        or (timeline.get("playbook") or {}).get("home_team")
        or ""
    ).strip()
    pitch_overlay_layer, bg_ctx_updates = _handle_dynamic_background(
        bg_ctx, assets_root, home_club=_bg_home_club
    )
    bg_ctx.update(bg_ctx_updates)

    goal_and_net_layers = _build_goal_and_net_layers(
        bg_ctx["view_id"], assets_root, duration_sec, prop_layers, render, timeline
    )
    crowd_flag_layers = _build_crowd_flag_layers(render, bg_ctx, assets_root, duration_sec)
    weather_layer = _build_weather_layer(world, assets_root, duration_sec)

    # -----------------------------------------
    # 4. Assemble and Sort All Layers by Z-Index
    # -----------------------------------------
    # WP E Baustelle 2: Dynamisches Segment-Z-Sorting & Y-Crossing-Split in side_view und Tiefenschichtung in front_view
    if "side" in normalize_view_id(str(bg_ctx.get("view_id", ""))):
        player_layers = _resolve_dynamic_side_view_player_z_sorting(
            player_layers=player_layers,
            bg_ctx=bg_ctx,
            duration_sec=duration_sec,
        )
    else:
        player_layers = _resolve_dynamic_front_view_player_z_sorting(
            player_layers=player_layers,
            bg_ctx=bg_ctx,
            duration_sec=duration_sec,
        )

    # Dynamisches Z-Sorting für den Ball (Rückkameras vs. Frontkameras & Painter's Depth)
    prop_layers = _resolve_dynamic_ball_z_sorting(
        prop_layers=prop_layers,
        player_layers=player_layers,
        bg_ctx=bg_ctx,
        duration_sec=duration_sec,
        goal_event=render.get("goal_event") or timeline.get("goal_event"),
    )

    # Layers to be Y-sorted (content, goal frames, net layers, pitch overlays, name badges)
    badge_layers = render.get("badge_layers", []) or []
    sortable_layers = player_layers + prop_layers + badge_layers
    if goal_and_net_layers:
        sortable_layers.extend(goal_and_net_layers)
    if pitch_overlay_layer:
        sortable_layers.append(pitch_overlay_layer)

    sortable_layers.sort(key=_layer_sort_key)

    # Background layers (drawn behind sorted content)
    all_layers = crowd_flag_layers + sortable_layers

    # Overlay rendering specifically added from timeline (like pre-rendered sequences)
    if "fullscreen_overlays" in render:
        for overlay in render["fullscreen_overlays"]:
            if overlay.get("t_start", 0.0) >= overlay.get("t_end", duration_sec):
                continue
            
            # wir bauen ein basic layer format für composite
            l_dict = {
                "name": overlay.get("name", "fullscreen_overlay"),
                "layer_type": "prop",
                "t_start": overlay.get("t_start", 0.0),
                "t_end": overlay.get("t_end", duration_sec),
                "png": overlay.get("src"),
                "start_number": overlay.get("start_frame_idx", 0),
                "start_frame": 0,
                "placement": {
                    "kind": "fullscreen"
                },
                "frame_data": overlay.get("frame_data", [])
            }
            if overlay.get("name") in ["ball_sequence_back", "ball_sequence"]:
                # Ball (Teil 2) soll zwingend hinter den Spielern gerendert werden
                all_layers.insert(len(crowd_flag_layers), l_dict)
            elif overlay.get("name") == "idle_ball_foil":
                # Idle-Ball liegt hinter dem Spieler (Spieler steht vor dem Ball)
                all_layers.insert(len(crowd_flag_layers), l_dict)
            elif overlay.get("name") == "ball_sequence_front":
                # Ball fliegt vor der Mauer (Z_WALL=2500), aber HINTER dem Schützen (Z_SHOOTER)
                from pipeline.core.common import Z_SHOOTER as _Z_SHOOTER
                inserted = False
                for i, layer in enumerate(all_layers):
                    z = float(layer.get("placement", {}).get("z_index", 0.0))
                    if z >= _Z_SHOOTER:
                        all_layers.insert(i, l_dict)
                        inserted = True
                        break
                if not inserted:
                    all_layers.append(l_dict)
            else:
                all_layers.append(l_dict)

    # Foreground layers (drawn on top of sorted content)
    if weather_layer:
        all_layers.append(weather_layer)

    # -----------------------------------------
    # 5. Build Final Composite Job
    # -----------------------------------------
    template_cfg = {}

    # Load player defaults for global anchor
    player_defaults_path = Path(__file__).resolve().parent.parent.parent / "config" / "engine" / "player_defaults.json"
    player_defaults = load_json(player_defaults_path)
    anchor_defaults = player_defaults.get("anchor", {})
    global_anchor_x, global_anchor_y = float(anchor_defaults.get("x", 512.0)), float(anchor_defaults.get("y", 755.0))

    shadow_cfg = player_defaults.get("shadow", {})
    shadow_squash = float(shadow_cfg.get("shadow_squash", 0.25))
    shadow_y_offset = float(shadow_cfg.get("shadow_y_offset", 0.0))

    job = build_composite_job(
        timeline=timeline,
        bg_ctx=bg_ctx,
        layers=all_layers,
        template_cfg=template_cfg,
    )
    job["face_mode"] = timeline.get("face_mode") or paths_cfg.get("face_mode") or "photo"
    
    job["global_anchor"] = {"x": global_anchor_x, "y": global_anchor_y}
    job["shadow_defaults"] = {
        "shadow_squash": shadow_squash,
        "shadow_y_offset": shadow_y_offset
    }

    out_name = require(render, "out_name", "timeline.render")
    videos_out_dir = None
    if "videos_output_dir" in paths_cfg:
        videos_out_dir = Path(paths_cfg["videos_output_dir"])
    elif "videos_out_dir" in paths_cfg:
        videos_out_dir = Path(paths_cfg["videos_out_dir"])
    else:
        raise KeyError("paths config needs 'videos_output_dir' or 'videos_out_dir'")

    job["out_mp4"] = str((videos_out_dir / f"{out_name}.mp4")).replace("\\", "/")

    # Erzeuge optionalen Unterordner
    playbook_type = render.get("playbook_type", "misc")
    match_folder = render.get("match_folder", "")
    mc = render.get("match_context") or {}
    home_team = mc.get("home_team")
    away_team = mc.get("away_team")
    
    if match_folder:
        target_dir = videos_out_dir / match_folder
    elif home_team and away_team:
        target_dir = videos_out_dir / f"{home_team}_{away_team}".lower()
    else:
        target_dir = videos_out_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    job["out_mp4"] = str((target_dir / f"{out_name}.mp4")).replace("\\", "/")

    # Build Camera Track
    aspect_ratio = render.get("aspect_ratio", "16:9") # Default to 16:9
    
    render_profiles = paths_cfg.get("render_profiles", {
        "16:9": {"w": 2560, "h": 1440},
        "9:16": {"w": 1080, "h": 1920}
    })
    profile = render_profiles.get(aspect_ratio, render_profiles.get("16:9", {"w": 2560, "h": 1440}))
    # Honor explicit per-timeline output dimensions (e.g. lineup 1920x1080) without touching global profiles
    if render.get("output_width") and render.get("output_height"):
        raw_w = int(render["output_width"])
        raw_h = int(render["output_height"])
    else:
        raw_w = int(profile["w"])
        raw_h = int(profile["h"])
    # Force even dimensions for output resolution to prevent FFmpeg chroma errors
    out_w = raw_w + (raw_w % 2)
    out_h = raw_h + (raw_h % 2)

    if "camera_track" in timeline:
        job["camera"] = _build_camera_track(
            camera_track_def=timeline["camera_track"],
            event_times=event_times,
            all_layers=all_layers,
            duration_sec=duration_sec,
            out_w=out_w,
            out_h=out_h,
            view_id=str(bg_ctx.get("view_id") or timeline.get("view_id", "")),
            playbook_type=str(playbook_type),
        )
        job["camera"]["compensate_target_depth"] = timeline.get("compensate_target_depth", False)
        # NEU: Übergebe den Modus an den Worker für die crop_y Logik (z.B. static Y-Bottom Alignment)
        job["camera"]["mode"] = timeline.get("camera_mode", "follow")
        if bg_ctx:
            job["camera"]["player_projection"] = bg_ctx.get("player_projection")

    # Dynamic Celebration Zoom in side_view (WP D)
    if timeline.get("camera_track_source") != "virtual_broadcast":
        _apply_side_view_celebration_zoom(
            job=job,
            bg_ctx=bg_ctx,
            render=render,
            timeline=timeline,
            all_layers=all_layers,
            duration_sec=duration_sec,
            out_w=out_w,
            out_h=out_h,
        )

    # Extract UI Elements generated by ui_resolver
    goal_event = render.get("goal_event") or timeline.get("goal_event")
    is_goal = bool(goal_event.get("is_goal", True)) if goal_event else False
    t_goal = float(goal_event.get("t_goal", 0.0)) if goal_event else 0.0

    ui_elements = list(timeline.get("ui_elements", []))
    if is_goal and t_goal > 0.0 and ui_elements:
        has_dynamic_score = any("enable" in elem and "lt(t" in str(elem.get("enable", "")) for elem in ui_elements)
        if not has_dynamic_score:
            from pipeline.resolvers.ui_resolver import _is_away_scorer
            away_scored = _is_away_scorer(render, goal_event)

            new_ui = []
            for elem in ui_elements:
                sub_type = elem.get("sub_type", "")
                is_home = (sub_type == "home_score")
                is_away = (sub_type == "away_score")
                if not is_home and not is_away and elem.get("type") == "drawtext":
                    try:
                        int(elem.get("text", ""))
                        x_pos = float(elem.get("x", 0))
                        if x_pos < 500:
                            is_home = True
                        else:
                            is_away = True
                    except ValueError:
                        pass

                should_split = (is_home and not away_scored) or (is_away and away_scored)
                if should_split and "enable" not in elem:
                    try:
                        base_val = int(elem.get("text", 0))
                    except ValueError:
                        base_val = 0
                    elem_pre = dict(elem)
                    elem_pre["enable"] = f"lt(t, {round(t_goal, 3)})"
                    elem_post = dict(elem)
                    elem_post["text"] = str(base_val + 1)
                    elem_post["enable"] = f"gte(t, {round(t_goal, 3)})"
                    new_ui.extend([elem_pre, elem_post])
                else:
                    new_ui.append(elem)
            ui_elements = new_ui

    # Paket E1: Broadcast Wipe & Frontal Celebration Close-Up (nur bei is_goal & aktiviertem Flag)
    cc_cfg = None
    try:
        from core.celebration_closeup import build_celebration_closeup_job_config
        cc_cfg = build_celebration_closeup_job_config(
            timeline=timeline,
            render=render,
            paths_cfg=paths_cfg,
            assets_root=assets_root,
            out_w=out_w,
            out_h=out_h,
        )
    except Exception as _cc_err:
        print(f"[Composite] WARN: celebration_closeup config failed: {_cc_err}", flush=True)
        cc_cfg = None

    # Goal Lower-Third (WP E Baustelle 4): Suppressed in REPLAY or when E1 Close-Up provides its own Scorer Card
    is_replay = bool(timeline.get("render", {}).get("is_replay", False) or render.get("is_replay", False))
    if is_replay or cc_cfg is not None:
        ui_elements = [e for e in ui_elements if e.get("sub_type") != "goal_lower_third"]
    elif is_goal:
        if not any(e.get("sub_type") == "goal_lower_third" for e in ui_elements):
            from pipeline.resolvers.ui_resolver import build_goal_lower_third
            render_dict = dict(render)
            if "goal_event" not in render_dict and goal_event:
                render_dict["goal_event"] = goal_event
            lt_elems = build_goal_lower_third(render_dict, paths_cfg, assets_root, bg_ctx)
            ui_elements.extend(lt_elems)

    job["ui_elements"] = ui_elements
    if cc_cfg is not None:
        job["celebration_closeup"] = cc_cfg
        # Teil 1 nur bis knapp hinter t_cut rendern (spart ~40% Hauptpass-Renderzeit!)
        part1_render_dur = round(min(float(job.get("duration_sec", duration_sec)), float(cc_cfg["t_cut"]) + 0.12), 3)
        job["duration_sec"] = part1_render_dur

    if bg_ctx and bg_ctx.get("bg_src") and "bg" not in job:
        job["bg"] = {
            "src": str(bg_ctx["bg_src"]).replace("\\", "/"),
            "loop": bool(bg_ctx.get("bg_loop", False))
        }

    # Audio SFX Pipeline: Event-getriebene Audio-Cues extrahieren
    try:
        from core.audio_sfx import extract_audio_cues_from_timeline, build_ffmpeg_audio_filtergraph

        # Audio-Settings prüfen (Enable/Mute/Lautstärken)
        audio_cfg = timeline.get("audio_settings") or timeline.get("audio") or {}
        if isinstance(audio_cfg, dict):
            audio_enabled = audio_cfg.get("enabled", True)
            is_muted = audio_cfg.get("is_muted", False)
            amb_vol = float(audio_cfg.get("ambient_volume", 0.22))
            sfx_vol = float(audio_cfg.get("sfx_volume", 0.8))
        else:
            audio_enabled = bool(timeline.get("audio_enabled", True))
            is_muted = False
            amb_vol = float(timeline.get("ambient_volume", 0.22))
            sfx_vol = float(timeline.get("sfx_volume", 0.8))

        if not audio_enabled or is_muted:
            sfx_cues = []
            print("[Composite] Audio-SFX deaktiviert / stummgeschaltet.", flush=True)
        else:
            sfx_cues = extract_audio_cues_from_timeline(timeline)
            if "audio" in timeline and isinstance(timeline["audio"], list):
                sfx_cues = sfx_cues + timeline["audio"]

            # Volume Modifiers anwenden
            for cue in sfx_cues:
                cue_id = cue.get("cue_id", "")
                if "ambient" in cue_id or cue_id == "crowd_base":
                    if abs(amb_vol - 0.22) > 0.001:
                        cue["volume"] = round(cue.get("volume", 0.22) * (amb_vol / 0.22), 3)
                else:
                    if abs(sfx_vol - 0.8) > 0.001:
                        cue["volume"] = round(cue.get("volume", 0.8) * (sfx_vol / 0.8), 3)

        if sfx_cues:
            job["audio"] = sfx_cues
            _, fc_audio = build_ffmpeg_audio_filtergraph(sfx_cues, float(timeline.get("duration_sec", 4.0)))
            job["audio_mix"] = {
                "cue_count": len(sfx_cues),
                "filter_complex": fc_audio
            }
            print(f"[Composite] Audio-SFX: {len(sfx_cues)} Cue(s) generiert.", flush=True)
    except Exception as e:
        print(f"[Composite] WARN: Audio-Cue Extraktion fehlgeschlagen: {e}", flush=True)
        if "audio" in timeline:
            job["audio"] = timeline["audio"]


    if isinstance(timeline.get("meta"), dict) and timeline["meta"]:
        job.setdefault("meta", {}).update(timeline["meta"])

    return job


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--comp_out", required=True)
    ap.add_argument("--face-mode", choices=["photo", "stylized"], default=None)
    args = ap.parse_args()

    timeline_path = Path(args.timeline)
    paths_path = Path(args.paths)
    comp_out_path = Path(args.comp_out)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    timeline = load_json(timeline_path)

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config.path_resolver import load_paths_config
    paths_cfg = load_paths_config(
        paths_path,
        face_mode=args.face_mode or timeline.get("face_mode"),
    )

    job = generate_composite_job(timeline, paths_cfg)
    job["face_mode"] = args.face_mode or timeline.get("face_mode") or paths_cfg.get("face_mode", "photo")

    comp_out_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(comp_out_path, job)

    print("COMPOSITE JOB WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())