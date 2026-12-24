"""Timeline-owned portrait camera following the resolved scene."""

import math
from typing import Any

from pipeline.playbook_helpers import clamp_camera_center_to_canvas
from pipeline.core.tactical_ambient import compute_side_view_9_16_goal_framing


def _sample_keys(keys: list[dict[str, Any]], t: float) -> tuple[float, float] | None:
    if not keys:
        return None
    if t <= float(keys[0]["t"]):
        return float(keys[0]["x"]), float(keys[0]["y"])
    for left, right in zip(keys, keys[1:]):
        t0, t1 = float(left["t"]), float(right["t"])
        if t <= t1:
            f = max(0.0, min(1.0, (t - t0) / (t1 - t0))) if t1 > t0 else 1.0
            ease = left.get("ease", "linear")
            if ease == "ease_in_out":
                f = 0.5 - 0.5 * math.cos(math.pi * f)
            elif ease == "ease_in":
                f = 1.0 - math.cos(math.pi * f / 2.0)
            elif ease == "ease_out":
                f = math.sin(math.pi * f / 2.0)
            x = float(left["x"]) + f * (float(right["x"]) - float(left["x"]))
            y = float(left["y"]) + f * (float(right["y"]) - float(left["y"]))
            return x, y
    return float(keys[-1]["x"]), float(keys[-1]["y"])


def _sample_ball(prop: dict[str, Any], t: float) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    segments = prop.get("mode_timeline") or []
    if segments:
        segment = min(
            segments,
            key=lambda s: max(float(s.get("t_start", 0)) - t, 0, t - float(s.get("t_end", 0))),
        )
        keys = (segment.get("anim") or {}).get("pos") or []
        local_t = t - float(segment.get("t_start", 0))
    else:
        keys = (prop.get("anim") or {}).get("pos") or []
        local_t = t
    if not keys:
        spawn = prop.get("spawn_offset") or {}
        if "x" in spawn and "y" in spawn:
            position = float(spawn["x"]), float(spawn["y"])
            return position, position
    return _sample_keys(keys, local_t), _sample_keys(keys, float(keys[-1]["t"])) if keys else None


def _sample_actor(entity: dict[str, Any], t: float) -> tuple[float, float]:
    spawn = entity.get("spawn_offset") or {}
    x, y = float(spawn.get("x", 1280)), float(spawn.get("y", 720))
    cursor = float(entity.get("t_offset", 0))
    for action in entity.get("actions") or []:
        duration = float(action.get("duration_sec") or 0)
        route = action.get("routes") or action.get("route") or []
        if t < cursor:
            break
        if t < cursor + duration:
            offset = _sample_keys(route, t - cursor)
            return (x + offset[0], y + offset[1]) if offset else (x, y)
        if route:
            x += float(route[-1].get("x", 0))
            y += float(route[-1].get("y", 0))
        cursor += duration
    return x, y


def _simplify_track(track: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keep = {0, len(track) - 1}
    for i, pt in enumerate(track):
        if pt.get("pin_camera"):
            keep.add(i)
    pending = [(0, len(track) - 1)]
    while pending:
        first, last = pending.pop()
        start, end = track[first], track[last]
        span = end["t"] - start["t"]
        if span <= 0:
            continue
        worst_error, worst_index = 1.0, None
        for i in range(first + 1, last):
            point = track[i]
            fraction = (point["t"] - start["t"]) / span
            error = max(
                abs(point[field] - (start[field] + fraction * (end[field] - start[field]))) / tolerance
                for field, tolerance in (("x", 0.75), ("y", 0.75), ("zoom", 0.0005))
            )
            if error > worst_error:
                worst_error, worst_index = error, i
        if worst_index is not None:
            keep.add(worst_index)
            pending.extend(((first, worst_index), (worst_index, last)))
    return [track[i] for i in sorted(keep)]


def build_broadcast_camera(
    timeline: dict[str, Any], pitch: Any, zoom_multiplier: float = 1.0
) -> list[dict[str, Any]] | None:
    """Return a damped, viewport-safe keyframe track, or None without a ball."""
    ball = next((p for p in timeline.get("props", []) if p.get("prop_entity_id") == "ball"), None)
    if not ball or _sample_ball(ball, 0)[0] is None:
        return None
    steps = timeline.get("metadata", {}).get("camera_steps") or [{"t": 0, "focus": "auto"}]
    entities = timeline.get("entities") or []
    actors = {}
    for entity in entities:
        for key in (entity.get("entity_id"), entity.get("player_id")):
            if key:
                actors[str(key)] = entity
    goal = getattr(pitch, "goal_targets", {}).get("goal_middle")
    duration = float(
        timeline.get("duration_sec")
        or (timeline.get("render") or {}).get("duration_sec")
        or 0
    )
    if duration <= 0:
        raise ValueError("Die Kamera benötigt eine positive Timeline-Dauer.")

    # Preserve post-goal celebration phase (impact hold -> smooth pan/zoom -> scorer follow)
    # when the resolver already scheduled celebration keyframes after t_goal.
    goal_event = timeline.get("goal_event") or (timeline.get("render") or {}).get("goal_event") or {}
    is_goal = bool(goal_event.get("is_goal", False))
    t_goal = float(goal_event.get("t_goal") or 0.0)
    existing_cam = timeline.get("camera_track") or []
    celeb_tail: list[dict[str, Any]] = []
    live_end = duration
    if is_goal and t_goal > 0.0 and existing_cam:
        post_kfs = [k for k in existing_cam if float(k.get("t", -1.0)) >= t_goal + 0.25]
        _has_post_celeb = any(k.get("continuous_follow") or k.get("target_id") for k in post_kfs) or (
            len(post_kfs) >= 2
            and any(
                abs(float(k.get("x", 0.0)) - float(post_kfs[0].get("x", 0.0))) > 5.0
                or abs(float(k.get("zoom", 1.0)) - float(post_kfs[0].get("zoom", 1.0))) > 0.02
                for k in post_kfs[1:]
            )
        )
        if _has_post_celeb:
            t_hold = min(float(k["t"]) for k in post_kfs)
            if t_hold > 0.05:
                live_end = min(duration, t_hold)
                celeb_tail = [dict(k) for k in post_kfs if float(k["t"]) >= live_end - 1e-4]
    _bc_view_hint = " ".join(str(v or "") for v in (
        (timeline.get("render") or {}).get("view_id"),
        timeline.get("view_id"),
        timeline.get("view"),
        getattr(pitch, "view_id", ""),
        getattr(pitch, "name", ""),
    )).lower()
    _is_side_bc = ("side" in _bc_view_hint)
    pinned_live_kfs = [] if _is_side_bc else [
        dict(k) for k in existing_cam
        if k.get("pin_camera") and 0.05 < float(k.get("t", -1.0)) < live_end - 1e-3
    ]

    count = max(1, math.ceil(live_end * 10))
    track: list[dict[str, Any]] = []
    cx = cy = 0.0
    zoom = 1.0
    step_index = 0
    previous_t = 0.0
    for i in range(count + 1):
        t = min(live_end, i / 10)
        while step_index + 1 < len(steps) and float(steps[step_index + 1]["t"]) <= t:
            step_index += 1
        step = steps[step_index]
        focus = step.get("focus") or "auto"
        ball_pos, ball_end = _sample_ball(ball, t)
        if ball_pos is None:
            raise ValueError("Der Kamera-Balltrack enthält keine Positions-Keyframes.")
        requested_zoom = step.get("zoom")
        if requested_zoom is None:
            requested_zoom = 1.15 if step.get("step_type") == "tackle" else (
                1.10 if step.get("step_type") in ("finish", "lob_finish") else 1.0
            )
        target_zoom = max(1.0, min(10.0, float(requested_zoom) * float(zoom_multiplier)))
        tau = 0.30
        pin_side_goal_kf = False
        if focus in ("auto", "ball"):
            target_x, target_y = ball_pos
            if focus == "auto" and step.get("step_type") in ("finish", "lob_finish"):
                if not goal:
                    raise ValueError("Für den Kamera-Torblick fehlt der Toranker.")
                step_t = float(step.get("t", 0.0))
                t_shot_bc = float((timeline.get("goal_event") or {}).get("t_shot") or 0.0)
                t_pan_start = max(step_t, t_shot_bc + 0.08) if t_shot_bc > 0.0 else max(step_t, t_goal - 0.70)
                if _is_side_bc and t_goal > 0.0 and t >= t_pan_start:
                    # Side-View 9:16 Early-Arrive Tor-Framing erst ab t_shot (niemals vor Schussabgabe
                    # aufs leere Tor springen!), mit weichem tau=0.22 statt hartem 0.09-Sprung.
                    side_framing = compute_side_view_9_16_goal_framing(
                        goal_x_side=float(goal["x"]),
                        goal_y_side=float(goal["y"]),
                        kick_bx=float(ball_pos[0]),
                        t_kick=t_pan_start,
                        t_goal=t_goal,
                        user_zoom=target_zoom,
                        is_away_cam=float(goal["x"]) > 1280.0,
                    )
                    target_x = float(side_framing["impact_cam_x"])
                    target_y = float(side_framing["impact_cam_y"])
                    target_zoom = max(1.0, min(10.0, float(side_framing["impact_zoom"]) * float(zoom_multiplier)))
                    tau = 0.22
                    pin_side_goal_kf = (t >= t_goal - 0.25)
                elif not is_goal and t_goal > 0.0 and t >= t_goal:
                    # Nicht-Tor (Parade / Fehlschuss / Block): ruhiger Auslauf-Hold (~1.0s) am Kontaktpunkt
                    target_x, target_y = ball_pos
                    tau = 0.50
                else:
                    target_x += 0.25 * (float(goal["x"]) - target_x)
                    target_y += 0.25 * (float(goal["y"]) - target_y)
            elif focus == "auto" and ball_end and step.get("step_type") in ("pass", "flank"):
                target_x += 0.25 * (ball_end[0] - target_x)
                target_y += 0.25 * (ball_end[1] - target_y)
        elif focus == "goal":
            if not goal:
                raise ValueError("Für den Kamera-Torblick fehlt der Toranker.")
            target_x, target_y = float(goal["x"]), float(goal["y"])
        elif focus.startswith("actor:") and focus[6:] in actors:
            target_x, target_y = _sample_actor(actors[focus[6:]], t)
        else:
            raise ValueError(f"Unbekannter Kamera-Fokus: {focus}")
        if not track:
            cx, cy, zoom = target_x, target_y, target_zoom
        else:
            alpha = 1.0 - math.exp(-(t - previous_t) / tau)
            cx += alpha * (target_x - cx)
            cy += alpha * (target_y - cy)
            zoom += alpha * (target_zoom - zoom)
        zoom = round(zoom, 5)
        cx, cy = clamp_camera_center_to_canvas(cx, cy, zoom, "9:16")
        half_w, half_h = 405.0 / zoom, 720.0 / zoom
        cx = max(math.ceil(half_w * 100) / 100, min(math.floor((2560 - half_w) * 100) / 100, cx))
        cy = max(math.ceil(half_h * 100) / 100, min(math.floor((1440 - half_h) * 100) / 100, cy))
        kf_entry: dict[str, Any] = {"t": round(t, 3), "x": cx, "y": cy, "zoom": zoom, "ease": "linear"}
        if pin_side_goal_kf:
            kf_entry["pin_camera"] = True
        track.append(kf_entry)
        previous_t = t
    def _clamp_kf(kf: dict[str, Any]) -> None:
        z = max(1.0, min(10.0, float(kf.get("zoom", 1.0))))
        kf["zoom"] = round(z, 5)
        if "x" in kf and "y" in kf:
            kx, ky = clamp_camera_center_to_canvas(float(kf["x"]), float(kf["y"]), z, "9:16")
            half_w, half_h = 405.0 / z, 720.0 / z
            kf["x"] = max(math.ceil(half_w * 100) / 100, min(math.floor((2560 - half_w) * 100) / 100, kx))
            kf["y"] = max(math.ceil(half_h * 100) / 100, min(math.floor((1440 - half_h) * 100) / 100, ky))

    simplified = _simplify_track(track)
    if pinned_live_kfs:
        kept = [
            k for k in simplified
            if not any(abs(float(k["t"]) - float(pk["t"])) < 0.06 for pk in pinned_live_kfs)
        ]
        for pk in pinned_live_kfs:
            _clamp_kf(pk)
            kept.append(pk)
        simplified = sorted(kept, key=lambda k: float(k["t"]))
    if celeb_tail:
        tail_start = float(celeb_tail[0]["t"])
        if simplified and abs(float(simplified[-1]["t"]) - tail_start) < 0.05:
            simplified.pop()
        for kf in celeb_tail:
            _clamp_kf(kf)
        simplified.extend(celeb_tail)
    return simplified
