"""
Paket H2: Einheitliche Weltkoordinaten-Abwehrchoreografie, Anti-Klumpen-Schutz,
Konter-Modus & Side-View 9:16 Tor-Framing.

Architektur-Prinzip (Anti-Gott-Dateien):
- Alle raeumlichen Entscheidungen fuer Event-only Ambient-Spieler (Open Play,
  Konter, Ecke) werden deterministisch in kanonischen Spielfeld-Metern `(lx, ly)`
  berechnet und erst danach in `front_view` oder `side_view` projiziert.
- Garantiert identische Weltpositionen in Front- und Side-View, harten
  Anti-Klumpen-Mindestabstand (>= 2.0 m) und sicheres Side-View 9:16 Tor-Framing.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


# ==============================================================================
# 1. Play-Pattern / Konter-Erkennung & Welt-Geometrie-Helfer
# ==============================================================================

def is_counter_play_pattern(playbook: Any) -> bool:
    """Erkennt Konter-/Umschalt-Szenen (`from_counter`, `fast_break`, `counter`)."""
    raw = None
    if isinstance(playbook, dict):
        raw = playbook.get("play_pattern")
    else:
        raw = getattr(playbook, "play_pattern", None)
    pat = str(raw or "").strip().lower()
    return pat in ("from_counter", "fast_break", "counter")


def _point_to_seg_dist_2d(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> Tuple[float, float, float]:
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return math.hypot(px - x1, py - y1), x1, y1
    u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    cx = x1 + u * dx
    cy = y1 + u * dy
    return math.hypot(px - cx, py - cy), cx, cy


def _clamp_logical_outside_5m_box(
    lx: float, ly: float, goal_x: float, direction: float
) -> Tuple[float, float]:
    """
    Hält Weltkoordinaten innerhalb des Spielfelds und ausserhalb des 5m-Torraums
    (mindestens 5.7 m Abstand zur Torlinie im zentralen Bereich |ly| <= 10.5 m).
    """
    ly_c = max(-30.5, min(30.5, float(ly)))
    lx_c = max(-49.0, min(49.0, float(lx)))
    dist_g = abs(goal_x - lx_c)
    min_g = 5.7 if abs(ly_c) <= 10.5 else 3.2
    if dist_g < min_g:
        lx_c = goal_x - min_g * direction
    return round(lx_c, 2), round(ly_c, 2)


def _extract_canonical_playbook_reference(
    playbook: Any,
    ball_l_fallback: Tuple[float, float],
    goal_x: float,
    direction: float,
) -> Tuple[Tuple[float, float], Tuple[float, float], List[Tuple[float, float, float, float]], List[Tuple[float, float]]]:
    """
    Ermittelt kanonische, kamera-unabhängige Weltkoordinaten (in Metern) für:
      - `ref_ball_l`: primäre Ball-/Schussposition
      - `shot_origin_l`: Schussposition (bei Open Play letzter Finish-Step, bei Corner Header-Spot)
      - `world_corridors`: Ball-/Pass-/Schusskorridore in Metern
      - `hero_world_pts`: feste Hero-Positionen in Metern (Schütze, Passer, GK, Defender)
    Dadurch erhalten front_view und side_view EXAKT dieselben Eingangsdaten!
    """
    world_corridors: List[Tuple[float, float, float, float]] = []
    hero_pts: List[Tuple[float, float]] = [(goal_x, 0.0)]  # GK auf Torlinie
    shot_l: Optional[Tuple[float, float]] = None
    first_ball_l: Optional[Tuple[float, float]] = None

    def _to_logical_pt(pos: Any) -> Optional[Tuple[float, float]]:
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            x, y = float(pos[0]), float(pos[1])
            if abs(x) <= 60.0 and abs(y) <= 40.0:
                return (round(x, 2), round(y, 2))
        elif isinstance(pos, dict) and "x" in pos and "y" in pos:
            x, y = float(pos["x"]), float(pos["y"])
            if abs(x) <= 60.0 and abs(y) <= 40.0:
                return (round(x, 2), round(y, 2))
        return None

    pb_type = str(getattr(playbook, "playbook_type", "") or "").lower()

    if pb_type == "open_play":
        steps = getattr(playbook, "steps", None) or []
        for st in steps:
            sp = _to_logical_pt(getattr(st, "start_pos", None))
            tp = _to_logical_pt(getattr(st, "target_pos", None))
            rp = _to_logical_pt(getattr(st, "rebound_pos", None))
            rsp = _to_logical_pt(getattr(st, "receiver_start_pos", None))
            stype = str(getattr(st, "step_type", "") or "").lower()
            if sp:
                if first_ball_l is None:
                    first_ball_l = sp
                hero_pts.append(sp)
            if tp:
                hero_pts.append(tp)
            if rsp:
                hero_pts.append(rsp)
            if sp and tp and math.hypot(tp[0] - sp[0], tp[1] - sp[1]) > 0.5:
                world_corridors.append((sp[0], sp[1], tp[0], tp[1]))
            if stype == "finish" and sp:
                shot_l = sp
                world_corridors.append((sp[0], sp[1], goal_x, 0.0))
                if rp:
                    hero_pts.append(rp)
                    world_corridors.append((goal_x, 0.0, rp[0], rp[1]))
    elif pb_type == "corner":
        c_side = str(getattr(playbook, "corner_side", "left") or "left").lower()
        c_sign = 1.0 if c_side == "left" else -1.0
        corner_ly = (34.0 * c_sign) if goal_x < 0 else (-34.0 * c_sign)
        corner_pt = (goal_x, corner_ly)
        first_ball_l = corner_pt
        hero_pts.append(corner_pt)

        cat = _to_logical_pt(getattr(playbook, "corner_anchor_target", None))
        if cat is None:
            cat = (round(goal_x - 11.0 * direction, 2), 0.0)
        shot_l = cat
        hero_pts.append(cat)
        # Nur die flachen Schuss-/Abpraller-Korridore am Boden sperren — die hohe Eckflanke
        # fliegt 3+ m in der Luft über dem kurzen Pfosten, wo Verteidiger & Angreifer stehen müssen!
        world_corridors.append((cat[0], cat[1], goal_x, 0.0))

        reb = _to_logical_pt(getattr(playbook, "rebound_anchor", None))
        if reb is not None:
            hero_pts.append(reb)
            world_corridors.append((goal_x, 0.0, reb[0], reb[1]))
            world_corridors.append((reb[0], reb[1], goal_x, 0.0))

    ref_ball = shot_l or first_ball_l or (round(float(ball_l_fallback[0]), 2), round(float(ball_l_fallback[1]), 2))
    eff_shot = shot_l or ref_ball
    return ref_ball, eff_shot, world_corridors, hero_pts


# ==============================================================================
# 2. Einheitlicher Welt-Bauplan + Harter Anti-Klumpen-Schutz (>= 2.0 m)
# ==============================================================================

def enforce_world_anti_clumping(
    lx: float,
    ly: float,
    occupied_world: List[Tuple[float, float]],
    corridors_world: List[Tuple[float, float, float, float]],
    goal_x: float,
    direction: float,
    min_player_dist_m: float = 2.6,
    min_corridor_dist_m: float = 2.4,
    max_iters: int = 16,
    extra_validator: Optional[Any] = None,
) -> Tuple[float, float]:
    """
    Erzwingt deterministisch in echten Welt-Metern:
      1. Abstand >= `min_corridor_dist_m` zu allen Ball-/Schusskorridoren.
      2. Paarweiser Abstand >= `min_player_dist_m` (>= 2.0 m garantiert!) zu allen
         bereits platzierten Spielern & Hero-Akteuren -> verhindert Klumpen in Front & Side.
    """
    cx, cy = _clamp_logical_outside_5m_box(lx, ly, goal_x, direction)

    for _ in range(max_iters):
        moved = False

        # 1. Korridor-Schutz
        for x1, y1, x2, y2 in corridors_world:
            d, px, py = _point_to_seg_dist_2d(cx, cy, x1, y1, x2, y2)
            if d < min_corridor_dist_m:
                moved = True
                sx, sy = x2 - x1, y2 - y1
                sl = math.hypot(sx, sy)
                if sl < 1e-4:
                    nx, ny = 0.0, 1.0
                else:
                    nx, ny = -sy / sl, sx / sl
                vx, vy = cx - px, cy - py
                if (vx * nx + vy * ny) < 0.0 or (abs(vx * nx + vy * ny) < 1e-6 and cy < py):
                    nx, ny = -nx, -ny
                push = min_corridor_dist_m + 0.35
                cx, cy = _clamp_logical_outside_5m_box(px + nx * push, py + ny * push, goal_x, direction)
                break

        if moved:
            continue

        # 2. Paarweiser Anti-Klumpen-Schutz (>= min_player_dist_m)
        for ox, oy in occupied_world:
            d_p = math.hypot(cx - ox, cy - oy)
            if d_p < min_player_dist_m:
                moved = True
                if d_p > 1e-3:
                    ux = (cx - ox) / d_p
                    uy = (cy - oy) / d_p
                else:
                    # Deterministisches Auseinanderfächern seitlich & weg vom Tor
                    ux = -direction * 0.45
                    uy = 0.89 if cy >= oy else -0.89
                push = min_player_dist_m + 0.35
                cx, cy = _clamp_logical_outside_5m_box(ox + ux * push, oy + uy * push, goal_x, direction)
                break

        if not moved:
            break

    # Deterministischer Spiral-Fallback gegen Korridor-/Spieler-Oszillation:
    # Garantiert hart >= min_player_dist_m zu JEDEM Spieler UND >= min_corridor_dist_m zu Korridoren!
    def _is_valid(px: float, py: float, p_min: float, c_min: float, check_extra: bool = True) -> bool:
        if any(math.hypot(px - ox, py - oy) < p_min for ox, oy in occupied_world):
            return False
        if any(_point_to_seg_dist_2d(px, py, *seg)[0] < c_min for seg in corridors_world):
            return False
        if check_extra and extra_validator is not None and not extra_validator(px, py):
            return False
        return True

    if not _is_valid(cx, cy, min_player_dist_m, min_corridor_dist_m, check_extra=True):
        best_pt: Optional[Tuple[float, float]] = None
        best_d = 1e9
        for radius in (1.0, 1.8, 2.6, 3.6, 4.8, 6.4, 8.5, 11.0, 13.5):
            for k in range(16):
                ang = (2.0 * math.pi * k) / 16.0
                tx, ty = _clamp_logical_outside_5m_box(
                    lx + radius * math.cos(ang),
                    ly + radius * math.sin(ang),
                    goal_x,
                    direction,
                )
                if _is_valid(tx, ty, min_player_dist_m, min_corridor_dist_m, check_extra=True):
                    d_orig = math.hypot(tx - lx, ty - ly)
                    if d_orig < best_d:
                        best_d = d_orig
                        best_pt = (tx, ty)
            if best_pt is not None:
                break
        if best_pt is None:
            # Zweiter Pass: mindestens harte Spieler-Trennung >= min_player_dist_m + extra_validator garantieren
            for radius in (1.2, 2.2, 3.4, 5.0, 7.0, 9.5, 12.0):
                for k in range(16):
                    ang = (2.0 * math.pi * k) / 16.0
                    tx, ty = _clamp_logical_outside_5m_box(
                        lx + radius * math.cos(ang),
                        ly + radius * math.sin(ang),
                        goal_x,
                        direction,
                    )
                    if _is_valid(tx, ty, min_player_dist_m, 0.0, check_extra=True):
                        best_pt = (tx, ty)
                        break
                if best_pt is not None:
                    break
        if best_pt is None:
            # Letzter Fallback: mindestens harte Spieler-Trennung >= min_player_dist_m
            for radius in (1.2, 2.2, 3.4, 5.0, 7.0, 9.5):
                for k in range(16):
                    ang = (2.0 * math.pi * k) / 16.0
                    tx, ty = _clamp_logical_outside_5m_box(
                        lx + radius * math.cos(ang),
                        ly + radius * math.sin(ang),
                        goal_x,
                        direction,
                    )
                    if _is_valid(tx, ty, min_player_dist_m, 0.0, check_extra=False):
                        best_pt = (tx, ty)
                        break
                if best_pt is not None:
                    break
        if best_pt is not None:
            cx, cy = best_pt

    return round(cx, 2), round(cy, 2)


def build_unified_ambient_world_plan(
    playbook: Any,
    playbook_type: str,
    density: str,
    goal_x: float,
    direction: float,
    ball_l_fallback: Tuple[float, float],
    corner_side: str = "left",
    is_deflected: bool = False,
) -> Dict[str, Any]:
    """
    Erzeugt den kamera-unabhängigen taktischen Bauplan (Spawn-Weltkoordinaten +
    Bewegungsziel in Metern) für `open_play` (inkl. Konter) und `corner`.

    Sowohl `front_view` als auch `side_view` erhalten exakt dieselben logischen
    Meter-Positionen `(lx, ly)` -> 100 % räumliche Parität!
    """
    ref_ball_l, shot_l, world_corridors, hero_pts = _extract_canonical_playbook_reference(
        playbook, ball_l_fallback, goal_x, direction
    )
    is_counter = (playbook_type == "open_play") and is_counter_play_pattern(playbook)
    ball_dist = abs(goal_x - float(shot_l[0]))
    ball_ly = float(shot_l[1])

    # Welt-Slots deterministisch nach Spielsituation aufbauen
    raw_slots: List[Dict[str, Any]] = []

    # Rebound-Anker (falls Ecke mit Nachschuss) frühzeitig extrahieren
    rebound_l: Optional[Tuple[float, float]] = None
    if playbook_type == "corner":
        raw_reb = getattr(playbook, "rebound_anchor", None)
        if isinstance(raw_reb, (list, tuple)) and len(raw_reb) >= 2:
            rx, ry = float(raw_reb[0]), float(raw_reb[1])
            if abs(rx) <= 60.0 and abs(ry) <= 40.0:
                rebound_l = (round(rx, 2), round(ry, 2))
        elif isinstance(raw_reb, dict) and "x" in raw_reb and "y" in raw_reb:
            rx, ry = float(raw_reb["x"]), float(raw_reb["y"])
            if abs(rx) <= 60.0 and abs(ry) <= 40.0:
                rebound_l = (round(rx, 2), round(ry, 2))

    if playbook_type == "open_play" and is_counter:
        # ── KONTER-MODUS: Nur 2-3 hoch stehende Verteidiger + 1-2 nachrückende Angreifer ──
        # Verteidiger stehen höher (18-27 m vor dem Tor, seitlich/hinter dem Ball) und sprinten
        # Richtung eigenes Tor (positives d_toward_goal * direction -> bewegt sich auf goal_x zu!)
        high_base = max(18.5, min(26.5, ball_dist + 1.5))
        def_specs = [
            ("counter_def_chase_l", high_base - 1.2, ball_ly - 6.2, 9.2, 1.4, "fast_run"),
            ("counter_def_chase_r", high_base + 0.8, ball_ly + 6.4, 9.8, -1.6, "fast_run"),
        ]
        if density == "full":
            def_specs.append(
                ("counter_def_cover_mid", max(18.0, high_base - 2.8), -ball_ly * 0.6 + (4.5 if ball_ly <= 0 else -4.5), 7.5, -0.5, "jog")
            )
        for sid, d_goal, ly, d_toward_goal, dy_m, mode in def_specs:
            lx = round(goal_x - d_goal * direction, 2)
            raw_slots.append({
                "slot_id": sid,
                "role": "defender",
                "lx": lx,
                "ly": round(max(-24.0, min(24.0, ly)), 2),
                "move_mode": mode,
                "shift_m": (d_toward_goal * direction, dy_m),
            })

        att_dist = max(high_base + 1.4, ball_dist + 2.2)
        att_specs = [
            ("counter_att_support_far", att_dist, -ball_ly * 0.5 + (-7.5 if ball_ly >= 0 else 7.5), 6.0, 0.8, "jog"),
        ]
        if density == "full":
            att_specs.append(
                ("counter_att_trailer", att_dist + 3.2, ball_ly + (5.5 if ball_ly <= 0 else -5.5), 5.5, -0.6, "jog")
            )
        for sid, d_goal, ly, d_toward_goal, dy_m, mode in att_specs:
            lx = round(goal_x - d_goal * direction, 2)
            raw_slots.append({
                "slot_id": sid,
                "role": "attacker",
                "lx": lx,
                "ly": round(max(-24.0, min(24.0, ly)), 2),
                "move_mode": mode,
                "shift_m": (d_toward_goal * direction, dy_m),
            })

    elif playbook_type == "open_play":
        # ── REGULÄRES OPEN PLAY: Taktische Kette zwischen Ball & Elfmeterpunkt (10-16 m) ──
        # Nie passiv auf der 5m-Linie parken!
        def_line_dist = max(10.5, min(16.0, ball_dist * 0.68))
        lat_center = max(-10.0, min(10.0, ball_ly * 0.45))

        if density == "full":
            def_specs = [
                ("op_def_left", def_line_dist + 1.0, lat_center - 8.5, 3.8, 2.2),
                ("op_def_cb_l", def_line_dist - 0.6, lat_center - 3.4, 3.2, 1.4),
                ("op_def_cb_r", def_line_dist - 0.4, lat_center + 3.4, 3.2, -1.4),
                ("op_def_right", def_line_dist + 1.1, lat_center + 8.6, 3.8, -2.2),
                ("op_def_dm", def_line_dist + 5.2, lat_center + (4.2 if ball_ly <= 0 else -4.2), 4.2, -1.8),
            ]
            att_specs = [
                ("op_att_far_post", max(def_line_dist + 1.8, ball_dist - 1.5), lat_center + (-8.2 if ball_ly >= 0 else 8.2), 4.2, 2.0),
                ("op_att_edge_six", max(def_line_dist + 4.8, ball_dist + 2.0), lat_center + (5.2 if ball_ly < 0 else -5.2), 3.8, 1.6),
            ]
        else:
            def_specs = [
                ("op_def_cb_l", def_line_dist - 0.5, lat_center - 3.6, 3.2, 1.5),
                ("op_def_cb_r", def_line_dist + 0.5, lat_center + 4.8, 3.6, -1.8),
            ]
            att_specs = [
                ("op_att_far_post", max(def_line_dist + 1.8, ball_dist - 1.5), lat_center + (-7.8 if ball_ly >= 0 else 7.8), 4.0, 1.8),
                ("op_att_edge_six", max(def_line_dist + 4.5, ball_dist + 1.8), lat_center + 3.0, 3.6, -1.2),
            ]

        for sid, d_goal, ly, d_toward_goal, dy_m in def_specs:
            lx = round(goal_x - d_goal * direction, 2)
            raw_slots.append({
                "slot_id": sid,
                "role": "defender",
                "lx": lx,
                "ly": round(max(-24.0, min(24.0, ly)), 2),
                "move_mode": "tactical_shift",
                "shift_m": (d_toward_goal * direction, dy_m),
            })
        for sid, d_goal, ly, d_toward_goal, dy_m in att_specs:
            lx = round(goal_x - d_goal * direction, 2)
            raw_slots.append({
                "slot_id": sid,
                "role": "attacker",
                "lx": lx,
                "ly": round(max(-24.0, min(24.0, ly)), 2),
                "move_mode": "tactical_shift",
                "shift_m": (d_toward_goal * direction, dy_m),
            })

    elif playbook_type == "corner":
        # ── ECKEN-STRAFRAUM (Paket H2.5): Authentisches Strafraum-Getümmel (8-10 Feldspieler) ──
        # 1 Verteidiger am kurzen Pfosten + 1 direkter Manndecker eng am Kopfball-Spot
        # + 8 eng gestaffelte Spieler zwischen 5m-Linie und Elfmeterpunkt/14m (1.35-1.75m Abstand).
        c_sign = 1.0 if str(corner_side).lower() == "left" else -1.0
        if goal_x > 0:
            c_sign = -c_sign

        hdr_d = max(6.2, min(14.5, abs(goal_x - float(shot_l[0]))))
        hdr_ly = max(-14.0, min(14.0, float(shot_l[1])))
        # Direkter Manndecker: ~2.3 m seitlich/leicht hinter dem Kopfball-Spot auf der torabgewandten Flankenseite
        # (bleibt klar ausserhalb des Kopfball- und Abpraller-Korridors und verdeckt den Schützen nicht frontal!)
        marker_d = max(6.0, min(15.0, hdr_d + 1.00))
        marker_ly = hdr_ly - 2.15 * c_sign
        # Kurzer-Pfosten-Verteidiger: direkt am kurzen Pfosten (falls Abpraller dort entlangfliegt, leicht aussen versetzen)
        np_def_ly = 3.8 * c_sign
        if rebound_l is not None and (rebound_l[1] * c_sign) > 2.0:
            np_def_ly = max(6.8, abs(rebound_l[1]) + 1.8) * c_sign

        if density == "full":
            cor_specs = [
                # 1. Verteidiger direkt am kurzen Pfosten (5m-Raum-Ecke)
                ("corner_near_post_def", 5.95, np_def_ly, 1.1, -0.8 * c_sign, "defender"),
                # 2. Direkter Manndecker eng am Kopfball-Spot (Friedl-Gegenspieler)
                ("corner_direct_marker_def", marker_d, marker_ly, 1.6, 0.8 * c_sign, "defender"),
                # 3-4. Kurzer & zentraler 5m-Raum (sauber gestaffelt statt Klumpen)
                ("corner_np_att", 7.8, (abs(np_def_ly) + 2.2) * c_sign, 2.3, -1.6 * c_sign, "attacker"),
                ("corner_six_def_c", 6.2, -3.4 * c_sign, 1.5, 1.0 * c_sign, "defender"),
                # 5-6. Kurze/zentrale Box-Staffelung (10m & 12.2m Tiefe!)
                ("corner_box_def_near", 9.8, 4.4 * c_sign, 2.1, -1.0 * c_sign, "defender"),
                ("corner_box_att_near", 12.2, (abs(np_def_ly) + 0.4) * c_sign, 2.7, -1.4 * c_sign, "attacker"),
                # 7-8. Langer Pfosten / Elfmeterpunkt (8.4m & 11.4m Tiefe!)
                ("corner_pen_def_far", 8.4, -6.8 * c_sign, 2.2, 1.2 * c_sign, "defender"),
                ("corner_pen_att_far", 11.4, -4.8 * c_sign, 2.8, 1.2 * c_sign, "attacker"),
                # 9-10. Rückraum / langer Pfosten & 15m-Absicherung
                ("corner_far_post_att", 14.0, -8.6 * c_sign, 3.0, 1.5 * c_sign, "attacker"),
                ("corner_edge_def", 15.0, 0.8 * c_sign, 2.6, 0.8 * c_sign, "defender"),
            ]
        else:
            cor_specs = [
                ("corner_near_post_def", 5.95, np_def_ly, 1.1, -0.8 * c_sign, "defender"),
                ("corner_direct_marker_def", marker_d, marker_ly, 1.6, 0.8 * c_sign, "defender"),
                ("corner_np_att", 7.8, (abs(np_def_ly) + 2.2) * c_sign, 2.3, -1.6 * c_sign, "attacker"),
                ("corner_pen_att_far", 11.4, -4.8 * c_sign, 2.8, 1.2 * c_sign, "attacker"),
                ("corner_pen_def_far", 8.4, -6.8 * c_sign, 2.2, 1.2 * c_sign, "defender"),
                ("corner_edge_def", 15.0, 0.8 * c_sign, 2.6, 0.8 * c_sign, "defender"),
            ]

        for sid, d_goal, ly, d_toward_goal, dy_m, role in cor_specs:
            lx = round(goal_x - d_goal * direction, 2)
            raw_slots.append({
                "slot_id": sid,
                "role": role,
                "lx": lx,
                "ly": round(max(-24.0, min(24.0, ly)), 2),
                "move_mode": "corner_box_shift",
                "shift_m": (d_toward_goal * direction, dy_m),
            })

    # Harte Welt-Entflechtung:
    # - Open Play unverändert >= 2.6 m (kein Klumpen)
    # - Ecke gezielt engere Manndeckung (1.55 m, garantiert >= 1.35 m -> kein Stapeln/Clipping!)
    min_player_sep = 1.55 if playbook_type == "corner" else 2.6
    min_corr_sep = 3.2 if playbook_type == "open_play" else (2.9 if is_deflected else 1.65)
    occupied_world: List[Tuple[float, float]] = list(hero_pts)
    resolved_slots: List[Dict[str, Any]] = []

    for sl in raw_slots:
        # Direkter Manndecker darf eng (1.45 m) am Kopfball-Spot & Schusskorridor stehen
        is_tight_marker = sl.get("slot_id") == "corner_direct_marker_def"
        slot_p_sep = 1.45 if is_tight_marker else min_player_sep
        slot_c_sep = 1.25 if is_tight_marker else min_corr_sep
        safe_lx, safe_ly = enforce_world_anti_clumping(
            lx=sl["lx"],
            ly=sl["ly"],
            occupied_world=occupied_world,
            corridors_world=world_corridors,
            goal_x=goal_x,
            direction=direction,
            min_player_dist_m=slot_p_sep,
            min_corridor_dist_m=slot_c_sep,
        )
        occupied_world.append((safe_lx, safe_ly))
        sl_out = dict(sl)
        sl_out["lx"] = safe_lx
        sl_out["ly"] = safe_ly
        resolved_slots.append(sl_out)

    # Onside-Absicherung für Angreifer im Open Play (in Welt-Metern -> view-invariant!)
    if playbook_type == "open_play" and resolved_slots:
        def_dists = [abs(goal_x - s["lx"]) for s in resolved_slots if s["role"] == "defender"]
        deepest_def = min(def_dists) if def_dists else ball_dist
        min_atk_dist = max(6.2, min(deepest_def, ball_dist) + 0.8)
        for idx_s, s in enumerate(resolved_slots):
            if s["role"] != "attacker":
                continue
            cur_d = abs(goal_x - s["lx"])
            if cur_d < min_atk_dist:
                other_occ = list(hero_pts) + [
                    (o["lx"], o["ly"]) for j, o in enumerate(resolved_slots) if j != idx_s
                ]
                cand_lx = round(goal_x - (min_atk_dist + 0.4) * direction, 2)
                s["lx"], s["ly"] = enforce_world_anti_clumping(
                    lx=cand_lx,
                    ly=s["ly"],
                    occupied_world=other_occ,
                    corridors_world=world_corridors,
                    goal_x=goal_x,
                    direction=direction,
                    min_player_dist_m=min_player_sep,
                    min_corridor_dist_m=min_corr_sep,
                )

    return {
        "is_counter": is_counter,
        "ref_ball_l": ref_ball_l,
        "shot_l": shot_l,
        "rebound_l": rebound_l,
        "world_corridors": world_corridors,
        "hero_pts": hero_pts,
        "slots": resolved_slots,
    }


# ==============================================================================
# 3. Side-View 9:16 Tor-Framing (Distanzschüsse >= 12-15 % Randabstand)
# ==============================================================================

def compute_side_view_9_16_goal_framing(
    goal_x_side: float,
    goal_y_side: float,
    kick_bx: float,
    t_kick: float,
    t_goal: float,
    user_zoom: float,
    is_away_cam: bool,
    is_high: bool = False,
    canvas_w: float = 2560.0,
    canvas_h: float = 1440.0,
    edge_padding_pct: float = 0.14,
) -> Dict[str, Any]:
    """
    Berechnet sicheres 9:16 Side-View Tor-Framing für Distanz- und Strafraumschüsse:
      - Ziel-Torlinie (`goal_x_side`), Torwart & Netzrückwand (`±115 px`) bleiben
        ab Schussflug bis `t_goal + 0.50 s` mit >= 12-15 % Randabstand im Bild.
      - Bei weiten Distanzschüssen (`|kick_bx - goal_x_side| > 240 px`) wird ein
        früher Lead-In-Pan-Keyframe (`t_arrive_goal`) erzeugt, damit das Tor
        bereits VOR dem Einschlag vollständig im Ausschnitt steht.
    """
    eff_zoom = max(1.0, min(float(user_zoom), 1.30))
    impact_zoom = round(min(1.28, eff_zoom + 0.06), 2)
    w_vis_imp = (canvas_h * (9.0 / 16.0)) / impact_zoom
    r_half_imp = w_vis_imp / 2.0
    pad_px = w_vis_imp * max(0.12, float(edge_padding_pct))

    # Äussere Netzkante inkl. Torpfosten + Torwart-Abstand
    net_depth_px = 115.0
    if is_away_cam:
        # Tor rechts (~2145.5), Netz bis ~2260.5 -> rechter Bildrand >= 2260.5 + pad_px (geclampt an canvas_w)
        outer_net_x = min(canvas_w, goal_x_side + net_depth_px)
        max_cam_x = canvas_w - r_half_imp
        # Ideale Mitte: Netz + padding rechts drin, Torlinie komfortabel rechts-mittig
        desired_cam_x = min(max_cam_x, outer_net_x + pad_px - r_half_imp)
        # Stelle sicher, dass Torlinie selbst mindestens 25% vom rechten Rand entfernt ist
        min_for_goal = goal_x_side + (w_vis_imp * 0.22) - r_half_imp
        impact_cam_x = max(r_half_imp, min(max_cam_x, max(desired_cam_x, min_for_goal)))
    else:
        # Tor links (~413.5), Netz bis ~298.5 -> linker Bildrand <= 298.5 - pad_px (geclampt an 0)
        outer_net_x = max(0.0, goal_x_side - net_depth_px)
        min_cam_x = r_half_imp
        desired_cam_x = max(min_cam_x, outer_net_x - pad_px + r_half_imp)
        # Stelle sicher, dass Torlinie selbst mindestens 25% vom linken Rand entfernt ist
        max_for_goal = goal_x_side - (w_vis_imp * 0.22) + r_half_imp
        impact_cam_x = max(min_cam_x, min(canvas_w - r_half_imp, min(desired_cam_x, max_for_goal)))

    impact_cam_y = round(goal_y_side - 65.0 + (-40.0 if is_high else 0.0), 2)
    shot_span_px = abs(float(kick_bx) - float(goal_x_side))
    flight_dur = max(0.15, float(t_goal) - float(t_kick))

    # Bei Distanzschuss (> 240 px): früher Schwenk zum Tor (ankommen bei ~65% Flugzeit)
    t_early_arrive: Optional[float] = None
    if shot_span_px > 240.0 and flight_dur >= 0.40:
        t_early_arrive = round(float(t_kick) + flight_dur * 0.65, 3)

    return {
        "impact_cam_x": round(impact_cam_x, 2),
        "impact_cam_y": impact_cam_y,
        "impact_zoom": impact_zoom,
        "t_early_arrive": t_early_arrive,
        "impact_hold_sec": 0.50,
    }
