#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import Any, Dict, List, Tuple

def escape_ffmpeg_text(text: str) -> str:
    """
    Prepares text/paths safely for FFmpeg filters using the QUOTED method.
    This is more robust than backslash-escaping every special character.
    """
    t = str(text).replace("\\", "/")
    # Escape single quotes for FFmpeg's quoted string syntax '...'.
    # A single quote is escaped by ending the string, adding an escaped quote,
    # and starting a new string. e.g., 'it's' becomes 'it'\\''s'.
    t = t.replace("'", "'\\''")
    return f"'{t}'"

def safe_expr(expr: str) -> str:
    """
    Bereitet mathematische FFmpeg-Expressions sicher vor.
    Eliminates commas where possible to avoid the FFmpeg 7 parser overflow bug
    with huge quoted strings.
    """
    val = str(expr).strip().replace(" ", "")
    
    # Ersetze FFmpeg between(t, A, B) durch kommafreie Heaviside-Step Logik
    def repl_between(m):
        var = m.group(1)
        start = m.group(2)
        end = m.group(3)
        # Fix for FFmpeg 3221225477 Segfault on "t--1"
        s_expr = f"{var}+{abs(float(start))}" if float(start) < 0 else f"{var}-{start}"
        e_expr = f"{var}+{abs(float(end))}" if float(end) < 0 else f"{var}-{end}"
        return f"(sgn(sgn({s_expr})+1)*(1-sgn(sgn({e_expr})+1)))"
        
    val = re.sub(r"between\(([^,]+),([^,]+),([^)]+)\)", repl_between, val)
    
    if "," in val:
        return f"'{val}'"
    return val

def piecewise(keys: List[Dict[str, Any]], field: str, time_var: str = "t") -> str:
    """
    Generiert eine hochoptimierte, komma-freie und ausbalancierte mathematische FFmpeg-Expression
    aus einer Liste von Keyframes. Dies ist der Kern der Animations-Engine.
    """
    def fmt(val: float) -> str:
        # Formatiert eine Zahl für FFmpeg: rundet auf 4 Nachkommastellen, entfernt unnötige Nullen.
        s = str(round(val, 4))
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s if (s and s != "-0") else "0"

    if not keys:
        return "0"

    # 1. Keyframes bereinigen und sortieren
    clean: List[Tuple[float, float, str]] = sorted(
        [(float(k["t"]), float(k[field]), str(k.get("ease", "linear"))) for k in keys],
        key=lambda x: x[0]
    )

    # 2. OPTIMIERUNG: Statische Werte erkennen
    first_val = clean[0][1]
    if all(abs(v - first_val) < 1e-4 for _, v, _ in clean):
        return fmt(first_val)

    # 3. OPTIMIERUNG: Redundante Keyframes entfernen
    simplified = [clean[0]]
    for i in range(1, len(clean) - 1):
        prev_t, prev_v, prev_ease = simplified[-1]
        curr_t, curr_v, curr_ease = clean[i]
        next_t, next_v, next_ease = clean[i + 1]

        is_linear_segment = prev_ease == "linear" and curr_ease == "linear"
        if not is_linear_segment:
            simplified.append(clean[i])
            continue

        dt1 = curr_t - prev_t
        dt2 = next_t - curr_t
        if dt1 > 1e-6 and dt2 > 1e-6:
            slope1 = (curr_v - prev_v) / dt1
            slope2 = (next_v - curr_v) / dt2
            if abs(slope1 - slope2) > 0.01:
                simplified.append(clean[i])
        else:
             simplified.append(clean[i])

    simplified.append(clean[-1])
    clean = simplified

    if len(clean) == 1:
        return fmt(clean[0][1])

    # 4. Mathematische Segmente für jedes Zeitintervall bauen
    parts = []
    first_t, first_v, _ = clean[0]
    parts.append(f"({fmt(first_v)}*between({time_var},-1,{fmt(first_t)}))")

    for i in range(len(clean) - 1):
        t0, v0, ease0 = clean[i]
        t1, v1, _ = clean[i + 1]

        dt = t1 - t0
        dv = v1 - v0

        if dt < 1e-6:
            continue

        if dt < 1e-3 or fmt(dt) in ("0", "-0"):
            seg_expr = fmt(v1)
        else:
            progress = f"(({time_var}-{fmt(t0)})/{fmt(dt)})"

            if ease0 == "ease_in_out":
                factor = f"(0.5-0.5*cos(PI*{progress}))"
            elif ease0 == "ease_in":
                factor = f"(1-cos(PI/2*{progress}))"
            elif ease0 == "ease_out":
                factor = f"sin(PI/2*{progress})"
            else:
                factor = progress

            if abs(dv) < 1e-4:
                seg_expr = fmt(v0)
            elif abs(v0) < 1e-4:
                seg_expr = f"({fmt(dv)}*{factor})"
            else:
                seg_expr = f"({fmt(v0)}+{fmt(dv)}*{factor})"

        parts.append(f"({seg_expr}*between({time_var},{fmt(t0)},{fmt(t1)}))")

    last_t, last_v, _ = clean[-1]
    last_t_val = float(last_t)
    last_t_expr = f"{time_var}+{abs(last_t_val)}" if last_t_val < 0 else f"{time_var}-{fmt(last_t_val)}"
    parts.append(f"({fmt(last_v)}*sgn(sgn({last_t_expr})+1))")

    # 5. OPTIMIERUNG: Balancierte Addition
    def balanced_join(lst: List[str]) -> str:
        if not lst: return "0"
        curr = lst
        while len(curr) > 1:
            nxt = []
            for i in range(0, len(curr), 2):
                if i + 1 < len(curr):
                    nxt.append(f"({curr[i]}+{curr[i+1]})")
                else:
                    nxt.append(curr[i])
            curr = nxt
        return curr[0]

    return balanced_join(parts)

def build_scale_from_y_expr(
    y_expr: str,
    scale_cfg: Dict[str, Any] | None,
    default_expr: str = "1.0",
) -> str:
    """
    Bedeutet:
      y_far   = hinten / oben / kleiner
      y_near  = vorne / unten / größer

    Also:
      größeres y -> größere scale
    """
    if not scale_cfg:
        return default_expr

    axis = str(scale_cfg.get("axis", "y")).strip().lower()
    if axis != "y":
        raise ValueError(f"Only axis='y' is currently supported, got '{axis}'")

    y_far = float(scale_cfg.get("y_far", 0.0))
    y_near = float(scale_cfg.get("y_near", 1000.0))
    scale_far = float(scale_cfg.get("scale_far", 1.0))
    scale_near = float(scale_cfg.get("scale_near", 1.0))

    if abs(y_near - y_far) < 1e-5:
        return default_expr

    dy = y_near - y_far
    ds = scale_near - scale_far

    # t_prog = (y_expr - y_far) / dy
    # val = scale_far + ds * t_prog
    # WICHTIG: Bei Kamera-Zoom können y-Werte kleiner als y_far werden → negativer Scale → FFmpeg-Crash.
    # max()/min() sind im scale-Filter NICHT verfügbar. Clamp in Python wenn y_expr numerisch ist.
    try:
        y_val = float(y_expr.strip("()"))
        # Python-seitiger Clamp: sicherer konstanter Scale-Wert
        raw_val = scale_far + ds * (y_val - y_far) / dy
        if scale_cfg.get("unclamped_near"):
            clamped = max(min(scale_far, scale_near) * 0.5, min(1.80, raw_val))
        else:
            clamped = max(scale_far, min(scale_near, raw_val))
        return safe_expr(str(round(clamped, 6)))
    except (ValueError, AttributeError):
        # Dynamischer Ausdruck (z.B. Kamera-Interpolation): einfache Formel ohne Clamp
        # Der Crash-Fall (y < y_far) tritt nur bei sehr starkem Zoom auf und wird durch
        # die Kamera-Anim-Grenzen in der Praxis vermieden.
        raw_expr = f"({scale_far}+({ds})*(({y_expr})-({y_far}))/({dy}))"
        return safe_expr(raw_expr)
