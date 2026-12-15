import json
from typing import Any, Tuple, List
from pathlib import Path
from pipeline.physics.player_physics import get_player_scale

# _BASE_DIR = engine/ (parent = Projekt-Root)
_BASE_DIR = Path(__file__).resolve().parent.parent.parent


def get_formation_positions(formation: str, side: str) -> list[tuple[float, float]]:
    """Dynamisch berechnet logische 2D-Positionen fuer Aufstellungen auf Basis eines Formations-Strings."""
    default_rows = [4, 3, 3]
    try:
        normalized_form = formation.replace(" ", "-").replace(",", "-")
        if "-" in normalized_form:
            rows = [int(x) for x in normalized_form.split("-") if x.strip().isdigit()]
        else:
            rows = [int(char) for char in normalized_form if char.isdigit()]
        if sum(rows) != 10:
            rows = default_rows
    except Exception:
        rows = default_rows

    cfg_path = _BASE_DIR.parent / "config" / "engine" / "formation_settings.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        formation_cfg = json.load(f)
        
    local_cfg = formation_cfg.get("local", {})
    gk_x = float(local_cfg.get("gk_x", 50.0))
    x_defense = float(local_cfg.get("row_x_defense", local_cfg.get("row_x_start", 40.0)))
    x_attack = float(local_cfg.get("row_x_attack", local_cfg.get("row_x_end", 8.0)))
    striker_advance = float(local_cfg.get("striker_advance_x", 4.5))

    tactical_widths = formation_cfg.get("tactical_widths", {})
    def_widths = tactical_widths.get("defense", {})
    mid_widths = tactical_widths.get("midfield", {})
    att_widths = tactical_widths.get("attack", {})

    positions = [(gk_x, 0.0)]
    num_rows = len(rows)

    for r_idx, count in enumerate(rows):
        if num_rows > 1:
            t = r_idx / (num_rows - 1)
            row_x = x_defense + t * (x_attack - x_defense)
        else:
            row_x = x_defense

        is_defense = (r_idx == 0)
        is_attack = (r_idx == num_rows - 1)
        str_count = str(count)

        if is_defense:
            # Abwehr: Außenverteidiger breit & leicht vorgezogen (realistischer Bogen statt Kicker-Stange)
            if str_count in def_widths:
                y_coords = def_widths[str_count]
            else:
                step = 52.0 / max(1, count - 1)
                y_coords = [-26.0 + i * step for i in range(count)]
            for idx_in_row, y in enumerate(y_coords):
                x_adj = 0.0
                if count == 4 and idx_in_row in (0, 3):
                    x_adj = -1.8   # Außenverteidiger ~1.8m weiter vorne Richtung Mittelfeld
                elif count == 3 and idx_in_row in (0, 2):
                    x_adj = -1.5   # Äußere IVs leicht vorgezogen gegenüber ZIV
                elif count >= 5:
                    if idx_in_row in (0, count - 1):
                        x_adj = -2.4
                    elif idx_in_row in (1, count - 2):
                        x_adj = -0.8
                positions.append((round(max(0.0, row_x + x_adj), 2), round(y, 2)))

        elif is_attack:
            # Sturm: Äußere Flügelstürmer breit, zentraler Stürmer einen Tacken vorgezogen
            if str_count in att_widths:
                y_coords = att_widths[str_count]
            elif count == 3:
                y_coords = [-18.0, 0.0, 18.0]
            elif count == 2:
                y_coords = [-9.0, 9.0]
            elif count == 1:
                y_coords = [0.0]
            else:
                step = 36.0 / max(1, count - 1)
                y_coords = [-18.0 + i * step for i in range(count)]

            for y in y_coords:
                x = (row_x - striker_advance) if abs(y) < 1.0 else row_x
                positions.append((round(max(0.0, x), 2), round(y, 2)))

        else:
            # Mittelfeld-Reihen: Kompakt im Zentrum & taktisch gestaffelt (6er tiefer, 8er/Flügel höher)
            if str_count in mid_widths:
                y_coords = mid_widths[str_count]
            else:
                step = 32.0 / max(1, count - 1)
                y_coords = [-16.0 + i * step for i in range(count)]
            for idx_in_row, y in enumerate(y_coords):
                x_adj = 0.0
                if count == 3:
                    x_adj = 1.6 if abs(y) < 1.0 else -0.7   # 6er abgesichert, 8er leicht vorgezogen
                elif count == 4:
                    x_adj = -1.8 if idx_in_row in (0, 3) else 0.7   # Flügel höher, Doppelsechs tiefer
                elif count >= 5:
                    if idx_in_row in (0, count - 1):
                        x_adj = -2.0
                    elif abs(y) < 1.0:
                        x_adj = 1.6
                    else:
                        x_adj = -0.5
                positions.append((round(max(0.0, row_x + x_adj), 2), round(y, 2)))

    return positions

import json as _json
from pipeline.playbook_helpers import init_base_timeline
from pipeline.resolvers.referee_resolver import resolve_referees

# ── Lineup-Config (SSOT: config/playbooks/lineup_timing.json) ─────────────
_LINEUP_CFG_PATH = _BASE_DIR.parent / "config" / "playbooks" / "lineup_timing.json"
try:
    _LINEUP_CFG = _json.loads(_LINEUP_CFG_PATH.read_text(encoding="utf-8-sig"))
except Exception:
    _LINEUP_CFG = {}

def _is_lineup_front_view(playbook: Any, view_id: str) -> bool:
    """Front-View-Erkennung: Legacy 'home_goal_view'/'away_goal_view' UND neues 'front_view' (+ ':home'/':away')."""
    raw_view = str(getattr(playbook, "view", "") or "").lower()
    return (
        "goal_view" in raw_view
        or "front" in raw_view
        or "front" in str(view_id or "").lower()
    )


def _resolve_lineup_focus_team(playbook: Any) -> str:
    """Fokus-Team der Front-View: Legacy-View-Name hat Vorrang, sonst goal_side / is_away_goal."""
    raw_view = str(getattr(playbook, "view", "") or "").lower()
    if raw_view == "away_goal_view" or raw_view.endswith(":away"):
        return "away"
    if raw_view == "home_goal_view" or raw_view.endswith(":home"):
        return "home"
    if getattr(playbook, "goal_side", "home") == "away" or getattr(playbook, "is_away_goal", False):
        return "away"
    return "home"


def build_lineup_timeline(
    playbook: Any,
    pitch: Any,
    view_id: str,
    bg_ctx: dict,
    view_durations: dict | None = None,
) -> dict:
    _lt = _LINEUP_CFG.get("timing", {})
    is_front = _is_lineup_front_view(playbook, view_id)
    vd = view_durations if view_durations is not None else getattr(playbook, "view_durations", None)
    audio_dur = None
    if isinstance(vd, dict):
        raw_d = vd.get("view1_sec" if is_front else "view2_sec") or vd.get("front_sec" if is_front else "side_sec")
        if raw_d is not None and float(raw_d) > 0.5:
            audio_dur = round(float(raw_d), 3)

    if audio_dur is not None:
        total_duration = audio_dur
    elif is_front:
        total_duration = _lt.get("total_duration_front_sec", 30.0)
    else:
        total_duration = _lt.get("total_duration_side_sec", 12.0)
    timeline = init_base_timeline(playbook, total_duration, view_id)
    if "props" not in timeline:
        timeline["props"] = []
    if "render" in timeline:
        timeline["render"]["aspect_ratio"] = getattr(playbook, "aspect_ratio", "16:9")
        if audio_dur is not None:
            timeline["render"]["audio_driven_duration_sec"] = audio_dur
    
    if is_front:
        return build_lineup_front_view(playbook, timeline, pitch, view_id, bg_ctx)
    else:
        return build_lineup_side_view(playbook, timeline, pitch, view_id, bg_ctx)

def get_or_create_name_badge(
    player_name: str,
    badges_dir: Path,
    number: int | None = None,
    club_color: tuple[int, int, int] | None = None,
    club_id: str = ""
) -> Path:
    """Erzeugt ein modernes Broadcast-TV-Namens-Badge mit Trikotnummer und Vereins-Akzent."""
    from PIL import Image, ImageDraw, ImageFont
    clean_name = player_name.upper().replace("_", " ").strip()
    safe_name = "".join(c for c in clean_name.lower().replace(" ", "_") if c.isalnum() or c == "_")
    num_tag = f"_{number}" if number is not None else ""
    club_tag = f"{club_id}_" if club_id else ""
    h_target = 54
    badge_path = badges_dir / f"{club_tag}{safe_name}{num_tag}_v2.png"
    if badge_path.exists():
        try:
            with Image.open(badge_path) as _ex:
                if _ex.size[1] == h_target:
                    return badge_path
        except Exception:
            pass

    badges_dir.mkdir(parents=True, exist_ok=True)
    if club_color is None:
        club_color = (27, 127, 73)

    from config.path_resolver import load_ui_font

    scale = 2
    font_main = load_ui_font(int(28 * scale))
    font_num = load_ui_font(int(22 * scale))

    bbox = font_main.getbbox(clean_name)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    num_str = f"{number:02d}" if number is not None else ""
    num_w = 0
    if num_str:
        num_bbox = font_num.getbbox(num_str)
        num_w = num_bbox[2] - num_bbox[0] + int(18 * scale)

    h_target = 54
    h_scaled = h_target * scale
    accent_w = int(8 * scale)
    pad_left = accent_w + int(12 * scale)
    pad_right = int(22 * scale)
    gap = int(12 * scale) if num_str else 0

    content_w = pad_left + num_w + gap + tw + pad_right
    w_target = max(190, int(content_w / scale))
    w_scaled = w_target * scale

    img = Image.new("RGBA", (w_scaled, h_scaled), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. Opaque Dark Slate Broadcast Capsule (kein Durchschimmern weißer Trikots!)
    radius = int(10 * scale)
    draw.rounded_rectangle(
        [0, 0, w_scaled - 1, h_scaled - 1],
        radius=radius,
        fill=(11, 15, 25, 245),
        outline=(52, 62, 82, 248),
        width=int(1.5 * scale)
    )

    # 2. Club Color Accent Strip (links, sauber rechts wieder auf Dark Slate begrenzt)
    draw.rounded_rectangle(
        [0, 0, accent_w * 2, h_scaled - 1],
        radius=radius,
        fill=(club_color[0], club_color[1], club_color[2], 255)
    )
    draw.rectangle(
        [accent_w, int(2 * scale), w_scaled - int(3 * scale), h_scaled - int(3 * scale)],
        fill=(11, 15, 25, 245)
    )

    # 3. Trikotnummern-Chip: blickdichte vorgeblendete Kontrastfläche (alpha=248 statt 26!)
    cursor_x = pad_left
    if num_str:
        chip_h = int(32 * scale)
        chip_y = (h_scaled - chip_h) // 2
        chip_w = num_w
        draw.rounded_rectangle(
            [cursor_x, chip_y, cursor_x + chip_w, chip_y + chip_h],
            radius=int(5 * scale),
            fill=(36, 44, 62, 248),
            outline=(68, 80, 104, 248),
            width=max(1, int(1 * scale)),
        )
        nb = font_num.getbbox(num_str)
        ntw = nb[2] - nb[0]
        nth = nb[3] - nb[1]
        nx = cursor_x + (chip_w - ntw) / 2 - nb[0]
        ny = chip_y + (chip_h - nth) / 2 - nb[1]
        draw.text((nx, ny), num_str, font=font_num, fill=(245, 248, 252, 255))
        cursor_x += chip_w + gap

    # 4. Spielernamen Text (via alpha_composite, damit Textschatten kein Alpha-Loch stanzt)
    text_layer = Image.new("RGBA", (w_scaled, h_scaled), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(text_layer)
    ty = (h_scaled - th) / 2 - bbox[1]
    tdraw.text((cursor_x + scale, ty + scale), clean_name, font=font_main, fill=(0, 0, 0, 185))
    tdraw.text((cursor_x, ty), clean_name, font=font_main, fill=(255, 255, 255, 255))
    img = Image.alpha_composite(img, text_layer)

    final_img = img.resize((w_target, h_target), Image.Resampling.LANCZOS)
    final_img.save(badge_path)
    return badge_path

def build_lineup_front_view(playbook: Any, timeline: dict, pitch: Any, view_id: str, bg_ctx: dict) -> dict:
    """Baut die Front-View mit kontinuierlicher Kamerafahrt (Glide), 9:16 Zoom und verankerten Namens-Badges."""
    total_duration = timeline["render"]["duration_sec"]
    
    focus = _resolve_lineup_focus_team(playbook)
    team_prefix = focus
    team_data = playbook.cast.home_team if team_prefix == "home" else playbook.cast.away_team
    
    pos = get_formation_positions(team_data.formation, team_prefix)
    cast = [team_data.gk] + team_data.players

    front_scale_mul = float(_LINEUP_CFG.get("timing", {}).get("player_scale_front_mul", 1.45))
    global_scale = float(getattr(playbook, "player_scale", 1.0))
    eff_bg_ctx = {**bg_ctx, "player_scale": global_scale * front_scale_mul}
    
    # ── 1. Alle Spieler-Positionen und Tiefen-Skalierungen berechnen ───────────
    player_info = {}
    for i, p_id in enumerate(cast):
        if i >= len(pos):
            break
        log_x, log_y = pos[i]
        # Front-View (home UND away) nutzt dieselbe Homographie: das gezeigte Tor liegt IMMER
        # auf der negativen X-Haelfte (-52.5). Das Fokus-Team verteidigt dieses Tor -> beide Teams
        # werden identisch auf -X abgebildet (Away = Chiralitaets-Reflexion x->-x, y->-y).
        log_x = -abs(log_x)
        log_y = -log_y
            
        off_x, off_y = pitch.logical_to_screen(log_x, log_y)
        off_y += 5.0 if i == 0 else 10.0
        scale_mul = get_player_scale(off_y, eff_bg_ctx)
        # Goal frame in front_view sits at z=1800.0 (net at 1750.0). Base 2000 ensures all
        # players (GK at ~2725, outfielders up to 3300) are strictly in front of the goal.
        z_index = int(2000.0 + off_y)
        
        raw_name = cast[i]
        if raw_name.startswith("default_"):
            raw_name = raw_name.replace("default_", "")
        display_name = raw_name.upper().replace("_", " ")
        
        # Trikotnummer und Vereinsfarbe auflösen (+ optionale Live-Display-Overrides)
        cur_club_id = getattr(playbook, "home_team" if team_prefix == "home" else "away_team", "werder_bremen")
        p_num = None
        c_rgb = (27, 127, 73)
        try:
            club_json_path = _BASE_DIR.parent / "config" / "clubs" / f"{cur_club_id}.json"
            if club_json_path.exists():
                with open(club_json_path, "r", encoding="utf-8") as _cf:
                    c_data = json.load(_cf)
                hex_c = c_data.get("kits", {}).get("gk" if i == 0 else "home", {}).get("shirt", "#1B7F49")
                if hex_c.startswith("#") and len(hex_c) == 7:
                    c_rgb = tuple(int(hex_c[k:k+2], 16) for k in (1, 3, 5))
            p_json_path = _BASE_DIR.parent / "config" / "players" / cur_club_id / f"{p_id}.json"
            if p_json_path.exists():
                with open(p_json_path, "r", encoding="utf-8") as _pf:
                    p_data = json.load(_pf)
                p_num = p_data.get("number")
        except Exception:
            pass
        _disp_ov = getattr(playbook, "player_display_overrides", None)
        if _disp_ov:
            from pipeline.core.live_ingest_helpers import normalize_display_overrides
            _ov_entry = normalize_display_overrides(_disp_ov).get(str(p_id).lower().strip())
            if _ov_entry:
                if _ov_entry.get("name"):
                    display_name = str(_ov_entry["name"]).upper().strip()
                if _ov_entry.get("number") is not None:
                    p_num = int(_ov_entry["number"])
        if p_num is None:
            p_num = 1 if i == 0 else (i + 1)
        
        player_info[i] = {
            "p_id": p_id,
            "off_x": off_x,
            "off_y": off_y,
            "scale_mul": scale_mul,
            "z_index": z_index,
            "display_name": display_name,
            "number": p_num,
            "club_color": c_rgb,
            "club_id": cur_club_id
        }
        
    # ── 2. Formation in Reihen parsen (Sturm ➔ Mittelfeld ➔ Abwehr ➔ TW) ──────
    try:
        normalized_form = team_data.formation.replace(" ", "-").replace(",", "-")
        if "-" in normalized_form:
            rows = [int(x) for x in normalized_form.split("-") if x.strip().isdigit()]
        else:
            rows = [int(char) for char in normalized_form if char.isdigit()]
        if sum(rows) != 10:
            rows = [4, 3, 3]
    except Exception:
        rows = [4, 3, 3]
    
    formation_groups = []
    idx_cursor = 1
    for row_size in rows:
        formation_groups.append(list(range(idx_cursor, idx_cursor + row_size)))
        idx_cursor += row_size
    
    # Sweep-Reihenfolge: Angriff ➔ Mittelfeld ➔ Abwehr ➔ Torwart
    sweep_rows = list(reversed(formation_groups)) + [[0]]
    
    # Natürlicher Schlangenlinien-Sweep (alternierend links-rechts / rechts-links)
    ordered_sweep = []
    for r_idx, group in enumerate(sweep_rows):
        if r_idx % 2 == 0:
            sorted_g = sorted(group, key=lambda p: player_info[p]["off_x"])
        else:
            sorted_g = sorted(group, key=lambda p: player_info[p]["off_x"], reverse=True)
        ordered_sweep.append(sorted_g)

    # ── 3. Timing-Parameter & Zoom-Profil ────────────────────────────────────
    _timing = _LINEUP_CFG.get("timing", {})
    _pi = _timing.get("player_intro", {})
    dwell_time = float(_pi.get("dwell_time_per_player_sec", 0.95))
    glide_time = float(_pi.get("glide_time_between_players_sec", 0.45))
    row_transition = float(_pi.get("row_transition_sec", 0.30))
    
    t_overview_hold = float(_timing.get("title_intro_sec", 1.5))
    
    _cam = _LINEUP_CFG.get("camera", {})
    is_portrait = (playbook.aspect_ratio == "9:16")
    _ar = _cam.get("9_16" if is_portrait else "16_9", {})
    
    target_apparent_scale = float(_ar.get("target_apparent_scale", 1.20))
    min_intro_zoom = float(_ar.get("min_intro_zoom", 1.80))
    max_intro_zoom = float(_ar.get("max_intro_zoom", 2.55))
    compensate_depth = bool(_ar.get("compensate_depth", True)) if is_portrait else False

    canvas_w = float((bg_ctx.get("canvas") or {}).get("w", 2560.0))
    canvas_h = float((bg_ctx.get("canvas") or {}).get("h", 1440.0))
    
    # ── 4. Kontinuierliche Kamera-Trajektorie (knackiges Broadcast-Pacing) ───
    # Phase 0: Kurzer Intro-Titel (Ruhiger Überblick auf Center, Zoom=1.0)
    timeline["camera_track"].append({
        "t": 0.0,
        "target_id": f"{team_prefix}_intro_0",
        "offset_x": 0.0, "offset_y": -70.0,
        "zoom": 1.0, "ease": "linear"
    })
    timeline["camera_track"].append({
        "t": t_overview_hold,
        "target_id": f"{team_prefix}_intro_0",
        "offset_x": 0.0, "offset_y": -70.0,
        "zoom": 1.0, "ease": "linear"
    })
    
    t_curr = t_overview_hold
    player_pass_times = {}
    player_windows = {}
    row_windows = {}
    player_intros = []
    prev_badge_end = 0.0
    
    player_row_map = {}
    row_fade_out_starts = {}
    for r_idx, group in enumerate(ordered_sweep):
        row_start_t = t_curr
        for i_in_row, p_idx in enumerate(group):
            player_row_map[p_idx] = r_idx
            p_scale = player_info[p_idx]["scale_mul"]
            p_off_y_foot = float(player_info[p_idx]["off_y"])
            raw_badge_y = round(p_off_y_foot + (58.0 * p_scale), 1)
            badge_half_h = 27.0 * (p_scale * 1.12)

            # Tiefenkompensierter Zoom & Framing + Sicherheitsabstand >= 10% unter dem Namens-Badge
            if is_portrait and compensate_depth and p_scale > 0.01:
                calc_zoom = target_apparent_scale / p_scale
                p_zoom = round(min(max_intro_zoom, max(min_intro_zoom, calc_zoom)), 2)
                half_view_h = 720.0 / p_zoom
                safe_bottom_margin = 0.22 * half_view_h  # 11% der Viewport-Höhe (2 * half_view_h)

                # Sicherstellen, dass Badge selbst nahe der Canvas-Unterkante (1440px) >= 10% Luft behält
                max_badge_y = round(canvas_h - safe_bottom_margin - badge_half_h, 1)
                eff_badge_y = min(raw_badge_y, max_badge_y)
                badge_bottom = eff_badge_y + badge_half_h

                desired_cam_y = p_off_y_foot + (-341.0 * p_scale)
                min_cam_y_for_badge = badge_bottom + safe_bottom_margin - half_view_h
                final_cam_y = max(desired_cam_y, min_cam_y_for_badge)
                final_cam_y = min(max(final_cam_y, half_view_h), canvas_h - half_view_h)
                p_off_y = round(final_cam_y - p_off_y_foot, 1)
                player_info[p_idx]["badge_y"] = eff_badge_y
                player_info[p_idx]["focus_zoom"] = p_zoom
                player_info[p_idx]["focus_cam_y"] = round(final_cam_y, 1)
            else:
                p_zoom = 1.0
                p_off_y = -70.0
                player_info[p_idx]["badge_y"] = min(raw_badge_y, round(canvas_h - 80.0, 1))
                player_info[p_idx]["focus_zoom"] = 1.0
                player_info[p_idx]["focus_cam_y"] = round(p_off_y_foot + p_off_y, 1)

            if i_in_row == 0:
                if r_idx == 0:
                    t_curr = round(t_curr + glide_time, 2)
                ease_mode = "ease_in_out"
            else:
                t_curr = round(t_curr + glide_time, 2)
                ease_mode = "ease_in_out"

            # Keyframe 1: Ankunft auf dem Spieler (Zentriert!)
            p_arrive_t = t_curr
            player_pass_times[p_idx] = p_arrive_t
            timeline["camera_track"].append({
                "t": p_arrive_t,
                "target_id": f"{team_prefix}_intro_{p_idx}",
                "offset_y": p_off_y,
                "zoom": p_zoom,
                "ease": ease_mode
            })
            
            # Keyframe 2: Verweilen auf dem Spieler
            t_curr = round(t_curr + dwell_time, 2)
            timeline["camera_track"].append({
                "t": t_curr,
                "target_id": f"{team_prefix}_intro_{p_idx}",
                "offset_y": p_off_y,
                "zoom": p_zoom,
                "ease": "linear"
            })

            # Individuelles Badge-Zeitfenster (streng disjunkt -> keine Überlappung auf der Mittelachse!)
            b_start = round(max(prev_badge_end, max(0.0, p_arrive_t - 0.12)), 2)
            b_end = round(t_curr + 0.12, 2)
            player_windows[p_idx] = (b_start, b_end)
            prev_badge_end = b_end
            
            p_name = player_info[p_idx]["display_name"]
            player_intros.append({
                "name": p_name,
                "t_start": p_arrive_t,
                "t_end": t_curr
            })
            
        row_end_t = t_curr
        g_start = round(row_start_t, 2)
        g_end = round(row_end_t + 0.05, 2)
        for p_idx in group:
            row_windows[p_idx] = (g_start, g_end)
            
        # Sprung auf die nächste Reihe -> bereits vorgestellte vordere Reihe blendet während row_transition aus
        if r_idx < len(ordered_sweep) - 1:
            row_fade_out_starts[r_idx] = round(row_end_t, 3)
            t_curr = round(t_curr + row_transition, 2)

    # ── 5. Zoom-Out + knackiger 9:16-End-Pan-Sweep über alle 11 Spieler (~20-22s) ──
    t_zoom_out_start = round(t_curr, 2)
    zoom_transition_sec = float(_timing.get("zoom_transition_sec", 0.9))
    t_zoom_done = round(t_zoom_out_start + zoom_transition_sec, 2)
    hold_sec = float(_timing.get("final_hold_sec", 0.8))

    if is_portrait:
        gk_x_ref = float(player_info[0]["off_x"]) if 0 in player_info else (canvas_w / 2.0)
        all_px = [float(p["off_x"]) for p in player_info.values()]
        min_px = min(all_px) if all_px else 260.0
        max_px = max(all_px) if all_px else 2300.0
        half_w_z1 = 405.0  # 9:16 sichtbare halbe Breite bei zoom=1.0 auf 2560x1440
        left_cam_x = max(half_w_z1, min_px - 140.0 + half_w_z1)
        right_cam_x = min(canvas_w - half_w_z1, max_px + 140.0 - half_w_z1)
        pan_left_off = round(left_cam_x - gk_x_ref, 1)
        pan_right_off = round(right_cam_x - gk_x_ref, 1)

        pan_sweep_sec = float(_timing.get("pan_sweep_duration_sec", 2.8))
        recenter_sec = float(_timing.get("recenter_duration_sec", 0.7))
        t_pan_done = round(t_zoom_done + pan_sweep_sec, 2)
        t_centered = round(t_pan_done + recenter_sec, 2)
        total_duration = round(t_centered + hold_sec, 2)

        # 1. Zügiger Zoom-Out vom TW auf die linke Flanke (Zoom 1.0)
        timeline["camera_track"].append({
            "t": t_zoom_done,
            "target_id": f"{team_prefix}_intro_0",
            "offset_x": pan_left_off, "offset_y": -70.0,
            "zoom": 1.0, "ease": "ease_in_out"
        })
        # 2. Flüssiger Schwenk über die gesamte 11-Spieler-Breite (links -> rechts)
        timeline["camera_track"].append({
            "t": t_pan_done,
            "target_id": f"{team_prefix}_intro_0",
            "offset_x": pan_right_off, "offset_y": -70.0,
            "zoom": 1.0, "ease": "ease_in_out"
        })
        # 3. Kurzes Einmitten auf die Team-Mitte
        timeline["camera_track"].append({
            "t": t_centered,
            "target_id": f"{team_prefix}_intro_0",
            "offset_x": 0.0, "offset_y": -70.0,
            "zoom": 1.0, "ease": "ease_in_out"
        })
        # 4. Kurzes Overview-Hold
        timeline["camera_track"].append({
            "t": total_duration,
            "target_id": f"{team_prefix}_intro_0",
            "offset_x": 0.0, "offset_y": -70.0,
            "zoom": 1.0, "ease": "linear"
        })
    else:
        total_duration = round(t_zoom_done + max(1.2, hold_sec), 2)
        timeline["camera_track"].append({
            "t": t_zoom_done,
            "target_id": f"{team_prefix}_intro_0",
            "offset_x": 0.0, "offset_y": -70.0,
            "zoom": 1.0, "ease": "ease_in_out"
        })
        timeline["camera_track"].append({
            "t": total_duration,
            "target_id": f"{team_prefix}_intro_0",
            "offset_x": 0.0, "offset_y": -70.0,
            "zoom": 1.0, "ease": "linear"
        })

    audio_driven_dur = timeline.get("render", {}).get("audio_driven_duration_sec")
    if audio_driven_dur is not None and float(audio_driven_dur) > 0.5:
        total_duration = round(float(audio_driven_dur), 3)
        if timeline.get("camera_track"):
            timeline["camera_track"][-1]["t"] = total_duration

    timeline["duration_sec"] = total_duration
    timeline["render"]["duration_sec"] = total_duration
    timeline["render"]["title_intro_sec"] = t_overview_hold
    if "events" not in timeline:
        timeline["events"] = {}
    timeline["events"]["end_of_clip"] = total_duration

    # ── 6. Entities & Namens-Badges erzeugen ─────────────────────────────────
    home_club = getattr(playbook, "home_team", "werder_bremen")
    away_club = getattr(playbook, "away_team", "vfb_stuttgart")
    home_kit = getattr(playbook, "home_kit", "home")
    away_kit = getattr(playbook, "away_kit", "away")
    home_gk_kit = getattr(playbook, "home_gk_kit", "gk_home")
    away_gk_kit = getattr(playbook, "away_gk_kit", "gk_home")

    cur_club = home_club if team_prefix == "home" else away_club
    cur_field_kit = home_kit if team_prefix == "home" else away_kit
    cur_gk_kit = home_gk_kit if team_prefix == "home" else away_gk_kit
    
    from pipeline.resolvers.shot_helpers import resolve_placeholders
    choreo = _LINEUP_CFG.get("choreography", {})
    badges_dir = _BASE_DIR.parent / "output" / "ui" / "name_badges"
    badge_layers = []

    for i in range(len(cast)):
        if i not in player_info:
            continue
        p = player_info[i]
        eff_kit = cur_gk_kit if i == 0 else cur_field_kit
        b_start, b_end = player_windows.get(i, (0.0, t_curr))
        total_clip_dur = round(total_duration + 5.0, 2)
        team_actions = resolve_placeholders(choreo.get("player_zoomout", []), {"zoomout_dur": max(0.5, total_clip_dur)})
        if i == 0:
            team_actions = [
                {**a, "action_id": "gk_idle"} if a.get("action_id") == "idle" else a
                for a in team_actions
            ]
        
        # 6a. Sichtbarkeitsfenster für Front-View (E2):
        #     Vordere Reihen blenden nach ihrem Durchgang während row_transition sanft aus (0.25s),
        #     damit dahinterstehende Reihen & Torwart (HEIN) komplett frei im Bild stehen,
        #     und blenden pünktlich ab t_zoom_out_start (0.30s) für den End-Pan alle wieder ein!
        ent_dict = {
            "entity_id": f"{team_prefix}_intro_{i}",
            "entity_type": "player", "player_id": p["p_id"],
            "club_id": cur_club, "kit_id": eff_kit,
            "view": "CAM_front", "spawn_offset": {"x": p["off_x"], "y": p["off_y"]},
            "scale_mul": p["scale_mul"],
            "z_index": p["z_index"],
            "t_offset": 0.0,
            "actions": team_actions,
        }
        p_row_idx = player_row_map.get(i)
        if p_row_idx is not None and p_row_idx in row_fade_out_starts:
            fo_start = float(row_fade_out_starts[p_row_idx])
            fo_dur = round(min(0.25, max(0.15, row_transition)), 3)
            fo_end = round(fo_start + fo_dur, 3)
            if fo_end < t_zoom_out_start - 0.05:
                ent_dict["visibility_windows"] = [
                    {"t_start": 0.0, "t_end": fo_end, "fade_out_sec": fo_dur},
                    {"t_start": round(t_zoom_out_start, 3), "t_end": total_clip_dur, "fade_in_sec": 0.30},
                ]
        timeline["entities"].append(ent_dict)
        
        # 6c. Namens-Badge: Nur während des individuellen Spieler-Fokus-Fensters sichtbar
        #     (keine Überlappung auf der Mittelachse, sicherer Abstand >= 10% vom unteren Rand)
        badge_png = get_or_create_name_badge(
            p["display_name"],
            badges_dir,
            number=p.get("number"),
            club_color=p.get("club_color"),
            club_id=p.get("club_id", cur_club)
        )
        badge_y = float(p.get("badge_y", round(p["off_y"] + (58.0 * p["scale_mul"]), 1)))
        badge_layers.append({
            "name": f"badge_{team_prefix}_{i}",
            "png": badge_png.as_posix(),
            "t_start": b_start,
            "t_end": b_end,
            "start_number": 0,
            "start_frame": 0,
            "placement": {
                "anchor": "center",
                "scale_mul": p["scale_mul"] * 1.12,
                "z_index": 5000.0
            },
            "anim": {
                "pos": [{"t": 0.0, "x": p["off_x"], "y": badge_y}]
            }
        })

    timeline["render"]["badge_layers"] = badge_layers
    timeline["render"]["player_intros"] = player_intros
    timeline["render"]["summary_start_t"] = t_zoom_out_start
    timeline["render"]["focus_team"] = team_prefix
    timeline["render"]["player_scale"] = eff_bg_ctx["player_scale"]

    # Lesbarer Vereinsname für TTS-Fallback (statt .__class__.__name__ -> "str")
    def _resolve_readable_club_name(club_slug: str) -> str:
        c_path = _BASE_DIR.parent / "config" / "clubs" / f"{club_slug}.json"
        if c_path.is_file():
            try:
                c_dat = json.loads(c_path.read_text(encoding="utf-8-sig"))
                if c_dat.get("display_name"):
                    return str(c_dat["display_name"])
            except Exception:
                pass
        return str(club_slug or team_prefix).replace("_", " ").title()

    readable_team_name = _resolve_readable_club_name(cur_club)
    _mc = getattr(playbook, "match_context", None)
    if _mc and hasattr(_mc, "home_team"):
        mc_team = _mc.home_team if team_prefix == "home" else _mc.away_team
        if mc_team:
            readable_team_name = _resolve_readable_club_name(str(mc_team)) if "_" in str(mc_team) else str(mc_team)
    timeline["render"]["tts_team_name"] = readable_team_name

    # ── TTS Commentary (Front-View) ─────────────────────────────────
    # Intro-Clip + je 1 Clip pro Spieler bei t_arrive
    if getattr(playbook, "tts_enabled", False):
        try:
            from pipeline.audio_helpers import generate_tts
            _voice_id = getattr(playbook, "tts_voice_id", "h3nWLtnyp5JkWNEyr02G")
            _audio_dir = _BASE_DIR / "output" / "audio"
            _audio_dir.mkdir(parents=True, exist_ok=True)
            _audio_entries = []
            _team_name = (
                getattr(team_data, "display_name", None)
                or readable_team_name
                or team_prefix.capitalize()
            )

            # ── Intro-Clip bei t=0 ──────────────────────────────
            _intro_text = getattr(playbook, "tts_intro_text", "").strip() or \
                          f"{_team_name} heute klassisch in der {team_data.formation} Formation."
            print(f"[TTS] Lineup Intro: '{_intro_text}'", flush=True)
            _intro_mp3 = generate_tts(
                _intro_text,
                _audio_dir / f"tts_lineup_intro_{playbook.out_name}.mp3",
                voice_id=_voice_id
            )
            if _intro_mp3:
                _audio_entries.append({"src": _intro_mp3.replace("\\", "/"), "t_start": 0.0})

            # ── Player-Clips: je 1 Clip pro Spieler bei t_arrive ────────
            for pi_idx, pi in enumerate(player_intros):
                _player_text = pi["name"]  # Einfach der Spielername, z.B. "RONALDO"
                _p_mp3 = generate_tts(
                    _player_text,
                    _audio_dir / f"tts_lineup_p{pi_idx:02d}_{playbook.out_name}.mp3",
                    voice_id=_voice_id
                )
                if _p_mp3:
                    _audio_entries.append({
                        "src": _p_mp3.replace("\\", "/"),
                        "t_start": pi["t_start"]
                    })

            if _audio_entries:
                timeline["audio"] = _audio_entries
                print(f"[TTS] Lineup Front: {len(_audio_entries)} Clips generiert.", flush=True)
        except Exception as _e:
            import traceback as _tb
            print(f"[TTS] WARN Lineup: {_e}", flush=True)
            _tb.print_exc()

    return timeline


def build_lineup_side_view(playbook: Any, timeline: dict, pitch: Any, view_id: str, bg_ctx: dict) -> dict:
    """Baut die Side-View für beide Teams, Schiris und Ball mit strikter Entkopplung."""
    total_duration = timeline["render"]["duration_sec"]
    
    try:
        cfg_path = _BASE_DIR.parent / "config" / "engine" / "formation_settings.json"
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
            spread_faktor = float(cfg_data.get("formation_spread_y", 1.0))
    except Exception:
        spread_faktor = 1.0
    
    # ── 1. HOME TEAM GENERATION (Strikt isoliert aus Formation) ─────────────
    home_form = getattr(playbook.cast.home_team, "formation", "4-3-3")
    home_pos = get_formation_positions(home_form, "home")

    if "side_right" in playbook.view:
        home_view = "CAM_side_left"
        away_view = "CAM_side_right"
    else:
        home_view = "CAM_side_right"
        away_view = "CAM_side_left"

    side_scale_mul = float(_LINEUP_CFG.get("timing", {}).get("player_scale_side_mul", 1.30))
    global_scale = float(getattr(playbook, "player_scale", 1.0))
    eff_bg_ctx = {**bg_ctx, "player_scale": global_scale * side_scale_mul}

    home_club = getattr(playbook, "home_team", "werder_bremen")
    away_club = getattr(playbook, "away_team", "portugal")
    home_kit = getattr(playbook, "home_kit", "home")
    away_kit = getattr(playbook, "away_kit", "away")
    home_gk_kit = getattr(playbook, "home_gk_kit", "gk_home")
    away_gk_kit = getattr(playbook, "away_gk_kit", "gk_home")

    def _load_club_badge_color(club_id: str, is_gk: bool) -> tuple[int, int, int]:
        default_col = (27, 127, 73) if "werder" in str(club_id).lower() else (227, 6, 19)
        c_path = _BASE_DIR.parent / "config" / "clubs" / f"{club_id}.json"
        if c_path.is_file():
            try:
                c_dat = json.loads(c_path.read_text(encoding="utf-8-sig"))
                hex_c = (
                    c_dat.get("stadium_colors", {}).get("primary")
                    or c_dat.get("kits", {}).get("gk" if is_gk else "home", {}).get("shirt")
                )
                if hex_c and str(hex_c).startswith("#") and len(str(hex_c)) == 7:
                    return tuple(int(hex_c[k:k+2], 16) for k in (1, 3, 5))
            except Exception:
                pass
        return default_col

    from pipeline.core.live_ingest_helpers import normalize_display_overrides
    _side_disp_ov = normalize_display_overrides(getattr(playbook, "player_display_overrides", None))

    def _load_player_number(club_id: str, pid: str, idx: int) -> int:
        _ov = _side_disp_ov.get(str(pid).lower().strip())
        if _ov and _ov.get("number") is not None:
            return int(_ov["number"])
        p_path = _BASE_DIR.parent / "config" / "players" / club_id / f"{pid}.json"
        if p_path.is_file():
            try:
                p_dat = json.loads(p_path.read_text(encoding="utf-8-sig"))
                if p_dat.get("number") is not None:
                    return int(p_dat["number"])
            except Exception:
                pass
        return 1 if idx == 0 else (idx + 1)

    def _resolve_side_disp_name(pid: str) -> str:
        _ov = _side_disp_ov.get(str(pid).lower().strip())
        if _ov and _ov.get("name"):
            return str(_ov["name"]).upper().strip()
        return pid.replace("default_", "").upper().replace("_", " ")

    side_players_meta = []
    home_gk_x = None
    away_gk_x = None

    home_cast = [playbook.cast.home_team.gk] + playbook.cast.home_team.players
    for i, p_id in enumerate(home_cast):
        if i >= len(home_pos):
            break
        log_x = float(home_pos[i][0])
        log_y = float(home_pos[i][1])
        log_y *= spread_faktor
        log_y = -log_y       # Flank alignment for home LF
        
        # Pull players on the far touchline (negative log_y) slightly inwards (toward center of pitch)
        # to prevent sole_center sitting directly on the line (half out-of-bounds)
        if log_y < -25.0:
            log_y = log_y * 0.88  # Brings -34m to ~-29.9m

        log_x = -abs(log_x)  # Home Team strictly on negative X side (-52.5 to 0)
        
        off_x, off_y = pitch.logical_to_screen(log_x, log_y)
        if i == 0:
            home_gk_x = float(off_x)
        scale_mul = get_player_scale(off_y, eff_bg_ctx)
        # GK stands at canonical 3100.0 (in front of goal 2950.0 and net 2940.0)
        # Outfielders follow pitch depth foreground >= 3200.0
        z_index = 3100.0 if i == 0 else round(3200.0 + off_y * 0.1, 2)
        eff_kit = home_gk_kit if i == 0 else home_kit
        
        action_dur = round(total_duration + 5.0, 2)
        timeline["entities"].append({
            "entity_id": f"home_player_{i}", "entity_type": "player", "player_id": p_id,
            "club_id": home_club, "kit_id": eff_kit,
            "view": home_view, "spawn_offset": {"x": off_x, "y": off_y},
            "scale_mul": scale_mul,
            "z_index": z_index,
            "actions": [{ "action_id": "gk_idle" if i == 0 else "idle", "duration_sec": action_dur, "loop_allowed": True }]
        })
        disp_name = _resolve_side_disp_name(p_id)
        side_players_meta.append({
            "side": "home", "idx": i, "p_id": p_id, "display_name": disp_name,
            "off_x": float(off_x), "off_y": float(off_y), "scale_mul": float(scale_mul),
            "z_index": float(z_index), "club_id": home_club,
            "club_color": _load_club_badge_color(home_club, i == 0),
            "number": _load_player_number(home_club, p_id, i),
        })

    # ── 2. AWAY TEAM GENERATION (Strikt isoliert aus Formation) ─────────────
    away_form = getattr(playbook.cast.away_team, "formation", "4-3-3")
    away_pos = get_formation_positions(away_form, "away")

    away_cast = [playbook.cast.away_team.gk] + playbook.cast.away_team.players
    for i, p_id in enumerate(away_cast):
        if i >= len(away_pos):
            break
        log_x = float(away_pos[i][0])
        log_y = float(away_pos[i][1])
        log_y *= spread_faktor
        
        # Pull players on the far touchline (negative log_y) slightly inwards (toward center of pitch)
        if log_y < -25.0:
            log_y = log_y * 0.88  # Brings -34m to ~-29.9m

        log_x = abs(log_x)    # Away Team strictly on positive X side (0 to +52.5)
        
        off_x, off_y = pitch.logical_to_screen(log_x, log_y)
        if i == 0:
            away_gk_x = float(off_x)
        scale_mul = get_player_scale(off_y, eff_bg_ctx)
        # GK stands at canonical 3100.0 (in front of goal 2950.0 and net 2940.0)
        # Outfielders follow pitch depth foreground >= 3200.0
        z_index = 3100.0 if i == 0 else round(3200.0 + off_y * 0.1, 2)
        eff_kit = away_gk_kit if i == 0 else away_kit
        
        action_dur = round(total_duration + 5.0, 2)
        timeline["entities"].append({
            "entity_id": f"away_player_{i}", "entity_type": "player", "player_id": p_id,
            "club_id": away_club, "kit_id": eff_kit,
            "view": away_view, "spawn_offset": {"x": off_x, "y": off_y},
            "scale_mul": scale_mul,
            "z_index": z_index,
            "actions": [{ "action_id": "gk_idle" if i == 0 else "idle", "duration_sec": action_dur, "loop_allowed": True }]
        })
        disp_name = _resolve_side_disp_name(p_id)
        side_players_meta.append({
            "side": "away", "idx": i, "p_id": p_id, "display_name": disp_name,
            "off_x": float(off_x), "off_y": float(off_y), "scale_mul": float(scale_mul),
            "z_index": float(z_index), "club_id": away_club,
            "club_color": _load_club_badge_color(away_club, i == 0),
            "number": _load_player_number(away_club, p_id, i),
        })

    # ── 3. BALL GENERATION (Strikt isoliert am Anstoßkreis) ────────────────
    ball_sx, ball_sy = pitch.logical_to_screen(0.0, 0.0)
    timeline["props"].append({
        "prop_entity_id": "ball",
        "prop_id": "ball_standard",
        "spawn_offset": {"x": ball_sx, "y": ball_sy},
        "z_index": int(ball_sy),
        "mode_timeline": [
            { "prop_mode_id": "ball_still", "t_start": 0.0, "t_end": round(total_duration + 5.0, 2), "anchor_source": "spawn" }
        ]
    })

    # ── 4. REFEREES GENERATION (Autonomer Resolver: config/engine/referee_settings.json)
    resolve_referees(timeline, pitch, view_id, bg_ctx, round(total_duration + 5.0, 2))
    
    # ── 5. KAMERA-TRAJEKTORIE ────────────────────────────────────────────────
    # 16:9: Ruhige Totale ohne Kamerafahrt und ohne Zoom
    # 9:16: Präzise GK-zu-GK-Kamerafahrt (kein Schwenk ins leere Toraus!)
    _side_cam = _LINEUP_CFG.get("side_camera", {})
    is_portrait = (playbook.aspect_ratio == "9:16")
    t_pan_start = 0.7
    t_pan_end = round(max(t_pan_start + 1.0, total_duration - 0.7), 2)
    x_start = 0.0
    x_end = 2560.0

    if is_portrait:
        _sc_p = _side_cam.get("9_16", {})
        side_zoom = float(_sc_p.get("zoom", 1.45))

        canvas = bg_ctx.get("canvas", {}) or {}
        canvas_w = float(canvas.get("w", 2560.0))
        canvas_h = float(canvas.get("h", 1440.0))
        out_w_p, out_h_p = 1440.0, 2560.0
        base_zoom = max(out_w_p / canvas_w, out_h_p / canvas_h)
        tot_z = side_zoom * base_zoom
        half_view_w = (out_w_p / 2.0) / tot_z
        half_view_h = (out_h_p / 2.0) / tot_z

        y_cfg = _sc_p.get("y", "auto")
        if isinstance(y_cfg, (int, float)):
            cam_y = float(y_cfg)
        else:
            _, far_line_y = pitch.logical_to_screen(0.0, -34.0)
            top_margin = float(_sc_p.get("far_line_top_margin_px", 260.0))
            cam_y = far_line_y - top_margin + half_view_h
        cam_y = round(min(max(cam_y, half_view_h), canvas_h - half_view_h), 1)

        # Begrenze die horizontale Kamerafahrt exakt auf die tatsächlich sichtbaren Spieler/Torhüter
        # auf dem 2560px-Spielfeld inkl. kleinem Randpuffer (kein Schwenk ins leere Toraus!)
        gk_edge_margin = float(_sc_p.get("gk_edge_margin_px", 115.0))
        visible_xs = [pm["off_x"] for pm in side_players_meta if 0.0 <= pm["off_x"] <= canvas_w]
        if visible_xs:
            left_anchor = min(visible_xs)
            right_anchor = max(visible_xs)
            x_start = round(max(half_view_w, (left_anchor - gk_edge_margin) + half_view_w), 1)
            x_end = round(min(canvas_w - half_view_w, (right_anchor + gk_edge_margin) - half_view_w), 1)
            if x_end <= x_start + 40.0:
                x_start = round(half_view_w, 1)
                x_end = round(canvas_w - half_view_w, 1)
        else:
            x_start = round(half_view_w, 1)
            x_end = round(canvas_w - half_view_w, 1)

        timeline["camera_track"].extend([
            {"t": 0.0, "x": x_start, "y": cam_y, "zoom": side_zoom, "ease": "linear"},
            {"t": t_pan_start, "x": x_start, "y": cam_y, "zoom": side_zoom, "ease": "ease_in_out"},
            {"t": t_pan_end, "x": x_end, "y": cam_y, "zoom": side_zoom, "ease": "ease_in_out"},
            {"t": total_duration, "x": x_end, "y": cam_y, "zoom": side_zoom, "ease": "linear"},
        ])
    else:
        _sc_l = _side_cam.get("16_9", {})
        timeline["camera_track"].append({
            "t": 0.0,
            "x": float(_sc_l.get("x", 1280.0)), "y": float(_sc_l.get("y", 720.0)),
            "zoom": float(_sc_l.get("zoom", 1.0)), "ease": "linear"
        })
        timeline["camera_track"].append({
            "t": total_duration,
            "x": float(_sc_l.get("x", 1280.0)), "y": float(_sc_l.get("y", 720.0)),
            "zoom": float(_sc_l.get("zoom", 1.0)), "ease": "linear"
        })

    # ── 6. DEZENTE NAMENS-BADGES IN SIDE_VIEW (zeitlich ans Kamera-Passierfenster gekoppelt) ──
    badges_dir = _BASE_DIR.parent / "output" / "ui" / "name_badges"
    side_badge_layers = []
    pan_span_x = max(1.0, x_end - x_start)
    pan_span_t = max(0.5, t_pan_end - t_pan_start)
    half_pass_window = 1.45

    for pm in side_players_meta:
        badge_png = get_or_create_name_badge(
            pm["display_name"],
            badges_dir,
            number=pm.get("number"),
            club_color=pm.get("club_color"),
            club_id=pm.get("club_id", ""),
        )
        if is_portrait:
            u_pos = max(0.0, min(1.0, (pm["off_x"] - x_start) / pan_span_x))
            t_pass = t_pan_start + u_pos * pan_span_t
            b_start = round(max(0.0, t_pass - half_pass_window), 2)
            b_end = round(min(total_duration, t_pass + half_pass_window), 2)
        else:
            half_dur = round(total_duration / 2.0, 2)
            if pm["side"] == "home":
                b_start, b_end = 0.4, round(max(1.0, half_dur - 0.2), 2)
            else:
                b_start, b_end = round(half_dur + 0.2, 2), round(max(half_dur + 1.0, total_duration - 0.4), 2)

        badge_y = round(pm["off_y"] + 38.0 * pm["scale_mul"], 1)
        side_badge_layers.append({
            "name": f"badge_side_{pm['side']}_{pm['idx']}",
            "png": badge_png.as_posix(),
            "t_start": b_start,
            "t_end": b_end,
            "start_number": 0,
            "start_frame": 0,
            "placement": {
                "anchor": "center",
                "scale_mul": round(pm["scale_mul"] * 0.82, 3),
                "z_index": float(pm["z_index"] + 150.0),
            },
            "anim": {
                "pos": [{"t": 0.0, "x": pm["off_x"], "y": badge_y}]
            },
        })

    timeline["render"]["badge_layers"] = side_badge_layers
    timeline["render"]["home_gk_x"] = home_gk_x
    timeline["render"]["away_gk_x"] = away_gk_x

    audio_driven_dur = timeline.get("render", {}).get("audio_driven_duration_sec")
    if audio_driven_dur is not None and float(audio_driven_dur) > 0.5:
        total_duration = round(float(audio_driven_dur), 3)
        if timeline.get("camera_track"):
            timeline["camera_track"][-1]["t"] = total_duration

    timeline["duration_sec"] = total_duration
    timeline["render"]["duration_sec"] = total_duration
    timeline["render"]["title_intro_sec"] = float(_LINEUP_CFG.get("timing", {}).get("title_intro_sec", 2.0))
    timeline["render"]["player_scale"] = eff_bg_ctx["player_scale"]
    if "events" not in timeline:
        timeline["events"] = {}
    timeline["events"]["end_of_clip"] = total_duration
    
    return timeline