import json
import random
import math
from pathlib import Path
from typing import List, Tuple, Any, Optional, Dict
from pipeline.core.common import Z_WALL
from pipeline.core.pitch import (
    transform_point_between_views,
    transform_cam_between_views,
    transform_playbook_between_views,
)

def _parse_hex_rgb(hex_col: str) -> Optional[Tuple[int, int, int]]:
    s = str(hex_col or "").strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return None


def _kit_color_distance(c1: Tuple[int, int, int], c2: Tuple[int, int, int]) -> float:
    rmean = 0.5 * (c1[0] + c2[0])
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return math.sqrt(((2.0 + rmean / 256.0) * dr * dr) + (4.0 * dg * dg) + ((2.0 + (255.0 - rmean) / 256.0) * db * db))


def _load_club_kit_colors(club_id: str, project_root: Path) -> Dict[str, Tuple[int, int, int]]:
    out: Dict[str, Tuple[int, int, int]] = {}
    cid = str(club_id or "").strip().lower()
    if not cid:
        return out
    cands = [project_root / "config" / "clubs" / f"{cid}.json"]
    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        cands.extend(sorted(leagues_dir.glob(f"*/{cid}/club.json")))
    for p in cands:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            kits = data.get("kits") if isinstance(data, dict) else None
            if isinstance(kits, dict):
                for k_name, k_cfg in kits.items():
                    if k_name.startswith("gk") or not isinstance(k_cfg, dict):
                        continue
                    rgb = _parse_hex_rgb(k_cfg.get("shirt") or "")
                    if rgb is not None:
                        out[k_name] = rgb
            if out:
                break
        except Exception:
            continue
    return out


def resolve_kit_clash(
    playbook_data: Dict[str, Any],
    project_root: Path,
    clash_threshold: float = 165.0,
) -> Dict[str, Any]:
    """
    Erkennt Trikot-Farbkonflikte (z. B. SGE:home #E1000F vs. RBL:away #DD0741) anhand von
    `config/clubs/<club>.json` und wechselt automatisch auf die kontrastreichste Alternative,
    sofern im aktiven `face_mode`-Cache Sprites für diesen Ausweich-Kit vorhanden sind.
    """
    if not isinstance(playbook_data, dict) or playbook_data.get("lock_kits"):
        return playbook_data
    home_team = str(playbook_data.get("home_team") or "").strip().lower()
    away_team = str(playbook_data.get("away_team") or "").strip().lower()
    if not home_team or not away_team or home_team == away_team:
        return playbook_data

    home_kit = str(playbook_data.get("home_kit") or "home").strip().lower() or "home"
    away_kit = str(playbook_data.get("away_kit") or "away").strip().lower() or "away"
    h_cols = _load_club_kit_colors(home_team, project_root)
    a_cols = _load_club_kit_colors(away_team, project_root)
    if home_kit not in h_cols or away_kit not in a_cols:
        return playbook_data

    cur_dist = _kit_color_distance(h_cols[home_kit], a_cols[away_kit])
    if cur_dist >= clash_threshold:
        return playbook_data

    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir
    eff_fm = normalize_face_mode(playbook_data.get("face_mode"))
    actions_root = resolve_actions_output_dir(project_root, face_mode=eff_fm)

    def _has_kit_sprites(club: str, kit: str) -> bool:
        d = actions_root / club / kit
        return d.is_dir() and any(d.iterdir())

    # Bevorzugt Auswärtsteam wechseln (Fußball-Standard), sonst Heimteam
    best_pair = (home_kit, away_kit)
    best_dist = cur_dist
    for cand_a, rgb_a in a_cols.items():
        if cand_a == away_kit or not _has_kit_sprites(away_team, cand_a):
            continue
        d = _kit_color_distance(h_cols[home_kit], rgb_a)
        if d > best_dist + 25.0:
            best_dist = d
            best_pair = (home_kit, cand_a)
    if best_dist < clash_threshold:
        for cand_h, rgb_h in h_cols.items():
            if cand_h == home_kit or not _has_kit_sprites(home_team, cand_h):
                continue
            d = _kit_color_distance(rgb_h, a_cols[away_kit])
            if d > best_dist + 25.0:
                best_dist = d
                best_pair = (cand_h, away_kit)

    if best_pair != (home_kit, away_kit):
        playbook_data = dict(playbook_data)
        playbook_data["home_kit"] = best_pair[0]
        playbook_data["away_kit"] = best_pair[1]
    return playbook_data


def resolve_team_kit(playbook: Any, role: str = "attacking") -> str:
    """Resolve kit_id ('home'/'away'/...) consistently for attacking or defending team."""
    _get = (lambda k, d="": playbook.get(k, d)) if isinstance(playbook, dict) else (lambda k, d="": getattr(playbook, k, d))
    home_team = str(_get("home_team", "") or "").strip()
    away_team = str(_get("away_team", "") or "").strip()
    home_kit = str(_get("home_kit", "home") or "home").strip() or "home"
    away_kit = str(_get("away_kit", "away") or "away").strip() or "away"
    if role == "defending":
        def_team = str(_get("defending_team", "") or "").strip()
        if def_team and home_team and def_team == home_team and def_team != away_team:
            return home_kit
        return away_kit
    atk_team = str(_get("attacking_team", "") or "").strip()
    if atk_team and away_team and atk_team == away_team and atk_team != home_team:
        return away_kit
    return home_kit


def init_base_timeline(playbook, duration_sec: float, view_id: str) -> dict:
    """Erzeugt das standardisierte Grundgerüst für jede Timeline und killt den Code-Boilerplate."""
    mc_data = playbook.match_context.model_dump() if hasattr(playbook, "match_context") and playbook.match_context else {}
    # View-ID → Dateiname-Suffix: original playbook.view nutzen (NICHT den normalisierten view_id!)
    # normalize_view_id() konvertiert home_goal_view → front_view, weshalb view_id immer 'front_view' ist.
    # playbook.view enthält noch den Originalwert (z.B. 'home_goal_view').
    goal_side = getattr(playbook, "goal_side", None) or (playbook.get("goal_side") if isinstance(playbook, dict) else None)
    if not goal_side:
        is_away = getattr(playbook, "is_away_goal", False) if not isinstance(playbook, dict) else playbook.get("is_away_goal", False)
        goal_side = "away" if is_away else "home"
    is_away_goal = (goal_side == "away")

    _view_suffix_map = {
        "home_goal_view": "front_home",
        "away_goal_view": "front_away",
        "front_view:home": "front_home",
        "front_view:away": "front_away",
        "side_view:home": "side_home",
        "side_view:away": "side_away",
        "side_view": f"side_{goal_side}",
    }
    original_view = getattr(playbook, "view", view_id)
    if (original_view == "front_view" or view_id == "front_view") and goal_side == "away":
        file_suffix = "front_away"
    else:
        file_suffix = _view_suffix_map.get(original_view, _view_suffix_map.get(view_id, view_id))
    # match_folder Auflösung für korrekte Unterordner-Zuordnung (z.B. matchday/germany_portugal/)
    match_folder = getattr(playbook, "match_folder", None) or (playbook.get("match_folder") if isinstance(playbook, dict) else "")
    if not match_folder and isinstance(mc_data, dict):
        ht = mc_data.get("home_team")
        at = mc_data.get("away_team")
        if ht and at:
            match_folder = f"{ht}_{at}".lower()

    return {
        "timeline_id": getattr(playbook, "out_name", "output") if not isinstance(playbook, dict) else playbook.get("out_name", "output"),
        "world": {
            "view_id": view_id,
            "original_view_id": getattr(playbook, "view", view_id) if not isinstance(playbook, dict) else playbook.get("view", view_id),
            "goal_side": goal_side,
            "is_away_goal": is_away_goal,
            "weather": getattr(playbook, "weather", "clear") if not isinstance(playbook, dict) else playbook.get("weather", "clear")
        },
        "render": {
            "fps": 30,
            "duration_sec": duration_sec,
            "out_name": f"{getattr(playbook, 'out_name', 'output') if not isinstance(playbook, dict) else playbook.get('out_name', 'output')}_{file_suffix}",
            "player_scale": getattr(playbook, "player_scale", 1.0) if not isinstance(playbook, dict) else playbook.get("player_scale", 1.0),
            "goal_side": goal_side,
            "is_away_goal": is_away_goal,
            "focus_team": "away" if is_away_goal else "home",
            "match_context": mc_data,
            "match_folder": match_folder
        },
        "entities": [],
        "props": [],
        "camera_track": []
    }

import json
from pathlib import Path

def calculate_sideline_target_x(bg_ctx: dict, run_dir: float, player_y: float, padding: float = None) -> float:
    """
    Berechnet die absolute X-Koordinate der physikalischen Seitenlinie auf dem Screen
    mittels linearer Interpolation zwischen Corner- und Midline-Ankern.
    Liest sideline_padding aus config/pitch_anchors.json (SSOT).
    """
    view_id = str(bg_ctx.get("view_id", "")).lower() if bg_ctx else ""
    is_front = "front" in view_id or "back" in view_id or "goal_view" in view_id or "goal_review" in view_id
    
    if padding is not None and padding > 0 and padding not in (60.0, 300.0, 150.0):
        effective_padding = float(padding)
    else:
        pa_file = Path(__file__).resolve().parent.parent.parent / "config" / "pitch_anchors.json"
        pad_cfg = {}
        if pa_file.exists():
            try:
                with open(pa_file, "r", encoding="utf-8-sig") as f:
                    pa_data = json.load(f)
                pad_cfg = pa_data.get("sideline_padding", {})
            except Exception:
                pass
        
        view_key = "front" if is_front else "side"
        if view_key not in pad_cfg:
            raise ValueError(f"[SSOT_ERROR] 'sideline_padding' key for '{view_key}' not found in '{pa_file}'!")
            
        effective_padding = float(pad_cfg[view_key])

    anchors = bg_ctx.get("anchors", {})
    canvas = bg_ctx.get("canvas", {"w": 2560, "h": 1440})
    scale_x = float(canvas.get("w", 2560)) / 2560.0
    scale_y = float(canvas.get("h", 1440)) / 1440.0
    
    if run_dir < 0:
        c_key, m_key = "left_corner", "mid_left"
    else:
        c_key, m_key = "right_corner", "mid_right"
        
    if c_key in anchors and m_key in anchors:
        x1 = float(anchors[c_key]["x"]) * scale_x
        y1 = float(anchors[c_key]["y"]) * scale_y
        
        x2 = float(anchors[m_key]["x"]) * scale_x
        y2 = float(anchors[m_key]["y"]) * scale_y
        
        if y2 != y1:
            t = (player_y - y1) / (y2 - y1)
            sideline_x = x1 + t * (x2 - x1)
        else:
            sideline_x = x1
            
        return sideline_x + effective_padding if run_dir < 0 else sideline_x - effective_padding
        
    # Fallback
    return effective_padding if run_dir < 0 else float(canvas.get("w", 2560)) - effective_padding





def get_camera_preset(view_id: str, style: str, paths_cfg: dict, default_fallback: dict = None) -> dict:
    preset_path = Path(paths_cfg.get("camera_presets_json", "")) if paths_cfg else None
    view_key = "front_view" if ("front" in view_id or "striker" in view_id or "goal_review" in view_id) else "side_view"
    
    _fb_front = {"zoom_start": 1.4, "zoom_contact": 1.45, "zoom_ball": 1.4, "zoom_celebration_start": 1.45, "zoom_celebration_end": 1.5}
    _fb_side  = {"zoom_start": 1.4, "zoom_contact_start": 1.6, "zoom_contact_ball": 1.8, "zoom_ball_flight": 1.3, "zoom_celebration_start": 1.5, "zoom_celebration_end": 1.6}
    _fb = default_fallback or (_fb_front if view_key == "front_view" else _fb_side)

    if not preset_path or not preset_path.exists():
        return _fb

    try:
        with open(preset_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        view_data = data.get(view_key, {})
        preset = view_data.get(style, view_data.get("action", _fb))
        return preset
    except Exception:
        return _fb

def calculate_smart_camera_framing(
    ball_x: float,
    ball_y: float,
    target_x: float,
    target_y: float,
    shooter_spawn_x: float = None,
    shooter_spawn_y: float = None,
    zoom: float = 1.75,
    bg_ctx: dict = None,
    cam_cfg: dict = None,
    aspect_ratio: str = "9:16",
    actor_half_width_px: float = 70.0,
    is_side_view: bool = None
) -> tuple:
    """
    Berechnet den optimalen Kamera-Ausschnitt für dynamischen Zoom in 9:16 (X- und Y-Achse).
    Unterstützt sowohl front_view als auch side_view (Home & Away).
    
    Analytische Geometrie:
      1. X-Achse: Berechnet sichtbare Breite W_vis(Z) auf dem 2560x1440 Master-Canvas.
         - In front_view: Verschiebt das Kamera-Zentrum in Richtung des Spielgeschehens (Tor bzw. Ziel-Anchor),
           sodass der Schütze an den äußeren Rand rückt und der freie Raum in Schussrichtung maximal sichtbar ist.
         - In side_view:
           * Home (dx < 0, Tor links): Schütze/Ball rechts im Bild halten, Kamera nach links öffnen,
             um so viel wie möglich vom Tor und 16er zu zeigen.
           * Away (dx > 0, Tor rechts): Schütze/Ball links im Bild halten, Kamera nach rechts öffnen.
           * Wenn bei kleinerem Zoom beide (Tor und Schütze) ins Bild passen, wird symmetrisch zentriert.
      2. Y-Achse: Berechnet sichtbare Höhe H_vis(Z) = 1440 / Z.
         - In front_view: Schütze/Ball im unteren Drittel (ca. 85-88% Bildhöhe), Raum für Tor/Querlatte oben.
         - In side_view: Vertikale Zentrierung um Ball & Torlinie mit 50px Headroom für Querlatte und Flugkurve.
    """
    cam_cfg = cam_cfg or {}
    canvas = bg_ctx.get("canvas", {"w": 2560, "h": 1440}) if bg_ctx else {"w": 2560, "h": 1440}
    canvas_w = float(canvas.get("w", 2560.0))
    canvas_h = float(canvas.get("h", 1440.0))
    
    # Standard-Fallback, falls Smart Framing deaktiviert ist oder nicht 9:16
    default_cam_y = round((ball_y + target_y) / 2.0, 2)
    if not cam_cfg.get("smart_framing_enabled", True) or "9:16" not in str(aspect_ratio):
        return round(ball_x, 2), default_cam_y

    zoom_val = max(0.5, float(zoom))
    w_visible = (canvas_h * (9.0 / 16.0)) / zoom_val
    r_half = w_visible / 2.0
    h_visible = canvas_h / zoom_val
    r_half_y = h_visible / 2.0

    if is_side_view is None and bg_ctx:
        v_id = str(bg_ctx.get("view_id") or bg_ctx.get("original_view_id") or "").lower()
        is_side_view = "side" in v_id
    if is_side_view is None:
        is_side_view = False

    if is_side_view:
        # ── Side View Smart Framing in 9:16 ──
        dx = target_x - ball_x
        padding_px = float(cam_cfg.get("smart_framing_actor_padding_px", 35.0))

        if dx < 0:
            # Home: Tor links (-X) bei target_x, Angriff geht nach links.
            # Schütze / Ball stehen rechts: Kamera schiebt Schütze/Ball an den rechten Bildrand,
            # um links maximal viel vom Tor und 16er-Raum zu zeigen.
            s_x = shooter_spawn_x if shooter_spawn_x is not None else ball_x
            right_actor = max(ball_x, s_x + actor_half_width_px)
            cam_x_min = right_actor - r_half + padding_px
            # Wenn Tor und Schütze beide ins 9:16 Bild passen, mittig zwischen beiden zentrieren
            cam_x_center = (target_x + right_actor) / 2.0
            cam_x = max(cam_x_min, cam_x_center)
        elif dx > 0:
            # Away: Tor liegt rechts (+X) bei target_x, Angriff geht nach rechts.
            # Schütze / Ball stehen links: Kamera schiebt Schütze/Ball an den linken Bildrand,
            # um rechts maximal viel vom Tor und 16er-Raum zu zeigen.
            s_x = shooter_spawn_x if shooter_spawn_x is not None else ball_x
            left_actor = min(ball_x, s_x - actor_half_width_px)
            cam_x_max = left_actor + r_half - padding_px
            # Wenn Tor und Schütze beide ins 9:16 Bild passen, mittig zwischen beiden zentrieren
            cam_x_center = (left_actor + target_x) / 2.0
            cam_x = min(cam_x_max, cam_x_center)
        else:
            cam_x = ball_x

        cam_x = max(r_half, min(canvas_w - r_half, cam_x))

        # Y-Achse: Zentrierung um Ball & Torlinie mit 50px Headroom für Flugkurve/Latte
        mid_y = (ball_y + target_y) / 2.0 if target_y else ball_y
        cam_y_ideal = mid_y - 50.0
        cam_y = max(r_half_y, min(canvas_h - r_half_y, cam_y_ideal))

        return round(cam_x, 2), round(cam_y, 2)

    # Richtungsvektor vom Ball zum Ziel (z.B. Torzentrum 1258.4)
    dx = target_x - ball_x
    ref_dx = float(cam_cfg.get("smart_framing_ref_dx_px", 300.0))
    factor = max(-1.0, min(1.0, dx / max(1.0, ref_dx)))

    margin_pct = float(cam_cfg.get("smart_framing_edge_margin_pct", 0.18))
    padding_px = float(cam_cfg.get("smart_framing_actor_padding_px", 35.0))
    
    # Maximaler Schwenkweg vom Ball weg
    max_offset = r_half * (1.0 - 2.0 * margin_pct)
    cam_x_target = ball_x + factor * max_offset

    # Actor-Aware Clamping (Bounding Box von Ball + Schützen-Spawn)
    if shooter_spawn_x is not None:
        if factor < 0:
            # Schuss von rechts: Schütze/Ball müssen rechts im Bild bleiben
            right_actor = max(ball_x, shooter_spawn_x + actor_half_width_px)
            # Rechter Rand der Kamera ist cam_x + r_half
            # right_actor <= cam_x + r_half - padding_px  =>  cam_x >= right_actor - r_half + padding_px
            cam_x = max(cam_x_target, right_actor - r_half + padding_px)
        elif factor > 0:
            # Schuss von links: Schütze/Ball müssen links im Bild bleiben
            left_actor = min(ball_x, shooter_spawn_x - actor_half_width_px)
            # Linker Rand der Kamera ist cam_x - r_half
            # left_actor >= cam_x - r_half + padding_px  =>  cam_x <= left_actor + r_half - padding_px
            cam_x = min(cam_x_target, left_actor + r_half - padding_px)
        else:
            cam_x = ball_x
    else:
        cam_x = cam_x_target

    # Spielfeldbegrenzung absichern
    cam_x = max(r_half, min(canvas_w - r_half, cam_x))

    # ── Y-Achse: Smart Framing (Füße unten, Raum für Tor & Scoreboard oben) ──
    h_visible = canvas_h / zoom_val
    r_half_y = h_visible / 2.0

    actor_bottom_y = max(ball_y, shooter_spawn_y if shooter_spawn_y is not None else ball_y)
    bottom_margin_pct = float(cam_cfg.get("smart_framing_bottom_margin_pct", 0.12))

    # Füße des Schützen / Ball sollen bei ca. (1.0 - bottom_margin_pct) der Bildhöhe sitzen
    # target_bottom = actor_bottom_y + (bottom_margin_pct * h_visible)
    # cam_y + r_half_y = target_bottom  =>  cam_y = target_bottom - r_half_y
    cam_y_ideal = actor_bottom_y + (bottom_margin_pct * h_visible) - r_half_y

    # Absicherung für Ziel (z.B. Tor-Querlatte ca. target_y - 70px):
    # Verhindert, dass bei sehr weiten Schüssen die Querlatte oben aus dem Bild geschoben wird.
    if target_y < actor_bottom_y:
        top_safety_margin = float(cam_cfg.get("smart_framing_target_top_margin_px", 60.0))
        goal_top_y = target_y - 70.0
        cam_y = min(cam_y_ideal, goal_top_y - top_safety_margin + r_half_y)
    else:
        cam_y = cam_y_ideal

    # Spielfeldbegrenzung absichern
    cam_y = max(r_half_y, min(canvas_h - r_half_y, cam_y))

    return round(cam_x, 2), round(cam_y, 2)


def clamp_camera_center_to_canvas(
    x: float,
    y: float,
    zoom: float,
    aspect_ratio: str = "9:16",
    canvas_w: float = 2560.0,
    canvas_h: float = 1440.0,
) -> tuple[float, float]:
    """
    Clampt ein Kamera-Zentrum (x, y) strikt an die sichtbaren 2560x1440-Canvas-Grenzen
    in Abhängigkeit vom Zoom & Seitenverhältnis (verhindert schwarze Ränder).
    """
    z = max(1.0, float(zoom or 1.0))
    is_portrait = "9:16" in str(aspect_ratio or "")
    if is_portrait:
        out_w, out_h = 1440.0, 2560.0
    else:
        out_w, out_h = canvas_w, canvas_h
    base_zoom = max(out_w / canvas_w, out_h / canvas_h)
    tot_z = z * base_zoom
    half_w = min(canvas_w / 2.0, (out_w / 2.0) / tot_z)
    half_h = min(canvas_h / 2.0, (out_h / 2.0) / tot_z)
    cx = max(half_w, min(canvas_w - half_w, float(x)))
    cy = max(half_h, min(canvas_h - half_h, float(y)))
    return round(cx, 2), round(cy, 2)


def sample_entity_screen_pos_at_time(
    timeline: dict,
    entity_id: str,
    eval_t: float,
) -> tuple[float, float] | None:
    """
    Evaluates an entity's screen position (x, y) at time eval_t directly from
    timeline['entities'] spawn_offset + cumulative action routes.
    """
    ent = None
    for e in timeline.get("entities", []):
        if e.get("entity_id") == entity_id:
            ent = e
            break
    if not ent:
        return None
    sp = ent.get("spawn_offset") or {}
    cur_x = float(sp.get("x", 1280.0))
    cur_y = float(sp.get("y", 720.0))
    t_cursor = float(ent.get("t_offset", 0.0))

    for act in ent.get("actions", []):
        dur = float(act.get("duration_sec", 0.0) or 0.0)
        routes = act.get("routes") or act.get("route") or []
        if dur <= 0.0:
            if routes:
                cur_x += float(routes[-1].get("x", 0.0))
                cur_y += float(routes[-1].get("y", 0.0))
            continue

        if eval_t <= t_cursor:
            return round(cur_x, 2), round(cur_y, 2)

        if eval_t < t_cursor + dur:
            local_t = eval_t - t_cursor
            frac = max(0.0, min(1.0, local_t / dur))
            if routes:
                dx_tot = float(routes[-1].get("x", 0.0))
                dy_tot = float(routes[-1].get("y", 0.0))
                return round(cur_x + dx_tot * frac, 2), round(cur_y + dy_tot * frac, 2)
            return round(cur_x, 2), round(cur_y, 2)

        if routes:
            cur_x += float(routes[-1].get("x", 0.0))
            cur_y += float(routes[-1].get("y", 0.0))
        t_cursor += dur

    return round(cur_x, 2), round(cur_y, 2)


def get_celebration_camera_offset_y(
    zoom: float = 1.75,
    bottom_margin_pct: float = 0.50,
    canvas_h: float = 1440.0,
    aspect_ratio: str = "9:16"
) -> float:
    """
    Berechnet den analytischen Y-Offset für das Hero Celebration Close-Up (continuous_follow).
    Zentriert den Kamera-Fokus auf den Oberkörper des Torschützen (-55px in 9:16 bzw. -40px in 16:9),
    sodass Kopf und Oberkörper im oberen/mittleren Drittel liegen und die 3D-Bauchbinde
    im unteren Drittel den Spieler niemals überlappt.
    """
    if "9:16" not in str(aspect_ratio):
        return -40.0
    return -55.0


def build_celebration_camera_keyframes(
    t_goal: float,
    total_duration: float,
    impact_cam_x: float,
    impact_cam_y: float,
    impact_zoom: float,
    target_entity: str,
    timeline: dict,
    aspect_ratio: str = "9:16",
    is_side_view: bool = False,
    user_zoom: float = 1.70,
    celeb_run_dx: float = 0.0,
    celeb_run_dy: float = 0.0,
    canvas_w: float = 2560.0,
    canvas_h: float = 1440.0,
    impact_hold_sec: float = 0.35,
    pin_impact: bool = False,
    keep_goal_framed: bool = False,
    max_celeb_zoom: float | None = None,
) -> list[dict]:
    """
    Erzeugt den 3-Phasen-TV-Torjubel-Kameraschwenk (Paket D):
      1. Impact Hold (t_goal .. t_goal + 0.35s): Fokus am Tor für Netz-Wobble & TW-Reaktion
      2. Weicher Jubel-Schwenk & Zoom-In (t_goal + 0.35s .. t_goal + 1.45s): ease_in_out auf
         Torschützen mit sanfter Vorhalte-Richtung entlang seines Jubel-Vektors
      3. Aktives Mitziehen (t_goal + 1.45s .. total_duration): kontinuierliches Follow bis
         raise_arms / celebrate mit strikter 2560x1440 Canvas-Clamping-Garantie.
    """
    is_portrait = "9:16" in str(aspect_ratio or "9:16")
    if is_portrait:
        if is_side_view:
            celeb_zoom = round(min(2.25, max(2.00, float(user_zoom) * 1.45)), 2)
        else:
            celeb_zoom = 2.15
    else:
        celeb_zoom = 1.45
    if max_celeb_zoom is not None:
        celeb_zoom = round(min(celeb_zoom, float(max_celeb_zoom)), 2)

    cel_offset_y = get_celebration_camera_offset_y(
        zoom=celeb_zoom,
        bottom_margin_pct=0.50,
        canvas_h=canvas_h,
        aspect_ratio=aspect_ratio,
    )

    # Leichte Vorhalte-Richtung entlang des Jubel-Vektors Richtung Eckfahne/Kurve
    lead_x = round(max(-65.0, min(65.0, float(celeb_run_dx) * 0.16)), 1)
    lead_y = round(max(-20.0, min(20.0, float(celeb_run_dy) * 0.12)), 1)

    imp_cx, imp_cy = clamp_camera_center_to_canvas(
        impact_cam_x, impact_cam_y, impact_zoom, aspect_ratio=aspect_ratio, canvas_w=canvas_w, canvas_h=canvas_h
    )

    # Guard: never allow wall_* entities as celebration zoom target
    if not target_entity or "wall" in str(target_entity).lower():
        _ge_ref = (timeline.get("goal_event") or {}) if isinstance(timeline, dict) else {}
        _sc_eid = str(_ge_ref.get("scorer_id") or "").strip()
        _sc_pid = str(_ge_ref.get("scoring_player") or "").strip()
        if _sc_eid and "wall" not in _sc_eid.lower():
            target_entity = _sc_eid
        elif _sc_pid:
            target_entity = f"player_{_sc_pid}"

    t_g = round(float(t_goal), 3)
    max_hold_sec = max(1.40, float(impact_hold_sec)) if keep_goal_framed else (0.55 if is_side_view else 0.35)
    t_hold_end = round(min(total_duration - 0.15, t_g + min(max_hold_sec, max(0.25, float(impact_hold_sec)))), 3)
    # Snappy arrival >= 0.65s BEFORE Act-1 celebration wipe cut (t_goal + ~1.65s), so long-range
    # direct free kicks finish panning onto the scorer and hold them centered well before the wipe!
    t_arrive = round(min(total_duration - 0.05, t_hold_end + 0.60), 3)
    t_end = round(float(total_duration), 3)

    # Schützen-Positionen für exakte geclampte Zielkoordinaten auswerten
    pos_arr = sample_entity_screen_pos_at_time(timeline, target_entity, t_arrive)
    if pos_arr is not None:
        raw_arr_x = (0.45 * imp_cx + 0.55 * (pos_arr[0] + lead_x)) if keep_goal_framed else (pos_arr[0] + lead_x)
        arr_cx, arr_cy = clamp_camera_center_to_canvas(
            raw_arr_x,
            pos_arr[1] + cel_offset_y + lead_y,
            celeb_zoom,
            aspect_ratio=aspect_ratio,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
        )
    else:
        arr_cx, arr_cy = clamp_camera_center_to_canvas(
            imp_cx, imp_cy, celeb_zoom, aspect_ratio=aspect_ratio, canvas_w=canvas_w, canvas_h=canvas_h
        )

    pos_end = sample_entity_screen_pos_at_time(timeline, target_entity, t_end)
    end_lead_x = round(lead_x * 0.35, 1)
    if pos_end is not None:
        raw_end_x = (0.45 * imp_cx + 0.55 * (pos_end[0] + end_lead_x)) if keep_goal_framed else (pos_end[0] + end_lead_x)
        end_cx, end_cy = clamp_camera_center_to_canvas(
            raw_end_x,
            pos_end[1] + cel_offset_y,
            celeb_zoom,
            aspect_ratio=aspect_ratio,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
        )
    else:
        end_cx, end_cy = arr_cx, arr_cy

    kfs = [
        {
            "t": t_g,
            "x": imp_cx,
            "y": imp_cy,
            "zoom": round(float(impact_zoom), 2),
            "ease": "ease_in_out",
            **({"pin_camera": True} if pin_impact else {}),
        },
        {
            "t": t_hold_end,
            "x": imp_cx,
            "y": imp_cy,
            "zoom": round(float(impact_zoom), 2),
            "ease": "ease_in_out",
            **({"pin_camera": True} if pin_impact else {}),
        },
        {
            "t": t_arrive,
            "x": arr_cx,
            "y": arr_cy,
            **({} if keep_goal_framed else {"target_id": target_entity, "offset_x": lead_x, "offset_y": cel_offset_y, "continuous_follow": True}),
            "zoom": celeb_zoom,
            "ease": "ease_in_out",
        },
    ]

    if t_end > t_arrive + 0.12:
        kfs.append({
            "t": t_end,
            "x": end_cx,
            "y": end_cy,
            **({} if keep_goal_framed else {"target_id": target_entity, "offset_x": end_lead_x, "offset_y": cel_offset_y, "continuous_follow": True}),
            "zoom": celeb_zoom,
            "ease": "ease_in_out",
        })

    return kfs


def get_ball_drop_physics(rx: float, ry: float, view: str) -> tuple:
    """
    Liefert die standardisierten Koordinaten und Bounce-Werte fÃ¼r den Ball im Netz.
    Gibt (drop_offset, bounce_cfg) zurÃ¼ck.
    """
    drop_offset = {"x": rx - 10.0, "y": ry + 30.0} if view == "side_left" else {"x": rx, "y": ry + 80.0}
    bounce_cfg = {"amplitude": 12.0, "freq_hz": 4.5, "decay": 0.7}
    return drop_offset, bounce_cfg

def get_sync_delay(flight_duration_sec: float, contact_frame: int, fps: float = 30.0) -> float:
    """
    Berechnet die dynamische Wartezeit, die ein Receiver verbringen muss,
    bevor er seine Action startet, damit sein 'contact_frame' exakt mit 
    dem Ende der Flugzeit (z.B. Pass/Flanke) zusammenfÃ¤llt.
    """
    pre_action_time = contact_frame / fps
    return max(0.0, round(flight_duration_sec - pre_action_time, 3))

def build_wall_entities(
    player_ids: List[str],
    view: str,
    anchor: str,
    start_offset: dict,
    step: dict,
    jump: bool = True,
    total_duration_sec: float = 15.0,
    scale_mul: float = None,
    t_jump_start: float = None
) -> List[dict]:
    """
    Baut eine Spielermauer auf, die sich unabhÃ¤ngig von der Anzahl der Spieler 
    immer perfekt um den Startpunkt herum auf der berechneten Achse zentriert.
    """
    entities = []
    num_players = len(player_ids)
    if num_players == 0:
        return entities
        
    total_w_x = (num_players - 1) * step["x"]
    total_w_y = (num_players - 1) * step["y"]
    
    base_x = start_offset["x"] - (total_w_x / 2.0)
    base_y = start_offset["y"] - (total_w_y / 2.0)
    
    w_jump_dur = 0.5
    w_jump_start_frame = 1
    w_jump_end_frame = 40
    w_jump_routes = []
    try:
        base_dir = Path(__file__).resolve().parent.parent.parent
        from pipeline.core.common import resolve_action_path
        actions_dir = base_dir / "config" / "actions"
        wall_file = resolve_action_path(actions_dir, "wall_jump")
        if wall_file.exists():
            import json
            with open(wall_file, "r", encoding="utf-8-sig") as f:
                w_cfg = json.load(f)
            t_cfg = w_cfg.get("timing", {})
            fps = float(t_cfg.get("fps", 30.0))
            f_start = int(t_cfg.get("frame_start", 1))
            f_end = int(t_cfg.get("frame_end", 40))
            w_jump_start_frame = f_start
            w_jump_end_frame = f_end
            if jump:
                w_jump_dur = round((f_end - f_start) / fps, 3)
    except Exception:
        pass
            
    y_coords = [base_y + (idx * step["y"]) for idx in range(num_players)]
    # Spieler mit größerem Y (näher zur Kamera / Vordergrund) müssen einen höheren z_index haben
    sorted_indices = sorted(range(num_players), key=lambda idx: y_coords[idx])
    
    import zlib
    for i, p_id in enumerate(player_ids):
        # Deterministic anti-robot desync: 0..2 frames (0.000s / 0.033s / 0.067s @ 30fps)
        # via zlib.crc32(player_id) so wall players leap realistically around the optimal peak.
        frame_desync = int(zlib.crc32(str(p_id).strip().lower().encode("utf-8")) % 3)
        delay = round(0.01 + (frame_desync / 30.0), 3)
        
        actions = []
        if t_jump_start is not None:
            pre_jump_dur = round(max(0.0, t_jump_start + delay), 3)
            if pre_jump_dur > 0:
                actions.append({
                    "action_id": "wall_jump",
                    "duration_sec": pre_jump_dur,
                    "freeze": True,
                    "freeze_frame": w_jump_start_frame,
                    "start_frame": w_jump_start_frame,
                })
        else:
            actions.append({
                "action_id": "wall_jump",
                "until_event": "wall_jump_start",
                "freeze": True,
                "freeze_frame": w_jump_start_frame,
                "start_frame": w_jump_start_frame,
            })
            
        if jump:
            jump_action = { "action_id": "wall_jump", "duration_sec": w_jump_dur }
            if w_jump_routes:
                jump_action["routes"] = w_jump_routes
                
            pre_dur_val = (t_jump_start + delay) if t_jump_start is not None else 0.0
            post_dur = round(max(0.1, total_duration_sec - pre_dur_val - w_jump_dur), 3)
            actions.extend([
                jump_action,
                {
                    "action_id": "wall_jump",
                    "duration_sec": post_dur,
                    "freeze": True,
                    "freeze_frame": w_jump_end_frame,
                    "start_frame": w_jump_end_frame,
                }
            ])
        else:
            pre_dur_val = (t_jump_start + delay) if t_jump_start is not None else 0.0
            rem_dur = round(max(0.1, total_duration_sec - pre_dur_val), 3)
            actions.append({
                "action_id": "wall_jump",
                "duration_sec": rem_dur,
                "freeze": True,
                "freeze_frame": w_jump_start_frame,
                "start_frame": w_jump_start_frame,
            })
        
        depth_rank = sorted_indices.index(i)
        entity_dict = {
            "entity_id": f"player_wall_{i+1}",
            "entity_type": "player",
            "player_id": p_id,
            "view": view,
            "spawn_anchor": anchor,
            "spawn_offset": {"x": base_x + (i * step["x"]), "y": base_y + (i * step["y"])},
            "actions": actions,
            "z_index": Z_WALL + (depth_rank * 10.0)
        }
        if scale_mul is not None:
            entity_dict["scale_mul"] = scale_mul
            
        entities.append(entity_dict)
    return entities

import json
from pathlib import Path

def get_action_duration(action_id: str, default_duration: float = 1.0) -> float:
    """
    Liest die exakte Dauer einer Action aus der JSON-Konfiguration (config/actions).
    Gibt die Dauer in Sekunden zurÃ¼ck.
    """
    base_dir = Path(__file__).resolve().parent.parent.parent
    from pipeline.core.common import resolve_action_path
    actions_dir = base_dir / "config" / "actions"
    action_file = resolve_action_path(actions_dir, action_id)
    
    if not action_file.exists():
        return default_duration
        
    try:
        with open(action_file, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
            
        timing = cfg.get("timing", {})
        fps = float(timing.get("fps", 30.0))
        frame_start = float(timing.get("frame_start", 0.0))
        frame_end = float(timing.get("frame_end", 0.0))
        
        if fps <= 0:
            return default_duration
            
        frame_count = frame_end - frame_start + 1.0
        return round(frame_count / fps, 3)
    except Exception:
        return default_duration

def get_action_timing(action_id: str, default_contact_offset: float = 0.5, default_duration: float = 1.0) -> tuple:
    """
    Liest exakte contact_frame und duration aus Action-JSON (config/actions).
    Gibt (contact_offset_sec, total_duration_sec) zurück.
    """
    base_dir = Path(__file__).resolve().parent.parent.parent
    from pipeline.core.common import resolve_action_path
    actions_dir = base_dir / "config" / "actions"
    action_file = resolve_action_path(actions_dir, action_id)
    
    if not action_file.exists():
        return default_contact_offset, default_duration
        
    try:
        with open(action_file, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
            
        timing = cfg.get("timing", {})
        fps = float(timing.get("fps", 30.0))
        frame_start = float(timing.get("frame_start", 0.0))
        frame_end = float(timing.get("frame_end", 0.0))
        contact_frame = float(timing.get("contact_frame", 0.0))
        
        if fps <= 0:
            return default_contact_offset, default_duration
            
        dur = round((frame_end - frame_start + 1.0) / fps, 3)
        contact_off = round((contact_frame - frame_start) / fps, 3) if contact_frame > 0 else default_contact_offset
        return contact_off, dur
    except Exception:
        return default_contact_offset, default_duration
def get_shooter_placement(shooter_action_id: str, shooter_view: str, 
                          ball_screen_x: float, ball_screen_y: float,
                          foot_px: float, foot_py: float,
                          bg_ctx: dict, spawn_y_offset: float = 0.0, spawn_x_offset: float = 0.0) -> dict:
    """
    Kalkuliert das exakte Placement des Schützen für den Impact-Frame (Screencoords, 
    Global Anchors, Motion Profiles) und gibt die berechneten Translations-Routen zurück.
    Strikte SSOT-Architektur: Erfordert zwingend valide Action-JSON mit contact_frame, contact_anchor und start_anchor.
    """
    paths_cfg = bg_ctx.get("paths_cfg", {}) if bg_ctx else {}
    base_dir = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent.parent))
    from pipeline.core.common import resolve_action_path
    actions_dir = base_dir / "config" / "actions"
    shooter_act_file = resolve_action_path(actions_dir, shooter_action_id)
    
    if not shooter_act_file or not shooter_act_file.exists():
        raise ValueError(f"[SSOT_ERROR] Action JSON file for '{shooter_action_id}' not found in '{actions_dir}'!")

    try:
        with open(shooter_act_file, "r", encoding="utf-8-sig") as f:
            s_cfg = json.load(f)
    except Exception as e:
        raise ValueError(f"[SSOT_ERROR] Failed to load Action JSON for '{shooter_action_id}': {e}")

    t_cfg_s = s_cfg.get("timing", {})
    view_anchors = s_cfg.get("anchors_by_view", {}).get(shooter_view, {})
    if not view_anchors:
        view_anchors = s_cfg.get("anchors_by_view", {}).get("CAM_back", {})
    
    shooter_contact_anchor = view_anchors.get("contact_anchor", {
        "frame": t_cfg_s.get("contact_frame", 23),
        "x": 512.0, "y": 900.0, "canvas_w": 1024, "canvas_h": 1080
    })
    shooter_start_anchor = view_anchors.get("start_anchor", {
        "frame": 0,
        "x": 512.0, "y": 900.0, "canvas_w": 1024, "canvas_h": 1080
    })

    shooter_fps = float(t_cfg_s.get("fps", 30.0))
    shooter_start_f = int(t_cfg_s.get("frame_start", 0))
    shooter_contact_f = int(shooter_contact_anchor.get("frame", t_cfg_s.get("contact_frame", 23)))

    contact_time_in_action = (shooter_contact_f - shooter_start_f) / max(1.0, shooter_fps)
    t_kick = round(contact_time_in_action, 3)

    from pipeline.physics.player_physics import get_player_scale
    p_scale = get_player_scale(ball_screen_y, bg_ctx)

    pd_path = Path(__file__).resolve().parent.parent.parent / "config" / "engine" / "player_defaults.json"
    if not pd_path.exists():
        raise ValueError(f"[SSOT_ERROR] Player defaults configuration '{pd_path}' not found!")
    with open(pd_path, "r", encoding="utf-8-sig") as f:
        pd = json.load(f)
    ax = float(pd.get("anchor", {}).get("x", 512.0))
    ay = float(pd.get("anchor", {}).get("y", 755.0))

    cw = float(shooter_contact_anchor.get("canvas_w", 1024.0))
    ch = float(shooter_contact_anchor.get("canvas_h", 1080.0))
    norm_cx = 1024.0 / cw if cw > 0 else 1.0
    norm_cy = 1080.0 / ch if ch > 0 else 1.0

    sw = float(shooter_start_anchor.get("canvas_w", 1024.0))
    sh = float(shooter_start_anchor.get("canvas_h", 1080.0))
    norm_sx = 1024.0 / sw if sw > 0 else 1.0
    norm_sy = 1080.0 / sh if sh > 0 else 1.0

    c_x = float(shooter_contact_anchor["x"]) * norm_cx
    c_y = float(shooter_contact_anchor["y"]) * norm_cy
    s_x = float(shooter_start_anchor["x"]) * norm_sx
    s_y = float(shooter_start_anchor["y"]) * norm_sy

    # Effective rendered scale in screen space (p_scale already incorporates SSOT depth projection)
    eff_scale = p_scale

    # Local displacement vector of the sprite from start_anchor to contact_anchor in screen space
    dx_local = (c_x - s_x) * eff_scale
    dy_local = (c_y - s_y) * eff_scale

    # Target root position at contact frame so that the contact anchor inside the PNG hits ball_screen_x, ball_screen_y exactly
    s_arr_x = ball_screen_x - (c_x - ax) * eff_scale
    s_arr_y = ball_screen_y - (c_y - ay) * eff_scale

    # For in-place jump/header/scissor actions, displacement inside PNG frames is internal animation, not a ground route
    if shooter_action_id in ["header", "overhead_kick", "bicycle_kick", "volley", "scissor_kick_r", "scissor_kick_l", "scissor_kick"]:
        shooter_route_x = 0.0
        shooter_route_y = 0.0
    else:
        shooter_route_x = round(dx_local, 1)
        shooter_route_y = round(dy_local, 1)

    # Shooter spawn offset at t=0 (idle)
    s_off_x = round(s_arr_x - shooter_route_x, 1)
    s_off_y = round(s_arr_y - shooter_route_y, 1)

    s_off_x += spawn_x_offset
    s_off_y += spawn_y_offset

    return {
        "t_kick": t_kick,
        "shooter_contact_f": shooter_contact_f,
        "s_arr_x": s_arr_x,
        "s_arr_y": s_arr_y,
        "s_off_x": s_off_x,
        "s_off_y": s_off_y,
        "shooter_route_x": shooter_route_x,
        "shooter_route_y": shooter_route_y,
        "p_scale": p_scale
    }

def get_net_jiggle_physics(is_high: bool = True, net_cfg: dict = None) -> tuple:
    """
    Liefert Amplitude, Frequenz und Decay für das Netzzappeln des Balls nach dem Tor.
    Liest Werte aus net_physics.json (SSOT) wenn übergeben, sonst hardcoded Fallbacks.
    """
    _jiggle = (net_cfg or {}).get("net_jiggle", {})
    key = "high" if is_high else "low"
    _entry = _jiggle.get(key, {})
    amp   = float(_entry.get("amplitude", 25.0 if is_high else 5.0))
    freq  = float(_entry.get("freq_hz",   2.0))
    decay = float(_entry.get("decay",     1.5))
    return amp, freq, decay

def resolve_run_route(intent: str, view_id: str, distance: float, play_direction: int = -1):
    """
    Übersetzt eine logische Intention (z.B. "run_sideline_left") in Screen-Routen (X, Y) 
    und liefert die korrekte Sprite-Kamera basierend auf der aktuellen Ansicht (view_id).
    
    intent:
      - "run_sideline_left" (vom Schützen / Richtung Tor gesehen)
      - "run_sideline_right"
      - "run_towards_camera"
    """
    is_front = "front" in str(view_id).lower() or "goal_review" in str(view_id).lower()
    
    if intent == "run_sideline_left":
        if is_front:
            # Front View: Läuft nach links aus dem Bild (X-Achse)
            return {
                "target_x": -abs(distance),
                "target_y": 0.0,
                "cam_view": "CAM_side_left",
                "turn_action": "turn_to_run_l"
            }
        else:
            # Side View: Läuft in die Tiefe oder auf uns zu (Y-Achse).
            # Wir haben uns geeinigt, dass er in der Side View für den Jubel auf die Kamera zuläuft (+Y).
            return {
                "target_x": 0.0,
                "target_y": abs(distance) * 0.4, # Perspective foreshortening
                "cam_view": "CAM_front",
                "turn_action": "turn_to_run_l" if play_direction == -1 else "turn_to_run_r"
            }
            
    elif intent == "run_sideline_right":
        if is_front:
            # Front View: Läuft nach rechts aus dem Bild (X-Achse)
            return {
                "target_x": abs(distance),
                "target_y": 0.0,
                "cam_view": "CAM_side_right",
                "turn_action": "turn_to_run_r"
            }
        else:
            # Side View: Läuft ebenfalls auf die Kamera zu (+Y)
            return {
                "target_x": 0.0,
                "target_y": abs(distance) * 0.4, # Perspective foreshortening
                "cam_view": "CAM_front",
                "turn_action": "turn_to_run_r" if play_direction == -1 else "turn_to_run_l"
            }
            
    elif intent == "run_towards_camera":
        if is_front:
            return {
                "target_x": 0.0,
                "target_y": abs(distance),
                "cam_view": "CAM_front",
                "turn_action": "fast_turn_180"
            }
        else:
            return {
                "target_x": 0.0,
                "target_y": abs(distance) * 0.4, # Perspective foreshortening
                "cam_view": "CAM_front",
                "turn_action": "turn_to_run_l" if play_direction == -1 else "turn_to_run_r"
            }
            
    # Fallback
    return {
        "target_x": distance,
        "target_y": 0.0,
        "cam_view": "CAM_front",
        "turn_action": "fast_turn_180"
    }


def get_action_contact_screen_offset(
    action_id: str,
    view_id: str,
    p_scale: float,
    actions_dir: Path
) -> Tuple[float, float]:
    """
    Berechnet den maßstabsgetreuen (dx_scaled, dy_scaled) Offset des Ballkontakts
    relativ zum Fußpunkt des Spielers auf dem Bildschirm für JEDE Action und JEDE Kamera-Sicht.
    """
    if action_id == "free_kick":
        action_id = "free_kick_r"
    from pipeline.core.common import resolve_action_path
    action_json_path = resolve_action_path(actions_dir, action_id)
    if not action_json_path or not action_json_path.exists():
        return 0.0, 0.0


    try:
        with open(action_json_path, "r", encoding="utf-8-sig") as f:
            act_data = json.load(f)
    except Exception:
        return 0.0, 0.0

    anchors = act_data.get("anchors_by_view", {}).get(view_id) or act_data.get("anchors_by_view", {}).get("CAM_back", {})
    c_anchor = anchors.get("contact_anchor", {})
    s_anchor = anchors.get("start_anchor", {})

    if c_anchor and "x" in c_anchor and "y" in c_anchor:
        x_raw = float(c_anchor.get("x", 512.0))
        y_raw = float(c_anchor.get("y", 900.0))

        if abs(x_raw) <= 150.0 and abs(y_raw) <= 150.0:
            dx_unscaled = x_raw
            dy_unscaled = y_raw
        else:
            cw = float(c_anchor.get("canvas_w", 1024.0))
            ch = float(c_anchor.get("canvas_h", 1080.0))
            cx = x_raw * (1024.0 / cw if cw > 0 else 1.0)
            cy = y_raw * (1080.0 / ch if ch > 0 else 1.0)

            has_treadmill_start = bool(act_data.get("start_offset_3d"))
            if not has_treadmill_start and s_anchor and "x" in s_anchor and "y" in s_anchor:
                sw = float(s_anchor.get("canvas_w", 1024.0))
                sh = float(s_anchor.get("canvas_h", 1080.0))
                ax = float(s_anchor.get("x", 512.0)) * (1024.0 / sw if sw > 0 else 1.0)
                ay = float(s_anchor.get("y", 755.0)) * (1080.0 / sh if sh > 0 else 1.0)
            else:
                # SSOT Player Ground Pivot: x=512.0, y=755.0 (aus player_defaults.json)
                ax = 512.0
                ay = 755.0

            dx_unscaled = cx - ax
            dy_unscaled = cy - ay
    else:
        c_off = anchors.get("contact_offset", {})
        dx_unscaled = float(c_off.get("x", 0.0)) if isinstance(c_off, dict) else 0.0
        dy_unscaled = float(c_off.get("y", 0.0)) if isinstance(c_off, dict) else 0.0

    # Proportional skaliert mit der tatsächlichen Spielergröße p_scale
    dx_scaled = dx_unscaled * p_scale
    dy_scaled = dy_unscaled * p_scale

    return round(dx_scaled, 2), round(dy_scaled, 2)


CAM_ROTATE_LEFT = {
    "CAM_back": "CAM_side_left",
    "CAM_back_left": "CAM_front_left",
    "CAM_side_left": "CAM_front",
    "CAM_front_left": "CAM_front_right",
    "CAM_front": "CAM_side_right",
    "CAM_front_right": "CAM_back_right",
    "CAM_side_right": "CAM_back",
    "CAM_back_right": "CAM_back_left",
}

CAMERA_OCTANTS: List[str] = [
    "CAM_back",
    "CAM_back_right",
    "CAM_side_right",
    "CAM_front_right",
    "CAM_front",
    "CAM_front_left",
    "CAM_side_left",
    "CAM_back_left",
]

def get_octant_distance(view_a: str, view_b: str) -> int:
    """Berechnet die minimale Oktanten-Distanz (0 bis 4) im 8-Kamera-Ring."""
    if view_a not in CAMERA_OCTANTS or view_b not in CAMERA_OCTANTS:
        return 0 if view_a == view_b else 2
    idx_a = CAMERA_OCTANTS.index(view_a)
    idx_b = CAMERA_OCTANTS.index(view_b)
    diff = abs(idx_a - idx_b) % 8
    return min(diff, 8 - diff)

def get_octant_signed_distance(from_view: str, to_view: str) -> int:
    """Berechnet die gerichtete Oktanten-Differenz (-3 bis +4) von from_view nach to_view.
    Positiv = im Uhrzeigersinn (Rechtsdrehung), Negativ = gegen Uhrzeigersinn (Linksdrehung).
    """
    if from_view not in CAMERA_OCTANTS or to_view not in CAMERA_OCTANTS:
        return 0
    idx_a = CAMERA_OCTANTS.index(from_view)
    idx_b = CAMERA_OCTANTS.index(to_view)
    diff = (idx_b - idx_a) % 8
    if diff > 4:
        diff -= 8
    return diff

def compute_relative_turn_view(from_view: str, turn_action: str) -> str:
    """Berechnet die Zielperspektive eines Akteurs relativ zu seiner bisherigen Blickrichtung (from_view)
    und der ausgeführten Drehaktion (turn_to_run_r, turn_to_run_l, fast_turn_180) über alle 8 Kameras.
    """
    from_view = from_view or "CAM_back"
    if from_view not in CAMERA_OCTANTS:
        return from_view
    idx = CAMERA_OCTANTS.index(from_view)
    t_act = str(turn_action).lower()
    if "180" in t_act:
        return CAMERA_OCTANTS[(idx + 4) % 8]
    elif "fakeshoot_l" in t_act:
        # Left-foot fake shot cuts to player's right (+2 octants, verified on F40 sprite)
        return CAMERA_OCTANTS[(idx + 2) % 8]
    elif "fakeshoot_r" in t_act:
        # Right-foot fake shot cuts to player's left (-2 octants, verified on F40 sprite)
        return CAMERA_OCTANTS[(idx - 2) % 8]
    elif "turn_to_run_r" in t_act or t_act.endswith("_r"):
        return CAMERA_OCTANTS[(idx + 2) % 8]
    elif "turn_to_run_l" in t_act or t_act.endswith("_l"):
        return CAMERA_OCTANTS[(idx - 2) % 8]
    return from_view

def should_execute_turn_transition(
    from_view: str,
    to_view: str,
    turn_setting: Any = "none",
) -> Tuple[bool, Optional[str]]:
    """Ermittelt, ob für den Wechsel von from_view nach to_view eine Körperdrehungs-Animation
    (turn_to_run_r/l oder fast_turn_180) ausgeführt werden muss.

    Regeln für 8 Kameras:
      - Wenn turn_setting in ("turn_to_run_l", "turn_to_run_r", "fast_turn_180"):
        Expliziter Turn-Wunsch -> wird ausgeführt.
      - Wenn turn_setting in (True, "true"):
        - octant_dist <= 1 (±45°): Leichter Richtungswechsel im HUB_RUN -> Nahtloser Perspektivwechsel
          am Segment-Übergang OHNE 90°-Turn-Animation.
        - octant_dist >= 2 (≥ 90°): Starker Richtungswechsel -> Ausführung von turn_to_run_r/l oder fast_turn_180.
      - Andernfalls (turn_setting in ("none", "auto", False, None)):
        Keine Turn-Animation.
    """
    if turn_setting in ("turn_to_run_l", "turn_to_run_r", "fast_turn_180"):
        return True, str(turn_setting)
    if turn_setting not in (True, "true"):
        return False, None

    if not from_view or not to_view or from_view == to_view:
        return False, None

    oct_dist = get_octant_distance(from_view, to_view)
    if oct_dist <= 1:
        # Leichter Richtungswechsel (<= 45°): nahtloser Wechsel in HUB_RUN ohne Turn-Animation
        return False, None

    # Starker Richtungswechsel (>= 90°): regulärer Turn
    if oct_dist == 4:
        return True, "fast_turn_180"
    signed_dist = get_octant_signed_distance(from_view, to_view)
    turn_act = "turn_to_run_r" if signed_dist > 0 else "turn_to_run_l"
    return True, turn_act

def rotate_cam_view(canonical_front_view: str, view_id: str) -> str:
    """
    Rotiert eine kanonische Kameraansicht (aus front_view) um 90° nach links (gegen den Uhrzeigersinn)
    für die side_view (SSOT Kamera-Rotations-Regel).
    """
    if not canonical_front_view:
        return canonical_front_view
    if "side" in str(view_id).lower():
        return CAM_ROTATE_LEFT.get(canonical_front_view, canonical_front_view)
    return canonical_front_view


def trim_timeline_for_replay(
    timeline: dict,
    t_start: float | None = None,
    t_end: float | None = None,
) -> dict:
    """
    WP D: Smart Replay Trimming for front_view replays.
    Trims the front_view timeline to the core action window:
    - Start: max(0.0, t_kick - 1.2s) or start of preceding assist / cross
    - End: min(duration, t_goal + 1.6s) (net wobble + ball rebound, no redundant second celebration)
    - Adds broadcast 'REPLAY' overlay badge in ui_elements.
    - Shifts all action sequences, prop mode segments, camera keyframes, and UI elements.
    """
    import copy
    import re
    tl = copy.deepcopy(timeline)

    # 1. Resolve t_goal
    goal_event = tl.get("render", {}).get("goal_event") or tl.get("goal_event") or {}
    t_goal = float(goal_event.get("t_goal", 0.0))

    duration_sec = float(tl.get("render", {}).get("duration_sec") or tl.get("duration", 6.0))

    # 2. Resolve t_kick and optional t_assist
    t_kick = None
    t_assist = None

    # Check prop modes for ball flight
    ball_props = [p for p in tl.get("props", []) if p.get("prop_entity_id") == "ball" or "ball" in str(p.get("prop_id", "")).lower()]
    flight_starts = []
    for bp in ball_props:
        for m in bp.get("mode_timeline", []):
            pm = m.get("prop_mode_id", "")
            if pm in ("ball_flight", "ball_curl", "ball_shot") or "flight" in pm:
                if "t_start" in m:
                    flight_starts.append(float(m["t_start"]))
            elif "anim" in m and "pos" in m["anim"] and len(m["anim"]["pos"]) > 1:
                anim_pos = m["anim"]["pos"]
                first_x, first_y = float(anim_pos[0].get("x", 0)), float(anim_pos[0].get("y", 0))
                last_x, last_y = float(anim_pos[-1].get("x", 0)), float(anim_pos[-1].get("y", 0))
                if (first_x - last_x) ** 2 + (first_y - last_y) ** 2 > 100.0:
                    flight_starts.append(float(m.get("t_start", anim_pos[0].get("t", 0.0))))

    flight_starts = sorted(list(set(flight_starts)))
    if flight_starts:
        # Exclude post-goal net-bounce segments starting at/after t_goal!
        shot_flights = [t for t in flight_starts if t < (t_goal - 0.05 if t_goal > 0 else duration_sec)]
        if not shot_flights:
            shot_flights = [t for t in flight_starts if t <= (t_goal + 0.1 if t_goal > 0 else duration_sec)]
        if shot_flights:
            t_kick = shot_flights[-1]
            if len(shot_flights) >= 2:
                t_assist = shot_flights[-2]

    # Check entities for kick / shot events
    if t_kick is None:
        for ent in tl.get("entities", []):
            ent_t = float(ent.get("t_offset", 0.0))
            for act in ent.get("actions", []):
                dur = float(act.get("duration_sec", 1.0))
                for ev in act.get("events", []):
                    ev_id = str(ev.get("event_id", "")).lower()
                    if "kick" in ev_id or "shot" in ev_id:
                        f_start = int(act.get("start_frame", 0))
                        f_ev = int(ev.get("frame", f_start))
                        fps = float(act.get("fps", 30.0))
                        ev_t = ent_t + (max(0, f_ev - f_start) / fps)
                        if t_kick is None or ev_t > t_kick:
                            t_kick = round(ev_t, 3)
                    elif "cross" in ev_id or "assist" in ev_id or "pass" in ev_id:
                        f_start = int(act.get("start_frame", 0))
                        f_ev = int(ev.get("frame", f_start))
                        fps = float(act.get("fps", 30.0))
                        t_assist = round(ent_t + (max(0, f_ev - f_start) / fps), 3)
                ent_t += dur

    # Fallbacks if still None
    if t_kick is None:
        if t_goal > 0.0:
            t_kick = max(0.0, round(t_goal - 0.8, 3))
        else:
            t_kick = 2.0

    if t_goal <= 0.0:
        t_goal = round(t_kick + 0.8, 3)

    # 3. Compute Smart Replay Window
    is_corner_replay = (
        str((tl.get("metadata") or {}).get("playbook_type") or "").lower() == "corner"
        or any(str(e.get("entity_id") or "") == "player_kicker" for e in tl.get("entities", []))
    )
    if t_start is None:
        if is_corner_replay:
            # Ecke: 0.65s Vorlauf vor dem Kopfball-/Abschlusskontakt garantieren,
            # damit die letzte Flanken-Flugphase + Absprung nach dem 0.2s Flash voll sichtbar sind.
            t_start = max(0.0, round(t_kick - 0.65, 3))
        elif t_assist is not None and 0.0 < t_assist < t_kick:
            t_start = max(0.0, round(t_assist - 0.2, 3))
        else:
            t_start = max(0.0, round(t_kick - 1.2, 3))
        # Mindestens 0.5s Vorlauf vor t_kick garantieren, damit der 0.2s White-Flash
        # niemals den eigentlichen Schuss / Ballkontakt verschluckt.
        t_start = min(t_start, max(0.0, round(t_kick - 0.5, 3)))

    if t_end is None:
        t_end = min(duration_sec, round(t_goal + 1.6, 3))

    if t_end <= t_start:
        t_end = min(duration_sec, round(t_start + 1.5, 3))

    replay_duration = round(t_end - t_start, 3)

    # 4. Apply Trimming to render settings & duration
    tl.setdefault("render", {})
    tl["render"]["duration_sec"] = replay_duration
    if "duration" in tl:
        tl["duration"] = replay_duration
    tl["render"]["replay_window"] = {"t_start": t_start, "t_end": t_end}
    tl["render"]["is_replay"] = True

    # 5. Shift goal_event
    if "goal_event" in tl:
        tl["goal_event"]["t_goal"] = max(0.0, round(t_goal - t_start, 3))
        if tl["goal_event"].get("t_shot") is not None:
            tl["goal_event"]["t_shot"] = max(0.0, round(float(tl["goal_event"]["t_shot"]) - t_start, 3))
    if "goal_event" in tl["render"] and tl["render"]["goal_event"] is not tl.get("goal_event"):
        tl["render"]["goal_event"]["t_goal"] = max(0.0, round(t_goal - t_start, 3))
        if tl["render"]["goal_event"].get("t_shot") is not None:
            tl["render"]["goal_event"]["t_shot"] = max(0.0, round(float(tl["render"]["goal_event"]["t_shot"]) - t_start, 3))

    # 6. Trim & shift Props
    for prop in tl.get("props", []):
        modes = prop.get("mode_timeline", [])
        if not modes:
            continue
        new_modes = []
        for m in modes:
            m_t0 = float(m.get("t_start", 0.0))
            m_t1 = float(m.get("t_end", duration_sec))
            if m_t1 <= t_start or m_t0 >= t_end:
                continue
            new_m = dict(m)
            new_m["t_start"] = max(0.0, round(m_t0 - t_start, 3))
            new_m["t_end"] = min(replay_duration, round(m_t1 - t_start, 3))

            cut_local = max(0.0, t_start - m_t0)
            end_local = min(m_t1, t_end) - m_t0
            anim_dict = new_m.get("anim") if isinstance(new_m.get("anim"), dict) else None
            if anim_dict is not None:
                anim_dict = dict(anim_dict)
                new_m["anim"] = anim_dict
            target_anim_holder = anim_dict if anim_dict is not None else new_m

            def _interp_anim_kf(kfs: list, t_q: float) -> dict:
                if len(kfs) == 1:
                    return dict(kfs[0])
                if t_q <= float(kfs[0].get("t", 0.0)):
                    return dict(kfs[0])
                for idx_k in range(len(kfs) - 1):
                    k0, k1 = kfs[idx_k], kfs[idx_k + 1]
                    t0_k, t1_k = float(k0.get("t", 0.0)), float(k1.get("t", 0.0))
                    if t_q <= t1_k:
                        alpha_k = (t_q - t0_k) / max(1e-6, t1_k - t0_k)
                        out_k = {"t": round(t_q - cut_local, 4)}
                        for fld in ("x", "y", "ground_y", "s", "r"):
                            if fld in k0 and fld in k1:
                                out_k[fld] = round(float(k0[fld]) + (float(k1[fld]) - float(k0[fld])) * alpha_k, 4)
                        return out_k
                return dict(kfs[-1])

            for anim_key in ("pos", "rot", "scale"):
                kfs_raw = target_anim_holder.get(anim_key)
                if not isinstance(kfs_raw, list) or not kfs_raw:
                    continue
                kfs_sorted = sorted([k for k in kfs_raw if isinstance(k, dict)], key=lambda k: float(k.get("t", 0.0)))
                if cut_local > 1e-4 or end_local < (m_t1 - m_t0) - 1e-4:
                    shifted_kfs = []
                    k_start = _interp_anim_kf(kfs_sorted, cut_local)
                    k_start["t"] = 0.0
                    shifted_kfs.append(k_start)
                    for k in kfs_sorted:
                        k_t = float(k.get("t", 0.0))
                        if cut_local + 1e-4 < k_t < end_local - 1e-4:
                            nk = dict(k)
                            nk["t"] = round(k_t - cut_local, 4)
                            shifted_kfs.append(nk)
                    k_end = _interp_anim_kf(kfs_sorted, end_local)
                    k_end["t"] = round(max(0.01, end_local - cut_local), 4)
                    shifted_kfs.append(k_end)
                    target_anim_holder[anim_key] = shifted_kfs
            new_modes.append(new_m)
        prop["mode_timeline"] = new_modes

    # 7. Trim & shift Entities (inkl. Positions-Fortschreibung & Frame-Wrap fuer Loop-Actions)
    _LOOP_ACTION_IDS = {
        "idle", "gk_idle", "jog", "fast_run", "run", "jockey_defend",
        "walk", "trot", "backpedal",
    }

    def _eval_route_delta_at(route_pts: list, t_local: float) -> tuple[float, float]:
        if not route_pts or not isinstance(route_pts, list):
            return 0.0, 0.0
        pts = sorted(
            [(float(p.get("t", 0.0)), float(p.get("x", 0.0)), float(p.get("y", 0.0))) for p in route_pts if isinstance(p, dict)],
            key=lambda item: item[0],
        )
        if not pts:
            return 0.0, 0.0
        if t_local <= pts[0][0]:
            return pts[0][1], pts[0][2]
        for i in range(len(pts) - 1):
            t0, x0, y0 = pts[i]
            t1, x1, y1 = pts[i + 1]
            if t_local <= t1:
                dt = t1 - t0
                if dt <= 1e-9:
                    return x1, y1
                alpha = max(0.0, min(1.0, (t_local - t0) / dt))
                return x0 + (x1 - x0) * alpha, y0 + (y1 - y0) * alpha
        return pts[-1][1], pts[-1][2]

    def _resolve_action_frame_bounds(act_dict: dict) -> tuple[int, int]:
        cfg = act_dict.get("action_cfg") or {}
        timing = cfg.get("timing") or {}
        if timing.get("frame_start") is not None and timing.get("frame_end") is not None:
            return int(timing["frame_start"]), int(timing["frame_end"])
        aid = str(act_dict.get("action_id", "")).strip()
        if aid:
            try:
                from pipeline.core.action_library import get_action_render_trim
                return get_action_render_trim(aid)
            except Exception:
                pass
        return 1, 0

    for ent in tl.get("entities", []):
        actions = ent.get("actions", [])
        if not actions:
            continue
        t_cursor = float(ent.get("t_offset", 0.0))
        new_actions = []
        acc_dx = 0.0
        acc_dy = 0.0
        for act in actions:
            dur = float(act.get("duration_sec", 1.0))
            act_t0 = t_cursor
            act_t1 = t_cursor + dur
            t_cursor += dur

            route_key = "routes" if isinstance(act.get("routes"), list) else ("route" if isinstance(act.get("route"), list) else None)
            route_pts = act.get(route_key) if route_key else None

            if act_t1 <= t_start:
                # Gedroppte Action vor Replay-Start: End-Delta auf Spawn-Position uebertragen!
                if route_pts:
                    ddx, ddy = _eval_route_delta_at(route_pts, dur)
                    acc_dx += ddx
                    acc_dy += ddy
                continue

            if act_t0 >= t_end:
                continue

            slice_t0 = max(act_t0, t_start)
            slice_t1 = min(act_t1, t_end)
            new_dur = round(slice_t1 - slice_t0, 3)

            new_act = dict(act)
            new_act["duration_sec"] = new_dur
            new_act["t_start"] = round(slice_t0 - t_start, 3)

            cut_start = slice_t0 - act_t0
            if cut_start > 0.001 and not act.get("freeze"):
                fps = float(act.get("fps", 30.0))
                f_min, f_max = _resolve_action_frame_bounds(act)
                raw_old_start = act.get("start_frame")
                old_start_frame = int(raw_old_start) if raw_old_start is not None else f_min
                if old_start_frame < f_min:
                    old_start_frame = f_min
                cut_frames = int(round(cut_start * fps))
                cand_frame = old_start_frame + cut_frames

                aid_lower = str(act.get("action_id", "")).strip().lower()
                is_loop_act = bool(act.get("loop", act.get("loop_allowed", False))) or (aid_lower in _LOOP_ACTION_IDS)
                if f_max >= f_min and f_max > 0:
                    if is_loop_act:
                        f_span = max(1, f_max - f_min + 1)
                        new_act["start_frame"] = f_min + ((cand_frame - f_min) % f_span)
                    else:
                        new_act["start_frame"] = min(f_max, cand_frame)
                else:
                    new_act["start_frame"] = cand_frame

                # Teilweise abgeschnittene Route: Start-Delta in Spawn uebertragen & verbleibende Route shiften
                if route_pts:
                    dx_cut, dy_cut = _eval_route_delta_at(route_pts, cut_start)
                    acc_dx += dx_cut
                    acc_dy += dy_cut
                    shifted_route = [{"t": 0.0, "x": 0.0, "y": 0.0}]
                    for p in route_pts:
                        if not isinstance(p, dict):
                            continue
                        pt = float(p.get("t", 0.0))
                        if pt > cut_start + 1e-4:
                            shifted_route.append({
                                **p,
                                "t": round(pt - cut_start, 4),
                                "x": round(float(p.get("x", 0.0)) - dx_cut, 2),
                                "y": round(float(p.get("y", 0.0)) - dy_cut, 2),
                            })
                    if len(shifted_route) == 1:
                        dx_end, dy_end = _eval_route_delta_at(route_pts, min(dur, cut_start + new_dur))
                        shifted_route.append({
                            "t": round(new_dur, 4),
                            "x": round(dx_end - dx_cut, 2),
                            "y": round(dy_end - dy_cut, 2),
                        })
                    new_act[route_key] = shifted_route

            if "events" in new_act:
                shifted_events = []
                for ev in new_act["events"]:
                    f_start = int(act.get("start_frame", 0))
                    f_ev = int(ev.get("frame", f_start))
                    fps = float(act.get("fps", 30.0))
                    ev_global = act_t0 + (max(0, f_ev - f_start) / fps)
                    if slice_t0 <= ev_global <= slice_t1:
                        shifted_events.append(dict(ev))
                new_act["events"] = shifted_events

            new_actions.append(new_act)

        if abs(acc_dx) > 1e-4 or abs(acc_dy) > 1e-4:
            for sp_key in ("spawn_offset", "spawn_pos"):
                sp = ent.get(sp_key)
                if isinstance(sp, dict) and "x" in sp and "y" in sp:
                    ent[sp_key] = {
                        **sp,
                        "x": round(float(sp["x"]) + acc_dx, 2),
                        "y": round(float(sp["y"]) + acc_dy, 2),
                    }
                    break
                elif isinstance(sp, (list, tuple)) and len(sp) >= 2:
                    ent[sp_key] = [round(float(sp[0]) + acc_dx, 2), round(float(sp[1]) + acc_dy, 2)]
                    break

        ent["actions"] = new_actions
        ent["t_offset"] = 0.0

    # 8. Shift camera track (always interpolate t=0.0 so replay never snaps/cuts off early flight)
    if "camera_track" in tl and tl["camera_track"]:
        orig_cam = sorted(
            [dict(kf) for kf in tl["camera_track"] if isinstance(kf, dict)],
            key=lambda k: float(k.get("t", 0.0)),
        )
        new_cam = []
        for kf in orig_cam:
            kf_t = float(kf.get("t", 0.0))
            if t_start <= kf_t <= t_end:
                nk = dict(kf)
                nk["t"] = round(kf_t - t_start, 3)
                new_cam.append(nk)

        # Interpolate start keyframe at t=0.0 if first remaining keyframe is after t=0.0
        if not new_cam or float(new_cam[0].get("t", 0.0)) > 0.01:
            pos_kfs = [k for k in orig_cam if "x" in k and "y" in k and not k.get("continuous_follow")]
            if pos_kfs:
                k_prev = pos_kfs[0]
                k_next = pos_kfs[-1]
                for idx_c in range(len(pos_kfs) - 1):
                    t0_c = float(pos_kfs[idx_c].get("t", 0.0))
                    t1_c = float(pos_kfs[idx_c + 1].get("t", 0.0))
                    if t0_c <= t_start <= t1_c:
                        k_prev, k_next = pos_kfs[idx_c], pos_kfs[idx_c + 1]
                        break
                t0_c, t1_c = float(k_prev.get("t", 0.0)), float(k_next.get("t", 0.0))
                u_c = 0.0 if t1_c <= t0_c + 1e-6 else max(0.0, min(1.0, (t_start - t0_c) / (t1_c - t0_c)))
                interp_kf = {
                    "t": 0.0,
                    "x": round(float(k_prev["x"]) + (float(k_next["x"]) - float(k_prev["x"])) * u_c, 2),
                    "y": round(float(k_prev["y"]) + (float(k_next["y"]) - float(k_prev["y"])) * u_c, 2),
                    "zoom": round(float(k_prev.get("zoom", 1.35)) + (float(k_next.get("zoom", 1.35)) - float(k_prev.get("zoom", 1.35))) * u_c, 2),
                    "ease": "linear",
                    "pin_camera": True,
                }
                new_cam.insert(0, interp_kf)

        # Front-view 9:16 corner replay: slightly wider framing so incoming cross + header + goal fit cleanly
        _rep_view = str(tl.get("view_id") or (tl.get("render") or {}).get("view_id") or "").lower()
        _rep_ar = str((tl.get("render") or {}).get("aspect_ratio") or "9:16")
        if is_corner_replay and ("front" in _rep_view or "goal_review" in _rep_view) and "9:16" in _rep_ar:
            for nk in new_cam:
                if "zoom" in nk and not nk.get("continuous_follow"):
                    nk["zoom"] = round(min(float(nk["zoom"]), 1.35), 2)
        tl["camera_track"] = new_cam

    # 9. Shift UI elements and add REPLAY overlay badge
    ui_elements = list(tl.get("ui_elements", []))
    # WP E Baustelle 4: Goal Lower-Third im Replay unterdrücken
    ui_elements = [e for e in ui_elements if e.get("sub_type") != "goal_lower_third"]
    new_ui = []
    for elem in ui_elements:
        ne = dict(elem)
        if "enable" in ne and "t" in ne["enable"]:
            def _shift_enable(m):
                op = m.group(1)
                val = float(m.group(2))
                return f"{op}(t, {max(0.0, round(val - t_start, 3))})"
            ne["enable"] = re.sub(r"(gte|lte|gt|lt)\(t,\s*([0-9.]+)\)", _shift_enable, ne["enable"])
        new_ui.append(ne)

    from pathlib import Path as _Path
    from pipeline.resolvers.ui_resolver import build_replay_badge_element

    _base_dir = _Path(__file__).resolve().parents[2]
    _ar = str((tl.get("render") or {}).get("aspect_ratio") or "9:16")
    replay_badge = build_replay_badge_element(
        assets_root=_base_dir / "assets",
        base_dir=_base_dir,
        is_portrait=("9:16" in _ar),
    )
    new_ui.append(replay_badge)
    tl["ui_elements"] = new_ui

    return tl


def trim_timeline_for_deadball_front_shot(
    timeline: dict,
    t_end: float | None = None,
) -> dict:
    """
    WP E Baustelle 3: Deadball Director Cut - Segment 1 (Front Live-Schuss).
    Rendert Anlauf, Schuss und Toreinschlag (inkl. 0.18s Micro-Shake und net_wobble)
    in front_view von 0.0s bis t_goal + 0.85s.
    """
    import copy
    tl = copy.deepcopy(timeline)

    goal_event = tl.get("render", {}).get("goal_event") or tl.get("goal_event") or {}
    t_goal = float(goal_event.get("t_goal", 0.0))
    duration_sec = float(tl.get("render", {}).get("duration_sec") or tl.get("duration", 6.0))

    if t_goal <= 0.0:
        ball_props = [p for p in tl.get("props", []) if p.get("prop_entity_id") == "ball" or "ball" in str(p.get("prop_id", "")).lower()]
        for bp in ball_props:
            for m in bp.get("mode_timeline", []):
                pm = m.get("prop_mode_id", "")
                if ("flight" in pm or "curl" in pm or "shot" in pm) and "t_end" in m:
                    t_goal = max(t_goal, float(m["t_end"]))
        if t_goal <= 0.0:
            t_goal = 2.5

    if t_end is None:
        t_end = min(duration_sec, round(t_goal + 0.85, 3))

    if t_end <= 0.5:
        t_end = min(duration_sec, 2.0)

    # 1. Update duration and render settings
    tl.setdefault("render", {})
    tl["render"]["duration_sec"] = t_end
    if "duration" in tl:
        tl["duration"] = t_end
    tl["render"]["deadball_window"] = {"t_start": 0.0, "t_end": t_end}
    tl["render"]["segment"] = "front_shot"

    # 2. Trim Props to [0.0, t_end]
    for prop in tl.get("props", []):
        modes = prop.get("mode_timeline", [])
        if not modes:
            continue
        new_modes = []
        for m in modes:
            m_t0 = float(m.get("t_start", 0.0))
            m_t1 = float(m.get("t_end", duration_sec))
            if m_t0 >= t_end:
                continue
            new_m = dict(m)
            new_m["t_end"] = min(t_end, m_t1)

            for anim_key in ("pos", "rot", "scale"):
                if anim_key in new_m and isinstance(new_m[anim_key], list):
                    new_m[anim_key] = [dict(k) for k in new_m[anim_key] if float(k.get("t", 0.0)) <= t_end + 1e-3]
            new_modes.append(new_m)
        prop["mode_timeline"] = new_modes

    # 3. Trim Entities to [0.0, t_end]
    for ent in tl.get("entities", []):
        actions = ent.get("actions", [])
        if not actions:
            continue
        t_cursor = float(ent.get("t_offset", 0.0))
        new_actions = []
        for act in actions:
            dur = float(act.get("duration_sec", 1.0))
            act_t0 = t_cursor
            act_t1 = t_cursor + dur
            t_cursor += dur

            if act_t0 >= t_end:
                continue

            slice_t1 = min(act_t1, t_end)
            new_dur = round(slice_t1 - act_t0, 3)
            if new_dur <= 0:
                continue

            new_act = dict(act)
            new_act["duration_sec"] = new_dur
            new_act["t_start"] = round(act_t0, 3)
            if "events" in new_act:
                fps = float(act.get("fps", 30.0))
                f_start = int(act.get("start_frame", 0))
                new_act["events"] = [
                    dict(ev) for ev in new_act["events"]
                    if act_t0 + (max(0, int(ev.get("frame", f_start)) - f_start) / fps) <= t_end
                ]
            new_actions.append(new_act)
        ent["actions"] = new_actions

    # 4. Trim camera track (Akt 1: kein Rück-Snap auf Striker/Celebration nach t_goal!)
    if "camera_track" in tl and tl["camera_track"]:
        act1_cam = [
            dict(kf) for kf in tl["camera_track"]
            if float(kf.get("t", 0.0)) <= t_end
            and not (float(kf.get("t", 0.0)) > t_goal and (kf.get("continuous_follow") or kf.get("target_id")))
        ]
        if act1_cam and float(act1_cam[-1].get("t", 0.0)) < t_end - 0.02 and "x" in act1_cam[-1] and "y" in act1_cam[-1]:
            hold_kf = dict(act1_cam[-1])
            hold_kf["t"] = round(t_end, 3)
            hold_kf["ease"] = "linear"
            act1_cam.append(hold_kf)
        tl["camera_track"] = act1_cam

    # 5. Suppress Lower-Third in Segment 1 (reserved for celebration in Segment 2)
    ui_elements = list(tl.get("ui_elements", []))
    tl["ui_elements"] = [e for e in ui_elements if e.get("sub_type") != "goal_lower_third"]

    return tl


def trim_timeline_for_deadball_side_celebration(
    timeline: dict,
    t_start: float | None = None,
    t_end: float | None = None,
) -> dict:
    """
    WP E Baustelle 3: Deadball Director Cut - Segment 2 (Side Close-Up Celebration).
    Trimmung auf [t_goal + 0.65s, duration], startet direkt im dynamischen 1.85x
    Celebration-Zoom auf den Torschützen inklusive der Lower-Third Tor-Bauchbinde.
    """
    import copy
    import re
    tl = copy.deepcopy(timeline)

    goal_event = tl.get("render", {}).get("goal_event") or tl.get("goal_event") or {}
    t_goal = float(goal_event.get("t_goal", 0.0))
    duration_sec = float(tl.get("render", {}).get("duration_sec") or tl.get("duration", 6.0))

    if t_goal <= 0.0:
        ball_props = [p for p in tl.get("props", []) if p.get("prop_entity_id") == "ball" or "ball" in str(p.get("prop_id", "")).lower()]
        for bp in ball_props:
            for m in bp.get("mode_timeline", []):
                pm = m.get("prop_mode_id", "")
                if ("flight" in pm or "curl" in pm or "shot" in pm) and "t_end" in m:
                    t_goal = max(t_goal, float(m["t_end"]))
        if t_goal <= 0.0:
            t_goal = 2.5

    if t_start is None:
        t_start = max(0.0, round(t_goal + 0.65, 3))

    if t_end is None:
        t_end = duration_sec

    if t_end <= t_start:
        t_end = min(duration_sec, round(t_start + 2.0, 3))

    celeb_duration = round(t_end - t_start, 3)

    # 1. Update duration and flags
    tl.setdefault("render", {})
    tl["render"]["duration_sec"] = celeb_duration
    if "duration" in tl:
        tl["duration"] = celeb_duration
    tl["render"]["deadball_window"] = {"t_start": t_start, "t_end": t_end}
    tl["render"]["is_deadball_celebration"] = True
    tl["is_deadball_celebration"] = True

    # 2. Shift goal_event so celebration is active
    if "goal_event" in tl:
        tl["goal_event"]["t_goal"] = 0.0
        tl["goal_event"]["is_goal"] = True
    if "goal_event" in tl["render"]:
        tl["render"]["goal_event"]["t_goal"] = 0.0
        tl["render"]["goal_event"]["is_goal"] = True

    # 3. Trim & shift Props
    for prop in tl.get("props", []):
        modes = prop.get("mode_timeline", [])
        if not modes:
            continue
        new_modes = []
        for m in modes:
            m_t0 = float(m.get("t_start", 0.0))
            m_t1 = float(m.get("t_end", duration_sec))
            if m_t1 <= t_start or m_t0 >= t_end:
                continue
            new_m = dict(m)
            new_m["t_start"] = max(0.0, round(m_t0 - t_start, 3))
            new_m["t_end"] = min(celeb_duration, round(m_t1 - t_start, 3))

            cut_local = max(0.0, t_start - m_t0)
            end_local = min(m_t1, t_end) - m_t0
            anim_dict = new_m.get("anim") if isinstance(new_m.get("anim"), dict) else None
            if anim_dict is not None:
                anim_dict = dict(anim_dict)
                new_m["anim"] = anim_dict
            target_anim_holder = anim_dict if anim_dict is not None else new_m

            def _interp_anim_kf(kfs: list, t_q: float) -> dict:
                if len(kfs) == 1:
                    return dict(kfs[0])
                if t_q <= float(kfs[0].get("t", 0.0)):
                    return dict(kfs[0])
                for idx_k in range(len(kfs) - 1):
                    k0, k1 = kfs[idx_k], kfs[idx_k + 1]
                    t0_k, t1_k = float(k0.get("t", 0.0)), float(k1.get("t", 0.0))
                    if t_q <= t1_k:
                        alpha_k = (t_q - t0_k) / max(1e-6, t1_k - t0_k)
                        out_k = {"t": round(t_q - cut_local, 4)}
                        for fld in ("x", "y", "ground_y", "s", "r"):
                            if fld in k0 and fld in k1:
                                out_k[fld] = round(float(k0[fld]) + (float(k1[fld]) - float(k0[fld])) * alpha_k, 4)
                        return out_k
                return dict(kfs[-1])

            for anim_key in ("pos", "rot", "scale"):
                kfs_raw = target_anim_holder.get(anim_key)
                if not isinstance(kfs_raw, list) or not kfs_raw:
                    continue
                kfs_sorted = sorted([k for k in kfs_raw if isinstance(k, dict)], key=lambda k: float(k.get("t", 0.0)))
                if cut_local > 1e-4 or end_local < (m_t1 - m_t0) - 1e-4:
                    shifted_kfs = []
                    k_start = _interp_anim_kf(kfs_sorted, cut_local)
                    k_start["t"] = 0.0
                    shifted_kfs.append(k_start)
                    for k in kfs_sorted:
                        k_t = float(k.get("t", 0.0))
                        if cut_local + 1e-4 < k_t < end_local - 1e-4:
                            nk = dict(k)
                            nk["t"] = round(k_t - cut_local, 4)
                            shifted_kfs.append(nk)
                    k_end = _interp_anim_kf(kfs_sorted, end_local)
                    k_end["t"] = round(max(0.01, end_local - cut_local), 4)
                    shifted_kfs.append(k_end)
                    target_anim_holder[anim_key] = shifted_kfs
            new_modes.append(new_m)
        prop["mode_timeline"] = new_modes

    # 4. Trim & shift Entities (inkl. Positions-Fortschreibung & Frame-Wrap fuer Loop-Actions)
    _LOOP_ACTION_IDS = {
        "idle", "gk_idle", "jog", "fast_run", "run", "jockey_defend",
        "walk", "trot", "backpedal",
    }

    def _eval_route_delta_at_celeb(route_pts: list, t_local: float) -> tuple[float, float]:
        if not route_pts or not isinstance(route_pts, list):
            return 0.0, 0.0
        pts = sorted(
            [(float(p.get("t", 0.0)), float(p.get("x", 0.0)), float(p.get("y", 0.0))) for p in route_pts if isinstance(p, dict)],
            key=lambda item: item[0],
        )
        if not pts:
            return 0.0, 0.0
        if t_local <= pts[0][0]:
            return pts[0][1], pts[0][2]
        for i in range(len(pts) - 1):
            t0, x0, y0 = pts[i]
            t1, x1, y1 = pts[i + 1]
            if t_local <= t1:
                dt = t1 - t0
                if dt <= 1e-9:
                    return x1, y1
                alpha = max(0.0, min(1.0, (t_local - t0) / dt))
                return x0 + (x1 - x0) * alpha, y0 + (y1 - y0) * alpha
        return pts[-1][1], pts[-1][2]

    def _resolve_action_bounds_celeb(act_dict: dict) -> tuple[int, int]:
        cfg = act_dict.get("action_cfg") or {}
        timing = cfg.get("timing") or {}
        if timing.get("frame_start") is not None and timing.get("frame_end") is not None:
            return int(timing["frame_start"]), int(timing["frame_end"])
        aid = str(act_dict.get("action_id", "")).strip()
        if aid:
            try:
                from pipeline.core.action_library import get_action_render_trim
                return get_action_render_trim(aid)
            except Exception:
                pass
        return 1, 0

    for ent in tl.get("entities", []):
        actions = ent.get("actions", [])
        if not actions:
            continue
        t_cursor = float(ent.get("t_offset", 0.0))
        new_actions = []
        acc_dx = 0.0
        acc_dy = 0.0
        for act in actions:
            dur = float(act.get("duration_sec", 1.0))
            act_t0 = t_cursor
            act_t1 = t_cursor + dur
            t_cursor += dur

            route_key = "routes" if isinstance(act.get("routes"), list) else ("route" if isinstance(act.get("route"), list) else None)
            route_pts = act.get(route_key) if route_key else None

            if act_t1 <= t_start:
                if route_pts:
                    ddx, ddy = _eval_route_delta_at_celeb(route_pts, dur)
                    acc_dx += ddx
                    acc_dy += ddy
                continue

            if act_t0 >= t_end:
                continue

            slice_t0 = max(act_t0, t_start)
            slice_t1 = min(act_t1, t_end)
            new_dur = round(slice_t1 - slice_t0, 3)

            new_act = dict(act)
            new_act["duration_sec"] = new_dur
            new_act["t_start"] = round(slice_t0 - t_start, 3)

            cut_start = slice_t0 - act_t0
            if cut_start > 0.001 and not act.get("freeze"):
                fps = float(act.get("fps", 30.0))
                f_min, f_max = _resolve_action_bounds_celeb(act)
                raw_old_start = act.get("start_frame")
                old_start_frame = int(raw_old_start) if raw_old_start is not None else f_min
                if old_start_frame < f_min:
                    old_start_frame = f_min
                cand_frame = old_start_frame + int(round(cut_start * fps))
                aid_lower = str(act.get("action_id", "")).strip().lower()
                is_loop_act = bool(act.get("loop", act.get("loop_allowed", False))) or (aid_lower in _LOOP_ACTION_IDS)
                if f_max >= f_min and f_max > 0:
                    if is_loop_act:
                        f_span = max(1, f_max - f_min + 1)
                        new_act["start_frame"] = f_min + ((cand_frame - f_min) % f_span)
                    else:
                        new_act["start_frame"] = min(f_max, cand_frame)
                else:
                    new_act["start_frame"] = cand_frame

                if route_pts:
                    dx_cut, dy_cut = _eval_route_delta_at_celeb(route_pts, cut_start)
                    acc_dx += dx_cut
                    acc_dy += dy_cut
                    shifted_route = [{"t": 0.0, "x": 0.0, "y": 0.0}]
                    for p in route_pts:
                        if not isinstance(p, dict):
                            continue
                        pt = float(p.get("t", 0.0))
                        if pt > cut_start + 1e-4:
                            shifted_route.append({
                                **p,
                                "t": round(pt - cut_start, 4),
                                "x": round(float(p.get("x", 0.0)) - dx_cut, 2),
                                "y": round(float(p.get("y", 0.0)) - dy_cut, 2),
                            })
                    if len(shifted_route) == 1:
                        dx_end, dy_end = _eval_route_delta_at_celeb(route_pts, min(dur, cut_start + new_dur))
                        shifted_route.append({
                            "t": round(new_dur, 4),
                            "x": round(dx_end - dx_cut, 2),
                            "y": round(dy_end - dy_cut, 2),
                        })
                    new_act[route_key] = shifted_route

            if "events" in new_act:
                shifted_events = []
                for ev in new_act["events"]:
                    f_start = int(act.get("start_frame", 0))
                    f_ev = int(ev.get("frame", f_start))
                    fps = float(act.get("fps", 30.0))
                    ev_global = act_t0 + (max(0, f_ev - f_start) / fps)
                    if slice_t0 <= ev_global <= slice_t1:
                        shifted_events.append(dict(ev))
                new_act["events"] = shifted_events

            new_actions.append(new_act)

        if abs(acc_dx) > 1e-4 or abs(acc_dy) > 1e-4:
            for sp_key in ("spawn_offset", "spawn_pos"):
                sp = ent.get(sp_key)
                if isinstance(sp, dict) and "x" in sp and "y" in sp:
                    ent[sp_key] = {
                        **sp,
                        "x": round(float(sp["x"]) + acc_dx, 2),
                        "y": round(float(sp["y"]) + acc_dy, 2),
                    }
                    break
                elif isinstance(sp, (list, tuple)) and len(sp) >= 2:
                    ent[sp_key] = [round(float(sp[0]) + acc_dx, 2), round(float(sp[1]) + acc_dy, 2)]
                    break

        ent["actions"] = new_actions
        ent["t_offset"] = 0.0

    # 5. Clear old camera track so _apply_side_view_celebration_zoom sets up the immediate 1.85x celebration zoom
    tl["camera_track"] = []

    # 6. Shift UI elements:
    #    - Kontinuierliche Spieluhr (Basis-Sekunden + t_start, damit die Uhr nicht auf 45:00 zurueckspringt!)
    #    - Goal Lower-Third startet direkt nach dem Cut (t_start=0.0, enable=between(t, 0.0, lt_end))
    #    - Abgelaufene Goal-Flashes vor dem Cut entfernen
    ui_elements = list(tl.get("ui_elements", []))
    new_ui = []
    lt_end = round(min(celeb_duration, 3.5), 3)
    clock_shift = round(max(0.0, t_start - 0.2), 3)

    for elem in ui_elements:
        ne = dict(elem)
        sub_type = ne.get("sub_type", "")

        if sub_type == "goal_lower_third":
            ne["t_start"] = 0.0
            ne["t_end"] = lt_end
            ne["enable"] = f"between(t, 0.0, {lt_end})"
            new_ui.append(ne)
            continue

        if sub_type == "creator_goal_flash":
            # Goal-Flash gehoert zum Toreinschlag in Segment 1; im Jubel-Cut nur behalten wenn noch aktiv
            gf_t0 = float(ne.get("t_start", 0.0))
            if gf_t0 + 1.5 <= t_start:
                continue
            ne["t_start"] = max(0.0, round(gf_t0 - t_start, 3))

        if sub_type == "creator_clock" and isinstance(ne.get("text"), str) and clock_shift > 0.0:
            def _shift_clock_base(m):
                base_val = float(m.group(1))
                shifted = round(base_val + clock_shift, 3)
                if abs(shifted - round(shifted)) < 1e-3:
                    return f"{int(round(shifted))}+t"
                return f"{shifted}+t"
            ne["text"] = re.sub(r"(\d+(?:\.\d+)?)\+t", _shift_clock_base, ne["text"])

        if "enable" in ne and "t" in ne["enable"]:
            def _shift_enable(m):
                op = m.group(1)
                val = float(m.group(2))
                return f"{op}(t, {max(0.0, round(val - t_start, 3))})"
            ne["enable"] = re.sub(r"(gte|lte|gt|lt)\(t,\s*([0-9.]+)\)", _shift_enable, ne["enable"])
            def _shift_between(m):
                v0 = max(0.0, round(float(m.group(1)) - t_start, 3))
                v1 = max(0.0, round(float(m.group(2)) - t_start, 3))
                return f"between(t,{v0},{v1})"
            ne["enable"] = re.sub(r"between\(t,\s*([0-9.]+)\s*,\s*([0-9.]+)\)", _shift_between, ne["enable"])
        new_ui.append(ne)

    tl["ui_elements"] = new_ui

    return tl
