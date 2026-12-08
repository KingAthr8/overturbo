"""
engine/scripts/generate_previews.py

Generiert 1-Frame Vorschau-Bilder (preview_pose) für Spieler-Charaktere:
1. Im jeweiligen Spielerordner:
   overturbo/assets/actions/<club_id>/preview/<player_id>/
       - CAM_front.png
       - CAM_back.png
       - CAM_side_left.png
       - CAM_side_right.png
       - CAM_head.png
2. Im Haupt-Preview-Ordner des Vereins:
   overturbo/assets/actions/<club_id>/preview/<player_id>.png
   (Zoomed-in frontale Porträtaufnahme von Kopf & Haaren via CAM_head).

Garantiert 100% echte, valide PNG-Dateien (mit automatischer Konvertierung via Pillow,
falls Zwischenframes als WebP gerendert wurden).
"""

import os
import sys
import json
import shutil
import argparse
import subprocess
import functools
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont

# Ensure all prints flush immediately and terminal handles UTF-8 safely
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

print = functools.partial(print, flush=True)

# ensure project root in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "engine") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "engine"))

from config.path_resolver import load_paths_config

FULL_BODY_CAMERAS = [
    "CAM_front",
    "CAM_back",
    "CAM_side_left",
    "CAM_side_right",
    "CAM_front_left",
    "CAM_front_right",
    "CAM_back_left",
    "CAM_back_right",
]
HEAD_CAMERA = "CAM_head"
DEFAULT_CAMERAS = FULL_BODY_CAMERAS + [HEAD_CAMERA]

KNOWN_CLUB_NAMES = {
    "werder_bremen": "SV Werder Bremen",
    "vfb_stuttgart": "VfB Stuttgart",
    "germany": "Deutschland",
    "portugal": "Portugal",
    "referee": "Schiedsrichter",
}


def is_valid_png_file(path: Path) -> bool:
    """Prüft, ob eine Datei existiert und einen validen PNG-Header besitzt."""
    if not path.is_file() or path.stat().st_size < 32:
        return False
    try:
        with open(path, "rb") as f:
            return f.read(8) == b"\x89PNG\r\n\x1a\n"
    except Exception:
        return False


def save_preview_png(src: Path, dst: Path):
    """
    Speichert das Quellbild als 100% valides PNG unter dst.
    Falls das Quellbild WebP ist (oder fehlerhaft als .png benannt war),
    wird es via PIL sauber in ein echtes PNG konvertiert.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(src, "rb") as f:
            header = f.read(12)
        if header[:8] == b"\x89PNG\r\n\x1a\n":
            shutil.copy2(src, dst)
        else:
            with Image.open(src) as img:
                img.save(dst, format="PNG")
    except Exception as e:
        print(f"   [ERROR] Fehler beim Speichern von {dst.name}: {e}")


def resolve_preview_kit_id(player_cfg: Dict, kit_mode: str = "auto") -> str:
    """
    Loest das Trikot-Kit fuer die Spieler-Vorschau auf:
      - `kit_mode == 'home_plus_gk'`: Feldspieler -> `home`, Torhueter -> `gk_home`
      - `kit_mode == 'away_plus_gk'`: Feldspieler -> `away`, Torhueter -> `gk_away`
      - `kit_mode == 'auto'`: respektiert `player_cfg['kit_id']` (Default `home`) und mappt GK automatisch.
    """
    cfg = player_cfg or {}
    raw_role = str(cfg.get("role") or cfg.get("position") or "").strip().lower()
    is_keeper = raw_role in ("keeper", "goalkeeper", "gk", "tw", "torwart")
    mode = str(kit_mode or "auto").strip().lower()

    if mode == "home_plus_gk":
        return "gk_home" if is_keeper else "home"
    if mode == "away_plus_gk":
        return "gk_away" if is_keeper else "away"

    kit_id = str(cfg.get("kit_id") or "home").strip().lower()
    if is_keeper:
        if kit_id in ("home", "default"):
            return "gk_home"
        if kit_id == "away":
            return "gk_away"
    return kit_id


def filter_matched_players_by_tier(matched_players: List[Tuple], tier_filter: Optional[str]) -> List[Tuple]:
    """Filtert `(player_id, club_id, player_cfg, player_file)`-Tupel nach `render_tier` (z.B. `core_15`)."""
    norm_tier = str(tier_filter or "").strip().lower()
    if not norm_tier or norm_tier == "all":
        return list(matched_players)
    return [
        item for item in matched_players
        if str((item[2] or {}).get("render_tier") or "").strip().lower() == norm_tier
    ]


def _parse_hex_rgba(hex_str: Optional[str], fallback: Tuple[int, int, int, int] = (128, 128, 128, 255)) -> Tuple[int, int, int, int]:
    """Parses a CSS hex color (`#RRGGBB` or `RRGGBB`) safely to an RGBA tuple."""
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)
        except ValueError:
            pass
    elif len(s) == 3:
        try:
            return (int(s[0] * 2, 16), int(s[1] * 2, 16), int(s[2] * 2, 16), 255)
        except ValueError:
            pass
    return fallback


def build_preview_contact_sheet(
    club_id: str,
    club_players: List[Tuple[str, Dict]],
    club_preview_dir: Path,
    kit_mode: str = "home_plus_gk",
    output_name: str = "_preview_core15.png",
    face_mode: str = "stylized",
    club_display_name: Optional[str] = None,
) -> Optional[Path]:
    """
    Erzeugt ein kompaktes 5-Spalten-Kontaktraster (`_preview_core15.png`) im dunklen
    Squad-Scout-Stil unter `assets/actions[_stylized]/<club_id>/preview/_preview_core15.png`.
    """
    if not club_players:
        return None

    club_preview_dir.mkdir(parents=True, exist_ok=True)
    cols = min(5, max(1, len(club_players)))
    rows = (len(club_players) + cols - 1) // cols
    cell_w, cell_h = 300, 382
    margin = 24
    hdr_h = 84
    canvas = Image.new("RGBA", (cols * cell_w + margin * 2, rows * cell_h + hdr_h + margin), (18, 21, 27, 255))
    draw = ImageDraw.Draw(canvas)

    from config.path_resolver import load_ui_font

    archetypes_map: Dict[str, Dict] = {}
    boot_colors_map: Dict[str, Dict] = {}
    try:
        from engine.blender_core.appearance_config import load_boot_colors, load_face_archetypes, normalize_archetype_id

        archetypes_map = (load_face_archetypes(project_root=BASE_DIR) or {}).get("archetypes") or {}
        raw_boots = (load_boot_colors(project_root=BASE_DIR) or {}).get("colors")
        if isinstance(raw_boots, dict):
            boot_colors_map = {str(k).lower(): v for k, v in raw_boots.items() if isinstance(v, dict)}
        elif isinstance(raw_boots, list):
            boot_colors_map = {
                str(c.get("id") or "").strip().lower(): c
                for c in raw_boots
                if isinstance(c, dict) and c.get("id")
            }
    except Exception:
        normalize_archetype_id = lambda x: str(x or "").strip().lower()  # type: ignore[assignment]

    font_title = load_ui_font(26, project_root=BASE_DIR)
    font_sub = load_ui_font(14, project_root=BASE_DIR)
    font_name = load_ui_font(16, project_root=BASE_DIR)
    font_accent = load_ui_font(12, project_root=BASE_DIR)
    font_meta = load_ui_font(11, project_root=BASE_DIR)

    gk_cnt = sum(
        1 for _, pcfg in club_players
        if str(pcfg.get("role") or pcfg.get("position") or "").strip().lower() in ("keeper", "goalkeeper", "gk", "tw", "torwart")
    )
    disp_title = (club_display_name or KNOWN_CLUB_NAMES.get(club_id) or club_id.replace("_", " ")).upper()
    draw.text(
        (margin, 16),
        f"OVERTURBO SQUAD PREVIEW -- {disp_title}",
        fill=(245, 248, 252, 255),
        font=font_title,
    )
    draw.text(
        (margin, 50),
        f"3D Stylized Preview ({len(club_players)} Spieler, {gk_cnt} GK) | Kit-Mode: {kit_mode} | Face-Mode: {face_mode}",
        fill=(148, 163, 184, 255),
        font=font_sub,
    )

    for idx, (pid, pcfg) in enumerate(club_players):
        r, c = idx // cols, idx % cols
        x0 = margin + c * cell_w
        y0 = hdr_h + r * cell_h

        draw.rounded_rectangle(
            (x0 + 6, y0 + 6, x0 + cell_w - 6, y0 + cell_h - 6),
            radius=10,
            fill=(26, 30, 38, 255),
            outline=(48, 56, 70, 255),
            width=1,
        )

        # Primaer CAM_head Portraet, Fallback CAM_front / CAM_front_left
        img_candidates = [
            club_preview_dir / f"{pid}.png",
            club_preview_dir / pid / "CAM_head.png",
            club_preview_dir / pid / "CAM_front.png",
            club_preview_dir / pid / "CAM_front_left.png",
        ]
        img_src = next((p for p in img_candidates if is_valid_png_file(p)), None)
        if img_src is not None:
            try:
                with Image.open(img_src) as im:
                    rgba = im.convert("RGBA")
                    rgba.thumbnail((250, 250), Image.Resampling.LANCZOS)
                    px = x0 + (cell_w - rgba.width) // 2
                    py = y0 + 18 + (250 - rgba.height) // 2
                    canvas.alpha_composite(rgba, (px, py))
            except Exception:
                pass
        else:
            draw.text((x0 + 96, y0 + 135), "NO PREVIEW", fill=(180, 90, 90, 255), font=font_accent)

        # Top-right kit badge pill
        eff_kit = resolve_preview_kit_id(pcfg, kit_mode=kit_mode)
        kit_upper = eff_kit.upper()
        pill_map = {
            "HOME": (16, 185, 129, 255),
            "GK_HOME": (245, 158, 11, 255),
            "AWAY": (56, 189, 248, 255),
            "GK_AWAY": (132, 204, 22, 255),
        }
        pill_col = pill_map.get(kit_upper, (148, 163, 184, 255))
        pill_w = max(58, len(kit_upper) * 8 + 16)
        pill_x1 = x0 + cell_w - 16
        pill_x0 = pill_x1 - pill_w
        draw.rounded_rectangle((pill_x0, y0 + 14, pill_x1, y0 + 34), radius=6, fill=pill_col)
        draw.text((pill_x0 + 8, y0 + 18), kit_upper, fill=(12, 16, 22, 255), font=font_meta)

        # Bold white uppercase player name + number
        num = pcfg.get("number", "-")
        raw_name = str(pcfg.get("name") or pcfg.get("display_name") or pid.replace("_", " ")).strip().upper()
        title_str = f"#{num} {raw_name}" if str(num) not in ("", "-", "None") else raw_name
        draw.text((x0 + 16, y0 + 278), title_str[:22], fill=(248, 250, 252, 255), font=font_name)

        # Cyan accent metadata line
        height_cm = pcfg.get("height_cm", "-")
        hair_d = pcfg.get("hair") if isinstance(pcfg.get("hair"), dict) else {}
        h_type = hair_d.get("type") or "-"
        b_type = pcfg.get("body_type") or "standard"
        arch_id = normalize_archetype_id(pcfg.get("face_archetype")) or "-"
        accent_line = f"{height_cm} cm | {h_type} | {b_type} | {arch_id}"
        draw.text((x0 + 16, y0 + 302), accent_line, fill=(56, 189, 248, 255), font=font_accent)

        # Bottom swatch row: Skin | Hair | Boot
        arch_entry = archetypes_map.get(arch_id) if isinstance(archetypes_map, dict) else None
        raw_skin_hex = (
            str(arch_entry.get("skin_hex")).strip()
            if (face_mode == "stylized" and isinstance(arch_entry, dict) and arch_entry.get("skin_hex"))
            else str((pcfg.get("skin") or {}).get("tint_hex") or "#D8B29C").strip()
        )
        raw_hair_hex = str(hair_d.get("tint_hex") or "#1A1A1A").strip()
        boot_id = str(pcfg.get("boot_color") or "").strip().lower()
        boot_entry = boot_colors_map.get(boot_id) if isinstance(boot_colors_map, dict) else None
        raw_boot_hex = (
            str(boot_entry.get("hex")).strip()
            if (isinstance(boot_entry, dict) and boot_entry.get("hex"))
            else str((pcfg.get("shoes") or {}).get("tint_hex") or "#14161A").strip()
        )

        # Row 1 of swatches: Skin & Hair
        sw_y1 = y0 + 326
        draw.rectangle((x0 + 16, sw_y1, x0 + 27, sw_y1 + 11), fill=_parse_hex_rgba(raw_skin_hex), outline=(90, 102, 122, 255))
        draw.text((x0 + 32, sw_y1 - 1), f"Skin {raw_skin_hex.upper()}", fill=(160, 175, 195, 255), font=font_meta)

        draw.rectangle((x0 + 150, sw_y1, x0 + 161, sw_y1 + 11), fill=_parse_hex_rgba(raw_hair_hex), outline=(90, 102, 122, 255))
        draw.text((x0 + 166, sw_y1 - 1), f"Hair {raw_hair_hex.upper()}", fill=(160, 175, 195, 255), font=font_meta)

        # Row 2 of swatches: Boot color
        sw_y2 = y0 + 346
        draw.rectangle((x0 + 16, sw_y2, x0 + 27, sw_y2 + 11), fill=_parse_hex_rgba(raw_boot_hex), outline=(90, 102, 122, 255))
        boot_label = boot_id or raw_boot_hex.upper()
        draw.text((x0 + 32, sw_y2 - 1), f"Boot: {boot_label} ({raw_boot_hex.upper()})", fill=(140, 155, 175, 255), font=font_meta)

    out_path = club_preview_dir / output_name
    canvas.save(out_path, "PNG")
    print(f"   [GRID] Core-15 Kontaktraster gespeichert: {out_path}")
    return out_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generiert 1-Frame Spieler-Vorschauen in assets/actions/<club>/preview/"
    )
    parser.add_argument(
        "--league",
        type=str,
        default="bundesliga",
        help="Liga-Ordner unter leagues/ (z.B. bundesliga oder 'all')",
    )
    parser.add_argument(
        "--club",
        type=str,
        default=None,
        help="Filtert nach Club (z.B. werder_bremen, vfb_stuttgart oder 'all')",
    )
    parser.add_argument(
        "--all-clubs",
        action="store_true",
        help="Rendert alle verfuegbaren Clubs ohne interaktive Abfrage",
    )
    parser.add_argument(
        "--player",
        type=str,
        default=None,
        help="Filtert nach bestimmtem Spieler (z.B. topp, undav)",
    )
    parser.add_argument(
        "--tier",
        type=str,
        default=None,
        help="Filtert strikt nach render_tier (z.B. 'core_15') und erzeugt _preview_core15.png",
    )
    parser.add_argument(
        "--kit-mode",
        type=str,
        default="auto",
        choices=["auto", "home_plus_gk", "away_plus_gk"],
        help="Kit-Regel pro Rolle: 'home_plus_gk' (outfield->home, gk->gk_home), 'away_plus_gk', oder 'auto'",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        default=DEFAULT_CAMERAS,
        help="Kamera-Perspektiven (Standard: 8 Ring-Kameras + CAM_head)",
    )
    parser.add_argument(
        "--all-views",
        action="store_true",
        help="Rendert alle 9 Standardkameras (8 Ring-Kameras + CAM_head)",
    )
    parser.add_argument(
        "--face-mode",
        type=str,
        default="photo",
        choices=["photo", "stylized"],
        help="Gesichts- & Dual-Cache-Modus: 'photo' (assets/actions, Default) oder 'stylized' (assets/actions_stylized)",
    )
    parser.add_argument(
        "--gpu-backend",
        type=str,
        default="auto",
        choices=["auto", "opengl", "vulkan"],
        help="Blender GPU-Backend (z.B. 'opengl' auf Colab L4)",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Erzwingt Neu-Rendering bestehender Previews",
    )
    return parser.parse_args()


def scan_clubs_and_players(
    players_dir: Path,
    clubs_dir: Path,
    leagues_dir: Optional[Path] = None,
    target_league: Optional[str] = "bundesliga",
) -> Dict[str, dict]:
    """
    Liest alle Vereine und deren zugeordnete Spieler aus.
    Unterstuetzt primaer die kompakte Struktur unter leagues/<league>/<club>/,
    mit transparentem Fallback auf config/clubs/ und config/players/.
    """
    clubs_data = {}

    # 1. Primaer aus leagues/ einlesen
    eff_leagues = leagues_dir or (BASE_DIR / "leagues")
    if eff_leagues.exists():
        leagues_to_scan = []
        if target_league and target_league.lower() != "all":
            leagues_to_scan = [eff_leagues / target_league.lower()]
        else:
            leagues_to_scan = [d for d in eff_leagues.iterdir() if d.is_dir() and not d.name.startswith(".")]

        for l_dir in leagues_to_scan:
            if not l_dir.exists():
                continue
            for c_dir in l_dir.iterdir():
                if not c_dir.is_dir() or c_dir.name.startswith("."):
                    continue
                cid = c_dir.name
                club_cfg_file = c_dir / "configs" / "club.json"
                dname = KNOWN_CLUB_NAMES.get(cid, cid.replace("_", " ").title())
                if club_cfg_file.exists():
                    try:
                        c_data = json.loads(club_cfg_file.read_text(encoding="utf-8"))
                        cid = c_data.get("club_id", cid)
                        dname = c_data.get("display_name") or dname
                    except Exception:
                        pass

                if cid not in clubs_data:
                    clubs_data[cid] = {"display_name": dname, "players": []}

                players_sub = c_dir / "configs" / "players"
                if players_sub.exists():
                    for pf in sorted(players_sub.glob("*.json")):
                        try:
                            p_cfg = json.loads(pf.read_text(encoding="utf-8"))
                            p_name = pf.stem
                            existing_names = {p[0] for p in clubs_data[cid]["players"]}
                            if p_name not in existing_names:
                                clubs_data[cid]["players"].append((p_name, p_cfg, pf))
                        except Exception:
                            pass

    # 2. Ergaenzend / Fallback aus config/clubs/ und config/players/
    if clubs_dir.exists():
        for f in clubs_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                cid = data.get("club_id", f.stem)
                dname = data.get("display_name") or KNOWN_CLUB_NAMES.get(cid) or cid.replace("_", " ").title()
                if cid not in clubs_data:
                    clubs_data[cid] = {"display_name": dname, "players": []}
            except Exception:
                pass

    if players_dir.exists():
        for pf in players_dir.rglob("*.json"):
            if pf.name.startswith(".") or ".archive" in str(pf) or "_template" in pf.name:
                continue
            try:
                p_cfg = json.loads(pf.read_text(encoding="utf-8"))
            except Exception:
                continue

            p_name = pf.stem
            p_club = p_cfg.get("club_id") or pf.parent.name
            if p_club == "players":
                p_club = "other"

            if p_club not in clubs_data:
                dname = KNOWN_CLUB_NAMES.get(p_club, p_club.replace("_", " ").title())
                clubs_data[p_club] = {"display_name": dname, "players": []}

            existing_pnames = {p[0] for p in clubs_data[p_club]["players"]}
            if p_name not in existing_pnames:
                clubs_data[p_club]["players"].append((p_name, p_cfg, pf))

    return clubs_data


def prompt_club_selection(clubs_data: Dict[str, dict]) -> Optional[str]:
    """
    Praesentiert ein interaktives Auswahl-Menue fuer die verfuegbaren Vereine.
    Gibt die gewaehlte club_id zurueck, 'all' fuer alle Vereine, oder None bei Abbruch.
    """
    sorted_clubs = sorted(
        [item for item in clubs_data.items() if len(item[1]["players"]) > 0],
        key=lambda x: (-len(x[1]["players"]), x[0]),
    )
    total_players = sum(len(c[1]["players"]) for c in sorted_clubs)

    if not sys.stdin.isatty():
        try:
            line = sys.stdin.readline().strip()
            if line:
                raw = line
            else:
                print("[INFO] Nicht-interaktiver Modus ohne Eingabe: Verwende alle Vereine.")
                return "all"
        except Exception:
            return "all"
    else:
        raw = None

    print("\n==================================================")
    print("[PREVIEW] Verfuegbare Vereine zur Auswahl:")
    print("==================================================")
    indexed_clubs = {}
    for idx, (cid, info) in enumerate(sorted_clubs, start=1):
        indexed_clubs[str(idx)] = cid
        p_count = len(info["players"])
        print(f"  [{idx}] {info['display_name']} ({cid}) - {p_count} Spieler")
    print("  --------------------------------------------------")
    print(f"  [A] Alle Vereine ({total_players} Spieler)")
    print("  [Q] Abbrechen")
    print("==================================================")

    while True:
        if raw is None:
            try:
                raw = input(f"Auswahl [1-{len(sorted_clubs)}, A, Q] (Standard: A): ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[INFO] Abgebrochen.")
                return None

        choice = raw.lower()
        if choice in ("", "a", "all", "alle"):
            print("[OK] Alle Vereine ausgewaehlt.")
            return "all"
        if choice in ("q", "quit", "exit", "cancel"):
            print("[INFO] Generierung abgebrochen.")
            return None

        if choice in indexed_clubs:
            selected = indexed_clubs[choice]
            print(f"[OK] Ausgewaehlt: {clubs_data[selected]['display_name']} ({selected})")
            return selected

        matched_cid = None
        for cid, info in sorted_clubs:
            if choice == cid.lower() or choice in cid.lower() or choice in info["display_name"].lower():
                matched_cid = cid
                break
        if matched_cid:
            print(f"[OK] Ausgewaehlt: {clubs_data[matched_cid]['display_name']} ({matched_cid})")
            return matched_cid

        print(f"[WARN] Ungueltige Eingabe '{raw}'. Bitte Zahl 1-{len(sorted_clubs)}, 'A' oder 'Q' eingeben.")
        raw = None


def main():
    args = parse_args()
    paths_json = BASE_DIR / "config" / "paths_config.json"
    paths = load_paths_config(paths_json, face_mode=args.face_mode)

    blender_exe = paths["blender_exe"]
    blend_file = paths["blend_files"]["action"]
    run_job_py = Path(paths["engine_run_py"])
    scene_map = Path(paths["scene_map_json"])

    actions_output_dir = Path(paths.get("actions_output_dir", BASE_DIR / "assets" / "actions"))
    actions_output_dir.mkdir(parents=True, exist_ok=True)

    players_dir = Path(paths["players_dir"])
    clubs_dir = BASE_DIR / "config" / "clubs"
    temp_jobs = Path(paths["jobs_root"]) / "temp_previews"
    temp_jobs.mkdir(parents=True, exist_ok=True)

    views = DEFAULT_CAMERAS if args.all_views else args.views

    # 1. Vereine und Spieler scannen (leagues/ bevorzugt)
    clubs_data = scan_clubs_and_players(
        players_dir=players_dir,
        clubs_dir=clubs_dir,
        leagues_dir=BASE_DIR / "leagues",
        target_league=args.league
    )

    # 2. Club-Auswahl treffen
    if args.club:
        if args.club.lower() in ("all", "alle"):
            selected_club = "all"
        else:
            selected_club = args.club.lower()
    elif args.all_clubs:
        selected_club = "all"
    elif args.player:
        matching = [
            cid for cid, info in clubs_data.items()
            if any(p[0].lower() == args.player.lower() for p in info["players"])
        ]
        if len(matching) == 1:
            selected_club = matching[0]
            print(f"[INFO] Spieler '{args.player}' eindeutig gefunden in: {clubs_data[selected_club]['display_name']} ({selected_club})")
        else:
            selected_club = prompt_club_selection(clubs_data)
            if selected_club is None:
                return
    else:
        selected_club = prompt_club_selection(clubs_data)
        if selected_club is None:
            return

    # 3. Passende Spieler filtern
    matched_players = []
    for cid, info in clubs_data.items():
        if selected_club != "all" and cid.lower() != selected_club.lower():
            continue
        for p_name, p_cfg, p_path in info["players"]:
            if args.player and p_name.lower() != args.player.lower():
                continue
            matched_players.append((p_name, cid, p_cfg, p_path))

    if args.tier:
        matched_players = filter_matched_players_by_tier(matched_players, args.tier)

    club_label = "Alle" if selected_club == "all" else clubs_data.get(selected_club, {}).get("display_name", selected_club)

    print("\n==================================================")
    print("[PREVIEW] Overturbo Preview Generator")
    print(f"   Ablageverzeichnis: {actions_output_dir.relative_to(BASE_DIR)}")
    print(f"   Kameras:           {', '.join(views)}")
    print(f"   Verein:            {club_label} ({selected_club})")
    print(f"   Player-Filter:     {args.player or 'Alle'}")
    if args.tier:
        print(f"   Render-Tier:       {args.tier}")
    print(f"   Kit-Mode:          {args.kit_mode}")
    print(f"   Face-Mode:         {args.face_mode}")
    print(f"   Force Render:      {args.force}")
    print(f"   Gefundene Spieler: {len(matched_players)}")
    print("==================================================")

    if not matched_players:
        print(f"[WARN] Keine passenden Spieler gefunden!")
        return

    success_count = 0
    skip_count = 0
    error_count = 0

    for player_id, club_id, player_cfg, player_file in matched_players:
        # SSOT Vorschau-Ordner unter assets/actions/<club_id>/preview/
        if club_id:
            club_preview_dir = actions_output_dir / club_id / "preview"
        else:
            club_preview_dir = actions_output_dir / "preview"

        player_sub_dir = club_preview_dir / player_id
        club_preview_dir.mkdir(parents=True, exist_ok=True)
        player_sub_dir.mkdir(parents=True, exist_ok=True)

        # Pruefe, ob alle angeforderten Kameras im Spielerordner existieren
        all_exist = True
        for cam in views:
            sub_file = player_sub_dir / f"{cam}.png"
            if not is_valid_png_file(sub_file):
                all_exist = False
                break

        # Falls CAM_head gerendert wird, muss auch das frontale Portraet im Hauptordner existieren
        if HEAD_CAMERA in views:
            main_portrait = club_preview_dir / f"{player_id}.png"
            if not is_valid_png_file(main_portrait):
                all_exist = False

        if all_exist and not args.force:
            print(f"   [SKIP] Previews fuer {player_id} ({club_id}) existieren bereits ({len(views)} Kameras).")
            skip_count += 1
            continue

        print(f"   [RENDER] Generiere Preview fuer {player_id} ({', '.join(views)})...")

        kit_id = resolve_preview_kit_id(player_cfg, kit_mode=args.kit_mode)

        job_data = {
            "job_type": "action",
            "player_id": player_id,
            "club_id": club_id,
            "kit_id": kit_id,
            "action_id": "preview_pose",
            "views": views,
            "out_name": f"preview_{player_id}",
            "image_format": "png",
            "face_mode": args.face_mode,
            "force": True
        }

        job_path = temp_jobs / f"{player_id}_preview.json"
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(job_data, f, indent=2)

        blender_env = dict(os.environ)
        blender_env["PYTHONIOENCODING"] = "utf-8"
        blender_env["OVERTURBO_FACE_MODE"] = args.face_mode

        blender_cmd = [str(blender_exe), str(blend_file), "--background", "--factory-startup"]
        eff_backend = str(args.gpu_backend or "auto").strip().lower()
        if eff_backend == "auto" and sys.platform.startswith("linux") and os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES"):
            eff_backend = "opengl"
        if eff_backend in ("opengl", "vulkan"):
            blender_cmd.extend(["--gpu-backend", eff_backend])
        blender_cmd.extend([
            "--python", str(run_job_py), "--",
            "--job", str(job_path), "--paths", str(paths_json), "--scene", str(scene_map)
        ])

        res = subprocess.run(blender_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=blender_env)

        # Temp-Job aufraeumen
        if job_path.exists():
            try:
                job_path.unlink()
            except Exception:
                pass

        if res.returncode != 0:
            print(f"   [ERROR] Fehler bei {player_id}:\n{res.stderr or res.stdout}")
            error_count += 1
            continue

        # Wichtige Blender-Warnungen/Fehler (z.B. [FACE][WARN], [HAIR-POLISH]) sichtbar durchreichen!
        for _ln in ((res.stdout or "") + "\n" + (res.stderr or "")).splitlines():
            if any(tok in _ln for tok in ("[FACE][WARN]", "[FACE][ERROR]", "[HAIR-POLISH][WARN]", "[FACE-SEAM][WARN]")):
                print(f"   {_ln.strip()}")

        effective_kit = kit_id or "home"
        copied_any = False
        for cam in views:
            candidates = [
                actions_output_dir / club_id / effective_kit / player_id / "preview_pose" / cam,
                actions_output_dir / club_id / "gk_home" / player_id / "preview_pose" / cam,
                actions_output_dir / club_id / "gk_away" / player_id / "preview_pose" / cam,
                actions_output_dir / club_id / "home" / player_id / "preview_pose" / cam,
                actions_output_dir / club_id / player_id / "preview_pose" / cam,
                actions_output_dir / player_id / "preview_pose" / cam,
            ]
            found_dir = None
            for cand in candidates:
                if cand.exists():
                    found_dir = cand
                    break

            if found_dir:
                frames = sorted(found_dir.glob("*.png")) or sorted(found_dir.glob("*.webp"))
                if frames:
                    # 1. Unterordner: assets/actions/<club_id>/preview/<player_id>/<cam>.png
                    save_preview_png(frames[0], player_sub_dir / f"{cam}.png")

                    # 2. Hauptordner: Portraet via CAM_head als assets/actions/<club_id>/preview/<player_id>.png
                    if cam == HEAD_CAMERA:
                        save_preview_png(frames[0], club_preview_dir / f"{player_id}.png")

                    copied_any = True

        # Alte flache Duplikate (<player_id>_CAM_*.png) im Hauptordner entfernen
        for old_cam in FULL_BODY_CAMERAS:
            old_flat = club_preview_dir / f"{player_id}_{old_cam}.png"
            if old_flat.is_file():
                try:
                    old_flat.unlink()
                except Exception:
                    pass

        if copied_any:
            print(f"   [OK] Previews gespeichert in: {club_preview_dir.relative_to(BASE_DIR)} ({player_id} - {len(views)} Kameras)")
            success_count += 1
        else:
            print(f"   [WARN] Keine gerenderten Bilddateien fuer {player_id} gefunden!")
            error_count += 1

    # Kompaktes Kontaktraster (`_preview_core15.png`) bei --tier core_15 automatisch bauen
    if str(args.tier or "").strip().lower() == "core_15":
        by_club: Dict[str, List[Tuple[str, Dict]]] = {}
        for pid, cid, pcfg, _pf in matched_players:
            by_club.setdefault(cid, []).append((pid, pcfg))
        for cid, c_players in by_club.items():
            c_preview_dir = (actions_output_dir / cid / "preview") if cid else (actions_output_dir / "preview")
            c_disp = (clubs_data.get(cid) or {}).get("display_name") if cid else None
            build_preview_contact_sheet(
                club_id=cid or "club",
                club_players=c_players,
                club_preview_dir=c_preview_dir,
                kit_mode=args.kit_mode,
                output_name="_preview_core15.png",
                face_mode=args.face_mode,
                club_display_name=c_disp,
            )

    # Temporaeren Job-Ordner aufraeumen
    if temp_jobs.exists() and not any(temp_jobs.iterdir()):
        try:
            temp_jobs.rmdir()
        except Exception:
            pass

    print("-" * 50)
    print(f"[SUMMARY] Fertig! Erfolgreich: {success_count}, Uebersprungen: {skip_count}, Fehler: {error_count}")


if __name__ == "__main__":
    main()
