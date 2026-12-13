"""
OverTurbo - Interactive Visual Hair Picker Server (Zero-Dependency Stdlib Edition).
Runs on pure standard library (http.server) - no uvicorn or fastapi required!
Works out-of-the-box on ANY Python 3 installation.
"""

import argparse
import json
import mimetypes
import os
import shutil
import sys
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.blender_core.hair_catalog import (
    HAIR_CATALOG,
    HAIR_CATEGORIES,
    get_hair_entry,
    resolve_to_short_id,
)
from engine.blender_core.appearance_config import (
    DEFAULT_CROPPED_REL_DIR,
    DEFAULT_THUMBS_REL_DIR,
    get_boot_color_entry,
    load_boot_colors,
    load_face_archetypes,
    normalize_archetype_id,
)

CONFIG_PLAYERS_DIR = ROOT_DIR / "config" / "players"
ASSETS_DIR = ROOT_DIR / "assets"
HTML_FILE = Path(__file__).parent / "index.html"
DEFAULT_DRIVE_INPUT_DIR = Path(
    os.environ.get("OVERTURBO_DRIVE_INPUT_DIR", r"G:\Meine Ablage\Overturbo_Input")
)


def _find_club_players_source_dir(club_id: str, project_root: Optional[Path] = None) -> Optional[Path]:
    """Findet den SSOT-Spielerordner für einen Club (bevorzugt leagues/.../configs/players, Fallback config/players)."""
    root = project_root or ROOT_DIR
    league_dirs = sorted(root.glob(f"leagues/**/{club_id}/configs/players"))
    for d in league_dirs:
        if d.is_dir():
            return d
    fallback = root / "config" / "players" / club_id
    if fallback.is_dir():
        return fallback
    return None


def export_core15_to_drive(
    club_id: str,
    drive_input_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
    clean_existing: bool = True,
) -> Dict[str, Any]:
    """
    Kopiert alle als `core_15` markierten Spieler-JSONs eines Clubs direkt nach
    `<drive_input_dir>/<club_id>/<player_id>.json` (Default: `G:\\Meine Ablage\\Overturbo_Input\\<club_id>`).
    """
    cid = str(club_id or "").strip()
    if not cid or "/" in cid or "\\" in cid or ".." in cid:
        raise ValueError(f"Ungültige club_id: {club_id!r}")

    base_drive = Path(drive_input_dir) if drive_input_dir is not None else DEFAULT_DRIVE_INPUT_DIR
    if not base_drive.exists():
        raise FileNotFoundError(
            f"Google Drive Input-Ordner nicht gefunden: {base_drive} (ist Google Drive gemountet?)"
        )

    src_dir = _find_club_players_source_dir(cid, project_root=project_root)
    if src_dir is None:
        raise FileNotFoundError(f"Kein Spieler-Config-Ordner für Club '{cid}' gefunden.")

    core_files: List[tuple[str, bool, Path]] = []
    for jf in sorted(src_dir.glob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        if _normalize_render_tier(data.get("render_tier")) == "core_15":
            pid = str(data.get("player_id") or jf.stem).strip()
            core_files.append((pid, _is_gk_player_data(data), jf))

    if not core_files:
        raise ValueError(f"Club '{cid}' hat keine als Core-15 markierten Spieler.")

    target_dir = base_drive / cid
    target_dir.mkdir(parents=True, exist_ok=True)

    removed_stale = 0
    if clean_existing:
        keep_names = {jf.name for _, _, jf in core_files}
        for existing in target_dir.glob("*.json"):
            if existing.name not in keep_names:
                try:
                    existing.unlink()
                    removed_stale += 1
                except OSError:
                    pass

    copied_players: List[str] = []
    gk_count = 0
    for pid, is_gk, jf in core_files:
        shutil.copy2(jf, target_dir / jf.name)
        copied_players.append(pid)
        if is_gk:
            gk_count += 1

    return {
        "status": "ok",
        "club_id": cid,
        "source_dir": str(src_dir),
        "target_dir": str(target_dir),
        "count": len(copied_players),
        "gk_count": gk_count,
        "outfield_count": len(copied_players) - gk_count,
        "removed_stale": removed_stale,
        "players": copied_players,
    }


def get_boot_colors_data(project_root: Optional[Path] = None) -> Dict[str, Any]:
    return load_boot_colors(project_root=project_root or ROOT_DIR)


def get_face_archetypes_data(project_root: Optional[Path] = None) -> Dict[str, Any]:
    root = project_root or ROOT_DIR
    data = load_face_archetypes(project_root=root)
    thumbs_rel = str(data.get("thumbs_dir") or DEFAULT_THUMBS_REL_DIR).strip().strip("/")
    cropped_rel = str(data.get("cropped_dir") or DEFAULT_CROPPED_REL_DIR).strip().strip("/")
    raw_rel_dir = "assets/face_archetypes/raw"
    raw_exts = (".jpg", ".jpeg", ".png", ".webp")
    items: List[Dict[str, Any]] = []
    for arch_id, entry in sorted((data.get("archetypes") or {}).items()):
        if not isinstance(entry, dict):
            continue
        thumb_file = str(entry.get("thumb_file") or f"{arch_id}.png").strip().lower()
        cropped_file = str(entry.get("cropped_file") or f"{arch_id}.png").strip().lower()
        thumb_abs = root / thumbs_rel / thumb_file
        cropped_abs = root / cropped_rel / cropped_file

        raw_url = None
        for ext in raw_exts:
            raw_cand = root / raw_rel_dir / f"{arch_id}{ext}"
            if raw_cand.is_file():
                raw_url = f"/{raw_rel_dir}/{arch_id}{ext}"
                break

        items.append({
            "id": arch_id,
            "label": str(entry.get("label") or arch_id.replace("_", " ").title()),
            "skin_hex": str(entry.get("skin_hex") or "#D8B29C"),
            "skin_rgb_srgb": entry.get("skin_rgb_srgb"),
            "detector": str(entry.get("detector") or ""),
            "active_anchors": int(entry.get("active_anchors") or 0),
            "raw_url": raw_url,
            "raw_exists": raw_url is not None,
            "thumb_url": f"/{thumbs_rel}/{thumb_file}",
            "thumb_exists": thumb_abs.is_file(),
            "cropped_url": f"/{cropped_rel}/{cropped_file}",
            "cropped_exists": cropped_abs.is_file(),
        })
    return {
        "schema_version": data.get("schema_version", "1.0"),
        "cropped_dir": cropped_rel,
        "thumbs_dir": thumbs_rel,
        "raw_dir": raw_rel_dir,
        "items": items,
    }


def get_catalog_data() -> Dict[str, Any]:
    entries = []
    for item in HAIR_CATALOG:
        entries.append({
            **item,
            "thumb_url": f"/assets/ui/hair_thumbs/{item['id']}.png"
        })
    return {
        "categories": HAIR_CATEGORIES,
        "items": entries
    }


def get_clubs_data() -> List[Dict[str, Any]]:
    clubs = []
    if CONFIG_PLAYERS_DIR.exists():
        for d in sorted(CONFIG_PLAYERS_DIR.iterdir()):
            if d.is_dir() and not d.name.startswith("."):
                players = list(d.glob("*.json"))
                clubs.append({
                    "id": d.name,
                    "name": d.name.replace("_", " ").title(),
                    "player_count": len(players)
                })
    return clubs


def _is_gk_player_data(data: Dict[str, Any]) -> bool:
    role = str(data.get("role") or "").strip().lower()
    pos = str(data.get("position") or "").strip().upper()
    return role in ("gk", "keeper", "goalkeeper", "tw", "torwart") or pos in ("GK", "TW", "GOALKEEPER")


def _normalize_render_tier(val: Any) -> str:
    if isinstance(val, bool):
        return "core_15" if val else ""
    s = str(val or "").strip().lower()
    return "core_15" if s in ("core_15", "core15", "true", "1", "yes") else ""


def _resolve_player_config_targets(club_id: str, player_id: str) -> List[Path]:
    """Liefert alle synchron zu pflegenden Spieler-JSONs (config/players + leagues/.../configs/players)."""
    candidates: List[Path] = [
        CONFIG_PLAYERS_DIR / club_id / f"{player_id}.json",
        ROOT_DIR / "leagues" / "bundesliga" / club_id / "configs" / "players" / f"{player_id}.json",
    ]
    for league_cfg in ROOT_DIR.glob(f"leagues/**/{club_id}/configs/players/{player_id}.json"):
        candidates.append(league_cfg)

    dedup: List[Path] = []
    seen = set()
    for p in candidates:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            dedup.append(p)
    return dedup


def find_raw_portrait(club_id: str, player_id: str, project_root: Optional[Path] = None) -> Optional[str]:
    root = project_root or ROOT_DIR
    exts = (".jpg", ".jpeg", ".png", ".webp")
    pid_lower = str(player_id or "").strip().lower()
    leagues_dir = root / "leagues"
    if leagues_dir.is_dir():
        for league_dir in sorted(leagues_dir.iterdir()):
            if not league_dir.is_dir():
                continue
            club_assets = league_dir / club_id / "assets"
            # Check both leagues/<league>/<club>/assets/<player>.jpg and .../assets/raw/<player>.jpg
            for sub in (club_assets, club_assets / "raw"):
                for ext in exts:
                    candidate = sub / f"{pid_lower}{ext}"
                    if candidate.is_file():
                        return str(candidate.relative_to(root)).replace("\\", "/")
    for legacy_base in (root / "assets" / "clubs" / club_id, root / "clubs" / club_id):
        for ext in exts:
            c2 = legacy_base / f"{pid_lower}{ext}"
            if c2.is_file():
                return str(c2.relative_to(root)).replace("\\", "/")
    return None


def get_players_data(club_id: str) -> List[Dict[str, Any]]:
    club_dir = _find_club_players_source_dir(club_id)
    if club_dir is None or not club_dir.exists():
        return []

    players = []
    for f in sorted(club_dir.glob("*.json")):
        try:
            with open(f, "r", encoding="utf-8-sig") as jf:
                data = json.load(jf)
        except Exception:
            continue

        p_id = data.get("player_id", f.stem)
        name = data.get("name") or data.get("display_name") or p_id.replace("_", " ").title()

        # Resolve hair
        hair_data = data.get("hair", {})
        if isinstance(hair_data, dict):
            raw_hair_type = hair_data.get("type", "short_1")
            hair_hex = hair_data.get("tint_hex", "#1A1A1A")
        elif isinstance(hair_data, str):
            raw_hair_type = hair_data
            hair_hex = "#1A1A1A"
        else:
            raw_hair_type = "short_1"
            hair_hex = "#1A1A1A"

        short_id = resolve_to_short_id(raw_hair_type)
        catalog_entry = get_hair_entry(short_id)

        # Unbearbeitetes Original-Foto von LigaInsider
        raw_rel = find_raw_portrait(club_id, p_id)
        raw_url = f"/{raw_rel}" if raw_rel else None

        # Gecroppte Head-Textur (Blender UV)
        head_rel = f"heads/{club_id}/{p_id}.png"
        head_exists = (ASSETS_DIR / head_rel).exists()
        face_url = None
        if head_exists:
            face_url = f"/assets/{head_rel}"
        else:
            for league_head in ROOT_DIR.glob(f"leagues/**/{club_id}/assets/heads/{p_id}.png"):
                face_url = "/" + str(league_head.relative_to(ROOT_DIR)).replace("\\", "/")
                break
            if not face_url and (ASSETS_DIR / f"heads/{p_id}.png").exists():
                face_url = f"/assets/heads/{p_id}.png"

        preview_rel = f"actions/{club_id}/preview/{p_id}.png"
        preview_exists = (ASSETS_DIR / preview_rel).exists()

        is_gk = _is_gk_player_data(data)
        render_tier = _normalize_render_tier(data.get("render_tier"))
        face_archetype = normalize_archetype_id(data.get("face_archetype"))
        boot_color = str(data.get("boot_color") or "").strip().lower()

        players.append({
            "player_id": p_id,
            "name": name,
            "role": "GK" if is_gk else str(data.get("role", "player")).upper(),
            "is_gk": is_gk,
            "number": data.get("number", "-"),
            "height_cm": data.get("height_cm", 180),
            "body_type": str(data.get("body_type") or data.get("body_shape") or "standard").lower(),
            "render_tier": render_tier,
            "hair_type": short_id,
            "hair_name": catalog_entry["name"] if catalog_entry else short_id,
            "hair_tint_hex": hair_hex,
            "face_archetype": face_archetype,
            "boot_color": boot_color,
            "skin_tint_hex": data.get("skin", {}).get("tint_hex", "#D8B29C"),
            "raw_url": raw_url,
            "face_url": face_url,
            "preview_url": f"/assets/{preview_rel}" if preview_exists else None,
        })

    return players


def update_player_hair_data(club_id: str, player_id: str, hair_type: str, hair_tint_hex: Optional[str]) -> Dict[str, Any]:
    cfg_targets = [
        CONFIG_PLAYERS_DIR / club_id / f"{player_id}.json",
    ]
    for league_cfg in ROOT_DIR.glob(f"leagues/**/{club_id}/configs/players/{player_id}.json"):
        cfg_targets.append(league_cfg)

    saved_any = False
    canonical_id = resolve_to_short_id(hair_type)

    for cfg_path in cfg_targets:
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data.get("hair"), dict):
                data["hair"] = {}
            data["hair"]["type"] = canonical_id
            if hair_tint_hex:
                data["hair"]["tint_hex"] = hair_tint_hex
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            saved_any = True

    if not saved_any:
        raise FileNotFoundError(f"Player config for '{player_id}' not found")

    cat_entry = get_hair_entry(canonical_id)
    return {
        "status": "ok",
        "player_id": player_id,
        "club_id": club_id,
        "hair_type": canonical_id,
        "hair_name": cat_entry["name"] if cat_entry else canonical_id,
        "hair_tint_hex": hair_tint_hex,
    }


def update_player_body_type(club_id: str, player_id: str, body_type: str) -> Dict[str, Any]:
    norm_body = str(body_type).strip().lower()
    if norm_body not in ("standard", "slim", "muscular", "stocky", "athletic"):
        norm_body = "standard"
    if norm_body == "athletic":
        norm_body = "standard"

    cfg_targets = [
        CONFIG_PLAYERS_DIR / club_id / f"{player_id}.json",
    ]
    for league_cfg in ROOT_DIR.glob(f"leagues/**/{club_id}/configs/players/{player_id}.json"):
        cfg_targets.append(league_cfg)

    saved_any = False
    for cfg_path in cfg_targets:
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["body_type"] = norm_body
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            saved_any = True

    if not saved_any:
        raise FileNotFoundError(f"Player config for '{player_id}' not found")

    return {
        "status": "ok",
        "player_id": player_id,
        "club_id": club_id,
        "body_type": norm_body,
    }


def update_player_render_tier(club_id: str, player_id: str, render_tier: Any) -> Dict[str, Any]:
    """
    Speichert `"render_tier": "core_15"` (bzw. `""` wenn deaktiviert) synchron in
    `config/players/<club>/<player>.json` UND `leagues/bundesliga/<club>/configs/players/<player>.json`.
    """
    norm_tier = _normalize_render_tier(render_tier)
    cfg_targets = _resolve_player_config_targets(club_id, player_id)

    updated_files: List[str] = []
    for cfg_path in cfg_targets:
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["render_tier"] = norm_tier
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            updated_files.append(str(cfg_path))

    if not updated_files:
        raise FileNotFoundError(f"Player config for '{player_id}' in club '{club_id}' not found")

    return {
        "status": "ok",
        "player_id": player_id,
        "club_id": club_id,
        "render_tier": norm_tier,
        "updated_files": updated_files,
    }


def update_player_appearance(
    club_id: str,
    player_id: str,
    hair_type: Optional[str] = None,
    hair_tint_hex: Optional[str] = None,
    face_archetype: Any = ...,
    boot_color: Any = ...,
    body_type: Optional[str] = None,
    render_tier: Any = ...,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Zentrale SSOT-Speicherfunktion fuer das komplette Appearance-Tool.
    Schreibt ausschliesslich kurze IDs (`face_archetype`, `boot_color`, `hair.type`)
    in alle synchronisierten Spieler-JSONs (`config/players/` & `leagues/.../configs/players/`),
    ohne andere bestehende Felder zu zerstoeren.
    """
    eff_root = Path(project_root).resolve() if project_root else ROOT_DIR
    if project_root is not None:
        candidates: List[Path] = [
            eff_root / "config" / "players" / club_id / f"{player_id}.json",
            eff_root / "leagues" / "bundesliga" / club_id / "configs" / "players" / f"{player_id}.json",
        ]
        for lg in eff_root.glob(f"leagues/**/{club_id}/configs/players/{player_id}.json"):
            candidates.append(lg)
        dedup: List[Path] = []
        seen = set()
        for p in candidates:
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                dedup.append(p)
        cfg_targets = dedup
    else:
        cfg_targets = _resolve_player_config_targets(club_id, player_id)

    norm_hair = resolve_to_short_id(hair_type) if hair_type else None
    norm_arch = normalize_archetype_id(face_archetype) if face_archetype is not ... else ...

    norm_boot: Any = ...
    if boot_color is not ...:
        raw_boot = str(boot_color or "").strip().lower()
        if not raw_boot or raw_boot in ("none", "null", "default"):
            norm_boot = ""
        else:
            entry = get_boot_color_entry(raw_boot, project_root=eff_root)
            if entry is None:
                raise ValueError(f"Unbekannte Schuhfarbe '{raw_boot}' (nicht in config/boot_colors.json)")
            norm_boot = str(entry["id"]).strip().lower()

    norm_body = None
    if body_type is not None:
        b = str(body_type).strip().lower()
        if b == "athletic" or b not in ("standard", "slim", "muscular", "stocky"):
            b = "standard"
        norm_body = b

    norm_tier = _normalize_render_tier(render_tier) if render_tier is not ... else ...

    updated_files: List[str] = []
    for cfg_path in cfg_targets:
        if not cfg_path.is_file():
            continue
        with cfg_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)

        if norm_hair is not None or hair_tint_hex:
            if not isinstance(data.get("hair"), dict):
                data["hair"] = {}
            if norm_hair is not None:
                data["hair"]["type"] = norm_hair
            if hair_tint_hex:
                data["hair"]["tint_hex"] = str(hair_tint_hex).strip()

        if norm_arch is not ...:
            if norm_arch:
                data["face_archetype"] = norm_arch
            else:
                data.pop("face_archetype", None)

        if norm_boot is not ...:
            if norm_boot:
                data["boot_color"] = norm_boot
            else:
                data.pop("boot_color", None)

        if norm_body is not None:
            data["body_type"] = norm_body

        if norm_tier is not ...:
            data["render_tier"] = norm_tier

        with cfg_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        updated_files.append(str(cfg_path))

    if not updated_files:
        raise FileNotFoundError(f"Player config for '{player_id}' in club '{club_id}' not found")

    res: Dict[str, Any] = {
        "status": "ok",
        "player_id": player_id,
        "club_id": club_id,
        "updated_files": updated_files,
    }
    if norm_hair is not None:
        cat_entry = get_hair_entry(norm_hair)
        res["hair_type"] = norm_hair
        res["hair_name"] = cat_entry["name"] if cat_entry else norm_hair
    if hair_tint_hex:
        res["hair_tint_hex"] = hair_tint_hex
    if norm_arch is not ...:
        res["face_archetype"] = norm_arch
    if norm_boot is not ...:
        res["boot_color"] = norm_boot
    if norm_body is not None:
        res["body_type"] = norm_body
    if norm_tier is not ...:
        res["render_tier"] = norm_tier
    return res


class HairPickerHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        # Enable CORS for local tools
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        # Quiet logger: only log non-200 or API POST calls
        if "POST" in str(args) or (len(args) > 1 and str(args[1]) != "200"):
            super().log_message(format, *args)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            if not HTML_FILE.exists():
                self.send_error(404, "index.html not found")
                return
            content = HTML_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if path.startswith("/assets/"):
            rel_asset = path[len("/assets/"):]
            file_path = ASSETS_DIR / rel_asset
            if not file_path.exists() or not file_path.is_file():
                self.send_error(404, f"Asset not found: {rel_asset}")
                return
            mime, _ = mimetypes.guess_type(str(file_path))
            content = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if path.startswith("/leagues/") or path.startswith("/clubs/"):
            rel_path = path.lstrip("/")
            file_path = ROOT_DIR / rel_path
            if not file_path.exists() or not file_path.is_file():
                self.send_error(404, f"File not found: {rel_path}")
                return
            mime, _ = mimetypes.guess_type(str(file_path))
            content = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if path == "/api/catalog":
            data = json.dumps(get_catalog_data()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/boot_colors":
            data = json.dumps(get_boot_colors_data()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/face_archetypes":
            data = json.dumps(get_face_archetypes_data()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/clubs":
            data = json.dumps(get_clubs_data()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/body_types":
            body_types = [
                {"id": "standard", "label": "Athletic", "sub": "Standard (180cm)", "desc": "Ausbalancierter Allrounder (Default)"},
                {"id": "slim", "label": "Slim", "sub": "Wendig & Drahtig", "desc": "Schmaler Rumpf, schlanke Arme & Beine"},
                {"id": "muscular", "label": "Muscular", "sub": "Kraftpaket", "desc": "Breite Brust, V-Taper, massive Bizeps"},
                {"id": "stocky", "label": "Stocky", "sub": "Bullig / Wucht", "desc": "Wuchtiger Rumpf, breite Beine & Taille"},
            ]
            data = json.dumps(body_types).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/api/players/"):
            club_id = path[len("/api/players/"):].strip("/")
            players = get_players_data(club_id)
            data = json.dumps(players).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/club/export_core15":
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len)
                payload = json.loads(body.decode("utf-8"))
                club_id = payload.get("club_id", "")
                clean_existing = bool(payload.get("clean_existing", True))

                if club_id == "__all__":
                    clubs = get_clubs_data()
                    exported = []
                    skipped = []
                    for c in clubs:
                        try:
                            exported.append(
                                export_core15_to_drive(c["id"], clean_existing=clean_existing)
                            )
                        except ValueError:
                            skipped.append(c["id"])
                    res = {
                        "status": "ok",
                        "mode": "all",
                        "clubs_exported": len(exported),
                        "total_players": sum(e["count"] for e in exported),
                        "target_root": str(DEFAULT_DRIVE_INPUT_DIR),
                        "results": exported,
                        "skipped_without_core15": skipped,
                    }
                else:
                    res = export_core15_to_drive(club_id, clean_existing=clean_existing)

                out = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            except (ValueError, FileNotFoundError) as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return
            except Exception as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return

        self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/player/update_hair":
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len)
                payload = json.loads(body.decode("utf-8"))

                res = update_player_hair_data(
                    club_id=payload["club_id"],
                    player_id=payload["player_id"],
                    hair_type=payload["hair_type"],
                    hair_tint_hex=payload.get("hair_tint_hex"),
                )

                out = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            except Exception as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return

        if path == "/api/player/update_body_type":
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len)
                payload = json.loads(body.decode("utf-8"))

                res = update_player_body_type(
                    club_id=payload["club_id"],
                    player_id=payload["player_id"],
                    body_type=payload["body_type"],
                )

                out = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            except Exception as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return

        if path == "/api/player/update_render_tier":
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len)
                payload = json.loads(body.decode("utf-8"))

                tier_val = payload.get("render_tier")
                if tier_val is None and "core_15" in payload:
                    tier_val = payload.get("core_15")

                res = update_player_render_tier(
                    club_id=payload["club_id"],
                    player_id=payload["player_id"],
                    render_tier=tier_val,
                )

                out = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            except Exception as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return

        if path == "/api/player/update_appearance":
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len)
                payload = json.loads(body.decode("utf-8"))

                res = update_player_appearance(
                    club_id=payload["club_id"],
                    player_id=payload["player_id"],
                    hair_type=payload.get("hair_type"),
                    hair_tint_hex=payload.get("hair_tint_hex"),
                    face_archetype=payload["face_archetype"] if "face_archetype" in payload else ...,
                    boot_color=payload["boot_color"] if "boot_color" in payload else ...,
                    body_type=payload.get("body_type"),
                    render_tier=payload["render_tier"] if "render_tier" in payload else ...,
                )

                out = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            except ValueError as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return
            except Exception as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return

        if path == "/api/club/export_core15":
            try:
                content_len = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_len)
                payload = json.loads(body.decode("utf-8"))
                club_id = payload.get("club_id", "")
                clean_existing = bool(payload.get("clean_existing", True))

                if club_id == "__all__":
                    clubs = get_clubs_data()
                    exported = []
                    skipped = []
                    for c in clubs:
                        try:
                            exported.append(
                                export_core15_to_drive(c["id"], clean_existing=clean_existing)
                            )
                        except ValueError:
                            skipped.append(c["id"])
                    res = {
                        "status": "ok",
                        "mode": "all",
                        "clubs_exported": len(exported),
                        "total_players": sum(e["count"] for e in exported),
                        "target_root": str(DEFAULT_DRIVE_INPUT_DIR),
                        "results": exported,
                        "skipped_without_core15": skipped,
                    }
                else:
                    res = export_core15_to_drive(club_id, clean_existing=clean_existing)

                out = json.dumps(res).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            except (ValueError, FileNotFoundError) as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return
            except Exception as e:
                err_data = json.dumps({"error": str(e)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)
                return

        self.send_error(404, "Not Found")


def run_server(port: int = 8899, open_browser: bool = True):
    server_address = ("127.0.0.1", port)
    httpd = ThreadingHTTPServer(server_address, HairPickerHandler)
    url = f"http://localhost:{port}"

    print(f"\n=======================================================")
    print(f"  OverTurbo - Interactive Visual Hair Picker")
    print(f"  Server laeuft auf: {url}")
    print(f"  Beenden mit: CTRL+C")
    print(f"=======================================================\n")

    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Hair Picker Server beendet.")
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OverTurbo Interactive Hair Picker")
    parser.add_argument("--port", type=int, default=8899, help="Port (default: 8899)")
    parser.add_argument("--no-browser", action="store_true", help="Browser nicht automatisch oeffnen")
    args = parser.parse_args()

    run_server(port=args.port, open_browser=not args.no_browser)
