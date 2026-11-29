"""
OverTurbo - Interactive Visual Hair Picker Server (Zero-Dependency Stdlib Edition).
Runs on pure standard library (http.server) - no uvicorn or fastapi required!
Works out-of-the-box on ANY Python 3 installation.
"""

import argparse
import json
import mimetypes
import os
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

CONFIG_PLAYERS_DIR = ROOT_DIR / "config" / "players"
ASSETS_DIR = ROOT_DIR / "assets"
HTML_FILE = Path(__file__).parent / "index.html"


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


def find_raw_portrait(club_id: str, player_id: str) -> Optional[str]:
    exts = [".jpg", ".jpeg", ".png", ".webp"]
    if (ROOT_DIR / "leagues").exists():
        for league_dir in (ROOT_DIR / "leagues").iterdir():
            if league_dir.is_dir():
                for ext in exts:
                    candidate = league_dir / club_id / "assets" / "raw" / f"{player_id}{ext}"
                    if candidate.is_file():
                        return str(candidate.relative_to(ROOT_DIR)).replace("\\", "/")
    for ext in exts:
        c2 = ROOT_DIR / "clubs" / club_id / f"{player_id}{ext}"
        if c2.is_file():
            return str(c2.relative_to(ROOT_DIR)).replace("\\", "/")
    return None


def get_players_data(club_id: str) -> List[Dict[str, Any]]:
    club_dir = CONFIG_PLAYERS_DIR / club_id
    if not club_dir.exists():
        # Fallback auf leagues/
        found_dirs = list(ROOT_DIR.glob(f"leagues/**/{club_id}/configs/players"))
        if found_dirs:
            club_dir = found_dirs[0]
        else:
            return []

    players = []
    for f in sorted(club_dir.glob("*.json")):
        try:
            with open(f, "r", encoding="utf-8") as jf:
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
