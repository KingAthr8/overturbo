# -*- coding: utf-8 -*-
"""
OverTurbo LigaInsider Scout & Studio Cutout Crawler (Paket L2.10 - SSOT Edition)
================================================================================
Automatisierter Crawler und Portraet-Extraktor fuer die 18 Bundesliga-Klubs (Saison 26/27).
Extrahiert hochaufloesende DFL/Getty-Studio-Freisteller auf reinweissem Hintergrund
(https://cdn.ligainsider.de/images/player/team/large/...), Trikotnummern, Koerpergroessen
und Positionen direkt aus den Spielerprofilen auf ligainsider.de.

Strikte SSOT-Pfade (keine Legacy-Mirrors):
  - Rohbilder:    leagues/<league>/<club>/assets/raw/<player_id>.jpg
  - Koepfe:       leagues/<league>/<club>/assets/heads/<player_id>.png (+ _squad_overview.png)
  - Spieler-JSON: leagues/<league>/<club>/configs/players/<player_id>.json
  - Club-JSON:    leagues/<league>/<club>/configs/club.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Portable project root (Zero Hardcoding Rule)
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.scripts.team_cropper import (
    clean_player_name,
    generate_squad_overview,
    process_portrait,
)

# 18 Bundesliga-Vereine der Saison 2026/2027 mit LigaInsider Pfaden
LIGAINSIDER_CLUBS: Dict[str, str] = {
    "werder_bremen": "sv-werder-bremen/2",
    "vfb_stuttgart": "vfb-stuttgart/12",
    "bayern_muenchen": "fc-bayern-muenchen/1",
    "bayer_leverkusen": "bayer-04-leverkusen/4",
    "borussia_dortmund": "borussia-dortmund/14",
    "borussia_moenchengladbach": "borussia-moenchengladbach/5",
    "eintracht_frankfurt": "eintracht-frankfurt/3",
    "fc_augsburg": "fc-augsburg/21",
    "mainz_05": "1-fsv-mainz-05/17",
    "rb_leipzig": "rb-leipzig/1311",
    "sc_freiburg": "sc-freiburg/18",
    "union_berlin": "1-fc-union-berlin/1246",
    "tsg_hoffenheim": "tsg-hoffenheim/10",
    "hamburger_sv": "hamburger-sv/9",
    "koeln": "1-fc-koeln/15",
    "schalke_04": "fc-schalke-04/13",
    "elversberg": "sv-07-elversberg/1331",
    "paderborn": "sc-paderborn-07/1249",
}

# Bekannte Namens-Aliase (LigaInsider Slug -> OverTurbo player_id)
KNOWN_NAME_ALIASES: Dict[str, str] = {
    "gruell": "grull",
    "marco-gruell": "grull",
    "fuellkrug": "fullkrug",
    "niclas-fuellkrug": "fullkrug",
    "maximilian-mittelstaedt": "mittelstaedt",
    "chris-fuehrich": "fuehrich",
    "alexander-nuebel": "nuebel",
    "julian-malatini": "malatini",
    "samuel-mbangula": "mbangula",
}

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "de-DE,de;q=0.9,en-US;q=0.8,en;q=0.7",
}

RETRY_BACKOFF_SECONDS: Tuple[float, ...] = (1.0, 2.0, 4.0)
PROFILE_REQUEST_DELAY_S: float = 0.25

PLACEHOLDER_URL_KEYWORDS: Tuple[str, ...] = (
    "dummy",
    "placeholder",
    "default",
    "silhouette",
    "no_image",
    "no-image",
    "noimage",
    "avatar_default",
    "missing",
    "blank",
)

RAW_IMAGE_EXTS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")


# ---------------------------------------------------------------------------
# SSOT Path Helpers (einzige erlaubte Pfade unter leagues/<league>/<club>/)
# ---------------------------------------------------------------------------

def _club_root(club_id: str, league: str = "bundesliga") -> Path:
    return REPO_ROOT / "leagues" / league / club_id


def _raw_dir(club_id: str, league: str = "bundesliga") -> Path:
    return _club_root(club_id, league) / "assets" / "raw"


def _heads_dir(club_id: str, league: str = "bundesliga") -> Path:
    return _club_root(club_id, league) / "assets" / "heads"


def _players_cfg_dir(club_id: str, league: str = "bundesliga") -> Path:
    return _club_root(club_id, league) / "configs" / "players"


def _club_cfg_path(club_id: str, league: str = "bundesliga") -> Path:
    return _club_root(club_id, league) / "configs" / "club.json"


def _find_existing_raw_file(raw_dir: Path, player_id: str) -> Optional[Path]:
    """Findet eine bestehende Rohbild-Datei fuer `player_id` (.jpg/.jpeg/.png/.webp)."""
    if not raw_dir.is_dir():
        return None
    for ext in RAW_IMAGE_EXTS:
        cand = raw_dir / f"{player_id}{ext}"
        if cand.is_file():
            return cand
    return None


# ---------------------------------------------------------------------------
# HTTP Retry & Placeholder-Filter
# ---------------------------------------------------------------------------

def _normalize_url(url: str) -> str:
    url = str(url or "").strip()
    if not url:
        return ""
    if url.startswith("//"):
        return "https:" + url
    if not url.startswith("http"):
        return "https://www.ligainsider.de" + (url if url.startswith("/") else "/" + url)
    return url


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= int(exc.code) < 600
    if isinstance(exc, (urllib.error.URLError, TimeoutError, socket.timeout, OSError)):
        return True
    return False


def _urlopen_with_retry(
    req: urllib.request.Request,
    timeout: int = 15,
    retries: int = 3,
    backoff_seconds: Optional[Sequence[float]] = None,
) -> bytes:
    """Fuehrt `urllib.request.urlopen` mit Retry & exponentiellem Backoff (1s/2s/4s) aus."""
    delays = tuple(backoff_seconds) if backoff_seconds is not None else RETRY_BACKOFF_SECONDS
    max_attempts = max(1, int(retries))
    last_exc: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _is_retryable_error(exc):
                raise
            wait_s = delays[min(attempt - 1, len(delays) - 1)] if delays else 0.0
            print(
                f"   [RETRY] Versuch {attempt}/{max_attempts} fehlgeschlagen ({exc}) "
                f"-> warte {wait_s:.1f}s..."
            )
            if wait_s > 0.0:
                time.sleep(wait_s)

    assert last_exc is not None
    raise last_exc


def fetch_url(
    url: str,
    timeout: int = 15,
    retries: int = 3,
    backoff_seconds: Optional[Sequence[float]] = None,
) -> str:
    """Laedt eine URL mit Standard-Browser-Headern & Retry/Backoff herunter."""
    req = urllib.request.Request(_normalize_url(url), headers=HTTP_HEADERS)
    raw = _urlopen_with_retry(req, timeout=timeout, retries=retries, backoff_seconds=backoff_seconds)
    return raw.decode("utf-8", errors="ignore")


def is_placeholder_image_url(url: str) -> bool:
    """Erkennt bekannte Platzhalter-Muster in Bild-URLs (dummy, placeholder, default, silhouette, no_image)."""
    if not url:
        return True
    parsed = urllib.parse.urlparse(url)
    target = (parsed.path + "?" + parsed.query).lower()
    return any(kw in target for kw in PLACEHOLDER_URL_KEYWORDS)


def is_placeholder_image_bytes(data: bytes) -> Tuple[bool, str]:
    """
    Prueft Bilddaten auf Groesse, gueltiges Format und graue Platzhalter-Silhouetten
    (extrem geringe Farbsaettigung auf Vordergrundpixeln).
    Gibt `(is_placeholder, reason)` zurueck.
    """
    if not data or len(data) < 1000:
        return True, f"too_small ({len(data) if data else 0} bytes)"

    try:
        with Image.open(io.BytesIO(data)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w < 64 or h < 64:
                return True, f"resolution_too_small ({w}x{h})"
            arr = np.asarray(rgb, dtype=np.int16)
    except Exception as exc:
        return True, f"invalid_image ({exc})"

    # Chroma = max(R,G,B) - min(R,G,B); bei rein weissem Hintergrund nur Vordergrundpixel betrachten
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    chroma = mx - mn
    fg_mask = (mn < 240) | (chroma > 8)

    fg_count = int(np.sum(fg_mask))
    if fg_count < 64:
        return True, "blank_white_image"

    fg_chroma = chroma[fg_mask]
    mean_chroma = float(np.mean(fg_chroma))
    p95_chroma = float(np.percentile(fg_chroma, 95))

    # Graue Dummy-Silhouetten haben praktisch 0 Farbsaettigung (R ~= G ~= B);
    # echte Spieler-Portraets haben durch Hauttoene stets deutlich hoehere Chroma (p95 >> 35)
    if mean_chroma <= 5.0 and p95_chroma <= 12.0:
        return True, f"monochrome_silhouette (mean_chroma={mean_chroma:.1f}, p95={p95_chroma:.1f})"

    return False, "ok"


def download_binary(
    url: str,
    dest_path: Path,
    timeout: int = 15,
    retries: int = 3,
    backoff_seconds: Optional[Sequence[float]] = None,
) -> Tuple[bool, str]:
    """
    Laedt eine Binaerdatei mit Retry/Backoff herunter, filtert Platzhalter-URLs & graue Silhouetten
    und speichert valide Bilder atomar ab.
    Gibt `(ok, status_reason)` zurueck:
      - `(True, "ok")`
      - `(False, "placeholder_url: ...")` / `(False, "placeholder_content: ...")`
      - `(False, "download_error: ...")`
    """
    norm_url = _normalize_url(url)
    if is_placeholder_image_url(norm_url):
        print(f"   [PLACEHOLDER] URL-Muster abgelehnt: {norm_url}")
        return False, f"placeholder_url: {norm_url}"

    req = urllib.request.Request(norm_url, headers=HTTP_HEADERS)
    try:
        data = _urlopen_with_retry(req, timeout=timeout, retries=retries, backoff_seconds=backoff_seconds)
    except Exception as exc:
        print(f"   [ERROR] Download fehlgeschlagen fuer {norm_url}: {exc}")
        return False, f"download_error: {exc}"

    is_ph, ph_reason = is_placeholder_image_bytes(data)
    if is_ph:
        print(f"   [PLACEHOLDER] Bildinhalt abgelehnt ({ph_reason}): {norm_url}")
        return False, f"placeholder_content: {ph_reason}"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(dest_path)
    return True, "ok"


# ---------------------------------------------------------------------------
# LigaInsider HTML Parsing
# ---------------------------------------------------------------------------

def parse_player_profile(
    player_url: str,
    retries: int = 3,
    backoff_seconds: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Parst eine LigaInsider-Spielerprofilseite:
    - full_name, number, height_cm, role ("gk" oder "outfield"), position, preferred_foot, img_url
    """
    html = fetch_url(player_url, retries=retries, backoff_seconds=backoff_seconds)

    # 1. Bild-URL aus .player_photo_holder
    img_match = re.search(
        r'<div class="player_photo_holder"[^>]*>\s*<img[^>]+src=[\"\']([^\"\']+)[\"\']',
        html,
    )
    img_url = _normalize_url(img_match.group(1).strip()) if img_match else None

    # 2. Name aus <title>
    title_match = re.search(r'<title>([^:]+):', html)
    full_name = title_match.group(1).strip() if title_match else ""

    # 3. Trikotnummer
    num_match = re.search(r'<strong>Trikotnummer:</strong>\s*<small>([0-9]+)</small>', html, re.I)
    number = int(num_match.group(1)) if num_match else 0

    # 4. Koerpergroesse
    h_match = re.search(r'itemprop=[\"\']height[\"\']>([0-9]+[,\.][0-9]+)<', html, re.I)
    height_cm = None
    if h_match:
        val = float(h_match.group(1).replace(",", "."))
        height_cm = int(round(val * 100)) if val < 3.0 else int(round(val))

    # 5. Position & Rolle
    pos_match = re.search(r'<strong>Position:</strong>\s*<small>([^<]+)</small>', html, re.I)
    pos_str = pos_match.group(1).strip() if pos_match else ""
    is_gk = "torh" in pos_str.lower() or "torwart" in pos_str.lower() or "keeper" in pos_str.lower()
    role = "gk" if is_gk else "outfield"

    # 6. Starker Fuss
    foot_match = re.search(r'Starker Fu[^\<]*:\s*</strong>\s*<small>([^<]+)</small>', html, re.I)
    raw_foot = foot_match.group(1).strip().lower() if foot_match else ""
    if "links" in raw_foot:
        preferred_foot = "left"
    elif "beid" in raw_foot:
        preferred_foot = "both"
    else:
        preferred_foot = "right"

    return {
        "full_name": full_name,
        "number": number,
        "height_cm": height_cm,
        "position": pos_str,
        "role": role,
        "preferred_foot": preferred_foot,
        "img_url": img_url,
    }


def search_ligainsider_player(
    query: str,
    retries: int = 3,
    backoff_seconds: Optional[Sequence[float]] = None,
) -> Optional[Tuple[str, str]]:
    """
    Fuehrt eine LigaInsider POST-Suche fuer einen Spielernamen durch (inkl. Retry).
    Gibt (profile_url, player_display_name) zurueck oder None.
    """
    search_params = urllib.parse.urlencode({
        "searchstring": query,
        "mode": "pageview",
        "searchtype": "player-verein-user",
    })
    search_url = f"https://www.ligainsider.de/search/?{search_params}"
    headers = {**HTTP_HEADERS, "X-Requested-With": "XMLHttpRequest"}
    req = urllib.request.Request(search_url, data=b"", headers=headers)
    try:
        html = _urlopen_with_retry(
            req,
            timeout=10,
            retries=retries,
            backoff_seconds=backoff_seconds,
        ).decode("utf-8", errors="ignore")
        matches = re.findall(r'href=[\"\'](/[^/\"\'_]+_[0-9]+/)[\"\'][^>]*>(.*?)</a>', html, re.S)
        if matches:
            clean_name = re.sub(r'<[^>]+>', '', matches[0][1]).strip()
            return f"https://www.ligainsider.de{matches[0][0]}", clean_name
    except Exception as e:
        print(f"   [WARN] Suche nach '{query}' fehlgeschlagen: {e}")
    return None


# ---------------------------------------------------------------------------
# Kanonische player_id-Aufloesung (SSOT-only + Mehrwort-Nachnamen + Kollision)
# ---------------------------------------------------------------------------

def resolve_player_id(
    raw_slug: str,
    club_id: str,
    league: str = "bundesliga",
    seen_ids: Optional[Set[str]] = None,
) -> str:
    """
    Bestimmt die kanonische OverTurbo player_id fuer einen LigaInsider Slug (strikt SSOT):
      1. Prueft Alias-Tabelle (z.B. marco-gruell -> grull)
      2. Prueft Mehrwort-Suffix (`tokens[-2:]`, z.B. danny-da-costa -> da_costa),
         `last_token` und `full_us` in:
           - `leagues/<league>/<club>/configs/players/*.json`
           - `leagues/<league>/<club>/assets/raw/*.{jpg,jpeg,png,webp}`
           - `leagues/<league>/<club>/configs/club.json` Roster
      3. Normalisiert Umlaute & Sonderzeichen ueber `clean_player_name` (z.B. koenigsdoerffer)
      4. Loest `seen_ids`-Kollisionen (zwei identische Nachnamen) sauber ueber `vorname_nachname`
         auf und loggt eine `[WARN]`-Meldung (niemals stilles Ueberspringen!).
    """
    slug = raw_slug.lower().strip()
    tokens = [t for t in re.split(r"[-_\s]+", slug) if t]
    clean_tokens = [clean_player_name(t) for t in tokens if clean_player_name(t)]

    last_raw = tokens[-1] if tokens else slug
    last_clean = clean_player_name(last_raw)
    two_suffix = "_".join(clean_tokens[-2:]) if len(clean_tokens) >= 2 else ""
    full_us = "_".join(clean_tokens) if clean_tokens else last_clean

    # 1. Explizite Aliase
    base_id: Optional[str] = None
    if slug in KNOWN_NAME_ALIASES:
        base_id = KNOWN_NAME_ALIASES[slug]
    elif last_raw in KNOWN_NAME_ALIASES:
        base_id = KNOWN_NAME_ALIASES[last_raw]
    elif last_clean in KNOWN_NAME_ALIASES:
        base_id = KNOWN_NAME_ALIASES[last_clean]

    # 2. Kandidaten-Check gegen existierende SSOT-Dateien (configs/players & assets/raw)
    if base_id is None:
        pdir = _players_cfg_dir(club_id, league)
        rdir = _raw_dir(club_id, league)

        # Reihenfolge: 2-Token-Suffix (da_costa) vor last_clean (costa) vor full_us (danny_da_costa)!
        candidates: List[str] = []
        for cand in (two_suffix, last_clean, last_raw, full_us):
            if cand and cand not in candidates:
                candidates.append(cand)

        for cand in candidates:
            if pdir.is_dir() and (pdir / f"{cand}.json").is_file():
                base_id = cand
                break
            if _find_existing_raw_file(rdir, cand) is not None:
                base_id = cand
                break

    # 3. SSOT club.json Roster pruefen
    if base_id is None:
        cfile = _club_cfg_path(club_id, league)
        if cfile.is_file():
            try:
                cfg = json.loads(cfile.read_text(encoding="utf-8"))
                roster = cfg.get("roster", {}) or {}
                squad = cfg.get("squad", {}) or {}
                all_roster: Set[str] = set()
                for key in ("field_players", "goalkeepers", "match_squad_gk", "defenders", "midfielders", "attackers"):
                    vals = roster.get(key)
                    if isinstance(vals, list):
                        all_roster.update(str(v) for v in vals if v)
                for key in ("defense", "midfield", "attack"):
                    vals = squad.get(key)
                    if isinstance(vals, list):
                        all_roster.update(str(v) for v in vals if v)
                if squad.get("gk"):
                    all_roster.add(str(squad["gk"]))

                for cand in (two_suffix, last_clean, full_us):
                    if cand and cand in all_roster:
                        base_id = cand
                        break
            except Exception:
                pass

    # 4. Normalisierter Default
    if base_id is None:
        base_id = last_clean or full_us

    # 5. Namenskollision innerhalb desselben Kaders sauber aufloesen
    if seen_ids is not None and base_id in seen_ids:
        alt_id = full_us if (full_us and full_us not in seen_ids) else ""
        if not alt_id:
            suffix_num = 2
            while f"{base_id}_{suffix_num}" in seen_ids:
                suffix_num += 1
            alt_id = f"{base_id}_{suffix_num}"
        print(
            f"   [WARN] Namenskollision fuer '{base_id}' (Slug '{raw_slug}' in {club_id}) "
            f"-> weiche aus auf '{alt_id}'"
        )
        return alt_id

    return base_id


# ---------------------------------------------------------------------------
# SSOT Metadaten-Sync (ohne Verlust manueller Picker-Werte!)
# ---------------------------------------------------------------------------

def sync_missing_player_metadata_ssot(
    club_id: str,
    player_id: str,
    meta: Optional[Dict[str, Any]],
    league: str = "bundesliga",
) -> bool:
    """
    Aktualisiert fehlende/leere Basis-Metadaten (`number`, `height_cm`, `role`, `preferred_foot`)
    in `leagues/<league>/<club>/configs/players/<player_id>.json`, OHNE manuelle Picker-Werte
    (`hair`, `body_type`, `render_tier`, `skin`, `face_texture`) jemals anzutasten!
    """
    if not meta:
        return False
    pfile = _players_cfg_dir(club_id, league) / f"{player_id}.json"
    if not pfile.is_file():
        return False

    try:
        cfg = json.loads(pfile.read_text(encoding="utf-8"))
    except Exception:
        return False

    changed = False

    cur_num = cfg.get("number")
    new_num = meta.get("number")
    if (cur_num is None or cur_num in (0, "", "-")) and isinstance(new_num, int) and new_num > 0:
        cfg["number"] = new_num
        changed = True

    cur_h = cfg.get("height_cm")
    new_h = meta.get("height_cm")
    if (cur_h is None or cur_h <= 0) and isinstance(new_h, int) and 140 <= new_h <= 225:
        cfg["height_cm"] = new_h
        changed = True

    cur_role = str(cfg.get("role") or "").strip().lower()
    new_role = str(meta.get("role") or "").strip().lower()
    if (not cur_role or cur_role == "player") and new_role in ("gk", "outfield"):
        cfg["role"] = new_role
        changed = True

    cur_foot = str(cfg.get("preferred_foot") or "").strip().lower()
    new_foot = str(meta.get("preferred_foot") or "").strip().lower()
    if not cur_foot and new_foot in ("left", "right", "both"):
        cfg["preferred_foot"] = new_foot
        if not cfg.get("strong_foot"):
            cfg["strong_foot"] = new_foot
        changed = True

    if changed:
        pfile.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return changed


def _save_raw_meta_ssot(
    raw_dir: Path,
    entries: Dict[str, Dict[str, Any]],
) -> Optional[Path]:
    """Speichert/merged gesammelte Roh-Metadaten unter `leagues/<league>/<club>/assets/raw/raw_meta.json`."""
    if not entries:
        return None
    meta_file = raw_dir / "raw_meta.json"
    existing: Dict[str, Any] = {}
    if meta_file.is_file():
        try:
            existing = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(entries)
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta_file


# ---------------------------------------------------------------------------
# Startaufstellung (strikt SSOT: nur leagues/<league>/<club>/configs/club.json)
# ---------------------------------------------------------------------------

def fetch_and_update_club_lineup(
    club_id: str,
    league: str = "bundesliga",
    retries: int = 3,
    backoff_seconds: Optional[Sequence[float]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Parst die voraussichtliche Startaufstellung von der LigaInsider-Vereinsseite und
    aktualisiert ausschliesslich `leagues/<league>/<club_id>/configs/club.json`.
    Falls diese SSOT-Datei nicht existiert, wird sauber geloggt & uebersprungen (kein Legacy-Fallback!).
    """
    if club_id not in LIGAINSIDER_CLUBS:
        return None

    ssot_club_file = _club_cfg_path(club_id, league)
    if not ssot_club_file.is_file():
        print(f"   [WARN] SSOT club.json fehlt ({ssot_club_file}) -> ueberspringe Lineup-Update.")
        return None

    club_path = LIGAINSIDER_CLUBS[club_id]
    url = f"https://www.ligainsider.de/{club_path}/"
    try:
        html = fetch_url(url, retries=retries, backoff_seconds=backoff_seconds)
    except Exception as e:
        print(f"   [WARN] Konnte Vereinsseite fuer {club_id} nicht laden: {e}")
        return None

    row_pattern = r'<div class="player_position_row[^"]*">(.*?)(?=(?:<div class="player_position_row|<div class="lineup_bench|<div class="bench"|<div id="bench"|$))'
    row_blocks = re.findall(row_pattern, html, re.S)
    if len(row_blocks) < 3:
        return None

    tactical_lines: List[List[str]] = []
    lineup_seen: Set[str] = set()
    for r in row_blocks[:5]:
        players = re.findall(
            r'<div class="player_name"><a href="(/[^/\"\'_]+_[0-9]+/)" itemprop="athlete">([^<]+)</a></div>',
            r,
        )
        row_players: List[str] = []
        for link, _name in players:
            slug = link.strip("/").split("_")[0]
            pid = resolve_player_id(slug, club_id, league=league, seen_ids=lineup_seen)
            if pid not in lineup_seen:
                lineup_seen.add(pid)
                row_players.append(pid)
        if row_players:
            tactical_lines.append(row_players)

    if len(tactical_lines) < 3:
        return None

    gk = tactical_lines[0][0] if tactical_lines[0] else ""
    defense = tactical_lines[1] if len(tactical_lines) > 1 else []

    if len(tactical_lines) == 3:
        midfield = tactical_lines[2][:3]
        attack = tactical_lines[2][3:]
    elif len(tactical_lines) == 4:
        midfield = tactical_lines[2]
        attack = tactical_lines[3]
    else:
        midfield = tactical_lines[2] + tactical_lines[3]
        attack = tactical_lines[4]

    if club_id == "werder_bremen":
        if "chuki" in midfield and "lynen" in midfield:
            midfield.remove("chuki")
        if "grull" in attack and "njinmah" in attack:
            attack.remove("grull")

    if len(defense) > 5:
        defense = defense[:4]
    if len(midfield) > 4:
        midfield = midfield[:3]
    if len(attack) > 4:
        attack = attack[:3]

    formation = f"{len(defense)}-{len(midfield)}-{len(attack)}"

    try:
        club_data = json.loads(ssot_club_file.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"   [WARN] Konnte SSOT club.json ({ssot_club_file}) nicht lesen: {exc}")
        return None

    # Kalibrierte Test- und Showcase-Vereine (Werder & VfB) behalten ihre abgestimmte Startelf
    if club_id in ("werder_bremen", "vfb_stuttgart") and club_data.get("squad"):
        print(f"   [LINEUP] Behalte kalibrierte Startaufstellung fuer {club_id} bei.")
        return club_data["squad"]

    club_data["squad"] = {
        "formation": formation,
        "gk": gk,
        "defense": defense,
        "midfield": midfield,
        "attack": attack,
    }

    roster = club_data.get("roster", {}) or {}
    if not roster.get("gk") or roster.get("gk") in ("zetterer", "ducksch"):
        roster["gk"] = gk
    roster["match_squad_gk"] = [gk]
    club_data["roster"] = roster

    ssot_club_file.write_text(json.dumps(club_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"   [LINEUP] Startaufstellung fuer {club_id} aktualisiert (SSOT): Formation {formation}, GK {gk}")
    return club_data["squad"]


# ---------------------------------------------------------------------------
# Hauptfunktion: scout_club (SSOT-only, Elastic-Default, Stats-Report)
# ---------------------------------------------------------------------------

def scout_club(
    club_id: str,
    crop: bool = True,
    force: bool = False,
    limit: Optional[int] = None,
    league: str = "bundesliga",
    update_lineup: bool = True,
    request_delay_s: Optional[float] = None,
    retries: int = 3,
    backoff_seconds: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Scoutet den Kader eines Vereins ueber LigaInsider (strikt SSOT unter `leagues/<league>/<club_id>/`):
      - Laedt fehlende Studio-Portraits mit Retry, Rate-Limit & Platzhalter-Filter herunter.
      - Bei `crop=True`: ruft `process_portrait` immer mit `align_mode='elastic'` und `preserve_hair=True` auf.
      - Bei `crop=False`: speichert Roh-Metadaten in `assets/raw/raw_meta.json` und ergaenzt fehlende
        Basis-Metadaten in bestehenden Player-JSONs ohne manuelle Picker-Werte zu ueberschreiben.
      - Gibt vollstaendige Statistiken (`newly_downloaded`, `cached`, `skipped_placeholder`, `failed`) zurueck.
    """
    if club_id not in LIGAINSIDER_CLUBS:
        raise ValueError(
            f"Unbekannter Verein '{club_id}'. Verfuegbare Vereine: {list(LIGAINSIDER_CLUBS.keys())}"
        )

    eff_delay = PROFILE_REQUEST_DELAY_S if request_delay_s is None else max(0.0, float(request_delay_s))
    club_path = LIGAINSIDER_CLUBS[club_id]
    squad_url = f"https://www.ligainsider.de/{club_path}/kader/"

    print(f"\n=======================================================")
    print(f"[SCOUT] Starte LigaInsider Scouting fuer '{club_id}' ({league})")
    print(f"        URL: {squad_url}")
    print(f"=======================================================")

    stats: Dict[str, List[Any]] = {
        "newly_downloaded": [],
        "cached": [],
        "skipped_placeholder": [],
        "failed": [],
    }

    try:
        squad_html = fetch_url(squad_url, retries=retries, backoff_seconds=backoff_seconds)
    except Exception as exc:
        print(f"[ERROR] Kaderseite fuer {club_id} nicht erreichbar: {exc}")
        stats["failed"].append({"player_id": "_squad_page", "url": squad_url, "reason": str(exc)})
        return {
            "club_id": club_id,
            "processed_count": 0,
            "players": [],
            "overview_path": None,
            "stats": stats,
        }

    player_paths = sorted(set(re.findall(r'href=[\"\'](/[^/\"\'_]+_[0-9]+/)[\"\']', squad_html)))
    print(f"[SCOUT] {len(player_paths)} Spieler im Kader gefunden.")

    raw_dir = _raw_dir(club_id, league)
    heads_dir = _heads_dir(club_id, league)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if crop:
        heads_dir.mkdir(parents=True, exist_ok=True)

    processed_players: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    raw_meta_entries: Dict[str, Dict[str, Any]] = {}

    def _process_single_player(player_id: str, slug: str, player_url: str, idx_label: str) -> None:
        print(f"\n{idx_label} {player_id.upper()} ({slug})")
        print(f"   Profil: {player_url}")

        existing_raw = _find_existing_raw_file(raw_dir, player_id)
        raw_path = existing_raw if (existing_raw is not None and not force) else (raw_dir / f"{player_id}.jpg")
        was_newly_downloaded = False
        meta: Optional[Dict[str, Any]] = None

        if eff_delay > 0.0 and len(seen_ids) > 1:
            time.sleep(eff_delay)

        if not raw_path.exists() or force:
            try:
                meta = parse_player_profile(player_url, retries=retries, backoff_seconds=backoff_seconds)
            except Exception as exc:
                print(f"   [ERROR] Profil-Parse fehlgeschlagen fuer {player_id}: {exc}")
                stats["failed"].append({"player_id": player_id, "url": player_url, "reason": f"profile_parse: {exc}"})
                return

            img_url = meta.get("img_url")
            if not img_url:
                print(f"   [WARN] Kein Bild im Profil von {player_id} gefunden.")
                stats["failed"].append({"player_id": player_id, "url": player_url, "reason": "no_img_url_in_profile"})
                return

            print(f"   Download: {img_url}")
            ok, reason = download_binary(
                img_url,
                raw_path,
                retries=retries,
                backoff_seconds=backoff_seconds,
            )
            if not ok:
                if reason.startswith("placeholder_"):
                    stats["skipped_placeholder"].append({"player_id": player_id, "url": img_url, "reason": reason})
                else:
                    stats["failed"].append({"player_id": player_id, "url": img_url, "reason": reason})
                return

            was_newly_downloaded = True
            stats["newly_downloaded"].append(player_id)
        else:
            print(f"   [CACHE] Rohbild bereits vorhanden: {raw_path.name}")
            stats["cached"].append(player_id)
            try:
                meta = parse_player_profile(player_url, retries=retries, backoff_seconds=backoff_seconds)
            except Exception as exc:
                print(f"   [WARN] Metadaten-Refresh fuer cached {player_id} uebersprungen: {exc}")

        # Roh-Metadaten sammeln & fehlende Basis-Felder in bestehender Player-JSON ergaenzen
        if meta:
            raw_meta_entries[player_id] = {
                **meta,
                "profile_url": player_url,
                "raw_file": raw_path.name,
            }
            sync_missing_player_metadata_ssot(club_id, player_id, meta, league=league)

        # 2. Direktes Head Baking via team_cropper (strikt Elastic + preserve_hair!)
        if crop and raw_path.exists():
            h_cm = meta.get("height_cm") if meta else None
            num = meta.get("number") if meta else None
            role = meta.get("role") if meta else None
            foot = meta.get("preferred_foot") if meta else None

            try:
                res = process_portrait(
                    img_path=str(raw_path),
                    output_dir=str(heads_dir),
                    player_name=player_id,
                    club_name=club_id,
                    league_name=league,
                    force=force,
                    align_mode="elastic",
                    preserve_hair=True,
                    custom_height_cm=h_cm,
                    custom_number=num,
                    custom_role=role,
                    custom_preferred_foot=foot,
                )
            except Exception as exc:
                print(f"   [ERROR] Crop fehlgeschlagen fuer {player_id}: {exc}")
                stats["failed"].append({"player_id": player_id, "url": player_url, "reason": f"crop_error: {exc}"})
                return

            if res:
                processed_players.append(res)
            else:
                # Kein Gesicht erkannt -> als Platzhalter werten & frisch geladenes Dummy-File bereinigen
                print(f"   [PLACEHOLDER] Kein Gesicht im Bild erkannt fuer {player_id} -> als Platzhalter markiert.")
                if was_newly_downloaded:
                    if player_id in stats["newly_downloaded"]:
                        stats["newly_downloaded"].remove(player_id)
                    try:
                        raw_path.unlink()
                    except OSError:
                        pass
                stats["skipped_placeholder"].append({
                    "player_id": player_id,
                    "url": (meta or {}).get("img_url") or player_url,
                    "reason": "no_face_detected_during_crop",
                })
        else:
            processed_players.append({
                "name": player_id,
                "raw_path": str(raw_path),
                "meta": meta,
            })

    # 1. Kaderspieler von der Kaderseite verarbeiten
    for idx, path in enumerate(player_paths, 1):
        if limit and len(processed_players) >= limit:
            print(f"[SCOUT] Limit von {limit} Spielern erreicht.")
            break

        slug = path.strip("/").split("_")[0]
        player_id = resolve_player_id(slug, club_id, league=league, seen_ids=seen_ids)
        seen_ids.add(player_id)

        player_url = f"https://www.ligainsider.de{path}"
        _process_single_player(player_id, slug, player_url, f"[{idx}/{len(player_paths)}]")

    # 2. Fallback: Pruefe fehlende Kaderspieler aus SSOT club.json (KEIN Legacy-Fallback!)
    ssot_club_file = _club_cfg_path(club_id, league)
    if ssot_club_file.is_file():
        try:
            club_data = json.loads(ssot_club_file.read_text(encoding="utf-8"))
            roster = club_data.get("roster", {}) or {}
            mandatory_players = set(roster.get("field_players", []) + roster.get("goalkeepers", []))
            missing_mandatory = sorted(mandatory_players - seen_ids)

            if missing_mandatory:
                print(f"\n[SCOUT] Pruefe {len(missing_mandatory)} im SSOT club.json Roster definierte Spieler via Einzelsuche...")
                for missing_id in missing_mandatory:
                    if limit and len(processed_players) >= limit:
                        break
                    # Bereits vorhandenes Rohbild erkennen
                    existing_m = _find_existing_raw_file(raw_dir, missing_id)
                    if existing_m is not None and not force:
                        print(f"   [CACHE] Roster-Spieler '{missing_id}' bereits vorhanden: {existing_m.name}")
                        seen_ids.add(missing_id)
                        stats["cached"].append(missing_id)
                        if crop:
                            res = process_portrait(
                                img_path=str(existing_m),
                                output_dir=str(heads_dir),
                                player_name=missing_id,
                                club_name=club_id,
                                league_name=league,
                                force=force,
                                align_mode="elastic",
                                preserve_hair=True,
                            )
                            if res:
                                processed_players.append(res)
                        else:
                            processed_players.append({"name": missing_id, "raw_path": str(existing_m), "meta": None})
                        continue

                    print(f"\n   [SEARCH] Suche LigaInsider-Profil fuer Roster-Spieler '{missing_id}'...")
                    search_res = search_ligainsider_player(
                        missing_id,
                        retries=retries,
                        backoff_seconds=backoff_seconds,
                    )
                    if not search_res:
                        stats["failed"].append({
                            "player_id": missing_id,
                            "url": f"search:{missing_id}",
                            "reason": "not_found_in_ligainsider_search",
                        })
                        continue
                    p_url, p_name = search_res
                    print(f"   [FOUND] Gefunden: {p_name} -> {p_url}")
                    seen_ids.add(missing_id)
                    _process_single_player(missing_id, missing_id, p_url, "[ROSTER]")
        except Exception as e:
            print(f"[WARN] Konnte SSOT club.json ({ssot_club_file}) nicht pruefen: {e}")
    else:
        print(f"[INFO] SSOT club.json nicht vorhanden ({ssot_club_file}) -> ueberspringe Roster-Fallback.")

    # Roh-Metadaten bei --no-crop (oder allgemein) sicher in assets/raw/raw_meta.json ablegen
    if not crop and raw_meta_entries:
        _save_raw_meta_ssot(raw_dir, raw_meta_entries)

    # 3. Startaufstellung aktualisieren (optional abschaltbar per --no-lineup)
    if update_lineup:
        try:
            fetch_and_update_club_lineup(
                club_id,
                league=league,
                retries=retries,
                backoff_seconds=backoff_seconds,
            )
        except Exception as e:
            print(f"   [WARN] Fehler beim Aktualisieren der Startaufstellung fuer {club_id}: {e}")
    else:
        print(f"   [LINEUP] Uebersprungen (--no-lineup aktiv).")

    # 4. Squad Overview generieren (nur in SSOT heads_dir)
    overview_path = None
    if crop and processed_players:
        valid_items = [p for p in processed_players if "head_path" in p and os.path.exists(p["head_path"])]
        if valid_items:
            print(f"\n[SCOUT] Generiere Squad Overview fuer {len(valid_items)} Spieler...")
            overview_path = generate_squad_overview(str(heads_dir), club_id, valid_items, league_name=league)

    # 5. Transparenter Club-Abschlussbericht
    print(f"\n=======================================================")
    print(f"[SCOUT] ABGESCHLOSSEN: '{club_id}' ({league})")
    print(f"        Neu geladen ({len(stats['newly_downloaded'])}):     {', '.join(stats['newly_downloaded']) or '-'}")
    print(f"        Cached ({len(stats['cached'])}):           {len(stats['cached'])} Spieler")
    print(f"        Platzhalter ({len(stats['skipped_placeholder'])}):     {', '.join(x['player_id'] for x in stats['skipped_placeholder']) or '-'}")
    print(f"        Fehlgeschlagen ({len(stats['failed'])}):  {len(stats['failed'])}")
    for fail in stats["failed"]:
        print(f"          - {fail['player_id']}: {fail['reason']} ({fail['url']})")
    if overview_path:
        print(f"        Squad Overview:      {overview_path}")
    print(f"=======================================================\n")

    return {
        "club_id": club_id,
        "processed_count": len(processed_players),
        "players": processed_players,
        "overview_path": overview_path,
        "stats": stats,
    }


def print_multi_club_summary(results: List[Dict[str, Any]]) -> None:
    """Gibt eine kompakte Gesamt-Uebersichtstabelle fuer --all / --clubs aus."""
    if not results:
        return
    print("\n" + "=" * 96)
    print(f"{'CLUB_ID':<28} {'NEU':>5} {'CACHE':>6} {'PLATZH.':>8} {'FEHLER':>7}  NEUE SPIELER")
    print("-" * 96)
    tot_new = tot_cache = tot_ph = tot_fail = 0
    all_failures: List[Tuple[str, Dict[str, Any]]] = []
    for res in results:
        cid = res.get("club_id", "?")
        st = res.get("stats") or {}
        n_new = len(st.get("newly_downloaded") or [])
        n_cache = len(st.get("cached") or [])
        n_ph = len(st.get("skipped_placeholder") or [])
        n_fail = len(st.get("failed") or [])
        tot_new += n_new
        tot_cache += n_cache
        tot_ph += n_ph
        tot_fail += n_fail
        for f in st.get("failed") or []:
            all_failures.append((cid, f))
        new_preview = ", ".join((st.get("newly_downloaded") or [])[:6])
        if n_new > 6:
            new_preview += f" (+{n_new - 6})"
        print(f"{cid:<28} {n_new:>5} {n_cache:>6} {n_ph:>8} {n_fail:>7}  {new_preview or '-'}")
    print("-" * 96)
    print(f"{'GESAMT':<28} {tot_new:>5} {tot_cache:>6} {tot_ph:>8} {tot_fail:>7}")
    print("=" * 96)
    if all_failures:
        print("\n[FEHLER-DETAILS]")
        for cid, f in all_failures:
            print(f"  - [{cid}] {f['player_id']}: {f['reason']} | {f['url']}")


def _parse_clubs_arg(clubs_arg: Optional[Sequence[str]]) -> List[str]:
    """Unterstuetzt sowohl `--clubs a,b,c` als auch `--clubs a b c`."""
    if not clubs_arg:
        return []
    out: List[str] = []
    for raw in clubs_arg:
        for part in str(raw).split(","):
            cid = part.strip().lower()
            if cid and cid not in out:
                out.append(cid)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="OverTurbo LigaInsider Scout & Head Baker (SSOT + Elastic Edition)"
    )
    parser.add_argument(
        "--club",
        type=str,
        default="werder_bremen",
        help="Einzelne Vereins-ID (z.B. werder_bremen, vfb_stuttgart). Default: werder_bremen",
    )
    parser.add_argument(
        "--clubs",
        nargs="+",
        default=None,
        help="Gezielte Auswahl mehrerer Vereine (kommagetrennt oder per Leerzeichen, z.B. --clubs bayern_muenchen,rb_leipzig)",
    )
    parser.add_argument(
        "--league",
        type=str,
        default="bundesliga",
        help="Liga-Ordner (Default: bundesliga)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Alle 18 Bundesliga-Vereine der Saison 26/27 nacheinander scouten",
    )
    parser.add_argument(
        "--crop",
        action="store_true",
        default=True,
        help="Fuehrt direkt Elastic Alignment, Rembg und Head Baking durch (Default: True)",
    )
    parser.add_argument(
        "--no-crop",
        action="store_false",
        dest="crop",
        help="Nur Rohbilder und Metadaten herunterladen ohne Head Baking",
    )
    parser.add_argument(
        "--no-lineup",
        action="store_true",
        default=False,
        help="Ueberspringt fetch_and_update_club_lineup() (schuetzt club.json waehrend laufender Render-Batches)",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Bestehende Bilder und Texturen ueberschreiben",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximale Anzahl an Spielern pro Verein (fuer schnelle Tests)",
    )
    parser.add_argument(
        "--search",
        type=str,
        default=None,
        help="Sucht einen einzelnen Spieler via LigaInsider Suche",
    )

    args = parser.parse_args()

    if args.search:
        res = search_ligainsider_player(args.search)
        if res:
            print(f"Gefunden: {res[1]} -> {res[0]}")
            meta = parse_player_profile(res[0])
            print(json.dumps(meta, indent=2, ensure_ascii=False))
        else:
            print(f"Kein Spieler fuer '{args.search}' gefunden.")
        return

    update_lineup = not bool(args.no_lineup)
    target_clubs: List[str]
    if args.all:
        target_clubs = list(LIGAINSIDER_CLUBS.keys())
    elif args.clubs:
        target_clubs = _parse_clubs_arg(args.clubs)
    else:
        target_clubs = [args.club]

    results: List[Dict[str, Any]] = []
    for cid in target_clubs:
        res = scout_club(
            cid,
            crop=args.crop,
            force=args.force,
            limit=args.limit,
            league=args.league,
            update_lineup=update_lineup,
        )
        results.append(res)

    if len(results) > 1:
        print_multi_club_summary(results)


if __name__ == "__main__":
    main()
