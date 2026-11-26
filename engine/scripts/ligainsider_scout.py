# -*- coding: utf-8 -*-
"""
OverTurbo LigaInsider Scout & Studio Cutout Crawler
===================================================
Automatisierter Crawler und Portraet-Extraktor fuer die 18 Bundesliga-Klubs (Saison 26/27).
Extrahiert hochaufloesende DFL/Getty-Studio-Freisteller auf reinweissem Hintergrund
(https://cdn.ligainsider.de/images/player/team/large/...), Trikotnummern, Koerpergroessen
und Positionen direkt aus den Spielerprofilen auf ligainsider.de.

Pipeline-Schritte:
1. Squad Scraping: Laedt Kader-Uebersicht des Vereins (/sv-werder-bremen/2/kader/)
2. Profil-Parsing: Extrahiert Metadaten (Name, Groesse, Nummer, Rolle, Bild-URL)
3. Fallback-Suche: Sucht fehlende Kaderspieler via LigaInsider POST-Suche (/search/)
4. Asset Download: Speichert Rohbilder in assets/clubs/<club_id>/<player_id>.jpg
5. Head Baking: Richtet via MTCNN die UV-Landmarks aus, ermittelt Haut-/Haarfarbe,
   bereinigt Alpha mit rembg und exportiert 1024x1024 Head-PNGs in assets/heads/<club_id>/
6. Squad Overview: Generiert _squad_overview.png als visuellen Qualitaetsnachweis.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def fetch_url(url: str, timeout: int = 15) -> str:
    """Laedt eine URL mit Standard-Browser-Headern herunter."""
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def download_binary(url: str, dest_path: Path, timeout: int = 15) -> bool:
    """Laedt eine Binaerdatei herunter und speichert sie atomar ab."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not url.startswith("http"):
        if url.startswith("//"):
            url = "https:" + url
        else:
            url = "https://www.ligainsider.de" + url

    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < 1000:
            print(f"   [WARN] Datei zu klein ({len(data)} bytes): {url}")
            return False
        dest_path.write_bytes(data)
        return True
    except Exception as e:
        print(f"   [ERROR] Download fehlgeschlagen fuer {url}: {e}")
        return False


def parse_player_profile(player_url: str) -> Dict[str, Any]:
    """
    Parst eine LigaInsider-Spielerprofilseite:
    - full_name
    - number
    - height_cm
    - role ("gk" oder "outfield")
    - position_str
    - img_url
    """
    html = fetch_url(player_url)

    # 1. Bild-URL aus .player_photo_holder
    img_match = re.search(
        r'<div class="player_photo_holder"[^>]*>\s*<img[^>]+src=[\"\']([^\"\']+)[\"\']',
        html,
    )
    img_url = img_match.group(1).strip() if img_match else None
    if img_url and img_url.startswith("//"):
        img_url = "https:" + img_url
    elif img_url and not img_url.startswith("http"):
        img_url = "https://www.ligainsider.de" + img_url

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

    # 6. Starker Fuß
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


def search_ligainsider_player(query: str) -> Optional[Tuple[str, str]]:
    """
    Fuehrt eine LigaInsider POST-Suche fuer einen Spielernamen durch.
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
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        matches = re.findall(r'href=[\"\'](/[^/\"\'_]+_[0-9]+/)[\"\'][^>]*>(.*?)</a>', html, re.S)
        if matches:
            clean_name = re.sub(r'<[^>]+>', '', matches[0][1]).strip()
            return f"https://www.ligainsider.de{matches[0][0]}", clean_name
    except Exception as e:
        print(f"   [WARN] Suche nach '{query}' fehlgeschlagen: {e}")
    return None


def resolve_player_id(raw_slug: str, club_id: str, league: str = "bundesliga") -> str:
    """
    Bestimmt die kanonische OverTurbo player_id fuer einen LigaInsider Slug:
    1. Prueft Alias-Tabelle (z.B. marco-gruell -> grull)
    2. Prueft ob Nachname bereits in leagues/<league>/<club_id>/configs/players/ oder config/players/<club_id>/ existiert
    3. Prueft ob Nachname in club.json Roster existiert
    4. Faellt zurueck auf normalisierten Nachnamen oder Einzelslug
    """
    slug = raw_slug.lower().strip()
    if slug in KNOWN_NAME_ALIASES:
        return KNOWN_NAME_ALIASES[slug]

    tokens = [t for t in slug.split("-") if t]
    last_token = tokens[-1] if tokens else slug

    if last_token in KNOWN_NAME_ALIASES:
        return KNOWN_NAME_ALIASES[last_token]

    # Pruefe existierende Player-Configs des Vereins in leagues/ und config/
    leagues_players_dir = REPO_ROOT / "leagues" / league / club_id / "configs" / "players"
    club_players_dir = REPO_ROOT / "config" / "players" / club_id
    for pdir in (leagues_players_dir, club_players_dir):
        if pdir.is_dir():
            if (pdir / f"{last_token}.json").exists():
                return last_token
            full_us = "_".join(tokens)
            if (pdir / f"{full_us}.json").exists():
                return full_us

    # Pruefe Club-Config Roster
    leagues_club_cfg = REPO_ROOT / "leagues" / league / club_id / "configs" / "club.json"
    club_cfg_file = REPO_ROOT / "config" / "clubs" / f"{club_id}.json"
    for cfile in (leagues_club_cfg, club_cfg_file):
        if cfile.is_file():
            try:
                cfg = json.loads(cfile.read_text(encoding="utf-8"))
                roster = cfg.get("roster", {})
                field_players = roster.get("field_players", [])
                gks = roster.get("goalkeepers", [])
                all_roster = set(field_players + gks)
                if last_token in all_roster:
                    return last_token
            except Exception:
                pass

    # Normalisierter Default
    return clean_player_name(last_token)


def fetch_and_update_club_lineup(club_id: str, league: str = "bundesliga") -> Optional[Dict[str, Any]]:
    """
    Parst die voraussichtliche Startaufstellung (Taktik-Reihen) direkt von der LigaInsider-Vereinsseite
    (z. B. https://www.ligainsider.de/sv-werder-bremen/2/) und aktualisiert 'squad' sowie 'roster'
    in leagues/<league>/<club_id>/configs/club.json und config/clubs/<club_id>.json auf den aktuellen Stand der Saison 26/27.
    """
    if club_id not in LIGAINSIDER_CLUBS:
        return None

    club_path = LIGAINSIDER_CLUBS[club_id]
    url = f"https://www.ligainsider.de/{club_path}/"
    try:
        html = fetch_url(url)
    except Exception as e:
        print(f"   [WARN] Konnte Vereinsseite fuer {club_id} nicht laden: {e}")
        return None

    row_pattern = r'<div class="player_position_row[^"]*">(.*?)(?=(?:<div class="player_position_row|<div class="lineup_bench|<div class="bench"|<div id="bench"|$))'
    row_blocks = re.findall(row_pattern, html, re.S)
    if len(row_blocks) < 3:
        return None

    tactical_lines: List[List[str]] = []
    for r in row_blocks[:5]:
        players = re.findall(
            r'<div class="player_name"><a href="(/[^/\"\'_]+_[0-9]+/)" itemprop="athlete">([^<]+)</a></div>',
            r,
        )
        row_players: List[str] = []
        seen = set()
        for link, _name in players:
            slug = link.strip("/").split("_")[0]
            pid = resolve_player_id(slug, club_id, league=league)
            if pid not in seen:
                seen.add(pid)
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

    # Sekundaere Konkurrenten bei Doppelbesetzungen herausfiltern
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

    leagues_cfg_file = REPO_ROOT / "leagues" / league / club_id / "configs" / "club.json"
    club_cfg_file = REPO_ROOT / "config" / "clubs" / f"{club_id}.json"
    club_data: Dict[str, Any] = {}
    load_source = leagues_cfg_file if leagues_cfg_file.is_file() else club_cfg_file
    if load_source.is_file():
        try:
            club_data = json.loads(load_source.read_text(encoding="utf-8"))
        except Exception:
            pass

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

    roster = club_data.get("roster", {})
    if not roster.get("gk") or roster.get("gk") in ("zetterer", "ducksch"):
        roster["gk"] = gk
    roster["match_squad_gk"] = [gk]

    club_data["roster"] = roster

    if leagues_cfg_file.parent.is_dir():
        leagues_cfg_file.write_text(json.dumps(club_data, indent=2, ensure_ascii=False), encoding="utf-8")
    club_cfg_file.parent.mkdir(parents=True, exist_ok=True)
    club_cfg_file.write_text(json.dumps(club_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"   [LINEUP] Startaufstellung fuer {club_id} aktualisiert: Formation {formation}, GK {gk}")
    return club_data["squad"]


def scout_club(
    club_id: str,
    crop: bool = True,
    force: bool = False,
    limit: Optional[int] = None,
    league: str = "bundesliga",
) -> Dict[str, Any]:
    """
    Scoutet den Kader eines Vereins ueber LigaInsider, laedt Studio-Portraits
    herunter und verarbeitet sie optional direkt zu 1024x1024 Head-PNGs
    in leagues/<league>/<club_id>/ (mit Mirroring nach assets/heads/ und config/players/).
    """
    if club_id not in LIGAINSIDER_CLUBS:
        raise ValueError(
            f"Unbekannter Verein '{club_id}'. Verfuegbare Vereine: {list(LIGAINSIDER_CLUBS.keys())}"
        )

    club_path = LIGAINSIDER_CLUBS[club_id]
    squad_url = f"https://www.ligainsider.de/{club_path}/kader/"
    print(f"\n=======================================================")
    print(f"[SCOUT] Starte LigaInsider Scouting fuer '{club_id}' ({league})")
    print(f"        URL: {squad_url}")
    print(f"=======================================================")

    squad_html = fetch_url(squad_url)
    player_paths = sorted(set(re.findall(r'href=[\"\'](/[^/\"\'_]+_[0-9]+/)[\"\']', squad_html)))
    print(f"[SCOUT] {len(player_paths)} Spieler im Kader gefunden.")

    raw_dir = REPO_ROOT / "leagues" / league / club_id / "assets" / "raw"
    heads_dir = REPO_ROOT / "leagues" / league / club_id / "assets" / "heads"
    raw_dir.mkdir(parents=True, exist_ok=True)
    heads_dir.mkdir(parents=True, exist_ok=True)

    legacy_raw_dir = REPO_ROOT / "assets" / "clubs" / club_id
    legacy_heads_dir = REPO_ROOT / "assets" / "heads" / club_id
    legacy_raw_dir.mkdir(parents=True, exist_ok=True)
    legacy_heads_dir.mkdir(parents=True, exist_ok=True)

    processed_players: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    # 1. Kaderspieler von der Kaderseite verarbeiten
    for idx, path in enumerate(player_paths, 1):
        if limit and len(processed_players) >= limit:
            print(f"[SCOUT] Limit von {limit} Spielern erreicht.")
            break

        slug = path.strip("/").split("_")[0]
        player_id = resolve_player_id(slug, club_id, league=league)
        if player_id in seen_ids:
            continue
        seen_ids.add(player_id)

        player_url = f"https://www.ligainsider.de{path}"
        print(f"\n[{idx}/{len(player_paths)}] {player_id.upper()} ({slug})")
        print(f"   Profil: {player_url}")

        raw_path = raw_dir / f"{player_id}.jpg"
        meta: Optional[Dict[str, Any]] = None

        if not raw_path.exists() or force:
            try:
                meta = parse_player_profile(player_url)
                if meta["img_url"]:
                    print(f"   Download: {meta['img_url']}")
                    ok = download_binary(meta["img_url"], raw_path)
                    if not ok:
                        print(f"   [WARN] Konnte Bild fuer {player_id} nicht laden.")
                        continue
                    # Auch im Legacy-Verzeichnis spiegeln
                    try:
                        import shutil
                        shutil.copy2(raw_path, legacy_raw_dir / f"{player_id}.jpg")
                    except Exception:
                        pass
                else:
                    print(f"   [WARN] Kein Bild im Profil von {player_id} gefunden.")
                    continue
            except Exception as e:
                print(f"   [ERROR] Fehler beim Parsen von {player_id}: {e}")
                continue
        else:
            print(f"   [CACHE] Rohbild bereits vorhanden: {raw_path.name}")
            # Lade Metadaten bei Bedarf fuer Config-Sync
            try:
                meta = parse_player_profile(player_url)
            except Exception:
                pass

        # 2. Direktes Head Baking via team_cropper
        if crop and raw_path.exists():
            h_cm = meta.get("height_cm") if meta else None
            num = meta.get("number") if meta else None
            role = meta.get("role") if meta else None

            res = process_portrait(
                img_path=str(raw_path),
                output_dir=str(heads_dir),
                player_name=player_id,
                club_name=club_id,
                league_name=league,
                force=force,
                custom_height_cm=h_cm,
                custom_number=num,
                custom_role=role,
                custom_preferred_foot=meta.get("preferred_foot") if meta else None,
            )
            if res:
                processed_players.append(res)
        else:
            processed_players.append({
                "name": player_id,
                "raw_path": str(raw_path),
                "meta": meta,
            })

    # 3. Fallback: Pruefe ob Kaderspieler aus club.json fehlen (z.B. Ducksch, Zetterer)
    leagues_cfg_file = REPO_ROOT / "leagues" / league / club_id / "configs" / "club.json"
    club_cfg_file = REPO_ROOT / "config" / "clubs" / f"{club_id}.json"
    c_source = leagues_cfg_file if leagues_cfg_file.is_file() else club_cfg_file

    if c_source.is_file():
        try:
            club_data = json.loads(c_source.read_text(encoding="utf-8"))
            roster = club_data.get("roster", {})
            mandatory_players = set(roster.get("field_players", []) + roster.get("goalkeepers", []))
            missing_mandatory = mandatory_players - seen_ids

            if missing_mandatory:
                print(f"\n[SCOUT] Pruefe {len(missing_mandatory)} im Club-Roster definierte Spieler via Einzelsuche...")
                for missing_id in sorted(missing_mandatory):
                    if limit and len(processed_players) >= limit:
                        break
                    print(f"\n   [SEARCH] Suche LigaInsider-Profil fuer Roster-Spieler '{missing_id}'...")
                    search_res = search_ligainsider_player(missing_id)
                    if not search_res:
                        continue
                    p_url, p_name = search_res
                    print(f"   [FOUND] Gefunden: {p_name} -> {p_url}")
                    raw_path = raw_dir / f"{missing_id}.jpg"

                    try:
                        meta = parse_player_profile(p_url)
                        if meta["img_url"] and (not raw_path.exists() or force):
                            download_binary(meta["img_url"], raw_path)
                            try:
                                import shutil
                                shutil.copy2(raw_path, legacy_raw_dir / f"{missing_id}.jpg")
                            except Exception:
                                pass

                        if crop and raw_path.exists():
                            res = process_portrait(
                                img_path=str(raw_path),
                                output_dir=str(heads_dir),
                                player_name=missing_id,
                                club_name=club_id,
                                league_name=league,
                                force=force,
                                custom_height_cm=meta.get("height_cm"),
                                custom_number=meta.get("number"),
                                custom_role=meta.get("role"),
                                custom_preferred_foot=meta.get("preferred_foot"),
                            )
                            if res:
                                processed_players.append(res)
                                seen_ids.add(missing_id)
                    except Exception as e:
                        print(f"   [ERROR] Fehler beim Verarbeiten von Suchergebnis {missing_id}: {e}")
        except Exception as e:
            print(f"[WARN] Konnte Club-Config {c_source.name} nicht pruefen: {e}")

    # 4. Startaufstellung (Lineup & Formation) von LigaInsider aktualisieren
    try:
        fetch_and_update_club_lineup(club_id, league=league)
    except Exception as e:
        print(f"   [WARN] Fehler beim Aktualisieren der Startaufstellung fuer {club_id}: {e}")

    # 5. Squad Overview generieren
    overview_path = None
    if crop and processed_players:
        valid_items = [p for p in processed_players if "head_path" in p and os.path.exists(p["head_path"])]
        if valid_items:
            print(f"\n[SCOUT] Generiere Squad Overview fuer {len(valid_items)} Spieler...")
            overview_path = generate_squad_overview(str(heads_dir), club_id, valid_items, league_name=league)

    print(f"\n=======================================================")
    print(f"[SCOUT] ABGESCHLOSSEN: '{club_id}'")
    print(f"        Spieler verarbeitet: {len(processed_players)}")
    if overview_path:
        print(f"        Squad Overview:      {overview_path}")
    print(f"=======================================================\n")

    return {
        "club_id": club_id,
        "processed_count": len(processed_players),
        "players": processed_players,
        "overview_path": overview_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="OverTurbo LigaInsider Scout & Head Baker"
    )
    parser.add_argument(
        "--club",
        type=str,
        default="werder_bremen",
        help="Vereins-ID (z.B. werder_bremen, vfb_stuttgart). Default: werder_bremen",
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
        help="Fuehrt direkt MTCNN Alignment, Rembg und Head Baking durch (Default: True)",
    )
    parser.add_argument(
        "--no-crop",
        action="store_false",
        dest="crop",
        help="Nur Bilder und Metadaten herunterladen ohne Head Baking",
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

    if args.all:
        for cid in LIGAINSIDER_CLUBS:
            scout_club(cid, crop=args.crop, force=args.force, limit=args.limit, league=args.league)
    else:
        scout_club(args.club, crop=args.crop, force=args.force, limit=args.limit, league=args.league)


if __name__ == "__main__":
    main()
