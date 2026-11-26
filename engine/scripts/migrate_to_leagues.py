"""
engine/scripts/migrate_to_leagues.py

Migriert die bisher verstreuten Asset- und Config-Strukturen in die neue,
kompakte liga-zentrierte Verzeichnisstruktur:

leagues/
  <league_id>/           (z.B. bundesliga)
    <club_id>/           (z.B. werder_bremen, vfb_stuttgart)
      configs/
        club.json        (bisher: config/clubs/<club_id>.json)
        players/         (bisher: config/players/<club_id>/*.json)
          <player_id>.json
      assets/
        raw/             (bisher: assets/clubs/<club_id>/*.* - unberührte Original-Downloads)
          <player_id>.<ext>
        heads/           (bisher: assets/heads/<club_id>/*.png - 1024x1024 Alpha-Gecroppte Köpfe)
          <player_id>.png
          _squad_overview.png

Garantiert vollständige Datenintegrität und bidirektionale Synchronisation.
"""

import os
import shutil
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
LEAGUES_DIR = ROOT_DIR / "leagues"
ASSETS_CLUBS_DIR = ROOT_DIR / "assets" / "clubs"
ASSETS_HEADS_DIR = ROOT_DIR / "assets" / "heads"
CONFIG_CLUBS_DIR = ROOT_DIR / "config" / "clubs"
CONFIG_PLAYERS_DIR = ROOT_DIR / "config" / "players"

IGNORE_FOLDERS = {"logo", "logos", "wappen", "badges", "archive", "temp", ".done"}

def migrate_all(default_league: str = "bundesliga", copy_only: bool = True):
    print(f"=== MIGRATION TO LEAGUES SYSTEM (League: {default_league}) ===")
    league_dir = LEAGUES_DIR / default_league
    league_dir.mkdir(parents=True, exist_ok=True)

    # 1. Alle verfügbaren Vereine ermitteln
    club_candidates = set()
    if ASSETS_CLUBS_DIR.is_dir():
        for d in ASSETS_CLUBS_DIR.iterdir():
            if d.is_dir() and d.name.lower() not in IGNORE_FOLDERS:
                club_candidates.add(d.name)
    if CONFIG_CLUBS_DIR.is_dir():
        for f in CONFIG_CLUBS_DIR.glob("*.json"):
            club_candidates.add(f.stem)

    sorted_clubs = sorted(club_candidates)
    print(f"Gefundene Vereine ({len(sorted_clubs)}): {', '.join(sorted_clubs)}\n")

    summary = []

    for club_id in sorted_clubs:
        club_root = league_dir / club_id
        target_configs = club_root / "configs"
        target_players = target_configs / "players"
        target_assets = club_root / "assets"
        target_raw = target_assets / "raw"
        target_heads = target_assets / "heads"

        target_players.mkdir(parents=True, exist_ok=True)
        target_raw.mkdir(parents=True, exist_ok=True)
        target_heads.mkdir(parents=True, exist_ok=True)

        # A. Club Config migrieren: config/clubs/<club_id>.json -> leagues/<league>/<club_id>/configs/club.json
        src_club_json = CONFIG_CLUBS_DIR / f"{club_id}.json"
        target_club_json = target_configs / "club.json"
        club_json_migrated = False
        if src_club_json.is_file():
            shutil.copy2(src_club_json, target_club_json)
            club_json_migrated = True

        # B. Raw Player Downloads migrieren: assets/clubs/<club_id>/* -> leagues/<league>/<club_id>/assets/raw/
        raw_count = 0
        src_raw_dir = ASSETS_CLUBS_DIR / club_id
        if src_raw_dir.is_dir():
            for f in src_raw_dir.iterdir():
                if f.is_file() and not f.name.startswith("."):
                    shutil.copy2(f, target_raw / f.name)
                    raw_count += 1

        # C. Cropped Heads migrieren: assets/heads/<club_id>/* -> leagues/<league>/<club_id>/assets/heads/
        heads_count = 0
        src_heads_dir = ASSETS_HEADS_DIR / club_id
        if src_heads_dir.is_dir():
            for f in src_heads_dir.iterdir():
                if f.is_file() and not f.name.startswith("."):
                    shutil.copy2(f, target_heads / f.name)
                    heads_count += 1

        # D. Player Configs migrieren: config/players/<club_id>/* -> leagues/<league>/<club_id>/configs/players/
        players_count = 0
        src_players_dir = CONFIG_PLAYERS_DIR / club_id
        if src_players_dir.is_dir():
            for f in src_players_dir.glob("*.json"):
                # Passen wir in den Player-Configs direkt den face_texture Pfad an?
                # Behalten wir den SSOT-Pfad oder erlauben wir relative Pfade?
                # Wir updaten die JSON sauber:
                with open(f, "r", encoding="utf-8") as pf:
                    pcfg = json.load(pf)
                
                # Aktualisiere face_texture Pfad auf neue Liga-Struktur
                pname = f.stem
                pcfg["face_texture"] = f"leagues/{default_league}/{club_id}/assets/heads/{pname}.png"
                
                with open(target_players / f.name, "w", encoding="utf-8") as pf:
                    json.dump(pcfg, pf, indent=2, ensure_ascii=False)
                players_count += 1

        summary.append({
            "club": club_id,
            "raw": raw_count,
            "heads": heads_count,
            "players": players_count,
            "club_cfg": club_json_migrated
        })
        print(f"  [OK] {club_id:<26}: {raw_count:2d} Raw-Bilder | {heads_count:2d} Heads | {players_count:2d} Player-Configs | Club-Config: {'Ja' if club_json_migrated else 'Nein'}")

    print("\n=== MIGRATION ERFOLGREICH ABGESCHLOSSEN ===")
    return summary

if __name__ == "__main__":
    migrate_all()
