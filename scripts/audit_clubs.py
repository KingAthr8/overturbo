#!/usr/bin/env python3
"""
Strikt read-only Club-Audit-Skript für Overturbo (`assets/actions_stylized/`).
Prüft alle (oder ausgewählte) lokalen Klubs auf 5 Ebenen:
  1. Disk- & Frame-Integrität (`<club>/<kit>/<player>/<action>/<CAM_*>/*.webp`)
  2. Bidirektionaler SSOT-Abgleich (`config/players/<club>/*.json` vs. Disk)
  3. Broadcast-UI & Branding (`config/clubs/<club>.json` + Wappen-PNG)
  4. Audio- & Kommentator-Check (`config/engine/pronunciation.json` + TTS-Stolpersteine)
  5. Visuelle Contact Sheets (`tmp/club_audit/sheets/<club>.png`, optional via `--sheets`)

Schreibt niemals in `assets/` oder `config/` — alle Ausgaben gehen ausschließlich in den
Zielordner von `--json-out` (Standard: `tmp/club_audit/`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

STATUS_RANK = {"OK": 0, "WARN": 1, "FAIL": 2}
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
BADGE_CODE_RE = re.compile(r"^[A-Z0-9]{2,4}$")
SUPPORTED_NUMBERS_COLORS = {
    "white", "black", "red", "crimson", "blue", "navy", "yellow", "gold", "green", "orange",
}
REQUIRED_KIT_FIELDS = (
    "shirt", "shorts", "socks", "shirt_pattern", "trim_color", "shorts_trim", "socks_trim", "club_badge",
)
REQUIRED_ROSTER_FIELDS = (
    "field_players", "goalkeepers", "match_squad_gk", "defenders", "midfielders", "attackers",
    "freekick_taker", "penalty_taker", "captain",
)
PLAYER_RENDER_FIELDS = ("face_archetype", "hair", "skin", "number", "role", "render_tier")

PREFERRED_SHEET_ACTIONS = (
    "idle",
    "celebrate",
    "celebration",
    "raise_arms",
    "silly_jump_celebrate",
    "gk_idle",
    "gk_ready",
)
PREFERRED_SHEET_CAMS = (
    "CAM_front",
    "CAM_front_left",
    "CAM_front_right",
)

# Heuristik für mögliche deutsche TTS-Stolpersteine in player_ids
_TRICKY_CLUSTERS = (
    ("chiche", "französische Aussprache"),
    ("cay", "türkisches ç/ay"),
    ("cz", "slawisches cz"),
    ("sz", "slawisches/ungarisches sz"),
    ("dz", "slawisches dz"),
    ("gh", "fremdsprachiges gh"),
    ("gn", "romanisches gn"),
    ("kh", "fremdsprachiges kh"),
    ("zh", "fremdsprachiges zh"),
    ("nj", "slawisches nj"),
    ("lj", "slawisches lj"),
    ("vj", "slawisches vj"),
    ("ou", "französisches/englisches ou"),
    ("eau", "französisches eau"),
    ("eux", "französisches eux"),
    ("q", "ungewöhnliches q"),
    ("wcz", "slawisches wcz"),
    ("y", "fremdsprachiges y"),
)


def max_status(*statuses: str) -> str:
    best = "OK"
    for st in statuses:
        if STATUS_RANK.get(st, 0) > STATUS_RANK[best]:
            best = st
    return best


def discover_local_clubs(root: Path, kits: Sequence[str] = ("home", "gk_home")) -> List[str]:
    """Findet echte Club-Ordner unter `assets/actions_stylized/` (ignoriert `preview`, Dotfiles etc.)."""
    base = root / "assets" / "actions_stylized"
    if not base.is_dir():
        return []
    clubs: List[str] = []
    with os.scandir(base) as it:
        for entry in it:
            if not entry.is_dir() or entry.name.startswith(".") or entry.name == "preview":
                continue
            cpath = Path(entry.path)
            if any((cpath / k).is_dir() for k in kits):
                clubs.append(entry.name)
    return sorted(clubs)


def discover_config_clubs(root: Path) -> List[str]:
    """Findet alle konfigurierten Klubs unter `config/clubs/*.json`."""
    cdir = root / "config" / "clubs"
    if not cdir.is_dir():
        return []
    return sorted([p.stem for p in cdir.glob("*.json") if p.is_file()])


def _check_webp_magic(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(12)
        return len(hdr) >= 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WEBP"
    except OSError:
        return False


def _scan_player_dir(player_dir: Path) -> Dict[str, Any]:
    actions: Dict[str, Dict[str, int]] = {}
    total_webp = 0
    total_bytes = 0
    zero_byte_files: List[str] = []
    sample_candidates: List[Path] = []

    with os.scandir(player_dir) as act_it:
        for act_entry in act_it:
            if not act_entry.is_dir() or act_entry.name.startswith("."):
                continue
            cams: Dict[str, int] = {}
            with os.scandir(act_entry.path) as cam_it:
                for cam_entry in cam_it:
                    if not cam_entry.is_dir() or cam_entry.name.startswith("."):
                        continue
                    cam_count = 0
                    first_webp: Optional[Path] = None
                    with os.scandir(cam_entry.path) as f_it:
                        for f_entry in f_it:
                            if not f_entry.is_file():
                                continue
                            sz = f_entry.stat(follow_symlinks=False).st_size
                            total_bytes += sz
                            if f_entry.name.lower().endswith(".webp"):
                                cam_count += 1
                                total_webp += 1
                                if sz == 0:
                                    zero_byte_files.append(f_entry.path)
                                elif first_webp is None:
                                    first_webp = Path(f_entry.path)
                    cams[cam_entry.name] = cam_count
                    if first_webp is not None:
                        sample_candidates.append(first_webp)
            actions[act_entry.name] = cams

    # Stichproben-Header-Check (bei kleinen Fixtures alle, sonst 3 repräsentative Samples)
    invalid_headers: List[str] = []
    if len(sample_candidates) <= 12:
        to_check = sample_candidates
    else:
        idxs = {0, len(sample_candidates) // 2, len(sample_candidates) - 1}
        to_check = [sample_candidates[i] for i in sorted(idxs)]
    for sp in to_check:
        if not _check_webp_magic(sp):
            invalid_headers.append(str(sp))

    all_cams: Set[str] = set()
    for cdict in actions.values():
        all_cams.update(cdict.keys())

    return {
        "action_count": len(actions),
        "actions": sorted(actions.keys()),
        "cam_set": sorted(all_cams),
        "actions_detail": actions,
        "webp_count": total_webp,
        "total_bytes": total_bytes,
        "zero_byte_files": zero_byte_files,
        "invalid_webp_headers": invalid_headers,
    }


def scan_club_disk_raw(root: Path, club: str, kits: Sequence[str]) -> Dict[str, Any]:
    """Liest die rohe Disk-Struktur eines Klubs ohne Referenz-Vergleich."""
    cdir = root / "assets" / "actions_stylized" / club
    kit_data: Dict[str, Any] = {}
    total_webp = 0
    total_bytes = 0

    for kit in kits:
        kdir = cdir / kit
        if not kdir.is_dir():
            kit_data[kit] = {
                "exists": False,
                "players": {},
                "stray_dirs": [],
            }
            continue
        players: Dict[str, Any] = {}
        stray_dirs: List[str] = []
        with os.scandir(kdir) as pit:
            for p_entry in sorted(pit, key=lambda e: e.name):
                if not p_entry.is_dir():
                    continue
                if p_entry.name.startswith("."):
                    stray_dirs.append(p_entry.name)
                    continue
                pinfo = _scan_player_dir(Path(p_entry.path))
                players[p_entry.name] = pinfo
                total_webp += pinfo["webp_count"]
                total_bytes += pinfo["total_bytes"]
        kit_data[kit] = {
            "exists": True,
            "players": players,
            "stray_dirs": stray_dirs,
        }

    return {
        "club_id": club,
        "kits": kit_data,
        "total_webp": total_webp,
        "total_bytes": total_bytes,
    }


def compute_reference_baselines(
    raw_scans: Dict[str, Dict[str, Any]],
    kits: Sequence[str],
    preferred_ref_clubs: Sequence[str] = ("schalke_04", "sc_freiburg"),
) -> Dict[str, Dict[str, Any]]:
    """Bestimmt je Kit (`home` / `gk_home`) den Referenz-Standard (Actions, Kameras, Median-WebP)."""
    baselines: Dict[str, Dict[str, Any]] = {}
    for kit in kits:
        ref_players: List[Dict[str, Any]] = []
        ref_source = "modal"
        for rc in preferred_ref_clubs:
            if rc in raw_scans and raw_scans[rc]["kits"].get(kit, {}).get("players"):
                ref_players = list(raw_scans[rc]["kits"][kit]["players"].values())
                ref_source = rc
                break
        if not ref_players:
            for scan in raw_scans.values():
                pdict = scan["kits"].get(kit, {}).get("players") or {}
                ref_players.extend(pdict.values())

        if not ref_players:
            baselines[kit] = {
                "source": "none",
                "actions": [],
                "cams": [],
                "median_webp_per_player": 0,
            }
            continue

        # Aktionen und Kameras, die bei >= 50% der Referenzspieler vorkommen
        act_counts: Counter[str] = Counter()
        cam_counts: Counter[str] = Counter()
        webp_counts: List[int] = []
        for p in ref_players:
            for a in p["actions"]:
                act_counts[a] += 1
            for c in p["cam_set"]:
                cam_counts[c] += 1
            webp_counts.append(p["webp_count"])

        thresh = max(1, math.ceil(len(ref_players) * 0.5))
        ref_actions = sorted([a for a, cnt in act_counts.items() if cnt >= thresh])
        ref_cams = sorted([c for c, cnt in cam_counts.items() if cnt >= thresh])
        med_webp = int(statistics.median(webp_counts)) if webp_counts else 0

        baselines[kit] = {
            "source": ref_source,
            "actions": ref_actions,
            "cams": ref_cams,
            "median_webp_per_player": med_webp,
        }
    return baselines


def audit_disk_and_frames(
    raw_scan: Dict[str, Any],
    baselines: Dict[str, Dict[str, Any]],
    kits: Sequence[str],
) -> Dict[str, Any]:
    """Ebene 1: Disk- & Frame-Integrität gegen den Referenz-Standard."""
    status = "OK"
    issues: List[str] = []
    zero_byte_all: List[str] = []
    invalid_headers_all: List[str] = []
    missing_actions_by_player: Dict[str, List[str]] = {}
    missing_cams_by_player: Dict[str, List[str]] = {}
    frame_deviations: Dict[str, Dict[str, Any]] = {}
    stray_dirs_all: List[str] = []
    kit_counts: Dict[str, int] = {}

    for kit in kits:
        kinfo = raw_scan["kits"].get(kit, {"exists": False, "players": {}, "stray_dirs": []})
        base = baselines.get(kit, {"actions": [], "cams": [], "median_webp_per_player": 0})
        ref_actions = set(base["actions"])
        ref_cams = set(base["cams"])
        med_webp = int(base["median_webp_per_player"])

        if not kinfo["exists"]:
            status = max_status(status, "FAIL")
            issues.append(f"Kit-Ordner '{kit}' fehlt komplett.")
            kit_counts[kit] = 0
            continue

        players = kinfo["players"]
        kit_counts[kit] = len(players)
        if len(players) == 0:
            status = max_status(status, "FAIL")
            issues.append(f"Kit-Ordner '{kit}' enthält 0 Spieler.")

        for sd in kinfo["stray_dirs"]:
            stray_dirs_all.append(f"{kit}/{sd}")
            status = max_status(status, "WARN")
            issues.append(f"Versteckter/fremder Ordner in '{kit}': {sd}")

        for pid, pinfo in players.items():
            pkey = f"{kit}/{pid}"
            if pinfo["zero_byte_files"]:
                zero_byte_all.extend(pinfo["zero_byte_files"])
                status = max_status(status, "FAIL")
                issues.append(f"{pkey}: {len(pinfo['zero_byte_files'])} 0-Byte-.webp-Datei(en)")
            if pinfo["invalid_webp_headers"]:
                invalid_headers_all.extend(pinfo["invalid_webp_headers"])
                status = max_status(status, "FAIL")
                issues.append(f"{pkey}: Ungültiger WEBP-Header ({len(pinfo['invalid_webp_headers'])})")

            miss_act = sorted(ref_actions - set(pinfo["actions"]))
            if miss_act:
                missing_actions_by_player[pkey] = miss_act
                sev = "FAIL" if len(miss_act) > 2 or pinfo["action_count"] == 0 else "WARN"
                status = max_status(status, sev)
                issues.append(f"{pkey}: {len(miss_act)} fehlende Action(s): {', '.join(miss_act[:5])}")

            miss_cam = sorted(ref_cams - set(pinfo["cam_set"]))
            if miss_cam:
                missing_cams_by_player[pkey] = miss_cam
                status = max_status(status, "FAIL")
                issues.append(f"{pkey}: Fehlende Kamera(s): {', '.join(miss_cam)}")

            if med_webp > 0:
                diff_ratio = abs(pinfo["webp_count"] - med_webp) / float(med_webp)
                if diff_ratio > 0.15:
                    frame_deviations[pkey] = {
                        "actual": pinfo["webp_count"],
                        "reference_median": med_webp,
                        "delta_pct": round((pinfo["webp_count"] - med_webp) / float(med_webp) * 100.0, 1),
                    }
                    status = max_status(status, "WARN")
                    issues.append(
                        f"{pkey}: Frame-Abweichung ({pinfo['webp_count']} vs. Ref {med_webp})"
                    )

    return {
        "status": status,
        "kit_player_counts": kit_counts,
        "total_webp": raw_scan["total_webp"],
        "total_bytes": raw_scan["total_bytes"],
        "total_gb": round(raw_scan["total_bytes"] / (1024 ** 3), 2),
        "zero_byte_count": len(zero_byte_all),
        "zero_byte_samples": zero_byte_all[:5],
        "invalid_header_count": len(invalid_headers_all),
        "stray_dirs": stray_dirs_all,
        "missing_actions": missing_actions_by_player,
        "missing_cams": missing_cams_by_player,
        "frame_deviations": frame_deviations,
        "issues": issues,
    }


def audit_ssot_roster(root: Path, club: str, raw_scan: Dict[str, Any]) -> Dict[str, Any]:
    """Ebene 2: Bidirektionaler SSOT-Abgleich (`config/players/<club>/*.json` vs. Disk)."""
    pdir = root / "config" / "players" / club
    status = "OK"
    issues: List[str] = []

    if not pdir.is_dir():
        return {
            "status": "FAIL",
            "config_players_total": 0,
            "core_outfield_expected": 0,
            "core_gk_expected": 0,
            "missing_sprites_home": [],
            "missing_sprites_gk": [],
            "orphan_folders": [],
            "extra_non_core": [],
            "role_mismatches": [],
            "issues": [f"Roster-SSOT-Ordner fehlt: config/players/{club}"],
        }

    all_cfg_roles: Dict[str, str] = {}
    core_outfield: Set[str] = set()
    core_gk: Set[str] = set()

    for jf in sorted(pdir.glob("*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            status = max_status(status, "FAIL")
            issues.append(f"Defekte Player-JSON {jf.name}: {exc}")
            continue
        pid = str(d.get("player_id") or jf.stem).strip()
        role = str(d.get("role") or "outfield").strip().lower()
        tier = str(d.get("render_tier") or "").strip().lower()
        all_cfg_roles[pid] = role
        if tier == "core_15":
            if role == "gk":
                core_gk.add(pid)
            else:
                core_outfield.add(pid)

    disk_home = set((raw_scan["kits"].get("home") or {}).get("players", {}).keys())
    disk_gk = set((raw_scan["kits"].get("gk_home") or {}).get("players", {}).keys())
    stray_home = [f"home/{d}" for d in (raw_scan["kits"].get("home") or {}).get("stray_dirs", [])]
    stray_gk = [f"gk_home/{d}" for d in (raw_scan["kits"].get("gk_home") or {}).get("stray_dirs", [])]

    missing_home = sorted(core_outfield - disk_home)
    missing_gk = sorted(core_gk - disk_gk)
    if missing_home:
        status = max_status(status, "FAIL")
        issues.append(f"Missing Sprites (core_15 home): {', '.join(missing_home)}")
    if missing_gk:
        status = max_status(status, "FAIL")
        issues.append(f"Missing Sprites (core_15 gk_home): {', '.join(missing_gk)}")

    orphan_folders: List[str] = list(stray_home) + list(stray_gk)
    extra_non_core: List[str] = []
    role_mismatches: List[str] = []

    for pid in sorted(disk_home):
        if pid not in all_cfg_roles:
            orphan_folders.append(f"home/{pid}")
        elif all_cfg_roles[pid] == "gk":
            role_mismatches.append(f"home/{pid} (role=gk)")
        elif pid not in core_outfield:
            extra_non_core.append(f"home/{pid}")

    for pid in sorted(disk_gk):
        if pid not in all_cfg_roles:
            orphan_folders.append(f"gk_home/{pid}")
        elif all_cfg_roles[pid] != "gk":
            role_mismatches.append(f"gk_home/{pid} (role={all_cfg_roles[pid]})")
        elif pid not in core_gk:
            extra_non_core.append(f"gk_home/{pid}")

    if orphan_folders:
        status = max_status(status, "FAIL")
        issues.append(f"Orphan-/Stray-Ordner ohne Club-Kader-Eintrag: {', '.join(orphan_folders)}")
    if role_mismatches:
        status = max_status(status, "FAIL")
        issues.append(f"Rollen-Konflikt (GK vs. Feldspieler): {', '.join(role_mismatches)}")
    if extra_non_core:
        status = max_status(status, "WARN")
        issues.append(f"Zusätzliche gerenderte Kader-Spieler (nicht core_15): {', '.join(extra_non_core)}")

    return {
        "status": status,
        "config_players_total": len(all_cfg_roles),
        "core_outfield_expected": len(core_outfield),
        "core_gk_expected": len(core_gk),
        "missing_sprites_home": missing_home,
        "missing_sprites_gk": missing_gk,
        "orphan_folders": orphan_folders,
        "extra_non_core": extra_non_core,
        "role_mismatches": role_mismatches,
        "issues": issues,
    }


def audit_branding(root: Path, club: str) -> Dict[str, Any]:
    """Ebene 3: Broadcast-UI & Branding (Club-JSON, Wappen-PNG, 3-Letter-Code, Farben)."""
    cfile = root / "config" / "clubs" / f"{club}.json"
    status = "OK"
    issues: List[str] = []

    if not cfile.is_file():
        return {
            "status": "FAIL",
            "club_config_exists": False,
            "badge_path": None,
            "badge_bytes": 0,
            "badge_code": None,
            "primary_color": None,
            "secondary_color": None,
            "issues": [f"Club-Config fehlt: config/clubs/{club}.json"],
        }

    try:
        cfg = json.loads(cfile.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {
            "status": "FAIL",
            "club_config_exists": True,
            "badge_path": None,
            "badge_bytes": 0,
            "badge_code": None,
            "primary_color": None,
            "secondary_color": None,
            "issues": [f"Defekte Club-Config: {exc}"],
        }

    if str(cfg.get("club_id") or "") != club:
        status = max_status(status, "FAIL")
        issues.append(f"club_id-Mismatch: '{cfg.get('club_id')}' != '{club}'")

    display_name = str(cfg.get("display_name") or "").strip()
    if not display_name:
        status = max_status(status, "WARN")
        issues.append("display_name fehlt")

    badge_code = str(cfg.get("badge_code") or "").strip()
    if not badge_code or not BADGE_CODE_RE.match(badge_code):
        status = max_status(status, "WARN")
        issues.append(f"Ungültiges/fehlendes 3-Letter-Kürzel badge_code: '{badge_code}'")

    sc = cfg.get("stadium_colors") or {}
    primary = str(sc.get("primary") or "").strip()
    secondary = str(sc.get("secondary") or "").strip()
    home_shirt = str(((cfg.get("kits") or {}).get("home") or {}).get("shirt") or "").strip()

    if not HEX_COLOR_RE.match(primary):
        status = max_status(status, "FAIL")
        issues.append(f"Ungültige stadium_colors.primary: '{primary}'")
    if not HEX_COLOR_RE.match(secondary):
        status = max_status(status, "WARN")
        issues.append(f"Ungültige/fehlende stadium_colors.secondary: '{secondary}'")
    if primary and secondary and primary.lower() == secondary.lower():
        status = max_status(status, "FAIL")
        issues.append(f"Primär- und Sekundärfarbe identisch ({primary})")
    if not HEX_COLOR_RE.match(home_shirt):
        status = max_status(status, "FAIL")
        issues.append(f"Ungültige kits.home.shirt-Farbe: '{home_shirt}'")

    badge_candidates = [
        root / "assets" / "badges" / "stylized" / f"{club}.png",
        root / "assets" / "badges" / f"{club}.png",
    ]
    badge_found: Optional[Path] = None
    badge_bytes = 0
    for cand in badge_candidates:
        if cand.is_file():
            sz = cand.stat().st_size
            if sz > 0:
                badge_found = cand
                badge_bytes = sz
                break
            else:
                badge_found = cand
                badge_bytes = 0
                break

    if badge_found is None or badge_bytes == 0:
        status = max_status(status, "FAIL")
        issues.append(f"Vereinswappen fehlt oder 0 Bytes: assets/badges/stylized/{club}.png")

    return {
        "status": status,
        "club_config_exists": True,
        "display_name": display_name,
        "badge_path": str(badge_found.relative_to(root)) if badge_found else None,
        "badge_bytes": badge_bytes,
        "badge_code": badge_code,
        "primary_color": primary,
        "secondary_color": secondary,
        "home_shirt_color": home_shirt,
        "issues": issues,
    }


def _detect_tts_pitfall(player_id: str) -> Optional[Dict[str, str]]:
    pid = player_id.lower()
    reasons: List[str] = []
    suggestion = pid.replace("_", " ").title()

    # ASCII-Umlaute (ae/oe/ue) mit einfachem Schutz gegen z. B. "neuer", "bauer", "que"
    umlaut_sug = pid
    has_umlaut = False
    if re.search(r"(?<![aeou])ue(?![r]$)", pid) and "que" not in pid and "neuer" not in pid and "bauer" not in pid:
        umlaut_sug = re.sub(r"(?<![aeou])ue", "ü", umlaut_sug)
        has_umlaut = True
    if re.search(r"(?<![aeou])oe", pid):
        umlaut_sug = re.sub(r"(?<![aeou])oe", "ö", umlaut_sug)
        has_umlaut = True
    if re.search(r"(?<![aeou])ae", pid) and "sae" not in pid:
        umlaut_sug = re.sub(r"(?<![aeou])ae", "ä", umlaut_sug)
        has_umlaut = True
    if has_umlaut:
        reasons.append("ASCII-Umlaut (ae/oe/ue)")
        suggestion = umlaut_sug.replace("_", " ").title()

    if "_" in pid or "-" in pid:
        reasons.append("Mehrteiliger Name/Trennzeichen")

    for cluster, desc in _TRICKY_CLUSTERS:
        if cluster in pid:
            # Vermeide generisches "y" bei sehr kurzen oder deutschen Endungen wie bayern
            if cluster == "y" and pid in ("kane", "olise"):
                continue
            reasons.append(desc)
            break

    if not reasons:
        return None
    return {
        "player_id": player_id,
        "reason": "; ".join(reasons),
        "suggested_pronunciation": suggestion,
    }


def audit_config_ssot(root: Path, club: str, strict_full_squad: bool = True) -> Dict[str, Any]:
    """
    Harte Config-SSOT-Prüfung (funktioniert auch ohne lokale Sprites in `--config-only`):
      1. `config/` <-> `leagues/bundesliga/<club>/` Mirror-Sync (club.json + core_15 Spieler)
      2. `core_15`-Vollständigkeit (exakt 14 Outfield + 1 GK bei strict_full_squad)
      3. `squad`-Integrität (10 Feldspieler + 1 GK, gültige Formation, alle in `core_15`)
      4. `roster`-Integrität (alle Pflichtfelder, 14 `field_players`, alle Referenzen in `core_15`)
      5. Kit- & Shader-Vollständigkeit (alle 4 Kits + gültige `numbers_color`)
    """
    status = "OK"
    issues: List[str] = []

    cfile = root / "config" / "clubs" / f"{club}.json"
    lfile = root / "leagues" / "bundesliga" / club / "configs" / "club.json"
    pdir = root / "config" / "players" / club
    lpdir = root / "leagues" / "bundesliga" / club / "configs" / "players"

    if not cfile.is_file():
        return {
            "status": "FAIL",
            "core_outfield": [],
            "core_gk": [],
            "mirror_sync_ok": False,
            "squad_ok": False,
            "roster_ok": False,
            "kits_ok": False,
            "issues": [f"Club-Config fehlt: config/clubs/{club}.json"],
        }

    try:
        cfg = json.loads(cfile.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {
            "status": "FAIL",
            "core_outfield": [],
            "core_gk": [],
            "mirror_sync_ok": False,
            "squad_ok": False,
            "roster_ok": False,
            "kits_ok": False,
            "issues": [f"Defekte Club-Config: {exc}"],
        }

    # 1. Mirror-Sync club.json
    mirror_sync_ok = True
    if not lfile.is_file():
        mirror_sync_ok = False
        status = max_status(status, "FAIL")
        issues.append(f"Leagues-Mirror fehlt: leagues/bundesliga/{club}/configs/club.json")
    else:
        try:
            lcfg = json.loads(lfile.read_text(encoding="utf-8-sig"))
            if cfg != lcfg:
                mirror_sync_ok = False
                status = max_status(status, "FAIL")
                issues.append("Drift zwischen config/clubs/<club>.json und leagues/bundesliga/<club>/configs/club.json")
        except Exception as exc:
            mirror_sync_ok = False
            status = max_status(status, "FAIL")
            issues.append(f"Defekter Leagues-Mirror club.json: {exc}")

    # 2. core_15 Spieler + Player-Mirror-Sync
    core_out: Set[str] = set()
    core_gk: Set[str] = set()
    if not pdir.is_dir():
        status = max_status(status, "FAIL")
        issues.append(f"Player-Config-Ordner fehlt: config/players/{club}")
    else:
        for pf in sorted(pdir.glob("*.json")):
            try:
                pd = json.loads(pf.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                status = max_status(status, "FAIL")
                issues.append(f"Defekte Player-JSON {pf.name}: {exc}")
                continue
            if str(pd.get("render_tier") or "").strip().lower() != "core_15":
                continue
            pid = str(pd.get("player_id") or pf.stem).strip()
            role = str(pd.get("role") or "outfield").strip().lower()
            if role == "gk":
                core_gk.add(pid)
            else:
                core_out.add(pid)

            lpf = lpdir / pf.name
            if not lpf.is_file():
                mirror_sync_ok = False
                status = max_status(status, "FAIL")
                issues.append(f"Leagues-Player-Mirror fehlt für core_15 '{pid}'")
            else:
                try:
                    lpd = json.loads(lpf.read_text(encoding="utf-8-sig"))
                    for rk in PLAYER_RENDER_FIELDS:
                        if pd.get(rk) != lpd.get(rk):
                            mirror_sync_ok = False
                            status = max_status(status, "FAIL")
                            issues.append(f"Player-Mirror-Drift bei '{pid}' Feld '{rk}'")
                except Exception as exc:
                    mirror_sync_ok = False
                    status = max_status(status, "FAIL")
                    issues.append(f"Defekter Leagues-Player-Mirror '{pid}': {exc}")

    core_all = core_out | core_gk
    if strict_full_squad:
        if len(core_out) != 14 or len(core_gk) != 1:
            status = max_status(status, "FAIL")
            issues.append(f"core_15 unvollständig: {len(core_out)} Outfield + {len(core_gk)} GK (erwartet 14 + 1)")

    # 3. squad-Integrität
    squad_ok = True
    sq = cfg.get("squad") or {}
    if strict_full_squad or sq:
        defs = list(sq.get("defense") or [])
        mids = list(sq.get("midfield") or [])
        atts = list(sq.get("attack") or [])
        sq_out = defs + mids + atts
        if strict_full_squad:
            if len(sq_out) != 10 or len(set(sq_out)) != 10:
                squad_ok = False
                status = max_status(status, "FAIL")
                issues.append(f"Ungültige squad-Größe: {len(sq_out)} Feldspieler ({len(set(sq_out))} eindeutig), erwartet 10")
            exp_form = f"{len(defs)}-{len(mids)}-{len(atts)}"
            if str(sq.get("formation") or "").strip() != exp_form:
                squad_ok = False
                status = max_status(status, "FAIL")
                issues.append(f"squad.formation '{sq.get('formation')}' passt nicht zu {exp_form}")
        non_core_sq = [p for p in sq_out if p not in core_out]
        if non_core_sq:
            squad_ok = False
            status = max_status(status, "FAIL")
            issues.append(f"Non-core_15-Spieler in squad: {', '.join(non_core_sq)}")
        sq_gk = sq.get("gk")
        if sq_gk not in core_gk:
            squad_ok = False
            status = max_status(status, "FAIL")
            issues.append(f"squad.gk '{sq_gk}' ist kein core_15-GK ({sorted(core_gk)})")

    # 4. roster-Integrität
    roster_ok = True
    ros = cfg.get("roster") or {}
    if strict_full_squad or ros:
        if strict_full_squad:
            miss_ros = [k for k in REQUIRED_ROSTER_FIELDS if not ros.get(k)]
            if miss_ros:
                roster_ok = False
                status = max_status(status, "FAIL")
                issues.append(f"Fehlende roster-Felder: {', '.join(miss_ros)}")
        fps = list(ros.get("field_players") or [])
        if strict_full_squad and sorted(fps) != sorted(core_out):
            roster_ok = False
            status = max_status(status, "FAIL")
            issues.append(f"roster.field_players ({len(fps)}) != core_15 Outfield ({len(core_out)})")
        gks = list(ros.get("goalkeepers") or [])
        msgk = list(ros.get("match_squad_gk") or [])
        if strict_full_squad and (sorted(gks) != sorted(core_gk) or sorted(msgk) != sorted(core_gk)):
            roster_ok = False
            status = max_status(status, "FAIL")
            issues.append(f"roster.goalkeepers/match_squad_gk ({gks}/{msgk}) != core_15 GK ({sorted(core_gk)})")
        if ros.get("gk") and ros.get("gk") not in core_gk:
            roster_ok = False
            status = max_status(status, "FAIL")
            issues.append(f"roster.gk '{ros.get('gk')}' ist kein core_15-GK")
        pos_list = list(ros.get("defenders") or []) + list(ros.get("midfielders") or []) + list(ros.get("attackers") or [])
        if strict_full_squad and (sorted(pos_list) != sorted(core_out) or len(pos_list) != len(set(pos_list))):
            roster_ok = False
            status = max_status(status, "FAIL")
            issues.append("roster defenders/midfielders/attackers partitionieren core_15 Outfield nicht exakt")
        for tk in ("freekick_taker", "penalty_taker", "captain"):
            tv = ros.get(tk)
            if tv and tv not in core_all:
                roster_ok = False
                status = max_status(status, "FAIL")
                issues.append(f"roster.{tk} '{tv}' ist nicht in core_15")
        top_cap = cfg.get("captain")
        if top_cap and top_cap not in core_all:
            roster_ok = False
            status = max_status(status, "FAIL")
            issues.append(f"captain '{top_cap}' ist nicht in core_15")

    # 5. Kit- & Shader-Vollständigkeit (alle 4 Kits)
    kits_ok = True
    kits_cfg = cfg.get("kits") or {}
    if strict_full_squad:
        for kname in ("home", "away", "gk", "gk_away"):
            kd = kits_cfg.get(kname)
            if not isinstance(kd, dict):
                kits_ok = False
                status = max_status(status, "FAIL")
                issues.append(f"Kit '{kname}' fehlt komplett")
                continue
            miss_k = [f for f in REQUIRED_KIT_FIELDS if not kd.get(f)]
            if miss_k:
                kits_ok = False
                status = max_status(status, "FAIL")
                issues.append(f"Kit '{kname}' fehlende Felder: {', '.join(miss_k)}")
            nc = str(kd.get("numbers_color") or "").strip().lower()
            if not nc or (nc not in SUPPORTED_NUMBERS_COLORS and not HEX_COLOR_RE.match(nc)):
                kits_ok = False
                status = max_status(status, "FAIL")
                issues.append(f"Kit '{kname}' nicht unterstützte numbers_color: '{nc}'")

    return {
        "status": status,
        "core_outfield": sorted(core_out),
        "core_gk": sorted(core_gk),
        "mirror_sync_ok": mirror_sync_ok,
        "squad_ok": squad_ok,
        "roster_ok": roster_ok,
        "kits_ok": kits_ok,
        "issues": issues,
    }


def audit_pronunciation(
    root: Path,
    club: str,
    raw_scan: Optional[Dict[str, Any]] = None,
    extra_player_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Ebene 4: Audio- & Kommentator-Check (`config/engine/pronunciation.json`)."""
    pfile = root / "config" / "engine" / "pronunciation.json"
    if not pfile.is_file():
        return {
            "status": "WARN",
            "club_mapped": False,
            "club_callout": None,
            "tts_pitfall_candidates": [],
            "umlaut_underscore_unmapped": [],
            "issues": ["config/engine/pronunciation.json fehlt"],
        }

    try:
        pron = json.loads(pfile.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {
            "status": "FAIL",
            "club_mapped": False,
            "club_callout": None,
            "tts_pitfall_candidates": [],
            "umlaut_underscore_unmapped": [],
            "issues": [f"Defekte pronunciation.json: {exc}"],
        }

    clubs_map = pron.get("clubs") or {}
    players_map = pron.get("players") or {}

    status = "OK"
    issues: List[str] = []
    club_callout = clubs_map.get(club)
    club_mapped = bool(club_callout)
    if not club_mapped:
        status = max_status(status, "WARN")
        issues.append(f"Club '{club}' fehlt in pronunciation.json['clubs']")

    all_pids: Set[str] = set()
    if raw_scan is not None:
        for kinfo in raw_scan["kits"].values():
            all_pids.update((kinfo.get("players") or {}).keys())
    if extra_player_ids:
        all_pids.update(extra_player_ids)

    candidates: List[Dict[str, str]] = []
    umlaut_under: List[Dict[str, str]] = []
    for pid in sorted(all_pids):
        if pid.lower() in players_map:
            continue
        pit = _detect_tts_pitfall(pid)
        if pit is not None:
            candidates.append(pit)
            if "ASCII-Umlaut" in pit["reason"] or "Trennzeichen" in pit["reason"]:
                umlaut_under.append(pit)

    return {
        "status": status,
        "club_mapped": club_mapped,
        "club_callout": club_callout,
        "tts_pitfall_candidates": candidates,
        "umlaut_underscore_unmapped": umlaut_under,
        "issues": issues,
    }


def _pick_representative_frame(player_dir: Path) -> Optional[Path]:
    if not player_dir.is_dir():
        return None
    avail_actions = sorted([d.name for d in player_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])
    if not avail_actions:
        return None

    ordered_actions: List[str] = []
    for pref in PREFERRED_SHEET_ACTIONS:
        if pref in avail_actions and pref not in ordered_actions:
            ordered_actions.append(pref)
    for act in avail_actions:
        if act not in ordered_actions:
            ordered_actions.append(act)

    for act in ordered_actions:
        act_dir = player_dir / act
        avail_cams = sorted([d.name for d in act_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])
        ordered_cams: List[str] = []
        for pref_c in PREFERRED_SHEET_CAMS:
            if pref_c in avail_cams and pref_c not in ordered_cams:
                ordered_cams.append(pref_c)
        for cam in avail_cams:
            if cam not in ordered_cams:
                ordered_cams.append(cam)
        for cam in ordered_cams:
            cam_dir = act_dir / cam
            webps = sorted([f for f in cam_dir.iterdir() if f.is_file() and f.suffix.lower() == ".webp" and f.stat().st_size > 0])
            if webps:
                return webps[len(webps) // 2]
    return None


def generate_contact_sheet(
    root: Path,
    club: str,
    raw_scan: Dict[str, Any],
    out_png: Path,
    display_name: Optional[str] = None,
) -> Optional[Path]:
    """Ebene 5: Erzeugt ein 1-Bild-Raster (alle Feldspieler + GK) unter `tmp/club_audit/sheets/<club>.png`."""
    from PIL import Image, ImageDraw, ImageFont

    entries: List[Tuple[str, str, Optional[Path]]] = []
    cdir = root / "assets" / "actions_stylized" / club
    for pid in sorted((raw_scan["kits"].get("home") or {}).get("players", {}).keys()):
        entries.append((pid, "home", _pick_representative_frame(cdir / "home" / pid)))
    for pid in sorted((raw_scan["kits"].get("gk_home") or {}).get("players", {}).keys()):
        entries.append((pid, "gk_home", _pick_representative_frame(cdir / "gk_home" / pid)))

    if not entries:
        return None

    cols = 5
    rows = math.ceil(len(entries) / cols)
    tile_w, tile_h = 240, 290
    header_h = 64
    pad = 14
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = header_h + rows * tile_h + (rows + 1) * pad

    bg_color = (26, 30, 38)
    tile_bg = (38, 44, 54)
    gk_border = (245, 196, 66)
    out_border = (64, 72, 86)

    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    def _load_font(size: int) -> Any:
        for fname in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
            if os.path.isfile(fname):
                try:
                    return ImageFont.truetype(fname, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    font_title = _load_font(24)
    font_sub = _load_font(15)
    font_label = _load_font(16)
    font_badge = _load_font(13)

    n_home = sum(1 for _, k, _ in entries if k == "home")
    n_gk = sum(1 for _, k, _ in entries if k == "gk_home")
    title = f"{display_name or club} ({club})  —  {n_home} Outfield + {n_gk} GK"
    draw.text((pad, 18), title, fill=(242, 245, 250), font=font_title)

    for idx, (pid, kit, fpath) in enumerate(entries):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + pad)
        is_gk = kit == "gk_home"

        draw.rounded_rectangle(
            [x0, y0, x0 + tile_w, y0 + tile_h],
            radius=10,
            fill=tile_bg,
            outline=gk_border if is_gk else out_border,
            width=2 if is_gk else 1,
        )

        img_box_h = tile_h - 46
        if fpath and fpath.is_file():
            try:
                with Image.open(fpath) as im:
                    rgba = im.convert("RGBA")
                    bbox = rgba.getbbox()
                    if bbox:
                        # Leichter Margin um den Spieler-Crop für klare Sichtbarkeit
                        bx0, by0, bx1, by1 = bbox
                        mx = max(8, int((bx1 - bx0) * 0.08))
                        my = max(8, int((by1 - by0) * 0.06))
                        rgba = rgba.crop((
                            max(0, bx0 - mx),
                            max(0, by0 - my),
                            min(rgba.width, bx1 + mx),
                            min(rgba.height, by1 + my),
                        ))
                    rgba.thumbnail((tile_w - 16, img_box_h - 12), Image.Resampling.LANCZOS)
                    px = x0 + (tile_w - rgba.width) // 2
                    py = y0 + 8 + (img_box_h - 12 - rgba.height) // 2
                    canvas.paste(rgba, (px, py), rgba)
            except Exception:
                draw.text((x0 + 20, y0 + 100), "READ ERR", fill=(235, 95, 95), font=font_sub)
        else:
            draw.text((x0 + 20, y0 + 100), "NO FRAME", fill=(235, 95, 95), font=font_sub)

        if is_gk:
            draw.rounded_rectangle([x0 + 8, y0 + 8, x0 + 50, y0 + 28], radius=5, fill=gk_border)
            draw.text((x0 + 16, y0 + 10), "GK", fill=(20, 22, 26), font=font_badge)

        label = f"{pid} [GK]" if is_gk else pid
        draw.text((x0 + 12, y0 + tile_h - 34), label[:24], fill=(235, 239, 245), font=font_label)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def run_audit(
    root: Path,
    clubs: Optional[Sequence[str]] = None,
    kits: Sequence[str] = ("home", "gk_home"),
    generate_sheets: bool = False,
    json_out: Optional[Path] = None,
    config_only: bool = False,
) -> Dict[str, Any]:
    """Führt den kompletten Read-Only-Audit aus (voll oder `--config-only`)."""
    if clubs:
        target_clubs = list(clubs)
    elif config_only:
        target_clubs = discover_config_clubs(root)
    else:
        target_clubs = discover_local_clubs(root, kits=kits)

    raw_scans: Dict[str, Dict[str, Any]] = {}
    baselines: Dict[str, Dict[str, Any]] = {}
    if not config_only:
        raw_scans = {c: scan_club_disk_raw(root, c, kits) for c in target_clubs}
        baselines = compute_reference_baselines(raw_scans, kits)

    out_base = json_out.parent if json_out else (root / "tmp" / "club_audit")
    sheets_dir = out_base / "sheets"

    club_reports: Dict[str, Any] = {}
    for c in target_clubs:
        brand_res = audit_branding(root, c)
        if config_only:
            cfg_ssot_res = audit_config_ssot(root, c, strict_full_squad=True)
            core_pids = cfg_ssot_res["core_outfield"] + cfg_ssot_res["core_gk"]
            pron_res = audit_pronunciation(root, c, raw_scan=None, extra_player_ids=core_pids)
            overall = max_status(cfg_ssot_res["status"], brand_res["status"], pron_res["status"])
            club_reports[c] = {
                "club_id": c,
                "overall_status": overall,
                "config_ssot": cfg_ssot_res,
                "branding": brand_res,
                "pronunciation": pron_res,
            }
        else:
            raw = raw_scans[c]
            disk_res = audit_disk_and_frames(raw, baselines, kits)
            ssot_res = audit_ssot_roster(root, c, raw)
            # Im Voll-Modus strikte 14+1-Config-SSOT nur prüfen, wenn es ein echter Full-Kader (>=10 core_15) ist
            is_full_club = ssot_res["core_outfield_expected"] >= 10
            cfg_ssot_res = audit_config_ssot(root, c, strict_full_squad=is_full_club) if is_full_club else {
                "status": "OK",
                "core_outfield": [],
                "core_gk": [],
                "mirror_sync_ok": True,
                "squad_ok": True,
                "roster_ok": True,
                "kits_ok": True,
                "issues": [],
            }
            pron_res = audit_pronunciation(root, c, raw_scan=raw)

            sheet_path_str: Optional[str] = None
            if generate_sheets:
                sp = generate_contact_sheet(
                    root,
                    c,
                    raw,
                    sheets_dir / f"{c}.png",
                    display_name=brand_res.get("display_name"),
                )
                if sp is not None:
                    sheet_path_str = str(sp)

            overall = max_status(
                disk_res["status"],
                ssot_res["status"],
                cfg_ssot_res["status"],
                brand_res["status"],
                pron_res["status"],
            )

            club_reports[c] = {
                "club_id": c,
                "overall_status": overall,
                "disk": disk_res,
                "ssot": ssot_res,
                "config_ssot": cfg_ssot_res,
                "branding": brand_res,
                "pronunciation": pron_res,
                "contact_sheet": sheet_path_str,
            }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "config_only" if config_only else "full",
        "root": str(root),
        "kits": list(kits),
        "baselines": {
            k: {
                "source": v["source"],
                "action_count": len(v["actions"]),
                "cams": v["cams"],
                "median_webp_per_player": v["median_webp_per_player"],
            }
            for k, v in baselines.items()
        },
        "summary": {
            "total_clubs": len(target_clubs),
            "ok": sum(1 for r in club_reports.values() if r["overall_status"] == "OK"),
            "warn": sum(1 for r in club_reports.values() if r["overall_status"] == "WARN"),
            "fail": sum(1 for r in club_reports.values() if r["overall_status"] == "FAIL"),
        },
        "clubs": club_reports,
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report


def _print_cli_summary(report: Dict[str, Any]) -> None:
    s = report["summary"]
    mode = report.get("mode", "full")
    print(f"\n=== OVERTURBO CLUB AUDIT [{mode}] ({s['total_clubs']} Klubs: {s['ok']} OK | {s['warn']} WARN | {s['fail']} FAIL) ===")
    if mode == "config_only":
        header = f"{'Club':26s} | {'Gesamt':6s} | {'CfgSSOT':7s} | {'UI':4s} | {'Pron':4s} | {'Core15':7s} | {'Sync':4s}"
        print(header)
        print("-" * len(header))
        for cid, rep in report["clubs"].items():
            cs = rep["config_ssot"]
            c_cnt = f"{len(cs['core_outfield']):2d} / {len(cs['core_gk']):2d}"
            sync_s = "OK" if cs["mirror_sync_ok"] else "FAIL"
            print(
                f"{cid:26s} | {rep['overall_status']:6s} | "
                f"{cs['status']:7s} | {rep['branding']['status']:4s} | "
                f"{rep['pronunciation']['status']:4s} | {c_cnt:7s} | {sync_s:4s}"
            )
    else:
        header = f"{'Club':26s} | {'Gesamt':6s} | {'Disk':4s} | {'SSOT':4s} | {'Cfg':4s} | {'UI':4s} | {'Pron':4s} | {'Home/GK':7s} | {'WebPs':9s}"
        print(header)
        print("-" * len(header))
        for cid, rep in report["clubs"].items():
            kc = rep["disk"]["kit_player_counts"]
            h_cnt = kc.get("home", 0)
            g_cnt = kc.get("gk_home", 0)
            print(
                f"{cid:26s} | {rep['overall_status']:6s} | "
                f"{rep['disk']['status']:4s} | {rep['ssot']['status']:4s} | "
                f"{rep['config_ssot']['status']:4s} | {rep['branding']['status']:4s} | "
                f"{rep['pronunciation']['status']:4s} | "
                f"{h_cnt:2d} / {g_cnt:2d} | {rep['disk']['total_webp']:9,d}"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Club-Audit für Overturbo (Sprites + Config-SSOT)")
    parser.add_argument("--clubs", type=str, default="", help="Komma-getrennte Club-IDs (Default: alle lokalen bzw. bei --config-only alle 18 Klubs)")
    parser.add_argument("--kits", type=str, default="home,gk_home", help="Komma-getrennte Kits (Default: home,gk_home)")
    parser.add_argument("--sheets", action="store_true", help="Visuelle Contact Sheets unter <out-dir>/sheets/<club>.png erzeugen")
    parser.add_argument("--config-only", action="store_true", help="Prüft nur Config-SSOT/Mirror/Kits/Badges/Pronunciation über alle config/clubs/*.json")
    parser.add_argument("--json-out", type=str, default="tmp/club_audit/report.json", help="Pfad für JSON-Report")
    parser.add_argument("--root", type=str, default="", help="Optionales Projekt-Root-Verzeichnis")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    clubs = [c.strip() for c in args.clubs.split(",") if c.strip()] or None
    kits = [k.strip() for k in args.kits.split(",") if k.strip()] or ["home", "gk_home"]
    json_out = Path(args.json_out)
    if not json_out.is_absolute():
        json_out = root / json_out

    report = run_audit(
        root=root,
        clubs=clubs,
        kits=kits,
        generate_sheets=bool(args.sheets) and not bool(args.config_only),
        json_out=json_out,
        config_only=bool(args.config_only),
    )
    _print_cli_summary(report)
    print(f"\nJSON-Report geschrieben nach: {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
