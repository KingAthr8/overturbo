"""
Spieltags-SSOT (`data/matchdays/md_<nr>.json`):
Zentrale Vor-Anpfiff-Konfiguration für alle 9 Begegnungen eines Bundesliga-Spieltags.
Sowohl Lineup-Renders als auch eingehende Tor-Events derselben `fixture_id` ziehen
Trikotsatz, Stadion, Kader/Startelf und chronologischen Spielstand aus dieser SSOT.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pipeline.core.sportmonks_connector import (
    SPORTMONKS_BASE_URL,
    _load_sportmonks_token,
    resolve_team_sprite_club,
)

DEFAULT_MATCHDAYS_REL = Path("data") / "matchdays"


def _root_path(project_root: Optional[Path | str] = None) -> Path:
    if project_root is not None:
        return Path(project_root).resolve()
    return Path(__file__).resolve().parents[3]


def _matchdays_dir(project_root: Optional[Path | str] = None) -> Path:
    return _root_path(project_root) / DEFAULT_MATCHDAYS_REL


def _hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    h = str(hex_str or "#888888").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (128, 128, 128)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (128, 128, 128)


def _rgb_dist(c1: str, c2: str) -> float:
    r1, g1, b1 = _hex_to_rgb(c1)
    r2, g2, b2 = _hex_to_rgb(c2)
    return math.sqrt((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2)


def _load_club_cfg(club_id: str, root: Path) -> Dict[str, Any]:
    p = root / "config" / "clubs" / f"{club_id}.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def get_locally_cached_clubs(project_root: Optional[Path | str] = None) -> List[str]:
    """Liefert alle lokal vollständig gecachten Core-15-Klubs unter `assets/actions_stylized/`."""
    root = _root_path(project_root)
    base = root / "assets" / "actions_stylized"
    if not base.is_dir():
        return []
    clubs: List[str] = []
    for d in sorted(base.iterdir()):
        if not d.is_dir() or d.name.startswith(".") or d.name in ("preview", "tmp"):
            continue
        home_d = d / "home"
        gk_d = d / "gk_home"
        if (
            home_d.is_dir()
            and gk_d.is_dir()
            and any(p.is_dir() and not p.name.startswith(".") for p in home_d.iterdir())
            and any(p.is_dir() and not p.name.startswith(".") for p in gk_d.iterdir())
        ):
            clubs.append(d.name)
    return clubs


def get_cached_club_players(
    club_id: str,
    project_root: Optional[Path | str] = None,
) -> Dict[str, List[str]]:
    """Liefert die lokal gecachten Feldspieler (`home`) und Torhüter (`gk_home`) eines Klubs."""
    root = _root_path(project_root)
    base = root / "assets" / "actions_stylized" / str(club_id or "").strip().lower()
    field_p: List[str] = []
    gk_p: List[str] = []
    if (base / "home").is_dir():
        field_p = sorted(p.name for p in (base / "home").iterdir() if p.is_dir() and not p.name.startswith("."))
    if (base / "gk_home").is_dir():
        gk_p = sorted(p.name for p in (base / "gk_home").iterdir() if p.is_dir() and not p.name.startswith("."))
    return {"field": field_p, "gk": gk_p}


def clamp_player_to_cached_roster(
    player_id: Optional[str],
    club_id: str,
    is_gk: bool = False,
    project_root: Optional[Path | str] = None,
    exclude: Optional[Set[str]] = None,
) -> Optional[str]:
    """
    Garantiert 0 Blender-Fallbacks: Mappt Spieler außerhalb der 15 lokal gecachten
    Kader-Spieler deterministisch (SHA256) auf einen gecachten Mannschaftskollegen derselben Rolle.
    """
    if not player_id:
        return None
    pid = str(player_id).strip().lower()
    cached = get_cached_club_players(club_id, project_root=project_root)
    pool = cached["gk"] if is_gk else cached["field"]
    if not pool:
        return pid
    if pid in pool:
        return pid
    excl = {str(x).strip().lower() for x in (exclude or set()) if x}
    cands = [p for p in pool if p not in excl] or pool
    h_idx = int(hashlib.sha256(f"{club_id}:{pid}:{int(is_gk)}".encode("utf-8")).hexdigest()[:8], 16)
    return cands[h_idx % len(cands)]


def sanitize_lineup_to_cached(
    lineup: List[str],
    club_id: str,
    project_root: Optional[Path | str] = None,
) -> List[str]:
    """Filtert/ersetzt eine Startelf strikt auf die lokal gecachten Core-15-Spieler des Klubs."""
    cached = get_cached_club_players(club_id, project_root=project_root)
    if not cached["field"] and not cached["gk"]:
        return [str(p).strip().lower() for p in lineup if str(p).strip()]
    out: List[str] = []
    if cached["gk"]:
        out.append(cached["gk"][0])
    seen = set(out)
    for raw in lineup or []:
        sp = str(raw).strip().lower()
        if not sp or sp in seen:
            continue
        if sp in cached["gk"]:
            continue
        mapped = clamp_player_to_cached_roster(sp, club_id, is_gk=False, project_root=project_root, exclude=seen)
        if mapped and mapped not in seen:
            out.append(mapped)
            seen.add(mapped)
    for fp in cached["field"]:
        if len(out) >= 11:
            break
        if fp not in seen:
            out.append(fp)
            seen.add(fp)
    return out


def _default_club_lineup(club_id: str, root: Path) -> List[str]:
    cfg = _load_club_cfg(club_id, root)
    sq = cfg.get("squad") or {}
    out: List[str] = []
    if sq.get("gk"):
        out.append(str(sq["gk"]).strip().lower())
    for key in ("defense", "midfield", "attack"):
        for pid in sq.get(key) or []:
            sp = str(pid).strip().lower()
            if sp and sp not in out:
                out.append(sp)
    if not out:
        roster = cfg.get("roster") or {}
        for key in ("goalkeepers", "field_players"):
            for pid in roster.get(key) or []:
                sp = str(pid).strip().lower()
                if sp and sp not in out:
                    out.append(sp)
    return sanitize_lineup_to_cached(out, club_id, project_root=root)


def auto_resolve_kits_for_fixture(
    home_club: str,
    away_club: str,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Prüft Trikot-Farbkonflikte zwischen Heim- und Auswärtsteam (analog `check_kit_clash`)
    und wählt automatisch `home` / `away` sowie `gk_home` + etwaige Warnungen.
    """
    root = _root_path(project_root)
    h_cfg = _load_club_cfg(home_club, root)
    a_cfg = _load_club_cfg(away_club, root)

    h_kits = h_cfg.get("kits") or {}
    a_kits = a_cfg.get("kits") or {}
    h_prim = str((h_kits.get("home") or {}).get("shirt") or (h_kits.get("home") or {}).get("primary") or h_cfg.get("primary_color") or "#1E3A8A")
    a_prim = str((a_kits.get("home") or {}).get("shirt") or (a_kits.get("home") or {}).get("primary") or a_cfg.get("primary_color") or "#DC2626")
    dist = round(_rgb_dist(h_prim, a_prim), 1)

    home_kit = "home"
    away_kit = "home"
    warnings: List[str] = []
    if dist < 95.0:
        has_away_cached = (root / "assets" / "actions_stylized" / away_club / "away").is_dir()
        if has_away_cached:
            away_kit = "away"
            warnings.append(
                f"Kit-Clash erkannt ({home_club} {h_prim} vs. {away_club} {a_prim}, dist={dist}) -> Auswärts auf lokal gecachtes 'away' gestellt."
            )
        else:
            warnings.append(
                f"Kit-Clash erkannt ({home_club} {h_prim} vs. {away_club} {a_prim}, dist={dist}); kein lokales 'away'-Kit gecacht -> bleibe sicher bei 'home' (0 Blender-Fallbacks)."
            )

    return {
        "home_kit": home_kit,
        "away_kit": away_kit,
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "color_dist": dist,
        "clash": dist < 95.0,
        "warnings": warnings,
    }


def save_matchday_ssot(
    data: Dict[str, Any],
    project_root: Optional[Path | str] = None,
) -> Path:
    """Speichert `data/matchdays/md_<nr>.json` und aktualisiert `active_matchday.json`."""
    md_dir = _matchdays_dir(project_root)
    md_dir.mkdir(parents=True, exist_ok=True)
    md_num = int(data.get("matchday") or 0)
    payload = dict(data)
    payload["matchday"] = md_num
    payload["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()

    fname = f"md_{md_num:02d}.json" if md_num > 0 else "md_current.json"
    out_path = md_dir / fname
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    active_ptr = md_dir / "active_matchday.json"
    active_ptr.write_text(
        json.dumps({"matchday": md_num, "file": fname, "updated_at": payload["updated_at"]}, indent=2),
        encoding="utf-8",
    )
    return out_path


def load_matchday_ssot(
    matchday: Optional[int] = None,
    project_root: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """Lädt `data/matchdays/md_<nr>.json` (oder die aktive Spieltags-SSOT)."""
    md_dir = _matchdays_dir(project_root)
    if not md_dir.is_dir():
        return None
    if matchday is not None and int(matchday) > 0:
        cand = md_dir / f"md_{int(matchday):02d}.json"
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
        return None

    active_ptr = md_dir / "active_matchday.json"
    if active_ptr.is_file():
        try:
            ptr = json.loads(active_ptr.read_text(encoding="utf-8"))
            cand = md_dir / str(ptr.get("file") or "")
            if cand.is_file():
                return json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            pass

    files = sorted(md_dir.glob("md_*.json"))
    if files:
        return json.loads(files[-1].read_text(encoding="utf-8"))
    return None


def resolve_fixture_context(
    fixture_id: int,
    project_root: Optional[Path | str] = None,
    matchday: Optional[int] = None,
    goal_index: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    Liefert Stadion, Trikotsätze, Kader/Startelf und chronologischen Spielstand vor
    dem angegebenen Tor (`goal_index`, 1-basiert) bzw. aktuellen Stand für `fixture_id`.
    """
    ssot = load_matchday_ssot(matchday=matchday, project_root=project_root)
    fid = int(fixture_id)
    fx = next((f for f in ((ssot or {}).get("fixtures") or []) if int(f.get("fixture_id") or 0) == fid), None)
    if fx is None and matchday is None:
        # Fallback: scan other data/matchdays/md_*.json (active matchday always had priority above)
        md_dir = _matchdays_dir(project_root)
        if md_dir.is_dir():
            cand_files = sorted(md_dir.glob("md_*.json"), reverse=True)
            for cf in cand_files:
                try:
                    cand_ssot = json.loads(cf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                found = next(
                    (f for f in (cand_ssot.get("fixtures") or []) if int(f.get("fixture_id") or 0) == fid),
                    None,
                )
                if found is not None:
                    ssot = cand_ssot
                    fx = found
                    break
    if fx is None or not ssot:
        return None

    home = fx.get("home") or {}
    away = fx.get("away") or {}
    goals = list(fx.get("goals") or [])

    score_h, score_a = 0, 0
    if goal_index is not None:
        for idx, g in enumerate(goals, start=1):
            g_idx = int(g.get("goal_index") or idx)
            if g_idx >= int(goal_index):
                break
            side = str(g.get("scoring_side") or "").lower()
            if side == "home":
                score_h += 1
            elif side == "away":
                score_a += 1
    else:
        for g in goals:
            side = str(g.get("scoring_side") or "").lower()
            if side == "home":
                score_h += 1
            elif side == "away":
                score_a += 1

    home_club = str(home.get("club") or "").strip().lower()
    away_club = str(away.get("club") or "").strip().lower()
    return {
        "matchday": ssot.get("matchday"),
        "fixture_id": fid,
        "kickoff": fx.get("kickoff") or "",
        "stadium": fx.get("stadium") or "",
        "home_club": home_club,
        "away_club": away_club,
        "home_name": str(home.get("name") or home.get("club") or ""),
        "away_name": str(away.get("name") or away.get("club") or ""),
        "home_kit": str(home.get("kit") or "home"),
        "away_kit": str(away.get("kit") or "home"),
        "home_gk_kit": str(home.get("gk_kit") or "gk_home"),
        "away_gk_kit": str(away.get("gk_kit") or "gk_home"),
        "home_lineup": sanitize_lineup_to_cached(list(home.get("lineup") or []), home_club, project_root=project_root),
        "away_lineup": sanitize_lineup_to_cached(list(away.get("lineup") or []), away_club, project_root=project_root),
        "score_home": score_h,
        "score_away": score_a,
        "goals_count": len(goals),
    }


def record_fixture_goal(
    fixture_id: int,
    scoring_side: str,
    minute: str,
    scorer: str = "",
    project_root: Optional[Path | str] = None,
    matchday: Optional[int] = None,
) -> Optional[Dict[str, int]]:
    """Protokolliert ein Tor chronologisch in `spieltags.json` und gibt Vorher/Nachher-Stand zurück."""
    ssot = load_matchday_ssot(matchday=matchday, project_root=project_root)
    fid = int(fixture_id)
    fx = next((f for f in ((ssot or {}).get("fixtures") or []) if int(f.get("fixture_id") or 0) == fid), None)
    if fx is None and matchday is None:
        # Fallback: scan other data/matchdays/md_*.json (active matchday always had priority above)
        md_dir = _matchdays_dir(project_root)
        if md_dir.is_dir():
            cand_files = sorted(md_dir.glob("md_*.json"), reverse=True)
            for cf in cand_files:
                try:
                    cand_ssot = json.loads(cf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                found = next(
                    (f for f in (cand_ssot.get("fixtures") or []) if int(f.get("fixture_id") or 0) == fid),
                    None,
                )
                if found is not None:
                    ssot = cand_ssot
                    fx = found
                    break
    if fx is None or not ssot:
        return None

    goals = fx.setdefault("goals", [])
    before_h = sum(1 for g in goals if str(g.get("scoring_side") or "").lower() == "home")
    before_a = sum(1 for g in goals if str(g.get("scoring_side") or "").lower() == "away")
    side = str(scoring_side or "home").strip().lower()
    after_h = before_h + (1 if side == "home" else 0)
    after_a = before_a + (1 if side == "away" else 0)

    goals.append({
        "goal_index": len(goals) + 1,
        "minute": str(minute or ""),
        "scoring_side": side,
        "scorer": str(scorer or ""),
        "score_home": after_h,
        "score_away": after_a,
    })
    save_matchday_ssot(ssot, project_root=project_root)
    return {
        "before_home": before_h,
        "before_away": before_a,
        "after_home": after_h,
        "after_away": after_a,
        "goal_index": len(goals),
    }


def _sm_get(endpoint: str, params: Dict[str, Any], token: str) -> Dict[str, Any]:
    q = dict(params)
    q["api_token"] = token
    url = f"{SPORTMONKS_BASE_URL}/{endpoint.lstrip('/')}?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "OverTurbo-MatchdaySSOT/1.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def prefill_matchday_ssot_from_sportmonks(
    round_id: Optional[int] = None,
    league_id: int = 82,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Befüllt eine Spieltags-SSOT (`data/matchdays/md_<nr>.json`) 1x vor Anpfiff
    aus Sportmonks inkl. automatischer `auto_resolve_kits_for_fixture()`-Vorbelegung.
    """
    root = _root_path(project_root)
    token = _load_sportmonks_token(project_root=root)

    lg = _sm_get(f"leagues/{int(league_id)}", {"include": "currentSeason"}, token)
    season = (lg.get("data") or {}).get("currentseason") or {}
    season_id = int(season.get("id") or 0)

    rds = _sm_get(
        f"rounds/seasons/{season_id}",
        {"include": "fixtures.participants;fixtures.venue;fixtures.state"},
        token,
    )
    rounds = rds.get("data") or []
    chosen_round: Optional[Dict[str, Any]] = None
    if round_id is not None:
        chosen_round = next((r for r in rounds if int(r.get("id") or 0) == int(round_id)), None)
    if chosen_round is None:
        # Prefer active/upcoming round with fixtures, else latest round with fixtures
        non_empty = [r for r in rounds if r.get("fixtures")]
        if not non_empty:
            raise RuntimeError("Keine Spieltags-Runden in Sportmonks gefunden.")
        current_flagged = [r for r in non_empty if r.get("is_current")]
        chosen_round = current_flagged[0] if current_flagged else sorted(
            non_empty, key=lambda r: str(r.get("starting_at") or "")
        )[-1]

    try:
        md_num = int(str(chosen_round.get("name") or "0").strip())
    except ValueError:
        md_num = 0

    fixtures_out: List[Dict[str, Any]] = []
    for fx in sorted(chosen_round.get("fixtures") or [], key=lambda x: str(x.get("starting_at") or "")):
        parts = fx.get("participants") or []
        home_p = next((p for p in parts if (p.get("meta") or {}).get("location") == "home"), {})
        away_p = next((p for p in parts if (p.get("meta") or {}).get("location") == "away"), {})
        h_name = str(home_p.get("name") or "Home")
        a_name = str(away_p.get("name") or "Away")
        h_club = resolve_team_sprite_club(h_name, project_root=root)
        a_club = resolve_team_sprite_club(a_name, project_root=root, avoid_club=h_club)
        kit_res = auto_resolve_kits_for_fixture(h_club, a_club, project_root=root)
        venue = fx.get("venue") or {}

        fixtures_out.append({
            "fixture_id": int(fx.get("id") or 0),
            "kickoff": str(fx.get("starting_at") or ""),
            "stadium": str(venue.get("name") or ""),
            "clash": bool(kit_res["clash"]),
            "clash_warnings": kit_res["warnings"],
            "home": {
                "club": h_club,
                "name": h_name,
                "kit": kit_res["home_kit"],
                "gk_kit": kit_res["home_gk_kit"],
                "lineup": _default_club_lineup(h_club, root),
            },
            "away": {
                "club": a_club,
                "name": a_name,
                "kit": kit_res["away_kit"],
                "gk_kit": kit_res["away_gk_kit"],
                "lineup": _default_club_lineup(a_club, root),
            },
            "goals": [],
        })

    ssot = {
        "matchday": md_num,
        "season_id": season_id,
        "round_id": int(chosen_round.get("id") or 0),
        "fixtures": fixtures_out,
    }
    save_matchday_ssot(ssot, project_root=root)
    return ssot
