# engine/pipeline/core/sportmonks_connector.py
"""
Paket I1: Sportmonks Football API v3 Live-Connector (0-Klick-Ingest für Tore & Lineups).

Kapselt:
1. Sicheren HTTP-Abruf einzelner Fixtures (`fetch_sportmonks_fixture`) — Token wird
   ausschließlich aus `os.environ["SPORTMONKS_API_TOKEN"]` / `.env` gelesen und niemals geloggt.
2. Deterministischen Event- & Commentary-Parser -> `List[MatchEventPayload]` inkl.
   Pre-Goal-Score, Nachspielzeit-Formatierung, Vor-Kontext-Fenster (Elfmeter, Ecke+Parade,
   Konter/fast_break, Freistoß, Steckpass), Zonen-/Torecken-Mapping und automatischem
   Ready-Pool-Sprite-Mapping + `player_display_overrides`.
3. Automatische Lineup-Übersetzung (`formations` + `lineups` sortiert nach `formation_field`)
   -> `Dict[str, LineupPlaybook]` inkl. `player_display_overrides`.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pipeline.core.event_ingest import (
    MatchEventPayload,
    _discover_ready_team_players,
    _load_club_roster_dict,
    _resolve_project_root,
    convert_match_event_to_playbook,
)
from pipeline.playbook_models import LineupCast, LineupPlaybook, MatchContext, TeamLineup

SPORTMONKS_BASE_URL = "https://api.sportmonks.com/v3/football"
DEFAULT_FIXTURE_INCLUDES = (
    "participants;scores;events.type;events.subType;"
    "lineups.player;lineups.position;formations;comments"
)
DEFAULT_INPLAY_INCLUDES = "participants;scores;events.type;events.subType;comments"
logger = logging.getLogger(__name__)


# ==============================================================================
# 1. Token-Loading & Live-Client (NIEMALS Token loggen oder in Fehler einbetten!)
# ==============================================================================

def _load_sportmonks_token(
    project_root: Optional[Path | str] = None,
    env_path: Optional[Path | str] = None,
) -> str:
    """Liest SPORTMONKS_API_TOKEN sicher aus Umgebungsvariable oder lokaler `.env`."""
    tok = os.environ.get("SPORTMONKS_API_TOKEN", "").strip()
    if not tok:
        root = _resolve_project_root(project_root)
        cand_env = Path(env_path) if env_path else (root / ".env")
        if cand_env.is_file():
            for raw in cand_env.read_text(encoding="utf-8-sig").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "SPORTMONKS_API_TOKEN":
                    val = v.strip().strip('"').strip("'").strip()
                    if val:
                        tok = val
                        break
    if not tok:
        raise ValueError("SPORTMONKS_API_TOKEN ist nicht gesetzt (weder in os.environ noch in .env).")
    # Schutz gegen versehentliches Doppel-Einfügen desselben 60-Zeichen-Tokens in .env
    if len(tok) % 2 == 0 and len(tok) >= 80:
        half = len(tok) // 2
        if tok[:half] == tok[half:]:
            tok = tok[:half]
    return tok


def fetch_sportmonks_fixture(
    fixture_id: int,
    token: Optional[str] = None,
    includes: str = DEFAULT_FIXTURE_INCLUDES,
    timeout_sec: float = 25.0,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Ruft ein einzelnes Sportmonks-Fixture inkl. participants, scores, events, lineups,
    formations und comments ab. Gibt das entpackte Fixture-Dictionary zurück.
    """
    eff_token = (token or "").strip() or _load_sportmonks_token(project_root=project_root)
    fid = int(fixture_id)
    query = urllib.parse.urlencode({"include": includes, "api_token": eff_token})
    url = f"{SPORTMONKS_BASE_URL}/fixtures/{fid}?{query}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "OverTurbo-SportmonksConnector/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_body)
    except urllib.error.HTTPError as exc:
        err_msg = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
            err_json = json.loads(err_body)
            err_msg = str(err_json.get("message") or "")[:200]
        except Exception:
            pass
        raise RuntimeError(
            f"Sportmonks API HTTP {exc.code} für fixture_id={fid}"
            + (f": {err_msg}" if err_msg else "")
        ) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Sportmonks API Verbindungsfehler/Timeout für fixture_id={fid}: {exc.reason}") from None
    except TimeoutError:
        raise RuntimeError(f"Sportmonks API Timeout nach {timeout_sec}s für fixture_id={fid}") from None

    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        return payload["data"]
    if isinstance(payload, dict):
        return payload
    raise RuntimeError(f"Unerwartetes Sportmonks-Antwortformat für fixture_id={fid}")


def fetch_sportmonks_inplay(
    timeout: float = 15.0,
    token: Optional[str] = None,
    includes: str = DEFAULT_INPLAY_INCLUDES,
    max_retries: int = 3,
    backoff_base_sec: float = 1.5,
    sleep_fn: Optional[Callable[[float], None]] = None,
    project_root: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """
    Paket K: Ruft laufende Spiele über `GET /v3/football/livescores/inplay` mit
    leichtgewichtigen Includes ab. Token wird ausschließlich aus ENV/.env gelesen
    und niemals geloggt oder in Fehlermeldungen ausgegeben.
    Behandelt leere `data`-Antworten sauber als `[]` und HTTP 429 / Timeouts
    mit exponentiellem Backoff ohne Crash.
    """
    eff_token = (token or "").strip() or _load_sportmonks_token(project_root=project_root)
    query = urllib.parse.urlencode({"include": includes, "api_token": eff_token})
    url = f"{SPORTMONKS_BASE_URL}/livescores/inplay?{query}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "OverTurbo-LiveWatcher/1.0",
        },
        method="GET",
    )

    wait_fn = sleep_fn or time.sleep
    attempts = max(1, int(max_retries))
    last_err: Optional[str] = None

    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
                payload = json.loads(raw_body) if raw_body.strip() else {}
            if not isinstance(payload, dict):
                return []
            data = payload.get("data")
            if data is None:
                return []
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
            if isinstance(data, dict):
                return [data]
            return []
        except urllib.error.HTTPError as exc:
            code = int(getattr(exc, "code", 0) or 0)
            err_msg = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
                err_json = json.loads(err_body)
                err_msg = str(err_json.get("message") or "")[:180]
            except Exception:
                pass
            last_err = f"Sportmonks Inplay HTTP {code}" + (f": {err_msg}" if err_msg else "")
            if code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                retry_after = 0.0
                try:
                    hdrs = getattr(exc, "headers", None)
                    ra_raw = hdrs.get("Retry-After") if hdrs else None
                    if ra_raw is not None:
                        retry_after = float(ra_raw)
                except Exception:
                    retry_after = 0.0
                delay = max(retry_after, float(backoff_base_sec) * (2 ** attempt))
                wait_fn(min(30.0, delay))
                continue
            raise RuntimeError(last_err) from None
        except (urllib.error.URLError, TimeoutError) as exc:
            reason = getattr(exc, "reason", str(exc))
            last_err = f"Sportmonks Inplay Verbindungsfehler/Timeout: {reason}"
            if attempt + 1 < attempts:
                wait_fn(min(15.0, float(backoff_base_sec) * (2 ** attempt)))
                continue
            raise RuntimeError(last_err) from None
        except json.JSONDecodeError:
            raise RuntimeError("Sportmonks Inplay lieferte ungültiges JSON.") from None

    raise RuntimeError(last_err or "Sportmonks Inplay Abruf fehlgeschlagen.")


def _unwrap_fixture(fixture_data: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(fixture_data, dict) and isinstance(fixture_data.get("data"), dict):
        return fixture_data["data"]
    return fixture_data


# ==============================================================================
# 2. Normalisierung, Club- & Ready-Pool-Sprite-Resolver
# ==============================================================================

_CHAR_TRANSLATIONS = str.maketrans({
    "ä": "a", "ö": "o", "ü": "u", "ß": "ss",
    "ç": "c", "ş": "s", "ğ": "g", "ı": "i",
    "ø": "o", "ł": "l", "đ": "d", "ñ": "n",
    "é": "e", "è": "e", "ê": "e", "ë": "e",
    "á": "a", "à": "a", "â": "a", "ã": "a",
    "í": "i", "ì": "i", "î": "i", "ï": "i",
    "ó": "o", "ò": "o", "ô": "o", "õ": "o",
    "ú": "u", "ù": "u", "û": "u", "ý": "y",
    "ž": "z", "š": "s", "č": "c", "ć": "c", "ř": "r",
})


def _normalize_text(text: str) -> str:
    s = str(text or "").strip().lower().translate(_CHAR_TRANSLATIONS)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _slugify(text: str) -> str:
    return _normalize_text(text).replace(" ", "_")


def _discover_available_ready_clubs(project_root: Path, face_mode: Optional[str] = None) -> List[str]:
    from config.path_resolver import resolve_actions_output_dir

    actions_root = resolve_actions_output_dir(project_root, face_mode=face_mode)
    if not actions_root.is_dir():
        return []
    ready_clubs: List[str] = []
    for d in sorted(actions_root.iterdir()):
        if not d.is_dir():
            continue
        info = _discover_ready_team_players(d.name, project_root, face_mode=face_mode)
        if info.get("has_rendered_pool"):
            ready_clubs.append(d.name)
    return ready_clubs


def _match_config_club_id(team_name: str, project_root: Path) -> Optional[str]:
    norm_target = _normalize_text(team_name)
    slug_target = _slugify(team_name)
    if not norm_target:
        return None

    club_files: List[Tuple[str, Path]] = []
    seen_cids: set[str] = set()
    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        for cp in sorted(leagues_dir.glob("*/*/configs/club.json")):
            cid = cp.parent.parent.name
            if cid not in seen_cids:
                club_files.append((cid, cp))
                seen_cids.add(cid)
    clubs_dir = project_root / "config" / "clubs"
    if clubs_dir.is_dir():
        for cp in sorted(clubs_dir.glob("*.json")):
            cid = cp.stem
            if cid not in seen_cids:
                club_files.append((cid, cp))
                seen_cids.add(cid)

    if not club_files:
        return None

    best_partial: Optional[str] = None
    for cid, cp in club_files:
        if cid == slug_target:
            return cid
        try:
            data = json.loads(cp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        cid_eff = str(data.get("club_id") or cid).strip()
        if cid_eff == slug_target:
            return cid_eff
        candidates = [cid_eff.replace("_", " ")]
        for k in ("name", "display_name", "short_name", "club_name"):
            if data.get(k):
                candidates.append(str(data[k]))
        for alias in (data.get("aliases") or []):
            if alias:
                candidates.append(str(alias))
        for cand in candidates:
            nc = _normalize_text(cand)
            if not nc:
                continue
            if nc == norm_target:
                return cid_eff
            if len(nc) >= 5 and (nc in norm_target or norm_target in nc):
                best_partial = best_partial or cid_eff
    return best_partial


def resolve_team_sprite_club(
    team_name: str,
    team_sprite_overrides: Optional[Dict[str, str]] = None,
    project_root: Optional[Path | str] = None,
    avoid_club: Optional[str] = None,
) -> str:
    """
    Ermittelt die OverTurbo Club-ID mit gerendertem Ready-Pool für ein Sportmonks-Team.
    Respektiert explizite `team_sprite_overrides` (per Teamname, normalisiertem Namen oder Slug)
    und fällt deterministisch auf ein verfügbares Ready-Pool-Team zurück, falls das Team selbst
    noch keine gerenderten Sprites besitzt.
    """
    root = _resolve_project_root(project_root)
    norm_name = _normalize_text(team_name)
    slug_name = _slugify(team_name)
    config_cid = _match_config_club_id(team_name, root)

    # 1. Explizite Overrides prüfen
    if team_sprite_overrides:
        for k, v in team_sprite_overrides.items():
            nk = _normalize_text(k)
            if k == team_name or nk == norm_name or _slugify(k) == slug_name or (config_cid and k == config_cid):
                return str(v)

    # 2. Direktes Club-Match mit vorhandenem Ready-Pool
    if config_cid:
        ready = _discover_ready_team_players(config_cid, root)
        if ready.get("has_rendered_pool"):
            return config_cid

    # 3. Deterministischer Proxy-Fallback auf vorhandenes Ready-Pool-Team (nicht identisch zu avoid_club)
    ready_clubs = _discover_available_ready_clubs(root)
    for pref in ("vfb_stuttgart", "werder_bremen"):
        if pref in ready_clubs and pref != avoid_club:
            return pref
    for rc in ready_clubs:
        if rc != avoid_club:
            return rc
    if config_cid:
        return config_cid
    return "vfb_stuttgart" if avoid_club != "vfb_stuttgart" else "werder_bremen"


def _pick_default_kits_for_club(
    club_id: str,
    project_root: Path,
    *,
    preferred_kit: Optional[str] = None,
    avoid_kit: Optional[str] = None,
) -> Tuple[str, str]:
    """Ermittelt (outfield_kit, gk_kit) anhand tatsächlich gerenderter Ready-Pool-Ordner.
    Bevorzugt `preferred_kit` ('home' für Heimteam, 'away' für Auswärtsteam) und vermeidet
    `avoid_kit` (Clash-Schutz), sofern ein alternatives Kit lokal gecacht ist.
    """
    ready = _discover_ready_team_players(club_id, project_root)
    avail_out_set = set(ready.get("outfield_kits", {}).values())
    avail_gk_set = set(ready.get("gk_kits", {}).values())
    # Also inspect kit directories directly on disk (since ready["outfield_kits"] maps pid -> last kit scanned)
    for actions_sub in ("actions_stylized", "actions"):
        club_dir = project_root / "assets" / actions_sub / str(club_id or "").strip().lower()
        if not club_dir.is_dir():
            continue
        for k_name in ("home", "away", "third"):
            kd = club_dir / k_name
            if kd.is_dir() and any(p.is_dir() and not p.name.startswith(".") for p in kd.iterdir()):
                avail_out_set.add(k_name)
        for gk_name in ("gk_home", "gk_away"):
            gd = club_dir / gk_name
            if gd.is_dir() and any(p.is_dir() and not p.name.startswith(".") for p in gd.iterdir()):
                avail_gk_set.add(gk_name)
    avail_out = sorted(avail_out_set)
    avail_gk = sorted(avail_gk_set)

    pref = str(preferred_kit or "").strip().lower() or None
    avoid = str(avoid_kit or "").strip().lower() or None

    out_kit: Optional[str] = None
    if avail_out:
        if pref and pref in avail_out and (pref != avoid or len(avail_out) == 1):
            out_kit = pref
        elif avoid:
            non_clash = [k for k in avail_out if k != avoid]
            if non_clash:
                out_kit = "home" if "home" in non_clash else ("away" if "away" in non_clash else non_clash[0])
        if out_kit is None:
            out_kit = "home" if "home" in avail_out else ("away" if "away" in avail_out else avail_out[0])
    else:
        out_kit = pref or "home"

    if avail_gk:
        gk_kit = "gk_home" if "gk_home" in avail_gk else avail_gk[0]
    else:
        gk_kit = "gk_home"
    return out_kit, gk_kit


class _TeamSpriteMapper:
    """
    Deterministischer 1:1-Mapper von echten Sportmonks-Spielern eines Teams auf
    Ready-Pool-Sprite-IDs + `player_display_overrides` (echter Name & Spieltags-Rückennummer).
    """

    def __init__(self, club_id: str, team_lineups: List[Dict[str, Any]], project_root: Path):
        self.club_id = club_id
        self.project_root = project_root
        ready = _discover_ready_team_players(club_id, project_root)
        self.ready_outfield: List[str] = list(ready.get("outfield") or [])
        self.ready_gks: List[str] = list(ready.get("gk") or [])

        # Fallback auf Club-Config-Roster (z. B. in reinen CI-Umgebungen ohne gerenderte Sprites)
        if not self.ready_outfield or not self.ready_gks:
            cdata = _load_club_roster_dict(club_id, project_root)
            roster = cdata.get("roster", {}) if isinstance(cdata, dict) else {}
            if not self.ready_gks:
                self.ready_gks = list(roster.get("goalkeepers") or ["hein" if club_id == "werder_bremen" else "bredlow"])
            if not self.ready_outfield:
                pool: List[str] = []
                for grp in ("defenders", "midfielders", "attackers", "field_players"):
                    for pid in (roster.get(grp) or []):
                        if pid and pid not in pool:
                            pool.append(str(pid))
                self.ready_outfield = pool or [f"player_{i}" for i in range(1, 11)]

        self._used_outfield: set[str] = set()
        self._used_gks: set[str] = set()
        self._by_sm_id: Dict[int, str] = {}
        self._by_norm_name: Dict[str, str] = {}
        self.warnings: List[str] = []
        self.remapped_by_sprite: Dict[str, Dict[str, Any]] = {}
        self.display_overrides: Dict[str, Dict[str, Any]] = {}
        self.lineup_meta_by_sm_id: Dict[int, Dict[str, Any]] = {}
        self.lineup_meta_by_norm_name: Dict[str, Dict[str, Any]] = {}

        # Zuerst alle Lineup-Metadaten indexieren, dann Starter vor Einwechselspielern mappen
        sorted_lu = sorted(
            team_lineups,
            key=lambda x: (
                0 if x.get("type_id") == 11 else 1,
                _formation_field_sort_key(x),
                int(x.get("jersey_number") or 99),
            ),
        )
        for lu in sorted_lu:
            sm_pid = lu.get("player_id")
            real_name = _extract_lineup_player_name(lu)
            meta = {
                "player_id": sm_pid,
                "name": real_name,
                "number": lu.get("jersey_number"),
                "is_gk": _is_gk_lineup_entry(lu),
                "type_id": lu.get("type_id"),
                "position_id": lu.get("position_id"),
                "formation_field": lu.get("formation_field"),
            }
            if sm_pid is not None:
                self.lineup_meta_by_sm_id[int(sm_pid)] = meta
            if real_name:
                self.lineup_meta_by_norm_name[_normalize_text(real_name)] = meta

        # Pass 1: Direkte Namens-Matches zuerst reservieren (damit z. B. Füllkrug nicht von Chuki belegt wird!)
        unmatched_starters: List[Dict[str, Any]] = []
        for lu in sorted_lu:
            if lu.get("type_id") != 11:
                continue
            sm_pid = lu.get("player_id")
            real_name = _extract_lineup_player_name(lu)
            is_gk = _is_gk_lineup_entry(lu)
            direct = self._find_direct_name_match(real_name, is_gk=is_gk)
            if direct:
                self._bind(sm_pid, real_name, lu.get("jersey_number"), direct, is_gk=is_gk)
            else:
                unmatched_starters.append(lu)

        # Pass 2: Übrige Starter deterministisch auf freie Ready-Pool-Slots mappen
        for lu in unmatched_starters:
            sm_pid = lu.get("player_id")
            real_name = _extract_lineup_player_name(lu)
            is_gk = _is_gk_lineup_entry(lu)
            sprite_id = self._pick_next_free(is_gk=is_gk, fallback_idx=len(self._used_outfield))
            warning = (
                f"{self.club_id}: lineup player {real_name or sm_pid!r} has no exact cached sprite; "
                f"using {sprite_id!r} as a render fallback."
            )
            self.warnings.append(warning)
            logger.warning("%s", warning)
            self.remapped_by_sprite[sprite_id] = {
                "original": str(real_name or sm_pid),
                "requested": str(real_name or sm_pid),
                "mapped": sprite_id,
                "mapped_to": sprite_id,
                "team": self.club_id,
                "source": "sprite_mapper",
            }
            self._bind(sm_pid, real_name, lu.get("jersey_number"), sprite_id, is_gk=is_gk)

    def _find_direct_name_match(
        self,
        real_name: str,
        is_gk: bool,
        include_used: bool = False,
    ) -> Optional[str]:
        pool = self.ready_gks if is_gk else self.ready_outfield
        used = self._used_gks if is_gk else self._used_outfield
        norm_variants = {_normalize_text(real_name)}
        transliterated = str(real_name or "").lower().translate(str.maketrans({
            "ä": "ae", "ö": "oe", "ü": "ue",
        }))
        norm_variants.add(_normalize_text(transliterated))
        norm_variants.discard("")
        if not norm_variants:
            return None
        # 1. Exakter Match auf Nachname oder Vorname (z. B. "Arthur", "Niclas Füllkrug" -> "fullkrug")
        for cand in pool:
            if cand in used and not include_used:
                continue
            cn = _normalize_text(cand.replace("_", " "))
            if any(
                cn == norm
                or (norm.split() and cn == norm.split()[-1])
                or (len(norm.split()) == 1 and cn == norm.split()[0])
                for norm in norm_variants
            ):
                return cand
        # 2. Teilstring-Match (>= 5 Zeichen, z. B. "dinkci" in "eren dinkci")
        for cand in pool:
            if cand in used and not include_used:
                continue
            cn = _normalize_text(cand.replace("_", " "))
            if len(cn) >= 5 and any(cn in norm for norm in norm_variants):
                return cand
        return None

    def _pick_next_free(self, is_gk: bool, fallback_idx: int = 0) -> str:
        pool = self.ready_gks if is_gk else self.ready_outfield
        used = self._used_gks if is_gk else self._used_outfield
        for cand in pool:
            if cand not in used:
                return cand
        return pool[fallback_idx % len(pool)]

    def _bind(
        self,
        sm_pid: Optional[int],
        real_name: str,
        jersey_number: Any,
        sprite_id: str,
        is_gk: bool,
    ) -> str:
        if is_gk:
            self._used_gks.add(sprite_id)
        else:
            self._used_outfield.add(sprite_id)
        if sm_pid is not None:
            self._by_sm_id[int(sm_pid)] = sprite_id
        if real_name:
            self._by_norm_name[_normalize_text(real_name)] = sprite_id
        ov: Dict[str, Any] = {}
        if real_name:
            ov["name"] = real_name
        if jersey_number is not None:
            try:
                ov["number"] = int(jersey_number)
            except (TypeError, ValueError):
                pass
        if ov and sprite_id not in self.display_overrides:
            self.display_overrides[sprite_id] = ov
        return sprite_id

    def resolve(
        self,
        sm_player_id: Optional[int] = None,
        player_name: Optional[str] = None,
        is_gk: bool = False,
        exclude_sprites: Optional[set[str]] = None,
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        """
        Löst einen Spieler (Starter, Einwechselspieler oder nur per Name erwähnt) auf eine
        Ready-Pool-Sprite-ID auf und gibt `(sprite_id, override_entry)` zurück.
        """
        excl = exclude_sprites or set()
        name_norm = _normalize_text(player_name or "")
        id_meta = self.lineup_meta_by_sm_id.get(int(sm_player_id)) if sm_player_id is not None else None
        meta: Dict[str, Any] = id_meta or {}
        if player_name and not id_meta and name_norm in self.lineup_meta_by_norm_name:
            meta = self.lineup_meta_by_norm_name[name_norm]
        elif player_name and not id_meta:
            # Nachnamen-Lookup in Lineups (z. B. aus Commentary)
            for k_norm, m_val in self.lineup_meta_by_norm_name.items():
                if name_norm and (name_norm in k_norm or k_norm in name_norm):
                    meta = m_val
                    break

        eff_name = str(player_name or meta.get("name") or "").strip()
        eff_num = meta.get("number")
        eff_gk = bool(is_gk or meta.get("is_gk", False))

        id_name = _normalize_text(str((id_meta or {}).get("name") or ""))
        name_tokens = set(name_norm.split())
        id_name_tokens = set(id_name.split())
        name_conflict = bool(
            id_meta
            and name_norm
            and id_name
            and name_norm.split()[-1] != id_name.split()[-1]
            and not name_tokens.issubset(id_name_tokens)
        )
        if name_conflict:
            name_sprite = self._by_norm_name.get(name_norm) or self._find_direct_name_match(
                eff_name,
                is_gk=eff_gk,
                include_used=True,
            )
            if name_sprite and name_sprite not in excl:
                warning = (
                    f"{self.club_id}: Sportmonks player ID {sm_player_id} conflicts with event name "
                    f"{player_name!r}; resolved by cached roster name to {name_sprite!r}."
                )
                self.warnings.append(warning)
                logger.warning("%s", warning)
                name_override = dict(self.display_overrides.get(name_sprite, {}))
                name_override["name"] = eff_name
                return name_sprite, name_override
            warning = (
                f"{self.club_id}: Sportmonks player ID {sm_player_id} names "
                f"{id_meta.get('name')!r}, but the event names {player_name!r}; "
                "no exact cached roster match was found."
            )
            self.warnings.append(warning)
            logger.warning("%s", warning)
            return None, {}

        # Prefer an exact name mapping when both name and ID are available.
        existing = self._by_norm_name.get(name_norm) if name_norm else None
        if not existing and sm_player_id is not None:
            existing = self._by_sm_id.get(int(sm_player_id))

        if existing and existing not in excl:
            ov = dict(self.display_overrides.get(existing, {}))
            if eff_name:
                ov["name"] = eff_name
            if eff_num is not None:
                try:
                    ov["number"] = int(eff_num)
                except (TypeError, ValueError):
                    pass
            return existing, ov

        # Direkter Match auf Ready-Pool (z. B. Einwechselspieler Senne Lynen -> "lynen")
        direct = self._find_direct_name_match(eff_name, is_gk=eff_gk)
        if direct and direct not in excl:
            self._bind(sm_player_id, eff_name, eff_num, direct, is_gk=eff_gk)
            return direct, dict(self.display_overrides.get(direct, {}))

        if not eff_name and sm_player_id is None:
            return None, {}
        warning = f"{self.club_id}: player {eff_name or sm_player_id!r} has no exact cached roster match."
        self.warnings.append(warning)
        logger.warning("%s", warning)
        return None, {}

    def pick_starting_gk(self) -> Tuple[str, Dict[str, Any]]:
        for sm_pid, meta in self.lineup_meta_by_sm_id.items():
            if meta.get("is_gk") and sm_pid in self._by_sm_id:
                sp = self._by_sm_id[sm_pid]
                return sp, dict(self.display_overrides.get(sp, {}))
        sp = self.ready_gks[0]
        return sp, dict(self.display_overrides.get(sp, {}))

    def pick_default_outfielder(
        self,
        exclude_sprites: Optional[set[str]] = None,
        prefer_defenders: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        excl = exclude_sprites or set()
        if prefer_defenders:
            direct_defs: List[Tuple[Tuple[int, int, str], str]] = []
            remapped_defs: List[Tuple[Tuple[int, int, str], str]] = []
            for sm_pid, meta in self.lineup_meta_by_sm_id.items():
                if meta.get("is_gk") or sm_pid not in self._by_sm_id:
                    continue
                sp = self._by_sm_id[sm_pid]
                if sp in excl or sp not in self.ready_outfield:
                    continue
                pos_id = meta.get("position_id")
                ff = str(meta.get("formation_field") or "").strip()
                if pos_id != 25 and not ff.startswith("2:"):
                    continue
                is_starter = 0 if meta.get("type_id") == 11 else 1
                is_cb = 0 if ff in ("2:2", "2:3") else 1
                key = (is_starter, is_cb, sp)
                if sp not in self.remapped_by_sprite:
                    direct_defs.append((key, sp))
                else:
                    remapped_defs.append((key, sp))
            if direct_defs:
                direct_defs.sort(key=lambda item: item[0])
                sp = direct_defs[0][1]
                return sp, dict(self.display_overrides.get(sp, {}))
            if remapped_defs:
                remapped_defs.sort(key=lambda item: item[0])
                sp = remapped_defs[0][1]
                return sp, dict(self.display_overrides.get(sp, {}))
            # Fallback if no lineup defenders exist: prefer non-remapped ready outfielders first
            for sp in self.ready_outfield:
                if sp not in excl and sp not in self.remapped_by_sprite:
                    return sp, dict(self.display_overrides.get(sp, {}))
        for sp in self.ready_outfield:
            if sp not in excl:
                return sp, dict(self.display_overrides.get(sp, {}))
        sp = self.ready_outfield[0]
        return sp, dict(self.display_overrides.get(sp, {}))


def _extract_lineup_player_name(lu: Dict[str, Any]) -> str:
    p_obj = lu.get("player") if isinstance(lu.get("player"), dict) else {}
    return str(
        lu.get("player_name")
        or p_obj.get("display_name")
        or p_obj.get("name")
        or p_obj.get("common_name")
        or ""
    ).strip()


def _is_gk_lineup_entry(lu: Dict[str, Any]) -> bool:
    if lu.get("position_id") == 24:
        return True
    pos_obj = lu.get("position") if isinstance(lu.get("position"), dict) else {}
    if str(pos_obj.get("code") or pos_obj.get("developer_name") or "").lower() in ("goalkeeper", "gk"):
        return True
    ff = str(lu.get("formation_field") or "").strip()
    if ff == "1:1":
        return True
    return lu.get("formation_position") == 1


def _formation_field_sort_key(lu: Dict[str, Any]) -> Tuple[int, int, int]:
    ff = str(lu.get("formation_field") or "").strip()
    m = re.match(r"^(\d+)\s*:\s*(\d+)$", ff)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(lu.get("formation_position") or 99))
    fp = int(lu.get("formation_position") or 99)
    return (99, fp, int(lu.get("jersey_number") or 99))


# ==============================================================================
# 3. Deterministischer Commentary- & Zonen-/Ziel-Parser
# ==============================================================================

def _format_sportmonks_minute(minute: Any, extra_minute: Any = None) -> str:
    m = int(minute or 0)
    ex = int(extra_minute) if extra_minute is not None and str(extra_minute).strip() != "" else 0
    if ex > 0:
        return f"{m}+{ex}'"
    return f"{m}'"


def _effective_minute(minute: Any, extra_minute: Any = None) -> int:
    m = int(minute or 0)
    ex = int(extra_minute) if extra_minute is not None and str(extra_minute).strip() != "" else 0
    return m + ex


def _parse_pre_goal_score(
    result_str: Optional[str],
    scoring_side: str,
    running_home: int,
    running_away: int,
) -> Tuple[int, int]:
    """
    Berechnet aus `event["result"]` (z. B. "1-2") und `scoring_side` ("home"/"away")
    den exakten Spielstand VOR dem Tor (z. B. 1:2 Auswärtstor -> score_home=1, score_away=1).
    """
    if result_str:
        m = re.match(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$", str(result_str))
        if m:
            post_h, post_a = int(m.group(1)), int(m.group(2))
            if scoring_side == "home":
                return max(0, post_h - 1), post_a
            return post_h, max(0, post_a - 1)
    return running_home, running_away


def _parse_pitch_zone_from_comment(comment_text: str) -> Tuple[float, float, Optional[str]]:
    """
    Übersetzt Sportmonks-Standard-Schusszonen in `(start_x, start_y, optional_finish_type)`
    im `normalized_100`-System (Tor bei x=100, y=50; y<50 = links, y>50 = rechts).
    """
    t = str(comment_text or "").lower()

    if "very close range" in t:
        return 95.0, 50.0, "tap_in"
    if "left side of the six yard box" in t or "left side of the six-yard box" in t:
        return 93.0, 45.5, "tap_in"
    if "right side of the six yard box" in t or "right side of the six-yard box" in t:
        return 93.0, 54.5, "tap_in"
    if "six yard box" in t or "six-yard box" in t:
        return 94.0, 50.0, "tap_in"
    if "left side of the box" in t:
        return 90.0, 36.0, None
    if "right side of the box" in t:
        return 90.0, 64.0, None
    if "center of the box" in t or "centre of the box" in t:
        return 89.0, 50.0, None
    if "outside the box" in t or "long range" in t:
        if "left" in t and "bottom left" not in t and "top left" not in t:
            return 80.0, 40.0, "power"
        if "right" in t and "bottom right" not in t and "top right" not in t:
            return 80.0, 60.0, "power"
        return 80.0, 50.0, "power"
    return 88.5, 50.0, None


def _parse_goal_mouth_from_comment(comment_text: str) -> Tuple[float, float, str]:
    """
    Übersetzt Sportmonks-Torecken-Phrasen in `(goal_mouth_y, goal_mouth_z, target_slot)`
    kompatibel mit `resolve_goal_target_from_event` (`normalized_100`, center=50, high_z>=1.45).
    """
    t = str(comment_text or "").lower()
    if "top left corner" in t or "high left" in t:
        return 46.8, 2.05, "goal_left_corner"
    if "top right corner" in t or "high right" in t:
        return 53.2, 2.05, "goal_right_corner"
    if "bottom left corner" in t or "low left" in t:
        return 46.8, 0.45, "goal_left_down"
    if "bottom right corner" in t or "low right" in t:
        return 53.2, 0.45, "goal_right_down"
    if "high centre" in t or "high center" in t or "top centre" in t or "top center" in t:
        return 50.0, 1.88, "goal_middle_high"
    if "centre of the goal" in t or "center of the goal" in t or "bottom centre" in t or "bottom center" in t:
        return 50.0, 0.65, "goal_middle"
    # Fallback: leichter Winkel unten rechts
    return 53.2, 0.55, "goal_right_down"


def _parse_body_part(event: Dict[str, Any], comment_text: str) -> str:
    sub = event.get("subtype") if isinstance(event.get("subtype"), dict) else {}
    raw = " ".join([
        str(sub.get("code") or ""),
        str(sub.get("name") or ""),
        str(event.get("info") or ""),
        str(comment_text or ""),
    ]).lower()
    if "header" in raw or "headed" in raw:
        return "head"
    if "left-footed" in raw or "left foot" in raw or "left-foot" in raw:
        return "left_foot"
    if "right-footed" in raw or "right foot" in raw or "right-foot" in raw:
        return "right_foot"
    return "right_foot"


def _parse_assist_modifier(comment_text: str) -> Optional[str]:
    t = str(comment_text or "").lower()
    if "through ball" in t:
        return "through_ball"
    if "cross" in t:
        return "cross"
    if "chip" in t or "lob" in t:
        return "chip"
    if "panenka" in t:
        return "panenka"
    if "deflected" in t:
        return "deflected"
    return None


def _is_administrative_comment(comment_text: str) -> bool:
    t = str(comment_text or "").lower()
    return any(
        k in t
        for k in (
            "fourth official",
            "added time",
            "substitution",
            "delay in the match",
            "delay is over",
            "half begins",
            "half ends",
            "var is checking",
        )
    )


def _is_play_break_comment(comment_text: str) -> bool:
    """
    Erkennt Spielunterbrechungen oder Ballverluste, die einen früheren Standard
    (z. B. eine frühere Ecke) sauber vom späteren Tor entkoppeln.
    """
    t = str(comment_text or "").lower()
    return any(
        k in t
        for k in (
            "offside",
            "foul committed",
            "commits a foul",
            "wins a free kick",
            "attempt missed",
            "goal kick",
            "hand ball",
            "dangerous play",
            "yellow card",
            "red card",
        )
    )


def _match_goal_comment_and_pre_context(
    event: Dict[str, Any],
    comments: List[Dict[str, Any]],
    scoring_team_name: str,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Ordnet einem Tor-Event die passende `comments`-Zeile (`is_goal=True` / gleiche Minute) zu
    und extrahiert das Vor-Kontext-Fenster (vorherige Spiel-Kommentare innerhalb <= 2 echten Min
    für dasselbe Team ohne dazwischenliegende Spielunterbrechung/Ballverlust).
    """
    if not comments:
        return None, []

    ordered = sorted(
        comments,
        key=lambda c: (
            int(c.get("minute") or 0),
            int(c.get("extra_minute") or 0),
            int(c.get("order") or 0),
            int(c.get("id") or 0),
        ),
    )

    ev_min = int(event.get("minute") or 0)
    ev_extra = int(event.get("extra_minute") or 0)
    ev_eff = _effective_minute(ev_min, ev_extra)
    scorer_norm = _normalize_text(str(event.get("player_name") or ""))
    scorer_tokens = [tok for tok in scorer_norm.split() if len(tok) >= 3]
    scorer_last = scorer_tokens[-1] if scorer_tokens else ""
    scorer_first = scorer_tokens[0] if len(scorer_tokens) >= 2 else ""

    _non_goal_re = re.compile(
        r"\b(?:missed opportunity|opportunity squandered|opportunity wasted|"
        r"awarded a free kick|free kick in the defensive|free kick in the attacking|"
        r"foul by|committed a foul|yellow card|red card|offside|corner conceded|"
        r"saved by|attempt saved|attempt blocked|attempt missed|substitution)\b",
        re.IGNORECASE,
    )
    _goal_marker_re = re.compile(
        r"\b(?:goal!|scores\b|finds the back of the net|puts .{1,40} ahead|"
        r"takes the lead|levels\b|equalises|equalizes|all square)\b",
        re.IGNORECASE,
    )

    best_idx: Optional[int] = None
    best_score = -1
    for i, c in enumerate(ordered):
        c_min = int(c.get("minute") or 0)
        c_ex = int(c.get("extra_minute") or 0)
        c_eff = _effective_minute(c_min, c_ex)
        # Enges Minutenfenster (ev_eff-1 .. ev_eff+1; Sportmonks loggt 'Goal!' teils in min+1)
        if not (ev_eff - 1 <= c_eff <= ev_eff + 1):
            continue
        c_raw = str(c.get("comment") or "")
        c_low = c_raw.lower()
        # Offensichtliche Nicht-Tor-Kommentare hart ausschließen (auch wenn Sportmonks is_goal=True setzt!)
        if _non_goal_re.search(c_raw) and "goal!" not in c_low:
            continue
        score = 0
        if "goal!" in c_low:
            score += 12
        elif _goal_marker_re.search(c_raw):
            score += 8
        c_norm = _normalize_text(c_raw)
        if scorer_last and scorer_last in c_norm:
            score += 10
            if scorer_first and scorer_first in c_norm:
                score += 4
        if c.get("is_goal"):
            score += 6
        if c_min == ev_min and c_ex == ev_extra:
            score += 4
        elif c_eff in (ev_eff, ev_eff + 1):
            score += 2
        if score > best_score and score >= 12:
            best_score = score
            best_idx = i

    if best_idx is None:
        return None, []

    goal_comment = ordered[best_idx]
    goal_eff = _effective_minute(goal_comment.get("minute"), goal_comment.get("extra_minute"))
    team_norm = _normalize_text(scoring_team_name)
    team_tokens = [tok for tok in team_norm.split() if len(tok) >= 4]

    def _mentions_team(txt: str) -> bool:
        nt = _normalize_text(txt)
        if team_norm and team_norm in nt:
            return True
        return any(tok in nt for tok in team_tokens)

    pre_context: List[Dict[str, Any]] = []
    # Paket I2 Fix: Strikt effektive Minute (minute + extra_minute), max_gap = 2 Min (nie 3 Min!),
    # und sofort abbrechen bei Spielunterbrechung/Gegneraktion.
    for j in range(best_idx - 1, -1, -1):
        prev = ordered[j]
        prev_txt = str(prev.get("comment") or "")
        if _is_administrative_comment(prev_txt):
            continue
        prev_eff = _effective_minute(prev.get("minute"), prev.get("extra_minute"))
        if (goal_eff - prev_eff) > 2:
            break
        if prev.get("is_goal") or _is_play_break_comment(prev_txt):
            break
        if not _mentions_team(prev_txt):
            # Spielaktion des Gegners dazwischen -> vorherige Kette abbrechen
            break
        pre_context.append(prev)
        if len(pre_context) >= 3:
            break

    pre_context.reverse()
    return goal_comment, pre_context


def _extract_saved_attempt_info(comment_text: str) -> Tuple[Optional[str], Optional[str], Optional[float], Optional[float]]:
    """Extrahiert aus 'Attempt saved. <Spieler> from <Team> has a left-footed shot ...' Schütze, Körperteil & Zone."""
    t = str(comment_text or "")
    shooter_name: Optional[str] = None
    m = re.search(r"Attempt (?:saved|blocked)\.\s+([A-ZÄÖÜ][^.,]+?)\s+(?:from|of)\s+", t)
    if m:
        shooter_name = m.group(1).strip()
    bp = "head" if ("header" in t.lower() or "headed" in t.lower()) else (
        "left_foot" if "left-footed" in t.lower() else ("right_foot" if "right-footed" in t.lower() else None)
    )
    sx, sy, _ = _parse_pitch_zone_from_comment(t)
    return shooter_name, bp, sx, sy


def _extract_participants_map(fixture: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    participants = fixture.get("participants") or []
    home_p: Dict[str, Any] = {}
    away_p: Dict[str, Any] = {}
    for p in participants:
        loc = str((p.get("meta") or {}).get("location", "")).lower()
        if loc == "home":
            home_p = p
        elif loc == "away":
            away_p = p
    if not home_p and len(participants) >= 1:
        home_p = participants[0]
    if not away_p and len(participants) >= 2:
        away_p = participants[1]
    return home_p, away_p


# ==============================================================================
# 4. Hauptfunktion A: Fixture -> List[MatchEventPayload]
# ==============================================================================

def sportmonks_fixture_to_goal_records(
    fixture_data: Dict[str, Any],
    team_sprite_overrides: Optional[Dict[str, str]] = None,
    view: str = "front_view",
    aspect_ratio: str = "9:16",
    ambient_crowd: str = "full",
    celebration_closeup: bool = True,
    project_root: Optional[Path | str] = None,
) -> List[Dict[str, Any]]:
    """
    Wandelt ein komplettes Sportmonks-Fixture-Dict deterministisch und 100 % offline
    in chronologische Goal-Records (`event_payload`, `commentary`, `score_after`, `scorer_name`, ...) um.
    """
    root = _resolve_project_root(project_root)
    fx = _unwrap_fixture(fixture_data)
    home_p, away_p = _extract_participants_map(fx)
    home_sm_id = home_p.get("id")
    away_sm_id = away_p.get("id")
    home_name = str(home_p.get("name") or "Home")
    away_name = str(away_p.get("name") or "Away")

    home_club_id = resolve_team_sprite_club(home_name, team_sprite_overrides, project_root=root)
    away_club_id = resolve_team_sprite_club(away_name, team_sprite_overrides, project_root=root, avoid_club=home_club_id)
    home_out_kit, _ = _pick_default_kits_for_club(home_club_id, root, preferred_kit="home")
    away_out_kit, _ = _pick_default_kits_for_club(away_club_id, root, preferred_kit="away", avoid_kit=home_out_kit)

    lineups = fx.get("lineups") or []
    home_lu = [l for l in lineups if l.get("team_id") == home_sm_id]
    away_lu = [l for l in lineups if l.get("team_id") == away_sm_id]
    home_mapper = _TeamSpriteMapper(home_club_id, home_lu, root)
    away_mapper = _TeamSpriteMapper(away_club_id, away_lu, root)

    events = fx.get("events") or []
    comments = fx.get("comments") or fx.get("commentaries") or []

    # Alle Tor-Events filtern & chronologisch sortieren
    goal_events: List[Dict[str, Any]] = []
    for ev in events:
        t_obj = ev.get("type") if isinstance(ev.get("type"), dict) else {}
        t_code = str(t_obj.get("code") or t_obj.get("developer_name") or t_obj.get("name") or "").lower()
        t_id = ev.get("type_id")
        if "disallowed" in t_code or "missed" in t_code:
            continue
        if t_id in (14, 15, 16) or t_code in ("goal", "penalty", "own-goal", "owngoal"):
            goal_events.append(ev)

    goal_events.sort(
        key=lambda e: (
            int(e.get("minute") or 0),
            int(e.get("extra_minute") or 0),
            int(e.get("sort_order") or 0),
            int(e.get("id") or 0),
        )
    )

    records: List[Dict[str, Any]] = []
    running_h, running_a = 0, 0
    fixture_id = fx.get("id") or 0

    for idx_g, ev in enumerate(goal_events, start=1):
        t_obj = ev.get("type") if isinstance(ev.get("type"), dict) else {}
        t_code = str(t_obj.get("code") or t_obj.get("developer_name") or "").lower()
        is_own_goal = (ev.get("type_id") == 15) or ("own" in t_code)

        ev_team_id = ev.get("participant_id")
        is_home_event = (ev_team_id == home_sm_id)
        # Sportmonks v3 sets participant_id on own-goal events (type_id=15) to the benefiting team.
        scoring_side = "home" if is_home_event else "away"

        score_h, score_a = _parse_pre_goal_score(ev.get("result"), scoring_side, running_h, running_a)
        if scoring_side == "home":
            running_h, running_a = score_h + 1, score_a
            atk_club, def_club = home_club_id, away_club_id
            atk_mapper, def_mapper = home_mapper, away_mapper
            scoring_team_name = home_name
        else:
            running_h, running_a = score_h, score_a + 1
            atk_club, def_club = away_club_id, home_club_id
            atk_mapper, def_mapper = away_mapper, home_mapper
            scoring_team_name = away_name

        minute_str = _format_sportmonks_minute(ev.get("minute"), ev.get("extra_minute"))
        period = 1 if int(ev.get("minute") or 1) <= 45 else 2

        goal_comment, pre_context = _match_goal_comment_and_pre_context(ev, comments, scoring_team_name)
        g_txt = str((goal_comment or {}).get("comment") or "")
        g_txt_l = g_txt.lower()
        pre_txt_l = " ".join(str(c.get("comment") or "") for c in pre_context).lower()
        goal_eff = _effective_minute(
            (goal_comment or ev).get("minute"),
            (goal_comment or ev).get("extra_minute"),
        )

        # 1. Event-Typ, Play-Pattern & Rebound aus Event + Kommentar + Vor-Kontext
        # WICHTIG: "bottom left corner" / "top right corner" ist die Torecke, KEIN Eckball!
        # Paket I2 Fix: Vor-Kontext-Ecke zählt NUR bei <= 1 echter Minute Abstand zum Tor!
        _corner_kick_re = re.compile(
            r"\b(?:corner awarded|corner kick|following a corner|from a corner|wins a corner|takes a corner)\b",
            re.IGNORECASE,
        )
        _penalty_text_re = re.compile(
            r"\b(?:penalty kick|from the penalty spot|converts the penalty|scores the penalty|"
            r"scores from the spot|penalty goal)\b|\bpenalty\b(?!\s+(?:area|box))",
            re.IGNORECASE,
        )
        is_penalty = (ev.get("type_id") == 16) or (t_code == "penalty") or bool(_penalty_text_re.search(g_txt_l))
        is_direct_fk = ("direct free kick" in g_txt_l) or ("from a free kick" in g_txt_l)
        has_recent_corner_pre = any(
            bool(_corner_kick_re.search(str(c.get("comment") or "")))
            and (goal_eff - _effective_minute(c.get("minute"), c.get("extra_minute"))) <= 1
            for c in pre_context
        )
        has_corner_ctx = bool(_corner_kick_re.search(g_txt_l) or has_recent_corner_pre)
        has_fk_ctx = ("free kick" in pre_txt_l) and not is_direct_fk
        is_counter = ("fast break" in g_txt_l) or ("counter" in g_txt_l) or ("fast break" in pre_txt_l)

        saved_comment = None
        if pre_context:
            last_pre_comment = str(pre_context[-1].get("comment") or "")
            if re.search(
                r"\battempt (?:saved|blocked)\b|\b(?:hits?|strikes?) the (?:left |right )?(?:post|crossbar|bar|woodwork)\b",
                last_pre_comment,
                re.IGNORECASE,
            ):
                saved_comment = pre_context[-1]
        is_rebound = False
        initial_shot_outcome: Optional[str] = None
        init_shooter_name: Optional[str] = None
        init_bp: Optional[str] = None
        init_sx: Optional[float] = None
        init_sy: Optional[float] = None

        if saved_comment is not None and not is_penalty:
            sc_txt = str(saved_comment.get("comment") or "")
            is_rebound = True
            initial_shot_outcome = "miss_post" if any(k in sc_txt.lower() for k in ("hits the", "post", "crossbar", "bar")) else "gk_block"
            init_shooter_name, init_bp, init_sx, init_sy = _extract_saved_attempt_info(sc_txt)

        if is_penalty:
            event_type = "penalty"
            play_pattern = "penalty"
        elif is_direct_fk:
            event_type = "freekick"
            play_pattern = "from_free_kick"
        elif has_corner_ctx:
            event_type = "corner"
            play_pattern = "from_corner"
        elif is_counter:
            event_type = "open_play"
            play_pattern = "from_counter"
        elif has_fk_ctx:
            event_type = "open_play"
            play_pattern = "from_free_kick"
        else:
            event_type = "open_play"
            play_pattern = "regular_play"

        # 2. Zone, Torziel, Körperteil & Assist-Modifier
        start_x, start_y, zone_finish_type = _parse_pitch_zone_from_comment(g_txt)
        if is_penalty:
            start_x, start_y = 89.5, 50.0
        gm_y, gm_z, target_slot = _parse_goal_mouth_from_comment(g_txt)
        body_part = _parse_body_part(ev, g_txt)
        shot_modifier = _parse_assist_modifier(g_txt)

        # Provenance: track regex/commentary defaults explicitly (never silently)
        sm_defaults: List[str] = []
        if not g_txt.strip():
            sm_defaults.append("commentary_missing")
        else:
            if not is_penalty and (start_x, start_y, zone_finish_type) == (88.5, 50.0, None):
                sm_defaults.append("default_zone")
            if not any(k in g_txt_l for k in ("top left", "high left", "top right", "high right", "bottom left", "low left", "bottom right", "low right", "high centre", "high center", "top centre", "top center", "centre of the goal", "center of the goal", "bottom centre", "bottom center")):
                sm_defaults.append("default_corner")
            sub_obj = ev.get("subtype") if isinstance(ev.get("subtype"), dict) else {}
            bp_raw = " ".join([str(sub_obj.get("code") or ""), str(sub_obj.get("name") or ""), str(ev.get("info") or ""), g_txt_l]).lower()
            if not any(k in bp_raw for k in ("header", "headed", "left-footed", "left foot", "left-foot", "right-footed", "right foot", "right-foot")):
                sm_defaults.append("default_foot")
        finish_type = zone_finish_type
        if body_part == "head":
            finish_type = "header"
        elif is_penalty and shot_modifier == "panenka":
            finish_type = "panenka"
        elif event_type == "corner" and not is_rebound and finish_type == "tap_in":
            # CornerPlaybook nutzt volley/header für Direktabnahmen
            finish_type = "volley"

        # 3. Spieler-Sprites + Display-Overrides auflösen
        used_atk: set[str] = set()
        used_def: set[str] = set()
        overrides: Dict[str, Dict[str, Any]] = {}

        shooter_sprite, shooter_ov = atk_mapper.resolve(
            sm_player_id=ev.get("player_id"),
            player_name=ev.get("player_name"),
            is_gk=False,
        )
        if shooter_sprite:
            used_atk.add(shooter_sprite)
        if shooter_ov and shooter_sprite:
            overrides[shooter_sprite] = shooter_ov

        # Passer / Assister (oder Eckenschütze)
        passer_sm_id = ev.get("related_player_id")
        passer_name = ev.get("related_player_name")
        if passer_sm_id or passer_name:
            passer_sprite, passer_ov = atk_mapper.resolve(
                sm_player_id=passer_sm_id,
                player_name=passer_name,
                is_gk=False,
                exclude_sprites=used_atk,
            )
        else:
            passer_sprite, passer_ov = atk_mapper.pick_default_outfielder(exclude_sprites=used_atk)
        if passer_sprite:
            used_atk.add(passer_sprite)
        if passer_ov and passer_sprite:
            overrides[passer_sprite] = passer_ov

        # Initial-Schütze bei Rebound (z. B. Chuki vor Dinkçi-Abstauber)
        init_shooter_sprite: Optional[str] = None
        if is_rebound:
            if init_shooter_name:
                init_shooter_sprite, init_ov = atk_mapper.resolve(
                    player_name=init_shooter_name,
                    is_gk=False,
                    exclude_sprites={passer_sprite},
                )
                if init_ov and init_shooter_sprite:
                    overrides[init_shooter_sprite] = init_ov
            else:
                init_shooter_sprite = shooter_sprite

        gk_sprite, gk_ov = def_mapper.pick_starting_gk()
        used_def.add(gk_sprite)
        if gk_ov:
            overrides[gk_sprite] = gk_ov

        def_sprite, def_ov = def_mapper.pick_default_outfielder(
            exclude_sprites=used_def,
            prefer_defenders=True,
        )
        used_def.add(def_sprite)
        if def_ov:
            overrides[def_sprite] = def_ov

        # Pass-Startpunkt bei Open-Play-Assist sinnvoll vor Schusspunkt setzen
        eff_start_x, eff_start_y = start_x, start_y
        eff_end_x, eff_end_y = start_x, start_y
        if event_type == "open_play" and (passer_sm_id or passer_name or shot_modifier in ("through_ball", "cross")):
            eff_start_x = round(max(62.0, start_x - (14.0 if is_counter else 10.0)), 1)
            eff_start_y = round(max(18.0, min(82.0, start_y + (-12.0 if start_y >= 50.0 else 12.0))), 1)
            eff_end_x, eff_end_y = start_x, start_y
            if not shot_modifier:
                shot_modifier = "through_ball" if is_counter else "pass"

        team_disp_ov: Dict[str, str] = {}
        if home_club_id and home_name:
            team_disp_ov[home_club_id] = home_name
        if away_club_id and away_name:
            team_disp_ov[away_club_id] = away_name

        sm_player_remapped: List[Dict[str, Any]] = []
        for _role_lbl, _sp_id, _mapper in (
            ("shooter_id", shooter_sprite, atk_mapper),
            ("passer_id", passer_sprite if (passer_sm_id or passer_name) else None, atk_mapper),
            ("goalkeeper_id", gk_sprite, def_mapper),
            ("defender_id", def_sprite, def_mapper),
        ):
            if _sp_id and _sp_id in _mapper.remapped_by_sprite:
                _rm = dict(_mapper.remapped_by_sprite[_sp_id])
                _rm["role"] = _role_lbl
                sm_player_remapped.append(_rm)

        sm_provenance: Dict[str, Any] = {}
        if sm_defaults:
            sm_provenance["defaults_used"] = sm_defaults
        if sm_player_remapped:
            sm_provenance["player_remapped"] = sm_player_remapped

        payload = MatchEventPayload(
            event_id=f"sm_{fixture_id}_goal_{idx_g}_{ev.get('id')}",
            event_type=event_type,
            play_pattern=play_pattern,
            coord_system="normalized_100",
            start_x=eff_start_x,
            start_y=eff_start_y,
            end_x=eff_end_x,
            end_y=eff_end_y,
            goal_mouth_y=gm_y,
            goal_mouth_z=gm_z,
            target=target_slot,
            outcome="goal",
            shooter_id=shooter_sprite,
            passer_id=passer_sprite if (passer_sm_id or passer_name) else None,
            goalkeeper_id=gk_sprite,
            defender_id=def_sprite,
            body_part=body_part,
            shot_modifier=shot_modifier,
            finish_type=finish_type,
            home_team=home_club_id,
            away_team=away_club_id,
            attacking_team=atk_club,
            defending_team=def_club,
            home_kit=home_out_kit,
            away_kit=away_out_kit,
            view=view,
            target_goal_side="home" if view == "front_view" else "auto",
            period=period,
            aspect_ratio=aspect_ratio,
            ambient_crowd=ambient_crowd,
            is_rebound=is_rebound,
            initial_shot_outcome=initial_shot_outcome,
            initial_shooter_id=init_shooter_sprite,
            initial_body_part=init_bp if init_bp in ("right_foot", "left_foot", "head") else ("head" if is_rebound and has_corner_ctx else None),
            initial_start_x=init_sx if is_rebound else None,
            initial_start_y=init_sy if is_rebound else None,
            score_home=score_h,
            score_away=score_a,
            minute=minute_str,
            player_display_overrides=overrides,
            team_display_overrides=team_disp_ov or None,
            celebration_closeup=celebration_closeup,
            provenance=sm_provenance,
        )
        # Kontext-Boost: unmittelbar vorausgegangene Events (z.B. Freistoß/Ecke/Parade <= 1 Min vor Tor)
        ev_min_eff = _effective_minute(ev.get("minute"), ev.get("extra_minute"))
        ev_sort_key = (ev_min_eff, int(ev.get("sort_order") or 0), int(ev.get("id") or 0))
        _pre_event_ignore = {"goal", "own-goal", "owngoal", "substitution", "var", "yellowcard", "redcard", "yellowredcard"}
        pre_events: List[Dict[str, Any]] = []
        for cand in events:
            if not isinstance(cand, dict) or cand.get("id") == ev.get("id"):
                continue
            c_min_eff = _effective_minute(cand.get("minute"), cand.get("extra_minute"))
            if not (ev_min_eff - 1 <= c_min_eff <= ev_min_eff):
                continue
            c_sort_key = (c_min_eff, int(cand.get("sort_order") or 0), int(cand.get("id") or 0))
            if c_sort_key >= ev_sort_key:
                continue
            ct_obj = cand.get("type") if isinstance(cand.get("type"), dict) else {}
            ct_code = str(ct_obj.get("code") or ct_obj.get("developer_name") or ct_obj.get("name") or "").strip().lower()
            if not ct_code or any(ig in ct_code for ig in _pre_event_ignore):
                continue
            pre_events.append({
                "minute": _format_sportmonks_minute(cand.get("minute"), cand.get("extra_minute")),
                "type": str(ct_obj.get("name") or ct_code),
                "code": ct_code,
                "player_name": str(cand.get("player_name") or ""),
                "detail": str(cand.get("addition") or cand.get("info") or ""),
            })
        pre_events = pre_events[-3:]

        hint_parts: List[str] = []
        if pre_events:
            last_pe = pre_events[-1]
            hint_parts.append(f"Vor-Event: {last_pe['type']} ({last_pe['minute']})")
        elif pre_context:
            hint_parts.append(f"Vor-Kontext: {str(pre_context[-1].get('comment') or '')[:90]}")
        if g_txt:
            hint_parts.append(f"Ticker: {g_txt[:140]}")
        context_hint = " · ".join(hint_parts)

        records.append({
            "index": idx_g,
            "minute": minute_str,
            "scoring_side": scoring_side,
            "scoring_team_name": scoring_team_name,
            "scorer_name": str(ev.get("player_name") or shooter_ov.get("name") or shooter_sprite or ""),
            "assist_name": str(ev.get("related_player_name") or "") or None,
            "score_before": f"{score_h}:{score_a}",
            "score_after": f"{running_h}:{running_a}",
            "commentary": g_txt,
            "pre_context_comments": [str(c.get("comment") or "") for c in pre_context if c.get("comment")],
            "pre_events": pre_events,
            "context_hint": context_hint,
            "ingest_warnings": list(dict.fromkeys(home_mapper.warnings + away_mapper.warnings)),
            "event_payload": payload,
        })

    return records


def sportmonks_fixture_to_goal_events(
    fixture_data: Dict[str, Any],
    team_sprite_overrides: Optional[Dict[str, str]] = None,
    view: str = "front_view",
    aspect_ratio: str = "9:16",
    ambient_crowd: str = "full",
    celebration_closeup: bool = True,
    project_root: Optional[Path | str] = None,
) -> List[MatchEventPayload]:
    """
    Wandelt ein komplettes Sportmonks-Fixture-Dict deterministisch und 100 % offline
    in eine chronologische Liste validierter `MatchEventPayload`-Objekte für alle Tore um.
    """
    records = sportmonks_fixture_to_goal_records(
        fixture_data=fixture_data,
        team_sprite_overrides=team_sprite_overrides,
        view=view,
        aspect_ratio=aspect_ratio,
        ambient_crowd=ambient_crowd,
        celebration_closeup=celebration_closeup,
        project_root=project_root,
    )
    return [r["event_payload"] for r in records]


def convert_sportmonks_goal_to_playbook(
    event: MatchEventPayload,
    project_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    0-Klick-Wrapper um `convert_match_event_to_playbook`, der zusätzlich automatisch
    die tatsächlich gerenderten GK-Kits (`gk_away` / `gk`) aus dem Ready-Pool setzt.
    """
    root = _resolve_project_root(project_root)
    pb = convert_match_event_to_playbook(event, project_root=root)
    _, h_gk_kit = _pick_default_kits_for_club(str(pb.get("home_team") or event.home_team), root)
    _, a_gk_kit = _pick_default_kits_for_club(str(pb.get("away_team") or event.away_team), root)
    def_team = str(pb.get("defending_team") or event.defending_team or event.away_team)
    _, d_gk_kit = _pick_default_kits_for_club(def_team, root)
    pb["home_gk_kit"] = h_gk_kit
    pb["away_gk_kit"] = a_gk_kit
    pb["gk_kit"] = d_gk_kit
    return pb


# ==============================================================================
# 5. Hauptfunktion B: Fixture -> Dict[str, LineupPlaybook]
# ==============================================================================

def _build_team_lineup(
    team_sm_id: Any,
    formation_str: str,
    lineups: List[Dict[str, Any]],
    mapper: _TeamSpriteMapper,
) -> Tuple[TeamLineup, Dict[str, Dict[str, Any]]]:
    starters = [l for l in lineups if l.get("team_id") == team_sm_id and l.get("type_id") == 11]
    starters.sort(key=_formation_field_sort_key)

    gk_entry = next((s for s in starters if _is_gk_lineup_entry(s)), None)
    field_entries = [s for s in starters if s is not gk_entry]

    overrides: Dict[str, Dict[str, Any]] = {}
    if gk_entry is not None:
        gk_sprite, gk_ov = mapper.resolve(
            sm_player_id=gk_entry.get("player_id"),
            player_name=_extract_lineup_player_name(gk_entry),
            is_gk=True,
        )
        if not gk_sprite:
            gk_sprite, gk_ov = mapper.pick_starting_gk()
    else:
        gk_sprite, gk_ov = mapper.pick_starting_gk()
    if not gk_sprite:
        gk_sprite = "default_gk"
    if gk_ov and gk_sprite:
        overrides[gk_sprite] = gk_ov

    used_field: set[str] = set()
    field_sprites: List[str] = []
    for fe in field_entries[:10]:
        sp, ov = mapper.resolve(
            sm_player_id=fe.get("player_id"),
            player_name=_extract_lineup_player_name(fe),
            is_gk=False,
            exclude_sprites=used_field,
        )
        if not sp:
            continue
        used_field.add(sp)
        field_sprites.append(sp)
        if ov:
            overrides[sp] = ov

    while len(field_sprites) < 10:
        sp, ov = mapper.pick_default_outfielder(exclude_sprites=used_field)
        if not sp:
            sp = f"default_outfield_{len(field_sprites) + 1}"
            ov = None
        used_field.add(sp)
        field_sprites.append(sp)
        if ov and sp not in overrides:
            overrides[sp] = ov

    return TeamLineup(gk=gk_sprite, players=field_sprites, formation=formation_str or "4-2-3-1"), overrides


def sportmonks_fixture_to_lineup_playbooks(
    fixture_data: Dict[str, Any],
    team_sprite_overrides: Optional[Dict[str, str]] = None,
    view: str = "front_view",
    aspect_ratio: str = "9:16",
    project_root: Optional[Path | str] = None,
) -> Dict[str, LineupPlaybook]:
    """
    Übersetzt `formations` + alle 11 Starter (`type_id == 11`, sortiert über `formation_field`)
    eines Sportmonks-Fixtures in validierte `LineupPlaybook`-Objekte (`{"home": ..., "away": ...}`)
    inkl. automatischem Ready-Pool-Mapping und `player_display_overrides`.
    """
    root = _resolve_project_root(project_root)
    fx = _unwrap_fixture(fixture_data)
    home_p, away_p = _extract_participants_map(fx)
    home_sm_id = home_p.get("id")
    away_sm_id = away_p.get("id")
    home_name = str(home_p.get("name") or "Home")
    away_name = str(away_p.get("name") or "Away")

    home_club_id = resolve_team_sprite_club(home_name, team_sprite_overrides, project_root=root)
    away_club_id = resolve_team_sprite_club(away_name, team_sprite_overrides, project_root=root, avoid_club=home_club_id)
    h_out_kit, h_gk_kit = _pick_default_kits_for_club(home_club_id, root, preferred_kit="home")
    a_out_kit, a_gk_kit = _pick_default_kits_for_club(away_club_id, root, preferred_kit="away", avoid_kit=h_out_kit)

    formations = fx.get("formations") or []
    home_form = "4-2-3-1"
    away_form = "4-2-3-1"
    for fm in formations:
        loc = str(fm.get("location") or "").lower()
        pid = fm.get("participant_id")
        if loc == "home" or pid == home_sm_id:
            home_form = str(fm.get("formation") or home_form)
        elif loc == "away" or pid == away_sm_id:
            away_form = str(fm.get("formation") or away_form)

    lineups = fx.get("lineups") or []
    home_lu = [l for l in lineups if l.get("team_id") == home_sm_id]
    away_lu = [l for l in lineups if l.get("team_id") == away_sm_id]

    home_mapper = _TeamSpriteMapper(home_club_id, home_lu, root)
    away_mapper = _TeamSpriteMapper(away_club_id, away_lu, root)

    home_tl, home_ov = _build_team_lineup(home_sm_id, home_form, lineups, home_mapper)
    away_tl, away_ov = _build_team_lineup(away_sm_id, away_form, lineups, away_mapper)

    merged_ov: Dict[str, Dict[str, Any]] = {}
    merged_ov.update(away_ov)
    merged_ov.update(home_ov)

    team_disp_ov_lu: Dict[str, str] = {}
    if home_club_id and home_name:
        team_disp_ov_lu[home_club_id] = home_name
    if away_club_id and away_name:
        team_disp_ov_lu[away_club_id] = away_name

    pb_home = LineupPlaybook(
        playbook_type="lineup",
        view=view,
        goal_side="home",
        aspect_ratio=aspect_ratio,
        home_team=home_club_id,
        away_team=away_club_id,
        home_kit=h_out_kit,
        away_kit=a_out_kit,
        home_gk_kit=h_gk_kit,
        away_gk_kit=a_gk_kit,
        gk_kit=h_gk_kit,
        match_context=MatchContext(
            home_team=home_club_id,
            away_team=away_club_id,
            home_score=0,
            away_score=0,
            time_str="00:00",
        ),
        cast=LineupCast(home_team=home_tl, away_team=away_tl),
        player_display_overrides=merged_ov,
        team_display_overrides=team_disp_ov_lu or None,
    )

    merged_ov_away: Dict[str, Dict[str, Any]] = {}
    merged_ov_away.update(home_ov)
    merged_ov_away.update(away_ov)

    pb_away = LineupPlaybook(
        playbook_type="lineup",
        view=view,
        goal_side="home",
        aspect_ratio=aspect_ratio,
        home_team=away_club_id,
        away_team=home_club_id,
        home_kit=a_out_kit,
        away_kit=h_out_kit,
        home_gk_kit=a_gk_kit,
        away_gk_kit=h_gk_kit,
        gk_kit=a_gk_kit,
        match_context=MatchContext(
            home_team=home_club_id,
            away_team=away_club_id,
            home_score=0,
            away_score=0,
            time_str="00:00",
        ),
        cast=LineupCast(home_team=away_tl, away_team=home_tl),
        player_display_overrides=merged_ov_away,
        team_display_overrides=team_disp_ov_lu or None,
    )

    return {"home": pb_home, "away": pb_away}
