import json
import re
from pathlib import Path

VIEW_ID_ALIASES = {
    "side_left": "side_view",
    "side_right": "side_view",
    "side_view": "side_view",
    "goal_front": "front_view",
    "front_view": "front_view",
    "closeup_view": "side_closeup",
    "cam_side_left": "side_view",
    "cam_side_right": "side_view",
    "cam_side_view": "side_view",
    "cam_goal_front": "front_view",
    "cam_front_view": "front_view",
    "cam_front": "front_view",
    "home_goal_view": "front_view",
    "away_goal_view": "front_view",
    "front_home": "front_view",
    "front_away": "front_view",
    "side_home": "side_view",
    "side_away": "side_view",
    "side_view_home": "side_view",
    "side_view_away": "side_view",
    "full_pitch": "side_view",
}

def load_json(path: Path):
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception as e:
        raise RuntimeError(f"❌ JSON-Fehler in Datei '{path.name}': {e}")

def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def require(d, key, ctx):
    if key not in d:
        raise KeyError(f"Missing key '{key}' in {ctx}")
    return d[key]


def normalize_view_id(view_id: str) -> str:
    if not isinstance(view_id, str):
        raise TypeError(f"view_id must be a string, got {type(view_id).__name__}")
    normalized = view_id.lower().replace("-", "_")
    if ":" in normalized:
        normalized = normalized.split(":")[0]
    if normalized.startswith("cam_") and normalized not in VIEW_ID_ALIASES:
        normalized = normalized[4:]
    return VIEW_ID_ALIASES.get(normalized, normalized)

def resolve_action_path(actions_dir: Path, action_id: str) -> Path:
    """
    Sucht rekursiv in actions_dir nach einer JSON-Datei mit dem Namen action_id.json.
    Gibt den exakten Path zurück, wenn gefunden, andernfalls den Fallback-Pfad.
    """
    if action_id == "free_kick":
        action_id = "free_kick_r"

    if not actions_dir.exists():
        return actions_dir / f"{action_id}.json"
        
    for file_path in actions_dir.rglob("*.json"):
        if file_path.stem == action_id:
            return file_path
            
    return actions_dir / f"{action_id}.json"


_CLUB_NAME_INDEX_CACHE: dict[Path, dict[str, str]] = {}


def _normalize_club_lookup_key(value: str) -> str:
    """Normalisiert Vereins- und Anzeigenamen (inkl. Umlauten) für den Wappen-Lookup."""
    s = str(value or "").strip().lower()
    for src, dst in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        s = s.replace(src, dst)
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def _get_club_name_index(assets_root: Path) -> dict[str, str]:
    """Erstellt einen gecachten Index von normalisierten display_name/club_id auf kanonische club_id (SSOT leagues/ + config/clubs/)."""
    project_root = assets_root.parent
    clubs_dir = project_root / "config" / "clubs"
    if not clubs_dir.is_dir():
        fallback_root = Path(__file__).resolve().parents[3]
        if (fallback_root / "config" / "clubs").is_dir() or (fallback_root / "leagues").is_dir():
            project_root = fallback_root
            clubs_dir = project_root / "config" / "clubs"
    cache_key = project_root.resolve()
    cached = _CLUB_NAME_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    index: dict[str, str] = {}
    if clubs_dir.is_dir():
        for cfg_file in sorted(clubs_dir.glob("*.json")):
            cid = cfg_file.stem
            disp = ""
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
                cid = str(data.get("club_id") or cfg_file.stem).strip()
                disp = str(data.get("display_name") or "").strip()
            except Exception:
                pass
            index[_normalize_club_lookup_key(cid)] = cid
            index[_normalize_club_lookup_key(cfg_file.stem)] = cid
            if disp:
                index[_normalize_club_lookup_key(disp)] = cid

    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        for cfg_file in sorted(leagues_dir.glob("*/*/configs/club.json")):
            cid = cfg_file.parent.parent.name
            disp = ""
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
                cid = str(data.get("club_id") or cid).strip()
                disp = str(data.get("display_name") or "").strip()
            except Exception:
                pass
            index[_normalize_club_lookup_key(cid)] = cid
            index[_normalize_club_lookup_key(cfg_file.parent.parent.name)] = cid
            if disp:
                index[_normalize_club_lookup_key(disp)] = cid

    _CLUB_NAME_INDEX_CACHE[cache_key] = index
    return index


def resolve_club_logo_path(assets_root: Path, team_name: str, badge_mode: str = "stylized") -> Path | None:
    """
    SSOT Resolver für Vereinswappen / Nationalflaggen mit Laufzeit-Umschaltung (badge_mode).
    
    badge_mode:
        - "stylized" (Default): Lädt rechtssichere Pro-Crests aus assets/badges/stylized/
          (Fallback auf offizielle Wappen falls nicht vorhanden).
        - "official": Lädt Originalwappen aus assets/clubs/logo (Fallback auf stylized).
    
    Unterstützt Club-IDs ('werder_bremen', 'vfb_stuttgart'), Display-Namen ('SV Werder Bremen')
    sowie Standard-Ländercodes ('GER', 'POR', etc.).
    """
    if not team_name:
        return None

    code_map = {
        "GER": "germany",
        "FRA": "france",
        "POR": "portugal",
        "ENG": "england",
        "ESP": "spain",
        "ITA": "italy",
        "ARG": "argentina",
        "BRA": "brazil",
        "NED": "netherlands",
        "BEL": "belgium",
        "CRO": "croatia",
    }
    alias_map = {
        "bayern_muenchen": ["fc_bayern", "bayern"],
        "fc_bayern": ["bayern_muenchen"],
        "fc_bayern_muenchen": ["bayern_muenchen", "fc_bayern"],
        "schalke_04": ["fc_schalke", "schalke"],
        "fc_schalke": ["schalke_04"],
        "fc_schalke_04": ["schalke_04", "fc_schalke"],
        "sv_werder_bremen": ["werder_bremen"],
        "svw": ["werder_bremen"],
        "werder": ["werder_bremen"],
        "bremen": ["werder_bremen"],
        "vfb": ["vfb_stuttgart"],
        "bvb": ["borussia_dortmund"],
        "fcb": ["bayern_muenchen", "fc_bayern"],
        "b04": ["bayer_leverkusen"],
        "sge": ["eintracht_frankfurt"],
        "rbl": ["rb_leipzig"],
        "scf": ["sc_freiburg"],
        "tsg": ["tsg_hoffenheim"],
        "fca": ["fc_augsburg"],
        "fcu": ["union_berlin"],
        "m05": ["mainz_05"],
        "bmg": ["borussia_moenchengladbach"],
        "hsv": ["hamburger_sv"],
        "s04": ["schalke_04"],
        "koe": ["koeln"],
        "effzeh": ["koeln"],
        "bayer_04_leverkusen": ["bayer_leverkusen"],
        "sv_07_elversberg": ["elversberg"],
        "1_fc_koeln": ["koeln"],
        "1_fsv_mainz_05": ["mainz_05"],
        "sc_paderborn_07": ["paderborn"],
        "1_fc_union_berlin": ["union_berlin"],
    }

    clean_str = str(team_name).strip()
    mapped = code_map.get(clean_str.upper())
    key = mapped if mapped else clean_str.lower().replace(" ", "_")
    norm_key = mapped if mapped else _normalize_club_lookup_key(clean_str)

    keys_to_check: list[str] = []
    def _add_key(cand: str) -> None:
        if cand and cand not in keys_to_check:
            keys_to_check.append(cand)

    _add_key(key)
    _add_key(norm_key)

    club_index = _get_club_name_index(assets_root)
    if norm_key in club_index:
        _add_key(club_index[norm_key])

    for k in list(keys_to_check):
        for alias in alias_map.get(k, ()):
            _add_key(alias)

    # Substring-Fallback gegen bekannte club_ids (längster Treffer zuerst)
    if norm_key:
        for cid in sorted(set(club_index.values()), key=len, reverse=True):
            cid_norm = _normalize_club_lookup_key(cid)
            if cid_norm and (cid_norm in norm_key or norm_key in cid_norm):
                _add_key(cid)
                for alias in alias_map.get(cid, ()):
                    _add_key(alias)

    stylized_candidates = []
    official_candidates = []
    
    for k in keys_to_check:
        stylized_candidates.extend([
            assets_root / "badges" / "stylized" / f"{k}.png",
            assets_root / "badges" / "stylized" / f"{k}.PNG",
        ])
        official_candidates.extend([
            assets_root / "clubs" / "logo" / f"{k}.png",
            assets_root / "clubs" / "logo" / f"{k}.PNG",
            assets_root / "clubs" / f"{k}.png",
            assets_root / "clubs" / f"{k}.PNG",
            assets_root / "overlay" / "flags" / f"{k}.png",
            assets_root / "overlay" / "flags" / f"{k}.PNG",
            assets_root / "logos" / f"{k}.png",
            assets_root / "logos" / f"{k}.PNG",
        ])

    def _find_official() -> Path | None:
        for p in official_candidates:
            if p.is_file():
                return p
        logo_dir = assets_root / "clubs" / "logo"
        if logo_dir.is_dir():
            for f in logo_dir.iterdir():
                if f.is_file() and any(f.stem.lower() == k.lower() for k in keys_to_check):
                    return f
        return None

    def _find_stylized() -> Path | None:
        for p in stylized_candidates:
            if p.is_file():
                return p
        return None

    if str(badge_mode).lower() == "official":
        return _find_official() or _find_stylized()
    else:
        return _find_stylized() or _find_official()



# ── Z-Index Rendering-Reihenfolge (SSOT für alle Timelines) ──────────────────
# Höherer Wert = weiter vorne. timeline_to_composite.py prüft auf >= Z_SHOOTER.
Z_GK      = 2000.0   # GK immer hinter Shooter
Z_WALL    = 2500.0   # Mauerspieler zwischen GK und Shooter
Z_SHOOTER = 4000.0   # Schütze immer vorne
Z_BALL    = 2900.0   # Ball hinter Shooter aber vor anderen