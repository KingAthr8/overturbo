"""
Paket H1: Schlanke, isoliert testbare Helfer für Live-Daten-Ingest & Broadcast-UI.

Enthält:
1. Scoreboard-Uhr-Parser für alle gängigen Live-API-Formate ("53'", "53", "53:00",
   "53:24", "90+2'", "90+2", "45+1'", "90:00+2") ohne stillen Fallback auf 46:00.
2. Leichtgewichtige Spieler-Display-Overrides (`player_display_overrides`) für
   Scoreboard, Torkarte, Kommentar-Banner und Lineup-Badges (ohne Änderung an
   statischen `config/players/*.json`).
3. Corner-Side- & Rebound-Abschluss-Helfer für sauberes Corner+Rebound-Routing
   und realistische Nachschuss-Auswahl (kein blindes `tap_in` > 7 m oder hoch).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


# ==============================================================================
# 1. Scoreboard-Uhr- & Minuten-Parser
# ==============================================================================

_RE_STOPPAGE = re.compile(
    r"^\s*(\d{1,3})(?::(\d{1,2}))?\s*\+\s*(\d{1,2})(?::(\d{1,2}))?\s*['′]?\s*$"
)
_RE_MMSS = re.compile(r"^\s*(\d{1,3})\s*:\s*(\d{1,2})\s*['′]?\s*$")
_RE_MIN_ONLY = re.compile(r"^\s*(\d{1,3})\s*['′]?\s*$")


def parse_match_clock(time_str: Optional[str], default_minutes: int = 0) -> Dict[str, Any]:
    """
    Parst Live-Match-Zeitstempel in eine strukturierte Darstellung.

    Beispiele:
      - "53'" / "53" / "53:00"  -> mode="running", total_seconds=3180, minute_badge="53'"
      - "53:24"                 -> mode="running", total_seconds=3204, minute_badge="53'"
      - "90+2'" / "90+2"        -> mode="stoppage", base_minutes=90, stoppage_minutes=2, minute_badge="90+2'"
      - "45+1'" / "45+1"        -> mode="stoppage", base_minutes=45, stoppage_minutes=1, minute_badge="45+1'"
    """
    raw = str(time_str or "").strip()

    m_stop = _RE_STOPPAGE.match(raw)
    if m_stop:
        base_m = int(m_stop.group(1))
        add_m = int(m_stop.group(3))
        add_s = int(m_stop.group(4)) if m_stop.group(4) is not None else 0
        add_s = max(0, min(59, add_s))
        badge = f"{base_m}+{add_m}'"
        return {
            "mode": "stoppage",
            "base_minutes": base_m,
            "base_seconds": add_s,
            "stoppage_minutes": add_m,
            "total_seconds": (base_m + add_m) * 60 + add_s,
            "minute_badge": badge,
            "scoreboard_label": f"{base_m}+{add_m}",
        }

    m_mmss = _RE_MMSS.match(raw)
    if m_mmss:
        mins = int(m_mmss.group(1))
        secs = max(0, min(59, int(m_mmss.group(2))))
        return {
            "mode": "running",
            "base_minutes": mins,
            "base_seconds": secs,
            "stoppage_minutes": None,
            "total_seconds": mins * 60 + secs,
            "minute_badge": f"{mins}'",
            "scoreboard_label": f"{mins:02d}:{secs:02d}",
        }

    m_min = _RE_MIN_ONLY.match(raw)
    if m_min:
        mins = int(m_min.group(1))
        return {
            "mode": "running",
            "base_minutes": mins,
            "base_seconds": 0,
            "stoppage_minutes": None,
            "total_seconds": mins * 60,
            "minute_badge": f"{mins}'",
            "scoreboard_label": f"{mins:02d}:00",
        }

    # Echter Fallback nur bei leerem/unparsebarem Input (nie bei gültigen Minutenstrings!)
    fallback_m = max(0, int(default_minutes))
    return {
        "mode": "running",
        "base_minutes": fallback_m,
        "base_seconds": 0,
        "stoppage_minutes": None,
        "total_seconds": fallback_m * 60,
        "minute_badge": f"{fallback_m}'",
        "scoreboard_label": f"{fallback_m:02d}:00",
    }


def format_match_minute_badge(time_str: Optional[str], default_minutes: int = 45) -> str:
    """Gibt das kompakte Torkarten-Minutenlabel zurück (z. B. "53'", "90+2'", "45+1'")."""
    parsed = parse_match_clock(time_str, default_minutes=default_minutes)
    return str(parsed["minute_badge"])


def build_scoreboard_clock_drawtext(time_str: Optional[str], default_minutes: int = 0) -> Dict[str, Any]:
    """
    Erzeugt den FFmpeg-`drawtext`-Textausdruck für die Top-Scoreboard-Uhr:
      - Reguläre Spielzeit ("53'", "53", "53:00", "53:24") -> laufende Uhr `53:00`, `53:01`, ...
      - Nachspielzeit ("90+2'", "45+1'") -> kompaktes Broadcast-Label `90+2′` / `45+1′`
        (Unicode-Prime U+2032, optisch identisch zum Minuten-Apostroph und 100 % sicher
        in FFmpeg-Filtergraphen ohne Single-Quote-Konflikt, passt überlauffrei in die
        Scoreboard-Clock-Box).
    """
    parsed = parse_match_clock(time_str, default_minutes=default_minutes)
    if parsed["mode"] == "stoppage":
        # Typografischer Apostroph U+2019 ("90+2’"): pixel-identische Glyphe in Bahnschrift/Arial
        # (6x23px), aber 100 % konfliktfrei in FFmpeg drawtext=text='...' ohne Single-Quote-Bruch!
        text_expr = f"{parsed['base_minutes']}+{parsed['stoppage_minutes']}\u2019"
        return {
            "text": text_expr,
            "is_stoppage": True,
            "total_seconds": parsed["total_seconds"],
            "minute_badge": parsed["minute_badge"],
        }

    total_sec = int(parsed["total_seconds"])
    clock_expr = (
        f"%{{eif\\:floor(({total_sec}+t)/60)\\:d\\:2}}\\:"
        f"%{{eif\\:floor({total_sec}+t-60*floor(({total_sec}+t)/60))\\:d\\:2}}"
    )
    return {
        "text": clock_expr,
        "is_stoppage": False,
        "total_seconds": total_sec,
        "minute_badge": parsed["minute_badge"],
    }


# ==============================================================================
# 2. Spieler-Display-Overrides (Proxy-Spieler / Live-Trikotnummern)
# ==============================================================================

def normalize_display_overrides(
    raw: Optional[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Normalisiert `player_display_overrides` auf lowercase player_id-Keys."""
    if not raw or not isinstance(raw, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in raw.items():
        if not k or not isinstance(v, dict):
            continue
        pid = str(k).strip().lower()
        if pid.startswith("player_"):
            pid = pid[len("player_"):]
        entry: Dict[str, Any] = {}
        raw_name = v.get("name") or v.get("display_name") or v.get("full_name")
        if raw_name is not None and str(raw_name).strip():
            entry["name"] = str(raw_name).strip()
        if v.get("number") is not None and str(v.get("number")).strip() != "":
            try:
                entry["number"] = int(v["number"])
            except (ValueError, TypeError):
                pass
        if entry:
            out[pid] = entry
    return out


# Visual TV display overrides: strictly real orthographic spellings (umlauts, diacritics, compound names).
# NEVER read `config/engine/pronunciation.json` here — that file is strictly audio/TTS-only!
_PHONETIC_ONLY_TV_EXCLUDE = frozenset()
_TV_SURNAME_OVERRIDES = {
    "al_dakhil": "AL-DAKHIL",
    "bade": "BADÉ",
    "baertl": "BÄRTL",
    "buelter": "BÜLTER",
    "ebimbe": "EBIMBÉ",
    "finkgraefe": "FINKGRÄFE",
    "fuehrich": "FÜHRICH",
    "fullkrug": "FÜLLKRUG",
    "goetze": "GÖTZE",
    "groenbaek": "GRÖNBÄK",
    "grueger": "GRÜGER",
    "grull": "GRÜLL",
    "guenter": "GÜNTER",
    "guenther": "GÜNTHER",
    "hlozek": "HLOŽEK",
    "hoecker": "HÖCKER",
    "hoejlund": "HÖJLUND",
    "hoeler": "HÖLER",
    "huebers": "HÜBERS",
    "irie": "IRIÉ",
    "koebbing": "KÖBBING",
    "koehn": "KÖHN",
    "koemuer": "KÖMÜR",
    "koenigsdoerffer": "KÖNIGSDÖRFFER",
    "konate": "KONATÉ",
    "kone": "KONÉ",
    "kuebler": "KÜBLER",
    "kuehn": "KÜHN",
    "laessig": "LÄSSIG",
    "malek_el_mala": "MALEK EL MALA",
    "mane": "MANÉ",
    "mittelstaedt": "MITTELSTÄDT",
    "moerstedt": "MÖRSTEDT",
    "mueller": "MÜLLER",
    "nuebel": "NÜBEL",
    "olise": "OLISÉ",
    "proemel": "PRÖMEL",
    "roennow": "RÖNNOW",
    "said_el_mala": "SAID EL MALA",
    "schaefer": "SCHÄFER",
    "schwaebe": "SCHWÄBE",
    "stoeger": "STÖGER",
    "woeber": "WÖBER",
}

_PLAYER_DISPLAY_NAME_CACHE: Dict[str, Dict[str, str]] = {}


def _lookup_player_config_display_name(pid: str, root: Path) -> str:
    """Reads explicit `display_name` / `tv_name` from player JSON configs if present (never pronunciation.json)."""
    key = str(root.resolve())
    cache = _PLAYER_DISPLAY_NAME_CACHE.get(key)
    if cache is None:
        cache = {}
        leagues_dir = root / "leagues"
        if leagues_dir.is_dir():
            for pjson in leagues_dir.rglob("configs/players/*.json"):
                try:
                    data = json.loads(pjson.read_text(encoding="utf-8-sig"))
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                disp = str(data.get("tv_name") or data.get("display_name") or "").strip()
                if disp:
                    p_stem = str(data.get("player_id") or pjson.stem).strip().lower()
                    if p_stem:
                        cache[p_stem] = disp
        _PLAYER_DISPLAY_NAME_CACHE[key] = cache
    return cache.get(pid, "")


def resolve_tv_surname(player_id: str, base_dir: Optional[Path] = None) -> str:
    """
    Löst `player_id` einheitlich in den echten visuellen TV-Nachnamen in Großbuchstaben auf
    (inkl. echter Umlaute/Diakritika, strikt OHNE TTS-Aussprachehilfen aus `pronunciation.json`).
    """
    raw_pid = str(player_id or "").strip()
    pid = raw_pid.lower()
    if pid.startswith("player_"):
        pid = pid[len("player_"):]
    if not pid:
        return ""
    if pid in _TV_SURNAME_OVERRIDES:
        return _TV_SURNAME_OVERRIDES[pid]

    root = base_dir if base_dir is not None else Path(__file__).resolve().parent.parent.parent.parent
    cfg_disp = _lookup_player_config_display_name(pid, root)
    if cfg_disp:
        return cfg_disp.replace("ø", "ö").replace("Ø", "Ö").strip().upper()

    return pid.replace("_", " ").upper()


def resolve_player_display(
    player_id: str,
    club_id: str = "",
    base_dir: Optional[Path] = None,
    display_overrides: Optional[Dict[str, Any]] = None,
    fallback_name_fn: Optional[Callable[[str, str, Optional[Path]], str]] = None,
) -> Tuple[str, Optional[int]]:
    """
    Löst (DISPLAY_NAME_UPPER, jersey_number) für einen Spieler auf.
    Prüft `display_overrides` zuerst (z. B. Sportmonks-Live-Ingest); ohne Override wird
    einheitlich über `resolve_tv_surname` formatiert (Nachname in Großbuchstaben mit Umlauten).
    """
    raw_pid = str(player_id or "").strip()
    pid = raw_pid.lower()
    if pid.startswith("player_"):
        pid = pid[len("player_"):]

    norm_ov = normalize_display_overrides(display_overrides)
    ov = norm_ov.get(pid, {})

    # 1. Name
    if ov.get("name"):
        display_name = str(ov["name"]).upper().strip()
    else:
        display_name = resolve_tv_surname(raw_pid, base_dir)

    # 2. Nummer
    number: Optional[int] = ov.get("number")
    if number is None and base_dir is not None and pid:
        candidates = []
        if club_id:
            candidates.append(base_dir / "config" / "players" / club_id / f"{pid}.json")
        candidates.append(base_dir / "config" / "players" / f"{pid}.json")
        for p_cand in candidates:
            if p_cand.is_file():
                try:
                    p_dat = json.loads(p_cand.read_text(encoding="utf-8-sig"))
                    if p_dat.get("number") is not None:
                        number = int(p_dat["number"])
                        break
                except Exception:
                    pass

    return display_name, number


# ==============================================================================
# 3. Corner-Side & Rebound-Abschluss-Helfer
# ==============================================================================

def resolve_corner_side(
    explicit_corner_side: Optional[str],
    start_y: Optional[float],
    initial_start_y: Optional[float],
    logical_y: float,
    coord_system: str = "normalized_100",
    target_goal_side: str = "home",
) -> str:
    """
    Bestimmt die Eckenseite ('left' / 'right' aus Angreifer-Sicht):
      1. Explizites `corner_side` ("left" / "right") hat immer Vorrang.
      2. Sonst aus `start_y` / `initial_start_y` im jeweiligen Koordinatensystem
         (normalized_100: y < 50 -> left, y > 50 -> right; statsbomb_120_80: y < 40 -> left).
      3. Fallback aus `logical_y` (bei home-Tor: ly >= 0 -> left; bei away-Tor: ly <= 0 -> left).
    """
    exp = str(explicit_corner_side or "").strip().lower()
    if exp in ("left", "right"):
        return exp

    ref_y = start_y if start_y is not None else initial_start_y
    if ref_y is not None:
        if coord_system == "normalized_100" and abs(float(ref_y) - 50.0) >= 0.5:
            return "left" if float(ref_y) < 50.0 else "right"
        if coord_system == "statsbomb_120_80" and abs(float(ref_y) - 40.0) >= 0.5:
            return "left" if float(ref_y) < 40.0 else "right"

    if target_goal_side == "away":
        return "left" if logical_y <= 0.0 else "right"
    return "left" if logical_y >= 0.0 else "right"


def resolve_rebound_finish_spec(
    body_part: Optional[str],
    explicit_finish_type: Optional[str],
    target_slot: str,
    distance_m: float,
) -> Dict[str, str]:
    """
    Wählt die realistische Abschlussart für ein Rebound-/Nachschuss-Tor
    (sowohl für CornerPlaybook-Follow-up als auch für OpenPlayPlaybook CASE D):

    - Kopfball (`body_part == "head"` oder `explicit_finish_type == "header"`) -> header
    - KEIN blindes `tap_in`, wenn:
        * Schussdistanz > 7.0 m, ODER
        * `explicit_finish_type` gesetzt wurde (power / finesse / volley / chip), ODER
        * Ziel hoch unter die Latte / in den Winkel geht (`high` / `corner`).
    - Nur bei echtem Nah-Abstauber (<= 7.0 m, flaches Ziel, kein explizites `finish_type`) -> `tap_in`.
    """
    bp = str(body_part or "right_foot").strip().lower()
    exp_ft = str(explicit_finish_type or "").strip().lower()
    tgt = str(target_slot or "").strip().lower()
    foot = "left" if bp in ("left_foot", "left", "l") else "right"

    if bp == "head" or exp_ft in ("header", "flying_header"):
        return {
            "open_play_finish_type": "header",
            "corner_followup_action": "header",
            "action_id": "header",
            "foot": foot,
            "finish_label": "KOPFBALL",
        }

    # Explizit angeforderter Tap-In hat immer Vorrang (z.B. rebound_post_tapin)
    if exp_ft in ("tap_in", "tapin", "square_finish"):
        return {
            "open_play_finish_type": "tap_in",
            "corner_followup_action": "tap_in",
            "action_id": "pass_l" if foot == "left" else "pass_r",
            "foot": foot,
            "finish_label": "ABSTAUBER",
        }

    is_high_target = ("high" in tgt) or ("corner" in tgt) or ("top" in tgt)
    needs_real_shot = (
        float(distance_m) > 7.0
        or is_high_target
        or exp_ft in ("power", "powershot", "finesse", "volley", "chip", "lob")
    )

    if not needs_real_shot:
        return {
            "open_play_finish_type": "tap_in",
            "corner_followup_action": "tap_in",
            "action_id": "pass_l" if foot == "left" else "pass_r",
            "foot": foot,
            "finish_label": "ABSTAUBER",
        }

    if exp_ft in ("chip", "lob"):
        op_ft = "chip"
        c_act = "finesse"
        act_id = "chip_l" if foot == "left" else "chip_r"
        lbl = "LUPFER"
    elif exp_ft == "finesse":
        op_ft = "finesse"
        c_act = "finesse"
        act_id = "powershot_l" if foot == "left" else "powershot_r"
        lbl = "NACHSCHUSS"
    elif exp_ft == "volley":
        op_ft = "volley"
        c_act = "volley"
        act_id = "powershot_l" if foot == "left" else "powershot_r"
        lbl = "NACHSCHUSS"
    else:
        op_ft = "power"
        c_act = "power"
        act_id = "powershot_l" if foot == "left" else "powershot_r"
        lbl = "NACHSCHUSS"

    return {
        "open_play_finish_type": op_ft,
        "corner_followup_action": c_act,
        "action_id": act_id,
        "foot": foot,
        "finish_label": lbl,
    }
