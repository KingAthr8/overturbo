import json
import math
import re
from pathlib import Path
from typing import Any
from config.path_resolver import load_ui_font, resolve_ui_font
from pipeline.core.common import normalize_view_id, resolve_club_logo_path

_CLUB_SHORT_CODES: dict[str, str] = {
    "fc_augsburg": "FCA",
    "koeln": "KOE",
    "bayern_muenchen": "FCB",
    "bayer_leverkusen": "B04",
    "borussia_dortmund": "BVB",
    "borussia_moenchengladbach": "BMG",
    "eintracht_frankfurt": "SGE",
    "elversberg": "SVE",
    "hamburger_sv": "HSV",
    "mainz_05": "M05",
    "paderborn": "SCP",
    "rb_leipzig": "RBL",
    "sc_freiburg": "SCF",
    "schalke_04": "S04",
    "tsg_hoffenheim": "TSG",
    "union_berlin": "FCU",
    "vfb_stuttgart": "VFB",
    "werder_bremen": "SVW",
}


def resolve_club_short_code(club_id: str, project_root: Path | None = None) -> str:
    """Resolves canonical 3-letter club code (e.g. fc_augsburg -> FCA) from SSOT club config or alias map."""
    raw = str(club_id or "").strip()
    if not raw:
        return "CLB"
    root = project_root or Path(__file__).resolve().parents[3]
    try:
        from pipeline.core.event_ingest import normalize_club_id
        cid = normalize_club_id(raw, root) or raw.lower()
    except Exception:
        cid = raw.lower()

    candidates: list[Path] = []
    leagues_dir = root / "leagues"
    if leagues_dir.is_dir():
        candidates.extend(sorted(leagues_dir.glob(f"*/{cid}/configs/club.json")))
    candidates.append(root / "config" / "clubs" / f"{cid}.json")
    for cfg_path in candidates:
        if cfg_path.is_file():
            try:
                cdata = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
                for key in ("badge_code", "short_code", "short_name", "tla"):
                    val = str(cdata.get(key) or "").strip()
                    if 2 <= len(val) <= 4 and val.isalnum():
                        return val.upper()
            except Exception:
                pass

    if cid in _CLUB_SHORT_CODES:
        return _CLUB_SHORT_CODES[cid]

    stripped = re.sub(
        r"^(?:1_fsv_|1_fc_|fc_|sv_|sc_|vfb_|tsg_|rb_|fsv_|bayer_|borussia_|eintracht_)",
        "",
        cid,
    )
    alnum = re.sub(r"[^a-z0-9]", "", stripped or cid)
    return (alnum[:3] or "CLB").upper()


def _is_away_scorer(render_cfg: dict[str, Any], goal_event: dict[str, Any] | None = None) -> bool:
    """Determines whether the scoring team is the away team across match_context, render_cfg, and test_mode aliases."""
    ge = goal_event if isinstance(goal_event, dict) else {}
    if ge.get("is_away_scorer") is not None:
        return bool(ge.get("is_away_scorer"))

    mc = render_cfg.get("match_context") or {}
    scoring_raw = str(
        ge.get("scoring_team")
        or render_cfg.get("scoring_team")
        or render_cfg.get("attacking_team")
        or ""
    ).strip().lower()
    if not scoring_raw:
        return False
    if scoring_raw in ("away", "away_team", "awayteam"):
        return True
    if scoring_raw in ("home", "home_team", "hometeam"):
        return False

    def _norm(val: Any) -> str:
        return re.sub(r"[^a-z0-9]", "", str(val or "").lower())

    def _aliases(val: Any) -> set[str]:
        out: set[str] = set()
        n = _norm(val)
        if n:
            out.add(n)
        try:
            from pipeline.core.event_ingest import normalize_club_id
            cn = _norm(normalize_club_id(str(val or "")))
            if cn:
                out.add(cn)
        except Exception:
            pass
        return out

    st_aliases = _aliases(scoring_raw)
    away_aliases: set[str] = set()
    for a_val in (mc.get("away_team"), render_cfg.get("away_team")):
        if a_val:
            away_aliases |= _aliases(a_val)
    home_aliases: set[str] = set()
    for h_val in (mc.get("home_team"), render_cfg.get("home_team")):
        if h_val:
            home_aliases |= _aliases(h_val)

    def _matches(pool: set[str]) -> bool:
        for st_n in st_aliases:
            if any(st_n == p or (len(st_n) >= 4 and len(p) >= 4 and (p in st_n or st_n in p)) for p in pool):
                return True
        return False

    in_away = _matches(away_aliases)
    in_home = _matches(home_aliases)
    if in_away and not in_home:
        return True
    if in_home and not in_away:
        return False
    return in_away

def load_ui_config(config_name: str, base_dir: Path) -> dict:
    cfg_path = base_dir / "config" / "ui" / f"{config_name}.json"
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except Exception as e:
            print(f"[UI Resolver] Error loading {config_name}.json: {e}")
    return {}

def resolve_template(data: Any, context: dict) -> Any:
    if isinstance(data, dict):
        return {k: resolve_template(v, context) for k, v in data.items()}
    elif isinstance(data, list):
        return [resolve_template(item, context) for item in data]
    elif isinstance(data, str):
        try:
            return data.format(**context)
        except KeyError:
            return data
    return data

def get_contained_dims(img_path: Path, max_box: int = 70) -> tuple[int, int]:
    """
    Berechnet die proportionalen Abmessungen (w, h), sodass das Bild
    vollständig in eine Box (max_box x max_box) passt (CSS object-fit: contain).
    Verhindert, dass hochkantige Logos (wie Werder Bremen) vertikal ausbrechen.
    """
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            ow, oh = im.size
        scale = min(max_box / ow, max_box / oh)
        return max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
    except Exception:
        return max_box, max_box

def get_fitted_fontsize(text: str, font_path: str, max_w: int, base_fontsize: int, min_fontsize: int = 14) -> int:
    """
    Passt die Schriftgröße dynamisch nach unten an, falls der Text (z.B. lange Teamnamen)
    breiter als max_w Pixel wäre.
    """
    try:
        eff_font_path = resolve_ui_font(preferred=font_path) or font_path
        for sz in range(base_fontsize, min_fontsize - 1, -1):
            font = load_ui_font(sz, preferred=eff_font_path)
            bbox = font.getbbox(text)
            if (bbox[2] - bbox[0]) <= max_w:
                return sz
        return min_fontsize
    except Exception:
        return base_fontsize

KNOWN_PLAYER_NAMES: dict[str, str] = {
    "fullkrug": "NICLAS FÜLLKRUG",
    "weiser": "MITCHELL WEISER",
    "ducksch": "MARVIN DUCKSCH",
    "hein": "MARKUS HEIN",
    "schlager": "ALEXANDER SCHLAGER",
    "bredlow": "FABIAN BREDLOW",
    "nubel": "ALEXANDER NÜBEL",
    "guirassy": "SERHOU GUIRASSY",
    "undav": "DENIZ UNDAV",
    "fuhrich": "CHRIS FÜHRICH",
    "millot": "ENZO MILLOT",
    "stiller": "ANGELO STILLER",
    "karazor": "ATAKAN KARAZOR",
    "anton": "WALDEMAR ANTON",
    "zagadou": "DAN-AXEL ZAGADOU",
    "mittelstadt": "MAXIMILIAN MITTELSTÄDT",
    "vagnoman": "JOSHA VAGNOMAN",
    "stenzel": "PASCAL STENZEL",
    "njinmah": "JUSTIN NJINMAH",
    "stage": "JENS STAGE",
    "lynen": "SENNE LYNEN",
    "alvero": "SKELLY ALVERO",
    "deman": "OLIVIER DEMAN",
    "friedl": "MARCO FRIEDL",
    "stark": "NIKLAS STARK",
    "agu": "FELIX AGU",
    "grull": "MARCO GRÜLL",
    "topp": "KEKE TOPP",
    "bittencourt": "LEONARDO BITTENCOURT",
    "kroos": "TONI KROOS",
    "musiala": "JAMAL MUSIALA",
    "wirtz": "FLORIAN WIRTZ",
    "gundogan": "ILKAY GÜNDOGAN",
    "havertz": "KAI HAVERTZ",
    "sane": "LEROY SANÉ",
    "andrich": "ROBERT ANDRICH",
    "rudiger": "ANTONIO RÜDIGER",
    "tah": "JONATHAN TAH",
    "kimmich": "JOSHUA KIMMICH",
    "neuer": "MANUEL NEUER",
    "ter_stegen": "MARC-ANDRÉ TER STEGEN",
    "muller": "THOMAS MÜLLER",
    "ronaldo": "CRISTIANO RONALDO",
    "bernardo": "BERNARDO SILVA",
    "bruno_fernandes": "BRUNO FERNANDES",
    "leao": "RAFAEL LEÃO",
    "felix": "JOÃO FÉLIX",
    "palhinha": "JOÃO PALHINHA",
    "vitinha": "VITINHA",
    "cancelo": "JOÃO CANCELO",
    "dias": "RÚBEN DIAS",
    "pepe": "PEPE",
    "mendes": "NUNO MENDES",
    "costa": "DIOGO COSTA",
    "haaland": "ERLING HAALAND",
    "mbappe": "KYLIAN MBAPPÉ",
    "messi": "LIONEL MESSI",
    "kane": "HARRY KANE",
}

def resolve_player_full_name(
    player_id: str,
    club_id: str = "",
    base_dir: Path | None = None,
    display_overrides: dict[str, Any] | None = None,
) -> str:
    """
    Löst Spieler-IDs (z.B. 'fullkrug') in druckreife TV-Namen auf (z.B. 'NICLAS FÜLLKRUG').
    Prüft:
    0. Explizite `player_display_overrides` (Live-Feed / Proxy-Spieler)
    1. Statische SSOT-Tabelle bekannter Stars
    2. config/clubs/<club_id>.json (player_names / display_names)
    3. config/players/<club_id>/<player_id>.json (full_name / display_name)
    4. Fallback auf formatierten ID-String.
    """
    pid = str(player_id or "").lower().strip()
    if display_overrides:
        from pipeline.core.live_ingest_helpers import normalize_display_overrides
        _ov_key = pid[len("player_"):] if pid.startswith("player_") else pid
        _ov = normalize_display_overrides(display_overrides).get(_ov_key)
        if _ov and _ov.get("name"):
            return str(_ov["name"]).upper().strip()
    if pid in KNOWN_PLAYER_NAMES:
        return KNOWN_PLAYER_NAMES[pid]
    if base_dir and club_id:
        leagues_dir = base_dir / "leagues"
        club_candidates = []
        player_candidates = []
        if leagues_dir.is_dir():
            club_candidates.extend(sorted(leagues_dir.glob(f"*/{club_id}/configs/club.json")))
            player_candidates.extend(sorted(leagues_dir.glob(f"*/{club_id}/configs/players/{pid}.json")))
        club_candidates.append(base_dir / "config" / "clubs" / f"{club_id}.json")
        player_candidates.append(base_dir / "config" / "players" / club_id / f"{pid}.json")

        for club_file in club_candidates:
            if club_file.exists():
                try:
                    with open(club_file, "r", encoding="utf-8-sig") as f:
                        cdata = json.load(f)
                    names_map = cdata.get("player_names") or cdata.get("display_names") or {}
                    if pid in names_map:
                        return str(names_map[pid]).upper()
                except Exception:
                    pass
        for p_file in player_candidates:
            if p_file.exists():
                try:
                    with open(p_file, "r", encoding="utf-8-sig") as f:
                        pdata = json.load(f)
                    if pdata.get("full_name"):
                        return str(pdata["full_name"]).upper()
                    if pdata.get("display_name"):
                        return str(pdata["display_name"]).upper()
                except Exception:
                    pass
    from pipeline.core.live_ingest_helpers import resolve_tv_surname
    return resolve_tv_surname(pid, base_dir)


def resolve_player_number(
    player_id: str,
    club_id: str = "",
    base_dir: Path | None = None,
    display_overrides: dict[str, Any] | None = None,
) -> int | None:
    pid = str(player_id or "").lower().strip()
    if display_overrides:
        from pipeline.core.live_ingest_helpers import normalize_display_overrides
        _ov_key = pid[len("player_"):] if pid.startswith("player_") else pid
        _ov = normalize_display_overrides(display_overrides).get(_ov_key)
        if _ov and _ov.get("number") is not None:
            return int(_ov["number"])

    if base_dir and club_id:
        player_file = base_dir / "config" / "players" / club_id / f"{pid}.json"
        if player_file.exists():
            try:
                with open(player_file, "r", encoding="utf-8-sig") as f:
                    number = json.load(f).get("number")
                if number is not None:
                    return int(number)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
    return None


_RAW_PORTRAIT_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")


def resolve_player_portrait_path(player_id: str, club_id: str = "", assets_root: Path | None = None, base_dir: Path | None = None) -> Path | None:
    """
    Ermittelt den Pfad zum Spieler-Portraet fuer Jubelkarte / Lower-Third.
    Prioritaet:
    1. leagues/bundesliga/<club_id>/assets/raw/<player_id>.{jpg,jpeg,png,webp} (und andere leagues/*/<club_id>/assets/raw)
       # Interim: raw photo portrait until stylized closeup PNGs are rebuilt
    2. leagues/*/<club_id>/assets/heads/<player_id>.png & assets/heads/<club_id>/<player_id>.png
    3. leagues/*/*/assets/raw/<player_id>.{jpg,jpeg,png,webp} (club-uebergreifend, falls Club-Match fehlt)
    4. leagues/*/*/assets/heads/<player_id>.png & assets/heads/*/<player_id>.png
    5. assets/actions/<club_id>/preview/<player_id>.png & assets/characters/previews/...
    """
    if not assets_root:
        assets_root = Path("assets")
    pid = str(player_id or "").lower().strip()
    if not pid or pid in ("none", "player", "shooter", "player_shooter", "player_striker"):
        return None
    for pfx in ("player_", "actor_"):
        if pid.startswith(pfx):
            pid = pid[len(pfx):]

    variants = [pid]
    for pair in [
        ("stadt", "staedt"), ("staedt", "stadt"),
        ("fuhrich", "fuehrich"), ("fuehrich", "fuhrich"),
        ("fullkrug", "fuellkrug"), ("fuellkrug", "fullkrug"),
        ("ä", "ae"), ("ö", "oe"), ("ü", "ue"),
        ("ae", "ä"), ("oe", "ö"), ("ue", "ü")
    ]:
        v = pid.replace(pair[0], pair[1])
        if v not in variants:
            variants.append(v)

    project_root = Path(base_dir) if base_dir else (assets_root.parent if assets_root.name == "assets" else Path.cwd())
    leagues_dir = project_root / "leagues"
    clean_club = str(club_id or "").strip().lower()

    def _find_raw_in_dir(raw_dir: Path) -> Path | None:
        if not raw_dir.is_dir():
            return None
        for v in variants:
            for ext in _RAW_PORTRAIT_EXTS:
                cand = raw_dir / f"{v}{ext}"
                if cand.is_file():
                    return cand
        return None

    # Interim: raw photo portrait until stylized closeup PNGs are rebuilt
    if leagues_dir.exists() and clean_club:
        bl_raw = leagues_dir / "bundesliga" / clean_club / "assets" / "raw"
        found = _find_raw_in_dir(bl_raw)
        if found is not None:
            return found
        for league_dir in sorted(leagues_dir.iterdir()):
            if not league_dir.is_dir() or league_dir.name == "bundesliga":
                continue
            found = _find_raw_in_dir(league_dir / clean_club / "assets" / "raw")
            if found is not None:
                return found

    if leagues_dir.exists() and clean_club:
        for league_dir in sorted(leagues_dir.iterdir()):
            if not league_dir.is_dir():
                continue
            club_heads = league_dir / clean_club / "assets" / "heads"
            if club_heads.is_dir():
                for v in variants:
                    cand = club_heads / f"{v}.png"
                    if cand.exists():
                        return cand

    if clean_club:
        for v in variants:
            cand = assets_root / "heads" / clean_club / f"{v}.png"
            if cand.exists():
                return cand

    # Cross-club fallback: interim raw photo first, then stylized heads
    if leagues_dir.exists():
        # Interim: raw photo portrait until stylized closeup PNGs are rebuilt
        for league_dir in sorted(leagues_dir.iterdir()):
            if not league_dir.is_dir():
                continue
            for cdir in sorted(league_dir.iterdir()):
                if not cdir.is_dir():
                    continue
                found = _find_raw_in_dir(cdir / "assets" / "raw")
                if found is not None:
                    return found
        for league_dir in sorted(leagues_dir.iterdir()):
            if not league_dir.is_dir():
                continue
            for cdir in sorted(league_dir.iterdir()):
                club_heads = cdir / "assets" / "heads"
                if club_heads.is_dir():
                    for v in variants:
                        cand = club_heads / f"{v}.png"
                        if cand.exists():
                            return cand

    heads_dir = assets_root / "heads"
    if heads_dir.exists():
        for cdir in heads_dir.iterdir():
            if cdir.is_dir():
                for v in variants:
                    cand = cdir / f"{v}.png"
                    if cand.exists():
                        return cand

    if clean_club:
        for v in variants:
            cand = assets_root / "actions" / clean_club / "preview" / f"{v}.png"
            if cand.exists():
                return cand
            cand_prev = assets_root / "characters" / "previews" / clean_club / f"{v}.png"
            if cand_prev.exists():
                return cand_prev

    return None


def _prepare_goal_card_portrait(
    portrait_p: Path,
    size: int = 115,
    ring_rgba: tuple[int, int, int, int] = (255, 255, 255, 200),
) -> Any | None:
    """
    Erzeugt einen kopfbetonten, sauber kreisrund gecroppten Avatar fuer die Jubelkarte
    (verhindert abgeschnittene Koepfe und harte Rechteck-Ecken bei `raw/*.jpg`-Fotos).
    """
    from PIL import Image, ImageDraw

    try:
        src = Image.open(portrait_p).convert("RGBA")
    except Exception:
        return None

    w, h = src.size
    if w <= 0 or h <= 0:
        return None

    # Kopfbetonter quadratischer Crop: obere 15% nicht abschneiden
    side = min(w, h)
    x0 = max(0, (w - side) // 2)
    y0 = max(0, min(h - side, int(round((h - side) * 0.15))))
    cropped = src.crop((x0, y0, x0 + side, y0 + side))

    # 2x Supersampling fuer gestochen scharfen Kreisrand + dezenten Broadcast-Ring
    ss = max(2, size * 2)
    resized = cropped.resize((ss, ss), Image.Resampling.LANCZOS)

    # Falls Quellbild rechteckig/opak (z.B. raw/*.jpg), auf sauberem Kreis maskieren
    mask = Image.new("L", (ss, ss), 0)
    mdraw = ImageDraw.Draw(mask)
    pad = 4
    mdraw.ellipse((pad, pad, ss - pad - 1, ss - pad - 1), fill=255)

    out_ss = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    # Dunkler neutraler Grund im Kreis verhindert Transparenz-Blitz bei Cutout-PNGs
    bg_draw = ImageDraw.Draw(out_ss)
    bg_draw.ellipse((pad, pad, ss - pad - 1, ss - pad - 1), fill=(26, 32, 44, 255))
    # Kombiniere Quell-Alpha mit Kreis-Maske
    src_alpha = resized.getchannel("A")
    from PIL import ImageChops
    comb_alpha = ImageChops.multiply(src_alpha, mask)
    out_ss.paste(resized, (0, 0), mask=comb_alpha)

    # Dezenter heller Rahmenring fuer TV-Broadcast-Abhebung
    rdraw = ImageDraw.Draw(out_ss)
    rdraw.ellipse((pad, pad, ss - pad - 1, ss - pad - 1), outline=ring_rgba, width=4)

    return out_ss.resize((size, size), Image.Resampling.LANCZOS)


def _derive_finish_label(render_cfg: dict[str, Any]) -> str:
    goal_event = render_cfg.get("goal_event") or {}
    finish_type = str(
        render_cfg.get("finish_type")
        or goal_event.get("finish_type")
        or ""
    ).strip().lower()
    body_part = str(
        render_cfg.get("body_part")
        or goal_event.get("body_part")
        or ""
    ).strip().lower()

    if body_part == "head" and finish_type in ("", "header", "flying_header"):
        return "KOPFBALL"
    if body_part in ("right_foot", "left_foot", "foot") and finish_type == "header":
        return "TORSCHUSS"

    finish_labels = {
        "header": "KOPFBALL",
        "powershot": "POWERSHOT",
        "power": "POWERSHOT",
        "finesse": "SCHLENZER",
        "curveshoot": "SCHLENZER",
        "volley": "VOLLEY",
        "tap_in": "ABSTAUBER",
        "tapin": "ABSTAUBER",
        "chip": "LUPFER",
        "lob": "LUPFER",
    }
    return finish_labels.get(finish_type, "")


def calculate_goal_distance_and_finish_label(render_cfg: dict[str, Any], base_dir: Path | None = None) -> tuple[float, str]:
    """
    Ermittelt die exakte Tordistanz in Metern (distance_m) und das Abschluss-Label (finish_label).
    KEIN km/h-Schusstempo!
    """
    goal_event = render_cfg.get("goal_event") or {}
    dist = goal_event.get("distance_m")
    finish = goal_event.get("finish_label")
    explicit_finish = _derive_finish_label(render_cfg)

    if dist is not None:
        try:
            d_val = float(dist)
            if d_val > 0.0:
                _ge_finish_upper = str(finish or "").strip().upper()
                is_reb = bool(goal_event.get("is_rebound"))
                # Bei Rebound-Toren (oder explizitem Spezial-Finish im goal_event) darf ein altes
                # Top-Level body_part="head" vom 1. Abschluss das echte Tor-Finish nicht überschreiben.
                if _ge_finish_upper and (
                    is_reb
                    or _ge_finish_upper in ("DIREKTABNAHME", "VOLLEY", "SEITFALLZIEHER", "LUPFER", "FREISTOSS", "ABGEFÄLSCHT")
                ):
                    f_val = _ge_finish_upper
                else:
                    f_val = explicit_finish or _ge_finish_upper
                # Paket I2.5: Kein veraltetes "ABSTAUBER"-Label nach manueller Distanz-Änderung > 7.5m ohne Rebound
                if f_val == "ABSTAUBER" and d_val > 7.5 and not is_reb:
                    f_val = "DISTANZSCHUSS" if d_val >= 22.0 else "TOR"
                is_def = bool(
                    goal_event.get("is_deflected")
                    or goal_event.get("t_deflect") is not None
                    or str(goal_event.get("shot_modifier") or "").lower() == "deflected"
                )
                if is_def and "ABGEFÄLSCHT" not in f_val:
                    f_val = f"{f_val} · ABGEFÄLSCHT" if (f_val and f_val not in ("TOR", "TORSCHUSS")) else "ABGEFÄLSCHT"
                return round(d_val, 1), f_val
        except (ValueError, TypeError):
            pass

    pb_type = str(render_cfg.get("playbook_type") or "").lower()
    if "penalty" in pb_type:
        return 11.0, explicit_finish or "ELFMETER"
    elif "freekick" in pb_type:
        is_cross = bool(render_cfg.get("is_cross") or render_cfg.get("freekick_action") == "cross")
        if is_cross:
            lbl = explicit_finish or ("KOPFBALL" if render_cfg.get("cross_finish") == "header" else "DIREKTABNAHME")
            return 9.8, lbl
        return 24.5, explicit_finish or "FREISTOSS"
    elif "corner" in pb_type:
        lbl = explicit_finish or ("KOPFBALL" if render_cfg.get("finish_type") == "header" else "DIREKTABNAHME")
        return 8.5, lbl
    elif "finesse" in pb_type:
        return 18.5, "SCHLENZER"

    return 19.0, explicit_finish or "TORSCHUSS"


def _resolve_club_scorebug_rgba(cname: str, base_dir: Path) -> tuple[int, int, int, int]:
    """Liefert (R, G, B, A) für einen Club-Flügel im Scorebug."""
    cfile = base_dir / "config" / "clubs" / f"{cname}.json"
    if cfile.exists():
        try:
            with open(cfile, "r", encoding="utf-8") as f:
                d = json.load(f)
            h = d.get("kits", {}).get("home", {}).get("shirt", "#202834")
            if h.startswith("#") and len(h) == 7:
                r, g, b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                # Scorebug-Kontrast: Bei hellen/weißen Trikots (z.B. VfB Stuttgart #FFFFFF)
                # die kräftige Vereins-Primärfarbe für den Flügel erzwingen.
                if lum > 220.0:
                    prim = (
                        d.get("stadium_colors", {}).get("primary")
                        or d.get("kits", {}).get("home", {}).get("shirt_secondary")
                        or "#E30613"
                    )
                    if prim.startswith("#") and len(prim) == 7:
                        r, g, b = int(prim[1:3], 16), int(prim[3:5], 16), int(prim[5:7], 16)
                return (r, g, b, 230)
        except Exception:
            pass
    return (40, 50, 65, 230)


def _contrast_text_hex(rgba: tuple[int, int, int, int], light_hex: str = "white", dark_hex: str = "#1A1A1A") -> str:
    """Wählt bei hellen Hintergründen (Luminanz > 155) automatisch dunkle Schrift."""
    r, g, b = rgba[0], rgba[1], rgba[2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return dark_hex if lum > 155.0 else light_hex


def _sample_scorebug_bg_contrast(
    sb_frame_path: Path | None,
    x_px: int,
    y_px: int,
    fallback_rgba: tuple[int, int, int, int],
    *,
    light_hex: str = "white",
    dark_hex: str = "#1A1A1A",
) -> str:
    """Samples actual rendered scorebug pixel luminance around (x_px, y_px) to guarantee high text contrast."""
    if sb_frame_path is not None and sb_frame_path.exists():
        try:
            from PIL import Image
            with Image.open(sb_frame_path) as im:
                rgb_im = im.convert("RGBA")
                w, h = rgb_im.size
                cx = max(0, min(w - 1, int(x_px)))
                cy = max(0, min(h - 1, int(y_px)))
                r_sum = g_sum = b_sum = 0.0
                cnt = 0
                for dy in (-2, 0, 2):
                    for dx in (-2, 0, 2):
                        px = max(0, min(w - 1, cx + dx))
                        py = max(0, min(h - 1, cy + dy))
                        r, g, b, a = rgb_im.getpixel((px, py))
                        if a > 20:
                            r_sum += r
                            g_sum += g
                            b_sum += b
                            cnt += 1
                if cnt > 0:
                    lum = 0.299 * (r_sum / cnt) + 0.587 * (g_sum / cnt) + 0.114 * (b_sum / cnt)
                    return dark_hex if lum > 155.0 else light_hex
        except Exception:
            pass
    return _contrast_text_hex(fallback_rgba, light_hex=light_hex, dark_hex=dark_hex)


def _resolve_match_scorebug_colors(
    home_team: str, away_team: str, base_dir: Path
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Liefert (col_h, col_a) inkl. Farbkollisions-Guard bei identischen Primärfarben."""
    import math as _math

    clean_h = str(home_team).lower().strip()
    clean_a = str(away_team).lower().strip()
    col_h = _resolve_club_scorebug_rgba(clean_h, base_dir)
    col_a = _resolve_club_scorebug_rgba(clean_a, base_dir)

    dist = _math.sqrt((col_h[0] - col_a[0]) ** 2 + (col_h[1] - col_a[1]) ** 2 + (col_h[2] - col_a[2]) ** 2)
    if dist < 75.0:
        cfile = base_dir / "config" / "clubs" / f"{clean_a}.json"
        alt_picked = None
        if cfile.exists():
            try:
                with open(cfile, "r", encoding="utf-8") as f:
                    d = json.load(f)
                cands = [
                    d.get("kits", {}).get("away", {}).get("shirt"),
                    d.get("kits", {}).get("home", {}).get("shirt_secondary"),
                    d.get("stadium_colors", {}).get("secondary"),
                    d.get("kits", {}).get("home", {}).get("shorts"),
                ]
                for hx in cands:
                    if isinstance(hx, str) and hx.startswith("#") and len(hx) == 7:
                        r, g, b = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
                        d_alt = _math.sqrt((col_h[0] - r) ** 2 + (col_h[1] - g) ** 2 + (col_h[2] - b) ** 2)
                        if d_alt >= 90.0:
                            alt_picked = (r, g, b, 230)
                            break
            except Exception:
                pass
        if alt_picked is None:
            lum_h = 0.299 * col_h[0] + 0.587 * col_h[1] + 0.114 * col_h[2]
            alt_picked = (244, 244, 244, 230) if lum_h <= 140.0 else (34, 37, 42, 230)
        col_a = alt_picked
    return col_h, col_a


def _draw_scorebug_crest_plaque(
    im: Any,
    logo_img: Any,
    cx: int,
    cy: int,
    plaque_size: int = 54,
    logo_box: int = 40,
    radius: int = 12,
) -> None:
    """Zeichnet eine helle, dezent gerahmte Kontrast-Plakette hinter ein Scoreboard-Vereinswappen."""
    from PIL import Image, ImageDraw

    half = plaque_size // 2
    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + plaque_size - 1, y0 + plaque_size - 1

    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    # Dezenter Schatten + helle Kontrast-Plakette mit feinem 1px-Rahmen
    od.rounded_rectangle([x0, y0 + 1, x1, y1 + 1], radius=radius, fill=(8, 12, 20, 90))
    od.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=radius,
        fill=(248, 250, 252, 240),
        outline=(15, 23, 42, 185),
        width=1,
    )
    im.alpha_composite(overlay)

    if logo_img is not None:
        lw, lh_px = logo_img.size
        scale = min(logo_box / max(1, lw), logo_box / max(1, lh_px))
        nw = max(1, int(round(lw * scale)))
        nh = max(1, int(round(lh_px * scale)))
        resized = logo_img.resize((nw, nh), Image.Resampling.LANCZOS)
        im.alpha_composite(resized, (cx - nw // 2, cy - nh // 2))


def get_or_create_goal_flash_banner(
    scoring_team: str,
    assets_root: Path,
    base_dir: Path,
    badge_mode: str = "stylized",
) -> Path:
    """
    Erzeugt und cacht ein dunkles TV-LED-Tor-Banner (`#14181F` + Teamfarbe-Akzent + weißes `TOR! • <CLUB>`)
    als hochkontrastigen Fallback, falls `scorebug/goal_flash/%04d.webp` nicht vorhanden ist.
    """
    from PIL import Image, ImageDraw

    clean_team = str(scoring_team or "team").lower().strip()
    out_dir = assets_root / "ui" / "broadcast_pack" / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"goal_flash_led_v2_{clean_team}_{badge_mode}.png"
    if out_p.is_file() and out_p.stat().st_size > 0:
        return out_p

    accent_rgb = (227, 6, 19)
    club_disp = _resolve_canonical_club_display_upper(clean_team, base_dir)
    c_json = base_dir / "config" / "clubs" / f"{clean_team}.json"
    if c_json.is_file():
        try:
            c_dat = json.loads(c_json.read_text(encoding="utf-8-sig"))
            hex_c = c_dat.get("stadium_colors", {}).get("primary") or c_dat.get("kits", {}).get("home", {}).get("shirt")
            if hex_c and str(hex_c).startswith("#") and len(str(hex_c)) == 7:
                accent_rgb = tuple(int(str(hex_c)[k:k+2], 16) for k in (1, 3, 5))
        except Exception:
            pass

    scale = 2
    w_tgt, h_tgt = 840, 88
    w, h = w_tgt * scale, h_tgt * scale
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    radius = int(12 * scale)
    # Dunkler Anthrazit-Grund (#14181F, 92% Deckkraft) -> 100% Lesbarkeit auch bei BVB-Gelb
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=(20, 24, 31, 235), outline=(255, 255, 255, 45), width=2)
    bar_h = int(5 * scale)
    ar, ag, ab = accent_rgb
    d.rectangle([radius, 0, w - radius, bar_h], fill=(ar, ag, ab, 255))
    d.rectangle([radius, h - bar_h, w - radius, h], fill=(ar, ag, ab, 255))

    logo_p = resolve_club_logo_path(assets_root, clean_team, badge_mode=badge_mode)
    if logo_p and logo_p.is_file():
        try:
            logo_im = Image.open(logo_p).convert("RGBA")
            _draw_scorebug_crest_plaque(im, logo_im, cx=int(56 * scale), cy=h // 2, plaque_size=int(50 * scale), logo_box=int(36 * scale), radius=int(10 * scale))
        except Exception:
            pass

    font_tor = load_ui_font(int(34 * scale), project_root=base_dir)
    d.text((w // 2 + int(18 * scale), h // 2), f"TOR!  •  {club_disp}", fill=(248, 250, 252, 255), font=font_tor, anchor="mm")

    im.resize((w_tgt, h_tgt), Image.Resampling.LANCZOS).save(out_p, "PNG", compress_level=1)
    return out_p


def get_or_create_creator_scorebug_loop(home_team: str, away_team: str, assets_root: Path, base_dir: Path, badge_mode: str = "stylized") -> Path:
    """
    Erzeugt und cacht die 90-Frame Looping-Sequenz des Bundesliga Creator Scorebugs.
    Tönt die Vereinsflügel links/rechts in den Club-Farben und platziert Logos auf Kontrast-Plaketten + Team-Kürzel.
    """
    from PIL import Image, ImageDraw
    clean_h = str(home_team).lower().strip()
    clean_a = str(away_team).lower().strip()
    code_h = resolve_club_short_code(clean_h, project_root=base_dir)
    code_a = resolve_club_short_code(clean_a, project_root=base_dir)
    cache_dir = assets_root / "ui" / "broadcast_pack" / "cache" / f"sb_v3_{clean_h}_{code_h}_{clean_a}_{code_a}_{badge_mode}"
    target_pattern = cache_dir / "%04d.png"
    if (cache_dir / "0090.png").exists():
        return target_pattern
    cache_dir.mkdir(parents=True, exist_ok=True)
    ui_pack = assets_root / "ui" / "broadcast_pack"

    col_h, col_a = _resolve_match_scorebug_colors(clean_h, clean_a, base_dir)

    ml_p = ui_pack / "scorebug" / "wing_mask_left.png"
    mr_p = ui_pack / "scorebug" / "wing_mask_right.png"
    if ml_p.exists():
        ml = Image.open(ml_p).convert("L")
    else:
        ml = Image.new("L", (840, 100), 0)
        ml.paste(255, (0, 0, 420, 100))
    if mr_p.exists():
        mr = Image.open(mr_p).convert("L")
    else:
        mr = Image.new("L", (840, 100), 0)
        mr.paste(255, (420, 0, 840, 100))

    tint_l = Image.new("RGBA", ml.size, col_h)
    tint_r = Image.new("RGBA", mr.size, col_a)

    logo_h_p = resolve_club_logo_path(assets_root, clean_h, badge_mode=badge_mode)
    logo_a_p = resolve_club_logo_path(assets_root, clean_a, badge_mode=badge_mode)
    lh = Image.open(logo_h_p).convert("RGBA") if (logo_h_p and logo_h_p.exists()) else None
    la = Image.open(logo_a_p).convert("RGBA") if (logo_a_p and logo_a_p.exists()) else None

    f_team = load_ui_font(28, project_root=assets_root.parent)

    for i in range(1, 91):
        bf = ui_pack / "scorebug" / "base_loop" / f"{i:04d}.webp"
        im = Image.open(bf).convert("RGBA") if bf.exists() else Image.new("RGBA", (840, 100), (20, 24, 31, 240))
        im.paste(tint_l, (0, 0), mask=ml)
        im.paste(tint_r, (0, 0), mask=mr)
        if lh is not None:
            _draw_scorebug_crest_plaque(im, lh, cx=178, cy=50, plaque_size=54, logo_box=40, radius=12)
        if la is not None:
            _draw_scorebug_crest_plaque(im, la, cx=658, cy=50, plaque_size=54, logo_box=40, radius=12)
        d = ImageDraw.Draw(im)
        def _text_color_for_tint(col):
            r, g, b, _ = col
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            return (20, 24, 31) if lum > 175.0 else (255, 255, 255)

        txt_col_h = _text_color_for_tint(col_h)
        txt_col_a = _text_color_for_tint(col_a)

        d.text((255, 48), code_h, fill=txt_col_h, font=f_team, anchor="mm")
        d.text((585, 48), code_a, fill=txt_col_a, font=f_team, anchor="mm")
        im.save(cache_dir / f"{i:04d}.png", "PNG", compress_level=1)

    return target_pattern


def get_or_create_creator_lower_third_seq(
    scorer_full_name: str,
    scoring_team: str,
    club_accent_color: str,
    player_id: str,
    player_number: int | None,
    score_display: str,
    time_str: str,
    distance_m: float,
    finish_label: str,
    creator_brand_tag: str,
    show_goal_distance: bool,
    assets_root: Path,
    base_dir: Path,
    badge_mode: str = "stylized",
    headline_prefix: str = "TOR!",
    assist_name: str = "",
    portrait_team: str | None = None,
) -> Path:
    """
    Erzeugt und cacht die 105-Frame animierte Bauchbinden-Sequenz (3.5s @ 30fps).
    Phase 1: Build-In (Frames 1..12), Phase 2: Active Hold & Specular Sweep (13..93), Phase 3: Build-Out (94..105).
    """
    import hashlib
    from PIL import Image, ImageDraw, ImageFont
    s_score = score_display.replace(" ", "")
    s_tag = (creator_brand_tag or "")
    s_name = re.sub(r"[^a-zA-Z0-9_-]", "", str(scorer_full_name or ""))[:28]
    s_head = re.sub(r"[^a-zA-Z0-9_-]", "", str(headline_prefix or "TOR"))[:16]
    s_ast = re.sub(r"[^a-zA-Z0-9_-]", "", str(assist_name or ""))[:18]
    _t_clean = str(time_str or "").split(":")[0].strip()
    s_time = re.sub(r"[^0-9a-zA-Z+]", "", _t_clean)[:8]
    extra_slug = f"_{s_head}" if headline_prefix != "TOR!" else ""
    if s_ast:
        extra_slug += f"_ast_{s_ast}"
    if s_time:
        extra_slug += f"_t{s_time}"

    portrait_p = resolve_player_portrait_path(player_id, portrait_team or scoring_team, assets_root, base_dir)
    if portrait_p is not None and portrait_p.is_file():
        try:
            _p_sig = f"{portrait_p.as_posix()}:{int(portrait_p.stat().st_mtime_ns)}"
        except OSError:
            _p_sig = portrait_p.as_posix()
        portrait_key = "p_" + hashlib.sha1(_p_sig.encode("utf-8")).hexdigest()[:8]
    else:
        portrait_key = "p_none"

    slug = f"lt_v4_{scoring_team}_{player_id}_{player_number}_{s_name}_{int(distance_m*10)}_{finish_label}_{s_score}_{s_tag}_{badge_mode}{extra_slug}_{portrait_key}"
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", slug)
    cache_dir = assets_root / "ui" / "broadcast_pack" / "cache" / safe_slug
    target_pattern = cache_dir / "%04d.png"
    if (cache_dir / "0105.png").exists():
        return target_pattern
    cache_dir.mkdir(parents=True, exist_ok=True)
    ui_pack = assets_root / "ui" / "broadcast_pack"

    hex_c = club_accent_color if (club_accent_color and club_accent_color.startswith("#") and len(club_accent_color) == 7) else "#E32219"
    tint_rgb = (int(hex_c[1:3], 16), int(hex_c[3:5], 16), int(hex_c[5:7], 16), 230)

    head_img = _prepare_goal_card_portrait(portrait_p, size=115) if portrait_p else None

    crest_p = resolve_club_logo_path(assets_root, scoring_team, badge_mode=badge_mode)
    crest_mini = Image.open(crest_p).convert("RGBA").resize((36, 36), Image.Resampling.LANCZOS) if (crest_p and crest_p.exists()) else None
    crest_big = Image.open(crest_p).convert("RGBA").resize((100, 100), Image.Resampling.LANCZOS) if (crest_p and crest_p.exists() and not head_img) else None

    f_gold = load_ui_font(22, project_root=base_dir)
    f_name = load_ui_font(36, project_root=base_dir)
    f_number = load_ui_font(28, project_root=base_dir)
    f_score = load_ui_font(40, project_root=base_dir)
    f_dist = load_ui_font(20, project_root=base_dir)
    f_creator = load_ui_font(19, project_root=base_dir)
    f_assist = load_ui_font(18, project_root=base_dir)

    time_clean = time_str.split(":")[0].strip()
    if not time_clean.endswith("'"):
        time_clean = f"{time_clean}'"
    line1_txt = f"{headline_prefix}   •   {time_clean}"
    if show_goal_distance and distance_m > 0:
        dist_txt = f"{distance_m:.1f}M  •  {finish_label.upper()}" if finish_label else f"{distance_m:.1f} METER"
    elif finish_label and headline_prefix != "TOR!":
        dist_txt = finish_label.upper()
    else:
        dist_txt = ""
    tag_txt = str(creator_brand_tag or "").strip()
    assist_txt = f"ASSIST: {str(assist_name).strip().upper()}" if str(assist_name or "").strip() else ""

    W, H = 920, 200
    for frame_idx in range(1, 106):
        bf = ui_pack / "lower_third" / "base_seq" / f"{frame_idx:04d}.webp"
        af = ui_pack / "lower_third" / "accent_mask" / f"{frame_idx:04d}.webp"
        im = Image.open(bf).convert("RGBA") if bf.exists() else Image.new("RGBA", (W, H), (20, 24, 31, 240))
        am = Image.open(af).convert("L") if af.exists() else Image.new("L", (W, H), 0)

        tint_layer = Image.new("RGBA", (W, H), tint_rgb)
        im.paste(tint_layer, (0, 0), mask=am)

        out_alpha = 1.0
        portrait_alpha = 1.0
        if frame_idx <= 12:
            p = frame_idx / 12.0
            ext_factor = 1.0 - math.pow(1.0 - p, 3)
            # Normale Helligkeit und direkt sichtbarer Avatar ab Frame 1 (kein schwarzes Loch beim Einblenden)
            shield_scale = min(1.0, 0.38 + 0.62 * (1.0 - math.pow(1.0 - p, 2)))
            portrait_alpha = min(1.0, 0.55 + 0.45 * min(1.0, frame_idx / 4.0))
        elif frame_idx <= 93:
            ext_factor = 1.0
            shield_scale = 1.0
        else:
            # Synchrones Ausblenden: Box, Akzent, Wappen & Text faden gemeinsam ueber
            # den gesamten Alpha-Kanal aus -> kein leerer Hintergrundbalken in den letzten 0.3s!
            ext_factor = 1.0
            shield_scale = 1.0
            p_out = max(0.0, (105 - frame_idx) / 12.0)
            out_alpha = p_out * p_out

        sc_w = max(24, int(round(115 * shield_scale)))
        if head_img:
            h_scaled = head_img.resize((sc_w, sc_w), Image.Resampling.LANCZOS) if sc_w < 115 else head_img.copy()
            if portrait_alpha < 0.999:
                h_a = h_scaled.getchannel("A").point(lambda a: int(a * portrait_alpha))
                h_scaled.putalpha(h_a)
            hx = 100 - (sc_w // 2)
            hy = 116 - (sc_w // 2) - 4
            im.paste(h_scaled, (hx, hy), mask=h_scaled)
            if crest_mini and shield_scale > 0.6:
                im.paste(crest_mini, (130, 132), mask=crest_mini)
        elif crest_big:
            c_sz = max(24, int(round(100 * shield_scale)))
            c_scaled = crest_big.resize((c_sz, c_sz), Image.Resampling.LANCZOS) if c_sz < 100 else crest_big.copy()
            if portrait_alpha < 0.999:
                c_a = c_scaled.getchannel("A").point(lambda a: int(a * portrait_alpha))
                c_scaled.putalpha(c_a)
            im.paste(c_scaled, (100 - c_scaled.width // 2, 116 - c_scaled.height // 2), mask=c_scaled)

        if ext_factor > 0.25:
            d = ImageDraw.Draw(im)
            alpha_text = min(255, int((ext_factor - 0.25) / 0.75 * 255))
            if dist_txt:
                d.text((170, 34), dist_txt, fill=(0, 229, 255, alpha_text), font=f_dist)
            if tag_txt:
                d.text((860, 35), tag_txt, fill=(210, 220, 235, alpha_text), font=f_creator, anchor="ra")

            d.text((170, 78), line1_txt, fill=(250, 204, 21, alpha_text), font=f_gold)
            if player_number:
                d.text((170, 108), f"#{player_number}", fill=(0, 229, 255, alpha_text), font=f_number)
                d.text((225, 108), scorer_full_name, fill=(255, 255, 255, alpha_text), font=f_name)
            else:
                d.text((170, 108), scorer_full_name, fill=(255, 255, 255, alpha_text), font=f_name)
            if assist_txt:
                d.text((170, 154), assist_txt, fill=(203, 213, 225, alpha_text), font=f_assist)
            d.text((790, 96), score_display, fill=(255, 255, 255, alpha_text), font=f_score)

        if out_alpha < 0.999:
            alpha_ch = im.getchannel("A").point(lambda a: int(a * out_alpha))
            im.putalpha(alpha_ch)

        im.save(cache_dir / f"{frame_idx:04d}.png", "PNG", compress_level=1)

    return target_pattern


def _resolve_ui_output_dims(
    render_cfg: dict[str, Any],
    paths_cfg: dict[str, Any],
    bg_ctx: dict[str, Any],
) -> tuple[int, int, bool]:
    """Resolves output (out_w, out_h, is_portrait) respecting render_profiles SSOT (9:16 -> 1080x1920)."""
    if render_cfg.get("output_width") and render_cfg.get("output_height"):
        ew = int(render_cfg["output_width"])
        eh = int(render_cfg["output_height"])
        return ew, eh, (eh > ew)
    canvas = (bg_ctx or {}).get("canvas") or {}
    cw = int(canvas.get("w", 2560))
    ch = int(canvas.get("h", 1440))
    aspect = str(render_cfg.get("aspect_ratio") or "").strip()
    is_portrait = (aspect == "9:16" or ch > cw)
    profiles = (paths_cfg or {}).get("render_profiles") or {}
    if is_portrait:
        prof = profiles.get("9:16") if isinstance(profiles, dict) else None
        if isinstance(prof, dict) and prof.get("w") and prof.get("h"):
            return int(prof["w"]), int(prof["h"]), True
        # Preserve explicit portrait canvas (e.g. unit test passing 1440x2560 or 1080x1920)
        if ch > cw:
            return cw, ch, True
        return 1080, 1920, True
    prof = profiles.get("16:9") if isinstance(profiles, dict) else None
    if isinstance(prof, dict) and prof.get("w") and prof.get("h"):
        return int(prof["w"]), int(prof["h"]), False
    return cw, ch, False


def build_creator_broadcast_elements(
    render_cfg: dict[str, Any],
    paths_cfg: dict[str, Any],
    assets_root: Path,
    bg_ctx: dict[str, Any]
) -> list[dict[str, Any]]:
    """
    Erzeugt die vollstaendigen UI-Elemente fuer das 3D Broadcast UI-Pack ("Bundesliga Creator Edition"):
    - Scorebug Looping-Sequenz
    - Live-Score-Flip & Uhr
    - Goal-Flash Impuls bei t = t_goal
    - 3-Stufen-Bauchbinde mit Tordistanz, Spieler-Avatar, Creator-Badge & animierten Kanten
    Optimiert fuer 9:16 Safe-Zones (TikTok/Reels) und 16:9 Broadcast.
    """
    ui_elements: list[dict[str, Any]] = []
    mc = render_cfg.get("match_context") or {}
    base_dir = assets_root.parent
    font_path = resolve_ui_font(preferred=paths_cfg.get("ui_font"), project_root=base_dir) or paths_cfg.get("ui_font") or ""
    ui_pack = assets_root / "ui" / "broadcast_pack"

    out_w, out_h, is_portrait = _resolve_ui_output_dims(render_cfg, paths_cfg, bg_ctx)

    overlay_cfg = render_cfg.get("overlay") or {}
    badge_mode = overlay_cfg.get("badge_mode") or render_cfg.get("badge_mode", "stylized")
    hide_scorebug = bool(
        render_cfg.get("hide_scorebug", False)
        or overlay_cfg.get("hide_scorebug", False)
        or (render_cfg.get("is_replay", False) and render_cfg.get("suppress_scorebug_in_replay", False))
    )
    show_clock = False if hide_scorebug else overlay_cfg.get("show_clock", True)
    show_score = False if hide_scorebug else overlay_cfg.get("show_score", True)
    show_dist = overlay_cfg.get("show_goal_distance", True) if "show_goal_distance" in overlay_cfg else render_cfg.get("show_goal_distance", True)
    creator_tag = overlay_cfg.get("creator_brand_tag") or render_cfg.get("creator_brand_tag") or "@BUNDESLIGA_CREATOR"

    home_team = str(mc.get("home_team") or render_cfg.get("home_team") or "werder_bremen").strip()
    away_team = str(mc.get("away_team") or render_cfg.get("away_team") or "vfb_stuttgart").strip()

    if is_portrait:
        scale_w = out_w / 1080.0
        scale_h = out_h / 1920.0
        sb_w = int(780 * scale_w)
        sb_h = int(93 * scale_h)
        sb_x = int((out_w - sb_w) / 2)
        sb_y = int(165 * scale_h)
        s = sb_w / 840.0

        lt_w = int(860 * scale_w)
        lt_h = int(200 * (860.0 / 920.0) * scale_h)
        lt_x = int(55 * scale_w)
        lt_y = int(1460 * scale_h)
    else:
        s = out_w / 1920.0
        sb_w = int(840 * s)
        sb_h = int(100 * s)
        sb_x = int(80 * s)
        sb_y = int(60 * s)

        lt_w = int(920 * s)
        lt_h = int(200 * s)
        lt_x = int(80 * s)
        lt_y = out_h - lt_h - int(90 * s)

    # 1. Base Scorebug Looping Sequence (nur wenn nicht explizit im Replay ausgeblendet)
    col_h_rgba, col_a_rgba = _resolve_match_scorebug_colors(str(home_team), str(away_team), base_dir)
    sb_first_frame: Path | None = None

    if not hide_scorebug:
        sb_pattern = get_or_create_creator_scorebug_loop(home_team, away_team, assets_root, base_dir, badge_mode=badge_mode)
        sb_first_frame = sb_pattern.parent / "0001.png"
        ui_elements.append({
            "type": "overlay",
            "sub_type": "creator_scorebug_base",
            "src": sb_pattern.as_posix(),
            "x": str(sb_x),
            "y": str(sb_y),
            "scale_w": str(sb_w),
            "scale_h": str(sb_h),
            "loop": True,
        })

    txt_col_clock = _sample_scorebug_bg_contrast(sb_first_frame, 85, 48, col_h_rgba, light_hex="white", dark_hex="#1A1A1A")
    txt_col_home = _sample_scorebug_bg_contrast(sb_first_frame, 395, 48, col_h_rgba, light_hex="white", dark_hex="#1A1A1A")
    txt_col_away = _sample_scorebug_bg_contrast(sb_first_frame, 445, 48, col_a_rgba, light_hex="white", dark_hex="#1A1A1A")
    txt_col_sep = _sample_scorebug_bg_contrast(sb_first_frame, 420, 48, col_h_rgba, light_hex="#B4BECF", dark_hex="#1A1A1A")

    def _score_shadow_kwargs(color_hex: str) -> dict[str, str]:
        if color_hex == "white":
            return {"shadowcolor": "black@0.35", "shadowx": "1", "shadowy": "1"}
        return {}

    # 2. Dynamic Clock (inkl. Live-API-Formate "53'", "53", "53:00", "90+2'", "45+1'")
    if show_clock:
        from pipeline.core.live_ingest_helpers import build_scoreboard_clock_drawtext
        clk_spec = build_scoreboard_clock_drawtext(mc.get("time_str"), default_minutes=0)
        clock_expr = clk_spec["text"]
        clk_cx = sb_x + int(85 * s)
        clk_cy = sb_y + int(48 * s)
        ui_elements.append({
            "type": "drawtext",
            "sub_type": "creator_clock",
            "fontfile": font_path,
            "text": clock_expr,
            "fontcolor": txt_col_clock,
            "fontsize": str(int(26 * s)),
            "x": f"{clk_cx}-(text_w/2)",
            "y": f"{clk_cy}-(text_h/2)",
            **_score_shadow_kwargs(txt_col_clock),
        })

    # 3. Dynamic Scores & Live-Flip
    goal_event = render_cfg.get("goal_event") or {}
    is_goal = bool(goal_event.get("is_goal", False))
    t_goal = float(goal_event.get("t_goal", 0.0))
    is_replay = bool(render_cfg.get("is_replay", False))

    base_h = int(mc.get("home_score", 0))
    base_a = int(mc.get("away_score", 0))

    is_away_scorer = _is_away_scorer(render_cfg, goal_event)

    score_h_cx = sb_x + int(395 * s)
    score_sep_cx = sb_x + int(420 * s)
    score_a_cx = sb_x + int(445 * s)
    score_cy = sb_y + int(48 * s)
    fsize_score = str(int(34 * s))

    if show_score:
        ui_elements.append({
            "type": "drawtext",
            "sub_type": "creator_score_sep",
            "fontfile": font_path,
            "text": ":",
            "fontcolor": txt_col_sep,
            "fontsize": fsize_score,
            "x": f"{score_sep_cx}-(text_w/2)",
            "y": f"{score_cy}-(text_h/2)",
        })

        if is_goal and t_goal > 0.0:
            if is_away_scorer:
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "home_score",
                    "fontfile": font_path,
                    "text": str(base_h),
                    "fontcolor": txt_col_home,
                    "fontsize": fsize_score,
                    "x": f"{score_h_cx}-(text_w/2)",
                    "y": f"{score_cy}-(text_h/2)",
                    **_score_shadow_kwargs(txt_col_home),
                })
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "away_score",
                    "fontfile": font_path,
                    "text": str(base_a),
                    "fontcolor": txt_col_away,
                    "fontsize": fsize_score,
                    "x": f"{score_a_cx}-(text_w/2)",
                    "y": f"{score_cy}-(text_h/2)",
                    "enable": f"lt(t, {round(t_goal, 3)})",
                    **_score_shadow_kwargs(txt_col_away),
                })
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "away_score",
                    "fontfile": font_path,
                    "text": str(base_a + 1),
                    "fontcolor": txt_col_away,
                    "fontsize": fsize_score,
                    "x": f"{score_a_cx}-(text_w/2)",
                    "y": f"{score_cy}-(text_h/2)",
                    "enable": f"gte(t, {round(t_goal, 3)})",
                    **_score_shadow_kwargs(txt_col_away),
                })
            else:
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "home_score",
                    "fontfile": font_path,
                    "text": str(base_h),
                    "fontcolor": txt_col_home,
                    "fontsize": fsize_score,
                    "x": f"{score_h_cx}-(text_w/2)",
                    "y": f"{score_cy}-(text_h/2)",
                    "enable": f"lt(t, {round(t_goal, 3)})",
                    **_score_shadow_kwargs(txt_col_home),
                })
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "home_score",
                    "fontfile": font_path,
                    "text": str(base_h + 1),
                    "fontcolor": txt_col_home,
                    "fontsize": fsize_score,
                    "x": f"{score_h_cx}-(text_w/2)",
                    "y": f"{score_cy}-(text_h/2)",
                    "enable": f"gte(t, {round(t_goal, 3)})",
                    **_score_shadow_kwargs(txt_col_home),
                })
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "away_score",
                    "fontfile": font_path,
                    "text": str(base_a),
                    "fontcolor": txt_col_away,
                    "fontsize": fsize_score,
                    "x": f"{score_a_cx}-(text_w/2)",
                    "y": f"{score_cy}-(text_h/2)",
                    **_score_shadow_kwargs(txt_col_away),
                })
        else:
            ui_elements.append({
                "type": "drawtext",
                "sub_type": "home_score",
                "fontfile": font_path,
                "text": str(base_h),
                "fontcolor": txt_col_home,
                "fontsize": fsize_score,
                "x": f"{score_h_cx}-(text_w/2)",
                "y": f"{score_cy}-(text_h/2)",
                **_score_shadow_kwargs(txt_col_home),
            })
            ui_elements.append({
                "type": "drawtext",
                "sub_type": "away_score",
                "fontfile": font_path,
                "text": str(base_a),
                "fontcolor": txt_col_away,
                "fontsize": fsize_score,
                "x": f"{score_a_cx}-(text_w/2)",
                "y": f"{score_cy}-(text_h/2)",
                **_score_shadow_kwargs(txt_col_away),
            })

    # 4. Energetic Goal Flash Sequence at t = t_goal (Duration: 1.5s)
    if is_goal and t_goal > 0.0 and not is_replay:
        gf_first = ui_pack / "scorebug" / "goal_flash" / "0001.webp"
        if gf_first.is_file():
            gf_pattern = ui_pack / "scorebug" / "goal_flash" / "%04d.webp"
            gf_h = int(140 * s)
            ui_elements.append({
                "type": "overlay",
                "sub_type": "creator_goal_flash",
                "src": gf_pattern.as_posix(),
                "x": str(sb_x),
                "y": str(sb_y),
                "scale_w": str(sb_w),
                "scale_h": str(gf_h),
                "t_start": round(t_goal, 3),
                "eof_action": "pass",
                "enable": f"between(t,{round(t_goal, 3)},{round(t_goal + 1.5, 3)})",
            })
        else:
            gf_team = str(goal_event.get("scoring_team") or (away_team if is_away_scorer else home_team))
            gf_banner = get_or_create_goal_flash_banner(gf_team, assets_root, base_dir, badge_mode=badge_mode)
            gf_h = int(88 * s)
            ui_elements.append({
                "type": "overlay",
                "sub_type": "creator_goal_flash",
                "style": "dark_led",
                "src": gf_banner.as_posix(),
                "x": str(sb_x),
                "y": str(sb_y + sb_h + int(8 * s)),
                "scale_w": str(sb_w),
                "scale_h": str(gf_h),
                "t_start": round(t_goal, 3),
                "t_end": round(t_goal + 1.5, 3),
                "fade_in_sec": 0.12,
                "fade_out_sec": 0.25,
                "enable": f"between(t,{round(t_goal, 3)},{round(t_goal + 1.5, 3)})",
            })

    # 5. 3-Stufen-Bauchbinde (Lower Third) bei Torerfolg (3.5s @ 30fps)
    if is_goal and not is_replay:
        duration_sec = float(render_cfg.get("duration_sec", 6.0))
        is_deadball_celeb = bool(render_cfg.get("is_deadball_celebration", False))
        if is_deadball_celeb:
            t_lt_start = 0.0
            t_lt_end = round(min(duration_sec, 3.5), 3)
        else:
            # Phase A (0.0s bis t_goal + 1.55s): Tor-Flash (bis t_goal + 1.50s) sauber auslaufen lassen
            # Phase B (t_goal + 1.55s bis Clip-Ende): Hero Celebration MIT Bauchbinde ohne Flash-Überlapp
            t_lt_start = round(t_goal + 1.55, 3)
            t_lt_end = round(min(duration_sec, t_lt_start + 3.5), 3)

        if t_lt_end > t_lt_start + 0.2:
            scorer_raw = str(
                goal_event.get("scoring_player")
                or goal_event.get("player_shooter")
                or goal_event.get("scorer_id")
                or render_cfg.get("scoring_player")
                or render_cfg.get("player_shooter")
                or "shooter"
            ).strip()

            cast = render_cfg.get("cast") or {}
            if scorer_raw in ("player_striker", "striker") and cast.get("striker"):
                actual_pid = cast["striker"]
            elif scorer_raw in ("player_shooter", "shooter") and cast.get("shooter"):
                actual_pid = cast["shooter"]
            else:
                actual_pid = scorer_raw

            team_for_scorer = away_team if is_away_scorer else home_team
            other_team = home_team if is_away_scorer else away_team
            is_own_goal = bool(
                goal_event.get("is_own_goal")
                or mc.get("is_own_goal")
                or render_cfg.get("is_own_goal")
            )
            lookup_team = other_team if is_own_goal else team_for_scorer
            display_overrides = render_cfg.get("player_display_overrides")
            scorer_full_name = resolve_player_full_name(
                actual_pid, lookup_team, base_dir, display_overrides=display_overrides
            )
            player_number = resolve_player_number(
                actual_pid, lookup_team, base_dir, display_overrides=display_overrides
            )

            club_accent_color = "#1F2937"
            cfile = base_dir / "config" / "clubs" / f"{team_for_scorer}.json"
            if cfile.exists():
                try:
                    with open(cfile, "r", encoding="utf-8") as f:
                        cd = json.load(f)
                    sh_col = cd.get("kits", {}).get("home", {}).get("shirt")
                    if sh_col and str(sh_col).startswith("#"):
                        club_accent_color = str(sh_col)
                except Exception:
                    pass

            score_disp = f"{base_h} : {base_a + 1}" if is_away_scorer else f"{base_h + 1} : {base_a}"
            time_str = str(mc.get("time_str") or "46'")

            dist_m, finish_lbl = calculate_goal_distance_and_finish_label(render_cfg, base_dir)
            headline_prefix = "EIGENTOR! (ET)" if is_own_goal else "TOR!"
            raw_assist = str(
                goal_event.get("assist_name")
                or mc.get("assist_name")
                or render_cfg.get("assist_name")
                or ""
            ).strip()
            assist_display = ""
            if raw_assist and not is_own_goal:
                assist_display = resolve_player_full_name(
                    raw_assist, team_for_scorer, base_dir, display_overrides=display_overrides
                )

            lt_pattern = get_or_create_creator_lower_third_seq(
                scorer_full_name=scorer_full_name,
                scoring_team=team_for_scorer,
                club_accent_color=club_accent_color,
                player_id=actual_pid,
                player_number=player_number,
                score_display=score_disp,
                time_str=time_str,
                distance_m=dist_m,
                finish_label=finish_lbl,
                creator_brand_tag=creator_tag,
                show_goal_distance=show_dist,
                assets_root=assets_root,
                base_dir=base_dir,
                badge_mode=badge_mode,
                headline_prefix=headline_prefix,
                assist_name=assist_display,
                portrait_team=lookup_team,
            )

            ui_elements.append({
                "type": "overlay",
                "sub_type": "goal_lower_third",
                "src": lt_pattern.as_posix(),
                "x": str(lt_x),
                "y": str(lt_y),
                "scale_w": str(lt_w),
                "scale_h": str(lt_h),
                "t_start": round(t_lt_start, 3),
                "eof_action": "pass",
                "enable": f"between(t,{t_lt_start},{t_lt_end})",
                "headline": headline_prefix,
                "finish_label": finish_lbl,
                "assist_name": assist_display,
                "scoring_team": team_for_scorer,
            })

    # 5b. Nicht-Tor-Bauchbinde (Parade / Geblockt / Vorbei / Aluminium) — Scorebug bleibt statisch!
    elif (not is_goal) and (not is_replay):
        duration_sec = float(render_cfg.get("duration_sec", 6.0))
        raw_out = str(
            goal_event.get("outcome")
            or render_cfg.get("outcome")
            or render_cfg.get("gk_behavior")
            or ""
        ).strip().lower()
        if raw_out:
            if raw_out in ("gk_catch", "saved", "catch", "gk_block", "block", "parry", "save"):
                ng_head, ng_sub = "PARADE!", "GEHALTEN"
                use_gk_actor = True
            elif raw_out == "defender_block":
                ng_head, ng_sub = "GEBLOCKT!", "ABWEHRBLOCK"
                use_gk_actor = False
            elif raw_out in ("miss_post", "post", "crossbar"):
                ng_head, ng_sub = "ALUMINIUM!", "PFOSTEN / LATTE"
                use_gk_actor = False
            elif raw_out in ("miss_wide", "miss_over", "miss", "wide", "over"):
                ng_head, ng_sub = "VORBEI!", "FEHLSCHUSS"
                use_gk_actor = False
            else:
                ng_head, ng_sub, use_gk_actor = "", "", False

            if ng_head:
                t_evt_ng = float(goal_event.get("t_goal") or goal_event.get("t_shot") or (duration_sec * 0.45))
                t_lt_start = round(max(0.2, min(duration_sec - 0.6, t_evt_ng + 0.35)), 3)
                t_lt_end = round(min(duration_sec, t_lt_start + 2.8), 3)
                if t_lt_end > t_lt_start + 0.25:
                    cast = render_cfg.get("cast") or {}
                    def_team = str(render_cfg.get("defending_team") or (home_team if is_away_scorer else away_team))
                    atk_team = str(render_cfg.get("attacking_team") or (away_team if is_away_scorer else home_team))
                    if use_gk_actor:
                        ng_pid = str(render_cfg.get("goalkeeper_id") or cast.get("gk") or "gk").strip()
                        ng_team = def_team
                    elif raw_out == "defender_block":
                        ng_pid = str(render_cfg.get("defender_id") or cast.get("defender") or "defender").strip()
                        ng_team = def_team
                    else:
                        ng_pid = str(
                            goal_event.get("scoring_player")
                            or render_cfg.get("shooter_id")
                            or cast.get("striker")
                            or cast.get("shooter")
                            or "shooter"
                        ).strip()
                        ng_team = atk_team

                    display_overrides = render_cfg.get("player_display_overrides")
                    ng_full = resolve_player_full_name(ng_pid, ng_team, base_dir, display_overrides=display_overrides)
                    ng_num = resolve_player_number(ng_pid, ng_team, base_dir, display_overrides=display_overrides)
                    club_accent_color = "#1F2937"
                    cfile = base_dir / "config" / "clubs" / f"{ng_team}.json"
                    if cfile.exists():
                        try:
                            with open(cfile, "r", encoding="utf-8") as f:
                                cd = json.load(f)
                            sh_col = cd.get("kits", {}).get("home", {}).get("shirt")
                            if sh_col and str(sh_col).startswith("#"):
                                club_accent_color = str(sh_col)
                        except Exception:
                            pass

                    lt_pattern = get_or_create_creator_lower_third_seq(
                        scorer_full_name=ng_full,
                        scoring_team=ng_team,
                        club_accent_color=club_accent_color,
                        player_id=ng_pid,
                        player_number=ng_num,
                        score_display=f"{base_h} : {base_a}",
                        time_str=str(mc.get("time_str") or "46'"),
                        distance_m=0.0,
                        finish_label=ng_sub,
                        creator_brand_tag=creator_tag,
                        show_goal_distance=False,
                        assets_root=assets_root,
                        base_dir=base_dir,
                        badge_mode=badge_mode,
                        headline_prefix=ng_head,
                    )
                    ui_elements.append({
                        "type": "overlay",
                        "sub_type": "nongoal_lower_third",
                        "src": lt_pattern.as_posix(),
                        "x": str(lt_x),
                        "y": str(lt_y),
                        "scale_w": str(lt_w),
                        "scale_h": str(lt_h),
                        "t_start": t_lt_start,
                        "eof_action": "pass",
                        "enable": f"between(t,{t_lt_start},{t_lt_end})",
                        "headline": ng_head,
                        "finish_label": ng_sub,
                    })

    return ui_elements

def get_or_create_replay_badge_png(
    assets_root: Path,
    base_dir: Path,
    is_portrait: bool = True,
) -> Path:
    """
    Erzeugt und cacht ein dunkles Glassmorphism `● REPLAY`-Badge im einheitlichen Lower-Third-Stil
    (`bahnschrift.ttf`, roter Indikator-Punkt, dezenter heller Rahmen).
    """
    from PIL import Image, ImageDraw

    mode_tag = "9x16" if is_portrait else "16x9"
    out_dir = assets_root / "ui" / "broadcast_pack" / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"replay_badge_glass_v1_{mode_tag}.png"
    if out_p.is_file() and out_p.stat().st_size > 0:
        return out_p

    scale = 2
    w_tgt, h_tgt = (212, 54) if is_portrait else (196, 48)
    w, h = w_tgt * scale, h_tgt * scale
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    radius = int(12 * scale)
    # Dunkler Glassmorphism-Balken + dezenter heller Rahmen
    d.rounded_rectangle(
        [2, 2, w - 3, h - 3],
        radius=radius,
        fill=(11, 15, 25, 226),
        outline=(255, 255, 255, 58),
        width=max(2, int(1.5 * scale)),
    )
    # Roter Broadcast-Indikator-Punkt mit weichem Glow
    dot_cx = int(28 * scale)
    dot_cy = h // 2
    glow_r = int(11 * scale)
    dot_r = int(6.5 * scale)
    d.ellipse(
        [dot_cx - glow_r, dot_cy - glow_r, dot_cx + glow_r, dot_cy + glow_r],
        fill=(227, 24, 55, 72),
    )
    d.ellipse(
        [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
        fill=(239, 35, 60, 255),
    )
    font_sz = int((26 if is_portrait else 23) * scale)
    font = load_ui_font(font_sz, project_root=base_dir)
    d.text(
        (int(48 * scale), dot_cy),
        "REPLAY",
        fill=(248, 250, 252, 255),
        font=font,
        anchor="lm",
    )

    final_im = im.resize((w_tgt, h_tgt), Image.Resampling.LANCZOS)
    final_im.save(out_p, "PNG", compress_level=1)
    return out_p


def build_replay_badge_element(
    assets_root: Path,
    base_dir: Path,
    is_portrait: bool = True,
) -> dict[str, Any]:
    """Liefert das einheitliche dunkle Glassmorphism `● REPLAY`-Overlay-Element für Akt 3."""
    badge_png = get_or_create_replay_badge_png(assets_root, base_dir, is_portrait=is_portrait)
    return {
        "type": "overlay",
        "sub_type": "replay_badge",
        "style": "dark_glass",
        "src": badge_png.as_posix(),
        "x": "W-w-56" if is_portrait else "W-w-60",
        "y": "175" if is_portrait else "52",
        "eof_action": "repeat",
    }


def build_goal_lower_third(
    render_cfg: dict[str, Any],
    paths_cfg: dict[str, Any],
    assets_root: Path,
    bg_ctx: dict[str, Any],
    t_start_override: float | None = None,
    t_end_override: float | None = None,
) -> list[dict[str, Any]]:
    """
    WP E Baustelle 4: Animierte TV Lower-Third Tor-Bauchbinde.
    Blendet bei Torerfolg im Zeitfenster [t_goal + 0.45s, min(duration, t_goal + 3.8s)]
    ein TV-Lower-Third ein:
    - Abgedunkelte Broadcast-Box (y=1210 in 16:9) mit Akzentbalken in Vereinsfarbe
    - Vereinswappen des treffenden Teams
    - Textzeile 1: TOR! • <Spielminute>'
    - Textzeile 2: Vollständiger Name des Torschützen + neuer Spielstand (z.B. NICLAS FÜLLKRUG   1 : 0)
    Im Replay-Modus (render_cfg['is_replay'] == True) wird die Bauchbinde unterdrückt.
    """
    goal_event = render_cfg.get("goal_event") or {}
    is_goal = bool(goal_event.get("is_goal", True))
    if not is_goal:
        return []

    is_replay = bool(render_cfg.get("is_replay", False))
    if is_replay:
        return []

    duration_sec = float(render_cfg.get("duration_sec", 6.0))
    t_goal = float(goal_event.get("t_goal", 0.0))
    is_deadball_celeb = bool(render_cfg.get("is_deadball_celebration", False))

    out_w, out_h, is_portrait = _resolve_ui_output_dims(render_cfg, paths_cfg, bg_ctx)

    if t_start_override is not None:
        t_lt_start = float(t_start_override)
    elif is_deadball_celeb:
        t_lt_start = 0.0
    elif is_portrait:
        # 9:16 Creator Phase B: Close-Up mit Bauchbinde ab t_goal + 1.1s
        t_lt_start = round(t_goal + 1.1, 3)
    else:
        t_lt_start = round(t_goal + 0.45, 3)

    if t_end_override is not None:
        t_lt_end = float(t_end_override)
    elif is_deadball_celeb:
        t_lt_end = round(min(duration_sec, 3.2), 3)
    elif is_portrait:
        t_lt_end = round(min(duration_sec, t_lt_start + 3.5), 3)
    else:
        t_lt_end = round(min(duration_sec, t_goal + 3.8), 3)

    if t_lt_end <= t_lt_start + 0.2:
        return []

    enable_str = f"between(t,{t_lt_start},{t_lt_end})"
    base_dir = assets_root.parent
    font_path = resolve_ui_font(preferred=paths_cfg.get("ui_font"), project_root=base_dir) or paths_cfg.get("ui_font") or ""

    mc = render_cfg.get("match_context") or {}
    scoring_team = str(goal_event.get("scoring_team") or render_cfg.get("scoring_team") or render_cfg.get("attacking_team") or mc.get("home_team") or "werder_bremen").strip()

    # Club-Akzentfarbe aus config/clubs/<scoring_team>.json
    club_accent_color = "#00E5FF"  # High-visibility Broadcast Accent Cyan Fallback
    club_file = base_dir / "config" / "clubs" / f"{scoring_team}.json"
    if club_file.exists():
        try:
            with open(club_file, "r", encoding="utf-8-sig") as f:
                cdata = json.load(f)
            shirt_col = cdata.get("kits", {}).get("home", {}).get("shirt")
            if shirt_col and str(shirt_col).startswith("#"):
                club_accent_color = str(shirt_col)
        except Exception:
            pass

    # Torschützen-Name auflösen
    scorer_id = str(
        goal_event.get("scoring_player")
        or goal_event.get("player_shooter")
        or goal_event.get("scorer_id")
        or goal_event.get("shooter_id")
        or render_cfg.get("scoring_player")
        or render_cfg.get("player_shooter")
        or "NICLAS FÜLLKRUG"
    )
    display_overrides = render_cfg.get("player_display_overrides")
    scorer_full_name = resolve_player_full_name(
        scorer_id, scoring_team, base_dir, display_overrides=display_overrides
    )
    scorer_number = resolve_player_number(
        scorer_id, scoring_team, base_dir, display_overrides=display_overrides
    )

    # Spielminute (z.B. aus match_context.time_str "46'")
    time_str = mc.get("time_str") or mc.get("minute") or "46'"
    min_clean = str(time_str).split(":")[0].strip()
    if not min_clean.endswith("'"):
        min_clean = f"{min_clean}'"

    # Neuer Spielstand berechnen
    base_h = int(mc.get("home_score", 0))
    base_a = int(mc.get("away_score", 0))
    is_away_scorer = _is_away_scorer(render_cfg, goal_event)
    if is_away_scorer:
        score_display = f"{base_h} : {base_a + 1}"
    else:
        score_display = f"{base_h + 1} : {base_a}"

    elements: list[dict[str, Any]] = []

    # Box-Abmessungen & Positionierung
    if is_portrait:
        scale_w = out_w / 1080.0
        scale_h = out_h / 1920.0
        box_w = int(1000 * scale_w)
        box_h = int(140 * scale_h)
        box_x = int((out_w - box_w) / 2)
        box_y = int(1460 * scale_h)
        accent_w = int(14 * scale_w)
        logo_size = int(100 * scale_w)
        text_x = box_x + int(155 * scale_w)
        line1_y = box_y + int(22 * scale_h)
        line2_y = box_y + int(76 * scale_h)
        fsize_line1 = str(int(42 * scale_w))
        fsize_line2 = str(int(48 * scale_w))
    else:
        box_w = 920
        box_h = 120
        box_x = int((out_w - box_w) / 2)
        box_y = 1210
        accent_w = 12
        logo_size = 85
        text_x = box_x + 135
        line1_y = box_y + 18
        line2_y = box_y + 65
        fsize_line1 = "34"
        fsize_line2 = "40"

    # 1. Abgedunkelte Broadcast-Box
    elements.append({
        "type": "drawbox",
        "sub_type": "goal_lower_third",
        "x": str(box_x),
        "y": str(box_y),
        "w": str(box_w),
        "h": str(box_h),
        "color": "black@0.75",
        "t": "fill",
        "enable": enable_str,
    })

    # 2. Akzentbalken in Vereinsfarbe
    elements.append({
        "type": "drawbox",
        "sub_type": "goal_lower_third",
        "x": str(box_x),
        "y": str(box_y),
        "w": str(accent_w),
        "h": str(box_h),
        "color": f"{club_accent_color}@0.95",
        "t": "fill",
        "enable": enable_str,
    })

    # 3. Vereinswappen
    badge_mode = (render_cfg.get("overlay") or {}).get("badge_mode") or render_cfg.get("badge_mode", "stylized")
    flag_path = resolve_club_logo_path(assets_root, scoring_team, badge_mode=badge_mode)
    if flag_path and flag_path.exists():
        w_l, h_l = get_contained_dims(flag_path, logo_size)
        logo_x = box_x + (20 if not is_portrait else 25) + int((logo_size - w_l) / 2)
        logo_y = box_y + int((box_h - h_l) / 2)
        elements.append({
            "type": "overlay",
            "sub_type": "goal_lower_third",
            "src": flag_path.as_posix(),
            "x": str(logo_x),
            "y": str(logo_y),
            "scale_w": str(w_l),
            "scale_h": str(h_l),
            "enable": enable_str,
        })

    # 4. Textzeile 1: TOR! • <Minute>'
    line1_text = f"TOR!  •  {min_clean}"
    elements.append({
        "type": "drawtext",
        "sub_type": "goal_lower_third",
        "fontfile": font_path,
        "text": line1_text,
        "fontcolor": "#FACC15",  # TV-Broadcast Gold-Akzent
        "fontsize": fsize_line1,
        "x": str(text_x),
        "y": str(line1_y),
        "shadowcolor": "black@0.8",
        "shadowx": "2",
        "shadowy": "2",
        "enable": enable_str,
    })

    # 5. Textzeile 2: Vollständiger Name des Torschützen + neuer Spielstand
    number_prefix = f"#{scorer_number}  " if scorer_number is not None else ""
    line2_text = f"{number_prefix}{scorer_full_name}   {score_display}"
    elements.append({
        "type": "drawtext",
        "sub_type": "goal_lower_third",
        "fontfile": font_path,
        "text": line2_text,
        "fontcolor": "white",
        "fontsize": fsize_line2,
        "x": str(text_x),
        "y": str(line2_y),
        "shadowcolor": "black@0.8",
        "shadowx": "2",
        "shadowy": "2",
        "enable": enable_str,
    })

    return elements

def _resolve_canonical_club_display_upper(team_name: str, base_dir: Path) -> str:
    """Liest den kanonischen `display_name` aus `config/clubs/<slug>.json` in Großbuchstaben (inkl. Umlaute)."""
    clean_team = str(team_name or "").lower().strip().replace(" ", "_")
    club_json = base_dir / "config" / "clubs" / f"{clean_team}.json"
    if club_json.is_file():
        try:
            c_data = json.loads(club_json.read_text(encoding="utf-8-sig"))
            disp = str(c_data.get("display_name") or "").strip()
            if disp:
                return disp.upper()
        except Exception:
            pass
    return str(team_name or "").upper().replace("_", " ")


def get_or_create_hero_start_card(
    team_name: str,
    formation: str,
    is_portrait: bool,
    assets_root: Path,
    base_dir: Path,
    badge_mode: str = "stylized",
    out_w: int | None = None,
) -> Path:
    """Erzeugt ein imposantes TV-Broadcast Matchday Hero-Panel fuer den Start der Aufstellung."""
    from PIL import Image, ImageDraw, ImageFont
    clean_team = team_name.lower().replace(" ", "_")
    safe_form = formation.replace(" ", "-").replace(",", "-")
    cards_dir = base_dir / "output" / "ui" / "formation_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    card_w = int(out_w) if out_w else (1080 if is_portrait else 2560)
    card_h = int(round(440 * (card_w / 1440.0))) if is_portrait else int(round(260 * (card_w / 2560.0)))
    aspect_tag = f"hero_p_{card_w}x{card_h}" if is_portrait else f"hero_l_{card_w}x{card_h}"
    badge_suffix = f"_{badge_mode}" if badge_mode != "stylized" else ""
    card_path = cards_dir / f"{clean_team}_{safe_form}_{aspect_tag}{badge_suffix}.png"
    try:
        _self_mtime = Path(__file__).stat().st_mtime
        if card_path.exists() and card_path.stat().st_mtime >= _self_mtime:
            return card_path
    except Exception:
        if card_path.exists():
            return card_path

    # Club-Farbe auflösen
    club_color = (27, 127, 73)
    club_json = base_dir / "config" / "clubs" / f"{clean_team}.json"
    if club_json.exists():
        try:
            with open(club_json, "r", encoding="utf-8") as f:
                c_data = json.load(f)
            hex_c = c_data.get("kits", {}).get("home", {}).get("shirt", "#1B7F49")
            if hex_c.startswith("#") and len(hex_c) == 7:
                club_color = tuple(int(hex_c[i:i+2], 16) for i in (1, 3, 5))
        except Exception:
            pass

    base_w = 1440 if is_portrait else 2560
    base_h = 440 if is_portrait else 260

    scale = 2
    sw, sh = base_w * scale, base_h * scale
    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_club = load_ui_font(int(52 * scale), project_root=assets_root.parent)
    font_sub = load_ui_font(int(20 * scale), project_root=assets_root.parent)
    font_badge = load_ui_font(int(24 * scale), project_root=assets_root.parent)
    font_detail = load_ui_font(int(18 * scale), project_root=assets_root.parent)

    # 1. Dark Slate Frosted Glass Panel
    draw.rectangle([0, 0, sw, sh - int(10 * scale)], fill=(10, 15, 26, 240))
    draw.line([(0, 0), (sw, 0)], fill=(255, 255, 255, 80), width=int(2 * scale))
    draw.rectangle([0, sh - int(10 * scale), sw, sh], fill=club_color)

    # 2. Tag oben
    draw.text((int(50 * scale), int(36 * scale)), "BUNDESLIGA | STARTAUFSTELLUNG & TAKTIK", font=font_sub, fill=(156, 163, 175, 255))

    # 3. Großes Club-Logo links
    logo_w = int(140 * scale)
    logo_x = int(50 * scale)
    logo_y = int(80 * scale)
    logo_found = False

    cand = resolve_club_logo_path(assets_root, clean_team, badge_mode=badge_mode)
    if cand and cand.exists():
        try:
            logo = Image.open(cand).convert("RGBA")
            logo = logo.resize((logo_w, logo_w), Image.Resampling.LANCZOS)
            img.paste(logo, (logo_x, logo_y), logo)
            logo_found = True
        except Exception:
            pass

    text_x = (logo_x + logo_w + int(36 * scale)) if logo_found else int(50 * scale)

    # 4. Club-Name & Details (kanonischer Display-Name aus club.json inkl. Umlaute)
    t_clean = _resolve_canonical_club_display_upper(team_name, base_dir)
    draw.text((text_x, int(85 * scale)), t_clean, font=font_club, fill=(255, 255, 255, 255))
    draw.text((text_x, int(160 * scale)), "STARTELF | 11 SPIELER IN FORMATION", font=font_detail, fill=(209, 213, 219, 255))

    # 5. Formation Badge mit dunkler Broadcast-Pille & Gold-Akzent (sauberer Kontrast!)
    form_str = f"FORMATION  {formation}"
    fb_bbox = font_badge.getbbox(form_str)
    fb_w = fb_bbox[2] - fb_bbox[0] + int(36 * scale)
    fb_h = int(50 * scale)
    fb_y = int(220 * scale)

    draw.rounded_rectangle(
        [text_x, fb_y, text_x + fb_w, fb_y + fb_h],
        radius=int(10 * scale),
        fill=(22, 32, 50, 240),
        outline=(250, 204, 21, 220),
        width=int(2 * scale)
    )
    nb_h = font_badge.getbbox(form_str)
    ntw_h = nb_h[2] - nb_h[0]
    nth_h = nb_h[3] - nb_h[1]
    nx_h = text_x + (fb_w - ntw_h) / 2 - nb_h[0]
    ny_h = fb_y + (fb_h - nth_h) / 2 - nb_h[1]
    draw.text(
        (nx_h, ny_h),
        form_str,
        font=font_badge,
        fill=(250, 204, 21, 255)
    )

    final_img = img.resize((card_w, card_h), Image.Resampling.LANCZOS)
    final_img.save(card_path)
    return card_path


def get_or_create_formation_intro_card(
    team_name: str,
    formation: str,
    is_portrait: bool,
    assets_root: Path,
    base_dir: Path,
    badge_mode: str = "stylized",
    out_w: int | None = None,
) -> Path:
    """Erzeugt ein modernes TV-Broadcast Full-Width Header-Banner fuer die Aufstellung mit Caching."""
    from PIL import Image, ImageDraw, ImageFont
    clean_team = team_name.lower().replace(" ", "_")
    safe_form = formation.replace(" ", "-").replace(",", "-")
    cards_dir = base_dir / "output" / "ui" / "formation_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    card_w = int(out_w) if out_w else (1080 if is_portrait else 2560)
    card_h = int(round(140 * (card_w / 1440.0))) if is_portrait else int(round(130 * (card_w / 2560.0)))
    aspect_tag = f"full_p_{card_w}x{card_h}" if is_portrait else f"full_l_{card_w}x{card_h}"
    badge_suffix = f"_{badge_mode}" if badge_mode != "stylized" else ""
    card_path = cards_dir / f"{clean_team}_{safe_form}_{aspect_tag}{badge_suffix}.png"
    try:
        _self_mtime = Path(__file__).stat().st_mtime
        if card_path.exists() and card_path.stat().st_mtime >= _self_mtime:
            return card_path
    except Exception:
        if card_path.exists():
            return card_path

    # Club-Farbe auflösen
    club_color = (27, 127, 73)
    club_json = base_dir / "config" / "clubs" / f"{clean_team}.json"
    if club_json.exists():
        try:
            with open(club_json, "r", encoding="utf-8") as f:
                c_data = json.load(f)
            hex_c = c_data.get("kits", {}).get("home", {}).get("shirt", "#1B7F49")
            if hex_c.startswith("#") and len(hex_c) == 7:
                club_color = tuple(int(hex_c[i:i+2], 16) for i in (1, 3, 5))
        except Exception:
            pass

    # Gesamte Breite des 9:16 Fensters (SSOT 1080px) bzw. 16:9 (2560px)
    base_w = 1440 if is_portrait else 2560
    base_h = 140 if is_portrait else 130

    scale = 2
    sw, sh = base_w * scale, base_h * scale
    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_title = load_ui_font(int(36 * scale), project_root=assets_root.parent)
    font_sub = load_ui_font(int(18 * scale), project_root=assets_root.parent)
    font_badge = load_ui_font(int(22 * scale), project_root=assets_root.parent)

    # 1. Full-Width Frosted Dark Glass Bar (Edge-to-Edge)
    draw.rectangle(
        [0, 0, sw, sh - 1],
        fill=(10, 15, 26, 235)
    )
    # Lichtkante oben
    draw.line([(0, 0), (sw, 0)], fill=(255, 255, 255, 60), width=int(1.5 * scale))

    # 2. Club-Farbe Akzentstreifen am unteren Rand ueber gesamte Breite
    draw.rectangle(
        [0, sh - int(8 * scale), sw, sh],
        fill=club_color
    )

    # 3. Offizielles Vereinslogo auf der linken Seite
    logo_w = int(92 * scale)
    logo_x = int(48 * scale)
    logo_y = (sh - logo_w - int(8 * scale)) // 2
    logo_found = False
    
    cand = resolve_club_logo_path(assets_root, clean_team, badge_mode=badge_mode)
    if cand and cand.exists():
        try:
            logo = Image.open(cand).convert("RGBA")
            logo = logo.resize((logo_w, logo_w), Image.Resampling.LANCZOS)
            img.paste(logo, (logo_x, logo_y), logo)
            logo_found = True
        except Exception:
            pass

    text_start_x = (logo_x + logo_w + int(28 * scale)) if logo_found else int(48 * scale)

    # 4. Team-Name (kanonischer Display-Name aus club.json inkl. Umlaute)
    t_clean = _resolve_canonical_club_display_upper(team_name, base_dir)
    draw.text((text_start_x, int(26 * scale)), t_clean, font=font_title, fill=(255, 255, 255, 255))
    draw.text((text_start_x, int(76 * scale)), "STARTAUFSTELLUNG & TAKTIK", font=font_sub, fill=(156, 163, 175, 255))

    # 5. Formation Badge mit Gold-Akzent (Auf der rechten Seite)
    form_str = f"FORMATION  {formation}"
    fb_bbox = font_badge.getbbox(form_str)
    fb_w = fb_bbox[2] - fb_bbox[0] + int(32 * scale)
    fb_h = int(44 * scale)
    fb_x = sw - fb_w - int(48 * scale)
    fb_y = (sh - fb_h - int(8 * scale)) // 2

    draw.rounded_rectangle(
        [fb_x, fb_y, fb_x + fb_w, fb_y + fb_h],
        radius=int(8 * scale),
        fill=(22, 32, 50, 240),
        outline=(250, 204, 21, 220),
        width=int(2 * scale)
    )
    nb = font_badge.getbbox(form_str)
    ntw = nb[2] - nb[0]
    nth = nb[3] - nb[1]
    nx = fb_x + (fb_w - ntw) / 2 - nb[0]
    ny = fb_y + (fb_h - nth) / 2 - nb[1]
    draw.text(
        (nx, ny),
        form_str,
        font=font_badge,
        fill=(250, 204, 21, 255)
    )

    res = img.resize((card_w, card_h), Image.Resampling.LANCZOS)
    res.save(card_path)
    return card_path


def build_ui_elements(render_cfg: dict[str, Any], paths_cfg: dict[str, Any], assets_root: Path, bg_ctx: dict[str, Any]) -> list[dict[str, Any]]:
    ui_elements = []
    mc = render_cfg.get("match_context") or {}
    font_path = resolve_ui_font(preferred=paths_cfg.get("ui_font"), project_root=assets_root.parent) or paths_cfg.get("ui_font") or ""
    playbook_type = render_cfg.get("playbook_type", "")
    bg_view = normalize_view_id(str(render_cfg.get("view_id") or render_cfg.get("view") or bg_ctx.get("view_id") or bg_ctx.get("original_view_id") or ""))
    out_w, out_h, _ = _resolve_ui_output_dims(render_cfg, paths_cfg, bg_ctx)
    
    base_dir = assets_root.parent

    overlay_cfg = render_cfg.get("overlay") or {}
    badge_mode = overlay_cfg.get("badge_mode") or render_cfg.get("badge_mode", "stylized")
    def get_flag_path(team_name):
        return resolve_club_logo_path(assets_root, team_name, badge_mode=badge_mode)
    overlay_style = overlay_cfg.get("style", "scoreboard")
    if playbook_type == "lineup":
        overlay_style = "lineup"

    broadcast_style = (
        overlay_cfg.get("broadcast_overlay_style")
        or render_cfg.get("broadcast_overlay_style")
        or "bundesliga_creator"
    )
    if broadcast_style == "off":
        return []

    if broadcast_style == "bundesliga_creator" and playbook_type != "lineup":
        return build_creator_broadcast_elements(render_cfg, paths_cfg, assets_root, bg_ctx)

    show_formation = overlay_cfg.get("show_formation", False)
    show_clock = overlay_cfg.get("show_clock", True)
    show_score = overlay_cfg.get("show_score", True)
    show_flags = overlay_cfg.get("show_flags", True)
    show_team_names = overlay_cfg.get("show_team_names", True)

    if overlay_style == "lineup":
        lineup_cfg = resolve_template(load_ui_config("lineup", base_dir), {"out_w": out_w, "out_h": out_h})
        summary_start_t = render_cfg.get("summary_start_t", 0.0)
        enable_str = f"between(t,{summary_start_t},1000)"
        
        if "front_view" in bg_view or "goal_view" in bg_view:
            # 3-Sekunden Intro-Titel: *Team* \n *Formation* (Zentriert im Overview)
            is_away = (
                render_cfg.get("is_away_goal", False)
                or render_cfg.get("goal_side") == "away"
                or bg_ctx.get("goal_side") == "away"
                or "away" in str(bg_ctx.get("view_id", "")).lower()
            )
            focus_team = render_cfg.get("focus_team") or ("away" if is_away else "home")
            raw_team = mc.get(f"{focus_team}_team") or render_cfg.get(f"{focus_team}_team") or "Team"
            team_display = raw_team.replace("_", " ").upper()
            formation_display = render_cfg.get(f"{focus_team}_formation") or "4-3-3"
            title_intro_sec = float(render_cfg.get("title_intro_sec", 2.2))
            if title_intro_sec < 1.8:
                title_intro_sec = 2.2
            # Nahtlose Übergabe: große Start-Karte 0.0..2.2s (sanfter Fade-out),
            # schmale Kopfzeile direkt ab 2.0s (Crossfade) bis Ende von front_view (kein 12s-Loch!)
            effective_summary_t = round(max(0.0, title_intro_sec - 0.2), 2)
            
            is_p = (out_h > out_w)
            # 1. Grosse TV-Broadcast Matchday Hero-Card fuer die Startsequenz (Home UND Away)
            hero_png = get_or_create_hero_start_card(
                team_name=raw_team,
                formation=formation_display,
                is_portrait=is_p,
                assets_root=assets_root,
                base_dir=base_dir,
                badge_mode=badge_mode,
                out_w=out_w,
            )
            ui_elements.append({
                "type": "overlay",
                "sub_type": "lineup_hero_card",
                "src": str(hero_png).replace("\\", "/"),
                "x": "0",
                "y": "140" if is_p else "80",
                "t_start": 0.0,
                "t_end": title_intro_sec,
                "fade_out_sec": 0.35,
                "enable": f"between(t,0,{title_intro_sec})"
            })

            # 2. Schlanke Broadcast Top-Bar durchgaengig ab 2.0s bis Ende von front_view
            top_bar_png = get_or_create_formation_intro_card(
                team_name=raw_team,
                formation=formation_display,
                is_portrait=is_p,
                assets_root=assets_root,
                base_dir=base_dir,
                badge_mode=badge_mode,
                out_w=out_w,
            )
            ui_elements.append({
                "type": "overlay",
                "sub_type": "lineup_top_bar",
                "src": str(top_bar_png).replace("\\", "/"),
                "x": "0",
                "y": "160" if is_p else "100",
                "t_start": effective_summary_t,
                "fade_in_sec": 0.30,
                "enable": f"gte(t,{effective_summary_t})"
            })
        else: # Side view
            h_form = render_cfg.get("home_formation", "") if show_formation else ""
            a_form = render_cfg.get("away_formation", "") if show_formation else ""
            raw_h = mc.get("home_team") or render_cfg.get("home_team") or ""
            raw_a = mc.get("away_team") or render_cfg.get("away_team") or ""
            # Fallback auf render_cfg['home_team'/'away_team'], falls match_context ein Kürzel/Display-Label enthält
            flag_h_path = get_flag_path(mc.get("home_team")) or get_flag_path(render_cfg.get("home_team"))
            flag_a_path = get_flag_path(mc.get("away_team")) or get_flag_path(render_cfg.get("away_team"))

            def _pretty_club_label(raw_val: str, fallback_slug: str) -> str:
                slug = str(fallback_slug or raw_val or "").strip().lower().replace(" ", "_")
                c_json = base_dir / "config" / "clubs" / f"{slug}.json"
                if c_json.is_file():
                    try:
                        c_d = json.loads(c_json.read_text(encoding="utf-8-sig"))
                        if c_d.get("display_name"):
                            return str(c_d["display_name"])
                    except Exception:
                        pass
                s = str(raw_val or "").strip()
                return s.replace("_", " ").title() if "_" in s else s

            h_name = _pretty_club_label(raw_h, str(render_cfg.get("home_team") or raw_h))
            a_name = _pretty_club_label(raw_a, str(render_cfg.get("away_team") or raw_a))
            is_single_club = bool(render_cfg.get("single_club_mode")) or (
                bool(raw_h) and str(raw_h).strip().lower() == str(raw_a).strip().lower()
            )
            is_single_team_side = bool(render_cfg.get("single_team_side_view"))
            if is_single_club or is_single_team_side:
                is_away_side = (
                    render_cfg.get("focus_team") == "away"
                    or render_cfg.get("is_away_goal", False)
                    or render_cfg.get("goal_side") == "away"
                )
                pres_name = a_name if (is_single_team_side and is_away_side) else h_name
                pres_form = a_form if (is_single_team_side and is_away_side) else h_form
                if is_single_team_side and is_away_side:
                    flag_h_path = flag_a_path
                flag_a_path = None
                if show_team_names and show_formation and pres_form:
                    matchup_text = f"{pres_name} · {pres_form}".strip()
                elif show_team_names:
                    matchup_text = pres_name
                elif show_formation:
                    matchup_text = pres_form
                else:
                    matchup_text = ""
            elif show_team_names:
                if show_formation:
                    h_str = f"{h_name}  {h_form}".strip()
                    a_str = f"{a_name}  {a_form}".strip()
                    matchup_text = f"{h_str}   -   {a_str}"
                else:
                    matchup_text = f"{h_name}   -   {a_name}"
            else:
                if show_formation:
                    matchup_text = f"{h_form}   -   {a_form}"
                else:
                    matchup_text = ""

            if matchup_text:
                m_cfg = lineup_cfg.get("matchup_text", {})
                fsize = int(m_cfg.get("fontsize", 42))

                from PIL import ImageFont
                try:
                    font = ImageFont.truetype(font_path, fsize)
                    text_w = font.getlength(matchup_text)
                except Exception:
                    text_w = len(matchup_text) * (fsize * 0.55)

                flag_box = int(lineup_cfg.get("home_flag", {}).get("size", 70))
                gap = 22
                pad_x = 30

                has_h = bool(flag_h_path and show_flags)
                has_a = bool(flag_a_path and show_flags)

                w_h, h_h = get_contained_dims(flag_h_path, flag_box) if has_h else (0, 0)
                w_a, h_a = get_contained_dims(flag_a_path, flag_box) if has_a else (0, 0)

                total_content_w = text_w + (w_h + gap if has_h else 0) + (w_a + gap if has_a else 0)
                max_allowed_w = out_w - (2 * pad_x + 40)
                if total_content_w > max_allowed_w:
                    avail_text_w = max(200.0, max_allowed_w - (w_h + gap if has_h else 0) - (w_a + gap if has_a else 0))
                    scale_ratio = avail_text_w / max(1.0, text_w)
                    fsize = max(20, int(fsize * scale_ratio))
                    try:
                        font = ImageFont.truetype(font_path, fsize)
                        text_w = font.getlength(matchup_text)
                    except Exception:
                        text_w = len(matchup_text) * (fsize * 0.55)
                    total_content_w = text_w + (w_h + gap if has_h else 0) + (w_a + gap if has_a else 0)

                text_x = (out_w - text_w) / 2
                flag_h_x = max(20, int(text_x - gap - w_h))
                flag_a_x = min(out_w - w_a - 20, int(text_x + text_w + gap))

                left_edge = flag_h_x if has_h else text_x
                right_edge = (flag_a_x + w_a) if has_a else (text_x + text_w)
                box_w = min(out_w - 24, int((right_edge - left_edge) + 2 * pad_x))
                box_x = max(12, int((out_w - box_w) / 2))
                box_y = int(lineup_cfg.get("side_view_box", {}).get("y", 145))
                box_h = int(lineup_cfg.get("side_view_box", {}).get("h", 110))

                # Vertikale Zentrierung: Jedes Wappen wird exakt anhand seiner tatsächlichen Höhe zentriert
                flag_h_y = int(box_y + (box_h - h_h) / 2)
                flag_a_y = int(box_y + (box_h - h_a) / 2)
                text_y = int(box_y + (box_h - fsize) / 2) - 2

                box_color = lineup_cfg.get("side_view_box", {}).get("color", "black@0.6")
                ui_elements.append({
                    "type": "drawbox",
                    "x": str(box_x), "y": str(box_y),
                    "w": str(box_w), "h": str(box_h),
                    "color": box_color, "t": "fill",
                    "enable": enable_str
                })

                if has_h:
                    ui_elements.append({
                        "type": "overlay",
                        "src": flag_h_path.as_posix(),
                        "x": str(flag_h_x),
                        "y": str(flag_h_y),
                        "scale_w": str(w_h),
                        "scale_h": str(h_h),
                        "enable": enable_str
                    })

                text_color = m_cfg.get("color", "white")
                ui_elements.append({
                    "type": "drawtext",
                    "fontfile": font_path,
                    "text": matchup_text,
                    "fontcolor": text_color,
                    "fontsize": str(fsize),
                    "x": f"({out_w}-text_w)/2",
                    "y": str(text_y),
                    "enable": enable_str
                })

                if has_a:
                    ui_elements.append({
                        "type": "overlay",
                        "src": flag_a_path.as_posix(),
                        "x": str(flag_a_x),
                        "y": str(flag_a_y),
                        "scale_w": str(w_a),
                        "scale_h": str(h_a),
                        "enable": enable_str
                    })

        player_intros = render_cfg.get("player_intros", [])
        badge_layers = render_cfg.get("badge_layers", [])
        if player_intros and not badge_layers:
            intro_cfg = lineup_cfg.get("player_intro", {"margin_v": 150, "fontsize": 32, "fontname": "Impact"})
            font_name = intro_cfg["fontname"]
            margin_v = intro_cfg["margin_v"]
            fsize = intro_cfg["fontsize"]
            ass_parts = [
                "[Script Info]",
                "ScriptType: v4.00+",
                f"PlayResX: {out_w}",
                f"PlayResY: {out_h}",
                "\n[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
                f"Style: PlayerName,{font_name},{fsize},&H00FFFFFF,&H00FFFFFF,&H00000000,&H99000000,-1,0,0,0,100,100,0,0,3,2,2,2,10,10,{margin_v},1",
                "\n[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
            ]
            for intro in player_intros:
                t_s, t_e = intro["t_start"], intro["t_end"]
                start_time = f"{int(t_s/3600)}:{int((t_s%3600)/60):02d}:{int(t_s%60):02d}.{int((t_s*100)%100):02d}"
                end_time = f"{int(t_e/3600)}:{int((t_e%3600)/60):02d}:{int(t_e%60):02d}.{int((t_e*100)%100):02d}"
                text = f"{{\\fad(300,300)}}{intro['name']}"
                ass_parts.append(f"Dialogue: 0,{start_time},{end_time},PlayerName,,0,0,0,,{text}")
            
            ui_elements.append({"type": "subtitles", "content": "\n".join(ass_parts)})

    elif playbook_type == "goal_celebration":
        cel_cfg = resolve_template(load_ui_config("celebration", base_dir), {"out_w": out_w, "out_h": out_h})
        overlay_data = render_cfg.get("overlay_data", {})
        p_name = str(overlay_data.get("player_name", "PLAYER")).upper()
        p_club = str(overlay_data.get("club", "portugal")).lower()
        stats_text = str(overlay_data.get("info_text", "INFO"))
        
        anchors = bg_ctx.get("anchors", {})
        
        bg_overlay = assets_root / "backgrounds" / "side_closeup" / "overlay.png"
        if bg_overlay.exists():
            cfg = cel_cfg.get("overlay_bg", {"x": "0", "y": "0"})
            ui_elements.append({"type": "overlay", "src": bg_overlay.as_posix(), "x": cfg["x"], "y": cfg["y"]})
        
        club_png = get_flag_path(p_club)
        if club_png:
            cfg = cel_cfg.get("club_logo", {"x": "292.4", "y": "898.1", "size": "110", "anchor_key": "club_logo"})
            c_pos = anchors.get(cfg["anchor_key"], {"x": float(cfg["x"]), "y": float(cfg["y"])})
            ui_elements.append({
                "type": "overlay", 
                "src": club_png.as_posix() if hasattr(club_png, 'as_posix') else str(club_png), 
                "x": f"{c_pos['x']} - ({cfg['size']}/2)", 
                "y": f"{c_pos['y']} - ({cfg['size']}/2)",
                "scale_w": cfg["size"],
                "scale_h": "-1"
            })
            
        cfg = cel_cfg.get("player_name", {"x": "443.8", "y": "848.3", "fontsize": "50", "color": "white", "anchor_key": "player_name"})
        n_pos = anchors.get(cfg["anchor_key"], {"x": float(cfg["x"]), "y": float(cfg["y"])})
        ui_elements.append({
            "type": "drawtext", 
            "fontfile": font_path, 
            "text": p_name, 
            "fontcolor": cfg["color"], 
            "fontsize": str(cfg["fontsize"]), 
            "x": str(n_pos["x"]), 
            "y": f"{n_pos['y']} - ({cfg['fontsize']}/2)"
        })
        
        cfg = cel_cfg.get("info_text", {"x": "441.9", "y": "942.1", "fontsize": "45", "color": "red", "anchor_key": "info_text"})
        i_pos = anchors.get(cfg["anchor_key"], {"x": float(cfg["x"]), "y": float(cfg["y"])})
        ui_elements.append({
            "type": "drawtext", 
            "fontfile": font_path, 
            "text": stats_text, 
            "fontcolor": cfg["color"], 
            "fontsize": str(cfg["fontsize"]), 
            "x": str(i_pos["x"]), 
            "y": f"{i_pos['y']} - ({cfg['fontsize']}/2)"
        })

    elif overlay_style in ("scoreboard", "playerboard"):
        sb_cfg = resolve_template(load_ui_config("scoreboard", base_dir), {"out_w": out_w, "out_h": out_h})
        
        def get_team_style(team_name):
            if not team_name: return (sb_cfg.get("team_styles", {}).get("default", {}).get("bg", "black@0.6"), "white")
            mapping = sb_cfg.get("team_styles", {})
            style = mapping.get(team_name.upper(), mapping.get("default", {"bg": "black@0.8", "fg": "white"}))
            return (style.get("bg", "black@0.8"), style.get("fg", "white"))
            
        raw_home = mc.get("home_team") or render_cfg.get("home_team") or ""
        raw_away = mc.get("away_team") or render_cfg.get("away_team") or ""
        home_bg, home_fg = get_team_style(raw_home)
        away_bg, away_fg = get_team_style(raw_away)
        flag_h_path = get_flag_path(mc.get("home_team")) or get_flag_path(render_cfg.get("home_team"))
        flag_a_path = get_flag_path(mc.get("away_team")) or get_flag_path(render_cfg.get("away_team"))
        
        sb_bg_path = assets_root / "overlay" / "scoreboard.png"
        
        sb_position = sb_cfg.get("position", "top_left")
        margin_x = int(sb_cfg.get("margin_x", 40))
        margin_y = int(sb_cfg.get("margin_y", 20))
        
        if sb_position == "center":
            sb_x_offset = int((out_w - 781) / 2)
            sb_y_offset = margin_y
        else:
            sb_x_offset = margin_x
            sb_y_offset = margin_y

        def off_x(expr): return f"({expr}) + {sb_x_offset}"
        def off_y(expr): return f"({expr}) + {sb_y_offset}"

        def resolve_text_pos(cfg: dict, def_cx: float, def_cy: float) -> tuple[str, str]:
            if "center_x" in cfg:
                tx = f"{cfg['center_x']} - (text_w/2)"
            else:
                tx = str(cfg.get("x", f"{def_cx} - (text_w/2)"))
            if "center_y" in cfg:
                ty = f"{cfg['center_y']} - (text_h/2)"
            else:
                ty = str(cfg.get("y", f"{def_cy} - (text_h/2)"))
            return tx, ty

        def resolve_flag_pos(cfg: dict, def_cx: float, def_cy: float, w: int, h: int, max_sz: int) -> tuple[str, str]:
            if "center_x" in cfg:
                fx = f"{cfg['center_x']} - {w / 2}"
            else:
                fx = f"{cfg.get('x', f'{def_cx} - {max_sz/2}')} + {(max_sz - w) / 2}"
            if "center_y" in cfg:
                fy = f"{cfg['center_y']} - {h / 2}"
            else:
                fy = f"{cfg.get('y', f'{def_cy} - {max_sz/2}')} + {(max_sz - h) / 2}"
            return fx, fy

        if sb_bg_path.exists():
            ui_elements.append({"type": "overlay", "src": sb_bg_path.as_posix(), "x": str(sb_x_offset), "y": str(sb_y_offset)})
            
        if show_clock:
            from pipeline.core.live_ingest_helpers import build_scoreboard_clock_drawtext
            cfg = sb_cfg.get("clock", {"center_x": 130.0, "center_y": 36.5, "fontsize": "44", "color": "black"})
            clk_spec = build_scoreboard_clock_drawtext(mc.get("time_str"), default_minutes=0)
            text_expr = clk_spec["text"]
            tx, ty = resolve_text_pos(cfg, 130.0, 36.5)
            ui_elements.append({
                "type": "drawtext", "fontfile": font_path,
                "text": text_expr,
                "fontcolor": cfg.get("color", "black"), "fontsize": str(cfg.get("fontsize", 44)),
                "x": off_x(tx), "y": off_y(ty)
            })
        
        if show_team_names:
            cfg = sb_cfg.get("home_team_text", {"center_x": 388.5, "center_y": 341.0, "fontsize": "26"})
            home_name = str(mc.get("home_team") or render_cfg.get("home_team") or "").replace("_", " ").upper()
            base_sz = int(cfg.get("fontsize", 26))
            fit_sz = get_fitted_fontsize(home_name, font_path, max_w=215, base_fontsize=base_sz)
            tx, ty = resolve_text_pos(cfg, 388.5, 341.0)
            ui_elements.append({"type": "drawtext", "fontfile": font_path, "text": home_name, "fontcolor": home_fg, "fontsize": str(fit_sz), "x": off_x(tx), "y": off_y(ty)})
        
        if flag_h_path and show_flags:
            cfg = sb_cfg.get("home_flag", {"center_x": 388.5, "center_y": 210.0, "size": "180"})
            sb_fsize = int(cfg.get("size", 180))
            w_h, h_h = get_contained_dims(flag_h_path, sb_fsize)
            fx, fy = resolve_flag_pos(cfg, 388.5, 210.0, w_h, h_h, sb_fsize)
            ui_elements.append({"type": "overlay", "src": flag_h_path.as_posix(), "x": off_x(fx), "y": off_y(fy), "scale_w": str(w_h), "scale_h": str(h_h)})
            
        is_goal_scored = False
        t_goal_val = 0.0
        goal_ev = render_cfg.get("goal_event")
        if goal_ev and goal_ev.get("is_goal"):
            try:
                t_goal_val = float(goal_ev.get("t_goal", 0.0))
                if t_goal_val > 0.0:
                    is_goal_scored = True
            except (ValueError, TypeError):
                is_goal_scored = False

        away_scored = _is_away_scorer(render_cfg, goal_ev) if is_goal_scored else False

        try:
            home_base_score = int(mc.get("home_score", 0))
        except (ValueError, TypeError):
            home_base_score = 0
        try:
            away_base_score = int(mc.get("away_score", 0))
        except (ValueError, TypeError):
            away_base_score = 0

        if show_score:
            cfg = sb_cfg.get("home_score", {"center_x": 388.5, "center_y": 40.0, "fontsize": "50", "color": "black"})
            tx, ty = resolve_text_pos(cfg, 388.5, 40.0)
            if is_goal_scored and not away_scored:
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "home_score",
                    "fontfile": font_path,
                    "text": str(home_base_score),
                    "fontcolor": cfg.get("color", "black"),
                    "fontsize": str(cfg.get("fontsize", 50)),
                    "x": off_x(tx),
                    "y": off_y(ty),
                    "enable": f"lt(t, {round(t_goal_val, 3)})"
                })
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "home_score",
                    "fontfile": font_path,
                    "text": str(home_base_score + 1),
                    "fontcolor": cfg.get("color", "black"),
                    "fontsize": str(cfg.get("fontsize", 50)),
                    "x": off_x(tx),
                    "y": off_y(ty),
                    "enable": f"gte(t, {round(t_goal_val, 3)})"
                })
            else:
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "home_score",
                    "fontfile": font_path,
                    "text": str(home_base_score),
                    "fontcolor": cfg.get("color", "black"),
                    "fontsize": str(cfg.get("fontsize", 50)),
                    "x": off_x(tx),
                    "y": off_y(ty)
                })
            
        if show_score:
            cfg = sb_cfg.get("away_score", {"center_x": 659.0, "center_y": 40.0, "fontsize": "50", "color": "black"})
            tx, ty = resolve_text_pos(cfg, 659.0, 40.0)
            if is_goal_scored and away_scored:
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "away_score",
                    "fontfile": font_path,
                    "text": str(away_base_score),
                    "fontcolor": cfg.get("color", "black"),
                    "fontsize": str(cfg.get("fontsize", 50)),
                    "x": off_x(tx),
                    "y": off_y(ty),
                    "enable": f"lt(t, {round(t_goal_val, 3)})"
                })
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "away_score",
                    "fontfile": font_path,
                    "text": str(away_base_score + 1),
                    "fontcolor": cfg.get("color", "black"),
                    "fontsize": str(cfg.get("fontsize", 50)),
                    "x": off_x(tx),
                    "y": off_y(ty),
                    "enable": f"gte(t, {round(t_goal_val, 3)})"
                })
            else:
                ui_elements.append({
                    "type": "drawtext",
                    "sub_type": "away_score",
                    "fontfile": font_path,
                    "text": str(away_base_score),
                    "fontcolor": cfg.get("color", "black"),
                    "fontsize": str(cfg.get("fontsize", 50)),
                    "x": off_x(tx),
                    "y": off_y(ty)
                })
            
        if flag_a_path and show_flags:
            cfg = sb_cfg.get("away_flag", {"center_x": 659.0, "center_y": 210.0, "size": "180"})
            sb_fsize = int(cfg.get("size", 180))
            w_a, h_a = get_contained_dims(flag_a_path, sb_fsize)
            fx, fy = resolve_flag_pos(cfg, 659.0, 210.0, w_a, h_a, sb_fsize)
            ui_elements.append({"type": "overlay", "src": flag_a_path.as_posix(), "x": off_x(fx), "y": off_y(fy), "scale_w": str(w_a), "scale_h": str(h_a)})
            
        if show_team_names:
            cfg = sb_cfg.get("away_team_text", {"center_x": 659.0, "center_y": 341.0, "fontsize": "26"})
            away_name = str(mc.get("away_team") or render_cfg.get("away_team") or "").replace("_", " ").upper()
            base_sz = int(cfg.get("fontsize", 26))
            fit_sz = get_fitted_fontsize(away_name, font_path, max_w=215, base_fontsize=base_sz)
            tx, ty = resolve_text_pos(cfg, 659.0, 341.0)
            ui_elements.append({"type": "drawtext", "fontfile": font_path, "text": away_name, "fontcolor": away_fg, "fontsize": str(fit_sz), "x": off_x(tx), "y": off_y(ty)})
            
    if overlay_style == "playerboard":
        pb_cfg = resolve_template(load_ui_config("playerboard", base_dir), {"out_w": out_w, "out_h": out_h})
        scale_factor = out_w / float(pb_cfg.get("canvas", {}).get("w", 1365))
        y_offset = int(out_h - (float(pb_cfg.get("canvas", {}).get("h", 768)) * scale_factor))
        
        def sx(val): return int(float(val) * scale_factor)
        def sy(val): return int((float(val) * scale_factor) + y_offset)

        is_away_shooter = _is_away_scorer(render_cfg, render_cfg.get("goal_event") or {})
        shooter_team = mc.get("away_team") if is_away_shooter else mc.get("home_team")
        flag_path = get_flag_path(shooter_team)

        ui_elements.append({
            "type": "overlay",
            "src": (assets_root / "overlay" / "playerboard.png").as_posix(),
            "x": 0,
            "y": y_offset,
            "scale_w": str(out_w),
            "scale_h": "-1"
        })

        if flag_path:
            logo_cfg = pb_cfg.get("mid_club_png", {"x": 451.8, "y": 529.9})
            ui_elements.append({
                "type": "overlay",
                "src": flag_path.as_posix(),
                "x": sx(logo_cfg["x"]) - 80,
                "y": sy(logo_cfg["y"]) - 80,
                "scale_w": "160",
                "scale_h": "-1"
            })

        name_cfg = pb_cfg.get("start_player_name_txt", {"x": 537.1, "y": 512.9})
        ui_elements.append({
            "type": "drawtext",
            "text": pb_cfg.get("player_name", "C. RONALDO"),
            "fontfile": font_path,
            "fontcolor": "white",
            "fontsize": str(int(110 * scale_factor)),
            "x": sx(name_cfg["x"]),
            "y": sy(name_cfg["y"]) - int(55 * scale_factor)
        })

        info_cfg = pb_cfg.get("start_player_info_txt", {"x": 532.0, "y": 560.6})
        ui_elements.append({
            "type": "drawtext",
            "text": pb_cfg.get("player_info", "GOAT"),
            "fontfile": font_path,
            "fontcolor": "white",
            "fontsize": str(int(76 * scale_factor)),
            "x": sx(info_cfg["x"]),
            "y": sy(info_cfg["y"]) - int(38 * scale_factor)
        })

    overlay_data = render_cfg.get("overlay", {})
    info_text = str(overlay_data.get("info_text", ""))
    if info_text and playbook_type != "goal_celebration":
        sb_cfg = resolve_template(load_ui_config("scoreboard", base_dir), {"out_w": out_w, "out_h": out_h})
        cfg = sb_cfg.get("info_text", {"x": f"({out_w}-text_w)/2", "y": "50", "fontsize": "60", "color": "white"})
        ui_elements.append({"type": "drawtext", "fontfile": font_path, "text": info_text, "fontcolor": cfg["color"], "fontsize": str(cfg["fontsize"]), "x": cfg["x"], "y": cfg["y"]})

    # WP E Baustelle 4: Goal Lower-Third Tor-Bauchbinde
    goal_event = render_cfg.get("goal_event")
    if goal_event and goal_event.get("is_goal") and not render_cfg.get("is_replay"):
        if not any(e.get("sub_type") == "goal_lower_third" for e in ui_elements):
            lt_elems = build_goal_lower_third(render_cfg, paths_cfg, assets_root, bg_ctx)
            ui_elements.extend(lt_elems)

    return ui_elements
