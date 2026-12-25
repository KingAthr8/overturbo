import copy
import contextlib
import json
import re
import subprocess
import os
import time
import sys
import shutil
import asyncio
import threading
import sqlite3
import platform
import traceback
import importlib
from pathlib import Path
from typing import Optional, List, Dict, Any, Union

# .env automatisch laden (ELEVENLABS_API_KEY etc.) — override=True damit neue Keys immer greifen
_env_file = Path(__file__).resolve().parent.parent / ".env"
if _env_file.exists():
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(_env_file, override=True)
    except ImportError:
        # Fallback: manuell parsen (immer ueberschreiben)
        for _line in _env_file.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ[_k.strip()] = _v.strip()   # override=True equivalent
    _el_key = os.environ.get("ELEVENLABS_API_KEY", "")
    print(f"[ENV] ELEVENLABS_API_KEY geladen: {'ja (sk_...)' if _el_key.startswith('sk_') else 'FEHLT oder ungueltig'}")

# Default Dual-Cache Face-Mode fuer die Web-App auf 'stylized' setzen (per Env/Request ueberschreibbar)
os.environ.setdefault("OVERTURBO_FACE_MODE", "stylized")


# Ensure API console output is UTF-8 safe on Windows.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

if platform.system() == "Windows":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
from pathlib import Path
from contextlib import AsyncExitStack, asynccontextmanager
from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Pfade zur Engine
BASE_DIR = Path(__file__).resolve().parent.parent
PATHS_JSON = BASE_DIR / "config" / "paths_config.json"

# Engine-Tools importierbar machen
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "engine"))
from api.routes_live_watcher import router as live_watcher_router, shutdown_live_watcher


@asynccontextmanager
async def _app_lifespan(app_instance: FastAPI):
    try:
        yield
    finally:
        await shutdown_live_watcher()


app = FastAPI(title="OverTurbo Render Engine", version="1.0", lifespan=_app_lifespan)
app.include_router(live_watcher_router)
from config.path_resolver import (
    load_paths_config,
    normalize_face_mode,
    resolve_actions_output_dir,
)
from pipeline.playbook_models import AnyPlaybook, PlaybookAdapter
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.core.background import list_background_views, load_background_config
from pipeline.core.common import normalize_view_id
from pipeline.core.director_prefill import (
    build_director_hydration_payload,
    load_sportmonks_fixture_cached,
)
from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook


def get_default_face_mode(override: Optional[str] = None) -> str:
    """Resolves the active Web-App face_mode (explicit override -> OVERTURBO_FACE_MODE -> 'stylized')."""
    raw = override if (override is not None and str(override).strip()) else os.environ.get("OVERTURBO_FACE_MODE", "stylized")
    return normalize_face_mode(raw or "stylized")


def _resolve_ssot_club_json(club_id: str, root: Path = BASE_DIR) -> Optional[Path]:
    """Finds club.json preferring SSOT leagues/**/<club_id>/configs/club.json over config/clubs/<club_id>.json."""
    cid = str(club_id or "").strip()
    if not cid:
        return None
    for cand in sorted(root.glob(f"leagues/**/{cid}/configs/club.json")):
        if cand.is_file():
            return cand
    legacy = root / "config" / "clubs" / f"{cid}.json"
    return legacy if legacy.is_file() else None


def _resolve_ssot_players_dir(club_id: str, root: Path = BASE_DIR) -> Optional[Path]:
    """Finds player config directory preferring SSOT leagues/**/<club_id>/configs/players."""
    cid = str(club_id or "").strip()
    if not cid:
        return None
    for cand in sorted(root.glob(f"leagues/**/{cid}/configs/players")):
        if cand.is_dir():
            return cand
    legacy = root / "config" / "players" / cid
    return legacy if legacy.is_dir() else None


def _effective_kit_for_cache(kit_id: str, action_id: str, player_role: str = "") -> str:
    """Maps GK kit aliases ('home'/'default'/'gk' -> 'gk_home', 'away' -> 'gk_away') matching cmd_action.py."""
    eff = (kit_id or "home").strip()
    is_gk = (
        str(player_role or "").strip().lower() in ("keeper", "goalkeeper", "gk", "tw", "torwart")
        or str(action_id or "").startswith("gk_")
        or str(action_id or "").startswith("bind_gk_")
        or str(action_id or "").startswith("roll_to_sit_")
    )
    if is_gk:
        if eff in ("home", "default", "gk"):
            return "gk_home"
        if eff == "away":
            return "gk_away"
    return eff


def resolve_colab_input_dir(explicit_dir: Optional[str] = None) -> Path:
    """Resolves the Google Drive Colab watcher input directory (OVERTURBO_COLAB_INPUT_DIR -> G:\\Meine Ablage\\Overturbo_Input)."""
    if explicit_dir and str(explicit_dir).strip():
        return Path(str(explicit_dir).strip())
    env_dir = os.environ.get("OVERTURBO_COLAB_INPUT_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for cand in (
        Path(r"G:\Meine Ablage\Overturbo_Input"),
        Path(r"G:\My Drive\Overturbo_Input"),
    ):
        if cand.exists():
            return cand
    return Path(r"G:\Meine Ablage\Overturbo_Input")


def _sanitize_filename_token(raw: Any, default: str = "item") -> str:
    """Sanitizes a single path/filename stem token against traversal and shell/path characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(raw or "").strip()).strip("_")
    return cleaned or default


def _validate_safe_id(raw: Any, field_name: str) -> str:
    """Validates an identifier used in filenames/paths and rejects traversal characters."""
    val = str(raw or "").strip()
    if not val or ".." in val or "/" in val or "\\" in val or not re.fullmatch(r"[A-Za-z0-9_-]+", val):
        raise HTTPException(status_code=400, detail=f"Ungueltiger Wert fuer '{field_name}': {val!r}")
    return val


class SQLiteJobStore:
    """Persistenter Speicher für Job-Zustände (Hebel 1)"""
    def __init__(self, db_path: Path):
        self.db_path = db_path
        # Stelle sicher, dass der Ordner für die Datenbank existiert
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _init_db(self):
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        data TEXT
                    )
                """)

    def __setitem__(self, job_id: str, data: dict):
        with self._lock, contextlib.closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO jobs (id, data) VALUES (?, ?)",
                    (job_id, json.dumps(data))
                )

    def __getitem__(self, job_id: str) -> dict:
        with self._lock, contextlib.closing(self._connect()) as conn:
            cursor = conn.execute("SELECT data FROM jobs WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
            raise KeyError(job_id)

    def __contains__(self, job_id: str) -> bool:
        with self._lock, contextlib.closing(self._connect()) as conn:
            cursor = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,))
            return cursor.fetchone() is not None
            
    def get(self, job_id: str, default=None):
        try:
            return self[job_id]
        except KeyError:
            return default

# SSOT: Lade Pfade einmal beim Startup für Mounts + DB
_startup_cfg = load_paths_config(PATHS_JSON, face_mode=get_default_face_mode())
VIDEOS_DIR = Path(_startup_cfg["videos_output_dir"])
ASSETS_DIR = Path(_startup_cfg["assets_root"])
DB_PATH = Path(_startup_cfg["jobs_root"]) / "job_store.db"
JOB_STORE = SQLiteJobStore(DB_PATH)

# 1. Mount: Statische Dateien ausliefern (damit man die MP4s im Browser ansehen kann)
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
class NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response


STATIC_DIR = BASE_DIR / "api" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", NoCacheStaticFiles(directory=STATIC_DIR), name="static")
app.mount("/videos", StaticFiles(directory=VIDEOS_DIR), name="videos")
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")
app.mount("/output", StaticFiles(directory=OUTPUT_DIR), name="output")


class ActionLockManager:
    """
    Ermöglicht paralleles Rendering, verhindert aber Cache-Konflikte.
    Anstatt die gesamte Pipeline zu sperren, wird nur das Rendern einer
    spezifischen Action (z.B. "ronaldo_idle") kurz gesperrt.
    Andere Jobs, die andere Actions benötigen, können parallel weiterlaufen.
    """
    def __init__(self):
        self._global_lock = asyncio.Lock()
        self._action_locks: dict[str, asyncio.Lock] = {}

    async def get_lock(self, action_key: str) -> asyncio.Lock:
        async with self._global_lock:
            if action_key not in self._action_locks:
                self._action_locks[action_key] = asyncio.Lock()
            return self._action_locks[action_key]

    @asynccontextmanager
    async def acquire_many(self, action_keys: List[str]):
        """Deadlock-free multi-action lock acquisition in deterministic lexical order."""
        unique_sorted = sorted({str(k) for k in action_keys if k})
        async with AsyncExitStack() as stack:
            for key in unique_sorted:
                lock = await self.get_lock(key)
                await stack.enter_async_context(lock)
            yield

# Ersetzt das alte, globale BUILD_LOCK.
# Erlaubt jetzt parallele Verarbeitung auf Job-Ebene.
ACTION_LOCK_MANAGER = ActionLockManager()


# 2. Frontend: HTML-Datei ausliefern
@app.get("/")
async def read_index():
    response = FileResponse(BASE_DIR / "api" / "index.html")
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# ==============================================================================
# 3-Klick-Live-Spotter (/spotter + /api/v1/spotter/*)
# ==============================================================================
from pydantic import BaseModel as _SpotterBaseModel
from typing import Literal as _SpotterLiteral


def _format_player_display_name(pid: str, p_cfg: Dict[str, Any]) -> str:
    explicit = p_cfg.get("display_name") or p_cfg.get("name")
    if explicit:
        return str(explicit)
    return " ".join(part.capitalize() for part in str(pid).replace("-", "_").split("_") if part)


def _collect_spotter_meta(face_mode: Optional[str] = None) -> Dict[str, Any]:
    """
    Dynamically inspects SSOT leagues/ (fallback config/clubs & config/players)
    and the active Dual-Cache actions dir (`assets/actions_stylized` or `assets/actions`)
    to return all rendered Ready-Pool clubs, kits, outfield players, and goalkeepers.
    """
    eff_face_mode = get_default_face_mode(face_mode)
    paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
    actions_root = resolve_actions_output_dir(paths_cfg, face_mode=eff_face_mode)
    clubs_dir = BASE_DIR / "config" / "clubs"
    players_root = BASE_DIR / "config" / "players"

    clubs_out: List[Dict[str, Any]] = []
    if actions_root.is_dir():
        for club_dir in sorted(actions_root.iterdir()):
            if not club_dir.is_dir():
                continue
            club_id = club_dir.name
            club_cfg: Dict[str, Any] = {}
            club_json = _resolve_ssot_club_json(club_id, BASE_DIR) or (clubs_dir / f"{club_id}.json")
            if club_json.is_file():
                try:
                    with club_json.open("r", encoding="utf-8-sig") as fp:
                        club_cfg = json.load(fp)
                except Exception:
                    club_cfg = {}

            roster = club_cfg.get("roster", {}) if isinstance(club_cfg, dict) else {}
            pos_lookup: Dict[str, str] = {}
            for grp, label in (
                ("attackers", "attack"),
                ("midfielders", "midfield"),
                ("defenders", "defense"),
            ):
                for p in roster.get(grp, []) or []:
                    pos_lookup[str(p)] = label

            outfield_map: Dict[str, Dict[str, Any]] = {}
            gk_map: Dict[str, Dict[str, Any]] = {}
            ready_kits: List[str] = []
            ssot_pdir = _resolve_ssot_players_dir(club_id, BASE_DIR)

            for kit_dir in sorted(club_dir.iterdir()):
                if not kit_dir.is_dir() or kit_dir.name == "preview":
                    continue
                kit_name = kit_dir.name
                is_gk_kit = kit_name.startswith("gk")
                kit_has_ready = False

                for player_dir in sorted(kit_dir.iterdir()):
                    if not player_dir.is_dir():
                        continue
                    pid = player_dir.name
                    p_cfg: Dict[str, Any] = {}
                    p_candidates = []
                    if ssot_pdir is not None:
                        p_candidates.append(ssot_pdir / f"{pid}.json")
                    p_candidates.extend([
                        players_root / club_id / f"{pid}.json",
                        players_root / f"{pid}.json",
                    ])
                    for p_candidate in p_candidates:
                        if p_candidate.is_file():
                            try:
                                with p_candidate.open("r", encoding="utf-8-sig") as pf:
                                    p_cfg = json.load(pf)
                            except Exception:
                                p_cfg = {}
                            break

                    if is_gk_kit:
                        if (player_dir / "gk_idle").is_dir():
                            kit_has_ready = True
                            if pid not in gk_map:
                                gk_map[pid] = {
                                    "id": pid,
                                    "name": _format_player_display_name(pid, p_cfg),
                                    "number": p_cfg.get("number"),
                                    "kit": kit_name,
                                }
                    else:
                        if (player_dir / "idle").is_dir() and (player_dir / "fast_run").is_dir():
                            kit_has_ready = True
                            if pid not in outfield_map:
                                outfield_map[pid] = {
                                    "id": pid,
                                    "name": _format_player_display_name(pid, p_cfg),
                                    "number": p_cfg.get("number"),
                                    "kit": kit_name,
                                    "preferred_foot": p_cfg.get("preferred_foot") or p_cfg.get("strong_foot") or "right",
                                    "has_left_foot": (player_dir / "powershot_l").is_dir() and (player_dir / "chip_l").is_dir(),
                                    "position": pos_lookup.get(pid, "field"),
                                }

                if kit_has_ready and kit_name not in ready_kits:
                    ready_kits.append(kit_name)

            if not outfield_map and not gk_map:
                continue

            outfield_kits = [k for k in ready_kits if not k.startswith("gk")]
            gk_kits = [k for k in ready_kits if k.startswith("gk")]
            default_outfield_kit = "home" if "home" in outfield_kits else (outfield_kits[0] if outfield_kits else "away")
            default_gk_kit = "gk_home" if "gk_home" in gk_kits else ("gk" if "gk" in gk_kits else (gk_kits[0] if gk_kits else "gk_away"))

            stadium_colors = club_cfg.get("stadium_colors", {}) if isinstance(club_cfg, dict) else {}
            clubs_out.append({
                "club_id": club_id,
                "display_name": club_cfg.get("display_name") or _format_player_display_name(club_id, {}),
                "primary_color": stadium_colors.get("primary", "#38bdf8"),
                "secondary_color": stadium_colors.get("secondary", "#ffffff"),
                "kits": ready_kits,
                "default_outfield_kit": default_outfield_kit,
                "default_gk_kit": default_gk_kit,
                "outfield_players": sorted(outfield_map.values(), key=lambda x: (x["position"] != "attack", x["name"])),
                "goalkeepers": sorted(gk_map.values(), key=lambda x: x["name"]),
            })

    ready_ids = [c["club_id"] for c in clubs_out]
    if "bayern_muenchen" in ready_ids and "bayer_leverkusen" in ready_ids:
        default_home, default_away = "bayern_muenchen", "bayer_leverkusen"
    else:
        default_home = "vfb_stuttgart" if "vfb_stuttgart" in ready_ids else (ready_ids[0] if ready_ids else "bayern_muenchen")
        default_away = "werder_bremen" if "werder_bremen" in ready_ids else (ready_ids[-1] if ready_ids else "bayer_leverkusen")

    return {
        "status": "ok",
        "face_mode": eff_face_mode,
        "clubs": clubs_out,
        "default_match": {
            "home_team": default_home,
            "away_team": default_away,
        },
    }


class SpotterRenderRequest(_SpotterBaseModel):
    home_team: str = "vfb_stuttgart"
    away_team: str = "werder_bremen"
    attacking_team: Optional[str] = None
    score_home: int = 1
    score_away: int = 0
    minute: str = "67"
    event_type: _SpotterLiteral["shot", "open_play", "freekick", "penalty", "corner", "pass", "tackle"] = "open_play"
    shot_modifier: Optional[str] = None
    body_part: _SpotterLiteral["right_foot", "left_foot", "head", "other"] = "right_foot"
    outcome: _SpotterLiteral["goal", "save", "miss", "post", "woodwork", "blocked", "won"] = "goal"
    shooter_id: Optional[str] = None
    passer_id: Optional[str] = None
    goalkeeper_id: Optional[str] = None
    defender_id: Optional[str] = None
    start_x: float = 84.0
    start_y: float = 48.0
    end_x: Optional[float] = None
    end_y: Optional[float] = None
    target: str = "goal_right_corner"
    view: Optional[str] = "auto"
    aspect_ratio: _SpotterLiteral["9:16", "16:9"] = "9:16"
    brand: Optional[str] = "@OVERTURBO"
    is_deflected: bool = False
    deflect_style: Optional[_SpotterLiteral["body_block", "chest_block", "slide_tackle"]] = None
    is_rebound: bool = False
    initial_shot_outcome: Optional[_SpotterLiteral["gk_block", "miss_post", "rebound"]] = None
    celebration_closeup: bool = True
    celebration_transition: _SpotterLiteral["wipe", "hard_cut"] = "wipe"
    face_mode: Optional[_SpotterLiteral["photo", "stylized"]] = None
    dry_run: bool = False


def _run_spotter_render_sync(req: SpotterRenderRequest) -> Dict[str, Any]:
    from engine.pipeline.core.stage_timer import StageTimer, parse_timing_json

    t0 = time.perf_counter()
    timer = StageTimer()
    t_ingest0 = time.perf_counter()
    eff_face_mode = get_default_face_mode(req.face_mode)
    meta = _collect_spotter_meta(face_mode=eff_face_mode)
    clubs_by_id = {c["club_id"]: c for c in meta.get("clubs", [])}

    home_meta = clubs_by_id.get(req.home_team, {})
    away_meta = clubs_by_id.get(req.away_team, {})
    atk_team = req.attacking_team or req.home_team
    def_team = req.away_team if atk_team == req.home_team else req.home_team
    atk_meta = clubs_by_id.get(atk_team, {})
    def_meta = clubs_by_id.get(def_team, {})

    atk_outfield = [p["id"] for p in atk_meta.get("outfield_players", [])]
    def_outfield = [p["id"] for p in def_meta.get("outfield_players", [])]
    def_gks = [g["id"] for g in def_meta.get("goalkeepers", [])]

    shooter_id = req.shooter_id or (atk_outfield[0] if atk_outfield else "undav")
    passer_id = req.passer_id or (next((p for p in atk_outfield if p != shooter_id), shooter_id))
    goalkeeper_id = req.goalkeeper_id or (def_gks[0] if def_gks else "bredlow")
    defender_id = req.defender_id or (def_outfield[0] if def_outfield else "friedl")

    raw_view = (req.view or "auto").strip().lower()
    if raw_view in ("", "auto", "director"):
        event_view = None
        target_goal_side = "auto"
    elif raw_view in ("front", "front_view", "home_goal_view"):
        event_view = "front_view"
        target_goal_side = "home"
    elif raw_view in ("side", "side_view", "side_view_away", "side_view_home"):
        event_view = "side_view"
        target_goal_side = "away"
    else:
        event_view = req.view
        target_goal_side = "auto"

    mod_lower = (req.shot_modifier or "").strip().lower()
    is_deflected = bool(req.is_deflected or mod_lower == "deflected")
    is_rebound = bool(req.is_rebound or req.initial_shot_outcome or mod_lower in ("rebound_post", "rebound_gk", "rebound_fumble"))
    init_outcome = req.initial_shot_outcome
    if is_rebound and not init_outcome:
        init_outcome = "miss_post" if "post" in mod_lower else "gk_block"

    initial_start_x = None
    initial_start_y = None
    start_x = float(req.start_x)
    start_y = float(req.start_y)
    end_x = float(req.end_x) if req.end_x is not None else None
    end_y = float(req.end_y) if req.end_y is not None else None

    if is_rebound and end_x is not None and end_y is not None:
        initial_start_x = start_x
        initial_start_y = start_y

    home_kit = home_meta.get("default_outfield_kit", "away")
    away_kit = away_meta.get("default_outfield_kit", "away")

    payload = MatchEventPayload(
        event_type=req.event_type,
        coord_system="normalized_100",
        start_x=start_x,
        start_y=start_y,
        end_x=end_x,
        end_y=end_y,
        target=req.target,
        outcome=req.outcome,
        shooter_id=shooter_id,
        passer_id=passer_id,
        goalkeeper_id=goalkeeper_id,
        defender_id=defender_id,
        body_part=req.body_part,
        shot_modifier=req.shot_modifier,
        home_team=req.home_team,
        away_team=req.away_team,
        attacking_team=atk_team,
        defending_team=def_team,
        home_kit=home_kit,
        away_kit=away_kit,
        view=event_view,
        target_goal_side=target_goal_side,
        aspect_ratio=req.aspect_ratio,
        ambient_crowd="full",
        commentary_enabled=False,
        is_deflected=is_deflected,
        deflect_style=req.deflect_style,
        is_rebound=is_rebound,
        initial_shot_outcome=init_outcome,
        initial_start_x=initial_start_x,
        initial_start_y=initial_start_y,
        score_home=req.score_home,
        score_away=req.score_away,
        minute=req.minute,
        creator_brand_tag=(req.brand or "").strip() or None,
        celebration_closeup=bool(req.celebration_closeup),
        celebration_transition=req.celebration_transition,
    )

    pb_dict = convert_match_event_to_playbook(payload, project_root=BASE_DIR)

    # Ensure GK kit matches actually rendered GK kit in Ready-Pool
    home_gk_kit = home_meta.get("default_gk_kit", "gk_away")
    away_gk_kit = away_meta.get("default_gk_kit", "gk_away")
    def_gk_kit = def_meta.get("default_gk_kit", "gk_away")
    pb_dict["home_gk_kit"] = home_gk_kit
    pb_dict["away_gk_kit"] = away_gk_kit
    pb_dict["gk_kit"] = def_gk_kit

    ts_tag = time.strftime("%Y%m%d_%H%M%S")
    uniq_ms = int((time.time() % 1) * 1000)
    safe_shooter = _sanitize_filename_token(shooter_id, "shooter").lower()
    safe_pb = _sanitize_filename_token(pb_dict.get("playbook_type", req.event_type), "spotter").lower()
    safe_ev = f"{safe_pb}_{safe_shooter}"
    stem = f"spotter_{ts_tag}_{uniq_ms:03d}_{safe_ev}"
    pb_dict["out_name"] = stem
    timer.add("ingest", time.perf_counter() - t_ingest0)

    with timer.stage("build"):
        timeline = generate_timeline_from_playbook(pb_dict)
        timeline["out_name"] = stem
        if "render" in timeline and isinstance(timeline["render"], dict):
            timeline["render"]["out_name"] = stem

        paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
        jobs_root = Path(paths_cfg["jobs_root"])
        spotter_out_dir = OUTPUT_DIR / "spotter"
        spotter_out_dir.mkdir(parents=True, exist_ok=True)
        spotter_mp4 = spotter_out_dir / f"{stem}.mp4"
        spotter_png = spotter_out_dir / f"{stem}.png"

        from pipeline.timeline_to_composite import generate_composite_job
        comp_job = generate_composite_job(timeline, paths_cfg)
        comp_job["out_mp4"] = str(spotter_mp4)
        comp_job["face_mode"] = eff_face_mode

        comp_dir = jobs_root / "composite" / "generated"
        comp_dir.mkdir(parents=True, exist_ok=True)
        comp_json_path = comp_dir / f"{stem}_comp.json"
        with comp_json_path.open("w", encoding="utf-8") as cf:
            json.dump(comp_job, cf, indent=2)

    ge = timeline.get("goal_event") or {}
    t_goal = float(ge.get("t_goal", 1.75) or 1.75)
    distance_m = round(float(ge.get("distance_m", 16.0) or 16.0), 1)
    finish_label = str(ge.get("finish_label") or ("TOR" if req.outcome == "goal" else req.outcome.upper()))
    view_used = str((timeline.get("world") or {}).get("view_id") or pb_dict.get("view") or "front_view")
    duration_sec = float(timeline.get("duration_sec") or (timeline.get("render") or {}).get("duration_sec") or 4.5)

    preview_url: Optional[str] = None
    if not req.dry_run:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["OVERTURBO_FACE_MODE"] = eff_face_mode
        env["OVERTURBO_TIMING_PARENT"] = "1"
        cmd = [
            sys.executable,
            str(paths_cfg["worker_composite_layers_py"]),
            "--job",
            str(comp_json_path),
            "--paths",
            str(PATHS_JSON),
        ]
        t_worker0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(BASE_DIR),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        t_worker_dt = time.perf_counter() - t_worker0
        if proc.returncode != 0 or not spotter_mp4.is_file():
            err_tail = (proc.stderr or proc.stdout or "")[-800:]
            raise RuntimeError(f"Compositor failed (exit={proc.returncode}): {err_tail}")

        w_timing = parse_timing_json(proc.stdout or "")
        if w_timing:
            timer.merge_payload(w_timing)
        else:
            timer.add("encode", t_worker_dt)

        # Extract 1 crisp preview PNG near impact
        ffmpeg_exe = str(paths_cfg.get("ffmpeg_exe", "ffmpeg"))
        snap_sec = max(0.3, min(duration_sec - 0.15, t_goal - 0.12))
        with timer.stage("postpass"):
            subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-ss",
                    f"{snap_sec:.3f}",
                    "-i",
                    str(spotter_mp4),
                    "-vframes",
                    "1",
                    str(spotter_png),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if spotter_png.is_file():
            preview_url = f"/output/spotter/{spotter_png.name}"
        timer.finish()
        timer.emit_summary(spec="none")
    else:
        preview_url = f"/output/spotter/{spotter_png.name}"

    render_time_sec = round(time.perf_counter() - t0, 2)
    return {
        "status": "ok",
        "dry_run": req.dry_run,
        "video_url": f"/output/spotter/{spotter_mp4.name}",
        "preview_png_url": preview_url,
        "render_time_sec": render_time_sec,
        "telemetry": {
            "t_goal": round(t_goal, 3),
            "distance_m": distance_m,
            "finish_label": finish_label,
            "view_used": view_used,
            "playbook_type": pb_dict.get("playbook_type"),
            "aspect_ratio": req.aspect_ratio,
            "face_mode": eff_face_mode,
            "celebration_closeup": bool(req.celebration_closeup),
            "celebration_transition": req.celebration_transition,
        },
    }


@app.get("/spotter")
async def live_spotter_ui():
    """Serves the 3-Click Broadcast Live-Spotter UI"""
    response = FileResponse(BASE_DIR / "api" / "spotter.html")
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


@app.get("/api/v1/spotter/meta")
async def get_spotter_meta(face_mode: Optional[str] = None):
    """Returns dynamically discovered Ready-Pool clubs, kits, outfield players, and GKs."""
    return _collect_spotter_meta(face_mode=face_mode)


@app.post("/api/v1/spotter/render")
async def render_spotter_video(req: SpotterRenderRequest):
    """
    Synchronously compiles and renders a 2.5D MP4 highlight via the fast Paket-B
    FFmpeg compositor (worker_composite_layers.py) and returns direct video URL & telemetry.
    """
    try:
        return await asyncio.to_thread(_run_spotter_render_sync, req)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Spotter Render Error: {e}")


async def run_and_stream(
    cmd,
    job_id,
    step_name,
    track_id=None,
    log_file=None,
    face_mode: Optional[str] = None,
    timing_out: Optional[Dict[str, Any]] = None,
):
    """
    Hilfsfunktion: Führt einen Subprozess aus und streamt den Output in Echtzeit.
    Auf Windows nutzen wir einen Thread, um event-loop-internen Subprozess-Support zu vermeiden.
    """
    from engine.pipeline.core.stage_timer import TIMING_JSON_PREFIX, parse_timing_json

    track_id = track_id or job_id
    print(f"   ⚙️ [{job_id}] Starte Prozess: {step_name}...", flush=True)

    ignore_phrases = ["Read blend:", "Blender quit", "Blender 5.", "QStandardPaths:"]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OVERTURBO_FACE_MODE"] = get_default_face_mode(face_mode)
    env["OVERTURBO_TIMING_PARENT"] = "1"
    if not env.get("OVERTURBO_COMPOSITOR", "").strip():
        env["OVERTURBO_COMPOSITOR"] = "cv2"

    def _run_process_sync():
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            bufsize=1,
        )

        while True:
            line_bytes = process.stdout.readline()
            if not line_bytes:
                break
            line_clean = line_bytes.decode('utf-8', errors='replace').strip()

            if log_file:
                with open(log_file, "a", encoding="utf-8") as lf:
                    lf.write(f"[{step_name}] {line_clean}\n")

            if TIMING_JSON_PREFIX in line_clean:
                parsed_t = parse_timing_json(line_clean)
                if parsed_t and timing_out is not None:
                    timing_out.update(parsed_t)
                continue

            if line_clean and not any(phrase in line_clean for phrase in ignore_phrases):
                print(f"      [{step_name}] {line_clean}", flush=True)
                if "⏳ Render-Fortschritt:" in line_clean:
                    JOB_STORE[track_id] = {"status": "processing", "step": line_clean}

        process.wait()
        return process.returncode

    returncode = await asyncio.to_thread(_run_process_sync)
    if returncode != 0:
        raise RuntimeError(f"Prozess '{step_name}' fehlerhaft beendet (Exit {returncode}). Siehe Logs oben.")

def _check_on_demand_action_cached(
    job_data: Dict[str, Any],
    actions_dir: Path,
    base_dir: Path = BASE_DIR,
    force_blender: bool = False,
) -> tuple[bool, str]:
    """
    SSOT pre-flight cache check for on-demand UI action jobs (`run_build_pipeline`).
    Resolves reverse/playback aliases (e.g. `bind_run_to_idle` -> `bind_idle_to_run`)
    via `action_playback.resolve_source_action` and frame trim bounds via
    `action_library.get_action_render_trim` so reverse aliases never trigger Blender.
    Returns `(is_cached, source_action_id)`.
    """
    from engine.pipeline.core.action_library import get_action_render_trim
    from engine.pipeline.core.action_playback import resolve_source_action

    player_id = str(job_data.get("player_id") or "").strip()
    raw_action_id = str(job_data.get("action_id") or "").strip()
    source_action_id = resolve_source_action(raw_action_id)
    views = list(job_data.get("views") or [])

    if force_blender or not (player_id and source_action_id):
        return False, source_action_id

    club_id = str(job_data.get("club_id") or "").strip()
    kit_id = str(job_data.get("kit_id") or "home").strip()
    player_role = str(job_data.get("role") or "").strip()
    if not player_role and club_id and player_id:
        ssot_pdir = _resolve_ssot_players_dir(club_id, base_dir)
        if ssot_pdir and (ssot_pdir / f"{player_id}.json").is_file():
            try:
                _pc = json.loads((ssot_pdir / f"{player_id}.json").read_text(encoding="utf-8-sig"))
                player_role = str(_pc.get("role") or _pc.get("position") or "")
            except Exception:
                pass
    eff_kit = _effective_kit_for_cache(kit_id, source_action_id, player_role=player_role)

    try:
        f_start, f_end = get_action_render_trim(source_action_id, project_root=base_dir)
        expected_min_frames = max(1, int(f_end) - int(f_start) + 1)
    except Exception:
        expected_min_frames = 1

    for v in views:
        cam_found = False
        candidates: List[Path] = []
        if club_id:
            kit_cands = [eff_kit, kit_id]
            if (
                eff_kit.startswith("gk")
                or kit_id.startswith("gk")
                or source_action_id.startswith("gk_")
                or source_action_id.startswith("bind_gk_")
                or source_action_id.startswith("roll_to_sit_")
            ):
                kit_cands.append("gk_home")
            kit_cands.append("home")
            for cand_kit in dict.fromkeys(kit_cands):
                if cand_kit:
                    candidates.append(actions_dir / club_id / cand_kit / player_id / source_action_id / v)
        else:
            candidates.append(actions_dir / player_id / source_action_id / v)

        for check_dir in candidates:
            if check_dir and check_dir.is_dir():
                frame_count = sum(
                    1 for file_p in check_dir.iterdir() if file_p.suffix.lower() in (".png", ".webp")
                )
                if frame_count >= expected_min_frames:
                    cam_found = True
                    break
        if not cam_found:
            return False, source_action_id

    return True, source_action_id


async def run_build_pipeline(
    timeline: dict,
    job_id: str,
    parent_job_id: str = None,
    pb_type: str = "unknown",
    face_mode: Optional[str] = None,
    timing_out: Optional[Dict[str, Any]] = None,
):
    """
    Der eigentliche Worker-Prozess. Wird asynchron im Hintergrund ausgeführt.
    Fängt Fehler sauber ab und aktualisiert den JOB_STORE.
    """
    from engine.pipeline.core.stage_timer import StageTimer

    timer = StageTimer()
    track_id = parent_job_id or job_id
    eff_face_mode = get_default_face_mode(
        face_mode or timeline.get("face_mode") or (timeline.get("render") or {}).get("face_mode")
    )
    
    # ── LOGGING SETUP ──
    debug_dir = BASE_DIR / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = debug_dir / f"{pb_type}_render.log"
    if parent_job_id is None:
        with open(log_file_path, "w", encoding="utf-8") as f_log:
            f_log.write(f"--- START PIPELINE: {pb_type} ({job_id}, face_mode={eff_face_mode}) ---\n")
    try:
        print(f"\n▶️ Starte Render-Pipeline für Job: {job_id} (face_mode={eff_face_mode})")
        JOB_STORE[track_id] = {"status": "processing", "step": f"Initialisiere Job ({eff_face_mode})..."}
        
        # 1. Timeline-JSON speichern
        paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
        jobs_root = Path(paths_cfg["jobs_root"])

        timeline_dir = jobs_root / "timelines" / "generated"
        timeline_dir.mkdir(parents=True, exist_ok=True)
        timeline_path = timeline_dir / f"{job_id}.json"
        
        with open(timeline_path, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2)
            
        # 2. ACTION-JOBS GENERIEREN
        print(f"   ⏳ [{job_id}] Generiere Action-Jobs ({eff_face_mode})...")
        JOB_STORE[track_id] = {"status": "processing", "step": "Generiere Action-Jobs..."}
        action_out = jobs_root / "action" / "generated" / job_id
        action_out.mkdir(parents=True, exist_ok=True)
        for stale_j in action_out.glob("*.json"):
            stale_j.unlink(missing_ok=True)
        
        with timer.stage("build"):
            await run_and_stream([
                sys.executable, str(BASE_DIR / "engine" / "pipeline" / "timeline_to_action.py"),
                "--timeline", str(timeline_path),
                "--paths", str(PATHS_JSON),
                "--out_dir", str(action_out),
                "--face-mode", eff_face_mode,
            ], job_id, "Action-Gen", track_id, log_file_path, face_mode=eff_face_mode)

        # 3. AUTO-RENDER IN BLENDER (Cache Fill)
        blender_exe = paths_cfg["blender_exe"]
        blend_file = paths_cfg["blend_files"]["action"]
        run_job_py = Path(paths_cfg["engine_run_py"])
        scene_map = Path(paths_cfg["scene_map_json"])
        
        actions_dir = resolve_actions_output_dir(paths_cfg, face_mode=eff_face_mode)
        force_blender = os.environ.get("OVERTURBO_FORCE", "0") == "1"
        action_files = list(action_out.glob("*.json"))

        from engine.pipeline.core.action_library import assert_renderable_action

        for i, action_job_path in enumerate(action_files, 1):
            with open(action_job_path, "r", encoding="utf-8") as f:
                job_data = json.load(f)

            player_id = str(job_data.get("player_id") or "").strip()
            action_id = str(job_data.get("action_id") or "").strip()

            # SSOT Cache-Check (löst Reverse-Aliase wie bind_run_to_idle -> bind_idle_to_run auf!)
            is_cached, source_action_id = _check_on_demand_action_cached(
                job_data,
                actions_dir=actions_dir,
                base_dir=BASE_DIR,
                force_blender=force_blender,
            )
            if is_cached:
                alias_note = f" (via source_action='{source_action_id}')" if source_action_id != action_id else ""
                print(
                    f"   ⏩ [{job_id}] Action '{player_id}_{action_id}'{alias_note} "
                    f"({i}/{len(action_files)}) bereits im Cache ({eff_face_mode}) – Blender übersprungen!",
                    flush=True,
                )
                continue

            # Fail-Fast Guard: Reverse-Aliase und archivierte Actions dürfen NIEMALS Blender starten!
            assert_renderable_action(action_id, project_root=BASE_DIR)

            # Eindeutiger Schlüssel für diese spezifische Action (z.B. "ronaldo_idle")
            action_key = f"{player_id}_{source_action_id}"

            # Hole den Lock für DIESE Action. Andere Actions können parallel laufen.
            async with await ACTION_LOCK_MANAGER.get_lock(action_key):
                # TOCTOU-Guard: Cache nach Lock-Erwerb erneut prüfen (falls paralleler Job gerade fertig wurde)
                is_cached_locked, _ = _check_on_demand_action_cached(
                    job_data,
                    actions_dir=actions_dir,
                    base_dir=BASE_DIR,
                    force_blender=force_blender,
                )
                if is_cached_locked:
                    print(f"   ⏩ [{job_id}] Action '{player_id}_{action_id}' ({i}/{len(action_files)}) nach Lock im Cache – Blender übersprungen!", flush=True)
                    continue
                step_msg = f"Blender rendert {action_job_path.stem} ({i}/{len(action_files)})..."
                print(f"   ⏳ [{job_id}] {step_msg}", flush=True)
                JOB_STORE[track_id] = {"status": "processing", "step": step_msg}

                with timer.stage("blender"):
                    await run_and_stream([
                        str(blender_exe), str(blend_file), "--background", "--factory-startup",
                        "--python", str(run_job_py), "--", "--job", str(action_job_path),
                        "--paths", str(PATHS_JSON), "--scene", str(scene_map)
                    ], job_id, f"Blender-{action_job_path.stem}", track_id, log_file_path, face_mode=eff_face_mode)

        # 4. COMPOSITE-JOB GENERIEREN
        print(f"   ⏳ [{job_id}] Berechne Physik & Layer (Resolver, face_mode={eff_face_mode})...")
        JOB_STORE[track_id] = {"status": "processing", "step": "Berechne Physik & Layer (Resolver)..."}
        comp_out = jobs_root / "composite" / "generated" / f"{job_id}_comp.json"
        with timer.stage("build"):
            await run_and_stream([
                sys.executable, str(BASE_DIR / "engine" / "pipeline" / "timeline_to_composite.py"),
                "--timeline", str(timeline_path), "--paths", str(PATHS_JSON),
                "--comp_out", str(comp_out),
                "--face-mode", eff_face_mode,
            ], job_id, "Resolver", track_id, log_file_path, face_mode=eff_face_mode)
            
        # 5. FFmpeg WORKER
        print(f"   ⏳ [{job_id}] Video wird codiert (FFmpeg)...")
        ffmpeg_step_msg = "Video wird codiert (FFmpeg)..."
        JOB_STORE[track_id] = {"status": "processing", "step": ffmpeg_step_msg}
        
        ffmpeg_cmd = [
            sys.executable, str(paths_cfg["worker_composite_layers_py"]),
            "--job", str(comp_out), "--paths", str(PATHS_JSON)
        ]
        
        is_preview = timeline.get("render", {}).get("preview_png", False)
        if is_preview:
            ffmpeg_cmd.append("--preview_png")
            ffmpeg_cmd.extend(["--preview_sec", str(timeline.get("render", {}).get("preview_sec", 0.0))])
            
        worker_timing: Dict[str, Any] = {}
        t_worker0 = time.perf_counter()
        await run_and_stream(
            ffmpeg_cmd, job_id, ffmpeg_step_msg, track_id, log_file_path,
            face_mode=eff_face_mode, timing_out=worker_timing,
        )
        if worker_timing:
            timer.merge_payload(worker_timing)
        else:
            timer.add("encode", time.perf_counter() - t_worker0)
            
        # Extract actual output path from composite job config before cleanup
        out_mp4_path = None
        if comp_out.exists():
            try:
                with open(comp_out, "r", encoding="utf-8") as f:
                    comp_data = json.load(f)
                    out_mp4_path = comp_data.get("out_mp4")
            except Exception:
                pass

        # 6. DOKUMENTATION & AUTO-CLEANUP (Temporäre Dateien in jobs/ entfernen)
        print(f"   🧹 [{job_id}] Bereinige/Verschiebe temporäre Job-Dateien...")
        JOB_STORE[track_id] = {"status": "processing", "step": "Verschiebe Mitbringsel..."}
        try:
            if out_mp4_path:
                match_dir = Path(out_mp4_path).parent
                docs_dir = match_dir / "docs"
                docs_dir.mkdir(parents=True, exist_ok=True)
                
                # Mitbringsel verschieben statt löschen
                if timeline_path.exists():
                    shutil.move(str(timeline_path), str(docs_dir / f"{job_id}_timeline.json"))
                if comp_out.exists():
                    shutil.move(str(comp_out), str(docs_dir / f"{job_id}_composite.json"))
                    
                # FFmpeg Rückstände (.ass Untertitel und .filter_script.txt) in docs verschieben
                ass_path = Path(f"{out_mp4_path}.ass")
                if ass_path.exists():
                    shutil.move(str(ass_path), str(docs_dir / ass_path.name))
                    
                filter_script = Path(f"{out_mp4_path}.filter_script.txt")
                if filter_script.exists():
                    shutil.move(str(filter_script), str(docs_dir / filter_script.name))
                    
                font_file = Path(out_mp4_path).parent / "impact.ttf"
                if font_file.exists():
                    shutil.move(str(font_file), str(docs_dir / font_file.name))
                    
            else:
                # Fallback: Löschen
                if timeline_path.exists():
                    timeline_path.unlink()
                if comp_out.exists():
                    comp_out.unlink()
                    
            if action_out.exists():
                shutil.rmtree(action_out)
        except Exception as cleanup_err:
            print(f"   ⚠️ [{job_id}] Cleanup-Warnung: {cleanup_err}")
            
        # 7. ERFOLG MELDEN
        out_name = timeline.get("render", {}).get("out_name", "output")
        ext = "png" if is_preview else "mp4"
        
        if out_mp4_path:
            out_file_path = Path(out_mp4_path)
            if is_preview:
                out_file_path = out_file_path.with_suffix(".png")
            try:
                # relative path to VIDEOS_DIR for serving static video / preview image
                rel_path = out_file_path.relative_to(VIDEOS_DIR).as_posix()
            except ValueError:
                rel_path = out_file_path.name
        else:
            rel_path = f"{out_name}.{ext}"

        print(f"   ✅ [{job_id}] SUCCESS! {'Vorschau-Bild' if is_preview else 'Video'} gespeichert unter: {rel_path}")
        timer.finish()
        if timing_out is not None:
            timing_out.update(timer.to_payload())
        if not parent_job_id:
            timer.emit_summary(spec="none")
            JOB_STORE[track_id] = {
                "status": "success",
                "video_url": f"/videos/{rel_path}?t={int(time.time())}",
                "face_mode": eff_face_mode,
            }
        else:
            JOB_STORE[track_id] = {
                "status": "processing",
                "step": f"Ansicht fertig: {rel_path}",
                "video_url": f"/videos/{rel_path}",
                "face_mode": eff_face_mode,
            }
        
    except BaseException as e:
        # Fängt nun auch SystemExit, KeyboardInterrupt und asyncio.CancelledError
        print(f"   ❌ [{job_id}] ERROR / ABBRUCH: {str(e) or type(e).__name__}")
        traceback.print_exc()
        JOB_STORE[track_id] = {"status": "error", "detail": f"Fehler/Abbruch: {str(e) or type(e).__name__}"}
        
        if parent_job_id or isinstance(e, (KeyboardInterrupt, asyncio.CancelledError, SystemExit)):
            raise

def resolve_team_cast(playbook_data: dict) -> None:
    ptype = playbook_data.get("playbook_type")
    if ptype not in ("penalty", "freekick"):
        return
        
    atk = playbook_data.get("attacking_team")
    dfn = playbook_data.get("defending_team")
    
    if not atk or not dfn:
        return
        
    def load_club(team_id: str) -> dict:
        club_file = _resolve_ssot_club_json(team_id, BASE_DIR)
        if club_file and club_file.exists():
            with open(club_file, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        return {}
        
    atk_club = load_club(atk)
    dfn_club = load_club(dfn)
    
    atk_roster = atk_club.get("roster", {})
    dfn_roster = dfn_club.get("roster", {})
    
    existing_cast = playbook_data.get("cast", {}) or {}
    atk_squad = atk_club.get("squad", {}) if isinstance(atk_club, dict) else {}
    dfn_squad = dfn_club.get("squad", {}) if isinstance(dfn_club, dict) else {}
    atk_fallback_attackers = list(atk_roster.get("attackers") or atk_squad.get("attack") or atk_roster.get("field_players") or [])
    atk_fallback_mids = list(atk_roster.get("midfielders") or atk_squad.get("midfield") or [])
    atk_captain = atk_roster.get("captain") or atk_club.get("captain")
    default_shooter = (
        atk_roster.get(f"{ptype}_taker")
        or atk_roster.get("penalty_taker" if ptype == "penalty" else "freekick_taker")
        or (atk_fallback_attackers[0] if (ptype == "penalty" and atk_fallback_attackers) else None)
        or (atk_captain if (ptype == "freekick" and atk_captain) else None)
        or (atk_fallback_mids[0] if atk_fallback_mids else None)
        or (atk_fallback_attackers[0] if atk_fallback_attackers else None)
        or f"default_{atk}"
    )
    shooter = existing_cast.get("shooter") or default_shooter
    gk = existing_cast.get("gk") or dfn_roster.get("gk") or dfn_squad.get("gk") or f"default_{dfn}"
    
    # Bestehende Cast-Felder (z.B. 'passer' bei Freekick-Layoff) immer bewahren!
    cast = dict(existing_cast)
    cast["shooter"] = shooter
    cast["gk"] = gk
    
    if ptype == "freekick":
        wall = existing_cast.get("wall")
        if not wall:
            field_players = (
                dfn_roster.get("defenders")
                or dfn_squad.get("defense")
                or dfn_roster.get("field_players")
                or []
            )
            if not field_players:
                field_players = [f"default_{dfn}"] * 4
            import random
            wall = [random.choice(field_players) for _ in range(6)]
        cast["wall"] = wall

        # Striker für Freistoß-Flanken
        striker = existing_cast.get("striker")
        if not striker:
            attackers = atk_roster.get("attackers") or atk_squad.get("attack") or []
            striker = attackers[0] if attackers else (atk_roster.get("striker") or default_shooter)
        cast["striker"] = striker
        
    playbook_data["cast"] = cast

async def run_batch_build_pipeline(
    timelines: list,
    job_id: str,
    pb_type: str = "unknown",
    face_mode: Optional[str] = None,
):
    """Führt mehrere Render-Jobs sequenziell in einem Batch aus."""
    from engine.pipeline.core.stage_timer import StageTimer

    timer = StageTimer()
    try:
        total = len(timelines)
        last_video_url = ""
        video_urls: list[str] = []
        for i, timeline in enumerate(timelines):
            # sub_job_id fAr temporAre Dateien
            sub_job_id = f"{job_id}_{i}"
            view_id = timeline.get("world", {}).get("view_id", str(i))
            
            JOB_STORE[job_id] = {"status": "processing", "step": f"Starte Render {i+1}/{total} ({view_id})..."}
            sub_timing: Dict[str, Any] = {}
            await run_build_pipeline(
                timeline, sub_job_id, parent_job_id=job_id, pb_type=pb_type,
                face_mode=face_mode, timing_out=sub_timing,
            )
            timer.merge_payload(sub_timing)
            if JOB_STORE.get(job_id, {}).get("status") == "error":
                raise RuntimeError(JOB_STORE[job_id].get("detail") or f"Teil-Render {sub_job_id} fehlgeschlagen")
            
            cur_url = JOB_STORE[job_id].get("video_url", "")
            if cur_url:
                last_video_url = cur_url
                if cur_url not in video_urls:
                    video_urls.append(cur_url)
            
        print(f"   . [{job_id}] BATCH SUCCESS! Alle {total} Jobs abgeschlossen.")
        timer.finish()
        timer.emit_summary(spec="none")
        JOB_STORE[job_id] = {
            "status": "success",
            "video_url": last_video_url,
            "video_urls": video_urls,
            "step": f"Alle {total} Ansichten erfolgreich gerendert!"
        }
    except BaseException as e:
        print(f"   . [{job_id}] BATCH ERROR: {e}")
        JOB_STORE[job_id] = {"status": "error", "detail": f"Fehler im Batch: {str(e) or type(e).__name__}"}
        if isinstance(e, (KeyboardInterrupt, asyncio.CancelledError, SystemExit)):
            raise

def build_highlight_stitch_ffmpeg_cmd(
    ffmpeg_exe: str,
    seg1_mp4: str,
    seg2_mp4: str,
    final_mp4: str,
    dur_seg1: float,
    dur_seg2: Optional[float] = None,
    trans_dur: float = 0.20,
    with_audio: bool = True,
) -> List[str]:
    """
    Erzeugt den FFmpeg-Befehl zum Zusammenfuehren von seg1 + seg2 (`side_to_front_replay` -> `*_highlight.mp4`)
    mit normierten 30fps/yuv420p-Streams, 0.20s White-Flash (`fadewhite`) und endlichem Audio-Crossfade.
    """
    d1 = max(0.3, float(dur_seg1 or 5.0))
    d2 = max(0.3, float(dur_seg2 if dur_seg2 is not None else d1))
    td = min(float(trans_dur), max(0.05, d1 - 0.1), max(0.05, d2 - 0.1))
    offset = round(max(0.1, d1 - td), 3)

    cmd = [
        str(ffmpeg_exe), "-y",
        "-i", str(seg1_mp4),
        "-i", str(seg2_mp4),
    ]
    if with_audio:
        fc = (
            f"[0:v]fps=30,format=yuv420p,setsar=1[v0];"
            f"[1:v]fps=30,format=yuv420p,setsar=1[v1];"
            f"[v0][v1]xfade=transition=fadewhite:duration={td:.3f}:offset={offset:.3f},format=yuv420p[v];"
            f"[0:a]atrim=0:{d1:.3f},asetpts=PTS-STARTPTS[a0];"
            f"[1:a]apad=whole_dur={d2:.3f},atrim=0:{d2:.3f},asetpts=PTS-STARTPTS[a1];"
            f"[a0][a1]acrossfade=d={td:.3f}[a]"
        )
        cmd.extend(["-filter_complex", fc, "-map", "[v]", "-map", "[a]"])
    else:
        fc = (
            f"[0:v]fps=30,format=yuv420p,setsar=1[v0];"
            f"[1:v]fps=30,format=yuv420p,setsar=1[v1];"
            f"[v0][v1]xfade=transition=fadewhite:duration={td:.3f}:offset={offset:.3f},format=yuv420p[v]"
        )
        cmd.extend(["-filter_complex", fc, "-map", "[v]"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final_mp4)])
    return cmd


async def run_highlight_pipeline(
    tl_seg1: dict,
    tl_seg2: dict,
    job_id: str,
    base_out_name: str,
    pb_type: str = "unknown",
    face_mode: Optional[str] = None,
):
    """
    WP D: Highlight-Pipeline.
    1. Render Seg 1 (Side Live + Celebration Zoom)
    2. Render Seg 2 (Front Replay Trimmed + REPLAY overlay)
    3. Concatenate via FFmpeg xfade (0.2s fadewhite)
    """
    from engine.pipeline.core.stage_timer import StageTimer

    timer = StageTimer()
    try:
        eff_face_mode = get_default_face_mode(face_mode or tl_seg1.get("face_mode"))
        JOB_STORE[job_id] = {"status": "processing", "step": "Highlight Segment 1/2: Live Side-View..."}
        seg1_job_id = f"{job_id}_seg1"
        t_seg1: Dict[str, Any] = {}
        await run_build_pipeline(
            tl_seg1, seg1_job_id, parent_job_id=job_id, pb_type=pb_type,
            face_mode=eff_face_mode, timing_out=t_seg1,
        )
        timer.merge_payload(t_seg1)
        if JOB_STORE.get(job_id, {}).get("status") == "error":
            raise RuntimeError(JOB_STORE[job_id].get("detail") or "Highlight Segment 1 fehlgeschlagen")

        paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
        videos_out_dir = Path(paths_cfg.get("videos_output_dir", paths_cfg.get("videos_out_dir", BASE_DIR / "output" / "videos")))

        mc = tl_seg1.get("render", {}).get("match_context") or {}
        ht = mc.get("home_team", "")
        at = mc.get("away_team", "")
        match_folder = tl_seg1.get("render", {}).get("match_folder", "") or (f"{ht}_{at}".lower() if ht and at else "")
        target_dir = (videos_out_dir / match_folder) if match_folder else videos_out_dir

        seg1_out_name = tl_seg1.get("render", {}).get("out_name", f"{base_out_name}_seg1")
        seg1_mp4 = target_dir / f"{seg1_out_name}.mp4"

        JOB_STORE[job_id] = {"status": "processing", "step": "Highlight Segment 2/2: Front-View Replay..."}
        seg2_job_id = f"{job_id}_seg2"
        t_seg2: Dict[str, Any] = {}
        await run_build_pipeline(
            tl_seg2, seg2_job_id, parent_job_id=job_id, pb_type=pb_type,
            face_mode=eff_face_mode, timing_out=t_seg2,
        )
        timer.merge_payload(t_seg2, as_stage="replay")
        if JOB_STORE.get(job_id, {}).get("status") == "error":
            raise RuntimeError(JOB_STORE[job_id].get("detail") or "Highlight Segment 2 fehlgeschlagen")

        seg2_out_name = tl_seg2.get("render", {}).get("out_name", f"{base_out_name}_seg2")
        seg2_mp4 = target_dir / f"{seg2_out_name}.mp4"

        JOB_STORE[job_id] = {"status": "processing", "step": "Füge Highlight-Segmente zusammen (0.2s White-Flash)..."}
        final_mp4 = target_dir / f"{base_out_name}_highlight.mp4"

        from worker_composite_layers import _probe_video_duration_sec

        probed_dur1 = _probe_video_duration_sec(str(seg1_mp4)) if seg1_mp4.exists() else None
        probed_dur2 = _probe_video_duration_sec(str(seg2_mp4)) if seg2_mp4.exists() else None
        dur1 = float(probed_dur1 or tl_seg1.get("render", {}).get("duration_sec") or tl_seg1.get("duration_sec") or 5.0)
        dur2 = float(probed_dur2 or tl_seg2.get("render", {}).get("duration_sec") or tl_seg2.get("duration_sec") or 3.5)
        trans_dur = 0.2

        has_audio = (
            bool(tl_seg1.get("audio") or (tl_seg1.get("audio_settings") or {}).get("enabled", True))
            and bool(tl_seg2.get("audio") or (tl_seg2.get("audio_settings") or {}).get("enabled", True))
        )
        ffmpeg_exe = paths_cfg.get("ffmpeg_exe") or paths_cfg.get("ffmpeg") or "ffmpeg"

        # Windows-kompatibel unter Uvicorn SelectorEventLoop (kein asyncio.create_subprocess_exec!)
        with timer.stage("mux"):
            cmd = build_highlight_stitch_ffmpeg_cmd(
                ffmpeg_exe=str(ffmpeg_exe),
                seg1_mp4=str(seg1_mp4),
                seg2_mp4=str(seg2_mp4),
                final_mp4=str(final_mp4),
                dur_seg1=dur1,
                dur_seg2=dur2,
                trans_dur=trans_dur,
                with_audio=has_audio,
            )
            proc = await asyncio.to_thread(
                subprocess.run, cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            if proc.returncode != 0 and has_audio:
                # Fallback falls eines der Segmente keinen Audio-Stream enthaelt
                cmd_no_audio = build_highlight_stitch_ffmpeg_cmd(
                    ffmpeg_exe=str(ffmpeg_exe),
                    seg1_mp4=str(seg1_mp4),
                    seg2_mp4=str(seg2_mp4),
                    final_mp4=str(final_mp4),
                    dur_seg1=dur1,
                    dur_seg2=dur2,
                    trans_dur=trans_dur,
                    with_audio=False,
                )
                proc = await asyncio.to_thread(
                    subprocess.run, cmd_no_audio, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
            if proc.returncode != 0:
                # Fallback: plain concat of both video streams without xfade
                cmd_concat = [
                    str(ffmpeg_exe), "-y",
                    "-i", str(seg1_mp4),
                    "-i", str(seg2_mp4),
                    "-filter_complex", "[0:v]fps=30,format=yuv420p,setsar=1[v0];[1:v]fps=30,format=yuv420p,setsar=1[v1];[v0][v1]concat=n=2:v=1:a=0[v]",
                    "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final_mp4),
                ]
                proc = await asyncio.to_thread(
                    subprocess.run, cmd_concat, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
        if proc.returncode != 0:
            err_txt = (proc.stderr or b"").decode("utf-8", errors="replace")
            print(f"[HIGHLIGHT ERROR] FFmpeg stitch failed: {err_txt}")
            final_mp4 = seg1_mp4

        rel_path = final_mp4.relative_to(VIDEOS_DIR).as_posix() if final_mp4.exists() else final_mp4.name
        timer.finish()
        timer.emit_summary(spec="none")
        JOB_STORE[job_id] = {
            "status": "success",
            "video_url": f"/videos/{rel_path}?t={int(time.time())}",
            "step": "Highlight-Video erfolgreich fertiggestellt!",
            "face_mode": eff_face_mode,
        }
    except BaseException as e:
        traceback.print_exc()
        JOB_STORE[job_id] = {"status": "error", "detail": f"Highlight-Fehler: {str(e) or type(e).__name__}"}
        if isinstance(e, (KeyboardInterrupt, asyncio.CancelledError, SystemExit)):
            raise

async def run_deadball_3act_pipeline(
    tl_act12: dict,
    tl_act3: dict,
    meta: dict,
    job_id: str,
    base_out_name: str,
    pb_type: str = "unknown",
    face_mode: Optional[str] = None,
):
    """
    3-Akt Deadball Broadcast Cut (`front_to_closeup_to_goal_replay`):
    1. Render Akt 1+2 (`front_view` -> Club-Wipe -> `celebration_closeup`)
    2. Render Akt 3 (`goal_review` Torkamera Replay + REPLAY-Badge)
    3. Stitch mit 0.7x Slow-Mo auf Akt 3, 0.2s White-Flash (`fadewhite`) & nahtlosem Audio (`acrossfade`)
    """
    from engine.pipeline.core.stage_timer import StageTimer

    timer = StageTimer(has_parallel=True)
    try:
        from pipeline.core.goal_review_replay import build_3act_stitch_ffmpeg_cmd
        from worker_composite_layers import _probe_video_duration_sec

        eff_face_mode = get_default_face_mode(face_mode or tl_act12.get("face_mode"))
        tl_act12.setdefault("render", {})["is_intermediate"] = True
        tl_act12["render"]["parallel_worker"] = True
        tl_act3.setdefault("render", {})["is_intermediate"] = True
        tl_act3["render"]["parallel_worker"] = True

        JOB_STORE[job_id] = {"status": "processing", "step": "3-Akt Deadball (1-2/3): Akt 1+2 & Akt 3 parallel..."}
        seg12_job_id = f"{job_id}_act12"
        seg3_job_id = f"{job_id}_act3"
        t_act12: Dict[str, Any] = {}
        t_act3: Dict[str, Any] = {}
        await asyncio.gather(
            run_build_pipeline(
                tl_act12, seg12_job_id, parent_job_id=job_id, pb_type=pb_type,
                face_mode=eff_face_mode, timing_out=t_act12,
            ),
            run_build_pipeline(
                tl_act3, seg3_job_id, parent_job_id=job_id, pb_type=pb_type,
                face_mode=eff_face_mode, timing_out=t_act3,
            ),
        )
        timer.merge_payload(t_act12, parallel=True)
        timer.merge_payload(t_act3, parallel=True, as_stage="replay")
        if JOB_STORE.get(job_id, {}).get("status") == "error":
            raise RuntimeError(JOB_STORE[job_id].get("detail") or "3-Akt Segment-Render fehlgeschlagen")

        paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
        videos_out_dir = Path(paths_cfg.get("videos_output_dir", paths_cfg.get("videos_out_dir", BASE_DIR / "output" / "videos")))
        mc = tl_act12.get("render", {}).get("match_context") or {}
        ht = mc.get("home_team", "")
        at = mc.get("away_team", "")
        match_folder = tl_act12.get("render", {}).get("match_folder", "") or (f"{ht}_{at}".lower() if ht and at else "")
        target_dir = (videos_out_dir / match_folder) if match_folder else videos_out_dir

        act12_mp4 = target_dir / f"{tl_act12.get('render', {}).get('out_name', base_out_name + '_act12_director')}.mp4"
        act3_mp4 = target_dir / f"{tl_act3.get('render', {}).get('out_name', base_out_name + '_act3_goal_review')}.mp4"

        dur_act12 = _probe_video_duration_sec(str(act12_mp4)) or float(meta.get("act12_est_dur_sec", 6.5))
        slowmo_speed = float(meta.get("act3_slowmo_speed", 0.55))
        dur_act3_src = _probe_video_duration_sec(str(act3_mp4)) or float(meta.get("act3_src_dur_sec", 2.2))
        dur_act3_out = round(dur_act3_src / max(0.25, slowmo_speed), 3)
        ffmpeg_exe = paths_cfg.get("ffmpeg_exe") or paths_cfg.get("ffmpeg") or "ffmpeg"

        JOB_STORE[job_id] = {
            "status": "processing",
            "step": f"3-Akt Deadball (3/3): {slowmo_speed:.2f}x Slow-Mo + White-Flash Stitch...",
        }
        final_mp4 = target_dir / f"{base_out_name}_3act_goal_replay.mp4"

        def _run_stitch(cmd_args: list[str], label: str):
            print(f"[3ACT STITCH] Starte {label}: {' '.join(cmd_args[:6])} ...", flush=True)
            try:
                res = subprocess.run(
                    cmd_args,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=120,
                )
            except subprocess.TimeoutExpired as exc:
                err_tail = (exc.stderr or b"").decode("utf-8", errors="replace")[-1200:]
                print(f"[3ACT STITCH TIMEOUT] ({label}) nach 120s abgebrochen:\n{err_tail}", flush=True)
                raise RuntimeError(f"FFmpeg Stitch ({label}) Timeout nach 120s") from exc
            if res.returncode != 0:
                err_tail = (res.stderr or b"").decode("utf-8", errors="replace")[-1200:]
                print(f"[3ACT STITCH WARN] ({label}) rc={res.returncode}:\n{err_tail}", flush=True)
            return res

        from pipeline.core.audio_director import apply_3act_master_audio, build_3act_master_audio_plan
        from pipeline.core.commentary_director import build_commentary_track

        video_only_tmp = final_mp4.with_name(f"{final_mp4.stem}.video_only.mp4")
        with timer.stage("stitch"):
            cmd_no_audio = build_3act_stitch_ffmpeg_cmd(
                ffmpeg_exe=str(ffmpeg_exe),
                act12_mp4=str(act12_mp4),
                act3_mp4=str(act3_mp4),
                final_mp4=str(video_only_tmp),
                dur_act12=dur_act12,
                slowmo_speed=slowmo_speed,
                trans_dur=0.20,
                with_audio=False,
                dur_act3_out=dur_act3_out,
            )
            proc = await asyncio.to_thread(_run_stitch, cmd_no_audio, "video_only")
        if proc.returncode != 0:
            if video_only_tmp.exists():
                video_only_tmp.unlink(missing_ok=True)
            err_txt = (proc.stderr or b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"FFmpeg Stitch fehlgeschlagen (rc={proc.returncode}): {err_txt[-800:]}")

        commentary_wav_path = None
        commentary_tmp = final_mp4.with_name(f"{final_mp4.stem}.commentary.wav")
        try:
            tts_prov = os.environ.get("OVERTURBO_TTS_PROVIDER", "none").strip().lower()
            if tts_prov not in ("none", "off", "false", "0", ""):
                ffprobe_exe = paths_cfg.get("ffprobe_exe") or paths_cfg.get("ffprobe") or "ffprobe"
                with timer.stage("tts"):
                    c_res = await asyncio.to_thread(
                        build_commentary_track,
                        tl_act12=tl_act12,
                        total_dur=max(0.5, dur_act12 + dur_act3_out - 0.20),
                        out_wav=commentary_tmp,
                        playbook=tl_act12.get("playbook") or {"playbook_type": pb_type},
                        provider=tts_prov,
                        project_root=BASE_DIR,
                        ffmpeg_exe=str(ffmpeg_exe),
                        ffprobe_exe=str(ffprobe_exe),
                    )
                commentary_wav_path = c_res.get("commentary_wav")
        except Exception as _ce:
            print(f"[CommentaryDirector WARN] Uebersprungen ({_ce}) -> SFX-Only.", flush=True)
            commentary_wav_path = None

        with timer.stage("mux"):
            audio_plan = build_3act_master_audio_plan(
                tl_act12=tl_act12,
                tl_act3=tl_act3,
                meta=meta,
                dur_act12=dur_act12,
                dur_act3_out=dur_act3_out,
                project_root=BASE_DIR,
                trans_dur=0.20,
                commentary_wav=commentary_wav_path,
            )
            audio_proc = await asyncio.to_thread(
                apply_3act_master_audio,
                str(ffmpeg_exe),
                str(video_only_tmp),
                str(final_mp4),
                audio_plan,
            )
            video_only_tmp.unlink(missing_ok=True)
            if commentary_tmp.exists():
                commentary_tmp.unlink(missing_ok=True)
            if audio_proc.returncode != 0:
                err_a = (audio_proc.stderr or b"").decode("utf-8", errors="replace")[-800:]
                print(f"[AudioDirector WARN] Master-Mux fehlgeschlagen, Fallback auf acrossfade:\n{err_a}", flush=True)
                cmd_fb = build_3act_stitch_ffmpeg_cmd(
                    ffmpeg_exe=str(ffmpeg_exe),
                    act12_mp4=str(act12_mp4),
                    act3_mp4=str(act3_mp4),
                    final_mp4=str(final_mp4),
                    dur_act12=dur_act12,
                    slowmo_speed=slowmo_speed,
                    trans_dur=0.20,
                    with_audio=True,
                    dur_act3_out=dur_act3_out,
                )
                proc_fb = await asyncio.to_thread(_run_stitch, cmd_fb, "with_audio_fallback")
                if proc_fb.returncode != 0:
                    err_txt = (proc_fb.stderr or b"").decode("utf-8", errors="replace")
                    raise RuntimeError(f"FFmpeg Stitch fehlgeschlagen (rc={proc_fb.returncode}): {err_txt[-800:]}")

        rel_path = final_mp4.relative_to(VIDEOS_DIR).as_posix() if final_mp4.exists() else final_mp4.name
        timer.finish()
        timer.emit_summary(spec="none")
        JOB_STORE[job_id] = {
            "status": "success",
            "video_url": f"/videos/{rel_path}?t={int(time.time())}",
            "step": "3-Akt Deadball Goal-Replay erfolgreich fertiggestellt!",
            "face_mode": eff_face_mode,
        }
    except BaseException as e:
        traceback.print_exc()
        JOB_STORE[job_id] = {"status": "error", "detail": f"3-Akt-Replay-Fehler: {str(e) or type(e).__name__}"}
        if isinstance(e, (KeyboardInterrupt, asyncio.CancelledError, SystemExit)):
            raise


def resolve_output_stem(base_out_name: str, target_dir: Path, overwrite_existing: bool = False) -> str:
    """Resolve output filename stem without creating _2/_3 duplicates when overwrite_existing=True."""
    stem = _sanitize_filename_token(base_out_name, "output")
    if overwrite_existing:
        stem = re.sub(r"_\d+$", "", stem) or stem
        return stem
    candidate = stem
    idx = 2
    while (target_dir / f"{candidate}.mp4").exists():
        candidate = f"{stem}_{idx}"
        idx += 1
    return candidate


def atomic_replace_file(tmp_path: Path, final_path: Path) -> Path:
    """Atomically replace final_path with tmp_path (never leaves a truncated file on abort)."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(str(tmp_path), str(final_path))
    return final_path


from pydantic import BaseModel as _PydanticBaseModel


class TimelineApplyRequest(_PydanticBaseModel):
    timeline: dict
    out_name: Optional[str] = None
    overwrite_existing: bool = True
    render_now: bool = False
    face_mode: Optional[str] = None


@app.post("/api/v1/timeline/apply")
async def apply_edited_timeline(req: TimelineApplyRequest, bg_tasks: BackgroundTasks):
    """Validate and atomically replace a timeline.json directly (optionally re-rendering it)."""
    tl = req.timeline
    if not isinstance(tl, dict):
        raise HTTPException(status_code=400, detail="Timeline payload must be a JSON object.")
    if not isinstance(tl.get("entities"), list) or not isinstance(tl.get("props"), list) or not isinstance(tl.get("render"), dict):
        raise HTTPException(
            status_code=400,
            detail="Ungültige timeline.json: 'entities' (list), 'props' (list) und 'render' (dict) sind erforderlich.",
        )

    eff_face_mode = get_default_face_mode(req.face_mode or tl.get("render", {}).get("face_mode"))
    paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
    jobs_root = Path(paths_cfg["jobs_root"])
    tl_dir = jobs_root / "timeline" / "generated"
    tl_dir.mkdir(parents=True, exist_ok=True)

    raw_out = req.out_name or tl.get("render", {}).get("out_name") or tl.get("out_name") or "edited_timeline"
    stem = resolve_output_stem(str(raw_out), OUTPUT_DIR, overwrite_existing=bool(req.overwrite_existing))
    tl["out_name"] = stem
    tl["render"]["out_name"] = stem

    final_tl_path = tl_dir / f"{stem}_timeline.json"
    tmp_tl_path = tl_dir / f".{stem}_timeline.{time.time_ns()}.tmp"
    with tmp_tl_path.open("w", encoding="utf-8") as fh:
        json.dump(tl, fh, indent=2, ensure_ascii=False)
    atomic_replace_file(tmp_tl_path, final_tl_path)

    job_id = None
    if req.render_now:
        job_id = f"api_job_{time.time_ns()}_timeline_apply"
        JOB_STORE[job_id] = {"status": "processing", "step": "Geänderte Timeline wird gerendert..."}
        bg_tasks.add_task(run_build_pipeline, tl, job_id, None, "custom", eff_face_mode)

    return {
        "status": "processing" if req.render_now else "applied",
        "job_id": job_id,
        "out_name": stem,
        "timeline_path": str(final_tl_path),
        "overwrite_existing": bool(req.overwrite_existing),
        "render_queued": bool(req.render_now),
    }


@app.post("/api/v1/playbook")
async def build_video_from_playbook(playbook_data: dict, bg_tasks: BackgroundTasks):
    eff_face_mode = get_default_face_mode(playbook_data.get("face_mode"))
    playbook_data["face_mode"] = eff_face_mode
    resolve_team_cast(playbook_data)

    views = playbook_data.get("view") or playbook_data.get("view_id")
    if isinstance(views, str):
        views = [views]
    elif isinstance(views, list):
        pass
    else:
        views = ["front_view"]

    if views == ["all"] or "all" in views:
        views = ["side_view:home", "side_view:away", "front_view:home", "front_view:away"]

    base_out_name = playbook_data.get("out_name", "output")
    _known_suffixes = ["_side_view", "_front_view", "_home_goal_view", "_away_goal_view",
                       "_front_home", "_front_away", "_side_home", "_side_away", "_highlight"]
    for _sfx in _known_suffixes:
        if base_out_name.endswith(_sfx):
            base_out_name = base_out_name[:-len(_sfx)]
            break
    overwrite_existing = bool(playbook_data.get("overwrite_existing", False))
    if overwrite_existing:
        base_out_name = resolve_output_stem(base_out_name, OUTPUT_DIR, overwrite_existing=True)
        playbook_data["out_name"] = base_out_name

    # WP E2: 3-Akt Deadball Broadcast Cut (Front Live -> Club-Wipe Close-Up Jubel -> Goal-Review 0.7x Slow-Mo Replay)
    if "front_to_closeup_to_goal_replay" in views or views == ["front_to_closeup_to_goal_replay"]:
        from pipeline.core.goal_review_replay import build_deadball_3act_timelines
        tl_act12, tl_act3, meta = build_deadball_3act_timelines(
            playbook_data=playbook_data,
            base_out_name=base_out_name,
            eff_face_mode=eff_face_mode,
        )
        job_id = f"api_job_{time.time_ns()}_deadball_3act"
        JOB_STORE[job_id] = {"status": "processing", "step": "3-Akt Deadball + Goal-Replay gestartet..."}
        pb_type = playbook_data.get("playbook_type", playbook_data.get("type", "unknown"))
        bg_tasks.add_task(run_deadball_3act_pipeline, tl_act12, tl_act3, meta, job_id, base_out_name, pb_type, eff_face_mode)
        return {"status": "processing", "job_id": job_id, "face_mode": eff_face_mode, "meta": meta}

    # WP E: Deadball Director Cut Mode (Längere Front Live-Sequenz -> Broadcast Wipe -> Frontal Close-Up Jubel)
    is_deadball_cut = (
        "front_to_closeup_celeb" in views
        or views == ["front_to_closeup_celeb"]
        or "front_to_side_celeb" in views
        or views == ["front_to_side_celeb"]
        or ("side_to_front_replay" in views and playbook_data.get("playbook_type") in ("penalty", "freekick"))
    )
    if is_deadball_cut:
        goal_side = playbook_data.get("goal_side")
        if not goal_side:
            if playbook_data.get("is_away_goal") or "away" in str(views).lower():
                goal_side = "away"
            else:
                goal_side = "home"

        from pipeline.core.celebration_closeup import DEADBALL_CLOSEUP_DURATION_SEC
        from pipeline.core.pitch import resolve_physical_source_view, transform_playbook_between_views
        from pipeline.playbook_to_timeline import generate_timeline_from_playbook

        # Akt 1 + 2 (front_view bis t_goal + 1.50s) + Akt 3 (Paket E1 Broadcast-Wipe -> Frontal Close-Up Jubel 3.5s)
        # Läuft in 1 Single-Pass + schnellem Postpass VOR dem Audio-Mix -> 100% nahtloses Audio & kontinuierliche Uhr!
        src_view = resolve_physical_source_view(playbook_data)
        pb_front = copy.deepcopy(playbook_data)
        pb_front["view"] = src_view
        pb_front["view_id"] = src_view
        pb_front["source_view"] = src_view
        if isinstance(pb_front.get("camera"), dict):
            pb_front["camera"]["view"] = src_view
        if src_view != "front_view":
            pb_front = transform_playbook_between_views(pb_front, "front_view", goal_side)
        pb_front["view"] = f"front_view:{goal_side}"
        pb_front["view_id"] = "front_view"
        if isinstance(pb_front.get("camera"), dict):
            pb_front["camera"]["view"] = "front_view"
        pb_front["goal_side"] = goal_side
        pb_front["is_away_goal"] = (goal_side == "away")
        pb_front["out_name"] = f"{base_out_name}_director_cut"
        pb_front["celebration_closeup"] = True
        pb_front["celebration_transition"] = str(playbook_data.get("celebration_transition") or "wipe")
        pb_front["celebration_cut_offset_sec"] = float(playbook_data.get("celebration_cut_offset_sec") or 1.50)
        pb_front["celebration_closeup_duration_sec"] = float(
            playbook_data.get("celebration_closeup_duration_sec") or DEADBALL_CLOSEUP_DURATION_SEC
        )
        pb_front["use_animated_lower_third"] = True
        pb_front["keep_scorebug_in_closeup"] = True

        tl_director = generate_timeline_from_playbook(pb_front)
        tl_director.setdefault("render", {})
        tl_director["render"]["celebration_closeup"] = True
        tl_director["render"]["celebration_transition"] = pb_front["celebration_transition"]
        tl_director["render"]["celebration_cut_offset_sec"] = pb_front["celebration_cut_offset_sec"]
        tl_director["render"]["celebration_closeup_duration_sec"] = pb_front["celebration_closeup_duration_sec"]
        tl_director["render"]["use_animated_lower_third"] = True
        tl_director["render"]["keep_scorebug_in_closeup"] = True
        tl_director["face_mode"] = eff_face_mode

        job_id = f"api_job_{time.time_ns()}_deadball_cut"
        JOB_STORE[job_id] = {"status": "processing", "step": "Deadball Director Cut (Front ➔ Close-Up Jubel) gestartet..."}
        pb_type = playbook_data.get("playbook_type", playbook_data.get("type", "unknown"))
        bg_tasks.add_task(run_build_pipeline, tl_director, job_id, None, pb_type, eff_face_mode)
        return {"status": "processing", "job_id": job_id, "face_mode": eff_face_mode}

    # WP D: Broadcast Highlight Mode (Side Live + Celebration Zoom -> Front Replay)
    if "side_to_front_replay" in views or views == ["side_to_front_replay"]:
        goal_side = playbook_data.get("goal_side")
        if not goal_side:
            if playbook_data.get("is_away_goal") or "away" in str(views).lower():
                goal_side = "away"
            else:
                goal_side = "home"

        from pipeline.core.pitch import resolve_physical_source_view
        from pipeline.multiview_projection import project_timeline_to_view
        from pipeline.playbook_helpers import trim_timeline_for_replay
        from pipeline.playbook_to_timeline import generate_timeline_from_playbook

        src_view = resolve_physical_source_view(playbook_data)

        # Simulate ONCE on canonical source view, then project 1:1 to Side (Live) & Front (Replay)
        pb_master = copy.deepcopy(playbook_data)
        pb_master["view"] = f"{src_view}:{goal_side}"
        pb_master["view_id"] = src_view
        pb_master["source_view"] = src_view
        if isinstance(pb_master.get("camera"), dict):
            pb_master["camera"]["view"] = src_view
        pb_master["goal_side"] = goal_side
        pb_master["is_away_goal"] = (goal_side == "away")
        pb_master["out_name"] = base_out_name
        tl_master = generate_timeline_from_playbook(pb_master)

        tl_seg1 = project_timeline_to_view(
            tl_master,
            "side_view",
            goal_side=goal_side,
            out_name=f"{base_out_name}_seg1",
        )
        tl_seg2 = project_timeline_to_view(
            tl_master,
            "front_view",
            goal_side=goal_side,
            out_name=f"{base_out_name}_seg2",
        )
        tl_seg2 = trim_timeline_for_replay(tl_seg2)

        job_id = f"api_job_{time.time_ns()}_highlight"
        JOB_STORE[job_id] = {"status": "processing", "step": "Highlight-Flow gestartet..."}
        pb_type = playbook_data.get("playbook_type", playbook_data.get("type", "unknown"))
        tl_seg1["face_mode"] = eff_face_mode
        tl_seg2["face_mode"] = eff_face_mode
        bg_tasks.add_task(run_highlight_pipeline, tl_seg1, tl_seg2, job_id, base_out_name, pb_type, eff_face_mode)
        return {"status": "processing", "job_id": job_id, "face_mode": eff_face_mode}

    _pb_type_l = str(playbook_data.get("playbook_type", playbook_data.get("type", "open_play"))).strip().lower()
    _LINEUP_CLIP_MAP = {
        "home_front": ("home", "front_view"),
        "home_side": ("home", "side_view"),
        "away_front": ("away", "front_view"),
        "away_side": ("away", "side_view"),
    }
    _raw_lineup_clips = playbook_data.get("lineup_clips")
    _lineup_clip_keys = (
        [str(c).strip().lower() for c in _raw_lineup_clips if str(c).strip().lower() in _LINEUP_CLIP_MAP]
        if (_pb_type_l == "lineup" and isinstance(_raw_lineup_clips, list))
        else []
    )

    if _pb_type_l == "lineup" and _lineup_clip_keys:
        from pipeline.playbook_to_timeline import generate_timeline_from_playbook
        timelines = []
        for clip_key in _lineup_clip_keys:
            l_team, v_id = _LINEUP_CLIP_MAP[clip_key]
            single_pb = copy.deepcopy(playbook_data)
            single_pb["view"] = v_id
            single_pb["view_id"] = v_id
            single_pb["lineup_team"] = l_team
            single_pb["goal_side"] = l_team
            single_pb["is_away_goal"] = (l_team == "away")
            single_pb["aspect_ratio"] = "16:9"
            single_pb["out_name"] = f"{base_out_name}_{clip_key}_16x9"
            timeline = generate_timeline_from_playbook(single_pb)
            timeline["face_mode"] = eff_face_mode
            if isinstance(timeline.get("render"), dict):
                timeline["render"]["face_mode"] = eff_face_mode
                timeline["render"]["out_name"] = f"{base_out_name}_{clip_key}_16x9"
                timeline["render"]["aspect_ratio"] = "16:9"
                timeline["render"]["output_width"] = 1920
                timeline["render"]["output_height"] = 1080
                if playbook_data.get("preview_png", False):
                    timeline["render"]["preview_png"] = True
                    explicit_sec = playbook_data.get("preview_sec", 0.0)
                    if explicit_sec and float(explicit_sec) > 0.0:
                        timeline["render"]["preview_sec"] = float(explicit_sec)
            timelines.append(timeline)

        job_id = f"api_job_{time.time_ns()}_lineup_batch"
        if len(timelines) == 1:
            JOB_STORE[job_id] = {"status": "processing", "step": f"Lineup-Clip ({_lineup_clip_keys[0]}) in Warteschlange..."}
            bg_tasks.add_task(run_build_pipeline, timelines[0], job_id, None, "lineup", eff_face_mode)
        else:
            JOB_STORE[job_id] = {"status": "processing", "step": f"{len(timelines)} Lineup-Clips (16:9) in Warteschlange..."}
            bg_tasks.add_task(run_batch_build_pipeline, timelines, job_id, "lineup", eff_face_mode)
        return {"status": "processing", "job_id": job_id, "face_mode": eff_face_mode, "clip_keys": _lineup_clip_keys}

    timelines = []
    _batch_master_tl = None
    _use_multiview_projection = (
        len(views) > 1
        and _pb_type_l == "open_play"
    )

    for v in views:
        # Erstelle ein Kopie des Playbooks für diese spezifische View
        single_pb = dict(playbook_data)
        if ":" in str(v):
            v_id, g_side = str(v).split(":", 1)
        else:
            v_id = v
            g_side = playbook_data.get("goal_side")
            if not g_side:
                if playbook_data.get("is_away_goal") or "away" in str(v).lower():
                    g_side = "away"
                else:
                    g_side = "home"
        single_pb["view"] = v_id
        single_pb["view_id"] = v_id
        single_pb["goal_side"] = g_side
        single_pb["is_away_goal"] = (g_side == "away")
        
        # Übergebe den sauberen Base-Namen (ohne View-Suffix) an den Resolver.
        # init_base_timeline (playbook_helpers.py) hängt _{view_id} an → genau einmal.
        single_pb["out_name"] = base_out_name
        
        try:
            import importlib
            import pipeline.playbook_helpers
            import pipeline.resolvers.penalty_timeline
            import pipeline.resolvers.freekick_timeline
            import pipeline.resolvers.corner_timeline
            import pipeline.resolvers.lineup_timeline
            import pipeline.resolvers.gk_resolver
            import pipeline.resolvers.open_play_resolver
            import pipeline.resolvers.open_play_steps
            import pipeline.physics.player_physics
            import pipeline.core.player_segments
            import pipeline.core.props_resolver
            import pipeline.playbook_to_timeline
            import pipeline.multiview_projection
            importlib.reload(pipeline.physics.player_physics)
            importlib.reload(pipeline.playbook_helpers)
            importlib.reload(pipeline.resolvers.gk_resolver)
            importlib.reload(pipeline.resolvers.penalty_timeline)
            importlib.reload(pipeline.resolvers.freekick_timeline)
            importlib.reload(pipeline.resolvers.corner_timeline)
            importlib.reload(pipeline.resolvers.lineup_timeline)
            importlib.reload(pipeline.resolvers.open_play_resolver)
            importlib.reload(pipeline.resolvers.open_play_steps)
            importlib.reload(pipeline.core.player_segments)
            importlib.reload(pipeline.core.props_resolver)
            importlib.reload(pipeline.playbook_to_timeline)
            importlib.reload(pipeline.multiview_projection)
            from pipeline.playbook_to_timeline import generate_timeline_from_playbook
            from pipeline.multiview_projection import project_timeline_to_view

            if _use_multiview_projection:
                if _batch_master_tl is None:
                    from pipeline.core.pitch import resolve_physical_source_view
                    _src_v = resolve_physical_source_view(playbook_data)
                    _master_pb = copy.deepcopy(playbook_data)
                    _master_pb["view"] = _src_v
                    _master_pb["view_id"] = _src_v
                    _master_pb["goal_side"] = g_side
                    _master_pb["is_away_goal"] = (g_side == "away")
                    _master_pb["out_name"] = base_out_name
                    _batch_master_tl = generate_timeline_from_playbook(_master_pb)
                timeline = project_timeline_to_view(
                    _batch_master_tl,
                    str(v_id),
                    goal_side=str(g_side),
                    out_name=f"{base_out_name}_{v_id}",
                )
            else:
                timeline = generate_timeline_from_playbook(single_pb)
            timeline["face_mode"] = eff_face_mode
            if isinstance(timeline.get("render"), dict):
                timeline["render"]["face_mode"] = eff_face_mode
            # Preview-Flags aus dem Playbook-Request in die Timeline injizieren.
            # run_build_pipeline liest sie aus timeline['render'] und gibt sie an den Worker weiter.
            if playbook_data.get("preview_png", False):
                timeline["render"]["preview_png"] = True
                explicit_sec = playbook_data.get("preview_sec", 0.0)
                if explicit_sec and float(explicit_sec) > 0.0:
                    timeline["render"]["preview_sec"] = float(explicit_sec)
                # Kein expliziter Wert → Worker erkennt preview_sec=0 und berechnet auto.
            timelines.append(timeline)
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=400, detail=f"Playbook Generation Error for view '{v}': {e}")

    job_id = f"api_job_{time.time_ns()}_batch"
    
    pb_type = playbook_data.get("playbook_type", playbook_data.get("type", "unknown"))
    if len(timelines) == 1:
        JOB_STORE[job_id] = {"status": "processing", "step": "Timeline generiert. Job in Warteschlange..."}
        bg_tasks.add_task(run_build_pipeline, timelines[0], job_id, None, pb_type, eff_face_mode)
    else:
        JOB_STORE[job_id] = {"status": "processing", "step": f"{len(timelines)} Timelines generiert. Batch-Job in Warteschlange..."}
        bg_tasks.add_task(run_batch_build_pipeline, timelines, job_id, pb_type, eff_face_mode)
        
    return {"status": "processing", "job_id": job_id, "face_mode": eff_face_mode}

@app.post("/api/v1/build")
async def build_video(timeline: dict, bg_tasks: BackgroundTasks):
    eff_face_mode = get_default_face_mode(timeline.get("face_mode") or (timeline.get("render") or {}).get("face_mode"))
    timeline["face_mode"] = eff_face_mode
    world = timeline.get("world")
    if isinstance(world, dict) and "view_id" in world:
        world["view_id"] = normalize_view_id(world["view_id"])

    job_id = f"api_job_{time.time_ns()}" # time_ns() ist hochauflösend und verhindert Race Conditions
    JOB_STORE[job_id] = {"status": "processing"}
    bg_tasks.add_task(run_build_pipeline, timeline, job_id, None, "custom", eff_face_mode)
    return {"status": "processing", "job_id": job_id, "face_mode": eff_face_mode}


@app.get("/api/v1/colab/status")
async def get_colab_status(input_dir: Optional[str] = None):
    """Prueft, ob das Google-Drive Colab-Input-Verzeichnis gemountet und schreibbar ist."""
    target_dir = resolve_colab_input_dir(input_dir)
    available = target_dir.is_dir()
    queued = len(list(target_dir.glob("*.json"))) if available else 0
    proc_dir = target_dir / "processing"
    processing = len(list(proc_dir.glob("*.json"))) if proc_dir.is_dir() else 0
    return {
        "status": "ok",
        "available": available,
        "input_dir": str(target_dir),
        "face_mode": get_default_face_mode(),
        "queued_files": queued,
        "processing_files": processing,
    }


@app.post("/api/v1/colab/export")
async def export_playbook_to_colab(req: dict):
    """
    Exportiert ein Playbook- oder MatchEvent-JSON atomar nach Google Drive (`Overturbo_Input`),
    damit der Colab-L4-Watcher (`overturbo_factory.ipynb` Fall B) den Video-Render uebernimmt.
    """
    if not isinstance(req, dict):
        raise HTTPException(status_code=400, detail="JSON-Objekt erwartet.")

    target_dir_override = req.get("_colab_input_dir") or req.get("target_dir")
    if target_dir_override is not None:
        raw_td = str(target_dir_override).strip()
        if ".." in Path(raw_td).parts:
            raise HTTPException(status_code=400, detail="Path-Traversal ('..') in target_dir ist nicht erlaubt.")
    custom_filename = req.get("_filename")

    # Payload sauber kopieren und interne Steuerfelder entfernen
    pb_data = {
        k: v
        for k, v in req.items()
        if k not in ("_colab_input_dir", "target_dir", "_filename")
    }
    pb_type = str(pb_data.get("playbook_type") or "").strip()
    ev_type = str(pb_data.get("event_type") or "").strip()
    eff_face_mode = get_default_face_mode(pb_data.get("face_mode"))

    if pb_type == "prerender":
        club_id = str(pb_data.get("club_id") or "").strip()
        raw_players = pb_data.get("player_ids")
        player_ids = [str(p).strip() for p in raw_players if str(p).strip()] if isinstance(raw_players, list) else []
        raw_actions = pb_data.get("action_ids")
        action_ids = [str(a).strip() for a in raw_actions if str(a).strip()] if isinstance(raw_actions, list) else []
        kit_type = str(pb_data.get("kit_type") or "home").strip().lower()
        if kit_type not in ("home", "away", "gk_home", "gk_away"):
            kit_type = "home"

        if not club_id or not player_ids:
            raise HTTPException(
                status_code=400,
                detail="Pre-Render Colab-Export benoetigt 'club_id' und mindestens einen Spieler in 'player_ids'.",
            )
        club_id = _validate_safe_id(club_id, "club_id")
        player_ids = [_validate_safe_id(p, "player_ids") for p in player_ids]
        action_ids = [_validate_safe_id(a, "action_ids") for a in action_ids]

        target_dir = resolve_colab_input_dir(target_dir_override)
        if not target_dir.is_dir():
            if target_dir_override:
                target_dir.mkdir(parents=True, exist_ok=True)
            else:
                raise HTTPException(
                    status_code=503,
                    detail=f"Colab-Input-Ordner nicht erreichbar: {target_dir} (Google Drive gemountet? Alternativ OVERTURBO_COLAB_INPUT_DIR in .env setzen.)",
                )

        from pipeline.core.action_library import normalize_role
        from pipeline.core.common import resolve_action_path
        from pipeline.physics.player_physics import load_player_config

        exported_players: List[str] = []
        exported_actions: List[str] = []
        actions_cfg_dir = BASE_DIR / "config" / "actions"
        ssot_players_dir = _resolve_ssot_players_dir(club_id, BASE_DIR)

        for pid in player_ids:
            ssot_player_path = (ssot_players_dir / f"{pid}.json") if ssot_players_dir else (BASE_DIR / "leagues" / "bundesliga" / club_id / "configs" / "players" / f"{pid}.json")
            if ssot_player_path.is_file():
                p_cfg = json.loads(ssot_player_path.read_text(encoding="utf-8-sig"))
            else:
                p_cfg = dict(load_player_config(pid) or {})

            raw_role = p_cfg.get("role") or p_cfg.get("position")
            is_gk = normalize_role(raw_role) == "gk"
            eff_kit = kit_type
            if is_gk and kit_type in ("home", "away"):
                eff_kit = f"gk_{kit_type}"

            p_cfg["player_id"] = pid
            p_cfg["club_id"] = club_id
            p_cfg["kit_id"] = eff_kit

            dest_p = (target_dir / f"{pid}.json").resolve()
            if target_dir.resolve() not in dest_p.parents:
                raise HTTPException(status_code=400, detail=f"Ungueltiger Zielpfad fuer Spieler '{pid}'.")
            tmp_p = target_dir / f".{pid}.json.tmp"
            try:
                tmp_p.write_text(json.dumps(p_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(str(tmp_p), str(dest_p))
            finally:
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except Exception:
                        pass
            exported_players.append(pid)

        if action_ids:
            from engine.pipeline.core.action_library import (
                NonRenderableActionError,
                assert_renderable_action,
            )

            for aid in action_ids:
                try:
                    assert_renderable_action(aid, project_root=BASE_DIR)
                except NonRenderableActionError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc

            for sub_name in ("actions", "action"):
                (target_dir / sub_name).mkdir(parents=True, exist_ok=True)
            for aid in action_ids:
                a_src = resolve_action_path(actions_cfg_dir, aid)
                if not a_src.is_file():
                    continue
                a_text = a_src.read_text(encoding="utf-8")
                for sub_name in ("actions", "action"):
                    dest_a = target_dir / sub_name / f"{aid}.json"
                    tmp_a = target_dir / sub_name / f".{aid}.json.tmp"
                    try:
                        tmp_a.write_text(a_text, encoding="utf-8")
                        os.replace(str(tmp_a), str(dest_a))
                    finally:
                        if tmp_a.exists():
                            try:
                                tmp_a.unlink()
                            except Exception:
                                pass
                exported_actions.append(aid)

        summary_label = f"{len(exported_players)} Spieler" + (
            f" + {len(exported_actions)} Actions" if exported_actions else ""
        )
        return {
            "status": "ok",
            "mode": "prerender",
            "club_id": club_id,
            "kit_type": kit_type,
            "exported_players": exported_players,
            "exported_actions": exported_actions,
            "filename": summary_label,
            "input_dir": str(target_dir),
            "face_mode": eff_face_mode,
            "playbook_type": "prerender",
        }

    if not pb_type and not ev_type:
        raise HTTPException(
            status_code=400,
            detail="Ungueltiges JSON fuer Colab-Export: weder 'playbook_type' noch 'event_type' gesetzt.",
        )

    pb_data["face_mode"] = eff_face_mode
    if pb_type:
        resolve_team_cast(pb_data)

    target_dir = resolve_colab_input_dir(target_dir_override)
    if not target_dir.is_dir():
        if target_dir_override:
            target_dir.mkdir(parents=True, exist_ok=True)
        else:
            raise HTTPException(
                status_code=503,
                detail=f"Colab-Input-Ordner nicht erreichbar: {target_dir} (Google Drive gemountet? Alternativ OVERTURBO_COLAB_INPUT_DIR in .env setzen.)",
            )

    raw_stem = str(
        custom_filename
        or pb_data.get("out_name")
        or pb_data.get("scenario_id")
        or pb_type
        or ev_type
        or "colab_video"
    ).strip()
    if raw_stem.lower().endswith(".json"):
        raw_stem = raw_stem[:-5]
    safe_stem = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in raw_stem).strip("_") or "colab_video"
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_stem}_{ts}.json"
    dest_path = target_dir / filename
    tmp_path = target_dir / f".{filename}.tmp"

    try:
        tmp_path.write_text(json.dumps(pb_data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp_path), str(dest_path))
    except Exception as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Schreiben nach Colab-Input fehlgeschlagen: {exc}")

    return {
        "status": "ok",
        "filename": filename,
        "file_path": str(dest_path),
        "input_dir": str(target_dir),
        "face_mode": eff_face_mode,
        "playbook_type": pb_type or ev_type,
    }

@app.get("/api/v1/playbooks/schema")
async def get_playbook_schema():
    """
    Gibt das dynamische Pydantic JSON-Schema aller Playbooks zurück.
    Das Frontend kann so automatisch erkennen, welche Playbook-Typen und Parameter verfügbar sind.
    """
    return PlaybookAdapter.json_schema()

@app.get("/api/v1/views")
async def get_background_views():
    try:
        pcfg = load_paths_config(PATHS_JSON)
        return {"views": list_background_views(pcfg)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Laden der Views: {e}")

@app.get("/api/v1/views/{view_id}/anchors")
async def get_view_anchor_config(view_id: str, goal_side: str = "home"):
    try:
        pcfg = load_paths_config(PATHS_JSON)
        norm_view = normalize_view_id(view_id)
        view_cfg = load_background_config(norm_view, pcfg)
        
        # Calculate dynamic matrix using engine logic
        from engine.pipeline.core.pitch import Pitch
        bg_ctx = {
            "view_id": norm_view,
            "original_view_id": view_id,
            "goal_side": goal_side,
            "anchors": view_cfg.get("anchors", {}),
            "canvas": view_cfg.get("canvas", {}),
            "player_projection": view_cfg.get("player_projection"),
            "prop_projection": view_cfg.get("prop_projection"),
            "paths_cfg": pcfg,
        }
        pitch = Pitch(bg_ctx=bg_ctx)
        
        return {
            "view_id": norm_view,
            "goal_side": goal_side,
            "anchor_config": view_cfg,
            "goal_targets": getattr(pitch, "goal_targets", {}),
            "inv_matrix": pitch.inv_matrix.tolist() if hasattr(pitch, 'inv_matrix') else None,
            "matrix": pitch.matrix.tolist() if hasattr(pitch, 'matrix') else None
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fehler beim Laden der Anchors für View '{view_id}': {e}")

@app.get("/api/v1/views/transform_point")
async def api_transform_point(
    x: float,
    y: float,
    from_view: str,
    from_goal_side: str = "home",
    to_view: str = "front_view",
    to_goal_side: str = "home",
):
    """Transforms a screen coordinate between views preserving chirality invariance."""
    from engine.pipeline.core.pitch import transform_point_between_views
    try:
        pcfg = load_paths_config(PATHS_JSON)
        nx, ny = transform_point_between_views(x, y, from_view, from_goal_side, to_view, to_goal_side, paths_cfg=pcfg)
        return {"x": nx, "y": ny}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Point transformation failed: {e}")

@app.post("/api/v1/views/transform_playbook")
async def api_transform_playbook(payload: dict):
    """Transforms an entire playbook dict between views preserving chirality invariance."""
    from engine.pipeline.core.pitch import transform_playbook_between_views
    try:
        pb_data = payload.get("playbook", {})
        to_v = payload.get("to_view", "front_view")
        to_gs = payload.get("to_goal_side", "home")
        pcfg = load_paths_config(PATHS_JSON)
        transformed = transform_playbook_between_views(pb_data, to_v, to_gs, paths_cfg=pcfg)
        return transformed
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Playbook transformation failed: {e}")

@app.post("/api/v1/ingest/match_event")
async def ingest_match_event(payload: MatchEventPayload, generate_timeline: bool = False):
    """
    Headless Live-Data Ingest (Handlungsfeld 4):
    Nimmt standardisierte Match-Event-Daten (Opta, StatsBomb, FotMob) entgegen,
    mappt sie per SSOT event_mapping.json in ein valides OverTurbo-Playbook
    und liefert dieses direkt zurück (oder generiert optional die Timeline).
    """
    try:
        pb_dict = convert_match_event_to_playbook(payload, project_root=BASE_DIR)
        from pipeline.core.director_prefill import (
            _build_canvas_anchors,
            build_sequencer_tracks_from_playbook,
            ensure_distinct_corner_cast,
        )
        ensure_distinct_corner_cast(pb_dict, project_root=BASE_DIR)
        seq_tracks = (
            build_sequencer_tracks_from_playbook(pb_dict)
            if pb_dict.get("playbook_type") == "open_play"
            else {}
        )
        canvas_anchors = _build_canvas_anchors(pb_dict)
        response: Dict[str, Any] = {
            "status": "ok",
            "playbook_type": pb_dict.get("playbook_type"),
            "director_view": normalize_view_id(pb_dict.get("view", "side_view")),
            "replay_suggestion": pb_dict.get("replay_view"),
            "warnings": pb_dict.get("ingest_warnings", []),
            "ingest_warnings": pb_dict.get("ingest_warnings", []),
            "shot_metrics": pb_dict.get("shot_metrics"),
            "playbook": pb_dict,
            "sequencer_tracks": seq_tracks,
            "canvas_anchors": canvas_anchors,
        }
        if generate_timeline:
            tl = generate_timeline_from_playbook(pb_dict)
            response["timeline"] = tl
        return response
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Event Ingest failed: {e}")


@app.get("/api/v1/clubs")
async def get_clubs(face_mode: Optional[str] = None):
    """Returns all available club configs with roster, squad, core_15 and local ready-kit info for UI dropdowns."""
    eff_face_mode = get_default_face_mode(face_mode)
    paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
    actions_root = resolve_actions_output_dir(paths_cfg, face_mode=eff_face_mode)

    clubs_dir = BASE_DIR / "config" / "clubs"
    clubs = {}
    skip = {"all_nations", "referee", "keeper_baby_blue", "keeper_green"}

    # Collect club IDs from both SSOT leagues/** and legacy config/clubs
    club_files_map: Dict[str, Path] = {}
    for f in sorted(clubs_dir.glob("*.json")):
        if f.stem not in skip:
            club_files_map[f.stem] = f
    for lf in sorted(BASE_DIR.glob("leagues/**/configs/club.json")):
        cid = lf.parent.parent.name
        if cid not in skip:
            club_files_map[cid] = lf  # SSOT wins

    for club_id in sorted(club_files_map.keys()):
        f = club_files_map[club_id]
        try:
            with open(f, "r", encoding="utf-8-sig") as fp:
                data = json.load(fp)
            roster = data.get("roster", {})
            squad  = data.get("squad", {})
            
            # Sammle alle Torhüter: aus roster, squad und SSOT/config players
            all_club_gks = []
            for g in (roster.get("match_squad_gk") or roster.get("goalkeepers") or ([roster.get("gk")] if roster.get("gk") else [])):
                if g and g not in all_club_gks:
                    all_club_gks.append(g)
            if squad.get("gk") and squad.get("gk") not in all_club_gks:
                all_club_gks.append(squad.get("gk"))

            # Sammle alle Feldspieler: aus squad (Startelf), roster und SSOT/config players
            all_field_players = []
            core_15_players = []

            # 1. Startelf-Feldspieler aus squad priorisieren
            for sq_pos in ("defense", "midfield", "attack"):
                val = squad.get(sq_pos, [])
                if isinstance(val, list):
                    for p in val:
                        if p and p not in all_field_players and p not in all_club_gks:
                            all_field_players.append(p)

            # 2. Bestehende field_players aus roster
            for fp in roster.get("field_players", []):
                if fp and fp not in all_field_players and fp not in all_club_gks:
                    all_field_players.append(fp)

            # 3. Positionsgruppen aus roster
            for pos_grp in ("defenders", "midfielders", "attackers"):
                for p in roster.get(pos_grp, []):
                    if p and p not in all_field_players and p not in all_club_gks:
                        all_field_players.append(p)

            # 4. Standardschützen & Kapitän
            for taker_key in ("freekick_taker", "penalty_taker", "captain"):
                p = roster.get(taker_key)
                if p and p not in all_field_players and p not in all_club_gks:
                    all_field_players.append(p)

            # 5. Alle Spielerprofile aus SSOT leagues/**/<club>/configs/players (Fallback config/players/<club>) einlesen
            club_pdir = _resolve_ssot_players_dir(club_id, BASE_DIR)
            if club_pdir and club_pdir.exists():
                for pf in sorted(club_pdir.glob("*.json")):
                    try:
                        with open(pf, "r", encoding="utf-8-sig") as pfp:
                            pdata = json.load(pfp)
                        if str(pdata.get("render_tier") or "").strip().lower() == "core_15":
                            core_15_players.append(pf.stem)
                        p_role = str(pdata.get("role") or "").lower()
                        p_pos = str(pdata.get("position") or "").upper()
                        if p_role == "gk" or p_pos in ("GK", "TW", "GOALKEEPER"):
                            if pf.stem not in all_club_gks:
                                all_club_gks.append(pf.stem)
                        else:
                            if pf.stem not in all_field_players and pf.stem not in all_club_gks:
                                all_field_players.append(pf.stem)
                    except Exception:
                        pass

            # 6. Pruefe lokal verfuegbare Kits im aktiven Dual-Cache (assets/actions_stylized)
            local_ready_kits = []
            club_act_dir = actions_root / club_id
            if club_act_dir.is_dir():
                for kdir in sorted(club_act_dir.iterdir()):
                    if kdir.is_dir() and kdir.name != "preview":
                        if any(pdir.is_dir() for pdir in kdir.iterdir()):
                            local_ready_kits.append(kdir.name)

            if not all_field_players:
                all_field_players = [f"default_{club_id}"] * 10

            # Positionsgruppen: roster bevorzugen, sonst SSOT squad (defense/midfield/attack) nutzen!
            gk_set = set(all_club_gks)
            core15_set = set(core_15_players)

            def _dedup_prioritize_core15(raw_list):
                seen_loc = set()
                out_c15, out_rest = [], []
                for item in (raw_list or []):
                    if not item or item in gk_set or item in seen_loc:
                        continue
                    seen_loc.add(item)
                    if item in core15_set:
                        out_c15.append(item)
                    else:
                        out_rest.append(item)
                return out_c15 + out_rest

            eff_defenders = _dedup_prioritize_core15(roster.get("defenders") or squad.get("defense") or [])
            eff_midfielders = _dedup_prioritize_core15(roster.get("midfielders") or squad.get("midfield") or [])
            eff_attackers = _dedup_prioritize_core15(roster.get("attackers") or squad.get("attack") or [])
            eff_field_players = _dedup_prioritize_core15(all_field_players)

            # Echte Spezialisten ableiten (nie sinnlos 'default_<club_id>', wenn echte Spieler existieren!)
            club_captain = roster.get("captain") or data.get("captain")
            eff_penalty_taker = (
                roster.get("penalty_taker")
                or (eff_attackers[0] if eff_attackers else None)
                or (eff_field_players[0] if eff_field_players else f"default_{club_id}")
            )
            eff_freekick_taker = (
                roster.get("freekick_taker")
                or (club_captain if (club_captain and club_captain not in gk_set) else None)
                or (eff_midfielders[0] if eff_midfielders else None)
                or (eff_attackers[0] if eff_attackers else None)
                or (eff_field_players[0] if eff_field_players else f"default_{club_id}")
            )

            clubs[club_id] = {
                "club_id": club_id,
                "label": data.get("display_name", club_id.replace("_", " ").title()),
                "kits": data.get("kits", {}),
                "core_15_players": core_15_players,
                "local_ready_kits": local_ready_kits,
                "roster": {
                    "gk": roster.get("gk") or (all_club_gks[0] if all_club_gks else f"default_{club_id}"),
                    "freekick_taker": eff_freekick_taker,
                    "penalty_taker": eff_penalty_taker,
                    "field_players": eff_field_players,
                    "goalkeepers": all_club_gks,
                    "defenders": eff_defenders,
                    "midfielders": eff_midfielders,
                    "attackers": eff_attackers,
                },
                "squad": squad
            }
        except Exception:
            pass
    return {"clubs": clubs, "face_mode": eff_face_mode}

@app.get("/api/v1/actions")
async def get_actions():
    """Returns all selectable blender actions for UI/pre-rendering (excluding _archived, preview_pose, and reverse aliases)."""
    from engine.pipeline.core.action_library import NON_SELECTABLE_UI_ACTIONS
    from engine.pipeline.core.action_playback import resolve_source_action

    actions_dir = BASE_DIR / "config" / "actions"
    actions = []
    categorized = {}
    if actions_dir.exists():
        for f in sorted(actions_dir.rglob("*.json")):
            if "_archived" in f.parts:
                continue
            stem = f.stem
            if stem in NON_SELECTABLE_UI_ACTIONS:
                continue
            if resolve_source_action(stem) != stem:
                continue
            actions.append(stem)
            category = f.parent.name
            if category not in categorized:
                categorized[category] = []
            categorized[category].append(stem)
            
    return {
        "actions": sorted(list(set(actions))),
        "categorized": categorized
    }

@app.get("/api/v1/action_library/audit")
def get_action_library_audit(
    club_id: Optional[str] = None,
    player_id: Optional[str] = None,
    player_ids: Optional[str] = None,
    kit_type: str = "home",
    role: Optional[str] = None,
    cameras: Optional[str] = None,
    face_mode: Optional[str] = None,
):
    """Prüft den Bereitschaftsgrad der vorgerenderten PNG/WebP-Actions für einen Spieler oder Verein."""
    from pipeline.core.action_library import (
        audit_player_action_library,
        get_actions_for_role,
        get_front_cam_celebrations,
    )
    eff_face_mode = get_default_face_mode(face_mode)
    paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
    root = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent))

    outfield_8cam_count = len(get_actions_for_role("outfield"))
    front_cam_celeb_count = len(get_front_cam_celebrations(project_root=_resolve_manifest_root(root)))
    gk_action_count = len(get_actions_for_role("gk"))
    role_action_counts = {
        "outfield": outfield_8cam_count + front_cam_celeb_count,
        "outfield_8cam": outfield_8cam_count,
        "outfield_front_cam_celebrations": front_cam_celeb_count,
        "gk": gk_action_count,
    }

    target_club = club_id or "werder_bremen"
    cams_list = [c.strip() for c in cameras.split(",") if c.strip()] if cameras else None

    if player_id:
        audit = audit_player_action_library(
            club=target_club,
            kit=kit_type,
            player_id=player_id,
            role=role,
            cameras=cams_list,
            project_root=root,
            face_mode=eff_face_mode,
        )
        total_req = audit.get("total_actions", 0)
        ready = audit.get("ready_actions_count", 0)
        missing = audit.get("missing_actions_count", 0)
        stale = audit.get("stale_actions_count", 0)
        pct = round((ready / total_req * 100.0) if total_req > 0 else 100.0, 1)
        audit["face_mode"] = eff_face_mode
        audit["role_action_counts"] = role_action_counts
        audit["summary"] = {
            "total_required_actions": total_req,
            "ready_actions_count": ready,
            "missing_actions_count": missing,
            "stale_actions_count": stale,
            "completion_percentage": pct,
            "status": "ready" if (missing == 0 and stale == 0) else ("partial" if ready > 0 else "missing")
        }
        return audit

    pids_to_audit = []
    if player_ids:
        pids_to_audit = [p.strip() for p in player_ids.split(",") if p.strip()]
    else:
        club_file = root / "config" / "clubs" / f"{target_club}.json"
        if club_file.exists():
            try:
                with open(club_file, "r", encoding="utf-8") as f:
                    c_data = json.load(f)
                roster = c_data.get("roster", {})
                squad = c_data.get("squad", {})
                gks = roster.get("match_squad_gk") or roster.get("goalkeepers") or ([roster.get("gk")] if roster.get("gk") else [])
                for g in gks:
                    if g and g not in pids_to_audit:
                        pids_to_audit.append(g)
                if squad.get("gk") and squad.get("gk") not in pids_to_audit:
                    pids_to_audit.append(squad.get("gk"))
                for fp in roster.get("field_players", []):
                    if fp and fp not in pids_to_audit:
                        pids_to_audit.append(fp)
                for pos_grp in ("defenders", "midfielders", "attackers"):
                    for p in roster.get(pos_grp, []):
                        if p and p not in pids_to_audit:
                            pids_to_audit.append(p)
                for sq_grp in ("defense", "midfield", "attack"):
                    val = squad.get(sq_grp, [])
                    if isinstance(val, list):
                        for p in val:
                            if p and p not in pids_to_audit:
                                pids_to_audit.append(p)
            except Exception as e:
                print(f"Error reading club roster {club_file}: {e}")

        players_dir = root / "config" / "players" / target_club
        if players_dir.exists():
            for pf in sorted(players_dir.glob("*.json")):
                if pf.stem not in pids_to_audit:
                    pids_to_audit.append(pf.stem)

    if not pids_to_audit:
        players_dir = root / "config" / "players" / target_club
        if not players_dir.exists():
            players_dir = root / "config" / "players"
        pids_to_audit = [pf.stem for pf in sorted(players_dir.glob("*.json"))]

    player_audits = []
    total_req = 0
    total_ready = 0
    total_missing = 0
    total_stale = 0
    total_frames_ready = 0
    total_frames_to_render = 0

    for pid in pids_to_audit:
        try:
            p_audit = audit_player_action_library(
                club=target_club,
                kit=kit_type,
                player_id=pid,
                role=role,
                cameras=cams_list,
                project_root=root,
                face_mode=eff_face_mode,
            )
            t_req = p_audit.get("total_actions", 0)
            r_cnt = p_audit.get("ready_actions_count", 0)
            m_cnt = p_audit.get("missing_actions_count", 0)
            s_cnt = p_audit.get("stale_actions_count", 0)
            p_pct = round((r_cnt / t_req * 100.0) if t_req > 0 else 100.0, 1)
            p_audit["summary"] = {
                "total_required_actions": t_req,
                "ready_actions_count": r_cnt,
                "missing_actions_count": m_cnt,
                "stale_actions_count": s_cnt,
                "completion_percentage": p_pct,
                "status": "ready" if (m_cnt == 0 and s_cnt == 0) else ("partial" if r_cnt > 0 else "missing")
            }
            player_audits.append(p_audit)
            total_req += t_req
            total_ready += r_cnt
            total_missing += m_cnt
            total_stale += s_cnt
            total_frames_ready += p_audit.get("total_frames_ready", 0)
            total_frames_to_render += p_audit.get("total_frames_to_render", 0)
        except Exception as e:
            print(f"Audit warning for {pid}: {e}")

    pct = round((total_ready / total_req * 100.0) if total_req > 0 else 100.0, 1)
    status = "ready" if (total_missing == 0 and total_stale == 0) else ("partial" if total_ready > 0 else "missing")

    return {
        "club_id": target_club,
        "kit_type": kit_type,
        "face_mode": eff_face_mode,
        "role_action_counts": role_action_counts,
        "summary": {
            "total_players": len(player_audits),
            "total_required_actions": total_req,
            "ready_actions_count": total_ready,
            "missing_actions_count": total_missing,
            "stale_actions_count": total_stale,
            "total_frames_ready": total_frames_ready,
            "total_frames_to_render": total_frames_to_render,
            "completion_percentage": pct,
            "status": status
        },
        "players": player_audits
    }

@app.post("/api/v1/optimize_actions")
async def optimize_actions_endpoint(req: dict):
    """
    Batch optimizes rendered action PNG frames to WebP.
    Reduces disk space by 85-96% while maintaining transparent RGBA fidelity.
    """
    club_id = str(req.get("club_id", "")).strip()
    remove_png = bool(req.get("remove_png", False))
    quality = int(req.get("quality", 90))
    lossless = bool(req.get("lossless", False))

    from engine.pipeline.core.action_optimizer import optimize_club_actions

    if not club_id:
        raise HTTPException(status_code=400, detail="club_id ist erforderlich")

    res = optimize_club_actions(
        club_id=club_id,
        remove_png=remove_png,
        quality=quality,
        lossless=lossless
    )
    return {
        "status": "success",
        "club_id": club_id,
        "result": res
    }


def _resolve_manifest_root(project_root: Optional[Path] = None) -> Path:
    cand = project_root or BASE_DIR
    if (cand / "config" / "engine" / "action_library.json").is_file():
        return cand
    return BASE_DIR


def _get_prerender_actions_for_role(role: str, project_root: Optional[Path] = None) -> List[str]:
    """
    Returns renderable SSOT actions for the given role:
      - outfield: 31 8-view actions + 7 CAM_front celebrations (38 total)
      - gk: 22 GK actions
    Excludes preview_pose, archived actions, and reverse/playback aliases.
    """
    from pipeline.core.action_library import (
        NON_SELECTABLE_UI_ACTIONS,
        get_actions_for_role,
        get_archived_action_ids,
        get_front_cam_celebrations,
        normalize_role,
    )
    from pipeline.core.action_playback import resolve_source_action

    root = _resolve_manifest_root(project_root)
    eff_role = normalize_role(role)
    actions = list(get_actions_for_role(eff_role))
    if eff_role == "outfield":
        for fc_act in get_front_cam_celebrations(project_root=root):
            if fc_act not in actions:
                actions.append(fc_act)

    archived_ids = get_archived_action_ids(project_root=root)
    actions_dir = root / "config" / "actions"
    filtered: List[str] = []
    for aid in actions:
        if aid in NON_SELECTABLE_UI_ACTIONS:
            continue
        if resolve_source_action(aid) != aid:
            continue
        if aid in archived_ids:
            has_active = actions_dir.is_dir() and any(
                "_archived" not in p.parts for p in actions_dir.rglob(f"{aid}.json")
            )
            if not has_active:
                continue
        filtered.append(aid)
    return filtered


def _build_views_by_action(
    action_ids: List[str],
    views: List[str],
    project_root: Optional[Path] = None,
) -> Dict[str, List[str]]:
    """Intersects requested views with per-action SSOT views so front_cam_celebrations stay CAM_front only."""
    from pipeline.core.action_library import get_action_views

    root = _resolve_manifest_root(project_root)
    views_by_action: Dict[str, List[str]] = {}
    for aid in action_ids:
        allowed_views = get_action_views(aid, project_root=root)
        matched = [v for v in views if v in allowed_views]
        views_by_action[aid] = matched if matched else (list(allowed_views) if allowed_views else list(views))
    return views_by_action


@app.post("/api/v1/prerender")
async def batch_prerender(req: dict, bg_tasks: BackgroundTasks):
    """
    Spawns a background job to render multiple actions for multiple players.
    Expects JSON body: { "player_ids": ["ducksch", "zetterer"], "action_ids": [...], "views": ["CAM_front"], "club_id": "werder_bremen", "kit_type": "away", "delta": false }
    Filters action_ids strictly per player role (outfield vs gk) and delta status.
    """
    player_ids = req.get("player_ids", [])
    action_ids = req.get("action_ids", [])
    views = req.get("views", [])
    club_id = req.get("club_id", "")
    kit_type = req.get("kit_type", "home")
    eff_face_mode = get_default_face_mode(req.get("face_mode"))
    is_delta = bool(req.get("delta", False))
    # Delta mode strictly respects ready camera folders; force=True only applies on explicit non-delta user request
    is_force = False if is_delta else bool(req.get("force", False))
    
    if not player_ids or not views:
        raise HTTPException(status_code=400, detail="player_ids and views cannot be empty")
    if not is_delta and not action_ids:
        raise HTTPException(status_code=400, detail="action_ids cannot be empty unless delta mode is active")
        
    from pipeline.core.action_library import normalize_role, audit_player_action_library
    from pipeline.physics.player_physics import load_player_config

    paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
    root = Path(paths_cfg.get("project_root", BASE_DIR))

    planned_jobs_by_player: Dict[str, List[str]] = {}
    for pid in player_ids:
        p_cfg = load_player_config(pid) or {}
        raw_role = p_cfg.get("role") or p_cfg.get("position")
        eff_role = normalize_role(raw_role)
        ordered_allowed = _get_prerender_actions_for_role(eff_role, project_root=root)
        allowed_actions = set(ordered_allowed)

        if action_ids:
            candidates = [aid for aid in action_ids if aid in allowed_actions]
        else:
            candidates = list(ordered_allowed)

        if is_delta:
            p_audit = audit_player_action_library(
                club=club_id or p_cfg.get("club_id", "werder_bremen"),
                kit=kit_type,
                player_id=pid,
                role=eff_role,
                cameras=views,
                project_root=root,
                face_mode=eff_face_mode,
            )
            to_render = set(p_audit.get("to_render_actions") or (p_audit.get("missing_actions", []) + p_audit.get("stale_actions", [])))
            player_actions = [aid for aid in candidates if aid in to_render]
        else:
            player_actions = candidates

        planned_jobs_by_player[pid] = player_actions

    all_planned_actions = list(dict.fromkeys(aid for acts in planned_jobs_by_player.values() for aid in acts))
    planned_views_by_action = _build_views_by_action(all_planned_actions, views, project_root=root)
    total_actions = sum(len(acts) for acts in planned_jobs_by_player.values())
    job_id = f"prerender_{int(time.time() * 1000)}"

    if total_actions == 0:
        JOB_STORE[job_id] = {"status": "success", "step": "Alle Actions sind bereits aktuell."}
        return {
            "status": "completed",
            "job_id": job_id,
            "player_jobs": planned_jobs_by_player,
            "views_by_action": planned_views_by_action,
            "total_actions": 0,
            "force": is_force,
            "face_mode": eff_face_mode,
            "message": "Alle Actions sind bereits vorgerendert."
        }

    JOB_STORE[job_id] = {"status": "queued", "step": "Warte auf Start..."}
    bg_tasks.add_task(
        run_prerender_pipeline,
        job_id,
        planned_jobs_by_player,
        views,
        club_id=club_id,
        kit_type=kit_type,
        is_force=is_force,
        face_mode=eff_face_mode,
    )
    return {
        "status": "processing",
        "job_id": job_id,
        "player_jobs": planned_jobs_by_player,
        "views_by_action": planned_views_by_action,
        "total_actions": total_actions,
        "force": is_force,
        "face_mode": eff_face_mode,
        "status_url": f"/api/v1/status/{job_id}"
    }

async def run_prerender_pipeline(
    job_id: str,
    player_data: Any,
    views_or_actions: list,
    views: Optional[Any] = None,
    club_id: str = "",
    kit_type: str = "home",
    is_force: bool = False,
    face_mode: Optional[str] = None,
):
    try:
        eff_face_mode = get_default_face_mode(face_mode)
        if isinstance(player_data, dict) and isinstance(views, str):
            # Backward-compatible support for legacy positional callers:
            # (job_id, player_jobs_dict, views_list, club_id_str, kit_type_str[, is_force_bool])
            legacy_club = views
            if isinstance(kit_type, bool):
                is_force = kit_type
                kit_type = club_id or "away"
            elif club_id in ("home", "away", "gk_home", "gk_away", "third"):
                kit_type = club_id
            club_id = legacy_club
            views = None

        print(
            f"\n🚀 Starte Pre-Render Pipeline für Job: {job_id} "
            f"(Club: {club_id}, Kit: {kit_type}, Face-Mode: {eff_face_mode}, Force: {is_force})"
        )
        JOB_STORE[job_id] = {"status": "processing", "step": "Initialisiere Single-Session Player Batches..."}
        
        paths_cfg = load_paths_config(PATHS_JSON, face_mode=eff_face_mode)
        jobs_root = Path(paths_cfg["jobs_root"])
        action_out = jobs_root / "action" / "generated" / job_id
        action_out.mkdir(parents=True, exist_ok=True)
        for stale_j in action_out.glob("*.json"):
            stale_j.unlink(missing_ok=True)

        from pipeline.physics.player_physics import load_player_config
        from pipeline.core.action_library import normalize_role

        if isinstance(player_data, dict):
            player_jobs = player_data
            actual_views = views_or_actions
            effective_club = club_id
            effective_kit = kit_type
        else:
            legacy_pids = player_data
            legacy_aids = views_or_actions
            actual_views = views if isinstance(views, list) else []
            effective_club = club_id
            effective_kit = kit_type
            player_jobs = {}
            for pid in legacy_pids:
                p_cfg = load_player_config(pid) or {}
                raw_role = p_cfg.get("role") or p_cfg.get("position")
                eff_role = normalize_role(raw_role)
                allowed = set(_get_prerender_actions_for_role(eff_role, project_root=BASE_DIR))
                player_jobs[pid] = [aid for aid in legacy_aids if aid in allowed]

        # 1. Group all requested actions per player into Single-Session Batch JSONs (1 Blender start per player!)
        batch_entries: List[Dict[str, Any]] = []
        for pid, p_actions in player_jobs.items():
            if not p_actions:
                continue
            p_cfg = load_player_config(pid) or {}
            p_club = effective_club or p_cfg.get("club_id", "")
            p_role = normalize_role(p_cfg.get("role") or p_cfg.get("position"))
            allowed_actions = set(_get_prerender_actions_for_role(p_role, project_root=BASE_DIR))

            from engine.pipeline.core.action_library import assert_renderable_action

            valid_actions = []
            for aid in p_actions:
                if aid not in allowed_actions:
                    print(f"Skipping role-incompatible action {aid} for {pid} ({p_role})")
                    continue
                assert_renderable_action(aid, project_root=BASE_DIR)
                valid_actions.append(aid)

            if not valid_actions:
                continue

            is_keeper = (p_role == "gk" or all(a.startswith("gk_") for a in valid_actions))
            if is_keeper:
                target_kit = "gk_away" if effective_kit == "away" else "gk_home"
            else:
                target_kit = "away" if effective_kit == "away" else "home"

            views_by_action = _build_views_by_action(valid_actions, list(actual_views), project_root=BASE_DIR)

            job_cfg = {
                "player_id": pid,
                "action_ids": valid_actions,
                "club_id": p_club,
                "kit_id": target_kit,
                "views": actual_views,
                "views_by_action": views_by_action,
                "face_mode": eff_face_mode,
                "badge_mode": "stylized",
                "force": bool(is_force),
                "image_format": "webp",
            }
            job_path = action_out / f"{pid}_batch.json"
            with open(job_path, "w", encoding="utf-8") as f:
                json.dump(job_cfg, f, indent=2)

            batch_entries.append(
                {
                    "player_id": pid,
                    "action_ids": valid_actions,
                    "job_path": job_path,
                }
            )

        # 2. Render Single-Session Blender batches with Multi-Worker Parallelism
        blender_exe = paths_cfg["blender_exe"]
        blend_file = paths_cfg["blend_files"]["action"]
        run_job_py = Path(paths_cfg["engine_run_py"])
        scene_map = Path(paths_cfg["scene_map_json"])

        total_batches = len(batch_entries)
        max_workers = int(os.environ.get("OVERTURBO_BLENDER_WORKERS", 4))
        concurrency = min(max_workers, total_batches) if total_batches > 0 else 1
        sem = asyncio.Semaphore(concurrency)
        completed_batches = 0
        active_players = set()
        progress_lock = asyncio.Lock()

        print(f"\n⚡ [{job_id}] Aktiviere Multi-Worker-Turbo: {concurrency} parallele Blender-Instanzen!")

        async def _render_player_batch(entry: Dict[str, Any], p_idx: int):
            nonlocal completed_batches
            pid = entry["player_id"]
            p_aids = entry["action_ids"]
            batch_job_path = entry["job_path"]
            lock_keys = [f"{pid}_{aid}" for aid in p_aids]

            async with sem:
                async with progress_lock:
                    active_players.add(pid)
                    active_str = ", ".join(sorted(active_players))
                    step_msg = (
                        f"⏳ Parallel ({len(active_players)} aktiv: {active_str}) | "
                        f"Starte {pid} ({len(p_aids)} Actions, Spieler {p_idx}/{total_batches})..."
                    )
                    print(f"   ▶ [{job_id}] {step_msg}")
                    JOB_STORE[job_id] = {
                        "status": "processing",
                        "step": step_msg,
                        "progress": f"{completed_batches}/{total_batches}",
                    }

                render_ok = False
                try:
                    async with ACTION_LOCK_MANAGER.acquire_many(lock_keys):
                        await run_and_stream(
                            [
                                str(blender_exe),
                                str(blend_file),
                                "--background",
                                "--factory-startup",
                                "--python",
                                str(run_job_py),
                                "--",
                                "--job",
                                str(batch_job_path),
                                "--paths",
                                str(PATHS_JSON),
                                "--scene",
                                str(scene_map),
                            ],
                            job_id,
                            f"Blender-{pid}",
                            face_mode=eff_face_mode,
                        )
                    render_ok = True
                finally:
                    async with progress_lock:
                        active_players.discard(pid)
                        if render_ok:
                            completed_batches += 1
                            active_str = ", ".join(sorted(active_players)) if active_players else "keine"
                            done_msg = (
                                f"✅ {pid} fertig! ({completed_batches}/{total_batches} Spieler fertig) | "
                                f"Aktiv: {active_str}"
                            )
                            print(f"   🎉 [{job_id}] {done_msg}")
                            JOB_STORE[job_id] = {
                                "status": "processing",
                                "step": done_msg,
                                "progress": f"{completed_batches}/{total_batches}",
                            }

        # Alle Spieler parallel über den Semaphore-Pool backen
        await asyncio.gather(*[_render_player_batch(entry, idx) for idx, entry in enumerate(batch_entries, 1)])

        print(f"✅ [{job_id}] Pre-Render vollständig abgeschlossen!")
        JOB_STORE[job_id] = {"status": "success", "step": "Fertig!", "progress": f"{total_batches}/{total_batches}"}
    except Exception as e:
        print(f"❌ [{job_id}] ERROR: {e}")
        import traceback
        traceback.print_exc()
        JOB_STORE[job_id] = {"status": "error", "step": f"Abbruch: {e}"}

@app.get("/api/sportmonks/fixture/{fixture_id}")
async def get_sportmonks_fixture_prefill(
    fixture_id: int,
    source: str = "auto",
    view: str = "front_view",
    aspect_ratio: str = "9:16",
):
    """
    Lädt ein Sportmonks-Fixture (Sample, lokaler Disk-Cache oder Live-API)
    und liefert vorbefüllte Playbooks, Open-Play-Sequencer-Tracks (Canvas-Pixel)
    und Startelf-Lineups für die bestehende Director-UI (`api/index.html`).
    """
    try:
        fixture_data, source_used = load_sportmonks_fixture_cached(
            fixture_id=fixture_id,
            source=source,
            project_root=BASE_DIR,
        )
        return build_director_hydration_payload(
            fixture_data=fixture_data,
            view=view,
            aspect_ratio=aspect_ratio,
            source_used=source_used,
            project_root=BASE_DIR,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sportmonks-Prefill fehlgeschlagen: {e}")


@app.get("/api/v1/status/{job_id}")
async def get_job_status(job_id: str):
    if job_id not in JOB_STORE:
        raise HTTPException(status_code=404, detail="Job nicht gefunden")
    return JOB_STORE[job_id]

@app.websocket("/api/v1/ws/status/{job_id}")
async def websocket_job_status(websocket: WebSocket, job_id: str):
    """
    Echtzeit-Verbindung für das Frontend. Pusht Änderungen des Job-Status 
    aktiv über den Socket, ohne dass der Client pollen muss.
    """
    await websocket.accept()
    try:
        last_status = None
        last_step = None
        while True:
            job_data = JOB_STORE.get(job_id)
            if not job_data:
                await websocket.send_json({"status": "error", "detail": "Job nicht gefunden."})
                break
                
            current_status = job_data.get("status")
            current_step = job_data.get("step")
            if current_status != last_status or current_step != last_step:
                await websocket.send_json(job_data)
                last_status = current_status
                last_step = current_step
                
                if current_status in ["success", "error"]:
                    break # Render-Prozess beendet -> Socket schließen
            
            # Serverseitig schonend warten
            await asyncio.sleep(1)
            
    except WebSocketDisconnect:
        print(f"Client hat die Verbindung für Job {job_id} getrennt.")

if __name__ == "__main__":
    import uvicorn
    # Lässt die API direkt über `python main.py` starten
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True, 
        # Sage dem Reloader, welche Ordner er beobachten soll.
        reload_dirs=[str(BASE_DIR)],
        # CRITICAL: Ignoriere die output/ und jobs/ Ordner. Das Erstellen von Videos
        # und temporären Job-Dateien würde sonst einen ungewollten Neustart der API auslösen,
        # was zu Performance-Verlusten bei Folge-Jobs führt.
        reload_excludes=[
            str(BASE_DIR / "output"), 
            str(BASE_DIR / "jobs"),
            "*.ttf", # Ignoriere alle TrueType-Fonts
            "*.otf"  # Ignoriere alle OpenType-Fonts
        ]
    )