import json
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
import time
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
from config.path_resolver import load_paths_config
from pipeline.playbook_models import AnyPlaybook, PlaybookAdapter
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.core.background import list_background_views, load_background_config
from pipeline.core.common import normalize_view_id
from pipeline.core.director_prefill import (
    build_director_hydration_payload,
    load_sportmonks_fixture_cached,
)
from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook


class SQLiteJobStore:
    """Persistenter Speicher für Job-Zustände (Hebel 1)"""
    def __init__(self, db_path: Path):
        self.db_path = db_path
        # Stelle sicher, dass der Ordner für die Datenbank existiert
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    data TEXT
                )
            """)

    def __setitem__(self, job_id: str, data: dict):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO jobs (id, data) VALUES (?, ?)",
                (job_id, json.dumps(data))
            )

    def __getitem__(self, job_id: str) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT data FROM jobs WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
            raise KeyError(job_id)

    def __contains__(self, job_id: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,))
            return cursor.fetchone() is not None
            
    def get(self, job_id: str, default=None):
        try:
            return self[job_id]
        except KeyError:
            return default

# SSOT: Lade Pfade einmal beim Startup für Mounts + DB
_startup_cfg = load_paths_config(PATHS_JSON)
VIDEOS_DIR = Path(_startup_cfg["videos_output_dir"])
ASSETS_DIR = Path(_startup_cfg["assets_root"])
DB_PATH = Path(_startup_cfg["jobs_root"]) / "job_store.db"
JOB_STORE = SQLiteJobStore(DB_PATH)

# 1. Mount: Statische Dateien ausliefern (damit man die MP4s im Browser ansehen kann)
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = BASE_DIR / "api" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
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


def _collect_spotter_meta() -> Dict[str, Any]:
    """
    Dynamically inspects config/clubs/, config/players/, and assets/actions/
    to return all rendered Ready-Pool clubs, kits, outfield players, and goalkeepers.
    """
    actions_root = BASE_DIR / "assets" / "actions"
    clubs_dir = BASE_DIR / "config" / "clubs"
    players_root = BASE_DIR / "config" / "players"

    clubs_out: List[Dict[str, Any]] = []
    if actions_root.is_dir():
        for club_dir in sorted(actions_root.iterdir()):
            if not club_dir.is_dir():
                continue
            club_id = club_dir.name
            club_cfg: Dict[str, Any] = {}
            club_json = clubs_dir / f"{club_id}.json"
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
                    for p_candidate in (
                        players_root / club_id / f"{pid}.json",
                        players_root / f"{pid}.json",
                    ):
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
            default_gk_kit = "gk" if "gk" in gk_kits else (gk_kits[0] if gk_kits else "gk_away")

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

    default_home = "vfb_stuttgart" if any(c["club_id"] == "vfb_stuttgart" for c in clubs_out) else (clubs_out[0]["club_id"] if clubs_out else "vfb_stuttgart")
    default_away = "werder_bremen" if any(c["club_id"] == "werder_bremen" for c in clubs_out) else (clubs_out[-1]["club_id"] if clubs_out else "werder_bremen")

    return {
        "status": "ok",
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
    dry_run: bool = False


def _run_spotter_render_sync(req: SpotterRenderRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    meta = _collect_spotter_meta()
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
    safe_ev = f"{pb_dict.get('playbook_type', req.event_type)}_{shooter_id}".replace(" ", "_").lower()
    stem = f"spotter_{ts_tag}_{uniq_ms:03d}_{safe_ev}"
    pb_dict["out_name"] = stem

    timeline = generate_timeline_from_playbook(pb_dict)
    timeline["out_name"] = stem
    if "render" in timeline and isinstance(timeline["render"], dict):
        timeline["render"]["out_name"] = stem

    paths_cfg = load_paths_config(PATHS_JSON)
    jobs_root = Path(paths_cfg["jobs_root"])
    spotter_out_dir = OUTPUT_DIR / "spotter"
    spotter_out_dir.mkdir(parents=True, exist_ok=True)
    spotter_mp4 = spotter_out_dir / f"{stem}.mp4"
    spotter_png = spotter_out_dir / f"{stem}.png"

    from pipeline.timeline_to_composite import generate_composite_job
    comp_job = generate_composite_job(timeline, paths_cfg)
    comp_job["out_mp4"] = str(spotter_mp4)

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
        cmd = [
            sys.executable,
            str(paths_cfg["worker_composite_layers_py"]),
            "--job",
            str(comp_json_path),
            "--paths",
            str(PATHS_JSON),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(BASE_DIR),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not spotter_mp4.is_file():
            err_tail = (proc.stderr or proc.stdout or "")[-800:]
            raise RuntimeError(f"Compositor failed (exit={proc.returncode}): {err_tail}")

        # Extract 1 crisp preview PNG near impact
        ffmpeg_exe = str(paths_cfg.get("ffmpeg_exe", "ffmpeg"))
        snap_sec = max(0.3, min(duration_sec - 0.15, t_goal - 0.12))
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
async def get_spotter_meta():
    """Returns dynamically discovered Ready-Pool clubs, kits, outfield players, and GKs."""
    return _collect_spotter_meta()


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


async def run_and_stream(cmd, job_id, step_name, track_id=None, log_file=None):
    """
    Hilfsfunktion: Führt einen Subprozess aus und streamt den Output in Echtzeit.
    Auf Windows nutzen wir einen Thread, um event-loop-internen Subprozess-Support zu vermeiden.
    """
    track_id = track_id or job_id
    print(f"   ⚙️ [{job_id}] Starte Prozess: {step_name}...", flush=True)

    ignore_phrases = ["Read blend:", "Blender quit", "Blender 5.", "QStandardPaths:"]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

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

            if line_clean and not any(phrase in line_clean for phrase in ignore_phrases):
                print(f"      [{step_name}] {line_clean}", flush=True)
                if "⏳ Render-Fortschritt:" in line_clean:
                    JOB_STORE[track_id] = {"status": "processing", "step": line_clean}

        process.wait()
        return process.returncode

    returncode = await asyncio.to_thread(_run_process_sync)
    if returncode != 0:
        raise RuntimeError(f"Prozess '{step_name}' fehlerhaft beendet (Exit {returncode}). Siehe Logs oben.")

async def run_build_pipeline(timeline: dict, job_id: str, parent_job_id: str = None, pb_type: str = "unknown"):
    """
    Der eigentliche Worker-Prozess. Wird asynchron im Hintergrund ausgeführt.
    Fängt Fehler sauber ab und aktualisiert den JOB_STORE.
    """

    track_id = parent_job_id or job_id
    
    # ── LOGGING SETUP ──
    debug_dir = BASE_DIR / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = debug_dir / f"{pb_type}_render.log"
    if parent_job_id is None:
        with open(log_file_path, "w", encoding="utf-8") as f_log:
            f_log.write(f"--- START PIPELINE: {pb_type} ({job_id}) ---\n")
    try:
        print(f"\n▶️ Starte Render-Pipeline für Job: {job_id}")
        JOB_STORE[track_id] = {"status": "processing", "step": "Initialisiere Job..."}
        
        # 1. Timeline-JSON speichern
        paths_cfg = load_paths_config(PATHS_JSON)
        jobs_root = Path(paths_cfg["jobs_root"])

        timeline_dir = jobs_root / "timelines" / "generated"
        timeline_dir.mkdir(parents=True, exist_ok=True)
        timeline_path = timeline_dir / f"{job_id}.json"
        
        with open(timeline_path, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2)
            
        # 2. ACTION-JOBS GENERIEREN
        print(f"   ⏳ [{job_id}] Generiere Action-Jobs...")
        JOB_STORE[track_id] = {"status": "processing", "step": "Generiere Action-Jobs..."}
        action_out = jobs_root / "action" / "generated" / job_id
        action_out.mkdir(parents=True, exist_ok=True)
        
        await run_and_stream([
            sys.executable, str(BASE_DIR / "engine" / "pipeline" / "timeline_to_action.py"),
            "--timeline", str(timeline_path),
            "--paths", str(PATHS_JSON),
            "--out_dir", str(action_out)
        ], job_id, "Action-Gen", track_id, log_file_path)

        # 3. AUTO-RENDER IN BLENDER (Cache Fill)
        blender_exe = paths_cfg["blender_exe"]
        blend_file = paths_cfg["blend_files"]["action"]
        run_job_py = Path(paths_cfg["engine_run_py"])
        scene_map = Path(paths_cfg["scene_map_json"])
        
        actions_dir = Path(paths_cfg.get("actions_output_dir") or paths_cfg.get("actions_assets_dir") or (BASE_DIR / "assets" / "actions"))
        force_blender = os.environ.get("OVERTURBO_FORCE", "0") == "1"
        action_files = list(action_out.glob("*.json"))

        for i, action_job_path in enumerate(action_files, 1):
            with open(action_job_path, "r", encoding="utf-8") as f:
                job_data = json.load(f)
                
            player_id = job_data.get("player_id", "")
            action_id = job_data.get("action_id", "")
            views = job_data.get("views", [])
            
            # Schneller Python Cache-Check: wenn PNGs für ALLE angefragten Views existieren, sparen wir uns den Blender-Startup!
            is_cached = not force_blender and bool(player_id and action_id)
            club_id = (job_data.get("club_id") or "").strip()
            kit_id = (job_data.get("kit_id") or "home").strip()
            if is_cached:
                expected_min_frames = 1
                try:
                    from engine.pipeline.core.common import resolve_action_path
                    act_cfg_path = resolve_action_path(BASE_DIR / "config" / "actions", action_id)
                    with open(act_cfg_path, "r", encoding="utf-8") as af:
                        act_cfg = json.load(af)
                    t_cfg = act_cfg.get("timing", {})
                    expected_min_frames = max(
                        1, int(t_cfg.get("frame_end", 1)) - int(t_cfg.get("frame_start", 1)) + 1
                    )
                except Exception:
                    expected_min_frames = 1

                found_all_views = True
                for v in views:
                    cam_found = False
                    candidates = []
                    if club_id and kit_id:
                        candidates.append(actions_dir / club_id / kit_id / player_id / action_id / v)
                    elif club_id:
                        candidates.append(actions_dir / club_id / "home" / player_id / action_id / v)
                    else:
                        candidates.append(actions_dir / player_id / action_id / v)

                    for check_dir in candidates:
                        if check_dir and check_dir.is_dir():
                            frame_count = sum(
                                1 for file_p in check_dir.iterdir() if file_p.suffix.lower() in (".png", ".webp")
                            )
                            if frame_count >= expected_min_frames:
                                cam_found = True
                                break
                    if not cam_found:
                        found_all_views = False
                        break
                is_cached = found_all_views

            if is_cached:
                print(f"   ⏩ [{job_id}] Action '{player_id}_{action_id}' ({i}/{len(action_files)}) bereits im Cache – Blender übersprungen!", flush=True)
                continue
                
            # Eindeutiger Schlüssel für diese spezifische Action (z.B. "ronaldo_idle")
            action_key = f"{player_id}_{action_id}"
            
            # Hole den Lock für DIESE Action. Andere Actions können parallel laufen.
            async with await ACTION_LOCK_MANAGER.get_lock(action_key):
                step_msg = f"Blender rendert {action_job_path.stem} ({i}/{len(action_files)})..."
                print(f"   ⏳ [{job_id}] {step_msg}", flush=True)
                JOB_STORE[track_id] = {"status": "processing", "step": step_msg}
                
                await run_and_stream([
                    str(blender_exe), str(blend_file), "--background", "--factory-startup",
                    "--python", str(run_job_py), "--", "--job", str(action_job_path), 
                    "--paths", str(PATHS_JSON), "--scene", str(scene_map)
                ], job_id, f"Blender-{action_job_path.stem}", track_id, log_file_path)

        # 4. COMPOSITE-JOB GENERIEREN
        print(f"   ⏳ [{job_id}] Berechne Physik & Layer (Resolver)...")
        JOB_STORE[track_id] = {"status": "processing", "step": "Berechne Physik & Layer (Resolver)..."}
        comp_out = jobs_root / "composite" / "generated" / f"{job_id}_comp.json"
        await run_and_stream([
            sys.executable, str(BASE_DIR / "engine" / "pipeline" / "timeline_to_composite.py"),
            "--timeline", str(timeline_path), "--paths", str(PATHS_JSON),
            "--comp_out", str(comp_out)
        ], job_id, "Resolver", track_id, log_file_path)
            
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
            
        await run_and_stream(ffmpeg_cmd, job_id, ffmpeg_step_msg, track_id, log_file_path)
            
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
        if not parent_job_id:
            JOB_STORE[track_id] = {
                "status": "success",
                "video_url": f"http://localhost:8000/videos/{rel_path}?t={int(time.time())}"
            }
        else:
            JOB_STORE[track_id] = {
                "status": "processing",
                "step": f"Ansicht fertig: {rel_path}",
                "video_url": f"http://localhost:8000/videos/{rel_path}"
            }
        
    except BaseException as e:
        # Fängt nun auch SystemExit, KeyboardInterrupt und asyncio.CancelledError
        print(f"   ❌ [{job_id}] ERROR / ABBRUCH: {str(e) or type(e).__name__}")
        traceback.print_exc()
        JOB_STORE[track_id] = {"status": "error", "detail": f"Fehler/Abbruch: {str(e) or type(e).__name__}"}
        
        if isinstance(e, (KeyboardInterrupt, asyncio.CancelledError, SystemExit)):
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
        club_file = BASE_DIR / "config" / "clubs" / f"{team_id}.json"
        if club_file.exists():
            with open(club_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}
        
    atk_club = load_club(atk)
    dfn_club = load_club(dfn)
    
    atk_roster = atk_club.get("roster", {})
    dfn_roster = dfn_club.get("roster", {})
    
    existing_cast = playbook_data.get("cast", {}) or {}
    shooter = existing_cast.get("shooter") or atk_roster.get(f"{ptype}_taker") or atk_roster.get("freekick_taker") or f"default_{atk}"
    gk = existing_cast.get("gk") or dfn_roster.get("gk") or f"default_{dfn}"
    
    cast = {
        "shooter": shooter,
        "gk": gk
    }
    
    if ptype == "freekick":
        wall = existing_cast.get("wall")
        if not wall:
            field_players = dfn_roster.get("field_players", [])
            if not field_players:
                field_players = [f"default_{dfn}"] * 4
            import random
            wall = [random.choice(field_players) for _ in range(6)]
        cast["wall"] = wall

        # Striker für Freistoß-Flanken
        striker = existing_cast.get("striker")
        if not striker:
            attackers = atk_roster.get("attackers", [])
            striker = attackers[0] if attackers else (atk_roster.get("striker") or f"default_{atk}")
        cast["striker"] = striker
        
    playbook_data["cast"] = cast

async def run_batch_build_pipeline(timelines: list, job_id: str, pb_type: str = "unknown"):
    """Führt mehrere Render-Jobs sequenziell in einem Batch aus."""
    try:
        total = len(timelines)
        last_video_url = ""
        for i, timeline in enumerate(timelines):
            # sub_job_id fAr temporAre Dateien
            sub_job_id = f"{job_id}_{i}"
            view_id = timeline.get("world", {}).get("view_id", str(i))
            
            JOB_STORE[job_id] = {"status": "processing", "step": f"Starte Render {i+1}/{total} ({view_id})..."}
            await run_build_pipeline(timeline, sub_job_id, parent_job_id=job_id, pb_type=pb_type)
            
            last_video_url = JOB_STORE[job_id].get("video_url", last_video_url)
            
        print(f"   . [{job_id}] BATCH SUCCESS! Alle {total} Jobs abgeschlossen.")
        JOB_STORE[job_id] = {
            "status": "success",
            "video_url": last_video_url,
            "step": f"Alle {total} Ansichten erfolgreich gerendert!"
        }
    except Exception as e:
        print(f"   . [{job_id}] BATCH ERROR: {e}")
        JOB_STORE[job_id] = {"status": "error", "detail": f"Fehler im Batch: {str(e)}"}

async def run_highlight_pipeline(
    tl_seg1: dict,
    tl_seg2: dict,
    job_id: str,
    base_out_name: str,
    pb_type: str = "unknown"
):
    """
    WP D: Highlight-Pipeline.
    1. Render Seg 1 (Side Live + Celebration Zoom)
    2. Render Seg 2 (Front Replay Trimmed + REPLAY overlay)
    3. Concatenate via FFmpeg xfade (0.2s fadewhite)
    """
    try:
        JOB_STORE[job_id] = {"status": "processing", "step": "Highlight Segment 1/2: Live Side-View..."}
        seg1_job_id = f"{job_id}_seg1"
        await run_build_pipeline(tl_seg1, seg1_job_id, parent_job_id=job_id, pb_type=pb_type)

        paths_cfg = load_paths_config(PATHS_JSON)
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
        await run_build_pipeline(tl_seg2, seg2_job_id, parent_job_id=job_id, pb_type=pb_type)

        seg2_out_name = tl_seg2.get("render", {}).get("out_name", f"{base_out_name}_seg2")
        seg2_mp4 = target_dir / f"{seg2_out_name}.mp4"

        JOB_STORE[job_id] = {"status": "processing", "step": "Füge Highlight-Segmente zusammen (0.2s White-Flash)..."}
        final_mp4 = target_dir / f"{base_out_name}_highlight.mp4"

        dur1 = float(tl_seg1.get("render", {}).get("duration_sec", 5.0))
        trans_dur = 0.2
        offset = max(0.1, round(dur1 - trans_dur, 3))

        has_audio = bool(tl_seg1.get("audio")) or bool(tl_seg2.get("audio"))
        ffmpeg_exe = paths_cfg.get("ffmpeg_exe", "ffmpeg")

        cmd = [
            str(ffmpeg_exe), "-y",
            "-i", str(seg1_mp4),
            "-i", str(seg2_mp4),
        ]
        if has_audio:
            filter_str = f"[0:v][1:v]xfade=transition=fadewhite:duration={trans_dur}:offset={offset},format=yuv420p[v];[0:a][1:a]acrossfade=d={trans_dur}[a]"
            cmd.extend(["-filter_complex", filter_str, "-map", "[v]", "-map", "[a]"])
        else:
            filter_str = f"[0:v][1:v]xfade=transition=fadewhite:duration={trans_dur}:offset={offset},format=yuv420p[v]"
            cmd.extend(["-filter_complex", filter_str, "-map", "[v]"])

        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final_mp4)])

        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            print(f"[HIGHLIGHT ERROR] FFmpeg xfade failed: {stderr.decode('utf-8', errors='replace')}")
            final_mp4 = seg1_mp4

        rel_path = final_mp4.relative_to(VIDEOS_DIR).as_posix() if final_mp4.exists() else final_mp4.name
        JOB_STORE[job_id] = {
            "status": "success",
            "video_url": f"http://localhost:8000/videos/{rel_path}?t={int(time.time())}",
            "step": "Highlight-Video erfolgreich fertiggestellt!"
        }
    except Exception as e:
        traceback.print_exc()
        JOB_STORE[job_id] = {"status": "error", "detail": f"Highlight-Fehler: {str(e)}"}

@app.post("/api/v1/playbook")
async def build_video_from_playbook(playbook_data: dict, bg_tasks: BackgroundTasks):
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

    # WP E: Deadball Director Cut Mode (Front Live Shot -> Side Celebration Zoom + Lower-Third)
    is_deadball_cut = (
        "front_to_side_celeb" in views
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

        from pipeline.core.pitch import transform_playbook_between_views
        from pipeline.playbook_helpers import (
            trim_timeline_for_deadball_front_shot,
            trim_timeline_for_deadball_side_celebration,
        )
        from pipeline.playbook_to_timeline import generate_timeline_from_playbook

        # Segment 1: Front view live shot trimmed to [0.0s, t_goal + 0.85s]
        pb_seg1 = dict(playbook_data)
        pb_seg1["view"] = f"front_view:{goal_side}"
        pb_seg1["view_id"] = "front_view"
        pb_seg1["goal_side"] = goal_side
        pb_seg1["is_away_goal"] = (goal_side == "away")
        pb_seg1["out_name"] = f"{base_out_name}_seg1_front"
        pb_seg1 = transform_playbook_between_views(pb_seg1, "front_view", goal_side)
        tl_seg1 = generate_timeline_from_playbook(pb_seg1)
        tl_seg1 = trim_timeline_for_deadball_front_shot(tl_seg1)

        # Segment 2: Side view celebration trimmed to [t_goal + 0.65s, duration]
        pb_seg2 = dict(playbook_data)
        pb_seg2["view"] = f"side_view:{goal_side}"
        pb_seg2["view_id"] = "side_view"
        pb_seg2["goal_side"] = goal_side
        pb_seg2["is_away_goal"] = (goal_side == "away")
        pb_seg2["out_name"] = f"{base_out_name}_seg2_side"
        pb_seg2 = transform_playbook_between_views(pb_seg2, "side_view", goal_side)
        tl_seg2 = generate_timeline_from_playbook(pb_seg2)
        tl_seg2 = trim_timeline_for_deadball_side_celebration(tl_seg2)

        job_id = f"api_job_{time.time_ns()}_deadball_cut"
        JOB_STORE[job_id] = {"status": "processing", "step": "Deadball Director Cut gestartet..."}
        pb_type = playbook_data.get("playbook_type", playbook_data.get("type", "unknown"))
        bg_tasks.add_task(run_highlight_pipeline, tl_seg1, tl_seg2, job_id, base_out_name, pb_type)
        return {"status": "processing", "job_id": job_id}

    # WP D: Broadcast Highlight Mode (Side Live + Celebration Zoom -> Front Replay)
    if "side_to_front_replay" in views or views == ["side_to_front_replay"]:
        goal_side = playbook_data.get("goal_side")
        if not goal_side:
            if playbook_data.get("is_away_goal") or "away" in str(views).lower():
                goal_side = "away"
            else:
                goal_side = "home"

        from pipeline.core.pitch import transform_playbook_between_views
        from pipeline.playbook_helpers import trim_timeline_for_replay
        from pipeline.playbook_to_timeline import generate_timeline_from_playbook

        # Segment 1: Side view live play with celebration zoom
        pb_seg1 = dict(playbook_data)
        pb_seg1["view"] = f"side_view:{goal_side}"
        pb_seg1["view_id"] = "side_view"
        pb_seg1["goal_side"] = goal_side
        pb_seg1["is_away_goal"] = (goal_side == "away")
        pb_seg1["out_name"] = f"{base_out_name}_seg1"
        pb_seg1 = transform_playbook_between_views(pb_seg1, "side_view", goal_side)
        tl_seg1 = generate_timeline_from_playbook(pb_seg1)

        # Segment 2: Front view replay trimmed to core window
        pb_seg2 = dict(playbook_data)
        pb_seg2["view"] = f"front_view:{goal_side}"
        pb_seg2["view_id"] = "front_view"
        pb_seg2["goal_side"] = goal_side
        pb_seg2["is_away_goal"] = (goal_side == "away")
        pb_seg2["out_name"] = f"{base_out_name}_seg2"
        pb_seg2 = transform_playbook_between_views(pb_seg2, "front_view", goal_side)
        tl_seg2 = generate_timeline_from_playbook(pb_seg2)
        tl_seg2 = trim_timeline_for_replay(tl_seg2)

        job_id = f"api_job_{time.time_ns()}_highlight"
        JOB_STORE[job_id] = {"status": "processing", "step": "Highlight-Flow gestartet..."}
        pb_type = playbook_data.get("playbook_type", playbook_data.get("type", "unknown"))
        bg_tasks.add_task(run_highlight_pipeline, tl_seg1, tl_seg2, job_id, base_out_name, pb_type)
        return {"status": "processing", "job_id": job_id}

    timelines = []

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
            from pipeline.playbook_to_timeline import generate_timeline_from_playbook

            timeline = generate_timeline_from_playbook(single_pb)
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
        bg_tasks.add_task(run_build_pipeline, timelines[0], job_id, None, pb_type)
    else:
        JOB_STORE[job_id] = {"status": "processing", "step": f"{len(timelines)} Timelines generiert. Batch-Job in Warteschlange..."}
        bg_tasks.add_task(run_batch_build_pipeline, timelines, job_id, pb_type)
        
    return {"status": "processing", "job_id": job_id}

@app.post("/api/v1/build")
async def build_video(timeline: dict, bg_tasks: BackgroundTasks):
    world = timeline.get("world")
    if isinstance(world, dict) and "view_id" in world:
        world["view_id"] = normalize_view_id(world["view_id"])

    job_id = f"api_job_{time.time_ns()}" # time_ns() ist hochauflösend und verhindert Race Conditions
    JOB_STORE[job_id] = {"status": "processing"}
    bg_tasks.add_task(run_build_pipeline, timeline, job_id)
    return {"status": "processing", "job_id": job_id}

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
        response: Dict[str, Any] = {
            "status": "ok",
            "playbook_type": pb_dict.get("playbook_type"),
            "director_view": normalize_view_id(pb_dict.get("view", "side_view")),
            "replay_suggestion": pb_dict.get("replay_view"),
            "playbook": pb_dict,
        }
        if generate_timeline:
            tl = generate_timeline_from_playbook(pb_dict)
            response["timeline"] = tl
        return response
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Event Ingest failed: {e}")


@app.get("/api/v1/clubs")
async def get_clubs():
    """Returns all available club configs with roster and squad info for UI dropdowns."""
    clubs_dir = BASE_DIR / "config" / "clubs"
    clubs = {}
    skip = {"all_nations", "referee", "keeper_baby_blue", "keeper_green"}
    for f in sorted(clubs_dir.glob("*.json")):
        club_id = f.stem
        if club_id in skip:
            continue
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            roster = data.get("roster", {})
            squad  = data.get("squad", {})
            
            # Sammle alle Torhüter: aus roster, squad und config/players/{club_id}
            all_club_gks = []
            for g in (roster.get("match_squad_gk") or roster.get("goalkeepers") or ([roster.get("gk")] if roster.get("gk") else [])):
                if g and g not in all_club_gks:
                    all_club_gks.append(g)
            if squad.get("gk") and squad.get("gk") not in all_club_gks:
                all_club_gks.append(squad.get("gk"))

            # Sammle alle Feldspieler: aus squad (Startelf), roster und config/players/{club_id}
            all_field_players = []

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

            # 5. Alle Spielerprofile aus config/players/{club_id} einlesen
            club_pdir = BASE_DIR / "config" / "players" / club_id
            if club_pdir.exists():
                for pf in sorted(club_pdir.glob("*.json")):
                    try:
                        with open(pf, "r", encoding="utf-8") as pfp:
                            pdata = json.load(pfp)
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

            if not all_field_players:
                all_field_players = [f"default_{club_id}"] * 10

            clubs[club_id] = {
                "club_id": club_id,
                "label": data.get("display_name", club_id.replace("_", " ").title()),
                "kits": data.get("kits", {}),
                "roster": {
                    "gk": roster.get("gk") or (all_club_gks[0] if all_club_gks else f"default_{club_id}"),
                    "freekick_taker": roster.get("freekick_taker", f"default_{club_id}"),
                    "penalty_taker": roster.get("penalty_taker", f"default_{club_id}"),
                    "field_players": all_field_players,
                    "goalkeepers": all_club_gks,
                    "defenders": roster.get("defenders", []),
                    "midfielders": roster.get("midfielders", []),
                    "attackers": roster.get("attackers", []),
                },
                "squad": squad
            }
        except Exception:
            pass
    return {"clubs": clubs}

@app.get("/api/v1/actions")
async def get_actions():
    """Returns all available blender actions for pre-rendering."""
    actions_dir = BASE_DIR / "config" / "actions"
    actions = []
    categorized = {}
    if actions_dir.exists():
        for f in sorted(actions_dir.rglob("*.json")):
            stem = f.stem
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
    kit_type: str = "away",
    role: Optional[str] = None,
    cameras: Optional[str] = None,
):
    """Prüft den Bereitschaftsgrad der vorgerenderten PNG/WebP-Actions für einen Spieler oder Verein."""
    from pipeline.core.action_library import audit_player_action_library, get_actions_for_role
    paths_cfg = load_paths_config(PATHS_JSON)
    root = Path(paths_cfg.get("project_root", Path(__file__).resolve().parent.parent))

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
        )
        total_req = audit.get("total_actions", 0)
        ready = audit.get("ready_actions_count", 0)
        missing = audit.get("missing_actions_count", 0)
        stale = audit.get("stale_actions_count", 0)
        pct = round((ready / total_req * 100.0) if total_req > 0 else 100.0, 1)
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
    kit_type = req.get("kit_type", "away")
    is_delta = bool(req.get("delta", False))
    # Delta mode strictly respects ready camera folders; force=True only applies on explicit non-delta user request
    is_force = False if is_delta else bool(req.get("force", False))
    
    if not player_ids or not views:
        raise HTTPException(status_code=400, detail="player_ids and views cannot be empty")
    if not is_delta and not action_ids:
        raise HTTPException(status_code=400, detail="action_ids cannot be empty unless delta mode is active")
        
    from pipeline.core.action_library import get_actions_for_role, normalize_role, audit_player_action_library
    from pipeline.physics.player_physics import load_player_config

    paths_cfg = load_paths_config(PATHS_JSON)
    root = Path(paths_cfg.get("project_root", BASE_DIR))

    planned_jobs_by_player: Dict[str, List[str]] = {}
    for pid in player_ids:
        p_cfg = load_player_config(pid) or {}
        raw_role = p_cfg.get("role") or p_cfg.get("position")
        eff_role = normalize_role(raw_role)
        ordered_allowed = get_actions_for_role(eff_role)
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
            )
            to_render = set(p_audit.get("to_render_actions") or (p_audit.get("missing_actions", []) + p_audit.get("stale_actions", [])))
            player_actions = [aid for aid in candidates if aid in to_render]
        else:
            player_actions = candidates

        planned_jobs_by_player[pid] = player_actions

    total_actions = sum(len(acts) for acts in planned_jobs_by_player.values())
    job_id = f"prerender_{int(time.time() * 1000)}"

    if total_actions == 0:
        JOB_STORE[job_id] = {"status": "success", "step": "Alle Actions sind bereits aktuell."}
        return {
            "status": "completed",
            "job_id": job_id,
            "player_jobs": planned_jobs_by_player,
            "total_actions": 0,
            "force": is_force,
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
    )
    return {
        "status": "processing",
        "job_id": job_id,
        "player_jobs": planned_jobs_by_player,
        "total_actions": total_actions,
        "force": is_force,
        "status_url": f"/api/v1/status/{job_id}"
    }

async def run_prerender_pipeline(
    job_id: str,
    player_data: Any,
    views_or_actions: list,
    views: Optional[Any] = None,
    club_id: str = "",
    kit_type: str = "away",
    is_force: bool = False,
):
    try:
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
            f"(Club: {club_id}, Kit: {kit_type}, Force: {is_force})"
        )
        JOB_STORE[job_id] = {"status": "processing", "step": "Initialisiere Single-Session Player Batches..."}
        
        paths_cfg = load_paths_config(PATHS_JSON)
        jobs_root = Path(paths_cfg["jobs_root"])
        action_out = jobs_root / "action" / "generated" / job_id
        action_out.mkdir(parents=True, exist_ok=True)

        from pipeline.physics.player_physics import load_player_config
        from pipeline.core.action_library import get_actions_for_role, normalize_role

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
                allowed = set(get_actions_for_role(eff_role))
                player_jobs[pid] = [aid for aid in legacy_aids if aid in allowed]

        # 1. Group all requested actions per player into Single-Session Batch JSONs (1 Blender start per player!)
        batch_entries: List[Dict[str, Any]] = []
        for pid, p_actions in player_jobs.items():
            if not p_actions:
                continue
            p_cfg = load_player_config(pid) or {}
            p_club = effective_club or p_cfg.get("club_id", "")
            p_role = normalize_role(p_cfg.get("role") or p_cfg.get("position"))
            allowed_actions = set(get_actions_for_role(p_role))

            valid_actions = []
            for aid in p_actions:
                if aid not in allowed_actions:
                    print(f"Skipping role-incompatible action {aid} for {pid} ({p_role})")
                    continue
                valid_actions.append(aid)

            if not valid_actions:
                continue

            is_keeper = (p_role == "gk" or all(a.startswith("gk_") for a in valid_actions))
            if is_keeper:
                target_kit = "gk_away" if effective_kit == "away" else "gk_home"
            else:
                target_kit = "away" if effective_kit == "away" else "home"

            job_cfg = {
                "player_id": pid,
                "action_ids": valid_actions,
                "club_id": p_club,
                "kit_id": target_kit,
                "views": actual_views,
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
                    )

                async with progress_lock:
                    active_players.discard(pid)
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