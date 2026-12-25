"""
Paket K: Schlanker FastAPI-Router für den Live-Spieltags-Watcher (`/api/live-watcher/*`).

Wird in `api/main.py` minimal über `app.include_router(live_watcher_router)` und
Lifespan-Shutdown eingebunden (Anti-Gott-Datei-Architektur).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from pipeline.core.director_overrides import DirectorOverrideRequest
from pipeline.core.live_watcher import LiveMatchdayWatcher, LiveWatcherConfig
from pipeline.core.matchday_ssot import (
    load_matchday_ssot,
    prefill_matchday_ssot_from_sportmonks,
    save_matchday_ssot,
)

router = APIRouter(prefix="/api/live-watcher", tags=["live-watcher"])

_BASE_DIR = Path(__file__).resolve().parent.parent
_WATCHER_INSTANCE: Optional[LiveMatchdayWatcher] = None


def get_live_watcher() -> LiveMatchdayWatcher:
    global _WATCHER_INSTANCE
    if _WATCHER_INSTANCE is None:
        _WATCHER_INSTANCE = LiveMatchdayWatcher(project_root=_BASE_DIR)
    return _WATCHER_INSTANCE


def set_live_watcher(watcher: Optional[LiveMatchdayWatcher]) -> None:
    """Erlaubt Tests, deterministisch eine isolierte Watcher-Instanz (tmp_path) einzuhängen."""
    global _WATCHER_INSTANCE
    _WATCHER_INSTANCE = watcher


async def shutdown_live_watcher() -> None:
    global _WATCHER_INSTANCE
    if _WATCHER_INSTANCE is not None:
        await _WATCHER_INSTANCE.stop()


class WatcherStartRequest(BaseModel):
    poll_interval_sec: float = Field(default=15.0, ge=10.0, le=300.0)
    commentary_wait_sec: float = Field(default=35.0, ge=0.0, le=180.0)
    mode: str = "inbox"  # "inbox" | "auto_render"
    team_filter: str = ""
    league_ids: List[int] = Field(default_factory=list)
    view: str = "front_view"
    aspect_ratio: str = "9:16"
    celebration_closeup: bool = True


class WatcherSimulateRequest(BaseModel):
    action: str = "start"  # "start" | "stop"
    tick_interval_sec: float = Field(default=2.0, ge=0.05, le=30.0)
    commentary_wait_sec: float = Field(default=35.0, ge=0.0, le=180.0)
    mode: str = "inbox"
    team_filter: str = ""
    view: str = "front_view"
    reset_before_start: bool = True


@router.get("/status")
@router.get("/state")
async def get_live_watcher_status(include_dismissed: bool = False) -> Dict[str, Any]:
    watcher = get_live_watcher()
    return watcher.get_status_payload(include_dismissed=include_dismissed)


@router.post("/start")
async def start_live_watcher(req: Optional[WatcherStartRequest] = None) -> Dict[str, Any]:
    watcher = get_live_watcher()
    body = req or WatcherStartRequest()
    cfg = LiveWatcherConfig(
        poll_interval_sec=body.poll_interval_sec,
        commentary_wait_sec=body.commentary_wait_sec,
        mode=body.mode,
        team_filter=body.team_filter,
        league_ids=body.league_ids,
        view=body.view,
        aspect_ratio=body.aspect_ratio,
        celebration_closeup=body.celebration_closeup,
    ).normalized()
    return await watcher.start(config=cfg)


@router.post("/stop")
async def stop_live_watcher() -> Dict[str, Any]:
    watcher = get_live_watcher()
    return await watcher.stop()


@router.post("/simulate")
async def simulate_live_matchday(req: Optional[WatcherSimulateRequest] = None) -> Dict[str, Any]:
    watcher = get_live_watcher()
    body = req or WatcherSimulateRequest()
    if str(body.action or "start").strip().lower() == "stop":
        await watcher.stop_simulation()
        return watcher.get_status_payload()

    watcher.config = LiveWatcherConfig(
        poll_interval_sec=watcher.config.poll_interval_sec,
        commentary_wait_sec=body.commentary_wait_sec,
        mode=body.mode,
        team_filter=body.team_filter,
        league_ids=watcher.config.league_ids,
        view=body.view,
        aspect_ratio=watcher.config.aspect_ratio,
        celebration_closeup=watcher.config.celebration_closeup,
    ).normalized()
    try:
        return await watcher.start_simulation(
            tick_interval_sec=body.tick_interval_sec,
            reset_before_start=body.reset_before_start,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/inbox/{item_id}")
async def get_live_watcher_inbox_item(item_id: str) -> Dict[str, Any]:
    watcher = get_live_watcher()
    item = watcher.get_inbox_item_hydration(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Inbox-Eintrag '{item_id}' nicht gefunden.")
    hydration = item.get("hydration")
    if not hydration:
        raise HTTPException(
            status_code=409,
            detail=f"Inbox-Eintrag '{item_id}' ist noch nicht bereit (Status: {item.get('status')}).",
        )
    return {
        "item_id": item["item_id"],
        "goal_key": item["goal_key"],
        "status": item["status"],
        "ready_reason": item.get("ready_reason"),
        "video_url": item.get("video_url"),
        **hydration,
    }


@router.post("/inbox/{item_id}/dismiss")
async def dismiss_live_watcher_inbox_item(item_id: str) -> Dict[str, Any]:
    watcher = get_live_watcher()
    ok = watcher.dismiss_item(item_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Inbox-Eintrag '{item_id}' nicht gefunden.")
    return {"ok": True, "item_id": item_id, "status": "DISMISSED"}


class MatchdayPrefillRequest(BaseModel):
    round_id: Optional[int] = None
    league_id: int = 82


class InboxRenderRequest(BaseModel):
    silent_preview: bool = True
    overrides: Optional[DirectorOverrideRequest] = None


class InboxImportJsonRequest(BaseModel):
    path: Optional[str] = None
    source: Optional[str] = None  # "st13" | "fixture_19433683" | "fixture_19735076" | "fixture:<id>"
    clear_existing: bool = True
    apply_goal01_volley_preset: bool = True


@router.post("/inbox/import-json")
async def import_live_watcher_inbox_json(req: Optional[InboxImportJsonRequest] = None) -> Dict[str, Any]:
    watcher = get_live_watcher()
    body = req or InboxImportJsonRequest()
    try:
        src_sel = str(body.source or "").strip().lower()
        if src_sel.startswith("fixture_") or src_sel.startswith("fixture:"):
            fid_str = src_sel.replace("fixture_", "").replace("fixture:", "").strip()
            summary = watcher.import_cached_fixture_goals(
                fixture_id=int(fid_str),
                clear_existing=body.clear_existing,
            )
        else:
            summary = watcher.import_matchday_goals_json(
                json_path=body.path,
                apply_goal01_volley_preset=body.apply_goal01_volley_preset,
                clear_existing=body.clear_existing,
            )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Import fehlgeschlagen: {exc}")
    return {"ok": True, **summary, "status": watcher.get_status_payload()}


@router.get("/matchday")
async def get_matchday_ssot(matchday: Optional[int] = None) -> Dict[str, Any]:
    watcher = get_live_watcher()
    data = load_matchday_ssot(matchday=matchday, project_root=watcher.project_root)
    return {"exists": data is not None, "matchday_ssot": data}


@router.post("/matchday")
async def save_matchday_ssot_endpoint(payload: Dict[str, Any]) -> Dict[str, Any]:
    watcher = get_live_watcher()
    out_path = save_matchday_ssot(payload, project_root=watcher.project_root)
    return {"ok": True, "path": str(out_path), "matchday_ssot": payload}


@router.post("/matchday/prefill")
async def prefill_matchday_ssot_endpoint(req: Optional[MatchdayPrefillRequest] = None) -> Dict[str, Any]:
    watcher = get_live_watcher()
    body = req or MatchdayPrefillRequest()
    try:
        ssot = prefill_matchday_ssot_from_sportmonks(
            round_id=body.round_id,
            league_id=body.league_id,
            project_root=watcher.project_root,
        )
        return {"ok": True, "matchday_ssot": ssot}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Sportmonks-Spieltags-Prefill fehlgeschlagen: {exc}")


@router.post("/inbox/{item_id}/override")
async def override_inbox_item(item_id: str, req: DirectorOverrideRequest) -> Dict[str, Any]:
    watcher = get_live_watcher()
    res = watcher.apply_inbox_item_overrides(item_id, req)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Inbox-Eintrag '{item_id}' nicht gefunden oder nicht hydriert.")
    return {"ok": True, **res}


@router.post("/inbox/{item_id}/render")
async def render_inbox_item(item_id: str, req: Optional[InboxRenderRequest] = None) -> Dict[str, Any]:
    watcher = get_live_watcher()
    body = req or InboxRenderRequest(silent_preview=True)
    res = watcher.render_inbox_item_with_mode(
        item_id=item_id,
        silent_preview=body.silent_preview,
        overrides=body.overrides,
    )
    if res is None:
        raise HTTPException(status_code=404, detail=f"Inbox-Eintrag '{item_id}' nicht gefunden oder nicht bereit.")
    if not res.get("ok"):
        raise HTTPException(status_code=500, detail=res.get("error") or "Render fehlgeschlagen")
    return res


@router.post("/reset")
async def reset_live_watcher() -> Dict[str, Any]:
    watcher = get_live_watcher()
    await watcher.stop()
    watcher.reset_state()
    return watcher.get_status_payload()
