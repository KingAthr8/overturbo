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

from pipeline.core.live_watcher import LiveMatchdayWatcher, LiveWatcherConfig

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


@router.post("/reset")
async def reset_live_watcher() -> Dict[str, Any]:
    watcher = get_live_watcher()
    await watcher.stop()
    watcher.reset_state()
    return watcher.get_status_payload()
