"""
Paket K Offline-Testsuite (100 % offline — KEINE Live-HTTP-Calls!):
  1. `fetch_sportmonks_inplay` Mock-Test (HTTP 429 Backoff, leeres `data`, Token niemals geleakt)
  2. Event-vor-Kommentar-Debounce (`27'` Diks Elfer: Snapshot 1 `DETECTED` -> Snapshot 2 `READY`
     inkl. `penalty`-Playbook, `player_display_overrides` & `team_display_overrides`)
  3. Timeout-Fallback nach `> commentary_wait_sec` (ohne Kommentar -> `READY` statt ewiges Hängen)
  4. VAR-Schutz (`DETECTED` verschwindet -> `CANCELLED_VAR`, niemals `READY`)
  5. Deduplizierung, atomare Neustart-Persistenz (`tmp_path`) & Einmal-Lineup-Cache
  6. Team-Filter (`team_filter="Werder"`), League-Filter & Rate-Limit-Guard (`poll_interval_sec >= 10`)
  7. `auto_render`-Modus mit gemocktem Render-Callback (`RENDERED` + `video_url`)
  8. FastAPI-Router (`TestClient`) + `LiveMatchdaySimulator` Smoke-Test (`19735100`)
  9. UI-Asset-Check (`live_watcher_ui.js`, `sportmonks_prefill.js`, `api/index.html`)
"""
from __future__ import annotations

import asyncio
import copy
import io
import json
import shutil
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from engine.pipeline.core.live_watcher import (
    LiveMatchdaySimulator,
    LiveMatchdayWatcher,
    LiveWatcherConfig,
)
from engine.pipeline.core.sportmonks_connector import (
    _unwrap_fixture,
    fetch_sportmonks_inplay,
)


def _load_sample_fixture() -> Dict[str, Any]:
    sample_path = ROOT / "scratch" / "sportmonks_sample_fixture.json"
    if not sample_path.is_file():
        pytest.skip(f"Lokale Scratch-Fixture nicht vorhanden: {sample_path}")
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    return _unwrap_fixture(raw)


def _make_diks_snapshots(base_fx: Dict[str, Any]):
    goals = [
        e for e in (base_fx.get("events") or [])
        if e.get("type_id") in (14, 15, 16)
    ]
    diks_ev = next(e for e in goals if int(e.get("minute") or 0) == 27)
    all_comments = list(base_fx.get("comments") or [])

    snap_no_comment = {
        "id": base_fx["id"],
        "league_id": base_fx.get("league_id", 82),
        "name": base_fx.get("name"),
        "current_minute": "27'",
        "participants": copy.deepcopy(base_fx.get("participants") or []),
        "lineups": copy.deepcopy(base_fx.get("lineups") or []),
        "formations": copy.deepcopy(base_fx.get("formations") or []),
        "scores": [
            {"description": "CURRENT", "score": {"participant": "home", "goals": 0}},
            {"description": "CURRENT", "score": {"participant": "away", "goals": 1}},
        ],
        "events": [copy.deepcopy(diks_ev)],
        "comments": [copy.deepcopy(c) for c in all_comments if int(c.get("minute") or 0) <= 24],
    }

    snap_with_comment = copy.deepcopy(snap_no_comment)
    snap_with_comment["current_minute"] = "28'"
    snap_with_comment["comments"] = [copy.deepcopy(c) for c in all_comments if int(c.get("minute") or 0) <= 28]
    return snap_no_comment, snap_with_comment, diks_ev


def test_k_fetch_sportmonks_inplay_offline_mock_429_backoff_and_empty_data(monkeypatch):
    """Prüft HTTP-429-Backoff, leeres `data`-Array und Token-Sicherheit komplett offline."""
    secret_token = "SUPER_SECRET_TEST_TOKEN_NEVER_LEAK_999"
    sleeps: List[float] = []
    call_count = {"n": 0}

    class _FakeResp:
        def __init__(self, body: dict):
            self._raw = json.dumps(body).encode("utf-8")

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=15.0):
        call_count["n"] += 1
        assert "/livescores/inplay" in req.full_url
        assert "participants" in req.full_url
        if call_count["n"] == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=429,
                msg="Too Many Requests",
                hdrs={"Retry-After": "2"},
                fp=io.BytesIO(b'{"message":"Rate limit exceeded"}'),
            )
        return _FakeResp({"data": [{"id": 19735100, "name": "Werder vs Gladbach"}]})

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    res = fetch_sportmonks_inplay(
        timeout=5.0,
        token=secret_token,
        max_retries=3,
        backoff_base_sec=1.0,
        sleep_fn=sleeps.append,
    )
    assert len(res) == 1 and res[0]["id"] == 19735100
    assert sleeps == [2.0]

    # Leeres data -> []
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=15.0: _FakeResp({"data": []}))
    assert fetch_sportmonks_inplay(token=secret_token) == []

    # Fehler darf Token NIEMALS im Text enthalten!
    def _fail_403(req, timeout=15.0):
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=403,
            msg="Forbidden",
            hdrs={},
            fp=io.BytesIO(b'{"message":"Invalid subscription"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", _fail_403)
    with pytest.raises(RuntimeError) as exc_info:
        fetch_sportmonks_inplay(token=secret_token, max_retries=1)
    assert secret_token not in str(exc_info.value)


def test_k_event_before_commentary_debounce_diks_penalty_and_team_overrides(tmp_path: Path):
    """
    Snapshot 1 mit `27'` Diks ohne Kommentar -> Status `DETECTED` (noch nicht `READY`);
    Snapshot 2 (+15 s) mit Kommentar -> wechselt sofort auf `READY` inkl. Penalty-Playbook,
    `player_display_overrides` & `team_display_overrides` (`Borussia Mönchengladbach`).
    """
    base_fx = _load_sample_fixture()
    snap1, snap2, _ = _make_diks_snapshots(base_fx)

    watcher = LiveMatchdayWatcher(
        project_root=ROOT,
        state_file=tmp_path / "watcher_state.json",
        config=LiveWatcherConfig(commentary_wait_sec=35.0, mode="inbox"),
    )

    # Snapshot 1: Event da, Kommentar fehlt noch -> DETECTED
    r1 = watcher.process_inplay_snapshot([snap1], now_ts=1000.0)
    assert len(r1["newly_detected"]) == 1
    assert r1["newly_ready"] == []
    item_id = r1["newly_detected"][0]

    st1 = watcher.get_status_payload()
    assert len(st1["inbox"]) == 1
    assert st1["inbox"][0]["status"] == "DETECTED"
    assert st1["inbox"][0]["has_hydration"] is False

    # Snapshot 2 (+15s): Kommentar eingetroffen -> sofort READY + komplett hydriert!
    r2 = watcher.process_inplay_snapshot([snap2], now_ts=1015.0)
    assert r2["newly_detected"] == []
    assert r2["newly_ready"] == [item_id]

    full_item = watcher.get_inbox_item_hydration(item_id)
    assert full_item is not None
    assert full_item["status"] == "READY"
    assert full_item["ready_reason"] == "commentary_arrived"

    hyd = full_item["hydration"]
    assert hyd["playbook_type"] == "penalty"
    assert "diks" in hyd["scorer_name"].lower()
    assert "gladbach" in str((hyd.get("team_display_overrides") or {}).get("vfb_stuttgart", "")).lower()
    assert any("diks" in str(v.get("name", "")).lower() for v in (hyd.get("player_display_overrides") or {}).values())


def test_k_timeout_fallback_without_commentary(tmp_path: Path):
    """Neues Tor ohne jemals eintreffenden Kommentar wechselt nach > commentary_wait_sec auf READY."""
    base_fx = _load_sample_fixture()
    snap_no_comment, _, _ = _make_diks_snapshots(base_fx)

    watcher = LiveMatchdayWatcher(
        project_root=ROOT,
        state_file=tmp_path / "watcher_timeout.json",
        config=LiveWatcherConfig(commentary_wait_sec=35.0, mode="inbox"),
    )

    r1 = watcher.process_inplay_snapshot([snap_no_comment], now_ts=2000.0)
    assert len(r1["newly_detected"]) == 1
    assert r1["newly_ready"] == []

    # Nach 20s weiterhin wartend
    r2 = watcher.process_inplay_snapshot([snap_no_comment], now_ts=2020.0)
    assert r2["newly_ready"] == []

    # Nach 36s (> 35s) -> Timeout-Fallback auf READY!
    r3 = watcher.process_inplay_snapshot([snap_no_comment], now_ts=2036.0)
    assert len(r3["newly_ready"]) == 1
    item = watcher.get_inbox_item_hydration(r3["newly_ready"][0])
    assert item["status"] == "READY"
    assert item["ready_reason"] == "timeout_fallback"
    assert item["hydration"]["playbook_type"] == "penalty"


def test_k_var_cancellation_guard(tmp_path: Path):
    """Tor in Snapshot 1 (`DETECTED`), das in Snapshot 2 verschwindet, wird `CANCELLED_VAR` (nie `READY`)."""
    base_fx = _load_sample_fixture()
    snap_no_comment, _, _ = _make_diks_snapshots(base_fx)

    snap_after_var = copy.deepcopy(snap_no_comment)
    snap_after_var["events"] = []
    snap_after_var["scores"] = [
        {"description": "CURRENT", "score": {"participant": "home", "goals": 0}},
        {"description": "CURRENT", "score": {"participant": "away", "goals": 0}},
    ]

    watcher = LiveMatchdayWatcher(
        project_root=ROOT,
        state_file=tmp_path / "watcher_var.json",
        config=LiveWatcherConfig(commentary_wait_sec=35.0),
    )

    r1 = watcher.process_inplay_snapshot([snap_no_comment], now_ts=3000.0)
    item_id = r1["newly_detected"][0]
    assert r1["newly_ready"] == []

    r2 = watcher.process_inplay_snapshot([snap_after_var], now_ts=3015.0)
    assert r2["cancelled_var"] == [item_id]
    assert r2["newly_ready"] == []

    item = watcher.get_inbox_item_hydration(item_id)
    assert item["status"] == "CANCELLED_VAR"
    assert item["hydration"] is None


def test_k_dedup_restart_persistence_and_single_lineup_fetch(tmp_path: Path):
    """
    Zweite Watcher-Instanz auf demselben `state_file` feuert bekannte Tore nicht doppelt;
    und der Lineup-Cache holt Lineups pro Fixture exakt einmalig!
    """
    base_fx = _load_sample_fixture()
    _, snap_with_comment, _ = _make_diks_snapshots(base_fx)
    # Entferne Lineups aus dem Inplay-Snapshot, um den Einmal-Lineup-Fetch zu testen
    inplay_lite = copy.deepcopy(snap_with_comment)
    inplay_lite.pop("lineups", None)
    inplay_lite.pop("formations", None)
    inplay_lite["id"] = 999888777  # Unbekannte ID (nicht im Sample-Cache)

    fetch_calls = {"n": 0}

    def _fake_fixture_fetcher(fid: int) -> Dict[str, Any]:
        fetch_calls["n"] += 1
        return {
            "id": fid,
            "lineups": copy.deepcopy(base_fx.get("lineups") or []),
            "formations": copy.deepcopy(base_fx.get("formations") or []),
        }

    state_file = tmp_path / "persist_state.json"
    w1 = LiveMatchdayWatcher(
        project_root=ROOT,
        state_file=state_file,
        fixture_fetcher=_fake_fixture_fetcher,
    )
    r1 = w1.process_inplay_snapshot([inplay_lite], now_ts=4000.0)
    assert len(r1["newly_ready"]) == 1
    assert fetch_calls["n"] == 1

    # Zweiter Poll in derselben Instanz -> kein erneuter Lineup-Fetch & kein doppeltes Tor!
    r2 = w1.process_inplay_snapshot([inplay_lite], now_ts=4015.0)
    assert r2["newly_ready"] == []
    assert r2["newly_detected"] == []
    assert fetch_calls["n"] == 1

    # Server-Neustart simulieren (neue Watcher-Instanz auf demselben state_file)
    w2 = LiveMatchdayWatcher(
        project_root=ROOT,
        state_file=state_file,
        fixture_fetcher=_fake_fixture_fetcher,
    )
    assert len(w2.seen_keys) == 1
    r3 = w2.process_inplay_snapshot([inplay_lite], now_ts=4030.0)
    assert r3["newly_ready"] == []
    assert r3["newly_detected"] == []


def test_k_team_filter_league_filter_and_rate_limit_guard(tmp_path: Path):
    """Mit `team_filter="Werder"` werden nur Werder-Spiele getrackt; `poll_interval_sec >= 10`."""
    base_fx = _load_sample_fixture()
    _, werder_snap, _ = _make_diks_snapshots(base_fx)

    other_snap = copy.deepcopy(werder_snap)
    other_snap["id"] = 888777666
    other_snap["league_id"] = 301
    other_snap["name"] = "Bayern München vs RB Leipzig"
    other_snap["participants"] = [
        {"id": 1, "name": "Bayern München", "short_code": "FCB", "meta": {"location": "home"}},
        {"id": 2, "name": "RB Leipzig", "short_code": "RBL", "meta": {"location": "away"}},
    ]

    cfg = LiveWatcherConfig(poll_interval_sec=3.0, team_filter="Werder").normalized()
    assert cfg.poll_interval_sec == 10.0  # Rate-Limit-Guard

    watcher = LiveMatchdayWatcher(
        project_root=ROOT,
        state_file=tmp_path / "filter_state.json",
        config=cfg,
    )
    res = watcher.process_inplay_snapshot([other_snap, werder_snap], now_ts=5000.0)
    assert res["live_fixtures_count"] == 1
    st = watcher.get_status_payload()
    assert len(st["live_fixtures"]) == 1
    assert st["live_fixtures"][0]["fixture_id"] == int(werder_snap["id"])
    assert len(st["inbox"]) == 1


def test_k_auto_render_mode_updates_status_to_rendered(tmp_path: Path):
    """Prüft den `auto_render`-Pfad mit gemocktem Render-Callback (`RENDERED` + `video_url`)."""
    base_fx = _load_sample_fixture()
    _, snap_with_comment, _ = _make_diks_snapshots(base_fx)
    rendered_calls: List[Path] = []

    def _fake_render(pb: Dict[str, Any], out_mp4: Path) -> Path:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"FAKE_MP4")
        rendered_calls.append(out_mp4)
        return out_mp4

    watcher = LiveMatchdayWatcher(
        project_root=ROOT,
        state_file=tmp_path / "auto_render_state.json",
        config=LiveWatcherConfig(mode="auto_render"),
        render_fn=_fake_render,
    )
    res = watcher.process_inplay_snapshot([snap_with_comment], now_ts=6000.0)
    item_id = res["newly_ready"][0]
    url = watcher._render_inbox_item_sync(item_id)
    assert url is not None and url.startswith("/output/live_matchday/") and url.endswith(".mp4")
    assert len(rendered_calls) == 1
    item = watcher.get_inbox_item_hydration(item_id)
    assert item["status"] == "RENDERED"
    assert item["video_url"] == url


async def _asgi_request(
    app: Any,
    method: str,
    path: str,
    json_body: Optional[Dict[str, Any]] = None,
    query_string: str = "",
) -> Tuple[int, bytes]:
    """Zero-dependency ASGI-Aufruf gegen die echte FastAPI-App (GET/POST)."""
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = []
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string.encode("utf-8"),
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    sent_body = False
    status_code = 500
    chunks: List[bytes] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = int(msg["status"])
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    await app(scope, receive, send)
    return status_code, b"".join(chunks)


def test_k_fastapi_router_and_offline_simulator_end_to_end(tmp_path: Path):
    """
    Testet alle `/api/live-watcher/*` FastAPI-Endpunkte über echte ASGI-Aufrufe inkl.
    100 % Offline-Simulator-Durchlauf auf `fixture_id=19735100` (`DETECTED -> READY` & `CANCELLED_VAR`).
    """
    sample_path = ROOT / "scratch" / "sportmonks_sample_fixture.json"
    if not sample_path.is_file():
        pytest.skip(f"Lokale Scratch-Fixture nicht vorhanden: {sample_path}")
    import api.main as api_main
    import api.routes_live_watcher as routes_lw

    isolated_watcher = LiveMatchdayWatcher(
        project_root=ROOT,
        state_file=tmp_path / "api_watcher_state.json",
    )
    prev_watcher = routes_lw._WATCHER_INSTANCE
    routes_lw.set_live_watcher(isolated_watcher)

    async def _run_scenario():
        # 1. Initial status
        sc, body = await _asgi_request(api_main.app, "GET", "/api/live-watcher/status")
        assert sc == 200
        d_st = json.loads(body.decode("utf-8"))
        assert d_st["running"] is False
        assert d_st["inbox"] == []

        # 2. Offline-Simulator mit schnellem Tick starten (0.05s)
        sc_sim, _ = await _asgi_request(
            api_main.app,
            "POST",
            "/api/live-watcher/simulate",
            json_body={"action": "start", "tick_interval_sec": 0.05, "mode": "inbox"},
        )
        assert sc_sim == 200

        # Warte asynchron, bis alle 6 Offline-Ticks fertig sind
        final_status = None
        for _ in range(80):
            await asyncio.sleep(0.06)
            _, b_cur = await _asgi_request(api_main.app, "GET", "/api/live-watcher/status")
            cur = json.loads(b_cur.decode("utf-8"))
            ready_items = [it for it in cur["inbox"] if it["status"] == "READY"]
            if not cur["simulating"] and len(ready_items) >= 3:
                final_status = cur
                break

        assert final_status is not None, "Offline-Simulator hat keine READY-Tore geliefert!"
        statuses = {it["status"] for it in final_status["inbox"]}
        assert "READY" in statuses
        assert "CANCELLED_VAR" in statuses

        # 3. Vollständiges Hydration-Payload für ein READY-Tor abrufen
        ready_item = next(it for it in final_status["inbox"] if it["status"] == "READY")
        sc_hyd, b_hyd = await _asgi_request(
            api_main.app, "GET", f"/api/live-watcher/inbox/{ready_item['item_id']}"
        )
        assert sc_hyd == 200
        hyd_data = json.loads(b_hyd.decode("utf-8"))
        assert "playbook" in hyd_data and "event_payload" in hyd_data
        assert "player_display_overrides" in hyd_data
        assert "team_display_overrides" in hyd_data

        # 4. Dismiss
        sc_dis, _ = await _asgi_request(
            api_main.app, "POST", f"/api/live-watcher/inbox/{ready_item['item_id']}/dismiss"
        )
        assert sc_dis == 200
        _, b_after = await _asgi_request(api_main.app, "GET", "/api/live-watcher/status")
        after_dis = json.loads(b_after.decode("utf-8"))
        assert all(it["item_id"] != ready_item["item_id"] for it in after_dis["inbox"])

        # 5. Reset
        sc_rst, b_rst = await _asgi_request(api_main.app, "POST", "/api/live-watcher/reset")
        assert sc_rst == 200
        rst_data = json.loads(b_rst.decode("utf-8"))
        assert rst_data["inbox"] == []
        assert rst_data["seen_count"] == 0

        # 6. Ausgeliefertes Frontend-JS über echte Static-Route prüfen
        sc_js, b_js = await _asgi_request(api_main.app, "GET", "/static/live_watcher_ui.js")
        assert sc_js == 200
        assert "window.LiveWatcherUI" in b_js.decode("utf-8")

    try:
        asyncio.run(_run_scenario())
    finally:
        routes_lw.set_live_watcher(prev_watcher)


def test_k_ui_assets_and_js_syntax():
    """Prüft UI-Mount-Hooks und JS-Syntax für `live_watcher_ui.js` & `sportmonks_prefill.js`."""
    lw_js = ROOT / "api" / "static" / "live_watcher_ui.js"
    sm_js = ROOT / "api" / "static" / "sportmonks_prefill.js"
    idx_html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")

    assert lw_js.is_file()
    lw_text = lw_js.read_text(encoding="utf-8")
    assert "/api/live-watcher/status" in lw_text
    assert "/api/live-watcher/simulate" in lw_text
    assert "hydrateExternalGoal" in lw_text
    assert 'id="live_watcher_panel"' in idx_html
    assert '/static/live_watcher_ui.js' in idx_html

    node_bin = shutil.which("node")
    if node_bin:
        for js_file in (lw_js, sm_js):
            proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
            assert proc.returncode == 0, f"JS-Syntaxfehler in {js_file.name}: {proc.stderr}"


def test_k_szenen_setup_ui_contract_and_studio_handshake():
    """Verifies the redesigned Watcher Szenen-Setup UI contract and Studio handshake."""
    lw_text = (ROOT / "api" / "static" / "live_watcher_ui.js").read_text(encoding="utf-8")
    sm_text = (ROOT / "api" / "static" / "sportmonks_prefill.js").read_text(encoding="utf-8")
    idx_html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")

    # Watcher card renamed & stripped of audio/celebration/render controls
    assert "Szenen-Setup" in lw_text
    assert "In Editor übernehmen" in lw_text
    assert "5-Regler-Pult" not in lw_text
    assert "Kommentator-Hinweis" not in lw_text
    assert "Jubel-Stil" not in lw_text
    assert "Stumme Vorschau" not in lw_text
    assert "Final mit Audio" not in lw_text
    # Dynamic scene categories + 6-cell 3x2 target grid + separate Auto toggle + defender matchup fields
    assert "sceneCategory === 'penalty'" in lw_text
    assert "sceneCategory === 'corner'" in lw_text
    assert "sceneCategory === 'freekick'" in lw_text
    assert 'data-field="defender_id"' in lw_text
    assert 'data-field="defender_mode"' in lw_text
    assert 'data-field="secondary_defender_id"' in lw_text
    assert "forceResetOverrides: true" in lw_text
    # Studio handshake & defender UI
    assert "forceResetOverrides" in sm_text
    assert "hydrateStudioDefenderMatchups" in sm_text
    assert 'id="f_matchup_defender_id"' in idx_html
    assert 'id="f_matchup_defender_mode"' in idx_html
    assert "defender_matchups:" in idx_html


def test_k_score_bug_fix_and_defender_override_hydration(tmp_path):
    """Verifies score_before/score_after derivation, resolved_defaults, defending_lineup, and defender_matchups override."""
    from pipeline.core.live_watcher import (
        LiveMatchdayWatcher,
        _resolve_import_scores,
    )
    from pipeline.core.director_overrides import DirectorOverrideRequest

    # 1. Score bug fix: never produce X:Y -> X:Y for a goal
    assert _resolve_import_scores({"score_home": 0, "score_away": 0}, {}, is_home_atk=True) == ("0:0", "1:0")
    assert _resolve_import_scores({"score_home": 1, "score_away": 0}, {}, is_home_atk=False) == ("1:0", "1:1")
    assert _resolve_import_scores({"score_home": 1, "score_away": 0}, {"score_after": "1:0"}, is_home_atk=True) == ("0:0", "1:0")
    assert _resolve_import_scores({"score_home": 0, "score_away": 0}, {"score_after": "1-0"}, is_home_atk=True) == ("0:0", "1-0")

    # 2. Override POST -> hydration.playbook.defender_matchups + defending_lineup + resolved_defaults
    watcher = LiveMatchdayWatcher(project_root=ROOT, state_file=tmp_path / "watcher_s2.json")
    watcher.inbox["g_test_1"] = {
        "item_id": "g_test_1",
        "goal_key": "999999:1",
        "fixture_id": 999999,
        "match_name": "VfB Stuttgart vs SV Werder Bremen",
        "home_name": "VfB Stuttgart",
        "away_name": "SV Werder Bremen",
        "minute": "13'",
        "scorer_name": "Deniz Undav",
        "scoring_team_name": "VfB Stuttgart",
        "scoring_side": "home",
        "score_before": "0:0",
        "score_after": "1:0",
        "status": "READY",
        "first_seen_ts": 1000.0,
        "updated_ts": 1000.0,
        "hydration": {
            "fixture_id": 999999,
            "index": 1,
            "fixture_ssot": {
                "home_club": "vfb_stuttgart",
                "away_club": "werder_bremen",
                "home_lineup": [],
                "away_lineup": [],
            },
            "event_payload": {
                "event_type": "open_play",
                "play_pattern": "regular_play",
                "home_team": "vfb_stuttgart",
                "away_team": "werder_bremen",
                "attacking_team": "vfb_stuttgart",
                "defending_team": "werder_bremen",
                "shooter_id": "undav",
                "goalkeeper_id": "zetterer",
                "minute": "13",
                "score_home": 0,
                "score_away": 0,
                "run_mode": "competitive_mode",
            },
            "playbook": {"playbook_type": "open_play", "home_team": "vfb_stuttgart", "away_team": "werder_bremen"},
            "ingest_warnings": [],
        },
    }
    status_before = watcher.get_status_payload()
    item_before = status_before["inbox"][0]
    assert item_before["director_overrides"] is None, "Overrides must stay None until user edits"
    assert item_before["resolved_defaults"]["shooter_id"] == "undav"
    assert item_before["resolved_defaults"]["shooter_label"]
    assert isinstance(item_before["defending_lineup"], list) and len(item_before["defending_lineup"]) > 0
    atk_ids = {p["player_id"] for p in item_before["attacking_lineup"]}
    def_ids = {p["player_id"] for p in item_before["defending_lineup"]}
    assert atk_ids.isdisjoint(def_ids), "Defending lineup must not contain attacking players"
    chosen_def = item_before["defending_lineup"][0]["player_id"]

    res = watcher.apply_inbox_item_overrides(
        "g_test_1",
        DirectorOverrideRequest(defender_id=chosen_def, defender_mode="tight_press"),
    )
    assert res is not None
    matchups = res["hydration"]["playbook"].get("defender_matchups") or []
    assert len(matchups) == 1
    assert matchups[0]["defender_id"] == chosen_def
    assert matchups[0]["mode"] == "tight_press"
    assert res["hydration"]["defending_lineup"]
    assert res["hydration"]["resolved_defaults"]["defender_id"] == chosen_def

