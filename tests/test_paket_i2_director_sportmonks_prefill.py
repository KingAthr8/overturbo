"""
Paket I2: Offline-Tests für Sportmonks-Prefill in der Director-UI,
Phantom-Ecken-Fix, Front-View 9:16 Wide-Angle-Framing & manuelles GK-Dive-Override.

100 % offline — keine Live-HTTP-Calls!
"""
from __future__ import annotations

import asyncio
import copy
import json
import sys
from pathlib import Path
from typing import Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from api.main import app
from engine.pipeline.core import director_prefill
from engine.pipeline.core.sportmonks_connector import (
    convert_sportmonks_goal_to_playbook,
    sportmonks_fixture_to_goal_events,
)
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from tests.test_paket_i1_sportmonks_connector import _build_mock_werder_gladbach_fixture


def _asgi_get(asgi_app, path: str, query_string: str = "") -> Tuple[int, bytes]:
    """Ruft die echte FastAPI/Starlette-ASGI-App 100 % offline ohne httpx-Abhängigkeit auf."""
    status_code = 500
    body_chunks: list[bytes] = []

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            body_chunks.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string.encode("utf-8"),
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    asyncio.run(asgi_app(scope, _receive, _send))
    return status_code, b"".join(body_chunks)


def test_i2_phantom_corner_fix_and_play_break():
    """
    Bugfix #1:
    - 90+2' Füllkrug (effektive Minute 92) nach 89'-Ecke (Gap = 3 Min > 1) -> KEINE Phantom-Ecke, sondern open_play!
    - 38' Dinkçi (effektive Minute 38) nach 37'-Ecke (Gap = 1 Min <= 1) + Parade -> bleibt corner + rebound!
    - Spielunterbrechung (Offside/Foul) zwischen Ecke (60') und Tor (61') -> unterbricht Kette sauber!
    """
    fx = _build_mock_werder_gladbach_fixture()
    goals = sportmonks_fixture_to_goal_events(
        fx,
        team_sprite_overrides={"Borussia M'gladbach": "vfb_stuttgart"},
        view="front_view",
        project_root=ROOT,
    )
    assert len(goals) == 6

    # 38' Dinkçi: echte Ecke + Abpraller (37' -> 38', Gap = 1 Min)
    g_dinkci = goals[1]
    assert g_dinkci.minute == "38'"
    assert g_dinkci.event_type == "corner"
    assert g_dinkci.play_pattern == "from_corner"
    assert g_dinkci.is_rebound is True
    pb_dinkci = convert_sportmonks_goal_to_playbook(g_dinkci, project_root=ROOT)
    assert pb_dinkci["playbook_type"] == "corner"
    assert pb_dinkci.get("has_followup") is True

    # 90+2' Füllkrug: 89'-Ecke ist 3 echte Minuten her -> sauberes open_play!
    g_fullkrug = goals[5]
    assert g_fullkrug.minute == "90+2'"
    assert g_fullkrug.event_type == "open_play"
    assert g_fullkrug.play_pattern == "regular_play"
    pb_fullkrug = convert_sportmonks_goal_to_playbook(g_fullkrug, project_root=ROOT)
    assert pb_fullkrug["playbook_type"] == "open_play"

    # Zusatz-Guard: Spielunterbrechung (Offside) zwischen 60'-Ecke und 61'-Tor -> KEINE Ecke!
    fx_break = copy.deepcopy(fx)
    fx_break["events"] = [
        {
            "id": 999,
            "participant_id": 82,
            "type_id": 14,
            "player_id": 110,
            "player_name": "Niclas Füllkrug",
            "related_player_id": None,
            "related_player_name": None,
            "result": "1-0",
            "info": "Right foot shot",
            "minute": 61,
            "extra_minute": None,
            "sort_order": 1,
            "type": {"id": 14, "name": "Goal", "code": "goal"},
            "subtype": {"id": 1522, "name": "Right foot shot", "code": "right-foot-shot"},
        }
    ]
    fx_break["comments"] = [
        {"id": 1, "minute": 60, "extra_minute": None, "order": 1, "is_goal": False,
         "comment": "Corner awarded to Werder Bremen."},
        {"id": 2, "minute": 60, "extra_minute": None, "order": 2, "is_goal": False,
         "comment": "Offside, Werder Bremen. Niclas Füllkrug is caught offside."},
        {"id": 3, "minute": 61, "extra_minute": None, "order": 3, "is_goal": True,
         "comment": "Goal! Niclas Füllkrug scores for Werder Bremen with a right-footed shot from the center of the box into the bottom right corner."},
    ]
    goals_break = sportmonks_fixture_to_goal_events(
        fx_break,
        team_sprite_overrides={"Borussia M'gladbach": "vfb_stuttgart"},
        view="front_view",
        project_root=ROOT,
    )
    assert len(goals_break) == 1
    assert goals_break[0].event_type == "open_play"
    assert goals_break[0].play_pattern == "regular_play"


def _sample_ball_x_at_time(tl: dict, target_t: float) -> float:
    """Liest die Ball-X-Position aus `tl['props'][*]['mode_timeline']` zum Zeitpunkt `target_t`."""
    ball_prop = next(
        p for p in (tl.get("props") or [])
        if "ball" in str(p.get("prop_id") or p.get("prop_entity_id") or "").lower()
    )
    best_x = 1280.0
    best_dt = 1e9
    for seg in ball_prop.get("mode_timeline") or []:
        t0 = float(seg.get("t_start", 0.0))
        t1 = float(seg.get("t_end", t0))
        pos_list = (seg.get("anim") or {}).get("pos") or []
        for kf in pos_list:
            kf_t = float(kf.get("t", 0.0))
            abs_t = kf_t if (t0 <= kf_t <= t1 + 0.05) else (t0 + kf_t)
            dt = abs(abs_t - target_t)
            if dt < best_dt:
                best_dt = dt
                best_x = float(kf["x"])
    return best_x


def _all_ball_positions(tl: dict) -> list[float]:
    ball_prop = next(
        p for p in (tl.get("props") or [])
        if "ball" in str(p.get("prop_id") or p.get("prop_entity_id") or "").lower()
    )
    xs: list[float] = []
    for seg in ball_prop.get("mode_timeline") or []:
        for kf in (seg.get("anim") or {}).get("pos") or []:
            xs.append(float(kf["x"]))
    return xs


def test_i2_front_view_9_16_wide_shooter_stays_inside_frame():
    """
    Bugfix #2:
    78' Franck Honorat (end_y=64, rechte Strafraumseite) in front_view 9:16:
    Die Kamera muss am Schusskontaktpunkt dem Schützen folgen (kein harter [1240..1360]-Clamp!),
    sodass Honorat komplett mit ausreichend Randabstand im 9:16-Viewport bleibt.
    """
    fx = _build_mock_werder_gladbach_fixture()
    goals = sportmonks_fixture_to_goal_events(
        fx,
        team_sprite_overrides={"Borussia Mönchengladbach": "vfb_stuttgart"},
        view="front_view",
        aspect_ratio="9:16",
        project_root=ROOT,
    )
    g_honorat = goals[3]  # 78' Honorat, end_y=64
    assert g_honorat.end_y == 64.0
    pb = convert_sportmonks_goal_to_playbook(g_honorat, project_root=ROOT)
    tl = generate_timeline_from_playbook(pb)

    cam_track = tl.get("camera_track") or tl.get("camera") or []
    assert len(cam_track) >= 2

    # Finde den gepinnten Kick-Keyframe im Camera-Track
    pinned_kfs = [kf for kf in cam_track if kf.get("pin_camera") is True]
    assert len(pinned_kfs) >= 1, "Weiter Außen-Schuss in front_view muss am Schusskontakt gepinnt sein!"
    kick_kf = pinned_kfs[0]
    cam_x = float(kick_kf["x"])
    zoom = float(kick_kf.get("zoom", 1.25))
    half_vis_w = ((1440.0 * (9.0 / 16.0)) / zoom) / 2.0

    # Ball-X exakt zum Zeitpunkt kick_kf["t"]
    t_k = float(kick_kf["t"])
    kick_bx = _sample_ball_x_at_time(tl, t_k)

    assert kick_bx > 1550.0, f"Erwartet rechter Außen-Schuss (>1550px), war {kick_bx}"
    assert cam_x > 1360.0, f"Alter harter 1360-Clamp darf nicht mehr greifen! cam_x={cam_x}"
    right_edge = cam_x + half_vis_w
    left_edge = cam_x - half_vis_w
    assert kick_bx <= right_edge - 100.0, (
        f"Schütze bei x={kick_bx:.1f} zu nah am rechten 9:16-Rand {right_edge:.1f} (cam_x={cam_x}, half_w={half_vis_w:.1f})"
    )
    assert kick_bx >= left_edge + 100.0

    # Symmetrie-Check: Linker Außen-Schuss (end_y=36) bleibt links sauber im 9:16-Frame!
    g_left = copy.deepcopy(g_honorat)
    g_left.end_y = 36.0
    g_left.start_y = 44.0
    pb_left = convert_sportmonks_goal_to_playbook(g_left, project_root=ROOT)
    tl_left = generate_timeline_from_playbook(pb_left)
    cam_left = tl_left.get("camera_track") or tl_left.get("camera") or []
    pinned_left = [kf for kf in cam_left if kf.get("pin_camera") is True]
    assert len(pinned_left) >= 1
    lkf = pinned_left[0]
    l_cam_x = float(lkf["x"])
    l_half_w = ((1440.0 * (9.0 / 16.0)) / float(lkf.get("zoom", 1.25))) / 2.0
    assert l_cam_x < 1240.0, f"Alter harter 1240-Clamp darf links nicht greifen! cam_x={l_cam_x}"
    l_kick_bx = _sample_ball_x_at_time(tl_left, float(lkf["t"]))
    assert l_kick_bx >= (l_cam_x - l_half_w) + 100.0


def test_i2_backend_director_prefill_endpoint_and_ui_assets(tmp_path, monkeypatch):
    """
    TestClient-äquivalenter ASGI-Aufruf gegen `GET /api/sportmonks/fixture/19735100?source=sample`
    (100 % offline mit lokalem Mock-Sample), inkl. Sequencer-Tracks in 2560x1440 Canvas-Pixeln,
    Lineups & Static JS Asset.
    """
    sample_file = tmp_path / "sportmonks_sample_fixture.json"
    sample_file.write_text(
        json.dumps({"data": _build_mock_werder_gladbach_fixture()}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(director_prefill, "_sample_fixture_path", lambda root: sample_file)

    status, raw_body = _asgi_get(
        app,
        "/api/sportmonks/fixture/19735100",
        "source=sample&view=front_view",
    )
    assert status == 200
    data = json.loads(raw_body.decode("utf-8"))

    assert data["fixture_id"] == 19735100
    assert data["source"] == "sample"
    assert data["home_name"] == "Werder Bremen"
    assert data["away_name"] == "Borussia Mönchengladbach"
    assert data["score_display"] == "3:3"
    assert len(data["goals"]) == 6

    # Prüfe Struktur aller 6 Tore
    expected_types = ["penalty", "corner", "open_play", "open_play", "open_play", "open_play"]
    for idx, exp_t in enumerate(expected_types):
        g = data["goals"][idx]
        assert g["playbook_type"] == exp_t
        assert g["playbook"]["playbook_type"] == exp_t
        assert g["commentary"], f"Goal #{idx + 1} muss Original-Commentary enthalten"
        assert g["playbook"].get("player_display_overrides"), "Display-Overrides müssen vorhanden sein"
        if exp_t == "open_play":
            tracks = g["sequencer_tracks"]
            assert tracks and len(tracks) >= 1
            for tk, t_obj in tracks.items():
                sp = t_obj["spawn_pos"]
                assert 60 <= sp["x"] <= 2500 and 220 <= sp["y"] <= 1400, f"Track {tk} nicht in 2560x1440 Pixeln: {sp}"
                assert len(t_obj["actions"]) >= 1

    # Prüfe beide Startelfen
    assert set(data["lineups"].keys()) == {"home", "away"}
    assert data["lineups"]["home"]["formation"] == "4-2-3-1"
    assert data["lineups"]["away"]["formation"] == "3-4-2-1"
    assert len(data["lineups"]["home"]["playbook"]["cast"]["home_team"]["players"]) == 10
    assert len(data["lineups"]["away"]["playbook"]["cast"]["home_team"]["players"]) == 10

    # Prüfe ausgeliefertes Frontend-JS & Director-UI-HTML über echte ASGI-Routes
    status_js, body_js = _asgi_get(app, "/static/sportmonks_prefill.js")
    assert status_js == 200
    js_text = body_js.decode("utf-8")
    assert "window.SportmonksPrefill" in js_text
    assert "applyMetadataToPayload" in js_text

    status_html, body_html = _asgi_get(app, "/")
    assert status_html == 200
    html_text = body_html.decode("utf-8")
    assert "sportmonks_import_panel" in html_text
    assert "/static/sportmonks_prefill.js" in html_text


def test_i2_penalty_manual_gk_dive_left_override():
    """
    27' Kevin Diks Elfmeter (`target='goal_right_down'`, `is_goal=True`) +
    simulierter UI-Override `gk_dive='left'`:
    Torwart muss tatsächlich nach SCREEN-LINKS abtauchen (`gk_jump_r`, negative route x),
    während der Ball rechts unten (`x > 1350`) einschlägt!
    """
    fx = _build_mock_werder_gladbach_fixture()
    goals = sportmonks_fixture_to_goal_events(
        fx,
        team_sprite_overrides={"Borussia Mönchengladbach": "vfb_stuttgart"},
        view="front_view",
        project_root=ROOT,
    )
    pb = convert_sportmonks_goal_to_playbook(goals[0], project_root=ROOT)
    assert pb["playbook_type"] == "penalty"
    assert pb["target"] == "goal_right_down"
    assert pb["is_goal"] is True

    # Manueller Director-UI-Override: TW wirft sich nach links (falsche Ecke!)
    pb["gk_dive"] = "left"
    tl = generate_timeline_from_playbook(pb)

    gk_pid = pb["cast"]["gk"]
    gk_ent = next(
        (e for e in tl["entities"] if e.get("player_id") == gk_pid or e.get("entity_id") == "gk"),
        None,
    )
    assert gk_ent is not None
    gk_actions = gk_ent.get("actions") or []
    jump_act = next((a for a in gk_actions if "gk_jump_r" in str(a.get("action_id", ""))), None)
    assert jump_act is not None, f"Erwartet gk_jump_r (Dive nach links), war {[a.get('action_id') for a in gk_actions]}"
    routes = jump_act.get("routes") or []
    min_route_x = min(float(r.get("x", 0.0)) for r in routes)
    assert min_route_x < -40.0, f"TW muss sich nach Screen-Links bewegen (min_route_x={min_route_x})"

    # Ball muss weiterhin nach rechts unten fliegen!
    max_ball_x = max(_all_ball_positions(tl))
    assert max_ball_x > 1350.0, f"Ball sollte rechts einschlagen (>1350px), max_x={max_ball_x}"

    # Display-Overrides bleiben sauber erhalten
    assert pb["player_display_overrides"][pb["cast"]["shooter"]]["name"] == "Kevin Diks"
    assert pb["player_display_overrides"][pb["cast"]["gk"]]["name"] == "Karl Hein"
