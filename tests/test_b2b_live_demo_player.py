"""
Test Suite: B2B Live-Ticker Demo (HTML5/Canvas Web-Player Weg 2)
================================================================
Verifiziert Endpunkte, Bundle-Kompilierung, Multi-Angle-Support,
SFX-Cues, White-Labeling und HTML5-Canvas-Auslieferung.
"""

import pytest
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from api.main import (
    get_live_demo_scenarios,
    get_live_demo_bundle,
    live_demo_player,
)
from engine.pipeline.live_demo_service import SHOWCASE_SCENARIOS, build_live_demo_bundle


@pytest.mark.anyio
async def test_live_demo_scenarios_catalog():
    """Prüft, ob alle 9 Showcase-Szenarien sauber mit Metadaten ausgeliefert werden."""
    resp = await get_live_demo_scenarios()
    assert resp["status"] == "ok"
    scenarios = resp["scenarios"]
    assert len(scenarios) == 9

    scenario_ids = [s["id"] for s in scenarios]
    assert "real_bundesliga_stuttgart_goal" in scenario_ids
    assert "real_bundesliga_undav_goal" in scenario_ids
    assert "rebound_post_tapin" in scenario_ids
    assert "rebound_gk_fumble" in scenario_ids
    assert "shot_deflected_goal" in scenario_ids
    assert "through_ball_16m" in scenario_ids
    assert "chip_over_gk" in scenario_ids
    assert "freekick_layoff" in scenario_ids
    assert "penalty_panenka" in scenario_ids

    # Struktur jedes Eintrags validieren
    for sc in scenarios:
        assert "title" in sc and len(sc["title"]) > 0
        assert "category" in sc
        assert "description" in sc
        assert "scorer" in sc
        assert "available_views" in sc
        assert "front_view" in sc["available_views"]
        assert "side_view" in sc["available_views"]


@pytest.mark.anyio
async def test_live_demo_bundle_rebound_post_tapin_front_and_side():
    """Prüft Bundle-Kompilierung für Pfostenschuss-Abstauber in Front & Side View."""
    # 1. Front View
    bundle_front = await get_live_demo_bundle("rebound_post_tapin", view="front_view", brand="@KICKBASE")
    assert bundle_front["status"] == "ok"
    assert bundle_front["view"] == "front_view"
    assert bundle_front["brand"] == "@KICKBASE"
    assert bundle_front["compile_time_ms"] > 0
    assert bundle_front["payload_size_kb"] < 100.0  # Ultra-leichtgewichtig < 100 KB
    assert "/assets/backgrounds/" in bundle_front["background"]
    assert len(bundle_front["layers"]) > 0

    # Ball Track validieren
    ball = bundle_front["ball"]
    assert ball is not None
    assert len(ball["keyframes"]) > 5
    assert "x" in ball["keyframes"][0] and "y" in ball["keyframes"][0] and "z" in ball["keyframes"][0]

    # SFX Cues validieren
    cues = bundle_front["audio_cues"]
    assert len(cues) > 0
    cue_ids = [c["cue_id"] for c in cues]
    assert any("post" in cid or "crossbar" in cid or "kick" in cid for cid in cue_ids)
    for c in cues:
        assert c["src"].startswith(("/assets/sfx/", "/assets/audio/custom/"))
        assert c["volume"] > 0

    # 2. Side View
    bundle_side = await get_live_demo_bundle("rebound_post_tapin", view="side_view", brand="@LIGAINSIDER")
    assert bundle_side["status"] == "ok"
    assert bundle_side["view"] == "side_view"
    assert "side" in bundle_side["background"].lower()
    assert len(bundle_side["layers"]) > 0


@pytest.mark.anyio
async def test_live_demo_bundle_shot_deflected_goal():
    """Prüft das abgefälschte Tor (Deflection) auf Badge, Grätsch-SFX und Metadaten."""
    bundle = await get_live_demo_bundle("shot_deflected_goal", view="front_view")
    ge = bundle["goal_event"]
    assert ge["finish_label"] == "ABGEFÄLSCHT"
    assert ge["is_deflected"] is True
    assert "ABGEFÄLSCHT" in ge["badge_text"]
    assert ge["scorer"] == "Deniz Undav"

    # Audio-Cues müssen Grätsche oder Schuss enthalten
    cue_ids = [c["cue_id"] for c in bundle["audio_cues"]]
    assert any("tackle" in cid or "slide" in cid or "deflect" in cid or "wall" in cid or "kick" in cid for cid in cue_ids)


@pytest.mark.anyio
async def test_live_demo_bundle_rebound_gk_fumble():
    """Prüft das TW-Abklatscher-Szenario auf Abstauber-Badge und TW-SFX."""
    bundle = await get_live_demo_bundle("rebound_gk_fumble", view="front_view")
    ge = bundle["goal_event"]
    assert ge["finish_label"] == "ABSTAUBER"
    assert ge["is_rebound"] is True
    assert "ABSTAUBER" in ge["badge_text"]

    cue_ids = [c["cue_id"] for c in bundle["audio_cues"]]
    assert any("gk" in cid or "deflect" in cid or "kick" in cid for cid in cue_ids)


@pytest.mark.anyio
async def test_live_demo_bundle_real_bundesliga_goals():
    """Prüft reale StatsBomb Bundesliga-Tore (Führich 39' & Undav 56')."""
    # Führich Tor (39')
    b_fuehrich = await get_live_demo_bundle("real_bundesliga_stuttgart_goal", view="front_view")
    assert b_fuehrich["goal_event"]["scorer"] == "Chris Führich"
    assert len(b_fuehrich["layers"]) >= 15

    # Undav Tor (56')
    b_undav = await get_live_demo_bundle("real_bundesliga_undav_goal", view="side_view")
    assert b_undav["goal_event"]["scorer"] == "Deniz Undav"
    assert len(b_undav["layers"]) >= 15


@pytest.mark.anyio
async def test_live_demo_bundle_in_memory_caching():
    """Prüft, ob zweite Abfragen aus dem In-Memory-Cache in < 5ms beantwortet werden."""
    # Erstabfrage (initialisiert Cache)
    _ = await get_live_demo_bundle("through_ball_16m", view="front_view", brand="@TEST")
    # Zweitabfrage (Cache-Hit)
    cached = await get_live_demo_bundle("through_ball_16m", view="front_view", brand="@TEST")
    assert cached["from_cache"] is True
    assert cached["compile_time_ms"] < 5.0


@pytest.mark.anyio
async def test_live_demo_html_page_served():
    """Verifiziert, dass /live-demo die HTML5-Canvas-Oberfläche fehlerfrei ausliefert."""
    response = await live_demo_player()
    assert response.status_code == 200
    assert "live_demo.html" in str(response.path)

    # Inhaltliche Prüfung der ausgelieferten Datei
    content = Path(response.path).read_text(encoding="utf-8")
    assert "id=\"gameCanvas\"" in content
    assert "id=\"viewFrontBtn\"" in content
    assert "id=\"viewSideBtn\"" in content
    assert "id=\"timelineScrubber\"" in content
    assert "data-brand=\"@LIGAINSIDER\"" in content
    assert "data-brand=\"@KICKBASE\"" in content
    assert "renderFrame" in content


def test_dynamic_painters_z_sort_and_55_deg_shadow():
    """Prüft, ob alle Layer 55°-Schattenkonfiguration und Z-Index besitzen."""
    bundle = build_live_demo_bundle("rebound_post_tapin", view="front_view")
    for layer in bundle["layers"]:
        # Shadow Config prüfen
        shadow = layer.get("shadow", {})
        assert shadow.get("enabled") is True
        assert shadow.get("angle_deg") == 55.0
        assert shadow.get("squash") == 0.35

        # Keyframes müssen ground_y für Z-Sorting enthalten
        kfs = layer.get("keyframes", [])
        if kfs:
            assert "ground_y" in kfs[0]

        # Sprite-Fallback darf niemals leer sein
        assert layer.get("fallback_sprite") is not None
        assert layer["fallback_sprite"].startswith("/assets/")

    # Kamera Keyframes prüfen
    cam_kfs = bundle["camera"]["keyframes"]
    assert len(cam_kfs) > 0
    zooms = [k["zoom"] for k in cam_kfs]
    assert max(zooms) >= 1.5  # Celebration Close-Up aktiv
