# tests/test_special_goal_scenarios.py
"""
Test Suite for OverTurbo Special Goal Scenarios:
================================================
1. Szenario C: Abgefälschter Schuss / Deflection (shot_modifier = "deflected")
2. Szenario B: Torwartfehler / Abklatscher -> Abstauber-Tor (gk_block -> Goal)
3. Szenario A: Pfostenschuss -> Abpraller -> Abstauber-Tor (miss_post -> Goal)
4. Hero-Deduplizierung im 360-Resolver (freeze_frame_resolver.py)
5. Scene Lab Blueprint Validation (rebound_post_tapin, rebound_gk_fumble, shot_deflected_goal)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Any

import pytest

from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.core.statsbomb_connector import StatsBombConnector
from engine.pipeline.core.audio_sfx import extract_audio_cues_from_timeline
from engine.pipeline.resolvers.freeze_frame_resolver import resolve_freeze_frame_ambient_actors, extract_freeze_frame_snapshots
from config.path_resolver import load_paths_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_DIR = PROJECT_ROOT / "config" / "scenarios"


class TestSpecialGoalScenarios:

    # =========================================================================
    # 1. SZENARIO C: ABGEFÄLSCHTER SCHUSS / DEFLECTION
    # =========================================================================
    def test_scenario_c_deflection_connector_and_ingest(self):
        """Prüft, dass deflektierte Schüsse im Connector und Ingest sauber als deflected erkannt werden."""
        payload = MatchEventPayload(
            event_id="test_deflection",
            event_type="open_play",
            shot_modifier="deflected",
            is_deflected=True,
            start_x=92.0,
            start_y=40.0,
            target="goal_right_corner",
            outcome="goal",
            shooter_id="undav",
            passer_id="fuehrich",
            defender_id="veljkovic",
            goalkeeper_id="hein",
            home_team="vfb_stuttgart",
            away_team="werder_bremen",
            attacking_team="vfb_stuttgart",
            defending_team="werder_bremen",
        )
        pb = convert_match_event_to_playbook(payload)
        steps = pb.get("steps", [])
        assert len(steps) >= 1
        finish_step = steps[-1]
        assert finish_step.get("shot_modifier") == "deflected"
        assert finish_step.get("secondary_actor") == "veljkovic"  # Defender grätscht

    def test_scenario_c_deflection_physics_continuity_and_audio(self):
        """Validiert C0-Stetigkeit am Abfälschpunkt, Defender-Slide, 'ABGEFÄLSCHT'-Label und wall_hit-Cue."""
        payload = MatchEventPayload(
            event_id="test_deflection_physics",
            event_type="open_play",
            shot_modifier="deflected",
            is_deflected=True,
            start_x=90.0,
            start_y=40.0,
            target="goal_right_corner",
            outcome="goal",
            shooter_id="undav",
            defender_id="veljkovic",
            goalkeeper_id="hein",
            home_team="vfb_stuttgart",
            away_team="werder_bremen",
            view="front_view",
        )
        pb = convert_match_event_to_playbook(payload)
        tl = generate_timeline_from_playbook(pb)

        # 1. Goal Event Badge
        goal_ev = tl.get("goal_event", {})
        assert goal_ev.get("is_goal") is True
        assert goal_ev.get("finish_label") == "ABGEFÄLSCHT"
        assert goal_ev.get("shot_modifier") == "deflected"
        t_deflect = goal_ev.get("t_deflect")
        assert t_deflect is not None and t_deflect > 0.0

        # 2. Defender Block-Aktion eingeplant (body_block = receive_l/r Standard oder slide_tackle; niemals wall_jump/jump_block)
        def_ent = next((e for e in tl.get("entities", []) if "veljkovic" in str(e.get("entity_id", "")).lower()), None)
        assert def_ent is not None, "Abfälschender Verteidiger veljkovic muss in entities existieren"
        def_act_ids = [act.get("action_id", "") for act in def_ent.get("actions", [])]
        assert any(a in ("receive_l", "receive_r", "slide_tackle") for a in def_act_ids), f"Verteidiger muss Block-Aktion ausführen, erhielt: {def_act_ids}"
        assert not any(a in ("jump_block", "wall_jump") for a in def_act_ids), "Niemals Mauersprung im offenen Spiel"

        # 3. C0-Stetigkeit der Balltrajektorie am Abfälschpunkt (0.0px Teleport)
        ball_prop = next((p for p in tl.get("props", []) if "ball" in str(p.get("prop_id", "")).lower()), None)
        assert ball_prop is not None
        modes = ball_prop.get("mode_timeline", [])
        assert len(modes) >= 2, "Abgefälschter Schuss muss mindestens 2 Ballphasen haben"

        deflect_mode_idx = next(i for i, m in enumerate(modes) if abs(m["t_end"] - t_deflect) < 0.05)
        seg1 = modes[deflect_mode_idx]       # Schuss bis Verteidiger
        seg2 = modes[deflect_mode_idx + 1]   # Bogenlampe ins Tor
        seg1_end = seg1["anim"]["pos"][-1]
        seg2_start = seg2["anim"]["pos"][0]
        assert abs(seg1_end["x"] - seg2_start["x"]) < 0.001, "C0-Stetigkeit X verletzt am Abfälschpunkt"
        assert abs(seg1_end["y"] - seg2_start["y"]) < 0.001, "C0-Stetigkeit Y verletzt am Abfälschpunkt"
        assert abs(seg1["t_end"] - seg2["t_start"]) < 0.001, "Zeitstempel am Abfälschpunkt muss identisch sein"

        # 4. Audio Cue: wall_hit beim Abfälschen
        cues = extract_audio_cues_from_timeline(tl, project_root=PROJECT_ROOT)
        wall_cues = [c for c in cues if c.get("cue_id") == "wall_hit"]
        assert len(wall_cues) >= 1, "wall_hit SFX muss beim Abfälschen ausgelöst werden"
        assert abs(wall_cues[0]["t_start"] - t_deflect) < 0.05

    # =========================================================================
    # 2. SZENARIO B: TORWARTFEHLER / ABKLATSCHER -> ABSTAUBER-TOR
    # =========================================================================
    def test_scenario_b_gk_rebound_sequence_compilation(self):
        """Prüft die 2-Stufen-Sequenz-Kompilierung (Step 1: gk_block -> Step 2: tap_in)."""
        payload = MatchEventPayload(
            event_id="test_gk_fumble",
            event_type="open_play",
            shot_modifier="rebound_gk",
            is_rebound=True,
            initial_shot_outcome="gk_block",
            initial_shooter_id="stiller",
            initial_start_x=94.0,
            initial_start_y=38.0,
            start_x=94.0,
            start_y=38.0,
            end_x=109.0,
            end_y=41.0,
            target="goal_left_down",
            outcome="goal",
            shooter_id="undav",
            passer_id="stiller",
            goalkeeper_id="bredlow",
            home_team="vfb_stuttgart",
            away_team="werder_bremen",
            view="front_view",
        )
        pb = convert_match_event_to_playbook(payload)
        steps = pb.get("steps", [])
        assert len(steps) == 3, "Rebound-Sequenz muss 3 Schritte haben (Urschuss + Einlauf + Tap-In)"

        step1, step_run, step2 = steps[0], steps[1], steps[2]
        assert step1.get("actor") == "stiller"
        assert step1.get("outcome") == "gk_block"
        assert step_run.get("step_type") == "run"
        assert step_run.get("actor") == "undav"
        assert step2.get("actor") == "undav"
        assert step2.get("finish_type") == "tap_in"
        assert step2.get("action_override") is None
        assert step2.get("outcome") == "goal"

    def test_scenario_b_gk_freeze_rule_zero_drift(self):
        """Validiert die Keeper Freeze Rule: 0.000px Drift des liegenden Torwarts während des Abstaubers."""
        payload = MatchEventPayload(
            event_id="test_gk_freeze_zero_drift",
            event_type="open_play",
            shot_modifier="rebound_gk",
            is_rebound=True,
            initial_shot_outcome="gk_block",
            initial_shooter_id="stiller",
            start_x=94.0,
            start_y=38.0,
            end_x=109.0,
            end_y=41.0,
            target="goal_left_down",
            outcome="goal",
            shooter_id="undav",
            goalkeeper_id="bredlow",
            home_team="vfb_stuttgart",
            away_team="werder_bremen",
            view="front_view",
        )
        pb = convert_match_event_to_playbook(payload)
        tl = generate_timeline_from_playbook(pb)

        # 1. Goal Event Badge
        goal_ev = tl.get("goal_event", {})
        assert goal_ev.get("finish_label") == "ABSTAUBER"
        assert goal_ev.get("is_rebound") is True

        # 2. Torwart-Entität prüfen: muss nach Hechtsprung/Block am Boden einfrieren
        gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower() or "bredlow" in str(e.get("player_id", "")).lower()), None)
        assert gk_ent is not None, "Keeper bredlow muss in entities existieren"
        acts = gk_ent.get("actions", [])
        assert len(acts) >= 2, "Keeper muss Block-Aktion und Folge-Zustand haben"

        # Prüfe, dass der Torwart nach der Block-Aktion keine unkontrollierten Drifts ausführt
        last_act = acts[-1]
        assert any(k in last_act.get("action_id", "").lower() for k in ("sit", "idle", "freeze", "ground"))
        routes = last_act.get("routes", [])
        if routes:
            assert abs(routes[0]["x"] - routes[-1]["x"]) < 0.001, "Keeper Freeze Rule verletzt: X-Drift erkannt"
            assert abs(routes[0]["y"] - routes[-1]["y"]) < 0.001, "Keeper Freeze Rule verletzt: Y-Drift erkannt"

    # =========================================================================
    # 3. SZENARIO A: PFOSTENSCHUSS -> ABPRALLER -> ABSTAUBER-TOR
    # =========================================================================
    def test_scenario_a_post_anchor_exact_coordinates_front_view(self):
        """Validiert, dass ein Pfostenschuss in front_view strikt auf den realen Pfosten zielt."""
        payload = MatchEventPayload(
            event_id="test_post_anchor_front",
            event_type="open_play",
            shot_modifier="rebound_post",
            is_rebound=True,
            initial_shot_outcome="miss_post",
            initial_shooter_id="guirassy",
            initial_target="goal_left_down",  # Linker Pfosten
            start_x=96.0,
            start_y=38.0,
            end_x=109.0,
            end_y=42.0,
            target="goal_right_corner",
            outcome="goal",
            shooter_id="undav",
            goalkeeper_id="bredlow",
            home_team="vfb_stuttgart",
            away_team="werder_bremen",
            view="front_view",
        )
        pb = convert_match_event_to_playbook(payload)
        tl = generate_timeline_from_playbook(pb)

        # 1. Post Timestamp & Metadata
        goal_ev = tl.get("goal_event", {})
        assert goal_ev.get("finish_label") == "ABSTAUBER"
        t_post = goal_ev.get("t_post") or tl.get("metadata", {}).get("t_post")
        assert t_post is not None and t_post > 0.0

        # 2. Exakter Pfostenkontakt in front_view: linker Pfosten x=1090.5
        ball_prop = next((p for p in tl.get("props", []) if "ball" in str(p.get("prop_id", "")).lower()), None)
        assert ball_prop is not None
        modes = ball_prop.get("mode_timeline", [])
        post_mode_idx = next(i for i, m in enumerate(modes) if abs(m["t_end"] - t_post) < 0.05)
        seg1 = modes[post_mode_idx]       # Urschuss zum Pfosten
        seg1_impact = seg1["anim"]["pos"][-1]
        assert abs(seg1_impact["x"] - 1090.5) <= 1.0, f"Pfostenschuss verfehlt linken Pfosten-Anker: x={seg1_impact['x']}, erwartet 1090.5"

        # 3. C0-Stetigkeit am Pfostenabprall-Punkt
        seg2 = modes[post_mode_idx + 1]   # Rebound-Flug zum Abstauber
        seg2_start = seg2["anim"]["pos"][0]
        assert abs(seg1_impact["x"] - seg2_start["x"]) < 0.001
        assert abs(seg1_impact["y"] - seg2_start["y"]) < 0.001
        assert abs(seg1["t_end"] - seg2["t_start"]) < 0.001

        # 4. Metallischer Ping Audio-Cue
        cues = extract_audio_cues_from_timeline(tl, project_root=PROJECT_ROOT)
        post_cues = [c for c in cues if c.get("cue_id") == "post_crossbar_hit"]
        assert len(post_cues) >= 1, "post_crossbar_hit Audio-Cue muss ausgelöst werden"
        assert abs(post_cues[0]["t_start"] - t_post) < 0.05

    def test_scenario_a_post_anchor_side_view_parity(self):
        """Validiert die Pfosten-Anker-Koordinate in side_view (Home Goal x=375.0)."""
        payload = MatchEventPayload(
            event_id="test_post_anchor_side",
            event_type="open_play",
            shot_modifier="rebound_post",
            is_rebound=True,
            initial_shot_outcome="miss_post",
            initial_shooter_id="guirassy",
            initial_target="goal_left_down",
            start_x=96.0,
            start_y=38.0,
            end_x=109.0,
            end_y=42.0,
            target="goal_right_corner",
            outcome="goal",
            shooter_id="undav",
            goalkeeper_id="bredlow",
            home_team="vfb_stuttgart",
            away_team="werder_bremen",
            view="side_view",
            target_goal_side="home",
        )
        pb = convert_match_event_to_playbook(payload)
        tl = generate_timeline_from_playbook(pb)

        ball_prop = next((p for p in tl.get("props", []) if "ball" in str(p.get("prop_id", "")).lower()), None)
        assert ball_prop is not None
        modes = ball_prop.get("mode_timeline", [])
        t_post = tl.get("goal_event", {}).get("t_post") or tl.get("metadata", {}).get("t_post")
        assert t_post is not None
        post_mode_idx = next(i for i, m in enumerate(modes) if abs(m["t_end"] - t_post) < 0.05)
        seg1_impact = modes[post_mode_idx]["anim"]["pos"][-1]
        # In side_view home goal ist left_post_goalline x=375.0
        assert abs(seg1_impact["x"] - 375.0) <= 2.0, f"Pfostenschuss in side_view verfehlt Pfosten-Anker: x={seg1_impact['x']}, erwartet 375.0"

    # =========================================================================
    # 4. HERO-DEDUPLIZIERUNG IM 360-RESOLVER
    # =========================================================================
    def test_hero_deduplication_in_freeze_frame_resolver(self):
        """Stellt sicher, dass alle Hero-Spieler (Schütze 1 & 2, Passgeber, Verteidiger) aus Ambient-Spawns gefiltert werden."""
        # Konstruiere ein Rebound-Playbook mit StatsBomb 360 Freeze Frame Snapshots
        payload = MatchEventPayload(
            event_id="test_hero_dedup",
            event_type="open_play",
            shot_modifier="rebound_post",
            is_rebound=True,
            initial_shot_outcome="miss_post",
            initial_shooter_id="guirassy",
            initial_start_x=96.0,
            initial_start_y=38.0,
            start_x=96.0,
            start_y=38.0,
            end_x=109.0,
            end_y=42.0,
            target="goal_right_corner",
            outcome="goal",
            shooter_id="undav",
            passer_id="guirassy",
            defender_id="stark",
            goalkeeper_id="bredlow",
            home_team="vfb_stuttgart",
            away_team="werder_bremen",
            freeze_frame_t0=[
                {"location": [96.0, 38.0], "teammate": True, "player_id": "guirassy"},
                {"location": [108.0, 42.0], "teammate": True, "player_id": "undav"},
                {"location": [118.0, 40.0], "teammate": False, "player_id": "bredlow", "keeper": True},
                {"location": [105.0, 38.0], "teammate": False, "player_id": "stark"},
                {"location": [85.0, 20.0], "teammate": True, "player_id": "ambient_mid"},
                {"location": [88.0, 55.0], "teammate": False, "player_id": "ambient_def"},
            ],
            freeze_frame_t1=[
                {"location": [97.0, 39.0], "teammate": True, "player_id": "guirassy"},
                {"location": [109.0, 42.0], "teammate": True, "player_id": "undav"},
                {"location": [118.0, 40.0], "teammate": False, "player_id": "bredlow", "keeper": True},
                {"location": [106.0, 39.0], "teammate": False, "player_id": "stark"},
                {"location": [86.0, 21.0], "teammate": True, "player_id": "ambient_mid"},
                {"location": [89.0, 54.0], "teammate": False, "player_id": "ambient_def"},
            ],
            view="front_view",
        )
        pb = convert_match_event_to_playbook(payload)
        tl = generate_timeline_from_playbook(pb)

        # Ermittle alle Hero-Player IDs
        hero_ids = {"guirassy", "undav", "bredlow", "stark"}

        # Prüfe alle generierten Ambient-Entities (durch Freeze Frame Resolver generiert)
        entities = tl.get("entities", [])
        ambient_entities = [e for e in entities if "ambient" in str(e.get("entity_id", "")).lower()]

        for amb in ambient_entities:
            amb_pid = str(amb.get("player_id", "")).lower()
            amb_eid = str(amb.get("entity_id", "")).lower()
            for h in hero_ids:
                assert h != amb_pid, f"Hero Player '{h}' wurde unerlaubt als Ambient-Spieler {amb_eid} repliziert!"
                assert h not in amb_eid, f"Hero Player '{h}' taucht in Ambient Entity ID '{amb_eid}' auf!"

    # =========================================================================
    # 5. BLUEPRINT-VALIDIERUNG IN CONFIG/SCENARIOS/
    # =========================================================================
    @pytest.mark.parametrize("scenario_file", [
        "rebound_post_tapin.json",
        "rebound_gk_fumble.json",
        "shot_deflected_goal.json",
    ])
    def test_blueprint_json_integrity_and_render_readiness(self, scenario_file):
        """Prüft, dass alle 3 neuen Blueprints syntaktisch und semantisch einwandfrei vorliegen."""
        sc_path = SCENARIOS_DIR / scenario_file
        assert sc_path.is_file(), f"Blueprint {scenario_file} fehlt in {SCENARIOS_DIR}"

        with open(sc_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "scenario_id" in data
        assert "title" in data
        assert data.get("event_type") == "open_play"

        payload = MatchEventPayload(**data)
        pb = convert_match_event_to_playbook(payload)
        tl = generate_timeline_from_playbook(pb)

        assert "entities" in tl and len(tl["entities"]) >= 3
        assert "props" in tl and len(tl["props"]) >= 1
        assert "goal_event" in tl
        assert tl["goal_event"].get("is_goal") is True
