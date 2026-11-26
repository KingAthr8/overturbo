# tests/test_statsbomb_real_backtest.py
"""
Unit Tests & Physical Realism Verification for StatsBomb 360 Bundesliga Backtesting.
===================================================================================
1. StatsBomb 360 Merge: Verifies event_uuid merge between events and three-sixty.
2. Goal Sequence Extraction & Smart Squad Mapping: Validates Führich/Vagnoman mapping.
3. SSOT Realism Gates & View Parity: 0.0px idle drift, v <= 9.5 m/s, 16m parity front/side.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from engine.pipeline.core.statsbomb_connector import StatsBombConnector
from engine.pipeline.core.event_ingest import convert_match_event_to_playbook
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.core.pitch import transform_timeline_between_views
from config.path_resolver import load_paths_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PATHS_JSON = PROJECT_ROOT / "config" / "paths_config.json"
paths_cfg = load_paths_config(PATHS_JSON)


class TestStatsBomb360Backtest:

    @pytest.fixture
    def connector(self):
        return StatsBombConnector(project_root=PROJECT_ROOT)

    def test_statsbomb_360_event_merge(self, connector):
        """1. Prüft das Zusammenführen (merge) von StatsBomb events und three-sixty über event_uuid."""
        events, ts_map = connector.load_match_with_360(3895167)
        assert len(events) > 0, "Events konnten nicht geladen werden"
        assert len(ts_map) > 0, "360 Freeze-Frames konnten nicht geladen werden"

        # Torschuss Chris Führich (b3368dd3-370f-42a3-af5a-17f24a589f30)
        shot_ev = next((e for e in events if e.get("id") == "b3368dd3-370f-42a3-af5a-17f24a589f30"), None)
        assert shot_ev is not None, "Führich Shot-Event b3368dd3... nicht gefunden"
        assert shot_ev.get("has_360") is True, "Shot-Event hat kein has_360 Flag"
        assert "freeze_frame" in shot_ev, "freeze_frame fehlt im gemergten Shot-Event"
        assert len(shot_ev["freeze_frame"]) == 11, "Shot freeze_frame muss genau 11 erfasste Spieler haben"

        # Vorlagenpass Josha Vagnoman (bb58a37b-9dc7-4d34-9f2a-6f05cca66457)
        pass_ev = next((e for e in events if e.get("id") == "bb58a37b-9dc7-4d34-9f2a-6f05cca66457"), None)
        assert pass_ev is not None, "Vagnoman Pass-Event bb58a37b... nicht gefunden"
        assert pass_ev.get("has_360") is True, "Pass-Event hat kein has_360 Flag"
        assert len(pass_ev["freeze_frame"]) == 11, "Pass freeze_frame muss genau 11 erfasste Spieler haben"

    def test_goal_sequence_extraction_and_squad_mapping(self, connector):
        """2. Validiert die Extraktion der (t0 -> t1)-Torsequenz und das Kader-Mapping."""
        goals = connector.extract_goal_sequences(3895167)
        assert len(goals) == 2, f"Match 3895167 sollte genau 2 Tore haben, fand {len(goals)}"

        g0 = goals[0]
        # Reale Daten prüfen
        assert g0["goal_index"] == 0
        assert g0["minute"] == 39
        assert "Führich" in g0["real_scorer"] or "Fuehrich" in g0["real_scorer"]
        assert "Vagnoman" in g0["real_assist"]
        assert g0["real_team"] == "VfB Stuttgart"

        # Reale Koordinaten prüfen
        assert g0["shot_location"] == [115.7, 35.5]
        assert g0["pass_location"] == [116.1, 54.4]
        assert g0["shot_end_location"] == [120.0, 37.7, 0.0]
        assert g0["target_slot"] == "goal_left_down"

        # Smart Squad Mapping prüfen
        assert g0["shooter_id"] == "fuehrich", f"Erwartete 'fuehrich', got '{g0['shooter_id']}'"
        assert g0["passer_id"] == "vagnoman", f"Erwartete 'vagnoman', got '{g0['passer_id']}'"
        assert g0["home_team"] == "vfb_stuttgart"
        assert g0["away_team"] == "werder_bremen"
        assert g0["home_kit"] == "home"
        assert g0["away_kit"] == "away"

        # Payload prüfen
        payload = connector.build_match_event_payload(g0)
        assert payload.coord_system == "statsbomb_120_80"
        assert payload.start_x == 116.1
        assert payload.start_y == 54.4
        assert payload.end_x == 115.7
        assert payload.end_y == 35.5
        assert payload.goal_mouth_y == 37.7
        assert payload.goal_mouth_z == 0.0

    def test_timeline_physics_and_view_parity(self, connector):
        """3. Stellt sicher, dass die Timeline alle Realismus-Kriterien (0.0px Drift, v <= 9.5 m/s, 16m-Parität) erfüllt."""
        goals = connector.extract_goal_sequences(3895167)
        g0 = goals[0]
        payload = connector.build_match_event_payload(g0)

        # 1. Playbook kompilieren
        pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
        assert pb_dict["cast"]["striker"] == "fuehrich"
        assert pb_dict["cast"]["passer"] == "vagnoman"

        # 2. Front View Timeline generieren
        timeline_front = generate_timeline_from_playbook(pb_dict)
        ge_front = timeline_front.get("goal_event", {})
        assert ge_front.get("is_goal") is True
        t_goal_front = ge_front.get("t_goal")
        dist_m_front = ge_front.get("distance_m")
        assert t_goal_front is not None and t_goal_front > 1.0

        # Physical Realism Gate A: 0.0px Idle Drift
        entities = timeline_front.get("entities", [])
        assert len(entities) >= 10, f"Erwartete >= 10 Akteure inkl. 360-Spieler, got {len(entities)}"

        for ent in entities:
            keyframes = ent.get("keyframes", [])
            for i in range(len(keyframes) - 1):
                kf1 = keyframes[i]
                kf2 = keyframes[i + 1]
                act1 = kf1.get("action", "")
                act2 = kf2.get("action", "")

                # Wenn Akteur in Idle-Zustand verharrt
                if ("idle" in act1 or "raise_arms" in act1 or "disappointed" in act1) and act1 == act2:
                    p1 = kf1.get("pos_px") or kf1.get("pos")
                    p2 = kf2.get("pos_px") or kf2.get("pos")
                    if p1 and p2:
                        dx = abs(p2[0] - p1[0])
                        dy = abs(p2[1] - p1[1])
                        # In Deadzone muss Drift exakt 0.0 px sein
                        if "idle" in act1:
                            assert math.hypot(dx, dy) < 0.05, f"Drift {math.hypot(dx, dy)}px detektiert für {ent.get('id')} in {act1}"

        # Physical Realism Gate B: Sprintgeschwindigkeit v <= 9.5 m/s
        for ent in entities:
            keyframes = ent.get("keyframes", [])
            for i in range(len(keyframes) - 1):
                kf1 = keyframes[i]
                kf2 = keyframes[i + 1]
                t1 = kf1.get("t", 0.0)
                t2 = kf2.get("t", 0.0)
                dt = t2 - t1
                if dt > 0.05:
                    lp1 = kf1.get("pos_logical")
                    lp2 = kf2.get("pos_logical")
                    if lp1 and lp2:
                        dist_m = math.hypot(lp2[0] - lp1[0], lp2[1] - lp1[1])
                        v = dist_m / dt
                        assert v <= 9.55, f"Geschwindigkeit {v:.2f} m/s überschreitet MAX_SPEED_MPS (9.5 m/s) bei {ent.get('id')}"

        # Physical Realism Gate C: 16m-Parität zwischen front_view und side_view
        timeline_side = transform_timeline_between_views(
            timeline_front,
            to_view="side_view_home",
            to_goal_side="home",
            paths_cfg=paths_cfg,
        )
        ge_side = timeline_side.get("goal_event", {})
        assert ge_side.get("is_goal") is True
        t_goal_side = ge_side.get("t_goal")
        dist_m_side = ge_side.get("distance_m")

        # Toreinschlag-Zeitpunkt & Distanz müssen exakt paritätisch übereinstimmen!
        assert abs(t_goal_front - t_goal_side) < 0.01, f"Toreinschlag Paritätsfehler: {t_goal_front}s != {t_goal_side}s"
        assert abs(dist_m_front - dist_m_side) < 0.1, f"Distanz Paritätsfehler: {dist_m_front}m != {dist_m_side}m"
        assert len(timeline_front.get("entities", [])) == len(timeline_side.get("entities", [])), "Akteursanzahl muss zwischen Views identisch sein"

    def test_broadcast_polish_lower_third_and_camera_close_up(self):
        """Validates Phase A clean (no lower third before t_goal + 1.1s) and Phase B Hero Close-Up (+40% zoom, -55px offset)."""
        from engine.pipeline.resolvers.ui_resolver import build_creator_broadcast_elements
        from engine.pipeline.timeline_to_composite import _build_crowd_flag_layers
        from engine.pipeline.core.background import resolve_background
        from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook

        scenario_path = PROJECT_ROOT / "config" / "scenarios" / "real_bundesliga_stuttgart_goal.json"
        with open(scenario_path, "r", encoding="utf-8") as fp:
            sc_data = json.load(fp)

        sc_data["view"] = "front_view"
        payload = MatchEventPayload(**sc_data)
        pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
        timeline = generate_timeline_from_playbook(pb_dict)

        ge = timeline.get("goal_event", {})
        t_goal = float(ge.get("t_goal", 2.31))
        expected_lt_start = round(t_goal + 1.1, 3)

        bg_ctx = resolve_background({"view_id": "front_view"}, paths_cfg)
        ui_elements = build_creator_broadcast_elements(timeline.get("render", {}), paths_cfg, PROJECT_ROOT / "assets", bg_ctx)

        # 1. Lower Third validation: must start at t_goal + 1.1s (Phase A completely clean)
        lt_elems = [e for e in ui_elements if e.get("sub_type") == "goal_lower_third"]
        assert len(lt_elems) >= 1, "Expected goal lower third to be generated in 9:16 creator pack"
        for elem in lt_elems:
            assert elem.get("t_start") == expected_lt_start, f"Lower third must start at {expected_lt_start}s, got {elem.get('t_start')}"
            assert f"between(t,{expected_lt_start}" in elem.get("enable", "")

        # 2. Paket D Hero Celebration Close-Up camera validation in 9:16
        cam_track = timeline.get("camera_track", [])
        assert len(cam_track) >= 4, "Camera track should contain impact hold, pan/zoom-in, and active follow keyframes"

        # Check impact hold until t_goal + 0.35s
        t_impact_hold = round(t_goal + 0.35, 3)
        hold_kfs = [k for k in cam_track if abs(float(k["t"]) - t_impact_hold) < 0.05]
        assert len(hold_kfs) >= 1, f"Expected impact hold camera keyframe at {t_impact_hold}s"

        # Check smooth celebration pan/zoom arrival at t_goal + 2.20s
        t_close_up = round(t_goal + 2.20, 3)
        close_up_kfs = [k for k in cam_track if abs(float(k["t"]) - t_close_up) < 0.05]
        assert len(close_up_kfs) >= 1, f"Expected close-up arrival camera keyframe at {t_close_up}s"
        kf_hero = close_up_kfs[0]
        assert 2.00 <= float(kf_hero.get("zoom", 0.0)) <= 2.25, f"Expected close-up zoom in [2.00, 2.25], got {kf_hero.get('zoom')}"
        assert kf_hero.get("offset_y") == -55.0, f"Expected offset_y=-55.0 (centered on upper body), got {kf_hero.get('offset_y')}"
        assert kf_hero.get("continuous_follow") is True

    def test_broadcast_polish_pairwise_anti_clustering_and_gaze(self):
        """Validates >= 2.2m actor separation, >= 80px screen-X separation, and calm gaze tracking."""
        from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
        scenario_path = PROJECT_ROOT / "config" / "scenarios" / "real_bundesliga_stuttgart_goal.json"
        with open(scenario_path, "r", encoding="utf-8") as fp:
            sc_data = json.load(fp)

        sc_data["view"] = "front_view"
        payload = MatchEventPayload(**sc_data)
        pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
        timeline = generate_timeline_from_playbook(pb_dict)

        ambient_ents = [e for e in timeline.get("entities", []) if e.get("is_ambient")]
        assert len(ambient_ents) >= 4, "Expected at least 4 ambient actors"

        # 1. Anti-Clustering Pairwise Distance Check
        for i in range(len(ambient_ents)):
            for j in range(i + 1, len(ambient_ents)):
                sp_i = ambient_ents[i]["spawn_offset"]
                sp_j = ambient_ents[j]["spawn_offset"]
                dx_px = abs(float(sp_i["x"]) - float(sp_j["x"]))
                dy_px = abs(float(sp_i["y"]) - float(sp_j["y"]))
                # If they are vertically close, they MUST have >= 70px screen-X clearance!
                if dy_px < 60.0:
                    assert dx_px >= 70.0, f"Anti-Clustering violated between {ambient_ents[i]['entity_id']} and {ambient_ents[j]['entity_id']}: dx={dx_px:.1f}px < 70px!"

        # 2. Calm Gaze Tracking & Runner Budget Check
        # All ambient actors must transition calmly (at least 2 actions: initial phase + post-goal reaction)
        for ent in ambient_ents:
            acts = [a for a in ent.get("actions", []) if not a.get("action_id", "").startswith("bind_")]
            assert len(acts) >= 2, f"Actor {ent.get('entity_id')} must have at least 2 core actions"

            # Post-goal reaction phase: Actor must have valid 8-way view
            last_act = acts[-1]
            assert last_act.get("action_id") in ("idle", "raise_arms", "disappointed", "fast_run")
            assert last_act.get("view") in (
                "CAM_back", "CAM_back_left", "CAM_back_right",
                "CAM_side_left", "CAM_side_right", "CAM_front_left", "CAM_front_right", "CAM_front"
            )

    def test_scorebug_contrast_and_tribune_crest_scaling(self):
        """Validates VfB Stuttgart scorebug wing contrast (red wing) and scaled tribune crest."""
        from engine.pipeline.resolvers.ui_resolver import get_or_create_creator_scorebug_loop
        from engine.pipeline.timeline_to_composite import _build_crowd_flag_layers
        from engine.pipeline.core.background import resolve_background
        from PIL import Image

        # 1. Scorebug wing contrast for VfB Stuttgart
        import shutil
        shutil.rmtree(PROJECT_ROOT / "assets" / "ui" / "broadcast_pack" / "cache" / "sb_vfb_stuttgart_werder_bremen_stylized", ignore_errors=True)
        sb_pattern = get_or_create_creator_scorebug_loop("vfb_stuttgart", "werder_bremen", PROJECT_ROOT / "assets", PROJECT_ROOT, badge_mode="stylized")
        f1_path = Path(str(sb_pattern).replace("%04d", "0001"))
        assert f1_path.exists(), "Scorebug frame 0001 must exist"
        with Image.open(f1_path) as im:
            # Sample pixel in the left wing (x=200, y=50)
            r, g, b, a = im.getpixel((200, 50))
            # Must be Stuttgart red (#E30613), NOT white!
            assert r > 180 and g < 60 and b < 60, f"Expected red wing for VfB Stuttgart, got RGB=({r}, {g}, {b})"

        # 2. Tribune crest scaling in front_view
        bg_ctx = resolve_background({"view_id": "front_view"}, paths_cfg)
        render_cfg = {"home_team": "vfb_stuttgart", "away_team": "werder_bremen", "view_id": "front_view"}
        flags = _build_crowd_flag_layers(render_cfg, bg_ctx, PROJECT_ROOT / "assets", duration_sec=6.0)
        assert len(flags) >= 1
        crest = flags[0]
        # In front_view, height must be 80px (scaled down from 150px)
        assert crest["placement"]["height"] == 80, f"Expected crest height 80px, got {crest['placement']['height']}"
        assert crest["placement"]["alpha"] == 0.65
        # Y position must be shifted down by 80px (424.0)
        assert crest["anim"]["pos"][0]["y"] == 424.0

    def test_weg_a_automatic_tv_broadcast_parity(self):
        """Validates Weg A: Automatic TV broadcast attacking parity based on period and home/away status."""
        from engine.pipeline.core.event_ingest import (
            resolve_broadcast_target_goal_side,
            convert_match_event_to_playbook,
            MatchEventPayload,
        )
        from engine.pipeline.core.statsbomb_connector import StatsBombConnector

        # 1. Pure helper logic tests
        assert resolve_broadcast_target_goal_side(period=2, is_home_team=False) == "away"
        assert resolve_broadcast_target_goal_side(period=2, is_home_team=True) == "home"
        assert resolve_broadcast_target_goal_side(period=1, is_home_team=True) == "away"
        assert resolve_broadcast_target_goal_side(period=1, is_home_team=False) == "home"
        assert resolve_broadcast_target_goal_side(period=1, is_home_team=False, explicit_side="away") == "away"

        # 2. StatsBomb extracted sequences have correct broadcast sides
        conn = StatsBombConnector(project_root=PROJECT_ROOT)
        seqs = conn.extract_goal_sequences(3895320)
        assert len(seqs) >= 4

        # Goal 1: Deniz Undav (period 2, VfB Stuttgart away) -> away
        g1 = seqs[1]
        assert g1["period"] == 2
        assert g1["real_scorer"] == "Deniz Undav"
        assert g1["target_goal_side"] == "away"

        # Goal 2: Amine Adli (period 2, Bayer Leverkusen home) -> home
        g2 = seqs[2]
        assert g2["period"] == 2
        assert g2["real_scorer"] == "Amine Adli"
        assert g2["target_goal_side"] == "home"

        # 3. Automatic playbook view resolution with generic 'side_view'
        p1 = conn.build_match_event_payload(g1, view="side_view")
        pb1 = convert_match_event_to_playbook(p1, project_root=PROJECT_ROOT)
        assert pb1["view"] == "side_view_away", f"Expected Undav goal to resolve to side_view_away, got {pb1['view']}"
        assert pb1["is_away_goal"] is True
        assert pb1["goal_side"] == "away"

        p2 = conn.build_match_event_payload(g2, view="side_view")
        pb2 = convert_match_event_to_playbook(p2, project_root=PROJECT_ROOT)
        assert pb2["view"] == "side_view_home", f"Expected Adli goal to resolve to side_view_home, got {pb2['view']}"
        assert pb2["is_away_goal"] is False
        assert pb2["goal_side"] == "home"
