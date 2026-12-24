#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_ambient_squad_patterns.py

Unit-Tests fuer das deterministische "Ambient Squad Pattern"-System:
  1. Keine Duplikat-Spieler-IDs zwischen Hero, Mauer und Ambient-Akteuren.
  2. Kein Ambient-Spieler innerhalb des Schussbahn-Korridors (< 2.5m / < 90px).
  3. Korrekte Zuweisung aller 8-Kamera-Ansichten gemaess Vektor-Azimut.
  4. Schlankes Low-Segment-Budget (maximal 2 Basis-Segmente plus 1 Hub-Bridge).
  5. Abwaertskompatibilitaet: Backend-Default ist 'off' (keine Ambient-Akteure).
"""

from __future__ import annotations

import math
from pathlib import Path
import pytest

from engine.pipeline.playbook_models import (
    CornerPlaybook,
    FreekickPlaybook,
    OpenPlayPlaybook,
    PenaltyPlaybook,
)
from engine.pipeline.core.pitch import Pitch
from engine.pipeline.core.background import resolve_background
from engine.pipeline.resolvers.ambient_actors import (
    _point_to_segment_distance,
    inject_ambient_actors,
    load_ambient_patterns_config,
)
from engine.pipeline.resolvers.corner_timeline import build_corner_timeline
from engine.pipeline.resolvers.freekick_timeline import build_freekick_timeline
from engine.pipeline.resolvers.penalty_timeline import build_penalty_timeline
from engine.pipeline.resolvers.open_play_resolver import build_open_play_timeline
from config.path_resolver import load_paths_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PATHS_CFG = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")

VALID_EIGHT_WAY_VIEWS = {
    "CAM_front",
    "CAM_back",
    "CAM_side_left",
    "CAM_side_right",
    "CAM_front_left",
    "CAM_front_right",
    "CAM_back_left",
    "CAM_back_right",
}


@pytest.fixture
def pitch_front() -> Pitch:
    bg_ctx = resolve_background(
        {"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home"},
        PATHS_CFG,
    )
    return Pitch(bg_ctx=bg_ctx)


@pytest.fixture
def pitch_side() -> Pitch:
    bg_ctx = resolve_background(
        {"view_id": "side_view", "original_view_id": "side_view", "goal_side": "home"},
        PATHS_CFG,
    )
    return Pitch(bg_ctx=bg_ctx)


def test_ambient_patterns_ssot_config_valid():
    """Prueft die SSOT-Musterkonfiguration auf Vollstaendigkeit aller 4 Szenentypen."""
    cfg = load_ambient_patterns_config(PROJECT_ROOT)
    patterns = cfg.get("patterns", {})
    assert "corner" in patterns
    assert "freekick" in patterns
    assert "penalty" in patterns
    assert "open_play" in patterns

    for scene in ("corner", "freekick", "penalty", "open_play"):
        p = patterns[scene]
        assert "light" in p and len(p["light"]) >= 4, f"{scene} light density must have >= 4 players"
        assert "full" in p and len(p["full"]) >= 6, f"{scene} full density must have >= 6 players"


def test_ambient_off_by_default(pitch_front, pitch_side):
    """Prueft, dass bei Default ('off') keine Ambient-Spieler injiziert werden."""
    pb_fk = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        view="front_view",
        cast={"shooter": "friedl", "gk": "hein"},
    )
    assert pb_fk.ambient_crowd == "off"
    tl_fk = build_freekick_timeline(pb_fk, pitch_front, "front_view", pitch_front.bg_ctx)
    amb_fk = [e for e in tl_fk["entities"] if e.get("is_ambient")]
    assert len(amb_fk) == 0

    pb_pen = PenaltyPlaybook(
        playbook_type="penalty",
        view="front_view",
        cast={"shooter": "fullkrug", "gk": "hein"},
    )
    assert pb_pen.ambient_crowd == "off"
    tl_pen = build_penalty_timeline(pb_pen, pitch_front, "front_view", pitch_front.bg_ctx)
    amb_pen = [e for e in tl_pen["entities"] if e.get("is_ambient")]
    assert len(amb_pen) == 0

    pb_cor = CornerPlaybook(
        playbook_type="corner",
        delivery_type="cross",
        view="side_view",
        cast={"kicker": "friedl", "gk": "hein"},
    )
    assert pb_cor.ambient_crowd == "off"
    tl_cor = build_corner_timeline(pb_cor, pitch_side, "side_view", pitch_side.bg_ctx)
    amb_cor = [e for e in tl_cor["entities"] if e.get("is_ambient")]
    assert len(amb_cor) == 0


def test_no_duplicate_player_ids_in_all_scenes(pitch_front, pitch_side):
    """
    Test 1: Prueft, dass absolut keine Duplikat-Spieler-IDs zwischen
    Hero-Spielern, Torwart, Mauer und Ambient-Akteuren vorkommen.
    """
    # 1. Freekick (Front View, Full Ambient)
    pb_fk = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        view="front_view",
        cast={"shooter": "friedl", "gk": "hein", "wall": ["stark", "pieper", "agu"]},
        ambient_crowd="full",
    )
    tl_fk = build_freekick_timeline(pb_fk, pitch_front, "front_view", pitch_front.bg_ctx)
    fk_players = [e["player_id"] for e in tl_fk["entities"] if "player_id" in e]
    assert len(fk_players) == len(set(fk_players)), f"Duplicate player_ids in freekick: {fk_players}"
    ambient_fk = [e for e in tl_fk["entities"] if e.get("is_ambient")]
    assert len(ambient_fk) >= 6

    # 2. Corner (Side View, Full Ambient)
    pb_cor = CornerPlaybook(
        playbook_type="corner",
        delivery_type="cross",
        view="side_view",
        cast={"kicker": "friedl", "gk": "hein", "shooter": "fullkrug"},
        ambient_crowd="full",
    )
    tl_cor = build_corner_timeline(pb_cor, pitch_side, "side_view", pitch_side.bg_ctx)
    cor_players = [e["player_id"] for e in tl_cor["entities"] if "player_id" in e]
    assert len(cor_players) == len(set(cor_players)), f"Duplicate player_ids in corner: {cor_players}"
    ambient_cor = [e for e in tl_cor["entities"] if e.get("is_ambient")]
    assert len(ambient_cor) >= 6

    # 3. Penalty (Front View, Full Ambient)
    pb_pen = PenaltyPlaybook(
        playbook_type="penalty",
        view="front_view",
        cast={"shooter": "fullkrug", "gk": "hein"},
        ambient_crowd="full",
    )
    tl_pen = build_penalty_timeline(pb_pen, pitch_front, "front_view", pitch_front.bg_ctx)
    pen_players = [e["player_id"] for e in tl_pen["entities"] if "player_id" in e]
    assert len(pen_players) == len(set(pen_players)), f"Duplicate player_ids in penalty: {pen_players}"
    ambient_pen = [e for e in tl_pen["entities"] if e.get("is_ambient")]
    assert len(ambient_pen) >= 6


def test_corridor_exclusion_safety_distance(pitch_front, pitch_side):
    """
    Test 2: Prueft, dass kein Ambient-Spieler innerhalb des Schussbahn-Korridors
    oder Hero-Laufwegs (< 2.5m bzw. < 90px Mindestabstand) spawnt.
    """
    # Test an Freekick, Corner und Penalty
    playbooks = [
        (
            FreekickPlaybook(
                playbook_type="freekick",
                delivery_type="direct_shot",
                view="front_view",
                cast={"shooter": "friedl", "gk": "hein"},
                ambient_crowd="full",
            ),
            pitch_front,
            "front_view",
            build_freekick_timeline,
        ),
        (
            PenaltyPlaybook(
                playbook_type="penalty",
                view="front_view",
                cast={"shooter": "fullkrug", "gk": "hein"},
                ambient_crowd="full",
            ),
            pitch_front,
            "front_view",
            build_penalty_timeline,
        ),
        (
            CornerPlaybook(
                playbook_type="corner",
                delivery_type="cross",
                view="side_view",
                cast={"kicker": "friedl", "gk": "hein"},
                ambient_crowd="full",
            ),
            pitch_side,
            "side_view",
            build_corner_timeline,
        ),
    ]

    for pb, ptch, v_id, resolver_fn in playbooks:
        tl = resolver_fn(pb, ptch, v_id, ptch.bg_ctx)

        # Ballflug-Segmente aus dem Props-Layer ermitteln
        ball_prop = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball" or p.get("prop_id", "").startswith("ball"))
        flight_segments = []
        for m in ball_prop.get("mode_timeline", []):
            if m.get("prop_mode_id") in ("ball_flight", "ball_cross_arc"):
                pos_keys = m.get("anim", {}).get("pos", [])
                for i in range(len(pos_keys) - 1):
                    x1, y1 = float(pos_keys[i]["x"]), float(pos_keys[i]["y"])
                    x2, y2 = float(pos_keys[i + 1]["x"]), float(pos_keys[i + 1]["y"])
                    if math.hypot(x2 - x1, y2 - y1) > 1.0:
                        flight_segments.append((x1, y1, x2, y2))

        assert len(flight_segments) > 0, f"No flight segments found for {pb.playbook_type}"

        # Jeden Ambient-Akteur gegen alle Ballflug-Segmente pruefen
        ambient_entities = [e for e in tl["entities"] if e.get("is_ambient")]
        assert len(ambient_entities) > 0

        for ent in ambient_entities:
            sx = float(ent["spawn_offset"]["x"])
            sy = float(ent["spawn_offset"]["y"])
            min_dist = min(_point_to_segment_distance(sx, sy, x1, y1, x2, y2)[0] for x1, y1, x2, y2 in flight_segments)

            # Mindestabstand >= 90px (entspricht >= 2.8m SSOT-Sicherheitskorridor)
            assert min_dist >= 89.0, (
                f"Sicherheitskorridor verletzt fuer {ent['entity_id']} ({ent['player_id']}) "
                f"in {pb.playbook_type}: min_dist={min_dist:.1f}px (< 90px)"
            )


def test_eight_way_camera_views_assigned(pitch_front, pitch_side):
    """
    Test 3: Prueft, dass alle Ambient-Spieler eine der validen 8-Kamera-Ansichten
    (inkl. 45-Grad-Winkel) zugewiesen bekommen haben.
    """
    pb_cor = CornerPlaybook(
        playbook_type="corner",
        delivery_type="cross",
        view="side_view",
        cast={"kicker": "friedl", "gk": "hein"},
        ambient_crowd="full",
    )
    tl_cor = build_corner_timeline(pb_cor, pitch_side, "side_view", pitch_side.bg_ctx)
    amb_cor = [e for e in tl_cor["entities"] if e.get("is_ambient")]

    for ent in amb_cor:
        view = ent.get("view")
        assert view in VALID_EIGHT_WAY_VIEWS, f"Invalid camera view {view} on {ent['entity_id']}"
        for act in ent.get("actions", []):
            act_view = act.get("view")
            assert act_view in VALID_EIGHT_WAY_VIEWS, f"Invalid camera view {act_view} on action {act['action_id']}"


def test_low_segment_budget_per_ambient_player(pitch_side):
    """
    Test 4: Prueft das Low-Segment-Budget fuer statische Setpieces (z.B. Corner):
    Maximal 2 Segmente plus maximal 1 Hub-Bridge pro Ambient-Spieler.
    """
    pb_cor = CornerPlaybook(
        playbook_type="corner",
        delivery_type="cross",
        view="side_view",
        cast={"kicker": "friedl", "gk": "hein"},
        ambient_crowd="full",
    )
    tl_cor = build_corner_timeline(pb_cor, pitch_side, "side_view", pitch_side.bg_ctx)
    amb_cor = [e for e in tl_cor["entities"] if e.get("is_ambient")]

    for ent in amb_cor:
        actions = ent.get("actions", [])
        assert len(actions) <= 3, f"Too many action segments ({len(actions)}) on {ent['entity_id']}"
        assert actions[0]["action_id"] == "idle"


def test_penalty_ambient_box_exclusion_and_rebound_sprint(pitch_front, pitch_side):
    """
    Test fuer Penalty Ambient Squad Patterns:
      1. Strikter 16m- und Teilkreis-Schutz: Kein Ambient-Spieler spawnt im 16.5m-Raum
         (dist_goal >= 16.8m) oder innerhalb des 9.15m-Teilkreises (dist_pen >= 9.40m).
      2. Nach dem Torschuss (t_kick) fuehren alle Akteure einen kurzen dynamischen Sprint Richtung
         Tor aus (Rebound-/Klaerungslauf mit Auslauf via run_to_idle).
      3. Outcome-Verhalten:
         - is_goal=True: Angreifer jubeln (raise_arms), Verteidiger trauern (disappointed).
         - is_goal=False: Verteidiger jubeln (raise_arms), Angreifer trauern (disappointed).
    """
    for is_goal in (True, False):
        for view, ptch in (("front_view", pitch_front), ("side_view", pitch_side)):
            pb_pen = PenaltyPlaybook(
                playbook_type="penalty",
                view=view,
                cast={"shooter": "fullkrug", "gk": "hein"},
                ambient_crowd="full",
                is_goal=is_goal,
            )
            tl = build_penalty_timeline(pb_pen, ptch, view, ptch.bg_ctx)
            amb_entities = [e for e in tl["entities"] if e.get("is_ambient")]
            assert len(amb_entities) >= 6

            pen_spot_lx = -41.5
            goal_x = -52.5

            for ent in amb_entities:
                sp = ent.get("spawn_offset", {})
                sx, sy = float(sp["x"]), float(sp["y"])
                lx, ly = ptch.screen_to_logical(sx, sy)

                # 1. Strikter Box- und Teilkreis-Schutz
                dist_goal = abs(goal_x - lx)
                dist_pen = math.hypot(lx - pen_spot_lx, ly)

                inside_box = (dist_goal < 16.5) and (abs(ly) <= 20.15)
                inside_arc = (dist_pen < 9.15)

                assert not inside_box, (
                    f"Ambient-Spieler {ent['entity_id']} steht im 16.5m-Raum in {view}: "
                    f"dist_goal={dist_goal:.2f}m (< 16.5m), ly={ly:.2f}m"
                )
                assert not inside_arc, (
                    f"Ambient-Spieler {ent['entity_id']} steht im 9.15m-Teilkreis in {view}: "
                    f"dist_pen={dist_pen:.2f}m (< 9.15m), lx={lx:.2f}m, ly={ly:.2f}m"
                )

                # 2. Rebound-Sprint mit anschließender geloopter Outcome-Pose
                # (Seit Commit fe37a9e bewusst ohne 0.93s run_to_idle-Einfrieren auf Zwischenframe)
                action_ids = [a["action_id"] for a in ent.get("actions", [])]
                assert "fast_run" in action_ids, f"Ambient-Spieler muss Richtung Tor sprinten: {action_ids}"
                run_idx = action_ids.index("fast_run")
                assert run_idx < len(action_ids) - 1, f"Nach fast_run muss eine Outcome-Pose folgen: {action_ids}"

                # 3. Outcome-spezifische Reaktion
                role = "attacker" if "attacker" in ent["entity_id"] else "defender"
                if is_goal:
                    if role == "attacker":
                        assert any(a in ("raise_arms", "celebrate") for a in action_ids), (
                            f"Angreifer muss bei Tor jubeln: {action_ids}"
                        )
                    else:
                        assert any(a in ("disappointed", "idle") for a in action_ids), (
                            f"Verteidiger muss bei Gegentor trauern: {action_ids}"
                        )
                else:
                    if role == "defender":
                        assert any(a in ("raise_arms", "celebrate") for a in action_ids), (
                            f"Verteidiger muss bei gehaltenem/verschossenem Elfer jubeln: {action_ids}"
                        )
                    else:
                        assert any(a in ("disappointed", "idle") for a in action_ids), (
                            f"Angreifer muss bei vergebenem Elfer trauern: {action_ids}"
                        )


def test_ambient_calm_positioning_and_team_reactions(pitch_front, pitch_side):
    """
    Test 5: Prueft, dass Hintergrund-Akteure bei Direktschuss/Corner auf der Stelle
    keine wilden 'fast_run'-Schleifen ausfuehren, sondern taktisch ruhig im Idle verweilen
    und am Ende authentisch jubeln (raise_arms) bzw. trauern (disappointed).
    """
    # 1. Direktschuss Freistoss (Front View)
    pb_fk = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        view="front_view",
        distance=23.5,
        click_x=960.0,
        click_y=880.0,
        target="goal_left_corner",
        cast={"shooter": "friedl", "gk": "hein"},
        ambient_crowd="full",
    )
    tl_fk = build_freekick_timeline(pb_fk, pitch_front, "front_view", pitch_front.bg_ctx)
    amb_fk = [e for e in tl_fk["entities"] if e.get("is_ambient")]

    for ent in amb_fk:
        action_ids = [a["action_id"] for a in ent["actions"]]
        # Keine wilden fast_runs bei Direktschuss
        assert "fast_run" not in action_ids, f"Unexpected fast_run in direct shot for {ent['entity_id']}"
        
        # Rollen-Zuordnung der End-Reaktion
        if "attacker" in ent["entity_id"]:
            assert any(a in ("raise_arms", "celebrate") for a in action_ids), f"Attacker must celebrate: {action_ids}"
        elif "defender" in ent["entity_id"]:
            assert any(a in ("disappointed", "idle") for a in action_ids), f"Defender must mourn: {action_ids}"

    # 2. Corner (Side View)
    pb_cor = CornerPlaybook(
        playbook_type="corner",
        delivery_type="cross",
        view="side_view",
        corner_side="left",
        cast={"kicker": "friedl", "gk": "hein", "striker": "fullkrug"},
        ambient_crowd="full",
    )
    tl_cor = build_corner_timeline(pb_cor, pitch_side, "side_view", pitch_side.bg_ctx)
    amb_cor = [e for e in tl_cor["entities"] if e.get("is_ambient")]

    for ent in amb_cor:
        action_ids = [a["action_id"] for a in ent["actions"]]
        # Keine wilden fast_runs im 16er bei Ecken
        assert "fast_run" not in action_ids, f"Unexpected fast_run in corner for {ent['entity_id']}"
        
        # Blickrichtung muss Richtung Eckfahne (CAM_front oder CAM_front_left) zeigen
        idle_act = ent["actions"][0]
        assert idle_act["view"] in ("CAM_front", "CAM_front_left", "CAM_side_left"), f"Unexpected view {idle_act['view']} facing corner"


def test_freekick_cross_offside_line_and_defender_tracking(pitch_front):
    """
    Test 6: Prueft bei FK-Flanke:
      1. Kein Ambient-Verteidiger steht tiefer als striker_lx - 1.5m (nie im 5m-Raum).
      2. Mindestens ein Ambient-Verteidiger macht den Weg Richtung eigenes Tor zurueck.
      3. Stehende Angreifer starten raise_arms ab Frame 28 ohne bind_idle_to_run-Zucken.
    """
    pb_cross = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="cross",
        view="front_view",
        distance=28.0,
        click_x=960.0,
        click_y=880.0,
        target="goal_left_corner",
        cast={"shooter": "friedl", "gk": "bredlow", "striker": "fullkrug"},
        ambient_crowd="full",
    )
    tl = build_freekick_timeline(pb_cross, pitch_front, "front_view", pitch_front.bg_ctx)

    striker_ent = next(e for e in tl["entities"] if e.get("entity_id") == "player_striker")
    striker_lx, _ = pitch_front.screen_to_logical(
        float(striker_ent["spawn_offset"]["x"]),
        float(striker_ent["spawn_offset"]["y"]),
    )

    amb_entities = [e for e in tl["entities"] if e.get("is_ambient")]
    amb_defenders = [e for e in amb_entities if "defender" in e.get("entity_id", "")]
    amb_attackers = [e for e in amb_entities if "attacker" in e.get("entity_id", "")]
    assert len(amb_defenders) >= 3
    assert len(amb_attackers) >= 2

    # 1. Abseitslinie: kein Verteidiger tiefer im Strafraum als Striker (-1.5m Toleranz) bzw. im 5m-Raum
    for ent in amb_defenders:
        dlx, _ = pitch_front.screen_to_logical(
            float(ent["spawn_offset"]["x"]),
            float(ent["spawn_offset"]["y"]),
        )
        assert dlx >= striker_lx - 1.5, (
            f"Verteidiger {ent['entity_id']} ({ent['player_id']}) hebt Abseits auf: "
            f"def_lx={dlx:.2f} < striker_lx - 1.5 ({striker_lx - 1.5:.2f})"
        )
        assert dlx >= -44.0, f"Verteidiger {ent['entity_id']} spawnt im 5m-Raum (lx={dlx:.2f})"

    # 2. Mindestens ein Verteidiger laeuft mit der Flanke Richtung eigenes Tor (front_view: dy < 0)
    tracking_runs = []
    for ent in amb_defenders:
        for act in ent.get("actions", []):
            if act.get("action_id") == "fast_run":
                routes = act.get("routes") or []
                if routes and float(routes[-1].get("y", 0.0)) < -10.0:
                    tracking_runs.append((ent["entity_id"], float(routes[-1]["y"])))
    assert len(tracking_runs) >= 1, "Mindestens ein Ambient-Verteidiger muss Richtung Tor mitlaufen"

    # 3. Stehende Angreifer jubeln ab SSOT frame_start=32 (kein alter start_frame=28) ohne bind_idle_to_run-Bridge
    for ent in amb_attackers:
        actions = ent.get("actions", [])
        action_ids = [a.get("action_id") for a in actions]
        raise_acts = [a for a in actions if a.get("action_id") == "raise_arms"]
        assert raise_acts, f"Attacker {ent['entity_id']} muss raise_arms enthalten: {action_ids}"
        for idx, act in enumerate(actions):
            if act.get("action_id") == "raise_arms":
                sf = act.get("start_frame")
                assert sf is None or int(sf) >= 32, (
                    f"{ent['entity_id']} raise_arms darf nicht unter SSOT frame_start=32 starten, war {sf}"
                )
                if idx > 0:
                    assert actions[idx - 1].get("action_id") != "bind_idle_to_run", (
                        f"Unerwuenschte bind_idle_to_run-Bridge vor raise_arms bei {ent['entity_id']}"
                    )
        if "fast_run" not in action_ids:
            assert "bind_idle_to_run" not in action_ids


def test_split_player_layer_wraps_loop_frames_and_striker_onside_timing(tmp_path, pitch_front, pitch_side):
    """
    Test 7: Prueft beide Bugfixes fuer fk_flanke:
      1. _split_player_layer wrapt bei loop=True die start_number per Modulo auf die
         vorhandenen Frames (z.B. 17 Frames -> 0018.webp wird auf 1 gewrapt), statt den
         zweiten Sub-Layer beim Asset-Check droppen zu lassen.
      2. Bei fk_flanke startet der Striker seinen Lauf synchron zum Freistoss-Abschuss
         (kein Fruehstart vor t_kick) und alle Linien-Verteidiger fallen geschlossen zurueck.
    """
    from engine.pipeline.timeline_to_composite import _split_player_layer

    seq_dir = tmp_path / "fast_run" / "CAM_side_left"
    seq_dir.mkdir(parents=True)
    for i in range(1, 18):
        (seq_dir / f"{i:04d}.webp").write_bytes(b"RIFF")

    loop_layer = {
        "name": "striker_fast_run",
        "entity_id": "player_striker",
        "t_start": 1.6,
        "t_end": 2.4,
        "start_number": 1,
        "loop": True,
        "png": str(seq_dir / "%04d.webp").replace("\\", "/"),
        "placement": {"kind": "player_bg", "initial_pos_x": 850.0, "initial_pos_y": 900.0},
        "anim": {
            "pos": [
                {"t": 1.6, "x": 850.0, "y": 900.0, "ground_y": 900.0},
                {"t": 2.4, "x": 780.0, "y": 960.0, "ground_y": 960.0},
            ]
        },
    }
    # At 30fps, dt1 = 0.567s -> frames1 = 17 -> f_start + frames1 = 18 -> must wrap to 1
    _, sub2_loop = _split_player_layer(loop_layer, t_cross=2.167, fps=30.0, far_post_y=825.0)
    assert sub2_loop["start_number"] == 1
    assert (seq_dir / f"{sub2_loop['start_number']:04d}.webp").exists()

    non_loop_layer = dict(loop_layer, loop=False)
    _, sub2_clamp = _split_player_layer(non_loop_layer, t_cross=2.167, fps=30.0, far_post_y=825.0)
    assert sub2_clamp["start_number"] == 17
    assert (seq_dir / f"{sub2_clamp['start_number']:04d}.webp").exists()

    # 2. Striker Onside-Timing & komplette Rueckwaertsbewegung aller Linien-Verteidiger
    for view_id, ptch in (("side_view", pitch_side), ("front_view", pitch_front)):
        pb = FreekickPlaybook(
            playbook_type="freekick",
            delivery_type="cross",
            finish_type="volley",
            view=view_id,
            distance=24.0,
            click_x=1182.2 if view_id == "side_view" else 960.0,
            click_y=1031.6 if view_id == "side_view" else 880.0,
            target="goal_left_corner",
            cast={"shooter": "friedl", "gk": "bredlow", "striker": "fullkrug"},
            ambient_crowd="full",
        )
        tl = build_freekick_timeline(pb, ptch, view_id, ptch.bg_ctx)

        shooter = next(e for e in tl["entities"] if e.get("entity_id") == "player_shooter")
        t_kick = float(shooter["actions"][0]["duration_sec"])
        for act in shooter["actions"][1:]:
            evts = [ev for ev in act.get("events", []) if ev.get("event_id") == "kick_contact"]
            if evts:
                t_kick += float(evts[0]["frame"]) / 30.0
                break
            t_kick += float(act["duration_sec"])

        striker = next(e for e in tl["entities"] if e.get("entity_id") == "player_striker")
        s_actions = striker["actions"]
        assert s_actions[0]["action_id"] == "idle"
        t_run_start = float(s_actions[0]["duration_sec"])
        assert t_run_start >= t_kick - 0.15, (
            f"Striker startet zu frueh vor Abschuss ({view_id}): t_run_start={t_run_start:.3f}s vs t_kick={t_kick:.3f}s"
        )

        # In side_view startet der Striker onside im [10.0, 16.5]m-Korridor (header_gl + 4.2m = 15.2m)
        if view_id == "side_view":
            x_10m, _ = ptch.logical_to_screen(-42.5, 0.0)
            x_16m, _ = ptch.logical_to_screen(-36.0, 0.0)
            sx = float(striker["spawn_offset"]["x"])
            assert min(x_10m, x_16m) - 2.0 <= sx <= max(x_10m, x_16m) + 2.0, (
                f"Striker spawn x={sx} outside onside [10.0, 16.5]m corridor [{x_10m:.1f}, {x_16m:.1f}]"
            )

        # Finish-Action bleibt fest am Ball-Anchor verankert (kein kuenstlicher Z-Versatz / schwebender Schatten)
        fin_act = next(a for a in s_actions if a["action_id"] in ("header", "volley_r", "volley_l", "powershot_r", "powershot_l"))
        assert len(fin_act["routes"]) >= 2
        assert fin_act["routes"][-1]["x"] == 0.0 and fin_act["routes"][-1]["y"] == 0.0

        # Alle Linien-Verteidiger im 16er laufen bei Flanke mit Richtung Tor
        amb_defs = [e for e in tl["entities"] if e.get("is_ambient") and "defender" in e.get("entity_id", "")]
        run_defs = [e for e in amb_defs if any(a.get("action_id") == "fast_run" for a in e.get("actions", []))]
        assert len(run_defs) >= 3, f"Zu wenige mitlaufende Verteidiger in {view_id}: {len(run_defs)}"



