"""
Paket J2 Offline-Testsuite:
  1. 5. atomares Open-Play-Primitive `gk_parry` / `gk_parry_step` (`front_view` & `side_view`)
     - Komplette Chaos-Kette: Flanke -> 1. Abschluss -> `gk_parry` -> `clearance_fail(head)` -> Nachschuss-Tor
     - Exakt 1 `player_gk` ohne zeitliche Überlappung & ohne Rück-Teleport
     - Lückenlose Ball-`mode_timeline`, Scoreboard-Flip & `bg_net_wobble` erst beim echten End-Tor
     - `gk_deflect` SFX-Cue bei `t_parry` + `player_tracks`-Konvertierung
  2. `team_display_overrides` für Sportmonks-Proxy-Gegner (`fixture_id=19735100`, `27'` Diks & `78'` Honorat)
  3. Garantiertes `bg_net_wobble` bei kurzen Open-Play-Toren (`3.5 m` / `tap_in` / `lob_finish`)
  4. Solo-/Unassisted-TTS-Guard: Kein halluzinierter Passer im Kommentar
  5. `front_view` Sichtlinien-Korridor vor dem finalen Torschützen (`ambient_actors.py` / `tactical_ambient.py`)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from config.path_resolver import load_paths_config
from engine.pipeline.core.audio_sfx import extract_audio_cues_from_timeline, generate_commentary_script
from engine.pipeline.core.celebration_closeup import (
    build_celebration_closeup_job_config,
    render_closeup_scorer_card,
)
from engine.pipeline.core.director_prefill import build_director_hydration_payload
from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.core.pitch import get_pitch_for_view
from engine.pipeline.core.sportmonks_connector import (
    convert_sportmonks_goal_to_playbook,
    sportmonks_fixture_to_goal_records,
)
from engine.pipeline.core.tactical_ambient import is_in_shooter_sightline
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.timeline_to_composite import generate_composite_job


def _paths_cfg() -> dict:
    return load_paths_config(ROOT / "config" / "paths_config.json")


def _build_chaos_chain_playbook(view_id: str) -> dict:
    pitch = get_pitch_for_view(view_id, "home")
    flanker_pos = list(pitch.logical_to_screen(-38.0, 13.0))
    first_shot_pos = list(pitch.logical_to_screen(-43.0, 2.2))
    parry_target_pos = list(pitch.logical_to_screen(-44.0, -1.8))
    friedl_pos = list(pitch.logical_to_screen(-43.2, 1.0))

    return {
        "playbook_type": "open_play",
        "view": view_id,
        "goal_side": "home",
        "is_away_goal": False,
        "aspect_ratio": "9:16",
        "camera_mode": "dynamic",
        "use_eight_way": True,
        "ambient_crowd": "full",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "gk_kit": "gk_away",
        "is_goal": True,
        "celebration_closeup": True,
        "match_minute": "53'",
        "score": "0:0",
        "match_context": {
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "home_score": 0,
            "away_score": 0,
            "time_str": "53'",
        },
        "cast": {
            "passer": "arthur",
            "striker": "friedl",
            "defender": "chabot",
            "gk": "bredlow",
        },
        "steps": [
            {
                "step_type": "flank",
                "actor": "arthur",
                "secondary_actor": "fullkrug",
                "pass_style": "cross",
                "flight_dur": 0.95,
                "apex_height": 180.0,
                "start_pos": flanker_pos,
                "target_pos": first_shot_pos,
                "receiver_start_pos": list(pitch.logical_to_screen(-40.5, 4.0)),
            },
            {
                "step_type": "finish",
                "actor": "fullkrug",
                "secondary_actor": "bredlow",
                "finish_type": "header",
                "finish_target": "goal_right_down",
                "outcome": "gk_block",
                "start_pos": first_shot_pos,
            },
            {
                "step_type": "gk_parry",
                "actor": "bredlow",
                "secondary_actor": "chabot",
                "dive_side": "right",
                "parry_height": "mid",
                "recovery_mode": "stay_down",
                "target_pos": parry_target_pos,
            },
            {
                "step_type": "clearance_fail",
                "actor": "chabot",
                "team_role": "defense",
                "secondary_actor": "friedl",
                "body_part": "head",
                "start_pos": parry_target_pos,
                "target_pos": friedl_pos,
            },
            {
                "step_type": "finish",
                "actor": "friedl",
                "secondary_actor": "bredlow",
                "finish_type": "power",
                "finish_foot": "left",
                "finish_target": "goal_left_down",
                "outcome": "goal",
                "start_pos": friedl_pos,
            },
        ],
    }


@pytest.mark.parametrize("view_id", ["front_view", "side_view"])
def test_j2_gk_parry_chaos_chain_single_gk_no_overlap_no_teleport_and_late_goal(view_id: str):
    """
    Prüft die komplette Chaos-Kette (`flank -> finish -> gk_parry -> clearance_fail(head) -> finish(goal)`)
    in `front_view` UND `side_view`:
      - Exakt 1 `player_gk` ohne zeitliche Layer-Überlappungen und ohne Rück-Teleport zur Tormitte.
      - Lückenlose Ball-`mode_timeline` inkl. GK-Handschuh -> Kopfhöhe-Abpraller -> Nachschuss -> Tor.
      - Scoreboard-Flip & `bg_net_wobble` passieren erst beim echten End-Tor (nicht bei `t_parry`).
      - `gk_deflect`-SFX liegt bei `t_parry`.
    """
    pb = _build_chaos_chain_playbook(view_id)
    tl = generate_timeline_from_playbook(pb)
    comp = generate_composite_job(tl, _paths_cfg())

    # 1. Exakt 1 player_gk Entity
    gk_entities = [e for e in tl["entities"] if e.get("entity_id") == "player_gk"]
    assert len(gk_entities) == 1, f"Erwartet exakt 1 player_gk, gefunden: {len(gk_entities)}"
    gk_ent = gk_entities[0]
    gk_acts = gk_ent.get("actions") or []
    assert any("gk_jump" in str(a.get("action_id", "")) or "gk_block" in str(a.get("action_id", "")) for a in gk_acts)

    # Keine zeitlichen Layer-Überlappungen und kein Rück-Teleport auf player_gk im Comp-JSON
    gk_layers = [l for l in comp["layers"] if l.get("entity_id") == "player_gk"]
    assert len(gk_layers) >= 2
    gk_layers.sort(key=lambda l: (float(l["t_start"]), float(l["t_end"])))
    for prev_l, cur_l in zip(gk_layers, gk_layers[1:]):
        assert float(cur_l["t_start"]) >= float(prev_l["t_end"]) - 0.015, (
            f"GK-Layer überlappen in {view_id}: {prev_l['name']} [{prev_l['t_start']}..{prev_l['t_end']}] vs "
            f"{cur_l['name']} [{cur_l['t_start']}..{cur_l['t_end']}]"
        )
        p_end = prev_l["anim"]["pos"][-1]
        c_start = cur_l["anim"]["pos"][0]
        jump_dist = math.hypot(float(c_start["x"]) - float(p_end["x"]), float(c_start["y"]) - float(p_end["y"]))
        assert jump_dist <= 35.0, (
            f"GK-Teleport erkannt in {view_id} zwischen {prev_l['name']} und {cur_l['name']}: {jump_dist:.1f}px"
        )

    # 2. Lückenlose Ball-mode_timeline
    ball_props = [p for p in tl["props"] if p.get("prop_entity_id") == "ball"]
    assert len(ball_props) == 1
    modes = ball_props[0]["mode_timeline"]
    assert len(modes) >= 5, f"Erwartet >= 5 Ball-Segmente (Flanke, Schuss, Parade, Klärung, Nachschuss), got {len(modes)}"
    for m_prev, m_cur in zip(modes, modes[1:]):
        gap = abs(float(m_cur["t_start"]) - float(m_prev["t_end"]))
        assert gap <= 0.025, f"Ball-Timeline-Lücke in {view_id}: {m_prev['t_end']} -> {m_cur['t_start']} ({gap:.3f}s)"

    # 3. Parade-Zeitpunkt < Tor-Zeitpunkt; Net-Wobble & Scoreboard-Flip erst beim End-Tor
    t_parry = float((tl.get("metadata") or {}).get("t_parry", 0.0))
    t_goal = float((tl.get("goal_event") or {}).get("t_goal", 0.0))
    assert t_parry > 0.5, f"t_parry muss > 0.5s sein, got {t_parry}"
    assert t_goal > t_parry + 1.0, f"t_goal ({t_goal}) muss deutlich nach t_parry ({t_parry}) liegen!"
    assert tl["goal_event"]["scoring_player"] == "friedl"

    wobble_layers = [l for l in comp["layers"] if "bg_net_wobble" in str(l.get("name", ""))]
    assert wobble_layers, f"Kein bg_net_wobble in {view_id} gefunden!"
    assert abs(float(wobble_layers[0]["t_start"]) - t_goal) <= 0.05, (
        f"bg_net_wobble darf erst bei t_goal ({t_goal}) starten, nicht bei {wobble_layers[0]['t_start']}"
    )

    # 4. Audio-SFX enthält gk_deflect bei t_parry
    cues = extract_audio_cues_from_timeline(tl, project_root=ROOT)
    assert any(
        c.get("cue_id") == "gk_deflect" and abs(float(c.get("t_sec", c.get("t_start", -99.0))) - t_parry) <= 0.25
        for c in cues
    ), f"Kein gk_deflect SFX-Cue bei t_parry={t_parry} gefunden: {[ (c.get('cue_id'), c.get('t_sec', c.get('t_start'))) for c in cues ]}"


def test_j2_gk_parry_player_tracks_roundtrip():
    """Prüft `gk_parry` im Director-UI `player_tracks`-Format (Multi-Track Sequencer)."""
    pitch = get_pitch_for_view("front_view", "home")
    p_shot = pitch.logical_to_screen(-42.0, 2.0)
    p_reb = pitch.logical_to_screen(-43.5, -1.5)
    pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "gk_kit": "gk_away",
        "is_goal": True,
        "cast": {"passer": "arthur", "striker": "friedl", "gk": "bredlow"},
        "player_tracks": {
            "p1": {
                "player_id": "fullkrug",
                "team_role": "attack",
                "spawn_pos": {"x": p_shot[0], "y": p_shot[1]},
                "actions": [
                    {"action_type": "finish", "finish_type": "power", "finish_target": "goal_right_down", "outcome": "gk_block"},
                    {"action_type": "gk_parry", "dive_side": "right", "recovery_mode": "stay_down", "target_actor": "p2", "target_pos": {"x": p_reb[0], "y": p_reb[1]}},
                ],
            },
            "p2": {
                "player_id": "friedl",
                "team_role": "attack",
                "spawn_pos": {"x": p_reb[0], "y": p_reb[1]},
                "actions": [
                    {"action_type": "finish", "finish_type": "power", "finish_foot": "left", "finish_target": "goal_left_down", "outcome": "goal"},
                ],
            },
        },
    }
    tl = generate_timeline_from_playbook(pb)
    assert tl["goal_event"]["is_goal"] is True
    assert tl["goal_event"]["scoring_player"] == "friedl"
    assert (tl.get("metadata") or {}).get("t_parry") is not None
    assert len([e for e in tl["entities"] if e.get("entity_id") == "player_gk"]) == 1


def test_j2_team_display_overrides_sportmonks_proxy_gladbach_card(tmp_path: Path):
    """
    Prüft Quick-Win 1: Bei Sportmonks-Proxy-Gegnern (`fixture_id=19735100`, `27'` Kevin Diks)
    erscheint `BORUSSIA M'GLADBACH` (statt `VFB STUTTGART`) auf der Close-Up-Torkarte,
    und `director_prefill` + UI reichen `team_display_overrides` durch.
    """
    sample_path = ROOT / "scratch" / "sportmonks_sample_fixture.json"
    if not sample_path.is_file():
        pytest.skip(f"Lokale Scratch-Fixture nicht vorhanden: {sample_path}")
    fx_data = json.loads(sample_path.read_text(encoding="utf-8"))

    records = sportmonks_fixture_to_goal_records(fx_data, view="front_view", aspect_ratio="9:16", project_root=ROOT)
    diks_rec = next(r for r in records if "diks" in r["scorer_name"].lower())
    ev = diks_rec["event_payload"]
    assert ev.team_display_overrides is not None
    assert "gladbach" in str(ev.team_display_overrides.get("vfb_stuttgart", "")).lower()

    pb_dict = convert_sportmonks_goal_to_playbook(ev, project_root=ROOT)
    assert "gladbach" in str((pb_dict.get("team_display_overrides") or {}).get("vfb_stuttgart", "")).lower()

    tl = generate_timeline_from_playbook(pb_dict)
    assert "gladbach" in str((tl.get("render", {}).get("team_display_overrides") or {}).get("vfb_stuttgart", "")).lower()

    cc_cfg = build_celebration_closeup_job_config(
        timeline=tl,
        render=tl["render"],
        paths_cfg=_paths_cfg(),
        assets_root=ROOT / "assets",
        out_w=1440,
        out_h=2560,
    )
    assert cc_cfg is not None
    assert "gladbach" in str(cc_cfg.get("club_display_name", "")).lower(), f"Got: {cc_cfg.get('club_display_name')}"
    assert "stuttgart" not in str(cc_cfg.get("club_display_name", "")).lower()

    # Torkarte rendern in tmp_path
    out_card = tmp_path / "diks_gladbach_card.png"
    card_path, cx, cy = render_closeup_scorer_card(
        assets_root=ROOT / "assets",
        project_root=ROOT,
        scorer_name=cc_cfg["scorer_name"],
        number=cc_cfg["number"],
        club_id=cc_cfg["club_id"],
        club_display_name=cc_cfg["club_display_name"],
        score_display=cc_cfg["score_display"],
        minute_str=cc_cfg["minute_str"],
        distance_m=cc_cfg["distance_m"],
        finish_label=cc_cfg["finish_label"],
        brand_tag="@OVERTURBO",
        aspect_ratio="9:16",
        out_path=out_card,
    )
    assert card_path.is_file() and card_path.stat().st_size > 15_000

    # Director-Prefill Payload prüft Durchreichen
    hyd = build_director_hydration_payload(fx_data, source_used="sample", project_root=ROOT)
    assert "gladbach" in str((hyd.get("team_display_overrides") or {}).get("vfb_stuttgart", "")).lower()


def test_j2_short_unassisted_open_play_goal_has_net_wobble_and_no_hallucinated_passer():
    """
    Prüft Quick-Wins 2 & 3:
      - Kurzes unassisted Open-Play-Tor (`3.5 m`, `tap_in`) UND `lob_finish` haben IMMER `bg_net_wobble_*`!
      - Der generierte TTS-Kommentar nennt KEINEN erfundenen Passer (kein 'Arthur', 'Weiser', 'sieht').
    """
    ev = MatchEventPayload(
        event_id="j2_short_unassisted_3_5m",
        event_type="open_play",
        play_pattern="regular_play",
        coord_system="normalized_100",
        start_x=96.5,
        start_y=50.0,
        end_x=96.5,
        end_y=50.0,
        goal_mouth_y=52.5,
        goal_mouth_z=0.55,
        target="goal_right_down",
        outcome="goal",
        shooter_id="fullkrug",
        passer_id=None,
        goalkeeper_id="bredlow",
        defender_id="chabot",
        body_part="right_foot",
        finish_type="tap_in",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        attacking_team="werder_bremen",
        defending_team="vfb_stuttgart",
        home_kit="away",
        away_kit="away",
        view="front_view",
        target_goal_side="home",
        aspect_ratio="9:16",
        ambient_crowd="full",
        score_home=2,
        score_away=3,
        minute="90+2'",
        player_display_overrides={
            "fullkrug": {"name": "Niclas Füllkrug", "number": 10},
            "arthur": {"name": "Arthur", "number": 22},
        },
        celebration_closeup=True,
    )
    pb_dict = convert_match_event_to_playbook(ev, project_root=ROOT)
    tl = generate_timeline_from_playbook(pb_dict)
    comp = generate_composite_job(tl, _paths_cfg())

    # 1. Garantiertes bg_net_wobble_* statt bg_net_static_*
    net_names = [str(l.get("name", "")) for l in comp["layers"] if "bg_net" in str(l.get("name", ""))]
    assert any("bg_net_wobble" in n for n in net_names), f"Kein bg_net_wobble bei 3.5m-Tor gefunden: {net_names}"
    assert not any("bg_net_static" in n for n in net_names), f"Darf nicht auf bg_net_static zurückfallen: {net_names}"

    # 2. Kein halluzinierter Passer im TTS-Kommentar
    com = generate_commentary_script(tl, playbook_data=pb_dict, project_root=ROOT)
    txt = str(com.get("text", ""))
    assert "Niclas Füllkrug" in txt, f"Torschütze fehlt im Kommentar: {txt}"
    for forbidden in ("Arthur", "Weiser", "sieht", "Mitspieler"):
        assert forbidden.lower() not in txt.lower(), f"Halluzinierter Passer '{forbidden}' im Solo-Kommentar: {txt}"

    # 3. Auch bei `lob_finish` ist `bg_net_wobble_*` garantiert vorhanden
    pitch = get_pitch_for_view("front_view", "home")
    lob_pb = {
        "playbook_type": "open_play",
        "view": "front_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "gk_kit": "gk_away",
        "is_goal": True,
        "cast": {"striker": "fullkrug", "gk": "bredlow"},
        "steps": [
            {
                "step_type": "lob_finish",
                "actor": "fullkrug",
                "secondary_actor": "bredlow",
                "finish_type": "lob",
                "finish_trajectory": "lob",
                "finish_target": "goal_right_down",
                "outcome": "goal",
                "start_pos": list(pitch.logical_to_screen(-44.0, 1.0)),
            }
        ],
    }
    tl_lob = generate_timeline_from_playbook(lob_pb)
    comp_lob = generate_composite_job(tl_lob, _paths_cfg())
    lob_nets = [str(l.get("name", "")) for l in comp_lob["layers"] if "bg_net" in str(l.get("name", ""))]
    assert any("bg_net_wobble" in n for n in lob_nets), f"Kein bg_net_wobble bei lob_finish: {lob_nets}"


def test_j2_front_view_shooter_sightline_corridor_clear():
    """
    Prüft Quick-Win 4: In `front_view` steht kein Ambient-Spieler im schmalen frontalen
    Sichtlinien-Korridor (`±0.95 m` seitlich, bis `3.5 m` in Kamera-Richtung vor dem finalen Schützen).
    """
    pb = _build_chaos_chain_playbook("front_view")
    tl = generate_timeline_from_playbook(pb)
    pitch = get_pitch_for_view("front_view", "home")

    # Exakte Schussposition des finalen Torschützen (`friedl`)
    friedl_ent = next(e for e in tl["entities"] if e.get("player_id") == "friedl" and not e.get("is_ambient"))
    sp = friedl_ent["spawn_offset"]
    shot_l = tuple(float(v) for v in pitch.screen_to_logical(float(sp["x"]), float(sp["y"])))
    direction = -1.0  # Home-Tor bei x = -52.5

    amb_ents = [e for e in tl["entities"] if e.get("is_ambient")]
    assert len(amb_ents) >= 4
    for ent in amb_ents:
        asp = ent["spawn_offset"]
        sx, sy = float(asp["x"]), float(asp["y"])
        lx, ly = pitch.screen_to_logical(sx, sy)
        assert not is_in_shooter_sightline(lx, ly, shot_l, direction, half_width_m=0.90, depth_m=3.5), (
            f"Ambient {ent['entity_id']} blockiert beim Spawn die Sichtlinie vor Friedl: "
            f"amb=({lx:.2f},{ly:.2f}) vs shot=({shot_l[0]:.2f},{shot_l[1]:.2f})"
        )
        # Auch nach Phase-B-Shift darf kein Ambient direkt in die Sichtlinie laufen
        cur_x, cur_y = sx, sy
        for act in ent.get("actions", []):
            rs = act.get("routes") or []
            if rs:
                cur_x += float(rs[-1].get("x", 0.0))
                cur_y += float(rs[-1].get("y", 0.0))
            alx, aly = pitch.screen_to_logical(cur_x, cur_y)
            assert not is_in_shooter_sightline(alx, aly, shot_l, direction, half_width_m=0.90, depth_m=3.5), (
                f"Ambient {ent['entity_id']} läuft in die Sichtlinie vor Friedl ({act.get('action_id')}): "
                f"amb=({alx:.2f},{aly:.2f}) vs shot=({shot_l[0]:.2f},{shot_l[1]:.2f})"
            )


def test_j2_director_ui_assets_contain_gk_parry_and_team_overrides():
    """Prüft, dass die ausgelagerten UI-Dateien `gk_parry` und `team_display_overrides` sauber bereitstellen."""
    prim_js = (ROOT / "api" / "static" / "open_play_primitives_ui.js").read_text(encoding="utf-8")
    prefill_js = (ROOT / "api" / "static" / "sportmonks_prefill.js").read_text(encoding="utf-8")
    index_html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")

    assert "gk_parry" in prim_js
    assert "TW-Parade" in prim_js
    assert "addTrackAction('gk_parry')" in index_html
    assert "team_display_overrides" in prefill_js


@pytest.mark.parametrize("view_id", ["front_view", "side_view"])
def test_j2_5_ballistic_gravity_coupling_no_float_freeze_on_parry_and_clearances(view_id: str):
    """
    Paket J2.5 Physik-Regression:
      - `gk_parry` und verkettete `clearance_fail(head)`-Bögen folgen echter Erdbeschleunigung
        (`7.0 <= g_eff <= 13.5 m/s²`, kein Mondgravitations- oder Helium-Schweben!).
      - Für kurze Distanzen (`<= 5 m`) liegt `flight_dur <= 0.85 s`.
      - Kein statisches Hold-Segment zwischen `t_parry` und den Kopfball-Kontakten,
        und spürbare Ballbewegung in jedem `0.10 s`-Fenster.
    """
    from types import SimpleNamespace
    from engine.pipeline.resolvers.open_play_primitives import (
        compute_ballistic_arc_params,
        get_vertical_px_per_meter,
    )

    pitch = get_pitch_for_view(view_id, "home")
    ctx_stub = SimpleNamespace(pitch=pitch, bg_ctx={"view": view_id, "bg_view": view_id}, is_front=(view_id == "front_view"))
    ppm = get_vertical_px_per_meter(750.0 if view_id == "front_view" else 870.0, ctx_stub)

    # 1. Direkte Ballistik-Formel für kurze & mittlere Distanzen + explizites arc_height
    t_short, arc_short, g_short = compute_ballistic_arc_params(dist_m=3.8, px_per_m=ppm, mode="gk_parry")
    assert 0.44 <= t_short <= 0.75, f"Kurzer Abpraller muss knackig sein: {t_short}s"
    assert 8.5 <= g_short <= 11.5, f"g_eff außerhalb [8.5..11.5]: {g_short}"

    t_clr, arc_clr, g_clr = compute_ballistic_arc_params(dist_m=4.2, px_per_m=ppm, mode="clearance_fail")
    assert 0.45 <= t_clr <= 0.80, f"Kurze Klärung muss knackig sein: {t_clr}s"
    assert 8.5 <= g_clr <= 11.5, f"g_eff außerhalb [8.5..11.5]: {g_clr}"

    t_high, arc_high, g_high = compute_ballistic_arc_params(dist_m=5.0, px_per_m=ppm, mode="gk_parry", explicit_arc_px=95.0)
    assert 8.5 <= g_high <= 11.5, f"Expliziter hoher Bogen muss T an g koppeln: T={t_high}s, g={g_high}"

    # 2. End-to-End 5-Stationen-Chaos-Kette inkl. kurzem Abpraller (<= 5 m) & 2x Kopfball-Klärung
    flanker_pos = list(pitch.logical_to_screen(-38.0, 12.5))
    first_hdr_pos = list(pitch.logical_to_screen(-43.0, 2.5))
    def1_pos = list(pitch.logical_to_screen(-48.0, -1.8))  # ~4.8 m vor Torlinie -> kurzer direkter Abpraller!
    def2_pos = list(pitch.logical_to_screen(-44.0, 2.6))   # ~5.9 m Kopf-zu-Kopf
    friedl_pos = list(pitch.logical_to_screen(-43.5, -0.5))

    pb = _build_chaos_chain_playbook(view_id)
    pb["steps"] = [
        {
            "step_type": "flank",
            "actor": "arthur",
            "secondary_actor": "fullkrug",
            "pass_style": "cross",
            "flight_dur": 0.95,
            "apex_height": 180.0,
            "start_pos": flanker_pos,
            "target_pos": first_hdr_pos,
            "receiver_start_pos": list(pitch.logical_to_screen(-40.5, 4.2)),
        },
        {
            "step_type": "finish",
            "actor": "fullkrug",
            "secondary_actor": "bredlow",
            "finish_type": "header",
            "finish_target": "goal_right_down",
            "outcome": "gk_block",
            "start_pos": first_hdr_pos,
        },
        {
            "step_type": "gk_parry",
            "actor": "bredlow",
            "secondary_actor": "chabot",
            "dive_side": "right",
            "parry_height": "mid",
            "recovery_mode": "stay_down",
            "target_pos": def1_pos,
        },
        {
            "step_type": "clearance_fail",
            "actor": "chabot",
            "team_role": "defense",
            "secondary_actor": "karazor",
            "body_part": "head",
            "start_pos": def1_pos,
            "target_pos": def2_pos,
        },
        {
            "step_type": "clearance_fail",
            "actor": "karazor",
            "team_role": "defense",
            "secondary_actor": "friedl",
            "body_part": "head",
            "start_pos": def2_pos,
            "target_pos": friedl_pos,
        },
        {
            "step_type": "finish",
            "actor": "friedl",
            "secondary_actor": "bredlow",
            "finish_type": "power",
            "finish_foot": "left",
            "finish_target": "goal_left_down",
            "outcome": "goal",
            "start_pos": friedl_pos,
        },
    ]

    tl = generate_timeline_from_playbook(pb)
    t_parry = float((tl.get("metadata") or {}).get("t_parry", 0.0))
    assert t_parry > 0.5

    ball_prop = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    modes = ball_prop["mode_timeline"]

    # Finde das Parade-Abprall-Segment (startet exakt bei t_parry) und das 1. Kopfball-Klärungs-Segment direkt danach
    parry_idx = next(i for i, m in enumerate(modes) if abs(float(m["t_start"]) - t_parry) <= 0.02)
    parry_seg = modes[parry_idx]
    clr1_seg = modes[parry_idx + 1]

    # Kein künstliches Hold-Segment zwischen Parade und 1. Klärung
    assert abs(float(clr1_seg["t_start"]) - float(parry_seg["t_end"])) <= 0.02

    parry_dur = float(parry_seg["t_end"]) - float(parry_seg["t_start"])
    assert parry_dur <= 0.85, f"Kurzer Abpraller in {view_id} zu lang: {parry_dur:.3f}s"

    for seg_label, seg in (("gk_parry", parry_seg), ("clearance_1", clr1_seg)):
        pos_keys = seg["anim"]["pos"]
        dur = float(seg["t_end"]) - float(seg["t_start"])
        assert len(pos_keys) >= 10
        p0, pm, p1 = pos_keys[0], pos_keys[len(pos_keys) // 2], pos_keys[-1]

        # Effektive Erdbeschleunigung aus den tatsächlichen Ball-Keyframes messen:
        z0 = float(p0["ground_y"]) - float(p0["y"])
        zm = float(pm["ground_y"]) - float(pm["y"])
        z1 = float(p1["ground_y"]) - float(p1["y"])
        t_span_k = max(1e-4, float(p1["t"]) - float(p0["t"]))
        u_m = (float(pm["t"]) - float(p0["t"])) / t_span_k
        chord_m = (1.0 - u_m) * z0 + u_m * z1
        dh_px = (zm - chord_m) / max(1e-4, 4.0 * u_m * (1.0 - u_m))
        seg_ppm = get_vertical_px_per_meter(float(pm["ground_y"]), ctx_stub)
        g_eff = (8.0 * (dh_px / seg_ppm)) / max(1e-4, dur ** 2)
        assert 7.0 <= g_eff <= 13.5, (
            f"{seg_label} in {view_id} hat unphysikalische Gravitation g_eff={g_eff:.2f} m/s² "
            f"(dur={dur:.3f}s, dh_px={dh_px:.1f}, ppm={seg_ppm:.1f})"
        )

        # In jedem 0.10 s-Fenster bewegt sich der Ball spürbar (kein Einfrieren am Scheitelpunkt!)
        t0_k = float(p0["t"])
        t1_k = float(p1["t"])

        def _sample_xy(t_q: float):
            for a, b in zip(pos_keys, pos_keys[1:]):
                if float(a["t"]) - 1e-6 <= t_q <= float(b["t"]) + 1e-6:
                    span = max(1e-6, float(b["t"]) - float(a["t"]))
                    f = (t_q - float(a["t"])) / span
                    return (
                        float(a["x"]) + (float(b["x"]) - float(a["x"])) * f,
                        float(a["y"]) + (float(b["y"]) - float(a["y"])) * f,
                    )
            return float(p1["x"]), float(p1["y"])

        t_cur = t0_k
        t_lim = t1_k - 0.10
        while t_cur <= t_lim + 1e-4:
            x0, y0 = _sample_xy(t_cur)
            x1, y1 = _sample_xy(t_cur + 0.10)
            step_disp = math.hypot(x1 - x0, y1 - y0)
            assert step_disp >= 3.5, (
                f"{seg_label} in {view_id} friert bei t={t_cur:.2f}..{t_cur+0.10:.2f}s ein (disp={step_disp:.2f}px)"
            )
            t_cur += 0.10


def _build_j2_6_dinkci_tracks(p1_has_leading_run: bool) -> dict:
    """
    Exaktes Praxisszenario aus dem Director-UI (`85'` Dinkçi, side_view):
      - p1 (`dinkci`, Tab 1): optional `run` (1236,808)->(968,808), dann `carry` (968,808)->(799,808) + `finish`
      - p2 (`deman`, Tab 2): `carry` -> `flank` auf `p3`
      - p3 (`mittelstadt`, Tab 3, defense): `clearance_fail(head)` auf `p1` (`target_sync="receiver_run"`)
    """
    p1_actions = []
    if p1_has_leading_run:
        p1_actions.append({
            "action_type": "run",
            "target_pos": {"x": 968.0, "y": 808.0},
            "speed": 6.5,
            "action_override": "fast_run",
        })
    p1_actions.extend([
        {
            "action_type": "carry",
            "target_pos": {"x": 799.0, "y": 808.0},
            "speed": 6.2,
            "action_override": "run_with_ball",
        },
        {
            "action_type": "finish",
            "finish_type": "power",
            "finish_foot": "left",
            "finish_target": "goal_right_down",
            "outcome": "goal",
        },
    ])

    return {
        "p1": {
            "player_id": "dinkci",
            "team_role": "attack",
            "spawn_pos": {"x": 1236.0 if p1_has_leading_run else 968.0, "y": 808.0},
            "actions": p1_actions,
        },
        "p2": {
            "player_id": "deman",
            "team_role": "attack",
            "spawn_pos": {"x": 1520.0, "y": 930.0},
            "actions": [
                {
                    "action_type": "carry",
                    "target_pos": {"x": 1410.0, "y": 910.0},
                    "speed": 6.5,
                },
                {
                    "action_type": "flank",
                    "target_actor": "p3",
                    "target_sync": "receiver_stand",
                    "pass_style": "cross",
                    "flight_dur": 0.9,
                    "apex_height": 150.0,
                    "target_pos": {"x": 920.0, "y": 855.0},
                },
            ],
        },
        "p3": {
            "player_id": "mittelstadt",
            "team_role": "defense",
            "spawn_pos": {"x": 920.0, "y": 855.0},
            "actions": [
                {
                    "action_type": "clearance_fail",
                    "target_actor": "p1",
                    "target_sync": "receiver_run",
                    "body_part": "head",
                    "arc_height": 120.0,
                    # Absichtlich falscher/veralteter Spawn-Wert im Payload, um echte Backend-Sync zu beweisen:
                    "target_pos": {"x": 1236.0, "y": 808.0},
                }
            ],
        },
    }


def test_j2_6_clearance_fail_syncs_receiver_run_and_never_turns_run_into_carry():
    """
    Paket J2.6 Test 1 (Bug A + Bug B):
      - `p2` (Deman) -> `p3` (Mittelstädt, `clearance_fail(head)` mit `target_sync="receiver_run"`)
        -> `p1` (Dinkçi, `run (1236,808)->(968,808)` + `carry (968,808)->(799,808)` + `finish`).
      - `p2` startet bei `t = 0.0` (Graph-Wurzel trotz `p1` auf Tab 1).
      - `clearance_fail` landet bei `(968, 808)` (Laufziel von `p1`, NICHT Spawn `(1236, 808)`!).
      - `p1` hat exakt EINEN `carry`-Step (`(968, 808) -> (799, 808)`), KEIN `carry` für den off-ball `run`.
      - In der generierten Timeline läuft `p1` ballfrei per `fast_run` von `(1236, 808)` nach `(968, 808)`
        synchronisiert zur Kopfball-Flugphase und übernimmt dort direkt den Ball zum Dribbling & Abschluss.
    """
    from engine.pipeline.resolvers.open_play_steps import convert_player_tracks_to_steps

    pitch = get_pitch_for_view("side_view", "home")
    tracks = _build_j2_6_dinkci_tracks(p1_has_leading_run=True)

    steps = convert_player_tracks_to_steps(tracks, pitch)
    assert len(steps) >= 5, f"Zu wenige Steps erzeugt: {[s.step_type for s in steps]}"

    # 1. Graph-Wurzel p2 (deman) startet bei t = 0.0
    assert steps[0].actor == "deman", f"Erwartet deman als Startspieler, bekam {steps[0].actor}"
    assert [s.step_type for s in steps] == ["carry", "flank", "clearance_fail", "carry", "finish"]

    # 2. clearance_fail landet beim Run-Ziel (968, 808) und speichert receiver_start_pos=(1236, 808)
    clr_step = steps[2]
    assert clr_step.actor == "mittelstadt"
    assert clr_step.secondary_actor == "dinkci"
    assert clr_step.target_pos is not None
    assert math.hypot(clr_step.target_pos[0] - 968.0, clr_step.target_pos[1] - 808.0) < 2.0, (
        f"clearance_fail muss bei (968, 808) landen, nicht {clr_step.target_pos}"
    )
    assert clr_step.receiver_start_pos is not None
    assert math.hypot(clr_step.receiver_start_pos[0] - 1236.0, clr_step.receiver_start_pos[1] - 808.0) < 2.0

    # 3. Exakt EIN carry-Step für dinkci, ab (968, 808) -> (799, 808) (kein `run`->`carry`!)
    dinkci_carries = [s for s in steps if s.actor == "dinkci" and s.step_type == "carry"]
    assert len(dinkci_carries) == 1, f"Dinkçi darf exakt 1 carry-Step haben, bekam {len(dinkci_carries)}"
    assert math.hypot(dinkci_carries[0].start_pos[0] - 968.0, dinkci_carries[0].start_pos[1] - 808.0) < 2.0
    assert math.hypot(dinkci_carries[0].target_pos[0] - 799.0, dinkci_carries[0].target_pos[1] - 808.0) < 2.0

    # 4. End-to-End Timeline-Check: Dinkçi startet bei (1236, 808), läuft off-ball während des Flugs nach (968, 808)
    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "gk_kit": "gk_away",
        "is_goal": True,
        "cast": {"striker": "dinkci", "passer": "deman", "defender": "mittelstadt", "gk": "bredlow"},
        "player_tracks": tracks,
    }
    tl = generate_timeline_from_playbook(pb)
    dinkci_ent = next(e for e in tl["entities"] if e.get("player_id") == "dinkci" and not e.get("is_ambient"))
    sp = dinkci_ent["spawn_offset"]
    assert math.hypot(float(sp["x"]) - 1236.0, float(sp["y"]) - 808.0) < 5.0, (
        f"Dinkçi muss an seinem Run-Startpunkt (1236, 808) spawnen, bekam {sp}"
    )

    def _action_windows(ent: dict):
        out = []
        t_cur = 0.0
        for a in ent.get("actions") or []:
            dur = float(a.get("duration_sec", 0.0))
            out.append((t_cur, t_cur + dur, a))
            t_cur += dur
        return out

    wins = _action_windows(dinkci_ent)
    fast_runs = [(ts, te, a) for ts, te, a in wins if a.get("action_id") == "fast_run"]
    rwb_acts = [(ts, te, a) for ts, te, a in wins if a.get("action_id") == "run_with_ball"]
    assert len(fast_runs) >= 1, f"Kein off-ball fast_run für Dinkçi geplant: {[a.get('action_id') for _, _, a in wins]}"
    assert len(rwb_acts) == 1, f"Erwartet genau 1 run_with_ball-Dribbling für Dinkçi: {[a.get('action_id') for _, _, a in wins]}"

    # Der off-ball Lauf endet synchron vor/beim Start des Dribblings (kein 5-Sekunden-Idle-Stall!)
    run_ts, run_te, _ = fast_runs[0]
    drb_ts, drb_te, _ = rwb_acts[0]
    assert run_te <= drb_ts + 0.08
    assert drb_ts - run_te < 0.25, (
        f"Lücke zwischen off-ball Lauf ({run_te:.2f}s) und Dribbling ({drb_ts:.2f}s) zu groß!"
    )

    # Deman & Mittelstädt sind beide aktiv in der Timeline vorhanden
    active_ids = {e.get("player_id") for e in tl["entities"] if not e.get("is_ambient")}
    assert {"deman", "mittelstadt", "dinkci"}.issubset(active_ids)


def test_j2_6_graph_root_starts_with_p2_even_when_p1_begins_directly_with_carry():
    """
    Paket J2.6 Test 2 (Bug B):
      - `p1` (Tab 1, Dinkçi) hat KEIN `run`, sondern startet direkt mit `carry` + `finish`.
      - Trotzdem muss `p2` (Deman) als Graph-Wurzel (`in_degree == 0`, `out_degree > 0`) bei `t = 0.0` starten,
        an `p3` (Mittelstädt) flanken, dieser per `clearance_fail(head)` an `p1` (Dinkçi) abprallen lassen,
        und erst danach übernimmt `p1` mit `carry` + `finish` (keiner der ergänzten Tabs wird ignoriert!).
    """
    from engine.pipeline.resolvers.open_play_steps import convert_player_tracks_to_steps

    pitch = get_pitch_for_view("side_view", "home")
    tracks = _build_j2_6_dinkci_tracks(p1_has_leading_run=False)

    steps = convert_player_tracks_to_steps(tracks, pitch)
    assert [s.step_type for s in steps] == ["carry", "flank", "clearance_fail", "carry", "finish"]
    assert [s.actor for s in steps] == ["deman", "deman", "mittelstadt", "dinkci", "dinkci"]

    # Auch End-to-End Timeline startet mit Deman, nicht Dinkçi
    pb = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "gk_kit": "gk_away",
        "is_goal": True,
        "cast": {"striker": "dinkci", "passer": "deman", "defender": "mittelstadt", "gk": "bredlow"},
        "player_tracks": tracks,
    }
    tl = generate_timeline_from_playbook(pb)
    deman_ent = next(e for e in tl["entities"] if e.get("player_id") == "deman" and not e.get("is_ambient"))
    dinkci_ent = next(e for e in tl["entities"] if e.get("player_id") == "dinkci" and not e.get("is_ambient"))

    def _first_non_idle(ent: dict):
        t_cur = 0.0
        for a in ent.get("actions") or []:
            dur = float(a.get("duration_sec", 0.0))
            if a.get("action_id") != "idle":
                return t_cur, t_cur + dur, a
            t_cur += dur
        raise AssertionError(f"Keine non-idle Aktion auf {ent.get('entity_id')}")

    deman_ts, deman_te, deman_act = _first_non_idle(deman_ent)
    dinkci_ts, dinkci_te, dinkci_act = _first_non_idle(dinkci_ent)
    assert deman_ts < 0.25, f"Deman muss bei t~0 starten, bekam t={deman_ts:.2f}s ({deman_act})"
    assert dinkci_ts > deman_te, (
        f"Dinkçi darf erst nach Deman & Mittelstädt starten: deman=[{deman_ts:.2f}..{deman_te:.2f}], "
        f"dinkci=[{dinkci_ts:.2f}..{dinkci_te:.2f}]"
    )

    # UI-Assets enthalten Graph-Root (`inDegree`/`outDegree`) & Transfer-Sync für J1/J2-Primitives
    prim_js = (ROOT / "api" / "static" / "open_play_primitives_ui.js").read_text(encoding="utf-8")
    index_html = (ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert "consumeReceiverRunIfSynced" in prim_js
    assert "resolveReceiverRunOrSpawnPos" in prim_js
    assert "inDegree" in index_html and "outDegree" in index_html
    assert "isTransferAct" in index_html
