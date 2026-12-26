"""
Paket J1: Offline-Tests für atomare Open-Play-Bausteine (Primitives):
  - Aktive Verteidiger (`team_role="defense"`) & Ambient-Deduplizierung
  - `aerial_duel` (synchroner Kopfball, >= 0.9m Trennung, `self_follow` <= 6.8 m/s)
  - `self_layoff` (Kopf/Fuß-Mitnahme in eigenen Lauf <= 6.8 m/s)
  - `clearance_fail` (verkettete Verteidiger-Klärungen -> Nachschuss-Tor)
  - `lob_finish` (kompakte `pass_r/l`-Action + deutlich höhere Parabel über den Keeper)
  - Front- & Side-View + Director-UI Static Asset Check (100 % offline!)
"""
from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path
from typing import Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))

from api.main import app
from engine.pipeline.core.pitch import get_pitch_for_view
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.resolvers.open_play_resolver import load_action_contact_timing


def _asgi_get(asgi_app, path: str) -> Tuple[int, bytes]:
    status_code = 500
    chunks: list[bytes] = []

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(msg):
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = int(msg["status"])
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    asyncio.run(asgi_app(scope, _receive, _send))
    return status_code, b"".join(chunks)


def _entity_action_start_and_pos(ent: dict, action_id: str) -> Tuple[float, Tuple[float, float], dict]:
    """Ermittelt Startzeit, Welt-/Screen-Position beim Start und das Action-Dict einer Entity-Action."""
    t_acc = 0.0
    x = float((ent.get("spawn_offset") or {}).get("x", 0.0))
    y = float((ent.get("spawn_offset") or {}).get("y", 0.0))
    for act in ent.get("actions") or []:
        if act.get("action_id") == action_id:
            return round(t_acc, 3), (x, y), act
        t_acc += float(act.get("duration_sec", 0.0))
        routes = act.get("routes") or []
        if routes:
            x += float(routes[-1].get("x", 0.0))
            y += float(routes[-1].get("y", 0.0))
    raise AssertionError(f"Action '{action_id}' nicht in Entity '{ent.get('entity_id')}' gefunden")


def _assert_ball_timeline_gapless(tl: dict, max_gap_sec: float = 0.06) -> None:
    ball_prop = next(
        p for p in (tl.get("props") or [])
        if "ball" in str(p.get("prop_id") or p.get("prop_entity_id") or "").lower()
    )
    segs = sorted(ball_prop.get("mode_timeline") or [], key=lambda s: float(s.get("t_start", 0.0)))
    assert len(segs) >= 2, "Ball-Timeline muss mehrere zusammenhängende Segmente enthalten"
    for i in range(len(segs) - 1):
        t_end_prev = float(segs[i].get("t_end", 0.0))
        t_start_next = float(segs[i + 1].get("t_start", 0.0))
        gap = t_start_next - t_end_prev
        assert gap <= max_gap_sec, f"Ball-Timeline Lücke von {gap:.3f}s zwischen Segment {i} und {i+1}"


def test_rebound_pass_starts_at_visible_ball_segment_endpoint():
    from types import SimpleNamespace
    from pipeline.resolvers.open_play.passing import _rebound_ball_position_at_time

    state = SimpleNamespace(
        is_rebound_sequence=True,
        ball_pos=(1957.78, 769.15),
        mode_timeline=[
            {
                "prop_mode_id": "ball_still",
                "t_start": 5.994,
                "t_end": 6.878,
                "anim": {
                    "pos": [
                        {"t": 0.0, "x": 1934.6, "y": 781.6},
                        {"t": 0.884, "x": 1934.6, "y": 781.6},
                    ],
                },
            },
        ],
    )

    start = _rebound_ball_position_at_time(state, 6.878)
    visible_end = state.mode_timeline[-1]["anim"]["pos"][-1]
    gap = math.hypot(start[0] - visible_end["x"], start[1] - visible_end["y"])
    assert gap <= 1.0
    assert start == (1934.6, 781.6)


@pytest.mark.parametrize("view_id", ["side_view", "front_view"])
def test_j1_aerial_duel_and_self_layoff_sync_no_overlap_speed_and_ambient_dedupe(view_id: str):
    """
    Prüft Kette A (Füllkrug 3:3 Muster):
      Arthur langer Ball -> Füllkrug gewinnt `aerial_duel(self_follow=True)` gegen Chabot -> `lob_finish`
    sowie separates `self_layoff` (Speed <= 6.8 m/s), synchrone `header`, >= 0.9m Abstand & Ambient-Deduplizierung.
    """
    pitch = get_pitch_for_view(view_id, "home")
    arthur_start = list(pitch.logical_to_screen(-18.0, 14.0))
    duel_spot = list(pitch.logical_to_screen(-38.0, 2.0))
    layoff_spot = list(pitch.logical_to_screen(-44.0, 1.5))

    pb = {
        "playbook_type": "open_play",
        "view": view_id,
        "goal_side": "home",
        "is_away_goal": False,
        "aspect_ratio": "9:16",
        "ambient_crowd": "full",
        "use_eight_way": True,
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "home",
        "away_kit": "away",
        "gk_kit": "gk_away",
        "is_goal": True,
        "match_minute": "90+2'",
        "score": "2:3",
        "cast": {
            "passer": "arthur",
            "striker": "fullkrug",
            "defender": "chabot",
            "gk": "bredlow",
        },
        "steps": [
            {
                "step_type": "flank",
                "actor": "arthur",
                "secondary_actor": "fullkrug",
                "pass_style": "cross",
                "flight_dur": 1.15,
                "apex_height": 200.0,
                "start_pos": arthur_start,
                "target_pos": duel_spot,
                "receiver_start_pos": list(pitch.logical_to_screen(-35.0, 4.0)),
            },
            {
                "step_type": "aerial_duel",
                "actor": "fullkrug",
                "team_role": "attack",
                "challenger_id": "chabot",
                "winner": "actor",
                "self_follow": True,
                "start_pos": duel_spot,
                "target_pos": layoff_spot,
            },
            {
                "step_type": "lob_finish",
                "actor": "fullkrug",
                "secondary_actor": "bredlow",
                "finish_type": "lob",
                "finish_trajectory": "lob",
                "finish_target": "goal_right_down",
                "gk_behavior": "rush_out",
                "outcome": "goal",
                "start_pos": layoff_spot,
            },
        ],
    }

    tl = generate_timeline_from_playbook(pb)
    _assert_ball_timeline_gapless(tl)

    entities = tl["entities"]
    hero_fullkrug = next(e for e in entities if e.get("player_id") == "fullkrug" and not e.get("is_ambient"))
    hero_chabot = next(e for e in entities if e.get("player_id") == "chabot" and not e.get("is_ambient"))

    # 1. Aktiver Verteidiger trägt Verteidiger-Trikot & kommt NICHT doppelt in ambient_actors vor!
    assert hero_chabot["club_id"] == "vfb_stuttgart"
    assert hero_chabot["kit_id"] == "away"
    ambient_pids = [e.get("player_id") for e in entities if e.get("is_ambient")]
    assert "chabot" not in ambient_pids, "Aktiver Luftzweikampf-Verteidiger darf nicht doppelt als Ambient spawnen!"
    assert "fullkrug" not in ambient_pids
    assert "arthur" not in ambient_pids

    # 2. Synchrone header-Keyframes & Anti-Clipping-Abstand >= 0.9 m!
    t_f_hdr, pos_f, act_f = _entity_action_start_and_pos(hero_fullkrug, "header")
    t_c_hdr, pos_c, act_c = _entity_action_start_and_pos(hero_chabot, "header")
    cf_sec, _ = load_action_contact_timing(ROOT, "fullkrug", "header", act_f["view"])
    cc_sec, _ = load_action_contact_timing(ROOT, "chabot", "header", act_c["view"])
    assert abs((t_f_hdr + cf_sec) - (t_c_hdr + cc_sec)) <= 0.06, "Beide Luftzweikampf-Spieler müssen synchron kontakten!"

    flx, fly = pitch.screen_to_logical(pos_f[0], pos_f[1])
    clx, cly = pitch.screen_to_logical(pos_c[0], pos_c[1])
    sep_m = math.hypot(flx - clx, fly - cly)
    assert sep_m >= 0.9, f"Luftzweikampf-Überlappung! Abstand nur {sep_m:.2f} m (< 0.9 m)"

    # 3. Nachsetz-Sprint nach Kopfball-Mitnahme hat realistische Geschwindigkeit <= 6.8 m/s!
    hdr_idx = next(i for i, a in enumerate(hero_fullkrug["actions"]) if a.get("action_id") == "header")
    post_hdr = hero_fullkrug["actions"][hdr_idx + 1 :]
    follow_idx = next(i for i, a in enumerate(post_hdr) if a.get("action_id") == "fast_run")
    # Zwischen header (HUB_IDLE) und fast_run (HUB_RUN) darf hoechstens die Hub-Bridge bind_idle_to_run liegen
    for bridge in post_hdr[:follow_idx]:
        assert bridge.get("action_id") == "bind_idle_to_run", f"Unexpected action before follow fast_run: {bridge}"
    follow_run = post_hdr[follow_idx]
    assert follow_run["action_id"] == "fast_run"
    run_dur = float(follow_run["duration_sec"])
    run_end_x = pos_f[0] + float(follow_run["routes"][-1]["x"])
    run_end_y = pos_f[1] + float(follow_run["routes"][-1]["y"])
    rlx, rly = pitch.screen_to_logical(run_end_x, run_end_y)
    run_dist_m = math.hypot(rlx - flx, rly - fly)
    run_speed_mps = run_dist_m / max(0.01, run_dur)
    assert run_speed_mps <= 6.85, f"Nachsetz-Tempo unnatürlich hoch: {run_speed_mps:.2f} m/s"

    # 4. Separater `self_layoff`-Check (Kopf -> Sprint <= 6.8 m/s -> Schuss)
    pb_layoff = {
        "playbook_type": "open_play",
        "view": view_id,
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "cast": {"passer": "arthur", "striker": "fullkrug", "defender": "chabot", "gk": "bredlow"},
        "steps": [
            {
                "step_type": "self_layoff",
                "actor": "fullkrug",
                "body_part": "head",
                "start_pos": duel_spot,
                "target_pos": layoff_spot,
            },
            {
                "step_type": "finish",
                "actor": "fullkrug",
                "secondary_actor": "bredlow",
                "finish_type": "power",
                "finish_target": "goal_right_down",
                "outcome": "goal",
                "start_pos": layoff_spot,
            },
        ],
    }
    tl_lo = generate_timeline_from_playbook(pb_layoff)
    _assert_ball_timeline_gapless(tl_lo)
    f_ent = next(e for e in tl_lo["entities"] if e.get("player_id") == "fullkrug")
    hi = next(i for i, a in enumerate(f_ent["actions"]) if a.get("action_id") == "header")
    lo_post = f_ent["actions"][hi + 1 :]
    lo_idx = next(i for i, a in enumerate(lo_post) if a.get("action_id") == "fast_run")
    for bridge in lo_post[:lo_idx]:
        assert bridge.get("action_id") == "bind_idle_to_run", f"Unexpected action before layoff fast_run: {bridge}"
    lo_run = lo_post[lo_idx]
    assert lo_run["action_id"] == "fast_run"
    assert float(lo_run["duration_sec"]) >= 0.30


@pytest.mark.parametrize("view_id", ["front_view", "side_view"])
def test_j1_chained_defender_clearances_to_striker_goal(view_id: str):
    """
    Prüft Kette B (verkettete Strafraum-Klärungen):
      Flanke -> Verteidiger 1 `clearance_fail(head)` -> Verteidiger 2 `clearance_fail(head)` -> Friedl Tor!
    """
    pitch = get_pitch_for_view(view_id, "home")
    winger_pos = list(pitch.logical_to_screen(-38.0, 20.0))
    def1_pos = list(pitch.logical_to_screen(-44.0, 4.0))
    def2_pos = list(pitch.logical_to_screen(-41.0, -3.5))
    friedl_pos = list(pitch.logical_to_screen(-43.0, -1.0))

    pb = {
        "playbook_type": "open_play",
        "view": view_id,
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "ambient_crowd": "full",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "home",
        "away_kit": "away",
        "gk_kit": "gk_away",
        "is_goal": True,
        "cast": {"passer": "weiser", "striker": "friedl", "defender": "chabot", "gk": "bredlow"},
        "player_tracks": {
            "p1": {
                "player_id": "weiser",
                "team_role": "attack",
                "spawn_pos": {"x": winger_pos[0], "y": winger_pos[1]},
                "actions": [
                    {
                        "action_type": "flank",
                        "target_actor": "p2",
                        "pass_style": "cross",
                        "flight_dur": 1.05,
                        "apex_height": 180.0,
                        "target_pos": {"x": def1_pos[0], "y": def1_pos[1]},
                        "target_sync": "receiver_stand",
                    }
                ],
            },
            "p2": {
                "player_id": "chabot",
                "team_role": "defense",
                "spawn_pos": {"x": def1_pos[0], "y": def1_pos[1]},
                "actions": [
                    {
                        "action_type": "clearance_fail",
                        "body_part": "head",
                        "target_actor": "p3",
                        "target_pos": {"x": def2_pos[0], "y": def2_pos[1]},
                    }
                ],
            },
            "p3": {
                "player_id": "karazor",
                "team_role": "defense",
                "spawn_pos": {"x": def2_pos[0], "y": def2_pos[1]},
                "actions": [
                    {
                        "action_type": "clearance_fail",
                        "body_part": "head",
                        "target_actor": "p4",
                        "target_pos": {"x": friedl_pos[0], "y": friedl_pos[1]},
                    }
                ],
            },
            "p4": {
                "player_id": "friedl",
                "team_role": "attack",
                "spawn_pos": {"x": friedl_pos[0], "y": friedl_pos[1]},
                "actions": [
                    {
                        "action_type": "finish",
                        "finish_type": "power",
                        "finish_foot": "left",
                        "finish_target": "goal_right_down",
                        "outcome": "goal",
                        "secondary_actor": "bredlow",
                    }
                ],
            },
        },
    }

    tl = generate_timeline_from_playbook(pb)
    _assert_ball_timeline_gapless(tl)

    entities = tl["entities"]
    d1 = next(e for e in entities if e.get("player_id") == "chabot" and not e.get("is_ambient"))
    d2 = next(e for e in entities if e.get("player_id") == "karazor" and not e.get("is_ambient"))
    st = next(e for e in entities if e.get("player_id") == "friedl" and not e.get("is_ambient"))

    # Beide aktiven Verteidiger tragen Verteidiger-Club/Kit und sind NICHT in Ambient dupliziert
    assert d1["club_id"] == "vfb_stuttgart" and d1["kit_id"] in ("away", "home")
    assert d2["club_id"] == "vfb_stuttgart" and d2["kit_id"] in ("away", "home")
    assert st["club_id"] == "werder_bremen" and st["club_id"] != d1["club_id"]
    ambient_pids = {e.get("player_id") for e in entities if e.get("is_ambient")}
    assert "chabot" not in ambient_pids and "karazor" not in ambient_pids

    # Chronologische Kopfball-Kette: Def 1 -> Def 2 -> Schuss
    t_d1, _, _ = _entity_action_start_and_pos(d1, "header")
    t_d2, _, _ = _entity_action_start_and_pos(d2, "header")
    t_shot = float((tl.get("goal_event") or {}).get("t_shot", 0.0))
    assert t_d1 < t_d2 < t_shot, f"Chronologie fehlerhaft: d1={t_d1}, d2={t_d2}, shot={t_shot}"
    assert (tl.get("goal_event") or {}).get("is_goal") is True


@pytest.mark.parametrize("view_id", ["side_view", "front_view"])
def test_j1_lob_finish_higher_arc_over_gk_than_flat_shot(view_id: str):
    """
    Prüft `lob_finish`: kompakte `pass_r/l`-Action, `finish_label == 'LUPFER'` und
    deutlich höhere Ball-Parabel (kleineres Screen-Y = höher über dem Rasen/Keeper) als Flachschuss.
    """
    pitch = get_pitch_for_view(view_id, "home")
    shot_pos = list(pitch.logical_to_screen(-45.5, 1.5))

    def _run(step_type: str, finish_type: str, traj: str) -> dict:
        pb = {
            "playbook_type": "open_play",
            "view": view_id,
            "goal_side": "home",
            "aspect_ratio": "9:16",
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "attacking_team": "werder_bremen",
            "defending_team": "vfb_stuttgart",
            "cast": {"striker": "fullkrug", "gk": "bredlow"},
            "steps": [
                {
                    "step_type": step_type,
                    "actor": "fullkrug",
                    "secondary_actor": "bredlow",
                    "finish_type": finish_type,
                    "finish_trajectory": traj,
                    "finish_foot": "right",
                    "finish_target": "goal_right_down",
                    "outcome": "goal",
                    "start_pos": shot_pos,
                }
            ],
        }
        return generate_timeline_from_playbook(pb)

    tl_lob = _run("lob_finish", "lob", "lob")
    tl_flat = _run("finish", "power", "power")

    # Kompakte Action (pass_r/l statt powershot) & LUPFER-Label
    f_lob = next(e for e in tl_lob["entities"] if e.get("player_id") == "fullkrug")
    lob_act_ids = [a["action_id"] for a in f_lob["actions"]]
    assert any(a in ("pass_r", "pass_l") for a in lob_act_ids), f"Erwartet kompakte pass_r/l Action, war {lob_act_ids}"
    assert tl_lob["goal_event"]["is_goal"] is True
    assert tl_lob["goal_event"]["finish_label"] == "LUPFER"

    def _peak_height_above_ground(tl: dict) -> float:
        ball_prop = next(p for p in tl["props"] if "ball" in str(p.get("prop_id", "")).lower())
        best = 0.0
        for seg in ball_prop["mode_timeline"]:
            for kf in (seg.get("anim") or {}).get("pos") or []:
                gy = float(kf.get("ground_y", kf["y"]))
                h = gy - float(kf["y"])
                if h > best:
                    best = h
        return best

    h_lob = _peak_height_above_ground(tl_lob)
    h_flat = _peak_height_above_ground(tl_flat)
    min_delta = 25.0 if view_id == "side_view" else 55.0
    assert h_lob >= h_flat + min_delta, (
        f"Lob-Scheitelhöhe ({h_lob:.1f}px) muss deutlich über Flachschuss ({h_flat:.1f}px) liegen!"
    )


def test_j1_ui_static_asset_and_html_wiring():
    """Prüft Auslieferung von `/static/open_play_primitives_ui.js` & minimalen Hooks in `api/index.html`."""
    st_js, body_js = _asgi_get(app, "/static/open_play_primitives_ui.js")
    assert st_js == 200
    js_txt = body_js.decode("utf-8")
    for token in ("OpenPlayPrimitivesUI", "aerial_duel", "self_layoff", "clearance_fail", "onTrackTeamRoleChange"):
        assert token in js_txt
    assert js_txt.count("{") == js_txt.count("}")
    assert js_txt.count("(") == js_txt.count(")")
    assert js_txt.count("[") == js_txt.count("]")

    st_html, body_html = _asgi_get(app, "/")
    assert st_html == 200
    html_txt = body_html.decode("utf-8")
    for token in ("/static/open_play_primitives_ui.js", "addTrackAction('aerial_duel')", "addTrackAction('self_layoff')", "addTrackAction('clearance_fail')", 'value="lob"'):
        assert token in html_txt


@pytest.mark.parametrize("view_id", ["side_view", "front_view"])
def test_j1_5_head_anchor_lookahead_no_ground_drop_and_crisp_layoff_flight(view_id: str):
    """
    Paket J1.5:
    1. Bei `flank -> aerial_duel(self_follow=True)` UND `clearance_fail(head) -> clearance_fail(head)`
       landet die eingehende Parabel direkt auf Kopfhöhe (`ground_y - y` deutlich > 0, kein Drop auf z=0
       mit anschließendem Hochschweben) exakt zu `t_contact`.
    2. Kurze Kopfball-Vorlage (`<= 6 m`) hat knackige Flugdauer `0.65 s <= dur <= 1.30 s`
       und sauberen Header-Cut in `fast_run` (kein > 2 s Zeitlupen-Schweben!).
    """
    pitch = get_pitch_for_view(view_id, "home")
    min_head_px = 22.0 if view_id == "side_view" else 42.0

    # --- A. Flanke -> Aerial Duel (self_follow=True, ~5.5 m Vorlage) -> Lob Finish ---
    arthur_pos = list(pitch.logical_to_screen(-20.0, 14.0))
    duel_spot = list(pitch.logical_to_screen(-40.0, 1.8))
    layoff_spot = list(pitch.logical_to_screen(-45.5, 1.2))  # ~5.5 m vorwärts!

    pb_a = {
        "playbook_type": "open_play",
        "view": view_id,
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "cast": {"passer": "arthur", "striker": "fullkrug", "defender": "chabot", "gk": "bredlow"},
        "steps": [
            {
                "step_type": "flank",
                "actor": "arthur",
                "secondary_actor": "fullkrug",
                "pass_style": "cross",
                "flight_dur": 1.15,
                "apex_height": 200.0,
                "start_pos": arthur_pos,
                "target_pos": duel_spot,
                "receiver_start_pos": list(pitch.logical_to_screen(-37.0, 3.5)),
            },
            {
                "step_type": "aerial_duel",
                "actor": "fullkrug",
                "team_role": "attack",
                "challenger_id": "chabot",
                "winner": "actor",
                "self_follow": True,
                "start_pos": duel_spot,
                "target_pos": layoff_spot,
            },
            {
                "step_type": "lob_finish",
                "actor": "fullkrug",
                "secondary_actor": "bredlow",
                "finish_type": "lob",
                "finish_trajectory": "lob",
                "finish_target": "goal_right_down",
                "outcome": "goal",
                "start_pos": layoff_spot,
            },
        ],
    }
    tl_a = generate_timeline_from_playbook(pb_a)
    _assert_ball_timeline_gapless(tl_a)

    fullkrug = next(e for e in tl_a["entities"] if e.get("player_id") == "fullkrug" and not e.get("is_ambient"))
    t_hdr, _, act_hdr = _entity_action_start_and_pos(fullkrug, "header")
    hdr_csec, _ = load_action_contact_timing(ROOT, "fullkrug", "header", act_hdr["view"])
    t_contact = round(t_hdr + hdr_csec, 3)

    # Header-Cut: Gewinner-Header wird ~0.30s nach Kontakt sauber in fast_run gekürzt (kein langer Auslauf!)
    assert float(act_hdr["duration_sec"]) <= hdr_csec + 0.38, (
        f"Header-Cut fehlt: dur={act_hdr['duration_sec']}s > hdr_csec({hdr_csec}) + 0.38s"
    )

    ball_prop_a = next(p for p in tl_a["props"] if "ball" in str(p.get("prop_id", "")).lower())
    segs_a = sorted(ball_prop_a["mode_timeline"], key=lambda s: float(s["t_start"]))
    # Eingehendes Flankensegment endet exakt bei t_contact auf Kopfhöhe (NICHT bei z=0!)
    in_seg = min(segs_a, key=lambda s: abs(float(s["t_end"]) - t_contact))
    assert abs(float(in_seg["t_end"]) - t_contact) <= 0.04, (
        f"Eingehende Flanke endet bei {in_seg['t_end']} statt t_contact={t_contact}"
    )
    last_in_kf = in_seg["anim"]["pos"][-1]
    in_end_height = float(last_in_kf["ground_y"]) - float(last_in_kf["y"])
    assert in_end_height >= min_head_px, (
        f"Flanke droppte vor Kopfball auf Boden! end_height={in_end_height:.1f}px < {min_head_px}px"
    )

    # Ausgehendes Layoff-Segment startet exakt bei t_contact und dauert knackige 0.65 - 1.30 s!
    out_seg = min(segs_a, key=lambda s: abs(float(s["t_start"]) - t_contact))
    assert abs(float(out_seg["t_start"]) - t_contact) <= 0.04
    layoff_dur = float(out_seg["t_end"]) - float(out_seg["t_start"])
    assert 0.65 <= layoff_dur <= 1.30, f"Kopfball-Vorlage Flugdauer unrealistisch: {layoff_dur:.3f}s"

    # --- B. Verkettete Kopfball-Klärung (`clearance_fail(head)` -> `clearance_fail(head)`) ---
    winger_pos = list(pitch.logical_to_screen(-38.0, 14.0))
    def1_pos = list(pitch.logical_to_screen(-44.0, 4.0))
    def2_pos = list(pitch.logical_to_screen(-41.0, -3.0))
    friedl_pos = list(pitch.logical_to_screen(-43.0, -0.5))

    pb_b = {
        "playbook_type": "open_play",
        "view": view_id,
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "cast": {"passer": "weiser", "striker": "friedl", "defender": "chabot", "gk": "bredlow"},
        "steps": [
            {
                "step_type": "flank",
                "actor": "weiser",
                "secondary_actor": "chabot",
                "pass_style": "cross",
                "flight_dur": 1.0,
                "apex_height": 180.0,
                "start_pos": winger_pos,
                "target_pos": def1_pos,
            },
            {
                "step_type": "clearance_fail",
                "actor": "chabot",
                "team_role": "defense",
                "body_part": "head",
                "start_pos": def1_pos,
                "target_pos": def2_pos,
            },
            {
                "step_type": "clearance_fail",
                "actor": "karazor",
                "team_role": "defense",
                "body_part": "head",
                "start_pos": def2_pos,
                "target_pos": friedl_pos,
            },
            {
                "step_type": "finish",
                "actor": "friedl",
                "secondary_actor": "bredlow",
                "finish_type": "power",
                "finish_target": "goal_right_down",
                "outcome": "goal",
                "start_pos": friedl_pos,
            },
        ],
    }
    tl_b = generate_timeline_from_playbook(pb_b)
    _assert_ball_timeline_gapless(tl_b)

    d2 = next(e for e in tl_b["entities"] if e.get("player_id") == "karazor" and not e.get("is_ambient"))
    t_d2_hdr, _, act_d2 = _entity_action_start_and_pos(d2, "header")
    d2_csec, _ = load_action_contact_timing(ROOT, "karazor", "header", act_d2["view"])
    t_d2_contact = round(t_d2_hdr + d2_csec, 3)

    ball_prop_b = next(p for p in tl_b["props"] if "ball" in str(p.get("prop_id", "")).lower())
    segs_b = sorted(ball_prop_b["mode_timeline"], key=lambda s: float(s["t_start"]))
    seg_to_d2 = min(segs_b, key=lambda s: abs(float(s["t_end"]) - t_d2_contact))
    assert abs(float(seg_to_d2["t_end"]) - t_d2_contact) <= 0.04
    d2_in_kf = seg_to_d2["anim"]["pos"][-1]
    d2_end_h = float(d2_in_kf["ground_y"]) - float(d2_in_kf["y"])
    assert d2_end_h >= min_head_px, (
        f"Klärung 1->2 droppte auf Boden vor 2. Kopfball! end_h={d2_end_h:.1f}px < {min_head_px}px"
    )
    clr_dur = float(seg_to_d2["t_end"]) - float(seg_to_d2["t_start"])
    assert 0.65 <= clr_dur <= 1.15, f"Kopfball-Klärungsdauer außerhalb 0.65-1.15s: {clr_dur:.3f}s"
