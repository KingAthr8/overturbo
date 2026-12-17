"""End-to-end multi-actor isolation, tackle ownership, and team/kit tests.

Reproduces the exact Mainz 05 vs. SC Freiburg UI payload:
  - Posch tackles Eggestein (ball_spawn.actor_id = "eggestein")
  - Posch passes to Koenigsdoerffer
  - Koenigsdoerffer finishes & celebrates
  - defense_behavior_model = "high_press_recovery" + ambient_crowd = "full"
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "engine")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config.path_resolver import load_paths_config
from pipeline.core.background import resolve_background
from pipeline.core.pitch import Pitch
from pipeline.playbook_to_timeline import generate_timeline_from_playbook


def _point_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    u = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + u * dx), py - (y1 + u * dy))


def _build_mainz_freiburg_ui_payload(*, omit_secondary: bool = False) -> dict:
    tackle_step = {
        "step_type": "tackle",
        "actor": "posch",
        "tackle_style": "stand",
        "start_pos": {"x": 650.0, "y": 980.0},
        "target_pos": {"x": 850.0, "y": 940.0},
    }
    if not omit_secondary:
        tackle_step["secondary_actor"] = "eggestein"

    return {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "full",
        "defense_behavior_model": "high_press_recovery",
        "defense_line_offset_m": 0.0,
        "ball_spawn": {"actor_id": "eggestein"},
        "cast": {
            "striker": "koenigsdoerffer",
            "goalkeeper": "atubolu",
            "defender": "eggestein",
        },
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "spawn_pos": {"x": 650.0, "y": 980.0},
                "actions": [
                    {
                        "action_type": "tackle",
                        "tackle_style": "stand",
                        "secondary_actor": None if omit_secondary else "eggestein",
                        "target_pos": {"x": 850.0, "y": 940.0},
                    },
                    {
                        "action_type": "pass",
                        "target_actor": "p2",
                        "target_pos": {"x": 1150.0, "y": 820.0},
                    },
                ],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "spawn_pos": {"x": 1150.0, "y": 840.0},
                "actions": [
                    {
                        "action_type": "finish",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
        },
        "steps": [
            tackle_step,
            {
                "step_type": "pass",
                "actor": "posch",
                "secondary_actor": "koenigsdoerffer",
                "start_pos": {"x": 850.0, "y": 940.0},
                "target_pos": {"x": 1150.0, "y": 820.0},
            },
            {
                "step_type": "finish",
                "actor": "koenigsdoerffer",
                "start_pos": {"x": 1150.0, "y": 820.0},
                "target_pos": {"x": 1280.0, "y": 710.0},
                "outcome": "goal",
            },
        ],
    }


def _assert_all_isolation_invariants(tl: dict) -> None:
    entities = tl["entities"]

    # 1. Uniqueness: exactly 1 entity for posch, eggestein, koenigsdoerffer
    by_pid = {}
    for ent in entities:
        pid = str(ent.get("player_id") or "").lower()
        by_pid.setdefault(pid, []).append(ent)

    for required in ("posch", "eggestein", "koenigsdoerffer"):
        assert len(by_pid.get(required, [])) == 1, f"Expected exactly 1 entity for {required}, got {len(by_pid.get(required, []))}"

    posch = by_pid["posch"][0]
    eggestein = by_pid["eggestein"][0]
    koenig = by_pid["koenigsdoerffer"][0]

    # 2. Clean separation at t = 0.0 (no 3-man stack!)
    px, py = float(posch["spawn_offset"]["x"]), float(posch["spawn_offset"]["y"])
    ex, ey = float(eggestein["spawn_offset"]["x"]), float(eggestein["spawn_offset"]["y"])
    kx, ky = float(koenig["spawn_offset"]["x"]), float(koenig["spawn_offset"]["y"])

    assert math.hypot(kx - ex, ky - ey) > 150.0, f"Koenigsdoerffer too close to Eggestein at t=0: {(kx, ky)} vs {(ex, ey)}"
    assert math.hypot(kx - px, ky - py) > 150.0, f"Koenigsdoerffer too close to Posch at t=0: {(kx, ky)} vs {(px, py)}"
    assert math.hypot(px - ex, py - ey) > 80.0, f"Posch needs approach distance > 80px to Eggestein: {(px, py)} vs {(ex, ey)}"
    assert abs(kx - 1150.0) < 5.0 and abs(ky - 840.0) < 5.0, f"Koenigsdoerffer displaced from own track spawn: {(kx, ky)}"

    # 3. Exact role assignment (0 friendly fire!)
    eggestein_acts = [a["action_id"] for a in eggestein["actions"]]
    koenig_acts = [a["action_id"] for a in koenig["actions"]]
    posch_acts = [a["action_id"] for a in posch["actions"]]

    assert "get_tackled" in eggestein_acts, f"Eggestein must receive get_tackled, got {eggestein_acts}"
    assert "get_tackled" not in koenig_acts, f"Friendly fire! Koenigsdoerffer got get_tackled: {koenig_acts}"
    assert "get_tackled" not in posch_acts, f"Posch got get_tackled: {posch_acts}"
    for ent in entities:
        if str(ent.get("player_id") or "").lower() != "eggestein":
            assert "get_tackled" not in [a["action_id"] for a in ent.get("actions", [])]

    assert any(a in ("pass_l", "pass_r", "slide_tackle", "clean_tackle") for a in posch_acts)
    assert any(a.startswith(("powershot", "volley", "finesse", "chip", "header")) for a in koenig_acts), (
        f"Koenigsdoerffer must execute finish shot, got {koenig_acts}"
    )
    assert "raise_arms" in koenig_acts, f"Koenigsdoerffer must celebrate, got {koenig_acts}"
    assert tl["goal_event"]["scoring_player"] == "koenigsdoerffer"
    assert tl["goal_event"]["scorer_id"] == "player_koenigsdoerffer"

    # 4. Correct teams & kits (0 Mainz defenders!)
    assert posch["club_id"] == "mainz_05"
    assert koenig["club_id"] == "mainz_05"
    assert eggestein["club_id"] == "sc_freiburg"

    chain_ents = [e for e in entities if e.get("is_defense_chain")]
    assert len(chain_ents) == 4, f"Expected 4 defense_behavior defenders, got {len(chain_ents)}"
    for d in chain_ents:
        assert d["club_id"] == "sc_freiburg", f"Defense chain player {d['player_id']} has wrong club: {d['club_id']}"

    # 5. No penalty-box clumping within < 1.8m of Koenigsdoerffer's shot corridor
    paths_cfg = load_paths_config(ROOT / "config" / "paths_config.json")
    bg_ctx = resolve_background({"view_id": "front_view", "original_view_id": "front_view", "goal_side": "home"}, paths_cfg)
    bg_ctx["paths_cfg"] = paths_cfg
    pitch = Pitch(bg_ctx=bg_ctx)
    klx, kly = pitch.screen_to_logical(kx, ky)
    for d in chain_ents:
        dlx, dly = pitch.screen_to_logical(float(d["spawn_offset"]["x"]), float(d["spawn_offset"]["y"]))
        dist_m = _point_seg_dist(dlx, dly, klx, kly, -52.5, 0.0)
        assert dist_m >= 1.8, f"Auto defender {d['player_id']} spawned in shooter corridor ({dist_m:.2f}m < 1.8m)"


def test_mainz_vs_freiburg_strict_multi_actor_isolation():
    tl = generate_timeline_from_playbook(_build_mainz_freiburg_ui_payload(omit_secondary=False))
    _assert_all_isolation_invariants(tl)


def test_mainz_vs_freiburg_missing_secondary_actor_never_causes_friendly_fire():
    tl = generate_timeline_from_playbook(_build_mainz_freiburg_ui_payload(omit_secondary=True))
    _assert_all_isolation_invariants(tl)


def test_real_render_dump_payload_posch_p2_bug_contact_geometry_and_front_defense():
    """Exact regression test for api_job_1797460220800084300:
    p1=posch with buggy actions[0].secondary_actor='p2', p2=koenigsdoerffer (698, 859)->(805, 784),
    p3=eggestein (555, 1073), ball_spawn={'actor_id': 'eggestein'}, defense_behavior_model='compact_back4'.
    """
    payload = {
        "playbook_type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "home_kit": "home",
        "away_kit": "away",
        "home_gk_kit": "gk_home",
        "away_gk_kit": "gk_home",
        "gk_kit": "gk_home",
        "ambient_crowd": "full",
        "defense_behavior_model": "compact_back4",
        "defense_line_offset_m": 0.0,
        "ball_spawn": {"actor_id": "eggestein"},
        "cast": {
            "striker": "koenigsdoerffer",
            "gk": "atubolu",
            "defender": "eggestein",
        },
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 522.0, "y": 1116.0},
                "actions": [
                    {
                        "action_type": "tackle",
                        "tackle_style": "stand",
                        "secondary_actor": "p2",  # Exact UI bug from real render dump!
                        "target_pos": {"x": 555.0, "y": 1073.0},
                    },
                    {
                        "action_type": "pass",
                        "target_actor": "p2",
                        "target_pos": {"x": 805.0, "y": 784.0},
                    },
                ],
            },
            "p2": {
                "player_id": "koenigsdoerffer",
                "team_role": "attack",
                "spawn_pos": {"x": 698.0, "y": 859.0},
                "actions": [
                    {
                        "action_type": "run",
                        "target_pos": {"x": 805.0, "y": 784.0},
                    },
                    {
                        "action_type": "finish",
                        "target_pos": {"x": 1280.0, "y": 710.0},
                        "outcome": "goal",
                    },
                ],
            },
            "p3": {
                "player_id": "eggestein",
                "team_role": "defense",
                "spawn_pos": {"x": 555.0, "y": 1073.0},
                "actions": [],
            },
        },
        "steps": [
            {
                "step_type": "tackle",
                "actor": "posch",
                "secondary_actor": "eggestein",
                "tackle_style": "stand",
                "start_pos": {"x": 522.0, "y": 1116.0},
                "target_pos": {"x": 555.0, "y": 1073.0},
            },
            {
                "step_type": "pass",
                "actor": "posch",
                "secondary_actor": "koenigsdoerffer",
                "start_pos": {"x": 555.0, "y": 1073.0},
                "target_pos": {"x": 805.0, "y": 784.0},
            },
            {
                "step_type": "finish",
                "actor": "koenigsdoerffer",
                "start_pos": {"x": 805.0, "y": 784.0},
                "target_pos": {"x": 1280.0, "y": 710.0},
                "outcome": "goal",
            },
        ],
    }

    tl = generate_timeline_from_playbook(payload)
    ents = tl["entities"]
    posch = next(e for e in ents if e.get("player_id") == "posch")
    koenig = next(e for e in ents if e.get("player_id") == "koenigsdoerffer")
    eggestein = next(e for e in ents if e.get("player_id") == "eggestein")

    # 1. Ball starts at t=0 within < 60 px of eggestein (555, 1073), NOT koenigsdoerffer (698, 859)
    ball = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    first_seg = ball["mode_timeline"][0]
    b0 = first_seg["anim"]["pos"][0]
    assert math.hypot(float(b0["x"]) - 555.0, float(b0["y"]) - 1073.0) < 60.0, f"Ball spawned away from eggestein: {b0}"

    # 2. Eggestein gets get_tackled; Koenigsdoerffer does NOT and starts at (698, 859)
    assert "get_tackled" in [a["action_id"] for a in eggestein["actions"]]
    assert "get_tackled" not in [a["action_id"] for a in koenig["actions"]]
    assert math.hypot(float(koenig["spawn_offset"]["x"]) - 698.0, float(koenig["spawn_offset"]["y"]) - 859.0) < 5.0

    # 3. Posch executes tackle (pass_l/pass_r) within < 90 px of eggestein (555, 1073) & no <0.2s >120px warp
    cx, cy = float(posch["spawn_offset"]["x"]), float(posch["spawn_offset"]["y"])
    tackle_exec_pos = None
    for act in posch["actions"]:
        routes = act.get("routes") or []
        dx = float(routes[-1]["x"]) if routes else 0.0
        dy = float(routes[-1]["y"]) if routes else 0.0
        dur = float(act.get("duration_sec") or 0.0)
        if dur < 0.20:
            assert math.hypot(dx, dy) <= 120.0, f"Warp detected in posch action {act['action_id']}: {math.hypot(dx, dy):.1f}px in {dur}s"
        if act["action_id"] in ("pass_l", "pass_r") and tackle_exec_pos is None:
            tackle_exec_pos = (cx, cy)
        cx += dx
        cy += dy
    assert tackle_exec_pos is not None
    assert math.hypot(tackle_exec_pos[0] - 555.0, tackle_exec_pos[1] - 1073.0) < 90.0, (
        f"Posch air-tackled away from eggestein (555,1073): executed at {tackle_exec_pos}"
    )

    # 4. ALL defense_chain_* entities stay 100% on visible grass (100<=x<=2460, 700<=y<=1350) at t=0 and end
    chain_ents = [e for e in ents if e.get("is_defense_chain")]
    assert len(chain_ents) == 4
    for d in chain_ents:
        sx0, sy0 = float(d["spawn_offset"]["x"]), float(d["spawn_offset"]["y"])
        assert 100.0 <= sx0 <= 2460.0 and 700.0 <= sy0 <= 1350.0, f"{d['player_id']} spawn off-grass: {(sx0, sy0)}"
        ex, ey = sx0, sy0
        for act in d.get("actions", []):
            r = act.get("routes") or []
            if r:
                ex += float(r[-1].get("x", 0.0))
                ey += float(r[-1].get("y", 0.0))
        assert 100.0 <= ex <= 2460.0 and 700.0 <= ey <= 1350.0, f"{d['player_id']} end off-grass: {(ex, ey)}"


def test_audio_sfx_commentary_note_and_t_goal_alignment(monkeypatch, tmp_path):
    from pipeline.core import audio_sfx

    calls = []

    def fake_synth(text, voice_id="commentator_de_male", language="de", project_root=None):
        calls.append((text, voice_id))
        out = tmp_path / f"fake_{len(calls)}.wav"
        out.write_bytes(b"RIFF")
        return out, 2.88

    monkeypatch.setattr(audio_sfx, "synthesize_commentary_voiceover", fake_synth)

    tl = {
        "duration_sec": 8.0,
        "playbook": {"playbook_type": "open_play", "commentary_energy": "hype"},
        "render": {
            "match_context": {"commentary_note": "Ballverlust von Eggestein", "commentary_energy": "hype"},
            "goal_event": {"is_goal": True, "t_shot": 3.80, "t_goal": 4.324, "scoring_player": "koenigsdoerffer"},
        },
        "goal_event": {"is_goal": True, "t_shot": 3.80, "t_goal": 4.324, "scoring_player": "koenigsdoerffer"},
    }
    cue = audio_sfx.generate_commentary_script(tl, config={"commentary": {"enabled": True, "volume": 0.85}}, project_root=tmp_path)
    assert "Ballverlust von Eggestein" in cue["text"]
    assert calls[0][1].endswith("_hype")
    # t_goal=4.324, dur=2.88 -> t_start ~ 4.324 - 0.8*2.88 = 2.02s (NOT 0.20s!)
    assert 1.5 <= float(cue["t_start"]) <= 3.80, f"Commentary t_start not aligned to t_goal: {cue['t_start']}"


def test_front_view_tracks_converted_to_side_view_keep_kits_duration_and_camera_focus():
    """Same Mainz vs. Freiburg player_tracks playbook authored in front_view rendered in side_view
    must keep consistent kits/GK, realistic duration (< 14s), and start camera near ball/tackle."""
    pb = _build_mainz_freiburg_ui_payload(omit_secondary=False)
    pb["coordinate_view"] = "front_view"
    pb["source_view"] = "front_view"
    pb["view"] = "side_view"
    pb["view_id"] = "side_view"
    pb["goal_side"] = "home"
    pb["cast"]["gk"] = "atubolu"
    pb["defense_behavior_model"] = "compact_back4"

    tl_side = generate_timeline_from_playbook(pb)
    dur = float(tl_side.get("duration_sec") or tl_side.get("render", {}).get("duration_sec") or 0.0)
    assert 5.0 <= dur < 14.0, f"Unexpected side_view duration (idle bloat?): {dur}s"

    # Consistent kits & GK
    ents = tl_side["entities"]
    posch = next(e for e in ents if e.get("player_id") == "posch")
    koenig = next(e for e in ents if e.get("player_id") == "koenigsdoerffer")
    eggestein = next(e for e in ents if e.get("player_id") == "eggestein")
    gk = next(e for e in ents if e.get("entity_id") == "player_gk")
    assert posch["club_id"] == "mainz_05" and posch["kit_id"] == "home"
    assert koenig["club_id"] == "mainz_05" and koenig["kit_id"] == "home"
    assert eggestein["club_id"] == "sc_freiburg" and eggestein["kit_id"] == "away"
    assert gk["player_id"] == "atubolu"

    # Camera starts near ball at t=0 (|cam_x(0) - ball_x(0)| <= 350px)
    cam = tl_side.get("camera_track") or []
    assert cam
    ball = next(p for p in tl_side["props"] if p.get("prop_entity_id") == "ball")
    b0_x = float(ball["mode_timeline"][0]["anim"]["pos"][0]["x"])
    cam0_x = float(cam[0]["x"])
    assert abs(cam0_x - b0_x) <= 350.0, f"side_view camera starts far from ball: cam0_x={cam0_x:.1f}, ball0_x={b0_x:.1f}"
