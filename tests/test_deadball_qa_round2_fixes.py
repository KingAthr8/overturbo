import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from pipeline.playbook_to_timeline import generate_timeline_from_playbook
from pipeline.timeline_to_composite import generate_composite_job
import worker_composite_layers as wcl


def _load_paths_cfg() -> dict:
    raw = json.loads((ROOT / "config" / "paths_config.json").read_text(encoding="utf-8"))
    cfg = {k: str(ROOT / v) for k, v in raw["directories"].items()}
    cfg["project_root"] = str(ROOT)
    cfg["ffmpeg"] = raw["external"]["ffmpeg"]
    cfg["ui_font"] = raw["external"]["ui_font"]
    cfg["face_mode"] = "stylized"
    return cfg


def _build_scenario(name: str):
    p = ROOT / "config" / "scenarios" / f"{name}.json"
    ev = MatchEventPayload(**json.loads(p.read_text(encoding="utf-8")))
    pb = convert_match_event_to_playbook(ev)
    pb["face_mode"] = "stylized"
    tl = generate_timeline_from_playbook(pb)
    comp = generate_composite_job(tl, _load_paths_cfg())
    return pb, tl, comp


def _entity_y_at(ent: dict, t_query: float) -> float:
    y = float(ent.get("spawn_offset", {}).get("y", 0.0))
    cur_t = 0.0
    for act in ent.get("actions", []):
        dur = float(act.get("duration_sec", 0.0) or 0.0)
        ts = float(act["t_start"]) if act.get("t_start") is not None else cur_t
        te = ts + dur
        routes = act.get("routes") or []
        if t_query <= ts:
            return y
        if t_query < te and dur > 1e-6 and routes:
            frac = max(0.0, min(1.0, (t_query - ts) / dur))
            dy_end = float(routes[-1].get("y", 0.0))
            return y + dy_end * frac
        if routes:
            y += float(routes[-1].get("y", 0.0))
        cur_t = te
    return y


def test_bug1_freekick_cross_striker_onside_at_t_kick():
    _, tl, _ = _build_scenario("deadball_05_freekick_cross_header")
    ents = {e["entity_id"]: e for e in tl["entities"]}
    striker = ents["player_striker"]
    shooter = ents["player_shooter"]

    # t_kick = idle + contact_frame/30
    t_kick = 0.0
    for a in shooter["actions"]:
        if a["action_id"] == "idle":
            t_kick += float(a["duration_sec"])
        elif a["action_id"].startswith("free_kick"):
            ev = next((e for e in a.get("events", []) if e.get("event_id") == "kick_contact"), None)
            t_kick += (float(ev["frame"]) / 30.0) if ev else 0.733
            break

    # Defensive line = closest defender(s) to goal (minimum Y in front_view)
    _DEF_PREFIXES = ("ambient_defender", "defense_fk_defender", "defense_chain", "defender_matchup")
    defenders = [e for e in tl["entities"] if any(p in e.get("entity_id", "") for p in _DEF_PREFIXES)]
    assert defenders, "Expected defensive line defenders in freekick cross"
    y_def_line = min(float(d["spawn_offset"]["y"]) for d in defenders)

    y_striker_spawn = float(striker["spawn_offset"]["y"])
    y_striker_at_kick = _entity_y_at(striker, t_kick)

    assert y_striker_spawn >= y_def_line, f"Striker spawned offside: {y_striker_spawn} < {y_def_line}"
    assert y_striker_at_kick >= y_def_line - 1.0, (
        f"Striker ran offside before t_kick={t_kick:.3f}s: y={y_striker_at_kick:.1f} < def_line={y_def_line:.1f}"
    )

    # Striker must still sprint into header
    act_ids = [a["action_id"] for a in striker["actions"]]
    assert "fast_run" in act_ids and "header" in act_ids


def test_bug2_freekick_rebound_gk_sidestep_and_below_crossbar():
    _, tl, _ = _build_scenario("deadball_04_freekick_rebound_teammate")
    ents = {e["entity_id"]: e for e in tl["entities"]}
    gk = ents["player_gk"]
    gk_acts = gk["actions"]
    gk_act_ids = [a["action_id"] for a in gk_acts]

    # Shooter kick time t_kick (for C-11 pre-kick guard check)
    shooter = ents["player_shooter"]
    t_kick = 0.0
    for a in shooter["actions"]:
        if a["action_id"].startswith("free_kick"):
            ev = next((e for e in a.get("events", []) if e.get("event_id") == "kick_contact"), None)
            t_kick += (float(ev["frame"]) / 30.0) if ev else 0.733
            break
        t_kick += float(a["duration_sec"])

    # Valid reaction matching -X ball; C-11 guard discards pre-kick sidestep when flight_dur is tight
    assert "gk_jump_short_r" in gk_act_ids, f"Expected gk_jump_short_r (matching -X ball), got {gk_act_ids}"
    jump_idx = gk_act_ids.index("gk_jump_short_r")
    if "gk_sidestep_r" in gk_act_ids:
        assert gk_act_ids.index("gk_sidestep_r") < jump_idx

    # C-11 guard: GK dive/sidestep must not trigger before t_kick + 0.020s
    first_react_idx = gk_act_ids.index("gk_sidestep_r") if "gk_sidestep_r" in gk_act_ids else jump_idx
    t_gk_react_start = sum(float(a["duration_sec"]) for a in gk_acts[:first_react_idx])
    assert (t_gk_react_start - t_kick) >= 0.020 - 1e-4, (
        f"GK reacted before C-11 guard threshold: react={t_gk_react_start:.3f}s, t_kick={t_kick:.3f}s"
    )

    # Keeper Freeze Rule: final GK action must have zero X/Y drift
    last_routes = gk_acts[-1].get("routes") or []
    if len(last_routes) >= 2:
        assert abs(float(last_routes[-1]["x"]) - float(last_routes[0]["x"])) < 1e-4
        assert abs(float(last_routes[-1]["y"]) - float(last_routes[0]["y"])) < 1e-4

    # First-shot ball impact must be strictly below crossbar (front_view crossbar y = 547.5)
    ball_prop = next(
        p for p in tl.get("props", [])
        if p.get("prop_entity_id") == "ball" or str(p.get("prop_id", "")).startswith("ball")
    )
    # Find ball y at GK contact (~2.59s)
    pos_keys = []
    for m in ball_prop.get("mode_timeline", []):
        pos_keys.extend(m.get("anim", {}).get("pos", []))
    impact_keys = [k for k in pos_keys if 2.4 <= float(k.get("t", 0.0)) <= 2.7]
    assert impact_keys, "Expected ball position keys around GK block contact"
    min_impact_y = min(float(k["y"]) for k in impact_keys)
    assert min_impact_y > 575.0, f"Ball block impact too high (at/above crossbar 547.5): y={min_impact_y}"


def test_bug3_penalty_rebound_self_entities_cam_and_overlay(tmp_path):
    _, tl, comp = _build_scenario("deadball_01_penalty_rebound_self")
    ents = {e["entity_id"]: e for e in tl["entities"]}
    shooter = ents["player_shooter"]

    # 3a: Initial idle at t=0.0 with loop_allowed=True
    assert shooter["actions"][0]["action_id"] == "idle"
    assert shooter["actions"][0].get("loop_allowed") is True

    # 3c: Dynamic CAM_* on diagonal run (dx > 0 -> not hardcoded CAM_back) + post-shot celebration
    run_act = next(a for a in shooter["actions"] if a["action_id"] == "fast_run")
    assert run_act["view"] != "CAM_back", f"Expected dynamic CAM_* for diagonal run, got {run_act['view']}"
    assert shooter["actions"][-1]["action_id"] == "raise_arms"

    # No duplicate timestamps in camera_track
    cam_ts = [k["t"] for k in tl.get("camera_track", [])]
    assert len(cam_ts) == len(set(cam_ts)), f"Duplicate camera_track timestamps: {cam_ts}"

    # 3d: Scorebug base + celebration_closeup present
    ui_subtypes = [u.get("sub_type") for u in comp.get("ui_elements", [])]
    assert "creator_scorebug_base" in ui_subtypes
    cu = comp.get("celebration_closeup", {})
    assert cu.get("enabled") is True
    assert cu.get("scorer_id") == "olise"

    # Camera-safe +-280px frustum culling across all camera_track keyframes keeps 58 unique inputs
    # (well below old 61+ overload while preventing edge-ambient clipping during pans)
    comp_copy = dict(comp)
    comp_copy["out_mp4"] = str(tmp_path / "_test_d01_dummy.mp4")
    args, fc, _ = wcl.build(comp_copy, "ffmpeg", _load_paths_cfg(), preview_png=False)
    assert args.count("-i") <= 60, f"Too many FFmpeg inputs after culling: {args.count('-i')}"
    assert "loop=loop=-1:size=512" not in fc, "Old oversized size=512 RAM loop should be reduced"


def test_bug3_penalty_rebound_teammate_visible_from_t0_and_overlay():
    _, tl, comp = _build_scenario("deadball_02_penalty_rebound_teammate")
    ents = {e["entity_id"]: e for e in tl["entities"]}
    attacker = ents["player_attacker"]

    # 3b: Attacker spawns behind 16m line and has looped idle from t=0.0
    assert float(attacker["spawn_offset"]["y"]) >= 871.0
    assert attacker["actions"][0]["action_id"] == "idle"
    assert float(attacker["actions"][0].get("t_start", 0.0)) == 0.0
    assert attacker["actions"][0].get("loop_allowed") is True
    assert attacker["actions"][-1]["action_id"] == "raise_arms"

    # 3d: Scorebug base + celebration_closeup for musiala
    ui_subtypes = [u.get("sub_type") for u in comp.get("ui_elements", [])]
    assert "creator_scorebug_base" in ui_subtypes
    cu = comp.get("celebration_closeup", {})
    assert cu.get("enabled") is True
    assert cu.get("scorer_id") == "musiala"


def test_bug4_freekick_wall_jump_peaks_at_ball_crossing():
    pb, tl, _ = _build_scenario("deadball_03_freekick_direct_left_wall")
    assert pb.get("wall_jump") is True
    walls = [e for e in tl["entities"] if e.get("entity_id", "").startswith("player_wall_")]
    assert len(walls) == 4
    t_goal = float(tl["goal_event"]["t_goal"])
    for w in walls:
        acts = w["actions"]
        assert len(acts) == 3
        pre_dur = float(acts[0]["duration_sec"])
        # Peak jump (frame 16 = +0.533s) must happen clearly BEFORE t_goal (around t_wall ~2.08s)
        t_peak = pre_dur + (16.0 / 30.0)
        assert t_peak < t_goal - 0.25, f"Wall jump peaks too late: t_peak={t_peak:.3f}s vs t_goal={t_goal:.3f}s"
