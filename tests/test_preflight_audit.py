"""Unit tests for engine.pipeline.core.preflight_audit (synthetic fixtures, zero scratch dependency)."""
from __future__ import annotations

import json
from pathlib import Path

from engine.pipeline.core.preflight_audit import (
    audit_scene_artifacts,
    compute_catalog_sha,
    main as cli_main,
)


def _player_layer(
    ent: str,
    act: str,
    view: str,
    t0: float,
    t1: float,
    x0: float = 1280.0,
    y0: float = 980.0,
    x1: float = 1280.0,
    y1: float = 980.0,
    z: float = 2490.0,
    png: str = "",
) -> dict:
    return {
        "name": f"{ent}_{act}",
        "entity_id": ent,
        "club_id": "bayern_muenchen",
        "kit_id": "home",
        "player_id": "musiala",
        "action_id": act,
        "view": view,
        "t_start": t0,
        "t_end": t1,
        "png": png,
        "placement": {"kind": "player_bg", "z_index": z},
        "anim": {
            "pos": [
                {"t": t0, "x": x0, "y": y0, "ground_y": y0},
                {"t": t1, "x": x1, "y": y1, "ground_y": y1},
            ],
            "rot": [],
        },
    }


def _ball_layer(
    name: str,
    t0: float,
    t1: float,
    pts: list[tuple[float, float, float]],
    rots: list[tuple[float, float]] | None = None,
    z: float = 2492.0,
    ground_offset: float = 0.0,
) -> dict:
    return {
        "name": name,
        "entity_id": "ball",
        "t_start": t0,
        "t_end": t1,
        "placement": {"kind": "prop_bg", "z_index": z},
        "anim": {
            "pos": [
                {"t": t, "x": x, "y": y, "ground_y": y + ground_offset}
                for (t, x, y) in pts
            ],
            "rot": [{"t": t, "r": r} for (t, r) in (rots or [])],
        },
    }


def test_view_snap_error_warn_and_clean_fakeshoot_exit():
    # 90-deg snap (CAM_side_right -> CAM_back) -> ERROR
    job_err = {
        "layers": [
            _player_layer("player_musiala", "jog", "CAM_side_right", 0.0, 1.0, 1280, 980, 1380, 980),
            _player_layer("player_musiala", "powershot_r", "CAM_back", 1.0, 2.0, 1380, 980, 1380, 980),
        ]
    }
    rep_err = audit_scene_artifacts(job_err, check_assets=False)
    assert any(f.code == "VIEW_SNAP" and f.severity == "ERROR" for f in rep_err.findings)

    # 45-deg snap exiting fakeshoot_l (exit=CAM_side_right -> CAM_back_right) -> WARN
    job_warn = {
        "layers": [
            _player_layer("player_musiala", "fakeshoot_l", "CAM_back", 0.0, 1.333, 1280, 980, 1291, 980),
            _player_layer("player_musiala", "powershot_r", "CAM_back_right", 1.333, 2.666, 1291, 980, 1291, 980),
        ]
    }
    rep_warn = audit_scene_artifacts(job_warn, check_assets=False)
    assert any(f.code == "VIEW_SNAP" and f.severity == "WARN" for f in rep_warn.findings)
    assert rep_warn.error_count == 0

    # Clean exit: fakeshoot_l@CAM_back (exit=CAM_side_right) -> jog@CAM_side_right -> OK
    job_ok = {
        "layers": [
            _player_layer("player_musiala", "fakeshoot_l", "CAM_back", 0.0, 1.333, 1280, 980, 1291, 980),
            _player_layer("player_musiala", "jog", "CAM_side_right", 1.333, 2.0, 1291, 980, 1380, 980),
        ]
    }
    rep_ok = audit_scene_artifacts(job_ok, check_assets=False)
    assert not any(f.code == "VIEW_SNAP" for f in rep_ok.findings)


def test_ball_pos_gap_and_vel_angle_kink():
    job = {
        "layers": [
            _ball_layer("ball_0", 0.0, 1.0, [(0.0, 100.0, 500.0), (0.9, 102.0, 500.0), (1.0, 102.2, 500.0)]),
            _ball_layer("ball_1", 1.0, 1.5, [(1.0, 110.0, 500.0), (1.25, 135.0, 475.0), (1.5, 160.0, 450.0)]),
        ]
    }
    rep = audit_scene_artifacts(job, check_assets=False)
    codes = {f.code: f.severity for f in rep.findings}
    assert codes.get("BALL_POS_GAP") == "ERROR"
    assert codes.get("BALL_VEL_ANGLE_KINK") == "WARN"


def test_ball_rot_discontinuity_modulo_360():
    # 540 -> 0 is 180 deg mod 360 => WARN
    job_bad = {
        "layers": [
            _ball_layer("ball_0", 0.0, 1.0, [(0.0, 100.0, 500.0), (1.0, 150.0, 500.0)], rots=[(0.0, 0.0), (1.0, 540.0)]),
            _ball_layer("ball_1", 1.0, 2.0, [(1.0, 150.0, 500.0), (2.0, 200.0, 500.0)], rots=[(1.0, 0.0), (2.0, 180.0)]),
        ]
    }
    rep_bad = audit_scene_artifacts(job_bad, check_assets=False)
    assert any(f.code == "BALL_ROT_DISCONTINUITY" and f.severity == "WARN" for f in rep_bad.findings)

    # Counter-check: 360 -> 0 is 0 deg mod 360 => MUST NOT trigger!
    job_mod_ok = {
        "layers": [
            _ball_layer("ball_0", 0.0, 1.0, [(0.0, 100.0, 500.0), (1.0, 150.0, 500.0)], rots=[(0.0, 0.0), (1.0, 360.0)]),
            _ball_layer("ball_1", 1.0, 2.0, [(1.0, 150.0, 500.0), (2.0, 200.0, 500.0)], rots=[(1.0, 0.0), (2.0, 180.0)]),
        ]
    }
    rep_ok = audit_scene_artifacts(job_mod_ok, check_assets=False)
    assert not any(f.code == "BALL_ROT_DISCONTINUITY" for f in rep_ok.findings)


def test_player_static_ball_drift_and_ball_pullback():
    job = {
        "layers": [
            _player_layer("player_musiala", "fakeshoot_l", "CAM_back", 0.0, 1.0, 1280, 980, 1280, 980),
            _ball_layer(
                "ball_0",
                0.0,
                1.0,
                [(0.0, 1280.0, 980.0), (0.6, 1320.0, 980.0), (0.8, 1305.0, 980.0), (1.0, 1330.0, 980.0)],
            ),
        ]
    }
    rep = audit_scene_artifacts(job, check_assets=False)
    codes = {f.code for f in rep.findings}
    assert "PLAYER_STATIC_BALL_DRIFT" in codes
    assert "BALL_PULLBACK" in codes


def test_ball_gk_z_conflict_and_clean_behind_gk():
    gk = _player_layer("player_gk", "roll_to_sit_left", "CAM_front", 3.0, 5.0, 1440, 710, 1440, 710, z=2000.0)
    ball_front = _ball_layer("ball_3000", 3.0, 5.0, [(3.0, 1445.0, 700.0), (5.0, 1445.0, 700.0)], z=2400.0)
    rep_bad = audit_scene_artifacts({"goal_event": {"t_goal": 3.0}, "layers": [gk, ball_front]}, check_assets=False)
    assert any(f.code == "BALL_GK_Z_CONFLICT" and f.severity == "WARN" for f in rep_bad.findings)

    ball_behind = _ball_layer("ball_3000", 3.0, 5.0, [(3.0, 1445.0, 700.0), (5.0, 1445.0, 700.0)], z=1900.0)
    rep_ok = audit_scene_artifacts({"goal_event": {"t_goal": 3.0}, "layers": [gk, ball_behind]}, check_assets=False)
    assert not any(f.code == "BALL_GK_Z_CONFLICT" for f in rep_ok.findings)


def test_timing_gap_overlap_missing_asset_and_cli(tmp_path: Path):
    existing_dir = tmp_path / "assets" / "bayern_muenchen" / "home" / "musiala" / "jog" / "CAM_side_right"
    existing_dir.mkdir(parents=True)
    (existing_dir / "0001.webp").write_bytes(b"RIFF")

    job = {
        "celebration_closeup": {"action_id": "celebrate_signature_siuu"},
        "layers": [
            _player_layer(
                "player_musiala",
                "jog",
                "CAM_side_right",
                0.0,
                1.0,
                png="assets/bayern_muenchen/home/musiala/jog/CAM_side_right/%04d.webp",
            ),
            _player_layer(
                "player_musiala",
                "powershot_r",
                "CAM_side_right",
                1.2,
                2.0,
                png="assets/bayern_muenchen/home/musiala/powershot_r/CAM_side_right/%04d.webp",
            ),
        ],
    }
    rep = audit_scene_artifacts(job, project_root=tmp_path, check_assets=True)
    codes = {f.code for f in rep.findings}
    assert "MISSING_ASSET" in codes
    assert "TIMING_GAP_OR_OVERLAP" in codes
    assert rep.celebration_action == "celebrate_signature_siuu"
    brief = rep.format_brief()
    assert "celebrate_signature_siuu" in brief
    assert "MISSING_ASSET" in brief

    job_file = tmp_path / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    assert cli_main([str(job_file), "--project-root", str(tmp_path)]) == 1
    assert cli_main([str(job_file), "--project-root", str(tmp_path), "--no-assets"]) == 0
    assert cli_main([str(job_file), "--project-root", str(tmp_path), "--no-assets", "--strict"]) == 1


def test_catalog_sha_check_matches_repo_and_detects_mismatch():
    repo_root = Path(__file__).resolve().parent.parent
    sha = compute_catalog_sha(repo_root)
    assert sha and len(sha) == 12
    rep_ok = audit_scene_artifacts({"layers": []}, project_root=repo_root, check_assets=False, expect_catalog_sha=sha)
    assert rep_ok.ok
    rep_bad = audit_scene_artifacts({"layers": []}, project_root=repo_root, check_assets=False, expect_catalog_sha="000000000000")
    assert any(f.code == "CATALOG_SHA_MISMATCH" and f.severity == "ERROR" for f in rep_bad.findings)


def test_provenance_team_player_remap_and_defaults_surface_in_audit():
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook

    repo_root = Path(__file__).resolve().parent.parent
    ev = MatchEventPayload(
        event_type="open_play",
        home_team="nonexistent_fc_xyz",
        away_team="bayern_muenchen",
        attacking_team="nonexistent_fc_xyz",
        shooter_id="phantom_striker_999",
        goalkeeper_id="neuer",
        commentary_enabled=False,
        provenance={"defaults_used": ["default_zone", "default_corner"], "commentary_timeout": True},
    )
    pb = convert_match_event_to_playbook(ev, project_root=repo_root)
    prov = (pb.get("meta") or {}).get("provenance") or {}
    assert prov.get("team_remapped"), f"Expected team_remapped in provenance, got {prov}"
    assert prov.get("player_remapped"), f"Expected player_remapped in provenance, got {prov}"

    rep = audit_scene_artifacts({"layers": [], "meta": pb.get("meta")}, playbook=pb, project_root=repo_root, check_assets=False)
    codes = {f.code for f in rep.findings}
    assert "TEAM_REMAPPED" in codes
    assert "PLAYER_REMAPPED" in codes
    assert "EVENT_DEFAULT_USED" in codes


def test_worker_composite_surfaces_missing_assets_degradation(tmp_path: Path):
    from engine.worker_composite_layers import build

    # Create idle fallback for one layer, nothing for the second layer
    idle_dir = tmp_path / "assets" / "bayern_muenchen" / "home" / "musiala" / "idle" / "CAM_front"
    idle_dir.mkdir(parents=True)
    # Write minimal valid 1x1 PNG so PIL/cv2 metadata inspection succeeds
    from PIL import Image
    Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(idle_dir / "0001.png")

    job = {
        "fps": 30,
        "duration_sec": 1.0,
        "canvas": {"w": 1280, "h": 720},
        "out_mp4": str(tmp_path / "out.mp4"),
        "layers": [
            {
                "name": "player_musiala_missing_act_00",
                "entity_id": "player_musiala",
                "action_id": "missing_act",
                "view": "CAM_front",
                "png": str(tmp_path / "assets" / "bayern_muenchen" / "home" / "musiala" / "missing_act" / "CAM_front" / "%04d.png"),
                "start_number": 1,
                "t_start": 0.0,
                "t_end": 1.0,
                "placement": {"kind": "player_bg", "z_index": 2490.0},
                "anim": {"pos": [{"t": 0.0, "x": 640.0, "y": 400.0}]},
            },
            {
                "name": "player_ghost_dropped_01",
                "entity_id": "player_ghost",
                "action_id": "ghost_act",
                "view": "CAM_front",
                "png": str(tmp_path / "assets" / "nobody" / "home" / "ghost" / "ghost_act" / "CAM_front" / "%04d.png"),
                "start_number": 1,
                "t_start": 0.0,
                "t_end": 1.0,
                "placement": {"kind": "player_bg", "z_index": 2490.0},
                "anim": {"pos": [{"t": 0.0, "x": 640.0, "y": 400.0}]},
            },
        ],
    }
    build(job, "ffmpeg", {"assets_root": str(tmp_path / "assets")})
    missing = job.get("_render_missing_assets") or []
    reasons = {m["layer"]: m["reason"] for m in missing}
    assert reasons.get("player_musiala_missing_act_00") == "fallback_to_idle"
    assert reasons.get("player_ghost_dropped_01") == "dropped"


def test_live_watcher_auto_render_approval_gate_and_semaphore(tmp_path: Path):
    import asyncio
    import threading
    import time
    from engine.pipeline.core.live_watcher import LiveMatchdayWatcher, LiveWatcherConfig

    active = 0
    max_concurrent = 0
    rendered_ids: list[str] = []
    lock = threading.Lock()

    def _mock_render(pb: dict, out_mp4: Path) -> Path:
        nonlocal active, max_concurrent
        with lock:
            active += 1
            max_concurrent = max(max_concurrent, active)
            rendered_ids.append(str(pb.get("_test_id", "?")))
        time.sleep(0.05)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"mp4")
        with lock:
            active -= 1
        return out_mp4

    watcher = LiveMatchdayWatcher(
        project_root=Path(__file__).resolve().parent.parent,
        state_file=tmp_path / "inbox.json",
        config=LiveWatcherConfig(mode="auto_render"),
        render_fn=_mock_render,
    )

    # 1. Blocked item (PLAYER_REMAPPED provenance) must NOT render -> READY + needs_approval=True
    watcher.inbox["item_blocked"] = {
        "item_id": "item_blocked",
        "fixture_id": 1001,
        "minute": "12'",
        "scorer_name": "Unknown",
        "status": "READY",
        "hydration": {
            "playbook": {
                "_test_id": "blocked",
                "meta": {
                    "provenance": {
                        "player_remapped": [{"role": "shooter_id", "original": "xyz", "mapped": "kane", "team": "bayern_muenchen"}]
                    }
                },
            }
        },
    }
    # 2. Three clean items must run strictly serially via Semaphore(1)
    for k in range(3):
        iid = f"item_ok_{k}"
        watcher.inbox[iid] = {
            "item_id": iid,
            "fixture_id": 1001,
            "minute": f"{20 + k}'",
            "scorer_name": "Kane",
            "status": "READY",
            "hydration": {"playbook": {"_test_id": iid}},
        }

    async def _run():
        watcher._schedule_auto_renders(["item_blocked", "item_ok_0", "item_ok_1", "item_ok_2"])
        await asyncio.gather(*list(watcher._render_tasks))

    asyncio.run(_run())

    assert "blocked" not in rendered_ids
    assert watcher.inbox["item_blocked"]["status"] == "READY"
    assert watcher.inbox["item_blocked"]["needs_approval"] is True
    assert "PLAYER_REMAPPED" in watcher.inbox["item_blocked"]["approval_reason"]

    assert sorted(rendered_ids) == ["item_ok_0", "item_ok_1", "item_ok_2"]
    assert max_concurrent == 1, f"Expected Semaphore(1) serialization, got max_concurrent={max_concurrent}"


def test_ambient_view_smoother_eliminates_90_and_135_degree_snaps():
    from engine.pipeline.playbook_helpers import get_octant_distance
    from engine.pipeline.resolvers.ambient_actors import _smooth_ambient_action_views

    # 1. Initial idle before fast_run (90 deg) -> aligned to run view
    chain_run = [
        {"action_id": "idle", "duration_sec": 0.467, "view": "CAM_side_right", "t_start": 0.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.467, "x": 0.0, "y": 0.0}]},
        {"action_id": "fast_run", "duration_sec": 0.5, "view": "CAM_back", "t_start": 0.467, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.5, "x": 0.0, "y": -60.0}]},
    ]
    out_run = _smooth_ambient_action_views(chain_run)
    assert out_run[0]["view"] == "CAM_back"
    assert get_octant_distance(out_run[0]["view"], out_run[1]["view"]) == 0

    # 2. Jockey -> idle -> disappointed (2 -> 1 -> 3) -> idle bridged to 2 (<=45 deg each step)
    chain_jock = [
        {"action_id": "jockey_defend", "duration_sec": 1.5, "view": "CAM_side_right", "t_start": 0.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.5, "x": 30.0, "y": 10.0}]},
        {"action_id": "idle", "duration_sec": 0.3, "view": "CAM_front_right", "t_start": 1.5, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 0.3, "x": 0.0, "y": 0.0}]},
        {"action_id": "disappointed", "duration_sec": 3.0, "view": "CAM_back_right", "t_start": 1.8, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 3.0, "x": 0.0, "y": 0.0}]},
    ]
    out_jock = _smooth_ambient_action_views(chain_jock)
    assert len(out_jock) == 3
    for a, b in zip(out_jock, out_jock[1:]):
        assert get_octant_distance(a["view"], b["view"]) <= 1

    # 3. Long idle -> raise_arms (135 deg) -> split into 45 deg turning idle steps, total duration invariant
    chain_135 = [
        {"action_id": "idle", "duration_sec": 2.6, "view": "CAM_back_right", "t_start": 0.0, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 2.6, "x": 0.0, "y": 0.0}]},
        {"action_id": "raise_arms", "duration_sec": 4.0, "view": "CAM_front", "t_start": 2.6, "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 4.0, "x": 0.0, "y": 0.0}]},
    ]
    out_135 = _smooth_ambient_action_views(chain_135)
    assert abs(sum(a["duration_sec"] for a in out_135) - 6.6) < 1e-3
    for a, b in zip(out_135, out_135[1:]):
        assert get_octant_distance(a["view"], b["view"]) <= 1


def test_kit_default_prefers_home_for_home_and_away_for_away():
    from engine.pipeline.core.sportmonks_connector import _pick_default_kits_for_club

    root = Path(__file__).resolve().parent.parent
    h_kit, h_gk = _pick_default_kits_for_club("borussia_dortmund", root, preferred_kit="home")
    a_kit, a_gk = _pick_default_kits_for_club("bayern_muenchen", root, preferred_kit="away", avoid_kit=h_kit)
    assert h_kit == "home", f"Home team must prefer home kit, got {h_kit}"
    assert a_kit == "away", f"Away team must prefer away kit, got {a_kit}"
    assert h_gk == "gk_home" and a_gk == "gk_home"


def test_comment_matcher_rejects_non_goal_even_with_is_goal_true():
    from engine.pipeline.core.sportmonks_connector import _match_goal_comment_and_pre_context

    comments = [
        {"id": 1, "minute": 83, "extra_minute": None, "order": 1, "is_goal": True,
         "comment": "Missed opportunity. Luis Díaz of FC Bayern München attempted a right-footed shot from the center of the penalty area."},
        {"id": 2, "minute": 84, "extra_minute": None, "order": 2, "is_goal": False,
         "comment": "Goal! It's now Borussia Dortmund 2, FC Bayern München 2. Daniel Svensson finds the back of the net for Dortmund."},
        {"id": 3, "minute": 87, "extra_minute": None, "order": 3, "is_goal": True,
         "comment": "Harry Kane of FC Bayern München has been awarded a free kick in the defensive area."},
    ]
    c83, _ = _match_goal_comment_and_pre_context({"minute": 83, "player_name": "Daniel Svensson"}, comments, "Borussia Dortmund")
    assert c83 is not None and "Daniel Svensson" in c83["comment"] and "Missed opportunity" not in c83["comment"]

    c87, _ = _match_goal_comment_and_pre_context({"minute": 87, "player_name": "Joshua Kimmich"}, comments, "FC Bayern München")
    assert c87 is None, f"Free kick comment must not match goal: {c87}"


def test_penalty_area_text_does_not_trigger_penalty_playbook():
    from engine.pipeline.core.sportmonks_connector import sportmonks_fixture_to_goal_records

    root = Path(__file__).resolve().parent.parent
    fx_path = root / "cache" / "sportmonks" / "fixture_19433683.json"
    if not fx_path.is_file():
        return
    fx = json.loads(fx_path.read_text(encoding="utf-8"))
    recs = sportmonks_fixture_to_goal_records(fx, project_root=root)
    by_min = {r["minute"]: r for r in recs}

    # 26' Schlotterbeck header from "penalty area" -> open_play (NOT penalty!)
    assert by_min["26'"]["event_payload"].event_type == "open_play"
    assert by_min["26'"]["event_payload"].body_part == "head"
    assert by_min["26'"]["event_payload"].home_kit == "home"
    assert by_min["26'"]["event_payload"].away_kit == "away"

    # 70' Kane real penalty (type_id=16) -> penalty
    assert by_min["70'"]["event_payload"].event_type == "penalty"

    # 83' Svensson -> open_play AND structured PLAYER_REMAPPED provenance (Svensson -> chukwuemeka)
    assert by_min["83'"]["event_payload"].event_type == "open_play"
    prov_83 = by_min["83'"]["event_payload"].provenance or {}
    remaps_83 = prov_83.get("player_remapped") or []
    assert any("Svensson" in str(rm.get("requested") or rm.get("original")) for rm in remaps_83), (
        f"Expected structured PLAYER_REMAPPED for Svensson, got {prov_83}"
    )


def test_format_brief_clean_provenance_and_match_comment_remaps():
    # 1. Present but empty provenance -> "clean (0 fallbacks)"
    rep_clean = audit_scene_artifacts(
        comp_job={"layers": []},
        playbook={
            "home_team": "borussia_dortmund",
            "away_team": "bayern_muenchen",
            "home_kit": "home",
            "away_kit": "away",
            "playbook_type": "open_play",
            "meta": {"provenance": {}, "raw_comment": "Goal! Harry Kane scores with a right-footed shot."},
        },
        check_assets=False,
    )
    b_clean = rep_clean.format_brief()
    assert "clean (0 fallbacks)" in b_clean
    assert "Match/Kit   : borussia_dortmund/home vs bayern_muenchen/away | type=open_play" in b_clean
    assert "Comment     : Goal! Harry Kane scores" in b_clean

    # 2. Missing provenance key -> "nicht im Input enthalten"
    rep_miss = audit_scene_artifacts(comp_job={"layers": []}, playbook={"type": "open_play"}, check_assets=False)
    assert "nicht im Input enthalten" in rep_miss.format_brief()

    # 3. Structured remap -> Remaps line + PLAYER_REMAPPED finding
    rep_rm = audit_scene_artifacts(
        comp_job={"layers": []},
        playbook={"meta": {"provenance": {"player_remapped": [{"role": "shooter_id", "requested": "Daniel Svensson", "mapped_to": "chukwuemeka", "team": "borussia_dortmund"}]}}},
        check_assets=False,
    )
    b_rm = rep_rm.format_brief()
    assert "Remaps      :" in b_rm and "Daniel Svensson->chukwuemeka" in b_rm
    assert any(f.code == "PLAYER_REMAPPED" for f in rep_rm.findings)


def test_open_play_pre_pass_run_aligns_view_without_90_deg_snap():
    from config.path_resolver import load_paths_config
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.timeline_to_composite import generate_composite_job
    from engine.pipeline.core.sportmonks_connector import (
        convert_sportmonks_goal_to_playbook,
        sportmonks_fixture_to_goal_records,
    )

    root = Path(__file__).resolve().parent.parent
    fx_path = root / "cache" / "sportmonks" / "fixture_19433683.json"
    if not fx_path.is_file():
        return
    fx = json.loads(fx_path.read_text(encoding="utf-8"))
    recs = sportmonks_fixture_to_goal_records(fx, project_root=root)
    paths_cfg = load_paths_config(root / "config" / "paths_config.json", face_mode="stylized")

    for r in recs:
        if r["minute"] not in ("26'", "54'", "83'"):
            continue
        pb = convert_sportmonks_goal_to_playbook(r["event_payload"], project_root=root)
        tl = generate_timeline_from_playbook(pb)
        job = generate_composite_job(tl, paths_cfg)
        rep = audit_scene_artifacts(job, timeline=tl, playbook=pb, project_root=root, check_assets=True)
        view_snap_errors = [f for f in rep.findings if f.code == "VIEW_SNAP" and f.severity == "ERROR"]
        assert not view_snap_errors, f"Unexpected VIEW_SNAP ERROR on {r['minute']}: {view_snap_errors}"
        assert rep.error_count == 0, f"Expected 0 errors on {r['minute']}, got: {rep.format_brief()}"


def test_matchday_ssot_resolve_fixture_falls_back_to_other_md_files():
    from engine.pipeline.core.matchday_ssot import resolve_fixture_context

    root = Path(__file__).resolve().parent.parent
    # active_matchday.json points to md_34.json, but fixture 19735084 lives in md_13.json
    ctx = resolve_fixture_context(19735084, project_root=root)
    assert ctx is not None, "Expected fallback lookup to find fixture 19735084 in md_13.json"
    assert ctx["matchday"] == 13
    assert ctx["home_club"] == "hamburger_sv"
    assert ctx["away_club"] == "schalke_04"


def test_api_import_cached_fixture_surfaces_brief_kits_and_approval_gate(tmp_path):
    import asyncio
    from api.routes_live_watcher import (
        InboxImportJsonRequest,
        import_live_watcher_inbox_json,
        set_live_watcher,
    )
    from engine.pipeline.core.live_watcher import LiveMatchdayWatcher, LiveWatcherConfig

    root = Path(__file__).resolve().parent.parent
    fx_path = root / "cache" / "sportmonks" / "fixture_19433683.json"
    if not fx_path.is_file():
        return

    watcher = LiveMatchdayWatcher(
        project_root=root,
        state_file=tmp_path / "inbox_test.json",
        config=LiveWatcherConfig(mode="inbox"),
    )
    set_live_watcher(watcher)
    try:
        data = asyncio.run(
            import_live_watcher_inbox_json(
                InboxImportJsonRequest(source="fixture_19433683", clear_existing=True)
            )
        )
        assert data["ok"] is True
        assert data["imported_count"] == 5
        inbox = data["status"]["inbox"]
        by_min = {x["minute"]: x for x in inbox}

        # 26' Schlotterbeck: home/away kits, open_play, preflight_brief present, PLAYER_REMAPPED -> needs_approval=True
        g26 = by_min["26'"]
        assert g26["match_kit"] == "borussia_dortmund/home vs bayern_muenchen/away"
        assert g26["playbook_type"] == "open_play"
        assert g26["needs_approval"] is True
        assert "PLAYER_REMAPPED" in g26["approval_reason"]
        assert "CATALOG_SHA" in g26["preflight_brief"]
        assert g26["error_count"] == 0

        # 70' Kane penalty: clean AUTO OK (needs_approval=False)
        g70 = by_min["70'"]
        assert g70["playbook_type"] == "penalty"
        assert g70["needs_approval"] is False
        assert g70["error_count"] == 0
    finally:
        set_live_watcher(None)


def test_act12_away_and_home_short_reaction_idle_zero_view_snaps():
    """Verifies apply_face_the_ball_to_idle_actions aligns short reaction idles (<=0.45s)
    before locomotion so act12 has 0 VIEW_SNAP errors in both goal_side='away' and 'home'
    while preserving defender_matchup_0='tah'.
    """
    from config.path_resolver import load_paths_config
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from engine.pipeline.core.sportmonks_connector import (
        convert_sportmonks_goal_to_playbook,
        sportmonks_fixture_to_goal_records,
    )
    from engine.pipeline.timeline_to_composite import generate_composite_job

    root = Path(__file__).resolve().parent.parent
    fx_path = root / "cache" / "sportmonks" / "fixture_19433683.json"
    if not fx_path.is_file():
        return
    fx = json.loads(fx_path.read_text(encoding="utf-8"))
    r26 = next(r for r in sportmonks_fixture_to_goal_records(fx, project_root=root) if r["minute"] == "26'")
    pb_base = convert_sportmonks_goal_to_playbook(r26["event_payload"], project_root=root)
    pb_base.pop("defender_id", None)
    pb_base["defense_behavior_model"] = "compact_back4"
    pb_base["view"] = "front_to_closeup_to_goal_replay"
    paths_cfg = load_paths_config(root / "config" / "paths_config.json", face_mode="stylized")

    for gs in ("away", "home"):
        pb = dict(pb_base, goal_side=gs, is_away_goal=(gs == "away"))
        tl12, tl3, _ = build_deadball_3act_timelines(pb, f"test_act12_{gs}", eff_face_mode="stylized")
        targets = (("act12", tl12), ("act3", tl3)) if gs == "away" else (("act12", tl12),)
        for lbl, tl in targets:
            job = generate_composite_job(tl, paths_cfg)
            rep = audit_scene_artifacts(job, timeline=tl, playbook=pb, project_root=root, check_assets=True)
            snaps = [f for f in rep.findings if f.code == "VIEW_SNAP" and f.severity == "ERROR"]
            assert not snaps, f"Unexpected VIEW_SNAP on {gs}/{lbl}: {snaps}"
            assert rep.error_count == 0, f"Expected 0 errors on {gs}/{lbl}: {rep.format_brief()}"
            dm = [e for e in tl["entities"] if e.get("is_defender_matchup")]
            assert len(dm) == 1 and dm[0]["player_id"] == "tah"






