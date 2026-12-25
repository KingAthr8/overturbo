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
