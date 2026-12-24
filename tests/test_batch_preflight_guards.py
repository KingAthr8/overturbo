# tests/test_batch_preflight_guards.py
"""
Focused regression & fail-fast tests for Step 2 (Phase 1A):
  - C-01: strict_kit=True blocks cross-kit fallback (`home` -> `away`) and detects `kit_id` mismatch.
  - C-02: symmetric role whitelist (no outfield/celebrate actions for GK; no gk_*/bind_gk_*/roll_to_sit_* for outfield).
  - C-06: LPT chunking / frame estimation reads real `action_details`/`expected_total_frames` & disk delta rejects 0-byte/partial frames.
  - Pre-Flight Gate (`run_batch_preflight` + CLI `--expect-branch` / `--expect-catalog-sha`).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

from engine.pipeline.core.action_library import (
    audit_player_action_library,
    get_actions_for_role,
    get_front_cam_celebrations,
)
from engine.scripts.batch_prerender_squad import (
    _estimate_task_frames,
    check_action_disk_complete,
    compute_catalog_sha256,
    get_allowed_actions_for_role,
    run_batch_preflight,
    run_squad_prerender,
    split_tasks_into_action_chunks,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _make_minimal_project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    manifest = {
        "version": "1.0.0",
        "default_cameras": ["CAM_front", "CAM_back"],
        "roles": {
            "outfield": {
                "action_count": 3,
                "actions": ["fast_run", "idle", "powershot_r"],
            },
            "gk": {
                "action_count": 4,
                "actions": ["fast_run", "gk_idle", "bind_gk_ball_to_idle", "roll_to_sit_left"],
            },
        },
        "front_cam_celebrations": {
            "role": "outfield",
            "category": "celebration",
            "views": ["CAM_front"],
            "actions": ["celebrate_bow"],
        },
    }
    _write_json(root / "config" / "engine" / "action_library.json", manifest)
    _write_json(
        root / "config" / "paths_config.json",
        {
            "project_root": str(root),
            "external": {"blender_exe": "blender"},
            "blend_files": {"action": "blender/player.blend"},
            "directories": {
                "assets_root": "assets",
                "actions_output_dir": "assets/actions",
                "actions_stylized_output_dir": "assets/actions_stylized",
            },
            "files": {"engine_run_py": "engine/run_job.py", "scene_map_json": "config/scene_map.json"},
        },
    )

    actions = {
        "locomotion/fast_run.json": {"action_id": "fast_run", "timing": {"fps": 30, "frame_start": 1, "frame_end": 17, "contact_frame": 5}},
        "passive/idle.json": {"action_id": "idle", "timing": {"fps": 30, "frame_start": 1, "frame_end": 4}},
        "shoots/powershot_r.json": {"action_id": "powershot_r", "timing": {"fps": 30, "frame_start": 1, "frame_end": 40, "contact_frame": 13}},
        "celebration/celebrate_bow.json": {"action_id": "celebrate_bow", "views": ["CAM_front"], "timing": {"fps": 30, "frame_start": 1, "frame_end": 3}},
        "gk/gk_idle.json": {"action_id": "gk_idle", "timing": {"fps": 30, "frame_start": 1, "frame_end": 5}},
        "gk/bind_gk_ball_to_idle.json": {"action_id": "bind_gk_ball_to_idle", "timing": {"fps": 30, "frame_start": 1, "frame_end": 8}},
        "gk/roll_to_sit_left.json": {"action_id": "roll_to_sit_left", "timing": {"fps": 30, "frame_start": 35, "frame_end": 40}},
    }
    for rel, data in actions.items():
        _write_json(root / "config" / "actions" / rel, data)

    _write_json(
        root / "leagues" / "bundesliga" / "fc_demo" / "configs" / "club.json",
        {
            "club_id": "fc_demo",
            "display_name": "FC Demo",
            "squad": {"gk": "keeper1", "attack": ["striker1"]},
            "roster": {"gks": ["keeper1"], "field_players": ["striker1"]},
        },
    )
    _write_json(
        root / "leagues" / "bundesliga" / "fc_demo" / "configs" / "players" / "striker1.json",
        {"player_id": "striker1", "club_id": "fc_demo", "kit_id": "home", "role": "outfield", "render_tier": "core_15"},
    )
    _write_json(
        root / "leagues" / "bundesliga" / "fc_demo" / "configs" / "players" / "keeper1.json",
        {"player_id": "keeper1", "club_id": "fc_demo", "kit_id": "gk_home", "role": "gk", "render_tier": "core_15"},
    )
    return root


def _write_dummy_webp_frames(cam_dir: Path, start_f: int, end_f: int, size_bytes: int = 64) -> None:
    cam_dir.mkdir(parents=True, exist_ok=True)
    payload = b"RIFF" + (b"\x00" * max(0, size_bytes - 4))
    for fn in range(start_f, end_f + 1):
        (cam_dir / f"{fn:04d}.webp").write_bytes(payload)


# ---------------------------------------------------------------------------
# C-01: strict_kit=True blocks home->away fallback & detects kit_id mismatch
# ---------------------------------------------------------------------------
def test_c01_strict_kit_blocks_home_fallback_and_detects_kit_mismatch(tmp_path: Path):
    root = _make_minimal_project(tmp_path)
    sty_root = root / "assets" / "actions_stylized"

    # Populate complete `home` cache for striker1
    for aid, (fs, fe) in (("fast_run", (1, 17)), ("idle", (1, 4)), ("powershot_r", (1, 40))):
        act_dir = sty_root / "fc_demo" / "home" / "striker1" / aid
        for cam in ("CAM_front", "CAM_back"):
            _write_dummy_webp_frames(act_dir / cam, fs, fe)
        _write_json(act_dir / "cache_metadata.json", {"action_name": aid, "kit_id": "home", "frame_start": fs, "frame_end": fe})

    # Non-strict (legacy default) falls back to home
    relaxed = audit_player_action_library(
        club="fc_demo", kit="away", player_id="striker1",
        cameras=["CAM_front", "CAM_back"], project_root=root, face_mode="stylized", strict_kit=False,
    )
    assert relaxed["kit_id"] == "home"
    assert relaxed["ready_actions_count"] == 3

    # strict_kit=True MUST NOT fall back to home -> all 4 outfield actions (3 + 1 front_cam_celebration) missing for away!
    strict = audit_player_action_library(
        club="fc_demo", kit="away", player_id="striker1",
        cameras=["CAM_front", "CAM_back"], project_root=root, face_mode="stylized", strict_kit=True,
    )
    assert strict["kit_id"] == "away"
    assert strict["ready_actions_count"] == 0
    assert strict["missing_actions_count"] == 4
    assert strict["action_details"]["celebrate_bow"]["missing_cameras"] == ["CAM_front"]

    # Now create an `away` folder whose cache_metadata.json has wrong kit_id="home"
    bad_dir = sty_root / "fc_demo" / "away" / "striker1" / "idle"
    for cam in ("CAM_front", "CAM_back"):
        _write_dummy_webp_frames(bad_dir / cam, 1, 4)
    _write_json(bad_dir / "cache_metadata.json", {"action_name": "idle", "kit_id": "home", "frame_start": 1, "frame_end": 4})

    strict_mismatch = audit_player_action_library(
        club="fc_demo", kit="away", player_id="striker1",
        cameras=["CAM_front", "CAM_back"], project_root=root, face_mode="stylized", strict_kit=True,
    )
    assert "idle" in strict_mismatch["stale_actions"]
    assert "kit_mismatch" in strict_mismatch["action_details"]["idle"]["reason"]

    # Legacy cache without kit_id stays ready (no blind breakage), but documents warning
    _write_json(bad_dir / "cache_metadata.json", {"action_name": "idle", "frame_start": 1, "frame_end": 4})
    strict_legacy = audit_player_action_library(
        club="fc_demo", kit="away", player_id="striker1",
        cameras=["CAM_front", "CAM_back"], project_root=root, face_mode="stylized", strict_kit=True,
    )
    assert "idle" in strict_legacy["ready_actions"]
    assert "kit_id_warning" in strict_legacy["action_details"]["idle"]
    assert any("missing kit_id" in w for w in strict_legacy["warnings"])


# ---------------------------------------------------------------------------
# C-02: Strict symmetric role whitelist & mixed FULL_AWAY GK protection
# ---------------------------------------------------------------------------
def test_c02_symmetric_role_whitelist_and_fail_fast(tmp_path: Path):
    root = _make_minimal_project(tmp_path)

    out_allowed = get_allowed_actions_for_role("outfield", project_root=root)
    gk_allowed = get_allowed_actions_for_role("gk", project_root=root)

    assert "celebrate_bow" in out_allowed
    assert "powershot_r" in out_allowed
    for forbidden_for_outfield in ("gk_idle", "bind_gk_ball_to_idle", "roll_to_sit_left"):
        assert forbidden_for_outfield not in out_allowed

    assert "gk_idle" in gk_allowed
    assert "bind_gk_ball_to_idle" in gk_allowed
    assert "roll_to_sit_left" in gk_allowed
    for forbidden_for_gk in ("powershot_r", "idle", "celebrate_bow"):
        assert forbidden_for_gk not in gk_allowed

    # Single-role GK batch given outfield actions -> Fail-Fast ValueError
    with pytest.raises(ValueError, match="Rollen-Verstoß"):
        run_squad_prerender(
            club_id="fc_demo",
            kit_type="away",
            role_filter="gk",
            action_filter=["powershot_r", "celebrate_bow"],
            cameras=["CAM_front"],
            dry_run=True,
            face_mode="stylized",
            project_root=root,
        )

    # Single-role outfield batch given GK actions (incl. non-gk_-prefixed bind_gk_* / roll_to_sit_*) -> Fail-Fast ValueError
    for gk_act in ("gk_idle", "bind_gk_ball_to_idle", "roll_to_sit_left"):
        with pytest.raises(ValueError, match="Rollen-Verstoß"):
            run_squad_prerender(
                club_id="fc_demo",
                kit_type="away",
                role_filter="outfield",
                action_filter=[gk_act],
                cameras=["CAM_front"],
                dry_run=True,
                face_mode="stylized",
                project_root=root,
            )

    # Mixed role_filter="all" with outfield-only action list (incl. shared fast_run, 0 GK-exclusive actions):
    # GK MUST be completely skipped so gk_away never gets polluted with only fast_run!
    res = run_squad_prerender(
        club_id="fc_demo",
        kit_type="away",
        role_filter="all",
        action_filter=["fast_run", "idle", "powershot_r", "celebrate_bow"],
        cameras=["CAM_front"],
        dry_run=True,
        face_mode="stylized",
        project_root=root,
    )
    assert "striker1" in res["jobs"]
    assert sorted(res["jobs"]["striker1"]) == ["celebrate_bow", "fast_run", "idle", "powershot_r"]
    assert "keeper1" not in res["jobs"]


# ---------------------------------------------------------------------------
# C-06: Real action_details frame counts for LPT chunking & strict disk delta
# ---------------------------------------------------------------------------
def test_c06_lpt_chunking_uses_real_action_details_and_disk_delta_rejects_zero_byte(tmp_path: Path):
    root = _make_minimal_project(tmp_path)
    sty_root = root / "assets" / "actions_stylized"

    # 1. Real action_details frame count estimation (not dead `actions` / `frames_required` keys)
    p_audit = audit_player_action_library(
        club="fc_demo", kit="away", player_id="striker1",
        cameras=["CAM_front", "CAM_back"], project_root=root, face_mode="stylized", strict_kit=True,
    )
    est = _estimate_task_frames(
        p_audit=p_audit,
        act_jobs=["powershot_r", "idle", "celebrate_bow"],
        num_cameras=2,
        action_filter=["powershot_r", "idle", "celebrate_bow"],
        effective_cams=["CAM_front", "CAM_back"],
        project_root=root,
    )
    # powershot_r: 40*2=80, idle: 4*2=8, celebrate_bow: 3*1=3 -> exact 91 frames!
    assert est == 91

    # LPT chunking separates heavy powershot_r (80f) from light idle+celebrate_bow (8+3=11f)
    chunks = split_tasks_into_action_chunks(
        [
            {
                "club_id": "fc_demo",
                "player_id": "striker1",
                "actions": ["idle", "celebrate_bow", "powershot_r"],
                "action_frames": {"powershot_r": 80, "idle": 8, "celebrate_bow": 3},
                "est_frames": 91,
            }
        ],
        max_actions_per_chunk=2,
        workers=2,
    )
    assert len(chunks) == 2
    chunk_sets = [set(c["actions"]) for c in chunks]
    assert {"powershot_r"} in chunk_sets
    assert {"idle", "celebrate_bow"} in chunk_sets

    # 2. Disk-Delta-Check rejects a single 0-byte .webp AND rejects partial frame count (1/3)
    celeb_cam = sty_root / "fc_demo" / "away" / "striker1" / "celebrate_bow" / "CAM_front"
    celeb_cam.mkdir(parents=True, exist_ok=True)
    (celeb_cam / "0001.webp").write_bytes(b"")  # 0-byte corrupt file
    ok_zero, ready_zero, exp_zero, _ = check_action_disk_complete(
        sty_root, "fc_demo", "away", "striker1", "celebrate_bow",
        ["CAM_front", "CAM_back"], "stylized", root,
    )
    assert ok_zero is False
    assert ready_zero == 0
    assert exp_zero == 3

    # Only 1 of 3 frames valid -> still incomplete!
    _write_dummy_webp_frames(celeb_cam, 1, 1)
    ok_partial, _, _, _ = check_action_disk_complete(
        sty_root, "fc_demo", "away", "striker1", "celebrate_bow",
        ["CAM_front", "CAM_back"], "stylized", root,
    )
    assert ok_partial is False

    # All 3 frames valid (> 0 bytes) -> complete!
    _write_dummy_webp_frames(celeb_cam, 1, 3)
    ok_full, ready_full, _, _ = check_action_disk_complete(
        sty_root, "fc_demo", "away", "striker1", "celebrate_bow",
        ["CAM_front", "CAM_back"], "stylized", root,
    )
    assert ok_full is True
    assert ready_full == 3


# ---------------------------------------------------------------------------
# Fail-Fast Pre-Flight Gate (`run_batch_preflight` + CLI flags)
# ---------------------------------------------------------------------------
def test_preflight_gate_catches_manifest_archive_kit_branch_and_sha_errors(tmp_path: Path):
    root = _make_minimal_project(tmp_path)

    # Valid baseline passes
    sha = compute_catalog_sha256(root)
    ok = run_batch_preflight(
        project_root=root,
        expect_branch="refactor/open-play-phase2",
        current_branch_override="refactor/open-play-phase2",
        expect_catalog_sha=sha[:12],
    )
    assert ok["ok"] is True

    # 1. Branch mismatch
    with pytest.raises(RuntimeError, match="Branch-Mismatch"):
        run_batch_preflight(
            project_root=root,
            expect_branch="main",
            current_branch_override="refactor/open-play-phase2",
        )

    # 2. Catalog SHA mismatch
    with pytest.raises(RuntimeError, match="Catalog-SHA-Mismatch"):
        run_batch_preflight(
            project_root=root,
            expect_catalog_sha="deadbeef0000",
        )

    # 3. FULL archive overwrite risk by partial action batch
    with pytest.raises(ValueError, match="Überschreib-Risiko"):
        run_batch_preflight(
            project_root=root,
            archive_plan={
                "archive_name": "fc_demo__away.tar",
                "is_partial": False,
                "kit_id": "away",
                "actions": ["fast_run", "idle"],  # missing powershot_r!
            },
        )

    # 4. GK FULL archive with 0 GK-specific actions (e.g. only fast_run)
    with pytest.raises(ValueError, match="GK-FULL-Archiv"):
        run_batch_preflight(
            project_root=root,
            archive_plan={
                "archive_name": "fc_demo__gk_away.tar",
                "is_partial": False,
                "kit_id": "gk_away",
                "actions": ["fast_run"],
            },
        )

    # 5. Input player JSON kit_id mismatch (e.g. Stuttgart kit_id="home" on --kit away)
    with pytest.raises(ValueError, match="kit_id-Abweichung"):
        run_batch_preflight(
            project_root=root,
            kit_type="away",
            input_player_configs=[{"player_id": "fuehrich", "role": "outfield", "kit_id": "home"}],
        )

    # 6. Hygiene junk: warns by default, raises with strict_hygiene=True
    junk_dir = root / "assets" / "actions_stylized" / "fc_demo" / "away" / "striker1" / "idle" / ".ipynb_checkpoints"
    junk_dir.mkdir(parents=True, exist_ok=True)
    res_warn = run_batch_preflight(project_root=root, check_disk_hygiene_dirs=[junk_dir.parent])
    assert len(res_warn["warnings"]) == 1
    with pytest.raises(ValueError, match="Hygiene-Warnung"):
        run_batch_preflight(project_root=root, check_disk_hygiene_dirs=[junk_dir.parent], strict_hygiene=True)

    # 7. Action contact_frame out of range
    _write_json(
        root / "config" / "actions" / "shoots" / "powershot_r.json",
        {"action_id": "powershot_r", "timing": {"fps": 30, "frame_start": 1, "frame_end": 40, "contact_frame": 55}},
    )
    with pytest.raises(ValueError, match="contact_frame"):
        run_batch_preflight(project_root=root, action_filter=["powershot_r"])

    # 8. action_library.json self-contradiction (action_count != len(actions))
    m_path = root / "config" / "engine" / "action_library.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["roles"]["outfield"]["action_count"] = 99
    _write_json(m_path, m_data)
    with pytest.raises(ValueError, match="Selbstwiderspruch"):
        run_batch_preflight(project_root=root)


def test_cli_expect_branch_and_catalog_sha_fail_fast_exit_code():
    script = str(REPO_ROOT / "engine" / "scripts" / "batch_prerender_squad.py")
    proc_branch = subprocess.run(
        [
            sys.executable, script,
            "--club", "werder_bremen",
            "--kit", "away",
            "--player", "deman",
            "--dry-run",
            "--expect-branch", "definitely-wrong-branch-xyz",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc_branch.returncode == 2
    assert "Branch-Mismatch" in proc_branch.stderr

    proc_sha = subprocess.run(
        [
            sys.executable, script,
            "--club", "werder_bremen",
            "--kit", "away",
            "--player", "deman",
            "--dry-run",
            "--expect-catalog-sha", "00000000deadbeef",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc_sha.returncode == 2
    assert "Catalog-SHA-Mismatch" in proc_sha.stderr
