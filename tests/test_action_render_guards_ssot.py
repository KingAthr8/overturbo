from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.pipeline.core.action_library import (
    NON_SELECTABLE_UI_ACTIONS,
    NonRenderableActionError,
    assert_renderable_action,
    get_actions_for_role,
    get_front_cam_celebrations,
)


def _write_fake_webp(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 32)


def test_on_demand_ui_check_resolves_bind_run_to_idle_to_bind_idle_to_run(tmp_path: Path) -> None:
    """UI on-demand cache check resolves bind_run_to_idle -> bind_idle_to_run without requiring a bind_run_to_idle dir."""
    import api.main as api_main

    actions_root = tmp_path / "assets" / "actions_stylized"
    src_cam_dir = actions_root / "bayern_muenchen" / "home" / "upamecano" / "bind_idle_to_run" / "CAM_front"
    for frame_idx in range(1, 9):  # bind_idle_to_run is 1..8
        _write_fake_webp(src_cam_dir / f"{frame_idx:04d}.webp")

    alias_dir = actions_root / "bayern_muenchen" / "home" / "upamecano" / "bind_run_to_idle"
    assert not alias_dir.exists()

    job_data = {
        "player_id": "upamecano",
        "club_id": "bayern_muenchen",
        "kit_id": "home",
        "action_id": "bind_run_to_idle",
        "views": ["CAM_front"],
    }
    is_cached, source_action = api_main._check_on_demand_action_cached(
        job_data,
        actions_dir=actions_root,
        base_dir=PROJECT_ROOT,
        force_blender=False,
    )
    assert source_action == "bind_idle_to_run"
    assert is_cached is True
    assert not alias_dir.exists()


def test_run_build_pipeline_skips_blender_for_cached_bind_run_to_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end check on run_build_pipeline: cached bind_idle_to_run prevents Blender launch for bind_run_to_idle."""
    import api.main as api_main

    actions_root = tmp_path / "assets" / "actions_stylized"
    src_cam_dir = actions_root / "bayern_muenchen" / "home" / "upamecano" / "bind_idle_to_run" / "CAM_front"
    for frame_idx in range(1, 9):
        _write_fake_webp(src_cam_dir / f"{frame_idx:04d}.webp")

    jobs_root = tmp_path / "jobs"
    fake_paths_cfg = {
        "project_root": str(PROJECT_ROOT),
        "jobs_root": str(jobs_root),
        "blender_exe": "FAKE_BLENDER_MUST_NOT_RUN",
        "blend_files": {"action": "player.blend"},
        "engine_run_py": str(PROJECT_ROOT / "engine" / "run_job.py"),
        "scene_map_json": str(PROJECT_ROOT / "config" / "scene_map.json"),
        "worker_composite_layers_py": str(PROJECT_ROOT / "engine" / "worker_composite_layers.py"),
        "actions_output_dir": str(actions_root),
    }

    invoked_steps: List[str] = []

    async def _fake_run_and_stream(cmd, job_id, step_name, track_id=None, log_file=None, face_mode=None):
        invoked_steps.append(step_name)
        if step_name == "Action-Gen":
            out_dir = Path(cmd[cmd.index("--out_dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            # Simulate even a legacy/raw job JSON containing bind_run_to_idle
            (out_dir / "upamecano_bind_run_to_idle.json").write_text(
                json.dumps(
                    {
                        "player_id": "upamecano",
                        "club_id": "bayern_muenchen",
                        "kit_id": "home",
                        "action_id": "bind_run_to_idle",
                        "views": ["CAM_front"],
                    }
                ),
                encoding="utf-8",
            )
        elif step_name.startswith("Blender-"):
            raise AssertionError(f"Blender must NEVER be started for reverse alias! Got {step_name}: {cmd}")

    monkeypatch.setattr(api_main, "load_paths_config", lambda *a, **kw: fake_paths_cfg)
    monkeypatch.setattr(api_main, "resolve_actions_output_dir", lambda *a, **kw: actions_root)
    monkeypatch.setattr(api_main, "run_and_stream", _fake_run_and_stream)
    monkeypatch.setattr(api_main, "JOB_STORE", {})

    timeline = {
        "timeline_id": "tl_alias_guard",
        "world": {"view_id": "front_view"},
        "entities": [
            {
                "entity_id": "player_1",
                "entity_type": "player",
                "player_id": "upamecano",
                "club_id": "bayern_muenchen",
                "kit_id": "home",
                "actions": [{"action_id": "bind_run_to_idle", "view": "CAM_front"}],
            }
        ],
    }
    asyncio.run(api_main.run_build_pipeline(timeline, "test_alias_job", pb_type="corner", face_mode="stylized"))
    assert "Action-Gen" in invoked_steps
    assert "Resolver" in invoked_steps
    assert not any(s.startswith("Blender-") for s in invoked_steps)


def test_timeline_to_action_resolves_reverse_alias_and_merges_views() -> None:
    """timeline_to_action maps bind_run_to_idle -> bind_idle_to_run and merges views across both."""
    from engine.pipeline.timeline_to_action import build_action_job, build_render_out_name

    entities = [
        {
            "entity_id": "player_1",
            "entity_type": "player",
            "player_id": "upamecano",
            "club_id": "bayern_muenchen",
            "kit_id": "home",
            "actions": [
                {"action_id": "bind_idle_to_run", "view": "CAM_back"},
                {"action_id": "bind_run_to_idle", "view": "CAM_front"},
            ],
        }
    ]
    step = {"action_id": "bind_run_to_idle", "view": "CAM_front"}
    assert build_render_out_name(entities[0], step) == "upamecano_bind_idle_to_run"

    job = build_action_job(
        entity=entities[0],
        action_step=step,
        player_cfg={"club_id": "bayern_muenchen", "kit_id": "home"},
        action_cfg={"blender_action": "bind_idle_to_run"},
        timeline_id="tl_1",
        sequence_index=1,
        entities=entities,
        face_mode="stylized",
    )
    assert job["action_id"] == "bind_idle_to_run"
    assert job["out_name"] == "upamecano_bind_idle_to_run"
    assert job["views"] == ["CAM_back", "CAM_front"]


def test_render_playbook_video_resolves_alias_and_blocks_archived(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """render_playbook_video skips cached bind_run_to_idle via bind_idle_to_run and blocks archived actions in _run_blender_batch."""
    from engine.scripts import render_playbook_video as rpv

    raw_jobs = [
        {
            "club_id": "bayern_muenchen",
            "kit_id": "home",
            "player_id": "upamecano",
            "action_id": "bind_run_to_idle",
            "views": ["CAM_front"],
        }
    ]
    batches = rpv.group_action_jobs_by_player(raw_jobs, face_mode="stylized")
    assert len(batches) == 1
    assert batches[0]["action_ids"] == ["bind_idle_to_run"]

    actions_root = tmp_path / "assets" / "actions_stylized"
    src_cam_dir = actions_root / "bayern_muenchen" / "home" / "upamecano" / "bind_idle_to_run" / "CAM_front"
    for frame_idx in range(1, 9):
        _write_fake_webp(src_cam_dir / f"{frame_idx:04d}.webp")

    pending, skipped = rpv.filter_cached_player_batches(
        batches,
        actions_output_dir=actions_root,
        actions_dir=PROJECT_ROOT / "config" / "actions",
        force_blender=False,
    )
    assert pending == []
    assert len(skipped) == 1

    # Fail-fast guard in _run_blender_batch blocks direct reverse alias and archived actions before subprocess.run
    def _must_not_run(*args, **kwargs):
        raise AssertionError("subprocess.run must never be invoked for blocked actions")

    monkeypatch.setattr(rpv.subprocess, "run", _must_not_run)
    for bad_action, expected_substr in (
        ("bind_run_to_idle", "bind_idle_to_run"),
        ("bind_ground_to_run", "archiviert"),
        ("gk_falling", "archiviert"),
        ("bind_gk_idle_to_ball", "archiviert"),
    ):
        batch = {
            "club_id": "bayern_muenchen",
            "kit_id": "home",
            "player_id": "upamecano",
            "action_ids": [bad_action],
            "views": ["CAM_front"],
        }
        job_file = tmp_path / f"blocked_{bad_action}.json"
        with pytest.raises(NonRenderableActionError) as exc_info:
            rpv._run_blender_batch(
                batch=batch,
                batch_job_path=job_file,
                paths_cfg={},
                paths_json=PROJECT_ROOT / "config" / "paths_config.json",
                gpu_backend="opengl",
                threads_per_worker=0,
                env={},
            )
        assert expected_substr in str(exc_info.value)
        assert not job_file.exists()


@pytest.mark.parametrize(
    "blocked_action,expected_token",
    [
        ("bind_run_to_idle", "bind_idle_to_run"),
        ("bind_ground_to_run", "archiviert"),
        ("gk_falling", "archiviert"),
        ("bind_gk_idle_to_ball", "archiviert"),
    ],
)
def test_fail_fast_guard_blocks_archived_and_alias_in_cmd_action(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked_action: str,
    expected_token: str,
) -> None:
    """cmd_action.run aborts immediately for reverse aliases and archived actions without creating directories or calling Blender."""
    from engine.commands import cmd_action

    # Direct guard check
    with pytest.raises(NonRenderableActionError) as exc_direct:
        assert_renderable_action(blocked_action, project_root=PROJECT_ROOT)
    assert expected_token in str(exc_direct.value)

    # Full cmd_action.run entrypoint check
    assets_root = tmp_path / "assets"
    actions_output_dir = assets_root / "actions_stylized"
    players_dir = tmp_path / "config" / "players"
    clubs_dir = tmp_path / "config" / "clubs"
    for d in (assets_root, actions_output_dir, players_dir, clubs_dir):
        d.mkdir(parents=True, exist_ok=True)

    (players_dir / "upamecano.json").write_text(
        json.dumps({"player_id": "upamecano", "club_id": "bayern_muenchen", "kit_id": "home", "role": "outfield"}),
        encoding="utf-8",
    )
    (clubs_dir / "bayern_muenchen.json").write_text(
        json.dumps({"club_id": "bayern_muenchen", "kits": {"home": {"shirt": "#DC052D"}}}),
        encoding="utf-8",
    )

    paths_path = tmp_path / "paths.json"
    scene_path = tmp_path / "scene.json"
    job_path = tmp_path / "job.json"
    paths_path.write_text(
        json.dumps(
            {
                "project_root": str(PROJECT_ROOT),
                "assets_root": str(assets_root),
                "actions_output_dir": str(actions_output_dir),
                "players_dir": str(players_dir),
                "clubs_dir": str(clubs_dir),
                "actions_dir": str(PROJECT_ROOT / "config" / "actions"),
            }
        ),
        encoding="utf-8",
    )
    scene_path.write_text(json.dumps({"cameras": ["CAM_front"], "materials": {}}), encoding="utf-8")
    job_path.write_text(
        json.dumps(
            {
                "player_id": "upamecano",
                "club_id": "bayern_muenchen",
                "kit_id": "home",
                "action_id": blocked_action,
                "views": ["CAM_front"],
                "face_mode": "stylized",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(cmd_action, "bpy", None)
    monkeypatch.setattr(
        cmd_action,
        "render_frames_all_cams",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("render_frames_all_cams must never be called!")),
    )

    with pytest.raises(NonRenderableActionError) as exc_cmd:
        cmd_action.run(str(job_path), str(paths_path), str(scene_path), debug=False)
    assert expected_token in str(exc_cmd.value)
    # No output folder created for the blocked action!
    assert not any(actions_output_dir.rglob(blocked_action))


def test_assert_renderable_action_allows_active_and_preview_pose() -> None:
    """Active actions and preview_pose (used by RENDER_PREVIEWS_FIRST) remain renderable."""
    assert assert_renderable_action("bind_idle_to_run", project_root=PROJECT_ROOT) == "bind_idle_to_run"
    assert assert_renderable_action("raise_arms", project_root=PROJECT_ROOT) == "raise_arms"
    assert assert_renderable_action("preview_pose", project_root=PROJECT_ROOT) == "preview_pose"


def test_api_v1_actions_excludes_archived_preview_pose_and_reverse_aliases() -> None:
    """GET /api/v1/actions excludes _archived/, preview_pose, and reverse aliases, matching the 59 active catalog actions."""
    import api.main as api_main

    resp = asyncio.run(api_main.get_actions())
    returned = set(resp["actions"])
    categorized = resp["categorized"]

    # Must exclude preview_pose, archived actions, and reverse aliases
    for forbidden in NON_SELECTABLE_UI_ACTIONS | {
        "bind_run_to_idle",
        "bind_ground_to_run",
        "gk_falling",
        "bind_gk_idle_to_ball",
    }:
        assert forbidden not in returned, f"Forbidden action leaked into /api/v1/actions: {forbidden}"

    assert "_archived" not in categorized
    for cat_actions in categorized.values():
        assert "preview_pose" not in cat_actions
        assert "bind_run_to_idle" not in cat_actions

    # Must match the exact 60 active SSOT catalog actions (31 outfield + 8 front_cam_celebrations + 22 GK, sharing fast_run)
    expected_active = (
        set(get_actions_for_role("outfield"))
        | set(get_front_cam_celebrations())
        | set(get_actions_for_role("gk"))
    )
    assert len(expected_active) == 60
    assert returned == expected_active


# ---------------------------------------------------------------------------
# Paket 1: P0-Timing-Fixes + _archived-Schutz
# ---------------------------------------------------------------------------


def test_load_action_switch_duration_matches_all_trimmed_actions() -> None:
    """load_action_switch_duration computes (frame_end - frame_start + 1) / fps via SSOT get_action_metadata."""
    from engine.pipeline.resolvers.open_play.timing import load_action_switch_duration, load_open_play_timing

    expected = {
        "disappointed": 0.767,       # 48..70 @ 30fps (23f)
        "raise_arms": 1.967,         # 32..90 @ 30fps (59f)
        "wall_jump": 1.133,          # 4..37 @ 30fps (34f)
        "pass_l": 1.067,             # 8..39 @ 30fps (32f)
        "pass_r": 1.067,             # 8..39 @ 30fps (32f)
        "roll_to_sit_left": 1.7,     # 35..85 @ 30fps (51f)
        "roll_to_sit_right": 1.7,    # 35..85 @ 30fps (51f)
        "fakeshoot_l": 1.333,        # 1..40 @ 30fps (40f)
        "fakeshoot_r": 1.333,        # 1..40 @ 30fps (40f)
        "header": 1.167,             # 1..35 @ 30fps (35f)
        "turn_to_run_l": 1.0,        # chain_at_frame=30
        "turn_to_run_r": 1.0,        # chain_at_frame=30
        "fast_turn_180": 0.7,        # chain_at_frame=21
    }
    for action_id, exp_dur in expected.items():
        actual = load_action_switch_duration(PROJECT_ROOT, action_id, default_dur=-1.0)
        assert actual == pytest.approx(exp_dur, abs=0.002), f"{action_id}: expected {exp_dur}, got {actual}"

    # Fallback & JSON timing config align header contact frame with SSOT header.json (20)
    timing_cfg = load_open_play_timing(PROJECT_ROOT)
    assert timing_cfg["striker"]["finish_contact_frames"]["header"] == 20


def test_resolve_action_path_excludes_archived_by_default() -> None:
    """resolve_action_path excludes _archived/ by default and resolves active actions cleanly."""
    from engine.pipeline.core.common import resolve_action_path

    actions_dir = PROJECT_ROOT / "config" / "actions"

    for archived_id in ("bind_run_to_idle", "bind_ground_to_run", "gk_falling", "bind_gk_idle_to_ball"):
        p_default = resolve_action_path(actions_dir, archived_id)
        assert "_archived" not in p_default.parts
        assert not p_default.exists()

        p_opt_in = resolve_action_path(actions_dir, archived_id, include_archived=True)
        assert "_archived" in p_opt_in.parts
        assert p_opt_in.is_file()

    # Active actions & free_kick alias still resolve cleanly
    assert resolve_action_path(actions_dir, "header").is_file()
    assert resolve_action_path(actions_dir, "raise_arms").is_file()
    assert resolve_action_path(actions_dir, "free_kick").name == "free_kick_r.json"


def test_export_playbook_to_colab_blocks_archived_and_reverse_alias(tmp_path: Path) -> None:
    """export_playbook_to_colab rejects reverse aliases and archived actions with HTTP 400 before writing."""
    from fastapi import HTTPException
    import api.main as api_main

    for bad_action, expected_token in (
        ("bind_run_to_idle", "bind_idle_to_run"),
        ("bind_ground_to_run", "archiviert"),
        ("gk_falling", "archiviert"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                api_main.export_playbook_to_colab(
                    {
                        "playbook_type": "prerender",
                        "club_id": "bayern_muenchen",
                        "player_ids": ["upamecano"],
                        "action_ids": [bad_action],
                        "target_dir": str(tmp_path),
                    }
                )
            )
        assert exc_info.value.status_code == 400
        assert expected_token in str(exc_info.value.detail)
        assert not (tmp_path / "actions" / f"{bad_action}.json").exists()


def test_freeze_frame_resolver_raise_arms_uses_ssot_start_frame_ge_32() -> None:
    """freeze_frame_resolver no longer emits hardcoded start_frame=28; downstream resolves raise_arms at frame_start=32."""
    from engine.pipeline.core.action_library import get_action_render_trim
    from engine.pipeline.timeline_to_composite import _build_inline_sequence

    src = (PROJECT_ROOT / "engine" / "pipeline" / "resolvers" / "freeze_frame_resolver.py").read_text(encoding="utf-8")
    assert 'start_frame"] = 28' not in src

    trim_start, trim_end = get_action_render_trim("raise_arms", project_root=PROJECT_ROOT)
    assert trim_start == 32
    assert trim_end == 90

    # When start_frame is omitted on a raise_arms step, downstream sequence/segment resolves frame_start=32 (>= 32)
    seq = _build_inline_sequence(
        {"actions": [{"action_id": "raise_arms", "duration_sec": 1.5, "view": "CAM_front"}]},
        PROJECT_ROOT / "config" / "actions",
    )
    assert len(seq) == 1
    assert seq[0].get("start_frame") is None
    eff_start = int(seq[0]["action_cfg"]["timing"]["frame_start"])
    assert eff_start >= 32


def test_penalty_timeline_header_rebound_uses_ssot_contact_timing() -> None:
    """penalty_timeline computes header rebound contact timing dynamically from SSOT header.json (contact_frame=20)."""
    from engine.pipeline.core.action_library import get_action_metadata
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    hdr_t = get_action_metadata("header", project_root=PROJECT_ROOT)["timing"]
    assert (hdr_t["frame_start"], hdr_t["frame_end"], hdr_t["contact_frame"]) == (1, 35, 20)
    expected_contact_sec = round((hdr_t["contact_frame"] - hdr_t["frame_start"]) / float(hdr_t["fps"]), 3)
    expected_dur = round((hdr_t["frame_end"] - hdr_t["frame_start"] + 1) / float(hdr_t["fps"]), 3)

    pb_dict = {
        "playbook_type": "penalty",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "is_goal": False,
        "gk_behavior": "block",
        "block_direction": "ins_feld",
        "has_followup": True,
        "followup_action": "header",
        "followup_actor": "shooter",
        "view": "front_view",
        "cast": {"shooter": "kane", "gk": "backhaus"},
    }
    tl = generate_timeline_from_playbook(pb_dict)
    shooter = next(e for e in tl["entities"] if e.get("entity_id") == "player_shooter")
    hdr_steps = [a for a in shooter["actions"] if a.get("action_id") == "header"]
    assert hdr_steps, f"Expected header rebound step on shooter, got {[a.get('action_id') for a in shooter['actions']]}"
    assert hdr_steps[0]["duration_sec"] == pytest.approx(expected_dur, abs=0.01)

    # Verify rebound ball arrives at header contact (~expected_contact_sec = 0.633s after header starts, not legacy 1.0s)
    t_hdr_start = sum(
        float(a.get("duration_sec", 0.0))
        for a in shooter["actions"][: shooter["actions"].index(hdr_steps[0])]
    )
    ball_prop = next(p for p in tl.get("props", []) if p.get("prop_entity_id") == "ball")
    flight = next(m for m in ball_prop["mode_timeline"] if m.get("prop_mode_id") == "ball_flight")
    t_flight_start = float(flight["t_start"])
    pos_keys = flight["anim"]["pos"]
    # Find the header strike inflection (where ball ground_y stops moving away from goal and heads back toward goal)
    t_reb_contact = None
    for prev_k, cur_k, next_k in zip(pos_keys, pos_keys[1:], pos_keys[2:]):
        if float(cur_k["ground_y"]) > float(prev_k["ground_y"]) and float(next_k["ground_y"]) < float(cur_k["ground_y"]):
            t_reb_contact = t_flight_start + float(cur_k["t"])
            break
    assert t_reb_contact is not None, "Expected rebound header contact inflection in ball_flight pos keys"
    assert (t_reb_contact - t_hdr_start) == pytest.approx(expected_contact_sec, abs=0.04)


def test_ambient_actors_header_challenger_no_start_frame_4() -> None:
    """ambient_actors derives aerial challenger header timing from SSOT header.json and has no start_frame=4."""
    src = (PROJECT_ROOT / "engine" / "pipeline" / "resolvers" / "ambient_actors.py").read_text(encoding="utf-8")
    assert "start_frame=4" not in src
    assert "t_hdr_ref - 0.82" not in src


# ---------------------------------------------------------------------------
# Paket 2: P1 — 1-Cam-Celebrations, UI-Zahlen, Prerender & Audit-SSOT
# ---------------------------------------------------------------------------


def test_audit_player_action_library_counts_and_single_cam_celebrations(tmp_path: Path) -> None:
    """
    audit_player_action_library knows 38 outfield actions (31 8-view + 7 front_cam_celebrations)
    and 22 GK actions, and requires ONLY CAM_front for silly_jump_celebrate (never 8 cams).
    """
    import shutil
    from engine.pipeline.core.action_library import (
        audit_player_action_library,
        get_action_render_trim,
    )

    mock_root = tmp_path / "proj"
    (mock_root / "config" / "engine").mkdir(parents=True)
    shutil.copy2(
        PROJECT_ROOT / "config" / "engine" / "action_library.json",
        mock_root / "config" / "engine" / "action_library.json",
    )
    (mock_root / "config" / "actions" / "celebration").mkdir(parents=True)
    shutil.copy2(
        PROJECT_ROOT / "config" / "actions" / "celebration" / "silly_jump_celebrate.json",
        mock_root / "config" / "actions" / "celebration" / "silly_jump_celebrate.json",
    )
    (mock_root / "config" / "actions" / "passive").mkdir(parents=True)
    shutil.copy2(
        PROJECT_ROOT / "config" / "actions" / "passive" / "idle.json",
        mock_root / "config" / "actions" / "passive" / "idle.json",
    )

    p_dir = mock_root / "config" / "players" / "fc_test"
    p_dir.mkdir(parents=True)
    (p_dir / "striker.json").write_text(
        json.dumps({"player_id": "striker", "club_id": "fc_test", "kit_id": "home", "role": "outfield"}),
        encoding="utf-8",
    )
    (p_dir / "keeper.json").write_text(
        json.dumps({"player_id": "keeper", "club_id": "fc_test", "kit_id": "gk_home", "role": "gk"}),
        encoding="utf-8",
    )

    audit_out = audit_player_action_library(
        club="fc_test",
        kit="home",
        player_id="striker",
        role="outfield",
        project_root=mock_root,
        face_mode="stylized",
        strict_kit=True,
    )
    assert audit_out["total_actions"] == 39
    for celeb in get_front_cam_celebrations():
        assert celeb in audit_out["action_details"]
        assert audit_out["action_details"][celeb]["missing_cameras"] == ["CAM_front"]
    assert len(audit_out["action_details"]["idle"]["missing_cameras"]) == 8

    # Render ONLY CAM_front for silly_jump_celebrate -> must become 'ready' even in full 8-cam audit!
    f_start, f_end = get_action_render_trim("silly_jump_celebrate", project_root=mock_root)
    sj_cam_dir = (
        mock_root
        / "assets"
        / "actions_stylized"
        / "fc_test"
        / "home"
        / "striker"
        / "silly_jump_celebrate"
        / "CAM_front"
    )
    for fn in range(f_start, f_end + 1):
        _write_fake_webp(sj_cam_dir / f"{fn:04d}.webp")

    audit_after = audit_player_action_library(
        club="fc_test",
        kit="home",
        player_id="striker",
        role="outfield",
        project_root=mock_root,
        face_mode="stylized",
        strict_kit=True,
    )
    assert "silly_jump_celebrate" in audit_after["ready_actions"]
    sj_info = audit_after["action_details"]["silly_jump_celebrate"]
    assert sj_info["status"] == "ready"
    assert sj_info["ready_cameras"] == ["CAM_front"]
    assert sj_info["missing_cameras"] == []
    assert sj_info["frames_to_render"] == 0

    audit_gk = audit_player_action_library(
        club="fc_test",
        kit="gk_home",
        player_id="keeper",
        role="gk",
        project_root=mock_root,
        face_mode="stylized",
        strict_kit=True,
    )
    assert audit_gk["total_actions"] == 22
    for celeb in get_front_cam_celebrations():
        assert celeb not in audit_gk["action_details"]


def test_prerender_endpoint_and_pipeline_enforce_front_cam_only_for_celebrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    POST /api/v1/prerender and run_prerender_pipeline include the 7 front_cam_celebrations for outfield
    (excluding preview_pose, _archived, reverse aliases) and emit views_by_action=['CAM_front'] only.
    """
    from fastapi import BackgroundTasks
    import api.main as api_main

    all_8_views = [
        "CAM_front",
        "CAM_back",
        "CAM_side_left",
        "CAM_side_right",
        "CAM_front_left",
        "CAM_front_right",
        "CAM_back_left",
        "CAM_back_right",
    ]
    jobs_root = tmp_path / "jobs"
    fake_paths_cfg = {
        "project_root": str(PROJECT_ROOT),
        "jobs_root": str(jobs_root),
        "blender_exe": "FAKE_BLENDER_NO_RUN",
        "blend_files": {"action": "player.blend"},
        "engine_run_py": str(PROJECT_ROOT / "engine" / "run_job.py"),
        "scene_map_json": str(PROJECT_ROOT / "config" / "scene_map.json"),
    }

    captured_job_files: List[Path] = []

    async def _fake_run_and_stream(cmd, job_id, step_name, track_id=None, log_file=None, face_mode=None):
        if "--job" in cmd:
            captured_job_files.append(Path(cmd[cmd.index("--job") + 1]))

    monkeypatch.setattr(api_main, "load_paths_config", lambda *a, **kw: fake_paths_cfg)
    monkeypatch.setattr(api_main, "run_and_stream", _fake_run_and_stream)
    monkeypatch.setattr(api_main, "JOB_STORE", {})

    import pipeline.physics.player_physics as pp

    def _fake_load_player_config(pid: str):
        if pid == "keeper_mock":
            return {"player_id": pid, "club_id": "fc_test", "role": "gk", "kit_id": "gk_home"}
        return {"player_id": pid, "club_id": "fc_test", "role": "outfield", "kit_id": "home"}

    monkeypatch.setattr(pp, "load_player_config", _fake_load_player_config)

    bg = BackgroundTasks()
    resp = asyncio.run(
        api_main.batch_prerender(
            {
                "player_ids": ["striker_mock", "keeper_mock"],
                "action_ids": [
                    "idle",
                    "silly_jump_celebrate",
                    "celebrate_salute",
                    "preview_pose",
                    "bind_run_to_idle",
                    "celebrate",
                    "gk_idle",
                ],
                "views": all_8_views,
                "club_id": "fc_test",
                "kit_type": "home",
                "delta": False,
                "face_mode": "stylized",
            },
            bg,
        )
    )
    assert resp["status"] == "processing"
    assert resp["player_jobs"]["striker_mock"] == ["idle", "silly_jump_celebrate", "celebrate_salute"]
    assert resp["player_jobs"]["keeper_mock"] == ["gk_idle"]
    assert resp["views_by_action"]["silly_jump_celebrate"] == ["CAM_front"]
    assert resp["views_by_action"]["celebrate_salute"] == ["CAM_front"]
    assert resp["views_by_action"]["idle"] == all_8_views
    assert resp["views_by_action"]["gk_idle"] == all_8_views

    # Execute pipeline with mocked Blender runner and inspect generated batch JSONs
    job_id = "test_prerender_1cam"
    asyncio.run(
        api_main.run_prerender_pipeline(
            job_id,
            {
                "striker_mock": ["idle", *get_front_cam_celebrations(), "preview_pose", "bind_run_to_idle", "celebrate"],
                "keeper_mock": ["gk_idle", "silly_jump_celebrate"],
            },
            all_8_views,
            club_id="fc_test",
            kit_type="home",
            is_force=False,
            face_mode="stylized",
        )
    )
    assert len(captured_job_files) == 2
    by_player = {}
    for jf in captured_job_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        by_player[data["player_id"]] = data

    striker_job = by_player["striker_mock"]
    assert striker_job["action_ids"] == ["idle", *get_front_cam_celebrations()]
    assert striker_job["views_by_action"]["idle"] == all_8_views
    for celeb in get_front_cam_celebrations():
        assert striker_job["views_by_action"][celeb] == ["CAM_front"]

    keeper_job = by_player["keeper_mock"]
    assert keeper_job["action_ids"] == ["gk_idle"]
    assert keeper_job["views_by_action"] == {"gk_idle": all_8_views}


def test_celebration_ssot_across_director_overrides_batch_closeup_and_ui(tmp_path: Path) -> None:
    """
    director_overrides, render_celebrations_batch, celebration_closeup, and UI all share
    the exact 7 active front_cam_celebrations without duplicates or archived 'celebrate'.
    """
    from pydantic import ValidationError
    from engine.pipeline.core.action_library import clear_rendered_action_cache
    from engine.pipeline.core.celebration_closeup import (
        CELEBRATION_CLOSEUP_POOL,
        NEW_CELEBRATION_ACTIONS,
    )
    from engine.pipeline.core.director_overrides import (
        DirectorOverrideRequest,
        VALID_CELEBRATION_STYLES,
    )
    from scripts.render_celebrations_batch import CELEBRATION_ACTIONS, _is_cached

    expected_8 = get_front_cam_celebrations()
    assert len(expected_8) == 8
    assert "silly_jump_celebrate" in expected_8
    assert "celebrate_signature_siuu" in expected_8
    assert "celebrate" not in expected_8

    # 1. director_overrides
    assert VALID_CELEBRATION_STYLES == ("auto", *expected_8, "raise_arms")
    assert len(VALID_CELEBRATION_STYLES) == len(set(VALID_CELEBRATION_STYLES))
    assert "celebrate" not in VALID_CELEBRATION_STYLES
    for style in VALID_CELEBRATION_STYLES:
        req = DirectorOverrideRequest(celebration_style=style)
        assert req.celebration_style == style
    with pytest.raises(ValidationError):
        DirectorOverrideRequest(celebration_style="celebrate")

    # 2. render_celebrations_batch
    assert CELEBRATION_ACTIONS == expected_8
    assert len(CELEBRATION_ACTIONS) == len(set(CELEBRATION_ACTIONS))
    assert "celebrate" not in CELEBRATION_ACTIONS

    clear_rendered_action_cache()
    assert _is_cached("fc_test", "home", "striker", "silly_jump_celebrate", project_root=tmp_path) is False
    _write_fake_webp(
        tmp_path
        / "assets"
        / "actions_stylized"
        / "fc_test"
        / "home"
        / "striker"
        / "silly_jump_celebrate"
        / "CAM_front"
        / "0001.webp"
    )
    clear_rendered_action_cache()
    assert _is_cached("fc_test", "home", "striker", "silly_jump_celebrate", project_root=tmp_path) is True

    # 3. celebration_closeup (celebrate_sweet [2 frames] intentionally excluded from closeup pool; siuu is pool-enabled)
    expected_pool_new = tuple(a for a in expected_8 if a != "celebrate_sweet")
    assert "celebrate_signature_siuu" in expected_pool_new
    assert NEW_CELEBRATION_ACTIONS == expected_pool_new
    assert CELEBRATION_CLOSEUP_POOL == (*expected_pool_new, "raise_arms")
    assert len(CELEBRATION_CLOSEUP_POOL) == len(set(CELEBRATION_CLOSEUP_POOL))
    assert "celebrate" not in CELEBRATION_CLOSEUP_POOL

    # 4. UI counts & Watcher Szenen-Setup contract (Celebration/Audio live solely in Studio)
    live_ui_js = (PROJECT_ROOT / "api" / "static" / "live_watcher_ui.js").read_text(encoding="utf-8")
    assert "Szenen-Setup" in live_ui_js
    assert "5-Regler-Pult" not in live_ui_js
    assert "Stumme Vorschau" not in live_ui_js
    assert "Final mit Audio" not in live_ui_js

    index_html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert "GK - 20 Actions" not in index_html
    assert "Outfield - 41 Actions" not in index_html
    assert "je max. 41 Actions" not in index_html
    assert "je max. 20 Actions" not in index_html


# ---------------------------------------------------------------------------
# P2/P3: timing.py SSOT, project_action_anchors guards & webp_async_encoder env
# ---------------------------------------------------------------------------

def test_open_play_timing_ssot_face_mode_and_no_archived_spin(tmp_path: Path, monkeypatch):
    from engine.pipeline.resolvers.open_play import timing as op_timing

    monkeypatch.delenv("OVERTURBO_FACE_MODE", raising=False)

    # 1. No archived spin_to_l / spin_to_r left in timing.py
    timing_src = Path(op_timing.__file__).read_text(encoding="utf-8")
    assert "spin_to_l" not in timing_src
    assert "spin_to_r" not in timing_src

    # 2. Stylized default vs explicit face_mode='photo' in resolve_available_action_view
    _write_fake_webp(
        tmp_path / "assets" / "actions_stylized" / "fc_test" / "home" / "p1" / "pass_r" / "CAM_back" / "0001.webp"
    )
    _write_fake_webp(
        tmp_path / "assets" / "actions" / "fc_test" / "home" / "p1" / "pass_l" / "CAM_back" / "0001.webp"
    )

    act_styl, view_styl = op_timing.resolve_available_action_view(tmp_path, "p1", "pass_r", "CAM_back")
    assert (act_styl, view_styl) == ("pass_r", "CAM_back")

    # Under photo mode, pass_r is absent -> mirrors cleanly to pass_l in CAM_back
    act_photo, view_photo = op_timing.resolve_available_action_view(
        tmp_path, "p1", "pass_r", "CAM_back", face_mode="photo"
    )
    assert (act_photo, view_photo) == ("pass_l", "CAM_back")

    # 3. load_action_contact_timing ignores _archived actions and reads .webp frame_start in stylized
    archived_sec, archived_anc = op_timing.load_action_contact_timing(
        PROJECT_ROOT, "p1", "bind_ground_to_run", "CAM_back"
    )
    assert archived_sec == 0.5
    assert archived_anc == {}


def test_project_action_anchors_excludes_archived_and_preview_pose():
    from engine.pipeline.core.action_library import NON_SELECTABLE_UI_ACTIONS, get_archived_action_ids
    from engine.scripts.project_action_anchors import ACTIONS_DIR, resolve_action_files

    all_files = resolve_action_files()
    assert len(all_files) > 0
    archived_ids = get_archived_action_ids(PROJECT_ROOT)
    for p in all_files:
        rel_parts = p.relative_to(ACTIONS_DIR).parts
        assert "_archived" not in rel_parts, f"Archived file leaked into scan: {p}"
        assert p.stem not in NON_SELECTABLE_UI_ACTIONS, f"Non-selectable action leaked: {p}"
        assert p.stem not in archived_ids, f"Archived action ID leaked: {p}"

    with pytest.raises(ValueError):
        resolve_action_files(action_id="bind_ground_to_run")
    with pytest.raises(ValueError):
        resolve_action_files(action_id="bind_run_to_idle")
    with pytest.raises(ValueError):
        resolve_action_files(category="_archived")


def test_webp_async_encoder_strips_blender_python_env_and_loads_pil(monkeypatch):
    import subprocess
    from engine.blender_core.webp_async_encoder import AsyncWebPEncoder

    monkeypatch.setenv("PYTHONHOME", r"C:\nonexistent_blender_python_home")
    monkeypatch.setenv("PYTHONPATH", r"C:\nonexistent_blender_scripts;C:\nonexistent_blender_site")

    captured_env: dict[str, str] = {}
    real_popen = subprocess.Popen

    def _spy_popen(*args, **kwargs):
        captured_env.clear()
        captured_env.update(kwargs.get("env") or {})
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _spy_popen)

    with AsyncWebPEncoder(python_exe=sys.executable) as enc:
        assert enc.is_running
        assert enc.flush() == 0

    assert "PYTHONHOME" not in captured_env
    assert "PYTHONPATH" not in captured_env
    assert captured_env.get("PYTHONIOENCODING") == "utf-8"


def test_player_segments_stylized_no_photo_fallback_and_dribble_turn_webp_discovery(tmp_path: Path):
    """In stylized mode, player_segments must never fall back to Photo assets/actions, and dribble_and_turn must discover .webp frames."""
    from engine.pipeline.core.player_segments import build_player_layers
    from engine.pipeline.resolvers.open_play.dribble_and_turn import resolve_turn_transition

    # Photo-only pass_r sprite vs Stylized idle sprite
    photo_pass = tmp_path / "assets" / "actions" / "club_a" / "home" / "p1" / "pass_r" / "CAM_front"
    photo_pass.mkdir(parents=True)
    (photo_pass / "0001.png").write_bytes(b"png")

    styl_idle = tmp_path / "assets" / "actions_stylized" / "club_a" / "home" / "p1" / "idle" / "CAM_front"
    styl_idle.mkdir(parents=True)
    (styl_idle / "0001.webp").write_bytes(b"webp")

    entity = {
        "entity_id": "player_p1",
        "player_id": "p1",
        "club_id": "club_a",
        "kit_id": "home",
        "view": "CAM_front",
    }
    seq = [{
        "action_id": "pass_r",
        "view": "CAM_front",
        "duration_sec": 0.5,
        "action_cfg": {"timing": {"frame_start": 1, "frame_end": 15, "fps": 30}},
    }]
    layers, _segs = build_player_layers(
        entity=entity,
        sequence=seq,
        initial_pos=(1000.0, 800.0),
        anchors={},
        bg_ctx={"view_id": "front_view", "fps": 30, "canvas": {"w": 2560, "h": 1440}},
        action_out_dir=tmp_path / "assets" / "actions_stylized",
    )
    assert len(layers) == 1
    pat = str(layers[0].get("src", {}).get("pattern") or layers[0].get("png") or "").replace("\\", "/")
    assert "/assets/actions_stylized/" in pat, f"Stylized mode leaked into Photo assets/actions: {pat}"
    assert "/idle/" in pat, f"Expected stylized idle safeguard, got: {pat}"

    # dribble_and_turn discovers .webp turn frames in actions_stylized (24 frames -> end_frame=24, not fallback 30)
    styl_turn = tmp_path / "assets" / "actions_stylized" / "club_a" / "home" / "p1" / "turn_to_run_r" / "CAM_back"
    styl_turn.mkdir(parents=True)
    for fi in range(1, 25):
        (styl_turn / f"{fi:04d}.webp").write_bytes(b"webp")

    act, vw, sf, ef, _dur = resolve_turn_transition(
        project_root=tmp_path,
        actor="p1",
        from_view="CAM_back",
        to_view="CAM_side_right",
        dx=60.0,
        dy=0.0,
        face_mode="stylized",
    )
    assert act == "turn_to_run_r"
    assert vw == "CAM_back"
    assert ef == 24, f"Expected end_frame=24 from .webp stems in actions_stylized, got {ef}"


def test_no_hardcoded_raw_assets_actions_paths_in_pipeline():
    """Guardrail: no new hardcoded filesystem path joins to raw 'assets'/'actions' in engine/pipeline/."""
    import re

    allowlist = {
        "engine/pipeline/core/player_segments.py",   # Photo-legacy branch gated by `if _is_stylized_step`
        "engine/pipeline/resolvers/ui_resolver.py",  # Legacy 5th portrait fallback
        "engine/pipeline/core/action_optimizer.py",  # Offline batch optimizer helper
        "engine/pipeline/core/matchday_ssot.py",     # Stylized-specific Core-15 cache scanner
    }
    path_join_re = re.compile(
        r'''(?:/\s*["']assets["']\s*/\s*["']actions["']|Path\([^)]*["']assets["']\s*,\s*["']actions["']|os\.path\.join\([^)]*["']assets["']\s*,\s*["']actions["'])'''
    )
    violations: list[str] = []
    for py_file in sorted((PROJECT_ROOT / "engine" / "pipeline").rglob("*.py")):
        rel = py_file.relative_to(PROJECT_ROOT).as_posix()
        if rel in allowlist:
            continue
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if path_join_re.search(line):
                violations.append(f"{rel}:{lineno}: {stripped}")
    assert not violations, "Hardcoded raw assets/actions path joins found in engine/pipeline/:\n" + "\n".join(violations)


def test_siuu_subrange_timing_guard_allows_frame2_to_75_in_blend_1_to_75():
    """celebrate_signature_siuu sets timing.allow_subrange=True so blend=[1, 75] -> json=[2, 75] passes."""
    from types import SimpleNamespace
    from engine.commands.cmd_action import _validate_action_timing_guard

    siuu_json = PROJECT_ROOT / "config" / "actions" / "celebration" / "celebrate_signature_siuu.json"
    cfg = json.loads(siuu_json.read_text(encoding="utf-8-sig"))
    timing = cfg["timing"]
    assert timing["frame_start"] == 2
    assert timing["frame_end"] == 75
    assert timing["frame_end"] - timing["frame_start"] + 1 == 74
    assert timing.get("allow_subrange") is True

    fake_act = SimpleNamespace(frame_range=(1.0, 75.0))
    fake_scene = SimpleNamespace(render=SimpleNamespace(fps=30, fps_base=1.0))

    # Passes with allow_subrange=True
    _validate_action_timing_guard(
        fake_act, "celebrate_sii", timing["frame_start"], timing["frame_end"], timing["fps"],
        scene=fake_scene, allow_subrange=bool(timing["allow_subrange"]),
    )
    # Still fails fast if allow_subrange=False
    with pytest.raises(RuntimeError, match="frame_range Mismatch"):
        _validate_action_timing_guard(
            fake_act, "celebrate_sii", timing["frame_start"], timing["frame_end"], timing["fps"],
            scene=fake_scene, allow_subrange=False,
        )



