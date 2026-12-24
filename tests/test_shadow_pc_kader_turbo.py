# -*- coding: utf-8 -*-
"""
Unit tests for Pfad A ("Shadow-PC & Kader-Turbo") + Stadion-Master-Plate-Caching:
1. Single-Session Player Batching (`cmd_action.py`) & Delta-Cache-Respekt (`api/main.py`)
2. Portable `face_sha256` Content-Hash with Legacy `face_mtime` Fallback (`command_utils.py` & `action_library.py`)
3. Zero `"C:/overturbo"` Hardcodings & Portable `path_resolver.py`
4. Stadion-Master-Plate Caching, Reuse, Invalidation & MP4 Fallback (`worker_composite_layers.py`)
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi import BackgroundTasks
from PIL import Image

from config.path_resolver import REPO_ROOT, resolve_paths
from engine.commands import cmd_action, command_utils
from engine.commands.command_utils import CacheValidator, compute_file_sha256_short, metadata_matches
from engine.pipeline.core.action_library import audit_player_action_library, compute_face_sha256
from engine.worker_composite_layers import build as build_composite


def _write_valid_webp(path: Path, color=(20, 120, 60, 255), size=(32, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", size, color)
    img.save(path, format="WEBP")


def _write_face_png(path: Path, color=(210, 150, 120, 255), size=(64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", size, color)
    img.save(path, format="PNG")


# ==============================================================================
# 1. SINGLE-SESSION PLAYER BATCHING (`cmd_action.py`) & DELTA SKIP
# ==============================================================================


def test_cmd_action_single_session_batching_and_delta_skip(tmp_path: Path, monkeypatch):
    assets_root = tmp_path / "assets"
    actions_output_dir = assets_root / "actions"
    players_dir = tmp_path / "config" / "players"
    clubs_dir = tmp_path / "config" / "clubs"
    actions_dir = tmp_path / "config" / "actions"

    for d in (assets_root, actions_output_dir, players_dir, clubs_dir, actions_dir):
        d.mkdir(parents=True, exist_ok=True)

    face_rel = "assets/faces/ducksch_face.png"
    face_abs = tmp_path / face_rel
    _write_face_png(face_abs)
    expected_sha = compute_file_sha256_short(face_abs)
    assert len(expected_sha) == 12

    player_cfg = {
        "player_id": "ducksch",
        "club_id": "fc_shadow_test",
        "kit_id": "home",
        "face_mode": "photo",
        "role": "outfield",
        "number": 7,
        "face_texture": face_rel,
        "hair": {"type": "short_01", "tint_hex": "#332211"},
        "skin": {"tint_hex": "#D18A74"},
        "shoes": {"tint_hex": "#111111"},
        "gloves": {"tint_hex": "#D18A74"},
    }
    (players_dir / "ducksch.json").write_text(json.dumps(player_cfg), encoding="utf-8")

    club_cfg = {
        "club_id": "fc_shadow_test",
        "kits": {
            "home": {
                "shirt": "#1D9053",
                "shorts": "#FFFFFF",
                "socks": "#1D9053",
                "numbers_color": "white",
            }
        },
    }
    (clubs_dir / "fc_shadow_test.json").write_text(json.dumps(club_cfg), encoding="utf-8")

    for aid in ("idle", "run_fwd", "pass_r"):
        act_cfg = {
            "action_id": aid,
            "blender_action": f"ACT_{aid}",
            "timing": {"fps": 25, "frame_start": 1, "frame_end": 3},
        }
        (actions_dir / f"{aid}.json").write_text(json.dumps(act_cfg), encoding="utf-8")

    # Pre-populate `idle` as already cached (`ready`) across both requested cameras
    cams = ["CAM_front", "CAM_back"]
    idle_out = actions_output_dir / "fc_shadow_test" / "home" / "ducksch" / "idle"
    idle_meta = {
        "action_name": "ACT_idle",
        "fps": 25,
        "frame_start": 1,
        "frame_end": 3,
        "is_captain": False,
        "colors": {
            "shirt": "#1D9053",
            "shorts": "#FFFFFF",
            "socks": "#1D9053",
            "captain_armband": None,
            "skin": "#D18A74",
            "shoes": "#111111",
            "hair": "#332211",
            "gloves": "#D18A74",
            "hands": "#D18A74",
        },
        "face_mode": "photo",
        "face_archetype": "",
        "boot_color": "",
        "kit_pattern": {
            "shirt_pattern": "solid",
            "shirt_secondary": None,
            "sleeve_color": None,
            "trim_color": None,
            "ring_y": 0.62,
            "ring_height": 0.16,
            "ring_back": 0.0,
            "stripe_scale": 6.0,
            "back_number_patch": 1.0,
            "shorts_trim": None,
            "shorts_pattern": 0.0,
            "socks_trim": None,
            "socks_pattern": 0.0,
        },
        "face_texture": face_rel,
        "face_sha256": expected_sha,
        "face_mtime": 12345.0,  # Intentionally drifted mtime to prove SHA-256 wins!
        "hair_type": "short_01",
    }
    idle_out.mkdir(parents=True, exist_ok=True)
    (idle_out / "cache_metadata.json").write_text(json.dumps(idle_meta), encoding="utf-8")
    for cam in cams:
        cam_dir = idle_out / cam
        cam_dir.mkdir(parents=True, exist_ok=True)
        (cam_dir / "cache_metadata.json").write_text(json.dumps(idle_meta), encoding="utf-8")
        for f_idx in range(1, 4):
            _write_valid_webp(cam_dir / f"{f_idx:04d}.webp")

    paths_cfg = {
        "project_root": str(tmp_path),
        "assets_root": str(assets_root),
        "actions_output_dir": str(actions_output_dir),
        "players_dir": str(players_dir),
        "clubs_dir": str(clubs_dir),
        "actions_dir": str(actions_dir),
    }
    scene_cfg = {"cameras": cams, "materials": {}}
    job_cfg = {
        "player_id": "ducksch",
        "club_id": "fc_shadow_test",
        "kit_id": "home",
        "action_ids": ["idle", "run_fwd", "pass_r"],
        "views": cams,
        "face_mode": "photo",
        "force": False,
        "image_format": "webp",
    }

    paths_path = tmp_path / "paths.json"
    scene_path = tmp_path / "scene.json"
    job_path = tmp_path / "job_batch.json"
    paths_path.write_text(json.dumps(paths_cfg), encoding="utf-8")
    scene_path.write_text(json.dumps(scene_cfg), encoding="utf-8")
    job_path.write_text(json.dumps(job_cfg), encoding="utf-8")

    face_calls: List[str] = []
    shirt_color_calls: List[str] = []
    applied_actions: List[str] = []
    rendered_batches: List[str] = []

    monkeypatch.setattr(cmd_action, "bpy", None)
    monkeypatch.setattr(
        cmd_action,
        "apply_face",
        lambda **kwargs: face_calls.append(kwargs["player_id"]),
    )
    monkeypatch.setattr(cmd_action, "_find_rig", lambda rig_name=None: "DUMMY_RIG")
    monkeypatch.setattr(cmd_action, "_apply_action", lambda rig, act_name: applied_actions.append(act_name))

    def _fake_render_all_cams(cameras, out_dir, out_name, frame_start, frame_end, ext="webp", debug=False):
        rendered_batches.append(out_name)
        written = []
        for cam in cameras:
            cdir = Path(out_dir) / cam
            cdir.mkdir(parents=True, exist_ok=True)
            for fr in range(frame_start, frame_end + 1):
                fp = cdir / f"{fr:04d}.{ext}"
                _write_valid_webp(fp)
                written.append(str(fp))
        return written

    monkeypatch.setattr(cmd_action, "render_frames_all_cams", _fake_render_all_cams)
    monkeypatch.setattr(
        command_utils,
        "apply_material_color",
        lambda s_cfg, mat_name, hex_val, palette=None, debug=False: (
            shirt_color_calls.append(hex_val) if mat_name == "MAT_shirt" else None
        ),
    )
    monkeypatch.setattr(command_utils, "apply_material_image", lambda *a, **kw: None)
    monkeypatch.setattr(command_utils, "configure_gloves_shading", lambda *a, **kw: None)

    num_dir = tmp_path / "assets" / "numbers" / "white"
    num_dir.mkdir(parents=True, exist_ok=True)
    (num_dir / "7.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 120 + b"IEND")
    cmd_action.run(str(job_path), str(paths_path), str(scene_path), debug=False)

    # Assertions:
    # 1. `apply_face` and `MAT_shirt` ran ONCE for the entire multi-action player session!
    assert face_calls == ["ducksch"]
    assert len(shirt_color_calls) == 1
    # 2. `idle` was skipped (already ready + matching face_sha256 despite mtime drift), only 2 actions rendered!
    assert applied_actions == ["ACT_run_fwd", "ACT_pass_r"]
    assert rendered_batches == ["ducksch_run_fwd", "ducksch_pass_r"]
    # 3. `cache_metadata.json` written with `face_sha256` in both action root and camera subfolders
    for aid in ("run_fwd", "pass_r"):
        meta_file = actions_output_dir / "fc_shadow_test" / "home" / "ducksch" / aid / "cache_metadata.json"
        assert meta_file.is_file()
        saved_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        assert saved_meta["face_sha256"] == expected_sha
        for cam in cams:
            cam_meta_file = actions_output_dir / "fc_shadow_test" / "home" / "ducksch" / aid / cam / "cache_metadata.json"
            assert cam_meta_file.is_file()
            assert json.loads(cam_meta_file.read_text(encoding="utf-8"))["face_sha256"] == expected_sha


# ==============================================================================
# 2. API PRERENDER DELTA-RESPEKT & 1-BATCH-PER-PLAYER DISPATCH (`api/main.py`)
# ==============================================================================


def test_api_prerender_delta_never_forces_and_batches_per_player(tmp_path: Path, monkeypatch):
    import api.main as api_main
    import pipeline.core.action_library as act_lib
    import pipeline.physics.player_physics as player_phys

    fake_configs = {
        "ducksch": {"player_id": "ducksch", "club_id": "werder_bremen", "role": "outfield"},
        "zetterer": {"player_id": "zetterer", "club_id": "werder_bremen", "role": "gk"},
    }
    monkeypatch.setattr(player_phys, "load_player_config", lambda pid: fake_configs.get(pid, {}))
    monkeypatch.setattr(
        act_lib,
        "get_actions_for_role",
        lambda role, manifest=None: ["gk_idle", "gk_catch_l"] if role == "gk" else ["idle", "run_fwd", "pass_r"],
    )
    monkeypatch.setattr(
        act_lib,
        "audit_player_action_library",
        lambda **kw: {"to_render_actions": ["run_fwd", "pass_r"], "missing_actions": ["run_fwd", "pass_r"], "stale_actions": []},
    )
    monkeypatch.setattr(
        api_main,
        "load_paths_config",
        lambda _p, **_kw: {
            "project_root": str(tmp_path),
            "jobs_root": str(tmp_path / "jobs"),
            "blender_exe": "blender",
            "blend_files": {"action": "blender/player.blend"},
            "engine_run_py": "engine/run_job.py",
            "scene_map_json": "config/scene_map.json",
        },
    )

    # Case A: delta=True MUST enforce force=False even if caller sent force=True
    bg_delta = BackgroundTasks()
    resp_delta = asyncio.run(
        api_main.batch_prerender(
            {
                "player_ids": ["ducksch"],
                "action_ids": [],
                "views": ["CAM_front"],
                "club_id": "werder_bremen",
                "kit_type": "home",
                "delta": True,
                "force": True,
            },
            bg_delta,
        )
    )
    assert resp_delta["force"] is False
    assert resp_delta["player_jobs"]["ducksch"] == ["run_fwd", "pass_r"]

    # Case B: delta=False defaults to force=False, and honors explicit force=True
    bg_manual_default = BackgroundTasks()
    resp_manual_default = asyncio.run(
        api_main.batch_prerender(
            {
                "player_ids": ["ducksch"],
                "action_ids": ["idle", "run_fwd"],
                "views": ["CAM_front"],
                "club_id": "werder_bremen",
                "kit_type": "home",
                "delta": False,
            },
            bg_manual_default,
        )
    )
    assert resp_manual_default["force"] is False

    bg_manual_force = BackgroundTasks()
    resp_manual_force = asyncio.run(
        api_main.batch_prerender(
            {
                "player_ids": ["ducksch"],
                "action_ids": ["idle"],
                "views": ["CAM_front"],
                "club_id": "werder_bremen",
                "kit_type": "home",
                "delta": False,
                "force": True,
            },
            bg_manual_force,
        )
    )
    assert resp_manual_force["force"] is True

    # Case C: `run_prerender_pipeline` spawns 1 Blender batch call per player (2 players -> 2 calls, NOT 5!)
    spawned_cmds: List[List[str]] = []

    async def _fake_run_and_stream(cmd, job_id, step_name, track_id=None, log_file=None, **_kw):
        spawned_cmds.append(list(cmd))

    monkeypatch.setattr(api_main, "run_and_stream", _fake_run_and_stream)

    asyncio.run(
        api_main.run_prerender_pipeline(
            "job_batch_test",
            {"ducksch": ["idle", "run_fwd", "pass_r"], "zetterer": ["gk_idle", "gk_catch_l"]},
            ["CAM_front", "CAM_back"],
            club_id="werder_bremen",
            kit_type="home",
            is_force=False,
        )
    )

    assert len(spawned_cmds) == 2
    batch_dir = tmp_path / "jobs" / "action" / "generated" / "job_batch_test"
    ducksch_batch = json.loads((batch_dir / "ducksch_batch.json").read_text(encoding="utf-8"))
    zetterer_batch = json.loads((batch_dir / "zetterer_batch.json").read_text(encoding="utf-8"))

    assert ducksch_batch["action_ids"] == ["idle", "run_fwd", "pass_r"]
    assert ducksch_batch["kit_id"] == "home"
    assert ducksch_batch["force"] is False

    assert zetterer_batch["action_ids"] == ["gk_idle", "gk_catch_l"]
    assert zetterer_batch["kit_id"] == "gk_home"
    assert zetterer_batch["force"] is False


# ==============================================================================
# 3. PORTABLE `face_sha256` & LEGACY `face_mtime` FALLBACK
# ==============================================================================


def test_face_sha256_ignores_mtime_drift_and_supports_legacy_fallback(tmp_path: Path):
    # Setup minimal project root for `audit_player_action_library` and `CacheValidator`
    (tmp_path / "config" / "players").mkdir(parents=True)
    (tmp_path / "config" / "actions").mkdir(parents=True)
    (tmp_path / "config" / "engine").mkdir(parents=True)

    manifest = {
        "version": "1.0.0",
        "default_cameras": ["CAM_front", "CAM_back"],
        "roles": {"outfield": {"actions": ["idle"]}},
    }
    (tmp_path / "config" / "engine" / "action_library.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (tmp_path / "config" / "actions" / "idle.json").write_text(
        json.dumps({"action_id": "idle", "timing": {"fps": 25, "frame_start": 1, "frame_end": 2}}),
        encoding="utf-8",
    )

    face_rel = "assets/faces/stage_face.png"
    face_file = tmp_path / face_rel
    _write_face_png(face_file, color=(200, 140, 110, 255))
    orig_mtime = face_file.stat().st_mtime
    orig_sha = compute_face_sha256(face_file)
    assert orig_sha == compute_file_sha256_short(face_file)

    player_cfg = {
        "player_id": "stage",
        "club_id": "werder_bremen",
        "kit_id": "home",
        "role": "outfield",
        "face_texture": face_rel,
        "hair": {"type": "short_02"},
    }
    (tmp_path / "config" / "players" / "stage.json").write_text(json.dumps(player_cfg), encoding="utf-8")

    act_dir = tmp_path / "assets" / "actions" / "werder_bremen" / "home" / "stage" / "idle"
    cams = ["CAM_front", "CAM_back"]
    for cam in cams:
        for fr in (1, 2):
            _write_valid_webp(act_dir / cam / f"{fr:04d}.webp")

    meta_with_sha = {
        "action_name": "idle",
        "frame_start": 1,
        "frame_end": 2,
        "face_texture": face_rel,
        "face_sha256": orig_sha,
        "face_mtime": orig_mtime,
        "hair_type": "short_02",
    }
    (act_dir / "cache_metadata.json").write_text(json.dumps(meta_with_sha), encoding="utf-8")
    for cam in cams:
        (act_dir / cam / "cache_metadata.json").write_text(json.dumps(meta_with_sha), encoding="utf-8")

    # 1. Touch `face.png` (+7200s mtime shift, e.g. Git clone / ZIP unpack / Shadow PC copy)
    shifted_mtime = orig_mtime + 7200.0
    os.utime(face_file, (shifted_mtime, shifted_mtime))

    audit_after_touch = audit_player_action_library(
        club="werder_bremen",
        kit="home",
        player_id="stage",
        role="outfield",
        project_root=tmp_path,
        face_mode="photo",
    )
    assert audit_after_touch["ready_actions"] == ["idle"]
    assert audit_after_touch["stale_actions"] == []

    validator = CacheValidator(str(act_dir), force=False)
    current_meta_after_touch = {**meta_with_sha, "face_mtime": shifted_mtime}
    assert validator.get_actions_to_render(cams, expected_frames=2, current_metadata=current_meta_after_touch) == []

    # 2. Legacy compatibility: remove `face_sha256` from cached metadata -> falls back to `face_mtime`
    legacy_meta = {k: v for k, v in meta_with_sha.items() if k != "face_sha256"}
    legacy_meta["face_mtime"] = shifted_mtime
    (act_dir / "cache_metadata.json").write_text(json.dumps(legacy_meta), encoding="utf-8")
    for cam in cams:
        (act_dir / cam / "cache_metadata.json").write_text(json.dumps(legacy_meta), encoding="utf-8")

    assert metadata_matches(legacy_meta, current_meta_after_touch) is True
    audit_legacy_ok = audit_player_action_library(
        club="werder_bremen",
        kit="home",
        player_id="stage",
        role="outfield",
        project_root=tmp_path,
        face_mode="photo",
    )
    assert audit_legacy_ok["ready_actions"] == ["idle"]

    # 3. Actual face pixel change -> `face_sha256` changes -> MUST become `stale`!
    (act_dir / "cache_metadata.json").write_text(json.dumps(meta_with_sha), encoding="utf-8")
    for cam in cams:
        (act_dir / cam / "cache_metadata.json").write_text(json.dumps(meta_with_sha), encoding="utf-8")
    _write_face_png(face_file, color=(90, 60, 45, 255))
    new_sha = compute_face_sha256(face_file)
    assert new_sha != orig_sha

    audit_pixel_changed = audit_player_action_library(
        club="werder_bremen",
        kit="home",
        player_id="stage",
        role="outfield",
        project_root=tmp_path,
        face_mode="photo",
    )
    assert audit_pixel_changed["stale_actions"] == ["idle"]
    current_meta_new_face = {**meta_with_sha, "face_sha256": new_sha}
    assert validator.get_actions_to_render(cams, expected_frames=2, current_metadata=current_meta_new_face) == cams


# ==============================================================================
# 4. ZERO `"C:/overturbo"` HARDCODINGS & PORTABLE PATH RESOLVER
# ==============================================================================


def test_zero_hardcoded_overturbo_paths_and_portable_resolver():
    offenders: List[str] = []
    for sub in ("engine", "config"):
        for py_file in (REPO_ROOT / sub).rglob("*.py"):
            content_lower = py_file.read_text(encoding="utf-8", errors="ignore").lower()
            if "c:/overturbo" in content_lower or "c:\\overturbo" in content_lower:
                offenders.append(str(py_file.relative_to(REPO_ROOT)))

    assert offenders == [], f"Found hardcoded C:/overturbo paths in: {offenders}"

    # Verify `paths_config.json` uses relative/portable root and resolves dynamically
    paths_json = json.loads((REPO_ROOT / "config" / "paths_config.json").read_text(encoding="utf-8"))
    assert "overturbo" not in str(paths_json.get("project_root", "")).lower()

    resolved_dot = resolve_paths({"project_root": ".", "directories": {"assets_root": "assets"}})
    assert Path(resolved_dot["project_root"]).resolve() == REPO_ROOT.resolve()
    assert Path(resolved_dot["assets_root"]).resolve() == (REPO_ROOT / "assets").resolve()

    resolved_foreign = resolve_paths(
        {"project_root": "Z:/nonexistent_shadow_pc_mount/overturbo", "directories": {"assets_root": "assets"}}
    )
    assert Path(resolved_foreign["project_root"]).resolve() == REPO_ROOT.resolve()


# ==============================================================================
# 5. STADION-MASTER-PLATE CACHING (`worker_composite_layers.py`)
# ==============================================================================


def test_stadium_master_plate_caching_and_invalidation(tmp_path: Path):
    bg_root = tmp_path / "backgrounds"
    front_dir = bg_root / "front_view"
    front_dir.mkdir(parents=True, exist_ok=True)
    plate_cache = tmp_path / "cache" / "stadium_plates"

    # Layer 1: Opaque blue stands (640x360, scaled up to target canvas)
    Image.new("RGBA", (640, 360), (20, 40, 120, 255)).save(front_dir / "1.png", format="PNG")
    # Layer 2: Bottom-half green pitch overlay with alpha transparency in top half
    layer2 = Image.new("RGBA", (640, 360), (0, 0, 0, 0))
    layer2.paste((40, 140, 50, 255), (0, 180, 640, 360))
    layer2.save(front_dir / "2.png", format="PNG")

    job = {
        "fps": 25,
        "duration_sec": 4.0,
        "out_mp4": str(tmp_path / "out.mp4"),
        "canvas": {"w": 1280, "h": 720},
        "view": "front_view",
        "layers": [],
    }
    paths = {
        "project_root": str(tmp_path),
        "background_assets_dir": str(bg_root),
        "stadium_plate_cache_dir": str(plate_cache),
    }

    # First build -> creates cached master plate PNG
    args1, fg1, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    plates1 = list(plate_cache.glob("front_view_1280x720_*.png"))
    assert len(plates1) == 1
    plate_file_1 = plates1[0]

    with Image.open(plate_file_1) as pim:
        assert pim.size == (1280, 720)
        # Top half retains blue stands, bottom half shows composited green pitch
        assert pim.getpixel((640, 100)) == (20, 40, 120)
        assert pim.getpixel((640, 600)) == (40, 140, 50)

    # Verify FFmpeg input 0 is the master plate directly (no lavfi, no per-frame bg_scaled_ / bg_out_)
    assert "lavfi" not in args1
    assert str(plate_file_1.resolve()) in args1
    assert "[0:v]copy[main]" in fg1
    assert "bg_scaled_" not in fg1
    assert "bg_out_" not in fg1

    # Second build without file changes -> exact cache hit (no rewrite)
    mtime_ns_before = plate_file_1.stat().st_mtime_ns
    time.sleep(0.02)
    args2, fg2, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    assert plate_file_1.stat().st_mtime_ns == mtime_ns_before
    assert args1 == args2
    assert fg1 == fg2

    # Modify `2.png` -> cache invalidates automatically and writes a new hashed plate
    layer2_updated = Image.new("RGBA", (640, 360), (0, 0, 0, 0))
    layer2_updated.paste((55, 165, 65, 255), (0, 180, 640, 360))
    layer2_updated.save(front_dir / "2.png", format="PNG")
    # Ensure stat mtime/size change is visible across filesystems
    new_t = time.time() + 5.0
    os.utime(front_dir / "2.png", (new_t, new_t))

    args3, _, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    plates_after = sorted(plate_cache.glob("front_view_1280x720_*.png"))
    assert len(plates_after) == 2
    newest_plate = [p for p in plates_after if p != plate_file_1][0]
    assert str(newest_plate.resolve()) in args3

    # Add dynamic `.mp4` background -> automatically falls back to `lavfi` + `-stream_loop -1`
    (front_dir / "0_crowd.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    args_mp4, fg_mp4, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    assert "lavfi" in args_mp4
    assert "-stream_loop" in args_mp4
    assert "bg_scaled_" in fg_mp4


# ==============================================================================
# 6. CLUB-SKINNING IN MASTER-PLATE-CACHE, HOMOGRAPHY INVARIANCE & 4S MP4 LOOP
# ==============================================================================


def test_stadium_club_skinning_master_plate_cache_and_job_propagation(tmp_path: Path):
    from engine.pipeline.core.composite_builder import build_composite_job

    bg_root = tmp_path / "backgrounds"
    front_dir = bg_root / "front_view"
    stad_dir = front_dir / "stadium_layers"
    clubs_dir = tmp_path / "config" / "clubs"
    plate_cache = tmp_path / "cache" / "stadium_plates"
    for d in (stad_dir, clubs_dir, plate_cache):
        d.mkdir(parents=True, exist_ok=True)

    # Legacy `1.png` bright magenta sentinel -> MUST be ignored when `stadium_layers/tribune_base.png` exists!
    Image.new("RGBA", (320, 180), (255, 0, 255, 255)).save(front_dir / "1.png", format="PNG")

    # Pitch `2.png`: transparent top half (`y < 90`), grass green bottom half (`y >= 90`)
    pitch_im = Image.new("RGBA", (320, 180), (0, 0, 0, 0))
    pitch_im.paste((48, 138, 52, 255), (0, 90, 320, 180))
    pitch_im.save(front_dir / "2.png", format="PNG")

    # 3D Tribune base (`tribune_base.png`): shaded neutral greyscale stands (`140, 140, 140`)
    Image.new("RGBA", (320, 180), (140, 140, 140, 255)).save(stad_dir / "tribune_base.png", format="PNG")

    # Primary mask covers left stand zone `(0..150, 0..85)`
    mask_prim = Image.new("RGBA", (320, 180), (0, 0, 0, 0))
    mask_prim.paste((235, 235, 235, 255), (0, 0, 150, 85))
    mask_prim.save(stad_dir / "tribune_mask_primary.png", format="PNG")

    # Secondary mask covers right stand zone `(170..320, 0..85)`
    mask_sec = Image.new("RGBA", (320, 180), (0, 0, 0, 0))
    mask_sec.paste((240, 240, 240, 255), (170, 0, 320, 85))
    mask_sec.save(stad_dir / "tribune_mask_secondary.png", format="PNG")

    (clubs_dir / "werder_bremen.json").write_text(
        json.dumps(
            {
                "club_id": "werder_bremen",
                "stadium_colors": {"primary": "#1B7F49", "secondary": "#FFFFFF"},
                "kits": {"home": {"shirt": "#1B7F49", "shorts": "#FFFFFF"}},
            }
        ),
        encoding="utf-8",
    )
    (clubs_dir / "vfb_stuttgart.json").write_text(
        json.dumps(
            {
                "club_id": "vfb_stuttgart",
                "kits": {
                    "home": {"shirt": "#FFFFFF", "shorts": "#FFFFFF", "numbers_color": "black"},
                    "away": {"shirt": "#E30613", "shorts": "#E30613", "numbers_color": "white"},
                },
            }
        ),
        encoding="utf-8",
    )

    paths = {
        "project_root": str(tmp_path),
        "background_assets_dir": str(bg_root),
        "clubs_dir": str(clubs_dir),
        "stadium_plate_cache_dir": str(plate_cache),
    }

    # Verify `build_composite_job` propagates `home_club` & `stadium_mode` from timeline
    tl_werder = {
        "render": {
            "fps": 25,
            "duration_sec": 3.0,
            "match_context": {"home_team": "werder_bremen", "away_team": "vfb_stuttgart"},
            "stadium_mode": "static",
        },
        "world": {"goal_side": "home"},
    }
    bg_ctx = {"view_id": "front_view", "canvas": {"w": 640, "h": 360}, "goal_side": "home"}
    job_werder = build_composite_job(tl_werder, {"out_mp4": str(tmp_path / "werder.mp4")}, bg_ctx, [])
    assert job_werder["home_club"] == "werder_bremen"
    assert job_werder["stadium_mode"] == "static"

    args_w, _, _ = build_composite(job_werder, ffmpeg="ffmpeg", paths=paths)
    werder_plates = list(plate_cache.glob("front_view_werder_bremen_640x360_*.png"))
    assert len(werder_plates) == 1
    assert str(werder_plates[0].resolve()) in args_w

    job_vfb = dict(job_werder, home_club="vfb_stuttgart", out_mp4=str(tmp_path / "vfb.mp4"))
    args_v, _, _ = build_composite(job_vfb, ffmpeg="ffmpeg", paths=paths)
    vfb_plates = list(plate_cache.glob("front_view_vfb_stuttgart_640x360_*.png"))
    assert len(vfb_plates) == 1
    assert str(vfb_plates[0].resolve()) in args_v

    with Image.open(werder_plates[0]) as im_w, Image.open(vfb_plates[0]) as im_v:
        rw, gw, bw = im_w.getpixel((100, 60))   # Primary fan/flag block (Werder Green)
        rv, gv, bv = im_v.getpixel((100, 60))   # Primary fan/flag block (Stuttgart Red via monochrome-home kit fallback!)
        sw_r, sw_g, sw_b = im_w.getpixel((500, 60))  # Secondary block (White)
        pw_r, pw_g, pw_b = im_w.getpixel((320, 280))  # Grass pitch (`y >= 180`)

        assert gw > rw + 40 and gw > bw + 20, f"Expected Werder green primary, got {(rw, gw, bw)}"
        assert rv > gv + 100 and rv > bv + 100, f"Expected Stuttgart red primary, got {(rv, gv, bv)}"
        assert sw_r > 200 and sw_g > 200 and sw_b > 200, f"Expected shaded white secondary, got {(sw_r, sw_g, sw_b)}"
        # Pitch must remain untouched grass green (and legacy magenta `1.png` must never bleed through!)
        assert (pw_r, pw_g, pw_b) == (48, 138, 52)
        assert im_v.getpixel((320, 280)) == (48, 138, 52)
        assert im_w.getpixel((318, 60)) != (255, 0, 255)


def test_pitch_anchors_and_baked_field_blend_layers_invariance():
    anchors_path = REPO_ROOT / "config" / "pitch_anchors.json"
    anchors_data = json.loads(anchors_path.read_text(encoding="utf-8"))

    # Canvas & Homography anchor invariants
    assert anchors_data["front_view"]["canvas"] == {"w": 2560, "h": 1440}
    assert anchors_data["side_view"]["canvas"] == {"w": 2560, "h": 1440}

    fv_anchors = anchors_data["front_view"]["anchors"]
    sv_anchors = anchors_data["side_view"]["anchors"]
    assert fv_anchors["penalty_spot"] == {"x": 1282.5, "y": 780.7}
    assert fv_anchors["goalline_center"] == {"x": 1282.5, "y": 706.5}
    assert len(fv_anchors) >= 13
    assert sv_anchors["penalty_spot"] == {"x": 776.5, "y": 870.0}
    assert sv_anchors["center_spot"] == {"x": 2153.0, "y": 871.0}
    assert len(sv_anchors) >= 6

    # Verify pixel-aligned 2560x1440 RGBA stadium layers baked from `field.blend`
    expected_dirs = [
        REPO_ROOT / "assets" / "backgrounds" / "front_view" / "stadium_layers",
        REPO_ROOT / "assets" / "backgrounds" / "side_view" / "home_side" / "stadium_layers",
        REPO_ROOT / "assets" / "backgrounds" / "side_view" / "away_side" / "stadium_layers",
    ]
    for sdir in expected_dirs:
        assert sdir.is_dir(), f"Missing stadium_layers dir: {sdir}"
        for req_name in ("tribune_base.png", "tribune_mask_primary.png", "tribune_mask_secondary.png"):
            p = sdir / req_name
            assert p.is_file() and p.stat().st_size > 1000, f"Missing or empty baked pass: {p}"
            with Image.open(p) as im:
                assert im.size == (2560, 1440), f"Unexpected size {im.size} for {p}"
                assert im.mode == "RGBA", f"Expected RGBA mode for {p}, got {im.mode}"


def test_stadium_4s_crowd_loop_mp4_generation_and_stream_loop_binding(tmp_path: Path):
    from config.path_resolver import load_paths_config

    real_paths = load_paths_config(REPO_ROOT / "config" / "paths_config.json")
    ffmpeg_bin = real_paths.get("ffmpeg", "ffmpeg")

    bg_root = tmp_path / "backgrounds"
    front_dir = bg_root / "front_view"
    stad_dir = front_dir / "stadium_layers"
    clubs_dir = tmp_path / "config" / "clubs"
    plate_cache = tmp_path / "cache" / "stadium_plates"
    for d in (stad_dir, clubs_dir, plate_cache):
        d.mkdir(parents=True, exist_ok=True)

    pitch_im = Image.new("RGBA", (320, 180), (0, 0, 0, 0))
    pitch_im.paste((42, 132, 48, 255), (0, 96, 320, 180))
    pitch_im.save(front_dir / "2.png", format="PNG")

    Image.new("RGBA", (320, 180), (135, 135, 135, 255)).save(stad_dir / "tribune_base.png", format="PNG")
    for m_name, box in (
        ("tribune_mask_primary.png", (0, 10, 180, 90)),
        ("tribune_mask_secondary.png", (180, 10, 320, 90)),
        ("tribune_mask_crowd.png", (0, 20, 320, 88)),
        ("tribune_mask_flags.png", (60, 25, 120, 75)),
        ("tribune_mask_led.png", (0, 88, 320, 96)),
    ):
        m = Image.new("RGBA", (320, 180), (0, 0, 0, 0))
        m.paste((230, 230, 230, 255), box)
        m.save(stad_dir / m_name, format="PNG")

    (clubs_dir / "werder_bremen.json").write_text(
        json.dumps({"club_id": "werder_bremen", "stadium_colors": {"primary": "#1B7F49", "secondary": "#FFFFFF"}}),
        encoding="utf-8",
    )

    paths = {
        "project_root": str(tmp_path),
        "background_assets_dir": str(bg_root),
        "clubs_dir": str(clubs_dir),
        "stadium_plate_cache_dir": str(plate_cache),
        "video_encoder": "libx264",
    }
    job = {
        "fps": 25,
        "duration_sec": 6.0,
        "out_mp4": str(tmp_path / "match_clip.mp4"),
        "canvas": {"w": 320, "h": 180},
        "view": "front_view",
        "home_club": "werder_bremen",
        "stadium_mode": "loop",
        "video_encoder": "libx264",
        "layers": [],
    }

    args1, fg1, _ = build_composite(job, ffmpeg=ffmpeg_bin, paths=paths)
    loops = list(plate_cache.glob("front_view_werder_bremen_320x180_*_loop4s.mp4"))
    assert len(loops) == 1
    loop_mp4 = loops[0]
    assert loop_mp4.stat().st_size > 1000

    # Must bind via `-stream_loop -1 -i <loop_mp4>` in FFmpeg background filtergraph
    assert "-stream_loop" in args1
    assert str(loop_mp4.resolve()) in args1
    assert "bg_scaled_" in fg1

    # Second call reuses cached 4s `.mp4` loop without rewriting
    mtime_ns = loop_mp4.stat().st_mtime_ns
    time.sleep(0.02)
    args2, fg2, _ = build_composite(job, ffmpeg=ffmpeg_bin, paths=paths)
    assert loop_mp4.stat().st_mtime_ns == mtime_ns
    assert args1 == args2
    assert fg1 == fg2


def test_bundesliga_18_clubs_config_and_aot_prebaked_stadium_lookup(tmp_path: Path):
    from engine.scripts.bake_club_stadiums import list_available_clubs, bake_static_plate
    from engine.worker_composite_layers import find_prebaked_club_stadium_asset

    # 1. Verify all 18 Bundesliga clubs for the 2026/2027 season exist with valid stadium colors
    clubs_dir = REPO_ROOT / "config" / "clubs"
    expected_26_27 = {
        "bayern_muenchen", "borussia_dortmund", "rb_leipzig", "vfb_stuttgart",
        "tsg_hoffenheim", "bayer_leverkusen", "sc_freiburg", "eintracht_frankfurt",
        "fc_augsburg", "mainz_05", "union_berlin", "borussia_moenchengladbach",
        "werder_bremen", "hamburger_sv", "koeln", "schalke_04", "elversberg", "paderborn",
    }
    actual_clubs = set(list_available_clubs(REPO_ROOT))
    assert expected_26_27.issubset(actual_clubs), f"Missing 26/27 clubs: {expected_26_27 - actual_clubs}"

    for cid in expected_26_27:
        cdata = json.loads((clubs_dir / f"{cid}.json").read_text(encoding="utf-8"))
        assert cdata.get("club_id") == cid
        assert "display_name" in cdata
        sc = cdata.get("stadium_colors") or {}
        assert sc.get("primary", "").startswith("#"), f"Invalid primary for {cid}: {sc}"
        assert sc.get("secondary", "").startswith("#"), f"Invalid secondary for {cid}: {sc}"

    # Verify Werder Bremen and VfB Stuttgart 26/27 starting lineups & numbers
    werder_cfg = json.loads((clubs_dir / "werder_bremen.json").read_text(encoding="utf-8"))
    assert werder_cfg["squad"]["attack"] == ["dinkci", "fullkrug", "njinmah"]
    assert werder_cfg["squad"]["midfield"] == ["regeer", "lynen", "reis"]

    vfb_cfg = json.loads((clubs_dir / "vfb_stuttgart.json").read_text(encoding="utf-8"))
    assert vfb_cfg["squad"]["defense"] == ["vagnoman", "chabot", "hendriks", "mittelstaedt"]
    assert vfb_cfg["squad"]["midfield"] == ["stiller", "karazor", "fuehrich"]

    mittelstaedt_player = json.loads((REPO_ROOT / "config" / "players" / "vfb_stuttgart" / "mittelstaedt.json").read_text(encoding="utf-8"))
    assert mittelstaedt_player["number"] == 7
    fuehrich_player = json.loads((REPO_ROOT / "config" / "players" / "vfb_stuttgart" / "fuehrich.json").read_text(encoding="utf-8"))
    assert fuehrich_player["number"] == 11

    # 2. Test pre-baked club stadium asset lookup
    bg_root = tmp_path / "backgrounds"
    club_assets = bg_root / "clubs" / "borussia_dortmund"
    club_assets.mkdir(parents=True, exist_ok=True)

    dummy_png = club_assets / "front_view.png"
    Image.new("RGB", (640, 360), (253, 225, 0)).save(dummy_png, format="PNG")
    dummy_loop = club_assets / "front_view_loop4s.mp4"
    dummy_loop.write_bytes(b"\x00" * 2000)

    found_png = find_prebaked_club_stadium_asset(bg_root, "borussia_dortmund", "front_view", 640, 360, "png")
    assert found_png == dummy_png

    found_mp4 = find_prebaked_club_stadium_asset(bg_root, "borussia_dortmund", "front_view", 640, 360, "mp4")
    assert found_mp4 == dummy_loop

    # 3. Test build_composite binds pre-baked asset directly without writing to cache
    plate_cache = tmp_path / "cache" / "stadium_plates"
    paths = {
        "project_root": str(tmp_path),
        "background_assets_dir": str(bg_root),
        "clubs_dir": str(clubs_dir),
        "stadium_plate_cache_dir": str(plate_cache),
    }
    job = {
        "fps": 25,
        "duration_sec": 2.0,
        "out_mp4": str(tmp_path / "bvb.mp4"),
        "canvas": {"w": 640, "h": 360},
        "view": "front_view",
        "home_club": "borussia_dortmund",
        "stadium_mode": "static",
        "layers": [],
    }
    args_bvb, fg_bvb, _ = build_composite(job, ffmpeg="ffmpeg", paths=paths)
    # In front_view, _ensure_prebaked_front_ad_boards patches dark LED ad boards onto dummy_png in plate_cache
    cached_plates = list(plate_cache.glob("*.png")) if plate_cache.exists() else []
    if cached_plates:
        assert any(str(p.resolve()) in args_bvb for p in cached_plates), f"Expected patched prebaked plate in {args_bvb}"
    else:
        assert str(dummy_png.resolve()) in args_bvb
    assert "[0:v]copy[main]" in fg_bvb


def test_player_preferred_foot_and_resolver_parity():
    """Prüft, ob der starke Fuß (preferred_foot & strong_foot) für Spieler synchronisiert ist."""
    # 1. Werder Bremen
    wb_kolke = json.loads((REPO_ROOT / "config" / "players" / "werder_bremen" / "kolke.json").read_text(encoding="utf-8"))
    assert wb_kolke["preferred_foot"] == "right"
    assert wb_kolke["strong_foot"] == "right"

    wb_friedl = json.loads((REPO_ROOT / "config" / "players" / "werder_bremen" / "friedl.json").read_text(encoding="utf-8"))
    assert wb_friedl["preferred_foot"] == "left"
    assert wb_friedl["strong_foot"] == "left"

    wb_grull = json.loads((REPO_ROOT / "config" / "players" / "werder_bremen" / "grull.json").read_text(encoding="utf-8"))
    assert wb_grull["preferred_foot"] == "both"
    assert wb_grull["strong_foot"] == "both"

    # 2. VfB Stuttgart
    vfb_mittelstaedt = json.loads((REPO_ROOT / "config" / "players" / "vfb_stuttgart" / "mittelstaedt.json").read_text(encoding="utf-8"))
    assert vfb_mittelstaedt["preferred_foot"] == "left"
    assert vfb_mittelstaedt["strong_foot"] == "left"


def test_kit_system_procedural_patterns_and_backward_compatibility():
    """Verifies procedural kit patterns (Brustring, Streifen, etc.), resolve_kit_hexes_v2,
    _apply_kit_materials wiring, and backward-compatible cache validation."""
    from engine.blender_core.color_utils import resolve_kit_hexes_v2
    from engine.commands.command_utils import metadata_matches
    from engine.commands.cmd_action import _apply_kit_materials

    clubs_dir = REPO_ROOT / "config" / "clubs"
    clubs = {
        "vfb_stuttgart": json.loads((clubs_dir / "vfb_stuttgart.json").read_text(encoding="utf-8")),
        "werder_bremen": json.loads((clubs_dir / "werder_bremen.json").read_text(encoding="utf-8")),
    }

    # 1. Stuttgart Brustring resolution
    vfb_home = resolve_kit_hexes_v2(clubs, "vfb_stuttgart", "home")
    assert vfb_home["shirt_pattern"] == "chest_ring"
    assert vfb_home["shirt_pattern_id"] == 1.0
    assert vfb_home["shirt"] == "#FFFFFF"
    assert vfb_home["shirt_secondary"] == "#E30613"
    assert vfb_home["trim_color"] == "#E30613"
    assert vfb_home["ring_y"] in (0.52, 0.62)
    assert vfb_home["ring_height"] == 0.16
    assert vfb_home["back_number_patch"] == 1.0
    assert vfb_home["shorts_trim"] == "#E30613"
    assert vfb_home["shorts_pattern"] == 1.0
    assert vfb_home["socks_trim"] == "#E30613"
    assert vfb_home["socks_pattern"] == 1.0

    vfb_away = resolve_kit_hexes_v2(clubs, "vfb_stuttgart", "away")
    assert vfb_away["shirt_pattern"] == "chest_ring"
    assert vfb_away["shirt_secondary"] == "#FFFFFF"

    # 2. Bremen Solid and Legacy Backward Compatibility
    bremen_home = resolve_kit_hexes_v2(clubs, "werder_bremen", "home")
    assert bremen_home["shirt_pattern"] == "solid"
    assert bremen_home["shirt_pattern_id"] == 0.0
    assert bremen_home["trim_color"] == "#FFFFFF"
    assert bremen_home["shorts_trim"] == "#1B7F49"
    assert bremen_home["shorts_pattern"] == 1.0

    dummy_legacy_clubs = {
        "dummy_fc": {
            "kits": {
                "home": {
                    "shirt": "#112233",
                    "shorts": "#FFFFFF",
                    "socks": "#112233",
                }
            }
        }
    }
    legacy_home = resolve_kit_hexes_v2(dummy_legacy_clubs, "dummy_fc", "home")
    assert legacy_home["shirt_pattern"] == "solid"
    assert legacy_home["shirt_pattern_id"] == 0.0
    assert legacy_home["shorts_pattern"] == 0.0
    assert legacy_home["socks_pattern"] == 0.0

    # 3. Cache Validation Backward Compatibility
    legacy_cached = {
        "action_name": "test_action",
        "fps": 30,
        "frame_start": 0,
        "frame_end": 20,
        "colors": {"shirt": "#1B7F49", "shorts": "#FFFFFF", "socks": "#1B7F49"},
        "face_sha256": "abc123456789",
    }
    current_solid = {
        "action_name": "test_action",
        "fps": 30,
        "frame_start": 0,
        "frame_end": 20,
        "colors": {"shirt": "#1B7F49", "shorts": "#FFFFFF", "socks": "#1B7F49"},
        "kit_pattern": {"shirt_pattern": "solid"},
        "face_sha256": "abc123456789",
    }
    current_pattern = {
        "action_name": "test_action",
        "fps": 30,
        "frame_start": 0,
        "frame_end": 20,
        "colors": {"shirt": "#1B7F49", "shorts": "#FFFFFF", "socks": "#1B7F49"},
        "kit_pattern": {"shirt_pattern": "chest_ring", "shirt_secondary": "#E30613"},
        "face_sha256": "abc123456789",
    }
    assert metadata_matches(legacy_cached, current_solid) is True
    assert metadata_matches(legacy_cached, current_pattern) is False

    # 4. _apply_kit_materials Pipeline Wiring Test
    applied_colors = {}
    applied_images = {}

    def mock_color(scene_cfg, mat, color, debug=False):
        applied_colors[mat] = color

    def mock_image(scene_cfg, mat, img_path, debug=False):
        applied_images[mat] = img_path

    _apply_kit_materials(
        scene_cfg={},
        assets_root=str(REPO_ROOT / "assets"),
        club_id="vfb_stuttgart",
        kit_hex=vfb_home,
        player_number=9,
        apply_material_color_fn=mock_color,
        apply_material_image_fn=mock_image,
        debug=False,
    )
    assert applied_colors.get("MAT_shirt") == "#FFFFFF"
    assert applied_colors.get("MAT_shorts") == "#FFFFFF"
    assert applied_colors.get("MAT_socks") == "#FFFFFF"
    assert "9.png" in str(applied_images.get("MAT_number", ""))
    assert "stylized" in str(applied_images.get("MAT_club", "")).replace("\\", "/")


# ==============================================================================
# 11. RECHTSSICHERES WAPPEN-SYSTEM & RUNTIME-SWITCH (`badge_mode`)
# ==============================================================================


@pytest.mark.slow
def test_stylized_badges_generation_and_files_exist(tmp_path):
    """
    Validates that all clubs have valid badge_shape/badge_code in their config,
    that badge generation produces valid 512x512 RGBA PNGs (isolated in tmp_path for xdist safety),
    and that all stylized crest PNGs exist under assets/badges/stylized/<club_id>.png.
    """
    from engine.scripts.generate_stylized_badges import generate_all_badges, CLUB_DEFAULTS

    clubs_dir = REPO_ROOT / "config" / "clubs"
    stylized_dir = REPO_ROOT / "assets" / "badges" / "stylized"
    gen_dir = tmp_path / "badges" / "stylized"

    # Generate into isolated tmp_path (never overwrite live assets/ while parallel xdist workers read them!)
    generate_all_badges(out_dir=gen_dir)
    gen_showcase = gen_dir.parent / "badge_showcase.png"
    assert gen_showcase.exists()
    assert gen_showcase.stat().st_size > 100000

    club_files = sorted(clubs_dir.glob("*.json"))
    assert len(club_files) == 18, f"Expected 18 Bundesliga clubs, got {len(club_files)}"

    for cf in club_files:
        cid = cf.stem
        cdata = json.loads(cf.read_text(encoding="utf-8"))
        assert "badge_shape" in cdata, f"{cid} missing badge_shape"
        assert "badge_code" in cdata, f"{cid} missing badge_code"
        assert cdata["badge_shape"] in ("shield", "circle", "diamond", "banner")

        gen_badge_path = gen_dir / f"{cid}.png"
        assert gen_badge_path.exists(), f"Generated stylized badge missing for {cid}"
        with Image.open(gen_badge_path) as im:
            assert im.size == (512, 512)
            assert im.mode == "RGBA"

        live_badge_path = stylized_dir / f"{cid}.png"
        assert live_badge_path.exists(), f"Live stylized badge missing for {cid}"


def test_resolve_club_logo_path_badge_mode_switch():
    """
    Validates that resolve_club_logo_path respects badge_mode ('stylized' vs 'official')
    and handles fallbacks and club aliases.
    """
    from engine.pipeline.core.common import resolve_club_logo_path
    assets_root = REPO_ROOT / "assets"

    # 1. Stylized mode (default)
    p_stylized = resolve_club_logo_path(assets_root, "vfb_stuttgart", badge_mode="stylized")
    assert p_stylized is not None
    assert "stylized" in p_stylized.as_posix()
    assert p_stylized.name == "vfb_stuttgart.png"

    # Default without parameter must be stylized
    p_default = resolve_club_logo_path(assets_root, "vfb_stuttgart")
    assert p_default == p_stylized

    # 2. Official mode
    p_official = resolve_club_logo_path(assets_root, "vfb_stuttgart", badge_mode="official")
    assert p_official is not None
    assert "clubs/logo" in p_official.as_posix()
    assert p_official.name == "vfb_stuttgart.png"

    # 3. Club alias resolution (bayern_muenchen -> fc_bayern in official mode)
    p_fcb_s = resolve_club_logo_path(assets_root, "bayern_muenchen", badge_mode="stylized")
    p_fcb_o = resolve_club_logo_path(assets_root, "bayern_muenchen", badge_mode="official")
    assert p_fcb_s is not None and "stylized" in p_fcb_s.as_posix()
    assert p_fcb_o is not None and "fc_bayern" in p_fcb_o.name.lower()

    # 4. Fallback when official logo does not exist for smaller club (e.g. Elversberg)
    p_sve_o = resolve_club_logo_path(assets_root, "elversberg", badge_mode="official")
    assert p_sve_o is not None
    # Falls back gracefully to stylized
    assert "elversberg.png" in p_sve_o.name


def test_cmd_action_badge_mode_prioritization():
    """
    Validates that _apply_kit_materials respects badge_mode on MAT_club.
    """
    from engine.commands.cmd_action import _apply_kit_materials

    applied_images = {}
    def mock_image(scene_cfg, mat, img_path, debug=False):
        applied_images[mat] = img_path

    vfb_cfg = json.loads((REPO_ROOT / "config" / "clubs" / "vfb_stuttgart.json").read_text(encoding="utf-8"))
    kit_home = dict(vfb_cfg["kits"]["home"])

    # Default (stylized)
    _apply_kit_materials(
        scene_cfg={},
        assets_root=str(REPO_ROOT / "assets"),
        club_id="vfb_stuttgart",
        kit_hex=kit_home,
        player_number=10,
        apply_material_color_fn=lambda *a, **k: None,
        apply_material_image_fn=mock_image,
        debug=False,
    )
    mat_club_path = str(applied_images.get("MAT_club", "")).replace("\\", "/")
    assert "badges/stylized/vfb_stuttgart.png" in mat_club_path

    # Explicit official mode
    kit_official = dict(kit_home)
    kit_official["badge_mode"] = "official"
    _apply_kit_materials(
        scene_cfg={},
        assets_root=str(REPO_ROOT / "assets"),
        club_id="vfb_stuttgart",
        kit_hex=kit_official,
        player_number=10,
        apply_material_color_fn=lambda *a, **k: None,
        apply_material_image_fn=mock_image,
        debug=False,
    )
    mat_club_path_off = str(applied_images.get("MAT_club", "")).replace("\\", "/")
    assert "clubs/logo/vfb_stuttgart.png" in mat_club_path_off


def test_kit_library_generator_and_overviews(tmp_path: Path):
    """
    Validates that the kit library generator produces high-res per-club overview cards
    (1920x1080 RGBA) with badges and Home/Away/GK kit graphics, as well as the master library.
    """
    from engine.scripts.generate_kit_library import generate_club_kit_overview, generate_master_kit_library

    # 1. Test single club overview generation
    vfb_overview = generate_club_kit_overview("vfb_stuttgart", out_path=tmp_path / "vfb_kit_test.png")
    assert vfb_overview is not None
    assert vfb_overview.exists()
    with Image.open(vfb_overview) as im:
        assert im.size == (1920, 1080)
        assert im.mode == "RGBA"

    # 2. Test master kit library generation
    master_path = tmp_path / "master_kit_test.png"
    master_res = generate_master_kit_library(out_path=master_path)
    assert master_res.exists()
    assert master_res.stat().st_size > 200000
    with Image.open(master_res) as mim:
        assert mim.width >= 2400
        assert mim.height >= 1400


# ==============================================================================
# 12. CAPTAIN ASSIGNMENT & ARMBAND PIPELINE (`MAT_armband`)
# ==============================================================================


def test_captain_assignment_and_armband_pipeline():
    """
    Validates:
      1. All 18 Bundesliga clubs have a designated captain and valid captain_armband in home & away kits.
      2. Each designated captain has a valid player configuration in config/players/<club_id>/<captain_id>.json.
      3. resolve_kit_hexes_v2 extracts captain_armband properly.
      4. _apply_kit_materials sets MAT_armband values (is_captain=1.0 vs 0.0, armband_color).
      5. metadata_matches supports is_captain with 100% backward-compatibility for legacy caches.
    """
    from engine.blender_core.color_utils import resolve_kit_hexes_v2
    from engine.commands.cmd_action import _apply_kit_materials
    from engine.commands.command_utils import metadata_matches

    clubs_dir = REPO_ROOT / "config" / "clubs"
    players_dir = REPO_ROOT / "config" / "players"

    club_files = sorted(clubs_dir.glob("*.json"))
    assert len(club_files) == 18

    clubs_map = {}
    for cf in club_files:
        cid = cf.stem
        cdata = json.loads(cf.read_text(encoding="utf-8"))
        clubs_map[cid] = cdata

        # 1. Captain definition
        captain_id = cdata.get("captain")
        assert captain_id, f"Club {cid} missing captain"
        assert (cdata.get("roster") or {}).get("captain") == captain_id

        # 2. Captain exists in player directory (config/players or leagues/)
        p_json = players_dir / cid / f"{captain_id}.json"
        if not p_json.exists():
            p_json = REPO_ROOT / "leagues" / "bundesliga" / cid / "configs" / "players" / f"{captain_id}.json"
        assert p_json.exists(), f"Captain player json missing: {p_json}"
        pdata = json.loads(p_json.read_text(encoding="utf-8"))
        assert pdata.get("player_id") == captain_id

        # 3. Armband colors in kits
        kits = cdata.get("kits", {})
        for kit_name in ("home", "away"):
            k = kits.get(kit_name, {})
            ab_col = k.get("captain_armband")
            assert ab_col and ab_col.startswith("#"), f"Missing valid captain_armband for {cid} {kit_name}: {ab_col}"

    # 4. resolve_kit_hexes_v2 test
    vfb_res = resolve_kit_hexes_v2(clubs_map, "vfb_stuttgart", "home")
    assert vfb_res.get("captain_armband") == "#E30613"

    vfb_away_res = resolve_kit_hexes_v2(clubs_map, "vfb_stuttgart", "away")
    assert vfb_away_res.get("captain_armband") == "#FFFFFF"

    # 5. _apply_kit_materials with is_captain=True vs False
    applied_named_colors = {}
    applied_values = {}

    import engine.commands.cmd_action as ca_mod
    orig_apply_named = ca_mod.apply_named_material_color if hasattr(ca_mod, "apply_named_material_color") else None
    orig_apply_val = ca_mod.apply_material_value if hasattr(ca_mod, "apply_material_value") else None

    # Patch command_utils methods used inside _apply_kit_materials
    from unittest.mock import patch
    with patch("engine.commands.command_utils.apply_named_material_color") as mock_named_col, \
         patch("engine.commands.command_utils.apply_material_value") as mock_val:

        # A) Captain call
        _apply_kit_materials(
            scene_cfg={},
            assets_root=str(REPO_ROOT / "assets"),
            club_id="vfb_stuttgart",
            kit_hex=vfb_res,
            player_number=16,
            apply_material_color_fn=lambda *a, **k: None,
            apply_material_image_fn=lambda *a, **k: None,
            is_captain=True,
            debug=False,
        )
        mock_val.assert_any_call("MAT_armband", "is_captain", 1.0, debug=False)
        mock_named_col.assert_any_call("MAT_armband", "armband_color", "#E30613", debug=False)

        # B) Non-captain call
        mock_val.reset_mock()
        mock_named_col.reset_mock()
        _apply_kit_materials(
            scene_cfg={},
            assets_root=str(REPO_ROOT / "assets"),
            club_id="vfb_stuttgart",
            kit_hex=vfb_res,
            player_number=7,
            apply_material_color_fn=lambda *a, **k: None,
            apply_material_image_fn=lambda *a, **k: None,
            is_captain=False,
            debug=False,
        )
        mock_val.assert_any_call("MAT_armband", "is_captain", 0.0, debug=False)

    # 6. metadata_matches backward-compatibility check
    meta_legacy = {
        "action_name": "pass",
        "fps": 24,
        "frame_start": 0,
        "frame_end": 39,
        "colors": {"shirt": "#FFFFFF", "shorts": "#FFFFFF", "socks": "#FFFFFF"},
    }
    meta_new_non_captain = {
        "action_name": "pass",
        "fps": 24,
        "frame_start": 0,
        "frame_end": 39,
        "is_captain": False,
        "colors": {"shirt": "#FFFFFF", "shorts": "#FFFFFF", "socks": "#FFFFFF", "captain_armband": None},
    }
    meta_new_captain = {
        "action_name": "pass",
        "fps": 24,
        "frame_start": 0,
        "frame_end": 39,
        "is_captain": True,
        "colors": {"shirt": "#FFFFFF", "shorts": "#FFFFFF", "socks": "#FFFFFF", "captain_armband": "#E30613"},
    }

    # Legacy cache matches new non-captain metadata
    assert metadata_matches(meta_legacy, meta_new_non_captain) is True
    # Legacy cache does NOT match captain metadata (captain must trigger render!)
    assert metadata_matches(meta_legacy, meta_new_captain) is False
    # Non-captain does NOT match captain
    assert metadata_matches(meta_new_non_captain, meta_new_captain) is False






