"""
Paket L2.11 Offline-Testsuite (`tests/test_paket_l2_11_render_perf_and_multiclub.py`):
  1. Async RGBA-WebP Encoder (`engine/blender_core/webp_async_encoder.py`):
     - Direkte RLE-TARGA -> RGBA-WebP Konvertierung (Aufloesung, Alpha-Paritaet, TGA-Cleanup).
     - Persistenter `.venv`-Subprozess (`AsyncWebPEncoder`) ueber mehrere `flush()`-Zyklen.
  2. Render-Pipeline Optimierungen (`engine/blender_core/render_frames.py`):
     - `configure_fast_render_scene` schaltet leeren Compositor/Sequencer ab und aktiviert `use_persistent_data`,
       schont aber aktive Compositor-Node-Trees.
     - `render_frames_all_cams` ruft `animation=True` 1x pro Kamera auf, streamt `.tga` via `render_write`
       an den `AsyncWebPEncoder`, deregistriert den Handler in `finally:` und beherrscht Fallback auf nativ WEBP.
  3. Multi-Club Shared Pool, LJF-Scheduling & Thread-Steuerung (`engine/scripts/batch_prerender_squad.py`):
     - `parse_club_ids`, `compute_threads_per_worker`, `build_blender_worker_command` (`-t <N>`).
     - `sort_tasks_ljf` sortiert club-uebergreifend absteigend nach verbleibenden Frames.
     - `run_multi_club_prerender` mit SSOT-Pfaden (`leagues/bundesliga/...`), Resume-Skip ohne `--force`,
       gemeinsamem Worker-Pool ueber 2 Clubs und korrekten Per-Club-Statistiken.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _make_sample_rgba_tga(path: Path, size: tuple[int, int] = (256, 270)) -> np.ndarray:
    """Creates a synthetic RGBA TARGA image with transparent background and colored subject."""
    w, h = size
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    # Opaque subject rectangle in center
    arr[40 : h - 40, 60 : w - 60, 0] = 220  # R
    arr[40 : h - 40, 60 : w - 60, 1] = 35   # G
    arr[40 : h - 40, 60 : w - 60, 2] = 45   # B
    arr[40 : h - 40, 60 : w - 60, 3] = 255  # A
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGBA").save(path, format="TGA", compression="tga_rle")
    return arr


def test_l2_11_encode_tga_to_webp_and_async_subprocess(tmp_path: Path):
    from engine.blender_core.webp_async_encoder import (
        AsyncWebPEncoder,
        encode_image_to_webp,
        resolve_venv_python,
    )
    from engine.commands.command_utils import is_valid_webp

    # 1. Direct encode_image_to_webp
    tga1 = tmp_path / "0001.tga"
    webp1 = tmp_path / "0001.webp"
    src_arr = _make_sample_rgba_tga(tga1, size=(128, 135))
    encode_image_to_webp(tga1, webp1, quality=80, method=1, delete_src=True)

    assert not tga1.exists(), "Temp .tga muss nach Encoding geloescht werden"
    assert webp1.is_file() and is_valid_webp(str(webp1))
    with Image.open(webp1) as im:
        assert im.size == (128, 135)
        assert im.mode == "RGBA"
        out_arr = np.asarray(im, dtype=np.float32)
        mae_alpha = float(np.mean(np.abs(out_arr[:, :, 3] - src_arr[:, :, 3].astype(np.float32))))
        opaque_mask = src_arr[:, :, 3] > 0
        mae_rgb_opaque = float(
            np.mean(np.abs(out_arr[opaque_mask, :3] - src_arr[opaque_mask, :3].astype(np.float32)))
        )
        assert mae_alpha == 0.0
        assert mae_rgb_opaque < 8.0

        # Parity check against Blender-equivalent libwebp method=4
        ref_tga = tmp_path / "ref.tga"
        ref_webp = tmp_path / "ref.webp"
        _make_sample_rgba_tga(ref_tga, size=(128, 135))
        encode_image_to_webp(ref_tga, ref_webp, quality=80, method=4, delete_src=True)
        with Image.open(ref_webp) as ref_im:
            ref_arr = np.asarray(ref_im, dtype=np.float32)
            assert float(np.mean(np.abs(out_arr - ref_arr))) < 2.0

    # 2. Persistent AsyncWebPEncoder subprocess across two flush cycles
    py_exe = resolve_venv_python(project_root=ROOT)
    assert py_exe is not None

    with AsyncWebPEncoder(python_exe=py_exe, quality=80, method=1, workers=1) as enc:
        assert enc.is_running
        batch1 = []
        for idx in range(1, 4):
            s = tmp_path / f"b1_{idx:04d}.tga"
            d = tmp_path / f"b1_{idx:04d}.webp"
            _make_sample_rgba_tga(s, size=(64, 64))
            enc.submit(str(s), str(d))
            batch1.append((s, d))
        n1 = enc.flush()
        assert n1 == 3
        assert enc.is_running
        for s, d in batch1:
            assert not s.exists()
            assert d.is_file() and is_valid_webp(str(d))

        # Second batch on same persistent worker process
        s2 = tmp_path / "b2_0001.tga"
        d2 = tmp_path / "b2_0001.webp"
        _make_sample_rgba_tga(s2, size=(64, 64))
        enc.submit(str(s2), str(d2))
        n2 = enc.flush()
        assert n2 == 1
        assert not s2.exists()
        assert d2.is_file() and is_valid_webp(str(d2))

    assert not enc.is_running


def test_l2_11_render_frames_animation_mode_and_async_handler(tmp_path: Path, monkeypatch):
    from engine.blender_core import render_frames as rf

    # 1. configure_fast_render_scene disables empty comp/seq & unused passes, preserves active comp nodes
    fake_vl = SimpleNamespace(
        use_pass_diffuse_direct=True,
        use_pass_glossy_direct=True,
        use_pass_cryptomatte_accurate=True,
    )
    empty_scene = SimpleNamespace(
        use_nodes=False,
        node_tree=None,
        sequence_editor=None,
        view_layers=[fake_vl],
        render=SimpleNamespace(
            use_compositing=True,
            use_sequencer=True,
            use_persistent_data=True,
            use_file_extension=False,
            use_placeholder=True,
            use_overwrite=False,
        ),
    )
    rf.configure_fast_render_scene(empty_scene)
    assert empty_scene.render.use_compositing is False
    assert empty_scene.render.use_sequencer is False
    assert empty_scene.render.use_persistent_data is False
    assert empty_scene.render.use_file_extension is True
    assert empty_scene.render.use_placeholder is False
    assert empty_scene.render.use_overwrite is True
    assert fake_vl.use_pass_diffuse_direct is False
    assert fake_vl.use_pass_glossy_direct is False
    assert fake_vl.use_pass_cryptomatte_accurate is False

    active_comp_scene = SimpleNamespace(
        use_nodes=True,
        node_tree=SimpleNamespace(nodes=["CompositeNode"]),
        sequence_editor=None,
        view_layers=[],
        render=SimpleNamespace(use_compositing=True, use_sequencer=True, use_persistent_data=True),
    )
    rf.configure_fast_render_scene(active_comp_scene)
    assert active_comp_scene.render.use_compositing is True
    assert active_comp_scene.render.use_sequencer is False
    assert active_comp_scene.render.use_persistent_data is False

    # 2. render_frames_all_cams calls animation=True 1x per camera & streams render_write
    render_write_handlers: List[Any] = []
    render_calls: List[Dict[str, Any]] = []

    class FakeRenderSettings:
        def __init__(self):
            self.use_compositing = True
            self.use_sequencer = True
            self.use_persistent_data = False
            self.use_file_extension = True
            self.use_placeholder = False
            self.use_overwrite = True
            self.filepath = ""
            self.image_settings = SimpleNamespace(file_format="PNG", quality=80, color_mode="RGBA")

    fake_scene = SimpleNamespace(
        use_nodes=False,
        node_tree=None,
        sequence_editor=None,
        frame_start=1,
        frame_end=3,
        frame_step=1,
        frame_current=1,
        camera=None,
        render=FakeRenderSettings(),
    )

    def _fake_render(animation=False, write_still=False):
        render_calls.append(
            {
                "animation": animation,
                "write_still": write_still,
                "cam": fake_scene.camera,
                "fmt": fake_scene.render.image_settings.file_format,
                "filepath": fake_scene.render.filepath,
            }
        )
        assert animation is True and write_still is False
        cam_dir = Path(fake_scene.render.filepath).parent
        ext = "tga" if fake_scene.render.image_settings.file_format == "TARGA" else "webp"
        for fr in range(fake_scene.frame_start, fake_scene.frame_end + 1):
            fake_scene.frame_current = fr
            fp = cam_dir / f"{fr:04d}.{ext}"
            fp.write_bytes(b"FAKE")
            for h in list(render_write_handlers):
                h(fake_scene, None)

    fake_bpy = SimpleNamespace(
        context=SimpleNamespace(scene=fake_scene),
        data=SimpleNamespace(objects={"CAM_front": "OBJ_F", "CAM_back": "OBJ_B"}),
        app=SimpleNamespace(handlers=SimpleNamespace(render_write=render_write_handlers)),
        ops=SimpleNamespace(render=SimpleNamespace(render=_fake_render)),
    )
    monkeypatch.setattr(rf, "bpy", fake_bpy)

    submitted_pairs: List[tuple[str, str]] = []
    flushed = {"count": 0}

    class DummyEncoder:
        is_running = True

        def submit(self, src: str, dst: str) -> None:
            submitted_pairs.append((src, dst))

        def flush(self) -> int:
            flushed["count"] += 1
            return len(submitted_pairs)

    written = rf.render_frames_all_cams(
        cameras=["CAM_front", "CAM_back"],
        out_dir=str(tmp_path / "act_out"),
        out_name="test_act",
        frame_start=1,
        frame_end=3,
        ext="webp",
        async_encoder=DummyEncoder(),
    )

    assert len(render_calls) == 2, "animation=True muss genau 1x pro Kamera aufgerufen werden"
    assert all(c["fmt"] == "TARGA" for c in render_calls)
    assert len(submitted_pairs) == 6
    assert flushed["count"] == 1
    assert len(render_write_handlers) == 0, "render_write Handler muss sauber entfernt werden"
    assert len(written) == 6 and all(p.endswith(".webp") for p in written)

    # 3. Fallback to native Blender WEBP when use_async_webp=False
    render_calls.clear()
    written_fb = rf.render_frames_all_cams(
        cameras=["CAM_front"],
        out_dir=str(tmp_path / "act_fallback"),
        out_name="test_act_fb",
        frame_start=1,
        frame_end=2,
        ext="webp",
        use_async_webp=False,
    )
    assert len(render_calls) == 1
    assert render_calls[0]["fmt"] == "WEBP"
    assert len(written_fb) == 2


def test_l2_11_threads_club_parsing_and_ljf_sorting():
    from engine.scripts.batch_prerender_squad import (
        build_blender_worker_command,
        compute_threads_per_worker,
        parse_club_ids,
        sort_tasks_ljf,
    )

    # parse_club_ids: space & comma combinations + dedup
    assert parse_club_ids(club="vfb_stuttgart") == ["vfb_stuttgart"]
    assert parse_club_ids(clubs=["fc_augsburg", "borussia_dortmund"]) == ["fc_augsburg", "borussia_dortmund"]
    assert parse_club_ids(clubs=["fc_augsburg,borussia_dortmund", "vfb_stuttgart", "FC_AUGSBURG"]) == [
        "fc_augsburg",
        "borussia_dortmund",
        "vfb_stuttgart",
    ]

    # compute_threads_per_worker: 0 = AUTO (fastest on EEVEE+Vulkan), -1 = strict partition, >0 = explicit cap
    assert compute_threads_per_worker(workers=5, threads_per_worker=0, cpu_count=8) == 0
    assert compute_threads_per_worker(workers=4, threads_per_worker=-1, cpu_count=8) == 2
    assert compute_threads_per_worker(workers=5, threads_per_worker=-1, cpu_count=8) == 1
    assert compute_threads_per_worker(workers=2, threads_per_worker=-1, cpu_count=8) == 4
    assert compute_threads_per_worker(workers=5, threads_per_worker=3, cpu_count=8) == 3

    # CLI command contains `--gpu-backend vulkan` and optional `-t <N>` before `--python`
    cmd_auto = build_blender_worker_command(
        blender_exe="blender.exe",
        blend_file="player.blend",
        run_job_py="engine/run_job.py",
        job_file="job.json",
        paths_config_file="paths.json",
        scene_map_file="scene.json",
        threads_per_worker=0,
        gpu_backend="vulkan",
        debug=False,
    )
    assert "--gpu-backend" in cmd_auto and cmd_auto[cmd_auto.index("--gpu-backend") + 1] == "vulkan"
    assert "-t" not in cmd_auto

    cmd = build_blender_worker_command(
        blender_exe="blender.exe",
        blend_file="player.blend",
        run_job_py="engine/run_job.py",
        job_file="job.json",
        paths_config_file="paths.json",
        scene_map_file="scene.json",
        threads_per_worker=2,
        gpu_backend="vulkan",
        debug=False,
    )
    t_idx = cmd.index("-t")
    assert cmd[t_idx + 1] == "2"
    assert t_idx < cmd.index("--python")

    # Longest-Job-First sorting across clubs
    tasks = [
        {"club_id": "club_a", "player_id": "gk1", "actions": ["gk_idle"] * 20, "est_frames": 2400},
        {"club_id": "club_b", "player_id": "fw1", "actions": ["fast_run"] * 42, "est_frames": 13264},
        {"club_id": "club_a", "player_id": "partial1", "actions": ["fast_run"] * 3, "est_frames": 450},
        {"club_id": "club_a", "player_id": "mf1", "actions": ["fast_run"] * 42, "est_frames": 13264},
    ]
    ordered = sort_tasks_ljf(tasks)
    assert [(t["club_id"], t["player_id"]) for t in ordered] == [
        ("club_a", "mf1"),
        ("club_b", "fw1"),
        ("club_a", "gk1"),
        ("club_a", "partial1"),
    ]


def test_l2_11_multi_club_shared_pool_resume_skip_and_summary(tmp_path: Path, monkeypatch):
    from engine.scripts import batch_prerender_squad as bps

    # Set up isolated workspace with 2 SSOT clubs under leagues/bundesliga/
    (tmp_path / "config" / "engine").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "config" / "engine" / "action_library.json", tmp_path / "config" / "engine" / "action_library.json")
    _write_json(
        tmp_path / "config" / "paths_config.json",
        {
            "project_root": str(tmp_path),
            "external": {"blender_exe": "fake_blender.exe"},
            "blend_files": {"action": "blender/player.blend"},
            "directories": {"assets_root": "assets", "actions_output_dir": "assets/actions"},
            "files": {"engine_run_py": "engine/run_job.py", "scene_map_json": "config/scene_map.json"},
        },
    )

    for cid, players in (
        ("club_alpha", [("gk_a", "gk", "core_15"), ("st_a", "outfield", "core_15"), ("done_a", "outfield", "core_15")]),
        ("club_beta", [("st_b", "outfield", "core_15"), ("bench_b", "outfield", "")]),
    ):
        _write_json(
            tmp_path / "leagues" / "bundesliga" / cid / "configs" / "club.json",
            {"club_id": cid, "display_name": cid.upper(), "roster": {}, "squad": {}},
        )
        for pid, role, tier in players:
            _write_json(
                tmp_path / "leagues" / "bundesliga" / cid / "configs" / "players" / f"{pid}.json",
                {"player_id": pid, "club_id": cid, "role": role, "render_tier": tier},
            )

    # Mock audit_player_action_library to simulate deterministic workloads + 1 already-cached player (`done_a`)
    def _fake_audit(club, kit, player_id, cameras, project_root=None, force=False):
        if player_id == "done_a" and not force:
            return {
                "player_id": player_id,
                "role": "outfield",
                "total_actions": 2,
                "ready_actions_count": 2,
                "missing_actions_count": 0,
                "stale_actions_count": 0,
                "total_frames_ready": 400,
                "total_frames_required": 400,
                "total_frames_to_render": 0,
                "to_render_actions": [],
            }
        if player_id == "gk_a":
            return {
                "player_id": player_id,
                "role": "gk",
                "total_actions": 1,
                "ready_actions_count": 0,
                "missing_actions_count": 1,
                "stale_actions_count": 0,
                "total_frames_ready": 0,
                "total_frames_required": 120,
                "total_frames_to_render": 120,
                "to_render_actions": ["gk_idle"],
            }
        frames = 900 if player_id == "st_b" else 500
        return {
            "player_id": player_id,
            "role": "outfield",
            "total_actions": 2,
            "ready_actions_count": 0,
            "missing_actions_count": 2,
            "stale_actions_count": 0,
            "total_frames_ready": 0,
            "total_frames_required": frames,
            "total_frames_to_render": frames,
            "to_render_actions": ["fast_run", "idle"],
            "actions": {
                "fast_run": {"frames_to_render": frames // 2},
                "idle": {"frames_to_render": frames - (frames // 2)},
            },
        }

    monkeypatch.setattr(bps, "audit_player_action_library", _fake_audit)

    # Capture subprocess calls without executing real Blender
    recorded_cmds: List[Dict[str, Any]] = []

    def _fake_subproc_run(cmd, env=None, **kwargs):
        job_idx = cmd.index("--job") + 1
        job_data = json.loads(Path(cmd[job_idx]).read_text(encoding="utf-8"))
        recorded_cmds.append({"cmd": list(cmd), "env": dict(env or {}), "job": job_data})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bps.subprocess, "run", _fake_subproc_run)

    # Execute with workers=1 so execution order deterministically matches LJF queue order
    res = bps.run_multi_club_prerender(
        club_ids=["club_alpha", "club_beta"],
        kit_type="home",
        kit_mode="home_plus_gk",
        tier_filter="core_15",
        action_filter=["fast_run", "idle", "gk_idle"],
        cameras=["CAM_front"],
        workers=1,
        threads_per_worker=2,
        project_root=tmp_path,
    )

    assert res["status"] == "success"
    assert res["failed_players"] == 0
    assert res["threads_per_worker"] == 2

    # LJF order across BOTH clubs in one unified queue: st_b (900) -> st_a (500) -> gk_a (120)
    # `done_a` was skipped (resume), `bench_b` filtered out by tier=core_15!
    exec_order = [(r["job"]["club_id"], r["job"]["player_id"], r["job"]["kit_id"]) for r in recorded_cmds]
    assert exec_order == [
        ("club_beta", "st_b", "home"),
        ("club_alpha", "st_a", "home"),
        ("club_alpha", "gk_a", "gk_home"),
    ]

    for rec in recorded_cmds:
        t_idx = rec["cmd"].index("-t")
        assert rec["cmd"][t_idx + 1] == "2"
        assert rec["env"]["OMP_NUM_THREADS"] == "2"
        assert rec["job"]["async_webp"] is True

    # Per-club summary stats
    assert res["clubs"]["club_alpha"]["rendered_players"] == 2
    assert res["clubs"]["club_alpha"]["skipped_players"] == 1
    assert res["clubs"]["club_beta"]["rendered_players"] == 1
    assert res["clubs"]["club_beta"]["skipped_players"] == 0


def test_action_chunking_splits_single_and_squad_jobs_frame_balanced(tmp_path: Path):
    """
    `split_tasks_into_action_chunks` distributes a single remaining player (e.g. flekken
    with 15 GK actions) across all `workers` AND splits full 42-action outfield squads into
    <=max_actions_per_chunk buckets without dropping or duplicating any actions.
    """
    from engine.scripts import batch_prerender_squad as bps

    # 1. Backward compatible when chunk_size=0
    single_gk = [
        {
            "club_id": "bayer_leverkusen",
            "player_id": "flekken",
            "kit_id": "gk_home",
            "actions": [f"gk_act_{i:02d}" for i in range(15)],
            "action_frames": {f"gk_act_{i:02d}": (i + 1) * 40 for i in range(15)},
            "est_frames": sum((i + 1) * 40 for i in range(15)),
        }
    ]
    assert bps.split_tasks_into_action_chunks(single_gk, max_actions_per_chunk=0, workers=6) == single_gk

    # 2. Single player with 15 actions on 6 workers -> splits into 6 balanced chunks (2-3 actions each)
    gk_chunks = bps.split_tasks_into_action_chunks(single_gk, max_actions_per_chunk=6, workers=6)
    assert len(gk_chunks) == 6
    all_gk_acts = [a for c in gk_chunks for a in c["actions"]]
    assert sorted(all_gk_acts) == single_gk[0]["actions"]
    assert all(1 <= len(c["actions"]) <= 3 for c in gk_chunks)
    assert {c["chunk_total"] for c in gk_chunks} == {6}
    assert sorted(c["chunk_index"] for c in gk_chunks) == [1, 2, 3, 4, 5, 6]

    # 3. Full 42-action outfield player -> 7 chunks of 6 actions each
    outfield = [
        {
            "club_id": "bayern_muenchen",
            "player_id": "kane",
            "kit_id": "home",
            "actions": [f"act_{i:02d}" for i in range(42)],
            "action_frames": {f"act_{i:02d}": 240 for i in range(42)},
            "est_frames": 42 * 240,
        }
    ]
    of_chunks = bps.split_tasks_into_action_chunks(outfield, max_actions_per_chunk=6, workers=6)
    assert len(of_chunks) == 7
    assert all(len(c["actions"]) == 6 for c in of_chunks)
    assert sorted(a for c in of_chunks for a in c["actions"]) == outfield[0]["actions"]


def test_run_multi_club_prerender_with_chunk_size_and_player_guard(tmp_path: Path):
    """
    Multi-club dry-run with `chunk_size=6` and `--player flekken,kane` plans ONLY matching
    players per club (no cross-club leaking) and chunks their action lists cleanly.
    """
    import shutil
    from engine.scripts import batch_prerender_squad as bps

    (tmp_path / "config" / "engine").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "config" / "engine" / "action_library.json", tmp_path / "config" / "engine" / "action_library.json")
    _write_json(
        tmp_path / "config" / "paths_config.json",
        {
            "project_root": str(tmp_path),
            "external": {"blender_exe": "blender"},
            "blend_files": {"action": "blender/player.blend"},
            "directories": {"assets_root": "assets", "actions_output_dir": "assets/actions"},
            "files": {"engine_run_py": "engine/run_job.py", "scene_map_json": "config/scene_map.json"},
        },
    )
    _write_json(
        tmp_path / "leagues" / "bundesliga" / "club_a" / "configs" / "club.json",
        {"club_id": "club_a", "display_name": "Club A", "squad": {"gk": "flekken", "attack": ["other_a"]}},
    )
    _write_json(
        tmp_path / "leagues" / "bundesliga" / "club_a" / "configs" / "players" / "flekken.json",
        {"player_id": "flekken", "club_id": "club_a", "role": "gk", "render_tier": "core_15"},
    )
    _write_json(
        tmp_path / "leagues" / "bundesliga" / "club_b" / "configs" / "club.json",
        {"club_id": "club_b", "display_name": "Club B", "squad": {"attack": ["kane"]}},
    )
    _write_json(
        tmp_path / "leagues" / "bundesliga" / "club_b" / "configs" / "players" / "kane.json",
        {"player_id": "kane", "club_id": "club_b", "role": "outfield", "render_tier": "core_15"},
    )

    res = bps.run_multi_club_prerender(
        club_ids=["club_a", "club_b"],
        player_filter=["flekken", "kane"],
        kit_mode="home_plus_gk",
        tier_filter="core_15",
        action_filter=[
            "gk_idle", "gk_jump_l", "gk_jump_r", "gk_jump_short_goal_l", "gk_sidestep_l",
            "gk_sidestep_r", "gk_grab_down_l", "gk_grab_down_r",
            "idle", "fast_run", "pass_l", "pass_r", "powershot_l", "powershot_r",
            "celebrate_salute", "raise_arms",
        ],
        cameras=["CAM_front"],
        workers=6,
        chunk_size=4,
        dry_run=True,
        project_root=tmp_path,
    )
    assert res["status"] == "dry_run"
    assert list(res["clubs"]["club_a"]["jobs"].keys()) == ["flekken"]
    assert list(res["clubs"]["club_b"]["jobs"].keys()) == ["kane"]
    assert len(res["queue"]) == 6  # Saturates all 6 workers concurrently with zero cross-club player leak
    assert sorted(a for q in res["queue"] if q["player_id"] == "flekken" for a in q["actions"]) == sorted(
        res["clubs"]["club_a"]["jobs"]["flekken"]
    )
    assert sorted(a for q in res["queue"] if q["player_id"] == "kane" for a in q["actions"]) == sorted(
        res["clubs"]["club_b"]["jobs"]["kane"]
    )
    assert all((q["club_id"], q["player_id"]) in {("club_a", "flekken"), ("club_b", "kane")} for q in res["queue"])
