#!/usr/bin/env python3
"""
engine/scripts/render_playbook_video.py

End-to-End Headless Playbook/Action-JSON -> 3D Blender Stylized Renders -> FFmpeg MP4 CLI Runner.
Designed for Google Colab (Linux / NVIDIA L4) Cell 3 and local CLI batch execution.

Pipeline Stages per Playbook JSON:
  1. Playbook -> Timeline   (engine/pipeline/playbook_to_timeline.py)
  2. Timeline -> Actions    (engine/pipeline/timeline_to_action.py --face-mode <mode>)
  3. 3D Action Renders      (Blender headless via engine/run_job.py, batched 1x per player+kit
                             with views_by_action into Dual-Cache assets/actions_stylized/)
  4. Composite -> MP4       (engine/pipeline/timeline_to_composite.py + engine/worker_composite_layers.py)

Usage Examples (Colab Cell 3):
  source /content/overturbo_colab_env.sh
  python3 engine/scripts/render_playbook_video.py \
      --input /content/drive/MyDrive/Overturbo_Input \
      --output-dir /content/drive/MyDrive/Overturbo_Output \
      --face-mode stylized --gpu-backend opengl --workers 4

  # Dry-run validation (Stages 1 + 2 + Composite plan only, no Blender / FFmpeg):
  python engine/scripts/render_playbook_video.py \
      --input config/examples/bayer_leverkusen_demo_action.json \
      --face-mode stylized --dry-run
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ENGINE_DIR = PROJECT_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from config.path_resolver import (
    load_paths_config,
    normalize_face_mode,
    resolve_actions_output_dir,
)
from engine.pipeline.core.action_library import assert_renderable_action, get_action_render_trim
from engine.pipeline.core.action_playback import resolve_source_action
from engine.pipeline.core.common import resolve_action_path
from engine.pipeline.timeline_to_action import resolve_ssot_player_cfg_path
from engine.scripts.batch_prerender_squad import build_blender_worker_command


def compile_input_to_playbook(
    input_path: Path,
    project_root: Path = PROJECT_ROOT,
) -> Tuple[Dict[str, Any], str]:
    """
    Loads an input JSON and supports BOTH:
      1. Direct Playbook JSONs (`playbook_type` present).
      2. MatchEventPayload / Scenario JSONs (`event_type` present, e.g. `config/scenarios/*.json`,
         Sportmonks/StatsBomb/Live-Spotter exports) — automatically compiled via `event_ingest`.
    Returns `(playbook_dict, source_kind)` where `source_kind` is `'playbook'` or `'match_event'`.
    """
    raw = json.loads(input_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError(f"Input JSON must be a JSON object: {input_path}")

    if raw.get("playbook_type"):
        return raw, "playbook"

    if raw.get("event_type"):
        from engine.pipeline.core.event_ingest import (
            MatchEventPayload,
            convert_match_event_to_playbook,
        )

        payload = MatchEventPayload(**raw)
        pb_dict = convert_match_event_to_playbook(payload, project_root=project_root)
        if not pb_dict.get("out_name"):
            pb_dict["out_name"] = str(raw.get("scenario_id") or raw.get("out_name") or input_path.stem)
        elif raw.get("scenario_id") and pb_dict.get("out_name") in (
            "open_play_demo",
            "freekick_demo",
            "penalty_demo",
            "corner_demo",
            "finesse_demo",
        ):
            pb_dict["out_name"] = str(raw["scenario_id"])
        return pb_dict, "match_event"

    raise ValueError(
        f"Unbekanntes JSON-Format in '{input_path.name}': weder 'playbook_type' noch 'event_type' gefunden."
    )


def _collect_input_jsons(input_path: Path) -> List[Path]:
    """Returns sorted list of Playbook or MatchEvent JSON files from a single file or directory.

    When scanning a directory, non-video JSONs (e.g. player preview configs lacking both
    'playbook_type' and 'event_type') are skipped gracefully instead of aborting the batch.
    """
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        candidates = sorted(
            p
            for p in input_path.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".json"
            and not p.name.startswith(".")
            and not p.name.startswith("_")
        )
        playbooks: List[Path] = []
        for p in candidates:
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict) and (data.get("playbook_type") or data.get("event_type")):
                    playbooks.append(p)
                else:
                    print(
                        f"[SKIP] '{p.name}' ist weder Playbook noch MatchEvent (kein 'playbook_type'/'event_type') — übersprungen.",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[SKIP] '{p.name}' konnte nicht als JSON gelesen werden ({exc}) — übersprungen.", flush=True)
        return playbooks
    raise FileNotFoundError(f"Input path not found: {input_path}")


def _effective_kit_for_action(kit_id: str, action_id: str, player_role: str = "") -> str:
    """Matches cmd_action.py kit resolution for goalkeeper players/actions."""
    eff = (kit_id or "home").strip()
    is_gk = str(player_role or "").strip().lower() in ("keeper", "goalkeeper", "gk", "tw", "torwart") or action_id.startswith("gk_")
    if is_gk:
        if eff in ("home", "default"):
            return "gk_home"
        if eff == "away":
            return "gk_away"
    return eff


def _expected_action_frames(actions_dir: Path, action_id: str) -> int:
    source_action_id = resolve_source_action(action_id)
    try:
        f_start, f_end = get_action_render_trim(source_action_id, project_root=PROJECT_ROOT)
        return max(1, int(f_end) - int(f_start) + 1)
    except Exception:
        pass
    try:
        cfg_path = resolve_action_path(actions_dir, source_action_id)
        if cfg_path.is_file():
            data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            timing = data.get("timing") or {}
            f_start = int(timing.get("frame_start", 0))
            f_end = int(timing.get("frame_end", f_start))
            return max(1, f_end - f_start + 1)
    except Exception:
        pass
    return 1


def group_action_jobs_by_player(
    action_jobs: List[Dict[str, Any]],
    face_mode: str,
    badge_mode: str = "stylized",
    force_blender: bool = False,
) -> List[Dict[str, Any]]:
    """
    Groups per-(player, action) jobs into ONE batched multi-action Blender job per
    (club_id, kit_id, player_id) using `action_ids` + `views_by_action`.
    Boots Blender only once per unique player+kit in the scene!
    """
    grouped: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for job in action_jobs:
        club_id = str(job.get("club_id") or "").strip()
        kit_id = str(job.get("kit_id") or "home").strip()
        player_id = str(job.get("player_id") or "").strip()
        raw_action_id = str(job.get("action_id") or "").strip()
        action_id = resolve_source_action(raw_action_id)
        views = [str(v).strip() for v in (job.get("views") or []) if str(v).strip()]
        if not player_id or not action_id:
            continue

        key = (club_id, kit_id, player_id)
        if key not in grouped:
            grouped[key] = {
                "job_type": "action",
                "key": "action",
                "player_id": player_id,
                "club_id": club_id,
                "kit_id": kit_id,
                "action_ids": [],
                "views_by_action": {},
                "face_mode": normalize_face_mode(face_mode),
                "badge_mode": badge_mode,
                "force": bool(force_blender),
                "image_format": "webp",
            }
        entry = grouped[key]
        if action_id not in entry["action_ids"]:
            entry["action_ids"].append(action_id)
        existing_views = set(entry["views_by_action"].get(action_id, []))
        existing_views.update(views)
        entry["views_by_action"][action_id] = sorted(existing_views)

    # Set fallback top-level views union for backward compatibility
    batches: List[Dict[str, Any]] = []
    for entry in grouped.values():
        all_views = sorted({v for vlist in entry["views_by_action"].values() for v in vlist})
        if all_views:
            entry["views"] = all_views
        batches.append(entry)
    return batches


def filter_cached_player_batches(
    batches: List[Dict[str, Any]],
    actions_output_dir: Path,
    actions_dir: Path,
    force_blender: bool = False,
    players_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Fast pre-flight cache check: separates batches that still need Blender rendering
    from batches whose required views/frames are already present in `actions_output_dir`.
    Note: cmd_action.py performs full metadata/hash validation inside Blender too.
    """
    if force_blender:
        return list(batches), []

    pending: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    eff_players_dir = players_dir or (PROJECT_ROOT / "config" / "players")

    for batch in batches:
        club_id = batch["club_id"]
        kit_id = batch["kit_id"]
        player_id = batch["player_id"]
        views_by_action = batch.get("views_by_action") or {}
        player_role = ""
        try:
            p_cfg_path = resolve_ssot_player_cfg_path(PROJECT_ROOT, eff_players_dir, player_id, club_id=club_id)
            if p_cfg_path.is_file():
                p_cfg = json.loads(p_cfg_path.read_text(encoding="utf-8-sig"))
                player_role = str(p_cfg.get("role") or p_cfg.get("position") or "")
        except Exception:
            pass

        needs_render = False
        for raw_act_id in batch["action_ids"]:
            act_id = resolve_source_action(raw_act_id)
            eff_kit = _effective_kit_for_action(kit_id, act_id, player_role=player_role)
            expected = _expected_action_frames(actions_dir, act_id)
            req_views = views_by_action.get(raw_act_id) or views_by_action.get(act_id) or batch.get("views") or []
            for v in req_views:
                cam_dir = (
                    actions_output_dir / club_id / eff_kit / player_id / act_id / v
                    if club_id
                    else actions_output_dir / player_id / act_id / v
                )
                if not cam_dir.is_dir():
                    needs_render = True
                    break
                n_frames = sum(1 for f in cam_dir.iterdir() if f.suffix.lower() in (".webp", ".png"))
                if n_frames < expected:
                    needs_render = True
                    break
            if needs_render:
                break

        if needs_render:
            pending.append(batch)
        else:
            skipped.append(batch)

    return pending, skipped


def _run_subprocess(cmd: List[str], env: Dict[str, str], label: str) -> None:
    print(f"  -> [{label}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, cwd=str(PROJECT_ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] failed with exit code {proc.returncode}")


def _run_blender_batch(
    batch: Dict[str, Any],
    batch_job_path: Path,
    paths_cfg: Dict[str, Any],
    paths_json: Path,
    gpu_backend: str,
    threads_per_worker: int,
    env: Dict[str, str],
    debug: bool = False,
) -> Tuple[str, float]:
    # Fail-fast SSOT guard: never write batch job or launch Blender for archived/alias actions
    for aid in batch.get("action_ids") or []:
        assert_renderable_action(aid, project_root=PROJECT_ROOT)

    t0 = time.perf_counter()
    batch_job_path.parent.mkdir(parents=True, exist_ok=True)
    batch_job_path.write_text(json.dumps(batch, indent=2, ensure_ascii=False), encoding="utf-8")

    blender_exe = paths_cfg.get("blender_exe") or os.environ.get("OVERTURBO_BLENDER_EXE") or "blender"
    blend_file = (paths_cfg.get("blend_files") or {}).get("action") or str(PROJECT_ROOT / "blender" / "player.blend")
    run_job_py = paths_cfg.get("engine_run_py") or str(PROJECT_ROOT / "engine" / "run_job.py")
    scene_map = paths_cfg.get("scene_map_json") or str(PROJECT_ROOT / "config" / "scene_map.json")

    cmd = build_blender_worker_command(
        blender_exe=blender_exe,
        blend_file=blend_file,
        run_job_py=run_job_py,
        job_file=batch_job_path,
        paths_config_file=paths_json,
        scene_map_file=scene_map,
        threads_per_worker=threads_per_worker,
        gpu_backend=gpu_backend,
        debug=debug,
    )
    tag = f"{batch['club_id']}/{batch['kit_id']}/{batch['player_id']} ({len(batch['action_ids'])} actions)"
    print(f"  [BLENDER][START] {tag}", flush=True)
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    # Surface key diagnostic/warning lines even on rc=0 (never swallow shader/face warnings)
    combined_lines = (proc.stdout or "").splitlines() + (proc.stderr or "").splitlines()
    for line in combined_lines:
        if any(tok in line for tok in ("[FACE][", "[HAIR-POLISH][", "[ACTION][", "[BOOTS][", "[SKIP]", "[ERROR]", "Traceback")):
            print(f"    {line}", flush=True)

    if proc.returncode != 0:
        tail = "\n".join(combined_lines[-40:])
        raise RuntimeError(f"Blender batch failed for {tag} (rc={proc.returncode}):\n{tail}")

    elapsed = time.perf_counter() - t0
    print(f"  [BLENDER][DONE]  {tag} in {elapsed:.1f}s", flush=True)
    return tag, elapsed


def process_playbook_file(
    playbook_path: Path,
    paths_json: Path,
    face_mode: str = "stylized",
    badge_mode: str = "stylized",
    gpu_backend: str = "opengl",
    workers: int = 4,
    threads_per_worker: int = 0,
    output_dir: Optional[Path] = None,
    force_blender: bool = False,
    dry_run: bool = False,
    debug: bool = False,
) -> Dict[str, Any]:
    """Runs the complete 4-stage pipeline for a single Playbook JSON."""
    t_total = time.perf_counter()
    eff_face_mode = normalize_face_mode(face_mode)
    paths_cfg = load_paths_config(paths_json, face_mode=eff_face_mode)
    actions_output_dir = resolve_actions_output_dir(paths_cfg, face_mode=eff_face_mode)
    actions_dir = Path(paths_cfg["actions_dir"])

    run_id = f"{playbook_path.stem}_{int(time.time())}"
    work_dir = PROJECT_ROOT / "jobs" / "colab_runs" / run_id
    work_dir.mkdir(parents=True, exist_ok=True)

    timeline_path = work_dir / f"{playbook_path.stem}_timeline.json"
    action_jobs_dir = work_dir / "action_jobs"
    batch_jobs_dir = work_dir / "blender_batches"
    comp_job_path = work_dir / f"{playbook_path.stem}_composite.json"

    env = dict(os.environ)
    env["OVERTURBO_FACE_MODE"] = eff_face_mode
    existing_py_path = env.get("PYTHONPATH", "")
    py_entries = [str(PROJECT_ROOT), str(ENGINE_DIR)]
    if existing_py_path:
        py_entries.append(existing_py_path)
    env["PYTHONPATH"] = os.pathsep.join(py_entries)
    if force_blender:
        env["OVERTURBO_FORCE"] = "1"

    py_exe = sys.executable

    print("=" * 78, flush=True)
    print(f"[OverTurbo Video Pipeline] Playbook:  {playbook_path}", flush=True)
    print(f"  Face-Mode:   {eff_face_mode} (Cache: {actions_output_dir})", flush=True)
    print(f"  Badge-Mode:  {badge_mode} | GPU-Backend: {gpu_backend} | Workers: {workers}", flush=True)
    print("=" * 78, flush=True)

    # ── Stage 0/1: MatchEvent (optional) -> Playbook -> Timeline ──────────────
    prev_face_env = os.environ.get("OVERTURBO_FACE_MODE")
    os.environ["OVERTURBO_FACE_MODE"] = eff_face_mode
    try:
        compiled_pb, source_kind = compile_input_to_playbook(playbook_path, project_root=PROJECT_ROOT)
    finally:
        if prev_face_env is None:
            os.environ.pop("OVERTURBO_FACE_MODE", None)
        else:
            os.environ["OVERTURBO_FACE_MODE"] = prev_face_env

    effective_playbook_path = playbook_path
    if source_kind == "match_event":
        effective_playbook_path = work_dir / f"{playbook_path.stem}_compiled_playbook.json"
        effective_playbook_path.write_text(
            json.dumps(compiled_pb, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[0/4] MatchEventPayload ('{compiled_pb.get('playbook_type')}') -> Playbook kompiliert: "
            f"{effective_playbook_path.name}",
            flush=True,
        )

    print("[1/4] Playbook -> Timeline...", flush=True)
    _run_subprocess(
        [
            py_exe,
            str(PROJECT_ROOT / "engine" / "pipeline" / "playbook_to_timeline.py"),
            "--playbook",
            str(effective_playbook_path),
            "--out_timeline",
            str(timeline_path),
        ],
        env=env,
        label="Stage 1: playbook_to_timeline",
    )

    # ── Stage 2: Timeline -> Per-Action Jobs ──────────────────────────────────
    print("[2/4] Timeline -> Action-Jobs...", flush=True)
    _run_subprocess(
        [
            py_exe,
            str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_action.py"),
            "--timeline",
            str(timeline_path),
            "--paths",
            str(paths_json),
            "--out_dir",
            str(action_jobs_dir),
            "--face-mode",
            eff_face_mode,
        ],
        env=env,
        label="Stage 2: timeline_to_action",
    )

    raw_action_jobs = [
        json.loads(p.read_text(encoding="utf-8-sig"))
        for p in sorted(action_jobs_dir.glob("*.json"))
    ]
    batches = group_action_jobs_by_player(
        raw_action_jobs,
        face_mode=eff_face_mode,
        badge_mode=badge_mode,
        force_blender=force_blender,
    )
    pending_batches, skipped_batches = filter_cached_player_batches(
        batches,
        actions_output_dir=actions_output_dir,
        actions_dir=actions_dir,
        force_blender=force_blender,
        players_dir=Path(paths_cfg["players_dir"]),
    )

    print(
        f"  -> {len(raw_action_jobs)} Action-Jobs gebündelt in {len(batches)} Spieler-Batch(es): "
        f"{len(pending_batches)} zu rendern, {len(skipped_batches)} bereits gecacht.",
        flush=True,
    )
    for b in batches:
        status = "RENDER" if b in pending_batches else "CACHED"
        print(
            f"     [{status}] {b['club_id']} / {b['kit_id']} / {b['player_id']}: "
            f"actions={b['action_ids']} views={b.get('views_by_action')}",
            flush=True,
        )

    # ── Stage 3: Blender Headless 3D Action Renders ───────────────────────────
    if dry_run:
        print("[3/4] [DRY-RUN] Überspringe Blender 3D-Rendering.", flush=True)
    elif pending_batches:
        print(f"[3/4] Starte Blender 3D-Renders ({len(pending_batches)} Spieler-Batch(es), workers={workers})...", flush=True)
        eff_workers = max(1, min(int(workers), len(pending_batches)))
        if eff_workers == 1:
            for idx, batch in enumerate(pending_batches, 1):
                bp = batch_jobs_dir / f"batch_{idx:02d}_{batch['player_id']}.json"
                _run_blender_batch(
                    batch=batch,
                    batch_job_path=bp,
                    paths_cfg=paths_cfg,
                    paths_json=paths_json,
                    gpu_backend=gpu_backend,
                    threads_per_worker=threads_per_worker,
                    env=env,
                    debug=debug,
                )
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                futs = {}
                for idx, batch in enumerate(pending_batches, 1):
                    bp = batch_jobs_dir / f"batch_{idx:02d}_{batch['player_id']}.json"
                    futs[
                        pool.submit(
                            _run_blender_batch,
                            batch,
                            bp,
                            paths_cfg,
                            paths_json,
                            gpu_backend,
                            threads_per_worker,
                            env,
                            debug,
                        )
                    ] = batch["player_id"]
                for fut in as_completed(futs):
                    fut.result()
    else:
        print("[3/4] Alle 3D-Action-Sprites bereits im Dual-Cache — Blender übersprungen!", flush=True)

    # ── Stage 4: Timeline -> Composite Job -> FFmpeg MP4 ──────────────────────
    print("[4/4] Timeline -> Composite Job...", flush=True)
    _run_subprocess(
        [
            py_exe,
            str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_composite.py"),
            "--timeline",
            str(timeline_path),
            "--paths",
            str(paths_json),
            "--comp_out",
            str(comp_job_path),
            "--face-mode",
            eff_face_mode,
        ],
        env=env,
        label="Stage 4a: timeline_to_composite",
    )

    comp_job = json.loads(comp_job_path.read_text(encoding="utf-8-sig"))
    out_mp4 = Path(comp_job["out_mp4"])
    final_mp4 = out_mp4

    # Read-only Pre-Flight-Steckbrief + CATALOG_SHA (immer in --dry-run und Normal-Run)
    preflight_dict: Optional[Dict[str, Any]] = None
    try:
        from engine.pipeline.core.preflight_audit import audit_scene_artifacts
        tl_loaded = json.loads(timeline_path.read_text(encoding="utf-8-sig")) if timeline_path.is_file() else None
        expect_sha = os.environ.get("OVERTURBO_EXPECT_CATALOG_SHA", "").strip()[:12] or None
        pf_rep = audit_scene_artifacts(
            comp_job=comp_job,
            timeline=tl_loaded,
            playbook=compiled_pb,
            project_root=PROJECT_ROOT,
            check_assets=True,
            expect_catalog_sha=expect_sha,
        )
        print(pf_rep.format_brief(), flush=True)
        preflight_dict = pf_rep.to_dict()
    except Exception as _pf_err:
        print(f"[PREFLIGHT] WARN: Audit uebersprungen: {_pf_err}", flush=True)

    if dry_run:
        print(f"  [DRY-RUN] Composite-Job validiert: {comp_job_path}", flush=True)
        print(f"  [DRY-RUN] Geplante MP4-Ausgabe:   {out_mp4}", flush=True)
    else:
        print("[4/4] Starte FFmpeg Composite -> MP4...", flush=True)
        _run_subprocess(
            [
                py_exe,
                str(PROJECT_ROOT / "engine" / "worker_composite_layers.py"),
                "--job",
                str(comp_job_path),
                "--paths",
                str(paths_json),
            ],
            env=env,
            label="Stage 4b: worker_composite_layers",
        )
        if output_dir is not None and out_mp4.is_file():
            output_dir.mkdir(parents=True, exist_ok=True)
            dest = output_dir / out_mp4.name
            shutil.copy2(out_mp4, dest)
            final_mp4 = dest
            print(f"[OK] MP4 exportiert nach: {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
        elif out_mp4.is_file():
            print(f"[OK] MP4 fertig: {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)

    elapsed_total = time.perf_counter() - t_total
    print(f"[DONE] {playbook_path.name} abgeschlossen in {elapsed_total:.1f}s", flush=True)

    return {
        "playbook": str(playbook_path),
        "timeline": str(timeline_path),
        "composite_job": str(comp_job_path),
        "face_mode": eff_face_mode,
        "batches_total": len(batches),
        "batches_pending": len(pending_batches),
        "batches_cached": len(skipped_batches),
        "out_mp4": str(final_mp4),
        "dry_run": dry_run,
        "elapsed_s": round(elapsed_total, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="OverTurbo End-to-End Playbook/Action JSON -> 3D Stylized Blender -> MP4 Video Runner"
    )
    ap.add_argument(
        "--input",
        required=True,
        help="Pfad zu einer einzelnen Playbook-JSON oder einem Input-Ordner (z.B. /content/drive/MyDrive/Overturbo_Input)",
    )
    ap.add_argument(
        "--output-dir",
        default=None,
        help="Optionaler Zielordner für fertige MP4s (z.B. /content/drive/MyDrive/Overturbo_Output)",
    )
    ap.add_argument(
        "--archive-dir",
        default=None,
        help="Optionaler Archiv-Ordner, in den erfolgreich verarbeitete Input-JSONs verschoben werden",
    )
    ap.add_argument(
        "--paths",
        default=str(PROJECT_ROOT / "config" / "paths_config.json"),
        help="Pfad zur paths_config.json",
    )
    ap.add_argument(
        "--face-mode",
        choices=["photo", "stylized"],
        default="stylized",
        help="Gesichts- & Dual-Cache-Modus (Default: stylized -> assets/actions_stylized)",
    )
    ap.add_argument(
        "--badge-mode",
        choices=["stylized", "official"],
        default="stylized",
        help="Wappen-Modus (Default: stylized -> assets/badges/stylized/)",
    )
    ap.add_argument(
        "--gpu-backend",
        choices=["opengl", "vulkan", "auto"],
        default="opengl",
        help="Blender GPU-Backend (Default: opengl fuer Google Colab L4)",
    )
    ap.add_argument("--workers", type=int, default=4, help="Parallele Blender-Instanzen (Default: 4)")
    ap.add_argument("--threads-per-worker", type=int, default=0, help="Blender CPU-Threads pro Worker (0 = Auto)")
    ap.add_argument("--force-blender", action="store_true", help="3D-Action-Cache ignorieren und neu rendern")
    ap.add_argument("--dry-run", action="store_true", help="Nur Timeline, Action-Plan & Composite-Job validieren (kein Blender/FFmpeg)")
    ap.add_argument("--watch", action="store_true", help="Input-Ordner dauerhaft überwachen (Colab-Worker-Modus)")
    ap.add_argument("--poll-interval", type=float, default=5.0, help="Poll-Intervall in Sekunden bei --watch")
    ap.add_argument("--debug", action="store_true", help="Verbose Blender-Logs aktivieren")
    args = ap.parse_args()

    input_path = Path(args.input)
    paths_json = Path(args.paths)
    output_dir = Path(args.output_dir) if args.output_dir else None
    archive_dir = Path(args.archive_dir) if args.archive_dir else None

    seen_mtime: Dict[Path, float] = {}

    while True:
        files = _collect_input_jsons(input_path)
        if not files and not args.watch:
            print(f"[INFO] Keine JSON-Dateien in '{input_path}' gefunden.", flush=True)
            return 0

        for jf in files:
            mtime = jf.stat().st_mtime
            if args.watch and seen_mtime.get(jf) == mtime:
                continue
            try:
                process_playbook_file(
                    playbook_path=jf,
                    paths_json=paths_json,
                    face_mode=args.face_mode,
                    badge_mode=args.badge_mode,
                    gpu_backend=args.gpu_backend,
                    workers=args.workers,
                    threads_per_worker=args.threads_per_worker,
                    output_dir=output_dir,
                    force_blender=args.force_blender,
                    dry_run=args.dry_run,
                    debug=args.debug,
                )
                seen_mtime[jf] = mtime
                if archive_dir is not None and not args.dry_run:
                    archive_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(jf), str(archive_dir / jf.name))
            except Exception as exc:
                print(f"[ERROR] Verarbeitung fehlgeschlagen für '{jf}': {exc}", file=sys.stderr, flush=True)
                if not args.watch:
                    return 1
                seen_mtime[jf] = mtime

        if not args.watch:
            break
        time.sleep(max(1.0, float(args.poll_interval)))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
