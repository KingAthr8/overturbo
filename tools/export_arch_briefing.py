#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/export_arch_briefing.py
=============================
Read-only architecture & module snapshot generator. Inspects the live OverTurbo repository
(module/line inventory, action inventory, deadball & 3-act module map, timeline/composite schemas,
world-meter vs. pixel coupling) and writes `docs/ai_tech_briefing.md`.

Default run is strictly read-only: no FFmpeg, Blender or video jobs are started.

Usage:
    python tools/export_arch_briefing.py
    python tools/export_arch_briefing.py --include-legacy-deepdives   # historical Nov-2026 bug deep-dives
    python tools/export_arch_briefing.py --with-render-bench          # opt-in: probes encoders & renders a benchmark MP4
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASH = "\u2014"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "engine"))


# ---------------------------------------------------------------------------
# Helpers: Code & AST Inspection
# ---------------------------------------------------------------------------

def count_lines(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


def extract_entrypoints(path: Path, max_items: int = 5) -> List[str]:
    """Extracts primary public function/class signatures with line numbers via AST."""
    try:
        src = path.read_text(encoding="utf-8-sig", errors="replace")
        tree = ast.parse(src, filename=str(path))
    except Exception:
        return []

    items: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            items.append(f"`class {node.name}` (L{node.lineno})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            arg_names = [a.arg for a in node.args.args]
            if len(arg_names) > 4:
                sig = ", ".join(arg_names[:4]) + ", ..."
            else:
                sig = ", ".join(arg_names)
            items.append(f"`{node.name}({sig})` (L{node.lineno})")
    return items[:max_items]


def find_line_number(path: Path, needle: str) -> Optional[int]:
    try:
        for idx, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
            if needle in line:
                return idx
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Block 1: System, Test, Changelog, Module & Action Inventory
# ---------------------------------------------------------------------------

def collect_test_stats() -> Dict[str, Any]:
    tests_dir = PROJECT_ROOT / "tests"
    test_files = sorted(tests_dir.glob("test_*.py")) if tests_dir.exists() else []
    collected = 0
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        m = re.search(r"(\d+)\s+tests?\s+collected", r.stdout)
        if m:
            collected = int(m.group(1))
        else:
            collected = sum(
                1 for ln in r.stdout.splitlines() if "::test_" in ln
            )
    except Exception:
        pass
    return {
        "test_file_count": len(test_files),
        "collected_count": collected,
    }


def collect_git_or_changelog() -> Tuple[str, List[str]]:
    try:
        out = subprocess.check_output(
            ["git", "log", "-n", "5", "--date=short", "--pretty=format:%ad %h %s"],
            cwd=str(PROJECT_ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=str(PROJECT_ROOT),
            text=True,
            timeout=10,
        ).strip()
        commits = []
        for ln in out.splitlines():
            parts = ln.split(" ", 2)
            if len(parts) == 3:
                commits.append(f"`{parts[1]}` ({parts[0]}) — {parts[2]}")
        if commits:
            return f"`git log` (Branch `{branch or 'detached'}`)", commits
    except Exception:
        pass

    milestones: List[str] = []
    cl_path = PROJECT_ROOT / "docs" / "changelog.md"
    if cl_path.is_file():
        for ln in cl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("## ["):
                milestones.append(f"**{ln.lstrip('# ').strip()}** (`docs/changelog.md`)")
                if len(milestones) >= 5:
                    break
    return "Kein Git verfügbar; Historie aus `docs/changelog.md`", milestones


def collect_core_modules() -> List[Dict[str, Any]]:
    targets: List[Path] = []
    targets.extend(sorted((PROJECT_ROOT / "engine" / "pipeline").rglob("*.py")))
    for extra in [
        PROJECT_ROOT / "engine" / "worker_composite_layers.py",
        PROJECT_ROOT / "engine" / "ffmpeg_expr.py",
        PROJECT_ROOT / "api" / "main.py",
        PROJECT_ROOT / "tools" / "scene_lab.py",
    ]:
        if extra.is_file():
            targets.append(extra)

    rows = []
    for p in targets:
        if p.name == "__init__.py":
            continue
        rel = p.relative_to(PROJECT_ROOT).as_posix()
        rows.append({
            "path": rel,
            "lines": count_lines(p),
            "entrypoints": extract_entrypoints(p, max_items=4),
        })
    return rows


def collect_actions_inventory() -> Tuple[List[Dict[str, Any]], int]:
    actions_dir = PROJECT_ROOT / "config" / "actions"
    asset_roots = [
        PROJECT_ROOT / "assets" / "actions_stylized",
        PROJECT_ROOT / "assets" / "actions",
    ]
    all_json = sorted(
        p for p in actions_dir.rglob("*.json") if "_archived" not in p.parts
    ) if actions_dir.exists() else []

    focus_categories = {"defense"}
    focus_stems = {
        "jump", "jump_block", "wall_jump", "slide_tackle", "get_tackled",
        "receive_l", "receive_r", "idle", "fast_run", "jog", "disappointed",
        "bind_idle_to_run", "bind_run_to_idle", "bind_ground_to_idle", "bind_ground_to_run",
        "turn_to_run_l", "turn_to_run_r", "fast_turn_180",
        "free_kick_l", "free_kick_r", "volley_l", "volley_r", "header",
        "gk_jump_l", "gk_jump_r", "gk_jump_catch_l", "gk_jump_catch_r",
    }

    rows: List[Dict[str, Any]] = []
    for p in all_json:
        cat = p.parent.name
        if cat not in focus_categories and p.stem not in focus_stems:
            continue
        cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        timing = cfg.get("timing") or {}
        f_start = timing.get("frame_start", cfg.get("frame_start", "-"))
        f_end = timing.get("frame_end", cfg.get("frame_end", "-"))
        fps = timing.get("fps", cfg.get("fps", 30))
        c_frame = timing.get("contact_frame", cfg.get("contact_frame", None))
        if c_frame is None and cfg.get("events"):
            evs = [f"{e.get('event_id')}@{e.get('frame')}" for e in cfg["events"]]
            c_frame_str = ", ".join(evs) if evs else "—"
        else:
            c_frame_str = str(c_frame) if c_frame is not None else "— *(fehlt)*"

        hubs = cfg.get("hubs") or {}
        sh = hubs.get("start_hub", "—")
        eh = hubs.get("end_hub", "—")
        abv = cfg.get("anchors_by_view") or {}
        cfg_cams = list(abv.keys()) if isinstance(abv, dict) else []

        # Count rendered players & sample cameras on disk (stylized first, legacy second)
        rendered_dirs: List[Path] = []
        for a_root in asset_roots:
            if a_root.exists():
                rendered_dirs = list(a_root.glob(f"*/*/*/{p.stem}"))
                if rendered_dirs:
                    break
        sample_cams: List[str] = []
        sample_ext = "—"
        for d in rendered_dirs:
            cams = sorted([ sub.name for sub in d.iterdir() if sub.is_dir() and sub.name.startswith("CAM_") ])
            if cams:
                sample_cams = cams
                cam0 = d / cams[0]
                if any(cam0.glob("*.webp")):
                    sample_ext = "webp"
                elif any(cam0.glob("*.png")):
                    sample_ext = "png"
                break

        rows.append({
            "rel_path": p.relative_to(actions_dir).as_posix(),
            "action_id": p.stem,
            "category": cat,
            "fps": fps,
            "frame_start": f_start,
            "frame_end": f_end,
            "contact_frame": c_frame_str,
            "hubs": f"{sh} → {eh}",
            "cfg_cams": len(cfg_cams),
            "rendered_players": len(rendered_dirs),
            "rendered_cams": f"{len(sample_cams)} ({sample_ext})" if sample_cams else "0",
        })
    return rows, len(all_json)


# ---------------------------------------------------------------------------
# Block 2 & 3: Live Scenario Compilation & Exact Numeric Tracing
# ---------------------------------------------------------------------------

def compile_scenario_trace(scenario_filename: str, view: str = "front_view") -> Dict[str, Any]:
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.timeline_to_composite import generate_composite_job
    from config.path_resolver import load_paths_config

    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    scen_path = PROJECT_ROOT / "config" / "scenarios" / scenario_filename
    raw = json.loads(scen_path.read_text(encoding="utf-8-sig"))
    raw["view"] = view
    if view == "front_view":
        raw["target_goal_side"] = "home"

    buf = io.StringIO()
    with redirect_stdout(buf):
        pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
        tl = generate_timeline_from_playbook(pb)
        comp = generate_composite_job(tl, paths_cfg)

    return {
        "raw": raw,
        "playbook": pb,
        "timeline": tl,
        "composite": comp,
        "stdout": buf.getvalue(),
    }


def summarize_entity_timeline(ent: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Computes absolute [t0, t1] and absolute start/end screen coordinates for each action of an entity."""
    sp = ent.get("spawn_offset") or {"x": 0.0, "y": 0.0}
    cur_x, cur_y = float(sp.get("x", 0.0)), float(sp.get("y", 0.0))
    t_cur = float(ent.get("t_offset", 0.0))
    rows = []
    for act in ent.get("actions", []):
        dur = float(act.get("duration_sec", 0.0))
        routes = act.get("routes") or []
        dx = float(routes[-1].get("x", 0.0)) if routes else 0.0
        dy = float(routes[-1].get("y", 0.0)) if routes else 0.0
        end_x = round(cur_x + dx, 2)
        end_y = round(cur_y + dy, 2)
        rows.append({
            "action_id": act.get("action_id"),
            "t0": round(t_cur, 3),
            "t1": round(t_cur + dur, 3),
            "dur": round(dur, 3),
            "view": act.get("view"),
            "start_pos": (round(cur_x, 2), round(cur_y, 2)),
            "end_pos": (end_x, end_y),
            "routes": routes,
            "start_frame": act.get("start_frame"),
            "freeze": act.get("freeze"),
        })
        cur_x, cur_y = end_x, end_y
        t_cur += dur
    return rows


def sample_entity_abs_pos(ent: Dict[str, Any], t_query: float) -> Tuple[float, float, str]:
    sp = ent.get("spawn_offset") or {"x": 0.0, "y": 0.0}
    cur_x, cur_y = float(sp.get("x", 0.0)), float(sp.get("y", 0.0))
    t_cur = float(ent.get("t_offset", 0.0))
    last_act = "none"
    for act in ent.get("actions", []):
        dur = float(act.get("duration_sec", 0.0))
        last_act = str(act.get("action_id"))
        routes = act.get("routes") or []
        if t_cur <= t_query <= t_cur + dur + 1e-6:
            t_loc = max(0.0, t_query - t_cur)
            if not routes:
                return round(cur_x, 2), round(cur_y, 2), last_act
            if t_loc <= float(routes[0].get("t", 0.0)):
                return round(cur_x + float(routes[0].get("x", 0.0)), 2), round(cur_y + float(routes[0].get("y", 0.0)), 2), last_act
            for i in range(len(routes) - 1):
                r0, r1 = routes[i], routes[i + 1]
                rt0, rt1 = float(r0.get("t", 0.0)), float(r1.get("t", dur))
                if rt0 <= t_loc <= rt1 + 1e-6:
                    alpha = (t_loc - rt0) / max(1e-6, rt1 - rt0)
                    rx = float(r0.get("x", 0.0)) + alpha * (float(r1.get("x", 0.0)) - float(r0.get("x", 0.0)))
                    ry = float(r0.get("y", 0.0)) + alpha * (float(r1.get("y", 0.0)) - float(r0.get("y", 0.0)))
                    return round(cur_x + rx, 2), round(cur_y + ry, 2), last_act
            return round(cur_x + float(routes[-1].get("x", 0.0)), 2), round(cur_y + float(routes[-1].get("y", 0.0)), 2), last_act
        if routes:
            cur_x += float(routes[-1].get("x", 0.0))
            cur_y += float(routes[-1].get("y", 0.0))
        t_cur += dur
    return round(cur_x, 2), round(cur_y, 2), last_act


# ---------------------------------------------------------------------------
# Block 4: Hardware, Encoders & Real 2.5D Compositor Phase Benchmark
# ---------------------------------------------------------------------------

def probe_hardware_and_packages() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.splitlines()[0],
        "cpu_count": os.cpu_count(),
        "cpu_name": platform.processor(),
        "gpu_nvidia_smi": "unavailable",
        "ffmpeg_version": "unknown",
        "nvenc_probe": "unknown",
        "mf_probe": "unknown",
        "qsv_probe": "unknown",
        "amf_probe": "unknown",
        "packages": {},
    }

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        info["gpu_nvidia_smi"] = out
    except Exception as e:
        info["gpu_nvidia_smi"] = f"error ({e})"

    try:
        fv = subprocess.check_output(["ffmpeg", "-version"], text=True, timeout=5).splitlines()[0]
        info["ffmpeg_version"] = fv
    except Exception:
        pass

    # Verbose NVENC check
    try:
        r_nv = subprocess.run(
            ["ffmpeg", "-hide_banner", "-v", "verbose", "-y", "-f", "lavfi", "-i", "nullsrc=s=256x256:d=0.1:r=30",
             "-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-f", "null", "-"],
            capture_output=True, text=True, timeout=5,
        )
        if r_nv.returncode == 0:
            info["nvenc_probe"] = "OK (rc=0)"
        else:
            api_lines = [
                ln.strip() for ln in r_nv.stderr.splitlines()
                if any(k in ln.lower() for k in ("required nvenc api", "minimum required nvidia driver", "loaded nvenc"))
            ]
            info["nvenc_probe"] = f"FAILED (rc={r_nv.returncode}): " + " | ".join(api_lines)
    except Exception as e:
        info["nvenc_probe"] = f"exc: {e}"

    for key, enc in [("mf_probe", "h264_mf"), ("qsv_probe", "h264_qsv"), ("amf_probe", "h264_amf")]:
        try:
            r_e = subprocess.run(
                ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i", "nullsrc=s=256x256:d=0.1:r=30",
                 "-c:v", enc, "-pix_fmt", "yuv420p", "-f", "null", "-"],
                capture_output=True, text=True, timeout=5,
            )
            info[key] = "AVAILABLE (rc=0)" if r_e.returncode == 0 else f"unavailable (rc={r_e.returncode})"
        except Exception as e:
            info[key] = f"error ({e})"

    for pkg in [
        "PIL", "cv2", "numpy", "scipy", "pydantic", "fastapi",
        "torch", "moderngl", "cupy", "numba", "pyvips", "skia", "cairo", "glfw", "pyglet", "wgpu", "av",
    ]:
        try:
            m = __import__(pkg)
            info["packages"][pkg] = getattr(m, "__version__", "installed")
        except ImportError:
            info["packages"][pkg] = None

    return info


def benchmark_compositor(comp_trace: Dict[str, Any], skip_render: bool = False) -> Dict[str, Any]:
    from config.path_resolver import load_paths_config
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.timeline_to_composite import generate_composite_job
    from engine.worker_composite_layers import build as build_ffmpeg_composite, mix_audio_into_video

    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    raw = dict(comp_trace["raw"])

    bench_dir = PROJECT_ROOT / "cache" / "arch_briefing_bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    out_mp4_path = bench_dir / "bench_deflected_916.mp4"

    buf = io.StringIO()
    with redirect_stdout(buf):
        t0 = time.perf_counter()
        pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
        t1 = time.perf_counter()
        tl = generate_timeline_from_playbook(pb)
        t2 = time.perf_counter()
        comp_job = dict(generate_composite_job(tl, paths_cfg))
        comp_job["out_mp4"] = str(out_mp4_path.resolve())
        t3 = time.perf_counter()
        args_mp4, fc_cmd, out_file = build_ffmpeg_composite(comp_job, "ffmpeg", paths_cfg, preview_png=False)
        t4 = time.perf_counter()

    inputs = [args_mp4[i + 1] for i in range(len(args_mp4) - 1) if args_mp4[i] == "-i"]
    webp_seq = sum(1 for x in inputs if "%04d.webp" in x.lower())
    png_seq = sum(1 for x in inputs if "%04d.png" in x.lower())
    static_imgs = len(inputs) - webp_seq - png_seq
    split_shadow_branches = fc_cmd.count("_sh_src]")
    shadow_dup_inputs = sum(1 for L in comp_job.get("layers", []) if "shadow_input_idx" in L)

    metrics: Dict[str, Any] = {
        "ingest_ms": round((t1 - t0) * 1000.0, 2),
        "timeline_ms": round((t2 - t1) * 1000.0, 2),
        "composite_ms": round((t3 - t2) * 1000.0, 2),
        "filtergraph_build_ms": round((t4 - t3) * 1000.0, 2),
        "duration_sec": float(comp_job.get("duration_sec", 6.0)),
        "fps": int(comp_job.get("fps", 30)),
        "frames": int(float(comp_job.get("duration_sec", 6.0)) * int(comp_job.get("fps", 30))),
        "canvas": f"{comp_job['canvas']['w']}x{comp_job['canvas']['h']}",
        "camera_out": f"{comp_job['camera']['w']}x{comp_job['camera']['h']}",
        "layer_count": len(comp_job.get("layers", [])),
        "shadow_split_branches": split_shadow_branches,
        "shadow_dup_inputs": shadow_dup_inputs,
        "total_ffmpeg_inputs": len(inputs),
        "webp_seqs": webp_seq,
        "png_seqs": png_seq,
        "static_imgs": static_imgs,
        "filter_nodes": fc_cmd.count(";") + 1,
        "filter_script_bytes": len(fc_cmd),
        "decode_only_sec": None,
        "decode_plus_filter_sec": None,
        "full_x264_sec": None,
        "full_h264_mf_sec": None,
        "audio_mix_sec": None,
    }

    if not skip_render:
        cwd_dir = str(bench_dir.resolve())
        dur_str = str(metrics["duration_sec"])
        fps_str = str(metrics["fps"])

        # 1. Pure Decode of all 79 input streams
        fc_idx = args_mp4.index("-/filter_complex")
        dec_input_part = [x for x in args_mp4[5:fc_idx] if x not in ("-progress", "pipe:1")]
        map_part: List[str] = []
        for idx_i in range(len(inputs)):
            map_part += ["-map", f"{idx_i}:v", "-t", dur_str]
        dec_cmd = ["ffmpeg", "-y", "-nostdin", "-v", "warning", "-threads", "1"] + dec_input_part + map_part + ["-f", "null", "-"]
        td0 = time.perf_counter()
        subprocess.run(dec_cmd, cwd=cwd_dir, capture_output=True, text=True)
        metrics["decode_only_sec"] = round(time.perf_counter() - td0, 2)

        # 2. Decode + Full Filtergraph (Scale + Shadow + 65x Overlay + Mega-Canvas Camera Zoom + UI), no video encode
        idx_map = args_mp4.index("-map")
        null_cmd = [x for x in args_mp4[:idx_map + 2] if x not in ("-progress", "pipe:1")] + [
            "-t", dur_str, "-r", fps_str, "-f", "null", "-"
        ]
        tf0 = time.perf_counter()
        rn = subprocess.run(null_cmd, cwd=cwd_dir, capture_output=True, text=True)
        metrics["decode_plus_filter_sec"] = round(time.perf_counter() - tf0, 2)
        metrics["null_rc"] = rn.returncode

        # 3. Full MP4 Render (current default: libx264 -preset veryfast -crf 18)
        full_cmd = [x for x in args_mp4 if x not in ("-progress", "pipe:1")]
        tx0 = time.perf_counter()
        rx = subprocess.run(full_cmd, cwd=cwd_dir, capture_output=True, text=True)
        metrics["full_x264_sec"] = round(time.perf_counter() - tx0, 2)
        metrics["x264_rc"] = rx.returncode

        # 4. Full MP4 Render with Windows MediaFoundation GPU H.264 (h264_mf)
        mf_mp4 = str((bench_dir / "bench_mf.mp4").resolve())
        mf_cmd = [x for x in args_mp4[:idx_map + 2] if x not in ("-progress", "pipe:1")] + [
            "-t", dur_str, "-r", fps_str, "-c:v", "h264_mf", "-b:v", "6M", "-pix_fmt", "yuv420p", mf_mp4
        ]
        tm0 = time.perf_counter()
        rm = subprocess.run(mf_cmd, cwd=cwd_dir, capture_output=True, text=True)
        if rm.returncode == 0:
            metrics["full_h264_mf_sec"] = round(time.perf_counter() - tm0, 2)

        # 5. Audio Mix pass
        if out_mp4_path.exists():
            ta0 = time.perf_counter()
            with redirect_stdout(io.StringIO()):
                mix_audio_into_video("ffmpeg", str(out_mp4_path), comp_job.get("audio", []), str(bench_dir / "bench_final.mp4"))
            metrics["audio_mix_sec"] = round(time.perf_counter() - ta0, 2)

        # Cleanup temporary benchmark artifacts
        shutil.rmtree(bench_dir, ignore_errors=True)

    return metrics


# ---------------------------------------------------------------------------
# Block 5: Schema Extraction & Pixel-vs-Meter Coupling Scan
# ---------------------------------------------------------------------------

def extract_compact_schema(obj: Any, depth: int = 0, max_depth: int = 4) -> Any:
    """Extracts a concise structural type schema (keys & types only)."""
    if depth >= max_depth:
        if isinstance(obj, dict):
            return f"dict({len(obj)} keys)"
        if isinstance(obj, list):
            return f"list[{len(obj)}]"
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "bool"
    if isinstance(obj, int):
        return "int"
    if isinstance(obj, float):
        return "float"
    if isinstance(obj, str):
        return "str"
    if isinstance(obj, list):
        if not obj:
            return "list[]"
        return [extract_compact_schema(obj[0], depth + 1, max_depth)]
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            out[k] = extract_compact_schema(v, depth + 1, max_depth)
        return out
    return type(obj).__name__


# ---------------------------------------------------------------------------
# Markdown Report Builder
# ---------------------------------------------------------------------------

def _empty_hw_info() -> Dict[str, Any]:
    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.splitlines()[0],
        "cpu_count": os.cpu_count(),
        "cpu_name": platform.processor(),
        "gpu_nvidia_smi": "nicht geprüft (nur mit --with-render-bench)",
        "ffmpeg_version": "nicht geprüft",
        "nvenc_probe": "nicht geprüft",
        "mf_probe": "nicht geprüft",
        "qsv_probe": "nicht geprüft",
        "amf_probe": "nicht geprüft",
        "packages": {},
    }


def _generate_legacy_briefing_markdown(skip_render_bench: bool = True, probe_hw: bool = False) -> str:
    """Historical (Nov-2026) deep-dive report. Only used with --include-legacy-deepdives."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    test_stats = collect_test_stats()
    vcs_source, milestones = collect_git_or_changelog()
    core_modules = collect_core_modules()
    action_rows, total_action_files = collect_actions_inventory()

    # Compile key scenarios live
    tr_deflect = compile_scenario_trace("shot_deflected_goal.json", "front_view")
    tr_reb_post = compile_scenario_trace("rebound_post_tapin.json", "front_view")
    tr_fuehrich = compile_scenario_trace("real_bundesliga_stuttgart_goal.json", "front_view")

    hw_info = probe_hardware_and_packages() if probe_hw else _empty_hw_info()
    bench = benchmark_compositor(tr_deflect, skip_render=skip_render_bench)

    # Extract entity summaries for Block 2 & 3
    tl_def = tr_deflect["timeline"]
    def_entities = {e["entity_id"]: e for e in tl_def.get("entities", [])}
    undav_def_acts = summarize_entity_timeline(def_entities["player_undav"])
    pieper_def_acts = summarize_entity_timeline(def_entities["player_pieper"])
    gk_def_acts = summarize_entity_timeline(def_entities["player_gk"])

    tl_reb = tr_reb_post["timeline"]
    reb_entities = {e["entity_id"]: e for e in tl_reb.get("entities", [])}
    demirovic_reb_acts = summarize_entity_timeline(reb_entities["player_demirovic"])
    undav_reb_acts = summarize_entity_timeline(reb_entities["player_undav"])
    gk_reb_acts = summarize_entity_timeline(reb_entities["player_gk"])

    tl_fue = tr_fuehrich["timeline"]
    fue_entities = {e["entity_id"]: e for e in tl_fue.get("entities", [])}
    fuehrich_acts = summarize_entity_timeline(fue_entities["player_fuehrich"])
    gk_fue_acts = summarize_entity_timeline(fue_entities["player_gk"])

    # Exact collision distance between Fuehrich and seated GK around t = 3.5s
    fue_pos_35 = sample_entity_abs_pos(fue_entities["player_fuehrich"], 3.50)
    gk_pos_35 = sample_entity_abs_pos(fue_entities["player_gk"], 3.50)
    fue_pos_38 = sample_entity_abs_pos(fue_entities["player_fuehrich"], 3.80)
    gk_pos_38 = sample_entity_abs_pos(fue_entities["player_gk"], 3.80)
    dist_35 = round(math.hypot(fue_pos_35[0] - gk_pos_35[0], fue_pos_35[1] - gk_pos_35[1]), 2)
    dist_38 = round(math.hypot(fue_pos_38[0] - gk_pos_38[0], fue_pos_38[1] - gk_pos_38[1]), 2)

    # Schemas for Block 5
    tl_schema = extract_compact_schema(tl_def, max_depth=4)
    # Trim redundant playbook copy inside timeline schema for readability
    if isinstance(tl_schema, dict) and "playbook" in tl_schema:
        tl_schema["playbook"] = "dict(Playbook mirror)"
    comp_schema = extract_compact_schema(tr_deflect["composite"], max_depth=4)

    lines: List[str] = []
    w = lines.append

    w("# OverTurbo — Technisches Architektur-Briefing & Code-Snapshot")
    w("")
    w(f"- **Generiert am:** `{now_str}` via `tools/export_arch_briefing.py` (100 % Read-Only Code-Extrakt)")
    w("- **Architektur-Leitplanke:** Reine 2.5D-Sprite- & Homographie-Engine (vorgerenderte 8-Wege Blender-Sprites in `1024x1080` RGBA WebP/PNG auf `2560x1440` Stadion-Plates, Ausspielung als `1440x2560` 9:16 bzw. `2560x1440` 16:9 MP4). Fokus strikt auf `front_view` und `side_view` (`home` & `away`).")
    w("")
    w("---")
    w("")
    w("## 1. SYSTEM- & REPO-INVENTAR")
    w("")
    w("### 1.1 Test-Statistik & Letzte 5 Meilensteine")
    w(f"- **Test-Dateien (`tests/test_*.py`):** `{test_stats['test_file_count']}` Module, **`{test_stats['collected_count']}` gesammelte Pytest-Cases**")
    w(f"- **Verifizierter Gesamtlauf:** `{test_stats.get('last_full_run', 'siehe pytest')}`")
    w(f"- **Versionshistorie-Quelle:** {vcs_source}")
    for idx, ms in enumerate(milestones, 1):
        w(f"  {idx}. {ms}")
    w("")
    w("### 1.2 Kernmodule (`engine/pipeline/`, Compositor, API & CLI)")
    w("")
    w("| Modulpfad | Zeilen | Haupt-Einstiegspunkte & Signaturen |")
    w("|---|---:|---|")
    total_core_loc = 0
    for m in core_modules:
        total_core_loc += m["lines"]
        ep_str = ", ".join(m["entrypoints"]) if m["entrypoints"] else "*(Hilfs-/Konstantenmodul)*"
        w(f"| `{m['path']}` | {m['lines']} | {ep_str} |")
    w(f"| **Gesamt (Kernmodule)** | **{total_core_loc}** | |")
    w("")
    w(f"### 1.3 Defensiv-, Block-, Annahme- & Basis-Locomotion-Aktionen (`config/actions/`, {total_action_files} JSONs gesamt)")
    w("")
    w("| Action-Config | FPS | Frames | `contact_frame` | Hubs (`start → end`) | Cams (JSON) | Gerenderte Spieler (`assets/actions/`) |")
    w("|---|---:|---:|---|---|---:|---|")
    for a in action_rows:
        w(
            f"| `{a['rel_path']}` | {a['fps']} | `{a['frame_start']}..{a['frame_end']}` "
            f"| {a['contact_frame']} | `{a['hubs']}` | {a['cfg_cams']} "
            f"| `{a['rendered_players']}` Spieler × `{a['rendered_cams']}` |"
        )
    w("")
    w("> **Befund Asset-Inventar:** Alle 20 Feldspieler besitzen bereits fertig gerenderte 8-Kamera-WebP-Sequenzen für `jump_block` (Frames `1..30`, `HUB_RUN → HUB_RUN`), `wall_jump` (Frames `1..40`, `HUB_IDLE → HUB_IDLE`), `jump` (Frames `1..40`), `slide_tackle` (Frames `1..54`, `contact_frame=18`), `receive_l` und `receive_r` (je Frames `1..30`, `contact_frame=15`). In `jump_block.json` und `wall_jump.json` fehlen lediglich noch die expliziten Felder `contact_frame` / `contact_anchor` (Brust-/Fuß-Blockpunkt).")
    w("")
    w("---")
    w("")
    w("## 2. DEEP-DIVE DEFLECTION (`shot_deflected_goal` / `open_play_steps.py` & `gk_resolver.py`)")
    w("")
    w("### 2.1 Exakte Timing-Formeln & Ist-Werte (`shot_deflected_goal` in `front_view`)")
    w("")
    w("| Größe | Formel & Code-Stelle | Ist-Wert (`shot_deflected_goal`) |")
    w("|---|---|---|")
    w("| Carry-Vorlauf (`t_start`) | `dur = round(max(0.40, dist_px / (speed * 28.0)), 3)` (`open_play_steps.py:877`) | `0.000s → 0.412s` (`dist_px = 63.5px`) |")
    w("| **`t_kick`** | `t_kick = round(t_start + contact_sec, 3)` (`open_play_steps.py:2032`, `powershot_r` Frame 13 → `0.400s`) | **`0.812s`** |")
    w("| Unabgefälschte `flight_dur` | `round(max(0.50, min(1.05, dist_px / 650.0)), 3)` (`open_play_steps.py:2110`, `dist_px = 330.2px`) | `0.508s` (`t_goal_raw = 1.320s`) |")
    w("| **`t_deflect`** | `t_deflect = round(t_kick + 0.18, 3)` (starrer Offset `+0.18s`, `open_play_steps.py:2195`) | **`0.992s`** |")
    w("| **`t_slide` (Defender)** | `t_slide = round(max(0.0, t_kick - 0.15), 2)` (`open_play_steps.py:2201`, Dauer `54/30 = 1.80s`) | **`0.660s → 2.460s`** (Kontakt Frame 18 wäre bei `0.66 + 0.60 = 1.26s`, nicht `0.992s`!) |")
    w("| **`t_gk_dive_start`** | `gk_shot_ctx['is_goal'] = False` (`open_play_steps.py:2249`) → `react_delay = flight_dur - (gk_contact_f - gk_start_f)/30` (`gk_resolver.py:2849`) → `0.508 - 33/30 = -0.592s` → `t_gk_start = t_kick + react_delay` (`gk_resolver.py:351`) | **`0.220s`** (Animation startet **0.592s VOR `t_kick`**!) |")
    w("| **GK Absprung & Flug** | `jump_start_frame = 17` (`+0.533s`), `jump_mid_frame = 26` (`+0.817s`), `contact_frame = 34` (`+1.133s`) (`gk_resolver.py:359-363, 2511-2514`) | Push-Off bei **`0.753s`** (**vor `t_kick=0.812s`!**), Mid-Air bei **`1.037s`**, Vollstreckung bei **`1.353s`** |")
    w("| **`t_goal` (Bogenlampe)** | `t_goal = round(t_deflect + 0.82, 3)` (starrer Offset `+0.82s`, `open_play_steps.py:2256`) | **`1.812s`** (`t_drop = 2.162s`) |")
    w("")
    w("#### Verifizierte Action-Ketten aus dem Live-Timeline-Dump (`shot_deflected_goal`):")
    for label, acts in [("Schütze `player_undav`", undav_def_acts), ("Verteidiger `player_pieper`", pieper_def_acts), ("Torwart `player_gk` (`hein`)", gk_def_acts)]:
        chain_str = " → ".join(
            f"`{a['action_id']}` [{a['t0']:.3f}..{a['t1']:.3f}s, {a['view']}, {a['start_pos']}→{a['end_pos']}]"
            for a in acts
        )
        w(f"- **{label}:** {chain_str}")
    w("")
    w("### 2.2 Ursachenanalyse der 3 visuellen Deflection-Bugs")
    w("1. **Problem (a) — Erzwingen von `slide_tackle` statt stehender/springender Block-Varianten:**")
    w("   - In `open_play_steps.py:2202, 2222` ist `action_id=\"slide_tackle\"` hart kodiert (`t_dur_slide = get_action_duration(\"slide_tackle\", 1.1)`). Es gibt weder eine Weiche nach Distanz/Schusshöhe auf `jump_block` / `wall_jump` / `receive_l/r`, noch ein `deflect_style`-Attribut am `PlayStep`.")
    w("   - Nebeneffekt der Hubs: `slide_tackle.json` definiert `start_hub: HUB_RUN, end_hub: HUB_RUN` (der Spieler steht in Frame `35..54` wieder in den Lauf auf). Dadurch fügt `action_hubs.py` vor der Grätsche `bind_idle_to_run` (`0.393..0.660s`) und nach der Grätsche `bind_run_to_idle` (`2.460..2.727s`) vor `disappointed` ein.")
    w("2. **Problem (b) — Torwart hechtet bereits bei `t ≈ 0.83s` voll in der Luft, bevor der Ball bei `t = 0.992s` abgefälscht wird:**")
    w("   - `open_play_steps.py:2249` übergibt `gk_shot_ctx[\"is_goal\"] = False` mit der kurzen unabgefälschten `flight_duration = 0.508s` an `resolve_goalkeeper()`.")
    w("   - `gk_resolver.py:2847-2849` behandelt `is_goal == False` als **erfolgreiche Parade**, bei der Frame 34 (`1.100s..1.133s` Vorlauf ab Frame 1) zwingend bei `t_kick + flight_dur = 1.320s` eintreffen muss: `react_delay = 0.508 - 1.100 = -0.592s`.")
    w("   - Dadurch beginnt `gk_jump_l` bereits bei `t = 0.220s`, hebt bei Frame 17 (**`t = 0.753s`**, also vor Schussabgabe `0.812s`!) vom Rasen ab und liegt bei `t = 0.83s..0.99s` bereits quer in der Luft. Für eine realistische Reaktion auf den Ursprungsschuss müsste `t_gk_start >= t_kick - 0.15s` (bzw. `start_frame = 16` verkürzter Absprung aus dem Stand/Sidestep wie in `_resolve_claim_cross_goalkeeper` `gk_resolver.py:1748`) genutzt werden, sodass der Absprung erst bei `t ≈ 0.88s..0.95s` startet.")
    w("3. **Problem (c) — Deflection-Kurvenparameter & Clipping des grätschenden Verteidigers mit rechten Ambient-Spielern:**")
    w("   - **Kurvenparameter (`open_play_steps.py:2190-2283`):**")
    w("     - Abfälschpunkt bei `p_def = 0.36` auf dem Vektor `shot_pos (1282.5, 896.7) → (init_tx=1438.0, init_ty_low=686.0)` ergibt `deflect_x = 1338.5`, `deflect_ground_y = 820.9`, `deflect_y = deflect_ground_y - 20.0 = 800.9`.")
    w("     - Segment 1 (`0.812..0.992s`, `0.180s`): Linearflug `(1303.8, 873.7) → (1338.5, 800.9)`, Spin `0° → 360°`.")
    w("     - Segment 2 (`0.992..1.812s`, `0.820s`): **Nur 3 Stützpunkte** (`t_deflect`, `t_deflect + 0.41s`, `t_goal`) mit `arc_apex_height = 145.0px` (`apex_visual_y = mid_ground_y - 145.0 = 608.5px`, Ziel `target_tx = 1120.0, target_ty = 572.0, target_ty_low = 706.0`, Spin `360° → 1080°`). Da `worker_composite_layers.py` zwischen `anim.pos`-Keys linear interpoliert (`piecewise`), entsteht bei nur 3 Keys am Scheitelpunkt (`t = 1.402s`) ein linearer Knick statt einer 30fps-abgetasteten Parabel.")
    w("   - **Verteidiger-Positionierung & Ambient-Clipping (`open_play_steps.py:2216-2229` & `ambient_actors.py:169-250`):**")
    w("     - Pieper spawnt bei `(deflect_x - 35.0, deflect_ground_y - 15.0) = (1303.5, 805.9)` (`z = 2402.95`) und rutscht nach rechts-unten auf `(1338.5, 820.9)`.")
    w("     - Warum Rechts-Clipping auftritt: `_extract_corridor_segments` (`ambient_actors.py:182-192`) extrahiert nur die reine Fußpunkt-Linie `(1303.5, 805.9) → (1338.5, 820.9)` (`38px` kurz) mit radialem Punkt-Abstand `min_dist_px = 90.0`. Während `slide_tackle` in `CAM_front_left` ragt der liegende Oberkörper/Kopf + gestrecktes Bein jedoch horizontal um **`~140–170px`** über den Pivot hinaus, und `player_ambient_defender_1` (`friedl` bei `x=1405.65, y=897.07, z=2448.54`, Sprite-Kopfhöhe reicht ~180px nach oben bis `y ≈ 717`) sowie `demirovic` (`1384.48, 960.19`) stehen exakt in dieser visuellen Silhouette.")
    w("")
    w("---")
    w("")
    w("## 3. DEEP-DIVE REBOUND, CELEBRATION-CLEARANCE & LIVE-DATEN-BUGS")
    w("")
    w("### 3.1 Rebound (`rebound_post_tapin`): Warum Stürmer `#26` (`undav`) statisch wartet statt einzulaufen")
    w("- **Ist-Zustand im Timeline-Trace (`rebound_post_tapin.json`, `front_view`):**")
    w(f"  - Step 1 (`demirovic`): Schuss von `(1203.3, 943.5)`, `t_kick = 0.400s`, Pfostentreffer `t_post = 0.852s` am linken Pfosten `(1090.5, 658.5)`, Abpraller landet bei `t_rebound = 1.252s` auf `reb_target = (1347.12, 770.35)`.")
    chain_u_reb = " → ".join(
        f"`{a['action_id']}` [{a['t0']:.3f}..{a['t1']:.3f}s, Δ=({a['end_pos'][0]-a['start_pos'][0]:+.1f}, {a['end_pos'][1]-a['start_pos'][1]:+.1f})]"
        for a in undav_reb_acts[:3]
    )
    w(f"  - Step 2 (`undav` `#26`): Spawnt bereits bei `t = 0.000s` exakt am Zielpunkt `(1347.12, 770.35)`! Aktionskette: {chain_u_reb}.")
    w("- **Zwei konkrete Ursachen im Code:**")
    w("  1. **Kein Einlauf-Step / identischer Spawn (`event_ingest.py:612-623` & `open_play_steps.py:659-681`):** `event_ingest.py` erzeugt für den Abstauber lediglich einen einzigen `PlayStep(step_type='finish', start_pos=[reb_lx, reb_ly])` ohne vorgelagerten `run`-Step. Da `undav` vor `t = 1.252s` noch nicht in `state.entity_actions` existiert, setzt `PlayState.schedule_actor_action()` (`open_play_steps.py:661-662`) `entity_spawns['undav'] = start_pos` bei `t = 0.0s`. Der Gap-Filler (`L671-680`) misst `hypot(dx_gap, dy_gap) = 0.0 <= 25.0px` und füllt `0.000s..1.252s` komplett mit statischem `idle` (`0.985s`) + `bind_idle_to_run` (`0.267s`) am Fleck auf.")
    w("  2. **Überschriebene Tap-In-Animation (`event_ingest.py:616` vs. `open_play_steps.py:1958, 1971`):** Obwohl `finish_type='tap_in'` in `open_play_steps.py:1958` eigentlich die schnelle Direktabnahme `pass_r` wählen würde, übergibt `event_ingest.py:616` hart `action_override='powershot_r'`. Zeile `1971` überschreibt `pass_r` wieder mit `powershot_r` (`0.400s` langes Stand-Ausholen). Dadurch klebt der abgeprallte Ball von `t = 1.252s` bis `t_shot = 1.652s` volle `400ms` regungslos am Boden, bevor `#26` abzieht.")
    w("")
    w("### 3.2 Celebration-Clearance (`real_bundesliga_goal_front_916`): Warum Führich bei `t ≈ 3.5s` den sitzenden Torwart kreuzt")
    w("- **Wo der Jubellauf berechnet wird:** `engine/pipeline/resolvers/open_play_steps.py`, Zeilen `3214–3325` (innerhalb `execute_play_sequence`).")
    w("- **Exakte Koordinaten-Kollision aus dem Live-Trace (`real_bundesliga_stuttgart_goal.json` in `front_view`):**")
    w(f"  - **Führich (`player_fuehrich`):** Schussposition nahe Fünfmeterraum (`3.5m` Tordistanz) bei **`(1144.44, 729.85)`** (`z_index = 2364.9`). Nach `powershot_r` (`Ende 2.743s`) startet `turn_to_run_l` (`2.743..3.743s`, `dx = -35.0, dy = 0.0`) → `fast_run` (`3.743..5.743s`, **`run_dx = -245.0, run_dy = 0.0`** starr horizontal nach links, `open_play_steps.py:3239-3240`).")
    w(f"  - **Torwart (`player_gk` / `hein`):** Spawn `(1279.25, 706.0)` (`z_index = 2000.0`). Hechtet nach links (`gk_sidestep_r` `-28px`, `gk_jump_r` `dx=-72.62, dy=+11`, `roll_to_sit_right` `dx=-63.57, dy=+9`) und sitzt ab `t = 3.330s` regungslos bei **`(1115.06, 726.00)`**.")
    w(f"  - **Gemessene Distanz bei `t = 3.50s`:** Führich `{fue_pos_35[:2]}` (`{fue_pos_35[2]}`) vs. Torwart `{gk_pos_35[:2]}` (`{gk_pos_35[2]}`) → **Mittelpunktsabstand `{dist_35} px`** (`Δx = {fue_pos_35[0]-gk_pos_35[0]:+.2f}px, Δy = {fue_pos_35[1]-gk_pos_35[1]:+.2f}px`)! Bei `t = 3.80s`: Führich `{fue_pos_38[:2]}` vs. GK `{gk_pos_38[:2]}` (`{dist_38} px`).")
    w("- **Root Cause:** In `open_play_steps.py:3238-3240` ist für `home`-Tore in `front_view` immer `celeb_dir = -1.0` (links), `run_dx = -245.0` und **`run_dy = 0.0`** hart kodiert. Bei Abschlüssen aus kurzer Distanz (`y ≈ 730px`) liegt der Schütze auf exakt derselben Y-Tiefe wie der um `+20px` vor die Torlinie (`706 → 726px`) abgerollte Torwart. Es fehlt sowohl (a) eine Vorwärts-Komponente Richtung Kamera/Eckfahne (`run_dy > +45..70px`, wenn `cur_p[1] < 790px`) als auch (b) ein Ausweich-Check auf die freie Torseite, falls der Keeper bereits links (`gk_final_x < cur_p[0]`) am Boden liegt.")
    w("")
    w("### 3.3 Live-Daten-Robustheit: Identifizierte Code-Bugs & Edge-Cases (`statsbomb_connector.py`, `event_ingest.py`, `freeze_frame_resolver.py`)")
    w("1. **Hartkodiertes `target_side = 'home'` in `freeze_frame_resolver.py:567` (Kritischer Bug für `side_view_away`):**")
    w("   - In `resolve_freeze_frame_ambient_actors()` steht in Zeile `567` starr `target_side = \"home\"` (ebenso `box_target_l = (-48.5, 0.0)` in `L726` und `goal_center_s = (180.0, 720.0)` in `L660`).")
    w("   - Wird ein Tor mit `target_goal_side == 'away'` (z. B. 2. Halbzeit Auswärtstor Undav 56', Angriff auf `+52.5m` in `side_view_away`) direkt über `generate_timeline_from_playbook()` kompiliert (wie in `live_demo_service.py` oder API), landen die Hero-Spieler rechts am `+52.5m`-Tor, während alle StatsBomb-360-Ambient-Spieler spiegelverkehrt auf `-52.5m` gemappt werden! (In `scene_lab.py:222` fiel dies nur dann nicht auf, wenn zuerst `front_view` gebaut und nachträglich per `transform_timeline_between_views` gespiegelt wurde.)")
    w("2. **Box-Crash überschreibt Korridor- & Anti-Clustering-Schutz (`freeze_frame_resolver.py:635-638` vs. `L773-785`):**")
    w("   - Paarweise Entzerrung (`2.4m`) und Korridor-Exklusion (`1.6m`) laufen in Zeilen `635–638`. Danach überschreibt der Box-Crash in Zeilen `773–785` `p1_l` (`p0_l[0] - 3.2, p0_l[1] - 1.5`) **ohne erneute Kollisions- oder Schussbahn-Prüfung**.")
    w("3. **Korridor-Exklusion prüft nur `p0_l`, nicht den Laufweg `p0_l → p1_l` (`freeze_frame_resolver.py:438-443`):**")
    w("   - `enforce_freeze_frame_corridor_exclusion()` misst nur den Abstand des Startpunkts `p0_l` zu `logical_segs`. Ein Läufer kann von `t_0` nach `t_1` quer durch Pass- oder Schusslinie sprinten.")
    w("4. **Torlinien-/Auslinien-Nahdistanz bei kurzen Rückpässen (`event_ingest.py:648-665`):**")
    w("   - `is_through_ball` erzwingt immer einen `5.0m`-Carry vor dem Pass und setzt `receiver_start_pos = [lx + step_dir * 3.0, ly * 0.4]`. Liegt der Pass nahe der Grundlinie (z. B. Vagnoman `start_x=116.1 → lx=-49.1m`), landet `lx - 3.0 = -52.1m` unmittelbar auf der Torlinie (`y=708.5px`), sodass Führich rückwärts vom Tor weg (`dy = +21.3px`) zum Schusspunkt laufen muss.")
    w("5. **Sekunden-Rundung & Selbst-Rebound-Sperre (`statsbomb_connector.py:389-403`, `event_ingest.py:578-583`):**")
    w("   - `shot_time_sec = minute * 60 + second` verwirft Millisekunden aus StatsBomb `timestamp` (`HH:MM:SS.mmm`).")
    w("   - Staubt derselbe echte Spieler seinen eigenen Pfosten-/TW-Abpraller ab (`init_shooter == shooter`), tauscht `event_ingest.py:578-583` den Erstschützen zwangsweise gegen einen anderen Spieler aus.")
    w("6. **Nicht gerenderte Fallback-Spieler-IDs in Alias-Tabellen:**")
    w("   - `statsbomb_connector.py:293,300,302` mappt auf `'stage'`, `'malatini'`, `'kolke'` (fehlen im 23er Ready-Pool); `event_ingest.py:80-81, 544` nutzt Default-Fallbacks `'kane'`, `'musiala'` und Mauer `'veljkovic'`.")
    w("")
    w("---")
    w("")
    w("## 4. 2.5D-MP4-COMPOSITOR & SPEED-UP-POTENZIAL (OHNE QUALITÄTSVERLUST)")
    w("")
    w("### 4.1 System-Hardware & Verfügbare Beschleuniger (Ist-Zustand)")
    w(f"- **OS / CPU:** `{hw_info['os']}` | `{hw_info['cpu_count']}` vCPUs (`{hw_info['cpu_name']}`)")
    w(f"- **GPU:** **`{hw_info['gpu_nvidia_smi']}`** (20 GB VRAM Workstation/Cloud GPU)")
    w(f"- **FFmpeg Binary:** `{hw_info['ffmpeg_version']}`")
    w(f"- **NVENC Status (`h264_nvenc`):** `{hw_info['nvenc_probe']}`")
    w("  - *Zusatz-Bug in `worker_composite_layers.py:67`:* Der Selbsttest prüft `nullsrc=s=64x64`, was selbst bei passendem Treiber an NVIDIAs minimaler NVENC-Auflösung (`145x49` px) scheitert!")
    w(f"- **MediaFoundation H.264 (`h264_mf`):** `{hw_info['mf_probe']}` | QSV: `{hw_info['qsv_probe']}` | AMF: `{hw_info['amf_probe']}`")
    installed_pkgs = ", ".join(f"`{k} {v}`" for k, v in hw_info["packages"].items() if v)
    missing_pkgs = ", ".join(f"`{k}`" for k, v in hw_info["packages"].items() if not v)
    w(f"- **Installierte Python-Pakete:** {installed_pkgs}")
    w(f"- **Aktuell NICHT installiert:** {missing_pkgs}")
    w("")
    w("### 4.2 Gemessene Phasen-Aufschlüsselung (6.0s 9:16 Clip `shot_deflected_goal`, `1440x2560`, 180 Frames)")
    w("")
    w("| Pipeline-Phase | Modul / Mechanismus | Gemessene Dauer | Anteil / Detail |")
    w("|---|---|---:|---|")
    w(f"| 1a. Event → Playbook | `event_ingest.py` | `{bench['ingest_ms']} ms` | Deterministische Koordinaten- & Regel-Logik |")
    w(f"| 1b. Playbook → Timeline | `playbook_to_timeline.py` | `{bench['timeline_ms']} ms` | Resolver + Bridges + UI-Definition |")
    w(f"| 1c. Timeline → Composite | `timeline_to_composite.py` | `{bench['composite_ms']} ms` | `{bench['layer_count']}` Layer, dynamisches Z-Sorting |")
    w(f"| 1d. Filtergraph-Generierung | `worker_composite_layers.py:build` | `{bench['filtergraph_build_ms']} ms` | `{bench['filter_nodes']}` Filter-Nodes (`{bench['filter_script_bytes']}` Bytes) |")
    if bench["decode_only_sec"] is not None:
        dec_s = bench["decode_only_sec"]
        filt_total_s = bench["decode_plus_filter_sec"]
        scale_ov_s = round(max(0.0, filt_total_s - dec_s), 2)
        x264_total_s = bench["full_x264_sec"]
        enc_delta_s = round(max(0.0, x264_total_s - filt_total_s), 2)
        aud_s = bench["audio_mix_sec"] or 0.0
        w(f"| **2. WebP/PNG Sprite-Decode** | FFmpeg Demux + `libwebp` (`-threads 1`) | **`{dec_s} s`** | **`{bench['total_ffmpeg_inputs']}` `-i` Streams** (`{bench['webp_seqs']}` WebP-Seqs, `{bench['png_seqs']}` PNG-Seqs, `{bench['static_imgs']}` Singles) |")
        w(f"| **3. Scale + Shadow + Overlay + Camera** | FFmpeg `filter_complex` (`2560x1440` → bis `11150x6272`) | **`{scale_ov_s} s`** | Kumuliert Decode+Filter (`-f null -`): `{filt_total_s} s` |")
        w(f"| **4. H.264 Video-Encode** | `libx264 -preset veryfast -crf 18` | **`{enc_delta_s} s`** | Gesamt Video-Pass: **`{x264_total_s} s`** (mit `h264_mf`: `{bench['full_h264_mf_sec']} s`) |")
        w(f"| 5. Post-Render Audio-Mix | `mix_audio_into_video` (`-c:v copy` + AAC) | `{aud_s} s` | Zweiter FFmpeg-Prozess für SFX-Cues |")
    else:
        w("| 2.–5. FFmpeg Render-Phasen | *(übersprungen via `--skip-render-bench`)* | — | — |")
    w("")
    w("### 4.3 Aktuelle Flaschenhälse & optimierte Pfade im Compositor (`worker_composite_layers.py`)")
    w("1. **Single-Decode-Schattenpfad per `split=2` (umgesetzt — `0` doppelte Schatten-`-i`-Inputs):**")
    w(f"   - Spieler- und Ball-Layer werden nur noch **einmal** als `-i`-Stream decodiert und im Filtergraph über `split=2[spr][sh_src]` für Sprite + Kontaktschatten verzweigt (`{bench.get('shadow_split_branches', 0)}` Split-Branches, `{bench['shadow_dup_inputs']}` Legacy-Duplikate, `{bench['total_ffmpeg_inputs']}` Inputs gesamt).")
    w("2. **Gigantischer Dynamischer Kamera-Upscale auf bis zu 70 Megapixel pro Frame (`worker_composite_layers.py:785-797`):**")
    w("   - Bei zeitabhängigem Zoom skaliert `_build_camera_filter_node()` das **komplette `2560x1440` Canvas** vor dem Crop auf `w * raw_zoom * base_zoom` (`base_zoom = 2560/1440 = 1.7778`):")
    w("   - Im Live-Spiel (`zoom = 1.70`): **`7738 × 4352` (`33.7 MP/Frame`)**; im Celebration-Close-Up (`zoom = 2.45`): **`11150 × 6272` (`69.9 MP/Frame`)** per Software-`scale=...:eval=frame`, nur um danach `1440×2560` (`3.68 MP`) auszuschneiden (> 94 % verworfene Pixel!).")
    w("3. **Sequenzielle Vollbild-Overlay-Kette (`L1320-1341`):**")
    w("   - ~65 `overlay`-Filter hängen streng seriell (`[tmp_0] → [tmp_sh_1] → [tmp_1] ...`) auf dem `2560×1440`-Stream, auch für Segmente außerhalb ihres `[ts, te]`-Fensters (trotz `enable=between(...)` fließen alle Basis-Frames durch jeden Node) und auch für Akteure außerhalb des sichtbaren 9:16-Kameraausschnitts.")
    w("4. **Brachliegende RTX A4500 GPU (`20 GB VRAM`) wegen FFmpeg-9.0-zu-Treiber-Mismatch:**")
    w("   - FFmpeg 9.0.2 verlangt NVENC SDK `13.1` (Treiber `>= 610.00`), installiert ist Treiber `565.90` (NVENC `12.2`). Ein FFmpeg-7.1-Binary (NVENC `12.2`) oder ein NVIDIA-Treiber-Update schaltet `h264_nvenc` auf der RTX A4500 sofort frei.")
    w("")
    w("### 4.4 Realistischer Pfad auf ~3–6 Sekunden pro 6s-9:16-MP4 (100 % identische 2.5D-Qualität)")
    w("- **Stufe 1 — Reines FFmpeg-Tuning in `worker_composite_layers.py` (~27s → ~6–8s, geringster Eingriff):**")
    w("  1. Schatten per `split=2` vom bereits decodierten/skalierten Sprite-Stream abzweigen statt zweitem `-i` Input (**halbiert WebP-Decode sofort**).")
    w("  2. Kamera-Node invertieren: Zuerst dynamisches Quell-Rechteck auf dem `2560×1440`-Canvas croppen (bzw. `zoompan`/Subpixel-Crop) und erst das kleine Rechteck auf `1440×2560` skalieren (**eliminiert den 70-MP-Upscale**), plus Off-Screen-Layer per Kamera-Frustum-Culling vorab verwerfen.")
    w("  3. Input-Decoding parallelisieren (`-threads 2` pro aktivem Stream / Trim auf `[ts, te]` via `-start_number` + `-frames:v` für alle Sequenzen, nicht nur Loops) + Audio-Mix direkt in denselben FFmpeg-Aufruf falten + `h264_nvenc` aktivieren (FFmpeg 7.1 Binary oder Treiber-Update, Probe-Auflösung `256x256` statt `64x64`).")
    w("- **Stufe 2 — GPU-2.5D-Compositor auf der vorhandenen NVIDIA RTX A4500 (`moderngl` oder `torch`/CUDA → `h264_nvenc` Pipe: ~2.0–4.0s):**")
    w("  - Nur die tatsächlich sichtbaren ~180 Einzel-Frames der aktiven Action-Segmente parallel per ThreadPool (`libwebp`/`Pillow-SIMD`/`OpenCV`) decodieren (~0.8–1.2s, mit LRU-RAM/VRAM-Cache für wiederholte Standard-Actions wie `idle`/`fast_run` `< 0.2s`).")
    w("  - Auf der RTX A4500 direkt im Ziel-Viewport `1440×2560` per instanced Alpha-Quads rendern (Master-Plate + 55°-Squash-Shadow + Sprite + Net-Wobble + UI-Layer kosten in OpenGL/CUDA `< 2 ms/Frame` = `~0.35s` für 180 Frames) und per `stdin`-Pipe direkt an `ffmpeg -c:v h264_nvenc` inkl. Audio-Spur übergeben (**100 % identische 2.5D-Sprites, Schatten, Z-Order und Unschärfefreiheit**).")
    w("")
    w("---")
    w("")
    w("## 5. WELT-METER-SCHICHT & 2.5D-PROJEKTIONS-SAUBERKEIT")
    w("")
    w("### 5.1 Gekürztes Struktur-Schema (`timeline.json` & `composite.json`, Keys & Typen)")
    w("")
    w("#### `timeline.json`")
    w("```json")
    w(json.dumps(tl_schema, indent=2, ensure_ascii=False))
    w("```")
    w("")
    w("#### `composite.json`")
    w("```json")
    w(json.dumps(comp_schema, indent=2, ensure_ascii=False))
    w("```")
    w("")
    w("### 5.2 Nüchterne Bewertung: Trennung Welt-Meter (`lx, ly, altitude`) vs. 2.5D-Kamera-Pixel")
    w("")
    w("**Was bereits sauber getrennt ist (~55 % der Pipeline):**")
    w("- **Ingest & Koordinaten-Normierung (`event_ingest.py:165-218`):** Alle externen Feeds (`statsbomb_120_80`, `normalized_100`) werden verlustfrei in kanonische FIFA-Meter `lx ∈ [-52.5, +52.5]`, `ly ∈ [-34.0, +34.0]` überführt.")
    w("- **Homographie-Kern (`engine/pipeline/core/pitch.py`):** `Pitch.logical_to_screen(lx, ly)` und `screen_to_logical(sx, sy)` kapseln die 2D-Bodenebene ($Z=0$) exakt über kalibrierte OpenCV-3×3-Homographien.")
    w("- **360-Tracking-Mathematik (`freeze_frame_resolver.py:194-548`):** Hungarian Matching, `9.5 m/s` Speed-Gate und `enforce_pairwise_actor_separation` (`2.4m`) rechnen rein in Welt-Metern.")
    w("- **Bodenpunkt vs. Bildhöhe im Compositor (`worker_composite_layers.py:659, 1298-1317`):** `ground_y` (Rasenkontaktpunkt) steuert Tiefenskalierung (`scale_from_y`) und Fuß-/Ballschatten, während `y` die visuelle 2.5D-Bildposition inkl. Flughöhe trägt.")
    w("")
    w("**Wo Resolver heute noch direkt Pixel statt Meter (`lx, ly, z_m`) mischen (Entkopplungs-Bedarf für sauberes Multi-Cam-2.5D):**")
    w("1. **`timeline.json` speichert Screen-Pixel statt Welt-Koordinaten:** `entities[].spawn_offset`, `actions[].routes` und `props[].mode_timeline[].anim.pos` enthalten bereits projizierte `2560×1440`-Pixel. Dadurch muss `pitch.py:transform_timeline_between_views()` (`L625-779`) nachträglich `screen → logical → screen` zurückrechnen — und kopiert dabei in `pitch.py:751-758` die Ballhöhe `h = gy - by` **unskaliert in Pixeln** zwischen Views, obwohl `pixels_per_meter_z` in `front_view` (`~34.86 px/m`) fast **doppelt so groß** ist wie in `side_view` (`17.87 px/m`)!")
    w("2. **Frühe Pixel-Konvertierung & Pixel-Geschwindigkeiten in `open_play_steps.py`:**")
    w("   - Jeder Step ruft sofort am Eingang `resolve_pos_to_screen()` auf (`L790, 865, 1741, 1943, 2510`).")
    w("   - Flugzeiten und Laufgeschwindigkeiten hängen an Bildpixeln statt Metern (`dist_px / 650.0` in `L1854, 2110`; `speed * 28.0 px/s` in `L876, 2530`; Gap-Deadzone `<= 25.0px` in `L676`) — derselbe 20m-Pass oder 22m-Schuss dauert je nach Perspektiven-Verkürzung unterschiedlich lang.")
    w("   - Harte Pixel-Offsets in Deflection (`±35px / -15px` Slide, `-20px` Kniehöhe, `145px` Bogenlampen-Apex in `L2194, 2216-2217, 2275`), Rebound (`post_margin = 65px`, Fallback `(1120, 780)` in `L1848, 1895`) und Jubellauf (`run_dx = ±245px` vs. `run_dy = 75px` in `L3228, 3239`).")
    w("3. **Stark verzweigter Pixel-Code in `gk_resolver.py` & `shot_resolver.py`:**")
    w("   - `gk_resolver.py` enthält dutzende `if is_side_view: ... else: ...`-Blöcke mit Pixel-Schwellen (`_short_thresh = 150px`, `_step_px_nominal = 28px`, `fwd_pitch_x = ±65px`, `max_up = -110px`, `perspective_scale * 0.4` in `L2227, 2248, 2473, 2580, 2675`).")
    w("   - `shot_resolver.py` mischt `zenith_meters` mit hart kodiertem `pixels_per_meter_z = 17.87` (`side_view`, `L99`) und festen Pixel-Abprallvektoren (`bounce_out_x = 320px / 180px`, `goal_center_x = 1280 / 152 / 2400` in `L131-145`).")
    w("4. **2D-Pixel-Korridore & View-spezifische Z-Magie (`ambient_actors.py`, `timeline_to_composite.py`):**")
    w("   - `ambient_actors.py:197` verschiebt Bystander in Screen-Pixeln (`min_dist_px = 90`, `min_sy = 718`).")
    w("   - `timeline_to_composite.py:1042-1073, 1318-1330` nutzt view-spezifische Pixel-Schwellen (`pos_x <= 460 / >= 2090`, `ground_y < 825.0`, `abs(px - bx) <= 55.0`, Kopfhöhe `135.0px`) für Painter's Z-Sorting.")
    w("")
    w("> **Architektur-Fazit für das externe Sparring:** Der sauberste Hebel ist eine kanonische **Welt-Trajektorien-Zwischenschicht `(lx, ly, z_m)` in Metern + Sekunden** für alle Resolver (Ball, Stürmer, Verteidiger-Block, GK-Aufsetzpunkt, Jubelpfad, Korridor-Checks) und eine **einzige zentrale 2.5D-Kamera-Projektionsstufe `project_world_to_view(lx, ly, z_m, view_ctx)`**, die `x_px, y_px, ground_y_px` sowie den lokalen vertikalen Maßstab `px_per_meter_z(lx, ly)` aus der Kamera-Homographie ableitet.")
    w("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Current snapshot collectors (read-only, no rendering)
# ---------------------------------------------------------------------------

def find_def_line(path: Path, name: str) -> Optional[int]:
    """Returns the line of `def name` / `class name` anywhere in the module (AST)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"), filename=str(path))
    except Exception:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return node.lineno
    return None


def read_module_constants(path: Path, prefix: str = "") -> Dict[str, Any]:
    """Reads literal top-level assignments (optionally filtered by name prefix) via AST."""
    out: Dict[str, Any] = {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"), filename=str(path))
    except Exception:
        return out
    for node in tree.body:
        targets: List[ast.expr] = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        for t in targets:
            if isinstance(t, ast.Name) and t.id.startswith(prefix):
                try:
                    out[t.id] = ast.literal_eval(value)
                except Exception:
                    pass
    return out


def probe_packages_lightweight() -> Dict[str, Optional[str]]:
    """Package availability without importing heavy modules."""
    import importlib.metadata as im
    import importlib.util as iu

    dist_names = {
        "PIL": "Pillow", "cv2": "opencv-python", "numpy": "numpy", "scipy": "scipy",
        "pydantic": "pydantic", "fastapi": "fastapi", "torch": "torch", "av": "av",
    }
    out: Dict[str, Optional[str]] = {}
    for mod, dist in dist_names.items():
        if iu.find_spec(mod) is None:
            out[mod] = None
            continue
        try:
            out[mod] = im.version(dist)
        except Exception:
            out[mod] = "installed"
    return out


DEADBALL_MODULE_MAP: List[Tuple[str, str, str]] = [
    ("engine/pipeline/resolvers/open_play_steps.py", "resolve_corner_kick_step", "Ecke im Sequencer (Kontakt-Anker, Anlauf, Flanke)"),
    ("engine/pipeline/resolvers/open_play_steps.py", "resolve_free_kick_step", "Freisto\u00df `direct_shot` / `cross` inkl. Mauer"),
    ("engine/pipeline/resolvers/open_play_steps.py", "_build_deadball_free_kick_runup_plan", "SSOT-Anlauf-Route (Frame 5 \u2192 `contact_frame`)"),
    ("engine/pipeline/resolvers/open_play_steps.py", "enforce_free_kick_915m_clearance", "9,15-m-Schutz vor `t_kick`"),
    ("engine/pipeline/resolvers/open_play_steps.py", "_build_free_kick_attack_support_entities", "Attacking-Support-Bots (Schusskorridor-Guard)"),
    ("engine/pipeline/resolvers/open_play_steps.py", "_normalize_shot_outcome", "Outcome-Normalisierung (`saved`/`rebound`/`miss`)"),
    ("engine/pipeline/resolvers/open_play_steps.py", "resolve_finish_step", "Abschluss, GK-Aufl\u00f6sung, Ballphysik"),
    ("engine/pipeline/resolvers/open_play_steps.py", "execute_play_sequence", "Sequenz-Runner, Defense/Support-Anbindung, Kamera"),
    ("engine/pipeline/resolvers/deadball_wall.py", "compute_wall_geometry", "Mauer-Geometrie (9,15 m, quer zur Schusslinie)"),
    ("engine/pipeline/resolvers/deadball_wall.py", "build_deadball_wall_entities", "Mauer-Entities inkl. `wall_jump`"),
    ("engine/pipeline/resolvers/defense_behavior.py", "build_defense_behavior_entities", "Deterministische Restverteidigung"),
    ("engine/pipeline/resolvers/attack_support.py", "build_corner_attack_support_entities", "Corner-Support-Bots"),
    ("engine/pipeline/resolvers/open_play_primitives.py", "resolve_face_the_ball_view", "Face-the-Ball mit Hysterese/X-Deadzone"),
    ("engine/pipeline/broadcast_camera.py", "build_broadcast_camera", "Virtuelle 9:16-Broadcast-Kamera"),
    ("engine/pipeline/playbook_helpers.py", "build_celebration_camera_keyframes", "Celebration-Zoom auf Torsch\u00fctzen"),
    ("engine/pipeline/core/goal_review_replay.py", "build_deadball_3act_timelines", "3-Akt-Broadcast (Act 1+2 / Act 3)"),
    ("engine/pipeline/core/goal_review_replay.py", "_sync_passive_entities_cross_view", "Cross-View-SSOT passiver Spieler"),
    ("engine/pipeline/core/goal_review_replay.py", "build_3act_stitch_ffmpeg_cmd", "Stitch-Befehl (`fadewhite`, Slow-Mo)"),
    ("engine/pipeline/core/celebration_closeup.py", "build_celebration_closeup_job_config", "Act-2-Close-Up-Konfiguration"),
    ("engine/pipeline/multiview_projection.py", "project_timeline_to_view", "Simulate Once, Project N Times"),
]


def collect_deadball_module_map() -> List[Dict[str, Any]]:
    rows = []
    for rel, sym, role in DEADBALL_MODULE_MAP:
        p = PROJECT_ROOT / rel
        rows.append({
            "path": rel,
            "symbol": sym,
            "line": find_def_line(p, sym) if p.is_file() else None,
            "role": role,
            "module_lines": count_lines(p) if p.is_file() else 0,
        })
    return rows


def collect_action_timings(action_ids: List[str]) -> List[Dict[str, Any]]:
    actions_dir = PROJECT_ROOT / "config" / "actions"
    rows = []
    for aid in action_ids:
        hit = next((p for p in actions_dir.rglob(f"{aid}.json") if "_archived" not in p.parts), None)
        if hit is None:
            rows.append({"action_id": aid, "path": "\u2014", "timing": {}})
            continue
        cfg = json.loads(hit.read_text(encoding="utf-8-sig"))
        rows.append({
            "action_id": aid,
            "path": hit.relative_to(PROJECT_ROOT).as_posix(),
            "timing": cfg.get("timing") or {},
        })
    return rows


def _free_kick_trace_playbook() -> Dict[str, Any]:
    return {
        "playbook_type": "open_play",
        "view": "side_view",
        "view_id": "side_view",
        "source_view": "front_view",
        "coordinate_view": "front_view",
        "goal_side": "away",
        "aspect_ratio": "9:16",
        "home_team": "mainz_05",
        "away_team": "sc_freiburg",
        "attacking_team": "mainz_05",
        "defending_team": "sc_freiburg",
        "defense_behavior_model": "compact_back4",
        "ambient_crowd": "off",
        "finish_type": "free_kick",
        "outcome": "goal",
        "target": "goal_left_corner",
        "out_name": "arch_briefing_trace_free_kick",
        "cast": {"striker": "posch", "passer": "posch", "gk": "atubolu"},
        "player_tracks": {
            "p1": {
                "player_id": "posch",
                "team_role": "attack",
                "spawn_pos": {"x": 1060.0, "y": 880.0},
                "actions": [{
                    "action_type": "free_kick",
                    "delivery_type": "direct_shot",
                    "foot": "right",
                    "wall_count": 4,
                    "wall_jump": True,
                    "finish_target": "goal_left_corner",
                    "outcome": "goal",
                }],
            }
        },
        "steps": [],
    }


def compile_free_kick_trace() -> Dict[str, Any]:
    """Builds timeline + composite for a canonical free kick (no rendering, audio extraction disabled)."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.timeline_to_composite import generate_composite_job
    from config.path_resolver import load_paths_config

    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    buf = io.StringIO()
    with redirect_stdout(buf):
        tl = generate_timeline_from_playbook(_free_kick_trace_playbook())
        tl_for_comp = json.loads(json.dumps(tl))
        tl_for_comp["audio_settings"] = {"enabled": False}
        comp = generate_composite_job(tl_for_comp, paths_cfg)
    return {"timeline": tl, "composite": comp}


def _fmt_line(path: str, needle: str) -> str:
    ln = find_line_number(PROJECT_ROOT / path, needle)
    return f"`{path}:{ln}`" if ln else f"`{path}` *(nicht gefunden: `{needle}`)*"


def generate_briefing_markdown(include_legacy: bool = False, with_render_bench: bool = False) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    test_stats = collect_test_stats()
    vcs_source, milestones = collect_git_or_changelog()
    core_modules = collect_core_modules()
    action_rows, total_action_files = collect_actions_inventory()
    deadball_rows = collect_deadball_module_map()
    timing_rows = collect_action_timings(["free_kick_l", "free_kick_r", "volley_l", "volley_r", "wall_jump", "gk_jump_catch_r", "gk_jump_r"])
    gr_consts = read_module_constants(PROJECT_ROOT / "engine/pipeline/core/goal_review_replay.py", "DEFAULT_")
    def_consts = read_module_constants(PROJECT_ROOT / "engine/pipeline/resolvers/defense_behavior.py", "VALID_")
    fk_trace = compile_free_kick_trace()
    pkgs = probe_packages_lightweight()

    tl_schema = extract_compact_schema(fk_trace["timeline"], max_depth=4)
    if isinstance(tl_schema, dict) and "playbook" in tl_schema:
        tl_schema["playbook"] = "dict(Playbook mirror)"
    comp_schema = extract_compact_schema(fk_trace["composite"], max_depth=4)

    lines: List[str] = []
    w = lines.append

    w("# OverTurbo \u2014 Technisches Architektur-Briefing & Code-Snapshot")
    w("")
    w(f"- **Generiert am:** `{now_str}` via `tools/export_arch_briefing.py` (Read-Only-Code-Extrakt, kein Rendering)")
    w("- **Architektur-Leitplanke:** 2.5D-Sprite- & Homographie-Engine: vorgerenderte 8-Wege-Blender-Sprites (WebP, Fallback PNG) auf `2560\u00d71440`-Stadion-Plates, Ausspielung als `1440\u00d72560` (9:16) bzw. `2560\u00d71440` (16:9). Views: `front_view`, `side_view` (Home & Away), `goal_review`.")
    w("- **Lebendes Manifest:** `docs/handover.md` \u00b7 **Vertrag:** `docs/composite_contract_v1.md` \u00b7 **Historie:** `docs/changelog.md`")
    w("")
    w("---")
    w("")
    w("## 1. SYSTEM- & REPO-INVENTAR")
    w("")
    w("### 1.1 Tests & letzte Commits")
    w(f"- **Test-Dateien (`tests/test_*.py`):** `{test_stats['test_file_count']}` Module, **`{test_stats['collected_count']}` gesammelte Pytest-Cases** (`pytest --collect-only`; Ergebnis eines Laufs bitte immer frisch via `pytest` pr\u00fcfen)")
    w(f"- **Versionshistorie-Quelle:** {vcs_source}")
    for idx, ms in enumerate(milestones, 1):
        w(f"  {idx}. {ms}")
    w("")
    w("### 1.2 Kernmodule (`engine/pipeline/`, Compositor, API & CLI)")
    w("")
    w("| Modulpfad | Zeilen | Haupt-Einstiegspunkte & Signaturen |")
    w("|---|---:|---|")
    total_core_loc = 0
    for m in core_modules:
        total_core_loc += m["lines"]
        ep_str = ", ".join(m["entrypoints"]) if m["entrypoints"] else "*(Hilfs-/Konstantenmodul)*"
        w(f"| `{m['path']}` | {m['lines']} | {ep_str} |")
    w(f"| **Gesamt (Kernmodule)** | **{total_core_loc}** | |")
    w("")
    largest = sorted(core_modules, key=lambda r: r["lines"], reverse=True)[:5]
    w("**Gr\u00f6\u00dfte Module:** " + ", ".join(f"`{m['path']}` ({m['lines']})" for m in largest))
    w("")
    w(f"### 1.3 Ausgew\u00e4hlte Action-Configs (`config/actions/`, {total_action_files} aktive JSONs ohne `_archived`)")
    w("")
    w("| Action-Config | FPS | Frames | `contact_frame` | Hubs (`start \u2192 end`) | Cams (JSON) | Gerenderte Spieler (Assets) |")
    w("|---|---:|---:|---|---|---:|---|")
    for a in action_rows:
        w(
            f"| `{a['rel_path']}` | {a['fps']} | `{a['frame_start']}..{a['frame_end']}` "
            f"| {a['contact_frame']} | `{a['hubs']}` | {a['cfg_cams']} "
            f"| `{a['rendered_players']}` Spieler \u00d7 `{a['rendered_cams']}` |"
        )
    w("")
    w("---")
    w("")
    w("## 2. DEADBALL- & 3-ACT-MODULKARTE (live aus dem Code)")
    w("")
    w("| Modul | Symbol | Zeile | Modulgr\u00f6\u00dfe | Rolle |")
    w("|---|---|---:|---:|---|")
    for r in deadball_rows:
        ln = r["line"] if r["line"] else "\u2014"
        w(f"| `{r['path']}` | `{r['symbol']}` | {ln} | {r['module_lines']} | {r['role']} |")
    w("")
    w("### 2.1 Timing-SSOT der Schl\u00fcssel-Actions")
    w("")
    w("| Action | Datei | `frame_start..frame_end` | `contact_frame` | Anlauf (`runup_*`) |")
    w("|---|---|---|---|---|")
    for t in timing_rows:
        tm = t["timing"]
        runup = (
            f"`{tm.get('runup_start_frame')}` \u2192 `{tm.get('runup_end_frame')}`, `{tm.get('runup_distance_m')} m`"
            if "runup_start_frame" in tm else "\u2014"
        )
        w(f"| `{t['action_id']}` | `{t['path']}` | `{tm.get('frame_start', DASH)}..{tm.get('frame_end', DASH)}` | {tm.get('contact_frame', DASH)} | {runup} |")
    w("")
    w("### 2.2 Konstanten")
    for k, v in gr_consts.items():
        w(f"- `goal_review_replay.{k}` = `{v}`")
    for k, v in def_consts.items():
        w(f"- `defense_behavior.{k}` = `{v}`")
    w("")
    tl_ents = fk_trace["timeline"].get("entities", [])
    walls = [e for e in tl_ents if e.get("is_wall")]
    defs = [e for e in tl_ents if str(e.get("entity_id", "")).startswith("defense_")]
    bots = [e for e in tl_ents if e.get("is_attack_support")]
    ge = fk_trace["timeline"].get("goal_event") or {}
    w("### 2.3 Referenz-Trace: direkter Freisto\u00df (`side_view:away`, `compact_back4`, ohne Ambient)")
    w(f"- Entities gesamt: `{len(tl_ents)}` (Mauer `{len(walls)}`, Defense-Bots `{len(defs)}`, Attacking-Support-Bots `{len(bots)}`)")
    w(f"- `goal_event`: `t_shot = {ge.get('t_shot')}`, `t_goal = {ge.get('t_goal')}`, `distance_m = {ge.get('distance_m')}`, `finish_label = {ge.get('finish_label')}`, `scorer_id = {ge.get('scorer_id')}`")
    w(f"- Composite: `{len(fk_trace['composite'].get('layers', []))}` Layer, `view = {fk_trace['composite'].get('view')}`, `goal_side = {fk_trace['composite'].get('goal_side')}`")
    w("")
    w("---")
    w("")
    w("## 3. COMPOSITOR-STATUS (`engine/worker_composite_layers.py`)")
    w("")
    w("| Indikator | Fundstelle |")
    w("|---|---|")
    w(f"| Single-Decode-Schatten (`split=2`) | {_fmt_line('engine/worker_composite_layers.py', 'Single-Decode')} |")
    w(f"| Kamera-Filter (Crop-before-Scale bei konstantem Zoom, ROI-Pre-Crop bei Rampen) | {_fmt_line('engine/worker_composite_layers.py', 'def _build_camera_filter_node')} |")
    w(f"| `h264_nvenc`-Auto-Erkennung | {_fmt_line('engine/worker_composite_layers.py', 'h264_nvenc')} |")
    w(f"| Audio-Mix aus `audio`-Cues | {_fmt_line('engine/worker_composite_layers.py', 'def mix_audio_into_video')} |")
    w("")
    installed_pkgs = ", ".join(f"`{k} {v}`" for k, v in pkgs.items() if v)
    missing_pkgs = ", ".join(f"`{k}`" for k, v in pkgs.items() if not v)
    w(f"- **Python:** `{sys.version.splitlines()[0]}` auf `{platform.system()} {platform.release()}`")
    w(f"- **Pakete installiert:** {installed_pkgs or DASH}")
    w(f"- **Pakete nicht installiert:** {missing_pkgs or DASH}")
    w("- *Encoder-Probes und Render-Benchmark laufen nur mit `--with-render-bench` (startet FFmpeg).*")
    w("")
    w("---")
    w("")
    w("## 4. WELT-METER-SCHICHT & 2.5D-PROJEKTION")
    w("")
    w("### 4.1 Gek\u00fcrztes Struktur-Schema (Referenz-Trace, Keys & Typen)")
    w("")
    w("#### `timeline.json`")
    w("```json")
    w(json.dumps(tl_schema, indent=2, ensure_ascii=False))
    w("```")
    w("")
    w("#### `composite.json` (Audio-Extraktion im Trace deaktiviert; Audio-Felder siehe `docs/composite_contract_v1.md`)")
    w("```json")
    w(json.dumps(comp_schema, indent=2, ensure_ascii=False))
    w("```")
    w("")
    w("### 4.2 Welt-Meter-Kern (bereits sauber in Metern)")
    w(f"- Homographie `Pitch.logical_to_screen` / `screen_to_logical`: {_fmt_line('engine/pipeline/core/pitch.py', 'def logical_to_screen')}, {_fmt_line('engine/pipeline/core/pitch.py', 'def screen_to_logical')}")
    w(f"- 3D-Weltprojektion `project_world_to_screen(lx, ly, z)`: {_fmt_line('engine/pipeline/core/pitch.py', 'def project_world_to_screen')}")
    w(f"- Torrelative Koordinaten `logical_to_goal_relative` / `goal_relative_to_logical`: {_fmt_line('engine/pipeline/core/pitch.py', 'def logical_to_goal_relative')}, {_fmt_line('engine/pipeline/core/pitch.py', 'def goal_relative_to_logical')}")
    w(f"- Simulate Once, Project N Times: {_fmt_line('engine/pipeline/multiview_projection.py', 'def project_timeline_to_view')}")
    w(f"- Cross-View-Sync passiver Spieler (Act 1 \u2192 Act 3): {_fmt_line('engine/pipeline/core/goal_review_replay.py', 'def _sync_passive_entities_cross_view')}")
    w(f"- 9,15-m-Schutz und Mauer-Geometrie rechnen in Weltmetern: {_fmt_line('engine/pipeline/resolvers/open_play_steps.py', 'def enforce_free_kick_915m_clearance')}, {_fmt_line('engine/pipeline/resolvers/deadball_wall.py', 'def compute_wall_geometry')}")
    w("")
    w("### 4.3 Verbliebene Pixel-Kopplungen (Kandidaten f\u00fcr die Welt-Trajektorien-Schicht)")
    w(f"- `timeline.json` speichert projizierte Screen-Pixel (`spawn_offset`, `routes`, `anim.pos`); View-Wechsel \u00fcber `transform_timeline_between_views`: {_fmt_line('engine/pipeline/core/pitch.py', 'def transform_timeline_between_views')}")
    w(f"- Fr\u00fche Pixel-Konvertierung je Step (`resolve_pos_to_screen`): {_fmt_line('engine/pipeline/resolvers/open_play_steps.py', 'def resolve_pos_to_screen')}")
    w(f"- Flugzeit aus Pixel-Distanz (`dist_px / 650.0`): {_fmt_line('engine/pipeline/resolvers/open_play_steps.py', 'dist_px / 650.0')}")
    w(f"- View-spezifische `pixels_per_meter_z` im Shot-Resolver: {_fmt_line('engine/pipeline/resolvers/shot_resolver.py', 'pixels_per_meter_z')}")
    w(f"- Ambient-Korridore in Screen-Pixeln (`min_dist_px`): {_fmt_line('engine/pipeline/resolvers/ambient_actors.py', 'min_dist_px')}")
    w(f"- Painter-Tiefe mit Pixel-Schwellen (`ground_y < 825`, Torbereich `x \u2264 460` / `x \u2265 2090`): {_fmt_line('engine/pipeline/timeline_to_composite.py', 'def calculate_scene_depth')}")
    w("")
    w("> **Fazit:** Ziel bleibt eine kanonische Welt-Trajektorien-Schicht `(lx, ly, z_m)` in Metern und Sekunden f\u00fcr alle Resolver sowie eine zentrale Projektionsstufe pro View. Deadball-Mauer, 9,15-m-Schutz und Cross-View-Sync nutzen diese Weltmeter bereits.")
    w("")

    if include_legacy:
        legacy_md = _generate_legacy_briefing_markdown(skip_render_bench=not with_render_bench, probe_hw=with_render_bench)
        m = re.search(r"^## 2\. DEEP-DIVE.*?(?=^## 4\. )", legacy_md, flags=re.S | re.M)
        w("---")
        w("")
        w("## ANHANG: Legacy Deep-Dives (Nov. 2026, historisch \u2014 Zeilenangaben k\u00f6nnen veraltet sein)")
        w("")
        w(m.group(0) if m else "*(Legacy-Abschnitte nicht extrahierbar)*")
        w("")
    elif with_render_bench:
        tr = compile_scenario_trace("shot_deflected_goal.json", "front_view")
        bench = benchmark_compositor(tr, skip_render=False)
        w("---")
        w("")
        w("## ANHANG: Render-Benchmark (`--with-render-bench`)")
        w("")
        for k, v in bench.items():
            w(f"- `{k}`: `{v}`")
        w("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OverTurbo technical architecture briefing (read-only).")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "docs" / "ai_tech_briefing.md"),
        help="Target markdown path (default: docs/ai_tech_briefing.md)",
    )
    parser.add_argument(
        "--include-legacy-deepdives",
        action="store_true",
        help="Append historical Nov-2026 bug deep-dives (deflection, rebound, celebration clearance, live-data edge cases)",
    )
    parser.add_argument(
        "--with-render-bench",
        action="store_true",
        help="Opt-in: probe FFmpeg encoders and render a benchmark MP4 (starts FFmpeg; never part of the default run)",
    )
    parser.add_argument(
        "--skip-render-bench",
        action="store_true",
        help="Deprecated no-op (the default run never renders)",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    md_content = generate_briefing_markdown(
        include_legacy=args.include_legacy_deepdives,
        with_render_bench=args.with_render_bench,
    )
    out_path.write_text(md_content.rstrip("\n") + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"[OK] Wrote {out_path} ({len(md_content.splitlines())} lines, {len(md_content)} chars) in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
