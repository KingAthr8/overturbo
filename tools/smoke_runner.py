"""Compact CLI smoke runner for 4 core OverTurbo scenarios (timeline-only by default).

Usage:
    python tools/smoke_runner.py              # Build timelines + print summary
    python tools/smoke_runner.py --render     # Also run compositor manually
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "engine"
OUT_DIR = ROOT / "_archive" / "smoke_outputs"

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


SCENARIOS: List[Tuple[str, str, Optional[str]]] = [
    ("1_side_open_play", "config/scenarios/bayern_vs_leverkusen_open_play_highlight.json", "side_view"),
    ("2_front_tapin", "config/scenarios/square_pass_tapin.json", "front_view"),
    ("3_side_freekick_wall", "config/scenarios/deadball_03_freekick_direct_left_wall.json", "side_view"),
    ("4_stuttgart_goal", "config/scenarios/real_bundesliga_stuttgart_goal.json", None),
]


def _extract_metrics(tl: Dict[str, Any]) -> Dict[str, Any]:
    cam = tl.get("camera_track") or []
    zooms = [float(k["zoom"]) for k in cam if "zoom" in k and k["zoom"] is not None]
    zoom_min = round(min(zooms), 3) if zooms else None
    zoom_max = round(max(zooms), 3) if zooms else None

    max_ball_z: Optional[float] = None
    for prop in tl.get("props") or []:
        if prop.get("prop_entity_id") == "ball":
            for seg in prop.get("mode_timeline") or []:
                anim = seg.get("anim") or {}
                for pt in anim.get("pos") or []:
                    gy = pt.get("ground_y")
                    y = pt.get("y")
                    if gy is not None and y is not None:
                        zf = float(gy) - float(y)
                        if max_ball_z is None or zf > max_ball_z:
                            max_ball_z = zf
                    elif pt.get("z") is not None:
                        zf = float(pt["z"])
                        if max_ball_z is None or zf > max_ball_z:
                            max_ball_z = zf
            break

    return {
        "kfs": len(cam),
        "zoom_min": zoom_min,
        "zoom_max": zoom_max,
        "max_ball_z": round(max_ball_z, 3) if max_ball_z is not None else None,
        "entities": len(tl.get("entities") or []),
        "cam_src": tl.get("camera_track_source") or "resolver",
        "is_goal": bool((tl.get("goal_event") or {}).get("is_goal", False)),
    }


def _load_playbook(path: Path, view_override: Optional[str]) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "playbook" in data and isinstance(data["playbook"], dict):
        pb = dict(data["playbook"])
    elif isinstance(data, dict) and "playbook_type" in data:
        pb = dict(data)
    else:
        from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
        ev = MatchEventPayload(**data)
        pb_obj = convert_match_event_to_playbook(ev)
        pb = pb_obj.model_dump() if hasattr(pb_obj, "model_dump") else dict(pb_obj)
    if view_override:
        pb["view"] = view_override
    return pb


def run_smoke(do_render: bool = False, only: Optional[str] = None) -> int:
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    selected = [s for s in SCENARIOS if not only or s[0] == only]

    print(f"=== OverTurbo Smoke Runner (render={'ON' if do_render else 'OFF'}, face_mode=stylized) ===")
    for label, rel_path, view_override in selected:
        src = ROOT / rel_path
        t0 = time.perf_counter()
        try:
            pb = _load_playbook(src, view_override)
            tl = generate_timeline_from_playbook(pb)
            out_json = OUT_DIR / f"{label}.timeline.json"
            out_json.write_text(json.dumps(tl, indent=2, ensure_ascii=False), encoding="utf-8")

            out_path = out_json
            if do_render:
                if str(ROOT) not in sys.path:
                    sys.path.insert(0, str(ROOT))
                from config.path_resolver import load_paths_config
                from pipeline.timeline_to_composite import generate_composite_job

                paths_cfg_path = ROOT / "config" / "paths_config.json"
                paths_cfg = load_paths_config(paths_cfg_path)
                paths_cfg["face_mode"] = "stylized"
                job_payload = generate_composite_job(tl, paths_cfg)
                out_mp4 = OUT_DIR / f"{label}.mp4"
                job_payload["out_file"] = str(out_mp4)
                job_payload["face_mode"] = "stylized"
                job_json = OUT_DIR / f"{label}.job.json"
                job_json.write_text(json.dumps(job_payload, indent=2, ensure_ascii=False), encoding="utf-8")
                cmd = [
                    sys.executable,
                    str(ENGINE_DIR / "worker_composite_layers.py"),
                    "--job",
                    str(job_json),
                    "--paths",
                    str(paths_cfg_path),
                    "--face-mode",
                    "stylized",
                ]
                res = subprocess.run(cmd, cwd=str(ROOT), check=False)
                if res.returncode != 0:
                    raise RuntimeError(f"compositor exited with code {res.returncode}")
                # Der Worker liest job["out_mp4"] (vom Resolver gesetzt, z.B. matchday/...), NICHT "out_file".
                # Echten Render-Pfad melden und Kopie nach _archive/smoke_outputs ablegen.
                import hashlib, shutil
                real_mp4 = Path(job_payload.get("out_mp4") or out_mp4)
                if real_mp4.exists():
                    if real_mp4.resolve() != out_mp4.resolve():
                        shutil.copy2(real_mp4, out_mp4)
                    h = hashlib.sha256(real_mp4.read_bytes()).hexdigest()
                    print(f"[RENDER] {label}: {real_mp4} | {real_mp4.stat().st_size} bytes | sha256={h}")
                out_path = out_mp4

            dt = time.perf_counter() - t0
            m = _extract_metrics(tl)
            print(
                f"[OK]   {label:22s} | {dt:5.2f}s | kfs={m['kfs']:3d} | "
                f"zoom={m['zoom_min']}..{m['zoom_max']} | max_ball_z={m['max_ball_z']} | "
                f"ent={m['entities']:2d} | src={m['cam_src']} | {out_path.relative_to(ROOT)}"
            )
        except Exception as exc:
            dt = time.perf_counter() - t0
            failures += 1
            print(f"[FAIL] {label:22s} | {dt:5.2f}s | {type(exc).__name__}: {exc}")

    print(f"=== Done: {len(SCENARIOS) - failures}/{len(SCENARIOS)} OK ===")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OverTurbo 4-scenario smoke runner")
    parser.add_argument("--render", action="store_true", help="Also run compositor to produce MP4s")
    parser.add_argument("--only", default=None, help="Run only one scenario label (e.g. 4_stuttgart_goal)")
    args = parser.parse_args()
    raise SystemExit(run_smoke(do_render=args.render, only=args.only))
