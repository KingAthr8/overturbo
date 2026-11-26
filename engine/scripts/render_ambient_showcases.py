#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine/scripts/render_ambient_showcases.py

Rendert die beiden Showcase-Clips mit ambient_crowd="full":
  1. Eckball aus side_view -> output/corner_side_view_ambient_full.mp4
  2. Halbraum-Freistoss aus front_view -> output/freekick_front_view_ambient_full.mp4
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from config.path_resolver import load_paths_config

PATHS_JSON = PROJECT_ROOT / "config" / "paths_config.json"
paths_cfg = load_paths_config(PATHS_JSON)
jobs_root = Path(paths_cfg["jobs_root"])
output_dir = PROJECT_ROOT / "output"
output_dir.mkdir(parents=True, exist_ok=True)


def render_scene(playbook_dict: dict, showcase_title: str) -> Path:
    print(f"\n=======================================================")
    print(f"🎬 Starte Showcase-Render: {showcase_title}")
    print(f"=======================================================")

    t0 = time.time()
    out_name = playbook_dict.get("out_name", "showcase_clip")
    job_id = f"ambient_{out_name}_{int(time.time())}"

    # 1. Timeline generieren
    print(f"  [1/4] Generiere Timeline via Playbook...")
    timeline = generate_timeline_from_playbook(playbook_dict)

    timeline_dir = jobs_root / "timelines" / "generated"
    timeline_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = timeline_dir / f"{job_id}.json"
    with open(timeline_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2)

    ambient_count = sum(1 for e in timeline.get("entities", []) if e.get("is_ambient"))
    print(f"  [1/4] Timeline generiert mit {ambient_count} Ambient-Spielern!")

    # 2. Action-Jobs generieren
    print(f"  [2/4] Generiere Action-Jobs...")
    action_out = jobs_root / "action" / "generated" / job_id
    action_out.mkdir(parents=True, exist_ok=True)
    cmd_act = [
        sys.executable, str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_action.py"),
        "--timeline", str(timeline_path),
        "--paths", str(PATHS_JSON),
        "--out_dir", str(action_out)
    ]
    subprocess.check_call(cmd_act)

    # 3. Composite Job generieren
    print(f"  [3/4] Generiere Composite Job...")
    comp_out = jobs_root / "composite" / "generated" / f"{job_id}_comp.json"
    comp_out.parent.mkdir(parents=True, exist_ok=True)
    cmd_comp = [
        sys.executable, str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_composite.py"),
        "--timeline", str(timeline_path),
        "--paths", str(PATHS_JSON),
        "--comp_out", str(comp_out)
    ]
    subprocess.check_call(cmd_comp)

    # 4. FFmpeg Worker Composite Rendering
    print(f"  [4/4] FFmpeg Worker rendert finale MP4...")
    cmd_ffmpeg = [
        sys.executable, str(PROJECT_ROOT / "engine" / "worker_composite_layers.py"),
        "--job", str(comp_out),
        "--paths", str(PATHS_JSON)
    ]
    subprocess.check_call(cmd_ffmpeg)

    # Output MP4 lokalisieren
    with open(comp_out, "r", encoding="utf-8") as f:
        cdata = json.load(f)
        out_mp4 = Path(cdata["out_mp4"])

    elapsed = round(time.time() - t0, 1)
    if out_mp4.is_file():
        size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
        print(f"✅ Fertig in {elapsed}s: {out_mp4} ({size_mb} MB)")
        # Copy to output/
        dest_mp4 = output_dir / f"{out_name}.mp4"
        import shutil
        shutil.copy2(out_mp4, dest_mp4)
        print(f"📁 Kopiert nach: {dest_mp4}")
        return dest_mp4
    else:
        raise FileNotFoundError(f"Output MP4 wurde nicht gefunden: {out_mp4}")


def main():
    # 1. Corner Showcase (Side View, full ambient)
    corner_pb = {
        "playbook_type": "corner",
        "out_name": "corner_side_view_ambient_full",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "home",
        "is_away_goal": False,
        "delivery_type": "cross",
        "corner_side": "left",
        "aspect_ratio": "16:9",
        "camera_mode": "dynamic",
        "ambient_crowd": "full",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "home",
        "away_kit": "away",
        "cast": {
            "kicker": "friedl",
            "gk": "bredlow",
            "striker": "fullkrug"
        }
    }

    # 2. Freekick Showcase (Front View, Halbraum, full ambient)
    freekick_pb = {
        "playbook_type": "freekick",
        "out_name": "freekick_front_view_ambient_full",
        "view": "front_view",
        "view_id": "front_view",
        "goal_side": "home",
        "is_away_goal": False,
        "delivery_type": "direct_shot",
        "aspect_ratio": "16:9",
        "camera_mode": "dynamic",
        "ambient_crowd": "full",
        "distance": 23.5,
        "click_x": 960.0,
        "click_y": 880.0,
        "target": "goal_left_corner",
        "ball_trajectory": "curveshoot",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "home",
        "away_kit": "away",
        "cast": {
            "shooter": "friedl",
            "gk": "bredlow"
        }
    }

    # 3. Freekick Flanke Showcase (Front View, Flanke mit Cross-Runner)
    fk_flanke_pb = {
        "playbook_type": "freekick",
        "out_name": "freekick_cross_front_view_ambient_full",
        "view": "front_view",
        "view_id": "front_view",
        "goal_side": "home",
        "is_away_goal": False,
        "delivery_type": "cross",
        "aspect_ratio": "16:9",
        "camera_mode": "dynamic",
        "ambient_crowd": "full",
        "distance": 28.0,
        "click_x": 960.0,
        "click_y": 880.0,
        "target": "goal_left_corner",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "home",
        "away_kit": "away",
        "cast": {
            "shooter": "friedl",
            "gk": "bredlow",
            "striker": "fullkrug"
        }
    }

    mp4_corner = render_scene(corner_pb, "Corner Side View mit Ambient Squad (full)")
    mp4_fk = render_scene(freekick_pb, "Halbraum-Freistoss Front View mit Ambient Squad (full)")
    mp4_flanke = render_scene(fk_flanke_pb, "Freistoss-Flanke Front View mit Cross-Runner (full)")

    print(f"\n🎉 ALLE SHOWCASES ERFOLGREICH GERENDERT:")
    print(f"  1. {mp4_corner}")
    print(f"  2. {mp4_fk}")
    print(f"  3. {mp4_flanke}")


if __name__ == "__main__":
    main()
