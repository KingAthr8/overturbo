#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine/scripts/render_penalty_catch_showcase.py

Renders an authentic 9:16 Penalty Goalkeeper Catch showcase clip
demonstrating the exact ball-to-hand alignment and seamless handoff without gaps or pop glitches.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image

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


def render_penalty_catch():
    playbook_dict = {
        "playbook_type": "penalty",
        "out_name": "penalty_catch_showcase_916",
        "view": "CAM_front",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "is_goal": False,
        "outcome": "gk_catch",
        "gk_behavior": "catch",
        "target": "goal_left_corner",
        "gk_dive": "auto",
        "aspect_ratio": "9:16",
        "ambient_crowd": "full",
        "cast": {
            "shooter": "fullkrug",
            "gk": "hein"
        }
    }

    t0 = time.time()
    out_name = playbook_dict["out_name"]
    job_id = f"pen_catch_{int(time.time())}"

    print(f"\n=======================================================")
    print(f"🎬 Starte Penalty Catch Showcase Render: {out_name}")
    print(f"=======================================================")

    # 1. Timeline generieren
    print(f"  [1/4] Generiere Timeline...")
    timeline = generate_timeline_from_playbook(playbook_dict)

    timeline_dir = jobs_root / "timelines" / "generated"
    timeline_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = timeline_dir / f"{job_id}.json"
    with open(timeline_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2)

    t_goal = timeline.get("t_goal", 3.645)
    print(f"  [1/4] Timeline generiert mit t_goal={t_goal:.3f}s!")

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

    with open(comp_out, "r", encoding="utf-8") as f:
        cdata = json.load(f)
        out_mp4 = Path(cdata["out_mp4"])

    dest_mp4 = output_dir / f"{out_name}.mp4"
    if out_mp4.exists():
        import shutil
        shutil.copy2(out_mp4, dest_mp4)
        print(f"✅ Video erfolgreich gerendert: {dest_mp4} ({dest_mp4.stat().st_size / 1024 / 1024:.2f} MB)")

    # 5. Extract verification frames around t_goal
    frames_dir = output_dir / f"{out_name}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Extract 3 timestamps: approach, exact catch, held
    ts_list = [
        ("01_approach", max(0.1, t_goal - 0.12)),
        ("02_catch_contact", t_goal),
        ("03_held_save", t_goal + 0.35)
    ]
    extracted_imgs = []
    for label, ts in ts_list:
        frame_png = frames_dir / f"{label}.png"
        cmd_extract = [
            "ffmpeg", "-y", "-ss", f"{ts:.3f}",
            "-i", str(dest_mp4),
            "-vframes", "1",
            str(frame_png)
        ]
        subprocess.run(cmd_extract, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if frame_png.exists():
            extracted_imgs.append((label, frame_png))

    # Assemble 3-panel showcase preview
    if len(extracted_imgs) == 3:
        imgs = [Image.open(p) for _, p in extracted_imgs]
        w, h = imgs[0].size
        # Resize to compact width 720x1280 each
        cw, ch = 480, 853
        resized = [im.resize((cw, ch), Image.Resampling.LANCZOS) for im in imgs]
        combined = Image.new("RGBA", (cw * 3 + 40, ch + 80), (18, 22, 28, 255))

        for i, rim in enumerate(resized):
            combined.paste(rim, (20 + i * (cw + 10), 60))

        artifact_dir = Path("C:/Users/Shadow/.gemini/antigravity/brain/ee0bde23-1638-4d66-91fa-c474428dca68")
        preview_artifact = artifact_dir / "penalty_catch_precision_preview.png"
        combined.save(preview_artifact)
        print(f"📸 3-Panel Preview gespeichert: {preview_artifact}")

    print(f"⏱️ Gesamtzeit: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    render_penalty_catch()
