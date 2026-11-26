#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine/scripts/render_open_play_8cam_showcase.py

Renders a 9:16 Open Play showcase clip demonstrating:
- The 8-Camera Spatial Engine with authentic diagonal player perspectives (CAM_back_right),
- Seamless tactical Ambient Squad positioning,
- Dynamic ball flight & powershot finish into the top corner,
- The 3D Bundesliga Creator Broadcast UI pack (Scorebug, Lower-Third, Goal Distance Badge).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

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


def render_open_play_8cam():
    playbook_dict = {
        "playbook_type": "open_play",
        "out_name": "open_play_8cam_showcase_916",
        "view": "home_goal_view",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "attacking_team": "werder_bremen",
        "defending_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "use_eight_way": True,
        "is_goal": True,
        "target": "goal_right_corner",
        "aspect_ratio": "9:16",
        "ambient_crowd": "full",
        "broadcast_overlay_style": "bundesliga_creator",
        "cast": {
            "striker": "fullkrug",
            "passer": "weiser",
            "gk": "bredlow",
            "defender": "chabot"
        },
        "steps": [
            {
                "step_type": "carry",
                "actor": "fullkrug",
                "start_pos": [-22.0, 16.0],  # Linker Halbraum
                "target_pos": [-36.0, 6.0],   # Diagonaler Schnittstellenlauf zur 16m-Kante
                "duration": 1.2
            },
            {
                "step_type": "finish",
                "actor": "fullkrug",
                "secondary_actor": "bredlow",
                "action_override": "powershot_r",
                "finish_target": "goal_right_corner",
                "outcome": "goal",
                "duration": 2.2
            }
        ]
    }

    t0 = time.time()
    out_name = playbook_dict["out_name"]
    job_id = f"open_play_8cam_{int(time.time())}"

    print(f"\n=======================================================")
    print(f"🎬 Starte Open Play 8-Cam Showcase Render: {out_name}")
    print(f"=======================================================")

    # 1. Timeline generieren
    print(f"  [1/4] Generiere Timeline...")
    timeline = generate_timeline_from_playbook(playbook_dict)

    timeline_dir = jobs_root / "timelines" / "generated"
    timeline_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = timeline_dir / f"{job_id}.json"
    with open(timeline_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2)

    t_goal = timeline.get("t_goal", 2.65)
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

    # 5. Frame Extraction & 3-Panel Showcase
    frames_dir = output_dir / f"{out_name}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    ts_list = [
        ("01_diagonal_carry", 0.65),
        ("02_shot_release", t_goal - 0.22),
        ("03_goal_celebration", min(timeline.get("duration", 6.0) - 0.5, t_goal + 1.2))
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

    if len(extracted_imgs) == 3:
        imgs = [Image.open(p) for _, p in extracted_imgs]
        card_w, card_h = 500, 889
        gap, margin_x, margin_top, margin_bottom = 24, 30, 110, 70
        total_w = margin_x * 2 + card_w * 3 + gap * 2
        total_h = margin_top + card_h + margin_bottom

        canvas = Image.new("RGBA", (total_w, total_h), (17, 20, 26, 255))
        draw = ImageDraw.Draw(canvas)

        font_title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 32)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
        font_card_title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 18)
        font_card_sub = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 14)
        font_badge = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 13)

        draw.text((margin_x, 26), "OVERTURBO — 8-KAMERA OPEN PLAY & TAKTIK-BELEBUNG", fill=(255, 255, 255, 255), font=font_title)
        draw.text((margin_x, 68), "Dynamische Oktanten-Perspektive (CAM_back_right) | Ambient Squad Verschiebung | 3D Bundesliga Creator UI", fill=(160, 175, 195, 255), font=font_sub)

        panels = [
            (imgs[0], "PHASE 1: DIAGONALER SCHNITTSTELLENLAUF", "CAM_back_right (45° Oktant) | Ballannahme im Halbraum", (59, 130, 246)),
            (imgs[1], "PHASE 2: POWERSHOT & 3D-BROADCAST UI", "Abschluss ins Kreuzeck | Tordistanz-Badge & Scorebug", (234, 179, 8)),
            (imgs[2], "PHASE 3: TOR-EINSCHLAG & TAKTIK-REAKTION", "Netzverformung | Jubel & mitverschobene Ambient-Kette", (34, 197, 94))
        ]

        for i, (img, title, subtitle, color) in enumerate(panels):
            x_pos = margin_x + i * (card_w + gap)
            y_pos = margin_top
            rim = img.resize((card_w, card_h), Image.Resampling.LANCZOS)
            canvas.paste(rim, (x_pos, y_pos))
            draw.rectangle([x_pos, y_pos, x_pos + card_w, y_pos + card_h], outline=color + (200,), width=2)

            bar_h = 56
            overlay = Image.new("RGBA", (card_w, bar_h), (12, 15, 20, 220))
            canvas.alpha_composite(overlay, (x_pos, y_pos))
            draw.rectangle([x_pos, y_pos, x_pos + 6, y_pos + bar_h], fill=color + (255,))
            draw.text((x_pos + 18, y_pos + 8), title, fill=(255, 255, 255, 255), font=font_card_title)
            draw.text((x_pos + 18, y_pos + 31), subtitle, fill=(180, 195, 210, 255), font=font_card_sub)

        badges = [
            "✓ 8-Kamera Oktanten-Modus aktiv",
            "✓ Diagonaler Vektor-Resolver (CAM_back_right)",
            "✓ Taktische Ambient-Kette (6 Akteure)",
            "✓ 9:16 Social Safe-Zones"
        ]
        badge_x = margin_x
        for b in badges:
            bbox = font_badge.getbbox(b)
            bw = bbox[2] - bbox[0] + 24
            bh = 26
            draw.rounded_rectangle([badge_x, total_h - 48, badge_x + bw, total_h - 48 + bh], radius=5, fill=(28, 34, 46, 255), outline=(50, 62, 82, 255))
            draw.text((badge_x + 12, total_h - 43), b, fill=(210, 225, 245, 255), font=font_badge)
            badge_x += bw + 14

        artifact_dir = Path("C:/Users/Shadow/.gemini/antigravity/brain/ee0bde23-1638-4d66-91fa-c474428dca68")
        preview_artifact = artifact_dir / "open_play_8cam_preview.png"
        canvas.save(preview_artifact)
        print(f"📸 3-Panel Preview gespeichert: {preview_artifact}")

    print(f"⏱️ Gesamtzeit: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    render_open_play_8cam()
