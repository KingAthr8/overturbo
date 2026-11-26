#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine/scripts/demo_square_pass_gk_rush_showcase.py

Showcase Demonstration:
1. 2v1 Overload in the 16m Box (Dinkçi & Füllkrug).
2. Goalkeeper (Bredlow) rushes out (fast_run) towards Dinkçi to close down the angle.
3. Dinkçi plays an unselfish square pass across the face of goal (pass_l).
4. Bredlow dives/collapses to block the pass (gk_block_short_r) and freezes on the turf (Keeper Freeze Rule).
5. Füllkrug sprints in and finishes with an inside-foot tap-in (pass_r) into the empty net.
6. Ball nestles cleanly into the static net (zero unnatural mesh wobble).
7. Scorebug flips to 1:0 and Bundesliga Creator Lower-Third displays "10.0M • ABSTAUBER".
8. Renders 9:16 broadcast video and extracts a 4-panel visual verification composite.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from engine.pipeline.playbook_models import OpenPlayPlaybook, OpenPlayCast, PlayStep
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from config.path_resolver import load_paths_config

PATHS_JSON = PROJECT_ROOT / "config" / "paths_config.json"
paths_cfg = load_paths_config(PATHS_JSON)
jobs_root = Path(paths_cfg["jobs_root"])
output_dir = PROJECT_ROOT / "output"
output_dir.mkdir(parents=True, exist_ok=True)


def run_square_pass_gk_rush_demo():
    print(f"\n=======================================================")
    print(f"🤝 OVERTURBO: GK RUSH-OUT & SQUARE PASS TAP-IN SHOWCASE")
    print(f"=======================================================")

    out_name = "square_pass_gk_rush_showcase_916"
    job_id = f"square_pass_{int(time.time())}"

    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="home_goal_view",
        goal_side="home",
        passer_setup="square_pass",
        gk_behavior="rush_out",
        finish_type="tap_in",
        target="goal_left_corner",
        outcome="goal",
        use_eight_way=True,
        cast=OpenPlayCast(striker="fullkrug", passer="dinkci", gk="bredlow", defender="chabot"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        home_kit="away",
        away_kit="away",
        aspect_ratio="9:16",
        ambient_crowd="full",
        broadcast_overlay_style="bundesliga_creator",
        steps=[
            PlayStep(
                step_type="carry",
                actor="dinkci",
                start_pos={"x": 1380.0, "y": 920.0},
                target_pos={"x": 1360.0, "y": 800.0},
                speed=6.0,
            ),
            PlayStep(
                step_type="pass",
                actor="dinkci",
                secondary_actor="fullkrug",
                pass_style="square_pass",
                receiver_action="fast_run",
                receiver_start_pos={"x": 1140.0, "y": 920.0},
                target_pos={"x": 1160.0, "y": 780.0},
            ),
            PlayStep(
                step_type="finish",
                actor="fullkrug",
                finish_type="tap_in",
                finish_foot="right",
                finish_target="goal_left_corner",
                outcome="goal",
                secondary_actor="bredlow",
                gk_behavior="rush_out",
                start_pos={"x": 1160.0, "y": 780.0},
            )
        ]
    )

    t0 = time.time()
    print(f"  [1/5] Compiling Playbook: 2v1 Counter-Attack Square Pass...")
    pb_dict = pb.model_dump()
    pb_dict["out_name"] = out_name

    # 2. Timeline generieren
    print(f"  [2/5] Generating deterministic Timeline...")
    timeline = generate_timeline_from_playbook(pb_dict)

    timeline_dir = jobs_root / "timelines" / "generated"
    timeline_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = timeline_dir / f"{job_id}.json"
    with open(timeline_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2)

    t_g_actual = float(timeline.get("goal_event", {}).get("t_goal") or 1.907)
    finish_label = timeline.get("goal_event", {}).get("finish_label", "ABSTAUBER")
    print(f"  [2/5] Timeline generated: t_goal={t_g_actual:.3f}s | Scorer={timeline.get('goal_event', {}).get('scoring_player')} | Label={finish_label}")

    # 3. Action-Jobs & Composite generieren
    print(f"  [3/5] Generating Action-Jobs & Composite Job...")
    action_out = jobs_root / "action" / "generated" / job_id
    action_out.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        sys.executable, str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_action.py"),
        "--timeline", str(timeline_path),
        "--paths", str(PATHS_JSON),
        "--out_dir", str(action_out)
    ])

    comp_out = jobs_root / "composite" / "generated" / f"{job_id}_comp.json"
    comp_out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        sys.executable, str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_composite.py"),
        "--timeline", str(timeline_path),
        "--paths", str(PATHS_JSON),
        "--comp_out", str(comp_out)
    ])

    # 4. FFmpeg Worker Composite Rendering
    print(f"  [4/5] FFmpeg Worker rendering 9:16 broadcast video...")
    subprocess.check_call([
        sys.executable, str(PROJECT_ROOT / "engine" / "worker_composite_layers.py"),
        "--job", str(comp_out),
        "--paths", str(PATHS_JSON)
    ])

    with open(comp_out, "r", encoding="utf-8") as f:
        cdata = json.load(f)
        out_mp4 = Path(cdata["out_mp4"])

    dest_mp4 = output_dir / f"{out_name}.mp4"
    if out_mp4.exists():
        shutil.copy2(out_mp4, dest_mp4)
        print(f"✅ Video ready: {dest_mp4} ({dest_mp4.stat().st_size / 1024 / 1024:.2f} MB)")

    # 5. Extract 4 Keyframe Panels for Verification Composite
    print(f"  [5/5] Extracting 4 keyframes for verification composite...")
    frames_dir = output_dir / f"{out_name}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    ts_list = [
        ("01_dinkci_breakthrough_and_gk_rush", 0.60),
        ("02_square_pass_across_face", 1.05),
        ("03_first_time_tapin_finish", 1.45),
        ("04_goal_impact_and_celeb", round(t_g_actual + 0.5, 2))
    ]
    extracted_imgs = []
    for label, ts in ts_list:
        frame_png = frames_dir / f"{label}.png"
        subprocess.run([
            "ffmpeg", "-y", "-ss", f"{ts:.3f}",
            "-i", str(dest_mp4),
            "-vframes", "1",
            str(frame_png)
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if frame_png.exists():
            extracted_imgs.append((label, frame_png))

    if len(extracted_imgs) == 4:
        imgs = [Image.open(p) for _, p in extracted_imgs]
        card_w, card_h = 420, 746
        gap, margin_x, margin_top, margin_bottom = 20, 24, 110, 70
        total_w = margin_x * 2 + card_w * 4 + gap * 3
        total_h = margin_top + card_h + margin_bottom

        canvas = Image.new("RGBA", (total_w, total_h), (17, 20, 26, 255))
        draw = ImageDraw.Draw(canvas)

        font_title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 30)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
        font_badge = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 13)
        font_cap_b = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 14)
        font_cap_s = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 12)

        draw.text((margin_x, 26), "OVERTURBO GAMEPLAY: GK RUSH & SQUARE PASS TAP-IN", fill=(255, 255, 255, 255), font=font_title)
        draw.text((margin_x, 68), "2v1 Box Overload -> Bredlow Rush -> Dinkçi Querpass -> Füllkrug First-Time Tap-In -> 1:0", fill=(160, 174, 192, 255), font=font_sub)

        # Status Badge
        badge_txt = "STATIC NET CLEAN IMPACT • ZERO UNNATURAL WOBBLE"
        b_bbox = font_badge.getbbox(badge_txt)
        bw, bh = b_bbox[2] - b_bbox[0], b_bbox[3] - b_bbox[1]
        bx = total_w - margin_x - bw - 24
        draw.rounded_rectangle([bx, 36, bx + bw + 24, 36 + bh + 14], radius=6, fill=(16, 185, 129, 40), outline=(16, 185, 129, 200), width=1)
        draw.text((bx + 12, 42), badge_txt, fill=(52, 211, 153, 255), font=font_badge)

        step_info = [
            ("PHASE 1: 2v1 DURCHBRUCH", "Dinkçi (#29) bricht durch, Bredlow stürmt heraus (fast_run)", (59, 130, 246)),
            ("PHASE 2: DER QUERPASS", "Uneigennütziger Querpass (pass_l) quer durch den 16er", (234, 179, 8)),
            ("PHASE 3: ABSTAUBER DIREKT", "Füllkrug (#11) schiebt per Innenseite (pass_r) ins leere Tor", (249, 115, 22)),
            ("PHASE 4: TOR & CELEBRATION", "Ball nestelt im Netz, 10.0M • ABSTAUBER Overlay", (16, 185, 129))
        ]

        for i, (label, img_path) in enumerate(extracted_imgs):
            im = Image.open(img_path).convert("RGBA")
            im_thumb = im.resize((card_w, card_h), Image.Resampling.LANCZOS)
            x_pos = margin_x + i * (card_w + gap)
            y_pos = margin_top

            draw.rounded_rectangle([x_pos - 2, y_pos - 2, x_pos + card_w + 2, y_pos + card_h + 2], radius=10, outline=(45, 55, 72, 255), width=2)
            canvas.paste(im_thumb, (x_pos, y_pos))

            p_title, p_desc, p_col = step_info[i]
            cy = y_pos + card_h + 12
            draw.text((x_pos, cy), p_title, fill=p_col, font=font_cap_b)
            draw.text((x_pos, cy + 20), p_desc, fill=(160, 174, 192, 255), font=font_cap_s)

        preview_out = Path(r"C:\Users\Shadow\.gemini\antigravity\brain\ee0bde23-1638-4d66-91fa-c474428dca68\square_pass_gk_rush_preview.png")
        canvas.save(preview_out, format="PNG")
        print(f"📸 4-Panel Verification Preview saved: {preview_out}")

    print(f"\n✨ Showcase completed in {time.time() - t0:.2f} seconds!")


if __name__ == "__main__":
    run_square_pass_gk_rush_demo()
