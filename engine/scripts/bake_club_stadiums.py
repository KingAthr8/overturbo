#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ahead-of-Time (AOT) Stadium Plate & Loop Baker for OverTurbo.

Bakes pre-rendered stadium background assets for all clubs in `config/clubs`
(e.g., all 18 Bundesliga clubs) directly into `assets/backgrounds/clubs/<club_id>/`:
- `<view_id>.png` (2560x1440 Master Plate)
- `<view_id>_1920x1080.png` (1080p Broadcast Plate)
- Optional: `<view_id>_loop4s.mp4` (4s Broadcast Crowd Loop)

Views supported:
- `front_view`
- `side_view_home`
- `side_view_away`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.worker_composite_layers import (
    _load_resized_rgba_np,
    _select_pitch_files_for_stadium_layers,
    _tint_stadium_tribune_np,
    get_or_build_stadium_crowd_loop_mp4,
    resolve_club_stadium_colors,
)


VIEW_CONFIGS = {
    "front_view": {
        "view_dir": Path("assets/backgrounds/front_view"),
        "stadium_layers": Path("assets/backgrounds/front_view/stadium_layers"),
        "pitch_file": "2.png",
    },
    "side_view_home": {
        "view_dir": Path("assets/backgrounds/side_view/home_side"),
        "stadium_layers": Path("assets/backgrounds/side_view/home_side/stadium_layers"),
        "pitch_file": "field_home_side.png",
    },
    "side_view_away": {
        "view_dir": Path("assets/backgrounds/side_view/away_side"),
        "stadium_layers": Path("assets/backgrounds/side_view/away_side/stadium_layers"),
        "pitch_file": "field_away_side.png",
    },
}

RESOLUTIONS = [
    (2560, 1440, ""),
    (1920, 1080, "_1920x1080"),
]


def bake_static_plate(
    stadium_layers_dir: Path,
    pitch_file: Path,
    prim_rgb: Tuple[int, int, int],
    sec_rgb: Tuple[int, int, int],
    w: int,
    h: int,
    out_path: Path,
) -> Path:
    """Bakes a single pixel-accurate static Master-Plate PNG for the specified resolution."""
    resample_mode = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

    base_p = stadium_layers_dir / "tribune_base.png"
    mask_p = stadium_layers_dir / "tribune_mask_primary.png"
    mask_s = stadium_layers_dir / "tribune_mask_secondary.png"

    base_np = _load_resized_rgba_np(base_p, w, h)
    mp_np = _load_resized_rgba_np(mask_p, w, h) if mask_p.is_file() else None
    ms_np = _load_resized_rgba_np(mask_s, w, h) if mask_s.is_file() else None
    skinned_np = _tint_stadium_tribune_np(base_np, mp_np, ms_np, prim_rgb, sec_rgb)

    canvas_rgba = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 255))
    canvas_rgba = Image.alpha_composite(canvas_rgba, Image.fromarray(skinned_np, mode="RGBA"))

    if pitch_file.is_file():
        with Image.open(pitch_file) as im:
            layer_rgba = im.convert("RGBA")
            if layer_rgba.size != (int(w), int(h)):
                layer_rgba = layer_rgba.resize((int(w), int(h)), resample_mode)
        canvas_rgba = Image.alpha_composite(canvas_rgba, layer_rgba)

    plate_rgb = canvas_rgba.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".tmp_{os.getpid()}_{out_path.name}"
    try:
        plate_rgb.save(tmp_path, format="PNG", compress_level=3)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def bake_club(
    club_id: str,
    project_root: Path,
    mode: str = "png",
    resolutions: Optional[List[Tuple[int, int, str]]] = None,
    ffmpeg_cmd: str = "ffmpeg",
    force: bool = False,
) -> Dict[str, List[Path]]:
    """Bakes all views for a single club into assets/backgrounds/clubs/<club_id>/."""
    paths_dict = {"project_root": str(project_root)}
    safe_club, prim_rgb, sec_rgb = resolve_club_stadium_colors(club_id, paths_dict)

    out_club_dir = project_root / "assets" / "backgrounds" / "clubs" / safe_club
    out_club_dir.mkdir(parents=True, exist_ok=True)

    res_list = resolutions or RESOLUTIONS
    results: Dict[str, List[Path]] = {"png": [], "mp4": []}

    for view_id, vcfg in VIEW_CONFIGS.items():
        stad_dir = project_root / vcfg["stadium_layers"]
        pitch_f = project_root / vcfg["view_dir"] / vcfg["pitch_file"]
        if not stad_dir.is_dir() or not (stad_dir / "tribune_base.png").is_file():
            print(f"[WARN] Skipping {view_id}: stadium_layers missing at {stad_dir}", flush=True)
            continue

        if mode in ("png", "all"):
            for w, h, suffix in res_list:
                fname = f"{view_id}{suffix}.png"
                target_p = out_club_dir / fname
                if target_p.is_file() and target_p.stat().st_size > 1000 and not force:
                    results["png"].append(target_p)
                    continue

                bake_static_plate(
                    stadium_layers_dir=stad_dir,
                    pitch_file=pitch_f,
                    prim_rgb=prim_rgb,
                    sec_rgb=sec_rgb,
                    w=w,
                    h=h,
                    out_path=target_p,
                )
                results["png"].append(target_p)
                print(f"  [BAKED PNG] {target_p.name} ({w}x{h})", flush=True)

        if mode in ("mp4", "all"):
            target_mp4 = out_club_dir / f"{view_id}_loop4s.mp4"
            if target_mp4.is_file() and target_mp4.stat().st_size > 1000 and not force:
                results["mp4"].append(target_mp4)
                continue

            bg_files = [pitch_f]
            loop_p = get_or_build_stadium_crowd_loop_mp4(
                view_id=view_id,
                bg_files=bg_files,
                stadium_layers_dir=stad_dir,
                w=2560,
                h=1440,
                fps=25,
                cache_dir=out_club_dir,
                ffmpeg_cmd=ffmpeg_cmd,
                paths=paths_dict,
                home_club=safe_club,
                job={"video_encoder": "libx264"},
            )
            if loop_p != target_mp4 and loop_p.is_file():
                if target_mp4.exists():
                    target_mp4.unlink()
                loop_p.rename(target_mp4)
            results["mp4"].append(target_mp4)
            print(f"  [BAKED MP4] {target_mp4.name}", flush=True)

    return results


def list_available_clubs(project_root: Path) -> List[str]:
    """Finds all valid clubs in config/clubs/ with stadium_colors or kits."""
    clubs_dir = project_root / "config" / "clubs"
    if not clubs_dir.is_dir():
        return []
    clubs = []
    for f in sorted(clubs_dir.glob("*.json")):
        if f.stem in ("referee", "germany", "portugal"):
            continue
        try:
            cfg = json.loads(f.read_text(encoding="utf-8"))
            if "stadium_colors" in cfg or "kits" in cfg:
                clubs.append(f.stem)
        except Exception:
            pass
    return clubs


def main():
    parser = argparse.ArgumentParser(description="Ahead-of-Time Stadium Plate & Loop Baker")
    parser.add_argument("--clubs", default="all", help="Comma-separated club IDs or 'all'")
    parser.add_argument("--mode", choices=["png", "mp4", "all"], default="png", help="Bake PNG plates, MP4 loops, or all")
    parser.add_argument("--force", action="store_true", help="Force re-render existing assets")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Path to ffmpeg binary")
    args = parser.parse_args()

    project_root = REPO_ROOT
    if args.clubs.strip().lower() == "all":
        clubs = list_available_clubs(project_root)
    else:
        clubs = [c.strip() for c in args.clubs.split(",") if c.strip()]

    print(f"=== OverTurbo AOT Stadium Baker ===")
    print(f"Target clubs ({len(clubs)}): {', '.join(clubs)}")
    print(f"Mode: {args.mode} | Force: {args.force}\n")

    total_png = 0
    total_mp4 = 0
    for idx, club in enumerate(clubs, 1):
        print(f"[{idx}/{len(clubs)}] Processing club: {club}")
        res = bake_club(
            club_id=club,
            project_root=project_root,
            mode=args.mode,
            ffmpeg_cmd=args.ffmpeg,
            force=args.force,
        )
        total_png += len(res["png"])
        total_mp4 += len(res["mp4"])

    print(f"\n[DONE] Successfully baked: {total_png} PNG plates, {total_mp4} MP4 loops.")


if __name__ == "__main__":
    main()
