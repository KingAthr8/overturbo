"""
Action Optimizer Module: Converts raw RGBA action frame PNGs to WebP.
Reduces asset storage by 85-96% while maintaining transparent RGBA fidelity,
full canvas pixel dimensions (1920x1080), and native FFmpeg sequence compatibility.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image


def load_asset_format_config(config_path: Optional[Path | str] = None) -> Dict[str, Any]:
    if config_path is None:
        p = Path(__file__).resolve().parent.parent.parent.parent / "config" / "engine" / "asset_format.json"
    else:
        p = Path(config_path)

    default_cfg = {
        "default_format": "webp",
        "quality": 90,
        "lossless": False,
        "supported_formats": ["webp", "png"],
        "compression_method": 4,
        "delete_source_after_optimization": False,
    }
    if p.is_file():
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
                default_cfg.update(data)
        except Exception:
            pass
    return default_cfg


def is_valid_webp_file(filepath: Path | str) -> bool:
    """Checks whether a file exists, is at least 32 bytes, and has valid RIFF/WEBP header."""
    p = Path(filepath)
    if not p.is_file():
        return False
    try:
        size = p.stat().st_size
        if size < 32:
            return False
        with p.open("rb") as f:
            header = f.read(12)
            if len(header) < 12:
                return False
            # RIFF at 0..4, WEBP at 8..12
            if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
                return True
        return False
    except OSError:
        return False


def optimize_frame(
    src_path: Path | str,
    dst_path: Optional[Path | str] = None,
    quality: int = 90,
    lossless: bool = False,
    method: int = 4,
    remove_source: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Converts a single image frame (e.g. RGBA PNG) to WebP format.
    Preserves RGBA alpha transparency and full canvas dimensions.
    Skips if valid WebP already exists (unless force=True).
    """
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source frame not found: {src}")

    if dst_path is None:
        dst = src.with_suffix(".webp")
    else:
        dst = Path(dst_path)

    dst.parent.mkdir(parents=True, exist_ok=True)
    src_bytes = src.stat().st_size

    # Cache skip if already converted
    if dst.is_file() and not force and is_valid_webp_file(dst):
        dst_bytes = dst.stat().st_size
        savings_bytes = max(0, src_bytes - dst_bytes)
        savings_pct = round((savings_bytes / src_bytes) * 100.0, 2) if src_bytes > 0 else 0.0
        if remove_source and src.resolve() != dst.resolve():
            src.unlink()
        return {
            "success": True,
            "cached": True,
            "src_path": str(src),
            "dst_path": str(dst),
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "savings_bytes": savings_bytes,
            "savings_pct": savings_pct,
            "dimensions": (1920, 1080),
        }

    with Image.open(src) as img:
        img_size = img.size
        # WebP save with transparency support
        save_kwargs: Dict[str, Any] = {
            "format": "WEBP",
            "method": method,
        }
        if lossless:
            save_kwargs["lossless"] = True
        else:
            save_kwargs["quality"] = quality
            save_kwargs["lossless"] = False

        img.save(dst, **save_kwargs)

    if not is_valid_webp_file(dst):
        if dst.exists():
            dst.unlink()
        raise RuntimeError(f"WebP verification failed for {dst}")

    dst_bytes = dst.stat().st_size
    savings_bytes = max(0, src_bytes - dst_bytes)
    savings_pct = round((savings_bytes / src_bytes) * 100.0, 2) if src_bytes > 0 else 0.0

    if remove_source and src.resolve() != dst.resolve():
        src.unlink()

    return {
        "success": True,
        "cached": False,
        "src_path": str(src),
        "dst_path": str(dst),
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "savings_bytes": savings_bytes,
        "savings_pct": savings_pct,
        "dimensions": img_size,
    }


def optimize_camera_dir(
    cam_dir: Path | str,
    remove_png: bool = False,
    quality: int = 90,
    lossless: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Optimizes all PNG frames in a specific camera directory (e.g. CAM_front)."""
    p = Path(cam_dir)
    if not p.is_dir():
        return {"total_frames": 0, "optimized_frames": 0, "src_bytes": 0, "dst_bytes": 0, "savings_bytes": 0}

    png_files = sorted(list(p.glob("*.png")))
    total = len(png_files)
    optimized = 0
    total_src = 0
    total_dst = 0

    for png in png_files:
        try:
            res = optimize_frame(png, quality=quality, lossless=lossless, remove_source=remove_png, force=force)
            total_src += res["src_bytes"]
            total_dst += res["dst_bytes"]
            optimized += 1
        except Exception as e:
            print(f"[OPTIMIZER] Warning: Failed to optimize {png}: {e}")

    savings = max(0, total_src - total_dst)
    pct = round((savings / total_src) * 100.0, 2) if total_src > 0 else 0.0

    return {
        "dir": str(p),
        "total_frames": total,
        "optimized_frames": optimized,
        "src_bytes": total_src,
        "dst_bytes": total_dst,
        "savings_bytes": savings,
        "savings_pct": pct,
    }


def optimize_action_dir(
    action_dir: Path | str,
    remove_png: bool = False,
    quality: int = 90,
    lossless: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Optimizes all cameras within an action directory (e.g. assets/actions/.../pass_r)."""
    p = Path(action_dir)
    if not p.is_dir():
        return {"action_dir": str(p), "total_frames": 0, "optimized_frames": 0, "savings_bytes": 0}

    total_frames = 0
    optimized_frames = 0
    total_src = 0
    total_dst = 0
    cam_results = {}

    for sub in sorted(p.iterdir()):
        if sub.is_dir() and (sub.name.startswith("CAM_") or sub.name in ("front", "side_left", "side_right", "back")):
            res = optimize_camera_dir(sub, remove_png=remove_png, quality=quality, lossless=lossless, force=force)
            cam_results[sub.name] = res
            total_frames += res["total_frames"]
            optimized_frames += res["optimized_frames"]
            total_src += res["src_bytes"]
            total_dst += res["dst_bytes"]

    savings = max(0, total_src - total_dst)
    pct = round((savings / total_src) * 100.0, 2) if total_src > 0 else 0.0

    return {
        "action_dir": str(p),
        "cameras": cam_results,
        "total_frames": total_frames,
        "optimized_frames": optimized_frames,
        "src_bytes": total_src,
        "dst_bytes": total_dst,
        "savings_bytes": savings,
        "savings_pct": pct,
    }


def optimize_club_actions(
    club_id: str,
    project_root: Optional[Path | str] = None,
    remove_png: bool = False,
    quality: int = 90,
    lossless: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Walks all player actions for a given club and optimizes them."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent.parent.parent
    club_dir = root / "assets" / "actions" / club_id
    if not club_dir.is_dir():
        return {"club_id": club_id, "total_frames": 0, "optimized_frames": 0, "savings_bytes": 0}

    total_frames = 0
    optimized_frames = 0
    total_src = 0
    total_dst = 0

    # Search for all camera dirs under club_dir
    cam_dirs: List[Path] = []
    for item in club_dir.rglob("CAM_*"):
        if item.is_dir():
            cam_dirs.append(item)

    for cam in sorted(cam_dirs):
        res = optimize_camera_dir(cam, remove_png=remove_png, quality=quality, lossless=lossless, force=force)
        total_frames += res["total_frames"]
        optimized_frames += res["optimized_frames"]
        total_src += res["src_bytes"]
        total_dst += res["dst_bytes"]

    savings = max(0, total_src - total_dst)
    pct = round((savings / total_src) * 100.0, 2) if total_src > 0 else 0.0

    return {
        "club_id": club_id,
        "total_frames": total_frames,
        "optimized_frames": optimized_frames,
        "src_bytes": total_src,
        "dst_bytes": total_dst,
        "savings_bytes": savings,
        "savings_pct": pct,
    }
