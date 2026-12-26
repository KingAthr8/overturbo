#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import subprocess
import threading
import time
import re
import uuid
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

_ENGINE_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _ENGINE_DIR not in sys.path:
    sys.path.insert(0, _ENGINE_DIR)

from engine.ffmpeg_expr import escape_ffmpeg_text, safe_expr, piecewise, build_scale_from_y_expr
from pipeline.core import action_playback as _action_playback
from pipeline.core.webp_compat import ensure_ffmpeg_safe_sprite_path

_GOAL_AND_NET_LAYER_PREFIXES = ("bg_goal_frame_", "bg_goal_mask_", "bg_net_")


def _configure_stdio_for_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, TypeError, ValueError):
                pass


def _emit_composite_summary(status: str, missing_assets: List[Dict[str, Any]]) -> None:
    summary = json.dumps(
        {"status": status, "missing_assets": missing_assets},
        ensure_ascii=True,
    )
    print(f"[COMPOSITE_SUMMARY] {summary}", flush=True)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def norm_path(p: str) -> str:
    return os.path.abspath(os.path.normpath(p))


def ensure_exists(path: str, msg: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{msg}: {path}")




_DETECTED_ENCODER_CONFIG = None

def get_optimal_encoder_args(ffmpeg_cmd: str, job: Dict[str, Any], paths: Dict[str, Any]) -> Tuple[str, List[str]]:
    """
    Ermittelt die optimalen FFmpeg-Encoding-Parameter:
    1. Hardware-Beschleunigung via NVIDIA NVENC (z.B. auf Shadow PC oder RTX-Desktop)
    2. Hardware-Beschleunigung via Intel QuickSync QSV (auf Intel Core / UHD / Iris iGPU)
    3. Vollstaendig multithreadetes CPU-Encoding (libx264 mit -threads 0 und -preset veryfast)
    Ermoeglicht optionalen Override via job['video_encoder'] oder paths['video_encoder'].
    """
    global _DETECTED_ENCODER_CONFIG

    explicit = (job.get("video_encoder") or paths.get("video_encoder", "")).strip().lower()
    is_intermediate = bool((job.get("render") or {}).get("is_intermediate", False))
    if explicit and explicit != "auto":
        if explicit == "h264_nvenc":
            return "h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p1" if is_intermediate else "p4", "-cq", "20", "-pix_fmt", "yuv420p"]
        elif explicit == "h264_qsv":
            return "h264_qsv", ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "20", "-pix_fmt", "nv12"]
        elif explicit == "libx264":
            _x264_preset = "ultrafast" if is_intermediate else "veryfast"
            _x264_crf = "17" if is_intermediate else "18"
            return "libx264", ["-c:v", "libx264", "-preset", _x264_preset, "-crf", _x264_crf, "-pix_fmt", "yuv420p", "-threads", "0"]

    if _DETECTED_ENCODER_CONFIG is not None:
        enc_n, enc_a = _DETECTED_ENCODER_CONFIG
        if is_intermediate and enc_n == "libx264":
            return "libx264", ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "0"]
        return enc_n, list(enc_a)

    # 1. Test NVIDIA NVENC (256x256 >= NVIDIA minimum hardware frame size 145x49)
    try:
        r = subprocess.run(
            [
                ffmpeg_cmd, "-y", "-f", "lavfi", "-i", "nullsrc=s=256x256:d=0.05",
                "-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-f", "null", "-",
            ],
            capture_output=True, timeout=2.0
        )
        if r.returncode == 0:
            print("[FFmpeg] Hardware-Beschleunigung aktiviert: NVIDIA NVENC (h264_nvenc)", flush=True)
            _DETECTED_ENCODER_CONFIG = ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p"])
            return _DETECTED_ENCODER_CONFIG
    except Exception:
        pass

    # 2. Test Intel QuickSync (QSV)
    try:
        r = subprocess.run(
            [
                ffmpeg_cmd, "-y", "-f", "lavfi", "-i", "nullsrc=s=256x256:d=0.05",
                "-c:v", "h264_qsv", "-pix_fmt", "nv12", "-f", "null", "-",
            ],
            capture_output=True, timeout=2.0
        )
        if r.returncode == 0:
            print("[FFmpeg] Hardware-Beschleunigung aktiviert: Intel QuickSync (h264_qsv)", flush=True)
            _DETECTED_ENCODER_CONFIG = ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "20", "-pix_fmt", "nv12"])
            return _DETECTED_ENCODER_CONFIG
    except Exception:
        pass

    # 3. CPU Multi-Threading Fallback (-threads 0 nutzt alle verfuegbaren CPU-Kerne)
    print("[FFmpeg] Nutze Multi-Threaded libx264 (alle CPU-Kerne)", flush=True)
    _DETECTED_ENCODER_CONFIG = ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "0"])
    return _DETECTED_ENCODER_CONFIG


STATIC_BG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def parse_hex_rgb(hex_str: Any, fallback: Tuple[int, int, int] = (27, 127, 73)) -> Tuple[int, int, int]:
    """Wandelt einen Hex-Farbstring (#RRGGBB oder #RGB) sicher in ein RGB-Tupel (0..255) um."""
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 3 and all(c in "0123456789abcdefABCDEF" for c in s):
        s = "".join(c * 2 for c in s)
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return fallback


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def _resolve_clubs_dir(paths: Dict[str, Any]) -> Path:
    explicit = paths.get("clubs_dir")
    if explicit:
        p = Path(explicit)
        if p.is_absolute():
            return p
        proj = Path(paths.get("project_root") or Path(__file__).resolve().parent.parent)
        return proj / p
    proj_root = paths.get("project_root")
    base_root = Path(proj_root) if proj_root else Path(__file__).resolve().parent.parent
    return base_root / "config" / "clubs"


def resolve_club_stadium_colors(
    home_club: Optional[str],
    paths: Dict[str, Any],
    job: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Ermittelt den normalisierten Club-Slug sowie Primaer- und Sekundaerfarbe (RGB 0..255)
    aus job['stadium_colors'] oder config/clubs/<home_club>.json (inkl. Kit-Fallback).
    """
    raw_club = str(home_club or "").strip().lower().replace(" ", "_").replace("-", "_")
    safe_club = re.sub(r"[^a-z0-9_]+", "", raw_club).strip("_") or "werder_bremen"

    override = (job or {}).get("stadium_colors")
    if isinstance(override, dict) and (override.get("primary") or override.get("secondary")):
        prim = parse_hex_rgb(override.get("primary"), (27, 127, 73))
        sec = parse_hex_rgb(override.get("secondary"), (255, 255, 255))
        return safe_club, prim, sec

    clubs_dir = _resolve_clubs_dir(paths)
    proj_root = Path(paths.get("project_root") or Path(__file__).resolve().parent.parent)
    leagues_dir = proj_root / "leagues"

    club_file: Optional[Path] = None
    if leagues_dir.is_dir():
        ssot_exact = sorted(leagues_dir.glob(f"*/{safe_club}/configs/club.json"))
        if ssot_exact:
            club_file = ssot_exact[0]
        else:
            for cand in sorted(leagues_dir.glob("*/*/configs/club.json")):
                stem_norm = cand.parent.parent.name.lower()
                if safe_club in stem_norm or stem_norm in safe_club:
                    club_file = cand
                    safe_club = stem_norm
                    break

    if club_file is None:
        club_file = clubs_dir / f"{safe_club}.json"
        if not club_file.is_file() and clubs_dir.is_dir():
            for cand in sorted(clubs_dir.glob("*.json")):
                stem_norm = cand.stem.lower()
                if safe_club in stem_norm or stem_norm in safe_club:
                    club_file = cand
                    safe_club = stem_norm
                    break

    if club_file and club_file.is_file():
        try:
            club_cfg = load_json(str(club_file))
            sc = club_cfg.get("stadium_colors")
            if isinstance(sc, dict) and sc.get("primary"):
                prim = parse_hex_rgb(sc.get("primary"), (27, 127, 73))
                sec = parse_hex_rgb(sc.get("secondary", "#FFFFFF"), (255, 255, 255))
                return safe_club, prim, sec

            kits = club_cfg.get("kits") or {}
            home_kit = kits.get("home") or {}
            away_kit = kits.get("away") or {}
            prim = parse_hex_rgb(home_kit.get("shirt", "#1B7F49"), (27, 127, 73))
            sec = parse_hex_rgb(home_kit.get("shorts", "#FFFFFF"), (255, 255, 255))
            if prim == sec:
                away_shirt = away_kit.get("shirt")
                if away_shirt:
                    away_rgb = parse_hex_rgb(away_shirt, sec)
                    if away_rgb != prim:
                        if prim in ((255, 255, 255), (0, 0, 0)):
                            prim, sec = away_rgb, prim
                        else:
                            sec = away_rgb
                if prim == sec:
                    num_col = str(home_kit.get("numbers_color", "white")).strip().lower()
                    sec = (24, 26, 31) if num_col == "black" else (255, 255, 255)
            return safe_club, prim, sec
        except Exception as exc:
            print(f"[WARN] Konnte Vereinsfarben fuer '{safe_club}' nicht laden: {exc}", flush=True)

    return safe_club, (27, 127, 73), (255, 255, 255)


def compute_stadium_plate_hash(
    bg_files: List[Path],
    w: int,
    h: int,
    extra_files: Optional[List[Path]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Berechnet einen deterministischen Kurz-Hash ueber Zielaufloesung, beteiligte Hintergrunddateien und Vereinsfarben."""
    entries = []
    for f in list(bg_files) + list(extra_files or []):
        if not f.is_file():
            continue
        rp = f.resolve()
        st = rp.stat()
        entries.append([f.name, int(st.st_size), round(float(st.st_mtime), 3)])
    payload_dict: Dict[str, Any] = {"w": int(w), "h": int(h), "files": entries}
    if extra_meta:
        payload_dict["meta"] = extra_meta
    payload = json.dumps(payload_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _load_resized_rgba_np(path: Path, w: int, h: int) -> np.ndarray:
    resample_mode = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        if rgba.size != (int(w), int(h)):
            rgba = rgba.resize((int(w), int(h)), resample_mode)
        return np.array(rgba, dtype=np.uint8)


def _tint_stadium_tribune_np(
    base_rgba: np.ndarray,
    mask_prim_rgba: Optional[np.ndarray],
    mask_sec_rgba: Optional[np.ndarray],
    primary_rgb: Tuple[int, int, int],
    secondary_rgb: Tuple[int, int, int],
) -> np.ndarray:
    """
    Faerbt die neutral-graustufig gebackene 3D-Tribuene (`tribune_base`) anhand der 3D-Holdout-Masken
    (`tribune_mask_primary` & `tribune_mask_secondary`) unter vollstaendigem Erhalt von EEVEE-Schattenwurf,
    Dach-Abschattung, Stoff-Falten und Fan-Varianz ein.
    """
    rgb = base_rgba[..., :3].astype(np.float32) / 255.0
    alpha_out = base_rgba[..., 3:4].astype(np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    for mask_arr, target_rgb in ((mask_prim_rgba, primary_rgb), (mask_sec_rgba, secondary_rgb)):
        if mask_arr is None:
            continue
        m_alpha = mask_arr[..., 3].astype(np.float32) / 255.0
        if not np.any(m_alpha > 0.004):
            continue
        m_val = mask_arr[..., 0].astype(np.float32) / 255.0
        shade = np.clip((lum / 0.54) * (0.76 + 0.28 * m_val), 0.15, 1.34)
        spec_lift = np.clip((shade - 1.0) * 0.28, 0.0, 0.14)
        c_vec = np.array(target_rgb, dtype=np.float32) / 255.0
        tinted = np.clip(
            c_vec[None, None, :] * np.minimum(shade, 1.08)[..., None] + spec_lift[..., None],
            0.0,
            1.0,
        )
        w_blend = m_alpha[..., None]
        rgb = rgb * (1.0 - w_blend) + tinted * w_blend
        alpha_out = np.maximum(alpha_out, w_blend)

    out = np.empty_like(base_rgba)
    out[..., :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    out[..., 3:4] = np.clip(np.round(alpha_out * 255.0), 0, 255).astype(np.uint8)
    return out


def _select_pitch_files_for_stadium_layers(bg_files: List[Path]) -> List[Path]:
    """Schliesst alte opake Platzhalter-Tribuenen (`1.png`) aus, sobald echte 3D-`stadium_layers` vorliegen."""
    filtered = [f for f in bg_files if f.stem.lower() != "1"]
    return filtered if filtered else bg_files


def find_prebaked_club_stadium_asset(
    backgrounds_root: Optional[Path],
    home_club: Optional[str],
    plate_view_id: str,
    w: int,
    h: int,
    kind: str = "png",
) -> Optional[Path]:
    """
    Sucht nach vorab gebackenen AOT-Stadion-Assets unter `assets/backgrounds/clubs/<club_slug>/`.
    Priorisiert dateigenaue Aufloesung vor allgemeinem Master-Asset.
    """
    if not home_club or backgrounds_root is None:
        return None
    safe_club = re.sub(r"[^a-z0-9_]+", "", str(home_club).lower().replace(" ", "_").replace("-", "_")).strip("_")
    if not safe_club:
        return None

    clubs_root = backgrounds_root / "clubs"
    club_dir = clubs_root / safe_club
    if not club_dir.is_dir() and clubs_root.is_dir():
        best_dir: Optional[Path] = None
        best_len = -1
        for cand_dir in sorted(clubs_root.iterdir()):
            if not cand_dir.is_dir():
                continue
            dn = cand_dir.name.lower()
            if (safe_club in dn or dn in safe_club) and len(dn) > best_len:
                best_dir = cand_dir
                best_len = len(dn)
        if best_dir is not None:
            club_dir = best_dir
    if not club_dir.is_dir():
        return None

    if kind == "mp4":
        candidates = [
            club_dir / f"{plate_view_id}_{int(w)}x{int(h)}_loop4s.mp4",
            club_dir / f"{plate_view_id}_loop4s.mp4",
        ]
    else:
        candidates = [
            club_dir / f"{plate_view_id}_{int(w)}x{int(h)}.png",
            club_dir / f"{plate_view_id}.png",
        ]

    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 1000:
            return cand
    return None


def _draw_front_goalline_ad_boards(
    canvas_rgba: Image.Image,
    prim_rgb: Tuple[int, int, int],
    club_slug: str,
) -> Image.Image:
    """Bemalt die beiden vorderen Werbebanden links und rechts vom Tor in `front_view` dunkel (#14181F) mit Club-Akzent."""
    from PIL import ImageDraw, ImageFont

    w_px, h_px = canvas_rgba.size
    out = canvas_rgba.copy()
    draw = ImageDraw.Draw(out)

    y0 = int(round(647 * h_px / 1440.0))
    y1 = int(round(684 * h_px / 1440.0))
    boards = (
        (int(round(239 * w_px / 2560.0)), int(round(1013 * w_px / 2560.0))),
        (int(round(1528 * w_px / 2560.0)), int(round(2303 * w_px / 2560.0))),
    )
    pr, pg, pb = prim_rgb
    line_h = max(2, int(round(2 * h_px / 1440.0)))

    font = None
    f_sz = max(12, int(round(20 * h_px / 1440.0)))
    for fp in (Path("assets/fonts/bahnschrift.ttf"), Path(__file__).resolve().parent.parent / "assets/fonts/bahnschrift.ttf"):
        if fp.is_file():
            try:
                font = ImageFont.truetype(str(fp), f_sz)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    club_lbl = str(club_slug or "BUNDESLIGA").replace("_", " ").upper()
    label = f"OVERTURBO  •  {club_lbl}"
    cy = (y0 + y1) // 2

    for bx0, bx1 in boards:
        # Immer dunkler Anthrazit-Grund (#14181F) fuer 100% Kontrast (auch bei BVB-Gelb!)
        draw.rectangle([bx0, y0, bx1, y1], fill=(20, 24, 31, 255))
        draw.rectangle([bx0, y0, bx1, y0 + line_h], fill=(pr, pg, pb, 255))
        draw.rectangle([bx0, y1 - line_h, bx1, y1], fill=(pr, pg, pb, 255))
        # Modul-Trenner & Text zentriert
        mid_x = (bx0 + bx1) // 2
        draw.line([(mid_x, y0 + line_h), (mid_x, y1 - line_h)], fill=(36, 42, 54, 255), width=2)
        draw.text(((bx0 + mid_x) // 2, cy), label, fill=(242, 245, 248, 245), font=font, anchor="mm")
        draw.text(((mid_x + bx1) // 2, cy), label, fill=(242, 245, 248, 245), font=font, anchor="mm")

    return out


def _apply_led_boards_np(
    skinned_rgba: np.ndarray,
    led_rgba: Optional[np.ndarray],
    prim_rgb: Tuple[int, int, int],
    sec_rgb: Tuple[int, int, int],
    club_slug: str,
) -> np.ndarray:
    """Ersetzt blanke hellgraue LED-Banden durch dunkle Club-LED-Banden mit Akzentstreifen & Branding."""
    if led_rgba is None:
        return skinned_rgba
    a = led_rgba[..., 3].astype(np.float32) / 255.0
    if not np.any(a > 0.05):
        return skinned_rgba

    h_px, w_px = skinned_rgba.shape[:2]
    ys, xs = np.where(a > 0.25)
    out = skinned_rgba.copy()

    # Dunkles LED-Panel-Overlay (#14181F) mit Modul-Raster & feinen Club-Akzentlinien (immer dunkel!)
    from PIL import ImageDraw
    led_overlay = Image.new("RGBA", (w_px, h_px), (20, 24, 31, 255))
    draw = ImageDraw.Draw(led_overlay)
    pr, pg, pb = prim_rgb
    sr, sg, sb = sec_rgb
    # Vertikale LED-Panel-Trenner
    for sx in range(0, w_px, max(48, w_px // 32)):
        draw.line([(sx, 0), (sx, h_px)], fill=(28, 34, 48, 255), width=2)

    # Untere Haupt-Bande hinter dem Tor (y ~ 570..625 bei 2560x1440 -> skaliert)
    band_top = int(round(h_px * 0.395))
    band_bot = int(round(h_px * 0.435))
    draw.rectangle([0, band_top, w_px, band_top + max(3, int(h_px * 0.004))], fill=(pr, pg, pb, 255))
    draw.rectangle([0, band_bot - max(3, int(h_px * 0.004)), w_px, band_bot], fill=(sr, sg, sb, 255))

    # Dezenter Schriftzug auf der LED-Bande
    try:
        from PIL import ImageFont
        f_sz = max(14, int(round(h_px * 0.017)))
        font = None
        for fp in (Path("assets/fonts/bahnschrift.ttf"), Path(__file__).resolve().parent.parent / "assets/fonts/bahnschrift.ttf"):
            if fp.is_file():
                font = ImageFont.truetype(str(fp), f_sz)
                break
        if font is None:
            font = ImageFont.load_default()
        label = f"OVERTURBO  •  {str(club_slug or 'BUNDESLIGA').replace('_', ' ').upper()}"
        step = max(320, int(w_px * 0.22))
        cy_txt = (band_top + band_bot) // 2
        for tx in range(int(w_px * 0.08), w_px, step):
            draw.text((tx, cy_txt), label, fill=(236, 242, 248, 235), font=font, anchor="lm")
    except Exception:
        pass

    led_np = np.array(led_overlay, dtype=np.float32)
    mask_3 = a[..., None]
    out_rgb = out[..., :3].astype(np.float32) * (1.0 - mask_3) + led_np[..., :3] * mask_3
    out[..., :3] = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
    return out


def _ensure_prebaked_front_ad_boards(
    prebaked_png: Path,
    cache_dir: Path,
    view_id: str,
    home_club: Optional[str],
    paths: Optional[Dict[str, Any]],
    job: Optional[Dict[str, Any]],
    w: int,
    h: int,
) -> Path:
    """Legt die dunklen LED-Banden (#14181F) in `front_view` auch über vorab gebackene `assets/backgrounds/clubs/.../*.png`."""
    if "front" not in str(view_id or "").lower():
        return prebaked_png
    club_slug, prim_rgb, _ = resolve_club_stadium_colors(home_club, paths or {}, job=job)
    plate_hash = compute_stadium_plate_hash(
        [prebaked_png],
        w,
        h,
        extra_meta={"club": club_slug, "primary": rgb_to_hex(prim_rgb), "mode": "prebaked_adboards_v1"},
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_p = cache_dir / f"prebaked_{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(view_id))}_{club_slug}_{int(w)}x{int(h)}_{plate_hash}.png"
    if out_p.is_file() and out_p.stat().st_size > 0:
        return out_p
    resample_mode = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    with Image.open(prebaked_png) as im:
        rgba = im.convert("RGBA")
        if rgba.size != (int(w), int(h)):
            rgba = rgba.resize((int(w), int(h)), resample_mode)
    painted = _draw_front_goalline_ad_boards(rgba, prim_rgb, club_slug).convert("RGB")
    tmp_p = cache_dir / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_{out_p.name}"
    try:
        painted.save(tmp_p, format="PNG", compress_level=3)
        os.replace(tmp_p, out_p)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return out_p


def get_or_build_stadium_master_plate(
    view_id: str,
    bg_files: List[Path],
    w: int,
    h: int,
    cache_dir: Path,
    stadium_layers_dir: Optional[Path] = None,
    home_club: Optional[str] = None,
    paths: Optional[Dict[str, Any]] = None,
    job: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Fuehrt statische Stadion-Hintergrundlayer einmalig in der Zielaufloesung w x h zu einer gecachten
    Master-Plate zusammen:
    - Mit `stadium_layers/tribune_base.png`: Vereins-geskinnte 3D-Tribuene + Rasen unter
      `cache/stadium_plates/<view_id>_<club>_<w>x<h>_<hash>.png`.
    - Ohne `stadium_layers`: Legacy-Stack unter `cache/stadium_plates/<view_id>_<w>x<h>_<hash>.png`.
    """
    safe_view = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(view_id or "view")).strip("_") or "view"
    has_3d_tribune = (
        stadium_layers_dir is not None
        and stadium_layers_dir.is_dir()
        and (stadium_layers_dir / "tribune_base.png").is_file()
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    resample_mode = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

    if has_3d_tribune:
        assert stadium_layers_dir is not None
        club_slug, prim_rgb, sec_rgb = resolve_club_stadium_colors(home_club, paths or {}, job=job)
        pitch_files = _select_pitch_files_for_stadium_layers(bg_files)
        base_p = stadium_layers_dir / "tribune_base.png"
        mask_p = stadium_layers_dir / "tribune_mask_primary.png"
        mask_s = stadium_layers_dir / "tribune_mask_secondary.png"
        mask_led_p = stadium_layers_dir / "tribune_mask_led.png"
        extra_layer_files = [p for p in (base_p, mask_p, mask_s, mask_led_p) if p.is_file()]
        plate_hash = compute_stadium_plate_hash(
            pitch_files,
            w,
            h,
            extra_files=extra_layer_files,
            extra_meta={
                "club": club_slug,
                "primary": rgb_to_hex(prim_rgb),
                "secondary": rgb_to_hex(sec_rgb),
                "mode": "3d_tribune_v3",
            },
        )
        plate_path = cache_dir / f"{safe_view}_{club_slug}_{int(w)}x{int(h)}_{plate_hash}.png"
        if plate_path.is_file() and plate_path.stat().st_size > 0:
            return plate_path

        base_np = _load_resized_rgba_np(base_p, w, h)
        mp_np = _load_resized_rgba_np(mask_p, w, h) if mask_p.is_file() else None
        ms_np = _load_resized_rgba_np(mask_s, w, h) if mask_s.is_file() else None
        mled_np = _load_resized_rgba_np(mask_led_p, w, h) if mask_led_p.is_file() else None
        skinned_np = _tint_stadium_tribune_np(base_np, mp_np, ms_np, prim_rgb, sec_rgb)
        skinned_np = _apply_led_boards_np(skinned_np, mled_np, prim_rgb, sec_rgb, club_slug)

        canvas_rgba = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 255))
        canvas_rgba = Image.alpha_composite(canvas_rgba, Image.fromarray(skinned_np, mode="RGBA"))
        for pf in pitch_files:
            with Image.open(pf) as im:
                layer_rgba = im.convert("RGBA")
                if layer_rgba.size != (int(w), int(h)):
                    layer_rgba = layer_rgba.resize((int(w), int(h)), resample_mode)
            canvas_rgba = Image.alpha_composite(canvas_rgba, layer_rgba)
        if "front" in safe_view:
            canvas_rgba = _draw_front_goalline_ad_boards(canvas_rgba, prim_rgb, club_slug)
    else:
        plate_hash = compute_stadium_plate_hash(bg_files, w, h)
        if home_club:
            safe_club = re.sub(r"[^a-z0-9_]+", "", str(home_club).lower().replace("-", "_")).strip("_")
            plate_name = f"{safe_view}_{safe_club}_{int(w)}x{int(h)}_{plate_hash}.png" if safe_club else f"{safe_view}_{int(w)}x{int(h)}_{plate_hash}.png"
        else:
            plate_name = f"{safe_view}_{int(w)}x{int(h)}_{plate_hash}.png"
        plate_path = cache_dir / plate_name
        if plate_path.is_file() and plate_path.stat().st_size > 0:
            return plate_path

        canvas_rgba = Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 255))
        for bg_file in bg_files:
            with Image.open(bg_file) as im:
                layer_rgba = im.convert("RGBA")
                if layer_rgba.size != (int(w), int(h)):
                    layer_rgba = layer_rgba.resize((int(w), int(h)), resample_mode)
            canvas_rgba = Image.alpha_composite(canvas_rgba, layer_rgba)

    plate_rgb = canvas_rgba.convert("RGB")
    tmp_path = cache_dir / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_{plate_path.name}"
    try:
        plate_rgb.save(tmp_path, format="PNG", compress_level=3)
        os.replace(tmp_path, plate_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return plate_path


def get_or_build_stadium_crowd_loop_mp4(
    view_id: str,
    bg_files: List[Path],
    stadium_layers_dir: Path,
    w: int,
    h: int,
    fps: int,
    cache_dir: Path,
    ffmpeg_cmd: str,
    paths: Dict[str, Any],
    home_club: Optional[str] = None,
    job: Optional[Dict[str, Any]] = None,
    loop_duration_sec: float = 4.0,
) -> Path:
    """
    Modus 2 – Lebendiger 4-Sekunden-`.mp4`-Stadion-Loop (Broadcast-Dynamik):
    Erzeugt pro Verein/View einen nahtlosen 4s-`.mp4`-Loop (wogende Bewegung in den Zuschauer-Reihen,
    wehende Blockfahnen, dezente Kamerablitze auf den Raengen und animierte LED-Banden) zur Einbindung
    ueber den `-stream_loop -1` `.mp4`-Background-Pfad.
    """
    w_even = int(w) + (int(w) % 2)
    h_even = int(h) + (int(h) % 2)
    fps_int = max(1, int(fps or 25))
    num_frames = max(8, int(round(float(loop_duration_sec) * fps_int)))

    safe_view = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(view_id or "view")).strip("_") or "view"
    club_slug, prim_rgb, sec_rgb = resolve_club_stadium_colors(home_club, paths or {}, job=job)
    pitch_files = _select_pitch_files_for_stadium_layers(bg_files)

    base_p = stadium_layers_dir / "tribune_base.png"
    mask_p = stadium_layers_dir / "tribune_mask_primary.png"
    mask_s = stadium_layers_dir / "tribune_mask_secondary.png"
    mask_flags_p = stadium_layers_dir / "tribune_mask_flags.png"
    mask_crowd_p = stadium_layers_dir / "tribune_mask_crowd.png"
    mask_led_p = stadium_layers_dir / "tribune_mask_led.png"

    extra_files = [p for p in (base_p, mask_p, mask_s, mask_flags_p, mask_crowd_p, mask_led_p) if p.is_file()]
    loop_hash = compute_stadium_plate_hash(
        pitch_files,
        w_even,
        h_even,
        extra_files=extra_files,
        extra_meta={
            "club": club_slug,
            "primary": rgb_to_hex(prim_rgb),
            "secondary": rgb_to_hex(sec_rgb),
            "fps": fps_int,
            "frames": num_frames,
            "mode": "stadium_loop4s_v2",
        },
    )

    cache_dir.mkdir(parents=True, exist_ok=True)
    loop_path = cache_dir / f"{safe_view}_{club_slug}_{w_even}x{h_even}_{loop_hash}_loop4s.mp4"
    if loop_path.is_file() and loop_path.stat().st_size > 0:
        return loop_path

    base_np = _load_resized_rgba_np(base_p, w_even, h_even)
    mp_np = _load_resized_rgba_np(mask_p, w_even, h_even) if mask_p.is_file() else None
    ms_np = _load_resized_rgba_np(mask_s, w_even, h_even) if mask_s.is_file() else None
    skinned_rgba = _tint_stadium_tribune_np(base_np, mp_np, ms_np, prim_rgb, sec_rgb)

    pitch_canvas = Image.new("RGBA", (w_even, h_even), (0, 0, 0, 0))
    resample_mode = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    for pf in pitch_files:
        with Image.open(pf) as im:
            layer_rgba = im.convert("RGBA")
            if layer_rgba.size != (w_even, h_even):
                layer_rgba = layer_rgba.resize((w_even, h_even), resample_mode)
        pitch_canvas = Image.alpha_composite(pitch_canvas, layer_rgba)
    pitch_np = np.array(pitch_canvas, dtype=np.uint8)

    master_canvas = Image.new("RGBA", (w_even, h_even), (0, 0, 0, 255))
    master_canvas = Image.alpha_composite(master_canvas, Image.fromarray(skinned_rgba, mode="RGBA"))
    master_canvas = Image.alpha_composite(master_canvas, pitch_canvas)
    if "front" in safe_view:
        master_canvas = _draw_front_goalline_ad_boards(master_canvas, prim_rgb, club_slug)
    static_master_rgb = np.array(master_canvas.convert("RGB"), dtype=np.uint8)

    crowd_a = (_load_resized_rgba_np(mask_crowd_p, w_even, h_even)[..., 3].astype(np.float32) / 255.0) if mask_crowd_p.is_file() else np.zeros((h_even, w_even), dtype=np.float32)
    flags_a = (_load_resized_rgba_np(mask_flags_p, w_even, h_even)[..., 3].astype(np.float32) / 255.0) if mask_flags_p.is_file() else np.zeros((h_even, w_even), dtype=np.float32)
    led_a = (_load_resized_rgba_np(mask_led_p, w_even, h_even)[..., 3].astype(np.float32) / 255.0) if mask_led_p.is_file() else np.zeros((h_even, w_even), dtype=np.float32)

    visible_tribune = (pitch_np[..., 3] < 250) | (crowd_a > 0.05) | (flags_a > 0.05) | (led_a > 0.05)
    ys_active = np.where(np.any(visible_tribune, axis=1))[0]
    y_end = int(min(h_even, (ys_active[-1] + 6) if len(ys_active) > 0 else (h_even // 2)))

    trib_roi_base = skinned_rgba[:y_end, :, :3].astype(np.float32)
    pitch_roi_rgb = pitch_np[:y_end, :, :3].astype(np.float32)
    pitch_roi_a = (pitch_np[:y_end, :, 3:4].astype(np.float32)) / 255.0
    crowd_roi = np.clip(crowd_a[:y_end, :] * (1.0 - flags_a[:y_end, :]), 0.0, 1.0)
    flags_roi = flags_a[:y_end, :]
    led_roi = led_a[:y_end, :]

    x_norm = np.linspace(0.0, 1.0, w_even, dtype=np.float32)[None, :]
    y_norm = np.linspace(0.0, 1.0, max(1, y_end), dtype=np.float32)[:, None]

    rng_seed = zlib.crc32(f"{safe_view}:{club_slug}".encode("utf-8")) & 0xFFFFFFFF
    rng_np = np.random.default_rng(rng_seed)
    cy_candidates, cx_candidates = np.where((crowd_roi > 0.55) & (pitch_roi_a[..., 0] < 0.1))
    flashes: List[Tuple[int, int, int]] = []
    if len(cy_candidates) > 0:
        n_flashes = 22
        pick_idx = rng_np.choice(len(cy_candidates), size=min(n_flashes, len(cy_candidates)), replace=False)
        trig_frames = rng_np.integers(0, num_frames, size=len(pick_idx))
        for idx_p, tf in zip(pick_idx, trig_frames):
            flashes.append((int(cy_candidates[idx_p]), int(cx_candidates[idx_p]), int(tf)))

    prim_vec = np.array(prim_rgb, dtype=np.float32)
    sec_vec = np.array(sec_rgb, dtype=np.float32)
    # Kontrast-Fix (auch fuer BVB-Gelb): LED-Bande im Hintergrund bleibt immer dunkel (#14181F)
    led_accent = np.array([20.0, 24.0, 31.0], dtype=np.float32) * 0.72 + prim_vec * 0.28

    _, enc_args = get_optimal_encoder_args(ffmpeg_cmd, job or {}, paths or {})
    tmp_mp4 = cache_dir / f".tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}_{loop_path.name}"
    cmd = [
        ffmpeg_cmd,
        "-y",
        "-nostdin",
        "-v",
        "warning",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w_even}x{h_even}",
        "-r",
        str(fps_int),
        "-i",
        "-",
        *enc_args,
        "-an",
        str(tmp_mp4),
    ]

    frame_buf = static_master_rgb.copy()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdin is not None
        for f_idx in range(num_frames):
            theta = (2.0 * math.pi * f_idx) / float(num_frames)
            roi = trib_roi_base.copy()

            if np.any(crowd_roi > 0.1) and y_end > 2:
                shifted_up = np.vstack([trib_roi_base[2:, :, :], trib_roi_base[-2:, :, :]])
                bounce_w = (0.5 + 0.5 * np.sin(2.0 * theta - x_norm * 8.0 + y_norm * 5.0)) * crowd_roi
                roi = roi * (1.0 - 0.55 * bounce_w[..., None]) + shifted_up * (0.55 * bounce_w[..., None])
                cheer_gain = 1.0 + 0.065 * np.sin(2.0 * theta - x_norm * 6.0) * crowd_roi
                roi *= cheer_gain[..., None]

            if np.any(flags_roi > 0.05):
                dx = int(round(3.0 * math.sin(2.0 * theta)))
                dy = int(round(2.0 * math.cos(2.0 * theta)))
                warped_flag = np.roll(trib_roi_base, shift=(dy, dx), axis=(0, 1))
                fold_wave = 1.0 + 0.16 * np.sin(2.0 * theta - x_norm * 26.0 + y_norm * 14.0)
                warped_flag = np.clip(warped_flag * fold_wave[..., None], 0.0, 255.0)
                fw = (flags_roi * 0.88)[..., None]
                roi = roi * (1.0 - fw) + warped_flag * fw

            if np.any(led_roi > 0.05):
                led_pulse = 0.5 + 0.5 * np.sin(2.0 * theta - x_norm * 14.0)
                led_glow = roi * (0.92 + 0.20 * led_pulse[..., None]) + (0.22 * led_pulse[..., None]) * led_accent[None, None, :]
                lw = led_roi[..., None]
                roi = roi * (1.0 - lw) + led_glow * lw

            for fy, fx, trig in flashes:
                dt = (f_idx - trig) % num_frames
                if dt < 4:
                    strength = 215.0 * (0.42 ** dt)
                    y0_b, y1_b = max(0, fy - 3), min(y_end, fy + 4)
                    x0_b, x1_b = max(0, fx - 3), min(w_even, fx + 4)
                    yy, xx = np.ogrid[y0_b:y1_b, x0_b:x1_b]
                    kern = np.exp(-((yy - fy) ** 2 + (xx - fx) ** 2) / 3.2).astype(np.float32)
                    roi[y0_b:y1_b, x0_b:x1_b, :] += (strength * kern)[..., None]

            comp_roi = roi * (1.0 - pitch_roi_a) + pitch_roi_rgb * pitch_roi_a
            frame_buf[:y_end, :, :] = np.clip(np.round(comp_roi), 0, 255).astype(np.uint8)
            proc.stdin.write(frame_buf.tobytes())

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"FFmpeg stadium loop encode failed (rc={rc}): {stderr_bytes.decode('utf-8', errors='replace')}")
        os.replace(tmp_mp4, loop_path)
    finally:
        if proc.poll() is None:
            proc.kill()
        if tmp_mp4.exists():
            try:
                tmp_mp4.unlink()
            except OSError:
                pass

    return loop_path


def resolve_stadium_plate_cache_dir(paths: Dict[str, Any]) -> Path:
    """Ermittelt das Cache-Verzeichnis fuer Stadion-Master-Plates portabel ohne Hardcoding."""
    explicit_dir = paths.get("stadium_plate_cache_dir")
    if explicit_dir:
        return Path(explicit_dir)
    proj_root = paths.get("project_root")
    base_root = Path(proj_root) if proj_root else Path(__file__).resolve().parent.parent
    return base_root / "cache" / "stadium_plates"


def _has_time_var(expr: Any) -> bool:
    """Return True if an FFmpeg expression references the time variable 't'."""
    return bool(re.search(r"\bt\b", str(expr or "")))


def _fold_const_expr(expr: str) -> str:
    """Evaluate a time-independent arithmetic expression to a compact float literal."""
    cleaned = str(expr).strip()
    if _has_time_var(cleaned) or not re.fullmatch(r"[0-9eE+\-*/().\s]+", cleaned):
        return cleaned
    try:
        val = round(float(eval(cleaned, {"__builtins__": {}})), 6)
        formatted = f"{val:.6f}".rstrip("0").rstrip(".")
        return formatted or "0"
    except Exception:
        return cleaned


_FULLSCREEN_BBOX_CACHE: Dict[Tuple[str, int, int, int], Optional[Tuple[int, int, int, int]]] = {}


def _get_static_fullscreen_alpha_crop(
    img_path: str,
    w: int,
    h: int,
    pad_px: int = 4,
) -> Optional[Tuple[int, int, int, int]]:
    """
    For a static fullscreen RGBA image matching `(w, h)` whose non-transparent pixels occupy
    < 65% of the canvas (e.g. goal net / crossbar masks at ~2% area), return an even-aligned
    tight `(x, y, cw, ch)` crop box so FFmpeg `overlay` skips 95%+ empty transparent pixels
    with 100% bit-identical output.
    """
    try:
        st = os.stat(img_path)
        key = (img_path, st.st_mtime_ns, int(w), int(h))
        if key in _FULLSCREEN_BBOX_CACHE:
            return _FULLSCREEN_BBOX_CACHE[key]
        with Image.open(img_path) as im:
            if im.size != (int(w), int(h)) or ("A" not in im.getbands()):
                _FULLSCREEN_BBOX_CACHE[key] = None
                return None
            bb = im.getchannel("A").getbbox()
            if not bb:
                _FULLSCREEN_BBOX_CACHE[key] = None
                return None
            bx0 = max(0, ((bb[0] - pad_px) // 2) * 2)
            by0 = max(0, ((bb[1] - pad_px) // 2) * 2)
            bx1 = min(int(w) - (int(w) % 2), ((bb[2] + pad_px + 1) // 2) * 2)
            by1 = min(int(h) - (int(h) % 2), ((bb[3] + pad_px + 1) // 2) * 2)
            bw, bh = bx1 - bx0, by1 - by0
            if bw >= 2 and bh >= 2 and (bw * bh) < int(0.65 * w * h):
                res = (bx0, by0, bw, bh)
            else:
                res = None
            _FULLSCREEN_BBOX_CACHE[key] = res
            return res
    except Exception:
        return None


def _resolve_layer_scale_and_flags(
    layer: Dict[str, Any],
    png: str,
    is_loop: bool,
    duration: float,
    preview_png: bool,
) -> Dict[str, Any]:
    """Precompute scale expressions and static vs. dynamic properties for a composite layer."""
    placement = layer.get("placement", {})
    scale_mul = float(placement.get("scale_mul", 1.0))
    scale_y_mul = float(placement.get("scale_y", 1.0))
    use_projection_scale = bool(placement.get("use_projection_scale", False))
    kind = str(placement.get("kind", "")).strip().lower()

    ts = float(layer.get("t_start", 0.0))
    te = float(layer.get("t_end", duration))

    anim_cfg = layer.get("anim", {})
    pos = anim_cfg.get("pos") or None
    if pos:
        if "ground_y" in pos[0]:
            y_world_expr_base = piecewise(pos, "ground_y", "t")
        else:
            y_world_expr_base = piecewise(pos, "y", "t")
    else:
        y_world_expr_base = "0"

    final_scale_expr = str(scale_mul)
    if use_projection_scale:
        projection_cfg = placement.get("scale_from_y")
        if projection_cfg:
            proj_expr = build_scale_from_y_expr(y_world_expr_base, projection_cfg, "1.0")
            final_scale_expr = f"({scale_mul})*({proj_expr})"

    if "scale" in anim_cfg and anim_cfg["scale"]:
        scale_anim_expr = piecewise(anim_cfg["scale"], "s", "t")
        final_scale_expr = f"({final_scale_expr})*({scale_anim_expr})"

    final_scale_expr = _fold_const_expr(final_scale_expr)
    is_dynamic_scale = _has_time_var(final_scale_expr) and (kind != "fullscreen")
    is_seq = "%04d" in png
    has_rot = (not is_seq) and bool(anim_cfg.get("rot"))
    fade_in_sec = float(placement.get("fade_in_sec", 0.0) or 0.0)
    fade_out_sec = float(placement.get("fade_out_sec", 0.0) or 0.0)
    has_fade = (fade_in_sec > 0.005) or (fade_out_sec > 0.005)
    is_static_single = (not is_seq) and (not is_dynamic_scale) and (not has_rot) and (not has_fade)
    use_ram_loop = is_seq and is_loop and (not is_dynamic_scale) and (not has_rot) and (not preview_png)
    use_ram_loop_dyn = is_seq and is_loop and is_dynamic_scale and (not has_rot) and (not preview_png)

    return {
        "placement": placement,
        "scale_mul": scale_mul,
        "scale_y_mul": scale_y_mul,
        "kind": kind,
        "ts": ts,
        "te": te,
        "anim_cfg": anim_cfg,
        "pos": pos,
        "final_scale_expr": final_scale_expr,
        "is_dynamic_scale": is_dynamic_scale,
        "is_seq": is_seq,
        "has_rot": has_rot,
        "has_fade": has_fade,
        "is_static_single": is_static_single,
        "use_ram_loop": use_ram_loop,
        "use_ram_loop_dyn": use_ram_loop_dyn,
    }


def _eval_piecewise_kf(keys: List[Dict[str, Any]], field: str, t: float) -> float:
    """Evaluate a piecewise keyframe track in Python matching `engine.ffmpeg_expr.piecewise`."""
    if not keys:
        return 0.0
    clean = sorted(
        [(float(k["t"]), float(k[field]), str(k.get("ease", "linear"))) for k in keys if field in k],
        key=lambda x: x[0],
    )
    if not clean:
        return 0.0
    if t <= clean[0][0]:
        return clean[0][1]
    for i in range(len(clean) - 1):
        t0, v0, ease0 = clean[i]
        t1, v1, _ = clean[i + 1]
        if t <= t1:
            dt = t1 - t0
            if dt <= 1e-9:
                return v1
            p = max(0.0, min(1.0, (t - t0) / dt))
            if ease0 == "ease_in_out":
                fac = 0.5 - 0.5 * math.cos(math.pi * p)
            elif ease0 == "ease_in":
                fac = 1.0 - math.cos(0.5 * math.pi * p)
            elif ease0 == "ease_out":
                fac = math.sin(0.5 * math.pi * p)
            else:
                fac = p
            return v0 + (v1 - v0) * fac
    return clean[-1][1]


def _camera_viewport_at(
    cam: Dict[str, Any],
    w: int,
    h: int,
    t: float,
) -> Tuple[float, float, float, float, float]:
    """Return `(x0, y0, crop_w, crop_h, eff_zoom)` of the camera frustum in canvas pixels at time `t`."""
    cam_w = int(cam["w"]) + (int(cam["w"]) % 2)
    cam_h = int(cam["h"]) + (int(cam["h"]) % 2)
    base_zoom = max(cam_w / float(w), cam_h / float(h))
    anim = cam.get("anim") or {}
    raw_z = _eval_piecewise_kf(anim.get("zoom") or [], "zoom", t) if anim.get("zoom") else 1.0
    eff_zoom = min(10.0, max(1.0, raw_z)) * base_zoom
    cx = _eval_piecewise_kf(anim.get("pos") or [], "x", t) if anim.get("pos") else (w * 0.5)
    cy = _eval_piecewise_kf(anim.get("pos") or [], "y", t) if anim.get("pos") else (h * 0.5)
    cw = min(float(w), cam_w / eff_zoom)
    ch = min(float(h), cam_h / eff_zoom)
    x0 = max(0.0, min(float(w) - cw, cx - cw * 0.5))
    y0 = max(0.0, min(float(h) - ch, cy - ch * 0.5))
    return x0, y0, cw, ch, eff_zoom


def _compute_layer_camera_visibility(
    layer: Dict[str, Any],
    meta: Dict[str, Any],
    cam: Optional[Dict[str, Any]],
    w: int,
    h: int,
    duration: float,
    fps: int,
    margin_px: float = 250.0,
) -> Optional[Tuple[float, float]]:
    """
    Check if a non-fullscreen layer intersects the camera frustum (+ `margin_px`) during `[ts, te]`.
    Returns:
      - `None` if guaranteed completely off-screen for the entire `[ts, te]` window (safe to cull).
      - `(ts, clipped_te)` where `clipped_te <= te` if the layer leaves the frustum permanently
        before `te` (never shifts `ts` so animation phase stays 100% identical).
    """
    if not cam or meta["kind"] == "fullscreen":
        return (meta["ts"], meta["te"])
    pos = meta.get("pos")
    if not pos:
        return (meta["ts"], meta["te"])

    ts = float(meta["ts"])
    te = float(meta["te"])
    t_lo = max(0.0, ts)
    t_hi = min(float(duration), te)
    if t_hi < t_lo:
        return None

    # Include extra slack for bounce/wobble animations if configured
    anim_cfg = meta.get("anim_cfg") or {}
    extra_y = 0.0
    if isinstance(anim_cfg.get("bounce"), dict):
        extra_y += abs(float(anim_cfg["bounce"].get("amplitude", 0.0)))
    if isinstance(anim_cfg.get("wobble"), dict):
        extra_y += abs(float(anim_cfg["wobble"].get("amplitude", 0.0)))

    mx = float(margin_px)
    my = float(margin_px) + extra_y
    # Player anchor is at feet (ground_y); body extends ~340px upward so keep a generous bottom margin
    my_bottom = max(my, 380.0 + extra_y)
    has_gy = "ground_y" in pos[0]

    step_dt = 1.0 / max(1, int(fps))
    n_steps = max(2, int(math.ceil((t_hi - t_lo) / step_dt)))
    last_vis_t: Optional[float] = None
    for k in range(n_steps + 1):
        t = t_lo + (t_hi - t_lo) * (k / float(n_steps))
        px = _eval_piecewise_kf(pos, "x", t)
        py = _eval_piecewise_kf(pos, "y", t)
        gy = _eval_piecewise_kf(pos, "ground_y", t) if has_gy else py
        vx0, vy0, vcw, vch, _ = _camera_viewport_at(cam, w, h, t)
        vx1 = vx0 + vcw
        vy1 = vy0 + vch
        in_x = (vx0 - mx) <= px <= (vx1 + mx)
        in_y = ((vy0 - my) <= py <= (vy1 + my_bottom)) or ((vy0 - my) <= gy <= (vy1 + my_bottom))
        if in_x and in_y:
            last_vis_t = t

    if last_vis_t is None:
        return None

    # Keep a small temporal tail pad (3 frames) so exit is always smooth and conservative
    clipped_te = min(te, last_vis_t + (3.0 / max(1, int(fps))))
    return (ts, max(ts + (1.0 / max(1, int(fps))), clipped_te))


def _build_remap_seq(src_pattern: str, frames: List[int], dst_dir: str) -> str:
    """Materialize an exact frame order as a contiguous 0001..N sequence (hardlinks, copy fallback)."""
    import shutil
    os.makedirs(dst_dir, exist_ok=True)
    ext = os.path.splitext(src_pattern)[1]
    last_ok = None
    for i, fn in enumerate(frames, 1):
        src = src_pattern.replace("%04d", f"{fn:04d}")
        if not os.path.exists(src):
            src = last_ok if last_ok else src
        else:
            last_ok = src
        dst = os.path.join(dst_dir, f"{i:04d}{ext}")
        if os.path.exists(dst):
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    return os.path.join(dst_dir, f"%04d{ext}").replace("\\", "/")


def _list_seq_frames(src_pattern: str) -> List[int]:
    d = os.path.dirname(src_pattern)
    ext = os.path.splitext(src_pattern)[1].lower()
    try:
        return sorted(int(os.path.splitext(f)[0]) for f in os.listdir(d)
                      if f.lower().endswith(ext) and os.path.splitext(f)[0].isdigit())
    except OSError:
        return []


def _append_layer_input_args(
    args: List[str],
    png: str,
    start: int,
    fps: int,
    canvas_duration: float,
    preview_png: bool,
    is_loop: bool,
    meta: Dict[str, Any],
    input_cache: Optional[Dict[Tuple[str, ...], int]] = None,
) -> int:
    """Append optimal FFmpeg input flags for a layer stream (strictly trimmed to active window).

    Uses `-threads 1` per image2 input so 35-50 sprite inputs don't spawn 400+ decoder threads.
    Deduplicates identical input flag+path tuples (e.g. pre-/post-wobble `net.png`, shared RAM-loop ball anim).
    """
    def _emit_or_reuse(in_flags: List[str]) -> int:
        key = tuple(in_flags)
        if input_cache is not None and key in input_cache:
            return input_cache[key]
        idx = args.count("-i")
        args.extend(in_flags)
        if input_cache is not None:
            input_cache[key] = idx
        return idx

    ts = meta["ts"]
    te = meta["te"]
    is_seq = meta["is_seq"]
    if meta["is_static_single"]:
        return _emit_or_reuse(["-threads", "1", "-framerate", str(fps), "-i", png])

    active_dur = round(max(1.0 / fps, min(canvas_duration, te) - ts + (2.0 / fps)), 4)
    loop_offset = int(meta.get("loop_offset", 0) or 0)

    if meta["use_ram_loop"] or meta.get("use_ram_loop_dyn"):
        # Decode each frame of the loop sequence AT MOST once (capped at active window duration
        # unless a loop_offset requires loading the full cycle for trim=start_frame).
        in_flags = ["-threads", "1"]
        if not preview_png and not (is_loop and loop_offset > 0):
            in_flags += ["-t", str(active_dur)]
        in_flags += ["-framerate", str(fps), "-start_number", str(start), "-i", png]
        return _emit_or_reuse(in_flags)

    in_flags = ["-threads", "1"]
    if preview_png and ts > 0:
        in_flags += ["-itsoffset", str(ts)]

    if not preview_png:
        # Strictly trim ALL active streams (including non-looping sequences!) to [ts, te]
        _in_t = round(active_dur + loop_offset / fps, 4) if (is_seq and is_loop and loop_offset > 0) else active_dur
        in_flags += ["-t", str(_in_t)]

    if is_seq:
        if is_loop:
            in_flags += ["-loop", "1"]
        in_flags += ["-framerate", str(fps), "-start_number", str(start), "-i", png]
    else:
        in_flags += ["-loop", "1", "-framerate", str(fps), "-i", png]
    return _emit_or_reuse(in_flags)


_WEBP_CACHE_LOCK = threading.Lock()
_WEBP_CACHE_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB LRU cap
_WEBP_CACHE_EVICT_COUNTER = 0


def _evict_webp_cache_if_needed(cache_root: Path) -> None:
    """Bounded LRU eviction for persistent WebP->PAM cache (keeps SSD footprint <= 4 GB)."""
    global _WEBP_CACHE_EVICT_COUNTER
    _WEBP_CACHE_EVICT_COUNTER += 1
    if _WEBP_CACHE_EVICT_COUNTER % 25 != 1:
        return
    try:
        entries = []
        total_bytes = 0
        for sub in cache_root.iterdir():
            if not sub.is_dir():
                continue
            sz = 0
            mt = sub.stat().st_mtime
            for f in sub.iterdir():
                if f.is_file():
                    st = f.stat()
                    sz += st.st_size
                    if st.st_mtime > mt:
                        mt = st.st_mtime
            total_bytes += sz
            entries.append((mt, sz, sub))
        if total_bytes <= _WEBP_CACHE_MAX_BYTES:
            return
        now_ts = time.time()
        entries.sort(key=lambda x: x[0])  # oldest first
        target = int(_WEBP_CACHE_MAX_BYTES * 0.80)
        for mt, sz, sub in entries:
            if total_bytes <= target:
                break
            if (now_ts - mt) < 600.0:
                continue  # Never evict folders touched by an active/recent render
            shutil.rmtree(sub, ignore_errors=True)
            total_bytes -= sz
    except Exception:
        pass


def _atomic_replace_with_retry(
    tmp_p: str,
    dst_p: str,
    *,
    allow_existing_on_conflict: bool = False,
    max_attempts: int = 5,
) -> bool:
    """Windows-safe atomic replace with bounded retry + jitter on WinError 5/32.

    Always cleans up `tmp_p` in `finally` if it still exists.
    Returns True if `tmp_p` replaced `dst_p`, False if an already-written valid
    `dst_p` was accepted after a parallel-worker conflict.
    """
    delays = (0.02, 0.04, 0.06, 0.10, 0.15)
    try:
        for attempt in range(max_attempts):
            try:
                os.replace(tmp_p, dst_p)
                return True
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                is_win_lock = isinstance(exc, PermissionError) or winerr in (5, 32)
                if not is_win_lock:
                    raise
                if (
                    allow_existing_on_conflict
                    and os.path.isfile(dst_p)
                    and os.path.getsize(dst_p) > 0
                ):
                    return False
                if attempt + 1 >= max_attempts:
                    raise
                base_wait = delays[min(attempt, len(delays) - 1)]
                time.sleep(base_wait + random.uniform(0.0, 0.015))
        return False
    finally:
        if os.path.exists(tmp_p):
            try:
                os.unlink(tmp_p)
            except OSError:
                pass


def _ensure_cached_webp_seq_png(
    src_dir: str,
    f_min: int,
    f_max: int,
    cache_root: Path,
) -> Tuple[str, int]:
    """Thread- & multiprocess-safe atomic persistent WebP->PNG (compress_level=1) cache in `scratch/cache/webp_png_cache`.

    `compress_level=1` is ~30x smaller than raw/c=0 (~145 MB vs 4.4 GB per match) AND faster for FFmpeg to read.
    Source `assets/actions_stylized/` is strictly read-only. Returns `(dst_dir, n_converted)`.
    """
    abs_src = os.path.abspath(src_dir).replace("\\", "/")
    dir_key = hashlib.sha1(abs_src.lower().encode("utf-8")).hexdigest()[:16]
    dst_dir_p = cache_root / f"seq_{dir_key}"
    dst_dir = str(dst_dir_p).replace("\\", "/")
    meta_path = dst_dir_p / ".meta.json"

    with _WEBP_CACHE_LOCK:
        dst_dir_p.mkdir(parents=True, exist_ok=True)
        meta_map: Dict[str, str] = {}
        if meta_path.is_file():
            try:
                meta_map = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta_map = {}

        to_convert: List[Tuple[int, str, str, bool]] = []
        for fn in sorted(os.listdir(src_dir)):
            if not fn.lower().endswith(".webp"):
                continue
            stem = os.path.splitext(fn)[0]
            if not stem.isdigit():
                continue
            fnum = int(stem)
            if not (f_min <= fnum <= f_max):
                continue
            src_p = os.path.join(src_dir, fn)
            st = os.stat(src_p)
            sig = f"{st.st_size}_{st.st_mtime_ns}"
            dst_p = os.path.join(dst_dir, f"{stem}.png")
            prev_sig = meta_map.get(stem)
            if prev_sig == sig and os.path.isfile(dst_p):
                continue
            is_stale_overwrite = prev_sig is not None and prev_sig != sig
            to_convert.append((fnum, fn, sig, is_stale_overwrite))

    if not to_convert:
        return dst_dir, 0

    pid = os.getpid()

    def _conv_one(item: Tuple[int, str, str, bool]) -> Tuple[str, str]:
        _fnum_i, fn_item, sig_item, is_stale_i = item
        stem_i = os.path.splitext(fn_item)[0]
        dst_p = os.path.join(dst_dir, f"{stem_i}.png")
        local_tid = threading.get_ident()
        tmp_p = os.path.join(dst_dir, f".{stem_i}.{pid}.{local_tid}.tmp")
        try:
            with Image.open(os.path.join(src_dir, fn_item)) as _im:
                _rgba = _im if _im.mode == "RGBA" else _im.convert("RGBA")
                _rgba.save(tmp_p, format="PNG", compress_level=1)
            _atomic_replace_with_retry(
                tmp_p,
                dst_p,
                allow_existing_on_conflict=not is_stale_i,
            )
        finally:
            if os.path.exists(tmp_p):
                try:
                    os.unlink(tmp_p)
                except OSError:
                    pass
        return stem_i, sig_item

    from concurrent.futures import ThreadPoolExecutor
    _n_workers = min(8, max(2, os.cpu_count() or 4), len(to_convert))
    done_pairs: List[Tuple[str, str]] = []
    if _n_workers <= 1:
        done_pairs = [_conv_one(it) for it in to_convert]
    else:
        with ThreadPoolExecutor(max_workers=_n_workers) as _pool:
            done_pairs = list(_pool.map(_conv_one, to_convert))

    with _WEBP_CACHE_LOCK:
        meta_tid = threading.get_ident()
        meta_delays = (0.02, 0.04, 0.06, 0.10, 0.15)
        for attempt in range(5):
            cur_meta: Dict[str, str] = {}
            if meta_path.is_file():
                try:
                    cur_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    cur_meta = {}
            for k_s, v_s in done_pairs:
                cur_meta[k_s] = v_s
            tmp_m = dst_dir_p / f".meta.{pid}.{meta_tid}.tmp"
            try:
                tmp_m.write_text(json.dumps(cur_meta), encoding="utf-8")
                os.replace(str(tmp_m), str(meta_path))
                break
            except OSError as exc:
                winerr = getattr(exc, "winerror", None)
                is_win_lock = isinstance(exc, PermissionError) or winerr in (5, 32)
                if not is_win_lock or attempt + 1 >= 5:
                    raise
                time.sleep(meta_delays[min(attempt, len(meta_delays) - 1)] + random.uniform(0.0, 0.015))
            finally:
                if tmp_m.exists():
                    try:
                        tmp_m.unlink()
                    except OSError:
                        pass
        _evict_webp_cache_if_needed(cache_root)

    return dst_dir, len(done_pairs)


def _build_camera_segments(
    zoom_kfs: List[Dict[str, Any]],
    fps: int,
    duration: float,
) -> List[Tuple[str, Optional[float], int, int]]:
    """
    Partition `[0, total_frames)` into contiguous `("const", raw_z, f0, f1)` and
    `("ramp", None, f0, f1)` frame spans with zero gaps and zero overlaps.
    """
    total_frames = max(1, int(round(duration * fps)))
    clean = sorted([(float(k["t"]), float(k["zoom"])) for k in zoom_kfs], key=lambda x: x[0])
    if not clean:
        return [("const", 1.0, 0, total_frames)]

    # Build time intervals: (kind, z_val_or_None, t0, t1)
    intervals: List[Tuple[str, Optional[float], float, float]] = []
    if clean[0][0] > 1e-6:
        intervals.append(("const", clean[0][1], 0.0, clean[0][0]))
    for i in range(len(clean) - 1):
        t0, z0 = clean[i]
        t1, z1 = clean[i + 1]
        if t1 - t0 <= 1e-6:
            continue
        if abs(z1 - z0) < 1e-4:
            intervals.append(("const", z0, t0, t1))
        else:
            intervals.append(("ramp", None, t0, t1))
    if clean[-1][0] < duration + 1e-6:
        intervals.append(("const", clean[-1][1], clean[-1][0], duration + 1.0))

    # Classify each frame f at exact global timestamp t = f / fps
    spans: List[Tuple[str, Optional[float], int, int]] = []
    for f in range(total_frames):
        t = f / float(fps)
        f_kind = "const"
        f_z: Optional[float] = clean[-1][1]
        matched = False
        # First check exact match inside any constant interval (boundaries belong to const!)
        for ikind, iz, it0, it1 in intervals:
            if ikind == "const" and (it0 - 1e-9) <= t <= (it1 + 1e-9):
                f_kind = "const"
                f_z = iz
                matched = True
                break
        if not matched:
            for ikind, iz, it0, it1 in intervals:
                if ikind == "ramp" and (it0 - 1e-9) <= t <= (it1 + 1e-9):
                    f_kind = "ramp"
                    f_z = None
                    matched = True
                    break

        if spans and spans[-1][0] == f_kind and (
            f_kind == "ramp"
            or (spans[-1][1] is not None and f_z is not None and abs(spans[-1][1] - f_z) < 1e-4)
        ):
            prev = spans[-1]
            spans[-1] = (prev[0], prev[1], prev[2], f + 1)
        else:
            spans.append((f_kind, f_z, f, f + 1))

    return spans


def _compute_ramp_roi(
    cam: Dict[str, Any],
    w: int,
    h: int,
    fps: int,
    f0: int,
    f1: int,
    pad_px: int = 16,
) -> Tuple[int, int, int, int]:
    """
    Compute the tight even source ROI `(roi_x, roi_y, roi_w, roi_h)` inside `w x h`
    that contains the full camera viewport across all frames `f in [f0, f1)`.
    """
    cam_w = int(cam["w"]) + (int(cam["w"]) % 2)
    cam_h = int(cam["h"]) + (int(cam["h"]) % 2)
    min_x0, min_y0 = float(w), float(h)
    max_x1, max_y1 = 0.0, 0.0
    min_eff_z = 1e9

    for f in range(f0, max(f0 + 1, f1)):
        t = f / float(fps)
        x0, y0, cw, ch, eff_z = _camera_viewport_at(cam, w, h, t)
        min_x0 = min(min_x0, x0)
        min_y0 = min(min_y0, y0)
        max_x1 = max(max_x1, x0 + cw)
        max_y1 = max(max_y1, y0 + ch)
        min_eff_z = min(min_eff_z, eff_z)

    # Expand by pad_px and align to even coordinates inside [0, w] x [0, h]
    rx0 = max(0, (int(math.floor(min_x0 - pad_px)) // 2) * 2)
    ry0 = max(0, (int(math.floor(min_y0 - pad_px)) // 2) * 2)
    rx1 = min(w - (w % 2), ((int(math.ceil(max_x1 + pad_px)) + 1) // 2) * 2)
    ry1 = min(h - (h % 2), ((int(math.ceil(max_y1 + pad_px)) + 1) // 2) * 2)

    rw = max(2, rx1 - rx0)
    rh = max(2, ry1 - ry0)

    # Guarantee scaled ROI is ALWAYS >= cam_w x cam_h even at the minimum zoom of this ramp
    min_req_w = min(w - (w % 2), ((int(math.ceil((cam_w + 4.0) / max(1e-6, min_eff_z))) + 1) // 2) * 2)
    min_req_h = min(h - (h % 2), ((int(math.ceil((cam_h + 4.0) / max(1e-6, min_eff_z))) + 1) // 2) * 2)
    if rw < min_req_w:
        diff = min_req_w - rw
        rx0 = max(0, rx0 - ((diff // 2) // 2) * 2)
        rw = min(w - (w % 2) - rx0, min_req_w)
        if rw < min_req_w:
            rx0 = max(0, (w - (w % 2)) - min_req_w)
            rw = min_req_w
    if rh < min_req_h:
        diff = min_req_h - rh
        ry0 = max(0, ry0 - ((diff // 2) // 2) * 2)
        rh = min(h - (h % 2) - ry0, min_req_h)
        if rh < min_req_h:
            ry0 = max(0, (h - (h % 2)) - min_req_h)
            rh = min_req_h

    return rx0, ry0, rw, rh


def _build_camera_filter_node(
    fg: List[str],
    current: str,
    cam: Dict[str, Any],
    w: int,
    h: int,
    fps: int = 30,
    duration: float = 0.0,
    preview_png: bool = False,
) -> str:
    """Append optimized pan/zoom camera filter nodes (segmented const-zoom + ROI pre-crop ramps)."""
    cam_w = int(cam["w"]) + (int(cam["w"]) % 2)
    cam_h = int(cam["h"]) + (int(cam["h"]) % 2)
    print(f"[Regisseur] Kamera-Ausgabeformat: {cam_w}x{cam_h}", flush=True)

    cam_x_expr = piecewise(cam["anim"]["pos"], "x")
    cam_y_expr = piecewise(cam["anim"]["pos"], "y")
    raw_zoom = _fold_const_expr(piecewise(cam["anim"]["zoom"], "zoom"))
    base_zoom = max(cam_w / w, cam_h / h)

    if not _has_time_var(raw_zoom):
        try:
            raw_zoom_val = min(10.0, max(1.0, float(raw_zoom)))
        except ValueError:
            raw_zoom_val = None
    else:
        raw_zoom_val = None

    def _emit_const_zoom_chain(in_lbl: str, out_lbl: str, z_raw: float, trim_prefix: str = "", post_setpts: bool = False) -> None:
        eff_zoom = min(10.0, max(1.0, z_raw)) * base_zoom
        crop_w_src = max(2, min(w - (w % 2), int(round((cam_w / eff_zoom) / 2.0)) * 2))
        crop_h_src = max(2, min(h - (h % 2), int(round((cam_h / eff_zoom) / 2.0)) * 2))
        target_x_src = f"({cam_x_expr})-({crop_w_src}/2.0)"
        target_y_src = f"({cam_y_expr})-({crop_h_src}/2.0)"
        limit_x_src = max(0, w - crop_w_src)
        limit_y_src = max(0, h - crop_h_src)
        crop_x_safe = safe_expr(f"max(0,min({limit_x_src},{target_x_src}))")
        crop_y_safe = safe_expr(f"max(0,min({limit_y_src},{target_y_src}))")
        tail = ",setpts=PTS-STARTPTS" if post_setpts else ""
        if trim_prefix:
            fg.append(
                f"{in_lbl}{trim_prefix},"
                f"crop=w={crop_w_src}:h={crop_h_src}:x={crop_x_safe}:y={crop_y_safe},"
                f"scale=w={cam_w}:h={cam_h}:flags=bilinear{tail}{out_lbl}"
            )
        else:
            fg.append(f"{in_lbl}crop=w={crop_w_src}:h={crop_h_src}:x={crop_x_safe}:y={crop_y_safe}[cam_cropped]")
            fg.append(f"[cam_cropped]scale=w={cam_w}:h={cam_h}:flags=bilinear{tail}{out_lbl}")

    if raw_zoom_val is not None:
        eff_zoom = raw_zoom_val * base_zoom
        if abs(eff_zoom - 1.0) < 1e-4 and cam_w == w and cam_h == h:
            return current
        _emit_const_zoom_chain(current, "[cam_final]", raw_zoom_val)
        return "[cam_final]"

    zoom_expr = f"min(10.0, max(1.0, {raw_zoom})) * {base_zoom}"

    def _emit_ramp_chain(
        in_lbl: str,
        out_lbl: str,
        f0: int,
        f1: int,
        trim_prefix: str = "",
        post_setpts: bool = False,
        named_scaled_lbl: Optional[str] = None,
    ) -> None:
        rx0, ry0, rw, rh = _compute_ramp_roi(cam, w, h, fps, f0, f1)
        use_roi = (rw < w - 16) or (rh < h - 16)
        tail = ",setpts=PTS-STARTPTS" if post_setpts else ""
        x_full = f"max(0,min((({w}*({zoom_expr}))-({cam_w})),(({cam_x_expr})*({zoom_expr}))-({cam_w})/2))"
        y_full = f"max(0,min((({h}*({zoom_expr}))-({cam_h})),(({cam_y_expr})*({zoom_expr}))-({cam_h})/2))"

        # NOTE: Never use FFmpeg's `iw-ow` / `ih-oh` inside `crop` after `scale=eval=frame`!
        # In libavfilter/vf_crop.c, `iw`/`ih` are frozen at frame-0 config_input() dimensions
        # (e.g. 2560 at zoom=1.0 -> ih-oh=0), which pins crop_y=0 (tribune/roof) across the
        # entire zoom ramp until snapping hard at the next const-zoom segment.
        # Clamping against the exact per-frame even scaled dimensions (`sc_w_raw - cam_w`,
        # `sc_h_raw - cam_h`) guarantees BOTH zero OOB crop AND smooth per-frame tracking.
        if use_roi:
            sc_w_raw = f"max({cam_w},trunc(({rw}*({zoom_expr}))/2)*2)"
            sc_h_raw = f"max({cam_h},trunc(({rh}*({zoom_expr}))/2)*2)"
            sc_w = safe_expr(sc_w_raw)
            sc_h = safe_expr(sc_h_raw)
            cx_safe = safe_expr(f"max(0,min(({sc_w_raw})-({cam_w}),({x_full})-({rx0})*({zoom_expr})))")
            cy_safe = safe_expr(f"max(0,min(({sc_h_raw})-({cam_h}),({y_full})-({ry0})*({zoom_expr})))")
            pre = f"{trim_prefix},crop=w={rw}:h={rh}:x={rx0}:y={ry0}" if trim_prefix else f"crop=w={rw}:h={rh}:x={rx0}:y={ry0}"
        else:
            sc_w_raw = f"max({cam_w},trunc(({w}*({zoom_expr}))/2)*2)"
            sc_h_raw = f"max({cam_h},trunc(({h}*({zoom_expr}))/2)*2)"
            sc_w = safe_expr(sc_w_raw)
            sc_h = safe_expr(sc_h_raw)
            cx_safe = safe_expr(f"max(0,min(({sc_w_raw})-({cam_w}),{x_full}))")
            cy_safe = safe_expr(f"max(0,min(({sc_h_raw})-({cam_h}),{y_full}))")
            pre = trim_prefix

        pre_comma = f"{pre}," if pre else ""
        if named_scaled_lbl:
            fg.append(f"{in_lbl}{pre_comma}scale=w={sc_w}:h={sc_h}:eval=frame:flags=fast_bilinear{named_scaled_lbl}")
            fg.append(f"{named_scaled_lbl}crop=w={cam_w}:h={cam_h}:x={cx_safe}:y={cy_safe}{tail}{out_lbl}")
        else:
            fg.append(
                f"{in_lbl}{pre_comma}scale=w={sc_w}:h={sc_h}:eval=frame:flags=fast_bilinear,"
                f"crop=w={cam_w}:h={cam_h}:x={cx_safe}:y={cy_safe}{tail}{out_lbl}"
            )

    # Segmented Camera Pass: constant-zoom spans use fast crop->scale (zero mega-canvas upscale),
    # short dynamic-zoom ramps scale ONLY their tight union source ROI!
    if (not preview_png) and duration > 0.0:
        spans = _build_camera_segments(cam["anim"]["zoom"], fps=fps, duration=duration)
        if len(spans) == 1 and spans[0][0] == "const" and spans[0][1] is not None:
            _emit_const_zoom_chain(current, "[cam_final]", spans[0][1])
            return "[cam_final]"
        if len(spans) > 1:
            k_count = len(spans)
            split_outs = "".join(f"[cam_seg_in_{k}]" for k in range(k_count))
            fg.append(f"{current}split={k_count}{split_outs}")
            seg_out_labels: List[str] = []
            for k, (skind, sz, f0, f1) in enumerate(spans):
                in_lbl = f"[cam_seg_in_{k}]"
                out_lbl = f"[cam_seg_out_{k}]"
                seg_out_labels.append(out_lbl)
                # Keep global PTS during crop/scale so 't' matches keyframes; reset PTS only before concat!
                trim_prefix = f"trim=start_frame={f0}:end_frame={f1}" if k < k_count - 1 else f"trim=start_frame={f0}"
                if skind == "const" and sz is not None:
                    _emit_const_zoom_chain(in_lbl, out_lbl, sz, trim_prefix=trim_prefix, post_setpts=True)
                else:
                    _emit_ramp_chain(in_lbl, out_lbl, f0, f1, trim_prefix=trim_prefix, post_setpts=True)
            fg.append("".join(seg_out_labels) + f"concat=n={k_count}:v=1:a=0[cam_final]")
            return "[cam_final]"

    # Single dynamic ramp (or preview_png): ROI pre-crop + dynamic scale without split/concat
    total_f = max(1, int(round(max(duration, 0.1) * fps)))
    _emit_ramp_chain(current, "[cam_final]", 0, total_f, named_scaled_lbl="[cam_scaled]")
    return "[cam_final]"


def build(job: Dict[str, Any], ffmpeg: str, paths: Dict[str, Any], preview_png: bool = False, preview_sec: float = 0.0) -> Tuple[List[str], str, str]:
    fps = int(job["fps"])
    duration = float(job["duration_sec"])
    out_mp4 = norm_path(job["out_mp4"])

    out_file = out_mp4
    if preview_png:
        base, _ = os.path.splitext(out_mp4)
        out_file = f"{base}.png"
        preview_sec = float(preview_sec or 0.0)

    canvas = job["canvas"]
    # Fix for FFmpeg "Padded dimensions cannot be smaller than input": 
    # Force even dimensions to prevent implicit yuv420p chroma padding
    w = int(canvas["w"]) + (int(canvas["w"]) % 2)
    h = int(canvas["h"]) + (int(canvas["h"]) % 2)

    layers: List[Dict[str, Any]] = list(job["layers"])
    # Harte Invariante: contact_shadow_* immer strikt VOR allen Spieler-Sprites (nie über vorderen Spielern!)
    # Nur echte Hintergrund-Layer (nicht bg_goal_*/bg_net_*) vor den Schatten lassen!
    _sh_layers = [L for L in layers if str(L.get("name", "")).startswith("contact_shadow_")]
    if _sh_layers:
        def _is_true_bg(L_item: Dict[str, Any]) -> bool:
            nm = str(L_item.get("name", ""))
            return nm.startswith("bg_") and not nm.startswith(_GOAL_AND_NET_LAYER_PREFIXES)
        _bg_pre = [L for L in layers if _is_true_bg(L)]
        _other = [L for L in layers if (not str(L.get("name", "")).startswith("contact_shadow_")) and (not _is_true_bg(L))]
        layers = _bg_pre + _sh_layers + _other


    global_anchor = job.get("global_anchor", {})
    if not global_anchor or ("x" not in global_anchor or "y" not in global_anchor):
        try:
            pd_path = Path(__file__).resolve().parent.parent / "config" / "engine" / "player_defaults.json"
            if pd_path.exists():
                with open(pd_path, "r", encoding="utf-8") as f:
                    global_anchor = json.load(f).get("anchor", {})
        except Exception:
            pass
    anchor_x = float(global_anchor.get("x", 512.0))
    anchor_y = float(global_anchor.get("y", 755.0))

    # SSOT Schatten-Parameter für den 55°-Kamerawinkel
    shadow_defaults = job.get("shadow_defaults", {})
    if not shadow_defaults:
        try:
            pd_path = Path(__file__).resolve().parent.parent / "config" / "engine" / "player_defaults.json"
            if pd_path.exists():
                with open(pd_path, "r", encoding="utf-8") as f:
                    shadow_defaults = json.load(f).get("shadow", {})
        except Exception:
            pass

    default_shadow_squash = float(shadow_defaults.get("shadow_squash", 0.25))
    default_shadow_y_offset = float(shadow_defaults.get("shadow_y_offset", 0.0))

    # Bei Preview-PNG: Bis preview_sec + 1 Frame Canvas generieren
    fps_canvas = fps
    canvas_duration = (preview_sec + 1.0 / fps_canvas) if preview_png else duration

    # Empirisch optimale Thread-Balance (bei parallelem 2-Akt-Render halbiert, um CPU-Thrashing zu vermeiden)
    _is_parallel_worker = bool((job.get("render") or {}).get("parallel_worker", False))
    _n_cpu = os.cpu_count() or 4
    n_filt_threads = max(2, min(3, _n_cpu // 4)) if _is_parallel_worker else max(2, min(4, _n_cpu))
    args: List[str] = [
        ffmpeg, "-y", "-nostdin", "-v", "warning",
        "-filter_threads", str(n_filt_threads), "-filter_complex_threads", str(n_filt_threads),
    ]

    # -progress pipe:1 nur für MP4 (PNG gibt keinen Frame-Counter aus)
    if not preview_png:
        args += ["-progress", "pipe:1"]
    fg: List[str] = []

    # 1. HINTERGRUND-LAYER (inkl. Stadion-Master-Plate-Caching & 4s-Crowd-Loop)
    view_name = job.get("view")
    plate_view_id = str(view_name or "custom_bg")
    bg_files: List[Path] = []
    stadium_layers_dir: Optional[Path] = None

    proj_root = Path(paths.get("project_root", "."))
    backgrounds_root = Path(paths.get("background_assets_dir", "assets/backgrounds"))
    if not backgrounds_root.is_absolute():
        backgrounds_root = proj_root / backgrounds_root

    if not view_name:
        print("[WARN] Kein 'view' im Composite-Job definiert. Hintergrund bleibt schwarz.", flush=True)
    else:
        view_dir = backgrounds_root / view_name
        if view_name == "side_view":
            goal_side = str(job.get("goal_side") or "home").lower()
            side_sub = view_dir / f"{goal_side}_side"
            if side_sub.is_dir():
                view_dir = side_sub
                plate_view_id = f"side_view_{goal_side}"

        if not view_dir.is_dir():
            print(f"[WARN] View-Ordner '{view_dir}' nicht gefunden. Hintergrund bleibt schwarz.", flush=True)
        else:
            cand_stad_dir = view_dir / "stadium_layers"
            if cand_stad_dir.is_dir() and (cand_stad_dir / "tribune_base.png").is_file():
                stadium_layers_dir = cand_stad_dir

            # Lade alle Hintergrund- und Tor-Layer (1, 2, 3, 4...) als Basis-Stack hinter den Spielern.
            # Schliesse nur explizite Vordergrund-Masken (*_mask.png / *_overlay.png) aus,
            # sowie Dateien, die bereits als sortierbare Layer im Job uebergeben werden.
            layer_png_names = {Path(l.get("png", "")).name for l in layers if l.get("png")}
            all_files = sorted([f for f in view_dir.iterdir() if f.is_file() and f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.mp4', '.webp']])
            bg_files = [
                f for f in all_files
                if "mask" not in f.stem.lower()
                and "overlay" not in f.stem.lower()
                and "preview" not in f.stem.lower()
                and "goal" not in f.stem.lower()
                and "net" not in f.stem.lower()
                and f.stem.lower() != "3"
                and f.name not in layer_png_names
            ]

            # If both field_*.png and pitch_*.png exist, prioritize field_*.png and avoid duplicating the pitch base
            has_field = any("field" in f.stem.lower() for f in bg_files)
            if has_field:
                bg_files = [f for f in bg_files if "pitch" not in f.stem.lower()]

            if not bg_files and job.get("bg", {}).get("src"):
                bg_p = Path(job["bg"]["src"])
                if bg_p.is_file():
                    bg_files = [bg_p]

            if not bg_files:
                print(f"[WARN] Keine Base-Layer-Dateien im View-Ordner '{view_dir}' gefunden.", flush=True)

    home_club = str(
        job.get("home_club")
        or (job.get("match_context") or {}).get("home_team")
        or job.get("home_team")
        or ""
    ).strip() or None

    if view_name == "goal_review" and view_dir.is_dir():
        # SSOT goal_review Hintergrund-Stack: tinted_crowd (hinten) -> pitch (vorne)
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from pipeline.core.goal_review_assets import build_tinted_crowd_for_club
            tinted_crowd_path = build_tinted_crowd_for_club(home_club or "neutral", project_root=proj_root)
            pitch_png_path = view_dir / "pitch.png"
            gr_bg: List[Path] = [tinted_crowd_path]
            if pitch_png_path.is_file():
                gr_bg.append(pitch_png_path)
            bg_files = gr_bg
        except Exception as _gr_err:
            print(f"[WARN] goal_review Crowd-Tint fehlgeschlagen ({_gr_err}), nutze Fallback-Layer.", flush=True)

    stadium_mode = str(job.get("stadium_mode") or ("loop" if job.get("stadium_loop") else "static")).strip().lower()
    wants_loop_requested = (stadium_mode == "loop" or bool(job.get("stadium_loop", False))) and not preview_png

    prebaked_loop: Optional[Path] = None
    if wants_loop_requested and home_club:
        prebaked_loop = find_prebaked_club_stadium_asset(
            backgrounds_root=backgrounds_root,
            home_club=home_club,
            plate_view_id=plate_view_id,
            w=w,
            h=h,
            kind="mp4",
        )
        if prebaked_loop is not None:
            bg_files = [prebaked_loop]

    wants_stadium_loop = (
        wants_loop_requested
        and prebaked_loop is None
        and stadium_layers_dir is not None
        and bool(bg_files)
        and all(f.suffix.lower() in STATIC_BG_EXTS for f in bg_files)
    )

    if wants_stadium_loop:
        try:
            plate_cache_dir = resolve_stadium_plate_cache_dir(paths)
            loop_mp4_path = get_or_build_stadium_crowd_loop_mp4(
                view_id=plate_view_id,
                bg_files=bg_files,
                stadium_layers_dir=stadium_layers_dir,
                w=w,
                h=h,
                fps=fps_canvas,
                cache_dir=plate_cache_dir,
                ffmpeg_cmd=ffmpeg,
                paths=paths,
                home_club=home_club,
                job=job,
            )
            bg_files = [loop_mp4_path]
        except Exception as exc:
            print(f"[WARN] Stadion-4s-Loop fehlgeschlagen, nutze statischen Master-Plate-Fallback: {exc}", flush=True)

    master_plate_path: Optional[Path] = None
    if bool(job.get("use_stadium_plate_cache", True)) and home_club and not prebaked_loop:
        master_plate_path = find_prebaked_club_stadium_asset(
            backgrounds_root=backgrounds_root,
            home_club=home_club,
            plate_view_id=plate_view_id,
            w=w,
            h=h,
            kind="png",
        )
        if master_plate_path is not None and "front" in str(plate_view_id or "").lower():
            try:
                plate_cache_dir = resolve_stadium_plate_cache_dir(paths)
                master_plate_path = _ensure_prebaked_front_ad_boards(
                    master_plate_path, plate_cache_dir, plate_view_id, home_club, paths, job, w, h
                )
            except Exception as exc:
                print(f"[WARN] Prebaked Front-Banden-Patch fehlgeschlagen: {exc}", flush=True)

    can_use_master_plate = (
        master_plate_path is None
        and bool(bg_files)
        and bool(job.get("use_stadium_plate_cache", True))
        and all(f.suffix.lower() in STATIC_BG_EXTS for f in bg_files)
    )
    if can_use_master_plate:
        try:
            plate_cache_dir = resolve_stadium_plate_cache_dir(paths)
            master_plate_path = get_or_build_stadium_master_plate(
                view_id=plate_view_id,
                bg_files=bg_files,
                w=w,
                h=h,
                cache_dir=plate_cache_dir,
                stadium_layers_dir=stadium_layers_dir,
                home_club=home_club,
                paths=paths,
                job=job,
            )
        except Exception as exc:
            print(f"[WARN] Stadion-Master-Plate-Cache fehlgeschlagen, nutze Einzel-Layer-Fallback: {exc}", flush=True)
            master_plate_path = None

    if master_plate_path is not None:
        # Decode static master plate ONCE and loop in RAM (avoids 180x PNG disk re-decode)
        args += [
            "-framerate", str(fps_canvas),
            "-i", str(master_plate_path.resolve()),
        ]
        try:
            with Image.open(master_plate_path) as pim_chk:
                needs_scale = (pim_chk.size != (int(w), int(h)))
        except Exception:
            needs_scale = False

        if needs_scale:
            fg.append(f"[0:v]scale={w}:{h}:flags=bilinear[main]")
        else:
            fg.append("[0:v]copy[main]")
        # Convert the single master plate frame ONCE to yuv420p before RAM-looping
        # (2.67x less memory bandwidth across 70+ overlays & zero per-frame RGB->YUV conversion)
        fg.append(
            f"[main]format=yuv420p,loop=loop=-1:size=1:start=0,setpts=N/({fps_canvas}*TB),trim=duration={canvas_duration}[main_loop]"
        )
        current = "[main_loop]"
    else:
        args += ["-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:r={fps_canvas}:d={canvas_duration}"]
        fg.append("[0:v]copy[bg_base]")
        current_bg = "[bg_base]"

        for bg_file in bg_files:
            src = str(bg_file.resolve())
            idx = args.count("-i")

            if src.lower().endswith(".mp4"):
                args += ["-stream_loop", "-1", "-i", src]
            else:
                args += ["-loop", "1", "-i", src]

            fg.append(f"[{idx}:v]scale={w}:{h}[bg_scaled_{idx}]")
            fg.append(f"{current_bg}[bg_scaled_{idx}]overlay[bg_out_{idx}]")
            current_bg = f"[bg_out_{idx}]"

        fg.append(f"{current_bg}format=yuv420p[main]")
        current = "[main]"

    # Berechne den Startindex fuer spaetere Layer-Inputs.
    # Background-Assets fuegen bereits mehrere -i Inputs hinzu, daher muss
    # die erste Layer-Input-Nummer relativ zu den bereits vorhandenen Eingaengen sein.
    layer_input_start = args.count("-i")

    valid_layers: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    cam_cfg = job.get("camera")
    culled_layers = 0
    input_cache: Dict[Tuple[str, ...], int] = {}
    import atexit as _atexit
    import tempfile as _tempfile
    import time as _time
    # Per-job temp dir for zero-copy 3-phase remap hardlinks + persistent WebP->PAM cache in scratch/cache/webp_png_cache
    _webp_tmp_obj = _tempfile.TemporaryDirectory(prefix="overturbo_remap_")
    _atexit.register(_webp_tmp_obj.cleanup)
    _webp_cache_env = os.environ.get("OVERTURBO_WEBP_CACHE_DIR", "").strip()
    _webp_cache_root = Path(_webp_cache_env) if _webp_cache_env else (proj_root / "scratch" / "cache" / "webp_png_cache")
    _webp_t0 = _time.perf_counter()
    _webp_frames_total = 0
    missing_assets: List[Dict[str, Any]] = []
    job["_render_missing_assets"] = missing_assets

    # Eingaenge anhaengen & vorab analysieren
    for L in layers:
        if "png" in L:
            png = norm_path(L["png"])
            start = int(L.get("start_number", 1))

        elif "src" in L and isinstance(L["src"], dict):
            src_type = L["src"].get("type")

            if src_type in ("png_seq", "webp_seq"):
                png = norm_path(L["src"].get("pattern") or L["src"].get("png") or L["src"].get("webp", ""))
                start = int(L["src"].get("start_number", 0))

            elif src_type in ("png_single", "webp_single"):
                png = norm_path(L["src"].get("png") or L["src"].get("webp") or L["src"].get("file", ""))
                start = 0

            else:
                raise KeyError(f"Unsupported layer src.type: {src_type}")

        else:
            raise KeyError("Layer missing png or src")

        # Dual-Cache Remapping ('photo' -> assets/actions, 'stylized' -> assets/actions_stylized)
        eff_face_mode = (paths or {}).get("face_mode") or job.get("face_mode")
        if eff_face_mode:
            from config.path_resolver import remap_action_sprite_path_for_face_mode
            png = remap_action_sprite_path_for_face_mode(png, eff_face_mode)

        # SSOT action playback overrides (config/engine/action_playback.json)
        _orig_start = start
        _pb_loop_override = None
        _pb_act: Dict[str, Any] = {}
        _pb_cfg: Dict[str, Any] = {}
        _aid = ""
        _loop_len = None
        _norm_png = png.replace("\\", "/")
        _explicit_aid = str(L.get("action_id") or "").strip()
        if "%04d" in png and ("/actions/" in _norm_png or "/actions_stylized/" in _norm_png or _explicit_aid):
            if not hasattr(build, "_action_playback_cfg"):
                _pb_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "engine", "action_playback.json")
                if os.path.isfile(_pb_path):
                    with open(_pb_path, "r", encoding="utf-8") as _f:
                        build._action_playback_cfg = json.load(_f)
                else:
                    build._action_playback_cfg = {}
            _pb_cfg = build._action_playback_cfg
            _norm_parts = _norm_png.split("/")
            _path_aid = _norm_parts[-3] if (len(_norm_parts) >= 3 and _norm_parts[-2].startswith("CAM_")) else ""
            # Prefer explicit action_id so reverse aliases (e.g. action_id='bind_run_to_idle' reading
            # frames from .../bind_idle_to_run/CAM_*/) resolve their own playback entry.
            _aid = _explicit_aid or _path_aid
            if _aid:
                _pb_def = _pb_cfg.get("defaults") or {}
                _pb_act = (_pb_cfg.get("actions") or {}).get(_aid) or {}
                _src_aid = str(_pb_act.get("source_action") or "").strip()
                if _src_aid and _src_aid != _aid and _path_aid == _aid and len(_norm_parts) >= 3:
                    _norm_parts[-3] = _src_aid
                    png = "/".join(_norm_parts)
                    _norm_png = png
                _cfg_start = int(_pb_act.get("start_frame", _pb_def.get("start_frame", start)))
                if start < _cfg_start:
                    start = _cfg_start
                if "loop" in _pb_act:
                    _pb_loop_override = bool(_pb_act["loop"])

        if "%04d" in png:
            test = png.replace("%04d", f"{start:04d}")
        else:
            test = png

        # Fallback .png <-> .webp (actions_stylized frames are stored as .webp)
        if not os.path.exists(test):
            if test.lower().endswith(".png"):
                alt_test = test[:-4] + ".webp"
                if os.path.exists(alt_test):
                    png = png[:-4] + ".webp"
                    test = alt_test
            elif test.lower().endswith(".webp"):
                alt_test = test[:-5] + ".png"
                if os.path.exists(alt_test):
                    png = png[:-5] + ".png"
                    test = alt_test

        is_loop = bool(L.get("loop", False))
        if "src" in L and isinstance(L["src"], dict):
            is_loop = is_loop or bool(L["src"].get("loop", False))
        if _pb_loop_override is not None:
            is_loop = _pb_loop_override

        # Unified sequence-bounds, loop_len, phase_offset & missing-frame fallback handling (C-04):
        # Always compute _loop_len and _loop_offset for ALL looping sequences (even when start==base_start),
        # so action_playback.json end_frame/drop_duplicate_last and L['phase_offset'] always take effect.
        _loop_offset = 0
        _pb_bounded = bool(_pb_act) and bool(_pb_act.get("end_frame") is not None or _pb_act.get("loop_range") or _pb_act.get("drop_duplicate_last"))
        _raw_phase_offset = int(L.get("phase_offset", 0) or 0)
        if "%04d" in png:
            _dir = os.path.dirname(test)
            _found_frames = None
            if os.path.isdir(_dir):
                _pref_ext = os.path.splitext(png)[1].lower()
                _ext_order = (_pref_ext, ".png" if _pref_ext == ".webp" else ".webp") if _pref_ext in (".webp", ".png") else (".webp", ".png")
                for _ext in _ext_order:
                    _cands = sorted(
                        int(os.path.splitext(fn)[0])
                        for fn in os.listdir(_dir)
                        if fn.lower().endswith(_ext) and os.path.splitext(fn)[0].isdigit()
                    )
                    if _cands:
                        _found_frames = (_cands, _ext)
                        break
            if _found_frames:
                _raw_cands, _ext = _found_frames
                _cands = _action_playback.apply_playback_bounds(_raw_cands, _pb_act) if _pb_bounded else list(_raw_cands)
                if is_loop and len(_cands) > 1:
                    if _pb_bounded:
                        _loop_len = len(_cands)
                    _base_start = _cands[0]
                    if start > _base_start:
                        _loop_offset = (start - _base_start) % len(_cands)
                    elif _raw_phase_offset > 0:
                        _loop_offset = _raw_phase_offset % len(_cands)
                    if _loop_offset > 0 or start < _base_start or not os.path.exists(test):
                        if start > _cands[-1] or not os.path.exists(test):
                            _clamped_dbg = _cands[_loop_offset]
                            print(
                                f"   [WRAP] {L.get('name', '?')}: start={start} -> {_clamped_dbg} "
                                f"(base_start={_base_start}, offset={_loop_offset}, len={len(_cands)})",
                                flush=True,
                            )
                        # Always load full cycle from base_start so loop buffer wraps cleanly through 0001..N!
                        start = _base_start
                        png = os.path.join(_dir, f"%04d{_ext}").replace("\\", "/")
                        test = os.path.join(_dir, f"{start:04d}{_ext}").replace("\\", "/")
                elif not os.path.exists(test):
                    _clamped = _cands[0] if start < _cands[0] else _cands[-1]
                    start = _clamped
                    png = os.path.join(_dir, f"%04d{_ext}").replace("\\", "/")
                    test = os.path.join(_dir, f"{start:04d}{_ext}").replace("\\", "/")
            elif not os.path.exists(test):
                # Folder missing/empty -> try actor's idle/CAM_* in same parent
                _orig_missing_test = test
                _norm_dir = _dir.replace("\\", "/")
                _parts = _norm_dir.split("/")
                if len(_parts) >= 3 and _parts[-1].startswith("CAM_"):
                    _cam_name = _parts[-1]
                    _idle_dir = "/".join(_parts[:-2] + ["idle", _cam_name])
                    if os.path.isdir(_idle_dir):
                        for _ext in (".webp", ".png"):
                            _cands = sorted(
                                int(os.path.splitext(fn)[0])
                                for fn in os.listdir(_idle_dir)
                                if fn.lower().endswith(_ext) and os.path.splitext(fn)[0].isdigit()
                            )
                            if _cands:
                                start = _cands[0]
                                png = f"{_idle_dir}/%04d{_ext}"
                                test = f"{_idle_dir}/{start:04d}{_ext}"
                                missing_assets.append({
                                    "layer": str(L.get("name") or "?"),
                                    "entity_id": str(L.get("entity_id") or ""),
                                    "action_id": str(L.get("action_id") or ""),
                                    "view": str(L.get("view") or ""),
                                    "reason": "fallback_to_idle",
                                    "missing_path": _orig_missing_test,
                                    "fallback_path": test,
                                })
                                print(
                                    f"   [WARN] Layer-Asset FEHLT -> Fallback auf idle: {_orig_missing_test} -> {test}",
                                    flush=True,
                                )
                                break

        # NEU: Fehlende Ordner/Dateien sicher abfangen, statt das Skript crashen zu lassen
        if not os.path.exists(test):
            missing_assets.append({
                "layer": str(L.get("name") or "?"),
                "entity_id": str(L.get("entity_id") or ""),
                "action_id": str(L.get("action_id") or ""),
                "view": str(L.get("view") or ""),
                "reason": "dropped",
                "missing_path": test,
            })
            print(f"   [WARN] Layer-Asset FEHLT, Element wird ignoriert: {test}", flush=True)
            continue

        meta = _resolve_layer_scale_and_flags(L, png, is_loop, duration, preview_png)
        meta["test_path"] = test
        meta["loop_offset"] = _loop_offset
        meta["loop_len"] = _loop_len

        # Einheitliches SSOT-Frustum-Culling & Tail-Visibility-Clipping VOR WebP->Temp-PNG-Konvertierung
        # (prueft alle camera_track-Keyframes inkl. Zoom ueber [ts, te] mit +/-280px Sicherheitsrand).
        if cam_cfg and not preview_png:
            vis_win = _compute_layer_camera_visibility(
                L, meta, cam_cfg, w, h, duration, fps, margin_px=280.0
            )
            if vis_win is None:
                culled_layers += 1
                continue
            meta["te"] = min(meta["te"], vis_win[1])

        # Workaround for FFmpeg built-in webp decoder silently dropping valid frames in %04d.webp sequences
        # (verified even on FFmpeg 8.0.1: "Error submitting packet to decoder: Invalid data found").
        # Uses persistent thread-safe PAM (lossless RGBA) cache in scratch/cache/webp_png_cache:
        if "%04d" in png and png.lower().endswith(".webp"):
            _src_dir = os.path.dirname(test).replace("\\", "/")
            _needs_full_seq = bool(
                is_loop
                or (_pb_act and (_action_playback.is_three_phase(_pb_act) or _action_playback.is_reverse_action(_aid, _pb_cfg)))
                or (meta.get("has_rot") and _pb_bounded)
            )
            if _needs_full_seq:
                _f_min_need, _f_max_need = 0, 999999
            else:
                _seg_dur_w = max(0.05, min(canvas_duration, float(meta["te"])) - float(meta["ts"]))
                _n_fr_need = int(math.ceil(_seg_dur_w * fps)) + 4
                _f_min_need = max(0, int(start))
                _f_max_need = int(start) + _n_fr_need

            _dst_dir, _n_conv = _ensure_cached_webp_seq_png(
                _src_dir, _f_min_need, _f_max_need, _webp_cache_root
            )
            _webp_frames_total += _n_conv
            png = f"{_dst_dir}/%04d.png"
            test = f"{_dst_dir}/{start:04d}.png"
            meta["test_path"] = test
        elif png.lower().endswith(".webp"):
            png = ensure_ffmpeg_safe_sprite_path(png, start, proj_root)
            test = png.replace("%04d", f"{start:04d}") if "%04d" in png else png
            meta["test_path"] = test

        # --- Frame-exakte Wiedergabe: 3-Phasen (intro/loop/outro), Reverse-Alias & has_rot-Loops via Remap-Sequenz ---
        if "%04d" in png and preview_png and not meta["is_static_single"] and _pb_act and _action_playback.is_reverse_action(_aid, _pb_cfg):
            _rev_c = _action_playback.apply_playback_bounds(_list_seq_frames(png), _pb_act)
            if _rev_c:
                _pbk = L.get("playback") or {}
                _off = int(_pbk.get("offset", max(0, _orig_start - 1)))
                _rev_f = _action_playback.resolve_reverse_frames(_rev_c, _off, 1, hold_last=True)
                if _rev_f:
                    start = _rev_f[0]
                    meta["test_path"] = png.replace("%04d", f"{start:04d}")
        if "%04d" in png and not preview_png and not meta["is_static_single"] and _pb_act:
            _remap = None
            _ts_l = float(meta["ts"])
            _n_need = int(math.ceil((min(canvas_duration, meta["te"]) - _ts_l + 2.0 / fps) * fps)) + 1
            if _action_playback.is_three_phase(_pb_act):
                _pbk = L.get("playback") or {}
                _off = int(_pbk.get("offset", max(0, _orig_start - 1)))
                _hs = bool(_pbk.get("has_outro", L.get("is_action_end", True)))
                _n_tot = max(1, int(round((float(L.get("t_end", meta["te"])) - _ts_l) * fps)))
                _fr = _action_playback.resolve_phase_frames(_pb_act, _off, _n_tot, _hs)
                _remap = _fr[:_n_need]
                _tag = f"3phase off={_off} outro={_hs} n={_n_tot}"
            elif _action_playback.is_reverse_action(_aid, _pb_cfg):
                _c = _action_playback.apply_playback_bounds(_list_seq_frames(png), _pb_act)
                if _c:
                    _pbk = L.get("playback") or {}
                    _off = int(_pbk.get("offset", max(0, _orig_start - 1)))
                    _hold = bool(_pb_act.get("hold_last", True))
                    _remap = _action_playback.resolve_reverse_frames(_c, _off, _n_need, hold_last=_hold)
                    _tag = f"reverse src={_pb_act.get('source_action', _aid)} off={_off}"
            elif is_loop and meta.get("has_rot") and _pb_bounded:
                _c = _action_playback.apply_playback_bounds(_list_seq_frames(png), _pb_act)
                if len(_c) > 1:
                    _i0 = (start - _c[0]) + int(meta.get("loop_offset", 0) or 0)
                    _remap = [_c[(_i0 + k) % len(_c)] for k in range(_n_need)]
                    _tag = f"rot-loop len={len(_c)}"
            if _remap and png.lower().endswith(".webp"):
                # Nie rohe WebPs verlinken: FFmpeg-sichere PNG-Sequenz ist Voraussetzung.
                print(f"   [WARN] Remap uebersprungen (kein FFmpeg-sicheres PNG): {png}", flush=True)
                _remap = None
            if _remap:
                while len(_remap) < _n_need:
                    _remap.append(_remap[-1])
                _safe = re.sub(r"[^A-Za-z0-9_]", "_", str(L.get("name", "x")))
                png = _build_remap_seq(png, _remap, os.path.join(_webp_tmp_obj.name, f"remap_{len(valid_layers):03d}_{_safe}"))
                print(f"   [PHASE] {L.get('name', '?')}: {_tag} frames[:12]={_remap[:12]}", flush=True)
                start = 1
                is_loop = False
                meta["use_ram_loop"] = False
                meta["use_ram_loop_dyn"] = False
                meta["loop_offset"] = 0
                meta["loop_len"] = None
                meta["test_path"] = png.replace("%04d", "0001")

        # --- Echter Layer Input (Single-Decode: Schatten zweigt via split=2 ab!) ---
        L["input_idx"] = _append_layer_input_args(
            args, png, start, fps, canvas_duration, preview_png, is_loop, meta,
            input_cache=input_cache,
        )

        kind_str = meta["kind"]
        entity_id_str = str(L.get("entity_id", "")).strip().lower()
        layer_name_str = str(L.get("name", "")).strip().lower()
        is_ball_prop = (kind_str == "prop_bg") or ("ball" in entity_id_str) or ("ball" in layer_name_str)
        pos_anim = meta["pos"]
        has_ground_y = bool(pos_anim and isinstance(pos_anim, list) and len(pos_anim) > 0 and "ground_y" in pos_anim[0])
        needs_shadow = any(k in kind_str for k in ("player", "shooter", "goalkeeper", "gk")) or (is_ball_prop and has_ground_y)
        L["needs_shadow"] = needs_shadow
        L.pop("shadow_input_idx", None)

        valid_layers.append((L, meta))

    if culled_layers > 0:
        print(f"[Compositor] Frustum-Culling: {culled_layers} Off-Screen-Layer uebersprungen.", flush=True)

    # Layer bauen (Schatten des Balls strikt im Pre-Player-Layer vor allen Spieler-Overlays!)
    deferred_ball_shadows = []
    layer_overlays = []
    for i, (L, meta) in enumerate(valid_layers):
        idx = L["input_idx"]
        needs_shadow = bool(L.get("needs_shadow", False))

        placement = meta["placement"]
        scale_y_mul = meta["scale_y_mul"]
        kind = meta["kind"]
        ts = meta["ts"]
        te = meta["te"]
        anim_cfg = meta["anim_cfg"]
        pos = meta["pos"]
        final_scale_expr = meta["final_scale_expr"]
        is_dynamic_scale = meta["is_dynamic_scale"]
        use_ram_loop = meta["use_ram_loop"]
        use_ram_loop_dyn = bool(meta.get("use_ram_loop_dyn", False))
        is_static_single = meta["is_static_single"]

        if pos and L.get("entity_id") in ["home_intro_0", "home_player_0"]:
            print(f"[TRACE] FFmpeg Layer '{L['name']}' initial: x={pos[0]['x']}, y={pos[0]['y']}")

        src_label = f"S{i}"
        layer_label = f"L{i}"
        setpts_expr = f"PTS-STARTPTS+{ts}/TB"
        te_trim = round(max(ts + (2.0 / fps), min(canvas_duration, te) + (2.0 / fps)), 4)

        # Zielgroesse berechnen (Fullscreen ignoriert scale_expr)
        skip_fullscreen_scale = False
        fs_crop_box: Optional[Tuple[int, int, int, int]] = None
        if kind == "fullscreen":
            scale_w = str(w)
            scale_h = str(h)
            try:
                with Image.open(meta["test_path"]) as fs_im:
                    if fs_im.size == (int(w), int(h)):
                        skip_fullscreen_scale = True
            except Exception:
                pass
            if skip_fullscreen_scale and is_static_single and not L.get("flip_x"):
                fs_crop_box = _get_static_fullscreen_alpha_crop(meta["test_path"], w, h)
        else:
            base_w = placement.get("width")
            base_h = placement.get("height")
            if base_w is not None:
                scale_w = f"({base_w})*({final_scale_expr})"
                if base_h is not None:
                    scale_h = f"({base_h})*({final_scale_expr})*({scale_y_mul})"
                else:
                    scale_h = f"((ih/iw)*({base_w}))*({final_scale_expr})*({scale_y_mul})"
            else:
                scale_w = f"iw*({final_scale_expr})"
                scale_h = f"ih*({final_scale_expr})*({scale_y_mul})"

        scale_w_safe = safe_expr(scale_w)
        scale_h_safe = safe_expr(scale_h)
        flip_part = ",hflip" if L.get("flip_x") else ""

        # Native yuva420p pipeline: WebP sprites decode natively to yuva420p, eliminating
        # expensive yuva420p -> rgba -> yuva420p conversions on every frame.
        # Only use rgba if a custom RGB colorchannelmixer/alpha adjustment is requested on the sprite.
        ccm_sprite = placement.get("colorchannelmixer")
        alpha_val_sprite = float(placement.get("alpha", placement.get("opacity", 1.0)))
        fade_in_sec = float(placement.get("fade_in_sec", 0.0) or 0.0)
        fade_out_sec = float(placement.get("fade_out_sec", 0.0) or 0.0)
        orig_layer_te = float(L.get("t_end", te))
        fade_filters: List[str] = []
        if fade_in_sec > 0.005:
            fade_filters.append(f"fade=t=in:st={ts:.4f}:d={fade_in_sec:.4f}:alpha=1")
        if fade_out_sec > 0.005:
            fo_st = max(ts, orig_layer_te - fade_out_sec)
            fade_filters.append(f"fade=t=out:st={fo_st:.4f}:d={fade_out_sec:.4f}:alpha=1")
        fade_part = ("," + ",".join(fade_filters)) if fade_filters else ""

        sprite_needs_rgba = bool(ccm_sprite) or (alpha_val_sprite < 1.0)
        sprite_pix_fmt = "rgba" if sprite_needs_rgba else "yuva420p"

        echo_stages = [(0.0, 1.0)] # (t_offset, alpha)
        need_split_after_scale = (len(echo_stages) > 1) or (needs_shadow and not meta["has_rot"])
        scaled_out = f"[{layer_label}]" if need_split_after_scale else f"[{layer_label}_s0]"

        _layer_loop_offset = int(meta.get("loop_offset", 0) or 0)
        _trim_off = f"trim=start_frame={_layer_loop_offset},setpts=PTS-STARTPTS," if _layer_loop_offset > 0 else ""
        _ll = meta.get("loop_len")
        _pre_trim = f"trim=end_frame={int(_ll)},setpts=PTS-STARTPTS," if _ll else ""
        _loop_size = max(128, int(_ll or 0))
        _loop_size_dyn = max(128, int(_ll or 0))
        if use_ram_loop:
            sc_part = "" if skip_fullscreen_scale else f"scale=w={scale_w_safe}:h={scale_h_safe}:flags=fast_bilinear,"
            flip_clean = "hflip," if L.get("flip_x") else ""
            fg.append(
                f"[{idx}:v]{sc_part}{flip_clean}format={sprite_pix_fmt},"
                f"{_pre_trim}loop=loop=-1:size={_loop_size}:start=0,{_trim_off}setpts=N/({fps}*TB)+{ts}/TB,trim=end={te_trim}{fade_part}"
                f"{scaled_out}"
            )
        elif use_ram_loop_dyn:
            # Decode loop cycle ONCE into RAM, then apply dynamic depth scaling per frame
            fg.append(
                f"[{idx}:v]{_pre_trim}loop=loop=-1:size={_loop_size_dyn}:start=0,{_trim_off}setpts=N/({fps}*TB)+{ts}/TB,trim=end={te_trim},"
                f"scale=w={scale_w_safe}:h={scale_h_safe}:eval=frame:flags=bilinear{flip_part},format={sprite_pix_fmt}{fade_part}"
                f"{scaled_out}"
            )
        elif is_static_single:
            if skip_fullscreen_scale:
                crop_part = (
                    f",crop=w={fs_crop_box[2]}:h={fs_crop_box[3]}:x={fs_crop_box[0]}:y={fs_crop_box[1]}"
                    if fs_crop_box else ""
                )
                fg.append(
                    f"[{idx}:v]setpts=PTS-STARTPTS{crop_part}{flip_part},format={sprite_pix_fmt}{fade_part}{scaled_out}"
                )
            else:
                fg.append(
                    f"[{idx}:v]setpts=PTS-STARTPTS,"
                    f"scale=w={scale_w_safe}:h={scale_h_safe}:flags=fast_bilinear{flip_part},format={sprite_pix_fmt}{fade_part}"
                    f"{scaled_out}"
                )
        else:
            scale_eval_opts = ":eval=frame:flags=bilinear" if is_dynamic_scale else ":flags=fast_bilinear"
            if meta["has_rot"]:
                rot_expr_deg = piecewise(anim_cfg["rot"], "r", "t")
                rot_safe = safe_expr(f"({rot_expr_deg})*PI/180")
                if needs_shadow:
                    fg.append(
                        f"[{idx}:v]{_trim_off}setpts={setpts_expr},"
                        f"scale=w={scale_w_safe}:h={scale_h_safe}{scale_eval_opts}{flip_part},format={sprite_pix_fmt}{fade_part},"
                        f"split=2[{src_label}_rot_in][{layer_label}_sh_src]"
                    )
                    fg.append(
                        f"[{src_label}_rot_in]rotate={rot_safe}:ow=iw:oh=ih:c=black@0,format={sprite_pix_fmt}{scaled_out}"
                    )
                else:
                    fg.append(f"[{idx}:v]{_trim_off}setpts={setpts_expr},rotate={rot_safe}:ow=iw:oh=ih:c=black@0[{src_label}]")
                    fg.append(
                        f"[{src_label}]scale=w={scale_w_safe}:h={scale_h_safe}{scale_eval_opts}{flip_part},format={sprite_pix_fmt}{fade_part}{scaled_out}"
                    )
            else:
                if skip_fullscreen_scale:
                    fg.append(
                        f"[{idx}:v]{_trim_off}setpts={setpts_expr}{flip_part},format={sprite_pix_fmt}{fade_part}{scaled_out}"
                    )
                else:
                    fg.append(
                        f"[{idx}:v]{_trim_off}setpts={setpts_expr},"
                        f"scale=w={scale_w_safe}:h={scale_h_safe}{scale_eval_opts}{flip_part},format={sprite_pix_fmt}{fade_part}"
                        f"{scaled_out}"
                    )

        if need_split_after_scale:
            split_targets = [f"[{layer_label}_s{e}]" for e in range(len(echo_stages))]
            if needs_shadow:
                split_targets.append(f"[{layer_label}_sh_src]")
            fg.append(f"[{layer_label}]split={len(split_targets)}{''.join(split_targets)}")

        for e, (t_offset, alpha) in enumerate(echo_stages):
            time_var = f"(t{t_offset})" if t_offset != 0.0 else "t"

            if pos:
                x_world_expr = piecewise(pos, "x", time_var)
                y_world_expr = piecewise(pos, "y", time_var)
            else:
                x_world_expr = "0"
                y_world_expr = "0"

            # Anker
            if placement.get("anchor") == "center":
                ax_expr = "(w/2)"
                ay_expr = "(h/2)"
            elif kind == "prop_bg":
                ax_expr = "(w/2)"
                ay_expr = "(h/2)"
            elif kind == "fullscreen":
                ax_expr = "0"
                ay_expr = "0"
            else:
                ax_expr = f"({anchor_x})*({final_scale_expr})"
                ay_expr = f"({anchor_y})*({final_scale_expr})"

            if kind == "fullscreen":
                x_expr = str(fs_crop_box[0]) if fs_crop_box else "0"
                y_expr = str(fs_crop_box[1]) if fs_crop_box else "0"
            else:
                x_expr = f"({x_world_expr})-({ax_expr})"
                y_expr = f"({y_world_expr})-({ay_expr})"

            # Bounce
            bounce_cfg = anim_cfg.get("bounce")
            if bounce_cfg:
                amp = float(bounce_cfg.get("amplitude", 0.0))
                freq = float(bounce_cfg.get("freq_hz", 1.0))
                decay = float(bounce_cfg.get("decay", 1.0))
                if amp > 0:
                    t_local = f"({time_var}-{ts})"
                    bounce_expr = f"abs(sin(PI*{freq}*{t_local}))*{amp}*exp(-{decay}*{t_local})"
                    y_expr = f"({y_expr})-({bounce_expr})*({final_scale_expr})"

            # Wobble (z.B. fuer kontinuierlich wehende Crowd-Flags)
            wobble_cfg = anim_cfg.get("wobble")
            if wobble_cfg:
                w_amp = float(wobble_cfg.get("amplitude", 0.0))
                w_freq = float(wobble_cfg.get("freq_hz", 1.0))
                w_off = float(wobble_cfg.get("offset", 0.0))
                if w_amp > 0:
                    wobble_expr = f"sin({time_var}*{w_freq}+{w_off})*{w_amp}"
                    y_expr = f"({y_expr})+({wobble_expr})*({final_scale_expr})"

            enable_expr = f"between({time_var},{ts},{te})"

            stream_to_overlay = f"[{layer_label}_s{e}]"
            ccm = placement.get("colorchannelmixer")
            alpha_val = float(placement.get("alpha", placement.get("opacity", 1.0)))
            if ccm:
                fg.append(f"{stream_to_overlay}colorchannelmixer={ccm},format=yuva420p[{layer_label}_a{e}]")
                stream_to_overlay = f"[{layer_label}_a{e}]"
            elif alpha_val < 1.0 or alpha < 1.0:
                eff_a = min(alpha_val, alpha)
                fg.append(f"{stream_to_overlay}colorchannelmixer=aa={eff_a},format=yuva420p[{layer_label}_a{e}]")
                stream_to_overlay = f"[{layer_label}_a{e}]"

            x_safe = safe_expr(x_expr)
            y_safe = safe_expr(y_expr)
            enable_safe = safe_expr(enable_expr)

            # --- PLAYER SHADOW (SINGLE-DECODE split=2 -> POST-SCALE SQUASH -> COLORCHANNELMIXER) ---
            if needs_shadow:
                shadow_label = f"SH_{i}_{e}"

                is_ball_prop = (kind == "prop_bg") or ("ball" in str(L.get("entity_id", "")).lower())
                fallback_squash = 0.38 if is_ball_prop else default_shadow_squash
                fallback_y_off = 0.0 if is_ball_prop else default_shadow_y_offset
                shadow_squash = float(placement.get("shadow_squash", fallback_squash))
                shadow_y_offset = float(placement.get("shadow_y_offset", fallback_y_off))

                sh_h_safe = safe_expr(f"max(2,round(ih*({shadow_squash})))")
                sh_eval = ":eval=frame" if is_dynamic_scale else ""
                sh_ccm = "colorchannelmixer=rr=0:rg=0:rb=0:ra=0:gr=0:gg=0:gb=0:ga=0:br=0:bg=0:bb=0:ba=0:ar=0:ag=0:ab=0:aa=0.45"
                sh_stream = f"[{shadow_label}_out]"

                fg.append(
                    f"[{layer_label}_sh_src]scale=w=iw:h={sh_h_safe}{sh_eval}:flags=fast_bilinear,"
                    f"{sh_ccm},format=yuva420p{sh_stream}"
                )

                if is_ball_prop and pos and "ground_y" in pos[0]:
                    # Ball-Schatten: exakt am projizierten Bodenkontaktpunkt (x_world, ground_y)
                    # Da der Ball zentriert gezeichnet wird, liegt der Schatten mittig bei
                    # x = x_world - w/2 und y = ground_y - h/2.
                    sh_ground_y_expr = piecewise(pos, "ground_y", time_var)
                    sh_x = safe_expr(f"({x_world_expr})-(w/2)")
                    sh_y = safe_expr(f"({sh_ground_y_expr})-(h/2)+({shadow_y_offset})*({final_scale_expr})")
                else:
                    # Schattenposition: exakt am sole_center Bodenkontaktpunkt (ground_y / anchor_y)
                    sh_foot_x = f"({x_safe}) + ({anchor_x})*({final_scale_expr})"
                    if pos and "ground_y" in pos[0]:
                        sh_ground_y_expr = piecewise(pos, "ground_y", time_var)
                        sh_foot_y = f"({sh_ground_y_expr})"
                    else:
                        sh_foot_y = f"({y_safe}) + ({anchor_y})*({final_scale_expr})*{scale_y_mul}"

                    # Der Schatten-Layer ist vertikal um shadow_squash gestaucht.
                    # Der sole_center Punkt liegt im gestauchten Bild bei (anchor_x, anchor_y * shadow_squash).
                    sh_x = safe_expr(f"({sh_foot_x}) - ({anchor_x})*({final_scale_expr})")
                    sh_y = safe_expr(f"({sh_foot_y}) - ({anchor_y})*({final_scale_expr})*({shadow_squash}) + ({shadow_y_offset})*({final_scale_expr})")

                sh_ov_eval = ":eval=init" if (not is_dynamic_scale and not _has_time_var(sh_x) and not _has_time_var(sh_y)) else ""
                sh_spec = (sh_stream, sh_x, sh_y, sh_ov_eval, enable_safe, i, e)
                if is_ball_prop:
                    deferred_ball_shadows.append(sh_spec)
                    sh_spec_inline = None
                else:
                    sh_spec_inline = sh_spec
            else:
                sh_spec_inline = None

            # Jeder Layer wird auf den [main] Stream gelegt und das Ergebnis in [tmpX] gespeichert.
            ov_eval = ":eval=init" if (not is_dynamic_scale and not _has_time_var(x_safe) and not _has_time_var(y_safe)) else ""
            layer_overlays.append((sh_spec_inline, (stream_to_overlay, x_safe, y_safe, ov_eval, enable_safe, i, e)))

    for sh_stream, sh_x, sh_y, sh_ov_eval, enable_safe, li, le in deferred_ball_shadows:
        fg.append(
            f"{current}{sh_stream}overlay="
            f"x={sh_x}:"
            f"y={sh_y}:"
            f"format=yuv420:"
            f"eof_action=repeat{sh_ov_eval}:"
            f"enable={enable_safe}"
            f"[tmp_bsh_{li}_{le}]"
        )
        current = f"[tmp_bsh_{li}_{le}]"

    for sh_spec_inline, (stream_to_overlay, x_safe, y_safe, ov_eval, enable_safe, li, le) in layer_overlays:
        if sh_spec_inline is not None:
            sh_stream, sh_x, sh_y, sh_ov_eval, sh_enable_safe, si, se = sh_spec_inline
            fg.append(
                f"{current}{sh_stream}overlay="
                f"x={sh_x}:"
                f"y={sh_y}:"
                f"format=yuv420:"
                f"eof_action=repeat{sh_ov_eval}:"
                f"enable={sh_enable_safe}"
                f"[tmp_sh_{si}_{se}]"
            )
            current = f"[tmp_sh_{si}_{se}]"
        fg.append(
            f"{current}{stream_to_overlay}overlay="
            f"x={x_safe}:"
            f"y={y_safe}:"
            f"format=yuv420:"
            f"eof_action=repeat{ov_eval}:"
            f"enable={enable_safe}"
            f"[tmp_{li}_{le}]"
        )
        current = f"[tmp_{li}_{le}]"


    # ==========================================
    # NEU: DIE REGISSEUR-KAMERA (PAN & ZOOM)
    # ==========================================
    if "camera" in job:
        current = _build_camera_filter_node(
            fg, current, job["camera"], w, h,
            fps=fps, duration=duration, preview_png=preview_png,
        )

    # ==========================================
    # NEU: DUMME UI-ELEMENTS
    # ==========================================
    if "ui_elements" in job:
        print(f"[Regisseur] Wende {len(job['ui_elements'])} generische UI-Elemente an...", flush=True)
        for idx, ui in enumerate(job["ui_elements"]):
            kind = ui["type"]
            if kind == "drawbox":
                enable_str = f":enable={safe_expr(ui['enable'])}" if "enable" in ui else ""
                fg.append(
                    f"{current}drawbox=x={safe_expr(ui['x'])}:y={safe_expr(ui['y'])}:w={safe_expr(ui['w'])}:h={safe_expr(ui['h'])}:"
                    f"color={escape_ffmpeg_text(ui['color'])}:t={ui['t']}{enable_str}[with_ui_{idx}]"
                )
                current = f"[with_ui_{idx}]"
            elif kind == "overlay":
                src_path = norm_path(ui["src"])
                is_seq = "%" in os.path.basename(src_path)
                exists = False
                start_num = int(ui.get("start_number", 1))
                ui_fps = int(ui.get("framerate", 30))
                if is_seq:
                    test_file = src_path.replace("%04d", f"{start_num:04d}").replace("%d", str(start_num))
                    if not os.path.exists(test_file) and os.path.exists(test_file + ".png"):
                        src_path += ".png"
                        test_file += ".png"
                    exists = os.path.exists(test_file)
                else:
                    if not os.path.exists(src_path) and os.path.exists(src_path + ".png"):
                        src_path += ".png"
                    exists = os.path.exists(src_path)

                if exists:
                    idx_ui = args.count("-i")
                    ui_sw = str(ui.get("scale_w", "iw"))
                    ui_sh = str(ui.get("scale_h", "ih"))
                    is_loop = bool(ui.get("loop", False) or ui.get("is_loop", False))
                    t_start = float(ui.get("t_start", 0.0) or ui.get("itsoffset", 0.0))

                    ui_fade_in = float(ui.get("fade_in_sec", 0.0) or 0.0)
                    ui_fade_out = float(ui.get("fade_out_sec", 0.0) or 0.0)
                    needs_ui_fade = (ui_fade_in > 0.005) or (ui_fade_out > 0.005)
                    if is_seq:
                        seq_args = []
                        if is_loop:
                            seq_args += ["-stream_loop", "-1"]
                        elif t_start > 0:
                            seq_args += ["-itsoffset", str(t_start)]
                        seq_args += ["-framerate", str(ui_fps), "-start_number", str(start_num), "-i", src_path]
                        args += seq_args
                    else:
                        if _has_time_var(ui_sw) or _has_time_var(ui_sh) or is_loop or needs_ui_fade:
                            args += ["-loop", "1", "-framerate", str(ui_fps), "-i", src_path]
                        else:
                            args += ["-i", src_path]

                    enable_str = f":enable={safe_expr(ui['enable'])}" if "enable" in ui else ""
                    eof_action = ui.get("eof_action", "pass" if (is_seq and not is_loop) else "repeat")
                    ui_fade_parts: List[str] = []
                    if ui_fade_in > 0.005:
                        ui_fade_parts.append(f"fade=t=in:st={t_start:.3f}:d={ui_fade_in:.3f}:alpha=1")
                    if ui_fade_out > 0.005:
                        ui_t_end = float(ui.get("t_end", duration) or duration)
                        fo_st = max(0.0, ui_t_end - ui_fade_out)
                        ui_fade_parts.append(f"fade=t=out:st={fo_st:.3f}:d={ui_fade_out:.3f}:alpha=1")
                    ui_fade_str = ("," + ",".join(ui_fade_parts)) if ui_fade_parts else ""
                    fg.append(f"[{idx_ui}:v]format=rgba,scale={safe_expr(ui_sw)}:{safe_expr(ui_sh)}{ui_fade_str}[ui_src_{idx}]")
                    fg.append(f"{current}[ui_src_{idx}]overlay=x={safe_expr(ui['x'])}:y={safe_expr(ui['y'])}:eof_action={eof_action}{enable_str}[with_ui_{idx}]")
                    current = f"[with_ui_{idx}]"
                else:
                    print(f"   [WARN] Overlay-Asset FEHLT: {src_path}", flush=True)
            elif kind == "drawtext":
                # CRITICAL: Absolute font paths with drive letters (e.g., "C:/...") cause
                # infinite loops in FFmpeg's drawtext filter parser on Windows.
                # SOLUTION: We copy the font to the output directory and use a relative filename.
                fontfile_raw = str(ui['fontfile'])
                fontfile = os.path.basename(fontfile_raw)
                if os.path.exists(fontfile_raw):
                    import shutil
                    font_dest = os.path.join(os.path.dirname(os.path.abspath(out_mp4)), fontfile)
                    if not os.path.exists(font_dest):
                        shutil.copy2(fontfile_raw, font_dest)

                enable_str = f":enable={safe_expr(ui['enable'])}" if "enable" in ui else ""
                alpha_str = f":alpha={safe_expr(ui['alpha'])}" if "alpha" in ui else ""
                
                opt_params = ""
                if "box" in ui: opt_params += f":box={ui['box']}:boxcolor={escape_ffmpeg_text(ui['boxcolor'])}:boxborderw={ui['boxborderw']}"
                if "shadowx" in ui: opt_params += f":shadowx={ui['shadowx']}:shadowy={ui['shadowy']}:shadowcolor={escape_ffmpeg_text(ui['shadowcolor'])}"
                
                # Text can be static (text='...') or a dynamic timecode
                if "timecode" in ui:
                    # Use the high-performance timecode option for game clocks
                    safe_tc = escape_ffmpeg_text(ui['timecode']).replace(":", "\\:")
                    text_param = f"timecode={safe_tc}:rate={ui.get('rate', 30)}"
                else:
                    # Fallback to standard static text
                    raw_text = ui.get('text', '')
                    if raw_text.startswith("%{"):
                        safe_text = f"'{raw_text}'"
                    else:
                        safe_text = escape_ffmpeg_text(raw_text).replace(":", "\\:")
                    text_param = f"text={safe_text}"

                safe_fontfile = escape_ffmpeg_text(fontfile)
                fg.append(
                    f"{current}drawtext=fontfile={safe_fontfile}:{text_param}:"
                    f"fontcolor={escape_ffmpeg_text(ui['fontcolor'])}:fontsize={ui['fontsize']}:"
                    f"x={safe_expr(ui['x'])}:y={safe_expr(ui['y'])}{opt_params}{enable_str}{alpha_str}[with_ui_{idx}]"
                )
                current = f"[with_ui_{idx}]"
            elif kind == "subtitles":
                content = ui.get("content")
                if content:
                    ass_path = out_mp4 + ".ass"
                    # utf-8-sig fuegt eine BOM hinzu, was von vielen Programmen erwartet wird
                    with open(ass_path, "w", encoding="utf-8-sig") as f:
                        f.write(content)
                    
                    # Relative path to avoid C\:/ infinite loop bug in FFmpeg subtitles filter
                    ass_filename = os.path.basename(ass_path)
                    safe_ass_filename = escape_ffmpeg_text(ass_filename)
                    
                    fg.append(
                        f"{current}subtitles=filename={safe_ass_filename}[with_ui_{idx}]"
                    )
                    current = f"[with_ui_{idx}]"

    # Bei Preview-PNG: Scale als letzten Filter-Node in den Graphen integrieren.
    # -vf kann nicht zusammen mit -filter_complex genutzt werden.
    if preview_png:
        fg.append(f"{current}scale=iw/2:ih/2[preview_out]")
        current = "[preview_out]"

    # Filtergraph als String zusammensetzen
    filter_complex_cmd = ";".join(fg)

    # CRITICAL FIX für Windows: [WinError 206] Dateiname zu lang → Datei nutzen
    fc_script_path = out_file + ".filter_script.txt"

    with open(fc_script_path, "w", encoding="utf-8") as f:
        f.write(filter_complex_cmd)

    fc_args = ["-/filter_complex", fc_script_path]

    if preview_png:
        print(f"[Preview] Extrahiere Frame (t={preview_sec:.2f}s) -> Auflosung: {w//2}x{h//2} (0.5x Res)", flush=True)
        ss_args = ["-ss", str(preview_sec)] if preview_sec > 0.0 else []
        args += fc_args + [
            "-map", current,
        ] + ss_args + [
            "-frames:v", "1",
            "-update", "1",
            out_file
        ]
    else:
        enc_name, enc_args = get_optimal_encoder_args(ffmpeg, job, paths)
        args += fc_args + [
            "-map", current,
            "-t", str(duration),
            "-r", str(fps),
        ] + enc_args + [
            out_file
        ]

    return args, filter_complex_cmd, out_file


def _probe_video_duration_sec(video_path: str, ffmpeg_cmd: str = "") -> Optional[float]:
    """Quickly reads the exact video duration via ffprobe (for clean ambient loop & fade-out)."""
    import shutil
    ffprobe = None
    if ffmpeg_cmd:
        ff_p = Path(ffmpeg_cmd)
        for cand_name in ("ffprobe.exe", "ffprobe"):
            cand = ff_p.with_name(cand_name)
            if cand.is_file():
                ffprobe = str(cand)
                break
    if not ffprobe:
        ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        for cand in (Path("C:/tools/ffmpeg/bin/ffprobe.exe"), Path("C:/ffmpeg/bin/ffprobe.exe")):
            if cand.is_file():
                ffprobe = str(cand)
                break
    if not ffprobe or not os.path.isfile(video_path):
        return None
    try:
        out = subprocess.check_output(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            text=True,
            timeout=5.0,
        ).strip()
        val = float(out)
        return val if val > 0.0 else None
    except Exception:
        return None


def mix_audio_into_video(
    ffmpeg_cmd: str,
    video_path: str,
    audio_entries: list,
    out_path: str,
    fallback_duration_sec: Optional[float] = None,
) -> None:
    """
    Zweistufiger Audio-Mix: Video bleibt unverändert (c:v copy), nur Audio wird gemischt.
    Normalisiert alle Inputs (.wav/.mp3) auf 44.1 kHz Stereo (fltp), loopt Ambient-Spuren
    nahtlos über die gesamte Videolänge inkl. sanftem Fade-In/Out und schützt via Peak-Limiter.
    audio_entries: [{"src": ..., "t_start": ..., "volume": ..., "cue_id"?: ..., "loop"?: ...}, ...]
    out_path: Endpfad (kann gleich wie video_path sein → überschreiben via temp)
    """
    if not audio_entries:
        return

    valid = []
    for e in audio_entries:
        src = norm_path(e.get("src", ""))
        if src and os.path.exists(src):
            cue_id = str(e.get("cue_id", "")).lower()
            is_loop = bool(e.get("loop", cue_id in ("crowd_base", "crowd_ambient")))
            is_ambient = is_loop or ("ambient" in cue_id) or cue_id in ("crowd_base", "crowd_goal_roar", "crowd_sigh")
            valid.append({
                "src": src,
                "t_start": float(e.get("t_start", 0.0)),
                "volume": float(e.get("volume", 1.0)),
                "cue_id": cue_id,
                "loop": is_loop,
                "is_ambient": is_ambient,
            })
        else:
            print(f"[AudioMix] WARN: Datei nicht gefunden: {src}", flush=True)

    if not valid:
        return

    vid_dur = _probe_video_duration_sec(video_path, ffmpeg_cmd=ffmpeg_cmd)
    if vid_dur is None and fallback_duration_sec is not None and float(fallback_duration_sec) > 0.0:
        vid_dur = float(fallback_duration_sec)

    # Temp-Pfad für den Misch-Output
    tmp_path = out_path + ".audio_tmp.mp4"

    cmd = [ffmpeg_cmd, "-nostdin", "-y"]
    cmd += ["-i", video_path]  # Input 0: Video (ohne Audio)

    # Audio-Inputs (Ambient-Loops nahtlos wiederholen, falls kürzer als Video)
    for av in valid:
        if av["loop"] and vid_dur is not None:
            cmd += ["-stream_loop", "-1", "-i", av["src"]]
        else:
            cmd += ["-i", av["src"]]

    # Filter: 44.1kHz Stereo-Normalisierung, adelay, volume, Ambient-Fade, amix + alimiter
    filter_parts = []
    labels = []
    for i, av in enumerate(valid):
        label = f"[_ta{i}]"
        delay_ms = int(round(av["t_start"] * 1000))
        vol = float(av.get("volume", 1.0))
        f_chain = [
            "aresample=44100",
            "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo",
        ]
        if av["loop"] and vid_dur is not None:
            f_chain.append(f"atrim=0:{vid_dur + 0.10:.3f}")
            f_chain.append("asetpts=PTS-STARTPTS")
        if delay_ms > 0:
            f_chain.append(f"adelay={delay_ms}|{delay_ms}")
        if abs(vol - 1.0) > 0.01:
            f_chain.append(f"volume={vol:.3f}")
        if av["is_ambient"]:
            f_chain.append("afade=t=in:st=0:d=0.25")
            if vid_dur is not None and vid_dur > 0.8:
                fade_out_d = min(0.65, vid_dur * 0.25)
                fade_out_st = max(0.0, vid_dur - fade_out_d)
                f_chain.append(f"afade=t=out:st={fade_out_st:.3f}:d={fade_out_d:.3f}")
        filter_parts.append(f"[{i+1}:a]{','.join(f_chain)}{label}")
        labels.append(label)

    if len(labels) == 1:
        filter_parts[-1] = filter_parts[-1].replace(labels[0], ",alimiter=limit=0.92:level=false[_aout]")
    else:
        filter_parts.append("".join(labels) + f"amix=inputs={len(labels)}:duration=longest:normalize=0,alimiter=limit=0.92:level=false[_aout]")

    fc_str = ";".join(filter_parts)

    cmd += [
        "-filter_complex", fc_str,
        "-map", "0:v",
        "-map", "[_aout]",
        "-c:v", "copy",       # kein Re-Encode!
        "-c:a", "aac",
        "-ar", "44100",
        "-ac", "2",
        "-b:a", "128k",
        "-shortest",
        tmp_path
    ]

    print(f"[AudioMix] Mische {len(valid)} Audio-Clip(s) in Video...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(f"[AudioMix] WARN: FFmpeg Audio-Mix fehlgeschlagen:\n{r.stderr[-1000:]}", flush=True)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return

    # Temp-Datei → Ziel-Datei
    if os.path.exists(out_path):
        os.remove(out_path)
    os.rename(tmp_path, out_path)
    print(f"[AudioMix] OK -> {out_path}", flush=True)


def main() -> None:
    _configure_stdio_for_encoding()
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--paths", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--preview_png", action="store_true", help="Rendert nur ein einziges PNG-Vorschaubild statt eines MP4-Videos")
    ap.add_argument("--preview_sec", type=float, default=0.0, help="Zeitstempel in Sekunden fuer das Vorschau-PNG (z.B. 2.5)")
    ap.add_argument("--face-mode", choices=["photo", "stylized"], default=None, help="Dual-Cache Modus fuer Action-Sprites ('photo' oder 'stylized')")
    a = ap.parse_args()

    job = load_json(a.job)
    # SSOT: resolve slim config
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config.path_resolver import load_paths_config, normalize_face_mode
    from engine.pipeline.core.stage_timer import StageTimer

    timer = StageTimer()
    eff_face_mode = normalize_face_mode(a.face_mode if a.face_mode is not None else job.get("face_mode"))
    job["face_mode"] = eff_face_mode
    paths = load_paths_config(a.paths, face_mode=eff_face_mode)

    import shutil
    ffmpeg_raw = paths.get("ffmpeg", "ffmpeg")
    
    # Pruefen, ob FFmpeg als absoluter Pfad existiert oder im globalen System-PATH liegt
    if not os.path.exists(ffmpeg_raw) and not shutil.which(ffmpeg_raw):
        raise FileNotFoundError(f"FFmpeg executable wurde weder unter '{ffmpeg_raw}' noch im System-PATH gefunden!")
        
    ffmpeg = shutil.which(ffmpeg_raw) if not os.path.exists(ffmpeg_raw) else norm_path(ffmpeg_raw)

    # Opt-in In-Process OpenCV+NumPy Compositor (Default bleibt unveraendert FFmpeg!)
    if os.environ.get("OVERTURBO_COMPOSITOR", "ffmpeg").strip().lower() == "cv2":
        from engine.pipeline.compositor_cv2 import (
            build_render_asset_summary,
            can_render_with_cv2,
            render_job_cv2,
        )
        _cv2_ok, _cv2_reason = can_render_with_cv2(job, preview_png=bool(a.preview_png))
        if _cv2_ok:
            print("[Compositor-CV2] Aktiv via OVERTURBO_COMPOSITOR=cv2", flush=True)
            cv2_metrics = render_job_cv2(job, ffmpeg, paths, sys.modules[__name__]) or {}
            for _sk, _sv in (cv2_metrics.get("stage_timings") or {}).items():
                timer.add(str(_sk), float(_sv))
            _cv2_enc = str(cv2_metrics.get("encoder_used") or "h264_qsv")
            _missing_assets = list(job.get("_render_missing_assets") or [])
            _summary = build_render_asset_summary(_missing_assets)
            _emit_composite_summary(_summary["status"], _summary["missing_assets"])
            if _missing_assets:
                print(f"COMPOSITE DEGRADED (missing_assets={len(_missing_assets)})", flush=True)
            else:
                print("COMPOSITE OK", flush=True)
            timer.finish()
            timer.emit_json(mode="cv2", enc=_cv2_enc)
            if os.environ.get("OVERTURBO_TIMING_PARENT") != "1":
                timer.emit_summary(mode="cv2", enc=_cv2_enc, spec="none")
            return
        print(f"[Compositor-CV2] Fallback auf FFmpeg: {_cv2_reason}", flush=True)

    with timer.stage("build"):
        args, fc, out_file = build(job, ffmpeg, paths, a.preview_png, a.preview_sec)

    enc_name = _DETECTED_ENCODER_CONFIG[0] if _DETECTED_ENCODER_CONFIG else "unknown"
    if enc_name == "unknown":
        for _i, _tok in enumerate(args):
            if str(_tok) == "-c:v" and _i + 1 < len(args):
                enc_name = str(args[_i + 1])
                break

    if a.debug:
        print("FILTERGRAPH")
        print(fc)
        print()

    print(f"[FFmpeg] Starte Rendering ({'Vorschau-PNG' if a.preview_png else 'MP4 Video'}), bitte warten...", flush=True)
    out_dir_cwd = os.path.dirname(os.path.abspath(out_file))
    os.makedirs(out_dir_cwd, exist_ok=True)

    with timer.stage("encode"):
        if a.preview_png:
            import time
            print("\n--- FFMPEG PREVIEW COMMAND ---", flush=True)
            print(" ".join(str(a) for a in args), flush=True)
            print("------------------------------\n", flush=True)
            t_start = time.time()
            print("[FFmpeg] Rendere 1 Frame Vorschau (1280x720)...", flush=True)
            result = subprocess.run(args, stdout=None, stderr=None, cwd=out_dir_cwd)
            t_elapsed = time.time() - t_start
            print(f"[FFmpeg] Vorschau-PNG in {t_elapsed:.2f}s fertig gerendert!", flush=True)
            p_returncode = result.returncode
        else:
            # MP4-Modus: Progress-Balken via -progress pipe:1
            p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', cwd=out_dir_cwd)
            fps_val = float(job.get("fps", 30))
            duration_val = float(job.get("duration_sec", 1.0))
            total_frames = int(fps_val * duration_val)

            progress_dict = {}
            last_printed_frame = -1
            for line in p.stdout:
                val = line.strip()
                if val:
                    if "=" in val and len(val.split("=", 1)) == 2:
                        k, v = val.split("=", 1)
                        progress_dict[k] = v.strip()
                        if k == "progress" and v in ["continue", "end"]:
                            try:
                                f_val = int(progress_dict.get("frame", 0))
                                if f_val - last_printed_frame >= 5 or v == "end":
                                    last_printed_frame = f_val
                                    speed = progress_dict.get("speed", "N/A")
                                    pct = min(100, int((f_val / total_frames) * 100)) if total_frames > 0 else 0
                                    bar_len = 20
                                    filled = int(bar_len * pct / 100)
                                    bar = "\u2588" * filled + "-" * (bar_len - filled)
                                    print(f"\U0001f3a5 Render-Fortschritt: [{bar}] {pct}% | Frame: {f_val}/{total_frames} | Speed: {speed}", flush=True)
                            except Exception:
                                pass
                    elif "deprecated pixel format" not in val.lower():
                        print(f"   > {val}", flush=True)
            p.wait()
            p_returncode = p.returncode

    if p_returncode != 0:
        raise RuntimeError(f"FFmpeg failed with exit code {p_returncode}")

    # Temporaere Filter-Datei nach erfolgreichem Render aufraeumen
    fc_script_path = out_file + ".filter_script.txt"
    if os.path.exists(fc_script_path):
        try:
            os.remove(fc_script_path)
        except OSError:
            pass

    # ── Paket E1: Broadcast-Wipe & Frontal-Close-Up (VOR dem Audio-Mix!) ──
    if job.get("celebration_closeup", {}).get("enabled") and not a.preview_png:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from pipeline.core.celebration_closeup import apply_celebration_closeup_postpass
        with timer.stage("postpass"):
            apply_celebration_closeup_postpass(
                ffmpeg_cmd=ffmpeg,
                part1_mp4_path=out_file,
                job=job,
                paths=paths,
            )

    # ── Audio-Mix (Post-Render, separater FFmpeg-Aufruf über das gesamte Video) ──
    audio_entries = job.get("audio", [])
    if audio_entries and not a.preview_png:
        with timer.stage("audio"):
            mix_audio_into_video(
                ffmpeg_cmd=ffmpeg,
                video_path=out_file,
                audio_entries=audio_entries,
                out_path=out_file,
                fallback_duration_sec=float(job.get("duration_sec") or 0.0) or None,
            )

    _missing_assets = list(job.get("_render_missing_assets") or [])
    _comp_status = "DEGRADED" if _missing_assets else "OK"
    print(
        f"[COMPOSITE_SUMMARY] {json.dumps({'status': _comp_status, 'missing_assets': _missing_assets}, ensure_ascii=False)}",
        flush=True,
    )
    if _missing_assets:
        print(f"COMPOSITE DEGRADED (missing_assets={len(_missing_assets)})", flush=True)
    else:
        print("COMPOSITE OK", flush=True)
    timer.finish()
    timer.emit_json(mode="ffmpeg", enc=enc_name)
    if os.environ.get("OVERTURBO_TIMING_PARENT") != "1":
        timer.emit_summary(mode="ffmpeg", enc=enc_name, spec="none")


if __name__ == "__main__":
    main()
