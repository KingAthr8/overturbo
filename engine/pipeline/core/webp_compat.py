"""
Kompatibilitäts-Helper für Stylized-WebP-Sprites mit FFmpeg (`libavcodec/webp`).

Ursache von FFmpeg `Invalid data found when processing input` / Exit-Code 69:
`libavcodec/webp.c` (`webp (native)`) hat bei manchen mit `libwebp` (`method >= 1`)
erzeugten `VP8X + ALPH` (Compression `0x01` = VP8L-Lossless-Alpha) WebPs einen Decoder-Bug,
während Pillow (`libwebp`) diese Dateien zu 100 % verlustfrei und fehlerfrei decodiert.

Dieses Modul erkennt betroffene `VP8X + ALPH(VP8L)`-Dateien anhand des RIFF-Headers
und materialisiert einmalig einen verlustfreien PNG-Cache unter
`cache/webp_ffmpeg_safe/<relativer Pfad>/`, sodass FFmpeg keine fehlerhaften
WebP-Packets mehr decodieren muss (0 % Qualitätsverlust, 0 s Blender).
"""

from __future__ import annotations

import hashlib
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

from PIL import Image


def webp_has_vp8l_alpha(path: Path) -> bool:
    """
    Prüft anhand der RIFF-Chunks, ob eine WebP-Datei einen VP8L-komprimierten
    `ALPH`-Chunk (Header-Byte `flags & 0x03 == 1`) enthält.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(128)
        if len(head) < 20 or head[:4] != b"RIFF" or head[8:12] != b"WEBP":
            return False
        pos = 12
        while pos + 9 <= len(head):
            fourcc = head[pos : pos + 4]
            sz = struct.unpack("<I", head[pos + 4 : pos + 8])[0]
            if fourcc == b"ALPH":
                alph_flags = head[pos + 8]
                return (alph_flags & 0x03) == 1
            pos += 8 + sz + (sz % 2)
            # Falls VP8X/ICCP vor ALPH liegen und über 128 Bytes hinausgehen
            if pos + 9 > len(head) and pos < 65536:
                with open(path, "rb") as f2:
                    head = f2.read(min(pos + 64, 65536))
    except OSError:
        return False
    return False


def _cache_dir_for_source(src_dir: Path, project_root: Path) -> Path:
    cache_root = project_root / "cache" / "webp_ffmpeg_safe"
    try:
        rel = src_dir.resolve().relative_to(project_root.resolve())
        return cache_root / rel
    except ValueError:
        h = hashlib.sha1(str(src_dir.resolve()).encode("utf-8")).hexdigest()[:12]
        return cache_root / f"_ext_{src_dir.name}_{h}"


def _convert_single_webp_to_png(args: Tuple[Path, Path]) -> None:
    src_p, dst_p = args
    try:
        if dst_p.is_file() and dst_p.stat().st_mtime >= src_p.stat().st_mtime and dst_p.stat().st_size > 0:
            return
    except OSError:
        pass
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.with_name(f".{dst_p.name}.{os.getpid()}.tmp")
    with Image.open(src_p) as im:
        im.convert("RGBA").save(tmp_p, format="PNG", compress_level=1)
    os.replace(tmp_p, dst_p)


def ensure_ffmpeg_safe_sprite_path(
    png_or_pattern: str,
    start_number: int,
    project_root: Path,
    max_workers: int = 8,
) -> str:
    """
    Wandelt WebP-Sprites mit `ALPH(0x01)` (VP8L-Alpha) einmalig in verlustfreie PNGs
    unter `cache/webp_ffmpeg_safe/...` um und gibt den PNG-Pfad bzw. das PNG-Pattern zurück.
    Andere Pfade bleiben unverändert.
    """
    raw = str(png_or_pattern or "")
    if not raw.lower().endswith(".webp"):
        return png_or_pattern

    is_seq = "%04d" in raw
    probe_str = raw.replace("%04d", f"{int(start_number):04d}") if is_seq else raw
    probe_path = Path(probe_str)
    if not probe_path.is_file():
        return png_or_pattern

    # Prüfe neben start_number auch eine mittlere Datei in der Sequenz, falls Frame 1 zufällig ohne Alpha ist
    needs_safe = webp_has_vp8l_alpha(probe_path)
    src_dir = probe_path.parent
    if not needs_safe and is_seq:
        for extra in sorted(src_dir.glob("*.webp"))[:3]:
            if webp_has_vp8l_alpha(extra):
                needs_safe = True
                break

    if not needs_safe:
        return png_or_pattern

    cache_dir = _cache_dir_for_source(src_dir, Path(project_root))
    if is_seq:
        webp_files = sorted(src_dir.glob("*.webp"))
        tasks = [(wf, cache_dir / f"{wf.stem}.png") for wf in webp_files]
        pending = []
        for src_p, dst_p in tasks:
            try:
                if dst_p.is_file() and dst_p.stat().st_mtime >= src_p.stat().st_mtime and dst_p.stat().st_size > 0:
                    continue
            except OSError:
                pass
            pending.append((src_p, dst_p))
        if pending:
            cache_dir.mkdir(parents=True, exist_ok=True)
            workers = max(1, min(int(max_workers), len(pending)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_convert_single_webp_to_png, pending))
        return (cache_dir / "%04d.png").as_posix()

    dst_single = cache_dir / f"{probe_path.stem}.png"
    _convert_single_webp_to_png((probe_path, dst_single))
    return dst_single.as_posix()
