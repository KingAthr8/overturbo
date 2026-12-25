"""
Paket E1: Broadcast-Wipe & Frontal-Close-Up nach dem Tor (inkl. CAM_closeup-Slot).

- Auto-Erkennung für zukünftige 9. Blender-Kamera `CAM_closeup` mit scharfem `CAM_front`-Fallback
  (dynamische Alpha-Bounding-Box, moderates Hüft-/Oberschenkel-aufwärts-Framing).
- Auto-Erkennung für `assets/backgrounds/closeup/` mit automatischem Pillow-Stadion-Bokeh-Fallback
  auf Augenhöhe (`front_view`-Tribüne + Teleobjektiv-Blur + Vignette + Vereinsfarben-Lichtschein).
- 11-Frame (0.367s @ 30fps) diagonaler TV-Broadcast-Wipe in Vereinsfarben + Wappen (gecacht)
  oder harter TV-Schnitt (`hard_cut`).
- Schneller FFmpeg-Postpass (Teil 1 bis t_cut + 2.2s Frontal-Close-Up mit 1.00x->1.06x Push-In
  und Broadcast-Torschützen-Karte in der 9:16 Safe-Zone), bevor der durchgehende Audio-Mix greift.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .action_library import get_front_cam_celebrations
from pipeline.core.common import resolve_club_logo_path
from pipeline.resolvers.ui_resolver import (
    calculate_goal_distance_and_finish_label,
    resolve_player_full_name,
)

WIPE_NUM_FRAMES = 11
WIPE_PEAK_FRAME_IDX = 5  # 0-based index 5 = frame 0006 (exact 100% opaque coverage)
WIPE_HALF_SEC = WIPE_PEAK_FRAME_IDX / 30.0  # ~0.167s before cut
CLOSEUP_DURATION_SEC = 2.20
DEADBALL_CLOSEUP_DURATION_SEC = 3.50
DEFAULT_STANDARD_CELEBRATION = "raise_arms"
MIN_ANIMATED_CLOSEUP_FRAMES = 10

EXCLUDED_CLOSEUP_POOL_ACTIONS: Tuple[str, ...] = ("celebrate_sweet",)

NEW_CELEBRATION_ACTIONS: Tuple[str, ...] = tuple(
    act for act in get_front_cam_celebrations()
    if act not in EXCLUDED_CLOSEUP_POOL_ACTIONS
)

CELEBRATION_CLOSEUP_POOL: Tuple[str, ...] = (
    *NEW_CELEBRATION_ACTIONS,
    DEFAULT_STANDARD_CELEBRATION,
)

CELEBRATION_STYLE_MAP: Dict[str, str] = {
    "salute": "celebrate_salute",
    "celebrate_salute": "celebrate_salute",
    "sweet": "celebrate_sweet",
    "celebrate_sweet": "celebrate_sweet",
    "muskle": "celebrate_muskle",
    "celebrate_muskle": "celebrate_muskle",
    "breakdance": "celebrate_breakdance",
    "celebrate_breakdance": "celebrate_breakdance",
    "boxing": "celebrate_boxing",
    "celebrate_boxing": "celebrate_boxing",
    "bow": "celebrate_bow",
    "celebrate_bow": "celebrate_bow",
    "raise_arms": "raise_arms",
    "silly_jump_celebrate": "silly_jump_celebrate",
    "siuu": "celebrate_signature_siuu",
    "sii": "celebrate_signature_siuu",
    "celebrate_sii": "celebrate_signature_siuu",
    "celebrate_signature_siuu": "celebrate_signature_siuu",
}

# Per-Action Framing-Offsets & Dauer/Loop-Konfiguration für Act 2 (9:16 Close-Up)
CLOSEUP_ACTION_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "celebrate_bow": {
        "y_offset_px": 0,
        "closeup_duration_sec": 2.15,
        "skip_sec": 0.90,
        "is_jump": True,
        "bottom_frac": 0.88,
        "max_width_frac": 0.92,
        "min_head_y_frac": 0.165,
    },
    "celebrate_boxing": {
        "y_offset_px": 0,
        "closeup_duration_sec": 3.40,
        "skip_sec": 0.0,
    },
    "celebrate_salute": {
        "y_offset_px": 0,
        "closeup_duration_sec": 3.10,
        "skip_sec": 0.0,
    },
    "celebrate_muskle": {
        "y_offset_px": 280,
        "closeup_duration_sec": 2.60,
        "skip_sec": 0.0,
        "bottom_frac": 0.88,
        "max_width_frac": 0.92,
        "min_head_y_frac": 0.165,
    },
    "silly_jump_celebrate": {
        "y_offset_px": 0,
        "is_jump": True,
        "bottom_frac": 0.88,
        "max_width_frac": 0.92,
        "min_head_y_frac": 0.165,
    },
    "celebrate_breakdance": {
        "y_offset_px": -250,
        "bottom_frac": 1.0,
        "max_height_frac": 0.54,
        "max_width_frac": 0.92,
        "min_head_y_frac": 0.145,
        "closeup_duration_sec": 3.00,
        "loop_mode": "loop",
        "skip_sec": 0.0,
    },
    "celebrate_sweet": {
        "y_offset_px": 0,
        "closeup_duration_sec": 3.00,
        "loop_mode": "loop",
        "skip_sec": 0.0,
    },
    "celebrate_signature_siuu": {
        "y_offset_px": 0,
        "closeup_duration_sec": 2.50,
        "skip_sec": 0.0,
        "is_jump": True,
        "bottom_frac": 0.90,
        "max_width_frac": 0.92,
        "min_head_y_frac": 0.165,
    },
}


def _hex_to_rgb(hex_str: str, default: Tuple[int, int, int] = (227, 6, 19)) -> Tuple[int, int, int]:
    s = str(hex_str or "").strip()
    if s.startswith("#") and len(s) == 7:
        try:
            return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
        except ValueError:
            pass
    return default


def resolve_club_palette(club_id: str, project_root: Path) -> Dict[str, Any]:
    """Reads club primary/secondary colors, display name, and short code from config/clubs/."""
    clean = str(club_id or "vfb_stuttgart").strip().lower()
    primary_hex = "#E30613" if "stuttgart" in clean else ("#1B7F49" if "werder" in clean or "bremen" in clean else "#0EA5E9")
    secondary_hex = "#FFFFFF"
    display_name = clean.replace("_", " ").upper()

    cfile: Optional[Path] = None
    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        ssot_matches = sorted(leagues_dir.glob(f"*/{clean}/configs/club.json"))
        if ssot_matches:
            cfile = ssot_matches[0]
    if cfile is None:
        cfile = project_root / "config" / "clubs" / f"{clean}.json"
    if cfile.is_file():
        try:
            data = json.loads(cfile.read_text(encoding="utf-8-sig"))
            display_name = str(data.get("display_name") or display_name)
            st_cols = data.get("stadium_colors") or {}
            home_kit = (data.get("kits") or {}).get("home") or {}
            cand_prim = st_cols.get("primary") or home_kit.get("shirt") or primary_hex
            r, g, b = _hex_to_rgb(cand_prim, _hex_to_rgb(primary_hex))
            # Avoid pure white primary for broadcast accent contrast
            if (0.299 * r + 0.587 * g + 0.114 * b) > 210.0:
                cand_prim = home_kit.get("shirt_secondary") or st_cols.get("secondary") or primary_hex
            primary_hex = cand_prim
            secondary_hex = st_cols.get("secondary") or home_kit.get("trim_color") or "#FFFFFF"
        except Exception:
            pass

    if "stuttgart" in clean:
        short_code = "VFB"
    elif "bremen" in clean or "werder" in clean:
        short_code = "SVW"
    elif "bayern" in clean:
        short_code = "FCB"
    elif "dortmund" in clean:
        short_code = "BVB"
    elif "leverkusen" in clean:
        short_code = "B04"
    else:
        short_code = "".join(c for c in clean.upper() if c.isalnum())[:3] or "CLB"

    prim_rgb = _hex_to_rgb(primary_hex)
    sec_rgb = _hex_to_rgb(secondary_hex, (255, 255, 255))
    if sum(abs(a - b) for a, b in zip(prim_rgb, sec_rgb)) < 90:
        secondary_hex = "#FFFFFF"
        sec_rgb = (255, 255, 255)

    return {
        "club_id": clean,
        "display_name": display_name,
        "short_code": short_code,
        "primary_hex": primary_hex,
        "secondary_hex": secondary_hex,
        "primary_rgb": prim_rgb,
        "secondary_rgb": sec_rgb,
    }


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    from config.path_resolver import load_ui_font

    return load_ui_font(size)


def _detect_sequence_info(cam_dir: Path) -> Optional[Dict[str, Any]]:
    """Inspects a camera sprite folder and returns sequence pattern, ext, start_number, frame_count."""
    if not cam_dir.is_dir():
        return None
    frames = sorted(
        [p for p in cam_dir.iterdir() if p.is_file() and p.suffix.lower() in (".webp", ".png")],
        key=lambda p: p.name,
    )
    if not frames:
        return None
    ext = frames[0].suffix.lower()
    m = re.search(r"(\d+)$", frames[0].stem)
    start_num = int(m.group(1)) if m else 1
    digits = len(m.group(1)) if m else 4
    prefix = frames[0].stem[: -digits] if m else ""
    pattern = (cam_dir / f"{prefix}%0{digits}d{ext}").as_posix()
    return {
        "dir": cam_dir,
        "pattern": pattern,
        "ext": ext,
        "start_number": start_num,
        "frame_count": len(frames),
        "sample_files": frames,
    }


def load_player_celebration_prefs(
    club_id: str,
    player_id: str,
    project_root: Optional[Path] = None,
) -> Dict[str, Optional[str]]:
    """
    Liest optionale Jubel-Einstellungen (`signature_celebration`, `celebration_fallback`)
    abwärtskompatibel aus der SSOT `player.json` (`leagues/**/configs/players/` -> `config/players/`).
    Fehlende Keys oder Dateien liefern sicher `{"signature_celebration": None, "celebration_fallback": "random"}`.
    """
    cid = str(club_id or "").strip().lower()
    pid = str(player_id or "").strip().lower()
    out: Dict[str, Optional[str]] = {
        "signature_celebration": None,
        "celebration_fallback": "random",
    }
    if not pid:
        return out

    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[3]
    cand_paths: List[Path] = []
    leagues_dir = root / "leagues"
    if leagues_dir.is_dir() and cid:
        cand_paths.extend(sorted(leagues_dir.glob(f"*/{cid}/configs/players/{pid}.json")))
    if cid:
        cand_paths.append(root / "config" / "players" / cid / f"{pid}.json")
    cand_paths.append(root / "config" / "players" / f"{pid}.json")

    for p in cand_paths:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                continue
            sig = data.get("signature_celebration")
            if isinstance(sig, str) and sig.strip():
                out["signature_celebration"] = sig.strip()
            fb = data.get("celebration_fallback")
            if isinstance(fb, str) and fb.strip().lower() in ("standard", "random"):
                out["celebration_fallback"] = fb.strip().lower()
            break
        except Exception:
            continue
    return out


def resolve_scorer_closeup_sprite(
    assets_root: Path,
    club_id: str,
    kit_id: str,
    player_id: str,
    preferred_actions: Tuple[str, ...] = CELEBRATION_CLOSEUP_POOL,
    actions_root: Optional[Path] = None,
    celebration_style: Optional[str] = None,
    seed: Optional[str] = None,
    project_root: Optional[Path] = None,
    face_mode: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    3-Stufen-Priorität für Act-2-Jubel-Sprites (immer mit lokalem Cache-Check `CAM_closeup` -> `CAM_front`):
      1. Regiepult-Override (`celebration_style != "auto"`), falls lokal gecacht.
      2. `signature_celebration` aus `player.json`, falls lokal gecacht.
      3. Fallback anhand `celebration_fallback` aus `player.json`:
         - `"standard"`: `DEFAULT_STANDARD_CELEBRATION` (`"raise_arms"`) mit sicherem Cache-Fallback.
         - `"random"` (Default bei `null`): deterministische Auswahl aus allen für diesen Spieler
           lokal gecachten `CAM_front`-Actions des Pools (`celebrate_*` + `raise_arms`).
    """
    import hashlib
    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir

    eff_root = Path(project_root) if project_root is not None else Path(assets_root).parent
    if actions_root is not None:
        eff_actions_root = Path(actions_root)
    else:
        eff_actions_root = resolve_actions_output_dir(eff_root, face_mode=normalize_face_mode(face_mode))
    club_dir = eff_actions_root / str(club_id)

    kits_to_try: List[str] = []
    if kit_id:
        kits_to_try.append(str(kit_id))
    for k_cand in ("away", "home", "third"):
        if k_cand not in kits_to_try:
            kits_to_try.append(k_cand)
    if club_dir.is_dir():
        for sub in sorted(club_dir.iterdir()):
            if sub.is_dir() and not sub.name.startswith("gk") and sub.name != "preview":
                if sub.name not in kits_to_try:
                    kits_to_try.append(sub.name)

    def _find_cached(act_id: str, min_frames: int = 1) -> Optional[Dict[str, Any]]:
        for cam_name in ("CAM_closeup", "CAM_front"):
            for kit in kits_to_try:
                cand_dir = club_dir / kit / str(player_id) / act_id / cam_name
                seq = _detect_sequence_info(cand_dir)
                if seq is not None and int(seq.get("frame_count", 0)) >= min_frames:
                    return {
                        **seq,
                        "camera": cam_name,
                        "is_native_closeup": (cam_name == "CAM_closeup"),
                        "action_id": act_id,
                        "kit_id": kit,
                        "club_id": str(club_id),
                        "player_id": str(player_id),
                    }
        return None

    # Stufe 1: Regiepult-Override (höchste Priorität)
    style_key = str(celebration_style or "auto").strip().lower()
    if style_key and style_key != "auto":
        mapped = CELEBRATION_STYLE_MAP.get(style_key, style_key)
        hit = _find_cached(mapped, min_frames=MIN_ANIMATED_CLOSEUP_FRAMES) or _find_cached(mapped)
        if hit is not None:
            return hit

    # Spieler-SSOT-Präferenzen laden (`signature_celebration`, `celebration_fallback`)
    prefs = load_player_celebration_prefs(club_id, player_id, project_root=eff_root)
    sig_act = prefs.get("signature_celebration")
    fallback_mode = str(prefs.get("celebration_fallback") or "random").strip().lower()

    # Stufe 2: `signature_celebration` aus player.json (nur wenn kein expliziter Override oder Override uncached)
    if sig_act:
        hit = _find_cached(sig_act, min_frames=MIN_ANIMATED_CLOSEUP_FRAMES)
        if hit is not None:
            return hit

    # Stufe 3: Fallback (`standard` vs `random`)
    if fallback_mode == "standard":
        hit_std = _find_cached(DEFAULT_STANDARD_CELEBRATION, min_frames=MIN_ANIMATED_CLOSEUP_FRAMES)
        if hit_std is not None:
            return hit_std
        for act in preferred_actions:
            hit = _find_cached(act, min_frames=MIN_ANIMATED_CLOSEUP_FRAMES)
            if hit is not None:
                return hit
        for act in (DEFAULT_STANDARD_CELEBRATION, *preferred_actions):
            hit = _find_cached(act)
            if hit is not None:
                return hit
        return None

    # `random` (Default): deterministische Auswahl über alle lokal gecachten animierten Pool-Actions
    # (filtert defekte/statische 1-2-Frame-Stubs wie celebrate_sweet heraus, solange echte Animationen existieren)
    random_pool = list(NEW_CELEBRATION_ACTIONS)
    if DEFAULT_STANDARD_CELEBRATION not in random_pool:
        random_pool.append(DEFAULT_STANDARD_CELEBRATION)
    cached_hits: List[Dict[str, Any]] = []
    for act in random_pool:
        hit = _find_cached(act, min_frames=MIN_ANIMATED_CLOSEUP_FRAMES)
        if hit is not None:
            cached_hits.append(hit)
    if not cached_hits:
        for act in random_pool:
            hit = _find_cached(act)
            if hit is not None:
                cached_hits.append(hit)
    if cached_hits:
        eff_seed = str(seed or f"{club_id}:{player_id}")
        h_idx = int(hashlib.sha256(eff_seed.encode("utf-8")).hexdigest()[:8], 16) % len(cached_hits)
        return cached_hits[h_idx]

    # Letzter Fallback: übrige preferred_actions (z. B. silly_jump_celebrate / celebrate / raise_arms)
    for act in preferred_actions:
        hit = _find_cached(act, min_frames=MIN_ANIMATED_CLOSEUP_FRAMES) or _find_cached(act)
        if hit is not None:
            return hit
    return None


def compute_sprite_alpha_bbox(sample_files: List[Path]) -> Tuple[int, int, Tuple[int, int, int, int]]:
    """
    Samples densely across the full sprite sequence (including jump apexes!) to compute
    the union alpha bounding box so jumping celebrations like silly_jump_celebrate
    never clip the player's head or raised arms at the top edge.
    """
    if not sample_files:
        return 1024, 1080, (360, 340, 664, 760)

    n = len(sample_files)
    if n <= 90:
        # Sample every 2nd frame plus first and last -> guarantees catching every jump apex!
        pick_indices = sorted(set(range(0, n, 2)) | {0, n - 1})
    else:
        max_samples = 32
        pick_indices = sorted({int(round(i * (n - 1) / float(max_samples - 1))) for i in range(max_samples)})
    img_w, img_h = 1024, 1080
    min_x, min_y, max_x, max_y = 10**9, 10**9, 0, 0
    found = False

    for idx in pick_indices:
        p = sample_files[max(0, min(n - 1, idx))]
        try:
            with Image.open(p) as im:
                rgba = im.convert("RGBA")
                img_w, img_h = rgba.size
                alpha = rgba.getchannel("A")
                bbox = alpha.getbbox()
                if bbox:
                    found = True
                    min_x = min(min_x, bbox[0])
                    min_y = min(min_y, bbox[1])
                    max_x = max(max_x, bbox[2])
                    max_y = max(max_y, bbox[3])
        except Exception:
            continue

    if not found or max_x <= min_x or max_y <= min_y:
        return img_w, img_h, (int(img_w * 0.3), int(img_h * 0.25), int(img_w * 0.7), int(img_h * 0.75))

    return img_w, img_h, (min_x, min_y, max_x, max_y)


def compute_closeup_crop_and_placement(
    img_w: int,
    img_h: int,
    bbox: Tuple[int, int, int, int],
    out_w: int,
    out_h: int,
    is_native_closeup: bool,
    action_id: Optional[str] = None,
    stand_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, int]:
    """
    Computes dynamic crop, target scale, and overlay (x, y) for the celebrating scorer.
    - CAM_closeup: native bust/upper-body framing (~1:1 resolution, crisp).
    - CAM_front fallback: moderate waist/thigh-up crop (top ~78% of body, or ~86% with
      extra top headroom for jump celebrations like `silly_jump_celebrate`) with capped
      upscale so the ~200-250px face stays sharp and never clips at the jump apex.
    """
    bx0, by0, bx1, by1 = bbox
    bw = max(1, bx1 - bx0)
    bh = max(1, by1 - by0)
    is_portrait = out_h > out_w
    act_ov_all = CLOSEUP_ACTION_OVERRIDES.get(str(action_id or "").strip().lower()) or {}
    is_jump_act = ("jump" in str(action_id or "").lower()) or bool(act_ov_all.get("is_jump", False))

    if is_native_closeup:
        pad_top = 36 if is_jump_act else 24
        crop_x0 = max(0, bx0 - 24)
        crop_y0 = max(0, by0 - pad_top)
        crop_x1 = min(img_w, bx1 + 24)
        crop_y1 = min(img_h, by1 + 12)
        crop_w = max(2, (crop_x1 - crop_x0) & ~1)
        crop_h = max(2, (crop_y1 - crop_y0) & ~1)
        target_h = int(out_h * (0.78 if is_portrait else 0.84))
        scale = min(1.85, target_h / float(crop_h))
    else:
        # TV-Hero-Closeup (9:16): naeher ran (~78-82% Hoehe), Kopf/Augen im oberen Drittel (~32-38%),
        # Unterkante sauber hinter dem Lower-Third, Sprung-Oberkante strikt unterhalb des Scorebugs (>= 14.5%).
        pad_x = max(24, int(bw * (0.10 if is_jump_act else 0.12)))
        if is_portrait:
            pad_top = max(14, int(bh * 0.04))
            act_ov_crop = CLOSEUP_ACTION_OVERRIDES.get(str(action_id or "").strip().lower()) or {}
            bottom_frac = float(act_ov_crop.get("bottom_frac", 0.85))
            if stand_bbox is None and bottom_frac < 0.95:
                # Non-full-body portrait fallback (no stand_bbox): stay cleanly between scorebug (>=19%) and lower third (<=80%)
                desired_h = int(out_h * (0.60 if is_jump_act else 0.58))
            else:
                desired_h = int(out_h * (0.82 if is_jump_act else 0.78))
        else:
            pad_top = max(28, int(bh * 0.09)) if is_jump_act else max(20, int(bh * 0.08))
            bottom_frac = 0.66 if is_jump_act else 0.68
            desired_h = int(out_h * (0.84 if is_jump_act else 0.80))
        crop_x0 = max(0, bx0 - pad_x)
        crop_x1 = min(img_w, bx1 + pad_x)
        crop_y0 = max(0, by0 - pad_top)
        crop_y1 = min(img_h, by0 + int(bh * bottom_frac))
        crop_w = max(2, (crop_x1 - crop_x0) & ~1)
        crop_h = max(2, (crop_y1 - crop_y0) & ~1)
        if is_portrait and stand_bbox is not None:
            stand_h = max(1, int(stand_bbox[3]) - int(stand_bbox[1]))
            # Upper-Third-Sweetspot: Stand-Hoehe ~ 0.87 * out_h (seitlich Luft fuer Arme/Ellbogen)
            scale = min(7.50, (0.87 * float(out_h)) / float(stand_h))
            max_w_frac = act_ov_all.get("max_width_frac")
            if max_w_frac is not None and crop_w * scale > out_w * float(max_w_frac):
                scale = (out_w * float(max_w_frac)) / float(crop_w)
            max_h_frac = act_ov_all.get("max_height_frac")
            if max_h_frac is not None and crop_h * scale > out_h * float(max_h_frac):
                scale = (out_h * float(max_h_frac)) / float(crop_h)
        else:
            max_scale = 5.40 if is_portrait else 3.40
            scale = min(max_scale, desired_h / float(crop_h))
            if crop_w * scale > out_w * 0.935:
                scale = (out_w * 0.935) / float(crop_w)

    scaled_w = max(2, int(round(crop_w * scale)) & ~1)
    scaled_h = max(2, int(round(crop_h * scale)) & ~1)

    overlay_x = int((out_w - scaled_w) / 2)
    if is_portrait:
        if not is_native_closeup and stand_bbox is not None:
            # Stand-Phase: Haarspitze auf 21% Frame-Hoehe (Brust/Wappen komplett ueber Lower-Third < 66%, Fuesse ~1.08*out_h)
            stand_head_in_crop = float(stand_bbox[1]) - float(crop_y0)
            target_overlay_y = int(round(out_h * 0.21 - stand_head_in_crop * scale))
            guard_in_crop = (float(by0) - float(crop_y0)) if is_jump_act else stand_head_in_crop
            min_head_frac = float(act_ov_all.get("min_head_y_frac", 0.13))
            min_overlay_y = int(round(out_h * min_head_frac - guard_in_crop * scale))
            overlay_y = max(min_overlay_y, target_overlay_y)
        else:
            anchor_bottom_y = int(out_h * 0.80)
            overlay_y = max(int(out_h * 0.145), anchor_bottom_y - scaled_h)
    else:
        anchor_bottom_y = int(out_h * 0.94)
        overlay_y = max(int(out_h * 0.06), anchor_bottom_y - scaled_h)

    # Per-Action Framing-Offset (Referenz 2560px Hoehe -> aufloesungsunabhaengig auf out_h skalieren)
    act_ov = CLOSEUP_ACTION_OVERRIDES.get(str(action_id or "").strip().lower()) or {}
    raw_y_off_px = int(act_ov.get("y_offset_px", 0) or 0)
    if raw_y_off_px != 0:
        y_off_px = int(round(raw_y_off_px * (float(out_h) / 2560.0)))
        min_ov_after = int(out_h * 0.04)
        if is_portrait and act_ov.get("min_head_y_frac") is not None:
            head_in_crop = float(by0) - float(crop_y0)
            min_ov_after = max(
                min_ov_after,
                int(round(out_h * float(act_ov["min_head_y_frac"]) - head_in_crop * scale)),
            )
        overlay_y = max(min_ov_after, overlay_y + y_off_px)

    return {
        "crop_x": crop_x0,
        "crop_y": crop_y0,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "scaled_w": scaled_w,
        "scaled_h": scaled_h,
        "overlay_x": overlay_x,
        "overlay_y": overlay_y,
    }


def resolve_or_generate_closeup_bg(
    assets_root: Path,
    project_root: Path,
    club_id: str,
    aspect_ratio: str = "9:16",
    cache_dir: Optional[Path] = None,
    out_w: Optional[int] = None,
    out_h: Optional[int] = None,
) -> Tuple[Path, bool]:
    """
    Resolves a custom closeup background from `assets/backgrounds/closeup/` if present;
    otherwise generates & caches an eye-level stadium bokeh backdrop (1080x1920 or 2560x1440)
    from `assets/backgrounds/front_view/1.png` with tele-lens Gaussian blur, vignette,
    and subtle club-color atmospheric rim lighting.

    Returns (bg_path, used_custom_slot).
    """
    is_portrait = "9:16" in str(aspect_ratio or "9:16")
    eff_w = int(out_w) if out_w else (1080 if is_portrait else 2560)
    eff_h = int(out_h) if out_h else (1920 if is_portrait else 1440)
    out_w, out_h = eff_w, eff_h
    aspect_tag = "916" if is_portrait else "169"
    clean_club = re.sub(r"[^a-z0-9_]", "_", str(club_id or "default").lower().strip())

    # 1. Check dedicated custom closeup background slot FIRST
    closeup_dir = assets_root / "backgrounds" / "closeup"
    if closeup_dir.is_dir():
        stems = [
            f"{clean_club}_{aspect_tag}",
            clean_club,
            f"default_{aspect_tag}",
            "default",
        ]
        for stem in stems:
            for ext in (".png", ".webp", ".jpg", ".jpeg"):
                cand = closeup_dir / f"{stem}{ext}"
                if cand.is_file():
                    try:
                        with Image.open(cand) as im:
                            if im.size == (out_w, out_h):
                                return cand, True
                            # Resize custom backdrop cleanly into cache to guarantee exact target size
                            c_dir = cache_dir or (project_root / "cache" / "closeup_bg")
                            c_dir.mkdir(parents=True, exist_ok=True)
                            fitted = c_dir / f"custom_{stem}_{out_w}x{out_h}.png"
                            if not fitted.is_file() or fitted.stat().st_mtime < cand.stat().st_mtime:
                                im.convert("RGB").resize((out_w, out_h), Image.Resampling.LANCZOS).save(fitted, "PNG")
                            return fitted, True
                    except Exception:
                        pass

    # 2. Instant Fallback: Generate & cache eye-level Stadium Bokeh Backdrop
    c_dir = cache_dir or (project_root / "cache" / "closeup_bg")
    c_dir.mkdir(parents=True, exist_ok=True)
    bg_out = c_dir / f"bokeh_{clean_club}_{out_w}x{out_h}.png"
    try:
        self_mtime = Path(__file__).stat().st_mtime
        if bg_out.is_file() and bg_out.stat().st_mtime >= self_mtime:
            with Image.open(bg_out) as _im:
                if _im.size == (out_w, out_h):
                    return bg_out, False
    except Exception:
        if bg_out.is_file():
            try:
                with Image.open(bg_out) as _im:
                    if _im.size == (out_w, out_h):
                        return bg_out, False
            except Exception:
                pass

    palette = resolve_club_palette(clean_club, project_root)
    pr, pg, pb = palette["primary_rgb"]

    # Source: eye-level tribune/stand from front_view (NOT angled side_view pitch!)
    src_candidates = [
        assets_root / "backgrounds" / "front_view" / "1.png",
        assets_root / "backgrounds" / "front_view" / "stadium_layers" / "tribune_base.png",
    ]
    base_img: Optional[Image.Image] = None
    for sc in src_candidates:
        if sc.is_file():
            try:
                with Image.open(sc) as raw:
                    rgb = raw.convert("RGB")
                    rw, rh = rgb.size
                    # Crop eye-level tribune + thin horizon grass band (top ~56% of front_view)
                    band_h = int(rh * 0.58)
                    if is_portrait:
                        # Wide enough horizontal slice to keep stand texture crisp without extreme stretch
                        crop_w = min(rw, int(band_h * (out_w / float(out_h)) * 1.45))
                        x0 = (rw - crop_w) // 2
                        cropped = rgb.crop((x0, 0, x0 + crop_w, band_h))
                    else:
                        cropped = rgb.crop((0, 0, rw, int(rh * 0.62)))
                    base_img = cropped.resize((out_w, out_h), Image.Resampling.LANCZOS)
                break
            except Exception:
                base_img = None

    if base_img is None:
        base_img = Image.new("RGB", (out_w, out_h), (14, 24, 38))

    # Strong tele-lens Gaussian Bokeh (RGB base so RGBA drawing truly alpha-blends!)
    bokeh = base_img.filter(ImageFilter.GaussianBlur(radius=30 if is_portrait else 26)).convert("RGB")
    od = ImageDraw.Draw(bokeh, "RGBA")

    # Darken slightly for crisp broadcast foreground separation
    od.rectangle([0, 0, out_w, out_h], fill=(8, 12, 22, 95))

    # Club-color radial glow centered behind player torso
    cx = out_w // 2
    cy = int(out_h * (0.46 if is_portrait else 0.48))
    max_r = int(min(out_w, out_h) * 0.58)
    for step in range(8, 0, -1):
        rad = int(max_r * (step / 8.0))
        alpha = int(16 * (1.0 - (step - 1) / 8.0) + 6)
        od.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(pr, pg, pb, alpha))

    # Subtle out-of-focus stadium floodlight bokeh circles near upper edge
    orb_specs = [
        (int(out_w * 0.16), int(out_h * 0.12), int(out_w * 0.11), (255, 250, 235, 34)),
        (int(out_w * 0.84), int(out_h * 0.14), int(out_w * 0.12), (255, 250, 235, 30)),
        (int(out_w * 0.50), int(out_h * 0.08), int(out_w * 0.09), (220, 235, 255, 24)),
        (int(out_w * 0.28), int(out_h * 0.22), int(out_w * 0.07), (pr, pg, pb, 28)),
        (int(out_w * 0.74), int(out_h * 0.24), int(out_w * 0.08), (pr, pg, pb, 24)),
    ]
    for ox, oy, orad, ocol in orb_specs:
        od.ellipse([ox - orad, oy - orad, ox + orad, oy + orad], fill=ocol)

    # Soft bottom darkening gradient so Scorer Card reads effortlessly
    grad_start_y = int(out_h * 0.62)
    band_steps = 24
    step_h = max(1, (out_h - grad_start_y) // band_steps)
    for idx in range(band_steps + 1):
        y_top = grad_start_y + idx * step_h
        y_bot = min(out_h, y_top + step_h)
        alpha = int(175 * (idx / float(band_steps)))
        od.rectangle([0, y_top, out_w, y_bot], fill=(6, 10, 18, alpha))

    # Edge vignette bands (left/right)
    vig_w = int(out_w * 0.16)
    for k in range(10):
        frac = 1.0 - (k / 10.0)
        a = int(16 * frac)
        band = max(1, vig_w // 10)
        od.rectangle([k * band, 0, (k + 1) * band, out_h], fill=(4, 7, 14, a))
        od.rectangle([out_w - (k + 1) * band, 0, out_w - k * band, out_h], fill=(4, 7, 14, a))

    final_bg = bokeh.filter(ImageFilter.GaussianBlur(radius=14))
    final_bg.save(bg_out, "PNG", compress_level=2)
    return bg_out, False


def get_or_create_broadcast_wipe_seq(
    assets_root: Path,
    project_root: Path,
    club_id: str,
    aspect_ratio: str = "9:16",
    badge_mode: str = "stylized",
    cache_dir: Optional[Path] = None,
    out_w: Optional[int] = None,
    out_h: Optional[int] = None,
) -> Path:
    """
    Renders and caches an 11-frame (0.367s @ 30fps) diagonal TV Broadcast Wipe sequence
    in the scoring club's primary & secondary colors + centered club crest.
    Frame 0006 (index 5) is guaranteed 100% opaque full-frame coverage for the invisible cut.
    """
    is_portrait = "9:16" in str(aspect_ratio or "9:16")
    eff_w = int(out_w) if out_w else (1080 if is_portrait else 2560)
    eff_h = int(out_h) if out_h else (1920 if is_portrait else 1440)
    out_w, out_h = eff_w, eff_h
    aspect_tag = "916" if is_portrait else "169"
    clean_club = re.sub(r"[^a-z0-9_]", "_", str(club_id or "default").lower().strip())

    root_cache = cache_dir or (project_root / "cache" / "closeup_wipe")
    seq_dir = root_cache / f"wipe_v2_{clean_club}_{aspect_tag}_{out_w}x{out_h}_{badge_mode}"
    pattern = seq_dir / "%04d.png"
    last_frame = seq_dir / f"{WIPE_NUM_FRAMES:04d}.png"
    try:
        self_mtime = Path(__file__).stat().st_mtime
        if last_frame.is_file() and last_frame.stat().st_mtime >= self_mtime:
            with Image.open(last_frame) as _wf:
                if _wf.size == (out_w, out_h):
                    return pattern
    except Exception:
        if last_frame.is_file():
            try:
                with Image.open(last_frame) as _wf:
                    if _wf.size == (out_w, out_h):
                        return pattern
            except Exception:
                pass

    seq_dir.mkdir(parents=True, exist_ok=True)
    palette = resolve_club_palette(clean_club, project_root)
    pr, pg, pb = palette["primary_rgb"]
    sr, sg, sb = palette["secondary_rgb"]
    short_code = palette["short_code"]

    crest_path = resolve_club_logo_path(assets_root, clean_club, badge_mode=badge_mode)
    crest_size = int(min(out_w, out_h) * 0.24)
    crest_img: Optional[Image.Image] = None
    if crest_path and crest_path.is_file():
        try:
            crest_img = Image.open(crest_path).convert("RGBA").resize((crest_size, crest_size), Image.Resampling.LANCZOS)
        except Exception:
            crest_img = None

    slant = int(out_w * 0.28)
    stripe_w = max(24, int(out_w * 0.045))
    dark_edge_w = max(18, int(out_w * 0.032))

    for i in range(WIPE_NUM_FRAMES):
        frame_num = i + 1
        img = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")

        if i < WIPE_PEAK_FRAME_IDX:
            # Closing phase (frames 1..5): sweep fast from left to full coverage
            p = (i + 1) / float(WIPE_PEAK_FRAME_IDX + 1)
            eased = 1.0 - math.pow(1.0 - p, 2.2)
            lead_x = int(-slant + eased * (out_w + slant * 2.0))
            poly_main = [
                (-slant, 0),
                (lead_x, 0),
                (lead_x - slant, out_h),
                (-slant * 2, out_h),
            ]
            poly_sec = [
                (lead_x - stripe_w, 0),
                (lead_x, 0),
                (lead_x - slant, out_h),
                (lead_x - slant - stripe_w, out_h),
            ]
            poly_dark = [
                (lead_x, 0),
                (lead_x + dark_edge_w, 0),
                (lead_x - slant + dark_edge_w, out_h),
                (lead_x - slant, out_h),
            ]
            draw.polygon(poly_main, fill=(pr, pg, pb, 255))
            draw.polygon(poly_sec, fill=(sr, sg, sb, 255))
            draw.polygon(poly_dark, fill=(10, 15, 26, 245))
            crest_alpha = max(0.0, (p - 0.45) / 0.55)
            crest_scale = 0.72 + 0.28 * crest_alpha
        elif i == WIPE_PEAK_FRAME_IDX:
            # Exact Peak (frame 6): 100% opaque full-frame coverage with crisp diagonal accent & centered crest
            peak_rgb = Image.new("RGB", (out_w, out_h), (pr, pg, pb))
            pdraw = ImageDraw.Draw(peak_rgb, "RGBA")
            # Diagonal secondary highlight ribbon across center (alpha-blended onto opaque RGB base!)
            cx_top = int(out_w * 0.62)
            pdraw.polygon(
                [
                    (cx_top - stripe_w * 2, 0),
                    (cx_top, 0),
                    (cx_top - slant, out_h),
                    (cx_top - slant - stripe_w * 2, out_h),
                ],
                fill=(sr, sg, sb, 75),
            )
            pdraw.polygon(
                [
                    (0, 0),
                    (int(out_w * 0.18), 0),
                    (0, int(out_h * 0.35)),
                ],
                fill=(10, 15, 26, 130),
            )
            pdraw.polygon(
                [
                    (out_w, out_h),
                    (int(out_w * 0.82), out_h),
                    (out_w, int(out_h * 0.65)),
                ],
                fill=(10, 15, 26, 130),
            )
            img = peak_rgb.convert("RGBA")
            crest_alpha = 1.0
            crest_scale = 1.06
        else:
            # Opening phase (frames 7..11): sweep off to the right revealing Part 2
            p = (i - WIPE_PEAK_FRAME_IDX) / float(WIPE_NUM_FRAMES - WIPE_PEAK_FRAME_IDX)
            eased = math.pow(p, 1.35)
            trail_x = int(-slant + eased * (out_w + slant * 2.0))
            poly_main = [
                (trail_x, 0),
                (out_w + slant * 2, 0),
                (out_w + slant, out_h),
                (trail_x - slant, out_h),
            ]
            poly_sec = [
                (trail_x, 0),
                (trail_x + stripe_w, 0),
                (trail_x - slant + stripe_w, out_h),
                (trail_x - slant, out_h),
            ]
            poly_dark = [
                (trail_x - dark_edge_w, 0),
                (trail_x, 0),
                (trail_x - slant, out_h),
                (trail_x - slant - dark_edge_w, out_h),
            ]
            draw.polygon(poly_main, fill=(pr, pg, pb, 255))
            draw.polygon(poly_sec, fill=(sr, sg, sb, 255))
            draw.polygon(poly_dark, fill=(10, 15, 26, 245))
            crest_alpha = max(0.0, 1.0 - p * 1.9)
            crest_scale = 1.06 + 0.14 * p

        # Centered Crest Badge during Peak (alpha-composited so peak alpha stays 255 everywhere!)
        # Paket F1.6: Helle Kontrast-Plakette + feiner Schatten & Doppelring, damit jedes Vereinswappen
        # (z.B. rotes VfB-Wappen auf rotem Wipe) sofort knackscharf hervorsticht.
        if crest_alpha > 0.08:
            crest_layer = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
            cdraw = ImageDraw.Draw(crest_layer)
            plate_r = int((crest_size * 0.74) * crest_scale)
            inner_r = max(12, plate_r - max(10, int(out_w * 0.011)))
            cx, cy = out_w // 2, out_h // 2
            # 1. Soft drop shadow underneath medallion
            sh_r = plate_r + max(8, int(out_w * 0.008))
            sh_off = max(8, int(out_w * 0.009))
            cdraw.ellipse(
                [cx - sh_r, cy - sh_r + sh_off, cx + sh_r, cy + sh_r + sh_off],
                fill=(6, 10, 18, int(115 * crest_alpha)),
            )
            # 2. High-contrast crisp off-white badge medallion with dark broadcast border
            cdraw.ellipse(
                [cx - plate_r, cy - plate_r, cx + plate_r, cy + plate_r],
                fill=(248, 250, 252, int(250 * crest_alpha)),
                outline=(11, 16, 28, int(245 * crest_alpha)),
                width=max(7, int(out_w * 0.008)),
            )
            # 3. Subtle inner club-color accent ring for TV broadcast polish
            cdraw.ellipse(
                [cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
                fill=None,
                outline=(pr, pg, pb, int(165 * crest_alpha)),
                width=max(3, int(out_w * 0.003)),
            )
            if crest_img is not None:
                cw = max(16, int(crest_size * 0.96 * crest_scale))
                c_scaled = crest_img.resize((cw, cw), Image.Resampling.LANCZOS)
                if crest_alpha < 0.99:
                    a_ch = c_scaled.getchannel("A").point(lambda v: int(v * crest_alpha))
                    c_scaled.putalpha(a_ch)
                crest_layer.alpha_composite(c_scaled, (cx - cw // 2, cy - cw // 2))
            else:
                f_init = _load_font(max(36, int(crest_size * 0.42 * crest_scale)))
                cdraw.text((cx, cy), short_code, font=f_init, fill=(11, 16, 28, int(255 * crest_alpha)), anchor="mm")
            img = Image.alpha_composite(img, crest_layer)

        img.save(seq_dir / f"{frame_num:04d}.png", "PNG", compress_level=1)

    return pattern


def resolve_team_display_name(
    club_id: str,
    team_display_overrides: Optional[Dict[str, str]] = None,
    fallback: Optional[str] = None,
) -> Optional[str]:
    """Löst einen optionalen Proxy-Vereinsnamen (`team_display_overrides`) case-insensitiv auf."""
    if not team_display_overrides or not isinstance(team_display_overrides, dict):
        return fallback
    raw_key = str(club_id or "").strip()
    norm_key = re.sub(r"[^a-z0-9]+", "", raw_key.lower())
    for k, v in team_display_overrides.items():
        if not v or not str(v).strip():
            continue
        ks = str(k).strip()
        if ks.lower() == raw_key.lower() or re.sub(r"[^a-z0-9]+", "", ks.lower()) == norm_key:
            return str(v).strip()
    return fallback


def render_closeup_scorer_card(
    assets_root: Path,
    project_root: Path,
    scorer_name: str,
    number: Optional[int],
    club_id: str,
    score_display: str,
    minute_str: str,
    distance_m: float,
    finish_label: str,
    brand_tag: str,
    aspect_ratio: str = "9:16",
    badge_mode: str = "stylized",
    out_path: Optional[Path] = None,
    club_display_name: Optional[str] = None,
    out_w: Optional[int] = None,
    out_h: Optional[int] = None,
) -> Tuple[Path, int, int]:
    """
    Renders a modern dark-glass TV Broadcast Scorer Card PNG positioned cleanly inside
    the 9:16 TikTok/Reels safe-zone (or 16:9 bottom broadcast zone).
    Returns (png_path, overlay_x, overlay_y).
    """
    is_portrait = "9:16" in str(aspect_ratio or "9:16")
    eff_w = int(out_w) if out_w else (1080 if is_portrait else 2560)
    eff_h = int(out_h) if out_h else (1920 if is_portrait else 1440)
    out_w, out_h = eff_w, eff_h
    palette = resolve_club_palette(club_id, project_root)
    pr, pg, pb = palette["primary_rgb"]
    sr, sg, sb = palette["secondary_rgb"]

    if is_portrait:
        base_card_w, base_card_h = 1240, 286
        p_scale = out_w / 1440.0
        card_w = max(2, int(round(base_card_w * p_scale)))
        card_h = max(2, int(round(base_card_h * p_scale)))
        pos_x = (out_w - card_w) // 2
        pos_y = int(round(1810 * (out_h / 2560.0)))  # ~18.1% safe buffer for TikTok/Reels UI!
    else:
        base_card_w, base_card_h = 1220, 220
        l_scale = out_w / 2560.0
        card_w = max(2, int(round(base_card_w * l_scale)))
        card_h = max(2, int(round(base_card_h * l_scale)))
        pos_x = (out_w - card_w) // 2
        pos_y = out_h - card_h - int(round(110 * (out_h / 1440.0)))

    eff_club_display = str(club_display_name or palette["display_name"]).strip()
    if out_path is None:
        cards_dir = project_root / "cache" / "closeup_cards"
        cards_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            f"card_{club_id}_{eff_club_display}_{scorer_name}_{number}_{score_display}_{minute_str}_{int(distance_m*10)}_{aspect_ratio}_{out_w}x{out_h}",
        )
        out_path = cards_dir / f"{slug}.png"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    scale = 2
    sw, sh = base_card_w * scale, base_card_h * scale
    img = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    radius = int(18 * scale)
    accent_w = int(16 * scale)

    # 1. Dark Slate Broadcast Glass Capsule
    draw.rounded_rectangle(
        [0, 0, sw - 1, sh - 1],
        radius=radius,
        fill=(11, 16, 28, 252),
        outline=(255, 255, 255, 75),
        width=int(2 * scale),
    )

    # 2. Left Club-Color Accent Bar + Subtle Top Highlight Strip
    draw.rounded_rectangle(
        [0, 0, accent_w * 2, sh - 1],
        radius=radius,
        fill=(pr, pg, pb, 255),
    )
    draw.rectangle([accent_w, 0, sw - 1, sh - 1], fill=None)
    # Restore inner dark slate cleanly right of accent bar
    draw.rectangle([accent_w, int(2 * scale), sw - int(3 * scale), sh - int(3 * scale)], fill=(11, 16, 28, 252))
    draw.rectangle([accent_w, 0, sw - radius, int(5 * scale)], fill=(pr, pg, pb, 220))

    # Fonts
    f_pill = _load_font(int((26 if is_portrait else 22) * scale))
    f_meta = _load_font(int((24 if is_portrait else 20) * scale))
    f_num = _load_font(int((54 if is_portrait else 44) * scale))
    f_name = _load_font(int((52 if is_portrait else 44) * scale))
    f_score = _load_font(int((54 if is_portrait else 46) * scale))
    f_club = _load_font(int((22 if is_portrait else 18) * scale))

    pad_l = accent_w + int(30 * scale)
    top_y = int(26 * scale)

    # 3. Top Meta Row: Golden TOR! Pill + Minute + Telemetry + Brand Tag
    min_clean = str(minute_str or "45").split(":")[0].strip()
    if not min_clean.endswith("'"):
        min_clean = f"{min_clean}'"

    pill_txt = f"TOR!  •  {min_clean}"
    pb_box = f_pill.getbbox(pill_txt)
    pw = (pb_box[2] - pb_box[0]) + int(32 * scale)
    ph = int(44 * scale)
    draw.rounded_rectangle(
        [pad_l, top_y, pad_l + pw, top_y + ph],
        radius=int(8 * scale),
        fill=(250, 204, 21, 255),
    )
    draw.text((pad_l + pw // 2, top_y + ph // 2), pill_txt, font=f_pill, fill=(11, 16, 28, 255), anchor="mm")

    if distance_m > 0:
        tel_txt = f"{distance_m:.1f}M  •  {finish_label.upper()}" if finish_label else f"{distance_m:.1f} METER"
        draw.text((pad_l + pw + int(22 * scale), top_y + ph // 2), tel_txt, font=f_meta, fill=(56, 189, 248, 255), anchor="lm")

    if brand_tag:
        draw.text((sw - int(32 * scale), top_y + ph // 2), str(brand_tag).strip(), font=f_meta, fill=(160, 174, 192, 230), anchor="rm")

    # 4. Main Row: Club Crest + Large Jersey Number + Scorer Name + Score
    main_cy = int((185 if is_portrait else 142) * scale)
    cursor_x = pad_l

    # Club Crest on left of main row
    crest_sz = int((96 if is_portrait else 78) * scale)
    crest_p = resolve_club_logo_path(assets_root, club_id, badge_mode=badge_mode)
    if crest_p and crest_p.is_file():
        try:
            cr = Image.open(crest_p).convert("RGBA").resize((crest_sz, crest_sz), Image.Resampling.LANCZOS)
            img.paste(cr, (cursor_x, main_cy - crest_sz // 2), cr)
            cursor_x += crest_sz + int(22 * scale)
        except Exception:
            pass

    # Jersey Number Chip
    if number is not None:
        num_str = f"{int(number)}"
        nb = f_num.getbbox(num_str)
        nw = max(int(84 * scale), (nb[2] - nb[0]) + int(34 * scale))
        nh = int((86 if is_portrait else 70) * scale)
        draw.rounded_rectangle(
            [cursor_x, main_cy - nh // 2, cursor_x + nw, main_cy + nh // 2],
            radius=int(12 * scale),
            fill=(pr, pg, pb, 235),
            outline=(sr, sg, sb, 140),
            width=int(2 * scale),
        )
        draw.text((cursor_x + nw // 2, main_cy), num_str, font=f_num, fill=(255, 255, 255, 255), anchor="mm")
        cursor_x += nw + int(24 * scale)

    # Right-side Score Pill
    score_box_w = int((190 if is_portrait else 170) * scale)
    score_box_h = int((86 if is_portrait else 70) * scale)
    score_x1 = sw - int(30 * scale)
    score_x0 = score_x1 - score_box_w
    draw.rounded_rectangle(
        [score_x0, main_cy - score_box_h // 2, score_x1, main_cy + score_box_h // 2],
        radius=int(12 * scale),
        fill=(22, 32, 52, 245),
        outline=(255, 255, 255, 55),
        width=int(2 * scale),
    )
    draw.text(((score_x0 + score_x1) // 2, main_cy), str(score_display), font=f_score, fill=(255, 255, 255, 255), anchor="mm")

    # Scorer Full Name + Club Subtitle (auto-fitted to available width!)
    avail_name_w = max(int(200 * scale), score_x0 - cursor_x - int(26 * scale))
    clean_scorer = str(scorer_name or "TORSCHÜTZE").upper().strip()
    fit_sz = int((52 if is_portrait else 44) * scale)
    while fit_sz > int(26 * scale):
        f_try = _load_font(fit_sz)
        tb = f_try.getbbox(clean_scorer)
        if (tb[2] - tb[0]) <= avail_name_w:
            f_name = f_try
            break
        fit_sz -= int(4 * scale)

    draw.text((cursor_x, main_cy - int(14 * scale)), clean_scorer, font=f_name, fill=(255, 255, 255, 255), anchor="lm")
    draw.text((cursor_x, main_cy + int(34 * scale)), eff_club_display.upper(), font=f_club, fill=(175, 190, 210, 235), anchor="lm")

    final_card = img.resize((card_w, card_h), Image.Resampling.LANCZOS)
    final_card.save(out_path, "PNG", compress_level=2)
    return out_path, pos_x, pos_y


_SHOT_ACTION_PREFIXES = (
    "powershot",
    "finesse",
    "free_kick",
    "header",
    "chip",
    "scissor_kick",
    "volley",
)


def compute_dynamic_celebration_cut(
    timeline: Dict[str, Any],
    t_goal: float,
    explicit_cut_offset: Optional[float] = None,
) -> float:
    """
    Berechnet den Act-1-Cut (`t_cut`) für den Wipe in Act 2 dynamisch anhand des
    tatsächlichen Ausschwing-Endes der Schuss-Action (`t_finish_end`), sodass der
    Schütze sauber ausschwingt, abdreht und sichtbar ~1.0-1.3s jubelnd anläuft:

        t_cut = min(t_goal + 2.85, max(t_goal + 1.65, t_finish_end + 1.35))
    """
    render = timeline.get("render") or {}
    goal_event = render.get("goal_event") or timeline.get("goal_event") or {}
    full_dur = float(timeline.get("duration_sec") or render.get("duration_sec") or 6.0)

    t_finish_end: Optional[float] = None
    raw_tfe = goal_event.get("t_finish_end")
    if raw_tfe is not None:
        try:
            t_finish_end = float(raw_tfe)
        except (TypeError, ValueError):
            t_finish_end = None

    if t_finish_end is None:
        scorer_eid = str(goal_event.get("scorer_id") or "")
        scoring_player = str(goal_event.get("scoring_player") or "")
        best_end: Optional[float] = None
        for ent in timeline.get("entities") or []:
            eid = str(ent.get("entity_id") or "")
            pid = str(ent.get("player_id") or "")
            if scorer_eid and eid != scorer_eid and (not scoring_player or pid != scoring_player):
                continue
            t_acc = 0.0
            for act in ent.get("actions") or []:
                aid = str(act.get("action_id") or "").lower()
                dur = float(act.get("duration_sec", 0.0) or 0.0)
                t_a_start = t_acc
                t_a_end = t_acc + dur
                t_acc = t_a_end
                if any(aid.startswith(p) for p in _SHOT_ACTION_PREFIXES):
                    if t_a_start <= t_goal + 0.25 and t_a_end >= t_goal - 0.50:
                        best_end = t_a_end
        t_finish_end = best_end

    if t_finish_end is not None and t_finish_end >= t_goal - 0.50:
        desired_cut = max(t_goal + 1.65, t_finish_end + 1.35)
        desired_cut = min(desired_cut, t_goal + 2.85)
    else:
        eff_off = float(explicit_cut_offset) if explicit_cut_offset is not None else 1.65
        desired_cut = t_goal + eff_off

    max_safe_cut = max(t_goal + 0.65, full_dur - 0.15)
    return round(min(max_safe_cut, desired_cut), 3)


def compute_effective_closeup_duration(
    requested_dur: float,
    frame_count: int,
    start_number: int = 1,
    fps: int = 30,
    skip_sec: float = 0.55,
    slowmo_factor: float = 0.85,
) -> Tuple[float, float]:
    """
    Begrenzt die Act-2-Closeup-Dauer dynamisch auf die tatsächliche Bewegungsdauer der
    Jubel-Action (ca. 1.80-2.10 s inkl. Wipe), damit am Ende kein 1.5-s-Standbild entsteht.
    Gibt `(effective_closeup_dur, pad_dur)` zurück.
    """
    eff_start_num = compute_closeup_start_frame(
        start_number=int(start_number),
        frame_count=max(1, int(frame_count)),
        fps=int(fps),
        skip_sec=float(skip_sec),
    )
    avail_frames = max(1, int(frame_count) - (eff_start_num - int(start_number)))
    played_dur = (avail_frames / float(max(1, fps))) / max(0.25, float(slowmo_factor))
    req = max(0.4, float(requested_dur))
    if req > played_dur + 0.35:
        eff_dur = round(min(req, max(1.80, min(2.10, played_dur + 0.15))), 3)
    else:
        eff_dur = round(req, 3)
    pad_dur = max(0.0, round(eff_dur - played_dur + 0.10, 3))
    return eff_dur, pad_dur


def build_celebration_closeup_job_config(
    timeline: Dict[str, Any],
    render: Dict[str, Any],
    paths_cfg: Dict[str, Any],
    assets_root: Path,
    out_w: int,
    out_h: int,
) -> Optional[Dict[str, Any]]:
    """
    Constructs the composite job metadata for Paket E1 Broadcast Wipe + Frontal Close-Up.
    Returns None if celebration_closeup is disabled, if this is not a goal, or if it's a replay.
    """
    enabled = bool(render.get("celebration_closeup", False) or (timeline.get("playbook") or {}).get("celebration_closeup", False))
    if not enabled:
        return None

    is_replay = bool(render.get("is_replay", False))
    if is_replay:
        return None

    goal_event = render.get("goal_event") or timeline.get("goal_event") or {}
    if not bool(goal_event.get("is_goal", False)):
        return None

    t_goal = float(goal_event.get("t_goal", 0.0) or 0.0)
    if t_goal <= 0.0:
        return None

    pb_dict = timeline.get("playbook") or {}
    raw_cut_offset = render.get("celebration_cut_offset_sec") or pb_dict.get("celebration_cut_offset_sec")
    explicit_cut_offset = float(raw_cut_offset) if raw_cut_offset is not None else None
    t_cut = compute_dynamic_celebration_cut(
        timeline=timeline,
        t_goal=t_goal,
        explicit_cut_offset=explicit_cut_offset,
    )
    raw_closeup_dur = render.get("celebration_closeup_duration_sec") or pb_dict.get("celebration_closeup_duration_sec")
    if raw_closeup_dur is not None:
        closeup_dur_val = float(raw_closeup_dur)
    else:
        closeup_dur_val = float(CLOSEUP_DURATION_SEC)
        try:
            from config.path_resolver import resolve_actions_output_dir
            eff_ar = resolve_actions_output_dir(paths_cfg, face_mode=timeline.get("face_mode"))
            mc_pre = render.get("match_context") or {}
            home_pre = str(mc_pre.get("home_team") or render.get("home_team") or "werder_bremen").strip()
            away_pre = str(mc_pre.get("away_team") or render.get("away_team") or "vfb_stuttgart").strip()
            from pipeline.resolvers.ui_resolver import _is_away_scorer as _is_away_pre
            is_aw_pre = _is_away_pre(render, goal_event)
            club_pre = away_pre if is_aw_pre else home_pre
            kit_pre = str(render.get("away_kit" if is_aw_pre else "home_kit") or "home")
            sc_pre = str(goal_event.get("scoring_player") or "").strip().replace("player_", "")
            _celeb_style_pre = str(render.get("celebration_style") or pb_dict.get("celebration_style") or "auto")
            _celeb_seed_pre = f"{club_pre}:{sc_pre}:{mc_pre.get('time_str', '')}"
            if sc_pre:
                sp_pre = resolve_scorer_closeup_sprite(
                    assets_root,
                    club_pre,
                    kit_pre,
                    sc_pre,
                    actions_root=eff_ar,
                    celebration_style=_celeb_style_pre,
                    seed=_celeb_seed_pre,
                )
                if sp_pre and sp_pre.get("frame_count"):
                    _ov_pre = CLOSEUP_ACTION_OVERRIDES.get(str(sp_pre.get("action_id") or "").lower()) or {}
                    if _ov_pre.get("closeup_duration_sec") is not None:
                        closeup_dur_val = float(_ov_pre["closeup_duration_sec"])
                    else:
                        closeup_dur_val, _ = compute_effective_closeup_duration(
                            requested_dur=closeup_dur_val,
                            frame_count=int(sp_pre["frame_count"]),
                            start_number=int(sp_pre.get("start_number", 1)),
                            fps=30,
                        )
        except Exception:
            pass
    use_animated_lt = bool(
        render.get("use_animated_lower_third")
        or pb_dict.get("use_animated_lower_third")
        or False
    )
    keep_scorebug = bool(
        render.get("keep_scorebug_in_closeup", pb_dict.get("keep_scorebug_in_closeup", True))
    )
    transition = str(render.get("celebration_transition") or pb_dict.get("celebration_transition") or "wipe").lower()
    if transition not in ("wipe", "hard_cut"):
        transition = "wipe"

    mc = render.get("match_context") or {}
    home_team = str(mc.get("home_team") or render.get("home_team") or "werder_bremen").strip()
    away_team = str(mc.get("away_team") or render.get("away_team") or "vfb_stuttgart").strip()
    scoring_team = str(
        goal_event.get("scoring_team")
        or render.get("scoring_team")
        or render.get("attacking_team")
        or home_team
    ).strip()

    from pipeline.resolvers.ui_resolver import _is_away_scorer
    is_away_scorer = _is_away_scorer(render, goal_event)
    team_for_scorer = away_team if is_away_scorer else home_team

    scorer_raw = str(
        goal_event.get("scoring_player")
        or goal_event.get("player_shooter")
        or goal_event.get("scorer_id")
        or render.get("scoring_player")
        or render.get("player_shooter")
        or ""
    ).strip()
    cast = render.get("cast") or (timeline.get("playbook") or {}).get("cast") or {}
    if scorer_raw in ("", "player_striker", "striker") and cast.get("striker"):
        scorer_id = str(cast["striker"])
    elif scorer_raw in ("player_shooter", "shooter") and cast.get("shooter"):
        scorer_id = str(cast["shooter"])
    else:
        scorer_id = scorer_raw.replace("player_", "") if scorer_raw.startswith("player_") else scorer_raw

    # Resolve kit_id from scorer entity in timeline if available (never match wall entities)
    kit_id = str(render.get("away_kit" if is_away_scorer else "home_kit") or "away")
    for ent in timeline.get("entities", []):
        if ent.get("is_wall") or "wall" in str(ent.get("entity_id") or "").lower():
            continue
        if str(ent.get("player_id", "")).lower() == scorer_id.lower() or str(ent.get("entity_id", "")).lower() == f"player_{scorer_id.lower()}":
            if ent.get("kit_id") or ent.get("kit"):
                kit_id = str(ent.get("kit_id") or ent.get("kit"))
            if ent.get("club_id") or ent.get("club"):
                team_for_scorer = str(ent.get("club_id") or ent.get("club"))
            break

    base_dir = assets_root.parent
    display_overrides = (
        render.get("player_display_overrides")
        or (timeline.get("playbook") or {}).get("player_display_overrides")
    )
    from pipeline.core.live_ingest_helpers import resolve_player_display

    scorer_full_name, jersey_num = resolve_player_display(
        player_id=scorer_id,
        club_id=team_for_scorer,
        base_dir=base_dir,
        display_overrides=display_overrides,
        fallback_name_fn=resolve_player_full_name,
    )

    base_h = int(mc.get("home_score", 0) or 0)
    base_a = int(mc.get("away_score", 0) or 0)
    score_display = f"{base_h} : {base_a + 1}" if is_away_scorer else f"{base_h + 1} : {base_a}"
    minute_str = str(mc.get("time_str") or render.get("match_minute") or "46'")
    dist_m, finish_lbl = calculate_goal_distance_and_finish_label(render, base_dir)
    overlay_cfg = render.get("overlay") or {}
    badge_mode = str(overlay_cfg.get("badge_mode") or render.get("badge_mode") or "stylized")
    brand_tag = str(overlay_cfg.get("creator_brand_tag") or render.get("creator_brand_tag") or "@OVERTURBO")
    aspect_ratio = "9:16" if out_h > out_w else "16:9"

    team_display_overrides = (
        render.get("team_display_overrides")
        or (timeline.get("playbook") or {}).get("team_display_overrides")
    )
    club_display_override = resolve_team_display_name(
        team_for_scorer,
        team_display_overrides=team_display_overrides,
        fallback=None,
    )
    if not club_display_override:
        club_display_override = resolve_club_palette(team_for_scorer, base_dir)["display_name"]

    return {
        "enabled": True,
        "transition": transition,
        "celebration_style": str(render.get("celebration_style") or pb_dict.get("celebration_style") or "auto"),
        "t_goal": round(t_goal, 3),
        "t_cut": t_cut,
        "closeup_duration_sec": round(closeup_dur_val, 3),
        "use_animated_lower_third": use_animated_lt,
        "keep_scorebug_in_closeup": keep_scorebug,
        "wipe_duration_sec": round(WIPE_NUM_FRAMES / 30.0, 3),
        "scorer_id": scorer_id,
        "scorer_name": scorer_full_name,
        "number": jersey_num,
        "club_id": team_for_scorer,
        "club_display_name": club_display_override,
        "kit_id": kit_id,
        "score_display": score_display,
        "minute_str": minute_str,
        "distance_m": dist_m,
        "finish_label": finish_lbl,
        "brand_tag": brand_tag,
        "badge_mode": badge_mode,
        "aspect_ratio": aspect_ratio,
        "out_w": int(out_w),
        "out_h": int(out_h),
    }


def compute_closeup_start_frame(
    start_number: int,
    frame_count: int,
    fps: int = 30,
    skip_sec: float = 0.55,
) -> int:
    """
    Überspringt den langsamen, gebückten Anlauf (~0.55 s) einer Akt-2-Jubel-Action,
    sauber geclamped an die verfügbare Frame-Anzahl (behält mind. 45% bzw. 12 Frames).
    """
    fc = max(1, int(frame_count))
    desired_skip = max(0, int(round(float(skip_sec) * int(fps))))
    min_keep = max(12, int(round(fc * 0.45)))
    max_skip = max(0, fc - min_keep)
    return int(start_number) + min(desired_skip, max_skip)


def apply_celebration_closeup_postpass(
    ffmpeg_cmd: str,
    part1_mp4_path: str,
    job: Dict[str, Any],
    paths: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Executes the fast Paket E1 Close-Up + Broadcast Wipe postpass on `part1_mp4_path`
    BEFORE `mix_audio_into_video` runs, so the audio track flows seamlessly across the cut!
    """
    cc_cfg = job.get("celebration_closeup") or {}
    if not cc_cfg.get("enabled"):
        return {"applied": False}

    t0 = time.perf_counter()
    project_root = Path(paths.get("project_root") or Path(__file__).resolve().parents[3]).resolve()
    assets_root = Path(paths.get("assets_root") or (project_root / "assets"))
    if not assets_root.is_absolute():
        assets_root = (project_root / assets_root).resolve()

    out_w = int(cc_cfg.get("out_w") or (1080 if "9:16" in str(cc_cfg.get("aspect_ratio", "9:16")) else 2560))
    out_h = int(cc_cfg.get("out_h") or (1920 if "9:16" in str(cc_cfg.get("aspect_ratio", "9:16")) else 1440))
    aspect_ratio = str(cc_cfg.get("aspect_ratio") or ("9:16" if out_h > out_w else "16:9"))
    fps = int(job.get("fps", 30))
    t_cut = float(cc_cfg.get("t_cut", 3.2))
    closeup_dur = float(cc_cfg.get("closeup_duration_sec", CLOSEUP_DURATION_SEC))
    transition = str(cc_cfg.get("transition", "wipe")).lower()
    club_id = str(cc_cfg.get("club_id") or "vfb_stuttgart")
    kit_id = str(cc_cfg.get("kit_id") or "away")
    scorer_id = str(cc_cfg.get("scorer_id") or "fuehrich")
    badge_mode = str(cc_cfg.get("badge_mode") or "stylized")

    # 1. Resolve Scorer Sprite (CAM_closeup slot -> CAM_front fallback, respecting Dual-Cache face_mode)
    from config.path_resolver import resolve_actions_output_dir
    eff_actions_root = resolve_actions_output_dir(paths, face_mode=job.get("face_mode"))
    sprite_info = resolve_scorer_closeup_sprite(
        assets_root,
        club_id,
        kit_id,
        scorer_id,
        actions_root=eff_actions_root,
        celebration_style=cc_cfg.get("celebration_style") or job.get("celebration_style"),
        seed=f"{club_id}:{scorer_id}:{cc_cfg.get('minute_str') or job.get('minute', '')}",
    )
    if sprite_info is None:
        print(f"[Closeup] WARN: Kein Frontal-Jubel-Sprite für '{club_id}/{kit_id}/{scorer_id}' gefunden -> übersprungen.", flush=True)
        return {"applied": False, "reason": "missing_sprite"}

    img_w, img_h, bbox = compute_sprite_alpha_bbox(sprite_info["sample_files"])
    _, _, stand_bbox = compute_sprite_alpha_bbox([sprite_info["sample_files"][0]])
    framing = compute_closeup_crop_and_placement(
        img_w, img_h, bbox, out_w, out_h,
        is_native_closeup=sprite_info["is_native_closeup"],
        action_id=sprite_info["action_id"],
        stand_bbox=stand_bbox,
    )

    # 2. Resolve or Generate Stadium Bokeh Backdrop (`assets/backgrounds/closeup/` -> fallback)
    bg_path, used_custom_bg = resolve_or_generate_closeup_bg(
        assets_root=assets_root,
        project_root=project_root,
        club_id=club_id,
        aspect_ratio=aspect_ratio,
        out_w=out_w,
        out_h=out_h,
    )

    # 3. Render Broadcast Scorer Card PNG OR Animated 105-frame Creator Lower Third (synchronized out-fade!)
    use_animated_lt = bool(cc_cfg.get("use_animated_lower_third", False))
    lt_seq_pattern: Optional[Path] = None
    card_path: Optional[Path] = None
    card_scale_w: Optional[int] = None
    card_scale_h: Optional[int] = None

    if use_animated_lt:
        from pipeline.resolvers.ui_resolver import get_or_create_creator_lower_third_seq

        palette = resolve_club_palette(club_id, project_root)
        lt_seq_pattern = get_or_create_creator_lower_third_seq(
            scorer_full_name=str(cc_cfg.get("scorer_name") or scorer_id),
            scoring_team=club_id,
            club_accent_color=str(palette.get("primary_hex") or "#DC052D"),
            player_id=scorer_id,
            player_number=cc_cfg.get("number"),
            score_display=str(cc_cfg.get("score_display") or "1 : 0"),
            time_str=str(cc_cfg.get("minute_str") or "46'"),
            distance_m=float(cc_cfg.get("distance_m") or 0.0),
            finish_label=str(cc_cfg.get("finish_label") or "TOR"),
            creator_brand_tag=str(cc_cfg.get("brand_tag") or "@OVERTURBO"),
            show_goal_distance=bool(float(cc_cfg.get("distance_m") or 0.0) > 0.0),
            assets_root=assets_root,
            base_dir=project_root,
            badge_mode=badge_mode,
        )
        if out_h > out_w:
            scale_w = out_w / 1080.0
            scale_h = out_h / 1920.0
            card_scale_w = int(860 * scale_w)
            card_scale_h = int(200 * (860.0 / 920.0) * scale_h)
            card_x = int((out_w - card_scale_w) / 2)
            card_y = int(1460 * scale_h)
        else:
            card_scale_w = 920
            card_scale_h = 200
            card_x = int((out_w - card_scale_w) / 2)
            card_y = int(out_h * 0.80)
    else:
        card_path, card_x, card_y = render_closeup_scorer_card(
            assets_root=assets_root,
            project_root=project_root,
            scorer_name=str(cc_cfg.get("scorer_name") or scorer_id),
            number=cc_cfg.get("number"),
            club_id=club_id,
            club_display_name=cc_cfg.get("club_display_name"),
            score_display=str(cc_cfg.get("score_display") or "1 : 0"),
            minute_str=str(cc_cfg.get("minute_str") or "46'"),
            distance_m=float(cc_cfg.get("distance_m") or 0.0),
            finish_label=str(cc_cfg.get("finish_label") or "TOR"),
            brand_tag=str(cc_cfg.get("brand_tag") or "@OVERTURBO"),
            aspect_ratio=aspect_ratio,
            badge_mode=badge_mode,
            out_w=out_w,
            out_h=out_h,
        )

    # 4. Broadcast Wipe Sequence (11 frames @ 30fps, cached per club)
    wipe_pattern: Optional[Path] = None
    if transition == "wipe":
        wipe_pattern = get_or_create_broadcast_wipe_seq(
            assets_root=assets_root,
            project_root=project_root,
            club_id=club_id,
            aspect_ratio=aspect_ratio,
            badge_mode=badge_mode,
            out_w=out_w,
            out_h=out_h,
        )

    # 4b. Collect continuous top scorebug & clock from job['ui_elements'] for Act 3
    keep_scorebug = bool(cc_cfg.get("keep_scorebug_in_closeup", True))
    sb_overlay_elem: Optional[Dict[str, Any]] = None
    sb_drawtexts: List[Dict[str, Any]] = []
    if keep_scorebug:
        for ue in job.get("ui_elements", []):
            st = str(ue.get("sub_type") or "")
            if st == "creator_scorebug_base" and ue.get("type") == "overlay" and ue.get("src"):
                sb_overlay_elem = dict(ue)
            elif ue.get("type") == "drawtext" and st in ("creator_clock", "creator_score_sep", "home_score", "away_score"):
                # Bei dynamischem Score (lt(t, t_goal) vs gte(t, t_goal)): in Akt 3 nur den Nach-Tor-Stand behalten!
                en = str(ue.get("enable") or "")
                if "lt(t" in en:
                    continue
                dt = dict(ue)
                dt.pop("enable", None)
                if st == "creator_clock" and isinstance(dt.get("text"), str):
                    # Spieluhr nahtlos ab t_cut weiterlaufen lassen (kein Zurueckspringen auf 45:00!)
                    def _shift_clock_cu(m):
                        shifted = round(float(m.group(1)) + t_cut, 3)
                        return f"{int(round(shifted))}+t" if abs(shifted - round(shifted)) < 1e-3 else f"{shifted}+t"
                    dt["text"] = re.sub(r"(\d+(?:\.\d+)?)\+t", _shift_clock_cu, dt["text"])
                sb_drawtexts.append(dt)

    # 5. Build single-pass fast FFmpeg filtergraph:
    #    [0:v] Part 1 trimmed to [0..t_cut]
    #    [1:v] closeup_bg with cinematic 1.00x -> 1.06x push-in over closeup_dur
    #    [2:v] scorer sprite sequence (cropped waist-up, crisp lanczos + gentle unsharp + eq)
    #    [3:v] Broadcast Scorer Card PNG OR Animated 105-frame Lower Third
    #    [4:v] (optional) 11-frame diagonal Wipe centered EXACTLY at t_cut
    #    [5:v] (optional) Scorebug base overlay for continuous clock & score in Act 3
    # Kein Doppel-Sprung-Loop, kein Mid-Air-Cut und kein 1.5-s-Standbild am Ende:
    # - Einmalige Action-Wiedergabe (ohne -stream_loop -1!) mit leichtem cineastischem 0.85x Slow-Mo-Hauch.
    # - closeup_dur wird dynamisch an die echte Bewegungsdauer der Jubel-Action (1.80-2.10s) angepasst.
    start_num = int(sprite_info["start_number"])
    eff_start_num = compute_closeup_start_frame(
        start_number=start_num,
        frame_count=int(sprite_info["frame_count"]),
        fps=fps,
        skip_sec=0.55,
    )

    slowmo_factor = 0.85  # Leichter TV-Slow-Mo-Hauch fuer Gewicht
    closeup_dur, pad_dur = compute_effective_closeup_duration(
        requested_dur=closeup_dur,
        frame_count=int(sprite_info["frame_count"]),
        start_number=start_num,
        fps=fps,
        skip_sec=0.55,
        slowmo_factor=slowmo_factor,
    )
    act_ov_pp = CLOSEUP_ACTION_OVERRIDES.get(str(sprite_info.get("action_id") or "").lower()) or {}
    if act_ov_pp.get("closeup_duration_sec") is not None:
        closeup_dur = float(act_ov_pp["closeup_duration_sec"])
    eff_skip_sec = float(act_ov_pp.get("skip_sec", 0.55))
    use_stream_loop = str(act_ov_pp.get("loop_mode") or "").lower() == "loop"

    eff_start_num = compute_closeup_start_frame(
        start_number=int(sprite_info.get("start_number", 1)),
        frame_count=int(sprite_info.get("frame_count", 1)),
        fps=fps,
        skip_sec=eff_skip_sec,
    ) if eff_skip_sec > 0.0 else int(sprite_info.get("start_number", 1))
    n_closeup_frames = max(1, int(round(closeup_dur * fps)))

    spr_in_prefix = ["-stream_loop", "-1"] if use_stream_loop else []
    cmd: List[str] = [
        ffmpeg_cmd, "-y", "-nostdin", "-v", "warning",
        "-i", str(part1_mp4_path),
        "-i", str(bg_path),
        *spr_in_prefix, "-framerate", str(fps), "-start_number", str(eff_start_num), "-i", str(sprite_info["pattern"]),
    ]
    if lt_seq_pattern is not None:
        cmd += ["-framerate", str(fps), "-start_number", "1", "-i", str(lt_seq_pattern)]
    else:
        cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{closeup_dur:.3f}", "-i", str(card_path)]

    next_in_idx = 4
    wipe_in_idx: Optional[int] = None
    if wipe_pattern is not None:
        t_wipe_start = round(max(0.0, t_cut - WIPE_HALF_SEC), 3)
        cmd += ["-itsoffset", f"{t_wipe_start:.3f}", "-framerate", str(fps), "-start_number", "1", "-i", str(wipe_pattern)]
        wipe_in_idx = next_in_idx
        next_in_idx += 1
    else:
        t_wipe_start = 0.0

    sb_in_idx: Optional[int] = None
    if sb_overlay_elem is not None:
        sb_src = str(sb_overlay_elem["src"])
        if "%04d" in sb_src:
            cmd += ["-stream_loop", "-1", "-framerate", str(fps), "-start_number", "1", "-i", sb_src]
        else:
            cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{closeup_dur:.3f}", "-i", sb_src]
        sb_in_idx = next_in_idx
        next_in_idx += 1

    # Gentle cinematic background push-in: 1.00x -> 1.06x over closeup_dur (single-decode zoompan)
    bg_filter = (
        f"[1:v]zoompan=z='min(1.06,1.0+0.06*(on/{n_closeup_frames}))':"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={n_closeup_frames}:s={out_w}x{out_h}:fps={fps},"
        f"setpts=PTS-STARTPTS,format=yuva420p[bg_push]"
    )

    sharp_filter = "" if sprite_info["is_native_closeup"] else ",unsharp=5:5:0.45:3:3:0.0"
    tpad_part = f",tpad=stop_mode=clone:stop_duration={pad_dur:.3f}" if pad_dur > 0.0 else ""
    spr_filter = (
        f"[2:v]setpts=(PTS-STARTPTS)/{slowmo_factor:.3f},fps={fps}{tpad_part},"
        f"trim=duration={closeup_dur:.3f},setpts=PTS-STARTPTS,"
        f"crop={framing['crop_w']}:{framing['crop_h']}:{framing['crop_x']}:{framing['crop_y']},"
        f"scale={framing['scaled_w']}:{framing['scaled_h']}:flags=lanczos,"
        f"format=yuva420p,split=2[spr_col_in][spr_alp_in];"
        f"[spr_col_in]format=yuv420p{sharp_filter},eq=contrast=1.04:saturation=1.05[spr_col];"
        f"[spr_alp_in]alphaextract[spr_alp];"
        f"[spr_col][spr_alp]alphamerge,format=yuva420p[spr_cu]"
    )

    if lt_seq_pattern is not None and card_scale_w and card_scale_h:
        card_filter = f"[3:v]format=yuva420p,scale={card_scale_w}:{card_scale_h}:flags=lanczos[card_cu]"
        card_eof = "pass"
    else:
        card_filter = "[3:v]format=yuva420p[card_cu]"
        card_eof = "repeat"

    fg_parts = [
        f"[0:v]trim=start=0:end={t_cut:.3f},setpts=PTS-STARTPTS,scale={out_w}:{out_h}:flags=bilinear,fps={fps},format=yuv420p[p1]",
        bg_filter,
        spr_filter,
        card_filter,
        f"[bg_push][spr_cu]overlay=x={framing['overlay_x']}:y={framing['overlay_y']}:format=auto[cu_s1]",
        f"[cu_s1][card_cu]overlay=x={card_x}:y={card_y}:eof_action={card_eof}:format=auto[cu_s2]",
    ]

    cur_cu = "[cu_s2]"
    if sb_in_idx is not None and sb_overlay_elem is not None:
        sb_sw = sb_overlay_elem.get("scale_w", "-1")
        sb_sh = sb_overlay_elem.get("scale_h", "-1")
        sb_x = sb_overlay_elem.get("x", "0")
        sb_y = sb_overlay_elem.get("y", "0")
        fg_parts.append(f"[{sb_in_idx}:v]format=yuva420p,scale={sb_sw}:{sb_sh}[sb_cu_src]")
        fg_parts.append(f"{cur_cu}[sb_cu_src]overlay=x={sb_x}:y={sb_y}:shortest=1:format=auto[cu_sb]")
        cur_cu = "[cu_sb]"

    if sb_drawtexts:
        import shutil as _shutil
        from engine.ffmpeg_expr import escape_ffmpeg_text, safe_expr
        out_dir_abs = os.path.dirname(os.path.abspath(part1_mp4_path))
        for d_idx, dt in enumerate(sb_drawtexts):
            fontf_raw = str(dt.get("fontfile") or "")
            fontf_base = os.path.basename(fontf_raw) if fontf_raw else ""
            if fontf_raw and os.path.exists(fontf_raw):
                font_dest = os.path.join(out_dir_abs, fontf_base)
                if not os.path.exists(font_dest):
                    try:
                        _shutil.copy2(fontf_raw, font_dest)
                    except OSError:
                        pass
            raw_text = str(dt.get("text") or "")
            if raw_text.startswith("%{"):
                safe_text = f"'{raw_text}'"
            else:
                safe_text = escape_ffmpeg_text(raw_text).replace(":", "\\:")
            fcolor = escape_ffmpeg_text(str(dt.get("fontcolor", "white")))
            fsize = dt.get("fontsize", "32")
            dx = safe_expr(str(dt.get("x", "0")))
            dy = safe_expr(str(dt.get("y", "0")))
            next_lbl = f"[cu_dt_{d_idx}]"
            dt_parts = [f"text={safe_text}", f"fontcolor={fcolor}", f"fontsize={fsize}", f"x={dx}", f"y={dy}"]
            if fontf_base:
                dt_parts.insert(0, f"fontfile={escape_ffmpeg_text(fontf_base)}")
            if dt.get("shadowcolor"):
                dt_parts.append(f"shadowcolor={escape_ffmpeg_text(str(dt['shadowcolor']))}")
                dt_parts.append(f"shadowx={dt.get('shadowx', 1)}")
                dt_parts.append(f"shadowy={dt.get('shadowy', 1)}")
            fg_parts.append(f"{cur_cu}drawtext={':'.join(dt_parts)}{next_lbl}")
            cur_cu = next_lbl

    fg_parts.append(f"{cur_cu}format=yuv420p,fps={fps},trim=duration={closeup_dur:.3f},setpts=PTS-STARTPTS[p2]")
    fg_parts.append("[p1][p2]concat=n=2:v=1:a=0[joined]")

    final_label = "[joined]"
    if wipe_in_idx is not None:
        t_wipe_end = round(t_wipe_start + (WIPE_NUM_FRAMES / float(fps)) + 0.04, 3)
        fg_parts.append(
            f"[{wipe_in_idx}:v]scale={out_w}:{out_h}:flags=bilinear,format=yuva420p[wipe_s]"
        )
        fg_parts.append(
            f"[joined][wipe_s]overlay=x=0:y=0:eof_action=pass:enable='between(t,{t_wipe_start:.3f},{t_wipe_end:.3f})'[vout]"
        )
        final_label = "[vout]"

    fc_str = ";".join(fg_parts)
    tmp_out = str(part1_mp4_path) + ".closeup_tmp.mp4"
    fc_script = str(part1_mp4_path) + ".closeup_fc.txt"
    total_joined_dur = round(t_cut + closeup_dur, 3)

    Path(fc_script).write_text(fc_str, encoding="utf-8")
    base_cmd = list(cmd) + [
        "-filter_complex_script", fc_script,
        "-map", final_label,
        "-t", f"{total_joined_dur:.3f}",
        "-r", str(fps),
    ]

    enc_pref = os.environ.get("OVERTURBO_POSTPASS_ENCODER", "").strip().lower()
    if enc_pref == "libx264":
        encoder_attempts: List[Tuple[str, List[str]]] = [
            ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]),
        ]
    else:
        encoder_attempts = [
            ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "faster", "-global_quality", "23", "-pix_fmt", "nv12"]),
            ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]),
        ]

    print(
        f"[Closeup] Paket E1 Postpass: cam={sprite_info['camera']} ({sprite_info['action_id']}) | "
        f"bg={'custom' if used_custom_bg else 'bokeh'} | transition={transition} @ t_cut={t_cut:.2f}s + {closeup_dur:.2f}s",
        flush=True,
    )

    used_enc = encoder_attempts[0][0]
    fallback_reason: Optional[str] = None
    last_res = None
    try:
        for att_idx, (enc_name, enc_args) in enumerate(encoder_attempts):
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            run_cmd = base_cmd + enc_args + ["-movflags", "+faststart", tmp_out]
            res = subprocess.run(
                run_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=os.path.dirname(os.path.abspath(part1_mp4_path)),
            )
            last_res = res
            if res.returncode == 0 and os.path.isfile(tmp_out):
                used_enc = enc_name
                break
            if att_idx + 1 < len(encoder_attempts):
                next_enc = encoder_attempts[att_idx + 1][0]
                err_tail = ((res.stderr or "").strip().splitlines() or [""])[-1][:160]
                fallback_reason = f"{enc_name} exit={res.returncode}: {err_tail}"
                print(
                    f"[Closeup] WARN: {enc_name} fehlgeschlagen (exit={res.returncode}), Fallback auf {next_enc}",
                    flush=True,
                )
        else:
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            rc_fail = last_res.returncode if last_res is not None else -1
            stderr_fail = (last_res.stderr or "")[-1200:] if last_res is not None else ""
            raise RuntimeError(f"Celebration Close-Up FFmpeg failed (exit={rc_fail}):\n{stderr_fail}")
    finally:
        if os.path.exists(fc_script):
            try:
                os.remove(fc_script)
            except OSError:
                pass

    if os.path.exists(part1_mp4_path):
        os.remove(part1_mp4_path)
    os.rename(tmp_out, part1_mp4_path)

    elapsed = round(time.perf_counter() - t0, 2)
    fb_note = f" (fallback: {fallback_reason})" if fallback_reason else ""
    print(f"[Closeup] OK in {elapsed:.2f}s [enc={used_enc}]{fb_note} -> {part1_mp4_path} (total={total_joined_dur:.2f}s)", flush=True)
    return {
        "applied": True,
        "camera_used": sprite_info["camera"],
        "action_used": sprite_info["action_id"],
        "used_custom_bg": used_custom_bg,
        "transition": transition,
        "t_cut": t_cut,
        "total_duration_sec": total_joined_dur,
        "postpass_sec": elapsed,
        "encoder_used": used_enc,
        "encoder_fallback": fallback_reason,
    }
