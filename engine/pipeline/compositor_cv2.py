"""Opt-in In-Process OpenCV+NumPy Video Compositor (`OVERTURBO_COMPOSITOR=cv2`).

Replaces FFmpeg's 70+ input CPU filtergraph with in-process tight-BBox
premultiplied BGRA compositing piped as a single `bgr24` stream into FFmpeg
`h264_qsv` (plus single-pass audio mix).

Default compositor remains FFmpeg (`OVERTURBO_COMPOSITOR=ffmpeg`). Any
unsupported edge-case cleanly falls back to FFmpeg.
"""
from __future__ import annotations

import collections
import concurrent.futures
import glob
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config.path_resolver import remap_action_sprite_path_for_face_mode
from engine.pipeline.core import action_playback as _action_playback


@dataclass
class TightSpriteFrame:
    bgra_premul: np.ndarray  # (H, W, 4) uint8 premultiplied BGRA
    x0: int
    y0: int
    orig_w: int
    orig_h: int
    is_empty: bool = False


def should_use_cv2_compositor() -> bool:
    """Returns True ONLY when OVERTURBO_COMPOSITOR=cv2 is explicitly set."""
    return os.environ.get("OVERTURBO_COMPOSITOR", "ffmpeg").strip().lower() == "cv2"


def get_cv2_worker_count(default: int = 4) -> int:
    raw = os.environ.get("OVERTURBO_CV2_WORKERS", "").strip()
    if raw.isdigit():
        return max(1, min(16, int(raw)))
    return default


_DRAWBOX_ALLOWED_KEYS = frozenset({
    "type", "sub_type", "x", "y", "w", "h", "color", "t", "thickness", "enable",
})

_NAMED_COLORS_BGR: Dict[str, Tuple[int, int, int, float]] = {
    "black": (0, 0, 0, 1.0),
    "white": (255, 255, 255, 1.0),
    "red": (0, 0, 255, 1.0),
    "green": (0, 128, 0, 1.0),
    "blue": (255, 0, 0, 1.0),
    "yellow": (0, 255, 255, 1.0),
    "gray": (128, 128, 128, 1.0),
    "grey": (128, 128, 128, 1.0),
    "transparent": (0, 0, 0, 0.0),
}


def parse_drawbox_color(color_str: Any) -> Tuple[int, int, int, float]:
    """Parses FFmpeg drawbox color syntax ('black@0.5', '#1B7F49@0.95', 'white') -> (B, G, R, alpha)."""
    raw = str(color_str or "").strip()
    if not raw:
        raise ValueError("empty drawbox color")
    if "@" in raw:
        base_s, alpha_s = raw.split("@", 1)
        alpha = float(alpha_s.strip())
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"drawbox alpha out of range: {alpha}")
        has_alpha = True
    else:
        base_s = raw
        alpha = 1.0
        has_alpha = False
    base = base_s.strip().lower()
    if base in _NAMED_COLORS_BGR:
        b, g, r, def_a = _NAMED_COLORS_BGR[base]
        return b, g, r, (alpha if has_alpha else def_a)
    hex_s = base[1:] if base.startswith("#") else (base[2:] if base.startswith("0x") else "")
    if len(hex_s) == 6 and all(c in "0123456789abcdef" for c in hex_s):
        r = int(hex_s[0:2], 16)
        g = int(hex_s[2:4], 16)
        b = int(hex_s[4:6], 16)
        return b, g, r, alpha
    raise ValueError(f"unsupported drawbox color: {color_str!r}")


def parse_ui_enable_window(enable_str: Any) -> Optional[Tuple[str, float, float]]:
    """Parses simple FFmpeg temporal enable expressions: between(t,a,b), gte/gt/lte/lt(t,a)."""
    if enable_str is None:
        return None
    s = str(enable_str).strip()
    if not s:
        return None
    m = re.fullmatch(r"between\(\s*t\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)", s)
    if m:
        return ("between", float(m.group(1)), float(m.group(2)))
    m = re.fullmatch(r"(gte|gt|lte|lt)\(\s*t\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)", s)
    if m:
        op, val = m.group(1), float(m.group(2))
        if op in ("gte", "gt"):
            return (op, val, float("inf"))
        return (op, float("-inf"), val)
    raise ValueError(f"unsupported UI enable expression: {enable_str!r}")


def is_ui_enable_active(window: Optional[Tuple[str, float, float]], t: float) -> bool:
    if window is None:
        return True
    op, t0, t1 = window
    eps = 1e-6
    if op == "between":
        return (t0 - eps) <= t <= (t1 + eps)
    if op == "gte":
        return t >= (t0 - eps)
    if op == "gt":
        return t > (t0 + eps)
    if op == "lte":
        return t <= (t1 + eps)
    if op == "lt":
        return t < (t1 - eps)
    return False


def validate_drawbox_ui(ui: Dict[str, Any], out_w: int = 1920, out_h: int = 1080) -> Tuple[bool, str]:
    """Validates that a drawbox UI element uses only the supported cv2 subset."""
    extra_keys = set(ui.keys()) - _DRAWBOX_ALLOWED_KEYS
    if extra_keys:
        return False, f"unsupported drawbox param(s): {', '.join(sorted(extra_keys))}"
    for req in ("x", "y", "w", "h", "color"):
        if req not in ui or ui[req] is None or str(ui[req]).strip() == "":
            return False, f"drawbox missing required param: {req}"
    t_val = ui.get("t") if ui.get("t") is not None else ui.get("thickness", "fill")
    if str(t_val).strip().lower() != "fill":
        return False, f"unsupported drawbox thickness/t: {t_val!r}"
    if "thickness" in ui and ui["thickness"] is not None and str(ui["thickness"]).strip().lower() != "fill":
        return False, f"unsupported drawbox thickness: {ui['thickness']!r}"
    try:
        for k in ("x", "y", "w", "h"):
            _eval_ui_coord(ui[k], out_w, out_h, 0, 0)
        parse_drawbox_color(ui["color"])
        if "enable" in ui and ui["enable"] is not None:
            parse_ui_enable_window(ui["enable"])
    except Exception as exc:
        return False, str(exc)
    return True, "ok"


def blend_drawbox_bgr(
    dst_bgr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    bgr: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blends a filled BGR rectangle onto dst_bgr in-place."""
    if w <= 0 or h <= 0 or alpha <= 0.0:
        return
    dh, dw = dst_bgr.shape[:2]
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(dw, int(x) + int(w))
    y1 = min(dh, int(y) + int(h))
    if x1 <= x0 or y1 <= y0:
        return
    if alpha >= 1.0 - 1e-6:
        dst_bgr[y0:y1, x0:x1] = bgr
        return
    roi = dst_bgr[y0:y1, x0:x1]
    a = float(alpha)
    inv_a = 1.0 - a
    color_arr = np.array(bgr, dtype=np.float32)
    blended = roi.astype(np.float32) * inv_a + color_arr * a + 0.5
    roi[:] = np.clip(blended, 0, 255).astype(np.uint8)


def can_render_with_cv2(job: Dict[str, Any], preview_png: bool = False) -> Tuple[bool, str]:
    """Checks whether `job` is fully supported by the cv2 compositor."""
    if preview_png:
        return False, "preview_png mode uses FFmpeg path"
    cam = job.get("camera")
    if not cam:
        return False, "missing camera config"
    stadium_mode = str(job.get("stadium_mode") or ("loop" if job.get("stadium_loop") else "static")).strip().lower()
    if stadium_mode == "loop" or bool(job.get("stadium_loop", False)):
        return False, "animated stadium_loop background requires FFmpeg"
    out_w = int(cam.get("w", 1920) or 1920)
    out_h = int(cam.get("h", 1080) or 1080)
    for ui in job.get("ui_elements") or []:
        u_type = ui.get("type")
        if u_type == "drawbox":
            ok_box, reason_box = validate_drawbox_ui(ui, out_w=out_w, out_h=out_h)
            if not ok_box:
                return False, reason_box
        elif u_type not in ("overlay", "drawtext"):
            return False, f"unsupported ui_element type: {u_type}"
    for L in job.get("layers") or []:
        pl = L.get("placement") or {}
        if pl.get("colorchannelmixer"):
            return False, f"layer {L.get('name')} uses colorchannelmixer"
        anim = L.get("anim") or {}
        if anim.get("bounce") or anim.get("wobble"):
            return False, f"layer {L.get('name')} uses bounce/wobble animation"
    return True, "ok"


def _eval_keyframes(keys: List[Dict[str, Any]], field: str, t: float, default: float = 0.0) -> float:
    if not keys:
        return default
    if t <= float(keys[0]["t"]):
        return float(keys[0].get(field, default))
    if t >= float(keys[-1]["t"]):
        return float(keys[-1].get(field, default))
    for i in range(len(keys) - 1):
        t0 = float(keys[i]["t"])
        t1 = float(keys[i + 1]["t"])
        if t0 <= t <= t1:
            v0 = float(keys[i].get(field, default))
            v1 = float(keys[i + 1].get(field, default))
            dt = t1 - t0
            if dt <= 1e-9:
                return v1
            u = (t - t0) / dt
            ease = str(keys[i].get("ease", keys[i + 1].get("ease", "linear")) or "linear").lower()
            if ease in ("cosine", "ease_in_out", "smooth", "smoothstep"):
                u = 0.5 - 0.5 * math.cos(math.pi * u)
            return v0 + (v1 - v0) * u
    return float(keys[-1].get(field, default))


def _load_image_bgra(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is not None:
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        if img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        return img
    with Image.open(path) as im:
        if im.mode != "RGBA":
            im = im.convert("RGBA")
        rgba = np.asarray(im, dtype=np.uint8)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)


def crop_to_tight_premul(bgra: np.ndarray, pad: int = 2) -> TightSpriteFrame:
    """Crops BGRA image to non-transparent alpha bounding box and premultiplies BGR."""
    oh, ow = bgra.shape[:2]
    alpha = bgra[:, :, 3]
    row_any = alpha.any(axis=1)
    if not row_any.any():
        return TightSpriteFrame(np.zeros((1, 1, 4), dtype=np.uint8), 0, 0, ow, oh, is_empty=True)
    col_any = alpha.any(axis=0)
    y0 = max(0, int(np.argmax(row_any)) - pad)
    y1 = min(oh, oh - int(np.argmax(row_any[::-1])) + pad)
    x0 = max(0, int(np.argmax(col_any)) - pad)
    x1 = min(ow, ow - int(np.argmax(col_any[::-1])) + pad)
    crop = np.ascontiguousarray(bgra[y0:y1, x0:x1])
    a16 = crop[:, :, 3:4].astype(np.uint16)
    crop[:, :, :3] = ((crop[:, :, :3].astype(np.uint16) * (a16 + (a16 >> 7))) >> 8).astype(np.uint8)
    return TightSpriteFrame(crop, x0, y0, ow, oh, is_empty=False)


def _blend_premul_bgra(dst_bgr: np.ndarray, fg_bgra: np.ndarray, dx: int, dy: int, alpha_mul: float = 1.0) -> None:
    if alpha_mul <= 1e-4:
        return
    dh, dw = dst_bgr.shape[:2]
    fh, fw = fg_bgra.shape[:2]
    x0 = max(0, dx)
    y0 = max(0, dy)
    x1 = min(dw, dx + fw)
    y1 = min(dh, dy + fh)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - dx, y0 - dy
    fg_roi = fg_bgra[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    dst_roi = dst_bgr[y0:y1, x0:x1]
    if alpha_mul >= 0.999:
        a = fg_roi[:, :, 3:4].astype(np.uint16)
        inv_a = 256 - a - (a >> 7)
        bg_part = ((dst_roi.astype(np.uint16) * inv_a) >> 8).astype(np.uint8)
        cv2.add(bg_part, fg_roi[:, :, :3], dst=dst_roi)
    else:
        am = int(round(alpha_mul * 256))
        eff_a = (fg_roi[:, :, 3:4].astype(np.uint16) * am) >> 8
        inv_a = 256 - eff_a - (eff_a >> 7)
        fg_p = ((fg_roi[:, :, :3].astype(np.uint16) * am) >> 8).astype(np.uint8)
        bg_part = ((dst_roi.astype(np.uint16) * inv_a) >> 8).astype(np.uint8)
        cv2.add(bg_part, fg_p, dst=dst_roi)


def _blend_net_preserving_in_net_balls(
    dst_bgr: np.ndarray,
    fg_bgra: np.ndarray,
    dx: int,
    dy: int,
    ball_rois: List[Tuple[int, int, int, int]],
    max_ball_alpha_mul: float = 0.42,
    min_mesh_luma: float = 0.72,
) -> None:
    """Blends a `bg_net_*` layer normally across `dst_bgr` while preventing dark baked net fill
    from swallowing an `in_net` ball behind it (symmetrical for home/away side_view)."""
    if not ball_rois:
        _blend_premul_bgra(dst_bgr, fg_bgra, dx, dy)
        return

    dh, dw = dst_bgr.shape[:2]
    fh, fw = fg_bgra.shape[:2]
    saved_patches: List[Tuple[int, int, int, int, np.ndarray]] = []
    for bx0, by0, bx1, by1 in ball_rois:
        cx0 = max(0, bx0)
        cy0 = max(0, by0)
        cx1 = min(dw, bx1)
        cy1 = min(dh, by1)
        if cx0 < cx1 and cy0 < cy1:
            saved_patches.append((cx0, cy0, cx1, cy1, dst_bgr[cy0:cy1, cx0:cx1].copy()))

    _blend_premul_bgra(dst_bgr, fg_bgra, dx, dy)

    for cx0, cy0, cx1, cy1, pre_patch in saved_patches:
        dst_bgr[cy0:cy1, cx0:cx1] = pre_patch
        ox0 = max(cx0, dx)
        oy0 = max(cy0, dy)
        ox1 = min(cx1, dx + fw)
        oy1 = min(cy1, dy + fh)
        if ox0 >= ox1 or oy0 >= oy1:
            continue
        sx0, sy0 = ox0 - dx, oy0 - dy
        sub_fg = fg_bgra[sy0 : sy0 + (oy1 - oy0), sx0 : sx0 + (ox1 - ox0)].copy()
        a_sub = sub_fg[:, :, 3:4].astype(np.float32)
        lifted = np.maximum(sub_fg[:, :, :3].astype(np.float32), a_sub * min_mesh_luma)
        sub_fg[:, :, :3] = np.clip(lifted + 0.5, 0.0, 255.0).astype(np.uint8)
        _blend_premul_bgra(
            dst_bgr[cy0:cy1, cx0:cx1],
            sub_fg,
            ox0 - cx0,
            oy0 - cy0,
            alpha_mul=max_ball_alpha_mul,
        )


def _should_suppress_ball_shadow(
    z_index: float,
    placement: Dict[str, Any],
    goal_post_z: Optional[float],
) -> bool:
    """Returns True when a ball is inside the goal net (no dark contact shadow oval on the net)."""
    if bool(placement.get("in_net", False)):
        return True
    if goal_post_z is not None and float(z_index) < float(goal_post_z):
        return True
    return False


def _blend_shadow_from_alpha(dst_bgr: np.ndarray, alpha_u8: np.ndarray, dx: int, dy: int, shadow_alpha: float = 0.45) -> None:
    dh, dw = dst_bgr.shape[:2]
    fh, fw = alpha_u8.shape[:2]
    x0 = max(0, dx)
    y0 = max(0, dy)
    x1 = min(dw, dx + fw)
    y1 = min(dh, dy + fh)
    if x0 >= x1 or y0 >= y1:
        return
    a_roi = alpha_u8[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    # Fast ROI skip if shadow slice is fully transparent
    if not a_roi.any():
        return
    dst_roi = dst_bgr[y0:y1, x0:x1]
    am = int(round(shadow_alpha * 256))
    eff_a = (a_roi.astype(np.uint16) * am) >> 8
    inv_a = (256 - eff_a - (eff_a >> 7))[:, :, None]
    dst_roi[:] = ((dst_roi.astype(np.uint16) * inv_a) >> 8).astype(np.uint8)


def _list_disk_frame_nums(pattern: str) -> List[int]:
    if "%04d" not in pattern:
        return [1] if os.path.isfile(pattern) else []
    nums = []
    for p in glob.glob(pattern.replace("%04d", "*")):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.isdigit():
            nums.append(int(stem))
    return sorted(nums)


def resolve_layer_frame_schedule(
    L: Dict[str, Any],
    face_mode: str,
    pb_cfg: Dict[str, Any],
    fps: int,
    duration: float,
    n_frames: int,
    disk_nums_override: Optional[List[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Mirrors worker_composite_layers.py's exact start_number, bounds, 3-phase & reverse frame selection."""
    if "png" in L:
        p = str(L["png"]).replace("\\", "/")
        start = int(L.get("start_number", 1))
    elif "src" in L and isinstance(L["src"], dict):
        st = L["src"].get("type", "")
        if st in ("png_seq", "webp_seq"):
            p = str(L["src"].get("pattern") or L["src"].get("png") or L["src"].get("webp", "")).replace("\\", "/")
            start = int(L["src"].get("start_number", 1))
        else:
            p = str(L["src"].get("png") or L["src"].get("webp") or L["src"].get("file", "")).replace("\\", "/")
            start = 1
    else:
        return None

    if face_mode:
        remapped = remap_action_sprite_path_for_face_mode(p, face_mode).replace("\\", "/")
        if remapped != p:
            if disk_nums_override is not None:
                p = remapped
            else:
                _rem_has = bool(_list_disk_frame_nums(remapped))
                _orig_has = bool(_list_disk_frame_nums(p))
                if _rem_has or not _orig_has:
                    p = remapped

    orig_start = start
    is_seq = "%04d" in p
    pb_act: Dict[str, Any] = {}
    pb_loop_override = None
    aid = ""
    if is_seq and ("/actions/" in p or "/actions_stylized/" in p or L.get("action_id")):
        parts = p.split("/")
        path_aid = parts[-3] if (len(parts) >= 3 and parts[-2].startswith("CAM_")) else ""
        aid = str(L.get("action_id") or "").strip() or path_aid
        if aid:
            pb_def = pb_cfg.get("defaults") or {}
            pb_act = (pb_cfg.get("actions") or {}).get(aid) or {}
            src_aid = str(pb_act.get("source_action") or "").strip()
            if src_aid and src_aid != aid and path_aid == aid and len(parts) >= 3:
                parts[-3] = src_aid
                p = "/".join(parts)
            cfg_start = int(pb_act.get("start_frame", pb_def.get("start_frame", start)))
            if start < cfg_start:
                start = cfg_start
            if "loop" in pb_act:
                pb_loop_override = bool(pb_act["loop"])

    if disk_nums_override is not None:
        disk_nums = list(disk_nums_override)
    else:
        test_p = p.replace("%04d", f"{start:04d}") if is_seq else p
        if not os.path.exists(test_p):
            if test_p.lower().endswith(".png") and os.path.exists(test_p[:-4] + ".webp"):
                p = p[:-4] + ".webp"
            elif test_p.lower().endswith(".webp") and os.path.exists(test_p[:-5] + ".png"):
                p = p[:-5] + ".png"
        disk_nums = _list_disk_frame_nums(p)

    if not disk_nums:
        return None

    is_loop = bool(L.get("loop", False) or (isinstance(L.get("src"), dict) and L["src"].get("loop", False)))
    if pb_loop_override is not None:
        is_loop = pb_loop_override

    ts = float(L.get("t_start", 0.0))
    te = float(L.get("t_end", duration))
    phase_offset = int(L.get("phase_offset", 0) or 0)
    is_static_single = (not is_seq) or bool(L.get("freeze", False)) or (len(disk_nums) == 1)

    f_start_idx = max(0, int(math.floor(ts * fps)))
    f_end_idx = min(n_frames - 1, int(math.ceil(te * fps)))
    n_need = max(1, int(math.ceil((min(duration, te) - ts + 2.0 / fps) * fps)) + 1)

    remap_list: Optional[List[int]] = None
    if is_seq and not is_static_single and pb_act:
        if _action_playback.is_three_phase(pb_act):
            pbk = L.get("playback") or {}
            off = int(pbk.get("offset", max(0, orig_start - 1)))
            hs = bool(pbk.get("has_outro", L.get("is_action_end", True)))
            n_tot = max(1, int(round((te - ts) * fps)))
            remap_list = _action_playback.resolve_phase_frames(pb_act, off, n_tot, hs)[:n_need]
        elif _action_playback.is_reverse_action(aid, pb_cfg):
            c = _action_playback.apply_playback_bounds(disk_nums, pb_act)
            if c:
                pbk = L.get("playback") or {}
                off = int(pbk.get("offset", max(0, orig_start - 1)))
                hold = bool(pb_act.get("hold_last", True))
                remap_list = _action_playback.resolve_reverse_frames(c, off, n_need, hold_last=hold)

    bounded = _action_playback.apply_playback_bounds(disk_nums, pb_act) if (is_seq and pb_act) else disk_nums
    if not bounded:
        bounded = disk_nums

    if is_loop:
        base0 = bounded[0]
        loop_off = phase_offset if phase_offset > 0 else max(0, start - base0)
    else:
        nonloop_seq = [n for n in disk_nums if n >= start]
        if not nonloop_seq:
            nonloop_seq = [disk_nums[-1]]

    schedule: Dict[int, int] = {}
    used_nums: Set[int] = set()
    for f_idx in range(f_start_idx, f_end_idx + 1):
        t = f_idx / float(fps)
        if t < ts - 1e-6 or t > te + 1e-6:
            continue
        k = max(0, int(math.floor((t - ts) * fps + 1e-4)))
        if is_static_single:
            if is_seq:
                fnum = start if start in disk_nums else disk_nums[min(max(0, start - 1), len(disk_nums) - 1)]
            else:
                fnum = 1
        elif remap_list is not None:
            fnum = remap_list[min(k, len(remap_list) - 1)]
        elif is_loop:
            fnum = bounded[(loop_off + k) % len(bounded)]
        else:
            fnum = nonloop_seq[min(k, len(nonloop_seq) - 1)]
        schedule[f_idx] = fnum
        used_nums.add(fnum)

    placement = L.get("placement") or {}
    return {
        "name": L.get("name", ""),
        "entity_id": str(L.get("entity_id", "")),
        "kind": str(placement.get("kind", "player_bg")),
        "pattern": p,
        "is_seq": is_seq,
        "t_start": ts,
        "t_end": te,
        "flip_x": bool(L.get("flip_x", False)),
        "z_index": float(placement.get("z_index", 1000.0)),
        "placement": placement,
        "anim": L.get("anim") or {},
        "schedule": schedule,
        "used_nums": used_nums,
    }


def _prepare_layer_specs(
    raw_layers: List[Dict[str, Any]],
    face_mode: str,
    pb_cfg: Dict[str, Any],
    fps: int,
    duration: float,
    n_frames: int,
) -> Tuple[Dict[Tuple[str, bool, int, Optional[Tuple[int, int]]], Set[int]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    needed_frames: Dict[Tuple[str, bool, int, Optional[Tuple[int, int]]], Set[int]] = collections.defaultdict(set)
    layer_specs: List[Dict[str, Any]] = []
    missing_assets: List[Dict[str, Any]] = []

    for idx_l, layer in enumerate(raw_layers):
        spec = resolve_layer_frame_schedule(layer, face_mode, pb_cfg, fps, duration, n_frames)
        if spec is None:
            src_d = layer.get("src") if isinstance(layer.get("src"), dict) else {}
            src_hint = str(src_d.get("pattern") or src_d.get("png") or layer.get("png") or "").strip()
            ts_l = float(layer.get("t_start", 0.0))
            te_l = float(layer.get("t_end", duration))
            if src_hint and te_l > ts_l and ts_l < duration - 1e-4:
                missing_assets.append({
                    "layer": str(layer.get("name") or layer.get("id") or layer.get("entity_id") or f"layer_{idx_l}"),
                    "entity_id": str(layer.get("entity_id") or ""),
                    "action_id": str(layer.get("action_id") or ""),
                    "src": src_hint,
                })
            continue
        if not spec["used_nums"]:
            continue
        spec["idx"] = idx_l
        pad = 0 if spec["kind"] == "fullscreen" else 2
        key = (spec["pattern"], spec["is_seq"], pad, None)
        spec["key"] = key
        needed_frames[key].update(spec["used_nums"])
        layer_specs.append(spec)

    layer_specs.sort(key=lambda spec: (spec["z_index"], spec["idx"]))
    return needed_frames, layer_specs, missing_assets


def build_render_asset_summary(missing_assets: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "status": "DEGRADED" if missing_assets else "OK",
        "missing_assets": list(missing_assets),
    }


def _eval_ui_coord(
    val: Any,
    out_w: int,
    out_h: int,
    ov_w: int,
    ov_h: int,
    extra_vars: Optional[Dict[str, float]] = None,
) -> int:
    """Evaluates numeric or simple FFmpeg overlay/drawbox/drawtext coordinate expressions."""
    if isinstance(val, (int, float)):
        return int(round(float(val)))
    s = str(val or "0").strip()
    try:
        return int(round(float(s)))
    except ValueError:
        pass
    import ast
    import operator as _op

    _vars = {
        "W": float(out_w), "main_w": float(out_w), "iw": float(out_w),
        "H": float(out_h), "main_h": float(out_h), "ih": float(out_h),
        "w": float(ov_w), "overlay_w": float(ov_w),
        "h": float(ov_h), "overlay_h": float(ov_h),
    }
    if extra_vars:
        _vars.update(extra_vars)
    _binops = {ast.Add: _op.add, ast.Sub: _op.sub, ast.Mult: _op.mul, ast.Div: _op.truediv}
    _unops = {ast.UAdd: _op.pos, ast.USub: _op.neg}

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _vars:
            return _vars[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _binops:
            return _binops[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _unops:
            return _unops[type(node.op)](_ev(node.operand))
        raise ValueError(f"Unsupported UI coord expression: {s!r}")

    return int(round(_ev(ast.parse(s, mode="eval"))))


def layer_needs_shadow(
    kind: str,
    entity_id: str,
    name: str,
    placement: Dict[str, Any],
    has_ground_y: bool,
) -> bool:
    """Matches worker_composite_layers.py:2227 — only players/GKs and balls with ground_y cast shadows."""
    kind_l = str(kind or "").strip().lower()
    if kind_l == "fullscreen":
        return False
    is_ball = (
        kind_l == "prop_bg"
        or "ball" in str(entity_id or "").lower()
        or "ball" in str(name or "").lower()
    )
    if is_ball:
        return bool(has_ground_y)
    if (
        placement.get("anchor") == "center"
        or str(name or "").lower().startswith("badge_")
        or float(placement.get("z_index", 0) or 0) >= 4000.0
    ):
        return False
    return any(k in kind_l for k in ("player", "shooter", "goalkeeper", "gk"))


def match_scorebug_overlay_index(ui_specs: List[Dict[str, Any]], drawtext_items: List[Dict[str, Any]]) -> Optional[int]:
    """Matches the scorebug base overlay via explicit metadata (`sub_type`) or drawtext geometry."""
    for idx, u in enumerate(ui_specs):
        sub = str(u.get("sub_type") or "").strip().lower()
        if sub in ("creator_scorebug_base", "scorebug_base", "scorebug"):
            return idx
    # Geometric fallback: find overlay enclosing the first drawtext center coordinate
    if drawtext_items:
        mx = re.match(r"^\s*([0-9.]+)", str(drawtext_items[0].get("x", "")))
        my = re.match(r"^\s*([0-9.]+)", str(drawtext_items[0].get("y", "")))
        if mx and my:
            cx, cy = float(mx.group(1)), float(my.group(1))
            for idx, u in enumerate(ui_specs):
                x0, y0 = float(u["x"]), float(u["y"])
                w, h = float(u.get("w", 0)), float(u.get("h", 0))
                if x0 <= cx <= x0 + w and y0 <= cy <= y0 + h:
                    return idx
    return None


def render_scorebug_text_variants(
    base_scorebug: TightSpriteFrame,
    sb_x: int,
    sb_y: int,
    drawtext_items: List[Dict[str, Any]],
    duration: float,
) -> Tuple[Dict[Tuple[int, bool], TightSpriteFrame], float]:
    """Pre-renders Pillow Bahnschrift clock/score text onto Tight-BBox scorebug variants."""
    bh, bw = base_scorebug.bgra_premul.shape[:2]
    font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get_font(path_str: str, size: int) -> ImageFont.FreeTypeFont:
        k = (path_str, size)
        if k not in font_cache:
            if path_str and os.path.exists(path_str):
                font_cache[k] = ImageFont.truetype(path_str, size)
            else:
                font_cache[k] = ImageFont.load_default()
        return font_cache[k]

    t_flip = 9999.0
    has_flip = False
    for dt in drawtext_items:
        m = re.search(r"gte\(t,\s*([0-9.]+)\)", str(dt.get("enable", "")))
        if m:
            t_flip = float(m.group(1))
            has_flip = True
            break

    clock_base = 0
    for dt in drawtext_items:
        if dt.get("sub_type") == "creator_clock":
            m = re.search(r"\((\d+)\+t\)", str(dt.get("text", "")))
            if m:
                clock_base = int(m.group(1))

    variants: Dict[Tuple[int, bool], TightSpriteFrame] = {}
    max_sec = int(math.ceil(duration)) + 1
    flip_states = (False, True) if has_flip else (False,)

    for sec in range(max_sec + 1):
        for after_goal in flip_states:
            txt_im = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
            draw = ImageDraw.Draw(txt_im)
            for dt in drawtext_items:
                en = str(dt.get("enable") or "")
                if "lt(t," in en and after_goal:
                    continue
                if "gte(t," in en and not after_goal:
                    continue
                sub = str(dt.get("sub_type") or "")
                if sub == "creator_clock":
                    tot_s = clock_base + sec
                    text = f"{tot_s // 60:02d}:{tot_s % 60:02d}"
                else:
                    text = str(dt.get("text", ""))
                fsize = int(float(dt.get("fontsize", 32)))
                font = get_font(str(dt.get("fontfile", "")), fsize)
                mx = re.match(r"^\s*([0-9.]+)", str(dt.get("x", "0")))
                my = re.match(r"^\s*([0-9.]+)", str(dt.get("y", "0")))
                cx = float(mx.group(1)) - (sb_x + base_scorebug.x0) if mx else 0.0
                cy = float(my.group(1)) - (sb_y + base_scorebug.y0) if my else 0.0
                color_s = str(dt.get("fontcolor", "white")).strip()
                if color_s.lower() == "white":
                    fill = (255, 255, 255, 255)
                elif color_s.startswith("#") and len(color_s) == 7:
                    fill = (int(color_s[1:3], 16), int(color_s[3:5], 16), int(color_s[5:7], 16), 255)
                else:
                    fill = (255, 255, 255, 255)
                if dt.get("shadowcolor"):
                    sx = int(float(dt.get("shadowx", 1)))
                    sy = int(float(dt.get("shadowy", 1)))
                    draw.text((cx + sx, cy + sy), text, font=font, fill=(0, 0, 0, 90), anchor="mm")
                draw.text((cx, cy), text, font=font, fill=fill, anchor="mm")

            txt_bgra = cv2.cvtColor(np.asarray(txt_im, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)
            a16 = txt_bgra[:, :, 3:4].astype(np.uint16)
            txt_bgra[:, :, :3] = ((txt_bgra[:, :, :3].astype(np.uint16) * (a16 + (a16 >> 7))) >> 8).astype(np.uint8)

            merged = base_scorebug.bgra_premul.copy()
            inv_a = 256 - a16 - (a16 >> 7)
            merged[:, :, :3] = cv2.add(((merged[:, :, :3].astype(np.uint16) * inv_a) >> 8).astype(np.uint8), txt_bgra[:, :, :3])
            merged[:, :, 3] = cv2.add(((merged[:, :, 3].astype(np.uint16) * inv_a[:, :, 0]) >> 8).astype(np.uint8), txt_bgra[:, :, 3])
            variants[(sec, after_goal)] = TightSpriteFrame(
                merged, base_scorebug.x0, base_scorebug.y0, base_scorebug.orig_w, base_scorebug.orig_h, is_empty=False
            )

    return variants, t_flip


def render_static_drawtext_sprite(
    dt: Dict[str, Any],
    out_w: int,
    out_h: int,
) -> Optional[Dict[str, Any]]:
    """Pre-renders a static FFmpeg drawtext UI element into a TightSpriteFrame with exact coordinates."""
    text = str(dt.get("text") or "")
    if not text or "%{eif" in text:
        return None
    fsize = max(8, int(round(float(dt.get("fontsize", 32) or 32))))
    font_path = str(dt.get("fontfile") or "")
    if font_path and os.path.exists(font_path):
        font = ImageFont.truetype(font_path, fsize)
    else:
        font = ImageFont.load_default()
    bbox = font.getbbox(text)
    tw = max(1, int(bbox[2] - bbox[0]))
    th = max(1, int(bbox[3] - bbox[1]))
    extra = {"text_w": float(tw), "tw": float(tw), "text_h": float(th), "th": float(th)}
    x = _eval_ui_coord(dt.get("x", 0), out_w, out_h, tw, th, extra_vars=extra)
    y = _eval_ui_coord(dt.get("y", 0), out_w, out_h, tw, th, extra_vars=extra)

    b_c, g_c, r_c, a_c = parse_drawbox_color(dt.get("fontcolor", "white"))
    fill_rgba = (r_c, g_c, b_c, int(round(a_c * 255)))

    pad = 4
    # FFmpeg drawtext y places the top of the ascender/em box at y (matching Pillow draw.text at (0, 0) + pad)
    cw = tw + 2 * pad + max(0, int(bbox[0]))
    ch = max(th, int(bbox[3])) + 2 * pad
    im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    if dt.get("shadowcolor"):
        sx = int(round(float(dt.get("shadowx", 1) or 1)))
        sy = int(round(float(dt.get("shadowy", 1) or 1)))
        try:
            sb, sg, sr, sa = parse_drawbox_color(dt["shadowcolor"])
            sh_rgba = (sr, sg, sb, int(round(sa * 255)))
        except Exception:
            sh_rgba = (0, 0, 0, 140)
        draw.text((pad - bbox[0] + sx, pad + sy), text, font=font, fill=sh_rgba)
    draw.text((pad - bbox[0], pad), text, font=font, fill=fill_rgba)
    bgra = cv2.cvtColor(np.asarray(im, dtype=np.uint8), cv2.COLOR_RGBA2BGRA)
    fr = crop_to_tight_premul(bgra, pad=1)
    if fr.is_empty:
        return None
    en_win = parse_ui_enable_window(dt.get("enable")) if dt.get("enable") is not None else None
    return {
        "frame": fr,
        "x": x - pad,
        "y": y - pad,
        "enable_win": en_win,
    }


def _resolve_background_plate(
    job: Dict[str, Any],
    paths: Dict[str, Any],
    wcl_mod: Any,
    world_w: int,
    world_h: int,
) -> Path:
    """Resolves the exact same static master plate as worker_composite_layers.py."""
    proj_root = Path(paths.get("project_root") or Path(__file__).resolve().parent.parent.parent)
    backgrounds_root = Path(paths.get("backgrounds_root") or (proj_root / "assets" / "backgrounds"))
    home_club = str(job.get("home_club") or "").strip()
    view_name = str(job.get("view") or "").strip().lower()
    goal_side = str(job.get("goal_side") or "home").strip().lower()

    if "side" in view_name:
        plate_view_id = f"side_view_{goal_side}"
    elif "front" in view_name:
        plate_view_id = "front_view"
    else:
        plate_view_id = view_name or "side_view_home"

    master_plate_path: Optional[Path] = None
    if bool(job.get("use_stadium_plate_cache", True)) and home_club:
        master_plate_path = wcl_mod.find_prebaked_club_stadium_asset(
            backgrounds_root=backgrounds_root,
            home_club=home_club,
            plate_view_id=plate_view_id,
            w=world_w,
            h=world_h,
            kind="png",
        )
        if master_plate_path is not None and "front" in plate_view_id:
            try:
                plate_cache_dir = wcl_mod.resolve_stadium_plate_cache_dir(paths)
                master_plate_path = wcl_mod._ensure_prebaked_front_ad_boards(
                    master_plate_path, plate_cache_dir, plate_view_id, home_club, paths, job, world_w, world_h
                )
            except Exception as exc:
                print(f"[Compositor-CV2] Warnung Front-Banden-Patch: {exc}", flush=True)

    if master_plate_path is not None and master_plate_path.is_file():
        return master_plate_path

    # Fallback to job['bg']['src']
    bg_cfg = job.get("bg") or {}
    bg_src = str(bg_cfg.get("src") or "").strip()
    if bg_src and os.path.isfile(bg_src):
        return Path(bg_src)
    raise FileNotFoundError(f"Background asset not found for view={plate_view_id}, club={home_club}")


def render_job_cv2(
    job: Dict[str, Any],
    ffmpeg_bin: str,
    paths: Dict[str, Any],
    wcl_mod: Any,
    workers: Optional[int] = None,
    out_mp4_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Renders `job` completely in-process via OpenCV+NumPy and 1-input FFmpeg h264_qsv pipe."""
    n_workers = get_cv2_worker_count() if workers is None else max(1, int(workers))
    fps = int(job["fps"])
    duration = float(job["duration_sec"])
    n_frames = max(1, int(round(duration * fps)))
    canvas = job["canvas"]
    world_w = int(canvas["w"]) + (int(canvas["w"]) % 2)
    world_h = int(canvas["h"]) + (int(canvas["h"]) % 2)
    cam = job["camera"]
    out_w = int(cam["w"]) + (int(cam["w"]) % 2)
    out_h = int(cam["h"]) + (int(cam["h"]) % 2)
    face_mode = str((paths or {}).get("face_mode") or job.get("face_mode") or "stylized")

    out_mp4 = Path(out_mp4_override or job["out_mp4"])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    proj_root = Path(paths.get("project_root") or Path(__file__).resolve().parent.parent.parent)
    pb_path = proj_root / "config" / "engine" / "action_playback.json"
    pb_cfg = json.loads(pb_path.read_text(encoding="utf-8")) if pb_path.is_file() else {}

    global_anchor = job.get("global_anchor") or {}
    if not global_anchor or "x" not in global_anchor or "y" not in global_anchor:
        pd_path = proj_root / "config" / "engine" / "player_defaults.json"
        if pd_path.is_file():
            global_anchor = json.loads(pd_path.read_text(encoding="utf-8")).get("anchor", {})
    anchor_x = float(global_anchor.get("x", 512.0))
    anchor_y = float(global_anchor.get("y", 755.0))

    shadow_def = job.get("shadow_defaults") or {}
    if not shadow_def:
        pd_path = proj_root / "config" / "engine" / "player_defaults.json"
        if pd_path.is_file():
            shadow_def = json.loads(pd_path.read_text(encoding="utf-8")).get("shadow", {})
    default_sh_squash = float(shadow_def.get("squash", 0.20))
    default_sh_yoff = float(shadow_def.get("y_offset", 0.0))

    # --- PHASE 1: SCHEDULE + TARGETED USED-FRAMES-ONLY LOAD ---
    t_load0 = time.perf_counter()

    bg_path = _resolve_background_plate(job, paths, wcl_mod, world_w, world_h)
    bg_img = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
    if bg_img is None:
        raise FileNotFoundError(f"Failed to read background plate: {bg_path}")
    if bg_img.shape[1] != world_w or bg_img.shape[0] != world_h:
        bg_img = cv2.resize(bg_img, (world_w, world_h), interpolation=cv2.INTER_LINEAR)

    # Layer ordering invariant matching worker_composite_layers.py (contact_shadow before players)
    raw_layers = list(job.get("layers") or [])
    needed_frames, layer_specs, missing_assets = _prepare_layer_specs(
        raw_layers,
        face_mode,
        pb_cfg,
        fps,
        duration,
        n_frames,
    )
    job["_render_missing_assets"] = missing_assets

    # Scene-derived goal post & net z thresholds (no rigid single-view magic numbers)
    _post_zs = [
        float(sp["z_index"])
        for sp in layer_specs
        if str(sp.get("name") or "").startswith(("bg_goal_frame_", "bg_goal_mask_"))
    ]
    goal_post_z: Optional[float] = min(_post_zs) if _post_zs else None
    _net_zs = [
        float(sp["z_index"])
        for sp in layer_specs
        if str(sp.get("name") or "").startswith("bg_net_")
    ]
    goal_net_z: Optional[float] = min(_net_zs) if _net_zs else None

    # UI overlays, drawbox & drawtext (preserving exact job['ui_elements'] Z-order)
    ui_specs: List[Dict[str, Any]] = []
    ui_render_items: List[Tuple[str, Any]] = []
    drawtext_items = [u for u in (job.get("ui_elements") or []) if u.get("type") == "drawtext"]
    raw_ui_elements = list(job.get("ui_elements") or [])
    for u in raw_ui_elements:
        u_type = u.get("type")
        if u_type == "drawbox":
            bx = _eval_ui_coord(u.get("x", 0), out_w, out_h, 0, 0)
            by = _eval_ui_coord(u.get("y", 0), out_w, out_h, 0, 0)
            bw = _eval_ui_coord(u.get("w", 0), out_w, out_h, 0, 0)
            bh = _eval_ui_coord(u.get("h", 0), out_w, out_h, 0, 0)
            cb, cg, cr, ca = parse_drawbox_color(u.get("color", "black@1.0"))
            en_win = parse_ui_enable_window(u.get("enable")) if u.get("enable") is not None else None
            ui_render_items.append(("drawbox", {
                "x": bx, "y": by, "w": bw, "h": bh,
                "bgr": (cb, cg, cr), "alpha": ca,
                "enable_win": en_win,
            }))
            continue
        if u_type == "drawtext":
            ui_render_items.append(("drawtext_raw", u))
            continue
        if u_type != "overlay":
            continue
        src = str(u["src"]).replace("\\", "/")
        is_seq = "%04d" in src
        st_num = int(u.get("start_number", 1))
        test_p = src.replace("%04d", f"{st_num:04d}") if is_seq else src
        if not os.path.exists(test_p):
            if os.path.exists(test_p + ".png"):
                src += ".png"
            else:
                continue
        uw = int(round(float(u.get("scale_w", 0))))
        uh = int(round(float(u.get("scale_h", 0))))
        r_to = (uw, uh) if (uw > 0 and uh > 0) else None
        ts_u = float(u.get("t_start", 0.0) or 0.0)
        te_u = float(u.get("t_end", duration) or duration)
        m = re.search(r"between\(t,([0-9.]+),([0-9.]+)\)", str(u.get("enable") or ""))
        if m:
            ts_u, te_u = float(m.group(1)), float(m.group(2))
        disk_u = _list_disk_frame_nums(src)
        if not disk_u:
            continue
        eof_action = str(u.get("eof_action", "repeat"))
        sched_u: Dict[int, int] = {}
        key = (src, is_seq, 0, r_to)
        for f_idx in range(n_frames):
            t = f_idx / float(fps)
            if t < ts_u - 1e-6 or t > te_u + 1e-6:
                continue
            k = max(0, int(math.floor((t - ts_u) * fps + 1e-4)))
            if k >= len(disk_u):
                if eof_action == "pass":
                    continue
                fn = disk_u[-1]
            else:
                fn = disk_u[k]
            sched_u[f_idx] = fn
            needed_frames[key].add(fn)
        ov_w, ov_h = uw, uh
        if (ov_w <= 0 or ov_h <= 0) and (
            isinstance(u.get("x"), str) or isinstance(u.get("y"), str)
        ):
            try:
                from PIL import Image as _PILImage
                with _PILImage.open(test_p) as _im_sz:
                    _iw, _ih = _im_sz.size
                if ov_w <= 0:
                    ov_w = _iw
                if ov_h <= 0:
                    ov_h = _ih
            except Exception:
                pass
        u_idx = len(ui_specs)
        ui_specs.append({
            "key": key,
            "src": src,
            "sub_type": str(u.get("sub_type") or ""),
            "x": _eval_ui_coord(u.get("x", 0), out_w, out_h, ov_w, ov_h),
            "y": _eval_ui_coord(u.get("y", 0), out_w, out_h, ov_w, ov_h),
            "w": uw,
            "h": uh,
            "t_start": ts_u,
            "t_end": te_u,
            "fade_in": float(u.get("fade_in_sec", 0.0) or 0.0),
            "fade_out": float(u.get("fade_out_sec", 0.0) or 0.0),
            "schedule": sched_u,
        })
        ui_render_items.append(("overlay", u_idx))

    sb_idx = match_scorebug_overlay_index(ui_specs, drawtext_items)
    resolved_ui_items: List[Tuple[str, Any]] = []
    for kind_u, payload_u in ui_render_items:
        if kind_u == "drawtext_raw":
            if sb_idx is not None:
                continue
            dt_sp = render_static_drawtext_sprite(payload_u, out_w, out_h)
            if dt_sp is not None:
                resolved_ui_items.append(("drawtext", dt_sp))
        else:
            resolved_ui_items.append((kind_u, payload_u))

    # Parallel decode & tight-BBox crop of ONLY needed frames
    load_tasks: List[Tuple[Tuple[str, bool, int, Optional[Tuple[int, int]]], int, Path]] = []
    for key, fnums in needed_frames.items():
        pat, is_seq, _, _ = key
        for fn in sorted(fnums):
            fp = Path(pat.replace("%04d", f"{fn:04d}")) if is_seq else Path(pat)
            if fp.is_file():
                load_tasks.append((key, fn, fp))

    def _load_one(task: Tuple[Tuple[str, bool, int, Optional[Tuple[int, int]]], int, Path]) -> Tuple[Tuple, int, TightSpriteFrame]:
        key, fn, fp = task
        _, _, pad, r_to = key
        bgra = _load_image_bgra(fp)
        if r_to is not None and (bgra.shape[1] != r_to[0] or bgra.shape[0] != r_to[1]):
            bgra = cv2.resize(bgra, r_to, interpolation=cv2.INTER_LINEAR)
        return key, fn, crop_to_tight_premul(bgra, pad=pad)

    frame_bank: Dict[Tuple, Dict[int, TightSpriteFrame]] = collections.defaultdict(dict)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 8)) as ex:
        for key, fn, fr in ex.map(_load_one, load_tasks):
            frame_bank[key][fn] = fr

    # Pre-render scorebug text variants using exact job drawtext metadata
    scorebug_variants: Dict[Tuple[int, bool], TightSpriteFrame] = {}
    t_goal_flip = 9999.0
    if sb_idx is not None and drawtext_items:
        sb_u = ui_specs[sb_idx]
        first_fr = next((fr for fr in frame_bank[sb_u["key"]].values() if not fr.is_empty), None)
        if first_fr is not None:
            scorebug_variants, t_goal_flip = render_scorebug_text_variants(
                first_fr, sb_u["x"], sb_u["y"], drawtext_items, duration
            )

    ram_bytes = int(bg_img.nbytes)
    loaded_count = 0
    for d in frame_bank.values():
        for fr in d.values():
            ram_bytes += int(fr.bgra_premul.nbytes)
            loaded_count += 1
    for fr in scorebug_variants.values():
        ram_bytes += int(fr.bgra_premul.nbytes)
    ram_mb = ram_bytes / (1024 * 1024)
    load_s = time.perf_counter() - t_load0

    active_by_frame: List[List[Tuple[Dict[str, Any], int]]] = [[] for _ in range(n_frames)]
    for sp in layer_specs:
        for f_idx, fn in sp["schedule"].items():
            active_by_frame[f_idx].append((sp, fn))

    # --- SINGLE-FRAME COMPOSITOR (Subpixel Camera Warp + Tight-ROI Blends) ---
    def render_frame(f_idx: int) -> Tuple[bytes, float, float, float, float]:
        t = f_idx / float(fps)
        tf0 = time.perf_counter()

        # 1. Subpixel camera ROI bounds
        t_bg0 = time.perf_counter()
        cx0, cy0, cw, ch, _ = wcl_mod._camera_viewport_at(cam, world_w, world_h, t)
        rx0 = max(0, int(math.floor(cx0)) - 1)
        ry0 = max(0, int(math.floor(cy0)) - 1)
        rx1 = min(world_w, int(math.ceil(cx0 + cw)) + 1)
        ry1 = min(world_h, int(math.ceil(cy0 + ch)) + 1)
        roi_w, roi_h = max(2, rx1 - rx0), max(2, ry1 - ry0)
        canvas_roi = bg_img[ry0:ry1, rx0:rx1].copy()
        t_bg_dt = time.perf_counter() - t_bg0

        t_actors_dt = 0.0
        t_hud_sh_net_dt = 0.0

        # 2. Composite active layers in z_index order
        in_net_ball_rois: List[Tuple[int, int, int, int]] = []
        for sp, fn in active_by_frame[f_idx]:
            fr = frame_bank[sp["key"]].get(fn)
            if fr is None or fr.is_empty:
                continue
            kind = sp["kind"]
            pl = sp["placement"]
            if kind == "fullscreen":
                tn0 = time.perf_counter()
                if str(sp.get("name") or "").startswith("bg_net_") and in_net_ball_rois:
                    _blend_net_preserving_in_net_balls(
                        canvas_roi,
                        fr.bgra_premul,
                        fr.x0 - rx0,
                        fr.y0 - ry0,
                        in_net_ball_rois,
                    )
                else:
                    _blend_premul_bgra(canvas_roi, fr.bgra_premul, fr.x0 - rx0, fr.y0 - ry0)
                t_hud_sh_net_dt += time.perf_counter() - tn0
                continue

            ta0 = time.perf_counter()
            pos_keys = sp["anim"].get("pos") or []
            if pos_keys:
                wx = _eval_keyframes(pos_keys, "x", t, float(pl.get("initial_pos_x", 0.0)))
                wy = _eval_keyframes(pos_keys, "y", t, float(pl.get("initial_pos_y", 0.0)))
                gy = _eval_keyframes(pos_keys, "ground_y", t, wy) if "ground_y" in pos_keys[0] else wy
            else:
                wx = float(pl.get("initial_pos_x", 0.0))
                wy = float(pl.get("initial_pos_y", 0.0))
                gy = wy

            sc_mul = float(pl.get("scale_mul", 1.0))
            sfy = pl.get("scale_from_y")
            if sfy and pl.get("use_projection_scale", True):
                u_y = (gy - float(sfy["y_far"])) / max(1e-6, float(sfy["y_near"]) - float(sfy["y_far"]))
                scale = sc_mul * (float(sfy["scale_far"]) + (float(sfy["scale_near"]) - float(sfy["scale_far"])) * u_y)
            else:
                scale = sc_mul
            if scale <= 1e-4:
                continue

            fh, fw = fr.bgra_premul.shape[:2]
            tw = max(1, int(round(fw * scale)))
            th = max(1, int(round(fh * scale)))
            is_ball = (kind == "prop_bg") or ("ball" in sp["entity_id"].lower()) or ("ball" in sp["name"].lower())
            if is_ball or pl.get("anchor") == "center":
                dx_w = wx - (fr.orig_w * 0.5 - fr.x0) * scale
                dy_w = wy - (fr.orig_h * 0.5 - fr.y0) * scale
            else:
                x0_eff = (fr.orig_w - (fr.x0 + fw)) if sp["flip_x"] else fr.x0
                dx_w = wx - (anchor_x - x0_eff) * scale
                dy_w = wy - (anchor_y - fr.y0) * scale

            dx_r = int(round(dx_w)) - rx0
            dy_r = int(round(dy_w)) - ry0
            if dx_r + tw < -40 or dx_r > roi_w + 40 or dy_r + th < -40 or dy_r > roi_h + 80:
                continue

            sprite = cv2.resize(fr.bgra_premul, (tw, th), interpolation=cv2.INTER_LINEAR)
            if sp["flip_x"]:
                sprite = cv2.flip(sprite, 1)
            rot_keys = sp["anim"].get("rot") or []
            if rot_keys:
                deg = _eval_keyframes(rot_keys, "r", t, 0.0)
                if abs(deg) > 0.5:
                    M_rot = cv2.getRotationMatrix2D((tw * 0.5, th * 0.5), -deg, 1.0)
                    sprite = cv2.warpAffine(
                        sprite, M_rot, (tw, th),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
                    )
            t_actors_dt += time.perf_counter() - ta0

            # Tight-ROI Shadow (players/GKs and balls with ground_y only — never badges/center UI
            # and never a dark contact-shadow oval on the goal net when the ball is in_net)
            tsh0 = time.perf_counter()
            has_gy = bool(pos_keys and "ground_y" in pos_keys[0])
            if layer_needs_shadow(kind, sp["entity_id"], sp["name"], pl, has_gy):
                if is_ball:
                    if not _should_suppress_ball_shadow(float(sp["z_index"]), pl, goal_post_z):
                        sh_sq = float(pl.get("shadow_squash", 0.38))
                        sh_h = max(2, int(round(th * sh_sq)))
                        sh_x = int(round(wx - tw * 0.5)) - rx0
                        sh_y = int(round(gy - sh_h * 0.5)) - ry0
                        if sh_x + tw > 0 and sh_x < roi_w and sh_y + sh_h > 0 and sh_y < roi_h:
                            sh_a = cv2.resize(sprite[:, :, 3], (tw, sh_h), interpolation=cv2.INTER_LINEAR)
                            _blend_shadow_from_alpha(canvas_roi, sh_a, sh_x, sh_y, 0.45)
                else:
                    sh_sq = float(pl.get("shadow_squash", default_sh_squash))
                    sh_yoff = float(pl.get("shadow_y_offset", default_sh_yoff))
                    sh_h = max(2, int(round(th * sh_sq)))
                    sh_y = int(round(gy - (anchor_y - fr.y0) * scale * sh_sq + sh_yoff * scale)) - ry0
                    if dx_r + tw > 0 and dx_r < roi_w and sh_y + sh_h > 0 and sh_y < roi_h:
                        sh_a = cv2.resize(sprite[:, :, 3], (tw, sh_h), interpolation=cv2.INTER_LINEAR)
                        _blend_shadow_from_alpha(canvas_roi, sh_a, dx_r, sh_y, 0.45)
            t_hud_sh_net_dt += time.perf_counter() - tsh0

            ta1 = time.perf_counter()
            _blend_premul_bgra(canvas_roi, sprite, dx_r, dy_r)
            if is_ball and goal_net_z is not None and float(sp["z_index"]) < goal_net_z:
                in_net_ball_rois.append((dx_r - 4, dy_r - 4, dx_r + tw + 4, dy_r + th + 4))
            t_actors_dt += time.perf_counter() - ta1

        # 3. Exact subpixel camera crop + upscale to (out_w, out_h) via warpAffine
        t_up0 = time.perf_counter()
        sx = out_w / max(1e-6, cw)
        sy = out_h / max(1e-6, ch)
        tx = -(cx0 - rx0) * sx
        ty = -(cy0 - ry0) * sy
        M_cam = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
        out_frame = cv2.warpAffine(canvas_roi, M_cam, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        t_bg_dt += time.perf_counter() - t_up0

        # 4. Tight-ROI HUD elements in exact job['ui_elements'] Z-order
        thud0 = time.perf_counter()
        for kind_u, payload_u in resolved_ui_items:
            if kind_u == "drawbox":
                if is_ui_enable_active(payload_u["enable_win"], t):
                    blend_drawbox_bgr(
                        out_frame,
                        payload_u["x"],
                        payload_u["y"],
                        payload_u["w"],
                        payload_u["h"],
                        payload_u["bgr"],
                        payload_u["alpha"],
                    )
            elif kind_u == "drawtext":
                if is_ui_enable_active(payload_u["enable_win"], t):
                    fr_dt = payload_u["frame"]
                    _blend_premul_bgra(out_frame, fr_dt.bgra_premul, payload_u["x"] + fr_dt.x0, payload_u["y"] + fr_dt.y0)
            elif kind_u == "overlay":
                u_idx = payload_u
                u = ui_specs[u_idx]
                fn_u = u["schedule"].get(f_idx)
                if fn_u is None:
                    continue
                if u_idx == sb_idx and scorebug_variants:
                    after_g = (t >= t_goal_flip) if (int(math.floor(t)), True) in scorebug_variants else False
                    fr_u = scorebug_variants.get((int(math.floor(t)), after_g))
                else:
                    fr_u = frame_bank[u["key"]].get(fn_u)
                if fr_u is None or fr_u.is_empty:
                    continue
                a_mul = 1.0
                if u["fade_in"] > 0.005 and (t - u["t_start"]) < u["fade_in"]:
                    a_mul = max(0.0, min(1.0, (t - u["t_start"]) / u["fade_in"]))
                if u["fade_out"] > 0.005 and (u["t_end"] - t) < u["fade_out"]:
                    a_mul = min(a_mul, max(0.0, (u["t_end"] - t) / u["fade_out"]))
                _blend_premul_bgra(out_frame, fr_u.bgra_premul, u["x"] + fr_u.x0, u["y"] + fr_u.y0, alpha_mul=a_mul)
        t_hud_sh_net_dt += time.perf_counter() - thud0

        t_frame_total = time.perf_counter() - tf0
        return out_frame.tobytes(), t_bg_dt, t_actors_dt, t_hud_sh_net_dt, t_frame_total

    # --- PHASE 2 & 3: SINGLE-PASS FFMPEG QSV PIPE + AUDIO MIX ---
    ff_cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(fps),
        "-i", "-",
    ]
    cc_enabled = bool((job.get("celebration_closeup") or {}).get("enabled"))
    audio_cues = job.get("audio") or []
    audio_mix = job.get("audio_mix") or {}
    # When celebration_closeup is enabled, Part 1 is rendered without inline audio so the
    # post-pass (wipe + Act 2 closeup) runs first, followed by continuous audio mux (1:1 FFmpeg parity).
    use_audio = bool((not cc_enabled) and audio_cues and audio_mix.get("filter_complex"))
    if use_audio:
        for cue in audio_cues:
            src_a = str(cue.get("src", ""))
            if cue.get("loop"):
                ff_cmd += ["-stream_loop", "-1", "-i", src_a]
            else:
                ff_cmd += ["-i", src_a]
        ff_cmd += ["-filter_complex", str(audio_mix["filter_complex"]), "-map", "0:v", "-map", "[_aout]"]
        ff_cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        ff_cmd += ["-map", "0:v"]

    ff_cmd += [
        "-c:v", "h264_qsv", "-global_quality", "23", "-preset", "faster",
        "-pix_fmt", "nv12", "-colorspace", "bt470bg", "-color_range", "tv",
        str(out_mp4),
    ]
    if out_mp4.exists():
        out_mp4.unlink()

    t_warm0 = time.perf_counter()
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    bg_acc = actors_acc = hud_acc = frame_cpu_acc = write_acc = wait_acc = 0.0

    if n_workers <= 1:
        for f_idx in range(n_frames):
            twait0 = time.perf_counter()
            raw_bytes, d_bg, d_act, d_hud, d_tot = render_frame(f_idx)
            wait_acc += time.perf_counter() - twait0
            bg_acc += d_bg
            actors_acc += d_act
            hud_acc += d_hud
            frame_cpu_acc += d_tot
            tw0 = time.perf_counter()
            proc.stdin.write(raw_bytes)
            write_acc += time.perf_counter() - tw0
    else:
        max_inflight = n_workers * 2
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            q: collections.deque = collections.deque()
            next_submit = 0
            while next_submit < min(n_frames, max_inflight):
                q.append(ex.submit(render_frame, next_submit))
                next_submit += 1
            while q:
                twait0 = time.perf_counter()
                fut = q.popleft()
                raw_bytes, d_bg, d_act, d_hud, d_tot = fut.result()
                wait_acc += time.perf_counter() - twait0
                bg_acc += d_bg
                actors_acc += d_act
                hud_acc += d_hud
                frame_cpu_acc += d_tot
                if next_submit < n_frames:
                    q.append(ex.submit(render_frame, next_submit))
                    next_submit += 1
                tw0 = time.perf_counter()
                proc.stdin.write(raw_bytes)
                write_acc += time.perf_counter() - tw0

    t_flush0 = time.perf_counter()
    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    qsv_flush_s = time.perf_counter() - t_flush0
    warm_total_s = time.perf_counter() - t_warm0
    if rc != 0:
        raise RuntimeError(f"FFmpeg cv2-pipe failed ({rc}): {stderr_out}")

    postpass_s = 0.0
    audio_s = 0.0
    if cc_enabled:
        t_pp0 = time.perf_counter()
        from engine.pipeline.core.celebration_closeup import apply_celebration_closeup_postpass
        apply_celebration_closeup_postpass(
            ffmpeg_cmd=ffmpeg_bin,
            part1_mp4_path=str(out_mp4),
            job=job,
            paths=paths,
        )
        postpass_s = time.perf_counter() - t_pp0
        if audio_cues:
            t_aud0 = time.perf_counter()
            wcl_mod.mix_audio_into_video(
                ffmpeg_cmd=ffmpeg_bin,
                video_path=str(out_mp4),
                audio_entries=audio_cues,
                out_path=str(out_mp4),
                fallback_duration_sec=float(job.get("duration_sec") or 0.0) or None,
            )
            audio_s = time.perf_counter() - t_aud0
            use_audio = True

    # Residual loop/popen overhead so sub-timings sum to 100.0% of warm_total_s
    loop_overhead_s = max(0.0, warm_total_s - (wait_acc + write_acc + qsv_flush_s))
    cold_total_s = load_s + warm_total_s + postpass_s + audio_s

    stage_timings: Dict[str, float] = {
        "decode": round(load_s, 3),
        "blend": round(wait_acc, 3),
        "encode": round(write_acc + qsv_flush_s, 3),
    }
    if postpass_s > 0.0:
        stage_timings["postpass"] = round(postpass_s, 3)
    if audio_s > 0.0:
        stage_timings["audio"] = round(audio_s, 3)

    metrics = {
        "backend": "cv2",
        "encoder_used": "h264_qsv",
        "workers": n_workers,
        "out_mp4": str(out_mp4),
        "frames": n_frames,
        "loaded_frames": loaded_count,
        "ram_mb": round(ram_mb, 2),
        "load_s": round(load_s, 3),
        "warm_total_s": round(warm_total_s, 3),
        "postpass_s": round(postpass_s, 3),
        "audio_s": round(audio_s, 3),
        "cold_total_s": round(cold_total_s, 3),
        "stage_timings": stage_timings,
        "warm_ms_per_frame": round(warm_total_s * 1000.0 / n_frames, 2),
        "scorebug_matched": sb_idx is not None,
        "with_audio": use_audio,
        "wallclock_breakdown_s": {
            "composite_wait_s": round(wait_acc, 3),
            "pipe_write_s": round(write_acc, 3),
            "qsv_flush_audio_s": round(qsv_flush_s, 3),
            "loop_overhead_s": round(loop_overhead_s, 3),
            "sum_warm_s": round(wait_acc + write_acc + qsv_flush_s + loop_overhead_s, 3),
        },
        "cpu_sub_timing_ms_per_frame": {
            "bg_crop_upscale": round(bg_acc * 1000.0 / n_frames, 2),
            "actors_resize_blend": round(actors_acc * 1000.0 / n_frames, 2),
            "hud_shadow_net": round(hud_acc * 1000.0 / n_frames, 2),
            "frame_other": round(max(0.0, frame_cpu_acc - (bg_acc + actors_acc + hud_acc)) * 1000.0 / n_frames, 2),
            "pipe_write": round(write_acc * 1000.0 / n_frames, 2),
            "qsv_flush_audio": round(qsv_flush_s * 1000.0 / n_frames, 2),
        },
        "out_size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        "compositor_status": "DEGRADED" if missing_assets else "OK",
        "missing_assets": list(missing_assets),
    }
    print(
        f"[Compositor-CV2] Fertig ({n_workers}T): load={metrics['load_s']}s, "
        f"warm={metrics['warm_total_s']}s ({metrics['warm_ms_per_frame']}ms/f), "
        f"postpass={round(postpass_s, 3)}s, cold={metrics['cold_total_s']}s, "
        f"RAM={metrics['ram_mb']}MB, audio={use_audio}, scorebug_text={sb_idx is not None}",
        flush=True,
    )
    print(
        f"[Compositor-CV2] Timing: decode={metrics['load_s']}s | "
        f"blend={round(wait_acc, 3)}s | encode={round(write_acc + qsv_flush_s, 3)}s | postpass={round(postpass_s, 3)}s",
        flush=True,
    )
    return metrics
