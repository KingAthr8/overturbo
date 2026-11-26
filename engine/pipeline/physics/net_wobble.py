"""
net_wobble.py - Physical 2.5D Mesh-Warp Simulation & Sequence Generator for Goal Net Wobble.

Generates realistic soccer goal net deformation sequences for the 6 target zones:
  - top_right
  - top_left
  - bottom_right
  - bottom_left
  - middle_high
  - middle

Features:
  - "Das weitere Netz" (deep/wide net model): natural pocket bulging, tension cord puckering,
    realistic wave ripple propagation across the mesh, and harmonic damped decay.
  - Subpixel boundary clamping: zero displacement at posts and crossbar to prevent
    any distortion or edge tearing against the rigid goal frame.
  - Can be used as a standalone generator script or imported by the pipeline.
"""

import math
from pathlib import Path
from typing import Dict, Tuple, Optional
import cv2
import numpy as np


# Bounding box of the goal net in the 2560x1440 front_view canvas
DEFAULT_CROP_BOX = (1060, 520, 1500, 715)  # (x1, y1, x2, y2)

# Goal frame anchors in 2560x1440 canvas
LEFT_POST_X = 1090.5
RIGHT_POST_X = 1468.0
CROSSBAR_Y = 547.5
GROUND_LINE_Y = 705.5

# 6 Canonical Target Zones with impact coordinates and directional bias
NET_ZONES: Dict[str, Dict] = {
    "top_right": {
        "x": 1438.0,
        "y": 572.0,
        "pocket_dx": 8.0,
        "pocket_dy": -6.0,
        "sigma_x": 42.0,
        "sigma_y": 28.0,
        "wave_amp": 4.5,
        "desc": "Rechts oben im Winkel / Kreuz"
    },
    "top_left": {
        "x": 1120.0,
        "y": 572.0,
        "pocket_dx": -8.0,
        "pocket_dy": -6.0,
        "sigma_x": 42.0,
        "sigma_y": 28.0,
        "wave_amp": 4.5,
        "desc": "Links oben im Winkel / Kreuz"
    },
    "bottom_right": {
        "x": 1438.0,
        "y": 686.0,
        "pocket_dx": 7.0,
        "pocket_dy": -3.5,
        "sigma_x": 44.0,
        "sigma_y": 26.0,
        "wave_amp": 3.8,
        "desc": "Rechts unten am Boden"
    },
    "bottom_left": {
        "x": 1120.0,
        "y": 686.0,
        "pocket_dx": -7.0,
        "pocket_dy": -3.5,
        "sigma_x": 44.0,
        "sigma_y": 26.0,
        "wave_amp": 3.8,
        "desc": "Links unten am Boden"
    },
    "middle_high": {
        "x": 1279.0,
        "y": 572.0,
        "pocket_dx": 0.0,
        "pocket_dy": -7.0,
        "sigma_x": 48.0,
        "sigma_y": 28.0,
        "wave_amp": 4.2,
        "desc": "Zentral hoch unter die Latte"
    },
    "middle": {
        "x": 1279.0,
        "y": 635.0,
        "pocket_dx": 0.0,
        "pocket_dy": -5.0,
        "sigma_x": 48.0,
        "sigma_y": 30.0,
        "wave_amp": 4.0,
        "desc": "Netzmitte / Rückwand zentral"
    }
}

DEFAULT_CROP_BOX_SIDE_HOME = (260, 670, 460, 920)
DEFAULT_CROP_BOX_SIDE_AWAY = (2100, 670, 2300, 920)

NET_ZONES_SIDE_HOME: Dict[str, Dict] = {
    "top_left":     {"x": 355.0, "y": 750.0, "pocket_dx": -30.0, "pocket_dy": -4.0, "sigma_x": 35.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Home Near Corner High"},
    "top_right":    {"x": 415.0, "y": 705.0, "pocket_dx": -30.0, "pocket_dy": -4.0, "sigma_x": 35.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Home Far Corner High"},
    "bottom_left":  {"x": 345.0, "y": 885.0, "pocket_dx": -30.0, "pocket_dy":  2.0, "sigma_x": 35.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Home Near Corner Low"},
    "bottom_right": {"x": 415.0, "y": 820.0, "pocket_dx": -30.0, "pocket_dy":  2.0, "sigma_x": 35.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Home Far Corner Low"},
    "middle_high":  {"x": 375.0, "y": 720.0, "pocket_dx": -30.0, "pocket_dy": -5.0, "sigma_x": 38.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Home Center Under Crossbar"},
    "middle":       {"x": 360.0, "y": 855.0, "pocket_dx": -30.0, "pocket_dy":  0.0, "sigma_x": 38.0, "sigma_y": 28.0, "wave_amp": 8.0, "desc": "Home Center Net"},
}

NET_ZONES_SIDE_AWAY: Dict[str, Dict] = {
    "top_left":     {"x": 2144.0, "y": 705.0, "pocket_dx": 30.0, "pocket_dy": -4.0, "sigma_x": 35.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Away Far Corner High"},
    "top_right":    {"x": 2204.0, "y": 750.0, "pocket_dx": 30.0, "pocket_dy": -4.0, "sigma_x": 35.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Away Near Corner High"},
    "bottom_left":  {"x": 2144.0, "y": 820.0, "pocket_dx": 30.0, "pocket_dy":  2.0, "sigma_x": 35.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Away Far Corner Low"},
    "bottom_right": {"x": 2214.0, "y": 885.0, "pocket_dx": 30.0, "pocket_dy":  2.0, "sigma_x": 35.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Away Near Corner Low"},
    "middle_high":  {"x": 2184.0, "y": 720.0, "pocket_dx": 30.0, "pocket_dy": -5.0, "sigma_x": 38.0, "sigma_y": 25.0, "wave_amp": 8.0, "desc": "Away Center Under Crossbar"},
    "middle":       {"x": 2199.0, "y": 855.0, "pocket_dx": 30.0, "pocket_dy":  0.0, "sigma_x": 38.0, "sigma_y": 28.0, "wave_amp": 8.0, "desc": "Away Center Net"},
}


def get_net_wobble_zone(target_name: str) -> str:
    """SSOT helper: maps any playbook target string to one of the 6 net wobble zones."""
    t = str(target_name).lower()
    if "left" in t:
        if any(k in t for k in ("corner", "high", "top", "oben", "crossbar", "winkel")):
            return "top_left"
        return "bottom_left"
    elif "right" in t:
        if any(k in t for k in ("corner", "high", "top", "oben", "crossbar", "winkel")):
            return "top_right"
        return "bottom_right"
    else:  # middle / center
        if any(k in t for k in ("high", "top", "oben", "crossbar", "corner")):
            return "middle_high"
        return "middle"


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Cubic hermite smoothstep."""
    t = np.clip((x - edge0) / max(1e-5, (edge1 - edge0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_boundary_clamping_mask(
    crop_w: int,
    crop_h: int,
    crop_x1: int,
    crop_y1: int,
    ramp_px: float = 6.0
) -> np.ndarray:
    """Builds a 2D clamp mask where frame boundaries (posts, crossbar, baseline) are 0.0

    and interior is 1.0. This guarantees zero distortion on goal posts and crossbar.
    """
    grid_y, grid_x = np.mgrid[0:crop_h, 0:crop_w].astype(np.float32)

    dist_left = grid_x - (LEFT_POST_X - crop_x1)
    dist_right = (RIGHT_POST_X - crop_x1) - grid_x
    dist_top = grid_y - (CROSSBAR_Y - crop_y1 - 4.0)
    dist_bottom = (GROUND_LINE_Y - crop_y1) - grid_y

    mask = (
        smoothstep(0.0, ramp_px, dist_left) *
        smoothstep(0.0, ramp_px, dist_right) *
        smoothstep(0.0, ramp_px, dist_top) *
        smoothstep(0.0, ramp_px, dist_bottom)
    ).astype(np.float32)

    return mask


def generate_zone_sequence(
    net_crop: np.ndarray,
    crop_x1: int,
    crop_y1: int,
    zone_cfg: dict,
    fps: int = 30,
    duration_sec: float = 1.0,
    clamp_mask: Optional[np.ndarray] = None
) -> list[np.ndarray]:
    """Generates an animated sequence of net deformation frames for a specific impact zone."""
    crop_h, crop_w, _ = net_crop.shape

    if clamp_mask is None:
        clamp_mask = build_boundary_clamping_mask(crop_w, crop_h, crop_x1, crop_y1)

    grid_y, grid_x = np.mgrid[0:crop_h, 0:crop_w].astype(np.float32)

    ix = float(zone_cfg["x"]) - crop_x1
    iy = float(zone_cfg["y"]) - crop_y1

    dx = grid_x - ix
    dy = grid_y - iy
    # Perspective distance: vertical distance is scaled by 1.3 for 2.5D pitch depth
    dist_r = np.sqrt(dx**2 + (dy * 1.3)**2)

    # Ball dome envelope (parabolic dome with smooth exponential taper)
    sigma_x = float(zone_cfg.get("sigma_x", 38.0))
    sigma_y = float(zone_cfg.get("sigma_y", 26.0))
    dome = np.maximum(0.0, 1.0 - (dist_r / 50.0)**2)**2.0
    gauss_surround = np.exp(-0.5 * ((dx / sigma_x)**2 + ((dy * 1.3) / sigma_y)**2))
    pocket_weight = (dome * 0.7 + gauss_surround * 0.3).astype(np.float32)

    pocket_dx = float(zone_cfg.get("pocket_dx", 0.0))
    pocket_dy = float(zone_cfg.get("pocket_dy", -5.0))
    wave_amp = float(zone_cfg.get("wave_amp", 4.0))

    angle = np.arctan2(dy * 1.3, dx)
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)

    num_frames = int(round(fps * duration_sec))
    frames = []

    for f in range(num_frames):
        tau = f / float(fps)

        # Primary pocket envelope:
        # Apex reached at ~0.12s, then elastic recoil and harmonic damped decay
        t_apex = 0.12
        if tau < t_apex:
            env_pocket = (tau / t_apex) ** 1.3
        else:
            t_decay = tau - t_apex
            # Softer, deeper net oscillation (3.8 Hz frequency, damping 3.2)
            env_pocket = math.exp(-t_decay * 3.2) * math.cos(t_decay * 2.0 * math.pi * 3.8)

        disp_x_p = pocket_dx * env_pocket * pocket_weight
        disp_y_p = pocket_dy * env_pocket * pocket_weight

        # Wave ripple propagation outward:
        t_wave_start = 0.04
        if tau > t_wave_start:
            t_w = tau - t_wave_start
            decay_w = math.exp(-t_w * 3.0)
            spatial_w = np.exp(-dist_r / 85.0)
            # Ripple phase: wave speed ~160 px/s, freq ~4.5 Hz
            phase = (dist_r / 22.0) - (t_w * 2.0 * math.pi * 4.5)
            w_val = np.sin(phase) * decay_w * spatial_w * wave_amp

            disp_x_w = cos_angle * w_val
            disp_y_w = sin_angle * w_val * 0.7
        else:
            disp_x_w = 0.0
            disp_y_w = 0.0

        total_disp_x = (disp_x_p + disp_x_w) * clamp_mask
        total_disp_y = (disp_y_p + disp_y_w) * clamp_mask

        # Inverse mapping for cv2.remap
        map_x = grid_x - total_disp_x
        map_y = grid_y - total_disp_y

        warped = cv2.remap(
            net_crop,
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0)
        )
        frames.append(warped)

    return frames


def generate_all_net_sequences(
    assets_root: Optional[Path] = None,
    output_base_dir: Optional[Path] = None,
    fps: int = 30,
    duration_sec: float = 1.0,
    full_frame: bool = True
) -> Dict[str, Path]:
    """Generates all 6 target zone sequences and writes them to disk.

    If full_frame is True, saves each frame as 2560x1440 RGBA so it drops
    directly into any fullscreen layer pipeline.
    """
    if assets_root is None:
        assets_root = Path("assets")
    if output_base_dir is None:
        output_base_dir = assets_root / "backgrounds" / "front_view" / "net_wobble"

    net_path = assets_root / "backgrounds" / "front_view" / "net.png"
    if not net_path.exists():
        raise FileNotFoundError(f"net.png not found at {net_path}")

    net_full = cv2.imread(str(net_path), cv2.IMREAD_UNCHANGED)
    assert net_full is not None, f"Failed to read {net_path}"

    x1, y1, x2, y2 = DEFAULT_CROP_BOX
    net_crop = net_full[y1:y2, x1:x2].copy()
    crop_h, crop_w, _ = net_crop.shape

    clamp_mask = build_boundary_clamping_mask(crop_w, crop_h, x1, y1)

    result_dirs = {}
    print(f"[NET WOBBLE] Starting sequence generation for 6 zones (fps={fps}, dur={duration_sec}s)...")

    for zone_name, zone_cfg in NET_ZONES.items():
        zone_dir = output_base_dir / zone_name
        zone_dir.mkdir(parents=True, exist_ok=True)
        print(f"  -> Generating '{zone_name}' ({zone_cfg['desc']})...")

        frames = generate_zone_sequence(
            net_crop=net_crop,
            crop_x1=x1,
            crop_y1=y1,
            zone_cfg=zone_cfg,
            fps=fps,
            duration_sec=duration_sec,
            clamp_mask=clamp_mask
        )

        for idx, warped_crop in enumerate(frames):
            frame_filename = zone_dir / f"{idx:04d}.png"
            if full_frame:
                frame_full = np.zeros_like(net_full)
                frame_full[y1:y2, x1:x2] = warped_crop
                cv2.imwrite(str(frame_filename), frame_full)
            else:
                cv2.imwrite(str(frame_filename), warped_crop)

        result_dirs[zone_name] = zone_dir
        print(f"     Saved {len(frames)} frames to {zone_dir}")

    print("[NET WOBBLE] All 6 sequences generated successfully!")
    return result_dirs


def build_clamping_mask_side_home(crop_w: int, crop_h: int, ramp_px: float = 6.0) -> np.ndarray:
    """Zero displacement along the front posts/line (right side of crop) and outer edges.
    Near post is at x=115 for y >= 155; crossbar slopes up to x=192 at y <= 70.
    Rear net mesh on the left remains unclamped to allow natural backward bulging.
    """
    grid_y, grid_x = np.mgrid[0:crop_h, 0:crop_w].astype(np.float32)
    t_y = np.clip((grid_y - 70.0) / (155.0 - 70.0), 0.0, 1.0)
    right_bound = 188.0 * (1.0 - t_y) + 111.0 * t_y

    dist_right = right_bound - grid_x
    dist_top = grid_y - 10.0
    dist_bottom = (crop_h - 14.0) - grid_y
    mask = (
        smoothstep(0.0, ramp_px, dist_right) *
        smoothstep(0.0, ramp_px, dist_top) *
        smoothstep(0.0, ramp_px, dist_bottom)
    ).astype(np.float32)
    return mask


def build_clamping_mask_side_away(crop_w: int, crop_h: int, ramp_px: float = 6.0) -> np.ndarray:
    """Zero displacement along the front posts/line (left side of crop) and outer edges.
    Near post is at x=85 for y >= 155; crossbar slopes down to x=8 at y <= 70.
    Rear net mesh on the right remains unclamped to allow natural backward bulging.
    """
    grid_y, grid_x = np.mgrid[0:crop_h, 0:crop_w].astype(np.float32)
    t_y = np.clip((grid_y - 70.0) / (155.0 - 70.0), 0.0, 1.0)
    left_bound = 12.0 * (1.0 - t_y) + 89.0 * t_y

    dist_left = grid_x - left_bound
    dist_top = grid_y - 10.0
    dist_bottom = (crop_h - 14.0) - grid_y
    mask = (
        smoothstep(0.0, ramp_px, dist_left) *
        smoothstep(0.0, ramp_px, dist_top) *
        smoothstep(0.0, ramp_px, dist_bottom)
    ).astype(np.float32)
    return mask


def generate_all_side_view_net_sequences(
    assets_root: Optional[Path] = None,
    output_base_dir: Optional[Path] = None,
    fps: int = 30,
    duration_sec: float = 1.0,
) -> Dict[str, Path]:
    """Generates all 12 target zone sequences (6 home, 6 away) for side_view and writes them to disk."""
    if assets_root is None:
        assets_root = Path("assets")
    if output_base_dir is None:
        output_base_dir = assets_root / "backgrounds" / "side_view" / "net_wobble"

    home_net_path = assets_root / "backgrounds" / "side_view" / "home_side" / "net_home_side.png"
    if not home_net_path.exists():
        home_net_path = assets_root / "backgrounds" / "side_view" / "net.png"
    if not home_net_path.exists():
        raise FileNotFoundError(f"side_view home net image not found at {home_net_path}")

    away_net_path = assets_root / "backgrounds" / "side_view" / "away_side" / "net_away_side.png"
    if not away_net_path.exists():
        away_net_path = assets_root / "backgrounds" / "side_view" / "net.png"
    if not away_net_path.exists():
        raise FileNotFoundError(f"side_view away net image not found at {away_net_path}")

    net_home_full = cv2.imread(str(home_net_path), cv2.IMREAD_UNCHANGED)
    assert net_home_full is not None, f"Failed to read {home_net_path}"

    net_away_full = cv2.imread(str(away_net_path), cv2.IMREAD_UNCHANGED)
    assert net_away_full is not None, f"Failed to read {away_net_path}"

    result_dirs = {}
    print(f"[NET WOBBLE SIDE_VIEW] Starting generation for Home & Away goals (fps={fps}, dur={duration_sec}s)...")

    # 1. Home Goal (Left)
    hx1, hy1, hx2, hy2 = DEFAULT_CROP_BOX_SIDE_HOME
    h_crop = net_home_full[hy1:hy2, hx1:hx2].copy()
    h_h, h_w, _ = h_crop.shape
    h_clamp = build_clamping_mask_side_home(h_w, h_h)

    for zone_name, zone_cfg in NET_ZONES_SIDE_HOME.items():
        z_dir = output_base_dir / f"home_{zone_name}"
        z_dir.mkdir(parents=True, exist_ok=True)
        frames = generate_zone_sequence(
            net_crop=h_crop,
            crop_x1=hx1,
            crop_y1=hy1,
            zone_cfg=zone_cfg,
            fps=fps,
            duration_sec=duration_sec,
            clamp_mask=h_clamp
        )
        for idx, warped_crop in enumerate(frames):
            frame_filename = z_dir / f"{idx:04d}.png"
            frame_full = net_home_full.copy()
            frame_full[hy1:hy2, hx1:hx2] = warped_crop
            cv2.imwrite(str(frame_filename), frame_full)
        result_dirs[f"home_{zone_name}"] = z_dir

    # 2. Away Goal (Right)
    ax1, ay1, ax2, ay2 = DEFAULT_CROP_BOX_SIDE_AWAY
    a_crop = net_away_full[ay1:ay2, ax1:ax2].copy()
    a_h, a_w, _ = a_crop.shape
    a_clamp = build_clamping_mask_side_away(a_w, a_h)

    for zone_name, zone_cfg in NET_ZONES_SIDE_AWAY.items():
        z_dir = output_base_dir / f"away_{zone_name}"
        z_dir.mkdir(parents=True, exist_ok=True)
        frames = generate_zone_sequence(
            net_crop=a_crop,
            crop_x1=ax1,
            crop_y1=ay1,
            zone_cfg=zone_cfg,
            fps=fps,
            duration_sec=duration_sec,
            clamp_mask=a_clamp
        )
        for idx, warped_crop in enumerate(frames):
            frame_filename = z_dir / f"{idx:04d}.png"
            frame_full = net_away_full.copy()
            frame_full[ay1:ay2, ax1:ax2] = warped_crop
            cv2.imwrite(str(frame_filename), frame_full)
        result_dirs[f"away_{zone_name}"] = z_dir

    print(f"[NET WOBBLE SIDE_VIEW] Successfully generated all {len(result_dirs)} sequences in {output_base_dir}!")
    return result_dirs


if __name__ == "__main__":
    generate_all_net_sequences()
    generate_all_side_view_net_sequences()
