"""
Generiert prozedurale `net_wobble`-Sequenzen (4 Einschlagzonen x 30 RGBA-PNGs)
direkt aus `assets/backgrounds/goal_review/net.png` per lokal gedämpfter
Wellen-Deformation (an Pfosten, Latte & Bodenlinie gepinnt).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


ZONES: Dict[str, Tuple[float, float]] = {
    "top_left": (1015.0, 385.0),
    "top_right": (1535.0, 385.0),
    "bottom_left": (1015.0, 575.0),
    "bottom_right": (1535.0, 575.0),
}

# Gemessene Tor-Rahmen-Grenzen (goal_post.png) zum Pinnen des Netzes
POST_LEFT_X = 916.0
POST_RIGHT_X = 1638.0
CROSSBAR_Y = 342.0
GROUND_Y = 636.0


def _bilinear_remap_rgba(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Premultiplied-alpha bilinear remap so transparent (0,0,0,0) pixels never bleed black into net wires."""
    img_f = img.astype(np.float32)
    alpha_f = img_f[..., 3:4]
    pm = np.empty_like(img_f)
    pm[..., :3] = img_f[..., :3] * (alpha_f / 255.0)
    pm[..., 3:4] = alpha_f

    if cv2 is not None:
        remapped = cv2.remap(
            pm,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )
    else:
        h, w, _ = pm.shape
        x0 = np.floor(map_x).astype(np.int32)
        y0 = np.floor(map_y).astype(np.int32)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)
        x0c = np.clip(x0, 0, w - 1)
        y0c = np.clip(y0, 0, h - 1)
        wx = (map_x - x0)[..., None]
        wy = (map_y - y0)[..., None]
        top = pm[y0c, x0c] * (1.0 - wx) + pm[y0c, x1] * wx
        bot = pm[y1, x0c] * (1.0 - wx) + pm[y1, x1] * wx
        remapped = top * (1.0 - wy) + bot * wy

    out = np.zeros_like(remapped)
    a_out = np.clip(remapped[..., 3:4], 0.0, 255.0)
    mask = a_out[..., 0] > 0.5
    if np.any(mask):
        out[..., :3][mask] = np.clip(
            remapped[..., :3][mask] * (255.0 / np.maximum(a_out[mask], 1e-4)),
            0.0,
            255.0,
        )
    out[..., 3:4] = a_out
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def generate_goal_review_net_wobble(
    project_root: Path,
    num_frames: int = 30,
) -> Dict[str, Path]:
    gr_dir = project_root / "assets" / "backgrounds" / "goal_review"
    net_path = gr_dir / "net.png"
    if not net_path.is_file():
        raise FileNotFoundError(f"net.png fehlt: {net_path}")

    net_rgba = np.asarray(Image.open(net_path).convert("RGBA"), dtype=np.uint8)
    h, w, _ = net_rgba.shape

    # Nur im relevanten Netz-ROI rechnen (spart 85% Rechenzeit & RAM, Rest bleibt 0)
    roi_x0, roi_x1 = 870, 1685
    roi_y0, roi_y1 = 295, 655
    net_roi = net_rgba[roi_y0:roi_y1, roi_x0:roi_x1]
    rh, rw, _ = net_roi.shape

    yy, xx = np.mgrid[roi_y0:roi_y1, roi_x0:roi_x1].astype(np.float32)

    # Rand-Pinning: Netz bleibt an Pfosten, Latte & Boden fest verankert
    pin_l = np.clip((xx - POST_LEFT_X) / 28.0, 0.0, 1.0)
    pin_r = np.clip((POST_RIGHT_X - xx) / 28.0, 0.0, 1.0)
    pin_t = np.clip((yy - CROSSBAR_Y) / 24.0, 0.0, 1.0)
    pin_b = np.clip((GROUND_Y - yy) / 22.0, 0.0, 1.0)
    pin_mask = (pin_l * pin_r * pin_t * pin_b).astype(np.float32)

    out_root = gr_dir / "net_wobble"
    zone_dirs: Dict[str, Path] = {}

    for zone_name, (cx, cy) in ZONES.items():
        zdir = out_root / zone_name
        zdir.mkdir(parents=True, exist_ok=True)
        zone_dirs[zone_name] = zdir

        dx = xx - float(cx)
        dy = yy - float(cy)
        r = np.sqrt(dx * dx + dy * dy + 1e-4)
        ux = dx / r
        uy = dy / r

        # Räumliche Gauß-Hüllkurve um den Einschlagpunkt
        gauss = np.exp(-((dx / 195.0) ** 2 + (dy / 125.0) ** 2)).astype(np.float32)
        spatial = gauss * pin_mask

        # Seitliche Ausbeul-Richtung (leicht nach außen & hinten-oben)
        push_x = -1.0 if "left" in zone_name else 1.0
        push_y = -0.6 if "top" in zone_name else 0.25

        for f_idx in range(num_frames):
            t = f_idx / float(max(1, num_frames - 1))
            if f_idx == 0 or f_idx == num_frames - 1:
                # Frame 1 & letzter Frame sauber im Ruhezustand (nahtloser Übergang zu net.png)
                frame_full = net_rgba
            else:
                attack = min(1.0, t * 6.0)
                decay = math.exp(-3.2 * t)
                taper_end = min(1.0, (1.0 - t) * 5.0)
                env = attack * decay * taper_end

                # Primäre Einschlag-Ausbeulung + sanfte gedämpfte Nachschwing-Welle (ohne Moiré-Übersteuerung)
                bulge = 36.0 * env * math.sin(min(math.pi, t * math.pi * 2.2))
                wave = 14.0 * env * np.cos(2.0 * math.pi * 2.4 * t - r / 52.0)

                disp_x = (bulge * 0.72 * push_x + wave * ux) * spatial
                disp_y = (bulge * 0.62 * push_y + wave * uy) * spatial

                map_x = (xx - roi_x0) - disp_x
                map_y = (yy - roi_y0) - disp_y
                warped_roi = _bilinear_remap_rgba(net_roi, map_x, map_y)

                frame_full = np.zeros_like(net_rgba)
                frame_full[roi_y0:roi_y1, roi_x0:roi_x1] = warped_roi

            Image.fromarray(frame_full, mode="RGBA").save(
                zdir / f"{f_idx + 1:04d}.png",
                format="PNG",
                compress_level=1,
            )

    return zone_dirs


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    dirs = generate_goal_review_net_wobble(root, num_frames=30)
    for k, d in dirs.items():
        cnt = len(list(d.glob("*.png")))
        print(f"[net_wobble] {k:14s} -> {d} ({cnt} frames)")
