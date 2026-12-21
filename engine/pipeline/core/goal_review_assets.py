"""
SSOT Asset Helper für die `goal_review`-Torkamera:
- Club-spezifischer Crowd- & LED-Tint aus `crowd_base.png` + `crowd_mask.png` + `club.json`
- Tele-Bokeh & leichte Abdunklung für maximalen Kontrast von Netz, Ball, Keeper & Scorebug
- Caching unter `assets/backgrounds/goal_review/cache/<club_id>.png`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter


def _hex_to_rgb01(hex_str: str, fallback: Tuple[float, float, float]) -> Tuple[float, float, float]:
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return fallback
    try:
        return (
            int(s[0:2], 16) / 255.0,
            int(s[2:4], 16) / 255.0,
            int(s[4:6], 16) / 255.0,
        )
    except ValueError:
        return fallback


def _find_club_json(club_id: str, project_root: Path) -> Optional[Path]:
    cid = str(club_id or "").strip().lower()
    if not cid or ".." in cid or "/" in cid or "\\" in cid:
        return None
    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        for cand in sorted(leagues_dir.glob(f"*/{cid}/configs/club.json")):
            if cand.is_file():
                return cand
    legacy = project_root / "config" / "clubs" / f"{cid}.json"
    if legacy.is_file():
        return legacy
    return None


def load_club_stadium_colors(
    club_id: str,
    project_root: Optional[Path] = None,
) -> Tuple[str, str]:
    """Liest `stadium_colors.{primary, secondary}` SSOT-konform aus `club.json`."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[3]
    club_path = _find_club_json(club_id, root)
    if club_path is not None:
        try:
            data = json.loads(club_path.read_text(encoding="utf-8-sig"))
            sc = data.get("stadium_colors") or {}
            primary = str(sc.get("primary") or "").strip()
            secondary = str(sc.get("secondary") or "").strip()
            if not primary:
                home_kit = (data.get("kits") or {}).get("home") or {}
                primary = str(home_kit.get("shirt") or "#DC052D")
            if not secondary:
                home_kit = (data.get("kits") or {}).get("home") or {}
                secondary = str(home_kit.get("trim_color") or "#FFFFFF")
            return primary, secondary
        except Exception:
            pass
    return "#DC052D", "#FFFFFF"


def _apply_shaded_tint(base_lum: np.ndarray, rgb01: Tuple[float, float, float]) -> np.ndarray:
    """
    Färbt eine Maskenregion mit `rgb01` unter Erhalt der Original-Schattierung (`base_lum`).
    Spezialbehandlung für sehr dunkle (#000000) und sehr helle (#FFFFFF) Vereinsfarben,
    damit keine flachen Farbkleckse entstehen und Struktur/Falten erhalten bleiben.
    """
    r, g, b = rgb01
    c_lum = 0.299 * r + 0.587 * g + 0.114 * b
    lum = base_lum[..., None]

    if c_lum < 0.08:
        # Sehr dunkle Vereinsfarbe (z.B. Schwarz #000000): dunkles Anthrazit mit sichtbarer Lichtmodulation
        base_dark = np.array([max(r, 0.075), max(g, 0.075), max(b, 0.09)], dtype=np.float32)
        shade = np.clip(0.35 + 1.15 * lum, 0.25, 1.50)
        return np.clip(base_dark * shade, 0.0, 1.0)

    if c_lum > 0.90:
        # Sehr helle Vereinsfarbe (z.B. Weiß #FFFFFF): neutrales Weiß mit bewahrter Tiefen-Schattierung
        base_light = np.array([min(r, 0.95), min(g, 0.95), min(b, 0.96)], dtype=np.float32)
        shade = np.clip(0.45 + 0.72 * lum, 0.30, 1.05)
        return np.clip(base_light * shade, 0.0, 1.0)

    # Normale Vereinsfarben: Multiply/Luminanz-Erhalt
    col = np.array([r, g, b], dtype=np.float32)
    shade = np.clip(0.28 + 1.18 * lum, 0.20, 1.38)
    return np.clip(col * shade, 0.0, 1.0)


def build_tinted_crowd_for_club(
    club_id: str,
    project_root: Optional[Path] = None,
    force: bool = False,
    bokeh_radius: float = 1.8,
    darken_factor: float = 0.90,
) -> Path:
    """
    Erzeugt die club-spezifische `goal_review`-Tribüne aus `crowd_base.png` + `crowd_mask.png`
    und cacht sie unter `assets/backgrounds/goal_review/cache/<club_id>.png`.
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[3]
    gr_dir = root / "assets" / "backgrounds" / "goal_review"
    base_path = gr_dir / "crowd_base.png"
    mask_path = gr_dir / "crowd_mask.png"

    if not base_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(
            f"goal_review Basis-Assets fehlen: {base_path} / {mask_path}"
        )

    cid = str(club_id or "neutral").strip().lower() or "neutral"
    cache_dir = gr_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{cid}_v2.png"

    club_json = _find_club_json(cid, root)
    if out_path.is_file() and not force:
        out_mtime = out_path.stat().st_mtime
        deps = [base_path, mask_path] + ([club_json] if club_json else [])
        if all(out_mtime >= d.stat().st_mtime for d in deps if d and d.is_file()):
            return out_path

    primary_hex, secondary_hex = load_club_stadium_colors(cid, root)
    p_rgb = _hex_to_rgb01(primary_hex, (0.86, 0.02, 0.18))
    s_rgb = _hex_to_rgb01(secondary_hex, (1.0, 1.0, 1.0))

    base_im = Image.open(base_path).convert("RGB")
    mask_im = Image.open(mask_path).convert("RGB")
    if mask_im.size != base_im.size:
        mask_im = mask_im.resize(base_im.size, Image.Resampling.BILINEAR)

    base_arr = np.asarray(base_im, dtype=np.float32) / 255.0
    mask_arr = np.asarray(mask_im, dtype=np.float32) / 255.0

    # Luminanz der neutral beleuchteten Tribüne für Schattierungs-Erhalt
    base_lum = 0.299 * base_arr[..., 0] + 0.587 * base_arr[..., 1] + 0.114 * base_arr[..., 2]

    w_r = np.clip(mask_arr[..., 0], 0.0, 1.0)
    w_g = np.clip(mask_arr[..., 1], 0.0, 1.0)
    w_sum = w_r + w_g
    over = w_sum > 1.0
    if np.any(over):
        safe_sum = np.where(over, w_sum, 1.0)
        w_r = np.where(over, w_r / safe_sum, w_r)
        w_g = np.where(over, w_g / safe_sum, w_g)
    w_neutral = np.clip(1.0 - w_r - w_g, 0.0, 1.0)

    tint_primary = _apply_shaded_tint(base_lum, p_rgb)
    tint_secondary = _apply_shaded_tint(base_lum, s_rgb)

    # Tribünen-Farbblöcke hinter dem Tornetz atmosphärisch abdunkeln (kein greller Neon-Block bei BVB-Gelb etc.)
    dark_tribune = base_arr * 0.42
    tint_primary_atm = 0.45 * tint_primary + 0.55 * dark_tribune
    tint_secondary_atm = 0.45 * tint_secondary + 0.55 * dark_tribune

    blended = (
        base_arr * w_neutral[..., None]
        + tint_primary_atm * w_r[..., None]
        + tint_secondary_atm * w_g[..., None]
    )

    # Untere Banden-/Betonwand hinter dem Tornetz (y ~ 445..645) dunkel (#14181F) mit feiner Team-Akzentlinie
    h_px = blended.shape[0]
    y_wall_0 = int(round(445 * h_px / 1440.0))
    y_wall_1 = int(round(645 * h_px / 1440.0))
    wall_mask = (w_r[y_wall_0:y_wall_1, :] + w_g[y_wall_0:y_wall_1, :]) < 0.15
    dark_led = np.array([20.0 / 255.0, 24.0 / 255.0, 31.0 / 255.0], dtype=np.float32)
    blended[y_wall_0:y_wall_1, :][wall_mask] = dark_led
    acc_h = max(2, int(round(4 * h_px / 1440.0)))
    p_arr = np.array(p_rgb, dtype=np.float32)
    blended[y_wall_0:y_wall_0 + acc_h, :] = p_arr
    blended[y_wall_1 - acc_h:y_wall_1, :] = p_arr

    # Leichte Abdunklung (~10%) für sauberen Vordergrund-Kontrast
    blended = np.clip(blended * float(darken_factor), 0.0, 1.0)

    out_im = Image.fromarray((blended * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if bokeh_radius and bokeh_radius > 0.05:
        out_im = out_im.filter(ImageFilter.GaussianBlur(radius=float(bokeh_radius)))

    out_im.save(out_path, format="PNG", optimize=False)
    return out_path
