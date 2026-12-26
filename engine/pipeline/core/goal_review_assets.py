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


def build_goal_review_stadium_plate(
    club_id: str,
    project_root: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """
    Erzeugt und cacht eine opake 2560x1440 Nacht-/Abendstadion-Plate fuer `goal_review`
    unter `assets/backgrounds/goal_review/cache/stadium_night_<club_id>_v3.png`.

    Schliesst den bisher pechschwarzen Bereich ueber der Latte (y < 445 in `pitch.png`) mit:
    - ruhigem, dunklem Nachthimmel-Verlauf (#070B14 -> #111A2D)
    - 3 weichen Bokeh-Flutlicht-Akzenten weit oben im Hintergrund
    - tiefenunscharfer, dezent abgedunkelter Tribuenen-Silhouette (maximaler Kontrast fuer weisses Netz & Ball)
    - pixelgenauem `pitch.png`-Rasen + sauber bis zur rechten/linken Kante (x=0..2559) durchlaufender Bande.
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[3]
    gr_dir = root / "assets" / "backgrounds" / "goal_review"
    pitch_path = gr_dir / "pitch.png"
    base_path = gr_dir / "crowd_base.png"
    mask_path = gr_dir / "crowd_mask.png"

    if not pitch_path.is_file():
        raise FileNotFoundError(f"goal_review pitch.png fehlt: {pitch_path}")

    cid = str(club_id or "neutral").strip().lower() or "neutral"
    cache_dir = gr_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"stadium_night_{cid}_v3.png"

    club_json = _find_club_json(cid, root)
    if out_path.is_file() and not force:
        out_mtime = out_path.stat().st_mtime
        deps = [pitch_path, base_path, mask_path, Path(__file__)] + ([club_json] if club_json else [])
        if all(out_mtime >= d.stat().st_mtime for d in deps if d and d.is_file()):
            return out_path

    pitch_im = Image.open(pitch_path).convert("RGBA")
    W, H = pitch_im.size
    pitch_arr = np.asarray(pitch_im, dtype=np.float32) / 255.0

    primary_hex, secondary_hex = load_club_stadium_colors(cid, root)
    p_rgb = _hex_to_rgb01(primary_hex, (0.86, 0.02, 0.18))
    s_rgb = _hex_to_rgb01(secondary_hex, (1.0, 1.0, 1.0))

    # 1. Ruhiger Nachthimmel-Verlauf (#070B14 oben -> #121C30 Richtung Horizont)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    sky_t = np.clip(yy / 0.36, 0.0, 1.0)
    top_col = np.array([7.0, 11.0, 20.0], dtype=np.float32) / 255.0
    hor_col = np.array([18.0, 28.0, 48.0], dtype=np.float32) / 255.0
    bg = top_col[None, None, :] * (1.0 - sky_t[..., None]) + hor_col[None, None, :] * sky_t[..., None]
    bg = np.broadcast_to(bg, (H, W, 3)).copy()

    # 2. 3 weiche, tiefenunscharfe Bokeh-Flutlicht-Akzente weit oben im Nachthimmel
    xg = np.arange(W, dtype=np.float32)[None, :]
    yg = np.arange(H, dtype=np.float32)[:, None]
    floodlights = [
        (0.19 * W, 0.058 * H, 1.00),
        (0.50 * W, 0.048 * H, 0.85),
        (0.81 * W, 0.058 * H, 1.00),
    ]
    light_halo_col = np.array([190.0, 212.0, 245.0], dtype=np.float32) / 255.0
    light_core_col = np.array([235.0, 242.0, 255.0], dtype=np.float32) / 255.0
    for fx, fy, gain in floodlights:
        dx = xg - fx
        dy = yg - fy
        # Weiter sanfter Flutlicht-Schein
        halo = np.exp(-0.5 * ((dx / (0.085 * W)) ** 2 + (dy / (0.055 * H)) ** 2)) * (0.14 * gain)
        # Weicher unscharfer Bokeh-Kern (gedaempfte Spitze, nie grell)
        core = np.exp(-0.5 * ((dx / (0.015 * W)) ** 2 + (dy / (0.016 * H)) ** 2)) * (0.28 * gain)
        bg += halo[..., None] * light_halo_col + core[..., None] * light_core_col

    # 3. Tiefenunscharfe, abgedunkelte Tribuenen-Silhouette (y ~ 155..475)
    y_stand_0 = int(round(145 * H / 1440.0))
    y_stand_1 = int(round(480 * H / 1440.0))
    if base_path.is_file() and mask_path.is_file():
        base_im = Image.open(base_path).convert("RGB")
        mask_im = Image.open(mask_path).convert("RGB")
        if base_im.size != (W, H):
            base_im = base_im.resize((W, H), Image.Resampling.BILINEAR)
        if mask_im.size != (W, H):
            mask_im = mask_im.resize((W, H), Image.Resampling.BILINEAR)
        b_arr = np.asarray(base_im, dtype=np.float32) / 255.0
        m_arr = np.asarray(mask_im, dtype=np.float32) / 255.0
        b_lum = 0.299 * b_arr[..., 0] + 0.587 * b_arr[..., 1] + 0.114 * b_arr[..., 2]
        w_r = np.clip(m_arr[..., 0], 0.0, 1.0)
        w_g = np.clip(m_arr[..., 1], 0.0, 1.0)
        w_sum = w_r + w_g
        over = w_sum > 1.0
        if np.any(over):
            safe_sum = np.where(over, w_sum, 1.0)
            w_r = np.where(over, w_r / safe_sum, w_r)
            w_g = np.where(over, w_g / safe_sum, w_g)
        w_n = np.clip(1.0 - w_r - w_g, 0.0, 1.0)

        t_p = _apply_shaded_tint(b_lum, p_rgb)
        t_s = _apply_shaded_tint(b_lum, s_rgb)
        slate = np.stack([b_lum * 0.34, b_lum * 0.38, b_lum * 0.46], axis=-1)
        crowd_col = (
            slate * w_n[..., None]
            + (0.28 * t_p + 0.72 * slate) * w_r[..., None]
            + (0.24 * t_s + 0.76 * slate) * w_g[..., None]
        )
        # Stark abgedunkelte Abend-Atmosphaere (weisses Netz & Ball stechen maximal heraus)
        crowd_col = np.clip(crowd_col * 0.48, 0.0, 1.0)
        crowd_im = Image.fromarray((crowd_col * 255.0 + 0.5).astype(np.uint8), mode="RGB")
        crowd_im = crowd_im.filter(ImageFilter.GaussianBlur(radius=11.0))
        stand_arr = np.asarray(crowd_im, dtype=np.float32) / 255.0
    else:
        # Prozeduraler Fallback (z.B. Minimal-Testumgebung ohne crowd_base.png)
        tier_wave = 0.5 + 0.5 * np.sin(yg * 0.09)
        stand_arr = np.zeros((H, W, 3), dtype=np.float32)
        stand_arr[..., 0] = 0.07 + 0.03 * tier_wave
        stand_arr[..., 1] = 0.09 + 0.03 * tier_wave
        stand_arr[..., 2] = 0.13 + 0.04 * tier_wave

    # Sanfte Stadiondach-Ueberhang-Kante (blendet Himmel -> dunkle Tribuene weich ueber)
    y_fade_0 = int(round(145 * H / 1440.0))
    y_fade_1 = int(round(215 * H / 1440.0))
    stand_alpha = np.clip((yg - y_fade_0) / max(1.0, float(y_fade_1 - y_fade_0)), 0.0, 1.0)
    # Smoothstep fuer sanfte Dachkante ohne harte Linie
    stand_alpha = stand_alpha * stand_alpha * (3.0 - 2.0 * stand_alpha)
    bg = bg * (1.0 - stand_alpha[..., None]) + stand_arr * stand_alpha[..., None]

    # Dezenter Dachschatten-Streifen am oberen Tribuenenrand fuer raeumliche Tiefe
    roof_shadow = np.exp(-0.5 * ((yg - (165.0 * H / 1440.0)) / (26.0 * H / 1440.0)) ** 2)
    bg *= (1.0 - 0.38 * roof_shadow[..., None])

    # Dunkle Stadion-Begrenzungsmauer direkt ueber dem Rasen/der Bande (y ~ 410..470)
    y_wall_0 = int(round(415 * H / 1440.0))
    y_wall_1 = int(round(470 * H / 1440.0))
    wall_col = np.array([16.0, 21.0, 30.0], dtype=np.float32) / 255.0
    bg[y_wall_0:y_wall_1, :] = 0.78 * wall_col + 0.22 * bg[y_wall_0:y_wall_1, :]
    acc_y = int(round(424 * H / 1440.0))
    acc_h = max(2, int(round(3 * H / 1440.0)))
    dim_p = np.array(p_rgb, dtype=np.float32) * 0.42 + wall_col * 0.58
    bg[acc_y:acc_y + acc_h, :] = dim_p

    # 4. Pitch-Plate (Rasen + Banden) sauber ueber den Nachtstadion-Hintergrund legen
    p_alpha = pitch_arr[..., 3:4]
    comp = bg * (1.0 - p_alpha) + pitch_arr[..., :3] * p_alpha

    # 5. Rechte (und linke) weisse Bande (y ~ 505..578) sauber bis zum exakten Rand (x=2559 / x=0) sichern
    # Verhindert dunkle Kanten oder Abrisse beim Post-Goal-Rechts-Pan (x=1276.8 -> 1415.0, zoom=1.15)
    y_bd0 = int(round(505 * H / 1440.0))
    y_bd1 = int(round(578 * H / 1440.0))
    # Referenz-Spalte innerhalb der rechten Bande (x ~ 2100) fuer exakten Farb-/Helligkeitsanschluss
    ref_x_r = min(W - 1, int(round(2100 * W / 2560.0)))
    x_ext_r = min(W - 1, int(round(2460 * W / 2560.0)))
    ref_col_r = comp[y_bd0:y_bd1, ref_x_r:ref_x_r + 1, :]
    # Nur dunklere/unvollstaendige Randpixel am rechten Bandenende nahtlos auffuellen
    right_slice = comp[y_bd0:y_bd1, x_ext_r:W, :]
    right_lum = right_slice.mean(axis=2, keepdims=True)
    ref_lum = ref_col_r.mean(axis=2, keepdims=True)
    need_fill_r = right_lum < (ref_lum * 0.85)
    if np.any(need_fill_r):
        comp[y_bd0:y_bd1, x_ext_r:W, :] = np.where(need_fill_r, ref_col_r, right_slice)

    out_im = Image.fromarray(np.clip(comp * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    out_im.save(out_path, format="PNG", optimize=False)
    return out_path
