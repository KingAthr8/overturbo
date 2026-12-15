"""
shot_helpers.py – SSOT für alle schuss-bezogenen Hilfslogiken.

Enthält universelle Funktionen, die von ALLEN Timeline-Resolvern
(freekick, penalty, finesse, ...) genutzt werden, um Dopplungen zu vermeiden.
"""
from typing import Tuple, Optional
from pathlib import Path
import json


def _get_gk_jump_save_ratios() -> Tuple[float, float, float]:
    """Lädt die SSOT-Ratios und die konstante Sprungdistanz für Paraden aus config/gk/gk_physics.json."""
    try:
        cfg_path = Path(__file__).resolve().parents[3] / "config" / "gk" / "gk_physics.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                jump = data.get("jump", {})
                return (
                    float(jump.get("far_corner_save_inward_ratio", 0.35)),
                    float(jump.get("far_corner_save_down_ratio", 0.35)),
                    float(jump.get("catch_block_jump_distance_px", 170.3))
                )
    except Exception:
        pass
    return 0.35, 0.35, 170.3


class GoalBasis2D:
    """2D-Torlinien-Geometrie für diagonale Torlinien (side_view) und horizontale Torlinien (front_view)."""

    def __init__(self, lp_x: float, lp_y: float, rp_x: float, rp_y: float):
        self.lp_x = float(lp_x)
        self.lp_y = float(lp_y)
        self.rp_x = float(rp_x)
        self.rp_y = float(rp_y)
        self.dx = self.rp_x - self.lp_x
        self.dy = self.rp_y - self.lp_y
        self.is_diagonal = abs(self.dy) >= 1.0
        self.span_x = abs(self.dx)
        self.span_scale = max(0.1, self.span_x / 377.5) if self.span_x > 1.0 else 1.0

    def ground_y_at_x(self, x: float) -> float:
        if abs(self.dx) < 1e-5:
            return (self.lp_y + self.rp_y) / 2.0
        t = (float(x) - self.lp_x) / self.dx
        return self.lp_y + t * self.dy

    def slope_dy_dx(self) -> float:
        if abs(self.dx) < 1e-5:
            return 0.0
        return self.dy / self.dx


def resolve_ball_target(
    target_lower: str,
    is_away_goal: bool,
    goal_targets: dict = None,
    gk_behavior: str = "block",
    is_goal: bool = True,
    fallback_tx: float = 960.0,
    fallback_ty: float = 697.0,
    anchors: Optional[dict] = None,
    gk_base_x: Optional[float] = None,
    inward_ratio: Optional[float] = None,
    down_ratio: Optional[float] = None,
) -> dict:
    if goal_targets is None:
        goal_targets = anchors if anchors is not None else {}
    """Zentrale SSOT für Ball-Target-Auflösung.

    Bestimmt aus dem logischen Target-String (z.B. "goal_left_corner")
    die exakten Screen-Pixel-Koordinaten über die goal_targets und leitet
    daraus target_side, is_corner und is_high ab.

    Args:
        target_lower:  Playbook-Target in Kleinbuchstaben
        is_away_goal:  True wenn aufs Away-Tor geschossen wird
        goal_targets:  Goal-Targets Dict aus pitch.goal_targets
        gk_behavior:   "catch" | "block"
        is_goal:       True bei Tor, False bei gehaltenem Schuss
        fallback_tx:   Fallback ball_tx falls kein Anchor existiert
        fallback_ty:   Fallback ball_ty falls kein Anchor existiert
        anchors:       Optionale alternative Anker-Quelle
        gk_base_x:     Optionale Torwart-Spawn/Stand-X-Koordinate zur Erkennung der Torwartecke
        inward_ratio:  Optionales Inward-Ratio (SSOT-Default aus gk_physics.json: 0.35)
        down_ratio:    Optionales Down-Ratio (SSOT-Default aus gk_physics.json: 0.35)

    Returns:
        dict mit Keys:
            ball_tx, ball_ty       – Screen-Pixel-Koordinaten des Treffpunkts
            ball_tx_low, ball_ty_low – Bodenanker des Treffpunkts
            target_side            – "left" | "right" | "center"
            screen_side            – "left" | "right" | "center"
            is_corner              – True bei Ecke / Crossbar
            is_high                – True bei hohem Ball
            ball_goes_screen_right – True wenn Ball nach Screen-Rechts fliegt
            is_foreground          – True wenn Treffpunkt im Vordergrund liegt
            is_in_gk_corner        – True wenn Schuss in die Torwartecke ging
            target_modulated       – True wenn Target wegen Parade angepasst wurde
            original_ball_tx       – Original unmodulierte X-Koordinate
            original_ball_ty       – Original unmodulierte Y-Koordinate
    """
    # ── 1. target_side ableiten ───────────────────────────────────────────────
    if "left" in target_lower:
        target_side = "left"
    elif "right" in target_lower:
        target_side = "right"
    else:
        target_side = "center"

    # ── 2. is_corner / is_high einheitlich bestimmen ──────────────────────────
    is_corner = any(k in target_lower for k in ("corner", "crossbar", "top", "oben", "winkel"))
    is_high = is_corner or any(k in target_lower for k in ("high", "hoch", "top", "oben"))

    # ── 3. Screen-Richtung aus Schützen-POV → Anchor-Name ────────────────────
    if target_side != "center":
        screen_side = target_side
        ball_goes_screen_right = (screen_side == "right")
    else:
        ball_goes_screen_right = False
        screen_side = "center"

    # Helper for robust anchor key matching
    def get_anchor(key_name: str) -> dict:
        if goal_targets is None:
            return {"x": fallback_tx, "y": fallback_ty}
        if key_name in goal_targets:
            return goal_targets[key_name]
        alt1 = f"goal_{key_name}"
        if alt1 in goal_targets:
            return goal_targets[alt1]
        alt2 = key_name.replace("goal_", "")
        if alt2 in goal_targets:
            return goal_targets[alt2]
        return {"x": fallback_tx, "y": fallback_ty}

    # ── 4. Pixel-Koordinaten aus goal_targets laden ────────────────────────────
    if screen_side == "center":
        left_low = get_anchor("left_down")
        right_low = get_anchor("right_down")
        ball_tx_low = (left_low["x"] + right_low["x"]) / 2.0
        ball_ty_low = (left_low["y"] + right_low["y"]) / 2.0

        if is_high:
            left_high = get_anchor("left_crossbar")
            right_high = get_anchor("right_crossbar")
            ball_tx = (left_high["x"] + right_high["x"]) / 2.0
            crossbar_y = (left_high["y"] + right_high["y"]) / 2.0
            if is_goal:
                # 1.88 m unter der 2.63 m Querlatte (~72 % Torhöhe), damit der Ball
                # sauber unter der Latte im oberen Netz einschlägt statt auf der Latte.
                ball_ty = round(ball_ty_low - (ball_ty_low - crossbar_y) * 0.72, 2)
            else:
                ball_ty = crossbar_y
        else:
            ball_tx = ball_tx_low
            ball_ty = ball_ty_low
    else:
        # Linke oder Rechte Seite
        low_anchor = get_anchor(f"{screen_side}_down")
        high_key = f"{screen_side}_corner" if is_corner else f"{screen_side}_crossbar"
        
        ball_tx_low, ball_ty_low = low_anchor["x"], low_anchor["y"]
        
        if is_high:
            high_anchor = get_anchor(high_key)
            ball_tx, ball_ty = high_anchor["x"], high_anchor["y"]
        else:
            ball_tx, ball_ty = ball_tx_low, ball_ty_low

    # ── 5. Tor-Mitte & Z-Index Logik ──────────────────────────────────────────
    left_post = goal_targets.get("left_post_goalline", {"x": fallback_tx, "y": fallback_ty})
    right_post = goal_targets.get("right_post_goalline", {"x": fallback_tx, "y": fallback_ty})
    goal_mid_x = (float(left_post["x"]) + float(right_post["x"])) / 2.0 if ("x" in left_post and "x" in right_post) else float(goal_targets.get("goal_middle", {}).get("x", 1280.0))
    goal_mid_y = (float(left_post["y"]) + float(right_post["y"])) / 2.0 if ("y" in left_post and "y" in right_post) else float(goal_targets.get("goal_middle", {}).get("y", 706.5))

    is_foreground = (ball_ty_low > goal_mid_y)

    lp_x_val = float(left_post.get("x", 1090.5)) if isinstance(left_post, dict) else 1090.5
    lp_y_val = float(left_post.get("y", 706.0)) if isinstance(left_post, dict) else 706.0
    rp_x_val = float(right_post.get("x", 1468.0)) if isinstance(right_post, dict) else 1468.0
    rp_y_val = float(right_post.get("y", 706.0)) if isinstance(right_post, dict) else 706.0
    basis = GoalBasis2D(lp_x_val, lp_y_val, rp_x_val, rp_y_val)

    # ── 6. Save Target Modulation (Paraden in weite Ecke) ─────────────────────
    # Wenn KEIN Tor fällt (Catch / Block / Save), und der Schuss in die WEITE Ecke
    # (nicht Torwartecke) geht:
    # Modulieren wir ball_tx nach innen (Richtung Tor-Mitte) und ball_ty nach unten
    # (halbhoch), um unnatürlich weite/hohe "Superman"-Sprünge zu verhindern.
    is_in_gk_corner = False
    corner_thresh = (25.0 * basis.span_scale) if basis.is_diagonal else 25.0
    if screen_side == "center":
        is_in_gk_corner = True
    elif gk_base_x is not None:
        gk_offset = gk_base_x - goal_mid_x
        if gk_offset > corner_thresh:
            gk_corner = "right"
        elif gk_offset < -corner_thresh:
            gk_corner = "left"
        else:
            gk_corner = None

        if gk_corner is not None and screen_side == gk_corner:
            is_in_gk_corner = True
    else:
        is_in_gk_corner = False

    orig_ball_tx = ball_tx
    orig_ball_ty = ball_ty
    target_modulated = False

    if not is_goal and not is_in_gk_corner:
        def_inward, def_down, def_jump_dist = _get_gk_jump_save_ratios()
        eff_down = down_ratio if down_ratio is not None else def_down
        eff_jump_dist = def_jump_dist

        dive_sign = -1.0 if screen_side == "left" else 1.0

        if basis.is_diagonal:
            # 2D-Torlinien-Modulation für side_view (diagonale Torlinie)
            orig_height_z = max(0.0, ball_ty_low - ball_ty)
            step_x_side = 28.0 * basis.span_scale
            if gk_base_x is not None:
                gk_offset = gk_base_x - goal_mid_x
                if abs(gk_offset) > corner_thresh:
                    jump_start_x = gk_base_x + (dive_sign * step_x_side)
                else:
                    jump_start_x = gk_base_x
            else:
                jump_start_x = goal_mid_x

            eff_jump_dist_x = eff_jump_dist * basis.span_scale
            margin_x = 18.0 * basis.span_scale
            min_post_x = min(lp_x_val, rp_x_val)
            max_post_x = max(lp_x_val, rp_x_val)
            ball_tx_low = round(
                max(min_post_x + margin_x, min(max_post_x - margin_x, jump_start_x + (dive_sign * eff_jump_dist_x))),
                2,
            )
            ball_ty_low = round(basis.ground_y_at_x(ball_tx_low), 2)
            ball_tx = ball_tx_low
            ball_ty = round(ball_ty_low - orig_height_z * (1.0 - eff_down), 2)
            is_foreground = (ball_ty_low > goal_mid_y)
            target_modulated = True
        else:
            # Ermittle den Absprungpunkt des Keepers (jump_start_x):
            # Steht der Keeper nicht mittig (z.B. Freekick Torwartecke), macht er vor dem Sprung
            # einen Sidestep von 28.0px in Hechtrichtung.
            # Steht er mittig (Penalty, Open Play), springt er direkt von gk_base_x ab.
            if gk_base_x is not None:
                gk_offset = gk_base_x - goal_mid_x
                if abs(gk_offset) > 25.0:
                    jump_start_x = gk_base_x + (dive_sign * 28.0)
                else:
                    jump_start_x = gk_base_x
            else:
                jump_start_x = goal_mid_x

            # 1. Gleichbleibende Sprungdistanz (jump_range):
            # Das Ballziel verschiebt sich mit dem Absprungpunkt des Keepers,
            # sodass der Hechtsprung bei allen Szenen (Penalty, Freekick, Open Play, Corner)
            # exakt dieselbe athletische Reichweite (eff_jump_dist) besitzt.
            ball_tx = round(jump_start_x + (dive_sign * eff_jump_dist), 2)

            # Sicherheits-Clamping: Ziel bleibt sicher im Tor (mind. 18px vor den Pfosten)
            left_post_x = float(left_post.get("x", 1090.5)) if isinstance(left_post, dict) else 1090.5
            right_post_x = float(right_post.get("x", 1468.0)) if isinstance(right_post, dict) else 1468.0
            ball_tx = round(max(left_post_x + 18.0, min(right_post_x - 18.0, ball_tx)), 2)
            ball_tx_low = ball_tx

            # 2. Down Shift Richtung Boden/Halbhoch:
            dy = ball_ty_low - ball_ty
            if dy > 0:
                ball_ty = round(ball_ty + (dy * eff_down), 2)
            target_modulated = True
    elif not is_goal and is_in_gk_corner and is_high:
        # Auch bei Paraden/Blocks in der Torwartecke oder Tormitte (z.B. goal_middle_high):
        # Ball-Impact zwingend unterhalb der Querlatte auf Fang-/Fausthoehe halten!
        _, def_down, _ = _get_gk_jump_save_ratios()
        eff_down = down_ratio if down_ratio is not None else max(0.35, def_down)
        dy = ball_ty_low - ball_ty
        if dy > 0:
            ball_ty = round(ball_ty + (dy * eff_down), 2)
            target_modulated = True

    return {
        "ball_tx": ball_tx,
        "ball_ty": ball_ty,
        "ball_tx_low": ball_tx_low,
        "ball_ty_low": ball_ty_low,
        "target_side": target_side,
        "screen_side": screen_side,
        "is_corner": is_corner,
        "is_high": is_high,
        "ball_goes_screen_right": ball_goes_screen_right,
        "is_foreground": is_foreground,
        "is_in_gk_corner": is_in_gk_corner,
        "target_modulated": target_modulated,
        "original_ball_tx": orig_ball_tx,
        "original_ball_ty": orig_ball_ty,
    }


def resolve_placeholders(obj, vars_dict):
    if isinstance(obj, str):
        for k, v in vars_dict.items():
            if f"{{{k}}}" in obj:
                try:
                    val_str = str(v)
                    if obj == f"{{{k}}}":
                        return v
                    obj = obj.replace(f"{{{k}}}", val_str)
                except Exception:
                    pass
        try:
            return float(obj) if "." in obj else int(obj)
        except ValueError:
            return obj
    elif isinstance(obj, list):
        return [resolve_placeholders(item, vars_dict) for item in obj]
    elif isinstance(obj, dict):
        return {k: resolve_placeholders(v, vars_dict) for k, v in obj.items()}
    return obj


def calculate_shot_flight_duration(
    distance_meters: float,
    traj_cfg: dict,
    fallback_duration: float = 0.7,
    min_duration: float = 0.35,
    max_duration: float = 1.70,
) -> float:
    """Berechnet die physikalische Flugdauer (in Sekunden) basierend auf Distanz (m) und Geschwindigkeit (m/s).

    Falls 'speed_mps' im Trajektorien-Dict konfiguriert ist und distance_meters > 0,
    wird t = distance_meters / speed_mps berechnet und auf [min_duration, max_duration] geclampt.
    Andernfalls wird auf 'flight_duration' oder fallback_duration zurückgegriffen.
    """
    speed_mps = float(traj_cfg.get("speed_mps", 0.0))
    if speed_mps > 0.0 and distance_meters > 0.0:
        raw_dur = distance_meters / speed_mps
        eff_min = float(traj_cfg.get("min_flight_duration", min_duration))
        eff_max = float(traj_cfg.get("max_flight_duration", max_duration))
        return round(max(eff_min, min(eff_max, raw_dur)), 3)
    return float(traj_cfg.get("flight_duration", fallback_duration))

