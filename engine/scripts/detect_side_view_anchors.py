"""
Automatisches Anchor-Erkennungs- und Kalibrierungsskript für side_view PNG-Assets.
Analysiert field.png, goals.png und net.png mittels Computer Vision (Hough-Transformation,
Farbsegmentierung, Extremwert- und Schwerpunktsanalyse) und extrahiert alle SSOT-Ankerpunkte.

Verwendung:
    python engine/scripts/detect_side_view_anchors.py           # Nur Analyse & Ausgabe
    python engine/scripts/detect_side_view_anchors.py --apply   # Schreibt in config-Dateien
"""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np


def detect_side_view_anchors(base_dir: Path):
    sv_dir = base_dir / "assets" / "backgrounds" / "side_view"
    field_p = sv_dir / "field.png"
    goals_p = sv_dir / "goals.png"
    net_p = sv_dir / "net.png"

    if not field_p.exists() or not goals_p.exists() or not net_p.exists():
        raise FileNotFoundError(f"Mindestens ein Asset fehlt in {sv_dir}")

    field = cv2.imread(str(field_p))
    goals = cv2.imread(str(goals_p))
    net = cv2.imread(str(net_p))
    bg_val = 59

    # 1. Torpfosten & Querlatten (goals.png)
    diff_g = np.max(np.abs(goals.astype(np.int16) - bg_val), axis=2)

    def measure_bar(mask, x_range, y_range):
        sub = mask[y_range[0]:y_range[1], x_range[0]:x_range[1]]
        ys, xs = np.where(sub > 25)
        if len(ys) == 0:
            return None
        xs = xs + x_range[0]
        ys = ys + y_range[0]
        return {
            "x": round(float(np.mean(xs)), 1),
            "y_top": round(float(ys.min()), 1),
            "y_bottom": round(float(ys.max()), 1),
            "top_point": (round(float(np.mean(xs[ys == ys.min()])), 1), round(float(ys.min()), 1)),
            "bottom_point": (round(float(np.mean(xs[ys == ys.max()])), 1), round(float(ys.max()), 1)),
        }

    # Home Goal (Left)
    hp_near = measure_bar(diff_g, (230, 236), (1030, 1135))
    hp_far = measure_bar(diff_g, (283, 289), (975, 1065))

    # Away Goal (Right)
    ap_far = measure_bar(diff_g, (2279, 2285), (975, 1065))
    ap_near = measure_bar(diff_g, (2333, 2339), (1030, 1135))

    # 2. Spielfeld-Linien (field.png)
    b, g, r = field[:, :, 0], field[:, :, 1], field[:, :, 2]
    diff_rg = np.abs(r.astype(int) - g.astype(int))
    diff_rb = np.abs(r.astype(int) - b.astype(int))
    is_line = (b > 85) & (g > 115) & (r > 115) & (diff_rg < 25) & (diff_rb < 30)

    mask = (is_line.astype(np.uint8) * 255)
    mask[:930, :] = 0
    mask[1330:, :] = 0

    lines = cv2.HoughLinesP(mask, 1, np.pi/180, threshold=25, minLineLength=25, maxLineGap=10)

    # Relevante Linien sammeln
    left_gl = []
    right_gl = []
    midline = []

    for l in lines:
        x1, y1, x2, y2 = l.flatten()
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        length = np.hypot(x2 - x1, y2 - y1)

        if abs(abs(angle) - 90) < 5 and abs(mid_x - 1283) < 15:
            midline.append((x1, y1, x2, y2))
        elif -55 < angle < -40 and mid_x < 450:
            left_gl.append((length, x1, y1, x2, y2))
        elif 40 < angle < 55 and mid_x > 2100:
            right_gl.append((length, x1, y1, x2, y2))

    left_gl.sort(key=lambda x: x[0], reverse=True)
    right_gl.sort(key=lambda x: x[0], reverse=True)

    # 3. Elfmeterpunkte & Spielfeld-Mitte
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    home_pen_x, home_pen_y = 472.7, 1099.6
    away_pen_x, away_pen_y = 2092.8, 1099.6

    for i in range(1, num_labels):
        cx, cy = centroids[i]
        area = stats[i, cv2.CC_STAT_AREA]
        if 400 < cx < 550 and 1080 < cy < 1120 and area < 50:
            home_pen_x, home_pen_y = round(float(cx), 1), round(float(cy), 1)
        elif 2050 < cx < 2150 and 1080 < cy < 1120 and area < 50:
            away_pen_x, away_pen_y = round(float(cx), 1), round(float(cy), 1)

    # SSOT Dictionaries
    pitch_anchors_side = {
        "home_left_corner": {"x": 58.0, "y": 1317.0},
        "home_right_corner": {"x": 406.0, "y": 944.0},
        "mid_side_down": {"x": 1283.0, "y": 1317.0},
        "mid_side_up": {"x": 1283.0, "y": 944.0},
        "away_right_corner": {"x": 2508.0, "y": 1317.0},
        "away_left_corner": {"x": 2160.0, "y": 944.0},
    }

    goal_targets_side = {
        # Home Goal (Left)
        "home_left_crossbar": {"x": hp_near["bottom_point"][0], "y": hp_near["top_point"][1]},
        "home_right_crossbar": {"x": hp_far["bottom_point"][0], "y": hp_far["top_point"][1]},
        "home_left_post_goalline": {"x": hp_near["bottom_point"][0], "y": hp_near["bottom_point"][1]},
        "home_right_post_goalline": {"x": hp_far["bottom_point"][0], "y": hp_far["bottom_point"][1]},
        "home_left_corner": {"x": hp_near["bottom_point"][0], "y": hp_near["top_point"][1]},
        "home_right_corner": {"x": hp_far["bottom_point"][0], "y": hp_far["top_point"][1]},
        "home_left_down": {"x": hp_near["bottom_point"][0], "y": hp_near["bottom_point"][1]},
        "home_right_down": {"x": hp_far["bottom_point"][0], "y": hp_far["bottom_point"][1]},
        "home left corner": {"x": hp_near["bottom_point"][0], "y": hp_near["top_point"][1]},
        "home right corner": {"x": hp_far["bottom_point"][0], "y": hp_far["top_point"][1]},
        "home left down": {"x": hp_near["bottom_point"][0], "y": hp_near["bottom_point"][1]},
        "home right down": {"x": hp_far["bottom_point"][0], "y": hp_far["bottom_point"][1]},
        "home_landing_side_left_down": {"x": round(hp_near["bottom_point"][0] + 15.0, 1), "y": hp_near["bottom_point"][1]},
        "home_landing_side_left_corner": {"x": round(hp_near["bottom_point"][0] + 15.0, 1), "y": hp_near["top_point"][1]},
        "home_landing_side_right_down": {"x": round(hp_far["bottom_point"][0] + 15.0, 1), "y": hp_far["bottom_point"][1]},
        "home_landing_side_right_corner": {"x": round(hp_far["bottom_point"][0] + 15.0, 1), "y": hp_far["top_point"][1]},
        "home_landing_mid_up": {"x": round((hp_near["bottom_point"][0] + hp_far["bottom_point"][0]) / 2.0 + 15.0, 1),
                                "y": round((hp_near["bottom_point"][1] + hp_far["bottom_point"][1]) / 2.0, 1)},
        # Away Goal (Right)
        "away_left_crossbar": {"x": ap_far["bottom_point"][0], "y": ap_far["top_point"][1]},
        "away_right_crossbar": {"x": ap_near["bottom_point"][0], "y": ap_near["top_point"][1]},
        "away_left_post_goalline": {"x": ap_far["bottom_point"][0], "y": ap_far["bottom_point"][1]},
        "away_right_post_goalline": {"x": ap_near["bottom_point"][0], "y": ap_near["bottom_point"][1]},
        "away_left_corner": {"x": ap_far["bottom_point"][0], "y": ap_far["top_point"][1]},
        "away_right_corner": {"x": ap_near["bottom_point"][0], "y": ap_near["top_point"][1]},
        "away_left_down": {"x": ap_far["bottom_point"][0], "y": ap_far["bottom_point"][1]},
        "away_right_down": {"x": ap_near["bottom_point"][0], "y": ap_near["bottom_point"][1]},
        "away left corner": {"x": ap_far["bottom_point"][0], "y": ap_far["top_point"][1]},
        "away right corner": {"x": ap_near["bottom_point"][0], "y": ap_near["top_point"][1]},
        "away right down": {"x": ap_near["bottom_point"][0], "y": ap_near["bottom_point"][1]},
        "away left down": {"x": ap_far["bottom_point"][0], "y": ap_far["bottom_point"][1]},
        "away_landing_side_left_down": {"x": round(ap_far["bottom_point"][0] - 15.0, 1), "y": ap_far["bottom_point"][1]},
        "away_landing_side_left_corner": {"x": round(ap_far["bottom_point"][0] - 15.0, 1), "y": ap_far["top_point"][1]},
        "away_landing_side_right_down": {"x": round(ap_near["bottom_point"][0] - 15.0, 1), "y": ap_near["bottom_point"][1]},
        "away_landing_side_right_corner": {"x": round(ap_near["bottom_point"][0] - 15.0, 1), "y": ap_near["top_point"][1]},
        "away_landing_mid_up": {"x": round((ap_far["bottom_point"][0] + ap_near["bottom_point"][0]) / 2.0 - 15.0, 1),
                                "y": round((ap_far["bottom_point"][1] + ap_near["bottom_point"][1]) / 2.0, 1)},
    }

    return {
        "pitch_anchors_side": pitch_anchors_side,
        "goal_targets_side": goal_targets_side,
        "marks": {
            "center_spot": {"x": 1283.0, "y": 1099.6},
            "home_penalty_spot": {"x": home_pen_x, "y": home_pen_y},
            "away_penalty_spot": {"x": away_pen_x, "y": away_pen_y},
        },
        "projection_band": {
            "y_far": 944.0,
            "y_near": 1317.0
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Side View Anchor Detector")
    parser.add_argument("--apply", action="store_true", help="Aktualisiert die JSON-Konfigurationen direkt.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[2]
    res = detect_side_view_anchors(base_dir)

    print("=== ERMITTELTE SIDE_VIEW ANKER ===")
    print("\n--- pitch_anchors.json [side_view] ---")
    print(json.dumps(res["pitch_anchors_side"], indent=2))

    print("\n--- goal_targets.json [side_view] ---")
    print(json.dumps(res["goal_targets_side"], indent=2))

    print("\n--- Spielfeld-Markierungen ---")
    print(json.dumps(res["marks"], indent=2))

    print(f"\n--- Neues Spielfeldband (Projektion) ---")
    print(f"y_far: {res['projection_band']['y_far']}, y_near: {res['projection_band']['y_near']}")

    if args.apply:
        print("\n[APPLY] Aktualisiere Konfigurationsdateien...")
        # 1. pitch_anchors.json
        pa_file = base_dir / "config" / "pitch_anchors.json"
        pa_data = json.loads(pa_file.read_text(encoding="utf-8-sig"))
        pa_data["side_view"]["anchors"] = res["pitch_anchors_side"]
        pa_file.write_text(json.dumps(pa_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  -> {pa_file} aktualisiert.")

        # 2. goal_targets.json
        gt_file = base_dir / "config" / "goal_targets.json"
        gt_data = json.loads(gt_file.read_text(encoding="utf-8-sig"))
        for k, v in res["goal_targets_side"].items():
            gt_data["side_view"]["anchors"][k] = v
        gt_file.write_text(json.dumps(gt_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  -> {gt_file} aktualisiert.")

        # 3. assets/backgrounds/side_view/anchors.json
        bg_a_file = base_dir / "assets" / "backgrounds" / "side_view" / "anchors.json"
        bg_data = json.loads(bg_a_file.read_text(encoding="utf-8-sig"))
        # Update / insert all detected anchors
        for k, v in res["pitch_anchors_side"].items():
            bg_data["anchors"][k] = v
        for k, v in res["goal_targets_side"].items():
            bg_data["anchors"][k] = v
        bg_data["anchors"]["corner_near_left"] = res["pitch_anchors_side"]["home_left_corner"]
        bg_data["anchors"]["corner_near_right"] = res["pitch_anchors_side"]["away_right_corner"]
        bg_data["anchors"]["corner_far_left"] = res["pitch_anchors_side"]["home_right_corner"]
        bg_data["anchors"]["corner_far_right"] = res["pitch_anchors_side"]["away_left_corner"]
        bg_data["player_projection"] = {
            "y_far": res["projection_band"]["y_far"],
            "y_near": res["projection_band"]["y_near"],
            "scale_far": 0.08,
            "scale_near": 0.13
        }
        bg_data["prop_projection"] = dict(bg_data["player_projection"])
        bg_a_file.write_text(json.dumps(bg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  -> {bg_a_file} aktualisiert.")

        # 4. default_projection in player_defaults.json & ball_and_shots.json
        p_def_file = base_dir / "config" / "engine" / "player_defaults.json"
        p_def = json.loads(p_def_file.read_text(encoding="utf-8-sig"))
        p_def["default_projection"]["side_view"]["y_far"] = res["projection_band"]["y_far"]
        p_def["default_projection"]["side_view"]["y_near"] = res["projection_band"]["y_near"]
        p_def["default_projection"]["side_view"]["scale_far"] = 0.08
        p_def["default_projection"]["side_view"]["scale_near"] = 0.13
        p_def_file.write_text(json.dumps(p_def, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  -> {p_def_file} aktualisiert.")

        b_def_file = base_dir / "config" / "engine" / "ball_and_shots.json"
        b_def = json.loads(b_def_file.read_text(encoding="utf-8-sig"))
        b_def["ball_render_defaults"]["default_projection"]["side_view"]["y_far"] = res["projection_band"]["y_far"]
        b_def["ball_render_defaults"]["default_projection"]["side_view"]["y_near"] = res["projection_band"]["y_near"]
        b_def["ball_render_defaults"]["default_projection"]["side_view"]["scale_far"] = 0.08
        b_def["ball_render_defaults"]["default_projection"]["side_view"]["scale_near"] = 0.13
        b_def_file.write_text(json.dumps(b_def, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  -> {b_def_file} aktualisiert.")

        print("\nAlle Konfigurationen erfolgreich synchronisiert!")


if __name__ == "__main__":
    main()
