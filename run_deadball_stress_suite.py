import argparse
import json
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(r"C:\overturbo")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ENGINE_DIR = ROOT / "engine"
for p in (str(ROOT), str(ENGINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

SCENARIO_DIR = ROOT / "config" / "scenarios" / "deadball_stress"
BASE_SCENARIO_DIR = ROOT / "config" / "scenarios"
API_URL = "http://localhost:8000/api/v1/playbook"

COMMON = {
    "coord_system": "statsbomb_120_80",
    "outcome": "goal",
    "goalkeeper_id": "flekken",
    "defender_id": "tapsoba",
    "home_team": "bayern_muenchen",
    "away_team": "bayer_leverkusen",
    "attacking_team": "bayern_muenchen",
    "defending_team": "bayer_leverkusen",
    "home_kit": "home",
    "away_kit": "home",
    "aspect_ratio": "9:16",
    "ambient_crowd": "full",
    "broadcast_overlay_style": "bundesliga_creator",
    "celebration_closeup": True,
    "celebration_transition": "wipe",
    "commentary_enabled": False,
}

DERBY_PLAYER_IDS = {
    "kane": "fullkrug",
    "kimmich": "njinmah",
    "olise": "weiser",
    "musiala": "dinkci",
    "tah": "friedl",
    "flekken": "fernandes",
    "tapsoba": "bornauw",
    "fullkrug": "fullkrug",
    "njinmah": "njinmah",
    "weiser": "weiser",
    "dinkci": "dinkci",
    "friedl": "friedl",
    "lynen": "lynen",
    "grull": "grull",
    "pieper": "pieper",
    "fernandes": "fernandes",
    "bornauw": "bornauw",
    "torunarigha": "torunarigha",
    "muheim": "muheim",
}

DERBY_NAME_REPLACEMENTS = {
    "Bayern": "Werder Bremen",
    "Leverkusen": "Hamburger SV",
    "Flekken": "Fernandes",
    "Tapsoba": "Bornauw",
    "Kimmich": "Njinmah",
    "Olise": "Weiser",
    "Musiala": "Dinkci",
    "Tah": "Friedl",
    "Kane": "Füllkrug",
}

DERBY_PLAYER_FIELDS = (
    "shooter_id",
    "passer_id",
    "goalkeeper_id",
    "defender_id",
    "initial_shooter_id",
)

DERBY_TEXT_FIELDS = ("title", "description", "ticker_text")


def apply_derby_mapping(raw: dict) -> dict:
    mapped = dict(raw)
    for field in DERBY_PLAYER_FIELDS:
        player_id = mapped.get(field)
        if player_id is None:
            continue
        if player_id not in DERBY_PLAYER_IDS:
            raise ValueError(f"Nicht unterstützte Derby-Spieler-ID in {field}: {player_id}")
        mapped[field] = DERBY_PLAYER_IDS[player_id]

    mapped.update({
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "attacking_team": "werder_bremen",
        "defending_team": "hamburger_sv",
    })

    for field in DERBY_TEXT_FIELDS:
        text = mapped.get(field)
        if not isinstance(text, str):
            continue
        for old, new in DERBY_NAME_REPLACEMENTS.items():
            text = text.replace(old, new)
        mapped[field] = text
    return mapped


STRESS_SCENARIOS = [
    # --- PENALTIES ---
    {
        **COMMON,
        "scenario_id": "deadball_08_penalty_panenka_middle",
        "title": "Deadball 08: Elfmeter zentral halbhoch (Kane)",
        "description": "FotMob-Ticker: Kane bleibt eiskalt und schiebt den Strafstoß zentral halbhoch ins Netz, Flekken springt ins Eck.",
        "ticker_text": "Kane bleibt eiskalt und schiebt den Strafstoß zentral halbhoch ins Netz, Flekken springt ins Eck.",
        "event_type": "penalty",
        "play_pattern": "penalty",
        "start_x": 108.0, "start_y": 40.0, "end_x": 120.0, "end_y": 40.0,
        "goal_mouth_y": 40.0, "goal_mouth_z": 1.55,
        "target": "goal_middle_high",
        "shooter_id": "kane", "body_part": "right_foot", "finish_type": "finesse",
        "xg": 0.79, "view": "front_view", "score_home": 0, "score_away": 0, "minute": "12",
    },
    {
        **COMMON,
        "scenario_id": "deadball_09_penalty_top_left_power",
        "title": "Deadball 09: Elfmeter oben links Vollspann (Kimmich)",
        "description": "FotMob-Ticker: Kimmich jagt den Elfmeter mit rechts unhaltbar in den linken oberen Winkel.",
        "ticker_text": "Kimmich jagt den Elfmeter mit rechts unhaltbar in den linken oberen Winkel.",
        "event_type": "penalty",
        "play_pattern": "penalty",
        "start_x": 108.0, "start_y": 40.0, "end_x": 120.0, "end_y": 36.6,
        "goal_mouth_y": 36.6, "goal_mouth_z": 2.25,
        "target": "goal_left_corner",
        "shooter_id": "kimmich", "body_part": "right_foot", "finish_type": "powershot",
        "xg": 0.79, "view": "front_view", "score_home": 1, "score_away": 1, "minute": "55",
    },
    {
        **COMMON,
        "scenario_id": "deadball_10_penalty_rebound_cross_leftfoot",
        "title": "Deadball 10: Elfmeter + Abpraller über Kreuz (Kimmich -> Olise)",
        "description": "FotMob-Ticker: Flekken pariert Kimmichs Strafstoß nach rechts, doch Olise rauscht heran und schiebt den Abpraller mit links flach ins linke Eck.",
        "ticker_text": "Flekken pariert Kimmichs Strafstoß nach rechts, doch Olise rauscht heran und schiebt den Abpraller mit links flach ins linke Eck.",
        "event_type": "penalty",
        "play_pattern": "penalty",
        "start_x": 108.0, "start_y": 40.0, "end_x": 113.0, "end_y": 37.5,
        "goal_mouth_y": 36.8, "goal_mouth_z": 0.30,
        "target": "goal_left_down",
        "is_rebound": True, "initial_shot_outcome": "gk_block",
        "initial_shooter_id": "kimmich", "initial_body_part": "right_foot",
        "initial_target": "goal_right_down", "gk_behavior": "block",
        "shooter_id": "olise", "body_part": "left_foot", "shot_modifier": "rebound_gk", "finish_type": "tap_in",
        "xg": 0.79, "view": "front_view", "score_home": 2, "score_away": 1, "minute": "79",
    },
    # --- FREEKICKS ---
    {
        **COMMON,
        "scenario_id": "deadball_11_freekick_direct_17m_short_corner",
        "title": "Deadball 11: Direkter Freistoß 17,5m kurze Ecke (Kane)",
        "description": "FotMob-Ticker: Freistoß aus 17,5 Metern halblinks: Kane zirkelt den Ball mit rechts frech über die Mauer in die kurze linke Ecke.",
        "ticker_text": "Freistoß aus 17,5 Metern halblinks: Kane zirkelt den Ball mit rechts frech über die Mauer in die kurze linke Ecke.",
        "event_type": "freekick",
        "play_pattern": "from_free_kick",
        "start_x": 101.0, "start_y": 32.0, "end_x": 120.0, "end_y": 36.7,
        "goal_mouth_y": 36.7, "goal_mouth_z": 2.10,
        "target": "goal_left_corner",
        "shooter_id": "kane", "body_part": "right_foot", "shot_modifier": "curveshoot",
        "xg": 0.14, "view": "front_view", "score_home": 0, "score_away": 0, "minute": "21",
    },
    {
        **COMMON,
        "scenario_id": "deadball_12_freekick_direct_31m_power_low",
        "title": "Deadball 12: Direkter Freistoß 31m Distanz-Hammer (Kimmich)",
        "description": "FotMob-Ticker: Gewaltschuss aus 31 Metern! Kimmich zieht zentral mit voller Wucht ab und versenkt den Ball flach im rechten unteren Eck.",
        "ticker_text": "Gewaltschuss aus 31 Metern! Kimmich zieht zentral mit voller Wucht ab und versenkt den Ball flach im rechten unteren Eck.",
        "event_type": "freekick",
        "play_pattern": "from_free_kick",
        "start_x": 86.0, "start_y": 40.5, "end_x": 120.0, "end_y": 43.3,
        "goal_mouth_y": 43.3, "goal_mouth_z": 0.25,
        "target": "goal_right_down",
        "shooter_id": "kimmich", "body_part": "right_foot", "shot_modifier": "power", "finish_type": "powershot",
        "xg": 0.04, "view": "front_view", "score_home": 1, "score_away": 0, "minute": "37",
    },
    {
        **COMMON,
        "scenario_id": "deadball_13_freekick_direct_tight_angle_left",
        "title": "Deadball 13: Freistoß spitzer Winkel links 22m (Olise)",
        "description": "FotMob-Ticker: Aus extrem spitzem Winkel von links zirkelt Olise den Freistoß mit dem linken Fuß an allen vorbei ins lange rechte obere Eck.",
        "ticker_text": "Aus extrem spitzem Winkel von links zirkelt Olise den Freistoß mit dem linken Fuß an allen vorbei ins lange rechte obere Eck.",
        "event_type": "freekick",
        "play_pattern": "from_free_kick",
        "start_x": 98.0, "start_y": 16.0, "end_x": 120.0, "end_y": 43.4,
        "goal_mouth_y": 43.4, "goal_mouth_z": 2.15,
        "target": "goal_right_corner",
        "shooter_id": "olise", "body_part": "left_foot", "shot_modifier": "curveshoot",
        "xg": 0.06, "view": "front_view", "score_home": 0, "score_away": 1, "minute": "44",
    },
    {
        **COMMON,
        "scenario_id": "deadball_14_freekick_layoff_low_left",
        "title": "Deadball 14: Freistoß-Variante abgelegt 23m (Musiala -> Kane)",
        "description": "FotMob-Ticker: Clevere Variante! Musiala tippt den Freistoß aus 23 Metern kurz quer ab, Kane zieht sofort mit rechts flach ins linke Eck ab.",
        "ticker_text": "Clevere Variante! Musiala tippt den Freistoß aus 23 Metern kurz quer ab, Kane zieht sofort mit rechts flach ins linke Eck ab.",
        "event_type": "freekick",
        "play_pattern": "from_free_kick",
        "start_x": 95.0, "start_y": 34.0, "end_x": 120.0, "end_y": 36.8,
        "goal_mouth_y": 36.8, "goal_mouth_z": 0.35,
        "target": "goal_left_down",
        "passer_id": "musiala", "shooter_id": "kane", "body_part": "right_foot",
        "shot_modifier": "layoff", "finish_type": "powershot",
        "xg": 0.09, "view": "front_view", "score_home": 1, "score_away": 1, "minute": "62",
    },
    {
        **COMMON,
        "scenario_id": "deadball_15_freekick_cross_left_far_post_volley",
        "title": "Deadball 15: Freistoßflanke links 34m + Volley (Olise -> Kane)",
        "description": "FotMob-Ticker: Freistoßflanke aus dem linken Halbfeld (34m): Olise chippt den Ball mit links an den langen Pfosten, Kane trifft ihn per Volley flach rechts unten.",
        "ticker_text": "Freistoßflanke aus dem linken Halbfeld (34m): Olise chippt den Ball mit links an den langen Pfosten, Kane trifft ihn per Volley flach rechts unten.",
        "event_type": "freekick",
        "play_pattern": "from_free_kick",
        "start_x": 86.0, "start_y": 18.0, "end_x": 113.0, "end_y": 45.0,
        "goal_mouth_y": 43.2, "goal_mouth_z": 0.45,
        "target": "goal_right_down",
        "passer_id": "olise", "shooter_id": "kane", "body_part": "right_foot",
        "shot_modifier": "cross", "finish_type": "volley",
        "xg": 0.21, "view": "front_view", "score_home": 2, "score_away": 1, "minute": "71",
    },
    # --- CORNERS ---
    {
        **COMMON,
        "scenario_id": "deadball_16_corner_left_far_post_header",
        "title": "Deadball 16: Ecke von links + Kopfball langer Pfosten (Kimmich -> Tah)",
        "description": "FotMob-Ticker: Ecke von links durch Kimmich an den langen Pfosten, Tah steigt hoch und köpft wuchtig ins rechte untere Eck ein.",
        "ticker_text": "Ecke von links durch Kimmich an den langen Pfosten, Tah steigt hoch und köpft wuchtig ins rechte untere Eck ein.",
        "event_type": "corner",
        "play_pattern": "from_corner",
        "corner_side": "left",
        "start_x": 120.0, "start_y": 0.0, "end_x": 113.5, "end_y": 45.5,
        "goal_mouth_y": 43.2, "goal_mouth_z": 0.40,
        "target": "goal_right_down",
        "passer_id": "kimmich", "shooter_id": "tah", "body_part": "head", "finish_type": "header",
        "xg": 0.26, "view": "side_view", "score_home": 0, "score_away": 0, "minute": "15",
    },
    {
        **COMMON,
        "scenario_id": "deadball_17_corner_right_penalty_spot_volley",
        "title": "Deadball 17: Ecke von rechts + Volley am 11er (Kimmich -> Musiala)",
        "description": "FotMob-Ticker: Kimmich bringt die Ecke von rechts an den Elfmeterpunkt, Musiala nimmt die Kugel direkt per Volley und hämmert sie mittig unter die Latte.",
        "ticker_text": "Kimmich bringt die Ecke von rechts an den Elfmeterpunkt, Musiala nimmt die Kugel direkt per Volley und hämmert sie mittig unter die Latte.",
        "event_type": "corner",
        "play_pattern": "from_corner",
        "corner_side": "right",
        "start_x": 120.0, "start_y": 80.0, "end_x": 108.5, "end_y": 39.0,
        "goal_mouth_y": 40.0, "goal_mouth_z": 2.05,
        "target": "goal_middle_high",
        "passer_id": "kimmich", "shooter_id": "musiala", "body_part": "right_foot", "finish_type": "volley",
        "xg": 0.17, "view": "side_view", "score_home": 1, "score_away": 0, "minute": "48",
    },
    {
        **COMMON,
        "scenario_id": "deadball_18_corner_short_right_leftfoot_finesse",
        "title": "Deadball 18: Kurze Ecke von rechts + Linksfuß-Schlenzer (Kimmich -> Olise)",
        "description": "FotMob-Ticker: Bayern führt die Ecke von rechts kurz aus: Kimmich passt auf Olise, der von der rechten Strafraumkante nach innen zieht und mit links ins lange linke Eck schlenzt.",
        "ticker_text": "Bayern führt die Ecke von rechts kurz aus: Kimmich passt auf Olise, der von der rechten Strafraumkante nach innen zieht und mit links ins lange linke Eck schlenzt.",
        "event_type": "corner",
        "play_pattern": "from_corner",
        "corner_side": "right",
        "start_x": 120.0, "start_y": 80.0, "end_x": 103.5, "end_y": 54.0,
        "goal_mouth_y": 36.7, "goal_mouth_z": 2.00,
        "target": "goal_left_corner",
        "passer_id": "kimmich", "shooter_id": "olise", "body_part": "left_foot",
        "shot_modifier": "short_corner", "finish_type": "finesse",
        "xg": 0.13, "view": "side_view", "score_home": 2, "score_away": 1, "minute": "83",
    },
    {
        **COMMON,
        "scenario_id": "deadball_19_corner_right_rebound_tap_in",
        "title": "Deadball 19: Ecke von rechts + GK-Abpraller (Kane -> Musiala)",
        "description": "FotMob-Ticker: Nach Kimmichs Ecke von rechts wehrt Flekken Kanes Kopfball nur nach vorne ab, Musiala staubt aus vier Metern flach ins rechte Eck ab.",
        "ticker_text": "Nach Kimmichs Ecke von rechts wehrt Flekken Kanes Kopfball nur nach vorne ab, Musiala staubt aus vier Metern flach ins rechte Eck ab.",
        "event_type": "corner",
        "play_pattern": "from_corner",
        "corner_side": "right",
        "start_x": 120.0, "start_y": 80.0, "end_x": 116.0, "end_y": 41.5,
        "goal_mouth_y": 43.1, "goal_mouth_z": 0.25,
        "target": "goal_right_down",
        "is_rebound": True, "initial_shot_outcome": "gk_block",
        "initial_shooter_id": "kane", "initial_body_part": "head",
        "initial_target": "goal_middle_high", "gk_behavior": "block",
        "passer_id": "kimmich", "shooter_id": "musiala", "body_part": "right_foot",
        "shot_modifier": "rebound_gk", "finish_type": "tap_in",
        "xg": 0.45, "view": "side_view", "score_home": 3, "score_away": 1, "minute": "89",
    },
]


def generate_jsons(derby: bool = False) -> list[Path]:
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in STRESS_SCENARIOS:
        out_path = SCENARIO_DIR / f"{item['scenario_id']}.json"
        output_item = apply_derby_mapping(item) if derby else item
        out_path.write_text(json.dumps(output_item, indent=2, ensure_ascii=False), encoding="utf-8")
        paths.append(out_path)
    print(f"[OK] {len(paths)} Stress-JSONs gespeichert in: {SCENARIO_DIR}")
    return paths


def run_dryrun(json_paths: list[Path], use_3act: bool, derby: bool):
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines

    results = []
    for p in json_paths:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if derby:
            raw = apply_derby_mapping(raw)
        t0 = time.time()
        try:
            event = MatchEventPayload.model_validate(raw)
            pb = convert_match_event_to_playbook(event)
            if use_3act:
                tl12, tl3, meta = build_deadball_3act_timelines(
                    pb,
                    base_out_name=p.stem,
                    eff_face_mode="stylized",
                )
                info = f"3-Akt OK (act12={tl12.get('duration_sec', 0):.2f}s, act3={tl3.get('duration_sec', 0):.2f}s)"
            else:
                pb["face_mode"] = "stylized"
                tl = generate_timeline_from_playbook(pb)
                info = f"Timeline OK ({tl.get('duration_sec', 0):.2f}s)"
            results.append((p.stem, "OK", f"{time.time() - t0:.2f}s", info))
            print(f"  [OK]   {p.stem:<46} | {info}")
        except Exception as exc:
            results.append((p.stem, "FAIL", f"{time.time() - t0:.2f}s", str(exc)))
            print(f"  [FAIL] {p.stem:<46} | {exc}")
    return results


def run_render_via_api(json_paths: list[Path], use_3act: bool, timeout_sec: int, derby: bool):
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook

    results = []
    for p in json_paths:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if derby:
            raw = apply_derby_mapping(raw)
        t0 = time.time()
        print(f"\n>>> STARTE RENDER: {p.stem} ({'3-Akt' if use_3act else raw.get('view')})")
        try:
            event = MatchEventPayload.model_validate(raw)
            pb = convert_match_event_to_playbook(event)
            if hasattr(pb, "model_dump"):
                payload = pb.model_dump()
            elif hasattr(pb, "dict"):
                payload = pb.dict()
            else:
                payload = dict(pb)

            payload["face_mode"] = "stylized"
            if use_3act:
                payload["view"] = "front_to_closeup_to_goal_replay"
                payload["view_id"] = "front_to_closeup_to_goal_replay"
                camera = payload.get("camera")
                if not isinstance(camera, dict):
                    camera = {}
                    payload["camera"] = camera
                camera["view"] = "front_to_closeup_to_goal_replay"

            req = urllib.request.Request(
                API_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                out_video = body.get("video_url") or body.get("output_path") or "OK"
                dur = f"{time.time() - t0:.1f}s"
                results.append((p.stem, "OK", dur, str(out_video)))
                print(f"  [OK]   {p.stem} in {dur} -> {out_video}")
        except urllib.error.HTTPError as he:
            err_txt = he.read().decode("utf-8", errors="ignore")[:240]
            dur = f"{time.time() - t0:.1f}s"
            results.append((p.stem, f"HTTP {he.code}", dur, err_txt))
            print(f"  [FAIL] {p.stem} HTTP {he.code}: {err_txt}")
        except Exception as exc:
            dur = f"{time.time() - t0:.1f}s"
            results.append((p.stem, "FAIL", dur, str(exc)))
            print(f"  [FAIL] {p.stem}: {exc}")
    return results


def main():
    parser = argparse.ArgumentParser(description="OverTurbo Deadball Stress-Test Suite")
    parser.add_argument("--mode", choices=["generate", "dryrun", "render"], default="dryrun")
    parser.add_argument("--3act", dest="use_3act", action="store_true", help="Nutze 3-Akt Deadball + Goal-Replay")
    parser.add_argument("--include-base", action="store_true", help="Auch deadball_01..07 mit ausführen")
    parser.add_argument("--derby", action="store_true", help="Nordderby Werder Bremen vs. Hamburger SV")
    parser.add_argument("--filter", default="", help="Nur Szenarien, die diesen Text enthalten (z.B. 'corner' oder '14')")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout pro Render in Sekunden")
    args = parser.parse_args()

    paths = generate_jsons(args.derby)
    if args.include_base:
        paths = sorted(BASE_SCENARIO_DIR.glob("deadball_0[1-7]_*.json")) + paths
    if args.filter:
        paths = [p for p in paths if args.filter.lower() in p.stem.lower()]

    if args.mode == "generate":
        return

    print(f"\n=== STARTE {args.mode.upper()} ({len(paths)} Szenarien | 3-Akt={args.use_3act} | Derby={args.derby}) ===")
    if args.mode == "dryrun":
        results = run_dryrun(paths, args.use_3act, args.derby)
    else:
        results = run_render_via_api(paths, args.use_3act, args.timeout, args.derby)

    ok_cnt = sum(1 for r in results if r[1] == "OK")
    print(f"\n=== ERGEBNIS: {ok_cnt}/{len(results)} OK ===")
    report_path = SCENARIO_DIR / "stress_report.json"
    report_path.write_text(
        json.dumps([{"id": r[0], "status": r[1], "time": r[2], "info": r[3]} for r in results], indent=2),
        encoding="utf-8",
    )
    print(f"Report gespeichert: {report_path}")


if __name__ == "__main__":
    main()