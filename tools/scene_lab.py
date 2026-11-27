#!/usr/bin/env python3
"""
OverTurbo Scene Lab (SOP Tool & Bundesliga Backtester)
======================================================
Interaktiver Szenen-Runner für standardisierte Vorlagen (Blueprints) & reale Bundesliga-Tore:

  python tools/scene_lab.py --list
  python tools/scene_lab.py --scenario through_ball_16m --view home_goal_view --preview
  python tools/scene_lab.py --scenario chip_over_gk --view side_view_home --render

StatsBomb 360 Open Data Backtesting:
  python tools/scene_lab.py --fetch-bundesliga
  python tools/scene_lab.py --match-id 3895167 --goal-index 0 --preview
  python tools/scene_lab.py --match-id 3895167 --goal-index 0 --view front_view --render
  python tools/scene_lab.py --match-id 3895167 --goal-index 0 --view side_view --render
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

# Projekt-Root zur Laufzeit auflösen
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.core.pitch import transform_timeline_between_views
from engine.pipeline.core.statsbomb_connector import StatsBombConnector
from config.path_resolver import load_paths_config

SCENARIOS_DIR = PROJECT_ROOT / "config" / "scenarios"
PATHS_JSON = PROJECT_ROOT / "config" / "paths_config.json"
paths_cfg = load_paths_config(PATHS_JSON)
jobs_root = Path(paths_cfg["jobs_root"])
output_dir = PROJECT_ROOT / "output"
output_dir.mkdir(parents=True, exist_ok=True)


def list_scenarios():
    print("\n=======================================================")
    print("📋 OVERTURBO SCENE LAB — VERFÜGBARE VORLAGEN (BLUEPRINTS)")
    print("=======================================================")
    if not SCENARIOS_DIR.exists():
        print("  Keine Vorlagen gefunden.")
        return

    files = sorted(SCENARIOS_DIR.glob("*.json"))
    if not files:
        print("  Keine Vorlagen gefunden.")
        return

    print(f"{'ID':<26} | {'TYP':<14} | {'TITEL'}")
    print("-" * 75)
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            sc_id = data.get("scenario_id", f.stem)
            ev_type = f"{data.get('event_type')}:{data.get('shot_modifier') or '-'}"
            title = data.get("title", "Kein Titel")
            print(f"{sc_id:<26} | {ev_type:<14} | {title}")
        except Exception as e:
            print(f"{f.stem:<26} | FEHLER         | {e}")
    print("=======================================================\n")


def fetch_bundesliga_matches():
    """
    Sucht und listet verfügbare Bundesliga-Spiele mit 360-Daten aus StatsBomb Open Data
    (insb. Spiele von VfB Stuttgart und Werder Bremen) inkl. aller erzielten Tore.
    """
    connector = StatsBombConnector(project_root=PROJECT_ROOT)
    print("\n==========================================================================================")
    print("⚽ STATSBOMB 360 OPEN DATA — BUNDESLIGA 2023/24 SPIELE (VfB STUTTGART & WERDER BREMEN)")
    print("==========================================================================================")
    matches = connector.list_bundesliga_matches(team_filter=["Stuttgart", "Bremen"])

    if not matches:
        print("  Keine Spiele gefunden oder Cache leer.")
        return

    for m in matches:
        mid = m["match_id"]
        date = m["match_date"]
        h_team = m["home_team"]
        a_team = m["away_team"]
        h_score = m["home_score"]
        a_score = m["away_score"]
        print(f"\n🏟️  Match {mid} ({date}): {h_team} {h_score} : {a_score} {a_team}")
        print(f"   Status 360: Verfügbar | Abruf: python tools/scene_lab.py --match-id {mid} --goal-index 0 --preview")

        try:
            goals = connector.extract_goal_sequences(mid)
            if not goals:
                print("   (Keine Tore im Spiel)")
            for g in goals:
                g_idx = g["goal_index"]
                time_s = g["time_str"]
                team = g["real_team"]
                scorer = g["real_scorer"]
                assist = g["real_assist"] or "Keine / Solo"
                shot_loc = g["shot_location"]
                target = g["target_slot"]
                ev_id = g["shot_id"]
                ff_p = len(g.get("freeze_frame_t0", []))
                ff_s = len(g.get("freeze_frame_t1", []))
                mapped_p = f"{g['shooter_id']} (Vorlage: {g['passer_id']})"
                print(
                    f"   ⚽ [Tor #{g_idx}] {time_s} | {team}: {scorer} (Assist: {assist}) "
                    f"-> Mapped: {mapped_p}\n"
                    f"      Koord: {shot_loc} -> {target} | 360 Snapshots: Vorlage={ff_p}, Schuss={ff_s} | Event: {ev_id}"
                )
        except Exception as e:
            print(f"   ⚠️ Tore konnten nicht geladen werden: {e}")

    print("\n==========================================================================================\n")


def load_scenario(scenario_id: str) -> Dict[str, Any]:
    file_path = SCENARIOS_DIR / f"{scenario_id}.json"
    if not file_path.exists():
        candidates = list(SCENARIOS_DIR.glob(f"*{scenario_id}*.json"))
        if candidates:
            file_path = candidates[0]
        else:
            raise FileNotFoundError(f"Szenario '{scenario_id}' in {SCENARIOS_DIR} nicht gefunden.")

    with open(file_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def parse_cli_override_value(raw_val: str) -> Any:
    """Parst einen CLI-Override-Wert sauber (inkl. negativer int/float-Zahlen und Booleans)."""
    v = str(raw_val).strip()
    vl = v.lower()
    if vl == "true":
        return True
    if vl == "false":
        return False
    if vl in ("none", "null"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def run_scenario_dict(
    raw: Dict[str, Any],
    scenario_id: str,
    view: str = "front_view",
    do_render: bool = False,
    overrides: Optional[List[str]] = None,
    custom_out_name: Optional[str] = None,
    celebration_closeup: bool = False,
    celebration_transition: str = "wipe",
):
    t_start = time.time()

    # CLI Overrides anwenden (z.B. shooter_id=kane oder start_x=-10.5)
    if overrides:
        for ov in overrides:
            if "=" in ov:
                k, v = ov.split("=", 1)
                raw[k.strip()] = parse_cli_override_value(v)

    title = raw.get("title", scenario_id)
    ev_type = raw.get("event_type", "open_play")
    modifier = raw.get("shot_modifier", "-")

    # Kamera Normalisierung (Weg A: Automatische TV-Broadcast-Parität)
    from engine.pipeline.core.event_ingest import resolve_broadcast_target_goal_side

    goal_side = raw.get("target_goal_side", "auto")
    if goal_side == "auto" or not goal_side:
        period = raw.get("period", 1)
        is_home = (raw.get("attacking_team") == raw.get("home_team"))
        goal_side = resolve_broadcast_target_goal_side(period, is_home)

    canonical_view = "home_goal_view"
    target_view = view
    if view in ("front_view", "front", "home_goal_view", "cam_front"):
        target_view = "home_goal_view"
        safe_view = "front_view"
    elif view in ("side_view", "side", "side_view_home", "side_view_away", "cam_side", "tv"):
        target_view = "side_view_away" if goal_side == "away" else "side_view_home"
        safe_view = "side_view"
    else:
        target_view = view
        safe_view = view.replace(":", "_")

    out_name = custom_out_name or f"scenelab_{scenario_id}_{safe_view}"
    job_id = f"lab_{scenario_id}_{int(time.time())}"

    print(f"\n=======================================================")
    print(f"🎬 OVERTURBO SCENE LAB: {scenario_id.upper()}")
    print(f"   Titel:  {title}")
    print(f"   Typ:    {ev_type} ({modifier}) | Kamera: {view} ({target_view})")
    print(f"   Output: {out_name}")
    print(f"=======================================================")

    # 1. Canonical Playbook Ingestion
    t_ingest_start = time.time()
    canonical_event = dict(raw)
    canonical_event["view"] = target_view
    canonical_event["target_goal_side"] = goal_side
    if celebration_closeup:
        canonical_event["celebration_closeup"] = True
        canonical_event["celebration_transition"] = celebration_transition
    payload = MatchEventPayload(**canonical_event)
    pb_dict = convert_match_event_to_playbook(payload, project_root=PROJECT_ROOT)
    ingest_ms = (time.time() - t_ingest_start) * 1000.0

    pb_dict["out_name"] = out_name

    print(f"  [1/4] Playbook kompiliert in {ingest_ms:.2f} ms")
    print(f"        Akteure: {pb_dict.get('cast')}")
    if pb_dict.get("freeze_frame_t1") or pb_dict.get("freeze_frames"):
        n_ff0 = len(pb_dict.get("freeze_frame_t0") or [])
        n_ff1 = len(pb_dict.get("freeze_frame_t1") or pb_dict.get("freeze_frame") or [])
        print(f"        StatsBomb 360 Snapshots aktiv: t0={n_ff0} Spieler, t1={n_ff1} Spieler")

    # 2. Timeline generieren
    t_tl_start = time.time()
    timeline = generate_timeline_from_playbook(pb_dict)

    # SSOT Pitch-Homographie Paritätstransformation nur falls Playbook in abweichender Ansicht vorlag
    if pb_dict.get("view") != target_view and target_view not in ("home_goal_view", "away_goal_view", "front_view", "front_home", "front_away"):
        print(f"  [2/4] Wende Pitch-Homographie auf Zielkamera '{target_view}' an...")
        timeline = transform_timeline_between_views(
            timeline,
            to_view=target_view,
            to_goal_side="away" if "away" in str(target_view).lower() else "home",
            paths_cfg=paths_cfg,
        )
        if "render" in timeline:
            timeline["render"]["out_name"] = out_name
    timeline["out_name"] = out_name

    tl_ms = (time.time() - t_tl_start) * 1000.0
    ge = timeline.get("goal_event", {})
    t_goal = ge.get("t_goal", 1.78)
    dist_m = ge.get("distance_m", 16.0)
    lbl = ge.get("finish_label", "TOR")
    print(f"  [2/4] Timeline berechnet in {tl_ms:.2f} ms")
    print(f"        Toreinschlag: {t_goal:.3f}s | Distanz: {dist_m:.1f}m ({lbl}) | Akteure: {len(timeline.get('entities', []))}")

    timeline_dir = jobs_root / "timelines" / "generated"
    timeline_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = timeline_dir / f"{job_id}.json"
    with open(timeline_path, "w", encoding="utf-8") as fp:
        json.dump(timeline, fp, indent=2)

    # 3. Action Jobs & Composite generieren
    print(f"  [3/4] Generiere Action-Jobs & Composite Job...")
    action_out = jobs_root / "action" / "generated" / job_id
    action_out.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        sys.executable, str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_action.py"),
        "--timeline", str(timeline_path),
        "--paths", str(PATHS_JSON),
        "--out_dir", str(action_out)
    ])

    comp_out = jobs_root / "composite" / "generated" / f"{job_id}_comp.json"
    comp_out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        sys.executable, str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_composite.py"),
        "--timeline", str(timeline_path),
        "--paths", str(PATHS_JSON),
        "--comp_out", str(comp_out)
    ])

    # 4. Rendering oder Schnelle Preview
    if do_render:
        print(f"  [4/4] Starte vollständiges FFmpeg MP4 Rendering...")
        subprocess.check_call([
            sys.executable, str(PROJECT_ROOT / "engine" / "worker_composite_layers.py"),
            "--job", str(comp_out),
            "--paths", str(PATHS_JSON)
        ])
        with open(comp_out, "r", encoding="utf-8") as fp:
            cdata = json.load(fp)
            out_mp4 = Path(cdata["out_mp4"])

        dest_mp4 = output_dir / f"{out_name}.mp4"
        if out_mp4.exists():
            shutil.copy2(out_mp4, dest_mp4)
            print(f"✅ Vollständiges Video generiert: {dest_mp4} ({dest_mp4.stat().st_size / 1024 / 1024:.2f} MB)")

        # Preview Frame extrahieren
        preview_png = output_dir / f"{out_name}_shot.png"
        subprocess.run([
            "ffmpeg", "-y", "-ss", "00:01.300",
            "-i", str(dest_mp4),
            "-vframes", "1",
            str(preview_png)
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if preview_png.exists():
            print(f"📸 Abnahme-Frame gespeichert: {preview_png}")
    else:
        print(f"  [4/4] Fast Preview Modus: Composite Job erfolgreich validiert!")
        print(f"        Job: {comp_out}")
        print(f"        (Nutze '--render', um das vollständige Video mit FFmpeg zu rendern)")

    print(f"⏱️ Fertig in {time.time() - t_start:.2f}s!\n")


def run_statsbomb_match_goal(
    match_id: Union[int, str],
    goal_index: int = 0,
    view: str = "front_view",
    do_render: bool = False,
    overrides: Optional[List[str]] = None,
    custom_out_name: Optional[str] = None,
    target_goal_side: Optional[str] = None,
    celebration_closeup: bool = False,
    celebration_transition: str = "wipe",
):
    connector = StatsBombConnector(project_root=PROJECT_ROOT)
    goals = connector.extract_goal_sequences(match_id)
    if not goals:
        raise ValueError(f"Keine Tore für Match-ID {match_id} gefunden.")
    if goal_index >= len(goals):
        raise IndexError(f"Tor-Index {goal_index} nicht verfügbar. Match hat {len(goals)} Tore (Index 0..{len(goals)-1}).")

    goal_seq = goals[goal_index]
    if target_goal_side:
        goal_seq["target_goal_side"] = target_goal_side
    payload = connector.build_match_event_payload(goal_seq)
    raw = payload.model_dump()
    raw["title"] = f"StatsBomb Bundesliga: {goal_seq['real_scorer']} ({goal_seq['real_team']} {goal_seq['time_str']})"

    scenario_id = f"statsbomb_{match_id}_g{goal_index}"
    run_scenario_dict(
        raw=raw,
        scenario_id=scenario_id,
        view=view,
        do_render=do_render,
        overrides=overrides,
        custom_out_name=custom_out_name,
        celebration_closeup=celebration_closeup,
        celebration_transition=celebration_transition,
    )


def main():
    parser = argparse.ArgumentParser(description="OverTurbo Scene Lab & Bundesliga Backtesting")
    parser.add_argument("--list", action="store_true", help="Alle Vorlagen auflisten")
    parser.add_argument("--fetch-bundesliga", action="store_true", help="Bundesliga 2023/24 Spiele und Tore aus StatsBomb 360 Open Data auflisten")
    parser.add_argument("--scenario", "-s", type=str, default=None, help="Szenario-ID (z. B. through_ball_16m, chip_over_gk, real_bundesliga_stuttgart_goal)")
    parser.add_argument("--match-id", "-m", type=str, default=None, help="StatsBomb Match-ID für Backtesting (z. B. 3895167)")
    parser.add_argument("--goal-index", "-g", type=int, default=0, help="Tor-Index im Match (Standard: 0)")
    parser.add_argument("--view", "-v", type=str, default="front_view", help="Kameraperspektive (front_view, side_view, home_goal_view, side_view_home, side_view_away)")
    parser.add_argument("--target-goal-side", type=str, choices=["auto", "home", "away"], default=None, help="TV-Angriffsseite ('home' = linkes Tor, 'away' = rechtes Tor, 'auto' = echte Halbzeit-Parität)")
    parser.add_argument("--render", action="store_true", help="Vollständiges 9:16 Broadcast-Video mit FFmpeg rendern")
    parser.add_argument("--preview", action="store_true", help="Schnelle Validierung & Composite Erstellung")
    parser.add_argument("--out-name", type=str, default=None, help="Benutzerdefinierter Name für die Video-Ausgabedatei")
    parser.add_argument("--override", "-o", action="append", help="Parameter-Override (z. B. -o shooter_id=kane)")
    parser.add_argument("--celebration-closeup", action="store_true", help="Paket E1: Broadcast-Wipe & Frontal-Close-Up nach dem Tor aktivieren")
    parser.add_argument("--celebration-transition", type=str, choices=["wipe", "hard_cut"], default="wipe", help="Übergang zum Torjubel-Close-Up (wipe oder hard_cut)")

    args = parser.parse_args()

    if args.fetch_bundesliga:
        fetch_bundesliga_matches()
        return

    if args.match_id:
        run_statsbomb_match_goal(
            match_id=args.match_id,
            goal_index=args.goal_index,
            view=args.view,
            do_render=args.render,
            overrides=args.override,
            custom_out_name=args.out_name,
            target_goal_side=args.target_goal_side,
            celebration_closeup=args.celebration_closeup,
            celebration_transition=args.celebration_transition,
        )
        return

    if args.list or not args.scenario:
        list_scenarios()
        if not args.scenario:
            return

    raw = load_scenario(args.scenario)
    if args.target_goal_side:
        raw["target_goal_side"] = args.target_goal_side

    run_scenario_dict(
        raw=raw,
        scenario_id=args.scenario,
        view=args.view,
        do_render=args.render,
        overrides=args.override,
        custom_out_name=args.out_name,
        celebration_closeup=args.celebration_closeup,
        celebration_transition=args.celebration_transition,
    )


if __name__ == "__main__":
    main()
