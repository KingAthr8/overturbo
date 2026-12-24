#!/usr/bin/env python3
"""
Batch-Renderer für die 7 neuen Act-2-Closeup-Jubel-Animationen (`CAM_front` only, `face_mode=stylized`).

Beispiele:
  # Smoke-Test (1 Spieler, 7 Actions, nur CAM_front):
  python scripts/render_celebrations_batch.py --clubs schalke_04 --players karaman

  # Gesamt-Batch nach Ablegen von VfB Stuttgart & Union Berlin (7 Actions x 18 Klubs x 14 Core-Feldspieler x CAM_front):
  python scripts/render_celebrations_batch.py --all-clubs --kit home
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.pipeline.core.action_library import (
    get_front_cam_celebrations,
    has_rendered_action_sprite,
)

CELEBRATION_ACTIONS: List[str] = list(get_front_cam_celebrations(project_root=ROOT))


def _find_blender_exe(override: str = "") -> Path:
    if override and Path(override).is_file():
        return Path(override)
    cands = [
        Path(r"C:\tools\Blender Foundation\Blender 5.0\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"),
        Path(r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"),
    ]
    try:
        from config.path_resolver import load_paths_config
        pcfg = load_paths_config(ROOT / "config" / "paths_config.json")
        if pcfg.get("blender_exe"):
            cands.insert(0, Path(pcfg["blender_exe"]))
    except Exception:
        pass
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError("blender.exe nicht gefunden! Bitte per --blender-exe angeben.")


def _get_core_field_players(club_id: str) -> List[str]:
    cfg_path = ROOT / "config" / "clubs" / f"{club_id}.json"
    if not cfg_path.is_file():
        return []
    data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    roster = data.get("roster") or {}
    gks = {str(p).strip().lower() for p in (roster.get("goalkeepers") or [])}
    sq = data.get("squad") or {}
    if sq.get("gk"):
        gks.add(str(sq["gk"]).strip().lower())

    out: List[str] = []
    for p in (roster.get("field_players") or []):
        pid = str(p).strip().lower()
        if pid and pid not in gks and pid not in out:
            out.append(pid)
    return out


def _is_cached(
    club_id: str,
    kit_id: str,
    player_id: str,
    action_id: str,
    project_root: Path = ROOT,
    face_mode: str = "stylized",
) -> bool:
    return has_rendered_action_sprite(
        project_root=project_root,
        club_id=club_id,
        kit_id=kit_id,
        player_id=player_id,
        action_id=action_id,
        view="CAM_front",
        face_mode=face_mode,
    )


def build_player_celebration_tasks(
    club_id: str,
    player_id: str,
    base_actions: List[str],
    project_root: Path = ROOT,
) -> List[str]:
    """
    Erzeugt die Action-Liste für genau einen Spieler (CAM_front only).
    Ist in der player.json ein exklusives `signature_celebration` hinterlegt, wird es
    ausschließlich für diesen einen Spieler ergänzt (nicht für alle anderen Spieler).
    """
    if str(project_root / "engine") not in sys.path:
        sys.path.insert(0, str(project_root / "engine"))
    from pipeline.core.celebration_closeup import load_player_celebration_prefs

    tasks = list(base_actions)
    prefs = load_player_celebration_prefs(club_id, player_id, project_root=project_root)
    sig = prefs.get("signature_celebration")
    if sig and sig not in tasks:
        tasks.append(sig)
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser(description="Render 7 Act-2 celebration actions (CAM_front only, stylized)")
    ap.add_argument("--clubs", default="", help="Komma-getrennte Club-IDs (z.B. schalke_04,werder_bremen)")
    ap.add_argument("--all-clubs", action="store_true", help="Alle Klubs aus config/clubs/*.json rendern")
    ap.add_argument("--players", default="", help="Optional: Komma-getrennte Spieler-IDs (Default: alle Core-Feldspieler)")
    ap.add_argument("--kit", default="home", help="Kit-ID (Default: home)")
    ap.add_argument("--actions", default=",".join(CELEBRATION_ACTIONS), help="Komma-getrennte Action-IDs")
    ap.add_argument("--blender-exe", default="", help="Pfad zu blender.exe")
    ap.add_argument("--force", action="store_true", help="Auch bereits gecachte CAM_front Actions neu rendern")
    ap.add_argument("--dry-run", action="store_true", help="Nur Plan ausgeben, nichts rendern")
    args = ap.parse_args()

    actions = [a.strip() for a in args.actions.split(",") if a.strip()]
    if args.all_clubs:
        clubs = sorted(p.stem for p in (ROOT / "config" / "clubs").glob("*.json"))
    elif args.clubs:
        clubs = [c.strip().lower() for c in args.clubs.split(",") if c.strip()]
    else:
        print("[ERROR] Bitte --clubs <id> oder --all-clubs angeben.", file=sys.stderr)
        return 2

    player_filter = {p.strip().lower() for p in args.players.split(",") if p.strip()} if args.players else None
    blender_exe = _find_blender_exe(args.blender_exe)
    blend_file = ROOT / "blender" / "player.blend"
    run_job_py = ROOT / "engine" / "run_job.py"
    paths_json = ROOT / "config" / "paths_config.json"
    scene_json = ROOT / "config" / "scene_map.json"

    total_jobs = 0
    total_rendered = 0
    for club_id in clubs:
        players = _get_core_field_players(club_id)
        if player_filter is not None:
            players = [p for p in players if p in player_filter] or sorted(player_filter)
        for pid in players:
            player_actions = build_player_celebration_tasks(club_id, pid, actions, project_root=ROOT)
            pending = [a for a in player_actions if args.force or not _is_cached(club_id, args.kit, pid, a)]
            if not pending:
                print(f"[SKIP] {club_id}/{args.kit}/{pid}: alle {len(player_actions)} Actions bereits gecacht.", flush=True)
                continue
            total_jobs += 1
            print(f"[RENDER] {club_id}/{args.kit}/{pid}: {len(pending)} Actions ({', '.join(pending)}) [CAM_front]", flush=True)
            if args.dry_run:
                continue

            job_payload = {
                "club_id": club_id,
                "kit_id": args.kit,
                "player_id": pid,
                "action_ids": pending,
                "views": ["CAM_front"],
                "face_mode": "stylized",
                "output_format": "WEBP",
            }
            fd, job_path = tempfile.mkstemp(prefix=f"celeb_{club_id}_{pid}_", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(job_payload, f, indent=2)
                cmd = [
                    str(blender_exe),
                    "--background",
                    "--factory-startup",
                    str(blend_file),
                    "--python",
                    str(run_job_py),
                    "--",
                    "--job",
                    job_path,
                    "--paths",
                    str(paths_json),
                    "--scene",
                    str(scene_json),
                ]
                env = dict(os.environ)
                env["PYTHONIOENCODING"] = "utf-8"
                env["OVERTURBO_FACE_MODE"] = "stylized"
                res = subprocess.run(cmd, env=env)
                if res.returncode != 0:
                    print(f"[ERROR] Blender exited rc={res.returncode} für {club_id}/{pid}", file=sys.stderr)
                    return int(res.returncode)
                total_rendered += len(pending)
            finally:
                if os.path.exists(job_path):
                    try:
                        os.remove(job_path)
                    except OSError:
                        pass

    print(f"\n[DONE] Spieler-Batches: {total_jobs} | Gerenderte Action-Slots (CAM_front): {total_rendered}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
