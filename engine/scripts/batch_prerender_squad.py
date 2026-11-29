"""
engine/scripts/batch_prerender_squad.py

CLI Command Tool for Automated Squad Pre-Rendering across the 8-Camera Ring System.
Features:
  - 8-Camera Ring Support (default) with optional 4-camera fallback.
  - Role-based Action Partitioning (37 Outfield vs. 20 Goalkeeper actions).
  - Single-Session Player Batching (1 Blender boot per player, rendering in RAM).
  - Native RGBA-WebP Direct Output (96% disk space reduction).
  - Pre-flight Delta Audit (skips already rendered / up-to-date actions).
  - Dry-Run / Audit-Only mode for inspecting missing frames before rendering.

Usage Examples:
  python engine/scripts/batch_prerender_squad.py --audit --club werder_bremen --kit home
  python engine/scripts/batch_prerender_squad.py --club werder_bremen --kit away --dry-run
  python engine/scripts/batch_prerender_squad.py --club werder_bremen --kit home --player friedl --action tpose
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.path_resolver import load_paths_config
from engine.pipeline.core.action_library import (
    audit_player_action_library,
    get_actions_for_role,
    normalize_role,
)

STANDARD_8_CAMERAS = [
    "CAM_front",
    "CAM_front_left",
    "CAM_side_left",
    "CAM_back_left",
    "CAM_back",
    "CAM_back_right",
    "CAM_side_right",
    "CAM_front_right",
]

CARDINAL_4_CAMERAS = [
    "CAM_front",
    "CAM_back",
    "CAM_side_left",
    "CAM_side_right",
]


def resolve_club_roster(club_id: str, project_root: Path) -> Dict[str, Any]:
    """Loads club roster from config/clubs/<club_id>.json."""
    club_file = project_root / "config" / "clubs" / f"{club_id}.json"
    if not club_file.is_file():
        raise FileNotFoundError(f"Club config not found: {club_file}")
    with club_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_squad_player_ids(club_data: Dict[str, Any], role_filter: str = "all", project_root: Optional[Path] = None) -> List[str]:
    """Extracts player IDs from club roster, partitioned by role if requested."""
    roster = club_data.get("roster", {})
    squad = club_data.get("squad", {})
    club_id = club_data.get("club_id", "")
    
    # 1. Starting 11 players (squad)
    starting_gk = squad.get("gk")
    starting_field = []
    for pos_grp in ("defense", "midfield", "attack"):
        val = squad.get(pos_grp, [])
        if isinstance(val, list):
            for p in val:
                if p and p not in starting_field:
                    starting_field.append(str(p))

    role_filter = str(role_filter or "all").lower()
    if role_filter in ("starting11", "squad", "starters"):
        res = []
        if starting_gk:
            res.append(str(starting_gk))
        res.extend(starting_field)
        return res

    # 2. Collect all GKs
    gks: List[str] = []
    for g in roster.get("match_squad_gk") or roster.get("goalkeepers") or ([roster.get("gk")] if roster.get("gk") else []):
        if g and str(g) not in gks:
            gks.append(str(g))
    if starting_gk and str(starting_gk) not in gks:
        gks.append(str(starting_gk))

    # 3. Collect all field players
    field_players: List[str] = []
    # Starters first
    for p in starting_field:
        if p not in gks and p not in field_players:
            field_players.append(p)
    # Existing roster field_players
    for fp in roster.get("field_players", []):
        if fp and str(fp) not in gks and str(fp) not in field_players:
            field_players.append(str(fp))
    # Positions
    for pos_grp in ("defenders", "midfielders", "attackers"):
        for p in roster.get(pos_grp, []):
            if p and str(p) not in gks and str(p) not in field_players:
                field_players.append(str(p))
    # Takers
    for taker_key in ("freekick_taker", "penalty_taker", "captain"):
        p = roster.get(taker_key)
        if p and str(p) not in gks and str(p) not in field_players:
            field_players.append(str(p))

    # 4. Also check config/players/{club_id}
    root = project_root or PROJECT_ROOT
    if club_id and root:
        pdir = root / "config" / "players" / club_id
        if pdir.exists():
            for pf in sorted(pdir.glob("*.json")):
                pid = pf.stem
                if pid not in gks and pid not in field_players:
                    try:
                        with pf.open("r", encoding="utf-8") as f:
                            pcfg = json.load(f)
                        prole = str(pcfg.get("role") or "").lower()
                        ppos = str(pcfg.get("position") or "").upper()
                        if prole == "gk" or ppos in ("GK", "TW", "GOALKEEPER"):
                            if pid not in gks:
                                gks.append(pid)
                        else:
                            if pid not in field_players:
                                field_players.append(pid)
                    except Exception:
                        if pid not in field_players and pid not in gks:
                            field_players.append(pid)

    if role_filter == "gk":
        return gks
    elif role_filter == "outfield":
        return field_players
    return gks + field_players


def print_audit_report(club_id: str, kit_type: str, audits: List[Dict[str, Any]], cameras: List[str]):
    """Prints a formatted CLI summary table of the squad audit."""
    print("=" * 84)
    print(f"📊 OVERTURBO ACTION AUDIT: {club_id.upper()} ({kit_type.upper()}) — {len(cameras)} CAMERAS")
    print(f"   Kameras: {', '.join(cameras)}")
    print("=" * 84)
    print(f"{'Player ID':<16} {'Role':<10} {'Ready':<8} {'Missing':<8} {'Stale':<8} {'Frames Ready':<14} {'Status':<10}")
    print("-" * 84)

    total_actions_req = 0
    total_ready = 0
    total_missing = 0
    total_stale = 0
    total_frames_ready = 0
    total_frames_to_render = 0

    for a in audits:
        pid = a.get("player_id", "")
        role = a.get("role", "")
        r_cnt = a.get("ready_actions_count", 0)
        m_cnt = a.get("missing_actions_count", 0)
        s_cnt = a.get("stale_actions_count", 0)
        f_ready = a.get("total_frames_ready", 0)
        f_req = a.get("total_frames_required", 0)
        
        status_icon = "🟢 Ready" if (m_cnt == 0 and s_cnt == 0) else ("🟡 Partial" if r_cnt > 0 else "🔴 Missing")
        print(f"{pid:<16} {role:<10} {r_cnt:<8} {m_cnt:<8} {s_cnt:<8} {f'{f_ready}/{f_req}':<14} {status_icon:<10}")

        total_actions_req += a.get("total_actions", 0)
        total_ready += r_cnt
        total_missing += m_cnt
        total_stale += s_cnt
        total_frames_ready += f_ready
        total_frames_to_render += a.get("total_frames_to_render", 0)

    print("-" * 84)
    pct = round((total_ready / total_actions_req * 100.0) if total_actions_req > 0 else 100.0, 1)
    print(f"TOTAL: {len(audits)} Spieler | {total_ready}/{total_actions_req} Actions bereit ({pct}%) | {total_frames_to_render} Frames zu rendern")
    print("=" * 84)


def load_player_config_for_club(club_id: str, player_id: str, project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Laedt die Spieler-JSON fuer `player_id` aus `config/players/<club>` (Fallback `leagues/...`)."""
    root = project_root or PROJECT_ROOT
    candidates = [
        root / "config" / "players" / club_id / f"{player_id}.json",
        root / "leagues" / "bundesliga" / club_id / "configs" / "players" / f"{player_id}.json",
    ]
    for p in candidates:
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    for p in root.glob(f"leagues/**/{club_id}/configs/players/{player_id}.json"):
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


def resolve_effective_kit_for_player(
    player_cfg: Optional[Dict[str, Any]],
    kit_type: str = "home",
    kit_mode: Optional[str] = None,
) -> str:
    """
    Loest das effektive Trikot-Kit pro Spieler auf:
      - `kit_mode == 'home_plus_gk'`: Feldspieler -> `home`, Torhueter -> `gk_home`.
      - `kit_mode == 'away_plus_gk'`: Feldspieler -> `away`, Torhueter -> `gk_away`.
      - Default (`'auto'` / None): Feldspieler -> `kit_type`, Torhueter automatisch `gk_home`/`gk_away`.
    """
    cfg = player_cfg or {}
    is_gk = normalize_role(cfg.get("role") or cfg.get("position")) == "gk"
    mode = str(kit_mode or "auto").strip().lower()

    if mode == "home_plus_gk":
        return "gk_home" if is_gk else "home"
    if mode == "away_plus_gk":
        return "gk_away" if is_gk else "away"

    if is_gk:
        if kit_type in ("home", "default"):
            return "gk_home"
        if kit_type == "away":
            return "gk_away"
    return kit_type


def filter_pids_by_tier(
    club_id: str,
    pids: List[str],
    tier_filter: Optional[str] = None,
    project_root: Optional[Path] = None,
) -> List[str]:
    """Filtert Spieler-IDs nach `render_tier` (z.B. `core_15`)."""
    norm_tier = str(tier_filter or "").strip().lower()
    if not norm_tier or norm_tier == "all":
        return list(pids)

    root = project_root or PROJECT_ROOT
    matched: List[str] = []
    for pid in pids:
        pcfg = load_player_config_for_club(club_id, pid, project_root=root)
        p_tier = str(pcfg.get("render_tier") or "").strip().lower()
        if p_tier == norm_tier:
            matched.append(pid)
    return matched


def run_squad_prerender(
    club_id: str,
    kit_type: str = "home",
    player_filter: Optional[List[str]] = None,
    action_filter: Optional[List[str]] = None,
    role_filter: str = "all",
    tier_filter: Optional[str] = None,
    kit_mode: Optional[str] = None,
    cameras: Optional[List[str]] = None,
    delta: bool = True,
    force: bool = False,
    dry_run: bool = False,
    debug: bool = False,
    workers: int = 4,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes or simulates batch pre-rendering for a club squad.
    """
    root = project_root or PROJECT_ROOT
    paths_cfg = load_paths_config(root / "config" / "paths_config.json")
    effective_cams = cameras or STANDARD_8_CAMERAS

    club_data = resolve_club_roster(club_id, root)
    available_pids = get_squad_player_ids(club_data, role_filter=role_filter, project_root=root)

    if tier_filter:
        available_pids = filter_pids_by_tier(club_id, available_pids, tier_filter=tier_filter, project_root=root)

    if player_filter:
        target_pids = [p for p in player_filter if p in available_pids]
        if not target_pids:
            target_pids = player_filter
    else:
        target_pids = available_pids

    eff_kit_label = f"{kit_mode}" if (kit_mode and kit_mode != "auto") else kit_type
    tier_label = f" | Tier: {tier_filter}" if tier_filter else ""
    print(f"\n🔎 Starte Pre-Flight Audit für {club_id} ({eff_kit_label}{tier_label})...")
    audits: List[Dict[str, Any]] = []
    planned_jobs_by_player: Dict[str, List[str]] = {}
    target_kit_by_player: Dict[str, str] = {}

    for pid in target_pids:
        pcfg = load_player_config_for_club(club_id, pid, project_root=root)
        p_kit = resolve_effective_kit_for_player(pcfg, kit_type=kit_type, kit_mode=kit_mode)
        target_kit_by_player[pid] = p_kit

        p_audit = audit_player_action_library(
            club=club_id,
            kit=p_kit,
            player_id=pid,
            cameras=effective_cams,
            project_root=root,
            force=force,
        )
        audits.append(p_audit)

        eff_role = p_audit.get("role", "outfield")
        allowed = set(get_actions_for_role(eff_role))

        if action_filter:
            candidates = [a for a in action_filter if a in allowed]
        else:
            candidates = get_actions_for_role(eff_role)

        if delta and not force:
            to_render = set(p_audit.get("to_render_actions", []))
            act_jobs = [a for a in candidates if a in to_render]
        else:
            act_jobs = candidates

        if act_jobs:
            planned_jobs_by_player[pid] = act_jobs

    print_audit_report(club_id, kit_type, audits, effective_cams)

    total_actions_to_render = sum(len(acts) for acts in planned_jobs_by_player.values())
    print(f"\n📦 Geplante Render-Aufträge: {len(planned_jobs_by_player)} Spieler, {total_actions_to_render} Action-Pakete.")

    if total_actions_to_render == 0:
        print("🎉 Alle angeforderten Actions sind bereits vollständig gerendert!")
        return {
            "status": "completed",
            "club_id": club_id,
            "kit_type": kit_type,
            "total_actions": 0,
            "jobs": planned_jobs_by_player,
        }

    if dry_run:
        print("\n[DRY-RUN] Keine Renders ausgeführt. Job-Plan:")
        for pid, acts in planned_jobs_by_player.items():
            p_kit = target_kit_by_player.get(pid, kit_type)
            print(f"   ▶ {pid} [{p_kit}]: {len(acts)} Actions ({', '.join(acts[:5])}{'...' if len(acts) > 5 else ''})")
        return {
            "status": "dry_run",
            "club_id": club_id,
            "kit_type": kit_type,
            "kit_mode": kit_mode or "auto",
            "tier_filter": tier_filter,
            "total_actions": total_actions_to_render,
            "jobs": planned_jobs_by_player,
            "kits_by_player": target_kit_by_player,
        }

    # Execute Blender batches
    blender_exe = paths_cfg["blender_exe"]
    blend_file = paths_cfg["blend_files"]["action"]
    run_job_py = root / Path(paths_cfg["engine_run_py"])
    scene_map = root / Path(paths_cfg["scene_map_json"])
    jobs_dir = root / "jobs" / "action" / "generated" / f"cli_batch_{int(time.time())}"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    total_players = len(planned_jobs_by_player)
    concurrency = min(workers, total_players) if total_players > 0 else 1
    print(f"\n🚀 Starte Single-Session Player Batches mit Blender ({blender_exe})...")
    print(f"⚡ Multi-Worker-Turbo: {concurrency} parallele Blender-Instanzen!")

    def _render_worker(item):
        idx, pid, p_actions = item
        p_data = load_player_config_for_club(club_id, pid, project_root=root)
        target_kit = resolve_effective_kit_for_player(p_data, kit_type=kit_type, kit_mode=kit_mode)

        job_cfg = {
            "player_id": pid,
            "action_ids": p_actions,
            "club_id": club_id,
            "kit_id": target_kit,
            "views": effective_cams,
            "force": bool(force),
            "image_format": "webp",
        }
        job_file = jobs_dir / f"{pid}_batch.json"
        with job_file.open("w", encoding="utf-8") as f:
            json.dump(job_cfg, f, indent=2)

        cmd = [
            str(blender_exe),
            str(blend_file),
            "--background",
            "--factory-startup",
            "--python",
            str(run_job_py),
            "--",
            "--job",
            str(job_file),
            "--paths",
            str(root / "config" / "paths_config.json"),
            "--scene",
            str(scene_map),
        ]
        if debug:
            cmd.append("--debug")

        print(f"\n[Worker] 🎬 Starte Render {pid} ({len(p_actions)} Actions in {len(effective_cams)} Cams)...")
        b_env = dict(os.environ)
        b_env["PYTHONIOENCODING"] = "utf-8"
        t0 = time.time()
        ret = subprocess.run(cmd, env=b_env)
        elapsed = round(time.time() - t0, 2)
        if ret.returncode != 0:
            print(f"❌ Fehler bei Blender-Render für {pid} (Exit-Code: {ret.returncode})")
            return pid, False
        else:
            print(f"✅ {pid} erfolgreich in {elapsed}s gerendert!")
            return pid, True

    worker_items = [(idx, pid, acts) for idx, (pid, acts) in enumerate(planned_jobs_by_player.items(), 1)]
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(_render_worker, item) for item in worker_items]
        for f in as_completed(futures):
            f.result()

    print("\n🏁 Squad Pre-Render abgeschlossen!")
    return {
        "status": "success",
        "club_id": club_id,
        "kit_type": kit_type,
        "total_actions": total_actions_to_render,
        "jobs": planned_jobs_by_player,
    }


def main():
    parser = argparse.ArgumentParser(description="OverTurbo 8-Camera Squad Batch Pre-Render Tool")
    parser.add_argument("--club", required=True, help="Club ID (e.g. werder_bremen, vfb_stuttgart)")
    parser.add_argument("--kit", default="home", choices=["home", "away", "gk_home", "gk_away"], help="Kit type")
    parser.add_argument(
        "--kit-mode",
        default="auto",
        choices=["auto", "home_plus_gk", "away_plus_gk"],
        help="Kit-Regel pro Rolle: 'home_plus_gk' (outfield->home, gk->gk_home), 'away_plus_gk', oder 'auto'",
    )
    parser.add_argument("--player", help="Single player ID or comma-separated list of player IDs")
    parser.add_argument("--action", help="Single action ID or comma-separated list of action IDs")
    parser.add_argument("--role", default="all", choices=["all", "outfield", "gk", "starting11"], help="Role filter")
    parser.add_argument("--tier", default=None, help="Filtert strikt nach render_tier (z.B. 'core_15')")
    parser.add_argument("--starting11", action="store_true", help="Filter strictly to the 11 starting players in squad")
    parser.add_argument("--cameras", default="8way", help="'8way' (all 8 ring cameras), '4way' (cardinal only), or comma-separated list")
    parser.add_argument("--audit", action="store_true", help="Print audit report and exit without rendering")
    parser.add_argument("--dry-run", action="store_true", help="Simulate batch packaging without executing Blender")
    parser.add_argument("--workers", type=int, default=4, help="Number of concurrent Blender instances (default: 4)")
    parser.add_argument("--force", action="store_true", help="Force re-render even if cache is valid")
    parser.add_argument("--debug", action="store_true", help="Enable debug output in Blender")

    args = parser.parse_args()

    effective_role = "starting11" if args.starting11 else args.role

    if args.cameras == "8way":
        cams = STANDARD_8_CAMERAS
    elif args.cameras == "4way":
        cams = CARDINAL_4_CAMERAS
    else:
        cams = [c.strip() for c in args.cameras.split(",") if c.strip()]

    player_filter = [p.strip() for p in args.player.split(",") if p.strip()] if args.player else None
    action_filter = [a.strip() for a in args.action.split(",") if a.strip()] if args.action else None

    if args.audit:
        club_data = resolve_club_roster(args.club, PROJECT_ROOT)
        pids = get_squad_player_ids(club_data, role_filter=effective_role, project_root=PROJECT_ROOT)
        if args.tier:
            pids = filter_pids_by_tier(args.club, pids, tier_filter=args.tier, project_root=PROJECT_ROOT)
        if player_filter:
            pids = [p for p in pids if p in player_filter]
        audits = []
        for pid in pids:
            pcfg = load_player_config_for_club(args.club, pid, project_root=PROJECT_ROOT)
            p_kit = resolve_effective_kit_for_player(pcfg, kit_type=args.kit, kit_mode=args.kit_mode)
            audits.append(
                audit_player_action_library(
                    club=args.club,
                    kit=p_kit,
                    player_id=pid,
                    cameras=cams,
                    project_root=PROJECT_ROOT,
                    force=args.force,
                )
            )
        print_audit_report(args.club, args.kit_mode if args.kit_mode != "auto" else args.kit, audits, cams)
        return

    run_squad_prerender(
        club_id=args.club,
        kit_type=args.kit,
        player_filter=player_filter,
        action_filter=action_filter,
        role_filter=effective_role,
        tier_filter=args.tier,
        kit_mode=args.kit_mode,
        cameras=cams,
        delta=not args.force,
        force=args.force,
        dry_run=args.dry_run,
        debug=args.debug,
        workers=args.workers,
        project_root=PROJECT_ROOT,
    )


if __name__ == "__main__":
    main()
