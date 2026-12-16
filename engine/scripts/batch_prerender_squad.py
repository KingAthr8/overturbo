"""
engine/scripts/batch_prerender_squad.py

CLI Command Tool for Automated Squad Pre-Rendering across the 8-Camera Ring System.
Features:
  - 8-Camera Ring Support (default) with optional 4-camera fallback.
  - Role-based Action Partitioning (37 Outfield vs. 20 Goalkeeper actions).
  - Single-Session Player Batching (1 Blender boot per player, rendering in RAM).
  - Async RGBA-WebP Pipeline (RLE TARGA -> background `.venv` Pillow WebP q80).
  - CPU Thread-Oversubscription Control (`--threads-per-worker`, auto `-t N`).
  - Multi-Club Shared Worker Pool (`--clubs`) with Longest-Job-First (LJF) Queue.
  - Pre-flight Delta Audit (skips already rendered / up-to-date actions).
  - Dry-Run / Audit-Only mode for inspecting missing frames before rendering.

Usage Examples:
  python engine/scripts/batch_prerender_squad.py --audit --club werder_bremen --kit home
  python engine/scripts/batch_prerender_squad.py --club werder_bremen --kit away --dry-run
  python engine/scripts/batch_prerender_squad.py --clubs fc_augsburg borussia_dortmund --tier core_15 --kit-mode home_plus_gk --workers 5
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

from config.path_resolver import load_paths_config, normalize_face_mode
from engine.pipeline.core.action_library import (
    audit_player_action_library,
    get_action_views,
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


def parse_club_ids(
    club: Optional[str] = None,
    clubs: Optional[List[str]] = None,
) -> List[str]:
    """
    Parses `--club` and/or `--clubs` (space- and/or comma-separated) into an
    ordered, deduplicated list of club IDs.
    """
    raw: List[str] = []
    if club:
        raw.extend(part.strip() for part in str(club).split(",") if part.strip())
    if clubs:
        for token in clubs:
            raw.extend(part.strip() for part in str(token).split(",") if part.strip())

    out: List[str] = []
    seen = set()
    for cid in raw:
        key = cid.lower()
        if key not in seen:
            seen.add(key)
            out.append(cid)
    return out


def compute_threads_per_worker(
    workers: int,
    threads_per_worker: int = 0,
    cpu_count: Optional[int] = None,
) -> int:
    """
    Resolves the Blender `-t <N>` thread count per worker process.
    - `threads_per_worker > 0`: uses the exact requested thread cap (`-t N`).
    - `threads_per_worker == 0` (default): returns `0` (Blender Auto-Threads),
      which benchmarked faster on Blender 5.3 EEVEE + Vulkan than hard `-t 1`/`-t 2`
      clamping because TBB armature skinning & Vulkan draw-prep benefit from burst threads.
    - `threads_per_worker < 0` (e.g. `-1` = strict partition mode): divides available
      vCPUs evenly (`max(1, cpu_count // workers)`).
    """
    if threads_per_worker and int(threads_per_worker) > 0:
        return int(threads_per_worker)
    if threads_per_worker and int(threads_per_worker) < 0:
        avail = int(cpu_count) if (cpu_count and int(cpu_count) > 0) else (os.cpu_count() or 8)
        eff_workers = max(1, int(workers))
        return max(1, avail // eff_workers)
    return 0


def build_blender_worker_command(
    blender_exe: str | Path,
    blend_file: str | Path,
    run_job_py: str | Path,
    job_file: str | Path,
    paths_config_file: str | Path,
    scene_map_file: str | Path,
    threads_per_worker: int = 0,
    gpu_backend: str = "vulkan",
    debug: bool = False,
) -> List[str]:
    """Builds the deterministic `blender.exe` CLI invocation for a player batch job."""
    cmd = [
        str(blender_exe),
        str(blend_file),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
    ]
    norm_backend = str(gpu_backend or "").strip().lower()
    if norm_backend in ("vulkan", "opengl"):
        cmd.extend(["--gpu-backend", norm_backend])
    if threads_per_worker and int(threads_per_worker) > 0:
        cmd.extend(["-t", str(int(threads_per_worker))])
    cmd.extend(
        [
            "--python",
            str(run_job_py),
            "--",
            "--job",
            str(job_file),
            "--paths",
            str(paths_config_file),
            "--scene",
            str(scene_map_file),
        ]
    )
    if debug:
        cmd.append("--debug")
    return cmd


def split_tasks_into_action_chunks(
    tasks: List[Dict[str, Any]],
    max_actions_per_chunk: int = 0,
    workers: int = 1,
) -> List[Dict[str, Any]]:
    """
    Splits large per-player action batches into frame-balanced LPT action chunks so
    all parallel Blender workers stay saturated through the tail (e.g. a single
    remaining goalkeeper with 15-20 actions uses all 6 workers concurrently).
    Zero overlap: every action stays exclusively inside one chunk.
    """
    cap = int(max_actions_per_chunk or 0)
    if cap <= 0 or not tasks:
        return list(tasks)

    eff_workers = max(1, int(workers or 1))
    chunk_counts = [max(1, math.ceil(len(t.get("actions") or []) / cap)) for t in tasks]
    total_acts = sum(len(t.get("actions") or []) for t in tasks)
    target_total_chunks = min(total_acts, eff_workers)

    # If fewer total chunks than parallel workers, split the heaviest tasks further so all workers run concurrently
    while sum(chunk_counts) < target_total_chunks:
        expandable = [
            i for i, t in enumerate(tasks)
            if len(t.get("actions") or []) > chunk_counts[i]
        ]
        if not expandable:
            break
        best_idx = max(
            expandable,
            key=lambda i: (
                int(tasks[i].get("est_frames", 0)) / chunk_counts[i],
                len(tasks[i].get("actions") or []) / chunk_counts[i],
            ),
        )
        chunk_counts[best_idx] += 1

    chunked: List[Dict[str, Any]] = []
    for t_idx, task in enumerate(tasks):
        acts = list(task.get("actions") or [])
        num_chunks = min(len(acts), chunk_counts[t_idx])
        if num_chunks <= 1:
            item = dict(task)
            item.setdefault("chunk_index", 1)
            item.setdefault("chunk_total", 1)
            chunked.append(item)
            continue

        bucket_cap = math.ceil(len(acts) / num_chunks)
        af_map = task.get("action_frames") or {}
        default_f = max(1, int(task.get("est_frames", 1)) // max(1, len(acts)))

        orig_pos = {aid: idx for idx, aid in enumerate(acts)}
        scored = sorted(
            acts,
            key=lambda aid: (-int(af_map.get(aid, default_f)), orig_pos[aid]),
        )

        buckets: List[List[str]] = [[] for _ in range(num_chunks)]
        bucket_frames = [0 for _ in range(num_chunks)]
        for aid in scored:
            f_cnt = max(1, int(af_map.get(aid, default_f)))
            eligible = [i for i in range(num_chunks) if len(buckets[i]) < bucket_cap]
            best_i = min(eligible, key=lambda i: (bucket_frames[i], len(buckets[i]), i))
            buckets[best_i].append(aid)
            bucket_frames[best_i] += f_cnt

        non_empty = [
            (sorted(b, key=lambda a: orig_pos[a]), bucket_frames[i])
            for i, b in enumerate(buckets)
            if b
        ]
        total_chunks = len(non_empty)
        for c_idx, (b_acts, b_frames) in enumerate(non_empty, 1):
            chunk_item = dict(task)
            chunk_item["actions"] = b_acts
            chunk_item["est_frames"] = max(1, int(b_frames))
            chunk_item["chunk_index"] = c_idx
            chunk_item["chunk_total"] = total_chunks
            chunked.append(chunk_item)

    return chunked


def sort_tasks_ljf(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sorts unified multi-club player batch tasks using Longest-Job-First (LJF):
    largest remaining frame workload first, tie-broken by action count, IDs, and chunk index.
    """
    return sorted(
        tasks,
        key=lambda t: (
            -int(t.get("est_frames", 0)),
            -len(t.get("actions", [])),
            str(t.get("club_id", "")),
            str(t.get("player_id", "")),
            int(t.get("chunk_index", 0)),
        ),
    )


def resolve_club_roster(club_id: str, project_root: Path) -> Dict[str, Any]:
    """Loads club config preferring SSOT `leagues/<league>/<club>/configs/club.json` with fallback to `config/clubs/<club>.json`."""
    candidates = [
        project_root / "leagues" / "bundesliga" / club_id / "configs" / "club.json",
    ]
    for p in project_root.glob(f"leagues/**/{club_id}/configs/club.json"):
        if p not in candidates:
            candidates.append(p)
    candidates.append(project_root / "config" / "clubs" / f"{club_id}.json")

    for club_file in candidates:
        if club_file.is_file():
            with club_file.open("r", encoding="utf-8") as f:
                return json.load(f)

    raise FileNotFoundError(f"Club config not found for '{club_id}' in leagues/ or config/clubs/")


def _collect_player_dirs_for_club(club_id: str, root: Path) -> List[Path]:
    """Returns SSOT player config dirs first, followed by legacy `config/players/<club>` fallback."""
    dirs: List[Path] = []
    ssot_bl = root / "leagues" / "bundesliga" / club_id / "configs" / "players"
    if ssot_bl.is_dir():
        dirs.append(ssot_bl)
    for p in root.glob(f"leagues/**/{club_id}/configs/players"):
        if p.is_dir() and p not in dirs:
            dirs.append(p)
    legacy = root / "config" / "players" / club_id
    if legacy.is_dir() and legacy not in dirs:
        dirs.append(legacy)
    return dirs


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
    for p in starting_field:
        if p not in gks and p not in field_players:
            field_players.append(p)
    for fp in roster.get("field_players", []):
        if fp and str(fp) not in gks and str(fp) not in field_players:
            field_players.append(str(fp))
    for pos_grp in ("defenders", "midfielders", "attackers"):
        for p in roster.get(pos_grp, []):
            if p and str(p) not in gks and str(p) not in field_players:
                field_players.append(str(p))
    for taker_key in ("freekick_taker", "penalty_taker", "captain"):
        p = roster.get(taker_key)
        if p and str(p) not in gks and str(p) not in field_players:
            field_players.append(str(p))

    # 4. Also discover players from SSOT leagues/.../configs/players and legacy config/players/<club_id>
    root = project_root or PROJECT_ROOT
    if club_id and root:
        for pdir in _collect_player_dirs_for_club(club_id, root):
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
    """Laedt die Spieler-JSON fuer `player_id` mit SSOT-Prio (`leagues/.../configs/players`, Fallback `config/players/<club>`)."""
    root = project_root or PROJECT_ROOT
    candidates = [
        root / "leagues" / "bundesliga" / club_id / "configs" / "players" / f"{player_id}.json",
    ]
    for p in root.glob(f"leagues/**/{club_id}/configs/players/{player_id}.json"):
        if p not in candidates:
            candidates.append(p)
    candidates.append(root / "config" / "players" / club_id / f"{player_id}.json")

    for p in candidates:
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


def _estimate_task_frames(
    p_audit: Dict[str, Any],
    act_jobs: List[str],
    num_cameras: int,
    action_filter: Optional[List[str]] = None,
) -> int:
    """Estimates remaining frame count for Longest-Job-First (LJF) sorting."""
    per_action = p_audit.get("actions")
    if isinstance(per_action, dict):
        total = 0
        for aid in act_jobs:
            info = per_action.get(aid)
            if isinstance(info, dict):
                f_rem = int(info.get("frames_to_render") or 0)
                if f_rem <= 0:
                    f_rem = int(info.get("frames_required") or 0)
                total += f_rem
        if total > 0:
            return total

    if not action_filter:
        audit_rem = int(p_audit.get("total_frames_to_render") or 0)
        if audit_rem > 0:
            return audit_rem

    return max(1, len(act_jobs)) * 30 * max(1, int(num_cameras))


def _plan_club_tasks(
    club_id: str,
    kit_type: str,
    player_filter: Optional[List[str]],
    action_filter: Optional[List[str]],
    role_filter: str,
    tier_filter: Optional[str],
    kit_mode: Optional[str],
    effective_cams: List[str],
    delta: bool,
    force: bool,
    root: Path,
    face_mode: str = "photo",
    allow_unmatched_player_filter: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Audits one club and builds its pending player batch tasks + club stats."""
    club_data = resolve_club_roster(club_id, root)
    available_pids = get_squad_player_ids(club_data, role_filter=role_filter, project_root=root)

    if tier_filter:
        available_pids = filter_pids_by_tier(club_id, available_pids, tier_filter=tier_filter, project_root=root)

    if player_filter:
        target_pids = [p for p in player_filter if p in available_pids]
        if not target_pids and allow_unmatched_player_filter:
            target_pids = list(player_filter)
    else:
        target_pids = available_pids

    eff_face_mode = normalize_face_mode(face_mode)
    eff_kit_label = f"{kit_mode}" if (kit_mode and kit_mode != "auto") else kit_type
    tier_label = f" | Tier: {tier_filter}" if tier_filter else ""
    print(f"\n🔎 Starte Pre-Flight Audit für {club_id} ({eff_kit_label}{tier_label} | face-mode: {eff_face_mode})...")

    audits: List[Dict[str, Any]] = []
    planned_jobs_by_player: Dict[str, List[str]] = {}
    target_kit_by_player: Dict[str, str] = {}
    tasks: List[Dict[str, Any]] = []
    skipped_players = 0
    skipped_actions = 0

    for pid in target_pids:
        pcfg = load_player_config_for_club(club_id, pid, project_root=root)
        p_kit = resolve_effective_kit_for_player(pcfg, kit_type=kit_type, kit_mode=kit_mode)
        target_kit_by_player[pid] = p_kit

        audit_kwargs: Dict[str, Any] = {
            "club": club_id,
            "kit": p_kit,
            "player_id": pid,
            "cameras": effective_cams,
            "project_root": root,
            "force": force,
        }
        try:
            sig_params = inspect.signature(audit_player_action_library).parameters
            if "face_mode" in sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()):
                audit_kwargs["face_mode"] = eff_face_mode
        except (TypeError, ValueError):
            pass

        p_audit = audit_player_action_library(**audit_kwargs)
        audits.append(p_audit)

        eff_role = p_audit.get("role", "outfield")
        allowed = set(get_actions_for_role(eff_role))

        def _action_json_exists(aid: str) -> bool:
            if aid in allowed:
                return True
            if eff_role == "outfield" and aid.startswith("gk_"):
                return False
            act_root = root / "config" / "actions"
            return (act_root / f"{aid}.json").is_file() or any(
                "_archived" not in p.parts for p in act_root.rglob(f"{aid}.json")
            )

        if action_filter:
            candidates = [a for a in action_filter if _action_json_exists(a)]
            # Bei reinen celebrate_*-Läufen exklusives signature_celebration aus player.json nur für diesen Spieler anhängen
            if eff_role == "outfield" and candidates and all(a.startswith("celebrate_") for a in candidates):
                sig_act = str(pcfg.get("signature_celebration") or "").strip()
                if sig_act and sig_act not in candidates and _action_json_exists(sig_act):
                    candidates.append(sig_act)
        else:
            candidates = get_actions_for_role(eff_role)

        if delta and not force:
            to_render = set(p_audit.get("to_render_actions", []))
            ready_acts = set(p_audit.get("ready_actions", []))
            per_act_audit = p_audit.get("actions") if isinstance(p_audit.get("actions"), dict) else {}
            act_out_root = root / ("assets/actions_stylized" if str(face_mode).lower() == "stylized" else "assets/actions")
            act_jobs = []
            for a in candidates:
                if a in allowed or a in per_act_audit or a in ready_acts or a in to_render:
                    if a in to_render:
                        act_jobs.append(a)
                else:
                    # Direkter Disk-Delta-Check für explizit angeforderte Actions (z. B. celebrate_* in CAM_front)
                    act_allowed_views = get_action_views(a, project_root=root)
                    check_cams = [c for c in effective_cams if c in act_allowed_views] or act_allowed_views
                    all_cams_ok = True
                    for cam in check_cams:
                        cdir = act_out_root / club_id / p_kit / pid / a / cam
                        if not (cdir.is_dir() and any(cdir.glob("*.webp"))):
                            all_cams_ok = False
                            break
                    if not all_cams_ok:
                        act_jobs.append(a)
        else:
            act_jobs = candidates

        skipped_actions += max(0, len(candidates) - len(act_jobs))
        if act_jobs:
            planned_jobs_by_player[pid] = act_jobs
            est_frames = _estimate_task_frames(
                p_audit=p_audit,
                act_jobs=act_jobs,
                num_cameras=len(effective_cams),
                action_filter=action_filter,
            )
            per_action = p_audit.get("actions") if isinstance(p_audit.get("actions"), dict) else {}
            fallback_f = max(1, est_frames // max(1, len(act_jobs)))
            action_frames: Dict[str, int] = {}
            for aid in act_jobs:
                info = per_action.get(aid) if isinstance(per_action, dict) else None
                f_val = 0
                if isinstance(info, dict):
                    f_val = int(info.get("frames_to_render") or info.get("frames_required") or 0)
                action_frames[aid] = f_val if f_val > 0 else fallback_f
            tasks.append(
                {
                    "club_id": club_id,
                    "player_id": pid,
                    "actions": act_jobs,
                    "action_frames": action_frames,
                    "kit_id": p_kit,
                    "est_frames": est_frames,
                }
            )
        else:
            skipped_players += 1

    print_audit_report(club_id, eff_kit_label, audits, effective_cams)

    club_meta = {
        "club_id": club_id,
        "total_players": len(target_pids),
        "planned_players": len(tasks),
        "skipped_players": skipped_players,
        "planned_actions": sum(len(t["actions"]) for t in tasks),
        "skipped_actions": skipped_actions,
        "est_frames": sum(t["est_frames"] for t in tasks),
        "jobs": planned_jobs_by_player,
        "kits_by_player": target_kit_by_player,
        "rendered_players": 0,
        "failed_players": 0,
        "first_start_ts": None,
        "last_end_ts": None,
        "worker_seconds": 0.0,
    }
    return tasks, club_meta


def _print_multi_club_summary(
    club_ids: List[str],
    club_stats: Dict[str, Dict[str, Any]],
    total_wall_s: float,
) -> None:
    print("\n" + "=" * 92)
    print("🏁 MULTI-CLUB BATCH ZUSAMMENFASSUNG")
    print("=" * 92)
    print(
        f"{'Club':<22} {'Gerendert':<11} {'Überspr.':<10} {'Fehler':<8} "
        f"{'Actions':<9} {'Club-Wall':<12} {'Worker-Zeit':<12}"
    )
    print("-" * 92)
    for cid in club_ids:
        st = club_stats[cid]
        t0 = st.get("first_start_ts")
        t1 = st.get("last_end_ts")
        club_wall = (t1 - t0) if (t0 is not None and t1 is not None) else 0.0
        print(
            f"{cid:<22} {st['rendered_players']:<11} {st['skipped_players']:<10} "
            f"{st['failed_players']:<8} {st['planned_actions']:<9} "
            f"{club_wall:>8.1f}s    {st['worker_seconds']:>8.1f}s"
        )
    print("-" * 92)
    print(f"GESAMTLAUFZEIT (Wall-Clock): {total_wall_s:.1f}s ({total_wall_s / 60.0:.2f} min)")
    print("=" * 92)


def run_multi_club_prerender(
    club_ids: List[str],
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
    threads_per_worker: int = 0,
    gpu_backend: str = "vulkan",
    async_webp: bool = True,
    webp_method: int = 1,
    face_mode: str = "photo",
    chunk_size: int = 0,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes or simulates unified Multi-Club batch pre-rendering using ONE shared
    worker pool (no waiting barrier between clubs) and Longest-Job-First (LJF)
    task ordering across all clubs.
    """
    if not club_ids:
        raise ValueError("Mindestens ein Club muss über --club oder --clubs angegeben werden.")

    eff_face_mode = normalize_face_mode(face_mode)
    root = project_root or PROJECT_ROOT
    paths_cfg = load_paths_config(root / "config" / "paths_config.json", face_mode=eff_face_mode)
    effective_cams = cameras or STANDARD_8_CAMERAS

    t_global_start = time.time()
    all_tasks: List[Dict[str, Any]] = []
    club_stats: Dict[str, Dict[str, Any]] = {}

    for cid in club_ids:
        c_tasks, c_meta = _plan_club_tasks(
            club_id=cid,
            kit_type=kit_type,
            player_filter=player_filter,
            action_filter=action_filter,
            role_filter=role_filter,
            tier_filter=tier_filter,
            kit_mode=kit_mode,
            effective_cams=effective_cams,
            delta=delta,
            force=force,
            root=root,
            face_mode=eff_face_mode,
            allow_unmatched_player_filter=(len(club_ids) == 1),
        )
        all_tasks.extend(c_tasks)
        club_stats[cid] = c_meta

    # Split into balanced action chunks (when chunk_size > 0) and sort Longest-Job-First (LJF)
    chunked_tasks = split_tasks_into_action_chunks(
        all_tasks,
        max_actions_per_chunk=chunk_size,
        workers=workers,
    )
    ordered_tasks = sort_tasks_ljf(chunked_tasks)
    total_actions_to_render = sum(len(t["actions"]) for t in ordered_tasks)
    eff_threads = compute_threads_per_worker(workers=workers, threads_per_worker=threads_per_worker)
    threads_label = f"-t {eff_threads}" if eff_threads > 0 else "AUTO"
    chunk_label = f", Chunk<={chunk_size}" if int(chunk_size or 0) > 0 else ""

    print(
        f"\n📦 Geplante Render-Aufträge ({len(club_ids)} Club(s)): "
        f"{len(all_tasks)} Spieler -> {len(ordered_tasks)} Worker-Job(s), {total_actions_to_render} Action-Pakete "
        f"(LJF-Queue, GPU={gpu_backend}, Threads={threads_label}{chunk_label})."
    )

    if total_actions_to_render == 0:
        print("🎉 Alle angeforderten Actions sind bereits vollständig gerendert!")
        return {
            "status": "completed",
            "club_ids": list(club_ids),
            "kit_type": kit_type,
            "threads_per_worker": eff_threads,
            "total_actions": 0,
            "queue": [],
            "clubs": club_stats,
            "elapsed_s": round(time.time() - t_global_start, 2),
        }

    if dry_run:
        print("\n[DRY-RUN] Keine Renders ausgeführt. LJF-Job-Plan:")
        for idx, t in enumerate(ordered_tasks, 1):
            acts = t["actions"]
            c_tot = int(t.get("chunk_total", 1))
            c_idx = int(t.get("chunk_index", 1))
            c_tag = f" [Chunk {c_idx}/{c_tot}]" if c_tot > 1 else ""
            print(
                f"   {idx:>2}. {t['club_id']}/{t['player_id']} [{t['kit_id']}]{c_tag}: "
                f"{len(acts)} Actions (~{t['est_frames']} Frames) "
                f"({', '.join(acts[:5])}{'...' if len(acts) > 5 else ''})"
            )
        return {
            "status": "dry_run",
            "club_ids": list(club_ids),
            "kit_type": kit_type,
            "kit_mode": kit_mode or "auto",
            "tier_filter": tier_filter,
            "threads_per_worker": eff_threads,
            "total_actions": total_actions_to_render,
            "queue": ordered_tasks,
            "clubs": club_stats,
            "elapsed_s": round(time.time() - t_global_start, 2),
        }

    # Execute unified Multi-Club Blender batches
    blender_exe = paths_cfg["blender_exe"]
    blend_file = paths_cfg["blend_files"]["action"]
    run_job_py = root / Path(paths_cfg["engine_run_py"])
    scene_map = root / Path(paths_cfg["scene_map_json"])
    paths_config_file = root / "config" / "paths_config.json"
    jobs_dir = root / "jobs" / "action" / "generated" / f"cli_batch_{int(time.time())}"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    total_players = len(ordered_tasks)
    concurrency = min(max(1, int(workers)), total_players) if total_players > 0 else 1
    eff_threads = compute_threads_per_worker(workers=concurrency, threads_per_worker=threads_per_worker)
    threads_label = f"-t {eff_threads}" if eff_threads > 0 else "AUTO"

    print(f"\n🚀 Starte Single-Session Player Batches mit Blender ({blender_exe})...")
    print(
        f"⚡ Shared Multi-Club Pool: {concurrency} parallele Blender-Instanzen "
        f"| GPU={gpu_backend} | Threads={threads_label} | Async-WebP={'AN' if async_webp else 'AUS'} (m={webp_method}) | LJF aktiv!"
    )

    def _render_worker(item: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        idx, task = item
        cid = task["club_id"]
        pid = task["player_id"]
        p_actions = task["actions"]
        target_kit = task["kit_id"]
        chunk_idx = int(task.get("chunk_index", 1))
        chunk_tot = int(task.get("chunk_total", 1))
        chunk_tag = f" [Chunk {chunk_idx}/{chunk_tot}]" if chunk_tot > 1 else ""

        views_by_action = {}
        for aid in p_actions:
            allowed_v = get_action_views(aid, project_root=root)
            matched_v = [c for c in effective_cams if c in allowed_v] or allowed_v
            views_by_action[aid] = matched_v

        job_cfg = {
            "player_id": pid,
            "action_ids": p_actions,
            "club_id": cid,
            "kit_id": target_kit,
            "views": effective_cams,
            "views_by_action": views_by_action,
            "force": bool(force),
            "image_format": "webp",
            "async_webp": bool(async_webp),
            "webp_method": int(webp_method),
            "face_mode": eff_face_mode,
        }
        job_stem = f"{cid}__{pid}__c{chunk_idx:02d}" if chunk_tot > 1 else f"{cid}__{pid}"
        job_file = jobs_dir / f"{job_stem}_batch.json"
        with job_file.open("w", encoding="utf-8") as f:
            json.dump(job_cfg, f, indent=2)

        cmd = build_blender_worker_command(
            blender_exe=blender_exe,
            blend_file=blend_file,
            run_job_py=run_job_py,
            job_file=job_file,
            paths_config_file=paths_config_file,
            scene_map_file=scene_map,
            threads_per_worker=eff_threads,
            gpu_backend=gpu_backend,
            debug=debug,
        )

        print(
            f"\n[Worker {idx}/{total_players}] 🎬 Starte {cid}/{pid}{chunk_tag} "
            f"({len(p_actions)} Actions, ~{task['est_frames']} Frames, GPU={gpu_backend}, Threads={threads_label})...",
            flush=True,
        )
        b_env = dict(os.environ)
        b_env["PYTHONIOENCODING"] = "utf-8"
        b_env["OVERTURBO_FACE_MODE"] = eff_face_mode
        if eff_threads > 0:
            b_env["OMP_NUM_THREADS"] = str(eff_threads)
        if not async_webp:
            b_env["OVERTURBO_ASYNC_WEBP"] = "0"

        t0 = time.time()
        ret = subprocess.run(cmd, env=b_env)
        t1 = time.time()
        elapsed = round(t1 - t0, 2)
        ok = (ret.returncode == 0)
        if not ok:
            print(f"❌ Fehler bei Blender-Render für {cid}/{pid}{chunk_tag} (Exit-Code: {ret.returncode}, {elapsed}s)", flush=True)
        else:
            print(f"✅ {cid}/{pid}{chunk_tag} erfolgreich in {elapsed}s gerendert!", flush=True)
        return {
            "club_id": cid,
            "player_id": pid,
            "ok": ok,
            "elapsed_s": elapsed,
            "start_ts": t0,
            "end_ts": t1,
        }

    worker_items = list(enumerate(ordered_tasks, 1))
    player_outcomes: Dict[Tuple[str, str], List[bool]] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(_render_worker, item) for item in worker_items]
        for fut in as_completed(futures):
            res = fut.result()
            player_outcomes.setdefault((res["club_id"], res["player_id"]), []).append(bool(res["ok"]))
            st = club_stats[res["club_id"]]
            st["worker_seconds"] = round(st["worker_seconds"] + res["elapsed_s"], 2)
            if st["first_start_ts"] is None or res["start_ts"] < st["first_start_ts"]:
                st["first_start_ts"] = res["start_ts"]
            if st["last_end_ts"] is None or res["end_ts"] > st["last_end_ts"]:
                st["last_end_ts"] = res["end_ts"]

    for (cid, _pid), outcomes in player_outcomes.items():
        st = club_stats[cid]
        if all(outcomes):
            st["rendered_players"] += 1
        else:
            st["failed_players"] += 1

    total_wall_s = round(time.time() - t_global_start, 2)
    _print_multi_club_summary(club_ids, club_stats, total_wall_s)

    total_failed = sum(st["failed_players"] for st in club_stats.values())
    return {
        "status": "success" if total_failed == 0 else "partial_failure",
        "club_ids": list(club_ids),
        "kit_type": kit_type,
        "threads_per_worker": eff_threads,
        "total_actions": total_actions_to_render,
        "failed_players": total_failed,
        "queue": ordered_tasks,
        "clubs": club_stats,
        "elapsed_s": total_wall_s,
    }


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
    threads_per_worker: int = 0,
    gpu_backend: str = "vulkan",
    async_webp: bool = True,
    webp_method: int = 1,
    face_mode: str = "photo",
    chunk_size: int = 0,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes or simulates batch pre-rendering for a single club squad.
    Preserves full backward compatibility for existing callers and tests.
    """
    multi = run_multi_club_prerender(
        club_ids=[club_id],
        kit_type=kit_type,
        player_filter=player_filter,
        action_filter=action_filter,
        role_filter=role_filter,
        tier_filter=tier_filter,
        kit_mode=kit_mode,
        cameras=cameras,
        delta=delta,
        force=force,
        dry_run=dry_run,
        debug=debug,
        workers=workers,
        threads_per_worker=threads_per_worker,
        gpu_backend=gpu_backend,
        async_webp=async_webp,
        webp_method=webp_method,
        face_mode=face_mode,
        chunk_size=chunk_size,
        project_root=project_root,
    )
    c_meta = multi["clubs"][club_id]
    res: Dict[str, Any] = {
        "status": multi["status"],
        "club_id": club_id,
        "kit_type": kit_type,
        "threads_per_worker": multi["threads_per_worker"],
        "total_actions": multi["total_actions"],
        "jobs": c_meta["jobs"],
        "elapsed_s": multi["elapsed_s"],
    }
    if dry_run:
        res["kit_mode"] = kit_mode or "auto"
        res["tier_filter"] = tier_filter
        res["kits_by_player"] = c_meta["kits_by_player"]
    return res


def get_core_players_for_kit(
    club_id: str,
    kit_name: str,
    project_root: Optional[Path] = None,
) -> Set[str]:
    """Liefert alle core_15-Stammspieler eines Klubs passend zur Kit-Rolle (gk_* -> gk, sonst outfield)."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    cid = str(club_id or "").strip().lower()
    kit = str(kit_name or "home").strip().lower()
    want_role = "gk" if kit.startswith("gk") else "outfield"

    p_dirs = [
        root / "leagues" / "bundesliga" / cid / "configs" / "players",
        root / "config" / "players" / cid,
    ]
    core_ids: Set[str] = set()
    for p_dir in p_dirs:
        if not p_dir.is_dir():
            continue
        for pf in p_dir.glob("*.json"):
            try:
                data = json.loads(pf.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            if str(data.get("render_tier") or "").strip().lower() != "core_15":
                continue
            pid = str(data.get("player_id") or pf.stem).strip().lower()
            role = normalize_role(str(data.get("role") or "outfield"))
            if pid and role == want_role:
                core_ids.add(pid)
        if core_ids:
            break
    return core_ids


def is_partial_player_batch(
    club_id: str,
    kit_name: str,
    players: Optional[Sequence[str]],
    project_root: Optional[Path] = None,
) -> bool:
    """
    True, wenn ein expliziter --player-Filter übergeben wurde, der NICHT alle core_15-Stammspieler
    dieses Kits umfasst (z. B. Einzelspieler-Delta oder ghost_player).
    """
    if not players:
        return False
    clean_players = {str(p).strip().lower() for p in players if str(p).strip()}
    if not clean_players:
        return False
    if clean_players == {"ghost_player"}:
        return True
    core_set = get_core_players_for_kit(club_id, kit_name, project_root=project_root)
    if core_set:
        return not core_set.issubset(clean_players)
    return False


def resolve_archive_filename(
    club_id: str,
    kit_name: str,
    actions: Optional[Sequence[str]] = None,
    archive_tag: Optional[str] = None,
    players: Optional[Sequence[str]] = None,
    project_root: Optional[Path] = None,
) -> str:
    """
    Bestimmt den sicheren `.tar`-Archivnamen für `Overturbo_Output/actions_stylized_archives/`:
      - Explizites `archive_tag` (z. B. `--archive-tag celebrate`) -> `<club>__<kit>_<tag>.tar`
      - Reine `ghost_player`-Läufe -> `<club>__<kit>_ghost.tar` (z. B. `<club>__home_ghost.tar`)
      - Gezielte Spieler-Delta-Läufe (`players` übergeben und nicht alle Stammspieler des Kits) ->
        `<club>__<kit>_delta.tar` (z. B. `<club>__home_delta.tar`)
      - Reine `celebrate_*`-Läufe (alle Actions beginnen mit `celebrate_`) ->
        `<club>__<kit>_celebrate.tar` (überschreibt NIEMALS das Voll-Archiv `<club>__<kit>.tar`!).
      - Alle übrigen Voll-Batches -> `<club>__<kit>.tar`.
    Die interne Ordnerstruktur in der `.tar` bleibt unverändert `<club>/<kit>/<player>/<action>/...`.
    """
    cid = str(club_id or "").strip().lower()
    kit = str(kit_name or "home").strip().lower()
    tag = str(archive_tag or "").strip().lower().lstrip("_")
    clean_players = [str(p).strip().lower() for p in (players or []) if str(p).strip()]
    if not tag and clean_players:
        if all(p == "ghost_player" for p in clean_players):
            tag = "ghost"
        elif is_partial_player_batch(cid, kit, clean_players, project_root=project_root):
            tag = "delta"
    if not tag and actions:
        clean_acts = [str(a).strip().lower() for a in actions if str(a).strip()]
        if clean_acts and all(a.startswith("celebrate_") for a in clean_acts):
            tag = "celebrate"
    if tag:
        return f"{cid}__{kit}_{tag}.tar"
    return f"{cid}__{kit}.tar"


def resolve_kit_archive_plan(
    local_root: Path,
    club_id: str,
    kit_name: str,
    players_rendered: Optional[Sequence[str]] = None,
    actions: Optional[Sequence[str]] = None,
    archive_tag: Optional[str] = None,
    project_root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """
    Berechnet für ein lokales `<local_root>/<club_id>/<kit_name>`-Verzeichnis den exakten
    Archivnamen und die zu packenden relativen `tar`-Zielpfade:
      - Wenn `players_rendered` angegeben ist, werden nur angeforderte Spieler berücksichtigt,
        die tatsächlich unter `<club>/<kit>/<player>` existieren (fehlt jeder davon, z. B.
        `gk_home` bei reinem Outfield-Delta, wird `None` zurückgegeben -> Kit überspringen).
      - Bei Delta-/Ghost-Läufen (nicht alle Stammspieler des Kits angefordert) landen
        AUSSCHLIESSLICH die angeforderten `<club>/<kit>/<player>`-Ordner im Teil-Archiv
        (`<club>__<kit>_delta.tar` bzw. `<club>__<kit>_ghost.tar`), niemals hydratisierte
        Basis-Spieler aus `<club>__<kit>.tar`.
      - Bei Voll-Läufen ohne `players_rendered` wird `<club>/<kit>` komplett in `<club>__<kit>.tar` gepackt.
    """
    cid = str(club_id or "").strip().lower()
    kit = str(kit_name or "home").strip().lower()
    kit_dir = Path(local_root) / cid / kit
    if not kit_dir.is_dir():
        return None

    disk_players = sorted(p.name for p in kit_dir.iterdir() if p.is_dir())
    if not disk_players:
        return None

    has_player_filter = players_rendered is not None and any(str(p).strip() for p in players_rendered)
    if has_player_filter:
        req_set = {str(p).strip().lower() for p in (players_rendered or []) if str(p).strip()}
        packed_players = [p for p in disk_players if p.lower() in req_set]
        if not packed_players:
            return None
        unrequested_base_on_disk = bool(
            {p.lower() for p in disk_players if p.lower() != "ghost_player"}
            - {p.lower() for p in packed_players}
        )
        is_ghost_only = all(p.lower() == "ghost_player" for p in packed_players)
        partial = (
            is_ghost_only
            or is_partial_player_batch(cid, kit, packed_players, project_root=project_root)
            or unrequested_base_on_disk
        )
    else:
        packed_players = disk_players
        is_ghost_only = False
        partial = False

    eff_actions = list(actions) if actions else [
        a_dir.name
        for pid in packed_players
        for a_dir in sorted((kit_dir / pid).iterdir())
        if a_dir.is_dir()
    ]

    eff_tag = str(archive_tag or "").strip()
    if not eff_tag and partial and not is_ghost_only:
        eff_tag = "delta"

    archive_name = resolve_archive_filename(
        club_id=cid,
        kit_name=kit,
        actions=eff_actions,
        archive_tag=eff_tag,
        players=packed_players if has_player_filter else None,
        project_root=project_root,
    )

    if partial or has_player_filter:
        tar_targets = [f"{cid}/{kit}/{pid}" for pid in packed_players]
    else:
        tar_targets = [f"{cid}/{kit}"]

    return {
        "archive_name": archive_name,
        "tar_targets": tar_targets,
        "packed_players": packed_players,
        "is_partial": partial,
    }


def main():
    parser = argparse.ArgumentParser(description="OverTurbo 8-Camera Squad Batch Pre-Render Tool")
    parser.add_argument("--club", default=None, help="Single club ID (e.g. werder_bremen, vfb_stuttgart)")
    parser.add_argument(
        "--clubs",
        nargs="+",
        default=None,
        help="Multiple club IDs (space- or comma-separated) sharing ONE unified LJF worker pool",
    )
    parser.add_argument("--kit", default="home", choices=["home", "away", "gk_home", "gk_away"], help="Kit type")
    parser.add_argument(
        "--kit-mode",
        default="auto",
        choices=["auto", "home_plus_gk", "away_plus_gk"],
        help="Kit-Regel pro Rolle: 'home_plus_gk' (outfield->home, gk->gk_home), 'away_plus_gk', oder 'auto'",
    )
    parser.add_argument("--player", help="Single player ID or comma-separated list of player IDs")
    parser.add_argument("--action", help="Single action ID or comma-separated list of action IDs")
    parser.add_argument("--archive-tag", default=None, help="Optional archive filename suffix (e.g. 'celebrate' -> <club>__home_celebrate.tar)")
    parser.add_argument("--role", default="all", choices=["all", "outfield", "gk", "starting11"], help="Role filter")
    parser.add_argument("--tier", default=None, help="Filtert strikt nach render_tier (z.B. 'core_15')")
    parser.add_argument("--starting11", action="store_true", help="Filter strictly to the 11 starting players in squad")
    parser.add_argument("--cameras", default="8way", help="'8way' (all 8 ring cameras), '4way' (cardinal only), or comma-separated list")
    parser.add_argument("--audit", action="store_true", help="Print audit report and exit without rendering")
    parser.add_argument("--dry-run", action="store_true", help="Simulate batch packaging without executing Blender")
    parser.add_argument("--workers", type=int, default=4, help="Number of concurrent Blender instances (default: 4)")
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=0,
        help="Blender CPU threads per worker (-t N); 0 = Blender AUTO (fastest on EEVEE+Vulkan), -1 = strict cpu_count//workers",
    )
    parser.add_argument(
        "--gpu-backend",
        default="vulkan",
        choices=["vulkan", "opengl", "auto"],
        help="Blender 5.3 GPU backend (default: vulkan — faster & pixel-identical on RTX A4500)",
    )
    parser.add_argument(
        "--no-async-webp",
        action="store_true",
        help="Disable async Pillow WebP worker and fall back to native Blender WEBP",
    )
    parser.add_argument(
        "--webp-method",
        type=int,
        default=1,
        choices=[0, 1, 2, 3, 4, 5, 6],
        help="libwebp compression effort for async Pillow WebP encoder (default: 1)",
    )
    parser.add_argument(
        "--face-mode",
        default="photo",
        choices=["photo", "stylized"],
        help="Gesichts- & Dual-Cache-Modus: 'photo' (assets/actions, Default) oder 'stylized' (assets/actions_stylized)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=0,
        help="Max Actions pro Worker-Job (>0 aktiviert Frame-balanciertes Action-Chunking fuer 100%% Worker-Auslastung bis zum Ende)",
    )
    parser.add_argument("--force", action="store_true", help="Force re-render even if cache is valid")
    parser.add_argument("--debug", action="store_true", help="Enable debug output in Blender")

    args = parser.parse_args()
    club_ids = parse_club_ids(club=args.club, clubs=args.clubs)
    if not club_ids:
        parser.error("Bitte mindestens einen Club über --club oder --clubs angeben.")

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
        for cid in club_ids:
            club_data = resolve_club_roster(cid, PROJECT_ROOT)
            pids = get_squad_player_ids(club_data, role_filter=effective_role, project_root=PROJECT_ROOT)
            if args.tier:
                pids = filter_pids_by_tier(cid, pids, tier_filter=args.tier, project_root=PROJECT_ROOT)
            if player_filter:
                pids = [p for p in pids if p in player_filter]
            audits = []
            for pid in pids:
                pcfg = load_player_config_for_club(cid, pid, project_root=PROJECT_ROOT)
                p_kit = resolve_effective_kit_for_player(pcfg, kit_type=args.kit, kit_mode=args.kit_mode)
                audits.append(
                    audit_player_action_library(
                        club=cid,
                        kit=p_kit,
                        player_id=pid,
                        cameras=cams,
                        project_root=PROJECT_ROOT,
                        force=args.force,
                        face_mode=args.face_mode,
                    )
                )
            print_audit_report(cid, args.kit_mode if args.kit_mode != "auto" else args.kit, audits, cams)
        return

    if len(club_ids) == 1:
        run_squad_prerender(
            club_id=club_ids[0],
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
            threads_per_worker=args.threads_per_worker,
            gpu_backend=args.gpu_backend,
            async_webp=not args.no_async_webp,
            webp_method=args.webp_method,
            face_mode=args.face_mode,
            chunk_size=args.chunk_size,
            project_root=PROJECT_ROOT,
        )
    else:
        run_multi_club_prerender(
            club_ids=club_ids,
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
            threads_per_worker=args.threads_per_worker,
            gpu_backend=args.gpu_backend,
            async_webp=not args.no_async_webp,
            webp_method=args.webp_method,
            face_mode=args.face_mode,
            chunk_size=args.chunk_size,
            project_root=PROJECT_ROOT,
        )


if __name__ == "__main__":
    main()
