"""
engine/scripts/batch_prerender_squad.py

CLI Command Tool for Automated Squad Pre-Rendering across the 8-Camera Ring System.
Features:
  - 8-Camera Ring Support (default) with optional 4-camera fallback.
  - Role-based Action Partitioning (38 Outfield + 6 CAM_front Celebrations vs. 22 Goalkeeper actions).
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
import hashlib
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

from config.path_resolver import load_paths_config, normalize_face_mode, resolve_actions_output_dir
from engine.pipeline.core.action_library import (
    audit_player_action_library,
    get_action_metadata,
    get_action_render_trim,
    get_action_views,
    get_actions_for_role,
    get_front_cam_celebrations,
    load_action_library_manifest,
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


def print_audit_report(
    club_id: str,
    kit_type: str,
    audits: List[Dict[str, Any]],
    cameras: List[str],
    action_filter: Optional[Sequence[str]] = None,
):
    """Prints a formatted CLI summary table of the squad audit."""
    print("=" * 84)
    print(f"📊 OVERTURBO ACTION AUDIT: {club_id.upper()} ({kit_type.upper()}) — {len(cameras)} CAMERAS")
    print(f"   Kameras: {', '.join(cameras)}")
    if action_filter:
        af_list = list(action_filter)
        preview = ", ".join(af_list[:6]) + ("..." if len(af_list) > 6 else "")
        print(f"   Filter (--action): {len(af_list)} Action(s) ({preview})")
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


def _load_manifest_for_root(root: Path) -> Dict[str, Any]:
    """Loads action_library.json from `root` if present, otherwise falls back to repo default."""
    m_path = root / "config" / "engine" / "action_library.json"
    if m_path.is_file():
        return load_action_library_manifest(m_path)
    return load_action_library_manifest()


def get_allowed_actions_for_role(
    role: str,
    manifest: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
) -> Set[str]:
    """
    Strict symmetric role whitelist:
      - `gk`: ONLY actions in `roles.gk.actions` (never outfield actions or front_cam_celebrations).
      - `outfield`: `roles.outfield.actions` + `front_cam_celebrations` (never `gk_*`, `bind_gk_*`, `roll_to_sit_*`).
    """
    eff_manifest = manifest if manifest is not None else _load_manifest_for_root(project_root or PROJECT_ROOT)
    norm_role = normalize_role(role)
    allowed = set(get_actions_for_role(norm_role, manifest=eff_manifest))
    if norm_role == "outfield":
        allowed |= set(get_front_cam_celebrations(manifest=eff_manifest))
    return allowed


def scan_action_hygiene_junk(target_dirs: Sequence[Path]) -> List[str]:
    """Finds `.ipynb_checkpoints` or `._*` junk entries inside target directories."""
    found: List[str] = []
    seen: Set[str] = set()
    for base in target_dirs:
        b = Path(base)
        if not b.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(b):
            dp = Path(dirpath)
            for dname in list(dirnames):
                if dname == ".ipynb_checkpoints" or dname.startswith("._"):
                    p_str = str(dp / dname)
                    if p_str not in seen:
                        seen.add(p_str)
                        found.append(p_str)
                    dirnames.remove(dname)
            for fname in filenames:
                if fname == ".ipynb_checkpoints" or fname.startswith("._"):
                    p_str = str(dp / fname)
                    if p_str not in seen:
                        seen.add(p_str)
                        found.append(p_str)
    return found


def check_action_disk_complete(
    act_out_root: Path,
    club_id: str,
    kit_id: str,
    player_id: str,
    action_id: str,
    effective_cams: Sequence[str],
    face_mode: str,
    project_root: Path,
    manifest: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, int, int, List[str]]:
    """
    Verifies full disk completeness for one action (including non-manifest actions like `front_cam_celebrations`):
      - Checks exact expected camera list (`1` cam for `front_cam_celebrations`, else role/view cameras)
      - Checks every frame in `[frame_start..frame_end]` exists with size > 0 (`.webp` or `.png` in photo mode)
      - Checks `cache_metadata.json` for `kit_id` mismatch when present
      - Collects hygiene warnings for `.ipynb_checkpoints` / `._*`
    Returns `(is_complete, frames_ready, expected_total_frames, hygiene_warnings)`.
    """
    eff_face = normalize_face_mode(face_mode)
    act_allowed_views = get_action_views(action_id, manifest=manifest, project_root=project_root)
    check_cams = [c for c in effective_cams if c in act_allowed_views] or list(act_allowed_views)
    try:
        f_start, f_end = get_action_render_trim(action_id, project_root=project_root)
    except Exception:
        f_start, f_end = 1, 1
    frames_per_cam = max(1, int(f_end) - int(f_start) + 1)
    expected_total = frames_per_cam * max(1, len(check_cams))

    act_dir = Path(act_out_root) / club_id / kit_id / player_id / action_id
    if not act_dir.is_dir():
        return False, 0, expected_total, []

    hygiene_warnings = scan_action_hygiene_junk([act_dir])

    # Check cache_metadata.json kit_id mismatch if present
    cached_meta: Dict[str, Any] = {}
    meta_candidates = [act_dir / "cache_metadata.json"] + [act_dir / c / "cache_metadata.json" for c in check_cams]
    for mp in meta_candidates:
        if mp.is_file():
            try:
                cached_meta = json.loads(mp.read_text(encoding="utf-8-sig"))
                if cached_meta:
                    break
            except Exception:
                cached_meta = {}
    cached_kit = str(cached_meta.get("kit_id") or "").strip().lower()
    if cached_kit and cached_kit != str(kit_id).strip().lower():
        return False, 0, expected_total, hygiene_warnings

    frames_ready = 0
    ready_cams = 0
    for cam in check_cams:
        cdir = act_dir / cam
        if not cdir.is_dir():
            continue
        try:
            entries = {e.name: e.stat().st_size for e in os.scandir(cdir) if e.is_file()}
        except OSError:
            continue
        cam_ok = True
        for fn in range(int(f_start), int(f_end) + 1):
            webp_sz = entries.get(f"{fn:04d}.webp", 0)
            png_sz = entries.get(f"{fn:04d}.png", 0)
            if eff_face == "photo":
                ok_frame = (png_sz > 0) or (webp_sz > 0)
            else:
                ok_frame = webp_sz > 0
            if not ok_frame:
                cam_ok = False
                break
        if cam_ok:
            ready_cams += 1
            frames_ready += frames_per_cam

    is_complete = (ready_cams == len(check_cams)) and len(check_cams) > 0
    return is_complete, frames_ready, expected_total, hygiene_warnings


def _action_expected_frames_fallback(
    aid: str,
    effective_cams: Sequence[str],
    root: Path,
    manifest: Optional[Dict[str, Any]] = None,
) -> int:
    """Computes real expected frame count (`(frame_end - frame_start + 1) * len(views)`) from action JSON."""
    try:
        f_start, f_end = get_action_render_trim(aid, project_root=root)
        f_per_cam = max(1, int(f_end) - int(f_start) + 1)
    except Exception:
        f_per_cam = 30
    try:
        allowed_v = get_action_views(aid, manifest=manifest, project_root=root)
        cams = [c for c in effective_cams if c in allowed_v] or list(allowed_v)
        n_cams = max(1, len(cams))
    except Exception:
        n_cams = max(1, len(effective_cams))
    return f_per_cam * n_cams


def _extract_per_action_audit(p_audit: Dict[str, Any]) -> Dict[str, Any]:
    """Reads `action_details` from real `audit_player_action_library` (with legacy `actions` fallback for mocks)."""
    ad = p_audit.get("action_details")
    if isinstance(ad, dict) and ad:
        return ad
    legacy = p_audit.get("actions")
    if isinstance(legacy, dict) and legacy:
        return legacy
    return {}


def _extract_action_frames_from_info(info: Any) -> int:
    if not isinstance(info, dict):
        return 0
    f_rem = int(info.get("frames_to_render") or 0)
    if f_rem <= 0:
        f_rem = int(info.get("expected_total_frames") or info.get("frames_required") or 0)
    return max(0, f_rem)


def _estimate_task_frames(
    p_audit: Dict[str, Any],
    act_jobs: List[str],
    num_cameras: int,
    action_filter: Optional[List[str]] = None,
    effective_cams: Optional[Sequence[str]] = None,
    project_root: Optional[Path] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> int:
    """Estimates remaining frame count for Longest-Job-First (LJF) sorting using real `action_details`."""
    per_action = _extract_per_action_audit(p_audit)
    cams_seq = list(effective_cams) if effective_cams is not None else STANDARD_8_CAMERAS[: max(1, int(num_cameras))]
    root = project_root or PROJECT_ROOT

    total = 0
    resolved_any = False
    for aid in act_jobs:
        info = per_action.get(aid)
        f_rem = _extract_action_frames_from_info(info)
        if f_rem > 0:
            total += f_rem
            resolved_any = True
        elif project_root is not None:
            total += _action_expected_frames_fallback(aid, cams_seq, root, manifest=manifest)
            resolved_any = True

    if resolved_any and total > 0:
        return total

    if not action_filter:
        audit_rem = int(p_audit.get("total_frames_to_render") or 0)
        if audit_rem > 0:
            return audit_rem

    return max(1, len(act_jobs)) * 30 * max(1, int(num_cameras))


def compute_catalog_sha256(project_root: Optional[Path] = None) -> str:
    """Returns SHA-256 hex digest of `config/engine/action_library.json`."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    cat_path = root / "config" / "engine" / "action_library.json"
    if not cat_path.is_file():
        raise FileNotFoundError(f"Action-Katalog nicht gefunden: {cat_path}")
    return hashlib.sha256(cat_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def get_current_git_branch(project_root: Optional[Path] = None) -> str:
    """Returns the current Git branch name for `project_root`."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Git-Branch konnte nicht ermittelt werden: {proc.stderr.strip()}")
    return proc.stdout.strip()


def run_batch_preflight(
    *,
    project_root: Optional[Path] = None,
    tasks: Optional[Sequence[Dict[str, Any]]] = None,
    action_filter: Optional[Sequence[str]] = None,
    role_filter: str = "all",
    kit_type: Optional[str] = None,
    kit_mode: Optional[str] = None,
    input_player_configs: Optional[Sequence[Dict[str, Any]]] = None,
    archive_plan: Optional[Dict[str, Any]] = None,
    archive_kit: Optional[str] = None,
    archive_actions: Optional[Sequence[str]] = None,
    expect_branch: Optional[str] = None,
    expect_catalog_sha: Optional[str] = None,
    current_branch_override: Optional[str] = None,
    check_disk_hygiene_dirs: Optional[Sequence[Path]] = None,
    strict_hygiene: bool = False,
) -> Dict[str, Any]:
    """
    Fail-Fast Pre-Flight Gate vor jedem Render und vor jedem Archiv-Tagging.
    Prüft:
      1. Optionales Branch-Lock (`expect_branch`) & Katalog-SHA256-Lock (`expect_catalog_sha`).
      2. `action_library.json`-Selbstkonsistenz (`len(roles[r]["actions"]) == roles[r]["action_count"]`)
         sowie `contact_frame` innerhalb `[frame_start, frame_end]` für betroffene Actions.
      3. Strikte Rollen-Isolation in geplanten `tasks` (keine Outfield-Actions für GK, keine GK-Actions für Outfield).
      4. `kit_id`-Übereinstimmung zwischen expliziten Input-Player-JSONs und angefordertem `--kit`.
      5. Archiv-Überschreibschutz: kein `FULL`-Archivname für Teil-Batches (< voller Rollenkatalog)
         und kein `FULL`-GK-Archiv mit 0 GK-spezifischen Actions.
      6. Hygiene-Scan auf `.ipynb_checkpoints` / `._*` (Warnung; mit `strict_hygiene=True` harter Abbruch).
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    warnings: List[str] = []

    # 1. Optional branch & catalog SHA locks
    cur_branch: Optional[str] = None
    if expect_branch:
        cur_branch = (
            str(current_branch_override).strip()
            if current_branch_override is not None
            else get_current_git_branch(root)
        )
        if cur_branch != str(expect_branch).strip():
            raise RuntimeError(
                f"Pre-Flight Branch-Mismatch: erwartet '{expect_branch}', aktuell '{cur_branch}'."
            )

    cat_sha: Optional[str] = None
    manifest_path = root / "config" / "engine" / "action_library.json"
    if expect_catalog_sha:
        cat_sha = compute_catalog_sha256(root)
        exp_sha = str(expect_catalog_sha).strip().lower()
        if not (cat_sha.lower() == exp_sha or (len(exp_sha) >= 8 and cat_sha.lower().startswith(exp_sha))):
            raise RuntimeError(
                f"Pre-Flight Catalog-SHA-Mismatch: erwartet '{expect_catalog_sha}', aktuell '{cat_sha}'."
            )

    # 2. Manifest self-consistency + contact_frame bounds
    manifest = _load_manifest_for_root(root)
    roles_cfg = manifest.get("roles") or {}
    for r_name, r_cfg in roles_cfg.items():
        if not isinstance(r_cfg, dict):
            continue
        r_acts = r_cfg.get("actions") or []
        if "action_count" in r_cfg and int(r_cfg["action_count"]) != len(r_acts):
            raise ValueError(
                f"action_library.json Selbstwiderspruch in roles.{r_name}: "
                f"action_count={r_cfg['action_count']} != len(actions)={len(r_acts)}."
            )

    outfield_allowed = get_allowed_actions_for_role("outfield", manifest=manifest)
    gk_allowed = get_allowed_actions_for_role("gk", manifest=manifest)
    gk_exclusive = gk_allowed - outfield_allowed

    catalog_allowed = outfield_allowed | gk_allowed
    if action_filter and catalog_allowed:
        unknown_actions = sorted({
            str(a).strip() for a in action_filter
            if str(a).strip() and str(a).strip() not in catalog_allowed
        })
        if unknown_actions:
            raise ValueError(
                f"Unbekannte/archivierte Action(s) in action_filter: {unknown_actions[:8]}. "
                f"Erlaubt laut Manifest: {len(catalog_allowed)} Actions."
            )

    actions_dir = root / "config" / "actions"
    if actions_dir.is_dir():
        affected_actions: List[str] = []
        seen_aff: Set[str] = set()
        for src_seq in (
            [a for t in (tasks or []) for a in (t.get("actions") or [])],
            list(action_filter or []),
            list(archive_actions or []),
        ):
            for aid in src_seq:
                if aid not in seen_aff:
                    seen_aff.add(aid)
                    affected_actions.append(aid)
        if not affected_actions:
            for aid in sorted(outfield_allowed | gk_allowed):
                if aid not in seen_aff:
                    seen_aff.add(aid)
                    affected_actions.append(aid)

        for aid in affected_actions:
            try:
                meta = get_action_metadata(aid, project_root=root)
            except FileNotFoundError:
                continue
            timing = meta.get("timing") if isinstance(meta.get("timing"), dict) else {}
            fs = timing.get("frame_start")
            fe = timing.get("frame_end")
            cf = timing.get("contact_frame")
            if fs is not None and fe is not None:
                if int(fe) < int(fs):
                    raise ValueError(
                        f"Ungültiges Action-Timing in '{aid}': frame_end={fe} < frame_start={fs}."
                    )
                if cf is not None and not (int(fs) <= int(cf) <= int(fe)):
                    raise ValueError(
                        f"Ungültiger contact_frame in Action '{aid}': "
                        f"contact_frame={cf} außerhalb [{fs}, {fe}]."
                    )

    # 3. Strict role isolation across planned tasks
    for task in tasks or []:
        cid = str(task.get("club_id") or "?")
        pid = str(task.get("player_id") or "?")
        t_kit = str(task.get("kit_id") or "").strip().lower()
        t_role_raw = task.get("role")
        if t_role_raw:
            t_role = normalize_role(str(t_role_raw))
        elif t_kit.startswith("gk"):
            t_role = "gk"
        else:
            pcfg = load_player_config_for_club(cid, pid, project_root=root) if cid != "?" else {}
            t_role = normalize_role(pcfg.get("role") or pcfg.get("position"))
        allowed = gk_allowed if t_role == "gk" else outfield_allowed
        bad_acts = [a for a in (task.get("actions") or []) if a not in allowed]
        if bad_acts:
            raise ValueError(
                f"Rollen-Verstoß im Task-Plan für {cid}/{pid} (role={t_role}, kit={t_kit}): "
                f"unzulässige Actions {bad_acts}."
            )

    # 4. Explicit input player JSONs vs requested --kit
    if input_player_configs and kit_type:
        for pcfg in input_player_configs:
            if not isinstance(pcfg, dict):
                continue
            explicit_kit = str(pcfg.get("kit_id") or pcfg.get("kit") or "").strip().lower()
            if not explicit_kit:
                continue
            expected_kit = resolve_effective_kit_for_player(
                pcfg,
                kit_type=kit_type,
                kit_mode=kit_mode,
            ).strip().lower()
            if explicit_kit != expected_kit:
                pid = pcfg.get("player_id") or "?"
                raise ValueError(
                    f"kit_id-Abweichung für Input-Spieler '{pid}': "
                    f"JSON hat kit_id='{explicit_kit}', erwartet '{expected_kit}' "
                    f"(--kit={kit_type}, --kit-mode={kit_mode or 'auto'})."
                )

    # 5. Archive-Plan role & FULL-overwrite guard
    if archive_plan is not None:
        arch_name = str(archive_plan.get("archive_name") or "").strip()
        is_partial = bool(archive_plan.get("is_partial", False))
        eff_kit = str(archive_kit or archive_plan.get("kit_id") or "").strip().lower()
        if not eff_kit and "__" in arch_name and arch_name.endswith(".tar"):
            suffix = arch_name.split("__", 1)[1][:-4]
            for cand_kit in ("gk_home", "gk_away", "home", "away", "third"):
                if suffix == cand_kit or suffix.startswith(cand_kit + "_"):
                    eff_kit = cand_kit
                    break

        is_full_tag = (
            not is_partial
            and bool(arch_name)
            and bool(eff_kit)
            and arch_name.endswith(f"__{eff_kit}.tar")
        )
        eff_acts = list(
            archive_actions
            if archive_actions is not None
            else (archive_plan.get("actions") or [])
        )
        eff_act_set = set(eff_acts)
        want_role = "gk" if eff_kit.startswith("gk") else "outfield"
        role_allowed = gk_allowed if want_role == "gk" else outfield_allowed
        full_role_catalog = set(get_actions_for_role(want_role, manifest=manifest))

        if eff_acts:
            disallowed = sorted(a for a in eff_act_set if a not in role_allowed)
            if disallowed:
                raise ValueError(
                    f"Rollen-Verstoß im Archiv-Plan '{arch_name}' (kit={eff_kit}, role={want_role}): "
                    f"unzulässige Actions {disallowed[:8]}."
                )

        if is_full_tag:
            if want_role == "gk" and eff_acts and not (eff_act_set & gk_exclusive):
                raise ValueError(
                    f"Rollen-Verstoß: GK-FULL-Archiv '{arch_name}' enthält 0 GK-spezifische Actions!"
                )
            if eff_acts and not full_role_catalog.issubset(eff_act_set):
                missing_cnt = len(full_role_catalog - eff_act_set)
                raise ValueError(
                    f"Überschreib-Risiko: Teil-Batch ({len(eff_act_set & full_role_catalog)}/"
                    f"{len(full_role_catalog)} Rollen-Actions, {missing_cnt} fehlen) darf keinen "
                    f"FULL-Archivnamen '{arch_name}' erhalten — nutze PARTIAL/DELTA-Tag!"
                )

    # 6. Disk hygiene check (.ipynb_checkpoints / ._*)
    if check_disk_hygiene_dirs:
        junk_hits = scan_action_hygiene_junk(check_disk_hygiene_dirs)
        if junk_hits:
            msg = f"Hygiene-Warnung: {len(junk_hits)} Stördatei(en)/-ordner gefunden: {junk_hits[:5]}"
            warnings.append(msg)
            print(f"⚠️  [WARN][HYGIENE] {msg}", flush=True)
            if strict_hygiene:
                raise ValueError(msg)

    return {
        "ok": True,
        "branch": cur_branch,
        "catalog_sha256": cat_sha,
        "warnings": warnings,
    }


def _build_filtered_audit_summary(
    p_audit: Dict[str, Any],
    candidates: List[str],
    act_jobs: List[str],
    club_id: str,
    p_kit: str,
    pid: str,
    effective_cams: Sequence[str],
    root: Path,
    eff_face_mode: str,
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    """Builds a player audit summary scoped strictly to `candidates` for accurate `--action` reporting."""
    per_act = _extract_per_action_audit(p_audit)
    stale_set = set(p_audit.get("stale_actions") or [])
    job_set = set(act_jobs)
    act_out_root = resolve_actions_output_dir(root, face_mode=eff_face_mode)

    ready_c = 0
    missing_c = 0
    stale_c = 0
    f_ready_tot = 0
    f_req_tot = 0
    f_rem_tot = 0

    for aid in candidates:
        info = per_act.get(aid)
        if isinstance(info, dict):
            f_req = int(info.get("expected_total_frames") or info.get("frames_required") or info.get("frames_to_render") or 0)
            f_rdy = int(info.get("frames_ready") or (0 if aid in job_set else f_req))
            f_rem = int(info.get("frames_to_render") or (f_req if aid in job_set else 0))
            if aid not in job_set:
                ready_c += 1
                f_rdy = f_req
                f_rem = 0
            elif aid in stale_set or info.get("status") == "stale":
                stale_c += 1
            else:
                missing_c += 1
            f_req_tot += f_req
            f_ready_tot += f_rdy
            f_rem_tot += f_rem
        else:
            is_ok, f_rdy, f_req, _ = check_action_disk_complete(
                act_out_root=act_out_root,
                club_id=club_id,
                kit_id=p_kit,
                player_id=pid,
                action_id=aid,
                effective_cams=effective_cams,
                face_mode=eff_face_mode,
                project_root=root,
                manifest=manifest,
            )
            f_req_tot += f_req
            if aid not in job_set and is_ok:
                ready_c += 1
                f_ready_tot += f_req
            elif aid not in job_set:
                ready_c += 1
                f_ready_tot += f_req
            else:
                missing_c += 1
                f_ready_tot += f_rdy
                f_rem_tot += max(0, f_req - f_rdy)

    return {
        "player_id": pid,
        "club_id": club_id,
        "kit_id": p_kit,
        "role": p_audit.get("role", "outfield"),
        "total_actions": len(candidates),
        "ready_actions_count": ready_c,
        "missing_actions_count": missing_c,
        "stale_actions_count": stale_c,
        "total_frames_ready": f_ready_tot,
        "total_frames_required": f_req_tot,
        "total_frames_to_render": f_rem_tot,
    }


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

    manifest = _load_manifest_for_root(root)
    outfield_whitelist = get_allowed_actions_for_role("outfield", manifest=manifest)
    gk_whitelist = get_allowed_actions_for_role("gk", manifest=manifest)
    outfield_only_set = outfield_whitelist - gk_whitelist
    gk_only_set = gk_whitelist - outfield_whitelist
    act_out_root = resolve_actions_output_dir(root, face_mode=eff_face_mode)

    # Pre-check player roles in this club batch to distinguish single-role vs mixed-role batches
    player_cfgs: Dict[str, Dict[str, Any]] = {}
    player_roles_preview: Dict[str, str] = {}
    for pid in target_pids:
        pcfg = load_player_config_for_club(club_id, pid, project_root=root)
        player_cfgs[pid] = pcfg
        p_role_raw = pcfg.get("role") or pcfg.get("position")
        p_kit_raw = str(pcfg.get("kit_id") or "")
        if p_role_raw:
            player_roles_preview[pid] = normalize_role(str(p_role_raw))
        elif p_kit_raw.lower().startswith("gk"):
            player_roles_preview[pid] = "gk"
        else:
            player_roles_preview[pid] = "outfield"

    batch_roles = set(player_roles_preview.values())
    req_actions_set = set(action_filter or [])
    has_req_outfield_only = bool(req_actions_set & outfield_only_set)
    has_req_gk_only = bool(req_actions_set & gk_only_set)
    # Single-club single-role cross-role Fail-Fast check (multi-club mixed batches filter per player role)
    if action_filter and allow_unmatched_player_filter:
        if (role_filter == "gk" or batch_roles == {"gk"}) and has_req_outfield_only:
            bad = sorted(req_actions_set & outfield_only_set)
            raise ValueError(
                f"Rollen-Verstoß: Outfield-Action(s) {bad[:6]} wurden für GK-Batch ({club_id}) angefordert!"
            )
        if (role_filter == "outfield" or batch_roles == {"outfield"}) and has_req_gk_only:
            bad = sorted(req_actions_set & gk_only_set)
            raise ValueError(
                f"Rollen-Verstoß: GK-Action(s) {bad[:6]} wurden für Outfield-Batch ({club_id}) angefordert!"
            )

    audits: List[Dict[str, Any]] = []
    display_audits: List[Dict[str, Any]] = []
    planned_jobs_by_player: Dict[str, List[str]] = {}
    target_kit_by_player: Dict[str, str] = {}
    tasks: List[Dict[str, Any]] = []
    skipped_players = 0
    skipped_actions = 0

    for pid in target_pids:
        pcfg = player_cfgs[pid]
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
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
            if "face_mode" in sig_params or has_varkw:
                audit_kwargs["face_mode"] = eff_face_mode
            if "strict_kit" in sig_params or has_varkw:
                audit_kwargs["strict_kit"] = True
        except (TypeError, ValueError):
            pass

        p_audit = audit_player_action_library(**audit_kwargs)
        audits.append(p_audit)

        eff_role = normalize_role(p_audit.get("role") or player_roles_preview.get(pid) or "outfield")
        role_manifest_actions = set(get_actions_for_role(eff_role, manifest=manifest))
        allowed = get_allowed_actions_for_role(eff_role, manifest=manifest)

        if action_filter:
            # Mixed-role guard: if --action contains outfield-only actions and 0 GK-exclusive actions,
            # skip GK completely so shared `fast_run` never triggers a corrupt GK-only render/archive.
            if eff_role == "gk" and has_req_outfield_only and not has_req_gk_only:
                print(
                    f"⚠️  [WARN][ROLE_GUARD] Überspringe GK '{club_id}/{pid}': --action enthält Outfield-Actions "
                    f"({len(req_actions_set & outfield_only_set)}), aber 0 GK-spezifische Actions.",
                    flush=True,
                )
                candidates: List[str] = []
            else:
                rejected = [a for a in action_filter if a not in allowed]
                if rejected:
                    print(
                        f"⚠️  [WARN][ROLE_GUARD] Filtere {len(rejected)} rollenfremde/ungültige Action(s) "
                        f"für {eff_role} '{club_id}/{pid}': {rejected[:6]}",
                        flush=True,
                    )
                candidates = [a for a in action_filter if a in allowed]
                # Bei reinen celebrate_*-Läufen exklusives signature_celebration aus player.json nur für Outfield anhängen
                if eff_role == "outfield" and candidates and all(a.startswith("celebrate_") for a in candidates):
                    sig_act = str(pcfg.get("signature_celebration") or "").strip()
                    if sig_act and sig_act not in candidates and sig_act in allowed:
                        candidates.append(sig_act)
        else:
            candidates = get_actions_for_role(eff_role, manifest=manifest)

        per_act_audit = _extract_per_action_audit(p_audit)

        if delta and not force:
            to_render = set(p_audit.get("to_render_actions", []))
            ready_acts = set(p_audit.get("ready_actions", []))
            act_jobs = []
            for a in candidates:
                if a in role_manifest_actions or a in per_act_audit or a in ready_acts or a in to_render:
                    if a in to_render:
                        act_jobs.append(a)
                else:
                    # Vollständiger Disk-Delta-Check für explizit angeforderte Actions (z. B. celebrate_* in CAM_front)
                    is_ok, _, _, hyg_warns = check_action_disk_complete(
                        act_out_root=act_out_root,
                        club_id=club_id,
                        kit_id=p_kit,
                        player_id=pid,
                        action_id=a,
                        effective_cams=effective_cams,
                        face_mode=eff_face_mode,
                        project_root=root,
                        manifest=manifest,
                    )
                    for hw in hyg_warns:
                        print(f"⚠️  [WARN][HYGIENE] Stördatei/-ordner entdeckt: {hw}", flush=True)
                    if not is_ok:
                        act_jobs.append(a)
        else:
            act_jobs = list(candidates)

        if action_filter:
            display_audits.append(
                _build_filtered_audit_summary(
                    p_audit=p_audit,
                    candidates=candidates,
                    act_jobs=act_jobs,
                    club_id=club_id,
                    p_kit=p_kit,
                    pid=pid,
                    effective_cams=effective_cams,
                    root=root,
                    eff_face_mode=eff_face_mode,
                    manifest=manifest,
                )
            )
        else:
            display_audits.append(p_audit)

        skipped_actions += max(0, len(candidates) - len(act_jobs))
        if act_jobs:
            planned_jobs_by_player[pid] = act_jobs
            est_frames = _estimate_task_frames(
                p_audit=p_audit,
                act_jobs=act_jobs,
                num_cameras=len(effective_cams),
                action_filter=action_filter,
                effective_cams=effective_cams,
                project_root=root,
                manifest=manifest,
            )
            action_frames: Dict[str, int] = {}
            for aid in act_jobs:
                f_val = _extract_action_frames_from_info(per_act_audit.get(aid))
                if f_val <= 0:
                    f_val = _action_expected_frames_fallback(aid, effective_cams, root, manifest=manifest)
                action_frames[aid] = max(1, f_val)
            tasks.append(
                {
                    "club_id": club_id,
                    "player_id": pid,
                    "role": eff_role,
                    "actions": act_jobs,
                    "action_frames": action_frames,
                    "kit_id": p_kit,
                    "est_frames": est_frames,
                }
            )
        else:
            skipped_players += 1

    print_audit_report(club_id, eff_kit_label, display_audits, effective_cams, action_filter=action_filter)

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
    expect_branch: Optional[str] = None,
    expect_catalog_sha: Optional[str] = None,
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

    # Fail-Fast Pre-Flight Gate (Branch/SHA locks + Manifest consistency) before planning/rendering
    run_batch_preflight(
        project_root=root,
        action_filter=action_filter,
        role_filter=role_filter,
        kit_type=kit_type,
        kit_mode=kit_mode,
        expect_branch=expect_branch,
        expect_catalog_sha=expect_catalog_sha,
    )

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

    # Verify planned tasks pass strict role isolation & hygiene warnings before chunking/execution
    act_out_root = resolve_actions_output_dir(root, face_mode=eff_face_mode)
    hygiene_dirs = [
        act_out_root / t["club_id"] / t["kit_id"] / t["player_id"] / aid
        for t in all_tasks
        for aid in t.get("actions", [])
        if (act_out_root / t["club_id"] / t["kit_id"] / t["player_id"] / aid).is_dir()
    ]
    run_batch_preflight(
        project_root=root,
        tasks=all_tasks,
        action_filter=action_filter,
        role_filter=role_filter,
        kit_type=kit_type,
        kit_mode=kit_mode,
        check_disk_hygiene_dirs=hygiene_dirs,
    )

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
    expect_branch: Optional[str] = None,
    expect_catalog_sha: Optional[str] = None,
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
        expect_branch=expect_branch,
        expect_catalog_sha=expect_catalog_sha,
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


NON_ARCHIVE_ACTION_DIRS = frozenset({
    "bind_gk_idle_to_ball",
    "bind_ground_to_idle",
    "bind_ground_to_run",
    "bind_run_to_idle",
    "block_chest_turn_l",
    "block_chest_turn_r",
    "celebrate",
    "celebrate_thankful",
    "gk_falling",
    "jump",
    "preview_pose",
    "run_to_idle",
    "spin_to_l",
    "spin_to_r",
    "tpose",
    "turn_to_l",
    "turn_to_r",
})


def _get_non_archive_action_dirs(project_root: Optional[Path] = None) -> Set[str]:
    """Union aus festen Legacy-Hygiene-Namen und `config/actions/_archived/*.json`."""
    excludes: Set[str] = set(NON_ARCHIVE_ACTION_DIRS)
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    archived_dir = root / "config" / "actions" / "_archived"
    if archived_dir.is_dir():
        for p in archived_dir.glob("*.json"):
            if p.is_file() and not p.name.startswith("."):
                excludes.add(p.stem)
    return excludes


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

    legacy_excludes = _get_non_archive_action_dirs(project_root=project_root)
    if actions:
        req_actions = [str(a).strip() for a in actions if str(a).strip()]
        skipped_legacy = sorted({a for a in req_actions if a in legacy_excludes})
        eff_actions = [a for a in req_actions if a not in legacy_excludes]
    else:
        skipped_set: Set[str] = set()
        found_set: Set[str] = set()
        for pid in packed_players:
            for a_dir in (kit_dir / pid).iterdir():
                if not a_dir.is_dir() or a_dir.name == ".ipynb_checkpoints" or a_dir.name.startswith("._"):
                    continue
                if a_dir.name in legacy_excludes:
                    skipped_set.add(a_dir.name)
                    continue
                found_set.add(a_dir.name)
        skipped_legacy = sorted(skipped_set)
        eff_actions = sorted(found_set)

    if skipped_legacy:
        print(
            f"[SKIP][LEGACY] Ignoriere archivierte/excludierte Actions im Archiv-Plan "
            f"'{cid}/{kit}': {skipped_legacy}",
            flush=True,
        )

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
        "kit_id": kit,
        "actions": eff_actions,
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
    parser.add_argument(
        "--expect-branch",
        default=None,
        help="Optional fail-fast guard: abort with exit code 2 if current Git branch does not match",
    )
    parser.add_argument(
        "--expect-catalog-sha",
        default=None,
        help="Optional fail-fast guard: abort with exit code 2 if SHA-256 of config/engine/action_library.json does not match",
    )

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

    try:
        run_batch_preflight(
            project_root=PROJECT_ROOT,
            action_filter=action_filter,
            role_filter=effective_role,
            kit_type=args.kit,
            kit_mode=args.kit_mode,
            expect_branch=args.expect_branch,
            expect_catalog_sha=args.expect_catalog_sha,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"❌ [FAIL-FAST] Pre-Flight-Check fehlgeschlagen: {exc}", file=sys.stderr, flush=True)
        sys.exit(2)

    if args.audit:
        manifest = _load_manifest_for_root(PROJECT_ROOT)
        eff_face_mode = normalize_face_mode(args.face_mode)
        act_out_root = resolve_actions_output_dir(PROJECT_ROOT, face_mode=eff_face_mode)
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
                p_audit = audit_player_action_library(
                    club=cid,
                    kit=p_kit,
                    player_id=pid,
                    cameras=cams,
                    project_root=PROJECT_ROOT,
                    force=args.force,
                    face_mode=eff_face_mode,
                    strict_kit=True,
                )
                if action_filter:
                    eff_role = normalize_role(p_audit.get("role") or "outfield")
                    allowed = get_allowed_actions_for_role(eff_role, manifest=manifest)
                    role_manifest_actions = set(get_actions_for_role(eff_role, manifest=manifest))
                    cands = [a for a in action_filter if a in allowed]
                    to_render_set = set(p_audit.get("to_render_actions") or [])
                    pending = []
                    for aid in cands:
                        if aid in role_manifest_actions:
                            if aid in to_render_set:
                                pending.append(aid)
                        else:
                            ok_d, _, _, _ = check_action_disk_complete(
                                act_out_root=act_out_root,
                                club_id=cid,
                                kit_id=p_kit,
                                player_id=pid,
                                action_id=aid,
                                effective_cams=cams,
                                face_mode=eff_face_mode,
                                project_root=PROJECT_ROOT,
                                manifest=manifest,
                            )
                            if not ok_d:
                                pending.append(aid)
                    audits.append(
                        _build_filtered_audit_summary(
                            p_audit=p_audit,
                            candidates=cands,
                            act_jobs=pending,
                            club_id=cid,
                            p_kit=p_kit,
                            pid=pid,
                            effective_cams=cams,
                            root=PROJECT_ROOT,
                            eff_face_mode=eff_face_mode,
                            manifest=manifest,
                        )
                    )
                else:
                    audits.append(p_audit)
            print_audit_report(
                cid,
                args.kit_mode if args.kit_mode != "auto" else args.kit,
                audits,
                cams,
                action_filter=action_filter,
            )
        return

    try:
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
                expect_branch=args.expect_branch,
                expect_catalog_sha=args.expect_catalog_sha,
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
                expect_branch=args.expect_branch,
                expect_catalog_sha=args.expect_catalog_sha,
            )
    except (ValueError, RuntimeError) as exc:
        print(f"❌ [FAIL-FAST] Batch-Abbruch: {exc}", file=sys.stderr, flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
