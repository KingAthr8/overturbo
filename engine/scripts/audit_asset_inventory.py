#!/usr/bin/env python3
"""
Fast single-pass `os.scandir()` asset inventory auditor for OverTurbo stylized/photo caches.

Checks in ONE pass over `assets/actions_stylized/` (read-only):
  - Roster & catalog completeness (18 clubs x home/away/gk_home, SSOT core_15 + action_library.json)
  - Exact frame ranges (`frame_start..frame_end`), extra frames, zero-byte & junk files
  - Action-level `cache_metadata.json` `frame_start`/`frame_end` parity
  - Identity drift across actions per player (`face_sha256`, `face_archetype`, `face_mode`,
    `hair_type`, `boot_color`, `colors`, `is_captain`, `kit_pattern`)
  - `mtime` clustering (`min`, `max`, `spread_days`) + global `mtime_overview` date buckets per action
  - Optional `--min-mtime ACTION=YYYY-MM-DD` freshness cutoffs
  - Computes `ready_to_pack` per (club, kit) and prints a compact `CLUB | HOME | AWAY | GK_HOME` table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.path_resolver import resolve_actions_output_dir
from engine.pipeline.core.action_library import (
    get_action_render_trim,
    get_action_views,
    get_actions_for_role,
    get_front_cam_celebrations,
    load_action_library_manifest,
)

IDENTITY_FIELDS: Tuple[str, ...] = (
    "face_sha256",
    "face_archetype",
    "face_mode",
    "hair_type",
    "boot_color",
    "colors",
    "is_captain",
    "kit_pattern",
)


def _fmt_ts(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_date(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def _canon_val(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _canon_val(val[k]) for k in sorted(val)}
    if isinstance(val, list):
        return [_canon_val(v) for v in val]
    return val


def _parse_min_mtime_args(raw_specs: Sequence[str]) -> Dict[str, float]:
    cutoffs: Dict[str, float] = {}
    for item in raw_specs:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Invalid --min-mtime spec (expected ACTION=YYYY-MM-DD): {part!r}")
            act_spec, date_str = part.split("=", 1)
            act_spec = act_spec.strip()
            date_str = date_str.strip()
            fmt = "%Y-%m-%d %H:%M:%S" if " " in date_str else "%Y-%m-%d"
            dt = datetime.strptime(date_str, fmt)
            cutoffs[act_spec] = dt.timestamp()
    return cutoffs


def _load_core15_rosters(project_root: Path) -> Tuple[List[str], Dict[str, List[str]], Dict[str, List[str]]]:
    leagues_dir = project_root / "leagues" / "bundesliga"
    clubs = sorted(p.name for p in leagues_dir.iterdir() if p.is_dir())
    out_roster: Dict[str, List[str]] = {}
    gk_roster: Dict[str, List[str]] = {}
    for cid in clubs:
        pdir = leagues_dir / cid / "configs" / "players"
        out_p: List[str] = []
        gk_p: List[str] = []
        if pdir.is_dir():
            for jf in sorted(pdir.glob("*.json")):
                try:
                    data = json.loads(jf.read_text(encoding="utf-8-sig"))
                except Exception:
                    continue
                if str(data.get("render_tier", "")).lower() != "core_15":
                    continue
                pos = str(data.get("position", "")).upper()
                role = str(data.get("role", "")).lower()
                if pos in ("GK", "TW", "GOALKEEPER") or role == "gk":
                    gk_p.append(jf.stem)
                else:
                    out_p.append(jf.stem)
        out_roster[cid] = sorted(out_p)
        gk_roster[cid] = sorted(gk_p)
    return clubs, out_roster, gk_roster


def _scan_action_dir(
    action_path: Path,
    exp_cams: Sequence[str],
    exp_fs: int,
    exp_fe: int,
) -> Dict[str, Any]:
    """Single-pass os.scandir() inspection of one `<club>/<kit>/<player>/<action>` folder."""
    exp_cam_set = set(exp_cams)
    exp_frame_count = max(1, exp_fe - exp_fs + 1)

    total_bytes = 0
    webp_count = 0
    meta_count = 0
    extra_frames = 0
    zero_byte_files: List[str] = []
    junk_files: List[str] = []
    extra_cams: List[str] = []
    missing_cams: List[str] = []
    incomplete_cams: Dict[str, int] = {}

    min_mtime: Optional[float] = None
    max_mtime: Optional[float] = None
    action_meta: Optional[Dict[str, Any]] = None
    meta_range_mismatch: Optional[Tuple[Any, Any]] = None

    found_cams: Set[str] = set()

    try:
        entries = list(os.scandir(action_path))
    except OSError:
        return {
            "exists": False,
            "complete": False,
            "total_bytes": 0,
            "webp_count": 0,
            "meta_count": 0,
            "extra_frames": 0,
            "zero_byte_files": [],
            "junk_files": [],
            "missing_cams": list(exp_cams),
            "extra_cams": [],
            "incomplete_cams": {},
            "min_mtime": None,
            "max_mtime": None,
            "meta": None,
            "meta_range_mismatch": None,
        }

    for entry in entries:
        if entry.is_file(follow_symlinks=False):
            st = entry.stat(follow_symlinks=False)
            total_bytes += st.st_size
            if st.st_size == 0:
                zero_byte_files.append(entry.name)
            if entry.name == "cache_metadata.json":
                meta_count += 1
                try:
                    action_meta = json.loads(Path(entry.path).read_text(encoding="utf-8-sig"))
                    cfs = action_meta.get("frame_start")
                    cfe = action_meta.get("frame_end")
                    if cfs != exp_fs or cfe != exp_fe:
                        meta_range_mismatch = (cfs, cfe)
                except Exception as ex:
                    meta_range_mismatch = ("PARSE_ERR", str(ex))
            else:
                junk_files.append(entry.name)
            continue

        if not entry.is_dir(follow_symlinks=False):
            junk_files.append(entry.name)
            continue

        cam_name = entry.name
        found_cams.add(cam_name)
        if cam_name not in exp_cam_set:
            extra_cams.append(cam_name)

        valid_frames_in_cam = 0
        try:
            cam_entries = list(os.scandir(entry.path))
        except OSError:
            cam_entries = []

        for ce in cam_entries:
            if not ce.is_file(follow_symlinks=False):
                junk_files.append(f"{cam_name}/{ce.name}")
                continue
            st = ce.stat(follow_symlinks=False)
            total_bytes += st.st_size
            if st.st_size == 0:
                zero_byte_files.append(f"{cam_name}/{ce.name}")
            name = ce.name
            if name.endswith(".webp") or name.endswith(".WEBP"):
                webp_count += 1
                stem = name[:-5]
                if stem.isdigit():
                    fnum = int(stem)
                    if exp_fs <= fnum <= exp_fe:
                        if st.st_size > 0:
                            valid_frames_in_cam += 1
                    else:
                        extra_frames += 1
                else:
                    junk_files.append(f"{cam_name}/{name}")
                mt = st.st_mtime
                if min_mtime is None or mt < min_mtime:
                    min_mtime = mt
                if max_mtime is None or mt > max_mtime:
                    max_mtime = mt
            elif name == "cache_metadata.json":
                meta_count += 1
            else:
                junk_files.append(f"{cam_name}/{name}")

        if cam_name in exp_cam_set and valid_frames_in_cam < exp_frame_count:
            incomplete_cams[cam_name] = exp_frame_count - valid_frames_in_cam

    for cam in exp_cams:
        if cam not in found_cams:
            missing_cams.append(cam)

    complete = (
        not missing_cams
        and not incomplete_cams
        and not extra_cams
        and extra_frames == 0
        and not zero_byte_files
        and not junk_files
        and meta_range_mismatch is None
    )

    return {
        "exists": True,
        "complete": complete,
        "total_bytes": total_bytes,
        "webp_count": webp_count,
        "meta_count": meta_count,
        "extra_frames": extra_frames,
        "zero_byte_files": zero_byte_files,
        "junk_files": junk_files,
        "missing_cams": missing_cams,
        "extra_cams": extra_cams,
        "incomplete_cams": incomplete_cams,
        "min_mtime": min_mtime,
        "max_mtime": max_mtime,
        "meta": action_meta,
        "meta_range_mismatch": meta_range_mismatch,
    }


def _scan_size_only(root: Path) -> Tuple[int, int]:
    b = 0
    f = 0
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            for e in os.scandir(cur):
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                elif e.is_file(follow_symlinks=False):
                    b += e.stat(follow_symlinks=False).st_size
                    f += 1
        except OSError:
            pass
    return b, f


def run_inventory(
    project_root: Path,
    face_mode: str = "stylized",
    min_mtimes: Optional[Dict[str, float]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    min_mtimes = min_mtimes or {}

    act_root = resolve_actions_output_dir(project_root, face_mode=face_mode)
    manifest = load_action_library_manifest(project_root / "config" / "engine" / "action_library.json")
    out_8way = get_actions_for_role("outfield", manifest=manifest)
    fc_acts = get_front_cam_celebrations(manifest=manifest)
    gk_acts = get_actions_for_role("gk", manifest=manifest)
    out_all = out_8way + fc_acts

    all_active = sorted(set(out_all) | set(gk_acts))
    trims = {a: get_action_render_trim(a, project_root=project_root) for a in all_active}
    views_map = {a: get_action_views(a, manifest=manifest, project_root=project_root) for a in all_active}

    clubs, ssot_out, ssot_gk = _load_core15_rosters(project_root)

    # Global accumulators
    total_bytes = 0
    total_webp = 0
    total_meta = 0
    preview_bytes = 0
    preview_files = 0

    foreign_clubs: List[str] = []
    foreign_kits: List[str] = []
    foreign_players: List[str] = []
    archived_or_unknown_actions: Dict[str, int] = defaultdict(int)
    extra_frames_by_action: Dict[str, int] = defaultdict(int)
    meta_mismatch_by_action: Dict[str, int] = defaultdict(int)
    zero_byte_count = 0
    junk_files_sample: List[str] = []
    junk_files_count = 0

    # mtime clustering globally per action
    action_mtime_min: Dict[str, float] = {}
    action_mtime_max: Dict[str, float] = {}
    action_mtime_buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # Identity drift & min-mtime violations
    identity_drift_across_actions: List[Dict[str, Any]] = []
    min_mtime_violations: List[Dict[str, Any]] = []

    club_results: Dict[str, Dict[str, Any]] = {}
    ready_to_pack: Dict[str, Dict[str, bool]] = {}

    # Top-level scan for unexpected entries (besides 18 clubs + preview)
    if act_root.is_dir():
        for entry in sorted(os.scandir(act_root), key=lambda e: e.name):
            if entry.name == "preview" and entry.is_dir(follow_symlinks=False):
                pb, pf = _scan_size_only(Path(entry.path))
                preview_bytes += pb
                preview_files += pf
                total_bytes += pb
            elif entry.name not in ssot_out:
                foreign_clubs.append(entry.name)

    for idx, cid in enumerate(clubs, start=1):
        c_t0 = time.perf_counter()
        club_dir = act_root / cid
        club_results[cid] = {}
        ready_to_pack[cid] = {}

        if club_dir.is_dir():
            for ke in os.scandir(club_dir):
                if ke.name == "preview" and ke.is_dir(follow_symlinks=False):
                    pb, pf = _scan_size_only(Path(ke.path))
                    preview_bytes += pb
                    preview_files += pf
                    total_bytes += pb
                elif ke.name not in ("home", "away", "gk_home"):
                    foreign_kits.append(f"{cid}/{ke.name}")

        for kit in ("home", "away", "gk_home"):
            kit_dir = club_dir / kit
            expected_players = ssot_gk[cid] if kit == "gk_home" else ssot_out[cid]
            expected_actions = gk_acts if kit == "gk_home" else out_all
            expected_action_set = set(expected_actions)
            expected_player_set = set(expected_players)

            kit_bytes = 0
            kit_complete_players = 0
            kit_missing_slots = 0
            kit_incomplete_slots = 0
            kit_extra_frames = 0
            kit_meta_mismatches = 0
            kit_drift_players = 0
            kit_cutoff_violations = 0
            kit_foreign_players: List[str] = []
            kit_archived_actions: Dict[str, int] = defaultdict(int)
            kit_action_ready_counts: Dict[str, int] = defaultdict(int)
            kit_action_mtimes: Dict[str, List[float]] = defaultdict(list)

            if kit_dir.is_dir():
                for pe in os.scandir(kit_dir):
                    if not pe.is_dir(follow_symlinks=False):
                        junk_files_count += 1
                        if len(junk_files_sample) < 25:
                            junk_files_sample.append(f"{cid}/{kit}/{pe.name}")
                        continue
                    if pe.name not in expected_player_set:
                        foreign_players.append(f"{cid}/{kit}/{pe.name}")
                        kit_foreign_players.append(pe.name)

            for pid in expected_players:
                p_dir = kit_dir / pid
                if not p_dir.is_dir():
                    kit_missing_slots += len(expected_actions)
                    continue

                # Check for unexpected/archived action dirs inside player folder
                present_action_dirs: Set[str] = set()
                for ae in os.scandir(p_dir):
                    if not ae.is_dir(follow_symlinks=False):
                        junk_files_count += 1
                        if len(junk_files_sample) < 25:
                            junk_files_sample.append(f"{cid}/{kit}/{pid}/{ae.name}")
                        continue
                    if ae.name not in expected_action_set:
                        archived_or_unknown_actions[ae.name] += 1
                        kit_archived_actions[ae.name] += 1
                    else:
                        present_action_dirs.add(ae.name)

                player_ready_actions = 0
                # Track identity field values across all rendered actions of this player
                field_values: Dict[str, Dict[str, List[str]]] = {f: defaultdict(list) for f in IDENTITY_FIELDS}

                for aid in expected_actions:
                    if aid not in present_action_dirs:
                        kit_missing_slots += 1
                        continue
                    exp_fs, exp_fe = trims[aid]
                    exp_cams = views_map[aid]
                    res = _scan_action_dir(p_dir / aid, exp_cams, exp_fs, exp_fe)

                    kit_bytes += res["total_bytes"]
                    total_bytes += res["total_bytes"]
                    total_webp += res["webp_count"]
                    total_meta += res["meta_count"]
                    zero_byte_count += len(res["zero_byte_files"])
                    if res["junk_files"]:
                        junk_files_count += len(res["junk_files"])
                        for jf in res["junk_files"]:
                            if len(junk_files_sample) < 25:
                                junk_files_sample.append(f"{cid}/{kit}/{pid}/{aid}/{jf}")

                    if res["extra_frames"] > 0:
                        extra_frames_by_action[aid] += res["extra_frames"]
                        kit_extra_frames += res["extra_frames"]
                    if res["meta_range_mismatch"] is not None:
                        meta_mismatch_by_action[aid] += 1
                        kit_meta_mismatches += 1

                    if res["complete"]:
                        player_ready_actions += 1
                        kit_action_ready_counts[aid] += 1
                    else:
                        kit_incomplete_slots += 1

                    mn, mx = res["min_mtime"], res["max_mtime"]
                    if mn is not None and mx is not None:
                        kit_action_mtimes[aid].append(mn)
                        if aid not in action_mtime_min or mn < action_mtime_min[aid]:
                            action_mtime_min[aid] = mn
                        if aid not in action_mtime_max or mx > action_mtime_max[aid]:
                            action_mtime_max[aid] = mx
                        action_mtime_buckets[aid][_fmt_date(mx)] += 1

                        cutoff = min_mtimes.get(aid)
                        if cutoff is not None and mn < cutoff:
                            kit_cutoff_violations += 1
                            min_mtime_violations.append({
                                "club": cid,
                                "kit": kit,
                                "player": pid,
                                "action": aid,
                                "min_mtime": _fmt_ts(mn),
                                "cutoff": _fmt_ts(cutoff),
                            })

                    md = res["meta"]
                    if isinstance(md, dict):
                        for fld in IDENTITY_FIELDS:
                            val = md.get(fld)
                            sig_str = json.dumps(_canon_val(val), sort_keys=True, ensure_ascii=False)
                            field_values[fld][sig_str].append(aid)

                if player_ready_actions == len(expected_actions):
                    kit_complete_players += 1

                # Detect identity drift across this player's actions
                drifted_fields: Dict[str, Any] = {}
                for fld, val_map in field_values.items():
                    if len(val_map) > 1:
                        drifted_fields[fld] = {
                            k: {"count": len(v), "sample_actions": v[:4]}
                            for k, v in sorted(val_map.items(), key=lambda kv: -len(kv[1]))
                        }
                if drifted_fields:
                    kit_drift_players += 1
                    identity_drift_across_actions.append({
                        "club": cid,
                        "kit": kit,
                        "player": pid,
                        "drifted_fields": drifted_fields,
                    })

            total_expected_slots = len(expected_players) * len(expected_actions)
            total_ready_slots = sum(kit_action_ready_counts.values())
            is_ready = (
                kit_complete_players == len(expected_players)
                and kit_missing_slots == 0
                and kit_incomplete_slots == 0
                and kit_extra_frames == 0
                and kit_meta_mismatches == 0
                and kit_cutoff_violations == 0
                and not kit_foreign_players
                and not kit_archived_actions
            )
            ready_to_pack[cid][kit] = is_ready

            # Classify kit status label for table
            if is_ready and kit_drift_players == 0:
                status_label = f"READY ({kit_complete_players}/{len(expected_players)})"
            elif is_ready and kit_drift_players > 0:
                status_label = f"READY*drift({kit_drift_players})"
            elif total_ready_slots == 0:
                status_label = "EMPTY (0)"
            else:
                # Check uniform partial action count per player
                per_player_acts = total_ready_slots / max(1, len(expected_players))
                if abs(per_player_acts - round(per_player_acts)) < 1e-6 and kit_incomplete_slots == 0:
                    status_label = f"PARTIAL ({int(round(per_player_acts))}/{len(expected_actions)}a)"
                else:
                    status_label = f"MIX ({total_ready_slots}/{total_expected_slots})"
                if kit_cutoff_violations > 0:
                    status_label += f"!old({kit_cutoff_violations})"

            club_results[cid][kit] = {
                "status": status_label,
                "ready_to_pack": is_ready,
                "players_expected": len(expected_players),
                "players_complete": kit_complete_players,
                "actions_expected": len(expected_actions),
                "slots_ready": total_ready_slots,
                "slots_expected": total_expected_slots,
                "slots_missing": kit_missing_slots,
                "slots_incomplete": kit_incomplete_slots,
                "extra_frames": kit_extra_frames,
                "meta_mismatches": kit_meta_mismatches,
                "drift_players": kit_drift_players,
                "cutoff_violations": kit_cutoff_violations,
                "foreign_players": kit_foreign_players,
                "archived_actions": dict(kit_archived_actions),
                "size_mb": round(kit_bytes / (1024 * 1024), 2),
            }

        if not quiet:
            dt_c = time.perf_counter() - c_t0
            h_s = club_results[cid]["home"]["status"]
            a_s = club_results[cid]["away"]["status"]
            g_s = club_results[cid]["gk_home"]["status"]
            print(f"[{idx:02d}/{len(clubs):02d}] {cid:<26s} | HOME={h_s:<18s} | AWAY={a_s:<18s} | GK={g_s:<14s} ({dt_c:.2f}s)", flush=True)

    # Build global mtime_overview per action
    mtime_overview: Dict[str, Any] = {}
    for aid in all_active:
        mn = action_mtime_min.get(aid)
        mx = action_mtime_max.get(aid)
        spread_days = round((mx - mn) / 86400.0, 2) if (mn is not None and mx is not None) else None
        mtime_overview[aid] = {
            "min": _fmt_ts(mn),
            "max": _fmt_ts(mx),
            "spread_days": spread_days,
            "date_buckets": dict(sorted(action_mtime_buckets.get(aid, {}).items())),
        }

    elapsed = round(time.perf_counter() - t0, 2)

    # Summarize identity drift by field
    drift_by_field: Dict[str, int] = defaultdict(int)
    for item in identity_drift_across_actions:
        for fld in item["drifted_fields"]:
            drift_by_field[fld] += 1

    report: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "actions_root": str(act_root),
        "face_mode": face_mode,
        "catalog_counts": {
            "outfield_8way": len(out_8way),
            "front_cam_celebrations": len(fc_acts),
            "gk": len(gk_acts),
            "unique_active": len(all_active),
        },
        "disk_summary": {
            "total_gb": round(total_bytes / (1024 ** 3), 3),
            "total_mb": round(total_bytes / (1024 ** 2), 2),
            "total_webp": total_webp,
            "total_meta": total_meta,
            "preview_mb": round(preview_bytes / (1024 ** 2), 2),
            "preview_files": preview_files,
        },
        "hygiene": {
            "foreign_clubs": foreign_clubs,
            "foreign_kits": foreign_kits,
            "foreign_players_count": len(foreign_players),
            "foreign_players_sample": foreign_players[:20],
            "archived_or_unknown_actions": dict(archived_or_unknown_actions),
            "extra_frames_by_action": dict(extra_frames_by_action),
            "meta_mismatch_by_action": dict(meta_mismatch_by_action),
            "zero_byte_count": zero_byte_count,
            "junk_files_count": junk_files_count,
            "junk_files_sample": junk_files_sample,
        },
        "min_mtime_cutoffs": {k: _fmt_ts(v) for k, v in sorted(min_mtimes.items())},
        "min_mtime_violations_count": len(min_mtime_violations),
        "min_mtime_violations": min_mtime_violations[:100],
        "identity_drift_count": len(identity_drift_across_actions),
        "identity_drift_by_field": dict(sorted(drift_by_field.items(), key=lambda kv: -kv[1])),
        "identity_drift_across_actions": identity_drift_across_actions,
        "mtime_overview": mtime_overview,
        "ready_to_pack": ready_to_pack,
        "clubs": club_results,
    }
    return report


def print_club_table(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 92)
    print(f"{'CLUB':<28s} | {'HOME':<18s} | {'AWAY':<18s} | {'GK_HOME':<16s}")
    print("-" * 92)
    for cid, kits in report["clubs"].items():
        print(
            f"{cid:<28s} | {kits['home']['status']:<18s} | "
            f"{kits['away']['status']:<18s} | {kits['gk_home']['status']:<16s}"
        )
    print("=" * 92)
    ds = report["disk_summary"]
    hy = report["hygiene"]
    print(
        f"Disk: {ds['total_gb']:.3f} GB ({ds['total_webp']:,} webp, {ds['total_meta']:,} meta, "
        f"preview={ds['preview_mb']:.2f} MB) | Elapsed: {report['elapsed_sec']}s"
    )
    print(
        f"Hygiene: foreign_clubs={len(hy['foreign_clubs'])}, foreign_kits={len(hy['foreign_kits'])}, "
        f"foreign_players={hy['foreign_players_count']}, archived_acts={len(hy['archived_or_unknown_actions'])}, "
        f"extra_frames={sum(hy['extra_frames_by_action'].values())}, meta_mismatch={sum(hy['meta_mismatch_by_action'].values())}, "
        f"zero_byte={hy['zero_byte_count']}, junk={hy['junk_files_count']}"
    )
    print(
        f"Cutoffs: violations={report['min_mtime_violations_count']} | "
        f"Identity drift players={report['identity_drift_count']} ({report['identity_drift_by_field']})"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fast single-pass OverTurbo asset inventory audit.")
    parser.add_argument("--face-mode", default="stylized", choices=("stylized", "photo"))
    parser.add_argument(
        "--min-mtime",
        action="append",
        default=[],
        help="Minimum WebP mtime cutoff as ACTION=YYYY-MM-DD (repeatable or comma-separated).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output JSON report path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-club progress lines.")
    args = parser.parse_args(argv)

    cutoffs = _parse_min_mtime_args(args.min_mtime)
    report = run_inventory(
        project_root=PROJECT_ROOT,
        face_mode=args.face_mode,
        min_mtimes=cutoffs,
        quiet=args.quiet,
    )
    print_club_table(report)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Report written: {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
