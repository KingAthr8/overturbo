#!/usr/bin/env python3
"""
Deterministic Action Catalog Documentation Generator for OverTurbo.

Usage:
  python tools/generate_action_docs.py                 # writes docs/actions/ACTION_CATALOG.md (LF)
  python tools/generate_action_docs.py --check         # exit 0 if exact match, exit 1 on drift
  python tools/generate_action_docs.py --inspect-local # read-only stdout report (assets + optional Blender)
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
ACTIONS_DIR = ROOT / "config" / "actions"
LIBRARY_JSON = ROOT / "config" / "engine" / "action_library.json"
PLAYBACK_JSON = ROOT / "config" / "engine" / "action_playback.json"
ACTION_HUBS_PY = ROOT / "engine" / "pipeline" / "core" / "action_hubs.py"
CMD_ACTION_PY = ROOT / "engine" / "commands" / "cmd_action.py"
OUTPUT_MD = ROOT / "docs" / "actions" / "ACTION_CATALOG.md"


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _eval_round_call(node: ast.AST) -> Any:
    """Safely evaluates small literal expressions like round(8.0 / 30.0, 3)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_round_call(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _eval_round_call(node.left) / _eval_round_call(node.right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "round":
        args = [_eval_round_call(a) for a in node.args]
        return round(*args)
    if isinstance(node, ast.Tuple):
        return tuple(_eval_round_call(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_round_call(e) for e in node.elts]
    if isinstance(node, ast.Set):
        return {_eval_round_call(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        return {_eval_round_call(k): _eval_round_call(v) for k, v in zip(node.keys, node.values)}
    return None


def _parse_action_hubs() -> Tuple[Dict[Tuple[str, str], Tuple[str, float, int]], List[str]]:
    tree = ast.parse(ACTION_HUBS_PY.read_text(encoding="utf-8-sig"))
    bridge_map: Dict[Tuple[str, str], Tuple[str, float, int]] = {}
    native_transitions: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "BRIDGE_MAP" and node.value is not None:
                val = _eval_round_call(node.value)
                if isinstance(val, dict):
                    bridge_map = val
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "BRIDGE_MAP":
                    val = _eval_round_call(node.value)
                    if isinstance(val, dict):
                        bridge_map = val
                elif isinstance(t, ast.Name) and t.id == "NATIVE_TRANSITION_ACTIONS":
                    val = _eval_round_call(node.value)
                    if isinstance(val, (set, list, tuple)):
                        native_transitions = sorted(str(x) for x in val)
    return bridge_map, native_transitions


def _parse_ball_hold_actions() -> List[str]:
    tree = ast.parse(CMD_ACTION_PY.read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "BALL_HOLD_ACTIONS":
                    val = _eval_round_call(node.value)
                    if isinstance(val, (list, tuple, set)):
                        return sorted(str(x) for x in val)
    return []


def _scan_archived_refs(archived_ids: List[str]) -> Dict[str, List[str]]:
    """Finds file paths (no line numbers, for stable output) mentioning archived action IDs."""
    refs: Dict[str, Set[str]] = {aid: set() for aid in archived_ids}
    if not archived_ids:
        return {}
    pat = re.compile(r"\b(" + "|".join(re.escape(a) for a in sorted(archived_ids, key=len, reverse=True)) + r")\b")
    for base in (ROOT / "engine", ROOT / "tests"):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = p.relative_to(ROOT).as_posix()
            for m in pat.finditer(txt):
                refs[m.group(1)].add(rel)
    return {aid: sorted(paths) for aid, paths in sorted(refs.items())}


def _load_all_actions() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    active: List[Dict[str, Any]] = []
    archived: List[Dict[str, Any]] = []
    for p in sorted(ACTIONS_DIR.rglob("*.json")):
        rel = p.relative_to(ACTIONS_DIR)
        data = _load_json(p)
        aid = str(data.get("action_id") or data.get("id") or p.stem)
        category = rel.parts[0] if len(rel.parts) > 1 else "root"
        entry = {
            "action_id": aid,
            "rel_path": rel.as_posix(),
            "category": category,
            "data": data,
        }
        if "_archived" in rel.parts or "_archive" in rel.parts:
            archived.append(entry)
        else:
            active.append(entry)
    return active, archived


def _fmt_frames(timing: Dict[str, Any]) -> str:
    fs = timing.get("frame_start")
    fe = timing.get("frame_end")
    sub = bool(timing.get("allow_subrange", False))
    base = f"{fs}..{fe}" if fs is not None and fe is not None else "-"
    return f"{base} (sub)" if sub else base


def _fmt_views(data: Dict[str, Any], front_cam_set: Set[str], aid: str) -> str:
    views = data.get("views") or data.get("default_views")
    if isinstance(views, list) and views:
        return ", ".join(str(v) for v in views)
    if aid in front_cam_set:
        return "CAM_front (manifest)"
    return "8way (default)"


def _fmt_playback(pb_cfg: Optional[Dict[str, Any]]) -> str:
    if not pb_cfg:
        return "-"
    parts = []
    if "start_frame" in pb_cfg:
        parts.append(f"start={pb_cfg['start_frame']}")
    if "end_frame" in pb_cfg:
        parts.append(f"end={pb_cfg['end_frame']}")
    if pb_cfg.get("loop"):
        mode = pb_cfg.get("loop_mode", "forward")
        parts.append(f"loop({mode})")
    if pb_cfg.get("hold_last"):
        parts.append("hold_last")
    return ", ".join(parts) if parts else "-"


def generate_catalog_markdown() -> str:
    library = _load_json(LIBRARY_JSON)
    playback_all = (_load_json(PLAYBACK_JSON).get("actions") or {})
    bridge_map, native_transitions = _parse_action_hubs()
    ball_hold = _parse_ball_hold_actions()
    ball_hold_set = set(ball_hold)

    roles_cfg = library.get("roles") or {}
    outfield_set = set((roles_cfg.get("outfield") or {}).get("actions") or [])
    gk_set = set((roles_cfg.get("gk") or {}).get("actions") or [])
    front_cam_set = set((library.get("front_cam_celebrations") or {}).get("actions") or [])

    active_entries, archived_entries = _load_all_actions()
    archived_ids = sorted(e["action_id"] for e in archived_entries)
    archived_refs = _scan_archived_refs(archived_ids)

    def _role_of(aid: str, category: str) -> str:
        in_out = aid in outfield_set
        in_gk = aid in gk_set
        if in_out and in_gk:
            return "both"
        if in_gk or category == "gk":
            return "gk"
        if in_out:
            return "outfield"
        return "unlisted"

    active_rows: List[Tuple[str, str, str, str, str, str, str, str, str]] = []
    role_counts: Counter = Counter()
    cat_counts: Counter = Counter()
    hub_edge_counts: Counter = Counter()
    all_hubs: Set[str] = set()

    for e in active_entries:
        aid = e["action_id"]
        d = e["data"]
        cat = e["category"]
        role = _role_of(aid, cat)
        timing = d.get("timing") or {}
        usage = d.get("usage") or {}
        hubs = d.get("hubs") or {}
        sh = str(hubs.get("start_hub") or "-")
        eh = str(hubs.get("end_hub") or "-")
        cf = timing.get("contact_frame")
        br = bool(usage.get("ball_required", False))
        sb = bool(usage.get("supports_ball", False))
        bh = aid in ball_hold_set
        ball_str = f"{'Y' if br else 'N'} / {'Y' if sb else 'N'} / {'HOLD' if bh else '-'}"
        views_str = _fmt_views(d, front_cam_set, aid)
        pb_str = _fmt_playback(playback_all.get(aid))

        role_counts[role] += 1
        cat_counts[cat] += 1
        if sh != "-" and eh != "-":
            hub_edge_counts[(sh, eh)] += 1
            all_hubs.add(sh)
            all_hubs.add(eh)

        active_rows.append((
            role,
            cat,
            aid,
            f"{role}/{cat}",
            _fmt_frames(timing),
            str(cf) if cf is not None else "-",
            f"{sh} → {eh}",
            ball_str,
            views_str,
            pb_str,
        ))

    active_rows.sort(key=lambda r: (r[0], r[1], r[2]))

    lines: List[str] = [
        "# Action Catalog",
        "",
        "> **AUTO-GENERIERT — nicht von Hand editieren!**",
        "> Neu erzeugen via `python tools/generate_action_docs.py` / prüfen via `python tools/generate_action_docs.py --check`.",
        "",
        "## 1. Kennzahlen",
        "",
        f"- **Aktive Action-JSONs (`config/actions/` ohne `_archived/`):** `{len(active_entries)}`",
        f"  - nach Rolle (Manifest): "
        + ", ".join(f"`{k}`: `{v}`" for k, v in sorted(role_counts.items())),
        f"  - nach Ordner: "
        + ", ".join(f"`{k}`: `{v}`" for k, v in sorted(cat_counts.items())),
        f"- **Archivierte Action-JSONs (`config/actions/_archived/`):** `{len(archived_entries)}`",
        f"- **`BRIDGE_MAP`-Brücken (`action_hubs.py`):** `{len(bridge_map)}`",
        f"- **`NATIVE_TRANSITION_ACTIONS`:** `{len(native_transitions)}` | **`BALL_HOLD_ACTIONS`:** `{len(ball_hold)}`",
        "",
        "## 2. Aktive Actions",
        "",
        "| `action_id` | Rolle/Ordner | JSON-Frames | `contact_frame` | `start_hub → end_hub` | `ball_req / supports / BALL_HOLD` | Kameras | `action_playback` |",
        "|---|---|---:|---:|---|---|---|---|",
    ]

    for r in active_rows:
        lines.append(
            f"| `{r[2]}` | `{r[3]}` | `{r[4]}` | `{r[5]}` | `{r[6]}` | `{r[7]}` | `{r[8]}` | `{r[9]}` |"
        )

    lines.extend([
        "",
        "## 3. Hub-Graph (`stateDiagram-v2`)",
        "",
        "```mermaid",
        "stateDiagram-v2",
    ])
    for (sh, eh), (bid, _dur, frames) in sorted(bridge_map.items()):
        lines.append(f'    {sh} --> {eh} : "BRIDGE: {bid} ({frames}f)"')
    for (sh, eh), cnt in sorted(hub_edge_counts.items()):
        lines.append(f'    {sh} --> {eh} : "{cnt} active action(s)"')
    lines.extend([
        "```",
        "",
        "## 4. `NATIVE_TRANSITION_ACTIONS` & `BALL_HOLD_ACTIONS`",
        "",
        "- **`NATIVE_TRANSITION_ACTIONS`** (`engine/pipeline/core/action_hubs.py`): "
        + ", ".join(f"`{a}`" for a in native_transitions),
        "- **`BALL_HOLD_ACTIONS`** (`engine/commands/cmd_action.py`): "
        + ", ".join(f"`{a}`" for a in ball_hold),
        "",
        "## 5. Archivierte Actions (`config/actions/_archived/`)",
        "",
        "| `action_id` | JSON-Frames | `start_hub → end_hub` | Verbliebene Fundstellen (`engine/` & `tests/`) |",
        "|---|---:|---|---|",
    ])

    for e in sorted(archived_entries, key=lambda x: x["action_id"]):
        aid = e["action_id"]
        d = e["data"]
        timing = d.get("timing") or {}
        hubs = d.get("hubs") or {}
        sh = str(hubs.get("start_hub") or "-")
        eh = str(hubs.get("end_hub") or "-")
        rlist = archived_refs.get(aid) or []
        rstr = ", ".join(f"`{p}`" for p in rlist) if rlist else "-"
        lines.append(f"| `{aid}` | `{_fmt_frames(timing)}` | `{sh} → {eh}` | {rstr} |")

    lines.append("")
    return "\n".join(lines)


def _find_blender_exe() -> Optional[str]:
    found = shutil.which("blender")
    if found:
        return found
    for cand in (r"C:\tools\Blender Foundation\Blender 5.0\blender.exe",):
        if Path(cand).is_file():
            return cand
    return None


def run_inspect_local() -> None:
    active_entries, _ = _load_all_actions()
    assets_root = ROOT / "assets" / "actions_stylized"
    print("=== INSPECT LOCAL: assets/actions_stylized/ sample ===")
    if not assets_root.is_dir():
        print("  assets/actions_stylized/ not found.")
    else:
        for e in sorted(active_entries, key=lambda x: x["action_id"]):
            aid = e["action_id"]
            hits = sorted(assets_root.glob(f"*/*/*/{aid}/CAM_front"))
            if not hits:
                print(f"  {aid}: MISSING")
                continue
            sample_dir = hits[0]
            frames = sorted(p.name for p in sample_dir.glob("*.webp"))
            rel = sample_dir.relative_to(assets_root).as_posix()
            if frames:
                print(f"  {aid}: {len(frames)}f ({frames[0]}..{frames[-1]}) [{rel}]")
            else:
                print(f"  {aid}: 0f [{rel}]")

    blender_exe = _find_blender_exe()
    player_blend = ROOT / "blender" / "player.blend"
    print("\n=== INSPECT LOCAL: blender/player.blend vs JSON frame_range ===")
    if not blender_exe or not player_blend.is_file():
        print("  Blender executable or blender/player.blend not found; skipping.")
        return

    json_ranges = {}
    for e in active_entries:
        t = e["data"].get("timing") or {}
        if t.get("frame_start") is not None and t.get("frame_end") is not None:
            json_ranges[e["action_id"]] = (int(t["frame_start"]), int(t["frame_end"]))

    py_expr = (
        "import bpy, json; "
        "out = {a.name: [int(round(a.frame_range[0])), int(round(a.frame_range[1]))] for a in sorted(bpy.data.actions, key=lambda x: x.name)}; "
        "print('@@BLEND_RANGES@@' + json.dumps(out))"
    )
    proc = subprocess.run(
        [blender_exe, "--background", str(player_blend), "--python-expr", py_expr],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("@@BLEND_RANGES@@"):
            blend_ranges = json.loads(line[len("@@BLEND_RANGES@@") :])
            for aid, (j0, j1) in sorted(json_ranges.items()):
                ba = blend_ranges.get(aid)
                if ba is None:
                    print(f"  {aid}: JSON={j0}..{j1} | BLEND=MISSING")
                elif (ba[0], ba[1]) != (j0, j1):
                    print(f"  {aid}: JSON={j0}..{j1} | BLEND={ba[0]}..{ba[1]} (DIFF)")
            break


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate OverTurbo ACTION_CATALOG.md")
    parser.add_argument("--check", action="store_true", help="Exit 1 if ACTION_CATALOG.md is out of date")
    parser.add_argument("--inspect-local", action="store_true", help="Read-only local asset & Blender report to stdout")
    args = parser.parse_args()

    if args.inspect_local:
        run_inspect_local()
        return 0

    rendered = generate_catalog_markdown()
    if args.check:
        if not OUTPUT_MD.is_file():
            print(f"[DRIFT] Missing file: {OUTPUT_MD.relative_to(ROOT).as_posix()}", file=sys.stderr)
            return 1
        existing = OUTPUT_MD.read_bytes().decode("utf-8")
        if existing != rendered:
            diff = list(difflib.unified_diff(
                existing.splitlines(),
                rendered.splitlines(),
                fromfile="ACTION_CATALOG.md (disk)",
                tofile="ACTION_CATALOG.md (generated)",
                lineterm="",
            ))
            print("\n".join(diff[:40]), file=sys.stderr)
            return 1
        print("[OK] ACTION_CATALOG.md is up to date.")
        return 0

    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_bytes(rendered.encode("utf-8"))
    print(f"[WROTE] {OUTPUT_MD.relative_to(ROOT).as_posix()} ({len(rendered)} bytes, LF)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
