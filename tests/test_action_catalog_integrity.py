"""Action-Catalog Integrity Guard for OverTurbo resolvers and playback config.

Verifies:
1. Zero active references to known phantom/archived actions in engine/pipeline/resolvers/**.
2. Every concrete `action_id` literal emitted in engine/pipeline/resolvers/** exists in
   config/engine/action_library.json (or is a valid alias in config/engine/action_playback.json).
3. Symmetric *_l / *_r entries in config/engine/action_playback.json.
4. Regression checks for Batch-1 cleanup fixes (lob_finish, parry finesse, closeup pool).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESOLVERS_DIR = PROJECT_ROOT / "engine" / "pipeline" / "resolvers"
ACTION_LIBRARY_PATH = PROJECT_ROOT / "config" / "engine" / "action_library.json"
ACTION_PLAYBACK_PATH = PROJECT_ROOT / "config" / "engine" / "action_playback.json"

# Explicitly forbidden phantom or archived action IDs (must never appear in resolvers)
FORBIDDEN_ACTION_IDS: Set[str] = {
    "finesse_shot_l",
    "finesse_shot_r",
    "block_chest_turn_l",
    "block_chest_turn_r",
    "spin_to_l",
    "spin_to_r",
}

# Documented non-catalog sentinel/internal strings checked or emitted in legacy paths
ALLOWED_NON_CATALOG_ACTION_STRINGS: Set[str] = {
    "",
    "auto",
    "none",
    "free_kick",          # legacy comparison token in penalty_timeline.py
    "gk_catch_middle",    # internal synthetic sentinel before gk_idle_ball resolution
    "gk_falling",         # legacy freeze-check comparison token in gk_resolver.py
    "bind_ground_to_idle",  # legacy check token if present
}


def _load_active_catalog_actions() -> Set[str]:
    lib = json.loads(ACTION_LIBRARY_PATH.read_text(encoding="utf-8-sig"))
    active: Set[str] = set()
    for role_cfg in (lib.get("roles") or {}).values():
        active.update(role_cfg.get("actions") or [])
    active.update((lib.get("front_cam_celebrations") or {}).get("actions") or [])
    # Add valid playback aliases whose source_action is in the active catalog
    pb = json.loads(ACTION_PLAYBACK_PATH.read_text(encoding="utf-8-sig"))
    for act_id, cfg in (pb.get("actions") or {}).items():
        src = cfg.get("source_action")
        if src and src in active:
            active.add(act_id)
    return active


def _iter_resolver_py_files() -> List[Path]:
    files = sorted(p for p in RESOLVERS_DIR.rglob("*.py") if "__pycache__" not in p.parts)
    pm = PROJECT_ROOT / "engine" / "pipeline" / "playbook_models.py"
    if pm.is_file():
        files.append(pm)
    return files


def _extract_emitted_action_id_literals(py_path: Path) -> List[Tuple[int, str]]:
    """Extracts concrete string literals used as `action_id` dict values or keyword args."""
    tree = ast.parse(py_path.read_text(encoding="utf-8-sig"), filename=str(py_path))
    hits: List[Tuple[int, str]] = []

    for node in ast.walk(tree):
        # Dict literal: {"action_id": "powershot_r", ...}
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "action_id"
                    and isinstance(v, ast.Constant)
                    and isinstance(v.value, str)
                ):
                    hits.append((v.lineno, v.value))
        # Keyword arg: schedule_actor_action(..., action_id="pass_r", ...)
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "action_id"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    hits.append((kw.value.lineno, kw.value.value))
    return hits


def test_no_forbidden_phantom_or_archived_actions_in_resolvers():
    violations: List[str] = []
    for py_path in _iter_resolver_py_files():
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        tree = ast.parse(py_path.read_text(encoding="utf-8-sig"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in FORBIDDEN_ACTION_IDS:
                    violations.append(f"{rel}:{node.lineno}: forbidden action '{node.value}'")
            # Specifically block `"finesse_spin"` as a skill_type default/value in resolvers
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "skill_type":
                        for sub in ast.walk(kw.value):
                            if isinstance(sub, ast.Constant) and sub.value == "finesse_spin":
                                violations.append(
                                    f"{rel}:{sub.lineno}: phantom skill_type 'finesse_spin'"
                                )
    assert not violations, "Forbidden phantom/archived action references found:\n" + "\n".join(violations)


def test_resolver_action_id_literals_exist_in_catalog():
    active = _load_active_catalog_actions()
    unknown: List[str] = []
    for py_path in _iter_resolver_py_files():
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        for lineno, act_id in _extract_emitted_action_id_literals(py_path):
            # Ignore template placeholders like "{shooter_action_id}" or format prefixes
            if "{" in act_id or act_id.endswith("_"):
                continue
            if act_id in ALLOWED_NON_CATALOG_ACTION_STRINGS:
                continue
            if act_id not in active:
                unknown.append(f"{rel}:{lineno}: unknown action_id '{act_id}'")
    assert not unknown, "Unknown action_id literals in resolvers:\n" + "\n".join(unknown)


def test_action_playback_symmetry_and_valid_actions():
    active = _load_active_catalog_actions()
    pb = json.loads(ACTION_PLAYBACK_PATH.read_text(encoding="utf-8-sig"))
    actions: Dict[str, dict] = pb.get("actions") or {}

    for act_id, cfg in actions.items():
        src = cfg.get("source_action")
        if src:
            assert src in active, f"action_playback.json '{act_id}' references unknown source_action '{src}'"
        else:
            assert act_id in active, f"action_playback.json '{act_id}' is not in active action_library.json"

    # Symmetry check for *_l / *_r pairs
    asymmetric: List[str] = []
    for act_id in actions:
        if act_id.endswith("_l"):
            counterpart = act_id[:-2] + "_r"
            if counterpart in active and counterpart not in actions:
                asymmetric.append(f"{act_id} present, {counterpart} missing")
        elif act_id.endswith("_r"):
            counterpart = act_id[:-2] + "_l"
            if counterpart in active and counterpart not in actions:
                asymmetric.append(f"{act_id} present, {counterpart} missing")
    assert not asymmetric, "Asymmetric L/R entries in action_playback.json:\n" + "\n".join(asymmetric)


def test_batch1_targeted_fixes_regression():
    from types import SimpleNamespace
    from engine.pipeline.core.celebration_closeup import CELEBRATION_CLOSEUP_POOL
    from engine.pipeline.resolvers.open_play.primitives import (
        _pick_parry_shot_action,
        resolve_lob_finish_action,
    )

    assert resolve_lob_finish_action("left") == "pass_l"
    assert resolve_lob_finish_action("right") == "pass_r"

    ctx_dummy = SimpleNamespace(is_front=True)
    step_fin = SimpleNamespace(action_override=None, finish_type="finesse", finish_foot="right")
    assert _pick_parry_shot_action(step_fin, (1200.0, 900.0), ctx_dummy) == "powershot_r"
    step_lob = SimpleNamespace(action_override=None, finish_type="lob", finish_foot="left")
    assert _pick_parry_shot_action(step_lob, (1200.0, 900.0), ctx_dummy) == "pass_l"

    # Corner finish_type="finesse" must NOT silently fall back to "header"
    corner_src = (RESOLVERS_DIR / "corner_timeline.py").read_text(encoding="utf-8-sig")
    assert 'elif raw_finish in ("power", "finesse"):' in corner_src

    assert "celebrate_sweet" not in CELEBRATION_CLOSEUP_POOL
    assert "celebrate_breakdance" in CELEBRATION_CLOSEUP_POOL
