"""Smoke & AST-safety tests for the Colab L4 Action Watcher notebook (`overturbo_factory.ipynb`)."""
from __future__ import annotations

import ast
import builtins
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "overturbo_factory.ipynb"


def _find_undefined_names(src: str) -> list[tuple[str, int]]:
    tree = ast.parse(src)
    defined = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                defined.add(arg.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)

    return sorted(
        {
            (node.id, node.lineno)
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined
        }
    )


def _extract_watcher_cell_source() -> str:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("id") == "ot-watch-03":
            return "".join(cell.get("source", []))
    raise AssertionError("Watcher cell 'ot-watch-03' not found in overturbo_factory.ipynb")


def test_colab_watcher_notebook_has_no_undefined_symbols():
    """Every code cell in overturbo_factory.ipynb must parse cleanly with zero undefined names."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert code_cells, "Expected code cells in overturbo_factory.ipynb"

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        undef = _find_undefined_names(src)
        assert not undef, f"Undefined symbol(s) in cell {idx} ({cell.get('id')}): {undef}"


def test_colab_watcher_kits_for_modes_and_hydrate_smoke(tmp_path):
    """
    Verifies `_kits_for_modes`, `resolve_kit_modes_from_batches`, and `hydrate_club_cache_from_drive`
    in the Colab L4 watcher cell handle `['home_plus_gk']` (outfield + GK) without NameError.
    """
    src = _extract_watcher_cell_source()
    tree = ast.parse(src)

    target_defs = {
        "_local_actions_root",
        "_kits_for_modes",
        "resolve_kit_modes_from_batches",
        "hydrate_club_cache_from_drive",
    }
    ns: dict = {
        "pathlib": Path.__module__ and __import__("pathlib"),
        "time": __import__("time"),
        "subprocess": __import__("subprocess"),
        "REPO_DIR": tmp_path / "repo",
        "FACE_MODE": "stylized",
        "DRIVE_ARCHIVES": tmp_path / "drive_archives",
        "DRIVE_ACTIONS": tmp_path / "drive_actions",
        "_HYDRATED_CLUBS": set(),
    }
    ns["DRIVE_ARCHIVES"].mkdir(parents=True, exist_ok=True)
    ns["DRIVE_ACTIONS"].mkdir(parents=True, exist_ok=True)

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in target_defs:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(NOTEBOOK_PATH), "exec"), ns)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "_KIT_TO_CLI_MODE":
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, str(NOTEBOOK_PATH), "exec"), ns)

    assert "_kits_for_modes" in ns
    assert ns["_kits_for_modes"](["home_plus_gk"]) == {"home", "gk_home"}
    assert ns["_kits_for_modes"](["away_plus_gk"]) == {"away", "gk_away"}
    assert ns["_kits_for_modes"](["all"]) == {"home", "away", "gk_home", "gk_away"}

    batches = {
        "werder_bremen": [
            (tmp_path / "weiser.json", {"club_id": "werder_bremen", "player_id": "weiser", "kit_id": "home"}),
            (tmp_path / "zetterer.json", {"club_id": "werder_bremen", "player_id": "zetterer", "kit": "gk_home"}),
        ]
    }
    resolved = ns["resolve_kit_modes_from_batches"](batches, ["home_plus_gk"])
    assert resolved == ["home_plus_gk"]

    # Smoke-test hydrate_club_cache_from_drive with ['home_plus_gk'] -> must call _kits_for_modes without NameError
    ns["hydrate_club_cache_from_drive"]("werder_bremen", ["home_plus_gk"], players_filter=["weiser"])
