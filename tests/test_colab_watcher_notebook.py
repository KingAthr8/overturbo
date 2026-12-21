"""Smoke, lexical-AST, hydration, archive-safety & FULL_AWAY tests for `overturbo_factory.ipynb`."""
from __future__ import annotations

import ast
import builtins
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Set, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "overturbo_factory.ipynb"


def _collect_local_bindings(stmts: List[ast.stmt]) -> Set[str]:
    """Collects names bound directly in a scope (without descending into nested defs/classes/lambdas)."""
    bound: Set[str] = set()

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Walrus targets inside comprehensions bind in the enclosing scope
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    bound.add(sub.target.id)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound.add(alias.asname or alias.name)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for s in stmts:
        _visit(s)
    return bound


def _find_undefined_names(src: str) -> List[Tuple[str, int]]:
    """Lexical per-function scope AST check (no flat cross-function leakage)."""
    tree = ast.parse(src)
    builtin_names = set(dir(builtins))
    undefined: Set[Tuple[str, int]] = set()

    def _collect_target_names(target: ast.AST) -> Set[str]:
        return {
            n.id
            for n in ast.walk(target)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }

    def _check_node(node: ast.AST, env: Set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                _check_node(dec, env)
            for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                _check_node(d, env)
            for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                if arg.annotation is not None:
                    _check_node(arg.annotation, env)
            if node.returns is not None:
                _check_node(node.returns, env)

            params: Set[str] = {
                a.arg for a in (list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs))
            }
            if node.args.vararg:
                params.add(node.args.vararg.arg)
            if node.args.kwarg:
                params.add(node.args.kwarg.arg)
            local_env = env | params | _collect_local_bindings(node.body)
            for stmt in node.body:
                _check_node(stmt, local_env)
            return

        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                _check_node(dec, env)
            for base in node.bases:
                _check_node(base, env)
            for kw in node.keywords:
                _check_node(kw.value, env)
            cls_env = env | _collect_local_bindings(node.body)
            for stmt in node.body:
                _check_node(stmt, cls_env)
            return

        if isinstance(node, ast.Lambda):
            for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                _check_node(d, env)
            params = {
                a.arg for a in (list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs))
            }
            if node.args.vararg:
                params.add(node.args.vararg.arg)
            if node.args.kwarg:
                params.add(node.args.kwarg.arg)
            _check_node(node.body, env | params)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_env = set(env)
            for gen in node.generators:
                _check_node(gen.iter, comp_env)
                comp_env |= _collect_target_names(gen.target)
                for cond in gen.ifs:
                    _check_node(cond, comp_env)
            if isinstance(node, ast.DictComp):
                _check_node(node.key, comp_env)
                _check_node(node.value, comp_env)
            else:
                _check_node(node.elt, comp_env)
            return

        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in env:
                undefined.add((node.id, node.lineno))
            return

        for child in ast.iter_child_nodes(node):
            _check_node(child, env)

    mod_env = builtin_names | _collect_local_bindings(tree.body)
    for stmt in tree.body:
        _check_node(stmt, mod_env)
    return sorted(undefined)


def _extract_cell_source(cell_id: str) -> str:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("id") == cell_id:
            return "".join(cell.get("source", []))
    raise AssertionError(f"Cell '{cell_id}' not found in overturbo_factory.ipynb")


def _load_watcher_functions(names: Set[str], extra_ns: Dict[str, Any]) -> Dict[str, Any]:
    src = _extract_cell_source("ot-watch-03")
    tree = ast.parse(src)
    ns: Dict[str, Any] = {
        "os": __import__("os"),
        "sys": __import__("sys"),
        "re": __import__("re"),
        "time": __import__("time"),
        "json": __import__("json"),
        "shutil": __import__("shutil"),
        "pathlib": __import__("pathlib"),
        "subprocess": __import__("subprocess"),
        "defaultdict": defaultdict,
    }
    ns.update(extra_ns)

    wanted_assigns = {"_KIT_TO_CLI_MODE", "_FALLBACK_44_OUTFIELD_ACTIONS", "TAR_HYGIENE_EXCLUDES"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(NOTEBOOK_PATH), "exec"), ns)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in wanted_assigns and t.id not in extra_ns:
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, str(NOTEBOOK_PATH), "exec"), ns)
    return ns


def test_lexical_scope_checker_catches_cross_function_undefined_name():
    """Meta-test proving `_find_undefined_names` does NOT suffer from flat-scope leakage."""
    bad_src = "def f_a(club_id):\n    return club_id\n\ndef f_b():\n    return club_id\n"
    undef = _find_undefined_names(bad_src)
    assert undef == [("club_id", 5)]


def test_colab_watcher_notebook_has_no_undefined_symbols():
    """Every code cell in overturbo_factory.ipynb must parse cleanly with zero undefined names (lexical scopes)."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert code_cells, "Expected code cells in overturbo_factory.ipynb"

    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        undef = _find_undefined_names(src)
        assert not undef, f"Undefined symbol(s) in cell {idx} ({cell.get('id')}): {undef}"


def test_colab_watcher_kits_for_modes_and_delta_tar_hydration(tmp_path):
    """
    Verifies `_kits_for_modes`, `resolve_kit_modes_from_batches`, `skip_hydrate=True`,
    and REAL base+delta `.tar` hydration order: base tar uses `--skip-old-files`,
    delta tar runs AFTER base WITHOUT `--skip-old-files` so updated delta files overwrite old base files!
    """
    drive_archives = tmp_path / "drive_archives"
    drive_archives.mkdir(parents=True)
    repo_dir = tmp_path / "repo"

    # Build real base tar (v1) and delta tar (v2) with tarfile
    stage_base = tmp_path / "stage_base"
    f_base = stage_base / "fc_demo" / "away" / "striker1" / "volley_l" / "CAM_front" / "0001.webp"
    f_base.parent.mkdir(parents=True)
    f_base.write_bytes(b"OLD_BASE_V1")
    with tarfile.open(drive_archives / "fc_demo__away.tar", "w") as tf:
        tf.add(stage_base / "fc_demo", arcname="fc_demo")

    stage_delta = tmp_path / "stage_delta"
    f_delta = stage_delta / "fc_demo" / "away" / "striker1" / "volley_l" / "CAM_front" / "0001.webp"
    f_delta.parent.mkdir(parents=True)
    f_delta.write_bytes(b"NEW_DELTA_V2")
    with tarfile.open(drive_archives / "fc_demo__away_delta.tar", "w") as tf:
        tf.add(stage_delta / "fc_demo", arcname="fc_demo")

    tar_calls: List[List[str]] = []

    def _fake_run(cmd, check=False, **kwargs):
        tar_calls.append(list(cmd))
        skip_old = "--skip-old-files" in cmd
        tar_path = Path(cmd[cmd.index("-xf") + 1])
        dst_dir = Path(cmd[cmd.index("-C") + 1])
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                out_p = dst_dir / member.name
                if member.isdir():
                    out_p.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    if skip_old and out_p.exists():
                        continue
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(member)
                    assert src_f is not None
                    out_p.write_bytes(src_f.read())
        return SimpleNamespace(returncode=0)

    ns = _load_watcher_functions(
        {"_local_actions_root", "_kits_for_modes", "resolve_kit_modes_from_batches", "hydrate_club_cache_from_drive"},
        {
            "subprocess": SimpleNamespace(run=_fake_run),
            "REPO_DIR": repo_dir,
            "FACE_MODE": "stylized",
            "DRIVE_ARCHIVES": drive_archives,
            "DRIVE_ACTIONS": tmp_path / "drive_actions",
            "_HYDRATED_CLUBS": set(),
        },
    )

    assert ns["_kits_for_modes"](["home_plus_gk"]) == {"home", "gk_home"}
    assert ns["_kits_for_modes"](["away_plus_gk"]) == {"away", "gk_away"}
    assert ns["_kits_for_modes"](["all"]) == {"home", "away", "gk_home", "gk_away"}

    # skip_hydrate=True must not extract anything
    ns["hydrate_club_cache_from_drive"]("fc_demo", ["away"], players_filter=["striker1"], skip_hydrate=True)
    assert tar_calls == []

    # Normal hydration extracts base tar with --skip-old-files FIRST, then delta tar WITHOUT --skip-old-files!
    ns["hydrate_club_cache_from_drive"]("fc_demo", ["away"], players_filter=["striker1"], skip_hydrate=False)
    assert len(tar_calls) == 2
    assert tar_calls[0][1] == "--skip-old-files" and tar_calls[0][3].endswith("fc_demo__away.tar")
    assert "--skip-old-files" not in tar_calls[1] and tar_calls[1][2].endswith("fc_demo__away_delta.tar")

    restored = repo_dir / "assets" / "actions_stylized" / "fc_demo" / "away" / "striker1" / "volley_l" / "CAM_front" / "0001.webp"
    assert restored.read_bytes() == b"NEW_DELTA_V2"


def test_sync_club_archives_hardening_excludes_pack_only_and_size_guard(tmp_path):
    """
    Verifies `sync_club_archives_to_drive`:
      - Uses real `resolve_kit_archive_plan` + `run_batch_preflight` via `ensure_repo_on_syspath()`.
      - Always passes `--exclude=.ipynb_checkpoints` & `--exclude=._*` to `tar`.
      - `pack_only_actions=True` packs ONLY `<club>/<kit>/<player>/<action>` into a delta tar.
      - Preflight blocks partial action batches from overwriting a FULL archive.
      - Size-regression guard blocks overwriting a larger master `.tar` with a <50% archive.
    """
    local_repo = tmp_path / "repo"
    # Minimal valid action_library.json for preflight
    manifest = {
        "version": "1.0.0",
        "default_cameras": ["CAM_front"],
        "roles": {
            "outfield": {"action_count": 2, "actions": ["fast_run", "idle"]},
            "gk": {"action_count": 2, "actions": ["fast_run", "gk_idle"]},
        },
        "front_cam_celebrations": {"role": "outfield", "views": ["CAM_front"], "actions": ["celebrate_bow"]},
    }
    (local_repo / "config" / "engine").mkdir(parents=True)
    (local_repo / "config" / "engine" / "action_library.json").write_text(json.dumps(manifest), encoding="utf-8")
    (local_repo / "leagues" / "bundesliga" / "fc_demo" / "configs" / "players").mkdir(parents=True)
    (local_repo / "leagues" / "bundesliga" / "fc_demo" / "configs" / "players" / "striker1.json").write_text(
        json.dumps({"player_id": "striker1", "club_id": "fc_demo", "role": "outfield", "render_tier": "core_15"}),
        encoding="utf-8",
    )

    for aid in ("fast_run", "idle"):
        d = local_repo / "assets" / "actions_stylized" / "fc_demo" / "away" / "striker1" / aid / "CAM_front"
        d.mkdir(parents=True)
        (d / "0001.webp").write_bytes(b"RIFF" + b"\x00" * 60)

    drive_archives = tmp_path / "drive_archives"
    drive_archives.mkdir()
    tar_cmds: List[List[str]] = []

    def _fake_tar_run(cmd, check=False, **kwargs):
        tar_cmds.append(list(cmd))
        out_tar = Path(cmd[cmd.index("-cf") + 1])
        out_tar.write_bytes(b"TAR_BYTES_" * 20)  # 200 bytes
        return SimpleNamespace(returncode=0)

    ns = _load_watcher_functions(
        {"ensure_repo_on_syspath", "_local_actions_root", "_kits_for_modes", "sync_club_archives_to_drive"},
        {
            "subprocess": SimpleNamespace(run=_fake_tar_run),
            "REPO_DIR": local_repo,
            "FACE_MODE": "stylized",
            "DRIVE_ARCHIVES": drive_archives,
            "TMP_TAR_DIR": tmp_path / "tmp_tar",
            "FORCE_OVERWRITE_SMALLER_TAR": False,
        },
    )

    # 1. pack_only_actions=True packs ONLY striker1/idle into *_part2.tar with hygiene excludes
    ns["sync_club_archives_to_drive"](
        "fc_demo",
        ["away"],
        actions=["idle"],
        archive_tag="part2",
        players_rendered=["striker1"],
        pack_only_actions=True,
    )
    assert len(tar_cmds) == 1
    cmd0 = tar_cmds[0]
    assert "--exclude=.ipynb_checkpoints" in cmd0
    assert "--exclude=._*" in cmd0
    assert "fc_demo/away/striker1/idle" in cmd0
    assert "fc_demo/away/striker1/fast_run" not in cmd0
    assert (drive_archives / "fc_demo__away_part2.tar").is_file()

    # 2. Partial action batch WITHOUT tag/pack_only_actions -> preflight MUST block FULL overwrite!
    with pytest.raises(ValueError, match="Überschreib-Risiko"):
        ns["sync_club_archives_to_drive"](
            "fc_demo",
            ["away"],
            actions=["idle"],  # missing fast_run!
            archive_tag="",
            players_rendered=["striker1"],
            pack_only_actions=False,
        )

    # 3. Full batch against a much larger existing master archive -> size-regression guard blocks overwrite!
    master_tar = drive_archives / "fc_demo__away.tar"
    master_tar.write_bytes(b"X" * 10000)  # 10 KB old master vs 200 B new tar
    with pytest.raises(RuntimeError, match="Archiv-Groessen-Guard"):
        ns["sync_club_archives_to_drive"](
            "fc_demo",
            ["away"],
            actions=["fast_run", "idle"],
            archive_tag="",
            players_rendered=["striker1"],
            pack_only_actions=False,
        )
    assert master_tar.stat().st_size == 10000  # Master untouched!


def test_full_away_mode_enforces_44_actions_outfield_role_kit_check_and_locks(tmp_path):
    """
    Verifies `RUN_MODE = "FULL_AWAY"` in `process_unified_player_batches`:
      - Loads all 44 outfield actions (38 x 8-cam + 6 x CAM_front).
      - Skips GK player JSONs via GK-guard.
      - Fails fast if an outfield input JSON has `kit_id="home"` instead of `"away"`.
      - Invokes `batch_prerender_squad.py` with `--role outfield`, `--kit away`, `--expect-branch`, `--expect-catalog-sha`.
    """
    # Use real repo config for action_library.json & branch
    from engine.scripts.batch_prerender_squad import compute_catalog_sha256, get_current_git_branch

    cur_branch = get_current_git_branch(ROOT)
    cur_sha = compute_catalog_sha256(ROOT)[:12]

    in_dir = tmp_path / "input"
    in_dir.mkdir()
    p_bad_kit = in_dir / "fuehrich.json"
    bad_data = {"player_id": "fuehrich", "club_id": "vfb_stuttgart", "role": "outfield", "kit_id": "home"}
    p_bad_kit.write_text(json.dumps(bad_data), encoding="utf-8")

    p_gk = in_dir / "bredlow.json"
    gk_data = {"player_id": "bredlow", "club_id": "vfb_stuttgart", "role": "gk", "kit_id": "gk_away"}
    p_gk.write_text(json.dumps(gk_data), encoding="utf-8")

    captured_cmds: List[List[str]] = []
    synced_calls: List[Tuple[str, List[str], List[str]]] = []

    ns = _load_watcher_functions(
        {
            "ensure_repo_on_syspath",
            "get_all_44_outfield_actions",
            "_resolve_input_actions_dir",
            "_local_actions_root",
            "_kits_for_modes",
            "resolve_kit_modes_from_batches",
            "process_unified_player_batches",
        },
        {
            "REPO_DIR": ROOT,
            "INPUT_BASE": in_dir,
            "INPUT_ACTIONS": in_dir / "actions",
            "DRIVE_PREVIEWS": tmp_path / "previews",
            "TARGET_BRANCH": cur_branch,
            "EXPECT_CATALOG_SHA": cur_sha,
            "RUN_MODE": "FULL_AWAY",
            "ARCHIVE_TAG": "",
            "PACK_ONLY_ACTIONS": False,
            "SKIP_HYDRATE": True,
            "FACE_MODE": "stylized",
            "CAMERAS": "8way",
            "GPU_BACKEND": "opengl",
            "WORKERS": 6,
            "CHUNK_SIZE": 6,
            "KIT_MODES": ["away"],
            "RENDER_PREVIEWS_FIRST": False,
            "FORCE_RERENDER": False,
            "hydrate_club_cache_from_drive": lambda *a, **kw: None,
            "sync_club_archives_to_drive": lambda cid, kms, actions=None, **kw: synced_calls.append((cid, kms, list(actions or []))),
            "run_live": lambda cmd, env, cwd, log_lines: captured_cmds.append(list(cmd)),
            "_rsync_dir": lambda *a, **kw: None,
        },
    )

    all_44 = ns["get_all_44_outfield_actions"](ROOT)
    assert len(all_44) == 44
    assert "celebrate_bow" in all_44 and "powershot_r" in all_44 and "gk_idle" not in all_44

    # 1. Input JSON with kit_id="home" MUST fail fast BEFORE Blender/run_live!
    with pytest.raises(ValueError, match="kit_id-Abweichung"):
        ns["process_unified_player_batches"](
            {"vfb_stuttgart": [(p_bad_kit, bad_data), (p_gk, gk_data)]},
            {"OVERTURBO_PYTHON_EXE": "python3"},
        )
    assert captured_cmds == []

    # 2. Corrected kit_id="away" (on isolated tmp REPO_DIR so we never touch real leagues/ files)
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "config" / "engine").mkdir(parents=True)
    (fake_repo / "config" / "engine" / "action_library.json").write_text(
        (ROOT / "config" / "engine" / "action_library.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    # Init tiny git branch in fake_repo? No — just test with EXPECT_BRANCH disabled on fake_repo? Wait:
    # `run_batch_preflight` uses `git -C fake_repo`, so let's monkeypatch `shutil.copy2` to a no-op and use real ROOT!
    good_data = {"player_id": "fuehrich", "club_id": "vfb_stuttgart", "role": "outfield", "kit_id": "away"}
    p_good = in_dir / "fuehrich_good.json"
    p_good.write_text(json.dumps(good_data), encoding="utf-8")
    ns["shutil"] = SimpleNamespace(copy2=lambda src, dst: None)

    ns["process_unified_player_batches"](
        {"vfb_stuttgart": [(p_good, good_data), (p_gk, gk_data)]},
        {"OVERTURBO_PYTHON_EXE": "python3"},
    )
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--role" in cmd and cmd[cmd.index("--role") + 1] == "outfield"
    assert "--kit" in cmd and cmd[cmd.index("--kit") + 1] == "away"
    assert "--expect-branch" in cmd and cmd[cmd.index("--expect-branch") + 1] == cur_branch
    assert "--expect-catalog-sha" in cmd and cmd[cmd.index("--expect-catalog-sha") + 1] == cur_sha
    assert cmd[cmd.index("--player") + 1] == "fuehrich"  # GK `bredlow` was skipped!
    acts_passed = cmd[cmd.index("--action") + 1].split(",")
    assert len(acts_passed) == 44
    assert len(synced_calls) == 1 and synced_calls[0][0] == "vfb_stuttgart" and len(synced_calls[0][2]) == 44


def test_cell5_volley_delta_hardening_markers():
    """Verifies Cell 5 (`ot-volley-delta-05`) includes role/branch/SHA guards, hygiene excludes, and subrange frame math."""
    src = _extract_cell_source("ot-volley-delta-05")
    assert '"--role", "outfield"' in src
    assert '"--expect-branch", TARGET_BRANCH' in src
    assert '"--expect-catalog-sha", EXPECT_CATALOG_SHA' in src
    assert "--exclude=.ipynb_checkpoints" in src
    assert "--exclude=._*" in src
    assert 'int(timing.get("frame_start", 1)) + 1' in src
