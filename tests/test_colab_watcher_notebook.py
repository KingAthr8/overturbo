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

    wanted_assigns = {"TAR_HYGIENE_EXCLUDES", "TMP_TAR_DIR", "FORCE_OVERWRITE_SMALLER_TAR", "TAR_NAME"}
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


def test_colab_watcher_delta_tar_hydration(tmp_path):
    """
    Verifies `_hydrate_club_kit` with `skip_hydrate=True`,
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
        {"_local_actions_root", "_hydrate_club_kit"},
        {
            "subprocess": SimpleNamespace(run=_fake_run),
            "REPO_DIR": repo_dir,
            "FACE_MODE": "stylized",
            "DRIVE_ARCHIVES": drive_archives,
            "DRIVE_ACTIONS": tmp_path / "drive_actions",
            "_HYDRATED_KEYS": set(),
        },
    )

    # skip_hydrate=True must not extract anything
    ns["_hydrate_club_kit"]("fc_demo", {"away"}, skip_hydrate=True)
    assert tar_calls == []

    # Normal hydration extracts base tar with --skip-old-files FIRST, then delta tar WITHOUT --skip-old-files!
    ns["_hydrate_club_kit"]("fc_demo", {"away"}, skip_hydrate=False)
    assert len(tar_calls) == 2
    assert tar_calls[0][1] == "--skip-old-files" and tar_calls[0][3].endswith("fc_demo__away.tar")
    assert "--skip-old-files" not in tar_calls[1] and tar_calls[1][2].endswith("fc_demo__away_delta.tar")

    restored = repo_dir / "assets" / "actions_stylized" / "fc_demo" / "away" / "striker1" / "volley_l" / "CAM_front" / "0001.webp"
    assert restored.read_bytes() == b"NEW_DELTA_V2"


def test_archive_job_hardening_excludes_pack_only_and_size_guard(tmp_path):
    """
    Verifies `_archive_job`:
      - Uses real `resolve_kit_archive_plan` + `run_batch_preflight`.
      - Always passes `--exclude=.ipynb_checkpoints` & `--exclude=._*` to `tar`.
      - `pack_only=True` packs ONLY `<club>/<kit>/<player>/<action>` into a delta tar.
      - Blocks partial batches from overwriting the master archive.
      - Size-regression guard blocks overwriting a larger master `.tar` with a <50% archive.
    """
    local_repo = tmp_path / "repo"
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
    tmp_tar_dir = tmp_path / "tmp_tar"
    tmp_tar_dir.mkdir()
    tar_cmds: List[List[str]] = []

    def _fake_tar_run(cmd, check=False, **kwargs):
        import tarfile

        tar_cmds.append(list(cmd))
        out_tar = Path(cmd[cmd.index("-cf") + 1])
        c_root = Path(cmd[cmd.index("-C") + 1])
        targets = cmd[cmd.index("-C") + 2 :]
        with tarfile.open(out_tar, "w") as tf:
            for tgt in targets:
                tgt_path = c_root / tgt
                if tgt_path.is_file():
                    tf.add(tgt_path, arcname=tgt)
                elif tgt_path.is_dir():
                    for f in sorted(tgt_path.rglob("*.webp")):
                        tf.add(f, arcname=f.relative_to(c_root).as_posix())
        return SimpleNamespace(returncode=0)

    import tarfile as _tarfile
    from datetime import datetime as _datetime, timezone as _timezone

    ns = _load_watcher_functions(
        {
            "_local_actions_root",
            "_slugify_part",
            "_derive_action_tag",
            "_derive_scope_slug",
            "_verify_tar_sanity",
            "_safe_copy_archive_to_drive",
            "_archive_job",
        },
        {
            "subprocess": SimpleNamespace(run=_fake_tar_run),
            "tarfile": _tarfile,
            "datetime": _datetime,
            "timezone": _timezone,
            "REPO_DIR": local_repo,
            "FACE_MODE": "stylized",
            "DRIVE_ARCHIVES": drive_archives,
            "TMP_TAR_DIR": tmp_tar_dir,
            "PLAYERS": (),
            "FORCE_OVERWRITE_ARCHIVE": False,
            "FORCE_OVERWRITE_SMALLER_TAR": False,
        },
    )

    # 1. pack_only=True packs ONLY striker1/idle into *_part2.tar with hygiene excludes
    ns["_archive_job"]({
        "club": "fc_demo",
        "kit": "away",
        "players": ["striker1"],
        "actions": ["idle"],
        "is_partial": True,
        "pack_only": True,
        "archive_name": "fc_demo__away_part2.tar",
    })
    assert len(tar_cmds) == 1
    cmd0 = tar_cmds[0]
    assert "--exclude=.ipynb_checkpoints" in cmd0
    assert "--exclude=._*" in cmd0
    assert "fc_demo/away/striker1/idle" in cmd0
    assert "fc_demo/away/striker1/fast_run" not in cmd0
    assert (drive_archives / "fc_demo__away_part2.tar").is_file()

    # 2. Partial batch targeting master archive name -> MUST be blocked!
    with pytest.raises(RuntimeError, match="Archiv-Schutz"):
        ns["_archive_job"]({
            "club": "fc_demo",
            "kit": "away",
            "players": ["striker1"],
            "actions": ["idle"],
            "is_partial": True,
            "pack_only": True,
            "archive_name": "fc_demo__away.tar",
        })

    # 3. Partial action batch with is_partial=False -> preflight MUST block FULL overwrite!
    with pytest.raises(ValueError, match="Überschreib-Risiko"):
        ns["_archive_job"]({
            "club": "fc_demo",
            "kit": "away",
            "players": ["striker1"],
            "actions": ["idle"],  # missing fast_run!
            "is_partial": False,
            "pack_only": False,
            "archive_name": "fc_demo__away.tar",
        })

    # 4a. Full batch with FORCE_OVERWRITE_ARCHIVE=False -> timestamp fallback leaves master untouched!
    master_tar = drive_archives / "fc_demo__away.tar"
    master_tar.write_bytes(b"X" * 50000)  # 50 KB old master vs 10 KB new tar
    ns["_archive_job"]({
        "club": "fc_demo",
        "kit": "away",
        "players": ["striker1"],
        "actions": ["fast_run", "idle"],
        "is_partial": False,
        "pack_only": False,
        "archive_name": "fc_demo__away.tar",
    })
    assert master_tar.stat().st_size == 50000  # Master untouched!
    assert len(list(drive_archives.glob("fc_demo__away__*.tar"))) == 1

    # 4b. Full batch with FORCE_OVERWRITE_ARCHIVE=True against larger master -> size-regression guard blocks overwrite!
    ns["FORCE_OVERWRITE_ARCHIVE"] = True
    with pytest.raises(RuntimeError, match="Groessen-Guard"):
        ns["_archive_job"]({
            "club": "fc_demo",
            "kit": "away",
            "players": ["striker1"],
            "actions": ["fast_run", "idle"],
            "is_partial": False,
            "pack_only": False,
            "archive_name": "fc_demo__away.tar",
        })
    assert master_tar.stat().st_size == 50000  # Master untouched!


def test_resolve_tar_name_and_no_duplicate_cell5():
    """Verifies `_resolve_tar_name` formatting, scope/action injection, path-traversal guard, and absence of legacy Cell 5."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell_ids = [c.get("id") for c in nb.get("cells", [])]
    assert "ot-volley-delta-05" not in cell_ids
    assert cell_ids.count("ot-watch-03") == 1

    ns = _load_watcher_functions(
        {"_slugify_part", "_derive_action_tag", "_derive_scope_slug", "_resolve_tar_name"},
        {"TAR_NAME": ""},
    )
    assert ns["_resolve_tar_name"]("union_berlin", "away", is_partial=False) == "union_berlin__away.tar"
    assert (
        ns["_resolve_tar_name"](
            "union_berlin", "away", is_partial=True, actions=["fakeshoot_l", "fakeshoot_r"]
        )
        == "union_berlin__away__core_15_fakeshoot_delta.tar"
    )
    assert (
        ns["_resolve_tar_name"](
            "union_berlin",
            "away",
            is_partial=True,
            players=["ghost_player"],
            players_filter=("ghost_player",),
            actions=["fakeshoot_l", "fakeshoot_r"],
        )
        == "union_berlin__away__ghost_player_fakeshoot_delta.tar"
    )

    ns["TAR_NAME"] = "{club}__{kit}_fakeshoot_delta.tar"
    assert (
        ns["_resolve_tar_name"](
            "vfb_stuttgart", "home", is_partial=True, actions=["fakeshoot_l", "fakeshoot_r"]
        )
        == "vfb_stuttgart__home_fakeshoot__core_15_delta.tar"
    )
    with pytest.raises(ValueError, match="passt nicht"):
        ns["_resolve_tar_name"](
            "bayer_leverkusen",
            "gk_home",
            is_partial=True,
            role="gk",
            players=["flekken"],
            players_filter=("flekken",),
            actions=["gk_jump_short_l"],
        )

    ns["TAR_NAME"] = "../evil.tar"
    with pytest.raises(ValueError, match="Pfad"):
        ns["_resolve_tar_name"]("vfb_stuttgart", "home", is_partial=True)


def test_archive_sanity_guards_master_and_delta_scopes(tmp_path: Path):
    """Verifies `_verify_tar_sanity` allows ghost_player in full master and rejects scope leaks in deltas."""
    import tarfile as _tarfile

    ns = _load_watcher_functions(
        {"_verify_tar_sanity"},
        {"tarfile": _tarfile},
    )
    f_real = tmp_path / "real.webp"
    f_ghost = tmp_path / "ghost.webp"
    f_real.write_bytes(b"RIFF" + b"\x00" * 16)
    f_ghost.write_bytes(b"RIFF" + b"\x00" * 16)

    # 1. Full master incl. ghost_player/ -> PASS
    full_tar = tmp_path / "bayer_leverkusen__home.tar"
    with _tarfile.open(full_tar, "w") as tf:
        tf.add(f_real, arcname="bayer_leverkusen/home/bade/idle/CAM_front/0001.webp")
        tf.add(f_ghost, arcname="bayer_leverkusen/home/ghost_player/idle/CAM_front/0001.webp")
    fc, pls = ns["_verify_tar_sanity"](
        full_tar, "bayer_leverkusen__home.tar", is_partial=False, expected_scope="core_15"
    )
    assert fc == 2 and pls == {"bade", "ghost_player"}

    # 2. ghost_player delta with foreign player -> FAIL
    ghost_bad_tar = tmp_path / "ghost_bad.tar"
    with _tarfile.open(ghost_bad_tar, "w") as tf:
        tf.add(f_ghost, arcname="bayer_leverkusen/home/ghost_player/fakeshoot_l/CAM_front/0001.webp")
        tf.add(f_real, arcname="bayer_leverkusen/home/bade/fakeshoot_l/CAM_front/0001.webp")
    with pytest.raises(RuntimeError, match="fremde Spieler"):
        ns["_verify_tar_sanity"](
            ghost_bad_tar,
            "bayer_leverkusen__home__ghost_player_fakeshoot_delta.tar",
            is_partial=True,
            expected_scope="ghost_player",
        )

    # 3. core_15 delta with ghost_player -> FAIL
    core_bad_tar = tmp_path / "core_bad.tar"
    with _tarfile.open(core_bad_tar, "w") as tf:
        tf.add(f_real, arcname="bayer_leverkusen/home/bade/fakeshoot_l/CAM_front/0001.webp")
        tf.add(f_ghost, arcname="bayer_leverkusen/home/ghost_player/fakeshoot_l/CAM_front/0001.webp")
    with pytest.raises(RuntimeError, match="ghost_player"):
        ns["_verify_tar_sanity"](
            core_bad_tar,
            "bayer_leverkusen__home__core_15_fakeshoot_delta.tar",
            is_partial=True,
            expected_scope="core_15",
        )


def test_all_purpose_cell_hardening_markers():
    """Verifies `ot-watch-03` includes role/branch/SHA guards, DRY_RUN early-return, and SSOT TAR hygiene excludes."""
    from engine.scripts.batch_prerender_squad import _get_non_archive_action_dirs

    src = _extract_cell_source("ot-watch-03")
    assert '"--role", role' in src
    assert '"--expect-branch", TARGET_BRANCH' in src
    assert '"--expect-catalog-sha", EXPECT_CATALOG_SHA' in src
    render_src = src.split("def run_render_mode", 1)[1]
    assert "if DRY_RUN:" in render_src
    assert "return" in render_src.split("if DRY_RUN:", 1)[1].split("shutil.copy2", 1)[0]
    assert "--exclude=.ipynb_checkpoints" in src
    assert "--exclude=._*" in src

    ns = _load_watcher_functions(set(), {})
    exclude_names = {
        v.replace("--exclude=", "")
        for v in ns["TAR_HYGIENE_EXCLUDES"]
        if not v.startswith("--exclude=.")
    }
    ssot = _get_non_archive_action_dirs(ROOT)
    assert ssot.issubset(exclude_names), f"Missing in TAR_HYGIENE_EXCLUDES: {sorted(ssot - exclude_names)}"
