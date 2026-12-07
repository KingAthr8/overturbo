from __future__ import annotations

import os
from pathlib import Path

import pytest

from config.path_resolver import (
    load_paths_config,
    load_ui_font,
    resolve_blender_exe,
    resolve_paths,
    resolve_python_exe,
    resolve_ui_font,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_env_overrides_take_highest_priority(monkeypatch):
    monkeypatch.setenv("OVERTURBO_BLENDER_EXE", "/content/blender/blender")
    monkeypatch.setenv("OVERTURBO_PYTHON_EXE", "/usr/bin/python3")
    monkeypatch.setenv("OVERTURBO_UI_FONT", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

    cfg = load_paths_config(REPO_ROOT / "config" / "paths_config.json")
    assert cfg["blender_exe"] == "/content/blender/blender"
    assert cfg["python_exe"] == "/usr/bin/python3"
    assert cfg["ui_font"] == "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def test_blender_resolution_uses_shutil_which_before_config_fallback(monkeypatch):
    monkeypatch.delenv("OVERTURBO_BLENDER_EXE", raising=False)
    monkeypatch.delenv("BLENDER_EXE", raising=False)
    monkeypatch.setattr("config.path_resolver.shutil.which", lambda name: "/usr/local/bin/blender" if name == "blender" else None)

    assert resolve_blender_exe(configured="C:/Program Files/Blender Foundation/Blender 5.3/blender.exe") == "/usr/local/bin/blender"


def test_blender_resolution_falls_back_to_paths_config_when_not_on_path(monkeypatch):
    monkeypatch.delenv("OVERTURBO_BLENDER_EXE", raising=False)
    monkeypatch.delenv("BLENDER_EXE", raising=False)
    monkeypatch.setattr("config.path_resolver.shutil.which", lambda _name: None)
    monkeypatch.setattr("config.path_resolver.sys.platform", "win32")

    configured = "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"
    assert resolve_blender_exe(configured=configured) == configured


def test_font_resolver_prefers_project_assets_and_never_crashes_when_missing(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OVERTURBO_UI_FONT", raising=False)

    # 1. Bundled font in project assets/fonts/ wins over system fonts
    font_dir = tmp_path / "assets" / "fonts"
    font_dir.mkdir(parents=True)
    fake_font = font_dir / "bahnschrift.ttf"
    fake_font.write_bytes(b"not-a-real-ttf")

    resolved = resolve_ui_font(project_root=tmp_path)
    assert resolved == str(fake_font).replace("\\", "/")

    # 2. Even with a broken/invalid font file, load_ui_font falls back safely to Pillow default without crashing
    loaded = load_ui_font(20, project_root=tmp_path)
    assert loaded is not None


def test_no_hardcoded_windows_paths_in_patched_production_modules():
    patched_files = [
        REPO_ROOT / "engine" / "pipeline" / "resolvers" / "ui_resolver.py",
        REPO_ROOT / "engine" / "pipeline" / "core" / "celebration_closeup.py",
        REPO_ROOT / "engine" / "pipeline" / "resolvers" / "lineup_timeline.py",
        REPO_ROOT / "engine" / "scripts" / "team_cropper.py",
        REPO_ROOT / "engine" / "scripts" / "generate_previews.py",
        REPO_ROOT / "engine" / "scripts" / "project_action_anchors.py",
    ]
    for path in patched_files:
        text = path.read_text(encoding="utf-8")
        assert "C:/Windows/Fonts" not in text, f"Hardcoded Windows font path found in {path}"
        assert '"arialbd.ttf"' not in text, f"Bare arialbd.ttf found in {path}"
        assert "Blender 5.3/blender.exe" not in text, f"Hardcoded Windows Blender path found in {path}"


def test_project_action_anchors_find_blender_respects_env(tmp_path: Path, monkeypatch):
    from engine.scripts import project_action_anchors as paa

    fake_blender = tmp_path / "blender"
    fake_blender.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("OVERTURBO_BLENDER_EXE", str(fake_blender))

    assert paa.find_blender() == fake_blender


def test_resolve_python_exe_defaults_to_current_non_blender_interpreter(monkeypatch):
    monkeypatch.delenv("OVERTURBO_PYTHON_EXE", raising=False)
    py = resolve_python_exe(configured=".venv/Scripts/python.exe", project_root=REPO_ROOT)
    assert py and os.path.isfile(py)
