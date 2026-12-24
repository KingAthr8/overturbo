# config/path_resolver.py
"""
SSOT Path Resolver — Liest die paths_config.json aus und baut fertige,
plattformunabhängige Pfade (Windows, Linux, Google Colab) für OverTurbo zusammen.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import shutil
import sys
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

_WINDOWS_SYSTEM_FONTS = (
    "C:/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_LINUX_SYSTEM_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)

VALID_FACE_MODES = ("photo", "stylized")


def normalize_face_mode(face_mode: Optional[str] = None) -> str:
    """
    Normalizes the render/compositing face mode ('photo' or 'stylized').
    Priority: explicit argument -> OVERTURBO_FACE_MODE env var -> 'photo'.
    """
    raw = face_mode if face_mode is not None else os.environ.get("OVERTURBO_FACE_MODE", "")
    norm = str(raw or "").strip().lower()
    if norm in ("", "auto", "none"):
        env_raw = str(os.environ.get("OVERTURBO_FACE_MODE", "") or "").strip().lower()
        return env_raw if env_raw in VALID_FACE_MODES else "photo"
    if norm not in VALID_FACE_MODES:
        raise ValueError(f"Invalid face_mode '{face_mode}'. Expected one of: {VALID_FACE_MODES}")
    return norm


def resolve_actions_output_dir(
    paths_or_root: Any,
    face_mode: Optional[str] = None,
) -> Path:
    """
    Dual-Cache SSOT Resolver for pre-rendered 8-way action sprites:
      - 'photo'    -> <root>/assets/actions
      - 'stylized' -> <root>/assets/actions_stylized
    Accepts either a resolved paths_cfg dict or a project_root Path/str.
    """
    eff_mode = normalize_face_mode(face_mode)
    if isinstance(paths_or_root, dict):
        if eff_mode == "stylized":
            if paths_or_root.get("actions_output_dir_stylized"):
                return Path(paths_or_root["actions_output_dir_stylized"])
            base = paths_or_root.get("actions_output_dir_photo") or paths_or_root.get("actions_output_dir")
            if base:
                bp = Path(base)
                return bp if bp.name == "actions_stylized" else bp.with_name("actions_stylized")
        else:
            if paths_or_root.get("actions_output_dir_photo"):
                return Path(paths_or_root["actions_output_dir_photo"])
            if paths_or_root.get("actions_output_dir"):
                bp = Path(paths_or_root["actions_output_dir"])
                return bp.with_name("actions") if bp.name == "actions_stylized" else bp
        root = Path(paths_or_root.get("project_root") or REPO_ROOT).resolve()
    else:
        root = Path(paths_or_root).resolve() if paths_or_root else REPO_ROOT

    subdir = "actions_stylized" if eff_mode == "stylized" else "actions"
    return root / "assets" / subdir


def remap_action_sprite_path_for_face_mode(
    path_str: str,
    face_mode: Optional[str] = None,
) -> str:
    """
    Idempotently remaps pre-rendered action sprite paths between Dual-Cache roots
    ('/assets/actions/' <-> '/assets/actions_stylized/') for FFmpeg compositing.
    Safe on both Windows and Linux paths.
    """
    if not path_str:
        return path_str
    eff_mode = normalize_face_mode(face_mode)
    norm = str(path_str).replace("\\", "/")
    if eff_mode == "stylized":
        if "/assets/actions_stylized/" in norm or norm.endswith("/assets/actions_stylized"):
            return norm
        if "/assets/actions/" in norm:
            return norm.replace("/assets/actions/", "/assets/actions_stylized/", 1)
        if norm.startswith("assets/actions/"):
            return "assets/actions_stylized/" + norm[len("assets/actions/"):]
    else:
        if "/assets/actions_stylized/" in norm:
            return norm.replace("/assets/actions_stylized/", "/assets/actions/", 1)
        if norm.startswith("assets/actions_stylized/"):
            return "assets/actions/" + norm[len("assets/actions_stylized/"):]
    return norm


def _resolve_root(raw_root: str | None, base_dir: Path | None = None) -> Path:
    """
    Resolves project_root portably across local drives, Shadow PCs, and Linux workers.
    Supports '.', empty strings, relative paths, and auto-fallbacks if a legacy hardcoded drive does not exist.
    """
    fallback_root = (base_dir.resolve() if base_dir else REPO_ROOT)
    cleaned = str(raw_root or "").strip()
    if not cleaned or cleaned in (".", "./", ".\\"):
        return fallback_root

    candidate = Path(cleaned)
    if not candidate.is_absolute():
        return (fallback_root / candidate).resolve()

    if candidate.exists():
        return candidate.resolve()

    # Portable fallback when moving a config across machines/drives (e.g. C:/ -> D:/ or Linux)
    if fallback_root.exists():
        return fallback_root
    return candidate


def resolve_blender_exe(
    configured: str | Path | None = None,
    project_root: Path | None = None,
) -> str:
    """
    Resolves the Blender executable portably with strict priority:
      1) Environment variable OVERTURBO_BLENDER_EXE (or legacy BLENDER_EXE)
      2) Auto-detection via shutil.which('blender') (and /content/blender/blender on Linux/Colab)
      3) Fallback to configured value from paths_config.json
    """
    for env_key in ("OVERTURBO_BLENDER_EXE", "BLENDER_EXE"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return _p(Path(env_val))

    found = shutil.which("blender")
    if found:
        return _p(Path(found))

    if sys.platform != "win32":
        for linux_cand in ("/content/blender/blender", "/opt/blender/blender", "/usr/local/bin/blender"):
            if os.path.isfile(linux_cand):
                return _p(Path(linux_cand))

    if configured:
        return _p(Path(str(configured))) if os.path.isabs(str(configured)) else str(configured)
    return ""


def resolve_python_exe(
    configured: str | Path | None = None,
    project_root: Path | None = None,
) -> str:
    """
    Resolves a Python executable portably with strict priority:
      1) Environment variable OVERTURBO_PYTHON_EXE
      2) Auto-detection: current sys.executable (if not Blender's bundled binary),
         or project .venv Python, or PATH python3/python
      3) Fallback to configured value from paths_config.json
    """
    env_val = os.environ.get("OVERTURBO_PYTHON_EXE", "").strip()
    if env_val:
        return _p(Path(env_val))

    root = (project_root.resolve() if project_root else REPO_ROOT)

    # Prefer active non-Blender sys.executable (works in local .venv, Linux venv, and Colab /usr/bin/python3)
    exe_str = str(sys.executable or "").strip()
    if exe_str and "blender" not in Path(exe_str).name.lower() and os.path.isfile(exe_str):
        return _p(Path(exe_str))

    # When invoked from inside Blender's embedded Python, search project .venv then system python
    venv_candidates = (
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    )
    for cand in venv_candidates:
        if cand.is_file():
            return _p(cand)

    for py_name in ("python3", "python"):
        which_py = shutil.which(py_name)
        if which_py:
            return _p(Path(which_py))

    if configured:
        cfg_p = Path(str(configured))
        return _p(cfg_p if cfg_p.is_absolute() else (root / cfg_p))
    return ""


def resolve_ui_font(
    preferred: str | Path | None = None,
    project_root: Path | None = None,
) -> Optional[str]:
    """
    Central OS-independent font path resolver.
    Search order:
      1) OVERTURBO_UI_FONT environment variable
      2) Project-bundled fonts: assets/fonts/bahnschrift.ttf -> assets/fonts/arialbd.ttf
      3) Windows system fonts (bahnschrift, segoeuib, arialbd, arial)
      4) Linux system fonts (DejaVuSans-Bold, DejaVuSans, LiberationSans-Bold, FreeSansBold)
      5) Explicit `preferred` fallback if it exists on disk
    Returns a forward-slash font path string, or None if no TrueType font is found.
    """
    env_font = os.environ.get("OVERTURBO_UI_FONT", "").strip()
    if env_font and os.path.isfile(env_font):
        return _p(Path(env_font))

    root = (project_root.resolve() if project_root else REPO_ROOT)

    candidates: list[str] = [
        _p(root / "assets" / "fonts" / "bahnschrift.ttf"),
        _p(root / "assets" / "fonts" / "arialbd.ttf"),
    ]
    if sys.platform == "win32":
        candidates.extend(_WINDOWS_SYSTEM_FONTS)
        candidates.extend(_LINUX_SYSTEM_FONTS)
    else:
        candidates.extend(_LINUX_SYSTEM_FONTS)
        candidates.extend(_WINDOWS_SYSTEM_FONTS)

    if preferred:
        pref_str = str(preferred).strip()
        if pref_str:
            candidates.append(pref_str)

    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            if os.path.isfile(cand):
                return _p(Path(cand))
        except OSError:
            continue

    return None


def load_ui_font(
    size: int,
    preferred: str | Path | None = None,
    project_root: Path | None = None,
) -> Any:
    """
    Loads a Pillow TrueType font using `resolve_ui_font()` with a guaranteed
    non-crashing fallback to `ImageFont.load_default()` on any OS.
    """
    from PIL import ImageFont

    font_path = resolve_ui_font(preferred=preferred, project_root=project_root)
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def resolve_paths(cfg: dict, base_dir: Path | None = None, face_mode: Optional[str] = None) -> dict:
    """
    Nimmt das JSON-Adressbuch und erstellt daraus ein Wörterbuch 
    mit allen absoluten Pfaden für Overturbo.
    """
    root = _resolve_root(cfg.get("project_root"), base_dir=base_dir)
    eff_face_mode = normalize_face_mode(face_mode if face_mode is not None else cfg.get("face_mode"))
    resolved = {}
    resolved["project_root"] = str(root)
    resolved["face_mode"] = eff_face_mode

    # --- 1. Externe Programme ---
    ext = cfg.get("external", {})
    resolved["blender_exe"] = resolve_blender_exe(
        configured=ext.get("blender_exe", ""),
        project_root=root,
    )

    env_ffmpeg = os.environ.get("OVERTURBO_FFMPEG_EXE", "").strip()
    if env_ffmpeg and os.path.isfile(env_ffmpeg):
        ffmpeg_val = _p(Path(env_ffmpeg))
    else:
        ffmpeg_val = ext.get("ffmpeg", "") or "ffmpeg"
        if ffmpeg_val == "ffmpeg" or not os.path.isabs(ffmpeg_val):
            found = shutil.which(ffmpeg_val)
            if found:
                ffmpeg_val = _p(Path(found))
            elif sys.platform == "win32":
                direct_hits = [
                    Path("C:/tools/ffmpeg/bin/ffmpeg.exe"),
                    Path("C:/ffmpeg/bin/ffmpeg.exe"),
                ]
                direct_found = next((p for p in direct_hits if p.is_file()), None)
                if direct_found is not None:
                    ffmpeg_val = _p(direct_found)
                else:
                    local_app = os.environ.get("LOCALAPPDATA", "")
                    candidates = []
                    if local_app:
                        candidates.extend(Path(local_app).glob("Microsoft/WinGet/Packages/**/ffmpeg.exe"))
                    prog_files = os.environ.get("ProgramFiles", "C:/Program Files")
                    if prog_files:
                        candidates.extend(Path(prog_files).glob("**/ffmpeg.exe"))
                    if candidates:
                        candidates.sort(key=lambda p: ("full_build" in str(p), str(p)), reverse=True)
                        ffmpeg_val = _p(candidates[0])
    resolved["ffmpeg"] = ffmpeg_val
    resolved["ffmpeg_exe"] = ffmpeg_val

    env_font_raw = os.environ.get("OVERTURBO_UI_FONT", "").strip()
    if env_font_raw:
        resolved["ui_font"] = _p(Path(env_font_raw))
    else:
        resolved["ui_font"] = (
            resolve_ui_font(preferred=ext.get("ui_font", ""), project_root=root)
            or ext.get("ui_font", "")
        )

    # --- 2. Blender-Dateien (Pfade komplettieren) ---
    blend = cfg.get("blend_files", {})
    resolved["blend_files"] = {
        k: _p(root / v) for k, v in blend.items()
    }

    # --- 3. Allgemeine Einstellungen übernehmen ---
    resolved["render_profiles"]   = cfg.get("render_profiles", {})
    resolved["default_blend_key"] = cfg.get("default_blend_key", "action")

    # --- 4. Verzeichnisse (Ordner) automatisch auslesen ---
    directories = cfg.get("directories", {})
    for key, folder_path in directories.items():
        resolved[key] = _p(root / folder_path)

    # Dual-Cache fuer Action-Sprites ('photo' -> assets/actions, 'stylized' -> assets/actions_stylized)
    photo_actions_dir = Path(resolved.get("actions_output_dir") or (root / "assets" / "actions"))
    if photo_actions_dir.name == "actions_stylized":
        photo_actions_dir = photo_actions_dir.with_name("actions")
    stylized_actions_dir = photo_actions_dir.with_name("actions_stylized")
    resolved["actions_output_dir_photo"] = _p(photo_actions_dir)
    resolved["actions_output_dir_stylized"] = _p(stylized_actions_dir)
    resolved["actions_output_dir"] = (
        resolved["actions_output_dir_stylized"]
        if eff_face_mode == "stylized"
        else resolved["actions_output_dir_photo"]
    )

    # --- 5. Einzelne Dateien automatisch auslesen ---
    files = cfg.get("files", {})
    for key, file_path in files.items():
        resolved[key] = _p(root / file_path)

    # OS-unabhängige Python-Auflösung (Env -> Auto -> Config-Fallback)
    resolved["python_exe"] = resolve_python_exe(
        configured=files.get("python_exe", ""),
        project_root=root,
    )

    return resolved


def load_paths_config(config_path, face_mode: Optional[str] = None) -> dict:
    """Lädt die JSON-Datei und führt direkt die Pfad-Auflösung durch."""
    path = Path(config_path).resolve()
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)
    # config/paths_config.json liegt unter <repo>/config/paths_config.json -> parent.parent ist <repo>
    inferred_root = path.parent.parent if path.parent.name.lower() == "config" else path.parent
    return resolve_paths(raw, base_dir=inferred_root, face_mode=face_mode)


def _p(path: Path) -> str:
    """Macht aus Windows-Pfaden saubere Pfade für Blender und FFmpeg."""
    return str(path).replace("\\", "/")
