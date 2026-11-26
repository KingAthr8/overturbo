# config/path_resolver.py
"""
SSOT Path Resolver â€” Liest die paths_config.json aus und baut fertige,
funktionierende Pfade fÃ¼r das gesamte Projekt zusammen.
"""
from pathlib import Path
import json
import os
import shutil

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def resolve_paths(cfg: dict, base_dir: Path | None = None) -> dict:
    """
    Nimmt das JSON-Adressbuch und erstellt daraus ein Wörterbuch 
    mit allen absoluten Pfaden für Overturbo.
    """
    root = _resolve_root(cfg.get("project_root"), base_dir=base_dir)
    resolved = {}
    resolved["project_root"] = str(root)

    # --- 1. Externe Programme ---
    ext = cfg.get("external", {})
    resolved["blender_exe"] = ext.get("blender_exe", "")
    
    ffmpeg_val = ext.get("ffmpeg", "") or "ffmpeg"
    if ffmpeg_val == "ffmpeg" or not os.path.isabs(ffmpeg_val):
        found = shutil.which(ffmpeg_val)
        if found:
            ffmpeg_val = _p(Path(found))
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
    resolved["ffmpeg"]      = ffmpeg_val
    resolved["ui_font"]     = ext.get("ui_font", "")

    # --- 2. Blender-Dateien (Pfade komplettieren) ---
    blend = cfg.get("blend_files", {})
    resolved["blend_files"] = {
        k: _p(root / v) for k, v in blend.items()
    }

    # --- 3. Allgemeine Einstellungen Ã¼bernehmen ---
    resolved["render_profiles"]   = cfg.get("render_profiles", {})
    resolved["default_blend_key"] = cfg.get("default_blend_key", "action")

    # --- 4. Verzeichnisse (Ordner) automatisch auslesen ---
    directories = cfg.get("directories", {})
    for key, folder_path in directories.items():
        resolved[key] = _p(root / folder_path)

    # --- 5. Einzelne Dateien automatisch auslesen ---
    files = cfg.get("files", {})
    for key, file_path in files.items():
        resolved[key] = _p(root / file_path)

    return resolved

def load_paths_config(config_path) -> dict:
    """Lädt die JSON-Datei und führt direkt die Pfad-Auflösung durch."""
    path = Path(config_path).resolve()
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)
    # config/paths_config.json liegt unter <repo>/config/paths_config.json -> parent.parent ist <repo>
    inferred_root = path.parent.parent if path.parent.name.lower() == "config" else path.parent
    return resolve_paths(raw, base_dir=inferred_root)

def _p(path: Path) -> str:
    """Macht aus Windows-Pfaden saubere Pfade fÃ¼r Blender und FFmpeg."""
    return str(path).replace("\\", "/")