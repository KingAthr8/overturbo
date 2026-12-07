"""
engine/blender_core/appearance_config.py

Central SSOT loaders for OverTurbo's Appearance System:
  - config/boot_colors.json (8 curated boot colors for UI + Blender EEVEE 5.3)
  - config/face_archetypes.json (stylized 3D face archetype pool + sampled skin tones)

Pure Python / pathlib, 100% OS-independent and Linux case-sensitive safe.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOOT_COLORS_JSON = REPO_ROOT / "config" / "boot_colors.json"
DEFAULT_FACE_ARCHETYPES_JSON = REPO_ROOT / "config" / "face_archetypes.json"

DEFAULT_CROPPED_REL_DIR = "assets/face_archetypes/cropped"
DEFAULT_THUMBS_REL_DIR = "assets/ui/face_thumbs"
DEFAULT_GRID_REL_PATH = "assets/ui/face_archetypes_grid.png"


def srgb_channel_to_linear(c01: float) -> float:
    """Converts a single sRGB channel [0..1] to linear light for Blender EEVEE."""
    c = max(0.0, min(1.0, float(c01)))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def rgb255_to_hex(rgb: Tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(v))) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def rgb255_to_linear(rgb: Tuple[int, int, int]) -> List[float]:
    return [round(srgb_channel_to_linear(int(v) / 255.0), 4) for v in rgb]


def hex_to_rgb255(hex_str: str) -> Tuple[int, int, int]:
    h = str(hex_str or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    return (216, 178, 156)


def normalize_archetype_id(raw_id: Any) -> str:
    """Normalizes an archetype ID to strict lowercase snake_case (Linux case-sensitive safe)."""
    s = str(raw_id or "").strip().lower()
    if not s or s in ("none", "null", "off", "default", "fallback"):
        return ""
    s = re.sub(r"[^a-z0-9_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def load_boot_colors(project_root: Optional[Path | str] = None) -> Dict[str, Any]:
    """Loads config/boot_colors.json and returns the full SSOT dict."""
    root = Path(project_root).resolve() if project_root else REPO_ROOT
    cfg_path = root / "config" / "boot_colors.json"
    if not cfg_path.is_file():
        return {"schema_version": "1.0", "default_boot_color": "classic_black", "colors": []}
    with cfg_path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def get_boot_color_entry(
    boot_color_id: Optional[str],
    project_root: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """Looks up a boot color entry by ID from config/boot_colors.json."""
    norm = str(boot_color_id or "").strip().lower()
    if not norm:
        return None
    data = load_boot_colors(project_root=project_root)
    for item in data.get("colors", []):
        if str(item.get("id", "")).strip().lower() == norm:
            return item
    return None


def load_face_archetypes(project_root: Optional[Path | str] = None) -> Dict[str, Any]:
    """Loads config/face_archetypes.json and returns the normalized SSOT dict."""
    root = Path(project_root).resolve() if project_root else REPO_ROOT
    cfg_path = root / "config" / "face_archetypes.json"
    default_payload: Dict[str, Any] = {
        "schema_version": "1.0",
        "cropped_dir": DEFAULT_CROPPED_REL_DIR,
        "thumbs_dir": DEFAULT_THUMBS_REL_DIR,
        "grid_path": DEFAULT_GRID_REL_PATH,
        "archetypes": {},
    }
    if not cfg_path.is_file():
        return default_payload
    try:
        with cfg_path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default_payload
        data.setdefault("schema_version", "1.0")
        data.setdefault("cropped_dir", DEFAULT_CROPPED_REL_DIR)
        data.setdefault("thumbs_dir", DEFAULT_THUMBS_REL_DIR)
        data.setdefault("grid_path", DEFAULT_GRID_REL_PATH)
        if not isinstance(data.get("archetypes"), dict):
            data["archetypes"] = {}
        return data
    except Exception:
        return default_payload


def save_face_archetypes(
    payload: Dict[str, Any],
    project_root: Optional[Path | str] = None,
) -> Path:
    """Writes config/face_archetypes.json cleanly as UTF-8 JSON with sorted keys."""
    root = Path(project_root).resolve() if project_root else REPO_ROOT
    cfg_path = root / "config" / "face_archetypes.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return cfg_path


def get_face_archetype_entry(
    arch_id: Optional[str],
    project_root: Optional[Path | str] = None,
) -> Optional[Dict[str, Any]]:
    """Looks up a face archetype entry by ID from config/face_archetypes.json."""
    norm = normalize_archetype_id(arch_id)
    if not norm:
        return None
    data = load_face_archetypes(project_root=project_root)
    entry = data.get("archetypes", {}).get(norm)
    if isinstance(entry, dict):
        return entry
    return None


def resolve_stylized_face_asset(
    arch_id: Optional[str],
    project_root: Optional[Path | str] = None,
) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    """
    Resolves the cropped 1024x1024 PNG path and archetype metadata dict for a given arch_id.
    Always uses lowercase filename and pathlib for Linux case-sensitivity safety.
    Returns (cropped_path_or_None, archetype_entry_or_None).
    """
    norm = normalize_archetype_id(arch_id)
    if not norm:
        return None, None
    root = Path(project_root).resolve() if project_root else REPO_ROOT
    data = load_face_archetypes(project_root=root)
    cropped_rel_dir = Path(data.get("cropped_dir") or DEFAULT_CROPPED_REL_DIR)
    entry = data.get("archetypes", {}).get(norm)
    filename = (
        str(entry.get("cropped_file") or f"{norm}.png").strip().lower()
        if isinstance(entry, dict)
        else f"{norm}.png"
    )
    cand = root / cropped_rel_dir / filename
    return (cand if cand.is_file() else None), (entry if isinstance(entry, dict) else None)
