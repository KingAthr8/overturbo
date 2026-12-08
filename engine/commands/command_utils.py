from __future__ import annotations
import os
import shutil
from typing import Any, Dict, List, Optional

from engine.blender_core.color_utils import resolve_color, hex_to_rgba01
from engine.blender_core.apply_material_rgb import set_material_rgb

from engine.blender_core.io_json import read_json

def apply_material_color(
    scene_cfg: Dict[str, Any], 
    mat_name: str, 
    hex_or_key: Optional[str], 
    palette: Optional[Dict[str, Any]] = None, 
    debug: bool = False
):
    """
    Resolves a color and applies it to a material's RGB node in Blender.
    """
    if not hex_or_key:
        return
    
    mats = scene_cfg.get("materials", {})
    mat_cfg = mats.get(mat_name)
    if not isinstance(mat_cfg, dict) or "rgb_node" not in mat_cfg:
        print(f"[WARN] scene_map.materials entry for '{mat_name}' is missing or invalid. Skipping color application.", flush=True)
        return

    resolved_hex = resolve_color(hex_or_key, palette=palette)
    rgba = hex_to_rgba01(resolved_hex)
    set_material_rgb(mat_name, mat_cfg["rgb_node"], rgba, debug=debug)


def apply_named_material_color(
    mat_name: str,
    node_name: str,
    hex_or_key: Optional[str],
    palette: Optional[Dict[str, Any]] = None,
    debug: bool = False,
) -> None:
    """
    Resolves a color and applies it to a specific named RGB node in Blender material.
    """
    if not hex_or_key:
        return
    try:
        resolved_hex = resolve_color(hex_or_key, palette=palette)
        rgba = hex_to_rgba01(resolved_hex)
        set_material_rgb(mat_name, node_name, rgba, debug=debug)
    except Exception as e:
        if debug:
            print(f"[MAT_RGB][WARN] Could not set {node_name} on {mat_name}: {e}", flush=True)



def configure_gloves_shading(role: Optional[str] = None, debug: bool = False) -> None:
    """
    Sets MAT_gloves BSDF roughness and specular based on player role:
    - Outfield player (bare hands): Roughness=0.58, Specular=0.35 (matching MAT_skin / HRN_Master_MASK)
    - Goalkeeper (gk / goalkeeper): Roughness=0.65, Specular=0.35 (matte-grip latex keeper glove)
    """
    try:
        import bpy
    except ImportError:
        return

    role_str = str(role or "outfield").strip().lower()
    is_gk = role_str in ("gk", "goalkeeper", "keeper", "tw", "torwart")
    target_roughness = 0.65 if is_gk else 0.58
    target_specular = 0.35

    for mat in bpy.data.materials:
        if mat.name == "MAT_gloves" or mat.name.startswith("MAT_gloves."):
            if mat.use_nodes and mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        if "Roughness" in node.inputs:
                            node.inputs["Roughness"].default_value = target_roughness
                        if "Specular IOR Level" in node.inputs:
                            node.inputs["Specular IOR Level"].default_value = target_specular
                        if debug:
                            print(f"[GLOVES] Set {mat.name} (is_gk={is_gk}): Roughness={target_roughness}, Specular={target_specular}", flush=True)

def apply_material_image(
    scene_cfg: Dict[str, Any], 
    mat_name: str, 
    image_path: Optional[str], 
    debug: bool = False
):
    """
    Applies an image path to a material's PNG node in Blender.
    """
    if not image_path:
        return
    
    mats = scene_cfg.get("materials", {})
    mat_cfg = mats.get(mat_name)
    if not isinstance(mat_cfg, dict) or "png_node" not in mat_cfg:
        if debug:
            print(f"[WARN] scene_map.materials entry for '{mat_name}' is missing or has no 'png_node'. Skipping image application.", flush=True)
        return

    from engine.blender_core.apply_material_image import set_material_image
    set_material_image(mat_name, mat_cfg["png_node"], image_path, debug=debug)

def is_valid_png(filepath: str) -> bool:
    """
    Robustly checks if a file is a valid and complete PNG.
    Checks header, file size, and IEND chunk.
    """
    if not filepath or not os.path.isfile(filepath):
        return False
    try:
        size = os.path.getsize(filepath)
        if size < 100:  # Heuristic for a minimal valid PNG
            return False
        with open(filepath, 'rb') as f:
            # Check the PNG header
            if f.read(8) != b'\x89PNG\r\n\x1a\n':
                return False
            # The IEND chunk is always at the end. We check the last 32 bytes.
            f.seek(max(8, size - 32))
            if b'IEND' not in f.read():
                return False
        return True
    except OSError:
        return False


def is_valid_webp(filepath: str) -> bool:
    """Robustly checks if a file is a valid and complete WebP."""
    if not filepath or not os.path.isfile(filepath):
        return False
    try:
        size = os.path.getsize(filepath)
        if size < 32:
            return False
        with open(filepath, 'rb') as f:
            header = f.read(12)
            if len(header) < 12:
                return False
            return header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    except OSError:
        return False


def is_valid_frame(filepath: str) -> bool:
    """Checks if a file is a valid PNG or WebP image frame."""
    if not filepath:
        return False
    lower = filepath.lower()
    if lower.endswith(".webp"):
        return is_valid_webp(filepath)
    if lower.endswith(".png"):
        return is_valid_png(filepath)
    return False


import hashlib
import json
from pathlib import Path


def compute_file_sha256_short(filepath: str | Path, length: int = 12) -> str:
    """Computes a portable short SHA-256 content hash (default 12 hex chars) for cache validation."""
    if not filepath:
        return ""
    p = Path(filepath)
    if not p.is_file():
        return ""
    try:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:length]
    except OSError:
        return ""


def apply_material_value(
    mat_name: str,
    value_node_name: str,
    value: float,
    debug: bool = False,
) -> None:
    """Sets a float value on a ShaderNodeValue in Blender material."""
    try:
        from engine.blender_core.apply_material_rgb import set_value_node
        set_value_node(mat_name, value_node_name, value, debug=debug)
    except Exception as e:
        if debug:
            print(f"[MAT_VAL][WARN] Could not set {value_node_name} on {mat_name}: {e}", flush=True)


def metadata_matches(cached: Dict[str, Any], current: Dict[str, Any]) -> bool:
    """
    Compares cached action metadata against current metadata with portable face_sha256 priority
    and backward-compatible fallback to face_mtime for legacy caches without face_sha256.
    """
    if not isinstance(cached, dict) or not isinstance(current, dict):
        return False

    ignore_keys = {"face_mtime", "face_sha256"}
    cached_core = {k: v for k, v in cached.items() if k not in ignore_keys}
    current_core = {k: v for k, v in current.items() if k not in ignore_keys}

    # Backward compatibility for kit_pattern:
    c_pat = cached_core.get("kit_pattern")
    cur_pat = current_core.get("kit_pattern")
    if c_pat is None and cur_pat is not None:
        if str(cur_pat.get("shirt_pattern", "solid")).lower() == "solid":
            current_core = {k: v for k, v in current_core.items() if k != "kit_pattern"}
    elif c_pat is not None and cur_pat is None:
        if str(c_pat.get("shirt_pattern", "solid")).lower() == "solid":
            cached_core = {k: v for k, v in cached_core.items() if k != "kit_pattern"}

    # Backward compatibility for is_captain & captain_armband:
    if "is_captain" in cached_core and "is_captain" not in current_core:
        current_core["is_captain"] = False
    elif "is_captain" not in cached_core and "is_captain" in current_core:
        if not current_core["is_captain"]:
            cached_core["is_captain"] = False

    if isinstance(cached_core.get("colors"), dict) and isinstance(current_core.get("colors"), dict):
        c_cols = dict(cached_core["colors"])
        cur_cols = dict(current_core["colors"])
        if "captain_armband" not in c_cols and cur_cols.get("captain_armband") is None:
            c_cols["captain_armband"] = None
        if "captain_armband" not in cur_cols and c_cols.get("captain_armband") is None:
            cur_cols["captain_armband"] = None
        cached_core["colors"] = c_cols
        current_core["colors"] = cur_cols

    if cached_core != current_core:
        return False

    c_sha = str(cached.get("face_sha256") or "").strip()
    cur_sha = str(current.get("face_sha256") or "").strip()

    if c_sha and cur_sha:
        return c_sha == cur_sha

    if c_sha and not cur_sha:
        return False

    # Legacy cache without face_sha256: fallback to face_mtime within 1.0s tolerance
    c_mtime = cached.get("face_mtime")
    cur_mtime = current.get("face_mtime")
    if c_mtime is not None and cur_mtime is not None:
        try:
            return abs(float(c_mtime) - float(cur_mtime)) <= 1.0
        except (TypeError, ValueError):
            return c_mtime == cur_mtime

    return c_mtime == cur_mtime


class CacheValidator:
    def __init__(self, out_dir: str, force: bool):
        self.out_dir = out_dir
        self.force = force

    def check_metadata_match(self, current_metadata: dict) -> bool:
        if self.force:
            return False
        metadata_path = os.path.join(self.out_dir, "cache_metadata.json")
        if not os.path.exists(metadata_path):
            return False
        try:
            with open(metadata_path, "r", encoding="utf-8-sig") as f:
                cached = json.load(f)
            return metadata_matches(cached, current_metadata)
        except Exception:
            return False

    def check_cam_metadata_match(self, cam: str, current_metadata: dict) -> bool:
        if self.force:
            return False
        cam_meta_path = os.path.join(self.out_dir, cam, "cache_metadata.json")
        if os.path.exists(cam_meta_path):
            try:
                with open(cam_meta_path, "r", encoding="utf-8-sig") as f:
                    cached = json.load(f)
                return metadata_matches(cached, current_metadata)
            except Exception:
                return False

        # Fallback to action-level metadata
        return self.check_metadata_match(current_metadata)

    def get_stills_to_render(self, cameras: List[str], out_name: str) -> List[str]:
        """
        Determines which cameras need rendering for single still images.
        A still is considered cached if a valid PNG exists at the expected path.
        """
        if self.force:
            return list(cameras)
        
        to_render = []
        for cam in cameras:
            # Stills have a predictable filename
            expected_webp = os.path.join(self.out_dir, f"{out_name}_{cam}.webp")
            expected_png = os.path.join(self.out_dir, f"{out_name}_{cam}.png")
            if not (is_valid_frame(expected_webp) or is_valid_frame(expected_png)):
                to_render.append(cam)
        return to_render

    def get_actions_to_render(
        self,
        cameras: List[str],
        expected_frames: int,
        current_metadata: Optional[dict] = None
    ) -> List[str]:
        """
        Determines which cameras need rendering for an action sequence.
        An action camera is cached if the directory exists, has enough frames,
        the first/last are valid, and its metadata matches current_metadata.
        """
        if self.force:
            return list(cameras)

        to_render = []
        for cam in cameras:
            cam_dir = os.path.join(self.out_dir, cam)
            if not os.path.isdir(cam_dir):
                to_render.append(cam)
                continue

            if current_metadata is not None and not self.check_cam_metadata_match(cam, current_metadata):
                to_render.append(cam)
                continue
            
            frames = sorted([f for f in os.listdir(cam_dir) if f.lower().endswith((".png", ".webp"))])
            if len(frames) < expected_frames or not is_valid_frame(os.path.join(cam_dir, frames[0])) or not is_valid_frame(os.path.join(cam_dir, frames[-1])):
                to_render.append(cam)
        return to_render

    def cleanup_targets(self, cameras: List[str]):
        """Cleans up output directories for cameras that will be re-rendered."""
        for cam in cameras:
            target_path = os.path.join(self.out_dir, cam)
            if os.path.isdir(target_path):
                shutil.rmtree(target_path, ignore_errors=True)
            elif os.path.isfile(target_path):
                # For stills, the target might be a file
                try:
                    os.remove(target_path)
                except OSError:
                    pass


def safe_name(s: str) -> str:
    """
    Sanitizes a string to be used as a safe filename or directory name.
    """
    s = (s or "").strip()
    keep = []
    for c in s:
        if c.isalnum() or c in ("-", "_"):
            keep.append(c)
    out = "".join(keep).strip("_-")
    return out or "out"


def load_dir_map(dir_path: str, id_key: str) -> Dict[str, Any]:
    """
    Loads all *.json files in a directory (and its subdirectories) into a dict,
    keyed by cfg[id_key] with a fallback to the filename stem.
    Automatically checks and merges from 'leagues/' directory for clubs and players.
    """
    out: Dict[str, Any] = {}
    from pathlib import Path

    # 1. Load from dir_path if it exists
    if dir_path and os.path.isdir(dir_path):
        for root, _, files in os.walk(dir_path):
            for fn in files:
                if not fn.lower().endswith(".json"):
                    continue
                p = os.path.join(root, fn)
                try:
                    cfg = read_json(p)
                    if not isinstance(cfg, dict):
                        continue
                    fallback = os.path.splitext(fn)[0]
                    cid = str(cfg.get(id_key, fallback))
                    out[cid] = cfg
                    out[cid.lower()] = cfg
                except ValueError as e:
                    print(f"[WARNING] Skipping file {fn}: {e}", flush=True)

    # 2. Check leagues/ directory for authoritative SSOT clubs/players (takes precedence over legacy config/)
    leagues_dir = Path(__file__).resolve().parents[2] / "leagues"
    if not leagues_dir.exists():
        leagues_dir = Path("leagues").resolve()

    if leagues_dir.exists():
        if id_key in ("player_id", "player_ident", "player"):
            for p_file in sorted(leagues_dir.rglob("*.json")):
                if p_file.name == "club.json" or "players" not in p_file.parts:
                    continue
                try:
                    cfg = read_json(str(p_file))
                    if isinstance(cfg, dict):
                        pid = str(cfg.get("player_id", p_file.stem))
                        # Infer club_id from leagues/<league>/<club_id>/configs/players/<pid>.json if missing
                        if not cfg.get("club_id") and len(p_file.parts) >= 4:
                            try:
                                players_idx = p_file.parts.index("players")
                                if players_idx >= 2 and p_file.parts[players_idx - 1] == "configs":
                                    cfg["club_id"] = p_file.parts[players_idx - 2]
                            except ValueError:
                                pass
                        existing = out.get(pid) or out.get(pid.lower())
                        merged = {**existing, **cfg} if isinstance(existing, dict) else cfg
                        out[pid] = merged
                        out[pid.lower()] = merged
                except Exception:
                    pass
        elif id_key in ("club_id", "club"):
            for c_file in sorted(leagues_dir.rglob("club.json")):
                try:
                    cfg = read_json(str(c_file))
                    if isinstance(cfg, dict):
                        cid = str(cfg.get("club_id", c_file.parent.parent.name))
                        existing = out.get(cid) or out.get(cid.lower())
                        merged = {**existing, **cfg} if isinstance(existing, dict) else cfg
                        out[cid] = merged
                        out[cid.lower()] = merged
                except Exception:
                    pass

    if not out and (not dir_path or not os.path.isdir(dir_path)):
        raise RuntimeError(f"Config directory not found and no leagues data: {dir_path}")

    return out


def resolve_cameras(
    job_cfg: Dict[str, Any],
    scene_cfg: Dict[str, Any],
    action_cfg: Optional[Dict[str, Any]] = None
) -> List[str]:
    """
    Resolves the list of cameras to be rendered based on a fallback chain:
    1. `job_cfg` ('views', 'view_id', 'view')
    2. `action_cfg` ('default_views') - if provided
    3. `scene_cfg` ('cameras')
    """
    raw_views = job_cfg.get("views") or job_cfg.get("view_id") or job_cfg.get("view")
    if isinstance(raw_views, str):
        cameras = [raw_views]
    elif isinstance(raw_views, list) and len(raw_views) > 0:
        cameras = raw_views
    else:
        # Fallback chain
        cameras = (action_cfg or {}).get("default_views") or scene_cfg.get("cameras") or []

    if not isinstance(cameras, list) or not cameras:
        raise RuntimeError("No cameras could be resolved from job, action, or scene configuration.")
    return cameras


def resolve_action_name(job_cfg: Dict[str, Any], action_cfg: Dict[str, Any]) -> str:
    """
    Resolves the Blender action name based on a fallback chain:
    1. `action_cfg.blender_action`
    2. `job_cfg.blender_action`
    3. `job_cfg.action_name`
    4. `job_cfg.action_id`
    """
    action_name = (
        action_cfg.get("blender_action")
        or job_cfg.get("blender_action")
        or job_cfg.get("action_name")
        or job_cfg.get("action_id")
        or ""
    ).strip()
    if not action_name:
        raise ValueError("Could not resolve blender action name from job_cfg or action_cfg.")
    return action_name


def resolve_action_timing(action_cfg: Dict[str, Any]) -> tuple[int, int, int]:
    """
    Resolves timing information (fps, start/end frames) from an action configuration.
    Provides safe fallbacks for missing values.
    """
    timing_cfg = action_cfg.get("timing") or {}

    fps = int(timing_cfg.get("fps") or 24)

    frame_start_raw = timing_cfg.get("frame_start")
    frame_end_raw = timing_cfg.get("frame_end")

    # If frame_end is missing, it defaults to frame_start, resulting in a single frame.
    frame_start = int(frame_start_raw) if frame_start_raw is not None else 0
    frame_end = int(frame_end_raw) if frame_end_raw is not None else frame_start
    
    return fps, frame_start, frame_end