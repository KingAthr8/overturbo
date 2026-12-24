# engine/pipeline/core/action_library.py
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def compute_face_sha256(filepath: Optional[Path | str], length: int = 12) -> str:
    """Computes a portable 12-char SHA-256 content digest for face texture PNGs."""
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


class ActionAssetMissingError(FileNotFoundError):
    """Raised when a pre-rendered action asset is required but missing on disk in read-only mode."""
    pass


class NonRenderableActionError(ValueError):
    """Raised by fail-fast render guards when an archived action or reverse playback alias is requested for rendering."""
    pass


NON_SELECTABLE_UI_ACTIONS = frozenset({"preview_pose"})


def get_archived_action_ids(
    project_root: Optional[Path | str] = None,
    actions_dir: Optional[Path | str] = None,
) -> set[str]:
    """Returns all action_ids located under `config/actions/_archived/` (or `<actions_dir>/_archived/`)."""
    archived: set[str] = set()
    dirs_to_check: List[Path] = []
    if actions_dir:
        dirs_to_check.append(Path(actions_dir) / "_archived")
    root = _resolve_project_root(project_root)
    repo_archived = root / "config" / "actions" / "_archived"
    if repo_archived not in dirs_to_check:
        dirs_to_check.append(repo_archived)
    # Also include canonical repo _archived when project_root is a temp test dir
    canonical_archived = _resolve_project_root(None) / "config" / "actions" / "_archived"
    if canonical_archived not in dirs_to_check:
        dirs_to_check.append(canonical_archived)

    for adir in dirs_to_check:
        if adir.is_dir():
            for p in adir.rglob("*.json"):
                archived.add(p.stem)
    return archived


def assert_renderable_action(
    action_id: str,
    project_root: Optional[Path | str] = None,
    actions_dir: Optional[Path | str] = None,
) -> str:
    """
    Fail-fast SSOT guard for Blender render entrypoints and on-demand runners.
    Blocks:
      1. Reverse / playback aliases (e.g. `bind_run_to_idle` -> `source_action='bind_idle_to_run'`).
      2. Archived actions (`config/actions/_archived/*.json`, e.g. `bind_ground_to_run`,
         `gk_falling`, `bind_gk_idle_to_ball`) whenever no active non-archived JSON exists.
    Never starts Blender or creates output directories; raises NonRenderableActionError immediately.
    """
    from .action_playback import resolve_source_action

    aid = str(action_id or "").strip()
    if not aid:
        raise NonRenderableActionError("[GUARD] Leere action_id darf nicht gerendert werden.")

    source_action = resolve_source_action(aid)
    if source_action != aid:
        raise NonRenderableActionError(
            f"[GUARD] Action '{aid}' ist ein Reverse-/Playback-Alias auf "
            f"source_action='{source_action}' und darf niemals direkt gerendert werden. "
            f"Bitte stattdessen source_action='{source_action}' verwenden."
        )

    eff_actions_dir = Path(actions_dir) if actions_dir else (_resolve_project_root(project_root) / "config" / "actions")
    has_active_json = False
    if eff_actions_dir.is_dir():
        for cand in eff_actions_dir.rglob(f"{aid}.json"):
            if "_archived" not in cand.parts:
                has_active_json = True
                break

    if not has_active_json:
        archived_ids = get_archived_action_ids(project_root=project_root, actions_dir=eff_actions_dir)
        if aid in archived_ids:
            raise NonRenderableActionError(
                f"[GUARD] Action '{aid}' ist archiviert (config/actions/_archived/) "
                f"und darf niemals gerendert werden."
            )

    return aid


def _resolve_project_root(project_root: Optional[Path | str] = None) -> Path:
    if project_root:
        return Path(project_root).resolve()
    # Default to repo root (three levels up from engine/pipeline/core)
    return Path(__file__).resolve().parent.parent.parent.parent


def load_action_library_manifest(manifest_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Loads the SSOT action library manifest (config/engine/action_library.json)."""
    if manifest_path is None:
        root = _resolve_project_root()
        manifest_path = root / "config" / "engine" / "action_library.json"
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Action library manifest not found: {p}")
    with p.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def normalize_role(role: Optional[str]) -> str:
    """Normalizes role strings to either 'gk' or 'outfield'."""
    if not role:
        return "outfield"
    r = str(role).strip().lower()
    if r in ("keeper", "goalkeeper", "gk", "tw", "torwart"):
        return "gk"
    return "outfield"


def get_actions_for_role(role: str, manifest: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Returns the list of actions designated for the given role ('outfield' vs 'gk').
    Outfield actions never include goalkeeper saves/catches.
    Goalkeeper actions never include outfield shots or tackles.
    """
    if manifest is None:
        manifest = load_action_library_manifest()
    norm_role = normalize_role(role)
    roles_cfg = manifest.get("roles", {})
    if norm_role not in roles_cfg:
        raise KeyError(f"Unknown role '{norm_role}' in action library manifest")
    return list(roles_cfg[norm_role].get("actions", []))


def get_action_metadata(action_id: str, project_root: Optional[Path | str] = None) -> Dict[str, Any]:
    """
    Finds and loads the SSOT action config JSON for action_id from config/actions/**.
    Transparently follows playback aliases (e.g. bind_run_to_idle -> reversed bind_idle_to_run)
    and swaps start_anchor <-> end_anchor / hubs accordingly.
    """
    from .action_playback import apply_playback_anchor_swap, resolve_source_action

    root = _resolve_project_root(project_root)
    actions_dir = root / "config" / "actions"
    source_action_id = resolve_source_action(action_id)

    # Check directly by globbing; prefer active (non-_archived) configs first,
    # while still allowing fallback to _archived/ so legacy home caches stay readable.
    matches = sorted(
        actions_dir.rglob(f"{source_action_id}.json"),
        key=lambda p: ("_archived" in p.parts, str(p)),
    )
    if not matches and source_action_id != action_id:
        matches = sorted(
            actions_dir.rglob(f"{action_id}.json"),
            key=lambda p: ("_archived" in p.parts, str(p)),
        )
    if not matches:
        raise FileNotFoundError(f"Action JSON for '{action_id}' not found in {actions_dir}")
    with matches[0].open("r", encoding="utf-8-sig") as f:
        meta = json.load(f)
    if source_action_id != action_id:
        meta = apply_playback_anchor_swap(meta, action_id)

    # Enforce CAM_front-only contract for registered front_cam_celebrations
    try:
        manifest = load_action_library_manifest(root / "config" / "engine" / "action_library.json")
        fc_cfg = manifest.get("front_cam_celebrations") or {}
        fc_actions = set(fc_cfg.get("actions") or [])
        if action_id in fc_actions:
            fc_views = list(fc_cfg.get("views") or ["CAM_front"])
            meta["views"] = fc_views
            meta.setdefault("role", str(fc_cfg.get("role") or "outfield"))
            meta.setdefault("category", str(fc_cfg.get("category") or "celebration"))
    except Exception:
        pass
    return meta


def get_front_cam_celebrations(
    manifest: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> List[str]:
    """Returns the registered CAM_front-only Act-2 celebration action IDs."""
    if manifest is None:
        root = _resolve_project_root(project_root)
        manifest = load_action_library_manifest(root / "config" / "engine" / "action_library.json")
    fc_cfg = manifest.get("front_cam_celebrations") or {}
    return list(fc_cfg.get("actions") or [])


def get_action_views(
    action_id: str,
    manifest: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path | str] = None,
) -> List[str]:
    """Returns the allowed camera views for action_id (e.g. ['CAM_front'] for 1-cam celebrations, else 8 default cameras)."""
    if manifest is None:
        root = _resolve_project_root(project_root)
        manifest = load_action_library_manifest(root / "config" / "engine" / "action_library.json")
    fc_cfg = manifest.get("front_cam_celebrations") or {}
    if action_id in set(fc_cfg.get("actions") or []):
        return list(fc_cfg.get("views") or ["CAM_front"])
    try:
        meta = get_action_metadata(action_id, project_root=project_root)
        views = meta.get("views") or meta.get("cameras")
        if isinstance(views, list) and views:
            return [str(v) for v in views]
    except FileNotFoundError:
        pass
    return list(manifest.get("default_cameras") or [])


def get_action_render_trim(action_id: str, project_root: Optional[Path | str] = None) -> Tuple[int, int]:
    """
    Returns the active trim range (frame_start, frame_end) from config/actions/**/<action_id>.json.
    Strictly scoped: Never returns untrimmed raw blender frame ranges!
    """
    meta = get_action_metadata(action_id, project_root=project_root)
    timing = meta.get("timing", {})
    frame_start = int(timing.get("frame_start", 1))
    frame_end = int(timing.get("frame_end", frame_start))
    return frame_start, frame_end


def is_valid_png_file(filepath: Path | str) -> bool:
    """Checks whether a file exists, is at least 100 bytes, has PNG header and IEND marker."""
    p = Path(filepath)
    if not p.is_file():
        return False
    try:
        size = p.stat().st_size
        if size < 100:
            return False
        with p.open("rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                return False
            f.seek(max(8, size - 32))
            if b"IEND" not in f.read():
                return False
        return True
    except OSError:
        return False


def is_valid_webp_file(filepath: Path | str) -> bool:
    """Checks whether a file exists, is at least 32 bytes, and has valid RIFF/WEBP header."""
    p = Path(filepath)
    if not p.is_file():
        return False
    try:
        size = p.stat().st_size
        if size < 32:
            return False
        with p.open("rb") as f:
            header = f.read(12)
            if len(header) < 12:
                return False
            return header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    except OSError:
        return False


def is_valid_frame_file(filepath: Path | str) -> bool:
    """Checks whether a file is a valid PNG or WebP frame."""
    p = Path(filepath)
    suffix = p.suffix.lower()
    if suffix == ".webp":
        return is_valid_webp_file(p)
    elif suffix == ".png":
        return is_valid_png_file(p)
    return False


def assert_action_assets_available(
    club_id: str,
    kit_id: str,
    player_id: str,
    action_id: str,
    view: str,
    project_root: Optional[Path | str] = None,
    face_mode: Optional[str] = None,
) -> Path:
    """
    Read-only asset guard for the timeline & composite pipeline.
    Ensures pre-rendered action frames (WebP or PNG) are present on disk.
    If missing, raises ActionAssetMissingError immediately, preventing silent background renders.
    Returns the resolved camera directory containing the frame sequence.
    """
    from config.path_resolver import resolve_actions_output_dir
    from .action_playback import resolve_source_action

    root = _resolve_project_root(project_root)
    assets_actions = resolve_actions_output_dir(root, face_mode=face_mode)
    eff_action_id = resolve_source_action(action_id)

    # Candidate directories to inspect in priority order
    candidates: List[Path] = [
        assets_actions / club_id / kit_id / player_id / eff_action_id / view,
        assets_actions / club_id / player_id / eff_action_id / view,
        assets_actions / player_id / eff_action_id / view,
    ]
    # Kit fallbacks (e.g. gk_home / gk_away / home / away)
    for sub in ("home", "away", "gk_home", "gk_away", "gk"):
        candidates.append(assets_actions / club_id / sub / player_id / eff_action_id / view)

    for cand in candidates:
        if cand.is_dir():
            frames = [f for f in cand.glob("*.*") if f.suffix.lower() in (".png", ".webp") and is_valid_frame_file(f)]
            if frames:
                return cand

    raise ActionAssetMissingError(
        f"Action asset missing: action '{action_id}', view '{view}' for player '{player_id}' "
        f"({club_id}/{kit_id}). Read-Only Asset Guard active: action must be pre-rendered before playback!"
    )


_RENDERED_ACTION_CACHE: Dict[Tuple[str, str, str, str, str, str, str], bool] = {}


def clear_rendered_action_cache() -> None:
    """Clears the in-process sprite existence lookup cache (primarily for tests)."""
    _RENDERED_ACTION_CACHE.clear()


def has_rendered_action_sprite(
    project_root: Optional[Path | str],
    club_id: str,
    kit_id: str,
    player_id: str,
    action_id: str,
    view: Optional[str] = None,
    face_mode: Optional[str] = None,
) -> bool:
    """
    Fast, cached existence check for pre-rendered action sprites on disk.
    Used by resolvers to safely activate newly added actions (e.g. jog, jockey_defend,
    block_chest_turn_l/r) only when sprites exist, falling back cleanly otherwise.
    """
    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir
    from .action_playback import resolve_source_action

    root = _resolve_project_root(project_root)
    eff_face_mode = normalize_face_mode(face_mode)
    c_id = str(club_id or "").strip()
    k_id = str(kit_id or "").strip()
    p_id = str(player_id or "").strip()
    a_id = resolve_source_action(str(action_id or "").strip())
    v_id = str(view or "").strip()
    if not p_id or not a_id:
        return False

    cache_key = (str(root), eff_face_mode, c_id, k_id, p_id, a_id, v_id)
    cached = _RENDERED_ACTION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    assets_actions = resolve_actions_output_dir(root, face_mode=eff_face_mode)
    kits_to_try: List[str] = []
    if k_id:
        kits_to_try.append(k_id)
    for alt in ("home", "away", "third"):
        if alt not in kits_to_try:
            kits_to_try.append(alt)

    candidate_act_dirs: List[Path] = []
    if c_id:
        for k in kits_to_try:
            candidate_act_dirs.append(assets_actions / c_id / k / p_id / a_id)
        candidate_act_dirs.append(assets_actions / c_id / p_id / a_id)
    candidate_act_dirs.append(assets_actions / p_id / a_id)

    found = False
    for act_dir in candidate_act_dirs:
        if not act_dir.is_dir():
            continue
        if v_id:
            cam_dir = act_dir / v_id
            if cam_dir.is_dir():
                try:
                    for entry in os.scandir(cam_dir):
                        if entry.is_file() and entry.name.lower().endswith((".webp", ".png")) and entry.stat().st_size >= 32:
                            found = True
                            break
                except OSError:
                    pass
        else:
            try:
                for sub in os.scandir(act_dir):
                    if sub.is_dir() and sub.name.startswith("CAM_"):
                        for entry in os.scandir(sub.path):
                            if entry.is_file() and entry.name.lower().endswith((".webp", ".png")) and entry.stat().st_size >= 32:
                                found = True
                                break
                    if found:
                        break
            except OSError:
                pass
        if found:
            break

    _RENDERED_ACTION_CACHE[cache_key] = found
    return found


def select_locomotion_action(
    speed_mps: float,
    *,
    project_root: Optional[Path] = None,
    club: Optional[str] = None,
    kit: Optional[str] = None,
    player_id: Optional[str] = None,
    view: Optional[str] = None,
    face_mode: Optional[str] = None,
    low_speed_action: str = "jockey_defend",
    sprint_threshold_mps: float = 4.8,
    jog_threshold_mps: float = 2.4,
) -> str:
    """Selects runtime locomotion action by physical speed band (no catalog changes).

    - >= 4.8 m/s -> 'fast_run' (16f sprint cadence)
    - 2.4 .. < 4.8 m/s -> 'jog' (25f moderate run cadence, if rendered sprite exists; else 'fast_run')
    - < 2.4 m/s -> `low_speed_action` (default 'jockey_defend')
    """
    spd = float(speed_mps or 0.0)
    if spd >= float(sprint_threshold_mps):
        return "fast_run"
    if spd >= float(jog_threshold_mps):
        if project_root is not None and player_id:
            eff_fm = face_mode if face_mode is not None else (os.environ.get("OVERTURBO_FACE_MODE") or "stylized")
            if has_rendered_action_sprite(
                project_root,
                club,
                kit,
                player_id,
                "jog",
                view=view,
                face_mode=eff_fm,
            ):
                return "jog"
            return "fast_run"
        return "jog"
    return str(low_speed_action or "jockey_defend")


def audit_player_action_library(
    club: str,
    kit: str,
    player_id: str,
    role: Optional[str] = None,
    cameras: Optional[List[str]] = None,
    project_root: Optional[Path | str] = None,
    force: bool = False,
    face_mode: Optional[str] = None,
    strict_kit: bool = False,
) -> Dict[str, Any]:
    """
    Audits the completeness and freshness of pre-rendered actions for a given player.
    Supports Dual-Cache isolation (`photo` -> assets/actions, `stylized` -> assets/actions_stylized).
    Checks:
      - All required actions for the player's role (outfield: 31 + 7 front_cam_celebrations = 38, gk: 22)
      - WebP/PNG frame completeness from frame_start to frame_end for each required camera
        (respecting per-action `get_action_views()`, e.g. `CAM_front` only for `front_cam_celebrations`)
      - Metadata freshness (face_mode, face_archetype, boot_color, face_texture, face_sha256, hair_type, frame boundaries, kit_id)
      - When `strict_kit=True`: never falls back to another kit directory (`home`/`away`/etc.)
        and marks cached actions as stale (`kit_mismatch`) if `cache_metadata.json` records a conflicting `kit_id`.
    Returns:
      Dict with status counts ('ready', 'missing', 'stale') and exact frames to render.
    """
    from config.path_resolver import normalize_face_mode, resolve_actions_output_dir
    from engine.blender_core.appearance_config import (
        normalize_archetype_id,
        resolve_stylized_face_asset,
    )

    root = _resolve_project_root(project_root)
    eff_face_mode = normalize_face_mode(face_mode)
    manifest = load_action_library_manifest(root / "config" / "engine" / "action_library.json")

    # Load player config preferring SSOT leagues/**/<club>/configs/players/<player_id>.json
    players_dir = root / "config" / "players"
    player_cfg: Dict[str, Any] = {}
    player_file: Optional[Path] = None
    if club:
        ssot_matches = list(root.glob(f"leagues/**/{club}/configs/players/{player_id}.json"))
        if ssot_matches:
            player_file = ssot_matches[0]
    if player_file is None or not player_file.is_file():
        cand = players_dir / club / f"{player_id}.json"
        if cand.is_file():
            player_file = cand
        else:
            matches = list(players_dir.rglob(f"{player_id}.json"))
            if matches:
                player_file = matches[0]

    if player_file is not None and player_file.is_file():
        with player_file.open("r", encoding="utf-8-sig") as f:
            player_cfg = json.load(f)

    # Determine role
    if role and role not in ("auto", ""):
        eff_role = normalize_role(role)
    else:
        p_role = player_cfg.get("role")
        p_pos = player_cfg.get("position")
        p_kit = player_cfg.get("kit_id", "")
        if p_role:
            eff_role = normalize_role(p_role)
        elif p_pos and str(p_pos).lower() in ("gk", "tw", "goalkeeper", "keeper"):
            eff_role = "gk"
        elif str(p_kit).startswith("gk"):
            eff_role = "gk"
        else:
            eff_role = "outfield"
    eff_club = club or player_cfg.get("club_id", "unknown_club")
    eff_kit = kit or player_cfg.get("kit_id", "home")
    
    # Auto-kit for GK
    if eff_role == "gk" and eff_kit in ("home", "default"):
        eff_kit = "gk_home"
    elif eff_role == "gk" and eff_kit == "away":
        eff_kit = "gk_away"

    # Cameras
    if not cameras:
        cameras = manifest.get("default_cameras", ["CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right"])

    # Required actions for role (outfield: 31 8-view + 7 CAM_front celebrations = 38; gk: 22)
    required_actions = list(get_actions_for_role(eff_role, manifest=manifest))
    if eff_role == "outfield":
        for fc_act in get_front_cam_celebrations(manifest=manifest, project_root=root):
            if fc_act not in required_actions:
                required_actions.append(fc_act)

    # Player texture, appearance & hair signatures
    face_archetype = normalize_archetype_id(player_cfg.get("face_archetype"))
    boot_color = str(player_cfg.get("boot_color") or "").strip().lower()
    face_texture = (
        player_cfg.get("face_texture")
        or player_cfg.get("face_texture_path")
        or player_cfg.get("playerhead_png")
        or player_cfg.get("face_png")
    )
    face_mtime: Optional[float] = None
    face_sha256: str = ""
    if eff_face_mode == "stylized" and face_archetype:
        stylized_p, _ = resolve_stylized_face_asset(face_archetype, project_root=root)
        if stylized_p is not None and stylized_p.is_file():
            try:
                face_texture = str(stylized_p.relative_to(root)).replace("\\", "/")
            except ValueError:
                face_texture = f"assets/face_archetypes/cropped/{stylized_p.name}"
            face_mtime = stylized_p.stat().st_mtime
            face_sha256 = compute_face_sha256(stylized_p)
    if not face_sha256 and face_texture:
        face_candidates = [
            root / str(face_texture),
            root / "assets" / str(face_texture),
        ]
        for fc in face_candidates:
            if fc.is_file():
                face_mtime = fc.stat().st_mtime
                face_sha256 = compute_face_sha256(fc)
                break

    hair_type = player_cfg.get("hair_type")
    if not hair_type and isinstance(player_cfg.get("hair"), dict):
        hair_type = player_cfg["hair"].get("type")

    # Base action assets folder (Dual-Cache isolated by face_mode)
    actions_root_dir = resolve_actions_output_dir(root, face_mode=eff_face_mode)
    base_actions_dir = actions_root_dir / eff_club / eff_kit / player_id
    if not strict_kit and not base_actions_dir.is_dir():
        # If no folder exists for eff_kit, check if another kit directory exists for this player
        club_dir = actions_root_dir / eff_club
        if club_dir.is_dir():
            for alt_kit in ("away", "home", "gk_away", "gk_home", "gk", "third"):
                alt_dir = club_dir / alt_kit / player_id
                if alt_dir.is_dir() and any(alt_dir.iterdir()):
                    base_actions_dir = alt_dir
                    eff_kit = alt_kit
                    break

    ready_actions: List[str] = []
    missing_actions: List[str] = []
    stale_actions: List[str] = []
    action_details: Dict[str, Any] = {}
    audit_warnings: List[str] = []

    total_frames_required = 0
    total_frames_ready = 0
    total_frames_to_render = 0

    for act_id in required_actions:
        try:
            f_start, f_end = get_action_render_trim(act_id, project_root=root)
        except Exception:
            f_start, f_end = 1, 1

        act_allowed_views = get_action_views(act_id, manifest=manifest, project_root=root)
        if act_allowed_views:
            act_cameras = [c for c in cameras if c in act_allowed_views] or list(act_allowed_views)
        else:
            act_cameras = list(cameras)

        frames_per_cam = max(1, f_end - f_start + 1)
        expected_act_frames = frames_per_cam * len(act_cameras)
        total_frames_required += expected_act_frames

        act_dir = base_actions_dir / act_id
        if not act_dir.is_dir():
            missing_actions.append(act_id)
            total_frames_to_render += expected_act_frames
            action_details[act_id] = {
                "status": "missing",
                "frame_start": f_start,
                "frame_end": f_end,
                "frames_per_camera": frames_per_cam,
                "expected_total_frames": expected_act_frames,
                "frames_ready": 0,
                "frames_to_render": expected_act_frames,
                "ready_cameras": [],
                "missing_cameras": list(act_cameras),
                "reason": "action directory does not exist",
            }
            continue

        # Check metadata freshness
        metadata_file = act_dir / "cache_metadata.json"
        is_stale = False
        stale_reason = ""
        kit_id_warning: Optional[str] = None
        cached_meta: Dict[str, Any] = {}
        if metadata_file.is_file():
            try:
                with metadata_file.open("r", encoding="utf-8-sig") as f:
                    cached_meta = json.load(f)
            except Exception:
                cached_meta = {}
        if not cached_meta:
            for cam in act_cameras:
                cam_meta_file = act_dir / cam / "cache_metadata.json"
                if cam_meta_file.is_file():
                    try:
                        with cam_meta_file.open("r", encoding="utf-8-sig") as f:
                            cached_meta = json.load(f)
                        if cached_meta:
                            break
                    except Exception:
                        cached_meta = {}

        if not force and cached_meta:
            cached_kit = str(cached_meta.get("kit_id") or "").strip().lower()
            if cached_kit:
                if cached_kit != str(eff_kit).strip().lower():
                    is_stale = True
                    stale_reason = f"kit_mismatch ({cached_meta.get('kit_id')} != {eff_kit})"
            elif strict_kit:
                kit_id_warning = f"legacy cache_metadata.json missing kit_id for {act_id}"
                audit_warnings.append(kit_id_warning)
            # Check face texture and portable face_sha256 (with backward-compatible face_mtime fallback)
            if not is_stale and face_texture and cached_meta.get("face_texture") != face_texture:
                is_stale = True
                stale_reason = f"face_texture changed ({cached_meta.get('face_texture')} != {face_texture})"
            elif not is_stale:
                cached_sha = str(cached_meta.get("face_sha256") or "").strip()
                if cached_sha and face_sha256:
                    if cached_sha != face_sha256:
                        is_stale = True
                        stale_reason = f"face_sha256 changed ({cached_sha} != {face_sha256})"
                elif face_mtime is not None and cached_meta.get("face_mtime") is not None:
                    # Legacy fallback ONLY when cache_metadata.json predates face_sha256
                    if abs(float(cached_meta["face_mtime"]) - face_mtime) > 1.0:
                        is_stale = True
                        stale_reason = "face_mtime changed"
            if not is_stale and hair_type and cached_meta.get("hair_type") and cached_meta.get("hair_type") != hair_type:
                is_stale = True
                stale_reason = f"hair_type changed ({cached_meta.get('hair_type')} != {hair_type})"
            if not is_stale and eff_face_mode == "stylized" and face_archetype and cached_meta.get("face_archetype") not in (None, face_archetype):
                is_stale = True
                stale_reason = f"face_archetype changed ({cached_meta.get('face_archetype')} != {face_archetype})"
            if not is_stale and boot_color and cached_meta.get("boot_color") is not None and cached_meta.get("boot_color") != boot_color:
                is_stale = True
                stale_reason = f"boot_color changed ({cached_meta.get('boot_color')} != {boot_color})"
            if not is_stale and cached_meta.get("frame_start") is not None and cached_meta["frame_start"] != f_start:
                is_stale = True
                stale_reason = f"frame_start trim changed ({cached_meta['frame_start']} != {f_start})"
            if not is_stale and cached_meta.get("frame_end") is not None and cached_meta["frame_end"] != f_end:
                is_stale = True
                stale_reason = f"frame_end trim changed ({cached_meta['frame_end']} != {f_end})"
        elif force:
            is_stale = True
            stale_reason = "force re-render enabled"

        # Check frames across required cameras
        ready_cams: List[str] = []
        missing_cams: List[str] = []
        act_ready_frames = 0

        for cam in act_cameras:
            cam_dir = act_dir / cam
            if not cam_dir.is_dir():
                missing_cams.append(cam)
                continue

            # Verify every frame in trim range (accepts either WebP or PNG) via fast scandir
            try:
                entries = {e.name: e.stat().st_size for e in os.scandir(cam_dir)}
            except OSError:
                missing_cams.append(cam)
                continue

            cam_frames_ok = True
            for fn in range(f_start, f_end + 1):
                webp_name = f"{fn:04d}.webp"
                png_name = f"{fn:04d}.png"
                if not (entries.get(webp_name, 0) >= 32 or entries.get(png_name, 0) >= 100):
                    cam_frames_ok = False
                    break

            if cam_frames_ok:
                ready_cams.append(cam)
                act_ready_frames += frames_per_cam
            else:
                missing_cams.append(cam)

        if is_stale:
            stale_actions.append(act_id)
            frames_to_render_for_act = expected_act_frames
            status = "stale"
        elif len(ready_cams) == len(act_cameras):
            ready_actions.append(act_id)
            frames_to_render_for_act = 0
            status = "ready"
        elif len(ready_cams) == 0:
            missing_actions.append(act_id)
            frames_to_render_for_act = expected_act_frames
            status = "missing"
        else:
            # Partial coverage: classified as missing remaining cameras
            missing_actions.append(act_id)
            frames_to_render_for_act = len(missing_cams) * frames_per_cam
            status = "missing"

        total_frames_ready += act_ready_frames
        total_frames_to_render += frames_to_render_for_act

        detail_entry: Dict[str, Any] = {
            "status": status,
            "frame_start": f_start,
            "frame_end": f_end,
            "frames_per_camera": frames_per_cam,
            "expected_total_frames": expected_act_frames,
            "frames_ready": act_ready_frames,
            "frames_to_render": frames_to_render_for_act,
            "ready_cameras": ready_cams,
            "missing_cameras": missing_cams,
            "reason": stale_reason if is_stale else ("ok" if status == "ready" else "incomplete frames"),
        }
        if kit_id_warning:
            detail_entry["kit_id_warning"] = kit_id_warning
        action_details[act_id] = detail_entry

    return {
        "player_id": player_id,
        "club_id": eff_club,
        "kit_id": eff_kit,
        "role": eff_role,
        "strict_kit": bool(strict_kit),
        "total_actions": len(required_actions),
        "ready_actions_count": len(ready_actions),
        "missing_actions_count": len(missing_actions),
        "stale_actions_count": len(stale_actions),
        "ready_actions": ready_actions,
        "missing_actions": missing_actions,
        "stale_actions": stale_actions,
        "to_render_actions": missing_actions + stale_actions,
        "total_frames_required": total_frames_required,
        "total_frames_ready": total_frames_ready,
        "total_frames_to_render": total_frames_to_render,
        "action_details": action_details,
        "warnings": audit_warnings,
    }


def audit_all_players(project_root: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    """Runs completeness audit for all players found in leagues/ and config/players/."""
    root = _resolve_project_root(project_root)
    results: List[Dict[str, Any]] = []
    seen_players = set()

    player_files: List[Path] = []
    # 1. Prioritize leagues/**/configs/players/*.json
    leagues_dir = root / "leagues"
    if leagues_dir.exists():
        player_files.extend(sorted(leagues_dir.rglob("configs/players/*.json")))

    # 2. Fallback / supplement with config/players/
    players_dir = root / "config" / "players"
    if players_dir.exists():
        player_files.extend(sorted(players_dir.rglob("*.json")))

    for p in player_files:
        try:
            with p.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
            pid = data.get("player_id") or p.stem
            if pid in seen_players:
                continue
            seen_players.add(pid)
            club = data.get("club_id") or (p.parent.parent.parent.name if "leagues" in p.parts else p.parent.name)
            kit = data.get("kit_id") or "home"
            role = data.get("role") or "outfield"
            report = audit_player_action_library(
                club=club,
                kit=kit,
                player_id=pid,
                role=role,
                project_root=root,
            )
            results.append(report)
        except Exception as e:
            print(f"[WARN] Error auditing player file {p}: {e}")

    return results
