#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # Project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))         # engine/
from config.path_resolver import load_paths_config, normalize_face_mode
from engine.pipeline.core.action_library import assert_renderable_action
from engine.pipeline.core.action_playback import resolve_source_action
from pipeline.core.common import require, resolve_action_path


def resolve_ssot_player_cfg_path(
    project_root: Path,
    players_dir: Path,
    player_id: str,
    club_id: str = "",
) -> Path:
    """
    Resolves player JSON preferring SSOT `leagues/**/<club_id>/configs/players/<player_id>.json`
    before falling back to legacy `config/players/`.
    """
    pid = str(player_id or "").strip()
    cid = str(club_id or "").strip()
    leagues_dir = project_root / "leagues"
    if leagues_dir.is_dir():
        if cid:
            exact = sorted(leagues_dir.glob(f"*/{cid}/configs/players/{pid}.json"))
            if exact:
                return exact[0]
        any_league = sorted(leagues_dir.glob(f"*/*/configs/players/{pid}.json"))
        if any_league:
            return any_league[0]

    if cid:
        cand_club = players_dir / cid / f"{pid}.json"
        if cand_club.is_file():
            return cand_club
    direct = players_dir / f"{pid}.json"
    if direct.is_file():
        return direct
    matches = sorted(players_dir.glob(f"**/{pid}.json"))
    if matches:
        return matches[0]
    return direct


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def require(d: Dict[str, Any], key: str, ctx: str) -> Any:
    if key not in d:
        raise KeyError(f"Missing key '{key}' in {ctx}")
    return d[key]


def extract_actions(entity: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Gibt die Actions der Entity aus der Timeline zurueck.
    Die Timeline hat bereits alle Playbook-Befehle in ein sauberes 'actions'-Array uebersetzt.
    """
    if "actions" in entity:
        acts = entity["actions"]
        if not isinstance(acts, list) or not acts:
            raise ValueError("timeline.entity.actions must be a non-empty list")
        return acts

    raise KeyError("Entity must contain an 'actions' array")


def build_render_out_name(entity: Dict[str, Any], action_step: Dict[str, Any]) -> str:
    """
    Stable render name without timeline timing/route info.
    Resolves reverse/playback aliases to their underlying `source_action` so
    alias actions (e.g. bind_run_to_idle -> bind_idle_to_run) never produce
    separate render jobs or sprite directories.
    """
    player_id = require(entity, "player_id", "timeline.entity")
    raw_action_id = require(action_step, "action_id", "timeline.sequence")
    source_action_id = resolve_source_action(raw_action_id)
    return f"{player_id}_{source_action_id}"


def build_action_job(
    entity: Dict[str, Any],
    action_step: Dict[str, Any],
    player_cfg: Dict[str, Any],
    action_cfg: Dict[str, Any],
    timeline_id: str,
    sequence_index: int,
    entities: List[Dict[str, Any]],
    face_mode: str | None = None,
) -> Dict[str, Any]:
    """
    Builds a SLIM action render job.

    Action jobs are render jobs only.
    They should NOT contain route / timing / placement / scene-space logic.
    """
    job = {}

    player_id = require(entity, "player_id", "timeline.entity")
    entity_id = require(entity, "entity_id", "timeline.entity")
    raw_action_id = require(action_step, "action_id", "timeline.sequence")
    action_id = resolve_source_action(raw_action_id)

    club_id = entity.get("club_id") or require(player_cfg, "club_id", "player config")
    kit_id = entity.get("kit_id") or require(player_cfg, "kit_id", "player config")

    out_name = build_render_out_name(entity, action_step)
    blender_action = action_cfg.get("blender_action") or action_id

    job["job_type"] = "action"
    job["player_id"] = player_id
    job["club_id"] = club_id
    job["kit_id"] = kit_id
    job["action_id"] = action_id
    job["out_name"] = out_name
    job["key"] = "action"
    job["action_name"] = blender_action
    job["face_mode"] = normalize_face_mode(face_mode)

    # NEU: Sammle exakt die Kameras, die dieser Spieler für diese Action (inkl. Reverse-Aliase!) wirklich braucht!
    needed_views = set()
    for ent in entities:
        if ent.get("player_id") == player_id:
            ent_view = ent.get("view")
            for act in ent.get("actions", []):
                if resolve_source_action(act.get("action_id") or "") == action_id:
                    v = act.get("view") or ent_view
                    if v:
                        needed_views.add(v)
    
    job["views"] = sorted(list(needed_views))

    # references / bookkeeping
    job["timeline_id"] = timeline_id
    job["sequence_index"] = sequence_index
    job["entity_id"] = entity_id

    return job


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", required=True, help="Path to timeline json")
    ap.add_argument("--paths", required=True, help="Path to paths_config.json")
    ap.add_argument("--out_dir", required=True, help="Directory for generated action jobs")
    ap.add_argument("--face-mode", choices=["photo", "stylized"], default=None, help="Gesichts- & Dual-Cache-Modus")
    args = ap.parse_args()

    timeline_path = Path(args.timeline)
    paths_path = Path(args.paths)
    out_dir = Path(args.out_dir)

    timeline = load_json(timeline_path)

    # SSOT: resolve slim config
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from config.path_resolver import load_paths_config
    paths_cfg = load_paths_config(paths_path, face_mode=args.face_mode)
    eff_face_mode = normalize_face_mode(args.face_mode or paths_cfg.get("face_mode"))

    project_root = Path(paths_cfg.get("project_root") or Path(__file__).resolve().parents[2])
    players_dir = Path(require(paths_cfg, "players_dir", "paths_config"))
    actions_dir = Path(require(paths_cfg, "actions_dir", "paths_config"))

    timeline_id = require(timeline, "timeline_id", "timeline")
    entities = require(timeline, "entities", "timeline")
    if not isinstance(entities, list) or not entities:
        raise ValueError("timeline.entities must be a non-empty list")

    written: List[Path] = []

    for entity in entities:
        entity_type = require(entity, "entity_type", "timeline.entity")
        if entity_type != "player":
            continue

        player_id = require(entity, "player_id", "timeline.entity")
        entity_club_id = str(entity.get("club_id") or "").strip()
        player_cfg_path = resolve_ssot_player_cfg_path(
            project_root=project_root,
            players_dir=players_dir,
            player_id=player_id,
            club_id=entity_club_id,
        )
        
        if player_cfg_path.exists():
            player_cfg = load_json(player_cfg_path)
        else:
            print(f"WARN: Player config not found for '{player_id}'. Verwende Dummy-Config.")
            player_cfg = {
                "player_id": player_id,
                "club_id": entity.get("club_id") or "unknown_club",
                "kit_id": entity.get("kit_id") or "home",
                "height_cm": 180,
                "skin": {"tint_hex": "#FFFFFF"},
                "hair": {"type": "hair01", "tint_hex": "#1A1A1A"}
            }

        actions = extract_actions(entity)

        for idx, action_step in enumerate(actions):
            raw_action_id = require(action_step, "action_id", "timeline.sequence")
            action_id = resolve_source_action(raw_action_id)
            assert_renderable_action(action_id, project_root=project_root, actions_dir=actions_dir)
            action_cfg_path = resolve_action_path(actions_dir, action_id)
            if not action_cfg_path.exists():
                raise FileNotFoundError(f"Action config not found: {action_id}.json in {actions_dir} or subdirectories")
            action_cfg = load_json(action_cfg_path)

            action_job = build_action_job(
                entity=entity,
                action_step=action_step,
                player_cfg=player_cfg,
                action_cfg=action_cfg,
                timeline_id=timeline_id,
                sequence_index=idx,
                entities=entities,
                face_mode=eff_face_mode,
            )

            out_path = out_dir / f"{action_job['out_name']}.json"
            save_json(out_path, action_job)
            if out_path not in written:
                written.append(out_path)

    print("[OK] wrote action jobs:")
    for p in written:
        print(f"  - {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())