"""
Offline verification tests for the Action / Video Render Pipeline SSOT & Stylized Dual-Cache parity.
Ensures:
  - SSOT `leagues/<league>/<club>/configs/{club.json,players/*.json}` overrides legacy `config/`.
  - `timeline_to_action.py` stamps `face_mode` and resolves SSOT player configs.
  - `player_segments._png_pattern` strictly isolates `assets/actions_stylized` from `assets/actions`.
  - `ambient_actors._get_ready_outfield_players` selects real Core-15 SSOT club players on fresh caches.
  - `render_playbook_video.py` batches per-(club, kit, player) jobs with `views_by_action` and validates
    `config/examples/bayer_leverkusen_stylized_demo.json` end-to-end in dry-run mode.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ENGINE_DIR = PROJECT_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


def test_load_dir_map_prefers_leagues_ssot_over_legacy(tmp_path: Path):
    """SSOT leagues/bundesliga/bayer_leverkusen player & club configs must override stale legacy config/ copies."""
    from engine.commands.command_utils import load_dir_map

    # Write a stale legacy copy for schick with outdated archetype & hair
    legacy_players = tmp_path / "players"
    legacy_players.mkdir(parents=True)
    (legacy_players / "schick.json").write_text(
        json.dumps(
            {
                "player_id": "schick",
                "club_id": "bayer_leverkusen",
                "face_archetype": "arch_01",
                "boot_color": "stale_boot",
                "hair": {"type": "bald", "tint_hex": "#000000"},
            }
        ),
        encoding="utf-8",
    )

    players_map = load_dir_map(str(legacy_players), "player_id")
    schick = players_map["schick"]
    assert schick["face_archetype"] == "arch_09"
    assert schick["boot_color"] == "pure_white"
    assert schick["hair"]["type"] == "quiff_3"
    assert schick["body_type"] == "stocky"

    legacy_clubs = tmp_path / "clubs"
    legacy_clubs.mkdir(parents=True)
    (legacy_clubs / "bayer_leverkusen.json").write_text(
        json.dumps({"club_id": "bayer_leverkusen", "display_name": "STALE CLUB", "captain": "nobody"}),
        encoding="utf-8",
    )
    clubs_map = load_dir_map(str(legacy_clubs), "club_id")
    b04 = clubs_map["bayer_leverkusen"]
    assert b04["display_name"] == "Bayer 04 Leverkusen"
    assert b04["captain"] == "andrich"


def test_player_segments_isolates_actions_stylized_from_photo_cache(tmp_path: Path):
    """When face_mode=stylized (`actions_stylized`), _png_pattern MUST NOT silently fall back to photo `assets/actions`."""
    from engine.pipeline.core.player_segments import _png_pattern

    photo_cam = tmp_path / "assets" / "actions" / "bayer_leverkusen" / "home" / "schick" / "idle" / "CAM_front"
    photo_cam.mkdir(parents=True)
    (photo_cam / "0001.webp").write_bytes(b"RIFF0000WEBP")

    stylized_root = tmp_path / "assets" / "actions_stylized"
    stylized_root.mkdir(parents=True)

    # Without stylized sprite on disk, must point into actions_stylized (never into assets/actions!)
    pat_missing = _png_pattern(stylized_root, "schick", "idle", "CAM_front", club_id="bayer_leverkusen", kit_id="home")
    assert "/actions_stylized/" in pat_missing
    assert "/assets/actions/" not in pat_missing

    # Once stylized WebP exists, must return %04d.webp inside actions_stylized
    sty_cam = stylized_root / "bayer_leverkusen" / "home" / "schick" / "idle" / "CAM_front"
    sty_cam.mkdir(parents=True)
    (sty_cam / "0001.webp").write_bytes(b"RIFF0000WEBP")
    pat_ready = _png_pattern(stylized_root, "schick", "idle", "CAM_front", club_id="bayer_leverkusen", kit_id="home")
    assert pat_ready.endswith("/actions_stylized/bayer_leverkusen/home/schick/idle/CAM_front/%04d.webp")


def test_timeline_to_action_ssot_and_face_mode():
    """timeline_to_action resolves SSOT player JSON and stamps face_mode into generated action jobs."""
    from engine.pipeline.timeline_to_action import build_action_job, resolve_ssot_player_cfg_path

    resolved = resolve_ssot_player_cfg_path(
        PROJECT_ROOT, PROJECT_ROOT / "config" / "players", "andrich", club_id="bayer_leverkusen"
    )
    assert resolved.is_file()
    assert "leagues" in resolved.parts
    assert "bayer_leverkusen" in resolved.parts

    entity = {
        "entity_id": "player_wall_0",
        "entity_type": "player",
        "player_id": "andrich",
        "club_id": "bayer_leverkusen",
        "kit_id": "away",
        "actions": [{"action_id": "wall_jump", "view": "CAM_front"}],
    }
    job = build_action_job(
        entity=entity,
        action_step={"action_id": "wall_jump", "view": "CAM_front"},
        player_cfg=json.loads(resolved.read_text(encoding="utf-8-sig")),
        action_cfg={"blender_action": "wall_jump"},
        timeline_id="tl_test",
        sequence_index=0,
        entities=[entity],
        face_mode="stylized",
    )
    assert job["face_mode"] == "stylized"
    assert job["club_id"] == "bayer_leverkusen"
    assert job["kit_id"] == "away"
    assert job["views"] == ["CAM_front"]


def test_ambient_actors_uses_ssot_core15_on_fresh_stylized_cache(monkeypatch: pytest.MonkeyPatch):
    """On a fresh stylized cache with zero pre-rendered sprites, ambient_actors must pick real bayer_leverkusen Core-15 players."""
    from engine.pipeline.resolvers.ambient_actors import _get_ready_outfield_players

    monkeypatch.setenv("OVERTURBO_FACE_MODE", "stylized")
    pool = _get_ready_outfield_players("bayer_leverkusen", "home", PROJECT_ROOT, role="defender")
    assert len(pool) >= 6
    pids = [pid for pid, cid, _ in pool if cid == "bayer_leverkusen"]
    assert "quansah" in pids
    assert "tapsoba" in pids
    assert "bade" in pids
    assert "flekken" not in pids  # GK must never be selected as outfield ambient actor


def test_club_badge_and_colors_resolve_from_ssot():
    """Stylized badge + SSOT stadium colors + closeup palette resolve cleanly for bayer_leverkusen."""
    from engine.pipeline.core.common import resolve_club_logo_path
    from engine.pipeline.core.celebration_closeup import resolve_club_palette
    from engine.worker_composite_layers import resolve_club_stadium_colors

    logo = resolve_club_logo_path(PROJECT_ROOT / "assets", "bayer_leverkusen", badge_mode="stylized")
    assert logo is not None and logo.is_file()
    assert logo.as_posix().endswith("assets/badges/stylized/bayer_leverkusen.png")

    pal = resolve_club_palette("bayer_leverkusen", PROJECT_ROOT)
    assert pal["display_name"] == "Bayer 04 Leverkusen"
    assert pal["short_code"] == "B04"
    assert pal["primary_hex"].upper() == "#E32221"

    slug, prim, sec = resolve_club_stadium_colors("bayer_leverkusen", {"project_root": str(PROJECT_ROOT)})
    assert slug == "bayer_leverkusen"
    assert prim == (227, 34, 33)
    assert sec == (0, 0, 0)


def test_group_action_jobs_and_leverkusen_demo_dry_run():
    """End-to-end dry-run of config/examples/bayer_leverkusen_stylized_demo.json produces stylized jobs for all 4 requested actors."""
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.timeline_to_composite import generate_composite_job
    from engine.scripts.render_playbook_video import group_action_jobs_by_player
    from config.path_resolver import load_paths_config

    demo_path = PROJECT_ROOT / "config" / "examples" / "bayer_leverkusen_stylized_demo.json"
    assert demo_path.is_file()
    playbook = json.loads(demo_path.read_text(encoding="utf-8-sig"))

    timeline = generate_timeline_from_playbook(playbook)
    entity_players = {e.get("player_id") for e in timeline.get("entities", [])}
    for required_pid in ("schick", "tillman", "andrich", "flekken"):
        assert required_pid in entity_players, f"Expected '{required_pid}' in demo timeline entities: {entity_players}"

    # Verify batch grouping combines per-action jobs into 1 batch per (club, kit, player)
    raw_jobs = [
        {"club_id": "bayer_leverkusen", "kit_id": "home", "player_id": "schick", "action_id": "idle", "views": ["CAM_back"]},
        {"club_id": "bayer_leverkusen", "kit_id": "home", "player_id": "schick", "action_id": "raise_arms", "views": ["CAM_side_left"]},
        {"club_id": "bayer_leverkusen", "kit_id": "away", "player_id": "andrich", "action_id": "wall_jump", "views": ["CAM_front"]},
    ]
    batches = group_action_jobs_by_player(raw_jobs, face_mode="stylized", badge_mode="stylized")
    assert len(batches) == 2
    schick_batch = next(b for b in batches if b["player_id"] == "schick")
    assert schick_batch["face_mode"] == "stylized"
    assert schick_batch["badge_mode"] == "stylized"
    assert schick_batch["action_ids"] == ["idle", "raise_arms"]
    assert schick_batch["views_by_action"] == {"idle": ["CAM_back"], "raise_arms": ["CAM_side_left"]}

    # Verify composite job uses actions_stylized & stylized badge
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json", face_mode="stylized")
    comp_job = generate_composite_job(timeline, paths_cfg)
    player_pngs = [
        str(layer.get("png") or "")
        for layer in comp_job.get("layers", [])
        if str(layer.get("entity_id") or "").startswith("player_")
    ]
    assert player_pngs
    assert all("/actions_stylized/" in p for p in player_pngs), f"Non-stylized sprite path found: {player_pngs}"
    assert any(
        "assets/badges/stylized/bayer_leverkusen.png" in str(layer.get("png") or "")
        for layer in comp_job.get("layers", [])
    )


def test_collect_input_jsons_skips_non_playbook_files_in_dir(tmp_path: Path):
    """Directory scan skips player/preview JSONs lacking 'playbook_type' instead of crashing."""
    from engine.scripts.render_playbook_video import _collect_input_jsons

    (tmp_path / "andrich.json").write_text(json.dumps({"player_id": "andrich", "club_id": "bayer_leverkusen"}), encoding="utf-8")
    (tmp_path / "demo_action.json").write_text(json.dumps({"playbook_type": "freekick", "out_name": "demo"}), encoding="utf-8")

    found = _collect_input_jsons(tmp_path)
    assert [p.name for p in found] == ["demo_action.json"]
