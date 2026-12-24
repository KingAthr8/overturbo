from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config.path_resolver import (
    load_paths_config,
    normalize_face_mode,
    remap_action_sprite_path_for_face_mode,
    resolve_actions_output_dir,
    resolve_paths,
)
from engine.blender_core.appearance_config import (
    get_boot_color_entry,
    get_face_archetype_entry,
    load_boot_colors,
    load_face_archetypes,
    normalize_archetype_id,
    resolve_stylized_face_asset,
    save_face_archetypes,
)
from engine.blender_core.apply_face import apply_boot_color
from engine.pipeline.core.action_library import (
    audit_player_action_library,
    clear_rendered_action_cache,
    has_rendered_action_sprite,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. SSOT Configs: boot_colors.json & face_archetypes.json
# ---------------------------------------------------------------------------

def test_boot_colors_ssot_has_exact_8_colors_with_eevee_pbr_values():
    data = load_boot_colors(project_root=REPO_ROOT)
    colors = data.get("colors", [])
    assert len(colors) == 8, f"Expected exact 8 boot colors, got {len(colors)}"

    ids = [c["id"] for c in colors]
    assert len(set(ids)) == 8
    for c in colors:
        assert re.fullmatch(r"[a-z0-9_]+", c["id"]), f"Non-lowercase Linux-unsafe boot ID: {c['id']}"
        assert c["label"]
        assert re.fullmatch(r"#[0-9A-Fa-f]{6}", c["hex"])
        lin = c["rgb_linear"]
        assert isinstance(lin, list) and len(lin) == 3
        assert all(0.0 <= float(v) <= 1.0 for v in lin)
        assert 0.0 <= float(c["roughness"]) <= 1.0
        assert 0.0 <= float(c["metallic"]) <= 1.0

    volt = get_boot_color_entry("neon_volt", project_root=REPO_ROOT)
    assert volt is not None and volt["hex"] == "#CCFF00"
    gold = get_boot_color_entry("metallic_gold", project_root=REPO_ROOT)
    assert gold is not None and float(gold["metallic"]) >= 0.7


def test_face_archetypes_ssot_schema_and_relative_only_asset_resolution(tmp_path: Path):
    data = load_face_archetypes(project_root=REPO_ROOT)
    assert data["schema_version"] == "1.0"
    assert data["cropped_dir"] == "assets/face_archetypes/cropped"
    assert data["thumbs_dir"] == "assets/ui/face_thumbs"
    assert isinstance(data["archetypes"], dict)

    # Create a mock stylized archetype in isolated tmp workspace
    cropped_dir = tmp_path / "assets" / "face_archetypes" / "cropped"
    cropped_dir.mkdir(parents=True)
    img_file = cropped_dir / "arch_07.png"
    Image.new("RGBA", (64, 64), (200, 150, 120, 255)).save(img_file, "PNG")

    payload = {
        "schema_version": "1.0",
        "cropped_dir": "assets/face_archetypes/cropped",
        "thumbs_dir": "assets/ui/face_thumbs",
        "grid_path": "assets/ui/face_archetypes_grid.png",
        "archetypes": {
            "arch_07": {
                "id": "arch_07",
                "label": "Arch 07",
                "cropped_file": "arch_07.png",
                "thumb_file": "arch_07.png",
                "skin_hex": "#C89678",
                "skin_rgb_srgb": [200, 150, 120],
                "skin_rgb_linear": [0.5776, 0.3050, 0.1878],
            }
        },
    }
    cfg_path = save_face_archetypes(payload, project_root=tmp_path)
    raw_txt = cfg_path.read_text(encoding="utf-8")
    assert "C:" not in raw_txt and "\\" not in raw_txt

    resolved_p, entry = resolve_stylized_face_asset("ARCH_07", project_root=tmp_path)
    assert resolved_p == img_file
    assert entry is not None and entry["skin_hex"] == "#C89678"
    assert get_face_archetype_entry("arch_07", project_root=tmp_path)["id"] == "arch_07"
    assert normalize_archetype_id("none") == ""


# ---------------------------------------------------------------------------
# 2. Backward Compatibility: Legacy player.json without new fields
# ---------------------------------------------------------------------------

def test_backward_compatibility_for_legacy_player_json_without_appearance_fields(tmp_path: Path):
    legacy_player = {
        "player_id": "legacy_striker",
        "club_id": "demo_fc",
        "role": "outfield",
        "number": 9,
        "height_cm": 184,
        "face_texture": "leagues/bundesliga/demo_fc/assets/heads/legacy_striker.png",
        "skin": {"tint_hex": "#D8B29C"},
        "hair": {"type": "short_1", "tint_hex": "#1A1A1A"},
        "shoes": {"tint_hex": "#000000"},
    }
    # Must return None cleanly when boot_color is absent
    assert apply_boot_color(legacy_player, project_root=REPO_ROOT) is None
    assert normalize_archetype_id(legacy_player.get("face_archetype")) == ""

    # Default face_mode resolves to 'stylized' -> assets/actions_stylized; explicit 'photo' -> assets/actions
    cfg = load_paths_config(REPO_ROOT / "config" / "paths_config.json")
    assert cfg["face_mode"] == "stylized"
    assert cfg["actions_output_dir"].endswith("/assets/actions_stylized")

    cfg_photo = load_paths_config(REPO_ROOT / "config" / "paths_config.json", face_mode="photo")
    assert cfg_photo["face_mode"] == "photo"
    assert cfg_photo["actions_output_dir"].endswith("/assets/actions")


# ---------------------------------------------------------------------------
# 3. Dual-Cache Isolation (photo vs stylized) + Linux POSIX Path Check
# ---------------------------------------------------------------------------

def test_dual_cache_path_separation_and_linux_posix_remapping(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("OVERTURBO_FACE_MODE", raising=False)
    assert normalize_face_mode(None) == "photo"
    assert normalize_face_mode("stylized") == "stylized"
    with pytest.raises(ValueError):
        normalize_face_mode("cartoon_invalid")

    base_cfg = {
        "project_root": str(tmp_path),
        "directories": {"assets_root": "assets", "actions_output_dir": "assets/actions"},
    }
    res_photo = resolve_paths(base_cfg, base_dir=tmp_path, face_mode="photo")
    res_stylized = resolve_paths(base_cfg, base_dir=tmp_path, face_mode="stylized")

    assert res_photo["actions_output_dir"].endswith("/assets/actions")
    assert res_stylized["actions_output_dir"].endswith("/assets/actions_stylized")
    assert res_photo["actions_output_dir"] != res_stylized["actions_output_dir"]
    assert resolve_actions_output_dir(res_photo, face_mode="stylized") == tmp_path / "assets" / "actions_stylized"
    assert resolve_actions_output_dir(res_stylized, face_mode="photo") == tmp_path / "assets" / "actions"

    # Linux/Colab POSIX path remapping (idempotent in both directions)
    linux_photo = "/content/overturbo/assets/actions/bayer_leverkusen/home/wirtz/idle/CAM_front/%04d.webp"
    linux_stylized = remap_action_sprite_path_for_face_mode(linux_photo, "stylized")
    assert linux_stylized == "/content/overturbo/assets/actions_stylized/bayer_leverkusen/home/wirtz/idle/CAM_front/%04d.webp"
    assert remap_action_sprite_path_for_face_mode(linux_stylized, "stylized") == linux_stylized
    assert remap_action_sprite_path_for_face_mode(linux_stylized, "photo") == linux_photo

    # Sprite lookup isolation on disk: photo sprite does NOT satisfy stylized lookup
    clear_rendered_action_cache()
    photo_cam = tmp_path / "assets" / "actions" / "bayer_leverkusen" / "home" / "wirtz" / "idle" / "CAM_front"
    photo_cam.mkdir(parents=True)
    (photo_cam / "0001.webp").write_bytes(b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 40)

    assert has_rendered_action_sprite(tmp_path, "bayer_leverkusen", "home", "wirtz", "idle", "CAM_front", face_mode="photo") is True
    assert has_rendered_action_sprite(tmp_path, "bayer_leverkusen", "home", "wirtz", "idle", "CAM_front", face_mode="stylized") is False

    # And vice versa: creating stylized sprite leaves photo untouched
    sty_cam = tmp_path / "assets" / "actions_stylized" / "bayer_leverkusen" / "home" / "wirtz" / "idle" / "CAM_front"
    sty_cam.mkdir(parents=True)
    (sty_cam / "0001.webp").write_bytes(b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 40)
    clear_rendered_action_cache()
    assert has_rendered_action_sprite(tmp_path, "bayer_leverkusen", "home", "wirtz", "idle", "CAM_front", face_mode="stylized") is True


def test_audit_player_action_library_dual_cache_isolation(tmp_path: Path):
    import shutil

    (tmp_path / "config" / "engine").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "config" / "engine" / "action_library.json", tmp_path / "config" / "engine" / "action_library.json")
    (tmp_path / "config" / "actions" / "base").mkdir(parents=True)
    (tmp_path / "config" / "actions" / "base" / "idle.json").write_text(
        json.dumps({"action_id": "idle", "timing": {"frame_start": 1, "frame_end": 1, "fps": 30}}),
        encoding="utf-8",
    )

    p_dir = tmp_path / "leagues" / "bundesliga" / "demo_fc" / "configs" / "players"
    p_dir.mkdir(parents=True)
    (p_dir / "wirtz.json").write_text(
        json.dumps({
            "player_id": "wirtz",
            "club_id": "demo_fc",
            "role": "outfield",
            "face_archetype": "arch_03",
            "boot_color": "neon_volt",
            "hair": {"type": "short_1", "tint_hex": "#2C1E18"},
        }),
        encoding="utf-8",
    )

    # Render only photo idle frame
    photo_act = tmp_path / "assets" / "actions" / "demo_fc" / "home" / "wirtz" / "idle"
    (photo_act / "CAM_front").mkdir(parents=True)
    (photo_act / "CAM_front" / "0001.webp").write_bytes(b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 40)
    (photo_act / "cache_metadata.json").write_text(
        json.dumps({"frame_start": 1, "frame_end": 1, "hair_type": "short_1", "boot_color": "neon_volt"}),
        encoding="utf-8",
    )

    audit_photo = audit_player_action_library("demo_fc", "home", "wirtz", cameras=["CAM_front"], project_root=tmp_path, face_mode="photo")
    audit_sty = audit_player_action_library("demo_fc", "home", "wirtz", cameras=["CAM_front"], project_root=tmp_path, face_mode="stylized")

    assert "idle" in audit_photo["ready_actions"]
    assert "idle" in audit_sty["missing_actions"]


# ---------------------------------------------------------------------------
# 4. Appearance-Picker Save Endpoint (short IDs only, existing fields intact)
# ---------------------------------------------------------------------------

def test_appearance_picker_saves_short_ids_only_and_preserves_existing_fields(tmp_path: Path):
    from tools.hair_picker.server import get_boot_colors_data, get_face_archetypes_data, update_player_appearance

    # Mirror boot_colors.json into isolated workspace
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "boot_colors.json").write_text(
        (REPO_ROOT / "config" / "boot_colors.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    original = {
        "player_id": "wirtz",
        "player_ident": "wirtz",
        "club_id": "bayer_leverkusen",
        "role": "outfield",
        "number": 10,
        "height_cm": 177,
        "preferred_foot": "right",
        "face_texture": "leagues/bundesliga/bayer_leverkusen/assets/heads/wirtz.png",
        "skin": {"tint_hex": "#E0B99D"},
        "hair": {"type": "short_2", "tint_hex": "#4A3525"},
        "custom_extra_tag": "keep_me_intact",
    }

    p_ssot = tmp_path / "leagues" / "bundesliga" / "bayer_leverkusen" / "configs" / "players" / "wirtz.json"
    p_legacy = tmp_path / "config" / "players" / "bayer_leverkusen" / "wirtz.json"
    for p in (p_ssot, p_legacy):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(original, indent=2), encoding="utf-8")

    # Verify catalog endpoints data helpers
    boots = get_boot_colors_data(project_root=tmp_path)
    assert len(boots["colors"]) == 8
    empty_faces = get_face_archetypes_data(project_root=tmp_path)
    assert empty_faces["items"] == []

    # Save face_archetype + boot_color (short IDs only)
    res = update_player_appearance(
        club_id="bayer_leverkusen",
        player_id="wirtz",
        face_archetype="arch_07",
        boot_color="neon_volt",
        project_root=tmp_path,
    )
    assert res["status"] == "ok"
    assert res["face_archetype"] == "arch_07"
    assert res["boot_color"] == "neon_volt"
    assert len(res["updated_files"]) == 2

    for p in (p_ssot, p_legacy):
        saved = json.loads(p.read_text(encoding="utf-8"))
        assert saved["face_archetype"] == "arch_07"
        assert saved["boot_color"] == "neon_volt"
        # All existing fields preserved untouched
        assert saved["height_cm"] == 177
        assert saved["number"] == 10
        assert saved["custom_extra_tag"] == "keep_me_intact"
        assert saved["hair"] == {"type": "short_2", "tint_hex": "#4A3525"}
        assert saved["skin"] == {"tint_hex": "#E0B99D"}

    # Invalid boot color rejected cleanly
    with pytest.raises(ValueError):
        update_player_appearance(
            club_id="bayer_leverkusen",
            player_id="wirtz",
            boot_color="invalid_neon_zebra",
            project_root=tmp_path,
        )

    # Clearing face_archetype removes key cleanly ("Keins / Fallback")
    res_clear = update_player_appearance(
        club_id="bayer_leverkusen",
        player_id="wirtz",
        face_archetype="",
        project_root=tmp_path,
    )
    assert res_clear["face_archetype"] == ""
    assert "face_archetype" not in json.loads(p_ssot.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 5. Archetype Pool Cropper: Robust Skin Sampling & Failure Diagnostics
# ---------------------------------------------------------------------------

def test_stylized_skin_tone_sampling_rejects_specular_highlights_and_shadows():
    from engine.scripts.team_cropper import sample_stylized_skin_tone

    # Synthetic 1024x1024 face texture: base skin (210, 165, 135) with harsh white specular & black shadow bands
    img = np.full((1024, 1024, 3), (210, 165, 135), dtype=np.uint8)
    img[550:570, 380:460] = (255, 255, 255)  # specular highlight
    img[620:635, 580:650] = (10, 10, 10)     # harsh shadow

    skin_hex, srgb, lin = sample_stylized_skin_tone(img)
    assert skin_hex == "#D2A587"
    assert srgb == [210, 165, 135]
    assert len(lin) == 3 and all(0.0 < v < 1.0 for v in lin)


def test_archetypes_cropper_reports_failed_detection_explicitly_without_silent_skip(tmp_path: Path, monkeypatch):
    from engine.scripts import team_cropper as tc

    raw_dir = tmp_path / "assets" / "face_archetypes" / "raw"
    raw_dir.mkdir(parents=True)
    # Blank solid image where no face can be detected
    Image.new("RGB", (512, 512), (40, 40, 40)).save(raw_dir / "arch_99.png", "PNG")

    # Stub detectors to return no face deterministically & fast
    monkeypatch.setattr(
        "engine.blender_core.face_uv_warper.align_face_elastic_to_uv",
        lambda img, **kw: (np.zeros((1024, 1024, 3), dtype=np.uint8), {"detector": "none"}),
    )

    class _DummyDet:
        def detect_faces(self, _img):
            return []

    monkeypatch.setattr(tc, "get_detector", lambda: _DummyDet())

    report = tc.run_archetypes_cropper(raw_dir, min_confidence=0.2, force=True, project_root=tmp_path)
    assert report["processed"] == 0
    assert len(report["failed"]) == 1
    assert report["failed"][0]["arch_id"] == "arch_99"
    assert "no_face_detected" in report["failed"][0]["reason"]


def test_archetypes_cropper_filters_out_grid_files_and_prunes_ghost_entries(tmp_path: Path, monkeypatch):
    from engine.scripts import team_cropper as tc

    raw_dir = tmp_path / "assets" / "face_archetypes" / "raw"
    raw_dir.mkdir(parents=True)
    Image.new("RGB", (256, 256), (120, 120, 120)).save(raw_dir / "archetypes_grid.png", "PNG")
    Image.new("RGB", (256, 256), (120, 120, 120)).save(raw_dir / "random_note.jpg", "JPEG")

    # Seed a stale ghost entry in config/face_archetypes.json
    save_face_archetypes(
        {
            "schema_version": "1.0",
            "cropped_dir": "assets/face_archetypes/cropped",
            "thumbs_dir": "assets/ui/face_thumbs",
            "grid_path": "assets/ui/face_archetypes_grid.png",
            "archetypes": {"archetypes_grid": {"id": "archetypes_grid", "cropped_file": "archetypes_grid.png"}},
        },
        project_root=tmp_path,
    )

    report = tc.run_archetypes_cropper(raw_dir, min_confidence=0.25, force=True, project_root=tmp_path)
    assert report["processed"] == 0
    assert report["failed"] == []
    cleaned = load_face_archetypes(project_root=tmp_path)
    assert "archetypes_grid" not in cleaned["archetypes"]


def test_picker_returns_raw_and_crop_urls_and_resolves_both_player_photo_layouts(tmp_path: Path):
    from tools.hair_picker.server import find_raw_portrait, get_face_archetypes_data

    # 1. Face archetype raw + cropped + thumb URLs
    (tmp_path / "assets" / "face_archetypes" / "raw").mkdir(parents=True)
    (tmp_path / "assets" / "face_archetypes" / "cropped").mkdir(parents=True)
    (tmp_path / "assets" / "ui" / "face_thumbs").mkdir(parents=True)
    Image.new("RGB", (64, 64), (180, 140, 120)).save(tmp_path / "assets" / "face_archetypes" / "raw" / "arch_01.jpg", "JPEG")
    Image.new("RGBA", (64, 64), (180, 140, 120, 255)).save(tmp_path / "assets" / "face_archetypes" / "cropped" / "arch_01.png", "PNG")
    Image.new("RGBA", (64, 64), (180, 140, 120, 255)).save(tmp_path / "assets" / "ui" / "face_thumbs" / "arch_01.png", "PNG")
    save_face_archetypes(
        {
            "schema_version": "1.0",
            "cropped_dir": "assets/face_archetypes/cropped",
            "thumbs_dir": "assets/ui/face_thumbs",
            "grid_path": "assets/ui/face_archetypes_grid.png",
            "archetypes": {
                "arch_01": {
                    "id": "arch_01",
                    "label": "Arch 01",
                    "cropped_file": "arch_01.png",
                    "thumb_file": "arch_01.png",
                    "skin_hex": "#B48C78",
                }
            },
        },
        project_root=tmp_path,
    )

    face_data = get_face_archetypes_data(project_root=tmp_path)
    assert len(face_data["items"]) == 1
    item = face_data["items"][0]
    assert item["raw_url"] == "/assets/face_archetypes/raw/arch_01.jpg"
    assert item["raw_exists"] is True
    assert item["thumb_url"] == "/assets/ui/face_thumbs/arch_01.png"
    assert item["cropped_url"] == "/assets/face_archetypes/cropped/arch_01.png"

    # 2. Real player photos: both assets/<player>.jpg AND assets/raw/<player>.jpg
    direct_p = tmp_path / "leagues" / "bundesliga" / "bayer_leverkusen" / "assets" / "andrich.jpg"
    raw_p = tmp_path / "leagues" / "bundesliga" / "bayer_leverkusen" / "assets" / "raw" / "wirtz.jpg"
    direct_p.parent.mkdir(parents=True, exist_ok=True)
    raw_p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (10, 20, 30)).save(direct_p, "JPEG")
    Image.new("RGB", (32, 32), (40, 50, 60)).save(raw_p, "JPEG")

    assert find_raw_portrait("bayer_leverkusen", "andrich", project_root=tmp_path) == "leagues/bundesliga/bayer_leverkusen/assets/andrich.jpg"
    assert find_raw_portrait("bayer_leverkusen", "wirtz", project_root=tmp_path) == "leagues/bundesliga/bayer_leverkusen/assets/raw/wirtz.jpg"
    assert find_raw_portrait("bayer_leverkusen", "nonexistent", project_root=tmp_path) is None


# ---------------------------------------------------------------------------
# 6. Beard Detection & Procedural MAT_skin Beard/Sideburn Bridge
# ---------------------------------------------------------------------------

def test_beard_detection_distinguishes_bearded_and_clean_shaven_archetypes():
    import numpy as np
    from engine.blender_core.face_uv_warper import detect_beard_in_aligned_face

    # Clean-shaven synthetic 1024x1024 face (uniform warm skin + subtle smooth jaw shadow)
    clean = np.full((1024, 1024, 4), (210, 165, 138, 255), dtype=np.uint8)
    clean[720:840, 380:660, :3] = (176, 132, 106)  # smooth warm skin shadow (low gradient)
    res_clean = detect_beard_in_aligned_face(clean)
    assert res_clean["has_beard"] is False
    assert res_clean["beard_hex"] is None

    # Bearded synthetic 1024x1024 face (dark textured jaw beard with fine hair strokes)
    bearded = clean.copy()
    rng = np.random.default_rng(7)
    beard_patch = rng.integers(18, 62, size=(120, 290, 3), dtype=np.uint8)
    bearded[695:815, 375:665, :3] = beard_patch
    res_beard = detect_beard_in_aligned_face(bearded)
    assert res_beard["has_beard"] is True
    assert isinstance(res_beard["beard_hex"], str) and res_beard["beard_hex"].startswith("#")
    assert res_beard["beard_density"] >= 0.45


def test_procedural_beard_bridge_protects_ears_mask_and_disables_cleanly():
    import numpy as np
    from engine.blender_core.hair_polish import compute_beard_bridge_weights_np

    pts = np.array(
        [
            [0.00, -0.05, 1.30],   # 0: torso -> 0.0
            [0.142, 0.00, 1.81],   # 1: left ear -> ~0.0
            [-0.142, 0.01, 1.82],  # 2: right ear -> ~0.0
            [0.00, -0.17, 1.86],   # 3: brow/forehead -> 0.0
            [0.108, -0.068, 1.77], # 4: sideburn in front of ear -> > 0.25
            [0.105, -0.085, 1.72], # 5: lateral jawline -> > 0.35
            [0.090, -0.115, 1.71], # 6: mask vertex (protected) -> 0.0
        ],
        dtype=np.float64,
    )

    # Disabled for clean-shaven players
    w_off = compute_beard_bridge_weights_np(pts, has_beard=False, beard_density=1.0, mask_vert_indices=[6])
    assert float(np.max(w_off)) == 0.0

    # Active for bearded players
    w_on = compute_beard_bridge_weights_np(pts, has_beard=True, beard_density=0.95, mask_vert_indices=[6])
    assert w_on[0] == 0.0
    assert w_on[1] < 0.05 and w_on[2] < 0.05
    assert w_on[3] == 0.0
    assert w_on[4] > 0.25, f"Sideburn bridge too weak: {w_on[4]:.3f}"
    assert w_on[5] > 0.35, f"Jawline bridge too weak: {w_on[5]:.3f}"
    assert w_on[6] == 0.0


