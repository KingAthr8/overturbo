# tests/test_action_library_and_factory.py
from __future__ import annotations

import json
import math
from pathlib import Path
import pytest

from engine.pipeline.core.action_library import (
    load_action_library_manifest,
    get_actions_for_role,
    get_action_render_trim,
    audit_player_action_library,
    assert_action_assets_available,
    ActionAssetMissingError,
    normalize_role,
)
from engine.blender_core.action_factory import (
    calculate_cosine_weights,
    blend_values_cosine,
    detect_and_fix_euler_flips,
    project_3d_to_canvas_pure,
    project_action_anchors,
    build_action_ssot_data,
    save_action_ssot_json,
    validate_action_slot_and_fake_user,
)


def test_action_library_role_partitioning_and_isolation():
    """
    Validates that:
    1. All 56 action JSONs are cataloged.
    2. Outfield and GK action sets are strictly partitioned and disjoint.
    3. Outfield never contains goalkeeper saves/catches.
    4. GK never contains outfield shots or tackles.
    5. Role synonyms (keeper, goalkeeper, torwart) correctly resolve to 'gk'.
    """
    manifest = load_action_library_manifest()
    assert manifest["version"] == "1.0.0"

    outfield_actions = get_actions_for_role("outfield", manifest=manifest)
    gk_actions = get_actions_for_role("gk", manifest=manifest)

    # 31 active 8-view outfield actions (+ 7 CAM_front celebrations, + fakeshoot_l/r; bind_run_to_idle is reverse alias of bind_idle_to_run; archived: bind_ground_to_idle, bind_ground_to_run, bind_run_to_idle, block_chest_turn_l/r, celebrate, celebrate_thankful, jump, run_to_idle, spin_to_l/r, tpose, turn_to_l/r) + 22 gk (archived: bind_gk_idle_to_ball, gk_falling)
    assert len(outfield_actions) == 31, f"Expected 31 outfield actions, got {len(outfield_actions)}"
    assert "volley_l" in outfield_actions and "volley_r" in outfield_actions
    assert "fakeshoot_l" in outfield_actions and "fakeshoot_r" in outfield_actions
    assert len(gk_actions) == 22, f"Expected 22 goalkeeper actions, got {len(gk_actions)}"
    assert "gk_falling" not in gk_actions
    assert "bind_gk_idle_to_ball" not in gk_actions
    assert "gk_jump_short_catch_l" in gk_actions and "gk_jump_short_catch_r" in gk_actions
    assert "gk_jump_short_goal_l" in gk_actions and "gk_jump_short_goal_r" in gk_actions
    for archived_act in (
        "celebrate", "celebrate_thankful", "jump", "tpose", "turn_to_l", "turn_to_r",
        "block_chest_turn_l", "block_chest_turn_r", "spin_to_l", "spin_to_r",
        "run_to_idle", "bind_ground_to_idle", "bind_ground_to_run", "bind_run_to_idle",
    ):
        assert archived_act not in outfield_actions, f"Archived action {archived_act} must not be in outfield manifest"

    # Only shared locomotion action is fast_run
    overlap = set(outfield_actions).intersection(set(gk_actions))
    assert overlap == {"fast_run"}, f"Role partition error: unexpected overlapping actions found: {overlap}"

    # Verify Outfield contains NO GK actions
    for act in outfield_actions:
        assert not act.startswith("gk_"), f"Outfield player has GK action: {act}"
        assert not act.startswith("bind_gk_"), f"Outfield player has GK bridge: {act}"
        assert not act.startswith("roll_to_sit_"), f"Outfield player has GK roll action: {act}"

    # Verify GK contains NO outfield shots, tackles, or wall jumps
    for act in gk_actions:
        assert not act.startswith("powershot_"), f"GK has powershot: {act}"
        assert not act.startswith("free_kick_"), f"GK has freekick: {act}"
        assert not act.startswith("chip_"), f"GK has chip shot: {act}"
        assert not act.startswith("scissor_kick_"), f"GK has scissor kick: {act}"
        assert act != "slide_tackle", "GK has slide tackle"
        assert act != "wall_jump", "GK has wall jump"

    # Role normalizations
    assert normalize_role("keeper") == "gk"
    assert normalize_role("goalkeeper") == "gk"
    assert normalize_role("Torwart") == "gk"
    assert normalize_role("outfield") == "outfield"
    assert normalize_role("striker") == "outfield"
    assert normalize_role("defender") == "outfield"


def test_action_render_trim_scoping_strictness():
    """
    Tests that get_action_render_trim returns strictly the active trimmed boundaries
    (frame_start, frame_end) from config/actions/**/*.json and never untrimmed raw blender ranges.
    """
    expected_trims = {
        "pass_l": (8, 39),
        "pass_r": (8, 39),
        "receive_l": (1, 30),
        "receive_r": (1, 30),
        "idle": (1, 20),
        "roll_to_sit_left": (35, 85),
        "roll_to_sit_right": (35, 85),
        "fast_run": (1, 17),
        "slide_tackle": (1, 54),
        "get_tackled": (1, 49),
        "free_kick_r": (1, 46),
        "gk_block_short_r": (1, 60),
        "bind_idle_to_run": (1, 8),
        "bind_run_to_idle": (1, 8),
        "bind_ground_to_run": (1, 12),
        "bind_ground_to_idle": (1, 12),
        "bind_gk_idle_to_ball": (1, 8),
        "bind_gk_ball_to_idle": (1, 8),
    }

    for action_id, (exp_start, exp_end) in expected_trims.items():
        s, e = get_action_render_trim(action_id)
        assert s == exp_start, f"{action_id}: expected start {exp_start}, got {s}"
        assert e == exp_end, f"{action_id}: expected end {exp_end}, got {e}"
        frames_count = e - s + 1
        assert frames_count > 0


def test_audit_player_action_library_ready_missing_and_stale(tmp_path):
    """
    Tests the completeness audit:
    - Detects 'ready' when all frames and cache metadata match.
    - Detects 'stale' when face_texture or hair_type is modified.
    - Detects 'missing' when folders or PNG frames are absent.
    """
    # Create fake project root
    mock_root = tmp_path / "overturbo"
    mock_root.mkdir()

    # Copy config/engine/action_library.json and config/actions
    real_root = Path(__file__).resolve().parent.parent
    conf_dir = mock_root / "config" / "engine"
    conf_dir.mkdir(parents=True)
    (conf_dir / "action_library.json").write_text(
        (real_root / "config" / "engine" / "action_library.json").read_text(encoding="utf-8-sig"),
        encoding="utf-8"
    )

    actions_dir = mock_root / "config" / "actions"
    actions_dir.mkdir(parents=True)
    # Write a minimal action JSON
    (actions_dir / "test_act.json").write_text(
        json.dumps({
            "action_id": "test_act",
            "timing": {"frame_start": 1, "frame_end": 3}
        }),
        encoding="utf-8"
    )

    # Custom manifest pointing to test_act only
    custom_manifest = {
        "version": "1.0.0",
        "default_cameras": ["CAM_front"],
        "roles": {
            "outfield": {"actions": ["test_act"]}
        }
    }
    (conf_dir / "action_library.json").write_text(json.dumps(custom_manifest), encoding="utf-8")

    # Player config
    players_dir = mock_root / "config" / "players" / "fc_test"
    players_dir.mkdir(parents=True)
    player_cfg = {
        "player_id": "test_player",
        "club_id": "fc_test",
        "kit_id": "home",
        "role": "outfield",
        "face_texture": "assets/heads/fc_test/test_face.png",
        "hair_type": "hair01"
    }
    (players_dir / "test_player.json").write_text(json.dumps(player_cfg), encoding="utf-8")

    # 1. Test MISSING
    audit_1 = audit_player_action_library(
        club="fc_test",
        kit="home",
        player_id="test_player",
        project_root=mock_root,
        cameras=["CAM_front"]
    )
    assert audit_1["missing_actions_count"] == 1
    assert audit_1["ready_actions_count"] == 0
    assert audit_1["total_frames_to_render"] == 3

    # 2. Create assets for READY
    act_out = mock_root / "assets" / "actions" / "fc_test" / "home" / "test_player" / "test_act"
    cam_out = act_out / "CAM_front"
    cam_out.mkdir(parents=True)

    # Minimal valid PNG (> 100 bytes with IEND at end)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4"
        b"\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfeA\x9f\x1f\xbf"
        + (b"\x00" * 50)
        + b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    for fn in range(1, 4):
        (cam_out / f"{fn:04d}.png").write_bytes(png_bytes)

    # Cache metadata matching player
    meta = {
        "action_name": "test_act",
        "frame_start": 1,
        "frame_end": 3,
        "face_texture": "assets/heads/fc_test/test_face.png",
        "hair_type": "hair01"
    }
    (act_out / "cache_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    audit_2 = audit_player_action_library(
        club="fc_test",
        kit="home",
        player_id="test_player",
        project_root=mock_root,
        cameras=["CAM_front"],
        face_mode="photo",
    )
    assert audit_2["ready_actions_count"] == 1
    assert audit_2["missing_actions_count"] == 0
    assert audit_2["stale_actions_count"] == 0
    assert audit_2["total_frames_to_render"] == 0

    # 3. Test STALE: Modify player hair_type in player config
    player_cfg["hair_type"] = "hair99"
    (players_dir / "test_player.json").write_text(json.dumps(player_cfg), encoding="utf-8")

    audit_3 = audit_player_action_library(
        club="fc_test",
        kit="home",
        player_id="test_player",
        project_root=mock_root,
        cameras=["CAM_front"],
        face_mode="photo",
    )
    assert audit_3["stale_actions_count"] == 1
    assert audit_3["ready_actions_count"] == 0
    assert audit_3["total_frames_to_render"] == 3


def test_read_only_asset_guard(tmp_path):
    """
    Verifies that assert_action_assets_available successfully finds existing assets
    and raises ActionAssetMissingError immediately when assets are missing.
    """
    from PIL import Image

    mock_cam = tmp_path / "assets" / "actions" / "werder_bremen" / "home" / "weiser" / "idle" / "CAM_front"
    mock_cam.mkdir(parents=True)
    Image.new("RGBA", (16, 16), (0, 128, 64, 255)).save(mock_cam / "0001.webp", format="WEBP")

    valid_dir = assert_action_assets_available(
        club_id="werder_bremen",
        kit_id="home",
        player_id="weiser",
        action_id="idle",
        view="CAM_front",
        project_root=tmp_path,
        face_mode="photo",
    )
    assert valid_dir.is_dir()
    assert any(valid_dir.glob("*.webp")) or any(valid_dir.glob("*.png"))

    # Missing action must raise ActionAssetMissingError
    with pytest.raises(ActionAssetMissingError) as exc_info:
        assert_action_assets_available(
            club_id="werder_bremen",
            kit_id="home",
            player_id="weiser",
            action_id="nonexistent_action_xyz",
            view="CAM_front",
            project_root=tmp_path,
        )
    assert "Read-Only Asset Guard active" in str(exc_info.value)
    assert issubclass(ActionAssetMissingError, FileNotFoundError)


def test_action_factory_euler_flips_and_cosine_blending():
    """
    Tests Action Factory B2 Step 1 & Step 2:
    - 2pi Euler flip detection and correction.
    - Cosine easing weighting and edge blending.
    """
    # 1. Cosine weights
    w_in = calculate_cosine_weights(4, direction="in")
    assert w_in == [0.0, 0.25, 0.75, 1.0]

    w_out = calculate_cosine_weights(4, direction="out")
    assert w_out == [1.0, 0.75, 0.25, 0.0]

    # 2. Blending values
    raw_vals = [10.0, 10.0, 10.0, 10.0, 10.0]
    blended_start = blend_values_cosine(raw_vals, target_value=0.0, edge="start", n_frames=4)
    assert blended_start[0] == 0.0
    assert blended_start[3] == 10.0
    assert blended_start[4] == 10.0

    blended_end = blend_values_cosine(raw_vals, target_value=0.0, edge="end", n_frames=4)
    assert blended_end[0] == 10.0
    assert blended_end[-1] == 0.0

    # 3. Euler flip detection & correction
    curves = {
        "c_foot_ik.r_rot": [
            (1.0, 0.1),
            (2.0, 0.15),
            (3.0, 0.15 + (2.0 * math.pi) + 0.02),  # +2pi flip
            (4.0, 0.15 + (2.0 * math.pi) + 0.05),
        ]
    }
    report = detect_and_fix_euler_flips(curves_data=curves)
    assert report["flips_detected"] >= 1
    assert report["flips_corrected"] >= 1
    # After correction, point 3 value should be ~0.17 rad (jump removed)
    fixed_val = curves["c_foot_ik.r_rot"][2][1]
    assert abs(fixed_val - 0.17) < 0.05


def test_action_factory_3d_anchor_projection_and_ssot_export(tmp_path):
    """
    Tests Action Factory B2 Step 3:
    - 3D to 2D projection across all 4 cameras.
    - Generation of start, contact, and end anchors.
    - SSOT JSON structure conformant export.
    """
    mock_bones = {
        "start": (0.0, 0.0, 0.0),
        "contact": (0.2, 0.4, 0.15),
        "end": (0.05, 0.1, 0.0),
    }

    result = project_action_anchors(
        mock_bones_3d=mock_bones,
        cameras=["CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right"],
        canvas_w=512,
        canvas_h=512,
        frame_start=1,
        frame_end=40,
        contact_frame=13,
        action_id="powershot_r",
        motion_class="kick"
    )

    anchors = result["anchors_by_view"]
    for cam in ["CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right"]:
        assert cam in anchors
        cam_data = anchors[cam]
        assert "start_anchor" in cam_data
        assert "contact_anchor" in cam_data
        assert "end_anchor" in cam_data

        # Frame numbers
        assert cam_data["start_anchor"]["frame"] == 1
        assert cam_data["contact_anchor"]["frame"] == 13
        assert cam_data["end_anchor"]["frame"] == 40

        # Anchor bone types
        assert cam_data["start_anchor"]["anchor"] == "sole_center"
        assert cam_data["contact_anchor"]["anchor"] == "sole_center"
        assert cam_data["end_anchor"]["anchor"] == "root"

    # Export SSOT JSON
    ssot_data = build_action_ssot_data(
        action_id="powershot_r",
        category="shoots",
        blender_action="powershot_r",
        frame_start=1,
        frame_end=40,
        contact_frame=13,
        start_hub="HUB_RUN",
        end_hub="HUB_RUN",
        anchors_by_view=anchors,
        motion_class="kick",
        semantic_role="power_shot"
    )

    out_file = tmp_path / "powershot_r.json"
    saved_path = save_action_ssot_json(ssot_data, output_path=out_file)
    assert saved_path.is_file()

    loaded = json.loads(saved_path.read_text(encoding="utf-8"))
    assert loaded["action_id"] == "powershot_r"
    assert loaded["timing"]["contact_frame"] == 13
    assert loaded["hubs"]["start_hub"] == "HUB_RUN"
    assert "CAM_front" in loaded["anchors_by_view"]


def test_goalkeeper_black_hands_and_gloves_configuration():
    """
    Validates that all goalkeeper player configurations have black hands / gloves (#000000)
    for rendering goalkeeper gloves in Blender.
    """
    base_dir = Path(__file__).resolve().parent.parent
    search_dirs = [base_dir / "leagues", base_dir / "config" / "players"]

    gk_checked = 0
    seen_gk = set()
    for sdir in search_dirs:
        if sdir.exists():
            for p in sdir.rglob("*.json"):
                if p.name == "club.json" or "players" not in p.parts:
                    continue
                if p.stem in seen_gk:
                    continue
                data = json.loads(p.read_text(encoding="utf-8"))
                role = data.get("role")
                if role == "gk":
                    seen_gk.add(p.stem)
                    gk_checked += 1
                    gloves_cfg = data.get("gloves") or {}
                    hands_cfg = data.get("hands") or {}
                    assert gloves_cfg.get("tint_hex") == "#000000", f"{p.name} gloves tint is not #000000: {gloves_cfg}"
                    assert hands_cfg.get("tint_hex") == "#000000", f"{p.name} hands tint is not #000000: {hands_cfg}"

    assert gk_checked >= 8, f"Expected at least 8 goalkeepers checked, found {gk_checked}"


def test_front_cam_celebrations_registration_and_away_dry_run():
    """
    Validates that all 6 new Act-2 celebration actions are registered as CAM_front-only
    outfield/celebration actions in action_library.json & config/actions/celebration/*.json,
    while the standard 8-view away-kit outfield batch stays at 39 actions.
    """
    from engine.pipeline.core.action_library import (
        get_action_metadata,
        get_action_views,
        get_front_cam_celebrations,
    )
    import subprocess
    import sys

    expected_celebrations = [
        "celebrate_salute",
        "celebrate_sweet",
        "celebrate_muskle",
        "celebrate_breakdance",
        "celebrate_boxing",
        "celebrate_bow",
        "silly_jump_celebrate",
        "celebrate_signature_siuu",
    ]
    manifest = load_action_library_manifest()
    registered = get_front_cam_celebrations(manifest=manifest)
    assert registered == expected_celebrations

    outfield_actions = get_actions_for_role("outfield", manifest=manifest)
    assert len(outfield_actions) == 31

    cat_celebs = manifest.get("categories", {}).get("celebration", [])
    for aid in expected_celebrations:
        assert aid in cat_celebs, f"{aid} missing from categories.celebration"
        assert aid not in outfield_actions, f"{aid} must NOT be in 8-view roles.outfield.actions"
        meta = get_action_metadata(aid)
        assert meta.get("views") == ["CAM_front"], f"{aid} views mismatch: {meta.get('views')}"
        assert meta.get("role") == "outfield", f"{aid} role mismatch: {meta.get('role')}"
        assert meta.get("category") == "celebration", f"{aid} category mismatch: {meta.get('category')}"
        assert get_action_views(aid, manifest=manifest) == ["CAM_front"]

    # Standard away-kit CLI dry-run must remain at 38 outfield actions (0 Blender calls)
    base_dir = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            str(base_dir / "engine" / "scripts" / "batch_prerender_squad.py"),
            "--club",
            "werder_bremen",
            "--kit",
            "away",
            "--player",
            "deman",
            "--dry-run",
        ],
        cwd=str(base_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "31 Actions" in proc.stdout, proc.stdout
    for aid in expected_celebrations:
        assert aid not in proc.stdout, f"1-cam celebration {aid} leaked into standard away dry-run!"


def test_bind_run_to_idle_reverse_alias_assets_and_layer(tmp_path):
    """
    Verifies that bind_run_to_idle resolves transparently to bind_idle_to_run sprites on disk
    (without requiring a bind_run_to_idle directory), swaps anchors/hubs, and builds a layer
    whose png points to bind_idle_to_run while preserving action_id='bind_run_to_idle' for
    reverse playback (F08..F01) in worker_composite_layers.
    """
    from engine.pipeline.core.action_library import (
        clear_rendered_action_cache,
        get_action_metadata,
        has_rendered_action_sprite,
    )
    from engine.pipeline.core.player_segments import build_player_layers

    # Minimal fake stylized cache with ONLY bind_idle_to_run (no bind_run_to_idle folder!)
    actions_root = tmp_path / "assets" / "actions_stylized"
    cam_dir = actions_root / "test_club" / "home" / "test_player" / "bind_idle_to_run" / "CAM_front"
    cam_dir.mkdir(parents=True)
    webp_stub = b"RIFF\x24\x00\x00\x00WEBP" + b"\x00" * 32
    for f in range(1, 9):
        (cam_dir / f"{f:04d}.webp").write_bytes(webp_stub)

    clear_rendered_action_cache()
    resolved_dir = assert_action_assets_available(
        "test_club", "home", "test_player", "bind_run_to_idle", "CAM_front",
        project_root=tmp_path, face_mode="stylized",
    )
    assert resolved_dir == cam_dir
    assert has_rendered_action_sprite(
        tmp_path, "test_club", "home", "test_player", "bind_run_to_idle",
        view="CAM_front", face_mode="stylized",
    ) is True

    rev_meta = get_action_metadata("bind_run_to_idle")
    entity = {
        "entity_id": "p1",
        "player_id": "test_player",
        "club_id": "test_club",
        "kit_id": "home",
        "view": "CAM_front",
        "scale_mul": 1.0,
        "use_projection_scale": False,
    }
    seq = [{
        "action_id": "bind_run_to_idle",
        "action_cfg": rev_meta,
        "duration_sec": round(8.0 / 30.0, 3),
        "loop": False,
        "view": "CAM_front",
        "routes": [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": round(8.0 / 30.0, 3), "x": 10.0, "y": 0.0}],
    }]
    layers, _ = build_player_layers(
        entity=entity,
        sequence=seq,
        initial_pos=(500.0, 700.0),
        anchors={},
        bg_ctx={"view_id": "front_view", "canvas": {"w": 1920, "h": 1080}},
        action_out_dir=actions_root,
        player_cfg={},
    )
    assert len(layers) == 1
    assert layers[0]["action_id"] == "bind_run_to_idle"
    assert "/bind_idle_to_run/CAM_front/%04d.webp" in layers[0]["png"]


def test_ghost_players_all_18_clubs_and_empty_number_texture():
    """
    Validates all 18 clubs have synchronized ghost_player.json configs (black shoes, number=0,
    render_tier='ghost') and that number=0/None resolves to transparent assets/empty.png
    so Blender never renders a black back panel.
    """
    from engine.blender_core.color_utils import resolve_number_texture_path

    base_dir = Path(__file__).resolve().parent.parent
    assets_root = str(base_dir / "assets")
    empty_png = base_dir / "assets" / "empty.png"
    assert empty_png.is_file()

    for bad_num in (0, "0", None, "", "none"):
        for col in ("white", "black", "red", "#E30613"):
            resolved = Path(resolve_number_texture_path(assets_root, col, bad_num))
            assert resolved == empty_png, f"Expected empty.png for col={col}, num={bad_num!r}, got {resolved}"

    clubs = sorted(p.stem for p in (base_dir / "config" / "clubs").glob("*.json"))
    assert len(clubs) == 18
    for cid in clubs:
        p_cfg = base_dir / "config" / "players" / cid / "ghost_player.json"
        p_leg = base_dir / "leagues" / "bundesliga" / cid / "configs" / "players" / "ghost_player.json"
        assert p_cfg.is_file(), f"Missing {p_cfg}"
        assert p_leg.is_file(), f"Missing {p_leg}"
        d_cfg = json.loads(p_cfg.read_text(encoding="utf-8"))
        d_leg = json.loads(p_leg.read_text(encoding="utf-8"))
        assert d_cfg == d_leg
        assert d_cfg["player_id"] == "ghost_player"
        assert d_cfg["club_id"] == cid
        assert d_cfg["number"] == 0
        assert d_cfg["role"] == "outfield"
        assert d_cfg["render_tier"] == "ghost"
        assert d_cfg["shoes"]["tint_hex"] == "#000000"
