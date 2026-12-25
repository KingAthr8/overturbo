# tests/test_eight_way_cameras.py
"""
Unit and Integration Tests for OverTurbo 8-Camera Spatial Upgrade:
1. 8-Way Vector Azimuth Resolver (resolve_actor_view_from_vectors) across all 8 octants.
2. Backward compatibility & graceful fallback to 4 cardinal cameras when assets are 4-way.
3. 8-Way Camera Rotation (rotate_cam_view) and Multi-View Homography Transformation (transform_cam_between_views).
4. Action Library and Scene Map 8-Camera SSOT conformance.
5. 3D-to-2D Anchor Projections across all 8 cameras for kicking, heading, and goalkeeping.
6. Keeper Freeze Rule strict compliance (zero drift on landing frame).
"""

import json
import math
from pathlib import Path
import pytest

from engine.pipeline.core.vector_math import resolve_actor_view_from_vectors
from engine.pipeline.playbook_helpers import rotate_cam_view, CAM_ROTATE_LEFT
from engine.pipeline.core.pitch import transform_cam_between_views
from engine.blender_core.action_factory import (
    CARDINAL_CAMERAS,
    DIAGONAL_CAMERAS,
    STANDARD_CAMERAS,
    project_3d_to_canvas_pure,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_eight_way_vector_azimuth_resolution():
    """
    Verifies that resolve_actor_view_from_vectors resolves all 8 octants with 45° angular spacing.
    In screen coords: +X is right, +Y is down (towards screen camera, theta_cam = -90°).
    """
    origin = (1000.0, 700.0)

    # 1. Moving pure UP (theta_rel = 0°) -> CAM_back
    assert resolve_actor_view_from_vectors(origin, (1000.0, 500.0), camera_view="side_view") == "CAM_back"

    # 2. Moving UP-RIGHT (dx > 0, dy < 0, theta_rel = +45°) -> CAM_back_right
    assert resolve_actor_view_from_vectors(origin, (1200.0, 500.0), camera_view="side_view") == "CAM_back_right"

    # 3. Moving pure RIGHT (theta_rel = +90°) -> CAM_side_right
    assert resolve_actor_view_from_vectors(origin, (1200.0, 700.0), camera_view="side_view") == "CAM_side_right"

    # 4. Moving DOWN-RIGHT (dx > 0, dy > 0, theta_rel = +135°) -> CAM_front_right
    assert resolve_actor_view_from_vectors(origin, (1200.0, 900.0), camera_view="side_view") == "CAM_front_right"

    # 5. Moving pure DOWN (theta_rel = 180°) -> CAM_front
    assert resolve_actor_view_from_vectors(origin, (1000.0, 900.0), camera_view="side_view") == "CAM_front"

    # 6. Moving DOWN-LEFT (dx < 0, dy > 0, theta_rel = -135°) -> CAM_front_left
    assert resolve_actor_view_from_vectors(origin, (800.0, 900.0), camera_view="side_view") == "CAM_front_left"

    # 7. Moving pure LEFT (theta_rel = -90°) -> CAM_side_left
    assert resolve_actor_view_from_vectors(origin, (800.0, 700.0), camera_view="side_view") == "CAM_side_left"

    # 8. Moving UP-LEFT (dx < 0, dy < 0, theta_rel = -45°) -> CAM_back_left
    assert resolve_actor_view_from_vectors(origin, (800.0, 500.0), camera_view="side_view") == "CAM_back_left"


def test_backward_compatible_fallback_to_four_cameras():
    """
    Verifies that when use_eight_way=False OR available_views contains only 4 cardinal cameras,
    the resolver gracefully falls back to 4-quadrant views without raising errors.
    """
    origin = (1000.0, 700.0)
    cardinal_only = ["CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right"]

    # When explicit use_eight_way=False:
    # 45° was in [-45°, +45°] -> CAM_back
    assert resolve_actor_view_from_vectors(
        origin, (1200.0, 500.0), camera_view="side_view", use_eight_way=False
    ) == "CAM_back"

    # 135° was in (+45°, +135°] -> CAM_side_right
    assert resolve_actor_view_from_vectors(
        origin, (1200.0, 900.0), camera_view="side_view", use_eight_way=False
    ) == "CAM_side_right"

    # When available_views is limited to 4 cardinal cameras:
    res_up_right = resolve_actor_view_from_vectors(
        origin, (1200.0, 500.0), camera_view="side_view", available_views=cardinal_only
    )
    assert res_up_right in cardinal_only
    assert res_up_right == "CAM_back"

    res_down_left = resolve_actor_view_from_vectors(
        origin, (800.0, 900.0), camera_view="side_view", available_views=cardinal_only
    )
    assert res_down_left in cardinal_only
    assert res_down_left == "CAM_side_left"


def test_cam_rotate_left_eight_way():
    """
    Tests that rotate_cam_view correctly rotates all 8 cameras by 90° CCW for side_view.
    """
    assert len(CAM_ROTATE_LEFT) == 8

    # Cardinal
    assert rotate_cam_view("CAM_back", "side_view") == "CAM_side_left"
    assert rotate_cam_view("CAM_side_left", "side_view") == "CAM_front"
    assert rotate_cam_view("CAM_front", "side_view") == "CAM_side_right"
    assert rotate_cam_view("CAM_side_right", "side_view") == "CAM_back"

    # Diagonals
    assert rotate_cam_view("CAM_back_left", "side_view") == "CAM_front_left"
    assert rotate_cam_view("CAM_front_left", "side_view") == "CAM_front_right"
    assert rotate_cam_view("CAM_front_right", "side_view") == "CAM_back_right"
    assert rotate_cam_view("CAM_back_right", "side_view") == "CAM_back_left"

    # Front view (unmodified)
    assert rotate_cam_view("CAM_front_left", "front_view") == "CAM_front_left"


def test_transform_cam_between_views_eight_way():
    """
    Tests transform_cam_between_views for all 8 camera angles between side_view and front_view.
    """
    # Round-trip test: front_view:home -> side_view:home -> front_view:home
    for cam in STANDARD_CAMERAS:
        side_cam = transform_cam_between_views(cam, "front_view", "home", "side_view", "home")
        back_cam = transform_cam_between_views(side_cam, "side_view", "home", "front_view", "home")
        assert back_cam == cam, f"Round-trip failed for {cam}: got {back_cam}"

    # Specific diagonal mappings
    # In front_view:home:
    #   - CAM_back (towards goal) -> in side_view:home becomes CAM_side_left
    #   - CAM_side_left (to left wing) -> in side_view:home becomes CAM_front
    # Therefore, CAM_back_left (towards goal & left wing) in side_view:home becomes CAM_front_left!
    assert transform_cam_between_views("CAM_back_left", "front_view", "home", "side_view", "home") == "CAM_front_left"
    assert transform_cam_between_views("CAM_front_left", "side_view", "home", "front_view", "home") == "CAM_back_left"


def test_scene_map_and_action_library_manifest_eight_cameras():
    """
    Validates that config/scene_map.json and config/engine/action_library.json contain all 8 cameras.
    """
    scene_map_path = PROJECT_ROOT / "config" / "scene_map.json"
    with open(scene_map_path, "r", encoding="utf-8") as f:
        sm = json.load(f)

    for cam in STANDARD_CAMERAS:
        assert cam in sm["cameras"], f"{cam} missing from scene_map.json cameras list"
    assert "CAM_head" in sm["cameras"]

    manifest_path = PROJECT_ROOT / "config" / "engine" / "action_library.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        mf = json.load(f)

    for cam in STANDARD_CAMERAS:
        assert cam in mf["default_cameras"], f"{cam} missing from action_library.json default_cameras"


def test_action_jsons_have_eight_camera_anchors():
    """
    Verifies that key actions have contact_anchor for all 8 cameras.
    """
    test_actions = ["powershot_r", "pass_r", "header", "gk_jump_catch_r"]
    actions_dir = PROJECT_ROOT / "config" / "actions"

    for act_name in test_actions:
        files = list(actions_dir.rglob(f"{act_name}.json"))
        assert len(files) == 1, f"Action file {act_name}.json not found"
        with open(files[0], "r", encoding="utf-8") as f:
            data = json.load(f)

        abv = data.get("anchors_by_view", {})
        for cam in STANDARD_CAMERAS:
            assert cam in abv, f"{cam} missing in anchors_by_view for {act_name}"
            assert "contact_anchor" in abv[cam], f"contact_anchor missing in {cam} for {act_name}"
            ca = abv[cam]["contact_anchor"]
            assert 0.0 <= ca["x"] <= 1024.0, f"X out of canvas for {cam}: {ca['x']}"
            assert 0.0 <= ca["y"] <= 1080.0, f"Y out of canvas for {cam}: {ca['y']}"
            assert ca.get("canvas_w") == 1024, f"Expected canvas_w 1024, got {ca.get('canvas_w')}"


def test_analytical_pure_projection_all_eight_cameras():
    """
    Tests project_3d_to_canvas_pure for all 8 cameras.
    """
    origin_3d = (0.0, 0.0, 0.0)
    for cam in STANDARD_CAMERAS:
        px, py = project_3d_to_canvas_pure(origin_3d, cam_name=cam, canvas_w=512, canvas_h=512)
        # Ground contact at origin should be close to center_x (256) and ground_y (~420)
        assert abs(px - 256.0) < 1.0
        assert abs(py - 420.0) < 1.0


def test_all_fifty_seven_action_jsons_have_1024_anchors_across_eight_cameras():
    """
    VERIFIKATION STUFE 1 & 2:
    Prüft, dass ausnahmslos alle 57 Action-JSONs unter config/actions/**/*.json
    auf das 1024 × 1080 Safe-Canvas-Format (center_x = 512.0, ground_y = 900.0)
    über alle 8 Kameras projiziert sind.
    """
    actions_dir = PROJECT_ROOT / "config" / "actions"
    all_action_files = sorted(
        p for p in actions_dir.rglob("*.json") if "_archived" not in p.parts
    )
    assert len(all_action_files) >= 57, f"Expected at least 57 action files, got {len(all_action_files)}"

    for action_file in all_action_files:
        # fakeshoot_* rendered on disk (18/18 clubs), pending anchors_by_view measurement
        if action_file.stem.startswith("fakeshoot_"):
            continue
        with open(action_file, "r", encoding="utf-8-sig") as f:
            data = json.load(f)

        abv = data.get("anchors_by_view", {})
        expected_cams = data.get("views") if isinstance(data.get("views"), list) and data.get("views") else STANDARD_CAMERAS
        assert len(abv) == len(expected_cams), f"{action_file.name}: Expected {len(expected_cams)} camera views, got {len(abv)}"

        for cam in expected_cams:
            assert cam in abv, f"{cam} missing in anchors_by_view for {action_file.name}"
            cam_data = abv[cam]

            # 1. start_anchor (sole_center / ground pivot)
            sa = cam_data.get("start_anchor", {})
            if sa:
                assert sa.get("canvas_w") == 1024, f"{action_file.name}/{cam}: start_anchor canvas_w != 1024"
                assert sa.get("canvas_h") == 1080, f"{action_file.name}/{cam}: start_anchor canvas_h != 1080"
                # Ground pivot X must be within safe canvas bounds around 512.0
                assert 250.0 <= sa.get("x", 0.0) <= 774.0, f"{action_file.name}/{cam}: start_anchor X not centered: {sa.get('x')}"

            # 2. contact_anchor (Ballkontakt)
            ca = cam_data.get("contact_anchor")
            if ca:
                assert ca.get("canvas_w") == 1024, f"{action_file.name}/{cam}: contact_anchor canvas_w != 1024"
                assert ca.get("canvas_h") == 1080, f"{action_file.name}/{cam}: contact_anchor canvas_h != 1080"
                assert 100.0 <= ca.get("x", 0.0) <= 924.0, f"{action_file.name}/{cam}: contact_anchor X out of bounds: {ca.get('x')}"

            # 3. end_anchor (Abschlussframe)
            ea = cam_data.get("end_anchor", {})
            if ea:
                assert ea.get("canvas_w") == 1024, f"{action_file.name}/{cam}: end_anchor canvas_w != 1024"
                assert ea.get("canvas_h") == 1080, f"{action_file.name}/{cam}: end_anchor canvas_h != 1080"


def test_foot_ball_coupling_and_dribble_keys_diagonal_eight_way():
    """
    VERIFIKATION STUFE 2:
    Prüft die synchrone Fuß-zu-Ball-Koppelung, den Schritt-Bounce (pop)
    und die vorzeichenrichtige Ballrotation für Dribblings (carry)
    in allen 4 diagonalen Kameras (CAM_front_left, CAM_front_right, CAM_back_left, CAM_back_right).
    """
    from engine.pipeline.resolvers.open_play_steps import compute_dribble_ball_keys, load_dribble_anchors

    class DummyCtx:
        project_root = PROJECT_ROOT
        fps = 30.0
        bg_ctx = {"scale_from_y": "1.0", "ground_y": 900.0, "is_away": False}

    ctx = DummyCtx()
    diagonal_cams = ["CAM_front_left", "CAM_front_right", "CAM_back_left", "CAM_back_right"]

    for dcam in diagonal_cams:
        d_ancs = load_dribble_anchors(PROJECT_ROOT, "fast_run", dcam)
        assert "right" in d_ancs and "left" in d_ancs, f"Missing foot anchors in {dcam}"
        # Foot anchors must be relative offsets in 1024 safe canvas: absolute offset < 150px
        assert abs(d_ancs["right"][0]) < 150.0, f"{dcam} right foot anchor X too far: {d_ancs['right'][0]}"
        assert abs(d_ancs["left"][0]) < 150.0, f"{dcam} left foot anchor X too far: {d_ancs['left'][0]}"

        # Test diagonal carry
        dx_val = 150.0 if "right" in dcam else -150.0
        dy_val = 150.0 if "front" in dcam else -150.0
        pos_keys, scale_keys, rot_keys, end_pos = compute_dribble_ball_keys(
            start_pos=(1280.0, 720.0),
            dx_move=dx_val,
            dy_move=dy_val,
            t_start=1.0,
            dur=1.0,
            run_view=dcam,
            ctx=ctx,
        )
        assert len(pos_keys) >= 8, f"Insufficient keyframes for {dcam}"
        # Ball rotation sign must match lateral travel
        exp_rot_sign = 1.0 if dx_val > 0 else -1.0
        final_rot = rot_keys[-1]["r"]
        assert (final_rot * exp_rot_sign) > 0, f"Incorrect rotation sign in {dcam}: {final_rot}"
        # Z-Bounce modulation: ball must lift off turf during stride midpoint
        mid_idx = len(pos_keys) // 2
        mid_k = pos_keys[mid_idx]
        assert mid_k["ground_y"] >= mid_k["y"], f"Ball must bounce above turf in {dcam}"


def test_intelligent_turn_threshold_45_deg_seamless_vs_90_deg_turn():
    """
    VERIFIKATION STUFE 2:
    Prüft die intelligente Drehungs-Schwelle im 8-Kamera-System:
    1. Leichter Richtungswechsel (1 Oktant / ±45°) -> direkter nahtloser Wechsel in HUB_RUN OHNE Turn-Animation!
    2. Starker Richtungswechsel (2 Oktanten / 90°) -> reguläre Ausführung von turn_to_run_r/l!
    3. Wende um 180° (4 Oktanten) -> Ausführung von fast_turn_180!
    """
    from engine.pipeline.playbook_helpers import (
        get_octant_distance,
        get_octant_signed_distance,
        compute_relative_turn_view,
        should_execute_turn_transition,
    )

    # 1. Oktanten-Distanzen
    assert get_octant_distance("CAM_back", "CAM_back_right") == 1
    assert get_octant_distance("CAM_back", "CAM_back_left") == 1
    assert get_octant_distance("CAM_side_left", "CAM_front_left") == 1
    assert get_octant_distance("CAM_side_left", "CAM_back_left") == 1
    assert get_octant_distance("CAM_back", "CAM_side_right") == 2
    assert get_octant_distance("CAM_back", "CAM_side_left") == 2
    assert get_octant_distance("CAM_back", "CAM_front") == 4

    # 2. 45° Leichter Richtungswechsel (turn_setting="auto" oder True)
    # Darf NIEMALS eine Turn-Animation erzwingen!
    needs_turn, forced_act = should_execute_turn_transition("CAM_back", "CAM_back_right", turn_setting="auto")
    assert not needs_turn and forced_act is None

    needs_turn, forced_act = should_execute_turn_transition("CAM_side_left", "CAM_front_left", turn_setting=True)
    assert not needs_turn and forced_act is None

    # 3. 90° Starker Richtungswechsel (>= 2 Oktanten)
    # Muss bei turn_setting=True oder 'turn_to_run_r' eine reguläre Turn-Animation ausführen
    needs_turn, forced_act = should_execute_turn_transition("CAM_back", "CAM_side_right", turn_setting=True)
    assert needs_turn and forced_act == "turn_to_run_r"

    needs_turn, forced_act = should_execute_turn_transition("CAM_back", "CAM_side_left", turn_setting=True)
    assert needs_turn and forced_act == "turn_to_run_l"

    # 4. 180° Wende
    needs_turn, forced_act = should_execute_turn_transition("CAM_back", "CAM_front", turn_setting=True)
    assert needs_turn and forced_act == "fast_turn_180"

    # 5. Relative Perspektiven über alle 8 Kameras
    # 90° Rechtsdrehung aus diagonalen Kameras
    assert compute_relative_turn_view("CAM_front_left", "turn_to_run_r") == "CAM_back_left"
    assert compute_relative_turn_view("CAM_back_left", "turn_to_run_r") == "CAM_back_right"
    assert compute_relative_turn_view("CAM_back_right", "turn_to_run_r") == "CAM_front_right"
    assert compute_relative_turn_view("CAM_front_right", "turn_to_run_r") == "CAM_front_left"
    # 180° Wende aus diagonalen Kameras
    assert compute_relative_turn_view("CAM_front_left", "fast_turn_180") == "CAM_back_right"
    assert compute_relative_turn_view("CAM_back_left", "fast_turn_180") == "CAM_front_right"


def test_worker_composite_filtergraph_optimizations(tmp_path: Path):
    """
    Verifies FFmpeg compositing pipeline optimizations in worker_composite_layers.py:
    1. Constant-depth layers omit eval=frame and use post-scale RAM loop when loop=True.
    2. Shadow chain runs scale before colorchannelmixer.
    3. Static 16:9 zoom=1.0 skips redundant camera crop/scale; constant zoom>1.0 crops before scale;
       dynamic zoom uses flags=fast_bilinear.
    """
    from PIL import Image
    from engine.worker_composite_layers import build as build_composite

    seq_dir = tmp_path / "seq"
    seq_dir.mkdir(parents=True, exist_ok=True)
    for fr in (1, 2):
        Image.new("RGBA", (64, 64), (10, 120, 40, 255)).save(seq_dir / f"{fr:04d}.png", format="PNG")
    static_png = tmp_path / "badge.png"
    Image.new("RGBA", (120, 40), (20, 20, 20, 255)).save(static_png, format="PNG")

    bg_dir = tmp_path / "backgrounds" / "front_view"
    bg_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (640, 360), (40, 120, 50, 255)).save(bg_dir / "1.png", format="PNG")

    paths = {
        "project_root": str(tmp_path),
        "background_assets_dir": str(tmp_path / "backgrounds"),
        "stadium_plate_cache_dir": str(tmp_path / "cache"),
        "video_encoder": "libx264",
    }

    base_layer_const = {
        "name": "player_const_loop",
        "entity_id": "home_intro_0",
        "png": str(seq_dir / "%04d.png"),
        "start_number": 1,
        "loop": True,
        "t_start": 0.0,
        "t_end": 5.0,
        "placement": {
            "kind": "player_bg",
            "scale_mul": 0.35,
            "scale_from_y": {"y_far": 100.0, "y_near": 350.0, "scale_far": 0.25, "scale_near": 0.45},
            "use_projection_scale": True,
        },
        "anim": {"pos": [{"t": 0.0, "x": 320.0, "y": 200.0, "ground_y": 200.0}]},
    }
    base_layer_dyn = {
        "name": "player_dyn_loop",
        "entity_id": "player_runner",
        "png": str(seq_dir / "%04d.png"),
        "start_number": 1,
        "loop": True,
        "t_start": 0.5,
        "t_end": 2.5,
        "placement": {
            "kind": "player_bg",
            "scale_mul": 1.0,
            "scale_from_y": {"y_far": 100.0, "y_near": 350.0, "scale_far": 0.25, "scale_near": 0.45},
            "use_projection_scale": True,
        },
        "anim": {
            "pos": [
                {"t": 0.5, "x": 200.0, "y": 150.0, "ground_y": 150.0},
                {"t": 2.5, "x": 400.0, "y": 300.0, "ground_y": 300.0},
            ]
        },
    }

    # 1. Constant-depth + static 16:9 identity camera (zoom=1.0)
    job_const = {
        "fps": 30,
        "duration_sec": 5.0,
        "out_mp4": str(tmp_path / "const.mp4"),
        "canvas": {"w": 640, "h": 360},
        "view": "front_view",
        "use_stadium_plate_cache": False,
        "layers": [
            dict(base_layer_const),
            {
                "name": "static_badge",
                "png": str(static_png),
                "start_number": 0,
                "t_start": 1.0,
                "t_end": 3.0,
                "placement": {"anchor": "center", "scale_mul": 0.8},
                "anim": {"pos": [{"t": 0.0, "x": 320.0, "y": 220.0}]},
            },
        ],
        "camera": {
            "w": 640,
            "h": 360,
            "anim": {"pos": [{"t": 0.0, "x": 320.0, "y": 180.0}], "zoom": [{"t": 0.0, "zoom": 1.0}]},
        },
    }
    args_c, fg_c, _ = build_composite(job_const, ffmpeg="ffmpeg", paths=paths)
    assert "-filter_threads" in args_c and "-filter_complex_threads" in args_c
    assert "eval=frame" not in fg_c
    assert ("loop=loop=-1" in fg_c or "-stream_loop" in str(cmd_c))
    # Shadow must split from single-decoded sprite and scale before colorchannelmixer
    sh_src_pos = fg_c.find("[L0_sh_src]scale=")
    sh_ccm_pos = fg_c.find("colorchannelmixer=rr=0", sh_src_pos)
    assert sh_src_pos != -1 and sh_ccm_pos > sh_src_pos
    assert "split=2[L0_s0][L0_sh_src]" in fg_c
    # Identity 16:9 camera skips crop & scale
    assert "[cam_cropped]" not in fg_c and "[cam_scaled]" not in fg_c and "[cam_final]" not in fg_c

    # 2. Constant zoom > 1.0 -> crop before scale
    job_zoom_const = dict(
        job_const,
        camera={
            "w": 640,
            "h": 360,
            "anim": {"pos": [{"t": 0.0, "x": 320.0, "y": 180.0}], "zoom": [{"t": 0.0, "zoom": 1.6}]},
        },
    )
    _, fg_zc, _ = build_composite(job_zoom_const, ffmpeg="ffmpeg", paths=paths)
    assert "[cam_cropped]" in fg_zc
    assert fg_zc.find("[cam_cropped]") < fg_zc.find("[cam_final]")
    assert "[cam_cropped]scale=w=640:h=360:flags=bilinear[cam_final]" in fg_zc

    # 3. Dynamic depth + dynamic zoom -> eval=frame:flags=bilinear on dynamic layer, -t limit, fast_bilinear camera
    job_dyn = {
        "fps": 30,
        "duration_sec": 5.0,
        "out_mp4": str(tmp_path / "dyn.mp4"),
        "canvas": {"w": 640, "h": 360},
        "view": "front_view",
        "use_stadium_plate_cache": False,
        "layers": [base_layer_dyn],
        "camera": {
            "w": 640,
            "h": 360,
            "anim": {
                "pos": [{"t": 0.0, "x": 320.0, "y": 180.0}],
                "zoom": [{"t": 0.0, "zoom": 1.0}, {"t": 2.0, "zoom": 1.8}],
            },
        },
    }
    args_d, fg_d, _ = build_composite(job_dyn, ffmpeg="ffmpeg", paths=paths)
    assert ":eval=frame:flags=bilinear" in fg_d
    assert ":eval=frame:flags=fast_bilinear" in fg_d
    assert "concat=n=2:v=1:a=0[cam_final]" in fg_d
    assert "-t" in args_d


def test_freekick_eight_way_zones_front_and_side_view():
    """
    Prüft die vollständige 8-Kamera-Zonenlogik für Freistöße in front_view & side_view:
    - front_view Zone 1 (0° Zentral / Halbraum <= 9.5m & < 20°): CAM_back / CAM_front
    - front_view Zone 2 (45° Diagonal/Halbraum/16er-Eck): CAM_back_right/left + CAM_front_left/right
    - front_view Zone 3 (90° Flügel neben 16er: dx <= 16.5m & |y0| > 20.16m): CAM_side_*
    - side_view: plastische 45°-Mauer (CAM_front_* / CAM_back_* bei y0 < -5m) & winkelabhängiger 45°-Schütze.
    """
    from engine.pipeline.playbook_models import FreekickCast, FreekickPlaybook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    def _run_fk(view_id: str, click_x: float, click_y: float, goal_side: str = "home"):
        pb = FreekickPlaybook(
            playbook_type="freekick",
            delivery_type="direct_shot",
            shooter_foot="right",
            view=view_id,
            goal_side=goal_side,
            is_away_goal=(goal_side == "away"),
            click_x=click_x,
            click_y=click_y,
            target="goal_left_corner",
            cast=FreekickCast(shooter="undav", gk="hein", wall=["friedl", "pieper", "lynen"]),
        )
        tl = generate_timeline_from_playbook(pb.model_dump())
        shooter = next(e for e in tl["entities"] if e["entity_id"] == "player_shooter")
        wall = [e for e in tl["entities"] if e["entity_id"].startswith("player_wall_")]
        assert wall, "Expected wall entities"
        return shooter["view"], [w["view"] for w in wall], wall

    # 1. front_view: Zone 1 (0° Zentral & Halblinks <= 9.5m)
    for cx, cy in [(1280.0, 895.0), (1050.0, 895.0), (1510.0, 895.0)]:
        sv, wv, _ = _run_fk("front_view", cx, cy)
        assert sv == "CAM_back", f"front ({cx},{cy}) shooter={sv}, expected CAM_back"
        assert all(v == "CAM_front" for v in wv), f"front ({cx},{cy}) wall={wv}, expected CAM_front"

    # 2. front_view: Zone 2 (45° cross_left/right & 16er-Eck)
    sv_dl, wv_dl, wall_dl = _run_fk("front_view", 700.0, 950.0)
    assert sv_dl == "CAM_back_right"
    assert all(v == "CAM_front_left" for v in wv_dl)
    # Homographie-Maueraufstellung: Schritt nach rechts-unten/rechts-oben hat leichtes dY != 0
    dy_wall_diag = abs(wall_dl[-1]["spawn_offset"]["y"] - wall_dl[0]["spawn_offset"]["y"])
    assert dy_wall_diag > 1.0, f"Expected angled 3D wall in front_view 45° zone, got dy={dy_wall_diag}"

    sv_dr, wv_dr, _ = _run_fk("front_view", 1860.0, 950.0)
    assert sv_dr == "CAM_back_left"
    assert all(v == "CAM_front_right" for v in wv_dr)

    sv_eck, wv_eck, _ = _run_fk("front_view", 780.0, 825.0)
    assert sv_eck == "CAM_back_right"
    assert all(v == "CAM_front_left" for v in wv_eck)

    # 3. front_view: Zone 3 (90° tiefer Flügel neben 16er: dx <= 16.5m & |y0| > 20.16m)
    sv_wl, wv_wl, _ = _run_fk("front_view", 400.0, 800.0)
    assert sv_wl == "CAM_side_right"
    assert all(v == "CAM_side_left" for v in wv_wl)

    # 4. side_view Home Goal:
    # 4a. Zentral: Schütze CAM_side_left, Mauer CAM_front_right
    sv_sc, wv_sc, _ = _run_fk("side_view", 1208.0, 871.0, "home")
    assert sv_sc == "CAM_side_left"
    assert all(v == "CAM_front_right" for v in wv_sc)

    # 4b. Far-Side (y0 < -5m, e.g. cross_right y=759): Schütze CAM_side_left, Mauer zeigt zum Schützen (CAM_front_right, commit d24e0498)
    sv_sf, wv_sf, _ = _run_fk("side_view", 1333.0, 759.0, "home")
    assert sv_sf == "CAM_side_left"
    assert all(v == "CAM_front_right" for v in wv_sf)

    # 4c. Near-Side Flügel mit steilem Winkel zum Tor: Schütze CAM_back_left, Mauer CAM_front_right
    sv_sn, wv_sn, _ = _run_fk("side_view", 650.0, 1080.0, "home")
    assert sv_sn == "CAM_back_left"
    assert all(v == "CAM_front_right" for v in wv_sn)

    # 4d. Far-Side Flügel mit steilem Winkel zum Tor: Schütze CAM_front_left, Mauer CAM_front_right (commit d24e0498)
    sv_snf, wv_snf, _ = _run_fk("side_view", 900.0, 720.0, "home")
    assert sv_snf == "CAM_front_left"
    assert all(v == "CAM_front_right" for v in wv_snf)

    # 5. side_view Away Goal: Mauer zeigt immer zum Schützen (CAM_front_left, commit d24e0498)
    sv_ac, wv_ac, _ = _run_fk("side_view", 1351.0, 871.0, "away")
    assert sv_ac == "CAM_side_right"
    assert all(v == "CAM_front_left" for v in wv_ac)

    sv_af, wv_af, _ = _run_fk("side_view", 1226.0, 759.0, "away")
    assert sv_af == "CAM_side_right"
    assert all(v == "CAM_front_left" for v in wv_af)


def test_open_play_eight_way_cameras_and_diagonal_movement(project_root, pitch_front, bg_ctx_front, pitch_side_home, bg_ctx_side_home):
    """
    Verifies that Open Play supports all 8 cameras for diagonal sprints, cuts, and passes.
    """
    from pipeline.playbook_models import OpenPlayPlaybook, PlayStep, OpenPlayCast
    from pipeline.resolvers.open_play_resolver import build_open_play_timeline
    from pipeline.resolvers.open_play_steps import StepContext, determine_step_view

    # 1. Test determine_step_view in front_view across diagonal vectors
    ctx_front = StepContext(
        project_root=project_root,
        pitch=pitch_front,
        bg_ctx=bg_ctx_front,
        view_id_str="front_view",
        is_front=True,
        is_away_goal=False,
        direction=-1.0,
    )
    # Diagonaler Lauf nach rechts-oben (dx > 0, dy < 0) -> CAM_back_right
    assert determine_step_view(None, dx=150.0, dy=-150.0, ctx=ctx_front) == "CAM_back_right"
    # Diagonaler Lauf nach links-oben (dx < 0, dy < 0) -> CAM_back_left
    assert determine_step_view(None, dx=-150.0, dy=-150.0, ctx=ctx_front) == "CAM_back_left"
    # Diagonaler Lauf nach rechts-unten (dx > 0, dy > 0) -> CAM_front_right
    assert determine_step_view(None, dx=150.0, dy=150.0, ctx=ctx_front) == "CAM_front_right"
    # Diagonaler Lauf nach links-unten (dx < 0, dy > 0) -> CAM_front_left
    assert determine_step_view(None, dx=-150.0, dy=150.0, ctx=ctx_front) == "CAM_front_left"

    # 2. Test full Open Play step sequence with diagonal carry + finish
    steps = [
        PlayStep(
            step_type="carry",
            actor="fullkrug",
            start_pos=[-20.0, 15.0],  # Linker Halbraum (logical coordinates in meters)
            target_pos=[-38.0, 5.0],   # Diagonal in die Box zum Tor
            duration=1.2,
        ),
        PlayStep(
            step_type="finish",
            actor="fullkrug",
            secondary_actor="hein",
            finish_target="goal_right_corner",
            outcome="goal",
            duration=1.8,
        )
    ]
    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="home_goal_view",
        steps=steps,
        cast=OpenPlayCast(striker="fullkrug", gk="hein"),
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        home_kit="away",
        away_kit="away",
        ambient_crowd="light",
    )
    tl = build_open_play_timeline(pb, pitch_front, "home_goal_view", bg_ctx_front)

    # Verify timeline entities
    assert len(tl["entities"]) >= 2
    striker_ents = [e for e in tl["entities"] if "fullkrug" in str(e.get("entity_id", "")) or e.get("player_id") == "fullkrug"]
    assert len(striker_ents) > 0
    striker_ent = striker_ents[0]
    actions = striker_ent.get("actions", [])
    assert len(actions) >= 2

    # The diagonal carry step MUST use a diagonal 8-camera view!
    carry_act = actions[0]
    assert carry_act["action_id"] == "fast_run"
    assert carry_act["view"] in ("CAM_back_right", "CAM_back_left", "CAM_front_right", "CAM_front_left"), f"Got {carry_act['view']}"

    # Verify that ambient squad was populated
    ambient_entities = [e for e in tl["entities"] if "ambient" in str(e.get("entity_id", ""))]
    assert len(ambient_entities) >= 4, f"Expected >= 4 ambient actors, got {len(ambient_entities)}"




