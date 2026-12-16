"""
Unit tests for the Action Library WebP Optimizer, Multi-Format Frame Verification,
and Seamless Timeline/Composite Pipeline Integration.
"""

from __future__ import annotations
import os
import shutil
import tempfile
from pathlib import Path
import pytest
from PIL import Image, ImageDraw

from engine.pipeline.core.action_optimizer import (
    load_asset_format_config,
    is_valid_webp_file,
    optimize_frame,
    optimize_camera_dir,
    optimize_action_dir,
    optimize_club_actions,
)
from engine.pipeline.core.action_library import (
    is_valid_png_file,
    is_valid_frame_file,
    assert_action_assets_available,
    audit_player_action_library,
    ActionAssetMissingError,
)
from engine.pipeline.core.player_segments import _png_pattern, _pattern_for_dir
from engine.commands.command_utils import CacheValidator, is_valid_frame


@pytest.fixture
def temp_action_workspace():
    tmp_dir = tempfile.mkdtemp(prefix="overturbo_optimizer_test_")
    yield Path(tmp_dir)
    shutil.rmtree(tmp_dir, ignore_errors=True)


def _create_sample_rgba_png(path: Path, width: int = 400, height: int = 400) -> Path:
    """Creates a transparent RGBA image with colored elements to test compression and alpha."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Draw character-like torso and limbs
    draw.rectangle([150, 100, 250, 300], fill=(20, 80, 160, 255))
    draw.ellipse([170, 40, 230, 95], fill=(240, 200, 150, 255))
    img.save(path, format="PNG")
    return path


def test_asset_format_ssot_config():
    cfg = load_asset_format_config()
    assert cfg["default_format"] == "webp"
    assert "webp" in cfg["supported_formats"]
    assert "png" in cfg["supported_formats"]
    assert cfg["quality"] >= 80


def test_webp_file_validation(temp_action_workspace):
    png_path = temp_action_workspace / "frame.png"
    _create_sample_rgba_png(png_path)
    assert is_valid_png_file(png_path) is True
    assert is_valid_webp_file(png_path) is False
    assert is_valid_frame_file(png_path) is True

    # Optimize to WebP
    webp_path = temp_action_workspace / "frame.webp"
    res = optimize_frame(png_path, webp_path, quality=90)
    assert res["success"] is True
    assert is_valid_webp_file(webp_path) is True
    assert is_valid_png_file(webp_path) is False
    assert is_valid_frame_file(webp_path) is True

    # Corrupt file test
    corrupt_path = temp_action_workspace / "corrupt.webp"
    corrupt_path.write_bytes(b"NOT_A_WEBP_HEADER_FILE_DATA_HERE")
    assert is_valid_webp_file(corrupt_path) is False
    assert is_valid_frame_file(corrupt_path) is False


def test_optimize_frame_alpha_and_compression(temp_action_workspace):
    png_path = temp_action_workspace / "0001.png"
    _create_sample_rgba_png(png_path, width=1920, height=1080)
    png_size = png_path.stat().st_size

    # 1. Quality 90 WebP
    webp_q90 = temp_action_workspace / "0001_q90.webp"
    res_q90 = optimize_frame(png_path, webp_q90, quality=90)
    assert res_q90["dst_bytes"] < png_size  # Substantially smaller
    assert res_q90["savings_pct"] > 30.0
    assert res_q90["dimensions"] == (1920, 1080)

    # Verify alpha pixel integrity
    with Image.open(webp_q90) as dec:
        assert dec.size == (1920, 1080)
        assert dec.mode == "RGBA"
        # Corner pixel must remain 100% transparent
        r, g, b, a = dec.getpixel((10, 10))
        assert a == 0
        # Torso pixel must be solid
        r_t, g_t, b_t, a_t = dec.getpixel((200, 200))
        assert a_t > 250

    # 2. Lossless WebP
    webp_lossless = temp_action_workspace / "0001_lossless.webp"
    res_lossless = optimize_frame(png_path, webp_lossless, lossless=True)
    assert res_lossless["dst_bytes"] < png_size
    assert res_lossless["savings_pct"] > 10.0


def test_optimize_camera_and_action_directories(temp_action_workspace):
    act_dir = temp_action_workspace / "assets" / "actions" / "test_club" / "away" / "p1" / "pass_r"
    cam_front = act_dir / "CAM_front"
    cam_side = act_dir / "CAM_side_left"

    for i in range(1, 4):
        _create_sample_rgba_png(cam_front / f"{i:04d}.png")
        _create_sample_rgba_png(cam_side / f"{i:04d}.png")

    assert len(list(cam_front.glob("*.png"))) == 3
    assert len(list(cam_side.glob("*.png"))) == 3

    # Optimize CAM_front
    res_cam = optimize_camera_dir(cam_front, remove_png=False, quality=90)
    assert res_cam["total_frames"] == 3
    assert res_cam["optimized_frames"] == 3
    assert len(list(cam_front.glob("*.webp"))) == 3
    assert len(list(cam_front.glob("*.png"))) == 3  # Kept since remove_png=False

    # Optimize whole action dir with remove_png=True
    res_act = optimize_action_dir(act_dir, remove_png=True, quality=90)
    assert res_act["total_frames"] >= 3
    assert len(list(cam_side.glob("*.webp"))) == 3
    assert len(list(cam_side.glob("*.png"))) == 0  # Deleted


def test_action_library_audit_recognizes_webp(temp_action_workspace):
    # Mock project root structure
    assets_actions = temp_action_workspace / "assets" / "actions" / "test_club" / "home" / "test_player" / "idle"
    cam_front = assets_actions / "CAM_front"
    cam_front.mkdir(parents=True, exist_ok=True)

    for i in range(1, 6):
        # Create WebP frames directly
        png_tmp = temp_action_workspace / f"tmp_{i}.png"
        _create_sample_rgba_png(png_tmp)
        optimize_frame(png_tmp, cam_front / f"{i:04d}.webp", quality=90, remove_source=True)

    # Read-only asset guard should succeed with WebP frames
    resolved_cam = assert_action_assets_available(
        club_id="test_club",
        kit_id="home",
        player_id="test_player",
        action_id="idle",
        view="CAM_front",
        project_root=temp_action_workspace,
        face_mode="photo",
    )
    assert resolved_cam == cam_front


def test_player_segments_pattern_webp_priority(temp_action_workspace):
    d = temp_action_workspace / "CAM_front"
    d.mkdir(parents=True, exist_ok=True)

    # Empty dir returns .png default
    assert _pattern_for_dir(d).endswith("%04d.png")

    # Dir with .png returns .png
    png_f = d / "0001.png"
    _create_sample_rgba_png(png_f)
    assert _pattern_for_dir(d).endswith("%04d.png")

    # Dir with .webp returns .webp
    optimize_frame(png_f, d / "0001.webp", quality=90)
    assert _pattern_for_dir(d).endswith("%04d.webp")


def test_cache_validator_with_webp_frames(temp_action_workspace):
    cam_dir = temp_action_workspace / "CAM_front"
    cam_dir.mkdir(parents=True, exist_ok=True)

    # Create 5 valid WebP frames
    for i in range(1, 6):
        png_tmp = temp_action_workspace / f"tmp_{i}.png"
        _create_sample_rgba_png(png_tmp)
        optimize_frame(png_tmp, cam_dir / f"{i:04d}.webp", quality=90, remove_source=True)

    validator = CacheValidator(str(temp_action_workspace), force=False)
    # Expected 5 frames -> Should detect all frames present and return empty list (cached!)
    to_render = validator.get_actions_to_render(cameras=["CAM_front"], expected_frames=5)
    assert to_render == []

    # If expected 10 frames -> Missing frames -> Needs render
    to_render_missing = validator.get_actions_to_render(cameras=["CAM_front"], expected_frames=10)
    assert to_render_missing == ["CAM_front"]


@pytest.mark.anyio
async def test_api_optimize_actions_endpoint():
    from api.main import optimize_actions_endpoint
    from fastapi import HTTPException

    # Test with non-existent club returns 0 frames instantly
    resp = await optimize_actions_endpoint({"club_id": "test_empty_club", "quality": 90, "remove_png": False})
    assert resp["status"] == "success"
    assert resp["club_id"] == "test_empty_club"
    assert "result" in resp
    assert resp["result"]["total_frames"] == 0

    # Test missing club_id raises 400
    with pytest.raises(HTTPException) as exc:
        await optimize_actions_endpoint({"club_id": ""})
    assert exc.value.status_code == 400
