# tests/test_eight_way_squad_prerender.py
"""
Tests for OverTurbo 8-Camera Squad Pre-Render Pipeline:
1. Verifies that api/index.html exposes all 8 cameras in the Pre-Render Form.
2. Verifies that GET /api/v1/action_library/audit supports the 'cameras' parameter.
3. Verifies that POST /api/v1/prerender respects the requested cameras in delta mode.
4. Verifies CLI squad pre-render script (batch_prerender_squad.py) dry-run, role separation, and roster resolution.
"""

from pathlib import Path
import pytest
from starlette.background import BackgroundTasks

from api.main import get_action_library_audit, batch_prerender
from engine.scripts.batch_prerender_squad import (
    STANDARD_8_CAMERAS,
    CARDINAL_4_CAMERAS,
    resolve_club_roster,
    get_squad_player_ids,
    run_squad_prerender,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_index_html_has_all_eight_cameras_in_prerender_form():
    """Verifies that api/index.html contains all 8 ring cameras in Pre-Render Tools."""
    index_html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    
    assert "Cameras (Views) — 8-Camera Ring" in index_html
    assert 'pre_cams_list' in index_html
    for cam in STANDARD_8_CAMERAS:
        assert f"'{cam}'" in index_html, f"Camera '{cam}' missing in index.html pre-render list"


@pytest.mark.slow
@pytest.mark.anyio
async def test_api_action_library_audit_with_custom_cameras():
    """Verifies that GET /api/v1/action_library/audit accurately calculates total frames based on cameras param."""
    from engine.pipeline.core.action_library import (
        get_action_render_trim,
        get_action_views,
        get_actions_for_role,
        get_front_cam_celebrations,
    )

    outfield_all = list(get_actions_for_role("outfield")) + list(get_front_cam_celebrations())

    def _expected_frames(cams: list[str]) -> int:
        total = 0
        for aid in outfield_all:
            fs, fe = get_action_render_trim(aid, project_root=PROJECT_ROOT)
            allowed = get_action_views(aid, project_root=PROJECT_ROOT)
            eff_cams = [c for c in cams if c in allowed] or list(allowed)
            total += max(1, fe - fs + 1) * len(eff_cams)
        return total

    # 1. Audit single player across all 8 cameras (31 x 8 cams + 7 x CAM_front)
    audit_8 = get_action_library_audit(
        club_id="werder_bremen",
        player_id="friedl",
        kit_type="home",
        cameras=",".join(STANDARD_8_CAMERAS),
    )
    assert audit_8["total_actions"] == len(outfield_all)
    assert audit_8["total_frames_required"] == _expected_frames(STANDARD_8_CAMERAS)

    # 2. Audit same player across only 4 cardinal cameras (31 x 4 cams + 7 x CAM_front)
    audit_4 = get_action_library_audit(
        club_id="werder_bremen",
        player_id="friedl",
        kit_type="home",
        cameras=",".join(CARDINAL_4_CAMERAS),
    )
    assert audit_4["total_actions"] == len(outfield_all)
    assert audit_4["total_frames_required"] == _expected_frames(CARDINAL_4_CAMERAS)


@pytest.mark.anyio
async def test_api_batch_prerender_eight_way_delta():
    """Verifies that POST /api/v1/prerender with 8 cameras packages jobs for both Outfield and GK correctly in delta mode."""
    bg = BackgroundTasks()
    req = {
        "player_ids": ["friedl", "hein"],
        "views": STANDARD_8_CAMERAS,
        "club_id": "werder_bremen",
        "kit_type": "home",
        "delta": True,
    }
    res = await batch_prerender(req, bg)
    assert res["status"] in ("processing", "completed")
    assert "player_jobs" in res
    # friedl has 38 total outfield actions (0 if fully cached locally)
    assert 0 <= len(res["player_jobs"]["friedl"]) <= 38
    # hein has up to 22 total goalkeeper actions (0 if fully cached locally)
    assert 0 <= len(res["player_jobs"]["hein"]) <= 22


def test_cli_squad_prerender_dry_run_and_roster():
    """Verifies CLI batch_prerender_squad helper functions and dry-run execution."""
    club_data = resolve_club_roster("werder_bremen", PROJECT_ROOT)
    all_players = get_squad_player_ids(club_data, role_filter="all")
    gk_players = get_squad_player_ids(club_data, role_filter="gk")
    outfield_players = get_squad_player_ids(club_data, role_filter="outfield")

    assert "hein" in gk_players
    assert "friedl" in outfield_players
    assert len(gk_players) + len(outfield_players) == len(all_players)

    from engine.pipeline.core.action_library import get_actions_for_role
    n_outfield_8cam = len(get_actions_for_role("outfield"))
    n_gk = len(get_actions_for_role("gk"))
    n_total_cli = n_outfield_8cam + n_gk

    # Full dry run without delta (standard 8-view CLI batch: 31 outfield + 22 gk = 53)
    dry_res_full = run_squad_prerender(
        club_id="werder_bremen",
        kit_type="home",
        player_filter=["friedl", "hein"],
        cameras=STANDARD_8_CAMERAS,
        delta=False,
        dry_run=True,
        project_root=PROJECT_ROOT,
    )
    assert dry_res_full["status"] == "dry_run"
    assert dry_res_full["total_actions"] == n_total_cli
    assert len(dry_res_full["jobs"]["friedl"]) == n_outfield_8cam
    assert len(dry_res_full["jobs"]["hein"]) == n_gk

    # Delta dry run respects ready caches
    dry_res_delta = run_squad_prerender(
        club_id="werder_bremen",
        kit_type="home",
        player_filter=["friedl", "hein"],
        cameras=STANDARD_8_CAMERAS,
        delta=True,
        dry_run=True,
        project_root=PROJECT_ROOT,
    )
    assert dry_res_delta["status"] in ("dry_run", "completed")
    assert 0 <= dry_res_delta["total_actions"] <= n_total_cli
    assert 0 <= len(dry_res_delta["jobs"].get("hein", [])) <= n_gk
