"""Headless Chromium Playwright E2E test suite for the OpenPlay Studio UI.

Covers:
  S1 — Clean boot (`open_play` + `side_view:away`), 0 console/page errors, live canvas
  S2 — Defending team switch & Auto-Promotion (no Auto-lock, zero `ghost_player`)
  S3 — Compact German mode labels & `#f_matchup_mode_hint` visibility for `slide_tackle_foul`
  S4 — Live 2D canvas redraw with real pixel diff on anchor selection & phase changes
  S5 — `target_action_index` remapping on track action reorder/delete + free canvas pointer
  S6 — Browser `buildPayload()` -> Pydantic `OpenPlayPlaybook` + `DefenderMatchup` round-trip
       + visual verification screenshots in `scratch/ui_playwright_verify/`
"""
from __future__ import annotations

import io
import json
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.playbook_models import OpenPlayPlaybook
from pipeline.resolvers.defender_matchup import DefenderMatchup

VERIFY_DIR = ROOT / "scratch" / "ui_playwright_verify"

pytestmark = pytest.mark.ui_e2e


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def studio_server_url():
    """Starts the real FastAPI app in-process on an ephemeral localhost port."""
    import uvicorn
    from api.main import app

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # safe in worker thread
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 20.0
    ready = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/v1/clubs", timeout=2.0) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.15)
    assert ready, f"In-process FastAPI server failed to become ready at {base_url}"

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.fixture(scope="module")
def browser_instance():
    with playwright_sync.sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture()
def studio_page(browser_instance, studio_server_url):
    """Fresh 1440x1000 Chromium page with external network blocked and console/page error capture."""
    context = browser_instance.new_context(viewport={"width": 1440, "height": 1000})
    page = context.new_page()

    # Hard guard: block any external network requests (only localhost allowed)
    def _route_guard(route):
        url = route.request.url
        if url.startswith(studio_server_url) or url.startswith("data:") or url.startswith("blob:"):
            route.continue_()
        else:
            route.abort()

    page.route("**/*", _route_guard)

    page_errors: list[str] = []
    console_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "console",
        lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
    )

    page.goto(studio_server_url, wait_until="domcontentloaded", timeout=20000)
    # Wait until clubs are loaded and dynamic form is rendered
    page.wait_for_function(
        "() => typeof CLUBS !== 'undefined' && Object.keys(CLUBS || {}).length > 0 && !!document.getElementById('playbookType')",
        timeout=15000,
    )
    # Switch cleanly to open_play + side_view:away
    page.select_option("#playbookType", "open_play")
    page.wait_for_selector("#f_matchup_defender_id", timeout=10000)
    if page.locator("#c_view option[value='side_view:away']").count() > 0:
        page.select_option("#c_view", "side_view:away")
    page.wait_for_timeout(200)

    yield page, page_errors, console_errors
    context.close()


def _ensure_sequencer_with_p1_actions(page):
    """Activates sequencer mode and guarantees p1 has a clear multi-action route on side_view:away."""
    page.evaluate(
        """() => {
            if (typeof setOpenPlayMode === 'function') {
                setOpenPlayMode('sequencer');
            } else if (typeof openPlayMode !== 'undefined') {
                openPlayMode = 'sequencer';
            }
            const roles = (typeof getAttackingAndDefendingClubIds === 'function') ? getAttackingAndDefendingClubIds() : { atkId: 'borussia_dortmund' };
            const atkClub = (typeof CLUBS !== 'undefined' && CLUBS[roles.atkId]) ? CLUBS[roles.atkId] : {};
            const atkRoster = (atkClub.roster && atkClub.roster.field_players && atkClub.roster.field_players.length)
                ? atkClub.roster.field_players
                : ['schlotterbeck', 'chukwuemeka'];
            const p1Id = atkRoster[0] || 'chukwuemeka';
            const p2Id = atkRoster[1] || atkRoster[0] || 'schlotterbeck';
            playerTracks = {
                p1: {
                    role: 'passer',
                    team_role: 'attack',
                    player_id: p1Id,
                    label: `Daniel Svensson (#24)`,
                    color: '#00e5ff',
                    spawn_pos: { x: 1320, y: 760 },
                    actions: [
                        { action_type: 'carry', target_pos: { x: 1620, y: 745 }, speed: 6.5 },
                        { action_type: 'skill', skill_type: 'fakeshoot_l', target_pos: { x: 1620, y: 745 } },
                        { action_type: 'carry', target_pos: { x: 1840, y: 790 }, speed: 6.5 },
                        { action_type: 'pass', target_actor: 'p2', target_pos: { x: 1920, y: 880 }, pass_style: 'through_ball' },
                    ],
                },
                p2: {
                    role: 'striker',
                    team_role: 'attack',
                    player_id: p2Id,
                    label: `Nico Schlotterbeck (#4)`,
                    color: '#ffeb3b',
                    spawn_pos: { x: 1760, y: 900 },
                    actions: [
                        { action_type: 'run', target_pos: { x: 1920, y: 880 }, speed: 6.2 },
                        { action_type: 'finish', finish_type: 'volley', finish_target: 'goal_right_down', outcome: 'goal' },
                    ],
                },
            };
            activePlayerTrackId = 'p1';
            if (typeof syncPlayerTracksToSteps === 'function') syncPlayerTracksToSteps();
            if (typeof renderPlayerTracksUI === 'function') renderPlayerTracksUI();
            if (typeof drawOpenPlayRoute === 'function') drawOpenPlayRoute();
            if (typeof updateJsonPreview === 'function') updateJsonPreview();
        }"""
    )
    page.wait_for_timeout(150)


def _png_diff_score(png_a: bytes, png_b: bytes) -> float:
    im_a = np.asarray(Image.open(io.BytesIO(png_a)).convert("RGBA"), dtype=np.int16)
    im_b = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGBA"), dtype=np.int16)
    assert im_a.shape == im_b.shape, f"Canvas shape changed: {im_a.shape} vs {im_b.shape}"
    return float(np.abs(im_a - im_b).sum())


def test_s1_clean_boot_open_play_side_view(studio_page):
    """S1: Clean boot in open_play + side_view:away with 0 errors and rendered setupCanvas."""
    page, page_errors, console_errors = studio_page
    assert page_errors == [], f"Unexpected page errors: {page_errors}"
    assert console_errors == [], f"Unexpected console errors: {console_errors}"

    box = page.locator("#setupCanvas").bounding_box()
    assert box is not None and box["width"] > 100 and box["height"] > 80, f"Invalid canvas box: {box}"


def test_s2_team_switch_auto_promotion_no_ghost_player(studio_page):
    """S2: Switching defending team auto-populates real outfield defenders with zero ghost_player."""
    page, page_errors, console_errors = studio_page

    # Pick teams that actually exist in global_away_team dropdown
    avail_teams = page.eval_on_selector_all(
        "#global_away_team option", "opts => opts.map(o => o.value).filter(Boolean)"
    )
    target_teams = [t for t in ("fc_augsburg", "bayern_muenchen") if t in avail_teams]
    if len(target_teams) < 2:
        target_teams = avail_teams[:2]
    assert len(target_teams) >= 2

    for def_club in target_teams:
        page.select_option("#global_away_team", def_club)
        page.wait_for_timeout(150)
        for sel_id in ("#f_matchup_defender_id", "#f_matchup_sec_defender_id"):
            opts = page.eval_on_selector_all(
                f"{sel_id} option",
                "els => els.map(o => ({ value: o.value, text: o.textContent || '' }))",
            )
            real_vals = [o["value"] for o in opts if o["value"]]
            assert len(real_vals) >= 3, f"{sel_id} stuck on Auto for {def_club}: {opts}"
            for o in opts:
                assert "ghost_player" not in o["value"].lower(), f"ghost_player leaked in {sel_id}: {o}"
                assert "ghost_player" not in o["text"].lower(), f"ghost_player label leaked in {sel_id}: {o}"

    assert page_errors == [], f"Page errors during team switch: {page_errors}"
    assert console_errors == [], f"Console errors during team switch: {console_errors}"


def test_s3_readable_labels_and_foul_hint(studio_page):
    """S3: Selecting slide_tackle_foul shows mode hint and all dropdown labels are compact without raw English suffixes."""
    page, page_errors, console_errors = studio_page

    hint = page.locator("#f_matchup_mode_hint")
    assert not hint.is_visible()

    page.select_option("#f_matchup_defender_mode", "slide_tackle_foul")
    page.wait_for_timeout(100)
    assert hint.is_visible()
    hint_txt = hint.inner_text()
    assert "Foul-Abbruch" in hint_txt and "Vorteil" in hint_txt

    for sel_id in ("#f_matchup_defender_mode", "#f_matchup_sec_defender_mode"):
        texts = page.eval_on_selector_all(f"{sel_id} option", "els => els.map(o => o.textContent || '')")
        for t in texts:
            assert "(slide_tackle_foul)" not in t
            assert "(slide_tackle_miss)" not in t
            assert "(block)" not in t

    summary_txt = page.locator("#studio_defender_matchup_summary").inner_text()
    assert "Grätsche (Foul)" in summary_txt
    assert "ghost_player" not in summary_txt.lower()
    assert page_errors == [] and console_errors == []


def test_s4_anchor_selection_live_canvas_redraw_pixel_diff(studio_page):
    """S4: Choosing matchup anchor and changing trigger_phase produces real pixel diffs on #setupCanvas."""
    page, page_errors, console_errors = studio_page
    _ensure_sequencer_with_p1_actions(page)

    canvas = page.locator("#setupCanvas")
    png_before = canvas.screenshot()

    # Pick first real defender + slide_tackle_foul + anchor p1[0] carry @ start
    first_def = page.eval_on_selector_all(
        "#f_matchup_defender_id option", "els => (els.find(o => o.value) || {}).value || ''"
    )
    assert first_def and "ghost" not in first_def.lower()
    page.select_option("#f_matchup_defender_id", first_def)
    page.select_option("#f_matchup_defender_mode", "slide_tackle_foul")
    page.select_option("#f_matchup_target_actor", "p1")
    page.select_option("#f_matchup_target_action_index", "0")
    page.select_option("#f_matchup_trigger_phase", "start")
    page.wait_for_timeout(150)

    png_start = canvas.screenshot()
    assert _png_diff_score(png_before, png_start) > 0.0, "Canvas did not redraw after selecting anchor!"

    page.select_option("#f_matchup_trigger_phase", "mid")
    page.wait_for_timeout(120)
    png_mid = canvas.screenshot()
    assert _png_diff_score(png_start, png_mid) > 0.0, "Canvas did not redraw on start -> mid phase change!"

    page.select_option("#f_matchup_trigger_phase", "end")
    page.wait_for_timeout(120)
    png_end = canvas.screenshot()
    assert _png_diff_score(png_mid, png_end) > 0.0, "Canvas did not redraw on mid -> end phase change!"

    assert page_errors == [] and console_errors == []


def test_s5_track_action_delete_reorder_remap_and_free_cursor(studio_page):
    """S5: Reordering/deleting actions remaps target_action_index cleanly and canvas pointer stays free."""
    page, page_errors, console_errors = studio_page
    _ensure_sequencer_with_p1_actions(page)

    page.select_option("#f_matchup_target_actor", "p1")
    page.select_option("#f_matchup_target_action_index", "2")
    assert page.locator("#f_matchup_target_action_index").input_value() == "2"

    # Reorder action 0 <-> 1 (index 2 stays 2)
    page.evaluate("() => moveTrackAction('p1', 0, 1)")
    page.wait_for_timeout(100)
    assert page.locator("#f_matchup_target_action_index").input_value() == "2"

    # Swap action 2 <-> 1 (index 2 becomes 1)
    page.evaluate("() => moveTrackAction('p1', 2, -1)")
    page.wait_for_timeout(100)
    assert page.locator("#f_matchup_target_action_index").input_value() == "1"

    # Delete action 0 -> index 1 shifts down to 0
    page.evaluate("() => removeTrackAction('p1', 0)")
    page.wait_for_timeout(100)
    assert page.locator("#f_matchup_target_action_index").input_value() == "0"

    # Delete anchored action 0 -> resets cleanly to ""
    page.evaluate("() => removeTrackAction('p1', 0)")
    page.wait_for_timeout(100)
    assert page.locator("#f_matchup_target_action_index").input_value() == ""

    # Free cursor / mouse drag on canvas produces zero freeze or JS error
    box = page.locator("#setupCanvas").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] * 0.4, box["y"] + box["height"] * 0.5)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.55, steps=5)
    page.mouse.up()
    page.wait_for_timeout(100)

    assert page_errors == [] and console_errors == []


def test_s6_live_payload_pydantic_roundtrip_and_verify_screenshots(studio_page):
    """S6: Browser buildPayload() validates cleanly against OpenPlayPlaybook & DefenderMatchup and saves verification PNGs."""
    page, page_errors, console_errors = studio_page
    if page.locator("#global_away_team option[value='bayern_muenchen']").count() > 0:
        page.select_option("#global_away_team", "bayern_muenchen")
        page.wait_for_timeout(120)
    _ensure_sequencer_with_p1_actions(page)

    real_defs = page.eval_on_selector_all(
        "#f_matchup_defender_id option", "els => els.map(o => o.value).filter(Boolean)"
    )
    assert len(real_defs) >= 2
    d1, d2 = real_defs[0], real_defs[1]

    page.select_option("#f_matchup_defender_id", d1)
    page.select_option("#f_matchup_defender_mode", "slide_tackle_foul")
    page.select_option("#f_matchup_target_actor", "p1")
    page.select_option("#f_matchup_target_action_index", "0")
    page.select_option("#f_matchup_trigger_phase", "mid")

    # Open secondary defender <details> so both slots are visible for screenshot & payload check
    page.locator("#shared_defense_behavior_block details summary").click()
    page.select_option("#f_matchup_sec_defender_id", d2)
    page.select_option("#f_matchup_sec_defender_mode", "block")
    page.select_option("#f_matchup_sec_target_actor", "p2")
    page.select_option("#f_matchup_sec_target_action_index", "1")
    page.select_option("#f_matchup_sec_trigger_phase", "impact")
    page.wait_for_timeout(150)

    payload = page.evaluate("() => buildPayload()")
    assert "ghost_player" not in json.dumps(payload).lower()

    pb_obj = OpenPlayPlaybook.model_validate(payload)
    assert len(pb_obj.defender_matchups) == 2

    m0 = DefenderMatchup.model_validate(pb_obj.defender_matchups[0])
    assert m0.defender_id == d1
    assert m0.mode == "slide_tackle_foul"
    assert m0.target_actor == "p1"
    assert m0.target_action_index == 0
    assert m0.trigger_phase == "mid"

    m1 = DefenderMatchup.model_validate(pb_obj.defender_matchups[1])
    assert m1.defender_id == d2
    assert m1.mode == "block"
    assert m1.target_actor == "p2"
    assert m1.target_action_index == 1
    assert m1.trigger_phase == "impact"

    # Save visual verification screenshots into scratch/ui_playwright_verify/
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    panel_el = page.locator("#shared_defense_behavior_block")
    panel_el.scroll_into_view_if_needed()
    panel_el.screenshot(path=str(VERIFY_DIR / "matchup_panel.png"))

    # Capture pitch stage (background image + canvas overlay together)
    stage_el = page.locator("#setupCanvas").locator("..")
    stage_el.scroll_into_view_if_needed()
    stage_el.screenshot(path=str(VERIFY_DIR / "pitch_anchor_preview.png"))

    assert (VERIFY_DIR / "matchup_panel.png").is_file()
    assert (VERIFY_DIR / "pitch_anchor_preview.png").is_file()
    assert page_errors == [] and console_errors == []
