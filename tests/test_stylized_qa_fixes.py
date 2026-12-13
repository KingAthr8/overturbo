"""Regression tests for the 4 Stylized-Video QA fixes (Bayern vs. Leverkusen)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = PROJECT_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))


# ---------------------------------------------------------------------------
# 1. Global Player Scaling, Generic Sprite Normalization & Wall Spacing
# ---------------------------------------------------------------------------

def test_projection_scales_match_physical_goal_and_ball_dimensions():
    """Player & ball projections in front_view and side_view match 2.44m goal & 0.22m ball."""
    from pipeline.core.background import resolve_background

    paths_cfg = {"assets_root": str(PROJECT_ROOT / "assets")}

    # Front view: goal height = 706.0 - 547.5 = 158.5 px (2.44 m -> 64.96 px/m)
    bg_front = resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg)
    p_front = bg_front["player_projection"]
    b_front = bg_front["prop_projection"]
    # 1.80m player (412 px canonical standing sprite) at goal line: target ~116.9 px
    player_h_front = 412.0 * p_front["scale_far"]
    assert 110.0 <= player_h_front <= 122.0, f"front_view player_h={player_h_front}"
    # 0.22m ball (942 px alpha diameter * 0.0732) at goal line: target ~14.3 px
    ball_d_front = 942.0 * 0.0732 * b_front["scale_far"]
    assert 13.0 <= ball_d_front <= 16.0, f"front_view ball_d={ball_d_front}"

    # Side view: goal center y=863.5, goal height ~153.5 px (2.44 m -> 62.91 px/m)
    bg_side = resolve_background({"view_id": "side_view", "goal_side": "home"}, paths_cfg)
    p_side = bg_side["player_projection"]
    b_side = bg_side["prop_projection"]
    t_goal = (863.5 - p_side["y_far"]) / (p_side["y_near"] - p_side["y_far"])
    side_p_scale = p_side["scale_far"] + t_goal * (p_side["scale_near"] - p_side["scale_far"])
    side_b_scale = b_side["scale_far"] + t_goal * (b_side["scale_near"] - b_side["scale_far"])
    player_h_side = 418.0 * side_p_scale
    ball_d_side = 942.0 * 0.0732 * side_b_scale
    assert 105.0 <= player_h_side <= 120.0, f"side_view player_h={player_h_side}"
    assert 12.5 <= ball_d_side <= 15.5, f"side_view ball_d={ball_d_side}"


def test_generic_sprite_figure_height_normalization(tmp_path):
    """Different sprite resolutions / camera framings normalize cleanly to canonical 412px figure."""
    from pipeline.core.player_segments import (
        _SPRITE_NORM_CACHE,
        compute_sprite_scale_norm_factor,
    )

    _SPRITE_NORM_CACHE.clear()

    def _make_sprite(player_id: str, action: str, canvas_w: int, canvas_h: int, fig_h: int) -> None:
        cam_dir = tmp_path / "test_club" / "home" / player_id / action / "CAM_front"
        cam_dir.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        y0 = max(0, (canvas_h - fig_h) // 2)
        for y in range(y0, min(canvas_h, y0 + fig_h)):
            for x in range(canvas_w // 2 - 20, canvas_w // 2 + 20):
                im.putpixel((x, y), (220, 30, 30, 255))
        im.save(cam_dir / "0001.webp")

    # 1. Canonical 1024x1080 stylized sprite (412px figure) -> 1.0
    _make_sprite("p_stylized", "idle", 1024, 1080, 412)
    assert compute_sprite_scale_norm_factor(tmp_path, "test_club", "home", "p_stylized") == 1.0

    # 2. Legacy 1920x1080 photo sprite (~770px figure) -> ~0.535
    _make_sprite("p_legacy_photo", "idle", 1920, 1080, 770)
    f_photo = compute_sprite_scale_norm_factor(tmp_path, "test_club", "home", "p_legacy_photo")
    assert 0.52 <= f_photo <= 0.55

    # 3. Half-res 512x540 sprite (206px figure) -> 2.0
    _make_sprite("p_half_res", "idle", 512, 540, 206)
    f_half = compute_sprite_scale_norm_factor(tmp_path, "test_club", "home", "p_half_res")
    assert f_half == pytest.approx(2.0, abs=0.02)

    # 4. Crouched GK idle (348px figure) -> 1.0 (not stretched!)
    _make_sprite("p_gk", "gk_idle", 1024, 1080, 348)
    assert compute_sprite_scale_norm_factor(tmp_path, "test_club", "home", "p_gk") == 1.0


def test_freekick_wall_spacing_scales_proportionally():
    """Freekick wall spacing uses get_player_scale and grows proportionally (>28px at 22m)."""
    from pipeline.core.background import resolve_background
    from pipeline.physics.player_physics import get_player_scale

    paths_cfg = {"assets_root": str(PROJECT_ROOT / "assets")}
    bg_front = resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg)
    # Typical 22m freekick wall around y=810 in front_view
    wall_scale = get_player_scale(810.0, bg_front)
    wall_dist_px = 100.0 * wall_scale
    assert wall_dist_px >= 28.0, f"Wall spacing too cramped: {wall_dist_px:.2f}px"


# ---------------------------------------------------------------------------
# 2. Open Play side_view:away Track Direction & Hydration Race Guard
# ---------------------------------------------------------------------------

def test_open_play_away_goal_tracks_move_toward_right_goal():
    """Bayern vs. Leverkusen Open Play ingests as side_view:away with tracks moving right."""
    from pipeline.core.director_prefill import build_sequencer_tracks_from_playbook
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook

    sc = json.loads((PROJECT_ROOT / "config" / "scenarios" / "bayern_vs_leverkusen_open_play_highlight.json").read_text(encoding="utf-8"))
    ev = MatchEventPayload(**{k: v for k, v in sc.items() if k in MatchEventPayload.model_fields})
    pb = convert_match_event_to_playbook(ev)
    assert pb["goal_side"] == "away"
    assert pb["is_away_goal"] is True

    tracks = build_sequencer_tracks_from_playbook(pb)
    p1 = tracks["p1"]
    p2 = tracks["p2"]
    # Away goal is on the right (x=2204): carry, pass, and run must all increase X!
    p1_spawn_x = p1["spawn_pos"]["x"]
    p1_carry_x = p1["actions"][0]["target_pos"]["x"]
    p1_pass_x = p1["actions"][1]["target_pos"]["x"]
    p2_spawn_x = p2["spawn_pos"]["x"]
    p2_run_x = p2["actions"][0]["target_pos"]["x"]
    assert p1_carry_x > p1_spawn_x, f"Musiala carry went backwards: {p1_spawn_x} -> {p1_carry_x}"
    assert p1_pass_x > p1_carry_x, f"Musiala pass went backwards: {p1_carry_x} -> {p1_pass_x}"
    assert p2_run_x > p2_spawn_x, f"Kane run went backwards: {p2_spawn_x} -> {p2_run_x}"


def test_sportmonks_prefill_skips_async_reproject_on_hydration():
    """Hydration calls onViewChange({ skipReproject: true }) so async anchor loads never mirror tracks."""
    prefill_js = (PROJECT_ROOT / "api" / "static" / "sportmonks_prefill.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    assert "onViewChange({ skipReproject: true })" in prefill_js
    assert "async function onViewChange(options = {})" in index_html
    assert "const skipReproject = Boolean(options && options.skipReproject);" in index_html
    assert "if (!skipReproject && (oldView !== newView || oldSide !== newSide))" in index_html


# ---------------------------------------------------------------------------
# 3. UI Penalty GK Dive Default & Keeper Freeze Rule
# ---------------------------------------------------------------------------

def test_ui_penalty_gk_dive_defaults_to_auto_not_idle():
    """In index.html onOutcomeChange(), 'auto' must be the default option for goal outcomes."""
    index_html = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")
    fn_start = index_html.index("function onOutcomeChange()")
    fn_block = index_html[fn_start : fn_start + 1500]
    idx_auto = fn_block.index('<option value="auto">')
    idx_idle = fn_block.index('<option value="idle">')
    assert idx_auto < idx_idle, "f_gk_dive must default to 'auto' before 'idle'"


def test_penalty_resolver_gk_dives_on_auto_and_obeys_freeze_rule():
    """Penalty resolver with gk_dive='auto' dives actively and freezes at landing without drift."""
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch
    from pipeline.playbook_models import PenaltyPlaybook
    from pipeline.resolvers.penalty_timeline import build_penalty_timeline

    pb = PenaltyPlaybook(
        playbook_type="penalty",
        view="front_view",
        target="goal_left_corner",
        is_goal=True,
        gk_dive="auto",
        gk_behavior="block",
        cast={"shooter": "kane", "gk": "flekken"},
    )
    paths_cfg = {
        "assets_root": str(PROJECT_ROOT / "assets"),
        "project_root": str(PROJECT_ROOT),
        "actions_dir": str(PROJECT_ROOT / "config" / "actions"),
    }
    bg_ctx = resolve_background({"view_id": "front_view", "goal_side": "home"}, paths_cfg)
    pitch = Pitch(bg_ctx)
    tl = build_penalty_timeline(pb, pitch, "front_view", bg_ctx=bg_ctx)
    gk_ent = next(e for e in tl["entities"] if e.get("entity_id") == "player_gk")
    act_ids = [a.get("action_id") for a in gk_ent["actions"]]
    assert any(
        any(k in str(aid) for k in ("gk_jump", "gk_block", "gk_falling", "gk_catch"))
        for aid in act_ids
    ), f"GK stayed idle in penalty: {act_ids}"

    # Keeper Freeze Rule: final segment stays at constant landing (x, y)
    last_act = gk_ent["actions"][-1]
    routes = last_act.get("routes") or last_act.get("route") or []
    if len(routes) >= 2:
        assert routes[0].get("x") == routes[-1].get("x")
        assert routes[0].get("y") == routes[-1].get("y")


# ---------------------------------------------------------------------------
# 4a. Trimmed Action Audio Cue Offset
# ---------------------------------------------------------------------------

def test_trimmed_pass_action_audio_cue_subtracts_trim_start():
    """pass_r (frame_start=8, contact_frame=15) fires kick_pass at t_start + 7/30s even if start_frame=1."""
    from pipeline.core.audio_sfx import extract_audio_cues_from_timeline

    timeline = {
        "render": {"fps": 30},
        "duration_sec": 3.0,
        "entities": [
            {
                "entity_id": "player_musiala",
                "player_id": "musiala",
                "actions": [
                    {"action_id": "fast_run", "duration_sec": 0.875, "start_frame": 1},
                    {"action_id": "pass_r", "duration_sec": 0.583, "start_frame": 1},
                ],
            }
        ],
        "props": [],
    }
    cues = extract_audio_cues_from_timeline(timeline, project_root=PROJECT_ROOT)
    pass_cues = [c for c in cues if c.get("cue_id") == "kick_pass"]
    assert len(pass_cues) == 1
    # 0.875 + (15 - 8) / 30 = 1.1083 -> 1.108s (not 1.342s!)
    assert pass_cues[0]["t_start"] == pytest.approx(1.108, abs=0.002)
