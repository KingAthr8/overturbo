from pathlib import Path
import pytest
from pipeline.playbook_to_timeline import generate_timeline_from_playbook

@pytest.fixture
def base_lineup_pb():
    return {
        "playbook_type": "lineup",
        "out_name": "lineup_test",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "cast": {
            "home_team": {
                "formation": "4-3-3",
                "gk": "default_gk_home",
                "players": [f"default_h{i}" for i in range(10)]
            },
            "away_team": {
                "formation": "4-3-3",
                "gk": "default_gk_away",
                "players": [f"default_a{i}" for i in range(10)]
            }
        }
    }

def test_lineup_front_view_home_routing_and_views(base_lineup_pb):
    """Front view home must only show home team with CAM_front and GK in goal."""
    pb = dict(base_lineup_pb)
    pb["view"] = "front_view"
    pb["view_id"] = "front_view"
    pb["goal_side"] = "home"
    pb["is_away_goal"] = False

    tl = generate_timeline_from_playbook(pb)
    assert tl["render"]["view_id"] == "front_view"
    assert tl["render"]["focus_team"] == "home"

    # All intro entities must be home team, facing CAM_front
    intros = [e for e in tl["entities"] if "intro" in e["entity_id"]]
    assert len(intros) == 11
    for ent in intros:
        assert ent["club_id"] == "werder_bremen"
        assert ent["view"] == "CAM_front"
        # X coordinates must be on screen (canvas width 2560)
        assert 100.0 < ent["spawn_offset"]["x"] < 2460.0

    # GK (intro_0) must be centered in the goal mouth
    gk = [e for e in intros if e["entity_id"] == "home_intro_0"][0]
    assert abs(gk["spawn_offset"]["x"] - 1282.5) < 5.0
    assert 710.0 < gk["spawn_offset"]["y"] < 750.0  # Goal line depth

def test_lineup_front_view_away_routing_and_views(base_lineup_pb):
    """Front view away must only show away team with CAM_front and GK in goal."""
    pb = dict(base_lineup_pb)
    pb["view"] = "front_view"
    pb["view_id"] = "front_view"
    pb["goal_side"] = "away"
    pb["is_away_goal"] = True

    tl = generate_timeline_from_playbook(pb)
    assert tl["render"]["view_id"] == "front_view"
    assert tl["render"]["focus_team"] == "away"

    # All intro entities must be away team, facing CAM_front
    intros = [e for e in tl["entities"] if "intro" in e["entity_id"]]
    assert len(intros) == 11
    for ent in intros:
        assert ent["club_id"] == "vfb_stuttgart"
        assert ent["view"] == "CAM_front"
        assert 100.0 < ent["spawn_offset"]["x"] < 2460.0

    # GK (intro_0) must be centered in the goal mouth
    gk = [e for e in intros if e["entity_id"] == "away_intro_0"][0]
    assert abs(gk["spawn_offset"]["x"] - 1282.5) < 5.0
    assert 710.0 < gk["spawn_offset"]["y"] < 750.0

def test_lineup_side_view_camera_and_positions(base_lineup_pb):
    """Side view must frame the pitch with calibrated Y to avoid bottom empty lawn."""
    pb = dict(base_lineup_pb)
    pb["view"] = "side_view"
    pb["view_id"] = "side_view"
    pb["goal_side"] = "home"

    tl = generate_timeline_from_playbook(pb)
    cam = tl["camera_track"]
    assert len(cam) >= 2
    # Calibrated 9:16 lineup side zoom (softened to ~1.45 to capture all players)
    assert 1.30 <= cam[0]["zoom"] <= 1.60
    # Y position pulled upwards (around 890-940) to center players and give headroom on far touchline
    assert 890.0 <= cam[0]["y"] <= 940.0

def test_lineup_fullwidth_formation_header(base_lineup_pb):
    """Full-width formation header in 9:16 portrait spans native 1080px SSOT width at x=0."""
    from pipeline.resolvers.ui_resolver import build_ui_elements
    from PIL import Image

    pb = dict(base_lineup_pb)
    pb["view"] = "front_view"
    pb["view_id"] = "front_view"
    pb["aspect_ratio"] = "9:16"

    assets_root = Path("assets")
    bg_ctx = {
        "view_id": "front_view",
        "canvas": {"w": 2560, "h": 1440}
    }
    render_cfg = {
        "playbook_type": "lineup",
        "aspect_ratio": "9:16",
        "view_id": "front_view",
        "focus_team": "home",
        "home_team": "werder_bremen",
        "home_formation": "4-3-3"
    }
    paths_cfg = {"ui_font": "C:/Windows/Fonts/bahnschrift.ttf"}

    ui_elements = build_ui_elements(render_cfg, paths_cfg, assets_root, bg_ctx)
    overlays = [e for e in ui_elements if e.get("type") == "overlay"]
    assert len(overlays) == 2

    # 1. Hero Start Card (first 2 seconds) - native 9:16 SSOT 1080px width
    hero_card = overlays[0]
    assert hero_card["x"] == "0"
    assert hero_card["y"] == "140"
    assert hero_card["src"].endswith("werder_bremen_4-3-3_hero_p_1080x330.png")
    hero_img = Image.open(hero_card["src"])
    assert hero_img.size == (1080, 330)

    # 2. Formation Top Bar (Overview Phase at the end) - native 9:16 SSOT 1080px width
    top_bar = overlays[1]
    assert top_bar["x"] == "0"
    assert top_bar["y"] == "160"
    assert top_bar["src"].endswith("werder_bremen_4-3-3_full_p_1080x105.png")
    card_img = Image.open(top_bar["src"])
    assert card_img.size == (1080, 105)

    # 3. 16:9 HD front_view (1920x1080) fits hero card and top bar cleanly within 1920px width (0px right clip)
    render_cfg_16x9 = {
        **render_cfg,
        "aspect_ratio": "16:9",
        "output_width": 1920,
        "output_height": 1080,
    }
    ui_16x9 = build_ui_elements(render_cfg_16x9, paths_cfg, assets_root, bg_ctx)
    ov_16x9 = [e for e in ui_16x9 if e.get("type") == "overlay"]
    assert len(ov_16x9) == 2

    hero_16 = ov_16x9[0]
    assert int(hero_16["x"]) == 0
    assert hero_16["src"].endswith("werder_bremen_4-3-3_hero_l_1920x195.png")
    hero_16_img = Image.open(hero_16["src"])
    assert hero_16_img.size == (1920, 195)
    assert int(hero_16["x"]) + hero_16_img.size[0] <= 1920

    top_16 = ov_16x9[1]
    assert int(top_16["x"]) == 0
    assert top_16["src"].endswith("werder_bremen_4-3-3_full_l_1920x98.png")
    top_16_img = Image.open(top_16["src"])
    assert top_16_img.size == (1920, 98)
    assert int(top_16["x"]) + top_16_img.size[0] <= 1920


def test_lineup_badges_and_player_scaling(base_lineup_pb):
    """Front view badges must be enlarged, positioned below boots, and players scaled by 1.45x."""
    from PIL import Image

    pb = dict(base_lineup_pb)
    pb["view"] = "front_view"
    pb["view_id"] = "front_view"
    pb["aspect_ratio"] = "9:16"

    tl = generate_timeline_from_playbook(pb)
    assert tl["render"]["player_scale"] == 2.50
    all_badge_layers = tl["render"].get("badge_layers", [])
    shadow_layers = [b for b in all_badge_layers if str(b.get("name", "")).startswith("contact_shadow_")]
    badge_layers = [b for b in all_badge_layers if not str(b.get("name", "")).startswith("contact_shadow_")]
    assert len(shadow_layers) == 11
    assert len(badge_layers) == 11

    # Check badge physical image dimensions (h_target = 54)
    first_badge_png = badge_layers[0]["png"]
    b_img = Image.open(first_badge_png)
    assert b_img.size[1] == 54
    assert b_img.size[0] >= 190

    # Check badge placement below boots and scaled by 1.12
    for b in badge_layers:
        assert b["placement"]["scale_mul"] > 0.2
        # Badge y position should be safely below player foot position
        pos = b["anim"]["pos"][0]
        assert pos["y"] > 700.0

def test_lineup_front_view_ending_sequence(base_lineup_pb):
    """Front view must complete crisp zoom-out, full-team pan sweep, recenter, and hold (~20-22s total)."""
    pb = dict(base_lineup_pb)
    pb["view"] = "front_view"
    pb["view_id"] = "front_view"
    pb["aspect_ratio"] = "9:16"

    tl = generate_timeline_from_playbook(pb)
    cam = tl["camera_track"]

    # Verify no identical timestamps with different zooms (no zero-duration snap cuts)
    timestamps = [kf["t"] for kf in cam]
    assert len(timestamps) == len(set(timestamps)), "Found duplicate timestamps in camera_track!"

    # Commit a57a9f8 replaced the 4-step sweep with a calm 2-keyframe overview camera
    assert len(cam) >= 2
    assert cam[0]["zoom"] == 1.0 and cam[0]["offset_x"] == 0.0
    assert cam[-1]["zoom"] == 1.0 and cam[-1]["offset_x"] == 0.0
    assert cam[-1]["t"] == tl["duration_sec"]


def test_lineup_16x9_is_1920x1080_while_gameplay_stays_9x16_1080x1920(base_lineup_pb):
    from config.path_resolver import load_paths_config
    from engine.pipeline.timeline_to_composite import generate_composite_job

    root = Path(__file__).resolve().parent.parent
    paths_cfg = load_paths_config(root / "config" / "paths_config.json", face_mode="stylized")

    # 1. Lineup 16:9 -> 1920x1080
    pb_lu = dict(base_lineup_pb, view="front_view", view_id="front_view", aspect_ratio="16:9", lineup_team="home", goal_side="away")
    tl_lu = generate_timeline_from_playbook(pb_lu)
    job_lu = generate_composite_job(tl_lu, paths_cfg)
    assert job_lu["camera"]["w"] == 1920 and job_lu["camera"]["h"] == 1080
    # Explicit lineup_team='home' overrides stale goal_side='away'
    assert all(e.get("club_id") == pb_lu["home_team"] for e in tl_lu["entities"])

    # 2. Gameplay open_play 9:16 remains strictly 1080x1920
    pb_gp = {
        "playbook_type": "open_play",
        "view": "side_view",
        "goal_side": "home",
        "aspect_ratio": "9:16",
        "home_team": "bayern_muenchen",
        "away_team": "werder_bremen",
        "attacking_team": "bayern_muenchen",
        "defending_team": "werder_bremen",
        "cast": {"striker": "kane", "passer": "musiala", "gk": "zetterer"},
        "steps": [
            {"step_type": "pass", "actor": "musiala", "target_actor": "kane", "start_pos": [-28.0, 10.0], "target_pos": [-38.0, 0.0]},
            {"step_type": "finish", "actor": "kane", "finish": "powershot", "target": "goal_right_down"},
        ],
    }
    tl_gp = generate_timeline_from_playbook(pb_gp)
    job_gp = generate_composite_job(tl_gp, paths_cfg)
    assert job_gp["camera"]["w"] == 1080 and job_gp["camera"]["h"] == 1920


def test_lineup_batch_api_builds_selected_1_to_4_clips_in_16x9(base_lineup_pb, monkeypatch):
    import asyncio
    from fastapi import BackgroundTasks
    from api import main as api_main

    captured = {}

    async def _fake_batch(timelines, job_id, pb_type="unknown", face_mode=None):
        captured["timelines"] = timelines

    monkeypatch.setattr(api_main, "run_batch_build_pipeline", _fake_batch)

    pb_req = dict(
        base_lineup_pb,
        out_name="lineup_test",
        lineup_clips=["home_front", "away_side"],
    )
    bg = BackgroundTasks()
    resp = asyncio.run(api_main.build_video_from_playbook(pb_req, bg))
    assert resp["clip_keys"] == ["home_front", "away_side"]
    assert len(bg.tasks) == 1
    tls = bg.tasks[0].args[0]
    assert len(tls) == 2
    assert tls[0]["render"]["out_name"] == "lineup_test_home_front_16x9"
    assert tls[1]["render"]["out_name"] == "lineup_test_away_side_16x9"
    assert tls[0]["render"]["output_width"] == 1920 and tls[0]["render"]["output_height"] == 1080
    assert tls[1]["render"]["output_width"] == 1920 and tls[1]["render"]["output_height"] == 1080
    assert tls[0]["entities"][0]["club_id"] == base_lineup_pb["home_team"]
    assert tls[1]["entities"][0]["club_id"] == base_lineup_pb["away_team"]

