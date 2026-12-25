import json
import sys
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from config.path_resolver import load_paths_config
from engine.pipeline.core.common import resolve_club_logo_path
from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.resolvers.lineup_timeline import get_formation_positions
from engine.pipeline.resolvers.ui_resolver import build_ui_elements
from engine.pipeline.timeline_to_composite import generate_composite_job


def _check_canvas_bounds(pos_list, zoom_list, aspect_ratio="9:16", canvas_w=2560.0, canvas_h=1440.0):
    is_p = "9:16" in aspect_ratio
    out_w, out_h = (1440.0, 2560.0) if is_p else (canvas_w, canvas_h)
    base_zoom = max(out_w / canvas_w, out_h / canvas_h)
    for kf in pos_list:
        t = float(kf["t"])
        # Match zoom at time t (nearest preceding or interpolated)
        z = 1.0
        for zk in zoom_list:
            if float(zk["t"]) <= t + 1e-6:
                z = float(zk.get("zoom", 1.0))
        tot_z = max(1.0, z) * base_zoom
        half_w = min(canvas_w / 2.0, (out_w / 2.0) / tot_z)
        half_h = min(canvas_h / 2.0, (out_h / 2.0) / tot_z)
        assert half_w - 1.0 <= float(kf["x"]) <= canvas_w - half_w + 1.0, (
            f"Camera X={kf['x']} out of canvas bounds [{half_w:.1f}, {canvas_w - half_w:.1f}] at zoom={z}"
        )
        assert half_h - 1.0 <= float(kf["y"]) <= canvas_h - half_h + 1.0, (
            f"Camera Y={kf['y']} out of canvas bounds [{half_h:.1f}, {canvas_h - half_h:.1f}] at zoom={z}"
        )


def test_dynamic_celebration_camera_pan_follow_and_canvas_clamp():
    scenario_path = PROJECT_ROOT / "config" / "scenarios" / "real_bundesliga_stuttgart_goal.json"
    sc_data = json.loads(scenario_path.read_text(encoding="utf-8-sig"))

    # 1. 9:16 front_view celebration camera
    sc_916 = dict(sc_data, view="front_view", aspect_ratio="9:16")
    pb_916 = convert_match_event_to_playbook(MatchEventPayload(**sc_916), project_root=PROJECT_ROOT)
    tl_916 = generate_timeline_from_playbook(pb_916)

    t_goal = float(tl_916["goal_event"]["t_goal"])
    cam_916 = tl_916["camera_track"]
    post_goal_kfs = [k for k in cam_916 if float(k["t"]) >= t_goal - 0.01]
    assert len(post_goal_kfs) >= 4, f"Expected >= 4 post-goal camera keyframes, got {len(post_goal_kfs)}"

    # Commit 696dae8: impact hold at t_goal + 0.35s, pan arrival at t_goal + 0.95s, active follow to end
    assert any(abs(float(k["t"]) - (t_goal + 0.35)) < 0.05 for k in post_goal_kfs)
    arrive_kfs = [k for k in post_goal_kfs if abs(float(k["t"]) - (t_goal + 0.95)) < 0.05]
    assert arrive_kfs, "Expected celebration zoom-in arrival keyframe near t_goal + 0.95s"
    assert 2.00 <= float(arrive_kfs[0]["zoom"]) <= 2.25
    assert arrive_kfs[0].get("continuous_follow") is True
    assert str(arrive_kfs[0].get("target_id", "")).startswith("player_")

    # Verify vigorous horizontal celebration sprint (>= 240px) AND >= 1.2s visible raise_arms pose
    scorer_ent = next(e for e in tl_916["entities"] if e.get("entity_id") == arrive_kfs[0].get("target_id"))
    celeb_runs = [a for a in scorer_ent["actions"] if a.get("action_id") == "fast_run"]
    assert celeb_runs and abs(float(celeb_runs[-1]["routes"][-1]["x"])) >= 240.0
    # 8-way celebration camera angles in front_view: diagonal forward run -> CAM_front_left/right; raise_arms faces camera
    last_run = celeb_runs[-1]
    r_dx = float(last_run["routes"][-1]["x"])
    r_dy = float(last_run["routes"][-1]["y"])
    if r_dy > 15.0:
        assert last_run["view"] == ("CAM_front_right" if r_dx >= 0.0 else "CAM_front_left"), (
            f"Expected diagonal celebration fast_run view CAM_front_*, got {last_run['view']} for ({r_dx}, {r_dy})"
        )
    raise_acts = [a for a in scorer_ent["actions"] if a.get("action_id") == "raise_arms"]
    assert raise_acts and float(raise_acts[-1].get("duration_sec", 0.0)) >= 1.2
    assert raise_acts[-1]["view"] in ("CAM_front", "CAM_front_left", "CAM_front_right"), (
        f"Expected raise_arms in front_view to face camera, got {raise_acts[-1]['view']}"
    )

    # Verify compiled composite camera track stays strictly inside 2560x1440 canvas (no black borders!)
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    comp_916 = generate_composite_job(tl_916, paths_cfg)
    cam_anim = comp_916["camera"]["anim"]
    assert len(cam_anim["pos"]) >= 8, "Expected continuous_follow sampling in composite camera track"
    _check_canvas_bounds(cam_anim["pos"], cam_anim["zoom"], aspect_ratio="9:16")

    # 2. 16:9 front_view celebration camera (1.35x..1.55x zoom-in & strictly clamped)
    sc_169 = dict(sc_data, view="front_view", aspect_ratio="16:9")
    pb_169 = convert_match_event_to_playbook(MatchEventPayload(**sc_169), project_root=PROJECT_ROOT)
    tl_169 = generate_timeline_from_playbook(pb_169)
    cam_169 = tl_169.get("camera_track") or []
    post_169 = [k for k in cam_169 if float(k["t"]) >= float(tl_169["goal_event"]["t_goal"]) - 0.01]
    assert len(post_169) >= 4
    celeb_z_169 = max(float(k["zoom"]) for k in post_169)
    assert 1.35 <= celeb_z_169 <= 1.55, f"Expected 16:9 celebration zoom in [1.35, 1.55], got {celeb_z_169}"
    comp_169 = generate_composite_job(tl_169, paths_cfg)
    _check_canvas_bounds(comp_169["camera"]["anim"]["pos"], comp_169["camera"]["anim"]["zoom"], aspect_ratio="16:9")


def test_lineup_front_view_pacing_disjoint_badges_safe_margin_and_tts():
    pb = {
        "playbook_type": "lineup",
        "out_name": "paket_d_front_test",
        "view": "front_view",
        "view_id": "front_view",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "home_gk_kit": "gk_away",
        "away_gk_kit": "gk_away",
        "cast": {
            "home_team": {
                "formation": "4-3-3",
                "gk": "hein",
                "players": ["friedl", "pieper", "deman", "arthur", "lynen", "regeer", "reis", "dinkci", "fullkrug", "njinmah"],
            },
            "away_team": {
                "formation": "4-3-3",
                "gk": "bredlow",
                "players": ["mittelstaedt", "chabot", "zagadou", "vagnoman", "stiller", "karazor", "fuehrich", "leweling", "undav", "demirovic"],
            },
        },
    }
    tl = generate_timeline_from_playbook(pb)

    # 1. Audio-driven row-by-row pacing (~11.0-16.0s default without TTS beats)
    assert 11.0 <= float(tl["duration_sec"]) <= 23.0, f"Expected front_view duration in [11.0, 23.0]s, got {tl['duration_sec']}s"

    # 2. 11 player name badges (excluding 11 contact shadows) & top z_index (5000.0 -> never covered by foreground players!)
    badges = [b for b in tl["render"]["badge_layers"] if not str(b.get("name", "")).startswith("contact_shadow_")]
    assert len(badges) == 11
    for b in badges:
        assert float(b["placement"]["z_index"]) >= 5000.0

    # 2b. Verify compiled composite camera stays within canvas bounds and <= 2.56 zoom
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    comp_front = generate_composite_job(tl, paths_cfg)
    assert max(float(z["zoom"]) for z in comp_front["camera"]["anim"]["zoom"]) <= 2.56
    _check_canvas_bounds(comp_front["camera"]["anim"]["pos"], comp_front["camera"]["anim"]["zoom"], aspect_ratio="9:16")

    # 4. TTS fallback name bug fixed (never "str")
    tts_name = tl["render"].get("tts_team_name", "")
    assert tts_name and tts_name != "str" and "werder" in tts_name.lower()

    # 5. UI overlays: Hero Card and Formation Top Bar strictly disjoint & dark pill contrast
    ui = build_ui_elements(
        tl["render"],
        {"ui_font": "C:/Windows/Fonts/bahnschrift.ttf"},
        PROJECT_ROOT / "assets",
        {"view_id": "front_view", "canvas": {"w": 2560, "h": 1440}},
    )
    overlays = [e for e in ui if e.get("type") == "overlay"]
    assert len(overlays) == 2
    assert float(tl["render"]["summary_start_t"]) <= float(tl["render"]["title_intro_sec"])
    # Check pill background in formation top bar is dark broadcast navy, not solid white
    top_bar_img = Image.open(overlays[1]["src"]).convert("RGBA")
    # Sample inside the right-hand pill box border area (scaled proportionally for 1080px SSOT width)
    px_x = int(round(1195 * top_bar_img.width / 1440.0))
    px_y = int(round(52 * top_bar_img.height / 140.0))
    r, g, b_px, a_px = top_bar_img.getpixel((px_x, px_y))
    assert not (r > 235 and g > 235 and b_px > 235), f"Formation pill background should be dark, got RGB=({r},{g},{b_px})"


def test_lineup_side_view_stagger_gk_camera_bounds_crests_and_badges():
    # 1. Tactical X-staggering inside 4-man defense & 3-man midfield (no flat table-football rods)
    pos_433 = get_formation_positions("4-3-3", "home")
    def_xs = [pos_433[i][0] for i in range(1, 5)]  # 4 defenders: LB, LCB, RCB, RB
    assert def_xs[0] < def_xs[1] and def_xs[3] < def_xs[2], f"Fullbacks should sit further forward than CBs: {def_xs}"
    mid_xs = [pos_433[i][0] for i in range(5, 8)]  # 3 midfielders: LCM, CDM, RCM
    assert mid_xs[1] > mid_xs[0] and mid_xs[1] > mid_xs[2], f"Central #6 should sit deeper than #8s: {mid_xs}"

    # 2. Full side_view timeline check
    pb = {
        "playbook_type": "lineup",
        "out_name": "paket_d_side_test",
        "view": "side_view",
        "view_id": "side_view",
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "vfb_stuttgart",
        "home_kit": "away",
        "away_kit": "away",
        "home_gk_kit": "gk_away",
        "away_gk_kit": "gk_away",
        "match_context": {
            "home_team": "SVW",
            "away_team": "VFB",
            "home_score": 0,
            "away_score": 0,
            "time_str": "00:00",
        },
        "cast": {
            "home_team": {
                "formation": "4-3-3",
                "gk": "hein",
                "players": ["friedl", "pieper", "deman", "arthur", "lynen", "regeer", "reis", "dinkci", "fullkrug", "njinmah"],
            },
            "away_team": {
                "formation": "4-3-3",
                "gk": "bredlow",
                "players": ["mittelstaedt", "chabot", "zagadou", "vagnoman", "stiller", "karazor", "fuehrich", "leweling", "undav", "demirovic"],
            },
        },
    }
    tl = generate_timeline_from_playbook(pb)
    cam = tl["camera_track"]
    home_gk_x = float(tl["render"]["home_gk_x"])
    side_zoom = float(cam[0]["zoom"])
    half_view_w = 405.0 / side_zoom

    # Single-club 11-player side_view: home GK is visible in start frame, rightmost visible player in end frame
    visible_player_xs = [
        float(e["spawn_offset"]["x"])
        for e in tl["entities"]
        if "player" in str(e.get("entity_id", "")) and 0.0 <= float(e["spawn_offset"]["x"]) <= 2560.0
    ]
    assert len(visible_player_xs) == 11
    assert float(cam[0]["x"]) - half_view_w <= home_gk_x <= float(cam[0]["x"]) + half_view_w
    assert float(cam[-1]["x"]) - half_view_w <= max(visible_player_xs) <= float(cam[-1]["x"]) + half_view_w

    # Verify compiled composite camera track stays strictly inside 2560x1440 canvas
    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")
    comp_side = generate_composite_job(tl, paths_cfg)
    _check_canvas_bounds(comp_side["camera"]["anim"]["pos"], comp_side["camera"]["anim"]["zoom"], aspect_ratio="9:16")

    # 3. Side-view name badges: 11 badges for the presented club
    side_badges = tl["render"].get("badge_layers", [])
    assert len(side_badges) == 11

    # 4. Both club crests resolved even when match_context uses 3-letter codes ('SVW' / 'VFB')
    assert resolve_club_logo_path(PROJECT_ROOT / "assets", "SVW") is not None
    assert resolve_club_logo_path(PROJECT_ROOT / "assets", "VFB") is not None
    ui = build_ui_elements(
        tl["render"],
        {"ui_font": "C:/Windows/Fonts/bahnschrift.ttf"},
        PROJECT_ROOT / "assets",
        {"view_id": "side_view", "canvas": {"w": 2560, "h": 1440}},
    )
    crest_overlays = [e for e in ui if e.get("type") == "overlay"]
    assert len(crest_overlays) >= 1, f"Expected club crest in side_view UI, got {len(crest_overlays)}"
    for ov in crest_overlays:
        x_val = int(ov["x"])
        w_val = int(ov["scale_w"])
        assert 15 <= x_val and x_val + w_val <= 1425, f"Club crest out of 1440px viewport bounds: {ov}"
