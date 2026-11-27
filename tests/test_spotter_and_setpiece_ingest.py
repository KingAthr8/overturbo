import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from engine.pipeline.core.event_ingest import (
    MatchEventPayload,
    convert_match_event_to_playbook,
    _discover_ready_team_players,
)
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from api.main import (
    app,
    live_spotter_ui,
    get_spotter_meta,
    render_spotter_video,
    SpotterRenderRequest,
)


def test_shot_at_penalty_spot_stays_open_play_while_explicit_penalty_is_penalty():
    # Normal shot right on the 11m penalty spot (normalized_100: x=89.5 -> lx=±41.475m, y=50 -> ly=0)
    shot_payload = MatchEventPayload(
        event_type="shot",
        coord_system="normalized_100",
        start_x=89.5,
        start_y=50.0,
        outcome="goal",
        shooter_id="undav",
        passer_id="stiller",
        goalkeeper_id="hein",
        defender_id="friedl",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        commentary_enabled=False,
    )
    pb_shot = convert_match_event_to_playbook(shot_payload, project_root=PROJECT_ROOT)
    assert pb_shot["playbook_type"] == "open_play"

    # Explicit penalty event triggers PenaltyPlaybook
    pen_payload = MatchEventPayload(
        event_type="penalty",
        coord_system="normalized_100",
        start_x=89.5,
        start_y=50.0,
        outcome="goal",
        shooter_id="undav",
        goalkeeper_id="hein",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        commentary_enabled=False,
    )
    pb_pen = convert_match_event_to_playbook(pen_payload, project_root=PROJECT_ROOT)
    assert pb_pen["playbook_type"] == "penalty"

    # Panenka modifier also triggers PenaltyPlaybook
    panenka_payload = MatchEventPayload(
        event_type="shot",
        shot_modifier="panenka",
        coord_system="normalized_100",
        start_x=89.5,
        start_y=50.0,
        outcome="goal",
        shooter_id="undav",
        goalkeeper_id="hein",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        commentary_enabled=False,
    )
    pb_panenka = convert_match_event_to_playbook(panenka_payload, project_root=PROJECT_ROOT)
    assert pb_panenka["playbook_type"] == "penalty"
    assert pb_panenka["shot_style"] == "panenka"


def test_freekick_spot_pos_and_ready_pool_wall():
    ready_werder = set(_discover_ready_team_players("werder_bremen", PROJECT_ROOT)["outfield"])
    assert ready_werder, "Expected rendered Ready-Pool players for werder_bremen"

    fk_left = MatchEventPayload(
        event_type="freekick",
        coord_system="normalized_100",
        start_x=76.0,
        start_y=32.0,
        target="goal_left_corner",
        outcome="goal",
        shooter_id="stiller",
        goalkeeper_id="hein",
        defender_id="friedl",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        home_kit="away",
        away_kit="away",
        view="front_view",
        target_goal_side="home",
        commentary_enabled=False,
    )
    fk_right = fk_left.model_copy(update={"start_x": 72.0, "start_y": 68.0})

    pb_left = convert_match_event_to_playbook(fk_left, project_root=PROJECT_ROOT)
    pb_right = convert_match_event_to_playbook(fk_right, project_root=PROJECT_ROOT)

    assert pb_left["playbook_type"] == "freekick"
    assert pb_left["spot_pos"] is not None and len(pb_left["spot_pos"]) == 2
    assert pb_right["spot_pos"] is not None and len(pb_right["spot_pos"]) == 2
    assert pb_left["spot_pos"] != pb_right["spot_pos"]

    wall = pb_left["cast"]["wall"]
    assert len(wall) >= 2
    assert "veljkovic" not in wall
    for w_id in wall:
        assert w_id in ready_werder, f"Wall player '{w_id}' must come from werder_bremen Ready-Pool"

    # Verify freekick_timeline actually uses spot_pos (distinct screen positions for the two spots)
    tl_left = generate_timeline_from_playbook(pb_left)
    tl_right = generate_timeline_from_playbook(pb_right)

    def _ball_start_xy(tl):
        for prop in tl.get("props", []):
            pid_str = f"{prop.get('prop_id', '')} {prop.get('prop_entity_id', '')} {prop.get('entity_id', '')}".lower()
            if "ball" in pid_str:
                for seg in (prop.get("mode_timeline") or []):
                    pos = seg.get("pos") or (seg.get("anim") or {}).get("pos")
                    if isinstance(pos, list) and pos:
                        return float(pos[0]["x"]), float(pos[0]["y"])
                    pl = seg.get("placement")
                    if isinstance(pl, dict) and "x" in pl and "y" in pl:
                        return float(pl["x"]), float(pl["y"])
                pos = prop.get("pos")
                if isinstance(pos, list) and pos:
                    return float(pos[0]["x"]), float(pos[0]["y"])
        return None

    xy_left = _ball_start_xy(tl_left)
    xy_right = _ball_start_xy(tl_right)
    assert xy_left is not None and xy_right is not None
    assert abs(xy_left[0] - xy_right[0]) > 50.0, f"Expected distinct freekick ball X for left vs right spot: {xy_left} vs {xy_right}"


def test_corner_target_zone_and_distinct_short_receiver():
    # 1. Cross corner with explicit box target zone
    corner_cross = MatchEventPayload(
        event_type="corner",
        coord_system="normalized_100",
        start_x=99.5,
        start_y=98.5,
        end_x=88.0,
        end_y=42.0,
        body_part="head",
        shooter_id="demirovic",
        passer_id="stiller",
        goalkeeper_id="hein",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        home_kit="away",
        away_kit="away",
        commentary_enabled=False,
    )
    pb_cross = convert_match_event_to_playbook(corner_cross, project_root=PROJECT_ROOT)
    assert pb_cross["playbook_type"] == "corner"
    assert pb_cross["corner_anchor_target"] is not None
    assert "x" in pb_cross["corner_anchor_target"] and "y" in pb_cross["corner_anchor_target"]
    tl_cross = generate_timeline_from_playbook(pb_cross)
    assert tl_cross.get("entities"), "Corner timeline should contain entities"

    # 2. Short corner: short_receiver must NEVER equal kicker
    corner_short = corner_cross.model_copy(update={"shot_modifier": "short_corner"})
    pb_short = convert_match_event_to_playbook(corner_short, project_root=PROJECT_ROOT)
    assert pb_short["delivery_type"] == "short"
    assert pb_short["short_receiver"] is not None
    assert pb_short["short_receiver"] != pb_short["cast"]["kicker"]
    assert pb_short["cast"]["short_receiver"] == pb_short["short_receiver"]


def test_open_play_left_foot_selects_left_foot_actions():
    solo_left = MatchEventPayload(
        event_type="open_play",
        coord_system="normalized_100",
        start_x=84.0,
        start_y=55.0,
        body_part="left_foot",
        shooter_id="fuehrich",
        passer_id="stiller",
        goalkeeper_id="hein",
        defender_id="friedl",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        home_kit="away",
        away_kit="away",
        commentary_enabled=False,
    )
    pb_solo = convert_match_event_to_playbook(solo_left, project_root=PROJECT_ROOT)
    finish_step = next(s for s in pb_solo["steps"] if s["step_type"] == "finish")
    assert finish_step["action_override"] == "powershot_l"
    assert finish_step["finish_foot"] == "left"

    tb_chip_left = MatchEventPayload(
        event_type="open_play",
        shot_modifier="through_ball",
        finish_type="chip",
        coord_system="normalized_100",
        start_x=74.0,
        start_y=40.0,
        end_x=88.5,
        end_y=52.0,
        body_part="left_foot",
        shooter_id="stiller",
        passer_id="undav",
        goalkeeper_id="hein",
        defender_id="friedl",
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        home_kit="away",
        away_kit="away",
        commentary_enabled=False,
    )
    pb_chip = convert_match_event_to_playbook(tb_chip_left, project_root=PROJECT_ROOT)
    chip_step = next(s for s in pb_chip["steps"] if s["step_type"] == "finish")
    assert chip_step["action_override"] == "chip_l"
    assert chip_step["finish_foot"] == "left"


def test_spotter_endpoints_ui_meta_and_dry_run_render():
    # Verify active Spotter routes are registered & retired legacy prototype routes are gone
    route_paths = {getattr(r, "path", None) for r in app.routes}
    assert "/spotter" in route_paths
    assert "/api/v1/spotter/meta" in route_paths
    assert "/api/v1/spotter/render" in route_paths
    assert "/tools/anchors" not in route_paths
    assert "/live-demo" not in route_paths
    assert "/api/v1/live-demo/scenarios" not in route_paths

    # 1. GET /spotter serves standalone Vanilla HTML UI (with Profi-Regie <details>, deflect_style & clip history)
    res_ui = asyncio.run(live_spotter_ui())
    ui_path = Path(res_ui.path)
    assert ui_path.is_file()
    html_text = ui_path.read_text(encoding="utf-8")
    assert 'id="pitchSvg"' in html_text
    assert 'id="goalGrid"' in html_text
    assert 'id="renderBtn"' in html_text
    assert 'id="proDirectorDetails"' in html_text
    assert 'id="deflectStyleRow"' in html_text
    assert 'id="clipHistory"' in html_text

    # 2. GET /api/v1/spotter/meta returns Ready-Pool clubs & players
    meta = asyncio.run(get_spotter_meta())
    assert meta["status"] == "ok"
    clubs_by_id = {c["club_id"]: c for c in meta["clubs"]}
    assert "vfb_stuttgart" in clubs_by_id
    assert "werder_bremen" in clubs_by_id
    assert any(p["id"] == "undav" for p in clubs_by_id["vfb_stuttgart"]["outfield_players"])
    assert any(g["id"] == "bredlow" for g in clubs_by_id["vfb_stuttgart"]["goalkeepers"])
    assert any(p["id"] == "fullkrug" for p in clubs_by_id["werder_bremen"]["outfield_players"])
    assert any(g["id"] == "hein" for g in clubs_by_id["werder_bremen"]["goalkeepers"])

    # 3. POST /api/v1/spotter/render (dry_run=True tests full ingest -> timeline -> composite pipeline)
    req = SpotterRenderRequest(
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        attacking_team="vfb_stuttgart",
        score_home=2,
        score_away=1,
        minute="78",
        event_type="open_play",
        shot_modifier="through_ball",
        body_part="left_foot",
        shooter_id="fuehrich",
        passer_id="stiller",
        goalkeeper_id="hein",
        defender_id="friedl",
        start_x=75.0,
        start_y=38.0,
        end_x=89.0,
        end_y=54.0,
        target="goal_right_corner",
        view="front_view",
        aspect_ratio="9:16",
        brand="@OVERTURBO",
        dry_run=True,
    )
    body = asyncio.run(render_spotter_video(req))
    assert body["status"] == "ok"
    assert body["video_url"].startswith("/output/spotter/")
    assert body["video_url"].endswith(".mp4")
    assert isinstance(body["render_time_sec"], (int, float))
    tel = body["telemetry"]
    assert tel["playbook_type"] == "open_play"
    assert tel["view_used"] == "front_view"
    assert tel["t_goal"] > 0
    assert tel["distance_m"] > 0

    # 4. Deflected chest_block option passes through SpotterRenderRequest cleanly
    req_def = SpotterRenderRequest(
        home_team="vfb_stuttgart",
        away_team="werder_bremen",
        attacking_team="vfb_stuttgart",
        event_type="open_play",
        shot_modifier="deflected",
        is_deflected=True,
        deflect_style="chest_block",
        shooter_id="undav",
        defender_id="pieper",
        goalkeeper_id="hein",
        view="front_view",
        dry_run=True,
    )
    body_def = asyncio.run(render_spotter_video(req_def))
    assert body_def["status"] == "ok"
    assert body_def["telemetry"]["t_goal"] > 0
