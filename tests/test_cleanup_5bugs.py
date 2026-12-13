"""
Targeted regression tests for the 5 clean-up fixes:
1. Away-goal score increment (Creator Scorebug + Lower-Third Bauchbinde, incl. test_mode).
2. Canonical 3-letter club short codes (fc_augsburg -> FCA, koeln -> KOE, etc.).
3. Act-3 `goal_review` (`close_up_goal`) world projection for Corner & Freekick.
4. Away-attack UI dropdown squad routing & Wall Picker Core-15 priority.
5. `side_to_front_replay` highlight concatenation (`seg1 + seg2` -> `highlight.mp4`).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))


def test_away_goal_increments_away_score_in_scorebug_and_lower_third():
    """Away goals (both competitive_mode and test_mode alias setups) must increment score_away, never score_home."""
    from engine.pipeline.resolvers.ui_resolver import (
        build_creator_broadcast_elements,
        build_goal_lower_third,
    )

    assets_root = ROOT / "assets"
    paths_cfg = {
        "assets_root": str(assets_root),
        "ui_font": str(assets_root / "fonts" / "arial.ttf"),
    }
    bg_ctx = {"out_w": 1080, "out_h": 1920, "canvas": {"w": 1080, "h": 1920}}

    # Case A: Competitive mode Bayern vs Leverkusen (1:0 -> 1:1)
    rc_comp = {
        "broadcast_overlay_style": "bundesliga_creator",
        "duration_sec": 7.0,
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayer_leverkusen",
        "match_context": {
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "home_score": 1,
            "away_score": 0,
            "time_str": "68:00",
        },
        "goal_event": {
            "is_goal": True,
            "t_goal": 2.4,
            "scoring_team": "bayer_leverkusen",
            "player_shooter": "schick",
        },
    }
    sb_comp = build_creator_broadcast_elements(rc_comp, paths_cfg, assets_root, bg_ctx)
    away_post = [e for e in sb_comp if e.get("sub_type") == "away_score" and "gte" in str(e.get("enable", ""))]
    home_post = [e for e in sb_comp if e.get("sub_type") == "home_score" and "gte" in str(e.get("enable", ""))]
    assert away_post and away_post[0]["text"] == "1"
    assert not home_post
    lt_comp = build_goal_lower_third(rc_comp, paths_cfg, assets_root, bg_ctx, t_start_override=3.0, t_end_override=6.0)
    assert any("1 : 1" in str(e.get("text", "")) for e in lt_comp)

    # Case B: test_mode (match_context = koeln vs bayern_muenchen 1:1 -> 1:2, sprite teams = werder_bremen vs hamburger_sv)
    rc_test = {
        "broadcast_overlay_style": "bundesliga_creator",
        "duration_sec": 7.0,
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "attacking_team": "hamburger_sv",
        "match_context": {
            "home_team": "koeln",
            "away_team": "bayern_muenchen",
            "home_score": 1,
            "away_score": 1,
            "time_str": "77:00",
        },
        "goal_event": {
            "is_goal": True,
            "t_goal": 2.2,
            "scoring_team": "hamburger_sv",
            "player_shooter": "daka",
        },
    }
    sb_test = build_creator_broadcast_elements(rc_test, paths_cfg, assets_root, bg_ctx)
    away_post_t = [e for e in sb_test if e.get("sub_type") == "away_score" and "gte" in str(e.get("enable", ""))]
    home_post_t = [e for e in sb_test if e.get("sub_type") == "home_score" and "gte" in str(e.get("enable", ""))]
    assert away_post_t and away_post_t[0]["text"] == "2"
    assert not home_post_t
    lt_test = build_goal_lower_third(rc_test, paths_cfg, assets_root, bg_ctx, t_start_override=3.0, t_end_override=6.0)
    assert any("1 : 2" in str(e.get("text", "")) for e in lt_test)


def test_club_short_code_resolution():
    """fc_augsburg must resolve to FCA (never FC_), along with canonical Bundesliga club codes."""
    from engine.pipeline.resolvers.ui_resolver import resolve_club_short_code

    assert resolve_club_short_code("fc_augsburg", ROOT) == "FCA"
    assert resolve_club_short_code("augsburg", ROOT) == "FCA"
    assert resolve_club_short_code("koeln", ROOT) == "KOE"
    assert resolve_club_short_code("fc_cologne", ROOT) == "KOE"
    assert resolve_club_short_code("bayern_muenchen", ROOT) == "FCB"
    assert resolve_club_short_code("bayer_leverkusen", ROOT) == "B04"
    assert resolve_club_short_code("hamburger_sv", ROOT) == "HSV"
    assert resolve_club_short_code("werder_bremen", ROOT) == "SVW"


def test_act3_goal_review_corner_and_freekick_projection():
    """
    Corner Act 3 must preserve left/right X-sign consistency from side_view -> goal_review;
    Freekick Act 3 must place wall clearly in front of the GK/goal line and shooter behind wall.
    """
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from engine.pipeline.core.pitch import get_pitch_for_view

    # 1. Corner from side_view:away halblinks (ly=-10m) -> goal_review screen-left (< 1276.8)
    p_side = get_pitch_for_view("side_view", "away")
    sx_hl, sy_hl = p_side.logical_to_screen(40.0, -10.0)
    pb_corner = {
        "playbook_type": "corner",
        "view": "front_to_closeup_to_goal_replay",
        "source_view": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "corner_side": "right",
        "corner_anchor_target": {"x": round(sx_hl, 1), "y": round(sy_hl, 1)},
        "finish_type": "header",
        "target": "goal_left_down",
        "is_goal": True,
        "cast": {"kicker": "chuki", "striker": "dinkci", "gk": "fernandes"},
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "attacking_team": "werder_bremen",
        "defending_team": "hamburger_sv",
    }
    _, tl3_c, _ = build_deadball_3act_timelines(pb_corner, "test_corner_act3")
    striker_c = next(e for e in tl3_c["entities"] if "striker" in e.get("entity_id", ""))
    assert float(striker_c["spawn_offset"]["x"]) < 1200.0, (
        f"Corner halblinks in side_view must stay screen-left in goal_review, got {striker_c['spawn_offset']}"
    )

    # 2. Freekick 20m (UI click_x=1280, click_y=855) -> wall must be well ahead of GK (y > gk_y + 120)
    pb_fk_ui = {
        "playbook_type": "freekick",
        "view": "front_to_closeup_to_goal_replay",
        "source_view": "front_view",
        "goal_side": "away",
        "is_away_goal": True,
        "click_x": 1280.0,
        "click_y": 855.0,
        "ball_trajectory": "curveshoot",
        "target": "goal_right_corner",
        "is_goal": True,
        "cast": {"shooter": "dinkci", "gk": "fernandes", "wall": ["bornauw", "omari", "ouahdi", "remberg"]},
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "attacking_team": "werder_bremen",
        "defending_team": "hamburger_sv",
    }
    _, tl3_fk_ui, _ = build_deadball_3act_timelines(pb_fk_ui, "test_fk_act3_ui")
    gk_ui = next(e for e in tl3_fk_ui["entities"] if e.get("entity_id") == "player_gk")
    w0_ui = next(e for e in tl3_fk_ui["entities"] if "wall" in e.get("entity_id", ""))
    sh_ui = next(e for e in tl3_fk_ui["entities"] if e.get("entity_id") == "player_shooter")
    assert float(w0_ui["spawn_offset"]["y"]) - float(gk_ui["spawn_offset"]["y"]) > 120.0
    assert float(sh_ui["spawn_offset"]["y"]) - float(w0_ui["spawn_offset"]["y"]) > 100.0

    # 3. Freekick via MatchEventPayload (spot_pos in test_mode away coords)
    ev_fk = MatchEventPayload(
        event_type="freekick",
        run_mode="test_mode",
        home_team="augsburg",
        away_team="fc_cologne",
        attacking_team="augsburg",
        minute="62",
        coord_system="statsbomb_120_80",
        start_x=96.0,
        start_y=32.0,
        view="front_to_closeup_to_goal_replay",
        outcome="goal",
    )
    pb_fk_ing = convert_match_event_to_playbook(ev_fk, project_root=ROOT)
    tl12_ing, tl3_ing, _ = build_deadball_3act_timelines(pb_fk_ing, "test_fk_act3_ing")
    sh_12 = next(e for e in tl12_ing["entities"] if e.get("entity_id") == "player_shooter")
    assert float(sh_12["spawn_offset"]["y"]) < 1440.0, f"spot_pos must not project off-screen: {sh_12['spawn_offset']}"
    gk_3 = next(e for e in tl3_ing["entities"] if e.get("entity_id") == "player_gk")
    w0_3 = next(e for e in tl3_ing["entities"] if "wall" in e.get("entity_id", ""))
    sh_3 = next(e for e in tl3_ing["entities"] if e.get("entity_id") == "player_shooter")
    assert float(w0_3["spawn_offset"]["y"]) - float(gk_3["spawn_offset"]["y"]) > 120.0
    assert float(sh_3["spawn_offset"]["y"]) - float(w0_3["spawn_offset"]["y"]) > 100.0


def test_wall_picker_prioritizes_core15_wall_jump_players(tmp_path, monkeypatch):
    """Wall picker must select Core-15 players with cached wall_jump before non-Core-15 bench players."""
    from engine.pipeline.core import event_ingest

    monkeypatch.setattr(
        event_ingest,
        "_discover_ready_team_players",
        lambda team_id, project_root, face_mode=None: {
            "outfield": ["bench_def", "core_def1", "core_mid1", "core_def2"],
            "wall_ready": ["bench_def", "core_def1", "core_mid1", "core_def2"],
            "gk": ["keeper1"],
            "outfield_kits": {},
            "gk_kits": {"keeper1": "gk_home"},
            "has_rendered_pool": True,
        },
    )
    monkeypatch.setattr(
        event_ingest,
        "_load_club_roster_dict",
        lambda team_id, project_root: {
            "core_15_players": ["core_def1", "core_def2", "core_mid1"],
            "squad": {"defense": ["bench_def", "core_def1", "core_def2"], "midfield": ["core_mid1"]},
            "roster": {"defenders": ["bench_def", "core_def1", "core_def2"], "midfielders": ["core_mid1"]},
        },
    )

    wall = event_ingest._select_wall_players(
        def_team="synthetic_fc",
        preferred_defender=None,
        exclude_ids={"keeper1"},
        project_root=tmp_path,
        count=3,
    )
    assert wall == ["core_def1", "core_def2", "core_mid1"]
    assert "bench_def" not in wall


def test_side_to_front_replay_highlight_stitch_cmd_and_concat(tmp_path):
    """build_highlight_stitch_ffmpeg_cmd must normalize streams & xfade seg1+seg2 into *_highlight.mp4."""
    from api.main import build_highlight_stitch_ffmpeg_cmd

    seg1 = tmp_path / "demo_side_away.mp4"
    seg2 = tmp_path / "demo_front_away.mp4"
    out_mp4 = tmp_path / "demo_highlight.mp4"

    cmd = build_highlight_stitch_ffmpeg_cmd(
        ffmpeg_exe="ffmpeg",
        seg1_mp4=str(seg1),
        seg2_mp4=str(seg2),
        final_mp4=str(out_mp4),
        dur_seg1=6.1,
        dur_seg2=3.5,
        trans_dur=0.20,
        with_audio=True,
    )
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "fps=30,format=yuv420p,setsar=1[v0]" in fc
    assert "fps=30,format=yuv420p,setsar=1[v1]" in fc
    assert "xfade=transition=fadewhite:duration=0.200:offset=5.900" in fc
    assert "acrossfade=d=0.200" in fc
    assert cmd[-1] == str(out_mp4)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        for src_p, col in ((seg1, "red"), (seg2, "blue")):
            subprocess.run(
                [
                    ffmpeg_bin, "-y",
                    "-f", "lavfi", "-i", f"color=c={col}:s=320x180:d=1.0:r=30",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-t", "1.0", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(src_p),
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        real_cmd = build_highlight_stitch_ffmpeg_cmd(
            ffmpeg_exe=ffmpeg_bin,
            seg1_mp4=str(seg1),
            seg2_mp4=str(seg2),
            final_mp4=str(out_mp4),
            dur_seg1=1.0,
            dur_seg2=1.0,
            trans_dur=0.20,
            with_audio=True,
        )
        proc = subprocess.run(real_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
        from worker_composite_layers import _probe_video_duration_sec
        dur = _probe_video_duration_sec(str(out_mp4))
        assert dur is not None and 1.5 <= dur <= 2.0, f"Expected ~1.8s combined highlight, got {dur}"


def test_celebration_closeup_lower_third_away_goal_score():
    """Celebration Close-Up lower-third must increment score_away for away goals in both competitive_mode and test_mode."""
    from engine.pipeline.core.celebration_closeup import build_celebration_closeup_job_config

    assets_root = ROOT / "assets"
    paths_cfg = {"assets_root": str(assets_root), "ui_font": str(assets_root / "fonts" / "arial.ttf")}

    # Case A: test_mode (koeln vs bayern_muenchen 1:1 -> 1:2, attacking_team=hamburger_sv)
    tl_test = {
        "duration_sec": 6.5,
        "goal_event": {"is_goal": True, "t_goal": 2.4, "scoring_team": "hamburger_sv", "player_shooter": "daka"},
        "playbook": {"celebration_closeup": True},
        "entities": [{"entity_id": "player_daka", "player_id": "daka", "club_id": "hamburger_sv", "kit_id": "home"}],
    }
    rc_test = {
        "celebration_closeup": True,
        "duration_sec": 6.5,
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "attacking_team": "hamburger_sv",
        "home_kit": "home",
        "away_kit": "home",
        "match_context": {
            "home_team": "koeln",
            "away_team": "bayern_muenchen",
            "home_score": 1,
            "away_score": 1,
            "time_str": "77:00",
        },
        "goal_event": tl_test["goal_event"],
    }
    cc_test = build_celebration_closeup_job_config(tl_test, rc_test, paths_cfg, assets_root, 1080, 1920)
    assert cc_test is not None
    assert cc_test["score_display"] == "1 : 2"

    # Case B: competitive_mode (bayern_muenchen vs bayer_leverkusen 1:0 -> 1:1)
    tl_comp = {
        "duration_sec": 6.5,
        "goal_event": {"is_goal": True, "t_goal": 2.4, "scoring_team": "bayer_leverkusen", "player_shooter": "schick"},
        "playbook": {"celebration_closeup": True},
        "entities": [{"entity_id": "player_schick", "player_id": "schick", "club_id": "bayer_leverkusen", "kit_id": "away"}],
    }
    rc_comp = {
        "celebration_closeup": True,
        "duration_sec": 6.5,
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
        "attacking_team": "bayer_leverkusen",
        "home_kit": "home",
        "away_kit": "away",
        "match_context": {
            "home_team": "bayern_muenchen",
            "away_team": "bayer_leverkusen",
            "home_score": 1,
            "away_score": 0,
            "time_str": "68:00",
        },
        "goal_event": tl_comp["goal_event"],
    }
    cc_comp = build_celebration_closeup_job_config(tl_comp, rc_comp, paths_cfg, assets_root, 1080, 1920)
    assert cc_comp is not None
    assert cc_comp["score_display"] == "1 : 1"


def test_freekick_timeline_wall_picker_prefers_physically_cached_wall_jump(tmp_path):
    """freekick_timeline._resolve_cached_wall_players must select players with cached wall_jump/<wall_view> frames on disk."""
    from engine.pipeline.resolvers.freekick_timeline import _resolve_cached_wall_players

    actions_root = tmp_path / "actions_stylized"
    for pid in ("cached_a", "cached_b", "cached_c"):
        d = actions_root / "test_club" / "home" / pid / "wall_jump" / "CAM_front"
        d.mkdir(parents=True, exist_ok=True)
        (d / "0001.webp").write_bytes(b"RIFF")

    # uncached_bench has idle only, no wall_jump frames
    (actions_root / "test_club" / "home" / "uncached_bench" / "idle" / "CAM_front").mkdir(parents=True, exist_ok=True)
    ((actions_root / "test_club" / "home" / "uncached_bench" / "idle" / "CAM_front") / "0001.webp").write_bytes(b"RIFF")

    paths_cfg = {"actions_output_dir": str(actions_root)}

    # 1. Even when UI sends an uncached player in cast.wall
    picked1 = _resolve_cached_wall_players(
        requested_wall=["uncached_bench", "cached_a"],
        def_team="test_club",
        def_kit="home",
        wall_view="CAM_front",
        num_wall=3,
        exclude_ids=set(),
        base_dir=tmp_path,
        paths_cfg=paths_cfg,
    )
    assert len(picked1) == 3
    assert set(picked1) == {"cached_a", "cached_b", "cached_c"}
    assert "uncached_bench" not in picked1

    # 2. When UI sends empty wall list
    picked2 = _resolve_cached_wall_players(
        requested_wall=[],
        def_team="test_club",
        def_kit="home",
        wall_view="CAM_front",
        num_wall=3,
        exclude_ids={"cached_a"},
        base_dir=tmp_path,
        paths_cfg=paths_cfg,
    )
    assert "cached_a" not in picked2
    assert set(picked2) == {"cached_b", "cached_c"}


def test_freekick_goal_review_ambient_actors_respect_shooter_exclusion_corridor():
    """In freekick Act-3 goal_review, ambient players must keep >=220px from shooter and >=160px from shooter-wall corridor."""
    import math
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from engine.pipeline.resolvers.ambient_actors import _point_to_segment_distance

    ev = MatchEventPayload(
        event_type="freekick",
        run_mode="test_mode",
        home_team="koeln",
        away_team="bayern_muenchen",
        attacking_team="bayern_muenchen",
        shooter_id="daka",
        goalkeeper_id="hein",
        score_home=1,
        score_away=1,
        minute="77",
        coord_system="statsbomb_120_80",
        start_x=96.0,
        start_y=32.0,
        view="front_to_closeup_to_goal_replay",
        ambient_crowd="full",
        outcome="goal",
    )
    pb = convert_match_event_to_playbook(ev, project_root=ROOT)
    _, tl3, _ = build_deadball_3act_timelines(pb, "test_fk_ambient_gr")

    sh = next(e for e in tl3["entities"] if e.get("entity_id") == "player_shooter")
    sh_x, sh_y = float(sh["spawn_offset"]["x"]), float(sh["spawn_offset"]["y"])
    wall_pts = [
        (float(e["spawn_offset"]["x"]), float(e["spawn_offset"]["y"]))
        for e in tl3["entities"]
        if "wall" in str(e.get("entity_id", "")).lower()
    ]
    assert wall_pts
    wc_x = sum(p[0] for p in wall_pts) / len(wall_pts)
    wc_y = sum(p[1] for p in wall_pts) / len(wall_pts)

    ambient_ents = [e for e in tl3["entities"] if e.get("is_ambient")]
    for amb in ambient_ents:
        ax = float(amb["spawn_offset"]["x"])
        ay = float(amb["spawn_offset"]["y"])
        d_sh = math.hypot(ax - sh_x, ay - sh_y)
        d_corr = _point_to_segment_distance(ax, ay, sh_x, sh_y, wc_x, wc_y)[0]
        assert d_sh >= 220.0, f"Ambient {amb.get('player_id')} too close to shooter ({d_sh:.1f}px)"
        assert d_corr >= 160.0, f"Ambient {amb.get('player_id')} inside shooter-wall corridor ({d_corr:.1f}px)"
