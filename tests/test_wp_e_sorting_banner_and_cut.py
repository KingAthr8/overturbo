import pytest
from pathlib import Path
from engine.pipeline.timeline_to_composite import (
    _sample_pos_at_t,
    _calc_player_z_index,
    _split_player_layer,
    _resolve_dynamic_side_view_player_z_sorting,
    _apply_side_view_celebration_zoom,
)
from engine.pipeline.resolvers.ui_resolver import (
    build_goal_lower_third,
    resolve_player_full_name,
)
from engine.pipeline.playbook_helpers import (
    trim_timeline_for_replay,
    trim_timeline_for_deadball_front_shot,
    trim_timeline_for_deadball_side_celebration,
)
from engine.pipeline.playbook_models import PenaltyPlaybook, FreekickPlaybook
from config.path_resolver import load_paths_config


@pytest.fixture
def paths_cfg(project_root):
    return load_paths_config(project_root / "config" / "paths_config.json")


# =========================================================================
# 1. Baustelle 2: Dynamisches Segment-Z-Sorting & Y-Crossing-Split (side_view)
# =========================================================================

def test_dynamic_segment_z_sorting_and_crossing_split_side_view():
    """
    WP E Baustelle 2 Acceptance Test:
    When Player B (Attacker) runs across Player A's (Defender) Y-depth with |dx| < 140px,
    the segment is split at t_cross and each sub-segment gets an updated z_index:
    - Before t_cross: Attacker (behind Defender in Y) has lower z_index.
    - After t_cross: Attacker (in front of Defender in Y) has higher z_index.
    """
    # Player A (Defender): standing at x=1000, y=950 from t=0.0 to t=2.0
    layer_a = {
        "name": "def_idle_00",
        "entity_id": "player_defender",
        "t_start": 0.0,
        "t_end": 2.0,
        "start_number": 0,
        "placement": {
            "kind": "player_bg",
            "initial_pos_x": 1000.0,
            "initial_pos_y": 950.0,
        },
        "anim": {
            "pos": [
                {"t": 0.0, "x": 1000.0, "y": 950.0, "ground_y": 950.0},
                {"t": 2.0, "x": 1000.0, "y": 950.0, "ground_y": 950.0},
            ]
        },
    }

    # Player B (Attacker): running from y=900 (behind A) to y=1000 (in front of A)
    # dx = |1000 - 1000| = 0 < 140px
    layer_b = {
        "name": "att_run_00",
        "entity_id": "player_attacker",
        "t_start": 0.0,
        "t_end": 2.0,
        "start_number": 10,
        "placement": {
            "kind": "player_bg",
            "initial_pos_x": 1000.0,
            "initial_pos_y": 900.0,
        },
        "anim": {
            "pos": [
                {"t": 0.0, "x": 1000.0, "y": 900.0, "ground_y": 900.0},
                {"t": 2.0, "x": 1000.0, "y": 1000.0, "ground_y": 1000.0},
            ]
        },
    }

    bg_ctx = {"fps": 25.0, "view_id": "side_view:home"}
    sorted_layers = _resolve_dynamic_side_view_player_z_sorting(
        player_layers=[layer_a, layer_b],
        bg_ctx=bg_ctx,
        duration_sec=2.0,
        far_post_y=825.0,
    )

    # Player B must be split into two sub-layers (p1 and p2)
    b_sublayers = [l for l in sorted_layers if l.get("entity_id") == "player_attacker"]
    assert len(b_sublayers) == 2, f"Expected Player B to be split into 2 sub-layers, got {len(b_sublayers)}"

    sub_b1, sub_b2 = sorted(b_sublayers, key=lambda l: l["t_start"])

    # t_cross is exactly at 1.0s (midway between y=900 and y=1000 for crossing y=950)
    assert abs(sub_b1["t_start"] - 0.0) < 0.01
    assert abs(sub_b1["t_end"] - 1.0) < 0.05
    assert abs(sub_b2["t_start"] - 1.0) < 0.05
    assert abs(sub_b2["t_end"] - 2.0) < 0.01

    # Check frame offset for sub_b2
    # At fps=25, 1.0s = 25 frames -> start_number 10 + 25 = 35
    assert sub_b2["start_number"] >= 34

    # Depth comparison with Defender (ground_y = 950.0 -> z = 3200 + 95.0 = 3295.0)
    z_def = next(l["placement"]["z_index"] for l in sorted_layers if l.get("entity_id") == "player_defender")
    assert abs(z_def - 3295.0) < 0.5

    # Sub-layer 1 of Attacker: midpoint ground_y = 925.0 -> z = 3200 + 92.5 = 3292.5 < z_def
    assert sub_b1["placement"]["z_index"] < z_def, (
        f"Before crossing, Attacker ({sub_b1['placement']['z_index']}) must be behind Defender ({z_def})!"
    )

    # Sub-layer 2 of Attacker: midpoint ground_y = 975.0 -> z = 3200 + 97.5 = 3297.5 > z_def
    assert sub_b2["placement"]["z_index"] > z_def, (
        f"After crossing, Attacker ({sub_b2['placement']['z_index']}) must be in front of Defender ({z_def})!"
    )


def test_dynamic_z_sorting_no_split_when_dx_is_large():
    """
    When players cross in Y depth but are far apart horizontally (|dx| >= 140px),
    no split is performed, but dynamic base z_index is still assigned.
    """
    layer_a = {
        "name": "player_left",
        "entity_id": "p_left",
        "t_start": 0.0,
        "t_end": 2.0,
        "placement": {"kind": "player_bg"},
        "anim": {"pos": [{"t": 0.0, "x": 500.0, "y": 950.0}, {"t": 2.0, "x": 500.0, "y": 950.0}]},
    }
    layer_b = {
        "name": "player_right",
        "entity_id": "p_right",
        "t_start": 0.0,
        "t_end": 2.0,
        "placement": {"kind": "player_bg"},
        "anim": {"pos": [{"t": 0.0, "x": 1200.0, "y": 900.0}, {"t": 2.0, "x": 1200.0, "y": 1000.0}]},
    }
    bg_ctx = {"fps": 25.0, "view_id": "side_view:home"}
    res = _resolve_dynamic_side_view_player_z_sorting([layer_a, layer_b], bg_ctx, 2.0)
    assert len(res) == 2, "No split should occur when dx is 700px (>= 140px)"
    assert res[0]["placement"]["z_index"] == 3295.0
    assert res[1]["placement"]["z_index"] == 3295.0  # midpoint of 900 and 1000 is 950 -> 3295.0


def test_dynamic_z_sorting_gk_preserved():
    """
    Goalkeeper (player_gk) maintains fixed z_index=3100.0 in side_view.
    """
    layer_gk = {
        "name": "gk_dive_00",
        "entity_id": "player_gk",
        "t_start": 0.0,
        "t_end": 2.0,
        "placement": {"kind": "player_bg", "z_index": 3100.0},
        "anim": {"pos": [{"t": 0.0, "x": 300.0, "y": 880.0}, {"t": 2.0, "x": 300.0, "y": 880.0}]},
    }
    bg_ctx = {"fps": 25.0, "view_id": "side_view:home"}
    res = _resolve_dynamic_side_view_player_z_sorting([layer_gk], bg_ctx, 2.0)
    assert res[0]["placement"]["z_index"] == 3100.0


# =========================================================================
# 2. Baustelle 4: Animierte Lower-Third Tor-Bauchbinde
# =========================================================================

def test_goal_lower_third_elements_generation(project_root, paths_cfg):
    """
    WP E Baustelle 4 Acceptance Test:
    Generates Lower-Third banner on goal:
    - Broadcast box (drawbox) with club color accent bar
    - Scoring club crest
    - Text 1: TOR! • <minute>'
    - Text 2: Scorer full name + score (NICLAS FÜLLKRUG   1 : 0)
    - Enable window: [t_goal + 0.45s, min(duration, t_goal + 3.8s)]
    """
    render_cfg = {
        "duration_sec": 6.5,
        "aspect_ratio": "16:9",
        "goal_event": {
            "is_goal": True,
            "t_goal": 2.5,
            "scoring_team": "werder_bremen",
            "scoring_player": "fullkrug",
        },
        "match_context": {
            "home_team": "werder_bremen",
            "away_team": "vfb_stuttgart",
            "home_score": 0,
            "away_score": 0,
            "time_str": "46'",
        },
    }
    assets_root = project_root / "assets"
    bg_ctx = {"canvas": {"w": 2560, "h": 1440}}

    lt_elems = build_goal_lower_third(render_cfg, paths_cfg, assets_root, bg_ctx)

    assert len(lt_elems) >= 4, f"Expected at least 4 Lower-Third elements, got {len(lt_elems)}"

    # Check enable window: 2.5 + 0.45 = 2.95s; min(6.5, 2.5 + 3.8) = 6.3s
    expected_enable = "between(t,2.95,6.3)"
    for elem in lt_elems:
        assert elem["enable"] == expected_enable
        assert elem["sub_type"] == "goal_lower_third"

    # 1. Main background box
    bg_box = next(e for e in lt_elems if e["type"] == "drawbox" and e["w"] == "920")
    assert bg_box["color"] == "black@0.75"
    assert bg_box["y"] == "1210"

    # 2. Accent bar in club color (Werder Bremen green: #1B7F49)
    accent_bar = next(e for e in lt_elems if e["type"] == "drawbox" and e["w"] == "12")
    assert "#1B7F49" in accent_bar["color"].upper() or "1B7F49" in accent_bar["color"]

    # 3. Text line 1: TOR! • 46'
    line1 = next(e for e in lt_elems if e["type"] == "drawtext" and "TOR!" in e["text"])
    assert "46'" in line1["text"]
    assert line1["fontcolor"] == "#FACC15"

    # 4. Text line 2: Scorer full name + new score (NICLAS FÜLLKRUG   1 : 0)
    line2 = next(e for e in lt_elems if e["type"] == "drawtext" and "FÜLLKRUG" in e["text"])
    assert "NICLAS FÜLLKRUG" in line2["text"]
    assert "1 : 0" in line2["text"]


def test_goal_lower_third_suppressed_on_replay_and_miss(project_root, paths_cfg):
    """
    Lower-Third is suppressed when is_replay=True or is_goal=False.
    """
    assets_root = project_root / "assets"
    bg_ctx = {"canvas": {"w": 2560, "h": 1440}}

    # 1. Replay suppression
    render_replay = {
        "is_replay": True,
        "goal_event": {"is_goal": True, "t_goal": 2.0},
    }
    assert build_goal_lower_third(render_replay, paths_cfg, assets_root, bg_ctx) == []

    # 2. Miss suppression
    render_miss = {
        "goal_event": {"is_goal": False, "t_goal": 0.0},
    }
    assert build_goal_lower_third(render_miss, paths_cfg, assets_root, bg_ctx) == []

    # 3. trim_timeline_for_replay strips existing lower-third
    timeline_with_lt = {
        "duration": 5.0,
        "render": {"duration_sec": 5.0, "goal_event": {"is_goal": True, "t_goal": 2.0}},
        "goal_event": {"is_goal": True, "t_goal": 2.0},
        "ui_elements": [
            {"type": "drawbox", "sub_type": "goal_lower_third", "text": "TOR!"},
            {"type": "drawtext", "sub_type": "home_score", "text": "1"},
        ]
    }
    trimmed = trim_timeline_for_replay(timeline_with_lt)
    assert not any(e.get("sub_type") == "goal_lower_third" for e in trimmed["ui_elements"])
    assert any(e.get("sub_type") == "replay_badge" for e in trimmed["ui_elements"])


# =========================================================================
# 3. Baustelle 3: Deadball Director Cut (Front-Schuss -> Side-Jubel)
# =========================================================================

def test_deadball_director_cut_trimming_and_zoom():
    """
    WP E Baustelle 3 Acceptance Test:
    Automated 2-Camera Deadball Director Cut:
    - Segment 1: Front Live-Schuss from 0.0s to t_goal + 0.85s (keeps run-up, shot, net wobble)
    - Segment 2: Side Close-Up Celebration trimmed to [t_goal + 0.65s, duration],
                 starts directly at 1.85x celebration zoom.
    - Cut transition duration is 0.2s matching the 0.2s temporal overlap!
    """
    raw_timeline = {
        "duration": 6.5,
        "render": {
            "duration_sec": 6.5,
            "goal_event": {"is_goal": True, "t_goal": 3.0, "scoring_player": "fullkrug"},
        },
        "goal_event": {"is_goal": True, "t_goal": 3.0, "scoring_player": "fullkrug"},
        "entities": [
            {
                "entity_id": "player_shooter",
                "t_offset": 0.0,
                "actions": [
                    {"action_id": "idle", "duration_sec": 1.2},
                    {"action_id": "run", "duration_sec": 1.0},
                    {"action_id": "penalty_kick", "duration_sec": 0.8},
                    {"action_id": "raise_arms", "duration_sec": 3.5},
                ]
            }
        ],
        "props": [
            {
                "prop_entity_id": "ball",
                "mode_timeline": [
                    {"prop_mode_id": "ball_still", "t_start": 0.0, "t_end": 2.2},
                    {"prop_mode_id": "ball_flight", "t_start": 2.2, "t_end": 3.0},
                    {"prop_mode_id": "post_goal_bounce", "t_start": 3.0, "t_end": 6.5},
                ]
            }
        ],
        "ui_elements": [
            {"type": "drawtext", "sub_type": "goal_lower_third", "text": "TOR!"}
        ]
    }

    # 1. Segment 1: Front Shot
    # t_goal = 3.0s -> window: [0.0s, 3.0 + 0.85 = 3.85s]
    seg1 = trim_timeline_for_deadball_front_shot(raw_timeline)
    assert seg1["render"]["duration_sec"] == 3.85
    assert seg1["duration"] == 3.85
    assert seg1["render"]["deadball_window"] == {"t_start": 0.0, "t_end": 3.85}
    # Lower-third suppressed in Segment 1
    assert not any(e.get("sub_type") == "goal_lower_third" for e in seg1["ui_elements"])
    # Run-up and shot preserved
    shooter_acts_seg1 = seg1["entities"][0]["actions"]
    assert len(shooter_acts_seg1) == 4
    total_dur_seg1 = sum(a["duration_sec"] for a in shooter_acts_seg1)
    assert abs(total_dur_seg1 - 3.85) < 0.01

    # 2. Segment 2: Side Celebration Zoom
    # t_goal = 3.0s -> window: [3.0 + 0.65 = 3.65s, 6.5s] -> duration: 2.85s
    seg2 = trim_timeline_for_deadball_side_celebration(raw_timeline)
    assert seg2["render"]["duration_sec"] == 2.85
    assert seg2["duration"] == 2.85
    assert seg2["render"]["deadball_window"] == {"t_start": 3.65, "t_end": 6.5}
    assert seg2["render"]["is_deadball_celebration"] is True
    assert seg2["goal_event"]["t_goal"] == 0.0

    # 3. Check Temporal Continuity for 0.2s Broadcast Cut
    # seg1 ends at 3.85s; seg2 starts at 3.65s -> overlap is exactly 0.20s!
    overlap = round(seg1["render"]["duration_sec"] - seg2["render"]["deadball_window"]["t_start"], 2)
    assert overlap == 0.20, f"Expected 0.20s cut overlap, got {overlap}s"

    # 4. Check Celebration Zoom in Segment 2 starts immediately locked at 1.85x
    job_seg2 = {}
    bg_ctx_side = {"view_id": "side_view:home"}
    all_layers_seg2 = [
        {
            "entity_id": "player_shooter",
            "t_start": 0.0,
            "t_end": 2.85,
            "anim": {
                "pos": [
                    {"t": 0.0, "x": 700.0, "y": 920.0},
                    {"t": 2.85, "x": 750.0, "y": 920.0},
                ]
            }
        }
    ]
    _apply_side_view_celebration_zoom(
        job=job_seg2,
        bg_ctx=bg_ctx_side,
        render=seg2["render"],
        timeline=seg2,
        all_layers=all_layers_seg2,
        duration_sec=2.85,
        out_w=2560,
        out_h=1440,
    )

    assert "camera" in job_seg2
    cam = job_seg2["camera"]
    # Zoom starts directly at 1.85 from t=0.0
    assert cam["anim"]["zoom"][0]["t"] == 0.0
    assert cam["anim"]["zoom"][0]["zoom"] == 1.85
    assert cam["anim"]["zoom"][-1]["zoom"] == 1.85


def test_playbook_model_accepts_front_to_side_celeb():
    """
    PenaltyPlaybook and FreekickPlaybook validate 'front_to_side_celeb'.
    """
    pen = PenaltyPlaybook(
        playbook_type="penalty",
        view="front_to_side_celeb",
        target="goal_left_corner",
        is_goal=True,
        cast={"shooter": "fullkrug", "gk": "schlager"},
    )
    assert pen.view == "front_to_side_celeb"

    fk = FreekickPlaybook(
        playbook_type="freekick",
        view="front_to_side_celeb",
        target="goal_left_corner",
        is_goal=True,
        cast={"shooter": "fullkrug", "gk": "schlager", "wall": ["p1", "p2", "p3", "p4"]},
    )
    assert fk.view == "front_to_side_celeb"
