"""
WP 1 Invarianten-Tests für side_view: Homographie & Tiefen-Skalierung (Audit 1.1).
"""
import json
import math
from pathlib import Path

from pipeline.playbook_models import OpenPlayPlaybook, PlayStep
from pipeline.physics.ball_physics import get_ball_scale
from pipeline.physics.player_physics import get_player_scale
from pipeline.resolvers.open_play_steps import execute_play_sequence


def test_side_view_homography_roundtrip(pitch_side_home, pitch_side_away):
    """Prüft, dass logical_to_screen <-> screen_to_logical in side_view auf < 0.05m genau invertierbar ist."""
    # Home half points:
    home_points_m = [
        (-52.5, -34.0),
        (-52.5, -3.66),
        (-52.5, 3.66),
        (-52.5, 34.0),
        (-41.5, 0.0),
        (-25.0, 10.0),
        (0.0, 0.0),
    ]
    for lx, ly in home_points_m:
        sx, sy = pitch_side_home.logical_to_screen(lx, ly)
        rx, ry = pitch_side_home.screen_to_logical(sx, sy)
        err = math.hypot(rx - lx, ry - ly)
        assert err < 0.05, f"Home homography roundtrip error {err:.4f}m at ({lx}, {ly}) -> screen=({sx:.1f}, {sy:.1f}) -> ({rx:.2f}, {ry:.2f})"

    # Away half points:
    away_points_m = [
        (0.0, 0.0),
        (25.0, -10.0),
        (41.5, 0.0),
        (52.5, -34.0),
        (52.5, -3.66),
        (52.5, 3.66),
        (52.5, 34.0),
    ]
    for lx, ly in away_points_m:
        sx, sy = pitch_side_away.logical_to_screen(lx, ly)
        rx, ry = pitch_side_away.screen_to_logical(sx, sy)
        err = math.hypot(rx - lx, ry - ly)
        assert err < 0.05, f"Away homography roundtrip error {err:.4f}m at ({lx}, {ly}) -> screen=({sx:.1f}, {sy:.1f}) -> ({rx:.2f}, {ry:.2f})"


def test_side_view_depth_scale_monotonicity(bg_ctx_side_home):
    """Prüft, dass Spieler- und Ball-Skalierung in side_view von der fernen Seitenlinie (y=681.0) zur nahen Seitenlinie (y=1210.0) streng monoton wachsen."""
    y_samples = [681.0, 800.0, 940.0, 1080.0, 1210.0]
    p_scales = [get_player_scale(y, bg_ctx_side_home) for y in y_samples]
    b_scales = [get_ball_scale(y, bg_ctx_side_home) for y in y_samples]

    for i in range(len(y_samples) - 1):
        assert p_scales[i + 1] > p_scales[i], f"Player scale not monotonic in side_view: {p_scales}"
        assert b_scales[i + 1] > b_scales[i], f"Ball scale not monotonic in side_view: {b_scales}"


def test_side_view_projection_config_alignment(project_root: Path):
    """
    Prüft, dass default_projection.side_view in player_defaults.json und ball_and_shots.json
    mit dem echten side_view-Spielfeldband aus pitch_anchors.json (y_far=681.0, y_near=1210.0)
    synchronisiert ist.
    """
    player_defs = json.loads((project_root / "config" / "engine" / "player_defaults.json").read_text(encoding="utf-8-sig"))
    ball_defs = json.loads((project_root / "config" / "engine" / "ball_and_shots.json").read_text(encoding="utf-8-sig"))

    p_sv = player_defs["default_projection"]["side_view"]
    b_sv = ball_defs["ball_render_defaults"]["default_projection"]["side_view"]

    assert abs(float(p_sv["y_far"]) - 681.0) < 1.0, f"player_defaults.json side_view y_far is {p_sv['y_far']}, expected ~681.0"
    assert abs(float(p_sv["y_near"]) - 1210.0) < 1.0, f"player_defaults.json side_view y_near is {p_sv['y_near']}, expected ~1210.0"
    assert abs(float(b_sv["y_far"]) - 681.0) < 1.0, f"ball_and_shots.json side_view y_far is {b_sv['y_far']}, expected ~681.0"
    assert abs(float(b_sv["y_near"]) - 1210.0) < 1.0, f"ball_and_shots.json side_view y_near is {b_sv['y_near']}, expected ~1210.0"


def test_side_view_ball_scale_no_double_scaling_or_030_jump(pitch_side_home, bg_ctx_side_home):
    """
    Prüft, dass der Ball in side_view (Open Play & Deadballs via shot_resolver) weder doppelt skaliert wird
    (use_projection_scale=True UND Keyframe-Scale s != 1.0) noch vor t_kick auf einen hardcodierten Wert s=0.30 springt.
    """
    from pipeline.playbook_models import FreekickCast, FreekickPlaybook
    from pipeline.resolvers.freekick_timeline import build_freekick_timeline

    pb_fk = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        cast=FreekickCast(shooter="weiser", gk="bredlow", wall=["friedl"]),
        is_goal=True,
        outcome="goal",
        target="goal_left_corner",
    )
    tl_fk = build_freekick_timeline(pb_fk, pitch_side_home, "side_view", bg_ctx_side_home)

    pb_op = OpenPlayPlaybook(
        playbook_type="open_play",
        view="side_view",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast={"striker": "weiser", "gk": "bredlow"},
        steps=[
            PlayStep(step_type="carry", actor="weiser", start_pos=(-25.0, 0.0), target_pos=(-38.0, 0.0), duration=1.2),
            PlayStep(step_type="finish", actor="weiser", secondary_actor="bredlow", finish_type="powershot", finish_target="goal_left_corner", outcome="goal"),
        ],
    )
    tl_op = execute_play_sequence(pb_op, pb_op.steps, pitch_side_home, "side_view", bg_ctx_side_home)

    pb_op_no_finish = OpenPlayPlaybook(
        playbook_type="open_play",
        view="side_view",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast={"striker": "fullkrug", "passer": "weiser", "gk": "bredlow"},
        steps=[
            PlayStep(step_type="carry", actor="weiser", start_pos=(-25.0, 0.0), target_pos=(-38.0, 0.0), duration=1.2),
            PlayStep(step_type="pass", actor="weiser", secondary_actor="fullkrug", start_pos=(-38.0, 0.0), target_pos=(-42.0, 5.0)),
        ],
    )
    tl_op_no_finish = execute_play_sequence(pb_op_no_finish, pb_op_no_finish.steps, pitch_side_home, "side_view", bg_ctx_side_home)

    for label, tl in [("freekick", tl_fk), ("open_play_with_finish", tl_op), ("open_play_no_finish", tl_op_no_finish)]:
        ball_prop = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball" or p.get("prop_id") == "ball")
        use_proj = bool(ball_prop.get("use_projection_scale", False))
        for seg in ball_prop.get("mode_timeline", []):
            scales = [float(k.get("s", 1.0)) for k in seg.get("anim", {}).get("scale", [])]
            if use_proj:
                for s_val in scales:
                    assert abs(s_val - 1.0) < 0.05, (
                        f"[{label}] Double ball scaling in side_view: use_projection_scale=True but keyframe s={s_val}"
                    )
            else:
                for s_val in scales:
                    assert abs(s_val - 0.30) > 1e-4, f"[{label}] Hardcoded 0.30 ball scale leak found in side_view segment!"
