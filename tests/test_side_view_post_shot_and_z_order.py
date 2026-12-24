"""
WP 1 Invarianten-Tests für side_view: Post-Goal, Out-of-Bounds & Z-Index-Staffelung (Audit 1.3 & Auflage 2).
"""
import json
from pathlib import Path

from pipeline.playbook_models import FreekickCast, FreekickPlaybook, OpenPlayPlaybook, PlayStep
from pipeline.resolvers.freekick_timeline import build_freekick_timeline
from pipeline.resolvers.open_play_steps import execute_play_sequence


def test_side_view_z_index_hierarchy_flight_and_in_net(project_root: Path, pitch_side_home, bg_ctx_side_home):
    """
    Prüft Auflage 2 (Z-Index-Hierarchie in side_view):
    1. Vor t_goal (Flugphase) muss der Ball VOR dem Torwart (gk_z=3100.0) und vor der Netzmaske (mask_z=2950.0) liegen.
    2. Ab t_goal (im Netz) muss z_index_in_net HINTER der vorderen Pfosten-/Netzmaske (mask_z=2950.0) liegen (< 2950.0).
    """
    from pipeline.timeline_to_composite import _build_goal_mask_layer

    pb = OpenPlayPlaybook(
        playbook_type="open_play",
        view="side_view",
        home_team="werder_bremen",
        away_team="vfb_stuttgart",
        cast={"striker": "weiser", "passer": "fullkrug", "gk": "bredlow"},
        steps=[
            PlayStep(step_type="run", actor="fullkrug", start_pos=(-25.0, -25.0), target_pos=(-35.0, -25.0), duration=0.8),
            PlayStep(step_type="run", actor="weiser", start_pos=(-25.0, 0.0), target_pos=(-35.0, 0.0), duration=0.8),
            PlayStep(step_type="finish", actor="weiser", secondary_actor="bredlow", finish_type="powershot", finish_target="goal_left_corner", outcome="goal"),
        ],
    )
    tl = execute_play_sequence(pb, pb.steps, pitch_side_home, "side_view", bg_ctx_side_home)

    gk_ent = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
    gk_z = float(gk_ent["z_index"])
    mask_layer = _build_goal_mask_layer("side_view", project_root / "assets", tl["duration_sec"])
    mask_z = float(mask_layer["placement"]["z_index"])

    fg_player = next(e for e in tl["entities"] if e["entity_id"] == "player_weiser")
    bg_player = next(e for e in tl["entities"] if e["entity_id"] == "player_fullkrug")
    assert float(fg_player["z_index"]) > mask_z, f"Foreground player (y >= 825.0) must be in front of mask_z ({mask_z})"
    assert float(bg_player["z_index"]) < mask_z, f"Background player behind far post (y < 825.0) must be behind mask_z ({mask_z})"

    ball_prop = next(p for p in tl["props"] if p.get("prop_entity_id") == "ball")
    modes = ball_prop["mode_timeline"]

    # Die letzten beiden Segmente bei einem Tor sind Schussflug (vor t_goal) und Ball im Netz (ab t_goal)
    flight_seg = modes[-2]
    net_seg = modes[-1]

    assert float(flight_seg["z_index"]) > gk_z, (
        f"Flying ball before t_goal in side_view has z_index={flight_seg['z_index']}, must be > gk_z ({gk_z})!"
    )
    assert float(net_seg["z_index"]) < mask_z, (
        f"Ball inside net at t >= t_goal in side_view has z_index={net_seg['z_index']}, must be < mask_z ({mask_z})!"
    )


def test_side_view_away_goal_block_out_of_bounds_locality(pitch_side_away, bg_ctx_side_away):
    """
    Prüft, dass ein geblockter Ball (neben_tor / ueber_tor) am rechten Tor (away_goal, x ≈ 2184)
    in side_view hinter das rechte Tor abprallt (x > 2200) und NICHT 2000px weit nach links zu x=230 fliegt!
    """
    for block_dir in ("neben_tor", "ueber_tor"):
        pb = FreekickPlaybook(
            playbook_type="freekick",
            view="side_view",
            goal_side="away",
            cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
            is_goal=False,
            outcome="gk_block",
            gk_behavior="block",
            block_direction=block_dir,
            has_followup=False,
            target="goal_left_corner",
        )
        tl = build_freekick_timeline(pb, pitch_side_away, "side_view", bg_ctx_side_away)
        final_pos = tl["props"][0]["mode_timeline"][-1]["anim"]["pos"][-1]
        assert final_pos["x"] > 2200.0, (
            f"Away-goal {block_dir} in side_view flew to x={final_pos['x']:.1f} instead of staying behind the right goal (x > 2200)!"
        )


def test_side_view_ins_feld_rebound_stays_on_pitch(pitch_side_home, bg_ctx_side_home):
    """
    Prüft, dass ein Abpraller 'ins_feld' (ohne expliziten rebound_anchor) in side_view
    auf dem Rasen (681.0 <= y <= 1210.0) landet und nicht auf front_view y=805.0 in der Tribüne.
    """
    pb = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
        is_goal=False,
        outcome="gk_block",
        gk_behavior="block",
        block_direction="ins_feld",
        has_followup=False,
        target="goal_left_corner",
    )
    tl = build_freekick_timeline(pb, pitch_side_home, "side_view", bg_ctx_side_home)
    final_pos = tl["props"][0]["mode_timeline"][-1]["anim"]["pos"][-1]
    assert 681.0 <= final_pos["ground_y"] <= 1210.0, (
        f"side_view 'ins_feld' rebound landed at ground_y={final_pos['ground_y']:.1f} (off-pitch grandstand) instead of [681.0, 1210.0]!"
    )


def test_side_view_post_goal_roll_into_net_direction(pitch_side_home, bg_ctx_side_home, pitch_side_away, bg_ctx_side_away):
    """
    Prüft, dass der Ball nach dem Netz-Drop in side_view tiefer ins Netz rollt
    (Home-Goal links: dx <= 0; Away-Goal rechts: dx >= 0) und nicht aus dem Tor heraus.
    """
    # Home Goal (Left side of screen: net extends to -X)
    pb_home = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        goal_side="home",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
        is_goal=True,
        outcome="goal",
        target="goal_left_corner",
    )
    tl_home = build_freekick_timeline(pb_home, pitch_side_home, "side_view", bg_ctx_side_home)
    net_pos_home = tl_home["props"][0]["mode_timeline"][-1]["anim"]["pos"]
    dx_roll_home = net_pos_home[-1]["x"] - net_pos_home[0]["x"]
    assert dx_roll_home <= 0.0, f"Home goal in side_view rolled +X out of net (dx={dx_roll_home:.2f}px), expected <= 0!"

    # Away Goal (Right side of screen: net extends to +X)
    pb_away = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        goal_side="away",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
        is_goal=True,
        outcome="goal",
        target="goal_left_corner",
    )
    tl_away = build_freekick_timeline(pb_away, pitch_side_away, "side_view", bg_ctx_side_away)
    net_pos_away = tl_away["props"][0]["mode_timeline"][-1]["anim"]["pos"]
    dx_roll_away = net_pos_away[-1]["x"] - net_pos_away[0]["x"]
    assert dx_roll_away >= 0.0, f"Away goal in side_view rolled -X out of net (dx={dx_roll_away:.2f}px), expected >= 0!"


def test_side_view_freekick_position_matching_canvas_click(pitch_side_home, pitch_side_away, bg_ctx_side_home, bg_ctx_side_away):
    """
    Prüft, dass vom User im UI auf dem Canvas ausgewählte Freistoß-Positionen
    (z.B. (1800, 1130) für Away oder (750, 1130) für Home)
    zu 100% exakt als Ball-Startposition übernommen werden (Fehler < 1.0px).
    """
    # 1. Away Goal (Right side)
    pb_away = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        goal_side="away",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
        click_x=1351.0,
        click_y=871.0,
        is_goal=True,
        target="goal_right_corner",
    )
    from engine.pipeline.physics.ball_physics import get_visible_ball_diameter_px

    tl_away = build_freekick_timeline(pb_away, pitch_side_away, "side_view", bg_ctx_side_away)
    ball_pos_away = tl_away["props"][0]["mode_timeline"][0]["anim"]["pos"][0]
    assert abs(ball_pos_away["x"] - 1351.0) < 1.0, f"Away freekick ball X={ball_pos_away['x']}, expected 1351.0"
    assert abs(ball_pos_away["ground_y"] - 871.0) < 1.0, f"Away freekick ball ground_y={ball_pos_away['ground_y']}, expected 871.0"
    assert abs((ball_pos_away["ground_y"] - ball_pos_away["y"]) - 0.5 * get_visible_ball_diameter_px(ball_pos_away["ground_y"], bg_ctx_side_away)) < 0.5

    # 2. Home Goal (Left side)
    pb_home = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        goal_side="home",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
        click_x=1208.0,
        click_y=871.0,
        is_goal=True,
        target="goal_left_corner",
    )
    tl_home = build_freekick_timeline(pb_home, pitch_side_home, "side_view", bg_ctx_side_home)
    ball_pos_home = tl_home["props"][0]["mode_timeline"][0]["anim"]["pos"][0]
    assert abs(ball_pos_home["x"] - 1208.0) < 1.0, f"Home freekick ball X={ball_pos_home['x']}, expected 1208.0"
    assert abs(ball_pos_home["ground_y"] - 871.0) < 1.0, f"Home freekick ball ground_y={ball_pos_home['ground_y']}, expected 871.0"
    assert abs((ball_pos_home["ground_y"] - ball_pos_home["y"]) - 0.5 * get_visible_ball_diameter_px(ball_pos_home["ground_y"], bg_ctx_side_home)) < 0.5


def test_side_view_goal_impact_net_penetration(pitch_side_home, pitch_side_away, bg_ctx_side_home, bg_ctx_side_away):
    """
    Prüft, dass der Ball nach dem Torerfolg (t > t_goal) in side_view tief in das Tornetz
    eindringt (mind. 25px in X) und nicht an der Torlinie kleben bleibt:
    - Home: X dringt nach links vor (x <= ball_tx - 25.0)
    - Away: X dringt nach rechts vor (x >= ball_tx + 25.0)
    """
    pb_away = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        goal_side="away",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
        is_goal=True,
        target="goal_right_corner",
    )
    tl_away = build_freekick_timeline(pb_away, pitch_side_away, "side_view", bg_ctx_side_away)
    net_kfs_away = tl_away["props"][0]["mode_timeline"][-1]["anim"]["pos"]
    ball_tx_away = net_kfs_away[0]["x"]
    max_x_away = max(kf["x"] for kf in net_kfs_away)
    assert max_x_away >= ball_tx_away + 25.0, f"Away ball penetration dx={max_x_away - ball_tx_away:.1f}px, expected >= 25.0px"

    pb_home = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        goal_side="home",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
        is_goal=True,
        target="goal_left_corner",
    )
    tl_home = build_freekick_timeline(pb_home, pitch_side_home, "side_view", bg_ctx_side_home)
    net_kfs_home = tl_home["props"][0]["mode_timeline"][-1]["anim"]["pos"]
    ball_tx_home = net_kfs_home[0]["x"]
    min_x_home = min(kf["x"] for kf in net_kfs_home)
    assert min_x_home <= ball_tx_home - 25.0, f"Home ball penetration dx={ball_tx_home - min_x_home:.1f}px, expected >= 25.0px"


def test_side_view_net_wobble_layers_built(project_root: Path, pitch_side_away, bg_ctx_side_away):
    """
    Prüft, dass bei einem Tor in side_view die animierten Net-Wobble-Layer (pre, wobble, post)
    in timeline_to_composite erzeugt werden und der Sequenzordner existiert.
    """
    from pipeline.timeline_to_composite import _build_goal_and_net_layers

    pb = FreekickPlaybook(
        playbook_type="freekick",
        view="side_view",
        goal_side="away",
        cast=FreekickCast(shooter="fullkrug", gk="hein", wall=["weiser"]),
        is_goal=True,
        target="goal_right_corner",
    )
    tl = build_freekick_timeline(pb, pitch_side_away, "side_view", bg_ctx_side_away)
    dur = float(tl.get("duration_sec") or tl.get("render", {}).get("duration_sec", 6.0))
    layers = _build_goal_and_net_layers(
        bg_view="side_view",
        assets_root=project_root / "assets",
        duration_sec=dur,
        prop_layers=[
            {"placement": {"z_index": 2900.0}, "t_start": 3.5, "anim": {"pos": [{"x": 2184.0, "y": 740.0}]}}
        ],
        render_cfg={"goal_side": "away", "goal_event": {"is_goal": True, "t_goal": 3.5, "target": "goal_right_corner"}},
        timeline=tl,
    )
    layer_names = [l["name"] for l in layers]
    assert any("wobble" in name for name in layer_names), f"Missing net wobble layer in side_view! Got: {layer_names}"
    assert any("bg_goal_mask" in name for name in layer_names), f"Missing goal mask layer in side_view! Got: {layer_names}"

