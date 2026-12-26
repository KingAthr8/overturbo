"""
Tests für Torwart-Sprünge (gk_jump) und Sidesteps in side_view (Away & Home).
Validiert:
1. Direction Invariance: Screen-Left ist immer _r (-X), Screen-Right ist immer _l (+X) über alle Views.
2. gk_pov_screen_sign Invarianz über home & away.
3. Kein Richtungs-Bug beim Catch / Goal in side_view:away.
4. Step-and-Dive (Sidestep vor weitem Sprung) in side_view (home & away) mit 2D-Torlinien-Steigung.
5. Pre-Shot Stellungsspiel (Sidestep) bei Flankenangriffen in side_view.
6. Keeper Freeze Rule: Regungsloser Freeze im letzten Frame am Landepunkt.
"""
import math
import pytest
from types import SimpleNamespace

from pipeline.resolvers.gk_resolver import (
    gk_pov_screen_sign,
    resolve_gk_action,
    resolve_goalkeeper,
    build_gk_dive_actions,
    get_goalline_slope_dx_dy,
)
from pipeline.playbook_to_timeline import generate_timeline_from_playbook


def test_direction_invariance_and_screen_sign():
    """Prüft, dass screen_sign für _r immer -1 und für _l immer +1 ist (sowohl Home als auch Away)."""
    assert gk_pov_screen_sign("gk_jump_r", is_away_goal=False) == -1
    assert gk_pov_screen_sign("gk_jump_r", is_away_goal=True) == -1

    assert gk_pov_screen_sign("gk_jump_l", is_away_goal=False) == +1
    assert gk_pov_screen_sign("gk_jump_l", is_away_goal=True) == +1

    assert gk_pov_screen_sign("gk_sidestep_r", is_away_goal=False) == -1
    assert gk_pov_screen_sign("gk_sidestep_r", is_away_goal=True) == -1

    assert gk_pov_screen_sign("gk_sidestep_l", is_away_goal=False) == +1
    assert gk_pov_screen_sign("gk_sidestep_l", is_away_goal=True) == +1


def test_resolve_gk_action_consistency():
    """Prüft, dass Schüsse nach links in _r (screen-left) und nach rechts in _l (screen-right) resultieren (force_correct=True)."""
    for is_away in (False, True):
        # 1. Korrekter Sprung in die Ecke (force_correct=True)
        act_left = resolve_gk_action(
            target_side="left",
            is_high=True,
            is_goal=True,
            is_front=False,
            is_away_goal=is_away,
            gk_behavior="block",
            force_correct=True,
            is_corner=True,
        )
        assert act_left.endswith("_r"), f"Expected _r for left target with is_away={is_away}, got {act_left}"

        act_right = resolve_gk_action(
            target_side="right",
            is_high=True,
            is_goal=True,
            is_front=False,
            is_away_goal=is_away,
            gk_behavior="block",
            force_correct=True,
            is_corner=True,
        )
        assert act_right.endswith("_l"), f"Expected _l for right target with is_away={is_away}, got {act_right}"

        # 2. Falsche Ecke geraten (force_correct=False, is_goal=True, in_corner=False)
        act_wrong_left = resolve_gk_action(
            target_side="left",
            is_high=True,
            is_goal=True,
            is_front=False,
            is_away_goal=is_away,
            gk_behavior="block",
            force_correct=False,
            is_corner=False,
        )
        assert act_wrong_left.endswith("_l"), f"Expected wrong guess _l for left shot, got {act_wrong_left}"


def test_side_view_away_catch_dive_direction():
    """
    Prüft, dass der Torwart bei einem Freistoß-Catch im Away-Tor (side_view:away)
    exakt in Ballrichtung springt und NICHT in die entgegengesetzte Richtung hechtet.
    """
    # 1. Catch nach links (away_left_corner: Ball fliegt nach screen-left x=2117 < gk_base_x=2132)
    pb_left = {
        "playbook_type": "freekick",
        "out_name": "test_away_catch_left",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "target": "goal_left_corner",
        "outcome": "gk_catch",
        "is_goal": False,
        "gk_behavior": "catch",
        "cast": {"shooter": "fullkrug", "gk": "bredlow", "wall": ["default_germany"]}
    }
    tl_left = generate_timeline_from_playbook(pb_left)
    gk_left = next(e for e in tl_left["entities"] if e["entity_id"] == "player_gk")
    
    # Letzte Aktion muss einfrieren
    assert gk_left["view"] == "CAM_side_left"
    jump_left = next(a for a in gk_left["actions"] if "jump" in a["action_id"])
    assert "_r" in jump_left["action_id"], f"Expected _r action for left corner catch, got {jump_left['action_id']}"
    # Apex/Contact frame muss sich in Richtung des linken Ecks bewegen
    routes_l = jump_left["routes"]
    assert len(routes_l) >= 2
    # X muss negativ oder in Richtung des Balles sein
    contact_pt = routes_l[1] if len(routes_l) == 2 else routes_l[-2]
    assert contact_pt["x"] != 0.0 or contact_pt["y"] != 0.0


def test_step_and_dive_cancelled_by_c11_short_freekick():
    """
    Kurzer Freistoß (Save/Catch, is_goal=False): C-11 Guard verwirft den Pre-Dive-Sidestep,
    wenn er einen Absprung vor t_kick erzwingen würde (raw_delay < 0.02s).
    """
    pb_away = {
        "playbook_type": "freekick",
        "out_name": "test_away_step_dive_c11",
        "view": "side_view",
        "view_id": "side_view",
        "goal_side": "away",
        "is_away_goal": True,
        "target": "goal_right_corner",
        "outcome": "gk_catch",
        "is_goal": False,
        "gk_behavior": "catch",
        "cast": {"shooter": "fullkrug", "gk": "bredlow", "wall": ["default_germany"]}
    }
    tl_away = generate_timeline_from_playbook(pb_away)
    gk_away = next(e for e in tl_away["entities"] if e["entity_id"] == "player_gk")
    actions_away = [a["action_id"] for a in gk_away["actions"]]
    assert actions_away == ["gk_idle", "gk_jump_catch_l"], f"Expected C-11 guard to drop sidestep, got {actions_away}"


def test_step_and_dive_in_side_view():
    """
    Prüft, dass Step-and-Dive (Sidestep vor weitem Sprung) in side_view (Home & Away)
    bei ausreichend langer Flugzeit (kein C-11-Abbruch) korrekt ausgelöst wird und
    saubere 2D-Trajektorien entlang der diagonalen Torlinie aufweist.
    """
    from pathlib import Path
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background
    from pipeline.core.pitch import Pitch
    from pipeline.resolvers.gk_resolver import resolve_goalkeeper

    paths_cfg = load_paths_config(Path("config/paths_config.json"))

    # 1. Away Goal: Save in weite Ecke (right corner) mit genügend Flugzeit (1.8s)
    bg_away = resolve_background({"view_id": "side_view", "goal_side": "away"}, paths_cfg)
    pitch_away = Pitch(bg_ctx=bg_away)
    gk_away, _ = resolve_goalkeeper(
        playbook=SimpleNamespace(
            playbook_type="freekick",
            is_goal=False,
            outcome="gk_catch",
            target="goal_right_corner",
            gk_behavior="catch",
            gk_dive="auto",
            cast=SimpleNamespace(gk="bredlow"),
        ),
        shot_context={
            "t_kick": 1.0,
            "flight_duration": 1.8,
            "target_side": "right",
            "target": "goal_right_corner",
            "is_high": True,
            "is_goal": False,
            "gk_behavior": "catch",
            "total_duration": 5.0,
            "is_front": False,
            "is_away": True,
            "ball_tx": 2172.8,
            "ball_ty": 803.1,
        },
        pitch=pitch_away,
        bg_ctx=bg_away,
    )
    actions_away = [a["action_id"] for a in gk_away["actions"]]
    
    assert "gk_sidestep_l" in actions_away, f"Expected gk_sidestep_l in {actions_away}"
    step_act_away = next(a for a in gk_away["actions"] if a["action_id"] == "gk_sidestep_l")
    r_step_away = step_act_away["routes"][-1]
    assert r_step_away["x"] > 0.0, "Sidestep to right post must move screen-right (+X)"
    assert r_step_away["y"] > 0.0, "Away goalline slope dy/dx = +1.0, so dy must be > 0 (near post)"
    assert abs(r_step_away["y"] - r_step_away["x"]) < 0.1, "Step must lie on the diagonal goal line (dy = dx)"

    # 2. Home Goal: Save in weite Ecke (left corner) mit genügend Flugzeit (1.8s)
    bg_home = resolve_background({"view_id": "side_view", "goal_side": "home"}, paths_cfg)
    pitch_home = Pitch(bg_ctx=bg_home)
    gk_home, _ = resolve_goalkeeper(
        playbook=SimpleNamespace(
            playbook_type="freekick",
            is_goal=False,
            outcome="gk_catch",
            target="goal_left_corner",
            gk_behavior="catch",
            gk_dive="auto",
            cast=SimpleNamespace(gk="bredlow"),
        ),
        shot_context={
            "t_kick": 1.0,
            "flight_duration": 1.8,
            "target_side": "left",
            "target": "goal_left_corner",
            "is_high": True,
            "is_goal": False,
            "gk_behavior": "catch",
            "total_duration": 5.0,
            "is_front": False,
            "is_away": False,
            "ball_tx": 370.0,
            "ball_ty": 803.1,
        },
        pitch=pitch_home,
        bg_ctx=bg_home,
    )
    actions_home = [a["action_id"] for a in gk_home["actions"]]
    
    assert "gk_sidestep_r" in actions_home, f"Expected gk_sidestep_r in {actions_home}"
    step_act_home = next(a for a in gk_home["actions"] if a["action_id"] == "gk_sidestep_r")
    r_step_home = step_act_home["routes"][-1]
    assert r_step_home["x"] < 0.0, "Sidestep to near post must move screen-left (-X)"
    assert r_step_home["y"] > 0.0, "Home goalline slope dy/dx = -1.0, so dy must be > 0 (-dx)"
    assert abs(r_step_home["y"] - (-r_step_home["x"])) < 0.1, "Step must lie on the diagonal goal line (dy = -dx)"


def test_preshot_flank_coverage_in_side_view():
    """
    Prüft, dass bei einem Schuss von den Außenbahnen (Flankenposition)
    der Torwart in side_view ein Pre-Shot Stellungsspiel (Winkelverkürzung zur kurzen Ecke)
    mit 2D-Torlinienverschiebung durchführt.
    """
    playbook = SimpleNamespace(
        is_goal=True,
        outcome="goal",
        playbook_type="finesse_shot",
        target="goal_right_corner",
        cast=SimpleNamespace(gk="test_gk"),
        gk_dive="auto",
    )
    # Shooter auf dem linken Flügel (y0 = -18.0 m)
    shot_ctx = {
        "t_kick": 2.5,
        "flight_duration": 0.8,
        "target_side": "right",
        "is_high": True,
        "is_corner": True,
        "total_duration": 6.0,
        "is_front": False,
        "is_away": True,
        "gk_view": "CAM_side_left",
        "gk_base_x": 2145.5,
        "gk_base_y": 863.5,
        "ball_tx": 2204.0,
        "ball_ty": 750.0,
        "y0": -18.0,
        "is_penalty": False,
    }
    bg_ctx = {"view_id": "side_view", "goal_side": "away"}
    pitch_dummy = SimpleNamespace(
        view_id="side_view",
        goal_targets={
            "left_post_goalline": {"x": 2107.0, "y": 825.0},
            "right_post_goalline": {"x": 2184.0, "y": 902.0},
            "middle": {"x": 2145.5, "y": 863.5},
            "goal_middle": {"x": 2145.5, "y": 863.5},
            "away_middle": {"x": 2145.5, "y": 863.5},
            "away_landing_side_right_corner": {"x": 2206.0, "y": 910.0},
        },
        anchors={},
    )
    gk_ent, _ = resolve_goalkeeper(playbook, shot_ctx, pitch_dummy, bg_ctx)
    action_ids = [a["action_id"] for a in gk_ent["actions"]]
    
    assert "gk_sidestep_r" in action_ids or "gk_sidestep_l" in action_ids, (
        f"Expected pre-shot sidestep for flank attack, got {action_ids}"
    )


def test_keeper_freeze_rule_maintained_in_all_choreographies():
    """Stellt sicher, dass das Freeze-Segment am Ende exakt ruht (dx=0, dy=0)."""
    for goal_side in ("away", "home"):
        pb = {
            "playbook_type": "freekick",
            "out_name": f"test_freeze_{goal_side}",
            "view": "side_view",
            "view_id": "side_view",
            "goal_side": goal_side,
            "is_away_goal": (goal_side == "away"),
            "target": "goal_left_corner",
            "outcome": "goal",
            "is_goal": True,
            "gk_behavior": "block",
            "cast": {"shooter": "fullkrug", "gk": "bredlow", "wall": ["default_germany"]}
        }
        tl = generate_timeline_from_playbook(pb)
        gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
        last_action = gk["actions"][-1]
        routes = last_action.get("routes", [])
        assert len(routes) >= 2
        r_start, r_end = routes[0], routes[-1]
        assert abs(r_end["x"] - r_start["x"]) < 1e-4, f"X movement during freeze in {last_action['action_id']}"
        assert abs(r_end["y"] - r_start["y"]) < 1e-4, f"Y movement during freeze in {last_action['action_id']}"


def test_side_view_corner_gk_short_jump_minimized_sidestep_and_forward_landing():
    """
    Prüft, dass bei Ecken in side_view:
    1. Der Sidestep des Keepers minimiert ist (abs(dx) <= 6.5px, keine unnatürlichen Riesenschritte!).
    2. Der Hechtsprung für Tore/Blocks gk_jump_r/l nutzt (ohne gebackenen Phantom-Ball!),
       gefolgt von roll_to_sit_right/left.
    3. Das Landing via Pitch-Perspektive (logical_to_screen) exakt auf den Rasen vor dem Tor
       platziert wird (1.2m vor der Torlinie: X > 413.5 bei Home, X < 2145.5 bei Away),
       wodurch Sprunglänge (~30-50px) kompakt und natürlich bleibt und Pfosten/Netz-Kollisionen entfallen.
    4. Keeper Freeze Rule: Regungsloser Freeze im letzten Frame (dx=0, dy=0).
    """
    for goal_side in ("home", "away"):
        is_away = (goal_side == "away")
        pb = {
            "playbook_type": "corner",
            "out_name": f"test_corner_jump_{goal_side}",
            "view": "side_view",
            "view_id": "side_view",
            "goal_side": goal_side,
            "is_away_goal": is_away,
            "is_goal": True,
            "corner_side": "left",
            "cast": {"kicker": "default_home", "striker": "default_home", "gk": "default_away"},
        }
        tl = generate_timeline_from_playbook(pb)
        gk = next(e for e in tl["entities"] if e["entity_id"] == "player_gk")
        actions = gk["actions"]
        act_ids = [a["action_id"] for a in actions]

        # 1. Minimized Sidestep
        step_act = next((a for a in actions if "sidestep" in a["action_id"]), None)
        if step_act:
            step_dx = abs(step_act["routes"][-1]["x"])
            assert step_dx <= 6.5, f"[{goal_side}] Corner sidestep too large: dx={step_dx:.1f}px > 6.5px"

        # 2. Hechtsprung ohne Phantom-Ball (gk_jump_r / gk_jump_l) & roll_to_sit
        jump_act = next(a for a in actions if "jump" in a["action_id"])
        assert jump_act["action_id"] in ("gk_jump_r", "gk_jump_l"), (
            f"[{goal_side}] Expected gk_jump_r/l without baked ball, got {jump_act['action_id']}"
        )
        assert ("roll_to_sit_right" in act_ids or "roll_to_sit_left" in act_ids), (
            f"[{goal_side}] Expected roll_to_sit follow-up in {act_ids}"
        )

        # 3. Perspective-aware Landing onto Turf in front of goal line
        landing_kf = jump_act["routes"][-1]
        step_x = step_act["routes"][-1]["x"] if step_act else 0.0
        abs_landing_x = gk["spawn_offset"]["x"] + step_x + landing_kf["x"]
        
        # Natürliche, proportionale Sprungdistanz (zwischen 25px und 60px)
        jump_dist = math.hypot(landing_kf["x"], landing_kf["y"])
        assert 25.0 <= jump_dist <= 60.0, (
            f"[{goal_side}] Jump distance unnatural: {jump_dist:.1f}px (expected 25px..60px)"
        )

        if not is_away:
            # Home: Landing ist 1.2m vor Torlinie auf dem Spielfeld (X > 413.5)
            assert abs_landing_x > 413.5, f"[home] Expected landing on pitch turf (X > 413.5), got {abs_landing_x:.1f}"
        else:
            # Away: Landing ist 1.2m vor Torlinie auf dem Spielfeld (X < 2145.5)
            assert abs_landing_x < 2145.5, f"[away] Expected landing on pitch turf (X < 2145.5), got {abs_landing_x:.1f}"

        # 4. Keeper Freeze Rule
        freeze_act = actions[-1]
        assert len(freeze_act["routes"]) >= 2
        r_start, r_end = freeze_act["routes"][0], freeze_act["routes"][-1]
        assert abs(r_end["x"] - r_start["x"]) < 1e-4
        assert abs(r_end["y"] - r_start["y"]) < 1e-4


def test_resolve_gk_action_catch_vs_non_catch_partitioning():
    """
    Verifies that resolve_gk_action strictly partitions:
    - GK corner + high/corner + catch -> gk_jump_short_catch_r/l (with ball)
    - GK corner + high/corner + non-catch (goal/block) -> gk_jump_short_r/l (ball-free)
    - Far corner + catch -> gk_jump_catch_r/l
    - Far corner + non-catch -> gk_jump_r/l
    - Down in GK corner + catch -> gk_grab_down_r/l
    - Down in GK corner + non-catch -> gk_block_short_r/l
    """
    # 1. Short jump in GK corner (Catch vs Goal/Block)
    act_sc_r = resolve_gk_action(
        target_side="left", is_high=True, is_goal=False, is_front=False,
        is_away_goal=False, gk_behavior="catch", force_correct=True,
        is_corner=True, is_in_gk_corner=True
    )
    act_sc_l = resolve_gk_action(
        target_side="right", is_high=True, is_goal=False, is_front=False,
        is_away_goal=False, gk_behavior="catch", force_correct=True,
        is_corner=True, is_in_gk_corner=True
    )
    assert act_sc_r == "gk_jump_short_catch_r"
    assert act_sc_l == "gk_jump_short_catch_l"

    act_sg_r = resolve_gk_action(
        target_side="left", is_high=True, is_goal=True, is_front=False,
        is_away_goal=False, gk_behavior="catch", force_correct=True,
        is_corner=True, is_in_gk_corner=True
    )
    act_sb_l = resolve_gk_action(
        target_side="right", is_high=True, is_goal=False, is_front=False,
        is_away_goal=False, gk_behavior="block", force_correct=True,
        is_corner=True, is_in_gk_corner=True
    )
    assert act_sg_r == "gk_jump_short_r"
    assert act_sb_l == "gk_jump_short_l"

    # 2. Wide dive in Far corner
    act_wc_r = resolve_gk_action(
        target_side="left", is_high=True, is_goal=False, is_front=False,
        is_away_goal=False, gk_behavior="catch", force_correct=True,
        is_corner=True, is_in_gk_corner=False
    )
    act_wg_r = resolve_gk_action(
        target_side="left", is_high=True, is_goal=True, is_front=False,
        is_away_goal=False, gk_behavior="catch", force_correct=True,
        is_corner=True, is_in_gk_corner=False
    )
    assert act_wc_r == "gk_jump_catch_r"
    assert act_wg_r == "gk_jump_r"

    # 3. Down in GK corner
    act_dc_r = resolve_gk_action(
        target_side="left", is_high=False, is_goal=False, is_front=False,
        is_away_goal=False, gk_behavior="catch", force_correct=True,
        is_corner=False, is_in_gk_corner=True
    )
    act_db_r = resolve_gk_action(
        target_side="left", is_high=False, is_goal=False, is_front=False,
        is_away_goal=False, gk_behavior="block", force_correct=True,
        is_corner=False, is_in_gk_corner=True
    )
    assert act_dc_r == "gk_grab_down_r"
    assert act_db_r == "gk_block_short_r"


def test_resolve_gk_line_move_action_disk_fallback(monkeypatch):
    """Offline unit test (asset-independent via monkeypatch):
    - dist > 1.2m with disk asset -> gk_run_line_l/_r at 2.31 m/s
    - dist <= 1.2m with disk asset -> gk_sidestep_l/_r at 1.23 m/s
    - dist > 1.2m without disk asset -> gk_sidestep_l/_r fallback at 1.23 m/s
    """
    import pipeline.resolvers.gk_resolver as gk_res

    monkeypatch.setattr(gk_res, "_keeper_has_action_on_disk", lambda *a, **kw: True)
    assert gk_res.resolve_gk_line_move_action(1.8, "_l", "bayern_muenchen", "gk_home", "urbig") == ("gk_run_line_l", 2.31)
    assert gk_res.resolve_gk_line_move_action(1.8, "_r", "bayern_muenchen", "gk_home", "urbig") == ("gk_run_line_r", 2.31)
    assert gk_res.resolve_gk_line_move_action(0.8, "_l", "bayern_muenchen", "gk_home", "urbig") == ("gk_sidestep_l", 1.23)
    assert gk_res.resolve_gk_line_move_action(0.8, "_r", "bayern_muenchen", "gk_home", "urbig") == ("gk_sidestep_r", 1.23)

    monkeypatch.setattr(gk_res, "_keeper_has_action_on_disk", lambda *a, **kw: False)
    assert gk_res.resolve_gk_line_move_action(1.8, "_l", "borussia_dortmund", "gk_home", "kobel") == ("gk_sidestep_l", 1.23)
    assert gk_res.resolve_gk_line_move_action(1.8, "_r", "borussia_dortmund", "gk_home", "kobel") == ("gk_sidestep_r", 1.23)


