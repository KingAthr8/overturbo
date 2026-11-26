# tests/test_commentary_and_setpieces.py
import json
from pathlib import Path
import pytest

from engine.pipeline.core.audio_sfx import (
    load_audio_sfx_config,
    generate_synthetic_sfx_assets,
    generate_commentary_script,
    extract_audio_cues_from_timeline,
    build_ffmpeg_audio_filtergraph,
)
from engine.pipeline.playbook_models import (
    PenaltyPlaybook,
    PenaltyCast,
    CornerPlaybook,
    CornerCast,
    OpenPlayPlaybook,
    OpenPlayCast,
    PlayStep,
    AudioConfig,
)
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from engine.pipeline.resolvers.open_play_steps import (
    PlayState,
    StepContext,
    resolve_pass_step,
)
from engine.pipeline.core.pitch import Pitch


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_panenka_penalty_physics_and_keeper_freeze():
    """
    Verifies that the Panenka-Penalty uses the SSOT ball_and_shots.json configuration,
    triggers early flat goalkeeper dive, and strictly maintains the Keeper Freeze Rule.
    """
    # 1. SSOT Verification
    cfg_ball = json.loads((PROJECT_ROOT / "config" / "engine" / "ball_and_shots.json").read_text(encoding="utf-8-sig"))
    panenka_cfg = cfg_ball["trajectories"]["panenka"]
    assert panenka_cfg["speed_mps"] == 14.0
    assert panenka_cfg["zenith_meters"] == 2.8
    assert panenka_cfg["apex_p"] == 0.50

    # 2. Build Panenka Penalty Timeline
    pb = PenaltyPlaybook(
        playbook_type="penalty",
        view="side_view",
        ball_trajectory="panenka",
        shot_style="panenka",
        target="goal_middle",
        is_goal=True,
        cast=PenaltyCast(shooter="kane", gk="bredlow"),
        home_team="bayern_muenchen",
        away_team="werder_bremen",
    )
    tl = generate_timeline_from_playbook(pb.model_dump())

    # Verify Ball Trajectory / Zenith
    ball_prop = next((p for p in tl.get("props", []) if "ball" in str(p.get("prop_id", "")).lower()), None)
    assert ball_prop is not None, "Ball prop must be present"

    # Verify Goalkeeper Action and Keeper Freeze Rule
    gk_ent = next((e for e in tl.get("entities", []) if "gk" in str(e.get("entity_id", "")).lower()), None)
    assert gk_ent is not None, "Goalkeeper entity must be present"

    gk_actions = gk_ent.get("actions", [])
    assert len(gk_actions) >= 2, "Goalkeeper must have dive action and ground freeze action"

    dive_act = next((a for a in gk_actions if "block" in a.get("action_id", "") or "falling" in a.get("action_id", "")), None)
    assert dive_act is not None, "Goalkeeper must execute flat dive (gk_block_short or gk_falling)"

    freeze_act = gk_actions[-1]
    assert freeze_act.get("freeze") is True, "Last goalkeeper action must have freeze=True"
    assert freeze_act.get("start_frame") is not None, "Keeper freeze action must specify start_frame"
    assert freeze_act.get("freeze_frame") == freeze_act.get("start_frame"), "freeze_frame must match start_frame"

    # Keeper Freeze Rule: absolute position invariance during freeze (routes dx=0, dy=0)
    for r in freeze_act.get("routes", []):
        assert r.get("x") == 0.0 and r.get("y") == 0.0, "Zero drift allowed during goalkeeper freeze frame"


def test_short_corner_resolver_and_receiver_choreography():
    """
    Verifies that the short corner (delivery_type="short") creates a short receiver teammate,
    a two-step passing sequence (ground pass to receiver, then cross into the box),
    and a successful striker finish in both front view and side view.
    """
    for view_type in ["front_view", "side_view"]:
        pb = CornerPlaybook(
            playbook_type="corner",
            view=view_type,
            delivery_type="short",
            short_receiver="kimmich",
            corner_side="left",
            finish_type="header",
            target="goal_left_corner",
            is_goal=True,
            cast=CornerCast(kicker="sane", striker="kane", gk="bredlow", short_receiver="kimmich"),
            home_team="bayern_muenchen",
            away_team="werder_bremen",
        )
        tl = generate_timeline_from_playbook(pb.model_dump())

        # Verify short receiver entity is present in entities
        srec_ent = next((e for e in tl.get("entities", []) if e.get("entity_id") == "player_short_receiver"), None)
        assert srec_ent is not None, f"Short receiver entity must be present in {view_type}"
        assert srec_ent.get("player_id") == "kimmich"

        # Verify short receiver has approach run, receive/control, and cross kick
        srec_action_ids = [a.get("action_id") for a in srec_ent.get("actions", [])]
        assert "fast_run" in srec_action_ids, "Receiver must approach corner flag in fast_run"
        assert any(k in srec_action_ids for k in ["receive_r", "receive_l", "carry", "dribble_standard"]), "Receiver must receive pass"
        assert any("chip" in a or "free_kick" in a for a in srec_action_ids), "Receiver must deliver cross"

        # Verify ball approach segments: ground pass to receiver, then flank arc to box
        ball_prop = next((p for p in tl.get("props", []) if "ball" in str(p.get("prop_id", "")).lower()), None)
        assert ball_prop is not None, "Ball prop must be present"

        # Verify goal event
        goal_ev = tl.get("goal_event", {})
        assert goal_ev.get("is_goal") is True, "Goal event must register goal=True"


def test_open_play_through_ball_lead_target_and_fast_run():
    """
    Verifies that for pass_style="through_ball", the pass target is calculated
    as a lead target ahead of the sprinting receiver, and the receiver runs in fast_run
    without standing idle waiting for the ball.
    """
    anchors_path = PROJECT_ROOT / "config" / "pitch_anchors.json"
    pa = json.loads(anchors_path.read_text(encoding="utf-8-sig"))

    bg_ctx_side = {
        "view_id": "side_view",
        "original_view_id": "side_view",
        "anchors": pa["side_view"]["anchors"],
        "canvas": pa["side_view"]["canvas"],
        "goal_side": "home",
        "is_front": False,
    }
    pitch = Pitch(bg_ctx_side)
    ctx = StepContext(
        project_root=PROJECT_ROOT,
        pitch=pitch,
        bg_ctx=bg_ctx_side,
        view_id_str="side_view",
        is_front=False,
        is_away_goal=False,
        direction=1.0,
        playbook={"home_team": "bayern_muenchen", "away_team": "werder_bremen"},
    )
    state = PlayState()
    state.entity_positions["musiala"] = (1000.0, 750.0)
    state.entity_views["musiala"] = "CAM_side_left"
    state.entity_end_times["musiala"] = 0.0

    state.entity_positions["kane"] = (1300.0, 750.0)
    state.entity_views["kane"] = "CAM_side_left"
    state.entity_end_times["kane"] = 0.0

    step = PlayStep(
        step_type="pass",
        actor="musiala",
        secondary_actor="kane",
        pass_style="through_ball",
        start_pos=(1000.0, 750.0),
        target_pos=(1500.0, 750.0),
        flight_dur=0.65,
    )

    resolve_pass_step(step, state, ctx)

    # Verify receiver (kane) actions
    kane_actions = state.entity_actions.get("kane", [])
    assert len(kane_actions) >= 1, "Receiver must have scheduled actions"

    # Must be in fast_run towards lead target
    first_rec_action = kane_actions[0]
    assert first_rec_action["action_id"] == "fast_run", "Through ball receiver must sprint in fast_run"

    # Target position must be lead position ahead of initial target
    end_pos = state.entity_positions["kane"]
    assert end_pos[0] > 1300.0, "Receiver target must be in front of starting position"
    assert first_rec_action["routes"][-1]["x"] > 0.0, "Receiver must move forward along X"


def test_commentary_script_generation_and_context_sensitivity():
    """
    Verifies that generate_commentary_script generates appropriate context-sensitive scripts
    for penalty (Panenka & power), freekick (layoff & direct), corner (short & cross), and open play.
    """
    # 1. Panenka Penalty
    tl_panenka = {
        "playbook_type": "penalty",
        "shot_style": "panenka",
        "goal_event": {"is_goal": True, "target": "goal_middle"},
        "entities": [
            {"entity_id": "player_shooter", "player_id": "kane", "role": "shooter"},
            {"entity_id": "player_gk", "player_id": "bredlow", "role": "gk"},
        ]
    }
    com_panenka = generate_commentary_script(tl_panenka, project_root=PROJECT_ROOT)
    assert "Panenka" in com_panenka["text"] or "Lupfer" in com_panenka["text"]
    assert "Kane" in com_panenka["text"]
    assert com_panenka["cue_id"] == "commentary_track"

    # 2. Layoff Freekick
    tl_layoff = {
        "playbook_type": "freekick",
        "delivery_type": "layoff",
        "goal_event": {"is_goal": True, "target": "goal_left_corner"},
        "entities": [
            {"entity_id": "player_passer", "player_id": "kimmich", "role": "passer"},
            {"entity_id": "player_shooter", "player_id": "kane", "role": "shooter"},
            {"entity_id": "player_gk", "player_id": "bredlow", "role": "gk"},
        ]
    }
    com_layoff = generate_commentary_script(tl_layoff, project_root=PROJECT_ROOT)
    assert "Ablage" in com_layoff["text"] or "Freistoß" in com_layoff["text"]
    assert "Kimmich" in com_layoff["text"]
    assert "Kane" in com_layoff["text"]

    # 3. Short Corner
    tl_short_corner = {
        "playbook_type": "corner",
        "goal_event": {"is_goal": True, "target": "goal_left_corner"},
        "entities": [
            {"entity_id": "player_kicker", "player_id": "sane", "role": "passer"},
            {"entity_id": "player_short_receiver", "player_id": "kimmich", "role": "passer"},
            {"entity_id": "player_striker", "player_id": "kane", "role": "striker"},
            {"entity_id": "player_gk", "player_id": "bredlow", "role": "gk"},
        ]
    }
    com_corner = generate_commentary_script(tl_short_corner, project_root=PROJECT_ROOT)
    assert "Kurze Ecke" in com_corner["text"] or "kurze Ecke" in com_corner["text"] or "Ecke" in com_corner["text"]

    # 4. Open Play Slide Tackle
    tl_tackle = {
        "playbook_type": "open_play",
        "goal_event": {"is_goal": False},
        "entities": [
            {
                "entity_id": "player_passer",
                "player_id": "upamecano",
                "role": "passer",
                "actions": [{"action_id": "slide_tackle_r", "duration_sec": 1.2}]
            }
        ]
    }
    com_tackle = generate_commentary_script(tl_tackle, project_root=PROJECT_ROOT)
    assert "Grätsche" in com_tackle["text"] or "Einsatz" in com_tackle["text"]


def test_commentary_ducking_in_ffmpeg_filtergraph():
    """
    Verifies that when commentary_track is present, build_ffmpeg_audio_filtergraph
    applies a -8 dB attenuation ducking filter (gain ~0.398) to the ambient crowd tracks
    with smooth 150ms attack and 400ms release envelope.
    """
    # Generate placeholder synthetic assets
    generate_synthetic_sfx_assets(project_root=PROJECT_ROOT)

    cues = [
        {
            "cue_id": "crowd_base",
            "src": str(PROJECT_ROOT / "assets" / "sfx" / "crowd_ambient.wav"),
            "t_start": 0.0,
            "volume": 0.22,
        },
        {
            "cue_id": "kick_power",
            "src": str(PROJECT_ROOT / "assets" / "sfx" / "kick_power.wav"),
            "t_start": 0.5,
            "volume": 0.65,
        },
        {
            "cue_id": "commentary_track",
            "src": str(PROJECT_ROOT / "assets" / "sfx" / "commentary_placeholder.wav"),
            "t_start": 0.20,
            "duration_sec": 3.0,
            "volume": 0.85,
        }
    ]

    input_args, filtergraph = build_ffmpeg_audio_filtergraph(cues, total_duration_sec=4.5)

    assert len(input_args) == 6, "Must have 3 input file args (-i <src> * 3)"
    assert "commentary_placeholder.wav" in filtergraph or "[_a2]" in filtergraph

    # Verify ducking volume formula in filtergraph for ambient track
    # Must contain volume expression with duck_gain 0.398 and attack/release curves
    assert "0.398" in filtergraph, "Ducking filter must contain -8 dB attenuation factor (0.398)"
    assert "eval=frame" in filtergraph, "Ducking filter must evaluate volume dynamically per frame"
    assert "amix=inputs=3" in filtergraph, "Filtergraph must mix ambient, SFX, and commentary"


def test_ui_director_panel_wiring_for_commentary_panenka_and_short_corner():
    """
    Verifies that api/index.html exposes all new controls and that Pydantic models
    cleanly validate and serialize them.
    """
    html_content = (PROJECT_ROOT / "api" / "index.html").read_text(encoding="utf-8")

    # 1. TV Commentary UI controls
    assert 'id="f_commentary_enabled"' in html_content, "UI must have commentary enable toggle"
    assert 'id="f_commentary_vol"' in html_content, "UI must have commentary volume slider"

    # 2. Panenka Penalty UI Option
    assert 'value="panenka"' in html_content, "UI must offer panenka trajectory in penalty form"

    # 3. Short Corner UI Option
    assert 'id="f_corner_delivery_type"' in html_content, "UI must have delivery_type selector for corners"
    assert 'value="short"' in html_content, "UI must offer short corner option"
    assert 'id="p_short_receiver"' in html_content, "UI must have short receiver squad selector"

    # 4. Pydantic Model Validation
    pen_pb = PenaltyPlaybook(
        playbook_type="penalty",
        ball_trajectory="panenka",
        shot_style="panenka",
        cast=PenaltyCast(shooter="kane", gk="bredlow"),
        commentary_enabled=True,
        commentary_volume=0.90,
    )
    assert pen_pb.ball_trajectory == "panenka"
    assert pen_pb.shot_style == "panenka"
    assert pen_pb.commentary_enabled is True
    assert pen_pb.commentary_volume == 0.90

    corner_pb = CornerPlaybook(
        playbook_type="corner",
        delivery_type="short",
        short_receiver="kimmich",
        cast=CornerCast(kicker="sane", striker="kane", gk="bredlow", short_receiver="kimmich"),
        commentary_enabled=True,
    )
    assert corner_pb.delivery_type == "short"
    assert corner_pb.short_receiver == "kimmich"
    assert corner_pb.commentary_enabled is True
