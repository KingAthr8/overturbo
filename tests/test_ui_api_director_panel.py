import json
import subprocess
import sys
from pathlib import Path
import pytest

from api.main import get_action_library_audit, batch_prerender
from pipeline.core.pitch import Pitch
from pipeline.playbook_models import (
    FreekickPlaybook, FreekickCast,
    OpenPlayPlaybook, OpenPlayCast, PlayStep, PlayerTrack, PlayerAction,
    PenaltyPlaybook, PenaltyCast,
    AudioConfig
)
from pipeline.resolvers.freekick_timeline import build_freekick_timeline
from pipeline.resolvers.open_play_resolver import build_open_play_timeline
from pipeline.resolvers.open_play_steps import convert_player_tracks_to_steps


@pytest.fixture
def pitch_and_bg():
    base_dir = Path(__file__).resolve().parent.parent
    anchors_path = base_dir / "config" / "pitch_anchors.json"
    with open(anchors_path, "r", encoding="utf-8") as f:
        pa = json.load(f)

    pitch_front = Pitch({
        "view_id": "front_view",
        "original_view_id": "front_view",
        "anchors": pa["front_view"]["anchors"],
        "canvas": pa["front_view"]["canvas"],
        "goal_side": "home"
    })
    bg_ctx_front = {
        "view_id": "front_view",
        "canvas": pa["front_view"]["canvas"],
        "anchors": pa["front_view"]["anchors"],
        "goal_side": "home",
        "pitch": pitch_front,
        "paths_cfg": {"project_root": str(base_dir)}
    }
    return pitch_front, bg_ctx_front


# ==============================================================================
# 1. API AUDIT ENDPOINT TESTS
# ==============================================================================

@pytest.mark.slow
@pytest.mark.anyio
async def test_api_action_library_audit_single_player():
    """Testet GET /api/v1/action_library/audit für einen einzelnen Spieler."""
    data = get_action_library_audit(player_id="fullkrug", club_id="werder_bremen")
    assert data["player_id"] == "fullkrug"
    assert data["role"] == "outfield"
    assert "summary" in data
    assert "ready_actions" in data
    assert "missing_actions" in data
    assert "stale_actions" in data
    all_audit_actions = set(data["ready_actions"]) | set(data["missing_actions"]) | set(data["stale_actions"])
    assert "volley_l" in all_audit_actions and "volley_r" in all_audit_actions
    assert "completion_percentage" in data["summary"]
    assert "status" in data["summary"]


@pytest.mark.slow
@pytest.mark.anyio
async def test_api_action_library_audit_club_squad():
    """Testet GET /api/v1/action_library/audit für den gesamten Kader eines Vereins."""
    data = get_action_library_audit(club_id="werder_bremen", kit_type="home")
    assert data["club_id"] == "werder_bremen"
    assert "summary" in data
    assert "players" in data
    summary = data["summary"]
    assert summary["total_players"] > 0
    assert "completion_percentage" in summary
    assert summary["status"] in ("ready", "partial", "missing")


# ==============================================================================
# 2. FREEKICK LAYOFF (C3) MODEL & RESOLVER WIRING
# ==============================================================================

def test_freekick_layoff_custom_offsets_and_audio_settings(pitch_and_bg):
    """Prüft, ob custom layoff_offset_x/y und audio_settings sauber übernommen werden."""
    pitch, bg_ctx = pitch_and_bg

    pb_data = {
        "playbook_type": "freekick",
        "delivery_type": "layoff",
        "layoff_offset_x": 70.0,
        "layoff_offset_y": -25.0,
        "audio": {
            "enabled": True,
            "ambient_volume": 0.35,
            "sfx_volume": 0.90,
            "is_muted": False
        },
        "cast": FreekickCast(
            shooter="fullkrug",
            passer="bittencourt",
            gk="bredlow",
            wall=["chabot", "karazor"]
        ),
        "click_x": 1280.0,
        "click_y": 895.0,
        "view": "front_view"
    }
    pb = FreekickPlaybook(**pb_data)
    tl = build_freekick_timeline(pb, pitch, "front_view", bg_ctx)

    assert "audio_settings" in tl
    assert tl["audio_settings"]["enabled"] is True
    assert tl["audio_settings"]["ambient_volume"] == 0.35
    assert tl["audio_settings"]["sfx_volume"] == 0.90

    # Passer entity existiert und führt layoff pass_r aus
    passer_ent = next((e for e in tl["entities"] if e["player_id"] == "bittencourt"), None)
    assert passer_ent is not None, "Passer entity bittencourt must exist in layoff timeline"
    passer_acts = [a["action_id"] for a in passer_ent["actions"]]
    assert any("pass" in a for a in passer_acts)


# ==============================================================================
# 3. OPEN PLAY TACKLE (C1) VICTIM BEHAVIOR: GROUND FREEZE VS GET UP
# ==============================================================================

def test_open_play_tackle_victim_ground_freeze_vs_get_up(pitch_and_bg):
    """
    Prüft die beiden Pfade von victim_behavior im UI / Resolver:
    - ground_freeze: Verlierer friert am Boden ein (freeze: True, frame 49, keine Bridge)
    - get_up: Verlierer steht auf (idle wird angehängt -> bind_ground_to_idle)
    """
    pitch, bg_ctx = pitch_and_bg

    # Fall 1: Ground Freeze (Standard)
    pb_freeze = OpenPlayPlaybook(
        playbook_type="open_play",
        view="front_view",
        cast=OpenPlayCast(striker="fullkrug", defender="chabot", gk="bredlow"),
        steps=[
            PlayStep(
                step_type="tackle",
                actor="chabot",
                secondary_actor="fullkrug",
                victim_behavior="ground_freeze",
                target_pos={"x": 1280.0, "y": 900.0}
            ),
            PlayStep(
                step_type="carry",
                actor="chabot",
                target_pos={"x": 1380.0, "y": 900.0}
            )
        ]
    )
    tl_freeze = build_open_play_timeline(pb_freeze, pitch, "front_view", bg_ctx)
    str_ent_freeze = next(e for e in tl_freeze["entities"] if e["player_id"] == "fullkrug")
    last_act_freeze = str_ent_freeze["actions"][-1]
    assert last_act_freeze["action_id"] == "get_tackled"
    assert last_act_freeze.get("freeze") is True
    assert last_act_freeze.get("start_frame") == 49
    # Keine unpassende Bridge nach Ground Freeze
    assert not any(a["action_id"] == "bind_ground_to_idle" for a in str_ent_freeze["actions"])

    # Fall 2: Get Up (Steht auf & spielt weiter)
    pb_get_up = OpenPlayPlaybook(
        playbook_type="open_play",
        view="front_view",
        cast=OpenPlayCast(striker="fullkrug", defender="chabot", gk="bredlow"),
        steps=[
            PlayStep(
                step_type="tackle",
                actor="chabot",
                secondary_actor="fullkrug",
                victim_behavior="get_up",
                target_pos={"x": 1280.0, "y": 900.0}
            ),
            PlayStep(
                step_type="carry",
                actor="chabot",
                target_pos={"x": 1380.0, "y": 900.0}
            )
        ]
    )
    tl_get_up = build_open_play_timeline(pb_get_up, pitch, "front_view", bg_ctx)
    str_ent_get_up = next(e for e in tl_get_up["entities"] if e["player_id"] == "fullkrug")
    act_ids_get_up = [a["action_id"] for a in str_ent_get_up["actions"]]

    assert "get_tackled" in act_ids_get_up
    assert "bind_ground_to_idle" in act_ids_get_up, f"Expected bind_ground_to_idle bridge, got: {act_ids_get_up}"
    assert "idle" in act_ids_get_up


def test_player_tracks_conversion_preserves_tackle_victim_behavior(pitch_and_bg):
    """Prüft, dass convert_player_tracks_to_steps das victim_behavior der PlayerAction übernimmt."""
    pitch, _ = pitch_and_bg
    tracks = {
        "p_def": PlayerTrack(
            player_id="chabot",
            role="defender",
            spawn_pos={"x": 1200.0, "y": 900.0},
            actions=[
                PlayerAction(
                    action_type="tackle",
                    secondary_actor="p_atk",
                    victim_behavior="get_up",
                    target_pos={"x": 1240.0, "y": 900.0}
                )
            ]
        ),
        "p_atk": PlayerTrack(
            player_id="fullkrug",
            role="striker",
            spawn_pos={"x": 1240.0, "y": 900.0},
            actions=[]
        )
    }
    steps = convert_player_tracks_to_steps(tracks, pitch)
    assert len(steps) >= 1
    tackle_step = steps[0]
    assert tackle_step.step_type == "tackle"
    assert tackle_step.victim_behavior == "get_up"


# ==============================================================================
# 4. AUDIO-SFX SETTINGS PASS-THROUGH AND VOLUME MODIFIERS
# ==============================================================================

def test_timeline_to_composite_audio_settings_and_mute(pitch_and_bg, tmp_path):
    """Prüft Muting und Lautstärkemodulation in timeline_to_composite via CLI."""
    pitch, bg_ctx = pitch_and_bg
    project_root = Path(__file__).resolve().parent.parent

    # Erzeuge eine Basis-Timeline über Freekick
    pb_base = FreekickPlaybook(
        playbook_type="freekick",
        delivery_type="direct_shot",
        cast=FreekickCast(shooter="fullkrug", gk="bredlow", wall=["chabot"]),
        click_x=1280.0,
        click_y=895.0,
        view="front_view"
    )
    tl = build_freekick_timeline(pb_base, pitch, "front_view", bg_ctx)

    # Fall A: Audio aktiviert
    tl_active = dict(tl)
    tl_active["audio_settings"] = {
        "enabled": True,
        "ambient_volume": 0.22,
        "sfx_volume": 0.80,
        "is_muted": False
    }
    tl_path_a = tmp_path / "tl_active.json"
    tl_path_a.write_text(json.dumps(tl_active, indent=2), encoding="utf-8")
    comp_out_a = tmp_path / "comp_active.json"

    res_a = subprocess.run([
        sys.executable,
        str(project_root / "engine" / "pipeline" / "timeline_to_composite.py"),
        "--timeline", str(tl_path_a),
        "--paths", str(project_root / "config" / "paths_config.json"),
        "--comp_out", str(comp_out_a)
    ], capture_output=True, text=True)
    assert res_a.returncode == 0, f"timeline_to_composite failed: {res_a.stderr}"

    job_a = json.loads(comp_out_a.read_text(encoding="utf-8"))
    assert "audio" in job_a
    assert len(job_a["audio"]) > 0

    # Fall B: Mute aktiv
    tl_muted = dict(tl)
    tl_muted["audio_settings"] = {
        "enabled": True,
        "ambient_volume": 0.22,
        "sfx_volume": 0.80,
        "is_muted": True
    }
    tl_path_b = tmp_path / "tl_muted.json"
    tl_path_b.write_text(json.dumps(tl_muted, indent=2), encoding="utf-8")
    comp_out_b = tmp_path / "comp_muted.json"

    res_b = subprocess.run([
        sys.executable,
        str(project_root / "engine" / "pipeline" / "timeline_to_composite.py"),
        "--timeline", str(tl_path_b),
        "--paths", str(project_root / "config" / "paths_config.json"),
        "--comp_out", str(comp_out_b)
    ], capture_output=True, text=True)
    assert res_b.returncode == 0, f"timeline_to_composite failed: {res_b.stderr}"

    job_b = json.loads(comp_out_b.read_text(encoding="utf-8"))
    assert "audio" not in job_b or len(job_b.get("audio", [])) == 0

    # Fall C: Audio komplett deaktiviert
    tl_disabled = dict(tl)
    tl_disabled["audio_settings"] = {
        "enabled": False
    }
    tl_path_c = tmp_path / "tl_disabled.json"
    tl_path_c.write_text(json.dumps(tl_disabled, indent=2), encoding="utf-8")
    comp_out_c = tmp_path / "comp_disabled.json"

    res_c = subprocess.run([
        sys.executable,
        str(project_root / "engine" / "pipeline" / "timeline_to_composite.py"),
        "--timeline", str(tl_path_c),
        "--paths", str(project_root / "config" / "paths_config.json"),
        "--comp_out", str(comp_out_c)
    ], capture_output=True, text=True)
    assert res_c.returncode == 0, f"timeline_to_composite failed: {res_c.stderr}"

    job_c = json.loads(comp_out_c.read_text(encoding="utf-8"))
    assert "audio" not in job_c or len(job_c.get("audio", [])) == 0


# ==============================================================================
# 5. SQUAD AUDIT & PRERENDER ROLE SEPARATION TESTS
# ==============================================================================

@pytest.mark.slow
@pytest.mark.anyio
async def test_api_action_library_audit_werder_bremen_and_stuttgart_totals():
    """
    Verifiziert, dass der Audit Werder Bremen mit 35 Spielern (30 Outfield * 37 + 5 GK * 20 = 1210 Actions)
    und VfB Stuttgart mit 36 Spielern (31 Outfield * 37 + 5 GK * 20 = 1247 Actions) exakt berechnet.
    """
    # 1. Werder Bremen: 31 Outfield (inkl. ghost_player) * 41 + 5 GK * 20 = 1371 Actions
    audit_wb = get_action_library_audit(club_id="werder_bremen", kit_type="away")
    summary_wb = audit_wb["summary"]
    assert summary_wb["total_players"] == 36, f"Expected 36 players, got {summary_wb['total_players']}"
    assert summary_wb["total_required_actions"] == 1371, f"Expected 1371 actions, got {summary_wb['total_required_actions']}"

    # Zähle Rollen
    wb_outfield = [p for p in audit_wb["players"] if p.get("role") == "outfield"]
    wb_gk = [p for p in audit_wb["players"] if p.get("role") == "gk"]
    assert len(wb_outfield) == 31
    assert len(wb_gk) == 5
    for g in wb_gk:
        assert g["total_actions"] == 20
    for p in wb_outfield:
        assert p["total_actions"] == 41

    # 2. VfB Stuttgart: 32 Outfield (inkl. ghost_player) * 41 + 5 GK * 20 = 1412 Actions
    audit_vfb = get_action_library_audit(club_id="vfb_stuttgart", kit_type="away")
    summary_vfb = audit_vfb["summary"]
    assert summary_vfb["total_players"] == 37, f"Expected 37 players, got {summary_vfb['total_players']}"
    assert summary_vfb["total_required_actions"] == 1412, f"Expected 1412 actions, got {summary_vfb['total_required_actions']}"

    vfb_outfield = [p for p in audit_vfb["players"] if p.get("role") == "outfield"]
    vfb_gk = [p for p in audit_vfb["players"] if p.get("role") == "gk"]
    assert len(vfb_outfield) == 32
    assert len(vfb_gk) == 5
    for g in vfb_gk:
        assert g["total_actions"] == 20
    for p in vfb_outfield:
        assert p["total_actions"] == 41


@pytest.mark.anyio
async def test_api_batch_prerender_strict_role_separation():
    """
    Prüft, dass POST /api/v1/prerender bei gemischten Spieler-Auswahlen (Feldspieler + Torwart)
    mit einem Sammel-Array (z. B. alle 56 Actions) strikt rollenbasiert filtert:
    Feldspieler erhalten nur 37 Actions, Torhüter nur 19 Actions.
    """
    from starlette.background import BackgroundTasks
    from pipeline.core.action_library import get_actions_for_role

    bg = BackgroundTasks()
    outfield_acts = get_actions_for_role("outfield")
    gk_acts = get_actions_for_role("gk")
    all_60_actions = list(set(outfield_acts + gk_acts))
    assert len(all_60_actions) == 60

    req = {
        "player_ids": ["topp", "hein"],
        "action_ids": all_60_actions,
        "views": ["CAM_front", "CAM_back"],
        "club_id": "werder_bremen",
        "kit_type": "away"
    }

    res = await batch_prerender(req, bg)
    assert res["status"] == "processing"
    assert "player_jobs" in res
    assert "total_actions" in res
    assert res["total_actions"] == 61  # 41 for outfield + 20 for gk (fast_run shared)

    topp_jobs = res["player_jobs"]["topp"]
    hein_jobs = res["player_jobs"]["hein"]

    assert len(topp_jobs) == 41
    assert len(hein_jobs) == 20

    # Verifiziere: Kein Feldspieler hat GK-spezifische Actions
    for act in topp_jobs:
        assert act in outfield_acts
        assert not act.startswith("gk_")
        assert not act.startswith("bind_gk_")
        assert not act.startswith("roll_to_sit_")

    # Verifiziere: Kein Torhüter hat Feldspieler-spezifische Torschüsse/Tackles
    for act in hein_jobs:
        assert act in gk_acts
        assert not act.startswith("powershot_")
        assert not act.startswith("free_kick_")
        assert not act.startswith("chip_")
        assert not act.startswith("scissor_kick_")
        assert act != "slide_tackle"
        assert act != "header"


@pytest.mark.anyio
async def test_api_batch_prerender_delta_mode():
    """
    Prüft, dass bei delta=True nur die tatsächlich fehlenden / veralteten Actions
    für jeden Spieler individuell gerendert werden.
    """
    from starlette.background import BackgroundTasks

    bg = BackgroundTasks()
    req = {
        "player_ids": ["topp", "hein"],
        "views": ["CAM_front"],
        "club_id": "werder_bremen",
        "kit_type": "home",
        "delta": True
    }

    res = await batch_prerender(req, bg)
    assert "player_jobs" in res
    assert "total_actions" in res
    # Delta-Modus plant nur noch wirklich fehlende Actions (0 wenn bereits lokal gecacht)
    assert 0 <= len(res["player_jobs"]["topp"]) <= 41
    assert 0 <= len(res["player_jobs"]["hein"]) <= 20
    assert res["total_actions"] == len(res["player_jobs"]["topp"]) + len(res["player_jobs"]["hein"])


def test_ui_html_role_badges_and_filter_buttons():
    """
    Prüft, dass api/index.html die Schnellauswahl-Buttons, die Rollen-Badges
    und die rollenangepasste Delta-Bestätigungsmeldung enthält.
    """
    base_dir = Path(__file__).resolve().parent.parent
    index_html = (base_dir / "api" / "index.html").read_text(encoding="utf-8")

    # Quick-Select Buttons
    assert "filterPrePlayers('starting11')" in index_html
    assert "filterPrePlayers('all')" in index_html
    assert "filterPrePlayers('outfield')" in index_html
    assert "filterPrePlayers('gk')" in index_html
    assert "filterPrePlayers('none')" in index_html

    # Button Beschriftungen
    assert "Startelf (11 Spieler)" in index_html
    assert "Alle auswählen" in index_html
    assert "Nur Feldspieler (Outfield)" in index_html
    assert "Nur Torhüter (GK)" in index_html

    # Rollen-Tags und Icons in der Spieler-Liste
    assert "Outfield - 41 Actions" in index_html
    assert "GK - 20 Actions" in index_html

    # Delta Bestätigungs-Popup
    assert "Feldspieler (${outfieldCount}): je max. 41 Actions" in index_html
    assert "Torhüter (${gkCount}): je max. 20 Actions" in index_html
    assert "Gesamt zu rendernde Spieler-Action-Pakete: ${totalPackages}" in index_html
    assert "delta: true" in index_html


@pytest.mark.anyio
async def test_api_clubs_endpoint_returns_all_goalkeepers():
    """
    Verifiziert, dass der GET /api/v1/clubs Endpunkt alle im System vorhandenen
    Torhüter eines Vereins (z. B. 5 bei Werder Bremen) im Roster bereitstellt,
    damit diese in den UI-Dropdowns und im Pre-Render-Setup vollständig wählbar sind.
    """
    from api.main import get_clubs

    data = await get_clubs()
    assert "clubs" in data
    wb = data["clubs"].get("werder_bremen")
    assert wb is not None

    gks = wb["roster"]["goalkeepers"]
    assert len(gks) >= 5, f"Expected at least 5 goalkeepers for Werder Bremen, found {len(gks)}: {gks}"
    for expected_gk in ["hein", "schlager", "kolke", "smarkalev", "hoecker"]:
        assert expected_gk in gks, f"Missing goalkeeper {expected_gk} in Werder Bremen roster"

    # VfB Stuttgart
    vfb = data["clubs"].get("vfb_stuttgart")
    assert vfb is not None
    vfb_gks = vfb["roster"]["goalkeepers"]
    assert "bredlow" in vfb_gks
    assert "seimen" in vfb_gks


def test_ui_freekick_cross_target_wiring():
    """
    Verifiziert, dass in api/index.html:
    1. getActiveTargetElement() existiert und im Freekick Cross-Modus 'f_cross_target' anspricht.
    2. f_cross_target onchange drawMarker aufruft.
    3. checkGoalAnchorClick und drawAnchorDots getActiveTargetElement verwenden.
    """
    with open("api/index.html", encoding="utf-8") as f:
        html = f.read()

    assert "function getActiveTargetElement()" in html
    assert "f_cross_target" in html
    assert 'id="f_cross_target" onchange="updateJsonPreview(); if(typeof drawMarker===\'function\'' in html
    assert "targetEl = (typeof getActiveTargetElement === 'function') ? getActiveTargetElement() : document.getElementById('f_target');" in html
    assert "const crossTargetEl = document.getElementById('f_cross_target');" in html


def test_ui_freekick_layoff_direction_wiring():
    """
    Verifiziert, dass in api/index.html:
    1. f_layoff_direction Dropdown vorhanden ist (right/left).
    2. onFreekickLayoffDirectionChange existiert und den Canvas aktualisiert.
    3. payload.layoff_direction übermittelt wird.
    """
    with open("api/index.html", encoding="utf-8") as f:
        html = f.read()

    assert 'id="f_layoff_direction"' in html
    assert 'function onFreekickLayoffDirectionChange()' in html
    assert 'payload.layoff_direction =' in html


def test_timeline_reader_unpack_and_full_ui_hydration():
    """Verify pasting a *_batch_timeline.json (with nested playbook) hydrates
    teams, ball_spawn, player_tracks (posch, koenigsdoerffer, eggestein) and defense_behavior_model."""
    import os
    import subprocess

    node_exe = r"C:\Users\7uukkii\AppData\Local\Programs\Microsoft VS Code\Code.exe"
    env = dict(os.environ, ELECTRON_RUN_AS_NODE="1")
    html = Path("api/index.html").read_text(encoding="utf-8")
    start_marker = "    const DIRECTOR_STORAGE_KEY = 'overturbo_last_director_state_v1';"
    end_marker = "    window.addEventListener('load',"
    i0 = html.index(start_marker)
    i1 = html.index(end_marker, i0)
    snippet = html[i0:i1]

    js_test = f"""
const assert = require('assert');
const elements = {{}};
function mk(val='') {{ return {{ value: val, checked: false, textContent: '', dataset: {{}} }}; }}
for (const id of [
  'global_home_team','global_away_team','f_home_kit','f_away_kit','f_home_gk_kit','f_away_gk_kit','f_goal_side','playbookType',
  'c_view','c_aspect','f_defense_behavior_model','f_defense_line_offset_m',
  'f_commentary_note','f_commentary_energy','mc_home_team','mc_away_team','mc_time','mc_home_score','mc_away_score',
  'f_celebration_closeup','timelineReaderInput','timelineReaderStatus',
  'p_striker','p_passer','p_defender','p_gk'
]) elements[id] = mk();
elements.global_home_team.value = 'bayern_muenchen';
elements.global_away_team.value = 'werder_bremen';
elements.mc_home_team.value = 'FCB';
elements.mc_away_team.value = 'SVW';
elements.p_striker.value = 'diaz';
elements.p_passer.value = 'bischof';
elements.p_gk.value = 'flekken';
const window = {{}};
const document = {{ getElementById: (id) => elements[id] || null }};
let ballSpawn = null;
let playerTracks = {{}};
let activePlayerTrackId = null;
let synced = 0;
function syncPlayerTracksToSteps() {{ synced++; }}
function renderPlayerTracksUI() {{}}
function drawOpenPlayRoute() {{}}
function updateJsonPreview() {{}}
{snippet}

const batchTimeline = {{
  entities: [{{ entity_id: 'player_posch' }}],
  props: [{{ prop_entity_id: 'ball' }}],
  render: {{ out_name: 'sm_19735086_g28', match_context: {{ home_team: 'mainz_05', away_team: 'sc_freiburg' }} }},
  playbook: {{
    playbook_type: 'open_play',
    home_team: 'mainz_05',
    away_team: 'sc_freiburg',
    attacking_team: 'mainz_05',
    defending_team: 'sc_freiburg',
    home_kit: 'home',
    away_kit: 'away',
    defense_behavior_model: 'compact_back4',
    defense_line_offset_m: -2,
    commentary_note: 'Ballverlust von Eggestein',
    commentary_energy: 'hype',
    cast: {{ striker: 'koenigsdoerffer', passer: 'posch', gk: 'atubolu' }},
    ball_spawn: {{ actor_id: 'eggestein' }},
    player_tracks: {{
      p1: {{ player_id: 'posch', spawn_pos: {{ x: 522, y: 1116 }}, actions: [] }},
      p2: {{ player_id: 'koenigsdoerffer', spawn_pos: {{ x: 698, y: 859 }}, actions: [] }},
      p3: {{ player_id: 'eggestein', team_role: 'defense', spawn_pos: {{ x: 555, y: 1073 }}, actions: [] }}
    }},
    steps: [{{ step_type: 'tackle' }}, {{ step_type: 'finish' }}]
  }}
}};

elements.timelineReaderInput.value = JSON.stringify(batchTimeline);
loadFromTimelineReader();
assert.strictEqual(elements.global_home_team.value, 'mainz_05');
assert.strictEqual(elements.global_away_team.value, 'sc_freiburg');
assert.strictEqual(elements.mc_home_team.value, 'mainz_05');
assert.strictEqual(elements.mc_away_team.value, 'sc_freiburg');
assert.strictEqual(window._hydratedTeamRoles.atkId, 'mainz_05');
assert.strictEqual(window._hydratedTeamRoles.defId, 'sc_freiburg');
assert.strictEqual(elements.f_defense_behavior_model.value, 'compact_back4');
assert.strictEqual(elements.f_commentary_note.value, 'Ballverlust von Eggestein');
assert.strictEqual(ballSpawn.actor_id, 'eggestein');
assert.deepStrictEqual(Object.keys(playerTracks).sort(), ['p1', 'p2', 'p3']);
assert.strictEqual(playerTracks.p1.player_id, 'posch');
assert.strictEqual(playerTracks.p2.player_id, 'koenigsdoerffer');
assert.strictEqual(playerTracks.p3.player_id, 'eggestein');
assert.strictEqual(elements.p_striker.value, 'koenigsdoerffer');
assert.strictEqual(elements.p_passer.value, 'posch');
assert.strictEqual(elements.p_gk.value, 'atubolu');
assert(synced >= 1);
assert(elements.timelineReaderStatus.textContent.includes('mainz_05 vs. sc_freiburg'));
"""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(js_test)
        tmp_js = tf.name
    try:
        res = subprocess.run([node_exe, tmp_js], capture_output=True, text=True, env=env)
    finally:
        Path(tmp_js).unlink(missing_ok=True)
    assert res.returncode == 0, f"JS hydration test failed: {res.stderr}"
    assert 'id="btn_audio_mute"' not in html


def test_overwrite_existing_prevents_duplicates_and_atomic_replace(tmp_path):
    from api.main import resolve_output_stem, atomic_replace_file

    existing = tmp_path / "goal_demo.mp4"
    existing.write_bytes(b"old-video")

    # Without overwrite_existing -> appends _2
    assert resolve_output_stem("goal_demo", tmp_path, overwrite_existing=False) == "goal_demo_2"
    # With overwrite_existing -> keeps exact stem and strips trailing _2/_3 suffix
    assert resolve_output_stem("goal_demo", tmp_path, overwrite_existing=True) == "goal_demo"
    assert resolve_output_stem("goal_demo_3", tmp_path, overwrite_existing=True) == "goal_demo"

    tmp_new = tmp_path / ".goal_demo.tmp"
    tmp_new.write_bytes(b"new-video-atomic")
    atomic_replace_file(tmp_new, existing)
    assert not tmp_new.exists()
    assert existing.read_bytes() == b"new-video-atomic"


@pytest.mark.anyio
async def test_api_timeline_apply_validates_and_saves_atomically():
    from fastapi import HTTPException
    from starlette.background import BackgroundTasks
    from api.main import TimelineApplyRequest, apply_edited_timeline

    # 1. Invalid timeline (missing entities/props/render) -> HTTPException(400)
    with pytest.raises(HTTPException) as exc_info:
        await apply_edited_timeline(
            TimelineApplyRequest(timeline={"foo": "bar"}, render_now=False),
            BackgroundTasks(),
        )
    assert exc_info.value.status_code == 400

    # 2. Valid timeline -> atomically saved without queueing render
    valid_tl = {
        "entities": [{"entity_id": "player_posch", "player_id": "posch", "actions": []}],
        "props": [{"prop_entity_id": "ball"}],
        "render": {"out_name": "unit_test_direct_apply_3", "fps": 30, "duration_sec": 5.0},
    }
    body = await apply_edited_timeline(
        TimelineApplyRequest(timeline=valid_tl, overwrite_existing=True, render_now=False),
        BackgroundTasks(),
    )
    assert body["status"] == "applied"
    assert body["out_name"] == "unit_test_direct_apply"
    assert body["render_queued"] is False
    saved = Path(body["timeline_path"])
    assert saved.exists()
    saved_data = json.loads(saved.read_text(encoding="utf-8"))
    assert saved_data["out_name"] == "unit_test_direct_apply"
    saved.unlink(missing_ok=True)


def test_ui_timeline_reader_world_ssot_and_goal_review_bg_sync():
    """Verifies goal_review BG parity with backend and view-independent world-meter SSOT on timeline load."""
    import os
    import re
    import tempfile
    from config.path_resolver import load_paths_config
    from pipeline.core.background import resolve_background

    base_dir = Path(__file__).resolve().parent.parent
    html = (base_dir / "api" / "index.html").read_text(encoding="utf-8")

    # 1. goal_review BG in UI matches backend resolve_background()
    paths_cfg = load_paths_config(base_dir / "config" / "paths_config.json")
    gr_bg = resolve_background({"view_id": "goal_review", "original_view_id": "goal_review", "goal_side": "home"}, paths_cfg)
    assert str(gr_bg["bg_src"]).replace("\\", "/").endswith("assets/backgrounds/goal_review/pitch.png")
    assert "else if (newView === 'goal_review')" in html
    assert "/assets/backgrounds/goal_review/pitch.png" in html
    assert "/assets/backgrounds/goal_review/net.png" in html
    assert "/assets/backgrounds/goal_review/goal_post.png" in html

    # 2. loadFromTimelineReader / hydrateDirectorFromPlaybook normalize via JSON source_view
    assert "resolvePlaybookSourceViewSide" in html
    assert "normalizePlaybookPositionsToWorldSSOT" in html

    # 3. Execute actual extracted JS functions via Node to verify view-independent (goal_dist_m, lateral_m) SSOT
    def _extract_js_fn(src: str, name: str) -> str:
        m = re.search(rf"function\s+{re.escape(name)}\s*\(", src)
        assert m, f"Missing JS function {name}"
        idx = m.start()
        brace_start = src.index("{", m.end())
        depth = 0
        for pos in range(brace_start, len(src)):
            ch = src[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[idx : pos + 1]
        raise AssertionError(f"Unclosed JS function {name}")

    fn_names = [
        "logicalToGoalRelativeJS",
        "goalRelativeToLogicalJS",
        "_normalizeViewSidePairJS",
        "reprojectPosObjWithWorldSSOT",
        "resolvePlaybookSourceViewSide",
        "normalizePlaybookPositionsToWorldSSOT",
    ]
    extracted = "\n\n".join(_extract_js_fn(html, n) for n in fn_names)

    js_test = extracted + r"""
// Deterministic affine mock pitch projection per view for verifying world-coordinate invariance
function screenToLogicalPitch(x, y, viewId, goalSide) {
    if (viewId === 'front_view') return { lx: -52.5 + (y - 706) * 0.05, ly: (x - 1280) * 0.02 };
    if (viewId === 'goal_review') return { lx: -52.5 + (y - 639.5) * 0.03, ly: (x - 1276.8) * 0.012 };
    return { lx: (x - 1280) * 0.04, ly: (y - 870) * 0.05 };
}
function logicalToScreenPitch(lx, ly, viewId, goalSide) {
    if (viewId === 'front_view') return { x: 1280 + ly / 0.02, y: 706 + (lx + 52.5) / 0.05 };
    if (viewId === 'goal_review') return { x: 1276.8 + ly / 0.012, y: 639.5 + (lx + 52.5) / 0.03 };
    return { x: 1280 + lx / 0.04, y: 870 + ly / 0.05 };
}

const timelineJson = {
    render: { view_id: 'front_view', original_view_id: 'front_view', goal_side: 'home' },
    playbook: {
        playbook_type: 'open_play',
        view: 'front_view',
        ball_spawn: { x: 1180, y: 800 },
        player_tracks: {
            p1: {
                player_id: 'posch',
                spawn_pos: { x: 95, y: 718 },
                actions: [{ action_type: 'corner_kick', target_pos: { x: 1180, y: 800 } }],
            },
        },
        steps: [{ start_pos: { x: 95, y: 718 }, target_pos: { x: 1180, y: 800 } }],
    },
};

const srcPair = resolvePlaybookSourceViewSide(timelineJson);
const results = {};
for (const activeTab of ['front_view', 'side_view', 'goal_review']) {
    const pb = JSON.parse(JSON.stringify(timelineJson.playbook));
    normalizePlaybookPositionsToWorldSSOT(pb, srcPair.v, srcPair.s, activeTab, 'away');
    results[activeTab] = {
        ball: [pb.ball_spawn.goal_dist_m, pb.ball_spawn.lateral_m],
        spawn: [pb.player_tracks.p1.spawn_pos.goal_dist_m, pb.player_tracks.p1.spawn_pos.lateral_m],
        target: [pb.player_tracks.p1.actions[0].target_pos.goal_dist_m, pb.player_tracks.p1.actions[0].target_pos.lateral_m],
    };
}
// Also verify round-trip view switches front -> side -> goal_review -> front keep identical world coords
const pbRT = JSON.parse(JSON.stringify(timelineJson.playbook));
normalizePlaybookPositionsToWorldSSOT(pbRT, srcPair.v, srcPair.s, 'front_view', 'away');
const beforeRT = [pbRT.ball_spawn.goal_dist_m, pbRT.ball_spawn.lateral_m];
reprojectPosObjWithWorldSSOT(pbRT.ball_spawn, 'front_view', 'away', 'side_view', 'away');
reprojectPosObjWithWorldSSOT(pbRT.ball_spawn, 'side_view', 'away', 'goal_review', 'away');
reprojectPosObjWithWorldSSOT(pbRT.ball_spawn, 'goal_review', 'away', 'front_view', 'away');
const afterRT = [pbRT.ball_spawn.goal_dist_m, pbRT.ball_spawn.lateral_m];

console.log(JSON.stringify({ srcPair, results, beforeRT, afterRT }));
"""
    node_exe = Path(r"C:\Users\7uukkii\AppData\Local\Programs\Microsoft VS Code\Code.exe")
    env = {**os.environ, "ELECTRON_RUN_AS_NODE": "1"}
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(js_test)
        tmp_js = tf.name
    try:
        proc = subprocess.run([str(node_exe), tmp_js], env=env, capture_output=True, text=True, check=True)
    finally:
        Path(tmp_js).unlink(missing_ok=True)

    out = json.loads(proc.stdout.strip())
    assert out["srcPair"]["v"] == "front_view"
    assert out["results"]["front_view"] == out["results"]["side_view"] == out["results"]["goal_review"]
    assert out["beforeRT"] == out["afterRT"]


def test_ui_deadball_locks_ball_spawn_control():
    base_dir = Path(__file__).resolve().parent.parent
    html = (base_dir / "api" / "index.html").read_text(encoding="utf-8")
    assert "Automatisch durch Standard-Position (Eckfahne)" in html
    assert "Automatisch durch Standard-Position (Freistoßpunkt)" in html
    assert "Dead-Ball-SSOT aktiv" in html
    assert "_hasDeadBallStart" in html


def test_ui_physics_speed_budget_and_vector_clamp():
    """Executes extracted UI physics-budget helpers via Node to verify R_max = v_max * dt & direction-preserving clamp."""
    import math
    import os
    import re
    import tempfile

    base_dir = Path(__file__).resolve().parent.parent
    html = (base_dir / "api" / "index.html").read_text(encoding="utf-8")
    assert "drawPhysicsReachCircle" in html
    assert "Speed-Limit erreicht" in html

    def _extract_js_fn(src: str, name: str) -> str:
        m = re.search(rf"function\s+{re.escape(name)}\s*\(", src)
        assert m, f"Missing JS function {name}"
        idx = m.start()
        brace_start = src.index("{", m.end())
        depth = 0
        for pos in range(brace_start, len(src)):
            if src[pos] == "{":
                depth += 1
            elif src[pos] == "}":
                depth -= 1
                if depth == 0:
                    return src[idx : pos + 1]
        raise AssertionError(f"Unclosed JS function {name}")

    m_const = re.search(r"const\s+ROUTE_SPEED_MAX_MPS\s*=\s*\{[\s\S]*?\};", html)
    assert m_const, "Missing ROUTE_SPEED_MAX_MPS constant in api/index.html"

    js_script = "\n\n".join([
        m_const.group(0),
        _extract_js_fn(html, "getRouteMaxSpeedMps"),
        _extract_js_fn(html, "computePhysicsSpeedBudget"),
    ]) + r"""
const origin = { lx: -40.0, ly: 0.0 };
const inside = computePhysicsSpeedBudget(origin, { lx: -36.0, ly: 3.0 }, 1.0, 'fast_run'); // dist=5.0 <= 7.2
const outside = computePhysicsSpeedBudget(origin, { lx: -25.0, ly: 20.0 }, 1.0, 'fast_run'); // dist=25.0 > 7.2
const jogBudget = computePhysicsSpeedBudget(origin, { lx: -30.0, ly: 0.0 }, 1.5, 'jog'); // rMax = 7.2
const sprintBudget = computePhysicsSpeedBudget(origin, { lx: -20.0, ly: 0.0 }, 1.0, 'sprint'); // rMax = 8.5
const runupBudget = computePhysicsSpeedBudget(origin, { lx: -30.0, ly: 0.0 }, 1.0, 'run_up'); // rMax = 5.0
console.log(JSON.stringify({ inside, outside, jogBudget, sprintBudget, runupBudget }));
"""
    node_exe = Path(r"C:\Users\7uukkii\AppData\Local\Programs\Microsoft VS Code\Code.exe")
    env = {**os.environ, "ELECTRON_RUN_AS_NODE": "1"}
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(js_script)
        tmp_js = tf.name
    try:
        proc = subprocess.run([str(node_exe), tmp_js], env=env, capture_output=True, text=True, check=True)
    finally:
        Path(tmp_js).unlink(missing_ok=True)

    out = json.loads(proc.stdout.strip())
    assert out["inside"]["clamped"] is False
    assert abs(out["inside"]["rMaxM"] - 7.2) < 1e-3

    assert out["outside"]["clamped"] is True
    assert abs(out["outside"]["rMaxM"] - 7.2) < 1e-3
    cl_dx = out["outside"]["worldPos"]["lx"] - (-40.0)
    cl_dy = out["outside"]["worldPos"]["ly"] - 0.0
    assert abs(math.hypot(cl_dx, cl_dy) - 7.2) < 0.05
    # Verify exact direction preserved: dot product of unit vectors > 0.999
    raw_dx, raw_dy = 15.0, 20.0
    dot = (cl_dx * raw_dx + cl_dy * raw_dy) / (math.hypot(cl_dx, cl_dy) * math.hypot(raw_dx, raw_dy))
    assert dot > 0.999

    assert abs(out["jogBudget"]["rMaxM"] - 7.2) < 1e-3
    assert abs(out["sprintBudget"]["rMaxM"] - 8.5) < 1e-3
    assert abs(out["runupBudget"]["rMaxM"] - 5.0) < 1e-3


def test_ui_player_position_vs_ball_target_chaining():
    """Verifies [corner_kick(target=box), move(target=halfspace)] anchors action #2 on corner-flag spawn, NOT box ball target."""
    import os
    import re
    import tempfile

    base_dir = Path(__file__).resolve().parent.parent
    html = (base_dir / "api" / "index.html").read_text(encoding="utf-8")

    def _extract_js_fn(src: str, name: str) -> str:
        m = re.search(rf"function\s+{re.escape(name)}\s*\(", src)
        assert m, f"Missing JS function {name}"
        idx = m.start()
        brace_start = src.index("{", m.end())
        depth = 0
        for pos in range(brace_start, len(src)):
            if src[pos] == "{":
                depth += 1
            elif src[pos] == "}":
                depth -= 1
                if depth == 0:
                    return src[idx : pos + 1]
        raise AssertionError(f"Unclosed JS function {name}")

    js_script = "\n\n".join([
        _extract_js_fn(html, "doesActionMovePlayer"),
        _extract_js_fn(html, "resolveActiveAnchorPhysicsRef"),
    ]) + r"""
var playerTracks = {
    p1: {
        player_id: 'beste',
        spawn_pos: { x: 95, y: 718 },
        actions: [
            { action_type: 'corner_kick', target_pos: { x: 1180, y: 800 } },
            { action_type: 'move', target_pos: { x: 380, y: 860 }, duration: 1.5 },
            { action_type: 'flank', target_pos: { x: 1320, y: 790 } },
            { action_type: 'run', target_pos: { x: 500, y: 920 }, duration: 1.2 },
        ],
    },
};
const flags = {
    corner_kick: doesActionMovePlayer('corner_kick'),
    free_kick: doesActionMovePlayer('free_kick'),
    pass: doesActionMovePlayer('pass'),
    flank: doesActionMovePlayer('flank'),
    clearance: doesActionMovePlayer('clearance'),
    finish: doesActionMovePlayer('finish'),
    move: doesActionMovePlayer('move'),
    run: doesActionMovePlayer('run'),
    carry: doesActionMovePlayer('carry'),
};
const refAfterCorner = resolveActiveAnchorPhysicsRef('p1', 1, 'target');
const refAfterFlank = resolveActiveAnchorPhysicsRef('p1', 3, 'target');
console.log(JSON.stringify({ flags, refAfterCorner, refAfterFlank }));
"""
    node_exe = Path(r"C:\Users\7uukkii\AppData\Local\Programs\Microsoft VS Code\Code.exe")
    env = {**os.environ, "ELECTRON_RUN_AS_NODE": "1"}
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(js_script)
        tmp_js = tf.name
    try:
        proc = subprocess.run([str(node_exe), tmp_js], env=env, capture_output=True, text=True, check=True)
    finally:
        Path(tmp_js).unlink(missing_ok=True)

    out = json.loads(proc.stdout.strip())
    assert out["flags"]["corner_kick"] is False
    assert out["flags"]["free_kick"] is False
    assert out["flags"]["pass"] is False
    assert out["flags"]["flank"] is False
    assert out["flags"]["clearance"] is False
    assert out["flags"]["finish"] is False
    assert out["flags"]["move"] is True
    assert out["flags"]["run"] is True
    assert out["flags"]["carry"] is True
    # Action #2 ('move') after 'corner_kick' MUST anchor at corner-flag spawn (95, 718), NOT box ball target (1180, 800)!
    assert out["refAfterCorner"]["refPt"] == {"x": 95, "y": 718}
    # Action #4 ('run') after 'flank' MUST anchor at end of Action #2 'move' (380, 860), NOT flank target (1320, 790)!
    assert out["refAfterFlank"]["refPt"] == {"x": 380, "y": 860}


@pytest.mark.anyio
async def test_colab_export_prerender_and_ui_volley_wiring(tmp_path):
    """Prüft Pre-Render Colab-Export (Spieler + volley_l/volley_r) und Director-UI-Verdrahtung."""
    from api.main import export_playbook_to_colab

    res = await export_playbook_to_colab({
        "playbook_type": "prerender",
        "club_id": "bayer_leverkusen",
        "kit_type": "away",
        "player_ids": ["arthur"],
        "action_ids": ["volley_l", "volley_r"],
        "face_mode": "stylized",
        "_colab_input_dir": str(tmp_path),
    })
    assert res["status"] == "ok"
    assert res["mode"] == "prerender"
    assert res["exported_players"] == ["arthur"]
    assert res["exported_actions"] == ["volley_l", "volley_r"]

    p_written = json.loads((tmp_path / "arthur.json").read_text(encoding="utf-8"))
    assert p_written["player_id"] == "arthur"
    assert p_written["club_id"] == "bayer_leverkusen"
    assert p_written["kit_id"] == "away"

    for sub in ("action", "actions"):
        for aid in ("volley_l", "volley_r"):
            a_file = tmp_path / sub / f"{aid}.json"
            assert a_file.is_file(), f"Missing exported action JSON: {a_file}"
            a_data = json.loads(a_file.read_text(encoding="utf-8"))
            assert a_data["action_id"] == aid
            assert a_data["timing"]["frame_end"] == 32

    base_dir = Path(__file__).resolve().parent.parent
    html = (base_dir / "api" / "index.html").read_text(encoding="utf-8")
    assert "finishAct.finish_foot === 'left' ? 'volley_l' : 'volley_r'" in html
    assert "action_override: 'volley_r'" in html
    assert "playbook_type: 'prerender'" in html
    assert "Pre-Render Tools sind kein Playbook" not in html


def test_timeline_reader_resets_state_and_avoids_stale_open_play_defaults():
    """Verify loading a corner/deadball Playbook-JSON cleanly resets previous Open-Play state
    (tracks, actions, ballSpawn, active anchors/overlays, defense mode) and never injects
    stale doppelpass_flank (carry/pass/run/flank) defaults."""
    import os

    node_exe = r"C:\Users\7uukkii\AppData\Local\Programs\Microsoft VS Code\Code.exe"
    env = dict(os.environ, ELECTRON_RUN_AS_NODE="1")
    html = Path("api/index.html").read_text(encoding="utf-8")
    start_marker = "    const DIRECTOR_STORAGE_KEY = 'overturbo_last_director_state_v1';"
    end_marker = "    window.addEventListener('load',"
    i0 = html.index(start_marker)
    i1 = html.index(end_marker, i0)
    snippet = html[i0:i1]

    js_test = f"""
const assert = require('assert');
const elements = {{}};
function mk(val='') {{
  return {{ value: val, checked: false, textContent: '', dataset: {{}}, style: {{ display: 'block' }} }};
}}
for (const id of [
  'global_home_team','global_away_team','f_home_kit','f_away_kit','f_home_gk_kit','f_away_gk_kit','f_goal_side','playbookType',
  'c_view','c_aspect','f_defense_behavior_model','f_defense_line_offset_m',
  'f_commentary_note','f_commentary_energy','mc_home_team','mc_away_team','mc_time','mc_home_score','mc_away_score',
  'f_celebration_closeup','timelineReaderInput','timelineReaderStatus','op_sequencer_status',
  'op_player_tabs_container','op_active_track_card','op_sequencer_steps_list',
  'p_striker','p_passer','p_defender','p_gk','p_kicker','p_shooter',
  'f_side','f_corner_delivery_type','f_corner_short_action','f_delivery_type','f_outcome','f_target','f_finish_type'
]) elements[id] = mk();

let canvasCleared = 0;
elements.setupCanvas = {{
  width: 2560,
  height: 1440,
  getContext: () => ({{ clearRect: () => {{ canvasCleared++; }} }})
}};

let removedMarkers = 0;
const tplBtn = {{ classList: {{ removed: false, remove(c) {{ if (c === 'active') this.removed = true; }} }}, style: {{ borderColor: '#fff' }} }};
const defMarker = {{ remove() {{ removedMarkers++; }} }};
const window = {{ proDefenseMode: 'pro', proDefenseDirectives: [{{ id: 'def_1' }}], activePlaymakerPreset: 'doppelpass_flank' }};
const document = {{
  getElementById: (id) => elements[id] || null,
  querySelectorAll: (sel) => sel === '.btn-seq-tpl' ? [tplBtn] : (sel === '.pro-def-marker' ? [defMarker] : [])
}};

let openPlayMode = 'sequencer';
let playerTracks = {{}};
let activePlayerTrackId = null;
let sequencerSteps = [];
let activeSequencerAnchor = null;
let ballSpawn = null;
let ballSpawnDragPointerId = null;
let sequencerPreflightWarnings = [];
let cornerAnchors = {{ target: null, short_anchor: null, presetKey: null, shortPresetKey: null }};
let cornerAnchorStep = 0;
let cornerShortAnchorStep = 0;
let openPlayAnchors = {{ passer: null, start: null, cross: null, spin: null, shot: null, defender: null }};
let openPlayAnchorStep = 0;

let defaultTemplateInjected = 0;
function loadSequencerTemplate(name) {{
  if (name === 'doppelpass_flank') defaultTemplateInjected++;
}}
function renderForm(opts = {{}}) {{
  if (!opts || !opts.suppressDefaultTemplate) loadSequencerTemplate('doppelpass_flank');
}}
function switchOpenPlayMode(mode, opts = {{}}) {{
  openPlayMode = mode;
  if (mode === 'sequencer' && (!opts || !opts.suppressDefaultTemplate)) loadSequencerTemplate('doppelpass_flank');
}}
function syncPlayerTracksToSteps() {{
  sequencerSteps = Object.values(playerTracks).flatMap(tr => (tr.actions || []).map(a => ({{ step_type: a.action_type, actor: tr.player_id }})));
}}
function renderPlayerTracksUI() {{}}
function drawOpenPlayRoute() {{}}
function setupInteractiveCanvas() {{}}
function updateJsonPreview() {{}}

function seedDirtyOpenPlayState() {{
  elements.playbookType.value = 'open_play';
  playerTracks = {{
    p1: {{
      player_id: 'weiser',
      spawn_pos: {{ x: 700, y: 1100 }},
      actions: [
        {{ action_type: 'carry', target_pos: {{ x: 740, y: 940 }} }},
        {{ action_type: 'pass', target_actor: 'p2', target_pos: {{ x: 1050, y: 900 }} }},
        {{ action_type: 'run', target_pos: {{ x: 680, y: 730 }} }},
        {{ action_type: 'flank', target_actor: 'p2', target_pos: {{ x: 1180, y: 760 }} }}
      ]
    }},
    p2: {{
      player_id: 'ducksch',
      spawn_pos: {{ x: 1150, y: 1020 }},
      actions: [
        {{ action_type: 'run', target_pos: {{ x: 1050, y: 900 }} }},
        {{ action_type: 'pass', target_actor: 'p1', target_pos: {{ x: 680, y: 730 }} }},
        {{ action_type: 'run', target_pos: {{ x: 1180, y: 760 }} }},
        {{ action_type: 'finish', finish_type: 'volley' }}
      ]
    }}
  }};
  activePlayerTrackId = 'p2';
  sequencerSteps = [
    {{ step_type: 'carry' }}, {{ step_type: 'pass' }}, {{ step_type: 'run' }}, {{ step_type: 'flank' }}
  ];
  ballSpawn = {{ x: 700, y: 1100 }};
  ballSpawnDragPointerId = 7;
  activeSequencerAnchor = {{ trackId: 'p1', actionIndex: 2, pointType: 'target' }};
  sequencerPreflightWarnings = ['stale warning'];
  cornerAnchors = {{ target: {{ x: 1111, y: 777 }}, short_anchor: null, presetKey: 'near_post', shortPresetKey: null }};
  cornerAnchorStep = 1;
  openPlayAnchors = {{ passer: {{ x: 500, y: 900 }}, start: null, cross: null, spin: null, shot: null, defender: null }};
  openPlayAnchorStep = 2;
  window.proDefenseMode = 'pro';
  window.proDefenseDirectives = [{{ id: 'def_1' }}];
  window.activePlaymakerPreset = 'doppelpass_flank';
  elements.op_sequencer_status.style.display = 'block';
}}

{snippet}

// Case A: open_play Corner-Kick JSON (player_tracks with single corner_kick on p1, no ball_spawn)
seedDirtyOpenPlayState();
const resA = hydrateDirectorFromPlaybook({{
  playbook_type: 'open_play',
  home_team: 'heidenheim',
  away_team: 'werder_bremen',
  player_tracks: {{
    p1: {{
      player_id: 'beste',
      spawn_pos: {{ x: 95, y: 718 }},
      actions: [{{ action_type: 'corner_kick', corner_side: 'left', target_actor: 'p2', target_pos: {{ x: 1220, y: 790 }} }}]
    }},
    p2: {{
      player_id: 'kleindienst',
      spawn_pos: {{ x: 1220, y: 810 }},
      actions: [{{ action_type: 'finish', finish_type: 'header', outcome: 'goal' }}]
    }}
  }}
}});
assert.strictEqual(resA.ok, true);
assert.deepStrictEqual(playerTracks.p1.actions.map(a => a.action_type), ['corner_kick']);
assert.deepStrictEqual(playerTracks.p2.actions.map(a => a.action_type), ['finish']);
assert.strictEqual(activePlayerTrackId, 'p1');
assert.strictEqual(ballSpawn, null);
assert.strictEqual(ballSpawnDragPointerId, null);
assert.strictEqual(activeSequencerAnchor, null);
assert.strictEqual(sequencerPreflightWarnings.length, 0);
assert.strictEqual(cornerAnchors.target, null);
assert.strictEqual(openPlayAnchors.passer, null);
assert.strictEqual(window.proDefenseMode, 'auto');
assert.strictEqual(window.proDefenseDirectives.length, 0);
assert.strictEqual(window.activePlaymakerPreset, null);
assert.strictEqual(elements.op_sequencer_status.style.display, 'none');
assert.strictEqual(tplBtn.classList.removed, true);
assert(removedMarkers >= 1);
assert(canvasCleared >= 1);
assert.strictEqual(defaultTemplateInjected, 0);

// Case B: pure Deadball corner JSON (no player_tracks, no steps)
seedDirtyOpenPlayState();
const resB = hydrateDirectorFromPlaybook({{
  playbook_type: 'corner',
  home_team: 'werder_bremen',
  away_team: 'vfb_stuttgart',
  side: 'left',
  delivery_type: 'cross',
  outcome: 'goal',
  cast: {{ kicker: 'ducksch', striker: 'fullkrug', gk: 'bredlow' }}
}});
assert.strictEqual(resB.ok, true);
assert.strictEqual(elements.playbookType.value, 'corner');
assert.deepStrictEqual(playerTracks, {{}});
assert.strictEqual(activePlayerTrackId, null);
assert.deepStrictEqual(sequencerSteps, []);
assert.strictEqual(ballSpawn, null);
assert.strictEqual(activeSequencerAnchor, null);
assert.strictEqual(elements.p_kicker.value, 'ducksch');
assert.strictEqual(elements.p_striker.value, 'fullkrug');
assert.strictEqual(defaultTemplateInjected, 0);

// Case C: steps-only open_play Corner-Kick JSON (no player_tracks)
seedDirtyOpenPlayState();
const resC = hydrateDirectorFromPlaybook({{
  playbook_type: 'open_play',
  home_team: 'heidenheim',
  away_team: 'werder_bremen',
  steps: [
    {{ step_type: 'corner_kick', actor: 'beste', secondary_actor: 'kleindienst', corner_side: 'left', target_pos: {{ x: 1220, y: 790 }} }},
    {{ step_type: 'finish', actor: 'kleindienst', finish_type: 'header', outcome: 'goal' }}
  ]
}});
assert.strictEqual(resC.ok, true);
assert.deepStrictEqual(Object.keys(playerTracks), ['p1', 'p2']);
assert.strictEqual(playerTracks.p1.player_id, 'beste');
assert.deepStrictEqual(playerTracks.p1.actions.map(a => a.action_type), ['corner_kick']);
assert.strictEqual(playerTracks.p2.player_id, 'kleindienst');
assert.deepStrictEqual(playerTracks.p2.actions.map(a => a.action_type), ['finish']);
assert.strictEqual(ballSpawn, null);
assert.strictEqual(defaultTemplateInjected, 0);
"""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(js_test)
        tmp_js = tf.name
    try:
        res = subprocess.run([node_exe, tmp_js], capture_output=True, text=True, env=env)
    finally:
        Path(tmp_js).unlink(missing_ok=True)
    assert res.returncode == 0, f"JS state-reset test failed: {res.stderr}"


def test_ui_modular_free_kick_payload_roundtrip_and_legacy_bridge():
    """
    Feature (2/2) Regressionstest für free_kick (direct_shot & cross) im modularen
    open_play-Sequencer:
    1. Payload- & Step-Erzeugung für direct_shot (wall_count=4, wall_jump=true,
       curve_px, finish_target, outcome) und cross (Zielspieler, wall_count=2).
    2. Sauberer Save/Load-Roundtrip via hydrateDirectorFromPlaybook (kein
       doppelpass_flank-Leak, ballSpawn === null, alle Freistoß-Felder erhalten).
    3. 1-Klick-Brücke openFreekickInModularSequencer() aus dem Legacy-Formular.
    """
    import os
    import subprocess
    import tempfile

    base_dir = Path(__file__).resolve().parent.parent
    html = (base_dir / "api" / "index.html").read_text(encoding="utf-8")

    # 1. HTML-Wiring prüfen
    assert "onclick=\"addTrackAction('free_kick')\"" in html
    assert "onclick=\"openFreekickInModularSequencer()\"" in html
    assert "else if (act.action_type === 'free_kick')" in html
    assert "btnOpenFreekickModular" in html
    assert "🎯 Direkter Freistoß" in html

    def _extract_js_fn(src: str, fn_name: str) -> str:
        sig = f"function {fn_name}("
        start = src.find(sig)
        assert start != -1, f"JS function {fn_name} not found in api/index.html"
        paren_start = src.find("(", start)
        p_depth = 0
        param_end = paren_start
        for idx in range(paren_start, len(src)):
            if src[idx] == "(":
                p_depth += 1
            elif src[idx] == ")":
                p_depth -= 1
                if p_depth == 0:
                    param_end = idx
                    break
        brace_start = src.find("{", param_end)
        depth = 0
        for idx in range(brace_start, len(src)):
            ch = src[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[start:idx + 1]
        raise AssertionError(f"Unbalanced braces while extracting {fn_name}")

    sync_fn = _extract_js_fn(html, "syncPlayerTracksToSteps")
    build_payload_fn = _extract_js_fn(html, "buildPayload")
    bridge_fn = _extract_js_fn(html, "openFreekickInModularSequencer")
    add_action_fn = _extract_js_fn(html, "addTrackAction")
    render_tracks_ui_fn = _extract_js_fn(html, "renderPlayerTracksUI")

    hydrate_start = html.find("const DIRECTOR_STORAGE_KEY = 'overturbo_last_director_state_v1';")
    hydrate_end = html.find("window.addEventListener('load',", hydrate_start)
    assert hydrate_start != -1 and hydrate_end != -1
    hydrate_block = html[hydrate_start:hydrate_end]

    node_exe = r"C:\Users\7uukkii\AppData\Local\Programs\Microsoft VS Code\Code.exe"
    assert Path(node_exe).exists(), "VS Code Node runtime missing for JS unit test"

    env = os.environ.copy()
    env["ELECTRON_RUN_AS_NODE"] = "1"

    js_test = f"""
const assert = require('assert');
const elements = {{}};
const mk = (v = '') => ({{ value: v, checked: false, innerHTML: '', textContent: '', style: {{}}, classList: {{ add(){{}}, remove(){{}}, toggle(){{}} }} }});
for (const id of [
  'global_home_team','global_away_team','f_home_kit','f_away_kit','f_home_gk_kit','f_away_gk_kit','f_goal_side','playbookType',
  'c_view','c_aspect','f_defense_behavior_model','f_defense_line_offset_m',
  'f_commentary_note','f_commentary_energy','mc_home_team','mc_away_team','mc_time','mc_home_score','mc_away_score',
  'f_celebration_closeup','timelineReaderInput','timelineReaderStatus','op_sequencer_status',
  'op_player_tabs_container','op_active_track_card','op_sequencer_steps_list',
  'p_striker','p_passer','p_defender','p_gk','p_kicker','p_shooter','p_attacker',
  'f_side','f_corner_delivery_type','f_corner_short_action','f_delivery_type','f_outcome','f_target','f_finish_type',
  'f_shooter_foot','f_wall_jump','f_wall_count','f_use_eight_way','f_ambient_crowd',
  'f_broadcast_overlay_style','f_creator_brand_tag','f_show_goal_distance',
  'f_audio_enabled','f_ambient_vol','f_sfx_vol','f_commentary_enabled','f_commentary_vol'
]) elements[id] = mk();

elements.global_home_team.value = 'mainz_05';
elements.global_away_team.value = 'sc_freiburg';
elements.f_home_kit.value = 'home';
elements.f_away_kit.value = 'away';
elements.f_home_gk_kit.value = 'gk_home';
elements.f_away_gk_kit.value = 'gk_away';
elements.f_goal_side.value = 'home';
elements.c_view.value = 'front';
elements.c_aspect.value = '9:16';
elements.f_use_eight_way.checked = true;
elements.f_show_goal_distance.checked = true;
elements.f_audio_enabled.checked = true;
elements.f_ambient_vol.value = '0.22';
elements.f_sfx_vol.value = '0.80';
elements.f_commentary_enabled.checked = true;
elements.f_commentary_vol.value = '0.85';
elements.setupCanvas = {{ width: 2560, height: 1440, getContext: () => ({{ clearRect() {{}} }}) }};

const window = {{ proDefenseMode: 'auto', proDefenseDirectives: [], activePlaymakerPreset: null, renderProDefensePanel() {{}} }};
const document = {{
  getElementById: (id) => elements[id] || null,
  querySelectorAll: () => []
}};

const CLUBS = {{
  mainz_05: {{
    players: [
      {{ id: 'posch', role: 'outfield' }},
      {{ id: 'koenigsdoerffer', role: 'outfield' }},
      {{ id: 'zentner', role: 'gk' }}
    ],
    roster: {{ freekick_taker: 'posch', penalty_taker: 'koenigsdoerffer', gk: 'zentner', attackers: ['koenigsdoerffer', 'posch'] }}
  }},
  sc_freiburg: {{
    players: [
      {{ id: 'lienhard', role: 'outfield' }},
      {{ id: 'atubolu', role: 'gk' }}
    ],
    roster: {{ defender: 'lienhard', gk: 'atubolu' }}
  }}
}};

function getAttackingAndDefendingClubIds() {{
  return {{ atkId: elements.global_home_team.value || 'mainz_05', defId: elements.global_away_team.value || 'sc_freiburg' }};
}}
function getPlayerValue(id) {{ return elements[id]?.value || ''; }}
function getActiveFaceMode() {{ return 'auto'; }}

let openPlayMode = 'sequencer';
let playerTracks = {{}};
let activePlayerTrackId = null;
let sequencerSteps = [];
let activeSequencerAnchor = null;
let ballSpawn = null;
let ballSpawnDragPointerId = null;
let sequencerPreflightWarnings = [];
let cornerAnchors = {{ target: null, short_anchor: null, presetKey: null, shortPresetKey: null }};
let cornerAnchorStep = 0;
let cornerShortAnchorStep = 0;
let openPlayAnchors = {{ passer: null, start: null, cross: null, spin: null, shot: null, defender: null }};
let openPlayAnchorStep = 0;
let currentClickX = 1060;
let currentClickY = 1010;
let freekickCrossAnchors = {{ target: null }};

let defaultTemplateInjected = 0;
let lastRenderFormOpts = null;
function loadSequencerTemplate(name) {{
  if (name === 'doppelpass_flank') defaultTemplateInjected++;
}}
function renderForm(opts = {{}}) {{
  lastRenderFormOpts = opts;
  if (!opts || !opts.suppressDefaultTemplate) loadSequencerTemplate('doppelpass_flank');
}}
function switchOpenPlayMode(mode, opts = {{}}) {{
  openPlayMode = mode;
  if (mode === 'sequencer' && (!opts || !opts.suppressDefaultTemplate)) loadSequencerTemplate('doppelpass_flank');
}}
function renderBallSpawnControls() {{}}
function renderSequencerPreflightWarnings() {{}}
function formatPlayerLabel(id) {{ return String(id || ''); }}
function buildSequencerPlayerSelectorHTML(id) {{ return `<option value="${{id || ''}}" selected>${{id || ''}}</option>`; }}
function getReceiverTargetPos() {{ return null; }}
function syncPassTargetsToReceivers() {{}}
function drawOpenPlayRoute() {{}}
function setupInteractiveCanvas() {{}}
function updateJsonPreview() {{}}

{sync_fn}
{build_payload_fn}
{bridge_fn}
{add_action_fn}
{render_tracks_ui_fn}
{hydrate_block}

// 1A. Payload-Erzeugung: direct_shot mit wall_count=4, wall_jump=true, curve_px=45, finish_target & outcome
elements.playbookType.value = 'open_play';
openPlayMode = 'sequencer';
ballSpawn = {{ x: 999, y: 999 }}; // muss wegen Dead-Ball-SSOT unterdrückt werden
playerTracks = {{
  p1: {{
    player_id: 'posch',
    team_role: 'attack',
    spawn_pos: {{ x: 1060, y: 1010 }},
    actions: [
      {{
        action_type: 'free_kick',
        set_piece_type: 'free_kick',
        delivery_type: 'direct_shot',
        foot: 'right',
        pass_foot: 'right',
        wall_count: 4,
        wall_jump: true,
        curve_px: 45,
        finish_target: 'goal_left_corner',
        outcome: 'goal'
      }}
    ]
  }}
}};
syncPlayerTracksToSteps();
assert.strictEqual(sequencerSteps.length, 1);
assert.strictEqual(sequencerSteps[0].step_type, 'free_kick');
assert.strictEqual(sequencerSteps[0].delivery_type, 'direct_shot');
assert.strictEqual(sequencerSteps[0].wall_count, 4);
assert.strictEqual(sequencerSteps[0].wall_jump, true);
assert.strictEqual(sequencerSteps[0].curve_px, 45);
assert.strictEqual(sequencerSteps[0].foot, 'right');
assert.strictEqual(sequencerSteps[0].finish_target, 'goal_left_corner');
assert.strictEqual(sequencerSteps[0].outcome, 'goal');
assert.deepStrictEqual(sequencerSteps[0].start_pos, {{ x: 1060, y: 1010 }});

const directPayload = buildPayload();
assert.strictEqual(directPayload.playbook_type, 'open_play');
assert.strictEqual(directPayload.ball_spawn, undefined);
assert.strictEqual(directPayload.finish_type, 'free_kick');
assert.strictEqual(directPayload.shooting_foot, 'right');
assert.strictEqual(directPayload.target, 'goal_left_corner');
assert.strictEqual(directPayload.outcome, 'goal');
assert.strictEqual(directPayload.steps[0].delivery_type, 'direct_shot');
assert.strictEqual(directPayload.steps[0].wall_count, 4);
assert.strictEqual(directPayload.player_tracks.p1.actions[0].curve_px, 45);

// 1B. Payload-Erzeugung: cross mit Zielspieler & wall_count=2
playerTracks = {{
  p1: {{
    player_id: 'posch',
    team_role: 'attack',
    spawn_pos: {{ x: 920, y: 980 }},
    actions: [
      {{
        action_type: 'free_kick',
        set_piece_type: 'free_kick',
        delivery_type: 'cross',
        foot: 'right',
        pass_foot: 'right',
        wall_count: 2,
        wall_jump: true,
        curve_px: -30,
        target_actor: 'p2',
        flight_dur: 1.05,
        apex_height: 175,
        target_pos: {{ x: 1280, y: 800 }}
      }}
    ]
  }},
  p2: {{
    player_id: 'koenigsdoerffer',
    team_role: 'attack',
    spawn_pos: {{ x: 1350, y: 845 }},
    actions: [
      {{ action_type: 'finish', finish_type: 'header', finish_target: 'goal_right_corner', outcome: 'goal' }}
    ]
  }}
}};
syncPlayerTracksToSteps();
assert.strictEqual(sequencerSteps.length, 2);
assert.strictEqual(sequencerSteps[0].step_type, 'free_kick');
assert.strictEqual(sequencerSteps[0].delivery_type, 'cross');
assert.strictEqual(sequencerSteps[0].wall_count, 2);
assert.strictEqual(sequencerSteps[0].wall_jump, true);
assert.strictEqual(sequencerSteps[0].curve_px, -30);
assert.strictEqual(sequencerSteps[0].secondary_actor, 'koenigsdoerffer');
assert.strictEqual(sequencerSteps[1].step_type, 'finish');
assert.strictEqual(sequencerSteps[1].actor, 'koenigsdoerffer');

const crossPayload = buildPayload();
assert.strictEqual(crossPayload.ball_spawn, undefined);
assert.strictEqual(crossPayload.steps[0].delivery_type, 'cross');
assert.strictEqual(crossPayload.steps[0].wall_count, 2);

// 2A. Save/Load-Roundtrip via hydrateDirectorFromPlaybook (player_tracks JSON)
ballSpawn = {{ x: 777, y: 888 }};
defaultTemplateInjected = 0;
const hydDirect = hydrateDirectorFromPlaybook(directPayload);
assert.strictEqual(hydDirect.ok, true);
assert.strictEqual(defaultTemplateInjected, 0);
assert.strictEqual(ballSpawn, null);
assert.deepStrictEqual(playerTracks.p1.actions.map(a => a.action_type), ['free_kick']);
assert.strictEqual(playerTracks.p1.actions[0].delivery_type, 'direct_shot');
assert.strictEqual(playerTracks.p1.actions[0].wall_count, 4);
assert.strictEqual(playerTracks.p1.actions[0].wall_jump, true);
assert.strictEqual(playerTracks.p1.actions[0].curve_px, 45);
assert.strictEqual(playerTracks.p1.actions[0].foot, 'right');
assert.strictEqual(playerTracks.p1.actions[0].finish_target, 'goal_left_corner');
assert.strictEqual(playerTracks.p1.actions[0].outcome, 'goal');

// 2B. Save/Load-Roundtrip via hydrateDirectorFromPlaybook (steps-only open_play JSON)
const stepsOnlyCross = JSON.parse(JSON.stringify(crossPayload));
delete stepsOnlyCross.player_tracks;
ballSpawn = {{ x: 666, y: 777 }};
defaultTemplateInjected = 0;
const hydSteps = hydrateDirectorFromPlaybook(stepsOnlyCross);
assert.strictEqual(hydSteps.ok, true);
assert.strictEqual(defaultTemplateInjected, 0);
assert.strictEqual(ballSpawn, null);
assert.deepStrictEqual(Object.keys(playerTracks), ['p1', 'p2']);
assert.strictEqual(playerTracks.p1.actions[0].action_type, 'free_kick');
assert.strictEqual(playerTracks.p1.actions[0].delivery_type, 'cross');
assert.strictEqual(playerTracks.p1.actions[0].wall_count, 2);
assert.strictEqual(playerTracks.p1.actions[0].wall_jump, true);
assert.strictEqual(playerTracks.p1.actions[0].curve_px, -30);
assert.strictEqual(playerTracks.p2.actions[0].action_type, 'finish');

// 3A. Legacy-Brücke: openFreekickInModularSequencer() im Modus direct_shot
elements.playbookType.value = 'freekick';
elements.f_delivery_type.value = 'direct_shot';
elements.f_shooter_foot.value = 'left';
elements.f_wall_jump.checked = true;
elements.f_wall_count.value = '4';
elements.f_target.value = 'goal_right_corner';
elements.f_outcome.value = 'saved';
elements.p_shooter.value = 'posch';
elements.p_striker.value = 'koenigsdoerffer';
currentClickX = 1480;
currentClickY = 995;
ballSpawn = {{ x: 500, y: 500 }};
defaultTemplateInjected = 0;

openFreekickInModularSequencer();
assert.strictEqual(elements.playbookType.value, 'open_play');
assert.strictEqual(defaultTemplateInjected, 0);
assert.strictEqual(lastRenderFormOpts && lastRenderFormOpts.skipViewChange, true);
assert.strictEqual(lastRenderFormOpts && lastRenderFormOpts.suppressDefaultTemplate, true);
assert.strictEqual(ballSpawn, null);
assert.deepStrictEqual(Object.keys(playerTracks), ['p1']);
assert.strictEqual(playerTracks.p1.player_id, 'posch');
assert.deepStrictEqual(playerTracks.p1.spawn_pos, {{ x: 1480, y: 995 }});
assert.strictEqual(playerTracks.p1.actions[0].action_type, 'free_kick');
assert.strictEqual(playerTracks.p1.actions[0].delivery_type, 'direct_shot');
assert.strictEqual(playerTracks.p1.actions[0].foot, 'left');
assert.strictEqual(playerTracks.p1.actions[0].wall_count, 4);
assert.strictEqual(playerTracks.p1.actions[0].wall_jump, true);
assert.strictEqual(playerTracks.p1.actions[0].finish_target, 'goal_right_corner');
assert.strictEqual(playerTracks.p1.actions[0].outcome, 'saved');
assert(elements.op_sequencer_steps_list.innerHTML.includes('Freistoß-Spot (1480, 995)'));
assert(elements.op_sequencer_steps_list.innerHTML.includes("updateTrackActionField('p1', 0, 'delivery_type'"));
assert(elements.op_sequencer_steps_list.innerHTML.includes("updateTrackActionField('p1', 0, 'wall_count'"));
assert(elements.op_sequencer_steps_list.innerHTML.includes("updateTrackActionField('p1', 0, 'wall_jump'"));
assert(elements.op_sequencer_steps_list.innerHTML.includes("updateTrackActionField('p1', 0, 'curve_px'"));
assert(elements.op_sequencer_steps_list.innerHTML.includes("updateTrackActionField('p1', 0, 'finish_target'"));
assert(!elements.op_sequencer_steps_list.innerHTML.includes('🎯 Zielpunkt:'), 'direct_shot must hide field Zielpunkt button');
const bridgeDirectPayload = buildPayload();

// 3B. Legacy-Brücke: openFreekickInModularSequencer() im Modus cross
elements.playbookType.value = 'freekick';
elements.f_delivery_type.value = 'cross';
elements.f_shooter_foot.value = 'right';
elements.f_wall_count.value = '2';
freekickCrossAnchors.target = {{ x: 1210, y: 785 }};
defaultTemplateInjected = 0;

openFreekickInModularSequencer();
assert.strictEqual(elements.playbookType.value, 'open_play');
assert.strictEqual(defaultTemplateInjected, 0);
assert.strictEqual(ballSpawn, null);
assert.deepStrictEqual(Object.keys(playerTracks), ['p1', 'p2']);
assert.strictEqual(playerTracks.p1.actions[0].action_type, 'free_kick');
assert.strictEqual(playerTracks.p1.actions[0].delivery_type, 'cross');
assert.strictEqual(playerTracks.p1.actions[0].wall_count, 2);
assert.deepStrictEqual(playerTracks.p1.actions[0].target_pos, {{ x: 1210, y: 785 }});
assert.strictEqual(playerTracks.p2.player_id, 'koenigsdoerffer');
assert.strictEqual(playerTracks.p2.actions[0].action_type, 'finish');
assert(elements.op_sequencer_steps_list.innerHTML.includes('Freistoß-Zielpunkt: (1210, 785)'));
assert(elements.op_sequencer_steps_list.innerHTML.includes('🎯 Zielpunkt: (1210, 785)'));
assert(elements.op_sequencer_steps_list.innerHTML.includes("updateTrackActionField('p1', 0, 'target_actor'"));
assert(elements.op_sequencer_steps_list.innerHTML.includes("updateTrackActionField('p1', 0, 'wall_count'"));
const bridgeCrossPayload = buildPayload();

// 4. Frisch via addTrackAction('free_kick') + Inline-Rebound (kein extra GK-Track!)
elements.playbookType.value = 'open_play';
openPlayMode = 'sequencer';
playerTracks = {{
  p1: {{ player_id: 'posch', team_role: 'attack', spawn_pos: {{ x: 1120, y: 1020 }}, actions: [] }}
}};
activePlayerTrackId = 'p1';
addTrackAction('free_kick');
const addActionDirectPayload = buildPayload();

// 4B. free_kick mit outcome='rebound': inline Rebound-Controls auf der Karte, kein GK-Track!
playerTracks.p1.actions[0].outcome = 'rebound';
playerTracks.p1.actions[0].rebound_target_pos = {{ x: 1380, y: 820 }};
playerTracks.p1.actions[0].rebound_apex_px = 95;
syncPlayerTracksToSteps();
renderPlayerTracksUI();
assert.deepStrictEqual(Object.keys(playerTracks), ['p1']);
assert(elements.op_sequencer_steps_list.innerHTML.includes('rebound_target_actor'));
assert(elements.op_sequencer_steps_list.innerHTML.includes('rebound_apex_px'));
assert(elements.op_sequencer_steps_list.innerHTML.includes('Abprall-Punkt: (1380, 820)'));
const inlineReboundPayload = buildPayload();
assert.strictEqual(inlineReboundPayload.steps[0].outcome, 'rebound');
assert.deepStrictEqual(inlineReboundPayload.steps[0].rebound_target_pos, {{ x: 1380, y: 820 }});
assert.strictEqual(inlineReboundPayload.steps[0].rebound_apex_px, 95);

console.log(JSON.stringify({{
  directPayload,
  crossPayload,
  bridgeDirectPayload,
  bridgeCrossPayload,
  addActionDirectPayload,
  inlineReboundPayload
}}));
"""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(js_test)
        tmp_js = tf.name
    try:
        res = subprocess.run([node_exe, tmp_js], capture_output=True, text=True, env=env)
    finally:
        Path(tmp_js).unlink(missing_ok=True)
    assert res.returncode == 0, f"JS modular free_kick test failed: {res.stderr}"

    # 5. Echter End-to-End JS -> Pydantic -> Timeline -> 3-Act Contract-Check
    import copy
    from engine.pipeline.playbook_models import OpenPlayPlaybook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
    from engine.pipeline.core.goal_review_replay import build_deadball_3act_timelines

    payloads = json.loads(res.stdout)
    for label, pb_dict in payloads.items():
        validated = OpenPlayPlaybook.model_validate(pb_dict)
        assert validated.playbook_type == "open_play", f"{label}: unexpected playbook_type"
        tl = generate_timeline_from_playbook(copy.deepcopy(pb_dict))
        assert tl.get("entities"), f"{label}: empty entities from generate_timeline_from_playbook"
        tl_act12, tl_gr, meta = build_deadball_3act_timelines(copy.deepcopy(pb_dict), f"test_{label}")
        assert tl_act12.get("entities"), f"{label}: empty act12 entities"
        assert tl_gr.get("entities"), f"{label}: empty goal_review entities"
        assert isinstance(meta, dict), f"{label}: missing 3-act metadata"
