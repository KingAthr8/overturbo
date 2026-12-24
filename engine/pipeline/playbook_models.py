from typing import Literal, List, Union, Optional, Tuple, Dict, Any
from enum import Enum
from typing_extensions import Annotated
from pydantic import BaseModel, Field, TypeAdapter, model_validator

ViewType = Union[
    Literal[
        "side_view",
        "home_goal_view",
        "away_goal_view",
        "front_view",
        "front_view:home",
        "front_view:away",
        "side_view:home",
        "side_view:away",
        "side_to_front_replay",
        "front_to_side_celeb",
        "all",
    ],
    List[
        Literal[
            "side_view",
            "home_goal_view",
            "away_goal_view",
            "front_view",
            "front_view:home",
            "front_view:away",
            "side_view:home",
            "side_view:away",
            "side_to_front_replay",
            "front_to_side_celeb",
            "all",
        ]
    ],
    str,
    List[str],
]

class OverlayConfig(BaseModel):
    style: Literal["scoreboard", "lineup", "none"] = "scoreboard"
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    show_formation: bool = False
    show_clock: bool = True
    show_score: bool = True
    show_flags: bool = True
    show_team_names: bool = True

class AudioConfig(BaseModel):
    enabled: bool = True
    ambient_volume: float = 0.22
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    commentary_volume: float = 0.85
    is_muted: bool = False
    commentary_enabled: bool = False
    commentary_volume: float = 0.85

class CommentaryMetadata(BaseModel):
    commentary_note: Optional[str] = None
    commentary_energy: Optional[str] = None


class MatchContext(CommentaryMetadata):
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    time_str: str



class TeamLineup(BaseModel):
    gk: str
    players: List[str]
    formation: str

class LineupCast(BaseModel):
    home_team: TeamLineup
    away_team: TeamLineup

class LineupPlaybook(CommentaryMetadata):
    playbook_type: Literal["lineup"]
    match_folder: str = ""
    out_name: str = "lineup_demo"
    view: ViewType = "side_view"
    view_id: Optional[Union[ViewType, str]] = None
    is_away_goal: bool = False
    goal_side: Literal["home", "away"] = "home"
    weather: Literal["clear", "rain"] = "clear"
    camera_style: Literal["broadcast", "action", "close_up", "penalty"] = "broadcast"
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    view_durations: Optional[Dict[str, Any]] = None
    beat_windows: Optional[Dict[str, Dict[str, float]]] = None
    match_context: Union[MatchContext, None] = None
    cast: LineupCast
    zoom_multiplier: float = 1.0
    player_scale: float = 1.0
    preview_png: bool = False
    preview_sec: float = 0.0
    overlay: Union[OverlayConfig, None] = None
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    home_team: str = "werder_bremen"
    away_team: str = "portugal"
    home_kit: str = "home"
    away_kit: str = "away"
    home_gk_kit: str = "gk"
    away_gk_kit: str = "gk_away"
    gk_kit: str = "gk"
    # TTS Commentary
    tts_enabled: bool = False
    tts_voice_id: str = "h3nWLtnyp5JkWNEyr02G"
    tts_intro_text: str = ""      # Front-View: z.B. "Portugal heute klassisch in der 4-3-3..."
    tts_side_text: str = ""       # Side-View: z.B. "Heute stehen sich Portugal und Deutschland gegenüber..."
    player_display_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    team_display_overrides: Optional[Dict[str, str]] = None

class FinesseCast(BaseModel):
    shooter: str
    gk: str
    defender: str = ""

class FinessePlaybook(CommentaryMetadata):
    playbook_type: Literal["finesse_shot"]
    match_folder: str = ""
    out_name: str = "finesse_demo"
    view: ViewType = "side_view"
    view_id: Optional[Union[ViewType, str]] = None
    is_away_goal: bool = False
    goal_side: Literal["home", "away"] = "home"
    weather: Literal["clear", "rain"] = "clear"
    camera_style: Literal["broadcast", "action", "close_up", "penalty"] = "action"
    camera_mode: Literal["follow", "static"] = "follow"
    camera_target: str = "player_shooter"
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    view_durations: Optional[Dict[str, Any]] = None
    beat_windows: Optional[Dict[str, Dict[str, float]]] = None
    match_context: Union[MatchContext, None] = None
    cast: FinesseCast
    entry_side: Literal["left", "right"] = "left"   # Einstiegsseite (linke/rechte Strafraumkante)
    # 4 optionale Screen-Koordinaten-Anchors (gesetzt per UI-Anchor-Tool)
    finesse_anchor_start:      Union[dict, None] = None   # {"x": .., "y": ..} Startpos (Ballaufnahme)
    finesse_anchor_checkpoint: Union[dict, None] = None   # {"x": .., "y": ..} Spinpunkt
    finesse_anchor_shot:       Union[dict, None] = None   # {"x": .., "y": ..} Schussposition
    tackle_anchor_defender:    Union[dict, None] = None   # {"x": .., "y": ..} Defender-Startposition
    defender_behavior: Literal["none", "miss", "clean_tackle", "foul"] = "none"
    target: Literal[
        "goal_left_corner", "goal_right_corner", "goal_middle",
        "goal_left_down",   "goal_right_down",   "goal_middle_high"
    ] = "goal_left_corner"
    ball_trajectory: Literal["curveshoot", "power", "chip", "dipper"] = "curveshoot"
    is_goal: bool = True
    gk_behavior: Literal["catch", "block", "stay_on_line", "rush_out", "claim_cross"] = "block"
    gk_dive: Literal["auto", "left", "right", "left_high", "right_high", "hoch_links", "hoch_rechts", "unten_links", "unten_rechts", "high_left", "high_right", "low_left", "low_right", "correct", "idle", "middle", "middle_high"] = "auto"
    zoom_multiplier: float = 1.0
    player_scale: float = 1.0
    preview_png: bool = False
    preview_sec: float = 0.0
    overlay: Union[OverlayConfig, None] = None
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    attacking_team: str = ""
    defending_team: str = ""
    shooter_name: str = ""
    gk_name: str = ""
    # TTS Commentary
    tts_enabled: bool = False
    tts_voice_id: str = "h3nWLtnyp5JkWNEyr02G"
    tts_intro_text: str = ""
    tts_outcome_text: str = ""
    match_minute: str = "45"
    score: str = "0:0"
    celebration_closeup: bool = False
    celebration_transition: Literal["wipe", "hard_cut"] = "wipe"
    player_display_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    team_display_overrides: Optional[Dict[str, str]] = None
    play_pattern: Optional[str] = None
    shared_ambient_world_plan: Optional[List[Dict[str, Any]]] = None
    shared_shot_target_world: Optional[List[float]] = None
    shared_gk_jump_action: Optional[str] = None
    shared_shot_seed: Optional[str] = None
    face_mode: Optional[str] = None

class FreekickCast(BaseModel):
    shooter: str
    gk: str
    wall: List[str] = Field(default_factory=list)
    striker: Union[str, None] = None
    passer: Union[str, None] = None

class FreekickPlaybook(CommentaryMetadata):
    playbook_type: Literal["freekick"]
    delivery_type: Literal["direct_shot", "cross", "layoff", "indirect", "indirect_shot"] = "direct_shot"
    finish_type: Literal["header", "volley", "scissor_kick"] = "header"
    shooter_foot: Literal["auto", "right", "left", "r", "l"] = "auto"
    striker_foot: Literal["right", "left", "r", "l"] = "right"
    layoff_direction: Literal["right", "left"] = "right"
    layoff_offset_x: Optional[float] = 110.0
    layoff_offset_y: Optional[float] = -15.0
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    cross_target: Union[dict, None] = None
    freekick_cross_anchor_target: Union[dict, None] = None
    match_folder: str = ""
    out_name: str = "freekick_demo"
    view: ViewType = "side_view"
    view_id: Optional[Union[ViewType, str]] = None
    weather: Literal["clear", "rain"] = "clear"
    click_x: float = 960.0
    click_y: float = 900.0
    spot_pos: Optional[List[float]] = None
    target: Literal[
        "goal_left_corner", "goal_right_corner", "goal_middle",
        "goal_left_down",   "goal_right_down",
        "goal_left_high",   "goal_right_high",   # legacy compat
        "goal_middle_high"
    ] = "goal_left_corner"
    distance: float = Field(24.0, description="Distanz des Freistoßes in Metern")
    ball_trajectory: Literal["curveshoot", "chip", "power", "dipper"] = "curveshoot"
    camera_style: Literal["broadcast", "action", "close_up", "penalty"] = "action"
    camera_mode: Literal["follow", "static", "dynamic", "director"] = "follow"
    camera_target: str = "player_shooter"
    zoom_strength: float = 1.25
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    view_durations: Optional[Dict[str, Any]] = None
    beat_windows: Optional[Dict[str, Dict[str, float]]] = None
    match_context: Union[MatchContext, None] = None
    cast: FreekickCast
    attacking_players: Optional[List[Union[str, Dict[str, Any]]]] = None
    run_mode: Literal["test_mode", "competitive_mode"] = "competitive_mode"
    is_goal: bool = True
    is_away_goal: bool = False
    goal_side: Literal["home", "away"] = "home"
    zoom_multiplier: float = 1.0
    player_scale: float = 1.0
    preview_png: bool = False
    preview_sec: float = 0.0
    overlay: Union[OverlayConfig, None] = None
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    wall_jump: bool = True
    gk_behavior: Literal["catch", "block", "stay_on_line", "rush_out", "claim_cross"] = "block"
    gk_fake_side_step: bool = True
    gk_speculate_side: Literal["auto", "left", "right", "opposite"] = "auto"
    shot_speed_factor: float = 1.0
    ingest_warnings: List[str] = Field(default_factory=list)
    shot_metrics: Optional[Dict[str, Any]] = None
    gk_dive: Literal["auto", "left", "right", "left_high", "right_high", "hoch_links", "hoch_rechts", "unten_links", "unten_rechts", "high_left", "high_right", "low_left", "low_right", "correct", "idle", "middle", "middle_high"] = "auto"
    # ── Teams & Kits ────────────────────────────────────────────────────────────────────────
    home_team: str = "werder_bremen"
    away_team: str = "portugal"
    attacking_team: str = "werder_bremen"
    defending_team: str = "portugal"
    home_kit: str = "home"
    away_kit: str = "away"
    home_gk_kit: str = "gk"
    away_gk_kit: str = "gk_away"
    gk_kit: str = "gk"
    # ── TTS Commentary ──────────────────────────────────────────────────────────────────────
    match_minute: str = "45"                          # z.B. "45" oder "90+2"
    score: str = "0:0"                                # Spielstand als String
    shooter_name: str = ""                            # leer = aus Player-ID ableiten
    gk_name: str = ""                                 # leer = aus Player-ID ableiten
    tts_enabled: bool = False                         # explizit aktivieren
    tts_voice_id: str = "h3nWLtnyp5JkWNEyr02G"       # ElevenLabs Voice-ID
    tts_intro_text: str = ""                          # leer = auto-generieren
    tts_outcome_text: str = ""                        # leer = auto-generieren
    # ── Block & Rebound Follow-up ─────────────────────────────────────────────────────────
    block_direction: Literal["ins_feld", "neben_tor", "ueber_tor"] = "ins_feld"
    has_followup: bool = False
    followup_actor: Literal["striker", "attacker", "defender", "shooter"] = "attacker"
    followup_player: str = ""
    followup_action: Literal["volley", "header", "receive"] = "volley"
    followup_target: Literal[
        "goal_left_corner", "goal_right_corner", "goal_middle",
        "goal_left_down", "goal_right_down", "goal_middle_high"
    ] = "goal_right_corner"
    rebound_anchor: Union[dict, None] = None
    celebration_closeup: bool = False
    celebration_transition: Literal["wipe", "hard_cut"] = "wipe"
    player_display_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    team_display_overrides: Optional[Dict[str, str]] = None
    play_pattern: Optional[str] = None
    shared_ambient_world_plan: Optional[List[Dict[str, Any]]] = None
    shared_shot_target_world: Optional[List[float]] = None
    shared_gk_jump_action: Optional[str] = None
    shared_shot_seed: Optional[str] = None
    face_mode: Optional[str] = None


class PenaltyCast(BaseModel):
    shooter: str
    gk: str

class PenaltyPlaybook(CommentaryMetadata):
    playbook_type: Literal["penalty"]
    match_folder: str = ""
    out_name: str = "penalty_demo"
    view: ViewType = "side_view"
    view_id: Optional[Union[ViewType, str]] = None
    weather: Literal["clear", "rain"] = "clear"
    camera_style: Literal["broadcast", "action", "close_up", "penalty"] = "action"
    target: Literal[
        "goal_left_corner", "goal_right_corner", "goal_middle",
        "goal_left_down",   "goal_right_down",
        "goal_left_high",   "goal_right_high",   # legacy compat
        "goal_middle_high"
    ] = "goal_left_corner"
    ball_trajectory: Literal["curveshoot", "power", "chip", "dipper", "panenka"] = "power"
    shot_style: Optional[Literal["power", "placed", "panenka", "chip"]] = "power"
    shooter_foot: Literal["auto", "right", "left", "r", "l"] = "auto"
    camera_mode: Literal["follow", "static", "dynamic", "director"] = "dynamic"
    camera_target: str = "player_shooter"
    zoom_strength: float = 1.80
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    view_durations: Optional[Dict[str, Any]] = None
    beat_windows: Optional[Dict[str, Dict[str, float]]] = None
    match_context: Union[MatchContext, None] = None
    cast: PenaltyCast
    attacking_players: Optional[List[Union[str, Dict[str, Any]]]] = None
    run_mode: Literal["test_mode", "competitive_mode"] = "competitive_mode"
    is_goal: bool = True
    is_away_goal: bool = False
    goal_side: Literal["home", "away"] = "home"
    gk_dive: Literal["auto", "left", "right", "left_high", "right_high", "hoch_links", "hoch_rechts", "unten_links", "unten_rechts", "high_left", "high_right", "low_left", "low_right", "correct", "idle", "middle", "middle_high"] = "auto"
    zoom_multiplier: float = 1.0
    player_scale: float = 1.0
    preview_png: bool = False
    preview_sec: float = 0.0
    gk_behavior: Literal["catch", "block", "stay_on_line", "rush_out", "claim_cross"] = "block"
    gk_fake_side_step: bool = True
    gk_speculate_side: Literal["auto", "left", "right", "opposite"] = "auto"
    shot_speed_factor: float = 1.0
    ingest_warnings: List[str] = Field(default_factory=list)
    shot_metrics: Optional[Dict[str, Any]] = None
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    overlay: Union[OverlayConfig, None] = None
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    # ── Teams & Kits ────────────────────────────────────────────────────────────────────────
    home_team: str = "werder_bremen"
    away_team: str = "portugal"
    attacking_team: str = "werder_bremen"
    defending_team: str = "portugal"
    home_kit: str = "home"
    away_kit: str = "away"
    home_gk_kit: str = "gk"
    away_gk_kit: str = "gk_away"
    gk_kit: str = "gk"
    # TTS Commentary
    tts_enabled: bool = False
    tts_voice_id: str = "h3nWLtnyp5JkWNEyr02G"
    tts_intro_text: str = ""                          # leer = auto-generieren
    tts_outcome_text: str = ""                        # leer = auto-generieren
    match_minute: str = "45"
    score: str = "0:0"
    gk_name: str = ""
    # ── Block & Rebound Follow-up ─────────────────────────────────────────────────────────
    block_direction: Literal["ins_feld", "neben_tor", "ueber_tor"] = "ins_feld"
    has_followup: bool = False
    followup_actor: Literal["shooter", "attacker", "defender"] = "shooter"
    followup_player: str = ""
    followup_action: Literal["volley", "header", "receive"] = "volley"
    followup_target: Literal[
        "goal_left_corner", "goal_right_corner", "goal_middle",
        "goal_left_down", "goal_right_down", "goal_middle_high"
    ] = "goal_right_corner"
    rebound_anchor: Union[dict, None] = None
    celebration_closeup: bool = False
    celebration_transition: Literal["wipe", "hard_cut"] = "wipe"
    player_display_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    team_display_overrides: Optional[Dict[str, str]] = None
    play_pattern: Optional[str] = None
    shared_ambient_world_plan: Optional[List[Dict[str, Any]]] = None
    shared_shot_target_world: Optional[List[float]] = None
    shared_gk_jump_action: Optional[str] = None
    shared_shot_seed: Optional[str] = None
    face_mode: Optional[str] = None

class GoalCelebrationCast(BaseModel):
    player: str
    action: str

class GoalCelebrationOverlay(BaseModel):
    player_name: str
    info_text: str
    club: str

class GoalCelebrationPlaybook(CommentaryMetadata):
    playbook_type: Literal["goal_celebration"]
    out_name: str = "goal_celebration"
    view: str = "closeup_view"
    view_id: Optional[Union[ViewType, str]] = None
    is_away_goal: bool = False
    goal_side: Literal["home", "away"] = "home"
    match_folder: str = ""
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    weather: Literal["clear", "rain"] = "clear"
    cast: GoalCelebrationCast
    overlay: Union[GoalCelebrationOverlay, None] = None
    zoom_multiplier: float = 1.0
    player_scale: float = 1.0
    preview_png: bool = False
    preview_sec: float = 0.0

class CrossCast(BaseModel):
    striker: str
    passer: str
    gk: str = ""

class CrossPlaybook(CommentaryMetadata):
    playbook_type: Literal["cross"]
    match_folder: str = ""
    out_name: str = "cross_demo"
    view: ViewType = "home_goal_view"
    view_id: Optional[Union[ViewType, str]] = None
    is_away_goal: bool = False
    goal_side: Literal["home", "away"] = "home"
    weather: Literal["clear", "rain"] = "clear"
    camera_style: Literal["broadcast", "action", "close_up", "penalty"] = "action"
    camera_mode: Literal["follow", "static"] = "follow"
    camera_target: str = "player_striker"
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    view_durations: Optional[Dict[str, Any]] = None
    beat_windows: Optional[Dict[str, Dict[str, float]]] = None
    match_context: Union[MatchContext, None] = None
    cast: CrossCast
    receive_foot: Literal["l", "r"] = "r"
    cross_foot: Literal["l", "r"] = "r"
    pass_foot: Literal["l", "r"] = "r"
    cross_side: Literal["left", "right"] = "left"
    cross_anchor_pass_target: Union[dict, None] = None
    cross_anchor_cross: Union[dict, None] = None
    target: str = "goal_left_down"
    is_goal: bool = True
    gk_behavior: Literal["catch", "block", "stay_on_line", "rush_out", "claim_cross"] = "stay_on_line"
    zoom_multiplier: float = 1.0
    player_scale: float = 1.0
    preview_png: bool = False
    preview_sec: float = 0.0
    home_team: str = "werder_bremen"
    away_team: str = "portugal"
    attacking_team: str = "werder_bremen"
    defending_team: str = "portugal"
    home_kit: str = "home"
    away_kit: str = "away"
    home_gk_kit: str = "gk"
    away_gk_kit: str = "gk_away"
    gk_kit: str = "gk"

class RelayTouchConfig(BaseModel):
    """Optionaler Zwischenkontakt (z. B. 1. Pfosten Kopfball-Verlängerung -> 2. Pfosten Abschluss)."""
    actor: Optional[str] = None
    action: Literal["header", "volley", "pass"] = "header"
    foot: Literal["auto", "left", "right"] = "auto"
    pos: Optional[Dict[str, float]] = None
    flight_to_striker_sec: Optional[float] = None
    zenith_m: float = 0.85


class CornerCast(BaseModel):
    kicker: str
    striker: str = ""
    gk: str
    attacker: str = ""
    short_receiver: Optional[str] = None
    passer: Optional[str] = None
    shooter: Optional[str] = None
    defenders: List[str] = Field(default_factory=list)

class CornerPlaybook(CommentaryMetadata):
    playbook_type: Literal["corner"]
    match_folder: str = ""
    out_name: str = "corner_demo"
    view: ViewType = "home_goal_view"
    view_id: Optional[Union[ViewType, str]] = None
    is_away_goal: bool = False
    goal_side: Literal["home", "away"] = "home"
    weather: Literal["clear", "rain"] = "clear"
    camera_style: Literal["broadcast", "action", "close_up", "penalty"] = "action"
    camera_mode: Literal["follow", "static", "dynamic", "director"] = "dynamic"
    camera_target: str = "player_striker"
    zoom_strength: float = 1.70
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    view_durations: Optional[Dict[str, Any]] = None
    beat_windows: Optional[Dict[str, Dict[str, float]]] = None
    match_context: Union[MatchContext, None] = None
    cast: CornerCast
    attacking_players: Optional[List[Union[str, Dict[str, Any]]]] = None
    run_mode: Literal["test_mode", "competitive_mode"] = "competitive_mode"
    delivery_type: Literal["cross", "short"] = "cross"
    short_variant: Literal["short_cross", "short_cut_inside", "short_edge_layoff"] = "short_cross"
    short_action: Optional[str] = "cross"
    short_receiver: Optional[str] = None
    shooter: Optional[str] = None
    corner_side: Literal["left", "right"] = "left"
    short_anchor_x: Optional[float] = None
    short_anchor_y: Optional[float] = None
    short_anchor: Optional[Union[dict, None]] = None

    @model_validator(mode="before")
    @classmethod
    def _sync_short_corner_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            sv = data.get("short_variant")
            sa = data.get("short_action")
            if not sv and sa:
                sa_str = str(sa).lower()
                if "cut_inside" in sa_str:
                    data["short_variant"] = "short_cut_inside"
                elif "edge" in sa_str or "layoff" in sa_str:
                    data["short_variant"] = "short_edge_layoff"
                else:
                    data["short_variant"] = "short_cross"
            elif sv and not sa:
                data["short_action"] = sv
            elif sv and sa:
                sv_str = str(sv).lower()
                if "cut_inside" in sv_str:
                    data["short_variant"] = "short_cut_inside"
                elif "edge" in sv_str or "layoff" in sv_str:
                    data["short_variant"] = "short_edge_layoff"
                else:
                    data["short_variant"] = "short_cross"

            # Sync short_anchor_x/y <-> short_anchor
            sax = data.get("short_anchor_x")
            say = data.get("short_anchor_y")
            sa_dict = data.get("short_anchor")
            if (sax is not None and say is not None) and not sa_dict:
                data["short_anchor"] = {"x": float(sax), "y": float(say)}
            elif sa_dict and isinstance(sa_dict, dict) and "x" in sa_dict and "y" in sa_dict:
                if sax is None:
                    data["short_anchor_x"] = float(sa_dict["x"])
                if say is None:
                    data["short_anchor_y"] = float(sa_dict["y"])
        return data
    kicker_foot: Literal["l", "r", "left", "right", "auto"] = "auto"
    striker_foot: Literal["left", "right", "l", "r", "auto"] = "right"
    corner_anchor_target: Union[dict, None] = None
    relay: Optional[RelayTouchConfig] = None
    finish_type: Literal["header", "volley", "scissor_kick", "overhead_kick", "bicycle_kick", "finesse", "power"] = "header"
    target: str = "goal_left_corner"
    is_goal: bool = True
    gk_behavior: Literal["catch", "block", "stay_on_line", "rush_out", "claim_cross"] = "catch"
    gk_fake_side_step: bool = True
    gk_speculate_side: Literal["auto", "left", "right", "opposite"] = "auto"
    shot_speed_factor: float = 1.0
    ingest_warnings: List[str] = Field(default_factory=list)
    shot_metrics: Optional[Dict[str, Any]] = None
    zoom_multiplier: float = 1.0
    player_scale: float = 1.0
    preview_png: bool = False
    preview_sec: float = 0.0
    overlay: Union[OverlayConfig, None] = None
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    home_team: str = "werder_bremen"
    away_team: str = "portugal"
    attacking_team: str = "werder_bremen"
    defending_team: str = "portugal"
    home_kit: str = "home"
    away_kit: str = "away"
    home_gk_kit: str = "gk"
    away_gk_kit: str = "gk_away"
    gk_kit: str = "gk"
    # TTS Commentary
    tts_enabled: bool = False
    tts_voice_id: str = "h3nWLtnyp5JkWNEyr02G"
    tts_intro_text: str = ""
    tts_outcome_text: str = ""
    match_minute: str = "45"
    score: str = "0:0"
    # ── Block & Rebound Follow-up ─────────────────────────────────────────────────────────
    block_direction: Literal["ins_feld", "neben_tor", "ueber_tor"] = "ins_feld"
    has_followup: bool = False
    followup_actor: Literal["striker", "attacker", "defender", "shooter"] = "striker"
    followup_player: str = ""
    followup_action: Literal["volley", "header", "receive", "power", "finesse", "tap_in"] = "volley"
    followup_foot: Literal["auto", "right", "left", "r", "l"] = "auto"
    followup_target: Literal[
        "goal_left_corner", "goal_right_corner", "goal_middle",
        "goal_left_down", "goal_right_down", "goal_middle_high"
    ] = "goal_right_corner"
    rebound_anchor: Union[dict, None] = None
    celebration_closeup: bool = False
    celebration_transition: Literal["wipe", "hard_cut"] = "wipe"
    player_display_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    team_display_overrides: Optional[Dict[str, str]] = None
    play_pattern: Optional[str] = None
    shared_ambient_world_plan: Optional[List[Dict[str, Any]]] = None
    shared_shot_target_world: Optional[List[float]] = None
    shared_gk_jump_action: Optional[str] = None
    shared_shot_seed: Optional[str] = None
    face_mode: Optional[str] = None

class OpenPlayCast(BaseModel):
    passer: str = "weiser"
    striker: str = "fullkrug"
    gk: str = "bredlow"
    defenders: List[str] = Field(default_factory=list)
    defender: str = "stark"
    attacker: str = "fullkrug"

class StepType(str, Enum):
    TACKLE = "tackle"
    CARRY = "carry"
    SKILL = "skill"
    PASS = "pass"
    FLANK = "flank"
    FINISH = "finish"
    TURN = "turn"
    RUN = "run"
    IDLE = "idle"
    CLEARANCE_FAIL = "clearance_fail"
    AERIAL_DUEL = "aerial_duel"
    SELF_LAYOFF = "self_layoff"
    LOB_FINISH = "lob_finish"
    GK_PARRY = "gk_parry"
    GK_PARRY_STEP = "gk_parry_step"

class PlayStep(BaseModel):
    step_type: Literal[
        "tackle", "carry", "skill", "pass", "flank", "finish", "turn", "run", "idle",
        "corner_kick", "free_kick", "clearance",
        "clearance_fail", "aerial_duel", "self_layoff", "lob_finish",
        "gk_parry", "gk_parry_step"
    ]
    set_piece_type: Optional[Literal["corner", "free_kick", "throw_in"]] = None
    corner_side: Optional[Literal["left", "right"]] = None
    delivery_type: Optional[Literal["direct_shot", "cross"]] = None
    wall_count: Optional[int] = None
    wall_jump: bool = True
    curve_px: Optional[float] = None
    foot: Optional[Literal["auto", "right", "left"]] = None
    clearance_style: Optional[Literal["header", "volley", "block", "foot"]] = "header"
    actor: str = ""                         # player_id (z.B. "kane", "musiala", "striker", "passer")
    team_role: Optional[Literal["attack", "defense"]] = None
    secondary_actor: Optional[str] = None  # z.B. Gegenspieler (Tackle) oder Passempfänger (Pass / Flanke)
    action_override: Optional[str] = None  # explizite Action z.B. "powershot_l", "turn_to_run_l", "fast_run"
    view_override: Optional[str] = "auto"  # 'auto', 'CAM_front', 'CAM_front_left', 'CAM_side_left', 'CAM_back_left', 'CAM_back', 'CAM_back_right', 'CAM_side_right', 'CAM_front_right'
    camera_focus: Optional[str] = "auto"
    camera_zoom: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    turn_transition: Optional[Union[str, bool]] = "auto" # 'auto', True, False, 'turn_to_run_l', 'turn_to_run_r', 'fast_turn_180', 'none'

    # Explizite Empfänger-Steuerung (für Pass & Flanke)
    receiver_view: Optional[str] = "auto"   # 'auto', 'CAM_front', 'CAM_front_left', 'CAM_side_left', 'CAM_back_left', 'CAM_back', 'CAM_back_right', 'CAM_side_right', 'CAM_front_right'
    receiver_action: Optional[str] = "fast_run" # 'fast_run', 'idle', 'receive_l', etc.
    receiver_start_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, Any]]] = None

    # Raum-Koordinaten: Entweder logische Meter [x, y] oder Screen-Pixel {"x": ..., "y": ...}
    start_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, Any]]] = None
    target_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, Any]]] = None
    duration: Optional[float] = None       # explizite Dauer in Sekunden (optional)

    # Spezifische Parameter je nach step_type:
    speed: Optional[float] = None          # Laufgeschwindigkeit (m/s oder px/s)
    pass_style: Optional[str] = "flat"
    pass_foot: Optional[str] = "auto"
    flight_dur: Optional[float] = None     # optionale Ballflug-Dauer
    apex_height: Optional[float] = None    # optionale Parabel-Bogenhöhe / Zenith in Pixeln
    flank_type: Optional[str] = "high_cross" # 'high_cross', 'half_space_cross', 'chip_cross'
    skill_type: Optional[str] = "spin_to_r"
    finish_type: Optional[str] = "finesse"
    finish_foot: Optional[str] = "auto"
    finish_target: Optional[str] = "goal_left_corner"
    finish_trajectory: Optional[str] = "curveshoot"
    outcome: Optional[str] = "goal"        # 'goal', 'gk_catch', 'gk_block', 'won', 'missed', 'foul', etc.
    block_direction: Optional[str] = "ins_feld"
    tackle_style: Literal["stand", "slide"] = "stand"
    victim_behavior: Optional[Literal["ground_freeze"]] = "ground_freeze"
    gk_behavior: Optional[Literal["stay_on_line", "rush_out", "catch", "block", "claim_cross"]] = "stay_on_line"
    shot_modifier: Optional[str] = None
    deflect_style: Optional[Literal["body_block", "slide_tackle", "chest_block"]] = None
    rebound_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, float]]] = None
    rebound_target_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, Any]]] = None
    rebound_target_actor: Optional[str] = None
    rebound_apex_px: Optional[float] = None
    # Paket J1 Primitives:
    body_part: Optional[Literal["head", "foot"]] = "head"
    arc_height: Optional[float] = None
    challenger_id: Optional[str] = None
    winner: Optional[Literal["actor", "challenger"]] = "actor"
    self_follow: bool = False
    # Paket J2 Primitive (`gk_parry` / `gk_parry_step`):
    parry_height: Optional[Literal["auto", "low", "mid", "high"]] = "auto"
    dive_side: Optional[Literal["auto", "left", "right"]] = "auto"
    recovery_mode: Optional[Literal["stay_down", "scramble"]] = "stay_down"


# ── Option A: Multi-Player Track System ───────────────────────────────────────

class PlayerAction(BaseModel):
    action_type: Literal[
        "run", "carry", "turn", "pass", "flank", "finish", "tackle", "skill", "idle",
        "corner_kick", "free_kick", "clearance",
        "clearance_fail", "aerial_duel", "self_layoff", "lob_finish",
        "gk_parry", "gk_parry_step"
    ]
    set_piece_type: Optional[Literal["corner", "free_kick", "throw_in"]] = None
    corner_side: Optional[Literal["left", "right"]] = None
    delivery_type: Optional[Literal["direct_shot", "cross"]] = None
    wall_count: Optional[int] = None
    wall_jump: bool = True
    curve_px: Optional[float] = None
    foot: Optional[Literal["auto", "right", "left"]] = None
    clearance_style: Optional[Literal["header", "volley", "block", "foot"]] = "header"
    action_override: Optional[str] = None
    view_override: Optional[str] = "auto"
    camera_focus: Optional[str] = "auto"
    camera_zoom: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    turn_transition: Optional[Union[str, bool]] = "auto"
    start_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, Any]]] = None
    target_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, Any]]] = None
    duration: Optional[float] = None
    speed: Optional[float] = None
    # Interaktion (Pass / Flanke / Tackling):
    target_actor: Optional[str] = None
    target_sync: Optional[str] = "receiver_run"  # "receiver_run", "receiver_stand", "explicit_action", "free_pitch"
    target_action_index: Optional[int] = None    # optionaler expliziter Wegpunkt-Index auf dem Empfänger
    shot_modifier: Optional[str] = None
    rebound_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, float]]] = None
    rebound_target_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, Any]]] = None
    rebound_target_actor: Optional[str] = None
    rebound_apex_px: Optional[float] = None
    gk_behavior: Optional[str] = None
    secondary_actor: Optional[str] = None
    victim_behavior: Optional[Literal["ground_freeze"]] = "ground_freeze"
    pass_style: Optional[str] = "flat"
    pass_foot: Optional[str] = "auto"
    flight_dur: Optional[float] = None
    apex_height: Optional[float] = None
    flank_type: Optional[str] = "high_cross"
    # Finish:
    finish_type: Optional[str] = "finesse"
    finish_foot: Optional[str] = "auto"
    finish_target: Optional[str] = "goal_left_corner"
    finish_trajectory: Optional[str] = "curveshoot"
    outcome: Optional[str] = "goal"
    block_direction: Optional[str] = "ins_feld"
    tackle_style: Literal["stand", "slide"] = "stand"
    # Skill:
    skill_type: Optional[str] = "finesse_spin"
    # Paket J1 Primitives:
    body_part: Optional[Literal["head", "foot"]] = "head"
    arc_height: Optional[float] = None
    challenger_id: Optional[str] = None
    winner: Optional[Literal["actor", "challenger"]] = "actor"
    self_follow: bool = False
    # Paket J2 Primitive (`gk_parry` / `gk_parry_step`):
    parry_height: Optional[Literal["auto", "low", "mid", "high"]] = "auto"
    dive_side: Optional[Literal["auto", "left", "right"]] = "auto"
    recovery_mode: Optional[Literal["stay_down", "scramble"]] = "stay_down"


class PlayerTrack(BaseModel):
    player_id: str
    role: str = "striker"
    team_role: Literal["attack", "defense"] = "attack"
    label: Optional[str] = ""
    color: Optional[str] = "#00e676"
    spawn_pos: Optional[Union[Tuple[float, float], List[float], Dict[str, Any]]] = None
    initial_view: Optional[str] = "auto"
    actions: List[PlayerAction] = Field(default_factory=list)


class BallSpawn(BaseModel):
    x: Optional[float] = None
    y: Optional[float] = None
    actor_id: Optional[str] = None

    @model_validator(mode="after")
    def validate_spawn(self):
        has_coords = self.x is not None and self.y is not None
        if self.actor_id and has_coords:
            raise ValueError("ball_spawn muss entweder Koordinaten oder actor_id enthalten.")
        if not self.actor_id and not has_coords:
            raise ValueError("ball_spawn benötigt x/y-Koordinaten oder actor_id.")
        return self


class OpenPlayPlaybook(CommentaryMetadata):
    playbook_type: Literal["open_play"] = "open_play"
    match_folder: str = ""
    out_name: str = "open_play_demo"
    view: ViewType = "home_goal_view"
    view_id: Optional[Union[ViewType, str]] = None
    is_away_goal: bool = False
    goal_side: Literal["home", "away"] = "home"
    weather: Literal["clear", "rain"] = "clear"
    camera_style: Literal["broadcast", "action", "close_up", "penalty"] = "action"
    camera_mode: Literal["follow", "static", "dynamic", "director"] = "dynamic"
    camera_target: str = "player_striker"
    zoom_strength: float = 1.75
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    view_durations: Optional[Dict[str, Any]] = None
    beat_windows: Optional[Dict[str, Dict[str, float]]] = None
    match_context: Union[MatchContext, None] = None
    cast: OpenPlayCast = Field(default_factory=OpenPlayCast)
    attacking_players: Optional[List[Union[str, Dict[str, Any]]]] = None
    run_mode: Literal["test_mode", "competitive_mode"] = "competitive_mode"
    is_goal: bool = True
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    
    # ── Multi-Track System (Option A: Spieler-Spuren) ─────────────────────────
    player_tracks: Optional[Dict[str, PlayerTrack]] = None
    ball_spawn: Optional[BallSpawn] = None

    # ── StatsBomb 360 Freeze Frame Real-Position Resolver (Playmobil SSOT) ────
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None

    # ── Sequenz-Schritte (Flache Kette / Abwärtskompatibilität) ───────────────
    steps: Optional[List[PlayStep]] = None

    # 4 Modular Building Blocks (Legacy Kompatibilität)
    passer_setup: Literal["flank_cross", "through_ball", "square_pass", "cutback", "solo_dribble", "wing_cross_left", "wing_cross_right", "none"] = "flank_cross"
    gk_behavior: Optional[Literal["stay_on_line", "rush_out", "catch", "block", "claim_cross"]] = "stay_on_line"
    gk_fake_side_step: bool = True
    gk_speculate_side: Literal["auto", "left", "right", "opposite"] = "auto"
    shot_speed_factor: float = 1.0
    ingest_warnings: List[str] = Field(default_factory=list)
    shot_metrics: Optional[Dict[str, Any]] = None
    shot_modifier: Optional[str] = "none"
    deflect_style: Optional[Literal["body_block", "slide_tackle", "chest_block"]] = None
    striker_run: Literal["cut_inside", "run_into_box", "finesse_spin", "header_run", "stand_hold"] = "run_into_box"
    finish_type: Literal["finesse", "power", "volley", "header", "chip", "lob", "lob_finish", "receive", "flying_header", "scissor_kick", "tap_in", "free_kick"] = "finesse"
    shooting_foot: Literal["auto", "right", "left"] = "auto"
    defender_behavior: Literal["none", "miss", "clean_tackle", "foul", "defender_block"] = "none"
    outcome: Literal["goal", "gk_catch", "gk_block", "defender_block", "miss_post", "miss_wide", "saved", "rebound", "miss"] = "goal"
    
    target: Literal[
        "goal_left_corner", "goal_right_corner", "goal_middle",
        "goal_left_down",   "goal_right_down",   "goal_middle_high",
        "goal_top_center"
    ] = "goal_left_corner"
    
    # Anchor overrides for UI interactive tool
    passer_anchor: Union[dict, None] = None
    passer_anchor_start: Union[dict, None] = None
    passer_anchor_cross: Union[dict, None] = None
    passer_anchor_target: Union[dict, None] = None
    striker_anchor_start: Union[dict, None] = None
    striker_anchor_spin: Union[dict, None] = None
    striker_anchor_shot: Union[dict, None] = None
    defender_anchor: Union[dict, None] = None
    
    zoom_multiplier: float = 1.0
    player_scale: float = 1.0
    preview_png: bool = False
    preview_sec: float = 0.0
    overlay: Union[OverlayConfig, None] = None
    audio: Optional[AudioConfig] = None
    audio_enabled: bool = True
    ambient_volume: float = 0.22
    ambient_crowd: Literal["off", "light", "full"] = "off"
    defense_mode: Literal["auto", "pro"] = "auto"
    defense_directives: Optional[List[Dict[str, Any]]] = None
    defense_behavior_model: Optional[str] = None
    defense_line_offset_m: float = 0.0
    defender_matchups: List[Dict[str, Any]] = Field(default_factory=list)
    broadcast_overlay_style: Literal["bundesliga_creator", "classic", "off"] = "bundesliga_creator"
    freeze_frame: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t0: Optional[List[Dict[str, Any]]] = None
    freeze_frame_t1: Optional[List[Dict[str, Any]]] = None
    freeze_frames: Optional[List[Dict[str, Any]]] = None
    creator_brand_tag: Optional[str] = None
    creator_logo_path: Optional[str] = None
    show_goal_distance: bool = True
    sfx_volume: float = 0.8
    commentary_enabled: bool = False
    use_eight_way: bool = True
    commentary_volume: float = 0.85
    home_team: str = "werder_bremen"
    away_team: str = "portugal"
    attacking_team: str = ""
    defending_team: str = ""
    home_kit: str = "home"
    away_kit: str = "away"
    home_gk_kit: str = "gk"
    away_gk_kit: str = "gk_away"
    gk_kit: str = "gk"
    striker_name: str = ""
    passer_name: str = ""
    gk_name: str = ""
    # TTS Commentary
    tts_enabled: bool = False
    tts_voice_id: str = "h3nWLtnyp5JkWNEyr02G"
    tts_intro_text: str = ""
    match_minute: str = "45"
    score: str = "0:0"
    # ── Block & Rebound Follow-up ─────────────────────────────────────────────────────────
    block_direction: Literal["ins_feld", "neben_tor", "ueber_tor"] = "ins_feld"
    has_followup: bool = False
    followup_actor: Literal["striker", "passer", "attacker", "defender", "shooter"] = "striker"
    followup_player: str = ""
    followup_action: Literal["volley", "header", "receive"] = "volley"
    followup_target: Literal[
        "goal_left_corner", "goal_right_corner", "goal_middle",
        "goal_left_down", "goal_right_down", "goal_middle_high"
    ] = "goal_right_corner"
    rebound_anchor: Union[dict, None] = None
    celebration_closeup: bool = False
    celebration_transition: Literal["wipe", "hard_cut"] = "wipe"
    player_display_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    team_display_overrides: Optional[Dict[str, str]] = None
    play_pattern: Optional[str] = None
    shared_ambient_world_plan: Optional[List[Dict[str, Any]]] = None
    shared_shot_target_world: Optional[List[float]] = None
    shared_gk_jump_action: Optional[str] = None
    shared_shot_seed: Optional[str] = None
    face_mode: Optional[str] = None


def convert_legacy_to_steps(playbook: OpenPlayPlaybook) -> List[PlayStep]:
    """Wandelt ein Legacy-OpenPlayPlaybook (passer_setup, striker_run, finish_type)

    vollautomatisch in eine modulare PlayStep-Sequenz um. Falls bereits playbook.steps
    definiert ist, wird dieser unverändert zurückgegeben.
    """
    if playbook.steps and len(playbook.steps) > 0:
        return playbook.steps

    steps: List[PlayStep] = []
    striker_id = getattr(getattr(playbook, "cast", None), "striker", "striker")
    passer_id = getattr(getattr(playbook, "cast", None), "passer", "passer")

    setup = getattr(playbook, "passer_setup", "flank_cross")
    s_run = getattr(playbook, "striker_run", "run_into_box")
    f_type = getattr(playbook, "finish_type", "finesse")

    # 1. Vorbereitungs-Schritt (Passer)
    if setup != "none" and passer_id:
        p_start = getattr(playbook, "passer_anchor_start", None) or getattr(playbook, "passer_anchor", None)
        p_cross = getattr(playbook, "passer_anchor_cross", None) or p_start
        p_target = getattr(playbook, "passer_anchor_target", None)

        if setup in ("flank_cross", "wing_cross_left", "wing_cross_right"):
            if p_start and p_cross and (p_start != p_cross):
                steps.append(PlayStep(
                    step_type="carry",
                    actor=passer_id,
                    start_pos=p_start,
                    target_pos=p_cross,
                ))
            steps.append(PlayStep(
                step_type="pass",
                actor=passer_id,
                secondary_actor=striker_id,
                pass_style="cross",
                start_pos=p_cross,
                target_pos=p_target,
            ))
        elif setup == "through_ball":
            steps.append(PlayStep(
                step_type="pass",
                actor=passer_id,
                secondary_actor=striker_id,
                pass_style="through_ball",
                start_pos=p_start,
                target_pos=p_target,
            ))

    # 2. Stürmer-Lauf / Skill
    s_start = getattr(playbook, "striker_anchor_start", None)
    s_shot = getattr(playbook, "striker_anchor_shot", None)
    s_spin = getattr(playbook, "striker_anchor_spin", None)

    if s_run == "finesse_spin":
        steps.append(PlayStep(
            step_type="skill",
            actor=striker_id,
            skill_type="spin_to_r",
            start_pos=s_start,
            target_pos=s_spin,
        ))
        if s_spin and s_shot and (s_spin != s_shot):
            steps.append(PlayStep(
                step_type="carry",
                actor=striker_id,
                start_pos=s_spin,
                target_pos=s_shot,
            ))
    elif s_run in ("run_into_box", "cut_inside", "header_run"):
        if s_start and s_shot and (s_start != s_shot):
            steps.append(PlayStep(
                step_type="carry",
                actor=striker_id,
                start_pos=s_start,
                target_pos=s_shot,
            ))

    # 3. Abschluss (Finish)
    steps.append(PlayStep(
        step_type="finish",
        actor=striker_id,
        finish_type=f_type,
        finish_foot=getattr(playbook, "shooting_foot", "auto"),
        finish_target=getattr(playbook, "target", "goal_left_corner"),
        outcome=getattr(playbook, "outcome", "goal"),
        block_direction=getattr(playbook, "block_direction", "ins_feld"),
    ))

    return steps

# Discriminated Union: Wählt das korrekte Modell basierend auf "playbook_type"
AnyPlaybook = Annotated[
    Union[
        LineupPlaybook, FreekickPlaybook, PenaltyPlaybook, GoalCelebrationPlaybook, CornerPlaybook, OpenPlayPlaybook
    ], 
    Field(discriminator="playbook_type")
]
PlaybookAdapter = TypeAdapter(AnyPlaybook)

PLAYBOOK_MODELS = {
    "lineup": LineupPlaybook,
    "freekick": FreekickPlaybook,
    "penalty": PenaltyPlaybook,
    "goal_celebration": GoalCelebrationPlaybook,
    "corner": CornerPlaybook,
    "open_play": OpenPlayPlaybook,
}

def get_playbook_model(playbook_type: str):
    if playbook_type not in PLAYBOOK_MODELS:
        raise ValueError(f"Unbekannter Playbook-Typ: '{playbook_type}'")
    return PLAYBOOK_MODELS[playbook_type]