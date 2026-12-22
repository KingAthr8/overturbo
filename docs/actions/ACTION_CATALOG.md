# Action Catalog

> **AUTO-GENERIERT — nicht von Hand editieren!**
> Neu erzeugen via `python tools/generate_action_docs.py` / prüfen via `python tools/generate_action_docs.py --check`.

## 1. Kennzahlen

- **Aktive Action-JSONs (`config/actions/` ohne `_archived/`):** `64`
  - nach Rolle (Manifest): `both`: `1`, `gk`: `23`, `outfield`: `32`, `unlisted`: `8`
  - nach Ordner: `celebration`: `7`, `defense`: `4`, `gk`: `23`, `locomotion`: `14`, `passive`: `3`, `shoots`: `13`
- **Archivierte Action-JSONs (`config/actions/_archived/`):** `12`
- **`BRIDGE_MAP`-Brücken (`action_hubs.py`):** `5`
- **`NATIVE_TRANSITION_ACTIONS`:** `8` | **`BALL_HOLD_ACTIONS`:** `5`

## 2. Aktive Actions

| `action_id` | Rolle/Ordner | JSON-Frames | `contact_frame` | `start_hub → end_hub` | `ball_req / supports / BALL_HOLD` | Kameras | `action_playback` |
|---|---|---:|---:|---|---|---|---|
| `fast_run` | `both/locomotion` | `1..17` | `5` | `HUB_RUN → HUB_RUN` | `N / N / -` | `8way (default)` | `start=1, end=16, loop(forward)` |
| `bind_gk_ball_to_idle` | `gk/gk` | `1..8` | `-` | `HUB_GK_BALL → HUB_GK` | `N / N / -` | `CAM_front, CAM_back, CAM_side_left, CAM_side_right` | `-` |
| `bind_gk_idle_to_ball` | `gk/gk` | `1..8` | `-` | `HUB_GK → HUB_GK_BALL` | `Y / Y / -` | `CAM_front, CAM_back, CAM_side_left, CAM_side_right` | `-` |
| `gk_block_short_l` | `gk/gk` | `1..60 (sub)` | `44` | `HUB_GK → GROUND_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_block_short_r` | `gk/gk` | `1..60 (sub)` | `44` | `HUB_GK → GROUND_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_falling` | `gk/gk` | `1..69` | `-` | `HUB_GK → GROUND_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_grab_down_l` | `gk/gk` | `1..64` | `18` | `HUB_GK → HUB_GK_BALL` | `N / Y / HOLD` | `8way (default)` | `-` |
| `gk_grab_down_r` | `gk/gk` | `1..64` | `18` | `HUB_GK → HUB_GK_BALL` | `N / Y / HOLD` | `8way (default)` | `-` |
| `gk_idle` | `gk/gk` | `1..40 (sub)` | `-` | `HUB_GK → HUB_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_idle_ball` | `gk/gk` | `1..20` | `-` | `HUB_GK_BALL → HUB_GK_BALL` | `Y / Y / HOLD` | `8way (default)` | `-` |
| `gk_jump_catch_l` | `gk/gk` | `1..98` | `34` | `HUB_GK → GROUND_GK` | `Y / Y / -` | `8way (default)` | `-` |
| `gk_jump_catch_r` | `gk/gk` | `1..98` | `34` | `HUB_GK → GROUND_GK` | `Y / Y / -` | `8way (default)` | `-` |
| `gk_jump_l` | `gk/gk` | `1..98` | `34` | `HUB_GK → GROUND_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_jump_r` | `gk/gk` | `1..98` | `34` | `HUB_GK → GROUND_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_jump_short_catch_l` | `gk/gk` | `1..83` | `27` | `HUB_GK → HUB_GK_BALL` | `Y / Y / HOLD` | `8way (default)` | `-` |
| `gk_jump_short_catch_r` | `gk/gk` | `1..83` | `27` | `HUB_GK → HUB_GK_BALL` | `Y / Y / HOLD` | `8way (default)` | `-` |
| `gk_jump_short_goal_l` | `gk/gk` | `1..76` | `27` | `HUB_GK → GROUND_SIT` | `N / N / -` | `8way (default)` | `-` |
| `gk_jump_short_goal_r` | `gk/gk` | `1..76` | `27` | `HUB_GK → GROUND_SIT` | `N / N / -` | `8way (default)` | `-` |
| `gk_jump_short_l` | `gk/gk` | `1..83` | `27` | `HUB_GK → GROUND_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_jump_short_r` | `gk/gk` | `1..83` | `27` | `HUB_GK → GROUND_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_sidestep_l` | `gk/gk` | `1..17` | `-` | `HUB_GK → HUB_GK` | `N / N / -` | `8way (default)` | `-` |
| `gk_sidestep_r` | `gk/gk` | `1..17` | `-` | `HUB_GK → HUB_GK` | `N / N / -` | `8way (default)` | `-` |
| `roll_to_sit_left` | `gk/gk` | `35..85 (sub)` | `-` | `GROUND_GK → GROUND_SIT` | `N / N / -` | `8way (default)` | `-` |
| `roll_to_sit_right` | `gk/gk` | `35..85 (sub)` | `-` | `GROUND_GK → GROUND_SIT` | `N / N / -` | `8way (default)` | `-` |
| `jockey_defend` | `outfield/defense` | `1..20` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `8way (default)` | `start=1, end=17, loop(pingpong)` |
| `jump_block` | `outfield/defense` | `1..30 (sub)` | `-` | `HUB_RUN → HUB_RUN` | `N / N / -` | `8way (default)` | `-` |
| `slide_tackle` | `outfield/defense` | `1..54` | `-` | `HUB_RUN → HUB_RUN` | `N / N / -` | `CAM_front, CAM_back, CAM_side_left, CAM_side_right` | `-` |
| `wall_jump` | `outfield/defense` | `1..40` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `8way (default)` | `-` |
| `bind_ground_to_run` | `outfield/locomotion` | `1..12` | `-` | `GROUND_FIELD → HUB_RUN` | `N / N / -` | `CAM_front, CAM_back, CAM_side_left, CAM_side_right` | `start=1, hold_last` |
| `bind_idle_to_run` | `outfield/locomotion` | `1..8` | `-` | `HUB_IDLE → HUB_RUN` | `N / N / -` | `CAM_front, CAM_back, CAM_side_left, CAM_side_right` | `start=1, hold_last` |
| `bind_run_to_idle` | `outfield/locomotion` | `1..8` | `-` | `HUB_RUN → HUB_IDLE` | `N / N / -` | `CAM_front, CAM_back, CAM_side_left, CAM_side_right` | `start=1, hold_last` |
| `fakeshoot_l` | `outfield/locomotion` | `1..70` | `-` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `fakeshoot_r` | `outfield/locomotion` | `1..70` | `-` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `fast_turn_180` | `outfield/locomotion` | `1..21` | `-` | `HUB_RUN → HUB_RUN` | `N / N / -` | `8way (default)` | `-` |
| `get_tackled` | `outfield/locomotion` | `1..49` | `-` | `HUB_RUN → GROUND_FIELD` | `N / N / -` | `CAM_front, CAM_back, CAM_side_left, CAM_side_right` | `-` |
| `jog` | `outfield/locomotion` | `1..26` | `7` | `HUB_RUN → HUB_RUN` | `N / N / -` | `8way (default)` | `start=1, end=25, loop(forward)` |
| `raise_arms` | `outfield/locomotion` | `1..90 (sub)` | `-` | `HUB_RUN → HUB_IDLE` | `N / N / -` | `8way (default)` | `start=32, hold_last` |
| `receive_l` | `outfield/locomotion` | `1..30 (sub)` | `15` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `receive_r` | `outfield/locomotion` | `1..30 (sub)` | `15` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `turn_to_run_l` | `outfield/locomotion` | `1..30 (sub)` | `-` | `HUB_IDLE → HUB_RUN` | `N / N / -` | `8way (default)` | `-` |
| `turn_to_run_r` | `outfield/locomotion` | `1..30 (sub)` | `-` | `HUB_IDLE → HUB_RUN` | `N / N / -` | `8way (default)` | `-` |
| `disappointed` | `outfield/passive` | `48..70 (sub)` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `8way (default)` | `-` |
| `idle` | `outfield/passive` | `1..20` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `8way (default)` | `start=1, end=19, loop(forward)` |
| `chip_l` | `outfield/shoots` | `1..51` | `20` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `chip_r` | `outfield/shoots` | `1..51` | `20` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `free_kick_l` | `outfield/shoots` | `1..46` | `23` | `HUB_IDLE → HUB_IDLE` | `Y / Y / -` | `8way (default)` | `-` |
| `free_kick_r` | `outfield/shoots` | `1..46` | `23` | `HUB_IDLE → HUB_IDLE` | `Y / Y / -` | `8way (default)` | `-` |
| `header` | `outfield/shoots` | `1..35` | `20` | `HUB_IDLE → HUB_IDLE` | `Y / Y / -` | `8way (default)` | `-` |
| `pass_l` | `outfield/shoots` | `8..39 (sub)` | `15` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `pass_r` | `outfield/shoots` | `8..39 (sub)` | `15` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `powershot_l` | `outfield/shoots` | `1..40` | `13` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `powershot_r` | `outfield/shoots` | `1..40` | `13` | `HUB_RUN → HUB_RUN` | `Y / Y / -` | `8way (default)` | `-` |
| `scissor_kick_l` | `outfield/shoots` | `1..90` | `26` | `HUB_RUN → HUB_IDLE` | `Y / Y / -` | `8way (default)` | `-` |
| `scissor_kick_r` | `outfield/shoots` | `1..90` | `26` | `HUB_RUN → HUB_IDLE` | `Y / Y / -` | `8way (default)` | `-` |
| `volley_l` | `outfield/shoots` | `1..32` | `15` | `HUB_IDLE → HUB_IDLE` | `Y / Y / -` | `8way (default)` | `-` |
| `volley_r` | `outfield/shoots` | `1..32` | `15` | `HUB_IDLE → HUB_IDLE` | `Y / Y / -` | `8way (default)` | `-` |
| `celebrate_bow` | `unlisted/celebration` | `1..151` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `CAM_front` | `-` |
| `celebrate_boxing` | `unlisted/celebration` | `1..98` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `CAM_front` | `-` |
| `celebrate_breakdance` | `unlisted/celebration` | `1..16` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `CAM_front` | `-` |
| `celebrate_muskle` | `unlisted/celebration` | `1..58` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `CAM_front` | `-` |
| `celebrate_salute` | `unlisted/celebration` | `1..86` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `CAM_front` | `-` |
| `celebrate_sweet` | `unlisted/celebration` | `1..2` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `CAM_front` | `-` |
| `silly_jump_celebrate` | `unlisted/celebration` | `1..66` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `CAM_front (manifest)` | `-` |
| `preview_pose` | `unlisted/passive` | `1..1 (sub)` | `-` | `HUB_IDLE → HUB_IDLE` | `N / N / -` | `8way (default)` | `-` |

## 3. Hub-Graph (`stateDiagram-v2`)

```mermaid
stateDiagram-v2
    GROUND_FIELD --> HUB_RUN : "BRIDGE: bind_ground_to_run (12f)"
    HUB_GK --> HUB_GK_BALL : "BRIDGE: bind_gk_idle_to_ball (8f)"
    HUB_GK_BALL --> HUB_GK : "BRIDGE: bind_gk_ball_to_idle (8f)"
    HUB_IDLE --> HUB_RUN : "BRIDGE: bind_idle_to_run (8f)"
    HUB_RUN --> HUB_IDLE : "BRIDGE: bind_run_to_idle (8f)"
    GROUND_FIELD --> HUB_RUN : "1 active action(s)"
    GROUND_GK --> GROUND_SIT : "2 active action(s)"
    HUB_GK --> GROUND_GK : "9 active action(s)"
    HUB_GK --> GROUND_SIT : "2 active action(s)"
    HUB_GK --> HUB_GK : "3 active action(s)"
    HUB_GK --> HUB_GK_BALL : "5 active action(s)"
    HUB_GK_BALL --> HUB_GK : "1 active action(s)"
    HUB_GK_BALL --> HUB_GK_BALL : "1 active action(s)"
    HUB_IDLE --> HUB_IDLE : "17 active action(s)"
    HUB_IDLE --> HUB_RUN : "3 active action(s)"
    HUB_RUN --> GROUND_FIELD : "1 active action(s)"
    HUB_RUN --> HUB_IDLE : "4 active action(s)"
    HUB_RUN --> HUB_RUN : "15 active action(s)"
```

## 4. `NATIVE_TRANSITION_ACTIONS` & `BALL_HOLD_ACTIONS`

- **`NATIVE_TRANSITION_ACTIONS`** (`engine/pipeline/core/action_hubs.py`): `bind_gk_ball_to_idle`, `bind_gk_idle_to_ball`, `bind_ground_to_run`, `bind_idle_to_run`, `bind_run_to_idle`, `jog`, `turn_to_run_l`, `turn_to_run_r`
- **`BALL_HOLD_ACTIONS`** (`engine/commands/cmd_action.py`): `gk_grab_down_l`, `gk_grab_down_r`, `gk_idle_ball`, `gk_jump_short_catch_l`, `gk_jump_short_catch_r`

## 5. Archivierte Actions (`config/actions/_archived/`)

| `action_id` | JSON-Frames | `start_hub → end_hub` | Verbliebene Fundstellen (`engine/` & `tests/`) |
|---|---:|---|---|
| `bind_ground_to_idle` | `1..12` | `GROUND_FIELD → HUB_IDLE` | `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_arp_hubs_and_bridges.py`, `tests/test_open_play_tackle_and_ground_freeze.py`, `tests/test_ui_api_director_panel.py` |
| `block_chest_turn_l` | `1..43` | `HUB_IDLE → HUB_IDLE` | `engine/pipeline/core/action_library.py`, `engine/pipeline/resolvers/ambient_actors.py`, `engine/pipeline/resolvers/open_play/shooting.py`, `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_paket_f1_mixamo_actions.py` |
| `block_chest_turn_r` | `1..43` | `HUB_IDLE → HUB_IDLE` | `engine/pipeline/resolvers/ambient_actors.py`, `engine/pipeline/resolvers/open_play/shooting.py`, `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_paket_f1_mixamo_actions.py` |
| `celebrate` | `1..90` | `HUB_RUN → HUB_IDLE` | `engine/pipeline/core/celebration_closeup.py`, `engine/pipeline/core/tactical_ambient.py`, `engine/pipeline/playbook_helpers.py`, `engine/pipeline/resolvers/ambient_actors.py`, `engine/pipeline/timeline_to_composite.py`, `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_ambient_squad_patterns.py`, `tests/test_batch_preflight_guards.py`, `tests/test_deadball_closeup_director_cut.py`, `tests/test_live_matchday_workflow.py`, `tests/test_multi_actor_isolation.py`, `tests/test_open_play_paket2.py`, `tests/test_paket_e1_celebration_closeup.py`, `tests/test_paket_f1_mixamo_actions.py` |
| `celebrate_thankful` | `1..91` | `HUB_IDLE → HUB_IDLE` | `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_live_matchday_workflow.py` |
| `jump` | `1..40` | `HUB_IDLE → HUB_IDLE` | `engine/pipeline/core/action_playback.py`, `engine/pipeline/core/celebration_closeup.py`, `engine/pipeline/core/player_segments.py`, `engine/pipeline/playbook_helpers.py`, `engine/pipeline/resolvers/deadball_wall.py`, `engine/pipeline/resolvers/freekick_timeline.py`, `engine/pipeline/resolvers/gk_resolver.py`, `engine/pipeline/resolvers/open_play/passing.py`, `engine/pipeline/resolvers/open_play/shooting.py`, `engine/pipeline/resolvers/shot_helpers.py`, `engine/scripts/batch_prerender_squad.py`, `tests/test_3d_camera_ssot.py`, `tests/test_action_library_and_factory.py`, `tests/test_corner_claim_rebound_and_deflection.py`, `tests/test_deadball_open_play_handoff.py`, `tests/test_deadball_qa_round2_fixes.py`, `tests/test_freekick_cross_trajectory_and_gk_grounding.py`, `tests/test_front_view_golden_master.py`, `tests/test_gk_rush_and_square_pass.py`, `tests/test_indirect_freekick_layoff.py`, `tests/test_open_play_paket2.py`, `tests/test_paket_f1_6_ball_depth_and_net_drop.py`, `tests/test_paket_f1_mixamo_actions.py`, `tests/test_short_corner_variants_and_timing.py`, `tests/test_side_view_gk_jump_and_sidesteps.py`, `tests/test_side_view_goal_and_gk_geometry.py`, `tests/test_wall_freeze_and_jump.py`, `tests/test_wp_c_physics_and_polish.py` |
| `run_to_idle` | `1..28` | `HUB_RUN → HUB_IDLE` | `engine/pipeline/resolvers/ambient_actors.py`, `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_ambient_squad_patterns.py` |
| `spin_to_l` | `1..39` | `HUB_RUN → HUB_RUN` | `engine/pipeline/core/player_segments.py`, `engine/pipeline/resolvers/open_play/resolver.py`, `engine/pipeline/resolvers/open_play/timing.py`, `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py` |
| `spin_to_r` | `1..39` | `HUB_RUN → HUB_RUN` | `engine/pipeline/core/player_segments.py`, `engine/pipeline/playbook_models.py`, `engine/pipeline/resolvers/open_play/resolver.py`, `engine/pipeline/resolvers/open_play/timing.py`, `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_front_view_golden_master.py` |
| `tpose` | `1..1` | `HUB_IDLE → HUB_IDLE` | `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py` |
| `turn_to_l` | `1..29` | `HUB_IDLE → HUB_IDLE` | `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_live_matchday_workflow.py`, `tests/test_phase3_chirality_gk_and_clearance.py` |
| `turn_to_r` | `1..29` | `HUB_IDLE → HUB_IDLE` | `engine/scripts/batch_prerender_squad.py`, `tests/test_action_library_and_factory.py`, `tests/test_live_matchday_workflow.py`, `tests/test_phase3_chirality_gk_and_clearance.py` |
