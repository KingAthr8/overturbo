# OverTurbo — Technisches Architektur-Briefing & Code-Snapshot

- **Generiert am:** `2026-11-26 20:55` via `tools/export_arch_briefing.py` (100 % Read-Only Code-Extrakt)
- **Architektur-Leitplanke:** Reine 2.5D-Sprite- & Homographie-Engine (vorgerenderte 8-Wege Blender-Sprites in `1024x1080` RGBA WebP/PNG auf `2560x1440` Stadion-Plates, Ausspielung als `1440x2560` 9:16 bzw. `2560x1440` 16:9 MP4). Fokus strikt auf `front_view` und `side_view` (`home` & `away`).

---

## 1. SYSTEM- & REPO-INVENTAR

### 1.1 Test-Statistik & Letzte 5 Meilensteine
- **Test-Dateien (`tests/test_*.py`):** `45` Module, **`299` gesammelte Pytest-Cases**
- **Verifizierter Gesamtlauf:** `295 passed, 1 skipped in 124.32s (pytest 9.1.1, Python 3.11.9)`
- **Versionshistorie-Quelle:** Kein `.git`-Verzeichnis im Workspace (Standalone-Snapshot); Historie aus `docs/changelog.md` & Test-Suite
  1. **[2026-11-18] Meilenstein 6 & Sonderfälle-Aktivierung** — Aktivierung der 3 komplexen Tor-Szenarien (`shot_deflected_goal`, `rebound_gk_fumble`, `rebound_post_tapin`) in `statsbomb_connector.py` / `event_ingest.py` / `open_play_steps.py` + B2B Live-Ticker API (`/api/v1/live-demo/*`) + Ambient-Torlinien-Guard (`295 passed, 1 skipped`).
  2. **[2026-11-16] TV-Kamera-Perspektiven-Parität („Weg A“) & Zweites Reales Bundesliga-Tor (Deniz Undav)** (`docs/changelog.md`)
  3. **[2026-11-16] Feinkalibrierung der Spielzug- & Kamera-Dynamik (Box-Crash, Staggered Runner-Budget & Zoom-Hub)** (`docs/changelog.md`)
  4. **[2026-11-16] Meilenstein 5: StatsBomb 360 Open-Data Connector & Replay realer Bundesliga-Tore** (`docs/changelog.md`)
  5. **[2026-11-16] Option B: Live-Data Ingest, StatsBomb 360 Playmobil Resolver, 16m Parität & Scene Lab SOP** (`docs/changelog.md`)

### 1.2 Kernmodule (`engine/pipeline/`, Compositor, API & CLI)

| Modulpfad | Zeilen | Haupt-Einstiegspunkte & Signaturen |
|---|---:|---|
| `engine/pipeline/audio_helpers.py` | 99 | `resolve_player_display_name(player_id, players_dir)` (L12), `generate_intro_text(shooter_name, distance)` (L27), `generate_outcome_text(is_goal, gk_name)` (L33), `get_audio_duration(mp3_path, ffprobe_cmd)` (L41) |
| `engine/pipeline/core/action_hubs.py` | 244 | `get_action_hubs(action_id)` (L58), `resolve_bridge_action(from_action_id, to_action_id)` (L66), `insert_hub_bridges_into_actions(actions, is_goalkeeper, default_view)` (L116), `insert_hub_bridges_into_timeline(tl)` (L230) |
| `engine/pipeline/core/action_library.py` | 498 | `compute_face_sha256(filepath, length)` (L11), `class ActionAssetMissingError` (L28), `load_action_library_manifest(manifest_path)` (L40), `normalize_role(role)` (L52) |
| `engine/pipeline/core/action_optimizer.py` | 271 | `load_asset_format_config(config_path)` (L15), `is_valid_webp_file(filepath)` (L39), `optimize_frame(src_path, dst_path, quality, lossless, ...)` (L60), `optimize_camera_dir(cam_dir, remove_png, quality, lossless, ...)` (L145) |
| `engine/pipeline/core/angle_resolver.py` | 36 | `resolve_action_angle(action_base, start_sx, start_sy, end_sx, ...)` (L1) |
| `engine/pipeline/core/audio_sfx.py` | 1007 | `load_audio_sfx_config(config_path, project_root)` (L21), `class OnePoleLP` (L37), `class TwoPoleLP` (L48), `generate_synthetic_sfx_assets(project_root, force, sample_rate)` (L81) |
| `engine/pipeline/core/background.py` | 122 | `resolve_background(world, paths_cfg)` (L6), `load_background_config(view_id, paths_cfg)` (L87), `list_background_views(paths_cfg)` (L108) |
| `engine/pipeline/core/common.py` | 243 | `load_json(path)` (L29), `save_json(path, data)` (L36), `require(d, key, ctx)` (L41), `normalize_view_id(view_id)` (L47) |
| `engine/pipeline/core/composite_builder.py` | 82 | `build_composite_job(timeline, template_cfg, bg_ctx, layers)` (L38) |
| `engine/pipeline/core/event_ingest.py` | 777 | `load_event_mapping_config(config_path, project_root)` (L36), `class MatchEventPayload` (L55), `resolve_broadcast_target_goal_side(period, is_home_team, explicit_side)` (L132), `map_coordinates_to_logical(x, y, coord_system, config, ...)` (L165) |
| `engine/pipeline/core/pitch.py` | 780 | `class Pitch` (L8), `get_pitch_for_view(view_id, goal_side, paths_cfg)` (L249), `transform_point_between_views(x, y, from_view, from_goal_side, ...)` (L277), `transform_cam_between_views(cam_view, from_view, from_goal_side, to_view, ...)` (L331) |
| `engine/pipeline/core/player_segments.py` | 547 | `build_player_layers(entity, sequence, initial_pos, anchors, ...)` (L209) |
| `engine/pipeline/core/props_resolver.py` | 385 | `load_cfg(cfg_dir, cfg_id)` (L11), `resolve_anchor(bg_ctx, name)` (L18), `spawn_offset(prop_ref)` (L26), `const_pos(x, y, duration_sec)` (L31) |
| `engine/pipeline/core/statsbomb_connector.py` | 696 | `class StatsBombConnector` (L132) |
| `engine/pipeline/core/vector_math.py` | 434 | `load_vector_math_config(project_root)` (L22), `resolve_actor_view_from_vectors(pos_start, pos_end, camera_view, look_at_pos, ...)` (L45), `compute_lead_pass_target(receiver_start, receiver_vel_vec, ball_start, pass_speed_px_s, ...)` (L173), `project_3d_ball_to_canvas(x_pitch, y_pitch, z_height, scale_z)` (L234) |
| `engine/pipeline/live_demo_service.py` | 445 | `clear_bundle_cache()` (L38), `to_web_url(path_str)` (L155), `build_live_demo_bundle(scenario_id, view, brand, use_cache)` (L190) |
| `engine/pipeline/physics/ball_physics.py` | 1313 | `load_action_ball_foil(action_path)` (L7), `get_contact_anchor(contact, view_name, anchors_by_view)` (L43), `get_action_view_offset(action_cfg_or_path, view_name, fallback_offsets, action_id)` (L156), `get_dribble_step_state(f_cycle, contacts_list, cycle_frames)` (L272) |
| `engine/pipeline/physics/net_wobble.py` | 461 | `get_net_wobble_zone(target_name)` (L122), `smoothstep(edge0, edge1, x)` (L139), `build_boundary_clamping_mask(crop_w, crop_h, crop_x1, crop_y1, ...)` (L145), `generate_zone_sequence(net_crop, crop_x1, crop_y1, zone_cfg, ...)` (L173) |
| `engine/pipeline/physics/player_physics.py` | 189 | `load_player_config(player_id, project_root)` (L36), `get_player_scale(y_ground, bg_ctx, player_cfg, explicit_scale_mul, ...)` (L68), `get_gk_spawn_y(anchors)` (L143), `get_player_speed(role, bg_ctx)` (L164) |
| `engine/pipeline/physics/prop_physics.py` | 20 | `get_prop_base_scale(render_defaults, bg_ctx)` (L4) |
| `engine/pipeline/playbook_helpers.py` | 1387 | `init_base_timeline(playbook, duration_sec, view_id)` (L11), `calculate_sideline_target_x(bg_ctx, run_dir, player_y, padding)` (L73), `get_camera_preset(view_id, style, paths_cfg, default_fallback)` (L133), `calculate_smart_camera_framing(ball_x, ball_y, target_x, target_y, ...)` (L153) |
| `engine/pipeline/playbook_models.py` | 944 | `class OverlayConfig` (L39), `class AudioConfig` (L51), `class MatchContext` (L61), `class TeamLineup` (L70) |
| `engine/pipeline/playbook_to_timeline.py` | 181 | `generate_timeline_from_playbook(playbook_data)` (L17) |
| `engine/pipeline/resolvers/ambient_actors.py` | 938 | `load_ambient_patterns_config(project_root)` (L30), `inject_ambient_actors(timeline, playbook, pitch, bg_ctx)` (L489) |
| `engine/pipeline/resolvers/corner_timeline.py` | 2306 | `build_corner_timeline(playbook, pitch, view_id, bg_ctx)` (L48) |
| `engine/pipeline/resolvers/freekick_timeline.py` | 2147 | `build_freekick_timeline(playbook, pitch, view_id, bg_ctx)` (L31) |
| `engine/pipeline/resolvers/freeze_frame_resolver.py` | 974 | `extract_freeze_frame_snapshots(playbook, coord_system, target_goal_side)` (L42), `match_freeze_frames_hungarian(points_t0, points_t1, dt, max_speed_mps)` (L194), `build_trajectories_with_zero_popin(snapshot_t0, snapshot_t1, dt, teammate)` (L255), `assign_tactical_roster(trajectories, club_id, kit_id, project_root, ...)` (L319) |
| `engine/pipeline/resolvers/gk_resolver.py` | 2989 | `gk_pov_screen_sign(action_name, is_away_goal)` (L59), `resolve_gk_action(target_side, is_high, is_goal, is_front, ...)` (L129), `apply_choreography_template(template_name, ctx, fps)` (L222), `get_goalline_slope_dx_dy(bg_ctx, is_away_goal)` (L261) |
| `engine/pipeline/resolvers/goal_celebration_timeline.py` | 45 | `build_goal_celebration_timeline(playbook, pitch, view_id, bg_ctx)` (L4) |
| `engine/pipeline/resolvers/lineup_timeline.py` | 846 | `get_formation_positions(formation, side)` (L10), `build_lineup_timeline(playbook, pitch, view_id, bg_ctx)` (L126), `get_or_create_name_badge(player_name, badges_dir, number, club_color, ...)` (L144), `build_lineup_front_view(playbook, timeline, pitch, view_id, ...)` (L260) |
| `engine/pipeline/resolvers/open_play_resolver.py` | 2672 | `load_open_play_timing(project_root)` (L33), `load_action_contact_timing(project_root, player_id, action_id, view_id)` (L94), `load_turn_anchors(project_root, action_id, view_id)` (L179), `resolve_available_action_view(project_root, player_id, action_id, requested_view)` (L214) |
| `engine/pipeline/resolvers/open_play_steps.py` | 3751 | `resolve_pos_to_screen(pos_val, pitch, default_pos)` (L52), `resolve_actor_id(actor_name, playbook, default_role)` (L68), `class StepContext` (L98), `load_timing_config(project_root)` (L111) |
| `engine/pipeline/resolvers/penalty_timeline.py` | 1057 | `build_penalty_timeline(playbook, pitch, view_id, bg_ctx)` (L16) |
| `engine/pipeline/resolvers/referee_resolver.py` | 80 | `load_referee_settings()` (L19), `resolve_referees(timeline, pitch, view_id, bg_ctx, ...)` (L27) |
| `engine/pipeline/resolvers/shot_helpers.py` | 333 | `class GoalBasis2D` (L30), `resolve_ball_target(target_lower, is_away_goal, goal_targets, gk_behavior, ...)` (L56), `resolve_placeholders(obj, vars_dict)` (L291), `calculate_shot_flight_duration(distance_meters, traj_cfg, fallback_duration, min_duration, ...)` (L313) |
| `engine/pipeline/resolvers/shot_resolver.py` | 1006 | `resolve_shot_physics(playbook, shot_context, ball_impact, bg_ctx, ...)` (L7) |
| `engine/pipeline/resolvers/ui_resolver.py` | 1834 | `load_ui_config(config_name, base_dir)` (L8), `resolve_template(data, context)` (L18), `get_contained_dims(img_path, max_box)` (L30), `get_fitted_fontsize(text, font_path, max_w, base_fontsize, ...)` (L45) |
| `engine/pipeline/timeline_to_action.py` | 203 | `load_json(path)` (L19), `save_json(path, data)` (L24), `require(d, key, ctx)` (L30), `extract_actions(entity)` (L36) |
| `engine/pipeline/timeline_to_composite.py` | 1980 | `calculate_scene_depth(ground_y, view_id, pos_x, is_away, ...)` (L1042), `generate_composite_job(timeline, paths_cfg)` (L1442), `main()` (L1945) |
| `engine/worker_composite_layers.py` | 2123 | `load_json(path)` (L24), `norm_path(p)` (L29), `ensure_exists(path, msg)` (L33), `get_optimal_encoder_args(ffmpeg_cmd, job, paths)` (L42) |
| `engine/ffmpeg_expr.py` | 202 | `escape_ffmpeg_text(text)` (L7), `safe_expr(expr)` (L19), `piecewise(keys, field, time_var)` (L43), `build_scale_from_y_expr(y_expr, scale_cfg, default_expr)` (L156) |
| `api/main.py` | 1576 | `class SQLiteJobStore` (L65), `class ActionLockManager` (L127), `read_index()` (L161), `anchor_tool()` (L169) |
| `tools/scene_lab.py` | 392 | `list_scenarios()` (L47), `fetch_bundesliga_matches()` (L75), `load_scenario(scenario_id)` (L127), `run_scenario_dict(raw, scenario_id, view, do_render, ...)` (L140) |
| **Gesamt (Kernmodule)** | **38615** | |

### 1.3 Defensiv-, Block-, Annahme- & Basis-Locomotion-Aktionen (`config/actions/`, 58 JSONs gesamt)

| Action-Config | FPS | Frames | `contact_frame` | Hubs (`start → end`) | Cams (JSON) | Gerenderte Spieler (`assets/actions/`) |
|---|---:|---:|---|---|---:|---|
| `defense/jump.json` | 24 | `1..40` | — *(fehlt)* | `HUB_IDLE → HUB_IDLE` | 8 | `20` Spieler × `8 (webp)` |
| `defense/jump_block.json` | 30.0 | `1..30` | — *(fehlt)* | `HUB_RUN → HUB_RUN` | 8 | `20` Spieler × `8 (webp)` |
| `defense/slide_tackle.json` | 30 | `1..54` | 18 | `HUB_RUN → HUB_RUN` | 8 | `20` Spieler × `8 (webp)` |
| `defense/wall_jump.json` | 30.0 | `1..40` | — *(fehlt)* | `HUB_IDLE → HUB_IDLE` | 8 | `20` Spieler × `8 (webp)` |
| `locomotion/bind_ground_to_idle.json` | 30.0 | `1..12` | — *(fehlt)* | `GROUND_FIELD → HUB_IDLE` | 8 | `20` Spieler × `8 (webp)` |
| `locomotion/bind_ground_to_run.json` | 30.0 | `1..12` | — *(fehlt)* | `GROUND_FIELD → HUB_RUN` | 8 | `20` Spieler × `8 (webp)` |
| `locomotion/bind_idle_to_run.json` | 30.0 | `1..8` | — *(fehlt)* | `HUB_IDLE → HUB_RUN` | 8 | `21` Spieler × `8 (webp)` |
| `locomotion/bind_run_to_idle.json` | 30.0 | `1..8` | — *(fehlt)* | `HUB_RUN → HUB_IDLE` | 8 | `21` Spieler × `8 (webp)` |
| `locomotion/fast_run.json` | 30.0 | `1..17` | 5 | `HUB_RUN → HUB_RUN` | 8 | `23` Spieler × `8 (webp)` |
| `locomotion/fast_turn_180.json` | 30.0 | `1..21` | — *(fehlt)* | `HUB_RUN → HUB_RUN` | 8 | `20` Spieler × `8 (webp)` |
| `locomotion/get_tackled.json` | 30 | `1..49` | — *(fehlt)* | `HUB_RUN → GROUND_FIELD` | 8 | `20` Spieler × `8 (webp)` |
| `locomotion/receive_l.json` | 30.0 | `1..30` | 15 | `HUB_RUN → HUB_RUN` | 8 | `20` Spieler × `8 (webp)` |
| `locomotion/receive_r.json` | 30.0 | `1..30` | 15 | `HUB_RUN → HUB_RUN` | 8 | `20` Spieler × `8 (webp)` |
| `locomotion/turn_to_run_l.json` | 30.0 | `1..30` | — *(fehlt)* | `HUB_IDLE → HUB_RUN` | 8 | `20` Spieler × `8 (webp)` |
| `locomotion/turn_to_run_r.json` | 30.0 | `1..30` | — *(fehlt)* | `HUB_IDLE → HUB_RUN` | 8 | `20` Spieler × `8 (webp)` |
| `passive/disappointed.json` | 30 | `1..93` | — *(fehlt)* | `HUB_IDLE → HUB_IDLE` | 8 | `20` Spieler × `8 (webp)` |
| `passive/idle.json` | 24 | `1..20` | — *(fehlt)* | `HUB_IDLE → HUB_IDLE` | 8 | `22` Spieler × `8 (webp)` |

> **Befund Asset-Inventar:** Alle 20 Feldspieler besitzen bereits fertig gerenderte 8-Kamera-WebP-Sequenzen für `jump_block` (Frames `1..30`, `HUB_RUN → HUB_RUN`), `wall_jump` (Frames `1..40`, `HUB_IDLE → HUB_IDLE`), `jump` (Frames `1..40`), `slide_tackle` (Frames `1..54`, `contact_frame=18`), `receive_l` und `receive_r` (je Frames `1..30`, `contact_frame=15`). In `jump_block.json` und `wall_jump.json` fehlen lediglich noch die expliziten Felder `contact_frame` / `contact_anchor` (Brust-/Fuß-Blockpunkt).

---

## 2. DEEP-DIVE DEFLECTION (`shot_deflected_goal` / `open_play_steps.py` & `gk_resolver.py`)

### 2.1 Exakte Timing-Formeln & Ist-Werte (`shot_deflected_goal` in `front_view`)

| Größe | Formel & Code-Stelle | Ist-Wert (`shot_deflected_goal`) |
|---|---|---|
| Carry-Vorlauf (`t_start`) | `dur = round(max(0.40, dist_px / (speed * 28.0)), 3)` (`open_play_steps.py:877`) | `0.000s → 0.412s` (`dist_px = 63.5px`) |
| **`t_kick`** | `t_kick = round(t_start + contact_sec, 3)` (`open_play_steps.py:2032`, `powershot_r` Frame 13 → `0.400s`) | **`0.812s`** |
| Unabgefälschte `flight_dur` | `round(max(0.50, min(1.05, dist_px / 650.0)), 3)` (`open_play_steps.py:2110`, `dist_px = 330.2px`) | `0.508s` (`t_goal_raw = 1.320s`) |
| **`t_deflect`** | `t_deflect = round(t_kick + 0.18, 3)` (starrer Offset `+0.18s`, `open_play_steps.py:2195`) | **`0.992s`** |
| **`t_slide` (Defender)** | `t_slide = round(max(0.0, t_kick - 0.15), 2)` (`open_play_steps.py:2201`, Dauer `54/30 = 1.80s`) | **`0.660s → 2.460s`** (Kontakt Frame 18 wäre bei `0.66 + 0.60 = 1.26s`, nicht `0.992s`!) |
| **`t_gk_dive_start`** | `gk_shot_ctx['is_goal'] = False` (`open_play_steps.py:2249`) → `react_delay = flight_dur - (gk_contact_f - gk_start_f)/30` (`gk_resolver.py:2849`) → `0.508 - 33/30 = -0.592s` → `t_gk_start = t_kick + react_delay` (`gk_resolver.py:351`) | **`0.220s`** (Animation startet **0.592s VOR `t_kick`**!) |
| **GK Absprung & Flug** | `jump_start_frame = 17` (`+0.533s`), `jump_mid_frame = 26` (`+0.817s`), `contact_frame = 34` (`+1.133s`) (`gk_resolver.py:359-363, 2511-2514`) | Push-Off bei **`0.753s`** (**vor `t_kick=0.812s`!**), Mid-Air bei **`1.037s`**, Vollstreckung bei **`1.353s`** |
| **`t_goal` (Bogenlampe)** | `t_goal = round(t_deflect + 0.82, 3)` (starrer Offset `+0.82s`, `open_play_steps.py:2256`) | **`1.812s`** (`t_drop = 2.162s`) |

#### Verifizierte Action-Ketten aus dem Live-Timeline-Dump (`shot_deflected_goal`):
- **Schütze `player_undav`:** `fast_run` [0.000..0.412s, CAM_back, (1282.48, 960.2)→(1282.47, 896.7)] → `powershot_r` [0.412..1.745s, CAM_back, (1282.47, 896.7)→(1282.47, 896.7)] → `turn_to_run_l` [1.745..2.745s, CAM_back, (1282.47, 896.7)→(1247.47, 896.7)] → `fast_run` [2.745..4.745s, CAM_side_left, (1247.47, 896.7)→(1002.47, 896.7)] → `raise_arms` [4.745..6.000s, CAM_side_left, (1002.47, 896.7)→(1002.47, 896.7)]
- **Verteidiger `player_pieper`:** `idle` [0.000..0.393s, CAM_front_left, (1303.5, 805.9)→(1303.5, 805.9)] → `bind_idle_to_run` [0.393..0.660s, CAM_front_left, (1303.5, 805.9)→(1303.5, 805.9)] → `slide_tackle` [0.660..2.460s, CAM_front_left, (1303.5, 805.9)→(1338.5, 820.9)] → `bind_run_to_idle` [2.460..2.727s, CAM_front_left, (1338.5, 820.9)→(1338.5, 820.9)] → `disappointed` [2.727..5.320s, CAM_front_left, (1338.5, 820.9)→(1338.5, 820.9)] → `idle` [5.320..6.000s, CAM_front_left, (1338.5, 820.9)→(1338.5, 820.9)]
- **Torwart `player_gk` (`hein`):** `gk_idle` [0.000..0.220s, CAM_front, (1279.25, 706.0)→(1279.25, 706.0)] → `gk_jump_l` [0.220..1.353s, CAM_front, (1279.25, 706.0)→(1383.18, 657.92)] → `roll_to_sit_left` [1.353..3.020s, CAM_front, (1383.18, 657.92)→(1465.54, 726.0)] → `roll_to_sit_left` [3.020..5.320s, CAM_front, (1465.54, 726.0)→(1465.54, 726.0)]

### 2.2 Ursachenanalyse der 3 visuellen Deflection-Bugs
1. **Problem (a) — Erzwingen von `slide_tackle` statt stehender/springender Block-Varianten:**
   - In `open_play_steps.py:2202, 2222` ist `action_id="slide_tackle"` hart kodiert (`t_dur_slide = get_action_duration("slide_tackle", 1.1)`). Es gibt weder eine Weiche nach Distanz/Schusshöhe auf `jump_block` / `wall_jump` / `receive_l/r`, noch ein `deflect_style`-Attribut am `PlayStep`.
   - Nebeneffekt der Hubs: `slide_tackle.json` definiert `start_hub: HUB_RUN, end_hub: HUB_RUN` (der Spieler steht in Frame `35..54` wieder in den Lauf auf). Dadurch fügt `action_hubs.py` vor der Grätsche `bind_idle_to_run` (`0.393..0.660s`) und nach der Grätsche `bind_run_to_idle` (`2.460..2.727s`) vor `disappointed` ein.
2. **Problem (b) — Torwart hechtet bereits bei `t ≈ 0.83s` voll in der Luft, bevor der Ball bei `t = 0.992s` abgefälscht wird:**
   - `open_play_steps.py:2249` übergibt `gk_shot_ctx["is_goal"] = False` mit der kurzen unabgefälschten `flight_duration = 0.508s` an `resolve_goalkeeper()`.
   - `gk_resolver.py:2847-2849` behandelt `is_goal == False` als **erfolgreiche Parade**, bei der Frame 34 (`1.100s..1.133s` Vorlauf ab Frame 1) zwingend bei `t_kick + flight_dur = 1.320s` eintreffen muss: `react_delay = 0.508 - 1.100 = -0.592s`.
   - Dadurch beginnt `gk_jump_l` bereits bei `t = 0.220s`, hebt bei Frame 17 (**`t = 0.753s`**, also vor Schussabgabe `0.812s`!) vom Rasen ab und liegt bei `t = 0.83s..0.99s` bereits quer in der Luft. Für eine realistische Reaktion auf den Ursprungsschuss müsste `t_gk_start >= t_kick - 0.15s` (bzw. `start_frame = 16` verkürzter Absprung aus dem Stand/Sidestep wie in `_resolve_claim_cross_goalkeeper` `gk_resolver.py:1748`) genutzt werden, sodass der Absprung erst bei `t ≈ 0.88s..0.95s` startet.
3. **Problem (c) — Deflection-Kurvenparameter & Clipping des grätschenden Verteidigers mit rechten Ambient-Spielern:**
   - **Kurvenparameter (`open_play_steps.py:2190-2283`):**
     - Abfälschpunkt bei `p_def = 0.36` auf dem Vektor `shot_pos (1282.5, 896.7) → (init_tx=1438.0, init_ty_low=686.0)` ergibt `deflect_x = 1338.5`, `deflect_ground_y = 820.9`, `deflect_y = deflect_ground_y - 20.0 = 800.9`.
     - Segment 1 (`0.812..0.992s`, `0.180s`): Linearflug `(1303.8, 873.7) → (1338.5, 800.9)`, Spin `0° → 360°`.
     - Segment 2 (`0.992..1.812s`, `0.820s`): **Nur 3 Stützpunkte** (`t_deflect`, `t_deflect + 0.41s`, `t_goal`) mit `arc_apex_height = 145.0px` (`apex_visual_y = mid_ground_y - 145.0 = 608.5px`, Ziel `target_tx = 1120.0, target_ty = 572.0, target_ty_low = 706.0`, Spin `360° → 1080°`). Da `worker_composite_layers.py` zwischen `anim.pos`-Keys linear interpoliert (`piecewise`), entsteht bei nur 3 Keys am Scheitelpunkt (`t = 1.402s`) ein linearer Knick statt einer 30fps-abgetasteten Parabel.
   - **Verteidiger-Positionierung & Ambient-Clipping (`open_play_steps.py:2216-2229` & `ambient_actors.py:169-250`):**
     - Pieper spawnt bei `(deflect_x - 35.0, deflect_ground_y - 15.0) = (1303.5, 805.9)` (`z = 2402.95`) und rutscht nach rechts-unten auf `(1338.5, 820.9)`.
     - Warum Rechts-Clipping auftritt: `_extract_corridor_segments` (`ambient_actors.py:182-192`) extrahiert nur die reine Fußpunkt-Linie `(1303.5, 805.9) → (1338.5, 820.9)` (`38px` kurz) mit radialem Punkt-Abstand `min_dist_px = 90.0`. Während `slide_tackle` in `CAM_front_left` ragt der liegende Oberkörper/Kopf + gestrecktes Bein jedoch horizontal um **`~140–170px`** über den Pivot hinaus, und `player_ambient_defender_1` (`friedl` bei `x=1405.65, y=897.07, z=2448.54`, Sprite-Kopfhöhe reicht ~180px nach oben bis `y ≈ 717`) sowie `demirovic` (`1384.48, 960.19`) stehen exakt in dieser visuellen Silhouette.

---

## 3. DEEP-DIVE REBOUND, CELEBRATION-CLEARANCE & LIVE-DATEN-BUGS

### 3.1 Rebound (`rebound_post_tapin`): Warum Stürmer `#26` (`undav`) statisch wartet statt einzulaufen
- **Ist-Zustand im Timeline-Trace (`rebound_post_tapin.json`, `front_view`):**
  - Step 1 (`demirovic`): Schuss von `(1203.3, 943.5)`, `t_kick = 0.400s`, Pfostentreffer `t_post = 0.852s` am linken Pfosten `(1090.5, 658.5)`, Abpraller landet bei `t_rebound = 1.252s` auf `reb_target = (1347.12, 770.35)`.
  - Step 2 (`undav` `#26`): Spawnt bereits bei `t = 0.000s` exakt am Zielpunkt `(1347.12, 770.35)`! Aktionskette: `idle` [0.000..0.985s, Δ=(+0.0, +0.0)] → `bind_idle_to_run` [0.985..1.252s, Δ=(+0.0, +0.0)] → `powershot_r` [1.252..2.585s, Δ=(+0.0, +0.0)].
- **Zwei konkrete Ursachen im Code:**
  1. **Kein Einlauf-Step / identischer Spawn (`event_ingest.py:612-623` & `open_play_steps.py:659-681`):** `event_ingest.py` erzeugt für den Abstauber lediglich einen einzigen `PlayStep(step_type='finish', start_pos=[reb_lx, reb_ly])` ohne vorgelagerten `run`-Step. Da `undav` vor `t = 1.252s` noch nicht in `state.entity_actions` existiert, setzt `PlayState.schedule_actor_action()` (`open_play_steps.py:661-662`) `entity_spawns['undav'] = start_pos` bei `t = 0.0s`. Der Gap-Filler (`L671-680`) misst `hypot(dx_gap, dy_gap) = 0.0 <= 25.0px` und füllt `0.000s..1.252s` komplett mit statischem `idle` (`0.985s`) + `bind_idle_to_run` (`0.267s`) am Fleck auf.
  2. **Überschriebene Tap-In-Animation (`event_ingest.py:616` vs. `open_play_steps.py:1958, 1971`):** Obwohl `finish_type='tap_in'` in `open_play_steps.py:1958` eigentlich die schnelle Direktabnahme `pass_r` wählen würde, übergibt `event_ingest.py:616` hart `action_override='powershot_r'`. Zeile `1971` überschreibt `pass_r` wieder mit `powershot_r` (`0.400s` langes Stand-Ausholen). Dadurch klebt der abgeprallte Ball von `t = 1.252s` bis `t_shot = 1.652s` volle `400ms` regungslos am Boden, bevor `#26` abzieht.

### 3.2 Celebration-Clearance (`real_bundesliga_goal_front_916`): Warum Führich bei `t ≈ 3.5s` den sitzenden Torwart kreuzt
- **Wo der Jubellauf berechnet wird:** `engine/pipeline/resolvers/open_play_steps.py`, Zeilen `3214–3325` (innerhalb `execute_play_sequence`).
- **Exakte Koordinaten-Kollision aus dem Live-Trace (`real_bundesliga_stuttgart_goal.json` in `front_view`):**
  - **Führich (`player_fuehrich`):** Schussposition nahe Fünfmeterraum (`3.5m` Tordistanz) bei **`(1144.44, 729.85)`** (`z_index = 2364.9`). Nach `powershot_r` (`Ende 2.743s`) startet `turn_to_run_l` (`2.743..3.743s`, `dx = -35.0, dy = 0.0`) → `fast_run` (`3.743..5.743s`, **`run_dx = -245.0, run_dy = 0.0`** starr horizontal nach links, `open_play_steps.py:3239-3240`).
  - **Torwart (`player_gk` / `hein`):** Spawn `(1279.25, 706.0)` (`z_index = 2000.0`). Hechtet nach links (`gk_sidestep_r` `-28px`, `gk_jump_r` `dx=-72.62, dy=+11`, `roll_to_sit_right` `dx=-63.57, dy=+9`) und sitzt ab `t = 3.330s` regungslos bei **`(1115.06, 726.00)`**.
  - **Gemessene Distanz bei `t = 3.50s`:** Führich `(1126.45, 729.85)` (`turn_to_run_l`) vs. Torwart `(1115.06, 726.0)` (`roll_to_sit_right`) → **Mittelpunktsabstand `12.02 px`** (`Δx = +11.39px, Δy = +3.85px`)! Bei `t = 3.80s`: Führich `(1102.46, 729.85)` vs. GK `(1115.06, 726.0)` (`13.18 px`).
- **Root Cause:** In `open_play_steps.py:3238-3240` ist für `home`-Tore in `front_view` immer `celeb_dir = -1.0` (links), `run_dx = -245.0` und **`run_dy = 0.0`** hart kodiert. Bei Abschlüssen aus kurzer Distanz (`y ≈ 730px`) liegt der Schütze auf exakt derselben Y-Tiefe wie der um `+20px` vor die Torlinie (`706 → 726px`) abgerollte Torwart. Es fehlt sowohl (a) eine Vorwärts-Komponente Richtung Kamera/Eckfahne (`run_dy > +45..70px`, wenn `cur_p[1] < 790px`) als auch (b) ein Ausweich-Check auf die freie Torseite, falls der Keeper bereits links (`gk_final_x < cur_p[0]`) am Boden liegt.

### 3.3 Live-Daten-Robustheit: Identifizierte Code-Bugs & Edge-Cases (`statsbomb_connector.py`, `event_ingest.py`, `freeze_frame_resolver.py`)
1. **Hartkodiertes `target_side = 'home'` in `freeze_frame_resolver.py:567` (Kritischer Bug für `side_view_away`):**
   - In `resolve_freeze_frame_ambient_actors()` steht in Zeile `567` starr `target_side = "home"` (ebenso `box_target_l = (-48.5, 0.0)` in `L726` und `goal_center_s = (180.0, 720.0)` in `L660`).
   - Wird ein Tor mit `target_goal_side == 'away'` (z. B. 2. Halbzeit Auswärtstor Undav 56', Angriff auf `+52.5m` in `side_view_away`) direkt über `generate_timeline_from_playbook()` kompiliert (wie in `live_demo_service.py` oder API), landen die Hero-Spieler rechts am `+52.5m`-Tor, während alle StatsBomb-360-Ambient-Spieler spiegelverkehrt auf `-52.5m` gemappt werden! (In `scene_lab.py:222` fiel dies nur dann nicht auf, wenn zuerst `front_view` gebaut und nachträglich per `transform_timeline_between_views` gespiegelt wurde.)
2. **Box-Crash überschreibt Korridor- & Anti-Clustering-Schutz (`freeze_frame_resolver.py:635-638` vs. `L773-785`):**
   - Paarweise Entzerrung (`2.4m`) und Korridor-Exklusion (`1.6m`) laufen in Zeilen `635–638`. Danach überschreibt der Box-Crash in Zeilen `773–785` `p1_l` (`p0_l[0] - 3.2, p0_l[1] - 1.5`) **ohne erneute Kollisions- oder Schussbahn-Prüfung**.
3. **Korridor-Exklusion prüft nur `p0_l`, nicht den Laufweg `p0_l → p1_l` (`freeze_frame_resolver.py:438-443`):**
   - `enforce_freeze_frame_corridor_exclusion()` misst nur den Abstand des Startpunkts `p0_l` zu `logical_segs`. Ein Läufer kann von `t_0` nach `t_1` quer durch Pass- oder Schusslinie sprinten.
4. **Torlinien-/Auslinien-Nahdistanz bei kurzen Rückpässen (`event_ingest.py:648-665`):**
   - `is_through_ball` erzwingt immer einen `5.0m`-Carry vor dem Pass und setzt `receiver_start_pos = [lx + step_dir * 3.0, ly * 0.4]`. Liegt der Pass nahe der Grundlinie (z. B. Vagnoman `start_x=116.1 → lx=-49.1m`), landet `lx - 3.0 = -52.1m` unmittelbar auf der Torlinie (`y=708.5px`), sodass Führich rückwärts vom Tor weg (`dy = +21.3px`) zum Schusspunkt laufen muss.
5. **Sekunden-Rundung & Selbst-Rebound-Sperre (`statsbomb_connector.py:389-403`, `event_ingest.py:578-583`):**
   - `shot_time_sec = minute * 60 + second` verwirft Millisekunden aus StatsBomb `timestamp` (`HH:MM:SS.mmm`).
   - Staubt derselbe echte Spieler seinen eigenen Pfosten-/TW-Abpraller ab (`init_shooter == shooter`), tauscht `event_ingest.py:578-583` den Erstschützen zwangsweise gegen einen anderen Spieler aus.
6. **Nicht gerenderte Fallback-Spieler-IDs in Alias-Tabellen:**
   - `statsbomb_connector.py:293,300,302` mappt auf `'stage'`, `'malatini'`, `'kolke'` (fehlen im 23er Ready-Pool); `event_ingest.py:80-81, 544` nutzt Default-Fallbacks `'kane'`, `'musiala'` und Mauer `'veljkovic'`.

---

## 4. 2.5D-MP4-COMPOSITOR & SPEED-UP-POTENZIAL (OHNE QUALITÄTSVERLUST)

### 4.1 System-Hardware & Verfügbare Beschleuniger (Ist-Zustand)
- **OS / CPU:** `Windows 10 (10.0.26300)` | `8` vCPUs (`AMD64 Family 25 Model 1 Stepping 1, AuthenticAMD`)
- **GPU:** **`NVIDIA RTX A4500, 19190 MiB, 565.90`** (20 GB VRAM Workstation/Cloud GPU)
- **FFmpeg Binary:** `ffmpeg version 9.0.2-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers`
- **NVENC Status (`h264_nvenc`):** `FAILED (rc=4294967256): [h264_nvenc @ 000001d43c039000] Loaded Nvenc version 12.2 | [h264_nvenc @ 000001d43c039000] Driver does not support the required nvenc API version. Required: 13.1 Found: 12.2 | [h264_nvenc @ 000001d43c039000] The minimum required Nvidia driver for nvenc is 610.00 or newer`
  - *Zusatz-Bug in `worker_composite_layers.py:67`:* Der Selbsttest prüft `nullsrc=s=64x64`, was selbst bei passendem Treiber an NVIDIAs minimaler NVENC-Auflösung (`145x49` px) scheitert!
- **MediaFoundation H.264 (`h264_mf`):** `AVAILABLE (rc=0)` | QSV: `unavailable (rc=2981409195)` | AMF: `unavailable (rc=2981409195)`
- **Installierte Python-Pakete:** `PIL 12.3.0`, `cv2 5.0.0`, `numpy 2.4.6`, `scipy 1.17.1`, `pydantic 2.13.4`, `fastapi 0.139.1`
- **Aktuell NICHT installiert:** `torch`, `moderngl`, `cupy`, `numba`, `pyvips`, `skia`, `cairo`, `glfw`, `pyglet`, `wgpu`, `av`

### 4.2 Gemessene Phasen-Aufschlüsselung (6.0s 9:16 Clip `shot_deflected_goal`, `1440x2560`, 180 Frames)

| Pipeline-Phase | Modul / Mechanismus | Gemessene Dauer | Anteil / Detail |
|---|---|---:|---|
| 1a. Event → Playbook | `event_ingest.py` | `5.59 ms` | Deterministische Koordinaten- & Regel-Logik |
| 1b. Playbook → Timeline | `playbook_to_timeline.py` | `268.78 ms` | Resolver + Bridges + UI-Definition |
| 1c. Timeline → Composite | `timeline_to_composite.py` | `275.19 ms` | `40` Layer, dynamisches Z-Sorting |
| 1d. Filtergraph-Generierung | `worker_composite_layers.py:build` | `331.54 ms` | `206` Filter-Nodes (`72687` Bytes) |
| **2. WebP/PNG Sprite-Decode** | FFmpeg Demux + `libwebp` (`-threads 1`) | **`3.29 s`** | **`44` `-i` Streams** (`30` WebP-Seqs, `7` PNG-Seqs, `7` Singles) |
| **3. Scale + Shadow + Overlay + Camera** | FFmpeg `filter_complex` (`2560x1440` → bis `11150x6272`) | **`4.79 s`** | Kumuliert Decode+Filter (`-f null -`): `8.08 s` |
| **4. H.264 Video-Encode** | `libx264 -preset veryfast -crf 18` | **`1.06 s`** | Gesamt Video-Pass: **`9.14 s`** (mit `h264_mf`: `8.74 s`) |
| 5. Post-Render Audio-Mix | `mix_audio_into_video` (`-c:v copy` + AAC) | `0.18 s` | Zweiter FFmpeg-Prozess für SFX-Cues |

### 4.3 Die 4 echten Flaschenhälse im Compositor (`worker_composite_layers.py`)
1. **Doppeltes WebP-Decoding für jeden Schatten (`worker_composite_layers.py:1091-1106`):**
   - Für jeden der `0` Spieler-/Ball-Layer öffnet `build()` **dieselbe `.webp`-Bildsequenz zweimal als separaten `-i` Input** (`input_idx` + `shadow_input_idx`), statt einmal zu decodieren und im Filtergraph per `split=2[spr][sh_src]` zu verzweigen. Das verdoppelt die `libwebp`-Decodierlast auf `30` Sequenzen (`44` Inputs gesamt) bei globalem `-threads 1` (`L853`)!
2. **Gigantischer Dynamischer Kamera-Upscale auf bis zu 70 Megapixel pro Frame (`worker_composite_layers.py:785-797`):**
   - Bei zeitabhängigem Zoom skaliert `_build_camera_filter_node()` das **komplette `2560x1440` Canvas** vor dem Crop auf `w * raw_zoom * base_zoom` (`base_zoom = 2560/1440 = 1.7778`):
   - Im Live-Spiel (`zoom = 1.70`): **`7738 × 4352` (`33.7 MP/Frame`)**; im Celebration-Close-Up (`zoom = 2.45`): **`11150 × 6272` (`69.9 MP/Frame`)** per Software-`scale=...:eval=frame`, nur um danach `1440×2560` (`3.68 MP`) auszuschneiden (> 94 % verworfene Pixel!).
3. **Sequenzielle Vollbild-Overlay-Kette (`L1320-1341`):**
   - ~65 `overlay`-Filter hängen streng seriell (`[tmp_0] → [tmp_sh_1] → [tmp_1] ...`) auf dem `2560×1440`-Stream, auch für Segmente außerhalb ihres `[ts, te]`-Fensters (trotz `enable=between(...)` fließen alle Basis-Frames durch jeden Node) und auch für Akteure außerhalb des sichtbaren 9:16-Kameraausschnitts.
4. **Brachliegende RTX A4500 GPU (`20 GB VRAM`) wegen FFmpeg-9.0-zu-Treiber-Mismatch:**
   - FFmpeg 9.0.2 verlangt NVENC SDK `13.1` (Treiber `>= 610.00`), installiert ist Treiber `565.90` (NVENC `12.2`). Ein FFmpeg-7.1-Binary (NVENC `12.2`) oder ein NVIDIA-Treiber-Update schaltet `h264_nvenc` auf der RTX A4500 sofort frei.

### 4.4 Realistischer Pfad auf ~3–6 Sekunden pro 6s-9:16-MP4 (100 % identische 2.5D-Qualität)
- **Stufe 1 — Reines FFmpeg-Tuning in `worker_composite_layers.py` (~27s → ~6–8s, geringster Eingriff):**
  1. Schatten per `split=2` vom bereits decodierten/skalierten Sprite-Stream abzweigen statt zweitem `-i` Input (**halbiert WebP-Decode sofort**).
  2. Kamera-Node invertieren: Zuerst dynamisches Quell-Rechteck auf dem `2560×1440`-Canvas croppen (bzw. `zoompan`/Subpixel-Crop) und erst das kleine Rechteck auf `1440×2560` skalieren (**eliminiert den 70-MP-Upscale**), plus Off-Screen-Layer per Kamera-Frustum-Culling vorab verwerfen.
  3. Input-Decoding parallelisieren (`-threads 2` pro aktivem Stream / Trim auf `[ts, te]` via `-start_number` + `-frames:v` für alle Sequenzen, nicht nur Loops) + Audio-Mix direkt in denselben FFmpeg-Aufruf falten + `h264_nvenc` aktivieren (FFmpeg 7.1 Binary oder Treiber-Update, Probe-Auflösung `256x256` statt `64x64`).
- **Stufe 2 — GPU-2.5D-Compositor auf der vorhandenen NVIDIA RTX A4500 (`moderngl` oder `torch`/CUDA → `h264_nvenc` Pipe: ~2.0–4.0s):**
  - Nur die tatsächlich sichtbaren ~180 Einzel-Frames der aktiven Action-Segmente parallel per ThreadPool (`libwebp`/`Pillow-SIMD`/`OpenCV`) decodieren (~0.8–1.2s, mit LRU-RAM/VRAM-Cache für wiederholte Standard-Actions wie `idle`/`fast_run` `< 0.2s`).
  - Auf der RTX A4500 direkt im Ziel-Viewport `1440×2560` per instanced Alpha-Quads rendern (Master-Plate + 55°-Squash-Shadow + Sprite + Net-Wobble + UI-Layer kosten in OpenGL/CUDA `< 2 ms/Frame` = `~0.35s` für 180 Frames) und per `stdin`-Pipe direkt an `ffmpeg -c:v h264_nvenc` inkl. Audio-Spur übergeben (**100 % identische 2.5D-Sprites, Schatten, Z-Order und Unschärfefreiheit**).

---

## 5. WELT-METER-SCHICHT & 2.5D-PROJEKTIONS-SAUBERKEIT

### 5.1 Gekürztes Struktur-Schema (`timeline.json` & `composite.json`, Keys & Typen)

#### `timeline.json`
```json
{
  "timeline_id": "str",
  "world": {
    "view_id": "str",
    "original_view_id": "str",
    "goal_side": "str",
    "is_away_goal": "bool",
    "weather": "str"
  },
  "render": {
    "fps": "int",
    "duration_sec": "float",
    "out_name": "str",
    "player_scale": "float",
    "goal_side": "str",
    "is_away_goal": "bool",
    "focus_team": "str",
    "match_context": {
      "home_team": "str",
      "away_team": "str"
    },
    "match_folder": "str",
    "goal_event": {
      "is_goal": "bool",
      "t_shot": "float",
      "t_goal": "float",
      "target": "str",
      "is_rebound": "bool",
      "is_deflected": "bool",
      "t_post": "null",
      "t_deflect": "float",
      "shot_modifier": "str",
      "scoring_team": "str",
      "scorer_id": "str",
      "scoring_player": "str",
      "distance_m": "float",
      "finish_label": "str"
    },
    "aspect_ratio": "str",
    "view_id": "str",
    "home_team": "str",
    "away_team": "str",
    "attacking_team": "str",
    "playbook_type": "str",
    "badge_mode": "str",
    "overlay": {
      "style": "str",
      "show_formation": "bool",
      "show_clock": "bool",
      "show_score": "bool",
      "show_flags": "bool",
      "show_team_names": "bool",
      "badge_mode": "str"
    },
    "preview_png": "bool",
    "preview_sec": "float"
  },
  "entities": [
    {
      "entity_id": "str",
      "entity_type": "str",
      "player_id": "str",
      "club_id": "str",
      "kit_id": "str",
      "view": "str",
      "spawn_anchor": "null",
      "spawn_offset": {
        "x": "float",
        "y": "float"
      },
      "scale_mul": "float",
      "z_index": "float",
      "use_projection_scale": "bool",
      "actions": [
        "dict(6 keys)"
      ]
    }
  ],
  "props": [
    {
      "prop_entity_id": "str",
      "prop_id": "str",
      "prop_mode_id": "str",
      "src": "str",
      "z_index": "float",
      "use_projection_scale": "bool",
      "scale_factor": "float",
      "mode_timeline": [
        "dict(5 keys)"
      ]
    }
  ],
  "camera_track": [
    {
      "t": "float",
      "x": "float",
      "y": "float",
      "zoom": "float",
      "ease": "str",
      "continuous_follow": "bool"
    }
  ],
  "audio_settings": {
    "enabled": "bool",
    "ambient_volume": "float",
    "sfx_volume": "float",
    "commentary_enabled": "bool",
    "commentary_volume": "float",
    "is_muted": "bool"
  },
  "duration_sec": "float",
  "goal_event": {
    "is_goal": "bool",
    "t_shot": "float",
    "t_goal": "float",
    "target": "str",
    "is_rebound": "bool",
    "is_deflected": "bool",
    "t_post": "null",
    "t_deflect": "float",
    "shot_modifier": "str",
    "scoring_team": "str",
    "scorer_id": "str",
    "scoring_player": "str",
    "distance_m": "float",
    "finish_label": "str"
  },
  "metadata": {
    "t_deflect": "float",
    "t_wall": "float"
  },
  "camera_mode": "str",
  "compensate_target_depth": "bool",
  "playbook": "dict(Playbook mirror)",
  "ui_elements": [
    {
      "type": "str",
      "sub_type": "str",
      "src": "str",
      "x": "str",
      "y": "str",
      "scale_w": "str",
      "scale_h": "str",
      "loop": "bool"
    }
  ],
  "commentary": {
    "cue_id": "str",
    "text": "str",
    "template_key": "str",
    "t_start": "float",
    "duration_sec": "float",
    "volume": "float",
    "src": "str",
    "rel_path": "str",
    "description": "str"
  }
}
```

Bei 9:16-Spielszenen mit Ball verfolgt die virtuelle Kamera (`broadcast_camera.py`)
standardmäßig den aufgelösten Balltrack während der Live-Phase (`0 .. t_goal + 0.35s`)
und übergibt nach dem Tor-Impact nahtlos an den bühnenbegrenzten Jubel-Schwenk
(`continuous_follow` auf den Torschützen). `camera_track` enthält geglättete,
bühnenbegrenzte `x`-/`y`-Mittelpunkte und Zoomwerte; `camera_track_source: virtual_broadcast`
kennzeichnet diesen Track als verbindlich (inkl. Fallback auf `render.duration_sec` für
Ecken/Standards). Open-Play-Steps und Player-Actions unterstützen `camera_focus`
(`auto`, `ball`, `actor:<player_id>`, `goal`) und optional `camera_zoom`. Bei
gleichzeitigem Pass und Empfängerlauf hat ein expliziter Pass-Fokus Vorrang;
andernfalls gilt der Empfänger-Fokus. `camera_mode: static` und die Aufstellungskamera
bleiben explizite Ausnahmen. HUD-Elemente werden erst nach dem Kamera-Viewport aufgebracht.
Für die Restverteidigung in `open_play` stellt `engine/pipeline/resolvers/defense_behavior.py`
4 deterministische Verhaltensmodelle (`none`, `compact_back4`, `low_block`, `high_press_recovery`)
inkl. `defense_line_offset_m` bereit; aktive Zweikämpfe bleiben exklusiv in `player_tracks`/`tackle`.

#### `composite.json`
```json
{
  "fps": "int",
  "duration_sec": "float",
  "canvas": {
    "w": "int",
    "h": "int"
  },
  "view": "str",
  "goal_side": "str",
  "home_club": "str",
  "bg": {
    "src": "str",
    "loop": "bool"
  },
  "layers": [
    {
      "name": "str",
      "png": "str",
      "src": {
        "type": "str",
        "png": "str"
      },
      "t_start": "float",
      "t_end": "float",
      "placement": {
        "kind": "str",
        "scale_mul": "float",
        "scale_y": "float",
        "use_projection_scale": "bool",
        "width": "int",
        "height": "int",
        "anchor": "str",
        "colorchannelmixer": "str",
        "alpha": "float"
      },
      "anim": {
        "pos": "list[1]",
        "wobble": "dict(3 keys)"
      }
    }
  ],
  "global_anchor": {
    "x": "float",
    "y": "float"
  },
  "shadow_defaults": {
    "shadow_squash": "float",
    "shadow_y_offset": "float"
  },
  "out_mp4": "str",
  "camera": {
    "w": "int",
    "h": "int",
    "anim": {
      "pos": [
        "dict(4 keys)"
      ],
      "zoom": [
        "dict(3 keys)"
      ]
    },
    "compensate_target_depth": "bool",
    "mode": "str",
    "player_projection": {
      "y_far": "float",
      "y_near": "float",
      "scale_far": "float",
      "scale_near": "float"
    }
  },
  "ui_elements": [
    {
      "type": "str",
      "sub_type": "str",
      "src": "str",
      "x": "str",
      "y": "str",
      "scale_w": "str",
      "scale_h": "str",
      "loop": "bool"
    }
  ],
  "audio": [
    {
      "cue_id": "str",
      "src": "str",
      "rel_path": "str",
      "t_start": "float",
      "timestamp_ms": "int",
      "volume": "float",
      "description": "str"
    }
  ],
  "audio_mix": {
    "cue_count": "int",
    "filter_complex": "str"
  }
}
```

### 5.2 Nüchterne Bewertung: Trennung Welt-Meter (`lx, ly, altitude`) vs. 2.5D-Kamera-Pixel

**Was bereits sauber getrennt ist (~55 % der Pipeline):**
- **Ingest & Koordinaten-Normierung (`event_ingest.py:165-218`):** Alle externen Feeds (`statsbomb_120_80`, `normalized_100`) werden verlustfrei in kanonische FIFA-Meter `lx ∈ [-52.5, +52.5]`, `ly ∈ [-34.0, +34.0]` überführt.
- **Homographie-Kern (`engine/pipeline/core/pitch.py`):** `Pitch.logical_to_screen(lx, ly)` und `screen_to_logical(sx, sy)` kapseln die 2D-Bodenebene ($Z=0$) exakt über kalibrierte OpenCV-3×3-Homographien.
- **360-Tracking-Mathematik (`freeze_frame_resolver.py:194-548`):** Hungarian Matching, `9.5 m/s` Speed-Gate und `enforce_pairwise_actor_separation` (`2.4m`) rechnen rein in Welt-Metern.
- **Bodenpunkt vs. Bildhöhe im Compositor (`worker_composite_layers.py:659, 1298-1317`):** `ground_y` (Rasenkontaktpunkt) steuert Tiefenskalierung (`scale_from_y`) und Fuß-/Ballschatten, während `y` die visuelle 2.5D-Bildposition inkl. Flughöhe trägt.

**Wo Resolver heute noch direkt Pixel statt Meter (`lx, ly, z_m`) mischen (Entkopplungs-Bedarf für sauberes Multi-Cam-2.5D):**
1. **`timeline.json` speichert Screen-Pixel statt Welt-Koordinaten:** `entities[].spawn_offset`, `actions[].routes` und `props[].mode_timeline[].anim.pos` enthalten bereits projizierte `2560×1440`-Pixel. Dadurch muss `pitch.py:transform_timeline_between_views()` (`L625-779`) nachträglich `screen → logical → screen` zurückrechnen — und kopiert dabei in `pitch.py:751-758` die Ballhöhe `h = gy - by` **unskaliert in Pixeln** zwischen Views, obwohl `pixels_per_meter_z` in `front_view` (`~34.86 px/m`) fast **doppelt so groß** ist wie in `side_view` (`17.87 px/m`)!
2. **Frühe Pixel-Konvertierung & Pixel-Geschwindigkeiten in `open_play_steps.py`:**
   - Jeder Step ruft sofort am Eingang `resolve_pos_to_screen()` auf (`L790, 865, 1741, 1943, 2510`).
   - Flugzeiten und Laufgeschwindigkeiten hängen an Bildpixeln statt Metern (`dist_px / 650.0` in `L1854, 2110`; `speed * 28.0 px/s` in `L876, 2530`; Gap-Deadzone `<= 25.0px` in `L676`) — derselbe 20m-Pass oder 22m-Schuss dauert je nach Perspektiven-Verkürzung unterschiedlich lang.
   - Harte Pixel-Offsets in Deflection (`±35px / -15px` Slide, `-20px` Kniehöhe, `145px` Bogenlampen-Apex in `L2194, 2216-2217, 2275`), Rebound (`post_margin = 65px`, Fallback `(1120, 780)` in `L1848, 1895`) und Jubellauf (`run_dx = ±245px` vs. `run_dy = 75px` in `L3228, 3239`).
3. **Stark verzweigter Pixel-Code in `gk_resolver.py` & `shot_resolver.py`:**
   - `gk_resolver.py` enthält dutzende `if is_side_view: ... else: ...`-Blöcke mit Pixel-Schwellen (`_short_thresh = 150px`, `_step_px_nominal = 28px`, `fwd_pitch_x = ±65px`, `max_up = -110px`, `perspective_scale * 0.4` in `L2227, 2248, 2473, 2580, 2675`).
   - `shot_resolver.py` mischt `zenith_meters` mit hart kodiertem `pixels_per_meter_z = 17.87` (`side_view`, `L99`) und festen Pixel-Abprallvektoren (`bounce_out_x = 320px / 180px`, `goal_center_x = 1280 / 152 / 2400` in `L131-145`).
4. **2D-Pixel-Korridore & View-spezifische Z-Magie (`ambient_actors.py`, `timeline_to_composite.py`):**
   - `ambient_actors.py:197` verschiebt Bystander in Screen-Pixeln (`min_dist_px = 90`, `min_sy = 718`).
   - `timeline_to_composite.py:1042-1073, 1318-1330` nutzt view-spezifische Pixel-Schwellen (`pos_x <= 460 / >= 2090`, `ground_y < 825.0`, `abs(px - bx) <= 55.0`, Kopfhöhe `135.0px`) für Painter's Z-Sorting.

> **Architektur-Fazit für das externe Sparring:** Der sauberste Hebel ist eine kanonische **Welt-Trajektorien-Zwischenschicht `(lx, ly, z_m)` in Metern + Sekunden** für alle Resolver (Ball, Stürmer, Verteidiger-Block, GK-Aufsetzpunkt, Jubelpfad, Korridor-Checks) und eine **einzige zentrale 2.5D-Kamera-Projektionsstufe `project_world_to_view(lx, ly, z_m, view_ctx)`**, die `x_px, y_px, ground_y_px` sowie den lokalen vertikalen Maßstab `px_per_meter_z(lx, ly)` aus der Kamera-Homographie ableitet.
