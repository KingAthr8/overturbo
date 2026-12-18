# OverTurbo — Technisches Architektur-Briefing & Code-Snapshot

- **Generiert am:** `2026-12-18 17:09` via `tools/export_arch_briefing.py` (Read-Only-Code-Extrakt, kein Rendering)
- **Architektur-Leitplanke:** 2.5D-Sprite- & Homographie-Engine: vorgerenderte 8-Wege-Blender-Sprites (WebP, Fallback PNG) auf `2560×1440`-Stadion-Plates, Ausspielung als `1440×2560` (9:16) bzw. `2560×1440` (16:9). Views: `front_view`, `side_view` (Home & Away), `goal_review`.
- **Lebendes Manifest:** `docs/handover.md` · **Vertrag:** `docs/composite_contract_v1.md` · **Historie:** `docs/changelog.md`

---

## 1. SYSTEM- & REPO-INVENTAR

### 1.1 Tests & letzte Commits
- **Test-Dateien (`tests/test_*.py`):** `92` Module, **`746` gesammelte Pytest-Cases** (`pytest --collect-only`; Ergebnis eines Laufs bitte immer frisch via `pytest` prüfen)
- **Versionshistorie-Quelle:** `git log` (Branch `feat/stylized-appearance`)
  1. `cd3eec5` (2026-12-18) — feat(freekick): move rebound controls inline, sync GK catch to contact_frame & add defender anti-jitter
  2. `728bbc3` (2026-12-18) — fix(freekick): wire saved/rebound/miss outcomes, auto-bot shot corridor & Act-3 wall_jump freeze
  3. `8109f32` (2026-12-18) — fix(deadball): enforce cross-view SSOT for passive players and 9.15m clearance in 3-act free_kick
  4. `696dae8` (2026-12-18) — fix(freekick): project side_view wall on ground plane, re-enforce 9.15m clearance & tighten Act-1 zoom
  5. `ea7190f` (2026-12-18) — fix(deadball): add SSOT free_kick run-up, 9.15m clearance, attack support bots & post-goal zoom timing

### 1.2 Kernmodule (`engine/pipeline/`, Compositor, API & CLI)

| Modulpfad | Zeilen | Haupt-Einstiegspunkte & Signaturen |
|---|---:|---|
| `engine/pipeline/audio_helpers.py` | 99 | `resolve_player_display_name(player_id, players_dir)` (L12), `generate_intro_text(shooter_name, distance)` (L27), `generate_outcome_text(is_goal, gk_name)` (L33), `get_audio_duration(mp3_path, ffprobe_cmd)` (L41) |
| `engine/pipeline/broadcast_camera.py` | 198 | `build_broadcast_camera(timeline, pitch, zoom_multiplier)` (L95) |
| `engine/pipeline/core/action_hubs.py` | 275 | `get_action_hubs(action_id)` (L71), `resolve_bridge_action(from_action_id, to_action_id)` (L79), `insert_hub_bridges_into_actions(actions, is_goalkeeper, default_view)` (L129), `insert_hub_bridges_into_timeline(tl)` (L249) |
| `engine/pipeline/core/action_library.py` | 674 | `compute_face_sha256(filepath, length)` (L11), `class ActionAssetMissingError` (L28), `load_action_library_manifest(manifest_path)` (L40), `normalize_role(role)` (L52) |
| `engine/pipeline/core/action_optimizer.py` | 271 | `load_asset_format_config(config_path)` (L15), `is_valid_webp_file(filepath)` (L39), `optimize_frame(src_path, dst_path, quality, lossless, ...)` (L60), `optimize_camera_dir(cam_dir, remove_png, quality, lossless, ...)` (L145) |
| `engine/pipeline/core/audio_director.py` | 528 | `resolve_ffmpeg_and_ffprobe(paths_cfg)` (L23), `ensure_transition_whoosh_asset(project_root)` (L76), `build_3act_master_audio_plan(tl_act12, tl_act3, meta, dur_act12, ...)` (L131), `build_lineup_master_audio_plan(total_dur, view_switches, commentary_wav, project_root, ...)` (L320) |
| `engine/pipeline/core/audio_sfx.py` | 1279 | `get_custom_audio_dir(project_root, custom_audio_dir)` (L70), `resolve_audio_asset_path(cue_name, default_rel_path, project_root, custom_audio_dir)` (L95), `load_audio_sfx_config(config_path, project_root)` (L125), `class OnePoleLP` (L141) |
| `engine/pipeline/core/background.py` | 135 | `resolve_background(world, paths_cfg)` (L6), `load_background_config(view_id, paths_cfg)` (L100), `list_background_views(paths_cfg)` (L121) |
| `engine/pipeline/core/celebration_closeup.py` | 1729 | `resolve_club_palette(club_id, project_root)` (L120), `load_player_celebration_prefs(club_id, player_id, project_root)` (L213), `resolve_scorer_closeup_sprite(assets_root, club_id, kit_id, player_id, ...)` (L260), `compute_sprite_alpha_bbox(sample_files)` (L367) |
| `engine/pipeline/core/commentary_director.py` | 972 | `number_to_german_words(n)` (L34), `load_pronunciation_dict(project_root)` (L49), `resolve_club_callout(club_id, pron)` (L64), `resolve_player_pronunciation(player_id, display_name, pron, project_root)` (L72) |
| `engine/pipeline/core/common.py` | 278 | `load_json(path)` (L29), `save_json(path, data)` (L36), `require(d, key, ctx)` (L41), `normalize_view_id(view_id)` (L47) |
| `engine/pipeline/core/composite_builder.py` | 82 | `build_composite_job(timeline, template_cfg, bg_ctx, layers)` (L38) |
| `engine/pipeline/core/director_overrides.py` | 870 | `class DirectorOverrideRequest` (L29), `parse_action_formula(formula, roster, club_id, project_root)` (L197), `apply_director_overrides(base_event, overrides, fixture_ctx)` (L333), `build_director_override_playbook(base_event, overrides, fixture_ctx, project_root)` (L494) |
| `engine/pipeline/core/director_prefill.py` | 648 | `load_sportmonks_fixture_cached(fixture_id, source, project_root)` (L51), `build_sequencer_tracks_from_playbook(pb_dict, project_root)` (L141), `ensure_distinct_corner_cast(pb_dict, project_root)` (L469), `build_director_hydration_payload(fixture_data, team_sprite_overrides, view, aspect_ratio, ...)` (L526) |
| `engine/pipeline/core/event_ingest.py` | 2277 | `load_event_mapping_config(config_path, project_root)` (L348), `class MatchEventPayload` (L367), `normalize_club_id(team_id, project_root)` (L610), `resolve_broadcast_target_goal_side(period, is_home_team, explicit_side)` (L883) |
| `engine/pipeline/core/goal_review_assets.py` | 194 | `load_club_stadium_colors(club_id, project_root)` (L49), `build_tinted_crowd_for_club(club_id, project_root, force, bokeh_radius, ...)` (L102) |
| `engine/pipeline/core/goal_review_replay.py` | 683 | `build_goal_review_replay_camera_track(t_goal_rel, replay_src_duration, tl_gr, start_zoom, ...)` (L44), `build_deadball_3act_timelines(playbook_data, base_out_name, eff_face_mode)` (L346), `build_3act_stitch_ffmpeg_cmd(ffmpeg_exe, act12_mp4, act3_mp4, final_mp4, ...)` (L630) |
| `engine/pipeline/core/live_ingest_helpers.py` | 435 | `parse_match_clock(time_str, default_minutes)` (L32), `format_match_minute_badge(time_str, default_minutes)` (L101), `build_scoreboard_clock_drawtext(time_str, default_minutes)` (L107), `normalize_display_overrides(raw)` (L145) |
| `engine/pipeline/core/live_watcher.py` | 1718 | `class LiveWatcherConfig` (L57), `make_goal_key(fixture_id, ev)` (L129), `class LiveMatchdayWatcher` (L264), `class LiveMatchdaySimulator` (L1611) |
| `engine/pipeline/core/matchday_ssot.py` | 481 | `get_locally_cached_clubs(project_root)` (L65), `get_cached_club_players(club_id, project_root)` (L87), `clamp_player_to_cached_roster(player_id, club_id, is_gk, project_root, ...)` (L103), `sanitize_lineup_to_cached(lineup, club_id, project_root)` (L129) |
| `engine/pipeline/core/pitch.py` | 1239 | `get_camera_px_per_meter_at_screen_y(view_id, y_ground)` (L30), `get_3d_camera_projection_cfg(view_id, is_prop)` (L78), `class Pitch` (L110), `get_pitch_for_view(view_id, goal_side, paths_cfg)` (L450) |
| `engine/pipeline/core/player_segments.py` | 738 | `compute_deterministic_phase_offset(player_id, action_id, frame_count)` (L13), `compute_sprite_scale_norm_factor(action_out_dir, club_id, kit_id, player_id)` (L256), `build_player_layers(entity, sequence, initial_pos, anchors, ...)` (L313) |
| `engine/pipeline/core/props_resolver.py` | 385 | `load_cfg(cfg_dir, cfg_id)` (L11), `resolve_anchor(bg_ctx, name)` (L18), `spawn_offset(prop_ref)` (L26), `const_pos(x, y, duration_sec)` (L31) |
| `engine/pipeline/core/sportmonks_connector.py` | 1508 | `fetch_sportmonks_fixture(fixture_id, token, includes, timeout_sec, ...)` (L81), `fetch_sportmonks_inplay(timeout, token, includes, max_retries, ...)` (L132), `resolve_team_sprite_club(team_name, team_sprite_overrides, project_root, avoid_club)` (L321), `sportmonks_fixture_to_goal_records(fixture_data, team_sprite_overrides, view, aspect_ratio, ...)` (L963) |
| `engine/pipeline/core/statsbomb_connector.py` | 696 | `class StatsBombConnector` (L132) |
| `engine/pipeline/core/tactical_ambient.py` | 848 | `is_counter_play_pattern(playbook)` (L22), `is_in_shooter_sightline(lx, ly, shot_l, direction, ...)` (L72), `enforce_world_anti_clumping(lx, ly, occupied_world, corridors_world, ...)` (L198), `build_unified_ambient_world_plan(playbook, playbook_type, density, goal_x, ...)` (L333) |
| `engine/pipeline/core/vector_math.py` | 434 | `load_vector_math_config(project_root)` (L22), `resolve_actor_view_from_vectors(pos_start, pos_end, camera_view, look_at_pos, ...)` (L45), `compute_lead_pass_target(receiver_start, receiver_vel_vec, ball_start, pass_speed_px_s, ...)` (L173), `project_3d_ball_to_canvas(x_pitch, y_pitch, z_height, scale_z)` (L234) |
| `engine/pipeline/core/webp_compat.py` | 132 | `webp_has_vp8l_alpha(path)` (L27), `ensure_ffmpeg_safe_sprite_path(png_or_pattern, start_number, project_root, max_workers)` (L78) |
| `engine/pipeline/multiview_projection.py` | 372 | `project_timeline_to_view(master_timeline, target_view)` (L148) |
| `engine/pipeline/physics/ball_physics.py` | 1325 | `load_action_ball_foil(action_path)` (L7), `get_contact_anchor(contact, view_name, anchors_by_view)` (L43), `get_action_view_offset(action_cfg_or_path, view_name, fallback_offsets, action_id)` (L156), `get_dribble_step_state(f_cycle, contacts_list, cycle_frames)` (L272) |
| `engine/pipeline/physics/net_wobble.py` | 461 | `get_net_wobble_zone(target_name)` (L122), `smoothstep(edge0, edge1, x)` (L139), `build_boundary_clamping_mask(crop_w, crop_h, crop_x1, crop_y1, ...)` (L145), `generate_zone_sequence(net_crop, crop_x1, crop_y1, zone_cfg, ...)` (L173) |
| `engine/pipeline/physics/player_physics.py` | 201 | `load_player_config(player_id, project_root)` (L36), `get_player_scale(y_ground, bg_ctx, player_cfg, explicit_scale_mul, ...)` (L68), `get_gk_spawn_y(anchors)` (L155), `get_player_speed(role, bg_ctx)` (L176) |
| `engine/pipeline/physics/prop_physics.py` | 20 | `get_prop_base_scale(render_defaults, bg_ctx)` (L4) |
| `engine/pipeline/playbook_helpers.py` | 1928 | `init_base_timeline(playbook, duration_sec, view_id)` (L11), `calculate_sideline_target_x(bg_ctx, run_dir, player_y, padding)` (L73), `get_camera_preset(view_id, style, paths_cfg, default_fallback)` (L133), `calculate_smart_camera_framing(ball_x, ball_y, target_x, target_y, ...)` (L153) |
| `engine/pipeline/playbook_models.py` | 1156 | `class OverlayConfig` (L39), `class AudioConfig` (L51), `class CommentaryMetadata` (L61), `class MatchContext` (L66) |
| `engine/pipeline/playbook_to_timeline.py` | 528 | `normalize_playbook_payload(playbook_data)` (L24), `generate_timeline_from_playbook(playbook_data)` (L169) |
| `engine/pipeline/resolvers/ambient_actors.py` | 2225 | `load_ambient_patterns_config(project_root)` (L30), `inject_ambient_actors(timeline, playbook, pitch, bg_ctx)` (L618) |
| `engine/pipeline/resolvers/attack_support.py` | 226 | `build_corner_attack_support_entities()` (L35) |
| `engine/pipeline/resolvers/corner_timeline.py` | 2480 | `build_corner_timeline(playbook, pitch, view_id, bg_ctx)` (L48) |
| `engine/pipeline/resolvers/deadball_wall.py` | 320 | `resolve_default_wall_count(delivery_type, dist_to_goal_m, wall_count)` (L30), `compute_wall_jump_timing(t_kick, flight_dur, dist_m)` (L51), `compute_wall_geometry(pitch, ball_screen_xy, target_screen_xy, num_wall)` (L62), `resolve_cached_wall_players(requested_wall, def_team, def_kit, wall_view, ...)` (L118) |
| `engine/pipeline/resolvers/defense_behavior.py` | 858 | `normalize_defense_behavior_model(value, default)` (L33), `clamp_defense_line_offset(value)` (L42), `build_corner_defense_entities()` (L127), `build_defense_behavior_entities()` (L375) |
| `engine/pipeline/resolvers/freekick_timeline.py` | 2357 | `build_freekick_timeline(playbook, pitch, view_id, bg_ctx)` (L37) |
| `engine/pipeline/resolvers/freeze_frame_resolver.py` | 1215 | `extract_freeze_frame_snapshots(playbook, coord_system, target_goal_side)` (L42), `match_freeze_frames_hungarian(points_t0, points_t1, dt, max_speed_mps)` (L194), `build_trajectories_with_zero_popin(snapshot_t0, snapshot_t1, dt, teammate)` (L255), `assign_tactical_roster(trajectories, club_id, kit_id, project_root, ...)` (L319) |
| `engine/pipeline/resolvers/gk_resolver.py` | 3178 | `gk_pov_screen_sign(action_name, is_away_goal)` (L59), `resolve_gk_action(target_side, is_high, is_goal, is_front, ...)` (L130), `apply_choreography_template(template_name, ctx, fps)` (L223), `get_goalline_slope_dx_dy(bg_ctx, is_away_goal)` (L262) |
| `engine/pipeline/resolvers/lineup_timeline.py` | 984 | `get_formation_positions(formation, side)` (L10), `build_lineup_timeline(playbook, pitch, view_id, bg_ctx, ...)` (L148), `get_or_create_name_badge(player_name, badges_dir, number, club_color, ...)` (L199), `build_lineup_front_view(playbook, timeline, pitch, view_id, ...)` (L310) |
| `engine/pipeline/resolvers/open_play_primitives.py` | 2178 | `get_vertical_px_per_meter(ground_y, ctx)` (L74), `compute_ballistic_arc_params(dist_m, px_per_m, mode, explicit_flight_dur, ...)` (L100), `resolve_face_the_ball_view(player_pos, ball_pos)` (L217), `apply_face_the_ball_to_idle_actions(entities, ball_keyframes)` (L325) |
| `engine/pipeline/resolvers/open_play_resolver.py` | 2689 | `load_open_play_timing(project_root)` (L33), `load_action_contact_timing(project_root, player_id, action_id, view_id)` (L94), `load_turn_anchors(project_root, action_id, view_id)` (L179), `resolve_available_action_view(project_root, player_id, action_id, requested_view)` (L214) |
| `engine/pipeline/resolvers/open_play_steps.py` | 7842 | `resolve_pos_to_screen(pos_val, pitch, default_pos)` (L52), `resolve_actor_id(actor_name, playbook, default_role)` (L70), `prepare_tackle_handoffs(steps, pitch, playbook, min_distance_m)` (L98), `class StepContext` (L190) |
| `engine/pipeline/resolvers/penalty_timeline.py` | 1132 | `build_penalty_timeline(playbook, pitch, view_id, bg_ctx)` (L16) |
| `engine/pipeline/resolvers/referee_resolver.py` | 80 | `load_referee_settings()` (L19), `resolve_referees(timeline, pitch, view_id, bg_ctx, ...)` (L27) |
| `engine/pipeline/resolvers/shot_helpers.py` | 348 | `class GoalBasis2D` (L30), `resolve_ball_target(target_lower, is_away_goal, goal_targets, gk_behavior, ...)` (L56), `resolve_placeholders(obj, vars_dict)` (L306), `calculate_shot_flight_duration(distance_meters, traj_cfg, fallback_duration, min_duration, ...)` (L328) |
| `engine/pipeline/resolvers/shot_resolver.py` | 1058 | `resolve_shot_physics(playbook, shot_context, ball_impact, bg_ctx, ...)` (L7) |
| `engine/pipeline/resolvers/ui_resolver.py` | 2386 | `resolve_club_short_code(club_id, project_root)` (L31), `load_ui_config(config_name, base_dir)` (L132), `resolve_template(data, context)` (L142), `get_contained_dims(img_path, max_box)` (L154) |
| `engine/pipeline/timeline_to_action.py` | 246 | `resolve_ssot_player_cfg_path(project_root, players_dir, player_id, club_id)` (L19), `load_json(path)` (L54), `save_json(path, data)` (L59), `require(d, key, ctx)` (L65) |
| `engine/pipeline/timeline_to_composite.py` | 2207 | `calculate_scene_depth(ground_y, view_id, pos_x, is_away, ...)` (L1166), `generate_composite_job(timeline, paths_cfg)` (L1625), `main()` (L2170) |
| `engine/worker_composite_layers.py` | 2479 | `load_json(path)` (L24), `norm_path(p)` (L29), `ensure_exists(path, msg)` (L33), `get_optimal_encoder_args(ffmpeg_cmd, job, paths)` (L42) |
| `engine/ffmpeg_expr.py` | 205 | `escape_ffmpeg_text(text)` (L7), `safe_expr(expr)` (L19), `piecewise(keys, field, time_var)` (L43), `build_scale_from_y_expr(y_expr, scale_cfg, default_expr)` (L156) |
| `api/main.py` | 2842 | `get_default_face_mode(override)` (L89), `resolve_colab_input_dir(explicit_dir)` (L136), `class SQLiteJobStore` (L152), `class NoCacheStaticFiles` (L207) |
| `tools/scene_lab.py` | 417 | `list_scenarios()` (L47), `fetch_bundesliga_matches()` (L75), `load_scenario(scenario_id)` (L127), `parse_cli_override_value(raw_val)` (L140) |
| **Gesamt (Kernmodule)** | **65749** | |

**Größte Module:** `engine/pipeline/resolvers/open_play_steps.py` (7842), `engine/pipeline/resolvers/gk_resolver.py` (3178), `api/main.py` (2842), `engine/pipeline/resolvers/open_play_resolver.py` (2689), `engine/pipeline/resolvers/corner_timeline.py` (2480)

### 1.3 Ausgewählte Action-Configs (`config/actions/`, 68 aktive JSONs ohne `_archived`)

| Action-Config | FPS | Frames | `contact_frame` | Hubs (`start → end`) | Cams (JSON) | Gerenderte Spieler (Assets) |
|---|---:|---:|---|---|---:|---|
| `defense/block_chest_turn_l.json` | 30.0 | `1..43` | 12 | `HUB_IDLE → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `defense/block_chest_turn_r.json` | 30.0 | `1..43` | 12 | `HUB_IDLE → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `defense/jockey_defend.json` | 30.0 | `1..20` | — *(fehlt)* | `HUB_IDLE → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `defense/jump_block.json` | 30.0 | `1..30` | — *(fehlt)* | `HUB_RUN → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `defense/slide_tackle.json` | 30 | `1..54` | 18 | `HUB_RUN → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `defense/wall_jump.json` | 30.0 | `1..40` | — *(fehlt)* | `HUB_IDLE → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `gk/gk_jump_catch_l.json` | 30.0 | `1..98` | 34 | `HUB_GK → GROUND_GK` | 8 | `18` Spieler × `8 (webp)` |
| `gk/gk_jump_catch_r.json` | 30.0 | `1..98` | 34 | `HUB_GK → GROUND_GK` | 8 | `18` Spieler × `8 (webp)` |
| `gk/gk_jump_l.json` | 30.0 | `1..98` | 34 | `HUB_GK → GROUND_GK` | 8 | `18` Spieler × `8 (webp)` |
| `gk/gk_jump_r.json` | 30.0 | `1..98` | 34 | `HUB_GK → GROUND_GK` | 8 | `18` Spieler × `8 (webp)` |
| `locomotion/bind_ground_to_idle.json` | 30.0 | `1..12` | — *(fehlt)* | `GROUND_FIELD → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/bind_ground_to_run.json` | 30.0 | `1..12` | — *(fehlt)* | `GROUND_FIELD → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/bind_idle_to_run.json` | 30.0 | `1..8` | — *(fehlt)* | `HUB_IDLE → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/bind_run_to_idle.json` | 30.0 | `1..8` | — *(fehlt)* | `HUB_RUN → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/fast_run.json` | 30.0 | `1..17` | 5 | `HUB_RUN → HUB_RUN` | 8 | `373` Spieler × `8 (webp)` |
| `locomotion/fast_turn_180.json` | 30.0 | `1..21` | — *(fehlt)* | `HUB_RUN → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/get_tackled.json` | 30 | `1..49` | — *(fehlt)* | `HUB_RUN → GROUND_FIELD` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/jog.json` | 30.0 | `1..26` | 7 | `HUB_RUN → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/receive_l.json` | 30.0 | `1..30` | 15 | `HUB_RUN → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/receive_r.json` | 30.0 | `1..30` | 15 | `HUB_RUN → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/turn_to_run_l.json` | 30.0 | `1..30` | — *(fehlt)* | `HUB_IDLE → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `locomotion/turn_to_run_r.json` | 30.0 | `1..30` | — *(fehlt)* | `HUB_IDLE → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `passive/disappointed.json` | 30 | `1..93` | — *(fehlt)* | `HUB_IDLE → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `passive/idle.json` | 24 | `1..20` | — *(fehlt)* | `HUB_IDLE → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `shoots/free_kick_l.json` | 30 | `1..46` | 23 | `HUB_IDLE → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `shoots/free_kick_r.json` | 30 | `1..46` | 23 | `HUB_IDLE → HUB_IDLE` | 8 | `355` Spieler × `8 (webp)` |
| `shoots/header.json` | 30.0 | `1..72` | 30 | `HUB_RUN → HUB_RUN` | 8 | `355` Spieler × `8 (webp)` |
| `shoots/volley_l.json` | 30.0 | `1..32` | 15 | `HUB_IDLE → HUB_IDLE` | 8 | `321` Spieler × `8 (webp)` |
| `shoots/volley_r.json` | 30.0 | `1..32` | 15 | `HUB_IDLE → HUB_IDLE` | 8 | `321` Spieler × `8 (webp)` |

---

## 2. DEADBALL- & 3-ACT-MODULKARTE (live aus dem Code)

| Modul | Symbol | Zeile | Modulgröße | Rolle |
|---|---|---:|---:|---|
| `engine/pipeline/resolvers/open_play_steps.py` | `resolve_corner_kick_step` | 2086 | 7842 | Ecke im Sequencer (Kontakt-Anker, Anlauf, Flanke) |
| `engine/pipeline/resolvers/open_play_steps.py` | `resolve_free_kick_step` | 2161 | 7842 | Freistoß `direct_shot` / `cross` inkl. Mauer |
| `engine/pipeline/resolvers/open_play_steps.py` | `_build_deadball_free_kick_runup_plan` | 1632 | 7842 | SSOT-Anlauf-Route (Frame 5 → `contact_frame`) |
| `engine/pipeline/resolvers/open_play_steps.py` | `enforce_free_kick_915m_clearance` | 1730 | 7842 | 9,15-m-Schutz vor `t_kick` |
| `engine/pipeline/resolvers/open_play_steps.py` | `_build_free_kick_attack_support_entities` | 1915 | 7842 | Attacking-Support-Bots (Schusskorridor-Guard) |
| `engine/pipeline/resolvers/open_play_steps.py` | `_normalize_shot_outcome` | 1893 | 7842 | Outcome-Normalisierung (`saved`/`rebound`/`miss`) |
| `engine/pipeline/resolvers/open_play_steps.py` | `resolve_finish_step` | 3593 | 7842 | Abschluss, GK-Auflösung, Ballphysik |
| `engine/pipeline/resolvers/open_play_steps.py` | `execute_play_sequence` | 5863 | 7842 | Sequenz-Runner, Defense/Support-Anbindung, Kamera |
| `engine/pipeline/resolvers/deadball_wall.py` | `compute_wall_geometry` | 62 | 320 | Mauer-Geometrie (9,15 m, quer zur Schusslinie) |
| `engine/pipeline/resolvers/deadball_wall.py` | `build_deadball_wall_entities` | 241 | 320 | Mauer-Entities inkl. `wall_jump` |
| `engine/pipeline/resolvers/defense_behavior.py` | `build_defense_behavior_entities` | 375 | 858 | Deterministische Restverteidigung |
| `engine/pipeline/resolvers/attack_support.py` | `build_corner_attack_support_entities` | 35 | 226 | Corner-Support-Bots |
| `engine/pipeline/resolvers/open_play_primitives.py` | `resolve_face_the_ball_view` | 217 | 2178 | Face-the-Ball mit Hysterese/X-Deadzone |
| `engine/pipeline/broadcast_camera.py` | `build_broadcast_camera` | 95 | 198 | Virtuelle 9:16-Broadcast-Kamera |
| `engine/pipeline/playbook_helpers.py` | `build_celebration_camera_keyframes` | 398 | 1928 | Celebration-Zoom auf Torschützen |
| `engine/pipeline/core/goal_review_replay.py` | `build_deadball_3act_timelines` | 346 | 683 | 3-Akt-Broadcast (Act 1+2 / Act 3) |
| `engine/pipeline/core/goal_review_replay.py` | `_sync_passive_entities_cross_view` | 238 | 683 | Cross-View-SSOT passiver Spieler |
| `engine/pipeline/core/goal_review_replay.py` | `build_3act_stitch_ffmpeg_cmd` | 630 | 683 | Stitch-Befehl (`fadewhite`, Slow-Mo) |
| `engine/pipeline/core/celebration_closeup.py` | `build_celebration_closeup_job_config` | 1135 | 1729 | Act-2-Close-Up-Konfiguration |
| `engine/pipeline/multiview_projection.py` | `project_timeline_to_view` | 148 | 372 | Simulate Once, Project N Times |

### 2.1 Timing-SSOT der Schlüssel-Actions

| Action | Datei | `frame_start..frame_end` | `contact_frame` | Anlauf (`runup_*`) |
|---|---|---|---|---|
| `free_kick_l` | `config/actions/shoots/free_kick_l.json` | `1..46` | 23 | `5` → `23`, `1.8 m` |
| `free_kick_r` | `config/actions/shoots/free_kick_r.json` | `1..46` | 23 | `5` → `23`, `1.8 m` |
| `volley_l` | `config/actions/shoots/volley_l.json` | `1..32` | 15 | — |
| `volley_r` | `config/actions/shoots/volley_r.json` | `1..32` | 15 | — |
| `wall_jump` | `config/actions/defense/wall_jump.json` | `1..40` | — | — |
| `gk_jump_catch_r` | `config/actions/gk/gk_jump_catch_r.json` | `1..98` | 34 | — |
| `gk_jump_r` | `config/actions/gk/gk_jump_r.json` | `1..98` | 34 | — |

### 2.2 Konstanten
- `goal_review_replay.DEFAULT_ACT1_CUT_OFFSET_SEC` = `1.4`
- `goal_review_replay.DEFAULT_ACT2_CLOSEUP_DURATION_SEC` = `2.0`
- `goal_review_replay.DEFAULT_ACT3_PRE_GOAL_SEC` = `0.85`
- `goal_review_replay.DEFAULT_ACT3_POST_GOAL_SEC` = `1.35`
- `goal_review_replay.DEFAULT_ACT3_SLOWMO_SPEED` = `0.55`
- `goal_review_replay.DEFAULT_ACT3_PUSHIN_ZOOM` = `1.15`
- `defense_behavior.VALID_DEFENSE_BEHAVIOR_MODELS` = `('none', 'compact_back4', 'low_block', 'high_press_recovery', 'corner_box_defense')`

### 2.3 Referenz-Trace: direkter Freistoß (`side_view:away`, `compact_back4`, ohne Ambient)
- Entities gesamt: `13` (Mauer `4`, Defense-Bots `4`, Attacking-Support-Bots `3`)
- `goal_event`: `t_shot = 0.733`, `t_goal = 1.783`, `distance_m = 23.5`, `finish_label = FREISTOSS`, `scorer_id = player_posch`
- Composite: `49` Layer, `view = side_view`, `goal_side = away`

---

## 3. COMPOSITOR-STATUS (`engine/worker_composite_layers.py`)

| Indikator | Fundstelle |
|---|---|
| Single-Decode-Schatten (`split=2`) | `engine/worker_composite_layers.py:1699` |
| Kamera-Filter (Crop-before-Scale bei konstantem Zoom, ROI-Pre-Crop bei Rampen) | `engine/worker_composite_layers.py:1220` |
| `h264_nvenc`-Auto-Erkennung | `engine/worker_composite_layers.py:54` |
| Audio-Mix aus `audio`-Cues | `engine/worker_composite_layers.py:2242` |

- **Python:** `3.11.9 (tags/v3.11.9:de54cf5, Apr  2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]` auf `Windows 10`
- **Pakete installiert:** `PIL 12.3.0`, `cv2 5.0.0.93`, `numpy 2.4.6`, `scipy 1.17.1`, `pydantic 2.13.4`, `fastapi 0.139.1`
- **Pakete nicht installiert:** `torch`, `av`
- *Encoder-Probes und Render-Benchmark laufen nur mit `--with-render-bench` (startet FFmpeg).*

---

## 4. WELT-METER-SCHICHT & 2.5D-PROJEKTION

### 4.1 Gekürztes Struktur-Schema (Referenz-Trace, Keys & Typen)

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
      "t_finish_end": "float",
      "target": "str",
      "is_rebound": "bool",
      "is_deflected": "bool",
      "t_post": "null",
      "t_deflect": "null",
      "shot_modifier": "str",
      "scoring_team": "str",
      "scorer_id": "str",
      "scoring_player": "str",
      "distance_m": "float",
      "finish_label": "str"
    },
    "aspect_ratio": "str",
    "shooter_id": "str",
    "passer_id": "str",
    "receiver_id": "str",
    "rebound_shooter_id": "str",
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
    "preview_sec": "float",
    "celebration_closeup": "bool",
    "celebration_transition": "str",
    "celebration_style": "str"
  },
  "entities": [
    {
      "entity_id": "str",
      "entity_type": "str",
      "player_id": "str",
      "role": "str",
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
        "dict(4 keys)"
      ]
    }
  ],
  "camera_track": [
    {
      "t": "float",
      "x": "float",
      "y": "float",
      "zoom": "float",
      "ease": "str"
    }
  ],
  "audio_settings": {
    "enabled": "bool",
    "ambient_volume": "float",
    "sfx_volume": "float",
    "commentary_enabled": "bool",
    "commentary_volume": "float"
  },
  "duration_sec": "float",
  "goal_event": {
    "is_goal": "bool",
    "t_shot": "float",
    "t_goal": "float",
    "t_finish_end": "float",
    "target": "str",
    "is_rebound": "bool",
    "is_deflected": "bool",
    "t_post": "null",
    "t_deflect": "null",
    "shot_modifier": "str",
    "scoring_team": "str",
    "scorer_id": "str",
    "scoring_player": "str",
    "distance_m": "float",
    "finish_label": "str"
  },
  "metadata": {
    "step_start_times": [
      "float"
    ],
    "camera_steps": [
      {
        "t": "float",
        "step_type": "str",
        "actor": "str",
        "focus": "str",
        "zoom": "null"
      }
    ],
    "free_kick_deadball": {
      "fk_pos": [
        "float"
      ],
      "t_kick": "float",
      "defending_club": "str",
      "attacking_club": "str"
    }
  },
  "camera_mode": "str",
  "compensate_target_depth": "bool",
  "playbook": "dict(Playbook mirror)",
  "camera_track_source": "str",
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
  ]
}
```

#### `composite.json` (Audio-Extraktion im Trace deaktiviert; Audio-Felder siehe `docs/composite_contract_v1.md`)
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
      "placement": {
        "kind": "str",
        "scale_mul": "float",
        "use_projection_scale": "bool",
        "z_index": "float"
      },
      "anim": {
        "pos": "list[1]"
      },
      "t_start": "float",
      "t_end": "float"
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
  ]
}
```

### 4.2 Welt-Meter-Kern (bereits sauber in Metern)
- Homographie `Pitch.logical_to_screen` / `screen_to_logical`: `engine/pipeline/core/pitch.py:415`, `engine/pipeline/core/pitch.py:426`
- 3D-Weltprojektion `project_world_to_screen(lx, ly, z)`: `engine/pipeline/core/pitch.py:388`
- Torrelative Koordinaten `logical_to_goal_relative` / `goal_relative_to_logical`: `engine/pipeline/core/pitch.py:532`, `engine/pipeline/core/pitch.py:549`
- Simulate Once, Project N Times: `engine/pipeline/multiview_projection.py:148`
- Cross-View-Sync passiver Spieler (Act 1 → Act 3): `engine/pipeline/core/goal_review_replay.py:238`
- 9,15-m-Schutz und Mauer-Geometrie rechnen in Weltmetern: `engine/pipeline/resolvers/open_play_steps.py:1730`, `engine/pipeline/resolvers/deadball_wall.py:62`

### 4.3 Verbliebene Pixel-Kopplungen (Kandidaten für die Welt-Trajektorien-Schicht)
- `timeline.json` speichert projizierte Screen-Pixel (`spawn_offset`, `routes`, `anim.pos`); View-Wechsel über `transform_timeline_between_views`: `engine/pipeline/core/pitch.py:1084`
- Frühe Pixel-Konvertierung je Step (`resolve_pos_to_screen`): `engine/pipeline/resolvers/open_play_steps.py:52`
- Flugzeit aus Pixel-Distanz (`dist_px / 650.0`): `engine/pipeline/resolvers/open_play_steps.py:3519`
- View-spezifische `pixels_per_meter_z` im Shot-Resolver: `engine/pipeline/resolvers/shot_resolver.py:81`
- Ambient-Korridore in Screen-Pixeln (`min_dist_px`): `engine/pipeline/resolvers/ambient_actors.py:301`
- Painter-Tiefe mit Pixel-Schwellen (`ground_y < 825`, Torbereich `x ≤ 460` / `x ≥ 2090`): `engine/pipeline/timeline_to_composite.py:1166`

> **Fazit:** Ziel bleibt eine kanonische Welt-Trajektorien-Schicht `(lx, ly, z_m)` in Metern und Sekunden für alle Resolver sowie eine zentrale Projektionsstufe pro View. Deadball-Mauer, 9,15-m-Schutz und Cross-View-Sync nutzen diese Weltmeter bereits.
