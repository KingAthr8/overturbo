# SSOT Verifikations-Leitfaden & Test-Suiten

Dieses Dokument fasst die offiziellen automatisierten Test-Suiten zusammen, mit denen die funktionale, physikalische und visuelle Integrität der **OverTurbo Engine** jederzeit überprüft und garantiert werden kann.

---

## 1. Die 4 Phasen der Pipeline

```
[ Phase 1: API Request ]
  api/main.py -> Validierung via playbook_models.py (Strict Mode, 422 bei Typfehlern)
        │
        ▼
[ Phase 2: Resolver Brain ]
  engine/pipeline/resolvers/ (open_play_steps.py, penalty_timeline.py, freekick_timeline.py, corner_timeline.py)
  Erzeugt framegenaue JSON-Timeline (Mode Timelines, absolute t-Werte, Anker-Lookups).
        │
        ▼
[ Phase 3: Composite Assembly ]
  engine/pipeline/timeline_to_composite.py
  Wandelt Timeline in FFmpeg Composite Job um (Z-Index Layering, Shadow Squash, Camera Track).
        │
        ▼
[ Phase 4: FFmpeg Render ]
  engine/worker_composite_layers.py -> Finales MP4
```

---

## 2. Zentrale automatisierte Test-Suite (226 Tests)

Die primäre Verifikation erfolgt über zwei komplementäre Schichten:
1. **Python Headless Suite (`pytest`):** **221 Tests bestanden, 1 übersprungen** über 35 Test-Module.
2. **Blender Headless Shader & Kit Suite (`test_face_mask_shader.py`):** **5 Tests bestanden** direkt im EEVEE Next Scene Graph von Blender 5.0.1.
**Gesamt-Status: 226 von 226 Tests (100 %) GRÜN.**

### 2.1 Ausführung der Test-Suiten

```powershell
# 1. Komplette Python Test-Suite ausführen
.\.venv\Scripts\python.exe -m pytest -v --tb=short

# 2. Blender Headless Shader- & Kit-Suite ausführen
& "C:\tools\Blender Foundation\Blender 5.0\blender.exe" "blender/player.blend" --background --python-exit-code 1 --python tests/test_face_mask_shader.py
```

---

## 3. Übersicht der Kern-Test-Domänen

### 3.1 8-Kamera-System & Oktanten-Mapping (`tests/test_eight_way_cameras.py`)
* `test_eight_way_cameras_in_scene_and_library_config`: Prüft die Präsenz aller 8 Kameras (`CAM_front`, `CAM_front_left`, `CAM_side_left`, `CAM_back_left`, `CAM_back`, `CAM_back_right`, `CAM_side_right`, `CAM_front_right`) in `scene_map.json` und `action_library.json`.
* `test_action_anchors_eight_way_coverage_and_keeper_freeze`: Validiert, dass alle 57 kalibrierten Action-Konfigurationen 2D-Anker für alle 8 Kameras besitzen und die Keeper Freeze Rule ($\Delta x = 0.0\text{ px}, \Delta y = 0.0\text{ px}$) strikt eingehalten wird.
* `test_resolve_actor_view_eight_way_octants`: Verifiziert die $45^\circ$-Sektoren ($\pm 22.5^\circ$) für alle 8 Himmelsrichtungen.
* `test_resolve_actor_view_eight_way_fallback_to_four_way`: Garantiert nahtlosen Fallback auf 4-Kamera-Quadranten bei `available_views`.
* `test_rotate_cam_view_eight_way`: Prüft $45^\circ$- und $90^\circ$-Winkeldrehungen im 8-Kamera-Ring.
* `test_transform_cam_between_views_eight_way`: Sichert die mathematische Koordinatentransformation zwischen allen 8 Ansichten.

### 3.2 Shadow PC & Single-Session Batching (`tests/test_shadow_pc_kader_turbo.py`)
* Validiert die 18 aktuellen Bundesliga-Vereine (`config/clubs/*.json`).
* Prüft den Daten-Ingest von Ligainsider via [`team_cropper.py`](file:///c:/overturbo/engine/scripts/team_cropper.py).
* Testet Single-Session Player Batching (`action_ids: list[str]`) mit Pre-Flight Delta Check.
* Verifiziert Content-Addressable Caching via `face_sha256` mit Fallback auf `face_mtime`.
* Garantiert Plattform-Portabilität (`"project_root": "."` in `paths_config.json`, keine hardcodierten `C:/overturbo`-Pfade).

### 3.3 Blender EEVEE Next Shader & Kit Suite (`tests/test_face_mask_shader.py`)
* `test_hrn_master_mask_nodes_exist`: Vollständigkeit der Shader-Nodes in `HRN_Master_MASK`.
* `test_apply_modular_head_face_scaling_override`: Dynamische Parameter-Overrides (`face_scale_x/y`).
* `test_hrn_master_mask_boundary_fade_zero`: Mathematischer Beweis, dass der Masken-Alpha an allen Nahtkanten $\alpha \le 0.001$ erreicht.
* `test_setup_face_mask_rebuilds_exact_production_graph`: Parität zwischen Initial-Builder und Produktions-Blend-Datei (`UV_Center_Offset = (0.4925, 0.3800, 0.0)`).
* `test_player_01_uv_kit_and_pattern_node_group`: `Kit_Pattern_Generator` mit PBR-Roughness $\approx 0.80$, Kapitänsbinde (`MAT_armband`).

### 3.4 Golden Master Suite für `front_view` (`tests/test_front_view_golden_master.py`)
Friert die Produktionsstabilität der Frontansicht mit einer Toleranz von $0.000\,\text{px}$ ein:
1. `test_fv_01_dribble_and_turn_precision`: Carry $\to$ Turn Sprung $= 0.00\,\text{px}$, Pass- & Flanken-Windup $= 0.00\,\text{px}$.
2. `test_fv_02_ball_bounce_metrics`: Schritt-Vorlauf und rhythmischer Pop ($4.5\dots 5.5\,\text{px}$) pro Schritt.
3. `test_fv_03_ball_rotation_direction`: Vorzeichenrichtige Ball-Rotation ($\Delta X > 0 \to +r$, $\Delta X < 0 \to -r$).
4. `test_fv_04_track_conversion`: Chronologische Konvertierung von Multi-Player Tracks.
5. `test_fv_05_scissor_kick`: Vorbereitung, Drehung und Rückkehr in `CAM_back` nach Seitfallzieher.
6. `test_fv_06_goal_impact_and_rebound`: $0.0\,\text{px}$ Teleport an $t_{\text{goal}}$, freier Fall und doppelter Rasen-Rebound.
7. `test_fv_07_turn_direction_and_no_perspective_prompt`: Drehung strikt in `from_view`, Folgeaktion in `to_view`.
8. `test_fv_08_open_play_sequence_suite`: 5-Stufen-Kombination und Give-and-Go Doppelpass.
9. `test_fv_09_block_out_of_bounds_suite`: Bandenaufprall bei Paraden ins Toraus (`neben_tor` / `ueber_tor`).
10. `test_fv_10_save_modulation_suite`: $35\,\%$ Save-Target-Modulation und geerdetes `roll_to_sit`.

### 3.5 Side-View Geometrie, Homographie & Z-Index
* `tests/test_side_view_goal_and_gk_geometry.py`: 2D-Torgeometrie, `GoalBasis2D`, Hechtsprung-Kinetik, Keeper Freeze Rule.
* `tests/test_side_view_homography_and_scale.py`: Homographie-Präzision über $105\text{m} \times 68\text{m}$, monotone Tiefenskalierung.
* `tests/test_side_view_post_shot_and_z_order.py`: Z-Index Hierarchie (Ball im Netz hinter Pfostenmaske), Rasen-Rebounds.
* `tests/test_side_view_open_play_parity.py`: Multi-View-Parität und kontinuierliche Drehwinkel.

### 3.6 Action Library & WebP Optimizer (`tests/test_action_library_and_factory.py`, `tests/test_action_optimizer.py`)
* Strikte Rollen-Partitionierung (37 Outfield vs. 20 GK Actions).
* Trim-Scoping auf aktive Frame-Grenzen (`frame_start` bis `frame_end`).
* Read-Only Asset Guard (`ActionAssetMissingError`).
* 96,08 % WebP-Speicherreduktion und RIFF/WEBP Magic-Byte Validierung.

### 3.7 Live-Data Ingest & AI Camera Director (`tests/test_live_event_ingest.py`, `tests/test_dfl_vector_director_and_framing.py`)
* Normalisierung von DFL (`logical_meters`), Opta (`0..100`) und StatsBomb (`120x80`).
* AI Camera Director (`front_view` bei Tornähe, `side_view` bei Distanz/Flügel).
* Weighted Barycenter Smart-Framing (`9:16` ohne schwarze Ränder via Clamping).

### 3.8 Audio & Sound-FX Engine (`tests/test_audio_sfx_engine.py`, `tests/test_commentary_and_setpieces.py`)
* Synthese von 14 authentischen PCM-WAV-Soundeffekten (44.1 kHz).
* Millisekundengenaue Extraktion von Audio-Cues auf `t_kick`, `t_contact` und `t_goal`.
* Kontextsensitiver D2-Sportkommentar und automatisches `-8.0 dB` Ducking der Stadionkulisse.

### 3.9 Choreographien, Standards & Bridges
* `tests/test_short_corner_variants_and_timing.py`: Kurze Ecke mit `t_second_delivery` Sync-Gate.
* `tests/test_indirect_freekick_layoff.py`: Indirekter Freistoß mit Vorlage.
* `tests/test_open_play_tackle_and_ground_freeze.py`: Grätschen und aufstehende/liegende Spieler.
* `tests/test_chip_shot_physics_and_gk_reaction.py`: Lupfer über flach abtauchenden Keeper.
* `tests/test_wall_freeze_and_jump.py`: Freistoßmauer im FIFA-Abstand (9.15m).
* `tests/test_arp_hubs_and_bridges.py`: Dauer-invariantes Hub-Bridge-Carving (`0.000 s` Verschiebung).

### 3.10 Compositing & Broadcast Flow (`tests/test_wp_d_broadcast_highlight.py`, `tests/test_wp_e_sorting_banner_and_cut.py`)
* Dynamisches Y-Crossing Z-Sorting im Nahbereich.
* Automatischer TV-Highlight-Flow: `side_view` mit Celebration-Zoom $\to$ 0.2s White Flash $\to$ `front_view` Replay.
* Lower-Third-Grafiken bei Toreinschlag mit Vereinswappen und Torschützen-Name.