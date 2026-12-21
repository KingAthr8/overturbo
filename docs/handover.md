# OverTurbo System-Manifest & Master-Handover

> **Stand:** Lokaler Branch `refactor/open-play-phase2` (`9c01e8b`), Dezember 2026. Die Colab-Factory zieht derzeit `origin/feat/stylized-appearance` und sollte bei Gelegenheit damit abgeglichen werden. Dieses Dokument beschreibt den **Ist-Zustand**; die chronologische Historie steht in [`./changelog.md`](./changelog.md).
> **Projekt:** OverTurbo Engine (2.5D High-Speed Sports Rendering System)
> **Zielgruppe:** Core Developers, System Architects, AI Agents
> **Verifikation:** Der aktuelle Stand wird ausschließlich über `pytest` (`tests/`) belegt — keine festen Testzähler in diesem Dokument. Für einen frischen Code-Snapshot: `python tools/export_arch_briefing.py` → [`docs/ai_tech_briefing.md`](./ai_tech_briefing.md).

---

## 1. Core-Philosophie & Architektur

### 1.1 Der hybride 2.5D-Ansatz
OverTurbo erzeugt Fußball-Videos (Highlights, Set Pieces, Shorts/Reels) vollautomatisch aus strukturierten JSON-Daten. Statt einer 3D-Game-Engine nutzt OverTurbo einen **hybriden 2.5D-Composite-Ansatz**:
1. **Vorgerenderte 3D-Sprite-Sequenzen:** Spieler- und Torwart-Animationen werden in Blender als 30-fps-Sequenzen in 8 Kamerawinkeln (`CAM_*`) gerendert und mit Anker-Metadaten (`anchors_by_view`, `start_anchor`, `contact_anchor`) versehen.
2. **Mathematische 2.5D-Projektion & Physik:** Flugkurven, Effet, Schatten, Torwart-Sprünge, Skalierung und Abstände werden in Python über Weltmeter, Bodenebene (`ground_y`) und kalibrierte Homographien berechnet.
3. **FFmpeg-Compositing:** Das Video entsteht über FFmpeg-Filterketten (`overlay`, `scale`, `colorchannelmixer`, `drawtext`) aus dem Composite-Job.

**Warum 2.5D statt 3D?** Geringe Latenz und Kosten pro Clip, hohe Skalierbarkeit und ein kontrastreicher Broadcast-/Arcade-Look ohne Uncanny Valley.

### 1.2 Die 3-Sphären-Architektur (Strict MVC)
* **`api/` (Controller):** Nimmt REST-Jobs an, validiert Payloads strikt via Pydantic ([`engine/pipeline/playbook_models.py`](../engine/pipeline/playbook_models.py)) und streamt Status. Keine Render-Logik oder Pixelkoordinaten in der API.
* **`engine/pipeline/` (Brain / Resolver):** Reine Python-Logik, Vektorrechnung, Anker-Lookups. Übersetzt das Playbook in eine lückenlose, framegenaue Timeline. Keine Subprocess-Calls.
* **`engine/worker_composite_layers.py` (Worker / Muscle):** Setzt den fertigen Composite-Job per FFmpeg um. Keine Playbook-Logik oder Ausnahme-Entscheidungen im Worker.

### 1.3 Das SSOT-Prinzip (Single Source of Truth)
Mathematik, Koordinaten und Verhaltensregeln liegen in versionierten JSONs:
* [`config/goal_targets.json`](../config/goal_targets.json): Pfosten, Latte, Torlinie, Zielzonen.
* [`config/gk/gk_physics.json`](../config/gk/gk_physics.json): Torwart-Spawn, Sprungweiten, Save-Modulation.
* [`config/engine/ball_and_shots.json`](../config/engine/ball_and_shots.json): Trajektorien, Post-Goal-Rebound, Banden-Kinetik.
* [`config/pitch_anchors.json`](../config/pitch_anchors.json): Spielfeld-Bodenanker und Homographie.
* [`config/actions/`](../config/actions): Action-JSONs (`timing.frame_start/frame_end/contact_frame`, Hubs, `anchors_by_view`) in `celebration`, `defense`, `gk`, `locomotion`, `passive`, `shoots`.
* Club- & Spieler-SSOT: `leagues/bundesliga/<club>/configs/club.json` und `leagues/bundesliga/<club>/configs/players/*.json` (18 Clubs); Legacy-Fallback `config/clubs/` bzw. `config/players/`.
* Loop-/Intro-/Outro-/Ping-Pong-Grenzen und Export-Soft-Exit sowie Hardlink-Remap für `fast_run`, `idle` und `jockey_defend` liegen in [`config/engine/action_playback.json`](../config/engine/action_playback.json).

---

## 2. System-Aufbau & Datenfluss

### 2.1 Director-Pult ([`api/index.html`](../api/index.html))
* **Obergruppen:** Lineup & Ceremonies · Deadball Scenes (Legacy-Formulare `penalty`, `freekick`, `corner`) · Dynamic Open-Play Builder (modularer Sequencer mit `player_tracks`) · Utilities (Pre-Render, Batch, Asset-Inspektion).
* **Modularer Sequencer:** Spieler-Spuren mit `spawn_pos` und Aktionsliste; `syncPlayerTracksToSteps()` → `steps`, `buildPayload()` → API-Payload, `hydrateDirectorFromPlaybook()` lädt gespeicherte JSONs (inkl. sauberem State-Reset, kein Default-Template-Leak).
* **Kamera-Quick-Switch (`c_view`):** `side_view` (Home/Away), `front_view` (Home/Away), `side_to_front_replay`, `front_to_closeup_to_goal_replay` (3-Akt-Broadcast), `goal_review`.
* **View-Converter:** `reprojectPlaybookUI()` bzw. `/api/v1/views/transform_point` und `/api/v1/views/transform_playbook` projizieren Spielzüge verlustfrei und händigkeitstreu zwischen `front_view` und `side_view`.

### 2.2 Pipeline-Kette
```
[ HTTP POST Payload ]
        │
        ▼
[ API Controller: api/main.py ] ── Pydantic (playbook_models.py)
        │                      └── 3-Akt-Modus → core/goal_review_replay.py
        ▼
[ playbook_to_timeline.py → resolvers/ ]
        │ ├── open_play_resolver.py → open_play_steps.py (Multi-Track Sequencer inkl. corner_kick / free_kick)
        │ ├── penalty_timeline.py / freekick_timeline.py / corner_timeline.py (Legacy-Deadball)
        │ ├── defense_behavior.py · attack_support.py · deadball_wall.py · open_play_primitives.py
        │ ├── gk_resolver.py · shot_resolver.py · ambient_actors.py
        │ └── broadcast_camera.py (virtuelle 9:16-Kamera)
        ▼
[ timeline.json ] ── Entities, Actions/Routes, Props (Ball), camera_track, goal_event
        ▼
[ timeline_to_composite.py + core/composite_builder.py ]
        │ ├── Spieler-Segmente (WebP / png_single), Schatten
        │ ├── Z-Index-SSOT (dynamische Tiefe front/side)
        │ └── Kamera, UI-Elemente, Audio-Cues, Celebration-Close-Up
        ▼
[ composite.json ] ── Vertrag: docs/composite_contract_v1.md
        ▼
[ worker_composite_layers.py (FFmpeg) ] ── nur auf Nutzer-Anforderung
        ▼
[ MP4 ]
```

---

## 3. Kern-Säulen der Engine

### 3.1 Multi-Track Sequencer & asynchrone Zeitleisten
* Jeder Akteur besitzt eine eigene Spur (`player_tracks`) mit `spawn_pos` und chronologischen Aktionen.
* Die globale Spieluhr (`state.current_time`) gehört dem Ball bzw. Ballführer; Off-Ball-Aktionen (`turn`, `run`, `idle`) laufen auf der lokalen Akteurs-Uhr (`entity_end_times[actor]`).
* Passgeber starten Folgeaktionen direkt nach dem Abspiel; Empfänger-Vorbereitungen (`turn`, `idle`) werden am Standort abgearbeitet, der folgende `run` definiert Empfangspunkt und Blickrichtung.
* **0.00-px-Drift & Pass-Kopplung:** Nur der Ball reist zum Treffpunkt; das Passziel synchronisiert sich mit dem Ankunftspunkt des Empfängers.
### 3.2 Blickrichtungs- & Drehungskontinuität
* `initial_view` pro Spur; `idle`-Phasen behalten ihre Kamera.
* Drehungen nur über explizite `turn`-Aktionen; die Drehanimation läuft in der Ausgangsperspektive, erst die Folgeaktion wechselt in die Zielperspektive.
* **Face-the-Ball-SSOT** ([`open_play_primitives.py`](../engine/pipeline/resolvers/open_play_primitives.py), `resolve_face_the_ball_view` / `apply_face_the_ball_to_idle_actions`): wartende Spieler blicken zum Ball, mit Winkel-Hysterese, Mindest-Haltezeit und horizontaler X-Deadzone im `side_view` gegen Seitenflackern.

### 3.3 Ballphysik & Rebound
* Trajektorien (`curveshoot`, `power`, `chip`/`lob`, `dipper`) aus `ball_and_shots.json`.
* 4-Phasen-Kinetik nach Toreinschlag (Netzkissen, Fall, doppelter Rasen-Rebound, Ausrollen) mit C⁰-stetigem Positions- und Rotationsverlauf.
* Rotationsrichtung folgt dem Bewegungsvektor (`+X` im Uhrzeigersinn, `−X` gegen den Uhrzeigersinn).
* Netz-Wobble (`net_wobble/<zone>`) bei Toren; Banden-Kinetik (`neben_tor`, `ueber_tor`) für geblockte bzw. verfehlte Bälle.

### 3.4 Torwart-Kinetik & Keeper Freeze Rule
* Hechtsprünge `gk_jump_*` / `gk_jump_catch_*` (`contact_frame = 34`, Scheitelpunkt), gefolgt von richtungsgleichem `roll_to_sit_*`.
* `GoalBasis2D` moduliert Ziele entlang der diagonalen 2D-Torlinie im `side_view`; Sidesteps verlagern den Keeper entlang dieser Linie.
* **Keeper Freeze Rule:** Am Ende friert der Torwart im letzten Frame seiner (Folge-)Aktion ein — ohne jede X/Y-Verschiebung während des Freezes.

### 3.5 Layer-Hierarchie & Z-Index
Die verbindlichen Z-Tabellen für `front_view`/`goal_review` (dynamisch `2000 + ground_y · 0.5`) und `side_view` (dynamisch `3200 + ground_y · 0.1` bzw. `1500 + ground_y · 0.1` hinter dem hinteren Pfosten) stehen in [`docs/composite_contract_v1.md`](./composite_contract_v1.md#3-z-index-ssot).

### 3.6 Multi-View-Parität & Bild-Agnostik
* Open Play und Deadballs funktionieren in `front_view` und `side_view` (Home & Away) sowie im `goal_review`-Replay.
* **Simulate Once, Project N Times:** [`engine/pipeline/multiview_projection.py`](../engine/pipeline/multiview_projection.py) (`project_timeline_to_view`) projiziert eine kanonische Szene über Weltmeter in weitere Views.
* Neue Plates erfordern keine Codeänderung: Homographie, Tiefenskalierung und Torbasis werden aus `pitch_anchors.json` und `goal_targets.json` kalibriert.

### 3.7 Composite, Scoreboard & Audio
* `bundesliga_creator` ist Standard (animierter Scorebug aus `assets/ui/broadcast_pack/`, erzeugt mit `engine/scripts/generate_broadcast_ui_pack.py`); Spielstand-Flip exakt bei `t_goal`.
* Audio-Cues kommen event-getrieben aus [`engine/pipeline/core/audio_sfx.py`](../engine/pipeline/core/audio_sfx.py) (SSOT `config/engine/audio_sfx.json`).
* Freeze-Frames (Mauer-Schutzpose, GK-Freeze, Ground-Freeze) werden als `png_single` gerendert.
* **Compositor-Stand:** `engine/worker_composite_layers.py` nutzt `split=2` für Single-Decode-Schatten, Crop-before-Scale bei konstantem Zoom sowie ROI-Pre-Crop bei Zoom-Rampen und erkennt `h264_nvenc` automatisch. Echtes Crop-before-Scale bei echten Zoom-Rampen sowie ein frischer GPU-Benchmark auf `h264_nvenc` sind noch offen.

---

## 4. Modulares Deadball-System im `open_play`-Sequencer

### 4.1 `corner_kick` & `free_kick` als Sequencer-Aktionen
* Resolver in [`open_play_steps.py`](../engine/pipeline/resolvers/open_play_steps.py): `resolve_corner_kick_step` und `resolve_free_kick_step` (`delivery_type`: `direct_shot` oder `cross`).
* **Legacy-Brücke im Pult:** `openCornerInModularSequencer()` und `openFreekickInModularSequencer()` übernehmen Schütze, Spot, Fuß, Mauer und Ziel aus den alten Formularen (inkl. View-Reprojektion bei Ansichtswechsel).
* **Freistoß-Karte:** freier Spot per Canvas-Klick (Dead-Ball-Lock, `ballSpawn = null`), `delivery_type`, `foot`, `wall_count` (Auto/0–5), `wall_jump`, `curve_px`; bei `direct_shot` `finish_target` + `outcome`, bei `cross` Zielspieler/Zielpunkt.

### 4.2 Anlauf-Route & Kontakt-SSOT
* `free_kick_l.json` / `free_kick_r.json` ([`config/actions/shoots/`](../config/actions/shoots)) tragen `contact_frame = 23`, `runup_start_frame = 5`, `runup_end_frame = 23`, `runup_distance_m = 1.8`.
* `_build_deadball_free_kick_runup_plan` (gemeinsam für Freistoß und Ecke): Frame 1–5 Stand auf `start_pos`, Frame 5 → `contact_frame` Translation nach `end_pos = ball_pos − contact_anchor_offset`, danach fest auf `end_pos`. Ball ruht bis `t_kick = t_start + contact_sec` ohne Drift. Bei `corner_kick` ohne Pitch-Clamp.

### 4.3 Mauer, 9,15-m-Schutz & Support-Bots
* **Mauer-SSOT** [`deadball_wall.py`](../engine/pipeline/resolvers/deadball_wall.py): `resolve_default_wall_count` (distanzabhängig bei `direct_shot`), `compute_wall_geometry` (9,15 m auf der Bodenlinie Ball → Tor, 0,65 m Abstand quer zur Schusslinie, im `side_view` pro Spieler aus Weltmetern projiziert), `compute_wall_jump_timing`, `build_deadball_wall_entities` (deterministischer 0–2-Frame-Absprung-Desync).
* **9,15-m-Schutz:** `enforce_free_kick_915m_clearance` hält alle Nicht-Mauer-/Nicht-GK-Verteidiger vor `t_kick` außerhalb des Kreises um den Freistoßpunkt und platziert verdrängte Spieler torseitig im Strafraum. Wird nach Defense-Bots, nach Ambient-Injection (`open_play_resolver.py`) und nach der Min-Separation (`playbook_to_timeline.py`) erneut angewendet.
* **Attacking-Support-Bots:** `_build_free_kick_attack_support_entities` ergänzt 3–4 Mitspieler aus `attacking_team` (Strafraumkante/Mauerflanken + Absicherung), konfliktfrei über bereits belegte Spieler-IDs. Der Schusskorridor-Guard (±2,2 m um Ball → Tor, ≥ 4,0 m zum Ball) gilt **nur** für Auto-Bots, nie für User-Tracks (kurze Ablagen bleiben möglich). Ecken nutzen `build_corner_attack_support_entities` ([`attack_support.py`](../engine/pipeline/resolvers/attack_support.py)).

### 4.4 GK-Outcome inline auf der Schuss-Karte
* Die Spieler-Timeline enthält nur Feldspieler. Das GK-Verhalten steuert `outcome` auf der `free_kick`-Karte: `goal`, `saved`, `rebound`, `miss`.
* `_normalize_shot_outcome`: `saved` → `gk_catch`, `rebound` → `gk_block`, `miss` → `miss_wide`, `post` → `miss_post`.
* Bei `rebound` inline: `rebound_target_actor` (freier Punkt oder Feldspieler für Nachschuss), `rebound_target_pos` (Canvas-Klick), `rebound_apex_px` (Default 95).
* GK-Dive wird bei direktem Freistoß rückwärts über den `contact_frame` der GK-Action auf `t_save` ausgerichtet (frühestens nach `t_kick` + Reaktionszeit). Nach einem Catch wechseln stationäre Verteidiger in `idle`.
* Bauchbinde `FREISTOSS` bei direktem Freistoß; Mauer-Überflug über erhöhten Apex.

---

## 5. 3-Act Broadcast & Cross-View-SSOT

* **Ablauf** ([`goal_review_replay.py`](../engine/pipeline/core/goal_review_replay.py), `build_deadball_3act_timelines`, ausgelöst in `api/main.py` bei `front_to_closeup_to_goal_replay`):
  1. **Act 1:** Live-Szene (`side_view` bei `corner`/`open_play`, sonst `front_view`) bis `t_goal + DEFAULT_ACT1_CUT_OFFSET_SEC (1.40 s)` bzw. bis nach dem Schuss-Follow-Through.
  2. **Act 2:** Wipe + frontales Jubel-Close-Up ([`celebration_closeup.py`](../engine/pipeline/core/celebration_closeup.py), `DEFAULT_ACT2_CLOSEUP_DURATION_SEC = 2.00`) — nur bei echtem Tor.
  3. **Act 3:** `goal_review`-Replay, getrimmt um `t_goal` (`DEFAULT_ACT3_PRE_GOAL_SEC = 0.85`, `DEFAULT_ACT3_POST_GOAL_SEC = 1.35`), Slow-Mo `DEFAULT_ACT3_SLOWMO_SPEED = 0.55`, Push-in `DEFAULT_ACT3_PUSHIN_ZOOM = 1.15`, REPLAY-Badge; Stitch per `build_3act_stitch_ffmpeg_cmd` (`xfade=transition=fadewhite`).
* **Virtuelle 9:16-Kamera** ([`broadcast_camera.py`](../engine/pipeline/broadcast_camera.py), `build_broadcast_camera`): Ball/Step-Fokus mit Glättung; vorhandene Celebration-Keyframes bleiben erhalten. Der Celebration-Zoom (`build_celebration_camera_keyframes`) erreicht den Torschützen vor dem Act-1-Wipe; Mauer-Entities sind als Zoom-Ziel ausgeschlossen.
* **Restverteidigung** ([`defense_behavior.py`](../engine/pipeline/resolvers/defense_behavior.py)): `build_defense_behavior_entities` mit `compact_back4`, `low_block`, `high_press_recovery`, `corner_box_defense`; deterministischer Phasen-Desync, gestaffelte Reaktion und Bewegungs-Deadzone.
* **Cross-View-SSOT:** `_sync_passive_entities_cross_view` übernimmt Verteidiger, Support- und Ambient-Spieler aus Act 1 mit identischen Spieler-IDs, Actions und torrelativen Weltkoordinaten nach Act 3 (statt neu zu würfeln). Mauer, Schütze und Ball werden ohnehin aus derselben Szene projiziert.

---

## 6. Stylized 8-Wege-Sprites & Colab L4 Factory

* **Asset-Stand:** Stylized-Sprites als WebP-Sequenzen unter `assets/actions_stylized/<club>/<kit>/<player>/<action>/<CAM_*>/%04d.webp` (8 Kameras). [`player_segments.py`](../engine/pipeline/core/player_segments.py) bevorzugt WebP, fällt auf PNG zurück.
* **Spieler-SSOT:** `leagues/bundesliga/<club>/configs/players/*.json` (vom API-Resolver bevorzugt, Legacy `config/players/<club>/`).
* **Colab L4 Factory:** [`overturbo_factory.ipynb`](../overturbo_factory.ipynb) — Zellen `ot-setup-01` (Setup & Staging), `ot-smoke-02` (optionaler GPU-Test), `ot-watch-03` (Production Action-Watcher auf `Overturbo_Input` mit Kit-Mode-Mapping `kit`/`kit_id` → `home_plus_gk`/`away_plus_gk`, Drive-Archive `Overturbo_Output/actions_stylized_archives/`), `ot-diag-04` (Fehlerlogs), `ot-volley-delta-05`. Batch-Render über [`engine/scripts/batch_prerender_squad.py`](../engine/scripts/batch_prerender_squad.py). Ein AST-Guard-Test ([`tests/test_colab_watcher_notebook.py`](../tests/test_colab_watcher_notebook.py)) verhindert undefinierte Namen im Watcher.
* **Watcher-/Audit-Eigenheiten:** `audit_player_action_library` bleibt ungefiltert, während geplante Render-Aufträge über `--action` die eigentliche Queue (`act_jobs`) filtern. Lokal zählen `get_actions_for_role("outfield")` und `action_library.json` jeweils 38 Outfield- und 20 GK-Actions; Colab-Remote meldet 41 Outfield-Actions, das volle Away-Referenzset umfasst 44 Actions, darunter 6 `celebrate_*`.
* **Stuttgart/Full-Away-Batches:** `FULL_AWAY` verwendet eine explizite 44er-Aktionsliste ohne `gk` im selben Batch. `RUN_MODE = "STUTTGART_PART2"` setzt `pack_only_actions=True` und `skip_hydrate=True` mit `--exclude=.ipynb_checkpoints --exclude=._*`; die Export-Länge ist vorerst auf `N` festgelegt.
* Verweise: [`./CLUB_SYNC.md`](./CLUB_SYNC.md), [`./physics_architecture.md`](./physics_architecture.md), [`./ARCHITECTURE_WHITE_PAPER.md`](./ARCHITECTURE_WHITE_PAPER.md).

---

## 7. Stärken & Roadmap

### 7.1 Alleinstellungsmerkmale
1. **Geschwindigkeit & Kosten:** reine 2.5D-Sprite-Komposition ohne 3D-Echtzeit-Engine.
2. **SSOT-Reinheit:** Geometrien, Timings und Blickwinkel in versionierten JSONs.
3. **C⁰-Stetigkeit:** keine Sprünge bei Pässen, Drehungen, Abschlüssen und Ball-Rotation.
4. **Multi-View-Parität:** `front_view`, `side_view` (Home & Away) und `goal_review` aus derselben Weltszene.
5. **Broadcast-Flow:** 3-Akt-Schnitt mit Close-Up, Replay, Scorebug und event-getriebenem Audio.
6. **Smart 9:16 Framing:** virtuelle Broadcast-Kamera mit Celebration-Follow.

### 7.2 Priorisierte Roadmap
1. **Freistoß-Varianten-Abnahme:** `rebound` inkl. Abstauber durch Feldspieler, kurze Ablage `p1 → p2`, Halbfeld-Flanke auf 32f-Volley bzw. Kopfball, Distanz-Freistoß.
2. **Modularisierung von `open_play_steps.py`:** Deadball-Resolver (`corner_kick`, `free_kick`, Anlauf, 9,15-m-Schutz) sowie Support-/Defense-Helper in eigene Module auslagern, um das Dateiwachstum einzudämmen.
3. **`penalty` im modularen `open_play`-Sequencer** (analog zu `corner_kick` / `free_kick`).
4. **GK-Logik-Upgrade & Compositor-Speedup:** Im Worker bereits umgesetzt sind Single-Decode-Schatten (`split=2`), Crop-before-Scale für Segmente mit konstantem Zoom (`_build_camera_filter_node`) und eine `h264_nvenc`-Auto-Erkennung. Offen: Zoom-Rampen ohne ROI-Upscale (echtes Crop-before-Scale auch bei animiertem Zoom), `h264_nvenc`/GPU produktiv benchmarken und aktivieren, GK-Reaktionslogik vereinheitlichen.

---

## 8. Entwickler-Leitfaden & Dokumentations-Sitemap

> [!IMPORTANT]
> **Die Goldene Regel für OverTurbo:**
> Versuche niemals, Logik-Probleme im FFmpeg-Render-Schritt ([`timeline_to_composite.py`](../engine/pipeline/timeline_to_composite.py)) zu flicken! Berechne alle Ausnahmen und Anker oben in den **Resolvern**, sodass die Timeline bereits mathematisch narrensicher an FFmpeg übergeben wird.
> **No Automatic Heavy Renders:** Führe niemals eigenständig schwere Video-Rendering-Skripte aus; das Rendern initiiert der Anwender über das UI oder explizit via `--render` im Scene Lab.

### Dokumente in [`docs/`](./)
* [`rules_scene_placement.md`](./rules_scene_placement.md): MVC-Sphären, Logical Pitch Meter, Wahrheitstabelle („Wer entscheidet was?“).
* [`physics_architecture.md`](./physics_architecture.md): Flugkurven, Magnus-Drall, Netzeinschlag, Banden-Rebound, Homographie.
* [`composite_contract_v1.md`](./composite_contract_v1.md): Schnittstellen-Format `composite.json` inkl. Z-Index-SSOT.
* [`ssot_verification_guide.md`](./ssot_verification_guide.md): Leitfaden für die Test-Suiten.
* [`changelog.md`](./changelog.md): Entwickler-Tagebuch mit Root-Cause-Analysen und Meilenstein-Historie.
* [`ai_tech_briefing.md`](./ai_tech_briefing.md): automatisch generierter Architektur- & Modul-Snapshot (`tools/export_arch_briefing.py`).

---

## 9. Standard Operating Procedure (SOP) & Scene Lab

### 9.1 Deterministische Pipeline statt manueller Timelines
Manuelles Schreiben von `timeline.json` ist abgeschafft. Alle Spielzüge durchlaufen dieselbe Kette:
1. `Event / Blueprint` (JSON-Spezifikation)
2. `Playbook-Kompilierung` (`event_ingest.py`)
3. `Kanonische SSOT-Timeline` (Resolver mit Weltmeter-Physik)
4. `Multi-View-Projektion` (`pitch.py` / `multiview_projection.py`)
5. `FFmpeg Broadcast Composite` (9:16-Crop, Scorebug, Lower Third, Audio)

### 9.2 Blueprints ([`config/scenarios/`](../config/scenarios/))
Kanonische Kern-Archetypen: `through_ball_16m.json`, `chip_over_gk.json`, `square_pass_tapin.json`, `penalty_panenka.json`, `freekick_layoff.json`, `corner_short.json`. Daneben liegen Deadball-Varianten (`deadball_01` … `deadball_07`), Sonderfälle (`shot_deflected_goal`, `rebound_gk_fumble`, `rebound_post_tapin`) und reale Bundesliga-Tore (`real_bundesliga_*`).

### 9.3 CLI ([`tools/scene_lab.py`](../tools/scene_lab.py))
* `python tools/scene_lab.py --list` — alle Vorlagen.
* `python tools/scene_lab.py --scenario <id> --preview` — Validierung ohne Video-Render.
* `python tools/scene_lab.py --scenario <id> --view side_view --render` — finales 9:16-Video (nur auf ausdrückliche Anforderung).
* `python tools/scene_lab.py --scenario <id> --override shooter_id=kane --preview` — Parameter zur Laufzeit überschreiben.
* `python tools/scene_lab.py --fetch-bundesliga` — Bundesliga-Spiele und Tore aus StatsBomb Open Data.
* `python tools/scene_lab.py --match-id 3895167 --goal-index 0 --preview` bzw. `--view front_view --render` — reale Bundesliga-Tore validieren bzw. rendern.
