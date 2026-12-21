# OverTurbo Entwickler-Tagebuch & Decision Log (Changelog)

> Dieses Dokument dient als fortlaufendes Logbuch für detaillierte Problem-Diagnosen, mathematische Herleitungen und Root-Cause-Analysen. Es wird bei größeren Meilensteinen ergänzt oder konsolidiert.

---

## [2026-12-19 … 2026-12-21] Loop-Playback (`action_playback.json`), Compositor-Fixes, Kader-Audit & Stuttgart `part2`
* **Loop- & Ping-Pong-Playback:** 3-Phasen-Steuerung (Intro/Loop/Outro) mit Soft-Exit und Hardlink-Remap über `config/engine/action_playback.json` verifiziert; Split-Drift in Compositor/Splitter behoben. Bestehendes Werder-Bremen-Set (`away`: 14 Spieler × 44 Actions) muss dafür nicht komplett neu gerendert werden.
* **Kader- & Archiv-Hygiene:**
  * `werder_bremen\away` und `bayer_leverkusen\away` (je 14 Spieler, 44 Actions) abgeglichen: Bei Leverkusen/`bade` wurde `scissor_kick_r\scissor_kick_l` eine Ebene hochgeschoben (alle 8 `CAM_*` mit je 90 WebPs intakt) und `.ipynb_checkpoints` entfernt. *(Hinweis: Ein älteres `bayer_leverkusen__away.tar` in Drive kann den alten Stand noch enthalten.)*
  * `vfb_stuttgart__away.tar` (~1,05 GB) lokal entpackt (71.773 Dateien entpackt, 229 unverändert übersprungen) → 17/44 Actions vorhanden, exakt 27 Actions (`MISSING_STUTTGART_AWAY`) fehlen bei allen 14 Spielern.
* **Colab-Watcher & Input-Fix:**
  * Alle 14 `vfb_stuttgart`-JSONs in `Overturbo_Input/` von `"kit_id": "home"` auf `"away"` korrigiert (Backup unter `C:\overturbo\_tmp_stuttgart_input_backup`).
  * Watcher-Zelle (`overturbo_factory.ipynb`) um `RUN_MODE` (`STUTTGART_PART2` / `FULL_AWAY`), `pack_only_actions=True`, `skip_hydrate=True`, `--exclude=.ipynb_checkpoints --exclude=._*`, Überschreibschutz und Größenprüfung vor `os.replace` erweitert.
  * `batch_prerender_squad.py`-Audit-Befund festgehalten: Pre-Flight-Audit zeigt ungefilterte Rollen-Actions (`0/41` = `574`), während `--action` die eigentliche Queue (`act_jobs`) filtert. Drift bei `get_actions_for_role("outfield")`: lokal **38** (identisch zu `action_library.json`), Colab-Remote **41**, volles Referenzset **44** (inkl. 6 `celebrate_*`).
* **Offen:** `vfb_stuttgart__away_part2.tar` nach Abschluss lokal zusammenführen (44/44-Check); danach restliche `FULL_AWAY`-Kader mit expliziter 44er-Liste (ohne `gk` im selben Batch) rendern; optional `jog`-Glättung in Blender und spätere SSOT-Umstellung für `frame_end - 1` über `action_playback.json`.

## [2026-12-16 … 2026-12-18] Modulares Deadball-System im `open_play`-Sequencer, 3-Act Cross-View-SSOT & Colab-L4-Watcher
* **Ausgangslage:** Ecken und Freistöße liefen nur über die Legacy-Resolver (`corner_timeline.py`, `freekick_timeline.py`) bzw. eigene Formulare im Director-Pult. Im 3-Akt-Broadcast (`front_to_closeup_to_goal_replay`) standen passive Spieler in Act 1 und Act 3 an unterschiedlichen Orten, und Nicht-Tor-Ausgänge (`saved`, `rebound`, `miss`) landeten trotzdem im Tor.
* **Lösung & Implementierung (Commit-Reihe `ec157e4` … `cd3eec5` auf `feat/stylized-appearance`):**
  1. *Defense & Attack Support*: deterministische Restverteidigung (`engine/pipeline/resolvers/defense_behavior.py`, Modelle `compact_back4`, `low_block`, `high_press_recovery`, `corner_box_defense`), entkoppelte Corner-Support-Bots (`attack_support.py`), Face-the-Ball-Hysterese und Back-4-Phasen-Desync (`open_play_primitives.py`).
  2. *Virtuelle 9:16-Broadcast-Kamera* (`engine/pipeline/broadcast_camera.py`) mit Step-Fokus und erhaltenem Celebration-Tail; „Simulate Once, Project N Times“ (`engine/pipeline/multiview_projection.py`) für `front_view`, `side_view` und `goal_review`.
  3. *Volley 32f*: `volley_l` / `volley_r` mit `contact_frame = 15`, 8-Wege-`contact_anchor` und einheitlichem Luft-Kontakt-SSOT.
  4. *Deadball im Sequencer*: `corner_kick` und `free_kick` (`direct_shot` & `cross`) in `open_play_steps.py` inkl. Legacy-Brücken `openCornerInModularSequencer()` / `openFreekickInModularSequencer()` in `api/index.html`, sauberem State-Reset beim JSON-Load und JS→Pydantic→3-Act-Contract-Test.
  5. *Freistoß-SSOT*: gemeinsamer Mauer-Helper (`deadball_wall.py`, 9,15 m auf der Bodenlinie Ball → Tor, Spieler quer zur Schusslinie), `contact_frame`-Timing aus `free_kick_{l,r}.json`, eingebettete Anlauf-Route (`runup_start_frame = 5` → `contact_frame = 23`, `runup_distance_m = 1.8`), harter 9,15-m-Schutz vor `t_kick` (auch nach Ambient-Injection und Min-Separation), Attacking-Support-Bots mit Schusskorridor-Guard (nur Auto-Bots), Mauer-Überflug und Bauchbinde `FREISTOSS`.
  6. *Outcomes & GK*: Outcome-Normalisierung (`_normalize_shot_outcome`: `saved` → `gk_catch`, `rebound` → `gk_block`, `miss` → `miss_wide`), GK-Dive rückwärts über `contact_frame` auf `t_save` ausgerichtet, Abpraller-Steuerung inline auf der `free_kick`-Karte (`rebound_target_pos` / `rebound_target_actor` / `rebound_apex_px`) statt GK-Track, Post-Catch-`idle` und X-Deadzone gegen `CAM_side_*`-Flackern.
  7. *3-Act Cross-View-SSOT*: `_sync_passive_entities_cross_view` in `goal_review_replay.py` überträgt Verteidiger, Support- und Ambient-Spieler aus Act 1 in Act 3 über torrelative Weltkoordinaten; Act-1-Zoom kommt vor dem Wipe auf dem Torschützen an; `celebration_closeup` nur noch bei echtem Tor.
  8. *Colab L4 Factory*: `overturbo_factory.ipynb` (Kit-Mode-Mapping `kit` / `kit_id` → `*_plus_gk`, wiederhergestelltes `_kits_for_modes`, AST-Guard-Test `tests/test_colab_watcher_notebook.py`).
* **Verifikation:** `tests/test_deadball_open_play_handoff.py`, `tests/test_freekick_cross_trajectory_and_gk_grounding.py`, `tests/test_ui_api_director_panel.py`, `tests/test_colab_watcher_notebook.py` grün.

---

## [2026-11-16] TV-Kamera-Perspektiven-Parität („Weg A“) & Zweites Reales Bundesliga-Tor (Deniz Undav)
* **Problem & Ausgangslage:**
  - *TV-Perspektive & Angriffsrichtung*: In echten Fernsehübertragungen der Bundesliga (DFL-Führungskamera auf der Haupttribüne) bleibt die Kameraposition das gesamte Spiel über fest verankert. In der 2. Halbzeit tauschen die Mannschaften die Spielhälften. Greift das Auswärtsteam (wie der VfB Stuttgart in Leverkusen) in Halbzeit 2 an, stürmt es von links nach rechts auf das rechte Tor (`away_side`). Die bisherige OverTurbo-Pipeline transformierte generische `side_view`-Aufrufe standardmäßig immer auf das linke Tor (`home_side`), was für 2. Halbzeiten die reale TV-Ausrichtung spiegelte.
  - *Open-Play aus Spielaufbau*: Tore, die aus einem Abstoß (`From Goal Kick`) oder Einwurf resultierten, wurden von StatsBomb zwar als `Open Play` Schuss gewertet, im Payload jedoch unter `play_pattern: "from_goal_kick"` geführt, was die Schema-Validierung blockierte und fälschlicherweise in Freistoß-Routen abbog.
* **Lösung & Implementierung:**
  1. *Automatische TV-Angriffsrichtung („Weg A“ via `resolve_broadcast_target_goal_side`)*:
     - Logik nach DFL-Übertragungsstandard:
       * Halbzeit 1 (`period == 1`): Heimteam greift `away_side` (rechts) an, Auswärtsteam greift `home_side` (links) an.
       * Halbzeit 2 (`period == 2`): Heimteam greift `home_side` (Heimkurve, links) an, Auswärtsteam greift `away_side` (Gästekurve, rechts) an.
       * Explizite Vorgabe (`target_goal_side="home"` / `"away"`) hat stets Vorrang vor der Automatik.
     - Integration in `event_ingest.py`, `statsbomb_connector.py` und `scene_lab.py`.
     - Bei `--view side_view` wird das Zieltor automatisch auf `side_view_away` aufgelöst; die kanonische `front_view` bleibt strikt auf $lx = -52.5\text{m}$ (`home_goal_view`) verankert, um Box-Distanzen unverzerrt zu halten.
  2. *Reales Bundesliga-Tor 2: Deniz Undav (Bayer Leverkusen vs. VfB Stuttgart 2:2)*:
     - Spiel 3895320, Tor 1 (56:01). 17 Akteure bei $t_0$, 16 Akteure bei $t_1$.
     - Vorlage durch Josha Vagnoman (#24), Abschluss durch Deniz Undav (#26) gegen Michael Hein (#1).
     - Rotes VfB-Auswärtstrikot gegen grünes Heimtrikot, Scorebug VFB (Rot `#E30613`) vs. SVW (Grün `#1D9053`).
     - 2-Phasen-Regie: Live-Spielzug ohne Bauchbinde $\to$ Hero Celebration Close-Up ($2.45\times$) mit 3D-Bauchbinde und Spielerporträt.
* **Verifikation:**
  - 277 von 277 Tests grün (inkl. `test_weg_a_automatic_tv_broadcast_parity`).
  - Videos: `output/real_bundesliga_goal2_front_916.mp4` und `output/real_bundesliga_goal2_side_away_916.mp4`.

---

## [2026-11-16] Feinkalibrierung der Spielzug- & Kamera-Dynamik (Box-Crash, Staggered Runner-Budget & Zoom-Hub)
* **Problem & Ausgangslage:**
  - *Hektik & Massen-Sprint in `side_view`*: Bei `0.0s` sprinteten 8 Spieler synchron los und froren bei `2.0s` zeitgleich ein. Schnelle 3-Phasen-Blickwechsel wirkten unruhig. Root-Cause: Die Screen-X-Abstandsentzerrung ($\ge 85\text{px}$) verzerrte in der steilen Seitenansicht die physischen Meter drastisch ($> 10\text{m}$ Push), wodurch alle Spieler über die $1.2\text{m}$-Schwelle gedrückt wurden.
  - *Statuen & unzureichender Zoom-Hub in `front_view`*: Vier zentrale Spieler vor dem Tor verharrten im Stand-Idle (`CAM_back`), während der Querpass an ihnen vorbeilief. Zudem war die Kamera mit Start-Zoom $1.75\times$ so nah dran, dass beim Jubel-Close-Up kaum Dynamik entstand und der Passgeber Vagnoman am rechten Bildrand abgeschnitten war.
* **Lösung & Implementierung:**
  1. *Kanonische Abstands-Entzerrung im logischen Meter-Raum (`freeze_frame_resolver.py`)*:
     - `enforce_pairwise_actor_separation` operiert ausschließlich im logischen Meter-Raum ($lx, ly$).
     - Bei paarweiser Repulsion wird exakt derselbe Verschiebungsvektor $(dlx, dly)$ auf $P_0$ und $P_1$ angewendet $\to$ $\|P_1 - P_0\| = \text{konstant}$! Künstliche Dehnung von Trajektorien ist ausgeschlossen.
  2. *Beruhigung der `side_view` (Läufer-Budget & asynchrones Staggering)*:
     - Hartes Läufer-Budget (`MAX_AMBIENT_RUNNERS = 3`): Maximal 3 Akteure führen `fast_run` aus. Rückraum- und Flügelspieler verbleiben ruhig im Stand-Deadzone-Idle ($0.0\text{px}$ Drift).
     - Gestaffeltes Timing: Starts bei `0.05s`, `0.22s` und `0.40s` mit Laufzeiten von `1.10s`, `1.45s` und `1.75s`.
     - Beruhigtes Gaze-Tracking: Genau 1 sanfter Übergang zum Tor bzw. Jubel/Enttäuschung bei $t_{\text{goal}} + 0.40\text{s} + \text{jitter}$.
  3. *Belebung der `front_view` (Box-Crash & 2.45x Zoom-Punch)*:
     - Aktiver Box-Crash: Die 3 zentralen Tor-Akteure laufen während des Querpasses mit $2.2\text{m}\dots 3.2\text{m}$ schräg in den Fünfmeterraum / Pfostenbereich in `CAM_back_left` / `CAM_back_right`.
     - Weites Live-Framing: Kamera während des Querpasses zentriert zwischen Passgeber und Schütze ($x \in [1320, 1440]$, $y = 685.0$, `default_zoom_9_16: 1.70`). Passgeber, Box-Crash und Schütze sind simultan im Bild.
     - Spürbarer Zoom-Punch: Live-Spielzug bleibt bis $t_{\text{goal}} + 0.8\text{s}$ auf $1.70\times$ (front) bzw. $1.15\times$ (side). Ab $t_{\text{goal}} + 0.8\text{s}$ fährt die Kamera dynamisch auf $2.45\times$ (front, $+44\,\%$) bzw. $1.61\times$ (side) ins Hero Close-Up, wo die Bauchbinde einfährt.
     - Horizontales Panning in `side_view` mit Gauß-Filter (`sigma=2.2, radius=4`) stark geglättet.
* **Verifikation:**
  - 276 von 276 Tests grün (1 skipped).
  - Beide 9:16 Broadcast-Videos neu gerendert: `output/real_bundesliga_goal_front_916.mp4` (Front, 3.32 MB) und `output/real_bundesliga_goal_side_916.mp4` (Side, 2.88 MB).

---

## [2026-11-16] Meilenstein 5: StatsBomb 360 Open-Data Connector & Replay realer Bundesliga-Tore
* **Problem & Ausgangslage:**
  - *Reale Datenanbindung fehlte*: Bisherige Tests basierten auf handerstellten synthetischen Match-Events. Um die OverTurbo-Pipeline für den Live-Betrieb und professionelles Scouting vorzubereiten, musste ein nativer Ingest-Konnektor für reale Spieldaten geschaffen werden.
  - *Kader-Asset-Abdeckung*: Historische Spiele enthalten Spieler und Gegner, die noch nicht als 8-Kamera-Sprites vorgerendert sind. Es bedurfte eines deterministischen Smart-Squad-Mappings auf unseren 22-Spieler-Ready-Kader (`vfb_stuttgart` & `werder_bremen`), um Renderausfälle durch fehlende Blender-Assets komplett auszuschließen.
* **Lösung & Implementierung:**
  1. *StatsBomb 360 Open-Data Connector (`engine/pipeline/core/statsbomb_connector.py`)*:
     - Automatischer Download von `events/{match_id}.json` und `three-sixty/{match_id}.json` aus StatsBomb Open Data mit lokalem Cache in `data/statsbomb_cache/` und Offline-Fixture-Fallback.
     - Headless SSOT Event-Merge über `event["id"] == frame["event_uuid"]`.
     - Sequenz-Extraktor für Tore: Findet zu jedem Tor ($t_1$) das Vorlagen-Event ($t_0$ via `shot.key_pass_id` oder vorherige Spielaktion), extrahiert reale Koordinaten, Tor-Zieldaten und beide 360-`freeze_frame`-Arrays (mit je 11 Spielern).
     - Smart Squad Mapping: Mappt reale Torschützen (wie Chris Führich $\to$ `fuehrich`, Josha Vagnoman $\to$ `vagnoman`, Deniz Undav $\to$ `undav`) exakt auf vorgerenderte Sprites und Gegner deterministisch auf `werder_bremen` (`away` / `gk_away`), wodurch 100% aller 360-Spieler fehlerfrei gerendert werden.
  2. *Integration in `tools/scene_lab.py` (CLI für reale Spiele)*:
     - `python tools/scene_lab.py --fetch-bundesliga`: Sucht und listet Bundesliga-Spiele (insb. VfB Stuttgart & Werder Bremen) inkl. aller Tore.
     - `python tools/scene_lab.py --match-id <id> --goal-index <idx> --preview`: Schnelle Validierung & Prüfung in Sekundenbruchteilen.
     - `python tools/scene_lab.py --match-id <id> --goal-index <idx> --view front_view --render` (bzw. `--view side_view`): Rendert das reale Bundesligator als 9:16-Broadcast-Clip.
  3. *Erster echter Härtetest (VfB Stuttgart vs. Bayer Leverkusen 39' Führich)*:
     - Reales Spiel 3895167 (10.12.2023) geladen.
     - Vorlage von Josha Vagnoman (`[116.1, 54.4]`), Abschluss von Chris Führich (`[115.7, 35.5]` $\to$ `[120.0, 37.7, 0.0]`, flach links).
     - Als Referenz-Szenario exportiert: `config/scenarios/real_bundesliga_stuttgart_goal.json`.
     - In beiden Perspektiven erfolgreich gerendert: `output/real_bundesliga_goal_front_916.mp4` (Front, 3.36 MB) und `output/real_bundesliga_goal_side_916.mp4` (Side, 4.51 MB).
* **Verifikation:**
  - Dedizierte Test-Suite `tests/test_statsbomb_real_backtest.py` (3/3 Tests: 360-Merge, Torsequenz-Extraktion, $0.0\text{ px}$ Drift, $v \le 9.5\text{ m/s}$, 16m-Parität) erfolgreich durchgeführt.
  - Vollständige Pytest-Suite: **266 passed, 1 skipped in 201.12s (100% grün)**.

---

## [2026-11-16] Option B: Live-Data Ingest, StatsBomb 360 Playmobil Resolver, 16m Parität & Scene Lab SOP
* **Problem & Ausgangslage:**
  - *Diskrepanz der Schussposition zwischen Kameras*: Im `side_view`-Render lag der Abschluss zuvor bei $10.7\,\text{m}$ bzw. $13.1\,\text{m}$, während er in der Benchmark-`front_view` exakt an der 16-Meter-Linie stattfand (`16.1M · TOR`).
  - *Kader- & Pfad-Abweichungen*: Umstehende Spieler variierten zwischen den Ansichten oder zeigten Mikro-Drifts in Stand-Phasen.
  - *Manuelles Timeline-Coding*: Die Pflege statischer `timeline.json`-Dateien war zeitaufwändig und anfällig für Kamera-Desynchronisationen.
* **Lösung & Implementierung:**
  1. *SSOT Pitch-Homographie Transformation (`transform_timeline_between_views` in `engine/pipeline/core/pitch.py`)*:
     - Jede Spielszene wird als SSOT-Grundwahrheit in der kanonischen Ansicht (`home_goal_view`) kompiliert.
     - Sämtliche Akteurs-Spawns, Relativrouten, Blickwinkel (8-Camera Ring) und Ball-Flugbahnen werden verlustfrei über reale FIFA-Spielfeldkoordinaten ($105\text{m} \times 68\text{m}$) in jede beliebige Zielkamera (`side_view_home`, `CAM_45`) umgerechnet.
     - Mit `end_x = 98.7, end_y = 40.0` trifft der Steilpass exakt bei $lx = -33.86\,\text{m}$ ein – der Schuss findet in Front- und Side-View haargenau auf der 16m-Linie statt ($16.1\,\text{m}$ Distanz, Lower Third `16.1M · TOR`).
  2. *StatsBomb 360 `freeze_frame` Playmobil Resolver (`freeze_frame_resolver.py` & `ambient_actors.py`)*:
     - Echte Spielerkoordinaten aus dem Feed werden per Hungarian Matching (`scipy.optimize.linear_sum_assignment`) zwischen $t_0$ und $t_1$ getrennt nach Teams verknüpft.
     - Harte physikalische Realismus-Gesetze: $v \le 9.5\,\text{m/s}$ Velocity-Gating, Zero Pop-In / Drop-Out, Anti-Moonwalk Locomotion Pacing ($d / 5.8$) und Stand-Deadzones mit strikt $0.0\,\text{px}$ Drift.
     - Dynamisches Painter's Z-Sorting nach Rasentiefe (`ground_y`) und Freihaltung des Schuss-, Pass- und Jubellauf-Korridors.
  3. *Einheitliche Standard Operating Procedure (SOP) für Deadballs & Open Play*:
     - Deadballs (Elfmeter, Freistöße, Ecken) und Open Play folgen derselben 4-Stufen-Pipeline.
     - Die spezialisierten Resolver (`penalty_timeline.py`, `freekick_timeline.py`, `corner_timeline.py`) fungieren als deterministische Regel-Engines.
  4. *Kanonische Blueprints (`config/scenarios/`) & Scene Lab Runner (`tools/scene_lab.py`)*:
     - 6 vorgefertigte Blueprints für die Kern-Archetypen (`through_ball_16m`, `chip_over_gk`, `square_pass_tapin`, `penalty_panenka`, `freekick_layoff`, `corner_short`).
     - CLI-Tool mit `--list`, `--preview` (2s Validierung), `--render` (FFmpeg MP4) und `--override`.
* **Verifikation:**
  - Beide 9:16 Broadcast-Videos erfolgreich gerendert: `output/live_data_ingest_showcase_916.mp4` (Front) und `output/live_data_ingest_showcase_916_side_view_home.mp4` (Side) mit visueller 16m-Präzision.
  - Dedizierte Testsuiten `tests/test_freeze_frame_realism.py` (7 Tests) und `tests/test_doppelpass_flank_and_view_parity.py` (3 Tests) grün. Gesamtsystem: **236/236 Tests grün**.

---

## [2026-10/11] Konsolidiert aus `handover.md` (ehem. Kap. 3.8–3.13): Action Rigging, Choreographien, Action Library, Audio-SFX, GK-Aktionswahl & Live-Ingest-Details
> Bei der Entschlackung des Handovers (2026-12-18) verlustfrei hierher übernommen. Testzähler entsprechen dem damaligen Stand.

### Action Rigging, Wall Freeze Architecture & Shot Dynamics (ehem. 3.8)
* **Auto-Rig Pro Coordinate Alignment**: In `blender/player.blend` ist für `c_root_master.x` Achse 1 (Local Y) die vertikale World-Z-Höhe (+38 cm Apex) und Achse 2 (Local Z) die konstante World-Y-Tiefe (0.000 m Drift). Alle damals 52 Actions per `use_fake_user = True` gegen Garbage Collection gesichert.
* **Mauer-Freeze-Architektur (Schutzpose)**: In `playbook_helpers.py` friert die Freistoßmauer ab $t = 0$ bis zum Absprung in Frame 1 von `wall_jump` ein und verharrt nach der Landung im Freeze-Frame 40.
* **Native Single-Frame FFmpeg Integration**: `player_segments.py` und `timeline_to_composite.py` erzeugen für Freeze-Steps `png_single`-Layer, die FFmpeg per `-framerate fps -loop 1 -i <file>` wiederholt.
* **Freistoß-Timing & engere Flugkurve**: In `ball_and_shots.json` und `freekick_timing.json` wurde `curve_magnitude` von 185 auf 95 px gestrafft, `shooter_idle_pre_sec` von 2.5 s auf 1.0 s verkürzt und die Schussgeschwindigkeit auf 26.5 m/s (~95 km/h, 0.92 s Flug) beschleunigt. Der Mauer-Absprung ist an Fußkontakt und Ballüberquerung gekoppelt.

### Option 2: Indirekter Freistoß, Zweikampf/Grätsche & Lupfer (ehem. 3.9)
* **C3: Indirekter Freistoß (Layoff)**: `"layoff"`-Block in `freekick_timing.json` (`passer_approach_dur_sec: 0.45`, `ball_roll_dur_sec: 0.40`, `offset_x_px: 55.0`, `offset_y_px: -15.0`, `passer_runout_dur_sec: 0.60`). In `freekick_timeline.py` startet Passer A aus `idle` → `bind_idle_to_run` → Antritt → `pass_r/l` (Trim 8..39, Kontakt Frame 15) bei $t_{\text{layoff}}$ und läuft via `bind_run_to_idle` → `idle` aus. Shooter B startet zeitversetzt (`idle` → `bind_idle_to_run` → `fast_run`) und trifft den rollenden Ball bei $t_{\text{kick}}$. Mauer (`wall_jump`, `freeze_frame: 1`) und GK (`gk_idle`) bleiben bis $t_{\text{kick}}$ eingefroren.
* **C1: Zweikampf & Grätschen**: Verteidiger nutzt `slide_tackle` (1..54, `HUB_RUN` → `HUB_RUN`, Kontakt Frame 18 / 0.60 s, Aufstehen ab Frame 35..54), Gefoulter `get_tackled` (1..49, `HUB_RUN` → `GROUND_FIELD`). Fall A (Liegenbleiben): Ground-Freeze (`freeze: True, freeze_frame: 49, start_frame: 49`), der Freeze-Guard in `action_hubs.py` verhindert jede Aufsteh-Bridge. Fall B (Weiterspielen): automatisch `bind_ground_to_run` bzw. `bind_ground_to_idle` (1..12).
* **C2: Lupfer / Chip**: `chip` und `lob` in `ball_and_shots.json` kalibriert (`zenith_meters: 3.9`, `speed_mps: 17.0`, `apex_p: 0.48`, `spin_degrees: 360.0`, `flight_duration: 1.15`). In `gk_resolver.py` spekuliert der GK flach mit `gk_block_short_l/r` (1..60) bzw. `gk_falling` (1..69) und friert in `GROUND_GK` ein.
* **Tests**: `tests/test_indirect_freekick_layoff.py`, `tests/test_open_play_tackle_and_ground_freeze.py`, `tests/test_chip_shot_physics_and_gk_reaction.py` (damals 104 Tests grün).

### Option 1: Action Library Manifest (B1) & Action Factory (B2) (ehem. 3.10)
* **B1 (`config/engine/action_library.json`, `engine/pipeline/core/action_library.py`)**: Rollen-Filterung der damals 56 Action-JSONs in Outfield (37) und GK (19) ohne Überlappung (spart 43,1 % bzw. 56,9 % Renderzeit pro Spieler). `get_action_render_trim(act)` liefert exakt `timing.frame_start`..`timing.frame_end`. `assert_action_assets_available()` wirft bei fehlenden Frames `ActionAssetMissingError` (Read-Only-Guard). `audit_player_action_library()` prüft Frames und Metadaten (`face_texture`, `face_mtime`, `hair_type`, Trims).
* **B2 (`engine/blender_core/action_factory.py`)**: (1) Validierung des ARP-Rigs, Slot 1, `use_fake_user`, $2\pi$-Euler-Korrektur (`detect_and_fix_euler_flips`); (2) 4-Frame-Kosinus-Glättung an den Hubs (`HUB_IDLE`, `HUB_RUN`, `HUB_GK`, `HUB_GK_BALL`); (3) 3D-zu-2D-Auto-Anchor der Bones `sole_center`, `hand_center`, `head_top`, `root` über alle Kameras inkl. automatischer Aktualisierung der Action-JSONs.
* **Tests**: `tests/test_action_library_and_factory.py` (6 Tests; damals 110 Tests grün).

### Option 3: Event-getriebene Audio- & Sound-FX Engine (ehem. 3.11)
* **SSOT `config/engine/audio_sfx.json`**: Ambient `crowd_base` (0.45, 0.3 s Fade-in, 0.8 s Fade-out), `goal_roar` (0.85, 50 ms nach Tor, 4.5 s), `miss_sigh` (0.65, 100 ms nach Fehlschuss/Save, 2.5 s); Event-Cues `referee_whistle` (−350 ms vor Anlauf), `kick_power` (0.90), `kick_pass` (0.70), `kick_chip` (0.75), `kick_header` (0.80), `tackle_slide` (0.75), `wall_hit` (0.85), `post_crossbar_hit` (0.95), `gk_glove_catch` (0.80), `gk_deflect` (0.85), `net_ripple` (0.85); Commentary-Ducking (`ambient_attenuation_db: -8.0`, `attack_ms: 150`, `release_ms: 400`).
* **`engine/pipeline/core/audio_sfx.py`**: synthetischer WAV-Generator (14 Dateien, 16 Bit, 44.1 kHz in `assets/sfx/`), Cue-Extraktor `extract_audio_cues_from_timeline` (millisekundengenaue `timestamp_ms` für alle Playbook-Typen), Filtergraph-Builder `build_ffmpeg_audio_filtergraph` (`adelay`, `volume`, `afade`, `amix`).
* **Tests**: `tests/test_audio_sfx_engine.py` (5 Tests; damals 115 Tests grün).

### GK-Aktionswahl (lange Ecke vs. Chip-Heuristik) & Audio-Polish (ehem. 3.12)
* **Root Cause**: `gk_resolver.py` wertete pauschal `zenith_val >= 3.5` als Lupfer, wodurch `dipper`-Freistöße ($zenith = 8.0$ m) und Weitschüsse den GK in `_resolve_chip_goalkeeper` flach einfroren — selbst bei Schüssen in die lange Ecke (316 px entfernt). **Lösung**: `is_chip` nur noch bei echter Trajektorie (`chip`, `lob`) oder `is_chip=True`; Weitschüsse führen `gk_jump_r/l` mit vollem Hechtsprung aus.
* **Audio-Polish**: 2-Pol-Tiefpass (`TwoPoleLP`) und phasenintegral-basierte Sweeps; `crowd_ambient` (500 Hz Rosa-Rauschen + 110/165 Hz), `referee_whistle` (2450 + 2680 Hz, 28 Hz Triller, 25 ms Attack), `kick_power` (155 → 46 Hz), `net_ripple` (200 Hz Thud + 900 Hz), `crowd_goal_roar` (130/195 Hz + 650 Hz Bandpass). Pegel in `audio_sfx.json` gesenkt (Ambient 0.45 → 0.22, Pfiff 0.45, Schuss 0.65); Fix in `worker_composite_layers.py` (`volume` wurde ignoriert) plus `alimiter=limit=0.92:level=false` im Mix.
* **Test**: `test_dipper_and_far_corner_freekick_gk_full_dive` in `tests/test_chip_shot_physics_and_gk_reaction.py` (damals 116 Tests grün).

### Ergänzungen zu Option B / Meilenstein 5 (ehem. 3.13–3.14)
* **Headless Match-Event Ingestion** (`engine/pipeline/core/event_ingest.py`, `api/main.py`): `MatchEventPayload` (Opta 0..100, StatsBomb 120×80, Logical Meters) kompiliert in unter 20 ms das passende Playbook (`OpenPlayPlaybook`, `PenaltyPlaybook`, `FreekickPlaybook`, `CornerPlaybook`) inkl. Tordistanz-/Typ-Label (`16.1M · TOR`, `11.0M · ELFMETER`, `25.9M · FREISTOSS`).
* **Kollisionsschutz**: No-Spawn Exclusion Corridor hält Pass-, Schuss- und Jubel-Laufwege frei; Stand-Deadzone unter 1,2 m mit 8-Wege-Blick auf den Ball (`resolve_actor_view_from_vectors(..., use_eight_way=True)`), ab 1,2 m Paced Run $t_{\text{run}} = \text{clamp}(d / 5.8, 0.45, t_{\text{window}})$ mit Hub-Bridges.
* **Kader-Parität**: identische Akteure (`deman`, `lynen`, `friedl`, `zagadou`, `mittelstaedt`, `vagnoman`, `stiller`, `karazor`), Laufzeiten (~0.5 s) und 0.0 px Drift über alle Perspektiven.

---

## [2026-10-20] Pitch-Perspektivischer Torwart-Sprung & Landing in Side View (`gk_resolver.py`, `tests/test_side_view_gk_jump_and_sidesteps.py`)
* **Problem & Root Cause:**
  - In `side_view` traten bei Ecken und Flanken nach der vorherigen Heuristik zwei kritische Fehler auf:
    1. *Phantom-Ball bei Toren*: Die kurzfristig getestete `gk_jump_short_r`/`l`-Aktion hat in Blender ab Frame 27 einen 3D-Ball fest im Sprite gebacken (`"supports_ball": true`). Wenn ein Tor fiel, hielt der Torwart einen Phantom-Ball in den Händen, während der echte Ball gleichzeitig im Tornetz zappelte.
    2. *Extrem überlanger Sprung & Landung außerhalb des Spielfelds*: Die 2D-Pixel-Formel `target_ground_y = (jump_x_contact + extra_x_land) * _slope_dy_dx_c + fwd_pitch_y` multiplizierte $-76\text{ px}$ mit $\text{slope} = -1.0$, was $+76\text{ px} + 10\text{ px} = +86\text{ px}$ in $Y$ erzeugte.  Der Keeper wurde so auf $X=384.7, Y=967.3$ geschleudert – über $70\text{ px}$ außerhalb des Spielfelds in die Stadionecke!
* **Lösung & Implementierung:**
  1. *Pitch-Perspektivische Berechnung via `pitch.logical_to_screen`*:
     - Die gesamte Sprungbahn wird nicht mehr über fehleranfällige Pixel-Steigungen interpoliert, sondern direkt in 3D-Spielfeldmetern berechnet und durch die Pitch-Homographie projiziert:
       - **Landung**: $lx_{\text{land}} = \text{base\_lx} \pm 1.2\text{ m}$ (in das Spielfeld vor die Torlinie), $ly_{\text{land}} = \pm 2.0\text{ m}$ (innerhalb der Pfosten).
       - **Apex (Scheitelpunkt)**: $lx_{\text{apex}} = \text{base\_lx} \pm 0.6\text{ m}$, $ly_{\text{apex}} = \pm 1.6\text{ m}$, mit vertikalem Lift in der Luft zum Ball hin.
     - **Ergebnis**: Symmetrische, proportionale Sprungweiten ($32\text{ px} \dots 48\text{ px}$ für die $\approx 78\text{ px}$ breite Toröffnung). Der Torwart landet absolut zentriert auf dem Rasen im Fünfmeterraum ($X > 413.5$ bei Home, $X < 2145.5$ bei Away).
  2. *Kein Phantom-Ball bei Toren*:
     - Bei Toren und Blocks ohne Ballbesitz wird `gk_jump_r` / `gk_jump_l` (`"supports_ball": false`) gefolgt von `roll_to_sit_right` / `roll_to_sit_left` genutzt.
     - Nur bei echten Paraden (`is_catch == True`) wird `gk_jump_catch_*` eingesetzt.
  3. *Minimierte Sidesteps*:
     - Der Sidestep vor dem Hechtsprung wurde in der Seitenansicht auf subtile $6.0\text{ px}$ skaliert.
  4. *Keeper Freeze Rule*:
     - Nach Erreichen der Landeposition am Ende des Sprungs bleibt die Position während des Abrollens und im finalen Freeze-Frame absolut statisch ($0.000\text{ px}$ Drift).
* **Verifikation:**
  - Neuer Regressionstest `test_side_view_corner_gk_short_jump_minimized_sidestep_and_forward_landing` in `tests/test_side_view_gk_jump_and_sidesteps.py`.
  - Sämtliche **79 von 79 Tests (100 %)** im Gesamtsystem grün.

---

## [2026-10-20] Fix Corner Kick Anchor Selection, Presets & Flag Positioning in Side View (`api/index.html`, `corner_timeline.py`, `pitch.py`, `freekick_timeline.py`)
* **Problem & Root Cause:**
  - In `api/index.html` waren die Preset-Buttons ("1. Pfosten", "Elfmeterpunkt", "2. Pfosten", "Fünfmeterraum", "Rückraum") mit festen Front-View-Koordinaten (`1100, 740`, `1282, 781`, etc.) verdrahtet. In `side_view` führten Klicks auf diese Presets dazu, dass das Ziel mitten ins Niemandsland im Mittelfeld oder auf die gegnerische Hälfte gesetzt wurde.
  - In `corner_timeline.py` wurden übergebene `corner_anchor_target`-Koordinaten blind über `pitch_front.screen_to_logical` umgerechnet. Klickte der Nutzer in `side_view:home` auf den Elfmeterpunkt ($X=776.5, Y=870.0$), interpretierte die Engine dies als Front-View-Punkt und projizierte den Kopfball-Abnehmer um über 340 Pixel ins Mittelfeld ($X=1115.5, Y=964.9$).
  - In `side_view:away` waren die Eckfahnen vertauscht: Beim Angriff auf das rechte Tor ($+X$) liegt die linke Angriffsflanke an der oberen Seitenlinie ($Y=-34.0\text{ m}$, Screen $X=1955.4, Y=680.9$). `corner_timeline.py` nutzte jedoch starr `corner_ly = 34.0`, wodurch der Schütze an der unteren Eckfahne ($X=2481.3, Y=1209.2$) spiegelverkehrt zur UI-Anzeige spawnte.
  - Bei der Jubelszene in der Seitenansicht drehte sich der Stürmer seitlich weg und lief seitwärts, anstatt sich zur Hauptkamera (`CAM_front`) zu drehen und nach vorne zur Seitenlinie zu jubeln.
  - In `pitch.py` (`transform_playbook_between_views`) wurden `corner_anchor_target`, `freekick_cross_anchor_target`, `rebound_anchor` und `finesse_anchors` beim Wechsel zwischen den Perspektiven noch nicht automatisch mitprojiziert.
* **Lösung & Implementierung:**
  1. *UI-Preset-Matrix & Reprojektion (`api/index.html`)*:
     - Einführung von `SIDE_CORNER_PRESETS` (`home` und `away`) und `FRONT_CORNER_PRESETS` für alle 5 Standard-Abschlusszonen:
       - `penalty`: Elfmeterpunkt ($776.5 / 870.0$ in Home, $1782.5 / 870.0$ in Away).
       - `five_meter`: Fünfmeterraum ($598.0 / 871.0$ in Home, $1960.5 / 871.0$ in Away).
       - `box_edge`: Rückraum / 16er-Kante ($1021.0 / 871.0$ in Home, $1538.0 / 871.0$ in Away).
       - `near_post` & `far_post`: Dynamisch an die gewählte Eckfahne (`left` vs `right`) gekoppelt (kurzer Pfosten = Pfosten auf der Seite der Eckfahne; langer Pfosten = gegenüberliegender Pfosten).
     - Bei Umschalten der Eckfahne (`onCornerSideChange`) aktualisieren sich `near_post` und `far_post` automatisch.
     - In `reprojectPlaybookUI` bleiben gewählte Presets beim Perspektivenwechsel erhalten und synchronisieren sich direkt auf die Subpixel-Position der Ziel-Kamera.
  2. *Flag-Geometrie & Kamera-Facing (`corner_timeline.py`)*:
     - Korrekte Vorzeichen für `corner_lx` und `corner_ly` für Home vs Away:
       - Home: Left = $(-52.5, +34.0)$ (unten, $Y \approx  1210$); Right = $(-52.5, -34.0)$ (oben, $Y \approx  681$).
       - Away: Left = $(+52.5, -34.0)$ (oben, $Y \approx  681$); Right = $(+52.5, +34.0)$ (unten, $Y \approx  1210$).
     - Ersetzung des naiven 90°-Rotations-Lookups durch `transform_cam_between_views` für Kicker, Striker und Torwart.
  3. *Robuste 3D-Homographie für Box-Targets (`corner_timeline.py` & `freekick_timeline.py`)*:
     - Automatische Erkennung, ob Zielkoordinaten in `side_view` oder `front_view` übergeben wurden, und Projektion via passender Pitch-Homographie.
     - Jubellauf in `side_view` dreht den Torschützen zu `CAM_front` und führt nach vorne zur unteren Seitenlinie (analog zu `penalty_timeline.py`).
  4. *Playbook-Transformation (`pitch.py`)*:
     - `transform_playbook_between_views` konvertiert nun `corner_anchor_target`, `freekick_cross_anchor_target`, `rebound_anchor` und `finesse_anchors`.
* **Verifikation:**
  - Neue dedizierte Test-Suite `tests/test_side_view_corner_anchors.py` mit 4 umfassenden Tests für Eckfahnen-Spawns, Blickwinkel, Target-Auflösung, Jubellauf, Keeper Freeze Rule ($0.000\text{ px}$ Drift) und Playbook-Transformation.
  - Sämtliche **78 von 78 Tests (100 %)** im Gesamtsystem grün.

---

## [2026-10-20] Smart Camera Framing & Zoom-Steuerung für Side Views in 9:16 (`playbook_helpers.py`, `penalty_timeline.py`, `freekick_timeline.py`, `open_play_steps.py`)
* **Zielsetzung:**
  - Die Zoom-Einstellung (`c_zoom_strength` / `zoom_strength`) wirkt nun in der 9:16-Portrait-Ansicht für `side_view` (`side_view:home` und `side_view:away`) aktiv und intelligent – analog zur `front_view`.
  - Der Ball und der Schütze bleiben zwingend im Fokus, während gleichzeitig "clever" maximal viel vom Tor und 16er-Raum sichtbar gehalten wird.
* **Problem & Root Cause:**
  - Bislang berechneten die Resolver für `side_view` in 9:16 den Kameraausschnitt statisch über den Mittelwert `(ball_x + goal_x) / 2.0`, ohne `calculate_smart_camera_framing` zu nutzen.
  - Bei 9:16 (sichtbare Breite $W_{\text{vis}} = 810 / Z = 450\text{ px}$ bei $Z = 1.8$) und einem Abstand von ca. $480\text{ px}$ zwischen Elfmeterpunkt ($X = 776.5$) und Tor ($X \approx 295..413$) führte der Mittelpunkt ($X = 536.2$) dazu, dass der Ball und der Schütze ($X \approx 807$) am rechten Bildschirmrand abgeschnitten wurden! In `away` passierte dasselbe spiegelbildlich links.
* **Lösung & Mathematische Modellierung:**
  1. *Erweiterung von `calculate_smart_camera_framing` (`playbook_helpers.py`)*:
     - Unterstützt nun neben `front_view` auch explizit `side_view` (automatisch via `bg_ctx["view_id"]` oder `is_side_view=True`).
     - **Home (`dx < 0`, Tor links):**
       - Richtet die Kamera so aus, dass Schütze und Ball nah am rechten Bildschirmrand positioniert werden (`cam_x_min = right_actor - r_half + padding_px`).
       - Dadurch öffnet sich das 9:16-Bildfenster nach links hin zum Tor und zeigt maximal viel vom 16er und Torraum.
       - Wenn bei kleinerem Zoom ($Z \le 1.25$) Tor und Schütze beide ins 9:16 Bild passen, zentriert die Kamera symmetrisch zwischen beiden (`cam_x = max(cam_x_min, (target_x + right_actor) / 2)`).
     - **Away (`dx > 0`, Tor rechts):**
       - Richtet die Kamera so aus, dass Schütze und Ball nah am linken Bildschirmrand positioniert werden (`cam_x_max = left_actor + r_half - padding_px`).
       - Das Bildfenster öffnet sich nach rechts hin zum Gast-Tor.
       - Bei kleinerem Zoom wird symmetrisch zwischen Schütze und Tor zentriert (`cam_x = min(cam_x_max, (left_actor + target_x) / 2)`).
     - **Vertikale Zentrierung (Y-Achse):**
       - Zentriert den Ausschnitt um die Ball- und Torlinienhöhe mit 50px Headroom für Flugkurve und Querlatte: `cam_y_ideal = (ball_y + target_y) / 2.0 - 50.0`.
  2. *Anbindung der Resolver (`penalty_timeline.py`, `freekick_timeline.py`, `open_play_resolver.py`, `open_play_steps.py`, `corner_timeline.py`)*:
     - Ersetzen der statischen Mittelwert-Formeln durch `calculate_smart_camera_framing(..., zoom=zoom_strength, is_side_view=True)`.
     - Der Ziel-Pan bei Torerfolg (`impact_cam_x`) steuert in `penalty_timeline.py` nun präzise das Tornetz an ($293.5\text{ px}$ in Home bzw. $2265.5\text{ px}$ in Away), analog zu den anderen Resolvern.
* **Verifikation:**
  - Neue dedizierte Test-Suite `tests/test_side_view_9_16_smart_camera.py` mit 5 Tests für Home/Away Penalty-Framing bei $Z=1.8$ und $Z=1.2$, Freekicks, 16:9-Pass-Through und direkte Geometrie-Prüfung.
  - Sämtliche **74 von 74 Tests (100 %)** im Gesamtsystem grün.

---

## [2026-10-19] Fix Freekick Distance Measurement in Front View Away (`api/index.html`)
* **Symptom:**
  - Im Director Panel (`api/index.html`) unter `Front Away` (`front_view:away`) zeigte die Distanz-Anzeige (`#distanceOverlay` und `#freekick_pos_status`) bei einem Klick an die Strafraumgrenze (~22–24m) fälschlicherweise `Distance: 83.4m` an.
* **Root Cause:**
  - In `calculateFreekickDistance(rawX, rawY)` in `api/index.html` wurde `targetGoalX` wie folgt bestimmt:
    `const targetGoalX = (goal_side === 'away') ? 52.5 : -52.5;`
  - Da bei `front_view:away` `goal_side === 'away'` ist, wurde das Zieltor bei $X = +52.5\text{ m}$ (am gegenüberliegenden Ende des Platzes) angenommen, anstatt bei $X = -52.5\text{ m}$ (dem Tor direkt vor der Front-Kamera).
  - Der Vektor zum Tor berechnete sich daher zu $|-30.8\text{ m} - (+52.5\text{ m})| = 83.3\text{ m}$.
* **Lösung:**
  - In `calculateFreekickDistance(rawX, rawY, optViewId, optGoalSide)` in `api/index.html` wird `targetGoalX` nun unter Berücksichtigung von `view_id` ermittelt:
    `const targetGoalX = (vId === 'side_view' && gSide === 'away') ? 52.5 : -52.5;`
  - In `front_view` (sowohl `home` als auch `away`) ist das anvisierte Tor immer bei $X = -52.5\text{ m}$.
  - Nur in `side_view:away` greift das Team das Tor bei $X = +52.5\text{ m}$ an.
  - Dadurch liefert der Klick an die Strafraumgrenze in `front_view:away` exakt wie in `front_view:home` $21.7\text{ m}$ (bzw. $11.0\text{ m}$ am Elfmeterpunkt).
* **Verifikation:**
  - Neuer Regressionstest `test_freekick_distance_calculation_front_view_away` in `tests/test_ui_api_view_wiring.py`.
  - Sämtliche **69 von 69 Tests (100 %)** grün.

---

## [2026-10-19] WP D: TV-Broadcast Highlight-Flow (Side Live + Celebration Zoom -> Front Replay) & UI Quick-Switch Bar
* **Zielsetzung & Umfang:**
  - Implementierung eines vollwertigen TV-Broadcast Highlight-Ablaufs bei Toren (`side_to_front_replay`), nahtlose Überkreuz-Transformation zwischen `side_view:away` und `front_view:away`, dynamischer Celebration-Zoom in der Seitenansicht und eine elegante Kamera-Schnellwahlleiste direkt über dem Vorschau-Canvas.
* **1. Überkreuz-Transformation `side_view:away <-> front_view:away` (`pitch.py` & `api/index.html`):**
  - *Problem:* `side_view:away` greift das rechte Tor ($+X$) an, während `front_view:away` dieselbe Torgeometrie wie `front_view:home` ($-X$ Basis) nutzt (nur mit Gast-Wappen und Rechts-Jubel). Wenn nur auf `from_goal_side != to_goal_side` geprüft wurde, spiegelten sich die Achsen bei `side_view:away` zu `front_view:away` nicht.
  - *Lösung:* In `engine/pipeline/core/pitch.py` (`transform_point_between_views`, `transform_cam_between_views`) und `api/index.html` (`transformPointBetweenViewsJS`, `transformCamBetweenViewsJS`) wird nun robust geprüft, ob zwischen `side_view:away` und einer anderen Ansicht gewechselt wird: `(from_view == "side_view" and from_side == "away") != (to_view == "side_view" and to_side == "away")`.
* **2. Dynamischer Celebration-Zoom in `side_view` (`timeline_to_composite.py`):**
  - Bei Torerfolg in `side_view` (`home` oder `away`):
    - *Bis $t_{\text{goal}} + 0.35\text{s}$*: Normale Kamera-Ansicht (in 16:9 `zoom = 1.0` auf das Halbfeld, in 9:16 Fokus auf Ball/Tor), damit der Schuss und der Netzeinschlag (`net_wobble`) voll sichtbar sind.
    - *Ab $t_{\text{goal}} + 0.35\text{s}$ bis Szenenende*: Sanfte Kamerafahrt (`ease_in_out`) auf die Position des Torschützen ($x = \text{shooter\_x}, y = \text{shooter\_y} - 55.0$) und Zoom auf **`zoom = 1.85`** (auch in 16:9).
    - Clamping in `worker_composite_layers.py` stellt sicher, dass der Viewport niemals den 2560x1440 Canvas-Rand verlässt.
* **3. Broadcast-Highlight-Modus (`side_to_front_replay`) mit Front-View Replay:**
  - *Segment 1*: Live-Spielzug in `side_view` (`home` oder `away`) mit dynamischem Celebration-Zoom bis zum Ende von `raise_arms`.
  - *Segment 2*: Automatischer Wechsel auf passende `front_view` (`front_view:home` bzw. `front_view:away`) via `transform_playbook_between_views`.
  - *Smart Replay Trimming (`trim_timeline_for_replay` in `playbook_helpers.py`)*:
    - Startet bei $\max(0.0, t_{\text{kick}} - 1.2\text{s})$ bzw. Beginn des letzten Assists/Flanke vor dem Schuss.
    - Endet bei $\min(\text{duration}, t_{\text{goal}} + 1.6\text{s})$ (Einschlag im Winkel, `net_wobble` und Ball-Rebound im Netz – ohne redundante Leerlauf-Vorlaufzeit und ohne doppelten Jubellauf).
    - Broadcast-Overlay: Fügt im Replay-Segment oben rechts ein dezentes `"REPLAY"`-Badge mit halbtransparenter Box hinzu (`drawtext:box=1:boxcolor=black@0.6`).
  - *Broadcast-Blende & Concatenation*:
    - Beide Segmente werden im Hintergrund gerendert und über FFmpeg per `xfade=transition=fadewhite:duration=0.2` (0.2s White-Flash-Blende) und `acrossfade=d=0.2` zu einem einzigen Highlight-Video zusammengefügt.
* **4. UI Camera Quick-Switch Bar (`api/index.html`):**
  - Kompakte, moderne Button-Leiste direkt oberhalb des rechten Vorschau-Canvas:
    - `[📺 Side Home (Links)]`
    - `[📺 Side Away (Rechts)]`
    - `[🥅 Front Home]`
    - `[🥅 Front Away]`
    - `[🎬 Broadcast Highlight (Side + Replay)]`
    - `[📦 Batch All (4 Views)]`
  - Synchronisiert sich bidirektional mit `c_view`, hebt den aktiven Button visuell hervor und projiziert das geplante Playbook live auf dem Canvas um.
* **Verifikation:**
  - Neue Test-Suite `tests/test_wp_d_broadcast_highlight.py` mit 6 dedizierten Tests für Überkreuz-Konvertierung, Celebration-Zoom Keyframes (`zoom: 1.0 -> 1.85`), Smart Replay Trimming, Assist-Priorität und Pydantic-Schema-Validierung.
  - Sämtliche **68 von 68 Tests (100 %)** grün.

---

## [2026-10-19] Front View Away Freekick & Ball Physics Fix (Mauer-Position, Ballkurve & Toreinschlag-Ecke)
* **Symptom:**
  - Bei Freistößen in `front_view:away` traten drei konkrete physikalische Defekte auf:
    1. Die Mauer stand **vor** dem Schützen (zwischen Schütze und Kamera bzw. direkt vor dem Schützen), anstatt in Richtung des Tores.
    2. Die Flugkurve des Balls war extrem verzerrt und schoss weit über den oberen Bildrand hinaus ins Leere ($Y < 0$).
    3. Der Toreinschlag fand in der falschen Ecke statt (z. B. `goal_left_corner` landete am rechten Pfosten bei $X=1438$), während der Torwart korrekt nach links hechtete.
* **Root Causes:**
  1. *Mauer-Position & Ausrichtung (`freekick_timeline.py`)*:
     - `direction` wurde fälschlicherweise für `is_away_goal` ohne Prüfung von `is_side_view` auf $+1.0$ und `goal_x` auf $+52.5$ gesetzt.
     - In `front_view` befindet sich das Tor im logischen Raum IMMER bei $X = -52.5$ (Blickachse Richtung $-X$).
     - Durch `direction = +1.0` berechnete `pitch.logical_to_screen(x0 + 9.15 * direction, y0)` die Mauer bei $Y \approx 976.6\text{ px}$ (hinter dem Ball und vor dem Schützen bei $Y \approx 908.8\text{ px}$), statt bei $Y \approx 800.7\text{ px}$ in Richtung Tor ($Y \approx 706.5\text{ px}$).
  2. *Ballkurve & Z-Höhenskalierung (`shot_resolver.py`)*:
     - In `shot_resolver.py` berechnete `goal_lx = -52.5 if not is_away else 52.5` ohne `is_side_view`-Prüfung das Tor bei $+52.5$.
     - Die Torbreiten-Berechnung griff auf die logischen Pfostenkoordinaten $X=+52.5$ hinter der Front-View-Kamera zu ($Y = 7912\text{ px}$), was $gw = 2857.3\text{ px}$ statt $255.2\text{ px}$ lieferte.
     - Dadurch explodierte `pixels_per_meter_z` von $34.86$ auf $390.35$ (Faktor 11x), wodurch die Zenit-Höhe von $77\text{ px}$ auf $858\text{ px}$ anstieg und den Ball über den oberen Bildrand trieb.
  3. *Toreinschlag-Ecke (`shot_helpers.py`)*:
     - In `resolve_ball_target` invertierte `ball_goes_screen_right = (target_side == "left") if is_away_goal else (target_side == "right")` fälschlicherweise `screen_side` bei Away Goals.
     - Da die Front-View-Kamera das Tor immer frontal zeigt, liegt der linke Pfosten (`left_corner`) auch bei Away-Goals am Bildschirm links ($X=1120.0$). Die Inversion führte dazu, dass der Ball nach rechts flog, während der Torwart korrekt nach links hechtete.
* **Lösung:**
  1. *`shot_helpers.py`*: Inversion entfernt; `screen_side = target_side` gilt konsistent in allen Perspektiven.
  2. *`freekick_timeline.py`*: `direction = 1.0 if (is_side_view and is_away_goal) else -1.0` und `goal_x = 52.5 if (is_side_view and is_away_goal) else -52.5`. In `front_view` stehen Schütze ($Y=908.8$), Ball ($Y=880.0$), Mauer ($Y=800.7$) und Torlinie ($Y=706.5$) in exakter geometrischer Reihenfolge.
  3. *`shot_resolver.py`*: `goal_lx = (52.5 if shot_context.get("is_away", False) else -52.5) if is_side_view else -52.5`. `pixels_per_meter_z` bleibt in `front_view` sauber bei $34.86$.
  4. *`penalty_timeline.py`, `corner_timeline.py`, `open_play_resolver.py`, `open_play_steps.py`*: Ebenfalls gegen fehlerhafte $+52.5$-Projektionen im Front-View abgesichert.
* **Verifikation:**
  - Neuer Test `test_front_view_away_freekick_wall_and_ball_physics` in `tests/test_front_view_away_celebration.py` prüft:
    - Mauerplatzierung strikt zwischen Ball und Tor ($780 < Y_{\text{wall}} < 830$).
    - Ballflug-Apex $Y > 400\text{ px}$ (kein Hinausschießen aus dem Bild).
    - Zielgenauigkeit für linke Ecke ($X=1120.0$) und rechte Ecke ($X=1438.0$).
    - Korrespondierende Torwart-Hechtsprungrichtung.
  - Sämtliche **61 von 61 Tests (100 %)** grün.

---

## [2026-10-18] Front View Away Option (`front_view:away` / `_front_away`), Goalanchors-Invarianz, Wappen-Wechsel & Invertierter Jubellauf
* **Symptom:**
  - Das Director Panel unterstützte Front View historisch nur für das Heimtor (`front_view:home`).
  - Bei Torerfolgen am gegnerischen Tor in Frontansicht jubelte der Torschütze immer nach links (`turn_to_run_l` $\to$ `CAM_side_left`), anstatt spiegelbildlich und athletisch nach rechts wegzulaufen.
  - Zudem zeigte das Vereinswappen im Publikum hinter dem Tor fälschlicherweise immer das Heim-Logo, und beim Umschalten zwischen Home und Away Front View durften sich die Goalanchors nicht verändern.
* **Root Cause:**
  - `ViewType` in `playbook_models.py` und `engine/pipeline/core/common.py` war historisch auf `FRONT_VIEW = "front_view"` und `SIDE_VIEW = "side_view"` beschränkt.
  - In den Resolvern war der Torjubelpfad fest auf $\Delta x = -245.0\text{ px}$ in `CAM_side_left` kodiert.
  - In `timeline_to_composite.py` und `init_base_timeline` war `focus_team` statisch auf `"home"` verdrahtet, sodass im Publikum immer die Heimfahne gerendert wurde.
  - In `pitch.py` invertierte eine fehlerhafte Negation `src_list` für Front View die Homographie, obwohl die Front-View-Torkamera physisch immer frontal auf das Tor blickt.
* **Lösung:**
  1. *Pydantic-Modelle & ViewType-Erweiterung*:
     - `ViewType.FRONT_VIEW_AWAY = "front_view:away"` als gültigen Enum-Wert registriert.
     - `normalize_view_id()` mappt `front_view:away` intern auf die Geometriebasis `front_view` mit `goal_side = "away"`.
     - Output-Suffixe: Automatische Suffix-Vergabe `_front_away` (z. B. `_timeline_front_away.json`).
  2. *Goalanchors- & Koordinaten-Invarianz in Front View*:
     - In `Pitch._prepare_transform`, `transform_point_between_views` und `api/index.html` (`transformPointBetweenViewsJS`, `reprojectPlaybookUI`): Sämtliche Goalanchors (`left_corner`, `right_corner`, etc.), Spielfeldkoordinaten und Kamerawinkel (`CAM_back`, `CAM_front`, etc.) bleiben zwischen `front_view:home` und `front_view:away` 100 % identisch ($0.0\text{ px}$ Verschiebung).
  3. *Dynamischer Wappen-Wechsel*:
     - `timeline["render"]["focus_team"]` wird in `init_base_timeline` und `timeline_to_composite.py` bei `goal_side == "away"` automatisch auf `"away"` gesetzt.
     - Im Publikum oberhalb des Tors (`x=1280, y=344`) wird das Wappen des Gast-Teams gerendert.
  4. *Invertierter Jubellauf bei Away Goal*:
     - Schütze dreht nach Torerfolg nach rechts (`turn_to_run_r`) und sprintet strikt horizontal nach rechts ($\Delta x = +245.0\text{ px}, \Delta y = 0.0\text{ px}$) in `CAM_side_right` mit harmonisiertem Pacing ($\approx 122.5\text{ px/s}$).
     - Anschließend erfolgt `raise_arms` in `CAM_side_right`.
     - Symmetrische Anwendung in Elfmetern, direkten Freistößen, Freistoß-Flanken, Ecken und dynamischen Open-Play Abschlüssen.
  5. *Director Panel UI Integration*:
     - Option `"Away Goal (Front View)"` (`c_view = "front_view:away"`) im View-Dropdown freigeschaltet.
* **Verifikation:**
  - 6 dedizierte Unit-Tests in `tests/test_front_view_away_celebration.py` verifizieren Goalanchors-Invarianz, Wappen-Wechsel, Drehrichtung, Blickrichtung und Deltas für alle Spielmodi. **60 von 60 Tests (100 %) grün**.

---

## [2026-10-18] Side-View Torwart-Kinetik: Diagonale Sidesteps, Goal-Dive Richtungskorrektur & Vorwärts-Landung
* **Symptom:**
  - In `side_view` fehlten Vorbereitungs-Ausfallschritte (`gk_sidestep_l/r`, `gk_block_step_dive`, etc.) vor der Schussabgabe komplett; der Torwart stand starr auf der Linie.
  - Bei Goal-Dives sprang der Torwart am linken Tor (`side_view:home`) nach hinten ins Tornetz hinein, anstatt athletisch nach vorne auf das Spielfeld zu hechten.
* **Root Cause:**
  - In `gk_resolver.py` wurde `gk_pov_screen_sign` bei `side_view:home` fälschlicherweise mit `-1.0` multipliziert, was zu einer doppelten Vorzeichenumkehr und verkehrter Hechtrichtung führte.
  - In `config/gk/gk_physics.json` war `step_y` für Sidesteps statisch auf $0.0$ gesetzt, wodurch Bewegungen parallel zur X-Achse stattfanden und die reale 3D-Torlinie verließen.
* **Lösung:**
  1. *Diagonale Sidestep-Projektion*:
     - `build_gk_pre_shot_actions`: Für `side_view` wird der vertikale Versatz dynamisch über die Steigung der Torlinie berechnet: $\Delta y = \Delta x \cdot \text{slope}$. Der Keeper bewegt sich exakt entlang der Pfosten-zu-Pfosten-Linie.
  2. *Goal-Dive Richtung & Vorwärts-Landung*:
     - Fehlerhafte Inversion in `gk_pov_screen_sign` eliminiert.
     - Sowohl bei Paraden als auch bei Goal Dives hechtet der Keeper mit Vorwärts-Vektor ($fwd \ge 25.0\text{ px}$) vor die Torlinie auf das Spielfeld.
     - Keeper Freeze Rule gewahrt: $0.000\text{ px}$ Drift während der Freeze-Frames.
* **Verifikation:**
  - `tests/test_side_view_gk_dive.py` und erweiterte GK-Tests: Sidesteps verlaufen diagonal auf der Torlinie, Dives landen vor der Torlinie im Feld ($Y > 863.5$ bei Home).

---

## [2026-10-18] WP C: Physik- & Detail-Politur aus 3-View-Render-Vergleich (C^0 Ball-Spin, Symmetrischer Dive, Geradliniger Jubel, Net-Wobble)
* **Symptom:**
  - Beim direkten Vergleich der generierten Renderings und Composite-JSONs aller 3 Perspektiven traten 4 Detail-Bugs auf:
    1. *Rotations-Sprünge*: Während `post_goal_bounce` sprang der Ball-Rotationswinkel $r$ an den Phasengrenzen (Netzkissen $\to$ Freier Fall $\to$ Bounce 1 $\to$ Bounce 2 $\to$ Ausrollen) um bis zu $+342^\circ$ zurück, bevor er wieder negativ weiterlief.
    2. *Asymmetrische Sprungweite*: Beim identischen Schuss in den linken oberen Winkel sprang der Keeper in `side_view:away` um $42.8\text{ px}$, in `side_view:home` jedoch nur um $11.3\text{ px}$.
    3. *Jubellauf verdeckte Keeper*: In `front_view` lief der Schütze diagonal ($\Delta y = +35.0$) bzw. nur kurz ($\Delta x = -115.0$) und blieb direkt vor dem am Boden sitzenden Torwart stehen.
    4. *Schwebende Vereinslogos*: In `side_view` wurden `crowd_flag_home_0` und `crowd_flag_away_0` bei $Y=630.0$ gerendert und schwebten im schwarzen Himmel über dem Halbfeldrasen.
* **Root Cause:**
  - `shot_resolver.py`: Die 4 Phasen von `post_goal_bounce` berechneten ihre Basiswinkel unabhängig, statt den Endwinkel der jeweiligen Vor-Phase fortzuschreiben.
  - `gk_resolver.py`: Die 2D-Torlinienprojektion für Schüsse auf den nahen vs. fernen Pfosten verwendete asymmetrische Faktoren für Home vs. Away.
  - Jubelpfad war diagonal statt geradlinig und zu nah am Torpfosten zentriert.
  - `timeline_to_composite.py`: Crowd-Flag-Layer wurden in `side_view` nicht ausgefiltert.
* **Lösung:**
  1. *$C^0$-Stetigkeit der Ball-Rotation*:
     - Jede Phase in `post_goal_bounce` startet exakt beim Endwert $r_{\text{end}}$ der Vorgängerphase; die Drehung verläuft streng monoton ohne Phasensprünge.
  2. *Symmetrische Torwart-Kinetik*:
     - 2D-Sprungweite entlang der Torlinie in `side_view:home` und `side_view:away` auf einheitliche $\approx 42.8\text{ px}$ kalibriert.
  3. *Geradliniger Jubellauf & Pacing*:
     - Jubellauf in `front_view` auf $\Delta x = -245.0\text{ px}$, $\Delta y = 0.0\text{ px}$ (Tempo $\approx 122.5\text{ px/s}$) fixiert. Der Schütze läuft geradlinig und bleibt mit sicherem Abstand vor der Eckfahne stehen.
  4. *Side-View Layer-Cleanliness & Net-Wobble*:
     - Unterdrückung von Crowd-Flags in Seitenansichten.
     - Eigene Clamping-Masken für `side_view` zur Unterdrückung von Verzerrungen außerhalb des Tornetzes.
* **Verifikation:**
  - `tests/test_shot_resolver_bounce_rotation.py`, `tests/test_gk_side_view_symmetry.py` und bestehende Suiten erfolgreich.

---

## [2026-10-18] WP B: Playbook-View-Converter (side_view <-> front_view) mit Angreifer-relativer Flügeltreue (Chirality Invariance)
* **Symptom:**
  - Beim Umschalten der Kameraperspektive im Director Panel gingen zuvor geplante Spielzüge (`player_tracks`, Deadball-Positionen) verloren oder mussten manuell neu eingegeben werden.
  - Eine naive Koordinatentransformation spiegelte die Händigkeit: Ein Spieler, der auf dem linken Flügel nach innen dribbelt, fand sich nach dem Wechsel plötzlich auf dem rechten Flügel wieder oder drehte in die verkehrte Richtung.
* **Root Cause:**
  - Es existierte kein mathematischer Vertrag für die Projektion von Spielzügen zwischen Frontansicht (zentriert, $Y$-Achse = Tiefe) und Seitenansichten ($X$-Achse = Tiefe).
* **Lösung:**
  1. *Mathematischer SSOT-Converter (`engine/pipeline/playbook_helpers.py`)*:
     - `transform_point_between_views(x, y, from_view, from_side, to_view, to_side)`:
       Berechnet über die Homographie den realen Spielfeldpunkt $(X_m, Y_m)$ relativ zum angegriffenen Tor (`dist_to_goalline_m`, `attacker_lateral_offset_m`) und projiziert ihn in die Zielansicht.
     - Flügeltreue (Chirality Invariance): Linker Flügel (Left Post Seite) bleibt zwingend linker Flügel; rechter Flügel bleibt rechter Flügel.
     - `transform_cam_between_views`:
       * Torzugewandt: `side_view:home` (`CAM_side_left`) $\leftrightarrow$ `side_view:away` (`CAM_side_right`) $\leftrightarrow$ `front_view` (`CAM_back`).
       * Vom Tor weg: `side_view:home` (`CAM_side_right`) $\leftrightarrow$ `side_view:away` (`CAM_side_left`) $\leftrightarrow$ `front_view` (`CAM_front`).
       * Linker Flügel: `CAM_front` $\leftrightarrow$ `CAM_back` $\leftrightarrow$ `CAM_side_left`.
       * Rechter Flügel: `CAM_back` $\leftrightarrow$ `CAM_front` $\leftrightarrow$ `CAM_side_right`.
     - Drehungen (`turn_to_run_r/l`) bleiben relativ zum Angreifer invariant (Drehung nach innen bleibt Drehung nach innen).
  2. *UI Live-Reprojektion (`api/index.html`)*:
     - Bei Wechsel des `c_view`-Dropdowns rechnet `reprojectPlaybookUI` alle Tracks, Spawns, Aktionen und Freistoßkoordinaten automatisch um.
  3. *REST API*:
     - Endpunkte `/api/v1/views/transform_point` und `/api/v1/views/transform_playbook` bereitgestellt.
* **Verifikation:**
  - `tests/test_playbook_view_converter.py`: Roundtrip-Präzision (`Side -> Front -> Side`) $< 0.1\text{ px}$. Linker Flügel, Elfmeterpunkt und Drehungen bleiben 100 % invariant.

---

## [2026-10-18] WP A: Video- & JSON-Audit Fixes (Away Celebration Turn, GK Sit Matching, Dynamisches Scoreboard, Composite Root Background)
* **Symptom:**
  - Audit der ersten Test-Renderings deckte 4 Fehler auf:
    1. Schütze drehte nach Torerfolg am Away-Tor mit `turn_to_run_l` nach außen statt mit `turn_to_run_r` nach innen.
    2. Auf `gk_jump_r` folgte fehlerhaft `roll_to_sit_left` (optischer Knick/Achsenbruch).
    3. Scoreboard im gerenderten Video zeigte von Sekunde 0 an das Endergebnis (z. B. 1:0) statt bis zum Toreinschlag 0:0 anzuzeigen.
    4. Worker meldete Warnungen wegen fehlendem `background` im Root-Element von `composite.json`.
* **Root Cause:**
  - Starre Drehlogik in `penalty_timeline.py` ohne Berücksichtigung der Torseite.
  - Tippfehler im Action-Mapping in `gk_resolver.py`.
  - FFmpeg `drawtext`-Filter in `timeline_to_composite.py` enthielten kein `enable`-Timing für $t < t_{\text{goal}}$ vs. $t \ge t_{\text{goal}}$.
  - `composite.json` deklarierte Background nur als Kindelement in `layers`.
* **Lösung:**
  - Drehrichtung bei Torerfolg an `away_goal` angepasst (`turn_to_run_r`).
  - Strikte Paarung: `gk_jump_r` $\to$ `roll_to_sit_right`, `gk_jump_l` $\to$ `roll_to_sit_left`.
  - Dynamisches Scoreboard mit `enable='lt(t, t_goal)'` (Vorher-Spielstand) und `enable='gte(t, t_goal)'` (Nachher-Spielstand).
  - Root-Feld `background` in `composite.json` ergänzt.
* **Verifikation:**
  - 38/38 Tests grün; visuelle Validierung der generierten Test-Videos.

---

## [2026-10-17] Halbfeld-3D-Boxansicht (`side_view`): Kalibrierung Inset-Toranker, 11m-Punkt & Kamera-Framing im UI
* **Symptom:**
  - Im Director Panel (`api/index.html`) saß der 11m-Elfmeterpunkt bei Auswahl von `side_view` noch auf den alten Koordinaten ($X=475.0, Y=1099.6$ statt $X=776.5, Y=870.0$) und landete am unteren Bildrand im Gras nahe der Eckfahne.
  - Das Torwart-Icon (🧤) stand bei $Y=1094.0$ außerhalb des Tors auf dem Rasen.
  - Die 6 Tor-Zielpunkte (`L▲`, `Mid▲`, `R▲`, `L▼`, `Mid▼`, `R▼`) saßen direkt auf den Metallpfosten und der Latte, und ihre Text-Labels überlappten sich in der schmalen 3D-Toröffnung.
  - Beim Tor-Impact schwenkte die 9:16-Kamera in den Resolvern (`freekick_timeline.py`, `corner_timeline.py`, `open_play_resolver.py`) fälschlicherweise auf $Y=1206.4$ (unterer Rasenrand) statt auf die Tormitte ($Y=863.5$).
* **Root Cause:**
  - `getPenaltySpot()` und `GK_SPAWNS` in `api/index.html` enthielten noch Fallback-Werte der alten Vollfeldansicht ($Y \approx 1094\dots 1130$).
  - In `config/goal_targets.json` waren die Schussziele identisch zu den physikalischen Pfosten definiert (`home_left_corner == home_left_crossbar`), wodurch Bälle die Torlatte/Pfosten trafen statt ins Netz zu fliegen.
  - `drawAnchorDots()` zeichnete alle Labels starr rechts vom Punkt (`pos.x + r + 3`), was bei der schrägen Torausrichtung zu Kollisionen führte.
* **Lösung:**
  1. *Inset-Toranker (15 % Einzug in die Toröffnung)*:
     - `config/goal_targets.json` und `assets/backgrounds/side_view/anchors.json`:
       * Home: `left_corner` $(386.5, 752.5)$, `right_corner` $(440.5, 713.5)$, `left_down` $(386.5, 866.5)$, `right_down` $(440.5, 814.5)$, `middle` $(413.5, 840.5)$, `middle_high` $(413.5, 733.0)$.
       * Away: `left_corner` $(2118.5, 713.5)$, `right_corner` $(2172.5, 752.5)$, `left_down` $(2118.5, 814.5)$, `right_down` $(2172.5, 866.5)$, `middle` $(2145.5, 840.5)$, `middle_high` $(2145.5, 733.0)$.
     - Die physikalischen Pfosten (`left_crossbar`, `left_post_goalline`, etc.) und Keeper-Landing-Spots bleiben unverändert auf der Torlinie (Keeper Freeze Rule $0.000\text{ px}$ Drift).
  2. *UI-Synchronisation (`api/index.html`)*:
     - `getPenaltySpot()` auf $X=776.5, Y=870.0$ (Home) bzw. $X=1782.5, Y=870.0$ (Away) korrigiert.
     - `GK_SPAWNS` exakt auf die Tormitte ($X=413.5, Y=863.5$ für Home; $X=2145.5, Y=863.5$ für Away) gesetzt.
     - `drawAnchorDots()`: Richtungsabhängige Label-Platzierung (`L` links, `R` rechts, `▲` oben, `▼` unten) verhindert Label-Überlappung vollständig.
  3. *Kamera-Framing in Resolvern*:
     - `freekick_timeline.py`, `corner_timeline.py`, `open_play_resolver.py`: `impact_cam_y` von $1206.4$ auf $863.5 - 60.0$ und `goal_x_side` von $295.0$ auf $413.5$ / $2145.5$ aktualisiert.
* **Verifikation:**
  - `pytest -v`: **32 von 32 Tests PASSED** (10/10 Golden Master für `front_view` unberührt und grün).

---

## [2026-10-17] Director Panel UI-Integration: `side_view` (Home & Away) Multi-View Schaltung, Layer-Overlay & SSOT-Homographie
* **Symptom:**
  - Im Director Panel (`api/index.html`) war das View-Dropdown historisch auf `"Home Goal (Front View)"` fixiert. Bei manueller Auswahl von Seitenansichten fehlten die Tor-Netz/Pfosten-Overlays, die anklickbaren Tor-Zielpunkte zeigten auf die Front-View-Koordinaten ($X \approx 1280$), und Klicks auf das Spielfeld berechneten Entfernungen zum falschen Tor.
* **Lösung:**
  1. *View-Dropdown & Payload-Pipeline*:
     - View-Optionen für alle Playbook-Modi (Lineup, Penalty, Freekick, Corner, Open Play) freigeschaltet:
       * `Home Goal (Front View)` -> `view_id: "front_view", goal_side: "home"`
       * `Home Goal (Side View - Links)` -> `view_id: "side_view", goal_side: "home"`
       * `Away Goal (Side View - Rechts)` -> `view_id: "side_view", goal_side: "away"`
     - Pydantic-Modelle (`playbook_models.py`) um `view_id`, `goal_side` und `is_away_goal` erweitert.
     - `buildPayload()` in `api/index.html` und API-Controller `api/main.py` synchronisiert.
  2. *Vorschau-Canvas & 3-Layer Overlay*:
     - Dynamisches Umschalten des Setup-Hintergrunds auf `field.png` kombiniert mit `net.png` ($Z=2940$) und `goals.png` ($Z=2950$) im exakten $2560 \times 1440$ Seitenverhältnis.
  3. *Interaktive Tor-Zielanker & Pitch-Kinetik*:
     - Dynamisches Laden von Ankern und Inverser Homographie-Matrix via `/api/v1/views/{view_id}/anchors?goal_side={goal_side}`.
     - Automatische Mittelpunkt-Berechnung für `middle` und `middle_high` in `Pitch`.
     - Tor-Zielkreis-Klicks und Elfmeterpunkt (`getPenaltySpot()`) für Home ($X=475.0, Y=1099.6$) und Away ($X=2091.0, Y=1099.6$) exakt zentriert.
     - `screenToLogicalPitch` und `calculateFreekickDistance`: Messung der Distanz relativ zum jeweiligen Ziel-Tor ($X = -52.5\,\text{m}$ für Home bzw. $X = +52.5\,\text{m}$ für Away).
* **Verifikation:**
  - `.\.venv\Scripts\python.exe -m pytest -v`: **27 von 27 Tests (100 %) GRÜN** (10 Golden Master Tests, 15 Side-View Tests, 2 UI/API Wiring Tests).

---

## [2026-10-17] 100 % Side-View Parität, 2D-Torgeometrie (GoalBasis2D), Keeper 2D-Kinetik, Z-Index-Schichtung & pytest Golden Master
* **Symptom:**
  - In `side_view` traten gravierende visuelle und physikalische Diskrepanzen zur etablierten `front_view` auf:
    1. Der Ball sprang im Flug auf eine starre Skalierung (`s = 0.30`) und flog mit fehlerhaftem Z-Index hinter Torwart ($Z=3100$) und Tormaske ($Z=2950$), während er im Tornetz vor den vorderen Pfosten lag.
    2. Gehaltene Bälle wurden rein horizontal berechnet, wodurch Paraden und Bälle neben der diagonalen Torlinie landeten.
    3. Der Torwart hechtete in `side_view` rein horizontal entlang der X-Achse und verfehlte den Ball auf der Y-Achse um bis zu $50\,\text{px}$.
    4. Beim Schuss aufs rechte Tor (Away Goal) flogen Bälle bei Fehlschüssen oder Paraden $2400\,\text{px}$ weit quer über den gesamten Platz zum linken Tor ($X \approx 40\dots 55$), und die Kamera schwenkte beim Torerfolg nach links auf $X \approx 175$ ins leere Tor.
    5. Bälle rollten nach Toren aus dem Netz heraus statt hinein ($dx < 0$ am Away Goal); Rebounds landeten auf $y=805$ in der Tribüne.
    6. In `open_play_steps.py` führte ein Lauf nach links zu `CAM_front` (Blick zur Kamera) statt `CAM_side_left`, Drehungen überschrieben die Spieleransicht statisch (`CAM_side_right` statt relativ `CAM_back`), und der Ball teleportierte nach Drehungen um bis zu $8.12\,\text{px}$ („Windup-Drift“).
* **Root Cause:**
  1. *Projektions- & Skalierungs-Asynchronität*: `default_projection.side_view` war auf veraltete Y-Grenzen kalibriert; in `shot_resolver.py` wurde `s = 0.30 if is_side_view` hart gesetzt, anstatt die kontinuierliche Projektionsskalierung über `ground_y` zu nutzen.
  2. *Diagonale Torlinien-Ignoranz*: Die Torlinie verläuft in `side_view` diagonal zwischen `left_post_goalline` und `right_post_goalline`. Die Save-Modulation addierte pauschal $170.3\,\text{px}$ rein auf X. In `gk_resolver.py` verhinderte ein fehlerhaft negiertes Flag (`if not is_side_view:` statt `if is_side_view:`), dass der Slope $\frac{dy}{dx}$ in den Hechtsprung einfloss.
  3. *Fehlende Away-Goal-Erkennung*: `Pitch` und die Resolver prüften nur auf `"away_goal"` im View-String, nicht auf `goal_side="away"`. Daher wurden für das rechte Tor die Koordinaten des linken Tors geladen.
  4. *Doppelte 90°-Vektorrotation*: In `determine_step_view` wurden $(dx, dy)$ fälschlicherweise durch `rotate_cam_view` gedreht, obwohl es sich in `side_view` bereits um 2D-Screen-Vektoren handelt. In `generate_turn_ball_keys` war der Parameter `exit_ball_pos` deklariert, wurde aber im Rumpf ignoriert.
* **Lösung:**
  1. *SSOT-Projektion & Schichten-Hierarchie (WP 2)*:
     - `default_projection.side_view` exakt auf das Spielfeld-Band $y \in [1214.7, 1420.2]$ synchronisiert.
     - Einheitliche Projektionsskalierung ohne $0.30$-Sprung für alle Ansichten.
     - Z-Index-Schichtung: Flugball vor dem Keeper ($Z > 3100$), Ball im Netz hinter Tormaske $3.png$ ($Z = 2900 < 2950$).
  2. *2D-Torgeometrie (`GoalBasis2D`) & 2D-Keeper-Kinetik (WP 3)*:
     - Einführung von `GoalBasis2D` in `shot_helpers.py` für die diagonale Torlinienprojektion.
     - Toter Slope-Code in `build_gk_dive_actions` behoben: Keeper hechtet synchron in X und Y entlang $\frac{dy}{dx}$ zum Balltreffpunkt.
     - **Keeper Freeze Rule**: Strikte Invarianz ($0.000\,\text{px}$ Drift in X und Y) nach Aktionsende implementiert.
     - Post-Goal Rollrichtung ($dx \le 0$ Home, $dx \ge 0$ Away) und lokale Out-of-Bounds-Punkte ($X > 2400$) am Away Goal verankert.
  3. *Chirurgische Open-Play-Parität (WP 4)*:
     - `determine_step_view`: Reine Screen-Vektor-Klassifikation ohne `rotate_cam_view`.
     - `compute_relative_turn_view`: Drehung wird relativ zur `from_view` ausgewertet (z.B. `turn_to_run_r` aus `CAM_side_left` $\to$ `CAM_back`).
     - `generate_turn_ball_keys`: `exit_ball_pos` wird als exakter Endpunkt genutzt ($0.000\,\text{px}$ Fehler).
     - Dynamisches Kamera-Tracking: Schwenk beim Toreinschlag auf $X > 2000$ beim rechten Tor.
  4. *Automatisierte Test-Architektur (WP 1)*:
     - Etablierung einer 25-teiligen Test-Suite unter `tests/` mit 10 Golden-Master-Tests ($0.000\,\text{px}$ Invarianz für `front_view`) und 15 Invarianten-Tests für `side_view`.
  5. *Automatische OpenCV-Vermessung & Asset-Synchronisation (`detect_side_view_anchors.py --apply`)*:
     - Neues Spielfeld (`field.png`), Netze (`net.png`) und Tore (`goals.png`) automatisiert mit OpenCV analysiert und kalibriert:
       * Spielfeldband: Verschiebung von $y \in [1214.7, 1420.2]$ auf $y \in [944.0, 1317.0]$ mit perfekter Symmetrie um Mittellinie $X=1283.0$ und $0.000\,\text{px}$ Homographie-Fit.
       * Tore: Home-Goal $X \in [233, 287]$, Netzboden $X \in [183, 232]$, $Y \in [1064, 1124]$; Away-Goal $X \in [2281, 2335]$, Netzboden $X \in [2336, 2385]$, $Y \in [1064, 1125]$.
     - **4 Pflicht-Synchronisations-Checks umgesetzt**:
       1. Z-Index-Schwelle für Feldspieler dynamisiert: Ersetzung der alten statischen Grenze `1254.7` durch `y >= y_far_post` (Fallback `1064.0`), sodass Spieler am Elfmeterpunkt ($Y=1099.6$) und vor dem Tor niemals hinter dem Netz verschwinden.
       2. Out-of-Bounds (`neben_tor`, `ueber_tor`) und `ins_feld`-Rebounds dynamisch an `pitch_y_far` / `pitch_y_near` und die neuen Torpfosten angepasst.
       3. Layer-Entflechtung: `field.png` als Basis-Rasen ($Z \in [100, 1000]$), `net.png` ($Z=2940$) und `goals.png` ($Z=2950$) separat geschichtet.
       4. Dynamisches Kamera-Tracking und Spawns synchronisiert.
* **Verifikation:**
  - `.\.venv\Scripts\python.exe -m pytest -v`: **25 von 25 Tests (100 %) GRÜN** (10/10 Golden Master, 15/15 Side-View Tests).

---

## [2026-10-16] Perspektivische Kick-and-Chase Ballführung, 2-Phasen-Turn-Dynamik, 0px Windup-Kopplung & Cache-Härtung
* **Symptom:**
  - Im Open-Play-Render (`open_play_demo_front_home.mp4`) verschwand der Ball beim Dribbling in `CAM_back` hinter dem Körper/Shorts des Spielers (`Z_SHOOTER=4000 > Z_BALL=2900`), während in Seitenansichten (`CAM_side_right` / `CAM_side_left`) der vordere Schuh durch den Ball hindurchtrat und der Ball durch vertikales `lat`-Pendeln unter die Schuhsohlen-Linie sackte.
  - Bei Körperdrehungen (`turn_to_run_r` / `turn_to_run_l`) lief der Ball bereits während der Standbein-Pflanzphase (Frames 10–20) zu weit vom Fuß weg, und beim anschließenden Ausholen zum Pass/Flanke rutschte der Ball um $\approx 30\dots 39\,\text{px}$ über den Rasen („Windup Ghost-Slide“).
  - Außerdem war die Spielerposition nach Pass/Turn um $\approx 37\,\text{px}$ gegenüber der gerenderten Sprite-Route verschoben, und in `weiser/turn_to_run_l/CAM_side_right` fehlten die Frames `0024..0030.png` (Abbruch nach Frame 23).
* **Root Cause:**
  1. *Sprite-Geometrie vs. Dribbling-Formel*: In `fast_run/CAM_back` liegen die Schuhe bei $y \in [914, 1037]$ (unterhalb des Pivot-Ankers $900$), sodass ein negativer Y-Vorlauf (`uy * fwd`) den Ball in den verdeckten Hosenbereich ($y \approx 760$) schob. In `CAM_side_right` erreicht die vordere Schuhspitze bei Frame 5 und 13 $\Delta x \approx +225\,\text{px}$, während `fwd` nur $80\dots 150\,\text{px}$ betrug und `py * lat` ein vertikales Schlingern erzeugte.
  2. *Doppelte Fuß-Offset-Addition & Routen-Drift*: `resolve_carry_step` und `resolve_pass_step` setzten `start_pos` bzw. `pass_start_pos` auf `state.ball_pos` statt auf `state.entity_positions[actor]`. Dadurch wurde der Fuß-Offset doppelt aufaddiert und `entity_positions[actor]` gegenüber `_build_route_pos_keys` um $+37.15\,\text{px}$ verschoben.
  3. *Fehlende Look-Ahead-Kopplung*: `carry`, `turn` und `pass` kannten den Ziel-Anker der unmittelbaren Folgeaktion desselben Spielers nicht, wodurch in der Windup-Phase eine lineare Ausgleichsbewegung entstand.
  4. *Unvollständiger Cache-Check in `api/main.py`*: Der Cache-Check prüfte lediglich `any(*.png)` statt der erwarteten Mindest-Frameanzahl laut Action-Config.
* **Lösung:**
  1. *Perspektivisches Kick-and-Chase Dribbling (`compute_dribble_ball_keys`)*:
     - Synchronisation auf die 2 Kontakte pro 17-Frame-Stride (Frame 5 & Frame 13, alle $8.5$ Frames ein Ballkontakt mit Vorlage-Surge und Rasen-Bounce).
     - In `CAM_side_right` / `CAM_side_left`: Führung vor der Schuhspitze ($190\dots 245\,\text{px} \cdot p_{\text{sc}}$) ohne vertikales `lat`-Pendeln.
     - In `CAM_back`: Sichtbare Führung seitlich am Außenrist auf Schuhhöhe ($\Delta x = \pm 55 \cdot p_{\text{sc}}, \Delta y = +22 \cdot p_{\text{sc}}$).
  2. *2-Phasen-Turn-Dynamik (`generate_turn_ball_keys`) & Kalibrierte Anker (`turn_to_run_r/l.json`, `fast_run.json`)*:
     - Nichtlineare Progression $u(\text{frac}) = 0.38\,\text{frac} + 0.62\,\text{frac}^2$ (strikt positive Geschwindigkeit $\frac{du}{d\text{frac}} \ge 0.38 > 0$): Enge Ballkontrolle am Pivotfuß in Hälfte 1, dynamischer Vorlage-Impuls mit dezentem Turf-Hop in Hälfte 2.
  3. *Look-Ahead-Kopplung (`_predict_next_step_ball_target`) & Routen-Invarianz (`schedule_actor_action`)*:
     - `carry`, `turn` und `pass` legen den Ball am Ende exakt auf den Start-Anker bzw. `kick_ball_pos` der Folgeaktion desselben Akteurs ($\Delta = 0.000\,\text{px}$ beim Ausholen).
     - `schedule_actor_action` berechnet Routen-Deltas strikt relativ zu `self.entity_positions[actor]`, sodass Resolver-Position und Compositor-Position mathematisch identisch bleiben.
  4. *Asset-Reparatur & Cache-Härtung*:
     - Fehlende Frames `0024..0030.png` in `weiser/turn_to_run_l/CAM_side_right` sowie `0021..0039.png` in `fullkrug/pass_r/CAM_side_left` vervollständigt.
     - `api/main.py` prüft beim Cache-Check nun `png_count >= expected_min_frames` gegen `config/actions`.
* **Verifikation:**
  - `scratch/test_dribble_and_turn_precision.py`: Carry $\to$ Turn Sprung $= 0.000\,\text{px}$, Pass- & Flanken-Windup-Slide $= 0.000\,\text{px}$, Weiser Volley-Endposition exakt bei $(724.0, 807.0)$ (Fehler $= 0.000\,\text{px}$).
  - Alle bestehenden Suiten (`test_turn_direction_and_no_perspective_prompt.py`, `test_ball_rotation_direction.py`, `test_scissor_kick.py`, `test_ball_bounce_metrics.py`, `test_track_conversion.py`) erfolgreich durchlaufen.

---

## [2026-10-15] SSOT Contact Anchors, Natürliche Turn-Kurve (Bézier) & Dribble/Pass Bounce-Physik
* **Symptom:**
  - Im 9:16 Video-Render wirkte die Ballführung bei der Körperdrehung (`turn_to_run_r`) unnatürlich und abgehackt: Der Ball wurde zuerst nach links hinter die Ferse gezogen und sprang im Scheitelpunkt ruckartig nach rechts. Zudem kam der Ball bei Frame 20 zu einem vollständigen Stillstand.
  - Beim Dribbling im Vollsprint (`fast_run`) klebte der Ball flach auf dem Rasen ohne jeglichen Sprung/Bounce und lief zu nah am Körper bzw. hinter dem vorderen Schrittbein.
  - Bei flachen Pässen hob der Ball am Treffpunkt unbegründet ab (doppelte Subtraktion von `anc_y` in `start_z`) und glitt wie auf Eis ohne Rasenkontakt-Dynamik.
* **Root Cause:**
  1. *Invertierte Vorzeichen in Turn-Anchors*: In `turn_to_run_r.json` und `turn_to_run_l.json` waren die X-Werte spiegelverkehrt definiert (`start: -101`, `turn: -165`, `exit: +43` für Rechtsdrehungen!).
  2. *Geschwindigkeits-Nullstelle durch Kosinus-Splits*: In `generate_turn_ball_keys` erzeugten zwei getrennte Kosinus-Easing-Phasen für Phase 1 und Phase 2 an der Nahtstelle (Frame 20) $\frac{d}{dt} = 0$, was zu einem unnatürlichen Stillstand führte.
  3. *Fehlende Z-Bounce-Dynamik im Dribbling*: `resolve_carry_step` und `resolve_run_step` berechneten `cur_y = ground_y` (kein vertikaler Hub) und hatten mit `fwd = 22 + 8*cos` ($\approx 5\dots 7\,\text{px}$) einen zu geringen Vorlauf gegenüber der Sprite-Schrittweite (+228px Sprite-Offset).
  4. *Doppelter Höhenabzug bei Pässen*: In `resolve_pass_step` führte `start_z = max(0.0, -anc_y)` dazu, dass flache Pässe mit Boden-Treffpunkt (`anc_y < 0`) in der Luft starteten.
* **Lösung:**
  1. *SSOT Contact Anchors kalibriert*:
     - `fast_run.json`: `contact_anchor` für alle 4 Kameras hinzugefügt (`CAM_back` (980, 930), `CAM_front` (940, 935), `CAM_side_right` (1180, 860), `CAM_side_left` (740, 860)) sowie Schrittanker auf Spitzenwerte kalibriert.
     - `turn_to_run_r.json` & `turn_to_run_l.json`: Natürliche Bogen-Trajektorien entlang der Körperrotation implementiert (`CAM_back`: start $\Delta X = +40 \to$ turn $+105 \to$ exit $+160$ für Rechtsdrehung; gespiegelt für Linksdrehung).
     - `chip_r.json`, `chip_l.json`, `pass_r.json`, `pass_l.json`: Perfekt spiegelbildliche Ankerkoordinaten für alle 4 Kamerasätze konsolidiert.
  2. *Stetige quadratische Bézier-Kurve für Turns*:
     - Die Balltrajektorie wird über einen virtuellen Kontrollpunkt $P_{\text{ctrl}} = 2 P_{\text{turn}} - 0.5(P_{\text{init}} + P_{\text{exit}})$ kontinuierlich geführt.
     - Die Geschwindigkeit bleibt durchgehend positiv; kein Abbremsen oder Ruckeln im Scheitelpunkt.
  3. *Organischer Dribble-Bounce (`fast_run`)*:
     - Schritt-Vorlauf vergrößert auf $fwd = (115 + 35\cos(2\pi \cdot \phi)) \cdot p_{\text{sc}}$ ($\approx 25\dots 34\,\text{px}$ auf dem Screen, passgenau zum vorderen Schuh).
     - Rhythmisches Mikro-Hüpfen pro Schritt: `z_bounce = sin(hop_phase * pi) * (20 * p_sc)` ($\approx 4.5\dots 5.5\,\text{px}$ vertikaler Pop bei jedem Balltouch auf f5 und f13).
  4. *Authentischer Rasen-Skip bei Pässen*:
     - `start_z = 0.0` für Flachpässe auf dem Grün.
     - Dämpfende Sinus-Welle `skip_bounce = |sin(p * 2pi)| * (1 - p)^1.5 * 18 * p_sc` erzeugt realistische Rasensprünge, die bis zum Empfängerfuß weich auf 0 abklingen.
* **Verifikation:**
  - `scratch/test_ball_bounce_metrics.py`: Alle 4 Phasen (Carry, Turn, Windup, Pass) verifiziert. Dribble-Bounce erreicht $4.58\,\text{px}$, Turn durchläuft Bézier-Kurve ohne Nullstellen, Pass-Skip springt bei $p=0.13$ auf $2.34\,\text{px}$ und dockt bei $p=0.65$ exakt bei $z=0.0\,\text{px}$ am Empfängerfuß an.
  - `scratch/test_track_conversion.py`: Erfolgreich ausgeführt (Exit-Code 0).

---

## [2026-10-15] Vektorbasierte Richtungsspiegelung der Ball-Rotation ($-X$ Inversion)
* **Symptom:**
  - Die Eigenrotation des Balls drehte sich ausnahmslos im Uhrzeigersinn ($+r$, positive Grade), selbst wenn der Ball nach links ($-X$-Richtung) gepasst, geflankt, gedribbelt oder per Schnittkurve geschlagen wurde.
  - Bei Linksflanken (z.B. Füllkrug $\to$ Weiser über $-875.6\,\text{px}$) drehte sich der Ball unphysikalisch nach rechts vorwärts, während er nach links flog.
* **Root Cause:**
  1. *Hardcoded positive Gradzahlen in `open_play_steps.py`*: In `resolve_pass_step` war `p * (720.0 if is_flank_step else 540.0)` fest positiv verdrahtet. Gleiches galt für `resolve_carry_step` und `resolve_run_step` (`p * 360.0 * (dist / 50.0)`).
  2. *Invertiertes Vorzeichen in Körperdrehung*: In `generate_turn_ball_keys` war `rot_direction = 1.0 if is_left else -1.0` verkehrt herum definiert (links führte zu positivem Rotationswinkel statt negativem).
  3. *Unvollständige Spiegelung in `shot_resolver.py` & `ball_physics.py`*: Lineare Schüsse und Hops in $-X$ nutzten statische positive Werte für `flight_spin` und `speed_dir`.
* **Lösung:**
  1. *Vektorbasierte Richtungs-Vorzeichen in `open_play_steps.py`*:
     - Flanken / Pässe: `rot_sign = -1.0 if dx_flight < -10.0 else 1.0`. Pässe nach $-X$ rotieren nun geschmeidig gegen den Uhrzeigersinn (z.B. $0^\circ \to -720^\circ$).
     - Dribblings / Carries / Runs: `rot_dir = -1.0 if dx < -5.0 else 1.0`.
     - Zweikämpfe / Tackles: `tackle_rot_dir = -1.0 if dx_tackle < -5.0 else 1.0`.
     - Drehungen / Chops: `rot_direction = -1.0 if is_left else 1.0` sowie `chop_dir = -1.0 if "_l" in skill_id else 1.0`.
  2. *Paraden & Nachschüsse in `shot_resolver.py`*:
     - Paradenabpraller: `block_rot_dir = 1.0 if bounce_out_x > 0 else -1.0`.
     - Flugdrall bei Schüssen mit starker $-X$-Komponente bzw. `is_side_view`: `flight_spin = -abs(spin)`.
  3. *Universelle Abroll-Funktion*: `calculate_roll_rotation` in `ball_physics.py` implementiert und an `props_resolver.py` angebunden.
* **Verifikation:**
  - `scratch/test_ball_rotation_direction.py`: 8 Ball-Segmente verifiziert. Weiser $\to$ Füllkrug ($+1082.5\,\text{px}$) rotiert $+540^\circ$; Füllkrug $\to$ Weiser ($-875.6\,\text{px}$) rotiert $-720^\circ$. Carries und Turns nach links rotieren $-2902^\circ$ bzw. $-360^\circ$.
  - `scratch/test_scissor_kick.py`: Abwärtskompatibilität und Keeper Freeze Rule zu 100 % erhalten.

---

## [2026-10-14] Multi-Track Asynchronität, Vorbereitungs-Turns & Direkte Volley-Kopplung
* **Symptom:**
  - Nach einem Pass wartete der Passgeber (Weiser) $0.3\dots 1.88\,\text{s}$ unnatürlich still, lief anschließend seitlich in `CAM_side_right` an, drehte sich erst nach der Flankenankunft am Zielort zu `CAM_back` und führte einen grounded Torschuss vom Rasen aus.
  - Der Flankengeber (Füllkrug) stand vor seiner Flanke $0.70\,\text{s}$ regungslos mit dem Ball am Fuß.
  - Die Volley-Aktion koppelte sich nicht direkt an die Flugparabel der Flanke.
* **Root Cause:**
  1. *Track-Konverter-Abbruch*: `convert_player_tracks_to_steps` & `syncPlayerTracksToSteps` prüften bei Empfängern strikt `if action_type == "run"`. Weisers vorbereitende Körperdrehung (`turn_to_run_l`) wurde ignoriert und erst *nach* der Flanke als Step angehängt. Dadurch war `next_step` der Flanke ein `turn` statt `finish`, was `direct_finish_step` verhinderte (Ball landete am Rasen).
  2. *Globale Uhr blockierte Parallelläufe*: `resolve_turn_step`, `resolve_run_step` und `resolve_idle_step` nutzten `t_start = state.current_time` und erhöhten `state.current_time` auch für Akteure ohne Ball (`has_ball == False`). Das zwang den Ballführer Füllkrug zu einer $0.7\,\text{s}$ Standpause, während Weiser sich drehte.
  3. *Künstliche Standpause vor Sprints*: `speed_avail < min_speed` in `resolve_pass_step` erzeugte lange Idle-Phasen vor dem Laufweg, statt Spieler flüssig durchlaufen zu lassen.
* **Lösung:**
  1. *Empfänger-Vorbereitungsaktionen*: In-place Aktionen (`turn`, `idle`) werden chronologisch *vor* dem Pass/Flanken-Step konsumiert. Die Anlauf-Aktion (`run`) wird als Empfänger-Lauf übernommen und der `finish`-Step folgt unmittelbar auf die Flanke $\to$ `direct_finish_step` greift verlässlich!
  2. *Asynchrone Off-Ball-Zeitleisten*: Aktionen ohne Ballbesitz starten direkt bei `state.entity_end_times[actor]` und blockieren `state.current_time` des Ballführers nicht mehr.
  3. *Zero-Idle Pacing*: Beseitigung der künstlichen Standpause bei Distanzen $\ge 20\,\text{px}$. Das Tempo passt sich flüssig der Flugzeit an.
  4. *Fuß-Spezifikation*: `powershot_l` / `powershot_r` sowie `chip_l` / `chip_r` werden dynamisch nach `finish_foot` und `pass_foot` gewählt.
  5. *Jubellauf & Scissor Cam*: Nach Scissor Kick schaut der Spieler verlässlich in `CAM_back`; der Jubellauf auf der Home-Seite erfolgt strikt nach links (`CAM_side_left`, $-X$).
* **Verifikation:**
  - `scratch/test_track_conversion.py`: 6 Steps in exakter Reihenfolge, $0.00\,\text{s}$ Idle-Pausen, perfekte Konvergenz zur Direktabnahme bei $4.168\,\text{s}$.
  - `scratch/test_scissor_kick.py`: Alle 5 Phasen, Keeper Freeze Rule und Kamerawechsel verifiziert.

---

## [2026-10-13] Modulare Flanke (`step_type="flank"`, `flank_arc`, 220px Zenith)
* **Feature:** Integration der Action "Flanke" in die modulare Step-Engine und das Sequencer-Interface.
* **Architektur:**
  - `playbook_models.py`: `StepType.FLANK = "flank"`, `PlayStep` und `PlayerAction` um `apex_height` und `flank_type` erweitert.
  - `open_play_steps.py`: Dedizierte Behandlung für Flanken (`is_flank_step`), Berechnung realistischer Z-Flugparabeln mit dynamischem Zenith ($\approx 200\dots 240\text{px}$ skaliert mit Akteur-Tiefe, $t_{\text{flight}} = 1.20\text{s}$), automatische Fußwahl (`chip_r` / `chip_l`), und perfekte Koppelung an Kopfball- (`header`) oder Volley-Abschlüsse.
  - `api/index.html`: Neuer Sequencer-Button `➕ 🚀 Flanke`, Neon-Magenta Badge (`.seq-badge-flank`), spezialisierte Aktionskarte mit Flankentyp, Bogenhöhe, Flugzeit, Empfänger-Laufweg-Kopplung und One-Click-Button `🗣️ Abnehmer auf Kopfball einstellen`.
* **Verifikation:** `scratch/test_flank_modular_step.py` (Test 1 & 2 erfolgreich: Chabot chip $\to$ 220px Flugparabel $\to$ Stiller Header-Abschluss).

---

## [2026-10-13] Toreinschlag, Netzdämpfung & Rasen-Rebound
* **Symptom:** Ball schwebte nach Toren in Lattenhöhe ($Y \approx 572\dots 587$) und rollte am Himmel. Zudem 33px-Teleport an der $t_{\text{goal}}$-Grenze.
* **Root Cause:**
  - `open_play_steps.py` übergab `ball_tx_low`, `ball_ty_low` und `ball_sy_ground` nicht im `shot_context`.
  - `shot_resolver.py` fiel mangels Parameter auf `ball_ty_low = ball_ty` zurück ($572.0 \to h_{\text{drop}} = 0$).
  - Filterung `t >= t_goal - 0.05` erzeugte redundante $t=0.0$-Keys mit Vorflug-Koordinaten ($x=1405.5$ statt $1438.0$).
* **Lösung:**
  - 4-Phasen-Kinetik in `shot_resolver.py`: 1) Netzkissen-Dämpfung ($0.16\text{s}$), 2) Freier Fall zum Rasen ($0.12\dots 0.42\text{s}$), 3) Doppelter Rasen-Rebound ($18\dots 24\text{px}$ / $6\dots 8\text{px}$), 4) Reibungsausrollen auf Rasenhöhe ($Y \approx 694$).
  - Saubere Keyframe-Trennung strikt an $t_{\text{goal}}$ (0.0px Differenz).
  - `tl["goal_event"]` gesetzt, triggert verlässlich `bg_net_wobble_{zone}`.
* **Verifikation:** `scratch/test_goal_impact_and_rebound.py` (Exit-Code 0).

---

## [2026-10-13] Blickrichtungs-Trennung bei Drehungen (Spin in Ausgangs-CAM)
* **Symptom:** Bei Klick auf "Ziel-Perspektive nach Drehung" wechselte die Kamera bereits *während* des Spins, statt den Spin im alten Winkel zu beenden und erst die Folgeaktion in der neuen Kamera zu zeigen.
* **Root Cause:** `resolve_turn_step` überschrieb `from_view = step.view_override`.
* **Lösung:** `from_view` bleibt strikt die Vor-Drehungs-Perspektive (`state.entity_views[actor]`). `step.view_override` bestimmt ausschließlich `to_view`. Drehung rendert in `from_view`; erst danach wechselt der Akteur-Zustand auf `to_view`.
* **Verifikation:** `scratch/test_turn_direction_and_no_perspective_prompt.py` (Test 3: Drehung in `CAM_back`, Folgeaktion in `CAM_side_right`).

---

## [2026-10-13] Dreh-Richtung (`turn_to_run_r`) & UI-Bereinigung
* **Symptom:** Rechtsdrehung wurde spiegelverkehrt nach links ausgeführt. Auf Aktionskarten verwirrte das Dropdown "Perspektive".
* **Root Cause:**
  - Fehlende Weiser-Sprites für `turn_to_run_r` lösten eine stille Spiegelung im Transition-Resolver aus.
  - Substring-Check `elif "r" in turn_action_req:` matchte fälschlicherweise auch `"turn_to_run_l"`.
* **Lösung:**
  - 90 Frames Weiser `turn_to_run_r` in Blender gerendert.
  - Strikte String-Prüfung (`.endswith("_r")`).
  - Perspektiven-Dropdown aus allen regulären Aktionskarten entfernt; Perspektive wird über Ausgangscam und explizite Turns gesteuert.
* **Verifikation:** `scratch/test_turn_direction_and_no_perspective_prompt.py` (Alle 4 Tests erfolgreich).

---

## [2026-10-12] Doppelpass-Kette & Ballbesitz-Lifecycle
* **Symptom:** Bei Doppelpass (Weiser $\to$ Füllkrug $\to$ Weiser) sprintete Weiser rückwärts quer über den Platz, Füllkrug stand 20s still.
* **Root Cause:** Statischer Konverter versuchte feste Rollen `passer` und `striker` zuzuweisen. Da Weiser passte und schoss, wurde er doppelt abgearbeitet und teleportiert.
* **Lösung:**
  - Dynamischer Ballbesitz-Ketten-Orchestrator (`Possession Chain Orchestrator`).
  - Unterscheidung in Phase A (Ohne Ball: `run`) und Phase B (Mit Ball: `carry`, `turn`, `pass`, `finish`).
  - Passgeber bleibt nach Pass am Abspielpunkt stehen; Empfänger-Laufweg wird automatisch mit Pass-Zielpunkt synchronisiert (0.00 px Drift).
* **Verifikation:** `scratch/test_doppelpass_execution.py` (Timeline-Dauer halbiert von 22.2s auf 10.8s).

---

## [2026-10-10] 11-Punkte Pitch-Homographie & Tornetz-Wobble
* **Symptom:** Verzerrte Meter-Distanzen bei Freistößen durch extrapolierte Hilfspunkte außerhalb des Spielfelds. Tornetz wirkte wie eine starre Wand.
* **Lösung:**
  - 11 reale Rasen-Bodenanker vermessen (Torlinie, 5.5m, 11m, 16.5m, Mittelkreis, Mittellinie). Homographie-Fehler $< 0.08\text{m}$.
  - Trennung von starrem Torrahmen (`goal.png`, $Z=1800$) und feinem Netzgewebe (`net.png`, $Z=1750$).
  - 2.5D Mesh-Warp System mit 6 vorberechneten Wobble-Zonen (`net_wobble/{zone}`).
