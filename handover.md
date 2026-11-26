# OverTurbo System-Manifest & Master-Handover

> **System-Status:** 100 % SSOT Clean & Production Ready (276/276 automatisierte Tests im Gesamtsystem grün, 1 skipped)  
> **Projekt:** OverTurbo Engine (2.5D High-Speed Sports Rendering System)  
> **Zielgruppe:** Core Developers, System Architects, AI Agents  
> **Detail-Dokumentation:** Siehe [`docs/`](file:///c:/overturbo/docs/) für Verträge, Physik-Modelle, SOPs und Changelog.

---

## 1. Core-Philosophie & Architektur

### 1.1 Der Hybride 2.5D-Ansatz
OverTurbo ist eine hochspezialisierte, ultra-performante Rendering-Engine zur vollautomatisierten Generierung von Fußball-Videos (Highlights, Set Pieces, Finesse Shots, Fantasy Football Recaps, TikTok/Shorts/Reels) aus strukturierten JSON-Daten.

Anstatt auf rechenintensive, träge 3D-Game-Engines (Unreal Engine 5, Unity) zu setzen, nutzt OverTurbo einen **hybriden 2.5D-Composite-Ansatz**:
1. **Pre-Rendered 3D Sprite Sequences**: Spieler- und Torwart-Animationen werden in Blender als hochauflösende 30fps PNG-Bildsequenzen gerendert und mit nativer Anker-Metadatei (`anchors_by_view`, `contact_anchor`, `start_anchor`) versehen.
2. **Mathematische 2.5D-Projektion & Physik**: Flugkurven, Effet-Drall, Schattenwurf, Torwart-Sprünge, Ballskalierungen und Spielerabstände werden in Python über eine 2D-Fläche mit perspektivischer Tiefenberechnung ($Y_{\text{ground}}$) und 3D-Homographie simuliert.
3. **High-Speed FFmpeg Compositing**: Das finale Video wird über optimierte FFmpeg-Filterketten (`overlay`, `scale`, `colorchannelmixer` / `shadow_squash`, `drawtext`) aus den Playbooks gerendert.

#### Warum 2.5D statt 3D?
* **Latenz & Rendertempo**: Ein 15-Sekunden-Video rendert auf Standard-CPU-Instanzen in **unter 2 Sekunden** (vs. Minuten in 3D).
* **Betriebskosten**: Keine teuren Cloud-GPUs (AWS g5/g4dn) erforderlich. Renderkosten von **unter 0,0001 € pro Video**.
* **Skalierbarkeit**: Mühelose Generierung von **zehntausenden personalisierten Clips pro Stunde**.
* **Kein Uncanny Valley**: Stylischer, kontrastreicher Broadcast-/Arcade-Look statt steifem Low-Budget 3D-Plastik.

---

### 1.2 Die 3-Sphären-Architektur (Strict MVC)
* **`api/` (Controller)**: Nimmt REST-Jobs an, validiert Payloads strikt via Pydantic (`playbook_models.py`) und streamt Statusmeldungen. Keine Render-Logik oder Pixelkoordinaten in der API!
* **`pipeline/` (Brain / Resolver)**: Reine Python-Logik, Vektorrechnung, Anker-Lookups. Übersetzt das Playbook in eine lückenlose, framegenaue JSON-Timeline. Keine subprocess-Calls!
* **`engine/` (Worker / Muscle)**: Nimmt die fertige Timeline und setzt sie per FFmpeg um. Keine Playbook-Logik oder Ausnahme-Entscheidungen im Worker!

---

### 1.3 Das SSOT-Prinzip (Single Source of Truth)
Jegliche Mathematik, Koordinaten und Verhaltensregeln liegen in versionierten JSONs unter [`config/`](file:///c:/overturbo/config):
* [`config/goal_targets.json`](file:///c:/overturbo/config/goal_targets.json): Subpixel-Koordinaten für Pfosten ($1090.5 / 1468.0$), Latte ($547.5$), Torlinie ($705.5$) und Winkel.
* [`config/gk/gk_physics.json`](file:///c:/overturbo/config/gk/gk_physics.json): Torwart-Spawn-Anker, Sprungweiten ($170.3\text{px}$), Goal-Dive Ratio ($0.50$), Save-Modulation ($0.35$).
* [`config/engine/ball_and_shots.json`](file:///c:/overturbo/config/engine/ball_and_shots.json): Trajektorien, Post-Goal-Rebound, Banden-Kinetik, Ball-Skalierung ($0.1302$).
* [`config/pitch_anchors.json`](file:///c:/overturbo/config/pitch_anchors.json): 11 reale Spielfeld-Bodenanker, 3D-Homographie und Seitenlinien-Padding.
* [`config/clubs/*.json`](file:///c:/overturbo/config/clubs): Kader, Wappen und Trikot-Farben.

---

## 2. System-Aufbau & Datenfluss

### 2.1 UI-Struktur (Director Panel)
Das Director Panel in [`api/index.html`](file:///c:/overturbo/api/index.html) gliedert sich in **4 Obergruppen**:
1. **📋 Lineup & Ceremonies**: Mannschaftsaufstellung, Spieler-Intros & reine Jubelszenen.
2. **🎯 Deadball Scenes**: `Penalty` (11m-Schuss), `Freekick` (Mauer, Mauersprung, Pfostenabdeckung), `Corner` (Flanke mit Kopfball, Volley, Seitfallzieher).
3. **🎬 Dynamic Open-Play Builder**: Multi-Player Tracks, Ballbesitz-Stafetten, Dribblings, Doppelpässe, Tricks & Abschlüsse.
4. **🛠️ Utilities**: Pre-Render Tools, Batch-Render, Asset-Inspektion.

#### Kamera-Perspektiven & Quick-Switch Bar (`c_view`):
Direkt über dem Vorschau-Canvas befindet sich die moderne **Camera Quick-Switch Bar** für ein blitzschnelles Umschalten:
* `[📺 Side Home (Links)]` (`side_view:home`): 3D-Halbfeld-Boxansicht mit Angriff auf das linke Tor.
* `[📺 Side Away (Rechts)]` (`side_view:away`): 3D-Halbfeld-Boxansicht mit Angriff auf das rechte Tor.
* `[🥅 Front Home]` (`front_view:home`): Zentrierte TV-Kamera auf das Heimtor (Heimwappen im Publikum, Jubellauf nach links).
* `[🥅 Front Away]` (`front_view:away`): Identische Torgeometrie & Goalanchors wie `front_view:home`, dynamischer Wechsel des Vereinswappens auf das Gast-Team und invertierter Jubellauf nach rechts.
* `[🎬 Broadcast Highlight (Side + Replay)]` (`side_to_front_replay`): Vollständiger TV-Highlight-Ablauf: Live-Spielzug in `side_view` mit dynamischem Celebration-Zoom ($1.0 \to 1.85$) auf den Schützen, gefolgt von einer 0.2s White-Flash-Blende in das getrimmte `front_view`-Replay mit dezentem `"REPLAY"`-Badge.
* `[📦 Batch All (4 Views)]` (`all`): Rendert alle 4 Perspektiven in einem Durchgang.

#### Verlustfreier Playbook-View-Converter (Chirality Invariance):
Über [`reprojectPlaybookUI`](file:///c:/overturbo/api/index.html#L9651) bzw. die API-Endpunkte `/api/v1/views/transform_point` und `/api/v1/views/transform_playbook` können geplante Spielzüge verlustfrei und unter strikter Erhaltung der Händigkeit (Angreifer-relative Flügeltreue) zwischen `front_view` und `side_view` (sowie Home und Away) hin- und hergeschaltet werden. Schussfüße, Drehungen (`turn_to_run_r/l`) und Zielzonen bleiben stets synchron.

### 2.2 Die Pipeline-Kette

```
[ HTTP POST Payload ]
        │
        ▼
[ API Controller: api/main.py ]
        │ └── Pydantic Validation (playbook_models.py, Strict Mode)
        ▼
[ Brain / Resolver: engine/pipeline/resolvers/ ]
        │ ├── open_play_steps.py (Multi-Track Step Chaining)
        │ ├── penalty_timeline.py / freekick_timeline.py / corner_timeline.py
        │ ├── Dynamic Pitch Depth & Ball Scale (scale_from_y via ground_y)
        │ └── Goalkeeper Timing & Dive Resolution (gk_resolver.py)
        ▼
[ Timeline Output (JSON) ]
        │ └── Mode Timelines, z_index, absolute t-Frames
        ▼
[ Composite Assembly: engine/pipeline/timeline_to_composite.py ]
        │ ├── 55° Affine Shadow Projection (shadow_squash)
        │ ├── SSOT Z-Index Layer Ordering
        │ └── Camera Tracking (9:16 Dynamic Framing / 16:9 Static)
        ▼
[ FFmpeg Composite Worker: engine/worker_composite_layers.py ]
        │
        ▼
[ Finales Video: MP4 ]
```

---

## 3. Die 5 Kern-Säulen der Engine-Spezifikation

### 3.1 Multi-Track Sequencer & Asynchrone Zeitleisten
* **Player Tracks (`player_tracks`)**: Jeder Akteur besitzt eine eigene Spur mit `spawn_pos` und chronologischer Aktionsliste.
* **Asynchroner Off-Ball-Parallelismus**:
  - Die globale Spieluhr (`state.current_time`) gehört ausschließlich dem Ball bzw. dem Ballführer.
  - Aktionen von Spielern ohne Ball (`has_ball == False`: `turn`, `run`, `idle`) agieren auf ihrer lokalen Akteurs-Uhr (`entity_end_times[actor]`) und blockieren/erhöhen `state.current_time` nicht.
  - Ein Passgeber startet Folge-Aktionen (z. B. Körperdrehung zum Tor) **sofort** nach Vollendung seines Abspiels (`t_pass_end`), ohne auf die Ballankunft beim Mitspieler zu warten.
  - Ein Passempfänger führt nach Annahme Flanken oder Weiterspiele sofort aus, ohne auf abseits agierende Spieler zu warten.
* **Empfänger-Vorbereitungsaktionen & Anlauf-Konsumierung**:
  - Führt ein Empfänger vor dem Zielsprint in-place Aktionen aus (`turn`, `idle`), werden diese am bisherigen Standort abgearbeitet.
  - Der anschließende `run` definiert `receiver_action`, `receiver_view` und `pass_target`.
  - Der unmittelbar folgende `finish`-Step koppelt sich direkt an die Flanke (`direct_finish_step`).
* **Zero-Idle Pacing (Flüssige Bewegung statt Standpause)**:
  - Bei Anläufen zur Flanke wird auf künstliche Standpausen verzichtet: Der Spieler läuft über die gesamte verfügbare Flugzeitspanne flüssig durch, das Bewegungstempo moduliert sich organisch.
* **0.00 px Drift & Pass-Kopplung**:
  - Spielt ein Akteur einen `pass`, reist nur der Ball zum Treffpunkt. Der Passgeber verbleibt am Abspielpunkt.
  - Das Ziel des Passes synchronisiert automatisch mit dem Ankunftspunkt des Empfänger-Sprints (`reception_anchor`).

### 3.2 Blickrichtungs- & Drehungskontinuität
* **🎥 Ausgangscam (`initial_view`)**: Im Track-Header für jeden Spieler wählbar (`CAM_back`, `CAM_front`, `CAM_side_right`, `CAM_side_left`). Start- und Wartephasen (`idle`) behalten diese Kamera strikt bei.
* **Keine automatischen Drehungen**: `carry` und `pass` lösen niemals selbstständig Drehungen aus. Drehungen finden **nur** über explizite `turn`-Aktionen statt.
* **Kamerawechsel erst NACH der Drehung**:
  - Die Drehanimation selbst (`turn_to_run_r`, `turn_to_run_l`) wird **strikt in der bisherigen Perspektive (`from_view`)** ausgeführt.
  - Erst die darauf folgende Aktion (z. B. Folgelauf) wechselt in die Ziel-Perspektive (`to_view`).
* **Präzise Nomenklatur**: `turn_to_run_r` läuft nach rechts in `CAM_side_right`, `turn_to_run_l` läuft nach links in `CAM_side_left`.
* **Scissor-Kick & Jubel-Regeln**:
  - Nach einem Seitfallzieher (`scissor_kick_r/l`) kehrt der Schütze immer in seine Ausgangscam (`CAM_back`) zurück.
  - **Front View Jubellauf**:
    * *Home Goal*: Schütze dreht nach links (`turn_to_run_l`) und läuft strikt horizontal nach links (`CAM_side_left`, $\Delta x = -245\text{ px}$, $\Delta y = 0.0\text{ px}$, ~122 px/s), gefolgt von `raise_arms` in `CAM_side_left`.
    * *Away Goal*: Schütze dreht nach rechts (`turn_to_run_r`) und läuft strikt horizontal nach rechts (`CAM_side_right`, $\Delta x = +245\text{ px}$, $\Delta y = 0.0\text{ px}$, ~122 px/s), gefolgt von `raise_arms` in `CAM_side_right`.
  - **Side View Jubellauf**:
    * *Home Goal*: Drehung nach unten zur Kamera (`turn_to_run_l` aus `CAM_side_left` $\to$ `CAM_front`, $+Y$).
    * *Away Goal*: Drehung nach unten zur Kamera (`turn_to_run_r` aus `CAM_side_right` $\to$ `CAM_front`, $+Y$).
  - **Flanken & Ecken**: Der Jubellauf des Kopfball-/Volley-Torschützen kehrt bei `away_goal` symmetrisch in die Gegenrichtung um.
  - **Keeper Clearance**: Der Jubellauf führt in allen Perspektiven geradlinig und mit sicherem Abstand am sitzenden Keeper vorbei.

### 3.3 Ballphysik- & Rebound-Engine
* **SSOT Trajektorien ([`config/engine/ball_and_shots.json`](file:///c:/overturbo/config/engine/ball_and_shots.json))**:
  - `curveshoot`: $1.3\text{s}$ Flugzeit, $185\text{px}$ Bogen, Magnus-Drall ($\pm 1080^\circ$).
  - `power`: $0.8\text{s}$ strammer Strahl, $0\text{px}$ Querabweichung, $720^\circ$ Spin.
  - `chip`: $1.45\text{s}$ Lupfer, $8.5\text{m}$ Zenith, steigt sauber über die springende Mauer.
  - `dipper`: $1.05\text{s}$ Senker, früher Apex bei Mauerpassage, stürzt vor der Latte ab.
* **4-Phasen-Kinetik nach Toreinschlag (`post_goal_bounce`) & $C^0$-Stetigkeit**:
  1. *Netzkissen-Dämpfung ($0.16\text{s}$)*: Ball taucht elastisch ins Netz ein ($0.0\text{px}$ Teleport an $t_{\text{goal}}$).
  2. *Schwerkraft-Fall ($0.12\dots 0.42\text{s}$)*: Beschleunigter Fall am Netz entlang bis zum Rasen (`ball_ty_low` $\approx 686\dots 706\text{px}$).
  3. *Doppelter Rasen-Rebound*: 1. Sprung $18\dots 24\text{px}$ ($0.30\text{s}$), 2. Hüpfer $6\dots 8\text{px}$ ($0.20\text{s}$).
  4. *Ausrollen & Ruhelage*: Reibungsverzögerung bis zur stabilen Ruhelage direkt auf dem Rasen ($Z=0$).
  - **$C^0$-stetiger Rotationsauslauf**: Der Rotationswinkel `r` wird über alle 4 Phasen streng monoton fortgeschrieben ($0^\circ$ Phasensprünge an internen Grenzen).
* **Vektorbasierte Richtungsspiegelung der Ball-Rotation ($-X$ Inversion)**:
  - Bei Pässen, Flanken, Dribblings, Tackles und Spins wird der Vektor $\Delta X = X_{\text{end}} - X_{\text{start}}$ ausgewertet.
  - Bewegung nach $+X$ (nach rechts) $\to$ Rotation im Uhrzeigersinn ($+r$).
  - Bewegung nach $-X$ (nach links) $\to$ Rotation gegen den Uhrzeigersinn ($-r$).
* **Tornetz-Wobble (`net_wobble`)**:
  - *Front View*: `tl["goal_event"]` triggert die vorberechnete 30-Frame-Mesh-Verformungssequenz der getroffenen Tor-Zone (`top_right`, `bottom_left` etc.).
  - *Side View*: Dedizierte zweiseitige Clamping-Masken (`build_clamping_mask_side_home/away`) und ungeclampte Netztaschen-Auslenkung ($\pm 30\text{ px}$).
* **Banden-Kinetik (`block_out_of_bounds`)**: Paraden zur Seite (`neben_tor`) oder über die Latte (`ueber_tor`) prallen mit physikalischem Doppel-Bounce vor der Werbebande auf (in `side_view` lokal am aktiven Tor verankert, $X > 2400$ beim rechten Away-Tor).
* **Rollrichtung im Tornetz (`side_view`)**: Bälle rollen physikalisch korrekt tiefer ins Netz hinein (Home Goal: $dx \le 0$, Away Goal: $dx \ge 0$).

### 3.4 Torwart-Kinetik, 2D-Hechtsprünge & Keeper Freeze Rule
* **Symmetrische 11-Frame Flugkurve**: Absprung bei Frame 23 ($0.767\text{s}$), Ballkontakt am Scheitelpunkt bei Frame 34 ($1.133\text{s}$), Landung bei Frame 45 ($1.500\text{s}$).
* **Geerdetes `roll_to_sit` & Richtungs-Matching**:
  - Auf `gk_jump_r` folgt zwingend `roll_to_sit_right`, auf `gk_jump_l` folgt `roll_to_sit_left` (kein Achsenbruch).
  - Beim Gegentor (Goal Dive) erfolgt der Schnitt vor Frame 34 nahtlos in `roll_to_sit`. Die Translationsroute stoppt bei $t=0.500\text{s}$ – der Keeper rutscht im Sitzen nicht weiter.
  - Die Freeze-Dauer des Keepers wird sauber auf die Gesamtdauer der Szene geclampt.
* **2D-Torgeometrie & Save-Target-Modulation (`GoalBasis2D`)**: 
  - Schüsse in die weite Ecke rücken bei Paraden um 35 % ein (`far_corner_save_inward_ratio: 0.35`).
  - In `side_view` sorgt die Klasse `GoalBasis2D` für eine exakte Modulation entlang der realen diagonalen 2D-Torlinie (`left_post_goalline` $\leftrightarrow$ `right_post_goalline`).
* **Symmetrische 2D-Kinetik & Rasen-Penetration (`side_view`)**:
  - Bei Schüssen in dieselbe Torecke hechtet der Keeper in `side_view:home` und `side_view:away` mit symmetrischer 2D-Weite (~$42.8\text{ px}$ entlang der Torlinie).
  - Bei Paraden und Goal Dives landet der Torwart athletisch vor der Torlinie auf dem Rasen ($fwd \ge 25\text{ px}$).
* **Pre-Shot Sidesteps & Step-and-Dive (`side_view`)**:
  - Ausfallschritte (`gk_sidestep_l/r`, `gk_block_step_dive`, `gk_catch_step_dive`) verlagern den Torwart physikalisch entlang der diagonalen Torlinie ($\Delta y = \Delta x \cdot \text{slope}$).
* **Keeper Freeze Rule (0.000 px Drift)**: Am Ende friert der Torwart exakt im letzten Frame seiner Aktion (oder Folgeaktion) ein. Während der Freeze-Frames bleibt die Position absolut invariant ($0.000\text{ px}$ Verschiebung).

### 3.5 Layer-Hierarchie & Z-Index SSOT

#### Front-View Schichtung:
| Z-Index | Layer | Beschreibung |
| :--- | :--- | :--- |
| **$4000.0$** | `Z_SHOOTER` | Schütze, Passgeber & Feldspieler im Vordergrund |
| **$2900.0$** | `Z_BALL` | Flugball vor dem Torwart |
| **$2500.0$** | `Z_WALL` | 4-Mann-Freistoßmauer |
| **$2000.0$** | `Z_GK` | Torwart auf der Torlinie |
| **$1900.0$** | `Z_BALL_IN_NET` | Ball im Tor nach Toreinschlag (ab $t_{\text{goal}}$ vor der Rückwand) |
| **$1800.0$** | `Z_GOAL_FRAME` | Starre Torpfosten und Querlatte ([`goal.png`](file:///c:/overturbo/assets/backgrounds/front_view/goal.png)) |
| **$1750.0$** | `Z_NET` | Feines Tornetz ([`net.png`](file:///c:/overturbo/assets/backgrounds/front_view/net.png) / [`net_wobble/`](file:///c:/overturbo/assets/backgrounds/front_view/net_wobble)) |
| **$1500.0$** | `Z_BALL_BEHIND` | Ball über das Tor hinweg an die Werbebande (`ueber_tor`) |
| **$100\dots 1000$** | `Z_BG` | Stadion, Rasen & Werbebanden (`1.png`, `2.png`) |

#### Side-View Schichtung:
| Z-Index | Layer | Beschreibung |
| :--- | :--- | :--- |
| **$> 3100.0$** | `Z_BALL_FLIGHT` | Flugball vor $t_{\text{goal}}$ (vor Torwart und Pfostenmaske) |
| **$3100.0$** | `Z_GK` | Torwart auf der Torlinie |
| **$2950.0$** | `Z_GOAL_MASK` | Vordere Torpfosten-Maske ([`goals.png`](file:///c:/overturbo/assets/backgrounds/side_view/goals.png) / Legacy `3.png`) |
| **$2940.0$** | `Z_NET` | Tornetz ([`net.png`](file:///c:/overturbo/assets/backgrounds/side_view/net.png)) |
| **$2900.0$** | `Z_BALL_IN_NET` | Ball im Tornetz ab $t_{\text{goal}}$ (hinter der vorderen Pfostenmaske) |
| **$3200 + y \cdot 0.1$** | `Z_PLAYERS` | Feldspieler vor Torlinie / Vordergrund ($y \ge y_{\text{far\_post}}$) |
| **$1500 + y \cdot 0.1$** | `Z_PLAYERS_BG` | Feldspieler hinter hinterem Pfosten im Hintergrund ($y < y_{\text{far\_post}}$) |
| **$100\dots 1000$** | `Z_BG` | Stadion & Rasenfeld ([`field.png`](file:///c:/overturbo/assets/backgrounds/side_view/field.png)) |

### 3.6 100 % Multi-View Parität & Bild-Agnostik (SSOT)
* **Vollständige Parität über 4 Perspektiven**: Open Play, Freistöße, Elfmeter und Ecken funktionieren in `side_view` (Home & Away) sowie `front_view` (Home & Away) mit identischer mathematischer Präzision.
* **Automatisiertes Test-Fundament (`pytest`)**: **79 von 79 Tests (100 %)** unter `tests/` sichern das System ab (10 Golden-Master-Tests garantieren $0.000\text{ px}$ Regressionsfreiheit für `front_view`, inklusive dedizierter Tests für `front_view:away` Mauer-Positionierung, Ballkurven, Ziel-Ecken-Präzision, Distanzmessung, smartes 9:16 Side-View-Framing und perspektivische GK-Eckball-Kinetik).
* **Modulare Bild-Agnostik & Dedicated Half-Pitch 3D Box**: Bei neuen Grafiken für Spielfeld oder Tore müssen keine Berechnungen im Code geändert werden. Die Engine kalibriert Homographie, Tiefenskalierung, 2D-Torlinienbasis und Hechtsprünge vollautomatisch aus [`config/pitch_anchors.json`](file:///c:/overturbo/config/pitch_anchors.json) und [`config/goal_targets.json`](file:///c:/overturbo/config/goal_targets.json) für Home- und Away-Spielfeldhälften.

### 3.7 Composite & Scoreboard Engine
* **Dynamisches Scoreboard-Update bei Torerfolg**: In [`timeline_to_composite.py`](file:///c:/overturbo/engine/pipeline/timeline_to_composite.py) schalten sich FFmpeg-`drawtext`-Scores bei Torerfolg exakt bei $t_{\text{goal}}$ per `enable='lt(t, t_goal)'` (alter Stand) und `enable='gte(t, t_goal)'` (neuer Stand) dynamisch um.
* **Root-Background im Composite-Job**: Das Root-Element von `composite.json` definiert `background`, wodurch der Composite-Worker ohne Layer-Suchfehler operiert.
* **Crowd-Flags Unterdrückung**: In `side_view` werden Zuschauer-Fahnen unterdrückt, um die Sicht auf das Spielfeld freizuhalten.

### 3.8 Action Rigging, Wall Freeze Architecture & Shot Dynamics
* **Auto-Rig Pro Coordinate Alignment**: In [`blender/player.blend`](file:///c:/overturbo/blender/player.blend) ist für `c_root_master.x` Achse 1 (Local Y) die vertikale World-Z-Höhe (+38 cm Apex) und Achse 2 (Local Z) die konstante World-Y-Tiefe (0.000 m Drift). Alle 52 Actions sind per `use_fake_user = True` gegen Garbage Collection gesichert.
* **Mauer-Freeze-Architektur (Schutzpose)**: In [`playbook_helpers.py`](file:///c:/overturbo/engine/pipeline/playbook_helpers.py) friert die Freistoßmauer ab $t = 0$ bis zum Absprung in Frame 1 von `wall_jump` (Hände schützen Weichteile) ein und verharrt nach der Landung im Freeze-Frame 40.
* **Native Single-Frame FFmpeg Integration**: [`player_segments.py`](file:///c:/overturbo/engine/pipeline/core/player_segments.py) und [`timeline_to_composite.py`](file:///c:/overturbo/engine/pipeline/timeline_to_composite.py) erzeugen für Freeze-Steps saubere `png_single`-Layer, die von FFmpeg per `-framerate fps -loop 1 -i <file.png>` ohne Performance-Einbußen wiederholt werden.
* **Dynamisches Freistoß-Timing & Engere Flugkurve**: In [`ball_and_shots.json`](file:///c:/overturbo/config/engine/ball_and_shots.json) und [`freekick_timing.json`](file:///c:/overturbo/config/playbooks/freekick_timing.json) wurde `curve_magnitude` von 185 auf 95 px gestrafft (enger, realistischer Effetbogen), `shooter_idle_pre_sec` von 2.5s auf 1.0s verkürzt und die Schussgeschwindigkeit auf 26.5 m/s (~95 km/h, 0.92s Flug) beschleunigt. Der Absprung der Mauer ist exakt an den Kicker-Fußkontakt und die Ballüberquerung gekoppelt.

### 3.9 Option 2: Choreographien & Spielzüge (Indirekter Freistoß, Zweikampf/Grätsche & Lupfer)
* **C3: Indirekter Freistoß (Layoff / Vorlage vor Schuss)**:
  - In [`freekick_timing.json`](file:///c:/overturbo/config/playbooks/freekick_timing.json) liegt der neue `"layoff"`-Block mit parametrisiertem Timing (`passer_approach_dur_sec: 0.45`, `ball_roll_dur_sec: 0.40`, `offset_x_px: 55.0`, `offset_y_px: -15.0`, `passer_runout_dur_sec: 0.60`).
  - In [`freekick_timeline.py`](file:///c:/overturbo/engine/pipeline/resolvers/freekick_timeline.py) startet Passer A aus `idle` -> `bind_idle_to_run` -> Antritt -> `pass_r/l` (Trim 8..39, contact frame 15) bei $t_{\text{layoff}}$ und läuft via `bind_run_to_idle` -> `idle` aus.
  - Shooter B startet zeitversetzt aus `idle` -> `bind_idle_to_run` -> `fast_run` (Anlauf) und trifft den rollenden Ball bei $t_{\text{kick}}$ mit `shooter_action_id` am neuen Schuss-Spot.
  - Die Freistoßmauer (`wall_jump`, `freeze_frame: 1`) und der Torwart (`gk_idle`) bleiben während der gesamten Vorlagen-Phase strikt bis $t_{\text{kick}}$ eingefroren bzw. im Idle.
* **C1: Zweikampf & Grätschen in Open Play (`open_play_steps.py` & `action_hubs.py`)**:
  - Verteidiger nutzt `slide_tackle` (1..54, `HUB_RUN` -> `HUB_RUN`, Kontakt bei Frame 18 / 0.60s, Aufstehen ab Frame 35..54).
  - Gefoulter Spieler nutzt `get_tackled` (1..49, `HUB_RUN` -> `GROUND_FIELD`).
  - **Fall A (Liegenbleiben)**: Scheidet der Spieler aus / hat keine Folge-Aktion, schaltet `open_play_steps.py` einen Ground-Freeze (`get_tackled`, `freeze: True, freeze_frame: 49, start_frame: 49`). Der Freeze-Rule Guard in `action_hubs.py` verhindert jede Aufsteh-Bridge.
  - **Fall B (Weiterspielen)**: Hat der Spieler einen Folgestep (z. B. `fast_run` oder `idle`), schaltet `action_hubs.py` automatisch `bind_ground_to_run` (1..12) bzw. `bind_ground_to_idle` (1..12) ein.
* **C2: Lupfer / Chip-Shot Weiterentwicklung (`ball_and_shots.json` & `gk_resolver.py`)**:
  - In [`ball_and_shots.json`](file:///c:/overturbo/config/engine/ball_and_shots.json) wurden `chip` und `lob` auf realistische Heber-Parameter kalibriert (`zenith_meters: 3.9`, `speed_mps: 17.0`, `apex_p: 0.48`, `spin_degrees: 360.0`, `flight_duration: 1.15`).
  - In [`gk_resolver.py`](file:///c:/overturbo/engine/pipeline/resolvers/gk_resolver.py) spekuliert der Torwart flach am Boden mit `gk_block_short_l/r` (1..60) bzw. `gk_falling` (1..69) und friert am Ende regungslos in `GROUND_GK` ein (`freeze: True`, `start_frame: frame_end`), während der Ball über ihn hinweg ins Tor segelt.
* **Absicherung durch 3 neue Unit-Test Suiten (104 Tests grün)**:
  - [`tests/test_indirect_freekick_layoff.py`](file:///c:/overturbo/tests/test_indirect_freekick_layoff.py): Testet Front- & Side-View Layoff, Entitäten-Präsenz, Ball-Roll-Phasen und Mauer-/GK-Freeze bis $t_{\text{kick}}$.
  - [`tests/test_open_play_tackle_and_ground_freeze.py`](file:///c:/overturbo/tests/test_open_play_tackle_and_ground_freeze.py): Testet Kontakt-Synchronisation, Fall A (Ground Freeze ohne Bridge) und Fall B (Aufsteh-Bridges `bind_ground_to_run/idle`).
  - [`tests/test_chip_shot_physics_and_gk_reaction.py`](file:///c:/overturbo/tests/test_chip_shot_physics_and_gk_reaction.py): Testet SSOT-Parabel (3.9m Scheitelpunkt), flaches Torwart-Abtauchen und Keeper Freeze Rule.

---

### 3.10 Option 1: Action Library Manifest (B1), Pre-Render-Architektur & Action Factory (B2)
* **B1: Action Library Manifest (`config/engine/action_library.json` & `engine/pipeline/core/action_library.py`)**:
  - **Rollen-Filterung**: Strikte Aufteilung der 56 Action-JSONs in Outfield (37 Actions) und GK (19 Actions) ohne Überlappung. Spart 43,1 % (Outfield) bzw. 56,9 % (GK) Renderzeit pro Spieler.
  - **Striktes Trim-Scoping**: `get_action_render_trim(act)` liefert exakt die aktiven Trim-Grenzen aus den Action-JSONs (`timing.frame_start` bis `timing.frame_end`), niemals ungetrimmte Blender-Rohframes.
  - **Read-Only Asset-Guard**: `assert_action_assets_available()` wirft bei fehlenden PNG-Frames sofort `ActionAssetMissingError` und verhindert unbeabsichtigte Hintergrund-Renders während des Playbook-Betriebs.
  - **Completeness-Audit**: `audit_player_action_library()` scannt PNG-Frames und Metadaten (`face_texture`, `face_mtime`, `hair_type`, Trims) und berechnet exakt die zu rendernden Frames.
* **B2: Action Factory & Auto-Anchor-Generator (`engine/blender_core/action_factory.py`)**:
  - **Schritt 1 (Validierung)**: Prüfung des ARP-Rigs (`"rig"`), Zuweisung in Slot 1, `use_fake_user = True` und $2\pi$-Euler-Diskontinuitäten-Korrektur (`detect_and_fix_euler_flips`).
  - **Schritt 2 (Hub-Harmonisierung)**: 4-Frame-Kosinus-Glättung an den Kanten (`HUB_IDLE`, `HUB_RUN`, `HUB_GK`, `HUB_GK_BALL`).
  - **Schritt 3 (3D-zu-2D Auto-Anchor)**: Projektion der 4 ARP-Bones (`sole_center`, `hand_center`, `head_top`, `root`) über alle 4 Kameras auf die 512x512 Canvas und automatische Erstellung/Aktualisierung der SSOT-Action-JSONs.
* **Absicherung durch Unit-Tests (`tests/test_action_library_and_factory.py`)**:
  - 6 neue umfassende Tests (Rollen-Filterung, Trim-Scoping, Audit-Stale/Missing/Ready, Read-Only Guard, Euler-Flips/Kosinus-Glättung, 3D-zu-2D Anchor-Projektion).
  - Gesamtsystem: **110/110 Tests grün**.

---

### 3.11 Option 3: Event-getriebene Audio- & Sound-FX Engine (SFX)
* **SSOT Audio-Konfiguration ([`config/engine/audio_sfx.json`](file:///c:/overturbo/config/engine/audio_sfx.json))**:
  - **Ambient**: `crowd_base` (0.45 Volume, 0.3s Fade-in, 0.8s Fade-out), `goal_roar` (0.85 Volume, 50ms Delay nach Tor, 4.5s Dur), `miss_sigh` (0.65 Volume, 100ms Delay nach Fehlschuss/Save, 2.5s Dur).
  - **Präzise Event-Cues**: `referee_whistle` (-350ms vor Anlauf bei Standards), `kick_power` (0.90), `kick_pass` (0.70), `kick_chip` (0.75), `kick_header` (0.80), `tackle_slide` (0.75), `wall_hit` (0.85), `post_crossbar_hit` (0.95), `gk_glove_catch` (0.80), `gk_deflect` (0.85), `net_ripple` (0.85).
  - **Commentary Slot**: Vorbereitung für D2 Voiceover mit Ducking-Parametern (`ambient_attenuation_db: -8.0`, `attack_ms: 150`, `release_ms: 400`).
* **Resolver & Synthesizer ([`engine/pipeline/core/audio_sfx.py`](file:///c:/overturbo/engine/pipeline/core/audio_sfx.py))**:
  - **Synthetischer WAV-Generator**: Erzeugt über Pythons Standard-`wave`-Bibliothek 14 fehlerfreie 16-Bit 44.1kHz PCM-WAV-Dateien in `assets/sfx/` (z. B. FM-Whistle, Pitch-Drop-Kicks, Bandpass-Tackles, metallischer Pfosten-Ping, Netzkontakt-Rauschen).
  - **Cue-Extraktor ([`extract_audio_cues_from_timeline`](file:///c:/overturbo/engine/pipeline/core/audio_sfx.py))**: Extrahiert millisekundengenaue Zeitstempel (`timestamp_ms`) aus allen 4 Playbook-Typen (Freekick inkl. Layoff, Penalty, Open Play, Corner) über akkumulierte Entitäts-Timings.
  - **FFmpeg Filtergraph-Builder ([`build_ffmpeg_audio_filtergraph`](file:///c:/overturbo/engine/pipeline/core/audio_sfx.py))**: Baut `adelay`, `volume`, `afade` und `amix`-Filterketten für den Composite-Worker.
* **Absicherung durch Unit-Tests ([`tests/test_audio_sfx_engine.py`](file:///c:/overturbo/tests/test_audio_sfx_engine.py))**:
  - 5 neue Tests zu SSOT-Schema, WAV-Synthese, Layoff-/Direct-Freekick, Open-Play-Pässen/Grätschen/Lupfern, Torwart-Paraden vs. Tornetz sowie Filtergraph-Syntax.
  - Gesamtsystem: **115/115 Tests grün**.

---

### 3.12 GK-Aktionswahl (Lange Ecke vs. Chip-Heuristik) & Audio-SFX Polish
* **Root-Cause Torwart "Short Block" bei weiter Ecke**:
  - In [`engine/pipeline/resolvers/gk_resolver.py`](file:///c:/overturbo/engine/pipeline/resolvers/gk_resolver.py) prüfte die Erkennung für Chip-Shots fälschlicherweise pauschal `zenith_val >= 3.5`. Dadurch wurden Freistöße mit `ball_trajectory="dipper"` ($zenith = 8.0\text{m}$) oder Weitschüsse automatisch als Lupfer gewertet und der Torwart in `_resolve_chip_goalkeeper` mit `gk_block_short_r` flach auf dem Boden eingefroren – selbst bei Schüssen in die lange Ecke ($316\text{px}$ entfernt!).
  - **Lösung**: `is_chip` wird strikt nur noch bei echter Trajektorie (`"chip"`, `"lob"`) oder `is_chip=True` ausgelöst. Reguläre Weitschüsse und Dipper durchlaufen den kanonischen Resolver und führen bei Schüssen in die weite Ecke sauber `gk_jump_r` / `gk_jump_l` mit vollem Hechtsprung und sauberem Freeze am Landing-Anchor aus.
* **Audio-SFX Polish ("Wirsche" Sounds & Clipping behoben)**:
  - **DSP-Synthese mit Tiefpass-/Bandpass-Filtern**: Ersetzung der ungefilterten Rechteck-/Weißrausch- und Dissonanz-Oszillatoren in [`engine/pipeline/core/audio_sfx.py`](file:///c:/overturbo/engine/pipeline/core/audio_sfx.py) durch 2-Pol-Tiefpassfilter (`TwoPoleLP`) und Phasenintegral-basierte Sweep-Generatoren.
  - **Frequenz- & Oberton-Harmonisierung**:
    - `crowd_ambient`: Tiefpass-Rosa-Rauschen (500Hz Cutoff) mit dezentem Quinten-/Oktaven-Bett (110Hz/165Hz) statt dissonantem 85Hz/140Hz Tritone-Brummen.
    - `referee_whistle`: Authentische Fox-40 Akustik (2450Hz + 2680Hz, 28Hz Triller, 25ms Cosinus-Attack) ohne klirrende Obertöne.
    - `kick_power`: Glitch-freies Phasenintegral $\phi(t)$ von 155Hz auf 46Hz mit sattem Leder-Impact.
    - `net_ripple`: Organischer Netzeinschlag mit 200Hz Sub-Thud und sanftem Maschen-Rascheln (900Hz).
    - `crowd_goal_roar`: Harmonisch warmer Stadionjubel (C3-Akkord 130Hz/195Hz mit 650Hz Bandpass-Jubel).
  - **Anti-Clipping & Volume-SSOT**:
    - Überarbeitung der SSOT-Pegel in [`config/engine/audio_sfx.json`](file:///c:/overturbo/config/engine/audio_sfx.json) (Ambient von 0.45 auf 0.22, Pfiff auf 0.45, Schuss auf 0.65).
    - Fehlerbehebung in [`engine/worker_composite_layers.py`](file:///c:/overturbo/engine/worker_composite_layers.py): `volume` wurde zuvor ignoriert und alle Spuren mit 100% Volume gemischt.
    - Integration von `alimiter=limit=0.92:level=false` im FFmpeg-Mix zur Vermeidung jeglicher digitaler Verzerrung bei Signal-Überlagerungen.
* **Absicherung**: Neuer Test `test_dipper_and_far_corner_freekick_gk_full_dive` in [`tests/test_chip_shot_physics_and_gk_reaction.py`](file:///c:/overturbo/tests/test_chip_shot_physics_and_gk_reaction.py). Gesamtsystem: **116/116 Tests grün**.

---

### 3.13 Option B: Live-Data Ingest, StatsBomb 360 Playmobil Resolver & SSOT Multi-View Parität
* **Headless Match-Event Ingestion (`engine/pipeline/core/event_ingest.py` & `api/main.py`)**:
  - `MatchEventPayload` nimmt strukturierte Event-Feeds (Opta 0..100, StatsBomb 120x80 oder Logical Meters) entgegen und kompiliert in **unter 20 Millisekunden** vollautomatisch das passende Playbook (`OpenPlayPlaybook`, `PenaltyPlaybook`, `FreekickPlaybook`, `CornerPlaybook`).
  - Automatische Tordistanz- und Typ-Erkennung (`16.1M · TOR`, `11.0M · ELFMETER`, `25.9M · FREISTOSS`).
* **StatsBomb 360 `freeze_frame` Playmobil Resolver (`engine/pipeline/resolvers/freeze_frame_resolver.py` & `ambient_actors.py`)**:
  - **Multi-Snapshot & Hungarian Matching**: Extrahiert reale Spielerpositionen bei $t_0$ (Pass) und $t_1$ (Schuss) und verknüpft sie getrennt nach Teams über `scipy.optimize.linear_sum_assignment` (minimale euklidische Distanz).
  - **Physikalische Realismus-Gesetze**:
    - *Velocity-Gating*: Matches mit $v > 9.5\,\text{m/s}$ werden verworfen (verhindert Superman-Sprints bei Kameraschnitt-Ein-/Austritten).
    - *Zero Pop-In / Drop-Out*: Punkte, die erst in $t_1$ auftauchen, werden über Team-Verschiebungsvektoren stetig rückwärts extrapoliert.
    - *Anti-Moonwalk Locomotion Pacing*:
      * Distanz $< 1.2\,\text{m}$ (Stand-Deadzone): Strikt **$0.0\,\text{px}$ Drift**, kein Rutschen im Idle. 8-Cam-Blickrichtung richtet sich über `resolve_actor_view_from_vectors(..., use_eight_way=True)` dynamisch auf den Ballfokus aus.
      * Distanz $\ge 1.2\,\text{m}$: Paced Run mit $t_{\text{run}} = \text{clamp}(d / 5.8, 0.45, t_{\text{window}})$ mit nahtlosen Hub-Bridges (`bind_idle_to_run` / `bind_run_to_idle`).
    - *Kollisionsschutz & Z-Sorting*: No-Spawn Exclusion Corridor hält Pass-, Schuss- und Jubel-Laufwege frei; dynamisches Tiefen-Z-Sorting via `ground_y`.
* **SSOT Multi-View Pitch-Homographie (`transform_timeline_between_views` in `engine/pipeline/core/pitch.py`)**:
  - Die Szene wird kanonisch in der Benchmark-Ansicht (`home_goal_view`) generiert und verlustfrei über reale FIFA-Spielfeldkoordinaten ($105\text{m} \times 68\text{m}$) in jede beliebige Zielkamera (`side_view_home`, `CAM_45`) umgerechnet.
  - **16-Meter-Linien Parität**: Mit `end_x = 98.7, end_y = 40.0` trifft der Pass exakt bei $lx = -33.86\,\text{m}$ ein – der Schütze steht in Front-View UND Side-View haargenau auf der 16m-Linie, und die Tordistanz beträgt in beiden Kameras exakt $16.1\,\text{m}$ (`16.1M · TOR`).
  - **Kader-Parität**: Identische Akteure (`deman`, `lynen`, `friedl`, `zagadou`, `mittelstaedt`, `vagnoman`, `stiller`, `karazor`), identische Laufzeiten (~0.5s) und $0.0\,\text{px}$ Drift über alle Perspektiven hinweg.
* **Absicherung**: Testsuiten `tests/test_freeze_frame_realism.py` (7/7 Tests) und `tests/test_doppelpass_flank_and_view_parity.py` (3/3 Tests) grün.

---

### 3.14 Meilenstein 5: StatsBomb 360 Open-Data Connector & Replay realer Bundesliga-Tore
* **StatsBomb 360 Open-Data Connector ([`engine/pipeline/core/statsbomb_connector.py`](file:///c:/overturbo/engine/pipeline/core/statsbomb_connector.py))**:
  - **Automatischer Fetch & Lokaler Cache**: Lädt `events/{match_id}.json` und `three-sixty/{match_id}.json` direkt aus StatsBomb Open Data (GitHub) und speichert sie lokal in `data/statsbomb_cache/` (inklusive Offline-Fixture-Fallback).
  - **SSOT Event-Merge**: Führt Event-Feed und 360-Tracking-Frames über `event["id"] == frame["event_uuid"]` headless zusammen.
  - **Sequenz-Extraktor für Tore**:
    * Identifiziert alle Tore (`type.name == "Shot"` & `shot.outcome.name == "Goal"`).
    * Findet automatisch das unmittelbare Vorlagen-Event ($t_0$ via `shot.key_pass_id` oder vorausgegangene Ballaktion) und den Schuss ($t_1$).
    * Extrahiert reale Koordinaten (z. B. Pass von `[116.1, 54.4]` auf `[115.7, 35.5]`, Abschluss auf `[120.0, 37.7, 0.0]`) und beide 360-`freeze_frame`-Arrays (mit je 11 Spielern).
  - **Smart Squad Mapping auf 22 Ready-Spieler**:
    * Mappt reale Akteure (wie Chris Führich $\to$ `fuehrich`, Josha Vagnoman $\to$ `vagnoman`, Deniz Undav $\to$ `undav`) direkt auf vorgerenderte 8-Kamera-Sprites des VfB Stuttgart.
    * Mappt gegnerische Abwehrreihen und Torhüter deterministisch auf unseren Ready-Kader (`werder_bremen` in `away` / `gk_away`), sodass 100% aller 360-Positionen sofort und fehlerfrei mit existierenden Sprites besetzt sind.
* **Erweiterung des Scene Lab ([`tools/scene_lab.py`](file:///c:/overturbo/tools/scene_lab.py))**:
  - `python tools/scene_lab.py --fetch-bundesliga`: Sucht und listet Bundesliga-Spiele (insb. VfB Stuttgart & Werder Bremen) inkl. aller Tore.
  - `python tools/scene_lab.py --match-id <id> --goal-index <idx> --preview`: Blitzschnelle Kompilierung & Validierung.
  - `python tools/scene_lab.py --match-id <id> --goal-index <idx> --view front_view --render` (bzw. `--view side_view`): Rendert reale Bundesliga-Tore als sendefertige 9:16-Clips.
* **Erster echter Härtetest (VfB Stuttgart vs. Bayer Leverkusen 39' Führich) & View-Polish**:
  - Referenz-Szenario: [`config/scenarios/real_bundesliga_stuttgart_goal.json`](file:///c:/overturbo/config/scenarios/real_bundesliga_stuttgart_goal.json)
  - Front-View Broadcast: [`output/real_bundesliga_goal_front_916.mp4`](file:///c:/overturbo/output/real_bundesliga_goal_front_916.mp4) (3.36 MB)
  - Side-View Broadcast: [`output/real_bundesliga_goal_side_916.mp4`](file:///c:/overturbo/output/real_bundesliga_goal_side_916.mp4) (3.38 MB)
* **Fundamentale 2.5D Tiefen-Engine & Gedachte Z-Achse ([`engine/pipeline/timeline_to_composite.py`](file:///c:/overturbo/engine/pipeline/timeline_to_composite.py))**:
  - **Mathematische Trennung von Rasen-Tiefe und Flughöhe**:
    * *Rasen-Tiefe ($ground\_y$)*: Position auf dem Spielfeld. Größeres $ground\_y$ = näher an der Kamera.
    * *Gedachte Z-Achse ($altitude = ground\_y - y$)*: Echte 3D-Flughöhe des Balls über dem Rasen. Bei steigender Höhe wandert der Ball auf dem Bildschirm nach oben (kleineres $y$).
    * Naive Sortierung nach Bildschirm-$y$ würde einen hohen Flugball fälschlicherweise in den Hintergrund schieben. Reines $ground\_y$ würde verhindern, dass der Ball über einen Vordergrundspieler hinwegfliegen kann.
  - **Prinzipielle 5-Stufen-Tiefenlogik**:
    1. *Universelle Basistiefe*: `calculate_scene_depth(ground_y, view_id, is_ball=True)` skaliert den Ball auf dem Rasen konsistent mit den Feldspielern (`front_view`: $2000.0 + ground\_y \times 0.5$, `side_view`: $3200.0 + ground\_y \times 0.1$).
    2. *Ballführer-Schutz (Carrier Selection)*: Statisten und Bystander (`"ambient"` im `entity_id`) sowie Torhüter werden strikt als Ballführer ausgeschlossen. Ein Spieler gilt nur als Ballführer, wenn $altitude \le 35\text{ px}$ und der Ball bodennah an seinen Füßen liegt ($|px - bx| \le 65, |p\_gy - b\_gy| \le 35$).
    3. *Kicker-Departure-Garantie*: Beim Verlassen des Kicker-Fußes bei $t_0$ bleibt der Ball zwingend vor dem Kicker-Sprite ($z_{\text{ball}} \ge z_{\text{kicker}} + 2.0$).
    4. *Obstacle-Interaktion & Gedachte Z-Achse*: Steht ein Spieler $P$ auf dem Rasen näher an der Kamera als der Bodenschatten des Balls ($p\_gy > b\_gy + 8\text{ px}$) und befindet sich im horizontalen Bildkorridor ($|px - bx| \le 55\text{ px}$):
       - **Überkopfflug ($by \le p\_gy - 135\text{ px}$)**: Der Ball fliegt über den Kopf des Spielers hinweg $\to$ Render vor dem Spieler ($z_{\text{ball}} = \max(z_{\text{ball}}, z_P + 1.0)$).
       - **Flacher Ball ($by > p\_gy - 135\text{ px}$)**: Der Ball befindet sich auf Körper-/Beinhöhe $\to$ Der Vordergrundspieler verdeckt den Ball physikalisch korrekt ($z_{\text{ball}} = \min(z_{\text{ball}}, z_P - 1.0)$).
    5. *Netz-Verankerung*: Im Tornetz bleibt der Ball bei $z=1900.0$ (`front_view`) bzw. $z=2900.0$ (`side_view`) hinter Pfosten und Netzmaske.
* **Side-View 9:16 Broadcast-Framing & Zoom-Kalibrierung ([`open_play_steps.py`](file:///c:/overturbo/engine/pipeline/resolvers/open_play_steps.py) & [`open_play_resolver.py`](file:///c:/overturbo/engine/pipeline/resolvers/open_play_resolver.py))**:
  - **Zoom-Parität**: In 9:16-Porträtformat beträgt der Grundzoom durch das vertikale Canvas-Verhältnis bereits $1.778\times$. Ein zusätzlicher $1.75\times$ Zoom führte zu einer extremen $3.11\times$-Vergrößerung (nur 463px sichtbare Breite auf 2560px Rasen) mit unruhigem Kameraschwenken.
  - **Kalibrierung**: Neuer SSOT-Default `default_zoom_side_view_9_16: 1.15` in [`config/playbooks/open_play_timing.json`](file:///c:/overturbo/config/playbooks/open_play_timing.json). Bei $1.15\times$ zeigt das 9:16-Format eine 704px breite Szene, sodass Flankengeber (Vagnoman), Torschütze (Führich) und das Tor simultan harmonisch im Bild bleiben.
  - **Tor-Framing**: Zentrierung bei Einschlag auf $x = \text{goal\_x} + 20\text{ px}$ (Torlinie und Netz) statt $-120\text{ px}$ außerhalb des Spielfelds in den Rängen.
* **Absicherung**: Test-Suite [`tests/test_ball_layer_z.py`](file:///c:/overturbo/tests/test_ball_layer_z.py) (10/10 Tests grün) und [`tests/test_statsbomb_real_backtest.py`](file:///c:/overturbo/tests/test_statsbomb_real_backtest.py) (6/6 Tests grün).

---

### 3.15 Broadcast-Polish für Reale Match-Events (Phase A/B Regie, 3-Phasen Gaze & Anti-Clustering)
* **Zweistufige Regie-Logik für 9:16 Creator-Clips ([`engine/pipeline/resolvers/ui_resolver.py`](file:///c:/overturbo/engine/pipeline/resolvers/ui_resolver.py) & [`open_play_steps.py`](file:///c:/overturbo/engine/pipeline/resolvers/open_play_steps.py))**:
  - **Phase A – Live-Spielzug & Einschlag (`0.0s` bis `t_goal + 1.1s`)**:
    * Unteres Bilddrittel bleibt zu 100 % sauber und frei von Bauchbinden / Lower Thirds (`t_lt_start = round(t_goal + 1.1, 3)` im 9:16-Porträtmodus).
    * Volle Sichtbarkeit von Torschuss, Hechtsprung des Keepers, Netzeinschlag und Abprallkinetik.
  - **Phase B – Hero Celebration Close-Up + Lower Third (`t_goal + 1.1s` bis Clip-Ende)**:
    * Ab `t_goal + 0.9s` setzt eine weiche, zügige Kamerafahrt ein, die bei `t_goal + 1.1s` im vollen Close-Up ankommt.
    * Zoom-Faktor: $+40\,\%$ Vergrößerung gegenüber der Spielkamera ($1.75 \times 1.40 = 2.45$ in `front_view`, $1.15 \times 1.40 = 1.61$ in `side_view`).
    * Vertikaler Offset (`offset_y = -55.0px` via [`get_celebration_camera_offset_y`](file:///c:/overturbo/engine/pipeline/playbook_helpers.py)): Zentriert Kopf und Oberkörper des Schützen bei $Y \approx 38\,\%\dots 62\,\%$ des 9:16-Frames.
    * Exakt hier blendet die 3D-Bauchbinde (`FUEHRICH | 3.5M • TOR | 1 : 0`) bei $Y \ge 76\,\%$ ein, ohne den Oberkörper des jubelnden Schützen zu schneiden oder zu verdecken.
* **Dynamisches 3-Phasen Gaze-Tracking & Anti-Clustering ([`freeze_frame_resolver.py`](file:///c:/overturbo/engine/pipeline/resolvers/freeze_frame_resolver.py))**:
  - **Screen-Space Vektor-Gaze pro Kamera**:
    * Blickwinkel werden mit `resolve_actor_view_from_vectors(..., use_eight_way=True)` stets im View-spezifischen Screen Space berechnet (keine 90°- oder Vorzeichen-Fehler).
  - **3-Phasen-Blickfolge**:
    1. *Phase 1 (bis `t_shot`)*: Alle Spieler blicken zum Ball bzw. Anspielort (`ball_s_pass`).
    2. *Phase 2 (`t_shot` bis `t_goal + 0.35s`)*: Alle Spieler drehen ihren Idle-Oktanten zum Tornetz / Schützen (`CAM_back*` in `front_view`, `CAM_side_left*` in `side_view_home`).
    3. *Phase 3 (ab `t_goal + 0.35s`)*: Mitspieler schauen zum jubelnden Schützen; die nächsten 1–2 Mitspieler spielen `raise_arms`, die übrigen `idle`. Gegnerische Verteidiger schauen ins eigene Netz; ca. 50 % spielen `disappointed`, 50 % `idle`.
    * Strikt **$0.0\,\text{px}$ Idle-Drift** in allen Aktionen garantiert.
  - **Pairwise Anti-Clustering im Strafraum**:
    * Iterative Relaxation (`enforce_pairwise_actor_separation`) garantiert vor und nach Korridor-Projektion einen Mindestabstand von $\ge 2.2\,\text{m}$ physisch bzw. $\ge 85\,\text{px}$ X-Versatz im Screen Space.
* **Scorebug-Kontrast & Tribünen-Wappen in `front_view` ([`ui_resolver.py`](file:///c:/overturbo/engine/pipeline/resolvers/ui_resolver.py) & [`timeline_to_composite.py`](file:///c:/overturbo/engine/pipeline/timeline_to_composite.py))**:
  - **Luminanz-Prüfung für Scorebug-Flügel**: Bei hellen Trikots (z. B. VfB Stuttgart `#FFFFFF`) erzwingt die Logik die Vereinsprimärfarbe (`#E30613` Stuttgart-Rot) statt Weiß, kombiniert mit schneeweißem Text für maximalen Broadcast-Kontrast.
  - **Tribünen-Wappen Skalierung & Platzierung**: Wappenhöhe in `front_view` von 150px auf 80px skaliert, tiefer in die Ränge verschoben ($Y = 424.0$) und Transparenz auf $\alpha = 0.65$ gesetzt $\to$ vollständige Kollisionsfreiheit mit dem oberen Scorebug.
* **Absicherung**: Suite [`tests/test_statsbomb_real_backtest.py`](file:///c:/overturbo/tests/test_statsbomb_real_backtest.py) (6/6 Tests grün).

---

### 3.16 Feinkalibrierung der Spielzug- & Kamera-Dynamik (Box-Crash, Staggered Runner-Budget, Passgeber-Framing & Zoom-Hub)
* **Kanonische Abstands-Entzerrung & Spielfeldgrenzen im logischen Meter-Raum ([`freeze_frame_resolver.py`](file:///c:/overturbo/engine/pipeline/resolvers/freeze_frame_resolver.py))**:
  - Frühere screen-spezifische Shifts ($\ge 85\text{px}$) verzerrten in der Seitenansicht durch die steile Perspektive physische Abstände drastisch (bis zu 10 Meter in Feldlänge) und schoben Spieler teilweise hinter die Torauslinie.
  - **Lösung**: Die Abstands-Entzerrung (`enforce_pairwise_actor_separation`) arbeitet nun strikt im **logischen Pitch-Meter-Raum** ($lx, ly$). Bei Repulsion wird exakt derselbe Verschiebungsvektor $(dlx, dly)$ auf $P_0$ und $P_1$ angewendet $\to$ $\|P_1 - P_0\| = \text{konstant}$! Künstliche Drift oder Dehnung zwischen den Ansichten ist mathematisch ausgeschlossen ($0.000\text{m}$ Paritäts-Differenz).
  - **Harte Spielfeld-Begrenzung**: Sämtliche Start- und Endkoordinaten werden mathematisch auf $x \in [-51.0, 51.0]\,\text{m}$ und $y \in [-33.0, 33.0]\,\text{m}$ geclampt. Kein Spieler kann jemals außerhalb des Spielfelds oder hinter dem Tor platziert werden.
* **Beruhigung der `side_view` (Staggering & Gaze-Ruhe)**:
  - **Hartes Läufer-Budget (`MAX_AMBIENT_RUNNERS = 3`)**: Maximal die 3 zentralsten Box-Akteure führen `fast_run` aus. Rückraum- und Außenbahnspieler verharren ruhig im Stand-Deadzone-Idle mit $0.0\text{px}$ Drift.
  - **Asynchrones Start-/Stopp-Timing**: Läufer starten gestaffelt bei `0.05s`, `0.22s` und `0.40s` mit Laufzeiten von `1.10s`, `1.45s` und `1.75s` (Ankunft bei `1.15s`, `1.67s`, `2.15s`). Kein synchrones Einfrieren im selben Frame!
  - **Beruhigtes Gaze-Tracking**: Genau 1 sanfter Übergang vom Ball-/Tor-Fokus zum Post-Goal Jubel/Enttäuschung bei $t_{\text{goal}} + 0.40\text{s} + \text{jitter}$ anstelle hektischer 3-Phasen-Blickwechsel.
* **Perfektioniertes Weitwinkel- & Vorlagen-Framing in `front_view` (Fokus auf Ball mit Tor-Offset)**:
  - **Behebung der 1.75-Zoom-Blockade**: In den Resolvern (`open_play_steps.py` & `open_play_resolver.py`) wurde der Model-Default `zoom_strength = 1.75` in Front-Views bisher nicht auf `def_zoom` überschrieben. Nun werden alle Alt-Defaults ($1.25$, $1.70$, $1.75$) sauber auf das SSOT-Timing (`default_zoom_9_16: 1.15`) aufgelöst (Sichtbreite $1252\text{px}$).
  - **Fokus auf den Ball mit Offset Richtung Tor**: Die Kamera führt $cx$ während der gesamten Vorbereitung dynamisch als gewichteten Mittelwert aus Ball-X und Tor-X ($cx = bx \cdot 0.50 + gx_{\text{goal}} \cdot 0.50$).
  - **Vorlagengeber-Garantie & Maximale Sicht auf die Mitte**: Über $cx \ge px_{\text{passer}} + 100\text{px} - \frac{W_{\text{vis}}}{2}$ wird garantiert, dass Vorlagengeber Vagnoman (#24) beim Start ($0.1\text{s}$, Ballannahme), beim Schlagen der Hereingabe ($0.4\text{s}\dots 0.8\text{s}$) und während des Ballflugs mit über $370\text{px}$ Sicherheitsabstand zum rechten Rand vollständig im Bild bleibt, während gleichzeitig die gesamte Strafraummitte mit den einlaufenden Spielern und das gegnerische Tor dominant zu sehen sind!
  - **Dramatischer Zoom-Punch beim Jubel**: Weite Totale während des Spielaufbaus ($1.15\times$), gefolgt von einer dynamischen Beschleunigung ins Hero Celebration Close-Up bei $t_{\text{goal}} + 1.1\text{s}$ auf $2.45\times$ ($+113\,\%$ Zoom-Hub!), wo unten die 3D-Bauchbinde sauber einfährt.
* **Absicherung**: Gesamtes Test-Suite **276 von 276 Tests grün (1 skipped)**.

---

### 3.17 Zweites reales Bundesliga-Tor: Deniz Undav (Match 3895320 Goal 1, Bayer Leverkusen vs. VfB Stuttgart)
* **Backtesting & Verifikation des 2. Match-Events**:
  - Rekonstruktion von **Match 3895320 Tor 1** (56:01): Deniz Undav erzielt das 0:2 für den VfB Stuttgart in der BayArena.
  - $t_0 = 17$ Akteure im 360-Snapshot, $t_1 = 16$ Akteure im Schuss-Snapshot.
  - Vorlagengeber Josha Vagnoman (#24), Torschütze Deniz Undav (#26), Torwart Michael Hein (#1).
* **Pipeline-Korrektur für Open-Play Spielaufbau**:
  - In StatsBomb werden Spielzüge, die aus einem Abstoß (`From Goal Kick`), Einwurf (`From Throw In`) oder einer geklärten Ecke entstehen, unter `play_pattern` geführt, sind aber bei `shot.type == "Open Play"` reguläres Open Play.
  - `statsbomb_connector.py` und `event_ingest.py` stellen nun sicher, dass solche Tore immer sauber als `open_play (through_ball / powershot)` klassifiziert werden und nicht irrtümlich als Freistoß oder Ecke interpretiert werden.
* **Trikots, Scorebug & Lower-Third Parität**:
  - Trikot-Zuweisung: VfB Stuttgart (Rotes Auswärtstrikot) vs. Werder Bremen / Gegner (Grünes Heimtrikot).
  - Scorebug mit dynamischem Kontrast: **VFB** (Rot `#E30613`) vs. **SVW** (Grün `#1D9053`), schaltet bei Tor auf `1 : 0`.
  - 2-stufige TV-Regie perfekt umgesetzt:
    * Live-Spielzug ($0.0\text{s}$ bis $t_{\text{goal}} + 1.1\text{s} = 2.919\text{s}$) komplett clean ohne Lower Third.
    * Hero Celebration Close-Up ab $t_{\text{goal}} + 1.1\text{s}$ ($2.45\times$ Zoom) mit Deniz Undavs 3D-Bauchbinde (`UNDAV | 11.7M • TOR | 1 : 0`) und echtem Foto-Porträt.
* **Ergebnis-Videos**:
  - [`real_bundesliga_goal2_front_916.mp4`](file:///c:/overturbo/output/real_bundesliga_goal2_front_916.mp4) (3.65 MB, Front-View)
  - [`real_bundesliga_goal2_side_916.mp4`](file:///c:/overturbo/output/real_bundesliga_goal2_side_916.mp4) (2.89 MB, Side-View)
* **Absicherung**: Gesamte Test-Suite **276 von 276 Tests grün (1 skipped)**.

---

### 3.18 Automatische TV-Kamera-Perspektiven-Parität („Weg A“ für Angriffsrichtung)
* **DFL-Kamera-Realität & Problemstellung**:
  - In realen TV-Übertragungen (Führungskamera auf der Haupttribüne) bleibt die Kameraposition das gesamte Spiel über fest.
  - In der 2. Halbzeit wechseln die Teams die Seiten. Greift ein Auswärtsteam (z. B. VfB Stuttgart in Leverkusen) in Halbzeit 2 an, stürmt es von links nach rechts auf das rechte Tor (`away_side`).
  - Frühere OverTurbo-Standard-Einstellung: Standardmäßig zielte `side_view` immer auf das linke Tor (`home_side`), was für 2. Halbzeiten von Auswärtsteams die reale TV-Optik invertierte.
* **Vollautomatische Auflösung nach DFL-Standard („Weg A“)**:
  - Implementierung von `resolve_broadcast_target_goal_side(period, is_home_team, explicit_side)` in `event_ingest.py`.
  - **Halbzeit 1 (`period == 1`)**: Heimteam stürmt auf `away_side` (rechts), Auswärtsteam auf `home_side` (links).
  - **Halbzeit 2 (`period == 2`)**: Heimteam stürmt auf `home_side` (Heimkurve, links), Auswärtsteam stürmt auf `away_side` (Gästekurve, rechts).
  - **Expliziter Override**: Wird `target_goal_side="home"` oder `"away"` übergeben, hat dies immer Priorität vor der Automatik.
* **Architektur & Schutz der kanonischen Front-View**:
  - In `convert_match_event_to_playbook` wird bei `target_goal_side == "away"` eine generische `--view side_view` transparent zu `side_view_away` aufgelöst.
  - Die kanonische `front_view` (`home_goal_view`, $lx = -52.5\text{m}$) bleibt davon unberührt und zentriert auf das Zielfeld, um Verzerrungen von Strafraumdistanzen und Schusswinkeln auszuschließen.
  - Automatische Integration in `statsbomb_connector.py` (liest `period` aus dem Event) und `scene_lab.py` (CLI-Flag `--target-goal-side auto|home|away`).
* **Ergebnis & Verifikation**:
  - Reales Undav-Tor (56. Minute $\to$ Halbzeit 2, Auswärtsteam VfB) wird bei `python tools/scene_lab.py --match-id 3895320 --goal-index 1 --view side_view` automatisch mit Angriff nach rechts auf das Tor bei $X \approx 2145\text{px}$ gerendert.
  - Neuer Regressionstest `test_weg_a_automatic_tv_broadcast_parity` in `tests/test_statsbomb_real_backtest.py`.

---

## 4. Stärken & Roadmap

### 4.1 Alleinstellungsmerkmale
1. **Unvergleichliche Geschwindigkeit**: Unter 2 Sekunden Renderzeit auf Standard-CPUs ohne GPU-Kosten.
2. **Vollständige SSOT-Reinheit**: Sämtliche Geometrien, Reaktionszeiten und Blickwinkel liegen in versionierten JSONs.
3. **Keine Diskontinuitäten ($C^0$-Stetigkeit)**: Nahtlose Übergänge ($0.000\text{ px}$ Drift) bei Pässen, Dribblings, Drehungen, Torabschlüssen und Ball-Rotationen.
4. **100 % 4-Kamera-Parität & View-Converter**: Identische Qualität und Robustheit in allen 4 Ansichten (`front_view:home`, `front_view:away`, `side_view:home`, `side_view:away`) inklusive verlustfreier Chirality-Invarianz.
5. **TV-Broadcast Highlight-Flow**: Vollautomatischer Zusammenschnitt aus Live-Spielzug in `side_view` mit dynamischem Celebration-Zoom ($1.0 \to 1.85$) auf den Schützen, smarter 0.2s White-Flash-Blende und zeitoptimiertem `front_view`-Replay mit dezentem `"REPLAY"`-Badge.
6. **Smart 9:16 Portrait Framing & Zoom-Steuerung**: Analytisch berechneter Bildausschnitt für Hochkant-Formate (TikTok/Reels/Shorts) in Front- und Seitenansicht: Schütze und Ball bleiben felsenfest im Fokus, während das Sichtfenster in Schussrichtung maximal weit zum Tor hin geöffnet wird. Bei weiterem Zoom ($Z \le 1.25$) werden Schütze und Tor nahtlos gemeinsam im Bild gehalten.

### 4.2 Priorisierte Roadmap
1. **Multi-Camera Cut (Das Highlight-System)**: [ERLEDIGT in WP D via `side_to_front_replay`]
2. **Audio- & Sound-FX Engine (SFX-Pipeline)**: [ERLEDIGT in Option 3 via `audio_sfx.py`]
3. **Side-View Tornetz-Wobble**: [ERLEDIGT via dedizierte Clamping-Masken in `timeline_to_composite.py`]
4. **Headless Live-Data Ingest (Event-API)**: [ERLEDIGT in Option B via StatsBomb 360 Playmobil Resolver, SSOT Multi-View Homographie & Scene Lab]
5. **Backtesting & Historisches Match-Replay**: [ERLEDIGT in Meilenstein 5 via StatsBomb 360 Open-Data Connector, 22-Spieler-Kader-Mapping & Scene Lab CLI]

---

## 5. Entwickler-Leitfaden & Dokumentations-Sitemap

> [!IMPORTANT]
> **Die Goldene Regel für OverTurbo:**  
> Versuche niemals, Logik-Probleme im FFmpeg-Render-Schritt ([`timeline_to_composite.py`](file:///c:/overturbo/engine/pipeline/timeline_to_composite.py)) zu flicken! Berechne alle Ausnahmen und Anker immer oben in den **Resolvern**, sodass die Timeline bereits mathematisch narrensicher an FFmpeg übergeben wird.
> **No Automatic Heavy Renders:** Führe niemals eigenständig schwere Video-Rendering-Skripte aus; das Rendern initiiert der Anwender über das UI oder explizit via `--render` im Scene Lab.

### Spezialisierte Dokumente im Verzeichnis [`docs/`](file:///c:/overturbo/docs/)
* [`rules_scene_placement.md`](file:///c:/overturbo/docs/rules_scene_placement.md): Die MVC-Sphären, Logical Pitch Meter und die Wahrheitstabelle ("Wer entscheidet was?").
* [`physics_architecture.md`](file:///c:/overturbo/docs/physics_architecture.md): Mathematische Spezifikationen für Flugkurven, Magnus-Drall, Netzeinschlag, Banden-Rebound und Homographie.
* [`composite_contract_v1.md`](file:///c:/overturbo/docs/composite_contract_v1.md): Das JSON-Schnittstellen-Format für den Composite-Worker.
* [`ssot_verification_guide.md`](file:///c:/overturbo/docs/ssot_verification_guide.md): Leitfaden für automatisierte Test-Suiten.
* [`changelog.md`](file:///c:/overturbo/docs/changelog.md): Das fortlaufende Entwickler-Tagebuch mit detaillierten Root-Cause-Analysen behobener Probleme.

---

## 6. Standard Operating Procedure (SOP) & Scene Lab Blueprint System

### 6.1 Der Paradigmenwechsel: Vom manuellen Timeline-Coding zur deterministischen Pipeline
* **Manuelle Timelines sind überholt**: Das manuelle Schreiben von 1.000-Zeilen `timeline.json`-Dateien ist offiziell abgeschafft.
* **Universelle Event-Pipeline**: Egal ob Open Play (Steilpass, Doppelpass, Konter) oder Deadballs (Elfmeter, Freistöße, Ecken) – alle Spielzüge durchlaufen dieselbe 4-Stufen-Pipeline:
  1. `Event / Blueprint` (JSON-Spezifikation)
  2. `Playbook-Kompilierung` (< 20 ms via `event_ingest.py`)
  3. `Kanonische SSOT-Timeline` (`front_view` mit Ground-Truth-Physik)
  4. `Multi-View Homographie` (`pitch.py` rechnet verlustfrei in `side_view` um)
  5. `FFmpeg Broadcast Composite` (Smart 9:16 Crop, Scorebug, Lower Third, Audio SFX)

### 6.2 Die 6 Standard-Blueprints (`config/scenarios/`)
In [`config/scenarios/`](file:///c:/overturbo/config/scenarios/) liegen die kanonischen Vorlagen für die 6 wichtigsten Fußball-Archetypen:
1. `through_ball_16m.json`: Steilpass Dinkçi $\to$ Füllkrug Abschluss auf 16m-Linie (`16.1M · TOR`).
2. `chip_over_gk.json`: Steilpass $\to$ Heber über den herausstürmenden Torwart flach ins Toreck.
3. `square_pass_tapin.json`: Grundliniendurchbruch $\to$ scharfer Querpass vors Tor $\to$ Tap-in Abstauber.
4. `penalty_panenka.json`: Elfmeter $\to$ Panenka-Lupfer in die Tormitte (`11.0M · ELFMETER`).
5. `freekick_layoff.json`: 2-Mann-Freistoß aus 25m gegen Mauer mit Kurzpass-Ablage und Vollspannstoß (`25.9M · FREISTOSS`).
6. `corner_short.json`: Kurze Ecke von rechts $\to$ Anspiel an 16er-Kante $\to$ Direktabnahme ins Eck.

### 6.3 Das CLI Test- & Entwickler-Werkzeug (`tools/scene_lab.py`)
Das Werkzeug [`tools/scene_lab.py`](file:///c:/overturbo/tools/scene_lab.py) erlaubt blitzschnelles Testen und Rendern von Vorlagen und realen Bundesliga-Toren:
* `python tools/scene_lab.py --list`: Listet alle Vorlagen auf.
* `python tools/scene_lab.py --scenario <id> --preview`: Validiert die Szene und prüft Action-Jobs in 2-3 Sekunden (ohne Video-Render).
* `python tools/scene_lab.py --scenario <id> --view side_view --render`: Rendert das finale 9:16 Video in beliebiger Kamera.
* `python tools/scene_lab.py --scenario <id> --override shooter_id=kane --preview`: Überschreibt Parameter spontan zur Laufzeit.
* `python tools/scene_lab.py --fetch-bundesliga`: Listet verfügbare Bundesliga-Spiele (insb. VfB Stuttgart & Werder Bremen) und Tore aus StatsBomb Open Data auf.
* `python tools/scene_lab.py --match-id 3895167 --goal-index 0 --preview`: Schnelle Validierung eines echten Bundesligators.
* `python tools/scene_lab.py --match-id 3895167 --goal-index 0 --view front_view --render`: Rendert das reale Bundesligator als sendefertigen 9:16-Clip.
