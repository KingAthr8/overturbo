# OverTurbo — Technical Whitepaper & Architecture Decision Records (ADR)

**Dokumenten-Status:** Offizielle Referenz-Architektur (Production v1)  
**Zielgruppe:** CTOs, Principal / Staff Software Engineers, Broadcast-Tech-Partner & Due-Diligence-Auditoren  
**Repository-Wurzel:** [`C:\overturbo`](..)  
**Letzte Verifikation gegen Codebase & Test-Suite:** Blender `5.0.1` Core · FastAPI Studio Engine · frischer `pytest`-Lauf, dokumentiert in [`docs/ai_tech_briefing.md`](./ai_tech_briefing.md) und ergänzt um [`tests/test_face_mask_shader.py`](../tests/test_face_mask_shader.py); keine feste Testzahl.

---

## Inhaltsverzeichnis

1. [Executive Summary & Architektur-Paradigma](#1-executive-summary--architektur-paradigma)
2. [Architecture Decision Records (ADR): Warum kein „Live-Blender-Rendering“?](#2-architecture-decision-records-adr-warum-kein-live-blender-rendering)
3. [Die 3D-Asset-Factory & Shader-Pipeline (Blender 5.0 Core)](#3-die-3d-asset-factory--shader-pipeline-blender-50-core)
4. [Räumliche Vektorgeometrie & AI Camera Director](#4-räumliche-vektorgeometrie--ai-camera-director)
5. [Deterministische Playbook-Resolver & Physik-Invarianten](#5-deterministische-playbook-resolver--physik-invarianten)
6. [Compositing-Engine, Audio-Ducking & Director Panel UI](#6-compositing-engine-audio-ducking--director-panel-ui)
7. [Kompaktes „Developer Q&A Cheat-Sheet“ für Fachgespräche](#7-kompaktes-developer-qa-cheat-sheet-für-fachgespräche)

---

## 1. Executive Summary & Architektur-Paradigma

**OverTurbo** ist eine **deterministische, hybride 2.5D Broadcast-Highlight-Engine** zur vollautomatisierten und redaktionell steuerbaren Generierung von Fußball-Spielzügen, Standardsituationen und Taktik-Aufstellungen in Broadcast- (`16:9`) sowie Social-Vertical-Formaten (`9:16`).

Architektonisch basiert das System bewusst **nicht** auf monolithischem Laufzeit-3D-Rendering, sondern auf der strikten Entkopplung dreier spezialisierter Berechnungsdomänen (**Separation of Concerns**):

1. **Ahead-of-Time (AOT) 3D Asset Baking ([`engine/blender_core/`](../engine/blender_core) & [`engine/commands/`](../engine/commands)):** Komplexe skelettale Rigging-Berechnungen (Auto-Rig Pro IK/FK), Subsurface-/BSDF-Beleuchtung, modulare 3D-Haar-Geometrien, prozedurale Trikot-Muster (`MAT_shirt`) und prozedurale Gesichtsprojektionen (`HRN_Master_MASK`) werden pro Spieler und Trikotsatz **einmalig offline** in Headless **Blender 5.0.1** berechnet und als hochkomprimierte, alpha-transparente **RGBA-WebP-Sprite-Sequenzen** über ein kalibriertes **8-Kamera-Ring-Layout (45°-Oktanten)** (mit abwärtskompatiblem 4-Kamera-Fallback) persistiert.
2. **Analytische Vektorgeometrie & Deterministische Playbook-Resolver ([`engine/pipeline/`](../engine/pipeline)):** Deklarative Match-Events (live aus DFL-/Opta-/StatsBomb-Tracking-Feeds oder aus dem interaktiven Studio Director Panel) werden in reinem Python mittels **planarer 3D-Homographie**, **geschlossener Vektoralgebra** und **zustandsbehafteter Action-Hub-Automaten** in wenigen Millisekunden in einen frame-exakten Szenengraphen (`timeline.json`) aufgelöst.
3. **GPU-freies Headless Layer-Compositing ([`engine/worker_composite_layers.py`](../engine/worker_composite_layers.py)):** Ein hochoptimierter FFmpeg-Filtergraph-Compiler übersetzt den Szenengraphen mittels **balancierter binärer Expression-Trees ($O(\log N)$ AST-Tiefe)**, dynamischem **Painter's Z-Sorting**, affinen **Single-Decode-Kontaktschatten**, gecachten **Stadion-Master-Plates** und **prozeduralem Audio-Ducking** ohne jegliche 3D-GPU-Abhängigkeit in sendefertige MP4-Streams.

```mermaid
flowchart LR
    subgraph AOT["1. Offline AOT 3D Asset Factory (O(1) pro Spieler)"]
        BLEND["Blender 5.0.1 Headless (player.blend + Auto-Rig Pro)"]
        SHADER["HRN_Master_MASK + MAT_shirt + 26 3D-Hair Archetypes"]
        WEBP["RGBA-WebP Asset Store (lokaler Katalog: 38 Outfield + 6 CAM_front Celebrations / 22 GK Actions)"]
        BLEND --> SHADER --> WEBP
    end

    subgraph RUNTIME["2. Analytische Laufzeit-Engine (0% 3D-GPU, <50ms CPU)"]
        INGEST["Event Ingest & Director UI (DFL / Opta / StatsBomb / JSON)"]
        VEC["Vector Geometry & Homography (8-Way Azimut, Lead-Pass, AI Camera)"]
        RES["Deterministische Resolver (Open Play, Set-Pieces, GK Freeze)"]
        INGEST --> VEC --> RES
    end

    subgraph COMP["3. Headless Broadcast Compositor (Sekunden pro Clip)"]
        TREE["O(log N) FFmpeg Filtergraph + Dynamic Y-Crossing Z-Sort"]
        AUDIO["44.1kHz Stadium SFX + D2 TTS & -8dB Ducking"]
        ENC["MP4 Encoder Cascade (NVENC -> QSV -> libx264)"]
        TREE --> ENC
        AUDIO --> ENC
    end

    WEBP -.->|"Read-Only Asset Guard (%04d.webp)"| TREE
    RES -->|"timeline.json + composite_job.json"| TREE
    RES -->|"t_kick / t_contact / t_goal"| AUDIO
```

### Kern-Metriken & System-Spezifikationen (Single Source of Truth)

Die folgende Tabelle fasst die verifizierten Produktions-Metriken aus Konfigurations-SSOT ([`config/engine/`](../config/engine)), Live-Asset-Messungen und der automatisierten Test-Suite ([`tests/`](../tests)) zusammen:

| Architektur-Dimension | Verifizierter Systemwert / Metrik | Technische Referenz in der Codebase |
| :--- | :--- | :--- |
| **Broadcast- & Social-Output** | **1080p @ 25 fps** Broadcast-Baseline (internes Master-Canvas `2560×1440` @ `25/30 fps`; Export in `16:9` HD/QHD & `9:16` Vertical `1080×1920` / `1440×2560`, H.264 `yuv420p`) | [`worker_composite_layers.py`](../engine/worker_composite_layers.py), [`timeline_to_composite.py`](../engine/pipeline/timeline_to_composite.py) |
| **Kanonischer Action-Katalog** | **66 aktive JSONs** in `config/actions/` (**72** rekursiv inklusive `_archived`). Lokal: `action_library.json` mit **38 Outfield-** (plus **6** `CAM_front`-Celebrations = **44** volle Outfield-Render-Actions) und **22 GK-Actions** (inkl. `gk_jump_short_catch_l/r`). | [`action_library.json`](../config/engine/action_library.json), [`action_factory.py`](../engine/blender_core/action_factory.py), [`project_action_anchors.py`](../engine/scripts/project_action_anchors.py) |
| **Strikte Rollen-Partitionierung** | Lokaler SSOT: **38 Outfield-** (+ 6 1-Cam-Celebrations) und **22 GK-Actions**. Historische Zwischenstände (**37** / **41** Outfield bzw. **20** GK) sind abgelöst. | [`action_library.py`](../engine/pipeline/core/action_library.py) |
| **Frame-Speicherreduktion (WebP)** | **96,08 % Ersparnis** durch natives RGBA-WebP (`quality=90`, `method=4`): von **~767,3 KB** (RGBA-PNG) auf **~30,1 KB** pro `1920×1080`-Frame (Live-Messung über `1.012` Frames: Ø `30,49 KB`) | [`asset_format.json`](../config/engine/asset_format.json), [`action_optimizer.py`](../engine/pipeline/core/action_optimizer.py) |
| **Bodenanker** | `config/pitch_anchors.json`: **16** Anker in `front_view`, **14** in `side_view` | [`pitch_anchors.json`](../config/pitch_anchors.json) |
| **Bundesliga- & Legacy-Clubs** | **18** Clubs in `leagues/bundesliga/` und **18** Legacy-Club-JSONs in `config/clubs/` | [`leagues/bundesliga/`](../leagues/bundesliga), [`config/clubs/`](../config/clubs) |
| **Audio** | `ambient_vol = 0.22`, **11** Cues in `config/engine/audio_sfx.json`, **16** `.wav`-Dateien in `assets/sfx/` | [`audio_sfx.json`](../config/engine/audio_sfx.json), [`assets/sfx/`](../assets/sfx) |
| **GK-Sprungaktionen** | `gk_jump_l`, `gk_jump_r`, `gk_jump_catch_l`, `gk_jump_catch_r`: dynamisch aus `config/actions/gk/*.json`, `frame_start=1`, `frame_end=98`, `contact_frame=34` | [`config/actions/gk/`](../config/actions/gk) |
| **Runtime 3D-GPU-Auslastung** | **0,0 %** zur Laufzeit der Video-Generierung (reine Vektor-Mathematik + 2D-Layer-Compositing; optionales Hardware-Video-Encoding via NVENC/QSV) | [`worker_composite_layers.py`](../engine/worker_composite_layers.py#L46-L97) |
| **Automatisierte Test-Abdeckung** | Frischer `pytest`-Lauf und Snapshot in [`docs/ai_tech_briefing.md`](./ai_tech_briefing.md); Shader-/Kit-Prüfung in [`tests/test_face_mask_shader.py`](../tests/test_face_mask_shader.py). Keine feste Testzahl im Dokument. | [`tests/`](../tests) |

---

## 2. Architecture Decision Records (ADR): Warum kein „Live-Blender-Rendering“?

In technischen Architektur-Reviews stellen externe 3D- oder Backend-Entwickler regelmäßig die Einstiegsfrage:

> *„Warum ladet ihr die 3D-Figuren nicht einfach live zur Laufzeit aus der `.blend`-Datei und rendert das Video direkt in Blender oder einer Echtzeit-WebGL/3D-Engine?“*

Der folgende **Architecture Decision Record (`ADR-01`)** dokumentiert die quantitative und systemarchitektonische Begründung hinter dem OverTurbo-Paradigma.

### ADR-01: Offline Ahead-of-Time (AOT) 3D-Baking vs. Runtime 3D-Rendering

* **Status:** Accepted & Enforced (durchgesetzt via Read-Only Asset Guard [`ActionAssetMissingError`](../engine/pipeline/core/action_library.py#L10-L12))
* **Kontext:** Am Bundesliga-Spieltag müssen dutzende bis hunderte Highlight-Sequenzen (Tore, Ecken, strittige Zweikämpfe, Startaufstellungen) mit individuellen Spielergesichtern, originalgetreuen Trikots und präziser Ballphysik parallel, deterministisch und zu minimalen Cloud-/Serverkosten generiert werden.

#### 1. Warum eine `.blend`-Datei kein Echtzeit-Laufzeitformat für Webserver ist
Eine Produktionsdatei wie [`blender/player.blend`](../blender/player.blend) ist ein hochkomplexer **DCC-Authoring-Scene-Graph** (Digital Content Creation) und kein leichtgewichtiges Runtime-Delivery-Format:
* **Auto-Rig Pro Dependency Graph (`Depsgraph`):** Das Charakter-Rig (`rig`) evaluiert pro Frame mehrstufige **Inverse-Kinematics-(IK)-Ketten** (`c_foot_ik.l/r`, `c_hand_ik.l/r`), Spine-Twist-Constraints, dynamische `CHILD_OF`-Ball-Constraints (`c_hand_fk.l`) sowie Blender-5.0-Slotted-Action-FCurves über hunderte Deformations- und Kontrollknochen.
* **Nicht-portierbare Blender-Shader-Graphen:** Unser Gesichts-Projektions-Shader [`HRN_Master_MASK`](../engine/blender_core/setup_face_mask.py) nutzt prozedurale Blender-spezifische Mathematik- und `ShaderNodeMapRange`-Knoten (`SMOOTHSTEP`, anatomischer Kinn-/Schläfen-Taper, IEC-61966-2-1 sRGB-to-Linear-Hautton-Abgleich über vier gekoppelte Materialien). Ein Export nach `glTF 2.0` für WebGL/Three.js verliert genau diese prozeduralen Node-Graphen, das 64-Sample-EEVEE-Next-Shading sowie die präzisen Rig-Constraints — das visuelle Ergebnis flacht zu generischer Browser-Spieloptik ab.

#### 2. Quantitative Laufzeit-Kostenrechnung: Live-3D-Render vs. OverTurbo AOT
Betrachten wir einen typischen **12-Sekunden-Highlight-Clip** (`300 Frames @ 25 fps` bzw. `360 Frames @ 30 fps`) einer Strafraumszene (z. B. Eckball oder Kombinationsspiel):
* **Live-Blender-Rendering zur Laufzeit:**
  * In der Szene befinden sich gleichzeitig bis zu **11 voll geriggte 3D-Charaktere** (jeweils mit Unified-Mesh `Player_01`, aktivierter 3D-Haar-Geometrie aus `26` Archetypen, individueller `1024×1024`-Gesichtstextur, Trikot-/Nummern-/Wappen-Shadern) plus 3D-Ball, Tornetz-Deformation und Stadion-Umgebung.
  * Selbst mit **EEVEE Next (`64 TAA Samples`)** in Blender 5.0.1 erfordert das Laden der Multi-Charakter-Szene, die Depsgraph-Evaluation von 11 Armatures pro Frame, das Shadow-Mapping und der Framebuffer-Readback im Schnitt **`0,6 s` bis `1,5 s` pro Frame** auf einer dedizierten Server-GPU (`6–8 GB VRAM` pro Prozess).
  * **Gesamtdauer pro 12s-Video:** **$300 \times 0,8\text{ s} \approx 240\text{ s}$ (`4 bis 7 Minuten` teurer GPU-Rechenzeit pro Clip)**. Bei 50 parallelen Clips an einem Samstagnachmittag um 17:15 Uhr wäre ein massiver Cluster dedizierter Cloud-GPUs (z. B. AWS `g5.xlarge` / `g6.2xlarge` für hunderte `\$` pro Spieltag) erforderlich — inklusive unkalkulierbarer GPU-Treiber- und Speicher-Engpässe im Headless-Betrieb.
* **OverTurbo „Render Once, Reference Forever“ (AOT Sprite-Caching):**
  * Die gesamte 3D-Licht-, Skelett-, Haar- und Shader-Berechnung hat die Laufzeitkomplexität **$O(1)$ pro Spieler und Saison/Trikot** statt $O(\text{Videos} \times \text{Frames})$.
  * **Single-Session Player Batching ([`cmd_action.py`](../engine/commands/cmd_action.py) & [`api/main.py`](../api/main.py)):** Anstatt Blender für jede einzelne Action separat zu starten (was bei 38 Feldspieler- bzw. 22 Torwart-Aktionen jeweils Prozess-Kaltstart, 3D-Mesh-Laden und Depsgraph-Evaluation bedeuten würde), bündelt die Engine Aktionen in **Single-Session Player Batches** via `action_ids: list[str]`:
    - *Phase 1 (Pre-Flight Delta Check):* Vor dem Laden der Szene prüft der Worker bei `force=False` in Millisekunden, welche Aktionen bereits vollständig und valide vorliegen. Sind alle aktuell, terminiert der Job sofort ohne Blender-Overhead (`[SKIP] Alle angeforderten Actions sind bereits aktuell`).
    - *Phase 2 (1x In-Memory Setup im RAM):* Lädt `player.blend`, initialisiert das Auto-Rig Pro Master-Rig, aktiviert den gewünschten 3D-Haar-Archetyp, bindet den `HRN_Master_MASK`-Gesichtsshader, das prozedurale Trikot (`_apply_kit_materials`) und die Kapitänsbinde (`MAT_armband`).
    - *Phase 3 (In-Memory Action Loop):* Iteriert im selben geladenen RAM-Zustand über alle ausstehenden `action_ids`, bindet die Slotted-Action, schaltet Ball-Constraints via `_configure_action_balls` und rendert die Frames direkt als RGBA-WebP. Concurrency-Safe abgesichert im API-Server über [`ActionLockManager.acquire_many`](../api/main.py#L142-L152).
  * **Content-Addressable Face Caching (`face_sha256`):**
    - Um Cache-Invalidierungen robust gegen Git-Checkouts, Cloud-Deployments (z. B. Shadow PC / Docker) und geänderte Dateisystem-Zeitstempel zu machen, ersetzt OverTurbo die fragile `face_mtime`-Prüfung durch einen inhaltsbasierten 12-stelligen SHA-256-Hash ([`compute_file_sha256_short`](../engine/blender_core/color_utils.py) bzw. `compute_face_sha256` in [`cache_metadata.json`](../engine/commands/cmd_action.py#L511)). Bestandsdaten ohne Hash greifen nahtlos auf `face_mtime` zurück.
  * **Plattform- & Laufwerks-Portabilität:**
    - Durch dynamische Pfadauflösung über `"project_root": "."` in [`paths_config.json`](../config/paths_config.json) und [`path_resolver.py`](../config/path_resolver.py) existieren im gesamten System 0 hartcodierte Laufwerksbuchstaben oder absolute Pfadabhängigkeiten (`C:/overturbo`). Die gesamte Engine läuft out-of-the-box portabel auf lokalen Entwicklungsrechnern, CI/CD-Pipelines und Cloud-GPU-Instanzen.
  * **Laufzeit-Ergebnis pro 12s-Video:** **0 % 3D-GPU-Last**. Die Vektor- und Physik-Auflösung dauert **`< 50 ms`**, das FFmpeg-Compositing auf einer regulären Multi-Core-CPU (oder per dedizierter Hardware-Media-Engine NVENC/QSV) nur **wenige Sekunden**.

| Bewertungskriterium | Live-3D-Rendering (Headless Blender zur Laufzeit) | OverTurbo AOT Baking + 2.5D Vector Compositing |
| :--- | :--- | :--- |
| **3D-GPU-Bedarf zur Video-Laufzeit** | Zwingend erforderlich (`6–12 GB VRAM` pro Worker) | **0 %** (reine CPU-Pipeline; optionales HW-Video-Encoding) |
| **Rechenzeit pro 300-Frame-Clip (11 Spieler)** | `3 – 8 Minuten` (GPU-gebunden) | **`~4 – 12 Sekunden`** (CPU / NVENC Media-Engine) |
| **Parallele Skalierbarkeit am Spieltag** | Schlecht (teure GPU-Instanzen, lange Cold-Starts) | **Linear & horizontal** auf günstigen Standard-vCPUs |
| **Determinismus & Frame-Präzision** | Anfällig für IK-Jitter, Physik-Seeds & Shader-Recompiles | **100 % bit- und frame-deterministisch** (`timeline.json`) |
| **Visuelle Treue (`HRN_Master_MASK`)** | Hoch, aber extrem teuer pro Video | **Identisch hoch (Offline-EEVEE-Qualität)** bei `30,1 KB`/Frame |

#### 3. Branchen-Vergleich: Bewährte 2.5D-Engines & DFL „Next Level“ Broadcast-Pipeline
Unsere Architekturentscheidung folgt exakt den bewährten Mustern der leistungsfähigsten Echtzeit- und Broadcast-Systeme der Industrie:
* **AAA 2.5D Game-Engines (*Factorio*, *Hades*, *Diablo II: Resurrected*):** Wube Software (*Factorio*) und Supergiant Games (*Hades*) modellieren und beleuchten ihre Charaktere und Maschinen hochdetailliert in 3D (Blender/Maya), backen diese jedoch *Ahead-of-Time* aus festen Rotationswinkeln in hochkomprimierte 2D-Sprite-Sequenzen. Nur dadurch kann *Factorio* zehntausende animierte Entitäten gleichzeitig mit 60 FPS auf einer Laptop-CPU darstellen und *Hades* kompromisslose Art-Direction ohne Echtzeit-Rigging-Artefakte garantieren.
* **DFL „Next Level“ Broadcast-Pipeline (*TRACAB* / *Beyond Sports*):** In der offiziellen Tracking-Pipeline der Deutschen Fußball Liga wird das reale Spielgeschehen durch optische Stadionkameras (ChyronHego *TRACAB*) zunächst in einen **reinen 2D/3D-Vektorstrom** (`(lx, ly, z, vx, vy)` mit `25 Hz`) abstrahiert. Während *Beyond Sports* für Live-3D-Übertragungen dedizierte Broadcast-GPU-Racks einsetzt, konsumiert OverTurbo über [`POST /api/v1/ingest/match_event`](../api/main.py#L877-L901) exakt dieselben normierten Positions- und Ereignisvektoren (DFL `logical_meters`, Opta `normalized_100`, StatsBomb `statsbomb_120_80`) und verwandelt sie **ohne GPU-Serverfarm** vollautomatisch in taktische Highlight-Clips.

---

## 3. Die 3D-Asset-Factory & Shader-Pipeline (Blender 5.0 Core)

Die Offline-Asset-Generierung kapselt sämtliche Blender-5.0-Operationen strikt in [`engine/blender_core/`](../engine/blender_core) und [`engine/commands/`](../engine/commands). Aufgerufen wird Blender ausschließlich isoliert im Factory-Background-Modus über [`engine/run_job.py`](../engine/run_job.py):

```powershell
blender.exe blender/player.blend --background --factory-startup --python engine/run_job.py -- --job <job.json> --paths config/paths_config.json --scene config/scene_map.json
```

### 3.1 Modulares Rigging & Action Factory ([`action_factory.py`](../engine/blender_core/action_factory.py))

Um sicherzustellen, dass beliebige Animations-Segmente zur Laufzeit nahtlos hintereinandergeschaltet werden können, durchläuft jede aktuell aktive Action der **66 aktiven JSONs** in `config/actions/` (**72** rekursiv) eine dreistufige mathematische Aufbereitung in [`engine/blender_core/action_factory.py`](../engine/blender_core/action_factory.py):

#### Schritt 1: Blender 5.0.1 Slotted-Action-Binding & Euler-Discontinuity-Filterung
* **Slotted Actions & Garbage-Collection-Schutz ([`validate_action_slot_and_fake_user`](../engine/blender_core/action_factory.py#L52-L96)):** Blender 5.0 führte ein geschichtetes Action-Datenmodell (`action.slots` und `action.layers -> strip.channelbags[0].fcurves`, gekapselt in [`apply_action.py`](../engine/blender_core/apply_action.py#L9-L27)) ein. Die Factory bindet jedes Action-Objekt deterministisch an `Slot 1` des Auto-Rig-Pro-Master-Rigs (`rig`) und erzwingt `use_fake_user = True`.
* **Euler-Discontinuity-Filter ([`detect_and_fix_euler_flips`](../engine/blender_core/action_factory.py#L99-L160)):** Beim Retargeting von Motion-Capture-Daten entstehen an $\pm 180^\circ$-Grenzen häufig $2\pi$-Gimbal-Sprünge in `rotation_euler`-FCurves, die bei Sub-Frame-Interpolation oder Bezier-Tangenten zu unnatürlichem Gliedmaßen-Verdrehen führen. Der Filter scannt benachbarte Keyframes $(t_{i-1}, v_{i-1}), (t_i, v_i)$ auf $|v_i - v_{i-1}| > \pi\text{ rad}$ und entfaltet die Kurve analytisch:
  $$\text{turns} = \operatorname{round}\!\left(\frac{v_i - v_{i-1}}{2\pi}\right), \qquad v_i \leftarrow v_i - \text{turns} \cdot 2\pi$$

#### Schritt 2: Automatisiertes 4-Frame Cosine-Pose-Blending über Hub-Zustände
Jede Animation startet und endet in einem von **7 definierten Haltungs-Hubs** (`HUB_IDLE`, `HUB_RUN`, `GROUND_FIELD`, `HUB_GK`, `HUB_GK_BALL`, `GROUND_GK`, `GROUND_SIT`; siehe [`HUB_POSES`](../engine/blender_core/action_factory.py#L24-L32)). Damit der Ein- und Ausstieg in einen Hub $C^1$-stetig (ohne Geschwindigkeitsknick / „Roboter-Ruckeln“) erfolgt, blendet [`blend_values_cosine`](../engine/blender_core/action_factory.py#L187-L217) die ersten und letzten $n = 4$ Frames über eine Kosinus-Easing-Funktion gegen die exakte Hub-Referenzpose:

$$w_{\text{in}}(i) = \frac{1}{2}\left(1 - \cos\!\left(\frac{\pi \cdot i}{n - 1}\right)\right), \quad i \in \{0, \dots, n-1\}$$

Für $n = 4$ ergibt dies den symmetrischen Gewichtsvektor $w_{\text{in}} = [0.0,\; 0.25,\; 0.75,\; 1.0]$ (bzw. $w_{\text{out}} = 1 - w_{\text{in}} = [1.0,\; 0.75,\; 0.25,\; 0.0]$ am Clip-Ende) mit verschwindender erster Ableitung an beiden Nahtstellen.

#### Schritt 3: Automatische 8-Kamera-2D-Anchor-Kalibrierung (mit 4-Kamera-Kompatibilität)
Damit im späteren 2D-Compositing der Fuß beim Schuss exakt den Ball trifft, die Torwarthände bei `contact_frame` millimetergenau am Ball liegen und der Spieler fest auf dem Rasen steht, projiziert [`project_action_anchors`](../engine/blender_core/action_factory.py#L272-L434) (sowie [`engine/scripts/project_action_anchors.py`](../engine/scripts/project_action_anchors.py)) die 3D-Weltkoordinaten ($\mathbf{p}_{\text{world}} = M_{\text{rig,world}} \cdot \mathbf{t}_{\text{bone}}$) über `bpy_extras.object_utils.world_to_camera_view` für alle Kameras des **8-Kamera-Ring-Layouts** (`CAM_front`, `CAM_front_left`, `CAM_side_left`, `CAM_back_left`, `CAM_back`, `CAM_back_right`, `CAM_side_right`, `CAM_front_right` in der Blender-Collection `"cam"`, Radius $R = 13.5\text{ m}$, Höhe $Z = 6.0\text{ m}$, Neigung $70.0^\circ$, Brennweite $100.0\text{ mm}$) in Pixelkoordinaten und speichert sie in [`config/actions/<category>/<action_id>.json`](../config/actions) für den aktuellen Action-Katalog:

* **`start_anchor` (`sole_center` bei `frame_start`):** Bodenprojizierter Mittelpunkt zwischen linkem und rechtem Standfuß:
  $$\mathbf{p}_{\text{start}} = \left(\frac{x_{\text{foot.l}} + x_{\text{foot.r}}}{2},\; \frac{y_{\text{foot.l}} + y_{\text{foot.r}}}{2},\; 0.0\right)$$
* **`contact_anchor` (am exakten `contact_frame`):**
  * **Schuss / Pass (`sole_center` Spann-Sweetspot):** Gewichtete Interpolation zwischen Sprunggelenk und Zehenknochen: $\mathbf{p}_{\text{kick}} = 0.4 \cdot \mathbf{p}_{\text{foot.l/r}} + 0.6 \cdot \mathbf{p}_{\text{toes\_01.l/r}}$.
  * **Torwart-Parade (`hand_center`):** 3D-Mittelpunkt beider Fanghände: $\mathbf{p}_{\text{gk}} = 0.5 \cdot (\mathbf{p}_{\text{hand.l}} + \mathbf{p}_{\text{hand.r}})$.
  * **Kopfball (`head_top`):** Schädelknochen `head.x` (Fallback `c_head.x`) addiert um den anatomischen Stirn-Treffpunkt-Offset $(0.0,\; -0.12,\; +0.05)\text{ m}$.
* **`end_anchor` (`root` bei `frame_end`):** Position von `c_root_master.x` inklusive automatischem `keeper_freeze_check` ($|\Delta x| < 0.001\text{ m},\; |\Delta y| < 0.001\text{ m}$ zwischen `frame_end - 1` und `frame_end` zur Durchsetzung der Keeper Freeze Rule).

---

### 3.2 Prozedurale Gesichts-, Trikot- & Wappen-Shader (`HRN_Master_MASK`, `MAT_shirt`, `MAT_armband`, `MAT_club`)

Alle Spieler teilen sich dasselbe hochoptimierte Unified-Character-Mesh `Player_01`, ergänzt um **26 modulare 3D-Haar-Meshes** (7 Archetyp-Familien von `fade_buzzcut_clean` bis `afro_ringlets_sphere` und `dreads_crop_top`, verwaltet in [`hair_catalog.py`](../engine/blender_core/hair_catalog.py) und am `hair_anchor`-Bone befestigt).

#### Prozedurale Gesichtsprojektion (`HRN_Master_MASK` & [`apply_face.py`](../engine/blender_core/apply_face.py))
Die Individualisierung des Gesichts aus einem einfachen freigestellten `1024×1024`-Porträt-PNG übernimmt unser Custom-Shader **`HRN_Master_MASK`** auf Material-Slot 8/10 (`226` Front-Face-Polygone), dessen Node-Graph in [`setup_face_mask.py`](../engine/blender_core/setup_face_mask.py) und `player.blend` definiert und zur Renderzeit über [`apply_face.py`](../engine/blender_core/apply_face.py#L47-L226) parametrisiert wird:

1. **UV-Zentrierung & Inverse DIVIDE-Skalierung:** Die Mesh-UVs $(u, v)$ werden um das anatomische Projektionszentrum $C_{uv} = (0.4925, 0.3800, 0.0)$ im aktiven `player.blend` zentriert und per `DIVIDE`-Operation entkoppelt skaliert:
   $$dx = u - u_0, \qquad dy = v - v_0, \qquad u_{\text{tex}} = \frac{dx}{\text{face\_scale\_x}} + u_0, \qquad v_{\text{tex}} = \frac{dy - \text{face\_offset\_y}}{\text{face\_scale\_y}} + v_0$$
2. **Dual-Zone Schläfen- & Kinn-Konturierung (`profile_factor(dy)`):** Eine starre Kreis- oder Ellipsenmaske würde an Kieferknochen oder Schläfen über die Polygonkante hinausragen. Der verfeinerte Produktions-Node-Graph (`player.blend`, verifiziert durch [`tests/test_face_mask_shader.py`](../tests/test_face_mask_shader.py)) kombiniert eine obere Schläfen-Verjüngung mit der Kinn-Kontur:
   $$\text{profile\_factor}(dy) = 1.0 - 0.80 \cdot \max(dy,\, 0.0) + 0.20 \cdot \min(dy,\, 0.0), \qquad r_{x,\text{eff}} = \text{face\_rx} \cdot \text{profile\_factor}(dy)$$
3. **Elliptischer Smoothstep-Falloff & Nahtlosigkeits-Garantie:** Aus dem normierten elliptischen Radius
   $$r = \sqrt{\left(\frac{dx}{r_{x,\text{eff}}}\right)^2 + \left(\frac{dy}{\text{face\_ry}}\right)^2}$$
   berechnet ein geclampter `ShaderNodeMapRange` (`interpolation_type = "SMOOTHSTEP"`) über $[\text{face\_fade\_start},\; \text{face\_fade\_end}] = [0.70,\; 1.185] \to [1.0,\; 0.0]$ das weiche Maskengewicht $\alpha_{\text{mask}}$, multipliziert es mit dem PNG-Alphakanal ($\alpha_{\text{final}} = \alpha_{\text{mask}} \cdot \alpha_{\text{png}}$) und blendet im `Skin_Face_Mix`-Knoten nahtlos auf die Basishautfarbe über.
   * **Garantierte Nahtlosigkeit:** [`test_face_mask_shader.py`](../tests/test_face_mask_shader.py) beweist automatisiert in Blender, dass jeder einzelne Grenz-Vertex $\alpha_{\text{mask}} \le 0.001$ erfüllt — es existieren keinerlei sichtbare Polygon-Treppenstufen.
   * **IEC 61966-2-1 sRGB-to-Linear-Konvertierung:** [`hex_to_rgba01`](../engine/blender_core/color_utils.py#L68-L90) rechnet den Spieler-Hex-Hautton exakt linearisiert um und synchronisiert ihn atomar über `HRN_Master_MASK`, `MAT_skin_head`, `MAT_skin` und `MAT_hair`.
4. **JSON-Parameter-Overrides pro Spieler:** Über `param_map` in [`apply_face.py`](../engine/blender_core/apply_face.py#L180-L203) können in jeder Spieler-JSON (`config/players/<club>/<player>.json`) optionale Feinjustierungen (`face_scale_x`, `face_scale_y`, `face_offset_y`, `face_rx`, `face_ry`, `face_fade_start`, `face_fade_end`) hinterlegt werden, die zur Renderzeit direkt die `ShaderNodeValue`-Inputs überschreiben.

#### Prozedurales Trikot- & Material-System (`MAT_shirt`, `MAT_shorts`, `MAT_socks` via `_apply_kit_materials`)
Für alle **18 Vereine** in [`leagues/bundesliga/*/configs/club.json`](../leagues/bundesliga) (Legacy-Spiegel: [`config/clubs/*.json`](../config/clubs)) generiert der Trikot-Shader [`_apply_kit_materials`](../engine/commands/cmd_action.py) authentische Spielkleidung direkt in Blender über die Node-Group `Kit_Pattern_Generator` (mit physikalisch kalibrierter PBR-Textil-Roughness $\approx 0.80$):
* **Muster-Bibliothek:** `solid` (Einfarbig), `chest_ring` (Brustring, z. B. VfB Stuttgart mit parametrisierbarem `ring_y` und `ring_height`), `vertical_stripes` (Längsstreifen, z. B. Gladbach), `hoops` (Querstreifen), `contrast_sleeves` (Abgesetzte Ärmel, z. B. Arsenal), `sash` (Diagonalschärpe), `center_band` (Mittelbalken, z. B. PSG).
* **Farb- & DFL-Nummern-Kontrolle:** Volle Unterstützung von `trim_color`, `sleeve_color` und DFL-konformer Rumpf-Freifläche für Rückennummern (`back_number_patch: 1.0`).
* **Kapitänsbinden-System (`MAT_armband`):** Material-Slot 10 auf dem linken Oberarm von `Player_01`. Jeder Club definiert in seiner JSON `captain_player_id` (z. B. Marco Friedl bei Werder Bremen) sowie kit-spezifische Bindenfarben (`armband_color` für Home und Away). Für Nicht-Kapitäne schaltet der Shader die Binde unsichtbar bzw. synchronisiert sie farblich auf den Ärmel.
* **Rechtssicheres Wappen-System (Pro-Crests auf `MAT_club`):** Auf `MAT_club` erzeugt [`engine/scripts/generate_stylized_badges.py`](../engine/scripts/generate_stylized_badges.py) markenrechtlich unbedenkliche, stilisierte Vereinswappen (Grundformen `diamond`, `circle`, `shield`, `square`/`banner`) mit edlem Wappenglanz ohne geschützte Originalsymbole. Im Scoreboard/Lineup erlaubt der Parameter `badge_mode` (`"stylized"` vs. `"official"`) das unterbrechungsfreie Umschalten zur Laufzeit.
* **Automatisiertes Kader-Onboarding:** [`engine/scripts/team_cropper.py`](../engine/scripts/team_cropper.py) übernimmt den automatischen Ingest von Ligainsider-Kaderlisten, Freistellung von Porträts und JSON-Generierung.

> [!NOTE]
> **Dynamische Ball- & Handschuh-Steuerung zur Renderzeit ([`cmd_action.py`](../engine/commands/cmd_action.py#L248-L432)):** Neben Gesicht und Trikot steuert `cmd_action.py` vollautomatisch den `CHILD_OF`-Constraint des 3D-Balls an der Torwarthand (`c_hand_fk.l`): Bei Fangparaden (`gk_jump_catch_l/r`, `gk_grab_down_l/r`) bleibt der Ball bis `contact_frame - 1` unsichtbar (da er bis dahin als freie 3D-Ball-Trajektorie fliegt) und schaltet exakt im `contact_frame` in den Händen des Keepers auf `hide_render = False` um. Für Dribblings (`fast_run`, `spin_to_l/r`) werden analog vier Fuß-Ball-Objekte (`ball_l`, `ball_r`, `ball_under_l`, `ball_under_r`) frame-genau gekeyframed.

---

### 3.3 Native WebP-Pipeline, Asset Guard & Rollen-Partitionierung

Um den I/O-Durchsatz beim Compositing zu maximieren und den Speicherfußabdruck um über **96 %** zu senken, setzt OverTurbo durchgängig auf **RGBA-WebP**:

* **Direkter & Post-Render RGBA-WebP-Export ([`asset_format.json`](../config/engine/asset_format.json), [`render_frames.py`](../engine/blender_core/render_frames.py#L25-L28), [`action_optimizer.py`](../engine/pipeline/core/action_optimizer.py)):**
  * Blender 5.0.1 schreibt Frames direkt mit `file_format = "WEBP"`, `color_mode = "RGBA"` und `quality = 90` ohne temporären PNG-Zwischenschritt auf die SSD.
  * Für Bestands-PNGs stellt [`action_optimizer.py`](../engine/pipeline/core/action_optimizer.py#L60-L271) (sowie der API-Endpunkt `POST /api/v1/optimize_actions`) eine verlustarme Batch-Konvertierung (`quality=90`, `method=4`) mit atomarer Verifikation bereit.
* **Binäre RIFF/WEBP-Header-Validierung & Read-Only Asset Guard ([`action_library.py`](../engine/pipeline/core/action_library.py#L86-L171)):**
  * Abgebrochene Subprozesse können 0-Byte- oder abgeschnittene Bilddateien hinterlassen, an denen FFmpeg mitten im Video-Render scheitern würde. [`is_valid_webp_file`](../engine/pipeline/core/action_optimizer.py#L39-L57) prüft daher vor jeder Verwendung Dateigröße (`>= 32 Bytes`) sowie die exakten RIFF-Container-Magic-Bytes:
    ```python
    header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    ```
    (bzw. `b"\x89PNG\r\n\x1a\n"` + `b"IEND"`-Trailer für Legacy-PNGs).
  * Der **Read-Only Asset Guard** ([`assert_action_assets_available`](../engine/pipeline/core/action_library.py#L135-L171)) garantiert eine unüberwindbare Mauer zwischen Laufzeit-Compositing und Blender: Fehlt ein benötigtes Kamera-Verzeichnis oder enthält es keine validen Frames, wirft der Resolver sofort deterministisch `ActionAssetMissingError`, anstatt im Webserver-Prozess heimlich Blender nachzustarten.
* **Strikte Rollen-Partitionierung (Outfield vs. Goalkeeper):**
  * In [`config/engine/action_library.json`](../config/engine/action_library.json#L46-L186) sind sämtliche Actions strikt rollenspezifisch partitioniert und auf ihre aktiven Trim-Grenzen (`[frame_start..frame_end]`) zugeschnitten:
    * **Outfield (`38` 8-Wege-Actions + `6` `CAM_front`-Celebrations):** `celebration` (1 + 6 1-Cam), `defense` (4), `locomotion` (16), `passive` (4), `shoots` (13) $\implies$ exakt **`1.425` Frames pro Kamera (`5.700` Frames bei 4 Cams bzw. `11.400` Frames bei 8 Cams)** zzgl. der 6 1-Kamera-Jubelclips. Ein Feldspieler rendert niemals einen Torwart-Hechtsprung.
    * **Goalkeeper (`21` exklusive `gk_*`-Actions inkl. `gk_jump_short_catch_l/r` + `1` geteilter `fast_run` = `22` Rollen-Actions):** Exakt **`1.270` Frames pro Kamera (`5.080` Frames bei 4 Cams bzw. `10.160` Frames bei 8 Cams; `fast_run` ermöglicht das Herausstürmen als Sweeper-Keeper)**. Ein Torwart rendert niemals Grätschen, Übersteiger oder Fallrückzieher.
  * Gegenüber einem unpartitionierten Render aller 57 Katalog-Actions halbiert allein diese Partitionierung die Renderdauer und Speichermenge pro Kader um **46,4 % (Feldspieler)** bzw. **59,1 % (Torhüter)**.
  * **Bundesliga-Gesamtspeicher (18 Clubs à 22 Spieler in RGBA-WebP bei ~30,1 KB/Frame):**
    * **4-Way Legacy:** `~54–67 GB`
    * **8-Way Full Octant:** `~108–135 GB` (vollständig auf einer handelsüblichen 500GB/1TB NVMe-SSD vorhaltbar).

---

## 4. Räumliche Vektorgeometrie & AI Camera Director

Alle räumlichen Transformationen, Perspektivwechsel und Kamerafahrten basieren auf geschlossener analytischer Vektorgeometrie in [`engine/pipeline/core/pitch.py`](../engine/pipeline/core/pitch.py), [`engine/pipeline/core/vector_math.py`](../engine/pipeline/core/vector_math.py) und [`engine/pipeline/core/event_ingest.py`](../engine/pipeline/core/event_ingest.py).

### 4.1 Planare 3D-Homographie & Chiralitäts-Invarianz ([`pitch.py`](../engine/pipeline/core/pitch.py))

Die Engine rechnet intern ausschließlich in **logischen FIFA-Standardmetern** ($105\text{ m} \times 68\text{ m}$, Ursprung $(0, 0)$ am Anstoßpunkt, $lx \in [-52.5, +52.5]$, $ly \in [-34.0, +34.0]$). Die Abbildung auf das `2560×1440` Stadion-Canvas erfolgt über eine **planare projektive Homographie** ($\mathbf{H} \in \mathbb{R}^{3\times 3}$), berechnet via `cv2.findHomography` aus vermessenen Stadion-Bodenankern ([`config/pitch_anchors.json`](../config/pitch_anchors.json): **16** Referenzpunkte in `front_view`, **14** in `side_view`; mittlerer Reprojektionsfehler $< 2.5\text{ px}$ bzw. $< 0.08\text{ m}$):

$$\begin{bmatrix} w \cdot x_{\text{px}} \\ w \cdot y_{\text{px}} \\ w \end{bmatrix} = \mathbf{H}_{\text{view}} \cdot \begin{bmatrix} lx_{\text{eff}} \\ ly_{\text{eff}} \\ 1 \end{bmatrix}$$

Für Angriffe auf das gegenüberliegende Tor (`goal_side = "away"`) bildet [`Pitch.logical_to_screen`](../engine/pipeline/core/pitch.py#L229-L236) (invers: [`Pitch.screen_to_logical`](../engine/pipeline/core/pitch.py#L238-L244)) die Spielfeldanker über eine exakte **2D-Punktspiegelung** $(lx_{\text{eff}}, ly_{\text{eff}}) = (-lx, -ly)$ ab. Im Gegensatz zu einer simplen Achsenspiegelung bleibt dadurch die **Händigkeit (Chiralität)** erhalten: Ein Angriff über den rechten Flügel bleibt aus Sicht des Angreifers über alle vier Perspektiven (`front_view` Home/Away, `side_view` Home/Away) konsistent der rechte Flügel.

---

### 4.2 Universal-Azimut-Quantisierung: 8-Oktanten-Mapping & 4-Way-Fallback ([`resolve_actor_view_from_vectors`](../engine/pipeline/core/vector_math.py#L45-L131))

Um für jeden Bewegungsschritt deterministisch den optimalen 3D-Kamerawinkel auszuwählen, projiziert [`resolve_actor_view_from_vectors`](../engine/pipeline/core/vector_math.py#L45-L131) den Bewegungsvektor des Spielers in das Bildschirm-Koordinatensystem der aktiven Broadcast-Kamera ($\mathbf{v} = (v_x, v_y)$, mit $+X$ nach rechts und $+Y$ im Bild nach unten, d. h. auf die Kamera zu):

1. **Stillstands-Guard (`stillstand_tolerance = 1e-3`):** Unterschreitet die Vektorlänge $\|\mathbf{v}\| = \sqrt{v_x^2 + v_y^2} < 10^{-3}$ (z. B. wartender Stürmer im `idle` oder gestellter Verteidiger), schaltet die Funktion automatisch auf den Blickrichtungsvektor $\mathbf{v}_{\text{look}} = \mathbf{P}_{\text{look\_at}} - \mathbf{P}_{\text{actor}}$ (typischerweise die aktuelle Ballposition) um; ist auch dieser degeneriert, greift der sichere Default `"CAM_front"`.
2. **Relativer Azimutwinkel & Zyklische Normalisierung:** Mit dem optischen Kamerawinkel $\theta_{\text{cam}} = -90^\circ$ (Kamera blickt vom unteren Bildrand in Richtung $-Y$ ins Spielfeld hinein) berechnet sich der relative Azimutwinkel $\theta_{\text{rel}}$ zu:
   $$\theta_{\text{abs}} = \operatorname{deg}\!\big(\operatorname{atan2}(v_y, v_x)\big), \qquad \theta_{\text{rel}} = \theta_{\text{abs}} - \theta_{\text{cam}}$$
   Anschließend wird $\theta_{\text{rel}}$ über `((theta_rel + 180.0) % 360.0) - 180.0` (mit Randkorrektur $-180^\circ \mapsto +180^\circ$) exakt auf das halboffene Intervall $(-180^\circ, +180^\circ]$ normiert.
3. **8-Oktanten-Mapping (`use_eight_way = True` via $45^\circ$-Sektoren / $\pm 22.5^\circ$):**
   $$\text{Camera}_{8}(\theta_{\text{rel}}) = \begin{cases} 
   \texttt{CAM\_back}, & -22.5^\circ \le \theta_{\text{rel}} \le +22.5^\circ \quad \text{(in die Tiefe vom Betrachter weg)} \\ 
   \texttt{CAM\_back\_right}, & +22.5^\circ < \theta_{\text{rel}} \le +67.5^\circ \quad \text{(diagonal nach rechts hinten)} \\ 
   \texttt{CAM\_side\_right}, & +67.5^\circ < \theta_{\text{rel}} \le +112.5^\circ \quad \text{(lateral nach rechts)} \\ 
   \texttt{CAM\_front\_right}, & +112.5^\circ < \theta_{\text{rel}} \le +157.5^\circ \quad \text{(diagonal nach rechts vorne)} \\ 
   \texttt{CAM\_front}, & \theta_{\text{rel}} > +157.5^\circ \;\lor\; \theta_{\text{rel}} \le -157.5^\circ \quad \text{(frontal auf die Kamera zu)} \\ 
   \texttt{CAM\_front\_left}, & -157.5^\circ < \theta_{\text{rel}} \le -112.5^\circ \quad \text{(diagonal nach links vorne)} \\ 
   \texttt{CAM\_side\_left}, & -112.5^\circ < \theta_{\text{rel}} \le -67.5^\circ \quad \text{(lateral nach links)} \\ 
   \texttt{CAM\_back\_left}, & -67.5^\circ < \theta_{\text{rel}} < -22.5^\circ \quad \text{(diagonal nach links hinten)} 
   \end{cases}$$
4. **Abwärtskompatibler 4-Quadranten-Fallback (`available_views`):**
   Liegen für einen Legacy-Spieler oder in einer Zwischenphase nur die 4 orthogonalen Kameras vor (`available_views={"CAM_front", "CAM_back", "CAM_side_left", "CAM_side_right"}`) oder ist `use_eight_way=False` gesetzt, greift die klassische $90^\circ$-Quadranten-Quantisierung (Grenzlinien bei $\pm 45^\circ, \pm 135^\circ$).
5. **Ring-Transformationen & Blickwinkel-Rotation:**
   [`rotate_cam_view`](../engine/pipeline/playbook_helpers.py) und [`transform_cam_between_views`](../engine/pipeline/core/pitch.py) operieren auf dem vollen 8-Kamera-Ring und unterstützen $45^\circ$- sowie $90^\circ$-Winkeldrehungen deterministisch und zyklisch.

---

### 4.3 Analytisches Lead-Passing ([`compute_lead_pass_target`](../engine/pipeline/core/vector_math.py#L135-L192))

Bei Steilpässen (`through_ball`), scharfen Querlegern (`square_pass`) und Rückpässen in den Rückraum (`cutback`) darf der Passempfänger nicht unnatürlich am Zielpunkt stehenbleiben und auf den Ball warten (`idle_dur > 0`). Stattdessen löst [`compute_lead_pass_target`](../engine/pipeline/core/vector_math.py#L135-L192) (eingebunden in [`open_play/passing.py`](../engine/pipeline/resolvers/open_play/passing.py#L157)) das kinematische Abfangproblem zwischen dem mit konstanter Sprintgeschwindigkeit $\mathbf{v}_{\text{rec}}$ (`195.0 px/s` im `fast_run`) durchstartenden Empfänger $\mathbf{P}_{\text{rec}}(t) = \mathbf{P}_{\text{rec},0} + \mathbf{v}_{\text{rec}} \cdot t$ und dem mit Geschwindigkeit $S_{\text{ball}}$ (`420.0 px/s`) gespielten Ball in **geschlossener Form**:

Mit dem initialen Differenzvektor $\Delta \mathbf{P}_0 = \mathbf{P}_{\text{rec},0} - \mathbf{P}_{\text{passer}}$ fordert die Bedingung $\|\Delta \mathbf{P}_0 + \mathbf{v}_{\text{rec}} \cdot t\|^2 = (S_{\text{ball}} \cdot t)^2$ die Lösung der quadratischen Gleichung:

$$A t^2 + B t + C = 0$$

wobei die Koeffizienten exakt gegeben sind durch:

$$A = \|\mathbf{v}_{\text{rec}}\|^2 - S_{\text{ball}}^2, \qquad B = 2\big(\Delta \mathbf{P}_0 \cdot \mathbf{v}_{\text{rec}}\big), \qquad C = \|\Delta \mathbf{P}_0\|^2$$

Für $D = B^2 - 4AC \ge 0$ wählt der Solver die kleinste echt positive Wurzel $t^* = \min\{t \in \{t_1, t_2\} \mid t > 10^{-4}\}$ (geclampt auf das physikalische Flugfenster $[t_{\min}, t_{\max}] = [0.25\text{ s}, 2.50\text{ s}]$) und bestimmt den exakten Vorhaltepunkt im Raum:

$$\mathbf{P}_{\text{target}} = \mathbf{P}_{\text{rec},0} + \mathbf{v}_{\text{rec}} \cdot t^*$$

Dadurch erreicht der Empfänger $\mathbf{P}_{\text{target}}$ in derselben Millisekunde wie der Ball mit **`idle_dur = 0.0`** — die Ballmitnahme oder der Direktabschluss erfolgt im vollen Lauf.

---

### 4.4 2.5D Z-Projektion & strikte Schatten-Entkopplung ([`project_3d_ball_to_canvas`](../engine/pipeline/core/vector_math.py#L196-L217))

Ein klassischer Architekturfehler einfacher 2D-Engines besteht darin, hohe Bälle allein über eine Verkleinerung der Bildschirm-Y-Koordinate darzustellen, wodurch die Tiefenskalierung den Ball am Scheitelpunkt plötzlich winzig skaliert (als läge er 40 Meter weiter hinten an der Bande).

[`project_3d_ball_to_canvas`](../engine/pipeline/core/vector_math.py#L196-L217) entkoppelt deshalb strikt die **optische Bildschirmhöhe** ($Y_{\text{screen}}$) von der **perspektivischen Rasen-Fußspur** ($Y_{\text{shadow}} \equiv \text{ground\_y}$):

$$Y_{\text{screen}}(t) = Y_{\text{pitch}}(t) - \max\big(0,\; Z(t)\big) \cdot \text{scale}_z, \qquad Y_{\text{shadow}}(t) = Y_{\text{pitch}}(t)$$

* **Perspektivische Tiefenskalierung:** Der FFmpeg-Größenausdruck [`build_scale_from_y_expr`](../engine/pipeline/timeline_to_composite.py#L317-L343) wertet ausschließlich `ground_y` ($Y_{\text{shadow}}$) aus. Ein `12 Meter` hoher Eckball am Elfmeterpunkt behält damit exakt die physikalische Perspektivgröße des Elfmeterpunkts.
* **Visuelle Tiefenwahrnehmung:** Gleichzeitig wandert der 3D-Ball-Sprite um $Z \cdot \text{scale}_z$ nach oben, während sein affin gestauchter Kontaktschatten (`shadow_squash = 0.38`) exakt auf $(X_{\text{pitch}}, Y_{\text{shadow}})$ über den Rasen gleitet und sich erst im Aufprallmoment ($Z = 0$) wieder mit dem Ball vereint.

---

### 4.5 AI Camera Director & Weighted Barycenter Smart-Framing ([`event_ingest.py`](../engine/pipeline/core/event_ingest.py) & [`vector_math.py`](../engine/pipeline/core/vector_math.py#L222-L347))

#### Räumlicher AI Camera Director (`POST /api/v1/ingest/match_event`)
Beim Live-Ingest externer Match-Events normalisiert [`normalize_event_coords`](../engine/pipeline/core/event_ingest.py#L112-L162) zunächst heterogene Provider-Formate (Opta `0..100` $\to$ FIFA-Meter, StatsBomb `120×80` Yards mit invertierter Y-Achse $\to$ FIFA-Meter, DFL `logical_meters` nativ). Sofern `camera_preference == "auto"` gesetzt ist, berechnet [`select_ai_camera_view`](../engine/pipeline/core/event_ingest.py#L221-L267) die euklidische Tordistanz $D_{\text{tor}}$ und den Schusswinkel $\alpha_{\text{tor}}$ zur Tormitte $(52.5, 0.0)$:

$$D_{\text{tor}} = \sqrt{(52.5 - lx)^2 + (-ly)^2}, \qquad \alpha_{\text{tor}} = \Big|\operatorname{deg}\!\big(\operatorname{atan2}(-ly,\; 52.5 - lx)\big)\Big|$$

* **`front_view` (Hintertor-/Strafraum-Totale):** Automatisch gewählt bei Elfmetern, zentralen Strafraumabschlüssen ($D_{\text{tor}} < 20.0\text{ m} \;\land\; \alpha_{\text{tor}} < 35.0^\circ$) sowie zentralen direkten Freistößen in Tornähe ($D_{\text{tor}} < 20.0\text{ m}$), da hier Torwart-Flugkurve und Schussplatzierung maximale Tiefenwirkung entfalten.
* **`side_view` (Broadcast-Haupttribünen-Kamera):** Automatisch gewählt bei Eckbällen, Flügelaktionen ($|ly| \ge 15.0\text{ m}$), Aufbauspiel/Kontern im Mittelfeld sowie Distanzschüssen ($D_{\text{tor}} \ge 25.0\text{ m}$). Fällt in `side_view` ein Tor (`outcome == "goal"`), veredelt der Ingest-Director das Playbook automatisch auf **`replay_view = "side_to_front_replay"`** (Hauptkamera live + anschließendes `0.72×` Slow-Motion-Replay aus der Hintertorkamera).

#### Weighted Barycenter Smart-Framing (`9:16` & `16:9` Zero-Black-Border Clamping)
Für vertikale Social-Media-Formate (`9:16` TikTok / Reels / Shorts) und dynamische Broadcast-Zooms berechnet [`compute_smart_camera_framing`](../engine/pipeline/core/vector_math.py#L222-L347) zu jedem Keyframe das gewichtete Baryzentrum der handlungsrelevanten Akteure:

$$\mathbf{C}_{\text{raw}} = \frac{0.50 \cdot \mathbf{P}_{\text{ball}} + 0.35 \cdot \mathbf{P}_{\text{shooter}} + 0.15 \cdot \mathbf{P}_{\text{gk}}}{w_{\text{ball}} + w_{\text{shooter}} + w_{\text{gk}}}$$

Ein zeitlicher Tiefpassfilter erster Ordnung ($\alpha = 0.35$) dämpft ruckartige Richtungswechsel bei harten Abprallern zu einer organischen Broadcast-Kameraschwenk-Kurve:

$$\mathbf{C}_t = \mathbf{C}_{t-1} + 0.35 \cdot \big(\mathbf{C}_{\text{raw}} - \mathbf{C}_{t-1}\big)$$

Das Crop-Rechteck $(W_{\text{crop}}, H_{\text{crop}})$ wird über die aktive Bounding-Box (`padding_px = 120.0`, `margin_multiplier = 1.15`) strikt auf das Ziel-Seitenverhältnis (`9:16` oder `16:9`) eingepasst und hart gegen die Ränder des `2560×1440` Master-Canvas geclampt:

$$c_x = \operatorname{clamp}\!\left(C_{t,x},\; \frac{W_{\text{crop}}}{2},\; W_{\text{canvas}} - \frac{W_{\text{crop}}}{2}\right), \qquad c_y = \operatorname{clamp}\!\left(C_{t,y},\; \frac{H_{\text{crop}}}{2},\; H_{\text{canvas}} - \frac{H_{\text{crop}}}{2}\right)$$

> [!IMPORTANT]
> **Zero-Black-Border Invariante:** Durch die Kopplung von maximaler Crop-Höhe ($H_{\text{crop}} \le H_{\text{canvas}}$) und Rand-Clamping ist mathematisch ausgeschlossen, dass die virtuelle Kamera jemals über das Stadion-Hintergrundbild hinausschwenkt und schwarze Ränder im Video erzeugt ([`test_smart_camera_framing_canvas_edge_clamping`](../tests/test_dfl_vector_director_and_framing.py)).

---

## 5. Deterministische Playbook-Resolver & Physik-Invarianten

Die Übersetzung deklarativer Spielzug-Beschreibungen in sekundengenaue Spieler-, Ball-, Kamera- und Audio-Spuren erfolgt über spezialisierte, zustandslose Resolver-Module in [`engine/pipeline/`](../engine/pipeline).

### 5.1 Deklarative Pydantic-Modelle & SSOT-Kopplung

[`engine/pipeline/playbook_models.py`](../engine/pipeline/playbook_models.py) definiert über Pydantic v2 Discriminated Unions (`AnyPlaybook` diskriminiert nach `playbook_type`: `open_play`, `corner`, `freekick`, `penalty`, `lineup`, `goal_celebration`) den strikten Eingabevertrag. Die Resolver kombinieren dieses Playbook mit den physikalischen SSOT-Tabellen ([`ball_and_shots.json`](../config/engine/ball_and_shots.json) für Flugzeiten, Ballgeschwindigkeiten und Parabelscheitelpunkte sowie [`action_library.json`](../config/engine/action_library.json) für exakte `contact_frame`-Offsets) und erzeugen einen 100 % reproduzierbaren `timeline.json`-Output.

### 5.2 Mehrstufige Spielzug- & Torwart-Choreographien

* **Short Corner 2-Anker-Kette & `t_second_delivery` Sync-Gate ([`corner_timeline.py`](../engine/pipeline/resolvers/corner_timeline.py)):**
  * Kurze Eckbälle nutzen eine zweistufige räumliche Ankerkette: Der Eckballschütze spielt flach auf `short_anchor_x/y`, woraufhin der Empfänger eine von drei taktischen Varianten Richtung `corner_anchor_target` ausführt:
    1. `short_cross`: Direkte Halbfeldflanke aus der Bewegung (nahtloser `HUB_RUN`-Einstieg bei `start_frame = 11/16` ohne Stand-Stopp).
    2. `short_cut_inside`: Zwei-Segment-Dribbling in den Strafraum (überbrückt durch `turn_to_run`) mit scharfem Torschuss aufs lange Eck (`CAM_front`-Orientierung beim Zug nach innen).
    3. `short_edge_layoff`: Rückpass an die 16er-Kante für einen einlaufenden Distanzschützen.
  * **Globales Synchronisations-Gate `t_second_delivery`:** Damit die Kopfballabnehmer im Strafraum bei einer kurzen Ecke nicht schon während des ersten Kurzpasses ins Abseits/Fünfmeterraum-Leere laufen, halten alle Box-Angreifer im `idle` außerhalb der Gefahrenzone und starten ihren explosiven Einlauf erst synchronisiert auf `t_second_delivery` (ebenso verzögert der Torwart seine Flankenreaktion `t_cross_kick = t_second_delivery`).
* **Indirekte Freistöße, FIFA-Mauer & Panenka ([`freekick_timeline.py`](../engine/pipeline/resolvers/freekick_timeline.py), [`penalty_timeline.py`](../engine/pipeline/resolvers/penalty_timeline.py)):**
  * Indirekte Freistoß-Ablagen (`layoff`) verzögern den Hauptschuss exakt auf `t_kick = t_layoff + 0.55 s` und rückwärts-berechnen den Anlauf des Schützen so, dass dessen `contact_frame` (z. B. Frame `15` bei `powershot_r`) exakt am rollenden Ablagepunkt einrastet.
  * Dynamische `1`- bis `5`-Mann-Freistoßmauern positionieren sich automatisch im regulären **FIFA-Abstand von `9.15 m`**, synchronisieren ihren `wall_jump` auf den Überflugzeitpunkt `t_wall` und frieren vor wie nach dem Sprung sauber ein.
  * Der **Panenka-Elfmeter** modelliert eine gedrosselte Parabel (`1.12 s` Flugzeit, `2.05 m` Scheitelhöhe) in die Tormitte, während der getäuschte Keeper frühzeitig in eine Ecke abtaucht.
* **Sweeper-Keeper (`rush_out`) & Flanken-Strafraumbeherrschung (`claim_cross`) ([`gk_resolver.py`](../engine/pipeline/resolvers/gk_resolver.py)):**
  * **`rush_out` (1-gegen-1 Winkelverkürzung):** Bricht ein Stürmer im Open Play frei durch, sprintet der Torwart via `fast_run` antizipativ um **45 % der Distanz** aus seinem Tor heraus, verkürzt den Schusswinkel und wirft sich in den flachen Block (`gk_block_short_l/r`), woraufhin er exakt auf `(rush_end_x, rush_end_y)` einfriert.
  * **`claim_cross` (Sicherer Fang vs. „Fliegenfänger“):** Bei hohen Flanken teilt der Keeper seine Aktion in `65 %` Herauslaufen (`fast_run`) und `35 %` Hochsprung (ab `start_frame = 16`, um die Stand-Hocke zu überspringen). Bei `outcome = "gk_catch"` pflückt er die Flanke am höchsten Punkt mit `gk_jump_catch_l/r` herunter (Freeze bei `frame_end = 98`). Bei `outcome = "goal"` simuliert der Resolver realistisches **Unterlaufen der Flanke („Fliegenfänger“)**: Der Keeper verkürzt seinen Laufweg auf `60–65 %` der Distanz, greift mit der ballfreien Animation `gk_jump_short_l/r` (`16..83`) ins Leere und landet geschlagen auf dem Rasen (`dynamisches frame_end`), während der Stürmer dahinter einköpft.
* **4-Phasen-Tornetz-Physik, Abpraller (`rebound`), Abfälschungen (`deflected`) & Grätschen ([`shot_resolver.py`](../engine/pipeline/resolvers/shot_resolver.py), [`open_play_steps.py`](../engine/pipeline/resolvers/open_play_steps.py)):**
  * Nach Überschreiten der Torlinie durchläuft der Ball eine vierstufige Physik (`0.16 s` elastische Netzdämpfung + `net_wobble`-Overlay, nichtlinearer Gravitationsfall $p_f^{1.8}$, gedämpfter Doppel-Bodenkontakt und quadratisches Ausrollen im Torraum).
  * Abgeblockte Schüsse (`block_out_of_bounds`) verzweigen physikalisch korrekt in `neben_tor` (Toraus), `ueber_tor` (Ball wechselt beim Überqueren der Latte den Z-Layer hinter das Tor) oder `ins_feld` (ballistische Bogenlampe mit $g_{\text{eff}} = 820\text{ px/s}^2$ für Nachschuss-/Tap-In-Szenen).
  * Abgefälschte Schüsse (`deflected`) knicken die Balltrajektorie bei `t_kick + 0.18 s` am Fuß des Verteidigers ab, während der Torwart auf dem falschen Fuß erwischt wird. Zweikampf-Grätschen synchronisieren `slide_tackle` (`1..54`, Kontakt bei Frame `18`) mit `get_tackled` (`1..49`), wobei der Gefoulte wahlweise via `ground_freeze` (`freeze_frame = 49`) liegenbleibt oder über Hub-Bridges wieder aufsteht.

---

### 5.3 Modulares Deadball-System & 3-Act Cross-View-SSOT

Der `open_play`-Sequencer löst Deadballs modular über [`open_play_steps.py`](../engine/pipeline/resolvers/open_play_steps.py), [`deadball_wall.py`](../engine/pipeline/resolvers/deadball_wall.py), [`attack_support.py`](../engine/pipeline/resolvers/attack_support.py) und [`defense_behavior.py`](../engine/pipeline/resolvers/defense_behavior.py) auf. Freistöße und Ecken verwenden einen gemeinsamen Anlaufplan (`frame 5 → 23`, `1.8 m`), eine 9,15-m-Mauer mit Abstands-/Sprungschutz, Restverteidigung und Support-Bots sowie Inline-GK-Outcomes.

StatsBomb 360 wird über [`statsbomb_connector.py`](../engine/pipeline/core/statsbomb_connector.py) und [`freeze_frame_resolver.py`](../engine/pipeline/resolvers/freeze_frame_resolver.py) eingebunden: Hungarian Matching, `v ≤ 9.5 m/s`, Zero Pop-In und DFL-TV-Parität „Weg A“.

Broadcast-Szenen verwenden [`goal_review_replay.py`](../engine/pipeline/core/goal_review_replay.py), [`celebration_closeup.py`](../engine/pipeline/core/celebration_closeup.py) und [`broadcast_camera.py`](../engine/pipeline/broadcast_camera.py): Act 1 endet bei `t_goal + 1.40 s`, Act 2 rendert das Close-Up für `2.00 s` nur bei echtem Tor, Act 3 nutzt Goal-Review-Slow-Mo `0.55×`, Push-in `1.15×` und `fadewhite`. `_sync_passive_entities_cross_view` erhält Verteidiger, Support- und Ambient-Entities über die Views. Loop-Grenzen bleiben in [`action_playback.json`](../config/engine/action_playback.json) SSOT.

### 5.4 Harte Physik-Invarianten: Die „Keeper Freeze Rule“ & Action-Hub State Machine

Zwei systemweite Invarianten garantieren, dass in keiner Kameraeinstellung und bei keinem Spielausgang visuelle Glitches auftreten:

> [!IMPORTANT]
> **Invariante 1 — Die „Keeper Freeze Rule“ (`0.0 px` Post-Landing Drift):**  
> In sämtlichen Resolvern ([`gk_resolver.py`](../engine/pipeline/resolvers/gk_resolver.py), [`shot_helpers.py`](../engine/pipeline/resolvers/shot_helpers.py), [`corner_timeline.py`](../engine/pipeline/resolvers/corner_timeline.py), [`freekick_timeline.py`](../engine/pipeline/resolvers/freekick_timeline.py), [`penalty_timeline.py`](../engine/pipeline/resolvers/penalty_timeline.py)) muss der Torwart am Ende seiner Parade oder Folgeaktion (`roll_to_sit_left/right`) **zwingend exakt im letzten Frame der jeweiligen Animation einfrieren**. Dieser End-Frame wird dynamisch über `frame_end` aus der jeweiligen Action-JSON und [`action_playback.json`](../config/engine/action_playback.json) geladen und als statisches Single-Frame-Segment (`freeze: True`, `start_frame: dynamic_end_frame`, `freeze_frame: dynamic_end_frame`) emittiert. Während des gesamten Freeze-Intervalls bleiben die Routen-Koordinaten $(x, y)$ mit **$\Delta x = 0.0\text{ px}$ und $\Delta y = 0.0\text{ px}$** exakt auf dem Landepunkt eingefroren. Ein Zurückspringen in `gk_idle` oder nachträgliches Gleiten über den Rasen ist durch dedizierte Regressions-Tests in allen Perspektiven verboten.

#### Invariante 2 — Dauer-invariantes Action-Hub Bridge Carving ([`action_hubs.py`](../engine/pipeline/core/action_hubs.py))
Treffen in einer Aktionskette eines Spielers zwei unterschiedliche Haltungs-Hubs aufeinander (z. B. `HUB_IDLE -> HUB_RUN` beim Antritt oder `GROUND_FIELD -> HUB_RUN` nach einer Grätsche), fügt [`insert_hub_bridges_into_actions`](../engine/pipeline/core/action_hubs.py#L116-L216) vollautomatisch einen der **6 `bind_*`-Brückenclips** ein:

```mermaid
stateDiagram-v2
    direction LR
    HUB_IDLE --> HUB_RUN : bind_idle_to_run (8f / 0.267s)
    HUB_RUN --> HUB_IDLE : bind_run_to_idle (8f / 0.267s)
    GROUND_FIELD --> HUB_RUN : bind_ground_to_run (12f / 0.400s)
    GROUND_FIELD --> HUB_IDLE : bind_ground_to_idle (12f / 0.400s)
    HUB_GK --> HUB_GK_BALL : bind_gk_idle_to_ball (8f / 0.267s)
    HUB_GK_BALL --> HUB_GK : bind_gk_ball_to_idle (8f / 0.267s)
```

**Entscheidender Algorithmus-Kniff (Duration Carving):** Würde die Engine diese `0.267 s` einfach *additiv* einfügen, würden sich alle nachfolgenden Schuss- und Passkontakte nach hinten verschieben und Ball sowie Fuß liefen auseinander. Stattdessen **schneidet („carves“)** der Algorithmus die Brückendauer (unter Wahrung einer Restdauer `min_rem = 0.15 s`) ausschließlich aus benachbarten elastischen Lokomotions-/Warte-Segmenten (`FLEXIBLE_CARVE_ACTIONS = {"idle", "disappointed", "fast_run", "gk_idle", "gk_idle_ball"}`) heraus. Kritische Ereigniszeitpunkte (`t_kick`, `t_contact`, `t_goal`) verschieben sich dadurch um exakt **`0.000 s`**, und ein expliziter **Freeze Guard** ([`action_hubs.py`](../engine/pipeline/core/action_hubs.py#L140-L152)) schützt jedes `freeze=True`-Segment vor ungewollten Übergängen.

---

## 6. Compositing-Engine, Audio-Ducking & Director Panel UI

### 6.1 Timeline Layer Resolver & Headless FFmpeg Worker

Die Transformation von `timeline.json` in das fertige Broadcast-MP4 erfolgt zweistufig über [`timeline_to_composite.py`](../engine/pipeline/timeline_to_composite.py) (Erzeugung des deklarativen [`composite_job.json`](./composite_contract_v1.md)) und den Subprozess-Worker [`engine/worker_composite_layers.py`](../engine/worker_composite_layers.py):

1. **Dynamisches Painter's Z-Sorting & Y-Crossing Layer-Splitting ([`timeline_to_composite.py`](../engine/pipeline/timeline_to_composite.py#L223-L314)):**
   * In einer 2.5D-Perspektive entscheidet die Rasen-Fußspur `ground_y` darüber, welcher Spieler näher an der Kamera steht und einen dahinter laufenden Spieler verdecken muss.
   * Kreuzen sich in `side_view` die Laufwege zweier Spieler im Nahbereich (`|dx| < 140 px`), wechselt das Vorzeichen von $\Delta\text{ground\_y}(t) = \text{gy}_A(t) - \text{gy}_B(t)$ mitten im Lauf. [`_resolve_dynamic_side_view_player_z_sorting`](../engine/pipeline/timeline_to_composite.py#L223-L314) detektiert diese Vorzeichenwechsel (`d_gy0 * d_gy1 < 0`) iterativ in bis zu 6 Verfeinerungspässen, berechnet analytisch den exakten Überholzeitpunkt $t_{\text{cross}}$ und schneidet das Segment dort frame-nahtlos in zwei Layer mit neu sortiertem `z`-Index auf.
2. **Single-Decode Affine Kontaktschatten (`split=2`, `shadow_squash`):**
   * Anstatt in Blender vorberechnete Schatten fest ins Spieler-Sprite einzubacken, erzeugt [`worker_composite_layers.py`](../engine/worker_composite_layers.py) den Schatten aus derselben dekodierten Sprite-Spur mit `split=2`. Eine Ausgabe bleibt beim Spieler, die zweite wird per `colorchannelmixer` und vertikalem `scale` mit `shadow_squash` gestaucht und auf `ground_y` gesetzt. Die frühere separate Schatten-Eingangsvariante ist abgelöst.
3. **Balancierte Binäre Expression-Trees in $O(\log N)$ ([`ffmpeg_expr.py`](../engine/ffmpeg_expr.py)):**
   * FFmpegs interner Ausdrucks-Parser (`libavutil/eval.c`) bricht bei tief verschachtelten `if(lt(t,...))`-Ketten ab ~50–80 Keyframes mit einem rekursiven Parser-Stack-Overflow ab.
   * [`ffmpeg_expr.py`](../engine/ffmpeg_expr.py#L14-L108) formuliert sämtliche $(x(t), y(t), \text{scale}(t))$-Pfade als **kommafreie Summe von Heaviside-`sgn()`-Stufenfunktionen** und faltet diese rekursiv mittels [`balanced_join`](../engine/ffmpeg_expr.py#L14-L30) in einen **balancierten Binärbaum**:
     $$((E_0 + E_1) + (E_2 + E_3)) + ((E_4 + E_5) + (E_6 + E_7))$$
     Bei $N = 256$ Bewegungssegmenten sinkt die AST-Rekursionstiefe von $256$ auf exakt $\lceil \log_2(256) \rceil = 8$. Zusätzlich schreibt der Worker den gesamten Filtergraphen in eine `.filter_script.txt`-Datei und übergibt sie via `-/filter_complex` (Umgehung des `32.767`-Zeichen-Limits von Windows `CreateProcess`).
4. **Hardware- & Multi-Core-Encoder-Kaskade ([`get_optimal_encoder_args`](../engine/worker_composite_layers.py#L46-L97)):**
   * Beim Start prüft ein ultraleichter `lavfi`-Probe-Check (`64×64`, 1 Frame) vollautomatisch die verfügbaren H.264-Hardware-Encoder der Host-Maschine und wählt kaskadierend:
     1. **`h264_nvenc`** (`-preset p4 -cq 20`, NVIDIA NVENC Media-Engine, z. B. auf Cloud-/Shadow-PC-Workstations)
     2. **`h264_qsv`** (`-preset veryfast -global_quality 20`, Intel QuickSync)
     3. **`libx264`** (`-threads 0 -preset veryfast -crf 19`, maximale Multi-Core-CPU-Parallelisierung als universeller Fallback)
5. **Stadium Master Plate Caching & 3D Stands ([`get_or_build_stadium_master_plate`](../engine/worker_composite_layers.py#L304-L360)):**
   * Zur Vermeidung redundanter Disk-I/O und Filterketten-Tiefe kompiliert der Worker sämtliche statischen Stadion-Hintergrundebenen einmalig in Zielauflösung ($W \times H$) zu einer persistenten **Stadion-Master-Plate**:
     * **3D-Tribünen-Stack ([`blender/field.blend`](../blender/field.blend)):** Bei Vorhandensein von `stadium_layers/tribune_base.png` wird die dreidimensionale Tribüne über `tribune_mask_primary.png` und `tribune_mask_secondary.png` vollautomatisch in den Vereinsfarben des Heimteams eingefärbt und als `cache/stadium_plates/<view_id>_<club>_<w>x<h>_<hash>.png` gecacht.
     * **Legacy-Stack:** Ohne separate Tribünen-Layer cacht der Worker die Hintergrunddateien unter `cache/stadium_plates/<view_id>_<w>x<h>_<hash>.png`.
     * **Robuster Fallback:** Bei animierten Videoloops (`.mp4`) oder Cache-Misses fällt der Worker verzögerungsfrei auf den Standard-Mehrschicht-Filtergraphen zurück.
   * Im Filtergraphen genügt dadurch ein einziger Bild-Input mit `[0:v]copy[main]`, was das Layer-Compositing weiter beschleunigt.

---

### 6.2 Event-gesteuerte Audio- & D2-Voiceover-Engine ([`audio_sfx.py`](../engine/pipeline/core/audio_sfx.py))

Ton und Kommentar werden niemals statisch unterlegt, sondern deterministisch aus den exakten Kontakt-Zeitstempeln der Timeline synthetisiert ([`config/engine/audio_sfx.json`](../config/engine/audio_sfx.json)):

* **Millisekundengenaue 44.1 kHz PCM-Stadion-SFX:** Verifiziert sind **11** Cues in `config/engine/audio_sfx.json` und **16** `.wav`-Dateien in `assets/sfx/`; Ereignisse werden anhand der `contact_frame`-Metadaten (z. B. Frame `15` bei `powershot`, Frame `34` bei `gk_jump_catch`) im FFmpeg-Audio-Graph auf `t_kick`, `t_contact` und `t_goal` gemischt.
* **Kontextsensitive D2-Voiceover-Engine & 3-Tier TTS-Kaskade:** [`generate_commentary_script`](../engine/pipeline/core/audio_sfx.py#L197-L315) generiert aus Schütze, Verein, Schusstyp (`panenka`, `chip_shot`, `short_corner`, `through_ball`) und Ausgang authentischen deutschen Sportkommentar. Die Sprachsynthese nutzt einen inhaltsadressierten **SHA-256-Disk-Cache** (`hashlib.sha256[:16]`) über eine dreistufige Fallback-Kaskade:
  1. **Tier 1 (Broadcast Cloud):** ElevenLabs `eleven_multilingual_v2` Neural TTS API.
  2. **Tier 2 (Offline OS Native):** Lokale Windows SAPI5 Sprachsynthese (`pyttsx3`).
  3. **Tier 3 (Zero-Dependency Fallback):** Rein mathematischer Klatt-Formant-DSP-Synthesizer in Python (garantiert 100 % Offline-/CI-Lauffähigkeit ohne API-Keys).
* **Automatisches Ambient-Crowd-Ducking (`-8.0 dB`):** Sobald eine Kommentarspur aktiv ist, berechnet [`build_ffmpeg_audio_filtergraph`](../engine/pipeline/core/audio_sfx.py#L510-L635) eine weiche Gain-Hüllkurve (`150 ms` Attack, `400 ms` Release), welche die Stadion-Hintergrundkulisse (`stadium_ambience`, Basis-Gain `ambient_vol = 0.22`) während des gesprochenen Kommentars präzise um **`-8.0 dB` (Faktor `0.398`)** absenkt und das gemischte Audio im zweiten Schritt verlustfrei per `-c:v copy` in den Videostream muxt.

---

### 6.3 Studio Director Panel UI & Async REST API ([`api/main.py`](../api/main.py) & [`api/index.html`](../api/index.html))

Das browserbasierte **OverTurbo Director Panel** (`FastAPI` + Vanilla-JS Canvas Studio ohne schweren Frontend-Build-Overhead) vereint taktische Regie, Asset-Verwaltung und Broadcast-Automation:

* **Interaktives 2D-Taktikbrett mit Live-Homographie-Reprojektion:** Alle Spieler- und Ballanker auf dem Stadion-Canvas sind frei per Drag-and-Drop verschiebbar. Wechselt der Regisseur die Perspektive zwischen `front_view` und `side_view` (oder `home` $\leftrightarrow$ `away`), reprojiziert `reprojectPlaybookUI` sämtliche Screen-Koordinaten über `GET /api/v1/views/{view_id}/anchors?goal_side={goal_side}`.
* **Reaktive Kaskaden-Logik (`OPEN_PLAY_CASCADE_RULES`):** Ungültige Fußball-Zustandskombinationen sind bereits auf UI-Ebene ausgeschlossen — ändert man beispielsweise eine Grätsche auf „Balleroberung“ oder ein Dribbling auf „Abspiel“, filtern sich Folgeaktionen und beteiligte Akteure kaskadierend in Echtzeit.
* **Multi-Angle Broadcast Cuts (`side_to_front_replay` & `front_to_side_celeb`):** [`api/main.py`](../api/main.py#L575-L785) orchestriert vollautomatisch mehrteilige TV-Sequenzen inklusive `0.2 s` White-Flash-Broadcast-Stinger (`xfade=transition=fadewhite`), `0.72×` Zeitlupen-Wiederholung aus der Hintertorkamera, dynamischem Live-Scorebug (inklusive automatischer Tor-Hochzählung im Treffermoment) und animierten TV-Bauchbinden (Lower Thirds) sowie der `2.50×` Hero-Startaufstellungs-Sequenz (`lineup`).
* **Pre-Render Audit Traffic Light & Concurrency-Safe Delta Batch Worker:**
  * Über `GET /api/v1/action_library/audit` prüft eine visuelle Ampel im UI vor jedem Render in Millisekunden den exakten Frame- und Metadaten-Status einzelner Spieler oder ganzer 22er-Vereinskader (`ready` / Grün, `stale` / Gelb, `missing` / Rot).
  * `POST /api/v1/prerender` (`delta: true`) übergibt fehlende oder veraltete Actions an einen persistenten `SQLiteJobStore`-Hintergrund-Worker, wobei der [`ActionLockManager`](../api/main.py#L121-L140) über granulare `asyncio.Lock()`-Instanzen pro `{player_id}_{action_id}` Race-Conditions bei parallelen Aufträgen zuverlässig verhindert.

---

## 7. Kompaktes „Developer Q&A Cheat-Sheet“ für Fachgespräche

Die folgenden fünf Antworten sind präzise für CTO-Pitches, technische Due-Diligence-Gespräche und Diskussionen mit erfahrenen Senior-Entwicklern formuliert (jeweils 3 Sätze auf den Punkt):

### Frage 1: *„Warum ladet ihr die Charaktere zur Laufzeit nicht einfach direkt aus der `.blend`-Datei oder rendert das Spiel live in Three.js / WebGL?“*
> **Antwort:** Eine `.blend`-Produktionsdatei mit Auto-Rig-Pro-IK-Constraints, 26 modularen 3D-Haar-Geometrien und prozeduralen Blender-Node-Graphen wie `HRN_Master_MASK` ist ein schwergewichtiges DCC-Authoring-Format, das für einen einzigen 300-Frame-Clip mit 11 Spielern mehrere Minuten teurer GPU-Rechenzeit benötigen würde und sich nicht verlustfrei nach WebGL/glTF exportieren lässt. Wir entkoppeln daher nach dem Vorbild hochskalierender 2.5D-Engines (*Factorio*, *Hades*) das teure **Ahead-of-Time (AOT) 3D Asset Baking** (beschleunigt durch **Single-Session Player Batching** im RAM) komplett von der Laufzeit-Komposition (**„Render Once, Reference Forever“**). Dadurch sinkt unsere 3D-GPU-Last bei der Video-Generierung auf exakt **0 %**, und wir rendern sendefertige Broadcast-Clips deterministisch in wenigen Sekunden auf günstigen Standard-CPUs.

### Frage 2: *„Explodiert bei vorgerenderten Einzelbild-Sequenzen über mehrere Kamerawinkel nicht sofort der Speicherbedarf, sobald ihr eine komplette Liga mit 18 Vereinen abbildet?“*
> **Antwort:** Nein, weil wir eine klare Rollen-Partitionierung im SSOT-Katalog und eine native **RGBA-WebP-Pipeline** (`quality=90`, `method=4`) kombinieren. Die historischen Zahlen **`~54–67 GB`** für 4 Kameras bzw. **`~108–135 GB`** für 8 Kameras stammen aus einer älteren 57-Action-Basisrechnung und sind nicht als aktueller lokaler Vollkatalog zu lesen.

### Frage 3: *„Wie verhindert ihr in einer 2.5D-Sprite-Engine typische Artefakte wie ‚Moonwalking‘, harte Animations-Sprünge oder falsche Spieler-Verdeckungen im Zweikampf?“*
> **Antwort:** Erstens backt unsere Blender-`ActionFactory` den aktuellen SSOT-Action-Katalog mit Euler-Discontinuity-Filterung, **4-Frame Cosine-Pose-Blending** und vermessenen 2D-Knochenankern über das **8-Kamera-Ring-Layout**. Zweitens schneidet die **Action-Hub State Machine** Brückenclips dauer-invariant aus elastischen Segmenten heraus, während Torhüter dynamisch über den jeweiligen `frame_end` einfrieren. Drittens löst der Compositor Überholmanöver durch Y-Crossing-Splitting und nutzt keine hartcodierten alten Frame-Grenzen mehr (stattdessen dynamisches `frame_end`).

### Frage 4: *„Wie kann ein 2D-Layer-Compositor echte dreidimensionale Ballphysik wie hohe Flanken, Panenka-Heber oder Tornetz-Abpraller perspektivisch fehlerfrei darstellen?“*
> **Antwort:** Wir projizieren das 105×68m-Spielfeld über eine kalibrierte **planare 3D-Homographie** (`< 2.5 px` Reprojektionsfehler) und trennen optische Bildschirmhöhe von der physikalischen Bodenprojektion. Ball-Skalierung und der **Single-Decode-Kontaktschatten** (`split=2`, `shadow_squash = 0.38`) referenzieren ausschließlich `ground_y`. Die Trajektorien-Ausdrücke werden in [`engine/ffmpeg_expr.py`](../engine/ffmpeg_expr.py) als balancierte binäre Expression-Trees kompiliert.

### Frage 5: *„Wie bindet ihr externe Live-Spieldaten an und wie stellt ihr sicher, dass Änderungen an Physik oder Shadern im Live-Betrieb nichts zerbrechen?“*
> **Antwort:** Unser Endpunkt `POST /api/v1/ingest/match_event` normalisiert Live-Tracking- und Event-Feeds von **DFL (`logical_meters`), Opta und StatsBomb** direkt auf unser FIFA-Koordinatensystem, wobei der **AI Camera Director** anhand von Tordistanz und Schusswinkel vollautomatisch zwischen `front_view`, `side_view` und Multi-Angle-Slow-Motion-Replays sowie **Weighted Barycenter Smart-Framing** (`9:16` ohne schwarze Ränder) entscheidet. Zur Laufzeit schützt ein strikter **Read-Only Asset Guard** (`ActionAssetMissingError`) die Video-Worker hermetisch vor ungeplanten Blender-Aufrufen, während portable **Content-Addressable `face_sha256`-Hashes** Cache-Invalidierungen auf Cloud-Workstations absichern. Abgesichert wird die gesamte Pipeline durch einen frischen `pytest`-Lauf und den dokumentierten Snapshot in [`docs/ai_tech_briefing.md`](./ai_tech_briefing.md), ergänzt um die Shader-/Kit-Suite [`test_face_mask_shader.py`](../tests/test_face_mask_shader.py).

---

## 8. Historische Render-Baseline & B2B-Auslieferungswege

### 8.1 Historische Render-Zeit-Baseline (2026-11-17)

Vor dem `split=2`-Compositor und dem NVENC-Re-Benchmark lagen die gemessenen Phasen bei Ingest & Playbook bei **~10–15 ms**, Timeline-Compiler bei **~1.200–1.400 ms**, Job-Serialisierung bei **~500–800 ms** und FFmpeg Composite bei **~24–30 s** mit `libx264` auf `1440×2560`, 68 Layern. Diese Werte sind historische Baselines. Eine frische Messung wird ohne Render-Benchmark im normal exportierten Architektur-Briefing aktualisiert; der Benchmark-Workflow steht in `tools/export_arch_briefing.py --with-render-bench` bereit.

### 8.2 Drei B2B-Auslieferungswege

1. **Render-Once MP4 Hub + Webhook:** Hooks `creator_brand_tag`, `badge_mode="stylized"`, `ACTION_LOCK_MANAGER` und `SQLiteJobStore`; einsatzbereit, typische Laufzeit **~30–45 s**.
2. **Client-Side HTML5/Canvas-Player:** Konzept; `timeline.json` etwa **~50–120 KB**, gecachte WebP-Sprites, potenziell **~1–2 s** im Browser, geschätzt **~3–5 Tage** Aufwand.
3. **Docker On-Premise / Customer Cloud:** Dockerfile-Setup geschätzt **~1–2 Tage**, typische Server-Laufzeit **~25–30 s**.
