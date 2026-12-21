# OVERTURBO — RULES: Architecture & Truth Model v3

> **Zweck:** Definiert verbindlich, **wo welche Wahrheit lebt**, um doppelte Wahrheiten, stille Drift und Flickwerk im Render-Worker auszuschließen.
> **Stand:** Lokaler Branch `refactor/open-play-phase2` (`9c01e8b`), Dezember 2026. Die Colab-Factory zieht derzeit `origin/feat/stylized-appearance` und sollte bei Gelegenheit abgeglichen werden. Ist-Zustand & Code-Snapshot: [`./ai_tech_briefing.md`](./ai_tech_briefing.md)

---

## 1. Kernprinzipien

### 1.1 Die 3-Sphären-Architektur (Strict MVC)
- **`api/` (Controller):** Nimmt REST-Jobs an (`api/main.py`), validiert Payloads strikt via Pydantic (`engine/pipeline/playbook_models.py`), verwaltet Locks/Queue (`SQLiteJobStore`, `ActionLockManager`) und streamt Statusmeldungen. Keine Render-Logik oder hartcodierte Pixel-Anker.
- **`engine/pipeline/` (Brain / Model):** Reine Python-Logik, Vektorgeometrie, Physik und JSON-Parsing. Hier entsteht die frame-genaue `timeline.json`. **Kein `bpy` (Blender) und keine FFmpeg-Subprozesse** in den Resolvern.
- **`engine/worker_composite_layers.py` (Muscle / View):** Führt den fertig aufgelösten `composite.json`-Job per FFmpeg aus (`docs/composite_contract_v1.md`). Keine Playbook-Logik, keine Ausnahme-Entscheidungen im Worker.
- **Offline 3D Factory (`engine/blender_core/`, `engine/commands/`, `overturbo_factory.ipynb`):** Läuft strikt getrennt vom Runtime-Video-Compositing; produziert ausschließlich vorgerenderte RGBA-WebP-Sprites (Fallback PNG) und vermessene Action-Anker.

### 1.2 Logical Pitch in FIFA-Metern (Zielzustand Welt-Trajektorien)
- Das kanonische Spielfeld umfasst **`105 m × 68 m`** mit Ursprung `(0, 0)` am Anstoßpunkt:
  - `lx ∈ [-52.5, +52.5]` (`-52.5` = `home`-Torlinie; `+52.5` = `away`-Torlinie im `side_view`)
  - `ly ∈ [-34.0, +34.0]` (Seitenlinien)
  - In `front_view` (`home` und `away`) liegt das anvisierte Tor im logischen Raum immer bei `lx = -52.5`; nur in `side_view:away` wird `lx = +52.5` angegriffen.
- Es werden **keine** absoluten Screen-Pixel (z. B. `x: 740.0`) manuell in Playbooks oder Szenarien fest verdrahtet.
- Die Projektion zwischen Weltmetern und `2560×1440`-Canvas erfolgt über `engine/pipeline/core/pitch.py` (`logical_to_screen` / `screen_to_logical` / `project_world_to_screen`).
- Verifizierte Live-Metriken: `config/pitch_anchors.json` hat 16 `front_view`- und 14 `side_view`-Anker; `config/actions/` enthält 66 aktive und 72 rekursive JSONs.
- **Offener Migrationsstand:** Deadball-Mauer, 9,15-m-Schutz und Cross-View-Sync arbeiten bereits in Weltmetern; verbliebene Pixel-Kopplungen (z. B. `resolve_pos_to_screen`, Pixel-Flugzeit `dist_px / 650.0`, `ambient_actors.py`, Tiefenschwellen in `timeline_to_composite.py`) sind in `docs/ai_tech_briefing.md` (Kap. 4.3) als Migrationskandidaten dokumentiert.

### 1.3 Striktes SSOT-Verhalten & Read-Only Asset Guard
- Alle Action-Anker (`anchors_by_view`, `start_anchor`, `contact_anchor`, `end_anchor`) sowie `timing.frame_start`, `timing.frame_end`, `contact_frame` und Runup-Parameter stammen aus `config/actions/<kategorie>/<action_id>.json`.
- Fehlt ein Pflicht-Anker, wird **kein** geratener Fallback-Wert eingesetzt, sondern ein expliziter Fehler (`[SSOT_ERROR]` / `ValueError`) geworfen.
- Fehlt ein benötigtes Sprite-Verzeichnis oder enthält es keine validen Frames (RIFF/WEBP bzw. PNG), wirft der **Read-Only Asset Guard** sofort `ActionAssetMissingError` — der API-/Video-Worker darf niemals still Blender nachstarten.

### 1.4 Export- & Loop-Konsistenz (`N` vs. `N-1`)
- Solange `render_frames.py` und seine Aufrufer nicht zentral aus `config/engine/action_playback.json` lesen, werden **`N`- und `(N-1)`-Exporte nicht gemischt**.
- Loop-Korrekturen (`fast_run`, `idle`, `jockey_defend`, ggf. `jog`) erfolgen über `config/engine/action_playback.json` (Intro/Loop/Outro bzw. Ping-Pong) und Hardlink-Remap im Compositor — ein aktives `drop_duplicate_last: true` darf niemals still einen echten End-Frame aus einem bereits verkürzten `(N-1)`-Export entfernen.

### 1.5 No Automatic Heavy Renders & Asset-Hygiene
- **Keine eigenständigen schweren Video- oder Batch-Renders** durch Skripte/Assistenten — gerendert wird ausschließlich auf explizite Nutzer-Anforderung (UI, `--render` im Scene Lab oder Colab-Batch).
- **Asset-Ordner sauber halten:** Keine `.ipynb_checkpoints`-, `._*`- oder verschachtelten Action-Unterordner (z. B. `scissor_kick_r/scissor_kick_l`) in `assets/actions_stylized/` oder `.tar`-Archiven; beim Packen in Colab stets `--exclude=.ipynb_checkpoints --exclude=._*` setzen.
- **Keine Überschreibung von Master-Archiven bei Teil-Renders:** Delta- oder Teilmengen-Renders nutzen explizite Tags (z. B. `<club>__<kit>_part2.tar`) mit `pack_only_actions=True` und `skip_hydrate=True`.

---

## 2. Die Wahrheitstabellen: Wer entscheidet was?

| Eigenschaft | SSOT-Definition | Hauptleser | Änderungsverantwortung |
|---|---|---|---|
| Verein, Kader, Trikots, Kapitän, Farben | `leagues/bundesliga/<club>/configs/club.json` & `players/*.json` *(Legacy-Fallback: `config/clubs/`, `config/players/`)* | `api/main.py`, `cmd_action.py`, `matchday_ssot.py`, `ui_resolver.py` | UI / Kader-Tooling / API-Request |
| Spielfeld-Bodenanker & Homographie | `config/pitch_anchors.json` | `engine/pipeline/core/pitch.py` | Kalibrierung / Pitch-Config |
| Torpfosten, Latte, Torlinie, Inset-Ziele | `config/goal_targets.json` | `shot_helpers.py`, `shot_resolver.py`, `gk_resolver.py` | Kalibrierung / Physik |
| Ball-Flugbahnen, Zenith, Net-/Banden-Rebound | `config/engine/ball_and_shots.json` | `ball_physics.py`, `shot_resolver.py` | Physik |
| Torwart-Spawn, Sprungweite, Save-Modulation | `config/gk/gk_physics.json` | `gk_resolver.py`, `player_physics.py` | Physik |
| Action-Timing, Hubs, Anlauf & 8-Wege-Anker | `config/actions/<kategorie>/<action_id>.json` | `action_library.py`, `open_play_steps.py`, `action_hubs.py`, `gk_resolver.py` | Blender / Anker-Tool |
| Rollen-Katalog & Render-Trims | `config/engine/action_library.json` | `action_library.py`, `batch_prerender_squad.py` | Asset-Pipeline |
| Loop-Grenzen, Intro/Outro & Ping-Pong-Playback | `config/engine/action_playback.json` | Compositor / Timeline-Segmentierung *(künftig auch Export-SSOT)* | Animation / Compositor |
| Freistoß-Mauer (9,15 m, Abstand, Jump-Timing) | `engine/pipeline/resolvers/deadball_wall.py` *(Legacy: `freekick_timeline.py` / `freekick_timing.json`)* | `open_play_steps.py` (und Legacy `freekick_timeline.py`) | Playbook-Resolver |
| Restverteidigung & Support-Bots | `defense_behavior.py`, `attack_support.py`, `open_play_steps.py` | `open_play_resolver.py`, `goal_review_replay.py` | Playbook-Resolver |
| Audio-SFX-Pegel, Cues & Ducking | `config/engine/audio_sfx.json` | `audio_sfx.py`, `audio_director.py`, `commentary_director.py` | Audio-Config |
| Asset-Format & Kompression | `config/engine/asset_format.json` | `action_optimizer.py`, `render_frames.py` | Asset-Pipeline |
| Scorebug & Overlays (`bundesliga_creator`) | `assets/ui/broadcast_pack/` *(Legacy `classic`: `config/ui/scoreboard.json`)* | `ui_resolver.py`, `timeline_to_composite.py` | UI-Pack / Generator |
| Z-Index-Reihenfolge & `composite.json`-Vertrag | `docs/composite_contract_v1.md` & `timeline_to_composite.py` | `worker_composite_layers.py` | Engine-Architektur |

---

## 3. UI-Engine-Vertrag (Anti-Bug Rules)

1. **Pydantic auf Strict Mode:** `engine/pipeline/playbook_models.py` ignoriert unbekannte Felder nicht still, sondern liefert HTTP 422 bei Tippfehlern oder Schema-Drift.
2. **Payload-Logging am API-Eingang:** `api/main.py` loggt das empfangene Playbook-Payload unmittelbar beim Eintreffen.
3. **Einheitliche Nomenklatur:** Director-UI (`api/index.html`) und Backend (`playbook_models.py`) verwenden identische Feldnamen (inkl. `kit_id` / `kit_mode`, `view_id`, `goal_side`, `outcome`, `rebound_*`).
4. **Payload gewinnt (mit klaren Auto-Bot-Guards):** Explizite User-Eingaben (z. B. Klick-Koordinaten, `target_goal_side`, Spieler-Tracks) werden respektiert. Sicherheits-Guards wie der Schusskorridor-Guard (`±2,2 m` um Ball → Tor, `≥ 4,0 m` zum Ball) gelten ausschließlich für Auto-Bots, nicht für manuelle User-Tracks.
5. **Kanonische Verlinkung in Docs:** Projektdokumente nutzen relative Repo-Pfade (z. B. `./handover.md`, `../engine/...`), keine maschinenspezifischen absoluten Datei-URIs.