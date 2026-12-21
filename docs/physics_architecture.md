# Ball-Physik, Torwart-Kinetik & Spielfeld-Geometrie: Architektur-Vertrag

Dieses Dokument beschreibt die mathematischen und physikalischen Modelle der **OverTurbo Engine** auf Branch `refactor/open-play-phase2` (`9c01e8b`). Die Colab-Factory zieht derzeit `origin/feat/stylized-appearance` und sollte bei Gelegenheit abgeglichen werden. Live-Zeilennummern und Schema-Auszüge liefert [`./ai_tech_briefing.md`](./ai_tech_briefing.md); die Z-Index-Verträge stehen in [`./composite_contract_v1.md`](./composite_contract_v1.md).

---

## 1. Zentrale Konfigurationsquellen (`config/`)

1. **`config/goal_targets.json`:** Subpixel-Koordinaten für Pfosten, Lattenkreuze, Torlinien-Center und Inset-Zielanker (`front_view` und `side_view` Home/Away).
   - Referenz `front_view`: Linker Pfosten `X = 1090.5`, Rechter Pfosten `X = 1468.0`, Querlatte `Y = 547.5`, Torlinie `Y = 705.5` (Breite `377.5 px`, Höhe `158.0 px`, Aspekt `2.39:1`).
   - Inset-Ziele `side_view` (`15 %` Einzug in die Toröffnung, Stand `2026-10-17`):
     - Home: `left_corner (386.5, 752.5)`, `right_corner (440.5, 713.5)`, `left_down (386.5, 866.5)`, `right_down (440.5, 814.5)`, `middle (413.5, 840.5)`, `middle_high (413.5, 733.0)`.
     - Away: `left_corner (2118.5, 713.5)`, `right_corner (2172.5, 752.5)`, `left_down (2118.5, 814.5)`, `right_down (2172.5, 866.5)`, `middle (2145.5, 840.5)`, `middle_high (2145.5, 733.0)`.
2. **`config/gk/gk_physics.json`:** Spawn-Anker, Lande-Anker sowie unter `"jump"` die Sprungweiten (`catch_block_jump_distance_px = 170.3 px`), Goal-Dive Ratio (`goal_dive_ratio = 0.50`) und Save-Modulation (`far_corner_save_inward_ratio = 0.35`).
3. **`config/engine/ball_and_shots.json`:**
   - `ball_render_defaults`: Basis-Skalierung (`scale_mul: 0.0732`), Schattenwurf, Tiefenprojektion.
   - `trajectories`: Flugkurven (`curveshoot`, `power`, `chip` / `lob`, `dipper`, `header`, `scissor_kick`).
   - `post_goal_bounce`: 4-Phasen Netzeinschlag- und Rasen-Rebound-Parameter.
   - `block_out_of_bounds`: Parabelbogen und Banden-Aufprall für Paraden ins Toraus.
4. **`config/pitch_anchors.json`:** Vermessene Rasen-Bodenanker, Homographie-Matrix (`DYNAMIC_INV_MATRIX`) und `sideline_padding`. Verifiziert: `front_view` = 16 Anker, `side_view` = 14 Anker.
5. **`config/actions/` & `config/engine/action_playback.json`:** Timing-SSOT je Action (`frame_start`, `frame_end`, `contact_frame`, `runup_*`, `anchors_by_view`) sowie Loop-/Intro-/Outro-Regeln (`action_playback.json`).

---

## 2. Entkopplung von Ball-Skalierung & Flughöhe

Die perspektivische Skalierung des Balls richtet sich ausschließlich nach der **Spielfeldtiefenkoordinate (`ground_y`)**:
- Die vertikale Flughöhe `Z` beeinflusst nur die sichtbare Y-Bildschirmposition (`y_screen = y_pitch - max(0, z) * scale_z`), verändert aber nicht die Ballgröße `scale`.
- Der FFmpeg-Größenausdruck `build_scale_from_y_expr` (`engine/ffmpeg_expr.py`) wertet allein `ground_y` aus; der Kontaktschatten gleitet auf `(x_pitch, ground_y)`.
- Kalibrierter Basis-Durchmesser (`ball_render_defaults.scale_mul` in `config/engine/ball_and_shots.json`):
  $$\text{scale\_mul} = \frac{74.25\,\text{px (Blender-Ball)}}{1014.0\,\text{px (Sprite)}} = 0.0732$$

---

## 3. Schlüssel-Timings & Runup-SSOT (`config/actions/`, Snapshot `2026-12-18`)

| Action | FPS | Frames | `contact_frame` | Besonderheit |
|---|---:|---|---:|---|
| `free_kick_l` / `free_kick_r` | 30 | `1..46` | 23 | Anlauf `runup_start_frame = 5` → `23`, `1.8 m` |
| `volley_l` / `volley_r` | 30.0 | `1..32` | 15 | 8-Wege-`contact_anchor` (Luftkontakt) |
| `header` | 30.0 | `1..35` | 20 | Kopfkontakt (`config/actions/shoots/header.json`) |
| `slide_tackle` | 30 | `1..54` | 18 | `HUB_RUN → HUB_RUN`, Aufstehen ab Frame 35 |
| `get_tackled` | 30 | `1..49` | — | `HUB_RUN → GROUND_FIELD` (Ground-Freeze oder `bind_ground_to_*`) |
| `wall_jump` | 30.0 | `1..40` | — | Freeze Frame 1 bis Absprung, danach Freeze Frame 40 |
| `gk_jump_l/r`, `gk_jump_catch_l/r` | 30.0 | `1..98` | 34 | `HUB_GK → GROUND_GK` *(älteres Whitepaper nannte noch `83`)* |
| `fast_run` | 30.0 | `1..17` | 5 | Loop-Action; 2 Dribble-Kontakte pro Stride |
| `jog` | 30.0 | `1..26` | 7 | Loop-Action |
| `jockey_defend` | 30.0 | `1..20` | — | Loop-Action (`HUB_IDLE → HUB_IDLE`) |
| `idle` | **24** | `1..20` | — | Loop-Action *(24-fps-Ausnahme gegenüber 30 fps prüfen)* |

*Export-Hinweis:* Aktuell einheitlich `N`-Frames exportieren; eine Umstellung auf `frame_end - 1` darf erst erfolgen, wenn `render_frames.py` und Aufrufer `action_playback.json` als gemeinsame SSOT lesen.

---

## 4. Torwart-Kinetik & Paraden-Physik (`gk_resolver.py`)

### 4.1 Flugkurve & Landung
- Bei den `gk_jump_*` / `gk_jump_catch_*`-Actions liegt der Scheitelpunkt / Ballkontakt bei `contact_frame = 34`. Im direkten Freistoß wird der Dive rückwärts über `contact_frame` auf `t_save` ausgerichtet (frühestens nach `t_kick + Reaktionszeit`).
- Beim Gegentor (Goal Dive ohne Ballbesitz) folgt auf `gk_jump_r/l` (`supports_ball: false`) richtungsgleiches `roll_to_sit_right` bzw. `roll_to_sit_left`. Nur bei echten Paraden (`is_catch == True`) kommt `gk_jump_catch_*` zum Einsatz (kein Phantom-Ball).
- **Chip-Erkennung:** `is_chip` greift nur bei echten `chip`/`lob`-Trajektorien (oder explizitem `is_chip=True`), nicht pauschal über `zenith_val >= 3.5` (sonst falsches flaches Einfrieren bei `dipper`-Freistößen).

### 4.2 Save-Target-Modulation & `GoalBasis2D`
- **Tor (`is_goal: True`):** trifft exakt das Ziel-Target.
- **Torwartecke:** bleibt im Zielpunkt.
- **Weite Ecke bei Parade (`is_goal: False`):**
  - `front_view`: Einrücken um `35 %` Richtung Tormitte (`far_corner_save_inward_ratio: 0.35`).
  - `side_view`: Projektion entlang der diagonalen 2D-Torlinienbasis über `GoalBasis2D` (`shot_helpers.py`):
    $$P(u) = P_{\text{left}} + u \cdot (P_{\text{right}} - P_{\text{left}})$$
    Dadurch bleibt der modulierte Treffpunkt auf der realen Torlinie zwischen den Pfosten.

### 4.3 `side_view`-Sprunggeometrie & Keeper Freeze Rule
- Die Sprung- und Landepunkte in `side_view` werden über `pitch.logical_to_screen` aus Weltmetern projiziert (statt über pixelbasierte Slope-Extrapolationen, die früher aus dem Feld führten): Landung vor der Torlinie (`base_lx ± 1.2 m`, `ly ± 2.0 m`), Apex (`base_lx ± 0.6 m`, `ly ± 1.6 m`).
- Sidesteps verlaufen über `get_goalline_slope_dx_dy` diagonal entlang der Torlinie (in `side_view` auf subtile `6.0 px` skaliert).
- **Keeper Freeze Rule:** Nach Abschluss der Catch-/Block- oder Folgeaktion friert der Torwart dynamisch im jeweiligen `frame_end` ein — als `png_single`-Segment mit **0,000 px Drift** in X und Y.

---

## 5. Kinetik nach Toren, Paraden & Ball-Rotation

### 5.1 4-Phasen-Toreinschlag (`post_goal_bounce` in `shot_resolver.py`)
1. **Netzkissen & Dämpfung (`0.16 s`):** gedämpfte X-Schwingung + `net_wobble/<zone>`.
2. **Schwerkraft-Fall (`0.12…0.42 s`):** $z = h_{\text{drop}} \cdot (1 - p_f^{1.8})$ bis zum Rasen im Tor (`ball_ty_low`).
3. **Doppelter Rasen-Rebound:** Bounce 1 (`0.30 s`, `18…24 px` bei Hochschüssen / `6 px` flach), Bounce 2 (`0.20 s`, `6…8 px`).
4. **Ausrollen:** Reibungsverzögerung bis zur Ruhelage auf dem Rasen im Netz (`side_view`: Home `dx ≤ 0`, Away `dx ≥ 0`).
- **C⁰-Stetigkeit der Rotation:** Jede Phase übernimmt den Endwinkel der Vor-Phase; Rotationsrichtung folgt dem Bewegungsvektor (`+X` im Uhrzeigersinn, `-X` gegen den Uhrzeigersinn).

### 5.2 Block-Kinetik ins Toraus & Abpraller (`block_out_of_bounds`)
- **`neben_tor`:** `front_view` bis Seitenbande (`Y_ground = 685.0`, `X_rest = 920.0` / `1640.0`); `side_view` lokal am aktiven Tor (Home `X ≈ 30…55`, Away `X ≈ 2505…2520`).
- **`ueber_tor`:** über Querlatte (`pop_height = 52 px`) mit Wechsel hinter den Torrahmen (`Z = 1500` in `front_view`) bis Hintertor-Barriere (`Y_ground = 644.0`).
- **`ins_feld` / `rebound`:** Abpraller zurück in den aktiven Spielfeldbereich — **Achtung:** nicht mehr gegen das veraltete Rasenband `[944.0, 1317.0]` prüfen, sondern gegen die aktiven `pitch_anchors.json`-Grenzen der aktuellen `side_view`-Plate (vgl. Elfmeterpunkt `Y = 870.0`, Torwart `Y = 863.5`).

---

## 6. Deadball-Geometrie & 9,15-m-Schutz (`deadball_wall.py`, `open_play_steps.py`)

- **Anlauf-Plan (`_build_deadball_free_kick_runup_plan`):** Frame `1..5` Stand auf `start_pos`, Frame `5 → contact_frame` Translation nach `end_pos = ball_pos - contact_anchor_offset`, danach fest auf `end_pos`. Der Ball ruht bis `t_kick` ohne Drift.
- **Mauer-SSOT (`compute_wall_geometry`):** `9.15 m` auf der Bodenlinie Ball → Tor, `0.65 m` Abstand quer zur Schusslinie; im `side_view` pro Spieler aus Weltmetern projiziert. Deterministischer `0–2`-Frame-Absprung-Desync beim `wall_jump`.
- **9,15-m-Schutz (`enforce_free_kick_915m_clearance`):** Hält alle Nicht-Mauer-/Nicht-GK-Verteidiger vor `t_kick` außerhalb des Kreises und wird nach Defense-Bots, Ambient-Injection und Min-Separation erneut angewendet.
- **Schusskorridor-Guard:** `±2.2 m` um die Linie Ball → Tor, `≥ 4.0 m` vom Ball — gilt ausschließlich für Attacking-Support-Auto-Bots, nie für User-Tracks.
- **Cross-View-SSOT (3-Act Broadcast):** `_sync_passive_entities_cross_view` (`goal_review_replay.py`) übernimmt passive Spieler über torrelative Weltkoordinaten (`logical_to_goal_relative` / `goal_relative_to_logical`) exakt von Act 1 nach Act 3.

---

## 7. Spielfeld-Homographie & 8-Kamera-Ring

### 7.1 Koordinatenräume & Chiralität (`engine/pipeline/core/pitch.py`)
- **Logical Pitch:** `105 m × 68 m` (`lx ∈ [-52.5, +52.5]`, `ly ∈ [-34.0, +34.0]`).
- **Screen Space:** `2560 × 1440` (Canvas).
- **TV-Perspektiven-Parität („Weg A“, `resolve_broadcast_target_goal_side`):**
  - Halbzeit 1: Heim → `away_side` (rechts), Auswärts → `home_side` (links).
  - Halbzeit 2: Heim → `home_side` (links), Auswärts → `away_side` (rechts).
  - `front_view` bleibt für `home` und `away` logisch bei `lx = -52.5` (Toranker-Invarianz); explizites `target_goal_side` hat Vorrang.
- **Chiralitäts-Invarianz:** Punktspiegelung `(lx, ly) → (-lx, -ly)` statt Achsenspiegelung erhält die Händigkeit (linker Flügel bleibt linker Flügel). Bei Überkreuz-Wechseln (`side_view:away ↔ front_view`) greift `(from_view == "side_view" and from_side == "away") != (to_view == "side_view" and to_side == "away")`.

### 7.2 8-Oktanten-Kamera-Ring (mit 4-Way-Fallback)
Die Engine nutzt ein kalibriertes **8-Kamera-Ring-Layout** in `45°`-Sektoren (`±22.5°`):
`CAM_front` → `CAM_front_left` → `CAM_side_left` → `CAM_back_left` → `CAM_back` → `CAM_back_right` → `CAM_side_right` → `CAM_front_right`.
- Zuweisung über `resolve_actor_view_from_vectors` (`engine/pipeline/core/vector_math.py`) mit Stillstands-Guard (`< 1e-3`) und `available_views`-Fallback auf die 4 orthogonalen Kameras.
- Perspektivenwechsel nutzen `rotate_cam_view` und `transform_cam_between_views` (`engine/pipeline/core/pitch.py`) — nicht mehr nur eine 90°-4-Wege-Tabelle.
- Im `side_view` verhindert eine horizontale X-Deadzone mit Hysterese/Mindesthaltezeit (`resolve_face_the_ball_view` in `open_play_primitives.py`) Flackern zwischen `CAM_side_left` und `CAM_side_right`.