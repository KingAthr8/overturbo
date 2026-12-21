# COMPOSITE_CONTRACT_V1

Stabiler Composite-Job (`composite.json`) zwischen Brain und Worker.

- **Erzeuger:** [`engine/pipeline/timeline_to_composite.py`](../engine/pipeline/timeline_to_composite.py) (`generate_composite_job`) + Root-Gerüst aus [`engine/pipeline/core/composite_builder.py`](../engine/pipeline/core/composite_builder.py) (`build_composite_job`).
- **Verbraucher:** [`engine/worker_composite_layers.py`](../engine/worker_composite_layers.py) (FFmpeg-`filter_complex`).
- **Regel:** Der Worker trifft keine Logik-Entscheidungen. Alles, was hier steht, ist bereits fertig aufgelöst (Positionen, Z-Order, Zeitfenster, Kamera).

---

## 1. Root-Felder

### 1.1 Immer gesetzt
```json
{
  "fps": 30,
  "duration_sec": 6.0,
  "canvas": { "w": 2560, "h": 1440 },
  "view": "side_view",
  "goal_side": "away",
  "layers": [],
  "global_anchor": { "x": 512.0, "y": 755.0 },
  "shadow_defaults": { "shadow_squash": 0.2, "shadow_y_offset": 0.0 },
  "out_mp4": "C:/overturbo/output/<match_folder>/<out_name>.mp4",
  "ui_elements": []
}
```

| Feld | Quelle | Bedeutung |
| :--- | :--- | :--- |
| `fps`, `duration_sec` | `timeline.render` | Zeitbasis. Bei aktivem Close-Up wird `duration_sec` auf `celebration_closeup.t_cut + 0.12` gekürzt. |
| `canvas` | `bg_ctx.canvas` | Logische Plate-Größe (Standard `2560×1440`). |
| `view` | `normalize_view_id(bg_ctx.view_id)` | `front_view`, `side_view` oder `goal_review`. |
| `goal_side` | `bg_ctx.goal_side` → `world.goal_side` → `"home"` | Angegriffenes Tor. |
| `global_anchor` | `config/engine/player_defaults.json → anchor` | Sprite-Bodenanker (`sole_center`). |
| `shadow_defaults` | `config/engine/player_defaults.json → shadow` | Globale Schatten-Parameter für den Worker. |
| `out_mp4` | `paths_config.videos_output_dir` + `match_folder` bzw. `<home>_<away>` | Zielpfad (Unterordner wird angelegt). |
| `ui_elements` | `timeline.ui_elements` (+ Score-Split bei `t_goal`, Lower Third) | Scorebug, Bauchbinde, Replay-Badge. |

### 1.2 Optional (nur wenn vorhanden)
| Feld | Bedingung | Inhalt |
| :--- | :--- | :--- |
| `home_club` | auflösbar aus `render` / `world` / `match_context` / `cast` | Vereins-ID (snake_case) für 3D-Stadion-/Tribünen-Skinning *(Crowd-Wappen/Flags seit `7f4ca50` deaktiviert)*. |
| `bg` | `bg_ctx.bg_src` gesetzt | `{ "src": "<pfad>", "loop": bool }` (`loop` aus `bg_ctx.bg_loop`). |
| `stadium_mode`, `stadium_loop`, `stadium_colors` | im Render/World-Kontext gesetzt | Stadion-Variante und Teamfarben. |
| `camera` | `timeline.camera_track` vorhanden oder Celebration-Zoom aktiv | siehe [Kap. 4](#4-camera-regisseur). |
| `celebration_closeup` | Tor + Flag aktiv, kein Replay | Konfig für Act-2-Close-Up (`t_cut`, Scorer, Kit …) aus `core/celebration_closeup.py`. |
| `audio` | Audio aktiv und Cues vorhanden | Cue-Liste (siehe 1.3). |
| `audio_mix` | wie `audio` | `{ "cue_count": int, "filter_complex": str }` — vorberechneter Audio-Filtergraph (Diagnose/Transparenz; der Worker mischt aus `audio`). |

### 1.3 Audio-Cue (Element von `audio`)
Erzeugt von `extract_audio_cues_from_timeline` ([`engine/pipeline/core/audio_sfx.py`](../engine/pipeline/core/audio_sfx.py)):
```json
{
  "cue_id": "kick_power",
  "src": "C:/overturbo/assets/sfx/kick_power.wav",
  "rel_path": "assets/sfx/kick_power.wav",
  "t_start": 0.733,
  "timestamp_ms": 733,
  "volume": 0.65,
  "is_custom": false,
  "loop": false,
  "description": "..."
}
```
Kommentar-Cues tragen zusätzlich `duration_sec`. Lautstärke-Modifikatoren (`ambient_volume`, `sfx_volume`) sind beim Schreiben bereits eingerechnet.

---

## 2. Layers

Jeder Layer ist ein Element mit Zeitfenster und Platzierung. Pflicht:
- `name`
- Bildquelle (`png` und/oder `src`, siehe 2.1)
- `t_start` / `t_end` (Sekunden; Worker: `enable='between(t,START,END)'`)
- `placement` (inkl. `z_index`)
- `anim` (mindestens `pos`)

### 2.1 Asset-Formate
| Typ | Feld | Einsatz |
| :--- | :--- | :--- |
| **WebP-Sequenz** (Standard) | `"png": ".../<action>/<CAM_*>/%04d.webp"` + `start_number` | 8-Wege-Spieler-Sprites aus `assets/actions_stylized/<club>/<kit>/<player>/<action>/<CAM_*>/`. `player_segments.py` wählt `%04d.webp`, falls WebP-Frames existieren, sonst `%04d.png`. |
| PNG-Sequenz | `"src": { "type": "png_seq", "pattern": ".../%04d.png", "start_number": 1, "loop": true }` | Legacy-Sprites, Wetter-Overlay (`assets/weather/rain`). |
| **`png_single`** | `"src": { "type": "png_single", "png": "<file>" }` | Einzelbilder, vom Worker per `-loop 1` wiederholt: Freeze-Frames (Mauer-Schutzpose, GK-Freeze, Ground-Freeze), Tor/Netz/Torrahmen, statischer Hintergrund *(optional/Legacy: Crowd-Flags, seit `7f4ca50` deaktiviert)*. |

Weitere Spieler-Layer-Felder aus `player_segments.py`: `player_id`, `club_id`, `kit_id`, `entity_id`, `action_id`, `view`, `loop`, optional `phase_offset` (deterministischer Loop-Desync) und `flip_x` (gespiegelte Seitenansicht).

### 2.2 `placement`
```json
"placement": {
  "kind": "player_bg",
  "scale_mul": 1.0,
  "z_index": 3284.5,
  "use_projection_scale": true,
  "scale_from_y": {
    "axis": "y", "y_far": 766.5, "y_near": 1440.0,
    "scale_far": 0.5, "scale_near": 1.0, "clamp": true
  },
  "initial_pos_x": 1551.4,
  "initial_pos_y": 892.1
}
```
| Feld | Bedeutung |
| :--- | :--- |
| `kind` | `player_*` (aus `_resolve_placement_kind`), `prop_bg` (Props/Ball), `fullscreen` (Hintergrund, Tor, Netz, Wetter), `absolute` *(optional/Legacy: Crowd-Flags mit `width`/`height`/`anchor`, seit `7f4ca50` deaktiviert)*. |
| `scale_mul` | Basisskalierung. |
| `use_projection_scale` / `scale_from_y` | Perspektivische Tiefenskalierung über `ground_y`. |
| `scale_y` | Vertikale Zusatzskalierung *(optional/Legacy, ehem. Crowd-Flags; seit `7f4ca50` deaktiviert)*. |
| `colorchannelmixer` | FFmpeg-Farbmatrix-String, z. B. `"aa=0.85"` (Alpha). |
| `alpha` | Deckkraft als Zahl (redundant zu `colorchannelmixer`). |
| `z_index` | Render-Reihenfolge, siehe [Kap. 3](#3-z-index-ssot). |

### 2.3 `anim`
- `pos`: Keyframes `{ "t", "x", "y", "ground_y"? }` — `y` ist die sichtbare Bildposition (inkl. Flughöhe), `ground_y` der Rasenkontakt für Skalierung und Schatten. Zwischen Keys interpoliert der Worker linear.
- `scale`, `rot`: optionale Keyframes (Ball).
- `wobble`: `{ "amplitude": 6.0, "freq_hz": float, "offset": 0.0 }` — sinusförmiges Wackeln *(optional/Legacy für Crowd-Flags; Crowd-Wappen/Flags sind seit `7f4ca50` deaktiviert)*.

### 2.4 Schatten (`shadow_squash`)
Schatten werden im Worker aus der Alphamaske der Sprites erzeugt (`colorchannelmixer` + vertikales `scale` mit `shadow_squash`), am `ground_y` auf den Rasen gesetzt und mit dem Layer zusammen überlagert. Globale Defaults stehen in `shadow_defaults`.
Für den aktuellen Single-Decode-Pfad wird in `engine/worker_composite_layers.py` `split=2` verwendet. Loop-Actions (`fast_run`, `idle`, `jockey_defend`) werden über die Loop-/Intro-/Outro-/Ping-Pong-Grenzen in `config/engine/action_playback.json` und das Hardlink-Remap im Compositor aufgelöst.

### 2.5 FFmpeg-Übersetzung im Worker
- Layers werden nach `z_index` sortiert und seriell per `overlay` gestapelt.
- Zeitliche Sichtbarkeit nur über `enable='between(t,START,END)'`.
- Mathe-Ausdrücke sind komma-frei (z. B. `sgn(sgn(t-X)+1)` statt `if(...)`), damit der Filtergraph-Parser nicht bricht.

---

## 3. Z-Index-SSOT

Alle Werte sind direkt aus dem Code verifiziert (`calculate_scene_depth`, `_build_goal_and_net_layers`, `_resolve_dynamic_*_z_sorting` in `timeline_to_composite.py`; GK-/Ball-Basiswerte in `gk_resolver.py` und `open_play_steps.py`; Konstanten in `engine/pipeline/core/common.py`).

### 3.1 `front_view` (und `goal_review`)
| Z-Index | Layer | Quelle |
| :--- | :--- | :--- |
| **`2000 + ground_y · 0.5`** | Alle Feldspieler inkl. Mauer (dynamische Tiefe; ca. 2370 am Tor … 2450 vorne) | `_resolve_dynamic_front_view_player_z_sorting` (GK ausgenommen) |
| `2900` | Ball (`Z_BALL`, Basiswert; anschließend relativ zu Spielern ±1…2 umsortiert) | `common.py`, `_resolve_dynamic_ball_z_sorting` |
| `2000` | Torwart (`Z_GK`) | `gk_resolver.py` |
| `1950` | Torrahmen (`goal.png` / `goal_post.png`) | `_build_goal_and_net_layers` |
| `1900` | Ball im Netz (Einschlag-Bereich `1850…1900`) | `calculate_scene_depth(in_net=True)` |
| `1800` | Legacy-Tormaske (nur Fallback ohne `net.png` + `goal.png`) | `_build_goal_mask_layer` |
| `1750` | Netz (`net.png` bzw. `net_wobble/<zone>`) | `_build_goal_and_net_layers` |
| Hintergrund | Stadion, Rasen, Crowd (`fullscreen`, `png_single`) | `bg`-Layer |

`Z_SHOOTER = 4000` und `Z_WALL = 2500` existieren weiterhin als Resolver-Defaults in `common.py`, werden im `front_view` aber durch die dynamische Tiefensortierung überschrieben. Ball-Schwelle „im Netz“: `z < 2000`.

### 3.2 `side_view`
| Z-Index | Layer | Quelle |
| :--- | :--- | :--- |
| **`3200 + ground_y · 0.1`** | Feldspieler im offenen Feld bzw. vor dem hinteren Pfosten (inkl. Mauer) | `calculate_scene_depth` / `deadball_wall.py` |
| `3150` | Ball (Basiswert im Flug, danach dynamisch sortiert) | `open_play_steps.py` |
| `3100` | Torwart | `gk_resolver.py` |
| `2950` | Vordere Torpfosten-Maske (`goal_<side>.png` / `goals.png`) | `_build_goal_and_net_layers` |
| `2940` | Netz (`net_<side>.png` / `net.png`) | `_build_goal_and_net_layers` |
| `2900` | Ball im Netz | `calculate_scene_depth(in_net=True)` |
| **`1500 + ground_y · 0.1`** | Spieler hinter dem hinteren Pfosten (`ground_y < 825` im Torbereich `x ≤ 460` bzw. `x ≥ 2090` beim Away-Tor) | `calculate_scene_depth` |
| Hintergrund | Stadion & Rasen | `bg`-Layer |

Spieler-Layer, die den hinteren Pfosten in der Tiefe kreuzen, werden am Kreuzungszeitpunkt gesplittet (`_split_player_layer`) und erhalten je Teilsegment ihren eigenen `z_index`. Ball-Schwelle „im Netz“: `z < 2950`.

---

## 4. Camera (Regisseur)

Die Kamera wird als letzter Schritt auf das fertige Canvas angewendet: Sie definiert die Ausgabeauflösung (`w`, `h`, gerade Werte aus `render_profiles`, Standard `9:16 = 1440×2560`, `16:9 = 2560×1440`) und fährt/zoomt einen Viewport über das Canvas.

```json
"camera": {
  "w": 1440,
  "h": 2560,
  "mode": "follow",
  "compensate_target_depth": false,
  "player_projection": { "...": "aus bg_ctx" },
  "anim": {
    "pos":  [ { "t": 0.0, "x": 1563.7, "y": 720.0, "ease": "linear" } ],
    "zoom": [ { "t": 0.0, "zoom": 1.0, "ease": "linear" } ]
  }
}
```

| Feld | Bedeutung |
| :--- | :--- |
| `mode` | `timeline.camera_mode` (`follow`, `static`, …); steuert im Worker u. a. die Y-Ausrichtung des Crops. |
| `compensate_target_depth` | Flag aus der Timeline (Tiefenkompensation von Zielpunkten); wird mitgeschrieben, Auswertung erfolgt beim Kamera-Track-Bau. |
| `player_projection` | Projektionsparameter des Hintergrunds (`bg_ctx`), mitgegeben für Tiefen-/Skalierungsbezug. |
| `anim.pos` / `anim.zoom` | Keyframes mit `ease` (`linear`, `ease_in_out`). |

Herkunft der Keyframes:
- **9:16 Broadcast:** `timeline.camera_track` aus `engine/pipeline/broadcast_camera.py` (`camera_track_source = "virtual_broadcast"`) inkl. Celebration-Tail (`target_id`, `continuous_follow`) aus `build_celebration_camera_keyframes` (`playbook_helpers.py`).
- **Sonst:** Celebration-Zoom aus `_apply_side_view_celebration_zoom` (Ziel ist immer der Torschütze, nie eine Mauer-Entity).

**Wichtig:**
- `zoom` fällt nie unter `1.0`.
- Der Worker clampt die Kamera auf die Canvas-Grenzen (keine schwarzen Ränder).

---

## 5. UI Overlays (Scorebug & Playerboard)

Standard ist `bundesliga_creator`: animierter Scorebug aus `assets/ui/broadcast_pack/scorebug/` (90 Frames bei 30 fps), eingefärbte Teamflügel, Wappen und Kürzel. Uhr und Spielstand werden als `drawtext` darübergelegt; bei einem Tor wird der Spielstand exakt bei `t_goal` umgeschaltet (`enable='lt(t, t_goal)'` / `enable='gte(t, t_goal)'`). Tor-Impuls und animierte Bauchbinde stammen aus demselben Pack. Im Hochformat sitzt der Scorebug oben mittig, im Querformat oben links.

Im Replay (`is_replay`) und bei aktivem Close-Up (`celebration_closeup`) wird die Goal-Lower-Third unterdrückt.

Asset-Sequenzen erzeugt `python engine/scripts/generate_broadcast_ui_pack.py`. Die Legacy-Option `classic` nutzt `assets/overlay/scoreboard.png` und `config/ui/scoreboard.json`; sie ist nicht der Standard.
