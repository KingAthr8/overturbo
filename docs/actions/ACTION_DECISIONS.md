# Action Decisions & Known Facts

Design-Entscheidungen, Archiv-Begründungen, verifizierte `player.blend`-Fakten und offene TODOs (Stand `2026-12-22`).

## 1. Highlight-Tool-Grundsätze

- **Feldspieler:** Stehen nach Tackles im Highlight-Clip nicht wieder auf (`ground_freeze` auf `get_tackled F49`).
- **Torwart:** Steht nur innerhalb kompletter Catch-/Block-Actions wieder auf (`gk_jump_l/r`, perspektivisch `gk_block_short_l/r`). Keine neuen künstlichen GK-`bind_*`-Actions.

## 2. Archiv-Begründungen (`config/actions/_archived/`)

- **`bind_ground_to_idle` (`12f`, `GROUND_FIELD → HUB_IDLE`):**
  - Archiviert in Commit `46116c1` (`2026-12-21`).
  - Reine 2-Posen-Smoothstep-Interpolation ohne Abstütz-/Knie-Zwischenpose (`rm.z: +0.224 → +0.992`, `hd.z: +0.401 → +1.646` in `0.40 s`, Boden-Dip `min_z = -0.066 m @ F9`). Auch auf `24f` gestreckt mit `ground_clamp_z: 0.0` wirkt die Bewegung wie ein steifes Brett.
- **Weitere in Commit `46116c1` (`2026-12-21`) archivierte Actions:**
  - `run_to_idle` (`28f`): nirgends mehr aktiv gespawnt — ersetzt durch `bind_run_to_idle` (`8f`).
  - `block_chest_turn_l`: Detailgrund noch nicht dokumentiert.
  - `block_chest_turn_r`: Detailgrund noch nicht dokumentiert.
  - `spin_to_l`: Detailgrund noch nicht dokumentiert.
  - `spin_to_r`: Detailgrund noch nicht dokumentiert.

## 3. Bekannte `player.blend`- & Asset-Besonderheiten (Stand `2026-12-22`)

- **`gk_jump_short_l/r` & `gk_jump_short_catch_l/r`:** `F1..F24` sind bit-identisch (`0.0000 m / 0.00°`) — Shared-Prefix-Kandidat (spart `24` Frames pro Seite).
- **`gk_jump_short_l/r`:** landen stehend (`min_z = +0.0092 m @ F17` bzw. `+0.0088 m @ F36`), JSON-`end_hub` steht aber noch auf `GROUND_GK` (offener Prüfpunkt).
- **`gk_block_short_l/r`:** in `blender/player.blend` bis `F104` inkl. ruhiger Aufsteh-Phase (`F61..104`, `max 22.85°`, Dip `-0.122 m @ F50`); im JSON und auf Platte liegen aktuell nur `1..60`.
- **`gk_jump_l/r`:** Aufsteh-Phase `F40..98` eingebaut, Dip `-0.168 m @ F61`, `c_toes_fk.l @ F86` (`132.98°`, im Render optisch unauffällig).
- **`gk_block_short_l` vs. `gk_jump_l` (Aufsteh-Vergleich):** beide halten die Hände eng vor der Brust (`avg ~0.35 m`, Ball-Pose) und unterscheiden sich am Boden (`raw 0.30–0.36 m`, `yaw_delta ~30°`) — kein gemeinsamer Bind sinnvoll.
- **`gk_falling`:** kein `_r`-Gegenstück in `player.blend`; startet stehend (`F1`: `rm.z +0.93`, `yaw -90.3°`) und endet seitlich liegend (`F58`: `rm.z +0.04`, `yaw +142.1°`).
- **`roll_to_sit_left/right`:** Blend `1..86/85`, JSON `35..85`; in `tools/recipes/` liegt bislang nur `gk_jump_l_to_roll_v4.json` (kein `_r`-Rezept).
- **Subrange-Regel:** bei `allow_subrange: true` stets JSON-Schnittframes bewerten (`pass_l/r`: `8..39`, `receive_l/r`: `1..30` sind alle `0.000 m` auf `HUB_RUN`), nie ungeschnittene `.blend`-Ränder (`F1/F49`, `F187`).
- **`turn_to_run_l/r` (`1..30`):** drehen zwischen `F15` und `F30` ca. `90°` zur Seite (`NATIVE_TRANSITION_ACTIONS`; End-Abstand `~0.36–0.38 m` zu `fast_run`/`jog` noch beobachtet).
- **`ground_clamp_z`:** `gk_jump_l.json` und `gk_block_short_l.json` enthalten aktuell kein Clamp-Feld.
- **Uncommitted Working-Tree-Stand `2026-12-22`:**
  - `config/actions/gk/gk_jump_short_catch_l.json` & `_r.json`: `end_hub` von `GROUND_GK` auf `HUB_GK_BALL` geändert.
  - `engine/pipeline/resolvers/gk_resolver.py::_resolve_cross_goalkeeper`: Block-Fall (`not is_catch and not is_goal_scored`) läuft komplett bis `jump_end_frame` (`98`, ballfrei, ohne `roll_to_sit`).

## 4. Offene TODOs

- Re-Render über alle 18 GK-Kits: **`gk_jump_short_l`**, **`gk_jump_short_goal_l`**, **`gk_jump_short_goal_r`**.
- [x] `"get_up"` komplett entfernt am `2026-12-22` (`api/index.html`, `engine/pipeline/playbook_models.py`, `engine/pipeline/resolvers/open_play/sequence.py`, Tests).
- [x] **`gk_jump_short_goal_l/r` integriert am `2026-12-22`:** gebacken in `player.blend` (`F1..F76`, `EARLY_ARMS_HIGH`, `71` Actions), JSONs angelegt (`GROUND_SIT`, `allow_subrange: false`), `action_library.json` (`24` GK-Actions) & `GK_MIDDLE_HIGH` verdrahtet (deterministische Seitenwahl + Block `gk_jump_short_{side}` ohne `gk_falling`, Goal `gk_jump_short_goal_{side}` + Freeze `76`).
- [x] **`CATALOG_SHA` CRLF/LF-Fix am `2026-12-22`:** `compute_catalog_sha256` normalisiert `\r\n -> \n`; neuer 12-stelliger Hash **`7bb9d0e67af4`** in `overturbo_factory.ipynb` eingetragen.
- 2 unabhängige rote GK-Tests prüfen (`tests/test_side_view_gk_jump_and_sidesteps.py`, `tests/test_side_view_goal_and_gk_geometry.py`) + 2 Alt-Zähler in `tests/test_ui_api_director_panel.py`.
- Getrennte Commits erstellen: 1× GK-Fix, 1× `get_up`-Entfernung, 1× Doku.
