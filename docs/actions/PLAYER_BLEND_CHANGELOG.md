# `player.blend` Changelog

Da `blender/player.blend` über `.gitignore` nicht im Git-Repository versioniert wird, ersetzt diese Datei das `git log` für alle manuellen und skriptgestützten Änderungen an `blender/player.blend`.

## Vorlage für künftige Einträge

```markdown
## YYYY-MM-DD — <Kurzbeschreibung> (<Action / Frames>)

- **Was:** <Art der Änderung, betroffene Bones/Achsen/Keyframes>
- **Vorher/Nachher:** <messbare Werte, z. B. Sprünge, Restfehler, min_z>
- **Rig-Zustand:** <Action-Anzahl, aktive Action, keine Temp-Actions>
- **Backups:** <Pfad vorher & nachher inkl. Byte-Größe>
- **Re-Render nötig:** <betroffene Action(s) & Kits>
```

## 2026-12-22 — Spiegel-Fix `gk_jump_short_l` (`F25..F83`)

- **Was:** Beim Spiegeln von `gk_jump_short_r` → `gk_jump_short_l` waren auf 5 Arm-/Hand-Bones ab `F25..F83` einzelne Euler-Vorzeichen nicht invertiert. In `blender/player.blend` wurden per Blender 5.0.1 Channelbag-API (`anim_utils.action_get_channelbag_for_slot`) je **`59` Keyframes inkl. Bezier-`handle_left.y` / `handle_right.y`** invertiert:
  - `c_arm_fk.r`: Achsen `Y` (Index 1) & `Z` (Index 2)
  - `c_hand_fk.l`: Achsen `Y` (Index 1) & `Z` (Index 2)
  - `c_forearm_fk.l`: nur Achse `Z` (Index 2)
  - `c_forearm_fk.r`: nur Achse `Z` (Index 2)
  - `c_hand_fk.r`: nur Achse `Y` (Index 1)
- **Vorher/Nachher:**
  - `c_arm_fk.r @ F24→F25`: **`178.45°` → `13.20°`** (`avg` Restfehler `0.21°`)
  - `c_hand_fk.l @ F24→F25`: **`89.53°` → `16.69°`** (`avg` Restfehler `0.00°`)
  - `c_hand_fk.r @ F24→F25`: **`45.88°` → `11.80°`** (`avg` Restfehler `1.76°`)
  - `c_forearm_fk.l` (`avg` Restfehler `0.13°`, `F24→F25`: `8.66°`), `c_forearm_fk.r` (`avg` Restfehler `0.14°`, `F24→F25`: `9.87°`)
  - `F1..F24` vs. `gk_jump_short_catch_l`: **`0.000000 m / 0.0000°`** (bit-identisch)
  - `Player_01` `min_z`: **`+0.0092 m @ F17`** (durchgehend über `Z=0`)
- **Rig-Zustand:** **`69` Actions** erhalten, aktive Action **`gk_idle_ball`** erhalten, `0` temporäre Test-Actions.
- **Backups:**
  - Vorher: `C:\overturbo_backups\player_before_short_l_fix_2026-12-22.blend` (`227.358.018 Bytes`)
  - Nachher: `C:\overturbo_backups\player_after_short_l_fix_2026-12-22.blend` (`227.358.018 Bytes`)
- **Re-Render nötig:** **`gk_jump_short_l`** (18 GK-Kits, `--action gk_jump_short_l --force`).

## 2026-12-22 — `gk_jump_short_goal_l/r` gebacken (`F1..F76`)

- **Was:** Zwei neue Goal-Übergangs-Actions (`EARLY_ARMS_HIGH`, `use_fake_user=True`, Blender 5.0.1 Channelbag-API) aus `tmp_player_short_goal_test.blend` fest in `blender/player.blend` übernommen, plus separates Nach-Clamp auf `gk_jump_short_goal_r`:
  - Quelle: `gk_jump_short_l` (`F1..F29` rein, `cut=30`) → `gk_falling` (`fall_start=13` bis `69` bei `FALL_SPEED=1.2`, `align_root_xy=true`, `ground_clamp_z=0.0`; ungeclampt `min_z_raw = -0.1608 m @ F44`, `37` Frames angehoben, max. `+0.1608 m`).
  - Entkoppelter Blend (`15` Frames, `F30..F44`, Smoothstep): Body-Blend **`8` Frames (`F30..F37`)**, Arm-Delay **`3` Frames (`F30..F32`)**, Arm-Blend **`12` Frames (`F33..F44`)**.
  - `gk_jump_short_goal_r`: aus `gk_jump_short_goal_l` gespiegelt (`.l↔.r`, `loc(-x,y,z)`, `quat(w,x,-y,-z)`) + Nach-Clamp über `c_root_master.x` auf **`27` Frames** (`F42, F48..F57, F59..F70, F73..F76`), max. **`+0.0139 m @ F48`** (`F1..F29` unverändert).
- **Vorher/Nachher (Reload-Verifikation):**
  - `gk_jump_short_goal_l`: `range=1..76`, `use_fake_user=True`, `min_z_baked = -0.0000 m @ F46`, `max_jump` all **`41.26°`** (`c_thumb1.r@F27`) / body **`31.91°`** (`c_hand_fk.r@F13`).
  - `gk_jump_short_goal_r`: `range=1..76`, `use_fake_user=True`, `min_z_baked = -0.0000 m @ F62`, `max_jump` all **`41.26°`** (`c_thumb1.l@F27`) / body **`31.91°`** (`c_hand_fk.l@F13`).
  - `goal_l F1..29` vs. `gk_jump_short_l F1..29`: **`0.000000 m / 0.0396°`** (`c_forearm_fk.l@F3`).
  - `goal_l F1` vs. `gk_idle F1`: **`0.0000 m / -0.00°`**; `goal_r F1` vs. `gk_idle F1`: **`0.2042 m`** (`c_pinky3.l`) / **`+0.67°`** (bekannte Original-Asymmetrie zwischen `gk_jump_short_l` und `gk_jump_short_r` / `gk_idle` in `player.blend`, kein Spiegel-Bug).
- **Rig-Zustand:** **`71` Actions** (`69` bisher + `2` neu), aktive Action **`gk_idle_ball`**, `0` temporäre Test-Actions.
- **Backups:**
  - Vorher: `C:\overturbo_backups\player_after_short_l_fix_2026-12-22.blend` (`227.358.018 Bytes`)
  - Nachher: `C:\overturbo_backups\player_after_short_goal_lr_2026-12-22.blend` (`238.598.856 Bytes`, byte-identisch zu `blender/player.blend`)
- **Re-Render nötig:** **`gk_jump_short_l`**, **`gk_jump_short_goal_l`**, **`gk_jump_short_goal_r`** (je 18 GK-Kits).

## 2026-12-22 — Polish-Fix `gk_jump_short_goal_l/r` (`F1..F6` Smooth-In & `F30..F39` Glättung)

- **Was:**
  - `gk_jump_short_goal_r` `F1..F6`: per Smoothstep weich von `gk_idle F1` (`t=0`) zu `gk_jump_short_goal_r F7` (`t=1`) eingeblendet (`goal_l F1` unverändert).
  - `gk_jump_short_goal_l` & `gk_jump_short_goal_r` `F30..F39`: endpunkt-fixierte iterative Quaternion-/Vektor-Glättung (`10` Durchgänge, `F29` & `F40` fest, `contact_frame=27` und `F40..F76` unberührt).
- **Vorher/Nachher:**
  - `goal_r F1` vs. `gk_idle F1`: `c_hand_fk.l/r = 0.000000 m / 0.0000°`, `max_pos = 0.003587 m` (`c_middle3.r`).
  - Max. Bone-Sprung `F30..F39` (identisch/gespiegelt für `_l` & `_r`): **`27.38° @ F31 → 17.39°`**, **`24.16° @ F36 → 16.42°`**, alle Frames in `F30..F39` jetzt **`≤ 17.92°`**.
  - `Player_01` `min_z`: `goal_l = -0.0000 m @ F46`, `goal_r = -0.0000 m @ F62` (kein Nach-Clamp nötig).
- **Rig-Zustand:** **`71` Actions**, aktive Action **`gk_idle_ball`**.
- **Backup vorher:** `C:\overturbo_backups\player_before_goal_lr_polish_2026-12-22.blend` (`238.598.856 Bytes`).
- **Re-Render nötig:** `gk_jump_short_goal_l`, `gk_jump_short_goal_r` (und weiterhin `gk_jump_short_l`).
