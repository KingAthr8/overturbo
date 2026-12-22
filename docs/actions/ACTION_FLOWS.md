# Action Flows

Kurze Entscheidungs-Übersicht der wichtigsten Action-Verzweigungen im Code. Details zu Frames, Hubs und Ball-Flags stehen im auto-generierten [ACTION_CATALOG.md](ACTION_CATALOG.md).

## 1. GK Flanke / Cross (`engine/pipeline/resolvers/gk_resolver.py::_resolve_cross_goalkeeper`)

| Fall | Bedingung | Ablauf | Ball |
|---|---|---|---|
| **Catch** | `is_catch = (gk_behavior == "catch" and not is_goal_scored)` | `gk_jump_catch_r/l` komplett (`1..98`) + Freeze auf `jump_end_frame` (`98`) | Ball wird gehalten (`gk_jump_catch_*.json` nutzt `"blender_action": "gk_jump_l/r"`) |
| **Block** | `not is_catch and not is_goal_scored` *(uncommitted Stand 2026-12-22)* | `gk_jump_r/l` komplett (`1..98`, inkl. Aufsteh-Phase) + Freeze auf `jump_end_frame` (`98`), **kein** `roll_to_sit` | ballfrei (`ball_required: false`, `supports_ball: false`) |
| **Goal** | `is_goal_scored` | `gk_jump_r/l` bis `contact_frame` (`34`) → `roll_to_sit_right/left` (`start_frame=35..85`) + Boden-Freeze | ballfrei |

## 2. GK Mitte Hoch (`engine/pipeline/resolvers/gk_resolver.py::resolve_goalkeeper`, `GK_MIDDLE_HIGH`)

Deterministische Seitenwahl (`_mh_side` in `{"l", "r"}`): `ball_tx - gk_base_x` (Schwelle `5.0`, sonst Tie-Breaker `ball_sx` / `striker_pos.x`, Fallback `"l"`).

| Fall | Bedingung | Ablauf | Status |
|---|---|---|---|
| **Catch** | `gk_behavior == "catch" and not is_goal_scored` | `gk_jump_short_catch_l/r` (`1..83`, `contact_frame=27`) → `end_hub: HUB_GK_BALL` | *uncommitted JSON-Fix + Seitenwahl 2026-12-22* |
| **Parade / Block** | `not is_catch and not is_goal_scored` | `gk_jump_short_l/r` (`1..83`, stehend & ballfrei, **kein** `gk_falling`) | *uncommitted Fix 2026-12-22* |
| **Goal** | `is_goal_scored` | `gk_idle` → `gk_jump_short_goal_l/r` (`1..76`, `contact_frame=27`, `end_hub: GROUND_SIT`, **kein** direktes `gk_falling`) + Freeze auf `76` | *uncommitted Fix 2026-12-22* |

## 3. GK Flach / Lupfer / Querpass

- **`engine/pipeline/resolvers/gk_resolver.py::_resolve_chip_goalkeeper` (Chip / Lupfer / Panenka):** wählt je nach Seite `gk_block_short_r/l` (fest `frame_end=60`) oder zentral `gk_falling` (fest `frame_end=69`) + Boden-Freeze. Aktuell **kein** `is_goal_scored`/Block-Zweig.
- **`engine/pipeline/resolvers/gk_resolver.py::_resolve_rush_out_goalkeeper` (Rush / Querpass):** Phase 1 `fast_run`, Phase 2 je nach `pass_dx` fest `gk_block_short_r/l` (`frame_end=60`) oder `gk_falling` (`frame_end=69`) + Boden-Freeze. Aktuell **kein** `is_goal_scored`/Block-Zweig.

## 4. Weitere `gk_jump_short_r/l`-Stellen (`engine/pipeline/resolvers/gk_resolver.py`)

- `resolve_goalkeeper` (Rush-Out / Abwehr ohne Catch): `gk_jump_short_r/l` ballfrei mit `start_frame=16..83` (kein Schnitt auf `gk_falling`).
- `_GK_POV_SIGN`: zentrale Vorzeichen-Zuordnung für alle `gk_jump_short_*`-Varianten.

## 5. Open Play Tackle (`engine/pipeline/resolvers/open_play/sequence.py::_pad_actor_tail_actions`)

- **Ausschließlich `ground_freeze`:** `get_tackled` friert auf `start_frame=49` / `freeze_frame=49` am Boden ein (`get_up` entfernt am `2026-12-22`).

## 6. Ball-Ownership & `contact_frame`

- Die 3D-Handball-Sichtbarkeit wird zentral in `engine/commands/cmd_action.py::_configure_action_balls` gesteuert.
- Maßgeblich sind `BALL_HOLD_ACTIONS` (aufgelistet in [ACTION_CATALOG.md](ACTION_CATALOG.md)), `supports_ball`/`ball_required` und `timing.contact_frame` (nur für GK-Actions wird das `CHILD_OF`-Handball-Objekt `ball` aktiviert; Outfield-Actions mit fehlendem `contact_frame` wie `fakeshoot_l/r` lösen keinen GK-Handball mehr aus).
