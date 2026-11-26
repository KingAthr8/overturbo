# OVERTURBO — RULES: Architecture & Truth Model v2

## Zweck
Diese Regeln definieren, **wo welche Wahrheit lebt**. Das sorgt für saubere Logik,
verhindert doppelte Wahrheiten und macht das System wartbar und erweiterbar.

---

# 1. Kernprinzipien

## Die 3-Sphären-Architektur (Strict MVC)
- **`api/` (Controller):** Nimmt Jobs an, queued sie und streamt Statusmeldungen. Keine Rendering-Logik.
- **`pipeline/` (Brain/Model):** Reine Python-Logik, Mathe, JSON-Parsing. Hier lebt die Single Source of Truth für "Was passiert wann und wo". Niemals `bpy` (Blender) oder `subprocess(FFmpeg)` importieren!
- **`engine/` (Muscle/View):** Bekommt klare JSON-Befehle und führt sie aus. Rendert FFmpeg-Videos aus Sprites. Keine Playbook-Logik im Render-Worker!

## Logical Pitch (Nie wieder Pixel-Magie)
Playbooks und Resolver arbeiten mit logischen 2D-Metern (X: -100 bis +100, Y: -65 bis +65) und SSOT Bildschirm-Ankern.
Es werden **niemals** absolute Pixelwerte (z.B. `x: 740.0`) in Playbooks hardcodiert! 
Die Übersetzung in die 2.5D-Pixel-Welt (inkl. perspektivischem Fan-Out) passiert über `pipeline/core/pitch.py` (`logical_to_screen`) und Anker-JSONs (`goal_targets.json`, `pitch_anchors.json`).

## Striktes SSOT-Verhalten (Kein Fallback-Raten)
- Alle Action-Anker (`contact_anchor`, `start_anchor`) und `contact_frame` müssen aus den Action-JSONs (`config/actions/*.json`) gelesen werden.
- Fehlt ein Anker, darf die Engine **keine Fallback-Dictionaries rufen oder Schätzwerte einsetzen**, sondern muss sofort einen expliziten `[SSOT_ERROR]` `ValueError` werfen.

---

# 2. Die Wahrheitstabellen: Wer entscheidet was?

| Eigenschaft | Wo definiert? | Wer liest es? | Wer darf es ÄNDERN? |
|---|---|---|---|
| Spieler-Färbung (Trikot/Haut) | `config/clubs/*.json` | `engine/worker_composite_layers.py` | UI / API-Request |
| Ball-Flugbahn & Zenith | `config/engine/ball_and_shots.json` | `shot_resolver.py` | Physik-Engineer |
| Torwart-Choreografie & Landung | `config/gk/gk_physics.json` & `goal_targets.json` | `gk_resolver.py` | Physik-Engineer |
| Schützen-Impact & Anlauf | `config/actions/*.json` | `get_shooter_placement()` | Blender/Anker-Tool |
| Mauer-Position (9.15m & Near Post) | `freekick_timeline.py` / `freekick_timing.json` | `freekick_timeline.py` | Playbook-Resolver |
| Scoreboard-Position & Schriftgrößen | `config/ui/scoreboard.json` | `ui_resolver.py` | UI-Designer |
| Seitenlinien-Padding (`sideline_padding`) | `config/pitch_anchors.json` | `calculate_sideline_target_x()` | Pitch-Config |

---

# 3. Der UI-Engine Vertrag (Anti-Bug Rules)

1. **Pydantic auf "Strict Mode" (Kein stummes Ignorieren)**:  
   Pydantic-Modelle in `playbook_models.py` ignorieren keine unbekannten Felder stumm, sondern werfen sofort HTTP 422 Validierungsfehler bei Tippfehlern.
2. **Radikales Payload-Logging (API Eingang)**:  
   `api/main.py` loggt das empfangene Playbook-Payload unmittelbar nach Erhalt.
3. **Single Source of Truth für API-Felder**:  
   Frontend (`api/index.html`) und Backend (`playbook_models.py`) sprechen exakt dieselbe Nomenklatur.
4. **Engine-Regel: "Payload gewinnt immer!"**:  
   Wenn die UI explizite User-Daten schickt (z.B. `click_x` und `click_y`), respektiert die Engine diese exakten Werte.