# Ball-Physik, Torwart-Kinetik & Spielfeld-Geometrie: Architektur-Vertrag

Dieses Dokument beschreibt die Single Source of Truth (SSOT) Architektur für alle mathematischen und physikalischen Modelle der **OverTurbo Engine**.

---

## 1. Zentrale Steuerzentralen (`config/`)

Alle physikalischen Eigenschaften und Anker sind strikt in versionierten JSONs hinterlegt:

1. **`config/goal_targets.json`**:
   - Subpixel-Bildschirmkoordinaten für Pfosten, Lattenkreuze, Torlinien-Center (`mid goalline`) und Netztiefen.
   - Referenz: Linker Pfosten $X=1090.5$, Rechter Pfosten $X=1468.0$, Querlatte $Y=547.5$, Torlinie $Y=705.5$ (Breite $377.5\text{px}$, Höhe $158.0\text{px}$, Aspekt $2.39:1$).
2. **`config/gk/gk_physics.json`**:
   - Spawn-Anker, Lande-Anker, Sprungweiten (`catch_block_jump_distance_px = 170.3px`), Goal-Dive Ratio (`0.50`), Save-Modulation (`0.35`).
3. **`config/engine/ball_and_shots.json`**:
   - `ball_render_defaults`: Basis-Skalierung (`scale_mul: 0.1302`), Schattenwurf, Tiefenprojektion.
   - `trajectories`: Flugkurven-Definitionen (`curveshoot`, `power`, `chip`, `dipper`, `header`, `scissor_kick`).
   - `post_goal_bounce`: 4-Phasen Netzeinschlag- und Rasen-Rebound-Parameter.
   - `block_out_of_bounds`: Parabelbogen und Banden-Aufprall für Paraden ins Toraus.
4. **`config/pitch_anchors.json`**:
   - 11 reale Spielfeld-Bodenanker, 3D-Homographie-Matrix (`DYNAMIC_INV_MATRIX`) und Seitenlinien-Padding.

---

## 2. Entkopplung von Ball-Skalierung & Tiefe

Die perspektivische Skalierung des Balls richtet sich **zu 100 % nach der Spielfeldtiefenkoordinate ($Y_{\text{ground}}$)**. 
- Die vertikale Flughöhe $Z$ (Parabelbogen) beeinflusst rein die visuelle Y-Bildschirmposition (`ys = ys_base - total_height_z`), verändert aber **niemals** die Ballgröße `scale`.
- In `front_view` wird dies über die native FFmpeg-Projektion `scale_from_y` gesteuert, die auf das Keyframe-Attribut `"ground_y"` zugreift.
- Ball-Durchmesser im Bild ist synchron zum Spieler kalibriert:
  $$\text{scale\_mul} = \frac{132.0\,\text{px (Blender-Ball)}}{1014.0\,\text{px (Sprite)}} = 0.1302$$

---

## 3. Torwart-Kinetik & Paraden-Physik (`gk_resolver.py`)

### 3.1 Symmetrische 11-Frame Flugkurve (`gk_jump_l/r`)
- **Phase 1: Absprung (Frame 23 / $0.767\text{s}$)**: Bis Frame 22 fester Stand am Rasen, ab Frame 23 Lösungsphase.
- **Phase 2: Scheitelpunkt / Ballkontakt (Frame 34 / $1.133\text{s}$)**: Exakt 11 Frames Flug bis zum Scheitelpunkt / Ballfang.
- **Phase 3: Abstieg & Landung (Frame 45 / $1.500\text{s}$)**: Exakt 11 Frames bis zur Landung am Bodenanker.
- **Geerdetes `roll_to_sit`**: Beim Gegentor (Goal Dive) erfolgt der Schnitt vor Frame 34 nahtlos in `roll_to_sit`. Die Translationsroute stoppt exakt bei $t=0.500\text{s}$ (aufgerichtete Sitzpose), sodass der Keeper nicht über den Rasen schlittert.

### 3.2 Save-Target-Modulation & 2D-Torgeometrie (`GoalBasis2D`)
Im Profifußball entsteht eine Parade, weil der Schuss nicht millimetergenau im Knick einschlägt:
- **Tore (`is_goal: True`)**: Treffen exakt das gewählte Target (z.B. Lattenkreuz $1438.0 / 572.0$).
- **Torwartecke**: Bleibt voll im Knick (Keeper steht bereits dort und fischt den Ball heraus).
- **Weite Ecke bei Parade (`is_goal: False`)**:
  - In `front_view`: $ball\_tx$ rückt um $35\,\%$ Richtung Tormitte ein (`far_corner_save_inward_ratio: 0.35`), $ball\_ty$ senkt sich um $35\,\%$.
  - In `side_view`: Da die Torlinie hier diagonal im Raum verläuft (`left_post_goalline` $\leftrightarrow$ `right_post_goalline`), projiziert die Klasse `GoalBasis2D` gehaltene Schüsse entlang der realen 2D-Torlinienbasis:
    $$P(u) = P_{\text{left}} + u \cdot (P_{\text{right}} - P_{\text{left}})$$
    Der modulierende Inward-Shift verschiebt den Treffpunkt auf der echten diagonalen Torlinie Richtung Tormitte ($u \to 0.5$) und verhindert, dass Torwart und Ball außerhalb des Tors landen.

### 3.3 2D-Torwart-Kinetik & Diagonale Hechtsprünge in `side_view`
- In `front_view` hechtet der Keeper lateral entlang der X-Achse bei konstantem $Y$.
- In `side_view` berechnet `get_goalline_slope_dx_dy(bg_ctx, is_away_goal)` die reale 2D-Neigung der Torlinie.
- Der Keeper hechtet synchron in X und Y:
  $$\Delta Y_{\text{landing}} = \Delta X_{\text{landing}} \cdot \frac{dy}{dx}$$
  Sein Hand- und Fanganker trifft bei $t_{\text{goal}}$ mit $0.000\,\text{px}$ Abweichung auf $(ball\_tx, ball\_ty)$.

### 3.4 Keeper Freeze Rule (0.000 px Drift)
Für alle Choreographien und Resolver gilt verbindlich:
- Der Torwart friert am Ende immer exakt im letzten Frame der Catch-/Block-Aktion ODER der Folgeaktion ein (dynamisch geladenes `frame_end` als `start_frame`).
- Während der Freeze-Frames gibt es keinerlei Verschiebung auf der X- oder Y-Achse (Position bleibt absolut konstant auf dem Landing-Wert, $0.000\,\text{px}$ Drift).

---

## 4. Kinetik nach Toren & Paraden (`shot_resolver.py`)

### 4.1 Das 4-Phasen-Toreinschlags- & Rebound-Modell (`post_goal_bounce`)
1. **Phase 1: Netzkissen & Dämpfung ($t_{\text{cush}} = 0.16\text{s}$)**: Ball federt im elastischen Tornetz ein, gedämpfte X-Schwingung, verliert Vorwärtsenergie.
2. **Phase 2: Schwerkraft-Fall ($t_{\text{fall}} = 0.12\dots 0.42\text{s}$)**: Beschleunigter freier Fall am Netz entlang ($z = h_{\text{drop}} \cdot (1 - p_f^{1.8})$) bis zum Rasen im Tor (`ys_base = ball_ty_low` $\approx 686.0\dots 706.5\text{px}$ in `front_view`).
3. **Phase 3: Doppelter Rasen-Rebound**:
   - **Bounce 1 ($t_{b1} = 0.30\text{s}$)**: Rebound vom Rasen ($h_{b1} \approx 18\dots 24\text{px}$ bei Hochschüssen, $6\text{px}$ bei Flachschüssen).
   - **Bounce 2 ($t_{b2} = 0.20\text{s}$)**: Gedämpfter Nachhüpfer ($h_{b2} \approx 6\dots 8\text{px}$).
4. **Phase 4: Ausrollen & Ruhelage**: Reibungsverzögerung bis zur stabilen Ruhelage direkt auf dem Rasen im Tornetz ($z = 0$).
   - In `side_view`: Rollrichtung verläuft physikalisch korrekt tiefer ins Tornetz hinein (Home Goal links: $dx \le 0$; Away Goal rechts: $dx \ge 0$).

### 4.2 Block-Kinetik ins Toraus & Rebounds (`block_out_of_bounds`)
- **Neben das Tor (`neben_tor`)**:
  - `front_view`: Ball fliegt am Pfosten vorbei zur Seitenbande ($Y_{\text{ground}} = 685.0\text{px}$), springt mit Doppel-Bounce auf und rollt zur Ruhe an die Bande ($X_{\text{rest}} = 920.0$ links / $1640.0$ rechts).
  - `side_view`: Lokale Verankerung am aktiven Tor (Home Goal: $X \approx 30\dots 55$; Away Goal: $X \approx 2505\dots 2520 > 2400$).
- **Über das Tor (`ueber_tor`)**: Ball steigt über die Querlatte ($pop_{\text{height}} = 52\text{px}$), wechselt auf $Z=1500$ (hinter Torrahmen & Netz) und landet an der Hintertor-Barriere ($Y_{\text{ground}} = 644.0\text{px}$ in `front_view` bzw. hinter der jeweiligen Torauslinie in `side_view`).
- **Ins Feld (`ins_feld`)**: Rebounds ohne expliziten Rebound-Anker landen in `side_view` zuverlässig auf dem Rasenband ($y \in [944.0, 1317.0]$) und nicht im Tribünenbereich.

---

## 5. Spielfeld-Homographie & Koordinaten-Räume

OverTurbo trennt strikt zwischen zwei Koordinatenwelten:
1. **Logical Pitch (Meter)**: Euklidische $105\text{m} \times 68\text{m}$ Fläche mit Nullpunkt in der Spielfeldmitte ($X: -52.5\dots +52.5$, $Y: -34\dots +34$).
2. **Screen Space (Pixel)**: $2560 \times 1440$ perspektivisch verzerrtes Bild.
3. **11-Punkte Homographie ([`pitch.py`](file:///c:/overturbo/engine/pipeline/core/pitch.py))**:
   - Basiert auf realen sichtbaren Platzmarkierungen (Torlinie, 5.5m, 11m-Punkt, 16.5m-Linie, Mittelkreis, Mittellinie).
   - Mittlere Reprojektionsabweichung $< 2.5\text{px}$, Genauigkeit $< 0.08\text{m}$.
   - Erlaubt verlustfreie Transformation zwischen Sichten (`screen_to_logical` $\leftrightarrow$ `logical_to_screen`).

---

## 6. Universelle 90°-Kamera-Rotationsmatrix

Für Perspektiven-Wechsel zwischen `front_view` und `side_view`:

$$\text{CAM\_ROTATE\_LEFT} = \begin{cases} 
\text{CAM\_back} & \longrightarrow \text{CAM\_side\_left} \\ 
\text{CAM\_side\_left} & \longrightarrow \text{CAM\_front} \\ 
\text{CAM\_front} & \longrightarrow \text{CAM\_side\_right} \\ 
\text{CAM\_side\_right} & \longrightarrow \text{CAM\_back} 
\end{cases}$$

Zentrale Funktion: `rotate_cam_view(canonical_front_view, view_id)` in [`playbook_helpers.py`](file:///c:/overturbo/engine/pipeline/playbook_helpers.py).
