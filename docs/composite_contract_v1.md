# COMPOSITE_CONTRACT_V1

Minimaler stabiler Composite-Job für OverTurbo.

Ziel:
Ein JSON-Format, das eindeutig beschreibt, wie PNG-Sequenzen über
FFmpeg zu einem Video zusammengesetzt werden.

---

## 1. Root Felder

Pflicht:
```json
{
  "job_type": "composite",
  "fps": 30.0,
  "duration_sec": 6.0,
  "out_mp4": "C:/overturbo/output/render_output.mp4",
  "canvas": { "w": 2560, "h": 1440 },
  "bg": { "src": "assets/backgrounds/front_view/2.png" },
  "layers": []
}
```

Optional:
* `global_anchor`: `{ "x": float, "y": float }`
* `camera`: `{ "w": int, "h": int, "anim": { "pos": [], "zoom": [] } }`
* `ui_elements`: `[ { "type": "drawbox"|"overlay"|"drawtext", "x": str, "y": str, "enable": str, ... } ]`

---

## 2. Layers & SSOT Z-Index Layer Ordering

Ein Array von Objekten. Jedes Objekt beschreibt ein statisches oder animiertes Element (Player, Prop) in der Zeitleiste.

Pflicht-Felder pro Layer:
- `src` oder `png`: Quelle der Bilder (Single PNG oder Sequenz)
- `t_start` / `t_end`: Zeitfenster der Sichtbarkeit in Sekunden
- `z_index`: Exakte Render-Reihenfolge (SSOT-Standard):
  - `Z_SHOOTER = 4000`: Schütze & Anlauf-Spieler
  - `Z_BALL = 2900`: Flugball vor dem Torwart
  - `Z_WALL = 2500`: Mauer-Spieler
  - `Z_GK = 2000`: Torwart
  - `Z_BALL_IN_NET = 1900`: Ball im Netz (ab $t_{\text{goal}}$ bei Tor)
  - `Z_GOAL_FRAME = 1800`: Starre Torpfosten und Querlatte (`goal.png`)
  - `Z_NET = 1750`: Tornetz (`net.png` statisch bzw. `net_wobble/{zone}` bei Tor)
  - `Z_BALL_BEHIND = 1500`: Ball über das Tor hinweg an die Bande (`ueber_tor`)
  - `Z_BG = 100..1000`: Stadion & Rasen (`1.png`, `2.png`)
- `placement`: Basis-Skalierung, Anker-Art und optionale Projektionsdaten
- `anim`: Animationsdaten (Position, Rotation, Bounce)

### 2.1 FFmpeg Filter-Logik (Übersetzung im Worker)
- **Z-Ordering:** Die Layers werden vom Worker iterativ per `overlay`-Filterkaskade aufgebaut (`[bg][layer0]overlay...[out1]; [out1][layer1]overlay...`).
- **Zeitliche Sichtbarkeit:** `t_start` und `t_end` werden streng über den FFmpeg-Parameter `enable='between(t,START,END)'` im `overlay`-Filter gesteuert, um Renderzeit zu sparen und "Ghosting" zu vermeiden.
- **Komma-Freie Mathe-Ausdrücke:** Mathe-Strings für Position und Skalierung nutzen komma-freie Ausdrücke (z.B. Heaviside-Funktion `sgn(sgn(t-X)+1)`), um Verschachtelungs-Crashes im FFmpeg-Filterchain-Parser zu verhindern.

### 2.2 Placement & Projection (Y-Skalierung)
Steuert, wie der Layer im Raum steht und ob er perspektivisch skaliert wird (weiter hinten = kleiner).
```json
"placement": {
  "kind": "player_bg", 
  "scale_mul": 1.0,
  "use_projection_scale": true,
  "scale_from_y": {
    "axis": "y",
    "y_far": 766.5,
    "y_near": 1440.0,
    "scale_far": 0.5,
    "scale_near": 1.0,
    "clamp": true
  }
}
```

### 2.3 55° Affine Schatten-Projektion (`shadow_squash`)
Schatten werden aus den Alphamasken der Sprites erzeugt, um 55° nach unten-rechts gestaucht (`colorchannelmixer`, `scale`), auf den Rasen projiziert und in der Opazität an die Sonnenhöhe angepasst.

---

## 3. UI Overlays (Scorebug & Playerboard)

Für Spielzüge ist `bundesliga_creator` der Standard. Der animierte Scorebug wird aus
`assets/ui/broadcast_pack/scorebug/` zusammengesetzt: 90 Frames (3 Sekunden bei
30 fps), dynamisch eingefärbte Teamflügel, Vereinswappen und Team-Kürzel. Uhr und
Spielstand werden als Text darübergelegt; bei einem Tor wechselt der Spielstand
exakt bei `t_goal`. Der 1,5-sekündige Tor-Impuls und die animierte Bauchbinde
kommen aus demselben Pack. Im Hochformat sitzt der Scorebug zentriert oben, im
Querformat links oben.

Die Asset-Sequenzen werden mit
`python engine/scripts/generate_broadcast_ui_pack.py` erzeugt. Die Legacy-Option
`classic` verwendet weiterhin `assets/overlay/scoreboard.png` und
`config/ui/scoreboard.json` (781 × 365 px, oben links); diese Konfiguration ist
nicht der Standard für Spielzüge.

---

## 4. Camera (Regisseur)
Die Kamera wird als letzter Post-Processing-Schritt auf das fertige `canvas` angewendet. 
Sie definiert eine eigene Output-Auflösung (`w`, `h`) und bewegt/zoomt einen Viewport über das gesamte Canvas-Bild.

```json
"camera": {
  "w": 1920,
  "h": 1080,
  "anim": {
    "pos": [
      { "t": 0.0, "x": 960, "y": 540, "ease": "ease_in_out" },
      { "t": 5.0, "x": 1200, "y": 800, "ease": "ease_in_out" }
    ],
    "zoom": [
      { "t": 0.0, "zoom": 1.5, "ease": "linear" }
    ]
  }
}
```
**Wichtig:** 
* `zoom` darf nicht unter `1.0` fallen (Schutz im Code).
* Die Koordinaten werden im Worker automatisch geclampt, damit die Kamera den Rand des physischen `canvas` nicht verlässt.