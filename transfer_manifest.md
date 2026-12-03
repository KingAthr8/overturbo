# OverTurbo — Transfer Manifest (Shadow PC Windows -> GitHub + Google Drive + Google Colab Linux/L4)

> **Erstellt am:** 2026-12-03 | **Modus:** 100 % zerstörungsfrei (keine bestehenden Projektdateien geändert oder gelöscht)  
> **Ziel-Architektur:**
> - **Privates GitHub-Repository:** Code, SSOT-JSON-Configs (`config/` + `leagues/**/configs/`), Tests & Docs (`6,13 MB`)
> - **Google Drive:** Unverzichtbare Binär-Assets (`.blend`, Heads/Texturen, Hintergründe, Audio, Badges, ML-Modell) (`~1,23 GB` Core; optional `+7,63 GB` bereits vorgerenderte Action-Sprites)
> - **Google Colab (Linux / NVIDIA L4):** Headless-Rendering & Compositing auf Linux

---

## 1. System- & Umgebungs-Audit (Shadow PC Ist-Stand)

| Komponente | Exakter Wert auf Shadow PC |
| :--- | :--- |
| **Blender Version** | **`Blender 5.3.0`** (Branch `blender-v5.3-release`, Commit `02f0899d78e3`, Build `2026-11-10 01:33:43`, Release Windows x64) |
| **Blender Pfad** | `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` |
| **Python Version (`.venv`)** | **`Python 3.11.9`** (`C:\overturbo\.venv\Scripts\python.exe`) |
| **Aktive Python-Pakete** | **89 Pakete** sauber exportiert in `requirements_shadow.txt` (ohne lokale `file:///`-Systempfade) |
| **FFmpeg** | via `PATH` / WinGet (`config/paths_config.json`: `"ffmpeg": "ffmpeg"`) |
| **Gesamtgröße Projektordner** | **`14.574,5 MB` (~14,23 GB)** inkl. `.venv`, `assets/actions` & Caches (`653.025` Dateien) |

---

## 2. Verzeichnis- & Größenanalyse

### 2.1 Top-Level-Verzeichnisse (`c:\overturbo`)

| Verzeichnis / Datei | Größe (MB) | Dateien | Ziel-Kategorie |
| :--- | ---: | ---: | :--- |
| `assets/` | `10.588,84 MB` | 595.551 | Gemischt (Core -> **Drive**, `actions/` -> **Optional Drive**, `broadcast_pack/cache/` & `heads/`-Duplikat -> **Ballast**) |
| `.venv/` | `2.320,81 MB` | 33.860 | **C) Ballast** (auf Linux/Colab neu installieren) |
| `scratch/` | `620,07 MB` | 915 | **C) Ballast** (Audits, Benchmarks, Temp-Frames) |
| `blender/` | `398,69 MB` | 7 | **B) Drive** (`player.blend` + `field.blend` + `mixamo_fbx/`; Backup optional) |
| `leagues/` | `288,94 MB` | 1.646 | **A+B) Hybrid:** `configs/**` -> **Git** (`0,34 MB`), `assets/heads/` + `assets/raw/` -> **Drive** (`288,60 MB`) |
| `output/` | `204,96 MB` | 182 | **C) Ballast** (temporäre Test-Render-Videos) |
| `data/` | `113,87 MB` | 20 | **C) Ballast** (`data/statsbomb_cache/`, neu ladbar) |
| `cache/` | `20,52 MB` | 61 | **C) Ballast** |
| `matchday/` | `17,08 MB` | 22 | **C) Ballast** (generierte Videos) |
| `jobs/` | `10,05 MB` | 156 | **C) Ballast** (generierte Batch-JSONs) |
| `engine/` | `5,93 MB` | 184 | **A) Git** (`2,71 MB` ohne `__pycache__`) |
| `.git/` | `5,06 MB` | 1.318 | Lokale Git-Historie |
| `tests/` | `4,59 MB` | 135 | **A) Git** (`0,98 MB` ohne `__pycache__`) |
| `api/` | `1,04 MB` | 9 | **A) Git** (`0,92 MB` ohne `__pycache__`) |
| `config/` | `0,88 MB` | 735 | **A) Git** (`0,76 MB` ohne `__pycache__`) |
| `tools/` | `0,29 MB` | 10 | **A) Git** (`0,16 MB` ohne `__pycache__`) |
| `docs/` | `0,25 MB` | 9 | **A) Git** |
| `.pytest_cache/`, `debug/`, Root-Dateien | `0,06 MB` | 13 | Root-Dateien (`pytest.ini`, `requirements*.txt`, `.gitignore`) -> **A) Git**; `.env` & Caches -> **NIE committen** |

### 2.2 Größte Dateitypen (ohne `.git/` & `.venv/`)

| Dateityp | Größe (MB) | Dateien | Herkunft |
| :--- | ---: | ---: | :--- |
| `.webp` | `7.048,10 MB` | 557.065 | Vorgerenderte 8-Way-Action-Sprites (`assets/actions/`) |
| `.png` | `3.876,02 MB` | 23.103 | UI-Cache (`1,75 GB`), Stadion-Hintergründe (`668 MB`), Club-Heads (`268 MB` × 2), Previews/Badges/Numbers |
| `.tga` | `528,87 MB` | 134 | Temporäre Benchmark-Frames unter `scratch/` |
| `.blend` | `397,15 MB` | 3 | `player.blend` (`194,47 MB`), `player_pre_mixamo_backup.blend` (`192,09 MB`), `field.blend` (`10,59 MB`) |
| `.mp4` | `203,40 MB` | 45 | Gerenderte Test-Videos (`output/`, `matchday/`) |
| `.json` | `143,20 MB` | 18.169 | `113,9 MB` StatsBomb-Cache, `28 MB` `cache_metadata.json` in `assets/actions/`, **`1,10 MB` echte Configs** |
| `.wav` / `.mp3` | `32,83 MB` | 111 | Stadion-/Broadcast-SFX & Audio (`assets/sfx/`, `assets/audio/`) |
| `.jpg` | `20,34 MB` | 538 | Spieler-Rohbilder (`leagues/*/*/assets/raw/`) |
| `.pyc` | `7,15 MB` | 176 | Python Bytecode (`__pycache__/`) |
| `.ttf` | `5,76 MB` | 18 | Fonts (`assets/fonts/impact.ttf` + Fonts in UI/Tools) |
| `.py` | `4,11 MB` | 186 | OverTurbo Quellcode |
| `.task` | `3,58 MB` | 1 | `assets/models/face_landmarker.task` (MediaPipe 478-Point Face Mesh) |
| `.fbx` | `1,53 MB` | 4 | `blender/mixamo_fbx/*.fbx` |

### 2.3 Drei-Kategorien-Aufteilung (Git vs. Google Drive vs. Ballast)

#### A) Code & SSOT-Configs -> Privates GitHub-Repository (**`6,13 MB`**, `1.401` Dateien)
- `engine/` (`2,71 MB`, 90 Dateien), `tests/` (`0,98 MB`, 64 Dateien), `api/` (`0,92 MB`, 7 Dateien)
- `config/` (`0,76 MB`, 669 Dateien), `leagues/bundesliga/*/configs/**` (**SSOT**, `0,34 MB`, 546 Dateien: 528 Spieler-JSONs + 18 Club-JSONs)
- `docs/` (`0,25 MB`, 9 Dateien), `tools/` (`0,16 MB`, 6 Dateien), Root-Configs (`requirements.txt`, `requirements_shadow.txt`, `pytest.ini`, `.gitignore`)

#### B) Unverzichtbare Binär-Assets -> Google Drive (**`~1.254,7 MB` / ~1,23 GB Core**, optional **`+7,63 GB`** fertige Action-Renders)
- **3D-Master & Rigs (`206,59 MB`):** `blender/player.blend` (`194,47 MB`, enthält Master-Rig + 29 Haar-Meshes + Face-Mask), `blender/field.blend` (`10,59 MB`), `blender/mixamo_fbx/` (`1,53 MB`)
- **SSOT-Club-Heads & Rohbilder (`288,60 MB`):** `leagues/**/assets/heads/` (`268,06 MB`, 544 gecroppte 1024×1024 Heads) + `leagues/**/assets/raw/` (`20,54 MB`, 556 Rohbilder für Re-Crops)
- **Stadion-Hintergründe (`668,49 MB`):** `assets/backgrounds/` (720 Dateien)
- **Compositing-, ML-, UI- & Audio-Assets (`~91,05 MB`):**
  - `assets/sfx/` (`29,19 MB`), `assets/props/` (`26,84 MB`), `assets/kits/` (`4,57 MB`), `assets/audio/` (`3,65 MB`)
  - `assets/models/face_landmarker.task` (`3,58 MB`), `assets/badges/` (`3,54 MB`), `assets/clubs/` (`3,13 MB`)
  - `assets/overlay/` (`2,27 MB`), `assets/numbers/` (`1,84 MB`), `assets/weather/` (`0,48 MB`), `assets/fonts/` (`0,20 MB`)
  - `assets/goal.png` + `assets/empty.png` (`0,05 MB`)
  - `assets/ui/hair_thumbs/` (`7,34 MB`), `assets/ui/hair_catalog_grid.png` (`1,16 MB`), `assets/ui/broadcast_pack/lower_third/` (`2,08 MB`), `assets/ui/broadcast_pack/scorebug/` (`1,10 MB`), `assets/ui/broadcast_pack/preview_sample.png` (`0,03 MB`)
- **Optional (separater Schalter `-IncludeRenderedActions` in `prepare_drive_export.ps1`):**
  - Bereits fertig gerenderte 8-Way-Action-Sprites unter `assets/actions/`: **`7.812,98 MB` (~7,63 GB, 574.796 Dateien)** — `bayer_leverkusen` (`2.396 MB`), `vfb_stuttgart` (`2.117 MB`), `werder_bremen` (`2.044 MB`), `bayern_muenchen` (`1.006 MB`), `mainz_05` (`196 MB`), `borussia_dortmund` (`54 MB`).

#### C) Regenerierbarer Ballast -> NICHT mitnehmen (**`~5,38 GB`** gespart!)
- `.venv/` (`2.320,81 MB`) — auf Linux/Colab neu aus `requirements_shadow.txt` bauen
- `assets/ui/broadcast_pack/cache/` (`1.745,54 MB`, 18.690 regenerierbare UI-Cache-Frames!)
- `scratch/` (`620,07 MB`) — lokale Audits, Benchmarks & `.tga`-Reste
- `assets/heads/` (`268,06 MB`) — exaktes Legacy-Mirror-Duplikat von `leagues/**/assets/heads/`
- `output/` (`204,96 MB`), `blender/player_pre_mixamo_backup.blend` (`192,09 MB`, optionales Backup), `data/statsbomb_cache/` (`113,87 MB`), `cache/` (`20,52 MB`), `matchday/` (`17,08 MB`), `jobs/` (`10,05 MB`), `__pycache__`/`.pytest_cache` (`7,19 MB`), `assets/kits_archive/` + `assets/preview/` + `assets/ui_preview/` (`2,72 MB`), `debug/` (`0,01 MB`)

---

## 3. Windows-zu-Linux-Kompatibilitäts-Scan (1.397 gescannte Dateien, ungepatcht)

> **Positiver Befund vorweg:** Alle **546 SSOT-JSONs** unter `leagues/` enthalten **0 Backslashes** (`\`). Auch `tools/hair_picker/server.py` und `engine/scripts/ligainsider_scout.py` enthalten **0 Windows-spezifische Pfade**.

### 3.1 Hartcodierte Windows-Pfade (`C:\`, `C:/`), `.venv\Scripts` & `.exe`-Aufrufe

| Datei | Zeile(n) | Befund / Code-Stelle | Linux/Colab-Auswirkung |
| :--- | :--- | :--- | :--- |
| `config/paths_config.json` | L5 | `"blender_exe": "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"` | **KRITISCH:** Auf Linux `blender` bzw. `/opt/blender-5.3.0-linux-x64/blender` per Env-Var (`OVERTURBO_BLENDER_EXE`) oder OS-Auto-Resolve auflösen |
| `config/paths_config.json` | L7 | `"ui_font": "C:/Windows/Fonts/bahnschrift.ttf"` | **KRITISCH:** Existiert auf Linux nicht -> Font ins Repo/Drive (`assets/fonts/`) bundlen oder Linux-Fallback (`/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf`) |
| `config/paths_config.json` | L59 | `"python_exe": ".venv/Scripts/python.exe"` | **KRITISCH:** Auf Linux `.venv/bin/python` bzw. `sys.executable` (Colab nutzt `/usr/bin/python3`) |
| `config/path_resolver.py` | L48, L59–L62 | `resolved["blender_exe"] = ext.get("blender_exe", "")` ohne `shutil.which("blender")`/Env-Fallback; FFmpeg-Fallback sucht `ffmpeg.exe` in `WinGet` & `C:/Program Files` | **HOCH:** `blender_exe`, `python_exe` & `ui_font` OS-unabhängig auflösen (`shutil.which` + Env-Override); FFmpeg nutzt bereits `shutil.which("ffmpeg")` auf L52 (funktioniert auf Linux!) |
| `engine/pipeline/resolvers/ui_resolver.py` | L333–335, L408–410, L502, L870, L1080–1082, L1204–1206, L1289 | 11× hartcodierte `"C:/Windows/Fonts/bahnschrift.ttf"` / `"C:/Windows/Fonts/arialbd.ttf"` (teilweise ohne `paths_cfg`-Nutzung!) | **HOCH:** Bricht Pillow/FFmpeg-Textrendering in Broadcast-Overlays auf Linux |
| `engine/pipeline/core/celebration_closeup.py` | L104–106 | `"C:/Windows/Fonts/bahnschrift.ttf"`, `"segoeuib.ttf"`, `"arialbd.ttf"` | **HOCH:** Font-Fallback-Liste um Linux/Asset-Fonts erweitern |
| `engine/pipeline/resolvers/lineup_timeline.py` | L194–196 | `"C:/Windows/Fonts/bahnschrift.ttf"`, `"segoeuib.ttf"`, `"arialbd.ttf"` | **HOCH:** Font-Fallback-Liste um Linux/Asset-Fonts erweitern |
| `engine/scripts/team_cropper.py` | L814 | `font_name = ImageFont.truetype("arialbd.ttf", 16)` | **MITTEL:** Auf Linux fehlt `arialbd.ttf` (nur Overview-Sheet betroffen; ggf. `try/except` prüfen) |
| `engine/scripts/generate_previews.py` | L165, L167 | `ImageFont.truetype("arialbd.ttf", 26)` / `15` | **MITTEL:** Auf Linux fehlt `arialbd.ttf` bei `_preview_core15.png` |
| `engine/scripts/generate_hair_catalog_image.py` | L241–242 | `ImageFont.truetype("arialbd.ttf", ...)` | **NIEDRIG:** Hilfsskript, Fallback auf DejaVuSans nötig |
| `engine/scripts/generate_kit_library.py` | L332–334, L529–531, L652 | `C:/Windows/Fonts/...` + hartcodiertes `Path("C:/Users/7uukkii/...")` (L652) | **NIEDRIG:** Offline-Generator-Skript |
| `engine/scripts/generate_stylized_badges.py` | L296–298, L463–465 | `C:/Windows/Fonts/bahnschrift.ttf`, `arialbd.ttf`, `segoeuib.ttf` | **NIEDRIG:** Offline-Badge-Generator |
| `engine/scripts/generate_numbers.py` | L13 | `"C:/tools/google_fonts/roboto/Roboto-VariableFont_wdth,wght.ttf"` | **NIEDRIG:** Offline-Nummern-Generator |
| `engine/scripts/project_action_anchors.py` | L41–43, L57 | Hartcodierte `Path("C:/Program Files/Blender Foundation/Blender 5.3/blender.exe")` etc. | **MITTEL:** Sollte `paths_config.json` / `shutil.which("blender")` nutzen |
| `engine/blender_core/webp_async_encoder.py` | L57–58 | Prüft `.venv/Scripts/python.exe` **und** bereits `.venv/bin/python` + `OVERTURBO_PYTHON_EXE` + `sys.executable` | **BEREITS LINUX-TAUGLICH** (Achtung: in `paths_config.json` zeigt `python_exe` aktuell auf `.venv/Scripts/python.exe`, was auf Linux nicht existiert -> fällt sauber auf `.venv/bin/python` bzw. `OVERTURBO_PYTHON_EXE` zurück; auf Colab `OVERTURBO_PYTHON_EXE=/usr/bin/python3` setzen!) |
| `engine/scripts/audit_hair_meshes.py` | L18–19 | Nur Docstring-Beispiel (`C:\overturbo\.venv\Scripts\python.exe`) | **INFO (harmlos)** |
| `engine/scripts/extract_head_uv_landmarks.py` | L16 | Nur Docstring-Beispiel (`C:\overturbo\.venv\Scripts\python.exe`) | **INFO (harmlos)** |
| `tests/test_lineup_framing_and_views.py`, `tests/test_paket_d_celebration_and_lineup.py`, `tests/test_paket_h1_live_ingest_hardening.py` | L116; L176, L269; L85 | Mock-`paths_cfg` mit `"C:/Windows/Fonts/bahnschrift.ttf"` | **NIEDRIG:** Nur Test-Fixtures |

### 3.2 Windows-spezifische APIs, Batch-Dateien & Shell-Abhängigkeiten

| Datei | Zeile(n) | Befund | Linux/Colab-Bewertung |
| :--- | :--- | :--- | :--- |
| `run_api.bat` | L1–10 | Windows-Batch (`%~dp0.venv\Scripts\python.exe`, `uvicorn`) | Für Linux durch `run_api.sh` ersetzen (oder direkt `uvicorn` starten) |
| `start_hair_picker.bat` & `tools/hair_picker/start_hair_picker.bat` | L1–5 | Windows-Batch (`python tools\hair_picker\server.py`) | Auf Colab nicht benötigt (lokales UI-Tool); Linux: `python3 tools/hair_picker/server.py` |
| `engine/scripts/batch_prerender_squad.py` | L33–38 | `if sys.platform == "win32": sys.stdout.reconfigure(...)` | **Sauber gekapselt** (No-Op auf Linux) |
| `engine/scripts/generate_previews.py` | L32–37 | `if sys.platform == "win32": ...` | **Sauber gekapselt** |
| `engine/blender_core/webp_async_encoder.py` | L320–326 | `if sys.platform == "win32": ...` | **Sauber gekapselt** |
| `engine/worker_composite_layers.py` | L42–97, L1849–1898 | FFmpeg NVENC (`h264_nvenc`), QSV, `libx264`-Fallback; Workaround für Windows-Laufwerksbuchstaben (`C\:`) in FFmpeg `drawtext`/`subtitles` | **Linux/Colab-Vorteil:** `h264_nvenc` funktioniert direkt auf Colab NVIDIA L4! Font-Pfad muss aber auf Linux zeigen. |
| `assets/clubs/logo/*.PNG` | — | Großbuchstaben-Endung `.PNG` (z. B. `borussia_dortmund.PNG`) | **Case-Sensitivity auf Linux:** `cmd_action.py` L321–328 prüft bereits `.png` und `.PNG`, andere Skripte im Auge behalten! |

*(Keine `.ps1`-Skripte im aktiven Repo-Code vorhanden; keine `os.startfile`, `ctypes.windll` oder `shell=True`-Aufrufe in Produktivskripten gefunden.)*

### 3.3 Aktuell genutzte Blender-CLI-Flags & Render-Pipeline-Parameter

| Skript | Zeile(n) | Aktuelle CLI-Flags / Formate | Hinweis für Google Colab (Linux / NVIDIA L4) |
| :--- | :--- | :--- | :--- |
| `engine/scripts/batch_prerender_squad.py` | L134–144, L698, L866–876 | `blender player.blend --background --factory-startup --gpu-backend vulkan` (Default: `vulkan`, optional `opengl`/`auto`), `-t <N>` (Default `0`=AUTO), `--workers 4` (Default `4`, Shadow-Empfehlung `8`), `image_format: "webp"`, `async_webp: True` (`TARGA` RLE -> Pillow WebP `q=80, m=1`) | **WICHTIG FÜR COLAB HEADLESS:** In einer reinen Headless-Linux-Container-Umgebung (ohne X11-Display) benötigt Blender 5.3 EEVEE entweder **Vulkan ICD (`--gpu-backend vulkan` + NVIDIA Vulkan ICD)** oder **EGL/OpenGL (`--gpu-backend opengl` / `xvfb-run`)**. Unbedingt 1-Frame-Smoke-Test mit `--gpu-backend vulkan` vs. `opengl` auf Colab L4 fahren! L4 hat **24 GB VRAM**, aber typischerweise **8–12 vCPUs** -> `--workers 6` bis `8` testen. |
| `engine/blender_core/render_frames.py` | L145, L216, L220 | `animation=True` pro Kamera; `TARGA` (RLE RGBA) -> `AsyncWebPEncoder` (Fallback: natives Blender `WEBP q80` / `PNG`) | Voll Linux-kompatibel sobald `OVERTURBO_PYTHON_EXE` gesetzt ist |
| `engine/commands/cmd_action.py` | L598–626 | `image_format: "webp"`, 1 persistenter `AsyncWebPEncoder` pro Spieler | Voll Linux-kompatibel |
| `engine/scripts/generate_previews.py` | L603, L615 | `--background --factory-startup`, `image_format: "png"` (kein `--gpu-backend`) | Voll Linux-kompatibel (Font-Fix in L165/L167 nötig) |
| `api/main.py` | L754, L1806, L1861–1864 | `--background --factory-startup`, `image_format: "webp"` | Voll Linux-kompatibel |
| `engine/scripts/audit_hair_meshes.py`, `extract_head_uv_landmarks.py`, `generate_hair_catalog_image.py`, `tools/import_mixamo_to_arp.py` | L543, L596, L197, L731 | `--background --factory-startup`, Ausgabe `PNG` | Voll Linux-kompatibel (nach `blender_exe`-Auflösung) |

---

## 4. Git-Vorbereitung & Größen-Check (Dry-Run)

### 4.1 Befund zur bestehenden `.gitignore`
Im Projekt-Root existiert bereits eine `.gitignore`. Da bestehende Dateien nicht verändert werden dürfen, wurde die bereinigte Migrations-Vorlage als neue Datei **[`.gitignore.migration`](file:///c:/overturbo/.gitignore.migration)** angelegt.

**Wichtige Entdeckung in der alten `.gitignore`:**
- Die bestehende `.gitignore` enthält `leagues/` (Zeile 16) — dadurch sind **alle 546 SSOT-Konfigurationsdateien** (`leagues/bundesliga/*/configs/**/*.json`) aktuell komplett aus Git ausgeschlossen!
- Außerdem fehlten `*.png`, `*.jpg`, `*.jpeg`, `*.zip` und `renders/` in der alten `.gitignore`.
- `.gitignore.migration` schließt alle Binärdateien und Caches strikt aus, schließt aber `leagues/**/assets/` gezielt aus und nimmt `leagues/**/configs/**/*.json` sauber mit ins Repo.

### 4.2 Git-Dry-Run-Ergebnis

| Variante | Dateien im Repo | Gesamtgröße | Dateien > 5 MB | Dateien 1–5 MB |
| :--- | ---: | ---: | :---: | :---: |
| Bestehende `.gitignore` (ohne SSOT `leagues/**/configs/`) | `855` | **`5,79 MB`** | **0** | **0** |
| **Neue `.gitignore.migration` (inkl. SSOT `leagues/**/configs/`)** | **`1.401`** | **`6,13 MB`** | **0** | **0** |

**Aufschlüsselung des sauberen Git-Payloads (`6,13 MB`):**
- `engine/`: `2,71 MB` (90 Dateien) | `tests/`: `0,98 MB` (64) | `api/`: `0,92 MB` (7) | `config/`: `0,76 MB` (669) | `leagues/` (SSOT-JSONs): `0,34 MB` (546) | `docs/`: `0,25 MB` (9) | `tools/`: `0,16 MB` (6) | Root + `assets/audio/custom/README.txt`: `0,01 MB` (9).
- **Dateitypen:** `.py` (`3,90 MB`), `.json` (`1,10 MB`), `.html` (`0,79 MB`), `.md` (`0,24 MB`), `.js` (`0,08 MB`), `.txt` (`0,02 MB`). **0 Binär-Ballast!**

*Aktivierung nach deiner Freigabe:* `Copy-Item .gitignore.migration .gitignore -Force`

---

## 5. Google-Drive-Export (`prepare_drive_export.ps1`)

Das neue Skript [`prepare_drive_export.ps1`](file:///c:/overturbo/prepare_drive_export.ps1) im Projekt-Root kopiert (niemals verschieben!) alle unverzichtbaren Binär-Assets sauber strukturiert nach `..\overturbo_drive_export\`:
- **Standard-Lauf (`~1,23 GB`):** `blender/player.blend`, `blender/field.blend`, `blender/mixamo_fbx/`, `leagues/**/assets/{heads,raw}/`, `assets/{backgrounds,sfx,props,kits,audio,models,badges,clubs,overlay,numbers,weather,fonts}`, `assets/{goal.png,empty.png}` sowie `assets/ui/{hair_thumbs,hair_catalog_grid.png,broadcast_pack/{lower_third,scorebug,preview_sample.png}}` (**ohne** `broadcast_pack/cache/` `1,75 GB`, **ohne** `.venv/`, **ohne** `assets/heads/`-Duplikat, **ohne** temporäre Einzel-Frames).
- **Optionale Schalter:** `-DryRun` (nur Größenprüfung), `-IncludeRenderedActions` (`+7,63 GB` bereits fertig vorgerenderte Bundesliga-Action-Sprites unter `assets/actions/`), `-IncludeBlenderBackup` (`+192 MB` `player_pre_mixamo_backup.blend`), `-Force` (ohne Rückfrage).
- **Status:** Erstellt, aber gemäß Anweisung **noch NICHT ausgeführt**.
