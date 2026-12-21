# SSOT Verifikations-Leitfaden & Test-Suiten

Dieses Dokument beschreibt, wie die funktionale, physikalische, visuelle und Asset-seitige Integrität der **OverTurbo Engine** verifiziert wird.

> **Wichtig:** In diesem Leitfaden stehen bewusst **keine festen Testzähler**. Der aktuelle Bestand wird jederzeit frisch über `pytest` erhoben (Referenz-Snapshot siehe `docs/ai_tech_briefing.md`).

---

## 1. Test-Ausführung

```powershell
# 1. Aktuelle Anzahl gesammelter Tests anzeigen (ohne Ausführung)
.\.venv\Scripts\python.exe -m pytest --collect-only -q

# 2. Komplette Headless-Python-Suite ausführen
.\.venv\Scripts\python.exe -m pytest -v --tb=short

# 3. Blender Headless Shader- & Kit-Suite (Blender-Pfad ggf. an lokale Version anpassen)
& "<PFAD_ZU_BLENDER>\blender.exe" "blender/player.blend" --background --python-exit-code 1 --python tests/test_face_mask_shader.py

# 4. Frischen Read-Only Code-Snapshot erzeugen (aktualisiert docs/ai_tech_briefing.md)
.\.venv\Scripts\python.exe tools/export_arch_briefing.py
```
