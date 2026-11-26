import json
import sys
from pathlib import Path

# ==============================================================================
# ANCHOR VALIDATOR
# ==============================================================================
# Dieses Skript prüft alle `anchors.json` Dateien im `assets/backgrounds`
# Verzeichnis und stellt sicher, dass alle für die jeweilige Ansicht
# benötigten Anker vorhanden und korrekt formatiert sind.
#
# Es dient als "Guard Rail", um Fehler zu verhindern, bevor sie die
# Render-Pipeline erreichen.
#
# Ausführung: python scripts/validate_anchors.py
# ==============================================================================

# Definiert die "Single Source of Truth" für benötigte Anker pro Ansichtstyp.
# Diese Anforderungen leiten sich direkt aus der Logik in `pipeline/core/pitch.py` ab.
REQUIRED_ANCHORS = {
    "side": [
        "corner_near_left",
        "corner_near_right",
        "corner_far_left",
        "corner_far_right",
    ],
    "goal_front": [
        "crossbar_left",
        "crossbar_right",
        "mid_circle",
        "goal_line",
        "corner_left",
        "corner_right",
    ],
    # Zukünftige Ansichtstypen können hier einfach hinzugefügt werden.
}

def validate_anchor_file(file_path: Path) -> list[str]:
    """Validiert eine einzelne anchors.json Datei und gibt eine Liste von Fehlermeldungen zurück."""
    errors = []
    view_name = file_path.parent.name

    try:
        with open(file_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        errors.append(f"Ungültiges JSON: {e}")
        return errors

    # 1. Prüfe Canvas
    if "canvas" not in data or not isinstance(data["canvas"], dict):
        errors.append("Fehlendes oder ungültiges 'canvas' Objekt.")
    elif "w" not in data["canvas"] or "h" not in data["canvas"]:
        errors.append("Dem 'canvas' Objekt fehlen 'w' oder 'h'.")

    # 2. Prüfe Anchors-Objekt
    if "anchors" not in data or not isinstance(data["anchors"], dict):
        errors.append("Fehlendes oder ungültiges 'anchors' Objekt.")
        # Weitere Prüfungen sind sinnlos, wenn das Hauptobjekt fehlt
        return errors

    # 3. Prüfe spezifische, benötigte Anker basierend auf dem Ansichtstyp
    anchor_keys_needed = []
    for view_type, keys in REQUIRED_ANCHORS.items():
        if view_type in view_name:
            anchor_keys_needed.extend(keys)

    if not anchor_keys_needed:
        print(f"  [INFO] Für Ansichtstyp '{view_name}' sind keine spezifischen Anker definiert. Überspringe Detailprüfung.")
        return errors

    for key in anchor_keys_needed:
        if key not in data["anchors"]:
            errors.append(f"Benötigter Anker fehlt: '{key}'")
        elif not isinstance(data["anchors"][key], dict) or "x" not in data["anchors"][key] or "y" not in data["anchors"][key]:
            errors.append(f"Anker '{key}' ist ungültig. Muss ein Objekt mit 'x' und 'y' sein.")

    return errors

def main():
    print("🚀 Starte Anker-Validierung...")
    base_dir = Path(__file__).resolve().parent.parent
    backgrounds_dir = base_dir / "assets" / "backgrounds"
    
    if not backgrounds_dir.is_dir():
        print(f"❌ Fehler: Verzeichnis '{backgrounds_dir}' nicht gefunden.")
        sys.exit(1)

    all_errors = {}
    anchor_files = list(backgrounds_dir.glob("*/anchors.json"))

    for file in anchor_files:
        print(f"  -> Prüfe: {file.relative_to(base_dir)}")
        errors = validate_anchor_file(file)
        if errors:
            all_errors[str(file.relative_to(base_dir))] = errors

    print("-" * 50)
    if not all_errors:
        print(f"✅ Erfolg! {len(anchor_files)} Anker-Dateien erfolgreich validiert.")
        sys.exit(0)
    else:
        print(f"❌ Validierung fehlgeschlagen! {len(all_errors)} Datei(en) mit Fehlern gefunden:")
        for file, errors in all_errors.items():
            print(f"\n[!] In Datei '{file}':")
            for error in errors:
                print(f"    - {error}")
        sys.exit(1)

if __name__ == "__main__":
    main()