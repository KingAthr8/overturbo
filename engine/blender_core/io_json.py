import json

def read_json(path):
    import json
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Fehler beim Parsen der JSON-Datei: {path}") from e