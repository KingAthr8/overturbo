import json
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

try:
    import requests
except ImportError:
    class _RequestsResponse:
        def __init__(self, body, status=200):
            self._body = body
            self.status_code = status
            self.text = body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise urllib.error.HTTPError(None, self.status_code, "HTTP Error", None, None)

        def json(self):
            return json.loads(self._body)

    class _RequestsFallback:
        exceptions = types.SimpleNamespace(RequestException=Exception)

        def post(self, url, json=None, **kwargs):
            json_data = json
            data = json.dumps(json_data).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as res:
                body = res.read().decode("utf-8")
            return _RequestsResponse(body, status=res.getcode())

        def get(self, url):
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req) as res:
                body = res.read().decode("utf-8")
            return _RequestsResponse(body, status=res.getcode())

    requests = _RequestsFallback()

# Engine-Tools importierbar machen
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

def main():
    # Playbook aus Argument lesen, falls vorhanden
    if len(sys.argv) > 1:
        pb_name = sys.argv[1]
        if not pb_name.endswith(".json"):
            pb_name += ".json"
        playbook_path = BASE_DIR / "playbooks" / pb_name
    else:
        playbook_path = BASE_DIR / "playbooks" / "test_keeper_neuer.json"
        
    if not playbook_path.exists():
        print(f"❌ Fehler: Playbook {playbook_path.name} existiert nicht im Ordner 'playbooks'.")
        sys.exit(1)
    
    print(f"Lese Playbook: {playbook_path.name}")
    with open(playbook_path, "r", encoding="utf-8") as f:
        raw_pb = json.load(f)

    print("Sende Playbook an API (http://localhost:8000/api/v1/playbook)...")
    
    try:
        res = requests.post("http://localhost:8000/api/v1/playbook", json=raw_pb)
        res.raise_for_status()
        
        job_data = res.json()
        job_id = job_data.get("job_id")
        print(f"\n🚀 Job {job_id} erfolgreich eingereiht. Frage Status ab...")
        
        while True:
            time.sleep(2) # Warte 2 Sekunden
            status_res = requests.get(f"http://localhost:8000/api/v1/status/{job_id}")
            status_res.raise_for_status()
            
            data = status_res.json()
            if data["status"] == "success":
                print("\n🎉 === ERFOLG ===")
                print(f"Video URL: {data.get('video_url')}")
                break
            elif data["status"] == "error":
                print("\n❌ === RENDER FEHLER ===")
                print(data.get("detail"))
                break
            else:
                step_msg = data.get("step", "Rendert...")
                print(f"⚙️  {step_msg:<60}", end="\r")
                
    except requests.exceptions.RequestException as e:
        print(f"\n❌ Fehler beim API-Aufruf: {e}")
        if e.response is not None:
            print("Server-Antwort:", e.response.text)

if __name__ == "__main__":
    main()