"""
Paket L2.10 Offline-Testsuite (`tests/test_paket_l2_10_ligainsider_scout.py`):
  1. Strikt SSOT: keine Reads/Writes auf `config/players`, `config/clubs`, `assets/clubs`, `assets/heads`.
  2. `resolve_player_id`: Mehrwort-Nachnamen (`danny-da-costa` -> `da_costa` bei existierendem `da_costa.jpg`),
     Umlaute (`koenigsdoerffer`), und Namenskollision (`seen_ids` -> `vorname_nachname` + Warnung).
  3. Platzhalter-Filter (URL-Keywords & graue Dummy-Silhouette ~13 KB) + Retry/Backoff (429/503/URLError)
     + vollstaendiger Fehler- & Statistik-Report.
  4. `scout_club` mit `--crop` -> `process_portrait(..., align_mode="elastic", preserve_hair=True)`,
     `--no-crop` -> sicherer Metadaten-Sync ohne Ueberschreiben manueller Picker-Werte,
     `--no-lineup` & `--clubs` CLI-Parsing.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.scripts import ligainsider_scout as scout


def _make_jpeg_bytes(color_mode: str = "portrait", size: tuple[int, int] = (256, 256)) -> bytes:
    """Erzeugt valide Test-JPEG-Bytes (> 2 KB): farbiges Hautton-Portraet oder graue Silhouette."""
    w, h = size
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    if color_mode == "portrait":
        # Warmes Hautton-Oval + farbiges Trikot -> klare Chroma wie echtes Studiofoto
        arr[40:170, 64:192] = (218, 168, 134)
        arr[170:250, 30:226] = (200, 25, 35)
    elif color_mode == "silhouette":
        # Rein graue Dummy-Silhouette auf weissem Grund (R == G == B)
        arr[40:180, 64:192] = (175, 175, 175)
        arr[180:250, 36:220] = (155, 155, 155)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _profile_html(name: str, img_url: str, number: int = 10, height: str = "1,85", pos: str = "Mittelfeld", foot: str = "Links") -> bytes:
    return (
        f"<html><head><title>{name}: Steckbrief</title></head><body>"
        f'<div class="player_photo_holder"><img src="{img_url}" /></div>'
        f"<strong>Trikotnummer:</strong> <small>{number}</small>"
        f'<span itemprop="height">{height}</span>'
        f"<strong>Position:</strong> <small>{pos}</small>"
        f"<strong>Starker Fuß:</strong> <small>{foot}</small>"
        f"</body></html>"
    ).encode("utf-8")


def test_l2_10_resolve_player_id_multiword_umlauts_and_collisions(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(scout, "REPO_ROOT", tmp_path)

    raw_dir = tmp_path / "leagues" / "bundesliga" / "mainz_05" / "assets" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Manuell benannte Datei `da_costa.jpg` in SSOT assets/raw/
    (raw_dir / "da_costa.jpg").write_bytes(b"fake-jpg")

    # Legacy-Datei unter config/players/ darf NICHT mehr beruecksichtigt werden!
    legacy_p = tmp_path / "config" / "players" / "mainz_05" / "costa.json"
    legacy_p.parent.mkdir(parents=True, exist_ok=True)
    legacy_p.write_text("{}", encoding="utf-8")

    # 1. Mehrwort-Nachname erkennt bestehendes `da_costa.jpg` (nicht `costa`!)
    assert scout.resolve_player_id("danny-da-costa", "mainz_05", "bundesliga") == "da_costa"

    # 2. Umlaute sauber ueber clean_player_name normalisiert
    assert scout.resolve_player_id("ransford-königsdörffer", "hamburger_sv", "bundesliga") == "koenigsdoerffer"
    assert scout.resolve_player_id("ransford-koenigsdoerffer", "hamburger_sv", "bundesliga") == "koenigsdoerffer"

    # 3. Kollision zweier identischer Nachnamen -> automatischer Fallback auf vorname_nachname + [WARN]
    seen = set()
    p1 = scout.resolve_player_id("felix-nmecha", "borussia_dortmund", "bundesliga", seen_ids=seen)
    seen.add(p1)
    p2 = scout.resolve_player_id("lukas-nmecha", "borussia_dortmund", "bundesliga", seen_ids=seen)
    out = capsys.readouterr().out
    assert p1 == "nmecha"
    assert p2 == "lukas_nmecha"
    assert "[WARN] Namenskollision" in out


def test_l2_10_placeholder_filters_and_http_retry_backoff(tmp_path: Path, monkeypatch):
    # 1. URL-Platzhalter-Erkennung
    assert scout.is_placeholder_image_url("https://cdn.ligainsider.de/images/player/dummy_player.jpg") is True
    assert scout.is_placeholder_image_url("https://cdn.ligainsider.de/images/default-silhouette.png") is True
    assert scout.is_placeholder_image_url("https://cdn.ligainsider.de/images/no_image.jpg") is True
    assert scout.is_placeholder_image_url("https://cdn.ligainsider.de/images/player/team/large/kane.jpg") is False

    # 2. Graue Silhouette (~13 KB ohne Farbe) wird abgelehnt, farbiges Portraet akzeptiert
    sil_bytes = _make_jpeg_bytes("silhouette")
    port_bytes = _make_jpeg_bytes("portrait")
    is_ph_sil, reason_sil = scout.is_placeholder_image_bytes(sil_bytes)
    is_ph_port, reason_port = scout.is_placeholder_image_bytes(port_bytes)
    assert is_ph_sil is True and "monochrome_silhouette" in reason_sil
    assert is_ph_port is False and reason_port == "ok"

    # 3. Retry-Verhalten bei 429 & 503 mit exponentiellem Backoff (3. Versuch erfolgreich)
    attempts = {"n": 0}
    sleeps: List[float] = []

    def fake_urlopen(req, timeout=15):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)
        if attempts["n"] == 2:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
        return _FakeResponse(port_bytes)

    monkeypatch.setattr(scout.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(scout.time, "sleep", lambda s: sleeps.append(float(s)))

    dest = tmp_path / "kane.jpg"
    ok, reason = scout.download_binary(
        "https://cdn.ligainsider.de/images/player/team/large/kane.jpg",
        dest,
        retries=3,
        backoff_seconds=(1.0, 2.0, 4.0),
    )
    assert ok is True and reason == "ok"
    assert dest.is_file() and dest.read_bytes() == port_bytes
    assert attempts["n"] == 3
    assert sleeps == [1.0, 2.0]

    # 4. Graue Silhouette landet NICHT auf der Platte
    monkeypatch.setattr(scout.urllib.request, "urlopen", lambda req, timeout=15: _FakeResponse(sil_bytes))
    bad_dest = tmp_path / "haidara.jpg"
    ok_sil, reason_dl = scout.download_binary(
        "https://cdn.ligainsider.de/images/player/team/large/haidara.jpg",
        bad_dest,
        retries=2,
        backoff_seconds=(0.0,),
    )
    assert ok_sil is False and reason_dl.startswith("placeholder_content:")
    assert not bad_dest.exists()


def test_l2_10_scout_club_ssot_only_elastic_crop_and_metadata_preservation(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(scout, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(scout.time, "sleep", lambda _s: None)

    club = "mainz_05"
    club_root = tmp_path / "leagues" / "bundesliga" / club
    raw_dir = club_root / "assets" / "raw"
    players_dir = club_root / "configs" / "players"
    raw_dir.mkdir(parents=True, exist_ok=True)
    players_dir.mkdir(parents=True, exist_ok=True)

    # Bestehender Spieler `da_costa` mit manuellen Picker-Werten (muessen erhalten bleiben!)
    portrait_bytes = _make_jpeg_bytes("portrait")
    silhouette_bytes = _make_jpeg_bytes("silhouette")
    (raw_dir / "da_costa.jpg").write_bytes(portrait_bytes)
    (players_dir / "da_costa.json").write_text(
        json.dumps(
            {
                "player_id": "da_costa",
                "club_id": club,
                "number": 0,
                "height_cm": 0,
                "role": "",
                "body_type": "muscular",
                "render_tier": "core_15",
                "hair": {"type": "short_1", "tint_hex": "#111111"},
                "face_texture": "leagues/bundesliga/mainz_05/assets/heads/da_costa.png",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    squad_html = (
        '<a href="/danny-da-costa_101/">Danny da Costa</a>'
        '<a href="/kaishu-sano_102/">Kaishu Sano</a>'
        '<a href="/amadou-haidara_103/">Amadou Haidara</a>'
        '<a href="/broken-player_104/">Broken Player</a>'
    ).encode("utf-8")

    routes = {
        f"https://www.ligainsider.de/{scout.LIGAINSIDER_CLUBS[club]}/kader/": squad_html,
        "https://www.ligainsider.de/danny-da-costa_101/": _profile_html(
            "Danny da Costa", "https://cdn.ligainsider.de/images/da_costa.jpg", number=21, height="1,87", pos="Abwehr", foot="Rechts"
        ),
        "https://www.ligainsider.de/kaishu-sano_102/": _profile_html(
            "Kaishu Sano", "https://cdn.ligainsider.de/images/sano.jpg", number=6, height="1,76", pos="Mittelfeld", foot="Rechts"
        ),
        "https://www.ligainsider.de/amadou-haidara_103/": _profile_html(
            "Amadou Haidara", "https://cdn.ligainsider.de/images/haidara.jpg", number=8, height="1,75", pos="Mittelfeld", foot="Rechts"
        ),
        "https://cdn.ligainsider.de/images/sano.jpg": portrait_bytes,
        "https://cdn.ligainsider.de/images/haidara.jpg": silhouette_bytes,
    }

    def fake_urlopen(req, timeout=15):
        u = req.full_url
        if u == "https://www.ligainsider.de/broken-player_104/":
            raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)
        if u in routes:
            return _FakeResponse(routes[u])
        raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)

    monkeypatch.setattr(scout.urllib.request, "urlopen", fake_urlopen)

    crop_calls: List[Dict[str, Any]] = []

    def fake_process_portrait(**kwargs):
        crop_calls.append(kwargs)
        out_png = Path(kwargs["output_dir"]) / f"{kwargs['player_name']}.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(b"png")
        return {"name": kwargs["player_name"], "head_path": str(out_png)}

    monkeypatch.setattr(scout, "process_portrait", fake_process_portrait)
    monkeypatch.setattr(scout, "generate_squad_overview", lambda *a, **kw: None)

    # Lauf 1: --crop + --no-lineup
    res = scout.scout_club(
        club,
        crop=True,
        force=False,
        league="bundesliga",
        update_lineup=False,
        request_delay_s=0.0,
        retries=2,
        backoff_seconds=(0.0,),
    )

    st = res["stats"]
    assert st["newly_downloaded"] == ["sano"]
    assert st["cached"] == ["da_costa"]
    assert [x["player_id"] for x in st["skipped_placeholder"]] == ["haidara"]
    assert [x["player_id"] for x in st["failed"]] == ["player"]
    assert not (raw_dir / "haidara.jpg").exists()
    assert (raw_dir / "sano.jpg").is_file()

    # Strikte Elastic- & preserve_hair-Aufrufe pruefen
    assert len(crop_calls) == 2
    for call in crop_calls:
        assert call["align_mode"] == "elastic"
        assert call["preserve_hair"] is True
        assert str(club_root / "assets" / "heads") == call["output_dir"]

    # Fehlende Metadaten wurden ergaenzt, manuelle Picker-Felder 100 % unveraendert!
    dc_cfg = json.loads((players_dir / "da_costa.json").read_text(encoding="utf-8"))
    assert dc_cfg["number"] == 21
    assert dc_cfg["height_cm"] == 187
    assert dc_cfg["role"] == "outfield"
    assert dc_cfg["preferred_foot"] == "right"
    assert dc_cfg["body_type"] == "muscular"
    assert dc_cfg["render_tier"] == "core_15"
    assert dc_cfg["hair"] == {"type": "short_1", "tint_hex": "#111111"}
    assert dc_cfg["face_texture"] == "leagues/bundesliga/mainz_05/assets/heads/da_costa.png"

    # KEINE Legacy-Verzeichnisse wurden angelegt oder beschrieben!
    assert not (tmp_path / "config" / "players").exists()
    assert not (tmp_path / "config" / "clubs").exists()
    assert not (tmp_path / "assets" / "clubs").exists()
    assert not (tmp_path / "assets" / "heads").exists()

    # Lauf 2: --no-crop schreibt raw_meta.json in SSOT assets/raw/
    res_nc = scout.scout_club(
        club,
        crop=False,
        force=False,
        league="bundesliga",
        update_lineup=False,
        request_delay_s=0.0,
        retries=2,
        backoff_seconds=(0.0,),
    )
    assert (raw_dir / "raw_meta.json").is_file()
    raw_meta = json.loads((raw_dir / "raw_meta.json").read_text(encoding="utf-8"))
    assert "sano" in raw_meta and raw_meta["sano"]["number"] == 6
    assert res_nc["stats"]["cached"] == ["da_costa", "sano"]

    # --clubs Parser pruefen (kommagetrennt & Leerzeichen)
    assert scout._parse_clubs_arg(["bayern_muenchen,rb_leipzig", "mainz_05"]) == [
        "bayern_muenchen",
        "rb_leipzig",
        "mainz_05",
    ]
