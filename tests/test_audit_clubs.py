"""Unit-Tests für das read-only Club-Audit-Skript (`scripts/audit_clubs.py`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import audit_clubs  # noqa: E402


def _write_valid_webp(path: Path, color=(200, 40, 40, 255)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (32, 48), color)
    im.save(path, format="WEBP")


def _write_valid_png(path: Path, color=(0, 80, 180, 255)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", (64, 64), color)
    im.save(path, format="PNG")


def _build_mini_repo(
    tmp_path: Path,
    club_id: str = "fc_test",
    outfield_players=("mueller", "kane"),
    gk_players=("neuer",),
    actions=("idle", "run", "powershot_r"),
    gk_actions=("gk_idle", "gk_dive_l"),
    cams=("CAM_front", "CAM_back"),
    include_pron_club: bool = True,
) -> Path:
    # 1. Club-Config + Wappen
    cdir = tmp_path / "config" / "clubs"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / f"{club_id}.json").write_text(
        json.dumps(
            {
                "club_id": club_id,
                "display_name": "FC Test 04",
                "badge_code": "FCT",
                "stadium_colors": {"primary": "#004D9D", "secondary": "#FFFFFF"},
                "kits": {"home": {"shirt": "#004D9D"}},
            }
        ),
        encoding="utf-8",
    )
    _write_valid_png(tmp_path / "assets" / "badges" / "stylized" / f"{club_id}.png")

    # 2. Player-SSOT + Sprites
    pdir = tmp_path / "config" / "players" / club_id
    pdir.mkdir(parents=True, exist_ok=True)
    for pid in outfield_players:
        (pdir / f"{pid}.json").write_text(
            json.dumps({"player_id": pid, "role": "outfield", "render_tier": "core_15", "club_id": club_id}),
            encoding="utf-8",
        )
        for act in actions:
            for cam in cams:
                _write_valid_webp(tmp_path / "assets" / "actions_stylized" / club_id / "home" / pid / act / cam / "0001.webp")
                _write_valid_webp(tmp_path / "assets" / "actions_stylized" / club_id / "home" / pid / act / cam / "0002.webp")

    for gid in gk_players:
        (pdir / f"{gid}.json").write_text(
            json.dumps({"player_id": gid, "role": "gk", "render_tier": "core_15", "club_id": club_id}),
            encoding="utf-8",
        )
        for act in gk_actions:
            for cam in cams:
                _write_valid_webp(tmp_path / "assets" / "actions_stylized" / club_id / "gk_home" / gid / act / cam / "0001.webp")
                _write_valid_webp(tmp_path / "assets" / "actions_stylized" / club_id / "gk_home" / gid / act / cam / "0002.webp")

    # Hilfsordner 'preview' anlegen -> muss automatisch ignoriert werden
    (tmp_path / "assets" / "actions_stylized" / "preview").mkdir(parents=True, exist_ok=True)

    # 3. Pronunciation-SSOT
    pron_dir = tmp_path / "config" / "engine"
    pron_dir.mkdir(parents=True, exist_ok=True)
    pron_data = {
        "clubs": {club_id: "der Testclub"} if include_pron_club else {},
        "players": {"mueller": "Müller"},
    }
    (pron_dir / "pronunciation.json").write_text(json.dumps(pron_data), encoding="utf-8")
    return tmp_path


def test_audit_clean_club_ok_and_contact_sheet(tmp_path: Path):
    repo = _build_mini_repo(tmp_path)
    out_json = tmp_path / "tmp" / "club_audit" / "report.json"

    report = audit_clubs.run_audit(root=repo, generate_sheets=True, json_out=out_json)
    assert list(report["clubs"].keys()) == ["fc_test"]  # 'preview' ignoriert
    rep = report["clubs"]["fc_test"]
    assert rep["overall_status"] == "OK"
    assert rep["disk"]["status"] == "OK"
    assert rep["ssot"]["status"] == "OK"
    assert rep["branding"]["status"] == "OK"
    assert rep["pronunciation"]["status"] == "OK"
    assert out_json.is_file()
    sheet = Path(rep["contact_sheet"])
    assert sheet.is_file() and sheet.stat().st_size > 0


def test_audit_detects_missing_action(tmp_path: Path):
    repo = _build_mini_repo(tmp_path, outfield_players=("kane", "olise", "musiala"))
    # Eine Action bei 'olise' entfernen -> Baseline hat alle 3 Actions
    import shutil
    shutil.rmtree(repo / "assets" / "actions_stylized" / "fc_test" / "home" / "olise" / "powershot_r")

    report = audit_clubs.run_audit(root=repo)
    rep = report["clubs"]["fc_test"]
    assert rep["disk"]["status"] in ("WARN", "FAIL")
    assert "home/olise" in rep["disk"]["missing_actions"]
    assert "powershot_r" in rep["disk"]["missing_actions"]["home/olise"]


def test_audit_detects_zero_byte_webp(tmp_path: Path):
    repo = _build_mini_repo(tmp_path)
    bad_file = repo / "assets" / "actions_stylized" / "fc_test" / "home" / "kane" / "idle" / "CAM_front" / "0003.webp"
    bad_file.write_bytes(b"")

    report = audit_clubs.run_audit(root=repo)
    rep = report["clubs"]["fc_test"]
    assert rep["disk"]["status"] == "FAIL"
    assert rep["disk"]["zero_byte_count"] == 1
    assert rep["overall_status"] == "FAIL"


def test_audit_detects_orphan_and_extra_non_core(tmp_path: Path):
    repo = _build_mini_repo(tmp_path)
    # 1. Fremder Orphan-Ordner (nicht in config/players/fc_test/) -> FAIL
    _write_valid_webp(repo / "assets" / "actions_stylized" / "fc_test" / "home" / "koeln_stray" / "idle" / "CAM_front" / "0001.webp")
    # 2. Valider Club-Spieler ohne core_15 -> extra_non_core (WARN)
    (repo / "config" / "players" / "fc_test" / "brassier.json").write_text(
        json.dumps({"player_id": "brassier", "role": "outfield", "render_tier": "bench", "club_id": "fc_test"}),
        encoding="utf-8",
    )
    for act in ("idle", "run", "powershot_r"):
        for cam in ("CAM_front", "CAM_back"):
            _write_valid_webp(repo / "assets" / "actions_stylized" / "fc_test" / "home" / "brassier" / act / cam / "0001.webp")

    report = audit_clubs.run_audit(root=repo)
    rep = report["clubs"]["fc_test"]
    assert rep["ssot"]["status"] == "FAIL"
    assert "home/koeln_stray" in rep["ssot"]["orphan_folders"]
    assert "home/brassier" in rep["ssot"]["extra_non_core"]


def test_audit_detects_missing_pronunciation_and_tts_pitfalls(tmp_path: Path):
    repo = _build_mini_repo(
        tmp_path,
        outfield_players=("kuebler", "hoeler", "kurucay", "aouchiche"),
        include_pron_club=False,
    )
    report = audit_clubs.run_audit(root=repo)
    rep = report["clubs"]["fc_test"]
    assert rep["pronunciation"]["status"] == "WARN"
    assert rep["pronunciation"]["club_mapped"] is False
    cand_ids = {c["player_id"]: c for c in rep["pronunciation"]["tts_pitfall_candidates"]}
    assert "kuebler" in cand_ids and cand_ids["kuebler"]["suggested_pronunciation"] == "Kübler"
    assert "hoeler" in cand_ids and cand_ids["hoeler"]["suggested_pronunciation"] == "Höler"
    assert "kurucay" in cand_ids
    assert "aouchiche" in cand_ids
