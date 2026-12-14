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


def _build_full_config_repo(tmp_path: Path, club_id: str = "fc_ssot") -> Path:
    out_ids = [f"p{i:02d}" for i in range(1, 15)]
    gk_id = "gk01"
    kit_base = {
        "shirt": "#004D9D",
        "shorts": "#FFFFFF",
        "socks": "#004D9D",
        "numbers_color": "white",
        "club_badge": club_id,
        "shirt_pattern": "solid",
        "trim_color": "#FFFFFF",
        "shorts_trim": "#004D9D",
        "socks_trim": "#FFFFFF",
    }
    club_cfg = {
        "club_id": club_id,
        "display_name": "FC SSOT 04",
        "badge_code": "FSS",
        "stadium_colors": {"primary": "#004D9D", "secondary": "#FFFFFF"},
        "kits": {
            "home": dict(kit_base),
            "away": {**kit_base, "shirt": "#FFFFFF", "numbers_color": "blue"},
            "gk": {**kit_base, "shirt": "#00E676", "numbers_color": "black"},
            "gk_away": {**kit_base, "shirt": "#212121", "numbers_color": "red"},
        },
        "squad": {
            "formation": "4-3-3",
            "gk": gk_id,
            "defense": out_ids[0:4],
            "midfield": out_ids[4:7],
            "attack": out_ids[7:10],
        },
        "roster": {
            "gk": gk_id,
            "freekick_taker": out_ids[4],
            "penalty_taker": out_ids[7],
            "field_players": out_ids,
            "goalkeepers": [gk_id],
            "match_squad_gk": [gk_id],
            "defenders": out_ids[0:5],
            "midfielders": out_ids[5:10],
            "attackers": out_ids[10:14],
            "captain": out_ids[0],
        },
        "captain": out_ids[0],
    }

    c1 = tmp_path / "config" / "clubs" / f"{club_id}.json"
    c2 = tmp_path / "leagues" / "bundesliga" / club_id / "configs" / "club.json"
    c1.parent.mkdir(parents=True, exist_ok=True)
    c2.parent.mkdir(parents=True, exist_ok=True)
    c1.write_text(json.dumps(club_cfg, indent=2), encoding="utf-8")
    c2.write_text(json.dumps(club_cfg, indent=2), encoding="utf-8")

    _write_valid_png(tmp_path / "assets" / "badges" / "stylized" / f"{club_id}.png")
    pdir1 = tmp_path / "config" / "players" / club_id
    pdir2 = tmp_path / "leagues" / "bundesliga" / club_id / "configs" / "players"
    pdir1.mkdir(parents=True, exist_ok=True)
    pdir2.mkdir(parents=True, exist_ok=True)

    for idx, pid in enumerate(out_ids + [gk_id], start=1):
        role = "gk" if pid == gk_id else "outfield"
        pd = {
            "player_id": pid,
            "club_id": club_id,
            "role": role,
            "render_tier": "core_15",
            "number": idx,
            "face_archetype": "arch_01",
            "hair": {"type": "short_1", "tint_hex": "#222222"},
            "skin": {"tint_hex": "#DBAE9A"},
        }
        (pdir1 / f"{pid}.json").write_text(json.dumps(pd), encoding="utf-8")
        (pdir2 / f"{pid}.json").write_text(json.dumps(pd), encoding="utf-8")

    pron_dir = tmp_path / "config" / "engine"
    pron_dir.mkdir(parents=True, exist_ok=True)
    (pron_dir / "pronunciation.json").write_text(
        json.dumps({"clubs": {club_id: "SSOT"}, "players": {}}), encoding="utf-8"
    )
    return tmp_path


def test_config_only_ssot_ok_and_failure_modes(tmp_path: Path):
    repo = _build_full_config_repo(tmp_path)

    # 1. Sauberer 14+1-Klub -> OK
    rep_ok = audit_clubs.run_audit(root=repo, config_only=True)
    assert rep_ok["clubs"]["fc_ssot"]["overall_status"] == "OK"

    # 2. Non-Core-Spieler in squad -> FAIL
    c1 = repo / "config" / "clubs" / "fc_ssot.json"
    c2 = repo / "leagues" / "bundesliga" / "fc_ssot" / "configs" / "club.json"
    cfg = json.loads(c1.read_text(encoding="utf-8"))
    cfg["squad"]["attack"][0] = "bench_ghost"
    c1.write_text(json.dumps(cfg), encoding="utf-8")
    c2.write_text(json.dumps(cfg), encoding="utf-8")
    rep_nc = audit_clubs.run_audit(root=repo, config_only=True)
    assert rep_nc["clubs"]["fc_ssot"]["config_ssot"]["status"] == "FAIL"
    assert any("Non-core_15-Spieler in squad" in i for i in rep_nc["clubs"]["fc_ssot"]["config_ssot"]["issues"])

    # 3. Fehlender penalty_taker -> FAIL
    cfg["squad"]["attack"][0] = "p08"
    del cfg["roster"]["penalty_taker"]
    c1.write_text(json.dumps(cfg), encoding="utf-8")
    c2.write_text(json.dumps(cfg), encoding="utf-8")
    rep_pt = audit_clubs.run_audit(root=repo, config_only=True)
    assert rep_pt["clubs"]["fc_ssot"]["config_ssot"]["status"] == "FAIL"
    assert any("penalty_taker" in i for i in rep_pt["clubs"]["fc_ssot"]["config_ssot"]["issues"])

    # 4. config/ <-> leagues/ Drift + ungültige numbers_color -> FAIL
    cfg["roster"]["penalty_taker"] = "p08"
    cfg["kits"]["away"]["numbers_color"] = "magenta_invalid"
    c1.write_text(json.dumps(cfg), encoding="utf-8")  # c2 absichtlich nicht gesynct!
    rep_dr = audit_clubs.run_audit(root=repo, config_only=True)
    cs = rep_dr["clubs"]["fc_ssot"]["config_ssot"]
    assert cs["status"] == "FAIL"
    assert cs["mirror_sync_ok"] is False
    assert cs["kits_ok"] is False
