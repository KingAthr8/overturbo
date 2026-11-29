"""
Paket L2.8 Offline-Testsuite (`tests/test_paket_l2_8_core15_picker_and_batch.py`):
  1. `render_tier` Persistenz ueber die Hair-Picker-API (`tools/hair_picker/server.py`):
     - Synchrones Speichern von `"render_tier": "core_15"` / `""` in
       `config/players/<club>/<player>.json` UND `leagues/bundesliga/<club>/configs/players/<player>.json`.
     - Korrekte `render_tier` & `is_gk`-Ausgabe in `get_players_data`.
     - Frontend-Hooks (`core15ToggleBtn`, `core15Counter`, `filterTierCore15`) vorhanden.
  2. `--tier core_15` Filterung & `home_plus_gk` Kit-Aufloesung in `batch_prerender_squad.py`:
     - Feldspieler (`outfield`) -> `home`, Torhueter (`gk`/`TW`) -> `gk_home`.
     - `run_squad_prerender(..., tier_filter="core_15", kit_mode="home_plus_gk", dry_run=True)`
       waehlt exakt die `core_15`-Spieler mit exaktem `kits_by_player`-Mapping.
  3. `--tier core_15`, `--kit-mode home_plus_gk` & `_preview_core15.png` Kontaktraster in `generate_previews.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_l2_8_hair_picker_render_tier_sync_and_frontend_hooks(tmp_path: Path, monkeypatch):
    from tools.hair_picker import server as hp_server

    fake_cfg_players = tmp_path / "config" / "players"
    fake_leagues_players = tmp_path / "leagues" / "bundesliga" / "test_fc" / "configs" / "players"
    fake_assets = tmp_path / "assets"
    fake_assets.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(hp_server, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(hp_server, "CONFIG_PLAYERS_DIR", fake_cfg_players)
    monkeypatch.setattr(hp_server, "ASSETS_DIR", fake_assets)

    p_gk = {"player_id": "neuer", "name": "Manuel Neuer", "role": "gk", "number": 1, "hair": {"type": "short_1", "tint_hex": "#222222"}}
    p_fw = {"player_id": "kane", "name": "Harry Kane", "role": "outfield", "number": 9, "hair": {"type": "part_1", "tint_hex": "#664422"}}

    for p in (p_gk, p_fw):
        _write_json(fake_cfg_players / "test_fc" / f"{p['player_id']}.json", p)
        _write_json(fake_leagues_players / f"{p['player_id']}.json", p)

    # 1. Aktivieren: "core_15" wird synchron in BEIDE JSONs geschrieben
    res_on = hp_server.update_player_render_tier("test_fc", "neuer", "core_15")
    assert res_on["status"] == "ok"
    assert res_on["render_tier"] == "core_15"
    assert len(res_on["updated_files"]) == 2
    assert json.loads((fake_cfg_players / "test_fc" / "neuer.json").read_text(encoding="utf-8"))["render_tier"] == "core_15"
    assert json.loads((fake_leagues_players / "neuer.json").read_text(encoding="utf-8"))["render_tier"] == "core_15"

    # 2. get_players_data liefert render_tier & is_gk sauber aus
    plist = {p["player_id"]: p for p in hp_server.get_players_data("test_fc")}
    assert plist["neuer"]["render_tier"] == "core_15"
    assert plist["neuer"]["is_gk"] is True
    assert plist["kane"]["render_tier"] == ""
    assert plist["kane"]["is_gk"] is False

    # 3. Deaktivieren: setzt "" synchron in BEIDE JSONs
    res_off = hp_server.update_player_render_tier("test_fc", "neuer", "")
    assert res_off["render_tier"] == ""
    assert json.loads((fake_cfg_players / "test_fc" / "neuer.json").read_text(encoding="utf-8"))["render_tier"] == ""
    assert json.loads((fake_leagues_players / "neuer.json").read_text(encoding="utf-8"))["render_tier"] == ""

    # 4. Frontend-HTML enthaelt Toggle, Zähler & Filter
    html = (ROOT / "tools" / "hair_picker" / "index.html").read_text(encoding="utf-8")
    for hook in ("core15ToggleBtn", "core15Counter", "filterTierAll", "filterTierCore15", "/api/player/update_render_tier"):
        assert hook in html, f"Frontend-Hook '{hook}' fehlt in tools/hair_picker/index.html"


def test_l2_8_batch_prerender_tier_filter_and_home_plus_gk_kit_rule(tmp_path: Path):
    from engine.scripts.batch_prerender_squad import (
        filter_pids_by_tier,
        resolve_effective_kit_for_player,
        run_squad_prerender,
    )

    # 1. Direkte Kit-Aufloesung (home_plus_gk & away_plus_gk)
    assert resolve_effective_kit_for_player({"role": "outfield"}, kit_type="away", kit_mode="home_plus_gk") == "home"
    assert resolve_effective_kit_for_player({"role": "gk"}, kit_type="home", kit_mode="home_plus_gk") == "gk_home"
    assert resolve_effective_kit_for_player({"position": "TW"}, kit_type="home", kit_mode="home_plus_gk") == "gk_home"
    assert resolve_effective_kit_for_player({"role": "outfield"}, kit_type="home", kit_mode="away_plus_gk") == "away"
    assert resolve_effective_kit_for_player({"role": "gk"}, kit_type="home", kit_mode="away_plus_gk") == "gk_away"

    # 2. Isolierter Mini-Club fuer --tier core_15 + --kit-mode home_plus_gk Dry-Run
    import shutil
    (tmp_path / "config" / "engine").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "config" / "engine" / "action_library.json", tmp_path / "config" / "engine" / "action_library.json")
    _write_json(
        tmp_path / "config" / "paths_config.json",
        {
            "project_root": str(tmp_path),
            "external": {"blender_exe": "blender"},
            "blend_files": {"action": "blender/player.blend"},
            "directories": {"assets_root": "assets", "actions_output_dir": "assets/actions"},
            "files": {"engine_run_py": "engine/run_job.py", "scene_map_json": "config/scene_map.json"},
        },
    )
    _write_json(
        tmp_path / "config" / "clubs" / "demo_fc.json",
        {
            "club_id": "demo_fc",
            "display_name": "Demo FC",
            "squad": {"gk": "keeper1", "defense": ["def1"], "midfield": ["mid1"], "attack": ["att1"]},
            "roster": {"goalkeepers": ["keeper1", "keeper2"], "field_players": ["def1", "mid1", "att1", "bench1"]},
        },
    )
    players_meta = [
        ("keeper1", "gk", "core_15"),
        ("keeper2", "gk", ""),
        ("def1", "outfield", "core_15"),
        ("mid1", "outfield", "core_15"),
        ("att1", "outfield", ""),
        ("bench1", "outfield", ""),
    ]
    for pid, role, tier in players_meta:
        _write_json(
            tmp_path / "config" / "players" / "demo_fc" / f"{pid}.json",
            {"player_id": pid, "club_id": "demo_fc", "role": role, "render_tier": tier},
        )

    filtered = filter_pids_by_tier("demo_fc", [p[0] for p in players_meta], tier_filter="core_15", project_root=tmp_path)
    assert filtered == ["keeper1", "def1", "mid1"]

    res = run_squad_prerender(
        club_id="demo_fc",
        kit_type="home",
        tier_filter="core_15",
        kit_mode="home_plus_gk",
        action_filter=["idle", "gk_idle"],
        cameras=["CAM_front"],
        dry_run=True,
        project_root=tmp_path,
    )
    assert res["status"] == "dry_run"
    assert set(res["jobs"].keys()) == {"keeper1", "def1", "mid1"}
    assert res["kits_by_player"] == {"keeper1": "gk_home", "def1": "home", "mid1": "home"}


def test_l2_8_generate_previews_tier_filter_kit_mode_and_contact_sheet(tmp_path: Path):
    from engine.scripts.generate_previews import (
        build_preview_contact_sheet,
        filter_matched_players_by_tier,
        is_valid_png_file,
        resolve_preview_kit_id,
    )

    assert resolve_preview_kit_id({"role": "outfield", "kit_id": "away"}, kit_mode="home_plus_gk") == "home"
    assert resolve_preview_kit_id({"role": "gk", "kit_id": "away"}, kit_mode="home_plus_gk") == "gk_home"
    assert resolve_preview_kit_id({"position": "Torwart"}, kit_mode="home_plus_gk") == "gk_home"
    assert resolve_preview_kit_id({"role": "outfield"}, kit_mode="away_plus_gk") == "away"
    assert resolve_preview_kit_id({"role": "gk"}, kit_mode="away_plus_gk") == "gk_away"

    matched = [
        ("keeper1", "demo_fc", {"role": "gk", "number": 1, "render_tier": "core_15", "body_type": "standard", "hair": {"type": "short_1"}}, tmp_path / "k1.json"),
        ("st1", "demo_fc", {"role": "outfield", "number": 9, "render_tier": "core_15", "body_type": "muscular", "hair": {"type": "quiff_1"}}, tmp_path / "s1.json"),
        ("sub1", "demo_fc", {"role": "outfield", "number": 22, "render_tier": "", "body_type": "slim", "hair": {"type": "mid_1"}}, tmp_path / "b1.json"),
    ]
    core_only = filter_matched_players_by_tier(matched, "core_15")
    assert [m[0] for m in core_only] == ["keeper1", "st1"]

    prev_dir = tmp_path / "assets" / "actions" / "demo_fc" / "preview"
    prev_dir.mkdir(parents=True, exist_ok=True)
    # Dummy 128x128 Portraets fuer Kontaktraster
    for pid, col in (("keeper1", (220, 190, 40, 255)), ("st1", (220, 40, 40, 255))):
        Image.new("RGBA", (128, 128), col).save(prev_dir / f"{pid}.png", "PNG")

    sheet = build_preview_contact_sheet(
        club_id="demo_fc",
        club_players=[(m[0], m[2]) for m in core_only],
        club_preview_dir=prev_dir,
        kit_mode="home_plus_gk",
        output_name="_preview_core15.png",
    )
    assert sheet is not None
    assert sheet.name == "_preview_core15.png"
    assert is_valid_png_file(sheet)
    with Image.open(sheet) as img:
        assert img.width >= 560 and img.height >= 400
