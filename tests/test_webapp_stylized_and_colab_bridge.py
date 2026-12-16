import json
from pathlib import Path
import pytest
from fastapi import HTTPException

from api.main import (
    _collect_spotter_meta,
    _effective_kit_for_cache,
    export_playbook_to_colab,
    get_action_library_audit,
    get_clubs,
    get_colab_status,
    get_default_face_mode,
    resolve_team_cast,
)


def test_default_face_mode_is_stylized_and_overridable():
    assert get_default_face_mode() == "stylized"
    assert get_default_face_mode("photo") == "photo"
    assert get_default_face_mode("stylized") == "stylized"


def test_effective_kit_for_cache_maps_goalkeeper_kits():
    assert _effective_kit_for_cache("home", "gk_idle") == "gk_home"
    assert _effective_kit_for_cache("gk", "gk_jump_short_l") == "gk_home"
    assert _effective_kit_for_cache("away", "gk_idle") == "gk_away"
    assert _effective_kit_for_cache("home", "fast_run", player_role="gk") == "gk_home"
    assert _effective_kit_for_cache("home", "fast_run", player_role="outfield") == "home"


def test_resolve_team_cast_preserves_freekick_layoff_passer():
    pb = {
        "playbook_type": "freekick",
        "delivery_type": "layoff",
        "attacking_team": "bayer_leverkusen",
        "defending_team": "bayern_muenchen",
        "cast": {
            "passer": "tillman",
            "shooter": "schick",
            "gk": "urbig",
            "wall": ["tah", "upamecano", "kimmich"],
        },
    }
    resolve_team_cast(pb)
    assert pb["cast"]["passer"] == "tillman"
    assert pb["cast"]["shooter"] == "schick"
    assert pb["cast"]["gk"] == "urbig"
    assert pb["cast"]["wall"] == ["tah", "upamecano", "kimmich"]


@pytest.mark.anyio
async def test_clubs_endpoint_exposes_stylized_core15_and_local_ready_kits():
    data = await get_clubs(face_mode="stylized")
    assert data["face_mode"] == "stylized"
    clubs = data["clubs"]
    assert "bayern_muenchen" in clubs
    assert "bayer_leverkusen" in clubs

    fcb = clubs["bayern_muenchen"]
    lev = clubs["bayer_leverkusen"]
    assert len(fcb["core_15_players"]) == 15
    assert len(lev["core_15_players"]) == 15
    assert "home" in fcb["local_ready_kits"]
    assert "gk_home" in fcb["local_ready_kits"]
    assert "home" in lev["local_ready_kits"]
    assert "gk_home" in lev["local_ready_kits"]


def test_spotter_meta_discovers_stylized_ready_clubs():
    meta = _collect_spotter_meta(face_mode="stylized")
    assert meta["status"] == "ok"
    assert meta["face_mode"] == "stylized"
    clubs_by_id = {c["club_id"]: c for c in meta["clubs"]}
    assert "bayern_muenchen" in clubs_by_id
    assert "bayer_leverkusen" in clubs_by_id
    assert clubs_by_id["bayern_muenchen"]["default_outfield_kit"] == "home"
    assert clubs_by_id["bayern_muenchen"]["default_gk_kit"] == "gk_home"
    assert meta["default_match"] == {
        "home_team": "bayern_muenchen",
        "away_team": "bayer_leverkusen",
    }


def test_action_library_audit_recognizes_local_stylized_bayern_players():
    kane = get_action_library_audit(
        club_id="bayern_muenchen",
        player_id="kane",
        kit_type="home",
        face_mode="stylized",
    )
    assert kane["face_mode"] == "stylized"
    assert kane["summary"]["status"] == "ready"
    assert kane["summary"]["completion_percentage"] == 100.0

    urbig = get_action_library_audit(
        club_id="bayern_muenchen",
        player_id="urbig",
        kit_type="home",
        face_mode="stylized",
    )
    assert urbig["role"] == "gk"
    assert urbig["summary"]["status"] == "ready"
    assert urbig["summary"]["completion_percentage"] == 100.0


@pytest.mark.anyio
async def test_colab_status_and_atomic_export(tmp_path):
    st = await get_colab_status(input_dir=str(tmp_path))
    assert st["status"] == "ok"
    assert st["available"] is True
    assert st["face_mode"] == "stylized"
    assert st["queued_files"] == 0

    payload = {
        "playbook_type": "freekick",
        "delivery_type": "layoff",
        "out_name": "fcb_vs_lev_test",
        "attacking_team": "bayer_leverkusen",
        "defending_team": "bayern_muenchen",
        "home_team": "bayer_leverkusen",
        "away_team": "bayern_muenchen",
        "cast": {
            "passer": "tillman",
            "shooter": "schick",
            "gk": "urbig",
            "wall": ["tah", "upamecano"],
        },
        "_colab_input_dir": str(tmp_path),
    }
    res = await export_playbook_to_colab(payload)
    assert res["status"] == "ok"
    assert res["face_mode"] == "stylized"
    assert res["playbook_type"] == "freekick"

    out_file = Path(res["file_path"])
    assert out_file.is_file()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["face_mode"] == "stylized"
    assert written["cast"]["passer"] == "tillman"
    assert "_colab_input_dir" not in written

    st_after = await get_colab_status(input_dir=str(tmp_path))
    assert st_after["queued_files"] == 1


@pytest.mark.anyio
async def test_colab_export_rejects_prerender_and_invalid_json(tmp_path):
    with pytest.raises(HTTPException) as exc_pre:
        await export_playbook_to_colab({"playbook_type": "prerender", "_colab_input_dir": str(tmp_path)})
    assert exc_pre.value.status_code == 400

    with pytest.raises(HTTPException) as exc_inv:
        await export_playbook_to_colab({"foo": "bar", "_colab_input_dir": str(tmp_path)})
    assert exc_inv.value.status_code == 400


def test_index_html_stylized_colab_and_highlight_wiring():
    base_dir = Path(__file__).resolve().parent.parent
    html = (base_dir / "api" / "index.html").read_text(encoding="utf-8")

    assert 'id="global_face_mode"' in html
    assert 'id="colabExportBtn"' in html
    assert "async function sendToColab()" in html
    assert "/api/v1/colab/export" in html
    assert "/api/v1/colab/status" in html
    assert "rawViewVal === 'side_to_front_replay' || rawViewVal === 'front_to_side_celeb'" in html
    assert "ui_preview/lineup_preview.png" not in html
    assert "Weitere Feldspieler" in html


@pytest.mark.anyio
async def test_all_bundesliga_clubs_have_real_takers_and_position_groups():
    data = await get_clubs(face_mode="stylized")
    clubs = data["clubs"]
    assert len(clubs) == 18

    for cid, c in clubs.items():
        r = c["roster"]
        assert not str(r["penalty_taker"]).startswith("default_"), f"{cid} has fallback penalty_taker: {r['penalty_taker']}"
        assert not str(r["freekick_taker"]).startswith("default_"), f"{cid} has fallback freekick_taker: {r['freekick_taker']}"
        assert len(r["attackers"]) > 0, f"{cid} has empty attackers"
        assert len(r["midfielders"]) > 0, f"{cid} has empty midfielders"
        assert len(r["defenders"]) > 0, f"{cid} has empty defenders"
        assert len(r["field_players"]) >= 10, f"{cid} has too few field_players"

    fcb_r = clubs["bayern_muenchen"]["roster"]
    assert "kane" in fcb_r["attackers"]
    assert "olise" in fcb_r["attackers"]
    assert "kimmich" in fcb_r["midfielders"]
    assert "musiala" in fcb_r["field_players"]
    assert fcb_r["freekick_taker"] in ("kimmich", "olise")

