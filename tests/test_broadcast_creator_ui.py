import pytest
import os
from pathlib import Path
from engine.pipeline.resolvers.ui_resolver import (
    resolve_player_portrait_path,
    resolve_player_number,
    calculate_goal_distance_and_finish_label,
    get_or_create_creator_scorebug_loop,
    get_or_create_creator_lower_third_seq,
    build_creator_broadcast_elements,
    build_ui_elements,
)
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook
from config.path_resolver import load_paths_config


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def paths_cfg(project_root):
    return load_paths_config(project_root / "config" / "paths_config.json")


@pytest.fixture
def assets_root(project_root):
    return project_root / "assets"


# =========================================================================
# 1. Test Broadcast Pack Assets Existence
# =========================================================================

def test_broadcast_ui_pack_assets_exist(assets_root):
    """Prüft, ob alle generierten 3D-Templates vorhanden sind."""
    sb_dir = assets_root / "ui" / "broadcast_pack" / "scorebug"
    lt_dir = assets_root / "ui" / "broadcast_pack" / "lower_third"

    assert (sb_dir / "base_loop" / "0001.webp").exists()
    assert (sb_dir / "base_loop" / "0090.webp").exists()
    assert (sb_dir / "wing_mask_left.png").exists()
    assert (sb_dir / "wing_mask_right.png").exists()
    assert (sb_dir / "goal_flash" / "0001.webp").exists()
    assert (sb_dir / "goal_flash" / "0045.webp").exists()

    assert (lt_dir / "base_seq" / "0001.webp").exists()
    assert (lt_dir / "base_seq" / "0105.webp").exists()
    assert (lt_dir / "accent_mask" / "0001.webp").exists()
    assert (lt_dir / "accent_mask" / "0105.webp").exists()


# =========================================================================
# 2. Test Player Portrait Fallback Resolution
# =========================================================================

def test_resolve_player_portrait_path(assets_root, project_root):
    """Testet die 3-Stufen-Fallback-Kette für Spieler-Porträts inkl. Umlaut-Handling."""
    # 1. Direkter Head/Raw-Portrait Stuttgart (Interim raw/*.jpg bevorzugt vor heads/*.png)
    p_undav = resolve_player_portrait_path("undav", "vfb_stuttgart", assets_root, project_root)
    assert p_undav is not None
    assert p_undav.exists()
    assert p_undav.stem == "undav" and p_undav.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")

    # 2. Umlaut/Namensvarianten (mittelstadt -> mittelstaedt)
    p_mittel = resolve_player_portrait_path("mittelstadt", "vfb_stuttgart", assets_root, project_root)
    assert p_mittel is not None
    assert p_mittel.exists()
    assert p_mittel.stem == "mittelstaedt" and p_mittel.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")

    # 3. Direkter Head/Raw-Portrait Bremen
    p_fullkrug = resolve_player_portrait_path("fullkrug", "werder_bremen", assets_root, project_root)
    assert p_fullkrug is not None
    assert p_fullkrug.exists()
    assert p_fullkrug.stem == "fullkrug" and p_fullkrug.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")

    # 4. Generischer Platzhalter liefert None (führt zu Club-Wappen Fallback)
    assert resolve_player_portrait_path("player_shooter", "vfb_stuttgart", assets_root, project_root) is None
    assert resolve_player_portrait_path("", "vfb_stuttgart", assets_root, project_root) is None


# =========================================================================
# 3. Test Goal Distance Calculation & Finish Label (NO km/h!)
# =========================================================================

def test_calculate_goal_distance_and_finish_label():
    """Verifiziert Tordistanz in Metern und Abschluss-Art ohne Geschwindigkeitsanzeige."""
    # 1. Explizit in goal_event
    render_direct = {
        "playbook_type": "freekick",
        "goal_event": {"distance_m": 26.4, "finish_label": "FREISTOSS"}
    }
    dist, finish = calculate_goal_distance_and_finish_label(render_direct)
    assert dist == 26.4
    assert finish == "FREISTOSS"

    # 2. Elfmeter Fallback: 11.0m
    render_pen = {"playbook_type": "penalty"}
    dist_p, finish_p = calculate_goal_distance_and_finish_label(render_pen)
    assert dist_p == 11.0
    assert finish_p == "ELFMETER"

    # 3. Corner Header Fallback: 8.5m
    render_cor = {"playbook_type": "corner", "finish_type": "header"}
    dist_c, finish_c = calculate_goal_distance_and_finish_label(render_cor)
    assert dist_c == 8.5
    assert finish_c == "KOPFBALL"

    # Explicit foot finish wins over a stale/incorrect Kopfball label.
    render_foot = {
        "playbook_type": "freekick",
        "finish_type": "finesse",
        "body_part": "right_foot",
        "goal_event": {"distance_m": 17.5, "finish_label": "KOPFBALL"},
    }
    dist_f, finish_f = calculate_goal_distance_and_finish_label(render_foot)
    assert dist_f == 17.5
    assert finish_f == "SCHLENZER"


def test_player_number_resolution_and_score_increment(project_root, paths_cfg, assets_root):
    assert resolve_player_number("fullkrug", "werder_bremen", project_root) == 11

    render_cfg = {
        "aspect_ratio": "9:16",
        "home_team": "werder_bremen",
        "away_team": "hamburger_sv",
        "playbook_type": "penalty",
        "duration_sec": 6.5,
        "is_replay": False,
        "goal_event": {
            "is_goal": True,
            "t_goal": 2.5,
            "scoring_team": "werder_bremen",
            "scoring_player": "fullkrug",
            "distance_m": 11.0,
            "finish_label": "ELFMETER",
        },
        "overlay": {"broadcast_overlay_style": "bundesliga_creator"},
        "match_context": {
            "home_team": "Werder Bremen",
            "away_team": "Hamburger SV",
            "home_score": 1,
            "away_score": 0,
            "time_str": "46:00",
        },
    }
    elems = build_creator_broadcast_elements(
        render_cfg, paths_cfg, assets_root, {"canvas": {"w": 1080, "h": 1920}}
    )
    home_scores = [e for e in elems if e.get("sub_type") == "home_score"]
    assert [e["text"] for e in home_scores if "lt(t" in e.get("enable", "")] == ["1"]
    assert [e["text"] for e in home_scores if "gte(t" in e.get("enable", "")] == ["2"]


# =========================================================================
# 4. Test 9:16 Social-Media Safe-Zones & 16:9 Broadcast Layout
# =========================================================================

def test_916_safe_zones_and_overlay_elements(assets_root, paths_cfg, project_root):
    """Prüft strikte 9:16 TikTok/Reels Safe-Zones für Scorebug & Lower-Third."""
    render_cfg = {
        "aspect_ratio": "9:16",
        "home_team": "vfb_stuttgart",
        "away_team": "werder_bremen",
        "playbook_type": "freekick",
        "duration_sec": 6.5,
        "is_replay": False,
        "goal_event": {
            "is_goal": True,
            "t_goal": 2.5,
            "scoring_team": "vfb_stuttgart",
            "scoring_player": "undav",
            "distance_m": 24.5,
            "finish_label": "FREISTOSS"
        },
        "overlay": {
            "broadcast_overlay_style": "bundesliga_creator",
            "creator_brand_tag": "@OVERTURBO_TEST",
            "show_goal_distance": True
        },
        "match_context": {
            "home_team": "VfB Stuttgart",
            "away_team": "Werder Bremen",
            "home_score": 0,
            "away_score": 0,
            "time_str": "46:00"
        }
    }
    bg_ctx = {"canvas": {"w": 1080, "h": 1920}}

    elems = build_creator_broadcast_elements(render_cfg, paths_cfg, assets_root, bg_ctx)
    assert elems, "Elemente müssen generiert werden"

    # 1. Scorebug Looping Overlay (Zentriert oben)
    sb_base = next(e for e in elems if e.get("sub_type") == "creator_scorebug_base")
    assert sb_base["x"] == "150"
    assert sb_base["y"] == "165"
    assert sb_base["scale_w"] == "780"
    assert sb_base["loop"] is True

    # 2. Dynamic Scores & Separator
    h_scores = [e for e in elems if e.get("sub_type") == "home_score"]
    a_scores = [e for e in elems if e.get("sub_type") == "away_score"]
    assert len(h_scores) == 2, "Home score muss Live-Flip haben (pre/post t_goal)"
    assert len(a_scores) == 1, "Away score bleibt unverändert"

    pre_goal = next(e for e in h_scores if "lt(t" in e.get("enable", ""))
    post_goal = next(e for e in h_scores if "gte(t" in e.get("enable", ""))
    assert pre_goal["text"] == "0"
    assert post_goal["text"] == "1"

    # 3. Energetischer Goal Flash bei t = 2.5s
    gf = next(e for e in elems if e.get("sub_type") == "creator_goal_flash")
    assert gf["t_start"] == 2.5
    assert "between(t,2.5,4.0)" in gf["enable"]

    # 4. 3-Stufen-Bauchbinde (Lower Third)
    # Safe-Zones: X=55..915 (165px margin rechts), Y=1460..1647 (unteres Drittel, oberhalb 320px TikTok Caption Zone)
    lt = next(e for e in elems if e.get("sub_type") == "goal_lower_third")
    assert lt["x"] == "55"
    assert lt["y"] == "1460"
    assert lt["scale_w"] == "860"
    # Timing: Goal-Flash (1.55s) vor Lower-Third: t_start = 2.5 + 1.55 = 4.05s, t_end = min(6.5, 4.05 + 3.5) = 6.5s
    assert lt["t_start"] == 4.05
    assert "between(t,4.05,6.5)" in lt["enable"]


# =========================================================================
# 5. Test Replay & Miss Suppression
# =========================================================================

def test_replay_and_miss_suppression(assets_root, paths_cfg):
    """Lower-Third darf im Replay-Modus oder bei Fehlschuss nicht erscheinen."""
    bg_ctx = {"canvas": {"w": 1080, "h": 1920}}

    # 1. Replay aktiv -> Kein Lower Third
    render_replay = {
        "aspect_ratio": "9:16",
        "home_team": "vfb_stuttgart",
        "away_team": "werder_bremen",
        "is_replay": True,
        "goal_event": {"is_goal": True, "t_goal": 2.0},
        "overlay": {"broadcast_overlay_style": "bundesliga_creator"}
    }
    elems_rep = build_creator_broadcast_elements(render_replay, paths_cfg, assets_root, bg_ctx)
    assert not any(e.get("sub_type") == "goal_lower_third" for e in elems_rep)
    assert not any(e.get("sub_type") == "creator_goal_flash" for e in elems_rep)

    # 2. Fehlschuss (is_goal = False) -> Kein Lower Third, kein Goal Flash
    render_miss = {
        "aspect_ratio": "9:16",
        "home_team": "vfb_stuttgart",
        "away_team": "werder_bremen",
        "is_replay": False,
        "goal_event": {"is_goal": False, "t_goal": 0.0},
        "overlay": {"broadcast_overlay_style": "bundesliga_creator"}
    }
    elems_miss = build_creator_broadcast_elements(render_miss, paths_cfg, assets_root, bg_ctx)
    assert not any(e.get("sub_type") == "goal_lower_third" for e in elems_miss)
    assert not any(e.get("sub_type") == "creator_goal_flash" for e in elems_miss)
