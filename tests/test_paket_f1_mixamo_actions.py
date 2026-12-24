# -*- coding: utf-8 -*-
"""
Regression tests for Paket F1:
1. SSOT action JSONs & 8-camera anchors for all 5 new Mixamo actions
   (jog, jockey_defend, block_chest_turn_r, block_chest_turn_l, silly_jump_celebrate).
2. Cached sprite-existence guard (has_rendered_action_sprite) & safe resolver fallbacks.
3. Deflection chest_block wiring (block_chest_turn_r/l contact_frame=12 sync + fallback).
4. Close-Up jump-apex bounding box & zero head clipping for silly_jump_celebrate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "engine"))

from engine.pipeline.core.action_library import (
    clear_rendered_action_cache,
    get_action_metadata,
    get_actions_for_role,
    has_rendered_action_sprite,
    load_action_library_manifest,
)
from engine.pipeline.core.celebration_closeup import (
    compute_closeup_crop_and_placement,
    compute_sprite_alpha_bbox,
    resolve_scorer_closeup_sprite,
)
from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook


NEW_F1_8CAM_ACTIONS = {
    "jog": ("HUB_RUN", "HUB_RUN", 26, 7),
    "jockey_defend": ("HUB_IDLE", "HUB_IDLE", 20, None),
}
NEW_F1_FRONT_CELEBRATIONS = {
    "silly_jump_celebrate": ("HUB_IDLE", "HUB_IDLE", 66, None),
}

EIGHT_CAMERAS = (
    "CAM_front",
    "CAM_back",
    "CAM_side_left",
    "CAM_side_right",
    "CAM_front_left",
    "CAM_front_right",
    "CAM_back_left",
    "CAM_back_right",
)


def _write_dummy_sprite(path: Path, size=(1024, 1080), box=(400, 350, 620, 750)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    for x in range(box[0], box[2]):
        for y in range(box[1], box[3]):
            im.putpixel((x, y), (210, 40, 40, 255))
    im.save(path)


def test_f1_ssot_configs_anchors_and_manifest():
    from engine.pipeline.core.action_library import get_front_cam_celebrations

    manifest = load_action_library_manifest()
    outfield = get_actions_for_role("outfield", manifest=manifest)
    front_celebs = get_front_cam_celebrations(manifest=manifest)
    assert manifest["roles"]["outfield"]["action_count"] == 31
    assert len(outfield) == 31
    assert len(front_celebs) == 7

    for act_id, (hub_s, hub_e, exp_end, exp_contact) in NEW_F1_8CAM_ACTIONS.items():
        assert act_id in outfield, f"{act_id} missing from outfield action library"
        meta = get_action_metadata(act_id)
        assert meta["action_id"] == act_id
        assert meta["blender_action"] == act_id
        assert meta["timing"]["frame_start"] == 1
        assert meta["timing"]["frame_end"] == exp_end
        if exp_contact is not None:
            assert meta["timing"]["contact_frame"] == exp_contact
        assert meta["hubs"]["start_hub"] == hub_s
        assert meta["hubs"]["end_hub"] == hub_e
        anchors = meta.get("anchors_by_view") or {}
        for cam in EIGHT_CAMERAS:
            assert cam in anchors, f"{act_id} missing projected anchor for {cam}"
            assert "start_anchor" in anchors[cam] and "end_anchor" in anchors[cam]

    for act_id, (hub_s, hub_e, exp_end, exp_contact) in NEW_F1_FRONT_CELEBRATIONS.items():
        assert act_id in front_celebs, f"{act_id} missing from front_cam_celebrations"
        meta = get_action_metadata(act_id)
        assert meta["action_id"] == act_id
        assert meta["blender_action"] == act_id
        assert meta["timing"]["frame_start"] == 1
        assert meta["timing"]["frame_end"] == exp_end
        assert meta["hubs"]["start_hub"] == hub_s
        assert meta["hubs"]["end_hub"] == hub_e
        anchors = meta.get("anchors_by_view") or {}
        assert "CAM_front" in anchors
        assert "start_anchor" in anchors["CAM_front"] and "end_anchor" in anchors["CAM_front"]


def test_has_rendered_action_sprite_guard_and_cache(tmp_path):
    clear_rendered_action_cache()
    assert not has_rendered_action_sprite(tmp_path, "vfb_stuttgart", "away", "fuehrich", "jog", view="CAM_front")

    sprite_p = tmp_path / "assets" / "actions" / "vfb_stuttgart" / "away" / "fuehrich" / "jog" / "CAM_front" / "0001.webp"
    sprite_p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(sprite_p, format="WEBP")

    clear_rendered_action_cache()
    assert has_rendered_action_sprite(tmp_path, "vfb_stuttgart", "away", "fuehrich", "jog", view="CAM_front", face_mode="photo")
    assert has_rendered_action_sprite(tmp_path, "vfb_stuttgart", "away", "fuehrich", "jog", face_mode="photo")
    assert not has_rendered_action_sprite(tmp_path, "vfb_stuttgart", "away", "fuehrich", "jog", view="CAM_back", face_mode="photo")


def test_deflection_chest_block_sync_and_safe_fallback(monkeypatch):
    raw = json.loads((PROJECT_ROOT / "config" / "scenarios" / "shot_deflected_goal.json").read_text(encoding="utf-8-sig"))
    raw["view"] = "front_view"
    raw["target_goal_side"] = "home"
    raw["deflect_style"] = "chest_block"

    # 1. When block_chest_turn sprites are absent -> safe fallback to receive_r/l
    monkeypatch.setattr("engine.pipeline.core.action_library.has_rendered_action_sprite", lambda *a, **k: False)
    monkeypatch.setattr("pipeline.core.action_library.has_rendered_action_sprite", lambda *a, **k: False)
    pb_fb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    tl_fb = generate_timeline_from_playbook(pb_fb)
    def_fb = next(e for e in tl_fb["entities"] if e.get("entity_id") == "player_pieper")
    acts_fb = [a["action_id"] for a in def_fb["actions"]]
    assert any(a in ("receive_r", "receive_l") for a in acts_fb), f"Expected safe fallback receive_r/l, got {acts_fb}"

    # 2. Auch bei vorhandenen Sprites nutzt die Deflection aktives receive_r/l (kein archiviertes block_chest_turn_*)
    #    und richtet den Kontakt sauber an t_deflect aus.
    monkeypatch.setattr("engine.pipeline.core.action_library.has_rendered_action_sprite", lambda *a, **k: True)
    monkeypatch.setattr("pipeline.core.action_library.has_rendered_action_sprite", lambda *a, **k: True)
    pb_ok = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    tl_ok = generate_timeline_from_playbook(pb_ok)
    t_deflect = float(tl_ok["goal_event"]["t_deflect"])
    def_ok = next(e for e in tl_ok["entities"] if e.get("entity_id") == "player_pieper")

    t_cur = 0.0
    deflect_start = None
    deflect_act = None
    deflect_dur = 0.0
    for act in def_ok["actions"]:
        if act["action_id"] in ("receive_r", "receive_l"):
            deflect_start = t_cur
            deflect_act = act["action_id"]
            deflect_dur = float(act["duration_sec"])
            break
        t_cur += float(act["duration_sec"])

    assert deflect_act in ("receive_r", "receive_l")
    assert deflect_start is not None
    assert deflect_start - 0.05 <= t_deflect <= deflect_start + deflect_dur + 0.05, (
        f"receive deflection window [{deflect_start:.3f}..{deflect_start + deflect_dur:.3f}s] must cover t_deflect ({t_deflect:.3f}s)"
    )


def test_silly_jump_celebrate_priority_and_jump_apex_headroom(tmp_path):
    mock_assets = tmp_path / "assets"
    cel_dir = mock_assets / "actions" / "vfb_stuttgart" / "away" / "fuehrich" / "raise_arms" / "CAM_front"
    for fn in range(1, 13):
        _write_dummy_sprite(cel_dir / f"{fn:04d}.png", box=(400, 380, 620, 740))

    # 1. Without silly_jump_celebrate -> falls back to raise_arms
    res_fb = resolve_scorer_closeup_sprite(mock_assets, "vfb_stuttgart", "away", "fuehrich", face_mode="photo")
    assert res_fb is not None and res_fb["action_id"] == "raise_arms"

    # 2. With silly_jump_celebrate (66 frames, jump apex at frame 28 = index 27 with top y=210!)
    jump_dir = mock_assets / "actions" / "vfb_stuttgart" / "away" / "fuehrich" / "silly_jump_celebrate" / "CAM_front"
    jump_dir.mkdir(parents=True, exist_ok=True)
    # Create 66 lightweight 1024x1080 frames; frame 28 (index 27) jumps 150px higher (top y=210)
    base_img = Image.new("RGBA", (1024, 1080), (0, 0, 0, 0))
    base_img.paste((220, 30, 30, 255), (400, 360, 620, 740))
    apex_img = Image.new("RGBA", (1024, 1080), (0, 0, 0, 0))
    apex_img.paste((220, 30, 30, 255), (360, 210, 660, 580))
    for fn in range(1, 67):
        (apex_img if fn in (27, 28, 29) else base_img).save(jump_dir / f"{fn:04d}.png", compress_level=1)

    res_jump = resolve_scorer_closeup_sprite(
        mock_assets, "vfb_stuttgart", "away", "fuehrich", celebration_style="silly_jump_celebrate", face_mode="photo"
    )
    assert res_jump is not None
    assert res_jump["action_id"] == "silly_jump_celebrate"
    assert res_jump["camera"] == "CAM_front"

    img_w, img_h, bbox = compute_sprite_alpha_bbox(res_jump["sample_files"])
    assert bbox[1] == 210, f"Dense alpha bbox must catch jump apex top y=210, got {bbox[1]}"

    framing = compute_closeup_crop_and_placement(
        img_w, img_h, bbox, 1440, 2560, is_native_closeup=False, action_id="silly_jump_celebrate"
    )
    # Top of crop MUST be strictly above jump apex (y=210) -> ZERO head clipping!
    assert framing["crop_y"] <= 210 - 18, f"Expected generous headroom above y=210, got crop_y={framing['crop_y']}"
    assert framing["overlay_y"] >= int(2560 * 0.12)
    assert framing["overlay_x"] >= 0 and framing["overlay_x"] + framing["scaled_w"] <= 1440


def test_f1_5_jog_anti_treadmill_and_selective_jockey_defend():
    """
    Paket F1.5 realism checks on real_bundesliga_stuttgart_goal & shot_deflected_goal:
    1. At most 2 closest defenders perform jockey_defend (never the whole defense).
    2. Every jockey_defend ends cleanly by t_goal (never continues defending after goal).
    3. Multiple jockey_defend actors use staggered start_frame (no synchronized clone bobbing).
    4. Every jog action covers real visible ground (>= 38px) — zero treadmill jogging in place.
    """
    import math

    for scen_name, extra in (
        ("real_bundesliga_stuttgart_goal", {}),
        ("shot_deflected_goal", {"deflect_style": "chest_block"}),
    ):
        raw = json.loads((PROJECT_ROOT / "config" / "scenarios" / f"{scen_name}.json").read_text(encoding="utf-8-sig"))
        raw["view"] = "front_view"
        raw["target_goal_side"] = "home"
        raw.update(extra)

        pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
        tl = generate_timeline_from_playbook(pb)
        t_goal = float((tl.get("goal_event") or {}).get("t_goal") or 3.0)

        jockey_entities = []
        jockey_start_frames = []
        for ent in tl.get("entities", []):
            t_cur = 0.0
            has_jockey = False
            for act in ent.get("actions", []):
                aid = act.get("action_id", "")
                dur = float(act.get("duration_sec") or 0.0)
                t0 = float(act["t_start"]) if act.get("t_start") is not None else t_cur
                t1 = t0 + dur
                routes = act.get("routes") or []
                dx = float(routes[-1].get("x", 0.0)) if routes else 0.0
                dy = float(routes[-1].get("y", 0.0)) if routes else 0.0
                dist_px = math.hypot(dx, dy)

                if aid == "jog":
                    assert dist_px >= 38.0, (
                        f"{scen_name}/{ent['entity_id']}: treadmill jog detected (dist={dist_px:.1f}px < 38px)"
                    )
                if aid == "jockey_defend":
                    has_jockey = True
                    jockey_start_frames.append(int(act.get("start_frame", 1)))
                    assert t1 <= t_goal + 0.03, (
                        f"{scen_name}/{ent['entity_id']}: jockey_defend continues past t_goal "
                        f"({t1:.3f}s > {t_goal:.3f}s)"
                    )
                t_cur = t1
            if has_jockey:
                jockey_entities.append(ent["entity_id"])

        assert len(jockey_entities) <= 2, (
            f"{scen_name}: expected at most 2 jockey_defend defenders, got {len(jockey_entities)}: {jockey_entities}"
        )
        if len(jockey_entities) == 2:
            assert len(set(jockey_start_frames)) >= 2, (
                f"{scen_name}: 2 jockey_defend defenders must have staggered start_frame, got {jockey_start_frames}"
            )

