"""Regression tests for Batch 2a.1 deadball realism fixes:
1. Short-corner Leg 1 uses 45-degree diagonal camera on both home and away sides.
2. Short-corner defense reacts promptly after t_short_receive with an active presser.
3. Direct freekick defenders hold a clean offside line (no lonely post-sticker in 5m box).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAGONAL_VIEWS = {"CAM_front_left", "CAM_front_right", "CAM_back_left", "CAM_back_right"}


def test_short_corner_leg1_diagonal_cam_and_active_presser():
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    raw = json.loads((PROJECT_ROOT / "config/scenarios/deadball_07_corner_short_finesse.json").read_text(encoding="utf-8-sig"))
    for goal_side in ("home", "away"):
        payload = dict(raw, target_goal_side=goal_side)
        pb_obj = convert_match_event_to_playbook(MatchEventPayload(**payload), project_root=PROJECT_ROOT)
        pb = pb_obj.model_dump() if hasattr(pb_obj, "model_dump") else dict(pb_obj)
        pb["goal_side"] = goal_side
        tl = generate_timeline_from_playbook(pb)

        srec = next(e for e in tl["entities"] if e.get("entity_id") == "player_short_receiver")
        leg1 = next(a for a in srec["actions"] if a.get("action_id") == "fast_run")
        assert leg1.get("view") in DIAGONAL_VIEWS, (
            f"goal_side={goal_side}: expected 45-deg diagonal view for Leg 1, got {leg1.get('view')}"
        )

        # At least one box defender must react promptly (< 1.5s) and move clearly toward the ball carrier
        defs = [e for e in tl["entities"] if e.get("is_defense_chain")]
        assert defs, "Expected corner_box_defense defenders"
        max_move_px = 0.0
        min_react_t = 99.0
        for d in defs:
            t_cur = 0.0
            for act in (d.get("actions") or []):
                aid = act.get("action_id")
                if aid in ("fast_run", "jockey_defend", "jog"):
                    min_react_t = min(min_react_t, t_cur)
                    rts = act.get("routes") or []
                    if len(rts) >= 2:
                        r0x, r0y = float(rts[0]["x"]), float(rts[0]["y"])
                        mv = max(math.hypot(float(r["x"]) - r0x, float(r["y"]) - r0y) for r in rts[1:])
                        max_move_px = max(max_move_px, mv)
                    break
                t_cur += float(act.get("duration_sec", 0.0))
        assert min_react_t < 1.5, f"goal_side={goal_side}: defenders reacted too late ({min_react_t:.2f}s)"
        assert max_move_px >= 45.0, f"goal_side={goal_side}: expected active presser to close down (max_move_px={max_move_px:.1f})"


def test_freekick_direct_wall_offside_line_no_post_sticker():
    from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

    raw = json.loads((PROJECT_ROOT / "config/scenarios/deadball_03_freekick_direct_left_wall.json").read_text(encoding="utf-8-sig"))
    for goal_side in ("home", "away"):
        payload = dict(raw, view="front_view", target_goal_side=goal_side)
        pb_obj = convert_match_event_to_playbook(MatchEventPayload(**payload), project_root=PROJECT_ROOT)
        pb = pb_obj.model_dump() if hasattr(pb_obj, "model_dump") else dict(pb_obj)
        pb["goal_side"] = goal_side
        tl = generate_timeline_from_playbook(pb)

        fk_defs = [e for e in tl["entities"] if str(e.get("entity_id", "")).startswith("defense_fk_defender_")]
        assert fk_defs, "Expected defense_fk_defender_* entities"
        for d in fk_defs:
            sy = float(d["spawn_offset"]["y"])
            # Front view goal line is ~706.5 px; 5m box ends around ~738 px.
            # No defender may camp at y < 745 px right next to the goal post!
            assert sy >= 745.0, (
                f"goal_side={goal_side}: {d['entity_id']} ({d.get('player_id')}) stuck near goal line at y={sy}"
            )
