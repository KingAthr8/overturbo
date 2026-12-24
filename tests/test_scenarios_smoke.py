"""Fast logic/schema/timeline smoke tests for:
- All 12 config/scenarios/deadball_stress/deadball_*.json
- All 7 tests/fixtures/scenarios/*.json collections (every scenario entry)

Runs purely in Python (0 Blender / 0 video rendering), verifying:
1. Playbook / event-ingest conversion succeeds without exceptions.
2. Timeline generation produces duration > 0, non-empty entities & ball prop.
3. All numeric spawn/route/ball coordinates are finite (no NaN / Inf).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from engine.pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
from engine.pipeline.playbook_to_timeline import generate_timeline_from_playbook

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRESS_DIR = PROJECT_ROOT / "config" / "scenarios" / "deadball_stress"
FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "scenarios"


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def _validate_timeline(tl: dict[str, Any], label: str) -> None:
    assert isinstance(tl, dict), f"{label}: timeline is not a dict"
    dur = float(tl.get("duration_sec") or (tl.get("render") or {}).get("duration_sec") or 0.0)
    assert math.isfinite(dur) and dur > 0.5, f"{label}: invalid duration_sec={dur}"
    entities = tl.get("entities") or []
    assert len(entities) >= 1, f"{label}: expected at least 1 entity"
    props = tl.get("props") or []
    assert any(p.get("prop_entity_id") == "ball" for p in props), f"{label}: missing ball prop"
    for e in entities:
        _assert_all_finite(e.get("spawn_offset"), f"{label}.{e.get('entity_id')}.spawn_offset")
        for ai, act in enumerate(e.get("actions") or []):
            _assert_all_finite(act.get("routes"), f"{label}.{e.get('entity_id')}.actions[{ai}].routes")
    for p in props:
        if p.get("prop_entity_id") == "ball":
            _assert_all_finite(p.get("mode_timeline"), f"{label}.ball.mode_timeline")


STRESS_FILES = sorted(STRESS_DIR.glob("deadball_*.json"))


@pytest.mark.parametrize("scenario_path", STRESS_FILES, ids=[p.stem for p in STRESS_FILES])
def test_deadball_stress_scenario_smoke(scenario_path: Path):
    raw = json.loads(scenario_path.read_text(encoding="utf-8-sig"))
    if "playbook_type" in raw:
        pb = raw
    else:
        pb = convert_match_event_to_playbook(MatchEventPayload(**raw), project_root=PROJECT_ROOT)
    tl = generate_timeline_from_playbook(pb)
    _validate_timeline(tl, scenario_path.name)


def _collect_fixture_scenarios():
    cases = []
    for fpath in sorted(FIXTURES_DIR.glob("*.json")):
        data = json.loads(fpath.read_text(encoding="utf-8-sig"))
        for idx, entry in enumerate(data.get("scenarios") or []):
            sid = entry.get("id") or f"{fpath.stem}_{idx}"
            marks = []
            if entry.get("status") == "unsupported":
                marks.append(pytest.mark.xfail(reason=str(entry.get("unsupported_reason") or "status=unsupported"), strict=True))
            elif "playbook" not in entry and "event" not in entry and "payload" not in entry and "loader" in entry:
                marks.append(pytest.mark.xfail(reason=f"external loader fixture ({entry.get('loader')}), no inline playbook", strict=True))
            cases.append(pytest.param(fpath.name, sid, entry, id=f"{fpath.stem}::{sid}", marks=marks))
    return cases


@pytest.mark.parametrize("file_name,scenario_id,entry", _collect_fixture_scenarios())
def test_fixture_scenario_smoke(file_name: str, scenario_id: str, entry: dict[str, Any]):
    if "playbook" in entry and isinstance(entry["playbook"], dict):
        pb = dict(entry["playbook"])
    elif "event" in entry and isinstance(entry["event"], dict):
        pb = convert_match_event_to_playbook(MatchEventPayload(**entry["event"]), project_root=PROJECT_ROOT)
    elif "payload" in entry and isinstance(entry["payload"], dict):
        pb = convert_match_event_to_playbook(MatchEventPayload(**entry["payload"]), project_root=PROJECT_ROOT)
    else:
        pytest.fail(f"{file_name}::{scenario_id} has neither 'playbook' nor 'event'/'payload'")
    tl = generate_timeline_from_playbook(pb)
    _validate_timeline(tl, f"{file_name}::{scenario_id}")
