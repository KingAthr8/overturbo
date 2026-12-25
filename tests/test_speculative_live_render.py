"""Offline unit tests for speculative pre-rendering on DETECTED, visual fingerprint reuse, VAR discard, rollback, and DEGRADED gate."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import pytest

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))
if str(PROJ_ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "engine"))

from engine.pipeline.core.live_watcher import LiveMatchdayWatcher, LiveWatcherConfig


def _base_playbook() -> dict:
    return {
        "type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "face_mode": "stylized",
        "minute": "64'",
        "score_home": 1,
        "score_away": 0,
        "cast": {"striker": "kane", "gk": "flekken", "passer": "musiala"},
        "steps": [{"action": "powershot_r", "start_pos": [-14.0, -3.0], "target_pos": [-52.5, 1.5]}],
        "celebration_style": "celebrate_signature_siuu",
    }


def _make_watcher(tmp_path: Path, *, speculative_render: bool = True, render_fn=None, mux_fn=None) -> LiveMatchdayWatcher:
    w = LiveMatchdayWatcher(
        project_root=tmp_path,
        state_file=tmp_path / "inbox.json",
        config=LiveWatcherConfig(mode="auto_render", speculative_render=speculative_render),
        render_fn=render_fn,
    )
    if mux_fn is not None:
        w._mux_fn = mux_fn
    return w


def test_speculative_hit_reuses_video_and_muxes_fast(monkeypatch, tmp_path):
    monkeypatch.delenv("OVERTURBO_SPECULATIVE_RENDER", raising=False)
    render_calls = []
    mux_calls = []

    def _mock_render(pb, out_mp4):
        render_calls.append(Path(out_mp4))
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        Path(out_mp4).write_bytes(b"SPEC_VIDEO_BYTES")
        return Path(out_mp4)

    def _mock_mux(spec_mp4, pb, out_mp4):
        mux_calls.append((Path(spec_mp4), Path(out_mp4), pb.get("commentary_text")))
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        Path(out_mp4).write_bytes(Path(spec_mp4).read_bytes() + b"+TTS_AUDIO")
        return Path(out_mp4)

    w = _make_watcher(tmp_path, render_fn=_mock_render, mux_fn=_mock_mux)
    pb_det = _base_playbook()
    w.inbox["goal_1"] = {
        "item_id": "goal_1",
        "fixture_id": 9001,
        "minute": "64'",
        "scorer_name": "Kane",
        "status": "DETECTED",
        "speculative_hydration": {"playbook": copy.deepcopy(pb_det)},
        "hydration": None,
    }

    # 1. DETECTED -> speculative render into *_spec.mp4
    spec_p = w._render_speculative_item_sync("goal_1")
    assert spec_p is not None and spec_p.name.endswith("_spec.mp4") and spec_p.is_file()
    assert w.inbox["goal_1"]["speculative_state"] == "READY_CACHE"
    assert len(render_calls) == 1

    # 2. READY arrives with commentary text + audio override (visual fields IDENTICAL!)
    pb_ready = copy.deepcopy(pb_det)
    pb_ready["commentary_text"] = "TOOOOR! Harry Kane knallt den Ball ins Netz!"
    pb_ready["audio_override_wav"] = str(tmp_path / "tts.wav")
    w.inbox["goal_1"]["status"] = "READY"
    w.inbox["goal_1"]["hydration"] = {"playbook": pb_ready}

    t0 = time.perf_counter()
    url = w._render_inbox_item_sync("goal_1", auto_triggered=True)
    dt_ready = time.perf_counter() - t0

    assert url is not None
    assert dt_ready < 1.0
    assert len(render_calls) == 1, "Video must NOT be re-rendered on visual fingerprint hit!"
    assert len(mux_calls) == 1
    assert w.inbox["goal_1"]["status"] == "RENDERED"
    assert w.inbox["goal_1"]["speculative_state"] == "USED_MUX"
    assert not spec_p.exists(), "Orphaned *_spec.mp4 must be deleted after mux!"


def test_speculative_mismatch_invalidates_and_rebuilds(monkeypatch, tmp_path):
    monkeypatch.delenv("OVERTURBO_SPECULATIVE_RENDER", raising=False)
    render_calls = []

    def _mock_render(pb, out_mp4):
        render_calls.append(Path(out_mp4))
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        Path(out_mp4).write_bytes(b"VIDEO")
        return Path(out_mp4)

    w = _make_watcher(tmp_path, render_fn=_mock_render)
    pb_det = _base_playbook()
    w.inbox["goal_2"] = {
        "item_id": "goal_2",
        "fixture_id": 9002,
        "minute": "71'",
        "scorer_name": "Kane",
        "status": "DETECTED",
        "speculative_hydration": {"playbook": copy.deepcopy(pb_det)},
        "hydration": None,
    }

    spec_p = w._render_speculative_item_sync("goal_2")
    assert spec_p is not None and spec_p.is_file()

    # Commentary corrects assist & shot zone -> visual fingerprint MUST change!
    pb_ready = copy.deepcopy(pb_det)
    pb_ready["cast"]["passer"] = "olise"
    pb_ready["steps"][0]["start_pos"] = [-18.0, 5.0]
    w.inbox["goal_2"]["status"] = "READY"
    w.inbox["goal_2"]["hydration"] = {"playbook": pb_ready}

    url = w._render_inbox_item_sync("goal_2", auto_triggered=True)
    assert url is not None
    assert len(render_calls) == 2, "Visual mismatch must trigger full rebuild!"
    assert w.inbox["goal_2"]["speculative_state"] == "INVALIDATED"
    assert not spec_p.exists()


def test_speculative_var_discard_deletes_spec_file_and_blocks_final(monkeypatch, tmp_path):
    monkeypatch.delenv("OVERTURBO_SPECULATIVE_RENDER", raising=False)

    def _mock_render(pb, out_mp4):
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        Path(out_mp4).write_bytes(b"SPEC_VIDEO")
        return Path(out_mp4)

    w = _make_watcher(tmp_path, render_fn=_mock_render)
    w.inbox["goal_var"] = {
        "item_id": "goal_var",
        "fixture_id": 9003,
        "minute": "55'",
        "scorer_name": "Kane",
        "status": "DETECTED",
        "speculative_hydration": {"playbook": _base_playbook()},
        "hydration": None,
    }

    spec_p = w._render_speculative_item_sync("goal_var")
    assert spec_p is not None and spec_p.is_file()

    # VAR cancels goal
    w.inbox["goal_var"]["status"] = "CANCELLED_VAR"
    w._discard_speculative_item("goal_var")

    assert not spec_p.exists(), "*_spec.mp4 must be deleted on VAR discard"
    assert w.inbox["goal_var"]["speculative_state"] == "DISCARDED"
    assert w.inbox["goal_var"]["status"] == "CANCELLED_VAR"
    assert not list((tmp_path / "output").rglob("*.mp4")), "No final or spec MP4 may remain after VAR discard"


def test_speculative_blocked_preflight_does_not_render(monkeypatch, tmp_path):
    monkeypatch.delenv("OVERTURBO_SPECULATIVE_RENDER", raising=False)
    render_calls = []

    def _mock_render(pb, out_mp4):
        render_calls.append(out_mp4)
        return Path(out_mp4)

    w = _make_watcher(tmp_path, render_fn=_mock_render)
    pb_bad = _base_playbook()
    pb_bad["meta"] = {
        "provenance": {
            "player_remapped": [{"role": "shooter_id", "original": "xyz", "mapped": "kane", "team": "bayern_muenchen"}]
        }
    }
    w.inbox["goal_blk"] = {
        "item_id": "goal_blk",
        "fixture_id": 9004,
        "minute": "19'",
        "scorer_name": "Unknown",
        "status": "DETECTED",
        "speculative_hydration": {"playbook": pb_bad},
        "hydration": None,
    }

    res = w._render_speculative_item_sync("goal_blk")
    assert res is None
    assert len(render_calls) == 0
    assert w.inbox["goal_blk"]["speculative_state"] == "BLOCKED_PREFLIGHT"


def test_speculative_rollback_flag_and_env(monkeypatch, tmp_path):
    render_calls = []

    def _mock_render(pb, out_mp4):
        render_calls.append(out_mp4)
        return Path(out_mp4)

    # 1. Config speculative_render=False
    monkeypatch.delenv("OVERTURBO_SPECULATIVE_RENDER", raising=False)
    w_off = _make_watcher(tmp_path, speculative_render=False, render_fn=_mock_render)
    assert w_off._is_speculative_enabled() is False
    w_off.inbox["g1"] = {
        "item_id": "g1", "fixture_id": 9005, "minute": "10'", "scorer_name": "Kane",
        "status": "DETECTED", "speculative_hydration": {"playbook": _base_playbook()}, "hydration": None,
    }
    assert w_off._render_speculative_item_sync("g1") is None
    assert len(render_calls) == 0

    # 2. Env OVERTURBO_SPECULATIVE_RENDER=0 overrides config=True
    monkeypatch.setenv("OVERTURBO_SPECULATIVE_RENDER", "0")
    w_env = _make_watcher(tmp_path, speculative_render=True, render_fn=_mock_render)
    assert w_env._is_speculative_enabled() is False
    w_env.inbox["g2"] = {
        "item_id": "g2", "fixture_id": 9005, "minute": "11'", "scorer_name": "Kane",
        "status": "DETECTED", "speculative_hydration": {"playbook": _base_playbook()}, "hydration": None,
    }
    assert w_env._render_speculative_item_sync("g2") is None
    assert len(render_calls) == 0


def test_speculative_degraded_gate_preserved_on_hit(monkeypatch, tmp_path):
    monkeypatch.delenv("OVERTURBO_SPECULATIVE_RENDER", raising=False)

    def _mock_render_degraded(pb, out_mp4):
        p = Path(out_mp4)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"SPEC_DEGRADED")
        p.with_suffix(".composite_summary.json").write_text(
            json.dumps({"status": "DEGRADED", "missing_assets": [{"layer": "player_kane_idle"}]}),
            encoding="utf-8",
        )
        return p

    w = _make_watcher(tmp_path, render_fn=_mock_render_degraded)
    pb = _base_playbook()
    w.inbox["goal_deg"] = {
        "item_id": "goal_deg",
        "fixture_id": 9006,
        "minute": "88'",
        "scorer_name": "Kane",
        "status": "DETECTED",
        "speculative_hydration": {"playbook": copy.deepcopy(pb)},
        "hydration": None,
    }

    spec_p = w._render_speculative_item_sync("goal_deg")
    assert spec_p is not None

    pb_ready = copy.deepcopy(pb)
    pb_ready["commentary_text"] = "Tor in der 88. Minute!"
    w.inbox["goal_deg"]["status"] = "READY"
    w.inbox["goal_deg"]["hydration"] = {"playbook": pb_ready}

    url = w._render_inbox_item_sync("goal_deg", auto_triggered=True)
    assert url is not None
    it = w.inbox["goal_deg"]
    assert it["speculative_state"] == "USED_MUX"
    assert it["compositor_status"] == "DEGRADED"
    assert it["needs_approval"] is True
    assert "COMPOSITOR_DEGRADED" in str(it.get("approval_reason") or "")
    assert "player_kane_idle" in str(it.get("approval_reason") or "")
