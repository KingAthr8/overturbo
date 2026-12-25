"""Offline unit tests for StageTimer, [TIMING_JSON] parsing, [TIMING] summary, and [COMPOSITE_SUMMARY] stability."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parent.parent
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))
if str(PROJ_ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT / "engine"))

from engine.pipeline.core.live_watcher import LiveMatchdayWatcher, LiveWatcherConfig
from engine.pipeline.core.stage_timer import StageTimer, parse_timing_json


def test_parse_timing_json_and_composite_summary_unchanged():
    stdout = "\n".join([
        "[Compositor-CV2] Aktiv via OVERTURBO_COMPOSITOR=cv2",
        '[COMPOSITE_SUMMARY] {"status": "OK", "missing_assets": []}',
        "COMPOSITE OK",
        '[TIMING_JSON] {"wall": 1.85, "stages": {"decode": 0.42, "blend": 0.61, "encode": 0.72}, "other": 0.1, "mode": "cv2", "enc": "h264_qsv"}',
    ])

    summary = LiveMatchdayWatcher._parse_composite_summary(stdout)
    assert summary == {"status": "OK", "missing_assets": []}

    parsed = parse_timing_json(stdout)
    assert parsed is not None
    assert parsed["mode"] == "cv2"
    assert parsed["enc"] == "h264_qsv"
    assert parsed["stages"]["decode"] == 0.42
    assert parsed["stages"]["blend"] == 0.61
    assert parsed["stages"]["encode"] == 0.72

    assert parse_timing_json("no timing line here") is None
    assert parse_timing_json("[TIMING_JSON] {broken json") is None


def test_timing_summary_serial_parallel_and_live_watcher_used_mux(capsys, tmp_path):
    # 1. Serial timer includes canonical stage order, `other=`, and mode/enc/spec tail
    t_ser = StageTimer()
    t_ser.add("encode", 0.50)
    t_ser.add("decode", 0.25)
    t_ser.add("build", 0.10)
    t_ser._wall_frozen = 1.00
    line_ser = t_ser.format_summary_line(mode="cv2", enc="h264_qsv", spec="none")
    assert line_ser == "[TIMING] wall=1.00s | build=0.10s | decode=0.25s | encode=0.50s | other=0.15s | mode=cv2 enc=h264_qsv spec=none"

    # 2. Parallel merge omits `other=` and does NOT double-count `wall`
    t_par = StageTimer(has_parallel=True)
    t_par.merge_payload({"wall": 2.0, "stages": {"decode": 0.4, "encode": 1.4}, "mode": "cv2", "enc": "h264_qsv"}, parallel=True)
    t_par.merge_payload({"wall": 1.8, "stages": {"encode": 1.6}}, parallel=True, as_stage="replay")
    t_par.add("mux", 0.30)
    t_par._wall_frozen = 2.40
    line_par = t_par.format_summary_line(spec="none")
    assert "other=" not in line_par
    assert line_par == "[TIMING] wall=2.40s | decode=0.40s | encode=1.40s | replay=1.80s | mux=0.30s | mode=cv2 enc=h264_qsv spec=none"

    # 3. LiveWatcher speculative USED_MUX emits single [TIMING] line with ready_to_mp4=...s
    def _mock_render(pb, out_mp4):
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        Path(out_mp4).write_bytes(b"SPEC_BYTES")
        return Path(out_mp4)

    def _mock_mux(spec_mp4, pb, out_mp4):
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        Path(out_mp4).write_bytes(Path(spec_mp4).read_bytes() + b"+MUX")
        return Path(out_mp4)

    w = LiveMatchdayWatcher(
        project_root=tmp_path,
        state_file=tmp_path / "inbox.json",
        config=LiveWatcherConfig(mode="auto_render", speculative_render=True),
        render_fn=_mock_render,
    )
    w._mux_fn = _mock_mux
    pb = {
        "type": "open_play",
        "view": "front_view",
        "aspect_ratio": "9:16",
        "face_mode": "stylized",
        "minute": "64'",
        "score_home": 1,
        "score_away": 0,
        "cast": {"striker": "kane", "gk": "flekken"},
        "steps": [{"action": "powershot_r"}],
    }
    w.inbox["g1"] = {
        "item_id": "g1",
        "fixture_id": 9001,
        "minute": "64'",
        "scorer_name": "Kane",
        "status": "DETECTED",
        "speculative_hydration": {"playbook": copy.deepcopy(pb)},
        "hydration": None,
    }
    assert w._render_speculative_item_sync("g1") is not None
    capsys.readouterr()

    w.inbox["g1"]["status"] = "READY"
    w.inbox["g1"]["hydration"] = {"playbook": copy.deepcopy(pb)}
    url = w._render_inbox_item_sync("g1", auto_triggered=True)
    assert url is not None
    out_lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[TIMING]")]
    assert len(out_lines) == 1
    assert "spec=USED_MUX" in out_lines[0]
    assert "enc=copy" in out_lines[0]
    assert "ready_to_mp4=" in out_lines[0]
    assert "mux=" in out_lines[0]
