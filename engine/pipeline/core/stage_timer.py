"""Compact per-stage wall-clock timing helper for render & live_watcher pipelines.

Uses ``time.perf_counter()`` exclusively, emits machine-readable
``[TIMING_JSON] {...}`` lines from subprocesses, and formats a single compact
``[TIMING] wall=...s | ... | mode=... enc=... spec=...`` summary line at the end.
"""
from __future__ import annotations

import contextlib
import json
import time
from typing import Any, Dict, Iterator, Optional

TIMING_JSON_PREFIX = "[TIMING_JSON]"
TIMING_LINE_PREFIX = "[TIMING]"

CANONICAL_STAGE_ORDER = (
    "ingest",
    "build",
    "audit",
    "blender",
    "tts",
    "audio",
    "decode",
    "blend",
    "encode",
    "postpass",
    "replay",
    "stitch",
    "mux",
)


class StageTimer:
    """Lightweight wall-clock stage timer built on ``time.perf_counter()``."""

    def __init__(self, *, has_parallel: bool = False) -> None:
        self._t0: float = time.perf_counter()
        self._wall_frozen: Optional[float] = None
        self.has_parallel: bool = bool(has_parallel)
        self.stages: Dict[str, float] = {}
        self.meta: Dict[str, Any] = {}

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t_start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t_start)

    def add(self, name: str, seconds: float) -> None:
        if seconds is None:
            return
        val = max(0.0, float(seconds))
        self.stages[name] = self.stages.get(name, 0.0) + val

    def set_meta(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if v is not None and v != "":
                self.meta[k] = v

    def finish(self) -> float:
        if self._wall_frozen is None:
            self._wall_frozen = max(0.0, time.perf_counter() - self._t0)
        return self._wall_frozen

    def wall_sec(self) -> float:
        if self._wall_frozen is not None:
            return self._wall_frozen
        return max(0.0, time.perf_counter() - self._t0)

    def other_sec(self) -> Optional[float]:
        """Residual unaccounted time; omitted when parallel stages are present."""
        if self.has_parallel:
            return None
        wall = self.wall_sec()
        accounted = sum(self.stages.values())
        return max(0.0, wall - accounted)

    def merge_payload(
        self,
        payload: Optional[Dict[str, Any]],
        *,
        parallel: bool = False,
        as_stage: Optional[str] = None,
    ) -> None:
        """Merge a subprocess ``[TIMING_JSON]`` or child timer payload into this timer."""
        if not isinstance(payload, dict):
            return
        if parallel or payload.get("parallel"):
            self.has_parallel = True

        if as_stage:
            wall_val = payload.get("wall")
            if wall_val is not None:
                self.add(as_stage, float(wall_val))
        else:
            raw_stages = payload.get("stages")
            if isinstance(raw_stages, dict):
                for k, v in raw_stages.items():
                    if isinstance(v, (int, float)):
                        self.add(str(k), float(v))

        for mk in ("mode", "enc", "spec"):
            mv = payload.get(mk)
            if mv is not None and mv != "" and not self.meta.get(mk):
                self.meta[mk] = mv

    def to_payload(
        self,
        *,
        mode: Optional[str] = None,
        enc: Optional[str] = None,
        spec: Optional[str] = None,
        ready_to_mp4: Optional[float] = None,
    ) -> Dict[str, Any]:
        wall = round(self.wall_sec(), 3)
        payload: Dict[str, Any] = {
            "wall": wall,
            "stages": {k: round(v, 3) for k, v in self.stages.items()},
        }
        other = self.other_sec()
        if other is not None:
            payload["other"] = round(other, 3)
        if self.has_parallel:
            payload["parallel"] = True
        eff_mode = mode if mode is not None else self.meta.get("mode")
        eff_enc = enc if enc is not None else self.meta.get("enc")
        eff_spec = spec if spec is not None else self.meta.get("spec")
        eff_r2m = ready_to_mp4 if ready_to_mp4 is not None else self.meta.get("ready_to_mp4")
        if eff_mode is not None:
            payload["mode"] = str(eff_mode)
        if eff_enc is not None:
            payload["enc"] = str(eff_enc)
        if eff_spec is not None:
            payload["spec"] = str(eff_spec)
        if eff_r2m is not None:
            payload["ready_to_mp4"] = round(max(0.0, float(eff_r2m)), 3)
        return payload

    def format_json_line(
        self,
        *,
        mode: Optional[str] = None,
        enc: Optional[str] = None,
        spec: Optional[str] = None,
        ready_to_mp4: Optional[float] = None,
    ) -> str:
        payload = self.to_payload(mode=mode, enc=enc, spec=spec, ready_to_mp4=ready_to_mp4)
        return f"{TIMING_JSON_PREFIX} {json.dumps(payload, ensure_ascii=False)}"

    def format_summary_line(
        self,
        *,
        mode: Optional[str] = None,
        enc: Optional[str] = None,
        spec: Optional[str] = None,
        ready_to_mp4: Optional[float] = None,
    ) -> str:
        wall = self.wall_sec()
        parts = [f"wall={wall:.2f}s"]

        ordered_keys = [k for k in CANONICAL_STAGE_ORDER if k in self.stages]
        for k in self.stages:
            if k not in ordered_keys:
                ordered_keys.append(k)
        for k in ordered_keys:
            parts.append(f"{k}={self.stages[k]:.2f}s")

        other = self.other_sec()
        if other is not None:
            parts.append(f"other={other:.2f}s")

        eff_mode = str(mode if mode is not None else (self.meta.get("mode") or "unknown"))
        eff_enc = str(enc if enc is not None else (self.meta.get("enc") or "unknown"))
        eff_spec = str(spec if spec is not None else (self.meta.get("spec") or "none"))
        tail = f"mode={eff_mode} enc={eff_enc} spec={eff_spec}"

        eff_r2m = ready_to_mp4 if ready_to_mp4 is not None else self.meta.get("ready_to_mp4")
        if eff_r2m is not None:
            tail += f" ready_to_mp4={max(0.0, float(eff_r2m)):.2f}s"

        parts.append(tail)
        return f"{TIMING_LINE_PREFIX} " + " | ".join(parts)

    def emit_json(
        self,
        *,
        mode: Optional[str] = None,
        enc: Optional[str] = None,
        spec: Optional[str] = None,
        ready_to_mp4: Optional[float] = None,
    ) -> str:
        line = self.format_json_line(mode=mode, enc=enc, spec=spec, ready_to_mp4=ready_to_mp4)
        print(line, flush=True)
        return line

    def emit_summary(
        self,
        *,
        mode: Optional[str] = None,
        enc: Optional[str] = None,
        spec: Optional[str] = None,
        ready_to_mp4: Optional[float] = None,
    ) -> str:
        line = self.format_summary_line(mode=mode, enc=enc, spec=spec, ready_to_mp4=ready_to_mp4)
        print(line, flush=True)
        return line


def parse_timing_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract the last ``[TIMING_JSON] {...}`` payload from captured stdout text."""
    for ln in reversed((text or "").splitlines()):
        s = ln.strip()
        if TIMING_JSON_PREFIX in s:
            idx = s.find(TIMING_JSON_PREFIX) + len(TIMING_JSON_PREFIX)
            raw = s[idx:].strip()
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return None
