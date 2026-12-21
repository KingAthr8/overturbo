"""Helpers for config/engine/action_playback.json (per-action playback bounds).

Schema per action (all optional):
  end_frame: int                 last playable frame (drops Blender's duplicate closing frame)
  drop_duplicate_last: bool      drop the last frame found on disk
  loop_mode: "forward"|"pingpong"
  intro / loop / outro: {"start": int, "end": int}
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

_CFG: Optional[Dict[str, Any]] = None


def load_playback_cfg() -> Dict[str, Any]:
    global _CFG
    if _CFG is None:
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
                         "config", "engine", "action_playback.json")
        try:
            with open(p, "r", encoding="utf-8") as f:
                _CFG = json.load(f)
        except Exception:
            _CFG = {}
    return _CFG


def playback_last_frame(act: Dict[str, Any]) -> Optional[int]:
    """Effective last frame of the (forward) loop range, or None if unbounded."""
    if act.get("end_frame") is not None:
        return int(act["end_frame"])
    lp = act.get("loop_range")
    if isinstance(lp, dict) and lp.get("end") is not None:
        return int(lp["end"])
    return None


def apply_playback_bounds(frames: List[int], act: Dict[str, Any]) -> List[int]:
    """Restrict sorted frame numbers to the effective loop range."""
    out = list(frames)
    last = playback_last_frame(act)
    if last is not None:
        out = [f for f in out if f <= last] or out[:1]
    if act.get("drop_duplicate_last") and len(out) > 1:
        out = out[:-1]
    return out


def effective_loop_len(action_id: str, n_frames: int) -> int:
    """Effective loop length for an action with n_frames on disk (used by chunk splitter)."""
    act = (load_playback_cfg().get("actions") or {}).get(action_id) or {}
    first = int(act.get("start_frame", 1))
    frames = apply_playback_bounds(list(range(first, first + n_frames)), act)
    return max(1, len(frames))


# ---------------------------------------------------------------------------
# 3-phase playback (intro / loop / outro, forward | pingpong)
# ---------------------------------------------------------------------------
def _rng(d: Dict[str, Any]) -> List[int]:
    return list(range(int(d["start"]), int(d["end"]) + 1))


def is_three_phase(act: Dict[str, Any]) -> bool:
    return bool(act) and isinstance(act.get("intro"), dict) and isinstance(act.get("loop_range"), dict)


def loop_cycle(act: Dict[str, Any]) -> List[int]:
    """One full loop period. pingpong: lo..hi + (hi-1)..(lo+1) -> period 2*(hi-lo)."""
    lo, hi = int(act["loop_range"]["start"]), int(act["loop_range"]["end"])
    cyc = list(range(lo, hi + 1))
    if str(act.get("loop_mode", "forward")).lower() == "pingpong" and hi - lo >= 2:
        cyc += list(range(hi - 1, lo, -1))
    return cyc


def resolve_phase_frames(cfg: Dict[str, Any], start_offset: int, num_frames: int, has_outro: bool) -> List[int]:
    """Exact 1-based frame list for a (chunk of a) 3-phase action.

    start_offset: frames already played of this action before this chunk (0 = real action start;
                  intro only plays there; offset >= len(intro) jumps into the loop at
                  (offset - len(intro)) % period).
    has_outro:    True only for the chunk containing the real action end.

    Outro = gradual 1-frame unwind that starts early enough to END exactly at the clip end:
      right half (> mid): p+1 .. hi, then outro (e.g. 18,19,20)
      left half  (<= mid): p-1 .. lo, then intro reversed (3,2,1)
    The exit point is the loop frame p whose unwind length fits the remaining budget with
    the least slack (slack is held on the final upright frame); ties prefer an exit that
    keeps the current travel direction, then the latest exit. Clips too short for any
    unwind simply keep looping (no crash, no hard jump).
    """
    intro = _rng(cfg["intro"])
    outro = _rng(cfg["outro"]) if isinstance(cfg.get("outro"), dict) else []
    cyc = loop_cycle(cfg)
    lo, hi = int(cfg["loop_range"]["start"]), int(cfg["loop_range"]["end"])
    mid = lo + (hi - lo) // 2
    n = max(0, int(num_frames))
    off = max(0, int(start_offset))

    def body(g: int) -> int:
        return intro[g] if g < len(intro) else cyc[(g - len(intro)) % len(cyc)]

    def unwind(p: int) -> List[int]:
        if p > mid:
            return list(range(p + 1, hi + 1)) + outro
        return list(range(p - 1, lo - 1, -1)) + list(reversed(intro))

    if has_outro and outro and n > 0:
        best = None
        for i in range(0, n + 1):  # i = number of body frames before the unwind
            g = off + i - 1
            if g < len(intro):
                continue
            p = body(g)
            u = unwind(p)
            slack = (n - i) - len(u)
            if slack < 0:
                continue
            rising = body(g) > body(g - 1)
            reversal = (p > mid) != rising
            key = (slack, reversal, -i)
            if best is None or key < best[0]:
                best = (key, i, u)
        if best is not None:
            _, i, u = best
            frames = [body(off + k) for k in range(i)] + u
            frames += [frames[-1]] * (n - len(frames))
            return frames
    return [body(off + k) for k in range(n)]
