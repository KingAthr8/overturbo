"""Helpers for config/engine/action_playback.json (per-action playback bounds & reverse aliases).

Schema per action (all optional):
  source_action: str             render asset action_id to read frames/config from (e.g. reverse alias)
  reverse: bool                  play resolved frames in reverse order (e.g. F08..F01)
  swap_anchors: bool             swap start_anchor <-> end_anchor (and start_hub <-> end_hub) on source metadata
  end_frame: int                 last playable frame (drops Blender's duplicate closing frame)
  drop_duplicate_last: bool      drop the last frame found on disk
  loop_mode: "forward"|"pingpong"
  intro / loop / outro: {"start": int, "end": int}
"""
from __future__ import annotations

import copy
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


def get_action_playback_cfg(action_id: str, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Returns the per-action playback entry from action_playback.json, or {}."""
    if not action_id:
        return {}
    pb = cfg if isinstance(cfg, dict) else load_playback_cfg()
    act = (pb.get("actions") or {}).get(str(action_id).strip())
    return act if isinstance(act, dict) else {}


def resolve_source_action(action_id: str, cfg: Optional[Dict[str, Any]] = None) -> str:
    """Returns the underlying rendered sprite action_id (follows `source_action` alias if set)."""
    aid = str(action_id or "").strip()
    if not aid:
        return aid
    act = get_action_playback_cfg(aid, cfg=cfg)
    src = str(act.get("source_action") or "").strip()
    return src or aid


def is_reverse_action(action_id: str, cfg: Optional[Dict[str, Any]] = None) -> bool:
    """Returns True if action_id is configured for reverse playback."""
    return bool(get_action_playback_cfg(action_id, cfg=cfg).get("reverse", False))


def apply_playback_anchor_swap(
    meta: Dict[str, Any],
    action_id: str,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Returns a copy of `meta` adapted for a reverse/aliased playback action:
      - sets `id` and `action_id` to `action_id`
      - when `reverse` or `swap_anchors` is set, swaps `hubs.start_hub <-> hubs.end_hub`
        and swaps `start_anchor <-> end_anchor` for every view in `anchors_by_view`
        (so e.g. F08 becomes start_anchor and F01 becomes end_anchor).
    """
    act = get_action_playback_cfg(action_id, cfg=cfg)
    if not act:
        return meta
    src = str(act.get("source_action") or "").strip()
    do_swap = bool(act.get("reverse", False) or act.get("swap_anchors", False))
    if not src and not do_swap:
        return meta

    out = copy.deepcopy(meta)
    out["id"] = action_id
    out["action_id"] = action_id
    if src:
        out["source_action"] = src
    if act.get("reverse"):
        out["playback_reverse"] = True

    if do_swap:
        hubs = out.get("hubs")
        if isinstance(hubs, dict):
            sh, eh = hubs.get("start_hub"), hubs.get("end_hub")
            if sh is not None or eh is not None:
                hubs["start_hub"] = eh
                hubs["end_hub"] = sh
        abv = out.get("anchors_by_view")
        if isinstance(abv, dict):
            for view_cfg in abv.values():
                if not isinstance(view_cfg, dict):
                    continue
                has_s = "start_anchor" in view_cfg
                has_e = "end_anchor" in view_cfg
                if has_s or has_e:
                    s_anc = view_cfg.get("start_anchor")
                    e_anc = view_cfg.get("end_anchor")
                    if has_e:
                        view_cfg["start_anchor"] = e_anc
                    else:
                        view_cfg.pop("start_anchor", None)
                    if has_s:
                        view_cfg["end_anchor"] = s_anc
                    else:
                        view_cfg.pop("end_anchor", None)
    return out


def resolve_reverse_frames(
    frames: List[int],
    start_offset: int,
    num_frames: int,
    hold_last: bool = True,
) -> List[int]:
    """Returns exact 1-based source frame numbers played in reverse (e.g. [8, 7, ..., 1])."""
    if not frames or num_frames <= 0:
        return []
    rev = list(reversed(frames))
    off = max(0, int(start_offset))
    n = max(0, int(num_frames))
    if off >= len(rev):
        return [rev[-1]] * n if hold_last else []
    seq = rev[off : off + n]
    if hold_last and len(seq) < n:
        seq.extend([rev[-1]] * (n - len(seq)))
    return seq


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
