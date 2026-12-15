#!/usr/bin/env python3
"""
Spieltags-Batch-Runner für Overturbo (`scripts/run_matchday.py`).
- `--dry-run`: Pre-Flight-Validierung (Klubs lokal, `core_15`-Kader, Kit-Clash-Check) +
  2-Beat-Kommentar- & Lower-Third-Vorschau mit 0 Credits und 0 Render.
- Live-Modus: Führt für jedes Event sequenziell die reguläre 3-Akt- & 3-Bus-Master-Pipeline
  aus, schreibt `matchday_report.json` und erzeugt mit `--stitch-reel` optional eine
  durchgängige `matchday_reel.mp4` (`1080p/30fps/44.1kHz`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))


def _hex_to_rgb(hex_color: str) -> Optional[Tuple[int, int, int]]:
    s = str(hex_color or "").strip()
    if not re.match(r"^#[0-9A-Fa-f]{6}$", s):
        return None
    return int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)


def check_kit_clash(
    home_club: str,
    away_club: str,
    root: Path = ROOT,
    min_rgb_dist: float = 75.0,
) -> Dict[str, Any]:
    """Prüft RGB-Abstand zwischen `kits.home.shirt` beider Klubs sowie GK-Kit vs. gegnerischem Feldspieler-Kit (cache-sicher)."""
    def _load_club_cfg(cid: str) -> Dict[str, Any]:
        cfile = root / "config" / "clubs" / f"{cid}.json"
        if not cfile.is_file():
            return {}
        return json.loads(cfile.read_text(encoding="utf-8-sig"))

    def _cached_gk_kits(cid: str) -> List[str]:
        cdir = root / "assets" / "actions_stylized" / cid
        if not cdir.is_dir():
            return []
        return sorted(d.name for d in cdir.iterdir() if d.is_dir() and d.name.startswith("gk_"))

    h_cfg = _load_club_cfg(home_club)
    a_cfg = _load_club_cfg(away_club)
    h_hex = str(((h_cfg.get("kits") or {}).get("home") or {}).get("shirt") or "")
    a_hex = str(((a_cfg.get("kits") or {}).get("home") or {}).get("shirt") or "")
    h_rgb = _hex_to_rgb(h_hex)
    a_rgb = _hex_to_rgb(a_hex)
    if h_rgb is None or a_rgb is None:
        return {
            "clash": False, "rgb_distance": None, "home_shirt": h_hex, "away_shirt": a_hex,
            "reason": "missing_color", "gk_clash": False, "gk_clash_warnings": [], "gk_kit_overrides": {},
        }

    dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(h_rgb, a_rgb)))
    both_white = all(v > 215 for v in h_rgb) and all(v > 215 for v in a_rgb)
    clash = bool(dist < min_rgb_dist or both_white)

    # GK-vs-Feldspieler Kit-Clash-Check (strikter Cache-Guard!)
    gk_warnings: List[str] = []
    gk_overrides: Dict[str, str] = {}
    for gk_side, gk_cid, gk_cfg, opp_cid, opp_hex, opp_rgb in (
        ("home_gk", home_club, h_cfg, away_club, a_hex, a_rgb),
        ("away_gk", away_club, a_cfg, home_club, h_hex, h_rgb),
    ):
        gk_hex = str(((gk_cfg.get("kits") or {}).get("gk") or {}).get("shirt") or "")
        gk_rgb = _hex_to_rgb(gk_hex)
        if gk_rgb is None:
            continue
        gk_dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(gk_rgb, opp_rgb)))
        gk_both_white = all(v > 215 for v in gk_rgb) and all(v > 215 for v in opp_rgb)
        if gk_dist < min_rgb_dist or gk_both_white:
            cached_gks = _cached_gk_kits(gk_cid)
            alt_gks = [k for k in cached_gks if k != "gk_home"]
            if alt_gks:
                gk_overrides[gk_side] = alt_gks[0]
            else:
                gk_warnings.append(
                    f"GK-Kit-Clash: {gk_cid} (gk_home {gk_hex}) vs. {opp_cid} (home {opp_hex}, dist={gk_dist:.1f}); "
                    f"kein alternatives GK-Kit lokal gecacht -> bleibe sicher bei gk_home"
                )

    return {
        "clash": clash,
        "rgb_distance": round(dist, 1),
        "home_shirt": h_hex,
        "away_shirt": a_hex,
        "reason": "near_white_clash" if both_white else ("low_rgb_distance" if dist < min_rgb_dist else "ok"),
        "gk_clash": len(gk_warnings) > 0 or len(gk_overrides) > 0,
        "gk_clash_warnings": gk_warnings,
        "gk_kit_overrides": gk_overrides,
    }


def _load_core15_sets(club: str, root: Path) -> Tuple[set[str], set[str]]:
    pdir = root / "config" / "players" / club
    out_set: set[str] = set()
    gk_set: set[str] = set()
    if not pdir.is_dir():
        return out_set, gk_set
    for pf in pdir.glob("*.json"):
        try:
            d = json.loads(pf.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if str(d.get("render_tier") or "").lower() != "core_15":
            continue
        pid = str(d.get("player_id") or pf.stem).strip().lower()
        if str(d.get("role") or "").lower() == "gk":
            gk_set.add(pid)
        else:
            out_set.add(pid)
    return out_set, gk_set


def validate_matchday_event(ev: Dict[str, Any], root: Path = ROOT) -> Dict[str, Any]:
    """Validiert ein Spieltags-Event gegen lokale Sprites, `core_15`-Kader und Kit-Kontrast."""
    ht = str(ev.get("home_team") or "").strip().lower()
    at = str(ev.get("away_team") or "").strip().lower()
    atk = str(ev.get("attacking_team") or ht).strip().lower()
    def_club = at if atk == ht else ht
    shooter_id = str(ev.get("shooter_id") or "").strip().lower()
    gk_id = str(ev.get("goalkeeper_id") or "").strip().lower()

    errors: List[str] = []
    warnings: List[str] = []

    for cid in (ht, at):
        c_home = root / "assets" / "actions_stylized" / cid / "home"
        c_gk = root / "assets" / "actions_stylized" / cid / "gk_home"
        if not c_home.is_dir() or not c_gk.is_dir():
            errors.append(f"Klub '{cid}' fehlt lokal in assets/actions_stylized/")

    atk_out, _ = _load_core15_sets(atk, root)
    _, def_gk = _load_core15_sets(def_club, root)
    if shooter_id and shooter_id not in atk_out:
        errors.append(f"Torschütze '{shooter_id}' ist nicht in {atk} core_15")
    if gk_id and gk_id not in def_gk:
        errors.append(f"Torwart '{gk_id}' ist nicht in {def_club} core_15 GK ({sorted(def_gk)})")

    clash_info = check_kit_clash(ht, at, root=root)
    if clash_info["clash"]:
        warnings.append(
            f"Kit-Clash-Warnung: {ht} ({clash_info['home_shirt']}) vs. {at} ({clash_info['away_shirt']}), "
            f"RGB-Abstand={clash_info['rgb_distance']}"
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "kit_clash": clash_info,
    }


def _build_event_payload_and_timelines(ev: Dict[str, Any], idx: int, face_mode: str, root: Path):
    from pipeline.core.event_ingest import MatchEventPayload, convert_match_event_to_playbook
    from pipeline.core.goal_review_replay import build_deadball_3act_timelines
    from pipeline.core.live_ingest_helpers import resolve_player_display

    ht = str(ev["home_team"]).strip().lower()
    at = str(ev["away_team"]).strip().lower()
    atk = str(ev.get("attacking_team") or ht).strip().lower()
    pb_type = str(ev.get("event_type") or "open_play").strip().lower()
    outcome = str(ev.get("outcome") or "goal").strip().lower()
    shooter_id = str(ev.get("shooter_id") or "").strip().lower()

    payload_dict = {
        "event_type": pb_type,
        "run_mode": str(ev.get("run_mode") or "competitive_mode"),
        "home_team": ht,
        "away_team": at,
        "attacking_team": atk,
        "score_home": int(ev.get("score_home", 0)),
        "score_away": int(ev.get("score_away", 0)),
        "minute": str(ev.get("minute") or "45"),
        "shooter_id": shooter_id or None,
        "goalkeeper_id": str(ev.get("goalkeeper_id") or "").strip().lower() or None,
        "finish_type": ev.get("finish_type"),
        "shot_type": ev.get("shot_type"),
        "outcome": outcome,
        "ticker_text": ev.get("ticker_text"),
        "start_x": ev.get("start_x"),
        "start_y": ev.get("start_y"),
        "target": ev.get("target"),
        "corner_side": ev.get("corner_side"),
        "view": "front_to_closeup_to_goal_replay",
        "fixture_id": int(ev.get("fixture_id") or (9800 + idx)),
    }
    payload = MatchEventPayload(**{k: v for k, v in payload_dict.items() if v is not None})
    pb = convert_match_event_to_playbook(payload)
    base_out = f"{idx:02d}_{ht}_vs_{at}_{shooter_id or 'goal'}"
    tl12, tl3, meta = build_deadball_3act_timelines(pb, base_out_name=base_out, eff_face_mode=face_mode)

    if outcome != "goal":
        tl12.setdefault("render", {})["outcome"] = outcome
        tl12["render"]["cast"] = pb.get("cast") or {}
        if ev.get("gk_behavior"):
            tl12.setdefault("goal_event", {})["gk_behavior"] = ev["gk_behavior"]
            tl12["goal_event"]["is_goal"] = False
            tl3.setdefault("goal_event", {})["is_goal"] = False

    lt_name, lt_num = resolve_player_display(
        shooter_id, atk, root, display_overrides=ev.get("player_display_overrides")
    )
    return pb, tl12, tl3, meta, base_out, lt_name, lt_num


def preview_matchday(manifest_path: Path, root: Path = ROOT) -> Dict[str, Any]:
    """0-Credit, 0-Render Dry-Run über alle Events im Manifest."""
    from pipeline.core.commentary_director import build_commentary_script

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    events = list(manifest.get("events") or [])
    items: List[Dict[str, Any]] = []
    clashes = 0
    invalid = 0

    for idx, ev in enumerate(events, start=1):
        val = validate_matchday_event(ev, root=root)
        if not val["valid"]:
            invalid += 1
        if val["kit_clash"]["clash"]:
            clashes += 1

        pb, tl12, tl3, meta, base_out, lt_name, lt_num = _build_event_payload_and_timelines(ev, idx, "stylized", root)
        sc = build_commentary_script(tl12, playbook=pb, project_root=root)
        items.append({
            "index": idx,
            "matchup": f"{ev['home_team']} vs {ev['away_team']}",
            "minute": str(ev.get("minute", "")),
            "score_before": f"{ev.get('score_home', 0)}:{ev.get('score_away', 0)}",
            "playbook_type": pb.get("playbook_type"),
            "lower_third": f"#{lt_num or '?'} {lt_name}",
            "valid": val["valid"],
            "errors": val["errors"],
            "warnings": val["warnings"],
            "kit_rgb_dist": val["kit_clash"]["rgb_distance"],
            "setup_beat": sc["setup_beat"],
            "goal_beat": sc["goal_beat"],
        })

    return {
        "title": manifest.get("title", manifest_path.stem),
        "total_events": len(items),
        "invalid_count": invalid,
        "clash_count": clashes,
        "items": items,
    }


def _stitch_reel(clip_paths: List[Path], out_reel: Path, ffmpeg_exe: str) -> Path:
    """Fügt alle gerenderten 3-Akt-Clips einheitlich zu `matchday_reel.mp4` (1080p/30fps/44.1kHz) zusammen."""
    cmd = [ffmpeg_exe, "-nostdin", "-y"]
    filter_parts: List[str] = []
    concat_inputs: List[str] = []
    for i, cp in enumerate(clip_paths):
        cmd += ["-i", str(cp)]
        filter_parts.append(
            f"[{i}:v]scale=1080:1920:force_original_aspect_ratio=decrease,"
            f"pad=1080:1920:(ow-iw)/2:(oh-ih)/2,fps=30,setsar=1[v{i}]"
        )
        filter_parts.append(f"[{i}:a]aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo[a{i}]")
        concat_inputs.extend([f"[v{i}]", f"[a{i}]"])

    filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(clip_paths)}:v=1:a=1[vout][aout]")
    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        str(out_reel),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out_reel


async def run_matchday_live(
    manifest_path: Path,
    out_dir: Path,
    root: Path = ROOT,
    stitch_reel: bool = False,
    face_mode: str = "stylized",
    tts_provider: str = "elevenlabs",
) -> Dict[str, Any]:
    from dotenv import load_dotenv
    load_dotenv(root / ".env")
    os.environ["OVERTURBO_TTS_PROVIDER"] = tts_provider

    import api.main as api_main
    from pipeline.core.audio_director import resolve_ffmpeg_and_ffprobe
    from pipeline.core.commentary_director import build_commentary_track

    paths_cfg = api_main.load_paths_config(api_main.PATHS_JSON, face_mode=face_mode)
    ffmpeg_exe, ffprobe_exe = resolve_ffmpeg_and_ffprobe(paths_cfg)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    events = list(manifest.get("events") or [])
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered_clips: List[Path] = []
    report_items: List[Dict[str, Any]] = []

    for idx, ev in enumerate(events, start=1):
        val = validate_matchday_event(ev, root=root)
        if not val["valid"]:
            report_items.append({"index": idx, "status": "failed", "errors": val["errors"]})
            continue

        pb, tl12, tl3, meta, base_out, lt_name, lt_num = _build_event_payload_and_timelines(ev, idx, face_mode, root)
        job_id = f"matchday_{base_out}"
        await api_main.run_deadball_3act_pipeline(
            tl12, tl3, meta, job_id, base_out, pb_type=str(pb.get("playbook_type") or "open_play"), face_mode=face_mode
        )
        st = api_main.JOB_STORE.get(job_id, {})
        ht = str(ev["home_team"]).strip().lower()
        at = str(ev["away_team"]).strip().lower()
        src_mp4 = root / "matchday" / f"{ht}_{at}" / f"{base_out}_3act_goal_replay.mp4"
        dst_mp4 = out_dir / f"{base_out}.mp4"
        shutil.copy2(src_mp4, dst_mp4)
        rendered_clips.append(dst_mp4)

        dur = float(subprocess.check_output(
            [ffprobe_exe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(dst_mp4)],
            text=True,
        ).strip())
        eb = subprocess.run([ffmpeg_exe, "-i", str(dst_mp4), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
        i_line = [l.strip() for l in eb.stderr.splitlines() if l.strip().startswith("I:")]
        lufs = i_line[-1] if i_line else "?"
        cres = build_commentary_track(
            tl_act12=tl12, total_dur=dur, out_wav=out_dir / f"_{base_out}.chk.wav",
            playbook={"playbook_type": pb.get("playbook_type"), "outcome": ev.get("outcome", "goal"), "cast": pb.get("cast") or {}},
            provider=tts_provider, project_root=root, ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe,
        )
        (out_dir / f"_{base_out}.chk.wav").unlink(missing_ok=True)

        report_items.append({
            "index": idx,
            "status": st.get("status", "unknown"),
            "clip": str(dst_mp4),
            "duration_sec": round(dur, 2),
            "lufs": lufs,
            "lower_third": f"#{lt_num or '?'} {lt_name}",
            "tts_model": cres.get("model_used"),
            "tts_cache_hit": cres.get("goal_cache_hit"),
        })

    reel_path: Optional[str] = None
    if stitch_reel and rendered_clips:
        rp = _stitch_reel(rendered_clips, out_dir / "matchday_reel.mp4", ffmpeg_exe)
        reel_path = str(rp)

    report = {
        "title": manifest.get("title", manifest_path.stem),
        "out_dir": str(out_dir),
        "reel": reel_path,
        "items": report_items,
    }
    (out_dir / "matchday_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _print_dry_run(summary: Dict[str, Any]) -> None:
    print(f"\n=== MATCHDAY DRY-RUN: {summary['title']} ({summary['total_events']} Tore | {summary['invalid_count']} Fehler | {summary['clash_count']} Kit-Clashes) ===")
    for it in summary["items"]:
        flag = "OK" if it["valid"] and not it["warnings"] else ("WARN" if it["valid"] else "FAIL")
        print(
            f"[{it['index']:02d}] {flag:4s} | {it['matchup']:46s} | {it['minute']:>3s}' ({it['score_before']}) | "
            f"{it['playbook_type']:9s} | {it['lower_third']:18s} | RGB={it['kit_rgb_dist']}"
        )
        print(f"     Beat 1: {it['setup_beat']}")
        print(f"     Beat 2: {it['goal_beat']}")
        for w in it["warnings"]:
            print(f"     [WARN] {w}")
        for e in it["errors"]:
            print(f"     [ERR]  {e}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Overturbo Spieltags-Batch-Runner")
    parser.add_argument("--manifest", type=str, required=True, help="Pfad zur Matchday-JSON")
    parser.add_argument("--dry-run", action="store_true", help="Nur Pre-Flight & Kommentar-Vorschau (0 Credits, 0 Render)")
    parser.add_argument("--out-dir", type=str, default="tmp/matchday_demo", help="Ausgabeordner für Einzelclips & Report")
    parser.add_argument("--stitch-reel", action="store_true", help="Fügt alle Clips zu matchday_reel.mp4 zusammen")
    parser.add_argument("--face-mode", type=str, default="stylized")
    parser.add_argument("--tts-provider", type=str, default="elevenlabs")
    args = parser.parse_args(argv)

    mpath = Path(args.manifest)
    if not mpath.is_absolute():
        mpath = ROOT / mpath

    if args.dry_run:
        summary = preview_matchday(mpath, root=ROOT)
        _print_dry_run(summary)
        return 1 if summary["invalid_count"] > 0 else 0

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    rep = asyncio.run(
        run_matchday_live(
            mpath, out_dir=out_dir, root=ROOT, stitch_reel=bool(args.stitch_reel),
            face_mode=args.face_mode, tts_provider=args.tts_provider,
        )
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
