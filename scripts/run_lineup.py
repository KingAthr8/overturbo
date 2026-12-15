#!/usr/bin/env python3
"""
1-Klick-Lineup-CLI (`scripts/run_lineup.py`):
- 1-Klub-Short (2 Views):  `python scripts/run_lineup.py --club werder_bremen [--dry-run]`
- Match-Intro (4 Views):   `python scripts/run_lineup.py --home werder_bremen --away hamburger_sv [--dry-run]`
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))


def _load_club_squad(club_id: str, root: Path) -> Dict[str, Any]:
    cfile = root / "config" / "clubs" / f"{club_id}.json"
    if not cfile.is_file():
        raise FileNotFoundError(f"Club-Config fehlt: {cfile}")
    cfg = json.loads(cfile.read_text(encoding="utf-8-sig"))
    squad = cfg.get("squad") or {}
    if not squad.get("gk"):
        raise ValueError(f"Club '{club_id}' hat keinen gültigen squad-Block")
    return squad


def _expected_action_min_frames(action_id: str, root: Path) -> int:
    try:
        from pipeline.core.common import resolve_action_path
        act_cfg_path = resolve_action_path(root / "config" / "actions", action_id)
        t_cfg = json.loads(act_cfg_path.read_text(encoding="utf-8")).get("timing", {})
        return max(1, int(t_cfg.get("frame_end", 1)) - int(t_cfg.get("frame_start", 1)) + 1)
    except Exception:
        return 40


def validate_lineup_assets(
    club_id: str,
    squad: Dict[str, Any],
    root: Path = ROOT,
    required_views: Sequence[str] = ("CAM_front", "CAM_side_right", "CAM_side_left"),
) -> Dict[str, Any]:
    """Prüft hart auf 100%-Cache-Hit für alle 11 Spieler × Lineup-Views (GK=gk_home/gk_idle, Feld=home/idle)."""
    base = root / "assets" / "actions_stylized" / club_id
    gk = str(squad.get("gk") or "").strip()
    outfield = list(squad.get("defense") or []) + list(squad.get("midfield") or []) + list(squad.get("attack") or [])
    gk_min = _expected_action_min_frames("gk_idle", root)
    out_min = _expected_action_min_frames("idle", root)
    missing: List[str] = []

    def _check_player(kit: str, pid: str, action_id: str, min_frames: int) -> None:
        if not pid:
            missing.append(f"{kit}/<missing>/{action_id}")
            return
        for cam in required_views:
            cdir = base / kit / pid / action_id / cam
            if not cdir.is_dir():
                missing.append(str(cdir.relative_to(root)).replace("\\", "/"))
                continue
            n_frames = sum(1 for fp in cdir.iterdir() if fp.suffix.lower() in (".webp", ".png"))
            if n_frames < min_frames:
                missing.append(f"{str(cdir.relative_to(root)).replace(chr(92), '/')} ({n_frames}/{min_frames} frames)")

    _check_player("gk_home", gk, "gk_idle", gk_min)
    for pid in outfield:
        _check_player("home", pid, "idle", out_min)

    return {
        "club_id": club_id,
        "valid": len(missing) == 0 and len(outfield) == 10,
        "outfield_count": len(outfield),
        "checked_views": list(required_views),
        "missing_assets": missing,
    }


def preview_lineup(
    clubs: Sequence[Tuple[str, bool]],
    root: Path = ROOT,
    default_beat_sec: float = 2.6,
) -> Dict[str, Any]:
    """0-Credit, 0-Render Dry-Run für 1-Klub-Short oder 2-Klub-Match-Intro."""
    from pipeline.core.audio_director import build_lineup_master_audio_plan
    from pipeline.core.commentary_director import build_lineup_commentary_script, compute_lineup_view_timings

    club_entries: List[Dict[str, Any]] = []
    view_switches: List[float] = []
    cursor = 0.0
    all_valid = True

    for idx, (cid, is_home) in enumerate(clubs):
        if idx > 0:
            view_switches.append(round(cursor, 3))
        squad = _load_club_squad(cid, root)
        val = validate_lineup_assets(cid, squad, root=root)
        if not val["valid"]:
            all_valid = False
        sc = build_lineup_commentary_script(cid, squad, is_home=is_home, project_root=root)
        est_durs = {k: default_beat_sec for k in sc["beat_order"]}
        tim = compute_lineup_view_timings(est_durs)
        view_switches.append(round(cursor + tim["t_view_switch"], 3))
        cursor += tim["total_dur"]
        club_entries.append({
            "club_id": cid,
            "is_home": is_home,
            "formation": sc["formation"],
            "formation_words": sc["formation_words"],
            "valid": val["valid"],
            "missing_assets": val["missing_assets"],
            "view1_sec": tim["view1_sec"],
            "view2_sec": tim["view2_sec"],
            "t_view_switch_local": tim["t_view_switch"],
            "beats": sc["beats"],
            "beat_order": sc["beat_order"],
        })

    audio_plan = build_lineup_master_audio_plan(
        total_dur=cursor,
        view_switches=view_switches,
        project_root=root,
    )
    return {
        "mode": "match_intro_4views" if len(clubs) == 2 else "single_club_2views",
        "all_valid": all_valid,
        "total_dur_est": round(cursor, 3),
        "view_switches": view_switches,
        "audio_cues": [(e["cue_id"], Path(e["src"]).name, e["t_start"]) for e in audio_plan["events"]],
        "clubs": club_entries,
    }


async def run_lineup_live(
    clubs: Sequence[Tuple[str, bool]],
    out_mp4: Path,
    root: Path = ROOT,
    face_mode: str = "stylized",
    tts_provider: str = "elevenlabs",
) -> Dict[str, Any]:
    """Rendert 1-Klub- (2 Views) oder 2-Klub-Lineup (4 Views) inkl. 3-Bus-Master-Audio."""
    from dotenv import load_dotenv
    load_dotenv(root / ".env")
    os.environ["OVERTURBO_TTS_PROVIDER"] = tts_provider

    import api.main as api_main
    from pipeline.core.audio_director import apply_3act_master_audio, build_lineup_master_audio_plan, resolve_ffmpeg_and_ffprobe
    from pipeline.core.commentary_director import build_lineup_commentary_script, build_lineup_commentary_track
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook

    paths_cfg = api_main.load_paths_config(api_main.PATHS_JSON, face_mode=face_mode)
    ffmpeg_exe, ffprobe_exe = resolve_ffmpeg_and_ffprobe(paths_cfg)
    videos_out_dir = Path(paths_cfg.get("videos_output_dir", paths_cfg.get("videos_out_dir", root / "matchday")))

    scripts = []
    squads = {}
    for cid, is_home in clubs:
        sq = _load_club_squad(cid, root)
        val = validate_lineup_assets(cid, sq, root=root)
        if not val["valid"]:
            raise RuntimeError(
                f"0-Credit Cache-Pre-Flight fehlgeschlagen für '{cid}' "
                f"(fehlende/unvollständige Lineup-Sprites): {val['missing_assets']}"
            )
        squads[cid] = sq
        scripts.append(build_lineup_commentary_script(cid, sq, is_home=is_home, project_root=root))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vo_wav = out_mp4.with_suffix(".vo.wav")
    ctrack = build_lineup_commentary_track(
        scripts, out_wav=vo_wav, provider=tts_provider,
        project_root=root, ffmpeg_exe=ffmpeg_exe, ffprobe_exe=ffprobe_exe,
    )

    home_cid = clubs[0][0]
    away_cid = clubs[1][0] if len(clubs) > 1 else clubs[0][0]
    home_sq = squads[home_cid]
    away_sq = squads[away_cid]
    match_folder = f"{home_cid}_{away_cid}"

    view_clips: List[Path] = []
    for idx, (cid, is_home) in enumerate(clubs):
        tim = ctrack["timings"][idx] if idx < len(ctrack.get("timings", [])) else {"view1_sec": 12.0, "view2_sec": 3.5}
        bw = tim.get("beat_windows") or {}
        if bw:
            bw_str = ", ".join(
                f"{k}={bw[k]['start_sec']:.2f}-{bw[k]['end_sec']:.2f}s"
                for k in ("gk_intro", "defense", "midfield", "attack")
                if k in bw
            )
            print(
                f"[LineupTiming] {cid}: {bw_str} | view1_sec={tim.get('view1_sec')}s | view2_sec={tim.get('view2_sec')}s",
                flush=True,
            )
        for v_idx, view_id in enumerate(("front_view", "side_view"), start=1):
            out_name = f"lineup_{cid}_v{v_idx}"
            pb_dict = {
                "playbook_type": "lineup",
                "match_folder": match_folder,
                "out_name": out_name,
                "view": f"{view_id}:{'home' if is_home else 'away'}",
                "goal_side": "home" if is_home else "away",
                "is_away_goal": not is_home,
                "home_team": home_cid,
                "away_team": away_cid,
                "home_gk_kit": "gk_home",
                "away_gk_kit": "gk_home",
                "audio_enabled": False,
                "view_durations": tim,
                "beat_windows": bw,
                "cast": {
                    "home_team": {"gk": home_sq["gk"], "players": home_sq["defense"] + home_sq["midfield"] + home_sq["attack"], "formation": home_sq["formation"]},
                    "away_team": {"gk": away_sq["gk"], "players": away_sq["defense"] + away_sq["midfield"] + away_sq["attack"], "formation": away_sq["formation"]},
                },
            }
            tl = generate_timeline_from_playbook(pb_dict)
            tl.setdefault("render", {})["match_folder"] = match_folder
            tl["render"]["out_name"] = out_name
            jid = f"lineup_{cid}_v{v_idx}"
            await api_main.run_build_pipeline(tl, jid, pb_type="lineup", face_mode=face_mode)

            v_mp4 = videos_out_dir / match_folder / f"{out_name}.mp4"
            if not v_mp4.is_file():
                alt = videos_out_dir / f"{out_name}.mp4"
                if alt.is_file():
                    v_mp4 = alt
                else:
                    hits = list(videos_out_dir.rglob(f"{out_name}.mp4"))
                    if not hits:
                        raise FileNotFoundError(f"Lineup View-Clip nicht gefunden: {v_mp4}")
                    v_mp4 = hits[0]
            try:
                _pr = subprocess.run(
                    [ffprobe_exe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(v_mp4)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10,
                )
                _actual_d = (_pr.stdout or "").strip()
                if _actual_d:
                    print(f"[LineupTiming] {v_mp4.name} ffprobe duration={float(_actual_d):.3f}s", flush=True)
            except Exception:
                pass
            view_clips.append(v_mp4)

    # Video-only concat -> Master 3-Bus Audio Mux
    vid_only = out_mp4.with_suffix(".video_only.mp4")
    if len(view_clips) == 1:
        shutil.copy2(view_clips[0], vid_only)
    else:
        c_cmd = [ffmpeg_exe, "-nostdin", "-y"]
        fparts: List[str] = []
        v_ins: List[str] = []
        for i, vp in enumerate(view_clips):
            c_cmd += ["-i", str(vp)]
            fparts.append(f"[{i}:v]fps=30,setsar=1[v{i}]")
            v_ins.append(f"[v{i}]")
        fparts.append(f"{''.join(v_ins)}concat=n={len(view_clips)}:v=1:a=0[vout]")
        c_cmd += ["-filter_complex", ";".join(fparts), "-map", "[vout]", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(vid_only)]
        subprocess.run(c_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    tot_dur = float(ctrack.get("total_dur") or 12.0)
    plan = build_lineup_master_audio_plan(
        total_dur=tot_dur,
        view_switches=ctrack.get("view_switches") or [],
        commentary_wav=ctrack.get("commentary_wav"),
        project_root=root,
    )
    mux_proc = apply_3act_master_audio(ffmpeg_exe, str(vid_only), str(out_mp4), plan)
    vid_only.unlink(missing_ok=True)
    vo_wav.unlink(missing_ok=True)
    if mux_proc.returncode != 0:
        err_tail = (mux_proc.stderr or b"").decode("utf-8", errors="replace")[-600:]
        raise RuntimeError(f"Lineup Audio-Mux fehlgeschlagen (rc={mux_proc.returncode}): {err_tail}")
    return {"out_mp4": str(out_mp4), "total_dur": tot_dur, "view_switches": ctrack.get("view_switches")}


def _print_dry_run(summary: Dict[str, Any]) -> None:
    print(f"\n=== LINEUP DRY-RUN [{summary['mode']}] (Valid={summary['all_valid']} | Est={summary['total_dur_est']}s | Switches={summary['view_switches']}) ===")
    print(f"Audio-Bus-B Cues: {summary['audio_cues']}")
    for c in summary["clubs"]:
        role_lbl = "HOME" if c["is_home"] else "AWAY"
        st = "OK" if c["valid"] else f"FAIL ({c['missing_assets']})"
        print(f"\n--- {c['club_id']} ({role_lbl}) | {c['formation']} ({c['formation_words']}) | View1={c['view1_sec']}s -> Switch@{c['t_view_switch_local']}s -> View2={c['view2_sec']}s | {st} ---")
        for i, key in enumerate(c["beat_order"], start=1):
            print(f"  Beat {i} [{key:8s}]: {c['beats'][key]}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Overturbo 1-Klick-Lineup-Runner (1-Klub-Short & Match-Intro)")
    parser.add_argument("--club", type=str, default="", help="1-Klub-Short (2 Views)")
    parser.add_argument("--home", type=str, default="", help="Heim-Klub für 2-Klub-Match-Intro (4 Views)")
    parser.add_argument("--away", type=str, default="", help="Auswärts-Klub für 2-Klub-Match-Intro (4 Views)")
    parser.add_argument("--dry-run", action="store_true", help="0-Credit / 0-Render Vorschau")
    parser.add_argument("--out", type=str, default="tmp/lineup_out.mp4", help="Ausgabe-MP4 für Live-Render")
    args = parser.parse_args(argv)

    if args.club:
        clubs = [(args.club.strip().lower(), True)]
    elif args.home and args.away:
        clubs = [(args.home.strip().lower(), True), (args.away.strip().lower(), False)]
    else:
        parser.error("Bitte entweder --club <id> oder --home <id> --away <id> angeben.")

    if args.dry_run:
        summary = preview_lineup(clubs, root=ROOT)
        _print_dry_run(summary)
        return 0 if summary["all_valid"] else 1

    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    res = asyncio.run(run_lineup_live(clubs, out_mp4=out_p, root=ROOT))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
