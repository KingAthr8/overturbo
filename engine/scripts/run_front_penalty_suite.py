"""
run_front_penalty_suite.py – Automated Test Suite & MP4 Video Renderer for Custom Front View Penalty Playbooks.

Generates and renders the 4 specific custom penalty test cases requested by user:
  1. penalty_front_left_high_catch        (Links Oben Catch)
  2. penalty_front_right_low_catch       (Rechts Unten Catch)
  3. penalty_front_right_low_goal_gk_left (Rechts Unten Goal, GK springt nach links unten)
  4. penalty_front_left_high_goal_gk_right (Links Oben Goal, GK springt nach rechts oben)

Saves each playbook JSON into jobs/playbooks/test_suite/ and MP4 video in output/videos/ to prevent overwriting results.
"""
import os
import sys
import json
import subprocess
import urllib.request
import urllib.error
from pathlib import Path

# Force UTF-8 encoding for standard output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# Fix project root path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Auto-relaunch using project .venv Python if executed with system/global python
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
if VENV_PYTHON.exists() and os.path.normcase(sys.executable) != os.path.normcase(str(VENV_PYTHON)):
    cmd = [str(VENV_PYTHON)] + sys.argv
    sys.exit(subprocess.call(cmd))

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "engine"))
sys.path.insert(0, str(PROJECT_ROOT / "engine" / "pipeline"))

from config.path_resolver import load_paths_config

TEST_SUITE_DIR = PROJECT_ROOT / "jobs" / "playbooks" / "test_suite"
TEST_SUITE_DIR.mkdir(parents=True, exist_ok=True)

# Define the 4 custom front-view penalty test cases requested by the user
PENALTY_TEST_CASES = [
    {
        "out_name": "penalty_front_left_high_catch",
        "label": "Links Oben Catch",
        "payload": {
            "playbook_type": "penalty",
            "out_name": "penalty_front_left_high_catch",
            "view": "home_goal_view",
            "weather": "clear",
            "target": "goal_left_corner",
            "is_goal": False,
            "gk_behavior": "catch",
            "gk_dive": "auto",
            "ball_trajectory": "curveshoot",
            "aspect_ratio": "16:9",
            "match_context": {
                "home_team": "Portugal",
                "away_team": "Germany",
                "home_score": 1,
                "away_score": 0,
                "time_str": "67:35"
            },
            "overlay": {
                "style": "scoreboard",
                "show_clock": True,
                "show_score": True,
                "show_flags": True,
                "show_team_names": True
            },
            "cast": {
                "shooter": "cristiano_ronaldo",
                "gk": "manuel_neuer"
            }
        }
    },
    {
        "out_name": "penalty_front_right_low_catch",
        "label": "Rechts Unten Catch",
        "payload": {
            "playbook_type": "penalty",
            "out_name": "penalty_front_right_low_catch",
            "view": "home_goal_view",
            "weather": "clear",
            "target": "goal_right_down",
            "is_goal": False,
            "gk_behavior": "catch",
            "gk_dive": "auto",
            "ball_trajectory": "curveshoot",
            "aspect_ratio": "16:9",
            "match_context": {
                "home_team": "Portugal",
                "away_team": "Germany",
                "home_score": 1,
                "away_score": 0,
                "time_str": "67:35"
            },
            "overlay": {
                "style": "scoreboard",
                "show_clock": True,
                "show_score": True,
                "show_flags": True,
                "show_team_names": True
            },
            "cast": {
                "shooter": "cristiano_ronaldo",
                "gk": "manuel_neuer"
            }
        }
    },
    {
        "out_name": "penalty_front_right_low_goal_gk_left",
        "label": "Rechts Unten Goal (GK -> Links Unten)",
        "payload": {
            "playbook_type": "penalty",
            "out_name": "penalty_front_right_low_goal_gk_left",
            "view": "home_goal_view",
            "weather": "clear",
            "target": "goal_right_down",
            "is_goal": True,
            "gk_behavior": "block",
            "gk_dive": "unten_links",
            "ball_trajectory": "curveshoot",
            "aspect_ratio": "16:9",
            "match_context": {
                "home_team": "Portugal",
                "away_team": "Germany",
                "home_score": 1,
                "away_score": 0,
                "time_str": "67:35"
            },
            "overlay": {
                "style": "scoreboard",
                "show_clock": True,
                "show_score": True,
                "show_flags": True,
                "show_team_names": True
            },
            "cast": {
                "shooter": "cristiano_ronaldo",
                "gk": "manuel_neuer"
            }
        }
    },
    {
        "out_name": "penalty_front_left_high_goal_gk_right",
        "label": "Links Oben Goal (GK -> Rechts Oben)",
        "payload": {
            "playbook_type": "penalty",
            "out_name": "penalty_front_left_high_goal_gk_right",
            "view": "home_goal_view",
            "weather": "clear",
            "target": "goal_left_corner",
            "is_goal": True,
            "gk_behavior": "block",
            "gk_dive": "hoch_rechts",
            "ball_trajectory": "curveshoot",
            "aspect_ratio": "16:9",
            "match_context": {
                "home_team": "Portugal",
                "away_team": "Germany",
                "home_score": 1,
                "away_score": 0,
                "time_str": "67:35"
            },
            "overlay": {
                "style": "scoreboard",
                "show_clock": True,
                "show_score": True,
                "show_flags": True,
                "show_team_names": True
            },
            "cast": {
                "shooter": "cristiano_ronaldo",
                "gk": "manuel_neuer"
            }
        }
    }
]


def render_playbook_to_mp4(playbook_data: dict, paths_cfg: dict) -> str:
    out_name = playbook_data.get("out_name", "test_penalty")
    view_id = playbook_data.get("view", "home_goal_view")
    
    print("\n" + "=" * 60)
    print(f" [RENDER MP4 VIDEO] {out_name} ({view_id})")
    print("=" * 60)
    
    # 1. Generate Timeline
    from pipeline.playbook_to_timeline import generate_timeline_from_playbook
    timeline = generate_timeline_from_playbook(playbook_data)
    
    jobs_root = Path(paths_cfg["jobs_root"])
    timeline_dir = jobs_root / "timelines" / "generated"
    timeline_dir.mkdir(parents=True, exist_ok=True)
    job_id = f"{out_name}_{view_id}"
    timeline_path = timeline_dir / f"{job_id}.json"
    
    with open(timeline_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)
    print(f"  [1/4] Timeline generated: {timeline_path}")

    # 2. Generate Action Jobs
    action_out = jobs_root / "action" / "generated" / job_id
    action_out.mkdir(parents=True, exist_ok=True)
    cmd_act = [
        sys.executable, str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_action.py"),
        "--timeline", str(timeline_path),
        "--paths", str(PROJECT_ROOT / "config" / "paths_config.json"),
        "--out_dir", str(action_out)
    ]
    subprocess.check_call(cmd_act)
    print(f"  [2/4] Action jobs generated.")

    # 3. Generate Composite Job
    comp_out = jobs_root / "composite" / "generated" / f"{job_id}_comp.json"
    cmd_comp = [
        sys.executable, str(PROJECT_ROOT / "engine" / "pipeline" / "timeline_to_composite.py"),
        "--timeline", str(timeline_path),
        "--paths", str(PROJECT_ROOT / "config" / "paths_config.json"),
        "--comp_out", str(comp_out)
    ]
    subprocess.check_call(cmd_comp)
    print(f"  [3/4] Composite job generated: {comp_out}")

    # 4. FFmpeg Worker (Render MP4)
    cmd_ffmpeg = [
        sys.executable, str(PROJECT_ROOT / "engine" / "worker_composite_layers.py"),
        "--job", str(comp_out),
        "--paths", str(PROJECT_ROOT / "config" / "paths_config.json")
    ]
    subprocess.check_call(cmd_ffmpeg)
    
    # Locate output MP4 path
    out_mp4_path = None
    if comp_out.exists():
        with open(comp_out, "r", encoding="utf-8") as f:
            cdata = json.load(f)
            out_mp4_path = cdata.get("out_mp4")
            
    print(f"  [4/4] SUCCESS! MP4 Video Created: {out_mp4_path}")
    return str(out_mp4_path)


def run_suite():
    print("=" * 70)
    print("  CUSTOM FRONT VIEW PENALTY TEST SUITE & MP4 RENDERER")
    print("=" * 70)

    paths_cfg = load_paths_config(PROJECT_ROOT / "config" / "paths_config.json")

    results = []

    for test_case in PENALTY_TEST_CASES:
        out_name = test_case["out_name"]
        label = test_case["label"]
        payload = test_case["payload"]

        # 1. Save separate JSON playbook in jobs/playbooks/test_suite/
        json_path = TEST_SUITE_DIR / f"{out_name}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"\n[SAVED PLAYBOOK] {json_path}")

        # 2. Render MP4 video
        try:
            mp4_file = render_playbook_to_mp4(payload, paths_cfg)
            results.append((label, out_name, "MP4_CREATED", str(mp4_file)))
        except Exception as e:
            print(f"  -> Rendering Error: {e}")
            results.append((label, out_name, "ERROR", str(e)))

    print("\n" + "=" * 70)
    print("  SUMMARY OF CUSTOM FRONT VIEW PENALTY MP4 RENDERS")
    print("=" * 70)
    for label, out_name, status, detail in results:
        print(f"  [{status:13s}] {label:30s} | MP4: {detail}")
    print("=" * 70)


if __name__ == "__main__":
    run_suite()
