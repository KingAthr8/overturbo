# engine/run_job.py

import os
import sys
import json
import argparse
import tempfile

# --- ensure project root is in sys.path ---
THIS_FILE = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(THIS_FILE))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.path_resolver import load_paths_config


def parse_args():
    if "--" not in sys.argv:
        raise RuntimeError("No '--' separator found in Blender arguments")

    idx = sys.argv.index("--")
    script_args = sys.argv[idx + 1:]

    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--debug", action="store_true")

    return parser.parse_args(script_args)


def main():
    args = parse_args()

    job_path = args.job
    scene_path = args.scene
    debug = args.debug

    # SSOT: Load slim config → resolve → write expanded version for commands
    resolved = load_paths_config(args.paths)
    tmp_fd, expanded_paths = tempfile.mkstemp(suffix=".json", prefix="paths_resolved_")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(resolved, f, indent=2)

        # Job erstmal nur lesen, um Typ zu erkennen
        with open(job_path, "r", encoding="utf-8-sig") as f:
            job_cfg = json.load(f)

        # Entscheidung:
        if job_cfg.get("action_id") or job_cfg.get("action_ids"):
            from engine.commands import cmd_action
            cmd_action.run(job_path, expanded_paths, scene_path, debug)
        else:
            from engine.commands import cmd_render
            cmd_render.run(job_path, expanded_paths, scene_path, debug)
            
        # AUFGABE 2: Auto-Cleanup nach erfolgreichem Run
        import re
        from pathlib import Path
        
        basename = os.path.basename(job_path)
        match = re.search(r'(api_job_\d+)', basename)
        
        if match:
            prefix = match.group(1)
            p_root = Path(resolved.get("project_root", PROJECT_ROOT))
            
            dirs_to_clean = [
                p_root / "jobs" / "action" / "generated",
                p_root / "jobs" / "composite" / "generated",
                p_root / "jobs" / "timelines" / "generated",
            ]
            matchday_dir = p_root / "matchday"
            
            for d in dirs_to_clean:
                if d.exists():
                    for f in d.glob(f"{prefix}*.json"):
                        if f.is_file():
                            try:
                                f.unlink()
                            except Exception:
                                pass
            if matchday_dir.exists():
                for match_dir in matchday_dir.iterdir():
                    if match_dir.is_dir():
                        docs_dir = match_dir / "docs"
                        if docs_dir.exists():
                            for f in docs_dir.glob(f"{prefix}*.json"):
                                if f.is_file():
                                    try:
                                        f.unlink()
                                    except Exception:
                                        pass
        else:
            # Fallback: Nur die Job-Datei löschen, falls kein api_job-Präfix
            try:
                os.remove(job_path)
            except OSError:
                pass
                
    finally:
        # Cleanup temp file
        try:
            os.unlink(expanded_paths)
        except OSError:
            pass

if __name__ == "__main__":
    main()