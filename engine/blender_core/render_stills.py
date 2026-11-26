from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional
try:
    import bpy  # type: ignore
except ImportError:
    bpy = None


def render_still(camera_name: str, out_path: str) -> None:
    cam = bpy.data.objects.get(camera_name)
    if not cam or cam.type != "CAMERA":
        raise KeyError(f"Camera not found: {camera_name}")
    bpy.context.scene.camera = cam
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)


def render_view_sequence(
    cameras: Iterable[str],
    out_dir: str,
    out_name: str,
    ext: str = "png",
    debug: bool = False,
) -> List[str]:
    """
    Compatibility wrapper used by cmd_render.py.

    Renders each camera into:
      {out_dir}/{out_name}/{camera_name}.{ext}

    Returns the list of written paths.
    """
    out_paths: List[str] = []
    out_dir = str(out_dir)
    out_name = str(out_name)

    for cam in list(cameras):
        cam = str(cam)
        out_path = str(Path(out_dir) / out_name / f"{cam}.{ext}")
        if debug:
            print(f"[RENDER] cam={cam} -> {out_path}", flush=True)
        render_still(cam, out_path)
        out_paths.append(out_path)

    if debug:
        print(f"[RENDER][DBG] wrote {len(out_paths)} stills", flush=True)
    return out_paths
