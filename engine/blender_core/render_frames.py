from __future__ import annotations
import os
try:
    import bpy  # type: ignore
except ImportError:
    bpy = None
from typing import List

def render_frames_all_cams(
    cameras: List[str],
    out_dir: str,
    out_name: str,
    frame_start: int,
    frame_end: int,
    ext: str = "png",
    debug: bool = False
) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)

    scene = bpy.context.scene
    written: List[str] = []

    # Render settings
    ext_clean = ext.lower().lstrip(".")
    if ext_clean == "webp":
        scene.render.image_settings.file_format = "WEBP"
        scene.render.image_settings.quality = 80
        scene.render.image_settings.color_mode = "RGBA"
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"

    for cam_name in cameras:
        cam = bpy.data.objects.get(cam_name)
        if cam is None:
            raise RuntimeError(f"Camera not found: {cam_name}")
        scene.camera = cam

        cam_dir = os.path.join(out_dir, cam_name)
        os.makedirs(cam_dir, exist_ok=True)

        for fr in range(int(frame_start), int(frame_end) + 1):
            scene.frame_set(fr)

            fn = f"{fr:04d}.{ext}"
            fp = os.path.join(cam_dir, fn)

            scene.render.filepath = fp
            bpy.ops.render.render(write_still=True)

            if debug:
                print(f"[RENDER] cam={cam_name} frame={fr} -> {fp}", flush=True)

            written.append(fp)

    return written