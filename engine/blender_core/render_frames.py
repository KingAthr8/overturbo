from __future__ import annotations

import os
from typing import Any, List, Optional, Set, Tuple

try:
    import bpy  # type: ignore
except ImportError:
    bpy = None

from engine.blender_core.webp_async_encoder import (
    AsyncWebPEncoder,
    DEFAULT_WEBP_METHOD,
    DEFAULT_WEBP_QUALITY,
    resolve_venv_python,
)


def configure_fast_render_scene(scene: Any) -> None:
    """
    Disables unused render post-processing stages and enables persistent GPU data
    without changing any visual quality settings (samples, resolution, color).
    """
    if scene is None:
        return
    render = getattr(scene, "render", None)
    if render is None:
        return

    # Disable compositor only when no active compositor node tree is present
    node_tree = getattr(scene, "node_tree", None)
    has_comp_nodes = bool(
        getattr(scene, "use_nodes", False)
        and node_tree is not None
        and len(getattr(node_tree, "nodes", [])) > 0
    )
    if not has_comp_nodes and hasattr(render, "use_compositing"):
        render.use_compositing = False

    # Disable video sequencer only when no strips exist
    seq_ed = getattr(scene, "sequence_editor", None)
    strips = []
    if seq_ed is not None:
        strips = getattr(seq_ed, "strips", None) or getattr(seq_ed, "sequences", None) or []
    if len(strips) == 0 and hasattr(render, "use_sequencer"):
        render.use_sequencer = False

    # Disable unused extra view-layer passes (only Combined RGBA is written to WebP/PNG)
    for vl in getattr(scene, "view_layers", []) or []:
        if hasattr(vl, "use_pass_diffuse_direct"):
            vl.use_pass_diffuse_direct = False
        if hasattr(vl, "use_pass_glossy_direct"):
            vl.use_pass_glossy_direct = False
        if hasattr(vl, "use_pass_cryptomatte_accurate"):
            vl.use_pass_cryptomatte_accurate = False

    # Keep use_persistent_data=False on EEVEE (prevents +3.5 GB VRAM bloat across workers)
    if hasattr(render, "use_persistent_data"):
        persist_env = os.environ.get("OVERTURBO_PERSISTENT_DATA", "0").strip()
        render.use_persistent_data = (persist_env == "1")
    if hasattr(render, "use_file_extension"):
        render.use_file_extension = True
    if hasattr(render, "use_placeholder"):
        render.use_placeholder = False
    if hasattr(render, "use_overwrite"):
        render.use_overwrite = True


def render_frames_all_cams(
    cameras: List[str],
    out_dir: str,
    out_name: str,
    frame_start: int,
    frame_end: int,
    ext: str = "png",
    debug: bool = False,
    async_encoder: Optional[AsyncWebPEncoder] = None,
    use_async_webp: bool = True,
    python_exe: Optional[str] = None,
    webp_quality: int = DEFAULT_WEBP_QUALITY,
    webp_method: int = DEFAULT_WEBP_METHOD,
) -> List[str]:
    """
    Renders `[frame_start..frame_end]` across all `cameras` into `<out_dir>/<cam>/XXXX.<ext>`.

    Optimizations (Paket L2.11, zero visual change):
      - Disables empty compositor/sequencer & enables `use_persistent_data`.
      - Uses `bpy.ops.render.render(animation=True)` per camera to eliminate
        per-frame EEVEE init/teardown overhead.
      - For `.webp` output, streams RLE-compressed RGBA TARGA frames via
        `bpy.app.handlers.render_write` to a persistent `.venv` Pillow WebP
        encoder (`quality=80, method=1`), overlapping WebP encoding with GPU
        rendering and removing temporary `.tga` files immediately.
      - Falls back automatically to native Blender `WEBP` + `animation=True`
        if the async encoder is disabled or unavailable.
    """
    os.makedirs(out_dir, exist_ok=True)

    scene = bpy.context.scene
    written: List[str] = []

    start_f = int(frame_start)
    end_f = int(frame_end)
    ext_clean = ext.lower().lstrip(".")

    configure_fast_render_scene(scene)
    scene.frame_start = start_f
    scene.frame_end = end_f
    scene.frame_step = 1

    env_async_enabled = os.environ.get("OVERTURBO_ASYNC_WEBP", "1").strip() != "0"
    want_async_webp = (ext_clean == "webp") and bool(use_async_webp) and env_async_enabled

    encoder: Optional[AsyncWebPEncoder] = None
    owns_encoder = False

    if want_async_webp:
        if async_encoder is not None:
            encoder = async_encoder
            if not encoder.is_running:
                try:
                    encoder.start()
                except Exception as exc:
                    if debug:
                        print(f"[RENDER][WARN] Shared AsyncWebPEncoder failed ({exc}), falling back to Blender WEBP", flush=True)
                    encoder = None
        else:
            py_exe = python_exe or resolve_venv_python()
            if py_exe:
                try:
                    encoder = AsyncWebPEncoder(
                        python_exe=py_exe,
                        quality=webp_quality,
                        method=webp_method,
                        debug=debug,
                    ).start()
                    owns_encoder = True
                except Exception as exc:
                    if debug:
                        print(f"[RENDER][WARN] AsyncWebPEncoder unavailable ({exc}), falling back to Blender WEBP", flush=True)
                    encoder = None

    if encoder is not None:
        # Fast GPU->disk path: RLE RGBA TARGA streamed to background Pillow WebP worker
        scene.render.image_settings.file_format = "TARGA"
        scene.render.image_settings.color_mode = "RGBA"

        state = {"cam_dir": "", "cam_name": ""}
        submitted: Set[Tuple[str, int]] = set()

        def _on_render_write(scn, _depsgraph=None):
            cam_dir = state["cam_dir"]
            if not cam_dir:
                return
            fr = int(scn.frame_current)
            key = (cam_dir, fr)
            if key in submitted:
                return
            tga_fp = os.path.join(cam_dir, f"{fr:04d}.tga")
            if not os.path.isfile(tga_fp):
                try:
                    alt_fp = scn.render.frame_path(frame=fr)
                    if os.path.isfile(alt_fp):
                        tga_fp = alt_fp
                except Exception:
                    pass
            if os.path.isfile(tga_fp):
                webp_fp = os.path.join(cam_dir, f"{fr:04d}.webp")
                encoder.submit(tga_fp, webp_fp)
                submitted.add(key)
                if debug:
                    print(f"[RENDER][ASYNC_WEBP] cam={state['cam_name']} frame={fr} -> {webp_fp}", flush=True)

        handlers = getattr(bpy.app.handlers, "render_write", None)
        if handlers is not None:
            handlers.append(_on_render_write)

        try:
            for cam_name in cameras:
                cam = bpy.data.objects.get(cam_name)
                if cam is None:
                    raise RuntimeError(f"Camera not found: {cam_name}")
                scene.camera = cam

                cam_dir = os.path.join(out_dir, cam_name)
                os.makedirs(cam_dir, exist_ok=True)
                state["cam_dir"] = cam_dir
                state["cam_name"] = cam_name

                scene.render.filepath = os.path.join(cam_dir, "####")
                bpy.ops.render.render(animation=True)

                # Safety sweep for any frame not dispatched via render_write
                for fr in range(start_f, end_f + 1):
                    webp_fp = os.path.join(cam_dir, f"{fr:04d}.webp")
                    key = (cam_dir, fr)
                    if key not in submitted:
                        tga_fp = os.path.join(cam_dir, f"{fr:04d}.tga")
                        if os.path.isfile(tga_fp):
                            encoder.submit(tga_fp, webp_fp)
                            submitted.add(key)
                    written.append(webp_fp)

            # Guarantee all WebP files are flushed to disk before returning
            encoder.flush()
        finally:
            if handlers is not None and _on_render_write in handlers:
                handlers.remove(_on_render_write)
            if owns_encoder:
                encoder.close()

        return written

    # Native Blender animation=True path (PNG or fallback WEBP)
    if ext_clean == "webp":
        scene.render.image_settings.file_format = "WEBP"
        scene.render.image_settings.quality = int(webp_quality)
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

        scene.render.filepath = os.path.join(cam_dir, "####")
        bpy.ops.render.render(animation=True)

        for fr in range(start_f, end_f + 1):
            fp = os.path.join(cam_dir, f"{fr:04d}.{ext_clean}")
            if debug:
                print(f"[RENDER] cam={cam_name} frame={fr} -> {fp}", flush=True)
            written.append(fp)

    return written
