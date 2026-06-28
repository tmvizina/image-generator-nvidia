#!/usr/bin/env python3
"""
workflows.py — ComfyUI API-format graph builder for the multi-GPU 4K upscale.

Video-in / video-out, one short SEGMENT file per prompt:
  VHS_LoadVideoPath(whole segment) -> ImageUpscaleWithModel -> VHS_VideoCombine(NVENC).

Why segments, not frame windows: VHS_LoadVideoPath re-decodes from frame 0 for
skip_first_frames, so windowing one big file is O(N^2) (measured: 0.17 s/frame at
skip=0 vs 1.2 s/frame at skip=60000). The orchestrator pre-splits the source into
keyframe-aligned segment files; each worker loads its segment from frame 0.

Why NVENC out: the 4K h264 encode is the real bottleneck. libx264 (CPU) = 0.87
s/frame; h264_nvenc (the GPU's hardware encoder) = 0.154 s/frame. ~13x over the
old explode-to-PNG path.

═══════════════════════════════════════════════════════════════════════════════
 CONFIRM-BEFORE-FIRST-RUN — names that depend on YOUR ComfyUI build:
  1. UPSCALE_MODEL   .pth in ComfyUI/models/upscale_models/ (config.env).
  2. VHS_LoadVideoPath / VHS_VideoCombine (VideoHelperSuite).
  3. OUT_FORMAT 'video/nvenc_h264-mp4' needs an NVENC-capable GPU (e.g. RTX 5090).
     Falls back to 'video/h264-mp4' (CPU, ~5x slower) if NVENC is unavailable.
═══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

VHS_LOADER = "VHS_LoadVideoPath"     # confirm #2
VHS_COMBINE = "VHS_VideoCombine"     # confirm #2


def build_chunk_graph(*, video: str, prefix: str, upscale_model: str, fps: float,
                      skip: int = 0, cap: int = 0,
                      out_format: str = "video/nvenc_h264-mp4",
                      bitrate_mbit: int = 40, force_uhd: bool = False,
                      uhd_w: int = 3840, uhd_h: int = 2160) -> dict:
    """Upscale frames [skip, skip+cap) of segment file `video` -> a 4K mp4.

    cap=0 = all remaining frames. Within a short segment, skip re-decodes from 0
    cheaply, so the 3 GPUs can each take a contiguous third of one segment and the
    thirds concat in order with no seam.
    """
    g = {
        "1": {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": upscale_model},            # confirm #1
        },
        "2": {
            "class_type": VHS_LOADER,                           # confirm #2
            "inputs": {
                "video": video,
                "force_rate": 0, "custom_width": 0, "custom_height": 0,
                "frame_load_cap": cap,
                "skip_first_frames": skip,
                "select_every_nth": 1,
            },
        },
        "3": {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["1", 0], "image": ["2", 0]},
        },
    }
    last = ["3", 0]
    if force_uhd:
        g["4"] = {
            "class_type": "ImageScale",
            "inputs": {"image": last, "upscale_method": "lanczos",
                       "width": uhd_w, "height": uhd_h, "crop": "disabled"},
        }
        last = ["4", 0]
    g["7"] = {
        "class_type": VHS_COMBINE,                              # confirm #2/#3
        "inputs": {
            "images": last, "frame_rate": round(fps, 4), "loop_count": 0,
            "filename_prefix": prefix, "format": out_format,
            "pix_fmt": "yuv420p", "save_metadata": False, "pingpong": False,
            "save_output": True,
            # NVENC quality knob (VHS treats these as megabit VBR target):
            "bitrate": bitrate_mbit, "megabit": True,
        },
    }
    return g
