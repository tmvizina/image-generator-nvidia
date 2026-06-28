#!/usr/bin/env python3
"""
preflight.py — verify a running ComfyUI (and the local box) can run the video
upscale graphs BEFORE you kick off a multi-hour job. Checks, against the live
server's /object_info: the custom + native nodes both modes need, the model files
(SDXL checkpoint + 4x upscale model), and that ffmpeg/ffprobe are on PATH.

    python preflight.py
    python preflight.py --comfy-url http://127.0.0.1:8188 --mode esrgan
"""
from __future__ import annotations

# Force UTF-8 so status glyphs don't crash a non-UTF-8 (cp1252) console.
import sys as _utf8_console_guard
for _s in (_utf8_console_guard.stdout, _utf8_console_guard.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import argparse
import shutil
import sys

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install --break-system-packages requests")

NODES = {
    "common": {
        "VHS_LoadImages": "custom: ComfyUI-VideoHelperSuite (Kosinkadink)",
        "VHS_VideoCombine": "custom: ComfyUI-VideoHelperSuite (Kosinkadink)",
        "UpscaleModelLoader": "native",
    },
    "sdxl": {
        "CheckpointLoaderSimple": "native",
        "CLIPTextEncode": "native",
        "UltimateSDUpscale": "custom: ComfyUI_UltimateSDUpscale (ssitu) — clone --recursive",
    },
    "esrgan": {
        "ImageUpscaleWithModel": "native",
        "ImageScale": "native",
    },
}


def opts(info: dict, node: str, field: str) -> list[str]:
    try:
        spec = info[node]["input"]["required"][field]
        first = spec[0]
        # older ComfyUI: [[opt, ...], {meta}]
        if isinstance(first, list):
            return first
        # newer ComfyUI: ["COMBO", {"options": [opt, ...]}]
        if isinstance(first, str) and len(spec) > 1 and isinstance(spec[1], dict):
            o = spec[1].get("options", [])
            return o if isinstance(o, list) else []
        return []
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--mode", choices=["sdxl", "esrgan", "both"], default="both")
    ap.add_argument("--checkpoint", default="RealVisXL_V5.0_fp16.safetensors")
    ap.add_argument("--upscale-model", default="4x-UltraSharp.pth")
    args = ap.parse_args()

    ok = True

    print("local tools:")
    for tool in ("ffmpeg", "ffprobe"):
        present = bool(shutil.which(tool))
        ok &= present
        print(f"  {'✓' if present else '✗'} {tool}" +
              ("" if present else "   -> install ffmpeg and put it on PATH (winget install ffmpeg)"))

    try:
        info = requests.get(f"{args.comfy_url}/object_info", timeout=30).json()
    except Exception as e:
        sys.exit(f"\n✗ cannot reach ComfyUI at {args.comfy_url} ({e}) — start it first.")
    print(f"\n✓ ComfyUI reachable at {args.comfy_url}\n")

    modes = ["sdxl", "esrgan"] if args.mode == "both" else [args.mode]
    groups = ["common"] + modes
    print("nodes:")
    for grp in groups:
        for node, hint in NODES[grp].items():
            present = node in info
            ok &= present
            print(f"  {'✓' if present else '✗'} {node}" + ("" if present else f"   -> {hint}"))

    print("\nmodel files:")
    up = opts(info, "UpscaleModelLoader", "model_name")
    present = args.upscale_model in up
    ok &= present
    print(f"  {'✓' if present else '✗'} upscale model: {args.upscale_model}" +
          ("" if present else "   -> models/upscale_models/ (fetch_models.py)"))
    if "sdxl" in modes:
        ck = opts(info, "CheckpointLoaderSimple", "ckpt_name")
        present = args.checkpoint in ck
        ok &= present
        line = f"  {'✓' if present else '✗'} sdxl checkpoint: {args.checkpoint}"
        if not present:
            line += "   -> models/checkpoints/ (fetch_models.py)"
            if ck:
                line += f"\n        (loader sees: {', '.join(ck[:5])}" + (" ...)" if len(ck) > 5 else ")")
        print(line)

    print("\n" + ("✓ ALL GOOD — run upscale_video.py (do a --preview-seconds test first!)"
                  if ok else "✗ fix the ✗ items above"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
