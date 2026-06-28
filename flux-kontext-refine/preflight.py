#!/usr/bin/env python3
"""
preflight.py — verify a running ComfyUI can actually run the Kontext refine
graph BEFORE you launch a batch. Checks, against the live server's /object_info:
  - the custom + native nodes the graph needs exist,
  - the four model files (unet gguf, t5, clip_l, vae) are present in the loaders.

Prints a ✓/✗ checklist and, for anything missing, where to get it.

    python preflight.py
    python preflight.py --comfy-url http://127.0.0.1:8188 --unet flux1-kontext-dev-Q6_K.gguf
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
import sys

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install --break-system-packages requests")

REQUIRED_NODES = {
    "UnetLoaderGGUF": "custom node: ComfyUI-GGUF (city96) — git clone into custom_nodes/, pip install gguf",
    "DualCLIPLoader": "native (update ComfyUI if missing)",
    "VAELoader": "native",
    "FluxKontextImageScale": "native — UPDATE ComfyUI to a Kontext-aware build if missing",
    "ReferenceLatent": "native — UPDATE ComfyUI to a Kontext-aware build if missing",
    "FluxGuidance": "native — UPDATE ComfyUI if missing",
    "VAEEncode": "native", "VAEDecode": "native",
    "CLIPTextEncode": "native", "KSampler": "native", "SaveImage": "native",
    "LoadImage": "native", "ConditioningZeroOut": "native",
}


def file_options(info: dict, node: str, field: str) -> list[str]:
    try:
        opts = info[node]["input"]["required"][field][0]
        return opts if isinstance(opts, list) else []
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--unet", default="flux1-kontext-dev-Q5_K_M.gguf")
    ap.add_argument("--t5", default="t5xxl_fp8_e4m3fn_scaled.safetensors")
    ap.add_argument("--clip-l", dest="clip_l", default="clip_l.safetensors")
    ap.add_argument("--vae", default="ae.safetensors")
    args = ap.parse_args()

    try:
        info = requests.get(f"{args.comfy_url}/object_info", timeout=30).json()
    except Exception as e:
        sys.exit(f"✗ cannot reach ComfyUI at {args.comfy_url} ({e})\n"
                 "  start ComfyUI first, or pass --comfy-url / a tunnel.")
    print(f"✓ ComfyUI reachable at {args.comfy_url}\n")

    ok = True
    print("nodes:")
    for node, hint in REQUIRED_NODES.items():
        present = node in info
        ok &= present
        print(f"  {'✓' if present else '✗'} {node}" + ("" if present else f"   -> {hint}"))

    print("\nmodel files:")
    checks = [
        ("unet gguf", args.unet, file_options(info, "UnetLoaderGGUF", "unet_name"),
         "models/diffusion_models/  <- QuantStack/FLUX.1-Kontext-dev-GGUF"),
        ("t5 encoder", args.t5, file_options(info, "DualCLIPLoader", "clip_name1"),
         "models/text_encoders/  <- comfyanonymous/flux_text_encoders"),
        ("clip_l", args.clip_l, file_options(info, "DualCLIPLoader", "clip_name2"),
         "models/text_encoders/  <- comfyanonymous/flux_text_encoders"),
        ("vae", args.vae, file_options(info, "VAELoader", "vae_name"),
         "models/vae/  <- Comfy-Org/Lumina_Image_2.0_Repackaged (ae.safetensors)"),
    ]
    for label, want, opts, where in checks:
        present = want in opts
        ok &= present
        line = f"  {'✓' if present else '✗'} {label}: {want}"
        if not present:
            line += f"   -> put in {where}"
            if opts:
                line += f"\n        (loader currently sees: {', '.join(opts[:6])}"
                line += " ...)" if len(opts) > 6 else ")"
        print(line)

    print("\n" + ("✓ ALL GOOD — run flux_kontext_refine.py" if ok
                  else "✗ fix the ✗ items above (fetch_models.py downloads the model files)"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
