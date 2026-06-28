#!/usr/bin/env python3
"""
fetch_models.py — download the two models the video upscaler needs into a ComfyUI
install, into the correct subfolders. Both sources are PUBLIC (no HF token, no
gated license).

    pip install --break-system-packages huggingface_hub
    python fetch_models.py --comfy-root "C:/ComfyUI"

Downloads:
    checkpoints/      RealVisXL_V5.0_fp16.safetensors   (SG161222/RealVisXL_V5.0)
    upscale_models/   4x-UltraSharp.pth                  (lokCX/4x-Ultrasharp)

The SDXL checkpoint is only needed for `--mode sdxl`; `--mode esrgan` needs just
the upscale model. Use --checkpoint-repo / --checkpoint-file to swap in a
different photoreal SDXL checkpoint (e.g. a Juggernaut XL HF mirror).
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
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    sys.exit("Missing dependency: pip install --break-system-packages huggingface_hub")


def fetch(repo: str, filename: str, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / Path(filename).name
    if target.exists() and target.stat().st_size > 0:
        print(f"  ✓ exists: {target.name}")
        return
    print(f"  ↓ {repo} :: {filename}")
    path = Path(hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest_dir)))
    if path != target and not target.exists():
        target.write_bytes(path.read_bytes())
    print(f"  ✓ {target}")


def main():
    ap = argparse.ArgumentParser(description="Download video-upscale models into ComfyUI")
    ap.add_argument("--comfy-root", type=Path, required=True, help="path to your ComfyUI folder")
    ap.add_argument("--checkpoint-repo", default="SG161222/RealVisXL_V5.0")
    ap.add_argument("--checkpoint-file", default="RealVisXL_V5.0_fp16.safetensors")
    ap.add_argument("--skip-checkpoint", action="store_true",
                    help="esrgan mode only — skip the SDXL checkpoint")
    args = ap.parse_args()

    models = args.comfy_root / "models"
    if not models.exists():
        sys.exit(f"✗ no models/ under {args.comfy_root} — is --comfy-root right?")

    print("upscale model:")
    fetch("lokCX/4x-Ultrasharp", "4x-UltraSharp.pth", models / "upscale_models")

    if not args.skip_checkpoint:
        print("sdxl checkpoint:")
        fetch(args.checkpoint_repo, args.checkpoint_file, models / "checkpoints")

    print("\n✓ done. Next: install the VHS + UltimateSDUpscale custom nodes (see README),"
          " restart ComfyUI, then run preflight.py")


if __name__ == "__main__":
    main()
