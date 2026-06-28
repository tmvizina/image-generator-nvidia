#!/usr/bin/env python3
"""
fetch_models.py — download the four FLUX.1 Kontext model files into a ComfyUI
install, into the correct subfolders. All sources are PUBLIC (no HF token, no
gated license to accept).

    pip install --break-system-packages huggingface_hub
    python fetch_models.py --comfy-root "C:/ComfyUI"           # Windows portable
    python fetch_models.py --comfy-root ~/ComfyUI --quant Q4_K_S   # more headroom

Quant guide for a 12 GB card (3080 Ti):
    Q6_K     ~9.9 GB  best quality, tight
    Q5_K_M   ~8.4 GB  recommended default
    Q4_K_S   ~6.8 GB  most headroom / fastest, slight quality loss

Downloads:
    diffusion_models/  flux1-kontext-dev-<quant>.gguf   (QuantStack/FLUX.1-Kontext-dev-GGUF)
    text_encoders/     t5xxl_fp8_e4m3fn_scaled.safetensors, clip_l.safetensors
                                                          (comfyanonymous/flux_text_encoders)
    vae/               ae.safetensors                    (Comfy-Org/Lumina_Image_2.0_Repackaged)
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
    path = hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest_dir))
    # hf may nest under the filename's subfolder; flatten to dest_dir/<name>
    p = Path(path)
    if p != target:
        target.write_bytes(p.read_bytes()) if not target.exists() else None
    print(f"  ✓ {target}")


def main():
    ap = argparse.ArgumentParser(description="Download FLUX.1 Kontext models into ComfyUI")
    ap.add_argument("--comfy-root", type=Path, required=True, help="path to your ComfyUI folder")
    ap.add_argument("--quant", default="Q5_K_M", choices=["Q6_K", "Q5_K_M", "Q4_K_S"])
    args = ap.parse_args()

    models = args.comfy_root / "models"
    if not models.exists():
        sys.exit(f"✗ no models/ under {args.comfy_root} — is --comfy-root right?")

    print("diffusion model (gguf):")
    fetch("QuantStack/FLUX.1-Kontext-dev-GGUF",
          f"flux1-kontext-dev-{args.quant}.gguf", models / "diffusion_models")

    print("text encoders:")
    fetch("comfyanonymous/flux_text_encoders",
          "t5xxl_fp8_e4m3fn_scaled.safetensors", models / "text_encoders")
    fetch("comfyanonymous/flux_text_encoders",
          "clip_l.safetensors", models / "text_encoders")

    print("vae:")
    fetch("Comfy-Org/Lumina_Image_2.0_Repackaged",
          "split_files/vae/ae.safetensors", models / "vae")

    print("\n✓ done. Now run:  python preflight.py --quant-file flux1-kontext-dev-%s.gguf"
          % args.quant)
    print("  (or just: python preflight.py  if you used the default Q5_K_M)")


if __name__ == "__main__":
    main()
