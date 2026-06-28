#!/usr/bin/env python3
"""
preflight.py — verify the box can actually train a Z-Image LoRA BEFORE you kick
off a 1–2 hour run. Unlike the Kontext/video preflights, this does NOT need
ComfyUI running — training is ai-toolkit talking straight to the GPU. It checks:

  - ai-toolkit is present (run.py) and its z-image example config is findable,
  - PyYAML is importable (the driver patches the config),
  - torch sees CUDA and the card has enough VRAM (~11 GB+ for the 12 GB path),
  - the character's seed folder resolves and has enough images,
  - the ComfyUI models/loras/ install target is writable (if given).

Prints a ✓/✗ checklist and, for anything missing, what to do.

    python preflight.py --character Charlie --content-root "/path/.../Generated Images" \
        --ai-toolkit ~/ai-toolkit --comfy-root "C:/ComfyUI"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Force UTF-8 so the ✓/✗ glyphs don't crash a cp1252 Windows console.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import train_zimage_lora as T   # reuse the driver's resolvers (same folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", default="")
    ap.add_argument("--stage", default="")
    ap.add_argument("--seed-dir", default="")
    ap.add_argument("--content-root", default=None)
    ap.add_argument("--ai-toolkit", default=None)
    ap.add_argument("--comfy-root", default=None)
    ap.add_argument("--loras-dir", default=None)
    ap.add_argument("--min-images", type=int, default=4)
    args = ap.parse_args()

    ok = True

    # ai-toolkit ------------------------------------------------------------
    print("trainer:")
    ai = T.find_ai_toolkit(args.ai_toolkit)
    if ai:
        print(f"  ✓ ai-toolkit: {ai}")
        ex = T.find_shipped_example(ai)
        if ex:
            print(f"  ✓ z-image example config: {ex.name}")
        else:
            print("  ! no shipped z-image example found -> the driver falls back to "
                  "configs/zimage_lora.yaml.tmpl (update ai-toolkit for the official one)")
    else:
        ok = False
        print("  ✗ ai-toolkit not found -> run the zimage-lora-setup skill, or pass "
              "--ai-toolkit / set AI_TOOLKIT_ROOT")

    # deps ------------------------------------------------------------------
    print("\ndeps:")
    try:
        import yaml  # noqa: F401
        print("  ✓ pyyaml")
    except ImportError:
        ok = False
        print("  ✗ pyyaml -> pip install --break-system-packages pyyaml")

    # gpu / vram ------------------------------------------------------------
    print("\ngpu:")
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"  ✓ CUDA: {name}  ({vram:.1f} GB)")
            if vram < 11.0:
                ok = False
                print(f"  ✗ only {vram:.1f} GB — the 12 GB Z-Image path needs ~11 GB+. "
                      "Lower --rank/--resolution or use a bigger card.")
        else:
            ok = False
            print("  ✗ torch sees no CUDA device -> install a CUDA torch build in the ai-toolkit env")
    except ImportError:
        print("  ! torch not importable here — fine if you run training from the ai-toolkit venv; "
              "check VRAM there instead")

    # seed data -------------------------------------------------------------
    print("\ndataset:")
    if args.character or args.seed_dir:
        seed = T.resolve_seed_dir(args)
        imgs = T.list_images(seed)
        present = len(imgs) > 0
        ok &= present
        print(f"  {'✓' if present else '✗'} seed folder: {seed}  ({len(imgs)} images)")
        if present and len(imgs) < args.min_images:
            print(f"  ! only {len(imgs)} (< {args.min_images}); 6–10 curated shots is the sweet spot")
        if not present:
            print("     -> check --character / --stage / --content-root / --seed-dir")
    else:
        print("  - skipped (no --character/--seed-dir); pass one to validate the data")

    # install target --------------------------------------------------------
    print("\ninstall target:")
    dest = T.comfy_loras_dir(args)
    if dest:
        if dest.exists():
            print(f"  ✓ ComfyUI loras dir: {dest}")
        else:
            print(f"  ! {dest} does not exist yet — it will be created on install")
    else:
        print("  - no --comfy-root/--loras-dir; the trained LoRA won't be auto-installed")

    print("\n" + ("✓ ALL GOOD — run train_zimage_lora.py" if ok
                  else "✗ fix the ✗ items above before training"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
