#!/usr/bin/env python3
"""
preflight.py — verify you can build a Z-Image LoRA dataset BEFORE you run the
captioner. Unlike the Kontext/render preflights this does NOT need ComfyUI — the
default Path A is pure file work. It checks:

  - the character's reference folder resolves (or a single seed falls back),
  - Pillow is importable (normalize / augment contact sheet need it),
  - the caption profile resolves/scaffolds and its `category` is set (not the
    placeholder), and the trigger token is clean + not already in use,
  - ComfyUI is reachable ONLY if --augment/--comfy-url is given (the VLM auto-caption
    path); the default augment ingest does not need it.

Prints a ✓/✗/! checklist and, for anything missing, what to do.

    python preflight.py --character Gilbert --variant plate \
        --content-root "/path/.../Generated Images"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import zimage_lora_dataset as D  # reuse the driver's resolvers (same folder)


def _comfy_reachable(url: str) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/system_stats", timeout=4) as r:
            return r.status == 200
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", default="")
    ap.add_argument("--variant", "--stage", dest="variant", default="")
    ap.add_argument("--seed-dir", default="")
    ap.add_argument("--content-root", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--category", default=None)
    ap.add_argument("--background", default=None)
    ap.add_argument("--lighting", default=None)
    ap.add_argument("--trigger", default=None)
    ap.add_argument("--augment", default=None)
    ap.add_argument("--comfy-url", default=None)
    ap.add_argument("--min-images", type=int, default=6)
    args = ap.parse_args()

    if not args.character and not args.seed_dir:
        sys.exit("✗ give --character (and optional --variant) or --seed-dir")
    if args.seed_dir and not args.character:
        args.character = Path(args.seed_dir).name.split("-")[0]

    ok = True

    # reference data --------------------------------------------------------
    print("dataset source:")
    seed_dir = D.resolve_seed_dir(args)
    imgs = D.list_images(seed_dir)
    sroot = D.seed_root(D.resolve_content_root(args.content_root))
    if imgs:
        print(f"  ✓ reference folder: {seed_dir}  ({len(imgs)} image(s))")
        canon = [i for i in imgs if D.view_for(i) is not None]
        print(f"  {'✓' if canon else '!'} {len(canon)} canonical NN-<view> file(s) "
              f"(the rest caption as a neutral front portrait)")
        if len(imgs) < args.min_images:
            print(f"  ! only {len(imgs)} (< {args.min_images}); 8–12 curated views is the "
                  "sweet spot, 12–25 with --augment")
    else:
        single = None
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = sroot / f"{args.character}{ext}"
            if cand.is_file():
                single = cand
                break
        if single:
            print(f"  ! no folder at {seed_dir} — single seed {single.name} would be used "
                  "(ONE image overfits; run flux-reference-angles first)")
        else:
            ok = False
            print(f"  ✗ no images at {seed_dir} and no '{args.character}.*' under {sroot}")
            print("     -> run flux-reference-angles, or fix --character/--variant/--content-root")

    # deps ------------------------------------------------------------------
    print("\ndeps:")
    try:
        import PIL  # noqa: F401
        print("  ✓ Pillow")
    except ImportError:
        ok = False
        print("  ✗ Pillow -> pip install --break-system-packages pillow")

    # profile + trigger -----------------------------------------------------
    print("\nprofile + trigger:")
    try:
        prof, src = D.load_profile(args, seed_dir if imgs else sroot)
        trig = D.derive_trigger(args, prof)
        print(f"  ✓ profile: {src}   category={prof['category']!r}")
        if prof["category"].strip().lower() in ("a character", "character", ""):
            print("  ! category is the placeholder — set the species/sex anchor before captioning")
        print(f"  {'✓' if trig else '✗'} trigger: {trig}   (lora {D.lora_name(args)})")
        for w in D.validate_trigger(trig, sroot, seed_dir):
            print(f"  ! {w}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  ✗ profile/trigger error: {e}")

    # comfy (only for --augment VLM auto-caption) ---------------------------
    print("\ncomfy (augment only):")
    if args.augment or args.comfy_url:
        url = args.comfy_url or "http://127.0.0.1:8188"
        if _comfy_reachable(url):
            print(f"  ✓ ComfyUI reachable at {url}")
        else:
            print(f"  ! ComfyUI NOT reachable at {url} — augment INGEST still works "
                  "(agent captions the images); only Comfy VLM auto-caption needs it")
    else:
        print("  - skipped (no --augment/--comfy-url; the default path is offline)")

    print("\n" + ("✓ ALL GOOD — run zimage_lora_dataset.py" if ok
                  else "✗ fix the ✗ items above first"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
