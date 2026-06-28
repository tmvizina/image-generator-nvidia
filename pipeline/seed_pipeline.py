#!/usr/bin/env python3
"""
seed_pipeline.py — end-to-end AUTO fan-out for The Road Beneath Dragon Wings seed art.

Chain (per input image), reusing the validated drivers:
  1. refine  — RealVisXL refine at NATIVE res, denoise sweep (default 0.1/0.15/0.2)
               -> image-upscale/upscale_image.py --refine --upscale-by 1.0
  2. upscale — 4x-UltraSharp each refine                  -> image-upscale/upscale_image.py (clean)
  3. eyes    — eye-detail each master, denoise (default 0.3/0.4)
               -> face-restore/eye_detailer.py
  = (refine x eyes) finals per seed image (default 3x2 = 6) + per-stage stitches.

CodeFormer is intentionally NOT in the auto chain (run face-restore/face_restore.py
manually if you want a face polish). Output tree under <out>/ :
  1_refine/  2_masters/  3_eyes/   (+ __refine and __finals stitches)

Resumable (skips existing). Dry-run prints every command and writes nothing.
Run with a python that has `requests` + `pillow` (the Comfy Desktop venv works).

Examples:
  python seed_pipeline.py --input "<seeds folder>" --comfy-url http://127.0.0.1:8188
  python seed_pipeline.py --input img.png --refine-denoise 0.1,0.15,0.2 --eye-denoise 0.3,0.4
  python seed_pipeline.py --input ./seeds --dry-run
  python seed_pipeline.py --input ./seeds --stages refine,upscale    # partial
"""
from __future__ import annotations
import sys
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
import argparse, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
UPSCALER = REPO / "image-upscale" / "upscale_image.py"
EYE = REPO / "face-restore" / "eye_detailer.py"
STITCH = HERE / "_stitch.py"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Prefer a python that has BOTH requests (drivers) and pillow (stitch) — the Comfy
# Desktop venv qualifies. Falls back to whatever runs this script.
_VENV = Path(r"C:/Users/tmviz/AppData/Local/Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI/.venv/Scripts/python.exe")
DEFAULT_PY = str(_VENV) if _VENV.exists() else sys.executable


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="seed image OR folder of seeds")
    ap.add_argument("--out", type=Path, help="output root (default: <input>/pipeline_out)")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--refine-denoise", default="0.1,0.15,0.2")
    ap.add_argument("--eye-denoise", default="0.3,0.4")
    ap.add_argument("--seed", type=int, default=101, help="seed for the RealVisXL refine")
    ap.add_argument("--python", default=DEFAULT_PY, help="python for the drivers/stitch (needs requests+pillow; defaults to the Comfy Desktop venv)")
    ap.add_argument("--stages", default="refine,upscale,eyes", help="comma subset of refine,upscale,eyes")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rdens = [d.strip() for d in args.refine_denoise.split(",") if d.strip()]
    edens = [d.strip() for d in args.eye_denoise.split(",") if d.strip()]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    PY = args.python

    if not args.input.exists():
        sys.exit(f"no such input: {args.input}")
    seeds = (sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXTS)
             if args.input.is_dir() else [args.input])
    if not seeds:
        sys.exit(f"no images in {args.input}")
    root = args.out or (args.input if args.input.is_dir() else args.input.parent) / "pipeline_out"
    d_ref, d_mas, d_eye = root/"1_refine", root/"2_masters", root/"3_eyes"
    for d in (d_ref, d_mas, d_eye):
        if not args.dry_run: d.mkdir(parents=True, exist_ok=True)

    print(f"pipeline: {len(seeds)} seed(s) | refine {rdens} -> 4x -> eyes {edens} "
          f"= {len(rdens)*len(edens)} finals/seed | stages={stages}{'  [DRY-RUN]' if args.dry_run else ''}")

    def call(*cmd):
        cmd = [str(c) for c in cmd]
        if args.dry_run: print("   $", " ".join(f'"{c}"' if " " in c else c for c in cmd)); return
        subprocess.run(cmd, check=False)

    def have(p: Path):  # treat as done if exists non-empty (and not dry-run forcing rebuild)
        return p.exists() and p.stat().st_size > 0

    # --- 1. refine -----------------------------------------------------------
    if "refine" in stages:
        print("== STAGE 1: RealVisXL refine (native) ==")
        for s in seeds:
            stitch = ["original", str(s)]
            for d in rdens:
                out = d_ref / f"{s.stem}__r{d}.png"
                if not have(out):
                    call(PY, UPSCALER, str(s), "--refine", "--upscale-by", "1.0",
                         "--denoise", d, "--seed", args.seed, "--comfy-url", args.comfy_url, "-o", str(out))
                stitch += [f"r{d}", str(out)]
            call(PY, STITCH, str(d_ref / f"{s.stem}__refine.png"), len(rdens)+1, *stitch)

    # --- 2. upscale (4x each refine) ----------------------------------------
    if "upscale" in stages:
        print("== STAGE 2: 4x-UltraSharp ==")
        for s in seeds:
            for d in rdens:
                src = d_ref / f"{s.stem}__r{d}.png"
                out = d_mas / f"{s.stem}__r{d}_4x.png"
                if not have(out):
                    call(PY, UPSCALER, str(src), "--comfy-url", args.comfy_url, "-o", str(out))

    # --- 3. eyes (eye-detail each master) -----------------------------------
    if "eyes" in stages:
        print("== STAGE 3: eye-detail ==")
        for s in seeds:
            finals = []
            for d in rdens:
                master = d_mas / f"{s.stem}__r{d}_4x.png"
                for e in edens:
                    out = d_eye / f"{s.stem}__r{d}_4x_eye_d{e}.png"   # eye_detailer names it <stem>_eye_d{e}.png
                    if not have(out):
                        call(PY, EYE, str(master), "--denoise", e, "--comfy-url", args.comfy_url, "-o", str(d_eye))
                    finals += [f"r{d} eye{e}", str(out)]
            call(PY, STITCH, str(d_eye / f"{s.stem}__finals.png"), len(edens), *finals)

    print("done." if not args.dry_run else "dry-run complete.")
    print(f"outputs under: {root}")


if __name__ == "__main__":
    main()
