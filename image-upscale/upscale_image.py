#!/usr/bin/env python3
"""
upscale_image.py — turn a picked winner into a hi-res MASTER via ComfyUI.

Two modes:
  clean   (default)  ESRGAN model upscale: LoadImage -> UpscaleModelLoader ->
                     ImageUpscaleWithModel [-> ImageScaleBy] -> SaveImage.
                     Fast, sharp, NO drift (does not re-imagine the picture) —
                     the safe master for images you fought to preserve.
  refine  (--refine) Adds an SDXL tile pass (UltimateSDUpscale, RealVisXL, low
                     denoise) on top for extra photoreal micro-detail. Slower;
                     can alter fine detail slightly.

Models (already on this box, shared ComfyUI models dir):
  upscale_models/4x-UltraSharp.pth        (default, 4x)
  upscale_models/RealESRGAN_x2plus.pth    (2x, gentler)
  checkpoints/RealVisXL_V5.0_fp16.safetensors  (for --refine)

Examples:
  # one winner -> <name>_master.png next to it, 4x clean
  python upscale_image.py "…/output/charlie_redo/Charlie and Hazirawn_v1_seed101.png"

  # a whole folder of picks -> ./masters/
  python upscale_image.py ./picks -o ./masters

  # 2x instead of 4x (downscale the 4x result), or use the 2x model
  python upscale_image.py img.png --scale-by 0.5
  python upscale_image.py img.png --model RealESRGAN_x2plus.pth

  # extra detail via the SDXL tile-refine pass
  python upscale_image.py img.png --refine --denoise 0.2

  # see the graph without running
  python upscale_image.py img.png --dry-run
"""
from __future__ import annotations

import sys as _utf8
for _s in (_utf8.stdout, _utf8.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import copy
import json
import sys
import time
import uuid
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install --break-system-packages requests")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class Comfy:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.cid = uuid.uuid4().hex

    def upload(self, path: Path) -> str:
        with path.open("rb") as fh:
            r = requests.post(f"{self.url}/upload/image",
                              files={"image": (path.name, fh, "application/octet-stream")},
                              data={"overwrite": "true", "type": "input"}, timeout=120)
        r.raise_for_status()
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def queue(self, graph: dict) -> str:
        r = requests.post(f"{self.url}/prompt", json={"prompt": graph, "client_id": self.cid}, timeout=60)
        if r.status_code != 200:
            raise RuntimeError(f"/prompt rejected ({r.status_code}): {r.text[:1000]}")
        return r.json()["prompt_id"]

    def wait(self, pid: str, poll=1.5):
        while True:
            h = requests.get(f"{self.url}/history/{pid}", timeout=30).json()
            if pid in h:
                e = h[pid]
                if e.get("status", {}).get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI error: {json.dumps(e['status'])[:1500]}")
                if e.get("outputs"):
                    return e["outputs"]
            time.sleep(poll)

    def save(self, outputs: dict, dest: Path):
        for node in outputs.values():
            for item in node.get("images", []) or []:
                r = requests.get(f"{self.url}/view", params={
                    "filename": item["filename"], "subfolder": item.get("subfolder", ""),
                    "type": item.get("type", "output")}, timeout=300)
                r.raise_for_status()
                dest.write_bytes(r.content)
                return True
        return False


def build_graph(uploaded: str, args, prefix: str) -> dict:
    g = {}
    def add(ct, inp):
        k = str(len(g) + 1); g[k] = {"class_type": ct, "inputs": inp}; return k
    load = add("LoadImage", {"image": uploaded})
    um = add("UpscaleModelLoader", {"model_name": args.model})
    if args.refine:
        ckpt = add("CheckpointLoaderSimple", {"ckpt_name": args.checkpoint})
        pos = add("CLIPTextEncode", {"text": args.prompt, "clip": [ckpt, 1]})
        neg = add("CLIPTextEncode", {"text": args.neg, "clip": [ckpt, 1]})
        us = add("UltimateSDUpscale", {
            "image": [load, 0], "model": [ckpt, 0], "positive": [pos, 0], "negative": [neg, 0],
            "vae": [ckpt, 2], "upscale_model": [um, 0], "upscale_by": args.upscale_by,
            "seed": args.seed if args.seed >= 0 else int(uuid.uuid4().int % (2**32)),
            "steps": args.steps, "cfg": args.cfg, "sampler_name": args.sampler,
            "scheduler": args.scheduler, "denoise": args.denoise,
            "mode_type": "Linear", "tile_width": args.tile, "tile_height": args.tile,
            "mask_blur": 8, "tile_padding": 32, "seam_fix_mode": "Half Tile",
            "seam_fix_denoise": 1.0, "seam_fix_width": 64, "seam_fix_mask_blur": 8,
            "seam_fix_padding": 16, "force_uniform_tiles": True, "tiled_decode": False,
            "batch_size": 1})
        last = [us, 0]
    else:
        up = add("ImageUpscaleWithModel", {"upscale_model": [um, 0], "image": [load, 0]})
        last = [up, 0]
        if abs(args.scale_by - 1.0) > 1e-3:
            sb = add("ImageScaleBy", {"image": [up, 0], "upscale_method": "lanczos",
                                      "scale_by": args.scale_by})
            last = [sb, 0]
    add("SaveImage", {"images": last, "filename_prefix": prefix})
    return g


def gather(src: Path):
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS
                      and "_master" not in p.stem)
    return [src]


def main():
    ap = argparse.ArgumentParser(description="Hi-res master upscale via ComfyUI",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="image file OR folder")
    ap.add_argument("-o", "--out", type=Path, help="output file or dir (default: alongside, *_master.png)")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--model", default="4x-UltraSharp.pth", help="upscale model (4x-UltraSharp.pth | RealESRGAN_x2plus.pth)")
    ap.add_argument("--scale-by", type=float, default=1.0, help="clean mode: rescale the model output (0.5 -> 2x from a 4x model)")
    # refine (SDXL tile) options
    ap.add_argument("--refine", action="store_true", help="add an SDXL tile-refine detail pass")
    ap.add_argument("--checkpoint", default="RealVisXL_V5.0_fp16.safetensors")
    ap.add_argument("--upscale-by", type=float, default=2.0, help="refine: total upscale factor")
    ap.add_argument("--denoise", type=float, default=0.2, help="refine: 0.15-0.30 holds the image; higher adds/alters detail")
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--sampler", default="dpmpp_2m_sde_gpu")
    ap.add_argument("--scheduler", default="karras")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default="a photorealistic high resolution photograph, sharp natural detail, real skin and material texture")
    ap.add_argument("--neg", default="blurry, soft focus, cartoon, painting, illustration, plastic skin, oversmoothed, artifacts")
    ap.add_argument("--dry-run", action="store_true", help="print the graph, queue nothing")
    args = ap.parse_args()

    if not args.target.exists():
        sys.exit(f"no such path: {args.target}")
    images = gather(args.target)
    if not images:
        sys.exit(f"no images found in {args.target}")

    out_is_dir = args.target.is_dir() or (args.out and args.out.suffix == "")
    out_dir = (args.out or args.target.with_name(args.target.name + "_masters")) if out_is_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    comfy = None if args.dry_run else Comfy(args.comfy_url)
    mode = "refine (SDXL tile)" if args.refine else f"clean ESRGAN ({args.model}, scale-by {args.scale_by})"
    print(f"upscale mode: {mode}  |  {len(images)} image(s)")

    for i, img in enumerate(images, 1):
        if out_dir:
            dest = out_dir / f"{img.stem}_master.png"
        else:
            dest = args.out or img.with_name(img.stem + "_master.png")
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[{i}/{len(images)}] skip (exists) {dest.name}"); continue
        prefix = f"master_{img.stem[:40]}"
        if args.dry_run:
            g = build_graph("<uploaded>", args, prefix)
            print(json.dumps(g, indent=2)); print(f"# would write {dest.name}"); continue
        up = comfy.upload(img)
        g = build_graph(up, args, prefix)
        t0 = time.time()
        outs = comfy.wait(comfy.queue(g))
        if comfy.save(outs, dest):
            print(f"[{i}/{len(images)}] {img.name} -> {dest.name}  ({time.time()-t0:.1f}s)")
        else:
            print(f"[{i}/{len(images)}] ! no image returned for {img.name}")
    print("done.")


if __name__ == "__main__":
    main()
