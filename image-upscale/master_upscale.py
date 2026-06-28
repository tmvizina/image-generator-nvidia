#!/usr/bin/env python3
"""
master_upscale.py — two-stage hi-res MASTER pipeline via ComfyUI, saving BOTH stages.

  Stage 1  4x-UltraSharp ESRGAN upscale (sharp, no drift)        -> <name>_4x.png
  Stage 2  RealVisXL_V5.0 tile-refine pass over the stage-1 image -> <name>_master.png
           (UltimateSDUpscale at scale 1.0 = tiled SDXL img2img refine in place;
            low denoise holds the picture and just adds photoreal micro-detail.)

One ComfyUI graph, two SaveImage nodes — the 4x image stays on the GPU between
stages (no re-upload). Both files are written back.

Models (already on this box, shared ComfyUI models dir):
  upscale_models/4x-UltraSharp.pth
  checkpoints/RealVisXL_V5.0_fp16.safetensors

Examples:
  # one winner -> Charlie..._4x.png  +  Charlie..._master.png  next to it
  python master_upscale.py "…/charlie_redo/Charlie and Hazirawn_v1_seed101.png"

  # a folder of picks -> ./masters/  (both stages per image)
  python master_upscale.py ./picks -o ./masters

  # stronger / gentler refine (default 0.25; 0.15 = very faithful, 0.35 = more detail)
  python master_upscale.py img.png --denoise 0.30

  # see the graph without running
  python master_upscale.py img.png --dry-run
"""
from __future__ import annotations

import sys as _utf8
for _s in (_utf8.stdout, _utf8.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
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
            raise RuntimeError(f"/prompt rejected ({r.status_code}): {r.text[:1200]}")
        return r.json()["prompt_id"]

    def wait(self, pid: str, poll=2.0):
        while True:
            h = requests.get(f"{self.url}/history/{pid}", timeout=30).json()
            if pid in h:
                e = h[pid]
                if e.get("status", {}).get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI error: {json.dumps(e['status'])[:1500]}")
                if e.get("outputs"):
                    return e["outputs"]
            time.sleep(poll)

    def fetch(self, item) -> bytes:
        r = requests.get(f"{self.url}/view", params={
            "filename": item["filename"], "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output")}, timeout=300)
        r.raise_for_status()
        return r.content


def build_graph(uploaded: str, args, p1: str, p2: str) -> dict:
    g = {}
    def add(ct, inp):
        k = str(len(g) + 1); g[k] = {"class_type": ct, "inputs": inp}; return k

    load = add("LoadImage", {"image": uploaded})
    um = add("UpscaleModelLoader", {"model_name": args.upscale_model})
    # --- stage 1: ESRGAN 4x, saved ---
    up = add("ImageUpscaleWithModel", {"upscale_model": [um, 0], "image": [load, 0]})
    add("SaveImage", {"images": [up, 0], "filename_prefix": p1})
    # --- stage 2: RealVisXL tiled refine over the stage-1 image, saved ---
    ckpt = add("CheckpointLoaderSimple", {"ckpt_name": args.checkpoint})
    pos = add("CLIPTextEncode", {"text": args.prompt, "clip": [ckpt, 1]})
    neg = add("CLIPTextEncode", {"text": args.neg, "clip": [ckpt, 1]})
    us = add("UltimateSDUpscale", {
        "image": [up, 0], "model": [ckpt, 0], "positive": [pos, 0], "negative": [neg, 0],
        "vae": [ckpt, 2], "upscale_model": [um, 0], "upscale_by": args.refine_by,
        "seed": args.seed if args.seed >= 0 else int(uuid.uuid4().int % (2**32)),
        "steps": args.steps, "cfg": args.cfg, "sampler_name": args.sampler,
        "scheduler": args.scheduler, "denoise": args.denoise,
        "mode_type": "Linear", "tile_width": args.tile, "tile_height": args.tile,
        "mask_blur": 8, "tile_padding": 32, "seam_fix_mode": "Half Tile",
        "seam_fix_denoise": 1.0, "seam_fix_width": 64, "seam_fix_mask_blur": 8,
        "seam_fix_padding": 16, "force_uniform_tiles": True, "tiled_decode": False,
        "batch_size": 1})
    add("SaveImage", {"images": [us, 0], "filename_prefix": p2})
    return g


def gather(src: Path):
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS
                      and not p.stem.endswith(("_4x", "_master")))
    return [src]


def main():
    ap = argparse.ArgumentParser(description="Two-stage master upscale (4x-UltraSharp -> RealVisXL refine)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="image file OR folder of picks")
    ap.add_argument("-o", "--out", type=Path, help="output dir (default: alongside the input)")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--upscale-model", default="4x-UltraSharp.pth")
    ap.add_argument("--checkpoint", default="RealVisXL_V5.0_fp16.safetensors")
    ap.add_argument("--refine-by", type=float, default=1.0, help="stage-2 scale (1.0 = refine the 4x in place)")
    ap.add_argument("--denoise", type=float, default=0.25, help="stage-2 strength; 0.15 faithful .. 0.35 more detail")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--sampler", default="dpmpp_2m_sde_gpu")
    ap.add_argument("--scheduler", default="karras")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default="a photorealistic high resolution photograph, sharp natural detail, real skin and material texture, film grain")
    ap.add_argument("--neg", default="blurry, soft focus, cartoon, painting, illustration, plastic skin, oversmoothed, artifacts, deformed")
    ap.add_argument("--only", choices=["4x", "master", "both"], default="both", help="which stage's output to keep")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.target.exists():
        sys.exit(f"no such path: {args.target}")
    images = gather(args.target)
    if not images:
        sys.exit(f"no images found in {args.target}")

    out_dir = args.out if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    comfy = None if args.dry_run else Comfy(args.comfy_url)
    print(f"two-stage master: 4x-UltraSharp -> RealVisXL refine (denoise {args.denoise})  |  {len(images)} image(s)")

    for i, img in enumerate(images, 1):
        base = (out_dir / img.stem) if out_dir else img.with_suffix("")
        dest_4x = base.with_name(base.name + "_4x.png")
        dest_master = base.with_name(base.name + "_master.png")
        want_4x = args.only in ("4x", "both")
        want_master = args.only in ("master", "both")
        done = (not want_4x or dest_4x.exists()) and (not want_master or dest_master.exists())
        if done:
            print(f"[{i}/{len(images)}] skip (exists) {img.stem}"); continue

        # unique, prefix-routable filenames per stage
        tag = uuid.uuid4().hex[:6]
        p1, p2 = f"s1_{tag}", f"s2_{tag}"
        if args.dry_run:
            g = build_graph("<uploaded>", args, p1, p2)
            print(json.dumps(g, indent=2))
            print(f"# would write {dest_4x.name} + {dest_master.name}"); continue

        up = comfy.upload(img)
        g = build_graph(up, args, p1, p2)
        t0 = time.time()
        outs = comfy.wait(comfy.queue(g))
        saved = []
        for node in outs.values():
            for item in node.get("images", []) or []:
                fn = item["filename"]
                if want_4x and fn.startswith(p1):
                    dest_4x.write_bytes(comfy.fetch(item)); saved.append(dest_4x.name)
                elif want_master and fn.startswith(p2):
                    dest_master.write_bytes(comfy.fetch(item)); saved.append(dest_master.name)
        print(f"[{i}/{len(images)}] {img.name} -> {', '.join(saved) or '(nothing?)'}  ({time.time()-t0:.1f}s)")
    print("done.")


if __name__ == "__main__":
    main()
