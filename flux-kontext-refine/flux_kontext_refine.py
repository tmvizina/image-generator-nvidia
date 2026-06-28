#!/usr/bin/env python3
"""
flux_kontext_refine.py — one-pass FLUX.1 Kontext "make it photoreal, keep the
subject" over a self-hosted ComfyUI, driven entirely from the command line.

You do NOT build a workflow by hand. This script ships the full Kontext graph
(workflows/flux_kontext_refine.api.json), and for each target image it:
  1. uploads the image to ComfyUI (POST /upload/image),
  2. patches the graph (image, prompt, seed, steps, guidance, model files),
  3. queues it (POST /prompt), waits, and pulls the result back via /view.

"Just set the target image":
    python flux_kontext_refine.py myart.png
A whole folder works too (batch, resumable — already-done outputs are skipped):
    python flux_kontext_refine.py ./starts -o ./photoreal

Run preflight.py first if you're not sure the models/nodes are installed.

Requirements (pip install --break-system-packages if needed):
    requests
ComfyUI custom node:
    ComfyUI-GGUF (city96)   -> UnetLoaderGGUF
Models (see README.md / fetch_models.py):
    models/diffusion_models/flux1-kontext-dev-Q5_K_M.gguf   (or another quant)
    models/text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors
    models/text_encoders/clip_l.safetensors
    models/vae/ae.safetensors
ComfyUI itself must be recent enough to have the native nodes
FluxKontextImageScale / ReferenceLatent / FluxGuidance (update ComfyUI if missing).

Mirrors generate.py: plain `python`, no Docker; point --comfy-url at a local or
tunneled ComfyUI.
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

SCRIPT_DIR = Path(__file__).resolve().parent
WORKFLOW = SCRIPT_DIR / "workflows" / "flux_kontext_refine.api.json"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# node ids in the shipped graph (keep in sync with the .api.json)
N_UNET, N_CLIP, N_VAE, N_LOAD = "1", "2", "3", "4"
N_PROMPT, N_GUIDE, N_KSAMP, N_SAVE = "7", "9", "11", "13"


def load_graph(args) -> dict:
    g = json.loads(WORKFLOW.read_text())
    g[N_UNET]["inputs"]["unet_name"] = args.unet
    g[N_CLIP]["inputs"]["clip_name1"] = args.t5
    g[N_CLIP]["inputs"]["clip_name2"] = args.clip_l
    g[N_VAE]["inputs"]["vae_name"] = args.vae
    if args.prompt:
        g[N_PROMPT]["inputs"]["text"] = args.prompt
    g[N_GUIDE]["inputs"]["guidance"] = args.guidance
    g[N_KSAMP]["inputs"]["steps"] = args.steps
    g[N_KSAMP]["inputs"]["denoise"] = args.denoise
    return g


def upload_image(comfy: str, path: Path) -> str:
    with path.open("rb") as fh:
        r = requests.post(
            f"{comfy}/upload/image",
            files={"image": (path.name, fh, "application/octet-stream")},
            data={"overwrite": "true", "type": "input"},
            timeout=120,
        )
    r.raise_for_status()
    j = r.json()
    sub = j.get("subfolder", "")
    return f"{sub}/{j['name']}" if sub else j["name"]


def queue(comfy: str, cid: str, graph: dict) -> str:
    r = requests.post(f"{comfy}/prompt", json={"prompt": graph, "client_id": cid}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"/prompt rejected ({r.status_code}): {r.text[:1000]}")
    return r.json()["prompt_id"]


def wait(comfy: str, pid: str, poll: float = 1.5) -> dict:
    while True:
        h = requests.get(f"{comfy}/history/{pid}", timeout=30).json()
        if pid in h:
            entry = h[pid]
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error on {pid}: {json.dumps(st)[:1500]}")
            if entry.get("outputs"):
                return entry["outputs"]
        time.sleep(poll)


def save_result(comfy: str, outputs: dict, dest: Path):
    for node in outputs.values():
        for item in node.get("images", []) or []:
            r = requests.get(f"{comfy}/view", params={
                "filename": item["filename"],
                "subfolder": item.get("subfolder", ""),
                "type": item.get("type", "output"),
            }, timeout=300)
            r.raise_for_status()
            dest.write_bytes(r.content)
            return
    raise RuntimeError("no image found in ComfyUI outputs")


def gather(src: Path) -> list[Path]:
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    return [src]


def main():
    ap = argparse.ArgumentParser(description="FLUX.1 Kontext photoreal refine pass")
    ap.add_argument("target", type=Path, help="image file OR folder of images")
    ap.add_argument("-o", "--out", type=Path, help="output file or dir (default: alongside, *_photoreal.png)")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--prompt", help="override the edit instruction")
    ap.add_argument("--seed", type=int, default=0, help="0 = vary per image")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--denoise", type=float, default=1.0)
    ap.add_argument("--unet", default="flux1-kontext-dev-Q5_K_M.gguf")
    ap.add_argument("--t5", default="t5xxl_fp8_e4m3fn_scaled.safetensors")
    ap.add_argument("--clip-l", dest="clip_l", default="clip_l.safetensors")
    ap.add_argument("--vae", default="ae.safetensors")
    ap.add_argument("--dry-run", action="store_true", help="print the patched graph, queue nothing")
    args = ap.parse_args()

    if not args.target.exists():
        sys.exit(f"no such path: {args.target}")
    images = gather(args.target)
    if not images:
        sys.exit(f"no images found in {args.target}")

    base_graph = load_graph(args)
    if args.dry_run:
        demo = copy.deepcopy(base_graph)
        demo[N_LOAD]["inputs"]["image"] = "<uploaded at runtime>"
        demo[N_KSAMP]["inputs"]["seed"] = args.seed
        print(json.dumps(demo, indent=2))
        print(f"\n# would process {len(images)} image(s)", file=sys.stderr)
        return

    out_is_dir = args.target.is_dir() or (args.out and args.out.suffix == "")
    if out_is_dir:
        out_dir = args.out or args.target.with_name(args.target.name + "_photoreal")
        out_dir.mkdir(parents=True, exist_ok=True)

    cid = uuid.uuid4().hex
    for i, img in enumerate(images, 1):
        if out_is_dir:
            dest = out_dir / f"{img.stem}_photoreal.png"
        else:
            dest = args.out or img.with_name(img.stem + "_photoreal.png")
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[{i}/{len(images)}] skip (exists) {dest.name}")
            continue
        g = copy.deepcopy(base_graph)
        g[N_LOAD]["inputs"]["image"] = upload_image(args.comfy_url, img)
        g[N_KSAMP]["inputs"]["seed"] = args.seed if args.seed else (1000 + i)
        t0 = time.time()
        pid = queue(args.comfy_url, cid, g)
        outputs = wait(args.comfy_url, pid)
        save_result(args.comfy_url, outputs, dest)
        print(f"[{i}/{len(images)}] {img.name} -> {dest.name}  ({time.time()-t0:.1f}s)")

    print("done.")


if __name__ == "__main__":
    main()
