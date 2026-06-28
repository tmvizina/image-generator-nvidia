#!/usr/bin/env python3
"""
generate.py — drive a self-hosted ComfyUI (SDXL + IP-Adapter) from the
cinematographer's image-prompts.cinema.md.

For each shot in a chapter's image-prompts.cinema.md this script:
  1. parses the SDXL Positive / Negative / IP-Adapter references / resolution,
  2. loads EVERY image in each character's `Generated Images/seed images/<Char>/`
     folder, resizes them to a square, and uploads them to ComfyUI,
  3. builds a ComfyUI API graph: SDXL checkpoint -> CLIP encodes ->
     one IPAdapterAdvanced per character (with an optional regional attention
     mask so faces don't bleed between characters) -> KSampler -> VAE -> Save,
  4. queues it, waits, and copies the result back next to the chapter as
     shotNN.png.

This is the batch path; the UI workflow in workflows/ is for hand-tweaking.

Mirrors the cloud_gpu_audit native-run style: run it with plain `python`, no
Docker. On RunPod, start ComfyUI, then point --comfy-url at it (or tunnel it).

Requirements (pip install --break-system-packages if needed):
    requests, pillow
ComfyUI custom node required:
    ComfyUI_IPAdapter_plus  (cubiq)  -> provides IPAdapterUnifiedLoader / IPAdapterAdvanced
Models required (see README.md):
    an SDXL photoreal checkpoint, the SDXL IP-Adapter weights, and the CLIP-vision encoder.

Examples:
    # dry run: build + dump the API graph for each shot, generate nothing
    python image-generation/generate.py --chapter "Book 1/Chapter 06 - The Battle for Greenest" --dry-run

    # real run against a local ComfyUI
    python image-generation/generate.py \
        --chapter "Book 1/Chapter 06 - The Battle for Greenest" \
        --comfy-url http://127.0.0.1:8188 \
        --checkpoint juggernautXL_v9.safetensors --steps 30 --cfg 5.0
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
import io
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

# ---- repo / content layout -------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
# Default content root = the bundled sample tree, so the scripts run out of the
# box. Override with --content-root or the IMG_CONTENT_ROOT env var to point at a
# real manuscript's "Generated Images" tree.
DEFAULT_CONTENT_ROOT = SCRIPT_DIR / "samples"

# These are (re)pointed once the content root is resolved (set_roots()).
GENERATED: Path = DEFAULT_CONTENT_ROOT
SEED_ROOT: Path = DEFAULT_CONTENT_ROOT / "seed-images"


def resolve_content_root(arg):
    root = arg or os.environ.get("IMG_CONTENT_ROOT") or str(DEFAULT_CONTENT_ROOT)
    return Path(root).expanduser().resolve()


def set_roots(content_root: Path) -> None:
    """Point GENERATED / SEED_ROOT at the chosen content root.

    Accepts either per-character seed-folder layout:
      <root>/seed images/<Char>/   (a real manuscript tree)
      <root>/seed-images/<Char>/   (this repo's hyphenated sample tree)
    """
    global GENERATED, SEED_ROOT
    GENERATED = content_root
    spaced = content_root / "seed images"
    hyphen = content_root / "seed-images"
    SEED_ROOT = spaced if spaced.is_dir() else (hyphen if hyphen.is_dir() else spaced)

VALID_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Canonical SDXL negative set (mirrors the skill's cinema-realism-layer.md). A shot's
# Negative may start with the marker "[base]" / "[base set]" — it expands to this.
BASE_NEGATIVE = (
    "cartoon, anime, illustration, painting, drawing, sketch, concept art, 2d, "
    "flat shading, cel shading, render, cgi, video game screenshot, plastic skin, "
    "waxy skin, doll, mannequin, airbrushed, oversaturated, oversmoothed, deformed, "
    "mutated, disfigured, bad anatomy, malformed limbs, extra limbs, extra fingers, "
    "missing fingers, fused fingers, extra arms, bad hands, long neck, cross-eyed, "
    "asymmetrical eyes, lowres, blurry, out of focus, soft focus on subject, jpeg "
    "artifacts, noise, banding, watermark, signature, text, letters, logo, frame, "
    "border, modern clothing, modern objects, wristwatch, duplicate, cloned face, twins"
)


def expand_base(neg: str) -> str:
    """Replace a leading [base] / [base set] marker with BASE_NEGATIVE."""
    return re.sub(r"^\s*\[base(?:\s*set)?\]\s*\+?\s*", BASE_NEGATIVE + ", ", neg, flags=re.I)

# region name -> (x0, y0, x1, y1) as fractions of the frame
REGIONS = {
    "full":              (0.00, 0.00, 1.00, 1.00),
    "left":              (0.00, 0.00, 0.55, 1.00),
    "right":             (0.45, 0.00, 1.00, 1.00),
    "center":            (0.25, 0.00, 0.75, 1.00),
    "left-third":        (0.00, 0.00, 0.40, 1.00),
    "right-third":       (0.60, 0.00, 1.00, 1.00),
    "center-third":      (0.33, 0.00, 0.66, 1.00),
    "foreground":        (0.00, 0.40, 1.00, 1.00),
    "background":        (0.00, 0.00, 1.00, 0.55),
    "foreground-left":   (0.00, 0.40, 0.55, 1.00),
    "foreground-right":  (0.45, 0.40, 1.00, 1.00),
    "background-center": (0.25, 0.00, 0.75, 0.55),
}


# ---- parsing image-prompts.cinema.md --------------------------------------
def resolve_cinema_md(chapter_arg: str) -> Path:
    """Accept a path to the .md, or a 'Book 1/Chapter NN - Title' folder spec."""
    p = Path(chapter_arg)
    if p.suffix == ".md" and p.exists():
        return p
    # try as a folder under Generated Images
    cand = GENERATED / chapter_arg / "image-prompts.cinema.md"
    if cand.exists():
        return cand
    cand2 = Path(chapter_arg) / "image-prompts.cinema.md"
    if cand2.exists():
        return cand2
    sys.exit(f"Could not find image-prompts.cinema.md for: {chapter_arg}\n"
             f"  tried: {cand}\n  run the image-prompt-cinematographer skill first.")


def _section(block: str, start: str, ends: list[str]) -> str:
    """Text between a **start:** marker and the next of the **ends** markers."""
    lo = block.find(start)
    if lo < 0:
        return ""
    lo += len(start)
    hi = len(block)
    for e in ends:
        i = block.find(e, lo)
        if 0 <= i < hi:
            hi = i
    return block[lo:hi].strip()


def parse_res(header: str, default=(832, 1216)) -> tuple[int, int]:
    m = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", header)
    return (int(m.group(1)), int(m.group(2))) if m else default


def parse_ip_refs(text: str) -> list[dict]:
    """Each '- Char -> `seed images/Char/` * weight X * face[+body] * region R'."""
    refs = []
    for line in text.splitlines():
        line = line.strip().lstrip("-").strip()
        if not line or "`" not in line:
            continue
        name = re.split(r"[→>]|->", line)[0].strip().strip("*").strip()
        folder = re.search(r"`([^`]+)`", line)
        weight = re.search(r"weight\s*([0-9.]+)", line, re.I)
        region = re.search(r"region\s*([a-z\-]+)", line, re.I)
        face = "face" in line.lower() and "face+body" not in line.lower()
        if not folder:
            continue
        refs.append({
            "name": name,
            "folder": folder.group(1).strip(),
            "weight": float(weight.group(1)) if weight else 0.75,
            "region": (region.group(1).lower() if region else "full"),
            "face": face,
        })
    return refs


def parse_shots(md_path: Path) -> list[dict]:
    raw = md_path.read_text(encoding="utf-8")
    parts = re.split(r"(?m)^###\s+Shot\s+", raw)[1:]
    shots = []
    for part in parts:
        header = part.splitlines()[0].strip()
        num = re.match(r"(\d+)", header)
        w, h = parse_res(header)
        pos = _section(part, "**Positive:**", ["**Negative:**"])
        neg = _section(part, "**Negative:**", ["**IP-Adapter references:**", "**IP-Adapter:**"])
        ipt = _section(part, "**IP-Adapter references:**", ["**Camera", "**ControlNet", "\n### ", "\n---"])
        if not ipt:
            ipt = _section(part, "**IP-Adapter:**", ["**Camera", "**ControlNet", "\n### ", "\n---"])
        shots.append({
            "num": int(num.group(1)) if num else len(shots) + 1,
            "label": header,
            "width": w, "height": h,
            "positive": " ".join(pos.split()),
            "negative": expand_base(" ".join(neg.split())),
            "refs": parse_ip_refs(ipt),
        })
    return shots


# ---- reference image + mask prep ------------------------------------------
def char_folder(folder_spec: str) -> Path:
    """'seed images/Charlie/' (content-root-relative) -> absolute path.

    Accepts the spaced ('seed images/') or hyphenated ('seed-images/') prefix,
    or a bare character name, and resolves against the chosen SEED_ROOT.
    """
    fs = folder_spec.strip().strip("/")
    m = re.match(r"seed[ -]images/(.*)$", fs, re.I)
    if m:
        return (SEED_ROOT / m.group(1)).resolve()
    return (SEED_ROOT / fs).resolve()


def load_refs(folder: Path, size: int = 512):
    from PIL import Image
    if not folder.is_dir():
        print(f"  ! ref folder missing: {folder}")
        return []
    out = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in VALID_EXT:
            continue
        im = Image.open(f).convert("RGB")
        # center-crop to square then resize -> stable IP-Adapter batching
        s = min(im.size)
        l = (im.width - s) // 2
        t = (im.height - s) // 2
        im = im.crop((l, t, l + s, t + s)).resize((size, size), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        out.append((f.stem, buf.getvalue()))
    return out


def make_mask_png(region: str, w: int, h: int) -> bytes:
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = REGIONS.get(region, REGIONS["full"])
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).rectangle(
        [int(x0 * w), int(y0 * h), int(x1 * w) - 1, int(y1 * h) - 1], fill=255)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---- ComfyUI client --------------------------------------------------------
class Comfy:
    def __init__(self, url: str):
        import requests
        self.requests = requests
        self.url = url.rstrip("/")
        self.client_id = str(uuid.uuid4())

    def upload(self, name: str, data: bytes) -> str:
        r = self.requests.post(
            f"{self.url}/upload/image",
            files={"image": (name, data, "image/png")},
            data={"type": "input", "overwrite": "true"},
            timeout=60,
        )
        r.raise_for_status()
        j = r.json()
        return (j["subfolder"] + "/" + j["name"]) if j.get("subfolder") else j["name"]

    def queue(self, graph: dict) -> str:
        r = self.requests.post(f"{self.url}/prompt",
                               json={"prompt": graph, "client_id": self.client_id},
                               timeout=60)
        r.raise_for_status()
        return r.json()["prompt_id"]

    def wait(self, pid: str, timeout=900) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = self.requests.get(f"{self.url}/history/{pid}", timeout=30)
            if r.ok and r.json().get(pid):
                return r.json()[pid]
            time.sleep(2)
        raise TimeoutError(f"generation timed out: {pid}")

    def fetch(self, fn: str, sub: str, typ: str) -> bytes:
        r = self.requests.get(f"{self.url}/view",
                              params={"filename": fn, "subfolder": sub, "type": typ},
                              timeout=120)
        r.raise_for_status()
        return r.content


# ---- graph builder ---------------------------------------------------------
def build_graph(shot: dict, uploaded: dict, args) -> dict:
    """uploaded: {char_name: {"refs":[names...], "mask":name_or_None}}"""
    g, nid = {}, [0]

    def add(class_type, inputs):
        nid[0] += 1
        k = str(nid[0])
        g[k] = {"class_type": class_type, "inputs": inputs}
        return k

    ckpt = add("CheckpointLoaderSimple", {"ckpt_name": args.checkpoint})
    pos = add("CLIPTextEncode", {"text": shot["positive"], "clip": [ckpt, 1]})
    neg = add("CLIPTextEncode", {"text": shot["negative"], "clip": [ckpt, 1]})
    latent = add("EmptyLatentImage",
                 {"width": shot["width"], "height": shot["height"], "batch_size": args.batch})

    model = [ckpt, 0]
    if any(uploaded.get(r["name"], {}).get("refs") for r in shot["refs"]):
        iploader = add("IPAdapterUnifiedLoader",
                       {"model": [ckpt, 0], "preset": args.ip_preset})
        for ref in shot["refs"]:
            up = uploaded.get(ref["name"], {})
            names = up.get("refs", [])
            if not names:
                continue
            # load each ref, fold into one batch
            batch = None
            for n in names:
                li = add("LoadImage", {"image": n})
                if batch is None:
                    batch = [li, 0]
                else:
                    bn = add("ImageBatch", {"image1": batch, "image2": [li, 0]})
                    batch = [bn, 0]
            ip_inputs = {
                "model": model,
                "ipadapter": [iploader, 1],
                "image": batch,
                "weight": ref["weight"],
                "weight_type": "linear",
                "combine_embeds": "average",
                "start_at": 0.0,
                "end_at": 1.0,
                "embeds_scaling": "V only",
            }
            if up.get("mask"):
                mk = add("LoadImageMask", {"image": up["mask"], "channel": "red"})
                ip_inputs["attn_mask"] = [mk, 0]
            ip = add("IPAdapterAdvanced", ip_inputs)
            model = [ip, 0]

    ks = add("KSampler", {
        "model": model, "positive": [pos, 0], "negative": [neg, 0],
        "latent_image": [latent, 0],
        "seed": args.seed if args.seed >= 0 else int(uuid.uuid4().int % (2**32)),
        "steps": args.steps, "cfg": args.cfg,
        "sampler_name": args.sampler, "scheduler": args.scheduler, "denoise": 1.0,
    })
    vae = add("VAEDecode", {"samples": [ks, 0], "vae": [ckpt, 2]})
    add("SaveImage", {"images": [vae, 0],
                      "filename_prefix": f"cinema_shot{shot['num']:02d}"})
    return g


# ---- main ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chapter", required=True,
                    help="'Book 1/Chapter NN - Title' or a path to image-prompts.cinema.md")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--checkpoint", default="juggernautXL_v9.safetensors")
    ap.add_argument("--ip-preset", default="PLUS (high strength)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--sampler", default="dpmpp_2m_sde_gpu")
    ap.add_argument("--scheduler", default="karras")
    ap.add_argument("--seed", type=int, default=-1, help="-1 = random per shot")
    ap.add_argument("--batch", type=int, default=1, help="images per shot")
    ap.add_argument("--only", type=int, default=0, help="render only this shot number")
    ap.add_argument("--ref-size", type=int, default=512)
    ap.add_argument("--dry-run", action="store_true",
                    help="build + dump the API graph per shot; generate nothing")
    args = ap.parse_args()

    md = resolve_cinema_md(args.chapter)
    out_dir = md.parent
    shots = parse_shots(md)
    if args.only:
        shots = [s for s in shots if s["num"] == args.only]
    print(f"Loaded {len(shots)} shot(s) from {md}")

    comfy = None if args.dry_run else Comfy(args.comfy_url)

    for shot in shots:
        print(f"\n=== Shot {shot['num']:02d} :: {shot['label']}  ({shot['width']}x{shot['height']}) ===")
        uploaded = {}
        for ref in shot["refs"]:
            folder = char_folder(ref["folder"])
            imgs = load_refs(folder, args.ref_size)
            print(f"  {ref['name']:10s} weight {ref['weight']:.2f} region {ref['region']:14s} "
                  f"refs={len(imgs)} from {folder.name}/")
            entry = {"refs": [], "mask": None}
            if args.dry_run:
                entry["refs"] = [f"<{folder.name}/{stem}.png>" for stem, _ in imgs]
                if ref["region"] != "full":
                    entry["mask"] = f"<mask:{ref['region']}>"
            else:
                for stem, data in imgs:
                    u = uuid.uuid4().hex[:8]
                    entry["refs"].append(comfy.upload(f"ref_{ref['name']}_{stem}_{u}.png", data))
                if ref["region"] != "full":
                    mdata = make_mask_png(ref["region"], shot["width"], shot["height"])
                    entry["mask"] = comfy.upload(
                        f"mask_{ref['name']}_{ref['region']}_{uuid.uuid4().hex[:8]}.png", mdata)
            uploaded[ref["name"]] = entry

        graph = build_graph(shot, uploaded, args)

        if args.dry_run:
            dump = out_dir / f"api_shot{shot['num']:02d}.json"
            dump.write_text(json.dumps(graph, indent=2), encoding="utf-8")
            print(f"  [dry-run] wrote {dump.name} ({len(graph)} nodes)")
            continue

        pid = comfy.queue(graph)
        print(f"  queued {pid} — waiting...")
        hist = comfy.wait(pid)
        saved = 0
        for node_out in hist.get("outputs", {}).values():
            for img in node_out.get("images", []):
                data = comfy.fetch(img["filename"], img.get("subfolder", ""), img.get("type", "output"))
                suffix = "" if saved == 0 else f"_{saved+1}"
                dest = out_dir / f"shot{shot['num']:02d}{suffix}.png"
                dest.write_bytes(data)
                print(f"  saved {dest.name}")
                saved += 1
        if not saved:
            print("  ! no images returned — check ComfyUI logs (missing model/custom node?)")

    print("\nDone.")


if __name__ == "__main__":
    main()
