#!/usr/bin/env python3
"""
zimage_curate.py — drive a self-hosted ComfyUI running the author's **Z-Image**
checkpoint (eventHorizon_zitV30.safetensors / Z-Image Turbo) from the
cinematographer-v2's image-prompts.zimage.md, in a **best-of-N → curate →
upscale → A/B** loop.

This is the Z-Image sibling of generate.py (which is SDXL + IP-Adapter). It does
the *pixels + provenance*; a human or the `zimage-render-curator` skill (Claude as
visual judge) does the *picking*. Three subcommands:

  render   for each shot in image-prompts.zimage.md, render N candidates
           (default 10) into Generated Images/<chapter>/_candidates/shotNN/, and
           build a labelled contact sheet for eyeballing.

  upscale  upscale the chosen candidate(s) of one shot — e.g. the best two the
           judge shortlisted — through the in-code Z-Image upscale graph (or your
           own exported workflow via --upscale-workflow).

  assign   after the upscales are reviewed, copy the chosen two to the chapter
           folder as shotNN_A.png (hero) and shotNN_B.png (alternate) and record
           the decision in _candidates/candidates.json.

Two graph sources (you picked BOTH):
  * in-code default — a standard Z-Image graph built here (eventHorizon_zitV30,
    CFG 1, 8–12 steps, euler/simple). Works today, no external file.
  * --gen-workflow / --upscale-workflow PATH — load an exported ComfyUI
    "Save (API Format)" JSON (your tuned v2 workflow) and patch the prompt / seed /
    size / checkpoint (gen) or the input image (upscale) into it, matching your
    graph exactly. See reference/comfyui-zimage-setup.md in the skill.

Like generate.py / run_book.py this is the native path: plain `python`, no Docker.
Stand up ComfyUI with the Z-Image checkpoint, then point --comfy-url at it (the
3080 Ti PC over the LAN, or an SSH tunnel).

Requirements (pip install --break-system-packages if needed):
    requests, pillow

Examples:
    # 1) dry-run: build + dump the API graph for every shot, render nothing
    python image-generation/zimage_curate.py render \
        --chapter "Book 1/Chapter 01 - The First Broken Seal" --dry-run

    # 2) render 10 candidates per shot against the PC's ComfyUI
    python image-generation/zimage_curate.py render \
        --chapter "Book 1/Chapter 01 - The First Broken Seal" \
        --comfy-url http://127.0.0.1:8188 --candidates 10

    # 3) upscale the judge's two picks for shot 8 (candidates 4 and 9)
    python image-generation/zimage_curate.py upscale \
        --chapter "Book 1/Chapter 01 - The First Broken Seal" \
        --comfy-url http://127.0.0.1:8188 --shot 8 --picks 4,9

    # 4) after viewing the upscales, set A (hero) and B (alternate)
    python image-generation/zimage_curate.py assign \
        --chapter "Book 1/Chapter 01 - The First Broken Seal" --shot 8 --A 9 --B 4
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
import json
import re
import sys
import uuid
from pathlib import Path

# Reuse generate.py's repo layout, seed-folder resolver, image loader, and the
# ComfyUI HTTP client — so this stays a thin Z-Image-specific layer.
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import generate as G  # noqa: E402  (GENERATED, SEED_ROOT, VALID_EXT, char_folder, load_refs, Comfy, _section)

CANDIDATES_DIRNAME = "_candidates"
DEFAULT_CHECKPOINT = "eventHorizon_zitV30.safetensors"


# ---------------------------------------------------------------------------
# parse image-prompts.zimage.md
# ---------------------------------------------------------------------------
def resolve_zimage_md(chapter_arg: str) -> Path:
    """Accept a path to the .md, or a 'Book 1/Chapter NN - Title' folder spec."""
    p = Path(chapter_arg)
    if p.suffix == ".md" and p.exists():
        return p.resolve()
    cand = G.GENERATED / chapter_arg / "image-prompts.zimage.md"
    if cand.exists():
        return cand.resolve()
    cand2 = Path(chapter_arg) / "image-prompts.zimage.md"
    if cand2.exists():
        return cand2.resolve()
    sys.exit(f"Could not find image-prompts.zimage.md for: {chapter_arg}\n"
             f"  tried: {cand}\n"
             f"  Run the image-prompt-cinematographer-v2 skill on this chapter first.")


def parse_res(header: str, default=(1024, 1536)) -> tuple[int, int]:
    """Pull 'WIDTHxHEIGHT' (x or the × glyph) out of the shot header."""
    m = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", header)
    return (int(m.group(1)), int(m.group(2))) if m else default


def parse_anchors(text: str) -> list[dict]:
    """Each line: '- Name — LoRA `zimg-name` @ ~0.8 · fallback ... `seed images/Name/` @ ~0.6 · lead — *note*'."""
    anchors = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("-"):
            continue
        body = line.lstrip("-").strip()
        # name = everything before the first em/en dash or ' - '
        name = re.split(r"\s[—–-]\s", body, maxsplit=1)[0].strip().strip("*").strip()
        if not name:
            continue
        lora = re.search(r"LoRA\s+`([^`]+)`", body)
        lora_w = re.search(r"LoRA\s+`[^`]+`\s*@\s*~?([0-9.]+)", body)
        ipf = re.search(r"`(seed images/[^`]+)`", body, re.I)
        ip_w = re.search(r"`seed images/[^`]+`\s*@\s*~?([0-9.]+)", body, re.I)
        role = re.search(r"\b(lead|background)\b", body, re.I)
        anchors.append({
            "name": name,
            "lora": lora.group(1).strip() if lora else None,
            "lora_weight": float(lora_w.group(1)) if lora_w else 0.8,
            "ip_folder": ipf.group(1).strip() if ipf else None,
            "ip_weight": float(ip_w.group(1)) if ip_w else 0.6,
            "role": (role.group(1).lower() if role else "background"),
        })
    return anchors


def parse_settings(text: str, default_steps=10, default_cfg=1.0) -> dict:
    """Pull steps / cfg / sampler / scheduler from the '**Z-Image settings:**' footer."""
    steps = re.search(r"(\d+)\s*(?:-|–|to)?\s*(\d+)?\s*steps", text, re.I)
    cfg = re.search(r"CFG\s*([0-9.]+)", text, re.I)
    sampler = re.search(r"sampler\s+([a-z0-9_]+)", text, re.I)
    sched = re.search(r"scheduler\s+([a-z0-9_]+)", text, re.I)
    st = default_steps
    if steps:
        lo = int(steps.group(1))
        hi = int(steps.group(2)) if steps.group(2) else lo
        st = (lo + hi) // 2 if hi else lo
    return {
        "steps": st,
        "cfg": float(cfg.group(1)) if cfg else default_cfg,
        "sampler": sampler.group(1).lower() if sampler else "euler",
        "scheduler": sched.group(1).lower() if sched else "simple",
    }


def parse_shots(md_path: Path) -> list[dict]:
    raw = md_path.read_text(encoding="utf-8")
    parts = re.split(r"(?m)^###\s+Shot\s+", raw)[1:]
    shots = []
    for part in parts:
        header = part.splitlines()[0].strip()
        num = re.match(r"(\d+)", header)
        w, h = parse_res(header)
        label = header
        m = re.split(r"\s[—–]\s", header, maxsplit=1)
        if len(m) > 1:
            label = re.split(r"\s+[·|]\s+", m[1])[0].strip()
        prompt = G._section(part, "**Prompt:**", ["**Character anchors:**", "**Camera", "**Z-Image settings:**"])
        anchor_txt = G._section(part, "**Character anchors:**", ["**Camera", "**Z-Image settings:**", "\n---"])
        settings_txt = G._section(part, "**Z-Image settings:**", ["\n---", "\n### "])
        shots.append({
            "num": int(num.group(1)) if num else len(shots) + 1,
            "label": label,
            "width": w, "height": h,
            "prompt": " ".join(prompt.split()),
            "anchors": parse_anchors(anchor_txt),
            "settings": parse_settings(settings_txt),
        })
    return shots


# ---------------------------------------------------------------------------
# in-code Z-Image graphs
# ---------------------------------------------------------------------------
class GraphBuilder:
    def __init__(self):
        self.g: dict = {}
        self._n = 0

    def add(self, class_type: str, inputs: dict) -> str:
        self._n += 1
        k = str(self._n)
        self.g[k] = {"class_type": class_type, "inputs": inputs}
        return k


def build_zimage_graph(shot: dict, seed: int, uploaded: dict, args) -> dict:
    """Standard Z-Image text→image graph. Identity comes from the prompt text
    (always), optional per-character LoRAs (--use-loras), and an optional Z-Image
    IP-Adapter node (--ip-node) fed the uploaded seed images."""
    b = GraphBuilder()
    st = shot["settings"]
    split = bool(getattr(args, "unet", ""))
    if split:
        # Z-Image as a SPLIT diffusion model (UNETLoader + CLIPLoader + VAELoader +
        # TextEncodeZImageOmni) — a ComfyUI Z-Image install with no all-in-one
        # checkpoint. Verified defaults: z_image_bf16 + qwen_3_4b (type qwen_image)
        # + ae.safetensors + ModelSamplingAuraFlow(shift). image1..3 of the Omni
        # encoder are where single/array seed references attach later.
        un = b.add("UNETLoader", {"unet_name": args.unet, "weight_dtype": getattr(args, "unet_dtype", "default")})
        cl = b.add("CLIPLoader", {"clip_name": args.clip, "type": args.clip_type})
        vl = b.add("VAELoader", {"vae_name": args.vae})
        model, clip, vae = [un, 0], [cl, 0], [vl, 0]
    else:
        ckpt = b.add("CheckpointLoaderSimple", {"ckpt_name": args.checkpoint})
        model, clip, vae = [ckpt, 0], [ckpt, 1], [ckpt, 2]

    if args.use_loras:
        for a in shot["anchors"]:
            if not a.get("lora"):
                continue
            ll = b.add("LoraLoader", {
                "model": model, "clip": clip,
                "lora_name": a["lora"] if a["lora"].endswith(".safetensors") else a["lora"] + ".safetensors",
                "strength_model": a["lora_weight"], "strength_clip": a["lora_weight"],
            })
            model, clip = [ll, 0], [ll, 1]

    # Optional Z-Image IP-Adapter reference node (class name varies by install, so
    # it is configurable and OFF by default). Feeds the uploaded seed batch in.
    if args.ip_node and uploaded:
        for a in shot["anchors"]:
            names = uploaded.get(a["name"], [])
            if not names:
                continue
            batch = None
            for n in names:
                li = b.add("LoadImage", {"image": n})
                batch = [li, 0] if batch is None else [b.add("ImageBatch", {"image1": batch, "image2": [li, 0]}), 0]
            ip = b.add(args.ip_node, {"model": model, "image": batch, "weight": a["ip_weight"]})
            model = [ip, 0]

    if split and getattr(args, "shift", 0) and float(args.shift) > 0:
        msa = b.add("ModelSamplingAuraFlow", {"model": model, "shift": float(args.shift)})
        model = [msa, 0]

    if split:
        pos = b.add("TextEncodeZImageOmni", {"clip": clip, "prompt": shot["prompt"], "auto_resize_images": True})
        neg = b.add("TextEncodeZImageOmni", {"clip": clip, "prompt": "", "auto_resize_images": True})
        latent_class = "EmptySD3LatentImage"
    else:
        pos = b.add("CLIPTextEncode", {"text": shot["prompt"], "clip": clip})
        neg = b.add("CLIPTextEncode", {"text": "", "clip": clip})  # CFG 1 ignores it; KSampler still needs the input
        latent_class = args.latent_class
    latent = b.add(latent_class,
                   {"width": shot["width"], "height": shot["height"], "batch_size": args.batch_size})
    ks = b.add("KSampler", {
        "model": model, "positive": [pos, 0], "negative": [neg, 0], "latent_image": [latent, 0],
        "seed": seed, "steps": st["steps"], "cfg": st["cfg"],
        "sampler_name": st["sampler"], "scheduler": st["scheduler"], "denoise": 1.0,
    })
    dec = b.add("VAEDecode", {"samples": [ks, 0], "vae": vae})
    b.add("SaveImage", {"images": [dec, 0], "filename_prefix": f"zcand_shot{shot['num']:02d}"})
    return b.g


def build_upscale_graph(image_name: str, shot: dict, seed: int, args) -> dict:
    """Upscale one already-rendered image. Model upscale by default; optional
    low-denoise Z-Image refine pass (--refine) for extra detail."""
    b = GraphBuilder()
    li = b.add("LoadImage", {"image": image_name})
    img = [li, 0]
    if args.upscale_model.lower() != "none":
        um = b.add("UpscaleModelLoader", {"model_name": args.upscale_model})
        img = [b.add("ImageUpscaleWithModel", {"upscale_model": [um, 0], "image": img}), 0]
    else:
        img = [b.add("ImageScaleBy",
                     {"image": img, "upscale_method": "lanczos", "scale_by": float(args.upscale_factor)}), 0]
    if args.refine:
        ckpt = b.add("CheckpointLoaderSimple", {"ckpt_name": args.checkpoint})
        pos = b.add("CLIPTextEncode", {"text": shot["prompt"], "clip": [ckpt, 1]})
        neg = b.add("CLIPTextEncode", {"text": "", "clip": [ckpt, 1]})
        enc = b.add("VAEEncode", {"pixels": img, "vae": [ckpt, 2]})
        ks = b.add("KSampler", {
            "model": [ckpt, 0], "positive": [pos, 0], "negative": [neg, 0], "latent_image": [enc, 0],
            "seed": seed, "steps": shot["settings"]["steps"], "cfg": shot["settings"]["cfg"],
            "sampler_name": shot["settings"]["sampler"], "scheduler": shot["settings"]["scheduler"],
            "denoise": args.refine_denoise,
        })
        img = [b.add("VAEDecode", {"samples": [ks, 0], "vae": [ckpt, 2]}), 0]
    b.add("SaveImage", {"images": img, "filename_prefix": f"zup_shot{shot['num']:02d}"})
    return b.g


# ---------------------------------------------------------------------------
# exported-workflow templating (your tuned v2 ComfyUI "Save (API Format)" JSON)
# ---------------------------------------------------------------------------
def _find_nodes(wf: dict, class_substr: str) -> list[str]:
    return [k for k, v in wf.items()
            if class_substr.lower() in str(v.get("class_type", "")).lower()]


def template_gen_workflow(wf: dict, shot: dict, seed: int, args) -> dict:
    """Patch prompt / seed / size / (optional) checkpoint into an exported gen graph."""
    wf = json.loads(json.dumps(wf))  # deep copy
    samplers = _find_nodes(wf, "KSampler") or _find_nodes(wf, "Sampler")
    for sk in samplers:
        ins = wf[sk]["inputs"]
        if "seed" in ins:
            ins["seed"] = seed
        elif "noise_seed" in ins:
            ins["noise_seed"] = seed
        # positive conditioning -> text encode node -> set the prompt
        pos = ins.get("positive")
        if isinstance(pos, list) and pos and pos[0] in wf and "text" in wf[pos[0]].get("inputs", {}):
            wf[pos[0]]["inputs"]["text"] = shot["prompt"]
    for lk in _find_nodes(wf, "EmptyLatent") + _find_nodes(wf, "EmptySD3") + _find_nodes(wf, "EmptyImage"):
        ins = wf[lk]["inputs"]
        if "width" in ins:
            ins["width"] = shot["width"]
        if "height" in ins:
            ins["height"] = shot["height"]
        if "batch_size" in ins:
            ins["batch_size"] = args.batch_size
    if args.override_checkpoint:
        for ck in _find_nodes(wf, "CheckpointLoader") + _find_nodes(wf, "UNETLoader"):
            ins = wf[ck]["inputs"]
            for key in ("ckpt_name", "unet_name"):
                if key in ins:
                    ins[key] = args.checkpoint
    return wf


def template_upscale_workflow(wf: dict, image_name: str) -> dict:
    """Patch the input image into an exported upscale graph (leaves the rest intact)."""
    wf = json.loads(json.dumps(wf))
    loads = _find_nodes(wf, "LoadImage")
    if not loads:
        sys.exit("--upscale-workflow has no LoadImage node to feed the candidate into.")
    wf[loads[0]]["inputs"]["image"] = image_name
    return wf


# ---------------------------------------------------------------------------
# candidates.json provenance ledger (chapter-level)
# ---------------------------------------------------------------------------
def cand_root(md: Path) -> Path:
    return md.parent / CANDIDATES_DIRNAME


def _safe_relpath(p: Path) -> str:
    """Path relative to the content root for display, or the absolute path when the
    file lives outside it — per-scene prompt files live under 'Nvidia Flux Prompt/',
    not under the 'Generated Images' content root, so relative_to() would raise."""
    try:
        return str(p.relative_to(G.GENERATED))
    except ValueError:
        return str(p)


def load_seed_json(prompt_file: Path, override: str = "") -> dict:
    """Decoupled seed map {Character: seed_filename | None}, read from --seed-json or
    the sibling 'seed-images.json' next to the per-scene prompt file. The seed art
    itself is resolved under SEED_ROOT at upload time, so the prompt prose stays free
    of seed filenames. Returns {} when there is no JSON (legacy .zimage.md flow)."""
    path = Path(override).expanduser() if override else (prompt_file.parent / "seed-images.json")
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001 — a malformed JSON shouldn't abort a render
        print(f"  ! could not read {path.name}: {e}")
        return {}
    return data.get("seed_images", {}) or {}


def _load_single(path: Path, size: int):
    """Center-crop + square-resize one seed file -> [(stem, png_bytes)] (mirrors
    generate.load_refs's per-image prep, for the single-file decoupled seed model)."""
    from PIL import Image
    import io
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    l = (im.width - s) // 2
    t = (im.height - s) // 2
    im = im.crop((l, t, l + s, t + s)).resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return [(path.stem, buf.getvalue())]


def load_seed_ref(seed_ref: str, size: int):
    """Load one seed reference under SEED_ROOT — a single file (the decoupled JSON
    model) or a folder (the legacy 'seed images/<Char>/' anchor)."""
    p = (G.SEED_ROOT / seed_ref).resolve()
    if p.is_dir():
        return G.load_refs(p, size)
    if p.is_file():
        return _load_single(p, size)
    print(f"  ! seed not found under {G.SEED_ROOT}: {seed_ref}")
    return []


def load_ledger(md: Path) -> dict:
    f = cand_root(md) / "candidates.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"chapter": _safe_relpath(md.parent), "shots": {}}


def save_ledger(md: Path, led: dict) -> None:
    root = cand_root(md)
    root.mkdir(parents=True, exist_ok=True)
    (root / "candidates.json").write_text(json.dumps(led, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# contact sheet
# ---------------------------------------------------------------------------
def build_contact_sheet(shot_dir: Path, cands: list[dict], cols: int = 5, cell: int = 360) -> Path:
    from PIL import Image, ImageDraw
    imgs = [(c, shot_dir / c["file"]) for c in cands if (shot_dir / c["file"]).exists()]
    if not imgs:
        return shot_dir / "_contact.png"
    rows = (len(imgs) + cols - 1) // cols
    pad, label_h = 8, 22
    sheet = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + label_h + pad) + pad), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for i, (c, path) in enumerate(imgs):
        r, col = divmod(i, cols)
        x = pad + col * (cell + pad)
        y = pad + r * (cell + label_h + pad)
        im = Image.open(path).convert("RGB")
        im.thumbnail((cell, cell), Image.LANCZOS)
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        draw.text((x + 4, y + cell + 4), f"cand_{c['index']:02d}  seed {c['seed']}", fill=(220, 220, 230))
    out = shot_dir / "_contact.png"
    sheet.save(out)
    return out


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------
def queue_and_collect(comfy, graph: dict) -> list[bytes]:
    pid = comfy.queue(graph)
    hist = comfy.wait(pid)
    out = []
    for node_out in hist.get("outputs", {}).values():
        for img in node_out.get("images", []):
            out.append(comfy.fetch(img["filename"], img.get("subfolder", ""), img.get("type", "output")))
    return out


def upload_seeds(comfy, anchors: list[dict], ref_size: int, seed_json: dict | None = None) -> dict:
    """Upload each character's seed image(s); return {name: [comfy_image_names]}.

    Seed source, in order: the decoupled seed-images.json (a single file per
    character, the new model) overrides the anchor's `seed images/<Char>/` folder
    (legacy). A character mapped to null in the JSON is skipped — its identity is
    carried by the prompt prose alone."""
    seed_json = seed_json or {}
    uploaded: dict[str, list[str]] = {}
    for a in anchors:
        name = a["name"]
        if name in seed_json:
            ref = seed_json[name]
            if not ref:                       # explicit null -> identity from prose only
                continue
            imgs = load_seed_ref(ref, ref_size)               # single file under SEED_ROOT
        elif a.get("ip_folder"):
            imgs = G.load_refs(G.char_folder(a["ip_folder"]), ref_size)  # legacy folder anchor
        else:
            continue
        names = [comfy.upload(f"zseed_{name}_{stem}_{uuid.uuid4().hex[:6]}.png", data)
                 for stem, data in imgs]
        uploaded[name] = names
        print(f"    seeds: {name:10s} {len(names)} image(s)")
    return uploaded


def cmd_render(args) -> None:
    md = resolve_zimage_md(args.chapter)
    shots = parse_shots(md)
    if args.only:
        shots = [s for s in shots if s["num"] == args.only]
    print(f"Loaded {len(shots)} shot(s) from {md}")
    gen_wf = json.loads(Path(args.gen_workflow).read_text(encoding="utf-8")) if args.gen_workflow else None

    comfy = None if args.dry_run else G.Comfy(args.comfy_url)
    led = load_ledger(md)
    seed_json = load_seed_json(md, getattr(args, "seed_json", ""))
    if seed_json:
        print(f"  seed-images.json: {', '.join(f'{k}={v}' for k, v in seed_json.items())}")
    import random

    for shot in shots:
        key = f"{shot['num']:02d}"
        shot_dir = cand_root(md) / f"shot{key}"
        shot_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Shot {key} :: {shot['label']}  ({shot['width']}x{shot['height']}) "
              f"· {len(shot['anchors'])} char(s) · {shot['settings']} ===")

        uploaded = {}
        if args.ip_node and not args.dry_run:
            uploaded = upload_seeds(comfy, shot["anchors"], args.ref_size, seed_json)

        cands: list[dict] = []
        idx = 0
        while idx < args.candidates:
            n = min(args.batch_size, args.candidates - idx)
            seed = args.seed if args.seed >= 0 else random.randint(0, 2**32 - 1)
            local = argparse.Namespace(**{**vars(args), "batch_size": n})
            graph = (template_gen_workflow(gen_wf, shot, seed, local) if gen_wf
                     else build_zimage_graph(shot, seed, uploaded, local))
            if args.dry_run:
                (shot_dir / f"api_cand_{idx+1:02d}.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
                for _ in range(n):
                    idx += 1
                    cands.append({"index": idx, "file": f"cand_{idx:02d}.png", "seed": seed})
                continue
            blobs = queue_and_collect(comfy, graph)
            if not blobs:
                print("  ! no image returned — check ComfyUI logs (missing model / wrong latent class / custom node?)")
                break
            for blob in blobs:
                idx += 1
                fn = f"cand_{idx:02d}.png"
                (shot_dir / fn).write_bytes(blob)
                cands.append({"index": idx, "file": fn, "seed": seed})
                print(f"  saved {fn}  (seed {seed})")

        led["shots"][key] = {
            "label": shot["label"], "width": shot["width"], "height": shot["height"],
            "prompt": shot["prompt"], "settings": shot["settings"],
            "candidates": cands, "upscales": [], "final": None,
        }
        save_ledger(md, led)
        if not args.dry_run and cands:
            sheet = build_contact_sheet(shot_dir, cands)
            print(f"  contact sheet -> {_safe_relpath(sheet)}")

    print(f"\nDone. Candidates under {_safe_relpath(cand_root(md))}/")
    if args.dry_run:
        print("(dry-run: wrote api_cand_*.json graphs, generated nothing)")


def cmd_upscale(args) -> None:
    md = resolve_zimage_md(args.chapter)
    shots = {s["num"]: s for s in parse_shots(md)}
    shot = shots.get(args.shot)
    if not shot:
        sys.exit(f"Shot {args.shot} not found in {md.name}")
    key = f"{args.shot:02d}"
    shot_dir = cand_root(md) / f"shot{key}"
    led = load_ledger(md)
    rec = led["shots"].setdefault(key, {"label": shot["label"], "candidates": [], "upscales": [], "final": None})
    up_wf = json.loads(Path(args.upscale_workflow).read_text(encoding="utf-8")) if args.upscale_workflow else None
    picks = [int(p) for p in str(args.picks).replace(" ", "").split(",") if p]

    comfy = None if args.dry_run else G.Comfy(args.comfy_url)
    import random
    for p in picks:
        out_name = f"up_c{p:02d}.png"
        if args.dry_run:
            graph = (template_upscale_workflow(up_wf, "PLACEHOLDER.png") if up_wf
                     else build_upscale_graph("PLACEHOLDER.png", shot, 0, args))
            (shot_dir / f"api_{out_name}.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
            print(f"  [dry-run] wrote api_{out_name}.json")
            continue
        src = shot_dir / f"cand_{p:02d}.png"
        if not src.exists():
            print(f"  ! cand_{p:02d}.png missing in {shot_dir.name} — skipping")
            continue
        uploaded = comfy.upload(f"zpick_{key}_{p}_{uuid.uuid4().hex[:6]}.png", src.read_bytes())
        seed = random.randint(0, 2**32 - 1)
        graph = (template_upscale_workflow(up_wf, uploaded) if up_wf
                 else build_upscale_graph(uploaded, shot, seed, args))
        blobs = queue_and_collect(comfy, graph)
        if not blobs:
            print(f"  ! upscale returned nothing for cand_{p:02d} (missing upscale model '{args.upscale_model}'?)")
            continue
        (shot_dir / out_name).write_bytes(blobs[0])
        rec.setdefault("upscales", [])
        rec["upscales"] = [u for u in rec["upscales"] if u.get("from") != p] + [
            {"from": p, "file": out_name,
             "method": ("workflow:" + Path(args.upscale_workflow).name) if up_wf
             else (args.upscale_model + (" +refine" if args.refine else ""))}]
        print(f"  upscaled cand_{p:02d} -> {out_name}")
    save_ledger(md, led)
    print(f"\nReview the upscales in {_safe_relpath(shot_dir)}/ , then run `assign`.")


def cmd_assign(args) -> None:
    import shutil
    md = resolve_zimage_md(args.chapter)
    key = f"{args.shot:02d}"
    shot_dir = cand_root(md) / f"shot{key}"
    led = load_ledger(md)
    rec = led["shots"].get(key)
    if not rec:
        sys.exit(f"No ledger entry for shot {key}; run render/upscale first.")
    final = {}
    for slot, pick in (("A", args.A), ("B", args.B)):
        if pick is None:
            continue
        up = shot_dir / f"up_c{pick:02d}.png"
        src = up if up.exists() else (shot_dir / f"cand_{pick:02d}.png")
        if not src.exists():
            sys.exit(f"Neither up_c{pick:02d}.png nor cand_{pick:02d}.png exists in {shot_dir}")
        dest = md.parent / f"shot{key}_{slot}.png"
        shutil.copyfile(src, dest)
        final[slot] = {"from": pick, "source": src.name, "file": dest.name}
        print(f"  {slot} = cand_{pick:02d}  ->  {dest.name}  (from {src.name})")
    rec["final"] = final
    save_ledger(md, led)
    print("Recorded in candidates.json. Write the rationale to selection.md (the skill does this).")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--chapter", required=True,
                       help="'Book 1/Chapter NN - Title', a path to image-prompts.zimage.md, "
                            "or a path to a single per-scene .md file (one '### Shot' block) for "
                            "targeted re-rendering")
        p.add_argument("--content-root", default=None,
                       help="root of the 'Generated Images' tree (default: bundled samples/; "
                            "or set IMG_CONTENT_ROOT). Point at your manuscript for a real run.")
        p.add_argument("--comfy-url", default="http://127.0.0.1:8188")
        p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
        p.add_argument("--dry-run", action="store_true", help="build + dump graphs; generate nothing")

    r = sub.add_parser("render", help="render N candidates per shot + a contact sheet")
    common(r)
    r.add_argument("--candidates", type=int, default=10, help="candidates per shot (default 10)")
    r.add_argument("--batch-size", type=int, default=1,
                   help="images per ComfyUI queue (default 1 = one seed per candidate, fully reproducible; "
                        "raise for speed if VRAM allows, at the cost of per-candidate seed provenance)")
    r.add_argument("--only", type=int, default=0, help="render only this shot number")
    r.add_argument("--seed", type=int, default=-1, help="-1 = random per batch (use a fixed value to reproduce)")
    r.add_argument("--latent-class", default="EmptyLatentImage",
                   help="EmptyLatentImage (default) or EmptySD3LatentImage if the Z-Image VAE needs 16-ch latents")
    r.add_argument("--use-loras", action="store_true",
                   help="load per-character zimg-<char> LoRAs named in the anchors")
    r.add_argument("--ip-node", default="",
                   help="class name of a Z-Image IP-Adapter node to feed seed images into (install-specific; off by default)")
    r.add_argument("--seed-json", default="",
                   help="decoupled character->seed-file map (default: the 'seed-images.json' "
                        "sibling of the prompt file). Overrides legacy anchor seed folders.")
    # --- split Z-Image path (UNETLoader + CLIPLoader + TextEncodeZImageOmni) ---
    r.add_argument("--unet", default="",
                   help="render Z-Image as a SPLIT diffusion model via UNETLoader (e.g. "
                        "z_image_bf16.safetensors). Set this when ComfyUI has no all-in-one "
                        "checkpoint; switches to CLIPLoader + TextEncodeZImageOmni + VAELoader.")
    r.add_argument("--unet-dtype", default="default", help="UNETLoader weight_dtype for --unet")
    r.add_argument("--clip", default="qwen_3_4b_fp8_mixed.safetensors",
                   help="CLIPLoader clip_name for the --unet split path")
    r.add_argument("--clip-type", default="qwen_image",
                   help="CLIPLoader type for the --unet split path")
    r.add_argument("--vae", default="ae.safetensors",
                   help="VAELoader vae_name for the --unet split path")
    r.add_argument("--shift", type=float, default=1.73,
                   help="ModelSamplingAuraFlow shift for the --unet split path (0 to skip)")
    r.add_argument("--ref-size", type=int, default=512, help="square size seed images are resized to before upload")
    r.add_argument("--gen-workflow", default="",
                   help="exported ComfyUI API-format JSON to template instead of the in-code graph")
    r.add_argument("--override-checkpoint", action="store_true",
                   help="when templating --gen-workflow, also overwrite its checkpoint with --checkpoint")
    r.set_defaults(func=cmd_render)

    u = sub.add_parser("upscale", help="upscale chosen candidate(s) of one shot")
    common(u)
    u.add_argument("--shot", type=int, required=True)
    u.add_argument("--picks", required=True, help="candidate indices to upscale, e.g. '4,9'")
    u.add_argument("--upscale-model", default="4x-UltraSharp.pth",
                   help="upscale model in models/upscale_models/ , or 'none' for lanczos resample")
    u.add_argument("--upscale-factor", type=float, default=2.0, help="scale for the 'none' lanczos path")
    u.add_argument("--refine", action="store_true",
                   help="add a low-denoise Z-Image second pass after the model upscale")
    u.add_argument("--refine-denoise", type=float, default=0.30)
    u.add_argument("--upscale-workflow", default="",
                   help="exported ComfyUI API-format upscale JSON to template instead of the in-code graph")
    u.set_defaults(func=cmd_upscale)

    a = sub.add_parser("assign", help="copy chosen upscales to shotNN_A.png / shotNN_B.png")
    a.add_argument("--chapter", required=True)
    a.add_argument("--content-root", default=None,
                   help="root of the 'Generated Images' tree (default: bundled samples/; "
                        "or set IMG_CONTENT_ROOT)")
    a.add_argument("--shot", type=int, required=True)
    a.add_argument("--A", type=int, default=None, help="candidate index for the hero image (A)")
    a.add_argument("--B", type=int, default=None, help="candidate index for the alternate image (B)")
    a.set_defaults(func=cmd_assign)

    args = ap.parse_args()
    # Point generate.py's GENERATED / SEED_ROOT at the chosen content root
    # (defaults to the bundled samples/ tree, so this runs out of the box).
    G.set_roots(G.resolve_content_root(getattr(args, "content_root", None)))
    args.func(args)


if __name__ == "__main__":
    main()
