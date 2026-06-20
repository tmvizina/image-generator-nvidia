# ComfyUI + Z-Image setup for the render-curator

Everything the `zimage_curate.py` driver needs on the GPU side, and how to reach it
from this Mac. The driver is the Z-Image sibling of `generate.py`; same native,
no-Docker spirit as `cloud_gpu_audit`.

## Contents
- [Where things run](#where-things-run)
- [Stand up ComfyUI with the Z-Image checkpoint](#stand-up-comfyui-with-the-z-image-checkpoint)
- [Reaching the PC from the Mac](#reaching-the-pc-from-the-mac)
- [Driver dependencies](#driver-dependencies)
- [In-code graph vs. your exported v2 workflow](#in-code-graph-vs-your-exported-v2-workflow)
- [The latent-class gotcha](#the-latent-class-gotcha)
- [Character consistency: text, LoRA, IP-Adapter](#character-consistency-text-lora-ip-adapter)
- [Outputs and the provenance ledger](#outputs-and-the-provenance-ledger)

## Where things run

The **eventHorizon_zitV30** checkpoint and the GPU work live on the author's **RTX
3080 Ti PC**. The Mac runs only the driver (parsing, queueing, saving, the contact
sheet) and Claude's judging. So: start ComfyUI on the PC, then point `--comfy-url`
at it. The repo (prompts, driver, outputs) is shared; only pixels are remote.

## Stand up ComfyUI with the Z-Image checkpoint

On the PC (or any box with the card):

```bash
git clone https://github.com/comfyanonymous/ComfyUI && cd ComfyUI
pip install -r requirements.txt
python main.py --listen 0.0.0.0 --port 8188     # --listen so the Mac can reach it
```

Models go under `ComfyUI/models/`:

| File | Folder | Notes |
|---|---|---|
| `eventHorizon_zitV30.safetensors` | `models/checkpoints/` | the Z-Image Turbo merge; this is `--checkpoint` (the driver's default) |
| an upscale model, e.g. `4x-UltraSharp.pth` | `models/upscale_models/` | used by `upscale`; set with `--upscale-model`, or `none` for a lanczos resample |
| *(optional)* `zimg-<char>.safetensors` LoRAs | `models/loras/` | per-character identity; enable with `--use-loras` |

Forge-Neo works too — but the driver speaks the **ComfyUI HTTP API** (`/prompt`,
`/history`, `/upload/image`, `/view`), so use ComfyUI (or a Forge build that exposes
that API) for the automated loop.

## Reaching the PC from the Mac

- **Same LAN:** `--comfy-url http://<PC-LAN-IP>:8188` (started with `--listen`).
- **SSH tunnel:** `ssh -N -L 8188:127.0.0.1:8188 user@<PC>` then
  `--comfy-url http://127.0.0.1:8188` (the driver's default).

Always confirm the URL with the user; never invent one or silently fall back to
local generation (the Mac can't run the checkpoint).

## Driver dependencies

```bash
pip install --break-system-packages requests pillow
```

`requests` for the ComfyUI API, `pillow` for seed resizing and the contact sheet.
The driver imports `generate.py` for the repo layout, the seed-folder resolver, the
image loader, and the ComfyUI client — keep both files in `image-generation/`.

## In-code graph vs. your exported v2 workflow

**Default (in-code):** the driver builds a standard Z-Image graph —
`CheckpointLoaderSimple → CLIPTextEncode ×2 → EmptyLatentImage → KSampler
(CFG 1, 8–12 steps, euler/simple) → VAEDecode → SaveImage`. Upscale:
`LoadImage → UpscaleModelLoader → ImageUpscaleWithModel → SaveImage` (+ an optional
low-denoise `--refine` pass). Works with no external file.

**Exact-match (your tuned v2 workflow):** in ComfyUI, build/open your eventHorizon
workflow, enable **Settings → Enable Dev mode Options**, then **Save (API Format)**
to get an `*.api.json`. Drop it in `image-generation/workflows/` and pass it:

```bash
# generation
python3 image-generation/zimage_curate.py render --chapter "…" \
    --comfy-url … --candidates 10 --gen-workflow image-generation/workflows/zimage_v2.api.json

# upscale
python3 image-generation/zimage_curate.py upscale --chapter "…" --shot 8 --picks 4,9 \
    --comfy-url … --upscale-workflow image-generation/workflows/zimage_v2_upscale.api.json
```

The driver **templates** your graph: for gen it patches the **positive prompt text**
(the node feeding `KSampler.positive`), the **seed**, and the **width/height/
batch_size** (on `EmptyLatent*` / `EmptySD3*`), and — only with `--override-checkpoint`
— the checkpoint. For upscale it patches the **input image** (the `LoadImage` node)
and leaves the rest of your tuned graph intact. Everything else (your sampler
settings, upscale model, tiling, refine passes) stays exactly as you saved it. Dump
what will be sent with `--dry-run` (writes `api_*.json` next to the candidates).

## The latent-class gotcha

The in-code graph uses `EmptyLatentImage` (4-channel SD-style latent). If
eventHorizon_zitV30 needs a different latent (some DiT-lineage models want
16-channel), a render returns nothing / errors on channels. Two fixes:

- `--latent-class EmptySD3LatentImage` (or whatever your install uses), or
- just use `--gen-workflow` with your exported graph, which already has the correct
  latent node wired.

Confirm the right latent for the checkpoint once on the PC; then it's set.

## Character consistency: text, LoRA, IP-Adapter

Z-Image is **not** SDXL — the `generate.py` IP-Adapter path does not apply. Three
levers (see the cinematographer-v2's `zimage-consistency.md`):

1. **Text** (always on) — the prompt already weaves each character's canonical look;
   at CFG 1 this carries a lot of the identity.
2. **LoRA** (`--use-loras`) — loads each anchor's `zimg-<char>` LoRA from
   `models/loras/`. Strongest lock; the seed folders are the training data (train
   with ai-toolkit or an in-ComfyUI Z-Image trainer). This is the book-grade path.
3. **Z-Image IP-Adapter node** (`--ip-node <ClassName>`) — looser, zero-training;
   the driver uploads the seed images and feeds them to the node you name. Off by
   default because the node's class name is install-specific.

Whatever the generation backend, **Claude still judges identity against the seed
images** — that yardstick never depends on the GPU path.

## Outputs and the provenance ledger

Per chapter, under the chapter folder:

```
_candidates/
  candidates.json          ← ledger: every candidate's seed, the upscales, final A/B
  shot01/
    cand_01.png … cand_10.png
    _contact.png           ← labelled grid for triage
    up_c04.png  up_c09.png ← the upscaled picks
shot01_A.png               ← hero  (next to image-prompts.zimage.md)
shot01_B.png               ← alternate
selection.md               ← Claude's per-shot rationale
```

`_candidates/` is kept on purpose: the picks are auditable and re-pickable. To change
a choice, re-run `assign` with different indices; to redo a shot, re-run `render`.
