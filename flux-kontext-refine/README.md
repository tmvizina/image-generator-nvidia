# flux-kontext-refine-pc

One-pass **FLUX.1 Kontext** "make it photoreal, keep the subject" for the NVIDIA /
3080 Ti box. You never build a ComfyUI workflow by hand — the full graph ships
here, and a driver uploads your image, patches the graph, queues it, and saves
the result. **Just point it at an image.**

This flow lives under `flux-kontext-refine/` inside the **image-generator-nvidia** repo:
```
workflows/flux_kontext_refine.api.json   the full Kontext graph (shipped)
flux_kontext_refine.py                    driver — "just set the target image"
preflight.py                              checks your ComfyUI has the nodes+models
fetch_models.py                           downloads the 4 model files (no HF token)
```

## Claude Code skills (run it by asking)
The skills live at the repo level (`../skills/`, mirrored to `../tools/`):
- **flux-kontext-setup** — "set up flux kontext" → installs the GGUF node, downloads models, runs preflight.
- **flux-kontext-refine** — give it an image/folder path → invokes `flux_kontext_refine.py` and reports outputs.

Install on the PC (copy the whole `tools/` mirror to your skills dir):
```
cp -r ../tools/flux-kontext-setup ../tools/flux-kontext-refine  ~/.claude/skills/
# then merge the entries from ../skills/skill-rules.json into ~/.claude/skills/skill-rules.json
```
The skills auto-locate the scripts via `$IMAGE_GEN_NVIDIA_REPO/flux-kontext-refine`, relative to
the skill, a search, or by asking — set `IMAGE_GEN_NVIDIA_REPO` to the repo root on the PC to skip discovery.

## What it does
FLUX.1 Kontext is an *instruction image editor*: it takes your existing
generation as a reference and re-renders it photorealistically while holding the
subject, pose, identity, and composition. The shipped graph is the canonical
ComfyUI Kontext pipeline:

```
LoadImage -> FluxKontextImageScale -> VAEEncode ─┬─> ReferenceLatent -> FluxGuidance ─┐
CLIPTextEncode ("make photoreal, preserve subject") ─┘                                │
UnetLoaderGGUF (Kontext) ─────────────────────────────────────────> KSampler <───────┘
                                                       ConditioningZeroOut (neg) ──────┘
KSampler -> VAEDecode -> SaveImage
```

## Setup from zero (one time)
**1. ComfyUI** (Windows, NVIDIA). Install the desktop/portable build and launch
it once so `ComfyUI/models/` exists. Keep it updated — the graph uses the native
`FluxKontextImageScale` / `ReferenceLatent` nodes that only exist on recent builds.

**2. ComfyUI-GGUF custom node** (lets a 12 GB card run the 12B model):
```
cd ComfyUI/custom_nodes
git clone https://github.com/city96/ComfyUI-GGUF
pip install --break-system-packages gguf
```
Restart ComfyUI.

**3. Models** — one command (all public repos, no token, no license gate):
```
pip install --break-system-packages huggingface_hub requests
python fetch_models.py --comfy-root "C:/path/to/ComfyUI"      # default quant Q5_K_M
```
This lands:
| file | folder | source |
|---|---|---|
| `flux1-kontext-dev-Q5_K_M.gguf` | `models/diffusion_models/` | QuantStack/FLUX.1-Kontext-dev-GGUF |
| `t5xxl_fp8_e4m3fn_scaled.safetensors` | `models/text_encoders/` | comfyanonymous/flux_text_encoders |
| `clip_l.safetensors` | `models/text_encoders/` | comfyanonymous/flux_text_encoders |
| `ae.safetensors` | `models/vae/` | Comfy-Org/Lumina_Image_2.0_Repackaged |

**12 GB quant guide:** `Q5_K_M` (~8.4 GB) is the recommended default. `Q6_K`
(~9.9 GB) for max quality but tight; `Q4_K_S` (~6.8 GB) for the most headroom /
speed. Pass `--quant` to `fetch_models.py` and `--unet flux1-kontext-dev-<quant>.gguf`
to the other scripts if you change it.

**4. Verify** (with ComfyUI running):
```
python preflight.py
```
Green ✓ across the board = ready. Any ✗ tells you exactly what's missing and where it goes.

## Run it
```
# one image -> writes myart_photoreal.png next to it
python flux_kontext_refine.py myart.png

# a whole folder -> ./starts_photoreal/  (batch, resumable)
python flux_kontext_refine.py ./starts -o ./photoreal

# custom instruction / stronger edit
python flux_kontext_refine.py myart.png \
    --prompt "Make this a photorealistic studio portrait, keep the exact face and outfit" \
    --guidance 3.0 --steps 24

# remote / tunneled ComfyUI
python flux_kontext_refine.py myart.png --comfy-url http://127.0.0.1:8188

# see the exact graph without running anything
python flux_kontext_refine.py myart.png --dry-run
```

## Knobs
- `--prompt` — the edit instruction. Default = "convert to photoreal, preserve
  subject/pose/identity/composition." Be explicit about what to keep.
- `--guidance` (default **2.5**) — Kontext edit strength. 2.0 = gentler/closer to
  source, 3.0–3.5 = pushes the photoreal harder (risks drifting identity).
- `--steps` (default **20**), `--seed` (0 = vary per image).
- `--denoise` (default **1.0**) — Kontext carries the image via conditioning, so
  1.0 is correct; lowering it is rarely needed.

## Notes
- **First run is slow** — the 12B model loads + the T5 encoder swaps in. On 12 GB,
  ComfyUI streams/offloads layers; subsequent images are faster.
- **OOM?** drop to `--quant Q4_K_S` (re-fetch) and pass `--unet flux1-kontext-dev-Q4_K_S.gguf`.
- **Identity drifting** on a particular image? lower `--guidance` to 2.0 and/or
  spell out in `--prompt` exactly what must stay ("keep the exact face, hair, and armor").
- Outputs land at Kontext's nearest supported resolution (≈1 MP, aspect
  preserved) — `FluxKontextImageScale` decides it; you don't set width/height.
- Want the optional **Z-Image img2img pre-pass** chained in front of this later?
  Say so and I'll add the stage-1 graph + a `--prepass` flag (run all Z-Image
  passes first, then all Kontext passes — they can't both stay resident in 12 GB).
