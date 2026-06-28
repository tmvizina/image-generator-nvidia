# lora-train

Train per-character **Z-Image identity LoRAs** on the RTX 3080 Ti via Ostris
**ai-toolkit**. This is the *book-grade consistency* path the render/curate flow
already expects: `zimage_curate.py --use-loras` loads `zimg-<char>.safetensors`
from ComfyUI's `models/loras/`, and this flow is what produces that file.

The **same `seed images/<Char>/` folders** that serve as the visual judge's
identity yardstick are the training data — no new art. The seed folder is copied
into a job staging dir and **never modified**; it stays a clean yardstick.

```
lora-train/
  train_zimage_lora.py     driver — seed folder -> staged dataset -> patched config -> train -> install
  preflight.py             offline check: ai-toolkit + deps + CUDA/VRAM + seed data + install target
  fetch_models.py          (optional) warm the HF cache for the Z-Image base
  configs/
    zimage_lora.yaml.tmpl  FALLBACK ai-toolkit config (the driver prefers ai-toolkit's shipped z-image example)
```

## Why ai-toolkit + the de-distill adapter

Z-Image Turbo is a *distilled* few-step model. ai-toolkit trains it through a
**de-distill training adapter**: the model is temporarily de-distilled during the
forward pass so the LoRA's gradients land on a model that behaves normally, then
the adapter is dropped at inference. The arch + adapter wiring lives in
ai-toolkit's own shipped z-image example config — which is why the driver
**prefers that file as the base** and only patches the run-specific fields and the
12 GB VRAM knobs on top. The bundled `configs/zimage_lora.yaml.tmpl` is the
fallback when no shipped example is found.

## 12 GB (3080 Ti) settings — the defaults

| knob | default | why |
|---|---|---|
| `resolution` | `512,768` | keep ≤ 768; 1024 OOMs on 12 GB |
| `--rank` | 16 | identity LoRA; drop to **8** for more headroom |
| `--steps` | 2000 | 6–10 images converges in ~1–2 h |
| optimizer | `adamw8bit` | 8-bit states save VRAM |
| `model.quantize` / `low_vram` | on | ~8-bit base — the big saver |
| `gradient_checkpointing` | on | trades compute for memory |
| EMA | **off** | EMA costs extra memory; not worth it here |
| dataset | 6–10 curated seeds | the sweet spot for a face/build lock |

Pass `--no-vram-opt` on a 24 GB+ card to skip the squeeze.

## Setup (one time)

Use the **zimage-lora-setup** skill, or by hand:

```bash
git clone https://github.com/ostris/ai-toolkit
cd ai-toolkit && pip install -r requirements.txt      # in a venv
pip install --break-system-packages pyyaml            # the driver patches the config
export AI_TOOLKIT_ROOT=$(pwd)                          # so the driver finds it
# (optional) warm the base model cache:
python /path/to/image-generator-nvidia/lora-train/fetch_models.py
```

## Run

```bash
# 0. preflight — verify ai-toolkit, CUDA/VRAM, and the seed data, train nothing
python preflight.py --character Charlie \
    --content-root "/path/to/RoadBeneathDragonsWings/Generated Images" \
    --ai-toolkit ~/ai-toolkit --comfy-root "C:/ComfyUI"

# 1. dry run — stage the dataset, build the patched config, print the command
python train_zimage_lora.py --character Charlie \
    --content-root "/path/.../Generated Images" --dry-run

# 2. real run — train, then install zimg-charlie.safetensors into ComfyUI/models/loras/
python train_zimage_lora.py --character Charlie \
    --content-root "/path/.../Generated Images" \
    --ai-toolkit ~/ai-toolkit --comfy-root "C:/ComfyUI"

# a Skwerker growth stage -> zimg-skwerker-post-skyreach.safetensors
python train_zimage_lora.py --character Skwerker --stage post-skyreach \
    --content-root "/path/.../Generated Images" --ai-toolkit ~/ai-toolkit --comfy-root "C:/ComfyUI"
```

Outputs land under `lora-train/_loras/<name>/` (staged dataset, the patched
`<name>.yaml`, and ai-toolkit's `output/`). The final `.safetensors` is copied to
`<comfy-root>/models/loras/<name>.safetensors`.

## Trigger token ↔ the prose path

Each LoRA binds identity to a **trigger token** (default `zimg<char>`, e.g.
`zimgcharlie`), and every training caption is just that token, so the face/build
attaches to it cleanly. **At generation time, include the trigger token in any
prompt that anchors this character** so the LoRA fires. The cinematographer's
prose already names the character; prepend the token alongside it.

`--caption-mode files` instead reuses `<image>.txt` captions sitting next to the
seeds (falling back to the token when absent); `--caption-mode none` trains
caption-less.

## Then generate

```bash
python ../zimage_curate.py render --chapter "Book 1/Chapter 08 - …" \
    --comfy-url http://127.0.0.1:8188 --use-loras
```

The render driver loads `zimg-<char>` from `models/loras/` per the character
anchors the cinematographer-v2 skill writes. See
`../skills/image-prompt-cinematographer-v2/reference/zimage-consistency.md` for
the LoRA-vs-IP-Adapter trade-off and the anchor-line format.

## See also

- `../README.md` — the Z-Image render/curate loop this feeds.
- ai-toolkit: <https://github.com/ostris/ai-toolkit> — the trainer (and the ground-truth z-image example config).
