---
name: zimage-lora-train
description: Train a per-character Z-Image identity LoRA from that character's seed-image folder by invoking train_zimage_lora.py against Ostris ai-toolkit on the 3080 Ti. Stages the seeds into a job dataset (never touching the originals), patches ai-toolkit's z-image config with 12 GB-safe settings, runs the ~1–2 h training job, and installs the result as zimg-<char>.safetensors into ComfyUI/models/loras/ so the render/curate flow's --use-loras picks it up. The user just names a character.
when_to_use: Use when the user wants to TRAIN / MAKE / BUILD a character LoRA — they say "train a lora for Charlie", "make a z-image lora", "train the character loras", "build zimg-gilbert", "train a lora on the seed images", or name a character + want book-grade identity lock. Requires the trainer to be set up first (run zimage-lora-setup if ai-toolkit is missing). For INSTALLING the trainer, use zimage-lora-setup. For rendering WITH a trained LoRA, that's zimage-render-curator (--use-loras).
argument-hint: "<Character> [stage e.g. post-skyreach] [--content-root <Generated Images>] [--rank 8|16] [--steps N]"
---

# Z-Image LoRA Training — Run

You are training a **per-character Z-Image identity LoRA** via the `lora-train`
driver. The driver does the staging, config-patching, training, and install; you
choose the character, sanity-check the inputs, and report the result. Execute the
run; don't just describe it.

## 0. Locate the driver
`lora-train/train_zimage_lora.py` in the **image-generator-nvidia** repo. Resolve via
`$IMAGE_GEN_NVIDIA_REPO/lora-train`, then relative to this skill (`<repo>/skills/zimage-lora-train/` → up two → `lora-train/`), then a search, then ask. Run python **from that folder**.

## 1. Gather inputs
- **Character** (required) — matches the seed folder `seed images/<Character>/`.
  For a Skwerker growth stage, also take the **stage** (e.g. `post-skyreach`) →
  trains `zimg-skwerker-<stage>` from `seed images/Skwerker-<stage>/`.
- **Content root** — the manuscript's `Generated Images` tree (or `IMG_CONTENT_ROOT`).
  Needed unless the user gives an explicit `--seed-dir`.
- **ai-toolkit** path (or `AI_TOOLKIT_ROOT`) and **ComfyUI root** (so the LoRA installs
  to `models/loras/`). If unknown and saved in memory, use those; else ask.

## 2. Preflight, then dry-run (always, before the long job)
```
python preflight.py --character <Char> --content-root "<…/Generated Images>" \
    --ai-toolkit <ai-toolkit> --comfy-root <comfy>
python train_zimage_lora.py --character <Char> --content-root "<…>" --dry-run
```
The dry-run stages the dataset, writes the patched config, and prints the command
WITHOUT training. Check: image count (6–10 is the sweet spot; it warns under
`--min-images`), the resolved seed folder, the `zimg-<char>` name, and the trigger
token. If the image count is low or the wrong folder resolved, fix `--character` /
`--content-root` / `--seed-dir` before the real run.

## 3. 12 GB knobs (defaults are already 3080 Ti-safe)
The driver defaults to `resolution 512,768`, `--rank 16`, `--steps 2000`,
adamw8bit, quantize + low_vram, gradient checkpointing, EMA off. Adjust only if asked:
- tight VRAM / OOM → `--rank 8`, drop to `--resolution 512`, or `--no-samples`.
- weak identity → more curated seeds (not more steps first); then `--steps 2500–3000`.
- 24 GB+ card → `--no-vram-opt`.

## 4. Train
Confirm with the user that this is the **~1–2 hour** job, then run without `--dry-run`:
```
python train_zimage_lora.py --character <Char> --content-root "<…>" \
    --ai-toolkit <ai-toolkit> --comfy-root <comfy>
```
On success the driver copies the LoRA to `<comfy>/models/loras/zimg-<char>.safetensors`.

## 5. Report + hand off
Tell the user: the installed LoRA path, the **trigger token** (must appear in any
prompt that anchors this character), and that sample images during training are
under `lora-train/_loras/<name>/output/`. Point them to **zimage-render-curator**
with `--use-loras` to generate with it. If you had to discover ai-toolkit / ComfyUI /
content-root paths, suggest saving them to memory.

## Notes
- Never modifies the seed folder — it's copied into a staging dataset. The seeds
  stay the clean identity yardstick the curator judges against.
- One LoRA per identity. Skwerker's stages are distinct identities → one LoRA each
  (`zimg-skwerker-pre-skyreach`, `-post-skyreach`, …), exactly as the seed/stage
  folders are split.
- The LoRA name `zimg-<char>` is the contract the render driver's `--use-loras`
  and the cinematographer-v2 anchor lines rely on — don't rename it ad hoc.
