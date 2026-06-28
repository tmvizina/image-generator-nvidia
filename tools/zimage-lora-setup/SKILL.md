---
name: zimage-lora-setup
description: One-time setup of the Z-Image LoRA training pipeline on this NVIDIA/3080 Ti PC. Clones and installs Ostris ai-toolkit (the trainer with the Z-Image Turbo de-distill adapter), installs the driver's pyyaml dep, optionally warms the Z-Image base model HF cache via fetch_models.py, and runs preflight.py to verify ai-toolkit, CUDA/VRAM, and the seed data are all ready. Gets a bare PC ready to train per-character identity LoRAs.
when_to_use: Use when the user wants to SET UP / INSTALL / PREPARE Z-Image LoRA TRAINING — they say "set up lora training", "install ai-toolkit", "set up z-image lora", "get the lora trainer ready", "prepare to train character loras", "install ostris ai-toolkit", or point at the image-generator-nvidia repo's lora-train flow and ask to make it runnable. For actually TRAINING a character LoRA once set up, use zimage-lora-train instead.
argument-hint: "[optional: ai-toolkit clone path, e.g. ~/ai-toolkit] [optional: ComfyUI root, e.g. C:/ComfyUI]"
---

# Z-Image LoRA Training — Setup

You are setting up the **lora-train** flow so the user can train per-character
**Z-Image** identity LoRAs. Execute the steps; don't just describe them. Report a
clear ✓/✗ status at the end.

## 0. Locate the scripts
The flow lives in the **image-generator-nvidia** repo under `lora-train/`
(`train_zimage_lora.py`, `preflight.py`, `fetch_models.py`). Find that folder, in order:
1. `$IMAGE_GEN_NVIDIA_REPO/lora-train` if the env var is set.
2. Relative to this skill — it sits at `<repo>/skills/zimage-lora-setup/`, so the repo root is two levels up, then `lora-train/`.
3. Search for `train_zimage_lora.py`.
4. Else ask the user for the repo path.

## 1. Clone + install ai-toolkit (the trainer)
ai-toolkit (Ostris) is what trains Z-Image, including the **de-distill training
adapter** that makes a Turbo model trainable. Pick a clone dir (use the arg, else
`~/ai-toolkit`). If `<dir>/run.py` is absent:
```
git clone https://github.com/ostris/ai-toolkit "<dir>"
```
Install its deps **in a venv** (ai-toolkit pulls a CUDA torch build and is heavy):
```
cd "<dir>"
python -m venv venv && (source venv/bin/activate || venv\Scripts\activate)
pip install -r requirements.txt
```
Then set `AI_TOOLKIT_ROOT=<dir>` so the driver finds it without searching.
Confirm a **CUDA torch** landed (the 12 GB path needs the GPU): `python -c "import torch; print(torch.cuda.is_available())"` → `True`.

## 2. The driver's one extra dep
The driver patches ai-toolkit's config with PyYAML:
```
pip install --break-system-packages pyyaml
```

## 3. (Optional) Warm the base model cache
So the first training run doesn't stall on a multi-GB download mid-job:
```
python fetch_models.py            # warms Tongyi-MAI/Z-Image-Turbo (public, no token)
```
Skip if the user would rather let ai-toolkit pull it on first run.

## 4. Verify
Run preflight (it does NOT need ComfyUI running — training talks straight to the GPU).
If the user named a character + content root, pass them so the seed data is checked too:
```
python preflight.py --ai-toolkit "<dir>" --comfy-root "<comfy>" \
    --character Charlie --content-root "/path/.../Generated Images"
```
Read the ✓/✗ checklist:
- ✗ **ai-toolkit** → re-check step 1 (run.py present? AI_TOOLKIT_ROOT set?).
- ✗ **pyyaml** → step 2.
- ✗ **CUDA/VRAM** → ensure a CUDA torch build in the ai-toolkit venv; <11 GB means lower rank/res or a bigger card.
- ✗ **seed folder** → check `--character` / `--content-root` resolve to real images.

## 5. Report
Summarize: ai-toolkit path, venv ready?, pyyaml present?, CUDA + VRAM, base model
warmed?, preflight result. If all ✓, tell the user they can now train a character
with the **zimage-lora-train** skill. If you discovered or were told the ai-toolkit /
ComfyUI / content-root paths, suggest saving them to memory so setup and training
don't re-ask.
