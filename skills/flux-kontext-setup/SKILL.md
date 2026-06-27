---
name: flux-kontext-setup
description: One-shot setup of the FLUX.1 Kontext photoreal-refine pipeline on this NVIDIA/3080 Ti PC. Installs the ComfyUI-GGUF custom node, downloads the Kontext GGUF diffusion model + T5/CLIP text encoders + the FLUX VAE into the right ComfyUI model folders (via fetch_models.py), and runs preflight.py against the live ComfyUI to verify every node and model file is present. Knows the public (ungated) Hugging Face sources and the 12 GB quant guidance. Use to go from a bare PC to a runnable photoreal refiner.
when_to_use: Use when the user wants to SET UP / INSTALL / PREPARE the FLUX.1 Kontext pipeline — they say "set up flux kontext", "install the kontext models", "download the models", "set up comfyui for kontext", "get the photoreal refiner ready", "prepare the 3080 Ti", "run preflight", or point at the image-generator-nvidia repo's flux-kontext-refine flow and ask to make it runnable. For RUNNING refine passes once set up, use flux-kontext-refine instead.
argument-hint: "[optional: ComfyUI root path, e.g. C:/ComfyUI] [optional quant: Q6_K | Q5_K_M | Q4_K_S]"
---

# FLUX.1 Kontext — Setup

You are setting up the **FLUX.1 Kontext** flow (`flux-kontext-refine/`) so the user can run
photoreal Kontext passes. Execute the steps; don't just describe them. Report a
clear ✓/✗ status at the end.

## 0. Locate the scripts
The setup scripts live in the **image-generator-nvidia** repo under `flux-kontext-refine/`
(`fetch_models.py`, `preflight.py`). Find that folder, in order:
1. `$IMAGE_GEN_NVIDIA_REPO/flux-kontext-refine` if the env var is set.
2. Relative to this skill — it sits at `<repo>/skills/flux-kontext-setup/`, so the repo root is two levels up, then `flux-kontext-refine/`.
3. Search for `flux_kontext_refine.py` (e.g. `~/RiderProjects/**/image-generator-nvidia/flux-kontext-refine`).
4. Else ask the user for the repo path.
Run all python commands **from that `flux-kontext-refine/` folder**. Deps: `pip install --break-system-packages requests huggingface_hub`.

## 1. Confirm the ComfyUI install
Determine the ComfyUI root (the folder containing `models/`). Use the arg if given,
else ask. Verify `<root>/models/` exists. ComfyUI must be **recent** (the graph uses
native `FluxKontextImageScale` / `ReferenceLatent`) — if it's an old build, tell the
user to update it.

## 2. Install the ComfyUI-GGUF custom node (if missing)
Lets the 12 GB card run the 12B model. If `<root>/custom_nodes/ComfyUI-GGUF` is absent:
```
git -C "<root>/custom_nodes" clone https://github.com/city96/ComfyUI-GGUF
pip install --break-system-packages gguf
```
Tell the user to **restart ComfyUI** afterward (the node only registers on restart).

## 3. Download the models
Pick the quant from the arg, else default **Q5_K_M** (safe on 12 GB; Q6_K = max
quality/tight, Q4_K_S = most headroom). All sources are PUBLIC — no HF token, no
license gate:
```
python fetch_models.py --comfy-root "<root>" --quant <QUANT>
```
This places the GGUF in `models/diffusion_models/`, the two text encoders in
`models/text_encoders/`, and `ae.safetensors` in `models/vae/`. It skips files that
already exist, so it's safe to re-run.

## 4. Verify against the live ComfyUI
Make sure ComfyUI is **running and restarted**, then:
```
python preflight.py --comfy-url http://127.0.0.1:8188 --unet flux1-kontext-dev-<QUANT>.gguf
```
Read the ✓/✗ checklist. If anything is ✗:
- missing **node** → re-check step 2 + restart ComfyUI (or update ComfyUI for the native nodes);
- missing **model file** → re-run step 3 (check the loader's "currently sees" list it prints for filename mismatches).

## 5. Report
Summarize: ComfyUI root, quant chosen, node installed?, all four models present?,
preflight result. If all ✓, tell the user they can now run a pass with the
**flux-kontext-refine** skill (just give it an image or folder path). If you had to
discover or be told the repo/ComfyUI paths, suggest saving them to memory so setup
and future runs don't re-ask.
