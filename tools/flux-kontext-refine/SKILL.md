---
name: flux-kontext-refine
description: Run a FLUX.1 Kontext photoreal refine pass over an image file or a folder of images by invoking flux_kontext_refine.py directly against a running ComfyUI on the 3080 Ti. Takes existing image generations and re-renders them photorealistically while preserving subject, face, pose, and composition. Handles single-file and whole-folder (batch, resumable) runs, optional prompt/guidance/steps overrides, and reports the output file paths. The user just supplies a path.
when_to_use: Use when the user gives a FILE PATH or FOLDER PATH and wants photoreal output / a photoreal refine pass — they say "make this photoreal", "run kontext on <path>", "refine these images", "photoreal pass on this folder", "generate photoreal versions of these", or hand over a path to images. Requires the pipeline to be set up first (run flux-kontext-setup if models/nodes are missing). For installing/downloading the models, use flux-kontext-setup instead.
argument-hint: "<image-or-folder path> [optional: --prompt '...'] [--guidance 2.0-3.5] [--steps N]"
---

# FLUX.1 Kontext — Run a Refine Pass

You drive `flux_kontext_refine.py` for the user. They give a path; you run the
generation and report results. Execute, don't just describe.

## 0. Locate the scripts + check the path
`flux_kontext_refine.py` lives in the **image-generator-nvidia** repo under
`flux-kontext-refine/`. Find it: `$IMAGE_GEN_NVIDIA_REPO/flux-kontext-refine`, else
relative to this skill (`<repo>/skills/flux-kontext-refine/` → repo root two levels up,
then `flux-kontext-refine/`), else search for `flux_kontext_refine.py`, else ask. Run
from that folder (`pip install --break-system-packages requests` if needed).

Resolve the user's target path. Confirm it exists and is either a single image
(`.png/.jpg/.jpeg/.webp/.bmp`) or a folder containing such images. If a folder, note
how many images you're about to process.

## 1. Make sure ComfyUI is reachable
Default `--comfy-url http://127.0.0.1:8188`. A quick check is `python preflight.py`
(it confirms nodes + models too). If ComfyUI is down or models are missing, stop and
point the user at the **flux-kontext-setup** skill rather than failing mid-batch.

## 2. Decide the prompt strategy
The shipped default prompt ("convert to photoreal, preserve subject/pose/identity/
composition") is good for the **majority** — start there. Only go targeted when:
- the user asked for a specific transform → pass it via `--prompt`;
- a known character's identity must be locked → suggest `--prompt "...keep the exact
  face/hair/armor of X..."` and `--guidance 2.0`;
- output under-edits (stays stylized) → `--guidance 3.0` or name the style to strip.
Don't hand-write a prompt per image up front — batch with the default, then re-run
only the misses (the driver skips already-finished outputs).

## 3. Run it
Single image (writes `<name>_photoreal.png` beside it):
```
python flux_kontext_refine.py "<path>"
```
Folder (writes to `<folder>_photoreal/`, or use `-o`):
```
python flux_kontext_refine.py "<folder>" -o "<out-dir>"
```
Pass through any overrides the user gave: `--prompt`, `--guidance`, `--steps`,
`--seed`, `--unet flux1-kontext-dev-<quant>.gguf`, `--comfy-url`. Use `--dry-run`
first if the user wants to see the exact graph without generating.

## 4. Report
List the output file(s) and where they landed, and the per-image time. For a batch,
note how many succeeded / were skipped (already done). If results drift in identity or
under-edit, recommend the targeted-prompt / guidance tweak from step 2 and offer to
re-run just those files. First run is slow (model load); subsequent images are faster.
