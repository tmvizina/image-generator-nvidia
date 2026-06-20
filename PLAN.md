# PLAN — Image Prompts / Seed Images — Z-Image (PC local) repo

> Build guide for the worker. READ-ONLY access to the POC; never modify it.
> Decision (confirmed): this repo does prompt authoring AND local PC rendering/curation.

## Constants
- **POC root:** `/Users/tmvizina/RiderProjects/RoadBeneathDragonsWings`
- **Model:** `eventHorizon_zitV30` (Z-Image Turbo), runs on the **RTX 3080 Ti PC**.
- **This repo root:** `/Users/tmvizina/RiderProjects/Cleaner Split Purpose Repos/image-prompts-zimage-pc`

## Purpose / Inputs / Outputs
- **Purpose:** Author Z-Image prompts AND render/curate them locally on the PC's ComfyUI.
- **Inputs:** chapter text (grounding) + per-character seed-image folders.
- **Outputs:** `image-prompts.zimage.md` per chapter, plus rendered + curated images
  (best-of-N → 2 best → upscale → A/B) on the local PC.

## What to mine from the POC
Skills (copy whole folders, prefer live):
- `~/.claude/skills/image-prompt-cinematographer-v2` → `skills/image-prompt-cinematographer-v2/`
  (writes `image-prompts.zimage.md`; natural-language prompts, CFG 1; mirror in `tools/`)
- `~/.claude/skills/zimage-render-curator` → `skills/zimage-render-curator/`
  (render + visual-judge curation; drives the PC ComfyUI; mirror in `tools/`)

Render/curate driver (copy from `<POC>/image-generation/`):
- `zimage_curate.py`  ← best-of-N → curate → upscale → A/B driver for Z-Image
- `preflight.py`  (shared preflight; copy a copy here)

## Sample artifacts to copy (SAMPLES ONLY)
- **One Z-Image prompt file:** copy one `image-prompts.zimage.md`, e.g.
  `<POC>/Generated Images/Book 1/Chapter 06 - The Battle for Greenest/image-prompts.zimage.md`
  → `samples/image-prompts.zimage.md`.
- **One seed-image folder example:** copy ONE character folder from
  `<POC>/Generated Images/seed images/<Character>/` → `samples/seed-images/<Character>/`.
- Optional: a `_candidates/shotNN/` layout example (best-of-N folder shape) →
  `samples/candidates-layout/` (a few small files or placeholders showing the structure
  `_candidates/shotNN/cand_*.png`, the 2 picks, and the chosen A/B).

## Target flattened structure
```
image-prompts-zimage-pc/
  README.md  PLAN.md  DESIGN-DECISIONS.md
  skills/
    image-prompt-cinematographer-v2/
    zimage-render-curator/
  zimage_curate.py  preflight.py
  samples/
    image-prompts.zimage.md      <- the Z-Image prompt format
    seed-images/<Character>/     <- one per-character seed folder
    candidates-layout/           <- (optional) best-of-N + A/B folder shape
```

## README requirements
Explain: Z-Image Turbo target (`eventHorizon_zitV30`) on the 3080 Ti PC; the loop
write prompts (cinematographer-v2 → `image-prompts.zimage.md`, single natural-language
prompt per shot, CFG 1, exclusions inline) → render/curate (`zimage_curate.py`:
generate best-of-N → judge picks 2 → upscale → assign A/B) against the PC ComfyUI
(`--comfy-url`); how seed images act as the identity yardstick; the three subcommands
(generate / upscale / assign). Sample-driven walkthrough. Note the rented-pod batch
(all chapters at once) is the separate cloud-image-batch-generator repo.

## Self-check (Definition of done)
- [ ] cinematographer-v2 + zimage-render-curator skills + zimage_curate.py copied.
- [ ] Sample `image-prompts.zimage.md` + one seed-image folder present.
- [ ] README covers authoring → local PC render/curate (best-of-N/2-best/upscale/A-B).
- [ ] PLAN.md + DESIGN-DECISIONS.md present. POC untouched.
