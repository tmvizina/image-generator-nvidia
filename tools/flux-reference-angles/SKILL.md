---
name: flux-reference-angles
description: Turn ONE (or a few) seed image(s) of a character into a CONSISTENT MULTI-ANGLE REFERENCE SET — a per-character folder of clean, identity-locked views (front, 3/4, profile, expressions, …) — by invoking flux_reference_angles.py against the 3080 Ti ComfyUI. Reuses the FLUX.1 Kontext identity-preserving edit graph: each view keeps the face/hair/skin/outfit and changes only the camera, pose, or expression. The array lets downstream generation PULL from many angles instead of one, tightening character consistency. Generates reference images only — it does NOT render scenes and does NOT train LoRAs.
when_to_use: Use when the user wants a multi-angle / multi-view reference SET for a character built from a seed image — they say "make reference angles for X", "build a turnaround / multi-angle set", "front/3-4/profile views of X", "reference sheet for X", "more angles for the seed", "turn this seed into a folder of views", or point at a character seed and ask for consistent extra angles to anchor downstream renders/LoRA. Requires FLUX.1 Kontext to be set up first (run flux-kontext-setup if models/nodes are missing). For a one-off photoreal refine of an existing image, use flux-kontext-refine; for rendering chapter scenes, use zimage-render-curator; for training an identity LoRA, use zimage-lora-train.
argument-hint: "--character <Name> [--variant pre-plate|plate|post-skyreach] [--views default|all|<slugs>] [--count N]"
---

# FLUX.1 Kontext — Build a Multi-Angle Reference Set

You drive `flux_reference_angles.py` for the user. Given a character + a seed, you
produce a **per-character folder of clean, identity-locked views** — the array that
downstream generation pulls from. Execute, don't just describe. **Reference images
only — never render scenes, train LoRAs, or edit the manuscript.**

The seed is ground truth. The whole job is: many *clean, neutral, on-model* angles
of the **same** person, with drifted outputs culled. A bad reference poisons every
downstream pull, so the curation gate is not optional.

## 0. Locate the scripts
`flux_reference_angles.py` + `preflight.py` live in the **image-generator-nvidia**
repo under `flux-reference-angles/`. Find it: `$IMAGE_GEN_NVIDIA_REPO/flux-reference-angles`,
else relative to this skill (`<repo>/skills/flux-reference-angles/` → repo root two
levels up, then `flux-reference-angles/`), else search for `flux_reference_angles.py`,
else ask. Run from that folder (`pip install --break-system-packages requests pillow`
if needed). This flow **reuses the sibling `flux-kontext-refine/` Kontext graph + model
set** — both dirs must be present in the same repo.

## 1. Resolve character + seed + variant
- **Character**: the name (`--character Gilbert`). It both names the output folder and
  resolves the seed.
- **Seed**: how the seed is found, in order — explicit `--image <path>`; a
  `--seed-json <seed-images.json>` entry for that character; else fuzzy-matched against
  the `Generated Images/seed images/` tree by name (+ variant). If the match is
  ambiguous the driver lists the candidates — pick one with `--image`.
- **Variant / stage** (`--variant`, alias `--stage`): a character can have MORE THAN ONE
  set, one per canonical look — Gilbert `pre-plate` vs `plate`, Skwerker growth stages.
  Each variant is its own folder `<Character>-<variant>/` and mirrors the LoRA stage
  name (`zimg-<char>-<variant>`). Use it whenever the look differs; the seed for a
  different outfit must be a different seed.
- Always pass `--content-root "<…>/Generated Images"` (or set `IMG_CONTENT_ROOT`) so the
  seed tree resolves to the real manuscript, not the bundled samples.

## 2. Preflight (this flow depends on flux-kontext-setup)
```
python preflight.py --content-root "<…>/Generated Images" --character <Name> [--variant <v>]
```
It reuses the Kontext node/model checks and adds: the Kontext graph is present, the
seed resolves, and ComfyUI is reachable. If nodes/models are ✗, stop and send the user
to **flux-kontext-setup** rather than failing mid-set.

## 3. Lock identity from canon (the `--features` clause)
Read the character's `world/characters/<name>.md` for the **non-negotiable identity
markers** and pass them via `--features` so every instruction preserves them:
a tiefling's horns + skin tone, a dwarf's beaded beard + spectacles, scars, eye colour.
Keep the **seed's outfit/look** for that variant — loadout corrections happen later in
the Z-Image prompt, not here. **Honor campaign-pending:** never invent a future look or
unseen canon. If the seed doesn't show something (the back, a feature), the view is
low-confidence — lean on curation.

## 4. Dry-run, then generate
Show the user the exact per-view Kontext instructions first:
```
python flux_reference_angles.py --character <Name> [--variant <v>] \
    --content-root "<…>/Generated Images" --features "<canon markers>" --dry-run
```
Then run it (default recipe = 3/4 L/R, profiles, slight high/low angle, two
expressions; `00-front.png` is the seed copied in as the anchor):
```
python flux_reference_angles.py --character <Name> [--variant <v>] \
    --content-root "<…>/Generated Images" --features "<canon markers>" \
    --comfy-url http://127.0.0.1:8188
```
- `--views default|all|<comma slugs/NNs>` — `all` adds `09-back-view` + `10-full-body`,
  both **low-confidence** (Kontext invents the unseen side / reframes). Only add
  `10-full-body` if the seed is a portrait and a full figure is wanted. Add the
  generated `front` view only when the seed itself isn't a clean front.
- `--count N` — N candidates per view for a best-of-N (lands in `_candidates/`); default 1.
- `--guidance` defaults to **2.0** (gentler, hugs the seed for identity). Raise toward
  2.5 only if a view under-edits; if identity drifts, lower it / spell out the lock.
- Resumable: existing `NN-view` files are skipped unless `--force`. **Don't overwrite a
  curated set without `--force` and telling the user what changes.**

## 5. CURATION GATE — the seed stays the yardstick
After generation, **view the `_contact-sheet.png`** (it puts the SEED first as the
reference) and compare each output to the seed. **KEEP only the views whose identity
still matches**; reject drifted faces, wrong features, hallucinated outfits/props. Scrutinize
the ⚠ best-effort (profiles) and ⚠ low-confidence (back, full-body) views hardest.
- Delete or move rejected files out of the folder root (a kept reference must look like
  the character).
- **Report per view what you kept vs rejected and why**, citing the seed.
- For a `--count N` set, promote the best candidate of each view from `_candidates/` to
  `NN-<view>.png` in the folder root.

## 6. Output layout + plug-in (offer the seed-images.json relink)
The kept references live in `Generated Images/seed images/<Character>[-<variant>]/` as
`NN-<view>.png`, with `00-front.png` the seed anchor and `_reference-set.json` the
manifest. **This folder IS the array** and plugs in with no other change:
- **seed-images.json** — `load_seed_ref()` already loads *every* image in a folder and
  batches it into the Z-Image IP-Adapter node. Offer to repoint the per-chapter entries
  from the single seed file to the folder. Preview first, then apply:
  ```
  python flux_reference_angles.py --character <Name> [--variant <v>] \
      --content-root "<…>/Generated Images" --relink-seed-json --dry-run   # preview
  # …confirm with the user, then drop --dry-run to write
  ```
  It only repoints entries that currently name THIS exact seed file, so other variants
  are untouched.
- **LoRA training** — `zimage-lora-train` already uses `seed images/<Char>/` as the
  dataset; more angles = a stronger identity LoRA. Variants map to `zimg-<char>-<variant>`.
- **Render curator** — the richer folder is a better yardstick for the visual judge.

## 7. Report
Summarize: character + variant, seed used, folder path, views generated, what the
curation gate kept vs rejected (with the ⚠ views called out), and whether you relinked
seed-images.json. If discovery had to guess the repo/ComfyUI/content-root paths, suggest
saving them to memory. First view is slow (Kontext model load); the rest are faster.
