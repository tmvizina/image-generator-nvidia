# flux-reference-angles

Turn **one seed image** of a character into a **consistent multi-angle reference
set** — a per-character folder of clean, identity-locked views (front, 3/4,
profile, slight high/low angle, expressions, …) on the NVIDIA / 3080 Ti box.
The array lets downstream generation **pull from many angles instead of one**,
cutting from-scratch generation and tightening character consistency.

**Reference images only.** It does *not* render scenes (that's `zimage_curate.py`)
and does *not* train LoRAs (that's `lora-train/`). It makes the *yardstick* those
flows already consume.

This flow lives under `flux-reference-angles/` inside the **image-generator-nvidia** repo:
```
flux_reference_angles.py   driver — seed -> per-view Kontext edits -> <Char>/ folder + contact sheet
preflight.py               checks: Kontext graph + nodes + models, seed resolves, ComfyUI reachable
```

## Why FLUX.1 Kontext (and how this reuses it)
FLUX.1 Kontext is an *instruction-driven, identity-preserving* image editor. Given a
seed + "the same person, turn to a 3/4 left view," it keeps the face, hair, skin, and
outfit and changes only the camera / pose / expression. That is exactly a reference
angle.

So this flow **rides the existing Kontext wiring** rather than reinventing it:
- the Kontext graph + the 4 model files come from the sibling **`flux-kontext-refine/`**
  flow (set up by the **flux-kontext-setup** skill). The driver loads
  `../flux-kontext-refine/workflows/flux_kontext_refine.api.json` and patches the seed,
  the per-view instruction, guidance, and steps into it.
- the ComfyUI client + the `Generated Images/seed images/<Char>/` resolver come from
  **`generate.py`** (the same layer `zimage_curate.py` reuses).

**Set up Kontext first** (`flux-kontext-setup`) — this flow depends on it.

## The reference-set recipe (default views)
From the single seed, each view is one Kontext edit that LOCKS identity and changes one thing:

| NN | view | in `default` | confidence |
|---|---|---|---|
| `00-front` | the **seed itself**, copied in as the anchor | always | — |
| `01-three-quarter-left` | 3/4 left | ✓ | high |
| `02-three-quarter-right` | 3/4 right | ✓ | high |
| `03-profile-left` | strict left profile | ✓ | ⚠ best-effort |
| `04-profile-right` | strict right profile | ✓ | ⚠ best-effort |
| `05-slight-high-angle` | camera a little above | ✓ | high |
| `06-slight-low-angle` | camera a little below | ✓ | high |
| `07-expression-neutral` | face-focused, calm | ✓ | high |
| `08-expression-determined` | face-focused, resolute | ✓ | high |
| `09-back-view` | from behind | `--views all` | ⚠ low — invents the unseen side |
| `10-full-body` | full figure (portrait seeds only) | `--views all` | ⚠ low — reframes |
| `front` | a *generated* clean front (when the seed isn't one) | opt-in | high |

Default = head-and-shoulders + 3/4 + angle + expression set. Profiles are best-effort;
back/full-body are opt-in and low-confidence. **Curate hard.**

## Identity-lock instruction
Every edit instruction locks identity and changes exactly one thing, and normalizes to a
**clean, neutral** reference (so the set doesn't drag scene lighting/background into
downstream renders):

> The same character, with the identical face, hair, skin tone, *[--features]*, and
> outfit as the reference image. *\<the one change\>*. *\<framing\>*. Plain neutral
> mid-grey studio background, soft even lighting, sharp focus, photorealistic. Do not
> change the face, age, hairstyle, build, or clothing; do not add or remove any items.

Pass canonical markers (horns, beard + spectacles, scars) via `--features`, read from
`world/characters/<name>.md`. Keep the seed's outfit — loadout fixes happen later in the
Z-Image prompt, not here.

## Run it
```
# preflight (point at the real manuscript tree)
python preflight.py --content-root "/path/.../Generated Images" --character Gilbert --variant pre-plate

# dry-run: print the per-view instructions + targets, render nothing
python flux_reference_angles.py --character Gilbert --variant pre-plate \
    --content-root "/path/.../Generated Images" --features "weathered face, dark stubble" --dry-run

# generate the default set
python flux_reference_angles.py --character Gilbert --variant pre-plate \
    --content-root "/path/.../Generated Images" --features "weathered face, dark stubble" \
    --comfy-url http://127.0.0.1:8188

# every view, best-of-3 per view
python flux_reference_angles.py --character Charlie \
    --content-root "/path/.../Generated Images" --views all --count 3

# from an explicit seed, just the 3/4 + expression views
python flux_reference_angles.py --character Dossi \
    --image "/path/.../seed images/Dossi.png" \
    --views three-quarter-left,three-quarter-right,expression-neutral,expression-determined
```

## Output — the per-character folder IS the array
```
Generated Images/seed images/<Character>[-<variant>]/
  00-front.png            the seed, copied in (anchor / yardstick)
  01-three-quarter-left.png …
  _candidates/            (only with --count > 1)
  _contact-sheet.png      seed-first grid for the curation gate
  _reference-set.json     manifest (seed, views, confidence, settings)
```
It plugs into everything with no other change:
- **seed-images.json** — point the character's value at the **folder** instead of a single
  file; `load_seed_ref()` already loads every image in a folder and batches it into the
  Z-Image IP-Adapter node. `--relink-seed-json` repoints the per-chapter entries that name
  this exact seed (honors `--dry-run`; only touches the matching variant).
- **LoRA training** — `lora-train` already trains on `seed images/<Char>/`; more angles =
  stronger identity LoRA. Variants → `zimg-<char>-<variant>`.
- **Render curator** — a richer yardstick for the visual judge.

## The curation gate (don't skip it)
Kontext drifts on hard angles. After generating, **view `_contact-sheet.png` against the
seed and keep only the on-model views** — reject drifted faces, wrong features,
hallucinated outfits. Scrutinize the ⚠ views hardest. The driver generates and flags;
the **`flux-reference-angles` skill** (Claude as visual judge) does the keep/reject and
writes the report. A bad reference poisons every downstream pull.

## Knobs
- `--character` / `--variant` (alias `--stage`) / `--image` / `--seed-json` — who + which seed.
- `--views` (`default` | `all` | comma slugs/NNs), `--count` (candidates per view).
- `--features` — canonical markers to preserve.
- `--guidance` (default **2.0**, identity-hugging), `--steps` (24), `--seed` (0 = deterministic per view).
- `--unet/--t5/--clip-l/--vae` — Kontext model overrides (match your quant).
- `--force` (regenerate existing), `--dry-run`, `--comfy-url`, `--content-root`.
- `--relink-seed-json` / `--seed-json-root` — repoint per-chapter seed-images.json at the folder.

## Notes
- **First view is slow** — the 12B Kontext model loads; later views are faster.
- **Identity drifting** on a view? lower `--guidance` to ~1.8, or add the missing marker to `--features`.
- Outputs land at Kontext's nearest supported resolution (≈1 MP) — you don't set width/height.
- Resumable and non-destructive: existing `NN-view` files are skipped unless `--force`.

## See also
- `../flux-kontext-refine/README.md` — the Kontext graph + model set this rides on.
- `../lora-train/README.md` — the `seed images/<Char>/` dataset convention + stage naming.
- `../README.md` — the Z-Image render/curate loop that pulls from these references.
