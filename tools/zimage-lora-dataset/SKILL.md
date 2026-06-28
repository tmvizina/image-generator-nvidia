---
name: zimage-lora-dataset
description: Turn a character's curated REFERENCE SET (the per-character seed images/<Char>[-<variant>]/ folder produced by flux-reference-angles) into a COMPLETE, TRAINER-READY Z-IMAGE LoRA DATASET — normalized images plus one short, identity-clean .txt caption per image, a trigger token, a default caption, and a dataset.json manifest — by invoking zimage_lora_dataset.py. The captions are the real deliverable: short, slot-ordered comma-clauses that keep the trigger a clean identity SWITCH (identity/outfit OMITTED so the trigger owns them; framing/view/expression DESCRIBED so it stays promptable; the neutral background + lighting ALWAYS named to peel them off the trigger). Builds and captions datasets only — does NOT train LoRAs, does NOT render scenes, and by default does NOT generate new images (augmentation is opt-in).
when_to_use: Use when the user wants to PREP / CAPTION / BUILD a LoRA training dataset for a character from their reference images — they say "build the lora dataset for X", "caption the seed images for training", "make a training set for X", "prep X for lora-train", "write captions for the reference angles", "trigger + captions for X", or point at a seed images/<Char>/ folder and want it trainer-ready. Sits AFTER flux-reference-angles (which makes the array) and BEFORE zimage-lora-train (which consumes this). For BUILDING the multi-angle array, use flux-reference-angles; for TRAINING the LoRA on this dataset, use zimage-lora-train; for rendering scenes with the trained LoRA, use zimage-render-curator.
argument-hint: "--character <Name> [--variant plate|pre-plate|post-skyreach] [--augment <dir>] [--normalize --out <dir>] [--dry-run]"
---

# Z-Image LoRA Dataset — Build + Caption

You drive `zimage_lora_dataset.py` for the user. Given a character (+ variant) whose
reference array already exists, you produce a **trainer-ready dataset**: the images +
**one short, identity-clean `[trigger]` caption per image** + `default_caption.txt` +
`dataset.json` + a validated trigger token. Execute, don't just describe. **Dataset +
captions only — never train a LoRA, render a scene, or edit the manuscript.**

The captions are the whole point. A few clean comma-clauses make the trigger a crisp
**on/off identity switch**; a verbose paragraph welds the studio background and the
haircut into the trigger and fights you in every scene. The discipline below is not
optional — it is the deliverable. Full rationale: [`reference/caption-model.md`](reference/caption-model.md).

## 0. Locate the scripts

`zimage_lora_dataset.py` + `preflight.py` live in the **image-generator-nvidia** repo
under `lora-dataset/`. Find it: `$IMAGE_GEN_NVIDIA_REPO/lora-dataset`, else relative to
this skill (`<repo>/skills/zimage-lora-dataset/` → repo root two levels up → `lora-dataset/`),
else search for `zimage_lora_dataset.py`, else ask. Run python **from that folder**
(`pip install --break-system-packages pillow` if needed). It reuses `lora-train`'s
resolvers + naming, so both dirs must be present in the same repo. **Native path: plain
`python`, no Docker.**

## 1. Resolve character + variant → the reference folder

- **Character** (`--character Gilbert`): names the output and resolves the seed folder
  `seed images/<Character>/`.
- **Variant / stage** (`--variant`, alias `--stage`): a character can have more than one
  canonical look — Gilbert `pre-plate` vs `plate`, Skwerker growth stages. Each variant
  is its own folder `<Character>-<variant>/`, its own trigger, its own LoRA
  (`zimg-<char>-<variant>`). **One canonical look per dataset.** If the outfit differs,
  that's a different `--variant` from a different reference set.
- Always pass `--content-root "<…>/Generated Images"` (or set `IMG_CONTENT_ROOT`) so the
  seed tree resolves to the real manuscript, not the bundled samples.
- **No folder yet?** The driver falls back to a single seed and **warns** — a one-image
  dataset overfits badly. Send the user to **flux-reference-angles** to build the array
  first, then re-run.

## 2. Preflight (offline — Comfy not needed unless `--augment`)

```
python preflight.py --character <Name> [--variant <v>] --content-root "<…>/Generated Images"
```
Checks: the reference folder resolves and has enough canonical `NN-<view>` files, Pillow
is importable, the caption profile resolves and its `category` is set (not the
placeholder), and the trigger is clean + not already claimed by another dataset. Fix any
✗ before captioning.

## 3. Author / confirm the caption profile (the single source of caption truth)

The profile is resolved in order: `--profile <path>` → a sibling `caption-profiles.json`
→ a per-folder `caption.json` → else **scaffolded**. If it scaffolds, the `category` is a
placeholder — **you must set it**:

- **`category`** — the *minimal* anchor only: species + sex, e.g. `"a dwarf"`,
  `"a tiefling woman"`, `"a kobold"`. Read `world/characters/<name>.md` for the species.
  Nothing else — the trigger owns the rest.
- **`reinforce`** — leave `[]`. Only add a **single** signature feature if, after a test
  train, the trigger keeps dropping it (e.g. `["curved horns"]`). It repeats in every
  caption and costs a clause — it is a fix, not routine.
- **`constant_context`** — the clean reference context to ALWAYS caption. Default
  `"plain neutral grey studio background"` + `"soft even lighting"`. **Match what the
  array actually shows** (flux-reference-angles bakes a neutral mid-grey studio). This is
  the clause that *peels the studio off the trigger* — never drop it.

Set `category` with `--category "a dwarf"` (CLI wins over the file), or edit the
scaffolded `caption.json`. **Honor campaign-pending:** never caption a future-canon look;
caption only what the images show.

## 4. Dry-run — read the captions before writing

```
python zimage_lora_dataset.py --character <Name> [--variant <v>] \
    --content-root "<…>/Generated Images" --category "<species/sex>" --dry-run
```
The dry-run prints every caption, the trigger, the lint result, and writes nothing.
**Eyeball the 3–4 samples**: each must be `[trigger], <category>, <framing/view>,
<expression>, <background>, <lighting>` — identity/outfit absent, framing/expression
present, background + lighting always last. Confirm the trigger is the `zimg_<char>[_<variant>]`
form and non-dictionary. If the lint warns over budget, trim (usually a stray `reinforce`).

## 5. Write the dataset

**Default (Path A — in place, zero change for lora-train):**
```
python zimage_lora_dataset.py --character <Name> [--variant <v>] \
    --content-root "<…>/Generated Images" --category "<species/sex>"
```
Writes `NN-<view>.txt` + `default_caption.txt` + `dataset.json` into the reference
folder. `lora-train` already reads that folder, so the captions "just appear". Sidecar
`.txt` is harmless to `zimage_curate`'s IP-Adapter (it only loads images).

**Dedicated split (Path B — `--normalize`/`--out`, keeps the IP-Adapter array pristine):**
```
python zimage_lora_dataset.py --character <Name> [--variant <v>] \
    --content-root "<…>/Generated Images" --normalize --out "lora datasets/zimg-<char>[-<variant>]"
```
Emits normalized 1024² images + captions + manifest to a dedicated dir and prints the
`lora-train --seed-dir …` command to repoint at it.

- Resumable: existing `.txt` is **skipped** unless `--force` (which re-captions and prints
  a before→after diff). **Don't overwrite a curated caption set without `--force` and
  showing the user the diff.**

## 6. Augmentation (`--augment <dir>`) — opt-in, you are the visual judge

For scene-heavy casts, broaden generalization with **varied-context** images (different
lighting/background/framing). Point `--augment` at a folder you've curated. The driver
copies them in as `aug-NN`, builds `_augment-contact.png` (seed first), and writes each
caption as a **`# NEEDS-REVIEW`** template. Then **you**:

1. **VIEW each augment image against the seed** on the contact sheet. **Reject any drifted
   face** — a bad training image poisons the whole LoRA, not one pull. Delete rejects.
2. **Complete each `aug-NN.txt`** in the exact slot order, filling the *real* framing,
   expression, background, and lighting you SEE (these are real and varied here — caption
   them accurately, then trim to the same short length as the reference captions).
3. Keep the total at **12–25 images**; past ~50 is diminishing returns.

`--augment-n N` is **delegated** — the driver prints the command to generate varied shots
with the existing generator; it never silently renders. Generate, curate, then `--augment`
the folder.

## 7. Report + hand off to lora-train

Summarize: character + variant, reference folder, image count, the **trigger token**, the
`category`/`reinforce`/`constant_context` you used, where captions were written
(in-place vs split), any augment images you kept/rejected, and any TBD/placeholder you
flagged. Then give the **exact** train command (the driver prints it):

```
python ../lora-train/train_zimage_lora.py --character <Name> [--stage <v>] \
    --content-root "<…>/Generated Images" --caption-mode files --trigger zimg_<char>[_<variant>]
```
Tell the user the trainer settings these captions assume: `--caption-mode files`
(use the `.txt`, not a bare token); ai-toolkit's **`trigger_word` must be set** (Job-panel
field or config) so `[trigger]` substitutes — `lora-train` copies captions verbatim and
does not substitute it itself; **keep captions ON** (do not enable trigger-only / unload
TE); resolution buckets 512/768/1024 + Cache Latents ON; ~1,500–2,500 steps, stop when the
fixed-seed samples stabilize. Point them at **zimage-lora-train** to run it. If you had to
discover the repo / content-root paths, suggest saving them to memory.

## Rules and boundaries

Do:
- Caption only what the images SHOW; the seed/reference is ground truth.
- Keep captions short, slot-ordered, identity-clean — identity/outfit OMITTED, framing/
  view/expression DESCRIBED, neutral background + lighting ALWAYS named.
- Set a minimal `category` from `world/` canon; leave `reinforce` empty unless a feature
  demonstrably underfits.
- Default to in-place output (Path A); offer the `--normalize`/`--out` split for
  scene-heavy casts or to keep the IP-Adapter array pristine.
- Curate `--augment` images hard against the seed before admitting them.

Do not:
- Train a LoRA, render a scene, or edit the manuscript.
- Write verbose natural-language captions, or caption identity/signature/outfit (that
  re-welds them to the trigger).
- Drop the background + lighting clauses (that welds the studio to the trigger).
- Hardcode the trigger token into captions — the `.txt` only ever hold `[trigger]`.
- Caption a future-canon / campaign-pending look the images don't show.
- Overwrite a curated caption set without `--force` and a diff; never destructively resize
  the IP-Adapter reference array.

## Final principle

A good Z-Image character dataset is boring on purpose: the same minimal anchor, the same
peeled-off studio context, the only variation in framing and expression — so the trigger
absorbs the face and the outfit and *nothing else*, and the character drops cleanly into
any scene the prompt asks for.
