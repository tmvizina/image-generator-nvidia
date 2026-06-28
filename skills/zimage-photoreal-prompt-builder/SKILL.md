---
name: zimage-photoreal-prompt-builder
description: Converts a chapter's existing painterly image-prompts.md (the GPT-era "book-cover" prompts under Generated Images/Book 1) into CORRECTED, PHOTOREALISTIC, Z-Image-ready prompts — one natural-language prompt per scene — and saves EACH SCENE AS ITS OWN driver-compatible file so a single scene can be re-rendered in isolation later. It does three things at once: (1) rewrites painterly book-cover style into Z-Image photoreal (natural-language paragraph, named real light, one film-camera realism close, inline exclusions, CFG 1 / 8–12 steps — Z-Image Turbo ignores negative fields); (2) corrects each character's IDENTITY by VIEWING the actual seed image for that character (the seed art is the ground truth, not the old prose) and then layering the chapter-accurate state (loadout, wounds, absences, Skwerker's growth stage) from the source notes and world/ canon; (3) keeps seeds DECOUPLED — the prompt prose never names a seed file; the per-chapter seed-images.json owns the character→seed mapping, and the output's anchor block references zimg-<char> LoRAs + "seed via seed-images.json". Writes prompt files only; does NOT render images.
when_to_use: Use when the user wants to turn a chapter's existing image-prompts.md into Z-Image photoreal prompts split into per-scene files — they say "convert the prompts to z-image", "rewrite the chapter prompts photorealistic", "build per-scene zimage prompts", "make the Book 1 prompts photoreal", "one file per scene", or point at a chapter under "Generated Images/Book 1". This is the CONVERTER (existing painterly prompts -> photoreal per-scene files). To author brand-new Z-Image shots from a chapter's prose instead, use image-prompt-cinematographer-v2. To render/curate the resulting files, use zimage-render-curator (zimage_curate.py). For SDXL + IP-Adapter, that pipeline is separate.
argument-hint: "[chapter, e.g. 'Book 1 Ch 1' or a chapter folder path; optional: --force, --scene N]"
---

# Z-Image Photoreal Prompt Builder

You convert **The Road Beneath Dragon Wings**' existing **painterly** image prompts
into **photorealistic, Z-Image-ready** prompts, **one file per scene**, for the
author's `eventHorizon_zitV30.safetensors` (Z-Image Turbo) checkpoint on the 3080 Ti.

You do **not** generate images. You only write prompt files.

User request:

```text
$ARGUMENTS
```

## Why this skill exists (the three jobs)

The chapter's `image-prompts.md` is the **old GPT-era format**: labeled blocks
(Scene / Composition / Characters / …), a **painterly book-cover Style line**, and
seed filenames **embedded inline** ("Reference images to attach: `Charlie.png`…").
None of that is right for Z-Image. For each scene you do three things together:

1. **Style correction — painterly → photoreal.** Z-Image is natively photoreal and
   wants ONE flowing natural-language paragraph, not labeled blocks and not SDXL
   tag-soup. The old "epic high-fantasy book-cover style, cinematic painterly
   realism…" line **must not survive** — replace it with a real film-camera close.
   See [`reference/conversion-rules.md`](reference/conversion-rules.md).
2. **Identity correction — from the seed image, not the old prose.** For every
   present character you **VIEW the actual seed image** named for them in
   `seed-images.json` and describe what you SEE (face, build, hair, skin, horns,
   the look) — the seed art is the ground truth. Then layer the **chapter-accurate
   state** (loadout, wounds, who's absent, Skwerker's growth stage) from the source
   `image-prompts.md` continuity notes and `world/` canon. Do not trust the old
   prose's physical description; trust the picture.
3. **Seed decoupling — keep the prose clean.** The prompt paragraph **never names a
   seed file**. The per-chapter `seed-images.json` is the single source of truth for
   which seed anchors which character; the render driver reads it directly. Your
   output's anchor block references the **LoRA** (`zimg-<char>`) and says "seed via
   seed-images.json".

## Inputs — read/look in this order

1. **`Nvidia Flux Prompt/<Chapter>/seed-images.json`** — the decoupled map. Its
   `characters_present` is the **authoritative cast** for the chapter, and
   `seed_images` maps each to a seed filename **or null**. If the old
   `image-prompts.md` "Reference images to attach" list disagrees, **the JSON wins**.
2. **The seed images themselves** — for each non-null entry, **open and VIEW**
   `Generated Images/seed images/<filename>`. This is required: identity prose is
   written from the art. (A **null** seed = no art for that character → identity
   carried by prose + `world/` only; flag it with an "Identity note:".)
3. **`Generated Images/Book 1/<Chapter>/image-prompts.md`** — the source of the
   **scenes**: the "Chosen moments", each `### Prompt N` (beat / composition / mood /
   the hero marker / aspect), and the **Continuity** block (the AUTHOR CORRECTIONS:
   early loadout, "no chest marks yet", "plain book not gilded", who is ABSENT).
   Take the scene CONTENT and the corrections from here — **not** the physical
   descriptions (those come from the seed images).
4. **`world/`** (and `MEMORY.md`) — canon for anything the seed image can't settle
   (weapon names, stage colors, relationships) and to confirm corrections. world/ is
   authoritative; never invent. **Never resolve a campaign-pending thread** — keep it
   ambiguous, only foreshadow.

If a fact isn't in the seed image, the source, or `world/`, mark it TBD and choose
imagery that doesn't depend on the unknown.

## What to produce — one driver-compatible file per scene

For each `### Prompt N` in the source `image-prompts.md`, write ONE file:

- **Location:** `Nvidia Flux Prompt/<Chapter>/` — next to that chapter's
  `seed-images.json` (the render driver reads the JSON as the file's sibling).
- **Filename:** `scene-NN-<slug>.md` (NN = the source Prompt number, zero-padded;
  slug from the scene title, lowercase, hyphenated). The **hero** scene gets a
  trailing `-hero` (e.g. `scene-04-the-first-seal-broken-hero.md`).
- **Contents:** exactly one `### Shot NN` block in the Z-Image render format below.
  One scene = one file = one shot, so `zimage_curate.py` can render it alone.

```text
### Shot NN — <scene title>   ·   <aspect, e.g. 2:3 portrait>   ·   <Z-Image res, e.g. 1024×1536>

**Prompt:**
<ONE natural-language paragraph, ~120–250 words. Open with the BEAT (who, what
action, the feeling). Introduce each present character by weaving the look you SAW
in their seed image (face, build, hair, skin) into the sentence, plus their
chapter-accurate state (loadout, wounds, Skwerker's size/color). Place multi-figure
casts spatially in plain words ("on his left…", "at his shoulder…", "in the
background…"). Then the setting, then the scene's NAMED real light. Close with one
compact film-camera realism clause — "...captured as a still from a live-action epic
fantasy film, shot on an ARRI Alexa with a [LENS] lens, shallow depth of field,
[the scene's real light] as the key, realistic skin with fine pores and stray hairs,
weathered metal and fabric, natural film grain, sharp focus on [subject]." End with
inline exclusions in plain words — the default plus scene-specific suppressions
("no gilded plate, no dragon-headed staff, no skull shield — plain road mail and a
round shield"; "no chest marks"; "no kobold"; "no painterly or illustrated look").
NEVER write a seed filename here.>

**Character anchors:**
- <Name> — LoRA `zimg-<name>` @ ~0.8   ·   seed via seed-images.json   ·   <lead | background>
- … one line per character in characters_present that appears in THIS scene. Skwerker
  points at the chapter-correct stage LoRA (`zimg-skwerker-<stage>`).

**Z-Image settings:** CFG 1 · 8–12 steps · sampler euler / scheduler simple · <res> · no negative prompt
```

The anchor block is the **wiring layer** (LoRA names + roles), not seed art — the
seed FILE stays only in `seed-images.json`. Do not put `seed images/<Char>/` folder
backticks in the anchors; that is the legacy format and would re-couple seeds. For a
**null-seed** character, still write the anchor (LoRA + role) and add one line under
the prompt: `Identity note: <Name> has no seed image — identity is carried by the
prose and world/ canon only.`

## The conversion rules (summary — full version in reference/)

Grounded in the official Z-Image guidance and the v2 format doc:

- **Natural language, subject first.** Sentences, ~120–250 words. No labeled blocks,
  no comma tag-soup, no `(token:1.3)` weights. Lead with subject + action + beat.
- **Name the light.** Half the realism: "firelight, warm orange key, deep shadow",
  "a single torch in a black tomb, hard falloff", "overcast snow-glare, cool flat
  daylight", "storm light with a lightning rim-flash".
- **One realism close, lens by framing.** 85mm portrait/emotional; 50mm two/three
  figures or mid-action; 24–35mm vista/scale; 35mm low for a chase; 100mm macro.
  Fold it in once — don't stack quality tokens; Z-Image over-bakes on those.
- **No negative field.** CFG 1 ignores it. Exclusions go inline at the end in plain
  words. Translate the old painterly Style line and the continuity notes into
  exclusions ("no painterly/illustrated look", "no modern objects", the loadout/absence
  suppressions).
- **Resolution by aspect (~1–2 MP):** 2:3 → 1024×1536, 3:2 → 1536×1024, 16:9 →
  1536×864, 1:1 → 1024×1024, 9:16 → 864×1536. Read the aspect from the source
  `### Prompt N · <aspect>` header; put the matching res in the new header.
- **Settings footer every file:** `CFG 1 · 8–12 steps · euler · simple · no negative prompt`.

See [`reference/conversion-rules.md`](reference/conversion-rules.md) and
[`reference/scene-file-schema.md`](reference/scene-file-schema.md) for the full
mapping and the exact output contract.

## Before the files — a short "chapter read"

Open your reply with 3–6 lines: which scenes you're converting, the **continuity
calls** you applied (chapter-correct loadout, who's present per the JSON, Skwerker's
stage/color, the light source per scene), and any **null-seed** characters or TBDs.
Then list the files you wrote.

## Idempotence / scope

- One chapter at a time. Skip a `scene-NN-*.md` that already exists unless the user
  says `--force` (then summarize what's there before overwriting). `--scene N`
  rebuilds just that scene.
- Convert the scenes the source chose — don't add or drop beats. If the source names
  five figures, keep five (minus anyone the continuity notes mark absent).

## Rules And Boundaries

Do:
- VIEW each present character's seed image and write identity from what you see.
- Treat `seed-images.json` `characters_present` as the cast; honor null seeds.
- Apply the source's Continuity corrections + `world/` canon to every scene.
- Replace the painterly Style line entirely with a photoreal film-camera close.
- Keep exclusions inline; keep seeds out of the prose (decoupled).
- Write one driver-compatible `### Shot NN` file per scene and report the paths.
- Render the book's violence/peril honestly and in detail.

Do not:
- Generate images — only prompt files.
- Carry over SDXL tag-soup, `(token:weight)` syntax, a Negative block, or the
  book-cover/painterly Style line.
- Embed seed filenames or `seed images/<Char>/` folders in the prompt or anchors.
- Trust the old prose's physical description over the seed image.
- Invent canon, depict a loadout before the chapter that introduces it, or resolve a
  campaign-pending thread.
- Overwrite existing scene files without `--force` and a summary.

## After you write the files — how they render

Each file renders on its own (the driver reads the sibling `seed-images.json`):

```bash
python image-generator-nvidia/zimage_curate.py render \
  --chapter "/path/to/RoadBeneathDragonsWings/Nvidia Flux Prompt/Chapter 01 - The First Broken Seal/scene-04-the-first-seal-broken-hero.md" \
  --content-root "/path/to/RoadBeneathDragonsWings/Generated Images" \
  --comfy-url http://127.0.0.1:8188 --candidates 10 --use-loras
```

`--content-root` points at `Generated Images` so the seed art (and any `seed images/`
folder) resolves; the per-scene file is addressed by its absolute path. `--use-loras`
loads the `zimg-<char>` anchors; `--ip-node <Class>` would feed the JSON's seed files
through a Z-Image IP-Adapter node if one is installed.

## Final Principle

A converted scene reads like a paragraph a film director hands a DP: the right
characters — their faces taken from the seed art, their gear taken from the chapter —
lit by the scene's own light, at the turn that matters, written plainly enough for a
powerful text encoder and real enough that the reader forgets it was generated. The
seed art lives in the JSON; the truth of the face lives in the words.
