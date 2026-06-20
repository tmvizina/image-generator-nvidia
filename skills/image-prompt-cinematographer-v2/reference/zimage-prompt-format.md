# Z-Image prompt format (natural language)

Z-Image is a DiT with a powerful LLM text encoder. It wants **plain descriptive
English**, not SDXL tag strings. This file is the v2 equivalent of v1's
`sdxl-prompt-format.md` + `cinema-realism-layer.md`, rewritten for Z-Image.

## The five rules

1. **One natural-language paragraph, ~80–250 words.** Sentences, not comma tags.
   Aim ~120–200 for a scene shot.
2. **Most important thing first.** Lead with the subject + action + beat, then
   characters, then setting, then light, then the realism close.
3. **No weight syntax.** `(token:1.3)` does nothing useful — say it in words
   ("her face fills the frame", "the sword dominates the foreground").
4. **No negative field.** Turbo runs at **CFG 1**. Put exclusions inline at the end
   as plain language.
5. **Don't over-token quality.** Z-Image is natively photoreal. One concrete
   realism clause beats a pile of "8k masterpiece ultra-detailed". Describe light
   and materials instead.

## Shot structure (write it in this order, as prose)

1. **Beat** — what's happening and the feeling ("A young warrior braces alone in a
   burning gateway as the townsfolk flee behind him.").
2. **Characters** — each present character, their **canonical look woven in**
   (face, build, hair, the AUTHOR CORRECTIONS) + **chapter-accurate state**
   (loadout, wounds, Skwerker's size/color). Place them spatially in words for
   multi-character frames ("on his left…", "at his shoulder…").
3. **Setting** — location, time, weather, the physical space.
4. **Light** — name the scene's *real* light (see vocab below). Half the realism.
5. **Realism close** — one short film clause (see below).
6. **Inline exclusions** — "No text, no watermark, no modern objects, …".

## Realism close (prose, fold in once — don't stack)

A compact film-camera clause, e.g.:

> …captured as a still from a live-action epic fantasy film, shot on an ARRI Alexa
> with an [LENS] lens, shallow depth of field, [LIGHT] as the key, volumetric haze,
> realistic skin with fine pores and stray hairs, weathered metal and fabric,
> natural film grain, sharp focus on [SUBJECT].

- **[LENS]** by framing: portrait/emotional → `85mm`; two/three figures, mid action
  → `50mm`; vista/scale → `24mm` or `35mm` wide; chase/disorientation → `35mm` low
  and close. (Macro detail → `100mm macro`.)
- **[LIGHT]** — name it, don't generalize: `firelight with a warm orange key and
  deep shadow`, `a single torch in a black tomb, hard falloff`, `overcast
  snow-glare, cool flat daylight`, `low golden-hour backlight, long shadows`,
  `storm light with a lightning rim-flash`, `cold blue dusk with one warm lantern`,
  `god-rays through a broken roof, dust in the beam`.

## Inline exclusions (end of the prompt)

Keep it short — a handful, in plain words. Z-Image doesn't need SDXL's 50-token
negative wall. A good default:

> No text, no watermark, no logo, no modern objects or clothing, no extra or
> duplicated figures, no distorted hands or faces.

Then add **scene-specific** ones in words:
- Character must be **absent** → "no kobold, no small reptile" (Skwerker off-page).
- Wrong loadout risk → "no plate armor (he's in a chain shirt)", "no staff" (pre-Ch 28).
- Daylight bleeding warm → "no sunset, no orange glow".

## Resolutions (Z-Image handles ~1–2 MP comfortably)

| Aspect | Resolution |
|---|---|
| 2:3 portrait | 1024×1536 |
| 3:2 landscape | 1536×1024 |
| 16:9 landscape | 1536×864 |
| 1:1 square | 1024×1024 |
| 9:16 tall | 864×1536 |

Z-Image tolerates a range and upscales well; confirm any hard caps on the model
card. Pick the aspect that serves the composition and put it in the shot header.

## Settings (every shot footer)

> CFG 1 · 8–12 steps · sampler euler / scheduler simple · no negative prompt.

These are Z-Image **Turbo** defaults (the eventHorizon_zit merge is a Turbo
lineage). If a non-Turbo Z-Image is ever used, CFG rises (~3–4) and a negative
field becomes usable — but assume Turbo here.

## Why no painterly / no tag-soup

The author wants images that **feel like real life**. Z-Image renders photoreal by
default; describing the scene and its light in plain language is what the text
encoder is built for. SDXL habits (tag salad, weight syntax, a long quality tail,
a negative wall) at best do nothing and at worst confuse it.
