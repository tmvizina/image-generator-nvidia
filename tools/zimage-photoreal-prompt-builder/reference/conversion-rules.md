# Conversion rules — painterly `image-prompts.md` → photoreal Z-Image

How to turn one old `### Prompt N` block into one Z-Image `### Shot N` paragraph.
Grounded in the official Tongyi Z-Image-Turbo prompting guidance and the v2 format
doc (`image-prompt-cinematographer-v2/reference/zimage-prompt-format.md`).

## The five Z-Image rules (why the format changes)

1. **One natural-language paragraph, ~120–250 words.** Sentences, not labeled
   blocks, not comma tags. Z-Image's text encoder is an LLM — it reads prose. The
   official guidance is literally "Z-Image-Turbo works best with long and detailed
   prompts."
2. **Most important thing first.** Lead with subject + action + beat, then
   characters, then setting, then light, then the realism close, then exclusions.
3. **No weight syntax.** `(token:1.3)` does nothing. Say it in words ("the sword
   dominates the foreground", "her face fills the frame").
4. **No negative field.** Turbo runs at **CFG 1 / guidance 0** and ignores a
   negative prompt. Put every exclusion inline at the end as plain language.
5. **Don't over-token quality.** Z-Image is natively photoreal. One concrete realism
   clause beats a pile of "8k masterpiece ultra-detailed" — extra quality tokens and
   extra steps make it *over-bake*. Describe light and materials instead.

## Field-by-field mapping (old block → new paragraph)

| Old `image-prompts.md` field | Where it goes in the Z-Image paragraph |
|---|---|
| **Scene** | The opening BEAT — subject + action + feeling, first sentence. |
| **Composition** | Spatial placement in plain words ("foreground… midground… on his left…"). Translate, don't list. |
| **Characters** (the descriptions) | **Discard the physical description.** Re-derive face/build/hair/skin from the VIEWED seed image; keep only the chapter-accurate *state* (pose, gear, wounds). |
| **Setting and atmosphere** | The setting sentences + materials. |
| **Enemies / threats / objects** | Woven into the beat/setting (the dragon, the blade, the relic). |
| **Mood** | Choose the light and lens that carry it; don't write "mood:". |
| **Style** (painterly book-cover) | **Delete entirely.** Replace with the photoreal film-camera close + "no painterly or illustrated look" exclusion. |
| **Reference images to attach** | **Delete from the prose.** Seeds come from `seed-images.json`; the anchor block carries LoRA names only. |
| Chapter **Continuity** notes | Become chapter-accurate state in the prose AND scene-specific inline exclusions. |
| The `· <aspect>` in the header | Picks the Z-Image resolution (table below). |
| The **HERO** marker | The file gets a `-hero` suffix; the prompt earns the strongest lens/light. |

## Identity: write from the seed image

For each present (non-null) character, open `Generated Images/seed images/<file>`
named in the JSON and describe **what you see** — the canonical face, build, hair,
skin tone, horns/features, the overall look. The seed art is ground truth. THEN apply
the chapter's corrections on top:

- **Chapter-accurate state** overrides the seed's gear: early loadout (plain road
  mail, mundane round shield — not the seed's gilded plate/staff/skull shield),
  wounds carried forward, "no chest marks yet", "plain battered book not the gilded
  grimoire", Skwerker's current growth stage/color.
- **Absences:** anyone not in `characters_present` does not appear — add a
  suppression ("no kobold" when Skwerker is off-page).
- **Null seed:** no art — carry identity by prose + `world/` only, and add an
  `Identity note:` line. Don't invent a face the canon doesn't give.

## Naming the light (half the realism)

Name the scene's *real* light; never write "dramatic lighting". Examples:
`firelight, warm orange key, deep shadow` · `a single torch in a black tomb, hard
falloff` · `ozone-blue lightning flash against torch-orange` · `overcast snow-glare,
cool flat daylight` · `low golden-hour backlight, long shadows` · `cold blue dusk
with one warm lantern` · `god-rays through a broken roof, dust in the beam` ·
`colorless sourceless light around a levitating figure`.

## The realism close (fold in once)

> …captured as a still from a live-action epic fantasy film, shot on an ARRI Alexa
> with a **[LENS]** lens, shallow depth of field, **[LIGHT]** as the key, realistic
> skin with fine pores and stray hairs, weathered metal and fabric, natural film
> grain, sharp focus on **[SUBJECT]**.

**[LENS]** by framing: portrait/emotional → `85mm`; two/three figures or mid-action
→ `50mm`; vista/scale → `24mm`/`35mm`; chase/disorientation → `35mm` low and close;
macro detail → `100mm macro`.

## Inline exclusions (end of the paragraph)

A short default, then scene-specific ones in words:

> No text, no watermark, no logo, no modern objects or clothing, no extra or
> duplicated figures, no distorted hands or faces, no painterly or illustrated look.

Scene-specific (translate the Style line + continuity): `no gilded plate, no
dragon-headed staff, no skull-faced shield — plain road mail and a round shield` ·
`no chest marks (the silver mark does not exist yet)` · `no greatsword (he uses a
bow here)` · `no kobold, no small reptile` (Skwerker absent) · `no sunset, no orange
glow` (when daylight must stay cool).

## Resolution by aspect (~1–2 MP; Z-Image upscales well)

| Aspect | Resolution |
|---|---|
| 2:3 portrait | 1024×1536 |
| 3:2 landscape | 1536×1024 |
| 16:9 landscape | 1536×864 |
| 1:1 square | 1024×1024 |
| 9:16 tall | 864×1536 |

## Settings footer (every file)

> CFG 1 · 8–12 steps · sampler euler / scheduler simple · <res> · no negative prompt

These are Z-Image **Turbo** defaults (the eventHorizon_zit merge is Turbo lineage):
guidance ~1 / 0, ~8–9 steps is the sweet spot — more steps over-bake.

## Worked micro-example (Ch 1, the bridge)

**Old (excerpt):** *"Style: Epic high-fantasy book-cover style, cinematic painterly
realism… Reference images to attach: `Gilbert.png` (face; early mail + round shield,
no staff)…"*

**New (photoreal paragraph, identity from the Gilbert seed):** *"A young warrior
braces alone at the center of a slick stone bridge over black underground water as a
storm-blue wyrmling lunges, its talons shrieking across his shield. Gilbert — [the
clean-shaven young face, light-brown hair, lean build seen in the seed] — in plain
road mail and a mundane round fighter's shield scored by claws, sword drawn back,
holding the line. … ozone-blue lightning flash against torch-orange, the air sharp
with storm-dust. Captured as a still from a live-action epic fantasy film, shot on an
ARRI Alexa with a 35mm lens low and close, shallow depth of field, the lightning
rim-flash as the key, realistic weathered metal and wet stone, natural film grain,
sharp focus on Gilbert. No text, no watermark, no modern objects, no painterly or
illustrated look, no gilded plate or dragon-headed staff or skull shield, no chest
marks."*

(The bracketed face note is where you write the seed-image likeness in real prose.)
