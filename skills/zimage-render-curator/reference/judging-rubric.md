# Judging rubric — picking the best renders

How to score Z-Image candidates when you (Claude) are the visual judge. Used twice:
**Stage 2** (pick the best 2 of N) and **Stage 4** (pick A and B from the upscales).

## Contents
- [Scoring dimensions](#scoring-dimensions)
- [Identity: judge against the seed images](#identity-judge-against-the-seed-images)
- [Canon & continuity checklist](#canon--continuity-checklist)
- [Z-Image failure modes to hunt for](#z-image-failure-modes-to-hunt-for)
- [Picking the best 2](#picking-the-best-2)
- [Picking A and B from the upscales](#picking-a-and-b-from-the-upscales)
- [When to reject all and re-render](#when-to-reject-all-and-re-render)

## Scoring dimensions

Score each candidate on these, in priority order. The first two are **gates** — a
bad score there cannot be bought back by craft.

| # | Dimension | What "good" looks like | Weight |
|---|---|---|---|
| 1 | **Identity** (gate) | Every named character matches their seed images — face, build, hair, skin, the author corrections | highest |
| 2 | **Canon & continuity** (gate) | Chapter-correct loadout; right cast present/absent; no inline-exclusion violations | highest |
| 3 | **The beat** | Reads as the moment + feeling the prompt describes; the right subject is the focus | high |
| 4 | **Anatomy** | Hands/fingers/eyes/teeth/limbs correct; no fused or extra digits | high |
| 5 | **Craft** | Composition, the scene's real light as written, sharp focus on the subject, no mush | medium |
| 6 | **Cleanliness** | No text/watermark/logo, no border, no duplicate or ghost figures, no JPEG-style artifacts | medium |

A useful mental tally per candidate: **PASS / WEAK / FAIL on each gate**, then a
1–5 on beat/anatomy/craft/cleanliness. Two FAILs on a gate = discard regardless of
how pretty it is.

## Identity: judge against the seed images

This is why the skill loads the seed folders. For each character in the frame,
compare the render to `Generated Images/seed images/<Character>/`:

- **Face & head:** bone structure, nose, eyes, the horn shape (tieflings), beard.
- **Build & height:** dwarf stockiness vs. a lean scout; the scale relationships.
- **Skin & hair — the author corrections (memorize these):**
  - **Oolong** — skin **near-black, like polished obsidian** (not a mid-brown); round spectacles; black beard shot with gray.
  - **Dossi** — heavily **iron-gray / silver** in the main era.
  - **Skwerker** — color/size by **growth stage**; pale early → iron-green only post-transformation. Never give him dragon-tells or human size before his chapter.
  - **Charlie** — deep **brick-red** tiefling skin, back-curving horns; the **silver Bahamut mark only exists from its chapter on** — earlier shots keep the chest covered/unmarked.
  - **Gilbert** — clean-shaven; **early chapters = plain road mail + round shield**, not the late gilded plate / dragon staff / skull shield.

If a candidate renders a character who simply isn't recognizable as them, it fails
the identity gate even if it's the prettiest image in the batch. Note *which*
character drifted, so the author knows whether to re-render or train a LoRA.

## Canon & continuity checklist

Pull these from the `.zimage.md`'s **Continuity calls** block and each prompt's
**inline exclusions**, then check every candidate against them:

- [ ] **Loadout is chapter-correct** — no weapon/armor/item that arrives in a later
      chapter (no summoned greatsword, no Hazirawn, no plate, no gilded grimoire,
      no staff/shortsword before its chapter).
- [ ] **Cast is right** — everyone who should be present is, and **no one who should
      be absent** (Skwerker before Ch 8; a companion not yet met).
- [ ] **Skwerker stage/color/size** matches the chapter.
- [ ] **No forbidden marks/effects** — no glowing tattoos / holy gold light / white
      eyes outside the exact beat that calls for them.
- [ ] **Clean plate** — no text, watermark, logo, border, modern object, or extra/
      duplicated figure.

A render that violates any of these loses to one that doesn't — say so explicitly
in `selection.md` (e.g. "discarded cand_07: greatsword bled in").

## Z-Image failure modes to hunt for

Z-Image Turbo at CFG 1 is photoreal but has characteristic tells:

- **Identity drift** in multi-character frames — faces blend toward an average, or a
  background character borrows the lead's face. Foregrounded leads survive better.
- **Hands** — still the #1 defect; count fingers, check the grip on weapons/reins.
- **Extra / ghost figures** in crowd or background — a half-formed person in the haze.
- **Text leakage** — runes, banners, or signage turning into gibberish letters.
- **Prompt-bleed** — an excluded element (a dragon, a fire, a sunset) sneaking in
  because it's vivid in the prose; cross-check the inline exclusions.
- **Over-smooth skin** on far shots — less of a problem than SDXL, but watch for it.

## Picking the best 2

1. Discard every gate-FAIL.
2. Rank the survivors by beat → anatomy → craft → cleanliness.
3. Take the **top one** (your A-lean) and then the **best one that is meaningfully
   different** — a different camera framing, value, or emphasis — as the second.
   Avoid two near-identical frames; the point of B is to give the author a real
   choice. If the two best happen to be near-duplicates, drop one and take the next
   distinct strong candidate.

If only one candidate clears the gates, shortlist just that one and say the second
slot is empty (and why). Don't promote a gate-FAIL to fill the slot.

## Picking A and B from the upscales

Upscaling can **introduce** artifacts (over-sharpened hair, haloing) or **clean up**
softness — so re-judge the two upscaled images at full size, don't assume the Stage 2
order holds.

- **A (hero):** the one you would print on the page — strongest identity + beat, and
  the cleanest upscale. If the model-upscale haloed the hero, prefer the alternate or
  flag a re-upscale with `--refine` / a different `--upscale-model`.
- **B (alternate):** the strong second, ideally a different framing/mood so it backs
  A up rather than echoing it.

Record both, with the candidate index they came from, in `selection.md`.

## When to reject all and re-render

Say so plainly (don't ship a weak pick) when, across the whole batch:

- no candidate clears the **identity** gate for a key character → suggest training/
  using that character's `zimg-<char>` LoRA (`--use-loras`) or adding seed angles;
- a prompt element keeps failing (hands in a close grip, an excluded item bleeding) →
  suggest a prompt tweak via **image-prompt-cinematographer-v2**, or more candidates
  (`--candidates 20`);
- the whole shot is soft/mis-lit → suggest re-rendering with the author's
  `--gen-workflow` (their tuned v2 graph) instead of the in-code default.

Offer the concrete next command; don't just declare failure.
