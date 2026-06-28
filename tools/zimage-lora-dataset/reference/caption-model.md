# The Z-Image caption model — the core discipline

This is the rationale behind every caption `zimage_lora_dataset.py` writes. Read it once;
it is the difference between a trigger that is a clean identity switch and one that drags a
studio background into every scene.

## Why short, literal, consistent — not Flux/SDXL habits

Z-Image + Ostris ai-toolkit reward **short, literal, consistent** captions. The Flux.2
instinct — a flowing natural-language paragraph describing everything in the frame —
**backfires** on Z-Image: incidental detail (a haircut, the wall behind the subject, the
softbox light) gets soldered into the trigger token. The model can't tell "the part that
is the character" from "the part that happened to be in the photo" unless your captions
tell it. So every caption is a handful of consistent comma-clauses in a **fixed slot
order**, never a sentence.

Captions are *technically* optional on Z-Image — a unique trigger alone can imprint a
subject. But for a clean character/variant **on/off switch** we provide **captions AND a
trigger**, and the captions do the disentangling.

## The slot template (fixed order, every image)

```
[trigger], <category>, <framing/view>, <expression>, <background>, <lighting>
```

- Cap it at ~6 clauses / ~12 words. The driver warns above ~7 clauses — that warning is a
  binding-hazard alarm, not a style nit.
- **Same slot order for every image in the set.** Consistency is what lets the model
  average out everything except identity.
- The literal token `[trigger]` is the first slot. ai-toolkit substitutes the configured
  trigger word at train time. **Never hardcode the actual token into a caption.**

Example (plate Gilbert, 3/4 left):
```
[trigger], a dwarf, head-and-shoulders three-quarter left, determined expression, plain neutral grey studio background, soft even lighting
```

## The three buckets — which attributes you name vs omit

This is the whole game.

### 1. OMIT — let the trigger absorb it
The face/identity, the **signature canonical features** (the tiefling's horns + skin, the
dwarf's beaded beard + spectacles), and the **variant's defining outfit**. These are
*constant within a variant dataset*, so an un-captioned trigger learns the **whole look**
and one token reproduces it. Keep only a **minimal category anchor**: `"a dwarf"`,
`"a tiefling woman"`. Naming the horns or the armor here would re-attach them to the
*words* instead of the trigger — the opposite of what you want for identity.

### 2. DESCRIBE AND VARY — keep it promptable at inference
Shot type / framing, view / angle, expression. These genuinely vary across the reference
array, and **naming them teaches the LoRA that identity is invariant to them** — so at
inference you can ask for any framing/expression and still get the character. This is the
slot that makes the LoRA *usable* in scenes.

### 3. DESCRIBE BECAUSE IT'S CONSTANT-BUT-UNWANTED — peel it off the trigger
The clean **neutral background** and the **soft even lighting**. This is the non-obvious
one and the reason this skill exists. Your references (from `flux-reference-angles`) are
uniformly clean studio shots. If you **don't** caption that context, it is constant across
the set with nothing else to attach to — so it binds to the **trigger**, and your
character comes out welded to a grey studio in every scene. Naming background + lighting in
**every** caption binds them to *those words* (controllable / removable at inference)
instead of the trigger. **This single discipline is what makes training on clean reference
output safe.** Caption what is *really* there — if the array's background is mid-grey, say
mid-grey.

## The view map (reference views)

The driver translates the `flux-reference-angles` `NN-<view>` filenames into the
framing + expression slots automatically:

| file | framing / view | expression |
|---|---|---|
| `00-front` | front portrait | neutral |
| `01-three-quarter-left` | head-and-shoulders three-quarter left | neutral |
| `02-three-quarter-right` | head-and-shoulders three-quarter right | neutral |
| `03-profile-left` | left profile | neutral |
| `04-profile-right` | right profile | neutral |
| `05-slight-high-angle` | front portrait, slight high angle | neutral |
| `06-slight-low-angle` | front portrait, slight low angle | neutral |
| `07-expression-neutral` | face close-up | neutral |
| `08-expression-determined` | face close-up | determined |
| `09-back-view` | back view | *(expression omitted)* |
| `10-full-body` | full body, standing | neutral |

You don't write these by hand for reference views — the driver composes them from the
profile + this map (deterministic, reproducible, no VLM needed; we already know the view
and the context). You only hand-write captions for **`--augment`** images, whose context is
real and varied.

## `--augment` images — caption the real context, then normalize

Augment images intentionally break the clean-studio uniformity (different lighting,
background, framing) to teach the LoRA that identity is separable from scene. Their context
is **real**, so:

1. **VIEW the image** (you are the visual judge — the contact sheet puts the seed first).
   Reject any drifted face: a bad training image poisons the LoRA, not just one pull.
2. Fill the slots with what you actually see — the real framing/view, the real expression,
   the **real** background and lighting (not the studio defaults). An auto-caption from a
   Comfy VLM node (JoyCaption / WD14) is a starting point, but its prose **always needs
   trimming** to this slot order and length.
3. Keep the same short, slot-ordered shape. Same template, real context filled in.

## Trigger token

Derived from the LoRA name `zimg-<char>[-<variant>]` → `zimg_<char>[_<variant>]`
(underscores, lowercase). It must be **non-dictionary** (the `zimg_` prefix guarantees it
won't fire from ordinary prompts) and **not already used** by another dataset (two LoRAs
sharing a trigger cross-contaminate). The resolved token lives in `dataset.json`; the
`.txt` files only ever contain the placeholder `[trigger]`. At train time ai-toolkit
substitutes the trigger word — so `lora-train` must be passed the **same** token and
ai-toolkit's `trigger_word` must be set.

## The one-line test

> Could I take this exact caption, change only the trigger, and have it describe a
> *different* character in the same studio? If yes, the caption is clean — identity lives
> in the trigger, context lives in the words. If the caption names a horn, a scar, or a
> breastplate, you've leaked identity into the words and weakened the switch.
