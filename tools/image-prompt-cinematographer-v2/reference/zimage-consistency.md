# Z-Image character consistency

The hardest difference from v1. SDXL's `ComfyUI_IPAdapter_plus` seed-folder
IP-Adapter **does not work on Z-Image** — it is architecture-specific. Z-Image has
two consistency paths, and this skill writes anchors that support both.

## The two mechanisms

| | What | Strength | Cost |
|---|---|---|---|
| **Per-character Z-Image LoRA** (primary) | A small LoRA trained on a character's seed images, loaded per shot. | **Strong identity lock** — the right path for a whole book. | One training pass per character (their seed folder is the dataset). Tools: ai-toolkit, or in-ComfyUI trainers (e.g. `comfyUI-Realtime-Lora`, which supports Z-Image). |
| **Z-Image IP-Adapter reference** (fallback) | The newer Z-Image IP-Adapter node, fed a reference image. | **Looser — more style/feel than face-lock.** Zero training. | Reuses the existing `seed images/<Char>/` images. |
| **Text only** (always on) | The canonical look written into the prompt prose. | Weak alone, essential as the base layer. | Free. At CFG 1 the text matters a lot — never skip it. |

**Recommendation for the book:** train per-character LoRAs for the **leads who
recur most** (Gilbert, Charlie — and Dossi/Oolong/Skwerker close behind; see
preflight counts), and use the Z-Image IP-Adapter reference for incidental/background
characters. Until a LoRA exists, lean on the **text** and the IP-Adapter fallback.

## The anchor block this skill writes

Per present character, one line — so whichever backend the author wires up can
consume it:

```text
**Character anchors:**
- Gilbert — LoRA `zimg-gilbert` @ 0.8   ·   fallback Z-Image IP-Adapter `seed images/Gilbert/` @ 0.6   ·   lead
- Charlie — LoRA `zimg-charlie` @ 0.7   ·   fallback Z-Image IP-Adapter `seed images/Charlie/` @ 0.55
```

- **LoRA name convention:** `zimg-<character>` (lowercase). Skwerker per stage:
  `zimg-skwerker-pre-skyreach`, `-post-skyreach`, `-post-tomb`, `-transformed`,
  `-aftermath`, `-ironbgreen` — mirroring the SDXL stage folders.
- **Fallback folder:** the **same `seed images/<Char>/` folders** the SDXL pipeline
  already uses — they double as the Z-Image IP-Adapter reference set and as the
  LoRA training dataset. No new seed assets required.
- **Weights:** LoRA ~0.7–0.85 (lower if it fights the scene); IP-Adapter reference
  ~0.5–0.65 (it's loose — don't crank it expecting a face-lock).
- **lead** = the character whose identity matters most in the frame; give them the
  strongest anchor and the clearest prose placement.

## Multi-character framing (no attention masks here)

v1 used rectangular IP-Adapter attention masks per region. Z-Image has no
equivalent in this setup — **separation comes from the prose** ("on the left…",
"at his shoulder…", "in the background…") plus per-character LoRAs at modest
weight. Keep casts legible; for a crowded beat, foreground 2–3 named characters and
let the rest be described, not anchored.

## Skwerker (growth stages)

Skwerker is multiple identities. Anchor each shot to the **chapter-correct stage**
(stage folder + matching `zimg-skwerker-<stage>` LoRA), exactly as the SDXL
pipeline does. No dragon-tells / human-size before the Ch-39 transformation. The
base `seed images/Skwerker/` is his smallest Book 1 form.

## Honest expectation

Out of the box (text + Z-Image IP-Adapter, no LoRAs), identity will be **looser**
than v1's SDXL IP-Adapter across 200+ shots. For book-grade consistency, the LoRA
pass is not optional — budget it as the Z-Image equivalent of "pre-seeding the
characters." The seed folders you already curated are the training data, so the
work is training, not new art.
