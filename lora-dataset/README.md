# lora-dataset

Turn a character's curated **reference array** — the per-character
`seed images/<Char>[-<variant>]/NN-<view>.png` folder produced by
[`flux-reference-angles`](../flux-reference-angles/README.md) — into a **complete,
trainer-ready Z-Image LoRA dataset**: normalized images **plus one short,
identity-clean `.txt` caption per image**, a trigger token, a default caption, and a
`dataset.json` manifest. After this, [`lora-train`](../lora-train/README.md) can run a
`zimg-<char>[-<variant>]` LoRA with **zero further prep**.

**The captions are the real deliverable.** They are what keep the trigger a clean
identity *switch* instead of a "studio-background-forever" filter.

**Dataset + captions only.** It does NOT train LoRAs (that's `lora-train/`), does NOT
render scenes (that's `zimage_curate.py`), and by DEFAULT does NOT generate new images
— `--augment` is opt-in and delegates to the existing generators.

```
lora-dataset/
  zimage_lora_dataset.py        driver — reference folder -> captions + manifest + trigger
  preflight.py                  offline check (Comfy only if --augment)
  caption-profiles.example.json example per-character/variant profiles
```

## Where it sits in the pipeline

```
flux-reference-angles  ->  seed images/<Char>[-<variant>]/NN-<view>.png   (clean, identity-locked array)
        ->  lora-dataset   (THIS: normalize + caption + manifest + trigger)
        ->  lora-train     ->  zimg-<char>[-<variant>]  LoRA
        ->  zimage_curate   (scene generation with the LoRA + IP-Adapter)
```

One variant in = one canonical look = one trigger = one LoRA. Variant separation is by
**trigger / LoRA**, not by caption (mirrors `lora-train`'s `zimg-<char>-<variant>`).

## Why Z-Image captioning is its own discipline (do NOT reuse Flux/SDXL habits)

Z-Image + Ostris ai-toolkit reward **short, literal, consistent** captions. Verbose
natural-language paragraphs (the Flux.2 style) cause *accidental binding*: a haircut,
the background, the studio lighting get soldered into the trigger. So every caption is
a handful of consistent comma-clauses in a **fixed slot order**, never a sentence:

```
[trigger], <category>, <framing/view>, <expression>, <background>, <lighting>
```

The whole game is **which attributes you name vs omit**:

| bucket | what | why |
|---|---|---|
| **OMIT** | the face/identity, the signature canonical features (horns + skin, beaded beard + spectacles), the variant's defining outfit | constant within a variant dataset, so an un-captioned trigger learns the **whole look** and one token reproduces it. Keep only a minimal category anchor ("a dwarf"). |
| **DESCRIBE & VARY** | shot/framing, view/angle, expression | naming them teaches the LoRA identity is **invariant** to them → stays promptable at inference. |
| **PEEL OFF** | the clean **neutral background** + **soft even lighting** | the non-obvious one. Your references are uniformly clean studio shots; if you DON'T caption that context the trigger welds the character to a studio. Naming background + lighting in **every** caption binds them to the words (removable at inference) instead of the trigger. **This single discipline is what makes training on the clean `flux-reference-angles` output safe.** |

Captions are technically optional on Z-Image (a unique trigger alone can imprint a
subject), but for a clean on/off switch we provide **captions AND a trigger**.

**The `[trigger]` mechanism.** Every `.txt` contains the literal token `[trigger]`;
ai-toolkit substitutes the configured trigger word at train time. The token is never
hardcoded into captions. The resolved trigger is recorded in `dataset.json` so
`lora-train` passes the same one.

## The view map

Translates the `flux-reference-angles` view codes → the framing/view + expression slots:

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
| `09-back-view` | back view | *(omitted)* |
| `10-full-body` | full body, standing | neutral |

A non-canonical filename captions as a neutral front portrait. `--augment` images have
**real, varied** context — caption them accurately (the skill VIEWs each, or an optional
Comfy VLM node), then normalize to this exact slot order.

## The caption profile

Authored once per character/variant (mirrors `seed-images.json` conventions). Resolved,
in order: `--profile <path>` → a sibling `caption-profiles.json` → a per-folder
`caption.json` → else **scaffolded for review**.

```json
{
  "character": "Gilbert",
  "variant": "plate",
  "trigger": "zimg_gilbert_plate",
  "category": "a dwarf",
  "reinforce": [],
  "constant_context": {
    "background": "plain neutral grey studio background",
    "lighting": "soft even lighting"
  }
}
```

`caption(img) = [trigger], category, *reinforce, viewmap[view].framing,
viewmap[view].expression, background, lighting`. Deterministic, reproducible,
parse-clean — **no VLM needed for the canonical reference views** (we already know the
view + context). Explicit CLI flags (`--category`/`--trigger`/`--background`/`--lighting`)
override the file. `reinforce` is **empty by default** — only add a feature that keeps
vanishing (it repeats every caption and costs a clause).

## Run

```bash
# 0. offline preflight — folder resolves, profile valid, trigger clean
python preflight.py --character Gilbert --variant plate \
    --content-root "/path/.../Generated Images"

# 1. dry-run — print every caption + the trigger, write nothing
python zimage_lora_dataset.py --character Gilbert --variant plate \
    --content-root "/path/.../Generated Images" --dry-run

# 2. Path A (default) — caption the reference array IN PLACE; lora-train reads it unchanged
python zimage_lora_dataset.py --character Gilbert --variant plate \
    --content-root "/path/.../Generated Images" --category "a dwarf"

# 2b. Path B — a dedicated normalized split (keeps the IP-Adapter array pristine)
python zimage_lora_dataset.py --character Charlie \
    --content-root "/path/.../Generated Images" --normalize --out "lora datasets/zimg-charlie"

# 2c. broaden generalization with varied-context images you already curated
python zimage_lora_dataset.py --character Charlie \
    --content-root "/path/.../Generated Images" --augment "/path/to/varied-shots"
```

## What "the dataset" is — two paths

- **Path A (default, identity-strongest, zero extra renders):** the kept
  `NN-<view>.png` files in the reference folder ARE the dataset; `00-front.png` is the
  anchor and stays in. Relies entirely on the captioning discipline above to keep the
  character promptable in scenes. Captions land **in place**, so `lora-train` runs with
  no path change. (Sidecar `.txt` is harmless to `zimage_curate`'s IP-Adapter, which
  only loads images.)
- **Path B (`--augment`, recommended for scene-heavy casts):** the reference array PLUS
  a small set of **varied-context** images (different lighting/background/framing) that
  teach the LoRA identity is separable from scene. Curate against the seed (drift kills
  identity). **12–25 images total is the sweet spot; past ~50 is diminishing returns.**

## Image normalization — don't fight the bucketer

ai-toolkit buckets to 512/768/1024 and caches latents, so heavy pre-resizing is
unnecessary and the Kontext references are already ~clean 1024. **Default: copy/caption
in place.** `--normalize` emits face-centered `--size` (default 1024) square copies to
`--out` for when framing is inconsistent or you want the IP-Adapter reference folder kept
pristine. It **never** resizes the reference array in place.

## Output

- **Default (Path A):** `NN-<view>.txt` sidecars + `dataset.json` + `default_caption.txt`
  written INTO `seed images/<Char>[-<variant>]/`.
- **`--normalize`/`--out`:** a dedicated `lora datasets/zimg-<char>[-<variant>]/` with
  normalized images + captions + manifest. The driver prints the `lora-train --seed-dir`
  command to repoint at it.
- Resumable: existing `.txt` is skipped unless `--force` (which re-captions and prints a
  diff). `--dry-run` prints captions + the trigger and writes nothing.

## Hand-off to lora-train

Because this **supplies captions + a trigger**, train with captions ON:

```bash
python ../lora-train/train_zimage_lora.py --character Gilbert --stage plate \
    --content-root "/path/.../Generated Images" \
    --caption-mode files --trigger zimg_gilbert_plate
```

- `--caption-mode files` makes `lora-train` use these `.txt` instead of a bare token.
- **It copies captions verbatim and does not itself substitute `[trigger]`** — make sure
  ai-toolkit's `trigger_word` is set (the Job-panel field, or the config) so `[trigger]`
  resolves to the recorded token. Do **not** enable "trigger-only / unload TE".
- Enable resolution buckets 512/768/1024 (16–24 GB) or 512/768 (low VRAM); Cache Latents
  ON. `default_caption.txt` is the fallback for any image missing a `.txt`.
- Character LoRA: ~1,500–2,500 steps; watch the fixed-seed samples and stop when identity
  stabilizes (small sets overfit early). These are `lora-train`'s call.

## Notes

- The seed/reference is **ground truth** — never caption a feature the images don't show;
  honor campaign-pending (don't caption a future-canon look).
- One canonical look per dataset. A different outfit is a different `--variant` from a
  different reference set (matches `flux-reference-angles`).
- Native path: plain `python`, no Docker. Comfy is only touched by `--augment` VLM
  auto-caption — the default path is fully offline.

## See also

- [`../flux-reference-angles/README.md`](../flux-reference-angles/README.md) — produces the reference array this consumes.
- [`../lora-train/README.md`](../lora-train/README.md) — the `seed images/<Char>/` convention, `zimg-<char>-<variant>` naming, and the ai-toolkit Z-Image settings this dataset matches.
- `../zimage_curate.py` — the render/curate loop the trained LoRA feeds.
