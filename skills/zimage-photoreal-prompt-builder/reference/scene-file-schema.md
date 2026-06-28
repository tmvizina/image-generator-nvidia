# Per-scene file schema + driver contract

Each scene becomes its own file so it can be re-rendered in isolation. The file is
**driver-compatible**: it holds exactly one `### Shot` block in the format
`zimage_curate.py`'s `parse_shots()` already understands, so the driver renders it
with no special mode.

## Location & name

```
RoadBeneathDragonsWings/
  Nvidia Flux Prompt/
    <Chapter>/
      seed-images.json            <- the decoupled seed map (already exists)
      scene-01-<slug>.md          <- one file per scene (this skill writes these)
      scene-02-<slug>.md
      scene-04-<slug>-hero.md     <- the hero scene carries a -hero suffix
      _candidates/                <- created by the render driver, not here
```

- `<Chapter>` matches the folder name in all three trees (`Generated Images/Book 1/…`,
  `Nvidia Flux Prompt/…`). They already line up.
- `NN` = the source `### Prompt N` number, zero-padded. Slug = title, lowercased,
  non-alphanumerics → hyphens.

## File body (exactly one shot)

```text
### Shot NN — <title>   ·   <aspect>   ·   <WIDTH×HEIGHT>

**Prompt:**
<one natural-language photoreal paragraph, exclusions inline, NO seed filenames>

**Character anchors:**
- <Name> — LoRA `zimg-<name>` @ ~0.8   ·   seed via seed-images.json   ·   <lead | background>
- <Name> — LoRA `zimg-<name>` @ ~0.7   ·   seed via seed-images.json   ·   background

**Z-Image settings:** CFG 1 · 8–12 steps · sampler euler / scheduler simple · <WIDTH×HEIGHT> · no negative prompt

Identity note: <only if a present character has a null seed>
```

## How the driver consumes it (what each part maps to)

`zimage_curate.py` parses this with the **same** functions used for a multi-shot
`image-prompts.zimage.md`:

- `### Shot NN — title · aspect · W×H` → `num`, `label`, and the `W×H` sets the
  render resolution (`parse_res`).
- `**Prompt:**` → the positive CLIP text (the only prompt; the negative is empty
  because CFG 1 ignores it).
- `**Character anchors:**` → `parse_anchors`. It reads the **LoRA name** (`zimg-…`)
  and `@` weight and the `lead|background` role. With `--use-loras` each becomes a
  `LoraLoader`. It deliberately finds **no** ``seed images/<Char>/`` backtick, so no
  seed folder is coupled here.
- `**Z-Image settings:**` → steps / cfg / sampler / scheduler (`parse_settings`).

### Seeds are read from JSON, not the file

At render time the driver loads the **sibling `seed-images.json`** (or `--seed-json
PATH`) and resolves each character's seed under the content root's `seed images/`.
This is what keeps the prose decoupled:

- A character mapped to a **filename** → that single seed file is uploaded (used by a
  Z-Image IP-Adapter node when `--ip-node <Class>` is set).
- A character mapped to **null** → skipped; identity is whatever the prose + any LoRA
  provide.
- No `seed-images.json` present (e.g. a legacy `image-prompts.zimage.md`) → the driver
  falls back to any ``seed images/<Char>/`` folder named in the anchors. Backward
  compatible.

## Render commands

One scene (targeted), best-of-10, with LoRAs:

```bash
python image-generator-nvidia/zimage_curate.py render \
  --chapter "<repo>/Nvidia Flux Prompt/<Chapter>/scene-04-<slug>-hero.md" \
  --content-root "<repo>/Generated Images" \
  --comfy-url http://127.0.0.1:8188 --candidates 10 --use-loras
```

Whole chapter (every scene file), as a shell loop:

```bash
for f in "<repo>/Nvidia Flux Prompt/<Chapter>"/scene-*.md; do
  python image-generator-nvidia/zimage_curate.py render \
    --chapter "$f" --content-root "<repo>/Generated Images" \
    --comfy-url http://127.0.0.1:8188 --candidates 10 --use-loras
done
```

Then `upscale --shot NN --picks a,b` and `assign --shot NN --A x --B y` exactly as in
the main README; the candidates/ledger live under the scene file's own folder.

## Validation checklist (before you report done)

- [ ] Exactly one `### Shot NN` block per file; NN matches the source Prompt number.
- [ ] `**Prompt:**`, `**Character anchors:**`, `**Z-Image settings:**` all present.
- [ ] No seed filename anywhere in the prose or anchors; no `seed images/<Char>/`
      backticks in the anchors.
- [ ] No painterly/book-cover Style line survived; the realism close is photoreal.
- [ ] Header `W×H` matches the aspect and appears again in the settings footer.
- [ ] Every `characters_present` (non-null) appears in the prompt or is intentionally
      off-frame; null-seed characters have an `Identity note:`.
- [ ] (Optional) `python zimage_curate.py render --chapter <file> --content-root
      "<repo>/Generated Images" --dry-run` parses it and builds a graph.
