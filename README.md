# image-generator-nvidia

**Local image & video generation on the RTX 3080 Ti PC — Z-Image prompt → render →
curate, FLUX.1 Kontext photoreal refinement, and 1080p → 4K video upscaling.**

This repo hosts **five self-contained local-PC flows**, each with its own driver,
`preflight.py`, and Claude skills (most also ship a `fetch_models.py`):

| Flow | What it does | Skills |
|------|--------------|--------|
| **Z-Image** (repo root) | author Z-Image prompts for _The Road Beneath Dragon Wings_, then render + curate a best-of-N → A/B per shot | `image-prompt-cinematographer-v2`, `zimage-render-curator` |
| **[lora-dataset/](lora-dataset/README.md)** | turn a character's reference array into a **trainer-ready Z-Image LoRA dataset** — short, identity-clean `[trigger]` captions + a trigger token + manifest — so `lora-train` runs with zero prep | `zimage-lora-dataset` |
| **[lora-train/](lora-train/README.md)** | train per-character **Z-Image identity LoRAs** from the seed folders via Ostris **ai-toolkit** → `zimg-<char>.safetensors` for the render flow's `--use-loras` | `zimage-lora-setup`, `zimage-lora-train` |
| **[flux-kontext-refine/](flux-kontext-refine/README.md)** | turn existing image generations photoreal via **FLUX.1 Kontext**, preserving the subject | `flux-kontext-setup`, `flux-kontext-refine` |
| **[flux-reference-angles/](flux-reference-angles/README.md)** | turn one character seed into a **consistent multi-angle reference set** (front, 3/4, profile, expressions) via the FLUX.1 Kontext graph — the per-character array the render + LoRA flows pull from | `flux-reference-angles` (rides on `flux-kontext-setup`) |
| **[video-upscale/](video-upscale/README.md)** | **1080p → 4K** video via SDXL tile-refine + a chunked, resumable, audio-preserving driver | `video-upscale-setup`, `video-upscale` |

All skills live in `skills/` (mirrored to `tools/` for PC install); auto-suggest triggers
are in `skills/skill-rules.json`. Set `IMAGE_GEN_NVIDIA_REPO` to this repo's root on the PC
so the skills can locate their scripts without searching. The Z-Image flow is documented
below; the other two each have their own README.

---

## Z-Image flow

The Z-Image flow owns the full **local PC** loop for the Z-Image model:

1. **Write the prompts** — the `image-prompt-cinematographer-v2` skill turns a
   chapter into `image-prompts.zimage.md` (one natural-language prompt per shot).
2. **Render + curate** — `zimage_curate.py` (driven by the `zimage-render-curator`
   skill as the visual judge) renders a **best-of-N** per shot against the PC's
   local **ComfyUI**, the judge **picks the best two**, those two are **upscaled**,
   and one is assigned **A (hero)** and one **B (alternate)**.

> **Scope note.** This is the **interactive, one-chapter-at-a-time, local PC**
> pipeline. The *same* best-of-N → 2-best → upscale → A/B flow run on a **rented
> cloud pod over ALL chapters at once** (with push/pull plumbing) is a **separate
> repo: `cloud-image-batch-generator`**. It does not import this one.
>
> The **SDXL + IP-Adapter** path (the `generate.py` IP-Adapter seed pipeline and
> `image-prompts.cinema.md`) lives in its own SDXL/Mac repo. GPT-oriented painterly
> title-page prompts (`image-prompt-designer`, `image-prompts.md`) are also out of
> scope here.

---

## The target model

- **Checkpoint:** `eventHorizon_zitV30.safetensors` — a **Z-Image Turbo** merge.
- **Where it runs:** the author's **RTX 3080 Ti PC**, serving a local **ComfyUI**
  (point the driver at it with `--comfy-url`, default `http://127.0.0.1:8188`; over
  the LAN or an SSH tunnel works too).
- **Why Z-Image prompts differ from SDXL.** Z-Image is a DiT with a strong
  LLM-style text encoder. Each shot is **ONE flowing natural-language paragraph
  (~80–250 words)** — **no** comma tag-soup, **no** `(token:1.3)` weight syntax.
  Turbo runs at **CFG 1 and ignores the negative field**, so **exclusions are
  written inline** at the end of the prompt (`No text, no watermark, no extra
  figures.`). That is why authoring uses **cinematographer-v2** (`zimage.md`),
  distinct from the SDXL cinematographer (`cinema.md`).

## Character consistency (and the role of seed images)

On Z-Image, identity comes from **per-character Z-Image LoRAs** (primary) and/or
the **Z-Image IP-Adapter reference** node (fallback) — **NOT** the SDXL IP-Adapter.
Until a character's LoRA is trained, the **prose carries the identity**, so each
shot weaves the canonical look into the paragraph.

The **seed-image folders** (`samples/seed-images/<Character>/`) are still essential:
during curation they are the **identity yardstick** the visual judge holds each
render against ("does this face/build match the canonical Charlie?"). One sample
folder is included; the live ones are the full set under the POC.

---

## Folder map

```
image-prompts-zimage-pc/
  README.md  PLAN.md  DESIGN-DECISIONS.md
  zimage_curate.py        # the render/curate driver (render | upscale | assign)
  preflight.py            # offline check: parse prompts + resolve seed folders, render nothing
  generate.py             # imported by the two scripts above (Comfy client + prompt/seed helpers)
  skills/
    image-prompt-cinematographer-v2/   # writes image-prompts.zimage.md
    zimage-render-curator/             # the visual judge: picks best-of-N, the 2, and A/B
  tools/                  # cross-machine install mirror of the two skills (copy to ~/.claude/skills on the PC)
    image-prompt-cinematographer-v2/
    zimage-render-curator/
  samples/
    image-prompts.zimage.md            # one real prompt file (Book 1, Chapter 8)
    seed-images/Charlie/               # one per-character seed folder (the identity yardstick)
    candidates-layout/                 # placeholder example of the best-of-N + A/B on-disk shape
```

`skills/` and `tools/` hold the **same two skills**. `skills/` documents what this
repo does; `tools/` is the **install source** — copy those two folders into
`~/.claude/skills/` on whatever machine you run from.

---

## The loop, end to end

### 1. Author the prompts — `image-prompt-cinematographer-v2`

Run the skill against a chapter. It grounds every shot in `world/` canon, repo
memory, and the chapter-accurate state of each character/weapon/threat, then writes
**5–7 shots** to `Generated Images/<chapter>/image-prompts.zimage.md`. Each shot is:

- a single ~80–250-word **natural-language prompt** (exclusions inline),
- **character anchors** (which LoRA / seed folder anchors which figure, at what
  weight), and
- **Z-Image settings** (`CFG 1 · 8–12 steps · euler / simple · WIDTHxHEIGHT`).

See `samples/image-prompts.zimage.md` for the exact format (Book 1, Chapter 8 —
"The Kobold Who Wanted Wings", 9 shots).

### 2. Render / curate — `zimage_curate.py` + `zimage-render-curator`

The driver does the **pixels**; the skill (Claude as **visual judge**, holding the
seed images as the yardstick) does the **picking**. Three subcommands:

| subcommand | what it does | key args |
|---|---|---|
| **`render`**  | for every shot, render N candidates (default **10**) into `_candidates/shotNN/cand_NN.png` and build a labelled contact sheet `_contact.png` | `--chapter`, `--comfy-url`, `--candidates`, `--only N`, `--dry-run` |
| **`upscale`** | upscale the judge's shortlisted picks for one shot through the in-code Z-Image upscale graph (→ `up_cNN.png`) | `--chapter`, `--shot`, `--picks 4,9`, `--upscale-model`, `--refine` |
| **`assign`**  | copy the chosen two to the chapter folder as `shotNN_A.png` (hero) / `shotNN_B.png` (alternate) and record it in `_candidates/candidates.json` | `--chapter`, `--shot`, `--A 9`, `--B 4` |

(The PLAN calls these "generate / upscale / assign" — `render` **is** the generate
step.)

**Two graph sources, both supported:**
- **in-code default** — a standard Z-Image graph built in the driver
  (`eventHorizon_zitV30`, CFG 1, 8–12 steps, euler/simple). Works with no external
  file. **This is the default.**
- **exported ComfyUI "Save (API Format)" JSON** via `--gen-workflow` /
  `--upscale-workflow PATH` — load your tuned workflow and the driver patches the
  prompt / seed / size / checkpoint (gen) or input image (upscale) into it for an
  exact-match render. See `skills/zimage-render-curator/reference/comfyui-zimage-setup.md`.

### Sample walkthrough

All scripts default their **content root** to the bundled `samples/` tree, so the
sanity checks below run out of the box with no manuscript checkout. Point at the
real book with `--content-root "/path/to/RoadBeneathDragonsWings/Generated Images"`
(or the `IMG_CONTENT_ROOT` env var); then `--chapter` is a path **relative to that
content root** (e.g. `"Book 1/Chapter 08 - …"`).

```bash
# 0a. offline sanity check on the BUNDLED SAMPLE (no args needed) — parses prompts,
#     resolves seed folders, renders nothing
python preflight.py

# 0b. dry-run the curate driver against the bundled sample (one shot file)
python zimage_curate.py render --chapter samples/image-prompts.zimage.md --dry-run

# --- against your real manuscript, add --content-root (chapters resolve under it) ---

# 0. (optional) offline sanity check over the whole book
python preflight.py --content-root "/path/to/RoadBeneathDragonsWings/Generated Images"

# 1. dry-run: build + dump the API graph for every shot, generate nothing
python zimage_curate.py render \
    --content-root "/path/to/RoadBeneathDragonsWings/Generated Images" \
    --chapter "Book 1/Chapter 08 - The Kobold Who Wanted Wings" --dry-run

# 2. render 10 candidates per shot against the PC's ComfyUI
python zimage_curate.py render \
    --chapter "Book 1/Chapter 08 - The Kobold Who Wanted Wings" \
    --comfy-url http://127.0.0.1:8188 --candidates 10
#    -> _candidates/shot08/cand_01.png … cand_10.png + _contact.png

#    The zimage-render-curator skill now eyeballs the contact sheet against the
#    seed images and shortlists the best two — say candidates 4 and 9.

# 3. upscale the judge's two picks for shot 8
python zimage_curate.py upscale \
    --chapter "Book 1/Chapter 08 - The Kobold Who Wanted Wings" \
    --comfy-url http://127.0.0.1:8188 --shot 8 --picks 4,9
#    -> _candidates/shot08/up_c04.png , up_c09.png

# 4. assign A (hero) and B (alternate) from the upscales
python zimage_curate.py assign \
    --chapter "Book 1/Chapter 08 - The Kobold Who Wanted Wings" --shot 8 --A 9 --B 4
#    -> shot08_A.png (hero) , shot08_B.png (alternate) in the chapter folder
```

`samples/candidates-layout/` is a placeholder (empty-file) mirror of exactly this
on-disk shape — see its own `README.md`.

---

## Requirements

- A running **ComfyUI** with the **`eventHorizon_zitV30.safetensors`** checkpoint
  on the 3080 Ti PC.
- Python with `requests` and `pillow` (`pip install --break-system-packages
  requests pillow` if needed). This is the **native** path — plain `python`, no
  Docker.

### Content root (flattened layout)

`generate.py`, `zimage_curate.py`, and `preflight.py` resolve every chapter and
seed folder against a single **content root** — a `Generated Images/` tree that
mirrors the manuscript's chapters, with per-character seeds under
`<content-root>/seed images/<Character>/`. It is chosen, in order, by:

1. the `--content-root` flag, else
2. the `IMG_CONTENT_ROOT` environment variable, else
3. the bundled `samples/` directory (the default — so everything runs out of the box).

Both the spaced `seed images/` (real manuscript) and hyphenated `seed-images/`
(this repo's sample) layouts are accepted. For a real render, point the content
root at your manuscript's `Generated Images/`; `--chapter` is then a path relative
to it (e.g. `"Book 1/Chapter 08 - …"`), or an explicit path to a `.zimage.md` file.

---

## See also

- `PLAN.md` — the build guide this repo was assembled from.
- `DESIGN-DECISIONS.md` — why Z-Image authoring/render is split this way, and what
  was deliberately left out.
- `cloud-image-batch-generator` (separate repo) — the same flow on a rented pod,
  batched over all chapters.
