# DESIGN DECISIONS — Image Prompts / Seed Images — Z-Image (PC local)

Persisted rationale. Not build steps.

## Confirmed scope decision
The author chose "local repos render too": this repo holds the Z-Image prompt
authoring skill (cinematographer-v2) AND the local PC render/curate driver
(`zimage_curate.py` + `zimage-render-curator`). The rented-pod batch flow is a
separate repo (cloud-image-batch-generator).

## Local PC vs cloud pod — the key distinction
- THIS repo: `eventHorizon_zitV30` (Z-Image Turbo) on the author's **RTX 3080 Ti PC**,
  driving the PC's local ComfyUI. Interactive, one-chapter-at-a-time render + curate.
- cloud-image-batch-generator: the SAME best-of-N → 2-best → upscale → A/B flow but on
  a **rented pod**, with push/pull plumbing, run over ALL chapters at once. That repo
  reimplements the flow for the pod; it does not import this repo.

## Why Z-Image prompts differ from SDXL
Z-Image is a DiT with a strong LLM text encoder: ONE natural-language prompt per shot
(~80–250 words), no tag-soup, no weight syntax, exclusions written inline because
Turbo runs at CFG 1 and ignores a negative field. That's why authoring uses
cinematographer-v2 (zimage.md), distinct from the SDXL cinematographer (cinema.md).

## Character consistency
Z-Image uses per-character LoRAs (primary) and/or the Z-Image IP-Adapter reference
(fallback) — NOT the SDXL IP-Adapter. Seed-image folders still serve as the visual
judge's identity yardstick during curation.

## Curation flow (what zimage_curate.py + the curator skill do)
generate best-of-N (default 10) into `_candidates/shotNN/` → judge shortlists the best
two → upscale the two → assign A (hero) and B (alternate). The driver does pixels; the
skill (visual judge) does the picking.

## Deliberately left out
- SDXL authoring/render → SDXL/Mac repo.
- Cloud-pod batch → cloud-image-batch-generator.
- GPT designer/refiner skills and `image-prompts.md`.
- Full Generated Images tree — samples only.

## Changes applied during polish (2026-06-20)
Harmonized this repo's drivers onto the SDXL/Mac repo's `--content-root` pattern so
they run out of the box (previously they hardcoded `REPO_ROOT/"Generated Images"`).
- `generate.py` — added `DEFAULT_CONTENT_ROOT = <script dir>/samples`, mutable
  `GENERATED`/`SEED_ROOT`, `resolve_content_root()` and `set_roots()`; made
  `char_folder()` accept the spaced (`seed images/`) or hyphenated (`seed-images/`)
  prefix and resolve against `SEED_ROOT` (so the bundled hyphenated sample is found).
- `zimage_curate.py` — added `--content-root` to every subcommand (render/upscale/
  assign), call `G.set_roots(G.resolve_content_root(...))` in `main()`, and made
  `resolve_zimage_md()` return resolved (absolute) paths so the candidates ledger's
  `relative_to(GENERATED)` no longer crashes on a relative `--chapter`.
- `preflight.py` — was the SDXL preflight (globbed `image-prompts.cinema.md`, parsed
  with the cinema parser). Rewritten for Z-Image: globs `image-prompts.zimage.md`,
  parses via `zimage_curate.parse_shots` (anchors, not cinema refs), and treats a
  missing seed folder as a *warning* when the character has a LoRA fallback, a
  *blocker* only when it has neither LoRA nor seeds. Added `--content-root`.
- Verified: all three compile; `preflight.py` runs with no args against the sample
  (finds Charlie's seed via the hyphen-aware `char_folder`); `zimage_curate render
  --chapter samples/image-prompts.zimage.md --dry-run` builds graphs and renders
  nothing.

## Open questions
- Whether the in-code Z-Image graph or an exported ComfyUI "Save (API Format)" JSON is
  the default workflow. POC supports both (`--gen-workflow` / `--upscale-workflow`).
  Keep the in-code graph as default; document the exported-JSON override in the README.
