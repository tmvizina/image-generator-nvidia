#!/usr/bin/env python3
"""
zimage_lora_dataset.py — turn a character's curated **reference array** (the
per-character `seed images/<Char>[-<variant>]/` folder produced by
`flux-reference-angles`) into a COMPLETE, TRAINER-READY **Z-Image LoRA dataset**:
normalized images + one short, identity-clean `.txt` caption per image, a trigger
token, a default caption, and a `dataset.json` manifest — so `lora-train` can run a
`zimg-<char>[-<variant>]` LoRA with zero further prep.

This builds and captions datasets only. It does NOT train LoRAs (that's
`lora-train/train_zimage_lora.py`), does NOT render scenes (that's
`zimage_curate.py`), and by DEFAULT does NOT generate new images — `--augment` is
opt-in and ingests/curates varied-context images you point it at.

Why Z-Image captioning is its own discipline (do NOT reuse Flux/SDXL habits)
---------------------------------------------------------------------------
Z-Image + Ostris ai-toolkit reward SHORT, LITERAL, CONSISTENT captions. Verbose
natural-language paragraphs (the Flux.2 style) cause *accidental binding*: a
haircut, the background, the studio lighting get soldered into the trigger. So
every caption here is a handful of consistent comma-clauses in a FIXED slot order,
never a sentence:

    [trigger], <category>, <framing/view>, <expression>, <background>, <lighting>

The whole game is WHICH attributes you name vs omit:
  * OMIT  — identity/signature/outfit (the trigger absorbs them; they are constant
            within a variant dataset, so an un-captioned trigger learns the whole
            look and one token reproduces it). Keep only a minimal category anchor.
  * VARY  — framing/view/expression: naming them teaches the LoRA identity is
            invariant to them, keeping the character promptable at inference.
  * PEEL  — the clean neutral background + soft even lighting: your references are
            uniformly clean studio shots, so if you DON'T caption that context the
            trigger welds the character to a studio. Naming background + lighting in
            EVERY caption binds them to the words (removable at inference) instead
            of the trigger. This is the single discipline that makes training on the
            clean `flux-reference-angles` output safe.

The literal token `[trigger]` is written into every `.txt`; ai-toolkit substitutes
the configured trigger word at train time. The token is NOT hardcoded into captions.

Where it sits in the pipeline
-----------------------------
    flux-reference-angles  ->  seed images/<Char>[-<variant>]/NN-<view>.png
        ->  THIS (normalize + caption + manifest + trigger)
        ->  lora-train      ->  zimg-<char>[-<variant>]  LoRA
        ->  zimage_curate    (scene generation with the LoRA + IP-Adapter)

One variant in = one canonical look = one trigger = one LoRA.

Native path: plain `python`, no Docker. Point `--comfy-url` at the 3080 Ti ComfyUI
only when `--augment` actually renders/captions through Comfy.

Examples
--------
    # Path A (default): caption the reference array in place, ready for lora-train
    python zimage_lora_dataset.py --character Gilbert --variant plate \
        --content-root "/path/.../Generated Images"

    # preview: print the captions + trigger, write nothing
    python zimage_lora_dataset.py --character Gilbert --variant plate \
        --content-root "/path/.../Generated Images" --dry-run

    # Path B: a dedicated normalized dataset split (keeps the IP-Adapter array pristine)
    python zimage_lora_dataset.py --character Charlie \
        --content-root "/path/.../Generated Images" --normalize --out "lora datasets/zimg-charlie"

    # broaden generalization with varied-context images you already have
    python zimage_lora_dataset.py --character Charlie \
        --content-root "/path/.../Generated Images" --augment "/path/to/varied-shots"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

# Force UTF-8 so en-dashes / ✓ / ✗ don't crash a cp1252 Windows console.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
# Reuse the trainer's resolvers + naming so this dataset matches lora-train EXACTLY,
# and the curator's seed loader for sanity. Both are optional — local fallbacks below.
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "lora-train"))
try:
    import train_zimage_lora as T  # noqa: E402  (resolve_seed_dir, list_images, lora_name)
except Exception:  # pragma: no cover - the local fallbacks keep us self-contained
    T = None

VALID_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CAPTION_EXT = ".txt"
TRIGGER_PLACEHOLDER = "[trigger]"

# Default clean-reference context to ALWAYS caption (bucket 3 — "PEEL"). These mirror
# what flux-reference-angles actually bakes into the array: "Plain neutral mid-grey
# studio background, soft even lighting". Caption what is REALLY in the picture.
DEFAULT_BACKGROUND = "plain neutral grey studio background"
DEFAULT_LIGHTING = "soft even lighting"

# ---------------------------------------------------------------------------
# view map — translates the flux-reference-angles view codes into the
# framing/view + expression slots. (framing, expression|None)
# ---------------------------------------------------------------------------
VIEW_MAP = {
    "front":                 ("front portrait",                       "neutral"),
    "three-quarter-left":    ("head-and-shoulders three-quarter left",  "neutral"),
    "three-quarter-right":   ("head-and-shoulders three-quarter right", "neutral"),
    "profile-left":          ("left profile",                         "neutral"),
    "profile-right":         ("right profile",                        "neutral"),
    "slight-high-angle":     ("front portrait, slight high angle",    "neutral"),
    "slight-low-angle":      ("front portrait, slight low angle",     "neutral"),
    "expression-neutral":    ("face close-up",                        "neutral"),
    "expression-determined": ("face close-up",                        "determined"),
    "back-view":             ("back view",                            None),
    "full-body":             ("full body, standing",                  "neutral"),
}
# canonical NN prefix -> slug (the flux-reference-angles filenames are NN-<slug>.png)
NN_TO_SLUG = {
    "00": "front", "01": "three-quarter-left", "02": "three-quarter-right",
    "03": "profile-left", "04": "profile-right", "05": "slight-high-angle",
    "06": "slight-low-angle", "07": "expression-neutral", "08": "expression-determined",
    "09": "back-view", "10": "full-body",
}


# ---------------------------------------------------------------------------
# content-root / seed-folder resolution (reuse the trainer; local fallback)
# ---------------------------------------------------------------------------
def _slug_variant(v: str) -> str:
    return re.sub(r"[^a-z0-9-]", "", v.strip().lower().replace(" ", "-")) if v else ""


def resolve_content_root(arg) -> Path:
    if T is not None:
        return T.resolve_content_root(arg)
    root = arg or os.environ.get("IMG_CONTENT_ROOT") or str(SCRIPT_DIR.parent / "samples")
    return Path(root).expanduser().resolve()


def seed_root(content_root: Path) -> Path:
    if T is not None:
        return T.seed_root(content_root)
    spaced = content_root / "seed images"
    hyphen = content_root / "seed-images"
    return spaced if spaced.is_dir() else (hyphen if hyphen.is_dir() else spaced)


def resolve_seed_dir(args) -> Path:
    """Explicit --seed-dir wins; else <seed-root>/<Character[-variant]>/.
    Identical to lora-train's resolver (variant maps to the trainer's `stage`)."""
    if args.seed_dir:
        return Path(args.seed_dir).expanduser().resolve()
    root = seed_root(resolve_content_root(args.content_root))
    name = args.character
    variant = _slug_variant(args.variant)
    if variant:
        name = f"{args.character}-{variant}"
    return (root / name).resolve()


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return [f for f in sorted(folder.iterdir())
            if f.suffix.lower() in VALID_EXT and not f.name.startswith("_")]


# ---------------------------------------------------------------------------
# naming — LoRA name (matches lora-train) + trigger token
# ---------------------------------------------------------------------------
def lora_name(args) -> str:
    """Filename stem lora-train installs / the render driver loads: zimg-<char>[-<variant>]."""
    stem = args.character.lower()
    variant = _slug_variant(args.variant)
    if variant:
        stem = f"{stem}-{variant}"
    return f"zimg-{stem}"


def derive_trigger(args, profile: dict | None = None) -> str:
    """Trigger token the LoRA binds identity to. Derived from the LoRA name:
    zimg-<char>[-<variant>]  ->  zimg_<char>[_<variant>]  (underscores, lowercase).
    Order of precedence: explicit --trigger, then the profile, then derived."""
    if args.trigger:
        return args.trigger.strip().lower()
    if profile and profile.get("trigger"):
        return str(profile["trigger"]).strip().lower()
    base = re.sub(r"[^a-z0-9]+", "_", args.character.strip().lower()).strip("_")
    variant = _slug_variant(args.variant)
    tok = f"zimg_{base}"
    if variant:
        tok += "_" + re.sub(r"[^a-z0-9]+", "_", variant).strip("_")
    return tok


# A small set of ordinary words a trigger should never collide with (it would then
# fire from ordinary prompts). The zimg_ prefix already guarantees non-dictionary;
# this only guards a hand-passed --trigger.
_COMMON_WORDS = {
    "man", "woman", "dwarf", "elf", "tiefling", "person", "character", "knight",
    "dragon", "portrait", "studio", "background", "lighting", "face", "front",
}


def validate_trigger(trigger: str, seed_search_root: Path, this_dir: Path) -> list[str]:
    """Return a list of WARNINGS (empty == clean). Checks: shape, non-dictionary,
    not already claimed by another dataset's manifest under the seed tree."""
    warns: list[str] = []
    if not re.fullmatch(r"[a-z0-9_]+", trigger or ""):
        warns.append(f"trigger '{trigger}' should be lowercase [a-z0-9_] only "
                     "(ai-toolkit binds identity to a clean token)")
    if len(trigger) < 4:
        warns.append(f"trigger '{trigger}' is very short — collision-prone")
    if trigger in _COMMON_WORDS or (trigger.isalpha() and trigger in _COMMON_WORDS):
        warns.append(f"trigger '{trigger}' is a dictionary word — it will fire from "
                     "ordinary prompts. Prefer the zimg_<char> form.")
    if not trigger.startswith("zimg"):
        warns.append(f"trigger '{trigger}' lacks the zimg prefix — harder to keep "
                     "non-dictionary and collision-free across the cast.")
    # collision: scan sibling dataset.json manifests under the seed tree
    for mf in seed_search_root.glob("*/dataset.json"):
        if mf.resolve().parent == this_dir.resolve():
            continue
        try:
            other = json.loads(mf.read_text(encoding="utf-8")).get("trigger")
        except Exception:
            continue
        if other and other == trigger:
            warns.append(f"trigger '{trigger}' is already used by {mf.parent.name} — "
                         "two LoRAs sharing a trigger cross-contaminate. Pick another.")
    return warns


# ---------------------------------------------------------------------------
# caption profile — authored once per character/variant (mirrors seed-images.json)
# ---------------------------------------------------------------------------
def _scaffold_profile(args) -> dict:
    """A draft profile to review. `category` cannot be inferred from a filename —
    it is left as a placeholder for the author/agent to set from world/ canon."""
    return {
        "character": args.character,
        "variant": _slug_variant(args.variant),
        "trigger": derive_trigger(args),
        "category": args.category or "a character",   # <- EDIT: species/sex anchor only
        "reinforce": [],                               # empty by default; trigger owns identity
        "constant_context": {
            "background": args.background or DEFAULT_BACKGROUND,
            "lighting": args.lighting or DEFAULT_LIGHTING,
        },
        "default_caption": None,   # filled by compose_default_caption() after load
    }


def load_profile(args, seed_dir: Path) -> tuple[dict, str]:
    """Resolve the caption profile, in order:
      1. --profile <path>   (a single-profile json, OR a multi-char map keyed by
         "Character" / "Character-variant")
      2. a sibling caption-profiles.json in the seed tree (multi-char map)
      3. a per-folder caption.json in the reference folder
      4. scaffold a draft (returns source='scaffold')
    Returns (profile_dict, source_label)."""
    key_variant = _slug_variant(args.variant)
    keys = [f"{args.character}-{key_variant}" if key_variant else args.character, args.character]

    def _from_map(data: dict):
        # accept {"profiles": {key: {...}}} or a flat {key: {...}} or a single profile
        table = data.get("profiles", data)
        if isinstance(table, dict):
            for k in keys:
                if k in table and isinstance(table[k], dict):
                    return table[k]
        # a single-profile file that already names this character
        if data.get("character", "").lower() == args.character.lower():
            return data
        return None

    # 1 + 2 + 3: explicit, then sibling map, then per-folder
    candidates = []
    if args.profile:
        candidates.append(Path(args.profile).expanduser())
    sroot = seed_root(resolve_content_root(args.content_root))
    candidates += [sroot / "caption-profiles.json",
                   resolve_content_root(args.content_root) / "caption-profiles.json",
                   seed_dir / "caption.json"]
    for path in candidates:
        if path and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"  ! could not parse {path}: {e}")
                continue
            prof = _from_map(data) if path.name.endswith("profiles.json") else (
                _from_map(data) or (data if "character" in data else None))
            if prof:
                return _fill_profile(args, prof), f"file:{path.name}"

    return _fill_profile(args, _scaffold_profile(args)), "scaffold"


def _fill_profile(args, prof: dict) -> dict:
    """Normalize a profile dict: ensure all slots exist, derive trigger/default.
    Explicit CLI flags (--category/--background/--lighting/--trigger) WIN over the
    loaded profile file; the file wins over the scaffold defaults."""
    prof = dict(prof)
    prof.setdefault("character", args.character)
    prof.setdefault("variant", _slug_variant(args.variant))
    if args.category:                       # CLI override beats the file
        prof["category"] = args.category
    prof.setdefault("category", "a character")
    prof.setdefault("reinforce", [])
    cc = dict(prof.get("constant_context") or {})
    if args.background:
        cc["background"] = args.background
    if args.lighting:
        cc["lighting"] = args.lighting
    cc.setdefault("background", DEFAULT_BACKGROUND)
    cc.setdefault("lighting", DEFAULT_LIGHTING)
    prof["constant_context"] = cc
    if args.trigger:
        prof["trigger"] = args.trigger.strip().lower()
    elif not prof.get("trigger"):
        prof["trigger"] = derive_trigger(args, prof)
    prof["default_caption"] = compose_default_caption(prof)
    return prof


# ---------------------------------------------------------------------------
# caption composition — deterministic, slot-ordered, no VLM needed for the
# canonical reference views (we already know the view + the context)
# ---------------------------------------------------------------------------
def _expr_clause(expr: str | None) -> str | None:
    if not expr:
        return None
    return f"{expr} expression"


def compose(*clauses) -> str:
    """Join non-empty slot clauses in fixed order, comma-delimited."""
    return ", ".join(c for c in clauses if c)


def compose_caption(prof: dict, framing: str, expr: str | None) -> str:
    cc = prof["constant_context"]
    reinforce = prof.get("reinforce") or []
    return compose(
        TRIGGER_PLACEHOLDER,
        prof["category"],
        *reinforce,
        framing,
        _expr_clause(expr),
        cc["background"],
        cc["lighting"],
    )


def compose_default_caption(prof: dict) -> str:
    cc = prof["constant_context"]
    return compose(TRIGGER_PLACEHOLDER, prof["category"], "neutral portrait",
                   cc["background"], cc["lighting"])


def view_for(img: Path) -> tuple[str, str | None] | None:
    """Map an NN-<slug>.png reference filename to (framing, expression). None if the
    filename isn't a canonical reference view (e.g. an augment image)."""
    stem = img.stem
    m = re.match(r"(\d{2})-(.+)", stem)
    slug = None
    if m:
        slug = m.group(2) if m.group(2) in VIEW_MAP else NN_TO_SLUG.get(m.group(1))
    elif stem in VIEW_MAP:
        slug = stem
    if slug and slug in VIEW_MAP:
        return VIEW_MAP[slug]
    return None


# ---------------------------------------------------------------------------
# caption lint — enforce [trigger] presence + slot discipline; WARN over budget
# ---------------------------------------------------------------------------
def lint_caption(text: str, max_clauses: int) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block; warnings are the binding hazard."""
    errors, warns = [], []
    clauses = [c.strip() for c in text.split(",")]
    if TRIGGER_PLACEHOLDER not in text and "NEEDS-REVIEW" not in text:
        errors.append("missing [trigger] — every caption must start with it")
    elif not text.strip().startswith(TRIGGER_PLACEHOLDER) and "NEEDS-REVIEW" not in text:
        warns.append("[trigger] is not the first slot (slot order: trigger, category, "
                     "framing, expression, background, lighting)")
    n = len([c for c in clauses if c])
    if n > max_clauses:
        warns.append(f"{n} clauses (> {max_clauses}) — over budget; verbose captions "
                     "bleed incidental detail into the trigger. Consider trimming.")
    words = len(text.replace(",", " ").split())
    if words > 20:
        warns.append(f"{words} words — long for a Z-Image caption (aim ~12).")
    return errors, warns


# ---------------------------------------------------------------------------
# image normalization (opt-in) — center-square crop + resize. Never touches the
# reference array; only emits copies to --out. Uses a face detector if cv2 is
# importable, else a center crop (portraits are already face-centered).
# ---------------------------------------------------------------------------
def normalize_image(src: Path, dst: Path, size: int) -> None:
    from PIL import Image
    im = Image.open(src).convert("RGB")
    box = _face_box(src, im.size, size)
    if box is None:
        s = min(im.size)
        left = (im.width - s) // 2
        top = (im.height - s) // 2
        box = (left, top, left + s, top + s)
    im = im.crop(box).resize((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)


def _face_box(src: Path, wh: tuple[int, int], size: int):
    """A square crop centered on the largest detected face, if cv2 is available."""
    try:
        import cv2  # type: ignore
        import numpy as np  # noqa: F401
    except Exception:
        return None
    try:
        cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        clf = cv2.CascadeClassifier(cascade)
        img = cv2.imread(str(src))
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = clf.detectMultiScale(gray, 1.1, 5)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        cx, cy = x + w / 2, y + h / 2
        W, H = wh
        s = min(W, H)
        left = int(max(0, min(W - s, cx - s / 2)))
        top = int(max(0, min(H - s, cy - s / 2)))
        return (left, top, left + s, top + s)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# augment ingest — copy varied-context images into the dataset, build a contact
# sheet for the seed-yardstick curation gate, and write review-ready captions.
# The agent (the skill) is the visual judge: it VIEWS each image, keeps/rejects vs
# the seed, and completes the framing/expression slots the driver can't know.
# ---------------------------------------------------------------------------
def ingest_augment(aug_dir: Path, out_dir: Path, prof: dict, *, normalize: bool,
                   size: int, force: bool, dry_run: bool) -> list[dict]:
    src_imgs = [f for f in sorted(Path(aug_dir).expanduser().iterdir())
                if f.suffix.lower() in VALID_EXT and not f.name.startswith("_")] \
        if Path(aug_dir).expanduser().is_dir() else []
    rows = []
    cc = prof["constant_context"]
    for i, src in enumerate(src_imgs, start=1):
        name = f"aug-{i:02d}{src.suffix.lower()}"
        dest = out_dir / name
        # a review-ready template: constant context is real-but-unknown for augment
        # images, so DON'T assume the studio defaults — leave them for the judge.
        caption = compose(TRIGGER_PLACEHOLDER, prof["category"],
                          "<framing/view>", "<expression>",
                          "<real background>", "<real lighting>") \
            + "   # NEEDS-REVIEW: view this image; fill the real framing/background/lighting"
        rows.append({"file": name, "caption_file": Path(name).with_suffix(CAPTION_EXT).name,
                     "caption": caption, "view": "augment", "source": "augment",
                     "src": str(src), "needs_review": True})
        if dry_run:
            continue
        if dest.exists() and not force:
            continue
        if normalize:
            normalize_image(src, dest, size)
        else:
            shutil.copy2(src, dest)
    return rows


def build_contact_sheet(seed_anchor: Path | None, imgs: list[Path], out: Path,
                        cols: int = 5, cell: int = 320) -> Path | None:
    """Seed-first grid so the agent can curate augment images against the yardstick."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    cells = ([(seed_anchor, "SEED")] if seed_anchor and seed_anchor.exists() else []) + \
            [(p, p.name) for p in imgs if p.exists()]
    if not cells:
        return None
    rows = (len(cells) + cols - 1) // cols
    pad, label_h = 8, 20
    sheet = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + label_h + pad) + pad),
                      (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for i, (path, label) in enumerate(cells):
        r, c = divmod(i, cols)
        x = pad + c * (cell + pad)
        y = pad + r * (cell + label_h + pad)
        try:
            im = Image.open(path).convert("RGB")
        except Exception:
            continue
        im.thumbnail((cell, cell), Image.LANCZOS)
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        draw.text((x + 4, y + cell + 3), label[:42], fill=(220, 220, 230))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


# ---------------------------------------------------------------------------
# manifest + output
# ---------------------------------------------------------------------------
def write_manifest(out_dir: Path, *, args, prof: dict, trigger: str, rows: list[dict],
                   source_seed: str, path_mode: str) -> Path:
    captioned = sum(1 for r in rows if not r.get("skipped"))
    manifest = {
        "character": args.character,
        "variant": _slug_variant(args.variant),
        "lora_name": lora_name(args),
        "trigger": trigger,
        "trigger_placeholder": TRIGGER_PLACEHOLDER,
        "source_seed": source_seed,
        "constant_context": prof["constant_context"],
        "category": prof["category"],
        "reinforce": prof.get("reinforce") or [],
        "default_caption": prof["default_caption"],
        "view_map": {k: {"framing": v[0], "expression": v[1]} for k, v in VIEW_MAP.items()},
        "path_mode": path_mode,
        "counts": {
            "reference": sum(1 for r in rows if r["source"] == "reference"),
            "augment": sum(1 for r in rows if r["source"] == "augment"),
            "captioned": captioned,
            "needs_review": sum(1 for r in rows if r.get("needs_review")),
        },
        "images": [{k: r[k] for k in ("file", "caption_file", "view", "source", "caption")
                    if k in r} for r in rows],
        "profile_snapshot": prof,
        "generated_with": "zimage_lora_dataset.py",
    }
    path = out_dir / "dataset.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # who / where
    ap.add_argument("--character", help="character name, e.g. Gilbert (matches the seed folder)")
    ap.add_argument("--variant", "--stage", dest="variant", default="",
                    help="canonical look / growth stage, e.g. plate, pre-plate, post-skyreach")
    ap.add_argument("--seed-dir", default="", help="explicit reference folder (overrides --character/--variant)")
    ap.add_argument("--content-root", default=None,
                    help="manuscript 'Generated Images' tree (or IMG_CONTENT_ROOT); the seed folder resolves under it")
    # caption profile
    ap.add_argument("--profile", default=None, help="caption profile json (single, or a multi-char map)")
    ap.add_argument("--category", default=None, help="override the minimal category anchor, e.g. 'a dwarf'")
    ap.add_argument("--background", default=None, help="override the constant background clause")
    ap.add_argument("--lighting", default=None, help="override the constant lighting clause")
    ap.add_argument("--trigger", default=None, help="override the trigger token (default zimg_<char>[_<variant>])")
    ap.add_argument("--write-profile", action="store_true",
                    help="write the resolved/scaffolded profile to <folder>/caption.json for review")
    # augmentation (opt-in)
    ap.add_argument("--augment", default=None, help="folder of varied-context images to ingest (Path B)")
    ap.add_argument("--augment-n", type=int, default=0,
                    help="generate N varied-context images via the existing generator (delegated; needs --comfy-url)")
    ap.add_argument("--comfy-url", default=None, help="ComfyUI URL — only used by --augment render/VLM")
    ap.add_argument("--vlm-node", default=None, help="(optional) Comfy VLM node class for auto-captioning augment images")
    # normalization / output
    ap.add_argument("--normalize", action="store_true", help="emit face-centered SIZE×SIZE copies (Path B / pristine split)")
    ap.add_argument("--size", type=int, default=1024, help="normalize square size (default 1024)")
    ap.add_argument("--out", default=None, help="dedicated dataset dir (default: caption the reference array in place)")
    # lint / control
    ap.add_argument("--max-clauses", type=int, default=7, help="caption clause budget (warn above; ~6 is the target)")
    ap.add_argument("--min-images", type=int, default=6, help="warn below this many training images")
    ap.add_argument("--force", action="store_true", help="re-caption existing .txt and print a diff summary")
    ap.add_argument("--dry-run", action="store_true", help="print captions + trigger; write nothing")
    args = ap.parse_args()

    if not args.character and not args.seed_dir:
        sys.exit("✗ give --character (and optional --variant) or an explicit --seed-dir")
    if args.seed_dir and not args.character:
        args.character = Path(args.seed_dir).name.split("-")[0]

    # 1. resolve the reference folder (or fall back to a single seed) ----------
    seed_dir = resolve_seed_dir(args)
    ref_imgs = list_images(seed_dir)
    single_seed = None
    sroot = seed_root(resolve_content_root(args.content_root))
    if not ref_imgs:
        # fall back: a single seed file named for the character under the seed tree
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            cand = sroot / f"{args.character}{ext}"
            if cand.is_file():
                single_seed = cand
                break
        if single_seed:
            print(f"  ! no reference folder at {seed_dir}")
            print(f"  ! falling back to the single seed {single_seed.name} — a ONE-IMAGE "
                  "dataset overfits badly.")
            print("    Build the multi-angle array first with `flux-reference-angles`, then re-run.")
            ref_imgs = [single_seed]
            seed_dir = single_seed.parent
        else:
            sys.exit(f"✗ no images at {seed_dir} (and no single seed '{args.character}.*' under "
                     f"{sroot}). Check --character / --variant / --content-root / --seed-dir, "
                     "or run flux-reference-angles first.")

    # 2. profile + trigger -----------------------------------------------------
    prof, prof_src = load_profile(args, seed_dir)
    trigger = derive_trigger(args, prof)
    prof["trigger"] = trigger

    name = lora_name(args)
    print(f"character : {args.character}{('  variant=' + _slug_variant(args.variant)) if args.variant else ''}")
    print(f"reference : {seed_dir}  ({len(ref_imgs)} image(s))")
    print(f"lora name : {name}     trigger token: {trigger}")
    print(f"profile   : {prof_src}  category={prof['category']!r}  reinforce={prof.get('reinforce') or []}")
    print(f"context   : background={prof['constant_context']['background']!r}  "
          f"lighting={prof['constant_context']['lighting']!r}")

    for w in validate_trigger(trigger, sroot, seed_dir):
        print(f"  ! trigger: {w}")
    if prof_src == "scaffold":
        print("  ! profile was SCAFFOLDED — review `category` (species/sex anchor) and any "
              "`reinforce` markers from world/ canon before training. Pass --category or "
              "--profile, or edit the written caption.json.")
    if prof["category"].strip().lower() in ("a character", "character", ""):
        print("  ! category is still the placeholder 'a character' — set the minimal "
              "species/sex anchor (e.g. 'a dwarf', 'a tiefling woman') from world/ canon. "
              "An un-anchored caption weakens the on/off switch.")
    if len(ref_imgs) < args.min_images:
        print(f"  ! only {len(ref_imgs)} image(s) (< --min-images {args.min_images}); "
              "8–12 curated views is the sweet spot, 12–25 with --augment.")

    # 3. choose output dir -----------------------------------------------------
    in_place = not (args.out or args.normalize)
    if in_place:
        out_dir = seed_dir
        path_mode = "in-place"
    else:
        if args.out:
            out_dir = Path(args.out).expanduser()
            if not out_dir.is_absolute():
                out_dir = (resolve_content_root(args.content_root) / args.out).resolve()
        else:
            out_dir = (resolve_content_root(args.content_root) / "lora datasets" / name).resolve()
        path_mode = "out"
    print(f"output    : {out_dir}   ({'caption in place' if in_place else 'dedicated dataset split'})")

    # 4. compose reference captions -------------------------------------------
    rows: list[dict] = []
    source_seed = next((i.name for i in ref_imgs if i.stem.startswith("00") or i.stem == "front"),
                       ref_imgs[0].name)
    all_errors, all_warns = [], []
    for img in ref_imgs:
        vm = view_for(img)
        if vm is None:
            # not a canonical reference view (a stray / single seed) -> neutral default
            framing, expr = "front portrait", "neutral"
        else:
            framing, expr = vm
        caption = compose_caption(prof, framing, expr)
        errs, warns = lint_caption(caption, args.max_clauses)
        all_errors += [f"{img.name}: {e}" for e in errs]
        all_warns += [f"{img.name}: {w}" for w in warns]
        cap_file = img.with_suffix(CAPTION_EXT).name
        rows.append({"file": img.name, "caption_file": cap_file, "caption": caption,
                     "view": (vm and framing) or "front portrait", "source": "reference"})

    # 5. augment (opt-in) ------------------------------------------------------
    if args.augment_n and not args.augment:
        print("\n--augment-n is DELEGATED to the existing generator (this skill never "
              "silently renders). Generate varied-context shots, then re-run with "
              "--augment <that folder>. Suggested:")
        print(f"    python ../flux-reference-angles/flux_reference_angles.py --character "
              f"{args.character}{(' --variant ' + _slug_variant(args.variant)) if args.variant else ''} "
              f"--content-root \"{resolve_content_root(args.content_root)}\" --count {args.augment_n} "
              "   # then curate, then point --augment here")
    aug_contact = None
    if args.augment:
        out_dir.mkdir(parents=True, exist_ok=True) if not args.dry_run else None
        aug_rows = ingest_augment(Path(args.augment), out_dir, prof, normalize=args.normalize,
                                  size=args.size, force=args.force, dry_run=args.dry_run)
        rows += aug_rows
        print(f"\naugment   : {len(aug_rows)} varied-context image(s) from {args.augment}")
        if aug_rows and not args.dry_run:
            anchor = (seed_dir / source_seed) if (seed_dir / source_seed).exists() else None
            aug_imgs = [out_dir / r["file"] for r in aug_rows]
            aug_contact = build_contact_sheet(anchor, aug_imgs, out_dir / "_augment-contact.png")
        print("  ! augment captions are NEEDS-REVIEW: the skill must VIEW each image, "
              "keep/reject it vs the seed yardstick, and fill the real framing/background/lighting.")
        if aug_contact:
            print(f"  curation contact sheet: {aug_contact}")

    # 6. lint report + samples -------------------------------------------------
    print(f"\n=== caption lint ({len(rows)} image(s)) ===")
    if all_errors:
        for e in all_errors:
            print(f"  ✗ {e}")
    if all_warns:
        for w in all_warns:
            print(f"  ! {w}")
    if not all_errors and not all_warns:
        print("  ✓ all reference captions clean (slot order + [trigger] + budget)")
    print("\nsample captions:")
    for r in rows[:4]:
        print(f"  {r['file']:28s} -> {r['caption']}")
    print(f"\ndefault_caption: {prof['default_caption']}")

    if args.dry_run:
        print("\n[dry-run] composed captions + trigger; wrote nothing.")
        return
    if all_errors:
        sys.exit("\n✗ caption lint errors above — not writing. Fix the profile/views and re-run.")

    # 7. write sidecars + manifest + default caption ---------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    written, skipped, changed = 0, 0, 0
    for r in rows:
        # for an out/normalize split, copy the reference image alongside its caption
        if path_mode == "out" and r["source"] == "reference":
            src = seed_dir / r["file"]
            dst = out_dir / r["file"]
            if src.exists() and (args.force or not dst.exists()):
                if args.normalize and view_for(src) is not None:
                    normalize_image(src, dst, args.size)
                else:
                    shutil.copy2(src, dst)
        cap_path = out_dir / r["caption_file"]
        if cap_path.exists() and not args.force:
            skipped += 1
            continue
        if cap_path.exists() and args.force:
            old = cap_path.read_text(encoding="utf-8").strip()
            if old != r["caption"]:
                changed += 1
                print(f"  ~ {cap_path.name}: {old!r} -> {r['caption']!r}")
        cap_path.write_text(r["caption"], encoding="utf-8")
        written += 1

    (out_dir / "default_caption.txt").write_text(prof["default_caption"], encoding="utf-8")
    if args.write_profile or prof_src == "scaffold":
        (out_dir / "caption.json").write_text(
            json.dumps(prof, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  wrote profile for review: {out_dir / 'caption.json'}")
    manifest = write_manifest(out_dir, args=args, prof=prof, trigger=trigger, rows=rows,
                              source_seed=source_seed, path_mode=path_mode)

    print(f"\n✓ wrote {written} caption(s)"
          + (f", skipped {skipped} existing (use --force to re-caption)" if skipped else "")
          + (f", {changed} changed" if changed else ""))
    print(f"✓ default_caption.txt + {manifest.name} -> {out_dir}")

    # 8. hand-off to lora-train ------------------------------------------------
    print("\n=== hand off to lora-train ===")
    needs_review = sum(1 for r in rows if r.get("needs_review"))
    if needs_review:
        print(f"  ! {needs_review} augment caption(s) still NEEDS-REVIEW — complete them first.")
    print("  The .txt files contain the literal [trigger]. ai-toolkit substitutes the trigger")
    print(f"  word at train time. Train with the SAME token: {trigger}")
    if path_mode == "in-place":
        print(f"  python ../lora-train/train_zimage_lora.py --character {args.character}"
              + (f" --stage {_slug_variant(args.variant)}" if args.variant else "")
              + f" --content-root \"{resolve_content_root(args.content_root)}\""
              + f" --caption-mode files --trigger {trigger}")
    else:
        print(f"  python ../lora-train/train_zimage_lora.py --seed-dir \"{out_dir}\""
              + f" --lora-name {name} --caption-mode files --trigger {trigger}")
        print("  (the dedicated split keeps the IP-Adapter reference array pristine)")
    print("  NOTE: lora-train's --caption-mode files copies captions verbatim and does not")
    print("  itself substitute [trigger]; ensure ai-toolkit's trigger_word is set (Job panel,")
    print("  or the config) so [trigger] resolves. Keep captions ON (do not enable trigger-only).")


if __name__ == "__main__":
    main()
