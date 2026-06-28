#!/usr/bin/env python3
"""
train_zimage_lora.py — train a per-character **Z-Image** identity LoRA from a
character's seed-image folder, on the RTX 3080 Ti, via Ostris **ai-toolkit**.

This is the "book-grade consistency" path the render/curate flow already expects:
`zimage_curate.py --use-loras` loads `zimg-<char>.safetensors` from ComfyUI's
`models/loras/`, and this script is what produces that file. The same
`seed images/<Char>/` folders that serve as the visual judge's identity yardstick
are the training data — no new art required.

What it does, end to end:
  1. resolve the character's seed folder (content-root aware, spaced or hyphenated),
  2. STAGE the dataset into the job dir (copy images + write `.txt` captions) so the
     seed folder itself is never touched — it stays a clean yardstick,
  3. load a BASE ai-toolkit config (prefers ai-toolkit's own shipped z-image
     example; falls back to configs/zimage_lora.yaml.tmpl), patch the run-specific
     fields and the 12 GB VRAM knobs, and write the final config into the job dir,
  4. run `python <ai-toolkit>/run.py <config>` (unless --dry-run),
  5. copy the resulting LoRA into ComfyUI `models/loras/` as `zimg-<char>.safetensors`.

Z-Image training uses ai-toolkit's de-distill **training adapter** (the model is
de-distilled during the forward pass so the LoRA learns cleanly, then the adapter
is dropped at inference). The arch/adapter wiring lives in ai-toolkit's shipped
z-image example — which is why this driver PREFERS that file as the base config.

Requirements (in the ai-toolkit environment):
    pip install --break-system-packages pyyaml
    a cloned, installed ostris/ai-toolkit (see the zimage-lora-setup skill)

Examples:
    # dry run: stage data, build the config, print the command — train nothing
    python train_zimage_lora.py --character Charlie \
        --content-root "/path/to/RoadBeneathDragonsWings/Generated Images" --dry-run

    # real run, install the LoRA into ComfyUI when done
    python train_zimage_lora.py --character Charlie \
        --content-root "/path/to/.../Generated Images" \
        --ai-toolkit ~/ai-toolkit --comfy-root "C:/ComfyUI"

    # a Skwerker growth stage (explicit seed dir + lora name)
    python train_zimage_lora.py --character Skwerker --stage post-skyreach \
        --content-root "/path/to/.../Generated Images" --ai-toolkit ~/ai-toolkit
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Force UTF-8 so en-dashes / glyphs don't crash a cp1252 Windows console.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
FALLBACK_TMPL = SCRIPT_DIR / "configs" / "zimage_lora.yaml.tmpl"
DEFAULT_CONTENT_ROOT = SCRIPT_DIR.parent / "samples"
VALID_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---- content root / seed-folder resolution (mirrors generate.py) ----------
def resolve_content_root(arg) -> Path:
    root = arg or os.environ.get("IMG_CONTENT_ROOT") or str(DEFAULT_CONTENT_ROOT)
    return Path(root).expanduser().resolve()


def seed_root(content_root: Path) -> Path:
    spaced = content_root / "seed images"
    hyphen = content_root / "seed-images"
    return spaced if spaced.is_dir() else (hyphen if hyphen.is_dir() else spaced)


def resolve_seed_dir(args) -> Path:
    """Explicit --seed-dir wins; else <seed-root>/<Character[-stage]>/."""
    if args.seed_dir:
        return Path(args.seed_dir).expanduser().resolve()
    root = seed_root(resolve_content_root(args.content_root))
    name = args.character
    if args.stage:
        name = f"{args.character}-{args.stage}"
    return (root / name).resolve()


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return [f for f in sorted(folder.iterdir()) if f.suffix.lower() in VALID_EXT]


# ---- naming ---------------------------------------------------------------
def lora_name(args) -> str:
    """Filename stem the render driver loads: zimg-<char>[-<stage>]."""
    if args.lora_name:
        return args.lora_name
    stem = args.character.lower()
    if args.stage:
        stem = f"{stem}-{args.stage.lower()}"
    return f"zimg-{stem}"


def trigger_token(args) -> str:
    """Caption token the LoRA binds identity to. Non-word, collision-resistant."""
    if args.trigger:
        return args.trigger
    base = re.sub(r"[^a-z0-9]", "", args.character.lower())
    if args.stage:
        base += re.sub(r"[^a-z0-9]", "", args.stage.lower())
    return f"zimg{base}"


# ---- dataset staging ------------------------------------------------------
def stage_dataset(seed_imgs: list[Path], staging: Path, trigger: str,
                  caption_mode: str) -> None:
    """Copy seed images into the job's staging dir and write captions there.

    The seed folder is NEVER modified — it stays a clean identity yardstick.
    caption_mode:
      trigger : every caption is just the trigger token (binds identity to it)
      files   : reuse a sibling <image>.txt from the seed folder if present,
                else fall back to the trigger token
      none    : empty captions
    """
    staging.mkdir(parents=True, exist_ok=True)
    for img in seed_imgs:
        dest = staging / img.name
        shutil.copy2(img, dest)
        cap = ""
        if caption_mode == "trigger":
            cap = trigger
        elif caption_mode == "files":
            src_txt = img.with_suffix(".txt")
            cap = src_txt.read_text(encoding="utf-8").strip() if src_txt.exists() else trigger
        (staging / (img.stem + ".txt")).write_text(cap, encoding="utf-8")


# ---- base config discovery + patching -------------------------------------
def find_shipped_example(ai_toolkit: Path | None):
    """ai-toolkit's own z-image example is the ground truth for arch/adapter."""
    if not ai_toolkit:
        return None
    ex = ai_toolkit / "config" / "examples"
    if not ex.is_dir():
        return None
    cands = []
    for p in ex.glob("*.yaml"):
        n = p.name.lower()
        if ("z_image" in n or "z-image" in n or "zimage" in n) and "lora" in n:
            cands.append(p)
    return sorted(cands)[0] if cands else None


def patch_config(cfg: dict, *, name: str, training_folder: Path, dataset: Path,
                 resolution, steps: int, rank: int, lr: float, trigger: str,
                 base_model: str | None, arch: str | None, vram_opt: bool,
                 samples: bool) -> dict:
    proc = cfg["config"]["process"][0]

    cfg["config"]["name"] = name
    proc["training_folder"] = str(training_folder)

    proc.setdefault("network", {})
    proc["network"]["type"] = "lora"
    proc["network"]["linear"] = rank
    proc["network"]["linear_alpha"] = rank

    ds = proc.setdefault("datasets", [{}])
    if not ds:
        ds.append({})
    ds[0]["folder_path"] = str(dataset)
    ds[0]["caption_ext"] = "txt"
    ds[0]["resolution"] = list(resolution)
    ds[0]["cache_latents_to_disk"] = True

    tr = proc.setdefault("train", {})
    tr["steps"] = steps
    tr["lr"] = lr
    if vram_opt:
        tr["batch_size"] = 1
        tr["gradient_accumulation_steps"] = 1
        tr["gradient_checkpointing"] = True
        tr["optimizer"] = "adamw8bit"
        tr["dtype"] = "bf16"
        tr.setdefault("ema_config", {})["use_ema"] = False   # EMA off on 12 GB

    mdl = proc.setdefault("model", {})
    if base_model:
        mdl["name_or_path"] = base_model
    if arch:
        mdl["arch"] = arch
    mdl.setdefault("name_or_path", "Tongyi-MAI/Z-Image-Turbo")
    mdl.setdefault("arch", "z-image")     # only if the base config lacked one
    mdl.pop("is_flux", None)
    if vram_opt:
        mdl["quantize"] = True
        mdl["low_vram"] = True

    sm = proc.setdefault("sample", {})
    if not samples:
        tr["disable_sampling"] = True
    else:
        tr["disable_sampling"] = False
        sm["sampler"] = sm.get("sampler", "flowmatch")
        sm["sample_every"] = min(sm.get("sample_every", 250) or 250, steps)
        sm["width"] = min(sm.get("width", 768) or 768, 768)
        sm["height"] = min(sm.get("height", 768) or 768, 768)
        sm["guidance_scale"] = 1          # Z-Image Turbo: CFG 1
        sm["sample_steps"] = 8
        sm["prompts"] = [
            f"{trigger}, studio portrait, soft directional light",
            f"{trigger}, full body, standing in a forest clearing",
        ]
    return cfg


# ---- ai-toolkit location --------------------------------------------------
def find_ai_toolkit(arg) -> Path | None:
    for cand in (arg, os.environ.get("AI_TOOLKIT_ROOT")):
        if cand and (Path(cand).expanduser() / "run.py").exists():
            return Path(cand).expanduser().resolve()
    for guess in (Path.home() / "ai-toolkit", SCRIPT_DIR.parent.parent / "ai-toolkit"):
        if (guess / "run.py").exists():
            return guess.resolve()
    return None


def comfy_loras_dir(args) -> Path | None:
    if args.loras_dir:
        return Path(args.loras_dir).expanduser().resolve()
    if args.comfy_root:
        return (Path(args.comfy_root).expanduser() / "models" / "loras").resolve()
    return None


# ---- main -----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # who / where
    ap.add_argument("--character", help="character name, e.g. Charlie (matches the seed folder)")
    ap.add_argument("--stage", default="", help="growth stage, e.g. post-skyreach (Skwerker)")
    ap.add_argument("--seed-dir", default="", help="explicit seed-image folder (overrides --character/--stage)")
    ap.add_argument("--content-root", default=None,
                    help="manuscript 'Generated Images' tree (or IMG_CONTENT_ROOT); seeds resolve under it")
    ap.add_argument("--lora-name", default="", help="override output stem (default zimg-<char>[-<stage>])")
    ap.add_argument("--trigger", default="", help="caption trigger token (default zimg<char>)")
    ap.add_argument("--caption-mode", choices=["trigger", "files", "none"], default="trigger")
    # trainer
    ap.add_argument("--ai-toolkit", default=None, help="path to the cloned ostris/ai-toolkit (or AI_TOOLKIT_ROOT)")
    ap.add_argument("--base-config", default=None,
                    help="ai-toolkit base config to patch (default: its shipped z-image example, else our template)")
    ap.add_argument("--python", default=sys.executable, help="python that has the ai-toolkit env (default: this one)")
    ap.add_argument("--base-model", default=None, help="override model.name_or_path (HF repo or local path)")
    ap.add_argument("--arch", default=None, help="override model.arch (defer to the shipped example normally)")
    # hyperparams (12 GB-safe defaults)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank/alpha; 8 for tighter VRAM")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resolution", default="512,768", help="comma list; keep <= 768 on 12 GB")
    ap.add_argument("--no-vram-opt", action="store_true", help="skip the 12 GB knobs (24 GB+ cards)")
    ap.add_argument("--no-samples", action="store_true", help="disable periodic sample images (faster, less VRAM)")
    # output / control
    ap.add_argument("--job-dir", default=None, help="where to stage data + write the config (default: ./_loras/<name>)")
    ap.add_argument("--comfy-root", default=None, help="ComfyUI root; the LoRA is copied to <root>/models/loras/")
    ap.add_argument("--loras-dir", default=None, help="explicit ComfyUI models/loras dir (overrides --comfy-root)")
    ap.add_argument("--min-images", type=int, default=4, help="warn/stop if the seed folder has fewer")
    ap.add_argument("--dry-run", action="store_true", help="stage + build config + print command; train nothing")
    args = ap.parse_args()

    if not args.character and not args.seed_dir:
        sys.exit("✗ give --character (and optional --stage) or an explicit --seed-dir")

    # 1. seed folder + images
    seed = resolve_seed_dir(args)
    imgs = list_images(seed)
    name = lora_name(args)
    trig = trigger_token(args)
    print(f"character : {args.character or '(seed-dir)'}{('  stage=' + args.stage) if args.stage else ''}")
    print(f"seed dir  : {seed}  ({len(imgs)} images)")
    print(f"lora name : {name}.safetensors   trigger token: {trig}")
    if not imgs:
        sys.exit(f"✗ no images in {seed} — check --character / --content-root / --seed-dir")
    if len(imgs) < args.min_images:
        print(f"  ! only {len(imgs)} images (< --min-images {args.min_images}); identity may be weak. "
              f"6–10 curated shots is the sweet spot.")

    # 2. job dir + dataset staging
    job = Path(args.job_dir).expanduser().resolve() if args.job_dir else (SCRIPT_DIR / "_loras" / name)
    staging = job / "dataset"
    out_dir = job / "output"
    job.mkdir(parents=True, exist_ok=True)
    stage_dataset(imgs, staging, trig, args.caption_mode)
    print(f"staged    : {staging}  (captions: {args.caption_mode})")

    # 3. base config -> patched config
    try:
        import yaml
    except ImportError:
        sys.exit("✗ missing dependency: pip install --break-system-packages pyyaml")

    ai_toolkit = find_ai_toolkit(args.ai_toolkit)
    base_cfg_path = (Path(args.base_config).expanduser() if args.base_config
                     else (find_shipped_example(ai_toolkit) or FALLBACK_TMPL))
    print(f"base cfg  : {base_cfg_path}"
          + ("  (ai-toolkit shipped example)" if base_cfg_path != FALLBACK_TMPL
             and not args.base_config else "")
          + ("  (fallback template)" if base_cfg_path == FALLBACK_TMPL else ""))
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))

    resolution = [int(x) for x in str(args.resolution).split(",") if x.strip()]
    cfg = patch_config(
        cfg, name=name, training_folder=out_dir, dataset=staging, resolution=resolution,
        steps=args.steps, rank=args.rank, lr=args.lr, trigger=trig,
        base_model=args.base_model, arch=args.arch,
        vram_opt=not args.no_vram_opt, samples=not args.no_samples)

    cfg_path = job / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"config    : {cfg_path}")

    # 4. run ai-toolkit
    if not ai_toolkit:
        print("\n! ai-toolkit not found (pass --ai-toolkit or set AI_TOOLKIT_ROOT, or run zimage-lora-setup).")
        if not args.dry_run:
            sys.exit("✗ cannot train without ai-toolkit. Re-run with --dry-run to just build the config.")
    run_cmd = [args.python, str((ai_toolkit / "run.py")) if ai_toolkit else "run.py", str(cfg_path)]
    print(f"\ncommand   : {' '.join(run_cmd)}")
    if args.dry_run:
        print("\n[dry-run] staged the dataset and wrote the config; trained nothing.")
        return

    print("\n=== launching ai-toolkit (this is the long part: ~1–2 h on a 3080 Ti) ===\n")
    rc = subprocess.run(run_cmd, cwd=str(ai_toolkit)).returncode
    if rc != 0:
        sys.exit(f"✗ ai-toolkit exited {rc} — see its log above.")

    # 5. install the LoRA into ComfyUI
    produced = sorted(out_dir.rglob("*.safetensors"), key=lambda p: p.stat().st_mtime)
    if not produced:
        sys.exit(f"✗ training finished but no .safetensors under {out_dir}")
    final = produced[-1]
    print(f"\n✓ trained: {final}")
    dest_dir = comfy_loras_dir(args)
    if dest_dir:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{name}.safetensors"
        shutil.copy2(final, dest)
        print(f"✓ installed -> {dest}")
        print(f"\nUse it:  zimage_curate.py render --use-loras   (loads {name} from models/loras/)")
        print(f"  In prompts that anchor this character, include the trigger token: {trig}")
    else:
        print("  (no --comfy-root/--loras-dir given — copy it into ComfyUI/models/loras/ yourself)")


if __name__ == "__main__":
    main()
