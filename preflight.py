#!/usr/bin/env python3
"""
preflight.py — validate the WHOLE book's Z-Image generation prep LOCALLY, with no
GPU and no ComfyUI. Run this on your laptop/PC before you start a long render.

It finds every image-prompts.zimage.md under the content root, parses each the
*exact* way zimage_curate.py will (it imports zimage_curate's parser), and reports:

  * how many chapters have prompts and how many shots total,
  * every character anchored and how it's backed (a per-character LoRA, seed
    images, or both),
  * hard blockers that would waste render time: a zimage.md that won't parse, or a
    character anchored to seed images whose folder is MISSING / EMPTY *and* has no
    LoRA fallback,
  * soft warnings: a shot with no character anchors, or a character with only the
    single canonical seed and no LoRA (identity will be weaker).

Content root defaults to the bundled samples/ tree, so this runs out of the box.
Point it at your manuscript with --content-root or the IMG_CONTENT_ROOT env var.

Exit code is non-zero if there are hard blockers, so you can gate a render on it.

    python preflight.py                      # summary + problems (bundled sample)
    python preflight.py --list               # per-chapter detail too
    python preflight.py --content-root "/path/to/RoadBeneathDragonsWings/Generated Images"
"""
from __future__ import annotations

# Force UTF-8 so status glyphs don't crash a non-UTF-8 (cp1252) console.
import sys as _utf8_console_guard
for _s in (_utf8_console_guard.stdout, _utf8_console_guard.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import argparse
import sys
from collections import defaultdict
from pathlib import Path

# Reuse the real parsers so preflight == render behavior.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G          # noqa: E402  (GENERATED/SEED_ROOT, char_folder, VALID_EXT)
import zimage_curate as Z     # noqa: E402  (parse_shots → anchors)


def count_seed_images(folder: Path) -> int:
    if not folder.is_dir():
        return -1  # missing
    return sum(1 for f in folder.iterdir() if f.suffix.lower() in G.VALID_EXT)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print per-chapter detail")
    ap.add_argument("--min-seeds", type=int, default=2,
                    help="warn if a seed-backed character (no LoRA) has fewer than "
                         "this many seed images (default 2)")
    ap.add_argument("--content-root", default=None,
                    help="root of the 'Generated Images' tree (default: bundled samples/; "
                         "or set IMG_CONTENT_ROOT). Point at your manuscript for a real check.")
    args = ap.parse_args()

    # Point generate.py's GENERATED / SEED_ROOT at the chosen content root
    # (defaults to the bundled samples/ tree, so this runs out of the box).
    G.set_roots(G.resolve_content_root(args.content_root))

    files = sorted(G.GENERATED.rglob("image-prompts.zimage.md"))
    if not files:
        sys.exit("No image-prompts.zimage.md found under the content root. "
                 "Run the image-prompt-cinematographer-v2 skill first.")

    total_shots = 0
    char_refs: dict[str, int] = defaultdict(int)   # name -> times anchored
    char_back: dict[str, str] = {}                 # name -> backing description
    folder_imgs: dict[str, int] = {}               # seed spec -> image count (cache)
    blockers: list[str] = []
    warnings: list[str] = []
    per_chapter: list[tuple] = []

    for md in files:
        rel = md.parent.relative_to(G.GENERATED)
        try:
            shots = Z.parse_shots(md)
        except Exception as e:  # noqa: BLE001
            blockers.append(f"{rel}: zimage.md failed to parse ({e})")
            continue
        if not shots:
            blockers.append(f"{rel}: no shots parsed (missing '### Shot' headers?)")
            continue

        existing = len(list(md.parent.glob("shot[0-9][0-9].png")))
        chap_chars: set[str] = set()
        for s in shots:
            total_shots += 1
            anchors = s.get("anchors", [])
            if not anchors:
                warnings.append(f"{rel} · shot {s['num']}: no character anchors")
            for a in anchors:
                name = a["name"]
                char_refs[name] += 1
                chap_chars.add(name)
                has_lora = bool(a.get("lora"))
                spec = a.get("ip_folder")

                if not spec:
                    # LoRA-only identity (or nothing): no seed folder to check.
                    char_back.setdefault(name, "LoRA only" if has_lora else "(unbacked)")
                    if not has_lora:
                        blockers.append(
                            f"{rel} · {name}: anchored with neither a LoRA nor seed images")
                    continue

                if spec not in folder_imgs:
                    folder_imgs[spec] = count_seed_images(G.char_folder(spec))
                n = folder_imgs[spec]
                back = (f"{n} seed img" + ("s" if n != 1 else "")) if n >= 0 else "seeds MISSING"
                if has_lora:
                    back = "LoRA + " + back
                char_back.setdefault(name, back)

                if n == -1:
                    if has_lora:
                        warnings.append(f"{rel} · {name}: seed folder MISSING ({spec}) — LoRA fallback only")
                    else:
                        blockers.append(f"{rel} · {name}: seed folder MISSING -> {spec}")
                elif n == 0:
                    if has_lora:
                        warnings.append(f"{rel} · {name}: seed folder EMPTY ({spec}) — LoRA fallback only")
                    else:
                        blockers.append(f"{rel} · {name}: seed folder EMPTY -> {spec}")
                elif n < args.min_seeds and not has_lora:
                    warnings.append(f"{rel} · {name}: only {n} seed image(s) and no LoRA (identity thin)")
        per_chapter.append((str(rel), len(shots), existing, sorted(chap_chars)))

    # ---- report -----------------------------------------------------------
    print(f"\nChapters with prompts : {len(per_chapter)}")
    print(f"Total shots           : {total_shots}")
    already = sum(1 for _, want, have, _ in per_chapter if have >= want and want)
    print(f"Chapters already rendered (resume-skippable): {already}\n")

    print("Characters anchored (how each is backed):")
    for name in sorted(char_refs):
        back = char_back.get(name, "(unknown)")
        # A LoRA fallback (back contains "LoRA") is a warning, not a blocker.
        is_blocked = back == "(unbacked)" or (
            ("MISSING" in back or "EMPTY" in back) and "LoRA" not in back)
        mark = "  <-- BLOCKER" if is_blocked else ""
        print(f"  {name:12s} anchored in {char_refs[name]:3d} shots · {back}{mark}")

    if args.list:
        print("\nPer-chapter:")
        for rel, want, have, chars in per_chapter:
            tag = "ok " if have >= want and want else "   "
            print(f"  [{tag}] {have}/{want} shots · {rel}")
            print(f"         cast: {', '.join(chars) or '(none)'}")

    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for w in warnings:
            print("  -", w)

    if blockers:
        print(f"\nBLOCKERS ({len(blockers)}) — fix before rendering:")
        for b in blockers:
            print("  -", b)
        print("\nNOT READY.")
        sys.exit(1)

    print("\nREADY — every chapter parses and every seed-backed character has images.")


if __name__ == "__main__":
    main()
