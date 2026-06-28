#!/usr/bin/env python3
"""
interleave_fps.py — weave an EVEN-frame pass and an ODD-frame pass (each a
half-rate video) back into one double-rate video, and KEEP the interleaved frame
sequence so you can patch in real frames later.

Pairs with `upscale_video.py --parity even|odd`. ESRGAN is deterministic and
per-frame, so the even frames (0,2,4,..) and odd frames (1,3,5,..) of a 60fps
source can be upscaled in two independent 30fps passes and interleaved here with
NO seam/flicker:

    python upscale_video.py src.mp4 --parity even -o even_4k.mp4 --mode esrgan
    python upscale_video.py src.mp4 --parity odd  -o odd_4k.mp4  --mode esrgan
    python interleave_fps.py even_4k.mp4 odd_4k.mp4 -o out_60fps_4k.mp4 --audio-from src.mp4

PATCH-LATER WORKFLOW
  The interleaved frames are kept (default) in <out>_frames/ as f_00000000.<ext>.
  That directory is the editable master:
    * Promote 30->60 later: keep even_4k.mp4; when odd_4k.mp4 is ready, re-run the
      command above — the even half is reused untouched, only the encode re-runs.
    * Partial odd: if the odd pass is shorter than the even pass (still rendering),
      the missing odd slots are filled with a PLACEHOLDER (the preceding even
      frame, i.e. temporary frame-doubling). Re-run with more odd frames rendered
      and those placeholders get replaced. Pass --strict to refuse padding.
    * Fix individual frames: drop a corrected PNG into <out>_frames/ at the right
      slot, then re-encode with NO decode:
          python interleave_fps.py --from-frames <out>_frames -o out.mp4 --audio-from src.mp4 --fps 60

  You can't patch the finished .mp4 directly (h264 inter-frame compression), so we
  keep the frame sequence and re-encode — cheap (CPU only), reuses all upscale work.

NOTE ON DISK: the kept frame dir holds every output frame. For a long 4K clip that
is large — run per 5-min segment and concat, and/or use --tmp-format jpg (~10x
smaller). Use --clean-frames to delete the frame dir after encoding if you don't
want the patch capability for a given run.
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
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def fps_of(src: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=r_frame_rate", "-of", "json", str(src)])
    num, den = (json.loads(out)["streams"][0]["r_frame_rate"].split("/") + ["1"])[:2]
    return float(num) / float(den or 1)


def has_audio(src: Path) -> bool:
    return bool(run(["ffprobe", "-v", "error", "-select_streams", "a",
                     "-show_entries", "stream=index", "-of", "csv=p=0", str(src)]).strip())


def decode(src: Path, out_dir: Path, ext: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    qual = ["-qscale:v", "1"] if ext == "png" else ["-qscale:v", "2"]
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vsync", "0",
         *qual, str(out_dir / f"f_%08d.{ext}")])
    return sorted(out_dir.glob(f"*.{ext}"))


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def encode(frames_dir: Path, ext: str, out_fps: float, crf: int,
           out: Path, audio_from: Path | None):
    tmp_video = frames_dir.parent / (out.stem + "_videoonly.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-framerate", f"{out_fps}",
         "-start_number", "0", "-i", str(frames_dir / f"f_%08d.{ext}"),
         "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
         "-pix_fmt", "yuv420p", str(tmp_video)])
    if audio_from and has_audio(audio_from):
        run(["ffmpeg", "-y", "-v", "error", "-i", str(tmp_video), "-i", str(audio_from),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
             "-b:a", "256k", "-shortest", str(out)])
        tmp_video.unlink(missing_ok=True)
    else:
        tmp_video.replace(out)


def detect_ext(frames_dir: Path) -> str:
    for ext in ("png", "jpg"):
        if any(frames_dir.glob(f"*.{ext}")):
            return ext
    sys.exit(f"no f_*.png/.jpg frames found in {frames_dir}")


def main():
    ap = argparse.ArgumentParser(description="interleave even/odd half-rate passes into a "
                                             "double-rate video, keeping a patchable frame dir")
    ap.add_argument("even", type=Path, nargs="?", help="even-frame pass (half rate)")
    ap.add_argument("odd", type=Path, nargs="?", help="odd-frame pass (half rate)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="output double-rate video")
    ap.add_argument("--audio-from", type=Path, help="mux this file's audio onto the result")
    ap.add_argument("--fps", type=float, help="output fps (default: even_fps + odd_fps)")
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--frames-dir", type=Path,
                    help="where to keep the interleaved frames (default: <out>_frames). "
                         "This is the patchable master and is KEPT by default.")
    ap.add_argument("--from-frames", action="store_true",
                    help="skip decode/interleave; just (re-)encode an existing --frames-dir "
                         "(use after hand-patching frames). Requires --fps.")
    ap.add_argument("--tmp-format", choices=["png", "jpg"], default="png",
                    help="frame format in the kept dir (jpg = ~10x smaller, tiny quality cost)")
    ap.add_argument("--strict", action="store_true",
                    help="error if even/odd frame counts differ instead of padding with placeholders")
    ap.add_argument("--clean-frames", action="store_true",
                    help="delete the frame dir after encoding (drops patch capability for this run)")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not on PATH")

    frames_dir = args.frames_dir or args.out.parent / (args.out.stem + "_frames")

    # ---- re-encode-only mode: patch frames by hand, then run this --------------
    if args.from_frames:
        if not frames_dir.is_dir():
            sys.exit(f"--from-frames: no such dir {frames_dir}")
        if not args.fps:
            sys.exit("--from-frames requires --fps (the double-rate output fps)")
        ext = detect_ext(frames_dir)
        n = len(list(frames_dir.glob(f"*.{ext}")))
        print(f"re-encoding {n} frames from {frames_dir} @ {args.fps:.3f}fps ...")
        encode(frames_dir, ext, args.fps, args.crf, args.out, args.audio_from)
        print(f"done -> {args.out}  (frames kept in {frames_dir})")
        return

    # ---- normal interleave -----------------------------------------------------
    if not args.even or not args.odd:
        sys.exit("need EVEN and ODD inputs (or use --from-frames)")
    for f in (args.even, args.odd):
        if not f.exists():
            sys.exit(f"no such file: {f}")

    e_fps, o_fps = fps_of(args.even), fps_of(args.odd)
    out_fps = args.fps or (e_fps + o_fps)
    ext = args.tmp_format

    # decode into transient sub-dirs, then hardlink the picks into frames_dir
    e_dir, o_dir = frames_dir.parent / "_e_decode", frames_dir.parent / "_o_decode"
    for d in (e_dir, o_dir):
        if d.exists():
            shutil.rmtree(d)
    if frames_dir.exists():
        for old in frames_dir.glob(f"f_*.{ext}"):   # clear stale frames from a prior run
            old.unlink()
    frames_dir.mkdir(parents=True, exist_ok=True)

    print(f"decoding even ({e_fps:.3f}fps) + odd ({o_fps:.3f}fps) -> frames ...")
    e_files = decode(args.even, e_dir, ext)
    o_files = decode(args.odd, o_dir, ext)
    E, O = len(e_files), len(o_files)
    print(f"  even={E} frames, odd={O} frames")

    if O != E and O != E - 1:
        msg = (f"odd has {O} frames, even has {E} (expected E or E-1). "
               f"{'refusing (--strict)' if args.strict else f'padding {E-O} odd slots with placeholders'}")
        if args.strict:
            sys.exit(f"  ERROR: {msg}")
        print(f"  NOTE: {msg}")

    # slot 2k = even[k]; slot 2k+1 = odd[k] if rendered, else placeholder (dup even[k])
    pad = 0
    slots: dict[int, Path] = {}
    for k in range(E):
        slots[2 * k] = e_files[k]
    for k in range(E):                       # odd slot count tracks even (assume even-length source)
        if k < O:
            slots[2 * k + 1] = o_files[k]
        elif (2 * k + 1) < (E + max(O, E)):  # only fill interior odd slots
            slots[2 * k + 1] = e_files[k]    # placeholder: hold the preceding even frame
            pad += 1

    ordered = [slots[i] for i in sorted(slots)]
    for seq, src in enumerate(ordered):
        link_or_copy(src, frames_dir / f"f_{seq:08d}.{ext}")
    print(f"  interleaved -> {len(ordered)} frames @ {out_fps:.3f}fps"
          + (f"  ({pad} placeholder odd frames — re-run when more odd are rendered)" if pad else ""))

    encode(frames_dir, ext, out_fps, args.crf, args.out, args.audio_from)
    shutil.rmtree(e_dir, ignore_errors=True)
    shutil.rmtree(o_dir, ignore_errors=True)
    if args.clean_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
        print(f"done -> {args.out}  (frame dir removed: --clean-frames)")
    else:
        print(f"done -> {args.out}")
        print(f"  patchable frames kept in {frames_dir}")
        if pad:
            print(f"  {pad} odd slots are placeholders — re-run the same command after rendering "
                  f"more odd frames to patch them in.")


if __name__ == "__main__":
    main()
