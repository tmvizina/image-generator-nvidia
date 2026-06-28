#!/usr/bin/env python3
"""
upscale_master.py — chunked, RESUMABLE full-length master runs on top of
upscale_local.py, for when the whole video's intermediate frames can't fit on
disk. A 19-min 1080p60 clip is ~68k frames; exploded to 4K that's hundreds of GB
of frames — more than a typical drive has free. So instead of one giant pass:

  1. SPLIT  the source into ~N-second video segments (ffmpeg segment muxer,
            stream copy — fast, no re-encode, cuts on keyframes).
  2. For each segment: run upscale_local.py on it (extract -> ncnn x2plus ->
     lossless encode), which cleans its own frames afterward. Peak disk is just
     ONE segment's frames (tens of GB), not the whole movie.
  3. CONCAT the upscaled segments (stream copy) and mux the ORIGINAL audio back.

Resumable: a segment whose upscaled output already exists is skipped, so you can
Ctrl-C / lose power and just re-run the same command — it picks up where it left
off. Never touches the source.

This delegates all the real work (frame format, ncnn-vulkan runner, model
detection, GPU benchmark, cleanup) to upscale_local.py — it just handles the
split / loop / concat so a multi-hour master fits on disk.

Example (true lossless master, fastest tile from the benchmark):
    python upscale_master.py "in.mp4" -o "in_4k_master.mp4" --lossless \
        --tile 256 --threads 4:1:4 \
        --realesrgan-bin "C:/tools/realesrgan/x2plus-ncnn.cmd" \
        --model-dir "C:/tools/realesrgan/models" --segment-seconds 30
"""
from __future__ import annotations

import sys as _utf8
for _s in (_utf8.stdout, _utf8.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL = SCRIPT_DIR / "upscale_local.py"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def has_audio(src: Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a",
                          "-show_entries", "stream=index", "-of", "csv=p=0", str(src)],
                         capture_output=True, text=True).stdout
    return bool(out.strip())


def split_source(src: Path, seg_dir: Path, seconds: int) -> list[Path]:
    """Stream-copy the source video into ~`seconds`-long segments (keyframe-cut).
    Idempotent: if segments already exist, reuse them (resume)."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(seg_dir.glob("src_*.mp4"))
    if existing:
        print(f"  reusing {len(existing)} existing source segments in {seg_dir}")
        return existing
    print(f"  splitting source into ~{seconds}s segments (stream copy) ...")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
         "-map", "0:v:0", "-c", "copy", "-f", "segment",
         "-segment_time", str(seconds), "-reset_timestamps", "1",
         str(seg_dir / "src_%05d.mp4")])
    return sorted(seg_dir.glob("src_*.mp4"))


def concat_and_mux(segs: list[Path], src: Path, out: Path, work: Path, audio: bool):
    """Single ffmpeg pass: concat the upscaled segments (input 0) and, if present,
    mux the ORIGINAL audio (input 1) straight to `out` — no intermediate merged
    copy, so we never need 2x the master's size on disk at assembly time."""
    listfile = work / "_concat.txt"
    # ffmpeg concat demuxer wants forward slashes
    listfile.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in segs))
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listfile)]
    if audio:
        print(f"  concat {len(segs)} segments + mux original audio (one pass) ...")
        cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-shortest"]
    else:
        print(f"  concat {len(segs)} segments (stream copy) ...")
        cmd += ["-c", "copy"]
    cmd += [str(out)]
    run(cmd)
    listfile.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chunked resumable master upscale (wraps upscale_local.py)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="output master (default <input>_4k_master.mp4)")
    ap.add_argument("--segment-seconds", type=int, default=30, help="segment length (default 30)")
    ap.add_argument("--work", type=Path, help="scratch dir (default <input>_master_work)")
    # passthrough to upscale_local.py per segment
    ap.add_argument("--lossless", action="store_true")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--threads", default="4:1:4")
    ap.add_argument("--frame-format", default="bmp")
    ap.add_argument("--codec", default="libx264")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--realesrgan-bin")
    ap.add_argument("--model-dir")
    ap.add_argument("--model", default="realesrgan-x2plus")
    ap.add_argument("--gpu-id", type=int, default=0)
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"no such file: {args.input}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not on PATH")

    out = args.out or args.input.with_name(args.input.stem + "_4k_master.mp4")
    work = args.work or args.input.with_name(args.input.stem + "_master_work")
    src_dir = work / "src_segments"
    up_dir = work / "up_segments"
    up_dir.mkdir(parents=True, exist_ok=True)
    audio = has_audio(args.input)

    print(f"master  : {args.input.name} -> {out.name}")
    print(f"work    : {work}   (segments={args.segment_seconds}s, lossless={args.lossless}, "
          f"tile={args.tile}, threads={args.threads})")

    segs = split_source(args.input, src_dir, args.segment_seconds)
    if not segs:
        sys.exit("no source segments produced")
    print(f"segments: {len(segs)}")

    started = time.time()
    up_segs: list[Path] = []
    done = 0
    for i, seg in enumerate(segs):
        up_seg = up_dir / f"up_{i:05d}.mp4"
        up_segs.append(up_seg)
        if up_seg.exists() and up_seg.stat().st_size > 0:
            print(f"[{i+1}/{len(segs)}] skip (done) {up_seg.name}")
            done += 1
            continue
        cmd = [sys.executable, str(LOCAL), str(seg), "-o", str(up_seg),
               "--no-audio",                       # audio is muxed once at the end
               "--tile", str(args.tile), "--threads", args.threads,
               "--frame-format", args.frame_format, "--model", args.model,
               "--gpu-id", str(args.gpu_id),
               "--work", str(work / "seg_work")]   # reused + cleaned each segment
        if args.lossless:
            cmd += ["--lossless"]
        else:
            cmd += ["--codec", args.codec, "--crf", str(args.crf)]
        if args.realesrgan_bin:
            cmd += ["--realesrgan-bin", args.realesrgan_bin]
        if args.model_dir:
            cmd += ["--model-dir", args.model_dir]
        t0 = time.time()
        print(f"[{i+1}/{len(segs)}] upscaling {seg.name} ...", flush=True)
        run(cmd)
        dt = time.time() - t0
        done_now = i + 1
        avg = (time.time() - started) / max(1, done_now - done)   # per fresh segment
        remaining = (len(segs) - done_now) * avg
        print(f"[{i+1}/{len(segs)}] done in {dt/60:.1f} min  | ETA {remaining/3600:.1f} h")

    print(f"\nassembling master -> {out}")
    concat_and_mux(up_segs, args.input, out, work, audio)
    print(f"done in {(time.time()-started)/3600:.2f} h  ->  {out}")
    print("(scratch left in place for resume safety; delete the *_master_work dir when happy)")


if __name__ == "__main__":
    main()
