#!/usr/bin/env python3
"""
batch_upscale.py — split a long video into fixed-length segments, upscale each
one to 4K with upscale_video.py (sequentially, on one GPU), then losslessly
stitch the finished segments back into a single 4K file.

WHY segments (vs. just running upscale_video.py on the whole file):
  * you get a finished, watchable 4K piece every segment instead of after days,
  * scratch disk only ever holds ONE segment's frames at a time,
  * a bad segment is isolated from the rest.
It is NOT faster than one big run on a single GPU — same frames, same speed,
sequential either way. The win is manageability + resumability. To go faster you
parallelise segments across multiple GPUs (a segment is the unit you'd shard).

RESUMABLE at two levels:
  * a segment whose *_4k.mp4 already exists is skipped entirely,
  * within a segment, upscale_video.py skips chunks it already rendered.
So you can Ctrl-C / lose the box and just re-run the same command.

STITCH is lossless: the segment 4K videos are concatenated with `-c copy`
(no re-encode), then the ORIGINAL source audio is muxed back on in one pass
(keeps perfect A/V sync even if --fps changed the frame rate).

Examples:
    # preview the plan only (no rendering): how many segments, frames, ETA
    python batch_upscale.py "in.mp4" --dry-run

    # the real run: 5-min segments, 30fps, esrgan, stitched into in_4k_full.mp4
    python batch_upscale.py "in.mp4" --segment-minutes 5 --fps 30 \
        --mode esrgan --comfy-url http://127.0.0.1:8188

    # leave segments separate (don't stitch), 60fps
    python batch_upscale.py "in.mp4" --fps 60 --no-stitch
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
import math
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DRIVER = SCRIPT_DIR / "upscale_video.py"


def run(cmd: list[str], **kw) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def probe_duration_fps(src: Path) -> tuple[float, float]:
    out = run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate", "-show_entries", "format=duration",
        "-of", "json", str(src),
    ])
    d = json.loads(out)
    dur = float(d["format"]["duration"])
    num, den = (d["streams"][0]["r_frame_rate"].split("/") + ["1"])[:2]
    fps = float(num) / float(den or 1)
    return dur, fps


def hhmmss(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def cut_segment(src: Path, dest: Path, start: float, length: float, fps: float | None):
    """Frame-accurate re-encoded cut (so chunk boundaries + fps are exact)."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(src),
           "-t", f"{length:.3f}"]
    if fps:
        cmd += ["-r", str(fps)]
    cmd += ["-c:v", "libx264", "-crf", "12", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", str(dest)]
    subprocess.run(cmd, check=True)


def stitch(seg_4k: list[Path], src: Path, out: Path):
    """Lossless concat of segment VIDEO + mux of the ORIGINAL full audio track."""
    listfile = out.parent / "_segments.txt"
    listfile.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in seg_4k))
    merged = out.parent / "_merged_video.mp4"
    # concat video only, stream-copy (lossless, no re-encode)
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
         "-i", str(listfile), "-map", "0:v:0", "-an", "-c", "copy", str(merged)])
    # has the source any audio?
    has_audio = bool(run(["ffprobe", "-v", "error", "-select_streams", "a",
                          "-show_entries", "stream=index", "-of", "csv=p=0",
                          str(src)]).strip())
    if has_audio:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(merged), "-i", str(src),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
             "-b:a", "256k", "-shortest", str(out)])
        merged.unlink(missing_ok=True)
    else:
        merged.replace(out)
    listfile.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description="segmented 1080p->4K upscale + lossless stitch")
    ap.add_argument("source", type=Path)
    ap.add_argument("--segment-minutes", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=None,
                    help="output/processing fps (default: source fps). lower = fewer frames = faster")
    ap.add_argument("--mode", choices=["sdxl", "esrgan"], default="esrgan")
    ap.add_argument("--chunk-size", type=int, default=30)
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--out", type=Path, help="final stitched 4K file (default: <src>_4k_full.mp4)")
    ap.add_argument("--work-root", type=Path, help="where segments live (default: <src>_batch)")
    ap.add_argument("--no-stitch", action="store_true", help="leave segments separate")
    ap.add_argument("--start-segment", type=int, default=0, help="skip segments before this index")
    ap.add_argument("--s-per-frame", type=float, default=2.5, help="for ETA estimate only")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit (no rendering)")
    args = ap.parse_args()

    if not args.source.exists():
        sys.exit(f"no such file: {args.source}")
    if not DRIVER.exists():
        sys.exit(f"driver not found: {DRIVER}")

    dur, src_fps = probe_duration_fps(args.source)
    out_fps = args.fps or src_fps
    seg_len = args.segment_minutes * 60.0
    n_seg = max(1, math.ceil(dur / seg_len))
    frames_per_full_seg = int(round(seg_len * out_fps))

    work_root = args.work_root or args.source.with_name(args.source.stem + "_batch")
    seg_dir = work_root / "segments"
    final_out = args.out or args.source.with_name(args.source.stem + "_4k_full.mp4")

    total_frames = int(round(dur * out_fps))
    eta_s = total_frames * args.s_per_frame
    print(f"source   : {args.source.name}  {hhmmss(dur)}  src={src_fps:.3f}fps")
    print(f"output   : 3840x2160  mode={args.mode}  fps={out_fps:.3f}  chunk={args.chunk_size}")
    print(f"segments : {n_seg} x {args.segment_minutes:g} min  "
          f"(~{frames_per_full_seg} frames each, {total_frames} total)")
    print(f"seg dir  : {seg_dir}")
    print(f"final    : {final_out if not args.no_stitch else '(--no-stitch: segments left separate)'}")
    print(f"est time : ~{eta_s/3600:.1f} h total @ {args.s_per_frame:.2f}s/frame "
          f"(~{frames_per_full_seg*args.s_per_frame/3600:.1f} h per full segment)")

    plan = []
    for i in range(n_seg):
        start = i * seg_len
        length = min(seg_len, dur - start)
        plan.append((i, start, length))
        if args.dry_run:
            print(f"  seg {i:03d}: {hhmmss(start)} -> {hhmmss(start+length)}  "
                  f"({length:.1f}s, ~{int(round(length*out_fps))} frames)")

    if args.dry_run:
        print("\n(dry run — nothing rendered)")
        return

    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_4k_files: list[Path] = []
    for i, start, length in plan:
        seg = seg_dir / f"seg_{i:03d}.mp4"
        seg_4k = seg_dir / f"seg_{i:03d}_4k.mp4"
        seg_4k_files.append(seg_4k)
        if i < args.start_segment:
            print(f"[seg {i+1}/{n_seg}] skip (< --start-segment)")
            continue
        if seg_4k.exists() and seg_4k.stat().st_size > 0:
            print(f"[seg {i+1}/{n_seg}] skip (done) {seg_4k.name}")
            continue
        # 1) cut (resumable: only if the source segment isn't already cut)
        if not (seg.exists() and seg.stat().st_size > 0):
            print(f"[seg {i+1}/{n_seg}] cut {hhmmss(start)}..{hhmmss(start+length)} -> {seg.name}")
            cut_segment(args.source, seg, start, length, args.fps)
        # 2) upscale (driver is itself chunk-resumable)
        print(f"[seg {i+1}/{n_seg}] upscale -> {seg_4k.name}")
        cmd = [sys.executable, str(DRIVER), str(seg), "-o", str(seg_4k),
               "--mode", args.mode, "--chunk-size", str(args.chunk_size),
               "--comfy-url", args.comfy_url]
        subprocess.run(cmd, check=True)

    if args.no_stitch:
        print(f"\ndone — {len(seg_4k_files)} segments in {seg_dir} (not stitched)")
        return

    print(f"\nstitching {len(seg_4k_files)} segments -> {final_out}")
    stitch(seg_4k_files, args.source, final_out)
    print(f"done -> {final_out}")


if __name__ == "__main__":
    main()
