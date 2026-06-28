#!/usr/bin/env python3
"""
upscale_local.py — local 1080p -> 4K (native 2x) video upscaler + benchmark for a
single Windows box with an RTX 3080 Ti, built around the precompiled
**realesrgan-ncnn-vulkan** binary (the Vulkan build — NOT the PyTorch version, so
no CUDA/torch install). The point of this tool is the BENCHMARK: it times each
stage and watches the GPU so you can compare this PC against your rented-GPU
pipeline and know whether you're compute-bound or IO/CPU-bound.

Three explicitly timed stages:

  1. EXTRACT  ffmpeg decodes the source into per-frame images in a temp dir.
              Decode only — NO scaling here (the model does the 2x). The frame
              format is configurable (png|bmp|jpg) and defaults to bmp because
              4K *and even 1080p* PNG encode/decode is zlib-compressed and
              CPU-bound; on a fast GPU the PNG codec becomes the bottleneck and
              you end up measuring libpng, not the 3080 Ti. bmp is raw (big on
              disk, ~6 MB/1080p frame, trivial to read); jpg q2 is a smaller,
              still-fast middle ground. See --frame-format.

  2. UPSCALE  realesrgan-ncnn-vulkan in FOLDER mode (input dir -> output dir) so
              the model + Vulkan context load ONCE and stay resident for every
              frame. We never invoke the binary per-frame (that would re-init the
              GPU thousands of times and destroy throughput). Uses the native 2x
              model (realesrgan-x2plus) — we do NOT run an x4 model and downscale,
              which would burn ~4x the compute for the same 3840x2160 result.
              Exposes -t tile, -g gpu, -j load:proc:save threads, -n model.

  3. ENCODE   ffmpeg reassembles the upscaled frames at the ORIGINAL fps and
              copies the original audio track. Configurable codec/quality
              (default libx264 CRF 18; NVENC available). Encode only — no scaling.

Benchmarking (the main event):
  - Each stage is timed separately; we print total frames, seconds/stage, and the
    effective frames/sec of the upscale stage (the GPU stage).
  - During UPSCALE a background thread polls `nvidia-smi` (default every 1s) and
    records GPU utilization % and VRAM use; we report min/avg/max. This is the
    key signal: high util => compute-bound (the GPU is the wall, a faster card
    helps); low util => IO/CPU-bound on frame read/write (a faster --frame-format,
    more -j load/save threads, or faster disk helps, not a faster GPU).
  - A final summary table compares wall-clock against realtime (video duration),
    e.g. "0.24x realtime".

Quick throughput read without processing the whole file: --limit N (only the
first N frames). Scratch frames are cleaned up unless --keep-frames.

Examples:
  # 5-second throughput probe (300 frames @ 60fps), see the GPU numbers fast
  python upscale_local.py clip.mp4 --limit 300

  # full run -> clip_4k.mp4, default bmp frames, libx264 CRF 18
  python upscale_local.py clip.mp4 -o clip_4k.mp4

  # NVENC encode, jpg frames, explicit tile + threads, keep frames for inspection
  python upscale_local.py clip.mp4 --codec hevc_nvenc --frame-format jpg \
      --tile 256 --threads 2:2:2 --keep-frames

  # see every command without running anything
  python upscale_local.py clip.mp4 --dry-run
"""
from __future__ import annotations

# Force UTF-8 so status glyphs (checkmarks, arrows) don't crash a non-UTF-8
# (cp1252) Windows console.
import sys as _utf8_console_guard
for _s in (_utf8_console_guard.stdout, _utf8_console_guard.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# realesrgan-ncnn-vulkan's -f (output format) supports jpg/png/webp only — NOT
# bmp. Its INPUT decoder (stb_image) does read bmp/jpg/png, so bmp is fine for
# the extracted frames it reads, just not for the frames it writes.
EXTRACT_FORMATS = ("bmp", "jpg", "png")
UPSCALE_FORMATS = ("jpg", "png", "webp")


# ----------------------------------------------------------------------------- discovery
def find_realesrgan(override: str | None) -> str | None:
    """Locate the realesrgan-ncnn-vulkan binary: --realesrgan-bin, then
    $REALESRGAN_BIN, then PATH, then alongside this script (./, ./realesrgan/,
    ./bin/). Returns a runnable path/name or None."""
    names = ["realesrgan-ncnn-vulkan", "realesrgan-ncnn-vulkan.exe"]
    cands: list[str] = []
    if override:
        cands.append(override)
    if os.environ.get("REALESRGAN_BIN"):
        cands.append(os.environ["REALESRGAN_BIN"])
    for n in names:
        w = shutil.which(n)
        if w:
            cands.append(w)
    for base in (SCRIPT_DIR, Path.cwd()):
        for sub in (".", "realesrgan", "bin", "realesrgan-ncnn-vulkan"):
            for n in names:
                p = base / sub / n
                if p.is_file():
                    cands.append(str(p))
    for c in cands:
        if Path(c).is_file() or shutil.which(c):
            return c
    return None


def resolve_model(model_dir: str | None, bin_path: str, model: str
                  ) -> tuple[Path | None, str | None, list[str]]:
    """Pick the -m models folder (explicit override, else a 'models' dir next to
    the binary — passing it explicitly means the run works from any CWD) AND the
    actual model stem to feed -n. The binary loads <dir>/<name>.param + .bin, so
    -n must match the on-disk stem; NCNN x2plus ships as both 'realesrgan_x2plus'
    (HuggingFace) and 'realesrgan-x2plus' (stock-binary style), so we accept
    either by swapping -/_ . Returns (dir_or_None, resolved_name_or_None, stems)."""
    if model_dir:
        cand: Path | None = Path(model_dir)
    else:
        beside = Path(bin_path).resolve().parent / "models"
        cand = beside if beside.is_dir() else None
    if not cand or not cand.is_dir():
        return cand, model, []                 # no dir to inspect; keep requested name
    stems = sorted({p.stem for p in cand.glob("*.param")})
    norm = lambda s: s.lower().replace("-", "").replace("_", "")
    if model in stems:
        return cand, model, stems
    for s in stems:                            # tolerate -/_ and case differences
        if norm(s) == norm(model):
            return cand, s, stems
    return cand, None, stems                    # dir exists but no matching model


# ----------------------------------------------------------------------------- ffprobe
def run_capture(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def probe(src: Path) -> dict:
    """fps / frame count / dimensions / has-audio from the source video."""
    out = run_capture([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,nb_frames,width,height,duration",
        "-of", "json", str(src),
    ])
    st = json.loads(out)["streams"][0]
    num, den = (st["r_frame_rate"].split("/") + ["1"])[:2]
    fps = float(num) / float(den or 1)
    nb = st.get("nb_frames")
    if nb in (None, "N/A"):
        dur = float(st.get("duration") or 0)
        if not dur:
            dur = float(run_capture(["ffprobe", "-v", "error", "-show_entries",
                                     "format=duration", "-of", "csv=p=0", str(src)]).strip() or 0)
        nb = int(round(dur * fps)) if dur else 0
    else:
        nb = int(nb)
    has_audio = bool(run_capture([
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", str(src),
    ]).strip())
    return {"fps": fps, "frames": nb, "w": int(st["width"]),
            "h": int(st["height"]), "audio": has_audio}


# ----------------------------------------------------------------------------- GPU monitor
class GpuMonitor(threading.Thread):
    """Polls `nvidia-smi` on a background thread for utilization % and VRAM MB on
    one GPU. Start before the upscale, stop() after. Degrades gracefully: if
    nvidia-smi is missing or a poll fails, it records nothing and never raises."""

    def __init__(self, gpu_id: int, interval: float):
        super().__init__(daemon=True)
        self.gpu_id = max(0, gpu_id)   # nvidia-smi has no "auto"; -1/auto -> gpu 0
        self.interval = interval
        self._stop_evt = threading.Event()   # not _stop: Thread uses that name internally
        self.util: list[float] = []
        self.vram: list[float] = []
        self.vram_total: float | None = None
        self.available = shutil.which("nvidia-smi") is not None

    def _poll_once(self) -> None:
        out = run_capture([
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits", "-i", str(self.gpu_id),
        ])
        u, used, total = (x.strip() for x in out.strip().splitlines()[0].split(","))
        self.util.append(float(u))
        self.vram.append(float(used))
        self.vram_total = float(total)

    def run(self) -> None:
        if not self.available:
            return
        while not self._stop_evt.is_set():
            try:
                self._poll_once()
            except Exception:
                pass   # transient nvidia-smi hiccup — keep sampling
            self._stop_evt.wait(self.interval)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=self.interval + 2)

    def summary(self) -> dict | None:
        if not self.util:
            return None
        return {
            "n": len(self.util),
            "util": (min(self.util), statistics.mean(self.util), max(self.util)),
            "vram": (min(self.vram), statistics.mean(self.vram), max(self.vram)),
            "vram_total": self.vram_total,
        }


# ----------------------------------------------------------------------------- stages
def clean_dir(d: Path) -> None:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)


def extract_cmd(src: Path, frames_in: Path, fmt: str, limit: int | None) -> list[str]:
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-i", str(src)]
    if limit:
        cmd += ["-frames:v", str(limit)]          # only the first N frames
    # -vsync 0 / -fps_mode passthrough: one output image per decoded frame, no
    # frame dup/drop. Decode only; NO -vf scale (the model does the upscaling).
    cmd += ["-fps_mode", "passthrough"]
    if fmt == "jpg":
        cmd += ["-qscale:v", "2"]                 # high-quality jpg (low CPU vs png)
    elif fmt == "bmp":
        pass                                      # raw, fastest to write/read
    elif fmt == "png":
        cmd += ["-compression_level", "1"]        # least zlib effort; png is still slow
    cmd += [str(frames_in / f"frame_%08d.{fmt}")]
    return cmd


def upscale_cmd(bin_path: str, frames_in: Path, frames_up: Path, args,
                model_dir: Path | None) -> list[str]:
    cmd = [bin_path,
           "-i", str(frames_in),
           "-o", str(frames_up),
           "-n", args.model,
           "-s", str(args.scale),
           "-t", str(args.tile),
           "-g", str(args.gpu_id),
           "-j", args.threads,
           "-f", args.up_format]
    if model_dir is not None:
        cmd += ["-m", str(model_dir)]
    return cmd


def encode_cmd(frames_up: Path, src: Path, out: Path, fps: float, info: dict, args) -> list[str]:
    map_audio = info["audio"] and not args.no_audio
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats",
           "-framerate", f"{fps:.6f}", "-start_number", "1",
           "-i", str(frames_up / f"frame_%08d.{args.up_format}")]
    if map_audio:
        cmd += ["-i", str(src)]
    cmd += ["-map", "0:v:0"]
    if map_audio:
        cmd += ["-map", "1:a:0"]
    if args.lossless:
        # TRUE MASTER: libx264rgb at qp 0 is mathematically lossless AND keeps the
        # upscaler's RGB exactly (no yuv420p chroma subsampling). High 4:4:4
        # Predictive in MP4. Requires lossless PNG frames upstream (enforced in main).
        cmd += ["-c:v", "libx264rgb", "-qp", "0", "-preset", args.preset or "medium",
                "-pix_fmt", "gbrp"]
    elif "nvenc" in args.codec:
        cmd += ["-c:v", args.codec, "-preset", args.preset or "p5", "-rc", "vbr",
                "-cq", str(args.crf), "-b:v", "0", "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", args.codec, "-preset", args.preset or "medium",
                "-crf", str(args.crf), "-pix_fmt", "yuv420p"]
    cmd += ["-r", f"{fps:.6f}"]
    if map_audio:
        cmd += ["-c:a", args.audio_codec]         # default: copy the original track
    cmd += [str(out)]
    return cmd


def timed(label: str, cmd: list[str], dry_run: bool) -> float:
    print(f"\n[{label}] " + " ".join(_q(c) for c in cmd))
    if dry_run:
        return 0.0
    t0 = time.time()
    subprocess.run(cmd, check=True)
    return time.time() - t0


def _q(s: str) -> str:
    return f'"{s}"' if " " in s else s


def count_frames(d: Path, ext: str) -> int:
    return sum(1 for _ in d.glob(f"frame_*.{ext}"))


# ----------------------------------------------------------------------------- report
def fmt_fps(n: int, secs: float) -> str:
    return f"{n / secs:7.1f}" if secs > 0 else "    n/a"


def print_summary(src: Path, out: Path, info: dict, n_frames: int, total_src: int,
                  fps: float, t_extract: float, t_upscale: float, t_encode: float,
                  gpu: dict | None, args) -> None:
    t_total = t_extract + t_upscale + t_encode
    duration = n_frames / fps if fps else 0.0          # seconds of video processed
    bar = "=" * 60
    print("\n" + bar)
    print("BENCHMARK".center(60))
    print(bar)
    print(f"input            {src.name}   {info['w']}x{info['h']} @ {fps:.3f} fps  audio={info['audio']}")
    vcodec = "libx264rgb -qp0 LOSSLESS (RGB master)" if args.lossless else f"{args.codec} crf/cq {args.crf}"
    print(f"output           {out.name}   {info['w']*args.scale}x{info['h']*args.scale}  "
          f"({args.model}, x{args.scale})  [{vcodec}]")
    limited = f"  (of {total_src} total — --limit {args.limit})" if args.limit else ""
    print(f"frames           {n_frames}{limited}")
    print(f"video duration   {duration:.2f} s (processed)")
    print(f"frame format     extract={args.frame_format}  upscaled={args.up_format}  "
          f"tile={args.tile}  threads(-j)={args.threads}  gpu={args.gpu_id}")

    print(f"\n{'stage':<10}{'seconds':>10}{'frames/s':>12}")
    print(f"{'extract':<10}{t_extract:>10.2f}{fmt_fps(n_frames, t_extract):>12}")
    print(f"{'upscale':<10}{t_upscale:>10.2f}{fmt_fps(n_frames, t_upscale):>12}   <- GPU stage")
    print(f"{'encode':<10}{t_encode:>10.2f}{fmt_fps(n_frames, t_encode):>12}")
    print(f"{'total':<10}{t_total:>10.2f}")

    if gpu:
        umin, uavg, umax = gpu["util"]
        vmin, vavg, vmax = gpu["vram"]
        vtot = gpu["vram_total"]
        print(f"\nGPU during upscale  (gpu {max(0, args.gpu_id)}, {args.gpu_poll_interval:g}s poll, "
              f"{gpu['n']} samples)")
        print(f"  util %     min {umin:.0f}   avg {uavg:.0f}   max {umax:.0f}")
        print(f"  VRAM MB    min {vmin:.0f}  avg {vavg:.0f}  max {vmax:.0f}"
              + (f"   / {vtot:.0f} total" if vtot else ""))
    elif not shutil.which("nvidia-smi"):
        print("\nGPU during upscale  (nvidia-smi not on PATH — GPU stats skipped)")
    else:
        print("\nGPU during upscale  (no samples captured — stage too short for the poll interval?)")

    print("\nthroughput")
    if t_upscale > 0:
        print(f"  upscale    {n_frames / t_upscale:6.1f} frames/s   ->   "
              f"{duration / t_upscale:.2f}x realtime")
    if t_total > 0:
        print(f"  pipeline   {n_frames / t_total:6.1f} frames/s   ->   "
              f"{duration / t_total:.2f}x realtime")

    # The headline interpretation: what the GPU util number means for YOU.
    if gpu:
        uavg = gpu["util"][1]
        print("\nread")
        if uavg >= 90:
            print(f"  GPU util avg {uavg:.0f}% -> COMPUTE-BOUND. The 3080 Ti is the wall; the")
            print("  upscale frames/s above is what this card can do. A faster GPU (or the")
            print("  rented one) is the only big lever; frame format/threads won't help much.")
        elif uavg <= 60:
            print(f"  GPU util avg {uavg:.0f}% -> IO/CPU-BOUND. The GPU is starved waiting on")
            print("  frame read/write, not computing. Levers: faster --frame-format (bmp), more")
            print("  -j load/save threads (e.g. 2:2:2 or 4:4:4), or a faster disk for the temp dir.")
        else:
            print(f"  GPU util avg {uavg:.0f}% -> PARTIALLY fed. Some headroom: try a faster")
            print("  --frame-format or more -j load/save threads and watch if util (and fps) climb.")
    print(bar)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Local 1080p->4K (native 2x) video upscaler + benchmark "
                    "(realesrgan-ncnn-vulkan, Vulkan).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="input video (e.g. 1080p60 mp4)")
    ap.add_argument("-o", "--out", type=Path, help="output 4K video (default: <input>_4k.mp4)")
    # frames
    ap.add_argument("--frame-format", choices=EXTRACT_FORMATS, default="bmp",
                    help="extracted-frame format the model READS (default bmp: raw, "
                         "fast; png is CPU-bound and can bottleneck the GPU)")
    ap.add_argument("--up-format", choices=UPSCALE_FORMATS, default="jpg",
                    help="format the model WRITES (default jpg; realesrgan -f can't do bmp)")
    # realesrgan knobs
    ap.add_argument("--model", "-n", default="realesrgan-x2plus",
                    help="model name (default realesrgan-x2plus, native 2x)")
    ap.add_argument("--scale", "-s", type=int, default=2,
                    help="upscale ratio, must match the model (default 2)")
    ap.add_argument("--tile", "-t", type=int, default=512,
                    help="tile size (default 512: big enough to beat the binary's tiny "
                         "200px auto, safe on 12GB. 0=auto; lower to 256/128 if you OOM; "
                         "raise toward 1024 for a bit more throughput)")
    ap.add_argument("--gpu-id", "-g", type=int, default=0, help="GPU id (default 0)")
    ap.add_argument("--threads", "-j", default="1:2:2",
                    help="load:proc:save thread counts (default 1:2:2; raise load/save "
                         "if IO-bound, e.g. 2:2:2 / 4:4:4)")
    ap.add_argument("--realesrgan-bin", help="path to realesrgan-ncnn-vulkan (else PATH/$REALESRGAN_BIN/beside script)")
    ap.add_argument("--model-dir", help="models folder for -m (else 'models' beside the binary)")
    # encode knobs
    ap.add_argument("--codec", default="libx264",
                    help="video codec: libx264 (default) | libx265 | h264_nvenc | hevc_nvenc")
    ap.add_argument("--crf", type=int, default=18,
                    help="quality: CRF for libx264/265, CQ for NVENC (default 18; lower=better)")
    ap.add_argument("--preset", default="",
                    help="encoder preset (default: medium for x264/5, p5 for nvenc)")
    ap.add_argument("--audio-codec", default="copy", help="audio codec (default copy = keep original)")
    ap.add_argument("--no-audio", action="store_true", help="drop the audio track")
    ap.add_argument("--lossless", action="store_true",
                    help="true master: bit-exact RGB via libx264rgb -qp 0 (no chroma loss); "
                         "forces PNG frames. Overrides --codec/--crf. Big files.")
    # benchmark / qol
    ap.add_argument("--limit", type=int, help="only process the first N frames (quick throughput read)")
    ap.add_argument("--gpu-poll-interval", type=float, default=1.0, help="nvidia-smi poll seconds (default 1.0)")
    ap.add_argument("--work", type=Path, help="scratch dir (default: <input>_work)")
    ap.add_argument("--keep-frames", action="store_true", help="keep extracted + upscaled frames")
    ap.add_argument("--dry-run", action="store_true", help="print every command, run nothing")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"no such file: {args.input}")

    # A lossless final encode of lossy frames isn't a true master — force PNG out
    # (input frames default to bmp, already lossless).
    if args.lossless and args.up_format != "png":
        print(f"note: --lossless forces --up-format png (was {args.up_format}) so the "
              f"whole chain stays lossless.")
        args.up_format = "png"

    # ---- preflight: tools must exist (clear errors, not a stack trace mid-run) ----
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"✗ {tool} not on PATH. Install ffmpeg (winget install Gyan.FFmpeg) "
                     f"and reopen the shell. See README.")
    bin_path = find_realesrgan(args.realesrgan_bin)
    if not bin_path:
        sys.exit("✗ realesrgan-ncnn-vulkan not found. Download the Vulkan binary "
                 "(github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases), then put it on "
                 "PATH, set $REALESRGAN_BIN, pass --realesrgan-bin, or drop it beside this "
                 "script. See README.")
    model_dir, resolved_model, stems = resolve_model(args.model_dir, bin_path, args.model)
    if resolved_model and resolved_model != args.model:
        print(f"note: using model '{resolved_model}' found in {model_dir} "
              f"(requested '{args.model}').")
        args.model = resolved_model
    elif resolved_model is None and not args.dry_run:
        where = model_dir if model_dir else "(no models dir found)"
        avail = ", ".join(stems) if stems else "none"
        print(f"⚠ model '{args.model}' (.param/.bin) not found in {where}. Available: {avail}. "
              f"The stock binary ships only x4 models — download realesrgan_x2plus.param/.bin "
              f"(see README) or pass --model <stem>. Continuing; the binary will error if it's "
              f"truly missing.")

    info = probe(args.input)
    fps = info["fps"]
    out = args.out or args.input.with_name(args.input.stem + "_4k.mp4")
    work = args.work or args.input.with_name(args.input.stem + "_work")
    frames_in = work / "frames_in"
    frames_up = work / "frames_up"

    total_src = info["frames"]
    planned = min(total_src, args.limit) if args.limit else total_src
    print(f"input    {args.input.name}  {info['w']}x{info['h']} @ {fps:.3f}fps  "
          f"frames={total_src}  audio={info['audio']}")
    print(f"target   {info['w']*args.scale}x{info['h']*args.scale}  model={args.model}  "
          f"frames_to_process={planned}{'  [--limit]' if args.limit else ''}")
    print(f"binary   {bin_path}")
    print(f"work     {work}")
    print(f"out      {out}")

    if not args.dry_run:
        clean_dir(frames_in)
        clean_dir(frames_up)
    out.parent.mkdir(parents=True, exist_ok=True)

    # ---- STAGE 1: EXTRACT ----
    t_extract = timed("EXTRACT", extract_cmd(args.input, frames_in, args.frame_format, args.limit),
                      args.dry_run)
    n_frames = planned if args.dry_run else count_frames(frames_in, args.frame_format)
    if not args.dry_run and n_frames == 0:
        sys.exit("✗ no frames extracted — check the input video / ffmpeg output above.")

    # ---- STAGE 2: UPSCALE (GPU monitored) ----
    mon = GpuMonitor(args.gpu_id, args.gpu_poll_interval)
    if not args.dry_run:
        mon.start()
    try:
        t_upscale = timed("UPSCALE", upscale_cmd(bin_path, frames_in, frames_up, args, model_dir),
                          args.dry_run)
    finally:
        if not args.dry_run:
            mon.stop()
    gpu = None if args.dry_run else mon.summary()
    if not args.dry_run:
        up_count = count_frames(frames_up, args.up_format)
        if up_count != n_frames:
            print(f"⚠ upscaled {up_count} frames but extracted {n_frames} — "
                  f"some frames may have failed; encode will use what's present.")
        n_frames = up_count or n_frames

    # ---- STAGE 3: ENCODE ----
    t_encode = timed("ENCODE", encode_cmd(frames_up, args.input, out, fps, info, args), args.dry_run)

    if args.dry_run:
        print("\n(dry run — nothing executed)")
        return

    print_summary(args.input, out, info, n_frames, total_src, fps,
                  t_extract, t_upscale, t_encode, gpu, args)

    if args.keep_frames:
        print(f"\nframes kept: {frames_in} , {frames_up}")
    else:
        shutil.rmtree(work, ignore_errors=True)
        print(f"\ncleaned scratch {work}  (use --keep-frames to keep)")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
