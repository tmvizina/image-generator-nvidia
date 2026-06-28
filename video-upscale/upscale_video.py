#!/usr/bin/env python3
"""
upscale_video.py — 1080p -> 4K video upscaling on a self-hosted ComfyUI
(SDXL tile-refine, the "Route B" pipeline), driven over the HTTP API.

A 15-20 minute clip is ~28k-36k frames. That cannot live in one ComfyUI graph
on a 12 GB card, and a single graph gives you no resume if it dies at frame
25,000. So this driver:

  1. ffprobe   -> read fps / frame count / has-audio from the source,
  2. ffmpeg    -> explode the source into lossless PNG frames (once),
  3. per chunk -> patch workflows/<json>, point ComfyUI's VHS_LoadImages at a
                  WINDOW of frames (skip_first_images + image_load_cap), queue it,
                  wait, and pull the chunk's mp4 back via /view,
  4. ffmpeg    -> concat the chunk mp4s (stream copy, no re-encode) and mux the
                  ORIGINAL audio track back on.

Resumable: a chunk whose mp4 already exists in <work>/chunks/ is skipped, so you
can Ctrl-C / lose the box and just re-run the same command. Never deletes the
source. Mirrors generate.py: plain `python`, no Docker, point --comfy-url at a
local or tunneled ComfyUI.

Two modes:
  --mode sdxl    UltimateSDUpscale tile refine (video_upscale_sdxl.api.json).
                 Best detail, SLOW: seconds-to-tens-of-seconds PER FRAME on a
                 3080 Ti at 4K. A 20 min clip is a multi-DAY render. Test on a
                 short --preview-seconds slice first and read the printed ETA.
  --mode esrgan  4x-UltraSharp model only, downscaled to UHD
                 (video_upscale_esrgan.api.json). No diffusion, no per-frame
                 hallucination, no flicker; many frames/sec. Use this for the
                 bulk of a long clip; reserve sdxl for hero shots.

Requirements (pip install --break-system-packages if needed):
    requests
ComfyUI custom nodes:
    ComfyUI-VideoHelperSuite   (VHS_LoadImages / VHS_VideoCombine)
    ComfyUI_UltimateSDUpscale  (UltimateSDUpscale)   [sdxl mode only]
Models (in the ComfyUI model dirs):
    an SDXL checkpoint (default juggernautXL_v9.safetensors)   [sdxl mode]
    upscale_models/4x-UltraSharp.pth
External: ffmpeg + ffprobe on PATH (on the SAME box as the frames).

Examples:
    # measure speed on a 20s slice before committing to the whole thing
    python upscale_video.py in.mp4 --mode sdxl --preview-seconds 20

    # the real run, local ComfyUI
    python upscale_video.py in.mp4 -o out_4k.mp4 --mode sdxl \
        --comfy-url http://127.0.0.1:8188 --chunk-size 120

    # fast model-only pass
    python upscale_video.py in.mp4 -o out_4k.mp4 --mode esrgan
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
import copy
import json
import math
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install --break-system-packages requests")

SCRIPT_DIR = Path(__file__).resolve().parent
WF_DIR = SCRIPT_DIR / "workflows"
WF = {
    "sdxl": WF_DIR / "video_upscale_sdxl.api.json",
    "esrgan": WF_DIR / "video_upscale_esrgan.api.json",
}


# ----------------------------------------------------------------------------- ffprobe / ffmpeg
def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def probe(src: Path) -> dict:
    out = run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate,nb_frames,width,height,duration",
        "-of", "json", str(src),
    ])
    st = json.loads(out)["streams"][0]
    num, den = (st["r_frame_rate"].split("/") + ["1"])[:2]
    fps = float(num) / float(den or 1)
    nb = st.get("nb_frames")
    if nb in (None, "N/A"):
        dur = float(st.get("duration") or 0) or probe_duration(src)
        nb = int(round(dur * fps))
    else:
        nb = int(nb)
    has_audio = bool(run([
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", str(src),
    ]).strip())
    return {"fps": fps, "frames": nb, "w": int(st["width"]),
            "h": int(st["height"]), "audio": has_audio}


def probe_duration(src: Path) -> float:
    return float(run(["ffprobe", "-v", "error", "-show_entries",
                      "format=duration", "-of", "csv=p=0", str(src)]).strip() or 0)


def extract_frames(src: Path, frames_dir: Path, fps: float, preview_s: float | None,
                   start_s: float | None = None):
    frames_dir.mkdir(parents=True, exist_ok=True)
    if any(frames_dir.glob("*.png")):
        print(f"  frames already extracted in {frames_dir} (delete to re-extract)")
        return
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats"]
    if start_s:
        # input seek: fast, and frame-exact here because the resume point is a
        # cloud-segment boundary, which the segment muxer cut on a keyframe.
        cmd += ["-ss", str(start_s)]
    cmd += ["-i", str(src)]
    if preview_s:
        cmd += ["-t", str(preview_s)]
    cmd += ["-vsync", "0", "-qscale:v", "1", str(frames_dir / "f_%08d.png")]
    print(f"  extracting frames -> {frames_dir} "
          f"{'(from %.3fs) ' % start_s if start_s else ''}...")
    subprocess.run(cmd, check=True)


# ----------------------------------------------------------------------------- ComfyUI API
def load_graph(mode: str, frames_dir: Path, fps: float, overrides: dict) -> dict:
    g = json.loads(WF[mode].read_text())
    g["5"]["inputs"]["directory"] = str(frames_dir)
    g["7"]["inputs"]["frame_rate"] = round(fps, 4)
    if mode == "sdxl":
        si = g["6"]["inputs"]
        for k in ("ckpt_name",):
            if overrides.get(k):
                g["1"]["inputs"]["ckpt_name"] = overrides[k]
        for k in ("steps", "denoise", "cfg", "tile_width", "tile_height", "seed"):
            if overrides.get(k) is not None:
                si[k] = overrides[k]
        si["tile_height"] = si.get("tile_height", overrides.get("tile_width"))
    if mode == "esrgan":
        # encode controls — defaults (NVENC h264 @ bitrate Mbit) MATCH the cloud
        # pod so regenerated chunks splice into pod output with no seam. Fall back
        # to libx264 if this box's ComfyUI/ffmpeg has no h264_nvenc.
        so = g["7"]["inputs"]
        if overrides.get("upscale_model"):
            g["4"]["inputs"]["model_name"] = overrides["upscale_model"]
        if overrides.get("encoder") == "libx264":
            so["format"] = "video/h264-mp4"
            so["crf"] = overrides.get("crf") or 12
            so.pop("bitrate", None); so.pop("megabit", None)
        else:
            so["format"] = "video/nvenc_h264-mp4"
            so["megabit"] = True
            if overrides.get("bitrate_mbit"):
                so["bitrate"] = overrides["bitrate_mbit"]
    return g


def queue_chunk(comfy: str, cid: str, graph: dict, offset: int, cap: int,
                prefix: str, nth: int = 1) -> str:
    g = copy.deepcopy(graph)
    g["5"]["inputs"]["skip_first_images"] = offset
    g["5"]["inputs"]["image_load_cap"] = cap
    g["5"]["inputs"]["select_every_nth"] = nth
    g["7"]["inputs"]["filename_prefix"] = prefix
    r = requests.post(f"{comfy}/prompt", json={"prompt": g, "client_id": cid}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"/prompt rejected ({r.status_code}): {r.text[:800]}")
    return r.json()["prompt_id"]


def wait_for(comfy: str, pid: str, poll: float = 2.0) -> dict:
    while True:
        h = requests.get(f"{comfy}/history/{pid}", timeout=30).json()
        if pid in h:
            entry = h[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI errored on {pid}: "
                                   f"{json.dumps(status)[:1200]}")
            if entry.get("outputs"):
                return entry["outputs"]
        time.sleep(poll)


def fetch_video(comfy: str, outputs: dict, dest: Path):
    for node in outputs.values():
        for key in ("gifs", "videos", "images"):
            for item in node.get(key, []) or []:
                if item.get("filename", "").lower().endswith((".mp4", ".mkv", ".webm")):
                    r = requests.get(f"{comfy}/view", params={
                        "filename": item["filename"],
                        "subfolder": item.get("subfolder", ""),
                        "type": item.get("type", "output"),
                    }, timeout=300)
                    r.raise_for_status()
                    dest.write_bytes(r.content)
                    return
    raise RuntimeError("no video file found in ComfyUI outputs for this chunk")


# ----------------------------------------------------------------------------- assemble
def concat_and_mux(chunks: list[Path], src: Path, out: Path, has_audio: bool):
    listfile = out.parent / "_concat.txt"
    listfile.write_text("".join(f"file '{c.resolve()}'\n" for c in chunks))
    merged = out.parent / "_merged_video.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
         "-i", str(listfile), "-c", "copy", str(merged)])
    if has_audio:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(merged), "-i", str(src),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
             "-b:a", "256k", "-shortest", str(out)])
        merged.unlink(missing_ok=True)
    else:
        merged.replace(out)
    listfile.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="1080p->4K video upscale via ComfyUI")
    ap.add_argument("source", type=Path, help="input video (e.g. 1080p mp4)")
    ap.add_argument("-o", "--out", type=Path, help="output 4K mp4 (default: <src>_4k.mp4)")
    ap.add_argument("--mode", choices=["sdxl", "esrgan"], default="sdxl")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--work", type=Path, help="scratch dir (default: <src>_work)")
    ap.add_argument("--chunk-size", type=int, default=120, help="frames per ComfyUI prompt")
    ap.add_argument("--preview-seconds", type=float, default=None,
                    help="only process the first N seconds (speed test)")
    ap.add_argument("--start-seconds", type=float, default=None,
                    help="start at time T instead of 0 — upscale frames [T..end]. Use to "
                         "regenerate the TAIL a cloud run didn't reach (T = duration of the "
                         "downloaded body). Seek is frame-exact on cloud-segment boundaries.")
    # esrgan encode (defaults MATCH the cloud pod for seamless splicing)
    ap.add_argument("--upscale-model", dest="upscale_model",
                    help="esrgan model (default RealESRGAN_x2plus.pth — must match the pod)")
    ap.add_argument("--bitrate-mbit", dest="bitrate_mbit", type=int, default=40,
                    help="NVENC 4K bitrate in Mbit (pod uses 40)")
    ap.add_argument("--encoder", choices=["nvenc", "libx264"], default="nvenc",
                    help="nvenc (matches pod) or libx264 fallback if no h264_nvenc here")
    ap.add_argument("--parity", choices=["all", "even", "odd"], default="all",
                    help="process every frame (all), or only even/odd frames to build a "
                         "half-rate pass. Upscale 'even' and 'odd' separately, then "
                         "interleave_fps.py weaves them into a double-rate result. "
                         "even/odd outputs play at source-fps/2 and get an _even/_odd suffix.")
    # sdxl overrides
    ap.add_argument("--ckpt-name", dest="ckpt_name")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--denoise", type=float)
    ap.add_argument("--cfg", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tile", dest="tile_width", type=int, help="tile w/h (lower if OOM)")
    ap.add_argument("--dry-run", action="store_true", help="print plan + one chunk graph, queue nothing")
    args = ap.parse_args()

    if not args.source.exists():
        sys.exit(f"no such file: {args.source}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not on PATH (must be on the same box as the frames)")

    parity = args.parity
    nth = 1 if parity == "all" else 2
    pstart = 1 if parity == "odd" else 0           # raw index of this parity's first frame
    suffix = "" if parity == "all" else f"_{parity}"
    if args.start_seconds:
        suffix += f"_from{int(round(args.start_seconds))}s"

    out = args.out or args.source.with_name(args.source.stem + f"_4k{suffix}.mp4")
    work = args.work or args.source.with_name(args.source.stem + "_work")
    frames_dir = work / "frames_in"
    chunks_dir = work / ("chunks" + suffix)        # even/odd get their own chunk dirs
    chunks_dir.mkdir(parents=True, exist_ok=True)

    info = probe(args.source)
    start_frames = int(round((args.start_seconds or 0) * info["fps"]))
    total_raw = info["frames"] - start_frames        # frames from start_seconds to end
    if args.preview_seconds:
        total_raw = min(total_raw, int(math.ceil(args.preview_seconds * info["fps"])))
    # frames THIS parity processes: even gets the ceil half (0,2,4,..), odd the floor half
    if parity == "even":
        total = (total_raw + 1) // 2
    elif parity == "odd":
        total = total_raw // 2
    else:
        total = total_raw
    out_fps = info["fps"] / nth                     # even/odd play at half rate; interleave restores full
    n_chunks = max(1, math.ceil(total / args.chunk_size))
    print(f"source : {args.source.name}  {info['w']}x{info['h']} @ {info['fps']:.3f}fps  "
          f"audio={info['audio']}")
    print(f"target : 3840x2160  mode={args.mode}  parity={parity}  out_fps={out_fps:.3f}  "
          f"chunk={args.chunk_size}  frames={total}  chunks={n_chunks}")
    print(f"out    : {out}")
    print(f"work   : {work}")

    overrides = {k: getattr(args, k) for k in
                 ("ckpt_name", "steps", "denoise", "cfg", "seed", "tile_width")}
    overrides.update(bitrate_mbit=args.bitrate_mbit, encoder=args.encoder,
                     upscale_model=args.upscale_model)
    graph = load_graph(args.mode, frames_dir.resolve(), out_fps, overrides)

    if args.dry_run:
        cap0 = min(args.chunk_size, total)
        print(f"\n--- dry run: chunk-0 graph (parity={parity}, skip={pstart}, "
              f"nth={nth}, cap={cap0}) ---")
        demo = copy.deepcopy(graph)
        demo["5"]["inputs"].update(skip_first_images=pstart, image_load_cap=cap0,
                                   select_every_nth=nth)
        print(json.dumps(demo, indent=2))
        return

    extract_frames(args.source, frames_dir, info["fps"], args.preview_seconds,
                   args.start_seconds)
    cid = uuid.uuid4().hex
    started = time.time()
    chunk_files: list[Path] = []
    done_frames = 0
    for i in range(n_chunks):
        sel_offset = i * args.chunk_size            # offset in selected-frame units
        cap = min(args.chunk_size, total - sel_offset)
        raw_skip = pstart + sel_offset * nth        # convert to a raw skip; VHS applies skip->nth->cap
        dest = chunks_dir / f"chunk_{i:05d}.mp4"
        chunk_files.append(dest)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[{i+1}/{n_chunks}] skip (exists) {dest.name}")
            done_frames += cap
            continue
        t0 = time.time()
        pid = queue_chunk(args.comfy_url, cid, graph, raw_skip, cap,
                          f"upscaled/{parity}/chunk_{i:05d}", nth)
        outputs = wait_for(args.comfy_url, pid)
        fetch_video(args.comfy_url, outputs, dest)
        dt = time.time() - t0
        done_frames += cap
        per_frame = dt / cap
        remaining = (total - done_frames) * per_frame
        print(f"[{i+1}/{n_chunks}] {dest.name}  {cap}f in {dt:.1f}s "
              f"({per_frame:.2f}s/frame)  ETA {remaining/3600:.1f}h")

    print(f"\nassembling {len(chunk_files)} chunks -> {out}")
    concat_and_mux(chunk_files, args.source, out, info["audio"])
    print(f"done in {(time.time()-started)/60:.1f} min  ->  {out}")
    if parity != "all":
        other = "odd" if parity == "even" else "even"
        print(f"  parity={parity} done. Next: --parity {other}, then "
              f"interleave_fps.py to weave them into a {info['fps']:.0f}fps result.")


if __name__ == "__main__":
    main()
