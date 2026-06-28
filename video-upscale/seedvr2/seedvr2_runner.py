#!/usr/bin/env python3
"""
seedvr2_runner.py — the ON-POD driver. Runs *on the rented GPU pod*, against that
pod's own ComfyUI (127.0.0.1:8188), and does all the heavy lifting locally to the
pod so the only things that ever cross the network are the small source video(s)
(uploaded) and the finished 4K mp4(s) (downloaded). seedvr2_pod.py (local) uploads
this file + the graph + the sources, runs this over SSH, then pulls the outputs.

Pipeline per video (same shape as ../upscale_video.py, SeedVR2 swapped in for the
SDXL tile node):
  1. ffprobe  -> fps / frame count / has-audio
  2. ffmpeg   -> explode to lossless PNG frames (once, on the pod)
  3. per chunk-> point VHS_LoadImages at a WINDOW of frames, queue the SeedVR2
                 graph, pull the chunk mp4 back via /view
  4. ffmpeg   -> concat (stream copy) the chunk mp4s + mux the ORIGINAL audio

Resumable at two levels: a finished output video is skipped (folder mode), and
within a video a chunk whose mp4 already exists is skipped. Lose the pod, re-run
the same command, it picks up where it stopped.

SeedVR2 is a *temporal* model: the upscaler node processes `--batch-size` frames
together (use 4n+1 values: 5, 9, ... 33). That kills the per-frame boiling the
SDXL path fought with low denoise. Chunk boundaries are still independent prompts,
so prefer LARGER --chunk-size on big-VRAM pods to minimise seams.

    # single file
    python seedvr2_runner.py in.mp4 -o out_4k.mp4 --model 3b
    # whole folder (resumable), 7B fp8
    python seedvr2_runner.py --input-dir ./srcs --output-dir ./out \
        --model 7b --precision fp8 --manifest ./out/manifest.json
    # cheap correctness check before the real run
    python seedvr2_runner.py in.mp4 --preview-seconds 4 --preflight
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
import hashlib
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
WF = SCRIPT_DIR / "workflows" / "video_upscale_seedvr2.api.json"

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")

# DiT model file for each (size, precision) combo — must match numz/SeedVR2_comfyUI.
DIT_MODELS = {
    ("3b", "fp16"): "seedvr2_ema_3b_fp16.safetensors",
    ("3b", "fp8"): "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
    ("7b", "fp16"): "seedvr2_ema_7b_fp16.safetensors",
    ("7b", "fp8"): "seedvr2_ema_7b_fp8_e4m3fn.safetensors",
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
        dur = float(st.get("duration") or 0) or float(run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(src)]).strip() or 0)
        nb = int(round(dur * fps))
    else:
        nb = int(nb)
    has_audio = bool(run([
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index", "-of", "csv=p=0", str(src),
    ]).strip())
    return {"fps": fps, "frames": nb, "w": int(st["width"]),
            "h": int(st["height"]), "audio": has_audio}


def extract_frames(src: Path, frames_dir: Path, preview_s: float | None):
    frames_dir.mkdir(parents=True, exist_ok=True)
    if any(frames_dir.glob("*.png")):
        print(f"    frames already extracted in {frames_dir} (delete to re-extract)")
        return
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-i", str(src)]
    if preview_s:
        cmd += ["-t", str(preview_s)]
    cmd += ["-vsync", "0", "-qscale:v", "1", str(frames_dir / "f_%08d.png")]
    print(f"    extracting frames -> {frames_dir} ...")
    subprocess.run(cmd, check=True)


# ----------------------------------------------------------------------------- ComfyUI API
def comfy_object_info(comfy: str) -> dict:
    return requests.get(f"{comfy}/object_info", timeout=30).json()


def combo_opts(info: dict, node: str, field: str) -> list[str]:
    try:
        spec = info[node]["input"]["required"][field]
        first = spec[0]
        if isinstance(first, list):
            return first
        if isinstance(first, str) and len(spec) > 1 and isinstance(spec[1], dict):
            o = spec[1].get("options", [])
            return o if isinstance(o, list) else []
        return []
    except Exception:
        return []


def preflight(comfy: str, dit_model: str) -> bool:
    """Verify the SeedVR2 + VHS nodes and the requested model are live BEFORE a
    multi-hour job. Returns True if everything needed is present."""
    print("preflight:")
    ok = True
    for tool in ("ffmpeg", "ffprobe"):
        present = bool(shutil.which(tool))
        ok &= present
        print(f"  {'OK ' if present else 'MISS'} {tool}")
    try:
        info = comfy_object_info(comfy)
    except Exception as e:
        print(f"  MISS cannot reach ComfyUI at {comfy} ({e})")
        return False
    for node in ("VHS_LoadImages", "VHS_VideoCombine", "SeedVR2LoadDiTModel",
                 "SeedVR2LoadVAEModel", "SeedVR2VideoUpscaler"):
        present = node in info
        ok &= present
        print(f"  {'OK ' if present else 'MISS'} node {node}")
    dits = combo_opts(info, "SeedVR2LoadDiTModel", "model")
    present = (not dits) or (dit_model in dits)  # some builds resolve lazily
    print(f"  {'OK ' if present else 'WARN'} DiT model {dit_model}"
          + ("" if present else f" (loader sees: {', '.join(dits[:6])})"))
    vaes = combo_opts(info, "SeedVR2LoadVAEModel", "model")
    vae_ok = (not vaes) or ("ema_vae_fp16.safetensors" in vaes)
    print(f"  {'OK ' if vae_ok else 'WARN'} VAE ema_vae_fp16.safetensors")
    print("  " + ("preflight passed" if ok else "preflight FAILED — fix MISS items"))
    return ok


def load_graph(frames_dir: Path, fps: float, dit_model: str, args) -> dict:
    g = json.loads(WF.read_text())
    g["1"]["inputs"]["directory"] = str(frames_dir)
    g["2"]["inputs"]["model"] = dit_model
    g["2"]["inputs"]["blocks_to_swap"] = args.blocks_to_swap
    g["2"]["inputs"]["attention_mode"] = args.attention
    g["4"]["inputs"]["resolution"] = args.resolution
    g["4"]["inputs"]["batch_size"] = args.batch_size
    g["4"]["inputs"]["seed"] = args.seed
    g["4"]["inputs"]["color_correction"] = args.color_correction
    g["5"]["inputs"]["frame_rate"] = round(fps, 4)
    return g


def queue_chunk(comfy: str, cid: str, graph: dict, offset: int, cap: int, prefix: str) -> str:
    g = copy.deepcopy(graph)
    g["1"]["inputs"]["skip_first_images"] = offset
    g["1"]["inputs"]["image_load_cap"] = cap
    g["5"]["inputs"]["filename_prefix"] = prefix
    r = requests.post(f"{comfy}/prompt", json={"prompt": g, "client_id": cid}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"/prompt rejected ({r.status_code}): {r.text[:800]}")
    return r.json()["prompt_id"]


def wait_for(comfy: str, pid: str, poll: float = 2.0) -> dict:
    while True:
        h = requests.get(f"{comfy}/history/{pid}", timeout=30).json()
        if pid in h:
            entry = h[pid]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(f"ComfyUI errored on {pid}: {json.dumps(entry['status'])[:1200]}")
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
                    }, timeout=600)
                    r.raise_for_status()
                    dest.write_bytes(r.content)
                    return
    raise RuntimeError("no video file in ComfyUI outputs for this chunk")


# ----------------------------------------------------------------------------- assemble
def concat_and_mux(chunks: list[Path], src: Path, out: Path, has_audio: bool):
    listfile = out.parent / f"_concat_{out.stem}.txt"
    listfile.write_text("".join(f"file '{c.resolve().as_posix()}'\n" for c in chunks))
    merged = out.parent / f"_merged_{out.stem}.mp4"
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


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------- one video
def upscale_one(src: Path, out: Path, work: Path, dit_model: str, args, cid: str) -> dict:
    frames_dir = work / "frames_in"
    chunks_dir = work / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    info = probe(src)
    total = info["frames"]
    if args.preview_seconds:
        total = min(total, int(math.ceil(args.preview_seconds * info["fps"])))
    n_chunks = max(1, math.ceil(total / args.chunk_size))
    print(f"  {src.name}: {info['w']}x{info['h']} @ {info['fps']:.3f}fps "
          f"audio={info['audio']} frames={total} chunks={n_chunks} -> {out.name}")

    extract_frames(src, frames_dir, args.preview_seconds)
    graph = load_graph(frames_dir.resolve(), info["fps"], dit_model, args)

    chunk_files: list[Path] = []
    done = 0
    for i in range(n_chunks):
        offset = i * args.chunk_size
        cap = min(args.chunk_size, total - offset)
        dest = chunks_dir / f"chunk_{i:05d}.mp4"
        chunk_files.append(dest)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"    [{i+1}/{n_chunks}] skip (exists) {dest.name}")
            done += cap
            continue
        t0 = time.time()
        pid = queue_chunk(args.comfy_url, cid, graph, offset, cap, f"seedvr2/{src.stem}_{i:05d}")
        outputs = wait_for(args.comfy_url, pid)
        fetch_video(args.comfy_url, outputs, dest)
        dt = time.time() - t0
        done += cap
        per = dt / cap
        print(f"    [{i+1}/{n_chunks}] {dest.name} {cap}f in {dt:.1f}s "
              f"({per:.2f}s/frame) ETA {(total-done)*per/3600:.1f}h")

    print(f"  assembling {len(chunk_files)} chunks -> {out}")
    concat_and_mux(chunk_files, src, out, info["audio"])
    size = out.stat().st_size
    print(f"  done {out} ({size/1e6:.1f} MB)")
    return {"source": src.name, "output": out.name, "bytes": size,
            "sha256": sha256(out), "frames": total, "fps": round(info["fps"], 4)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="On-pod SeedVR2 1080p->4K driver")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("source", nargs="?", type=Path, help="single input video")
    g.add_argument("--input-dir", type=Path, help="folder of videos (batch mode)")
    ap.add_argument("-o", "--out", type=Path, help="single-file output (default <src>_4k.mp4)")
    ap.add_argument("--output-dir", type=Path, help="batch output folder (default <input-dir>/_4k)")
    ap.add_argument("--work", type=Path, help="scratch root (default alongside outputs)")
    ap.add_argument("--manifest", type=Path, help="write a JSON manifest of all outputs here")

    ap.add_argument("--model", choices=["3b", "7b"], default="3b")
    ap.add_argument("--precision", choices=["fp16", "fp8"], default="fp16")
    ap.add_argument("--resolution", type=int, default=2160, help="target SHORT edge (2160 = 4K)")
    ap.add_argument("--batch-size", type=int, default=33, help="SeedVR2 temporal window (use 4n+1)")
    ap.add_argument("--chunk-size", type=int, default=200, help="frames per ComfyUI prompt")
    ap.add_argument("--blocks-to-swap", type=int, default=0, help="DiT block offload (raise if OOM)")
    ap.add_argument("--attention", default="sdpa", help="attention_mode (sdpa / flash / sage)")
    ap.add_argument("--color-correction", default="lab")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preview-seconds", type=float, default=None, help="only first N s (speed test)")

    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--preflight", action="store_true", help="run node/model checks first")
    ap.add_argument("--preflight-only", action="store_true", help="check and exit")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not on PATH (needed on the pod)")
    dit_model = DIT_MODELS[(args.model, args.precision)]

    if args.preflight or args.preflight_only:
        ok = preflight(args.comfy_url, dit_model)
        if args.preflight_only:
            sys.exit(0 if ok else 1)
        if not ok:
            sys.exit("preflight failed — aborting before the expensive run")

    cid = uuid.uuid4().hex
    started = time.time()
    results: list[dict] = []

    if args.input_dir:
        srcs = sorted(p for p in args.input_dir.iterdir()
                      if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if not srcs:
            sys.exit(f"no videos ({', '.join(VIDEO_EXTS)}) in {args.input_dir}")
        out_dir = args.output_dir or (args.input_dir / "_4k")
        out_dir.mkdir(parents=True, exist_ok=True)
        work_root = args.work or (out_dir / "_work")
        print(f"batch: {len(srcs)} videos  model={args.model}/{args.precision}  -> {out_dir}")
        for src in srcs:
            out = out_dir / f"{src.stem}_4k.mp4"
            if out.exists() and out.stat().st_size > 0:
                print(f"  skip (done) {out.name}")
                results.append({"source": src.name, "output": out.name,
                                "bytes": out.stat().st_size, "sha256": sha256(out),
                                "skipped": True})
                continue
            results.append(upscale_one(src, out, work_root / src.stem, dit_model, args, cid))
    else:
        src = args.source
        if not src.exists():
            sys.exit(f"no such file: {src}")
        out = args.out or src.with_name(src.stem + "_4k.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        work = args.work or src.with_name(src.stem + "_work")
        print(f"single: {src.name}  model={args.model}/{args.precision}  -> {out}")
        if out.exists() and out.stat().st_size > 0:
            print(f"  skip (done) {out.name}")
            results.append({"source": src.name, "output": out.name,
                            "bytes": out.stat().st_size, "sha256": sha256(out),
                            "skipped": True})
        else:
            results.append(upscale_one(src, out, work, dit_model, args, cid))

    manifest = {
        "model": args.model, "precision": args.precision, "dit_model": dit_model,
        "resolution": args.resolution, "batch_size": args.batch_size,
        "elapsed_min": round((time.time() - started) / 60, 2),
        "count": len(results), "outputs": results,
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2))
        print(f"manifest -> {args.manifest}")
    print(f"ALL DONE: {len(results)} output(s) in {manifest['elapsed_min']:.1f} min")
    print("SEEDVR2_RUNNER_COMPLETE")  # sentinel the orchestrator greps for


if __name__ == "__main__":
    main()
