#!/usr/bin/env python3
"""
ncnn_runner.py — a drop-in replacement for the realesrgan-ncnn-vulkan binary's
FOLDER mode, built on the full-op-set `ncnn` Python wheel (Vulkan compute).

Why this exists: the stock realesrgan-ncnn-vulkan binary is compiled with a
minimal layer set and is MISSING the `Reorg` (pixel-unshuffle) layer that RRDBNet
**x2plus** needs at its input — so it physically cannot run the native-2x photo
model. The `ncnn` pip wheel is built with the full layer set (Reorg included) AND
Vulkan, so it runs the converted x2plus on the GPU with NO CUDA/torch at runtime.

It accepts the same flags upscale_local.py passes to the real binary
(-i -o -n -s -t -g -j -f -m), loads the model ONCE (weights stay GPU-resident),
and processes every frame in the input dir — so the benchmark times it exactly
like the native binary. Point the tool at it with:
    --realesrgan-bin <a .cmd that runs `python ncnn_runner.py %*`>

Threading: like the native binary's -j load:proc:save, this overlaps IO with GPU
compute. A 3-stage pipeline — N loader threads (disk read) feed a single GPU
inference thread, which feeds N saver threads (the 4K-JPEG encode, the real CPU
hog). PIL's codec and ncnn's vulkan compute both release the GIL, so Python
threads give genuine parallelism. -j load:proc:save -> load=loaders, save=savers
(proc is the GPU, always 1 — one vulkan queue). Bounded queues cap RAM (4K frames
are ~75 MB each).

Deps: ncnn, numpy, pillow  (pip install --user ncnn numpy pillow)
"""
from __future__ import annotations

import sys
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import queue
import threading
from pathlib import Path

import numpy as np
from PIL import Image
import ncnn

IN_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".webp"}


def build_net(param: Path, model_bin: Path, gpu: int) -> ncnn.Net:
    net = ncnn.Net()
    net.opt.use_vulkan_compute = True
    # fp16 storage/arithmetic matches what the native binary does — it's the
    # realistic, fast path on the 3080 Ti.
    net.opt.use_fp16_packed = True
    net.opt.use_fp16_storage = True
    net.opt.use_fp16_arithmetic = True
    try:
        net.set_vulkan_device(gpu)
    except Exception:
        pass
    net.load_param(str(param))
    net.load_model(str(model_bin))
    return net


def infer(net: ncnn.Net, rgb: np.ndarray, scale: int) -> np.ndarray:
    """rgb: HxWx3 uint8 -> (scale*H)x(scale*W)x3 uint8. Whole tile, one pass."""
    h, w = rgb.shape[:2]
    rgb = np.ascontiguousarray(rgb)
    mat_in = ncnn.Mat.from_pixels(rgb, ncnn.Mat.PixelType.PIXEL_RGB, w, h)
    mat_in.substract_mean_normalize([0.0, 0.0, 0.0], [1 / 255.0] * 3)
    ex = net.create_extractor()
    ex.input("data", mat_in)
    _, mat_out = ex.extract("output")
    out = np.array(mat_out)                       # (3, scale*h, scale*w), ~[0,1]
    if out.ndim == 3 and out.shape[0] == 3:
        out = out.transpose(1, 2, 0)
    out = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out


def infer_tiled(net: ncnn.Net, rgb: np.ndarray, scale: int, tile: int,
                pad: int = 16) -> np.ndarray:
    """Tile the frame with `pad` px of overlap, run each tile, keep the
    non-overlapped centre. Mirrors the native binary's tiling so -t is honored
    and big frames fit in VRAM. tile<=0 or tile>=max(dim) => single pass."""
    h, w = rgb.shape[:2]
    if tile <= 0 or tile >= max(h, w):
        return infer(net, rgb, scale)
    out = np.empty((h * scale, w * scale, 3), dtype=np.uint8)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            # input region with overlap padding, clamped to the image
            iy0, ix0 = max(0, y0 - pad), max(0, x0 - pad)
            iy1, ix1 = min(h, y1 + pad), min(w, x1 + pad)
            up = infer(net, rgb[iy0:iy1, ix0:ix1], scale)
            # crop the padded margin back off, in output coordinates
            ty0, tx0 = (y0 - iy0) * scale, (x0 - ix0) * scale
            ty1, tx1 = ty0 + (y1 - y0) * scale, tx0 + (x1 - x0) * scale
            out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = up[ty0:ty1, tx0:tx1]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("-i", required=True, help="input dir (folder mode)")
    ap.add_argument("-o", required=True, help="output dir")
    ap.add_argument("-n", default="realesrgan-x2plus", help="model name (stem of .param/.bin)")
    ap.add_argument("-s", type=int, default=2, help="scale")
    ap.add_argument("-t", type=int, default=0, help="tile size (0=whole frame)")
    ap.add_argument("-g", type=int, default=0, help="gpu id")
    ap.add_argument("-m", default="models", help="models dir")
    ap.add_argument("-f", default="png", help="output format (png/jpg/webp)")
    ap.add_argument("-j", default="1:2:2", help="thread config (accepted; not used here)")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()

    in_dir, out_dir, mdir = Path(a.i), Path(a.o), Path(a.m)
    out_dir.mkdir(parents=True, exist_ok=True)
    param = mdir / f"{a.n}.param"
    model_bin = mdir / f"{a.n}.bin"
    if not param.is_file() or not model_bin.is_file():
        sys.stderr.write(f"[ncnn_runner] model not found: {param} / {model_bin}\n")
        return 2

    frames = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in IN_EXTS)
    if not frames:
        sys.stderr.write(f"[ncnn_runner] no frames in {in_dir}\n")
        return 2

    save_fmt = a.f.lower().replace("jpeg", "jpg")
    pil_fmt = {"jpg": "JPEG", "png": "PNG", "webp": "WEBP"}.get(save_fmt, "PNG")
    # -j load:proc:save -> loader threads / (GPU=1) / saver threads
    try:
        parts = [int(x) for x in a.j.split(":")]
        nload, nsave = max(1, parts[0]), max(1, parts[-1])
    except Exception:
        nload, nsave = 2, 2
    sys.stderr.write(f"[ncnn_runner] ncnn-vulkan x{a.s}  model={a.n}  gpu={a.g}  "
                     f"tile={a.t}  threads load/save={nload}/{nsave}  "
                     f"{len(frames)} frames -> .{save_fmt}\n")

    net = build_net(param, model_bin, a.g)

    task_q: queue.Queue = queue.Queue()                 # frame paths to load
    load_q: queue.Queue = queue.Queue(maxsize=nload + 2)  # (stem, rgb_in)  — bounds RAM
    save_q: queue.Queue = queue.Queue(maxsize=nsave + 2)  # (stem, rgb_out)
    errors: list[str] = []

    def loader() -> None:
        while True:
            fp = task_q.get()
            if fp is None:
                break
            try:
                rgb = np.array(Image.open(fp).convert("RGB"))
                load_q.put((fp.stem, rgb))
            except Exception as e:                      # keep the count exact (put a None)
                errors.append(f"load {fp.name}: {e}")
                load_q.put((fp.stem, None))

    def saver() -> None:
        while True:
            item = save_q.get()
            if item is None:
                break
            stem, up = item
            if up is None:
                continue
            try:
                img = Image.fromarray(up)
                dst = out_dir / f"{stem}.{save_fmt}"
                if pil_fmt == "JPEG":
                    img.save(dst, pil_fmt, quality=95)
                elif pil_fmt == "PNG":
                    # PNG is lossless at ANY level — level 1 just trades bigger files
                    # for much faster encode. These frames are temporary (ffmpeg
                    # re-reads then they're deleted), so size doesn't matter; speed does.
                    img.save(dst, pil_fmt, compress_level=1)
                elif pil_fmt == "WEBP":
                    img.save(dst, pil_fmt, lossless=True, quality=100, method=0)
                else:
                    img.save(dst, pil_fmt)
            except Exception as e:
                errors.append(f"save {stem}: {e}")

    loaders = [threading.Thread(target=loader, daemon=True) for _ in range(nload)]
    savers = [threading.Thread(target=saver, daemon=True) for _ in range(nsave)]
    for t in loaders + savers:
        t.start()
    for fp in frames:
        task_q.put(fp)
    for _ in range(nload):
        task_q.put(None)

    try:
        # single GPU consumer — exactly len(frames) items flow through load_q,
        # so we know precisely when to signal the savers to stop.
        for i in range(len(frames)):
            stem, rgb = load_q.get()
            up = None if rgb is None else infer_tiled(net, rgb, a.s, a.t)
            save_q.put((stem, up))
            if a.v and (i + 1) % 25 == 0:
                sys.stderr.write(f"[ncnn_runner] {i+1}/{len(frames)}\n")
        for _ in range(nsave):
            save_q.put(None)
        for t in savers:
            t.join()
        for t in loaders:
            t.join()
    finally:
        # MUST tear the net + GPU instance down explicitly, or ncnn segfaults at
        # interpreter exit (returns 139) and the caller treats the run as failed.
        del net
        ncnn.destroy_gpu_instance()

    if errors:
        sys.stderr.write("[ncnn_runner] errors:\n  " + "\n  ".join(errors[:10]) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
