# upscale-local

Local **1080p → 4K (native 2×)** video upscaler **+ benchmark** for one Windows
box with an **RTX 3080 Ti**, built around the precompiled **realesrgan-ncnn-vulkan**
binary (the **Vulkan** build — *not* the PyTorch version, so **no CUDA/torch** to
install; it talks to the 3080 Ti through Vulkan).

The point of this tool is the **benchmark**. It times each stage and watches the
GPU so you can answer one question: *is this PC compute-bound (a faster GPU is the
only lever) or IO/CPU-bound (frame read/write is the wall)?* — and then compare
its throughput honestly against your rented-GPU pipeline.

Lives at `upscale_local/` in the **image-generator-nvidia** repo:
```
upscale_local.py     the CLI (single entry point, argparse)
requirements.txt     stdlib-only — nothing to pip install
README.md            this file
```

## What it does — three explicitly timed stages
1. **EXTRACT** — `ffmpeg` decodes the source into per-frame images in a temp dir.
   Decode only, **no scaling** (the model does the 2×). Frame format is
   configurable (`--frame-format png|bmp|jpg`), **default `bmp`**: 4K (and even
   1080p) **PNG** is zlib-compressed and **CPU-bound**, so on a fast GPU the PNG
   codec becomes the bottleneck and you'd be measuring libpng, not the card. `bmp`
   is raw (big on disk, trivial to read); `jpg -q2` is a smaller fast middle ground.
2. **UPSCALE** — `realesrgan-ncnn-vulkan` in **folder mode** (input dir → output
   dir) so the model + Vulkan context **load once** and stay resident for every
   frame (never per-frame — that would re-init the GPU thousands of times). Uses
   the **native 2× model** `realesrgan-x2plus`; we do **not** run an x4 model and
   downscale (that burns ~4× the compute for the same 3840×2160 result). A
   background thread polls `nvidia-smi` during this stage.
3. **ENCODE** — `ffmpeg` reassembles the upscaled frames at the **original fps**
   and **copies the original audio**. Configurable codec/quality (`--codec`,
   `--crf`; default `libx264` CRF 18; NVENC available). Encode only — no scaling.

## Prerequisites (one-time)

### 1. realesrgan-ncnn-vulkan binary
Download the Windows build from the official releases and unzip it anywhere
(e.g. `C:\tools\realesrgan\`):
- https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases
  → `realesrgan-ncnn-vulkan-*-windows.zip`

The zip contains `realesrgan-ncnn-vulkan.exe` and a `models\` folder. The tool
finds the binary via (in order): `--realesrgan-bin`, `$REALESRGAN_BIN`, **PATH**,
or **beside `upscale_local.py`** (`./`, `./realesrgan/`, `./bin/`). Simplest: add
the unzip folder to PATH, or set it once per shell:
```powershell
$env:REALESRGAN_BIN = "C:\tools\realesrgan\realesrgan-ncnn-vulkan.exe"
```

### 2. The realesrgan-x2plus model (native 2×)
**The stock zip ships only x4 models**, so add the 2× model's two NCNN files into
the binary's `models\` folder:
- `realesrgan_x2plus.param`  (~292 KB)
- `realesrgan_x2plus.bin`    (~67 MB)

Source: https://huggingface.co/bpawnzZ/Real-ESRGAN-x2plus-NCNN/tree/main

> **Naming:** the binary loads `<models>\<name>.param` + `.bin`, so `-n` must
> match the on-disk **stem**. NCNN x2plus ships as both `realesrgan_x2plus`
> (underscore, HuggingFace) and `realesrgan-x2plus` (hyphen, stock-binary style).
> **You don't have to care** — the tool auto-detects either and prints e.g.
> `note: using model 'realesrgan_x2plus' …`. If yours is named differently, pass
> `--model <stem>` or `--model-dir <folder>`.

### 3. ffmpeg / ffprobe on PATH
```powershell
winget install Gyan.FFmpeg      # then reopen the shell so PATH updates
```

### 4. nvidia-smi
Ships with the NVIDIA driver (already on your box). Used only for the GPU
benchmark; if it's missing the run still works, it just skips GPU stats.

No Python packages are needed — `requirements.txt` is empty by design (stdlib only).

## Run
```powershell
# 0) sanity: a quick throughput probe on the first 300 frames (≈5 s @ 60fps).
#    Read the GPU util line — that tells you compute- vs IO-bound in seconds.
python upscale_local.py clip.mp4 --limit 300

# 1) the full run -> clip_4k.mp4 (default: bmp frames, libx264 CRF 18, copy audio)
python upscale_local.py clip.mp4 -o clip_4k.mp4

# 2) NVENC encode (much faster encode stage), jpg frames, explicit tile + threads
python upscale_local.py clip.mp4 -o clip_4k.mp4 --codec hevc_nvenc \
    --frame-format jpg --tile 256 --threads 2:2:2

# inspect every command without running anything
python upscale_local.py clip.mp4 --dry-run
```
Scratch lands in `clip_work/` (`frames_in/`, `frames_up/`) and is **deleted on
success** unless you pass `--keep-frames`. `*_work/` is already gitignored.

> **bmp frames are large.** 1080p bmp ≈ 6 MB/frame, 4K output jpg is small but
> ~hundreds of frames add up. A 5–10 s `--limit` probe needs little; a full
> 1080p60 clip's `frames_in` can be tens of GB — keep the temp dir on a fast,
> roomy drive (set `--work D:\scratch\clip_work` if needed).

## Reading the benchmark output
At the end you get a table like:
```
============================================================
                         BENCHMARK
============================================================
input            clip.mp4   1920x1080 @ 60.000 fps  audio=True
output           clip_4k.mp4   3840x2160  (realesrgan-x2plus, x2)
frames           300  (of 21600 total — --limit 300)
video duration   5.00 s (processed)
frame format     extract=bmp  upscaled=jpg  tile=512  threads(-j)=1:2:2  gpu=0

stage        seconds    frames/s
extract         1.80       166.7
upscale        21.40        14.0   <- GPU stage
encode          2.10       142.9
total          25.30

GPU during upscale  (gpu 0, 1s poll, 21 samples)
  util %     min 88   avg 97   max 100
  VRAM MB    min 4100  avg 5200  max 5600   / 12288 total

throughput
  upscale      14.0 frames/s   ->   0.23x realtime
  pipeline     11.9 frames/s   ->   0.20x realtime

read
  GPU util avg 97% -> COMPUTE-BOUND. ...
============================================================
```
How to read it:
- **`upscale` frames/s** is the headline — the GPU stage in isolation. This is the
  number to compare against the rented GPU (extract/encode are CPU work that any
  box does; the model throughput is the real comparison).
- **`Nx realtime`** = video-seconds processed ÷ wall-clock. `0.23x` means it
  takes ~4.3 s of compute per 1 s of video (≈4.3× slower than realtime).
- **The `read` line is the key signal**, driven by the GPU util average:
  - **util ≈ 90–100% → COMPUTE-BOUND.** The 3080 Ti is the wall; the upscale
    frames/s is what this card can do. A faster GPU (or the rented one) is the
    only big lever — frame format/threads won't help much.
  - **util low (≲60%) → IO/CPU-BOUND.** The GPU is starved waiting on frame
    read/write. Levers: a faster `--frame-format` (`bmp`), more `-j` load/save
    threads (`--threads 2:2:2` or `4:4:4`), or a faster disk for the temp dir.
  - In between → partially fed; bump format/threads and watch if util **and** fps
    climb together.
- **VRAM** confirms you're within the 12 GB budget (and how much tile headroom
  you have). If you OOM, lower `--tile` (e.g. `256` / `128`).

Run a `--limit 300` probe first, decide with the printed `s/frame` and util — not
a guess — then commit to the full clip.

## Knobs that matter
| flag | default | what it does |
|------|---------|--------------|
| `--limit N` | (all) | process only the first N frames — quick throughput read |
| `--frame-format png\|bmp\|jpg` | `bmp` | extracted-frame format the model **reads**. `bmp` raw/fast; `png` CPU-bound (can bottleneck the GPU); `jpg` smaller, still fast |
| `--up-format jpg\|png\|webp` | `jpg` | format the model **writes** (realesrgan `-f` can't do bmp) |
| `--tile N` | `512` | tile size. The binary's `0`=auto caps at a tiny 200px regardless of VRAM; 512 is safe on 12GB and faster. Lower (`256`/`128`) if you OOM, raise toward `1024` for a bit more throughput |
| `--threads L:P:S` | `1:2:2` | `-j` load:proc:save threads. Raise load/save if IO-bound |
| `--gpu-id N` | `0` | which GPU (`-g`), and which one `nvidia-smi` watches |
| `--model NAME` | `realesrgan-x2plus` | `-n` model; auto-resolves `-`/`_` naming |
| `--scale N` | `2` | upscale ratio (`-s`); must match the model |
| `--codec` | `libx264` | `libx264` \| `libx265` \| `h264_nvenc` \| `hevc_nvenc` |
| `--crf N` | `18` | CRF (x264/265) or CQ (NVENC); lower = better/bigger |
| `--preset` | medium / p5 | encoder preset (sw default `medium`, nvenc default `p5`) |
| `--audio-codec` | `copy` | keep the original audio track as-is |
| `--no-audio` | off | drop audio |
| `--keep-frames` | off | keep `frames_in/` + `frames_up/` after the run |
| `--gpu-poll-interval` | `1.0` | seconds between `nvidia-smi` polls |
| `--work DIR` | `<input>_work` | scratch location (use a fast/roomy drive) |
| `--realesrgan-bin`, `--model-dir` | auto | override binary / models folder |
| `--dry-run` | off | print every command, run nothing |

## Notes & troubleshooting
- **"realesrgan-ncnn-vulkan not found"** → add the unzip folder to PATH, set
  `$REALESRGAN_BIN`, pass `--realesrgan-bin`, or drop the exe beside the script.
- **"model … not found. Available: …"** → the `.param`/`.bin` aren't in the models
  dir (or have a different stem). Drop the x2plus files in, or `--model <stem>` /
  `--model-dir <folder>`. The message lists what stems it *did* find.
- **OOM / Vulkan device-lost** during upscale → lower `--tile` (`256` → `128`).
- **For benchmark honesty the tool re-runs all three stages every time** (it wipes
  the scratch frame dirs at the start) so the timings are clean. `--keep-frames`
  only controls whether the frames survive *after* the run.
- **NVENC** makes the encode stage much faster (it offloads to the 3080 Ti's
  encoder), but encode is rarely the bottleneck here — the model is. Use it if the
  `encode` row is non-trivial.
