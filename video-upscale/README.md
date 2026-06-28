# video-upscale-sdxl-pc

1080p → 4K (3840×2160) video upscaling on a **self-hosted ComfyUI** (the NVIDIA /
3080 Ti box), driven over the HTTP API in the same style as `image-generation/
generate.py`. "Route B": ESRGAN resolution pass + **SDXL tile refine** at low
denoise, with a fast model-only fallback.

This flow lives under `video-upscale/` inside the **image-generator-nvidia** repo:
```
workflows/video_upscale_sdxl.api.json    SDXL tile-refine graph (per chunk)
workflows/video_upscale_esrgan.api.json   4x-UltraSharp only, no diffusion
upscale_video.py                          chunking driver: ffmpeg <-> ComfyUI
fetch_models.py                           downloads checkpoint + upscale model
preflight.py                              checks nodes + models + ffmpeg
```

## Matching the cloud pods (seam-free tail regeneration)

The `esrgan` mode is configured to produce **byte-for-byte-compatible** output with
the `multi-gpu-upscale` cloud pods: same model (`RealESRGAN_x2plus.pth`, 2×) → the
upscale is deterministic, so identical input frames give identical output pixels on
any GPU; and the same encode (**NVENC h264, 40 Mbit, 60 fps, yuv420p**) so chunks
concat with `-c copy`. A clip the pods didn't finish can be completed here and
spliced in with **no visible seam**.

To regenerate the **tail** a cloud run was cut off before finishing:
```bash
# T = duration (seconds) of the downloaded body (= sum of the pod chunks you have).
# Use the SAME crf16 source the pod upscaled (not the original), so input frames match.
python upscale_video.py "in_crf16.mp4" --mode esrgan --start-seconds T -o tail_4k.mp4
# then concat the body + this tail (stream copy) and mux audio.
```
`--start-seconds` seeks frame-exactly because cloud-segment boundaries are keyframes.
The 3080 Ti has only 12 GB, so ESRGAN will tile and run slower than a 5090 — lower
`--chunk-size` if you hit VRAM limits. Add `--encoder libx264` if a box lacks
`h264_nvenc` (still pixel-identical; only the compression differs).

## Claude Code skills (run it by asking)
The skills live at the repo level (`../skills/`, mirrored to `../tools/`):
- **video-upscale-setup** — "set up the video upscaler" → installs the VHS + UltimateSDUpscale nodes, downloads models, checks ffmpeg, runs preflight.
- **video-upscale** — give it a video path → speed-tests first, shows the ETA, **asks before committing**, then runs the chunked resumable pass.

Install on the PC (copy the whole `tools/` mirror to your skills dir):
```
cp -r ../tools/video-upscale-setup ../tools/video-upscale  ~/.claude/skills/
# then merge the entries from ../skills/skill-rules.json into ~/.claude/skills/skill-rules.json
```
Set `IMAGE_GEN_NVIDIA_REPO` to the repo root on the PC so the skills skip discovery.

## Why a driver and not just the JSON
A 15–20 min clip is **~28,800 frames @ 24fps (~36,000 @ 30fps)**. That can't sit
in one ComfyUI graph on 12 GB, and one graph has no resume. The driver explodes
the source to PNG frames once, then feeds ComfyUI a **window** of frames per
prompt (`VHS_LoadImages` `skip_first_images` + `image_load_cap`), pulls each
chunk's mp4 back via `/view`, and finally concats (stream-copy) + re-muxes the
**original audio**. Re-running the same command **skips chunks already done** —
Ctrl-C / lose the pod and just run it again.

## ⚠️ Read this before launching a full clip
**SDXL tile refine runs per frame, and 4K tiling on a 3080 Ti is slow** — expect
**seconds to tens of seconds *per frame*.** Do the math:

| frames | 6 s/frame | 15 s/frame |
|--------|-----------|------------|
| 20 min @ 24fps (28.8k) | ~48 h | ~120 h |
| 20 min @ 30fps (36k)   | ~60 h | ~150 h |

A 20-minute clip in `--mode sdxl` is a **multi-day render.** Plan for it:
- **Always** run `--preview-seconds 20` first. The driver prints real
  **s/frame and a live ETA** after chunk 1 — decide with that number, not a guess.
- Use **`--mode esrgan`** (4x-UltraSharp only, no diffusion → many frames/sec, no
  flicker) for the bulk of long footage; reserve `sdxl` for hero shots / short clips.
- For 15–20 min at genuine SDXL quality, a 24 GB card (or a rented RunPod 4090)
  pays for itself. The driver is host-agnostic — point `--comfy-url` at a tunnel.

## Requirements
ComfyUI custom nodes:
- **ComfyUI-VideoHelperSuite** — `VHS_LoadImages`, `VHS_VideoCombine`
- **ComfyUI_UltimateSDUpscale** — `UltimateSDUpscale` *(sdxl mode only)*

Models (or just run `fetch_models.py`):
- SDXL checkpoint (default `RealVisXL_V5.0_fp16.safetensors`) in `models/checkpoints/` — sdxl mode
- `4x-UltraSharp.pth` in `models/upscale_models/` (both modes)

One-command setup:
```bash
pip install --break-system-packages requests huggingface_hub
python fetch_models.py --comfy-root "C:/path/to/ComfyUI"     # add --skip-checkpoint for esrgan-only
# install the two custom nodes (UltimateSDUpscale needs --recursive), restart ComfyUI, then:
python preflight.py                                          # verifies nodes + models + ffmpeg
```

Local: `pip install --break-system-packages requests` + **ffmpeg/ffprobe on PATH**
(on the same machine as the frames).

## Run
```bash
# 1) speed test on a 20s slice — READ THE ETA IT PRINTS
python upscale_video.py clip.mp4 --mode sdxl --preview-seconds 20

# 2) full SDXL run, local ComfyUI
python upscale_video.py clip.mp4 -o clip_4k.mp4 --mode sdxl \
    --comfy-url http://127.0.0.1:8188 --chunk-size 120

# fast model-only pass (minutes, not days)
python upscale_video.py clip.mp4 -o clip_4k.mp4 --mode esrgan

# inspect the exact graph for chunk 0 without queuing anything
python upscale_video.py clip.mp4 --dry-run
```
Scratch lands in `<clip>_work/` (`frames_in/`, `chunks/`). Safe to delete after.

## Knobs that matter (sdxl)
- `--denoise` (default **0.18**) — the single most important knob. ≤0.25 keeps
  frames coherent; >0.3 and each frame invents its own detail → **boiling/flicker.**
  If output is too soft, *don't* raise denoise — the ESRGAN pass + a sharper
  checkpoint give crispness without the shimmer.
- `--tile 1024` — **lower to 768/512 if you OOM** at 4K on 12 GB.
- `--chunk-size 120` — frames per prompt. Lower if system RAM is tight (each
  chunk's frames are held in RAM before encode); higher = less per-prompt overhead.
- `--steps 18`, `--cfg 5.0`, `--seed 777` (seed is **fixed across all frames** on
  purpose — randomizing per frame guarantees flicker).

## If flicker still shows
Low denoise + fixed seed kills most of it. For the rest, a **post** deflicker beats
fighting SDXL: `ffmpeg -i out_4k.mp4 -vf deflicker=mode=pm:size=10 ...`, or
Resolve's Deflicker. Cheaper and more reliable than per-frame coherence tricks.

## Optional: tile ControlNet
These graphs rely on **low denoise** to lock structure (sufficient at 0.18). If
you push denoise higher and want geometry pinned, add an SDXL **Tile** ControlNet
(`xinsir`/`TTPlanet`) applied per tile — it needs a tile-aware variant of the
Ultimate node, so it's left out by default to keep the graph robust over tens of
thousands of unattended frames. Ask and I'll wire the tile-CN variant.

## Node-name drift
If `/prompt` is rejected with an unknown-node error, your VHS build may use
`VHS_LoadImagesPath` instead of `VHS_LoadImages` (or different input names). Run
`--dry-run`, compare against your installed node, and adjust node `"5"`/`"7"` in
the JSON. Everything else is stock ComfyUI.
