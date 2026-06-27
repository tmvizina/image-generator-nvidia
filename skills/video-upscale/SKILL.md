---
name: video-upscale
description: Upscale a 1080p video to 4K by invoking upscale_video.py directly against a running ComfyUI on the 3080 Ti. Handles the SDXL tile-refine path (best quality, slow) and the ESRGAN model-only path (fast). The user just supplies a video path; the skill runs a short speed-test first, reports the real ETA, gets confirmation, then runs the chunked, resumable, audio-preserving full pass. Built to never silently launch a multi-day render.
when_to_use: Use when the user gives a VIDEO FILE path and wants it upscaled to 4K — they say "upscale this video", "make this 4k", "run the video upscaler on <path>", "1080p to 4k this clip", "esrgan/sdxl upscale this". Requires the pipeline to be set up first (run video-upscale-setup if nodes/models/ffmpeg are missing). For installing the models/nodes, use video-upscale-setup instead.
argument-hint: "<video path> [--mode sdxl|esrgan] [--chunk-size N] [-o out.mp4]"
---

# Video Upscale — Run

You drive `upscale_video.py` for the user. They give a video; you run it safely and
report. **The cardinal rule: never launch a full SDXL pass without showing the ETA and
getting a go-ahead** — a 15–20 min clip in sdxl mode is a multi-DAY render on a 12 GB card.

## 0. Locate the scripts + check inputs
`upscale_video.py` lives in the **image-generator-nvidia** repo under `video-upscale/`.
Find it: `$IMAGE_GEN_NVIDIA_REPO/video-upscale`, else relative to this skill
(`<repo>/skills/video-upscale/` → repo root two levels up, then `video-upscale/`), else
search for `upscale_video.py`, else ask. Run from that folder (`pip install
--break-system-packages requests` if needed). Confirm the target video exists.

## 1. Make sure it's set up
A quick `python preflight.py --mode <mode>` confirms nodes + models + ffmpeg. If anything
is missing, stop and point the user at **video-upscale-setup** rather than failing mid-job.

## 2. Pick the mode (ask if unsure)
- **esrgan** — 4x-UltraSharp only, no diffusion: many frames/sec, no flicker, minutes not
  days. Recommend this for the BULK of long footage and when "good enough + fast" wins.
- **sdxl** — UltimateSDUpscale tile refine: best detail, but **seconds–tens of seconds PER
  FRAME** at 4K on a 3080 Ti. Reserve for short / hero clips.
If the clip is long (≳ a couple minutes) and the user asked for sdxl, surface the
esrgan option before committing.

## 3. ALWAYS speed-test first (sdxl mode)
Run a short slice and read the printed s/frame + ETA:
```
python upscale_video.py "<video>" --mode sdxl --preview-seconds 20
```
Report the measured s/frame and the extrapolated full-clip ETA in hours/days. **Then ask
the user to confirm** before the full run. For esrgan a preview is optional but still cheap.

## 4. Run the full pass
```
python upscale_video.py "<video>" -o "<out_4k.mp4>" --mode <mode> --chunk-size 120
```
It's chunked + **resumable** (re-running skips finished chunks), and re-muxes the original
audio. Pass through user overrides: `--mode`, `--chunk-size` (lower if RAM-tight), `--tile`
(lower, e.g. 768/512, if it OOMs in sdxl), `--ckpt-name`, `--steps`, `--denoise`,
`--comfy-url`. Note the scratch dir is `<video>_work/` (frames can be tens of GB — make sure
there's disk).

## 5. Report
Give the output path, total wall-clock, and chunk count. If it OOM'd, suggest `--tile 768`
or a lower `--quant`/checkpoint and re-run (it resumes). If the user wants long footage at
SDXL quality without a multi-day wait, mention renting a 24 GB cloud GPU (RunPod) and
pointing `--comfy-url` at the tunnel — the driver is host-agnostic. If results flicker,
suggest the post `ffmpeg deflicker` pass from the README.
