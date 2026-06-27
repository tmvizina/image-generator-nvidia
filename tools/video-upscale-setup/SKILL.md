---
name: video-upscale-setup
description: One-shot setup of the 1080p→4K SDXL video-upscale pipeline on this NVIDIA/3080 Ti PC. Installs the ComfyUI-VideoHelperSuite and ComfyUI_UltimateSDUpscale custom nodes, downloads the SDXL photoreal checkpoint (RealVisXL V5) + the 4x-UltraSharp upscale model into the right ComfyUI folders (via fetch_models.py), checks ffmpeg/ffprobe are on PATH, and runs preflight.py against the live ComfyUI to verify every node and model. Gets a bare PC ready to upscale video.
when_to_use: Use when the user wants to SET UP / INSTALL / PREPARE the video upscaler — they say "set up the video upscale", "install the upscale models", "set up comfyui for video upscaling", "get the 4k upscaler ready", "install VHS / UltimateSDUpscale", "run video preflight", or point at the image-generator-nvidia repo's video-upscale flow and ask to make it runnable. For actually upscaling a clip once set up, use video-upscale instead.
argument-hint: "[optional: ComfyUI root path, e.g. C:/ComfyUI] [optional: --skip-checkpoint for esrgan-only]"
---

# Video Upscale — Setup

You are setting up the **video-upscale** flow (`video-upscale/`). Execute the steps; report
a clear ✓/✗ status at the end.

## 0. Locate the scripts
The setup scripts live in the **image-generator-nvidia** repo under `video-upscale/`
(`fetch_models.py`, `preflight.py`). Find that folder: `$IMAGE_GEN_NVIDIA_REPO/video-upscale`,
else relative to this skill (`<repo>/skills/video-upscale-setup/` → repo root two levels up,
then `video-upscale/`), else search for `upscale_video.py`, else ask. Run python commands from
that `video-upscale/` folder. Deps: `pip install --break-system-packages requests huggingface_hub`.

## 1. Confirm the ComfyUI install
Determine the ComfyUI root (the folder with `models/`). Use the arg if given, else ask.
Verify `<root>/models/` exists.

## 2. ffmpeg / ffprobe
The driver shells out to ffmpeg to explode frames and to concat + mux audio. Check both
are on PATH (`ffmpeg -version`). On Windows, if missing: `winget install ffmpeg` (or
choco/scoop), then reopen the shell.

## 3. Install the custom nodes (if missing)
```
git -C "<root>/custom_nodes" clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite
git -C "<root>/custom_nodes" clone --recursive https://github.com/ssitu/ComfyUI_UltimateSDUpscale
```
`ComfyUI_UltimateSDUpscale` MUST be cloned **--recursive** (it uses submodules) or
`UltimateSDUpscale` won't load. Install any node requirements
(`pip install --break-system-packages -r <each>/requirements.txt` if present), then tell
the user to **restart ComfyUI**.

## 4. Download the models
```
python fetch_models.py --comfy-root "<root>"
```
Lands `RealVisXL_V5.0_fp16.safetensors` in `models/checkpoints/` and `4x-UltraSharp.pth`
in `models/upscale_models/`. Add `--skip-checkpoint` if the user only wants the fast
`esrgan` mode. To use a different SDXL checkpoint, pass `--checkpoint-repo/--checkpoint-file`
(and remember to pass `--ckpt-name` when running). Re-running skips existing files.

## 5. Verify against the live ComfyUI
With ComfyUI running and restarted:
```
python preflight.py --comfy-url http://127.0.0.1:8188
```
Resolve any ✗: missing node → re-check step 3 (+ restart / --recursive); missing model →
re-run step 4; missing ffmpeg → step 2.

## 6. Report
Summarize: ComfyUI root, ffmpeg present?, both nodes installed?, both models present?,
preflight result. If all ✓, tell the user they can now upscale a clip with the
**video-upscale** skill — and remind them it ALWAYS does a short `--preview-seconds`
speed test first because a full 15–20 min SDXL pass is a multi-day render. Suggest saving
the resolved repo + ComfyUI paths to memory to avoid re-discovery next time.
