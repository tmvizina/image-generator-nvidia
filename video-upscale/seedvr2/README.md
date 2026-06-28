# seedvr2 — temporal 1080p→4K video upscaling on a rented GPU pod

SeedVR2 (ByteDance) is a **temporally-aware** diffusion-transformer video upscaler.
Unlike the per-frame SDXL tile-refine path in `../` (which fights boiling/flicker
with low denoise + a post deflicker), SeedVR2 processes a window of consecutive
frames together, so coherence is built in. This folder runs it on a **pod you
rent yourself** (RunPod / Vast / Lambda) and brings the results back to your PC.

## The four workflows

| launcher | model | input | fits |
|----------|-------|-------|------|
| `run_3b_single.ps1` | 3B | one video | 24 GB pod (RTX 4090) |
| `run_3b_folder.ps1` | 3B | a folder of videos | 24 GB pod |
| `run_7b_single.ps1` | 7B | one video | 24 GB (fp8) / 40 GB+ (fp16) |
| `run_7b_folder.ps1` | 7B | a folder of videos | 24 GB (fp8) / 40 GB+ (fp16) |

Each one does the **whole** round-trip autonomously:
**provision** (install ComfyUI + the VHS & SeedVR2 nodes + the model on a bare CUDA
pod) → **upload** the source(s) → **run** SeedVR2 on the pod → **download + verify**
(sha256) only the finished 4K mp4(s) → **signal** (Windows toast + a terminal banner
+ a `DONE_*.txt` manifest) and tell you plainly the **pod is safe to tear down**.

## What goes over the wire (and what doesn't)
Only the **source video(s)** go up and the **finished 4K mp4(s)** come down. The
exploded PNG frames (tens of GB) are created, processed, and discarded **on the
pod** — ComfyUI runs at `127.0.0.1:8188` there and the on-pod driver talks to it
locally, so no tunnel is needed and no frame data crosses the network.

## One-time setup
1. Rent a **bare CUDA pod** (e.g. RunPod "CUDA 12.x" or any PyTorch image) and add
   your SSH public key. For 3B or 7B-fp8 pick a **24 GB** card; for 7B-fp16 pick
   **40 GB+** (A100/H100).
2. `copy pod.env.example pod.env` and fill in the pod's SSH host/port/user/key
   (from the pod's *Connect* panel). `pod.env` is git-ignored.
3. Make sure the **OpenSSH client** is present (`ssh`/`scp` — built into Win 10/11)
   and `python` has `requests` (`pip install requests`). Everything else is
   installed *on the pod* by `provision_pod.sh`.

## Run
```powershell
# single clip, 3B (great quality, cheapest)
.\run_3b_single.ps1 C:\videos\clip.mp4

# always speed-test first — process only 4 s and read the printed s/frame + ETA
.\run_3b_single.ps1 C:\videos\clip.mp4 -- --preview-seconds 4

# a whole folder, 7B fp8 on a 24 GB pod
.\run_7b_folder.ps1 C:\videos\clips

# 7B fp16 on a rented A100/H100 (best possible)
.\run_7b_single.ps1 C:\videos\clip.mp4 -EnvFile a100.env -- --precision fp16 --blocks-to-swap 0
```
Everything after `--` is forwarded straight to `seedvr2_pod.py` / the on-pod
runner (`--resolution`, `--batch-size`, `--chunk-size`, `--blocks-to-swap`,
`--preview-seconds`, `--skip-provision`, `--dry-run`, `--no-toast`).

Results land in `<input>_4k_out\` next to your source, with a `manifest.json` and a
`DONE_<timestamp>.txt`.

## Resumable — lose the pod, just re-run
Re-running the same launcher: provisioning is skipped (marker on the pod), finished
videos and per-video chunks are skipped, and already-downloaded+checksum-verified
outputs aren't pulled again. Ctrl-C or a dead pod costs you at most the in-flight
chunk.

## Knobs that matter
- **`--model` / `--precision`** — 3B is the value pick; 7B is sharper/cleaner on
  badly degraded footage. fp8 ≈ half the VRAM of fp16 for a small quality cost.
- **`--resolution`** (default **2160**) — SeedVR2's target **short edge**. 2160 → 4K
  for 16:9. Set 1440 for 1440p, etc.
- **`--batch-size`** (default **33**) — temporal window; **use 4n+1** values
  (5, 9, 13, … 33). Bigger = steadier motion + more VRAM. Drop it first if you OOM.
- **`--blocks-to-swap`** — offload DiT blocks to CPU to fit a smaller card (the 7B
  launchers default to 16). 0 = fastest, needs the most VRAM.
- **`--chunk-size`** (default **200**) — frames per ComfyUI prompt = the resume
  granularity. Chunk boundaries are independent prompts, so **larger is smoother**
  on a roomy pod (fewer seams), smaller gives finer resume.

## VRAM cheat-sheet
| card | 3B | 7B |
|------|----|----|
| 24 GB (4090)   | fp16, swap 0 | **fp8, swap 16** (default) |
| 40–48 GB (A6000/A100-40) | fp16, swap 0, big batch | fp16, swap 8–16 |
| 80 GB (A100/H100) | fp16, max batch | **fp16, swap 0** (best) |

## Files
```
seedvr2_pod.py        local orchestrator: ssh/scp provision -> run -> pull -> verify -> signal
seedvr2_runner.py     ON-POD driver: ffmpeg explode -> chunked SeedVR2 -> concat + audio mux
provision_pod.sh      bare CUDA pod -> ComfyUI + VHS + SeedVR2 node + model + VAE, started
workflows/video_upscale_seedvr2.api.json   the ComfyUI graph (VHS -> SeedVR2 -> VHS)
run_3b_single.ps1 / run_3b_folder.ps1 / run_7b_single.ps1 / run_7b_folder.ps1
pod.env.example       copy to pod.env with your SSH details
```

## Node-name drift
The graph uses the V3 SeedVR2 nodes `SeedVR2LoadDiTModel`, `SeedVR2LoadVAEModel`,
`SeedVR2VideoUpscaler` and VHS `VHS_LoadImages` / `VHS_VideoCombine`. If a future
node build renames these, `--preflight` (run automatically before every job) prints
exactly which node/model is missing so you fix the JSON before burning pod time.
The runner's `--preflight-only` checks and exits without rendering.
