# Multi-GPU 4K upscale (ComfyUI)

One pod, all GPUs (`GPUS`, default 3 — RunPod's per-pod cap), shared NVMe. Upscales a clip to 4K in a **single pass**: every
frame goes through a model-only upscaler, fanned out across all GPUs, then
re-encoded at the source frame rate with the original audio. One deliverable:
`<name>_4k.mp4`.

Model-only (ESRGAN-class `ImageUpscaleWithModel`), so the upscale is deterministic
per frame — no diffusion hallucination, no temporal flicker, and frames
re-assemble seamlessly.

## Run

```bash
set -a; . config.env; set +a     # edit config.env first
./bootstrap.sh                    # install ComfyUI + VHS, launch one instance per GPU
python orchestrator.py speedtest  # measures throughput, prints cost/ETA, then gates
python orchestrator.py all        # speedtest -> upscale -> encode  (or run phases solo)
```

Phases can run individually: `speedtest`, then `run`. From any other shell:

```bash
python orchestrator.py status     # live progress + per-GPU heartbeat
```

## Knobs (`config.env`)

- `SOURCE`, `WORK` — input clip / scratch dir (defaults to `<SOURCE>_work`)
- `GPUS`, `BASE_PORT` — cluster size / ComfyUI ports
- `SEGMENTS` — queue granularity; more = better load balance + faster source-frame drain
- `SUBBATCH` — frames per ComfyUI prompt; lower if you hit VRAM limits
- `UPSCALE_MODEL`, `FORCE_UHD`
- `SPEEDTEST_FRAMES`, `GPU_HOURLY`, `CONFIRM` (1 = skip the gate)
- `PROMPT_TIMEOUT`, `MAX_ATTEMPTS` — stuck-prompt watchdog + per-job requeue

## Confirm before first run

Two things depend on your ComfyUI build (flagged in `workflows.py`):

1. **Upscale model filename** lands in `ComfyUI/models/upscale_models/`. A **2×**
   model maps 1920×1080 → exactly 3840×2160. With a 4× model, set `FORCE_UHD=1`
   to append a downscale to UHD.
2. **VHS** loader class `VHS_LoadImagesPath` exists (VideoHelperSuite). Older
   builds use `VHS_LoadImages` — set `VHS_LOADER` in `config.env`.

## Robustness

- Each ComfyUI instance gets its own output dir (`comfyout/<port>/`) and temp dir
  — no cross-instance filename collisions.
- Per-port health ping before each segment; stuck prompts time out
  (`PROMPT_TIMEOUT`), get `/interrupt`-ed, and the segment is requeued (up to
  `MAX_ATTEMPTS`) onto a healthy worker. An unhealthy worker drops out of the pool
  and leaves its segment for the others.
- **Delete-as-you-go:** source frames are extracted once, and each segment's
  source frames are deleted the moment its 4K output is saved — so the
  source-frame pool drains as the run progresses rather than sitting at full size.
  The 4K frames (the deliverable) are kept. Raising `SEGMENTS` drains the pool in
  finer steps, lowering peak source-frame disk.
- Resumable in spirit: completed 4K frames stay on disk and are overwritten
  idempotently on re-run; a crashed run can be re-launched.

## Layout

```
multi-gpu-upscale/
├── config.env        # knobs
├── bootstrap.sh      # install + launch GPUS instances, one per GPU
├── workflows.py      # ComfyUI graph builder; build-confirm flags
├── orchestrator.py   # speedtest | run | all | status
├── comfyout/<port>/  # per-instance ComfyUI output (created at runtime)
└── logs/             # per-instance ComfyUI logs
```

Under `WORK/`: `frames_src/` (source frames, drained as upscaled), `frames_4k/`
(upscaled, kept), `state.json` (progress for `status`).
