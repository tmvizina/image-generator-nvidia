# pipeline — seed → finished art (auto fan-out)

One command that chains the validated stages over a folder of seed images on the
3080 Ti's ComfyUI:

```
RealVisXL refine (native, denoise 0.1/0.15/0.2)  ->  4x-UltraSharp  ->  eye-detail (0.3/0.4)
```

Per seed image that's **6 finals** (3 refine × 2 eye) plus per-stage comparison
stitches. **CodeFormer is deliberately NOT in the auto chain** — run it as a
separate manual polish (`../face-restore/face_restore.py`) on whichever finals you pick.

It does the pixels by **reusing the existing drivers** — no new render logic:
| stage | driver | what |
|---|---|---|
| refine | `../image-upscale/upscale_image.py --refine --upscale-by 1.0` | RealVisXL tile-refine in place at native res |
| upscale | `../image-upscale/upscale_image.py` (clean) | 4x-UltraSharp |
| eyes | `../face-restore/eye_detailer.py` | Eyeful eye-bbox → RealVisXL inpaint |

## Run

```bash
# whole seed folder, auto end-to-end
python seed_pipeline.py --input "/path/to/seed images/<Character>"

# single image, custom sweeps
python seed_pipeline.py --input img.png --refine-denoise 0.1,0.15,0.2 --eye-denoise 0.3,0.4

# see every command, render nothing
python seed_pipeline.py --input ./seeds --dry-run

# run only some stages (e.g. re-run eyes after tweaking)
python seed_pipeline.py --input ./seeds --stages eyes
```

Run it with a **python that has `requests` + `pillow`** — it defaults `--python`
to the Comfy Desktop venv (`…\ComfyUI\.venv\Scripts\python.exe`), which has both.

## Output tree

```
<input>/pipeline_out/        (or --out)
  1_refine/   <stem>__r{d}.png            + <stem>__refine.png   (orig | r0.1 | r0.15 | r0.2)
  2_masters/  <stem>__r{d}_4x.png
  3_eyes/     <stem>__r{d}_4x_eye_d{e}.png + <stem>__finals.png   (the 6 finals grid)
```

Names chain the whole path, so a final like `Charlie__r0.15_4x_eye_d0.3.png` is
fully traceable. Pick the winner per character from `__finals.png`.

## Notes
- **Resumable** — skips any output already on disk; safe to re-run / interrupt.
- **Knobs:** `--refine-denoise`, `--eye-denoise`, `--seed`, `--comfy-url`, `--stages`, `--dry-run`.
- **CodeFormer add-on:** to face-polish a chosen final,
  `python ../face-restore/face_restore.py "<final>.png" --fidelity 0.7`.
- **Throughput:** ~3–4 min per seed image on the 3080 Ti (3 refine ≈ native-res, fast 4x, 6 eye passes). A 30-image seed set ≈ ~2 h, ~180 finals.
- Requires ComfyUI up with RealVisXL_V5.0, 4x-UltraSharp, the Eyeful eye-bbox model, and Impact Pack loaded (see `../face-restore/` setup).
```
