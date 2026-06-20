# candidates-layout — folder-shape example (placeholders only)

These are **empty placeholder files** showing the on-disk shape `zimage_curate.py`
produces for one shot. They contain no pixels; they exist only to illustrate names.

In a real run these live **inside the chapter's `Generated Images/<chapter>/`**
folder (next to `image-prompts.zimage.md`):

```
<chapter>/
  image-prompts.zimage.md          # the prompts (run cinematographer-v2 first)
  _candidates/
    candidates.json                # the ledger (per-shot candidates/upscales/final)
    shot08/
      cand_01.png … cand_10.png    # `render --candidates 10` best-of-N
      _contact.png                 # labelled contact sheet (cand_NN + seed)
      up_c04.png  up_c09.png       # `upscale --shot 8 --picks 4,9` -> up_cNN.png
  shot08_A.png                     # `assign --shot 8 --A 9 --B 4` -> hero (A)
  shot08_B.png                     #                                  alternate (B)
```

Note: candidate indices are **1-based, zero-padded to 2 digits** (`cand_07.png`).
A (hero) and B (alternate) land in the chapter folder, not under `_candidates/`.
