#!/usr/bin/env python3
"""
fetch_models.py — pre-download the Z-Image base weights ai-toolkit trains
against, so the first `run.py` doesn't stall on a multi-GB download mid-job.

This is OPTIONAL: ai-toolkit will pull `model.name_or_path` from Hugging Face on
demand, and it fetches the de-distill **training adapter** for the z-image arch
itself. This script just warms the HF cache up front. The base repo is PUBLIC
(no token, no gated license).

    pip install --break-system-packages huggingface_hub
    python fetch_models.py                       # warms Tongyi-MAI/Z-Image-Turbo
    python fetch_models.py --repo Tongyi-MAI/Z-Image   # the de-turbo / base variant

Notes for a 12 GB card (3080 Ti):
    - Train against Z-Image-Turbo (default) with ai-toolkit's de-distill adapter.
    - The base snapshot is several GB; it lands in your HF cache (~/.cache/huggingface
      or $HF_HOME), shared with ai-toolkit — so it's downloaded once.
"""
from __future__ import annotations

import argparse
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="Warm the HF cache for Z-Image LoRA training")
    ap.add_argument("--repo", default="Tongyi-MAI/Z-Image-Turbo",
                    help="HF repo to pre-download (default the Turbo base)")
    ap.add_argument("--cache-dir", default=None, help="override HF cache dir (else HF_HOME / default)")
    args = ap.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("Missing dependency: pip install --break-system-packages huggingface_hub")

    print(f"↓ warming HF cache for {args.repo} (public; no token needed)…")
    path = snapshot_download(repo_id=args.repo, cache_dir=args.cache_dir)
    print(f"✓ cached: {path}")
    print("\nai-toolkit will reuse this cache. It also fetches the z-image de-distill "
          "training adapter on its own when the job's arch is z-image.")


if __name__ == "__main__":
    main()
