#!/usr/bin/env python3
"""
preflight.py — verify the flux-reference-angles flow can actually run BEFORE you
kick off a set. It reuses the **flux-kontext-refine** preflight (same nodes +
model files — this flow rides the Kontext graph) and layers on the bits this flow
adds: the Kontext graph file is present, generate.py imports, the content root +
'seed images/' tree resolve, and (optionally) a named character's seed resolves.

    python preflight.py --content-root "/path/.../Generated Images"
    python preflight.py --content-root "..." --character Gilbert --variant pre-plate
    python preflight.py --comfy-url http://127.0.0.1:8188 --unet flux1-kontext-dev-Q6_K.gguf
"""
from __future__ import annotations

# Force UTF-8 so status glyphs don't crash a non-UTF-8 (cp1252) console.
import sys as _utf8_console_guard
for _s in (_utf8_console_guard.stdout, _utf8_console_guard.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import argparse
import importlib.util
import sys
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("Missing dependency: pip install --break-system-packages requests")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
KONTEXT_DIR = REPO_ROOT / "flux-kontext-refine"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--content-root", default=None)
    ap.add_argument("--character", default="")
    ap.add_argument("--variant", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--unet", default="flux1-kontext-dev-Q5_K_M.gguf")
    ap.add_argument("--t5", default="t5xxl_fp8_e4m3fn_scaled.safetensors")
    ap.add_argument("--clip-l", dest="clip_l", default="clip_l.safetensors")
    ap.add_argument("--vae", default="ae.safetensors")
    args = ap.parse_args()

    ok = True

    # ---- this flow's own prerequisites ------------------------------------
    print("flux-reference-angles wiring:")
    wf = KONTEXT_DIR / "workflows" / "flux_kontext_refine.api.json"
    print(f"  {'✓' if wf.exists() else '✗'} Kontext graph: {wf}"
          + ("" if wf.exists() else "   -> run flux-kontext-setup (this flow reuses that graph)"))
    ok &= wf.exists()
    gen = REPO_ROOT / "generate.py"
    print(f"  {'✓' if gen.exists() else '✗'} generate.py (ComfyUI client + seed resolver): {gen}")
    ok &= gen.exists()

    # ---- content root + seed tree -----------------------------------------
    sys.path.insert(0, str(REPO_ROOT))
    import generate as G  # noqa: E402
    G.set_roots(G.resolve_content_root(args.content_root))
    print("\ncontent tree:")
    print(f"  {'✓' if G.GENERATED.is_dir() else '✗'} content root: {G.GENERATED}")
    ok &= G.GENERATED.is_dir()
    print(f"  {'✓' if G.SEED_ROOT.is_dir() else '✗'} seed tree:    {G.SEED_ROOT}"
          + ("" if G.SEED_ROOT.is_dir() else "   -> expected a 'seed images/' folder here"))
    ok &= G.SEED_ROOT.is_dir()
    if (args.character or args.image) and G.SEED_ROOT.is_dir():
        fra = _load_module(SCRIPT_DIR / "flux_reference_angles.py", "fra")
        ns = argparse.Namespace(character=args.character or None, variant=args.variant or None,
                                image=args.image or None, seed_json=None)
        try:
            seed = fra.resolve_seed(ns)
            print(f"  ✓ seed resolves: {seed.name}  ->  folder {fra.set_folder(ns).name}/")
        except SystemExit as e:
            print(f"  ✗ seed does not resolve: {e}")
            ok = False

    # ---- delegate the node + model-file checks to the Kontext preflight ----
    print()
    try:
        kp = _load_module(KONTEXT_DIR / "preflight.py", "kontext_preflight")
        info = requests.get(f"{args.comfy_url}/object_info", timeout=30).json()
        print(f"✓ ComfyUI reachable at {args.comfy_url}\n")
        print("nodes (Kontext graph):")
        for node, hint in kp.REQUIRED_NODES.items():
            present = node in info
            ok &= present
            print(f"  {'✓' if present else '✗'} {node}" + ("" if present else f"   -> {hint}"))
        print("\nmodel files:")
        checks = [
            ("unet gguf", args.unet, kp.file_options(info, "UnetLoaderGGUF", "unet_name"), "models/diffusion_models/"),
            ("t5 encoder", args.t5, kp.file_options(info, "DualCLIPLoader", "clip_name1"), "models/text_encoders/"),
            ("clip_l", args.clip_l, kp.file_options(info, "DualCLIPLoader", "clip_name2"), "models/text_encoders/"),
            ("vae", args.vae, kp.file_options(info, "VAELoader", "vae_name"), "models/vae/"),
        ]
        for label, want, opts, where in checks:
            present = want in opts
            ok &= present
            line = f"  {'✓' if present else '✗'} {label}: {want}"
            if not present:
                line += f"   -> put in {where} (run flux-kontext-setup / fetch_models.py)"
            print(line)
    except Exception as e:  # noqa: BLE001
        print(f"✗ cannot reach ComfyUI at {args.comfy_url} ({e})")
        print("  start ComfyUI first, or pass --comfy-url / a tunnel.")
        ok = False

    print("\n" + ("✓ ALL GOOD — run flux_reference_angles.py" if ok
                  else "✗ fix the ✗ items above (flux-kontext-setup installs the nodes + models)"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
