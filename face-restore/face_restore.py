#!/usr/bin/env python3
"""
face_restore.py — targeted CodeFormer face polish via ComfyUI (facerestore_cf node).

Detects the face(s), restores ONLY that region, blends back; the rest of the image
is untouched. NEVER overwrites the input — writes a new <stem>_cf<fidelity>.png.

  codeformer_fidelity: 0..1.  HIGHER = closer to the original (subtler polish);
  LOWER = stronger cleanup / more change. ~0.7-0.9 keeps the likeness.

Graph: LoadImage -> FaceRestoreModelLoader(codeformer.pth)
       -> FaceRestoreCFWithModel(detection, fidelity) -> SaveImage

Examples:
  python face_restore.py "img.png" --fidelity 0.8
  python face_restore.py ./Picks -o ./Picks_faces --fidelity 0.7
  python face_restore.py "img.png" --dry-run
"""
from __future__ import annotations

import sys as _u
for _s in (_u.stdout, _u.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass

import argparse, json, time, uuid
from pathlib import Path
try:
    import requests
except ImportError:
    sys.exit("pip install requests")
import sys

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class Comfy:
    def __init__(self, url): self.url=url.rstrip("/"); self.cid=uuid.uuid4().hex
    def upload(self, p: Path):
        with p.open("rb") as fh:
            r=requests.post(f"{self.url}/upload/image", files={"image":(p.name,fh,"application/octet-stream")}, data={"overwrite":"true","type":"input"}, timeout=120)
        r.raise_for_status(); j=r.json(); return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]
    def queue(self, g):
        r=requests.post(f"{self.url}/prompt", json={"prompt":g,"client_id":self.cid}, timeout=60)
        if r.status_code!=200: raise RuntimeError(f"/prompt rejected ({r.status_code}): {r.text[:1200]}")
        return r.json()["prompt_id"]
    def wait(self, pid, poll=2.0):
        while True:
            h=requests.get(f"{self.url}/history/{pid}", timeout=30).json()
            if pid in h:
                e=h[pid]
                if e.get("status",{}).get("status_str")=="error": raise RuntimeError(f"ComfyUI error: {json.dumps(e['status'])[:1500]}")
                if e.get("outputs"): return e["outputs"]
            time.sleep(poll)
    def save(self, outs, dest: Path):
        for node in outs.values():
            for it in node.get("images",[]) or []:
                r=requests.get(f"{self.url}/view", params={"filename":it["filename"],"subfolder":it.get("subfolder",""),"type":it.get("type","output")}, timeout=300)
                r.raise_for_status(); dest.write_bytes(r.content); return True
        return False


def build_graph(uploaded, args, prefix):
    g={}
    def add(ct,inp):
        k=str(len(g)+1); g[k]={"class_type":ct,"inputs":inp}; return k
    load=add("LoadImage", {"image":uploaded})
    frm =add("FaceRestoreModelLoader", {"model_name":args.model})
    fr  =add("FaceRestoreCFWithModel", {"image":[load,0], "facerestore_model":[frm,0], "facedetection":args.detection, "codeformer_fidelity":args.fidelity})
    add("SaveImage", {"images":[fr,0], "filename_prefix":prefix})
    return g


def gather(src: Path):
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS and "_cf" not in p.stem)
    return [src]


def main():
    ap=argparse.ArgumentParser(description="CodeFormer face polish (never overwrites input)")
    ap.add_argument("target", type=Path)
    ap.add_argument("-o","--out", type=Path, help="output dir (default: alongside the input)")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--fidelity", type=float, default=0.7, help="0..1; higher = closer to original")
    ap.add_argument("--model", default="codeformer.pth")
    ap.add_argument("--detection", default="retinaface_resnet50", choices=["retinaface_resnet50","retinaface_mobile0.25","YOLOv5l","YOLOv5n"])
    ap.add_argument("--dry-run", action="store_true")
    args=ap.parse_args()

    if not args.target.exists(): sys.exit(f"no such path: {args.target}")
    imgs=gather(args.target)
    if not imgs: sys.exit(f"no images in {args.target}")
    out_dir = args.out if args.out else None
    if out_dir: out_dir.mkdir(parents=True, exist_ok=True)
    comfy=None if args.dry_run else Comfy(args.comfy_url)
    tag=f"cf{args.fidelity:g}"
    print(f"CodeFormer face polish — fidelity {args.fidelity} ({args.detection})  |  {len(imgs)} image(s)")

    for i,img in enumerate(imgs,1):
        base=(out_dir/img.stem) if out_dir else img.with_suffix("")
        dest=base.with_name(f"{base.name}_{tag}.png")
        if dest.resolve()==img.resolve(): dest=base.with_name(f"{base.name}_{tag}_out.png")  # never overwrite source
        if dest.exists() and dest.stat().st_size>0:
            print(f"[{i}/{len(imgs)}] skip (exists) {dest.name}"); continue
        if args.dry_run:
            print(json.dumps(build_graph("<uploaded>",args,f"fr_{tag}"),indent=2)); print(f"# would write {dest.name}"); continue
        up=comfy.upload(img); g=build_graph(up,args,f"fr_{tag}_{uuid.uuid4().hex[:6]}")
        t0=time.time(); outs=comfy.wait(comfy.queue(g))
        ok=comfy.save(outs,dest)
        print(f"[{i}/{len(imgs)}] {img.name} -> {dest.name if ok else '(no image returned)'}  ({time.time()-t0:.1f}s)")
    print("done.")


if __name__=="__main__":
    main()
