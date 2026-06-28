#!/usr/bin/env python3
"""
eye_detailer.py — targeted EYE fix via ComfyUI Impact-Pack FaceDetailer + the
Eyeful eye-bbox detector + RealVisXL inpaint. Detects each eye, redraws ONLY that
region at higher res, blends back. Fixes gaze/asymmetry/malformed eyes that a
restorer (CodeFormer) can't. NEVER overwrites input — writes <stem>_eye_d<denoise>.png.

Graph: CheckpointLoader(RealVisXL) + CLIPTextEncode x2 +
       UltralyticsDetectorProvider(Eyeful eye-bbox) + LoadImage -> FaceDetailer -> SaveImage

Examples:
  python eye_detailer.py "img.png" --denoise 0.4
  python eye_detailer.py ./Picks -o ./Picks_eyes --denoise 0.4
  python eye_detailer.py "img.png" --dry-run
"""
from __future__ import annotations
import sys
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
import argparse, json, time, uuid
from pathlib import Path
try:
    import requests
except ImportError:
    sys.exit("pip install requests")

IMAGE_EXTS={".png",".jpg",".jpeg",".webp",".bmp"}

class Comfy:
    def __init__(s,u): s.url=u.rstrip("/"); s.cid=uuid.uuid4().hex
    def upload(s,p):
        with p.open("rb") as fh:
            r=requests.post(f"{s.url}/upload/image",files={"image":(p.name,fh,"application/octet-stream")},data={"overwrite":"true","type":"input"},timeout=120)
        r.raise_for_status(); j=r.json(); return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]
    def queue(s,g):
        r=requests.post(f"{s.url}/prompt",json={"prompt":g,"client_id":s.cid},timeout=60)
        if r.status_code!=200: raise RuntimeError(f"/prompt rejected ({r.status_code}): {r.text[:1400]}")
        return r.json()["prompt_id"]
    def wait(s,pid,poll=2.0):
        while True:
            h=requests.get(f"{s.url}/history/{pid}",timeout=30).json()
            if pid in h:
                e=h[pid]
                if e.get("status",{}).get("status_str")=="error": raise RuntimeError(f"ComfyUI error: {json.dumps(e['status'])[:1500]}")
                if e.get("outputs"): return e["outputs"]
            time.sleep(poll)
    def save(s,outs,dest):
        for node in outs.values():
            for it in node.get("images",[]) or []:
                if it.get("type")=="temp": continue
                r=requests.get(f"{s.url}/view",params={"filename":it["filename"],"subfolder":it.get("subfolder",""),"type":it.get("type","output")},timeout=300)
                r.raise_for_status(); dest.write_bytes(r.content); return True
        return False

def build_graph(uploaded,args,prefix):
    g={}
    def add(ct,inp): k=str(len(g)+1); g[k]={"class_type":ct,"inputs":inp}; return k
    ck =add("CheckpointLoaderSimple",{"ckpt_name":args.checkpoint})
    pos=add("CLIPTextEncode",{"text":args.prompt,"clip":[ck,1]})
    neg=add("CLIPTextEncode",{"text":args.neg,"clip":[ck,1]})
    det=add("UltralyticsDetectorProvider",{"model_name":args.detector})
    ld =add("LoadImage",{"image":uploaded})
    fd =add("FaceDetailer",{
        "image":[ld,0],"model":[ck,0],"clip":[ck,1],"vae":[ck,2],
        "positive":[pos,0],"negative":[neg,0],"bbox_detector":[det,0],
        "guide_size":args.guide_size,"guide_size_for":True,"max_size":args.max_size,
        "seed":args.seed if args.seed>=0 else int(uuid.uuid4().int%(2**32)),
        "steps":args.steps,"cfg":args.cfg,"sampler_name":args.sampler,"scheduler":args.scheduler,
        "denoise":args.denoise,"feather":args.feather,"noise_mask":True,"force_inpaint":True,
        "bbox_threshold":args.bbox_threshold,"bbox_dilation":10,"bbox_crop_factor":args.crop_factor,
        "sam_detection_hint":"center-1","sam_dilation":0,"sam_threshold":0.93,"sam_bbox_expansion":0,
        "sam_mask_hint_threshold":0.7,"sam_mask_hint_use_negative":"False","drop_size":10,
        "wildcard":"","cycle":1})
    add("SaveImage",{"images":[fd,0],"filename_prefix":prefix})
    return g

def gather(src):
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS and "_eye" not in p.stem)
    return [src]

def main():
    ap=argparse.ArgumentParser(description="Eye fix via FaceDetailer + Eyeful (never overwrites input)")
    ap.add_argument("target",type=Path)
    ap.add_argument("-o","--out",type=Path)
    ap.add_argument("--comfy-url",default="http://127.0.0.1:8188")
    ap.add_argument("--denoise",type=float,default=0.4)
    ap.add_argument("--checkpoint",default="RealVisXL_V5.0_fp16.safetensors")
    ap.add_argument("--detector",default="bbox/Eyeful_v2-Paired.pt")
    ap.add_argument("--steps",type=int,default=20)
    ap.add_argument("--cfg",type=float,default=7.0)
    ap.add_argument("--sampler",default="dpmpp_2m_sde_gpu")
    ap.add_argument("--scheduler",default="karras")
    ap.add_argument("--guide-size",type=float,default=512)
    ap.add_argument("--max-size",type=float,default=1024)
    ap.add_argument("--feather",type=int,default=5)
    ap.add_argument("--bbox-threshold",type=float,default=0.5)
    ap.add_argument("--crop-factor",type=float,default=3.0)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--prompt",default="sharp symmetric eyes, clear detailed irises and round pupils, natural catchlights, looking straight ahead, photorealistic, lifelike")
    ap.add_argument("--neg",default="crossed eyes, googly eyes, asymmetric eyes, lazy eye, deformed pupils, blurry eyes, extra eyes, cataracts")
    ap.add_argument("--dry-run",action="store_true")
    args=ap.parse_args()

    if not args.target.exists(): sys.exit(f"no such path: {args.target}")
    imgs=gather(args.target)
    if not imgs: sys.exit(f"no images in {args.target}")
    out_dir=args.out if args.out else None
    if out_dir: out_dir.mkdir(parents=True,exist_ok=True)
    comfy=None if args.dry_run else Comfy(args.comfy_url)
    tag=f"eye_d{args.denoise:g}"
    print(f"eye-detailer — denoise {args.denoise} ({args.detector})  |  {len(imgs)} image(s)")
    for i,img in enumerate(imgs,1):
        base=(out_dir/img.stem) if out_dir else img.with_suffix("")
        dest=base.with_name(f"{base.name}_{tag}.png")
        if dest.resolve()==img.resolve(): dest=base.with_name(f"{base.name}_{tag}_out.png")
        if dest.exists() and dest.stat().st_size>0:
            print(f"[{i}/{len(imgs)}] skip (exists) {dest.name}"); continue
        if args.dry_run:
            print(json.dumps(build_graph("<uploaded>",args,f"eye_{tag}"),indent=2)); print(f"# would write {dest.name}"); continue
        up=comfy.upload(img); g=build_graph(up,args,f"eye_{tag}_{uuid.uuid4().hex[:6]}")
        t0=time.time(); outs=comfy.wait(comfy.queue(g))
        ok=comfy.save(outs,dest)
        print(f"[{i}/{len(imgs)}] {img.name} -> {dest.name if ok else '(no image)'}  ({time.time()-t0:.1f}s)")
    print("done.")

if __name__=="__main__":
    main()
