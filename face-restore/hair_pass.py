#!/usr/bin/env python3
"""
hair_pass.py — automatic HAIR-only pass via ComfyUI: face-parsing segments the hair,
a masked RealVisXL inpaint re-renders only that region, then the unmasked area is
composited back from the original (byte-identical). No manual mask. Never overwrites.

  --mode fix      detail/clean the hair, keep the color   (denoise ~0.4)
  --mode recolor  shift the hair color (give --prompt the target shade, denoise ~0.45)
You can always override with --prompt / --denoise directly.

Graph: Checkpoint(RealVisXL) + LoadImage
       FaceParsingModelLoader + ProcessorLoader -> FaceParse -> ResultsParser(hair only) -> MASK
       VAEEncode -> SetLatentNoiseMask(mask) -> KSampler -> VAEDecode
       -> ImageCompositeMasked(original, decoded, mask) -> SaveImage
"""
from __future__ import annotations
import sys
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass
import argparse, json, time, uuid
from pathlib import Path
try: import requests
except ImportError: sys.exit("pip install requests")

PARSE_CLASSES = ["background","skin","nose","eye_g","r_eye","l_eye","r_brow","l_brow",
                 "r_ear","l_ear","mouth","u_lip","l_lip","hair","hat","ear_r","neck_l","neck","cloth"]
PRESET = {
    "fix":     ("neatly detailed short hair, clean realistic hair strands, natural hairline, sharp", 0.40),
    "recolor": ("short light brown hair, natural realistic strands", 0.45),
}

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

def build_graph(img_up, args, prefix):
    g={}
    def add(ct,inp): k=str(len(g)+1); g[k]={"class_type":ct,"inputs":inp}; return k
    ck =add("CheckpointLoaderSimple",{"ckpt_name":args.checkpoint})
    ld =add("LoadImage",{"image":img_up})
    # --- face-parse hair mask ---
    fpm=add("FaceParsingModelLoader(FaceParsing)",{"device":args.device})
    fpp=add("FaceParsingProcessorLoader(FaceParsing)",{})
    fp =add("FaceParse(FaceParsing)",{"model":[fpm,0],"processor":[fpp,0],"image":[ld,0]})
    sel={c:(c=="hair") for c in PARSE_CLASSES}
    parser=add("FaceParsingResultsParser(FaceParsing)",{"result":[fp,1],**sel})
    # mask -> SEGS so the detailer CROPS the hair region (no full-4k inpaint)
    segs=add("MaskToSEGS",{"mask":[parser,0],"combined":True,"crop_factor":args.crop_factor,
        "bbox_fill":False,"drop_size":10,"contour_fill":True})
    pos=add("CLIPTextEncode",{"text":args.prompt,"clip":[ck,1]})
    neg=add("CLIPTextEncode",{"text":args.neg,"clip":[ck,1]})
    # DetailerForEach crops each seg, inpaints at guide_size, pastes back; rest untouched
    det=add("DetailerForEach",{"image":[ld,0],"segs":[segs,0],"model":[ck,0],"clip":[ck,1],"vae":[ck,2],
        "guide_size":args.guide_size,"guide_size_for":True,"max_size":args.max_size,
        "seed":args.seed if args.seed>=0 else int(uuid.uuid4().int%(2**32)),
        "steps":args.steps,"cfg":args.cfg,"sampler_name":args.sampler,"scheduler":args.scheduler,
        "positive":[pos,0],"negative":[neg,0],"denoise":args.denoise,"feather":args.feather,
        "noise_mask":True,"force_inpaint":True,"wildcard":"","cycle":1,
        "tiled_encode":True,"tiled_decode":True})
    add("SaveImage",{"images":[det,0],"filename_prefix":prefix})
    return g

def main():
    ap=argparse.ArgumentParser(description="Automatic hair-only fix/recolor (rest kept byte-identical)")
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="output file (default: <image>_hair.png)")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--mode", choices=["fix","recolor"], default="fix")
    ap.add_argument("--prompt", help="override the mode preset prompt (e.g. the target hair color)")
    ap.add_argument("--neg", default="blurry, artifacts, deformed, discoloration, helmet, hat")
    ap.add_argument("--denoise", type=float, help="override mode preset denoise")
    ap.add_argument("--checkpoint", default="RealVisXL_V5.0_fp16.safetensors")
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    ap.add_argument("--guide-size", type=float, default=768, help="detailer crop working size (NOT full image)")
    ap.add_argument("--max-size", type=float, default=1024)
    ap.add_argument("--crop-factor", type=float, default=2.5, help="context around the hair bbox")
    ap.add_argument("--feather", type=int, default=8, help="mask feather for the paste-back")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--sampler", default="dpmpp_2m_sde_gpu")
    ap.add_argument("--scheduler", default="karras")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args=ap.parse_args()
    if not args.image.exists(): sys.exit(f"no such file: {args.image}")
    pp,pd=PRESET[args.mode]
    if not args.prompt: args.prompt=pp
    if args.denoise is None: args.denoise=pd
    dest=args.out or args.image.with_name(args.image.stem+"_hair.png")
    print(f"hair {args.mode} — denoise {args.denoise} | '{args.prompt[:50]}...'  -> {dest.name}")
    if args.dry_run:
        print(json.dumps(build_graph("<img>",args,"hair"),indent=2)); return
    c=Comfy(args.comfy_url); up=c.upload(args.image)
    t0=time.time(); outs=c.wait(c.queue(build_graph(up,args,f"hair_{uuid.uuid4().hex[:6]}")))
    ok=c.save(outs,dest)
    print(f"{args.image.name} -> {dest.name if ok else '(no image)'}  ({time.time()-t0:.1f}s)")

if __name__=="__main__":
    main()
