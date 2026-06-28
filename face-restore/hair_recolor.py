#!/usr/bin/env python3
"""
hair_recolor.py — recolor ONLY a masked region (e.g. hair) via a low-denoise
RealVisXL inpaint, then composite the unmasked area back from the original so the
rest of the image is byte-for-byte identical. NEVER overwrites the input.

You supply the mask (white = region to recolor). Make it in ComfyUI's MaskEditor
(brush the hair, Save) and export, or any paint app (white hair on black).

Graph: Checkpoint(RealVisXL) + CLIPTextEncode x2
       LoadImage -> VAEEncode -> SetLatentNoiseMask(mask) -> KSampler(denoise) -> VAEDecode
       -> ImageCompositeMasked(original, decoded, mask) -> SaveImage

  python hair_recolor.py --image "Gilbert.png" --mask "hair_mask.png" \
      --prompt "short light brown hair, natural strands" --denoise 0.4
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


def build_graph(img_up, mask_up, args, prefix):
    g={}
    def add(ct,inp): k=str(len(g)+1); g[k]={"class_type":ct,"inputs":inp}; return k
    ck =add("CheckpointLoaderSimple",{"ckpt_name":args.checkpoint})
    ld =add("LoadImage",{"image":img_up})
    mk =add("LoadImageMask",{"image":mask_up,"channel":args.mask_channel})
    mask_out=[mk,0]
    if args.grow:
        gm=add("GrowMask",{"mask":[mk,0],"expand":args.grow,"tapered_corners":True}); mask_out=[gm,0]
    pos=add("CLIPTextEncode",{"text":args.prompt,"clip":[ck,1]})
    neg=add("CLIPTextEncode",{"text":args.neg,"clip":[ck,1]})
    enc=add("VAEEncode",{"pixels":[ld,0],"vae":[ck,2]})
    snm=add("SetLatentNoiseMask",{"samples":[enc,0],"mask":mask_out})
    ks =add("KSampler",{"model":[ck,0],"positive":[pos,0],"negative":[neg,0],"latent_image":[snm,0],
        "seed":args.seed if args.seed>=0 else int(uuid.uuid4().int%(2**32)),
        "steps":args.steps,"cfg":args.cfg,"sampler_name":args.sampler,"scheduler":args.scheduler,"denoise":args.denoise})
    dec=add("VAEDecode",{"samples":[ks,0],"vae":[ck,2]})
    comp=add("ImageCompositeMasked",{"destination":[ld,0],"source":[dec,0],"mask":mask_out,"x":0,"y":0,"resize_source":False})
    add("SaveImage",{"images":[comp,0],"filename_prefix":prefix})
    return g


def main():
    ap=argparse.ArgumentParser(description="Masked hair (region) recolor; rest kept byte-identical")
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--mask", required=True, type=Path, help="white = region to recolor")
    ap.add_argument("--out", type=Path, help="output file (default: <image>_recolor.png next to it)")
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--prompt", default="short light brown hair, natural hair strands, realistic")
    ap.add_argument("--neg", default="black hair, dark hair, discoloration, blurry, artifacts")
    ap.add_argument("--denoise", type=float, default=0.4, help="0.3 subtle .. 0.55 strong recolor")
    ap.add_argument("--checkpoint", default="RealVisXL_V5.0_fp16.safetensors")
    ap.add_argument("--mask-channel", default="red", choices=["red","green","blue","alpha"])
    ap.add_argument("--grow", type=int, default=6, help="grow/feather the mask by N px (0=off)")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--sampler", default="dpmpp_2m_sde_gpu")
    ap.add_argument("--scheduler", default="karras")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args=ap.parse_args()
    for p in (args.image, args.mask):
        if not p.exists(): sys.exit(f"no such file: {p}")
    dest = args.out or args.image.with_name(args.image.stem+f"_recolor.png")
    if args.dry_run:
        print(json.dumps(build_graph("<img>","<mask>",args,"hair"),indent=2)); print(f"# would write {dest}"); return
    c=Comfy(args.comfy_url)
    img_up=c.upload(args.image); mask_up=c.upload(args.mask)
    t0=time.time(); outs=c.wait(c.queue(build_graph(img_up,mask_up,args,f"hair_{uuid.uuid4().hex[:6]}")))
    ok=c.save(outs,dest)
    print(f"{args.image.name} -> {dest.name if ok else '(no image)'}  ({time.time()-t0:.1f}s)")


if __name__=="__main__":
    main()
