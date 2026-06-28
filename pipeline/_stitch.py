#!/usr/bin/env python3
"""_stitch.py <out.png> <cols> <label1> <file1> ...  — labelled grid, missing panels skipped.
Repo-resident helper for seed_pipeline.py (needs Pillow)."""
import sys, os
from PIL import Image, ImageDraw, ImageFont
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass

out=sys.argv[1]; cols=int(sys.argv[2]); rest=sys.argv[3:]
items=[(rest[i],rest[i+1]) for i in range(0,len(rest)-1,2)]
items=[(l,f) for l,f in items if os.path.exists(f) and os.path.getsize(f)>0]
if not items: print("  (no panels)"); sys.exit(0)
H,CAP,PAD,BG,FG=460,28,10,(24,24,27),(235,235,235)
try: font=ImageFont.truetype("arial.ttf",18)
except Exception: font=ImageFont.load_default()
im0=Image.open(items[0][1]).convert("RGB"); CW=max(1,round(im0.width*H/im0.height))
def cell(label,path):
    im=Image.open(path).convert("RGB").resize((CW,H),Image.LANCZOS)
    c=Image.new("RGB",(CW,H+CAP),BG); c.paste(im,(0,CAP))
    ImageDraw.Draw(c).text((6,5),label,fill=FG,font=font); return c
rows=(len(items)+cols-1)//cols
sheet=Image.new("RGB",(cols*CW+(cols-1)*PAD, rows*(H+CAP)+(rows-1)*PAD),BG)
for idx,(label,path) in enumerate(items):
    r,c=divmod(idx,cols); sheet.paste(cell(label,path),(c*(CW+PAD), r*(H+CAP+PAD)))
sheet.save(out); print(f"  grid -> {os.path.basename(out)} ({len(items)} panels)")
