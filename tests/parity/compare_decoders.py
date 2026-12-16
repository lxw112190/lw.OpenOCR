"""Local labelled line comparison. Requires the synthetic corpus and its original font."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from PIL import ImageFont

def distance(a,b):
    costs=list(range(len(b)+1))
    for i,c in enumerate(a):
        row=[i+1]
        for j,d in enumerate(b):
            row.append(min(row[-1]+1,costs[j+1]+1,costs[j]+(c!=d)))
        costs=row
    return costs[-1]

root=Path(__file__).resolve().parents[2]
folder=Path(sys.argv[2]).resolve()
driver=Path(sys.argv[1]).resolve()
items=json.loads((folder/"reference.json").read_bytes())[:100]
if len(items)!=100:
    raise ValueError("need 100 generated lines")
if sys.argv[3:] not in ([],["--vulkan"]):
    raise ValueError("expected DRIVER CORPUS [--vulkan]")
manifest=[]
for i,item in enumerate(items):
    file=folder/f"{i}.raw"
    text=item["rendered"]
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",19+i%12)
    x,y,r,b=font.getbbox(text)
    w,h=r-x+8,b-y+8
    if file.stat().st_size!=w*h*3 or hashlib.sha256(file.read_bytes()).hexdigest()!=item["sha256"]:
        raise ValueError(file)
    manifest.append(f"{i}.raw {w} {h}\n")
for mode in ("ctc","ar"):
    cmd=[driver,root/"models/OpenOCRv2"/("rec_"+mode),mode,*sys.argv[3:]]
    raw=subprocess.check_output(cmd,input="".join(manifest).encode(),cwd=folder)
    results=[json.loads(line) for line in raw.splitlines()]
    errors=exact=chars=0
    for item,(text,score) in zip(items,results,strict=True):
        target=item["rendered"]
        errors+=distance(target,text)
        exact+=text==target
        chars+=len(target)
    print(mode,len(items),exact,errors,chars,errors/chars,flush=True)
