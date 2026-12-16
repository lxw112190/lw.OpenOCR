"""Compare page predictions against real locked upstream tensors and crops."""
import json
import math
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[2]
ar="--ar" in sys.argv
base=root/"build"/("ar" if ar else "page")
gold=json.loads((base/"regions.json").read_bytes())
def check(rows):
    if len(rows)!=len(gold) or not gold:
        raise ValueError("unexpected region count")
    peaks={}
    for i,(ref,item) in enumerate(zip(gold,rows)):
        if ref["text"]!=item["text"]:
            raise ValueError((i,ref["text"],item["text"]))
        for k,limit in (("det_score",.001),("rec_score",.01),("polygon",.1),("quad",.1)):
            a,b=ref[k],item[k]
            if k in ("polygon","quad"):
                if k=="quad": a=sum(a,[])
                b=sum(b,[])
            else: a,b=[a],[b]
            for x,y in zip(a,b,strict=True):
                err=abs(x-y)
                if not math.isfinite(err) or err>limit:
                    raise ValueError((i,k,x,y))
                peaks[k]=max(peaks.get(k,0),err)
    print(len(rows),"matching texts, maximum deltas",peaks)

if sys.argv[1]=="--gui":
    data=json.loads(Path(sys.argv[2]).read_bytes())
    def pts(v): return [[p["X"],p["Y"]] for p in v]
    if data["mode"]!=("full_ar" if ar else "full_ctc"): raise ValueError(data["mode"])
    check([dict(text=r["Text"],rec_score=r["RecScore"],det_score=r["DetScore"],
                polygon=pts(r["Polygon"]),quad=pts(r["Quad"])) for r in data["result"]["Items"]])
    print(data["result"]["Timing"])
else:
    cmd=[sys.argv[1],"full-ar" if ar else "full","--model",root/"models/OpenOCRv2","--image",base/"page.ppm"]
    result=subprocess.check_output(cmd+["--threads","4"])
    if result!=subprocess.check_output(cmd+["--threads","1"]):
        raise ValueError("worker count changed OCR output")
    check(json.loads(result)["regions"])
