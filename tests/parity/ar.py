"""Compare AR generation and batched ABI results with the pinned PyTorch line."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

root=Path(__file__).resolve().parents[2]
folder=root/"build/ar"
model=root/"models/OpenOCRv2"
gold=json.loads((folder/"line.json").read_bytes())
magic,dims,depth,rgb=(folder/"line.ppm").read_bytes().split(b"\n",3)
w,h=map(int,dims.split())
if magic!=b"P6" or depth!=b"255" or len(rgb)!=w*h*3:
    raise ValueError("expected PIL PPM")
bgr=bytearray(rgb)
bgr[::3],bgr[2::3]=rgb[2::3],rgb[::3]

def verify(text,score):
    if text!=gold["text"] or not math.isclose(score,gold["score"],abs_tol=.001):
        raise ValueError((text,score,gold))

cli,driver=sys.argv[1:3]
line=json.loads(subprocess.check_output([cli,"rec-ar","--model",model,"--image",folder/"line.ppm"]))
verify(line["text"],line["score"])
with tempfile.TemporaryDirectory() as tmp:
    for i in range(2):
        (Path(tmp)/f"{i}.raw").write_bytes(bgr)
    def call(binary,count):
        return json.loads(subprocess.check_output([binary,model,"--ar"],cwd=tmp,
                           input=f"{h} {w}\n".encode()*count))
    actual=call(driver,1)
    if actual["ids"]!=gold["ids"] or not actual["ids"] or actual["ids"][-1]!=0:
        raise ValueError(actual)
    delta=max(abs(a-b) for a,b in zip(actual["probs"],gold["probs"],strict=True))
    if not delta<=.001:
        raise ValueError(delta)
    print("AR tokens including EOS",actual["ids"],"max probability difference",delta)
    if len(sys.argv)>3:
        batch=call(sys.argv[3],2)
        if len(batch)!=2:
            raise ValueError(batch)
        for item in batch:
            verify(*item)
        print("two-worker ABI batch passed")
