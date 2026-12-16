"""Verify .NET measurement output and archive a local, reproducible baseline."""
import hashlib
import json
import math
import statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
build = root / "build"
lock = json.loads((root / "model-lock.json").read_bytes())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

for rel, meta in lock["files"].items():
    if rel.startswith("rec_ctc/") and digest(root/"models/OpenOCRv2"/rel) != meta["sha256"]:
        raise ValueError(rel)

for mode, count in [("stress",1000), ("bench",30)]:
    data = json.loads((build/f"{mode}.json").read_bytes())
    if (data["mode"] != mode or data["count"] != count or len(data["raw"]) != count
            or data["sampleSha256"].lower() != digest(build/"line.ppm")
            or data["expected"]["0"]["Text"] != "纯臻营养护发素"
            or abs(data["expected"]["0"]["RecScore"]-.999926865)>1e-5):
        raise ValueError("bad measurement identity")
    if mode == "bench" and data["dllSha256"].lower()!=digest(build/"win-x64/Release/lw_openocr.dll"):
        raise ValueError("different release DLL")
    stages = {}
    for k in ("PreprocessMs","EncoderMs","HeadMs","DecodeMs","TotalMs","wall_ms"):
        vals = [x[k] if k=="wall_ms" else x["native"][k] for x in data["raw"]]
        if not all(math.isfinite(v) and v>=0 for v in vals):
            raise ValueError(k)
        stages[k] = [statistics.median(vals),statistics.mean(vals),sorted(vals)[math.ceil(.95*count)-1]]
    snaps=data["snapshots"]
    if snaps[-1]["iteration"]!=count:
        raise ValueError("incomplete snapshots")
    print(mode, data["dllSha256"], data["model_load_ms"],stages)
    print("load",data["loaded"], "after",snaps[-1])
    print("WS/private MiB",[(s["iteration"],round(s["memory"]["ws"]/2**20,2),
                              round(s["memory"]["privateBytes"]/2**20,2)) for s in snaps])
    data.update(model=lock["revision"],weights=lock["files"]["rec_ctc/model.safetensors"]["sha256"],
                stage_median_mean_p95=stages)
    (build/f"{mode}-checked.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
