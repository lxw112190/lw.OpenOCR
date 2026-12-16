"""Smoke the actual Windows scalar CLI with the SHA-locked line crop."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[2]
sample = dict(id="first", path="单行 样例.ppm", text="纯臻营养护发素",
              sha256="2ed558a1ffb94c33ed999391b3e73d91772b001b791d1bbe5fe3583c2de2c46f")
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    (d / sample["path"]).write_bytes((root/"build/line.ppm").read_bytes())
    output = d/"report.json"
    manifest = d/"data.json"
    def run(samples, error=None):
        manifest.write_text(json.dumps(dict(dataset_version=1, samples=samples)),encoding="utf8")
        p = subprocess.run([sys.argv[1],"benchmark","--model",root/"models/OpenOCRv2",
                            "--manifest",manifest,"--threads","1","--warmup","1",
                            "--iterations","2","--output",output],capture_output=True)
        if error:
            if not p.returncode or error not in p.stderr:
                raise RuntimeError(p.stderr)
            return
        if p.returncode:
            raise RuntimeError(p.stderr)
        report = json.loads(output.read_bytes())
        if report != json.loads(p.stdout) or len(report["raw"])!=2 or report["samples"][0]["text"] != sample["text"]:
            raise RuntimeError(report)
        times = [v["total_ms"] for v in report["raw"]]
        if min(times)<=0 or report["batch_ms"]["median"] != sum(times)/2 or report["batch_ms"]["p95"]!=max(times):
            raise RuntimeError(report)
        print(report["batch_ms"])
    run([], b"invalid dataset")
    run([dict(sample,sha256="f"*64)], b"SHA256 mismatch")
    run([sample,sample], b"duplicate id")
    run([dict(sample,text="wrong")], b"text mismatch")
    run([sample])
    before=output.read_bytes()
    run([sample],b"already exists")
    if before!=output.read_bytes():
        raise RuntimeError("existing report overwritten")
