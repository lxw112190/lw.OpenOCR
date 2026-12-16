"""Download the pinned reference snapshot without executing model code."""
import argparse
import hashlib
import json
import shutil
import urllib.request
from verify import ROOT, verify

parser = argparse.ArgumentParser()
parser.add_argument("--host", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co")
parser.add_argument("--full",action="store_true",help="also fetch the page detector")
parser.add_argument("--ar",action="store_true",help="also fetch the AR recognizer")
args = parser.parse_args()
lock = json.loads((ROOT / "model-lock.json").read_text(encoding="utf8"))
if args.full:
    det=json.loads((ROOT/"det-lock.json").read_bytes())
    if (det["repo"],det["revision"])!=(lock["repo"],lock["revision"]):
        raise ValueError("inconsistent snapshot")
    lock["files"].update(det["files"])
if args.ar:
    ar=json.loads((ROOT/"ar-lock.json").read_bytes())
    if (ar["repo"],ar["revision"])!=(lock["repo"],lock["revision"]):
        raise ValueError("inconsistent AR snapshot")
    lock["files"].update(ar["files"])
for name, spec in lock["files"].items():
    path = ROOT / "models/OpenOCRv2" / name
    if path.exists():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]:
                continue
        raise SystemExit(f"Unexpected existing file, move aside before retry: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    url = f"https://{args.host}/{lock['repo']}/resolve/{lock['revision']}/{name}"
    with urllib.request.urlopen(url, timeout=120) as response, temp.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    with temp.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise SystemExit(f"Digest mismatch: {name}")
    temp.replace(path)
verify(args.full,args.ar)
