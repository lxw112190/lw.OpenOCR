"""Offline integrity check. Never imports downloaded model code."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def verify(full=False,ar=False, runtime_only=False):
    lock = json.loads((ROOT / "model-lock.json").read_text(encoding="utf8"))
    if full:
        lock['files'].update(json.loads((ROOT/'det-lock.json').read_bytes())['files'])
    if ar:
        other=json.loads((ROOT/'ar-lock.json').read_bytes())
        if (other["repo"],other["revision"])!=(lock["repo"],lock["revision"]):
            raise ValueError("inconsistent AR snapshot")
        lock["files"].update(other["files"])
    bad = []
    for name, spec in lock["files"].items():
        if runtime_only and name.endswith(".py"):
            continue
        path = ROOT / "models/OpenOCRv2" / name
        if not path.is_file() or path.stat().st_size != spec["size"]:
            bad.append(name)
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != spec["sha256"]:
            bad.append(name)
        else:
            print(name, digest)
    if bad:
        raise SystemExit("Missing or corrupt: " + ", ".join(bad))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--ar',action='store_true')
    parser.add_argument("--runtime-only",action="store_true",help="skip optional Python reference files")
    args=parser.parse_args()
    verify(args.full,args.ar,args.runtime_only)
