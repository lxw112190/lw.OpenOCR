"""Verify a generated run without rewriting the reviewed baseline."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
expected = json.loads(Path(__file__).with_name("golden.json").read_bytes())
actual = json.loads((root / "manifest.json").read_bytes())
for key in ("image_sha256", "snapshot", "batches", "results", "micro1", "arrays"):
    if actual[key] != expected[key]:
        raise SystemExit(f"Reference mismatch in {key}")
for name, item in expected["arrays"].items():
    if hashlib.sha256((root / (name + ".npy")).read_bytes()).hexdigest() != item["sha256"]:
        raise SystemExit(f"Tensor mismatch in {name}")
print("Exact reference match:", len(expected["arrays"]), "arrays")
