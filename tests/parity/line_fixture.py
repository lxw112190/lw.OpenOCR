"""Extract the locked single-line SDK/GUI test input from a local sample."""
from pathlib import Path
import hashlib
import json
import sys
from PIL import Image

root = Path(__file__).resolve().parents[2]
manifest = json.loads((root / "reference/pytorch/golden.json").read_bytes())
sample = Path(sys.argv[1])
if hashlib.sha256(sample.read_bytes()).hexdigest() != manifest["image_sha256"]:
    raise ValueError("sample image identity mismatch")
out = root / "build"
out.mkdir(exist_ok=True)
with Image.open(sample) as img:
    line = img.convert("RGB").crop(tuple(manifest["boxes"][0]))
    if line.size != (290,45):
        raise ValueError("unexpected crop")
    line.save(out/"line.png")
    line.save(out/"line.ppm")
